// Command ingestion streams an explicitly selected source file to an immutable raw path.
package main

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

type manifest struct {
	DatasetID   string    `json:"dataset_id"`
	SourceURL   string    `json:"source_url"`
	RetrievedAt time.Time `json:"retrieved_at"`
	ContentType string    `json:"content_type,omitempty"`
	SizeBytes   int64     `json:"size_bytes"`
	SHA256      string    `json:"sha256"`
	Status      string    `json:"status"`
	License     string    `json:"license,omitempty"`
}

type extractedMember struct {
	Path      string `json:"path"`
	SizeBytes int64  `json:"size_bytes"`
	SHA256    string `json:"sha256"`
}

type extractionManifest struct {
	DatasetID   string            `json:"dataset_id"`
	ArchivePath string            `json:"archive_path"`
	ArchiveSHA  string            `json:"archive_sha256"`
	ExtractedAt time.Time         `json:"extracted_at"`
	Members     []extractedMember `json:"members"`
}

func main() {
	if len(os.Args) >= 2 && os.Args[1] == "weather-hourly" {
		if err := runHourlyWeather(os.Args[2:]); err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) >= 2 && os.Args[1] == "extract" {
		if err := runExtract(os.Args[2:]); err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) < 2 || os.Args[1] != "download" {
		fmt.Fprintln(os.Stderr, "usage: ingestion download -url <source-url> -output <raw-path> [-dataset <id>] [-license <name>]\n       ingestion weather-hourly -station-id <id> -year <year> -month <month> -output <raw-path>\n       ingestion extract -archive <raw.zip> -output-dir <raw/dataset> [-dataset <id>]")
		os.Exit(2)
	}
	flags := flag.NewFlagSet("download", flag.ContinueOnError)
	source := flags.String("url", "", "explicit source URL")
	output := flags.String("output", "", "immutable raw destination path")
	dataset := flags.String("dataset", "bixi-trip-history", "dataset identifier for provenance")
	license := flags.String("license", "", "source license label")
	if err := flags.Parse(os.Args[2:]); err != nil {
		os.Exit(2)
	}
	if *source == "" || *output == "" {
		fmt.Fprintln(os.Stderr, "error: both -url and -output are required")
		os.Exit(2)
	}
	if err := download(*source, *output, *dataset, *license); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func runExtract(arguments []string) error {
	flags := flag.NewFlagSet("extract", flag.ContinueOnError)
	archivePath := flags.String("archive", "", "immutable source ZIP archive")
	outputDir := flags.String("output-dir", "", "new destination directory for extracted members and manifest")
	datasetID := flags.String("dataset", "bixi-trip-history", "dataset identifier for provenance")
	if err := flags.Parse(arguments); err != nil {
		return err
	}
	if *archivePath == "" || *outputDir == "" {
		return fmt.Errorf("-archive and -output-dir are required")
	}
	return extractArchive(*archivePath, *outputDir, *datasetID)
}

func extractArchive(archivePath, outputDir, datasetID string) error {
	archiveAbs, err := filepath.Abs(archivePath)
	if err != nil {
		return fmt.Errorf("resolve archive path: %w", err)
	}
	outputAbs, err := filepath.Abs(outputDir)
	if err != nil {
		return fmt.Errorf("resolve output path: %w", err)
	}
	if _, err := os.Lstat(outputAbs); err == nil {
		return fmt.Errorf("refusing to replace existing extraction directory %q", outputAbs)
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("inspect extraction directory: %w", err)
	}
	archiveHash, err := hashFile(archiveAbs)
	if err != nil {
		return fmt.Errorf("hash source archive: %w", err)
	}
	reader, err := zip.OpenReader(archiveAbs)
	if err != nil {
		return fmt.Errorf("open ZIP archive: %w", err)
	}
	defer reader.Close()
	if len(reader.File) == 0 {
		return fmt.Errorf("ZIP archive contains no entries")
	}
	if len(reader.File) > 100000 {
		return fmt.Errorf("ZIP archive exceeds the 100000-entry limit")
	}
	if err := os.MkdirAll(filepath.Dir(outputAbs), 0o755); err != nil {
		return fmt.Errorf("create extraction parent directory: %w", err)
	}
	staging, err := os.MkdirTemp(filepath.Dir(outputAbs), ".bikeshare-extract-*.part")
	if err != nil {
		return fmt.Errorf("create extraction staging directory: %w", err)
	}
	defer os.RemoveAll(staging)
	const maxEntrySize = int64(2 << 30)
	const maxTotalSize = int64(8 << 30)
	var total int64
	var actualTotal int64
	seen := make(map[string]struct{}, len(reader.File))
	members := make([]extractedMember, 0, len(reader.File))
	for _, item := range reader.File {
		relative, err := safeArchivePath(item.Name)
		if err != nil {
			return fmt.Errorf("unsafe ZIP member %q: %w", item.Name, err)
		}
		if _, duplicate := seen[relative]; duplicate {
			return fmt.Errorf("ZIP archive contains duplicate path %q", relative)
		}
		if relative == "extraction.manifest.json" {
			return fmt.Errorf("ZIP member %q uses a reserved manifest path", relative)
		}
		seen[relative] = struct{}{}
		if item.FileInfo().IsDir() {
			if err := os.MkdirAll(filepath.Join(staging, relative), 0o755); err != nil {
				return fmt.Errorf("create extracted directory %q: %w", relative, err)
			}
			continue
		}
		if !item.Mode().IsRegular() {
			return fmt.Errorf("ZIP member %q is not a regular file", relative)
		}
		if item.UncompressedSize64 > uint64(maxEntrySize) {
			return fmt.Errorf("ZIP member %q exceeds the 2 GiB expanded-size limit", relative)
		}
		total += int64(item.UncompressedSize64)
		if total > maxTotalSize {
			return fmt.Errorf("ZIP archive exceeds the 8 GiB expanded-size limit")
		}
		destination := filepath.Join(staging, relative)
		if err := os.MkdirAll(filepath.Dir(destination), 0o755); err != nil {
			return fmt.Errorf("create parent for %q: %w", relative, err)
		}
		member, err := item.Open()
		if err != nil {
			return fmt.Errorf("open ZIP member %q: %w", relative, err)
		}
		output, err := os.OpenFile(destination, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
		if err != nil {
			_ = member.Close()
			return fmt.Errorf("create extracted member %q: %w", relative, err)
		}
		digest := sha256.New()
		copyLimit := maxEntrySize
		if remaining := maxTotalSize - actualTotal; remaining < copyLimit {
			copyLimit = remaining
		}
		written, copyErr := io.Copy(io.MultiWriter(output, digest), io.LimitReader(member, copyLimit+1))
		memberCloseErr := member.Close()
		syncErr := output.Sync()
		outputCloseErr := output.Close()
		if copyErr != nil || memberCloseErr != nil || syncErr != nil || outputCloseErr != nil {
			return fmt.Errorf("write ZIP member %q: copy=%v source-close=%v sync=%v output-close=%v", relative, copyErr, memberCloseErr, syncErr, outputCloseErr)
		}
		if written > copyLimit {
			return fmt.Errorf("ZIP archive expanded beyond the configured 8 GiB total or 2 GiB per-file limit")
		}
		if written != int64(item.UncompressedSize64) {
			return fmt.Errorf("ZIP member %q size mismatch: read %d, expected %d", relative, written, item.UncompressedSize64)
		}
		actualTotal += written
		members = append(members, extractedMember{Path: relative, SizeBytes: written, SHA256: hex.EncodeToString(digest.Sum(nil))})
	}
	if len(members) == 0 {
		return fmt.Errorf("ZIP archive contains no regular files")
	}
	manifestData, err := json.MarshalIndent(extractionManifest{DatasetID: datasetID, ArchivePath: archiveAbs,
		ArchiveSHA: archiveHash, ExtractedAt: time.Now().UTC(), Members: members}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode extraction manifest: %w", err)
	}
	if err := os.WriteFile(filepath.Join(staging, "extraction.manifest.json"), append(manifestData, '\n'), 0o644); err != nil {
		return fmt.Errorf("write extraction manifest: %w", err)
	}
	if err := os.Rename(staging, outputAbs); err != nil {
		if errors.Is(err, os.ErrExist) {
			return fmt.Errorf("refusing to replace existing extraction directory %q", outputAbs)
		}
		return fmt.Errorf("publish extracted dataset directory: %w", err)
	}
	return nil
}

func safeArchivePath(name string) (string, error) {
	if name == "" || strings.Contains(name, "\\") || filepath.IsAbs(name) {
		return "", fmt.Errorf("path must be a nonempty relative slash-separated name")
	}
	clean := filepath.Clean(filepath.FromSlash(name))
	if clean == "." || clean == ".." || strings.HasPrefix(clean, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("path escapes extraction root")
	}
	return clean, nil
}

func hashFile(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	digest := sha256.New()
	if _, err := io.Copy(digest, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(digest.Sum(nil)), nil
}

func runHourlyWeather(arguments []string) error {
	flags := flag.NewFlagSet("weather-hourly", flag.ContinueOnError)
	stationID := flags.String("station-id", "", "ECCC historical climate station ID, not Climate ID")
	year := flags.Int("year", 0, "calendar year of the hourly observations")
	month := flags.Int("month", 0, "calendar month (1-12); ECCC hourly downloads are limited to one month")
	output := flags.String("output", "", "immutable raw CSV destination")
	license := flags.String("license", "ECCC historical climate data; attribution requested", "source attribution/license label recorded in manifest")
	if err := flags.Parse(arguments); err != nil {
		return err
	}
	if *output == "" {
		return fmt.Errorf("-output is required")
	}
	sourceURL, err := hourlyWeatherURL(*stationID, *year, *month)
	if err != nil {
		return err
	}
	datasetID := fmt.Sprintf("eccc-hourly-weather-%s-%04d-%02d", *stationID, *year, *month)
	return download(sourceURL, *output, datasetID, *license)
}

func hourlyWeatherURL(stationID string, year, month int) (string, error) {
	stationNumber, err := strconv.Atoi(stationID)
	if err != nil || stationNumber <= 0 {
		return "", fmt.Errorf("-station-id must be a positive ECCC historical-download station number")
	}
	now := time.Now().UTC()
	if year < 1840 || year > now.Year() || month < 1 || month > 12 || (year == now.Year() && month > int(now.Month())) {
		return "", fmt.Errorf("requested weather period must be a completed or current month between 1840 and today")
	}
	endpoint, _ := url.Parse("https://climate.weather.gc.ca/climate_data/bulk_data_e.html")
	query := url.Values{}
	query.Set("format", "csv")
	query.Set("stationID", strconv.Itoa(stationNumber))
	query.Set("Year", strconv.Itoa(year))
	query.Set("Month", strconv.Itoa(month))
	query.Set("Day", "1")
	query.Set("timeframe", "1")
	query.Set("submit", "Download Data")
	endpoint.RawQuery = query.Encode()
	return endpoint.String(), nil
}

func download(rawURL, rawPath, datasetID, license string) error {
	return downloadWithClient(rawURL, rawPath, datasetID, license, &http.Client{Timeout: 5 * time.Minute})
}

type httpDoer interface {
	Do(*http.Request) (*http.Response, error)
}

func downloadWithClient(rawURL, rawPath, datasetID, license string, client httpDoer) error {
	parsed, err := url.ParseRequestURI(rawURL)
	if err != nil || (parsed.Scheme != "https" && parsed.Scheme != "http") || parsed.Host == "" {
		return fmt.Errorf("source must be a valid HTTP(S) URL")
	}
	destination, err := filepath.Abs(rawPath)
	if err != nil {
		return fmt.Errorf("resolve output path: %w", err)
	}
	manifestPath := destination + ".manifest.json"
	if _, err := os.Lstat(destination); err == nil {
		return fmt.Errorf("refusing to overwrite existing raw file %q", destination)
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("inspect output path: %w", err)
	}
	if _, err := os.Lstat(manifestPath); err == nil {
		return fmt.Errorf("refusing to overwrite existing manifest %q", manifestPath)
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("inspect manifest path: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(destination), 0o755); err != nil {
		return fmt.Errorf("create raw directory: %w", err)
	}
	request, err := http.NewRequest(http.MethodGet, rawURL, nil)
	if err != nil {
		return fmt.Errorf("create download request: %w", err)
	}
	request.Header.Set("User-Agent", "bikesharing-demand-forecast-ingestion/0.1")
	response, err := client.Do(request)
	if err != nil {
		return fmt.Errorf("download source: %w", err)
	}
	defer response.Body.Close()
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		_, _ = io.Copy(io.Discard, io.LimitReader(response.Body, 4096))
		return fmt.Errorf("source returned HTTP %s", response.Status)
	}
	if response.ContentLength > 0 && response.ContentLength > 2<<30 {
		return fmt.Errorf("source exceeds the 2 GiB configured download limit")
	}

	staging, err := os.CreateTemp(filepath.Dir(destination), ".bikeshare-download-*.part")
	if err != nil {
		return fmt.Errorf("create temporary raw file: %w", err)
	}
	stagingName := staging.Name()
	defer os.Remove(stagingName)
	digest := sha256.New()
	limited := io.LimitReader(response.Body, (2<<30)+1)
	bytesWritten, copyErr := io.Copy(io.MultiWriter(staging, digest), limited)
	if copyErr != nil {
		_ = staging.Close()
		return fmt.Errorf("stream source: %w", copyErr)
	}
	if bytesWritten > 2<<30 {
		_ = staging.Close()
		return fmt.Errorf("source exceeds the 2 GiB configured download limit")
	}
	if err := staging.Sync(); err != nil {
		_ = staging.Close()
		return fmt.Errorf("sync temporary raw file: %w", err)
	}
	if err := staging.Close(); err != nil {
		return fmt.Errorf("close temporary raw file: %w", err)
	}
	if err := os.Link(stagingName, destination); err != nil {
		if errors.Is(err, os.ErrExist) {
			return fmt.Errorf("refusing to overwrite existing raw file %q", destination)
		}
		return fmt.Errorf("atomically publish raw file: %w", err)
	}
	rawPublished := true
	manifestPublished := false
	defer func() {
		if rawPublished && !manifestPublished {
			_ = os.Remove(destination)
		}
	}()

	entry := manifest{DatasetID: datasetID, SourceURL: rawURL, RetrievedAt: time.Now().UTC(),
		ContentType: response.Header.Get("Content-Type"), SizeBytes: bytesWritten,
		SHA256: hex.EncodeToString(digest.Sum(nil)), Status: "downloaded", License: license}
	manifestBytes, err := json.MarshalIndent(entry, "", "  ")
	if err != nil {
		return fmt.Errorf("encode manifest: %w", err)
	}
	manifestBytes = append(manifestBytes, '\n')
	manifestStaging, err := os.CreateTemp(filepath.Dir(destination), ".bikeshare-manifest-*.part")
	if err != nil {
		return fmt.Errorf("create temporary manifest: %w", err)
	}
	manifestStagingName := manifestStaging.Name()
	defer os.Remove(manifestStagingName)
	if _, err := manifestStaging.Write(manifestBytes); err != nil {
		_ = manifestStaging.Close()
		return fmt.Errorf("write temporary manifest: %w", err)
	}
	if err := manifestStaging.Sync(); err != nil {
		_ = manifestStaging.Close()
		return fmt.Errorf("sync temporary manifest: %w", err)
	}
	if err := manifestStaging.Close(); err != nil {
		return fmt.Errorf("close temporary manifest: %w", err)
	}
	if err := os.Link(manifestStagingName, manifestPath); err != nil {
		return fmt.Errorf("atomically publish manifest: %w", err)
	}
	manifestPublished = true
	_, err = fmt.Fprintf(os.Stdout, "downloaded %d bytes to %s\nsha256 %s\nmanifest %s\n", bytesWritten, destination, entry.SHA256, manifestPath)
	if err != nil {
		return fmt.Errorf("write completion summary: %w", err)
	}
	return nil
}
