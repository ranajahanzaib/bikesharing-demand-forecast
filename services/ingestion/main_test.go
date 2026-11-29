package main

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (fn roundTripFunc) RoundTrip(request *http.Request) (*http.Response, error) {
	return fn(request)
}

func fakeClient(status int, body string, contentType string) *http.Client {
	return &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: status, Status: http.StatusText(status), Header: http.Header{"Content-Type": []string{contentType}},
			Body: io.NopCloser(strings.NewReader(body)), ContentLength: int64(len(body)), Request: request}, nil
	})}
}

func TestDownloadWritesImmutableRawFileAndManifest(t *testing.T) {
	destination := filepath.Join(t.TempDir(), "source.zip")
	client := fakeClient(http.StatusOK, "bounded fixture bytes", "application/zip")
	if err := downloadWithClient("https://example.test/source.zip", destination, "test-dataset", "test-only", client); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(destination)
	if err != nil {
		t.Fatal(err)
	}
	want := sha256.Sum256(data)
	manifestBytes, err := os.ReadFile(destination + ".manifest.json")
	if err != nil {
		t.Fatal(err)
	}
	var entry manifest
	if err := json.Unmarshal(manifestBytes, &entry); err != nil {
		t.Fatal(err)
	}
	if entry.SHA256 != hex.EncodeToString(want[:]) || entry.SizeBytes != int64(len(data)) || entry.DatasetID != "test-dataset" || entry.ContentType != "application/zip" {
		t.Fatalf("unexpected manifest: %+v", entry)
	}
	if err := downloadWithClient("https://example.test/source.zip", destination, "test-dataset", "test-only", client); err == nil || !strings.Contains(err.Error(), "refusing to overwrite") {
		t.Fatalf("expected overwrite protection, got %v", err)
	}
}

func TestDownloadDoesNotPublishFailedResponse(t *testing.T) {
	destination := filepath.Join(t.TempDir(), "missing.zip")
	if err := downloadWithClient("https://example.test/missing.zip", destination, "test-dataset", "", fakeClient(http.StatusNotFound, "not found", "text/plain")); err == nil {
		t.Fatal("expected non-success response to fail")
	}
	for _, path := range []string{destination, destination + ".manifest.json"} {
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatalf("failed request published %s", path)
		}
	}
}

func TestHourlyWeatherURLUsesECCCCSVParameters(t *testing.T) {
	got, err := hourlyWeatherURL("5415", 2024, 1)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := url.Parse(got)
	if err != nil {
		t.Fatal(err)
	}
	if parsed.Host != "climate.weather.gc.ca" || parsed.Path != "/climate_data/bulk_data_e.html" {
		t.Fatalf("unexpected endpoint: %s", got)
	}
	query := parsed.Query()
	want := map[string]string{"format": "csv", "stationID": "5415", "Year": "2024", "Month": "1", "Day": "1", "timeframe": "1", "submit": "Download Data"}
	for key, value := range want {
		if query.Get(key) != value {
			t.Errorf("query %s = %q, want %q", key, query.Get(key), value)
		}
	}
}

func TestHourlyWeatherURLRejectsInvalidStationAndPeriod(t *testing.T) {
	for _, input := range []struct {
		station string
		year    int
		month   int
	}{
		{"", 2024, 1}, {"0", 2024, 1}, {"abc", 2024, 1}, {"5415", 2024, 0}, {"5415", 2024, 13}, {"5415", 1839, 1}, {"5415", 9999, 1},
	} {
		if _, err := hourlyWeatherURL(input.station, input.year, input.month); err == nil {
			t.Errorf("hourlyWeatherURL(%q, %d, %d) succeeded", input.station, input.year, input.month)
		}
	}
}

func writeZip(t *testing.T, destination string, members map[string]string) {
	t.Helper()
	file, err := os.Create(destination)
	if err != nil {
		t.Fatal(err)
	}
	writer := zip.NewWriter(file)
	for name, contents := range members {
		entry, err := writer.Create(name)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := entry.Write([]byte(contents)); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestExtractArchiveWritesMembersAndHashManifest(t *testing.T) {
	root := t.TempDir()
	archivePath := filepath.Join(root, "trips.zip")
	writeZip(t, archivePath, map[string]string{"2024/trips.csv": "start,origin\n2024-01-01,A\n", "README.txt": "source notes"})
	output := filepath.Join(root, "extracted")
	if err := extractArchive(archivePath, output, "bixi-2024"); err != nil {
		t.Fatal(err)
	}
	contents, err := os.ReadFile(filepath.Join(output, "2024", "trips.csv"))
	if err != nil || string(contents) != "start,origin\n2024-01-01,A\n" {
		t.Fatalf("unexpected extracted contents %q: %v", contents, err)
	}
	manifestBytes, err := os.ReadFile(filepath.Join(output, "extraction.manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	var manifest extractionManifest
	if err := json.Unmarshal(manifestBytes, &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.DatasetID != "bixi-2024" || len(manifest.Members) != 2 || manifest.ArchiveSHA == "" {
		t.Fatalf("unexpected extraction manifest: %+v", manifest)
	}
	if err := extractArchive(archivePath, output, "bixi-2024"); err == nil || !strings.Contains(err.Error(), "refusing to replace") {
		t.Fatalf("expected overwrite protection, got %v", err)
	}
}

func TestExtractArchiveRejectsTraversalAndReservedManifest(t *testing.T) {
	for _, member := range []string{"../escape.csv", "nested/../../escape.csv", "extraction.manifest.json"} {
		t.Run(member, func(t *testing.T) {
			root := t.TempDir()
			archivePath := filepath.Join(root, "bad.zip")
			writeZip(t, archivePath, map[string]string{member: "bad"})
			output := filepath.Join(root, "out")
			if err := extractArchive(archivePath, output, "test"); err == nil {
				t.Fatalf("expected %q to be rejected", member)
			}
			if _, err := os.Stat(output); !os.IsNotExist(err) {
				t.Fatalf("failed extraction published output directory: %v", err)
			}
		})
	}
}
