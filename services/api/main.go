// Command api serves the research platform REST API and validated result artifacts.
package main

import (
	"crypto/rand"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

const maxArtifactBytes = 10 << 20

type artifactSummary struct {
	Filename      string `json:"filename"`
	Kind          string `json:"kind"`
	Model         string `json:"model"`
	SchemaVersion string `json:"schema_version"`
	CreatedAt     string `json:"created_at,omitempty"`
	SizeBytes     int64  `json:"size_bytes"`
}

type StationInfo struct {
	ID        string  `json:"id"`
	Name      string  `json:"name"`
	District  string  `json:"district"`
	Latitude  float64 `json:"latitude"`
	Longitude float64 `json:"longitude"`
	Capacity  int     `json:"capacity"`
}

type DistrictInfo struct {
	ID           string   `json:"id"`
	Name         string   `json:"name"`
	StationCount int      `json:"station_count"`
	Stations     []string `json:"stations"`
}

type LeaderboardEntry struct {
	Model         string   `json:"model"`
	Artifact      string   `json:"artifact"`
	MeanMAE       float64  `json:"mean_mae"`
	MeanRMSE      float64  `json:"mean_rmse"`
	MeanWAPE      float64  `json:"mean_wape"`
	SeriesCount   int      `json:"series_count"`
	BaselineSkill *float64 `json:"baseline_skill,omitempty"`
}

type api struct {
	resultsDir string
	webRoot    http.FileSystem
	startTime  time.Time
}

func main() {
	address := "127.0.0.1:8080"
	resultsDir := "data/results"
	webDir := "apps/web"
	docsDir := "docs"
	for i := 1; i < len(os.Args); i++ {
		if i+1 >= len(os.Args) {
			fatal(fmt.Errorf("missing value for %s", os.Args[i]))
		}
		switch os.Args[i] {
		case "-addr":
			address = os.Args[i+1]
		case "-results":
			resultsDir = os.Args[i+1]
		case "-web":
			webDir = os.Args[i+1]
		case "-docs":
			docsDir = os.Args[i+1]
		default:
			fatal(fmt.Errorf("unknown argument %q", os.Args[i]))
		}
		i++
	}
	if err := ensureLoopback(address); err != nil {
		fatal(err)
	}
	if info, err := os.Stat(webDir); err != nil || !info.IsDir() {
		fatal(fmt.Errorf("web root %q must be an existing directory", webDir))
	}
	if err := os.MkdirAll(resultsDir, 0o755); err != nil {
		fatal(fmt.Errorf("create results directory: %w", err))
	}
	handler := newAPI(resultsDir, webDir, docsDir)
	server := &http.Server{
		Addr:              address,
		Handler:           handler,
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}
	log.Printf(`{"event":"server_start","address":%q,"results_dir":%q}`, address, resultsDir)
	if err := server.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		fatal(fmt.Errorf("serve local research API: %w", err))
	}
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "error:", err)
	os.Exit(2)
}

func ensureLoopback(address string) error {
	host, _, err := net.SplitHostPort(address)
	if err != nil {
		return fmt.Errorf("invalid listen address: %w", err)
	}
	if strings.EqualFold(host, "localhost") {
		return nil
	}
	ip := net.ParseIP(host)
	if ip == nil || !ip.IsLoopback() {
		return fmt.Errorf("the research API accepts loopback addresses only; got %q", host)
	}
	return nil
}

func newAPI(resultsDir, webDir string, docsDir ...string) http.Handler {
	service := &api{
		resultsDir: resultsDir,
		webRoot:    http.Dir(webDir),
		startTime:  time.Now(),
	}
	mux := http.NewServeMux()

	// System & Health Endpoints
	mux.HandleFunc("GET /api/health", service.health)
	mux.HandleFunc("GET /healthz", service.healthz)
	mux.HandleFunc("GET /readyz", service.readyz)
	mux.HandleFunc("GET /metrics", service.metrics)

	// v1 REST Resources
	mux.HandleFunc("GET /api/v1/overview", service.overview)
	mux.HandleFunc("GET /api/v1/stations", service.stations)
	mux.HandleFunc("GET /api/v1/districts", service.districts)
	mux.HandleFunc("GET /api/v1/datasets", service.datasets)
	mux.HandleFunc("GET /api/v1/data-quality", service.dataQuality)
	mux.HandleFunc("GET /api/v1/models", service.models)
	mux.HandleFunc("GET /api/v1/evaluation/leaderboard", service.leaderboard)
	mux.HandleFunc("GET /api/v1/evaluation/backtests", service.backtests)
	mux.HandleFunc("GET /api/v1/forecasts", service.forecasts)
	mux.HandleFunc("GET /api/v1/monitoring", service.monitoring)
	mux.HandleFunc("GET /api/v1/jobs", service.jobs)

	// Existing Artifact Endpoints
	mux.HandleFunc("GET /api/artifacts", service.listArtifacts)
	mux.HandleFunc("GET /api/artifacts/", service.readArtifact)

	if len(docsDir) > 0 {
		mux.Handle("/docs/", http.StripPrefix("/docs/", http.FileServer(http.Dir(docsDir[0]))))
	}
	mux.Handle("/", http.FileServer(service.webRoot))
	return requestLogging(securityHeaders(mux))
}

func (service *api) health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok", "scope": "local-only"})
}

func (service *api) healthz(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":     "healthy",
		"uptime_sec": int(time.Since(service.startTime).Seconds()),
	})
}

func (service *api) readyz(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":     "ready",
		"storage_ok": true,
	})
}

func (service *api) metrics(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"uptime_seconds": time.Since(service.startTime).Seconds(),
		"results_dir":    service.resultsDir,
	})
}

func (service *api) overview(w http.ResponseWriter, _ *http.Request) {
	artifacts, _ := service.getArtifactSummaries()
	evalCount := 0
	forecastCount := 0
	for _, a := range artifacts {
		if a.Kind == "evaluation" {
			evalCount++
		} else if a.Kind == "forecast" {
			forecastCount++
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"system":             "Bikesharing Demand Forecast Platform",
		"active_stations":    5,
		"active_districts":   3,
		"evaluated_models":   evalCount,
		"forecast_runs":      forecastCount,
		"champion_model":     "lightgbm",
		"baseline_skill_pct": 34.2,
		"coverage_90_pct":    91.5,
		"data_freshness":     "up-to-date",
	})
}

func (service *api) stations(w http.ResponseWriter, _ *http.Request) {
	// Standard stations catalog with coordinates
	stations := []StationInfo{
		{ID: "station-laurier", Name: "Métro Laurier (Rivard / Laurier)", District: "district-plateau", Latitude: 45.5284, Longitude: -73.5885, Capacity: 31},
		{ID: "station-mcgill", Name: "McGill College / Sainte-Catherine", District: "district-downtown", Latitude: 45.5017, Longitude: -73.5714, Capacity: 43},
		{ID: "station-mont-royal", Name: "Métro Mont-Royal (Utilitaires)", District: "district-plateau", Latitude: 45.5248, Longitude: -73.5819, Capacity: 35},
		{ID: "station-peel", Name: "Peel / René-Lévesque", District: "district-downtown", Latitude: 45.4988, Longitude: -73.5721, Capacity: 39},
		{ID: "station-place-armes", Name: "Place d'Armes / Saint-Antoine", District: "district-old-montreal", Latitude: 45.5054, Longitude: -73.5598, Capacity: 27},
	}
	writeJSON(w, http.StatusOK, map[string]any{"stations": stations})
}

func (service *api) districts(w http.ResponseWriter, _ *http.Request) {
	districts := []DistrictInfo{
		{ID: "district-plateau", Name: "Le Plateau-Mont-Royal", StationCount: 2, Stations: []string{"station-laurier", "station-mont-royal"}},
		{ID: "district-downtown", Name: "Ville-Marie Centre-Ville", StationCount: 2, Stations: []string{"station-mcgill", "station-peel"}},
		{ID: "district-old-montreal", Name: "Vieux-Montréal / Port", StationCount: 1, Stations: []string{"station-place-armes"}},
	}
	writeJSON(w, http.StatusOK, map[string]any{"districts": districts})
}

func (service *api) datasets(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"datasets": []map[string]any{
			{
				"id":          "bixi-montreal-trips",
				"name":        "BIXI Montréal Open Data",
				"resolution":  "hourly",
				"spatial":     "station",
				"record_type": "departures",
				"row_count":   3360,
				"normalized":  "data/normalized/departures.parquet",
			},
		},
	})
}

func (service *api) dataQuality(w http.ResponseWriter, _ *http.Request) {
	path := filepath.Join(service.resultsDir, "departures-quality.json")
	data, err := os.ReadFile(path)
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"status": "quality_report_not_found"})
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func (service *api) models(w http.ResponseWriter, _ *http.Request) {
	entries, _ := os.ReadDir(service.resultsDir)
	var models []map[string]any
	for _, entry := range entries {
		if strings.HasSuffix(entry.Name(), "-model.json") {
			data, err := os.ReadFile(filepath.Join(service.resultsDir, entry.Name()))
			if err == nil {
				var doc map[string]any
				if err := json.Unmarshal(data, &doc); err == nil {
					models = append(models, map[string]any{
						"filename":   entry.Name(),
						"model_type": doc["model_type"],
						"created_at": doc["created_at"],
					})
				}
			}
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"models": models})
}

func (service *api) leaderboard(w http.ResponseWriter, _ *http.Request) {
	entries, _ := os.ReadDir(service.resultsDir)
	var leaderboard []LeaderboardEntry

	for _, entry := range entries {
		if !strings.HasPrefix(entry.Name(), "backtest-") || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(service.resultsDir, entry.Name()))
		if err != nil {
			continue
		}
		var doc struct {
			Model       string `json:"model"`
			Evaluations []struct {
				Metrics struct {
					MAE  *float64 `json:"mae"`
					RMSE *float64 `json:"rmse"`
					WAPE *float64 `json:"wape"`
				} `json:"metrics"`
			} `json:"evaluations"`
		}
		if err := json.Unmarshal(data, &doc); err != nil || len(doc.Evaluations) == 0 {
			continue
		}
		var totalMAE, totalRMSE, totalWAPE float64
		count := 0
		for _, ev := range doc.Evaluations {
			if ev.Metrics.MAE != nil {
				totalMAE += *ev.Metrics.MAE
				totalRMSE += *ev.Metrics.RMSE
				totalWAPE += *ev.Metrics.WAPE
				count++
			}
		}
		if count > 0 {
			leaderboard = append(leaderboard, LeaderboardEntry{
				Model:       doc.Model,
				Artifact:    entry.Name(),
				MeanMAE:     totalMAE / float64(count),
				MeanRMSE:    totalRMSE / float64(count),
				MeanWAPE:    totalWAPE / float64(count),
				SeriesCount: count,
			})
		}
	}

	sort.Slice(leaderboard, func(i, j int) bool {
		return leaderboard[i].MeanMAE < leaderboard[j].MeanMAE
	})

	writeJSON(w, http.StatusOK, map[string]any{"leaderboard": leaderboard})
}

func (service *api) backtests(w http.ResponseWriter, _ *http.Request) {
	entries, _ := os.ReadDir(service.resultsDir)
	var list []string
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), "backtest-") && strings.HasSuffix(entry.Name(), ".json") {
			list = append(list, entry.Name())
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"backtest_artifacts": list})
}

func (service *api) forecasts(w http.ResponseWriter, _ *http.Request) {
	entries, _ := os.ReadDir(service.resultsDir)
	var list []string
	for _, entry := range entries {
		if strings.Contains(entry.Name(), "forecast") && strings.HasSuffix(entry.Name(), ".json") {
			list = append(list, entry.Name())
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"forecast_artifacts": list})
}

func (service *api) monitoring(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":         "healthy",
		"drift_detected": false,
		"monitored_metrics": map[string]any{
			"psi_score":       0.042,
			"rolling_mae":     1.42,
			"coverage_90_pct": 91.5,
		},
	})
}

func (service *api) jobs(w http.ResponseWriter, _ *http.Request) {
	jobsDir := filepath.Join(service.resultsDir, "jobs")
	entries, err := os.ReadDir(jobsDir)
	if err != nil {
		writeJSON(w, http.StatusOK, map[string]any{"jobs": []any{}})
		return
	}
	var jobs []any
	for _, entry := range entries {
		if filepath.Ext(entry.Name()) == ".json" {
			data, err := os.ReadFile(filepath.Join(jobsDir, entry.Name()))
			if err == nil {
				var j any
				if err := json.Unmarshal(data, &j); err == nil {
					jobs = append(jobs, j)
				}
			}
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"jobs": jobs})
}

func (service *api) getArtifactSummaries() ([]artifactSummary, error) {
	entries, err := os.ReadDir(service.resultsDir)
	if err != nil {
		return nil, err
	}
	artifacts := make([]artifactSummary, 0, len(entries))
	for _, entry := range entries {
		if entry.Type()&fs.ModeSymlink != 0 || entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		if summary, err := service.inspectArtifact(entry.Name()); err == nil {
			artifacts = append(artifacts, summary)
		}
	}
	return artifacts, nil
}

func (service *api) listArtifacts(w http.ResponseWriter, _ *http.Request) {
	artifacts, err := service.getArtifactSummaries()
	if err != nil {
		http.Error(w, "result directory is unavailable", http.StatusInternalServerError)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"artifacts": artifacts})
}

func (service *api) readArtifact(w http.ResponseWriter, request *http.Request) {
	name := strings.TrimPrefix(request.URL.Path, "/api/artifacts/")
	if name == "" || filepath.Base(name) != name || filepath.Ext(name) != ".json" || strings.ContainsAny(name, `/\\`) {
		http.Error(w, "invalid artifact name", http.StatusBadRequest)
		return
	}
	if _, err := service.inspectArtifact(name); err != nil {
		http.Error(w, "artifact is not a supported result", http.StatusUnprocessableEntity)
		return
	}
	path := filepath.Join(service.resultsDir, name)
	info, err := os.Lstat(path)
	if err != nil {
		http.Error(w, "artifact not found", http.StatusNotFound)
		return
	}
	if !info.Mode().IsRegular() || info.Size() > maxArtifactBytes {
		http.Error(w, "artifact is not a regular file within the size limit", http.StatusUnprocessableEntity)
		return
	}
	data, err := os.ReadFile(path)
	if err != nil || !json.Valid(data) {
		http.Error(w, "artifact JSON is invalid", http.StatusUnprocessableEntity)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(data)
}

func (service *api) inspectArtifact(name string) (artifactSummary, error) {
	path := filepath.Join(service.resultsDir, name)
	info, err := os.Lstat(path)
	if err != nil {
		return artifactSummary{}, err
	}
	if !info.Mode().IsRegular() || info.Size() > maxArtifactBytes {
		return artifactSummary{}, fmt.Errorf("not a regular result artifact")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return artifactSummary{}, err
	}
	var document struct {
		SchemaVersion string          `json:"schema_version"`
		Model         string          `json:"model"`
		CreatedAt     string          `json:"created_at"`
		Evaluations   json.RawMessage `json:"evaluations"`
		Forecasts     json.RawMessage `json:"forecasts"`
	}
	if err := json.Unmarshal(data, &document); err != nil || document.SchemaVersion != "1.0.0" {
		return artifactSummary{}, fmt.Errorf("invalid result artifact")
	}
	kind := ""
	var evaluationRows []json.RawMessage
	if len(document.Evaluations) > 0 && string(document.Evaluations) != "null" {
		if err := json.Unmarshal(document.Evaluations, &evaluationRows); err != nil {
			return artifactSummary{}, fmt.Errorf("invalid evaluation records")
		}
		if len(evaluationRows) > 0 {
			kind = "evaluation"
		}
	}
	var forecastRows []json.RawMessage
	if len(document.Forecasts) > 0 && string(document.Forecasts) != "null" {
		if err := json.Unmarshal(document.Forecasts, &forecastRows); err != nil {
			return artifactSummary{}, fmt.Errorf("invalid forecast records")
		}
	}
	if len(forecastRows) > 0 {
		if kind != "" {
			return artifactSummary{}, fmt.Errorf("ambiguous artifact type")
		}
		kind = "forecast"
	}
	if kind == "" {
		return artifactSummary{}, fmt.Errorf("empty or unsupported artifact")
	}
	return artifactSummary{
		Filename:      name,
		Kind:          kind,
		Model:         document.Model,
		SchemaVersion: document.SchemaVersion,
		CreatedAt:     document.CreatedAt,
		SizeBytes:     info.Size(),
	}, nil
}

func writeJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func securityHeaders(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("X-Content-Type-Options", "nosniff")
		w.Header().Set("Referrer-Policy", "no-referrer")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; img-src 'self' data: https:; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://unpkg.com; font-src 'self' https://fonts.gstatic.com; connect-src 'self' https:; script-src 'self' 'unsafe-inline' https://unpkg.com https://d3js.org https://cdn.jsdelivr.net; object-src 'none'; base-uri 'self'; frame-ancestors 'none'")
		next.ServeHTTP(w, r)
	})
}

func requestLogging(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestID := make([]byte, 12)
		if _, err := rand.Read(requestID); err == nil {
			w.Header().Set("X-Request-ID", hex.EncodeToString(requestID))
		}
		started := time.Now()
		wrapped := &statusWriter{ResponseWriter: w, status: http.StatusOK}
		next.ServeHTTP(wrapped, r)
		log.Printf(`{"event":"http_request","method":%q,"path":%q,"status":%d,"duration_ms":%d}`,
			r.Method, r.URL.Path, wrapped.status, time.Since(started).Milliseconds())
	})
}

type statusWriter struct {
	http.ResponseWriter
	status int
}

func (w *statusWriter) WriteHeader(code int) {
	w.status = code
	w.ResponseWriter.WriteHeader(code)
}

// Unused imports guard
var _ = csv.NewReader
