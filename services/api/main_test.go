package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestHealthAndArtifactRoutes(t *testing.T) {
	root := t.TempDir()
	results := filepath.Join(root, "results")
	web := filepath.Join(root, "web")
	if err := os.MkdirAll(results, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(web, 0o755); err != nil {
		t.Fatal(err)
	}
	artifact := `{"schema_version":"1.0.0","model":"seasonal_naive","created_at":"2026-11-28T00:00:00Z","evaluations":[{}]}`
	if err := os.WriteFile(filepath.Join(results, "backtest.json"), []byte(artifact), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(results, "invalid.json"), []byte("not json"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(web, "index.html"), []byte("viewer"), 0o600); err != nil {
		t.Fatal(err)
	}
	handler := newAPI(results, web)

	health := httptest.NewRecorder()
	handler.ServeHTTP(health, httptest.NewRequest(http.MethodGet, "/api/health", nil))
	if health.Code != http.StatusOK || !strings.Contains(health.Body.String(), `"scope":"local-only"`) {
		t.Fatalf("unexpected health response: %d %s", health.Code, health.Body.String())
	}
	if health.Header().Get("X-Content-Type-Options") != "nosniff" || health.Header().Get("X-Request-ID") == "" {
		t.Fatalf("security or request metadata headers missing: %v", health.Header())
	}

	listed := httptest.NewRecorder()
	handler.ServeHTTP(listed, httptest.NewRequest(http.MethodGet, "/api/artifacts", nil))
	var response struct {
		Artifacts []artifactSummary `json:"artifacts"`
	}
	if err := json.Unmarshal(listed.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	if len(response.Artifacts) != 1 || response.Artifacts[0].Filename != "backtest.json" || response.Artifacts[0].Kind != "evaluation" {
		t.Fatalf("unexpected artifact listing: %+v", response.Artifacts)
	}

	read := httptest.NewRecorder()
	handler.ServeHTTP(read, httptest.NewRequest(http.MethodGet, "/api/artifacts/backtest.json", nil))
	if read.Code != http.StatusOK || !json.Valid(read.Body.Bytes()) {
		t.Fatalf("unexpected artifact response: %d %s", read.Code, read.Body.String())
	}
	traversal := httptest.NewRecorder()
	handler.ServeHTTP(traversal, httptest.NewRequest(http.MethodGet, "/api/artifacts/%2e%2e%2fsecret.json", nil))
	if traversal.Code != http.StatusBadRequest {
		t.Fatalf("expected traversal to be rejected, got %d", traversal.Code)
	}

	// Test new v1 resources
	v1Overview := httptest.NewRecorder()
	handler.ServeHTTP(v1Overview, httptest.NewRequest(http.MethodGet, "/api/v1/overview", nil))
	if v1Overview.Code != http.StatusOK || !strings.Contains(v1Overview.Body.String(), "Bikesharing Demand Forecast") {
		t.Fatalf("unexpected overview response: %d %s", v1Overview.Code, v1Overview.Body.String())
	}

	v1Stations := httptest.NewRecorder()
	handler.ServeHTTP(v1Stations, httptest.NewRequest(http.MethodGet, "/api/v1/stations", nil))
	if v1Stations.Code != http.StatusOK || !strings.Contains(v1Stations.Body.String(), "station-laurier") {
		t.Fatalf("unexpected stations response: %d %s", v1Stations.Code, v1Stations.Body.String())
	}

	healthz := httptest.NewRecorder()
	handler.ServeHTTP(healthz, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if healthz.Code != http.StatusOK || !strings.Contains(healthz.Body.String(), "healthy") {
		t.Fatalf("unexpected healthz response: %d %s", healthz.Code, healthz.Body.String())
	}
}

func TestEnsureLoopbackRejectsExternalBindings(t *testing.T) {
	for _, address := range []string{"0.0.0.0:8080", "192.0.2.10:8080", ":8080"} {
		if err := ensureLoopback(address); err == nil {
			t.Errorf("expected %s to be rejected", address)
		}
	}
	for _, address := range []string{"127.0.0.1:8080", "[::1]:8080", "localhost:8080"} {
		if err := ensureLoopback(address); err != nil {
			t.Errorf("expected %s to be accepted, got %v", address, err)
		}
	}
}
