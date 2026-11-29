// Command orchestrator provides lightweight durable job orchestration for the forecasting engine.
package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"sync"
	"time"
)

type JobStatus string

const (
	StatusPending   JobStatus = "pending"
	StatusRunning   JobStatus = "running"
	StatusCompleted JobStatus = "completed"
	StatusFailed    JobStatus = "failed"
)

type Stage struct {
	Name     string   `json:"name"`
	Command  string   `json:"command"`
	Args     []string `json:"args"`
	Duration int64    `json:"duration_ms,omitempty"`
	Status   string   `json:"status"`
	Error    string   `json:"error,omitempty"`
}

type Job struct {
	ID        string    `json:"id"`
	Type      string    `json:"type"`
	Status    JobStatus `json:"status"`
	Stages    []Stage   `json:"stages"`
	CreatedAt time.Time `json:"created_at"`
	StartedAt time.Time `json:"started_at,omitempty"`
	EndedAt   time.Time `json:"ended_at,omitempty"`
	Error     string    `json:"error,omitempty"`
}

type Store interface {
	Save(job *Job) error
	Get(id string) (*Job, error)
	List() ([]*Job, error)
}

type FileStore struct {
	dir string
	mu  sync.RWMutex
}

func NewFileStore(dir string) (*FileStore, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	return &FileStore{dir: dir}, nil
}

func (s *FileStore) Save(job *Job) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	data, err := json.MarshalIndent(job, "", "  ")
	if err != nil {
		return err
	}
	path := filepath.Join(s.dir, fmt.Sprintf("%s.json", job.ID))
	tmp := fmt.Sprintf("%s.tmp", path)
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func (s *FileStore) Get(id string) (*Job, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	path := filepath.Join(s.dir, fmt.Sprintf("%s.json", id))
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var job Job
	if err := json.Unmarshal(data, &job); err != nil {
		return nil, err
	}
	return &job, nil
}

func (s *FileStore) List() ([]*Job, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return nil, err
	}
	var jobs []*Job
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		data, err := os.ReadFile(filepath.Join(s.dir, entry.Name()))
		if err != nil {
			continue
		}
		var j Job
		if err := json.Unmarshal(data, &j); err == nil {
			jobs = append(jobs, &j)
		}
	}
	return jobs, nil
}

type Orchestrator struct {
	store Store
}

func NewOrchestrator(store Store) *Orchestrator {
	return &Orchestrator{store: store}
}

func (o *Orchestrator) RunPipeline(ctx context.Context, job *Job) error {
	job.Status = StatusRunning
	job.StartedAt = time.Now()
	_ = o.store.Save(job)

	for i := range job.Stages {
		stage := &job.Stages[i]
		stage.Status = "running"
		_ = o.store.Save(job)

		started := time.Now()
		cmd := exec.CommandContext(ctx, stage.Command, stage.Args...)
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr

		log.Printf(`{"event":"stage_start","job_id":%q,"stage":%q,"cmd":%q}`, job.ID, stage.Name, stage.Command)
		if err := cmd.Run(); err != nil {
			stage.Status = "failed"
			stage.Duration = time.Since(started).Milliseconds()
			stage.Error = err.Error()
			job.Status = StatusFailed
			job.Error = fmt.Sprintf("stage %q failed: %v", stage.Name, err)
			job.EndedAt = time.Now()
			_ = o.store.Save(job)
			return err
		}

		stage.Status = "completed"
		stage.Duration = time.Since(started).Milliseconds()
		_ = o.store.Save(job)
	}

	job.Status = StatusCompleted
	job.EndedAt = time.Now()
	return o.store.Save(job)
}

func generateID() string {
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

func buildStandardPipeline() *Job {
	return &Job{
		ID:        generateID(),
		Type:      "end_to_end_forecasting",
		Status:    StatusPending,
		CreatedAt: time.Now(),
		Stages: []Stage{
			{
				Name:    "data-preparation",
				Command: "cargo",
				Args: []string{
					"run", "-p", "data-preparation", "--",
					"--input", "data/processed/departures.csv",
					"--output", "data/normalized/departures.parquet",
					"--quality-report", "data/results/departures-quality.json",
					"--timezone", "America/Montreal",
					"--resolution", "hourly",
					"--target-column", "count",
					"--overwrite",
				},
			},
			{
				Name:    "feature-extraction",
				Command: ".venv/bin/python",
				Args: []string{
					"-m", "bikeshare_forecast", "extract-features",
					"--input", "data/normalized/departures.parquet",
					"--output", "data/results/features.json",
					"--lags", "1,2,3,24,48,168",
					"--rolling-means", "3,6,24,168",
					"--overwrite",
				},
			},
			{
				Name:    "train-lightgbm",
				Command: ".venv/bin/python",
				Args: []string{
					"-m", "bikeshare_forecast", "train-lightgbm",
					"--features", "data/results/features.json",
					"--output", "data/results/lightgbm-model.json",
					"--overwrite",
				},
			},
			{
				Name:    "forecast-generation",
				Command: "cargo",
				Args: []string{
					"run", "-p", "model-runtime", "--", "forecast",
					"--series", "data/normalized/departures.parquet",
					"--model", "data/results/lightgbm-model.json",
					"--horizon", "24",
					"--output", "data/results/rust-forecast.json",
					"--overwrite",
				},
			},
		},
	}
}

func main() {
	jobsDir := flag.String("jobs-dir", "data/results/jobs", "directory for persistent job metadata")
	runStandard := flag.Bool("run-pipeline", false, "trigger and execute standard end-to-end pipeline")
	listJobs := flag.Bool("list", false, "list all recorded jobs")
	flag.Parse()

	store, err := NewFileStore(*jobsDir)
	if err != nil {
		log.Fatalf("failed to initialize job store: %v", err)
	}

	orch := NewOrchestrator(store)

	if *listJobs {
		jobs, err := store.List()
		if err != nil {
			log.Fatalf("failed to list jobs: %v", err)
		}
		data, _ := json.MarshalIndent(jobs, "", "  ")
		fmt.Println(string(data))
		return
	}

	if *runStandard {
		job := buildStandardPipeline()
		log.Printf(`{"event":"pipeline_initiated","job_id":%q,"stage_count":%d}`, job.ID, len(job.Stages))
		if err := orch.RunPipeline(context.Background(), job); err != nil {
			log.Fatalf("pipeline execution failed: %v", err)
		}
		log.Printf(`{"event":"pipeline_completed_successfully","job_id":%q}`, job.ID)
		return
	}

	fmt.Println("Usage: orchestrator -jobs-dir <dir> [-run-pipeline] [-list]")
}
