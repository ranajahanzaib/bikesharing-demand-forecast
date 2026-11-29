package main

import (
	"context"
	"os"
	"testing"
	"time"
)

func TestFileStoreSaveAndGet(t *testing.T) {
	tmpDir, err := os.MkdirTemp("", "orchestrator-test-*")
	if err != nil {
		t.Fatalf("failed to create temp dir: %v", err)
	}
	defer os.RemoveAll(tmpDir)

	store, err := NewFileStore(tmpDir)
	if err != nil {
		t.Fatalf("failed to create file store: %v", err)
	}

	job := &Job{
		ID:        "job-12345",
		Type:      "test_pipeline",
		Status:    StatusPending,
		CreatedAt: time.Now(),
		Stages: []Stage{
			{Name: "step-1", Command: "echo", Args: []string{"hello"}},
		},
	}

	if err := store.Save(job); err != nil {
		t.Fatalf("failed to save job: %v", err)
	}

	retrieved, err := store.Get("job-12345")
	if err != nil {
		t.Fatalf("failed to get job: %v", err)
	}

	if retrieved.ID != job.ID {
		t.Errorf("expected job ID %q, got %q", job.ID, retrieved.ID)
	}
	if retrieved.Status != StatusPending {
		t.Errorf("expected status %v, got %v", StatusPending, retrieved.Status)
	}

	list, err := store.List()
	if err != nil {
		t.Fatalf("failed to list jobs: %v", err)
	}
	if len(list) != 1 {
		t.Fatalf("expected 1 job, got %d", len(list))
	}
}

func TestOrchestratorExecution(t *testing.T) {
	tmpDir, err := os.MkdirTemp("", "orchestrator-exec-*")
	if err != nil {
		t.Fatalf("failed to create temp dir: %v", err)
	}
	defer os.RemoveAll(tmpDir)

	store, err := NewFileStore(tmpDir)
	if err != nil {
		t.Fatalf("failed to create file store: %v", err)
	}

	orch := NewOrchestrator(store)

	job := &Job{
		ID:        "exec-test-1",
		Type:      "unit_test",
		Status:    StatusPending,
		CreatedAt: time.Now(),
		Stages: []Stage{
			{Name: "step-echo", Command: "echo", Args: []string{"testing execution"}},
		},
	}

	ctx := context.Background()
	if err := orch.RunPipeline(ctx, job); err != nil {
		t.Fatalf("pipeline execution failed: %v", err)
	}

	if job.Status != StatusCompleted {
		t.Errorf("expected job status completed, got %v", job.Status)
	}

	retrieved, err := store.Get(job.ID)
	if err != nil {
		t.Fatalf("failed to retrieve job: %v", err)
	}
	if retrieved.Status != StatusCompleted {
		t.Errorf("expected retrieved status completed, got %v", retrieved.Status)
	}
	if len(retrieved.Stages) != 1 || retrieved.Stages[0].Status != "completed" {
		t.Errorf("expected stage completed, got %+v", retrieved.Stages)
	}
}
