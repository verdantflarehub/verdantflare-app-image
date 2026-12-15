package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func cleanupRequest(t *testing.T, s *Server, items []cleanupItem) map[string]int {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"items": items})
	req := httptest.NewRequest("POST", cleanupPath, bytes.NewReader(body))
	req.Header.Set("X-User-Id", "u")
	req.Header.Set("X-Organization-Id", "o")
	req.Header.Set("X-Project-Id", "p")
	w := httptest.NewRecorder()
	s.ServeHTTP(w, req)
	var got map[string]int
	if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &got) != nil {
		t.Fatal(w.Code, w.Body.String())
	}
	return got
}

func cleanupServer(t *testing.T) *Server {
	s := NewServer(ImageMossSpec())
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, ".moss-output", "p"), 0755); err != nil {
		t.Fatal(err)
	}
	s.Projects = &AppProjectClient{ArtifactRoot: root}
	return s
}

func cleanupRecord(id, status string) TaskRecord {
	return TaskRecord{TaskID: id, Status: status, AppID: "image-moss", UserID: "u", OrganizationID: "o", ProjectID: "p", UpdatedAt: time.Now().Add(-time.Hour).UTC().Format(time.RFC3339)}
}

func TestCleanupIsolationRecoveryAndReplay(t *testing.T) {
	s := cleanupServer(t)
	var items []cleanupItem
	for _, id := range []string{"failed", "late", "foreign", "otherProject", "otherOrg", "changed", "unknown", "active", "outputRef"} {
		rec := cleanupRecord(id, "failed")
		switch id {
		case "foreign":
			rec.UserID = "user2"
		case "otherProject":
			rec.ProjectID = "p2"
		case "otherOrg":
			rec.OrganizationID = "org2"
		case "unknown", "late":
			rec.Status = "queued"
		case "active":
			rec.Status = "running"
			rec.UpdatedAt = nowRFC3339()
		case "outputRef":
			rec.OutputArtifactID = "existing"
		}
		kind := "failed"
		if rec.Status != "failed" {
			kind = "review"
		}
		items = append(items, cleanupItem{id, kind, rec.UpdatedAt})
		if id == "changed" {
			rec.Status = "succeeded"
		}
		s.tasks = append(s.tasks, rec)
	}
	var pic bytes.Buffer
	if err := png.Encode(&pic, image.NewRGBA(image.Rect(0, 0, 4, 4))); err != nil {
		t.Fatal(err)
	}
	out := AppProjectClient{ArtifactRoot: filepath.Join(s.Projects.ArtifactRoot, ".moss-output")}
	if _, err := out.SaveOutputArtifact(context.Background(), "u", "o", "p", "", "late", pic.Bytes(), map[string]any{"engine": "moss-image"}); err != nil {
		t.Fatal(err)
	}
	got := cleanupRequest(t, s, items)
	if got["removed"] != 1 || got["recovered"] != 1 || got["kept"] != 7 || !s.tasks[0].GalleryHidden || s.tasks[1].Status != "succeeded" || s.tasks[1].OutputArtifactID == "" {
		t.Fatal(got, s.tasks)
	}
	if got := cleanupRequest(t, s, items); got["kept"] != 9 {
		t.Fatal(got)
	}
	req := httptest.NewRequest("GET", "/api/v1/tasks", nil)
	req.Header.Set("X-User-Id", "u")
	req.Header.Set("X-Organization-Id", "o")
	w := httptest.NewRecorder()
	s.ServeHTTP(w, req)
	var list struct{ Items []TaskRecord }
	if json.Unmarshal(w.Body.Bytes(), &list) != nil || len(list.Items) != 7 {
		t.Fatal(w.Body.String())
	}
	for _, rec := range list.Items {
		if rec.TaskID == "failed" || rec.UserID != "u" && rec.CleanupKind != "" {
			t.Fatal(rec)
		}
	}
}

type idleRuntime struct{}

func (idleRuntime) Forward(_ context.Context, method, path string, _ []byte) (int, []byte, error) {
	if method != "GET" || path != "status" {
		return 405, nil, nil
	}
	return 200, []byte(`{"appId":"image-moss","readyReplicas":0,"desiredReplicas":0}`), nil
}
func TestCleanupLeaseAndIdleQueue(t *testing.T) {
	s := cleanupServer(t)
	s.Runtime = idleRuntime{}
	scheduler := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/internal/v1/gpu-scheduler/leases":
			w.Write([]byte(`{"leases":[]}`))
		case "/internal/v1/gpu-scheduler/leases/expired":
			w.Write([]byte(`{"state":"expired","lease_id":"expired","holder_task_id":"old","holder_app_id":"image-moss"}`))
		default:
			w.Write([]byte(`{"state":"running","lease_id":"active","holder_task_id":"live","holder_app_id":"image-moss"}`))
		}
	}))
	defer scheduler.Close()
	token := filepath.Join(t.TempDir(), "token")
	if err := os.WriteFile(token, []byte("test"), 0600); err != nil {
		t.Fatal(err)
	}
	s.SRExecutor = &ImageSRExecutor{Leases: &HTTPSchedulerLeaseClient{TokenPath: token, HolderAppID: "image-moss", BaseURL: scheduler.URL, HTTPClient: scheduler.Client()}}
	s.tasks = []TaskRecord{cleanupRecord("old", "running"), cleanupRecord("live", "running"), cleanupRecord("orphan", "queued")}
	s.tasks[0].Result = map[string]any{"lease_id": "expired"}
	s.tasks[1].Result = map[string]any{"lease_id": "active"}
	var items []cleanupItem
	for _, rec := range s.tasks {
		items = append(items, cleanupItem{rec.TaskID, "review", rec.UpdatedAt})
	}
	if got := cleanupRequest(t, s, items); got["removed"] != 2 || s.tasks[1].GalleryHidden || cleanupKind(s.tasks[1]) != "" {
		t.Fatal(got, s.tasks)
	}
}

func TestCleanupConcurrentCompletionAndQueueCancel(t *testing.T) {
	s := cleanupServer(t)
	old := cleanupRecord("old", "queued")
	s.tasks = []TaskRecord{old}
	e := &ImageSRExecutor{}
	e.slotMu.Lock()
	defer e.slotMu.Unlock()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := e.RunTask(ctx, s, old, nil); err == nil || s.tasks[0].ErrorCode != "QUEUE_CANCELED" {
		t.Fatal(err, s.tasks)
	}
	before := s.tasks[0]
	s.tasks[0].Status = "succeeded"
	if s.applyCleanup(context.Background(), before, old) {
		t.Fatal("overwrote newer result")
	}
}

func TestCleanupLedgerCompareAndSwap(t *testing.T) {
	s := cleanupServer(t)
	ctx := context.Background()
	pg, err := NewPostgresTaskStore(ctx, &fakePGDB{}, "app_image_moss")
	if err != nil {
		t.Fatal(err)
	}
	s.Store = pg
	old := cleanupRecord("failure", "failed")
	old.CreatedAt = old.UpdatedAt
	_, _, err = pg.CreateOrReplay(ctx, func(int64) TaskRecord { return old }, "o", "p", "", "")
	if err != nil {
		t.Fatal(err)
	}
	items := []cleanupItem{{old.TaskID, "failed", old.UpdatedAt}}
	if got := cleanupRequest(t, s, items); got["removed"] != 1 {
		t.Fatal(got)
	}
	rec, ok, err := pg.Get(ctx, "o", old.TaskID)
	if !ok || err != nil || !rec.GalleryHidden {
		t.Fatal(rec, err)
	}
	rec.Status = "succeeded"
	rec.GalleryHidden = false
	rec.OutputArtifactID = "late"
	if err := pg.Update(ctx, rec); err != nil {
		t.Fatal(err)
	}
	if s.applyCleanup(ctx, old, old) {
		t.Fatal("stale update accepted")
	}
	if got := cleanupRequest(t, s, items); got["kept"] != 1 {
		t.Fatal(got)
	}
}
