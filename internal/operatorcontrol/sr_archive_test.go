package operatorcontrol

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
)

func pendingSR(t *testing.T) (*Server, TaskRecord, *AppProjectClient) {
	t.Helper()
	c := &AppProjectClient{ArtifactRoot: t.TempDir(), ArtifactToken: "test", ProjectURL: "unused", ProjectToken: "test"}
	s := NewServer(ImageSRSpec())
	s.SRExecutor = &ImageSRExecutor{Projects: c, EngineBaseURL: "unused"}
	s.Authorize = func(context.Context, string, string, string, string, bool) (*ResolvedInput, error) {
		return &ResolvedInput{SHA256: "source"}, nil
	}
	r := TaskRecord{AppID: "image-sr", TaskID: "image-sr-test-0001", UserID: newUUIDv7(), OrganizationID: newUUIDv7(), ProjectID: newUUIDv7(), Status: "archive_pending", IdempotencyKey: "original", ParamsDigest: computeDigest(nil)}
	result, err := c.SaveOutputArtifact(t.Context(), r.UserID, r.OrganizationID, r.ProjectID, "", r.TaskID, []byte("sample"), nil)
	if err != nil {
		t.Fatal(err)
	}
	r.Result = result
	r.OutputArtifactID = result["output_artifact_id"].(string)
	r.Archive = &srArchive{WriteID: newUUIDv7(), CommitID: newUUIDv7(), SourceSHA: "source", Size: 6, SHA: result["sha256"].(string)}
	s.tasks = []TaskRecord{r}
	return s, r, c
}

func TestSRRecovery(t *testing.T) {
	for _, mode := range []string{"lost", "wrong_user", "wrong_sha", "not_ready", "revoked", "corrupt"} {
		t.Run(mode, func(t *testing.T) {
			s, r, c := pendingSR(t)
			ctx := t.Context()
			if _, _, err := s.submitTaskWithOptions(ctx, "mcp", r.UserID, r.OrganizationID, r.ProjectID, "original", "", nil, false); err == nil {
				t.Fatal("missing Station accepted")
			}
			var puts, commits atomic.Int32
			id := newUUIDv7()
			station := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				switch {
				case strings.HasSuffix(req.URL.Path, "generation-originals"):
					var p struct{ Upload map[string]any }
					if json.NewDecoder(req.Body).Decode(&p) != nil || p.Upload["write_id"] != r.Archive.WriteID {
						t.Error("write identity changed")
					}
					state := "prepared"
					if puts.Load() > 0 {
						state = "committed"
					}
					json.NewEncoder(w).Encode(map[string]string{"state": state, "artifact_id": id, "upload_id": id, "version_id": id})
				case req.Method == "PUT":
					puts.Add(1)
				default:
					n := commits.Add(1)
					if puts.Load() == 0 {
						w.WriteHeader(409)
						w.Write([]byte(`{"code":"CONTENT_NOT_READY"}`))
						return
					}
					v := map[string]any{"artifact_id": id, "version_id": id, "store_id": id, "mime": "image/png", "size": 6, "sha256": r.Archive.SHA, "organization_id": r.OrganizationID, "created_by": r.UserID, "source": map[string]string{"kind": "task_output", "project_id": r.ProjectID, "service_id": "image", "run_id": r.TaskID, "task_id": r.Archive.WriteID}}
					if n == 1 {
						switch mode {
						case "lost":
							w.WriteHeader(503)
							return
						case "wrong_user":
							v["created_by"] = "other"
						case "wrong_sha":
							v["sha256"] = "other"
						}
					}
					json.NewEncoder(w).Encode(v)
				}
			}))
			defer station.Close()
			c.ArtifactURL = station.URL
			if _, _, err := s.replaySR(ctx, r, "other", nil); err == nil {
				t.Fatal("wrong user accepted")
			}
			if _, _, err := s.replaySR(ctx, r, r.UserID, &ResolvedInput{SHA256: "different"}); err == nil {
				t.Fatal("source changed")
			}
			if mode == "revoked" {
				s.Authorize = func(context.Context, string, string, string, string, bool) (*ResolvedInput, error) {
					return nil, ErrIdempotencyConflict
				}
			}
			if mode == "corrupt" {
				if err := os.WriteFile(r.Result["local_output_path"].(string), []byte("change"), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if mode != "not_ready" {
				pending, err := s.finishSRArchive(ctx, r, false)
				if err == nil || pending.Status != "archive_pending" || dashboardTask(pending).Result != nil {
					t.Fatal("premature success")
				}
				if mode == "revoked" || mode == "corrupt" {
					if puts.Load() != 0 {
						t.Fatal("uploaded invalid content")
					}
					return
				}
				c.ArtifactRoot = t.TempDir()
			}
			raw, _ := json.Marshal(s.tasks)
			s.tasks = nil
			if err := json.Unmarshal(raw, &s.tasks); err != nil {
				t.Fatal(err)
			}
			for i := 0; i < 2; i++ {
				done, replay, err := s.submitTaskWithOptions(ctx, "mcp", r.UserID, r.OrganizationID, r.ProjectID, "original", "", nil, false)
				if err != nil || !replay || done.Status != "succeeded" || done.Result["station_receipt"].(map[string]any)["artifact_id"] != "vfa1_"+id || puts.Load() != 1 {
					t.Fatalf("replay failed: %s %v %d", done.Status, err, puts.Load())
				}
			}
		})
	}
}
