package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestSRCleanupEngineFile(t *testing.T) {
	for _, mode := range []string{"legacy", "private", "failed", "retry", "active", "wrong-task", "truncated", "size", "denied", "concurrent", "duplicate", "foreign", "conflict", "old"} {
		t.Run(mode, func(t *testing.T) {
			s := NewServer(ImageSRSpec())
			s.StudioToken = newUUIDv7()
			c := &AppProjectClient{ArtifactRoot: t.TempDir()}
			s.Projects = c
			r := cleanupRecord("image-sr-20261210172438-0030", "running")
			r.AppID = "image-sr"
			r.CreatedAt = r.UpdatedAt
			r.SourceArtifactID = "up-original"
			r.Scale = 4
			r.Result = map[string]any{"lease_id": "ended"}
			if mode == "private" {
				r.ProjectID = ""
			}
			if mode == "foreign" {
				r.UserID = "other"
			}
			media, scope := taskMedia(c, r)
			dir := filepath.Join(media.ArtifactRoot, scope)
			input := filepath.Join(dir, "sr_inputs", r.SourceArtifactID+".png")
			name := "sr-" + r.TaskID + ".png"
			raw := filepath.Join(dir, "sr_inputs", "sr_outputs", name)
			picture := func(w int) []byte {
				var b bytes.Buffer
				if err := png.Encode(&b, image.NewRGBA(image.Rect(0, 0, w, w))); err != nil {
					t.Fatal(err)
				}
				return b.Bytes()
			}
			put := func(p string, b []byte) {
				if err := writeFileAtomic(p, b); err != nil {
					t.Fatal(err)
				}
			}
			src, out := picture(2), picture(8)
			if mode == "truncated" {
				out = out[:len(out)-10]
			}
			if mode == "size" {
				out = picture(7)
			}
			if mode == "old" {
				r.CreatedAt = time.Now().Add(time.Hour).Format(time.RFC3339)
			}
			put(input, src)
			put(raw, out)
			if mode == "duplicate" {
				put(filepath.Join(dir, "sr_outputs", name), out)
			}
			dest := filepath.Join(dir, "art-"+sha256HexBytes([]byte("sr:" + r.TaskID))[:16]+"-"+name)
			if mode == "conflict" {
				put(dest, src)
			}
			if mode == "failed" {
				r.Status = "failed"
				r.Result = map[string]any{"error": "timeout"}
			}
			s.tasks = []TaskRecord{r}
			s.Authorize = func(_ context.Context, user, org, project, id string, write bool) (*ResolvedInput, error) {
				if user != r.UserID || org != r.OrganizationID || project != r.ProjectID || id != r.SourceArtifactID || !write {
					t.Fatal("incorrect authorization scope")
				}
				if mode == "denied" {
					return nil, ErrPermissionDenied
				}
				if mode == "concurrent" {
					s.tasks[0].UpdatedAt = nowRFC3339()
				}
				return &ResolvedInput{ArtifactID: id, LocalPath: input, SHA256: sha256HexBytes(src), Width: 2, Height: 2}, nil
			}
			if mode == "private" {
				s.Authorize = c.ResolveSR
			}
			id := newUUIDv7()
			var uploads, attempts atomic.Int32
			var writeID atomic.Value
			station := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
				switch {
				case q.Method == "GET":
					state, holder := "expired", r.TaskID
					if mode == "active" {
						state = "running"
					}
					if mode == "wrong-task" {
						holder = "other"
					}
					writeJSON(w, 200, map[string]string{"lease_id": "ended", "state": state, "holder_task_id": holder, "holder_app_id": r.AppID})
				case strings.HasSuffix(q.URL.Path, "generation-originals"):
					var b struct {
						Upload struct {
							WriteID string `json:"write_id"`
						}
					}
					if json.NewDecoder(q.Body).Decode(&b) != nil || b.Upload.WriteID == "" {
						t.Error("missing write ID")
					}
					if prev := writeID.Load(); prev != nil && prev != b.Upload.WriteID {
						t.Error("changed write ID")
					}
					writeID.Store(b.Upload.WriteID)
					if attempts.Add(1) == 1 && mode == "retry" {
						w.WriteHeader(503)
						return
					}
					writeJSON(w, 200, map[string]string{"state": "prepared", "artifact_id": id, "upload_id": id, "version_id": id})
				case q.Method == "PUT":
					b, _ := io.ReadAll(q.Body)
					if !bytes.Equal(b, out) {
						t.Error("output mismatch")
					}
					uploads.Add(1)
				default:
					if uploads.Load() == 0 {
						writeJSON(w, 409, map[string]string{"code": "CONTENT_NOT_READY"})
						return
					}
					source := map[string]any{"kind": "task_output", "service_id": "image", "run_id": r.TaskID, "task_id": writeID.Load()}
					if r.ProjectID != "" {
						source["project_id"] = r.ProjectID
					}
					writeJSON(w, 200, map[string]any{"artifact_id": id, "version_id": id, "store_id": id, "source": source, "mime": "image/png", "size": len(out), "sha256": sha256HexBytes(out), "organization_id": r.OrganizationID, "created_by": r.UserID})
				}
			}))
			defer station.Close()
			token := filepath.Join(t.TempDir(), "token")
			put(token, []byte("test"))
			c.ArtifactURL = station.URL
			s.SRExecutor = &ImageSRExecutor{Projects: c, Leases: &HTTPSchedulerLeaseClient{TokenPath: token, HolderAppID: r.AppID, BaseURL: station.URL, HTTPClient: station.Client()}}
			items := []cleanupItem{{r.TaskID, cleanupKind(r), r.UpdatedAt}}
			got := cleanupRequest(t, s, items)
			if mode == "retry" {
				pending := s.tasks[0]
				if got["kept"] != 1 || pending.Status != "archive_pending" || cleanupKind(pending) != "review" || dashboardTask(pending).Result != nil {
					t.Fatal(got, pending.Status)
				}
				items[0].UpdatedAt = pending.UpdatedAt
				got = cleanupRequest(t, s, items)
			}
			done := s.tasks[0]
			if b, e := os.ReadFile(raw); e != nil || !bytes.Equal(b, out) || done.GalleryHidden {
				t.Fatal("lost original")
			}
			if mode == "conflict" {
				if b, _ := os.ReadFile(dest); !bytes.Equal(b, src) {
					t.Fatal("overwritten")
				}
			}
			if mode != "legacy" && mode != "failed" && mode != "private" && mode != "retry" {
				if got["kept"] != 1 || attempts.Load() != 0 || done.Status != "running" {
					t.Fatal(got, done.Status)
				}
				return
			}
			if got["recovered"] != 1 || done.Status != "succeeded" || done.OutputArtifactID == "" || done.Result["width"] != 8 || done.Result["station_receipt"] == nil {
				t.Fatal(got, done.Status)
			}
			s.populateTaskPreviews(&done)
			if done.InputPreviewURL == "" || done.OutputPreviewURL == "" {
				t.Fatal("missing previews")
			}
			if got = cleanupRequest(t, s, items); got["kept"] != 1 || uploads.Load() != 1 {
				t.Fatal("duplicate", got)
			}
		})
	}
}
