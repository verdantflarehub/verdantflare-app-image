package operatorcontrol

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"time"
)

const cleanupPath = "/api/v1/tasks/cleanup"

var controlStarted = time.Now()

func supportsCleanup(app string) bool {
	return app == "image-moss" || app == "image-sr"
}

func cleanupKind(t TaskRecord) string {
	if t.AppID == "image-sr" && !t.GalleryHidden && t.Status == "archive_pending" && t.Archive != nil && t.Archive.Recovery {
		return "review"
	}
	if !supportsCleanup(t.AppID) || t.GalleryHidden || t.Archive != nil {
		return ""
	}
	if t.Status == "failed" {
		return "failed"
	}
	updated, err := time.Parse(time.RFC3339, t.UpdatedAt)
	if err == nil && time.Since(updated) >= 30*time.Minute && (t.Status == "queued" || t.Status == "running") {
		return "review"
	}
	return ""
}

type cleanupItem struct {
	TaskID    string `json:"taskId"`
	Kind      string `json:"kind"`
	UpdatedAt string `json:"updatedAt"`
}

func (s *Server) handleCleanup(w http.ResponseWriter, r *http.Request, user, org, project string) {
	var req struct {
		Items []cleanupItem `json:"items"`
	}
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 65536))
	if err != nil || json.Unmarshal(raw, &req) != nil || len(req.Items) == 0 || len(req.Items) > 200 {
		writeErr(w, 400, "INVALID_ARGUMENT", "expected 1-200 tasks")
		return
	}
	seen := map[string]bool{}
	for _, i := range req.Items {
		if i.TaskID == "" || seen[i.TaskID] || (i.Kind != "review" && i.Kind != "failed") {
			writeErr(w, 400, "INVALID_ARGUMENT", "invalid cleanup selection")
			return
		}
		seen[i.TaskID] = true
	}
	ctx, cancel := context.WithTimeout(r.Context(), 24*time.Second)
	defer cancel()
	recovered, removed := 0, 0
	queueIdle := sync.OnceValue(func() bool { return s.cleanupQueueIdle(ctx) })
	for _, i := range req.Items {
		if ctx.Err() != nil {
			break
		}
		t, ok, err := s.getTask(ctx, org, i.TaskID)
		if err != nil || !ok || t.AppID != s.Spec.AppID || t.OrganizationID != org || t.UserID != user || (project != "" && t.ProjectID != project) || t.UpdatedAt != i.UpdatedAt || cleanupKind(t) != i.Kind {
			continue
		}
		if t.AppID == "image-sr" {
			if handled, restored := s.recoverSRForCleanup(ctx, t); handled {
				if restored {
					recovered++
				}
				continue
			}
		}
		next := t
		output, known := s.cleanupOutput(t)
		if !known {
			continue
		}
		if output != "" {
			next.Status = "succeeded"
			next.OutputArtifactID = output
			next.ErrorCode = ""
		} else {
			if i.Kind == "review" {
				lease, _ := t.Result["lease_id"].(string)
				if lease != "" {
					if s.SRExecutor == nil || s.SRExecutor.Leases == nil {
						continue
					}
					det, e := s.SRExecutor.Leases.GetDetailed(ctx, lease)
					if e != nil || det.LeaseID != lease || det.HolderTaskID != t.TaskID || det.HolderAppID != t.AppID {
						continue
					}
					if det.Granted() {
						// A confirmed live lease resets the review interval, without hiding the task.
						next.UpdatedAt = nowRFC3339()
						s.applyCleanup(ctx, t, next)
						continue
					}
					if !isLeaseTerminalReleased(det, nil) {
						continue
					}
				} else {
					updated, _ := time.Parse(time.RFC3339, t.UpdatedAt)
					if t.Status != "queued" || !updated.Before(controlStarted.Truncate(time.Second)) || !queueIdle() {
						continue
					}
				}
				next.Status = "failed"
				next.ErrorCode = "EXECUTION_ENDED_WITHOUT_OUTPUT"
			}
			next.GalleryHidden = true
		}
		next.UpdatedAt = nowRFC3339()
		if !s.applyCleanup(ctx, t, next) {
			continue
		}
		if next.GalleryHidden {
			removed++
		} else {
			recovered++
		}
	}
	writeJSON(w, 200, map[string]int{"recovered": recovered, "removed": removed, "kept": len(req.Items) - removed - recovered})
}

// A queued record must predate this executor, have no live scheduler work
// and no running or requested worker. Never call the warm/stop probe here.
func (s *Server) cleanupQueueIdle(ctx context.Context) bool {
	if s.Runtime == nil || s.SRExecutor == nil || s.SRExecutor.Leases == nil {
		return false
	}
	code, raw, err := s.Runtime.Forward(ctx, http.MethodGet, "status", nil)
	var status struct {
		AppID                          string
		DesiredReplicas, ReadyReplicas *int
		LeaseHolder                    string
	}
	if err != nil || code != 200 || json.Unmarshal(raw, &status) != nil || status.AppID != s.Spec.AppID || status.DesiredReplicas == nil || status.ReadyReplicas == nil || *status.DesiredReplicas != 0 || *status.ReadyReplicas != 0 || status.LeaseHolder != "" {
		return false
	}
	c := s.SRExecutor.Leases
	tok, err := os.ReadFile(c.TokenPath)
	if err != nil || c.HolderAppID != s.Spec.AppID {
		return false
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(c.BaseURL, "/")+"/internal/v1/gpu-scheduler/leases?holder_app_id="+c.HolderAppID, nil)
	if err != nil {
		return false
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(tok)))
	req.Header.Set("X-GPU-Holder-App-Id", c.HolderAppID)
	if c.HTTPClient == nil {
		return false
	}
	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	var payload map[string]json.RawMessage
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&payload) != nil {
		return false
	}
	list := string(payload["leases"])
	return list == "[]" || list == "null"
}

// Read the same deterministic handoff as SaveOutputArtifactFromFile.
// Missing evidence, partial writes and checksum mismatches are inconclusive.
func (s *Server) cleanupOutput(t TaskRecord) (string, bool) {
	if s.Projects == nil || s.Projects.ArtifactRoot == "" || !filepath.IsLocal(t.TaskID) || filepath.Base(t.TaskID) != t.TaskID || t.TaskID == "." {
		return "", false
	}
	media, scope := taskMedia(s.Projects, t)
	root := media.ArtifactRoot
	filename := "sr-" + t.TaskID + ".png"
	if t.AppID == "image-moss" {
		root = filepath.Join(root, ".moss-output")
		filename = "moss-" + t.TaskID + ".png"
	}
	if !filepath.IsLocal(scope) || filepath.Base(scope) != scope || scope == "." {
		return "", false
	}
	if info, err := os.Stat(root); err != nil || !info.IsDir() {
		return "", false
	}
	dir := filepath.Join(root, scope)
	id := "art-" + sha256HexBytes([]byte("sr:" + t.TaskID))[:16]
	path := filepath.Join(dir, id+"-"+filename)
	raw, err := os.ReadFile(filepath.Join(dir, id+".json"))
	if os.IsNotExist(err) {
		if t.AppID == "image-sr" {
			if t.Result["station_receipt"] != nil || t.Result["local_output_path"] != nil || t.Result["output_sha256"] != nil {
				return "", false
			}
			for _, base := range []string{dir, filepath.Join(dir, "sr_inputs")} {
				if _, e := os.Stat(filepath.Join(base, "sr_outputs", filename)); !os.IsNotExist(e) {
					return "", false
				}
			}
		}
		_, statErr := os.Stat(path)
		return "", os.IsNotExist(statErr) && resolveOutputArtifactID(&t) == "" && t.OutputPreviewURL == "" && t.Result["artifact_v2"] == nil
	}
	var meta struct {
		ID               string `json:"artifact_id"`
		Project          string `json:"project_id"`
		Filename, SHA256 string
	}
	if err != nil || json.Unmarshal(raw, &meta) != nil || meta.ID != id || meta.Project != scope || meta.Filename != filename {
		return "", false
	}
	if existing := resolveOutputArtifactID(&t); existing != "" && existing != id {
		return "", false
	}
	hash, _, w, h, err := inspectFileSHA256AndDims(path)
	return id, err == nil && w > 0 && h > 0 && hash == meta.SHA256
}

func (s *Server) applyCleanup(ctx context.Context, old, next TaskRecord) bool {
	if s.Store != nil {
		pg, ok := s.Store.(*PostgresTaskStore)
		if !ok {
			return false
		}
		before, err := json.Marshal(old)
		if err != nil {
			return false
		}
		after, err := json.Marshal(next)
		if err != nil {
			return false
		}
		q := fmt.Sprintf("UPDATE %s SET status=$1, record_json=$2::jsonb, updated_at=$3 WHERE organization_id=$4 AND task_id=$5 AND record_json=$6::jsonb", pg.table)
		tag, err := pg.db.Exec(ctx, q, next.Status, string(after), next.UpdatedAt, old.OrganizationID, old.TaskID, string(before))
		return err == nil && tag.RowsAffected() == 1
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for i, t := range s.tasks {
		if t.TaskID == old.TaskID && reflect.DeepEqual(t, old) {
			s.tasks[i] = next
			return true
		}
	}
	return false
}
