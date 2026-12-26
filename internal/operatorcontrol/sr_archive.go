package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// Stored in the existing task ledger before the first Station request.
type srArchive struct {
	Recovery                                    bool `json:"recovery,omitempty"`
	WriteID, CommitID, Revision, SHA, SourceSHA string
	Size                                        int64
}

var stationID = regexp.MustCompile("^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
var errSRArchive = &ControlError{Status: 503, Code: "ARCHIVE_UNAVAILABLE", Message: "retry the original image request"}

func (s *Server) replaySR(ctx context.Context, rec TaskRecord, userID string, input *ResolvedInput) (TaskRecord, bool, error) {
	if rec.AppID != "image-sr" {
		return rec, true, nil
	}
	if rec.UserID != userID || (rec.Archive != nil && rec.Archive.SourceSHA != "" && (input == nil || input.SHA256 != rec.Archive.SourceSHA)) {
		return TaskRecord{}, true, ErrIdempotencyConflict
	}
	if rec.Status != "archive_pending" && !(rec.Status == "succeeded" && rec.Archive != nil) {
		return rec, true, nil
	}
	current, err := s.finishSRArchive(ctx, rec, true)
	return current, true, err
}

func (s *Server) finishSRArchive(ctx context.Context, task TaskRecord, retry bool) (TaskRecord, error) {
	lock := &s.archiveMu[sha256.Sum256([]byte(task.TaskID))[0]%32]
	lock.Lock()
	defer lock.Unlock()
	current, found, err := s.getTask(ctx, task.OrganizationID, task.TaskID)
	if err != nil || !found || current.UserID != task.UserID || current.ProjectID != task.ProjectID {
		return task, errSRArchive
	}
	if task.Archive != nil && task.Archive.Recovery {
		if current.Archive == nil || *current.Archive != *task.Archive || current.Status != task.Status || current.UpdatedAt != task.UpdatedAt {
			return task, errSRArchive
		}
	}
	if current.Status != "archive_pending" && current.Status != "succeeded" {
		return current, nil
	}
	task = current
	a := task.Archive
	if task.Result == nil || a == nil || !stationID.MatchString(a.WriteID) || a.Size <= 0 || s.SRExecutor == nil || s.SRExecutor.Projects == nil || s.Authorize == nil {
		return task, errSRArchive
	}
	c := s.SRExecutor.Projects
	filename := "sr-" + task.TaskID + ".png"
	verify := func() error {
		input, err := s.Authorize(ctx, task.UserID, task.OrganizationID, task.ProjectID, task.SourceArtifactID, true)
		if err != nil {
			return err
		}
		if input == nil || (a.SourceSHA != "" && input.SHA256 != a.SourceSHA) {
			return ErrIdempotencyConflict
		}
		return nil
	}
	if err := verify(); err != nil {
		return task, err
	}
	ref, err := c.archiveSR(ctx, task, filename, retry, verify)
	if err != nil {
		return task, errSRArchive
	}
	if err := verify(); err != nil {
		return task, err
	}
	if task.Status == "succeeded" {
		receipt, _ := task.Result["station_receipt"].(map[string]any)
		if receipt["artifact_id"] != "vfa1_"+ref["version_id"] {
			return task, errSRArchive
		}
		return task, nil
	}
	result := maps.Clone(task.Result)
	result["artifact_v2"] = ref
	result["station_receipt"] = map[string]any{"artifact_id": "vfa1_" + ref["version_id"], "sha256": a.SHA, "size": a.Size}
	if rev := c.associateSR(ctx, task.UserID, task.OrganizationID, task.ProjectID, a.Revision, task.TaskID, filename, a.CommitID, ref); rev != "" {
		result["new_revision_id"] = rev
	}
	done := task
	done.Status = "succeeded"
	done.Result = result
	done.UpdatedAt = nowRFC3339()
	if a.Recovery {
		if !s.applyCleanup(ctx, task, done) {
			return task, errSRArchive
		}
		return done, nil
	}
	if err := s.saveTask(ctx, done); err != nil {
		return task, errSRArchive
	}
	return done, nil
}

func (c *AppProjectClient) archiveSR(ctx context.Context, t TaskRecord, filename string, retry bool, verify func() error) (map[string]string, error) {
	a := t.Archive
	source := map[string]string{"kind": "task_output", "project_id": t.ProjectID, "service_id": "image", "run_id": t.TaskID, "task_id": a.WriteID}
	if t.ProjectID == "" {
		delete(source, "project_id")
	}
	client := *c.httpClient()
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	request := func(method, path, mediaType string, body io.Reader) (*http.Response, error) {
		req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.ArtifactURL, "/")+"/v2/artifacts/"+path, body)
		if err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", "Bearer "+c.ArtifactToken)
		req.Header.Set("X-Organization-Id", t.OrganizationID)
		req.Header.Set("X-User-Id", t.UserID)
		req.Header.Set("X-Request-Id", newUUIDv7())
		if mediaType != "" {
			req.Header.Set("Content-Type", mediaType)
		}
		if method == "PUT" {
			req.ContentLength = a.Size
		}
		return client.Do(req)
	}
	payload, _ := json.Marshal(map[string]any{"output_id": "0", "upload": map[string]any{"write_id": a.WriteID, "source": source, "size": a.Size, "sha256": a.SHA, "mime": "image/png"}})
	prep, err := request("POST", "generation-originals", "application/json", bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	var u struct {
		ID       string `json:"upload_id"`
		Artifact string `json:"artifact_id"`
		Version  string `json:"version_id"`
		State    string `json:"state"`
	}
	err = json.NewDecoder(io.LimitReader(prep.Body, 64<<10)).Decode(&u)
	prep.Body.Close()
	if err != nil || prep.StatusCode/100 != 2 || !stationID.MatchString(u.ID) || !stationID.MatchString(u.Artifact) || !stationID.MatchString(u.Version) || (u.State != "prepared" && u.State != "committed") {
		return nil, errSRArchive
	}
	path := "uploads/" + u.ID
	notReady := errors.New("CONTENT_NOT_READY")
	commit := func() (map[string]string, error) {
		resp, err := request("POST", path+"/commit", "", nil)
		if err != nil {
			return nil, err
		}
		defer resp.Body.Close()
		var v struct {
			Store      string `json:"store_id"`
			Artifact   string `json:"artifact_id"`
			Version    string `json:"version_id"`
			Org        string `json:"organization_id"`
			User       string `json:"created_by"`
			SHA        string `json:"sha256"`
			Size       int64
			MIME, Code string
			Source     map[string]string
		}
		if json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&v) != nil {
			return nil, errSRArchive
		}
		if resp.StatusCode == 409 && v.Code == notReady.Error() {
			return nil, notReady
		}
		if resp.StatusCode/100 != 2 || !stationID.MatchString(v.Store) || v.Artifact != u.Artifact || v.Version != u.Version || v.Org != t.OrganizationID || v.User != t.UserID || v.SHA != a.SHA || v.Size != a.Size || v.MIME != "image/png" || !maps.Equal(v.Source, source) {
			return nil, errSRArchive
		}
		return map[string]string{"store_id": v.Store, "artifact_id": v.Artifact, "version_id": v.Version}, nil
	}
	if u.State == "committed" {
		return commit()
	}
	if t.Status == "succeeded" {
		return nil, errSRArchive
	}
	if retry {
		if ref, e := commit(); e != notReady {
			return ref, e
		}
	}
	if err := verify(); err != nil {
		return nil, err
	}
	media, scope := taskMedia(c, t)
	f, err := os.OpenInRoot(media.ArtifactRoot, filepath.Join(scope, t.OutputArtifactID+"-"+filename))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil || n != a.Size || hex.EncodeToString(h.Sum(nil)) != a.SHA {
		return nil, errSRArchive
	}
	if _, err = f.Seek(0, 0); err != nil {
		return nil, err
	}
	put, err := request("PUT", path+"/content", "image/png", f)
	if err != nil {
		return nil, err
	}
	put.Body.Close()
	if put.StatusCode/100 != 2 {
		return nil, errSRArchive
	}
	if err := verify(); err != nil {
		return nil, err
	}
	return commit()
}

func dashboardTask(t TaskRecord) TaskRecord {
	if t.AppID != "image-sr" {
		return t
	}
	t.Archive = nil
	if t.Status == "archive_pending" {
		t.OutputArtifactID = ""
		t.Result = nil
		return t
	}
	t.Result = maps.Clone(t.Result)
	delete(t.Result, "local_output_path")
	delete(t.Result, "artifact_v2")
	return t
}
