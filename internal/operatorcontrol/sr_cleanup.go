package operatorcontrol

import (
	"context"
	"encoding/json"
	"image/png"
	"maps"
	"os"
	"path/filepath"
	"time"
)

// Only an unregistered engine file takes this path. Absence falls through to
// normal cleanup. Ambiguous evidence must never fall through to removal.
func (s *Server) recoverSRForCleanup(ctx context.Context, t TaskRecord) (handled, restored bool) {
	if t.Archive != nil {
		done, err := s.finishSRArchive(ctx, t, true)
		return true, err == nil && done.Status == "succeeded"
	}
	if s.Projects == nil || s.Projects.ArtifactRoot == "" || !sourceKey.MatchString(t.TaskID) {
		return true, false
	}
	media, scope := taskMedia(s.Projects, t)
	if !sourceKey.MatchString(scope) {
		return true, false
	}
	dir := filepath.Join(media.ArtifactRoot, scope)
	name := "sr-" + t.TaskID + ".png"
	var raw string
	for _, base := range []string{dir, filepath.Join(dir, "sr_inputs")} {
		path := filepath.Join(base, "sr_outputs", name)
		st, err := os.Lstat(path)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil || raw != "" || !st.Mode().IsRegular() || st.Size() <= 0 || st.Size() > 320<<20 {
			return true, false
		}
		created, err := time.Parse(time.RFC3339, t.CreatedAt)
		if err != nil || st.ModTime().Before(created.Truncate(time.Second)) {
			return true, false
		}
		raw = path
	}
	if raw == "" {
		return false, false
	}
	if t.Status == "queued" || t.OutputPreviewURL != "" || resolveOutputArtifactID(&t) != "" || t.Result["artifact_v2"] != nil || t.Result["station_receipt"] != nil || t.Result["local_output_path"] != nil || t.Result["output_sha256"] != nil {
		return true, false
	}
	if s.SRExecutor == nil || s.SRExecutor.Projects == nil || s.Authorize == nil || !sourceKey.MatchString(t.SourceArtifactID) || intParam(t.Params, "repeat_passes", 1) != 1 {
		return true, false
	}
	lease, _ := t.Result["lease_id"].(string)
	if lease != "" {
		if s.SRExecutor.Leases == nil {
			return true, false
		}
		d, err := s.SRExecutor.Leases.GetDetailed(ctx, lease)
		if !isLeaseTerminalReleased(d, err) || d.LeaseID != lease || d.HolderAppID != t.AppID || d.HolderTaskID != t.TaskID {
			return true, false
		}
	} else if t.Status != "failed" {
		return true, false
	}

	select {
	case largeSourceSlot <- struct{}{}:
		defer func() { <-largeSourceSlot }()
	case <-ctx.Done():
		return true, false
	}
	// Authorizing an Image MCP source can refresh its cache. Check the original
	// cached bytes before resolving the current authorization.
	inputPath := filepath.Join(dir, "sr_inputs", t.SourceArtifactID+".png")
	if filepath.Dir(filepath.Dir(raw)) == dir {
		b, err := os.ReadFile(filepath.Join(dir, t.SourceArtifactID+".json"))
		var m struct{ Filename string }
		if err != nil || json.Unmarshal(b, &m) != nil || m.Filename == "" || filepath.Base(m.Filename) != m.Filename {
			return true, false
		}
		inputPath = filepath.Join(dir, t.SourceArtifactID+"-"+m.Filename)
	}
	for _, p := range []string{raw, inputPath} {
		resolved, err := filepath.EvalSymlinks(p)
		if err != nil || resolved != p {
			return true, false
		}
	}
	before, _, _, _, err := inspectFileSHA256AndDims(inputPath)
	if err != nil {
		return true, false
	}
	input, err := s.Authorize(ctx, t.UserID, t.OrganizationID, t.ProjectID, t.SourceArtifactID, true)
	if err != nil || input == nil || input.ArtifactID != t.SourceArtifactID || input.LocalPath != inputPath || input.SHA256 != before ||
		input.Width <= 0 || input.Height <= 0 || (t.Scale != 1 && t.Scale != 2 && t.Scale != 4) {
		return true, false
	}
	next, ok := stageRecoveredSR(ctx, media, scope, t, input, raw)
	if !ok || ctx.Err() != nil || !s.applyCleanup(ctx, t, next) {
		return true, false
	}
	done, err := s.finishSRArchive(ctx, next, false)
	return true, err == nil && done.Status == "succeeded"
}

// Use the normal artifact writer in a private staging directory. Link only
// verified files into place without replacing any concurrent writer's output.
func stageRecoveredSR(ctx context.Context, c *AppProjectClient, scope string, t TaskRecord, in *ResolvedInput, raw string) (TaskRecord, bool) {
	dir := filepath.Join(c.ArtifactRoot, scope)
	staging, err := os.MkdirTemp(dir, ".sr-recovery-")
	if err != nil {
		return t, false
	}
	defer os.RemoveAll(staging)
	tmp := &AppProjectClient{ArtifactRoot: staging}
	saved, err := tmp.SaveOutputArtifactFromFile(ctx, t.UserID, t.OrganizationID, scope, in.RevisionID, t.TaskID, raw, map[string]any{
		"engine": "image-sr", "model": "kandinsky-imagesr-2.0", "action": "upscale", "source_artifact_id": t.SourceArtifactID,
		"scale": t.Scale, "creativity": t.Creativity, "seed": intParam(t.Params, "seed", 42), "task_id": t.TaskID,
		"receipt_key": sha256HexBytes([]byte(t.ProjectID + ":" + t.TaskID))[:32],
	})
	if err != nil {
		return t, false
	}
	path := saved["local_output_path"].(string)
	f, err := os.Open(path)
	if err != nil {
		return t, false
	}
	defer f.Close()
	cfg, err := png.DecodeConfig(f)
	if err != nil || cfg.Width != in.Width*t.Scale || cfg.Height != in.Height*t.Scale || cfg.Width > 40000000/cfg.Height {
		return t, false
	}
	if _, err = f.Seek(0, 0); err != nil {
		return t, false
	}
	if _, err = png.Decode(f); err != nil {
		return t, false
	}
	sum, sz, _, _, err := inspectFileSHA256AndDims(raw)
	if err != nil || sum != saved["sha256"] || ctx.Err() != nil {
		return t, false
	}
	id := saved["artifact_id"].(string)
	dest := filepath.Join(dir, filepath.Base(path))
	if err = os.Link(path, dest); err != nil {
		if !os.IsExist(err) {
			return t, false
		}
		if p, e := filepath.EvalSymlinks(dest); e != nil || p != dest {
			return t, false
		}
		if existing, _, _, _, e := inspectFileSHA256AndDims(dest); e != nil || existing != sum {
			return t, false
		}
	}
	meta := filepath.Join(dir, id+".json")
	if err = os.Link(filepath.Join(staging, scope, id+".json"), meta); err != nil {
		if !os.IsExist(err) {
			return t, false
		}
		if p, e := filepath.EvalSymlinks(meta); e != nil || p != meta {
			return t, false
		}
		b, e := os.ReadFile(meta)
		var m struct {
			ID               string `json:"artifact_id"`
			Project          string `json:"project_id"`
			Filename, SHA256 string
		}
		if e != nil || json.Unmarshal(b, &m) != nil || m.ID != id || m.Project != scope || m.Filename != saved["filename"] || m.SHA256 != sum {
			return t, false
		}
	}
	saved["local_output_path"] = dest
	next := t
	next.Status = "archive_pending"
	next.OutputArtifactID = id
	next.ErrorCode = ""
	next.Result = maps.Clone(t.Result)
	if t.Status == "failed" {
		next.Result = map[string]any{"previous_failure": t.Result}
	}
	if next.Result == nil {
		next.Result = map[string]any{}
	}
	maps.Copy(next.Result, saved)
	next.Archive = &srArchive{Recovery: true, WriteID: newUUIDv7(), CommitID: newUUIDv7(), Revision: in.RevisionID, SHA: sum, Size: sz, SourceSHA: in.SHA256}
	next.UpdatedAt = nowRFC3339()
	return next, true
}
