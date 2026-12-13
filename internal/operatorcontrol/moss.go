package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
)

var mossDigest = regexp.MustCompile("^[a-f0-9]{64}$")

func (e *ImageSRExecutor) runMoss(ctx context.Context, s *Server, t TaskRecord, input *ResolvedInput, lease SchedulerLeaseDetail) (TaskRecord, error) {
	fail := func(code string) (TaskRecord, error) { return s.markTaskFailed(ctx, t, code, code), errors.New(code) }
	if input == nil {
		return fail("PROJECT_AUTH_UNAVAILABLE")
	}
	payload := map[string]any{}
	for _, key := range []string{"prompt", "negative_prompt", "width", "height", "steps", "cfg_scale", "sampler", "scheduler", "shift", "skip_single_layers", "seed", "layout"} {
		if v, ok := t.Params[key]; ok {
			payload[key] = v
		}
	}
	edit := t.Params["moss_mode"] == "edit"
	var ids, refs, digests []string
	for _, key := range []string{"face_reference_artifact_id", "source_identity_artifact_id", "source_artifact_id"} {
		if id, _ := t.Params[key].(string); id != "" {
			ids = append(ids, id)
			break
		}
	}
	if edit && (len(ids) == 0 || ids[0] != t.Params["source_artifact_id"]) {
		return fail("INVALID_REFERENCE_IMAGE")
	}
	for _, key := range []string{"reference_artifact_ids", "reference_images"} {
		if v := t.Params[key]; v != nil {
			raw, _ := json.Marshal(v)
			var list []string
			if json.Unmarshal(raw, &list) != nil {
				return fail("INVALID_REFERENCE_IMAGE")
			}
			for _, id := range list {
				if !slices.Contains(ids, id) {
					ids = append(ids, id)
				}
			}
		}
	}
	if len(ids) > 3 {
		return fail("INVALID_REFERENCE_IMAGE")
	}
	for _, id := range ids {
		ref := input
		if id != input.ArtifactID {
			var err error
			ref, err = e.Projects.AuthorizeAndResolveInput(ctx, t.UserID, t.OrganizationID, t.ProjectID, id, true)
			if err != nil {
				return fail("INVALID_REFERENCE_IMAGE")
			}
		}
		b, err := os.ReadFile(ref.LocalPath)
		if err != nil || len(b) == 0 {
			return fail("INVALID_REFERENCE_IMAGE")
		}
		refs = append(refs, base64.StdEncoding.EncodeToString(b))
		digests = append(digests, fmt.Sprintf("%x", sha256.Sum256(b)))
	}
	if len(refs) > 0 {
		payload["reference_images_base64"] = refs
	}
	if edit {
		payload["edit"] = true
		payload["edit_lora_strength"] = 1.0
		payload["reference_max_edge"] = max(intParam(t.Params, "width", 1024), intParam(t.Params, "height", 1024))
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return fail("INVALID_ARGUMENT")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.EngineBaseURL+"/v1/generate", bytes.NewReader(body))
	if err != nil {
		return fail("MOSS_NOT_CONFIGURED")
	}
	req.Header.Set("Content-Type", "application/json")
	for k, v := range lease.GrantHeaders() {
		req.Header.Set(k, v)
	}
	if s.isStoppedFresh(ctx) {
		return fail("APP_STOPPED")
	}
	resp, err := e.httpClient().Do(req)
	if err != nil {
		return fail("MOSS_TRANSPORT_FAILED")
	}
	defer resp.Body.Close()
	var result struct {
		Image     []byte         `json:"image_base64"`
		Mode      string         `json:"prompt_mode"`
		Execution map[string]any `json:"execution"`
		Seed      any            `json:"resolved_seed"`
	}
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 48<<20)).Decode(&result) != nil {
		return fail("MOSS_GENERATION_FAILED")
	}
	proof := result.Execution
	meta := map[string]any{"engine": "moss-image", "model": "moss-image-sft-int8-convrot", "task_id": firstNonEmpty(t.IdempotencyKey, t.TaskID), "operator_task_id": t.TaskID, "prompt": t.Params["prompt"], "resolved_seed": result.Seed, "execution": proof, "reference_artifact_ids": ids}
	if edit {
		workflow, _ := proof["workflow_sha256"].(string)
		evidence, _ := proof["references"].([]any)
		if result.Mode != "edit" || proof["mode"] != "edit" || proof["conditioning_mode"] != "moss_edit_reference_latents" || !mossDigest.MatchString(workflow) || len(evidence) != len(digests) {
			return fail("EXECUTION_MODE_MISMATCH")
		}
		for n, v := range evidence {
			r, _ := v.(map[string]any)
			if r["input_sha256"] != digests[n] {
				return fail("EXECUTION_MODE_MISMATCH")
			}
		}
		meta["moss_mode"] = "edit"
		meta["source_artifact_id"] = ids[0]
		meta["reference_artifact_ids"] = ids[1:]
		meta["conditioning_mode"] = proof["conditioning_mode"]
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(result.Image))
	if err != nil || cfg.Width > 2048 || cfg.Height > 2048 {
		return fail("INVALID_OUTPUT")
	}
	if _, err = png.Decode(bytes.NewReader(result.Image)); err != nil {
		return fail("INVALID_OUTPUT")
	}
	// Image MCP owns the artifact store. Write only to its dedicated handoff directory.
	out := *e.Projects
	out.ArtifactRoot = filepath.Join(out.ArtifactRoot, ".moss-output")
	saved, err := out.SaveOutputArtifact(ctx, t.UserID, t.OrganizationID, t.ProjectID, input.RevisionID, t.TaskID, result.Image, meta)
	if err != nil || saved["local_output_path"] == nil {
		return fail("ARTIFACT_WRITE_FAILED")
	}
	delete(saved, "local_output_path")
	saved["execution"] = proof
	saved["metadata"] = meta
	t.Status = "succeeded"
	t.Result = saved
	t.UpdatedAt = nowRFC3339()
	s.saveTask(ctx, t)
	return t, nil
}
