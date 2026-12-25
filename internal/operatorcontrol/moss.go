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
	"strings"
)

var mossDigest = regexp.MustCompile("^[a-f0-9]{64}$")

var mossAspectSizes1K = map[string][2]int{
	"1:1":  {1024, 1024},
	"16:9": {1344, 768},
	"9:16": {768, 1344},
	"4:3":  {1152, 864},
	"3:4":  {864, 1152},
	"3:2":  {1248, 832},
	"2:3":  {832, 1248},
}

var mossAspectSizes2K = map[string][2]int{
	"1:1":  {1408, 1408},
	"16:9": {1792, 1024},
	"9:16": {1024, 1792},
	"4:3":  {1600, 1200},
	"3:4":  {1200, 1600},
	"3:2":  {1536, 1024},
	"2:3":  {1024, 1536},
}

func resolveMossWidthHeight(params map[string]any) (int, int, bool) {
	if params == nil {
		return 0, 0, false
	}
	w := intParam(params, "width", 0)
	h := intParam(params, "height", 0)
	if w > 0 && h > 0 {
		return w, h, true
	}
	ar, _ := params["aspect_ratio"].(string)
	ar = strings.TrimSpace(ar)
	res, _ := params["resolution"].(string)
	res = strings.ToLower(strings.TrimSpace(res))
	if ar == "" && res == "" {
		return 0, 0, false
	}
	if ar == "" {
		ar = "1:1"
	}
	table := mossAspectSizes1K
	if res == "2k" {
		table = mossAspectSizes2K
	}
	if pair, ok := table[ar]; ok {
		return pair[0], pair[1], true
	}
	return 0, 0, false
}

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
	if intParam(payload, "width", 0) <= 0 || intParam(payload, "height", 0) <= 0 {
		if rw, rh, ok := resolveMossWidthHeight(t.Params); ok {
			payload["width"] = rw
			payload["height"] = rh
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
		payload["reference_max_edge"] = max(intParam(payload, "width", 1024), intParam(payload, "height", 1024))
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
	// Image owns the stable upload key. Never publish a second version from the handoff.
	out.ArtifactURL, out.ArtifactToken = "", ""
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
