package operatorcontrol

import (
	"encoding/json"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Read only the project-scoped sidecar. Missing dimensions never imply zero pixels.
func (c *AppProjectClient) inputPixels(project, source string) any {
	if c.ArtifactRoot == "" || !safeSegmentRe.MatchString(source) || strings.Contains(source, "..") {
		return nil
	}
	root, err := os.OpenRoot(c.ArtifactRoot)
	if err != nil {
		return nil
	}
	defer root.Close()
	for _, dir := range []string{filepath.Join(project, c.ArtifactSubdir), project, filepath.Join(".moss-output", project)} {
		f, err := root.Open(filepath.Join(dir, source+".json"))
		if err != nil {
			continue
		}
		var meta struct {
			Project  string `json:"project_id"`
			Source   string `json:"artifact_id"`
			Metadata struct{ Width, Height int32 }
		}
		err = json.NewDecoder(io.LimitReader(f, 1<<20)).Decode(&meta)
		f.Close()
		if err == nil && meta.Project == project && meta.Source == source && meta.Metadata.Width > 0 && meta.Metadata.Height > 0 {
			return int64(meta.Metadata.Width) * int64(meta.Metadata.Height)
		}
	}
	return nil
}

func budgetSpec(target ToolSpec) ToolSpec {
	prefix, _, _ := strings.Cut(target.Name, ".")
	return ToolSpec{Name: prefix + ".budget", Description: "Estimate native costs without starting a task.", RequiredFields: []string{"tool", "arguments"},
		InputSchema: map[string]any{"type": "object", "additionalProperties": false, "required": []string{"tool", "arguments"},
			"properties": map[string]any{"tool": map[string]any{"type": "string", "enum": []string{target.Name}}, "arguments": map[string]any{"type": "object"}}}}
}

func rejectControls(w http.ResponseWriter, id any, args map[string]any) bool {
	for _, key := range []string{"budget_limit", "budget_unit", "budget_per_call", "price_ceiling", "total_budget", "points", "platform_points"} {
		if _, ok := args[key]; ok {
			writeMCPToolResult(w, 400, id, map[string]any{"code": "unsupported_parameter", "field": key, "message": "Remove this field and query the operator budget tool."}, true)
			return true
		}
	}
	return false
}

func validValue(value any, schema map[string]any) bool {
	switch schema["type"] {
	case "string":
		v, ok := value.(string)
		if enum, has := schema["enum"].([]string); has {
			for _, opt := range enum {
				if opt == v {
					return true
				}
			}
			return false
		}
		return ok
	case "integer", "number":
		n, ok := value.(float64)
		if !ok || (schema["type"] == "integer" && math.Trunc(n) != n) {
			return false
		}
		if enum, has := schema["enum"].([]int); has {
			for _, opt := range enum {
				if float64(opt) == n {
					return true
				}
			}
			return false
		}
		return true
	case "boolean":
		_, ok := value.(bool)
		return ok
	case "object":
		_, ok := value.(map[string]any)
		return ok
	case "array":
		values, ok := value.([]any)
		for _, v := range values {
			if !validValue(v, schema["items"].(map[string]any)) {
				return false
			}
		}
		return ok
	}
	return false
}

func (s *Server) quote(w http.ResponseWriter, r *http.Request, id any, user, org string, env map[string]any) {
	spec := s.Spec.Tool
	if env["tool"] != spec.Name {
		writeMCPToolError(w, 404, id, "tool_not_found", "unknown target")
		return
	}
	invalid := func(field string) {
		writeMCPToolResult(w, 400, id, map[string]any{"code": "invalid_argument", "field": field}, true)
	}
	args, ok := env["arguments"].(map[string]any)
	if !ok || len(env) != 2 {
		invalid("arguments")
		return
	}
	if rejectControls(w, id, args) {
		return
	}
	for _, key := range spec.RequiredFields {
		if v, _ := args[key].(string); strings.TrimSpace(v) == "" {
			invalid("arguments." + key)
			return
		}
	}
	props := spec.InputSchema["properties"].(map[string]any)
	for k, v := range args {
		schema, _ := props[k].(map[string]any)
		if !validValue(v, schema) {
			invalid("arguments." + k)
			return
		}
	}
	project := args["project_id"].(string)
	if hdr := strings.TrimSpace(r.Header.Get("X-Project-Id")); hdr != "" && hdr != project {
		invalid("arguments.project_id")
		return
	}
	if s.Projects == nil || s.Projects.ProjectURL == "" || s.Projects.ProjectToken == "" {
		writeMCPToolError(w, 503, id, "PROJECT_AUTH_UNAVAILABLE", "project authorization unavailable")
		return
	}
	// Empty source checks write access without reading or staging image content.
	if _, err := s.Projects.AuthorizeAndResolveInput(r.Context(), user, org, project, "", true); err != nil {
		status, code := ErrorCodeOf(err)
		writeMCPToolError(w, status, id, code, "project authorization failed")
		return
	}
	basis := map[string]any{"count": 1}
	switch spec.Name {
	case "imagesr.upscale":
		basis["scale"] = intParam(args, "scale", 2)
		basis["repeat_passes"] = intParam(args, "repeat_passes", 1)
		basis["input_pixels"] = s.Projects.inputPixels(project, args["source_artifact_id"].(string))
		if intParam(args, "repeat_passes", 1) < 1 {
			invalid("arguments.repeat_passes")
			return
		}
	case "imagemoss.generate":
		width, height, ok := resolveMossWidthHeight(args)
		// The direct MOSS API defaults both dimensions to 1024. Image MCP
		// sends its own resolved dimensions, which take precedence over presets.
		if args["width"] == nil && args["height"] == nil && args["aspect_ratio"] == nil && args["resolution"] == nil {
			width, height, ok = 1024, 1024, true
		}
		if args["width"] != nil || args["height"] != nil {
			width, height = intParam(args, "width", 0), intParam(args, "height", 0)
		}
		if !ok || width < 512 || width > 2048 || width%16 != 0 {
			invalid("arguments.width")
			return
		}
		if height < 512 || height > 2048 || height%16 != 0 || width*height > 2097152 {
			invalid("arguments.height")
			return
		}
		basis["width"], basis["height"] = width, height
	case "facefusion.swap":
		basis["swaps"] = 1
		basis["restore_face"] = true
		if restore, ok := args["restore_face"].(bool); ok {
			basis["restore_face"] = restore
		}
	}
	writeMCPToolResult(w, 200, id, map[string]any{"tool": spec.Name, "estimated_at": time.Now().UTC().Format(time.RFC3339Nano), "basis": basis,
		"status": "unknown", "items": []map[string]any{{"source": s.Spec.AppID, "unit": nil, "amount": nil}}, "reason": "rate_unknown", "points": nil}, false)
}
