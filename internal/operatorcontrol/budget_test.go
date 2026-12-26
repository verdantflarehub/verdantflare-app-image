package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBudgetReadOnly(t *testing.T) {
	acl := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if r.URL.Path != "/internal/v1/project/open" || r.Header.Get("X-Organization-Id") != "org" || json.NewDecoder(r.Body).Decode(&body) != nil || body["require_write"] != true {
			t.Error("unexpected access")
		}
		if body["project_id"] != "p" {
			w.WriteHeader(403)
			return
		}
		w.Write([]byte("{}"))
	}))
	defer acl.Close()
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "p"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "p", "src.json"), []byte(`{"project_id":"p","artifact_id":"src","metadata":{"width":400,"height":200}}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		spec OperatorSpec
		args map[string]any
		want string
	}{
		{ImageSRSpec(), map[string]any{"source_artifact_id": "src", "scale": 4}, `"input_pixels":80000`},
		{ImageMossSpec(), map[string]any{"prompt": "private", "resolution": "2k"}, `"width":1408`},
		{ImageFaceFusionSpec(), map[string]any{"target_artifact_id": "private", "source_identity_artifact_id": "private"}, `"swaps":1`},
	} {
		t.Run(tc.spec.AppID, func(t *testing.T) {
			s := NewServer(tc.spec)
			s.Projects = &AppProjectClient{ProjectURL: acl.URL, ProjectToken: "test", ArtifactRoot: root}
			s.IsStopped = func(context.Context) bool { t.Fatal("touched stop gate"); return true }
			s.tasks = []TaskRecord{{Status: "queued"}}
			call := func(method, name string, args map[string]any, status int, want string) {
				body, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": method, "params": map[string]any{"name": name, "arguments": args}})
				r := httptest.NewRequest("POST", "/mcp", bytes.NewReader(body))
				r.Header.Set("X-User-Id", "u")
				r.Header.Set("X-Organization-Id", "org")
				w := httptest.NewRecorder()
				s.ServeHTTP(w, r)
				if w.Code != status || !strings.Contains(w.Body.String(), want) || strings.Contains(w.Body.String(), "private") {
					t.Fatalf("%d %s", w.Code, w.Body.String())
				}
				if method == "tools/call" && status == 200 {
					var rpc struct {
						Result struct {
							StructuredContent struct {
								Items []struct {
									Source       string
									Unit, Amount json.RawMessage
								}
								Status string
								Points json.RawMessage
								Basis  map[string]any
							}
						}
					}
					if err := json.Unmarshal(w.Body.Bytes(), &rpc); err != nil {
						t.Fatal(err)
					}
					q := rpc.Result.StructuredContent
					if q.Status != "unknown" || string(q.Points) != "null" || len(q.Items) != 1 || q.Items[0].Source != tc.spec.AppID || string(q.Items[0].Amount) != "null" || string(q.Items[0].Unit) != "null" || q.Basis["count"] != 1.0 {
						t.Fatal(w.Body.String())
					}
					for _, key := range []string{"width", "height", "scale", "restore_face"} {
						if v, ok := tc.args[key]; ok && v != nil && fmt.Sprint(q.Basis[key]) != fmt.Sprint(v) {
							t.Errorf("mismatch %s", key)
						}
					}
				}
			}
			target := tc.spec.Tool.Name
			name := strings.Split(target, ".")[0] + ".budget"
			call("tools/list", "", nil, 200, name)
			args := tc.args
			args["project_id"] = "p"
			env := map[string]any{"tool": target, "arguments": args}
			call("tools/call", name, env, 200, tc.want)
			switch target {
			case "imagemoss.generate":
				delete(args, "resolution")
				call("tools/call", name, env, 200, "\"width\":1024")
				for _, size := range [][2]int{{1792, 1024}, {864, 1152}, {1024, 1536}} {
					args["width"], args["height"] = size[0], size[1]
					call("tools/call", name, env, 200, "rate_unknown")
				}
				delete(args, "height")
				args["aspect_ratio"] = "16:9"
				call("tools/call", name, env, 400, "invalid_argument")
				for _, size := range [][2]int{{513, 512}, {2048, 2048}, {0, 1024}} {
					args["width"], args["height"] = size[0], size[1]
					call("tools/call", name, env, 400, "invalid_argument")
				}
				delete(args, "width")
				delete(args, "height")
			case "imagesr.upscale":
				delete(args, "scale")
				args["source_artifact_id"] = "private"
				call("tools/call", name, env, 200, "\"input_pixels\":null")
				call("tools/call", name, env, 200, "\"scale\":2")
				args["scale"] = 4
				call("tools/call", name, env, 200, "\"input_pixels\":null")
				args["scale"] = 1
				call("tools/call", name, env, 200, "\"scale\":1")
			case "facefusion.swap":
				call("tools/call", name, env, 200, "\"restore_face\":true")
				args["restore_face"] = false
				call("tools/call", name, env, 200, "\"restore_face\":false")
			}
			args["project_id"] = "other"
			call("tools/call", name, env, 403, "PERMISSION_DENIED")
			args["budget_limit"] = nil
			call("tools/call", name, env, 400, "unsupported_parameter")
			call("tools/call", target, args, 400, "unsupported_parameter")
			for _, bad := range []string{name, "other.generate"} {
				env["tool"] = bad
				call("tools/call", name, env, 404, "tool_not_found")
			}
			if len(s.tasks) != 1 || s.tasks[0].Status != "queued" {
				t.Fatal("mutated tasks")
			}
		})
	}
}
