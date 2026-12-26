package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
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
			}
			target := tc.spec.Tool.Name
			name := strings.Split(target, ".")[0] + ".budget"
			call("tools/list", "", nil, 200, name)
			args := tc.args
			args["project_id"] = "p"
			env := map[string]any{"tool": target, "arguments": args}
			call("tools/call", name, env, 200, tc.want)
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
