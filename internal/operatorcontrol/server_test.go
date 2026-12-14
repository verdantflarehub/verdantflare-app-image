package operatorcontrol

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

type stubRuntime struct {
	calls int
}

func (r *stubRuntime) Forward(_ context.Context, _ string, sub string, _ []byte) (int, []byte, error) {
	r.calls++
	if strings.HasPrefix(sub, "logs") {
		return http.StatusOK, []byte(`{"logs":"10.0.0.12 Authorization: Bearer secret-tok-123 password=mysecret https://s3.local/a?X-Amz-Signature=abcdef"}`), nil
	}
	return http.StatusOK, []byte(`{"ok":true}`), nil
}

func TestImageOperatorsDashboardSanitizationACLAndStopGate(t *testing.T) {
	for _, spec := range []OperatorSpec{ImageMossSpec(), ImageFaceFusionSpec()} {
		t.Run(spec.AppID, func(t *testing.T) {
			stopped := false
			rt := &stubRuntime{}
			srv := NewServer(spec)
			srv.Runtime = rt
			srv.IsStopped = func(context.Context) bool { return stopped }

			// 1. /healthz does not touch runtime
			wHealth := httptest.NewRecorder()
			srv.ServeHTTP(wHealth, httptest.NewRequest(http.MethodGet, "/healthz", nil))
			if wHealth.Code != http.StatusOK || rt.calls != 0 {
				t.Fatalf("healthz failed: %d calls=%d", wHealth.Code, rt.calls)
			}

			// 2. Embedded Web Dashboard follows 3-page layout (我的作品 / 创建与编辑 / 引擎监控, 5 columns, ↻, no design codes)
			wDash := httptest.NewRecorder()
			srv.ServeHTTP(wDash, httptest.NewRequest(http.MethodGet, "/", nil))
			body := wDash.Body.String()
			for _, must := range []string{"我的作品", "创建与编辑", "引擎监控", "<th>名称</th><th>状态</th><th>资源</th><th>运行时长</th>", "↻", "每页 10 条"} {
				if !strings.Contains(body, must) {
					t.Fatalf("dashboard missing %q", must)
				}
			}
			for _, banned := range []string{"A05", "D4", "app_image_"} {
				if strings.Contains(body, banned) {
					t.Fatalf("dashboard leaked internal design code %q", banned)
				}
			}

			// 3. Logs endpoint sanitizes tokens/passwords/signatures while preserving private IP
			reqLog := httptest.NewRequest(http.MethodGet, "/api/v1/engine/logs?container=control", nil)
			reqLog.Header.Set("X-User-Id", "u1")
			reqLog.Header.Set("X-Organization-Id", "org-1")
			wLog := httptest.NewRecorder()
			srv.ServeHTTP(wLog, reqLog)
			logOut := wLog.Body.String()
			if !strings.Contains(logOut, "10.0.0.12") || strings.Contains(logOut, "secret-tok-123") || strings.Contains(logOut, "mysecret") || strings.Contains(logOut, "abcdef") {
				t.Fatalf("log sanitization failed: %s", logOut)
			}

			// 4. Cross-org isolation + idempotency conflict
			args := map[string]any{"project_id": "prj-1", "request_id": "req-100"}
			if spec.AppID == "image-moss" {
				args["prompt"] = "山海寻踪海报"
			} else {
				args["target_artifact_id"] = "art-target"
				args["source_identity_artifact_id"] = "art-face"
			}
			callBytes, _ := json.Marshal(map[string]any{
				"jsonrpc": "2.0", "id": "1", "method": "tools/call",
				"params": map[string]any{"name": spec.Tool.Name, "arguments": args},
			})
			req1 := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(callBytes))
			req1.Header.Set("X-User-Id", "u1")
			req1.Header.Set("X-Organization-Id", "org-1")
			w1 := httptest.NewRecorder()
			srv.ServeHTTP(w1, req1)
			if w1.Code != http.StatusOK {
				t.Fatalf("mcp call failed: %d %s", w1.Code, w1.Body.String())
			}

			// Same key different params -> 409 IDEMPOTENCY_CONFLICT
			conflictArgs := make(map[string]any)
			for k, v := range args {
				conflictArgs[k] = v
			}
			conflictArgs["extra_diff"] = "changed"
			conflictBytes, _ := json.Marshal(map[string]any{
				"jsonrpc": "2.0", "id": "2", "method": "tools/call",
				"params": map[string]any{"name": spec.Tool.Name, "arguments": conflictArgs},
			})
			reqConflict := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(conflictBytes))
			reqConflict.Header.Set("X-User-Id", "u1")
			reqConflict.Header.Set("X-Organization-Id", "org-1")
			wConflict := httptest.NewRecorder()
			srv.ServeHTTP(wConflict, reqConflict)
			if wConflict.Code != http.StatusConflict || !strings.Contains(wConflict.Body.String(), "IDEMPOTENCY_CONFLICT") {
				t.Fatalf("expected 409 IDEMPOTENCY_CONFLICT, got %d %s", wConflict.Code, wConflict.Body.String())
			}

			// org-2 sees 0 tasks
			reqOrg2 := httptest.NewRequest(http.MethodGet, "/api/v1/tasks", nil)
			reqOrg2.Header.Set("X-User-Id", "u2")
			reqOrg2.Header.Set("X-Organization-Id", "org-2")
			wOrg2 := httptest.NewRecorder()
			srv.ServeHTTP(wOrg2, reqOrg2)
			if !strings.Contains(wOrg2.Body.String(), `"items":[]`) {
				t.Fatalf("org-2 saw org-1 tasks: %s", wOrg2.Body.String())
			}

			// 5. Stopped app -> 409 APP_STOPPED
			stopped = true
			reqStop := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewReader(callBytes))
			reqStop.Header.Set("X-User-Id", "u1")
			reqStop.Header.Set("X-Organization-Id", "org-1")
			wStop := httptest.NewRecorder()
			srv.ServeHTTP(wStop, reqStop)
			if wStop.Code != http.StatusConflict || !strings.Contains(wStop.Body.String(), "APP_STOPPED") {
				t.Fatalf("expected 409 APP_STOPPED, got %d %s", wStop.Code, wStop.Body.String())
			}
		})
	}
}
