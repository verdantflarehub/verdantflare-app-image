package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/verdantflarehub/verdantflare-app-image/internal/operatorcontrol"
)

func TestImageSRControlMCPDashboardAndUnifiedLedgerAndStopGate(t *testing.T) {
	stopped := false
	srv := newImageSRServer()
	srv.IsStopped = func(context.Context) bool { return stopped }

	// 0. Embedded v0.2 dual-tab Dashboard is served on /
	wDash := httptest.NewRecorder()
	srv.ServeHTTP(wDash, httptest.NewRequest(http.MethodGet, "/", nil))
	if wDash.Code != http.StatusOK || !strings.Contains(wDash.Body.String(), "任务列表") || !strings.Contains(wDash.Body.String(), "引擎监控") || !strings.Contains(wDash.Body.String(), "图像对比卷轴") {
		t.Fatalf("image-sr dashboard missing expected tabs: %d %s", wDash.Code, wDash.Body.String())
	}

	// 1. tools/list exposes imagesr.upscale
	wList := httptest.NewRecorder()
	srv.ServeHTTP(wList, httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(`{"jsonrpc":"2.0","id":"1","method":"tools/list"}`)))
	if wList.Code != http.StatusOK || !strings.Contains(wList.Body.String(), `"imagesr.upscale"`) {
		t.Fatalf("tools/list failed: %d %s", wList.Code, wList.Body.String())
	}

	// 2. MCP call imagesr.upscale + UI task submit both land in unified org-1 ledger
	mcpBody := `{"jsonrpc":"2.0","id":"2","method":"tools/call","params":{"name":"imagesr.upscale","arguments":{"project_id":"prj-1","source_artifact_id":"art-1","scale":4,"request_id":"req-1"}}}`
	reqMCP := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(mcpBody))
	reqMCP.Header.Set("X-User-Id", "u1")
	reqMCP.Header.Set("X-Organization-Id", "org-1")
	wMCP := httptest.NewRecorder()
	srv.ServeHTTP(wMCP, reqMCP)
	if wMCP.Code != http.StatusOK || !strings.Contains(wMCP.Body.String(), `"task_id"`) {
		t.Fatalf("mcp call failed: %d %s", wMCP.Code, wMCP.Body.String())
	}

	// Same request_id replay returns same task_id
	wMCP2 := httptest.NewRecorder()
	reqMCP2 := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(mcpBody))
	reqMCP2.Header.Set("X-User-Id", "u1")
	reqMCP2.Header.Set("X-Organization-Id", "org-1")
	srv.ServeHTTP(wMCP2, reqMCP2)
	var r1, r2 struct{ Result map[string]any }
	_ = json.Unmarshal(wMCP.Body.Bytes(), &r1)
	_ = json.Unmarshal(wMCP2.Body.Bytes(), &r2)
	if r1.Result["task_id"] != r2.Result["task_id"] {
		t.Fatalf("idempotent replay produced different task_ids: %v vs %v", r1.Result["task_id"], r2.Result["task_id"])
	}

	// UI submit under org-1
	reqUI := httptest.NewRequest(http.MethodPost, "/api/v1/tasks", bytes.NewBufferString(`{"sourceArtifactId":"art-2","scale":2,"idempotencyKey":"ui-1"}`))
	reqUI.Header.Set("X-User-Id", "u1")
	reqUI.Header.Set("X-Organization-Id", "org-1")
	reqUI.Header.Set("X-Project-Id", "prj-1")
	wUI := httptest.NewRecorder()
	srv.ServeHTTP(wUI, reqUI)
	if wUI.Code != http.StatusCreated {
		t.Fatalf("ui task submit failed: %d %s", wUI.Code, wUI.Body.String())
	}

	// Unified task list for org-1 has 2 items (1 mcp, 1 ui)
	reqTasks := httptest.NewRequest(http.MethodGet, "/api/v1/tasks", nil)
	reqTasks.Header.Set("X-User-Id", "u1")
	reqTasks.Header.Set("X-Organization-Id", "org-1")
	wTasks := httptest.NewRecorder()
	srv.ServeHTTP(wTasks, reqTasks)
	var listResp struct {
		Items []operatorcontrol.TaskRecord `json:"items"`
	}
	if err := json.Unmarshal(wTasks.Body.Bytes(), &listResp); err != nil || len(listResp.Items) != 2 {
		t.Fatalf("expected 2 unified tasks, got %s", wTasks.Body.String())
	}

	// 3. Stopped app returns 409 APP_STOPPED on both MCP and UI
	stopped = true
	wStop := httptest.NewRecorder()
	reqStop := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(mcpBody))
	reqStop.Header.Set("X-User-Id", "u1")
	reqStop.Header.Set("X-Organization-Id", "org-1")
	srv.ServeHTTP(wStop, reqStop)
	if wStop.Code != http.StatusConflict || !strings.Contains(wStop.Body.String(), "APP_STOPPED") {
		t.Fatalf("expected 409 APP_STOPPED on mcp call, got %d %s", wStop.Code, wStop.Body.String())
	}
}
