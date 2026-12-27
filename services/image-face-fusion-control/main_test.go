package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestImageFaceFusionControlToolsListAndCall(t *testing.T) {
	srv := newImageFaceFusionServer()
	if srv.Projects != nil {
		t.Fatal("unexpected budget-only project client")
	}
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(`{"jsonrpc":"2.0","id":"1","method":"tools/list"}`)))
	if w.Code != http.StatusOK || strings.Contains(w.Body.String(), ".budget") || !strings.Contains(w.Body.String(), `"facefusion.swap"`) {
		t.Fatalf("tools/list failed: %d %s", w.Code, w.Body.String())
	}

	req := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(`{"jsonrpc":"2.0","id":"2","method":"tools/call","params":{"name":"facefusion.swap","arguments":{"project_id":"prj-1","target_artifact_id":"art-1","source_identity_artifact_id":"art-2","request_id":"r1"}}}`))
	req.Header.Set("X-User-Id", "u1")
	req.Header.Set("X-Organization-Id", "org-1")
	wCall := httptest.NewRecorder()
	srv.ServeHTTP(wCall, req)
	if wCall.Code != http.StatusOK || !strings.Contains(wCall.Body.String(), `"task_id"`) {
		t.Fatalf("facefusion.swap failed: %d %s", wCall.Code, wCall.Body.String())
	}
}
