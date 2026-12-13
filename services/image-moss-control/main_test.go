package main

import (
	"bytes"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestImageMossControlToolsListAndCall(t *testing.T) {
	t.Setenv("IMAGE_MOSS_BASE_URL", "")
	srv := newImageMossServer()
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(`{"jsonrpc":"2.0","id":"1","method":"tools/list"}`)))
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"imagemoss.generate"`) {
		t.Fatalf("tools/list failed: %d %s", w.Code, w.Body.String())
	}

	req := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(`{"jsonrpc":"2.0","id":"2","method":"tools/call","params":{"name":"imagemoss.generate","arguments":{"project_id":"prj-1","prompt":"中文海报","request_id":"r1"}}}`))
	req.Header.Set("X-User-Id", "u1")
	req.Header.Set("X-Organization-Id", "org-1")
	wCall := httptest.NewRecorder()
	srv.ServeHTTP(wCall, req)
	if wCall.Code != http.StatusServiceUnavailable || !strings.Contains(wCall.Body.String(), "MOSS_NOT_CONFIGURED") {
		t.Fatalf("imagemoss.generate failed: %d %s", wCall.Code, wCall.Body.String())
	}
}
