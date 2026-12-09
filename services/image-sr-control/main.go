package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// TaskRecord is one row in ImageSR's unified task ledger (UI + MCP).
type TaskRecord struct {
	TaskID           string         `json:"taskId"`
	AppID            string         `json:"appId"`
	Source           string         `json:"source"` // "ui" or "mcp"
	UserID           string         `json:"userId"`
	OrganizationID   string         `json:"organizationId"`
	ProjectID        string         `json:"projectId"`
	IdempotencyKey   string         `json:"idempotencyKey,omitempty"`
	Status           string         `json:"status"`
	SourceArtifactID string         `json:"sourceArtifactId"`
	Scale            int            `json:"scale"`
	Creativity       int            `json:"creativity"`
	CreatedAt        string         `json:"createdAt"`
	UpdatedAt        string         `json:"updatedAt"`
}

type RuntimeForwarder interface {
	Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error)
}

type Server struct {
	AppID     string
	Runtime   RuntimeForwarder
	IsStopped func(ctx context.Context) bool

	mu    sync.Mutex
	seq   int
	tasks []TaskRecord
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet && r.URL.Path == "/healthz" {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "appId": s.AppID})
		return
	}
	if r.URL.Path == "/mcp" && r.Method == http.MethodPost {
		s.handleMCP(w, r)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/api/v1/engine/") {
		s.handleEngine(w, r)
		return
	}
	if r.URL.Path == "/api/v1/tasks" || strings.HasPrefix(r.URL.Path, "/api/v1/tasks/") {
		s.handleTasks(w, r)
		return
	}
	writeErr(w, http.StatusNotFound, "NOT_FOUND", "route not found")
}

func (s *Server) handleEngine(w http.ResponseWriter, r *http.Request) {
	if strings.TrimSpace(r.Header.Get("X-User-Id")) == "" || strings.TrimSpace(r.Header.Get("X-Organization-Id")) == "" {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED", "missing identity headers")
		return
	}
	if r.Method != http.MethodGet && !strings.EqualFold(strings.TrimSpace(r.Header.Get("X-App-Manage")), "true") {
		writeErr(w, http.StatusForbidden, "PERMISSION_DENIED", "app:manage required")
		return
	}
	if s.Runtime == nil {
		writeErr(w, http.StatusServiceUnavailable, "RUNTIME_UNAVAILABLE", "runtime proxy not configured")
		return
	}
	var body []byte
	if r.Body != nil {
		body, _ = io.ReadAll(io.LimitReader(r.Body, 64<<10))
	}
	sub := strings.TrimPrefix(r.URL.Path, "/api/v1/engine/")
	status, resp, err := s.Runtime.Forward(r.Context(), r.Method, sub, body)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "RUNTIME_UNAVAILABLE", err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(resp)
}

func (s *Server) handleTasks(w http.ResponseWriter, r *http.Request) {
	userID := strings.TrimSpace(r.Header.Get("X-User-Id"))
	orgID := strings.TrimSpace(r.Header.Get("X-Organization-Id"))
	projectID := strings.TrimSpace(r.Header.Get("X-Project-Id"))
	if userID == "" || orgID == "" {
		writeErr(w, http.StatusUnauthorized, "UNAUTHENTICATED", "missing identity headers")
		return
	}
	if r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodGet {
		items := s.listTasks(orgID, projectID)
		writeJSON(w, http.StatusOK, map[string]any{"items": items})
		return
	}
	if r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodPost {
		if s.IsStopped != nil && s.IsStopped(r.Context()) {
			writeErr(w, http.StatusConflict, "APP_STOPPED", "application is stopped")
			return
		}
		var req struct {
			SourceArtifactID string `json:"sourceArtifactId"`
			Scale            int    `json:"scale"`
			Creativity       int    `json:"creativity"`
			IdempotencyKey   string `json:"idempotencyKey"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&req); err != nil || strings.TrimSpace(req.SourceArtifactID) == "" {
			writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "sourceArtifactId is required")
			return
		}
		rec, replayed := s.createOrReplay("ui", userID, orgID, projectID, req.IdempotencyKey, req.SourceArtifactID, req.Scale, req.Creativity)
		code := http.StatusCreated
		if replayed {
			code = http.StatusOK
		}
		writeJSON(w, code, rec)
		return
	}
	writeErr(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
}

// handleMCP exposes JSON-RPC 2.0 tools/list and tools/call for imagesr.upscale.
func (s *Server) handleMCP(w http.ResponseWriter, r *http.Request) {
	var rpc struct {
		JSONRPC string          `json:"jsonrpc"`
		ID      any             `json:"id"`
		Method  string          `json:"method"`
		Params  json.RawMessage `json:"params"`
	}
	if err := json.NewDecoder(io.LimitReader(r.Body, 256<<10)).Decode(&rpc); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": nil, "error": map[string]any{"code": -32700, "message": "invalid json"}})
		return
	}
	switch rpc.Method {
	case "tools/list":
		writeJSON(w, http.StatusOK, map[string]any{
			"jsonrpc": "2.0",
			"id":      rpc.ID,
			"result": map[string]any{
				"tools": []map[string]any{{
					"name":        "imagesr.upscale",
					"description": "Upscale (2x/4x) or native-resolution refine (1x) an image via Kandinsky ImageSR 2.0.",
					"inputSchema": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"project_id":         map[string]any{"type": "string"},
							"source_artifact_id": map[string]any{"type": "string"},
							"scale":              map[string]any{"type": "integer", "enum": []int{1, 2, 4}},
							"creativity":         map[string]any{"type": "integer"},
							"request_id":         map[string]any{"type": "string"},
						},
						"required": []string{"project_id", "source_artifact_id"},
					},
				}},
			},
		})
	case "tools/call":
		userID := strings.TrimSpace(r.Header.Get("X-User-Id"))
		orgID := strings.TrimSpace(r.Header.Get("X-Organization-Id"))
		if userID == "" || orgID == "" {
			writeJSON(w, http.StatusForbidden, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32001, "message": "PERMISSION_DENIED"}})
			return
		}
		if s.IsStopped != nil && s.IsStopped(r.Context()) {
			writeJSON(w, http.StatusConflict, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32002, "message": "APP_STOPPED"}})
			return
		}
		var call struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := json.Unmarshal(rpc.Params, &call); err != nil || call.Name != "imagesr.upscale" {
			writeJSON(w, http.StatusNotFound, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "unknown tool"}})
			return
		}
		projectID, _ := call.Arguments["project_id"].(string)
		sourceArt, _ := call.Arguments["source_artifact_id"].(string)
		reqID, _ := call.Arguments["request_id"].(string)
		scale := 2
		if v, ok := call.Arguments["scale"].(float64); ok && (v == 1 || v == 2 || v == 4) {
			scale = int(v)
		}
		creativity := 2
		if v, ok := call.Arguments["creativity"].(float64); ok {
			creativity = int(v)
		}
		if strings.TrimSpace(projectID) == "" || strings.TrimSpace(sourceArt) == "" {
			writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32602, "message": "project_id and source_artifact_id are required"}})
			return
		}
		rec, _ := s.createOrReplay("mcp", userID, orgID, projectID, reqID, sourceArt, scale, creativity)
		writeJSON(w, http.StatusOK, map[string]any{
			"jsonrpc": "2.0",
			"id":      rpc.ID,
			"result": map[string]any{
				"task_id":    rec.TaskID,
				"request_id": rec.IdempotencyKey,
				"status":     rec.Status,
				"created_at": rec.CreatedAt,
			},
		})
	default:
		writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "method not found"}})
	}
}

func (s *Server) createOrReplay(source, userID, orgID, projectID, idemKey, sourceArt string, scale, creativity int) (TaskRecord, bool) {
	if scale != 1 && scale != 2 && scale != 4 {
		scale = 2
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if idemKey != "" {
		for _, t := range s.tasks {
			if t.OrganizationID == orgID && t.ProjectID == projectID && t.IdempotencyKey == idemKey {
				return t, true
			}
		}
	}
	s.seq++
	now := time.Now().UTC().Format(time.RFC3339)
	rec := TaskRecord{
		TaskID:           "imagesr-" + time.Now().UTC().Format("20060102150405") + "-" + string(rune('a'+s.seq%26)),
		AppID:            s.AppID,
		Source:           source,
		UserID:           userID,
		OrganizationID:   orgID,
		ProjectID:        projectID,
		IdempotencyKey:   idemKey,
		Status:           "queued",
		SourceArtifactID: sourceArt,
		Scale:            scale,
		Creativity:       creativity,
		CreatedAt:        now,
		UpdatedAt:        now,
	}
	s.tasks = append(s.tasks, rec)
	return rec, false
}

func (s *Server) listTasks(orgID, projectID string) []TaskRecord {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]TaskRecord, 0)
	for i := len(s.tasks) - 1; i >= 0; i-- {
		t := s.tasks[i]
		if t.OrganizationID != orgID {
			continue
		}
		if projectID != "" && t.ProjectID != projectID {
			continue
		}
		out = append(out, t)
	}
	return out
}

type httpRuntimeForwarder struct {
	baseURL   string
	appID     string
	tokenPath string
	client    *http.Client
}

func (f *httpRuntimeForwarder) Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error) {
	rawTok, err := os.ReadFile(f.tokenPath)
	if err != nil {
		return 0, nil, errors.New("projected sa token unavailable")
	}
	url := strings.TrimRight(f.baseURL, "/") + "/internal/v1/operator-engine/" + f.appID + "/" + strings.TrimLeft(subPath, "/")
	req, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(rawTok)))
	if len(body) > 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := f.client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return resp.StatusCode, out, err
}

func writeErr(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{"errorCode": code, "message": msg})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func main() {
	appID := os.Getenv("VF_APP_ID")
	if appID == "" {
		appID = "image-sr"
	}
	tokenPath := os.Getenv("OPERATOR_ENGINE_TOKEN_PATH")
	if tokenPath == "" {
		tokenPath = "/var/run/secrets/verdantflare/operator-engine/token"
	}
	srv := &Server{
		AppID: appID,
		Runtime: &httpRuntimeForwarder{
			baseURL:   os.Getenv("STATION_RUNTIME_URL"),
			appID:     appID,
			tokenPath: tokenPath,
			client:    &http.Client{Timeout: 15 * time.Second},
		},
	}
	addr := os.Getenv("LISTEN_ADDR")
	if addr == "" {
		addr = ":8080"
	}
	log.Printf("image-sr-control listening on %s", addr)
	if err := http.ListenAndServe(addr, srv); err != nil {
		log.Fatal(err)
	}
}
