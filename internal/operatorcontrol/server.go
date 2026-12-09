// Package operatorcontrol implements the shared lightweight CPU-only control plane
// for VerdantFlare Image Operator Apps (image-sr, image-moss, image-face-fusion).
package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"regexp"
	"strings"
	"sync"
	"time"
)

//go:embed dashboard.html
var embeddedDashboardHTML string

const maxLogBytes = 64 << 10
const maxEventsCount = 50

var (
	reBearer    = regexp.MustCompile(`(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+`)
	reSecretKV  = regexp.MustCompile(`(?i)((?:token|password|passwd|secret|cookie|set-cookie|api[_-]?key)\s*[:=]\s*)([^\s,;'"&]+)`)
	reSignedURL = regexp.MustCompile(`(?i)([?&](?:X-Amz-Signature|X-Amz-Credential|Signature|sig|token|access_token)=)[^&\s'"]+`)
)

// SanitizeAndCapLogs redacts credentials/cookies/signed URLs (preserving private IPs) and caps to 64 KiB.
func SanitizeAndCapLogs(raw string) string {
	s := reBearer.ReplaceAllString(raw, "${1}[REDACTED]")
	s = reSecretKV.ReplaceAllString(s, "${1}[REDACTED]")
	s = reSignedURL.ReplaceAllString(s, "${1}[REDACTED]")
	b := []byte(s)
	if len(b) > maxLogBytes {
		b = b[len(b)-maxLogBytes:]
	}
	return string(b)
}

type ToolSpec struct {
	Name           string
	Description    string
	InputSchema    map[string]any
	RequiredFields []string
}

type OperatorSpec struct {
	AppID       string
	AppVersion  string
	ServiceName string
	DisplayName string
	Subtitle    string
	GPUCount    int
	Tool        ToolSpec
	Tools       []ToolSpec
}

func (s OperatorSpec) EffectiveServiceName() string {
	if strings.TrimSpace(s.ServiceName) != "" {
		return strings.TrimSpace(s.ServiceName)
	}
	return strings.TrimSpace(s.AppID) + "-control"
}

func (s OperatorSpec) EffectiveTools() []ToolSpec {
	if len(s.Tools) > 0 {
		return s.Tools
	}
	if strings.TrimSpace(s.Tool.Name) != "" {
		return []ToolSpec{s.Tool}
	}
	return nil
}

type TaskRecord struct {
	TaskID           string         `json:"taskId"`
	AppID            string         `json:"appId"`
	Source           string         `json:"source"` // "ui" or "mcp"
	UserID           string         `json:"userId"`
	OrganizationID   string         `json:"organizationId"`
	ProjectID        string         `json:"projectId"`
	IdempotencyKey   string         `json:"idempotencyKey,omitempty"`
	ParamsDigest     string         `json:"paramsDigest,omitempty"`
	Status           string         `json:"status"`
	SourceArtifactID string         `json:"sourceArtifactId,omitempty"`
	Scale            int            `json:"scale,omitempty"`
	Creativity       int            `json:"creativity,omitempty"`
	Params           map[string]any `json:"params,omitempty"`
	Result           map[string]any `json:"result,omitempty"`
	CreatedAt        string         `json:"createdAt"`
	UpdatedAt        string         `json:"updatedAt"`
}

type RuntimeForwarder interface {
	Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error)
}

type LeaseGrant struct {
	LeaseID      string `json:"lease_id"`
	GPUCount     int    `json:"card_count"`
	FencingToken int64  `json:"fencing_token"`
}

type LeaseClient interface {
	Acquire(ctx context.Context, appID, taskID string, gpuCount int) (LeaseGrant, error)
	Release(ctx context.Context, leaseID string) error
}

type Server struct {
	Spec        OperatorSpec
	AppVersion  string
	StudioToken string
	Store       TaskStore
	Runtime     RuntimeForwarder
	Leases      LeaseClient
	IsStopped   func(ctx context.Context) bool
	Execute     func(ctx context.Context, task TaskRecord, lease *LeaseGrant) (map[string]any, error)

	mu    sync.Mutex
	seq   int
	tasks []TaskRecord
}

func ImageSRSpec() OperatorSpec {
	return OperatorSpec{
		AppID:       "image-sr",
		AppVersion:  "0.2.1",
		DisplayName: "Kandinsky ImageSR 2.0",
		Subtitle:    "双模式图像超分（2x/4x）与原生分辨率细节增强（1x）算子应用，支持分屏对比卷轴与引擎监控。",
		GPUCount:    1,
		Tool: ToolSpec{
			Name:           "imagesr.upscale",
			Description:    "Upscale (2x/4x) or native-resolution refine (1x) an image via Kandinsky ImageSR 2.0.",
			RequiredFields: []string{"project_id", "source_artifact_id"},
			InputSchema: map[string]any{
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
		},
	}
}

func ImageMossSpec() OperatorSpec {
	return OperatorSpec{
		AppID:       "image-moss",
		AppVersion:  "0.2.6",
		DisplayName: "MOSS Image",
		Subtitle:    "中英双语版式与高保真文字海报生成算子应用。",
		GPUCount:    1,
		Tool: ToolSpec{
			Name:           "imagemoss.generate",
			Description:    "Generate typography and layout-accurate images via MOSS Image (INT8-ConvRot).",
			RequiredFields: []string{"project_id", "prompt"},
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"project_id":                 map[string]any{"type": "string"},
					"prompt":                     map[string]any{"type": "string"},
					"negative_prompt":            map[string]any{"type": "string"},
					"aspect_ratio":               map[string]any{"type": "string"},
					"resolution":                 map[string]any{"type": "string", "enum": []string{"1k", "2k"}},
					"width":                      map[string]any{"type": "integer"},
					"height":                     map[string]any{"type": "integer"},
					"steps":                      map[string]any{"type": "integer"},
					"cfg_scale":                  map[string]any{"type": "number"},
					"seed":                       map[string]any{"type": "integer"},
					"layout":                     map[string]any{"type": "object"},
					"reference_artifact_ids":     map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					"face_reference_artifact_id": map[string]any{"type": "string"},
					"request_id":                 map[string]any{"type": "string"},
				},
				"required": []string{"project_id", "prompt"},
			},
		},
	}
}

func ImageFaceFusionSpec() OperatorSpec {
	return OperatorSpec{
		AppID:       "image-face-fusion",
		AppVersion:  "0.2.7",
		DisplayName: "FaceFusion 3.9.0",
		Subtitle:    "高精度身份替换与面部超分修复算子应用。",
		GPUCount:    1,
		Tool: ToolSpec{
			Name:           "facefusion.swap",
			Description:    "Swap source face identity onto target image artifact with optional face restoration.",
			RequiredFields: []string{"project_id", "target_artifact_id", "source_identity_artifact_id"},
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"project_id":                  map[string]any{"type": "string"},
					"target_artifact_id":          map[string]any{"type": "string"},
					"source_identity_artifact_id": map[string]any{"type": "string"},
					"identity_strength":           map[string]any{"type": "number"},
					"restore_face":                map[string]any{"type": "boolean"},
					"restoration_fidelity":        map[string]any{"type": "number"},
					"target_face_index":           map[string]any{"type": "integer"},
					"request_id":                  map[string]any{"type": "string"},
				},
				"required": []string{"project_id", "target_artifact_id", "source_identity_artifact_id"},
			},
		},
	}
}

func NewServer(spec OperatorSpec) *Server {
	return &Server{Spec: spec}
}

func (s *Server) EffectiveAppVersion() string {
	if v := strings.TrimSpace(s.AppVersion); v != "" {
		return v
	}
	if v := strings.TrimSpace(os.Getenv("VF_APP_VERSION")); v != "" {
		return v
	}
	if v := strings.TrimSpace(s.Spec.AppVersion); v != "" {
		return v
	}
	return "0.2.1"
}

func (s *Server) InitStoreFromEnv(ctx context.Context) error {
	if s.Store != nil {
		return nil
	}
	pgStore, configured, err := OpenPostgresTaskStoreFromEnv(ctx, s.Spec.AppID, os.Getenv)
	if err != nil {
		return err
	}
	if configured && pgStore != nil {
		s.Store = pgStore
	}
	return nil
}

func (s *Server) Close() {
	if s != nil && s.Store != nil {
		s.Store.Close()
	}
}

func contextPlaceholder() context.Context {
	return context.Background()
}

func withShortTimeout(d time.Duration) (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.Background(), d)
}

func (s *Server) renderDashboardHTML() string {
	normalized := strings.ReplaceAll(embeddedDashboardHTML, "\r\n", "\n")
	return strings.NewReplacer(
		"{{TITLE}}", s.Spec.DisplayName,
		"{{SUBTITLE}}", s.Spec.Subtitle,
		"{{APP_ID}}", s.Spec.AppID,
	).Replace(normalized)
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet && r.URL.Path == "/healthz" {
		writeJSON(w, http.StatusOK, map[string]any{"status": "ok", "appId": s.Spec.AppID, "version": s.EffectiveAppVersion()})
		return
	}
	if r.URL.Path == StudioDeclarationPath || r.URL.Path == StudioAssetIndexPath || strings.HasPrefix(r.URL.Path, StudioAssetPathPrefix) {
		s.handleStudio(w, r)
		return
	}
	if r.Method == http.MethodGet && (r.URL.Path == "/" || r.URL.Path == "/dashboard") {
		html := s.renderDashboardHTML()
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, html)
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
	sub := strings.TrimPrefix(r.URL.Path, "/api/v1/engine/")
	querySub := sub
	if strings.HasPrefix(sub, "logs/") {
		container := strings.TrimPrefix(sub, "logs/")
		sub = "logs"
		querySub = "logs?container=" + container
	} else if r.URL.RawQuery != "" {
		querySub = sub + "?" + r.URL.RawQuery
	}
	if r.Method != http.MethodGet {
		if !strings.EqualFold(strings.TrimSpace(r.Header.Get("X-App-Manage")), "true") && !s.hasValidStudioBearer(r) {
			writeErr(w, http.StatusForbidden, "PERMISSION_DENIED", "app:manage required")
			return
		}
		if sub != "reclaim" && !strings.HasPrefix(sub, "jobs/") && s.IsStopped != nil && s.IsStopped(r.Context()) {
			writeErr(w, http.StatusConflict, "APP_STOPPED", "application is stopped")
			return
		}
	}
	if s.Runtime == nil {
		writeErr(w, http.StatusServiceUnavailable, "RUNTIME_UNAVAILABLE", "runtime proxy not configured")
		return
	}
	var body []byte
	if r.Body != nil {
		body, _ = io.ReadAll(io.LimitReader(r.Body, 64<<10))
	}
	if r.Method == http.MethodPost && sub == "warm" && s.Spec.GPUCount > 0 && s.Leases != nil {
		grant, err := s.Leases.Acquire(r.Context(), s.Spec.AppID, "warm-"+s.Spec.AppID, s.Spec.GPUCount)
		if err != nil {
			writeErr(w, http.StatusConflict, "LEASE_REQUIRED", err.Error())
			return
		}
		body, _ = json.Marshal(map[string]any{"leaseId": grant.LeaseID, "gpuCount": grant.GPUCount})
	}
	status, resp, err := s.Runtime.Forward(r.Context(), r.Method, querySub, body)
	if err != nil {
		writeErr(w, http.StatusBadGateway, "RUNTIME_UNAVAILABLE", err.Error())
		return
	}
	if r.Method == http.MethodGet && sub == "logs" {
		resp = sanitizeLogsPayload(resp)
	} else if r.Method == http.MethodGet && sub == "events" {
		resp = capEventsPayload(resp)
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(resp)
}

func sanitizeLogsPayload(raw []byte) []byte {
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err == nil {
		if logs, ok := doc["logs"].(string); ok {
			doc["logs"] = SanitizeAndCapLogs(logs)
			out, _ := json.Marshal(doc)
			return out
		}
	}
	sanitized := SanitizeAndCapLogs(string(raw))
	out, _ := json.Marshal(map[string]any{"logs": sanitized})
	return out
}

func capEventsPayload(raw []byte) []byte {
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err == nil {
		if items, ok := doc["items"].([]any); ok && len(items) > maxEventsCount {
			doc["items"] = items[:maxEventsCount]
			out, _ := json.Marshal(doc)
			return out
		}
	}
	return raw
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
		items, err := s.listTasks(r.Context(), orgID, projectID)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"items": items})
		return
	}
	if r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodPost {
		if s.IsStopped != nil && s.IsStopped(r.Context()) {
			writeErr(w, http.StatusConflict, "APP_STOPPED", "application is stopped")
			return
		}
		var raw map[string]any
		if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&raw); err != nil {
			writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "invalid task payload")
			return
		}
		if projectID == "" {
			if p, ok := raw["projectId"].(string); ok {
				projectID = strings.TrimSpace(p)
			}
		}
		idemKey, _ := raw["idempotencyKey"].(string)
		params, _ := raw["params"].(map[string]any)
		if params == nil {
			params = cloneWithoutKeys(raw, "projectId", "idempotencyKey", "params")
		}
		if s.Spec.AppID == "image-sr" {
			srcArt, _ := raw["sourceArtifactId"].(string)
			if srcArt == "" {
				srcArt, _ = params["source_artifact_id"].(string)
			}
			if srcArt == "" {
				srcArt, _ = params["sourceArtifactId"].(string)
			}
			if strings.TrimSpace(srcArt) == "" {
				writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "sourceArtifactId is required")
				return
			}
			params["sourceArtifactId"] = strings.TrimSpace(srcArt)
		}
		rec, replayed, err := s.submitTask(r.Context(), "ui", userID, orgID, projectID, strings.TrimSpace(idemKey), params)
		if err != nil {
			if errors.Is(err, ErrIdempotencyConflict) {
				writeErr(w, http.StatusConflict, "IDEMPOTENCY_CONFLICT", err.Error())
				return
			}
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		code := http.StatusCreated
		if replayed {
			code = http.StatusOK
		}
		writeJSON(w, code, rec)
		return
	}
	if strings.HasPrefix(r.URL.Path, "/api/v1/tasks/") && r.Method == http.MethodGet {
		taskID := strings.TrimPrefix(r.URL.Path, "/api/v1/tasks/")
		rec, ok, err := s.getTask(r.Context(), orgID, taskID)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		if !ok {
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "task not found")
			return
		}
		writeJSON(w, http.StatusOK, rec)
		return
	}
	writeErr(w, http.StatusMethodNotAllowed, "METHOD_NOT_ALLOWED", "method not allowed")
}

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
	tools := s.Spec.EffectiveTools()
	switch rpc.Method {
	case "initialize":
		writeJSON(w, http.StatusOK, map[string]any{
			"jsonrpc": "2.0",
			"id":      rpc.ID,
			"result": map[string]any{
				"protocolVersion": "2024-11-05",
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]any{"name": s.Spec.EffectiveServiceName(), "version": s.EffectiveAppVersion()},
			},
		})
	case "tools/list":
		list := make([]map[string]any, 0, len(tools))
		for _, t := range tools {
			list = append(list, map[string]any{
				"name":        t.Name,
				"description": t.Description,
				"inputSchema": t.InputSchema,
			})
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"jsonrpc": "2.0",
			"id":      rpc.ID,
			"result":  map[string]any{"tools": list},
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
		if err := json.Unmarshal(rpc.Params, &call); err != nil {
			writeJSON(w, http.StatusNotFound, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "unknown tool"}})
			return
		}
		var matched *ToolSpec
		for i := range tools {
			if tools[i].Name == call.Name {
				matched = &tools[i]
				break
			}
		}
		if matched == nil {
			writeJSON(w, http.StatusNotFound, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "unknown tool"}})
			return
		}
		for _, reqField := range matched.RequiredFields {
			v, ok := call.Arguments[reqField]
			if !ok || v == nil || (isString(v) && strings.TrimSpace(v.(string)) == "") {
				writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32602, "message": reqField + " is required"}})
				return
			}
		}
		projectID, _ := call.Arguments["project_id"].(string)
		if hdrProj := strings.TrimSpace(r.Header.Get("X-Project-Id")); hdrProj != "" && projectID != "" && hdrProj != projectID {
			writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32602, "message": "project_scope_mismatch"}})
			return
		}
		idemKey, _ := call.Arguments["request_id"].(string)
		if idemKey == "" {
			idemKey, _ = call.Arguments["idempotency_key"].(string)
		}
		params := cloneWithoutKeys(call.Arguments, "request_id", "idempotency_key")
		rec, _, err := s.submitTask(r.Context(), "mcp", userID, orgID, strings.TrimSpace(projectID), strings.TrimSpace(idemKey), params)
		if err != nil {
			if errors.Is(err, ErrIdempotencyConflict) {
				writeJSON(w, http.StatusConflict, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32009, "message": "IDEMPOTENCY_CONFLICT"}})
				return
			}
			writeJSON(w, http.StatusInternalServerError, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32603, "message": err.Error()}})
			return
		}
		res := map[string]any{
			"task_id":         rec.TaskID,
			"request_id":      rec.IdempotencyKey,
			"status":          rec.Status,
			"operator_app_id": s.Spec.AppID,
			"tool":            matched.Name,
			"created_at":      rec.CreatedAt,
		}
		for k, v := range rec.Result {
			res[k] = v
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"jsonrpc": "2.0",
			"id":      rpc.ID,
			"result":  res,
		})
	default:
		writeJSON(w, http.StatusBadRequest, map[string]any{"jsonrpc": "2.0", "id": rpc.ID, "error": map[string]any{"code": -32601, "message": "method not found"}})
	}
}

func populateImageSRFields(rec *TaskRecord, params map[string]any) {
	if src, ok := params["source_artifact_id"].(string); ok && src != "" {
		rec.SourceArtifactID = src
	} else if src, ok := params["sourceArtifactId"].(string); ok && src != "" {
		rec.SourceArtifactID = src
	}
	if v, ok := params["scale"].(float64); ok && (v == 1 || v == 2 || v == 4) {
		rec.Scale = int(v)
	} else if v, ok := params["scale"].(int); ok && (v == 1 || v == 2 || v == 4) {
		rec.Scale = v
	}
	if v, ok := params["creativity"].(float64); ok {
		rec.Creativity = int(v)
	} else if v, ok := params["creativity"].(int); ok {
		rec.Creativity = v
	}
}

func (s *Server) submitTask(ctx context.Context, source, userID, orgID, projectID, idemKey string, params map[string]any) (TaskRecord, bool, error) {
	digest := computeDigest(params)
	buildRecord := func(seq int64) TaskRecord {
		now := time.Now().UTC().Format(time.RFC3339)
		rec := TaskRecord{
			TaskID:         s.Spec.AppID + "-" + time.Now().UTC().Format("20060102150405") + "-" + string(rune('a'+int(seq%26))),
			AppID:          s.Spec.AppID,
			Source:         source,
			UserID:         userID,
			OrganizationID: orgID,
			ProjectID:      projectID,
			IdempotencyKey: idemKey,
			ParamsDigest:   digest,
			Status:         "queued",
			Params:         params,
			CreatedAt:      now,
			UpdatedAt:      now,
		}
		if s.Spec.AppID == "image-sr" {
			rec.Scale = 2
			rec.Creativity = 2
			populateImageSRFields(&rec, params)
		}
		return rec
	}

	if s.Store != nil {
		rec, replayed, err := s.Store.CreateOrReplay(ctx, buildRecord, orgID, projectID, idemKey, digest)
		if err != nil || replayed {
			return rec, replayed, err
		}
		if s.Execute != nil {
			var lease *LeaseGrant
			if s.Spec.GPUCount > 0 && s.Leases != nil {
				g, lErr := s.Leases.Acquire(ctx, s.Spec.AppID, rec.TaskID, s.Spec.GPUCount)
				if lErr == nil {
					lease = &g
					defer func() { _ = s.Leases.Release(ctx, g.LeaseID) }()
				}
			}
			out, execErr := s.Execute(ctx, rec, lease)
			if execErr != nil {
				rec.Status = "failed"
				rec.Result = map[string]any{"error": execErr.Error()}
			} else {
				rec.Status = "succeeded"
				rec.Result = out
			}
			rec.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
			_ = s.Store.Update(ctx, rec)
		}
		return rec, false, nil
	}

	s.mu.Lock()
	if idemKey != "" {
		for _, t := range s.tasks {
			if t.OrganizationID == orgID && t.ProjectID == projectID && t.IdempotencyKey == idemKey {
				if t.ParamsDigest != digest {
					s.mu.Unlock()
					return TaskRecord{}, false, ErrIdempotencyConflict
				}
				s.mu.Unlock()
				return t, true, nil
			}
		}
	}
	s.seq++
	rec := buildRecord(int64(s.seq))
	s.tasks = append(s.tasks, rec)
	idx := len(s.tasks) - 1
	s.mu.Unlock()

	if s.Execute != nil {
		var lease *LeaseGrant
		if s.Spec.GPUCount > 0 && s.Leases != nil {
			g, err := s.Leases.Acquire(ctx, s.Spec.AppID, rec.TaskID, s.Spec.GPUCount)
			if err == nil {
				lease = &g
				defer func() { _ = s.Leases.Release(ctx, g.LeaseID) }()
			}
		}
		out, execErr := s.Execute(ctx, rec, lease)
		s.mu.Lock()
		if execErr != nil {
			rec.Status = "failed"
			rec.Result = map[string]any{"error": execErr.Error()}
		} else {
			rec.Status = "succeeded"
			rec.Result = out
		}
		rec.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
		s.tasks[idx] = rec
		s.mu.Unlock()
	}
	return rec, false, nil
}

func (s *Server) listTasks(ctx context.Context, orgID, projectID string) ([]TaskRecord, error) {
	if s.Store != nil {
		return s.Store.List(ctx, orgID, projectID)
	}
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
	return out, nil
}

func (s *Server) getTask(ctx context.Context, orgID, taskID string) (TaskRecord, bool, error) {
	if s.Store != nil {
		return s.Store.Get(ctx, orgID, taskID)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, t := range s.tasks {
		if t.OrganizationID == orgID && t.TaskID == taskID {
			return t, true, nil
		}
	}
	return TaskRecord{}, false, nil
}

type HTTPRuntimeForwarder struct {
	BaseURL   string
	AppID     string
	TokenPath string
	Client    *http.Client
}

func NewDefaultRuntimeForwarder(appID string) *HTTPRuntimeForwarder {
	tokenPath := os.Getenv("OPERATOR_ENGINE_TOKEN_PATH")
	if tokenPath == "" {
		tokenPath = "/var/run/secrets/verdantflare/operator-engine/token"
	}
	return &HTTPRuntimeForwarder{
		BaseURL:   os.Getenv("STATION_RUNTIME_URL"),
		AppID:     appID,
		TokenPath: tokenPath,
		Client:    &http.Client{Timeout: 15 * time.Second},
	}
}

func (f *HTTPRuntimeForwarder) Forward(ctx context.Context, method, subPath string, body []byte) (int, []byte, error) {
	rawTok, err := os.ReadFile(f.TokenPath)
	if err != nil {
		return 0, nil, errors.New("projected sa token unavailable")
	}
	url := strings.TrimRight(f.BaseURL, "/") + "/internal/v1/operator-engine/" + f.AppID + "/" + strings.TrimLeft(subPath, "/")
	req, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(rawTok)))
	if len(body) > 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	client := f.Client
	if client == nil {
		client = &http.Client{Timeout: 15 * time.Second}
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	out, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	return resp.StatusCode, out, err
}

func isString(v any) bool {
	_, ok := v.(string)
	return ok
}

func cloneWithoutKeys(in map[string]any, drop ...string) map[string]any {
	skip := make(map[string]bool, len(drop))
	for _, k := range drop {
		skip[k] = true
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		if !skip[k] {
			out[k] = v
		}
	}
	return out
}

func computeDigest(params map[string]any) string {
	if len(params) == 0 {
		return "empty"
	}
	b, _ := json.Marshal(params)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func writeErr(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{"code": code, "errorCode": code, "message": msg})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
