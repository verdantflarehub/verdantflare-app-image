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
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"strings"
	"sync"
	"text/template"
	"time"
)

//go:embed dashboard.html
var embeddedDashboardHTML string
var dashboardTemplate = template.Must(template.New("dashboard").Delims("[[%", "%]]").Parse(strings.ReplaceAll(embeddedDashboardHTML, "\r\n", "\n")))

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
		return []ToolSpec{s.Tool, budgetSpec(s.Tool)}
	}
	return nil
}

type TaskRefPreview struct {
	ArtifactID string `json:"artifactId"`
	PreviewURL string `json:"previewUrl,omitempty"`
}

type TaskRecord struct {
	Archive           *srArchive       `json:"srArchive,omitempty"`
	GalleryHidden     bool             `json:"galleryHidden,omitempty"`
	CleanupKind       string           `json:"cleanupKind,omitempty"`
	TaskID            string           `json:"taskId"`
	AppID             string           `json:"appId"`
	Source            string           `json:"source"` // "ui" or "mcp"
	UserID            string           `json:"userId"`
	OrganizationID    string           `json:"organizationId"`
	ProjectID         string           `json:"projectId"`
	IdempotencyKey    string           `json:"idempotencyKey,omitempty"`
	ParamsDigest      string           `json:"paramsDigest,omitempty"`
	Status            string           `json:"status"`
	SourceArtifactID  string           `json:"sourceArtifactId,omitempty"`
	OutputArtifactID  string           `json:"outputArtifactId,omitempty"`
	ErrorCode         string           `json:"errorCode,omitempty"`
	Scale             int              `json:"scale,omitempty"`
	Creativity        int              `json:"creativity,omitempty"`
	Params            map[string]any   `json:"params,omitempty"`
	Result            map[string]any   `json:"result,omitempty"`
	InputPreviewURL   string           `json:"inputPreviewUrl,omitempty"`
	OutputPreviewURL  string           `json:"outputPreviewUrl,omitempty"`
	ReferencePreviews []TaskRefPreview `json:"referencePreviews,omitempty"`
	CreatedAt         string           `json:"createdAt"`
	UpdatedAt         string           `json:"updatedAt"`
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
	Spec           OperatorSpec
	AppVersion     string
	StudioToken    string
	Store          TaskStore
	Runtime        RuntimeForwarder
	Leases         LeaseClient
	StopGate       *RuntimeStopGate
	IsStopped      func(ctx context.Context) bool
	IsStoppedFresh func(ctx context.Context) bool
	Execute        func(ctx context.Context, task TaskRecord, lease *LeaseGrant) (map[string]any, error)
	Authorize      func(ctx context.Context, userID, orgID, projectID, sourceArtifactID string, requireWrite bool) (*ResolvedInput, error)
	SRExecutor     *ImageSRExecutor
	Projects       *AppProjectClient

	archiveMu  [32]sync.Mutex
	mu         sync.Mutex
	seq        int
	tasks      []TaskRecord
	thumbMu    sync.RWMutex
	thumbCache map[string]string
}

func ImageSRSpec() OperatorSpec {
	return OperatorSpec{
		AppID:       "image-sr",
		AppVersion:  "0.2.19",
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
					"seed":               map[string]any{"type": "integer"},
					"repeat_passes":      map[string]any{"type": "integer"},
					"async":              map[string]any{"type": "boolean"},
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
		AppVersion:  "0.2.24",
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
		AppVersion:  "0.2.17",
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
	var page strings.Builder
	if err := dashboardTemplate.Execute(&page, dashboardData(s.Spec.AppID)); err != nil {
		panic(err)
	}
	normalized := page.String()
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
	if s.Spec.AppID == "image-sr" && (r.URL.Path == libraryPath || r.URL.Path == cleanupPath || (s.Projects != nil && (r.URL.Path == "/api/v1/tasks" || strings.HasPrefix(r.URL.Path, "/api/v1/tasks/")))) && !s.hasValidStudioBearer(r) {
		writeErr(w, 403, "PERMISSION_DENIED", "invalid studio app token")
		return
	}
	if s.Spec.AppID == "image-sr" && r.URL.Path == libraryPath {
		s.handleLibrary(w, r)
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
		if sub != "reclaim" && !strings.HasPrefix(sub, "jobs/") && s.isStoppedFresh(r.Context()) {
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
	if r.Method == http.MethodPost && sub == "warm" && s.SRExecutor != nil && s.SRExecutor.Configured() {
		status, resp, err := s.SRExecutor.WarmManual(r.Context())
		if err != nil {
			writeErr(w, http.StatusBadGateway, "RUNTIME_UNAVAILABLE", err.Error())
			return
		}
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.WriteHeader(status)
		_, _ = w.Write(resp)
		return
	}
	if r.Method == http.MethodPost && sub == "reclaim" && s.SRExecutor != nil && s.SRExecutor.Configured() {
		status, resp, err := s.SRExecutor.ReclaimManual(r.Context())
		if err != nil {
			writeErr(w, http.StatusBadGateway, "RUNTIME_UNAVAILABLE", err.Error())
			return
		}
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
		w.WriteHeader(status)
		_, _ = w.Write(resp)
		return
	}
	if r.Method == http.MethodPost && sub == "warm" && s.Spec.GPUCount > 0 && s.Leases != nil {
		grant, err := s.Leases.Acquire(r.Context(), s.Spec.AppID, "warm-"+s.Spec.AppID, s.Spec.GPUCount)
		if err != nil {
			st, code := ErrorCodeOf(err)
			if code == "" || st >= 500 {
				st = http.StatusConflict
				code = "LEASE_REQUIRED"
			}
			writeErr(w, st, code, err.Error())
			return
		}
		body, _ = json.Marshal(map[string]any{"leaseId": grant.LeaseID})
	} else if r.Method == http.MethodPost && sub == "reclaim" && len(bytes.TrimSpace(body)) == 0 {
		body = []byte(`{}`)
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
	if s.Spec.AppID == "image-sr" {
		projectID = ""
	}
	if supportsCleanup(s.Spec.AppID) && r.URL.Path == cleanupPath && r.Method == http.MethodPost {
		s.handleCleanup(w, r, userID, orgID, projectID)
		return
	}
	if r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodGet {
		items, err := s.listTasks(r.Context(), orgID, projectID)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		if supportsCleanup(s.Spec.AppID) {
			visible := items[:0]
			for _, t := range items {
				if t.GalleryHidden || (s.Spec.AppID == "image-sr" && t.UserID != userID) {
					continue
				}
				if t.UserID == userID && t.AppID == s.Spec.AppID {
					t.CleanupKind = cleanupKind(t)
				}
				visible = append(visible, t)
			}
			items = visible
		}
		for i := range items {
			items[i] = dashboardTask(items[i])
		}
		s.populateTaskListThumbnails(items)
		writeJSON(w, http.StatusOK, map[string]any{"items": items})
		return
	}
	if r.URL.Path == "/api/v1/tasks" && r.Method == http.MethodPost {
		var raw map[string]any
		if err := json.NewDecoder(io.LimitReader(r.Body, 64<<10)).Decode(&raw); err != nil {
			writeErr(w, http.StatusBadRequest, "INVALID_ARGUMENT", "invalid task payload")
			return
		}
		params, _ := raw["params"].(map[string]any)
		field := removedBudgetField(raw)
		if key := removedBudgetField(params); field == "" && key != "" {
			field = "params." + key
		}
		if field != "" {
			const code = "unsupported_parameter"
			writeJSON(w, http.StatusBadRequest, map[string]any{"code": code, "errorCode": code, "field": field, "message": "Remove this field and query the operator budget tool."})
			return
		}
		if s.isStoppedFresh(r.Context()) {
			s.FailQueuedTasks(r.Context(), "APP_STOPPED", "application is stopped")
			writeErr(w, http.StatusConflict, "APP_STOPPED", "application is stopped")
			return
		}
		if projectID == "" {
			if p, ok := raw["projectId"].(string); ok {
				projectID = strings.TrimSpace(p)
			} else if p, ok := raw["project_id"].(string); ok {
				projectID = strings.TrimSpace(p)
			}
		}
		idemKey, _ := raw["idempotencyKey"].(string)

		if params == nil {
			params = cloneWithoutKeys(raw, "projectId", "idempotencyKey", "params")
		}
		var srcArt string
		if s.Spec.AppID == "image-sr" {
			srcArt, _ = raw["sourceArtifactId"].(string)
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
			srcArt = strings.TrimSpace(srcArt)
			if strings.HasPrefix(srcArt, "up-") || strings.HasPrefix(srcArt, "im-") {
				projectID = ""
			}
			params["sourceArtifactId"] = srcArt
			params["source_artifact_id"] = srcArt
		}
		asyncFlag := true
		if wv, ok := raw["wait"].(bool); ok && wv {
			asyncFlag = false
		}
		if av, ok := raw["async"].(bool); ok {
			asyncFlag = av
		}
		rec, replayed, err := s.submitTaskWithOptions(r.Context(), "ui", userID, orgID, projectID, strings.TrimSpace(idemKey), srcArt, params, asyncFlag)
		if err != nil {
			st, code := ErrorCodeOf(err)
			writeErr(w, st, code, err.Error())
			return
		}
		code := http.StatusCreated
		if replayed {
			code = http.StatusOK
		}
		writeJSON(w, code, dashboardTask(rec))
		return
	}
	if strings.HasPrefix(r.URL.Path, "/api/v1/tasks/") && r.Method == http.MethodGet {
		taskID := strings.TrimPrefix(r.URL.Path, "/api/v1/tasks/")
		rec, ok, err := s.getTask(r.Context(), orgID, taskID)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, "INTERNAL_ERROR", err.Error())
			return
		}
		if !ok || (s.Spec.AppID == "image-sr" && rec.UserID != userID) {
			writeErr(w, http.StatusNotFound, "NOT_FOUND", "task not found")
			return
		}
		rec = dashboardTask(rec)
		s.populateTaskPreviews(&rec)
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
			writeMCPToolError(w, http.StatusForbidden, rpc.ID, "PERMISSION_DENIED", "verified caller identity required")
			return
		}
		var call struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		}
		if err := json.Unmarshal(rpc.Params, &call); err != nil {
			writeMCPToolError(w, http.StatusNotFound, rpc.ID, "UNKNOWN_TOOL", "unknown tool")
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
			writeMCPToolError(w, http.StatusNotFound, rpc.ID, "UNKNOWN_TOOL", "unknown tool")
			return
		}
		if rejectControls(w, rpc.ID, call.Arguments) {
			return
		}
		if strings.HasSuffix(call.Name, ".budget") {
			s.quote(w, r, rpc.ID, userID, orgID, call.Arguments)
			return
		}
		if s.isStoppedFresh(r.Context()) {
			s.FailQueuedTasks(r.Context(), "APP_STOPPED", "application is stopped")
			writeMCPToolError(w, http.StatusConflict, rpc.ID, "APP_STOPPED", "application is stopped")
			return
		}
		for _, reqField := range matched.RequiredFields {
			v, ok := call.Arguments[reqField]
			if !ok || v == nil || (isString(v) && strings.TrimSpace(v.(string)) == "") {
				writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", reqField+" is required")
				return
			}
		}
		projectID, _ := call.Arguments["project_id"].(string)
		if hdrProj := strings.TrimSpace(r.Header.Get("X-Project-Id")); hdrProj != "" && projectID != "" && hdrProj != projectID {
			writeMCPToolError(w, http.StatusBadRequest, rpc.ID, "INVALID_ARGUMENT", "project_scope_mismatch")
			return
		}
		idemKey, _ := call.Arguments["request_id"].(string)
		if idemKey == "" {
			idemKey, _ = call.Arguments["idempotency_key"].(string)
		}
		srcArt, _ := call.Arguments["source_artifact_id"].(string)
		asyncMode := false
		if av, ok := call.Arguments["async"].(bool); ok && av {
			asyncMode = true
		}
		params := cloneWithoutKeys(call.Arguments, "request_id", "idempotency_key", "async")
		rec, _, err := s.submitTaskWithOptions(r.Context(), "mcp", userID, orgID, strings.TrimSpace(projectID), strings.TrimSpace(idemKey), strings.TrimSpace(srcArt), params, asyncMode)
		if err != nil {
			st, code := ErrorCodeOf(err)
			writeMCPToolError(w, st, rpc.ID, code, err.Error())
			return
		}
		res := map[string]any{
			"task_id":         rec.TaskID,
			"request_id":      rec.IdempotencyKey,
			"status":          rec.Status,
			"operator_app_id": s.Spec.AppID,
			"tool":            matched.Name,
			"project_id":      rec.ProjectID,
			"created_at":      rec.CreatedAt,
		}
		if rec.AppID == "image-sr" && rec.Status == "succeeded" {
			for _, k := range []string{"width", "height", "media_type", "size_bytes", "sha256", "new_revision_id", "station_receipt"} {
				if v, ok := rec.Result[k]; ok {
					res[k] = v
				}
			}
			receipt, _ := rec.Result["station_receipt"].(map[string]any)
			fixed, _ := receipt["artifact_id"].(string)
			if rec.Archive == nil || !strings.HasPrefix(fixed, "vfa1_") || !stationID.MatchString(fixed[5:]) {
				writeMCPToolError(w, 503, rpc.ID, errSRArchive.Code, errSRArchive.Message)
				return
			}
			res["artifact_id"] = fixed
		} else if rec.Status != "archive_pending" {
			for k, v := range rec.Result {
				res[k] = v
			}
		}
		isErr := rec.Status == "failed"
		if isErr && rec.ErrorCode != "" {
			res["code"] = rec.ErrorCode
			res["error_code"] = rec.ErrorCode
			res["error"] = map[string]any{"code": rec.ErrorCode, "message": fmt.Sprintf("%v", rec.Result["error"])}
		}
		httpStatus := http.StatusOK
		if isErr && rec.ErrorCode == "APP_STOPPED" {
			httpStatus = http.StatusConflict
		}
		writeMCPToolResult(w, httpStatus, rpc.ID, res, isErr)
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
	srcArt := ""
	if params != nil {
		if v, ok := params["source_artifact_id"].(string); ok && v != "" {
			srcArt = v
		} else if v, ok := params["sourceArtifactId"].(string); ok && v != "" {
			srcArt = v
		}
	}
	return s.submitTaskWithOptions(ctx, source, userID, orgID, projectID, idemKey, srcArt, params, false)
}

func (s *Server) submitTaskWithOptions(ctx context.Context, source, userID, orgID, projectID, idemKey, srcArt string, params map[string]any, asyncMode bool) (TaskRecord, bool, error) {
	if s.Spec.Tool.Name == "imagemoss.generate" && s.SRExecutor != nil {
		e := s.SRExecutor
		if !e.Configured() || !e.Leases.Configured() || e.Projects == nil || e.Projects.ProjectURL == "" || e.Projects.ProjectToken == "" || e.Projects.ArtifactRoot == "" || s.Authorize == nil {
			return TaskRecord{}, false, &ControlError{Status: 503, Code: "MOSS_NOT_CONFIGURED", Message: "MOSS execution unavailable"}
		}
	}
	// Pre-admission project & organization ACL check (S10 hard gate: 0 ledger rows inserted on 403/404).
	var resolved *ResolvedInput
	if s.Authorize != nil {
		var authErr error
		resolved, authErr = s.Authorize(ctx, userID, orgID, projectID, srcArt, true)
		if authErr != nil {
			return TaskRecord{}, false, authErr
		}
		// Re-verify fresh stop gate right after external ACL round-trip so stop transitions
		// racing with project authorization never insert a new row into tasks.
		if s.isStoppedFresh(ctx) {
			s.FailQueuedTasks(ctx, "APP_STOPPED", "application is stopped")
			return TaskRecord{}, false, ErrAppStopped
		}
	}

	if s.Spec.AppID == "image-sr" && s.SRExecutor != nil && s.SRExecutor.Configured() {
		c := s.SRExecutor.Projects
		if c == nil || (projectID != "" && (c.ProjectURL == "" || c.ProjectToken == "")) || c.ArtifactRoot == "" || c.ArtifactURL == "" || c.ArtifactToken == "" || s.Authorize == nil {
			return TaskRecord{}, false, &ControlError{Status: 503, Code: "ARCHIVE_UNAVAILABLE", Message: "image archive unavailable"}
		}
	}
	if s.Spec.AppID == "image-sr" && projectID == "" {
		if idemKey != "" {
			idemKey = sha256HexBytes([]byte(userID + "\x00" + idemKey))
		}
		if resolved != nil {
			probe := TaskRecord{Scale: 2}
			populateImageSRFields(&probe, params)
			if resolved.Width > 0 && resolved.Height > 0 && resolved.Width > 40000000/probe.Scale/probe.Scale/resolved.Height {
				return TaskRecord{}, false, &ControlError{Status: 400, Code: "IMAGE_TOO_LARGE", Message: "output exceeds 40 MP"}
			}
		}
	}
	digest := computeDigest(params)
	buildRecord := func(seq int64) TaskRecord {
		now := nowRFC3339()
		rec := TaskRecord{
			TaskID:         fmt.Sprintf("%s-%s-%04d", s.Spec.AppID, time.Now().UTC().Format("20060102150405"), seq),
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

	var rec TaskRecord
	var replayed bool
	if s.Store != nil {
		var err error
		rec, replayed, err = s.Store.CreateOrReplay(ctx, buildRecord, orgID, projectID, idemKey, digest)
		if err != nil {
			return rec, replayed, err
		}
		if replayed {
			return s.replaySR(ctx, rec, userID, resolved)
		}
	} else {
		s.mu.Lock()
		if idemKey != "" {
			for _, t := range s.tasks {
				if t.OrganizationID == orgID && t.ProjectID == projectID && t.IdempotencyKey == idemKey {
					if t.ParamsDigest != digest {
						s.mu.Unlock()
						return TaskRecord{}, false, ErrIdempotencyConflict
					}
					s.mu.Unlock()
					return s.replaySR(ctx, t, userID, resolved)
				}
			}
		}
		s.seq++
		rec = buildRecord(int64(s.seq))
		s.tasks = append(s.tasks, rec)
		s.mu.Unlock()
	}

	if s.SRExecutor != nil && s.SRExecutor.Configured() {
		if asyncMode {
			bgCtx := context.WithoutCancel(ctx)
			go func() {
				_, _ = s.SRExecutor.RunTask(bgCtx, s, rec, resolved)
			}()
			return rec, false, nil
		}
		doneRec, execErr := s.SRExecutor.RunTask(ctx, s, rec, resolved)
		if execErr != nil && errors.Is(execErr, ErrAppStopped) {
			return doneRec, false, ErrAppStopped
		}
		if execErr != nil && doneRec.Status == "archive_pending" {
			return doneRec, false, errSRArchive
		}
		return doneRec, false, nil
	}

	if s.Execute != nil {
		runExec := func(runCtx context.Context) TaskRecord {
			var lease *LeaseGrant
			if s.Spec.GPUCount > 0 && s.Leases != nil {
				g, lErr := s.Leases.Acquire(runCtx, s.Spec.AppID, rec.TaskID, s.Spec.GPUCount)
				if lErr != nil {
					_, code := ErrorCodeOf(lErr)
					return s.markTaskFailed(runCtx, rec, firstNonEmpty(code, "LEASE_FAILED"), lErr.Error())
				}
				lease = &g
				defer func() { _ = s.Leases.Release(runCtx, g.LeaseID) }()
			}
			rec.Status = "running"
			rec.UpdatedAt = nowRFC3339()
			s.saveTask(runCtx, rec)

			out, execErr := s.Execute(runCtx, rec, lease)
			if execErr != nil {
				_, code := ErrorCodeOf(execErr)
				return s.markTaskFailed(runCtx, rec, firstNonEmpty(code, "EXECUTION_FAILED"), execErr.Error())
			}
			rec.Status = "succeeded"
			rec.Result = out
			if out != nil {
				if aid, ok := out["output_artifact_id"].(string); ok && aid != "" {
					rec.OutputArtifactID = aid
				} else if aid, ok := out["artifact_id"].(string); ok && aid != "" {
					rec.OutputArtifactID = aid
				}
			}
			rec.UpdatedAt = nowRFC3339()
			s.saveTask(runCtx, rec)
			return rec
		}
		if asyncMode {
			bgCtx := context.WithoutCancel(ctx)
			go func() { _ = runExec(bgCtx) }()
			return rec, false, nil
		}
		rec = runExec(ctx)
	}
	return rec, false, nil
}

func (s *Server) isStoppedNow(ctx context.Context) bool {
	if s == nil {
		return false
	}
	if s.IsStopped != nil {
		return s.IsStopped(ctx)
	}
	if s.StopGate != nil {
		return s.StopGate.IsStopped(ctx)
	}
	if s.SRExecutor != nil && s.SRExecutor.StopGate != nil {
		return s.SRExecutor.StopGate.IsStopped(ctx)
	}
	return false
}

func (s *Server) isStoppedFresh(ctx context.Context) bool {
	if s == nil {
		return false
	}
	if s.IsStoppedFresh != nil {
		return s.IsStoppedFresh(ctx)
	}
	if s.StopGate != nil && s.IsStopped == nil {
		return s.StopGate.IsStoppedFresh(ctx)
	}
	if s.IsStopped != nil {
		return s.IsStopped(ctx)
	}
	if s.SRExecutor != nil && s.SRExecutor.StopGate != nil {
		return s.SRExecutor.StopGate.IsStoppedFresh(ctx)
	}
	return false
}

func (s *Server) saveTask(ctx context.Context, rec TaskRecord) error {
	if rec.Result != nil {
		if aid, ok := rec.Result["output_artifact_id"].(string); ok && aid != "" {
			rec.OutputArtifactID = aid
		} else if aid, ok := rec.Result["artifact_id"].(string); ok && aid != "" {
			rec.OutputArtifactID = aid
		}
	}
	if s.Store != nil {
		return s.Store.Update(ctx, rec)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.tasks {
		if s.tasks[i].TaskID == rec.TaskID {
			s.tasks[i] = rec
			return nil
		}
	}
	return errors.New("task missing")
}

func (s *Server) markTaskFailed(ctx context.Context, rec TaskRecord, code, message string) TaskRecord {
	rec.Status = "failed"
	rec.ErrorCode = code
	rec.Result = map[string]any{
		"error":      code + ": " + message,
		"error_code": code,
		"code":       code,
		"message":    message,
	}
	rec.UpdatedAt = nowRFC3339()
	s.saveTask(ctx, rec)
	return rec
}

func (s *Server) HasQueuedTasks(ctx context.Context) bool {
	if s.Store != nil {
		ok, err := s.Store.HasQueued(ctx)
		return err == nil && ok
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, t := range s.tasks {
		if t.Status == "queued" {
			return true
		}
	}
	return false
}

// FailQueuedTasks immediately marks all unleased queued tasks as failed with APP_STOPPED,
// leaving any running leased tasks untouched to finish and write back (D2 / S7).
func (s *Server) FailQueuedTasks(ctx context.Context, code, message string) int {
	if s.Store != nil {
		n, _ := s.Store.FailQueued(ctx, code, message)
		return n
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := nowRFC3339()
	n := 0
	for i := range s.tasks {
		if s.tasks[i].Status != "queued" {
			continue
		}
		if s.tasks[i].Result != nil {
			if lid, _ := s.tasks[i].Result["lease_id"].(string); lid != "" {
				continue
			}
		}
		s.tasks[i].Status = "failed"
		s.tasks[i].ErrorCode = code
		s.tasks[i].Result = map[string]any{
			"error":      code + ": " + message,
			"error_code": code,
			"code":       code,
			"message":    message,
		}
		s.tasks[i].UpdatedAt = now
		n++
	}
	return n
}

func (s *Server) StartBackground(ctx context.Context) {
	go func() {
		t := time.NewTicker(2 * time.Second)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				if s.HasQueuedTasks(ctx) && s.isStoppedNow(ctx) {
					s.FailQueuedTasks(ctx, "APP_STOPPED", "application is stopped")
				}
			}
		}
	}()
}

const maxListPreviewBytes = 1800 << 10

func resolveAllReferenceArtifactIDs(rec *TaskRecord) []string {
	if rec == nil {
		return nil
	}
	var ids []string
	addID := func(raw string) {
		id := strings.TrimSpace(raw)
		if id == "" || len(ids) >= 3 {
			return
		}
		for _, existing := range ids {
			if existing == id {
				return
			}
		}
		ids = append(ids, id)
	}
	addList := func(v any) {
		switch items := v.(type) {
		case []string:
			for _, s := range items {
				addID(s)
			}
		case []any:
			for _, item := range items {
				if s, ok := item.(string); ok {
					addID(s)
				}
			}
		}
	}

	addID(rec.SourceArtifactID)
	if rec.Params != nil {
		for _, k := range []string{"source_artifact_id", "sourceArtifactId", "target_artifact_id", "face_reference_artifact_id", "source_identity_artifact_id"} {
			if s, ok := rec.Params[k].(string); ok {
				addID(s)
			}
		}
		addList(rec.Params["reference_artifact_ids"])
		addList(rec.Params["reference_images"])
	}
	if rec.Result != nil {
		if meta, ok := rec.Result["metadata"].(map[string]any); ok && meta != nil {
			if s, ok := meta["source_artifact_id"].(string); ok {
				addID(s)
			}
			addList(meta["reference_artifact_ids"])
		}
	}
	return ids
}

func resolveInputArtifactID(rec *TaskRecord) string {
	ids := resolveAllReferenceArtifactIDs(rec)
	if len(ids) > 0 {
		return ids[0]
	}
	return ""
}

func resolveOutputArtifactID(rec *TaskRecord) string {
	if rec == nil {
		return ""
	}
	if rec.OutputArtifactID != "" {
		return rec.OutputArtifactID
	}
	if rec.Result != nil {
		if v, ok := rec.Result["output_artifact_id"].(string); ok && v != "" {
			return v
		}
		if v, ok := rec.Result["artifact_id"].(string); ok && v != "" {
			return v
		}
	}
	return ""
}

func (s *Server) cachedTaskThumbnail(rec *TaskRecord) string {
	if s == nil || rec == nil || rec.Status != "succeeded" {
		return ""
	}
	if rec.OutputPreviewURL != "" && len(rec.OutputPreviewURL) <= 96<<10 {
		return rec.OutputPreviewURL
	}
	outID := resolveOutputArtifactID(rec)
	cacheKey := rec.OrganizationID + ":" + rec.UserID + ":" + rec.ProjectID + ":" + firstNonEmpty(outID, rec.TaskID)
	s.thumbMu.RLock()
	if s.thumbCache != nil {
		if hit, ok := s.thumbCache[cacheKey]; ok {
			s.thumbMu.RUnlock()
			return hit
		}
	}
	s.thumbMu.RUnlock()

	var thumb string
	if s.Projects != nil && outID != "" {
		c, scope := taskMedia(s.Projects, *rec)
		thumb = c.LoadArtifactThumbnailDataURL(scope, outID, 320)
	}
	if thumb == "" && rec.Result != nil {
		if localOut, ok := rec.Result["local_output_path"].(string); ok && localOut != "" {
			if b, err := os.ReadFile(localOut); err == nil {
				thumb = BuildThumbnailDataURL(b, 320)
			}
		}
	}
	if thumb != "" {
		s.thumbMu.Lock()
		if s.thumbCache == nil || len(s.thumbCache) >= 256 {
			s.thumbCache = make(map[string]string, 64)
		}
		s.thumbCache[cacheKey] = thumb
		s.thumbMu.Unlock()
	}
	return thumb
}

func (s *Server) populateTaskListThumbnails(items []TaskRecord) {
	budgetUsed := 0
	for i := range items {
		rec := &items[i]
		if outID := resolveOutputArtifactID(rec); outID != "" {
			rec.OutputArtifactID = outID
		}
		if inID := resolveInputArtifactID(rec); inID != "" && rec.SourceArtifactID == "" {
			rec.SourceArtifactID = inID
		}
		if rec.Status != "succeeded" {
			continue
		}
		if budgetUsed >= maxListPreviewBytes {
			rec.OutputPreviewURL = ""
			rec.InputPreviewURL = ""
			continue
		}
		thumb := s.cachedTaskThumbnail(rec)
		if thumb != "" && budgetUsed+len(thumb) <= maxListPreviewBytes {
			rec.OutputPreviewURL = thumb
			budgetUsed += len(thumb)
		} else {
			rec.OutputPreviewURL = ""
		}
		rec.InputPreviewURL = ""
	}
}

func (s *Server) populateTaskPreviews(rec *TaskRecord) {
	if rec == nil {
		return
	}
	c, scope := taskMedia(s.Projects, *rec)
	refIDs := resolveAllReferenceArtifactIDs(rec)
	if len(refIDs) > 0 && rec.SourceArtifactID == "" {
		rec.SourceArtifactID = refIDs[0]
	}
	if rec.InputPreviewURL == "" && s.Projects != nil && len(refIDs) > 0 {
		rec.InputPreviewURL = c.LoadArtifactPreviewDataURL(scope, refIDs[0], 1080)
	}
	if len(refIDs) > 0 && len(rec.ReferencePreviews) == 0 {
		refs := make([]TaskRefPreview, 0, len(refIDs))
		for idx, id := range refIDs {
			var thumb string
			if s.Projects != nil {
				thumb = c.LoadArtifactThumbnailDataURL(scope, id, 320)
			}
			if thumb == "" && idx == 0 && rec.InputPreviewURL != "" {
				thumb = rec.InputPreviewURL
			}
			refs = append(refs, TaskRefPreview{ArtifactID: id, PreviewURL: thumb})
		}
		rec.ReferencePreviews = refs
	}
	if rec.Status != "succeeded" {
		return
	}
	outID := resolveOutputArtifactID(rec)
	if outID != "" {
		rec.OutputArtifactID = outID
	}
	if rec.OutputPreviewURL == "" && s.Projects != nil && outID != "" {
		rec.OutputPreviewURL = c.LoadArtifactPreviewDataURL(scope, outID, 1080)
	}
	if rec.OutputPreviewURL == "" && rec.Result != nil {
		if localOut, ok := rec.Result["local_output_path"].(string); ok && localOut != "" {
			if b, err := os.ReadFile(localOut); err == nil {
				rec.OutputPreviewURL = BuildPreviewDataURL(b, 1080)
			}
		}
	}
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

func nowRFC3339() string {
	return time.Now().UTC().Format(time.RFC3339)
}

func wrapMCPCallToolResult(structured map[string]any, isError bool) map[string]any {
	if structured == nil {
		structured = map[string]any{}
	}
	raw, err := json.Marshal(structured)
	if err != nil {
		raw = []byte("{}")
	}
	return map[string]any{
		"content": []map[string]any{
			{"type": "text", "text": string(raw)},
		},
		"structuredContent": structured,
		"isError":           isError,
	}
}

func writeMCPToolResult(w http.ResponseWriter, status int, id any, structured map[string]any, isError bool) {
	writeJSON(w, status, map[string]any{
		"jsonrpc": "2.0",
		"id":      id,
		"result":  wrapMCPCallToolResult(structured, isError),
	})
}

func writeMCPToolError(w http.ResponseWriter, status int, id any, code, message string) {
	if code == "" {
		code = "INTERNAL_ERROR"
	}
	if status <= 0 {
		status = http.StatusInternalServerError
	}
	structured := map[string]any{
		"status":     "failed",
		"code":       code,
		"error_code": code,
		"error": map[string]any{
			"code":      code,
			"message":   message,
			"retryable": status >= 500,
		},
	}
	writeMCPToolResult(w, status, id, structured, true)
}

func writeErr(w http.ResponseWriter, status int, code, msg string) {
	writeJSON(w, status, map[string]any{"code": code, "errorCode": code, "error_code": code, "message": msg})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
