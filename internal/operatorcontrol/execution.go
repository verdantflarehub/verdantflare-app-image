package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"math"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

var (
	ErrAppStopped       = &ControlError{Status: http.StatusConflict, Code: "APP_STOPPED", Message: "application is stopped"}
	ErrPermissionDenied = &ControlError{Status: http.StatusForbidden, Code: "PERMISSION_DENIED", Message: "project access denied"}
	ErrProjectNotFound  = &ControlError{Status: http.StatusNotFound, Code: "NOT_FOUND", Message: "target project not found"}
	ErrAssetNotFound    = &ControlError{Status: http.StatusNotFound, Code: "ASSET_NOT_FOUND", Message: "source artifact not found in project"}
)

var safeSegmentRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$`)

// ControlError carries an HTTP status and stable machine error code.
type ControlError struct {
	Status  int
	Code    string
	Message string
}

func (e *ControlError) Error() string {
	if e.Message != "" {
		return e.Code + ": " + e.Message
	}
	return e.Code
}

func ErrorCodeOf(err error) (int, string) {
	if err == nil {
		return http.StatusOK, ""
	}
	var ce *ControlError
	if errors.As(err, &ce) {
		st := ce.Status
		if st <= 0 {
			st = http.StatusInternalServerError
		}
		return st, ce.Code
	}
	if errors.Is(err, ErrIdempotencyConflict) {
		return http.StatusConflict, "IDEMPOTENCY_CONFLICT"
	}
	msg := err.Error()
	switch {
	case strings.Contains(msg, "APP_STOPPED"):
		return http.StatusConflict, "APP_STOPPED"
	case strings.Contains(msg, "PERMISSION_DENIED"):
		return http.StatusForbidden, "PERMISSION_DENIED"
	case strings.Contains(msg, "ASSET_NOT_FOUND"), strings.Contains(msg, "NOT_FOUND"):
		return http.StatusNotFound, "NOT_FOUND"
	case strings.Contains(msg, "INVALID_ARGUMENT"):
		return http.StatusBadRequest, "INVALID_ARGUMENT"
	}
	return http.StatusInternalServerError, "INTERNAL_ERROR"
}

func newUUIDv7() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	ms := uint64(time.Now().UnixMilli())
	b[0] = byte(ms >> 40)
	b[1] = byte(ms >> 32)
	b[2] = byte(ms >> 24)
	b[3] = byte(ms >> 16)
	b[4] = byte(ms >> 8)
	b[5] = byte(ms)
	b[6] = (b[6] & 0x0f) | 0x70
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		binary.BigEndian.Uint32(b[0:4]),
		binary.BigEndian.Uint16(b[4:6]),
		binary.BigEndian.Uint16(b[6:8]),
		binary.BigEndian.Uint16(b[8:10]),
		b[10:16],
	)
}

// RuntimeStopGate probes Runtime's authoritative IsAppStopped gate via empty-lease warm
// (which never scales workloads and returns 409 APP_STOPPED when stopped vs 409 LEASE_REQUIRED when running).
type RuntimeStopGate struct {
	Runtime RuntimeForwarder
	TTL     time.Duration

	mu      sync.Mutex
	checked time.Time
	stopped bool
}

func (g *RuntimeStopGate) MarkStopped() {
	if g == nil {
		return
	}
	g.mu.Lock()
	g.stopped = true
	g.checked = time.Now()
	g.mu.Unlock()
}

func (g *RuntimeStopGate) IsStopped(ctx context.Context) bool {
	return g.check(ctx, false)
}

// IsStoppedFresh bypasses the TTL cache so write-admission endpoints (POST /api/v1/tasks,
// MCP tools/call, engine warm) and post-inference stop-drain settlement observe APP_STOPPED
// immediately without a 2-second positive-cache window.
func (g *RuntimeStopGate) IsStoppedFresh(ctx context.Context) bool {
	return g.check(ctx, true)
}

func (g *RuntimeStopGate) check(ctx context.Context, bypassCache bool) bool {
	if g == nil || g.Runtime == nil {
		return false
	}
	ttl := g.TTL
	if ttl <= 0 {
		ttl = 2 * time.Second
	}
	if !bypassCache {
		g.mu.Lock()
		if !g.checked.IsZero() && time.Since(g.checked) < ttl {
			st := g.stopped
			g.mu.Unlock()
			return st
		}
		g.mu.Unlock()
	}

	code, body, err := g.Runtime.Forward(ctx, http.MethodPost, "warm", []byte(`{}`))
	g.mu.Lock()
	defer g.mu.Unlock()
	if err == nil {
		var resp struct {
			ErrorCode string `json:"error_code"`
			Code      string `json:"code"`
		}
		_ = json.Unmarshal(body, &resp)
		ec := firstNonEmpty(resp.ErrorCode, resp.Code)
		if code == http.StatusConflict && ec == "APP_STOPPED" {
			g.stopped = true
		} else if (code == http.StatusConflict && ec == "LEASE_REQUIRED") || (code >= 200 && code < 300) {
			g.stopped = false
		}
		g.checked = time.Now()
	}
	return g.stopped
}

// ResolvedInput holds validated input image location and project snapshot metadata.
type ResolvedInput struct {
	ProjectID      string
	RevisionID     string
	ArtifactID     string
	LocalPath      string
	RawBytes       []byte
	SHA256         string
	Width          int
	Height         int
	FromProjectAPI bool
}

// AppProjectClient enforces project/org ACL against app-project (:8443) and bridges
// shared PVC (/data/projects/image) + Station Artifact v2 (:8094).
type AppProjectClient struct {
	ArtifactSubdir string
	ProjectURL     string
	ProjectToken   string
	ArtifactURL    string
	ArtifactToken  string
	ArtifactRoot   string
	HTTPClient     *http.Client
}

func NewAppProjectClientFromEnv(getenv func(string) string) *AppProjectClient {
	if getenv == nil {
		getenv = os.Getenv
	}
	projURL := strings.TrimRight(strings.TrimSpace(getenv("IMAGE_PROJECT_SERVICE_URL")), "/")
	artURL := strings.TrimRight(strings.TrimSpace(getenv("IMAGE_ARTIFACT_SERVICE_URL")), "/")
	root := strings.TrimSpace(getenv("IMAGE_ARTIFACT_ROOT"))
	if root == "" {
		root = "/data/projects/image"
	}
	projTok := firstNonEmpty(
		strings.TrimSpace(getenv("IMAGE_PROJECT_SERVICE_TOKEN")),
		strings.TrimSpace(getenv("PROJECT_SERVICE_TOKEN")),
	)
	artTok := firstNonEmpty(
		strings.TrimSpace(getenv("IMAGE_ARTIFACT_SERVICE_TOKEN")),
		strings.TrimSpace(getenv("STUDIO_ARTIFACT_SERVICE_TOKEN")),
		projTok,
	)

	tlsCfg := &tls.Config{MinVersion: tls.VersionTLS12}
	pool, err := x509.SystemCertPool()
	if err != nil || pool == nil {
		pool = x509.NewCertPool()
	}
	addedCA := false
	if pemStr := strings.TrimSpace(getenv("IMAGE_PROJECT_CA_PEM")); pemStr != "" {
		if pool.AppendCertsFromPEM([]byte(pemStr)) {
			addedCA = true
		}
	}
	if caFile := strings.TrimSpace(getenv("IMAGE_PROJECT_CA_FILE")); caFile != "" {
		if b, rErr := os.ReadFile(caFile); rErr == nil && pool.AppendCertsFromPEM(b) {
			addedCA = true
		}
	}
	if addedCA {
		tlsCfg.RootCAs = pool
	} else if strings.EqualFold(strings.TrimSpace(getenv("IMAGE_PROJECT_INSECURE_TLS")), "true") {
		tlsCfg.InsecureSkipVerify = true
	}

	return &AppProjectClient{
		ProjectURL:    projURL,
		ProjectToken:  projTok,
		ArtifactURL:   artURL,
		ArtifactToken: artTok,
		ArtifactRoot:  root,
		HTTPClient: &http.Client{
			Timeout: 30 * time.Second,
			Transport: &http.Transport{
				TLSClientConfig: tlsCfg,
			},
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}
}

func (c *AppProjectClient) Configured() bool {
	if c == nil {
		return false
	}
	if c.ProjectURL != "" {
		return true
	}
	st, err := os.Stat(c.ArtifactRoot)
	return err == nil && st.IsDir()
}

type projectOpenResponse struct {
	ProjectID  string `json:"project_id"`
	RevisionID string `json:"revision_id"`
	Manifest   struct {
		Files []struct {
			FileID     string `json:"file_id"`
			Path       string `json:"path"`
			ContentRef struct {
				StoreID    string `json:"store_id"`
				ArtifactID string `json:"artifact_id"`
				VersionID  string `json:"version_id"`
			} `json:"content_ref"`
			Content struct {
				StoreID    string `json:"store_id"`
				ArtifactID string `json:"artifact_id"`
				VersionID  string `json:"version_id"`
			} `json:"content"`
		} `json:"files"`
	} `json:"manifest"`
}

func (c *AppProjectClient) AuthorizeAndResolveInput(ctx context.Context, userID, orgID, projectID, sourceArtifactID string, requireWrite bool) (*ResolvedInput, error) {
	projectID = strings.TrimSpace(projectID)
	sourceArtifactID = strings.TrimSpace(sourceArtifactID)
	if !safeSegmentRe.MatchString(projectID) || strings.Contains(projectID, "..") {
		return nil, &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "invalid project_id"}
	}
	if strings.TrimSpace(userID) == "" || strings.TrimSpace(orgID) == "" {
		return nil, &ControlError{Status: http.StatusUnauthorized, Code: "UNAUTHENTICATED", Message: "verified identity required"}
	}
	if sourceArtifactID != "" && (!safeSegmentRe.MatchString(sourceArtifactID) || strings.Contains(sourceArtifactID, "..")) {
		return nil, &ControlError{Status: http.StatusBadRequest, Code: "INVALID_ARGUMENT", Message: "invalid source_artifact_id"}
	}

	var openSnap projectOpenResponse
	hasProjectAPI := c != nil && c.ProjectURL != ""
	if hasProjectAPI {
		if c.ProjectToken == "" {
			return nil, &ControlError{Status: http.StatusServiceUnavailable, Code: "PROJECT_AUTH_UNAVAILABLE", Message: "project service token not configured"}
		}
		payload := map[string]any{"project_id": projectID}
		if requireWrite {
			payload["require_write"] = true
		}
		rawBody, _ := json.Marshal(payload)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.ProjectURL+"/internal/v1/project/open", bytes.NewReader(rawBody))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", "Bearer "+c.ProjectToken)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-User-Id", userID)
		req.Header.Set("X-Organization-Id", orgID)
		req.Header.Set("X-Request-Id", newUUIDv7())
		resp, err := c.httpClient().Do(req)
		if err != nil {
			return nil, &ControlError{Status: http.StatusBadGateway, Code: "PROJECT_AUTH_UNAVAILABLE", Message: "project authorization service unreachable"}
		}
		defer resp.Body.Close()
		respBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
		switch resp.StatusCode {
		case http.StatusUnauthorized, http.StatusForbidden:
			return nil, ErrPermissionDenied
		case http.StatusNotFound:
			return nil, ErrProjectNotFound
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil, &ControlError{Status: http.StatusBadGateway, Code: "PROJECT_OPEN_FAILED", Message: fmt.Sprintf("project open status %d", resp.StatusCode)}
		}
		_ = json.Unmarshal(respBytes, &openSnap)
	}

	if sourceArtifactID == "" {
		return &ResolvedInput{ProjectID: projectID, RevisionID: openSnap.RevisionID}, nil
	}

	// 1. Try shared PVC local ArtifactStore (including .moss-output handoff directory)
	if c != nil && c.ArtifactRoot != "" {
		candidateDirs := []string{
			filepath.Join(c.ArtifactRoot, projectID, c.ArtifactSubdir),
			filepath.Join(c.ArtifactRoot, projectID),
			filepath.Join(c.ArtifactRoot, ".moss-output", projectID),
		}
		seenDirs := make(map[string]bool, len(candidateDirs))
		for _, dir := range candidateDirs {
			dir = filepath.Clean(dir)
			if seenDirs[dir] {
				continue
			}
			seenDirs[dir] = true
			metaPath := filepath.Join(dir, sourceArtifactID+".json")
			metaBytes, err := os.ReadFile(metaPath)
			if err != nil {
				continue
			}
			var meta struct {
				ArtifactID string `json:"artifact_id"`
				ProjectID  string `json:"project_id"`
				Filename   string `json:"filename"`
				SHA256     string `json:"sha256"`
			}
			if json.Unmarshal(metaBytes, &meta) == nil && meta.ProjectID == projectID && meta.Filename != "" {
				contentPath := filepath.Join(dir, sourceArtifactID+"-"+filepath.Base(meta.Filename))
				if shaHex, _, w, h, fErr := inspectFileSHA256AndDims(contentPath); fErr == nil {
					return &ResolvedInput{
						ProjectID:  projectID,
						RevisionID: openSnap.RevisionID,
						ArtifactID: sourceArtifactID,
						LocalPath:  contentPath,
						SHA256:     shaHex,
						Width:      w,
						Height:     h,
					}, nil
				}
			}
		}
	}

	// 2. Try project manifest + Station Artifact v2 (:8094)
	if hasProjectAPI && c.ArtifactURL != "" {
		var storeID, artID, verID string
		for _, f := range openSnap.Manifest.Files {
			cref := f.ContentRef
			if cref.ArtifactID == "" {
				cref = f.Content
			}
			if f.FileID == sourceArtifactID || f.Path == sourceArtifactID || cref.ArtifactID == sourceArtifactID {
				storeID, artID, verID = cref.StoreID, cref.ArtifactID, cref.VersionID
				break
			}
		}
		if storeID != "" && artID != "" && verID != "" {
			q := url.Values{"store_id": {storeID}, "artifact_id": {artID}}
			dlURL := c.ArtifactURL + "/v2/artifacts/" + url.PathEscape(verID) + "/content?" + q.Encode()
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, dlURL, nil)
			if err != nil {
				return nil, err
			}
			if c.ArtifactToken != "" {
				req.Header.Set("Authorization", "Bearer "+c.ArtifactToken)
			}
			req.Header.Set("X-User-Id", userID)
			req.Header.Set("X-Organization-Id", orgID)
			req.Header.Set("X-Request-Id", newUUIDv7())
			resp, err := c.httpClient().Do(req)
			if err != nil {
				return nil, &ControlError{Status: http.StatusBadGateway, Code: "ARTIFACT_DOWNLOAD_FAILED", Message: err.Error()}
			}
			defer resp.Body.Close()
			if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
				return nil, ErrPermissionDenied
			}
			if resp.StatusCode == http.StatusNotFound {
				return nil, ErrAssetNotFound
			}
			if resp.StatusCode < 200 || resp.StatusCode >= 300 {
				return nil, &ControlError{Status: http.StatusBadGateway, Code: "ARTIFACT_DOWNLOAD_FAILED", Message: fmt.Sprintf("artifact download status %d", resp.StatusCode)}
			}
			stageDir := filepath.Join(c.ArtifactRoot, projectID, "sr_inputs")
			if mkErr := os.MkdirAll(stageDir, 0o755); mkErr != nil {
				stageDir = filepath.Join(os.TempDir(), "vf-sr-inputs", projectID)
				_ = os.MkdirAll(stageDir, 0o755)
			}
			localPath := filepath.Join(stageDir, sourceArtifactID+".png")
			shaHex, _, wErr := streamReaderToFileAtomic(resp.Body, 48<<20, localPath)
			if wErr != nil {
				return nil, wErr
			}
			w, h := inspectImageDimsFile(localPath)
			return &ResolvedInput{
				ProjectID:      projectID,
				RevisionID:     openSnap.RevisionID,
				ArtifactID:     sourceArtifactID,
				LocalPath:      localPath,
				SHA256:         shaHex,
				Width:          w,
				Height:         h,
				FromProjectAPI: true,
			}, nil
		}
	}

	if hasProjectAPI {
		return nil, ErrAssetNotFound
	}
	if c != nil && c.ArtifactRoot != "" {
		if st, err := os.Stat(c.ArtifactRoot); err == nil && st.IsDir() {
			return nil, ErrAssetNotFound
		}
	}
	return &ResolvedInput{ProjectID: projectID, ArtifactID: sourceArtifactID}, nil
}

// SaveOutputArtifactFromFile streams a generated PNG from disk into the shared image-projects
// ArtifactStore and (when configured) Station Artifact v2 without loading full ~35 MB buffers into RAM.
func (c *AppProjectClient) SaveOutputArtifactFromFile(ctx context.Context, userID, orgID, projectID, expectedRevID, taskID, srcPNGPath string, meta map[string]any) (map[string]any, error) {
	artSum := sha256.Sum256([]byte("sr:" + taskID))
	artifactID := "art-" + hex.EncodeToString(artSum[:])[:16]
	filename := "sr-" + taskID + ".png"
	if meta["engine"] == "moss-image" {
		filename = "moss-" + taskID + ".png"
	}
	w, h := inspectImageDimsFile(srcPNGPath)
	now := time.Now().UTC().Format(time.RFC3339)

	outMeta := make(map[string]any, len(meta)+4)
	for k, v := range meta {
		outMeta[k] = v
	}
	outMeta["format"] = "PNG"
	if w > 0 && h > 0 {
		outMeta["width"] = w
		outMeta["height"] = h
	}

	var (
		localContentPath string
		shaHex           string
		sizeBytes        int64
	)
	if c != nil && c.ArtifactRoot != "" {
		projDir := filepath.Join(c.ArtifactRoot, projectID)
		if err := os.MkdirAll(projDir, 0o755); err == nil {
			dstPath := filepath.Join(projDir, artifactID+"-"+filename)
			if sHex, sz, cErr := copyFileAtomicAndHash(srcPNGPath, dstPath); cErr == nil {
				localContentPath = dstPath
				shaHex = sHex
				sizeBytes = sz
				recDoc := map[string]any{
					"artifact_id": artifactID,
					"project_id":  projectID,
					"filename":    filename,
					"media_type":  "image/png",
					"size_bytes":  int(sizeBytes),
					"sha256":      shaHex,
					"created_at":  now,
					"source_url":  nil,
					"metadata":    outMeta,
				}
				if rawRec, mErr := json.Marshal(recDoc); mErr == nil {
					_ = writeFileAtomic(filepath.Join(projDir, artifactID+".json"), rawRec)
				}
			}
		}
	}
	if shaHex == "" {
		sHex, sz, _, _, hErr := inspectFileSHA256AndDims(srcPNGPath)
		if hErr != nil {
			return nil, hErr
		}
		shaHex = sHex
		sizeBytes = sz
	}

	res := map[string]any{
		"artifact_id":        artifactID,
		"output_artifact_id": artifactID,
		"filename":           filename,
		"media_type":         "image/png",
		"size_bytes":         int(sizeBytes),
		"sha256":             shaHex,
		"output_sha256":      shaHex,
		"width":              w,
		"height":             h,
	}
	if localContentPath != "" {
		res["local_output_path"] = localContentPath
	}

	uploadPath := localContentPath
	if uploadPath == "" {
		uploadPath = srcPNGPath
	}
	if c != nil && c.ArtifactURL != "" && c.ArtifactToken != "" && userID != "" && orgID != "" {
		if v2Ref, revID, err := c.uploadAndCommitV2FromFile(ctx, userID, orgID, projectID, expectedRevID, taskID, filename, shaHex, sizeBytes, uploadPath); err == nil && v2Ref != nil {
			res["artifact_v2"] = v2Ref
			if revID != "" {
				res["new_revision_id"] = revID
			}
		}
	}
	return res, nil
}

// SaveOutputArtifact persists the generated PNG bytes via a temporary file and delegates to SaveOutputArtifactFromFile.
func (c *AppProjectClient) SaveOutputArtifact(ctx context.Context, userID, orgID, projectID, expectedRevID, taskID string, pngBytes []byte, meta map[string]any) (map[string]any, error) {
	tmpDir := os.TempDir()
	if c != nil && c.ArtifactRoot != "" {
		if st, err := os.Stat(c.ArtifactRoot); err == nil && st.IsDir() {
			tmpDir = c.ArtifactRoot
		}
	}
	tmpFile, err := os.CreateTemp(tmpDir, ".sr-save-*.png")
	if err != nil {
		return nil, err
	}
	tmpPath := tmpFile.Name()
	defer func() { _ = os.Remove(tmpPath) }()
	if _, err := tmpFile.Write(pngBytes); err != nil {
		_ = tmpFile.Close()
		return nil, err
	}
	if err := tmpFile.Close(); err != nil {
		return nil, err
	}
	return c.SaveOutputArtifactFromFile(ctx, userID, orgID, projectID, expectedRevID, taskID, tmpPath, meta)
}

func (c *AppProjectClient) uploadAndCommitV2FromFile(ctx context.Context, userID, orgID, projectID, expectedRevID, taskID, filename, shaHex string, sizeBytes int64, filePath string) (map[string]string, string, error) {
	reqID := newUUIDv7()
	prepBody, _ := json.Marshal(map[string]any{
		"write_id": newUUIDv7(),
		"source":   map[string]any{"kind": "operator_output", "project_id": projectID},
		"sha256":   shaHex,
		"size":     sizeBytes,
		"mime":     "image/png",
	})
	prepReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.ArtifactURL+"/v2/artifacts/uploads", bytes.NewReader(prepBody))
	if err != nil {
		return nil, "", err
	}
	prepReq.Header.Set("Authorization", "Bearer "+c.ArtifactToken)
	prepReq.Header.Set("Content-Type", "application/json")
	prepReq.Header.Set("X-User-Id", userID)
	prepReq.Header.Set("X-Organization-Id", orgID)
	prepReq.Header.Set("X-Request-Id", reqID)
	prepResp, err := c.httpClient().Do(prepReq)
	if err != nil {
		return nil, "", err
	}
	defer prepResp.Body.Close()
	if prepResp.StatusCode < 200 || prepResp.StatusCode >= 300 {
		return nil, "", fmt.Errorf("artifact v2 prepare %d", prepResp.StatusCode)
	}
	var prepDoc struct {
		UploadID string `json:"upload_id"`
	}
	if err := json.NewDecoder(io.LimitReader(prepResp.Body, 64<<10)).Decode(&prepDoc); err != nil || prepDoc.UploadID == "" {
		return nil, "", errors.New("missing upload_id")
	}

	bodyFile, err := os.Open(filePath)
	if err != nil {
		return nil, "", err
	}
	defer bodyFile.Close()
	putReq, err := http.NewRequestWithContext(ctx, http.MethodPut, c.ArtifactURL+"/v2/artifacts/uploads/"+url.PathEscape(prepDoc.UploadID)+"/content", bodyFile)
	if err != nil {
		return nil, "", err
	}
	putReq.ContentLength = sizeBytes
	putReq.GetBody = func() (io.ReadCloser, error) {
		return os.Open(filePath)
	}
	putReq.Header.Set("Authorization", "Bearer "+c.ArtifactToken)
	putReq.Header.Set("Content-Type", "application/octet-stream")
	putReq.Header.Set("X-User-Id", userID)
	putReq.Header.Set("X-Organization-Id", orgID)
	putReq.Header.Set("X-Request-Id", reqID)
	putResp, err := c.httpClient().Do(putReq)
	if err != nil {
		return nil, "", err
	}
	putResp.Body.Close()
	if putResp.StatusCode < 200 || putResp.StatusCode >= 300 {
		return nil, "", fmt.Errorf("artifact v2 put %d", putResp.StatusCode)
	}

	comReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.ArtifactURL+"/v2/artifacts/uploads/"+url.PathEscape(prepDoc.UploadID)+"/commit", bytes.NewReader([]byte(`{}`)))
	if err != nil {
		return nil, "", err
	}
	comReq.Header.Set("Authorization", "Bearer "+c.ArtifactToken)
	comReq.Header.Set("Content-Type", "application/json")
	comReq.Header.Set("X-User-Id", userID)
	comReq.Header.Set("X-Organization-Id", orgID)
	comReq.Header.Set("X-Request-Id", reqID)
	comResp, err := c.httpClient().Do(comReq)
	if err != nil {
		return nil, "", err
	}
	defer comResp.Body.Close()
	if comResp.StatusCode < 200 || comResp.StatusCode >= 300 {
		return nil, "", fmt.Errorf("artifact v2 commit %d", comResp.StatusCode)
	}
	var verDoc struct {
		StoreID    string `json:"store_id"`
		ArtifactID string `json:"artifact_id"`
		VersionID  string `json:"version_id"`
	}
	if err := json.NewDecoder(io.LimitReader(comResp.Body, 64<<10)).Decode(&verDoc); err != nil {
		return nil, "", err
	}
	cref := map[string]string{
		"store_id":    verDoc.StoreID,
		"artifact_id": verDoc.ArtifactID,
		"version_id":  verDoc.VersionID,
	}
	var newRevID string
	if c.ProjectURL != "" && c.ProjectToken != "" && expectedRevID != "" {
		pBody, _ := json.Marshal(map[string]any{
			"project_id":           projectID,
			"expected_revision_id": expectedRevID,
			"commit_id":            newUUIDv7(),
			"changes": map[string]any{
				"upsert_files": []map[string]any{{
					"path":        "image-sr/" + taskID + "/" + filename,
					"role":        "asset",
					"content_ref": cref,
				}},
			},
		})
		pReq, pErr := http.NewRequestWithContext(ctx, http.MethodPost, c.ProjectURL+"/internal/v1/project/commit", bytes.NewReader(pBody))
		if pErr == nil {
			pReq.Header.Set("Authorization", "Bearer "+c.ProjectToken)
			pReq.Header.Set("Content-Type", "application/json")
			pReq.Header.Set("X-User-Id", userID)
			pReq.Header.Set("X-Organization-Id", orgID)
			pReq.Header.Set("X-Request-Id", reqID)
			if pResp, dErr := c.httpClient().Do(pReq); dErr == nil {
				var cDoc struct {
					RevisionID string `json:"revision_id"`
				}
				_ = json.NewDecoder(io.LimitReader(pResp.Body, 64<<10)).Decode(&cDoc)
				pResp.Body.Close()
				newRevID = cDoc.RevisionID
			}
		}
	}
	return cref, newRevID, nil
}

func (c *AppProjectClient) LoadArtifactRawBytes(projectID, artifactID string) []byte {
	if c == nil || c.ArtifactRoot == "" || projectID == "" || artifactID == "" {
		return nil
	}
	projectID = strings.TrimSpace(projectID)
	artifactID = strings.TrimSpace(artifactID)
	if !safeSegmentRe.MatchString(projectID) || strings.Contains(projectID, "..") ||
		!safeSegmentRe.MatchString(artifactID) || strings.Contains(artifactID, "..") {
		return nil
	}

	candidateDirs := []string{
		filepath.Join(c.ArtifactRoot, ".moss-output", projectID),
		filepath.Join(c.ArtifactRoot, projectID),
	}
	if sub := strings.TrimSpace(c.ArtifactSubdir); sub != "" && !strings.Contains(sub, "..") {
		candidateDirs = append(candidateDirs,
			filepath.Join(c.ArtifactRoot, projectID, sub),
			filepath.Join(c.ArtifactRoot, ".moss-output", projectID, sub),
		)
	}

	for _, dir := range candidateDirs {
		metaPath := filepath.Join(dir, artifactID+".json")
		if metaBytes, err := os.ReadFile(metaPath); err == nil {
			var meta struct {
				Filename string `json:"filename"`
			}
			if json.Unmarshal(metaBytes, &meta) == nil && meta.Filename != "" {
				if raw, rErr := os.ReadFile(filepath.Join(dir, artifactID+"-"+filepath.Base(meta.Filename))); rErr == nil && len(raw) > 0 {
					return raw
				}
			}
		}
	}

	stagePath := filepath.Join(c.ArtifactRoot, projectID, "sr_inputs", artifactID+".png")
	if raw, rErr := os.ReadFile(stagePath); rErr == nil && len(raw) > 0 {
		return raw
	}

	prefix := artifactID + "-"
	for _, dir := range candidateDirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, ent := range entries {
			if ent.IsDir() || !strings.HasPrefix(ent.Name(), prefix) {
				continue
			}
			low := strings.ToLower(ent.Name())
			if strings.HasSuffix(low, ".png") || strings.HasSuffix(low, ".jpg") || strings.HasSuffix(low, ".jpeg") || strings.HasSuffix(low, ".webp") {
				if raw, rErr := os.ReadFile(filepath.Join(dir, ent.Name())); rErr == nil && len(raw) > 0 {
					return raw
				}
			}
		}
	}
	return nil
}

func (c *AppProjectClient) LoadArtifactPreviewDataURL(projectID, artifactID string, maxEdge int) string {
	raw := c.LoadArtifactRawBytes(projectID, artifactID)
	if len(raw) == 0 {
		return ""
	}
	return BuildPreviewDataURL(raw, maxEdge)
}

func (c *AppProjectClient) LoadArtifactThumbnailDataURL(projectID, artifactID string, maxEdge int) string {
	raw := c.LoadArtifactRawBytes(projectID, artifactID)
	if len(raw) == 0 {
		return ""
	}
	return BuildThumbnailDataURL(raw, maxEdge)
}

func (c *AppProjectClient) httpClient() *http.Client {
	if c != nil && c.HTTPClient != nil {
		return c.HTTPClient
	}
	return &http.Client{Timeout: 30 * time.Second}
}

func writeFileAtomic(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.%d.tmp", path, time.Now().UnixNano())
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func streamReaderToFileAtomic(r io.Reader, maxBytes int64, dstPath string) (string, int64, error) {
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
		return "", 0, err
	}
	tmp := fmt.Sprintf("%s.%d.tmp", dstPath, time.Now().UnixNano())
	out, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return "", 0, err
	}
	h := sha256.New()
	limited := io.Reader(r)
	if maxBytes > 0 {
		limited = io.LimitReader(r, maxBytes)
	}
	n, copyErr := io.Copy(io.MultiWriter(out, h), limited)
	closeErr := out.Close()
	if copyErr != nil {
		_ = os.Remove(tmp)
		return "", 0, copyErr
	}
	if closeErr != nil {
		_ = os.Remove(tmp)
		return "", 0, closeErr
	}
	if err := os.Rename(tmp, dstPath); err != nil {
		_ = os.Remove(tmp)
		return "", 0, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func copyFileAtomicAndHash(srcPath, dstPath string) (string, int64, error) {
	in, err := os.Open(srcPath)
	if err != nil {
		return "", 0, err
	}
	defer in.Close()
	return streamReaderToFileAtomic(in, 0, dstPath)
}

func inspectImageDimsFile(path string) (int, int) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0
	}
	defer f.Close()
	cfg, _, err := image.DecodeConfig(f)
	if err != nil {
		return 0, 0
	}
	return cfg.Width, cfg.Height
}

func inspectFileSHA256AndDims(path string) (string, int64, int, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, 0, 0, err
	}
	defer f.Close()
	w, h := 0, 0
	if cfg, _, dErr := image.DecodeConfig(f); dErr == nil {
		w, h = cfg.Width, cfg.Height
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return "", 0, 0, 0, err
	}
	hasher := sha256.New()
	n, err := io.Copy(hasher, f)
	if err != nil {
		return "", 0, 0, 0, err
	}
	return hex.EncodeToString(hasher.Sum(nil)), n, w, h, nil
}

func inspectImageDims(raw []byte) (int, int) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(raw))
	if err != nil {
		return 0, 0
	}
	return cfg.Width, cfg.Height
}

func resizeImageBox2x2(src image.Image, dw, dh int) *image.RGBA {
	b := src.Bounds()
	sw, sh := b.Dx(), b.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, dw, dh))
	draw.Draw(dst, dst.Bounds(), &image.Uniform{C: color.RGBA{R: 18, G: 23, B: 20, A: 255}}, image.Point{}, draw.Src)
	for y := 0; y < dh; y++ {
		sy0 := b.Min.Y + (y*2*sh)/(dh*2)
		sy1 := min(b.Max.Y-1, b.Min.Y+((y*2+1)*sh)/(dh*2))
		for x := 0; x < dw; x++ {
			sx0 := b.Min.X + (x*2*sw)/(dw*2)
			sx1 := min(b.Max.X-1, b.Min.X+((x*2+1)*sw)/(dw*2))
			r00, g00, b00, a00 := src.At(sx0, sy0).RGBA()
			r10, g10, b10, a10 := src.At(sx1, sy0).RGBA()
			r01, g01, b01, a01 := src.At(sx0, sy1).RGBA()
			r11, g11, b11, a11 := src.At(sx1, sy1).RGBA()
			rAvg := uint8(((r00 + r10 + r01 + r11) / 4) >> 8)
			gAvg := uint8(((g00 + g10 + g01 + g11) / 4) >> 8)
			bAvg := uint8(((b00 + b10 + b01 + b11) / 4) >> 8)
			aAvg := uint8(((a00 + a10 + a01 + a11) / 4) >> 8)
			if aAvg == 255 {
				dst.SetRGBA(x, y, color.RGBA{R: rAvg, G: gAvg, B: bAvg, A: 255})
			} else if aAvg > 0 {
				inv := 255 - uint16(aAvg)
				dst.SetRGBA(x, y, color.RGBA{
					R: uint8(min(255, uint16(rAvg)+(18*inv)/255)),
					G: uint8(min(255, uint16(gAvg)+(23*inv)/255)),
					B: uint8(min(255, uint16(bAvg)+(20*inv)/255)),
					A: 255,
				})
			}
		}
	}
	return dst
}

// BuildThumbnailDataURL produces a compact JPEG data URL (~12-22 KB at 320px) for gallery task cards.
func BuildThumbnailDataURL(raw []byte, maxEdge int) string {
	if len(raw) == 0 {
		return ""
	}
	if maxEdge <= 0 {
		maxEdge = 320
	}
	src, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return ""
	}
	b := src.Bounds()
	sw, sh := b.Dx(), b.Dy()
	if sw <= 0 || sh <= 0 {
		return ""
	}
	dw, dh := sw, sh
	if sw > maxEdge || sh > maxEdge {
		if sw >= sh {
			dw = maxEdge
			dh = max(1, int(math.Round(float64(sh)*float64(maxEdge)/float64(sw))))
		} else {
			dh = maxEdge
			dw = max(1, int(math.Round(float64(sw)*float64(maxEdge)/float64(sh))))
		}
	}
	dst := resizeImageBox2x2(src, dw, dh)
	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, dst, &jpeg.Options{Quality: 82}); err != nil {
		return ""
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
}

// BuildPreviewDataURL decodes PNG/JPEG/GIF bytes, bounds maxEdge (default 640px) so
// Wujie appSDK JSON payloads stay safely under Studio's 4 MiB strictjson cap,
// returning lossless PNG for compact images and high-quality JPEG for large photos.
func BuildPreviewDataURL(raw []byte, maxEdge int) string {
	if len(raw) == 0 {
		return ""
	}
	if maxEdge <= 0 {
		maxEdge = 640
	}
	src, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return ""
	}
	b := src.Bounds()
	sw, sh := b.Dx(), b.Dy()
	if sw <= 0 || sh <= 0 {
		return ""
	}
	dw, dh := sw, sh
	if sw > maxEdge || sh > maxEdge {
		if sw >= sh {
			dw = maxEdge
			dh = max(1, int(math.Round(float64(sh)*float64(maxEdge)/float64(sw))))
		} else {
			dh = maxEdge
			dw = max(1, int(math.Round(float64(sw)*float64(maxEdge)/float64(sh))))
		}
	}
	var outImg image.Image = src
	if dw != sw || dh != sh {
		outImg = resizeImageBox2x2(src, dw, dh)
	} else if len(raw) <= 640<<10 && bytes.HasPrefix(raw, []byte("\x89PNG")) {
		return "data:image/png;base64," + base64.StdEncoding.EncodeToString(raw)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, outImg); err == nil && buf.Len() <= 640<<10 {
		return "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
	}
	var jpgBuf bytes.Buffer
	rgba, ok := outImg.(*image.RGBA)
	if !ok {
		rgba = resizeImageBox2x2(src, dw, dh)
	}
	if err := jpeg.Encode(&jpgBuf, rgba, &jpeg.Options{Quality: 90}); err != nil {
		return ""
	}
	return "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpgBuf.Bytes())
}

// SchedulerLeaseDetail holds the full :5056 GPU lease state required by image-sr gpu_guard.
type SchedulerLeaseDetail struct {
	LeaseID        string   `json:"lease_id"`
	FencingToken   int64    `json:"fencing_token"`
	Version        int64    `json:"version"`
	State          string   `json:"state"`
	HolderAppID    string   `json:"holder_app_id"`
	HolderTaskID   string   `json:"holder_task_id"`
	AttemptID      string   `json:"attempt_id"`
	StageID        string   `json:"stage_id"`
	ConsumerKind   string   `json:"-"`
	PodUID         string   `json:"pod_uid,omitempty"`
	ContainerID    string   `json:"container_id,omitempty"`
	BootID         string   `json:"boot_id,omitempty"`
	GPUUUID        string   `json:"gpu_uuid,omitempty"`
	GPUUUIDs       []string `json:"gpu_uuids,omitempty"`
	ExpiresAt      string   `json:"expires_at,omitempty"`
	BlockingReason string   `json:"blocking_reason,omitempty"`
}

func (d SchedulerLeaseDetail) Granted() bool {
	switch strings.ToLower(d.State) {
	case "leased", "running", "granted":
		return d.LeaseID != ""
	}
	return false
}

func (d SchedulerLeaseDetail) GrantHeaders() map[string]string {
	if d.LeaseID == "" {
		return nil
	}
	ck := firstNonEmpty(d.ConsumerKind, "image-sr")
	att := firstNonEmpty(d.AttemptID, "att-1")
	stg := firstNonEmpty(d.StageID, "upscale")
	app := firstNonEmpty(d.HolderAppID, "image-sr")
	tokStr := strconv.FormatInt(d.FencingToken, 10)
	h := map[string]string{
		"X-VF-GPU-Lease-ID":      d.LeaseID,
		"X-VF-GPU-Fencing-Token": tokStr,
		"X-VF-GPU-Attempt-ID":    att,
		"X-VF-GPU-Stage-ID":      stg,
		"X-VF-GPU-Consumer-Kind": ck,
		"X-VF-GPU-Holder-App-ID": app,
		"X-VF-Fencing-Token":     tokStr,
		"X-VF-Attempt-ID":        att,
		"X-VF-Stage-ID":          stg,
		"X-VF-Consumer-Kind":     ck,
		"X-VF-Holder-App-ID":     app,
	}
	if d.HolderTaskID != "" {
		h["X-VF-GPU-Parent-Task-ID"] = d.HolderTaskID
	}
	if d.PodUID != "" {
		h["X-VF-GPU-Pod-UID"] = d.PodUID
	}
	if d.ContainerID != "" {
		h["X-VF-GPU-Container-ID"] = d.ContainerID
	}
	if d.BootID != "" {
		h["X-VF-GPU-Boot-ID"] = d.BootID
	}
	gpuCSV := strings.Join(d.GPUUUIDs, ",")
	if gpuCSV == "" {
		gpuCSV = d.GPUUUID
	}
	if gpuCSV != "" {
		h["X-VF-GPU-UUID"] = gpuCSV
	}
	if d.ExpiresAt != "" {
		h["X-VF-GPU-Expires-At"] = d.ExpiresAt
	}
	return h
}

type RuntimeIdentity struct {
	PodUID                   string   `json:"pod_uid"`
	ContainerID              string   `json:"container_id"`
	BootID                   string   `json:"boot_id"`
	SupervisorPID            int      `json:"supervisor_pid"`
	SupervisorStarttimeTicks uint64   `json:"supervisor_starttime_ticks"`
	VisibleGPUUUIDs          []string `json:"visible_gpu_uuids"`
}

// HTTPSchedulerLeaseClient talks to Station Runtime :5056 using the projected SA JWT.
type HTTPSchedulerLeaseClient struct {
	BaseURL      string
	HolderAppID  string
	ConsumerKind string
	TokenPath    string
	TTLSeconds   int
	PollInterval time.Duration
	QueueTimeout time.Duration
	HTTPClient   *http.Client
	IsStopped    func(ctx context.Context) bool
}

func NewDefaultSchedulerLeaseClient(appID string) *HTTPSchedulerLeaseClient {
	tokenPath := strings.TrimSpace(os.Getenv("OPERATOR_ENGINE_TOKEN_PATH"))
	if tokenPath == "" {
		tokenPath = "/var/run/secrets/verdantflare/operator-engine/token"
	}
	baseURL := firstNonEmpty(
		strings.TrimSpace(os.Getenv("STATION_GPU_SCHEDULER_URL")),
		strings.TrimSpace(os.Getenv("STATION_RUNTIME_URL")),
	)
	return &HTTPSchedulerLeaseClient{
		BaseURL:      strings.TrimRight(baseURL, "/"),
		HolderAppID:  appID,
		ConsumerKind: appID,
		TokenPath:    tokenPath,
		TTLSeconds:   240,
		PollInterval: 2 * time.Second,
		QueueTimeout: 15 * time.Minute,
		HTTPClient:   &http.Client{Timeout: 15 * time.Second},
	}
}

func (c *HTTPSchedulerLeaseClient) Configured() bool {
	return c != nil && c.BaseURL != ""
}

func (c *HTTPSchedulerLeaseClient) Acquire(ctx context.Context, appID, taskID string, gpuCount int) (LeaseGrant, error) {
	det, err := c.AcquireDetailed(ctx, taskID, 1, nil)
	if err != nil {
		return LeaseGrant{}, err
	}
	return LeaseGrant{LeaseID: det.LeaseID, GPUCount: max(1, gpuCount), FencingToken: det.FencingToken}, nil
}

func (c *HTTPSchedulerLeaseClient) Release(ctx context.Context, leaseID string) error {
	return c.ReleaseDetailed(ctx, SchedulerLeaseDetail{LeaseID: leaseID, FencingToken: 1}, true, "operator_release", nil)
}

func (c *HTTPSchedulerLeaseClient) do(ctx context.Context, method, subPath string, body any) (SchedulerLeaseDetail, int, error) {
	rawTok, err := os.ReadFile(c.TokenPath)
	if err != nil {
		return SchedulerLeaseDetail{}, http.StatusUnauthorized, &ControlError{Status: http.StatusUnauthorized, Code: "UNAUTHENTICATED", Message: "projected sa token unavailable"}
	}
	var rdr io.Reader
	if body != nil {
		b, mErr := json.Marshal(body)
		if mErr != nil {
			return SchedulerLeaseDetail{}, 0, mErr
		}
		rdr = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, strings.TrimRight(c.BaseURL, "/")+subPath, rdr)
	if err != nil {
		return SchedulerLeaseDetail{}, 0, err
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(rawTok)))
	req.Header.Set("X-GPU-Holder-App-Id", c.HolderAppID)
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	cli := c.HTTPClient
	if cli == nil {
		cli = &http.Client{Timeout: 15 * time.Second}
	}
	resp, err := cli.Do(req)
	if err != nil {
		return SchedulerLeaseDetail{}, 0, err
	}
	defer resp.Body.Close()
	respBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode >= 400 {
		var errDoc struct {
			ErrorCode string `json:"error_code"`
			Code      string `json:"code"`
			Message   string `json:"message"`
		}
		_ = json.Unmarshal(respBytes, &errDoc)
		code := firstNonEmpty(errDoc.ErrorCode, errDoc.Code, fmt.Sprintf("SCHEDULER_HTTP_%d", resp.StatusCode))
		if code == "APP_STOPPED" {
			return SchedulerLeaseDetail{}, resp.StatusCode, ErrAppStopped
		}
		return SchedulerLeaseDetail{}, resp.StatusCode, &ControlError{Status: resp.StatusCode, Code: code, Message: errDoc.Message}
	}
	var det SchedulerLeaseDetail
	if err := json.Unmarshal(respBytes, &det); err != nil {
		return SchedulerLeaseDetail{}, resp.StatusCode, err
	}
	det.ConsumerKind = firstNonEmpty(c.ConsumerKind, c.HolderAppID)
	if det.HolderAppID == "" {
		det.HolderAppID = c.HolderAppID
	}
	return det, resp.StatusCode, nil
}

func (c *HTTPSchedulerLeaseClient) AcquireDetailed(ctx context.Context, taskID string, k8sSlots int, preIdent *RuntimeIdentity) (SchedulerLeaseDetail, error) {
	ttl := c.TTLSeconds
	if ttl <= 0 {
		ttl = 240
	}
	att := "att-" + taskID
	if len(att) > 32 {
		att = att[:32]
	}
	ck := firstNonEmpty(c.ConsumerKind, "image-sr")
	stage, priority := "upscale", "shared_slice"
	if ck == "moss-image" {
		stage, priority = "generate", "exclusive_batch"
	}
	body := map[string]any{
		"idempotency_key":      fmt.Sprintf("%s:%s:%s:%s:%s:acquire", c.HolderAppID, ck, taskID, att, stage),
		"holder_app_id":        c.HolderAppID,
		"consumer_kind":        ck,
		"task_id":              taskID,
		"attempt_id":           att,
		"stage_id":             stage,
		"card_count":           1,
		"k8s_slots_required":   k8sSlots,
		"peak_budget_mib":      18432,
		"startup_free_min_mib": 19456,
		"priority_class":       priority,
		"ttl_seconds":          ttl,
	}
	if preIdent != nil {
		if preIdent.PodUID != "" {
			body["pod_uid"] = preIdent.PodUID
		}
		if preIdent.ContainerID != "" {
			body["container_id"] = preIdent.ContainerID
		}
		if preIdent.BootID != "" {
			body["boot_id"] = preIdent.BootID
		}
		if len(preIdent.VisibleGPUUUIDs) > 0 {
			body["candidate_gpu_uuids"] = preIdent.VisibleGPUUUIDs
		}
	}
	det, _, err := c.do(ctx, http.MethodPost, "/internal/v1/gpu-scheduler/leases/acquire", body)
	if err != nil {
		return SchedulerLeaseDetail{}, err
	}
	poll := c.PollInterval
	if poll <= 0 {
		poll = 2 * time.Second
	}
	qTimeout := c.QueueTimeout
	if qTimeout <= 0 {
		qTimeout = 15 * time.Minute
	}
	deadline := time.Now().Add(qTimeout)
	for !det.Granted() {
		st := strings.ToLower(det.State)
		if st != "queued" && st != "draining" {
			return SchedulerLeaseDetail{}, &ControlError{Status: http.StatusConflict, Code: "GPU_LEASE_REJECTED", Message: "lease ended in state " + det.State}
		}
		if c.IsStopped != nil && c.IsStopped(ctx) {
			_ = c.ReleaseDetailed(ctx, det, false, "abort_unstarted", nil)
			return SchedulerLeaseDetail{}, ErrAppStopped
		}
		if time.Now().After(deadline) {
			_ = c.ReleaseDetailed(ctx, det, false, "abort_unstarted", nil)
			return SchedulerLeaseDetail{}, &ControlError{Status: http.StatusGatewayTimeout, Code: "GPU_QUEUE_TIMEOUT", Message: "timed out waiting for GPU lease"}
		}
		select {
		case <-ctx.Done():
			_ = c.ReleaseDetailed(ctx, det, false, "abort_unstarted", nil)
			return SchedulerLeaseDetail{}, ctx.Err()
		case <-time.After(poll):
		}
		det, _, err = c.do(ctx, http.MethodGet, "/internal/v1/gpu-scheduler/leases/"+url.PathEscape(det.LeaseID), nil)
		if err != nil {
			return SchedulerLeaseDetail{}, err
		}
	}
	if det.AttemptID == "" {
		det.AttemptID = att
	}
	if det.StageID == "" {
		det.StageID = stage
	}
	if det.HolderTaskID == "" {
		det.HolderTaskID = taskID
	}
	return det, nil
}

func (c *HTTPSchedulerLeaseClient) BindTarget(ctx context.Context, cur SchedulerLeaseDetail, ident RuntimeIdentity) (SchedulerLeaseDetail, error) {
	if ident.PodUID == "" || ident.ContainerID == "" || ident.BootID == "" {
		return cur, nil
	}
	ttl := c.TTLSeconds
	if ttl <= 0 {
		ttl = 240
	}
	body := map[string]any{
		"idempotency_key":  fmt.Sprintf("bind:%s:%d:%s", cur.LeaseID, cur.FencingToken, ident.PodUID),
		"fencing_token":    cur.FencingToken,
		"expected_version": cur.Version,
		"ttl_seconds":      ttl,
		"pod_uid":          ident.PodUID,
		"container_id":     ident.ContainerID,
		"boot_id":          ident.BootID,
	}
	if len(ident.VisibleGPUUUIDs) > 0 {
		body["actual_gpu_uuids"] = ident.VisibleGPUUUIDs
	} else if len(cur.GPUUUIDs) > 0 {
		body["actual_gpu_uuids"] = cur.GPUUUIDs
	} else if cur.GPUUUID != "" {
		body["actual_gpu_uuids"] = []string{cur.GPUUUID}
	}
	updated, _, err := c.do(ctx, http.MethodPost, "/internal/v1/gpu-scheduler/leases/"+url.PathEscape(cur.LeaseID)+"/bind-target", body)
	if err != nil {
		return cur, err
	}
	updated.AttemptID = firstNonEmpty(updated.AttemptID, cur.AttemptID)
	updated.StageID = firstNonEmpty(updated.StageID, cur.StageID)
	updated.HolderTaskID = firstNonEmpty(updated.HolderTaskID, cur.HolderTaskID)
	updated.PodUID = firstNonEmpty(updated.PodUID, ident.PodUID, cur.PodUID)
	updated.ContainerID = firstNonEmpty(updated.ContainerID, ident.ContainerID, cur.ContainerID)
	updated.BootID = firstNonEmpty(updated.BootID, ident.BootID, cur.BootID)
	updated.GPUUUID = firstNonEmpty(updated.GPUUUID, cur.GPUUUID)
	if len(updated.GPUUUIDs) == 0 {
		if len(cur.GPUUUIDs) > 0 {
			updated.GPUUUIDs = cur.GPUUUIDs
		} else if cur.GPUUUID != "" {
			updated.GPUUUIDs = []string{cur.GPUUUID}
		} else if len(ident.VisibleGPUUUIDs) > 0 {
			updated.GPUUUIDs = ident.VisibleGPUUUIDs
		}
	}
	return updated, nil
}

func (c *HTTPSchedulerLeaseClient) Heartbeat(ctx context.Context, cur SchedulerLeaseDetail) (SchedulerLeaseDetail, error) {
	ttl := c.TTLSeconds
	if ttl <= 0 {
		ttl = 240
	}
	body := map[string]any{
		"idempotency_key": fmt.Sprintf("hb:%s:%d:%d", cur.LeaseID, cur.FencingToken, time.Now().UnixNano()),
		"fencing_token":   cur.FencingToken,
		"ttl_seconds":     ttl,
	}
	updated, _, err := c.do(ctx, http.MethodPost, "/internal/v1/gpu-scheduler/leases/"+url.PathEscape(cur.LeaseID)+"/heartbeat", body)
	if err != nil {
		return cur, err
	}
	updated.AttemptID = firstNonEmpty(updated.AttemptID, cur.AttemptID)
	updated.StageID = firstNonEmpty(updated.StageID, cur.StageID)
	updated.HolderTaskID = firstNonEmpty(updated.HolderTaskID, cur.HolderTaskID)
	updated.PodUID = firstNonEmpty(updated.PodUID, cur.PodUID)
	updated.ContainerID = firstNonEmpty(updated.ContainerID, cur.ContainerID)
	updated.BootID = firstNonEmpty(updated.BootID, cur.BootID)
	updated.GPUUUID = firstNonEmpty(updated.GPUUUID, cur.GPUUUID)
	if len(updated.GPUUUIDs) == 0 {
		updated.GPUUUIDs = cur.GPUUUIDs
	}
	return updated, nil
}

func (c *HTTPSchedulerLeaseClient) GetDetailed(ctx context.Context, leaseID string) (SchedulerLeaseDetail, error) {
	if strings.TrimSpace(leaseID) == "" {
		return SchedulerLeaseDetail{}, nil
	}
	det, _, err := c.do(ctx, http.MethodGet, "/internal/v1/gpu-scheduler/leases/"+url.PathEscape(leaseID), nil)
	return det, err
}

func (c *HTTPSchedulerLeaseClient) ReleaseDetailed(ctx context.Context, cur SchedulerLeaseDetail, settled bool, mode string, proof map[string]any) error {
	_, err := c.ReleaseDetailedWithResult(ctx, cur, settled, mode, proof, "")
	return err
}

func (c *HTTPSchedulerLeaseClient) ReleaseDetailedWithResult(ctx context.Context, cur SchedulerLeaseDetail, settled bool, mode string, proof map[string]any, idemSuffix string) (SchedulerLeaseDetail, error) {
	if cur.LeaseID == "" {
		return SchedulerLeaseDetail{}, nil
	}
	idem := fmt.Sprintf("rel:%s:%d", cur.LeaseID, cur.FencingToken)
	if idemSuffix != "" {
		idem += ":" + idemSuffix
	}
	body := map[string]any{
		"idempotency_key": idem,
		"fencing_token":   max(int64(1), cur.FencingToken),
		"worker_settled":  settled,
	}
	if cur.PodUID != "" {
		body["pod_uid"] = cur.PodUID
	}
	if cur.ContainerID != "" {
		body["container_id"] = cur.ContainerID
	}
	if cur.BootID != "" {
		body["boot_id"] = cur.BootID
	}
	if mode != "" {
		body["reclaim_mode"] = mode
	}
	if proof != nil {
		body["reclaim_proof"] = proof
		if pid, ok := proof["supervisor_pid"].(float64); ok && pid > 0 {
			body["supervisor_pid"] = int(pid)
		}
		if ticks, ok := proof["supervisor_starttime_ticks"].(float64); ok && ticks > 0 {
			body["supervisor_starttime_ticks"] = uint64(ticks)
		}
	}
	det, _, err := c.do(ctx, http.MethodPost, "/internal/v1/gpu-scheduler/leases/"+url.PathEscape(cur.LeaseID)+"/release", body)
	return det, err
}

func isLeaseTerminalReleased(det SchedulerLeaseDetail, err error) bool {
	if err != nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(det.State)) {
	case "released", "expired":
		return true
	}
	return false
}

func isLeaseReclaimingOrHoldingVRAM(det SchedulerLeaseDetail, err error) bool {
	if strings.EqualFold(strings.TrimSpace(det.State), "reclaiming") ||
		strings.EqualFold(strings.TrimSpace(det.BlockingReason), "WORKER_STILL_HOLDING_VRAM") {
		return true
	}
	if err != nil {
		_, code := ErrorCodeOf(err)
		if code == "WORKER_STILL_HOLDING_VRAM" || strings.Contains(err.Error(), "WORKER_STILL_HOLDING_VRAM") {
			return true
		}
	}
	return false
}

type srHealthResponse struct {
	Status          string          `json:"status"`
	ModelsLoaded    bool            `json:"models_loaded"`
	Device          string          `json:"device"`
	ReceiptStoreID  string          `json:"receipt_store_id"`
	RuntimeIdentity RuntimeIdentity `json:"runtime_identity"`
}

// ImageSRExecutor orchestrates single-slot :5056 leasing, Runtime warm/reclaim,
// Kandinsky ImageSR 2.0 inference on image-sr:8080, and app-project output writeback.
type ImageSRExecutor struct {
	EngineBaseURL string
	RequestToken  string
	RuntimeToken  string
	StartupWait   time.Duration
	HeartbeatTick time.Duration
	PollTick      time.Duration
	Runtime       RuntimeForwarder
	Leases        *HTTPSchedulerLeaseClient
	Projects      *AppProjectClient
	StopGate      *RuntimeStopGate
	HTTPClient    *http.Client

	slotMu      sync.Mutex
	manualMu    sync.Mutex
	manualLease *SchedulerLeaseDetail
}

func NewImageSRExecutorFromEnv(rt RuntimeForwarder, leases *HTTPSchedulerLeaseClient, projects *AppProjectClient, gate *RuntimeStopGate) *ImageSRExecutor {
	baseURL := strings.TrimRight(strings.TrimSpace(os.Getenv("IMAGE_SR_BASE_URL")), "/")
	return &ImageSRExecutor{
		EngineBaseURL: baseURL,
		RequestToken:  strings.TrimSpace(os.Getenv("IMAGE_SR_REQUEST_TOKEN")),
		RuntimeToken:  firstNonEmpty(strings.TrimSpace(os.Getenv("IMAGE_RUNTIME_TOKEN")), strings.TrimSpace(os.Getenv("STATION_GPU_SCHEDULER_TOKEN"))),
		StartupWait:   210 * time.Second,
		HeartbeatTick: 20 * time.Second,
		PollTick:      2 * time.Second,
		Runtime:       rt,
		Leases:        leases,
		Projects:      projects,
		StopGate:      gate,
		HTTPClient:    &http.Client{Timeout: 360 * time.Second},
	}
}

func (e *ImageSRExecutor) Configured() bool {
	return e != nil && e.EngineBaseURL != ""
}

func (e *ImageSRExecutor) probeHealth(ctx context.Context) (*srHealthResponse, bool) {
	if e == nil || e.EngineBaseURL == "" {
		return nil, false
	}
	pCtx, cancel := context.WithTimeout(ctx, 4*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(pCtx, http.MethodGet, e.EngineBaseURL+"/health", nil)
	if err != nil {
		return nil, false
	}
	resp, err := e.httpClient().Do(req)
	if err != nil {
		return nil, false
	}
	defer resp.Body.Close()
	var hd srHealthResponse
	if json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&hd) != nil {
		return nil, false
	}
	ok := resp.StatusCode == http.StatusOK && (hd.ModelsLoaded || hd.Status == "healthy")
	return &hd, ok
}

func (e *ImageSRExecutor) reclaimWorkerGuard(ctx context.Context, lease SchedulerLeaseDetail) map[string]any {
	if e == nil || e.EngineBaseURL == "" || lease.LeaseID == "" {
		return nil
	}
	rCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	raw, _ := json.Marshal(map[string]any{"lease_id": lease.LeaseID, "fencing_token": lease.FencingToken})
	req, err := http.NewRequestWithContext(rCtx, http.MethodPost, e.EngineBaseURL+"/internal/v1/gpu-guard/reclaim", bytes.NewReader(raw))
	if err != nil {
		return nil
	}
	req.Header.Set("Content-Type", "application/json")
	if tok := firstNonEmpty(e.RuntimeToken, e.RequestToken); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := e.httpClient().Do(req)
	if err != nil {
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	var proof map[string]any
	_ = json.NewDecoder(io.LimitReader(resp.Body, 64<<10)).Decode(&proof)
	return proof
}

// WarmManual acquires a :5056 lease (if not already held) and scales deploy/image-sr to 1 via Runtime.
func (e *ImageSRExecutor) WarmManual(ctx context.Context) (int, []byte, error) {
	if e.StopGate != nil && e.StopGate.IsStoppedFresh(ctx) {
		b, _ := json.Marshal(map[string]any{"code": "APP_STOPPED", "error_code": "APP_STOPPED", "message": "application is stopped"})
		return http.StatusConflict, b, nil
	}
	e.manualMu.Lock()
	cur := e.manualLease
	e.manualMu.Unlock()

	var lease SchedulerLeaseDetail
	if cur != nil && cur.LeaseID != "" {
		lease = *cur
	} else if e.Leases != nil && e.Leases.Configured() {
		hd, ok := e.probeHealth(ctx)
		slots := 1
		var preIdent *RuntimeIdentity
		if ok && hd != nil {
			slots = 0
			preIdent = &hd.RuntimeIdentity
		}
		acq, err := e.Leases.AcquireDetailed(ctx, "manual-warm-image-sr", slots, preIdent)
		if err != nil {
			st, code := ErrorCodeOf(err)
			if code == "APP_STOPPED" && e.StopGate != nil {
				e.StopGate.MarkStopped()
			}
			b, _ := json.Marshal(map[string]any{"code": code, "error_code": code, "message": err.Error()})
			return st, b, nil
		}
		lease = acq
	}
	if e.Runtime == nil {
		return 0, nil, errors.New("runtime forwarder not configured")
	}
	warmBody, _ := json.Marshal(map[string]any{"leaseId": lease.LeaseID})
	status, resp, err := e.Runtime.Forward(ctx, http.MethodPost, "warm", warmBody)
	if err != nil || status >= 400 {
		if lease.LeaseID != "" && cur == nil && e.Leases != nil {
			_ = e.Leases.ReleaseDetailed(ctx, lease, true, "abort_unstarted", nil)
		}
		if status == http.StatusConflict && strings.Contains(string(resp), "APP_STOPPED") && e.StopGate != nil {
			e.StopGate.MarkStopped()
		}
		return status, resp, err
	}
	e.manualMu.Lock()
	e.manualLease = &lease
	e.manualMu.Unlock()
	return status, resp, nil
}

func (e *ImageSRExecutor) reclaimRuntimeToZero(ctx context.Context) bool {
	if e == nil || e.Runtime == nil {
		return false
	}
	poll := e.PollTick
	if poll <= 0 {
		poll = 500 * time.Millisecond
	}
	wait := 45 * time.Second
	if e.StartupWait > 0 && e.StartupWait < wait {
		wait = e.StartupWait
	}
	deadline := time.Now().Add(wait)
	for {
		st, resp, err := e.Runtime.Forward(ctx, http.MethodPost, "reclaim", []byte(`{}`))
		if err == nil && st >= 200 && st < 300 {
			var doc struct {
				WorkerSettled      bool `json:"workerSettled"`
				WorkerSettledSnake bool `json:"worker_settled"`
				ScaledToZero       bool `json:"scaledToZero"`
				ScaledToZeroSnake  bool `json:"scaled_to_zero"`
			}
			if json.Unmarshal(resp, &doc) != nil ||
				doc.WorkerSettled || doc.WorkerSettledSnake || doc.ScaledToZero || doc.ScaledToZeroSnake ||
				len(bytes.TrimSpace(resp)) <= 2 {
				return true
			}
		}
		if time.Now().After(deadline) {
			return false
		}
		select {
		case <-ctx.Done():
			return false
		case <-time.After(min(poll, time.Second)):
		}
	}
}

func (e *ImageSRExecutor) settleLeaseAfterRuntimeReclaim(ctx context.Context, cur SchedulerLeaseDetail, runtimeSettled bool, proof map[string]any) {
	if e == nil || e.Leases == nil || cur.LeaseID == "" {
		return
	}
	if fresh, gErr := e.Leases.GetDetailed(ctx, cur.LeaseID); gErr == nil && fresh.LeaseID == cur.LeaseID {
		if isLeaseTerminalReleased(fresh, nil) {
			return
		}
		if fresh.FencingToken == cur.FencingToken {
			cur.Version = fresh.Version
		}
	}
	det, relErr := e.Leases.ReleaseDetailedWithResult(ctx, cur, runtimeSettled || proof != nil, "container_exited", nil, "container-exited")
	if !isLeaseTerminalReleased(det, relErr) {
		_, _ = e.Leases.ReleaseDetailedWithResult(ctx, cur, true, "warm_idle_settled", proof, "reclaim-settled")
	}
}

// ReclaimManual evicts worker VRAM, releases any manual :5056 lease, and scales deploy/image-sr to 0 via Runtime.
func (e *ImageSRExecutor) ReclaimManual(ctx context.Context) (int, []byte, error) {
	e.manualMu.Lock()
	cur := e.manualLease
	e.manualLease = nil
	e.manualMu.Unlock()

	var proof map[string]any
	if cur != nil && cur.LeaseID != "" {
		proof = e.reclaimWorkerGuard(ctx, *cur)
	}
	released := true
	if cur != nil && cur.LeaseID != "" && e.Leases != nil {
		det, relErr := e.Leases.ReleaseDetailedWithResult(ctx, *cur, true, "warm_idle_settled", proof, "")
		released = isLeaseTerminalReleased(det, relErr)
	}
	status, resp, err := e.Runtime.Forward(ctx, http.MethodPost, "reclaim", []byte(`{}`))
	if !released && cur != nil && cur.LeaseID != "" && e.Leases != nil {
		runtimeSettled := err == nil && status >= 200 && status < 300
		if !runtimeSettled {
			runtimeSettled = e.reclaimRuntimeToZero(ctx)
		}
		e.settleLeaseAfterRuntimeReclaim(ctx, *cur, runtimeSettled, proof)
	}
	return status, resp, err
}

// RunTask executes a single queued SR task: waits for slot (aborting immediately on stop),
// acquires :5056 lease, marks task running, warms & waits for image-sr:8080, binds target,
// runs Kandinsky ImageSR 2.0 with background heartbeats, commits output, and releases lease.
func (e *ImageSRExecutor) RunTask(ctx context.Context, srv *Server, task TaskRecord, resolved *ResolvedInput) (TaskRecord, error) {
	poll := e.PollTick
	if poll <= 0 {
		poll = 500 * time.Millisecond
	}
	// Wait for single engine slot while immediately aborting unleased queued tasks if app stops (D2 / S7).
	for !e.slotMu.TryLock() {
		if srv.isStoppedNow(ctx) {
			return srv.markTaskFailed(ctx, task, "APP_STOPPED", "application is stopped"), ErrAppStopped
		}
		select {
		case <-ctx.Done():
			if srv.Spec.AppID == "image-moss" {
				saveCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
				defer cancel()
				return srv.markTaskFailed(saveCtx, task, "QUEUE_CANCELED", "request ended before GPU acquisition"), ctx.Err()
			}
			return task, ctx.Err()
		case <-time.After(min(poll, 500*time.Millisecond)):
		}
	}
	defer e.slotMu.Unlock()

	// Re-check ledger status and stop gate before acquiring :5056 lease.
	if latest, ok, _ := srv.getTask(ctx, task.OrganizationID, task.TaskID); ok {
		if latest.Status != "queued" {
			return latest, nil
		}
		task = latest
	}
	if srv.isStoppedFresh(ctx) {
		srv.FailQueuedTasks(ctx, "APP_STOPPED", "application is stopped")
		return srv.markTaskFailed(ctx, task, "APP_STOPPED", "application is stopped"), ErrAppStopped
	}

	// Detach from caller HTTP cancellation once we acquire the GPU lease so in-flight GPU work
	// always drains cleanly and settles its :5056 lease.
	execCtx := context.WithoutCancel(ctx)

	var lease SchedulerLeaseDetail
	hasLease := false
	hd, workerReady := e.probeHealth(execCtx)
	if e.Leases != nil && e.Leases.Configured() {
		// Consume manual warm lease if one was held so we don't double-reserve VRAM.
		e.manualMu.Lock()
		if e.manualLease != nil && e.manualLease.LeaseID != "" {
			prev := *e.manualLease
			e.manualLease = nil
			e.manualMu.Unlock()
			p := e.reclaimWorkerGuard(execCtx, prev)
			_ = e.Leases.ReleaseDetailed(execCtx, prev, true, "warm_idle_settled", p)
		} else {
			e.manualMu.Unlock()
		}

		slots := 1
		var preIdent *RuntimeIdentity
		if workerReady && hd != nil {
			slots = 0
			preIdent = &hd.RuntimeIdentity
		}
		acq, err := e.Leases.AcquireDetailed(execCtx, task.TaskID, slots, preIdent)
		if err != nil {
			_, code := ErrorCodeOf(err)
			if code == "APP_STOPPED" {
				if e.StopGate != nil {
					e.StopGate.MarkStopped()
				}
				srv.FailQueuedTasks(execCtx, "APP_STOPPED", "application is stopped")
				return srv.markTaskFailed(execCtx, task, "APP_STOPPED", "application is stopped"), ErrAppStopped
			}
			return srv.markTaskFailed(execCtx, task, firstNonEmpty(code, "LEASE_FAILED"), err.Error()), err
		}
		lease = acq
		hasLease = true
	}

	// Lease is now granted -> mark task "running" in PG ledger! From here on D2 stop MUST NOT abort this task.
	task.Status = "running"
	if task.Result == nil {
		task.Result = map[string]any{}
	}
	if lease.LeaseID != "" {
		task.Result["lease_id"] = lease.LeaseID
		task.Result["fencing_token"] = lease.FencingToken
	}
	task.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	srv.saveTask(execCtx, task)

	// Start periodic :5056 heartbeat goroutine until release.
	var leaseMu sync.Mutex
	hbCtx, stopHB := context.WithCancel(execCtx)
	hbDone := make(chan struct{})
	if hasLease && e.Leases != nil {
		hbTick := e.HeartbeatTick
		if hbTick <= 0 {
			hbTick = 20 * time.Second
		}
		go func() {
			defer close(hbDone)
			t := time.NewTicker(hbTick)
			defer t.Stop()
			for {
				select {
				case <-hbCtx.Done():
					return
				case <-t.C:
					leaseMu.Lock()
					if upd, hErr := e.Leases.Heartbeat(execCtx, lease); hErr == nil && upd.LeaseID != "" {
						lease = upd
					}
					leaseMu.Unlock()
				}
			}
		}()
	} else {
		close(hbDone)
	}

	var reclaimProof map[string]any
	settled := false
	defer func() {
		stopHB()
		<-hbDone
		if hasLease && e.Leases != nil {
			leaseMu.Lock()
			cur := lease
			leaseMu.Unlock()

			stoppedNow := srv.isStoppedFresh(execCtx)
			if stoppedNow {
				srv.FailQueuedTasks(execCtx, "APP_STOPPED", "application is stopped")
			}
			// D-S7-9 / D-S7-6: Regardless of stoppedNow, /v1/upscale's X-VF-Reclaim-Proof does not
			// unload the resident CUDA child process. Always evict worker VRAM via /internal/v1/gpu-guard/reclaim
			// before releasing the :5056 lease, retire the idle worker via Runtime reclaim, and if
			// the first release entered reclaiming (or returned an error), settle to "released".
			if p := e.reclaimWorkerGuard(execCtx, cur); p != nil {
				reclaimProof = p
				if ws, ok := p["worker_settled"].(bool); ok && ws {
					settled = true
				}
			}
			relMode := "warm_idle_settled"
			if cur.PodUID == "" && !settled {
				relMode = "abort_unstarted"
			}
			relDet, relErr := e.Leases.ReleaseDetailedWithResult(execCtx, cur, settled, relMode, reclaimProof, "")
			released := isLeaseTerminalReleased(relDet, relErr)
			runtimeSettled := false
			if cur.PodUID != "" || stoppedNow || !released || reclaimProof != nil || srv.Spec.Tool.Name == "imagemoss.generate" {
				runtimeSettled = e.reclaimRuntimeToZero(execCtx)
			}
			if !released {
				e.settleLeaseAfterRuntimeReclaim(execCtx, cur, runtimeSettled, reclaimProof)
			}
		}
	}()

	// Warm inference deployment if not already healthy.
	if !workerReady {
		if srv.Spec.Tool.Name == "imagemoss.generate" && srv.isStoppedFresh(execCtx) {
			return srv.markTaskFailed(execCtx, task, "APP_STOPPED", "application stopped"), ErrAppStopped
		}
		if e.Runtime != nil && lease.LeaseID != "" {
			warmBody, _ := json.Marshal(map[string]any{"leaseId": lease.LeaseID})
			st, resp, wErr := e.Runtime.Forward(execCtx, http.MethodPost, "warm", warmBody)
			if wErr != nil || st >= 400 {
				msg := string(resp)
				if wErr != nil {
					msg = wErr.Error()
				}
				settled = true
				return srv.markTaskFailed(execCtx, task, "RUNTIME_WARM_FAILED", msg), fmt.Errorf("warm failed: %s", msg)
			}
		}
		waitDur := e.StartupWait
		if waitDur <= 0 {
			waitDur = 210 * time.Second
		}
		deadline := time.Now().Add(waitDur)
		for !workerReady {
			if time.Now().After(deadline) {
				return srv.markTaskFailed(execCtx, task, "RUNTIME_NOT_READY", "image-sr worker startup timed out"), errors.New("image-sr startup timeout")
			}
			select {
			case <-time.After(poll):
			case <-execCtx.Done():
				return task, execCtx.Err()
			}
			hd, workerReady = e.probeHealth(execCtx)
		}
	}

	// Bind :5056 lease to concrete PodUID / ContainerID / BootID / VisibleGPUUUIDs for 6-tuple guard enforcement.
	if hasLease && e.Leases != nil && hd != nil && hd.RuntimeIdentity.PodUID != "" {
		bindIdent := hd.RuntimeIdentity
		if srv.Spec.Tool.Name == "imagemoss.generate" {
			var assigned []string
			for _, u := range lease.GPUUUIDs {
				if u = strings.TrimSpace(u); u != "" {
					assigned = append(assigned, u)
				}
			}
			if len(assigned) == 0 && strings.TrimSpace(lease.GPUUUID) != "" {
				assigned = []string{strings.TrimSpace(lease.GPUUUID)}
			}
			if len(assigned) > 0 {
				visOK := len(assigned) == 1
				if visOK {
					found := false
					for _, v := range hd.RuntimeIdentity.VisibleGPUUUIDs {
						if strings.TrimSpace(v) == assigned[0] {
							found = true
							break
						}
					}
					visOK = found
				}
				if !visOK {
					return srv.markTaskFailed(execCtx, task, "TOPOLOGY_UNSATISFIABLE", "MOSS requires one visible leased GPU"), errors.New("MOSS requires one visible leased GPU")
				}
				bindIdent.VisibleGPUUUIDs = assigned
			}
		}
		leaseMu.Lock()
		// Serialize heartbeat and bind. A warm transition can also advance the scheduler revision.
		bound, bErr := e.Leases.BindTarget(execCtx, lease, bindIdent)
		if _, code := ErrorCodeOf(bErr); bErr != nil && code == "LEASE_VERSION_CONFLICT" && srv.Spec.Tool.Name == "imagemoss.generate" {
			fresh, readErr := e.Leases.GetDetailed(execCtx, lease.LeaseID)
			if readErr == nil && fresh.Granted() && fresh.LeaseID == lease.LeaseID && fresh.FencingToken == lease.FencingToken && fresh.Version > lease.Version {
				lease.Version = fresh.Version
				bound, bErr = e.Leases.BindTarget(execCtx, lease, bindIdent)
			}
		}
		if bErr == nil {
			lease = bound
		}
		leaseMu.Unlock()
		if bErr != nil && srv.Spec.Tool.Name == "imagemoss.generate" {
			_, code := ErrorCodeOf(bErr)
			return srv.markTaskFailed(execCtx, task, firstNonEmpty(code, "LEASE_BIND_FAILED"), "worker binding failed"), bErr
		}
	}

	if srv.Spec.Tool.Name == "imagemoss.generate" {
		leaseMu.Lock()
		cur := lease
		leaseMu.Unlock()
		if !hasLease || hd == nil || cur.PodUID == "" || cur.PodUID != hd.RuntimeIdentity.PodUID || cur.ContainerID == "" || cur.BootID == "" {
			return srv.markTaskFailed(execCtx, task, "LEASE_BIND_FAILED", "missing worker binding"), errors.New("missing binding")
		}
		return e.runMoss(execCtx, srv, task, resolved, cur)
	}
	// Resolve input image if not pre-resolved.
	if resolved == nil || resolved.LocalPath == "" {
		if e.Projects == nil {
			settled = true
			return srv.markTaskFailed(execCtx, task, "PROJECT_CLIENT_UNAVAILABLE", "project client not configured"), errors.New("project client unavailable")
		}
		var rErr error
		resolved, rErr = e.Projects.AuthorizeAndResolveInput(execCtx, task.UserID, task.OrganizationID, task.ProjectID, task.SourceArtifactID, true)
		if rErr != nil {
			settled = true
			_, code := ErrorCodeOf(rErr)
			return srv.markTaskFailed(execCtx, task, code, rErr.Error()), rErr
		}
	}

	scale := task.Scale
	if scale != 1 && scale != 2 && scale != 4 {
		scale = 2
	}
	creativity := task.Creativity
	if creativity < 0 || creativity > 8 {
		creativity = 2
	}
	seed := intParam(task.Params, "seed", 42)
	repeatPasses := intParam(task.Params, "repeat_passes", 1)

	sourcePathForEngine := resolved.LocalPath
	cropW, cropH := 0, 0
	var cleanupCanvas string
	if repeatPasses > 1 {
		srcBytes := resolved.RawBytes
		if len(srcBytes) == 0 && resolved.LocalPath != "" {
			srcBytes, _ = os.ReadFile(resolved.LocalPath)
		}
		if len(srcBytes) > 0 {
			if canvasPath, cw, ch, cErr := buildHighResMosaicInput(resolved.LocalPath, srcBytes, scale, repeatPasses); cErr == nil && canvasPath != "" {
				sourcePathForEngine = canvasPath
				cleanupCanvas = canvasPath
				cropW, cropH = cw, ch
			}
		}
	}
	if cleanupCanvas != "" {
		defer func() { _ = os.Remove(cleanupCanvas) }()
	}

	outDir := filepath.Join(filepath.Dir(sourcePathForEngine), "sr_outputs")
	_ = os.MkdirAll(outDir, 0o755)
	engineOutPath := filepath.Join(outDir, "sr-"+task.TaskID+".png")

	recSum := sha256.Sum256([]byte(task.ProjectID + ":" + task.TaskID))
	receiptKey := hex.EncodeToString(recSum[:])[:32]
	pDigSum := sha256.Sum256([]byte(fmt.Sprintf("%s:%d:%d:%d:%d", task.SourceArtifactID, scale, creativity, seed, repeatPasses)))
	paramsDigest := hex.EncodeToString(pDigSum[:])

	upPayload, _ := json.Marshal(map[string]any{
		"source_image_path": sourcePathForEngine,
		"output_path":       engineOutPath,
		"scale":             scale,
		"creativity":        creativity,
		"seed":              seed,
		"receipt_key":       receiptKey,
		"params_digest":     paramsDigest,
	})
	upReq, err := http.NewRequestWithContext(execCtx, http.MethodPost, e.EngineBaseURL+"/v1/upscale", bytes.NewReader(upPayload))
	if err != nil {
		settled = true
		return srv.markTaskFailed(execCtx, task, "INTERNAL_ERROR", err.Error()), err
	}
	upReq.Header.Set("Content-Type", "application/json")
	if e.RequestToken != "" {
		upReq.Header.Set("Authorization", "Bearer "+e.RequestToken)
	}
	if hd != nil && hd.ReceiptStoreID != "" {
		upReq.Header.Set("X-VF-SR-Receipt-Store", hd.ReceiptStoreID)
	}
	if hasLease {
		leaseMu.Lock()
		hdrs := lease.GrantHeaders()
		leaseMu.Unlock()
		for k, v := range hdrs {
			upReq.Header.Set(k, v)
		}
	}

	upResp, err := e.httpClient().Do(upReq)
	if err != nil {
		return srv.markTaskFailed(execCtx, task, "ENGINE_UNREACHABLE", err.Error()), err
	}
	defer upResp.Body.Close()
	upBytes, _ := io.ReadAll(io.LimitReader(upResp.Body, 1<<20))
	if rawProof := strings.TrimSpace(upResp.Header.Get("X-VF-Reclaim-Proof")); rawProof != "" {
		var p map[string]any
		if json.Unmarshal([]byte(rawProof), &p) == nil {
			reclaimProof = p
			settled = true
		}
	}
	if upResp.StatusCode != http.StatusOK && upResp.StatusCode != http.StatusAccepted {
		var eDoc struct {
			ErrorCode string `json:"error_code"`
			Message   string `json:"message"`
		}
		_ = json.Unmarshal(upBytes, &eDoc)
		code := firstNonEmpty(eDoc.ErrorCode, fmt.Sprintf("ENGINE_HTTP_%d", upResp.StatusCode))
		return srv.markTaskFailed(execCtx, task, code, firstNonEmpty(eDoc.Message, string(upBytes))), fmt.Errorf("image-sr %d: %s", upResp.StatusCode, string(upBytes))
	}

	var srResult map[string]any
	_ = json.Unmarshal(upBytes, &srResult)

	if st, statErr := os.Stat(engineOutPath); statErr != nil || st.IsDir() {
		errMsg := "output file missing"
		if statErr != nil {
			errMsg = statErr.Error()
		}
		return srv.markTaskFailed(execCtx, task, "OUTPUT_READ_FAILED", errMsg), fmt.Errorf("stat output: %s", errMsg)
	}
	artifactSourcePath := engineOutPath
	if cropW > 0 && cropH > 0 {
		if croppedPath, cErr := cropTopLeftPNGFile(engineOutPath, cropW, cropH); cErr == nil && croppedPath != "" {
			artifactSourcePath = croppedPath
			defer func() { _ = os.Remove(croppedPath) }()
		}
	}

	saved, err := e.Projects.SaveOutputArtifactFromFile(execCtx, task.UserID, task.OrganizationID, task.ProjectID, resolved.RevisionID, task.TaskID, artifactSourcePath, map[string]any{
		"engine":             "image-sr",
		"model":              "kandinsky-imagesr-2.0",
		"action":             "upscale",
		"source_artifact_id": task.SourceArtifactID,
		"scale":              scale,
		"creativity":         creativity,
		"seed":               seed,
		"task_id":            task.TaskID,
		"receipt_key":        receiptKey,
	})
	if err != nil {
		return srv.markTaskFailed(execCtx, task, "ARTIFACT_WRITE_FAILED", err.Error()), err
	}
	if lease.LeaseID != "" {
		saved["lease_id"] = lease.LeaseID
		saved["fencing_token"] = lease.FencingToken
	}
	if execInfo, ok := srResult["execution"]; ok {
		saved["execution"] = execInfo
	}
	settled = true

	task.Status = "succeeded"
	task.Result = saved
	task.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	srv.saveTask(execCtx, task)
	return task, nil
}

func (e *ImageSRExecutor) httpClient() *http.Client {
	if e != nil && e.HTTPClient != nil {
		return e.HTTPClient
	}
	return &http.Client{Timeout: 360 * time.Second}
}

// buildHighResMosaicInput tiles srcBytes into a single high-resolution canvas (within
// image-sr's 36MP safe output ceiling) so Kandinsky ImageSR 2.0 performs genuine
// multi-tile GPU diffusion under a single fencing token when repeat_passes > 1.
func buildHighResMosaicInput(basePath string, srcBytes []byte, scale, repeatPasses int) (string, int, int, error) {
	img, _, err := image.Decode(bytes.NewReader(srcBytes))
	if err != nil {
		return "", 0, 0, err
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return "", 0, 0, errors.New("empty image")
	}
	effScale := max(1, scale)
	maxInputPixels := 36_000_000 / (effScale * effScale)
	grid := int(math.Ceil(math.Sqrt(float64(min(repeatPasses, 36)))))
	if grid < 2 {
		grid = 2
	}
	for grid > 1 && (w*grid)*(h*grid) > maxInputPixels {
		grid--
	}
	if grid <= 1 {
		return "", 0, 0, nil
	}
	cw, ch := w*grid, h*grid
	canvas := image.NewRGBA(image.Rect(0, 0, cw, ch))
	for gy := 0; gy < grid; gy++ {
		for gx := 0; gx < grid; gx++ {
			r := image.Rect(gx*w, gy*h, (gx+1)*w, (gy+1)*h)
			draw.Draw(canvas, r, img, b.Min, draw.Src)
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, canvas); err != nil {
		return "", 0, 0, err
	}
	canvasPath := filepath.Join(filepath.Dir(basePath), fmt.Sprintf("mosaic_%dx%d_%d.png", grid, grid, time.Now().UnixNano()))
	if err := writeFileAtomic(canvasPath, buf.Bytes()); err != nil {
		canvasPath = filepath.Join(os.TempDir(), fmt.Sprintf("mosaic_%dx%d_%d.png", grid, grid, time.Now().UnixNano()))
		if err2 := writeFileAtomic(canvasPath, buf.Bytes()); err2 != nil {
			return "", 0, 0, err2
		}
	}
	return canvasPath, w * effScale, h * effScale, nil
}

func cropTopLeftPNGFile(srcPath string, targetW, targetH int) (string, error) {
	f, err := os.Open(srcPath)
	if err != nil {
		return "", err
	}
	img, _, err := image.Decode(f)
	_ = f.Close()
	if err != nil {
		return "", err
	}
	b := img.Bounds()
	if b.Dx() <= targetW && b.Dy() <= targetH {
		return "", nil
	}
	cw := min(targetW, b.Dx())
	ch := min(targetH, b.Dy())
	dst := image.NewRGBA(image.Rect(0, 0, cw, ch))
	draw.Draw(dst, dst.Bounds(), img, b.Min, draw.Src)

	tmpFile, err := os.CreateTemp(filepath.Dir(srcPath), ".sr-crop-*.png")
	if err != nil {
		tmpFile, err = os.CreateTemp(os.TempDir(), ".sr-crop-*.png")
		if err != nil {
			return "", err
		}
	}
	tmpPath := tmpFile.Name()
	if err := png.Encode(tmpFile, dst); err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return "", err
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return "", err
	}
	return tmpPath, nil
}

func cropTopLeftPNG(pngBytes []byte, targetW, targetH int) ([]byte, error) {
	img, _, err := image.Decode(bytes.NewReader(pngBytes))
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	if b.Dx() <= targetW && b.Dy() <= targetH {
		return pngBytes, nil
	}
	cw := min(targetW, b.Dx())
	ch := min(targetH, b.Dy())
	dst := image.NewRGBA(image.Rect(0, 0, cw, ch))
	draw.Draw(dst, dst.Bounds(), img, b.Min, draw.Src)
	var buf bytes.Buffer
	if err := png.Encode(&buf, dst); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func intParam(params map[string]any, key string, def int) int {
	if params == nil {
		return def
	}
	switch v := params[key].(type) {
	case float64:
		return int(v)
	case int:
		return v
	case json.Number:
		if n, err := v.Int64(); err == nil {
			return int(n)
		}
	case string:
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
			return n
		}
	}
	return def
}

func firstNonEmpty(vals ...string) string {
	for _, s := range vals {
		if strings.TrimSpace(s) != "" {
			return strings.TrimSpace(s)
		}
	}
	return ""
}
