package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/verdantflarehub/verdantflare-app-image/internal/operatorcontrol"
)

func makeTestPNG(w, h int, fill color.RGBA) []byte {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, fill)
		}
	}
	var buf bytes.Buffer
	_ = png.Encode(&buf, img)
	return buf.Bytes()
}

func TestImageSRControlMCPDashboardAndUnifiedLedgerAndStopGate(t *testing.T) {
	stopped := false
	srv := newImageSRServer()
	srv.StudioToken = strings.Repeat("s", 32)
	srv.IsStopped = func(context.Context) bool { return stopped }

	// 0. Embedded 3-page Dashboard has Wujie ready(), appSDK, and #compare-stage Split Slider
	wDash := httptest.NewRecorder()
	srv.ServeHTTP(wDash, httptest.NewRequest(http.MethodGet, "/", nil))
	dashHTML := wDash.Body.String()
	for _, must := range []string{
		"我的作品", "创建与编辑", "引擎监控", "图像对比卷轴",
		`id="compare-stage"`, `id="compareSlider"`, `type="range"`,
		`dashboardHost?.ready?.()`, `wProps.appSDK`,
	} {
		if wDash.Code != http.StatusOK || !strings.Contains(dashHTML, must) {
			t.Fatalf("image-sr dashboard missing %q: code=%d", must, wDash.Code)
		}
	}

	// 1. tools/list exposes imagesr.upscale
	wList := httptest.NewRecorder()
	srv.ServeHTTP(wList, httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(`{"jsonrpc":"2.0","id":"1","method":"tools/list"}`)))
	if wList.Code != http.StatusOK || !strings.Contains(wList.Body.String(), `"imagesr.upscale"`) {
		t.Fatalf("tools/list failed: %d %s", wList.Code, wList.Body.String())
	}

	// 2. MCP call imagesr.upscale returns standard CallToolResult envelope (content + structuredContent + isError)
	mcpBody := `{"jsonrpc":"2.0","id":"2","method":"tools/call","params":{"name":"imagesr.upscale","arguments":{"project_id":"prj-1","source_artifact_id":"art-1","scale":4,"request_id":"req-1"}}}`
	reqMCP := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(mcpBody))
	reqMCP.Header.Set("X-User-Id", "u1")
	reqMCP.Header.Set("X-Organization-Id", "org-1")
	wMCP := httptest.NewRecorder()
	srv.ServeHTTP(wMCP, reqMCP)
	if wMCP.Code != http.StatusOK {
		t.Fatalf("mcp call failed: %d %s", wMCP.Code, wMCP.Body.String())
	}

	// Same request_id replay returns same task_id inside structuredContent
	wMCP2 := httptest.NewRecorder()
	reqMCP2 := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(mcpBody))
	reqMCP2.Header.Set("X-User-Id", "u1")
	reqMCP2.Header.Set("X-Organization-Id", "org-1")
	srv.ServeHTTP(wMCP2, reqMCP2)
	var env1, env2 map[string]any
	_ = json.Unmarshal(wMCP.Body.Bytes(), &env1)
	_ = json.Unmarshal(wMCP2.Body.Bytes(), &env2)
	if _, hasRPCError := env1["error"]; hasRPCError {
		t.Fatalf("must not emit top-level JSON-RPC error on tools/call: %s", wMCP.Body.String())
	}
	res1 := env1["result"].(map[string]any)
	res2 := env2["result"].(map[string]any)
	sc1 := res1["structuredContent"].(map[string]any)
	sc2 := res2["structuredContent"].(map[string]any)
	if res1["isError"] != false || sc1["task_id"] == "" || sc1["task_id"] != sc2["task_id"] {
		t.Fatalf("CallToolResult or idempotent replay invalid: %v vs %v", res1, res2)
	}

	// UI submit under org-1
	reqUI := httptest.NewRequest(http.MethodPost, "/api/v1/tasks", bytes.NewBufferString(`{"sourceArtifactId":"art-2","scale":2,"idempotencyKey":"ui-1"}`))
	reqUI.Header.Set("Authorization", "Bearer "+srv.StudioToken)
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
	reqTasks.Header.Set("Authorization", "Bearer "+srv.StudioToken)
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

	// 3. Stopped app returns 409 APP_STOPPED in CallToolResult (isError=true, zero JSON-RPC error key)
	stopped = true
	wStop := httptest.NewRecorder()
	reqStop := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(mcpBody))
	reqStop.Header.Set("X-User-Id", "u1")
	reqStop.Header.Set("X-Organization-Id", "org-1")
	srv.ServeHTTP(wStop, reqStop)
	if wStop.Code != http.StatusConflict || !strings.Contains(wStop.Body.String(), "APP_STOPPED") {
		t.Fatalf("expected 409 APP_STOPPED on mcp call, got %d %s", wStop.Code, wStop.Body.String())
	}
	var stopEnv map[string]any
	_ = json.Unmarshal(wStop.Body.Bytes(), &stopEnv)
	if _, hasErr := stopEnv["error"]; hasErr {
		t.Fatalf("stopped MCP response must use CallToolResult isError=true, not JSON-RPC error: %s", wStop.Body.String())
	}
}

func TestImageSRFullPipelineACLStopDrainAndPreviews(t *testing.T) {
	tmpDir := t.TempDir()
	tokPath := filepath.Join(tmpDir, "sa-token")
	_ = os.WriteFile(tokPath, []byte("eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJpbWFnZS1zciJ9.sig"), 0o600)

	artRoot := filepath.Join(tmpDir, "projects", "image")
	projDir := filepath.Join(artRoot, "prj-xiaoe")
	_ = os.MkdirAll(projDir, 0o755)
	srcBytes := makeTestPNG(16, 12, color.RGBA{R: 20, G: 140, B: 100, A: 255})
	srcSHA := sha256.Sum256(srcBytes)
	_ = os.WriteFile(filepath.Join(projDir, "art-0000000000000001-xiaoe.png"), srcBytes, 0o644)
	_ = os.WriteFile(filepath.Join(projDir, "art-0000000000000001.json"), []byte(`{"artifact_id":"art-0000000000000001","project_id":"prj-xiaoe","filename":"xiaoe.png","sha256":"`+hex.EncodeToString(srcSHA[:])+`"}`), 0o644)

	var appStopped atomic.Bool
	var workerWarm atomic.Bool
	var heartbeats atomic.Int32
	var releases atomic.Int32
	var fencingSeq atomic.Int64
	blockUpscale := make(chan struct{})
	upscaleStarted := make(chan struct{}, 4)

	// Fake Runtime (:5056 scheduler + /internal/v1/operator-engine/image-sr/*)
	runtimeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.Header.Get("Authorization"), "Bearer eyJ") {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/gpu-scheduler/leases/acquire":
			if appStopped.Load() {
				w.WriteHeader(http.StatusConflict)
				_, _ = w.Write([]byte(`{"error_code":"APP_STOPPED","message":"application is stopped"}`))
				return
			}
			ft := fencingSeq.Add(1)
			_, _ = w.Write([]byte(`{"lease_id":"lease-sr-1","fencing_token":` + jsonNumber(ft) + `,"version":1,"state":"leased","holder_app_id":"image-sr","gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"],"expires_at":"2099-01-01T00:00:00Z"}`))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/bind-target"):
			_, _ = w.Write([]byte(`{"lease_id":"lease-sr-1","fencing_token":` + jsonNumber(fencingSeq.Load()) + `,"version":2,"state":"running","holder_app_id":"image-sr","pod_uid":"pod-sr-1","container_id":"ctr-sr-1","boot_id":"boot-1","gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"],"expires_at":"2099-01-01T00:00:00Z"}`))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/heartbeat"):
			heartbeats.Add(1)
			_, _ = w.Write([]byte(`{"lease_id":"lease-sr-1","fencing_token":` + jsonNumber(fencingSeq.Load()) + `,"version":3,"state":"running","expires_at":"2099-01-01T00:00:00Z"}`))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/release"):
			releases.Add(1)
			_, _ = w.Write([]byte(`{"lease_id":"lease-sr-1","state":"released"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/operator-engine/image-sr/warm":
			if appStopped.Load() {
				w.WriteHeader(http.StatusConflict)
				_, _ = w.Write([]byte(`{"error_code":"APP_STOPPED","message":"application is stopped"}`))
				return
			}
			// Verify strict JSON decoding (no unknown fields like gpuCount)
			raw, _ := io.ReadAll(r.Body)
			var strictWarm struct {
				LeaseID string `json:"leaseId"`
			}
			dec := json.NewDecoder(bytes.NewReader(raw))
			dec.DisallowUnknownFields()
			if err := dec.Decode(&strictWarm); err != nil || strings.TrimSpace(strictWarm.LeaseID) == "" {
				w.WriteHeader(http.StatusConflict)
				_, _ = w.Write([]byte(`{"error_code":"LEASE_REQUIRED","message":"valid leaseId required"}`))
				return
			}
			workerWarm.Store(true)
			_, _ = w.Write([]byte(`{"status":"warming","deployment":"image-sr"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/operator-engine/image-sr/reclaim":
			workerWarm.Store(false)
			_, _ = w.Write([]byte(`{"appId":"image-sr","workerSettled":true,"scaledToZero":true}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer runtimeSrv.Close()

	// Fake app-project (:8443) enforcing org-1 + prj-xiaoe ACL
	projectSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/internal/v1/project/open" {
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			if r.Header.Get("X-Organization-Id") != "org-1" || body["project_id"] != "prj-xiaoe" {
				w.WriteHeader(http.StatusForbidden)
				_, _ = w.Write([]byte(`{"code":"PERMISSION_DENIED"}`))
				return
			}
			_, _ = w.Write([]byte(`{"project_id":"prj-xiaoe","revision_id":"rev-1","manifest":{"files":[]}}`))
			return
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"revision_id":"rev-2"}`))
	}))
	defer projectSrv.Close()

	// Fake Kandinsky image-sr worker (:8080) enforcing 6-tuple X-VF-GPU-* headers
	var waitOnBlock atomic.Bool
	engineSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			if !workerWarm.Load() {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			_, _ = w.Write([]byte(`{"status":"healthy","models_loaded":true,"device":"cuda","receipt_store_id":"store-1","runtime_identity":{"pod_uid":"pod-sr-1","container_id":"ctr-sr-1","boot_id":"boot-1","supervisor_pid":101,"supervisor_starttime_ticks":999,"visible_gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"]}}`))
		case "/v1/upscale":
			for _, h := range []string{"X-VF-GPU-Lease-ID", "X-VF-GPU-Fencing-Token", "X-VF-GPU-Consumer-Kind", "X-VF-GPU-Pod-UID", "X-VF-GPU-UUID"} {
				if r.Header.Get(h) == "" {
					w.WriteHeader(http.StatusForbidden)
					_, _ = w.Write([]byte(`{"error_code":"GPU_GRANT_INCOMPLETE"}`))
					return
				}
			}
			var req struct {
				SourceImagePath string `json:"source_image_path"`
				OutputPath      string `json:"output_path"`
				Scale           int    `json:"scale"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			select {
			case upscaleStarted <- struct{}{}:
			default:
			}
			if waitOnBlock.Load() {
				<-blockUpscale
			}
			inBytes, err := os.ReadFile(req.SourceImagePath)
			if err != nil {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			inImg, _, err := image.Decode(bytes.NewReader(inBytes))
			if err != nil {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			outBytes := makeTestPNG(inImg.Bounds().Dx()*req.Scale, inImg.Bounds().Dy()*req.Scale, color.RGBA{R: 30, G: 200, B: 120, A: 255})
			_ = os.MkdirAll(filepath.Dir(req.OutputPath), 0o755)
			_ = os.WriteFile(req.OutputPath, outBytes, 0o644)
			sum := sha256.Sum256(outBytes)
			w.Header().Set("X-VF-Reclaim-Proof", `{"reclaimed":true,"worker_settled":true,"supervisor_pid":101,"supervisor_starttime_ticks":999}`)
			_, _ = w.Write([]byte(`{"status":"completed","output_sha256":"` + hex.EncodeToString(sum[:]) + `"}`))
		case "/internal/v1/gpu-guard/reclaim":
			_, _ = w.Write([]byte(`{"reclaimed":true,"worker_settled":true}`))
		}
	}))
	defer engineSrv.Close()

	// Wire server against fake endpoints
	spec := operatorcontrol.ImageSRSpec()
	srv := operatorcontrol.NewServer(spec)
	srv.StudioToken = strings.Repeat("s", 32)
	rt := &operatorcontrol.HTTPRuntimeForwarder{BaseURL: runtimeSrv.URL, AppID: "image-sr", TokenPath: tokPath}
	gate := &operatorcontrol.RuntimeStopGate{Runtime: rt, TTL: 50 * time.Millisecond}
	leases := &operatorcontrol.HTTPSchedulerLeaseClient{
		BaseURL: runtimeSrv.URL, HolderAppID: "image-sr", ConsumerKind: "image-sr",
		TokenPath: tokPath, TTLSeconds: 90, PollInterval: 20 * time.Millisecond, IsStopped: gate.IsStopped,
	}
	projects := &operatorcontrol.AppProjectClient{ArtifactURL: testStation(t, new(atomic.Int64)), ArtifactToken: "art-tok",
		ProjectURL: projectSrv.URL, ProjectToken: "proj-secret-token", ArtifactRoot: artRoot,
	}
	srExec := &operatorcontrol.ImageSRExecutor{
		EngineBaseURL: engineSrv.URL, RuntimeToken: "rt-tok",
		StartupWait: 5 * time.Second, HeartbeatTick: 40 * time.Millisecond, PollTick: 20 * time.Millisecond,
		Runtime: rt, Leases: leases, Projects: projects, StopGate: gate,
	}
	srv.Runtime = rt
	srv.StopGate = gate
	srv.Leases = leases
	srv.Projects = projects
	srv.Authorize = projects.AuthorizeAndResolveInput
	srv.SRExecutor = srExec

	// A. S10 Hard Gate: unauthorized org or invalid project_id inserts ZERO tasks into ledger
	badBody := `{"jsonrpc":"2.0","id":"acl-1","method":"tools/call","params":{"name":"imagesr.upscale","arguments":{"project_id":"prj-other","source_artifact_id":"art-0000000000000001","scale":2}}}`
	reqBad := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(badBody))
	reqBad.Header.Set("X-User-Id", "u1")
	reqBad.Header.Set("X-Organization-Id", "org-1")
	wBad := httptest.NewRecorder()
	srv.ServeHTTP(wBad, reqBad)
	if wBad.Code != http.StatusForbidden || !strings.Contains(wBad.Body.String(), "PERMISSION_DENIED") {
		t.Fatalf("expected 403 PERMISSION_DENIED for invalid project, got %d %s", wBad.Code, wBad.Body.String())
	}
	wCheckEmpty := httptest.NewRecorder()
	reqList := httptest.NewRequest(http.MethodGet, "/api/v1/tasks", nil)
	reqList.Header.Set("Authorization", "Bearer "+srv.StudioToken)
	reqList.Header.Set("X-User-Id", "u1")
	reqList.Header.Set("X-Organization-Id", "org-1")
	srv.ServeHTTP(wCheckEmpty, reqList)
	if !strings.Contains(wCheckEmpty.Body.String(), `"items":[]`) {
		t.Fatalf("ACL rejection leaked task into ledger: %s", wCheckEmpty.Body.String())
	}

	// B. Manual warm + reclaim via /api/v1/engine/warm & /api/v1/engine/reclaim (S8 + S10)
	reqWarm := httptest.NewRequest(http.MethodPost, "/api/v1/engine/warm", bytes.NewBufferString(`{}`))
	reqWarm.Header.Set("X-User-Id", "u1")
	reqWarm.Header.Set("X-Organization-Id", "org-1")
	reqWarm.Header.Set("X-App-Manage", "true")
	wWarm := httptest.NewRecorder()
	srv.ServeHTTP(wWarm, reqWarm)
	if wWarm.Code != http.StatusOK || !workerWarm.Load() {
		t.Fatalf("manual warm failed: %d %s", wWarm.Code, wWarm.Body.String())
	}
	reqReclaim := httptest.NewRequest(http.MethodPost, "/api/v1/engine/reclaim", bytes.NewBufferString(`{}`))
	reqReclaim.Header.Set("X-User-Id", "u1")
	reqReclaim.Header.Set("X-Organization-Id", "org-1")
	reqReclaim.Header.Set("X-App-Manage", "true")
	wReclaim := httptest.NewRecorder()
	srv.ServeHTTP(wReclaim, reqReclaim)
	if wReclaim.Code != http.StatusOK || workerWarm.Load() {
		t.Fatalf("manual reclaim failed: %d %s", wReclaim.Code, wReclaim.Body.String())
	}

	// C. S7 In-flight lease drain + queued task immediate APP_STOPPED + repeat_passes mosaic crop
	waitOnBlock.Store(true)
	var wg sync.WaitGroup
	wg.Add(1)
	var wTask1 *httptest.ResponseRecorder
	go func() {
		defer wg.Done()
		b1 := `{"jsonrpc":"2.0","id":"t1","method":"tools/call","params":{"name":"imagesr.upscale","arguments":{"project_id":"prj-xiaoe","source_artifact_id":"art-0000000000000001","scale":2,"repeat_passes":4,"request_id":"req-drain-1"}}}`
		r1 := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(b1))
		r1.Header.Set("X-User-Id", "u1")
		r1.Header.Set("X-Organization-Id", "org-1")
		wTask1 = httptest.NewRecorder()
		srv.ServeHTTP(wTask1, r1)
	}()

	// Wait until Task 1 holds lease and is inside GPU upscale
	<-upscaleStarted

	// Submit Task 2 asynchronously (enters queued state behind Task 1's slot, 0 lease held)
	reqTask2 := httptest.NewRequest(http.MethodPost, "/api/v1/tasks", bytes.NewBufferString(`{"projectId":"prj-xiaoe","sourceArtifactId":"art-0000000000000001","scale":2,"idempotencyKey":"req-queued-2"}`))
	reqTask2.Header.Set("Authorization", "Bearer "+srv.StudioToken)
	reqTask2.Header.Set("X-User-Id", "u1")
	reqTask2.Header.Set("X-Organization-Id", "org-1")
	wTask2 := httptest.NewRecorder()
	srv.ServeHTTP(wTask2, reqTask2)
	if wTask2.Code != http.StatusCreated {
		t.Fatalf("submit queued task 2 failed: %d %s", wTask2.Code, wTask2.Body.String())
	}
	var rec2 operatorcontrol.TaskRecord
	_ = json.Unmarshal(wTask2.Body.Bytes(), &rec2)

	// Trigger app stop while Task 1 is running on GPU and Task 2 is queued!
	time.Sleep(90 * time.Millisecond) // allow at least 1 heartbeat on Task 1
	appStopped.Store(true)

	// Wait briefly for Task 2's slot waiter to observe stop gate and fail with APP_STOPPED BEFORE Task 1 even finishes!
	deadline := time.Now().Add(2 * time.Second)
	var rec2After operatorcontrol.TaskRecord
	for time.Now().Before(deadline) {
		wGet2 := httptest.NewRecorder()
		rGet2 := httptest.NewRequest(http.MethodGet, "/api/v1/tasks/"+rec2.TaskID, nil)
		rGet2.Header.Set("Authorization", "Bearer "+srv.StudioToken)
		rGet2.Header.Set("X-User-Id", "u1")
		rGet2.Header.Set("X-Organization-Id", "org-1")
		srv.ServeHTTP(wGet2, rGet2)
		_ = json.Unmarshal(wGet2.Body.Bytes(), &rec2After)
		if rec2After.Status == "failed" {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if rec2After.Status != "failed" || rec2After.ErrorCode != "APP_STOPPED" {
		t.Fatalf("expected queued task 2 to fail immediately with APP_STOPPED while task 1 still running, got %+v", rec2After)
	}

	// Now unblock Task 1 GPU inference -> Task 1 must finish as succeeded, crop mosaic back to 32x24, and release lease!
	close(blockUpscale)
	wg.Wait()

	if wTask1.Code != http.StatusOK {
		t.Fatalf("in-flight task 1 failed across stop drain: %d %s", wTask1.Code, wTask1.Body.String())
	}
	var t1Env struct {
		Result struct {
			IsError           bool           `json:"isError"`
			StructuredContent map[string]any `json:"structuredContent"`
		} `json:"result"`
	}
	_ = json.Unmarshal(wTask1.Body.Bytes(), &t1Env)
	if t1Env.Result.IsError || t1Env.Result.StructuredContent["status"] != "succeeded" {
		t.Fatalf("expected task 1 succeeded, got %s", wTask1.Body.String())
	}
	if int(t1Env.Result.StructuredContent["width"].(float64)) != 32 || int(t1Env.Result.StructuredContent["height"].(float64)) != 24 {
		t.Fatalf("expected mosaic output cropped to 32x24, got %v x %v", t1Env.Result.StructuredContent["width"], t1Env.Result.StructuredContent["height"])
	}
	if heartbeats.Load() < 1 || releases.Load() < 2 {
		t.Fatalf("expected heartbeats>=1 and releases>=2, got hb=%d rel=%d", heartbeats.Load(), releases.Load())
	}

	// D. Task detail endpoint returns real base64 data:image/png previews for Split Slider!
	t1ID := t1Env.Result.StructuredContent["task_id"].(string)
	wDetail := httptest.NewRecorder()
	rDetail := httptest.NewRequest(http.MethodGet, "/api/v1/tasks/"+t1ID, nil)
	rDetail.Header.Set("Authorization", "Bearer "+srv.StudioToken)
	rDetail.Header.Set("X-User-Id", "u1")
	rDetail.Header.Set("X-Organization-Id", "org-1")
	srv.ServeHTTP(wDetail, rDetail)
	var detailRec operatorcontrol.TaskRecord
	_ = json.Unmarshal(wDetail.Body.Bytes(), &detailRec)
	if !strings.HasPrefix(detailRec.InputPreviewURL, "data:image/png;base64,") || !strings.HasPrefix(detailRec.OutputPreviewURL, "data:image/png;base64,") {
		t.Fatalf("expected real data:image/png previews on task detail, got in=%q out=%q", detailRec.InputPreviewURL, detailRec.OutputPreviewURL)
	}
	if workerWarm.Load() {
		t.Fatalf("expected worker scaled to zero via Runtime reclaim after stop drain")
	}
}

func TestImageSRStopGate2sCacheBypassAndHoldingVRAMStopDrain(t *testing.T) {
	tmpDir := t.TempDir()
	tokPath := filepath.Join(tmpDir, "sa-token")
	_ = os.WriteFile(tokPath, []byte("eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJpbWFnZS1zciJ9.sig"), 0o600)

	artRoot := filepath.Join(tmpDir, "projects", "image")
	projDir := filepath.Join(artRoot, "prj-s7")
	_ = os.MkdirAll(projDir, 0o755)
	srcBytes := makeTestPNG(20, 16, color.RGBA{R: 60, G: 120, B: 180, A: 255})
	srcSHA := sha256.Sum256(srcBytes)
	_ = os.WriteFile(filepath.Join(projDir, "art-0000000000000077-in.png"), srcBytes, 0o644)
	_ = os.WriteFile(filepath.Join(projDir, "art-0000000000000077.json"), []byte(`{"artifact_id":"art-0000000000000077","project_id":"prj-s7","filename":"in.png","sha256":"`+hex.EncodeToString(srcSHA[:])+`"}`), 0o644)

	var appStopped atomic.Bool
	var workerWarm atomic.Bool
	var guardEvicted atomic.Bool
	var reclaimCalls atomic.Int32
	var releaseCalls atomic.Int32
	var settledReleases atomic.Int32
	var v2UploadedBytes atomic.Int64
	blockUpscale := make(chan struct{})
	upscaleStarted := make(chan struct{}, 2)

	runtimeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/gpu-scheduler/leases/acquire":
			if appStopped.Load() {
				w.WriteHeader(http.StatusConflict)
				_, _ = w.Write([]byte(`{"error_code":"APP_STOPPED","message":"application is stopped"}`))
				return
			}
			_, _ = w.Write([]byte(`{"lease_id":"lease-s7-1","fencing_token":11,"version":1,"state":"leased","holder_app_id":"image-sr","gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"],"expires_at":"2099-01-01T00:00:00Z"}`))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/bind-target"):
			_, _ = w.Write([]byte(`{"lease_id":"lease-s7-1","fencing_token":11,"version":2,"state":"running","holder_app_id":"image-sr","pod_uid":"pod-s7-1","container_id":"ctr-s7-1","boot_id":"boot-s7","gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"],"expires_at":"2099-01-01T00:00:00Z"}`))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/heartbeat"):
			_, _ = w.Write([]byte(`{"lease_id":"lease-s7-1","fencing_token":11,"version":3,"state":"running","expires_at":"2099-01-01T00:00:00Z"}`))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/release"):
			n := releaseCalls.Add(1)
			// Simulate D-S7-6: first release sees resident worker Pod still holding VRAM until Runtime reclaim scales to 0.
			if n == 1 || workerWarm.Load() {
				w.WriteHeader(http.StatusConflict)
				_, _ = w.Write([]byte(`{"lease_id":"lease-s7-1","state":"reclaiming","error_code":"WORKER_STILL_HOLDING_VRAM","message":"worker pod still holding GPU VRAM"}`))
				return
			}
			settledReleases.Add(1)
			_, _ = w.Write([]byte(`{"lease_id":"lease-s7-1","state":"released"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/operator-engine/image-sr/warm":
			if appStopped.Load() {
				w.WriteHeader(http.StatusConflict)
				_, _ = w.Write([]byte(`{"error_code":"APP_STOPPED","message":"application is stopped"}`))
				return
			}
			raw, _ := io.ReadAll(r.Body)
			var req struct {
				LeaseID string `json:"leaseId"`
			}
			_ = json.Unmarshal(raw, &req)
			if strings.TrimSpace(req.LeaseID) == "" {
				w.WriteHeader(http.StatusConflict)
				_, _ = w.Write([]byte(`{"error_code":"LEASE_REQUIRED","message":"valid leaseId required"}`))
				return
			}
			workerWarm.Store(true)
			_, _ = w.Write([]byte(`{"status":"warming","deployment":"image-sr"}`))
		case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/operator-engine/image-sr/reclaim":
			reclaimCalls.Add(1)
			workerWarm.Store(false)
			_, _ = w.Write([]byte(`{"appId":"image-sr","workerSettled":true,"scaledToZero":true}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer runtimeSrv.Close()

	var flipStopDuringAuth atomic.Bool
	projectSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/internal/v1/project/open":
			if flipStopDuringAuth.Load() {
				appStopped.Store(true)
			}
			_, _ = w.Write([]byte(`{"project_id":"prj-s7","revision_id":"rev-10","manifest":{"files":[]}}`))
		case r.URL.Path == "/internal/v1/project/commit":
			_, _ = w.Write([]byte(`{"revision_id":"rev-11"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer projectSrv.Close()

	engineSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			if !workerWarm.Load() {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			_, _ = w.Write([]byte(`{"status":"healthy","models_loaded":true,"device":"cuda","receipt_store_id":"store-s7","runtime_identity":{"pod_uid":"pod-s7-1","container_id":"ctr-s7-1","boot_id":"boot-s7","supervisor_pid":202,"supervisor_starttime_ticks":1234,"visible_gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"]}}`))
		case "/v1/upscale":
			var req struct {
				OutputPath string `json:"output_path"`
				Scale      int    `json:"scale"`
			}
			_ = json.NewDecoder(r.Body).Decode(&req)
			upscaleStarted <- struct{}{}
			<-blockUpscale
			outBytes := makeTestPNG(20*req.Scale, 16*req.Scale, color.RGBA{R: 80, G: 210, B: 140, A: 255})
			_ = os.MkdirAll(filepath.Dir(req.OutputPath), 0o755)
			_ = os.WriteFile(req.OutputPath, outBytes, 0o644)
			sum := sha256.Sum256(outBytes)
			// Worker returns seal header while keeping resident model loaded in VRAM.
			w.Header().Set("X-VF-Reclaim-Proof", `{"reclaimed":true,"token_sealed":true,"supervisor_pid":202,"supervisor_starttime_ticks":1234}`)
			_, _ = w.Write([]byte(`{"status":"completed","output_sha256":"` + hex.EncodeToString(sum[:]) + `"}`))
		case "/internal/v1/gpu-guard/reclaim":
			guardEvicted.Store(true)
			_, _ = w.Write([]byte(`{"reclaimed":true,"worker_settled":true,"supervisor_pid":202,"supervisor_starttime_ticks":1234}`))
		}
	}))
	defer engineSrv.Close()

	// Use production 2-second TTL on RuntimeStopGate!
	rt := &operatorcontrol.HTTPRuntimeForwarder{BaseURL: runtimeSrv.URL, AppID: "image-sr", TokenPath: tokPath}
	gate := &operatorcontrol.RuntimeStopGate{Runtime: rt, TTL: 2 * time.Second}
	leases := &operatorcontrol.HTTPSchedulerLeaseClient{
		BaseURL: runtimeSrv.URL, HolderAppID: "image-sr", ConsumerKind: "image-sr",
		TokenPath: tokPath, TTLSeconds: 90, PollInterval: 20 * time.Millisecond, IsStopped: gate.IsStopped,
	}
	projects := &operatorcontrol.AppProjectClient{
		ProjectURL: projectSrv.URL, ProjectToken: "proj-tok",
		ArtifactURL: testStation(t, &v2UploadedBytes), ArtifactToken: "art-tok",
		ArtifactRoot: artRoot,
	}
	srExec := &operatorcontrol.ImageSRExecutor{
		EngineBaseURL: engineSrv.URL, RuntimeToken: "rt-tok",
		StartupWait: 5 * time.Second, HeartbeatTick: 40 * time.Millisecond, PollTick: 20 * time.Millisecond,
		Runtime: rt, Leases: leases, Projects: projects, StopGate: gate,
	}
	srv := operatorcontrol.NewServer(operatorcontrol.ImageSRSpec())
	srv.StudioToken = strings.Repeat("s", 32)
	srv.Runtime = rt
	srv.StopGate = gate
	srv.Leases = leases
	srv.Projects = projects
	srv.Authorize = projects.AuthorizeAndResolveInput
	srv.SRExecutor = srExec

	// Verify D-S7-5 streaming input resolution does not retain RawBytes in memory.
	resIn, err := projects.AuthorizeAndResolveInput(context.Background(), "u1", "org-1", "prj-s7", "art-0000000000000077", true)
	if err != nil || len(resIn.RawBytes) != 0 || resIn.Width != 20 || resIn.Height != 16 || resIn.SHA256 != hex.EncodeToString(srcSHA[:]) {
		t.Fatalf("expected streaming input resolution with empty RawBytes, got %+v err=%v", resIn, err)
	}

	// 1. D-S7-7: Prime stopped=false cache with 2s TTL, immediately flip appStopped=true (<10ms),
	// and verify POST /api/v1/tasks immediately returns 409 APP_STOPPED with 0 ledger rows!
	if gate.IsStopped(context.Background()) {
		t.Fatalf("expected running before stop")
	}
	appStopped.Store(true) // <10ms after positive cache fill (2s TTL still active!)
	if !gate.IsStopped(context.Background()) {
		// Cached read still sees false before write admission refreshes it
	}
	reqUI := httptest.NewRequest(http.MethodPost, "/api/v1/tasks", bytes.NewBufferString(`{"projectId":"prj-s7","sourceArtifactId":"art-0000000000000077","scale":4,"idempotencyKey":"s7-ui-after-stop"}`))
	reqUI.Header.Set("Authorization", "Bearer "+srv.StudioToken)
	reqUI.Header.Set("X-User-Id", "u1")
	reqUI.Header.Set("X-Organization-Id", "org-1")
	wUI := httptest.NewRecorder()
	srv.ServeHTTP(wUI, reqUI)
	if wUI.Code != http.StatusConflict || !strings.Contains(wUI.Body.String(), "APP_STOPPED") {
		t.Fatalf("D-S7-7 regression: expected 409 APP_STOPPED within 2s cache window on POST /api/v1/tasks, got %d %s", wUI.Code, wUI.Body.String())
	}

	// Re-prime stopped=false cache and immediately flip appStopped=true (<10ms) before MCP tools/call
	appStopped.Store(false)
	if gate.IsStoppedFresh(context.Background()) {
		t.Fatalf("expected fresh running state")
	}
	appStopped.Store(true)
	mcpBody := `{"jsonrpc":"2.0","id":"s7-mcp","method":"tools/call","params":{"name":"imagesr.upscale","arguments":{"project_id":"prj-s7","source_artifact_id":"art-0000000000000077","scale":4,"request_id":"s7-mcp-after-stop"}}}`
	reqMCP := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(mcpBody))
	reqMCP.Header.Set("X-User-Id", "u1")
	reqMCP.Header.Set("X-Organization-Id", "org-1")
	wMCP := httptest.NewRecorder()
	srv.ServeHTTP(wMCP, reqMCP)
	if wMCP.Code != http.StatusConflict || !strings.Contains(wMCP.Body.String(), "APP_STOPPED") {
		t.Fatalf("D-S7-7 regression: expected 409 APP_STOPPED within 2s cache window on MCP tools/call, got %d %s", wMCP.Code, wMCP.Body.String())
	}

	// Also verify stop flipping mid-Authorize still rejects with 409 APP_STOPPED and 0 ledger rows!
	appStopped.Store(false)
	_ = gate.IsStoppedFresh(context.Background())
	flipStopDuringAuth.Store(true)
	reqRace := httptest.NewRequest(http.MethodPost, "/api/v1/tasks", bytes.NewBufferString(`{"projectId":"prj-s7","sourceArtifactId":"art-0000000000000077","scale":2,"idempotencyKey":"s7-auth-race"}`))
	reqRace.Header.Set("Authorization", "Bearer "+srv.StudioToken)
	reqRace.Header.Set("X-User-Id", "u1")
	reqRace.Header.Set("X-Organization-Id", "org-1")
	wRace := httptest.NewRecorder()
	srv.ServeHTTP(wRace, reqRace)
	flipStopDuringAuth.Store(false)
	if wRace.Code != http.StatusConflict || !strings.Contains(wRace.Body.String(), "APP_STOPPED") {
		t.Fatalf("expected 409 APP_STOPPED when stop flips during Authorize, got %d %s", wRace.Code, wRace.Body.String())
	}

	// Verify ZERO tasks were inserted into ledger across all 3 stopped submissions!
	wList := httptest.NewRecorder()
	reqList := httptest.NewRequest(http.MethodGet, "/api/v1/tasks", nil)
	reqList.Header.Set("Authorization", "Bearer "+srv.StudioToken)
	reqList.Header.Set("X-User-Id", "u1")
	reqList.Header.Set("X-Organization-Id", "org-1")
	srv.ServeHTTP(wList, reqList)
	if !strings.Contains(wList.Body.String(), `"items":[]`) {
		t.Fatalf("D-S7-7 regression: stopped requests leaked rows into task ledger: %s", wList.Body.String())
	}

	// 2. D-S7-6 + D-S7-5: Start in-flight scale=4 task, prime 2s positive cache right before stop,
	// flip appStopped=true, unblock inference, and verify WORKER_STILL_HOLDING_VRAM never fails Task 1,
	// triggers guard eviction + Runtime reclaim (scale to 0) + release settlement, and streams Artifact v2 PUT!
	appStopped.Store(false)
	_ = gate.IsStoppedFresh(context.Background())

	var wg sync.WaitGroup
	wg.Add(1)
	var wInflight *httptest.ResponseRecorder
	go func() {
		defer wg.Done()
		b := `{"jsonrpc":"2.0","id":"s7-inflight","method":"tools/call","params":{"name":"imagesr.upscale","arguments":{"project_id":"prj-s7","source_artifact_id":"art-0000000000000077","scale":4,"request_id":"s7-inflight-1"}}}`
		r := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(b))
		r.Header.Set("X-User-Id", "u1")
		r.Header.Set("X-Organization-Id", "org-1")
		wInflight = httptest.NewRecorder()
		srv.ServeHTTP(wInflight, r)
	}()

	<-upscaleStarted
	_ = gate.IsStoppedFresh(context.Background()) // refresh stopped=false cache (2s TTL)
	appStopped.Store(true)                        // stop immediately (<10ms later)
	close(blockUpscale)
	wg.Wait()

	if wInflight.Code != http.StatusOK || !strings.Contains(wInflight.Body.String(), `"status":"succeeded"`) {
		t.Fatalf("D-S7-6 regression: in-flight task failed on WORKER_STILL_HOLDING_VRAM: %d %s", wInflight.Code, wInflight.Body.String())
	}
	if !guardEvicted.Load() || reclaimCalls.Load() < 1 || workerWarm.Load() || settledReleases.Load() < 1 {
		t.Fatalf("D-S7-6 regression: expected guard eviction, Runtime reclaim to 0, and settled release; got guardEvicted=%v reclaimCalls=%d workerWarm=%v settledReleases=%d",
			guardEvicted.Load(), reclaimCalls.Load(), workerWarm.Load(), settledReleases.Load())
	}
	if body := wInflight.Body.String(); !strings.Contains(body, `"artifact_id":"vfa1_`) || strings.Contains(body, "local_output_path") || strings.Contains(body, "artifact_v2") || strings.Contains(body, "output_artifact_id") {
		t.Fatal("unexpected public SR result")
	}
	if v2UploadedBytes.Load() <= 0 || !strings.Contains(wInflight.Body.String(), `"new_revision_id":"rev-11"`) {
		t.Fatalf("D-S7-5 streaming Artifact v2 upload failed: bytes=%d body=%s", v2UploadedBytes.Load(), wInflight.Body.String())
	}
}

func TestImageSRRunningNonStoppedTaskConvergesReclaimingLeaseToReleased(t *testing.T) {
	for _, firstRespMode := range []string{"http200_reclaiming", "http409_holding_vram"} {
		t.Run(firstRespMode, func(t *testing.T) {
			tmpDir := t.TempDir()
			tokPath := filepath.Join(tmpDir, "sa-token")
			_ = os.WriteFile(tokPath, []byte("eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJpbWFnZS1zciJ9.sig"), 0o600)

			artRoot := filepath.Join(tmpDir, "projects", "image")
			projDir := filepath.Join(artRoot, "prj-s79")
			_ = os.MkdirAll(projDir, 0o755)
			srcBytes := makeTestPNG(16, 16, color.RGBA{R: 50, G: 100, B: 150, A: 255})
			srcSHA := sha256.Sum256(srcBytes)
			_ = os.WriteFile(filepath.Join(projDir, "art-0000000000000099-in.png"), srcBytes, 0o644)
			_ = os.WriteFile(filepath.Join(projDir, "art-0000000000000099.json"), []byte(`{"artifact_id":"art-0000000000000099","project_id":"prj-s79","filename":"in.png","sha256":"`+hex.EncodeToString(srcSHA[:])+`"}`), 0o644)

			var workerWarm atomic.Bool
			var guardEvicted atomic.Bool
			var reclaimPolls atomic.Int32
			var releaseCalls atomic.Int32
			var leaseState atomic.Value
			leaseState.Store("none")

			// App stays RUNNING (stoppedNow == false) for the entire test!
			runtimeSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/gpu-scheduler/leases/acquire":
					leaseState.Store("leased")
					_, _ = w.Write([]byte(`{"lease_id":"lease-s79-1","fencing_token":21,"version":1,"state":"leased","holder_app_id":"image-sr","gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"],"expires_at":"2099-01-01T00:00:00Z"}`))
				case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/bind-target"):
					leaseState.Store("running")
					_, _ = w.Write([]byte(`{"lease_id":"lease-s79-1","fencing_token":21,"version":2,"state":"running","holder_app_id":"image-sr","pod_uid":"pod-s79-1","container_id":"ctr-s79-1","boot_id":"boot-s79","gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"],"expires_at":"2099-01-01T00:00:00Z"}`))
				case r.Method == http.MethodGet && r.URL.Path == "/internal/v1/gpu-scheduler/leases/lease-s79-1":
					st, _ := leaseState.Load().(string)
					_, _ = w.Write([]byte(`{"lease_id":"lease-s79-1","fencing_token":21,"version":3,"state":"` + st + `"}`))
				case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/release"):
					n := releaseCalls.Add(1)
					if n == 1 || workerWarm.Load() {
						leaseState.Store("reclaiming")
						if firstRespMode == "http200_reclaiming" {
							w.WriteHeader(http.StatusOK)
							_, _ = w.Write([]byte(`{"lease_id":"lease-s79-1","fencing_token":21,"version":3,"state":"reclaiming","blocking_reason":"WORKER_STILL_HOLDING_VRAM"}`))
						} else {
							w.WriteHeader(http.StatusConflict)
							_, _ = w.Write([]byte(`{"lease_id":"lease-s79-1","state":"reclaiming","error_code":"WORKER_STILL_HOLDING_VRAM","message":"worker pod still holding GPU VRAM"}`))
						}
						return
					}
					leaseState.Store("released")
					_, _ = w.Write([]byte(`{"lease_id":"lease-s79-1","fencing_token":21,"version":4,"state":"released"}`))
				case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/operator-engine/image-sr/warm":
					raw, _ := io.ReadAll(r.Body)
					var req struct {
						LeaseID string `json:"leaseId"`
					}
					_ = json.Unmarshal(raw, &req)
					if strings.TrimSpace(req.LeaseID) == "" {
						// Empty-lease probe -> app is NOT stopped (LEASE_REQUIRED)!
						w.WriteHeader(http.StatusConflict)
						_, _ = w.Write([]byte(`{"error_code":"LEASE_REQUIRED","message":"valid leaseId required"}`))
						return
					}
					workerWarm.Store(true)
					_, _ = w.Write([]byte(`{"status":"warming","deployment":"image-sr"}`))
				case r.Method == http.MethodPost && r.URL.Path == "/internal/v1/operator-engine/image-sr/reclaim":
					p := reclaimPolls.Add(1)
					if p < 2 {
						// Simulate Pod still Terminating on first poll, settling on second poll.
						_, _ = w.Write([]byte(`{"appId":"image-sr","workerSettled":false,"scaledToZero":false}`))
						return
					}
					workerWarm.Store(false)
					_, _ = w.Write([]byte(`{"appId":"image-sr","workerSettled":true,"scaledToZero":true}`))
				default:
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer runtimeSrv.Close()

			engineSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/health":
					if !workerWarm.Load() {
						w.WriteHeader(http.StatusServiceUnavailable)
						return
					}
					_, _ = w.Write([]byte(`{"status":"healthy","models_loaded":true,"device":"cuda","receipt_store_id":"store-s79","runtime_identity":{"pod_uid":"pod-s79-1","container_id":"ctr-s79-1","boot_id":"boot-s79","supervisor_pid":303,"supervisor_starttime_ticks":5678,"visible_gpu_uuids":["GPU-11111111-2222-3333-4444-555555555555"]}}`))
				case "/v1/upscale":
					var req struct {
						OutputPath string `json:"output_path"`
						Scale      int    `json:"scale"`
					}
					_ = json.NewDecoder(r.Body).Decode(&req)
					outBytes := makeTestPNG(16*req.Scale, 16*req.Scale, color.RGBA{R: 90, G: 190, B: 130, A: 255})
					_ = os.MkdirAll(filepath.Dir(req.OutputPath), 0o755)
					_ = os.WriteFile(req.OutputPath, outBytes, 0o644)
					sum := sha256.Sum256(outBytes)
					// Returns non-nil X-VF-Reclaim-Proof while resident model still holds VRAM.
					w.Header().Set("X-VF-Reclaim-Proof", `{"reclaimed":true,"token_sealed":true,"supervisor_pid":303,"supervisor_starttime_ticks":5678}`)
					_, _ = w.Write([]byte(`{"status":"completed","output_sha256":"` + hex.EncodeToString(sum[:]) + `"}`))
				case "/internal/v1/gpu-guard/reclaim":
					guardEvicted.Store(true)
					_, _ = w.Write([]byte(`{"reclaimed":true,"worker_settled":true,"supervisor_pid":303,"supervisor_starttime_ticks":5678}`))
				}
			}))
			defer engineSrv.Close()

			rt := &operatorcontrol.HTTPRuntimeForwarder{BaseURL: runtimeSrv.URL, AppID: "image-sr", TokenPath: tokPath}
			gate := &operatorcontrol.RuntimeStopGate{Runtime: rt, TTL: 2 * time.Second}
			leases := &operatorcontrol.HTTPSchedulerLeaseClient{
				BaseURL: runtimeSrv.URL, HolderAppID: "image-sr", ConsumerKind: "image-sr",
				TokenPath: tokPath, TTLSeconds: 90, PollInterval: 15 * time.Millisecond, IsStopped: gate.IsStopped,
			}
			projectSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(`{}`)) }))
			defer projectSrv.Close()
			projects := &operatorcontrol.AppProjectClient{ProjectURL: projectSrv.URL, ProjectToken: "test", ArtifactURL: testStation(t, new(atomic.Int64)), ArtifactToken: "art-tok", ArtifactRoot: artRoot}
			srExec := &operatorcontrol.ImageSRExecutor{
				EngineBaseURL: engineSrv.URL, RuntimeToken: "rt-tok",
				StartupWait: 5 * time.Second, HeartbeatTick: 40 * time.Millisecond, PollTick: 15 * time.Millisecond,
				Runtime: rt, Leases: leases, Projects: projects, StopGate: gate,
			}
			srv := operatorcontrol.NewServer(operatorcontrol.ImageSRSpec())
			srv.Runtime = rt
			srv.StopGate = gate
			srv.Leases = leases
			srv.Projects = projects
			srv.Authorize = projects.AuthorizeAndResolveInput
			srv.SRExecutor = srExec

			mcpBody := `{"jsonrpc":"2.0","id":"s79-1","method":"tools/call","params":{"name":"imagesr.upscale","arguments":{"project_id":"prj-s79","source_artifact_id":"art-0000000000000099","scale":2,"request_id":"s79-run-1"}}}`
			req := httptest.NewRequest(http.MethodPost, "/mcp", bytes.NewBufferString(mcpBody))
			req.Header.Set("X-User-Id", "u1")
			req.Header.Set("X-Organization-Id", "org-1")
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, req)

			if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"status":"succeeded"`) {
				t.Fatalf("expected succeeded task in running state, got %d %s", w.Code, w.Body.String())
			}
			if gate.IsStoppedFresh(context.Background()) {
				t.Fatalf("expected app to remain running (stoppedNow == false)")
			}
			if !guardEvicted.Load() || reclaimPolls.Load() < 2 || workerWarm.Load() {
				t.Fatalf("D-S7-9 regression: expected guard eviction + Runtime reclaim settlement to 0 in running state, got guardEvicted=%v reclaimPolls=%d workerWarm=%v",
					guardEvicted.Load(), reclaimPolls.Load(), workerWarm.Load())
			}
			finalState, _ := leaseState.Load().(string)
			if finalState != "released" {
				t.Fatalf("D-S7-9 regression: lease remained in %q instead of converging to \"released\" (releaseCalls=%d)", finalState, releaseCalls.Load())
			}
		})
	}
}

func jsonNumber(n int64) string {
	b, _ := json.Marshal(n)
	return string(b)
}

func testStation(t *testing.T, uploaded *atomic.Int64) string {
	const id = "01900000-0000-7000-8000-000000000001"
	const path = "/v2/artifacts/uploads/" + id
	var mu sync.Mutex
	seen := map[string]bool{}
	var doc map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		rid := r.Header.Get("X-Request-Id")
		if rid == "" || seen[rid] || r.Header.Get("Authorization") != "Bearer art-tok" {
			t.Error("invalid authorization or repeated request")
		}
		seen[rid] = true
		switch r.Method + " " + r.URL.Path {
		case "POST /v2/artifacts/generation-originals":
			var req struct {
				Upload map[string]any
				Output string `json:"output_id"`
			}
			if json.NewDecoder(r.Body).Decode(&req) != nil || req.Output != "0" || req.Upload["source"].(map[string]any)["kind"] != "task_output" {
				t.Error("invalid original")
			}
			doc = req.Upload
			doc["artifact_id"] = id
			doc["version_id"] = id
			doc["store_id"] = id
			doc["organization_id"] = r.Header.Get("X-Organization-Id")
			doc["created_by"] = r.Header.Get("X-User-Id")
			json.NewEncoder(w).Encode(map[string]string{"artifact_id": id, "version_id": id, "upload_id": id, "state": "prepared"})
		case "PUT " + path + "/content":
			b, _ := io.ReadAll(r.Body)
			sum := sha256.Sum256(b)
			if len(b) == 0 || int64(len(b)) != r.ContentLength || hex.EncodeToString(sum[:]) != doc["sha256"] {
				t.Error("invalid media")
			}
			uploaded.Store(int64(len(b)))
		case "POST " + path + "/commit":
			if b, _ := io.ReadAll(r.Body); len(b) != 0 || uploaded.Load() == 0 {
				t.Error("invalid commit")
			}
			json.NewEncoder(w).Encode(doc)
		default:
			t.Errorf("unexpected Station path %s", r.URL.Path)
			w.WriteHeader(404)
		}
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}
