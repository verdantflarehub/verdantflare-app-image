package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type mossRuntime struct{ warm, reclaimed bool }

func (r *mossRuntime) Forward(_ context.Context, _, path string, b []byte) (int, []byte, error) {
	if path == "reclaim" {
		r.reclaimed = true
	} else if bytes.Contains(b, []byte("leaseId")) {
		r.warm = true
	}
	return 200, []byte("{}"), nil
}
func TestMossExecution(t *testing.T) {
	for _, scenario := range []string{"create", "edit", "mismatch", "stopped", "busy", "bind-failed", "dual-card-pinned", "topology-unsatisfiable"} {
		t.Run(scenario, func(t *testing.T) {
			root := t.TempDir()
			os.Mkdir(filepath.Join(root, ".moss-output"), 0700)
			token := filepath.Join(root, "token")
			if err := os.WriteFile(token, []byte("test"), 0600); err != nil {
				t.Fatal(err)
			}
			var pic bytes.Buffer
			png.Encode(&pic, image.NewRGBA(image.Rect(0, 0, 4, 4)))
			rt := &mossRuntime{}
			bound, released, generated := false, false, 0
			worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				lease := SchedulerLeaseDetail{LeaseID: "lease", FencingToken: 42, State: "leased", ExpiresAt: "2099-01-01T00:00:00Z"}
				if scenario == "dual-card-pinned" {
					lease.GPUUUID = "gpu-0"
					lease.GPUUUIDs = []string{"gpu-0"}
				} else if scenario == "topology-unsatisfiable" {
					lease.GPUUUID = "gpu-missing"
					lease.GPUUUIDs = []string{"gpu-missing"}
				}
				switch filepath.Base(r.URL.Path) {
				case "health":
					if !rt.warm {
						w.WriteHeader(503)
						return
					}
					if scenario == "dual-card-pinned" || scenario == "topology-unsatisfiable" {
						fmt.Fprint(w, `{"status":"healthy","runtime_identity":{"pod_uid":"p","container_id":"c","boot_id":"b","visible_gpu_uuids":["gpu-0","gpu-1"]}}`)
						return
					}
					fmt.Fprint(w, `{"status":"healthy","runtime_identity":{"pod_uid":"p","container_id":"c","boot_id":"b","visible_gpu_uuids":["gpu"]}}`)
				case "acquire":
					var req map[string]any
					json.NewDecoder(r.Body).Decode(&req)
					if req["consumer_kind"] != "moss-image" || req["stage_id"] != "generate" || req["k8s_slots_required"] != float64(1) {
						t.Error("invalid lease request")
					}
					if scenario == "busy" {
						lease.State = "rejected"
					}
					json.NewEncoder(w).Encode(lease)
				case "bind-target":
					var bindReq map[string]any
					json.NewDecoder(r.Body).Decode(&bindReq)
					if scenario == "dual-card-pinned" {
						actual, _ := bindReq["actual_gpu_uuids"].([]any)
						if len(actual) != 1 || actual[0] != "gpu-0" {
							t.Errorf("expected actual_gpu_uuids=[gpu-0], got %+v", bindReq["actual_gpu_uuids"])
						}
					}
					if scenario == "bind-failed" {
						w.WriteHeader(409)
						return
					}
					bound = true
					json.NewEncoder(w).Encode(lease)
				case "release":
					released = true
					lease.State = "released"
					json.NewEncoder(w).Encode(lease)
				case "reclaim":
					fmt.Fprint(w, `{"worker_settled":true}`)
				case "generate":
					generated++
					if !bound || r.Header.Get("X-VF-GPU-Stage-ID") != "generate" {
						t.Error("missing grant")
					}
					if scenario == "dual-card-pinned" && r.Header.Get("X-VF-GPU-UUID") != "gpu-0" {
						t.Errorf("expected X-VF-GPU-UUID=gpu-0, got %q", r.Header.Get("X-VF-GPU-UUID"))
					}
					var payload map[string]any
					json.NewDecoder(r.Body).Decode(&payload)
					out := map[string]any{"image_base64": pic.Bytes()}
					if scenario != "create" && scenario != "dual-card-pinned" {
						if payload["edit"] != true || payload["reference_images_base64"] == nil {
							t.Error("missing reference")
						}
						hash := fmt.Sprintf("%x", sha256.Sum256(pic.Bytes()))
						if scenario == "mismatch" {
							hash = "wrong"
						}
						out["prompt_mode"] = "edit"
						out["execution"] = map[string]any{"mode": "edit", "workflow_sha256": strings.Repeat("a", 64), "conditioning_mode": "moss_edit_reference_latents", "references": []any{map[string]any{"input_sha256": hash}}}
					}
					json.NewEncoder(w).Encode(out)
				default:
					t.Errorf("unexpected path %s", r.URL.Path)
				}
			}))
			defer worker.Close()
			c := &AppProjectClient{ArtifactRoot: root, ProjectURL: worker.URL, ProjectToken: "test",
				ArtifactURL: worker.URL, ArtifactToken: "test"}
			leases := &HTTPSchedulerLeaseClient{BaseURL: worker.URL, TokenPath: token, HolderAppID: "image-moss", ConsumerKind: "moss-image"}
			e := NewImageSRExecutorFromEnv(rt, leases, c, nil)
			e.EngineBaseURL = worker.URL
			e.PollTick = time.Millisecond
			e.StartupWait = time.Second
			srv := NewServer(ImageMossSpec())
			srv.SRExecutor = e
			srv.IsStoppedFresh = func(context.Context) bool { return scenario == "stopped" && bound }
			src := filepath.Join(root, "src.png")
			os.WriteFile(src, pic.Bytes(), 0600)
			srv.Authorize = func(context.Context, string, string, string, string, bool) (*ResolvedInput, error) {
				return &ResolvedInput{ArtifactID: "ref", LocalPath: src}, nil
			}
			params := map[string]any{"prompt": "fixture"}
			if scenario == "edit" || scenario == "mismatch" {
				params["moss_mode"] = "edit"
				params["source_artifact_id"] = "ref"
			}
			submit := func() (TaskRecord, bool, error) {
				return srv.submitTask(context.Background(), "mcp", "u", "org", "project", "idem", params)
			}
			rec, _, _ := submit()
			if scenario == "create" || scenario == "edit" || scenario == "dual-card-pinned" {
				if rec.Status != "succeeded" {
					t.Fatalf("%+v", rec)
				}
				if _, err := os.Stat(filepath.Join(root, ".moss-output", "project", rec.Result["artifact_id"].(string)+".json")); err != nil {
					t.Fatal(err)
				}
				next, replay, err := submit()
				if err != nil || !replay || next.TaskID != rec.TaskID || generated != 1 {
					t.Fatal("replay")
				}
			} else if rec.Status != "failed" || (scenario == "mismatch" && rec.ErrorCode != "EXECUTION_MODE_MISMATCH") || (scenario == "topology-unsatisfiable" && (rec.ErrorCode != "TOPOLOGY_UNSATISFIABLE" || bound)) || (scenario != "mismatch" && generated != 0) {
				t.Fatalf("%+v", rec)
			}
			if scenario != "busy" && (!released || !rt.reclaimed) {
				t.Error("lease or runtime not reclaimed")
			}
		})
	}
}

func TestMossOutputGalleryThumbnailsDetailPreviewAndPayloadCap(t *testing.T) {
	root := t.TempDir()
	projDir := filepath.Join(root, ".moss-output", "proj-gallery")
	if err := os.MkdirAll(projDir, 0o755); err != nil {
		t.Fatal(err)
	}
	var pic bytes.Buffer
	img := image.NewRGBA(image.Rect(0, 0, 1024, 1024))
	if err := png.Encode(&pic, img); err != nil {
		t.Fatal(err)
	}
	artID := "art-f0515dc76334a84c"
	fname := "moss-image-moss-20261213073758-0015.png"
	if err := os.WriteFile(filepath.Join(projDir, artID+"-"+fname), pic.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(projDir, artID+".json"), []byte(`{"artifact_id":"`+artID+`","project_id":"proj-gallery","filename":"`+fname+`"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	srv := NewServer(ImageMossSpec())
	srv.Projects = &AppProjectClient{ArtifactRoot: root, ArtifactSubdir: "artifacts"}
	srv.tasks = append(srv.tasks, TaskRecord{
		TaskID:         "image-moss-20261213073758-0015",
		AppID:          "image-moss",
		Source:         "mcp",
		UserID:         "u1",
		OrganizationID: "org-1",
		ProjectID:      "proj-gallery",
		Status:         "succeeded",
		Params:         map[string]any{"prompt": "山海寻踪东方奇幻电影海报", "moss_mode": "edit", "source_artifact_id": artID, "width": 1024, "height": 1024},
		Result:         map[string]any{"artifact_id": artID, "output_artifact_id": artID, "width": 1024, "height": 1024},
		CreatedAt:      "2026-12-13T07:37:58Z",
		UpdatedAt:      "2026-12-13T07:38:20Z",
	})

	// 1. GET /api/v1/tasks populates compact JPEG thumbnail from .moss-output even without local_output_path
	reqList := httptest.NewRequest(http.MethodGet, "/api/v1/tasks", nil)
	reqList.Header.Set("X-User-Id", "u1")
	reqList.Header.Set("X-Organization-Id", "org-1")
	wList := httptest.NewRecorder()
	srv.ServeHTTP(wList, reqList)
	if wList.Code != http.StatusOK {
		t.Fatalf("list tasks failed: %d %s", wList.Code, wList.Body.String())
	}
	var listResp struct {
		Items []TaskRecord `json:"items"`
	}
	if err := json.Unmarshal(wList.Body.Bytes(), &listResp); err != nil || len(listResp.Items) != 1 {
		t.Fatalf("decode list failed: %v items=%d", err, len(listResp.Items))
	}
	if !strings.HasPrefix(listResp.Items[0].OutputPreviewURL, "data:image/jpeg;base64,") {
		t.Fatalf("expected compact JPEG thumbnail in list response, got %q", listResp.Items[0].OutputPreviewURL)
	}

	// 2. GET /api/v1/tasks/:taskId populates full preview from .moss-output
	reqDetail := httptest.NewRequest(http.MethodGet, "/api/v1/tasks/image-moss-20261213073758-0015", nil)
	reqDetail.Header.Set("X-User-Id", "u1")
	reqDetail.Header.Set("X-Organization-Id", "org-1")
	wDetail := httptest.NewRecorder()
	srv.ServeHTTP(wDetail, reqDetail)
	if wDetail.Code != http.StatusOK {
		t.Fatalf("get task detail failed: %d %s", wDetail.Code, wDetail.Body.String())
	}
	var detailRec TaskRecord
	if err := json.Unmarshal(wDetail.Body.Bytes(), &detailRec); err != nil {
		t.Fatalf("decode detail failed: %v", err)
	}
	if !strings.HasPrefix(detailRec.OutputPreviewURL, "data:image/") {
		t.Fatalf("expected non-empty outputPreviewUrl in detail response, got %q", detailRec.OutputPreviewURL)
	}
	if len(detailRec.ReferencePreviews) != 1 || detailRec.ReferencePreviews[0].ArtifactID != artID || !strings.HasPrefix(detailRec.ReferencePreviews[0].PreviewURL, "data:image/jpeg;base64,") {
		t.Fatalf("expected referencePreviews thumbnail for input base image, got %+v", detailRec.ReferencePreviews)
	}

	// 3. AuthorizeAndResolveInput also resolves .moss-output artifacts for Edit Image / Multi-Reference
	resolved, err := srv.Projects.AuthorizeAndResolveInput(context.Background(), "u1", "org-1", "proj-gallery", artID, false)
	if err != nil || resolved == nil || resolved.LocalPath == "" {
		t.Fatalf("expected AuthorizeAndResolveInput to resolve .moss-output artifact %s, err=%v", artID, err)
	}

	// 4. Dashboard HTML exposes 3 independent pages (我的作品 / 创建与编辑 / 引擎监控) and 1K/2K + custom resolution selector
	wHTML := httptest.NewRecorder()
	srv.ServeHTTP(wHTML, httptest.NewRequest(http.MethodGet, "/", nil))
	htmlStr := wHTML.Body.String()
	for _, want := range []string{"gallery-card", "我的作品", "创建与编辑", "创建图像", "编辑图像", "引擎监控", "已出图", "1K 标准", "2K 高清", "resPopover", "IS_MOSS = APP_ID === 'image-moss'"} {
		if !strings.Contains(htmlStr, want) {
			t.Fatalf("moss dashboard html missing %q", want)
		}
	}

	// 5. resolveMossWidthHeight maps 1K/2K presets and explicit custom width/height
	if w, h, ok := resolveMossWidthHeight(map[string]any{"aspect_ratio": "16:9", "resolution": "2k"}); !ok || w != 1792 || h != 1024 {
		t.Fatalf("expected 16:9 2k -> 1792x1024, got %dx%d ok=%v", w, h, ok)
	}
	if w, h, ok := resolveMossWidthHeight(map[string]any{"aspect_ratio": "3:4", "resolution": "1k"}); !ok || w != 864 || h != 1152 {
		t.Fatalf("expected 3:4 1k -> 864x1152, got %dx%d ok=%v", w, h, ok)
	}
	if w, h, ok := resolveMossWidthHeight(map[string]any{"width": 1536, "height": 1024, "aspect_ratio": "1:1", "resolution": "1k"}); !ok || w != 1536 || h != 1024 {
		t.Fatalf("expected explicit width/height override 1536x1024, got %dx%d ok=%v", w, h, ok)
	}
}
