package operatorcontrol

import (
	"bytes"
	"encoding/json"
	"image"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func TestSRLibraryIsolation(t *testing.T) {
	s := NewServer(ImageSRSpec())
	s.StudioToken = newUUIDv7()
	c := &AppProjectClient{ArtifactRoot: t.TempDir()}
	s.Projects = c
	s.Authorize = c.ResolveSR
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 17, 13))); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	do := func(user, method, path string, payload any, code int) map[string]any {
		t.Helper()
		data, _ := json.Marshal(payload)
		req := httptest.NewRequest(method, path, bytes.NewReader(data))
		req.Header.Set("Authorization", "Bearer "+s.StudioToken)
		req.Header.Set("X-User-Id", user)
		req.Header.Set("X-Organization-Id", "org")
		req.Header.Set("X-Project-Id", "ambient")
		w := httptest.NewRecorder()
		s.ServeHTTP(w, req)
		if w.Code != code {
			t.Fatalf("%s expected %d got %d: %.200s", path, code, w.Code, w.Body.String())
		}
		var result map[string]any
		if err := json.Unmarshal(w.Body.Bytes(), &result); err != nil {
			t.Fatal(err)
		}
		return result
	}
	untrusted := httptest.NewRecorder()
	s.ServeHTTP(untrusted, httptest.NewRequest("POST", libraryPath, nil))
	if untrusted.Code != 403 {
		t.Fatal("missing bearer accepted")
	}
	do("", "POST", libraryPath, libraryInput{Action: "uploads"}, 401)
	do("a", "POST", libraryPath, libraryInput{Action: "upload", Data: []byte("bad"), Size: 3}, 400)
	block := append(append([]byte{}, raw...), make([]byte, blockSize-len(raw))...)
	start := do("chunks", "POST", libraryPath, libraryInput{Action: "upload", Data: block, Size: blockSize + 1}, 200)
	final := libraryInput{ID: start["id"].(string), Index: 1, Action: "upload", Data: []byte{0}, Size: blockSize + 1, Name: "multi.png"}
	do("other", "POST", libraryPath, final, 400)
	do("chunks", "POST", libraryPath, final, 200)
	do("chunks", "POST", libraryPath, final, 400)
	first := do("a", "POST", libraryPath, libraryInput{Action: "upload", Data: raw, Size: len(raw), Name: "source.png"}, 200)
	id := first["id"].(string)
	if !strings.HasPrefix(id, "up-") {
		t.Fatal(id)
	}
	for _, user := range []string{"a", "b"} {
		list := do(user, "POST", libraryPath, libraryInput{Action: "uploads"}, 200)
		if (len(list["items"].([]any)) == 1) != (user == "a") {
			t.Fatal(list)
		}
	}
	do("b", "POST", libraryPath, libraryInput{Action: "preview", ID: id}, 404)
	do("a", "POST", libraryPath, libraryInput{Action: "star", ID: id, Star: true}, 200)
	if len(do("b", "POST", libraryPath, libraryInput{Action: "preferences"}, 200)["preferences"].(map[string]any)) != 0 {
		t.Fatal("preferences leaked")
	}
	if len(do("a", "POST", libraryPath, libraryInput{Action: "preferences"}, 200)["preferences"].(map[string]any)) != 1 {
		t.Fatal("missing preference")
	}
	if _, err := c.ResolveSR(t.Context(), "a", "org2", "", id, false); err == nil {
		t.Fatal("cross-org access")
	}
	if do("a", "POST", libraryPath, libraryInput{Action: "preview", ID: id}, 200)["width"] != float64(17) {
		t.Fatal("width")
	}
	task := do("a", "POST", "/api/v1/tasks", map[string]any{"sourceArtifactId": id, "params": map[string]any{"scale": 4}}, 201)
	if task["projectId"] != "" || task["sourceArtifactId"] != id {
		t.Fatal(task)
	}
	path := "/api/v1/tasks/" + task["taskId"].(string)
	do("b", "GET", path, nil, 404)
	if len(do("b", "GET", "/api/v1/tasks", nil, 200)["items"].([]any)) != 0 {
		t.Fatal("cross-user task list")
	}
	if do("a", "GET", path, nil, 200)["inputPreviewUrl"] == nil {
		t.Fatal("no preview")
	}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-User-Id") != "a" || r.Header.Get("X-Organization-Id") != "org" || r.Header.Get("X-Project-Id") != "" {
			w.WriteHeader(403)
			return
		}
		switch r.URL.Path {
		case "/api/tasks/query":
			writeJSON(w, 200, map[string]any{"sr_items": []map[string]string{{"id": "im-art-1"}}, "next": 1})
		case "/artifacts/art-1/content", "/artifacts/art-1/thumbnail":
			w.Write(raw)
		default:
			w.WriteHeader(404)
		}
	}))
	defer upstream.Close()
	t.Setenv("SR_IMAGE_LIBRARY_URL", upstream.URL)
	t.Setenv("SR_IMAGE_LIBRARY_TOKEN", "test")
	do("a", "POST", libraryPath, libraryInput{Action: "works"}, 200)
	do("a", "POST", libraryPath, libraryInput{Action: "thumb", ID: "im-art-1"}, 200)
	do("a", "POST", libraryPath, libraryInput{Action: "preview", ID: "im-art-1"}, 200)
	do("a", "POST", "/api/v1/tasks", map[string]any{"sourceArtifactId": "im-art-1"}, 201)
	do("b", "POST", libraryPath, libraryInput{Action: "preview", ID: "im-art-1"}, 404)
}

func TestSRArchiveWithoutProject(t *testing.T) {
	c := &AppProjectClient{ArtifactRoot: t.TempDir(), ArtifactToken: newUUIDv7()}
	s := NewServer(ImageSRSpec())
	s.Projects = c
	s.SRExecutor = &ImageSRExecutor{Projects: c}
	s.Authorize = c.ResolveSR
	r := TaskRecord{AppID: "image-sr", TaskID: "sr-private-1", UserID: newUUIDv7(), OrganizationID: newUUIDv7(), SourceArtifactID: "up-" + newUUIDv7(), Status: "archive_pending"}
	media, scope := taskMedia(c, r)
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 8, 8))); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	if err := writeFileAtomic(filepath.Join(media.ArtifactRoot, scope, "sr_inputs", r.SourceArtifactID+".png"), raw); err != nil {
		t.Fatal(err)
	}
	result, err := media.SaveOutputArtifact(t.Context(), r.UserID, r.OrganizationID, scope, "", r.TaskID, raw, nil)
	if err != nil {
		t.Fatal(err)
	}
	r.Result = result
	r.OutputArtifactID = result["output_artifact_id"].(string)
	r.Archive = &srArchive{WriteID: newUUIDv7(), SHA: sha256HexBytes(raw), SourceSHA: sha256HexBytes(raw), Size: int64(len(raw))}
	s.tasks = []TaskRecord{r}
	id := newUUIDv7()
	station := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Header.Get("X-User-Id") != r.UserID || req.Header.Get("X-Organization-Id") != r.OrganizationID {
			t.Error("wrong principal")
			w.WriteHeader(403)
			return
		}
		switch {
		case strings.HasSuffix(req.URL.Path, "generation-originals"):
			var payload struct {
				Upload struct{ Source map[string]string }
			}
			if json.NewDecoder(req.Body).Decode(&payload) != nil || payload.Upload.Source["kind"] != "task_output" {
				t.Error("missing task output")
			}
			if _, ok := payload.Upload.Source["project_id"]; ok {
				t.Error("unexpected project")
			}
			writeJSON(w, 200, map[string]string{"state": "prepared", "artifact_id": id, "upload_id": id, "version_id": id})
		case req.Method == "PUT":
			body, e := io.ReadAll(req.Body)
			if e != nil || !bytes.Equal(raw, body) {
				t.Error("output bytes differ")
			}
		default:
			writeJSON(w, 200, map[string]any{"artifact_id": id, "version_id": id, "store_id": id, "mime": "image/png", "size": len(raw), "sha256": r.Archive.SHA, "organization_id": r.OrganizationID, "created_by": r.UserID, "source": map[string]string{"kind": "task_output", "service_id": "image", "run_id": r.TaskID, "task_id": r.Archive.WriteID}})
		}
	}))
	defer station.Close()
	c.ArtifactURL = station.URL
	done, err := s.finishSRArchive(t.Context(), r, false)
	if err != nil || done.Status != "succeeded" {
		t.Fatal(done.Status, err)
	}
	s.populateTaskPreviews(&done)
	if done.InputPreviewURL == "" || done.OutputPreviewURL == "" {
		t.Fatal("comparison unavailable")
	}
}

func TestOnlyImageSROwnsBreadcrumb(t *testing.T) {
	for _, spec := range []OperatorSpec{ImageSRSpec(), ImageMossSpec(), ImageFaceFusionSpec()} {
		bundle, err := NewServer(spec).StudioBundle()
		if err != nil {
			t.Fatal(err)
		}
		var d StudioDashboardDeclarationSpec
		if err := json.Unmarshal(bundle.DeclarationJSON, &d); err != nil || d.Dashboard.OwnsBreadcrumb != (spec.AppID == "image-sr") {
			t.Fatalf("%s: wrong breadcrumb ownership, decode error %v", spec.AppID, err)
		}
	}
}

func TestLegacyWorks(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-User-Id") != "u" || r.Header.Get("X-Organization-Id") != "o" || r.Header.Get("Authorization") != "Bearer credential" {
			t.Error("scope")
			w.WriteHeader(403)
			return
		}
		switch r.URL.Path {
		case "/api/tasks/b":
			io.WriteString(w, `{"task_id":"b","status":"completed","outputs":[{"artifact_id":"2","media_type":"image/jpeg"},{"artifact_id":"3","media_type":"image/webp"},{"artifact_id":"4","media_type":"video/mp4"}]}`)
		case "/api/tasks/d":
			w.WriteHeader(403)
		default:
			t.Error("unexpected detail")
			w.WriteHeader(404)
		}
	}))
	defer srv.Close()
	t.Setenv("SR_IMAGE_LIBRARY_URL", srv.URL)
	t.Setenv("SR_IMAGE_LIBRARY_TOKEN", "credential")
	page := []byte(`{"offset":60,"has_more":true,"tasks":[{"task_id":"a","status":"completed","received_count":1,"artifact_id":"1","media":{"width":20,"height":20,"media_type":"image/png"},"request_params":{"secret":"never"}},{"task_id":"b","status":"completed","received_count":2},{"task_id":"c","status":"completed","received_count":0,"artifact_id":"hidden"},{"task_id":"d","status":"completed","received_count":2}]}`)
	items, next, more, err := legacyWorks(t.Context(), "u", "o", page, 60)
	if err != nil || next != 64 || !more || len(items) != 3 {
		t.Fatalf("%v %d %v %d", err, next, more, len(items))
	}
	for i, id := range []string{"im-1", "im-2", "im-3"} {
		if !strings.Contains(string(items[i]), id) || strings.Contains(string(items[i]), "never") {
			t.Error("unexpected output")
		}
	}
	if _, _, _, err = legacyWorks(t.Context(), "u", "o", page, 0); err == nil {
		t.Error("offset mismatch")
	}
}
