package operatorcontrol

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	_ "golang.org/x/image/webp"
	"image"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

var chunkLocks [32]sync.Mutex

// Bound peak memory across sessions. A 40 MP 16-bit PNG alone may decode
// to 320 MB. Keep small Image MCP thumbnails independent of large previews.
var largeSourceSlot = make(chan struct{}, 1)
var thumbnailSlots = make(chan struct{}, 5)

const libraryPath = "/api/v1/sources"
const maxUpload = 20 << 20
const blockSize = 192 << 10

var sourceKey = regexp.MustCompile("^[a-zA-Z0-9][a-zA-Z0-9_-]{0,119}$")

// Reserved directory outside the project-ID namespace.
func privateRoot(root, user, org string) string {
	key := sha256.Sum256([]byte(org + "\x00" + user))
	return filepath.Join(root, ".sr-private", hex.EncodeToString(key[:]))
}
func taskMedia(c *AppProjectClient, t TaskRecord) (*AppProjectClient, string) {
	if c == nil || t.AppID != "image-sr" || t.ProjectID != "" || c.ArtifactRoot == "" {
		return c, t.ProjectID
	}
	scoped := *c
	scoped.ArtifactRoot = privateRoot(c.ArtifactRoot, t.UserID, t.OrganizationID)
	return &scoped, "media"
}

func imageRequest(ctx context.Context, user, org, path string, body []byte, limit int64) ([]byte, error) {
	base := strings.TrimRight(os.Getenv("SR_IMAGE_LIBRARY_URL"), "/")
	token := strings.TrimSpace(os.Getenv("SR_IMAGE_LIBRARY_TOKEN"))
	unavailable := &ControlError{Status: 503, Code: "LIBRARY_UNAVAILABLE", Message: "Image MCP unavailable"}
	if base == "" || token == "" || user == "" || org == "" {
		return nil, unavailable
	}
	method := "GET"
	if body != nil {
		method = "POST"
	}
	req, err := http.NewRequestWithContext(ctx, method, base+path, bytes.NewReader(body))
	if err != nil {
		return nil, unavailable
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("X-User-Id", user)
	req.Header.Set("X-Organization-Id", org)
	req.Header.Set("X-Request-Id", newUUIDv7())
	req.Header.Set("Content-Type", "application/json")
	client := http.Client{Timeout: 25 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		return nil, unavailable
	}
	defer resp.Body.Close()
	if resp.StatusCode == 403 || resp.StatusCode == 404 {
		return nil, ErrAssetNotFound
	}
	if resp.StatusCode != 200 {
		return nil, unavailable
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil || int64(len(raw)) > limit {
		return nil, unavailable
	}
	return raw, nil
}

func validImage(raw []byte) (int, int, bool) {
	cfg, format, err := image.DecodeConfig(bytes.NewReader(raw))
	return cfg.Width, cfg.Height, err == nil && (format == "png" || format == "jpeg" || format == "webp") && cfg.Width > 0 && cfg.Height > 0 && cfg.Width <= 40000000/cfg.Height
}

// Only the SR server installs this resolver. Legacy project inputs retain their ACL.
func (c *AppProjectClient) ResolveSR(ctx context.Context, user, org, project, id string, write bool) (*ResolvedInput, error) {
	if project != "" {
		return c.AuthorizeAndResolveInput(ctx, user, org, project, id, write)
	}
	if user == "" || org == "" || c.ArtifactRoot == "" || !sourceKey.MatchString(id) {
		return nil, ErrPermissionDenied
	}
	root := privateRoot(c.ArtifactRoot, user, org)
	path := filepath.Join(root, "media", "sr_inputs", id+".png")
	var raw []byte
	var err error
	switch {
	case strings.HasPrefix(id, "im-") && sourceKey.MatchString(id[3:]):
		raw, err = imageRequest(ctx, user, org, "/artifacts/"+id[3:]+"/content", nil, 48<<20)
		if err != nil {
			return nil, err
		}
	case strings.HasPrefix(id, "up-"):
		raw, err = os.ReadFile(path)
	case strings.HasPrefix(id, "art-"):
		path = filepath.Join(root, "media", id+".json")
		var meta struct{ Filename string }
		data, e := os.ReadFile(path)
		if e != nil || json.Unmarshal(data, &meta) != nil || filepath.Base(meta.Filename) != meta.Filename {
			return nil, ErrAssetNotFound
		}
		path = filepath.Join(root, "media", id+"-"+meta.Filename)
		raw, err = os.ReadFile(path)
	default:
		return nil, ErrAssetNotFound
	}
	if err != nil {
		return nil, ErrAssetNotFound
	}
	w, h, ok := validImage(raw)
	if !ok {
		return nil, ErrAssetNotFound
	}
	digest := sha256HexBytes(raw)
	if strings.HasPrefix(id, "im-") {
		if err = writeFileAtomic(path, raw); err != nil {
			return nil, errSRArchive
		}
	}
	return &ResolvedInput{ArtifactID: id, LocalPath: path, SHA256: digest, Width: w, Height: h}, nil
}

type sourcePreference struct {
	Star bool  `json:"star"`
	Used int64 `json:"used"`
}

type libraryInput struct {
	Action, ID, Name    string
	Star                bool
	Offset, Index, Size int
	Data                []byte
}
type sourceItem struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Date   string `json:"date"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
}

func (s *Server) handleLibrary(w http.ResponseWriter, r *http.Request) {
	user, org := strings.TrimSpace(r.Header.Get("X-User-Id")), strings.TrimSpace(r.Header.Get("X-Organization-Id"))
	if user == "" || org == "" {
		writeErr(w, 401, "UNAUTHENTICATED", "missing identity")
		return
	}
	if s.Projects == nil || s.Projects.ArtifactRoot == "" {
		writeErr(w, 503, "NOT_CONFIGURED", "storage unavailable")
		return
	}
	var q libraryInput
	bad := func() { writeErr(w, 400, "INVALID_ARGUMENT", "invalid image request") }
	if r.Method != "POST" || json.NewDecoder(http.MaxBytesReader(w, r.Body, 320<<10)).Decode(&q) != nil || q.Offset < 0 || q.Offset > 10000000 {
		bad()
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	var slots chan struct{}
	switch q.Action {
	case "preview", "upload":
		slots = largeSourceSlot
	case "thumb":
		if strings.HasPrefix(q.ID, "im-") {
			slots = thumbnailSlots
		} else {
			slots = largeSourceSlot
		}
	}
	if slots != nil {
		select {
		case slots <- struct{}{}:
			defer func() { <-slots }()
		case <-r.Context().Done():
			return
		}
	}
	root := privateRoot(s.Projects.ArtifactRoot, user, org)
	switch q.Action {
	case "preferences":
		prefs := map[string]sourcePreference{}
		entries, _ := os.ReadDir(filepath.Join(root, "preferences"))
		for _, e := range entries {
			id := strings.TrimSuffix(e.Name(), ".json")
			if !sourceKey.MatchString(id) {
				continue
			}
			raw, err := os.ReadFile(filepath.Join(root, "preferences", e.Name()))
			var pref sourcePreference
			if err == nil && json.Unmarshal(raw, &pref) == nil {
				prefs[id] = pref
			}
		}
		writeJSON(w, 200, map[string]any{"preferences": prefs})
	case "star", "used":
		if !sourceKey.MatchString(q.ID) {
			bad()
			return
		}
		path := filepath.Join(root, "preferences", q.ID+".json")
		lock := &chunkLocks[sha256.Sum256([]byte(path))[0]%32]
		lock.Lock()
		defer lock.Unlock()
		var pref sourcePreference
		if raw, err := os.ReadFile(path); err == nil {
			_ = json.Unmarshal(raw, &pref)
		}
		if q.Action == "star" {
			pref.Star = q.Star
		} else {
			pref.Used = time.Now().UnixMilli()
		}
		data, _ := json.Marshal(pref)
		if writeFileAtomic(path, data) != nil {
			writeErr(w, 503, "STORAGE_UNAVAILABLE", "cannot save preferences")
			return
		}
		writeJSON(w, 200, pref)
	case "works":
		body, _ := json.Marshal(map[string]any{"view": "sr-sources", "status": "completed", "limit": 60, "offset": q.Offset})
		raw, err := imageRequest(r.Context(), user, org, "/api/tasks/query", body, 4<<20)
		var v struct {
			Items []json.RawMessage `json:"sr_items"`
			Next  int
			More  bool
		}
		if err == nil {
			err = json.Unmarshal(raw, &v)
		}
		if err == nil && v.Items == nil {
			v.Items, v.Next, v.More, err = legacyWorks(r.Context(), user, org, raw, q.Offset)
		}
		if err != nil || v.Items == nil {
			writeErr(w, 503, "LIBRARY_UNAVAILABLE", "Image MCP unavailable")
			return
		}
		writeJSON(w, 200, map[string]any{"items": v.Items, "next": v.Next, "more": v.More})
	case "uploads":
		entries, err := os.ReadDir(filepath.Join(root, "uploads"))
		if err != nil && !os.IsNotExist(err) {
			writeErr(w, 503, "STORAGE_UNAVAILABLE", "cannot list uploads")
			return
		}
		sort.Slice(entries, func(i, j int) bool { return entries[i].Name() > entries[j].Name() })
		end := min(len(entries), q.Offset+60)
		items := []sourceItem{}
		for i := q.Offset; i < end; i++ {
			data, e := os.ReadFile(filepath.Join(root, "uploads", entries[i].Name()))
			var item sourceItem
			if e == nil && json.Unmarshal(data, &item) == nil {
				items = append(items, item)
			}
		}
		writeJSON(w, 200, map[string]any{"items": items, "more": end < len(entries), "next": end})
	case "upload":
		if s.isStoppedFresh(r.Context()) {
			writeErr(w, 409, "APP_STOPPED", "stopped")
			return
		}
		if q.Size <= 0 || q.Size > maxUpload || q.Index < 0 || q.Index > maxUpload/blockSize || len(q.Data) == 0 || len(q.Data) != min(blockSize, q.Size-q.Index*blockSize) || len(q.Name) > 512 {
			bad()
			return
		}
		if q.Index == 0 {
			q.ID = "up-" + newUUIDv7()
		} else if !strings.HasPrefix(q.ID, "up-") || !stationID.MatchString(q.ID[3:]) {
			bad()
			return
		}
		dir := filepath.Join(root, "pending")
		if os.MkdirAll(dir, 0700) != nil {
			bad()
			return
		}
		path := filepath.Join(dir, q.ID)
		lock := &chunkLocks[sha256.Sum256([]byte(path))[0]%32]
		lock.Lock()
		defer lock.Unlock()
		if q.Index == 0 {
			entries, _ := os.ReadDir(dir)
			for _, e := range entries {
				if strings.HasPrefix(e.Name(), "up-") && stationID.MatchString(e.Name()[3:]) {
					if info, err := e.Info(); err == nil && time.Since(info.ModTime()) > 24*time.Hour {
						_ = os.Remove(filepath.Join(dir, e.Name()))
					}
				}
			}
		}
		flags := os.O_WRONLY | os.O_APPEND
		if q.Index == 0 {
			flags |= os.O_CREATE | os.O_EXCL
		}
		f, err := os.OpenFile(path, flags, 0600)
		if err != nil {
			bad()
			return
		}
		st, err := f.Stat()
		if err != nil || st.Size() != int64(q.Index*blockSize) {
			f.Close()
			bad()
			return
		}
		_, err = f.Write(q.Data)
		closeErr := f.Close()
		if err != nil || closeErr != nil {
			bad()
			return
		}
		if q.Index*blockSize+len(q.Data) < q.Size {
			writeJSON(w, 200, map[string]string{"id": q.ID})
			return
		}
		defer os.Remove(path)
		raw, err := os.ReadFile(path)
		width, height, ok := validImage(raw)
		if err != nil || len(raw) != q.Size || !ok {
			bad()
			return
		}
		if _, _, err = image.Decode(bytes.NewReader(raw)); err != nil {
			bad()
			return
		}
		item := sourceItem{q.ID, filepath.Base(q.Name), time.Now().UTC().Format("2006-01-02"), width, height}
		data, _ := json.Marshal(item)
		if writeFileAtomic(filepath.Join(root, "media", "sr_inputs", q.ID+".png"), raw) != nil || writeFileAtomic(filepath.Join(root, "uploads", q.ID+".json"), data) != nil {
			writeErr(w, 503, "STORAGE_UNAVAILABLE", "upload failed")
			return
		}
		writeJSON(w, 200, item)
	case "thumb", "preview":
		if !sourceKey.MatchString(q.ID) {
			bad()
			return
		}
		var raw []byte
		var err error
		if q.Action == "thumb" && strings.HasPrefix(q.ID, "im-") && sourceKey.MatchString(q.ID[3:]) {
			raw, err = imageRequest(r.Context(), user, org, "/artifacts/"+q.ID[3:]+"/thumbnail?edge=320", nil, 2<<20)
		} else {
			var input *ResolvedInput
			input, err = s.Projects.ResolveSR(r.Context(), user, org, "", q.ID, false)
			if err == nil {
				raw, err = os.ReadFile(input.LocalPath)
			}
		}
		width, height, ok := validImage(raw)
		if err != nil || !ok || (slots == thumbnailSlots && width*height > 1024*1024) {
			writeErr(w, 404, "NOT_FOUND", "image unavailable")
			return
		}
		var preview string
		if q.Action == "thumb" {
			preview = BuildThumbnailDataURL(raw, 240)
		} else {
			preview = BuildPreviewDataURL(raw, 1080)
		}
		writeJSON(w, 200, map[string]any{"url": preview, "width": width, "height": height})
	default:
		bad()
	}
}
