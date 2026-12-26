package operatorcontrol

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"sync"
)

type libraryOutput struct {
	Artifact      string `json:"artifact_id"`
	MediaType     string `json:"media_type"`
	Filename      string
	Width, Height int
}

type libraryTask struct {
	ID                           string `json:"task_id"`
	Created                      string `json:"created_at"`
	Artifact                     string `json:"artifact_id"`
	Count                        int    `json:"received_count"`
	Title, Model, Engine, Status string
	Media                        libraryOutput
	Outputs                      []libraryOutput
	Params                       struct{ Prompt string } `json:"request_params"`
}

// Image MCP 0.3.16 pages tasks, not images. Only use the visible primary
// summary for a single output. Expand groups via the same scoped reader.
func legacyWorks(ctx context.Context, user, org string, raw []byte, offset int) ([]json.RawMessage, int, bool, error) {
	var page struct {
		Tasks  []libraryTask
		Offset int
		More   bool `json:"has_more"`
	}
	invalid := errors.New("invalid Image MCP task page")
	if json.Unmarshal(raw, &page) != nil || page.Tasks == nil || len(page.Tasks) > 60 || page.Offset != offset || (page.More && len(page.Tasks) == 0) {
		return nil, 0, false, invalid
	}
	var group sync.WaitGroup
	slots := make(chan struct{}, 4)
	failures := make([]error, len(page.Tasks))
	for i := range page.Tasks {
		task := &page.Tasks[i]
		task.Outputs = nil
		if task.Status != "completed" || task.Count <= 0 || !sourceKey.MatchString(task.ID) {
			continue
		}
		if task.Count == 1 && task.Artifact != "" && task.Media.MediaType != "" {
			task.Media.Artifact = task.Artifact
			task.Outputs = []libraryOutput{task.Media}
			continue
		}
		slots <- struct{}{}
		group.Add(1)
		go func(i int, t *libraryTask) {
			defer group.Done()
			defer func() { <-slots }()
			data, err := imageRequest(ctx, user, org, "/api/tasks/"+t.ID, nil, 2<<20)
			if errors.Is(err, ErrAssetNotFound) {
				return
			}
			var detail libraryTask
			if err != nil || json.Unmarshal(data, &detail) != nil || detail.ID != t.ID || detail.Status != "completed" {
				failures[i] = invalid
				return
			}
			t.Outputs = detail.Outputs
		}(i, task)
	}
	group.Wait()
	items := []json.RawMessage{}
	for i, t := range page.Tasks {
		if failures[i] != nil {
			return nil, 0, false, failures[i]
		}
		if t.Model == "" {
			t.Model = t.Engine
		}
		for _, out := range t.Outputs {
			if !sourceKey.MatchString(out.Artifact) || !strings.HasPrefix(out.MediaType, "image/") {
				continue
			}
			title := t.Title
			if title == "" {
				title = out.Filename
			}
			item, err := json.Marshal(map[string]any{"id": "im-" + out.Artifact, "name": title, "date": strings.SplitN(t.Created, "T", 2)[0], "model": t.Model, "prompt": t.Params.Prompt, "filename": out.Filename, "width": out.Width, "height": out.Height})
			if err != nil {
				return nil, 0, false, err
			}
			items = append(items, item)
		}
	}
	return items, offset + len(page.Tasks), page.More, nil
}
