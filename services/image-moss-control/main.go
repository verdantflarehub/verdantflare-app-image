package main

import (
	"os"

	"github.com/verdantflarehub/verdantflare-app-image/internal/operatorcontrol"
)

func newImageMossServer() *operatorcontrol.Server {
	spec := operatorcontrol.ImageMossSpec()
	if envID := os.Getenv("VF_APP_ID"); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	rt := operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	srv.Runtime = rt
	gate := &operatorcontrol.RuntimeStopGate{Runtime: rt}
	srv.StopGate = gate
	leases := operatorcontrol.NewDefaultSchedulerLeaseClient(spec.AppID)
	leases.ConsumerKind = "moss-image"
	leases.IsStopped = gate.IsStoppedFresh
	projects := operatorcontrol.NewAppProjectClientFromEnv(os.Getenv)
	projects.ArtifactSubdir = "artifacts"
	exec := operatorcontrol.NewImageSRExecutorFromEnv(rt, leases, projects, gate)
	exec.EngineBaseURL = os.Getenv("IMAGE_MOSS_BASE_URL")
	srv.Projects = projects
	srv.SRExecutor = exec
	srv.Authorize = projects.AuthorizeAndResolveInput
	return srv
}

func main() {
	operatorcontrol.RunMain(newImageMossServer())
}
