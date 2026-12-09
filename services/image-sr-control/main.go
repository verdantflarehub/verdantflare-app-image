package main

import (
	"os"
	"strings"
	"time"

	"github.com/verdantflarehub/verdantflare-app-image/internal/operatorcontrol"
)

func newImageSRServer() *operatorcontrol.Server {
	spec := operatorcontrol.ImageSRSpec()
	if envID := strings.TrimSpace(os.Getenv("VF_APP_ID")); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	rt := operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	srv.Runtime = rt

	var gate *operatorcontrol.RuntimeStopGate
	if strings.TrimSpace(rt.BaseURL) != "" {
		gate = &operatorcontrol.RuntimeStopGate{Runtime: rt, TTL: 2 * time.Second}
		srv.IsStopped = gate.IsStopped
	}

	leases := operatorcontrol.NewDefaultSchedulerLeaseClient(spec.AppID)
	leases.ConsumerKind = "image-sr"
	if gate != nil {
		leases.IsStopped = gate.IsStopped
	}
	if leases.Configured() {
		srv.Leases = leases
	}

	projects := operatorcontrol.NewAppProjectClientFromEnv(os.Getenv)
	if projects.Configured() {
		srv.Projects = projects
		srv.Authorize = projects.AuthorizeAndResolveInput
	}

	srExec := operatorcontrol.NewImageSRExecutorFromEnv(rt, leases, projects, gate)
	if srExec.Configured() {
		srv.SRExecutor = srExec
	}
	return srv
}

func main() {
	operatorcontrol.RunMain(newImageSRServer())
}
