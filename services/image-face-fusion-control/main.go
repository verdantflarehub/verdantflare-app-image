package main

import (
	"os"

	"github.com/verdantflarehub/verdantflare-app-image/internal/operatorcontrol"
)

func newImageFaceFusionServer() *operatorcontrol.Server {
	spec := operatorcontrol.ImageFaceFusionSpec()
	if envID := os.Getenv("VF_APP_ID"); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	srv.Projects = operatorcontrol.NewAppProjectClientFromEnv(os.Getenv)
	srv.Runtime = operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	return srv
}

func main() {
	operatorcontrol.RunMain(newImageFaceFusionServer())
}
