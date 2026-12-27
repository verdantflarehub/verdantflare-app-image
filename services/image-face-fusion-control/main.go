package main

import (
	"os"

	"github.com/verdantflarehub/verdantflare-app-image/internal/operatorcontrol"
)

func newImageFaceFusionServer() *operatorcontrol.Server {
	spec := operatorcontrol.ImageFaceFusionSpec()
	spec.AppVersion = "0.2.19"
	if envID := os.Getenv("VF_APP_ID"); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	srv.Runtime = operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	return srv
}

func main() {
	operatorcontrol.RunMain(newImageFaceFusionServer())
}
