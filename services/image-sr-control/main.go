package main

import (
	"os"

	"github.com/verdantflarehub/verdantflare-app-image/internal/operatorcontrol"
)

func newImageSRServer() *operatorcontrol.Server {
	spec := operatorcontrol.ImageSRSpec()
	if envID := os.Getenv("VF_APP_ID"); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	srv.Runtime = operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	return srv
}

func main() {
	operatorcontrol.RunMain(newImageSRServer())
}
