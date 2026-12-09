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
	srv.Runtime = operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	return srv
}

func main() {
	operatorcontrol.RunMain(newImageMossServer())
}
