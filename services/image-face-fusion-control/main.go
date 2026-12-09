package main

import (
	"log"
	"net/http"
	"os"

	"github.com/verdantflarehub/verdantflare-app-image/internal/operatorcontrol"
)

func newImageFaceFusionServer() *operatorcontrol.Server {
	spec := operatorcontrol.ImageFaceFusionSpec()
	if envID := os.Getenv("VF_APP_ID"); envID != "" {
		spec.AppID = envID
	}
	srv := operatorcontrol.NewServer(spec)
	srv.Runtime = operatorcontrol.NewDefaultRuntimeForwarder(spec.AppID)
	return srv
}

func main() {
	srv := newImageFaceFusionServer()
	addr := os.Getenv("LISTEN_ADDR")
	if addr == "" {
		addr = ":8080"
	}
	log.Printf("%s-control listening on %s", srv.Spec.AppID, addr)
	if err := http.ListenAndServe(addr, srv); err != nil {
		log.Fatal(err)
	}
}
