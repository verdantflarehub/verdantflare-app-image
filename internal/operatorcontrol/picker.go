package operatorcontrol

import (
	_ "embed"
	"strings"
)

//go:embed picker.js
var pickerJS string

//go:embed picker.css
var pickerCSS string

//go:embed picker.html
var pickerHTML string

//go:embed source.html
var sourceHTML string

type dashboardModel struct {
	Moss, SR                bool
	Source, Picker, JS, CSS string
}

func dashboardData(id string) dashboardModel {
	clean := func(s string) string { return strings.ReplaceAll(s, "\r\n", "\n") }
	return dashboardModel{id == "image-moss", id == "image-sr", clean(sourceHTML), clean(pickerHTML), clean(pickerJS), clean(pickerCSS)}
}
