package operatorcontrol

import "net/http"

func removedBudgetField[T any](args map[string]T) string {
	for _, key := range []string{"budget_limit", "budget_unit", "budget_per_call", "price_ceiling", "total_budget", "points", "platform_points", "budget", "quote_id", "approval", "approved", "approval_id", "budget_approved"} {
		if _, ok := args[key]; ok {
			return key
		}
	}
	return ""
}

func rejectControls(w http.ResponseWriter, id any, args map[string]any) bool {
	if key := removedBudgetField(args); key != "" {
		writeMCPToolResult(w, 400, id, map[string]any{"code": "unsupported_parameter", "field": key, "message": "Remove this field and query image.budget."}, true)
		return true
	}
	return false
}
