"""Reject retired request fields without importing the quotation providers."""

LIMITS = ("budget_limit", "budget_unit", "price_ceiling", "budget_per_call", "total_budget",
          "points", "platform_points")


def obsolete(args):
    field = next((key for key in LIMITS if key in args), None)
    if field:
        return {"code": "unsupported_parameter", "field": field, "retryable": False,
                "message": "Remove this field. For an estimate, use image.budget."}


def check_pending(params, stored):
    """Check both copies before first submission. Recovery keeps the original order."""
    if obsolete(params) or obsolete(stored):
        raise ValueError("unsupported_parameter")
