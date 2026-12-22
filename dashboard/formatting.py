"""Text helpers for the dashboard (kept out of app.py so they can be tested)."""

_LABELS = {"BLOCK": "⛔ BLOCK", "REVIEW": "⚠️ REVIEW", "APPROVE": "✅ APPROVE"}


def decision_label(decision: str) -> str:
    """Status never by color alone: icon + word."""
    return _LABELS.get(decision, decision)


def _num(x: float) -> str:
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.2f}"


def format_reasons(reasons: list[dict]) -> str:
    if not reasons:
        return "—"
    return " · ".join(f"{r['feature']}={_num(r['value'])} ({r['impact']:+.2f})" for r in reasons)
