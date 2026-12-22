import httpx
import pytest

from dashboard.client import ApiClient, ApiUnavailable


def client_with(handler) -> ApiClient:
    return ApiClient("http://api", transport=httpx.MockTransport(handler))


def test_returns_json_on_200():
    c = client_with(lambda req: httpx.Response(200, json={"total": 3}))
    assert c.stats() == {"total": 3}


def test_passes_query_params():
    seen = {}

    def handler(req):
        seen.update(req.url.params)
        return httpx.Response(200, json=[])

    client_with(handler).decisions(limit=5, decision="REVIEW")
    assert seen == {"limit": "5", "decision": "REVIEW"}


def test_connection_error_raises_unavailable():
    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiUnavailable, match="http://api"):
        client_with(handler).stats()


def test_server_error_raises_unavailable():
    with pytest.raises(ApiUnavailable, match="503"):
        client_with(lambda req: httpx.Response(503, json={"detail": "Model not loaded"})).score({})


def test_format_reasons_and_decision_label():
    from dashboard.formatting import decision_label, format_reasons

    reasons = [{"feature": "amount_to_balance", "value": 0.9945, "impact": 7.46},
               {"feature": "hour", "value": 3.0, "impact": 0.5}]
    assert format_reasons(reasons) == "amount_to_balance=0.99 (+7.46) · hour=3 (+0.50)"
    assert format_reasons([]) == "—"
    assert decision_label("BLOCK") == "⛔ BLOCK"
    assert decision_label("REVIEW") == "⚠️ REVIEW"
    assert decision_label("APPROVE") == "✅ APPROVE"


def test_client_error_raises_unavailable_not_traceback():
    with pytest.raises(ApiUnavailable, match="404"):
        client_with(lambda req: httpx.Response(404, json={"detail": "Not Found"})).drift()
