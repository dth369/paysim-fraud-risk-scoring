"""Thin HTTP client for the scoring API; every failure becomes ApiUnavailable."""
import httpx


class ApiUnavailable(Exception):
    pass


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 10, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def _call(self, method: str, path: str, **kwargs):
        try:
            r = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise ApiUnavailable(f"Không kết nối được API tại {self.base_url}: {e}") from e
        if r.status_code >= 400:
            raise ApiUnavailable(f"API {self.base_url}{path} trả lỗi {r.status_code}: {r.text[:200]}")
        return r.json()

    def health(self) -> dict:
        return self._call("GET", "/health")

    def stats(self) -> dict:
        return self._call("GET", "/stats")

    def decisions(self, limit: int = 100, decision: str | None = None) -> list[dict]:
        params = {"limit": limit} | ({"decision": decision} if decision else {})
        return self._call("GET", "/decisions", params=params)

    def drift(self) -> dict:
        return self._call("GET", "/drift")

    def score(self, tx: dict) -> dict:
        return self._call("POST", "/score", json=tx)
