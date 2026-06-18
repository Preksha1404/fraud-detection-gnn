import os
from typing import Any, Optional

import httpx

FASTAPI_URL = os.environ.get("FASTAPI_URL", "http://127.0.0.1:8000")
TIMEOUT = 30.0


class ApiError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def _request(method: str, path: str, **kwargs) -> Any:
    url = f"{FASTAPI_URL.rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=TIMEOUT) as client:
            response = client.request(method, url, **kwargs)
            response.raise_for_status()
            if response.content:
                return response.json()
            return None
    except httpx.ConnectError as exc:
        raise ApiError(f"Cannot connect to FastAPI at {FASTAPI_URL}") from exc
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text
        try:
            detail = exc.response.json().get("detail", detail)
        except Exception:
            pass
        raise ApiError(str(detail), exc.response.status_code) from exc


def get_status() -> dict:
    return _request("GET", "/api/status")


def get_pipeline_results(since: Optional[float] = None) -> list:
    params = {"since": since} if since is not None else None
    return _request("GET", "/api/pipeline-results", params=params)


def update_settings(
    risk_threshold: Optional[float] = None,
    stream_active: Optional[bool] = None,
    stream_speed_seconds: Optional[float] = None,
    groq_api_key: Optional[str] = None,
) -> dict:
    payload = {}
    if risk_threshold is not None:
        payload["risk_threshold"] = risk_threshold
    if stream_active is not None:
        payload["stream_active"] = stream_active
    if stream_speed_seconds is not None:
        payload["stream_speed_seconds"] = stream_speed_seconds
    if groq_api_key is not None:
        payload["groq_api_key"] = groq_api_key
    return _request("POST", "/api/settings", json=payload)


def evaluate_transaction(payload: dict) -> dict:
    return _request("POST", "/api/evaluate", json=payload)
