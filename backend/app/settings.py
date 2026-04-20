"""
Read and validate required configuration from environment variables.

On Cloud Foundry these come from `cf set-env` or service bindings.
Locally you can export them or source a .env before starting the server.
"""

import os
import sys


_REQUIRED_KEYS = [
    "AICORE_AUTH_URL",
    "AICORE_CLIENT_ID",
    "AICORE_CLIENT_SECRET",
    "AICORE_BASE_URL",
    "AICORE_RESOURCE_GROUP",
    "ORCH_DEPLOYMENT_URL",
    "DATA_REPOSITORY_ID",
]


def _read_env() -> dict[str, str]:
    values: dict[str, str] = {}
    missing: list[str] = []
    for key in _REQUIRED_KEYS:
        val = os.getenv(key, "").strip()
        if not val:
            missing.append(key)
        values[key] = val
    if missing:
        print(
            f"[FATAL] Missing required environment variables: {missing}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return values


_env = _read_env()

AICORE_AUTH_URL: str = _env["AICORE_AUTH_URL"]
AICORE_CLIENT_ID: str = _env["AICORE_CLIENT_ID"]
AICORE_CLIENT_SECRET: str = _env["AICORE_CLIENT_SECRET"]
AICORE_BASE_URL: str = _env["AICORE_BASE_URL"]
AICORE_RESOURCE_GROUP: str = _env["AICORE_RESOURCE_GROUP"]
ORCH_DEPLOYMENT_URL: str = _env["ORCH_DEPLOYMENT_URL"]
DATA_REPOSITORY_ID: str = _env["DATA_REPOSITORY_ID"]

MODEL_NAME: str = os.getenv("MODEL_NAME", "anthropic--claude-4.5-sonnet")
TOKEN_TIMEOUT_SECONDS: int = 30
HTTP_TIMEOUT_SECONDS: int = 45
TOKEN_REFRESH_BUFFER_SECONDS: int = 60
