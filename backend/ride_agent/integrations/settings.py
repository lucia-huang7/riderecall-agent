"""Validated provider configuration, independent of user-access credentials."""

import ipaddress
import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit


@dataclass(frozen=True)
class ModelSettings:
    mode: str
    model: str
    api_key: str = field(default="", repr=False)
    base_url: str | None = field(default=None, repr=False)

    @classmethod
    def from_environment(cls):
        mode = os.getenv("RIDERECALL_AGENT_RIDE_MODEL_MODE", "demo").lower()
        if mode not in ("demo", "live", "local"):
            raise ValueError("RIDERECALL_AGENT_RIDE_MODEL_MODE must be demo, live or local.")
        if mode == "demo":
            return cls(mode, "deterministic-messages-adapter")
        model = os.getenv("RIDERECALL_AGENT_RIDE_MODEL", "")
        if mode == "local":
            base = os.getenv("RIDERECALL_AGENT_RIDE_BASE_URL", "http://127.0.0.1:11434")
            parsed = urlsplit(base)
            try:
                local = ipaddress.ip_address(parsed.hostname or "").is_loopback
            except ValueError:
                local = parsed.hostname == "localhost"
            if (
                not model
                or not local
                or parsed.scheme != "http"
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
                or parsed.path not in ("", "/")
            ):
                raise ValueError("Local mode requires a model and a loopback HTTP Ollama origin.")
            return cls(mode, model, base_url=base)
        key = os.getenv("RIDERECALL_AGENT_RIDE_API_KEY", "")
        if not key or not model:
            raise ValueError(("Live mode requires RIDERECALL_AGENT_RIDE_API_KEY and RIDERECALL_AGENT_RIDE_MODEL."))
        base = os.getenv("RIDERECALL_AGENT_RIDE_BASE_URL") or None
        if base:
            parsed = urlsplit(base)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username
                or parsed.password
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(("Provider URL must be HTTP(S) without credentials, query or fragment."))
            if os.getenv("RIDERECALL_AGENT_ENV") == "production" and parsed.scheme != "https":
                try:
                    local = ipaddress.ip_address(parsed.hostname).is_loopback
                except ValueError:
                    local = parsed.hostname == "localhost"
                if not local:
                    raise ValueError("Production provider connections require HTTPS unless loopback.")
        return cls(mode, model, key, base)
