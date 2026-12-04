"""Pydantic Logfire initialization and safe observability helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import logfire

from config.settings import get_settings

_CONFIGURED = False
_DJANGO_INSTRUMENTED = False

# Sensitive keys that must never be forwarded as span/log attributes.
_REDACTED_KEYS = frozenset(
    {
        "password",
        "token",
        "access",
        "refresh",
        "authorization",
        "secret",
        "secret_key",
        "api_key",
        "logfire_token",
    }
)


def _scrub_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of attributes with sensitive keys removed."""
    return {
        key: value
        for key, value in attrs.items()
        if key.lower() not in _REDACTED_KEYS
    }


def configure_observability(*, instrument_django: bool = False) -> None:
    """Configure Logfire once and optionally instrument Django."""
    global _CONFIGURED, _DJANGO_INSTRUMENTED
    settings = get_settings()

    if not settings.logfire_enabled:
        return

    if not _CONFIGURED:
        send_setting: bool | str = settings.logfire_send_to_logfire
        if send_setting == "always":
            send_arg: bool | str = True
        elif send_setting == "never":
            send_arg = False
        else:
            send_arg = "if-token-present"

        logfire.configure(
            service_name=settings.logfire_service_name,
            environment=settings.env,
            send_to_logfire=send_arg,
            console=False if settings.env == "test" else None,
        )
        _CONFIGURED = True

    if instrument_django and not _DJANGO_INSTRUMENTED:
        logfire.instrument_django()
        _DJANGO_INSTRUMENTED = True


@contextmanager
def traced_span(name: str, **attributes: Any) -> Iterator[Any]:
    """Open a Logfire span with automatic scrubbing of sensitive attribute keys."""
    safe_attrs = _scrub_attributes(attributes)
    with logfire.span(name, **safe_attrs) as span:
        yield span


def record_pipeline_step(step: str, duration_ms: float, **attributes: Any) -> None:
    """Emit a structured Logfire metric/event for a data_pipeline step."""
    safe_attrs = _scrub_attributes(attributes)
    logfire.info(
        "data_pipeline.step",
        step=step,
        duration_ms=round(duration_ms, 3),
        **safe_attrs,
    )
