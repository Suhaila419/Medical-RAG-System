"""Translate service errors into HTTPException responses."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import wraps
from typing import Any

from fastapi import HTTPException
from src.api.services.errors import ServiceError

logger = logging.getLogger(__name__)


def handle_errors(func: Callable[..., Any]) -> Callable[..., Any]:
    """Map known service errors to their status; anything else becomes a 500."""

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except HTTPException:
            raise
        except ServiceError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        except Exception as exc:
            logger.exception("Unhandled error in %s", func.__name__)
            raise HTTPException(
                status_code=500,
                detail=f"Internal error: {type(exc).__name__}: {exc}",
            ) from exc

    return wrapper
