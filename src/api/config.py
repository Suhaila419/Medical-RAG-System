"""API-level settings, read from environment variables.

Kept separate from the project's own Settings classes (which are not modified).
No secrets live here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ApiSettings:
    """Where uploaded PDFs are stored and how large they may be."""

    documents_dir: Path = Path("./documents")
    max_upload_mb: int = 100

    @classmethod
    def from_env(cls) -> "ApiSettings":
        """``API_DOCUMENTS_DIR`` (default ./documents), ``API_MAX_UPLOAD_MB`` (default 100)."""

        raw_mb = os.getenv("API_MAX_UPLOAD_MB", "100")
        try:
            max_mb = int(raw_mb)
        except ValueError:
            raise ValueError(f"API_MAX_UPLOAD_MB must be an integer, got {raw_mb!r}.") from None
        if max_mb < 1:
            raise ValueError("API_MAX_UPLOAD_MB must be >= 1.")
        return cls(
            documents_dir=Path(os.getenv("API_DOCUMENTS_DIR", "./documents")),
            max_upload_mb=max_mb,
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
