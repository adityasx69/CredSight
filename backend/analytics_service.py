"""Serves precomputed genuine model evaluation, global SHAP, and dataset analytics."""

from __future__ import annotations

import json
from typing import Any

from backend.config import ARTIFACTS_DIR


class AnalyticsService:
    def __init__(self) -> None:
        self._cache: dict[str, Any] = {}

    def _load_json(self, filename: str) -> dict[str, Any]:
        if filename not in self._cache:
            path = ARTIFACTS_DIR / filename
            if not path.exists():
                raise FileNotFoundError(
                    f"Precomputed artifact '{filename}' not found at {path}. "
                    "Run '.venv/bin/python -m backend.precompute' to generate it."
                )
            self._cache[filename] = json.loads(path.read_text(encoding="utf-8"))
        return self._cache[filename]

    def get_metrics(self) -> dict[str, Any]:
        return self._load_json("metrics.json")

    def get_global_shap(self) -> dict[str, Any]:
        return self._load_json("global_shap.json")

    def get_dataset_insights(self) -> dict[str, Any]:
        return self._load_json("dataset.json")

    def clear_cache(self) -> None:
        self._cache.clear()


analytics_service = AnalyticsService()
