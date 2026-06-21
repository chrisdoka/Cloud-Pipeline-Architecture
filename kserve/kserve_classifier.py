#!/usr/bin/env python3
"""
KServe model ("brain") for clip-level YOLO classification.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import urlretrieve

import kserve
import yaml
from kserve import Model, ModelServer

from pipelines.high_risk import _get_model, classify_clip


def _to_instances(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(payload.get("instances"), list):
        return [x for x in payload["instances"] if isinstance(x, dict)]
    if isinstance(payload.get("inputs"), list):
        return [x for x in payload["inputs"] if isinstance(x, dict)]
    return [payload]


def _download_clip(clip_url: str) -> str:
    parsed = urlparse(clip_url)
    if parsed.scheme in {"http", "https", "file"}:
        suffix = Path(parsed.path).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="kserve-clip-") as tmp:
            local_path = tmp.name
        urlretrieve(clip_url, local_path)
        return local_path

    local_path = os.path.abspath(clip_url)
    if not os.path.isfile(local_path):
        raise FileNotFoundError(f"Clip not found: {clip_url}")
    return local_path


class F1RiskClassifier(Model):
    def __init__(self, name: str):
        super().__init__(name)
        self.ready = False
        self.hr_cfg: dict[str, Any] = {}
        cfg_path = os.environ.get("WORKER_CONFIG_PATH", "/app/config.yaml")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
                self.hr_cfg = cfg.get("high_risk", {}) or {}

    def load(self) -> bool:
        model_name = self.hr_cfg.get("model", "yolov8n.pt")
        _get_model(model_name)
        self.ready = True
        return self.ready

    def predict(self, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
        predictions: list[dict[str, Any]] = []
        for item in _to_instances(payload):
            clip_url = item.get("clip_url") or item.get("clip_path")
            if not clip_url:
                raise ValueError("Each request item must include clip_url (or clip_path).")

            local_clip = _download_clip(str(clip_url))
            should_delete = urlparse(str(clip_url)).scheme in {"http", "https", "file"}
            try:
                result = classify_clip(
                    local_clip,
                    cfg=self.hr_cfg,
                    peak_scout_deviation=float(item.get("peak_scout_deviation", 0.0)),
                    sustained_scout_fraction=float(item.get("sustained_scout_fraction", 0.0)),
                    start_scout_deviation=float(item.get("start_scout_deviation", 0.0)),
                    adaptive_threshold=float(item.get("adaptive_threshold", 0.0)),
                )
                result["clip_name"] = item.get("clip_name") or os.path.basename(urlparse(str(clip_url)).path)
                predictions.append(result)
            finally:
                if should_delete and os.path.exists(local_clip):
                    os.remove(local_clip)

        if len(predictions) == 1 and "instances" not in payload and "inputs" not in payload:
            return predictions[0]
        return {"predictions": predictions}


if __name__ == "__main__":
    model_name = os.environ.get("KSERVE_MODEL_NAME", "f1-brain")
    model = F1RiskClassifier(model_name)
    model.load()
    ModelServer().start([model])
