"""Chargement centralisé de la configuration (params.yaml)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PARAMS_FILE = Path(os.getenv("EDU_PARAMS", ROOT / "params.yaml"))

TARGET_CLASSES = ["Dropout", "Enrolled", "Graduate"]


@lru_cache(maxsize=1)
def load_params() -> dict:
    with open(PARAMS_FILE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(rel: str) -> Path:
    """Chemin absolu à partir de la racine du projet."""
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
