"""Étape 1 — Télécharger le jeu UCI « Predict Students' Dropout and Academic Success » (id 697).

Usage : python -m edu_mlops.download
Le fichier source est séparé par des « ; ». Si le téléchargement échoue (réseau),
place manuellement data.csv dans data/raw/students.csv.
"""
from __future__ import annotations

import io
import zipfile
from urllib.request import urlopen

import pandas as pd

from edu_mlops.config import load_params, path
from edu_mlops.features import read_csv_auto


def download() -> pd.DataFrame:
    p = load_params()["data"]
    out = path(p["raw_path"])
    if out.exists():
        print(f"[download] {out} existe déjà — rien à faire.")
        return read_csv_auto(out)

    print(f"[download] Téléchargement depuis {p['url']}")
    with urlopen(p["url"], timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(zf.open(csv_name), sep=";")

    df.to_csv(out, sep=";", index=False)  # on garde le format d'origine
    print(f"[download] {df.shape[0]} lignes × {df.shape[1]} colonnes → {out}")
    return df


if __name__ == "__main__":
    download()
