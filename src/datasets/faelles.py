"""Fælles hjælpere for punktsky- og ortofoto-datasættene.

Begge datasæt læser 02data/dataset/labels.gpkg (labels, split og stier) og
02data/dataset/augment_plan.csv (de 8 varianter). Kun train augmenteres.
"""
import zlib
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import torch

from src import augment, paths
from src.arter import ARTSGRUPPER

TARGETS = ["vedmasse_m3ha", "hoejde_m", "diameter_cm"]
ART_KOLONNER = [f"art_{g}" for g in ARTSGRUPPER]


HOEJDE_KOLONNE = {"p90": "p90", "p95": "p95", "tophoejde": "tophoejde"}   # mål -> kolonnenavn fra s09


def labels(split, kraev_kolonne, targets, maks_hoejde_afvig_m=None, hoejde_maal="tophoejde"):
    """Rækker i split, der har filen i kraev_kolonne og mindst ét target.

    maks_hoejde_afvig_m: udelad litra, hvor |LiDAR-højde - tabelhøjde| >= grænsen, med LiDAR-højden
    efter hoejde_maal (p90, p95 eller tophoejde; kolonnen hoejde_afvig_<mål>_m fra s09).
    None = ingen udeladelse. Tom afvigelse udelades ikke.
    """
    lab = gpd.read_file(paths.LABELS, layer="labels")
    d = lab[(lab["split"] == split) & (lab[kraev_kolonne].fillna("") != "")]
    d = d[d[targets].notna().any(axis=1)]
    if maks_hoejde_afvig_m is not None:
        if hoejde_maal not in HOEJDE_KOLONNE:
            raise ValueError(f"hoejde_maal skal være en af {list(HOEJDE_KOLONNE)}, ikke {hoejde_maal!r}")
        kol = f"hoejde_afvig_{HOEJDE_KOLONNE[hoejde_maal]}_m"
        if kol not in d.columns:
            raise SystemExit(f"labels.gpkg mangler {kol}. Kør src/pipeline/s09_hoejdetjek.py.")
        ud = d[kol].abs() >= maks_hoejde_afvig_m
        print(f"{split}: {int(ud.sum())} litra udeladt (|{hoejde_maal} - tabelhøjde| >= {maks_hoejde_afvig_m} m)")
        d = d[~ud]
    return d.reset_index(drop=True)


def target_tensorer(row, targets):
    """(target, maske): manglende targets bliver 0 med maske 0, så de ikke tæller i loss."""
    v = np.array([row[t] for t in targets], dtype=np.float32)
    maske = ~np.isnan(v)
    return torch.from_numpy(np.nan_to_num(v)), torch.from_numpy(maske.astype(np.float32))


def art_tensor(row):
    return torch.tensor([row[c] for c in ART_KOLONNER], dtype=torch.float32)


def fast_seed(bevoksning_id):
    """Fast seed pr. litra til val/test, så de er ens hver gang."""
    return zlib.crc32(bevoksning_id.encode("utf-8"))


class Plan:
    """Opslag i augment_plan.csv. variant(epoke) afgør, hvilken variant der bruges."""

    def __init__(self):
        cfg = augment.load_cfg()
        self.brug = cfg.get("brug", "en_pr_epoke")
        self.cfg = cfg
        p = pd.read_csv(paths.AUGMENT_PLAN)
        # SimpleNamespace (ikke itertuples) så Plan kan sendes til DataLoader-arbejdere på Windows (spawn)
        self.rows = {(r["bevoksning_id"], int(r["variant"])): SimpleNamespace(**r) for r in p.to_dict("records")}

    def variant(self, epoke):
        if self.brug != "en_pr_epoke":
            raise ValueError(f"Ukendt brug i augmentation.yaml: {self.brug}")
        return epoke % len(augment.VARIANTER)

    def row(self, bevoksning_id, variant):
        try:
            return self.rows[(bevoksning_id, variant)]
        except KeyError:
            raise KeyError(f"{bevoksning_id} variant {variant} mangler i augment_plan.csv. "
                           "Kør s08_augment_plan.py.") from None
