"""Datasæt med punktskyer pr. litra, til PointNet++/PointNeXt.

    ds = PunktskyDataset("train", n_punkter=4096, features=["xyz", "intensitet"])
    ds = PunktskyDataset("train", taethed_pr_m2=1.0, min_punkter=1024)   # antal følger arealet
    ds.set_epoke(3)            # train: epoke 3 bruger variant 3 fra augment_plan.csv
    x = ds[0]                  # dict med punkter, target, maske, art, id

Antal punkter pr. litra:
    taethed_pr_m2 = None   altid n_punkter
    taethed_pr_m2 = d      max(round(d * areal i m²), min_punkter), dvs. samme tæthed i alle litra

Returnerer pr. litra:
    punkter  [n, 3 + F] float32         x, y (m, relativt til centrum), z (m over terræn) + features
    target   [T] float32                  fx vedmasse, højde, diameter (0 hvis mangler)
    maske    [T] float32                  1 = target findes, 0 = mangler
    art      [8] float32                  andel af hver artsgruppe
    id       bevoksning_id

Features (vælges i features-listen, "xyz" er altid med):
    intensitet   LiDAR-intensitet / intensitet_skala (standard 65535; configen bruger 5000)
    retur        return_number / number_of_returns
    rgb          punktskyens egen farve / 255
    baand        R, G, B, NIR + alle kombinationer fra 01configs/baandkombinationer.csv,
                 hver divideret med sin "skala"; vindue fra valgt_vindue.json (s05)

maks_hoejde_afvig_m: udelad litra med |LiDAR-højde - tabelhøjde| >= grænsen (s09). None = alle.
hoejde_maal: hvilken LiDAR-højde afvigelsen måles med: p90, p95 eller tophoejde.

Train: punkter vælges og augmenteres efter augment_plan.csv (samme hver gang).
Val/test: punkter vælges med et fast seed pr. litra, ingen augmentering.
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset

from src import augment, baand, paths
from src.datasets import faelles


class PunktskyDataset(Dataset):
    def __init__(self, split, n_punkter=4096, features=("xyz",), targets=faelles.TARGETS,
                 taethed_pr_m2=None, min_punkter=1024, maks_hoejde_afvig_m=None,
                 hoejde_maal="tophoejde", intensitet_skala=65535.0):
        self.split, self.n, self.targets = split, n_punkter, list(targets)
        self.taethed, self.min_punkter = taethed_pr_m2, min_punkter
        self.features = [f for f in features if f != "xyz"]
        self.intensitet_skala = float(intensitet_skala)
        self.rows = faelles.labels(split, "punktsky", self.targets, maks_hoejde_afvig_m, hoejde_maal)
        self.plan = faelles.Plan() if split == "train" else None
        self.jitter = self.plan.cfg["punktsky"].get("jitter_m", 0) if self.plan else 0
        self.epoke = 0
        if "baand" in self.features:
            self.komb = baand.load()
            self.vindue = json.loads(paths.VALGT_VINDUE.read_text(encoding="utf-8"))["vindue"]

    def set_epoke(self, epoke):
        self.epoke = epoke

    def __len__(self):
        return len(self.rows)

    def antal(self, row):
        """Antal punkter til denne litra."""
        if self.taethed is None:
            return self.n
        return max(int(round(self.taethed * row.areal_ha * 1e4)), self.min_punkter)

    def _features(self, row, idx):
        cols = []
        if any(f in self.features for f in ("intensitet", "retur", "rgb")):
            d = np.load(paths.DATASET / row.punktsky)
        for f in self.features:
            if f == "intensitet":
                cols.append(d["intensity"][idx, None] / self.intensitet_skala)
            elif f == "retur":
                cols.append((d["return_number"][idx] / np.maximum(d["number_of_returns"][idx], 1))[:, None])
            elif f == "rgb":
                cols.append(d["rgb"][idx] / 255.0)
            elif f == "baand":
                with np.load(paths.DATASET / row.baand_pr_punkt) as b:
                    rgbn = b[f"w{self.vindue}"][idx]
                k = baand.beregn(rgbn, self.komb)
                cols.append(k.to_numpy() / self.komb["skala"].to_numpy(dtype=np.float32))
            else:
                raise ValueError(f"Ukendt feature: {f}")
        return np.concatenate(cols, axis=1).astype(np.float32) if cols else None

    def __getitem__(self, i):
        # i kan være (indeks, epoke) fra en sampler, så faste DataLoader-arbejdere kender epoken
        i, epoke = i if isinstance(i, tuple) else (i, self.epoke)
        row = self.rows.iloc[i]
        with np.load(paths.DATASET / row.punktsky) as d:
            xyz = d["xyz"]
        if self.plan:
            p = self.plan.row(row.bevoksning_id, self.plan.variant(epoke))
            rng = np.random.default_rng(p.seed)
            idx = augment.sample_punkter(len(xyz), self.antal(row), rng)
            pts = augment.punktsky(xyz[idx], p.rot90, p.spejl, self.jitter, rng)
        else:
            rng = np.random.default_rng(faelles.fast_seed(row.bevoksning_id))
            idx = augment.sample_punkter(len(xyz), self.antal(row), rng)
            pts = xyz[idx].astype(np.float32)

        feat = self._features(row, idx)
        if feat is not None:
            pts = np.concatenate([pts, feat], axis=1)
        target, maske = faelles.target_tensorer(row, self.targets)
        return {"punkter": torch.from_numpy(pts), "target": target, "maske": maske,
                "art": faelles.art_tensor(row), "id": row.bevoksning_id}
