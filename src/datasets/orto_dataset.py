"""Datasæt med ortofoto-udsnit pr. litra, til U-Net/ResNet34.

    ds = OrtoDataset("train", kanaler=["R", "G", "B", "NIR", "NDVI"])
    ds.set_epoke(3)            # train: epoke 3 bruger variant 3 fra augment_plan.csv
    x = ds[0]                  # dict med billede, target, maske, art, id

Returnerer pr. litra:
    billede  [C, S, S] float32   valgte kanaler; S = udsnit_px fra augmentation.yaml
    gyldig   [1, S, S] float32   1 = pixel inden for polygonen, 0 = udenfor (nodata)
    target, maske, art, id       som i PunktskyDataset

Kanaler: navne fra 01configs/baandkombinationer.csv (R, G, B, NIR, NDVI, ...).
Hver kanal divideres med sin "skala". Pixels uden for polygonen er 0 i alle kanaler.

Train: udsnit, rotation, spejling og lys efter augment_plan.csv (samme hver gang).
Val/test: ét udsnit centreret i polygonens datapixels, ingen augmentering.
(Større litra end udsnittet dækkes først helt ved evaluering, med flere udsnit.)
"""
import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from src import augment, baand, paths, stier
from src.datasets import faelles

BAAND_KOLONNER = [f"orto_{n}" for n in stier.BAAND_FILER.values()]


class OrtoDataset(Dataset):
    def __init__(self, split, kanaler=("R", "G", "B", "NIR"), targets=faelles.TARGETS):
        self.split, self.targets = split, list(targets)
        self.rows = faelles.labels(split, "orto_B4_NIR", self.targets)
        cfg = augment.load_cfg()
        self.size = cfg["orto"]["udsnit_px"]
        self.plan = faelles.Plan() if split == "train" else None
        self.epoke = 0
        komb = baand.load().set_index("navn")
        ukendt = set(kanaler) - set(komb.index)
        if ukendt:
            raise ValueError(f"Ukendte kanaler {sorted(ukendt)}; findes de i baandkombinationer.csv?")
        self.komb = komb.loc[list(kanaler)].reset_index()

    def set_epoke(self, epoke):
        self.epoke = epoke

    def __len__(self):
        return len(self.rows)

    def laes(self, row):
        """De 4 bånd for litraen som [4, H, W] uint8."""
        lag = []
        for col in BAAND_KOLONNER:
            with rasterio.open(paths.DATASET / row[col]) as src:
                lag.append(src.read(1))
        return np.stack(lag)

    def kanaler(self, img):
        """[4, S, S] uint8 -> [C, S, S] float32 med de valgte kanaler."""
        c, s, _ = img.shape
        gyldig = img[3] > 0
        k = baand.beregn(img.reshape(4, -1).T, self.komb).to_numpy(dtype=np.float32)
        k = k / self.komb["skala"].to_numpy(dtype=np.float32)
        k[~gyldig.ravel()] = 0
        return k.T.reshape(-1, s, s), gyldig[None].astype(np.float32)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        img = self.laes(row)
        if self.plan:
            p = self.plan.row(row.bevoksning_id, self.plan.variant(self.epoke))
            u = augment.udsnit(img, p.udsnit_cx, p.udsnit_cy, self.size)
            lys = [p.lys_B1, p.lys_B2, p.lys_B3, p.lys_B4]
            u = augment.billede(u, p.rot90, p.spejl, lys)
        else:
            ys, xs = np.nonzero(img[3])
            cx, cy = (int(xs.mean()), int(ys.mean())) if len(xs) else (img.shape[2] // 2, img.shape[1] // 2)
            u = augment.udsnit(img, cx, cy, self.size)

        billede, gyldig = self.kanaler(u)
        target, maske = faelles.target_tensorer(row, self.targets)
        return {"billede": torch.from_numpy(billede), "gyldig": torch.from_numpy(gyldig),
                "target": target, "maske": maske, "art": faelles.art_tensor(row),
                "id": row.bevoksning_id}
