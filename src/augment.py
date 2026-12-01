"""Augmentering ud fra en fast plan (02data/dataset/augment_plan.csv fra s08).

Funktionerne ændrer kun data i hukommelsen; intet gemmes. Samme planrække giver
altid samme resultat.

De 8 varianter (D4: 4 rotationer x spejling) er ens for punktskyer og ortofoto:
    spejling = x -> -x (øst-vest), udføres først
    rotation = k * 90° mod uret set oppefra (nord op), udføres bagefter
For ortofoto svarer det til np.flip(axis=-1) efterfulgt af np.rot90(k), fordi
billedets rækker går fra nord mod syd.
"""
import numpy as np
import yaml

from src import paths

VARIANTER = [(k, False) for k in range(4)] + [(k, True) for k in range(4)]   # (rot90, spejl)


def load_cfg():
    return yaml.safe_load(paths.AUGMENTATION.read_text(encoding="utf-8"))


def tekst(rot90, spejl):
    """Kort beskrivelse til figurer, fx '90°, spejlet'."""
    s = f"{rot90 * 90}°"
    return s + (", spejlet" if spejl else "")


# ------------------------------------------------------------------ punktskyer
def sample_punkter(n_total, n, rng):
    """Indeks på n punkter. Er der færre end n, gentages nogle (med tilbagelægning)."""
    return rng.choice(n_total, n, replace=n_total < n)


def punktsky(xyz, rot90, spejl, jitter_m=0.0, rng=None):
    """xyz [N, 3] (x, y relativt til centrum, z = højde over terræn) -> ny xyz.

    Højden (z) ændres kun af jitter, aldrig af rotation eller spejling.
    """
    out = np.array(xyz, dtype=np.float32, copy=True)
    if spejl:
        out[:, 0] = -out[:, 0]
    x, y = out[:, 0].copy(), out[:, 1].copy()
    for _ in range(int(rot90) % 4):            # 90° mod uret: (x, y) -> (-y, x)
        x, y = -y, x
    out[:, 0], out[:, 1] = x, y
    if jitter_m and rng is not None:
        out += rng.normal(0, jitter_m, out.shape).astype(np.float32)
    return out


# ------------------------------------------------------------------ ortofoto
def udsnit(img, cx, cy, size):
    """Udsnit [C, size, size] centreret i pixel (cx, cy). Udenfor billedet fyldes med 0 (nodata)."""
    c, h, w = img.shape
    out = np.zeros((c, size, size), dtype=img.dtype)
    x0, y0 = int(cx) - size // 2, int(cy) - size // 2
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + size, w), min(y0 + size, h)
    if sx1 > sx0 and sy1 > sy0:
        out[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[:, sy0:sy1, sx0:sx1]
    return out


def billede(img, rot90, spejl, lys=None):
    """img [C, H, W] uint8 (0 = nodata) -> ny img. lys: faktor pr. bånd (længde C) eller None."""
    out = img
    if spejl:
        out = np.flip(out, axis=-1)
    out = np.rot90(out, k=int(rot90) % 4, axes=(-2, -1))
    out = np.ascontiguousarray(out)
    if lys is not None:
        nodata = out == 0
        f = np.asarray(lys, dtype=np.float32)[:, None, None]
        out = np.clip(np.rint(out.astype(np.float32) * f), 1, 255).astype(np.uint8)
        out[nodata] = 0
    return out
