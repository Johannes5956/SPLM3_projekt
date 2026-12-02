"""PointNeXt til regression af vedmasse pr. litra.

Selve netværket er OpenPoints' BaseCls (PointNextEncoder + ClsHead) uden ændringer.
ClsHead har 1 output (num_classes: 1) og ingen softmax, så det er regression.

Forskel fra standard-PointNeXt: litraene har forskelligt antal punkter (samme
tæthed pr. m²). Encoderen køres derfor på én litra ad gangen, og hovedet køres på
hele batchen bagefter, så BatchNorm i hovedet stadig ser hele batchen.

    cfg = load_cfg("01configs/modeller/pointnext_s.yaml")
    model = PointNextRegressor(cfg["model"]).cuda()
    pred = model([pos1, pos2, ...], [x1, x2, ...])     # -> [B]
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

# OpenPoints importerer sig selv som "openpoints", så mappen skal være på stien.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from openpoints.cpp.pointnet2_batch import BACKEND  # noqa: E402
from openpoints.models import build_model_from_cfg  # noqa: E402
from openpoints.utils import EasyConfig  # noqa: E402


def load_cfg(sti):
    """Læser model-config som EasyConfig (samme format som PointNeXt' egne cfgs)."""
    cfg = EasyConfig()
    cfg.load(str(sti), recursive=False)
    return cfg


def input_fra_punkter(punkter, z_skala_m):
    """punkter [N, 3+F] (x, y, z i meter) -> pos [N, 3], x [C, N].

    pos beholdes i meter (radius i configen er i meter).
    x = [1, z / z_skala_m] (+ evt. ekstra features fra datasættet).
    """
    pos = punkter[:, :3].contiguous()
    feats = [torch.ones_like(pos[:, :1]), pos[:, 2:3] / z_skala_m]
    if punkter.shape[1] > 3:
        feats.append(punkter[:, 3:])
    return pos, torch.cat(feats, dim=1).T.contiguous()


class PointNextRegressor(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        self.net = build_model_from_cfg(model_cfg)   # BaseCls
        self.backend = BACKEND

    def forward(self, pos_liste, x_liste):
        feats = [self.net.encoder.forward_cls_feat(p[None], x[None])
                 for p, x in zip(pos_liste, x_liste)]
        return self.net.prediction(torch.cat(feats, dim=0))[:, 0]
