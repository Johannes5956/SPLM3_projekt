# OpenPoints (reduceret kopi)

Kilde: https://github.com/guochengqian/openpoints, commit `bc778ec2` (9. sep. 2026).
Licens: MIT (se `LICENSE`). Ophavsret: Guocheng Qian.
PointNeXt: Qian m.fl. (2022), *PointNeXt: Revisiting PointNet++ with Improved Training
and Scaling Strategies*, NeurIPS.

Kun de filer, som PointNeXt-encoderen og `BaseCls`/`ClsHead` bruger, er kopieret.
Selve modelkoden er uændret. Alle ændringer er markeret med `# SPLM3`.

## Ændringer

| Fil | Ændring | Hvorfor |
|---|---|---|
| `__init__.py`-filerne | Importerer kun de kopierede moduler | Originalen importerer alle modeller og kræver bl.a. torch_geometric, timm og torch_scatter |
| `models/layers/conv.py` | Ubrugt `from distutils...` udkommenteret | `distutils` findes ikke i Python 3.12+ |
| `models/layers/norm.py` | Ubrugt `from sklearn...` udkommenteret | Undgår en unødvendig afhængighed |
| `cpp/pointnet2_batch/__init__.py` | Falder tilbage til `pointnet2_torch.py` | Bruges, hvis CUDA-kernerne ikke er kompileret |
| `cpp/pointnet2_batch/pointnet2_torch.py` | Ny fil: CUDA-kernerne skrevet i ren PyTorch | Samme navne og argumenter; ball query er tjekket mod en reference |

## Kopierede filer

`models/backbone/pointnext.py`, `models/classification/cls_base.py`, `models/build.py`,
`models/layers/{activation, conv, group, helpers, local_aggregation, norm, subsample,
upsampling}.py`, `utils/{config, registry, ckpt_util}.py`, `loss/build.py`,
`cpp/pointnet2_batch/{setup.py, src/*}`.

## Ekstra pakker

`pip install easydict multimethod termcolor pyyaml`

## Valgfrit: kompilér CUDA-kernerne (hurtigere)

Kræver CUDA Toolkit (samme version som torch) og MSVC Build Tools:

    cd src/models/pointnext/openpoints/cpp/pointnet2_batch
    python setup.py install

Lykkes det, bruges de kompilerede kerner automatisk (`BACKEND == "cuda"`).
Ellers bruges ren PyTorch (`BACKEND == "torch"`). Resultatet er det samme.
