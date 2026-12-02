# SPLM3: kun PointNeXt-encoder og BaseCls/ClsHead registreres
from .backbone import PointNextEncoder
from .classification import BaseCls, ClsHead
from .build import build_model_from_cfg
