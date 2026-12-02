"""pointnet2_batch: kompileret CUDA-udvidelse hvis den findes, ellers ren PyTorch.

SPLM3: Originalen kræver `pointnet2_batch_cuda` bygget fra cpp/pointnet2_batch.
Kan den ikke importeres, bruges `pointnet2_torch`, som har de samme funktionsnavne
og samme signaturer (skriver ind i de udleverede output-tensorer). Resultaterne
er de samme; kun hastigheden er lavere.
"""
try:
    import pointnet2_batch_cuda as pointnet2_cuda  # noqa: F401
    BACKEND = "cuda"
except ImportError:
    from . import pointnet2_torch as pointnet2_cuda  # noqa: F401
    BACKEND = "torch"
