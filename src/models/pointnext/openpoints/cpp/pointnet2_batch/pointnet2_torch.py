"""Ren PyTorch-udgave af OpenPoints' pointnet2_batch CUDA-kerner (SPLM3).

Samme navne og argumentrækkefølge som pointnet2_api.cpp, så openpoints-filerne
kan bruges uændrede. Hver funktion skriver resultatet ind i output-tensoren,
præcis som CUDA-versionen gør.
"""
import torch


def furthest_point_sampling_wrapper(B, N, npoint, xyz, temp, output):
    # xyz (B,N,3); output (B,npoint) int. Start i punkt 0 som i CUDA-kernen.
    dist = torch.full((B, N), 1e10, device=xyz.device, dtype=xyz.dtype)
    idx = torch.zeros((B, npoint), dtype=torch.long, device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for i in range(npoint):
        idx[:, i] = far
        c = xyz[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    output.copy_(idx.to(output.dtype))


def gather_points_wrapper(B, C, N, npoint, features, idx, output):
    output.copy_(torch.gather(features, 2, idx.long().unsqueeze(1).expand(-1, C, -1)))


def gather_points_grad_wrapper(B, C, N, npoint, grad_out, idx, grad_features):
    grad_features.scatter_add_(2, idx.long().unsqueeze(1).expand(-1, C, -1), grad_out)


def group_points_wrapper(B, C, N, nfeatures, nsample, features, idx, output):
    i = idx.long().reshape(B, 1, -1).expand(-1, C, -1)
    output.copy_(torch.gather(features, 2, i).reshape(B, C, nfeatures, nsample))


def group_points_grad_wrapper(B, C, N, npoint, nsample, grad_out, idx, grad_features):
    i = idx.long().reshape(B, 1, -1).expand(-1, C, -1)
    grad_features.scatter_add_(2, i, grad_out.reshape(B, C, -1))


def ball_query_wrapper(B, N, npoint, radius, nsample, new_xyz, xyz, idx, chunk=1024):
    # Som CUDA-kernen: de første nsample punkter (i indeksrækkefølge) inden for radius;
    # tomme pladser fyldes med det første fundne punkt; ingen fund -> 0.
    r2 = radius * radius
    ar = torch.arange(N, device=xyz.device)
    for s in range(0, npoint, chunk):
        q = new_xyz[:, s:s + chunk]
        d2 = torch.cdist(q, xyz) ** 2                       # (B,m,N)
        inde = d2 < r2
        key = torch.where(inde, ar, N)                      # ude -> N (sorteres sidst)
        k = min(nsample, N)
        top = key.topk(k, dim=-1, largest=False).values.sort(-1).values
        if k < nsample:
            top = torch.cat([top, top.new_full(top.shape[:-1] + (nsample - k,), N)], -1)
        first = top[..., :1]
        first = torch.where(first == N, torch.zeros_like(first), first)
        top = torch.where(top == N, first.expand_as(top), top)
        idx[:, s:s + chunk].copy_(top.to(idx.dtype))


def three_nn_wrapper(B, N, m, unknown, known, dist2, idx):
    d = torch.cdist(unknown, known) ** 2
    v, i = d.topk(3, dim=-1, largest=False)
    dist2.copy_(v)
    idx.copy_(i.to(idx.dtype))


def three_interpolate_wrapper(B, c, m, n, features, idx, weight, output):
    i = idx.long()
    g = torch.gather(features, 2, i.reshape(B, 1, -1).expand(-1, c, -1)).reshape(B, c, n, 3)
    output.copy_((g * weight.unsqueeze(1)).sum(-1))


def three_interpolate_grad_wrapper(B, c, n, m, grad_out, idx, weight, grad_features):
    i = idx.long().reshape(B, 1, -1).expand(-1, c, -1)
    src = (grad_out.unsqueeze(-1) * weight.unsqueeze(1)).reshape(B, c, -1)
    grad_features.scatter_add_(2, i, src)
