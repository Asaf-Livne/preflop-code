"""Hand-over operators: shrink a noisy latent z_t = (1 - t) z0 + t eps to a smaller grid.

  dct      ours: keep the low-frequency DCT block, rescale by lambda and relabel the time to tau.
  renoise  the same cut, re-noised back up to t with the seed's own noise (ablation "DCT, t").
  aliased  keep a random latent pixel of every block, state and time unchanged (ablation "Random pixel, t").

All operators act on the last two dims, so images [B, C, H, W] and videos [B, C, F, H, W] (per frame) both work.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

METHODS = ("dct", "renoise", "aliased")


def dct_matrix(n: int, device=None, dtype=torch.float64) -> torch.Tensor:
    """Orthonormal DCT-II matrix, D[k, i] = sqrt(2/n) c_k cos(pi (2i + 1) k / 2n)."""
    k = torch.arange(n, device=device, dtype=dtype)[:, None]
    i = torch.arange(n, device=device, dtype=dtype)[None, :]
    d = math.sqrt(2.0 / n) * torch.cos(math.pi * (2 * i + 1) * k / (2 * n))
    d[0] /= math.sqrt(2.0)
    return d


def cut(x: torch.Tensor, size: tuple[int, int]) -> tuple[torch.Tensor, float]:
    """D_R: keep the low (h, w) block of the 2-D DCT, invert it on the small grid and divide by R.

    Signal amplitude is preserved, white noise leaves with std 1/R. Returns (x_low, R), R = sqrt(HW / hw)."""
    (H, W), (h, w) = x.shape[-2:], size
    if h > H or w > W:
        raise ValueError(f"cannot cut {(H, W)} to {(h, w)}")
    coef = dct_matrix(H, x.device)[:h] @ x.double() @ dct_matrix(W, x.device)[:w].T  # low (h, w) DCT block
    low = dct_matrix(h, x.device).T @ coef @ dct_matrix(w, x.device)                  # inverse DCT on the small grid
    r = math.sqrt(H * W / (h * w))
    return (low / r).to(x.dtype), r


def realign(x: torch.Tensor, t: float, r: float) -> tuple[torch.Tensor, float]:
    """Rescale a cut state back onto the flow path: lambda = 1 / ((1 - t) + t / R), tau = (t / R) lambda."""
    lam = 1.0 / ((1.0 - t) + t / r)
    return x * lam, t / (t + r * (1.0 - t))


def handover(x: torch.Tensor, t: float, size: tuple[int, int], method: str = "dct",
             noise: torch.Tensor | None = None) -> tuple[torch.Tensor, float]:
    """Shrink the state x at time t to `size`; returns (state, time) ready for the next sampler step.

    `noise` is the seed's full-resolution noise, needed only by "renoise"."""
    if tuple(x.shape[-2:]) == tuple(size):
        return x, t
    if method == "aliased":
        (H, W), (h, w) = x.shape[-2:], size
        if H % h or W % w:  # no block grid at a non-integer ratio: nearest pixel
            y = F.interpolate(x.reshape(-1, 1, H, W).float(), size=size, mode="nearest")
            return y.reshape(*x.shape[:-2], *size).to(x.dtype), t
        g, rh, rw = torch.Generator().manual_seed(0), H // h, W // w  # a random pixel of every R x R block
        iy = torch.arange(h)[:, None] * rh + torch.randint(rh, (h, w), generator=g)
        ix = torch.arange(w)[None] * rw + torch.randint(rw, (h, w), generator=g)
        return x[..., iy.to(x.device), ix.to(x.device)], t
    low, r = cut(x, size)
    y, tau = realign(low, t, r)
    if method == "dct":
        return y, tau
    if method == "renoise":
        if noise is None:
            raise ValueError("renoise needs the seed noise")
        if t >= 1.0:
            return y, t
        eps, r0 = cut(noise, size)
        g = (1.0 - t) / (1.0 - tau)
        return g * y + (t - g * tau) * r0 * eps.to(y.dtype), t
    raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
