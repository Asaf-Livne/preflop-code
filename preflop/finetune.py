"""Training pieces: LoRA for the low-resolution steps, the residual hand-over map, the path and commutator losses.

The model and its VAE stay frozen. The LoRA is switched on by the sampler only below full resolution.
"""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .downsample import cut, handover

# ---------------------------------------------------------------- LoRA


def add_lora(backbone, rank: int, alpha: int, targets: list[str]) -> list[nn.Parameter]:
    """Attach a fresh LoRA (dropout 0, B = 0, so the model is unchanged at init); returns its fp32 trainable params."""
    from peft import LoraConfig

    tr = backbone.transformer
    tr.requires_grad_(False)
    tr.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, target_modules=list(targets), lora_dropout=0.0))
    backbone.lora_meta = dict(rank=rank, alpha=alpha, targets=list(targets))
    params = [p for p in tr.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    return params


def save_lora(backbone, path: str | Path) -> None:
    from peft.utils import get_peft_model_state_dict

    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().float().cpu() for k, v in get_peft_model_state_dict(backbone.transformer).items()}
    torch.save(sd, d / "lora_state.pt")
    (d / "lora_config.json").write_text(json.dumps(backbone.lora_meta, indent=2))


def load_lora(backbone, path: str | Path) -> list[nn.Parameter]:
    from peft.utils import set_peft_model_state_dict

    d = Path(path)
    meta = json.loads((d / "lora_config.json").read_text())
    params = add_lora(backbone, meta["rank"], meta["alpha"], meta["targets"])
    res = set_peft_model_state_dict(backbone.transformer, torch.load(d / "lora_state.pt", map_location="cpu"))
    if getattr(res, "unexpected_keys", None):
        raise RuntimeError(f"unexpected LoRA keys: {res.unexpected_keys[:3]}")
    return params


class Folded:
    """The LoRA folded into the base weights while the low-resolution steps run, as the paper deploys it, so a trained
    preview costs what a training-free one does: W <- bf16(W + s B A). Unfolding re-reads the original weights from the
    model's safetensors, so the full-resolution steps (and a continued generation) are bit-exact."""

    def __init__(self, transformer, repo: str):
        from huggingface_hub import snapshot_download

        self.layers = {n: m for n, m in transformer.named_modules() if "default" in getattr(m, "lora_A", {})}
        d = Path(snapshot_download(repo, allow_patterns=["transformer/*"])) / "transformer"
        index = d / "diffusion_pytorch_model.safetensors.index.json"
        where = json.loads(index.read_text())["weight_map"] if index.exists() else {}
        self.files, self.on = {}, False
        for n in self.layers:
            self.files.setdefault(d / where.get(f"{n}.weight", "diffusion_pytorch_model.safetensors"), []).append(n)
        transformer.disable_adapters()  # the folded weights carry the LoRA

    @torch.no_grad()
    def set(self, on: bool) -> None:
        if on == self.on:
            return
        if on:
            for m in self.layers.values():
                w, a, b = m.base_layer.weight, m.lora_A["default"].weight, m.lora_B["default"].weight
                w.copy_((w.float() + m.scaling["default"] * (b.float() @ a.float())).to(w.dtype))
        else:
            from safetensors import safe_open

            for f, names in self.files.items():
                with safe_open(str(f), "pt", device=str(self.layers[names[0]].base_layer.weight.device)) as sf:
                    for n in names:
                        self.layers[n].base_layer.weight.copy_(sf.get_tensor(f"{n}.weight"))
        self.on = on


# ---------------------------------------------------------------- residual hand-over map


class GNResBlock(nn.Module):
    """GroupNorm -> FiLM -> SiLU -> conv -> GroupNorm -> SiLU -> conv, plus the skip."""

    def __init__(self, width: int):
        super().__init__()
        self.n1, self.n2 = (nn.GroupNorm(min(32, width // 4), width) for _ in range(2))
        self.conv1, self.conv2 = (nn.Conv2d(width, width, 3, padding=1) for _ in range(2))

    def forward(self, h, gain, bias):
        z = self.conv1(F.silu((1.0 + gain) * self.n1(h) + bias))
        return h + self.conv2(F.silu(self.n2(z)))


class HandMap(nn.Module):
    """H(z_t) = y0 + r(z_t, z0_hat, t): the training-free DCT hand-over plus a learned residual, renormalised to ||y0||.

    The encoder sees [x, z0_hat] on the source grid, is pooled to the target grid, and the decoder adds the
    hand-over y0 and the cut z0_hat. FiLM conditions every block on [t, t^2, log R, log(n_from / 128)].
    The last conv and the last FiLM layer start at zero, so at init the map IS the training-free hand-over."""

    def __init__(self, channels=16, enc_width=64, enc_blocks=2, width=192, n_blocks=4, c_hidden=64):
        super().__init__()
        self.args = dict(channels=channels, enc_width=enc_width, enc_blocks=enc_blocks, width=width,
                         n_blocks=n_blocks, c_hidden=c_hidden)
        self.widths = [enc_width] * enc_blocks + [width] * n_blocks
        self.enc_in = nn.Conv2d(2 * channels, enc_width, 3, padding=1)
        self.enc = nn.ModuleList(GNResBlock(enc_width) for _ in range(enc_blocks))
        self.dec_in = nn.Conv2d(enc_width + 2 * channels, width, 3, padding=1)
        self.dec = nn.ModuleList(GNResBlock(width) for _ in range(n_blocks))
        self.out_norm = nn.GroupNorm(min(32, width // 4), width)
        self.conv_out = nn.Conv2d(width, channels, 3, padding=1)
        self.film = nn.Sequential(nn.Linear(4, c_hidden), nn.SiLU(), nn.Linear(c_hidden, 2 * sum(self.widths)))
        for m in (self.conv_out, self.film[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def residual(self, x, z0_hat, y0, t):
        n_from, n_to = x.shape[-1], y0.shape[-1]
        c = torch.tensor([t, t * t, math.log(n_from / n_to), math.log(n_from / 128)], device=x.device)
        gb = self.film(c).split([w for w in self.widths for _ in range(2)])
        h = self.enc_in(torch.cat([x, z0_hat], 1).float())
        for i, blk in enumerate(self.enc):
            h = blk(h, gb[2 * i][None, :, None, None], gb[2 * i + 1][None, :, None, None])
        h = F.adaptive_avg_pool2d(h, y0.shape[-2:])
        h = self.dec_in(torch.cat([h, y0, cut(z0_hat.float(), y0.shape[-2:])[0]], 1))
        for j, blk in enumerate(self.dec, len(self.enc)):
            h = blk(h, gb[2 * j][None, :, None, None], gb[2 * j + 1][None, :, None, None])
        return self.conv_out(F.silu(self.out_norm(h)))

    def forward(self, x, t, z0_hat, size):
        """(state at t, last clean prediction, target grid) -> (state at tau, tau); same contract as the sampler's hook."""
        y0, tau = handover(x.float(), t, size)
        if z0_hat is None or y0.shape == x.shape:        # the seed hop (no velocity yet) is always training-free
            return y0, tau
        y = y0 + self.residual(x, z0_hat, y0, t)
        return y * (y0.flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1)).reshape(-1, 1, 1, 1), tau

    def save(self, path) -> None:
        torch.save(dict(args=self.args, state=self.state_dict()), path)

    @classmethod
    def load(cls, path, device="cpu") -> "HandMap":
        ck = torch.load(path, map_location="cpu")
        m = cls(**ck["args"])
        m.load_state_dict(ck["state"])
        return m.to(device)


# ---------------------------------------------------------------- losses


def path_loss(pf, cond, state, counts, ref, hand, lpips_fn, l1_weight=0.1, lora_steps=None, noise=None):
    """Complete the preview schedule from the saved full-res `state` = (k, z_k[, z0_hat]), decode, and compare with the full-res
    image `ref` ([B, 3, H, W] in [0, 1]) area-downscaled to the preview size. Returns (loss, lpips, l1)."""
    z, _ = pf.preview(cond, noise, counts, state=state, grad=True, hand=hand, lora_steps=lora_steps)
    img = pf.decode(z, grad=True) * 2 - 1
    ref = F.interpolate(ref.to(img) * 2 - 1, size=img.shape[-2:], mode="area")
    lp, l1 = lpips_fn(img, ref).mean(), (img - ref).abs().mean()
    return lp + l1_weight * l1, lp, l1


def commutator_target(x_t, v_t, t: float, size, r0: float = 1.0):
    """Aligned low-res state, its time and velocity target (paper eq. vstar), from a state and velocity at t.

    x_t, v_t may already be cut by r0 (cuts compose: R = r0 * r). dx, dv = D_R x_t, D_R v_t (divided by R);
    g = R - (R - 1) t;  y = (R / g) dx at tau = t / g;  v* = (R - 1) dx + g dv  (= d y / d tau)."""
    dx, r = cut(x_t, size)
    dv, _ = cut(v_t, size)
    r *= r0
    g = r - (r - 1.0) * t
    return (r / g) * dx, t / g, (r - 1.0) * dx + g * dv


def commutator_loss(backbone, cond, x_t, v_branch, t: float, size, branch: str, r0: float = 1.0):
    """MSE between the (LoRA-on) low-res velocity of `branch` ("cond" / "uncond") at the aligned state and v*."""
    y, tau, v_star = commutator_target(x_t.float(), v_branch.float(), t, size, r0)
    backbone.set_lora(True)
    return F.mse_loss(backbone.velocity(y, tau, cond, branch).float(), v_star)


# ---------------------------------------------------------------- EMA and lr schedule


class EMA:
    """Exponential moving average of `params`, kept on the CPU."""

    def __init__(self, params, decay: float):
        self.decay, self.shadow = decay, [p.detach().cpu().clone() for p in params]

    @torch.no_grad()
    def update(self, params) -> None:
        for e, p in zip(self.shadow, params):
            e.mul_(self.decay).add_(p.detach().cpu(), alpha=1 - self.decay)

    @contextmanager
    def applied(self, params):
        """Temporarily load the averaged weights into `params` (to save or evaluate them)."""
        raw = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, e in zip(params, self.shadow):
                p.copy_(e)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, r in zip(params, raw):
                    p.copy_(r)


def lr_lambda(step: int, warmup: int, total: int, floor: float):
    """Multiplier: linear warmup, then cosine from 1 down to `floor`."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
