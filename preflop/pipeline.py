"""PreFLOP sampler: Euler on a multi-scale flow-model trajectory (FLUX.1-dev, SD3.5-Large, Wan2.1).

Flow path z_t = (1 - t) z0 + t eps with t = 1 at noise. A schedule is `counts`, one int per level of the config:
the first counts[0] steps run at full resolution on the model's native grid, then the state is handed over
(downsample.handover) to each further active level, whose grid is rebuilt from the mapped time.
"""
from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from preflop.downsample import handover

ROOT = Path(__file__).resolve().parents[1]
BF16 = torch.bfloat16


def load_config(name_or_path: str) -> dict:
    p = Path(name_or_path)
    return json.loads((p if p.is_file() else ROOT / "schedules" / f"{name_or_path}.json").read_text())


# ---- time grids (pure functions) -------------------------------------------------------------------------------

def static_shift(s: float, k: float) -> float:
    return 0.0 if s <= 0 else k * s / (1 + (k - 1) * s)


def static_unshift(sigma: float, k: float) -> float:
    return sigma / (k - (k - 1) * sigma)


def flux_mu(hw, c: dict) -> float:
    """Resolution-dependent shift of FLUX: linear in the token count (h/2)(w/2)."""
    slope = (c["max_shift"] - c["base_shift"]) / (c["max_seq_len"] - c["base_seq_len"])
    return (hw[0] // 2) * (hw[1] // 2) * slope + c["base_shift"] - slope * c["base_seq_len"]


def flux_shift(s: float, mu: float) -> float:
    return 0.0 if s <= 0 else math.exp(mu) / (math.exp(mu) + 1 / s - 1)


def flux_unshift(sigma: float, mu: float) -> float:
    return 0.0 if sigma <= 0 else 1 / (1 + math.exp(mu) * (1 / sigma - 1))


def grid(shift, unshift, t: float, n: int, left: int) -> list[float]:
    """Stage grid [t, ..., ] of n steps from time t, with `left` updates remaining (this stage included):
    uniform in the receiving model's unshifted coordinate, s_j = unshift(t) (1 - j / left)."""
    s0 = unshift(t)
    return [t] + [shift(s0 * (1 - j / left)) for j in range(1, n + 1)]


def linspace(a: float, b: float, n: int) -> list[float]:
    return [a + (b - a) * i / (n - 1) for i in range(n)] if n > 1 else [a]


# ---- backbones -------------------------------------------------------------------------------------------------

def guided(call, y, ts, ec, eu, branch, w, fused):
    """CFG velocity v = vu + w (vc - vu); call(x, ts, cond_tuple) -> float32 velocity. Fused = one batch-2B forward."""
    b = len(y)
    if branch == "cond":
        return call(y, ts, ec)
    if branch == "uncond":
        return call(y, ts, eu)
    if fused:
        o = call(torch.cat([y, y]), torch.cat([ts, ts]), tuple(torch.cat(p) for p in zip(ec, eu)))
        vc, vu = o[:b], o[b:]
    else:
        vc, vu = call(y, ts, ec), call(y, ts, eu)
    return vu + w * (vc - vu)


class Backbone:
    """A transformer as a velocity field v(y, t) = eps - z0 on model-space latents (float32 in, float32 out)."""

    def set_lora(self, on: bool) -> None:
        if getattr(self, "folded", None):  # LoRA folded into the weights (inference, images)
            self.folded.set(on)
        elif getattr(self.transformer, "peft_config", None):
            (self.transformer.enable_adapters if on else self.transformer.disable_adapters)()

    def native(self, n: int, hw) -> list[float]:
        """The model's own n-step grid at this latent size: n + 1 values ending at 0."""
        raise NotImplementedError


class FluxBackbone(Backbone):
    """FLUX.1-dev: guidance-distilled (one forward, guidance is an input); 2x2-packed tokens, timestep = sigma."""

    def __init__(self, m: dict, device):
        from diffusers import FluxTransformer2DModel

        self.m, self.device = m, device
        tr = FluxTransformer2DModel.from_pretrained(m["repo"], subfolder="transformer", torch_dtype=BF16)
        if "storage_dtype" in m:  # e.g. float8_e4m3fn: weights stored in fp8, computed in bf16 (fits a 32 GB card with T5)
            tr.enable_layerwise_casting(storage_dtype=getattr(torch, m["storage_dtype"]), compute_dtype=BF16)
        self.transformer = tr.to(device).eval().requires_grad_(False)

    def shift(self, s, hw):
        return flux_shift(s, flux_mu(hw, self.m["shift"]))

    def unshift(self, sigma, hw):
        return flux_unshift(sigma, flux_mu(hw, self.m["shift"]))

    def native(self, n, hw):
        return [self.shift(s, hw) for s in linspace(1.0, 1.0 / n, n)] + [0.0]

    def velocity(self, y, t, cond, branch="guided"):
        b, c, h, w = y.shape
        x = y.to(BF16).view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * 4)
        ids = torch.zeros(h // 2, w // 2, 3, device=y.device)
        ids[..., 1] += torch.arange(h // 2, device=y.device)[:, None]
        ids[..., 2] += torch.arange(w // 2, device=y.device)[None]
        g = torch.full((b,), self.m["guidance"], device=y.device, dtype=torch.float32)
        out = self.transformer(
            hidden_states=x, timestep=torch.full((b,), t, device=y.device, dtype=BF16), guidance=g,
            pooled_projections=cond["pooled"].expand(b, -1), encoder_hidden_states=cond["embeds"].expand(b, -1, -1),
            txt_ids=cond["text_ids"], img_ids=ids.reshape(-1, 3).to(BF16), return_dict=False)[0]
        return out.view(b, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w).float()


class SD35Backbone(Backbone):
    """SD3.5-Large: real CFG in one batch-2B forward, static shift, timestep = 1000 sigma (kept float32)."""

    def __init__(self, m: dict, device):
        from diffusers import SD3Transformer2DModel

        self.m, self.device = m, device
        tr = SD3Transformer2DModel.from_pretrained(m["repo"], subfolder="transformer", torch_dtype=BF16)
        if "storage_dtype" in m:  # as for FLUX: fp8 storage, bf16 compute
            tr.enable_layerwise_casting(storage_dtype=getattr(torch, m["storage_dtype"]), compute_dtype=BF16)
        self.transformer = tr.to(device).eval().requires_grad_(False)

    def shift(self, s, hw=None):
        return static_shift(s, self.m["shift"])

    def unshift(self, sigma, hw=None):
        return static_unshift(sigma, self.m["shift"])

    def native(self, n, hw=None):
        # the scheduler is uniform in s from 1 down to shift(1/1000) (not 0), then jumps to 0
        return [self.shift(s) for s in linspace(1.0, self.shift(1e-3), n)] + [0.0]

    def velocity(self, y, t, cond, branch="guided"):
        b = len(y)

        def call(x, ts, e):
            return self.transformer(hidden_states=x.to(BF16), timestep=ts, encoder_hidden_states=e[0].to(BF16),
                                    pooled_projections=e[1].to(BF16), return_dict=False)[0].float()

        ts = torch.full((b,), t * 1000.0, device=y.device, dtype=torch.float32)
        ec = (cond["embeds"].expand(b, -1, -1), cond["pooled"].expand(b, -1))
        eu = (cond["embeds_u"].expand(b, -1, -1), cond["pooled_u"].expand(b, -1))
        return guided(call, y, ts, ec, eu, branch, self.m["cfg"], True)


class WanBackbone(Backbone):
    """Wan2.1 T2V (1.3B, or 14B with fp8 weight storage and bf16 compute); timestep = 1000 sigma, CFG on v = eps - z0."""

    def __init__(self, m: dict, device):
        from diffusers import WanTransformer3DModel

        self.m, self.device = m, device
        tr = WanTransformer3DModel.from_pretrained(m["repo"], subfolder="transformer", torch_dtype=BF16)
        if "storage_dtype" in m:
            tr.enable_layerwise_casting(storage_dtype=getattr(torch, m["storage_dtype"]), compute_dtype=BF16)
        self.transformer = tr.to(device).eval().requires_grad_(False)
        self.fused = "storage_dtype" not in m  # the 14B runs cond and uncond one after the other (activation memory)

    def shift(self, s, hw=None):
        return static_shift(s, self.m["shift"])

    def unshift(self, sigma, hw=None):
        return static_unshift(sigma, self.m["shift"])

    def native(self, n, hw=None):
        return [self.shift(s) for s in linspace(1.0, 0.0, n + 1)]

    def velocity(self, y, t, cond, branch="guided"):
        b = len(y)

        def call(x, ts, e):
            return self.transformer(hidden_states=x.to(BF16), timestep=ts, encoder_hidden_states=e[0],
                                    return_dict=False)[0].float()

        ts = torch.full((b,), t * 1000.0, device=y.device, dtype=torch.float32)
        ec, eu = (cond["cond"].expand(b, -1, -1),), (cond["uncond"].expand(b, -1, -1),)
        return guided(call, y, ts, ec, eu, branch, self.m["cfg"], self.fused)


BACKBONES = {"flux": FluxBackbone, "sd35": SD35Backbone, "wan": WanBackbone}


# ---- the sampler -----------------------------------------------------------------------------------------------

class Preflop:
    def __init__(self, cfg: dict | str, device="cuda", resident_text=False):
        """resident_text: keep the text encoders on the card and never park the transformers (needs the memory for
        both, e.g. an fp8-stored FLUX transformer on a 32 GB card); default parks them around every encode."""
        self.cfg = load_config(cfg) if isinstance(cfg, str) else cfg
        self.resident_text = resident_text
        self.levels, self.device, self.family = self.cfg["levels"], torch.device(device), self.cfg["family"]
        self.backbones = {k: BACKBONES[self.family](m, self.device) for k, m in self.cfg["models"].items()}
        self.repo = next(iter(self.cfg["models"].values()))["repo"]  # text encoder and VAE come from the first model
        self.hand_map, self.prefix_state, self._text = None, None, None
        self.vae = self._load_vae()

    def _load_vae(self):
        from diffusers import AutoencoderKL, AutoencoderKLWan

        if self.family == "wan":
            return AutoencoderKLWan.from_pretrained(self.repo, subfolder="vae", torch_dtype=torch.float32).to(self.device).eval()
        vae = AutoencoderKL.from_pretrained(self.repo, subfolder="vae", torch_dtype=BF16).to(self.device).eval()
        vae.enable_slicing()
        if self.family == "sd35":
            vae.enable_tiling()
        return vae

    # -- text ---------------------------------------------------------------------------------------------------
    @contextmanager
    def _parked(self):
        """Move the transformers to the CPU (text encoders / big VAE decodes need the card), then back."""
        if self.resident_text:
            yield
            return
        for b in self.backbones.values():
            b.transformer.to("cpu")
        torch.cuda.empty_cache()
        try:
            yield
        finally:
            for b in self.backbones.values():
                b.transformer.to(self.device)

    def _encoders(self):
        """The text-encoder holder (CPU resident, a module or a pipeline without transformer / VAE)."""
        if self._text is None:
            if self.family == "wan":
                from transformers import AutoTokenizer, UMT5EncoderModel

                self._tok = AutoTokenizer.from_pretrained(self.repo, subfolder="tokenizer")
                self._text = UMT5EncoderModel.from_pretrained(self.repo, subfolder="text_encoder", torch_dtype=BF16).eval()
            else:
                from diffusers import FluxPipeline, StableDiffusion3Pipeline

                pipe = FluxPipeline if self.family == "flux" else StableDiffusion3Pipeline
                self._text = pipe.from_pretrained(self.repo, transformer=None, vae=None, torch_dtype=BF16)
        return self._text

    @torch.no_grad()
    def encode(self, prompt: str) -> dict:
        dev, n = self.device, self.cfg["defaults"]["text_tokens"]
        enc = self._encoders()
        with self._parked():
            enc.to(dev)
            if self.family == "flux":
                e, p, _ = enc.encode_prompt(prompt=prompt, prompt_2=prompt, device=dev, max_sequence_length=n)
                k = len(enc.tokenizer_2(prompt, max_length=n, truncation=True).input_ids)  # caption tokens incl. </s>
                out = {"main": dict(embeds=e, pooled=p, text_ids=torch.zeros(n, 3, device=dev, dtype=e.dtype), n_text=k)}
            elif self.family == "sd35":
                def embed(x):
                    e, _, p, _ = enc.encode_prompt(prompt=x, prompt_2=None, prompt_3=None, device=dev,
                                                   do_classifier_free_guidance=False, max_sequence_length=n)
                    return e, p
                (e, p), (eu, pu) = embed(prompt), embed(self.cfg["models"]["main"]["negative_prompt"])
                out = {"main": dict(embeds=e, pooled=p, embeds_u=eu, pooled_u=pu)}
            else:
                from diffusers.pipelines.wan.pipeline_wan import prompt_clean

                def embed(x):  # zero-pad the valid tokens to n
                    t = self._tok([prompt_clean(x)], padding="max_length", max_length=n, truncation=True,
                                  return_attention_mask=True, return_tensors="pt")
                    k = int(t.attention_mask.sum())
                    e = enc(t.input_ids.to(dev), t.attention_mask.to(dev)).last_hidden_state[:, :k]
                    return torch.cat([e, e.new_zeros(1, n - k, e.shape[-1])], 1)
                c = embed(prompt)
                out = {k: dict(cond=c, uncond=embed(m["negative_prompt"])) for k, m in self.cfg["models"].items()}
            if not self.resident_text:
                enc.to("cpu")
        return out

    # -- noise and grids ----------------------------------------------------------------------------------------
    def noise(self, seed) -> torch.Tensor:
        h, w = self.levels[0]["latent"]
        frames = (self.cfg["defaults"]["frames"] - 1) // 4 + 1 if "frames" in self.cfg["defaults"] else None
        shape = (16, frames, h, w) if frames else (16, h, w)
        seeds = [seed] if isinstance(seed, int) else seed
        return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(s)) for s in seeds]).to(self.device)

    def bb(self, i: int) -> Backbone:
        return self.backbones[self.levels[i]["model"]]

    def native_sigmas(self) -> list[float]:
        return self.bb(0).native(self.cfg["defaults"]["steps"], self.levels[0]["latent"])

    def cond_at(self, cond, i: int) -> dict:
        """Conditioning of level i. A level with "text_tokens" (FLUX) sees only the first max(text_tokens, caption tokens)
        T5 tokens: FLUX puts every text token at position 0, so the prefix is a valid shorter conditioning."""
        c, T = cond[self.levels[i]["model"]], self.levels[i].get("text_tokens")
        if T is None:
            return c
        T = max(T, c["n_text"])
        return {**c, "embeds": c["embeds"][:, :T], "text_ids": c["text_ids"][:T]}

    def stages(self, counts) -> list[tuple[int, int]]:
        assert len(counts) == len(self.levels), f"need {len(self.levels)} counts, got {len(counts)}"
        return [(i, n) for i, n in enumerate(counts) if n > 0]

    # -- sampling -----------------------------------------------------------------------------------------------
    @staticmethod
    def _step(bb, c, y, a, b, grad):
        """Euler step from time a to b; returns (y_b, z0_hat = y_a - a v)."""
        v = checkpoint(bb.velocity, y, a, c, use_reentrant=False) if grad else bb.velocity(y, a, c)
        return y + (b - a) * v, y - a * v

    @torch.no_grad()
    def prefix(self, cond, noise, n: int, start=None, return_x0=False):
        """n native full-res steps from the noise (or from start = (k, z_k[, z0_hat]), k <= n).
        With return_x0, returns (z_n, z0_hat of the last step run); z0_hat is None if no step ran."""
        k, y, z0 = (*start, None)[:3] if start else (0, noise, None)
        bb, g = self.bb(0), self.native_sigmas()
        bb.set_lora(False)
        for a, b in zip(g[k:n], g[k + 1:n + 1]):
            y, z0 = self._step(bb, cond[self.levels[0]["model"]], y, a, b, False)
        return (y, z0) if return_x0 else y

    def full(self, cond, noise, state=None) -> torch.Tensor:
        return self.prefix(cond, noise, self.cfg["defaults"]["steps"], start=state)

    def preview(self, cond, noise, counts, method="dct", state=None, grad=False, hand=None, lora_steps=None):
        """Run the multi-scale schedule; returns (clean latent at the endpoint, endpoint level index).
        The full-res prefix state (k, z_k, z0_hat) is left in self.prefix_state; state may be (k, z_k[, z0_hat])."""
        st, n0, native = self.stages(counts), counts[0], self.native_sigmas()
        k, y, z0 = (*state, None)[:3] if state else (0, noise, None)
        assert k <= n0, f"state after {k} steps, schedule has {n0} full-res steps"
        self.prefix_state, t, left, done = (k, y, z0), 1.0, sum(counts[1:]), 0
        limit = {None: left, "half": math.ceil(left / 2)}.get(lora_steps, lora_steps)  # LoRA budget in low-res steps
        with torch.set_grad_enabled(grad):
            for i, n in st:
                bb, c, size = self.bb(i), self.cond_at(cond, i), tuple(self.levels[i]["latent"])
                if i == 0:
                    g, j0 = native[:n + 1], k
                else:
                    y, t = (hand if hand and tuple(y.shape[-2:]) != size else
                            lambda y, t, z0, size: handover(y, t, size, method, noise))(y, t, z0, size)
                    g, j0 = grid(lambda s: bb.shift(s, size), lambda s: bb.unshift(s, size), t, n, left), 0
                    left -= n
                for a, b in zip(g[j0:-1], g[j0 + 1:]):
                    bb.set_lora(i > 0 and done < limit)
                    y, z0 = self._step(bb, c, y, a, b, grad)
                    done += i > 0
                t = g[-1]
                if i == 0:
                    self.prefix_state = (n, y, z0)
        return y, st[-1][0]

    # -- decoding and the high-level call -----------------------------------------------------------------------
    def decode(self, z, grad=False) -> torch.Tensor:
        """Model-space latent -> [B, 3, H, W] (images) or [B, 3, F, H, W] (video) in [0, 1]."""
        with torch.set_grad_enabled(grad):
            c = self.vae.config
            if self.family != "wan":
                img = self.vae.decode((z / c.scaling_factor + c.shift_factor).to(BF16), return_dict=False)[0]
                return (img.float() / 2 + 0.5).clamp(0, 1)
            mean = torch.tensor(c.latents_mean, device=z.device).view(1, 16, 1, 1, 1)
            std = torch.tensor(c.latents_std, device=z.device).view(1, 16, 1, 1, 1)
            x = z.float() * std + mean
            with self._parked() if z.shape[-1] >= 156 else nullcontext():  # 720p: the VAE needs the card
                v = torch.cat([self.vae.decode(x[i:i + 1], return_dict=False)[0] for i in range(len(x))])
            return (v.clamp(-1, 1) + 1) / 2

    def generate(self, prompt, seed=0, speedup=None, method=None, trained=False, full=False, counts=None,
                 cond=None) -> dict:
        """Preview (and optionally the finished generation) for one prompt and one or several seeds.

        `counts` overrides the schedule table; `cond` (from encode) skips the text encoding, which then is not in
        `seconds`. Returns dict(preview, state, level, full, counts, seconds)."""
        d, t0 = self.cfg["defaults"], time.time()
        key = f"{float(speedup or d['speedup']):g}"
        counts = counts or self.cfg["schedules"]["trained" if trained else "free"][key]["steps"]
        with torch.no_grad():
            cond, noise = cond or self.encode(prompt), self.noise(seed)
            y, lev = self.preview(cond, noise, counts, method or d["method"],
                                  hand=self.hand_map if trained else None,
                                  lora_steps=self.cfg["train"].get("lora_steps") if trained else 0)  # 0: LoRA off
            out = dict(preview=self.decode(y), state=self.prefix_state, level=self.levels[lev]["name"],
                       full=None, counts=list(counts))
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            out["seconds"] = time.time() - t0
            if full:
                out["full"] = self.decode(self.full(cond, noise, out["state"]))
        return out

    def load_lora(self, path: str) -> None:
        from preflop.finetune import Folded, load_lora

        bb = self.bb(len(self.levels) - 1)  # the model that runs the low-resolution levels
        load_lora(bb, path)
        if self.cfg["train"].get("lora_steps") is None and "storage_dtype" not in bb.m:  # on for every low-res step
            bb.folded = Folded(bb.transformer, bb.m["repo"])

    def load_map(self, path: str) -> None:
        from preflop.finetune import HandMap

        self.hand_map = HandMap.load(path, self.device).eval()


def save_media(x: torch.Tensor, path: str, fps: int = 16) -> None:
    """png for an image [(1,) 3, H, W], mp4 for a video [(1,) 3, F, H, W]; x in [0, 1]."""
    x = (x.detach().float().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".mp4"):
        import imageio

        v = x[0] if x.dim() == 5 else x
        imageio.mimwrite(path, list(v.permute(1, 2, 3, 0).numpy()), fps=fps, codec="libx264", quality=8,
                         macro_block_size=1)
    else:
        from PIL import Image

        Image.fromarray((x[0] if x.dim() == 4 else x).permute(1, 2, 0).numpy()).save(path)
