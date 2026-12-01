"""The paper's preview-quality metrics, ported from the code that produced its tables.

Previews and references are float [0, 1], [3, H, W] (image) or [3, F, H, W] (video). The reference is the full output
at full resolution. As in the paper, both are area-downscaled to the evaluation size (`size`: 512 x 512 for images,
240 x 416 for Wan2.1-1.3B, 480 x 832 for Wan2.1-14B), or the reference to the preview's size when `size` is None.
Both sides are rounded to 8 bit first (the paper scored PNG / mp4 files). Lower is closer for dreamsim and lpips,
higher for diffsim, vj_patch and videomae. Heavy models load lazily, once per Metrics object.
"""
from __future__ import annotations

import os

import zlib

import numpy as np
import torch
import torch.nn.functional as F

VJEPA = "facebook/vjepa2-vitl-fpc64-256"
VMAE = "MCG-NJU/videomae-base"
SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def q8(x) -> torch.Tensor:
    """Round to 8 bit, returned as float in [0, 1]."""
    return (x.float().clamp(0, 1) * 255).round() / 255


def area(x, size):
    """Area resize of [N, 3, H, W] (no-op at the target size)."""
    return x if tuple(x.shape[-2:]) == tuple(size) else F.interpolate(x, size=tuple(size), mode="area")


def fit(x, size):
    """8-bit [F, 3, H, W] to `size`: a single image by PIL BOX (the paper's table path), video frames by area."""
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    if len(x) > 1:
        return q8(area(x, size))
    from PIL import Image

    im = np.asarray(_pil(x).resize((size[1], size[0]), Image.BOX), dtype=np.float32) / 255
    return torch.from_numpy(im).permute(2, 0, 1)[None].to(x.device)


def _frames(x) -> torch.Tensor:
    """[3, H, W] or [3, F, H, W] -> [F, 3, H, W]."""
    return x[None] if x.ndim == 3 else x.permute(1, 0, 2, 3)


def _pil(x):
    """[1, 3, H, W] in [0, 1] -> PIL image."""
    from PIL import Image

    return Image.fromarray((x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))


# ---- the metric bundle ----------------------------------------------------------------------------------------------
class Metrics:
    IMAGE = ["imagereward", "dreamsim", "diffsim", "lpips"]
    VIDEO = ["vj_patch", "videomae", "lpips", "videoreward"]
    EXTRA = ["imagereward_ref"]

    def __init__(self, names: list[str], device="cuda", size=None):
        bad = set(names) - set(self.IMAGE + self.VIDEO + self.EXTRA)
        assert not bad, f"unknown metrics {bad}"
        self.names, self.dev, self.net, self.size = list(names), device, {}, size and tuple(size)
        has = lambda *k: any(n in names for n in k)
        if has("dreamsim"):
            self._dreamsim()
        if has("diffsim"):
            self._diffsim()
        if has("lpips"):
            self._load_lpips()
        if has("imagereward", "imagereward_ref"):
            self._imagereward()
        if has("vj_patch"):
            self._vjepa()
        if has("videomae"):
            self._videomae()
        if has("videoreward"):
            self._videoreward()

    # -- model loading --------------------------------------------------------------------------------------------
    def _dreamsim(self):
        """DreamSim 0.2.x pretrained ensemble with its own preprocessing (bss_paper_rescore.py:46); distance = 1 - cosine
        of the concatenated embeddings (bss.py:229-236, checked there against the model's forward)."""
        from dreamsim import dreamsim

        cache = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "dreamsim")
        self.net["dreamsim"] = dreamsim(pretrained=True, device=self.dev, cache_dir=cache)  # not ./models

    def _load_lpips(self):
        """LPIPS-Alex v0.1, spatial map mean, inputs in [-1, 1] (sl_metrics.py:lpips, TeaCache's protocol)."""
        import lpips

        self.net["lpips"] = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(self.dev).eval().requires_grad_(False)

    def _imagereward(self):
        """ImageReward-v1.0 `score(prompt, PIL)` on the image at its native size (own 224 resize and crop; ir450.py)."""
        import transformers.modeling_utils as mu, transformers.pytorch_utils as pu
        for n in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
            if not hasattr(mu, n):  # ImageReward's BLIP imports these from their pre-4.x location
                setattr(mu, n, getattr(pu, n))
        import ImageReward as RM

        self.net["ir"] = RM.load("ImageReward-v1.0", device=self.dev)

    def _vjepa(self):
        from transformers import AutoModel

        self.net["vj"] = AutoModel.from_pretrained(VJEPA, dtype=torch.bfloat16).to(self.dev).eval()

    def _videomae(self):
        """VideoMAE-base with the checkpoint's q/v attention biases copied in by hand: recent transformers drops them
        silently (bssw_heldout_cheap.py:41). Keys that already match are left as loaded."""
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoModel

        m = AutoModel.from_pretrained(VMAE, dtype=torch.float32)
        ck, sd = load_file(hf_hub_download(VMAE, "model.safetensors")), m.state_dict()
        for k in sd:
            if k.endswith("attention.attention.query.bias") or k.endswith("attention.attention.value.bias"):
                src = "videomae." + k.replace("query.bias", "q_bias").replace("value.bias", "v_bias")
                sd[k] = ck[src].to(sd[k].dtype)
            elif k.endswith("attention.attention.key.bias"):
                sd[k] = torch.zeros_like(sd[k])
        m.load_state_dict(sd, strict=True)
        self.net["vmae"] = m.to(self.dev, torch.bfloat16).eval().requires_grad_(False)

    def _videoreward(self):
        """VideoReward Overall (VideoAlign, Liu et al. 2025; videoreward/k7.py): 2 fps frames of the clip given its prompt."""
        from . import videoreward

        self.net["videoreward"] = videoreward.load(self.dev)

    def _diffsim(self):
        """DiffSim-S (Song et al., ICCV 2025; showlab/DiffSim) in the paper's fixed setting (elor_metrics.py:DiffSimScorer):
        SD 1.5 fp16, self-attention of up_blocks[1] (U0), timestep index 500 of 1000, CFG batch (uncond, cond)."""
        from diffusers import StableDiffusionPipeline
        from huggingface_hub import snapshot_download

        path = snapshot_download(SD15, allow_patterns=["*.json", "*.txt", "**/*.fp16.safetensors"],
                                 ignore_patterns=["safety_checker/*"])
        pipe = StableDiffusionPipeline.from_pretrained(path, torch_dtype=torch.float16, variant="fp16",
                                                       safety_checker=None, requires_safety_checker=False).to(self.dev)
        attn = pipe.unet.up_blocks[1].attentions[-1].transformer_blocks[-1].attn1
        attn.stores = None

        def hook(m, args):  # q, k, v of the self-attention, head-split [B, heads, N, d] (hacked_attn.py)
            h = args[0]
            sp = lambda t: t.view(h.shape[0], -1, m.heads, t.shape[-1] // m.heads).transpose(1, 2)
            m.stores = [sp(m.to_q(h)), sp(m.to_k(h)), sp(m.to_v(h))]

        attn.register_forward_pre_hook(hook)
        pipe.scheduler.set_timesteps(1000, device=self.dev)
        self.net["diffsim"] = (pipe, attn)

    # -- per-metric helpers ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def _vj_tokens(self, x):
        """V-JEPA 2 tokens of x [F, 3, H, W]: <= 64 evenly spaced frames (even count), whole frames to 256 x 256
        (video_sim.py:vjepa_tokens)."""
        n = len(x)
        t = min(n, 64) - min(n, 64) % 2
        idx = torch.linspace(0, n - 1, t).round().long() if n > t else torch.arange(t)
        y = F.interpolate(x[idx], size=(256, 256), mode="area" if x.shape[-1] >= 256 else "bilinear")
        y = ((y - MEAN.to(y.device)) / STD.to(y.device))[None].to(torch.bfloat16)
        net = self.net["vj"]
        out = net.get_vision_features(pixel_values_videos=y) if hasattr(net, "get_vision_features") else \
            net(pixel_values_videos=y, skip_predictor=True).last_hidden_state
        return out[0].float()

    @torch.no_grad()
    def _vmae_tokens(self, x):
        """VideoMAE tokens [1568, 768] of x [F, 3, H, W]: 16 evenly spaced frames, bilinear 224 x 224 (bssw_heldout_cheap.py)."""
        idx = torch.linspace(0, len(x) - 1, 16).round().long()
        y = F.interpolate(x[idx], size=(224, 224), mode="bilinear", align_corners=False)
        y = ((y - MEAN.to(y.device)) / STD.to(y.device))[None].to(torch.bfloat16)
        return self.net["vmae"](pixel_values=y).last_hidden_state[0].float()

    @torch.no_grad()
    def _dreamsim_embed(self, x):
        model, pre = self.net["dreamsim"]
        return model.embed(pre(_pil(x)).to(self.dev)).float()

    @torch.no_grad()
    def _diffsim_feats(self, im, prompt, seed=None):
        """Q, K, V of the target layer for the PIL image im; one noise / VAE-sample draw per prompt (default seed: crc32
        of it; the paper's was crc32('iem:<item>'), pass `seed` to reproduce it)."""
        from diffusers.utils.torch_utils import randn_tensor
        from PIL import Image

        pipe, attn = self.net["diffsim"]
        seed = zlib.crc32(f"iem:{prompt}".encode()) & 0x7FFFFFFF if seed is None else seed
        im = im.convert("RGB").resize((512, 512), Image.LANCZOS)
        im = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        g = torch.Generator(self.dev).manual_seed(seed)
        lat = pipe.vae.encode(im.to(self.dev, torch.float16)).latent_dist.sample(generator=g) * pipe.vae.config.scaling_factor
        g = torch.Generator(self.dev).manual_seed(seed)
        t = pipe.scheduler.timesteps[500]
        noisy = pipe.scheduler.add_noise(lat, randn_tensor(lat.shape, generator=g, device=lat.device, dtype=lat.dtype), t)
        emb = pipe.encode_prompt(prompt, self.dev, 1, True)  # (cond, uncond, ...)
        emb = torch.cat([emb[1], emb[0]])
        pipe.unet(pipe.scheduler.scale_model_input(torch.cat([noisy] * 2), t), t, encoder_hidden_states=emb)
        return [s.clone() for s in attn.stores]

    @staticmethod
    def _diffsim_score(fa, fb) -> float:
        """Aligned attention score: each image's queries attend to the other's keys / values; cosine to its own attention."""
        sdpa = F.scaled_dot_product_attention
        cos = lambda a, b: F.cosine_similarity(a.reshape(1, -1).float(), b.reshape(1, -1).float())
        (qa, ka, va), (qb, kb, vb) = fa, fb
        return float((cos(sdpa(qa, kb, vb), sdpa(qa, ka, va)) + cos(sdpa(qb, ka, va), sdpa(qb, kb, vb))) / 2)

    @torch.no_grad()
    def _lpips_dist(self, a, b, chunk: int = 16) -> float:
        net = self.net["lpips"]
        return float(torch.cat([net(a[i:i + chunk] * 2 - 1, b[i:i + chunk] * 2 - 1).mean((1, 2, 3))
                                for i in range(0, len(a), chunk)]).mean())

    # -- the call -------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, preview, ref=None, prompt=None, cache: dict | None = None, ref_native=False) -> dict[str, float]:
        """Scores of one preview against its reference; `cache` holds reference-side features for one reference.
        ref_native: keep the reference at its own size (the search scores DreamSim this way) instead of area-downscaling."""
        cache, out, names = ({} if cache is None else cache), {}, self.names
        p = q8(_frames(preview.to(self.dev)))  # [F, 3, H, W]
        size = tuple(p.shape[-2:]) if self.size is None else \
            (tuple(min(a, b) for a, b in zip(self.size, p.shape[-2:])) if len(p) == 1 else self.size)  # images: never up
        p = fit(p, size)
        if "imagereward" in names:
            out["imagereward"] = float(self.net["ir"].score(prompt, _pil(p)))
        if "videoreward" in names and len(p) > 1:  # reference-free, at the evaluation size (the paper: the 416 x 240 files)
            from .videoreward import reward

            out["videoreward"] = reward(self.net["videoreward"], p, prompt)["Overall"]
        if ref is None:
            return {k: out[k] for k in names if k in out}
        key = ("ref", "native" if ref_native else size)
        if key not in cache:  # the reference at the evaluation size (or its own), 8-bit, plus its features
            r = q8(_frames(ref.to(self.dev)))
            r = r if ref_native else fit(r, size)
            assert len(r) == len(p), f"{len(p)} preview frames vs {len(r)} reference frames"
            cache[key] = dict(x=r)
        c = cache[key]
        r = c["x"]
        if "imagereward_ref" in names:
            out["imagereward_ref"] = c.setdefault("ir", float(self.net["ir"].score(prompt, _pil(r))))
        if "lpips" in names:
            out["lpips"] = self._lpips_dist(p, r)
        if "dreamsim" in names:
            e = c.setdefault("dreamsim", self._dreamsim_embed(r))
            out["dreamsim"] = float(1 - F.cosine_similarity(self._dreamsim_embed(p), e, dim=-1).mean())
        if "diffsim" in names:  # on the BOX-resized 8-bit images, as the paper's PIL path
            if ("diffsim", prompt) not in c:
                c[("diffsim", prompt)] = self._diffsim_feats(_pil(r), prompt)
            out["diffsim"] = self._diffsim_score(self._diffsim_feats(_pil(p), prompt), c[("diffsim", prompt)])
        if "vj_patch" in names:
            rt, pt = c.setdefault("vj", self._vj_tokens(r)), self._vj_tokens(p)
            out["vj_patch"] = float(F.cosine_similarity(rt, pt, dim=-1).mean())
        if "videomae" in names:
            rt = c.setdefault("vmae", self._vmae_tokens(r))
            out["videomae"] = float(F.cosine_similarity(rt, self._vmae_tokens(p), dim=-1).mean())
        return {k: out[k] for k in names if k in out}
