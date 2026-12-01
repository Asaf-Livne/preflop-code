"""Train the LoRA (and, for images, the residual hand-over map) on the model's own full-resolution generations.

  python train.py --model flux1-dev --prompts prompts.txt --out runs/flux          # harvest, then fit
  python train.py --model wan21-1.3b --prompts prompts.txt --out runs/wan fit      # only one stage

harvest  native full-res generations per prompt (path: states x_0..x_K + image; commutator: every state and both
         velocities with t >= t_min) and the text conditioning, written to <out>/items/.
fit      path loss (images) or commutator loss (video); saves EMA checkpoints <out>/ckpt_*/ and <out>/final/.
"""
import argparse
import zlib
from pathlib import Path

import numpy as np
import torch

from preflop.finetune import (EMA, HandMap, add_lora, commutator_loss, lr_lambda, path_loss, save_lora)
from preflop.pipeline import Preflop, load_config


def to(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to(v, device) for k, v in obj.items()}
    return type(obj)(to(v, device) for v in obj) if isinstance(obj, (list, tuple)) else obj


@torch.no_grad()
def harvest(pf, cfg, prompts, out):
    tc = cfg["train"]
    (out / "items").mkdir(parents=True, exist_ok=True)
    K = max(n[0] for n in train_schedules(cfg))
    for i, prompt in enumerate(prompts[: tc["items"]]):
        f = out / "items" / f"{i:05d}.pt"
        if f.exists():
            continue
        seed = zlib.crc32(f"{i:05d}".encode())
        cond, noise = pf.encode(prompt), pf.noise(seed)
        if tc["loss"] == "path":
            states = [noise]
            for k in range(1, K + 1):                      # native steps one at a time, keeping every state
                states.append(pf.prefix(cond, noise, k, start=(k - 1, states[-1])))
            img = pf.decode(pf.full(cond, noise, state=(K, states[-1])))
            item = dict(states=torch.cat(states).cpu(), image=(img.clamp(0, 1) * 255).round().byte().cpu(), seed=seed)
        else:
            name = cfg["levels"][1]["model"]
            bb, w, x = pf.backbones[name], cfg["models"][name]["cfg"], noise
            sig, xs, vcs, vus, ts = pf.native_sigmas(), [], [], [], []
            for s, s2 in zip(sig[:-1], sig[1:]):
                vc, vu = (bb.velocity(x, s, cond[name], b) for b in ("cond", "uncond"))
                if s >= tc["t_min"]:
                    for lst, a in ((xs, x), (vcs, vc), (vus, vu)):
                        lst.append(a[0].cpu())
                    ts.append(s)
                x = x + (s2 - s) * (vu + w * (vc - vu))
            item = dict(x=torch.stack(xs), vc=torch.stack(vcs), vu=torch.stack(vus), t=torch.tensor(ts))
        torch.save(dict(item, cond=to(cond, "cpu")), f)
        print(f"harvested {f.name}", flush=True)


def train_schedules(cfg) -> list:
    """The schedules a path-loss rollout draws from: cfg["train"]["schedules"], else the trained table."""
    return cfg["train"].get("schedules") or [s["steps"] for s in cfg["schedules"]["trained"].values()]


def entry(states, k, sig, dev):
    """(k, x_k, z0_hat): the clean guess of update k-1 is recovered from the two stored Euler states (none at k = 0)."""
    xk = states[k][None].to(dev)
    if k == 0:
        return (0, xk)
    xp = states[k - 1][None].to(dev)
    return (k, xk, xp - sig[k - 1] * (xk - xp) / (sig[k] - sig[k - 1]))


def fit_path(pf, cfg, out, a):
    import lpips

    tc, dev = cfg["train"], pf.device
    bb = pf.backbones[cfg["levels"][1]["model"]]
    bb.transformer.enable_gradient_checkpointing()
    pf.vae.enable_gradient_checkpointing()                      # the loss backpropagates through the decoder
    lora, hand = add_lora(bb, tc["lora_rank"], tc["lora_alpha"], tc["lora_targets"]), HandMap().to(dev)
    groups = [list(hand.parameters()), lora]                    # clipped separately
    params = groups[0] + groups[1]
    opt = torch.optim.AdamW([dict(params=groups[0], lr=tc["lr_map"]), dict(params=groups[1], lr=tc["lr_lora"])],
                            betas=(0.9, 0.999), weight_decay=0.0)
    n = a.updates or tc["updates"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, tc["warmup"], n, tc["lr_floor"]))
    ema, rng, sig = EMA(params, tc["ema"]), np.random.default_rng(a.seed), pf.native_sigmas()
    lp = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval().requires_grad_(False)
    files, scheds = sorted((out / "items").glob("*.pt")), train_schedules(cfg)
    for u in range(1, n + 1):
        opt.zero_grad(set_to_none=True)
        stats = []
        for _ in range(tc["micro"]):
            item = torch.load(files[rng.integers(len(files))], map_location="cpu")
            counts = scheds[rng.integers(len(scheds))]
            state = entry(item["states"], counts[0], sig, dev)
            loss, l_p, l_1 = path_loss(pf, to(item["cond"], dev), state, counts, item["image"].float().div(255).to(dev),
                                       hand, lp, tc["l1_weight"], tc["lora_steps"], pf.noise(item["seed"]))
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            grads = [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]
            if not all(torch.isfinite(g).all() for g in grads):
                continue
            for g_set in (grads[:len(groups[0])], grads[len(groups[0]):]):              # per-rollout clip, per group
                scale = min(1.0, tc["clip"] / (torch.sqrt(sum(g.pow(2).sum() for g in g_set)).item() + 1e-12))
                for g in g_set:
                    g.mul_(scale / tc["micro"])
            for p, g in zip(params, grads):
                p.grad = g if p.grad is None else p.grad + g
            stats.append((l_p.item(), l_1.item()))
        if not stats:
            continue
        norms = [torch.nn.utils.clip_grad_norm_(g, tc["clip"]) for g in groups]
        if all(torch.isfinite(x) for x in norms):
            opt.step()
        sched.step()
        ema.update(params)
        print(f"u{u}: lpips {np.mean([s[0] for s in stats]):.4f} l1 {np.mean([s[1] for s in stats]):.4f} "
              f"|g| map {norms[0]:.3g} lora {norms[1]:.3g}", flush=True)
        if u % a.save_every == 0 or u == n:
            with ema.applied(params):
                for d in (out / f"ckpt_{u:06d}", out / "final"):
                    save_lora(bb, d)
                    hand.save(d / "map.pt")


def fit_commutator(pf, cfg, out, a):
    tc, dev = cfg["train"], pf.device
    name = cfg["levels"][1]["model"]
    bb = pf.backbones[name]
    bb.transformer.enable_gradient_checkpointing()
    params = add_lora(bb, tc["lora_rank"], tc["lora_alpha"], tc["lora_targets"])
    levels, rng = {l["name"]: tuple(l["latent"]) for l in cfg["levels"]}, np.random.default_rng(a.seed)
    files = sorted((out / "items").glob("*.pt"))
    ts = [torch.load(f, mmap=True, map_location="cpu")["t"] for f in files]
    idx = [(i, j) for i, t in enumerate(ts) for j in range(len(t))]
    w = np.array([float(ts[i][j]) ** tc["t_power"] for i, j in idx])
    w /= w.sum()
    g = cfg["models"][name]["cfg"]
    p_uncond = (g - 1) ** 2 / ((g - 1) ** 2 + g ** 2)         # the branches' share of the guided update
    u = 0
    for stage in tc["stages"]:  # e.g. 240p first, then cycling 384p / 320p / 240p; each stage warm-starts the LoRA
        n, sizes = a.updates or stage["updates"], [levels[k] for k in stage["levels"]]
        opt = torch.optim.AdamW(params, lr=tc["lr_lora"], betas=(0.9, 0.999), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, tc["warmup"], n, tc["lr_floor"]))
        for k in range(n):
            u, size, losses = u + 1, sizes[k % len(sizes)], []
            for _ in range(tc["batch"]):
                i, j = idx[rng.choice(len(idx), p=w)]
                item = torch.load(files[i], mmap=True, map_location="cpu")
                branch = "uncond" if rng.random() < p_uncond else "cond"
                v = item["vu" if branch == "uncond" else "vc"][j]
                loss = commutator_loss(bb, to(item["cond"][name], dev), item["x"][j][None].to(dev), v[None].to(dev),
                                       float(item["t"][j]), size, branch)
                (loss / tc["batch"]).backward()
                losses.append(loss.item())
            norm = torch.nn.utils.clip_grad_norm_(params, tc["clip"])
            if torch.isfinite(norm):
                opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            print(f"u{u} {'/'.join(stage['levels'])}: loss {np.mean(losses):.4f} |g| {norm:.3g}", flush=True)
            if u % a.save_every == 0 or k == n - 1:
                save_lora(bb, out / f"ckpt_{u:06d}")
                save_lora(bb, out / "final")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", choices=["harvest", "fit", "all"], default="all")
    ap.add_argument("--model", required=True, help="flux1-dev, sd35-large, wan21-1.3b or a schedule JSON")
    ap.add_argument("--prompts", help="text file, one prompt per line (harvest)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=0, help="override the number of updates (per stage for the commutator loss)")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg, out = load_config(a.model), Path(a.out)
    pf = Preflop(cfg)
    if a.stage in ("harvest", "all"):
        harvest(pf, cfg, Path(a.prompts).read_text().splitlines(), out)
    if a.stage in ("fit", "all"):
        (fit_path if cfg["train"]["loss"] == "path" else fit_commutator)(pf, cfg, out, a)
