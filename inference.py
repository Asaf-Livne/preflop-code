"""Preview (and optionally finish or score) generations.

    python inference.py --model flux1-dev --prompt "a red fox in snow" --seed 0 1 2 --speedup 5 --full
    python inference.py --model wan21-1.3b --prompt "..." --steps 6 3 6 0 --method renoise
    python inference.py --model flux1-dev --prompt "..." --lora runs/flux/lora --map runs/flux/map.pt
    python inference.py --model flux1-dev --prompts prompts.json --seed 0 1 --speedup 5 --score

Prompts: --prompt (one or more), --prompts FILE (.txt one per line; .json list of strings or of {"prompt", "seed"}).
--seed applies to every prompt without its own seed; the seeds of one prompt run as one batch.
With --score every item is also generated from scratch in full (the reference, timed like the preview, text encoding
excluded), the preview is scored against it and <out>/scores.jsonl and scores_summary.json are written.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from preflop.pipeline import Preflop, save_media


def read_items(args) -> dict[str, list[int]]:
    """{prompt: [seeds]} in order, from --prompt / --prompts and --seed."""
    entries = [(p, None) for p in args.prompt or []]
    if args.prompts:
        f = Path(args.prompts)
        raw = json.loads(f.read_text()) if f.suffix == ".json" else [l.strip() for l in f.read_text().splitlines() if l.strip()]
        entries += [(r, None) if isinstance(r, str) else (r["prompt"], r.get("seed")) for r in raw]
    assert entries, "give --prompt or --prompts"
    items: dict[str, list[int]] = {}
    for prompt, seed in entries:
        seeds = items.setdefault(prompt, [])
        seeds += [s for s in ([seed] if seed is not None else args.seed) if s not in seeds]
    return items


def timed(fn):
    """(result, seconds) of fn() with the GPU synchronised on both sides."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", default="flux1-dev", help="name of a schedules/*.json, or a path to one")
p.add_argument("--prompt", nargs="+", help="one or more prompts")
p.add_argument("--prompts", help=".txt (one prompt per line) or .json (strings or {prompt, seed})")
p.add_argument("--seed", type=int, nargs="+", default=[0])
p.add_argument("--speedup", help="key of the schedule table (default: the config's)")
p.add_argument("--steps", type=int, nargs="+", help="explicit step counts, one per level (overrides --speedup)")
p.add_argument("--method", choices=["dct", "renoise", "aliased"], help="hand-over operator (default: the config's)")
p.add_argument("--lora", help="trained LoRA directory (switches to the trained schedules)")
p.add_argument("--map", help="trained hand-over map")
p.add_argument("--full", action="store_true", help="also finish the generation from the saved full-resolution state")
p.add_argument("--score", action="store_true", help="generate the full reference from scratch and score the previews")
p.add_argument("--out", default="outputs")
args = p.parse_args()

items = read_items(args)
pf = Preflop(args.model)
if args.lora:
    pf.load_lora(args.lora)
if args.map:
    pf.load_map(args.map)

video = pf.cfg["family"] == "wan"
fps, ext, names = pf.cfg["defaults"].get("fps", 16), "mp4" if video else "png", [l["name"] for l in pf.levels]
out_dir, pending = Path(args.out), []  # pending: what to score once the generator is off the card
if args.score:
    first = next(iter(items.items()))  # one untimed preview, so kernel warm-up does not count against the first batch
    pf.generate(first[0], seed=first[1], speedup=args.speedup, method=args.method, trained=bool(args.lora), counts=args.steps)

for pi, (prompt, seeds) in enumerate(items.items()):
    cond = pf.encode(prompt)
    kw = dict(seed=seeds, speedup=args.speedup, method=args.method, trained=bool(args.lora), counts=args.steps, cond=cond)
    if args.score:  # the reference: the full generation from scratch, timed like the preview
        with torch.no_grad():
            full, t_full = timed(lambda: pf.decode(pf.full(cond, pf.noise(seeds))))
        out = pf.generate(prompt, **kw)
        for bb in pf.backbones.values():  # unfold a folded LoRA now, outside the next timed reference
            bb.set_lora(False)
    else:
        out = pf.generate(prompt, full=args.full, **kw)
        full, t_full = out["full"], None
    t_prev = out["seconds"]
    sched = " > ".join(f"{n}x{c}" for n, c in zip(names, out["counts"]) if c)
    print(f"[{pi + 1}/{len(items)}] {prompt[:60]!r} seeds {seeds}: {sched} (preview at {out['level']}), "
          f"preview {'x'.join(str(s) for s in out['preview'].shape[2:])}, {t_prev:.1f} s")
    tag = f"p{pi}_" if len(items) > 1 else ""
    for key, x in (("preview", out["preview"]), ("full", full)):
        for i, seed in (enumerate(seeds) if x is not None else []):
            path = out_dir / f"{pf.cfg['name']}_{tag}seed{seed}_{key}.{ext}"
            save_media(x[i:i + 1], str(path), fps=fps)
            print("wrote", path)
    if args.score:
        for i, seed in enumerate(seeds):
            pending.append((dict(prompt=prompt, seed=seed, counts=out["counts"], level=out["level"], t_preview=t_prev,
                                 t_full=t_full, speedup=t_full / t_prev), out["preview"][i].cpu(), full[i].cpu()))

if args.score:  # score after generation: the metric models and the generator need not share the card
    from preflop.metrics import Metrics

    name, size = pf.cfg["name"], pf.cfg["defaults"]["eval"]
    del pf
    gc.collect()
    torch.cuda.empty_cache()
    metrics = Metrics(Metrics.VIDEO if video else Metrics.IMAGE + ["imagereward_ref"], size=size)
    records = []
    for rec, prev, ref in pending:
        rec.update(metrics(prev, ref, prompt=rec["prompt"], cache={}))
        records.append(rec)
        print(f"  {rec['prompt'][:40]!r} seed {rec['seed']}: {rec['speedup']:.2f}x ({rec['t_full']:.1f} s / "
              f"{rec['t_preview']:.1f} s) " + " ".join(f"{k} {rec[k]:.4f}" for k in metrics.names if k in rec))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    cols = ["speedup", "t_preview", "t_full"] + [k for k in metrics.names if k in records[0]]
    mean = {k: float(np.mean([r[k] for r in records])) for k in cols}
    (out_dir / "scores_summary.json").write_text(json.dumps(dict(n=len(records), model=name, mean=mean), indent=1))
    print(f"\nmean over {len(records)} items")
    for k, v in mean.items():
        print(f"  {k:16s} {v:.4f}")
