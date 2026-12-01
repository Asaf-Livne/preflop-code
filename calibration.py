"""Find the best preview schedules of a model on this GPU, by the procedure of the paper (preflop/search.py).

  python calibration.py --model flux1-dev --prompts prompts.txt --work runs/flux            # every stage, in order
  python calibration.py --model flux1-dev --prompts prompts.txt --work runs/flux --stage search --max-new 40
  python calibration.py ... --budgets 8 10 --tag _ext --max-new 40                          # extension, same archive

Stages (each resumable; files in --work):
  cost     time steps, decodes, resizes, hand-overs and the end-to-end calibration set   -> cost.json
  search   initial design, then random-forest / expected-improvement proposals           -> archive.jsonl
  pool     time the best schedules end to end (round robin with the full run), shortlist -> pool, timing_pool, refine plan
  refine   score the shortlist on the refine items                                       -> scores_refine.json
  lock     per budget the lowest refine L among schedules measured within the budget     -> LOCKED.json, --out
  confirm  score the locked schedules on the confirm items, re-time them                 -> confirm.json, --out
Models without refine items (Wan 1.3B) lock the search leaders; models without "timing" use the cost model for budgets.
Models with policy "each" (Wan 14B) run every stage once per budget, in --work/x<budget>/. The locked schedules go into a
copy of the model JSON (--out) under schedules.free; --tag suffixes the files of the stages after search.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np

from preflop import search as S
from preflop.pipeline import ROOT, Preflop, load_config

STAGES = ["cost", "search", "pool", "refine", "lock", "confirm"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="schedule JSON name (flux1-dev, sd35-large, wan21-1.3b, wan21-14b) or path")
    ap.add_argument("--prompts", required=True, help="text file, one prompt per line (the first ones are the search items)")
    ap.add_argument("--work", required=True, help="directory of archive, plans, scores, timings")
    ap.add_argument("--stage", nargs="+", default=["all"], choices=["all"] + STAGES)
    ap.add_argument("--budgets", type=float, nargs="+", help="target speed-ups (default: from the JSON)")
    ap.add_argument("--tag", default="", help="suffix of the pool / timing / refine / lock / confirm files (extensions)")
    ap.add_argument("--max-new", type=int, help="search: at most this many new schedules in this process")
    ap.add_argument("--trials", type=int, help="search: total schedules, init included (default: from the JSON)")
    ap.add_argument("--gpu-hours", type=float, help="search: GPU-hour allowance (default: from the JSON)")
    ap.add_argument("--cost-reps", type=int, help="repetitions of the cost stage (default: from the JSON, else 30)")
    ap.add_argument("--cache", help="directory of cached encodings, prefix states and references")
    ap.add_argument("--out", help="output JSON (default: schedules/<model>-calibrated.json)")
    a = ap.parse_args()

    cfg, work = load_config(a.model), Path(a.work)
    s = cfg["search"]
    s["trials"] = a.trials or s["trials"]
    out = Path(a.out) if a.out else ROOT / "schedules" / f"{cfg['name']}-calibrated.json"
    budgets = [int(b) if b == int(b) else b for b in (a.budgets or s["budgets"])]
    stages = STAGES if "all" in a.stage else [x for x in STAGES if x in a.stage]
    items, state = S.make_items(cfg, Path(a.prompts).read_text().splitlines()), {}
    measured = work / "cost.json"
    if measured.exists():
        cfg["cost"] = S.jload(measured)

    def pf():  # the models and the first prompt's encoding, loaded on first use
        if "pf" not in state:
            state["pf"] = Preflop(cfg, device="cuda")
            state["cond"] = state["pf"].encode(items["search"][0]["prompt"])
        return state["pf"], state["cond"]

    if "cost" in stages and ("cost" in a.stage or not measured.exists()):
        cfg["cost"] = measure_cost(pf()[0], a.cost_reps or s.get("cost_reps", 30))
        S.jsave(measured, cfg["cost"])
    each = s.get("policy") == "each"
    for b in [[v] for v in budgets] if each else [budgets]:
        run_stages(a, cfg, items, work / f"x{b[0]:g}" if each else work, b, stages, pf, out)


def run_stages(a, cfg, items, work, budgets, stages, pf, out):
    s, tag = cfg["search"], a.tag
    timed, refine = "timing" in s, s["items"]["refine"][0] > 0
    if "search" in stages:
        S.search(pf()[0], cfg, items, work, budgets, a.max_new, a.cache, a.gpu_hours)
    arc = S.read_jsonl(work / "archive.jsonl")
    if "pool" in stages and refine:
        if timed:
            pl = S.pool(cfg, arc, budgets)
            S.jsave(work / f"pool{tag}.json", pl)
            res = round_robin(pf()[0], pf()[1], ["REF"] + pl["keys"], s["timing"]["warm"], s["timing"]["pool_reps"], s["seed"])
            tm = dict(arms={k: v for k, v in res.items() if k != "REF"}, T30=res["REF"])
            S.jsave(work / f"timing_pool{tag}.json", tm)
            plan = S.shortlist(cfg, arc, budgets, tm)
        else:
            plan = dict(keys=[r["key"] for r in sorted(arc, key=lambda r: r["L"])[:s["shortlist"]["top"]]])
        S.jsave(work / f"refine{tag}.json", plan)
        print("refine plan:", plan["keys"])
    if "refine" in stages and refine:
        S.evaluate_split(pf()[0], cfg, items["refine"], S.jload(work / f"refine{tag}.json")["keys"],
                         work / f"scores_refine{tag}.json", a.cache)
    if "lock" in stages:
        keys = S.jload(work / f"refine{tag}.json")["keys"] if refine else None
        sc = S.jload(work / f"scores_refine{tag}.json") if refine else None
        locked = S.lock(cfg, arc, budgets, {k: sc[k] for k in keys} if refine else None,
                        S.jload(work / f"timing_pool{tag}.json") if timed else None)
        S.jsave(work / f"LOCKED{tag}.json", locked)
        write_out(cfg, out, locked)
        for v, r in locked.items():
            print(f"{v}x  {r['n']}  model speed-up {r['model_speedup']:.2f}  L {r['refine']['L']:+.4f}")
    if "confirm" in stages and s["items"]["confirm"][0] > 0:
        locked = S.jload(work / f"LOCKED{tag}.json")
        keys = sorted({r["key"] for r in locked.values()})
        prior = sorted((r for r in arc if str(r.get("role", "")).startswith("prior")), key=lambda r: r["L"])
        keys += [prior[0]["key"]] if prior and prior[0]["key"] not in keys else []  # the best prior cascade (14B)
        sc = S.evaluate_split(pf()[0], cfg, items["confirm"], keys, work / f"scores_confirm{tag}.json", a.cache)
        res = {k: S.stats(cfg, list(sc[k].values())) for k in keys}
        if timed:
            tm = round_robin(pf()[0], pf()[1], ["REF"] + keys, s["timing"]["warm"], s["timing"]["confirm_reps"], s["seed"])
            for k in keys:
                res[k].update(latency=tm[k], speedup=tm["REF"]["median"] / tm[k]["median"])
            res["T30"] = tm["REF"]
        S.jsave(work / f"confirm{tag}.json", res)
        for r in locked.values():
            r["confirm"] = res[r["key"]]
        write_out(cfg, out, locked)


def write_out(cfg, out, locked):
    """schedules.free of a copy of the model JSON <- the locked schedules (merged into --out if it exists: extensions)."""
    res = S.jload(out) or dict(copy.deepcopy(cfg), schedules=dict(free={}))
    res["cost"], metric = cfg["cost"], cfg["search"]["metric"]
    for v, r in locked.items():
        m = r.get("confirm") or r["refine"]
        res["schedules"]["free"][v] = {"steps": r["n"], "speedup": round(r.get("confirm", {}).get("speedup") or r["speedup"] or r["model_speedup"], 2),
                                       metric: round(1 - m["D"] if metric == "vj_patch" else m["D"], 3)}
    S.jsave(out, res)
    print("wrote", out)


# measured time (bss.py:cmd_calibrate, round_robin)
def timed(fn, warm: int, reps: int) -> float:
    import torch

    ts = []
    for _ in range(warm + reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts[warm:]))


def round_robin(pf, cond, arms: list[str], warm: int, reps: int, seed: int) -> dict:
    """End-to-end time (seed noise -> decoded preview, + the area resize to 256 for images; "REF" = the full run) of every
    arm; one pass runs all arms in random order, so drifts hit all arms alike."""
    import torch
    import torch.nn.functional as F

    rng, ts = np.random.default_rng(seed), {a: [] for a in arms}
    for rep in range(warm + reps):
        for j in rng.permutation(len(arms)):
            noise = pf.noise(1000 + rep)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                img = pf.decode(pf.full(cond, noise) if arms[j] == "REF" else pf.preview(cond, noise, S.parse(arms[j]))[0])
                if pf.family != "wan" and img.shape[-1] != 256:
                    F.interpolate(img, size=(256, 256), mode="area")
            torch.cuda.synchronize()
            if rep >= warm:
                ts[arms[j]].append(time.perf_counter() - t0)
        print(f"timing pass {rep + 1}/{warm + reps}", flush=True)
    st = lambda v: dict(median=float(np.median(v)), mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), min=float(min(v)),
                        max=float(max(v)), reps=len(v))
    return {a: st(v) for a, v in ts.items()}


def measure_cost(pf, reps: int = 30) -> dict:
    """Step, decode, resize and hand-over times per level, and scale = median over cfg["search"]["calib"] of the measured
    end-to-end time / the model cost; T_full = the full run's end-to-end median. Without "calib" (Wan): scale 1 and
    T_full = steps x step_0 + decode_0."""
    import torch
    import torch.nn.functional as F

    from preflop.downsample import handover

    cfg, s, video = pf.cfg, pf.cfg["search"], pf.family == "wan"
    lv, warm = cfg["levels"], 5 if reps >= 10 else 1
    cond = pf.encode("a photograph of a red fox")
    shape = lambda l: (1, 16) + (((cfg["defaults"]["frames"] - 1) // 4 + 1,) if video else ()) + tuple(l["latent"])
    step, dec, rsz, con = {}, {}, {}, {}
    with torch.no_grad():
        for l in lv:
            y, nm = torch.randn(shape(l), device=pf.device), l["name"]
            bb, c = pf.backbones[l["model"]], cond[l["model"]]
            step[nm] = timed(lambda: y + (-0.01) * bb.velocity(y, 0.9, c), warm, reps)
            dec[nm] = cfg["cost"]["decode"][nm] if nm in s.get("fixed_decode", []) else timed(lambda: pf.decode(y), min(3, warm), max(3, reps // 2))
            if "calib" in s and not video:
                img = pf.decode(y)
                rsz[nm] = 0.0 if img.shape[-1] == 256 else timed(lambda: F.interpolate(img, size=(256, 256), mode="area"), warm, reps)
            print(f"{nm}: step {step[nm] * 1e3:.1f} ms, decode {dec[nm] * 1e3:.1f} ms", flush=True)
        for i in range(len(lv)):
            for j in range(i + 1, len(lv)):
                if "calib" in s and lv[i]["latent"] != lv[j]["latent"]:
                    x = torch.randn(shape(lv[i]), device=pf.device)
                    con[f"{lv[i]['name']}-{lv[j]['name']}"] = timed(lambda: handover(x.double(), 0.9, tuple(lv[j]["latent"])), min(3, warm), reps)
    n0 = lv[0]["name"]
    cm = dict(gpu=torch.cuda.get_device_name(), step=step, decode=dec, scale=1.0, full=cfg["defaults"]["steps"] * step[n0] + dec[n0])
    if "calib" in s:
        cm.update(resize=rsz, contract=con)
        cfg["cost"] = cm
        arms = ["REF"] + [S.key(n) for n in s["calib"]]
        e2e = round_robin(pf, cond, arms, s["timing"]["warm"], s["timing"]["pool_reps"], s["seed"])
        ratios = {S.key(n): e2e[S.key(n)]["median"] / S.cost(cfg, n) for n in s["calib"]}
        cm.update(scale=float(np.median(list(ratios.values()))), full=e2e["REF"]["median"], e2e=e2e, scale_ratios=ratios)
    return cm


if __name__ == "__main__":
    main()
