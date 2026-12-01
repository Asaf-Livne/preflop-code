"""Schedule search: the procedure that produced the paper's schedules, for every model JSON (calibration.py runs it).

A schedule is n = (n_0, ..., n_{L-1}), one step count per level of cfg["levels"]; the last active level is its endpoint
(the preview is decoded there). With step time f_i, hand-over time c_ij, decode + resize time d_i:

    T(n) = scale (sum_i n_i f_i + sum_hops c + d_end),    speed-up = T_full / T(n),    budget v: T(n) <= T_full / v.

A preview is scored on the items by L = mean D (lower is better), D = DreamSim or 1 - VJ-patch to the full output.
Stages: cost -> search (random forest + expected improvement) -> pool (timed) -> shortlist -> refine -> lock -> confirm.
"""
from __future__ import annotations

import json
import time
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np

BASE = 256  # radix of the schedule ids


def key(n) -> str:
    return "b" + "-".join(str(int(v)) for v in n)


def parse(k: str) -> tuple:
    return tuple(int(v) for v in k[1:].split("-"))


def ids(N) -> np.ndarray:
    N = np.asarray(N, dtype=np.int64)
    return (N * BASE ** np.arange(N.shape[-1])).sum(-1) if N.size else np.zeros(0, dtype=np.int64)


def jsave(p, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def jload(p, default=None):
    return json.loads(Path(p).read_text()) if Path(p).exists() else default


def read_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# cost model (bss.py:482-496 Space.cost_vec, ispeed/free_ladder.py:151-159 cost)
def tables(cfg: dict):
    """Step times f, decode + resize times d, hand-over times c[i, j] of the levels."""
    c, nm = cfg["cost"], [l["name"] for l in cfg["levels"]]
    f = np.array([c["step"][k] for k in nm])
    d = np.array([c["decode"][k] + c.get("resize", {}).get(k, 0.0) for k in nm])
    con = np.zeros((len(nm), len(nm)))
    for i in range(len(nm)):
        for j in range(i + 1, len(nm)):
            con[i, j] = c.get("contract", {}).get(f"{nm[i]}-{nm[j]}", 0.0)
    return f, d, con


def costs(cfg: dict, N, scale=None):
    """(T(n), endpoint level) of every row of N. The seed lives at level 0, so the first active level is always a hop."""
    f, d, con = tables(cfg)
    N = np.asarray(N, dtype=np.int64).reshape(-1, len(f))
    c, prev = N @ f, np.zeros(len(N), dtype=np.int64)
    for l in range(1, len(f)):
        act = N[:, l] > 0
        c, prev = c + np.where(act, con[prev, l], 0.0), np.where(act, l, prev)
    return (c + d[prev]) * (cfg["cost"]["scale"] if scale is None else scale), prev


def cost(cfg: dict, n) -> float:
    return float(costs(cfg, [n])[0][0])


def speedup(cfg: dict, n) -> float:
    return cfg["cost"]["full"] / cost(cfg, n)


def limit(cfg: dict, v) -> float:
    return cfg["cost"]["full"] / v


def features(cfg: dict, N, c, end) -> np.ndarray:
    """Surrogate inputs (bss.py:526): the counts, the endpoint, the number of updates, the cost (and, with two models,
    the cost share of the first one, bss14.py feats)."""
    N = np.asarray(N)
    cols = [N, end[:, None], N.sum(1)[:, None], c[:, None]]
    if len(cfg["models"]) > 1:
        big = [i for i, l in enumerate(cfg["levels"]) if l["model"] == cfg["levels"][0]["model"]]
        cols.append(((N[:, big] @ tables(cfg)[0][big]) / c)[:, None])
    return np.hstack(cols).astype(np.float32)


def feats_of(cfg: dict, arc: list[dict]) -> np.ndarray:
    N = np.array([r["n"] for r in arc])
    return features(cfg, N, *costs(cfg, N))


# the space of feasible schedules
def enumerate_space(cfg: dict, tmax: float) -> np.ndarray:
    """Every n with n_0 < steps, at least one low-resolution step and T(n) <= tmax (bss.py:468 Space.__init__)."""
    f, d, _ = tables(cfg)
    rows, rest = np.zeros((1, 0), dtype=np.int16), np.array([tmax / cfg["cost"]["scale"] - d[1:].min()])
    for i in range(len(f)):
        m = np.maximum(np.floor(rest / f[i] + 1e-9).astype(np.int64), -1)
        if i == 0:
            m = np.minimum(m, cfg["defaults"]["steps"] - 1)
        k = np.repeat(np.arange(len(m)), m + 1)
        n = np.arange(len(k)) - np.repeat(np.cumsum(m + 1) - (m + 1), m + 1)
        rows, rest = np.column_stack([rows[k], n]).astype(np.int16), rest[k] - n * f[i]
    rows = rows[rows[:, 1:].sum(1) > 0]
    return rows[costs(cfg, rows)[0] <= tmax]


class Space:
    """Feasible schedules at cost <= tmax: all of them (enumerated; FLUX, SD3.5, Wan 1.3B), or for the six-level 14B
    chain (~1e8 paths) a fresh random pool plus the neighbours of the five best, as bss14.py propose does."""

    def __init__(self, cfg: dict, tmax: float):
        self.cfg, self.s = cfg, cfg["search"]
        self.sample = self.s.get("space") == "sample"
        if not self.sample:
            self.N = enumerate_space(cfg, tmax)
            self.c, self.end = costs(cfg, self.N)
            self.X, self.ids = features(cfg, self.N, self.c, self.end), ids(self.N)

    def kmax(self, budgets) -> int:
        """Longest full-resolution prefix any feasible schedule uses (states to save per item)."""
        return max(self.s["caps"][f"{v:g}"][0] for v in budgets) if self.sample else int(self.N[:, 0].max())

    def valid(self, N, v) -> np.ndarray:
        n0, n1 = self.s["caps"][f"{v:g}"]
        ok = (N >= 0).all(1) & (N[:, 0] <= n0) & (N[:, 1] <= n1) & (N[:, 1:].sum(1) > 0) & (N.sum(1) <= self.s["max_updates"])
        return ok & (costs(self.cfg, N)[0] <= limit(self.cfg, v))

    def pool(self, v, rng, size) -> np.ndarray:
        """Random feasible paths (bss14.py random_pool): n_0, n_1 uniform, 1.3B levels active with a random density."""
        n0, n1 = self.s["caps"][f"{v:g}"]
        L = len(self.cfg["levels"])
        out = np.zeros((0, L), dtype=np.int64)
        for _ in range(40):
            m = 3 * size
            act = rng.random((m, L - 2)) < rng.choice([0.25, 0.5, 0.75], (m, 1))
            N = np.column_stack([rng.integers(0, n0 + 1, m), rng.integers(0, n1 + 1, m) * (rng.random(m) < 0.6),
                                 rng.integers(1, 41, (m, L - 2)) * act])
            out = np.unique(np.vstack([out, N[self.valid(N, v)]]), axis=0)
            if len(out) >= size:
                break
        return out[rng.permutation(len(out))[:size]]

    def neighbours(self, n, v) -> np.ndarray:
        """+-1..3 on one count, or one update moved between two levels (bss14.py neighbours)."""
        L, Q = len(n), []
        for j in range(L):
            Q += [[x + dl * (i == j) for i, x in enumerate(n)] for dl in (-3, -2, -1, 1, 2, 3)]
        Q += [[x - (k == i) + (k == j) for k, x in enumerate(n)] for i in range(L) for j in range(L) if i != j and n[i] > 0]
        Q = np.array(Q)
        return Q[self.valid(Q, v)]

    def candidates(self, v, arc, rng):
        """(N, cost, features) of the feasible unevaluated schedules at budget v."""
        seen = ids([r["n"] for r in arc])
        if not self.sample:
            ix = np.flatnonzero((self.c <= limit(self.cfg, v)) & ~np.isin(self.ids, seen))
            return self.N[ix], self.c[ix], self.X[ix]
        N = self.pool(v, rng, 100_000)
        for r in sorted(arc, key=lambda r: r["L"])[:5]:
            N = np.vstack([N, self.neighbours(r["n"], v)])
        N = np.unique(N, axis=0)
        N = N[~np.isin(ids(N), seen)]
        c, end = costs(self.cfg, N)
        return N, c, features(self.cfg, N, c, end)


# initial design (bss.py:cmd_init, bss35.py:stage_init, bssw.py:init_design, bss14.py:init_design)
def band_of(cfg, c, budgets) -> np.ndarray:
    """Band v = cost in (T/(v+1), T/v]."""
    T, band = cfg["cost"]["full"], np.zeros(len(c))
    for v in sorted(budgets, reverse=True):
        band[(c > T / (v + 1)) & (c <= T / v)] = v
    return band


def init_enum(cfg, sp, budgets, d, n_init) -> list[dict]:
    """The old locks, then per pass and budget band the schedule of each rule: the central one (closest to the mean
    per-level time share) of a cell (end level, first level used or not, number of stages), or the one whose time share
    in level 0 is nearest a target (ties: the higher cost, if "tie"); finally maximin fill. Rules: d["passes"] = [{"skip_filled", "rules": [...]}]."""
    N, c, end, T = sp.N, sp.c, sp.end, cfg["cost"]["full"]
    f = tables(cfg)[0]
    share, band, st = N * f / np.maximum(N @ f, 1e-9)[:, None], band_of(cfg, c, budgets), (N[:, 1:] > 0).sum(1)
    picks, roles = [], {}

    def take(i, role):
        if i is not None and int(i) not in roles:
            picks.append(int(i))
            roles[int(i)] = role

    def best(mask, score=None):
        ix = np.flatnonzero(mask & ~np.isin(np.arange(len(N)), picks))
        if len(ix) == 0:
            return None
        return ix[np.argmin(((share[ix] - share[ix].mean(0)) ** 2).sum(1) if score is None else score(ix))]

    for n in d.get("locks", []):  # schedules locked by an earlier search, if any
        hit = np.flatnonzero(sp.ids == ids(n))
        take(hit[0] if len(hit) else None, f"old lock {tuple(n)}")
    for p in d["passes"]:
        for bi, v in enumerate(budgets):
            for r in p["rules"]:
                e = r["end"][bi] if isinstance(r.get("end"), list) else r.get("end")

                def mask(e):
                    m = band == v
                    m &= (end == e) if e is not None else True
                    m &= {"zero": N[:, 0] == 0, "pos": N[:, 0] > 0, None: True}[r.get("first")]
                    return m & ((st >= r["stages"][0]) & (st <= r["stages"][1]) if "stages" in r else True)

                if p.get("skip_filled") and any(band[i] == v and end[i] == e for i in picks):
                    continue
                m = mask(e)
                m = mask(None) if isinstance(r.get("end"), list) and not m.any() else m
                score = None if "share" not in r else (lambda ix: np.abs(share[ix, 0] - r["share"]) + r.get("tie", 0.0) * (T / v - c[ix]))
                take(best(m, score), f"{r.get('role', 'rule')} band {v:g}x")
    sc = np.maximum(N.max(0), 1)
    while len(picks) < n_init:
        dist = np.full(len(N), np.inf)
        for i in picks:
            dist = np.minimum(dist, (((N - N[i]) / sc) ** 2).sum(1))
        take(int(np.argmax(dist)), "maximin fill")
    return [dict(n=[int(q) for q in N[i]], role=roles[i]) for i in picks[:n_init]]


def init_chain(cfg, sp, v, d, n_init, rng) -> list[dict]:
    """The 14B chain: prior cascades fitted to the budget (two-stage, three-stage), one coverage path per 1.3B level,
    then maximin fill from a random pool."""
    L, names, picks = len(cfg["levels"]), [l["name"] for l in cfg["levels"]], []

    def fill(n, stage):  # the largest count at `stage` that keeps the path valid and within the budget
        Q = np.tile(n, (cfg["search"]["max_updates"], 1))
        Q[:, stage] = np.arange(1, len(Q) + 1)
        ok = np.flatnonzero(sp.valid(Q, v))
        return [int(q) for q in Q[ok[-1]]] if len(ok) else None

    def add(n, role):
        if n is not None and n not in [p["n"] for p in picks]:
            picks.append(dict(n=n, role=role))

    z, k0 = [0] * L, d["two"][0]
    for k in d["two"]:
        add(fill([k] + z[1:], 2), f"prior: two-stage cascade k={k}")
    for k1, k2 in d["three"]:
        add(fill([k1, k2] + z[2:], 2), f"prior: three-stage cascade {k1}+{k2}")
    for st in range(2, L):
        add(fill([k0] + z[1:], st), f"cover: k={k0}, {names[st]} only")
    P = sp.pool(v, rng, 20_000)
    sc = np.maximum(np.ptp(P, 0), 1)
    while len(picks) < n_init:
        dist = np.min((((P[:, None, :] - np.array([p["n"] for p in picks])[None]) / sc) ** 2).sum(-1), 1)
        add([int(q) for q in P[np.argmax(dist)]], "maximin fill")
    return picks[:n_init]


def init_design(cfg, sp, budgets) -> list[dict]:
    s = cfg["search"]
    out = (init_chain(cfg, sp, budgets[0], s["init_design"][f"{budgets[0]:g}"], s["init"], np.random.default_rng(1234)) if sp.sample
           else init_enum(cfg, sp, budgets, s["init_design"], s["init"]))
    c, end = costs(cfg, [r["n"] for r in out])
    return [dict(r, key=key(r["n"]), cost=float(c[i]), end=int(end[i])) for i, r in enumerate(out)]


# proposals (bss.py:714 propose)
def tree_mu_sd(rf, X, chunk=200_000):
    mu, sd = np.empty(len(X)), np.empty(len(X))
    for lo in range(0, len(X), chunk):
        p = np.stack([t.predict(X[lo:lo + chunk]) for t in rf.estimators_])
        mu[lo:lo + chunk], sd[lo:lo + chunk] = p.mean(0), p.std(0)
    return mu, sd


def pick_budget(cfg, budgets, t, rng):
    """Images: cycle through the budgets after the initial design; Wan: draw by cfg["search"]["weights"]."""
    s = cfg["search"]
    if s.get("policy") == "weights":
        w = np.array([s["weights"][f"{b:g}"] for b in budgets], dtype=float)
        return budgets[int(rng.choice(len(budgets), p=w / w.sum()))]
    return budgets[(t - s["init"]) % len(budgets)]


def propose(cfg, sp, arc, v, rng, trial):
    """With probability random_prob a random feasible unevaluated schedule; else the one of maximal expected improvement
    over the best evaluated schedule feasible at v, under a random forest (mean / spread over trees) fitted to every L."""
    from scipy.stats import norm
    from sklearn.ensemble import RandomForestRegressor

    s = cfg["search"]
    N, c, X = sp.candidates(v, arc, rng)
    info = dict(budget=v, n_candidates=int(len(N)))
    if len(N) == 0:
        return None, info
    if rng.random() < s["random_prob"] or len(arc) < 2:
        return tuple(int(q) for q in N[rng.choice(len(N))]), dict(info, phase="random")
    rf = RandomForestRegressor(n_estimators=s["trees"], max_features=1.0, min_samples_split=2, min_samples_leaf=1,
                               bootstrap=True, random_state=trial, n_jobs=-1)
    rf.fit(feats_of(cfg, arc), [r["L"] for r in arc])
    mu, sd = tree_mu_sd(rf, X)
    feas = [r["L"] for r in arc if r["cost"] <= limit(cfg, v)]
    inc = min(feas) if feas else min(r["L"] for r in arc)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (inc - mu) / sd
        ei = np.where(sd > 0, (inc - mu) * norm.cdf(z) + sd * norm.pdf(z), np.maximum(inc - mu, 0.0))
    top = np.flatnonzero(ei == ei.max())
    j = rng.choice(top)
    return tuple(int(q) for q in N[j]), dict(info, phase="ei", mu=float(mu[j]), sd=float(sd[j]), ei=float(ei[j]),
                                             incumbent=inc, ties=int(len(top)))


# items: search = the first prompts of the file; refine / confirm = fresh draws (bss.py:cmd_prompts)
def make_items(cfg: dict, prompts: list[str]) -> dict[str, list[dict]]:
    """split -> items {name, idx, slot, prompt, seed}. Search items are the first prompts in file order; refine and
    confirm are drawn from the rest by a permutation seeded with cfg["search"]["seed"]. Seeds: "crc32" = crc32("jp:idx")
    (search) or crc32("bss:idx:slot") (refine, confirm) as FLUX / SD3.5; "index" = the prompt index as Wan."""
    s = cfg["search"]
    P = [" ".join(p.split()) for p in prompts if p.strip()]
    pool, ns = list(dict.fromkeys(P)), s["items"]["search"][0]
    head = set(P[:ns])
    fresh = [pool[i] for i in np.random.default_rng(s["seed"]).permutation(len(pool)) if pool[i] not in head]
    seed = lambda sp, i, k: i if s["seeds"] == "index" else zlib.crc32(
        (f"jp:{i}" if sp == "search" else f"bss:{i}:{k}").encode()) & 0x7FFFFFFF
    out, idx = {}, 0
    for sp, (n, slots) in s["items"].items():
        texts = P[:ns] if sp == "search" else fresh[idx - ns: idx - ns + n]
        out[sp] = [dict(name=f"p{idx + j:04d}_s{k}", idx=idx + j, slot=k, prompt=t, seed=seed(sp, idx + j, k))
                   for j, t in enumerate(texts) for k in range(slots)]
        idx += n
    return out


def item_data(pf, it: dict, kmax: int, cache=None) -> dict:
    """cond, full-resolution states z_0..z_kmax (CPU) and the reference (uint8, CPU) of one item, cached on disk.
    The reference is the full output at full resolution (video: area-resized to 240 x 416, where it is scored)."""
    import torch
    import torch.nn.functional as F

    f = Path(cache) / f"{pf.cfg['name']}_{it['name']}_{it['seed']}.pt" if cache else None
    d = torch.load(f, map_location=pf.device, weights_only=False) if f and f.exists() else None
    if d is None or len(d["states"]) <= kmax:
        cond = d["cond"] if d else pf.encode(it["prompt"])
        noise = pf.noise(it["seed"])
        states = d["states"] if d else [noise.cpu()]
        z = states[-1].to(pf.device)
        for k in range(len(states) - 1, kmax):
            z = pf.prefix(cond, noise, k + 1, start=(k, z))
            states.append(z.cpu())
        if d is None:
            x = pf.decode(pf.full(cond, noise, state=(kmax, z)))[0]
            if pf.family == "wan":
                x = F.interpolate(x.permute(1, 0, 2, 3), size=(240, 416), mode="area").permute(1, 0, 2, 3)
            d = dict(cond=cond, ref=(x.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu())
        d["states"] = states
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
            torch.save(d, f)
    return dict(d, cache={})


def make_scorer(pf, cfg: dict):
    """score(item_data, n) -> D of schedule n: the search's call. Images: the preview at its own size against the
    full-resolution reference (DreamSim's own 224 bicubic on each; needs Metrics ref_native). Video: both area-resized to
    the evaluation size (the reference already is). D = DreamSim or 1 - VJ-patch."""
    import torch
    import torch.nn.functional as F

    from preflop.metrics import Metrics

    kind, video = cfg["search"]["metric"], pf.family == "wan"
    mets = Metrics([kind], pf.device)

    @torch.no_grad()
    def score(d, n):
        k = n[0]
        z, _ = pf.preview(d["cond"], d["states"][0].to(pf.device), n, "dct", state=(k, d["states"][k].to(pf.device)))
        prev, ref = pf.decode(z)[0], d["ref"].to(pf.device).float() / 255
        if video:
            prev = F.interpolate(prev.permute(1, 0, 2, 3), size=tuple(cfg["defaults"]["eval"]), mode="area").permute(1, 0, 2, 3)
        D = mets(prev, ref, cache=d["cache"], **({} if video else {"ref_native": True}))[kind]
        return 1.0 - D if kind == "vj_patch" else D

    return score


# GPU-hour account (bss.py:Ledger, reserve_hours)
def spent_hours(out) -> float:
    """Wall-clock of every search process so far, from <out>/ledger.jsonl."""
    return sum(r["hours"] for r in read_jsonl(Path(out) / "ledger.jsonl"))


def offline(cfg, n) -> float:
    """Seconds one preview costs offline: T(n) minus the full-resolution prefix, read from the reference run."""
    return cost(cfg, n) - n[0] * tables(cfg)[0][0] * cfg["cost"]["scale"]


def reserve_hours(cfg, arc, budgets) -> float:
    """GPU-hours to keep for everything after the search: timing pool, references and previews of refine / confirm at the
    offline cost of each budget's current best, confirm timing, model loads; x 1.15 + 0.25 h."""
    s, T, per = cfg["search"], cfg["cost"]["full"], 0.08
    (nr, _), (nc, ns) = s["items"]["refine"], s["items"]["confirm"]
    tm, mean_b = s["timing"], float(np.mean([T / v for v in budgets]))
    off = []
    for v in budgets:
        feas = [r for r in arc if r["cost"] <= limit(cfg, v)]
        off.append(offline(cfg, min(feas, key=lambda r: r["L"])["n"]) if feas else 0.6 * T / v)
    sec = (sum((s["shortlist"]["per_budget"] + 1) * nr * (o + per) + nc * ns * (o + per) for o in off)
           + (nr + nc * ns) * (T + 0.6) + (tm["warm"] + tm["pool_reps"]) * (7 * len(budgets) * mean_b + T)
           + (tm["warm"] + tm["confirm_reps"] + 1) * (len(budgets) * mean_b + T) + 8 * 90)
    return 1.15 * sec / 3600 + 0.25


# the search loop (bss.py:cmd_search)
def search(pf, cfg, items, out, budgets, max_new=None, cache=None, gpu_hours=None) -> list[dict]:
    """Initial design, then proposals until `trials` records, the GPU-hour allowance, a STOP file, or `max_new` new ones.
    One record per schedule (n, D, L, cost, phase, per-item rows) appended to <out>/archive.jsonl; resumes from it.
    Extensions (new budgets, same archive) pass `budgets`; the budget cycle continues from the archive length."""
    out, s = Path(out), cfg["search"]
    arc = read_jsonl(out / "archive.jsonl")
    sp = Space(cfg, cfg["cost"]["full"] / min(budgets))
    if not (out / "init.json").exists():
        jsave(out / "init.json", init_design(cfg, sp, budgets))
    init, score = jload(out / "init.json"), make_scorer(pf, cfg)
    gpu_hours = gpu_hours or s.get("gpu_hours")
    spent0, t_first = spent_hours(out), len(arc)
    h0 = time.time()
    try:
        print(f"space: {'sampled' if sp.sample else len(sp.N)}; archive {len(arc)}; budgets {budgets}", flush=True)
        data = {it["name"]: item_data(pf, it, sp.kmax(budgets), cache) for it in items["search"]}
        while len(arc) < s["trials"]:
            t = len(arc)
            if (out / "STOP").exists() or (out / "STOP_SEARCH").exists() or (max_new is not None and t - t_first >= max_new):
                break
            if t < len(init):
                n, info = tuple(init[t]["n"]), dict(phase="init", role=init[t]["role"])
            else:
                rng = np.random.default_rng([s["seed"], t])
                n, info = propose(cfg, sp, arc, pick_budget(cfg, budgets, t, rng), rng, t)
                if n is None:
                    print(f"no feasible unevaluated schedule at {info['budget']}x; search ends", flush=True)
                    break
            reserve, used = (reserve_hours(cfg, arc, budgets) if gpu_hours else 0.0), spent0 + (time.time() - h0) / 3600
            if gpu_hours and used + (len(data) * (offline(cfg, n) + 0.08) + 5) / 3600 + reserve > gpu_hours:
                print(f"GPU-hour allowance reached: {used:.2f} h used, {reserve:.2f} h reserved of {gpu_hours} h", flush=True)
                break
            t0 = time.time()
            rows = {name: score(d, n) for name, d in data.items()}
            D = float(np.mean(list(rows.values())))
            c, end = costs(cfg, [n])
            arc.append(dict(trial=t, key=key(n), n=list(n), end=int(end[0]), cost=float(c[0]), D=D, L=D,
                            **info, wall=time.time() - t0, when=now(), used_h=used, reserve_h=reserve, items=rows))
            with (out / "archive.jsonl").open("a") as f:
                f.write(json.dumps(arc[-1]) + "\n")
            print(f"[{t:4d}] {info['phase']:6s} {info.get('budget', '-')}x {key(n):>18} {speedup(cfg, n):5.2f}x "
                  f"end {end[0]}  D {D:.4f}  {arc[-1]['wall']:.0f} s", flush=True)
    finally:
        with (out / "ledger.jsonl").open("a") as f:
            f.write(json.dumps(dict(stage="search", end=now(), hours=(time.time() - h0) / 3600)) + "\n")
    return arc


# pool -> shortlist -> refine -> lock -> confirm (bss.py:cmd_pool, cmd_shortlist, cmd_evaluate, cmd_lock)
def feasible(cfg, arc, v):
    return sorted((r for r in arc if r["cost"] <= limit(cfg, v)), key=lambda r: r["L"])


def fixed_level(cfg) -> int:
    return [l["name"] for l in cfg["levels"]].index(cfg["search"]["fixed_end"])


def pool(cfg, arc, budgets) -> dict:
    """Schedules to time end to end: per budget the 5 best by L, the distance-best and the best fixed-endpoint one."""
    keys, roles = [], {}
    for v in budgets:
        feas = feasible(cfg, arc, v)
        picks = [(r, f"{v:g}x L rank {i + 1}") for i, r in enumerate(feas[:cfg["search"]["shortlist"]["pool_top"]])]
        picks += [(min(feas, key=lambda r: r["D"]), f"{v:g}x distance-best")] if feas else []
        picks += [(r, f"{v:g}x best fixed-end") for r in feas if r["end"] == fixed_level(cfg)][:1]
        for r, role in picks:
            keys += [r["key"]] * (r["key"] not in roles)
            roles.setdefault(r["key"], []).append(role)
    return dict(keys=keys, roles=roles)


def shortlist(cfg, arc, budgets, tm) -> dict:
    """Per budget among the pool schedules measured within T_full / v: the 2 best by L and the distance-best (the third
    best if that one is ranked already); free slots up to `max` go to the best measured-feasible fixed-end schedule."""
    sl, T, by = cfg["search"]["shortlist"], tm["T30"]["median"], {r["key"]: r for r in arc}
    keys, roles, fx = [], {}, {}

    def add(k, role):
        keys.extend([k] * (k not in roles))
        roles.setdefault(k, []).append(role)

    for v in budgets:
        ok = sorted((by[k] for k in tm["arms"] if tm["arms"][k]["median"] <= T / v), key=lambda r: r["L"])
        picks = [r["key"] for r in ok[:sl["per_budget"]]]
        if ok:
            ds = min(ok, key=lambda r: r["D"])["key"]
            picks += [ds] if ds not in picks else [r["key"] for r in ok[sl["per_budget"]:sl["per_budget"] + 1]]
        for k in picks:
            add(k, f"{v:g}x L-best or distance-best")
        fx[v] = next((r["key"] for r in ok if r["end"] == fixed_level(cfg)), None)
    for v in budgets:
        if len(keys) < sl["max"] and fx[v]:
            add(fx[v], f"{v:g}x best fixed-end (comparison)")
    return dict(keys=keys, roles=roles)


def evaluate_split(pf, cfg, items, keys, path, cache=None) -> dict:
    """scores[key][item] = D of every schedule on every item of a split; saved per item, resumable."""
    sc, score, kmax = jload(path, {}), None, max(parse(k)[0] for k in keys)
    for it in items:
        todo = [k for k in keys if it["name"] not in sc.get(k, {})]
        if not todo:
            continue
        d, score = item_data(pf, it, kmax, cache), score or make_scorer(pf, cfg)
        for k in todo:
            sc.setdefault(k, {})[it["name"]] = float(score(d, parse(k)))
        jsave(path, sc)
        print(f"{it['name']}: {len(todo)} schedules", flush=True)
    return sc


def stats(cfg, rows) -> dict:
    D = float(np.mean(rows))
    return dict(D=D, L=D, n_items=len(rows))


def lock(cfg, arc, budgets, refined=None, tm=None) -> dict:
    """Per budget the lowest L among the refined schedules (mean over the refine items, plus the search rows with
    cfg search "lock_pool"; without refine, the whole archive on the search items) that fit the budget by measured
    latency (tm) or, untimed, by the cost model; ties go to the faster one."""
    by, out = {r["key"]: r for r in arc}, {}
    if refined:
        cand = {k: stats(cfg, list(refined[k].values()) + (list(by[k]["items"].values()) if cfg["search"].get("lock_pool") else []))
                for k in refined}
    else:
        cand = {r["key"]: stats(cfg, list(r["items"].values())) for r in arc}
    t = (lambda k: tm["arms"][k]["median"]) if tm else (lambda k: by[k]["cost"])
    for v in budgets:
        ok = [k for k in cand if t(k) <= (tm["T30"]["median"] if tm else cfg["cost"]["full"]) / v]
        if ok:
            k = min(ok, key=lambda q: (cand[q]["L"], t(q)))
            out[f"{v:g}"] = dict(key=k, n=list(parse(k)), end=by[k]["end"], model_speedup=speedup(cfg, parse(k)),
                                 latency=tm["arms"][k] if tm else None,
                                 speedup=tm["T30"]["median"] / tm["arms"][k]["median"] if tm else None, refine=cand[k], search={m: by[k][m] for m in ("D", "L")})
    return out
