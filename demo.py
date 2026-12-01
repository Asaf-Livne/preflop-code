"""Iterative previewing: preview several seeds cheaply, refine the promising one, then finish it.

Every preview keeps its full-resolution prefix, so a refinement only pays for the extra full-resolution steps and
the final generation resumes from the deepest saved state; the full-resolution steps are never repeated.

    python demo.py [--model flux1-dev] [--models flux1-dev,sd35-large,wan21-1.3b] [--lora L --map M] [--port 7860]
                   [--fp8]

One model is on the GPU at a time; picking another in the menu unloads it and loads the new one.
--lora / --map apply to --model only.

--fp8 keeps the text encoders on the card next to the transformer, so no prompt moves the transformer to the CPU and
back. For FLUX.1-dev and SD3.5-Large it stores the transformer weights in fp8 (computed in bf16) to make room; their
outputs differ slightly from the bf16 weights. Wan2.1-1.3B fits in bf16 and is left unchanged. Wan2.1-14B keeps its
config's fp8 14B and parks as before.

Previews are shown at their own resolution, next to the full output of the same seed. Time estimates come from the
config's per-step cost model, rescaled by the times measured on this GPU.
"""
import argparse
import functools
import gc
import html
import os
import tempfile
import time
import uuid

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # model switches fragment the cache

import gradio as gr
import torch

try:  # Hugging Face ZeroGPU: the GPU is attached only inside functions decorated with spaces.GPU
    import spaces
except ImportError:
    spaces = None
GPU_MAX = 120  # seconds; ZeroGPU's per-call ceiling (longer requests may be refused)


def gpu(duration):
    """spaces.GPU whose requested time is duration(*call args), in seconds; a no-op off ZeroGPU."""
    if spaces is None:
        return lambda fn: fn
    return lambda fn: spaces.GPU(duration=duration)(fn)

ON_SPACE = bool(os.environ.get("SPACE_ID"))

from preflop.pipeline import Preflop, load_config, save_media

p = argparse.ArgumentParser()
p.add_argument("--model", default="flux1-dev", help="model loaded at start")
p.add_argument("--models", default="flux1-dev" if ON_SPACE else "flux1-dev,sd35-large,wan21-1.3b",
               help="models in the menu")
p.add_argument("--lora")
p.add_argument("--map")
p.add_argument("--port", type=int, default=7860)
p.add_argument("--fp8", action="store_true", help="text encoders kept on the card (fp8 transformer where needed)")
p.add_argument("--resident", action="store_true", default=ON_SPACE,
               help="text encoders kept on the card, transformer in bf16 (a GPU with room for both, e.g. 80 GB)")
p.add_argument("--history", type=int, default=None, help="seed entries kept in a session's history "
               "(default 32, 16 on a Space)")
args = p.parse_args()

PRETTY = {"flux1-dev": "FLUX.1-dev", "sd35-large": "SD3.5-Large", "wan21-1.3b": "Wan2.1-1.3B",
          "wan21-14b": "Wan2.1-14B"}
FP8_FAMILIES = ("flux", "sd35")  # transformer + text encoders exceed a 32 GB card in bf16
MODELS = [m.strip() for m in args.models.split(",") if m.strip()]
if args.model not in MODELS:
    MODELS.insert(0, args.model)
out_dir = tempfile.mkdtemp(prefix="preflop-")
HISTORY = args.history or (16 if ON_SPACE else 32)  # gr.State lives in server RAM, per visitor

# ---- cancellation: the Cancel button creates a flag file for its page's session (a token made on page load); every
# denoiser call checks the running job's flag, so a job stops within one step and one visitor cannot cancel another's
# job. A file rather than an in-memory flag: on ZeroGPU the GPU work runs in another process.
CUR = {"tok": None}  # session of the running job (the queue runs one job at a time)


class Cancelled(Exception):
    pass


def cancel_path(tok):
    return os.path.join(out_dir, f"cancel-{tok or 'none'}")


def clear_cancel(tok):
    try:
        os.remove(cancel_path(tok))
    except FileNotFoundError:
        pass


def cancellable(velocity):
    @functools.wraps(velocity)
    def wrapped(*a, **k):
        if os.path.exists(cancel_path(CUR["tok"])):
            raise Cancelled
        return velocity(*a, **k)
    return wrapped


def pretty(name):
    return PRETTY.get(name, name)


def menu_speedups(table):
    """Speed-ups offered in the menus, cheapest first."""
    return sorted(table, key=float, reverse=True)


# ---- the current model ------------------------------------------------------------------------------------------
class Model:
    def __init__(self, name):
        cfg = load_config(name)
        resident = (args.fp8 or args.resident) and "storage_dtype" not in str(cfg["models"])  # the 14B parks as before
        if args.fp8 and resident and cfg["family"] in FP8_FAMILIES:
            for m in cfg["models"].values():
                m["storage_dtype"] = "float8_e4m3fn"
        self.name, self.pf = name, Preflop(cfg, resident_text=resident)
        for b in self.pf.backbones.values():  # a cancel stops the job before the next denoiser call
            b.velocity = cancellable(b.velocity)
        if resident:  # load the text encoders now (on ZeroGPU, only what is on the card at start-up persists)
            self.pf._encoders().to(self.pf.device)
        self.trained = bool(args.lora) and name == args.model
        if self.trained:
            self.pf.load_lora(args.lora)
            if args.map:
                self.pf.load_map(args.map)
        c = self.pf.cfg
        self.table = c["schedules"]["trained" if self.trained else "free"]
        self.speedups = menu_speedups(self.table)
        self.choices = [(f"{float(s):g}×", s) for s in self.speedups]
        self.refine_choices = [(f"Refine at {float(s):g}×", s) for s in self.speedups]
        self.refine_default = self.speedups[-1]  # the most faithful setting
        self.default = c["defaults"].get("speedup", self.speedups[0])
        self.video = "frames" in c["defaults"]
        self.fps = c["defaults"].get("fps", 16)
        self.N = c["defaults"]["steps"]
        self.size = (c["defaults"]["width"], c["defaults"]["height"])
        self.names = [lv["name"] for lv in c["levels"]]
        self.cost = c.get("cost")
        self.max_seeds = 4 if self.video else 8
        self.label = pretty(name) + (" (trained)" if self.trained else "")


M = {"cur": None}
calib = {}  # per model: measured / predicted time, and the last text-encoding time
load_time = {}


def load(name):
    M["target"] = name  # what a new page should show, also while the switch is under way
    if M["cur"] is not None and M["cur"].name == name:
        return M["cur"]
    if M["cur"] is not None:
        M["cur"] = None
        gc.collect()
        torch.cuda.empty_cache()
    t0 = time.time()
    M["cur"] = Model(name)
    load_time[name] = time.time() - t0
    calib.setdefault(name, {"x": None, "enc": 0.5})
    return M["cur"]


# ---- time estimates ---------------------------------------------------------------------------------------------
def predict(m, counts, k=0, n=1):
    """Seconds for n samples of a schedule whose first k full-resolution steps are already saved."""
    if not m.cost:
        return None
    end = max(i for i, c in enumerate(counts) if c > 0)
    t = sum(c * m.cost["step"][m.names[i]] for i, c in enumerate(counts)) - k * m.cost["step"][m.names[0]]
    return n * (t + m.cost["decode"][m.names[end]]) * m.cost.get("scale", 1.0)


def predict_full(m, k, n=1):
    return predict(m, [m.N] + [0] * (len(m.names) - 1), k, n)


def budget(preds):
    """GPU seconds to request for jobs with these predicted times (the cost model is an RTX 5090's)."""
    return int(min(GPU_MAX, max(20, 1.3 * sum(p or 15 for p in preds) + 10)))


def fit(preds):
    """How many of the queued jobs fit in one ZeroGPU call (all of them off ZeroGPU); at least one."""
    if spaces is None:
        return len(preds)
    n, tot = 0, 0.0
    for p in preds:
        tot += p or 15
        if n and 1.3 * tot + 10 > GPU_MAX:
            break
        n += 1
    return n


def estimate(m, pred):
    return None if pred is None else pred * (calib[m.name]["x"] or 1.0)


def learn(m, pred, took):
    if pred:
        c, r = calib[m.name], took / pred
        c["x"] = r if c["x"] is None else 0.6 * c["x"] + 0.4 * r


def dev_of(x, dev):
    """Tensors (in nested dicts) on `dev`."""
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, dict):
        return {k: dev_of(v, dev) for k, v in x.items()}
    return x


def prune(st):
    """Keep the newest HISTORY items: drop the oldest ones (and prompts no item uses), remapping view and ticks."""
    drop = len(st["items"]) - HISTORY
    if drop <= 0:
        return
    st["items"] = st["items"][drop:]
    st["sel"] = [i - drop for i in st["sel"] if i >= drop]
    st["view"] = (st["view"][0] - drop, st["view"][1]) if st["view"] and st["view"][0] >= drop else None
    used = sorted({it["run"] for it in st["items"]})
    new_ix = {r: j for j, r in enumerate(used)}
    st["runs"] = [st["runs"][r] for r in used]
    for it in st["items"]:
        it["run"] = new_ix[it["run"]]
    st["cur"] = new_ix.get(st["cur"], len(st["runs"]) - 1 if st["runs"] else None)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---- generation -------------------------------------------------------------------------------------------------
# Session state (a history, cleared by Clear or a model switch):
#   runs  [{prompt, cond}]                                   one per prompt, its encoding reused
#   items [{run, seed, noise, state=(k, z_k), prevs, full}]  one per (prompt, seed); prevs: every preview version
#   cur   the current prompt's run: only its previews are on show; earlier prompts' wait under "Earlier prompts"
#   view  (item, version) shown in the panel;  sel  ticked items of the current prompt, those Refine and Generate
#         act on (a click on a preview ticks that seed alone; the pills tick several)
# Its tensors always stay on the CPU (gr.State lives in server RAM; on ZeroGPU the card is released between calls);
# a call moves to the GPU only what it uses and stores the results back on the CPU.
def save(m, x, tag):
    paths = []
    for i in range(len(x)):
        path = f"{out_dir}/{tag}-{time.time_ns()}-{i}.{'mp4' if m.video else 'png'}"
        save_media(x[i:i + 1], path, fps=m.fps)
        paths.append(path)
    return paths


def run_preview(m, cond, its, speedup):
    """Preview the items `its` (one prompt, all sharing a saved prefix of k steps) at `speedup`.

    A deeper schedule extends the saved prefix and keeps the deeper state; a shallower one restarts from noise."""
    pf, counts, dev = m.pf, m.table[speedup]["steps"], m.pf.device
    cond = dev_of(cond, dev)
    k = its[0]["state"][0]
    z = torch.cat([it["state"][1] for it in its]).to(dev)
    noise = torch.cat([it["noise"] for it in its]).to(dev)
    with torch.no_grad():
        if counts[0] > k:  # pay only for the new full-resolution steps
            z, k = pf.prefix(cond, noise, counts[0], start=(k, z)), counts[0]
            for j, it in enumerate(its):
                it["state"] = (k, z[j:j + 1].cpu())
        y, _ = pf.preview(cond, noise, counts, state=(k, z) if k <= counts[0] else None,
                          hand=pf.hand_map if m.trained else None,
                          lora_steps=pf.cfg.get("train", {}).get("lora_steps") if m.trained else None)
        return pf.decode(y)


def add_version(it, path, speedup, x):
    h, w = x.shape[-2:]
    it["prevs"].append(dict(path=path, speedup=speedup, w=int(w), h=int(h)))
    return len(it["prevs"]) - 1


def wh(x):
    h, w = x.shape[-2:]
    return int(w), int(h)


def version_at(it, speedup):
    """The item's preview version at this speed-up (the latest), or None."""
    return next((v for v in range(len(it["prevs"]) - 1, -1, -1) if it["prevs"][v]["speedup"] == speedup), None)


# ---- rendering --------------------------------------------------------------------------------------------------
def url(path):
    return f"/gradio_api/file={path}"


def media(m, path, w, h, cls):
    if m.video:
        return (f'<video class="{cls}" src="{url(path)}" width="{w}" height="{h}" autoplay loop muted playsinline '
                f'controls></video>')
    return f'<img class="{cls}" src="{url(path)}" width="{w}" height="{h}" alt="">'


def secs(t):
    return f"{t:.1f} s"


def label(st, i):
    """An item's name (only the current prompt's items are on show)."""
    return f"seed {st['items'][i]['seed']}"


def row(m, st, i, v):
    it = st["items"][i]
    pv, fu, name = it["prevs"][v], it["full"], label(st, i)
    ver = f" · version {v + 1} of {len(it['prevs'])}" if len(it["prevs"]) > 1 else ""
    left = (f'<figure style="--w:{pv["w"]}"><figcaption><b>Preview</b> · {name} · {float(pv["speedup"]):g}× · '
            f'{pv["w"]}×{pv["h"]}{ver}</figcaption>{media(m, pv["path"], pv["w"], pv["h"], "native")}</figure>')
    if fu:
        right = (f'<figure style="--w:{fu["w"]}"><figcaption><b>Full output</b> · {name} · {fu["w"]}×{fu["h"]} · '
                 f'{m.N} steps</figcaption>{media(m, fu["path"], fu["w"], fu["h"], "fit")}</figure>')
    else:
        k = it["state"][0]
        est = estimate(m, predict_full(m, k))
        hint = f" (≈ {secs(est)}, resuming after {k} saved steps)" if est else ""
        w, h = m.size
        right = (f'<figure style="--w:{w}"><figcaption><b>Full output</b> · {name}</figcaption>'
                 f'<div class="pf-slot" style="aspect-ratio:{w}/{h}">'
                 f'<span>Not generated yet{hint}.</span></div></figure>')
    return f'<div class="pf-cmp">{left}{right}</div>'


def panel(st):
    m = M["cur"]
    if not st or m is None or st.get("model") != m.name:
        what = "videos" if m is not None and m.video else "images"
        return (f'<div class="pf-empty">Write a prompt and press <b>Preview</b>. Each seed gets a preview at a '
                f'fraction of the cost of a full run. Tick the seeds you like to continue them to full {what}, which '
                f'resume from the previews\' saved states. Earlier previews stay in the history until you clear '
                f'it.</div>')
    if st["view"] is None:
        return '<div class="pf-empty">Click a preview to view it next to its full output.</div>'
    i, v = st["view"]
    it = st["items"][i]
    # preview and full output at one scale: native size if both fit side by side, else shrunk by the same factor
    tot = it["prevs"][v]["w"] + (it["full"] or {"w": m.size[0]})["w"]
    prompt = html.escape(st["runs"][it["run"]]["prompt"])
    return (f'<div class="pf-rows" style="--tot:{tot}"><p class="pf-prompt">“{prompt}”</p>'
            f'{row(m, st, i, v)}</div>')


def status_running(text, est, bar=None, left=False, full=False):
    """est: the ETA shown; bar: the duration of this progress bar (default est), e.g. one item of several.
    full: a full-resolution run (the page's blue) rather than a preview (orange)."""
    bar = bar or est
    kind = " pf-barfull" if full else ""
    bar = (f'<div class="pf-bar{kind}"><i style="animation-duration:{max(bar, 0.3):.2f}s"></i></div>' if bar else
           f'<div class="pf-bar pf-indef{kind}"><i></i></div>')
    eta = f' <span class="pf-mute">≈ {secs(est)}{" left" if left else ""}</span>' if est else ""
    return f'<div class="pf-status pf-run">{bar}<span>{html.escape(text)}{eta}</span></div>'


def status_done(text):
    return f'<div class="pf-status pf-done"><span>{text}</span></div>'


def flat(st):
    """Gallery order: every preview version of every item of the current prompt."""
    return [(i, v) for i, it in enumerate(st["items"]) if it["run"] == st["cur"] for v in range(len(it["prevs"]))]


def gallery_items(st):
    out = []
    for i, v in flat(st):
        it = st["items"][i]
        mark = " ✓" if it["full"] and v == len(it["prevs"]) - 1 else ""  # its full output exists
        out.append((it["prevs"][v]["path"], f"{label(st, i)} · {float(it['prevs'][v]['speedup']):g}×{mark}"))
    return out


GALLERY_COLS = 8


def gal(st):
    """The history gallery, with the viewed version highlighted; one row per 8 previews."""
    f = flat(st)
    sel = f.index(tuple(st["view"])) if st["view"] is not None and tuple(st["view"]) in f else None
    rows = max(1, -(-len(f) // GALLERY_COLS))
    return gr.Gallery(value=gallery_items(st), selected_index=sel, height=150 * rows + 8)


def picks(st):
    cur = [i for i, it in enumerate(st["items"]) if it["run"] == st["cur"]]
    return gr.CheckboxGroup(choices=[(label(st, i), i) for i in cur], value=[i for i in st["sel"] if i in cur])


def short(text, n=90):
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def earlier(st):
    """The collapsed list of earlier prompts (newest first), each restorable; hidden when there are none."""
    runs = [] if not st else [r for r in range(len(st["runs"]) - 1, -1, -1) if r != st["cur"]]
    n = {r: sum(it["run"] == r for it in st["items"]) for r in runs}
    choices = [(f"“{short(st['runs'][r]['prompt'])}” · {n[r]} seed{'s' * (n[r] > 1)}", r) for r in runs]
    return (gr.Radio(choices=choices, value=None),
            gr.Accordion(label=f"Earlier prompts ({len(runs)})", visible=bool(runs), open=False))


def switch(st, r):
    """Make run r the current prompt: view and select its newest preview."""
    if st["cur"] != r:
        st["cur"], st["sel"] = r, []
    its = [i for i, it in enumerate(st["items"]) if it["run"] == r]
    if st["view"] is None or st["items"][st["view"][0]]["run"] != r:
        st["view"] = (its[-1], len(st["items"][its[-1]]["prevs"]) - 1) if its else None
        st["sel"] = [st["view"][0]] if its else []  # the viewed seed is the selected one


def stale(st):
    return not st or M["cur"] is None or st.get("model") != M["cur"].name


# ---- callbacks (generators: a running status with an estimate first, then the result) --------------------------
SKIP4 = (gr.skip(), gr.skip(), gr.skip())  # st, gallery, cmp; the status follows


def guard(n_out):
    """Report a cancel or an out-of-memory error in the status line instead of leaving it stuck (results finished
    before it stay). The last argument is the page's session token; a stale cancel of that session is cleared first.
    The status is the 4th of the n_out outputs."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapped(*a, **k):
            CUR["tok"] = a[-1] if a else None
            clear_cancel(CUR["tok"])
            try:
                yield from fn(*a, **k)
            except Cancelled:
                clear_cancel(CUR["tok"])
                yield *SKIP4, status_done("<b>Cancelled.</b> Results finished before it are kept."), \
                    *(gr.skip(),) * (n_out - 4)
            except torch.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                yield *SKIP4, status_done("<b>Out of GPU memory.</b> Try fewer seeds or a higher speed-up."), \
                    *(gr.skip(),) * (n_out - 4)
        return wrapped
    return deco


def on_cancel(tok):
    open(cancel_path(tok), "w").close()


def on_clear():
    return (None, [], panel(None), status_done("History cleared."), gr.CheckboxGroup(choices=[], value=[]),
            *earlier(None))


def on_earlier(st, r):
    """Restore an earlier prompt: its previews (the newest viewed and selected) and its text in the prompt box."""
    if r is None or stale(st) or not 0 <= r < len(st["runs"]):
        return (gr.skip(),) * 8
    switch(st, r)
    return (st, gal(st), panel(st), status_done(f"Restored an earlier prompt ({len(flat(st))} previews)."),
            picks(st), *earlier(st), st["runs"][r]["prompt"])


def on_load():
    """A new page shows the model that is loaded or being loaded (the layout's defaults are the start model's).
    Read from its config, so this also works mid-switch, when no model is on the card."""
    name = M["target"]
    c = load_config(name)
    sp = menu_speedups(c["schedules"]["trained" if bool(args.lora) and name == args.model else "free"])
    video = "frames" in c["defaults"]
    return (gr.Dropdown(value=name),
            gr.Dropdown(choices=[(f"{float(s):g}×", s) for s in sp], value=c["defaults"].get("speedup", sp[0])),
            gr.Dropdown(choices=[(f"Refine at {float(s):g}×", s) for s in sp], value=sp[-1]),
            gr.Slider(maximum=4 if video else 8, value=4),
            gr.Textbox(placeholder="Describe a video…" if video else "Describe an image…"), uuid.uuid4().hex)


def on_model(name):
    if M["cur"] is not None and M["cur"].name == name:  # no local reference: the old model must be freeable
        yield (gr.skip(),) * 11
        return
    yield (gr.skip(),) * 7 + (status_running(f"Loading {pretty(name)}", load_time.get(name)),) + (gr.skip(),) * 3
    m = load(name)
    hint = "Describe a video…" if m.video else "Describe an image…"
    yield (None, [], panel(None),
           gr.Dropdown(choices=m.choices, value=m.default),
           gr.Dropdown(choices=m.refine_choices, value=m.refine_default),
           gr.Slider(maximum=m.max_seeds, value=min(4, m.max_seeds)),
           gr.Textbox(placeholder=hint),
           status_done(f"<b>{html.escape(m.label)}</b> loaded in {secs(load_time[name])}."),
           gr.CheckboxGroup(choices=[], value=[]), *earlier(None))


def plan_preview(m, st, prompt, seeds, speedup):
    """Which requested seeds need work: new ones (batched from noise) and earlier ones without a version at this
    speed-up (resumed from their saved state); the rest are only shown. Returns (run, new, redo, have, preds)."""
    r = None if stale(st) else next((j for j, x in enumerate(st["runs"]) if x["prompt"] == prompt), None)
    where = {} if stale(st) else {(it["run"], it["seed"]): i for i, it in enumerate(st["items"])}
    new = [s for s in seeds if (r, s) not in where]
    old = [where[(r, s)] for s in seeds if (r, s) in where]
    redo = [i for i in old if version_at(st["items"][i], speedup) is None]
    have = [i for i in old if i not in redo]
    counts = m.table[speedup]["steps"]
    preds = ([predict(m, counts, 0, len(new))] if new else []) + [
        predict(m, counts, k if counts[0] >= k else 0) for k in (st["items"][i]["state"][0] for i in redo)]
    return r, new, redo, have, preds


def dur_preview(model_name, prompt, n_seeds, first_seed, speedup, st=None, tok=None):
    m = M["cur"]
    if m is None or m.name != model_name or speedup not in m.table or not prompt or not prompt.strip():
        return GPU_MAX
    seeds = list(range(int(first_seed), int(first_seed) + min(int(n_seeds), m.max_seeds)))
    *_, preds = plan_preview(m, st, prompt.strip(), seeds, speedup)
    return budget(preds) + 5  # + encoding


@gpu(dur_preview)
@guard(7)
def on_preview(model_name, prompt, n_seeds, first_seed, speedup, st=None, tok=None):
    if M["cur"] is None or M["cur"].name != model_name:  # the menu is the truth: another tab may have switched
        yield *SKIP4, status_running(f"Loading {pretty(model_name)}", load_time.get(model_name)), gr.skip(), gr.skip(), gr.skip()
        load(model_name)
    m = M["cur"]
    if not prompt or not prompt.strip():
        yield *SKIP4, status_done("Write a prompt first."), gr.skip(), gr.skip(), gr.skip()
        return
    if speedup not in m.table:
        yield *SKIP4, status_done("Pick a speed-up."), gr.skip(), gr.skip(), gr.skip()
        return
    prompt = prompt.strip()
    n = min(int(n_seeds), m.max_seeds)
    seeds = list(range(int(first_seed), int(first_seed) + n))
    r, new, redo, have, preds = plan_preview(m, st, prompt, seeds, speedup)
    if stale(st):
        st = dict(model=m.name, runs=[], items=[], view=None, sel=[], cur=None)
    if new or redo:
        est = estimate(m, sum(preds)) if all(p is not None for p in preds) else None
        if est is not None and r is None:
            est += calib[m.name]["enc"]
        yield *SKIP4, status_running(f"Previewing {len(new) + len(redo)} seed{'s' * (len(new) + len(redo) > 1)} "
                                     f"at {float(speedup):g}×", est), gr.skip(), gr.skip(), gr.skip()
    t0 = time.time()
    if r is None:  # a new prompt: encode it once for the whole history
        with torch.no_grad():
            cond = m.pf.encode(prompt)
        sync()
        calib[m.name]["enc"] = time.time() - t0
        st["runs"].append(dict(prompt=prompt, cond=dev_of(cond, "cpu")))
        r = len(st["runs"]) - 1
    cond = st["runs"][r]["cond"]
    t1 = time.time()
    if new:
        noise = m.pf.noise(new).cpu()
        its = [dict(run=r, seed=s, noise=noise[j:j + 1], state=(0, noise[j:j + 1]), prevs=[], full=None)
               for j, s in enumerate(new)]
        x = run_preview(m, cond, its, speedup)
        for it, path in zip(its, save(m, x, "preview")):
            add_version(it, path, speedup, x)
        st["items"].extend(its)
        sync()
        learn(m, preds[0], time.time() - t1)
    for j, i in enumerate(redo):
        t2 = time.time()
        it = st["items"][i]
        x = run_preview(m, cond, [it], speedup)
        add_version(it, save(m, x, "preview")[0], speedup, x)
        sync()
        learn(m, preds[len(preds) - len(redo) + j], time.time() - t2)
    took = time.time() - t1
    where = {(it["run"], it["seed"]): i for i, it in enumerate(st["items"])}
    i0 = where[(r, seeds[0])]
    moved_on = st["cur"] is not None and st["cur"] != r
    switch(st, r)
    st["view"] = (i0, version_at(st["items"][i0], speedup))
    st["sel"] = [i0]  # the viewed seed is the selected one
    prune(st)
    made = len(new) + len(redo)
    if made:
        full_est = estimate(m, predict_full(m, 0))
        tail = f" · a full run ≈ {secs(full_est)} each" if full_est else ""
        enc = time.time() - t0 - took
        shown = f" ({len(have)} already previewed at {float(speedup):g}×)" if have else ""
        msg = (f"<b>{made} preview{'s' * (made > 1)}</b> at {float(speedup):g}× in {secs(took + enc)} "
               f"({secs(took / made)} each){tail}{shown}. Click a preview to view and select it; tick more seeds under <b>Continue seeds</b>.")
    else:
        msg = f"Already previewed at {float(speedup):g}×; showing {label(st, i0)}."
    if moved_on:
        msg += " The previous prompt's previews are under <b>Earlier prompts</b>."
    yield st, gal(st), panel(st), status_done(msg), picks(st), *earlier(st)


def on_view(st, evt: gr.SelectData):
    """A click on a preview shows it in the panel and ticks its seed alone (the pills tick several)."""
    if stale(st):
        return gr.skip(), gr.skip(), gr.skip()
    st["view"] = flat(st)[evt.index]
    st["sel"] = [st["view"][0]]
    return st, panel(st), picks(st)


def on_pick(st, pick):
    """The ticked seeds: those Refine and Generate act on."""
    if stale(st):
        return gr.skip()
    st["sel"] = sorted(pick or [])
    return st


def refine_todo(m, st, speedup):
    """Ticked items without a version at this speed-up, and their predicted times."""
    counts = m.table[speedup]["steps"]
    todo = [i for i in st["sel"] if version_at(st["items"][i], speedup) is None]
    return todo, [predict(m, counts, k if counts[0] >= k else 0) for k in (st["items"][i]["state"][0] for i in todo)]


def dur_refine(st, speedup, tok=None):
    m = M["cur"]
    if stale(st) or not st["sel"] or speedup not in m.table:
        return 20
    _, p = refine_todo(m, st, speedup)
    return budget(p[:fit(p)]) if p else 20


@gpu(dur_refine)
@guard(4)
def on_refine(st, speedup, tok=None):
    m = M["cur"]
    if stale(st):
        yield *SKIP4, status_done("Preview first, then tick seeds.")
        return
    if not st["sel"]:
        yield *SKIP4, status_done("Tick the seeds to refine first.")
        return
    todo, preds = refine_todo(m, st, speedup)
    if not todo:
        yield *SKIP4, status_done(f"The ticked seeds already have previews at {float(speedup):g}×.")
        return
    nfit = fit(preds)
    rest = len(todo) - nfit
    todo, preds = todo[:nfit], preds[:nfit]
    n = len(todo)
    t_all = time.time()
    for j, i in enumerate(todo):
        it = st["items"][i]
        left = estimate(m, sum(preds[j:])) if all(p is not None for p in preds[j:]) else None
        yield *SKIP4, status_running(f"Refining {label(st, i)} at {float(speedup):g}× ({j + 1} of {n})",
                                     left, estimate(m, preds[j]), left=n > 1)
        t0 = time.time()
        x = run_preview(m, st["runs"][it["run"]]["cond"], [it], speedup)
        v = add_version(it, save(m, x, "refine")[0], speedup, x)
        sync()
        learn(m, preds[j], time.time() - t0)
        st["view"] = (i, v)
        yield st, gal(st), panel(st), gr.skip()
    took = time.time() - t_all
    yield st, gr.skip(), gr.skip(), status_done(
        f"<b>{n} preview{'s' * (n > 1)}</b> refined at {float(speedup):g}× in {secs(took)}"
        + (f" ({secs(took / n)} each)." if n > 1 else ".") + " Earlier versions stay in the history."
        + (f" {rest} more ticked: press <b>Refine preview</b> again." if rest else ""))


def full_todo(m, st):
    todo = [i for i in st["sel"] if st["items"][i]["full"] is None]
    return todo, [predict_full(m, st["items"][i]["state"][0]) for i in todo]


def dur_full(st, tok=None):
    m = M["cur"]
    if stale(st):
        return 20
    _, p = full_todo(m, st)
    return budget(p[:fit(p)]) if p else 20


@gpu(dur_full)
@guard(4)
def on_full(st, tok=None):
    m = M["cur"]
    if stale(st):
        yield *SKIP4, status_done("Preview first, then tick seeds.")
        return
    todo, preds = full_todo(m, st)
    if not todo:
        yield *SKIP4, status_done("Tick the seeds to continue first." if not st["sel"] else
                                  "The ticked seeds already have their full outputs.")
        return
    nfit = fit(preds)
    rest = len(todo) - nfit
    todo, preds = todo[:nfit], preds[:nfit]
    n = len(todo)
    t_all = time.time()
    for j, i in enumerate(todo):
        it = st["items"][i]
        k = it["state"][0]
        left = estimate(m, sum(preds[j:])) if all(p is not None for p in preds[j:]) else None
        yield *SKIP4, status_running(
            f"Full output of {label(st, i)} ({j + 1} of {n}), resuming after {k} of {m.N} steps",
            left, estimate(m, preds[j]), left=n > 1, full=True)
        t0 = time.time()
        with torch.no_grad():
            dev = m.pf.device
            x = m.pf.decode(m.pf.full(dev_of(st["runs"][it["run"]]["cond"], dev), it["noise"].to(dev),
                                      state=(k, it["state"][1].to(dev))))
        path = save(m, x, "full")[0]
        sync()
        learn(m, preds[j], time.time() - t0)
        w, h = wh(x)
        it["full"] = dict(path=path, w=w, h=h)
        st["view"] = (i, len(it["prevs"]) - 1)
        yield st, gal(st), panel(st), gr.skip()
    took = time.time() - t_all
    ks = sorted({st["items"][i]["state"][0] for i in todo})
    yield st, gr.skip(), gr.skip(), status_done(
        f"<b>{n} full output{'s' * (n > 1)}</b> in {secs(took)}" + (f" ({secs(took / n)} each)" if n > 1 else "")
        + f", resumed after {'/'.join(map(str, ks))} saved steps."
        + (f" {rest} more ticked: press <b>Generate full output</b> again." if rest else ""))


# ---- layout -----------------------------------------------------------------------------------------------------
CSS = """
/* The project page's look (preflop-page/index.html): dark ground first, Barlow body, Barlow Semi Condensed labels and
   buttons, pill controls. Colour carries the paper's meaning, as on the page: orange = preview, blue = full-resolution
   compute, purple = the user's choices. Base colours come from THEME below. ?embed=1 (the page's iframe) drops the
   header and footer; the page sets the theme with ?__theme= and a postMessage (see HEAD). */
:root{--pf-prev:#b4561f;--pf-on-prev:#ffffff;--pf-full:#2f6787;--pf-user:#6a55b0;--pf-panel:#dfe6e4}
.dark{--pf-prev:#e8925e;--pf-on-prev:#1a0f08;--pf-full:#86b4cf;--pf-user:#a797dc;--pf-panel:#1b282d}
.gradio-container{max-width:1280px!important;margin:0 auto!important}
/* embedded (?embed=1): flush content on a transparent ground, sized by its content (the page sets the frame's height) */
.pf-embed #pf-head,.pf-embed footer{display:none!important}
html.pf-embed,.pf-embed body,.pf-embed gradio-app,.pf-embed .gradio-container,.pf-embed .main,.pf-embed .main>.wrap,
.pf-embed .wrap>.contain{background:transparent!important;min-height:0!important;height:auto!important}
.pf-embed .gradio-container{padding:0!important;margin:0!important;max-width:none!important}
.pf-embed .main.app{padding:0!important;max-width:none!important}
/* the frame stays transparent only while its colour scheme matches the page's; follow the theme class */
html.pf-embed{color-scheme:light}
html.pf-embed:has(body.dark){color-scheme:dark}
footer{opacity:.6}
button,.pf-flabel,.pf-brand,.pf-tag,label>span,.label-wrap>span,.pf-cmp figcaption{font-family:"Barlow Semi Condensed","Barlow",system-ui,sans-serif!important}
button{font-weight:600!important}
.pf-top{display:flex;align-items:center;gap:14px;min-height:56px;margin:0 0 4px;border-bottom:1px solid var(--border-color-primary)}
.pf-brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:27px;letter-spacing:.005em}
.pf-brand i{width:12px;height:12px;border-radius:50%;background:var(--pf-prev);display:inline-block}
.pf-tag{font-size:15px;font-weight:600;color:var(--body-text-color-subdued);border:1.5px solid var(--border-color-primary);
  border-radius:999px;padding:3px 11px}
.pf-lead{margin:10px 0 4px;color:var(--body-text-color-subdued);font-size:17.5px;max-width:90ch}
#pf-controls{align-items:center}
/* buttons: orange runs a preview, blue a full-resolution output; outlined pills elsewhere, as on the page */
#pf-go{align-self:center;flex-grow:0!important;height:46px;min-height:0;padding:0 28px;font-size:18px}
#pf-go,#pf-go:hover{background:var(--pf-prev)!important;border-color:var(--pf-prev)!important;color:var(--pf-on-prev)!important}
#pf-full,#pf-full:hover{background:var(--pf-full)!important;border-color:var(--pf-full)!important;color:var(--body-background-fill)!important}
#pf-go:hover,#pf-full:hover{filter:brightness(1.08)}
#pf-refine{border-color:var(--pf-prev)!important;color:var(--pf-prev)!important;background:transparent!important}
#pf-refine:hover{background:var(--pf-prev)!important;color:var(--pf-on-prev)!important}
button.secondary:not(#pf-refine):hover{background:transparent!important;color:var(--body-text-color)!important;
  border-color:var(--body-text-color)!important}
/* framed action card */
#pf-actions{border:1px solid var(--border-color-primary);border-radius:12px;background:var(--block-background-fill);
  padding:12px 16px;gap:12px;align-items:center;flex-wrap:wrap}
#pf-actions:not(:has(#pf-pick label)){display:none}
#pf-flabel{flex:none!important;min-width:0!important;width:auto!important}
.pf-flabel{font-weight:600;font-size:20px;white-space:nowrap}
#pf-pick{align-self:center}
#pf-pick label,#pf-earlier-list label{border-radius:999px!important;font-size:15.5px}
#pf-pick label input,#pf-earlier-list label input{display:none}
#pf-pick label:hover,#pf-earlier-list label:hover{border-color:var(--body-text-color)!important}
#pf-refat{max-width:190px}
/* gallery: the viewed preview is outlined in the user's colour (THEME's accent) */
#pf-gallery .thumbnail-item{border-radius:4px}
#pf-gallery .caption-label{font-size:13px}
#pf-hist:has(#pf-gallery .empty){display:none}
#pf-hist{gap:6px}
#pf-histhead{align-items:center;justify-content:space-between;flex-wrap:nowrap!important}
#pf-histhead>*{flex:0 1 auto!important;width:auto!important;min-width:0!important}
#pf-clear{padding:5px 17px!important;min-height:0;font-size:15px}
.pf-hint{margin-left:12px;color:var(--body-text-color-subdued);font-size:15px}
#pf-earlier{margin-top:18px;border:1px solid var(--border-color-primary);border-radius:12px;background:transparent}
#pf-earlier .label-wrap span{font-size:15.5px;color:var(--body-text-color-subdued)}
.pf-prompt{margin:0;font-size:17px;line-height:1.4;max-width:120ch}
.pf-rows{display:flex;flex-direction:column;gap:22px;container-type:inline-size}
#pf-statusrow{align-items:center;gap:14px;justify-content:flex-start;flex-wrap:nowrap!important}
#pf-statusrow>*{flex:0 1 auto!important;width:auto!important;min-width:0!important}
/* Cancel shows only while a job runs (the status holds a running bar) */
#pf-cancel{flex:none;display:none}
#pf-statusrow:has(.pf-run) #pf-cancel{display:inline-flex}
.pf-cmp{display:flex;gap:18px;align-items:flex-start}
/* preview and full output at one scale: min(native, the row fitted to the width); --w native px, --tot row width */
.pf-cmp figure{margin:0;flex:none;width:min(calc(var(--w) * 1px), calc(var(--w) * (100cqw - 18px) / var(--tot)))}
.pf-cmp img,.pf-cmp video{display:block;width:100%;height:auto;border-radius:3px}
.pf-cmp figcaption{font-size:15.5px;color:var(--body-text-color-subdued);margin:0 0 6px}
.pf-cmp figcaption b{color:var(--pf-prev);font-weight:600}
.pf-cmp figure+figure figcaption b{color:var(--pf-full)}
.pf-slot{display:grid;place-items:center;border:1.5px dashed var(--border-color-primary);border-radius:3px;
  color:var(--body-text-color-subdued);font-size:16px;padding:16px;text-align:center}
.pf-empty{color:var(--body-text-color-subdued);font-size:17px;padding:18px 2px;max-width:95ch}
.pf-status{display:flex;align-items:center;gap:12px;min-height:34px;font-size:16.5px}
.pf-mute{color:var(--body-text-color-subdued)}
.pf-bar{position:relative;flex:none;width:160px;height:6px;border-radius:3px;background:var(--pf-panel);overflow:hidden}
.pf-bar i{position:absolute;inset:0;width:0;background:var(--pf-prev);animation:pf-fill linear forwards}
.pf-barfull i{background:var(--pf-full)}
.pf-indef i{width:30%;animation:pf-slide 1.1s ease-in-out infinite}
@keyframes pf-fill{to{width:96%}}
@keyframes pf-slide{from{transform:translateX(-100%)}to{transform:translateX(340%)}}
"""

# the page's tokens (preflop-page/index.html :root): ground, surface, panel, ink, muted, line, user (light / dark)
G, S, P, INK, MUT, LINE, USER = "#eef2f0", "#ffffff", "#dfe6e4", "#142024", "#55636a", "#cdd7d6", "#6a55b0"
G_D, S_D, P_D, INK_D, MUT_D, LINE_D, USER_D = "#0f1517", "#152024", "#1b282d", "#e6ece9", "#97a5a6", "#26353b", "#a797dc"
HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" '
        'href="https://fonts.gstatic.com" crossorigin><link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        'family=Barlow:ital,wght@0,400;0,500;0,600;1,400&family=Barlow+Semi+Condensed:wght@500;600;700&display=swap">'
        # embedded in the project page (?embed=1): no header (CSS), follow the page's theme switch, and post the content
        # height so a cross-origin page can size the frame ({type:"preflop-height", height})
        '<script>(()=>{const emb=new URLSearchParams(location.search).has("embed");'
        'if(emb)document.documentElement.classList.add("pf-embed");'
        'addEventListener("message",e=>{const d=e.data;if(!d||d.type!=="preflop-theme")return;'
        'document.body.classList.toggle("dark",d.theme==="dark")});'
        'if(!emb||parent===window)return;let last=0;'
        'const post=c=>{const h=Math.ceil(c.getBoundingClientRect().height);'
        'if(h>0&&h!==last){last=h;parent.postMessage({type:"preflop-height",height:h},"*")}};'
        # a restarted server leaves the embedded page dead (its session is gone): reload once it is back
        'let down=false;setInterval(()=>fetch(location.href,{method:"HEAD",cache:"no-store"})'
        '.then(r=>{if(r.ok&&down)location.reload();down=!r.ok}).catch(()=>{down=true}),4000);'
        'const hook=()=>{const c=document.querySelector(".gradio-container");if(!c)return false;'
        'new ResizeObserver(()=>post(c)).observe(c);post(c);return true};'
        'if(!hook()){const mo=new MutationObserver(()=>{if(hook())mo.disconnect()});'
        'mo.observe(document.documentElement,{childList:true,subtree:true})}})()'
        '</script>')

THEME = gr.themes.Base(
    primary_hue="orange", neutral_hue="slate", radius_size="sm", spacing_size="sm", text_size="lg",
    font=[gr.themes.Font("Barlow"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")],
    font_mono=[gr.themes.Font("ui-monospace"), gr.themes.Font("monospace")],
).set(
    body_background_fill=G, body_background_fill_dark=G_D, body_text_color=INK, body_text_color_dark=INK_D,
    body_text_color_subdued=MUT, body_text_color_subdued_dark=MUT_D,
    background_fill_primary=S, background_fill_primary_dark=S_D,
    background_fill_secondary=G, background_fill_secondary_dark=G_D,
    block_background_fill=S, block_background_fill_dark=S_D, block_border_color=LINE, block_border_color_dark=LINE_D,
    block_radius="12px", block_shadow="none", block_label_text_color=MUT, block_label_text_color_dark=MUT_D,
    block_label_text_size="15px", block_title_text_color=MUT, block_title_text_color_dark=MUT_D,
    border_color_primary=LINE, border_color_primary_dark=LINE_D, panel_border_color=LINE, panel_border_color_dark=LINE_D,
    input_background_fill=G, input_background_fill_dark=G_D, input_border_color=LINE, input_border_color_dark=LINE_D,
    input_border_color_focus=USER, input_border_color_focus_dark=USER_D, input_radius="8px", input_shadow="none",
    color_accent=USER, color_accent_soft=P, color_accent_soft_dark=P_D,
    slider_color=USER, slider_color_dark=USER_D,
    button_large_radius="999px", button_medium_radius="999px", button_small_radius="999px",
    button_primary_background_fill=INK, button_primary_background_fill_dark=INK_D,
    button_primary_background_fill_hover=INK, button_primary_background_fill_hover_dark=INK_D,
    button_primary_border_color=INK, button_primary_border_color_dark=INK_D,
    button_primary_border_color_hover=INK, button_primary_border_color_hover_dark=INK_D,
    button_primary_text_color=G, button_primary_text_color_dark=G_D,
    button_primary_text_color_hover=G, button_primary_text_color_hover_dark=G_D,
    button_secondary_background_fill="transparent", button_secondary_background_fill_dark="transparent",
    button_secondary_background_fill_hover="transparent", button_secondary_background_fill_hover_dark="transparent",
    button_secondary_border_color=LINE, button_secondary_border_color_dark=LINE_D,
    button_secondary_border_color_hover=INK, button_secondary_border_color_hover_dark=INK_D,
    button_secondary_text_color=INK, button_secondary_text_color_dark=INK_D,
    button_secondary_text_color_hover=INK, button_secondary_text_color_hover_dark=INK_D,
    checkbox_label_background_fill="transparent", checkbox_label_background_fill_dark="transparent",
    checkbox_label_background_fill_hover="transparent", checkbox_label_background_fill_hover_dark="transparent",
    checkbox_label_background_fill_selected=USER, checkbox_label_background_fill_selected_dark=USER_D,
    checkbox_label_text_color_selected=G, checkbox_label_text_color_selected_dark=G_D,
    checkbox_label_border_color=LINE, checkbox_label_border_color_dark=LINE_D,
    checkbox_label_border_color_selected=USER, checkbox_label_border_color_selected_dark=USER_D,
    checkbox_label_border_width="1.5px", checkbox_label_border_width_dark="1.5px", checkbox_label_shadow="none",
    checkbox_label_padding="6px 14px",
    button_border_width="1.5px", button_border_width_dark="1.5px", button_primary_shadow="none", button_secondary_shadow="none",
    button_primary_shadow_hover="none", button_secondary_shadow_hover="none",
)

m0 = load(args.model)
with gr.Blocks(title="PreFLOP demo") as ui:
    gr.HTML(elem_id="pf-head", padding=False, value='<header class="pf-top"><span class="pf-brand"><i></i>PreFLOP</span><span class="pf-tag">Live demo</span>'
            '</header><p class="pf-lead">Fast, faithful previews of image and video generation. Preview several seeds, '
            'then continue the ones you like from their saved states.</p>')
    st = gr.State()
    tok = gr.State()  # this page's session token (cancellation)
    with gr.Row(equal_height=True, elem_id="pf-controls"):
        model = gr.Dropdown([(pretty(n), n) for n in MODELS], value=m0.name, label="Model", scale=2, min_width=150)
        prompt = gr.Textbox(label="Prompt", placeholder="Describe a video…" if m0.video else "Describe an image…",
                            lines=1, max_lines=3, scale=6)
        n_seeds = gr.Slider(1, m0.max_seeds, value=4, step=1, label="Seeds", scale=2, min_width=130)
        first_seed = gr.Number(value=0, precision=0, label="First seed", scale=1, min_width=90)
        speedup = gr.Dropdown(m0.choices, value=m0.default, label="Speed-up", scale=1, min_width=90)
        go = gr.Button("Preview", variant="primary", scale=1, min_width=110, elem_id="pf-go")
    with gr.Row(equal_height=True, elem_id="pf-statusrow"):
        status = gr.HTML(status_done(""), elem_id="pf-status")
        cancel_btn = gr.Button("Cancel", size="sm", variant="secondary", scale=0, min_width=90, elem_id="pf-cancel")
    with gr.Column(elem_id="pf-hist"):  # hidden while empty
        with gr.Row(elem_id="pf-histhead"):
            gr.HTML('<span class="pf-flabel">History</span><span class="pf-hint">click a preview to view and select it · ✓ has its full output</span>',
                    padding=False)
            clear_btn = gr.Button("Clear", size="sm", variant="secondary", scale=0, min_width=80, elem_id="pf-clear")
        gallery = gr.Gallery(show_label=False, columns=GALLERY_COLS, fit_columns=False, height=158,
                             object_fit="contain", allow_preview=False, elem_id="pf-gallery", buttons=[])
    with gr.Row(equal_height=True, elem_id="pf-actions"):  # framed; hidden until there are previews
        gr.HTML('<span class="pf-flabel">Continue seeds</span>', elem_id="pf-flabel", padding=False)
        pick = gr.CheckboxGroup([], value=[], show_label=False, container=False, elem_id="pf-pick", scale=3,
                                min_width=200)
        speedup2 = gr.Dropdown(m0.refine_choices, value=m0.refine_default, show_label=False, container=False,
                               scale=1, min_width=150, elem_id="pf-refat")
        ref_btn = gr.Button("Refine preview", size="md", scale=1, min_width=140, elem_id="pf-refine")
        full_btn = gr.Button("Generate full output", variant="primary", size="md", scale=1, min_width=190,
                             elem_id="pf-full")
    cmp = gr.HTML(panel(None))
    with gr.Accordion("Earlier prompts", open=False, visible=False, elem_id="pf-earlier") as acc:
        older = gr.Radio([], value=None, show_label=False, container=False, elem_id="pf-earlier-list")

    outs = [st, gallery, cmp, status]
    pouts = outs + [pick, older, acc]
    model.change(on_model, [model], [st, gallery, cmp, speedup, speedup2, n_seeds, prompt, status, pick, older, acc],
                 show_progress="hidden")
    go.click(on_preview, [model, prompt, n_seeds, first_seed, speedup, st, tok], pouts, show_progress="hidden")
    prompt.submit(on_preview, [model, prompt, n_seeds, first_seed, speedup, st, tok], pouts, show_progress="hidden")
    clear_btn.click(on_clear, None, pouts, show_progress="hidden")
    ui.load(on_load, None, [model, speedup, speedup2, n_seeds, prompt, tok], show_progress="hidden")
    gallery.select(on_view, [st], [st, cmp, pick], show_progress="hidden")
    older.change(on_earlier, [st, older], pouts + [prompt], show_progress="hidden")
    pick.change(on_pick, [st, pick], [st], show_progress="hidden")
    ref_btn.click(on_refine, [st, speedup2, tok], outs, show_progress="hidden")
    full_btn.click(on_full, [st, tok], outs, show_progress="hidden")
    # runs at once (not queued behind the job, no GPU); the job itself reports "Cancelled" within one step
    cancel_btn.click(on_cancel, [tok], None, concurrency_limit=None, show_progress="hidden",
                     js="() => { const s = document.querySelector('#pf-status .pf-run span');"
                        " if (s) s.textContent = 'Cancelling…'; return [...arguments]; }")

del m0  # only M["cur"] may hold the model, so a switch frees it
ui.queue(default_concurrency_limit=1).launch(server_port=args.port, allowed_paths=[out_dir], theme=THEME, css=CSS,
                                                head=HEAD)
