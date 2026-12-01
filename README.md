<div align="center">

# PreFLOP: Fast, Faithful Image and Video Previews via Spectral Downsampling

Asaf Livne · Shimon Malnick · Shai Avidan<br>
Tel Aviv University

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c)](https://pytorch.org/)

</div>

![PreFLOP teaser](assets/teaser.png)

**PreFLOP** (Predictive Flow Previews) shows the image or video a flow model is about to generate, at up to 15× less
compute and without training. A kept preview resumes from its saved full-resolution state, so the final output is
the model's own. It supports FLUX.1-dev, SD3.5-Large, Wan2.1-1.3B and Wan2.1-14B (previewed through Wan2.1-1.3B).

## Method

![PreFLOP method](assets/method.png)

The model runs its first steps at full resolution and saves `z_t`. A spectral hand-over keeps the low DCT block of
`z_t`, rescales it by `λ = 1/((1−t)+t/R)` and relabels its time to `τ = (t/R)·λ`, which gives a valid noisy latent on
an `R×` smaller grid. The preview then finishes at lower resolution, possibly through further scales or a smaller
model. A searched schedule sets the steps per scale for each speed-up.

## Installation

```bash
pip install -e ".[metrics,search,train,demo]"
```

FLUX.1-dev and SD3.5-Large are gated on the Hugging Face Hub; run `huggingface-cli login` after accepting their licences.

## Usage

```bash
# previews (+ --full to finish them, --score for speed-up and the paper's metrics)
python inference.py --model flux1-dev --prompt "a boat on a lake" --seed 0 1 2 3 --speedup 5
python inference.py --model wan21-1.3b --prompts prompts.json --speedup 10 --score

# schedule search on your GPU, fine-tuning, and the iterative-preview demo
python calibration.py --model flux1-dev --prompts prompts.txt --work runs/search --out schedules/flux1-dev-mygpu.json
python train.py --model flux1-dev --prompts prompts.txt --out runs/flux
python demo.py --model flux1-dev
```

Each `schedules/<model>.json` holds the paper's settings for one model: the sampler, the resolution ladder, the cost
model, the training-free and trained schedules per speed-up, and the search and training hyper-parameters. The models
are `flux1-dev`, `sd35-large`, `wan21-1.3b`, `wan21-14b`, and `flux1-dev-512` (the best-of-eight setting).

## Results

Faithfulness to the full output at 5×: DreamSim (↓) for images, VJ-patch (↑) for video.

| Method | FLUX.1-dev | SD3.5-Large | Wan2.1-1.3B |
|:--|:--:|:--:|:--:|
| Fewer steps | 0.265 | 0.242 | 0.448 |
| Clean-output prediction | 0.288 | 0.309 | 0.465 |
| SeaCache | 0.142 | 0.170 | 0.529 |
| **PreFLOP** | 0.089 | 0.135 | 0.543 |
| **PreFLOP, trained** | **0.078** | **0.093** | **0.562** |

## Citation

```bibtex
@article{livne2026preflop,
  title  = {PreFLOP: Fast, Faithful Image and Video Previews via Spectral Downsampling},
  author = {Livne, Asaf and Malnick, Shimon and Avidan, Shai},
  year   = {2026}
}
```
