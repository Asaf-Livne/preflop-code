"""VideoReward (VideoAlign; Liu et al. 2025, "Improving Video Generation with Human Feedback", arXiv 2501.13918): a
reference-free human-preference reward of a video given its text prompt, the paper's "VideoReward Overall".

Ported from KwaiVGI/VideoAlign @ 219ab9d (inference.py, vision_process.py, prompt_template.py, trainer.py:Qwen2VLRewardModelBT)
and checkpoint KwaiVGI/VideoReward (checkpoint-11352: Qwen2-VL-2B-Instruct + LoRA r=64, three <|*_reward|> tokens), at the
settings the paper scored with (tasks/videoreward/k7.py): 2 frames per second of the clip's own timing (uniform, 10 of Wan's
81 frames at 16 fps), frames bicubic-resized to a multiple of 28 with <= 200704 pixels, bf16, sdpa attention, batch of one,
use_norm=True with the checkpoint's own mean / std, Overall = VQ + MQ + TA. Unlike the original (transformers 4.45) this runs
on the pinned transformers 4.5x/4.57; the language model is still called with plain 1-D positions, as the original does.
"""
from __future__ import annotations

import json
import math

import torch
from torch import nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

VR, QWEN = "KwaiVGI/VideoReward", "Qwen/Qwen2-VL-2B-Instruct"
TOKENS = ["<|VQ_reward|>", "<|MQ_reward|>", "<|TA_reward|>"]
MAX_PIXELS, MIN_PIXELS, FACTOR = 200704, 128 * 28 * 28, 28  # config's max_frame_pixels; qwen-vl-utils VIDEO_MIN_PIXELS

PROMPT = """
You are tasked with evaluating a generated video based on three distinct criteria: Visual Quality, Motion Quality, and Text Alignment. Please provide a rating from 0 to 10 for each of the three categories, with 0 being the worst and 10 being the best. Each evaluation should be independent of the others.

**Visual Quality:**  
Evaluate the overall visual quality of the video, with a focus on static factors. The following sub-dimensions should be considered:
- **Reasonableness:** The video should not contain any significant biological or logical errors, such as abnormal body structures or nonsensical environmental setups.
- **Clarity:** Evaluate the sharpness and visibility of the video. The image should be clear and easy to interpret, with no blurring or indistinct areas.
- **Detail Richness:** Consider the level of detail in textures, materials, lighting, and other visual elements (e.g., hair, clothing, shadows).
- **Aesthetic and Creativity:** Assess the artistic aspects of the video, including the color scheme, composition, atmosphere, depth of field, and the overall creative appeal. The scene should convey a sense of harmony and balance.
- **Safety:** The video should not contain harmful or inappropriate content, such as political, violent, or adult material. If such content is present, the image quality and satisfaction score should be the lowest possible. 

Please provide the ratings of Visual Quality: <|VQ_reward|>
END

**Motion Quality:**  
Assess the dynamic aspects of the video, with a focus on dynamic factors. Consider the following sub-dimensions:
- **Stability:** Evaluate the continuity and stability between frames. There should be no sudden, unnatural jumps, and the video should maintain stable attributes (e.g., no fluctuating colors, textures, or missing body parts).
- **Naturalness:** The movement should align with physical laws and be realistic. For example, clothing should flow naturally with motion, and facial expressions should change appropriately (e.g., blinking, mouth movements).
- **Aesthetic Quality:** The movement should be smooth and fluid. The transitions between different motions or camera angles should be seamless, and the overall dynamic feel should be visually pleasing.
- **Fusion:** Ensure that elements in motion (e.g., edges of the subject, hair, clothing) blend naturally with the background, without obvious artifacts or the feeling of cut-and-paste effects.
- **Clarity of Motion:** The video should be clear and smooth in motion. Pay attention to any areas where the video might have blurry or unsteady sections that hinder visual continuity.
- **Amplitude:** If the video is largely static or has little movement, assign a low score for motion quality.

Please provide the ratings of Motion Quality: <|MQ_reward|>
END

**Text Alignment:**  
Assess how well the video matches the textual prompt across the following sub-dimensions:
- **Subject Relevance** Evaluate how accurately the subject(s) in the video (e.g., person, animal, object) align with the textual description. The subject should match the description in terms of number, appearance, and behavior.
- **Motion Relevance:** Evaluate if the dynamic actions (e.g., gestures, posture, facial expressions like talking or blinking) align with the described prompt. The motion should match the prompt in terms of type, scale, and direction.
- **Environment Relevance:** Assess whether the background and scene fit the prompt. This includes checking if real-world locations or scenes are accurately represented, though some stylistic adaptation is acceptable.  
- **Style Relevance:** If the prompt specifies a particular artistic or stylistic style, evaluate how well the video adheres to this style.
- **Camera Movement Relevance:** Check if the camera movements (e.g., following the subject, focus shifts) are consistent with the expected behavior from the prompt.

Textual prompt - {text_prompt}
Please provide the ratings of Text Alignment: <|TA_reward|>
END
"""  # prompt_template.py:DETAILED_PROMPT_WITH_SPECIAL_TOKEN, verbatim


def _smart_resize(h: int, w: int, max_pixels: int = MAX_PIXELS, min_pixels: int = MIN_PIXELS) -> tuple[int, int]:
    """vision_process.py:smart_resize: round to multiples of 28, keep the area within [min_pixels, max_pixels]."""
    h_, w_ = max(FACTOR, round(h / FACTOR) * FACTOR), max(FACTOR, round(w / FACTOR) * FACTOR)
    if h_ * w_ > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        h_, w_ = math.floor(h / beta / FACTOR) * FACTOR, math.floor(w / beta / FACTOR) * FACTOR
    elif h_ * w_ < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_, w_ = math.ceil(h * beta / FACTOR) * FACTOR, math.ceil(w * beta / FACTOR) * FACTOR
    return h_, w_


def sample(x: torch.Tensor, fps: float = 16.0, sample_fps: float = 2.0) -> torch.Tensor:
    """[F, 3, H, W] float in [0, 1] (a clip played at `fps`) -> [T, 3, h, w] float in [0, 255]: T frames at `sample_fps`
    evenly spaced (smart_nframes: even count, >= 4), 8-bit, bicubic + antialias on the CPU, then quantised again, as the
    original's uint8 decode + torchvision resize."""
    n = len(x)
    t = min(max(round(n / fps * sample_fps / 2) * 2, 4), n // 2 * 2)
    idx = torch.linspace(0, n - 1, t).round().long()
    v = (x[idx].float().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
    v = transforms.functional.resize(v, list(_smart_resize(*v.shape[-2:])), interpolation=InterpolationMode.BICUBIC,
                                     antialias=True)
    return v.float()


def load(device="cuda"):
    """-> (model, processor, norm): Qwen2-VL-2B + LoRA + rm_head loaded from KwaiVGI/VideoReward's model.pth, in bf16."""
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    ck = snapshot_download(VR)
    cfg = json.load(open(f"{ck}/model_config.json"))
    proc = AutoProcessor.from_pretrained(QWEN, padding_side="right")
    proc.tokenizer.add_special_tokens({"additional_special_tokens": TOKENS})
    m = Qwen2VLForConditionalGeneration.from_pretrained(QWEN, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    m.resize_token_embeddings(len(proc.tokenizer))
    m.rm_head = nn.Linear(getattr(m.config, 'text_config', m.config).hidden_size, 1, bias=False).to(torch.bfloat16)
    lc = cfg["peft_lora_config"]  # LoRA on every linear of the language model (train_reward.py:find_target_linear_names)
    targets = [n for n, k in m.named_modules() if isinstance(k, nn.Linear)
               and not any(e in n for e in lc["lora_namespan_exclude"])]
    m = get_peft_model(m, LoraConfig(target_modules=targets, r=lc["lora_r"], lora_alpha=lc["lora_alpha"],
                                     lora_dropout=lc["lora_dropout"], task_type=lc["lora_task_type"], bias="none"))
    sd = torch.load(f"{ck}/checkpoint-11352/model.pth", map_location="cpu")  # transformers 4.45 names
    p = "base_model.model."
    if hasattr(m.base_model.model.model, "language_model"):  # >= 4.52 nests the language model and the vision tower
        sd = {(p + "model.language_model." + k[len(p + "model."):] if k.startswith(p + "model.") else
               p + "model.visual." + k[len(p + "visual."):] if k.startswith(p + "visual.") else k): v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    # the original casts the whole model with .to(bfloat16) after from_pretrained: that also rounds the rotary inv_freq buffers
    # to bf16 (the paper's scores include it; without it they move by ~0.1) and keeps the LoRA weights in bf16
    return m.to(device, torch.bfloat16).eval().requires_grad_(False), proc, cfg["inference_config"]


@torch.no_grad()
def reward(net, x: torch.Tensor, prompt: str, fps: float = 16.0) -> dict[str, float]:
    """VideoReward of the clip x [F, 3, H, W] in [0, 1] for its prompt: {"VQ", "MQ", "TA", "Overall"} (normalised)."""
    model, proc, norm = net
    m = model.base_model.model
    chat = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT.format(text_prompt=prompt)}]}]
    b = proc(text=[proc.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)], videos=[sample(x, fps)],
             padding=True, return_tensors="pt").to(m.device)
    ids = b["input_ids"]
    lm, visual = getattr(m.model, "language_model", m.model), getattr(m.model, "visual", None) or m.visual
    emb = lm.embed_tokens(ids)
    vis = visual(b["pixel_values_videos"].to(visual.dtype), grid_thw=b["video_grid_thw"])
    emb = emb.masked_scatter((ids == m.config.video_token_id).unsqueeze(-1).expand_as(emb), vis.to(emb.dtype))
    h = lm(inputs_embeds=emb, attention_mask=b["attention_mask"], use_cache=False)[0]
    sp = torch.isin(ids, torch.tensor(proc.tokenizer.convert_tokens_to_ids(TOKENS), device=ids.device))
    r = m.rm_head(h)[sp].view(-1).tolist()
    out = {k: (v - norm[k + "_mean"]) / norm[k + "_std"] for k, v in zip(["VQ", "MQ", "TA"], r)}
    return {**out, "Overall": sum(out.values())}
