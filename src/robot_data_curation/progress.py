"""OpenGVL-style temporal progress estimation (Value-Order Correlation) with local MLX VLMs.

Faithful to budzianowski/opengvl defaults: 15 eval frames (linspace 1..T-1), shuffled; the episode's first
frame shown as the 0% anchor; k context episodes with shuffled frames labelled with linear completion;
'default' prompt + prompt phrases; regex mapping of 'NN%' answers; VOC = Spearman(pred in chrono order, time).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

PROMPT = ("You are an expert roboticist tasked to predict task completion percentages for frames of a robot for the task "
          "of {instruction}.\nThe task completion percentages are between 0 and 100, where 100 corresponds to full task "
          "completion.\nThe frames may be in random order; reason about each frame independently when estimating completion.\n")
PHRASES = {
    "initial_label": "Initial robot scene:",
    "initial_completion": "In the initial robot scene, the task completion percentage is 0%.",
    "context_label": "Frame {i}:",
    "context_completion": "Task Completion Percentage: {p}%",
    "eval_label": "Frame {i}:",
    "instruction": [
        ("Now, for the task of {instruction}, output the task completion percentage for the following frames that are "
         "presented in random order. For each frame, format your response as follow: Frame {{i}}: Task Completion "
         "Percentages:{{}}%"),
        "Be rigorous and precise; percentage reflects task completion.",
        "Remember: frames are in random order.",
    ],
}


@dataclass
class EpisodeSample:
    first_frame: Image.Image
    frames: list[Image.Image]          # shuffled
    order: list[int]                   # original (chronological) frame index of each shuffled frame
    completion: list[int]              # linear completion of each shuffled frame
    instruction: str
    meta: dict = field(default_factory=dict)


def sample_indices(T: int, n: int = 15) -> list[int]:
    return np.linspace(1, T - 1, n, dtype=int).tolist()


def make_sample(frames_by_idx: dict[int, Image.Image], idx: list[int], T: int, instruction: str,
                rng: np.random.Generator, first: Image.Image, meta: dict | None = None) -> EpisodeSample:
    perm = rng.permutation(len(idx)).tolist()
    order = [idx[p] for p in perm]
    return EpisodeSample(first, [frames_by_idx[i] for i in order], order,
                         [round(100 * i / (T - 1)) for i in order], instruction, meta or {})


def build_messages(ev: EpisodeSample, ctx: list[EpisodeSample]) -> tuple[list[dict], list[Image.Image]]:
    content: list[dict] = []
    images: list[Image.Image] = []

    def text(t: str):
        content.append({"type": "text", "text": t + "\n"})

    def image(im: Image.Image):
        content.append({"type": "image"}); images.append(im)

    text(PROMPT.format(instruction=ev.instruction))
    text(PHRASES["initial_label"]); image(ev.first_frame); text(PHRASES["initial_completion"])
    i = 1
    for c in ctx:
        for im, p in zip(c.frames, c.completion):
            text(PHRASES["context_label"].format(i=i)); image(im); text(PHRASES["context_completion"].format(p=p)); i += 1
    for t in PHRASES["instruction"]:
        text(t.format(instruction=ev.instruction))
    first_eval = i
    for im in ev.frames:
        text(PHRASES["eval_label"].format(i=i)); image(im); i += 1
    return [{"role": "user", "content": content}], images, first_eval


PCT = re.compile(r"Frame\s*(\d+)\s*:[^\n%]*?\{?(-?\d+(?:\.\d+)?)\}?\s*%")


def parse(text: str, first_eval: int, n: int) -> list[float | None]:
    """Map the answer to eval slots. Prefer explicit 'Frame i' labels matching our numbering; otherwise take
    the first n in-range percentages in order of appearance (OpenGVL's regex-mapper rule). Models often
    renumber frames (e.g. continue counting after the context frames), so the fallback is the common path."""
    by_frame = {int(f): float(v) for f, v in PCT.findall(text)}
    out = [by_frame.get(first_eval + k) for k in range(n)]
    if sum(v is not None for v in out) == n:
        return out
    vals = [float(v) for v in re.findall(r"\{?(-?\d+(?:\.\d+)?)\}?\s*%", text) if 0 <= float(v) <= 100]
    vals = vals[:n]
    return vals + [None] * (n - len(vals))


def voc(pred_shuffled: list[float | None], order: list[int]) -> float:
    pairs = [(o, p) for o, p in zip(order, pred_shuffled) if p is not None]
    if len(pairs) < 3:
        return float("nan")
    o, p = zip(*sorted(pairs))
    if np.allclose(p, p[0]):
        return 0.0
    return float(spearmanr(p, o).statistic)


class MLXVLM:
    def __init__(self, model_id: str, max_tokens: int = 1000, adapter_path: str | None = None):
        from mlx_vlm import load
        self.model_id = model_id
        self.model, self.processor = load(model_id, adapter_path=adapter_path)
        self.max_tokens = max_tokens

    def __call__(self, messages: list[dict], images: list[Image.Image], temperature: float = 0.0) -> str:
        from mlx_vlm import generate
        tok = getattr(self.processor, "tokenizer", self.processor)
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) \
            if hasattr(self.processor, "apply_chat_template") else tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        out = generate(self.model, self.processor, prompt, image=images, max_tokens=self.max_tokens,
                       temperature=temperature, verbose=False)
        return out.text if hasattr(out, "text") else str(out)
