"""Receiver VLMs for the final study: prompt formats (open / multiple choice), a generic Transformers
backend (MedGemma 1.5 4B-it, Qwen3-VL-8B-Instruct), multiple-choice scoring.

Prompts
  open: "{question}\nAnswer with a single word or a short phrase only."
  mc:   "{question}\nOptions:\nA. ..\nB. ..\nAnswer with the option letter only."
Decoding: greedy, max 16 new tokens. Results are cached by (model, revision, prompt text, decoded pixels).
"""

from __future__ import annotations

import json
import re
import time

from .model_backend import PROMPT_TEMPLATE, PredictionCache, image_key
from .utils import stable_hash

MC_TEMPLATE = "{question}\nOptions:\n{options}\nAnswer with the option letter only."
GEN = {"do_sample": False, "max_new_tokens": 16}
MODELS = {
    "medgemma": ("google/medgemma-1.5-4b-it", "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"),
    "qwen3vl8b": ("Qwen/Qwen3-VL-8B-Instruct", None),
}


def format_prompt(question: str, kind: str, options: str | dict | None = None) -> str:
    if kind == "mc":
        opts = json.loads(options) if isinstance(options, str) else options
        return MC_TEMPLATE.format(question=question, options="\n".join(f"{k}. {v}" for k, v in opts.items()))
    return PROMPT_TEMPLATE.format(question=question)


def mc_letter(pred: str, options: str | dict) -> str | None:
    opts = json.loads(options) if isinstance(options, str) else options
    p = pred.strip()
    m = re.match(r"^\(?\s*(?:option\s+)?([A-D])\s*[\)\.:]?(\s|$)", p, flags=re.I)
    if m and m.group(1).upper() in opts:
        return m.group(1).upper()
    low = p.lower().strip(" .")
    hits = [k for k, v in opts.items() if v.lower().strip(" .") == low]
    if len(hits) == 1:
        return hits[0]
    hits = [k for k, v in opts.items() if v.lower().strip(" .") and v.lower().strip(" .") in low]
    return hits[0] if len(hits) == 1 else None


class HFVLM:
    def __init__(self, name: str, device: str = "cuda:0", batch_size: int = 16, cache: PredictionCache | None = None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.name = name
        model_id, rev = MODELS[name]
        self.device = device
        self.batch_size = batch_size
        t0 = time.time()
        kw = {"revision": rev} if rev else {}
        self.processor = AutoProcessor.from_pretrained(model_id, **kw)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map={"": device}, **kw
        ).eval()
        self.revision = rev or getattr(self.model.config, "_commit_hash", None) or "local"
        self.load_time_s = time.time() - t0
        self.cache = cache or PredictionCache()
        self.tag = stable_hash({"model": model_id, "rev": self.revision, "gen": GEN, "dtype": "bfloat16"})
        self.gpu_time_s = 0.0
        self.n_images = 0

    def _msgs(self, img, text):
        from PIL import Image

        c = [] if img is None else [{"type": "image", "image": Image.fromarray(img, mode="L").convert("RGB")}]
        return [{"role": "user", "content": c + [{"type": "text", "text": text}]}]

    def answer(self, images: list, prompts: list[str]) -> list[str]:
        keys = [f"gen3|{self.tag}|{p}|{image_key(im) if im is not None else 'TEXT_ONLY'}" for im, p in zip(images, prompts)]
        out = [self.cache.get(k) for k in keys]
        first, dup = {}, {}
        for i, (k, o) in enumerate(zip(keys, out)):
            if o is None:
                if k in first:
                    dup[i] = first[k]
                else:
                    first[k] = i
        todo = sorted(first.values())
        for has in (True, False):
            idx = [i for i in todo if (images[i] is not None) == has]
            for s in range(0, len(idx), self.batch_size):
                ch = idx[s : s + self.batch_size]
                res = self._generate([images[i] for i in ch], [prompts[i] for i in ch])
                for i, r in zip(ch, res):
                    out[i] = r
                self.cache.put_many([(keys[i], out[i]) for i in ch])
        for i, j in dup.items():
            out[i] = out[j]
        return [str(o) for o in out]

    def _generate(self, images, prompts):
        torch = self.torch
        from PIL import Image

        texts = [
            self.processor.apply_chat_template(self._msgs(im, p), add_generation_prompt=True, tokenize=False)
            for im, p in zip(images, prompts)
        ]
        kw = {}
        if images[0] is not None:
            kw["images"] = [[Image.fromarray(im, mode="L").convert("RGB")] for im in images]
        inp = self.processor(text=texts, return_tensors="pt", padding=True, **kw).to(self.device)
        if "pixel_values" in inp:
            inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        n = inp["input_ids"].shape[1]
        t0 = time.time()
        with torch.inference_mode():
            g = self.model.generate(**inp, **GEN)
        torch.cuda.synchronize(self.device)
        self.gpu_time_s += time.time() - t0
        self.n_images += len(images)
        return [self.processor.decode(x[n:], skip_special_tokens=True).strip() for x in g]

    def resources(self) -> dict:
        return {
            "model": self.name,
            "revision": self.revision,
            "load_time_s": self.load_time_s,
            "gpu_time_s": self.gpu_time_s,
            "n_images": self.n_images,
            "max_mem_gb": self.torch.cuda.max_memory_allocated(self.device) / 1e9,
            "cache_hits": self.cache.hits,
            "cache_misses": self.cache.misses,
        }
