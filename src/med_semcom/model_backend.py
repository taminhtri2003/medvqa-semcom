"""Frozen VLM backends. MedGemma 1.5 4B-it via the model-card Transformers API.

Two operations, both deterministic and cached by
    (model revision, prompt template, question, [answer], sha256(decoded pixels), inference config):
  * answer(): greedy generation (do_sample=False) of a short answer;
  * answer_nll(): teacher-forced, length-normalized NLL of a given reference answer string
    (only the answer tokens are scored; used for TRAIN-split teacher labels only).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .utils import ART, sha256_bytes, stable_hash

MODEL_ID = "google/medgemma-1.5-4b-it"
MODEL_REVISION = "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b"
RECEIVERS = {  # name -> (model id, pinned revision)
    "medgemma": (MODEL_ID, MODEL_REVISION)
}
PROMPT_TEMPLATE = "{question}\nAnswer with a single word or a short phrase only."
GEN_CONFIG = {"do_sample": False, "max_new_tokens": 16}


def image_key(img: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(img).tobytes() + str(img.shape).encode())


class PredictionCache:
    """SQLite key-value cache, safe for several worker processes (WAL + busy timeout)."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path or ART / "cache" / "vlm_cache.sqlite")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.con = sqlite3.connect(self.path, timeout=120, check_same_thread=False)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
        self.con.commit()
        self.hits = 0
        self.misses = 0

    def get(self, k: str) -> str | None:
        with self._lock:
            r = self.con.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        if r is None:
            self.misses += 1
            return None
        self.hits += 1
        return r[0]

    def put_many(self, items: list[tuple[str, str]]) -> None:
        with self._lock:
            for _ in range(20):
                try:
                    self.con.executemany("INSERT OR REPLACE INTO kv VALUES (?,?)", items)
                    self.con.commit()
                    return
                except sqlite3.OperationalError:
                    time.sleep(1)
            raise RuntimeError("cache write failed")


class VLMBackend(ABC):
    revision: str

    @abstractmethod
    def answer(self, images: list[np.ndarray | None], questions: list[str]) -> list[str]: ...

    @abstractmethod
    def answer_nll(self, images: list[np.ndarray], questions: list[str], answers: list[str]) -> list[float]: ...


class MedGemmaBackend(VLMBackend):
    def __init__(
        self,
        device: str = "cuda:0",
        batch_size: int = 16,
        cache: PredictionCache | None = None,
        dtype: str = "bfloat16",
        receiver: str = "medgemma",
    ):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        model_id, rev = RECEIVERS[receiver]
        self.revision = rev
        self.dtype_name = dtype
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(model_id, revision=rev)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=rev, dtype=getattr(torch, dtype), device_map={"": device}
        ).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.load_time_s = time.time() - t0
        self.cache = cache or PredictionCache()
        self.n_forward_images = 0
        self.gpu_time_s = 0.0
        self.cfg_tag = stable_hash({"rev": rev, "prompt": PROMPT_TEMPLATE, "gen": GEN_CONFIG, "dtype": dtype})

    # helpers
    def _messages(self, img: np.ndarray | None, question: str) -> list[dict]:
        from PIL import Image

        content = []
        if img is not None:
            content.append({"type": "image", "image": Image.fromarray(img, mode="L").convert("RGB")})
        content.append({"type": "text", "text": PROMPT_TEMPLATE.format(question=question)})
        return [{"role": "user", "content": content}]

    def _prefix_text(self, has_image: bool, question: str) -> str:
        msgs = self._messages(np.zeros((8, 8), np.uint8) if has_image else None, question)
        return self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

    def _pil(self, img: np.ndarray):
        from PIL import Image

        return Image.fromarray(img, mode="L").convert("RGB")

    # generation
    def answer(self, images: list[np.ndarray | None], questions: list[str]) -> list[str]:
        keys = [f"gen|{self.cfg_tag}|{q}|{image_key(im) if im is not None else 'TEXT_ONLY'}" for im, q in zip(images, questions)]
        out: list[str | None] = [self.cache.get(k) for k in keys]
        # deduplicate identical (image, question) jobs inside this call
        first: dict[str, int] = {}
        dup: dict[int, int] = {}
        for i, (k, o) in enumerate(zip(keys, out)):
            if o is None:
                if k in first:
                    dup[i] = first[k]
                else:
                    first[k] = i
        todo = sorted(first.values())
        # group by (has_image) so a batch is homogeneous
        for has_img in (True, False):
            idx = [i for i in todo if (images[i] is not None) == has_img]
            for s in range(0, len(idx), self.batch_size):
                chunk = idx[s : s + self.batch_size]
                res = self._generate([images[i] for i in chunk], [questions[i] for i in chunk])
                for i, r in zip(chunk, res):
                    out[i] = r
                self.cache.put_many([(keys[i], out[i]) for i in chunk])
        for i, j in dup.items():
            out[i] = out[j]
        return [str(o) for o in out]

    def _generate(self, images, questions) -> list[str]:
        torch = self.torch
        texts = [self._prefix_text(im is not None, q) for im, q in zip(images, questions)]
        kw = {}
        if images[0] is not None:
            kw["images"] = [[self._pil(im)] for im in images]
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, **kw).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, self.dtype_name))
        n = inputs["input_ids"].shape[1]
        t0 = time.time()
        with torch.inference_mode():
            gen = self.model.generate(**inputs, **GEN_CONFIG)
        torch.cuda.synchronize(self.device)
        self.gpu_time_s += time.time() - t0
        self.n_forward_images += len(images)
        return [self.processor.decode(g[n:], skip_special_tokens=True).strip() for g in gen]

    # teacher-forced scoring
    def answer_nll(self, images: list[np.ndarray], questions: list[str], answers: list[str]) -> list[float]:
        return [s[0] for s in self.answer_scores(images, questions, answers)]

    def answer_scores(self, images: list[np.ndarray], questions: list[str], answers: list[str]) -> list[tuple[float, float]]:
        """(length-normalized NLL of the reference answer, first-token decision margin) per image.

        margin = log p(first gold token) - max_{v != first gold token} log p(v) at the first answer position;
        margin > 0 means greedy decoding starts with the gold token. Both come from the same forward pass."""
        keys = [f"nllm|{self.cfg_tag}|{q}|{a}|{image_key(im)}" for im, q, a in zip(images, questions, answers)]
        out: list = [self.cache.get(k) for k in keys]
        todo = [i for i, o in enumerate(out) if o is None]
        # group identical (question, answer) pairs: identical token lengths -> no padding needed
        groups: dict[tuple[str, str], list[int]] = {}
        for i in todo:
            groups.setdefault((questions[i], answers[i]), []).append(i)
        for (q, a), idx in groups.items():
            for s in range(0, len(idx), self.batch_size):
                chunk = idx[s : s + self.batch_size]
                vals = self._score([images[i] for i in chunk], q, a)
                for i, (v, mg) in zip(chunk, vals):
                    out[i] = f"{float(v)!r},{float(mg)!r}"
                self.cache.put_many([(keys[i], out[i]) for i in chunk])
        return [tuple(float(x) for x in o.split(",")) for o in out]

    def _score(self, images: list[np.ndarray], question: str, answer: str) -> list[float]:
        torch = self.torch
        prefix = self._prefix_text(True, question)
        full = prefix + answer
        pil = [[self._pil(im)] for im in images]
        enc = self.processor(text=[full] * len(images), images=pil, return_tensors="pt", padding=False).to(self.device)
        enc["pixel_values"] = enc["pixel_values"].to(getattr(torch, self.dtype_name))
        n_prefix = self._prefix_len(prefix)
        ids = enc["input_ids"]
        n_ans = ids.shape[1] - n_prefix
        if n_ans <= 0:
            raise RuntimeError("answer produced no tokens")
        t0 = time.time()
        with torch.inference_mode():
            logits = self.model(**enc, logits_to_keep=n_ans + 1).logits  # (B, n_ans+1, V)
        torch.cuda.synchronize(self.device)
        self.gpu_time_s += time.time() - t0
        self.n_forward_images += len(images)
        lp = torch.log_softmax(logits[:, :-1].float(), -1)
        tgt = ids[:, n_prefix:]
        nll = -lp.gather(-1, tgt[..., None])[..., 0].mean(1)
        lp0 = lp[:, 0].clone()
        g0 = lp0.gather(-1, tgt[:, :1])[:, 0]
        lp0.scatter_(-1, tgt[:, :1], float("-inf"))
        margin = g0 - lp0.max(-1).values
        return list(zip(nll.cpu().tolist(), margin.cpu().tolist()))

    _prefix_cache: dict = {}

    def _prefix_len(self, prefix: str) -> int:
        if prefix not in self._prefix_cache:
            enc = self.processor(text=[prefix], images=[[self._pil(np.zeros((64, 64), np.uint8))]], return_tensors="pt")
            self._prefix_cache[prefix] = int(enc["input_ids"].shape[1])
        return self._prefix_cache[prefix]

    def check_tokenization_boundary(self, question: str, answer: str) -> bool:
        """Verify prefix tokens are an exact prefix of prefix+answer tokens (teacher-forcing validity)."""
        pre = self._prefix_text(True, question)
        im = [[self._pil(np.zeros((64, 64), np.uint8))]]
        a = self.processor(text=[pre], images=im, return_tensors="pt")["input_ids"][0].tolist()
        b = self.processor(text=[pre + answer], images=im, return_tensors="pt")["input_ids"][0].tolist()
        return b[: len(a)] == a and len(b) > len(a)

    def resources(self) -> dict:
        torch = self.torch
        return {
            "device": self.device,
            "dtype": self.dtype_name,
            "revision": self.revision,
            "load_time_s": self.load_time_s,
            "gpu_time_s": self.gpu_time_s,
            "n_forward_images": self.n_forward_images,
            "max_mem_gb": torch.cuda.max_memory_allocated(self.device) / 1e9,
            "cache_hits": self.cache.hits,
            "cache_misses": self.cache.misses,
        }
