"""Sentence embeddings from a small local ONNX model.

No API key, no network, no download at runtime: the model and tokenizer live in
models/ and are loaded once per process.
"""
from __future__ import annotations

import os
import threading

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
DEFAULT_MODEL = os.path.join(MODEL_DIR, "minilm-int8.onnx")
DEFAULT_TOKENIZER = os.path.join(MODEL_DIR, "tokenizer.json")

_lock = threading.Lock()
_cache: dict = {}


def _session(model_path: str, max_len: int):
    key = (model_path, max_len)
    with _lock:
        if key not in _cache:
            tok = Tokenizer.from_file(DEFAULT_TOKENIZER)
            tok.enable_truncation(max_length=max_len)
            tok.enable_padding(length=None)
            sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
            _cache[key] = (tok, sess)
        return _cache[key]


class Embedder:
    """Encodes text to unit-length vectors."""

    def __init__(self, model_path: str = DEFAULT_MODEL, max_len: int = 192):
        self.tokenizer, self.session = _session(model_path, max_len)

    def encode(self, texts, batch_size: int = 16) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = [t if t.strip() else " " for t in texts]
        out = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            encs = self.tokenizer.encode_batch(chunk)
            ids = np.array([e.ids for e in encs], dtype="int64")
            mask = np.array([e.attention_mask for e in encs], dtype="int64")
            types = np.zeros_like(ids)
            hidden = self.session.run(
                None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
            )[0]
            maskf = mask[..., None].astype("float32")
            pooled = (hidden * maskf).sum(1) / np.maximum(maskf.sum(1), 1e-6)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            out.append(pooled / np.maximum(norms, 1e-6))
        return np.vstack(out)


def cosine_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return matrix @ query


def top_k(scores: np.ndarray, k: int) -> list:
    order = np.argsort(-scores)
    return [int(i) for i in order[:k]]
