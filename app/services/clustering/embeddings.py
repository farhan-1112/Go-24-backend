"""Image & text embedding extractors for Go-24 Duplicate Complaint Detection.

- Image embeddings: Pretrained MobileNetV2-12 ONNX penultimate layer (`472`, 1280-dim L2-normalized).
  Uses the general visual backbone, NOT the civic classification head!
- Text embeddings/similarity: Uses `sentence-transformers/all-MiniLM-L6-v2` if installed locally;
  otherwise runs a deterministic, zero-network local civic semantic similarity engine combining
  civic synonym canonicalization + generic stopword suppression + token/character n-gram cosine similarity.
"""

from __future__ import annotations

import importlib.util
import io
import logging
import math
import re
import sysconfig
import threading
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

logger = logging.getLogger("go24.clustering.embeddings")

BACKEND_ROOT = Path(__file__).resolve().parents[3]
BACKBONE_PATH = BACKEND_ROOT / "ai" / "ml" / "pretrained" / "mobilenetv2-12.onnx"
PENULTIMATE_TENSOR = "472"
PREPROCESS_VERSION = "mbv2_224_imagenet_v1"

GENERIC_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "at", "for", "with", "and", "or", "by", "this", "that", "it", "very",
    "please", "fix", "help", "urgent", "problem", "issue", "complaint", "bad",
    "area", "place", "here", "there", "near", "road", "street", "mysuru", "mysore",
    "city", "facing", "causing", "people", "days", "since", "not", "no", "from",
    # Common Kannada stopwords
    "ಮತ್ತು", "ಇದೆ", "ಇವೆ", "ಆಗಿದೆ", "ದಯವಿಟ್ಟು", "ಹತ್ತಿರ", "ರಸ್ತೆ", "ರಸ್ತೆಯಲ್ಲಿ",
    "ಮೈಸೂರು", "ಮೈಸೂರಿನ", "ಸಮಸ್ಯೆ", "ದೂರು", "ತುಂಬಾ", "ಇಲ್ಲಿ", "ಅಲ್ಲಿ", "ಇದು", "ಅದು",
    "ನಮ್ಮ", "ಈ", "ಆ", "ಸಹಾಯ", "ಮಾಡಿ", "ದಿನ", "ದಿನಗಳಿಂದ",
}

# Civic domain synonym canonicalization (handles varied phrasing & spelling variants)
CIVIC_SYNONYMS: Dict[str, str] = {
    "pothole": "pothole", "potholes": "pothole", "pot": "pothole", "hole": "pothole",
    "holes": "pothole", "crater": "pothole", "craters": "pothole", "pit": "pothole",
    "pits": "pothole", "trench": "pothole", "depression": "pothole", "ditch": "pothole",
    "broken": "damaged", "damage": "damaged", "damaged": "damaged", "damagedroad": "damaged",
    "crack": "crack", "cracks": "crack", "cracked": "crack",
    "garbage": "garbage", "trash": "garbage", "waste": "garbage", "rubbish": "garbage",
    "litter": "garbage", "dump": "dump", "dumped": "dump", "dumping": "dump",
    "pile": "heap", "piles": "heap", "heap": "heap", "heaps": "heap", "accumulation": "heap",
    "overflow": "overflow", "overflowing": "overflow", "bin": "dustbin", "bins": "dustbin",
    "dustbin": "dustbin", "dumpster": "dustbin",
    "stand": "busstop", "stop": "busstop", "bus": "busstop", "busstop": "busstop",
    "junction": "junction", "circle": "junction", "cross": "junction", "signal": "signal",
    "school": "school", "hospital": "hospital", "market": "market", "temple": "temple",
    "park": "park", "drain": "drain", "manhole": "manhole", "waterlogging": "waterlogging",
    "flooded": "waterlogging", "stagnant": "waterlogging", "water": "water", "leak": "leak",
    "leakage": "leak", "pipe": "pipe", "pipeline": "pipe",
    "large": "big", "big": "big", "huge": "big", "deep": "big", "severe": "big",
    "small": "small", "tiny": "small", "minor": "small",
    # Kannada civic synonyms (enables Kannada <-> Kannada and Kannada <-> English matching)
    "ಗುಂಡಿ": "pothole", "ಗುಂಡಿಗಳು": "pothole", "ರಸ್ತೆಗುಂಡಿ": "pothole", "ಹಳ್ಳ": "pothole",
    "ಹಾನಿ": "damaged", "ಹಾಳಾದ": "damaged", "ಒಡೆದ": "damaged", "ಕಿತ್ತು": "damaged",
    "ಬಿರುಕು": "crack", "ಬಿರುಕುಗಳು": "crack",
    "ಕಸ": "garbage", "ಕಸದ": "garbage", "ತ್ಯಾಜ್ಯ": "garbage", "ಕಸದರಾಶಿ": "garbage",
    "ರಾಶಿ": "heap", "ಗುಡ್ಡೆ": "heap", "ಹೊರಬಿದ್ದ": "overflow", "ತುಂಬಿ": "overflow",
    "ತೊಟ್ಟಿ": "dustbin", "ಕಸತೊಟ್ಟಿ": "dustbin",
    "ಬಸ್": "busstop", "ಬಸ್ಸು": "busstop", "ನಿಲ್ದಾಣ": "busstop",
    "ಶಾಲೆ": "school", "ಆಸ್ಪತ್ರೆ": "hospital", "ಮಾರುಕಟ್ಟೆ": "market",
    "ದೇವಸ್ಥಾನ": "temple", "ಉದ್ಯಾನವನ": "park",
    "ಚರಂಡಿ": "drain", "ಒಳಚರಂಡಿ": "drain", "ಮ್ಯಾನ್‌ಹೋಲ್": "manhole",
    "ನೀರು": "water", "ನೀರಿನ": "water", "ಸೋರಿಕೆ": "leak", "ಸೋರುತ್ತಿದೆ": "leak",
    "ಪೈಪ್": "pipe", "ದೊಡ್ಡ": "big", "ಭಾರಿ": "big", "ಸಣ್ಣ": "small",
}


def _load_onnx_pb2():
    pb_path = Path(sysconfig.get_paths()["purelib"]) / "onnx" / "onnx_ml_pb2.py"
    spec = importlib.util.spec_from_file_location("onnx_ml_pb2", pb_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _build_backbone_extractor_bytes(backbone_path: Path) -> bytes:
    pb = _load_onnx_pb2()
    model = pb.ModelProto()
    model.ParseFromString(backbone_path.read_bytes())
    vi = pb.ValueInfoProto()
    vi.name = PENULTIMATE_TENSOR
    vi.type.tensor_type.elem_type = pb.TensorProto.FLOAT
    d0 = vi.type.tensor_type.shape.dim.add()
    d0.dim_param = "batch_size"
    d1 = vi.type.tensor_type.shape.dim.add()
    d1.dim_value = 1280
    del model.graph.output[:]
    model.graph.output.append(vi)
    return model.SerializeToString()


def _preprocess_for_mobilenetv2(image_bytes: bytes) -> np.ndarray:
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    with Image.open(io.BytesIO(image_bytes)) as im:
        im.load()
        img = ImageOps.exif_transpose(im).convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image dimensions")
    resize_short, crop = 256, 224
    if w < h:
        nw, nh = resize_short, max(crop, int(round(h * (resize_short / w))))
    else:
        nh, nw = resize_short, max(crop, int(round(w * (resize_short / h))))
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.Resampling.BILINEAR)
    left = max(0, (img.width - crop) // 2)
    top = max(0, (img.height - crop) // 2)
    arr = np.asarray(img.crop((left, top, left + crop, top + crop)), dtype=np.float32) / 255.0
    normed = (arr - mean) / std
    return np.ascontiguousarray(np.transpose(normed, (2, 0, 1))[None, ...], dtype=np.float32)


class MobileNetV2ImageEmbedder:
    """Lazy-loaded CPU ONNX Runtime MobileNetV2-12 visual similarity embedding extractor."""

    model_version = "mobilenetv2-12-penultimate-v1"
    dim = 1280

    def __init__(self, backbone_path: Path = BACKBONE_PATH) -> None:
        self.backbone_path = backbone_path
        self._lock = threading.Lock()
        self._session: Optional[ort.InferenceSession] = None
        self._input_name: str = "input"
        self._load_error: Optional[str] = None

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        with self._lock:
            if self._session is not None:
                return True
            if not self.backbone_path.exists():
                self._load_error = f"backbone_missing:{self.backbone_path}"
                return False
            try:
                raw_bytes = _build_backbone_extractor_bytes(self.backbone_path)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                self._session = ort.InferenceSession(raw_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
                self._input_name = self._session.get_inputs()[0].name
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = f"load_failed:{type(exc).__name__}"
                logger.warning("MobileNetV2 embedder unavailable (%s)", self._load_error)
                return False

    def embed_bytes(self, image_bytes: bytes) -> Optional[List[float]]:
        if not self._ensure_loaded() or self._session is None:
            return None
        arr = _preprocess_for_mobilenetv2(image_bytes)
        vec = np.asarray(self._session.run(None, {self._input_name: arr})[0], dtype=np.float32)[0]
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12 or not np.all(np.isfinite(vec)):
            return None
        return [round(float(x), 6) for x in (vec / norm)]


def cosine_similarity(vec_a: Optional[List[float]], vec_b: Optional[List[float]]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(a, b) / (na * nb)))))


# --------------------------------------------------------------------------- #
# Text Semantic Similarity (MiniLM if installed, else local civic synonym engine)
# --------------------------------------------------------------------------- #
def _normalize_tokens(text: str) -> List[str]:
    clean = re.sub(r"[^a-zA-Z0-9\u0C80-\u0CFF\s]", " ", (text or "").lower())
    # Merge common multi-word landmarks
    clean = clean.replace("bus stop", "busstop").replace("bus stand", "busstop")
    clean = clean.replace("road hole", "pothole").replace("water log", "waterlogging")
    raw_tokens = [t for t in clean.split() if len(t) >= 2]
    out: List[str] = []
    for tok in raw_tokens:
        if tok in GENERIC_STOPWORDS:
            continue
        out.append(CIVIC_SYNONYMS.get(tok, tok))
    return out


def _char_ngrams(tokens: List[str], n: int = 3) -> Counter:
    joined = " ".join(tokens)
    if len(joined) < n:
        return Counter({joined: 1}) if joined else Counter()
    return Counter(joined[i : i + n] for i in range(len(joined) - n + 1))


def _counter_cosine(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    if not common:
        return 0.0
    dot = sum(c1[k] * c2[k] for k in common)
    n1 = math.sqrt(sum(v * v for v in c1.values()))
    n2 = math.sqrt(sum(v * v for v in c2.values()))
    if n1 <= 1e-12 or n2 <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, dot / (n1 * n2))))


class CivicTextSimilarityEngine:
    """Computes semantic similarity between civic complaint descriptions (local-first)."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self._st_model = None
        self.model_version = "local-civic-synonym-tfidf-v1"
        target_model = model_name
        if not target_model:
            try:
                from app.core.config import settings

                target_model = settings.DUPLICATE_TEXT_MODEL
            except Exception:
                target_model = "sentence-transformers/all-MiniLM-L6-v2"
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(target_model)
            self.model_version = target_model
        except Exception:
            self._st_model = None

    def embed_text(self, text: str) -> Optional[List[float]]:
        if self._st_model is None or not (text or "").strip():
            return None
        vec = self._st_model.encode(text.strip(), normalize_embeddings=True)
        return [round(float(x), 6) for x in vec]

    def similarity(
        self,
        text_a: str,
        text_b: str,
        emb_a: Optional[List[float]] = None,
        emb_b: Optional[List[float]] = None,
    ) -> float:
        if emb_a and emb_b and len(emb_a) == len(emb_b):
            return cosine_similarity(emb_a, emb_b)
        ta = _normalize_tokens(text_a)
        tb = _normalize_tokens(text_b)
        # Suppress overly generic/empty descriptions (e.g. "road problem")
        if not ta or not tb:
            return 0.0
        tok_sim = _counter_cosine(Counter(ta), Counter(tb))
        char_sim = _counter_cosine(_char_ngrams(ta, 3), _char_ngrams(tb, 3))
        combined = 0.65 * tok_sim + 0.35 * char_sim
        # Dampen ultra-short single-generic-token descriptions
        if min(len(ta), len(tb)) == 1 and max(len(ta), len(tb)) >= 3:
            combined *= 0.75
        return round(float(max(0.0, min(1.0, combined))), 4)


_image_embedder_singleton: Optional[MobileNetV2ImageEmbedder] = None
_text_engine_singleton: Optional[CivicTextSimilarityEngine] = None


def get_image_embedder() -> MobileNetV2ImageEmbedder:
    global _image_embedder_singleton
    if _image_embedder_singleton is None:
        _image_embedder_singleton = MobileNetV2ImageEmbedder()
    return _image_embedder_singleton


def get_text_engine() -> CivicTextSimilarityEngine:
    global _text_engine_singleton
    if _text_engine_singleton is None:
        _text_engine_singleton = CivicTextSimilarityEngine()
    return _text_engine_singleton
