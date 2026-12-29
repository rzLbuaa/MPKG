"""Deterministic source segmentation and course encoder operations."""

from __future__ import annotations

import ast
import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


def code_segments(text: str):
    """Emit one-based inclusive line bounds and code, including malformed code."""
    lines = text.splitlines(keepends=True)
    try:
        tree = ast.parse(text)
    except (ValueError, SyntaxError):
        functions = []
    else:
        functions = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
    boundaries = {0, len(lines)}
    for node in functions:
        boundaries.add(min(d.lineno for d in [node, *node.decorator_list]) - 1)
        boundaries.add(node.end_lineno)
    cuts = sorted(boundaries)
    for start, stop in itertools.pairwise(cuts):
        count = math.ceil((stop - start) / 80)
        width, extra = divmod(stop - start, count)
        for index in range(count):
            end = start + width + (index < extra)
            chunk = "".join(lines[start:end])
            if chunk.strip():
                yield start + 1, end, chunk
            start = end


def clip_intervals(duration: float):
    """Emit left-closed clip boundaries in seconds without an undersized tail."""
    if not (math.isfinite(duration) and duration > 0):
        raise ValueError("Media duration must be positive and finite")
    count = math.ceil(duration / 45)
    for index in range(count):
        yield duration * index / count, duration * (index + 1) / count


def vector(values, dim: int | None = None, *, allow_zero: bool = False) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 1 or not x.size or (dim is not None and x.size != dim):
        raise ValueError(f"Expected a vector of dimension {dim}, got shape {x.shape}")
    if not np.isfinite(x).all() or (not allow_zero and not x.any()):
        raise ValueError("Expected finite vector with nonzero norm")
    return x


def normalize(values, dim: int | None = None) -> np.ndarray:
    x = vector(values, dim)
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or not norm:
        raise ValueError("Invalid embedding norm")
    return x / norm


def project(values, modality: str, parameters: dict, dim: int) -> np.ndarray:
    """Project encoder features into the shared space (Eq. 12)."""
    x = vector(values)
    key = f"{modality}_W"
    if key in parameters:
        weight = parameters[key]
        if weight.shape != (dim, x.size):
            raise ValueError(f"{key} must have shape {(dim, x.size)}")
        x = weight @ x + vector(parameters[f"{modality}_b"], dim, allow_zero=True)
    return normalize(x, dim)


def affinity(left, right, a: set, b: set, rule: bool, mix: float, bonus: float) -> float:
    """Eq. 5. Both empty neighborhoods have zero overlap."""
    union = a | b
    jac = len(a & b) / len(union) if union else 0
    cosine = np.clip(normalize(left) @ normalize(right), -1, 1)
    return float(mix * cosine + (1 - mix) * jac + bonus * rule)


def alignment(
    features: dict[str, np.ndarray],
    concept,
    weights: dict[str, float],
    *,
    time: float | None = None,
    anchor: float | None = None,
    zeta: float = 0.0,
    delta: float = 30.0,
) -> float:
    """Compute S(k,t) using Eq. 13. Times and decay scale are in seconds."""
    if not features or delta <= 0:
        raise ValueError("Alignment requires features and a positive decay scale")
    g = normalize(concept)
    score = sum(
        weights[name] * float(np.clip(normalize(v) @ g, -1, 1)) for name, v in features.items()
    )
    if time is not None and anchor is not None:
        score += zeta * math.exp(-abs(time - anchor) / delta)
    if not math.isfinite(score):
        raise ValueError("Alignment score is not finite")
    return score


@dataclass(frozen=True)
class Head:
    labels: tuple[str, ...]
    weight: np.ndarray
    bias: np.ndarray

    @classmethod
    def load(cls, parameters: dict, name: str):
        labels = tuple(str(x) for x in parameters[f"{name}_labels"])
        if len(set(labels)) != len(labels) or len(labels) < 2:
            raise ValueError(f"Invalid label vocabulary for {name}")
        weight = parameters[f"{name}_W"]
        if weight.ndim != 2 or weight.shape[0] != len(labels) or not np.isfinite(weight).all():
            raise ValueError(f"Invalid {name} classifier weights")
        bias = vector(parameters[f"{name}_b"], len(labels), allow_zero=True)
        return cls(labels, weight, bias)

    def predict(self, rows: Iterable) -> list[tuple[str, float]]:
        """Return argmax labels and their posterior probabilities (Eqs. 3–4)."""
        x = np.asarray(list(rows), dtype=np.float32)
        if not len(x):
            return []
        if x.ndim != 2 or x.shape[1] != self.weight.shape[1] or not np.isfinite(x).all():
            raise ValueError("Classifier inputs must match the head and be finite")
        p = softmax(x @ self.weight.T + self.bias, axis=1)
        return [(self.labels[j], float(prob[j])) for j, prob in zip(p.argmax(1), p, strict=True)]


def segment_source(source: dict, embed):
    """Slice a de-identified source while retaining provenance and access policy."""
    row = source.copy()
    source_id = row.pop("id")
    modality = row.setdefault("modality", "text")
    text = row.pop("text", "")
    pages = row.pop("pages", [])
    duration = row.pop("duration", None)
    frames = row.pop("frames", [])
    cues = row.pop("cues", [])

    def unit(loc, body, **extra):
        return {
            **row,
            **extra,
            "source": source_id,
            "location": loc,
            "id": f"{source_id}#{loc}",
            "text": body,
        }

    if not isinstance(source_id, str) or not source_id:
        raise ValueError("Source ID must be a nonempty string")
    if modality == "code":
        for start, end, body in code_segments(text):
            yield unit(f"lines-{start}-{end}", body)
    elif modality == "slide":
        if not pages:
            raise ValueError("Slide decks require a nonempty pages array")
        for index, page in enumerate(pages, 1):
            extra = {"text": page} if isinstance(page, str) else page.copy()
            if set(extra) - {
                "text",
                "features",
                "align_to",
                "vector",
                "concepts",
                "difficulty",
            }:
                raise ValueError("Unsupported slide-page metadata")
            yield unit(f"page-{index}", extra.pop("text"), **extra)
    elif modality == "video":
        for index, (start, stop) in enumerate(clip_intervals(float(duration)), 1):
            body = " ".join(
                cue["text"] for cue in cues if cue["start"] < stop and cue["end"] > start
            )
            images = [f["vector"] for f in frames if start <= f["time"] < stop]
            if not body or not images:
                raise ValueError(f"{source_id} clip {index} lacks transcript or frame vectors")
            yield unit(
                f"clip-{index}",
                body,
                start=start,
                end=stop,
                midpoint=(start + stop) / 2,
                features={"image": np.mean(images, axis=0).tolist()},
            )
    elif modality in {"text", "transcript", "audio"}:
        tokens = embed.tokens(text)
        for start, stop in token_windows(len(tokens)):
            yield unit(f"tokens-{start}-{stop}", embed.decode(tokens[start:stop]))
    else:
        yield unit("whole", text)


def token_windows(size: int):
    """Return balanced half-open token intervals with a 40-token overlap."""
    if not size:
        return
    count = max(1, math.ceil((size - 40) / 220))
    width, extra = divmod(size + 40 * (count - 1), count)
    start = 0
    for index in range(count):
        stop = start + width + (index < extra)
        yield start, stop
        start = stop - 40


class QueryEncoder:
    """Map query and subquery features through the same text projection as evidence."""

    def __init__(self, encoder, data, dimension):
        self.encoder = encoder
        self.params = {}
        self.dimension = dimension
        model = data / "model.npz"
        if model.is_file():
            with np.load(model, allow_pickle=False) as archive:
                if "text_W" in archive:
                    self.params = {key: archive[key] for key in ("text_W", "text_b")}

    def encode(self, texts):
        raw = self.encoder.encode(texts)
        return np.asarray([project(row, "text", self.params, self.dimension) for row in raw])

    def __call__(self, text):
        return project(self.encoder(text), "text", self.params, self.dimension)
