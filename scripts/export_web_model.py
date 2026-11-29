"""Export the v2 model, the interface texts and the examples for the browser demo.

Usage (from the repository root):
    python scripts/export_web_model.py

The model is loaded with ``human_or_ai.predict.Detector.load("artifacts/v2")``, the same loading
path as ``predict.py``. Three files are written to ``web/data/``:

- ``model.json``: the vocabulary of the TextVectorization layer (``get_vocabulary()``, index 0 is
  the padding entry and index 1 the unknown word), ``sequence_length`` and ``embedding_dim`` read
  from the model, the weights, the decision thresholds and targets (``t_human``, ``t_ai``,
  ``min_words``, ``target_fpr``, ``target_fnr``) copied from ``calibration.json`` and the
  SHA-256 of ``model.keras`` and ``calibration.json``. Every weight array (``embedding`` with shape
  ``embedding_shape`` = [vocab_size, embedding_dim] stored row by row, ``dense_kernel`` with shape
  [embedding_dim], ``dense_bias`` with shape [1]) is encoded as float32 little-endian bytes in
  base64. The bias is stored the same way, not as a JSON number, so that the decoded value is
  bit-identical to the Keras weight.
- ``texts.json``: every public constant (name in capitals) of ``app/texts.py`` that JSON can
  represent, imported from the module (no text is typed again here). Tuples become lists and the
  calibration placeholders such as ``{min_words}`` are kept as they are. ``PRIVACY`` is replaced by
  the sentence of the web version (``WEB_PRIVACY``).
- ``examples.json``: a byte-for-byte copy of ``app/examples.json``.

The JSON output is deterministic (fixed key order, indent of 2, UTF-8 without escaping, final line
feed), so ``tests/test_web_export.py`` can check that the committed files are up to date.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = "artifacts/v2"
OUT_DIR = ROOT / "web" / "data"
FORMAT_VERSION = 1
WEB_PRIVACY = "Ghostink runs entirely in your browser. Your text never leaves your device."


def encode_float32(array: np.ndarray) -> str:
    """Base64 of the array as contiguous float32 little-endian bytes (row-major order)."""
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode("ascii")


def decode_float32(data: str, shape: list[int] | tuple[int, ...]) -> np.ndarray:
    """Inverse of :func:`encode_float32`: a float32 array of the given shape."""
    return np.frombuffer(base64.b64decode(data), dtype="<f4").astype(np.float32).reshape(shape)


def _dumps(obj) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_detector():
    """The v2 detector, loaded exactly as ``predict.py`` does."""
    from human_or_ai.predict import Detector

    return Detector.load(ARTIFACTS_DIR)


def keras_weights(detector) -> dict[str, np.ndarray]:
    """Embedding matrix, dense kernel (flattened) and dense bias of the loaded model."""
    core = detector.model.layers[1]
    embedding = core.layers[0].get_weights()[0]
    kernel, bias = core.layers[-1].get_weights()
    return {"embedding": embedding, "dense_kernel": kernel.reshape(-1), "dense_bias": bias.reshape(-1)}


def model_payload(detector) -> dict:
    vectorizer = detector.model.layers[0]
    embedding_layer = detector.model.layers[1].layers[0]
    vocabulary = [str(word) for word in vectorizer.get_vocabulary()]
    sequence_length = int(vectorizer.get_config()["output_sequence_length"])
    embedding_dim = int(embedding_layer.output_dim)
    weights = keras_weights(detector)

    if weights["embedding"].shape != (len(vocabulary), embedding_dim):
        raise ValueError(f"Unexpected embedding shape {weights['embedding'].shape}")
    if weights["dense_kernel"].shape != (embedding_dim,) or weights["dense_bias"].shape != (1,):
        raise ValueError("Unexpected dense layer shape")

    calibration = detector.calibration
    directory = ROOT / ARTIFACTS_DIR
    return {
        "format_version": FORMAT_VERSION,
        "model_version": calibration["model_version"],
        "sequence_length": sequence_length,
        "embedding_dim": embedding_dim,
        "embedding_shape": [len(vocabulary), embedding_dim],
        "thresholds": {
            "t_human": calibration["t_human"],
            "t_ai": calibration["t_ai"],
            "min_words": calibration["min_words"],
            "target_fpr": calibration["target_fpr"],
            "target_fnr": calibration["target_fnr"],
        },
        "sha256_source": {
            "model.keras": _sha256(directory / "model.keras"),
            "calibration.json": _sha256(directory / "calibration.json"),
        },
        "vocabulary": vocabulary,
        "embedding": encode_float32(weights["embedding"]),
        "dense_kernel": encode_float32(weights["dense_kernel"]),
        "dense_bias": encode_float32(weights["dense_bias"]),
    }


def texts_payload() -> dict:
    spec = importlib.util.spec_from_file_location("ghostink_app_texts", ROOT / "app" / "texts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = {}
    for name, value in vars(module).items():
        if not name.isupper() or name.startswith("_"):
            continue
        try:
            json.dumps(value)
        except TypeError:
            continue
        out[name] = WEB_PRIVACY if name == "PRIVACY" else value
    if "PRIVACY" not in out:
        raise ValueError("app/texts.py has no PRIVACY constant")
    return out


def build_export(detector=None) -> dict[str, bytes]:
    """Content of the three files of ``web/data/``, in memory, keyed by file name."""
    detector = detector if detector is not None else load_detector()
    return {
        "model.json": _dumps(model_payload(detector)),
        "texts.json": _dumps(texts_payload()),
        "examples.json": (ROOT / "app" / "examples.json").read_bytes(),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in build_export().items():
        path = OUT_DIR / name
        path.write_bytes(content)
        print(f"{path.relative_to(ROOT).as_posix()}: {len(content)} bytes")


if __name__ == "__main__":
    sys.exit(main())
