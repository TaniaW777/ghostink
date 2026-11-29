"""The browser export in web/data/ is up to date and identical to the v2 Keras model.

These tests load the real model from artifacts/v2/ (committed to the repository).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "web" / "data"


def _load_export_module():
    spec = importlib.util.spec_from_file_location("export_web_model", ROOT / "scripts" / "export_web_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


export = _load_export_module()


@pytest.fixture(scope="module")
def detector():
    return export.load_detector()


@pytest.fixture(scope="module")
def model_json():
    return json.loads((DATA_DIR / "model.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["model.json", "texts.json", "examples.json"])
def test_export_is_up_to_date(detector, name):
    expected = export.build_export(detector)[name]
    assert (DATA_DIR / name).read_bytes() == expected, f"web/data/{name} is stale: run scripts/export_web_model.py"


def test_decoded_weights_equal_keras_weights(detector, model_json):
    weights = export.keras_weights(detector)
    dim = model_json["embedding_dim"]
    shapes = {
        "embedding": model_json["embedding_shape"],
        "dense_kernel": [dim],
        "dense_bias": [1],
    }
    for key, shape in shapes.items():
        decoded = export.decode_float32(model_json[key], shape)
        assert decoded.dtype == np.float32
        assert weights[key].dtype == np.float32
        assert np.array_equal(decoded, weights[key]), key


def test_vocabulary_and_shapes_match_model(detector, model_json):
    vectorizer = detector.model.layers[0]
    assert model_json["vocabulary"] == [str(w) for w in vectorizer.get_vocabulary()]
    assert model_json["embedding_shape"] == [len(model_json["vocabulary"]), model_json["embedding_dim"]]
    assert model_json["sequence_length"] == vectorizer.get_config()["output_sequence_length"]


def test_thresholds_equal_calibration(model_json):
    calibration = json.loads((ROOT / "artifacts" / "v2" / "calibration.json").read_text(encoding="utf-8"))
    assert list(model_json["thresholds"]) == ["t_human", "t_ai", "min_words", "target_fpr", "target_fnr"]
    assert model_json["thresholds"] == {
        key: calibration[key] for key in ("t_human", "t_ai", "min_words", "target_fpr", "target_fnr")
    }
    assert model_json["model_version"] == calibration["model_version"]


def test_web_privacy_sentence():
    texts = json.loads((DATA_DIR / "texts.json").read_text(encoding="utf-8"))
    assert texts["PRIVACY"] == "Ghostink runs entirely in your browser. Your text never leaves your device."
