"""Write web/tests/fixtures.json: Python reference values for the JavaScript parity test.

Usage (from the repository root):
    python scripts/make_parity_fixtures.py
    python scripts/make_parity_fixtures.py --full-test-out <path>

Every value is computed by the existing Python code, never by hand:

- ``p_ai``, ``verdict``, ``n_words`` and ``signals`` come from
  ``Detector.load("artifacts/v2").predict(texts)``;
- ``ids`` (the 250 token ids) come from the TextVectorization layer of the saved model,
  ``detector.model.layers[0]``, fed through the same path as ``diagnose.predict_texts``
  (``np.asarray([normalize_text(text)], dtype=str)``, then ``tf.data.Dataset.from_tensor_slices``),
  so a text is cut at its first U+0000 exactly as in ``Detector.predict``;
- ``normalized`` is ``normalize_text(text)`` (kept to help diagnose a mismatch).

There are exactly 308 cases:

- ``test_v2``: 200 texts of the v2 test set, 100 human and 100 AI, drawn with the seed of
  ``configs/v2.yaml``. The test set is rebuilt with ``human_or_ai.data.build_splits_v2``, the same
  call as ``load_splits`` for v2, without writing the cleaning report to ``reports/``;
- ``example``: the 4 examples of ``app/examples.json``;
- ``edge``: 104 hand-written texts that target the normalization and the tokenization. Special
  characters are written with ``chr()`` so this file holds no emoji and no invisible character.

A NaN probability (no token id other than 0) is written as ``null``. The output is deterministic:
fixed order, fixed key order, indent of 1, UTF-8 without escaping, final line feed.

``--full-test-out`` also writes ``text``, ``n_words``, ``p_ai`` and ``verdict`` for the whole v2 test
set to the given path, for a one-off check outside the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = "artifacts/v2"
CONFIG_PATH = "configs/v2.yaml"
OUT_PATH = ROOT / "web" / "tests" / "fixtures.json"
FORMAT_VERSION = 1
N_PER_CLASS = 100
N_EDGE = 104

# Special characters, written as code points.
BS = chr(0x5C)  # backslash
NUL = chr(0)
NBSP = chr(0xA0)
NNBSP = chr(0x202F)
FIGURE_SPACE = chr(0x2007)
EN_QUAD = chr(0x2000)
HAIR_SPACE = chr(0x200A)
OGHAM_SPACE = chr(0x1680)
IDEO_SPACE = chr(0x3000)
BOM = chr(0xFEFF)
ZWSP = chr(0x200B)
ZWNJ = chr(0x200C)
ZWJ = chr(0x200D)
WORD_JOINER = chr(0x2060)
LINE_SEP = chr(0x2028)
PARA_SEP = chr(0x2029)
NEL = chr(0x85)
SOFT_HYPHEN = chr(0xAD)
LDQ, RDQ, LSQ, RSQ = chr(0x201C), chr(0x201D), chr(0x2018), chr(0x2019)
ELLIPSIS = chr(0x2026)
EM_DASH, EN_DASH = chr(0x2014), chr(0x2013)
GRINNING = chr(0x1F600)
ROCKET = chr(0x1F680)
THUMBS_UP = chr(0x1F44D)
SKIN_TONE = chr(0x1F3FD)
MAN, WOMAN, GIRL = chr(0x1F468), chr(0x1F469), chr(0x1F467)
HEART, VS16 = chr(0x2764), chr(0xFE0F)
FLAG_FR = chr(0x1F1EB) + chr(0x1F1F7)
SPARKLES = chr(0x2728)
CAPITAL_I_DOT = chr(0x130)
SIGMA_WORD = chr(0x3A3) + chr(0x391) + chr(0x3A3)
CAPITAL_SHARP_S = chr(0x1E9E)
LIGATURE_FI, LIGATURE_FL = chr(0xFB01), chr(0xFB02)
COMBINING_ACUTE = chr(0x301)


def _cp(*code_points: int) -> str:
    return "".join(chr(c) for c in code_points)


FULLWIDTH_ABC123 = _cp(0xFF21, 0xFF22, 0xFF23, 0xFF11, 0xFF12, 0xFF13)
ARABIC_INDIC_DIGITS = _cp(0x661, 0x662, 0x663)
DEVANAGARI_DIGITS = _cp(0x967, 0x968, 0x969)
SUPERSCRIPT_TWO = chr(0xB2)
ONE_HALF = chr(0xBD)
CYRILLIC = _cp(0x41F, 0x440, 0x438, 0x432, 0x435, 0x442) + " " + _cp(0x43C, 0x438, 0x440)
CHINESE = _cp(0x4F60, 0x597D, 0x4E16, 0x754C)
ARABIC = _cp(0x645, 0x631, 0x62D, 0x628, 0x627)
HINDI = _cp(0x928, 0x92E, 0x938, 0x94D, 0x924, 0x947)

AI_PARA = (
    "In conclusion, it is important to note that renewable energy offers numerous benefits for both the "
    "environment and the economy. By reducing greenhouse gas emissions, fostering innovation, and creating "
    "sustainable jobs, it plays a crucial role in shaping a more resilient future. Furthermore, governments "
    "and businesses must collaborate to ensure that these technologies remain accessible and affordable for "
    "everyone, regardless of their background or location."
)
HUMAN_PARA = (
    "honestly i tried this last summer and it kinda worked , but my brother said it was a waste of money lol . "
    "we ended up driving back home after two days because the weather was awful and the kids got bored . "
    "would n't do it again tbh , but the food was great and cheap and the guy at the campsite was super nice ."
)
ACADEMIC_PARA = (
    "We propose a novel framework for semi-supervised graph classification that leverages contrastive "
    "learning across multiple views. Experiments on five benchmark datasets demonstrate that our approach "
    "consistently outperforms existing baselines, achieving an average improvement of 3.2% in accuracy. "
    "We further analyze the contribution of each component through extensive ablation studies and discuss "
    "the limitations of the method when labeled data is extremely scarce."
)
STORY_PARA = (
    "The old man walked down to the harbor every morning before sunrise. He would sit on the same bench, "
    "watch the fishing boats leave, and count them under his breath. Nobody knew why he did it. When the "
    "baker asked him once, he just laughed and said that somebody had to make sure they all came back."
)
FRENCH_PARA = (
    "Hier soir, nous sommes allés au cinéma avec mes cousins pour voir le dernier film dont tout le monde "
    "parle. Honnêtement, je m'attendais à mieux : l'histoire était lente, les dialogues un peu creux, mais "
    "la musique était magnifique et les acteurs ont fait de leur mieux. Après la séance, on a mangé une "
    "crêpe au café d'en face et on a discuté jusqu'à minuit."
)


def _first_words(n: int) -> str:
    """The first n words of AI_PARA repeated as needed (plain words, single spaces)."""
    words = AI_PARA.split()
    return " ".join(words[i % len(words)] for i in range(n))


def edge_cases() -> list[tuple[str, str]]:
    """(id, text) of the hand-written edge cases, in a fixed order."""
    cases = [
        # Tokenized contractions.
        ("contraction_do_nt", "I do n't know what you mean ."),
        ("contraction_ca_nt", "You ca n't be serious about that ."),
        ("contraction_wo_nt", "It wo n't work , they said ."),
        ("clitic_it_s", "it 's a nice day and it 's warm"),
        ("clitic_they_re", "they 're here and we 're ready"),
        ("clitic_mixed", "I 'm sure you 'll see what I 've done and he 'd agree"),
        ("contraction_uppercase", "IT 'S DONE AND I DO N'T CARE"),
        ("contraction_no_word_before", "n't alone and 's alone at the start"),
        ("contraction_joined", "don't can't it's they're I'm we'll"),
        ("contraction_curly", f"I do n{RSQ}t know and it {RSQ}s fine"),
        ("contraction_unicode_letter", "café n't and naïve 's"),
        ("clitic_no_boundary", "it 'sa test and it 'self and you 'reader"),
        # URLs and URL placeholders.
        ("url_http", "see http://example.com/page?x=1 for details"),
        ("url_https", "visit https://www.example.org/a/b now"),
        ("url_www", "go to www.example.net, then come back"),
        ("url_uppercase_scheme", "HTTP://EXAMPLE.COM and WWW.EXAMPLE.COM are not removed"),
        ("url_in_brackets", "(see https://example.com/x). Done"),
        ("url_placeholder", "click URL_0 and URL_12 then url12 and url_3 or Url_7"),
        ("url_placeholder_glued", "myURL_0 and URL_0x and url_ and URL_"),
        # Quotes.
        ("quotes_curly_double", f"{LDQ}Hello,{RDQ} she said, {LDQ}it works.{RDQ}"),
        ("quotes_curly_single", f"{LSQ}single{RSQ} and it{RSQ}s mine"),
        ("quotes_other", f"{chr(0x201E)}German{chr(0x201C)} {chr(0xAB)}French{chr(0xBB)} {chr(0x2039)}x{chr(0x203A)}"),
        # Literal backslash-n and line breaks.
        ("literal_backslash_n", f"first line{BS}nsecond line{BS}n{BS}nthird"),
        ("literal_backslash_n_word", f"the {BS}newline and {BS}nothing"),
        ("double_backslash_n", f"a{BS}{BS}nb and c{BS}d"),
        ("real_newlines", "line one\nline two\nline three"),
        ("blank_lines", "para one\n\n\n   \npara two\n\n"),
        ("crlf_and_cr", "one\r\ntwo\rthree"),
        ("indented_lines", "  indented\t\n\t tabbed line  \n"),
        ("vertical_tab_form_feed", f"a{chr(0x0B)}b{chr(0x0C)}c"),
        ("info_separators", f"a{chr(0x1C)}b{chr(0x1D)}c{chr(0x1E)}d{chr(0x1F)}e"),
        # Spacing around punctuation.
        ("space_before_punct", "Hello , world . Yes ; no : maybe ! Really ? 50 % done ) ] ."),
        ("space_after_open", "( hello ) [ world ] { braces }"),
        ("space_inside_quotes", 'He said " hello " .'),
        ("newline_before_punct", "end of line\n, next\n."),
        # Unicode spaces and invisible characters.
        ("nbsp", f"word{NBSP}word{NBSP}{NBSP}end"),
        ("narrow_and_figure_space", f"one{NNBSP}two{FIGURE_SPACE}three"),
        ("tabs", "a\tb\t\tc"),
        ("bom", f"{BOM}start and mid{BOM}dle{BOM}"),
        ("zero_width_space", f"zero{ZWSP}width space"),
        ("line_and_paragraph_separator", f"line{LINE_SEP}separator{PARA_SEP}para"),
        ("next_line_u0085", f"next{NEL}line"),
        ("ideographic_space", f"ideographic{IDEO_SPACE}space"),
        ("other_unicode_spaces", f"ogham{OGHAM_SPACE}en{EN_QUAD}quad{HAIR_SPACE}hair"),
        ("zwnj_zwj_word_joiner", f"zw{ZWNJ}nj zw{ZWJ}j word{WORD_JOINER}joiner"),
        ("soft_hyphen", f"hyphen{SOFT_HYPHEN}ation"),
        # Emojis as input data.
        ("emoji_simple", f"I love this {GRINNING} so much {ROCKET}"),
        ("emoji_glued", f"great{THUMBS_UP}job{SPARKLES}"),
        ("emoji_sequences", f"{MAN}{ZWJ}{WOMAN}{ZWJ}{GIRL} family {THUMBS_UP}{SKIN_TONE} ok"),
        ("emoji_vs16_flag", f"{HEART}{VS16} heart {FLAG_FR} flag"),
        ("emoji_only", f"{GRINNING}{ROCKET} {THUMBS_UP}"),
        # Letters.
        ("accented_letters", "café naïve résumé façade jalapeño über"),
        ("decomposed_accent", f"cafe{COMBINING_ACUTE} and re{COMBINING_ACUTE}sume{COMBINING_ACUTE}"),
        ("ligatures_fullwidth", f"{LIGATURE_FI}nance {LIGATURE_FL}ow {FULLWIDTH_ABC123}"),
        ("turkish_dotted_i", f"{CAPITAL_I_DOT}stanbul and {CAPITAL_I_DOT}"),
        ("greek_sigma", f"{SIGMA_WORD} and {SIGMA_WORD.lower()}"),
        ("german_sharp_s", f"STRASSE straße {CAPITAL_SHARP_S}"),
        ("uppercase_words", "THIS IS A VERY IMPORTANT MESSAGE FOR EVERYONE"),
        ("mixed_case_words", "iPhone McDonald's NASA eBay JavaScript"),
        ("out_of_vocabulary", "zxqv blorptastic flimflammery quixotically antidisestablishmentarianism"),
        ("non_latin_scripts", f"{CYRILLIC} {CHINESE} {ARABIC} {HINDI}"),
        ("ellipsis_and_dashes", f"wait{ELLIPSIS} well{EM_DASH}maybe 1990{EN_DASH}2000 well-known e-mail"),
        # Digits.
        ("digits_ascii", "In 2023 we sold 1,234 units for $5.99 each, 100% sure, 3.14"),
        (
            "digits_non_ascii",
            f"{ARABIC_INDIC_DIGITS} {DEVANAGARI_DIGITS} {_cp(0xFF11, 0xFF12)} x{SUPERSCRIPT_TWO} {ONE_HALF}",
        ),
        ("digits_glued", "abc123 123abc 1st 2nd 3rd"),
        # HTML and special tokens.
        ("html_tags", "<p>Hello <b>world</b></p><br/>end"),
        ("html_unbalanced", "a < b and c > d, <not closed"),
        ("html_entities", "&amp; &lt;tag&gt; &nbsp; done"),
        ("unk_literal", "[UNK] the [UNK] word and [unk] unk"),
        # Empty and near-empty texts.
        ("empty", ""),
        ("spaces_only", "     "),
        ("whitespace_mix_only", f" \t\n{NBSP}{IDEO_SPACE}{LINE_SEP}"),
        ("bom_only", BOM),
        ("punctuation_only", "!!! ??? ... ,,, ;;;"),
        ("ascii_punctuation_all", string.punctuation),
        ("three_words", "Hello there friend"),
        ("dashes_49", " ".join(["-"] * 49)),
        ("dashes_50", " ".join(["-"] * 50)),
        # Length limits.
        ("words_49", _first_words(49)),
        ("words_50", _first_words(50)),
        ("words_51", _first_words(51)),
        ("words_250", _first_words(250)),
        ("words_251", _first_words(251)),
        ("long_ai_over_250", " ".join([AI_PARA] * 5)),
        ("long_human_over_250", " ".join([HUMAN_PARA] * 5)),
        # Long texts with realistic styles (verdicts other than "Not enough text").
        ("long_ai_paragraph", AI_PARA),
        ("long_human_paragraph", HUMAN_PARA),
        ("long_academic_abstract", ACADEMIC_PARA),
        ("long_story", STORY_PARA + " " + STORY_PARA),
        ("long_french", FRENCH_PARA),
        ("long_uppercase", AI_PARA.upper()),
        ("long_tabs_newlines", "".join(w + ("\t" if i % 2 else "\n") for i, w in enumerate(AI_PARA.split()))),
        ("long_nbsp", AI_PARA.replace(" ", NBSP)),
        ("long_human_raw_style", HUMAN_PARA.replace(" . ", f" .{BS}n") + " URL_0 http://example.com"),
        ("french_short", "C'est l'été, où êtes-vous ? Ça va très bien, merci !"),
        (
            "mix_everything",
            f"{BOM}{LDQ}Honestly{RDQ}, I do n't think it 's fair {GRINNING} .{BS}n{BS}n"
            f"See https://example.com and URL_0 ( here ) {NBSP}{NBSP}\t<b>NOW</b> "
            f"{CAPITAL_I_DOT}stanbul {SIGMA_WORD} café{ZWSP}bar {ARABIC_INDIC_DIGITS} 2024 [UNK]\n\n"
            f"{LINE_SEP}{NEL}{IDEO_SPACE}" + HUMAN_PARA + " " + FRENCH_PARA + f" {ROCKET}",
        ),
        # U+0000: the model input stops at the first U+0000 (numpy and tf.data path of predict_texts),
        # while the word count and the signals use the whole normalized text.
        ("nul_start", f"{NUL}the cat sat on the mat"),
        ("nul_between_words", f"the cat sat {NUL} on the mat"),
        ("nul_inside_word", f"the cat sat{NUL}on the mat"),
        ("nul_end", f"the cat sat on the mat{NUL}"),
        ("nul_several_end", f"the cat sat on the mat{NUL}{NUL}{NUL}"),
        ("nul_only", NUL),
        ("nul_long_middle", " ".join(AI_PARA.split()[:30]) + f" {NUL} " + " ".join(AI_PARA.split()[30:])),
        ("nul_long_before_end", f"{HUMAN_PARA} {STORY_PARA}{NUL}end"),
    ]
    return cases


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite_or_none(value: float) -> float | None:
    return None if math.isnan(value) else value


def load_test_v2(config: dict):
    """The v2 test set, built as ``load_splits`` does for v2, without writing the cleaning report."""
    from datasets import load_dataset

    from human_or_ai.data import _prepare_abstracts, _prepare_recent, build_splits_v2

    data_cfg = config["data"]
    recent = load_dataset(data_cfg["recent_dataset"])
    abstracts = load_dataset(data_cfg["abstracts_dataset"])
    recent_parts = {split: _prepare_recent(recent, split) for split in ("train", "validation", "test")}
    splits, _report = build_splits_v2(
        recent_parts,
        _prepare_abstracts(abstracts["train"].to_pandas()),
        _prepare_abstracts(abstracts["test"].to_pandas()),
        data_cfg,
        config["seed"],
    )
    return splits.test


def _model_token_ids(vectorizer, normalized: str) -> list[int]:
    """Token ids of one normalized text, through the same input path as ``diagnose.predict_texts``.

    The text goes through ``np.asarray(..., dtype=str)`` and ``tf.data.Dataset.from_tensor_slices``,
    as in ``Detector.predict``: the model only sees the part before the first U+0000.
    """
    import numpy as np
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices(np.asarray([normalized], dtype=str)).batch(1)
    (batch,) = list(ds)
    return [int(i) for i in vectorizer(batch).numpy()[0]]


def build(full_test_out: Path | None = None) -> dict:
    from human_or_ai.normalize import normalize_text
    from human_or_ai.predict import Detector
    from human_or_ai.utils import load_config, resolve

    config = load_config(resolve(CONFIG_PATH))
    seed = config["seed"]
    test = load_test_v2(config)

    inputs: list[tuple[str, str, str]] = []  # (id, group, text)
    for label, name in ((0, "human"), (1, "ai")):
        sample = test[test["label"] == label].sample(n=N_PER_CLASS, random_state=seed).sort_index()
        inputs += [(f"test_v2_{name}_{index:05d}", "test_v2", str(text)) for index, text in sample["text"].items()]
    examples = json.loads((ROOT / "app" / "examples.json").read_text(encoding="utf-8"))
    inputs += [(f"example_{i}", "example", example["text"]) for i, example in enumerate(examples)]
    edges = edge_cases()
    if len(edges) != N_EDGE:
        raise ValueError(f"expected {N_EDGE} edge cases, got {len(edges)}")
    inputs += [(f"edge_{case_id}", "edge", text) for case_id, text in edges]
    ids = [case_id for case_id, _, _ in inputs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case id")

    detector = Detector.load(ARTIFACTS_DIR)
    vectorizer = detector.model.layers[0]
    predictions = detector.predict([text for _, _, text in inputs])

    cases = []
    for (case_id, group, text), pred in zip(inputs, predictions, strict=True):
        normalized = normalize_text(text)
        token_ids = _model_token_ids(vectorizer, normalized)
        cases.append(
            {
                "id": case_id,
                "group": group,
                "text": text,
                "normalized": normalized,
                "ids": token_ids,
                "n_words": int(pred["n_words"]),
                "p_ai": _finite_or_none(float(pred["p_ai"])),
                "verdict": pred["verdict"],
                "signals": [[word, float(score)] for word, score in pred["signals"]],
            }
        )

    directory = resolve(ARTIFACTS_DIR)
    source = {
        "model_sha256": _sha256(directory / "model.keras"),
        "calibration_sha256": _sha256(directory / "calibration.json"),
    }

    if full_test_out is not None:
        texts = [str(t) for t in test["text"]]
        full = [
            {
                "text": text,
                "n_words": int(pred["n_words"]),
                "p_ai": _finite_or_none(float(pred["p_ai"])),
                "verdict": pred["verdict"],
            }
            for text, pred in zip(texts, detector.predict(texts), strict=True)
        ]
        payload = {"format_version": FORMAT_VERSION, "source": source, "count": len(full), "cases": full}
        full_test_out.parent.mkdir(parents=True, exist_ok=True)
        full_test_out.write_bytes(_dumps(payload))
        print(f"Full v2 test set: {len(full)} texts written to {full_test_out}")

    return {"format_version": FORMAT_VERSION, "source": source, "seed": seed, "cases": cases}


def _dumps(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def summary(fixtures: dict) -> list[str]:
    cases = fixtures["cases"]
    lines = [f"Cases: {len(cases)}"]
    for group in ("test_v2", "example", "edge"):
        in_group = [c for c in cases if c["group"] == group]
        verdicts: dict[str, int] = {}
        for c in in_group:
            verdicts[c["verdict"]] = verdicts.get(c["verdict"], 0) + 1
        n_null = sum(c["p_ai"] is None for c in in_group)
        detail = ", ".join(f"{v}={n}" for v, n in sorted(verdicts.items()))
        lines.append(f"  {group}: {len(in_group)} cases ({detail}); p_ai null: {n_null}")
    return lines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write the Python reference values for the JavaScript parity test.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output file (default: web/tests/fixtures.json).")
    parser.add_argument("--full-test-out", type=Path, default=None, help="Also write the whole v2 test set here.")
    args = parser.parse_args(argv)
    fixtures = build(args.full_test_out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(_dumps(fixtures))
    print(f"Wrote {args.out}")
    for line in summary(fixtures):
        print(line)


if __name__ == "__main__":
    main()
