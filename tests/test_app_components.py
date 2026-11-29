"""Tests of the HTML components of the interface (no network, no artifacts, no model)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import components  # noqa: E402
import texts  # noqa: E402

MIN_WORDS = 40  # test value, built here on purpose (not read from artifacts/)
T_HUMAN, T_AI = 0.3, 0.7


@pytest.mark.parametrize(
    ("n_words", "icon", "label"),
    [
        (0, "lucide-circle-alert", f"0 words · {MIN_WORDS} more needed"),
        (MIN_WORDS - 1, "lucide-circle-alert", f"{MIN_WORDS - 1} words · 1 more needed"),
        (MIN_WORDS, "lucide-circle-check", f"{MIN_WORDS} words · ready to analyze"),
    ],
)
def test_word_counter(n_words, icon, label):
    out = components.word_counter_html(n_words, MIN_WORDS)
    assert icon in out
    assert label in out
    color = "#047857" if n_words >= MIN_WORDS else "#64748B"
    assert color in out


@pytest.mark.parametrize("verdict", list(texts.VERDICTS))
def test_result_card_title_and_icon(verdict):
    info = texts.VERDICTS[verdict]
    out = components.result_card_html(verdict, 0.5, T_HUMAN, T_AI, min_words=MIN_WORDS)
    assert info["title"] in out
    assert f"lucide-{info['icon']}" in out
    assert components.VERDICT_COLORS[verdict][0] in out
    assert 'aria-hidden="true"' in out
    assert re.search(r'<img [^>]*alt="[^"]+"', out)
    assert "{min_words}" not in out


def test_not_enough_text_card_has_no_gauge():
    info = texts.VERDICTS["Not enough text"]
    out = components.result_card_html("Not enough text", 0.87, T_HUMAN, T_AI, min_words=MIN_WORDS)
    assert info["title"] in out
    assert f"lucide-{info['icon']}" in out
    assert "gi-card-explanation" in out and "gi-advice" in out
    assert "P(AI)" not in out
    assert "0.870" not in out and "Human up to" not in out
    decided = components.result_card_html("AI", 0.87, T_HUMAN, T_AI, min_words=MIN_WORDS)
    assert "P(AI) = 0.870" in decided


def test_gauge_shows_given_thresholds():
    out = components.gauge_html(0.87, T_HUMAN, T_AI)
    assert "P(AI) = 0.870" in out
    assert "Human up to 0.300" in out and "AI from 0.700" in out
    other = components.gauge_html(0.5, 0.25, 0.8)
    assert "Human up to 0.250" in other and "AI from 0.800" in other


def test_gauge_three_decimals_separate_value_from_thresholds():
    # 0.244 is above a 0.2396 threshold: with 2 decimals both would read "0.24".
    out = components.gauge_html(0.244, 0.2396, 0.8133)
    assert "P(AI) = 0.244" in out
    assert "Human up to 0.240" in out and "AI from 0.813" in out


@pytest.mark.parametrize(("p_ai", "shown", "left"), [(-0.4, "0.000", "0.00%"), (1.7, "1.000", "100.00%")])
def test_gauge_clamps_p_ai(p_ai, shown, left):
    out = components.gauge_html(p_ai, T_HUMAN, T_AI)
    assert f"P(AI) = {shown}" in out
    assert f"left:{left}" in out


def test_load_icon_strips_license_and_is_decorative():
    svg = components.load_icon("bot", size=32)
    assert svg.startswith("<svg")
    assert "@license" not in svg
    assert 'stroke="currentColor"' in svg
    assert 'width="32"' in svg and 'height="32"' in svg
    assert 'aria-hidden="true"' in svg


def test_load_icon_missing_raises_clear_error():
    with pytest.raises(FileNotFoundError, match="Icon 'does-not-exist' not found"):
        components.load_icon("does-not-exist")


def test_steps_empty_state_and_legend():
    steps = [
        {**step, "text": texts.fill(step["text"], {"min_words": MIN_WORDS, "target_fpr": 0, "target_fnr": 0})}
        for step in texts.STEPS
    ]
    out = components.steps_html(steps)
    assert out.count("class='gi-step'") == 3
    assert f"At least {MIN_WORDS} words" in out
    empty = components.empty_state_html()
    assert texts.EMPTY_STATE in empty and 'alt="' in empty
    legend = components.signal_legend_html()
    for icon in ("highlighter", "bot", "user-round"):
        assert f"lucide-{icon}" in legend


def test_legend_swatches_match_highlight_opacity():
    legend = components.signal_legend_html()
    for category in ("AI", "Human"):
        swatch = components.signal_swatch_color(category)
        assert swatch.startswith("rgba(") and swatch.endswith(f", {components.SIGNAL_ALPHA})")
        assert swatch in legend
    assert components.signal_swatch_color("AI") == "rgba(29, 78, 216, 0.5)"
