"""Visual components of the Ghostink interface.

Pure functions that return HTML strings. They read the Lucide icons and unDraw illustrations of
``assets/`` (never modified), and import neither Gradio nor the model. Colors that must stay
readable in dark mode are set as CSS variables and switched under Gradio's ``.dark`` class
(see ``COMPONENTS_CSS``); they are ``!important`` because Gradio 6.31 gives every element of a
``gr.HTML`` block the body text color (``.prose * {color: var(--body-text-color)}``).
"""

from __future__ import annotations

import base64
import html
import re
from functools import lru_cache
from pathlib import Path

import texts

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
ILLUSTRATIONS_DIR = ASSETS_DIR / "illustrations"

# Verdict colors: (light mode on white, dark mode on Gradio's slate background).
VERDICT_COLORS = {
    "AI": ("#1D4ED8", "#93C5FD"),
    "Human": ("#047857", "#6EE7B7"),
    "Uncertain": ("#B45309", "#FCD34D"),
    "Not enough text": ("#64748B", "#CBD5E1"),
}
COUNTER_COLORS = {"below": ("#64748B", "#94A3B8"), "ready": ("#047857", "#6EE7B7")}
# Highlight colors of the signal words (also used by the HighlightedText color map). Gradio paints a
# highlighted word with this color at SIGNAL_ALPHA opacity and its inline category label with the
# solid color; the text colors that keep both readable in each theme are set in app.py.
SIGNAL_COLORS = {"AI": "#1D4ED8", "Human": "#047857"}
SIGNAL_ALPHA = 0.5

_NAME = re.compile(r"^[a-z0-9-]+$")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

COMPONENTS_CSS = """
.gi-tone {color: var(--gi-c) !important;}
.gi-tone * {color: var(--gi-c) !important;}
.dark .gi-tone {color: var(--gi-c-dark) !important;}
.dark .gi-tone * {color: var(--gi-c-dark) !important;}
.gi-icon {display: inline-block; vertical-align: middle; flex-shrink: 0;}
.gi-steps {display: flex; gap: 16px; margin: 8px 0 16px;}
.gi-step {flex: 1; display: flex; gap: 12px; align-items: flex-start; padding: 14px;
          border: 1px solid var(--border-color-primary); border-radius: 12px;
          background: var(--block-background-fill);}
.gi-step-circle {display: inline-flex; align-items: center; justify-content: center; width: 40px; height: 40px;
                 border-radius: 50%; background: var(--background-fill-secondary); color: var(--body-text-color);}
.gi-step-title {font-weight: 600; color: var(--body-text-color);}
.gi-step-text {color: var(--body-text-color); font-size: 0.92rem; margin-top: 2px;}
@media (max-width: 640px) {.gi-steps {flex-direction: column;}}
.gi-counter {display: inline-flex; align-items: center; gap: 6px; font-size: 0.92rem; font-weight: 500;}
.gi-empty {text-align: center; padding: 24px 12px; color: var(--body-text-color);}
.gi-empty img, .gi-card img.gi-illustration {max-width: 180px; width: 60%; height: auto;}
.gi-empty-title {font-weight: 600; font-size: 1.1rem; margin-top: 12px;}
.gi-empty-sub {margin-top: 4px;}
.gi-card {color: var(--body-text-color);}
.gi-card-head {display: flex; align-items: center; gap: 8px; font-size: 1.35rem; font-weight: 700; margin: 12px 0 6px;}
.gi-card-explanation {margin-bottom: 14px;}
.gi-advice {margin-top: 14px; padding: 10px 12px; border-radius: 8px; font-size: 0.92rem;
            border: 1px solid var(--border-color-primary); background: var(--background-fill-secondary);}
.gi-gauge-value {font-weight: 600; margin-bottom: 6px;}
.gi-gauge-bar {position: relative; display: flex; height: 12px; border-radius: 6px; overflow: visible;}
.gi-zone {height: 100%;}
.gi-zone-human {background: #6EE7B7; border-radius: 6px 0 0 6px;}
.gi-zone-uncertain {background: #FCD34D;}
.gi-zone-ai {background: #93C5FD; border-radius: 0 6px 6px 0;}
.gi-marker {position: absolute; top: -5px; width: 4px; height: 22px; margin-left: -2px; border-radius: 2px;
            background: #0F172A; box-shadow: 0 0 0 2px #FFFFFF;}
.dark .gi-marker {background: #F8FAFC; box-shadow: 0 0 0 2px #0F172A;}
.gi-gauge-labels {display: flex; font-size: 0.85rem; margin-top: 8px; color: var(--body-text-color);}
.gi-gauge-labels span {text-align: center; overflow: hidden; white-space: nowrap;}
.gi-gauge-thresholds {font-size: 0.85rem; margin-top: 4px; color: var(--body-text-color);}
.gi-legend {display: flex; flex-wrap: wrap; gap: 16px; align-items: center; font-size: 0.92rem;
            color: var(--body-text-color);}
.gi-legend-item {display: inline-flex; align-items: center; gap: 6px;}
.gi-swatch {display: inline-block; width: 14px; height: 14px; border-radius: 3px;}
"""


def _tone(colors: tuple[str, str]) -> str:
    """Inline CSS variables read by the ``.gi-tone`` class (light, then dark)."""
    return f"--gi-c:{colors[0]};--gi-c-dark:{colors[1]}"


@lru_cache(maxsize=64)
def _icon_source(name: str) -> str:
    if not _NAME.match(name):
        raise ValueError(f"Invalid icon name {name!r}: use lowercase letters, digits and hyphens only.")
    path = ICONS_DIR / f"{name}.svg"
    if not path.is_file():
        available = ", ".join(sorted(p.stem for p in ICONS_DIR.glob("*.svg")))
        raise FileNotFoundError(f"Icon {name!r} not found: no file {path}. Available icons: {available}.")
    return _COMMENT.sub("", path.read_text(encoding="utf-8")).strip()


def load_icon(name: str, size: int = 20) -> str:
    """Inline Lucide SVG, without its license comment, in ``currentColor`` and decorative (aria-hidden)."""
    svg = _icon_source(name)
    svg = re.sub(r'\swidth="[^"]*"', f' width="{int(size)}"', svg, count=1)
    svg = re.sub(r'\sheight="[^"]*"', f' height="{int(size)}"', svg, count=1)
    return svg.replace("<svg", '<svg aria-hidden="true" focusable="false"', 1).replace(
        'class="lucide', 'class="gi-icon lucide', 1
    )


@lru_cache(maxsize=16)
def _illustration_b64(name: str) -> str:
    if not _NAME.match(name):
        raise ValueError(f"Invalid illustration name {name!r}.")
    path = ILLUSTRATIONS_DIR / f"{name}.svg"
    if not path.is_file():
        raise FileNotFoundError(f"Illustration {name!r} not found: no file {path}.")
    return base64.b64encode(path.read_bytes()).decode("ascii")


def load_illustration(name: str) -> str:
    """``<img>`` tag with the unDraw SVG as a base64 data URI and a descriptive ``alt``."""
    name = name.removesuffix(".svg")
    alt = html.escape(texts.ILLUSTRATION_ALTS[name], quote=True)
    return f'<img class="gi-illustration" src="data:image/svg+xml;base64,{_illustration_b64(name)}" alt="{alt}">'


def steps_html(steps: list[dict]) -> str:
    """Three cards in a row (icon in a circle, title, sentence); stacked below 640 px."""
    cards = "".join(
        "<div class='gi-step'>"
        f"<span class='gi-step-circle'>{load_icon(step['icon'], 20)}</span>"
        f"<div><div class='gi-step-title'>{html.escape(step['title'])}</div>"
        f"<div class='gi-step-text'>{html.escape(step['text'])}</div></div>"
        "</div>"
        for step in steps
    )
    return f"<div class='gi-steps'>{cards}</div>"


def word_counter_html(n_words: int, min_words: int) -> str:
    """Word counter: slate with circle-alert below the minimum, green with circle-check from it."""
    if n_words < min_words:
        icon, colors = "circle-alert", COUNTER_COLORS["below"]
        label = texts.COUNTER_MORE_NEEDED.format(n=n_words, more=min_words - n_words)
    else:
        icon, colors = "circle-check", COUNTER_COLORS["ready"]
        label = texts.COUNTER_READY.format(n=n_words)
    return (
        f"<div class='gi-counter gi-tone' style='{_tone(colors)}' aria-live='polite'>"
        f"{load_icon(icon, 16)}<span>{html.escape(label)}</span></div>"
    )


def empty_state_html() -> str:
    """Placeholder of the result column, before any analysis."""
    return (
        "<div class='gi-empty'>"
        f"{load_illustration('empty-state')}"
        f"<div class='gi-empty-title'>{html.escape(texts.EMPTY_STATE)}</div>"
        f"<div class='gi-empty-sub'>{html.escape(texts.EMPTY_STATE_SUBLINE)}</div>"
        "</div>"
    )


def _clamp(p_ai: float) -> float:
    return min(max(float(p_ai), 0.0), 1.0)


def gauge_html(p_ai: float, t_human: float, t_ai: float) -> str:
    """Bar from 0 to 100 % with Human / Uncertain / AI zones at the thresholds, a marker for p_ai,
    zone labels below the bar and the value written as text."""
    p = _clamp(p_ai)
    th, ta = _clamp(t_human), _clamp(t_ai)
    widths = {"human": th * 100, "uncertain": (ta - th) * 100, "ai": (1 - ta) * 100}
    zones = "".join(f"<div class='gi-zone gi-zone-{key}' style='width:{w:.2f}%'></div>" for key, w in widths.items())
    labels = "".join(
        f"<span style='width:{widths[key]:.2f}%'>{html.escape(texts.GAUGE_ZONES[zone])}</span>"
        for key, zone in (("human", "Human"), ("uncertain", "Uncertain"), ("ai", "AI"))
    )
    value = texts.GAUGE_VALUE.format(p_ai=f"{p:.3f}")
    thresholds = texts.GAUGE_THRESHOLDS.format(t_human=f"{th:.3f}", t_ai=f"{ta:.3f}")
    return (
        "<div class='gi-gauge'>"
        f"<div class='gi-gauge-value'>{html.escape(value)}</div>"
        f"<div class='gi-gauge-bar' role='meter' aria-label='{html.escape(texts.GAUGE_ARIA, quote=True)}' "
        f"aria-valuemin='0' aria-valuemax='1' aria-valuenow='{p:.3f}'>"
        f"{zones}<div class='gi-marker' style='left:{p * 100:.2f}%'></div></div>"
        f"<div class='gi-gauge-labels'>{labels}</div>"
        f"<div class='gi-gauge-thresholds'>{html.escape(thresholds)}</div>"
        "</div>"
    )


def result_card_html(verdict: str, p_ai: float, t_human: float, t_ai: float, min_words: int | None = None) -> str:
    """Result card: illustration, icon and title in the verdict color, explanation, gauge, advice.

    ``min_words`` (from calibration.json) fills the ``{min_words}`` placeholder of the texts.
    For "Not enough text" the gauge and P(AI) are left out: no probability is meaningful there.
    """
    info = texts.VERDICTS[verdict]

    def fill(template: str) -> str:
        return template if min_words is None else template.replace("{min_words}", str(int(min_words)))

    gauge = "" if verdict == "Not enough text" else gauge_html(p_ai, t_human, t_ai)
    return (
        "<div class='gi-card'>"
        f"{load_illustration(info['illustration'])}"
        f"<div class='gi-card-head gi-tone' style='{_tone(VERDICT_COLORS[verdict])}'>"
        f"{load_icon(info['icon'], 26)}<span>{html.escape(info['title'])}</span></div>"
        f"<div class='gi-card-explanation'>{html.escape(fill(info['explanation']))}</div>"
        f"{gauge}"
        f"<div class='gi-advice'>{html.escape(fill(info['advice']))}</div>"
        "</div>"
    )


def signal_swatch_color(category: str) -> str:
    """Color of a legend swatch: the highlight color at the opacity Gradio uses for the words."""
    value = SIGNAL_COLORS[category].lstrip("#")
    red, green, blue = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({red}, {green}, {blue}, {SIGNAL_ALPHA})"


def signal_legend_html() -> str:
    """Legend of the highlighted words, with the highlighter, bot and user-round icons."""
    ai, human = signal_swatch_color("AI"), signal_swatch_color("Human")
    return (
        "<div class='gi-legend'>"
        f"<span class='gi-legend-item'>{load_icon('highlighter', 18)}"
        f"<span>{html.escape(texts.SIGNAL_LEGEND_TITLE)}</span></span>"
        f"<span class='gi-legend-item'><span class='gi-swatch' style='background:{ai}'></span>"
        f"{load_icon('bot', 18)}<span>{html.escape(texts.SIGNAL_LEGEND_AI)}</span></span>"
        f"<span class='gi-legend-item'><span class='gi-swatch' style='background:{human}'></span>"
        f"{load_icon('user-round', 18)}<span>{html.escape(texts.SIGNAL_LEGEND_HUMAN)}</span></span>"
        "</div>"
    )
