"""Gradio interface for the "Ghostink" detector.

Usage (from the repository root):
    python app/app.py

Visible texts live in ``texts.py`` and HTML components in ``components.py``. The thresholds and
the minimum number of words are read at startup from ``artifacts/v2/calibration.json``. The text
is processed in memory only: nothing is written to disk or logged, and there is no flagging.
"""

from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path

import components
import gradio as gr
import texts

from human_or_ai.normalize import normalize_text
from human_or_ai.predict import Detector
from human_or_ai.shortcuts import standardize

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR.parent / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
EXAMPLES_PATH = APP_DIR / "examples.json"
HOW_TAB_ID = "how"
RESULT_ELEM_ID = "gi-result"
# Runs in the browser after an analysis: on screens up to 768 px wide, where the result sits far below the
# Analyze button, scrolls to the result card (smoothly, or instantly if the user asked for reduced motion).
# Gradio's scroll_to_output has no effect in 6.31: the frontend never reads it.
SCROLL_TO_RESULT_JS = f"""
() => {{
    if (!window.matchMedia("(max-width: 768px)").matches) return;
    const card = document.getElementById("{RESULT_ELEM_ID}");
    if (card === null) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.scrollIntoView({{ behavior: reduce ? "auto" : "smooth", block: "start" }});
}}
"""

# Loaded once, at startup.
detector = Detector.load("artifacts/v2")
calibration = detector.calibration
MIN_WORDS = int(calibration["min_words"])
T_HUMAN, T_AI = float(calibration["t_human"]), float(calibration["t_ai"])
examples = json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))

SIGNAL_COLOR_MAP = {
    texts.SIGNAL_CATEGORY_AI: components.SIGNAL_COLORS["AI"],
    texts.SIGNAL_CATEGORY_HUMAN: components.SIGNAL_COLORS["Human"],
}

APP_CSS = (
    components.COMPONENTS_CSS
    + """
.gradio-container {max-width: 1100px !important; margin: auto;}
.gi-logo-dark {display: none;}
.dark .gi-logo-light {display: none;}
.dark .gi-logo-dark {display: inline-block;}
.gi-brand {display: flex; align-items: center; gap: 14px; color: var(--body-text-color);}
.gi-brand h1 {font-size: 1.7rem; font-weight: 700; margin: 0;}
.gi-brand p {margin: 2px 0 0;}
#gi-header {align-items: flex-start;}
#gi-header-links {flex-wrap: nowrap; justify-content: flex-end; align-items: center; gap: 8px;}
#gi-header-links > * {flex: 0 0 auto !important; width: auto !important; min-width: 0 !important;}
.gi-header-button {height: 34px; white-space: nowrap;}
.gi-examples {display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); grid-auto-rows: 1fr;
              gap: 8px;}
.gi-examples > * {width: 100% !important; min-width: 0 !important; height: 100%; margin: 0 !important;}
@media (max-width: 640px) {.gi-examples {grid-template-columns: minmax(0, 1fr);}}
.gi-signals .textfield {display: block !important; line-height: 2;}
.gi-signals .textfield, .gi-signals .textfield * {word-break: normal !important; overflow-wrap: break-word !important;}
.gi-signals .token.highlighted {color: #0F172A !important;}
.dark .gi-signals .token.highlighted {color: #F8FAFC !important;}
.gi-signals .token.highlighted .text {color: inherit !important;}
.gi-signals .token .label {color: #FFFFFF !important;}
.gi-panel {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 20px !important;
           margin: 8px 0; background: var(--block-background-fill);
           box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08), 0 1px 2px rgba(15, 23, 42, 0.04);}
.gi-card-title {font-size: 1.05rem; font-weight: 600; margin: 0 0 8px; color: var(--body-text-color);}
.gi-examples-title {font-weight: 600; margin: 12px 0 4px; color: var(--body-text-color);}
.gi-help {margin: 0 0 8px; color: var(--body-text-color);}
.gi-notice {display: flex; gap: 10px; align-items: flex-start; color: var(--body-text-color);}
.gi-warning {border-left: 4px solid #B45309; padding: 12px 16px; border-radius: 8px; margin-top: 16px;
             background: var(--block-background-fill);}
.dark .gi-warning {border-left-color: #FCD34D;}
.gi-privacy {margin-top: 10px; font-size: 0.92rem;}
.gi-paragraph {display: flex; gap: 12px; align-items: flex-start; margin: 12px 0; color: var(--body-text-color);}
.gi-paragraph p {margin: 0;}
.gi-primary img {filter: brightness(0) invert(1);}
.dark .gi-secondary img {filter: brightness(0) invert(1);}
"""
)


def icon_path(name: str) -> str:
    """Path of a Lucide SVG, for the ``icon`` parameter of ``gr.Button``."""
    return str(ICONS_DIR / f"{name}.svg")


def logo_html() -> str:
    images = []
    for theme in ("light", "dark"):
        data = base64.b64encode((ASSETS_DIR / f"logo-{theme}.svg").read_bytes()).decode("ascii")
        images.append(
            f"<img class='gi-logo-{theme}' src='data:image/svg+xml;base64,{data}' "
            f"alt='{html.escape(texts.LOGO_ALT, quote=True)}' width='56' height='56'>"
        )
    return (
        f"<div class='gi-brand'>{''.join(images)}"
        f"<div><h1>{html.escape(texts.APP_TITLE)}</h1><p>{html.escape(texts.TAGLINE)}</p></div></div>"
    )


def card_title(text: str) -> str:
    return f"<h2 class='gi-card-title'>{html.escape(text)}</h2>"


def notice_html(icon: str, text: str, extra_class: str) -> str:
    return (
        f"<div class='gi-notice {extra_class}'>{components.load_icon(icon, 20)}<span>{html.escape(text)}</span></div>"
    )


def paragraphs_html(paragraphs: list[tuple[str, str]]) -> str:
    return "".join(
        f"<div class='gi-paragraph'>{components.load_icon(icon, 22)}"
        f"<p>{html.escape(texts.fill(text, calibration))}</p></div>"
        for icon, text in paragraphs
    )


def count_words(text: str | None) -> int:
    """Same word count as ``Detector.predict`` (words of the normalized text)."""
    return len(normalize_text(text or "").split())


def analyze_button_update(n_words: int):
    return gr.update(value=texts.BUTTON_ANALYZE, interactive=n_words >= MIN_WORDS)


def on_text_change(text: str | None):
    n_words = count_words(text)
    return components.word_counter_html(n_words, MIN_WORDS), analyze_button_update(n_words)


def highlight(text: str, signals: list[tuple[str, float]]) -> list[tuple[str, str | None]]:
    """Each word of the normalized text, tagged with its signal when it is one of the strongest words."""
    scores = dict(signals)
    pieces = []
    for word in normalize_text(text).split():
        score = scores.get(standardize(word).strip())
        if score is None:
            pieces.append((word + " ", None))
        else:
            pieces.append((word + " ", texts.SIGNAL_CATEGORY_AI if score > 0 else texts.SIGNAL_CATEGORY_HUMAN))
    return pieces


def start_analysis():
    return gr.update(value=texts.BUTTON_ANALYZING, interactive=False)


def analyze(text: str | None):
    if not text or not text.strip():
        return components.empty_state_html(), None
    result = detector.predict([text])[0]
    card = components.result_card_html(result["verdict"], result["p_ai"], T_HUMAN, T_AI, min_words=MIN_WORDS)
    return card, highlight(text, result["signals"])


def finish_analysis(text: str | None):
    return analyze_button_update(count_words(text))


def clear():
    return (
        "",
        components.empty_state_html(),
        components.word_counter_html(0, MIN_WORDS),
        None,
        analyze_button_update(0),
    )


def load_example(index: int):
    text = examples[index]["text"]
    counter, button = on_text_change(text)
    return text, counter, button


def open_how_it_works():
    return gr.Tabs(selected=HOW_TAB_ID)


steps = [{**step, "text": texts.fill(step["text"], calibration)} for step in texts.STEPS]

with gr.Blocks(title=texts.APP_TITLE, analytics_enabled=False) as demo:
    with gr.Row(elem_id="gi-header"):
        with gr.Column(scale=4):
            gr.HTML(logo_html())
        with gr.Column(scale=1, min_width=260):
            with gr.Row(elem_id="gi-header-links"):
                how_button = gr.Button(
                    texts.HOW_IT_WORKS_LINK_LABEL,
                    icon=icon_path("book-open"),
                    variant="secondary",
                    size="sm",
                    scale=0,
                    elem_classes=["gi-secondary", "gi-header-button"],
                )
                gr.Button(
                    texts.GITHUB_LINK_TEXT,
                    icon=icon_path("github"),
                    link=texts.GITHUB_URL,
                    link_target="_blank",
                    variant="secondary",
                    size="sm",
                    scale=0,
                    elem_classes=["gi-secondary", "gi-header-button"],
                )

    with gr.Tabs(overflow_behavior="wrap") as tabs:
        with gr.Tab(texts.TAB_ANALYZE, id="analyze"):
            gr.HTML(components.steps_html(steps))
            with gr.Row(equal_height=False):
                with gr.Column(scale=3, min_width=320, elem_classes="gi-panel"):
                    gr.HTML(card_title(texts.CARD_YOUR_TEXT))
                    text_input = gr.Textbox(
                        lines=12,
                        placeholder=texts.PLACEHOLDER,
                        show_label=False,
                        label=texts.CARD_YOUR_TEXT,
                    )
                    word_counter = gr.HTML(components.word_counter_html(0, MIN_WORDS))
                    with gr.Row():
                        clear_button = gr.Button(
                            texts.BUTTON_CLEAR,
                            icon=icon_path("eraser"),
                            variant="secondary",
                            elem_classes="gi-secondary",
                        )
                        analyze_button = gr.Button(
                            texts.BUTTON_ANALYZE,
                            icon=icon_path("scan-text"),
                            variant="primary",
                            interactive=False,
                            elem_classes="gi-primary",
                        )
                    gr.HTML(f"<div class='gi-examples-title'>{html.escape(texts.EXAMPLES_TITLE)}</div>")
                    example_buttons = []
                    with gr.Row(elem_classes="gi-examples"):
                        for label in texts.EXAMPLE_LABELS:
                            example_buttons.append(
                                gr.Button(
                                    label,
                                    icon=icon_path("file-text"),
                                    variant="secondary",
                                    size="sm",
                                    elem_classes="gi-secondary",
                                )
                            )
                with gr.Column(scale=2, min_width=300, elem_classes="gi-panel"):
                    gr.HTML(card_title(texts.CARD_RESULT))
                    result_html = gr.HTML(components.empty_state_html(), elem_id=RESULT_ELEM_ID)
            with gr.Column(elem_classes="gi-panel"):
                gr.HTML(card_title(texts.CARD_WHY))
                gr.HTML(f"<p class='gi-help'>{html.escape(texts.SIGNALS_HELP)}</p>")
                gr.HTML(components.signal_legend_html())
                signals_output = gr.HighlightedText(
                    color_map=SIGNAL_COLOR_MAP,
                    show_legend=False,
                    show_label=False,
                    label=texts.CARD_WHY,
                    combine_adjacent=True,
                    elem_classes="gi-signals",
                )
        with gr.Tab(texts.TAB_HOW_IT_WORKS, id=HOW_TAB_ID):
            gr.HTML(paragraphs_html(texts.HOW_IT_WORKS_PARAGRAPHS))
        with gr.Tab(texts.TAB_LIMITS_PRIVACY, id="limits"):
            gr.HTML(paragraphs_html(texts.LIMITS_PRIVACY_PARAGRAPHS))
        with gr.Tab(texts.TAB_ABOUT, id="about"):
            gr.HTML(paragraphs_html(texts.ABOUT_PARAGRAPHS))

    gr.HTML(notice_html("triangle-alert", texts.WARNING, "gi-warning"))
    gr.HTML(notice_html("shield-check", texts.PRIVACY, "gi-privacy"))

    text_input.change(on_text_change, inputs=text_input, outputs=[word_counter, analyze_button], api_name="count")
    analyze_button.click(start_analysis, outputs=analyze_button, queue=False, api_name=False).then(
        analyze, inputs=text_input, outputs=[result_html, signals_output], api_name="analyze"
    ).then(finish_analysis, inputs=text_input, outputs=analyze_button, api_name=False).then(
        None, js=SCROLL_TO_RESULT_JS, queue=False, api_name=False
    )
    clear_button.click(
        clear, outputs=[text_input, result_html, word_counter, signals_output, analyze_button], api_name="clear"
    )
    for index, button in enumerate(example_buttons):
        button.click(
            lambda i=index: load_example(i),
            outputs=[text_input, word_counter, analyze_button],
            api_name=f"example_{index}",
        )
    how_button.click(open_how_it_works, outputs=tabs, api_name=False)


if __name__ == "__main__":
    demo.launch(
        inbrowser=os.environ.get("GHOSTINK_NO_BROWSER") != "1",
        theme=gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate",
            font=["Inter", "Segoe UI", "system-ui", "-apple-system", "Roboto", "Arial", "sans-serif"],
            font_mono=["ui-monospace", "Consolas", "monospace"],
        ),
        css=APP_CSS,
        favicon_path=str(ASSETS_DIR / "favicon.png"),
        footer_links=[],  # no Gradio footer (its links carry Gradio's own pictograms)
        run_history=False,  # runs are not kept in the browser either
    )
