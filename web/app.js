/**
 * Ghostink browser demo: the page of the Gradio app (app/app.py, app/components.py), rebuilt in
 * plain JavaScript around the inference of ghostink.js.
 *
 * - Every visible text comes from ./data/texts.json (exported from app/texts.py), filled with the
 *   thresholds of ./data/model.json, as texts.fill and components.py do. The only texts written
 *   here are the loading indicator (in index.html), the loading error and the README link label.
 * - The user's text is only ever inserted with textContent or text nodes, never as HTML.
 * - No inline style and no inline script: the page runs under a strict Content-Security-Policy.
 *   Sizes computed at run time (gauge zones, marker) are set through the CSSOM (element.style).
 * - Nothing is stored in the browser (no web storage, no client database, no cookie) and nothing is sent:
 *   the only requests are same-origin reads of ./data/ and ./assets/.
 */

import { analyze, countWords, highlightPieces, loadModel, normalizeText } from "./ghostink.js";

const README_URL = "https://github.com/TaniaW777/ghostink#readme";
const README_LABEL = "README";
const LOADING_ERROR = "The model could not be loaded. Reload the page to try again.";

// Lucide icons used by the page (assets/icons/<name>.svg).
const ICON_NAMES = [
  "book-open",
  "bot",
  "circle-alert",
  "circle-check",
  "circle-help",
  "clipboard-paste",
  "eraser",
  "eye-off",
  "file-text",
  "gauge",
  "github",
  "highlighter",
  "info",
  "lock",
  "scan-text",
  "shield-check",
  "triangle-alert",
  "type",
  "user-round",
];

// CSS class of the verdict color (light and dark values in styles.css, from components.py).
const VERDICT_TONES = { AI: "ai", Human: "human", Uncertain: "uncertain", "Not enough text": "none" };

const state = {
  texts: null,
  examples: null,
  thresholds: null,
  model: null,
  icons: new Map(),
  els: {},
};

// ---------------------------------------------------------------------------------------------
// Formatting, as Python does it.
// ---------------------------------------------------------------------------------------------

/**
 * Python f"{x:.{digits}f}": "nan" for NaN, round half to even on the exact binary value.
 * Number.prototype.toFixed rounds an exact tie up instead, so ties are handled here. A tie needs
 * x * 2 * 10^digits to be an odd integer; for the float32 probabilities and small digit counts
 * used here, that product is exact in double precision.
 * @param {number} x
 * @param {number} digits
 * @returns {string}
 */
function formatFixed(x, digits) {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  const scale = 10 ** digits;
  const doubled = x * 2 * scale;
  if (Number.isInteger(doubled) && Math.abs(doubled) % 2 === 1) {
    const low = Math.floor(x * scale);
    const even = low % 2 === 0 ? low : low + 1;
    return (even / scale).toFixed(digits);
  }
  return x.toFixed(digits);
}

/** Python f"{x:.0%}". */
function formatPercent0(x) {
  return `${formatFixed(x * 100, 0)}%`;
}

/** Same as texts.fill: the calibration placeholders, every occurrence. */
function fill(template) {
  const t = state.thresholds;
  return template
    .split("{min_words}")
    .join(String(Math.trunc(t.min_words)))
    .split("{target_fpr}")
    .join(formatPercent0(t.target_fpr))
    .split("{target_fnr}")
    .join(formatPercent0(t.target_fnr));
}

/** str.format with named fields, for the counter and gauge templates. */
function format(template, values) {
  let out = template;
  for (const [key, value] of Object.entries(values)) out = out.split(`{${key}}`).join(value);
  return out;
}

// ---------------------------------------------------------------------------------------------
// DOM helpers.
// ---------------------------------------------------------------------------------------------

/**
 * Create an element. `text` sets textContent; other props become attributes (false, null and
 * undefined are skipped). Children may be nodes or strings (appended as text nodes).
 */
function h(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of [].concat(children)) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

/**
 * Icons are fetched once and inserted as inline SVG so that they take the text color
 * (stroke="currentColor"), which an <img> cannot do. As components.load_icon does, the license
 * comment is removed; the file is refused if it holds a style attribute, a style or script
 * element, an event handler or a link, so nothing it contains can run or break the CSP.
 */
async function fetchIcon(name) {
  const response = await fetch(`./assets/icons/${name}.svg`);
  if (!response.ok) throw new Error(`Icon ${name}: HTTP ${response.status}`);
  const source = (await response.text()).replace(/<!--[\s\S]*?-->/g, "").trim();
  if (/\sstyle\s*=|<style|<script|\son[a-z]+\s*=|href\s*=|<foreignObject/i.test(source)) {
    throw new Error(`Icon ${name}: unexpected content`);
  }
  const doc = new DOMParser().parseFromString(source, "image/svg+xml");
  const svg = doc.documentElement;
  if (svg.localName !== "svg" || doc.getElementsByTagName("parsererror").length > 0) {
    throw new Error(`Icon ${name}: not an SVG`);
  }
  state.icons.set(name, svg);
}

/** Decorative icon (aria-hidden), in the text color. */
function icon(name, size) {
  const svg = document.importNode(state.icons.get(name), true);
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  svg.classList.add("gi-icon");
  return svg;
}

/** <img> of an unDraw illustration with its descriptive alt (texts.ILLUSTRATION_ALTS). */
function illustration(file) {
  const name = file.replace(/\.svg$/, "");
  return h("img", {
    class: "gi-illustration",
    src: `./assets/illustrations/${name}.svg`,
    alt: state.texts.ILLUSTRATION_ALTS[name],
  });
}

function button(label, iconName, className, props = {}) {
  return h("button", { type: "button", class: `gi-button ${className}`, ...props }, [
    icon(iconName, 18),
    h("span", { text: label }),
  ]);
}

// ---------------------------------------------------------------------------------------------
// Components (same structure as components.py).
// ---------------------------------------------------------------------------------------------

function headerView() {
  const T = state.texts;
  const logos = ["light", "dark"].map((theme) =>
    h("img", {
      class: `gi-logo gi-logo-${theme}`,
      src: `./assets/logo-${theme}.svg`,
      alt: T.LOGO_ALT,
      width: 56,
      height: 56,
    }),
  );
  const howButton = button(T.HOW_IT_WORKS_LINK_LABEL, "book-open", "gi-secondary gi-button-sm");
  howButton.addEventListener("click", () => selectTab("how", true));
  const link = (label, iconName, href) =>
    h("a", { class: "gi-button gi-secondary gi-button-sm", href, target: "_blank", rel: "noopener noreferrer" }, [
      icon(iconName, 18),
      h("span", { text: label }),
    ]);
  return h("header", { class: "gi-header" }, [
    h("div", { class: "gi-brand" }, [
      ...logos,
      h("div", {}, [h("h1", { text: T.APP_TITLE }), h("p", { text: T.TAGLINE })]),
    ]),
    h("div", { class: "gi-header-links" }, [
      howButton,
      link(T.GITHUB_LINK_TEXT, "github", T.GITHUB_URL),
      link(README_LABEL, "file-text", README_URL),
    ]),
  ]);
}

function stepsView() {
  return h(
    "ol",
    { class: "gi-steps" },
    state.texts.STEPS.map((step) =>
      h("li", { class: "gi-step" }, [
        h("span", { class: "gi-step-circle" }, [icon(step.icon, 20)]),
        h("div", {}, [
          h("div", { class: "gi-step-title", text: step.title }),
          h("div", { class: "gi-step-text", text: fill(step.text) }),
        ]),
      ]),
    ),
  );
}

/** Word counter: slate with circle-alert below min_words, green with circle-check from it. */
function renderCounter(nWords) {
  const T = state.texts;
  const minWords = Math.trunc(state.thresholds.min_words);
  const ready = nWords >= minWords;
  const label = ready
    ? format(T.COUNTER_READY, { n: String(nWords) })
    : format(T.COUNTER_MORE_NEEDED, { n: String(nWords), more: String(minWords - nWords) });
  const counter = state.els.counter;
  counter.className = `gi-counter ${ready ? "gi-counter-ready" : "gi-counter-below"}`;
  counter.replaceChildren(icon(ready ? "circle-check" : "circle-alert", 16), h("span", { text: label }));
}

function emptyStateView() {
  const T = state.texts;
  return h("div", { class: "gi-empty" }, [
    illustration("empty-state.svg"),
    h("div", { class: "gi-empty-title", text: T.EMPTY_STATE }),
    h("div", { class: "gi-empty-sub", text: T.EMPTY_STATE_SUBLINE }),
  ]);
}

/**
 * Gauge from 0 to 100 % with the Human / Uncertain / AI zones at the thresholds, a marker for
 * P(AI), the zone labels and the value as text (components.gauge_html).
 * With a NaN probability (possible with min_words words or more and no known word, such as 50
 * dashes, verdict Uncertain), the Gradio app writes "P(AI) = nan" and a left:nan% that the
 * browser ignores: here the text is the same, the marker gets no position (same rendering) and
 * aria-valuenow is left out rather than given a non-numeric value.
 */
function gaugeView(pAi) {
  const T = state.texts;
  const clamp = (x) => Math.min(Math.max(x, 0), 1); // NaN stays NaN, as in components._clamp
  const p = clamp(pAi);
  const th = clamp(state.thresholds.t_human);
  const ta = clamp(state.thresholds.t_ai);
  const widths = { human: th * 100, uncertain: (ta - th) * 100, ai: (1 - ta) * 100 };

  const bar = h("div", {
    class: "gi-gauge-bar",
    role: "meter",
    "aria-label": T.GAUGE_ARIA,
    "aria-valuemin": "0",
    "aria-valuemax": "1",
    "aria-valuenow": Number.isNaN(p) ? null : formatFixed(p, 3),
  });
  for (const key of ["human", "uncertain", "ai"]) {
    const zone = h("div", { class: `gi-zone gi-zone-${key}` });
    zone.style.width = `${widths[key].toFixed(2)}%`;
    bar.append(zone);
  }
  const marker = h("div", { class: "gi-marker" });
  if (!Number.isNaN(p)) marker.style.left = `${(p * 100).toFixed(2)}%`;
  bar.append(marker);

  const labels = h("div", { class: "gi-gauge-labels" });
  for (const [key, zone] of [
    ["human", "Human"],
    ["uncertain", "Uncertain"],
    ["ai", "AI"],
  ]) {
    const span = h("span", { text: T.GAUGE_ZONES[zone] });
    span.style.width = `${widths[key].toFixed(2)}%`;
    labels.append(span);
  }

  return h("div", { class: "gi-gauge" }, [
    h("div", { class: "gi-gauge-value", text: format(T.GAUGE_VALUE, { p_ai: formatFixed(p, 3) }) }),
    bar,
    labels,
    h("div", {
      class: "gi-gauge-thresholds",
      text: format(T.GAUGE_THRESHOLDS, { t_human: formatFixed(th, 3), t_ai: formatFixed(ta, 3) }),
    }),
  ]);
}

/**
 * Result card (components.result_card_html): illustration, icon and title in the verdict color,
 * explanation, gauge, advice. No gauge and no P(AI) for "Not enough text".
 */
function resultCardView(verdict, pAi) {
  const info = state.texts.VERDICTS[verdict];
  return h("div", { class: "gi-card" }, [
    illustration(info.illustration),
    h("h3", { class: `gi-card-head gi-tone-${VERDICT_TONES[verdict]}` }, [
      icon(info.icon, 26),
      h("span", { text: info.title }),
    ]),
    h("div", { class: "gi-card-explanation", text: fill(info.explanation) }),
    verdict === "Not enough text" ? null : gaugeView(pAi),
    h("div", { class: "gi-advice", text: fill(info.advice) }),
  ]);
}

function legendView() {
  const T = state.texts;
  return h("div", { class: "gi-legend" }, [
    h("span", { class: "gi-legend-item" }, [icon("highlighter", 18), h("span", { text: T.SIGNAL_LEGEND_TITLE })]),
    h("span", { class: "gi-legend-item" }, [
      h("span", { class: "gi-swatch gi-swatch-ai" }),
      icon("bot", 18),
      h("span", { text: T.SIGNAL_LEGEND_AI }),
    ]),
    h("span", { class: "gi-legend-item" }, [
      h("span", { class: "gi-swatch gi-swatch-human" }),
      icon("user-round", 18),
      h("span", { text: T.SIGNAL_LEGEND_HUMAN }),
    ]),
  ]);
}

/**
 * Highlighted text, as Gradio's HighlightedText with combine_adjacent=True: consecutive pieces
 * with the same category are merged; a highlighted group shows its words and its category label.
 * Words are inserted as text nodes only.
 */
function renderSignals(pieces) {
  const T = state.texts;
  const groups = [];
  for (const [text, label] of pieces) {
    const last = groups[groups.length - 1];
    if (last && last.label === label) last.text += text;
    else groups.push({ text, label });
  }
  const nodes = [];
  for (const { text, label } of groups) {
    if (label === null) {
      nodes.push(document.createTextNode(text));
      continue;
    }
    const kind = label === T.SIGNAL_CATEGORY_AI ? "ai" : "human";
    nodes.push(
      h("mark", { class: `gi-hl gi-hl-${kind}` }, [
        h("span", { text: text.trimEnd() }),
        h("span", { class: "gi-hl-label", text: label }),
      ]),
      document.createTextNode(" "),
    );
  }
  state.els.signals.replaceChildren(...nodes);
}

function paragraphsView(paragraphs) {
  return paragraphs.map(([iconName, text]) =>
    h("div", { class: "gi-paragraph" }, [icon(iconName, 22), h("p", { text: fill(text) })]),
  );
}

function noticeView(iconName, text, className) {
  return h("div", { class: `gi-notice ${className}` }, [icon(iconName, 20), h("span", { text })]);
}

// ---------------------------------------------------------------------------------------------
// Tabs (WAI-ARIA tabs pattern, automatic activation).
// ---------------------------------------------------------------------------------------------

const TAB_IDS = ["analyze", "how", "limits", "about"];

function selectTab(id, focus) {
  for (const tabId of TAB_IDS) {
    const selected = tabId === id;
    const tab = document.getElementById(`gi-tab-${tabId}`);
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
    document.getElementById(`gi-panel-${tabId}`).hidden = !selected;
    if (selected && focus) tab.focus();
  }
}

function onTabKeydown(event) {
  const current = TAB_IDS.indexOf(event.currentTarget.dataset.tab);
  let next = null;
  if (event.key === "ArrowRight") next = (current + 1) % TAB_IDS.length;
  else if (event.key === "ArrowLeft") next = (current - 1 + TAB_IDS.length) % TAB_IDS.length;
  else if (event.key === "Home") next = 0;
  else if (event.key === "End") next = TAB_IDS.length - 1;
  if (next === null) return;
  event.preventDefault();
  selectTab(TAB_IDS[next], true);
}

function tabsView(panels) {
  const T = state.texts;
  const labels = {
    analyze: T.TAB_ANALYZE,
    how: T.TAB_HOW_IT_WORKS,
    limits: T.TAB_LIMITS_PRIVACY,
    about: T.TAB_ABOUT,
  };
  const tablist = h("div", { class: "gi-tabs", role: "tablist" });
  const panelNodes = [];
  for (const id of TAB_IDS) {
    const tab = h("button", {
      type: "button",
      class: "gi-tab",
      role: "tab",
      id: `gi-tab-${id}`,
      "aria-controls": `gi-panel-${id}`,
      "data-tab": id,
      text: labels[id],
    });
    tab.addEventListener("click", () => selectTab(id, false));
    tab.addEventListener("keydown", onTabKeydown);
    tablist.append(tab);
    panelNodes.push(
      h(
        "section",
        {
          class: "gi-tabpanel",
          role: "tabpanel",
          id: `gi-panel-${id}`,
          "aria-labelledby": `gi-tab-${id}`,
          // Text-only panels get focus themselves; the Analyze panel starts with a focusable field.
          tabindex: id === "analyze" ? null : "0",
        },
        panels[id],
      ),
    );
  }
  return [tablist, ...panelNodes];
}

// ---------------------------------------------------------------------------------------------
// Behavior.
// ---------------------------------------------------------------------------------------------

function currentWordCount() {
  return countWords(normalizeText(state.els.text.value));
}

/** Counter and Analyze button (enabled once the model is loaded and min_words is reached). */
function onTextChange() {
  const nWords = currentWordCount();
  renderCounter(nWords);
  state.els.analyze.disabled = state.model === null || nWords < Math.trunc(state.thresholds.min_words);
}

/**
 * On screens up to 768 px wide, where the result sits far below the Analyze button, scroll to
 * the result card: smoothly, or instantly when reduced motion is requested (SCROLL_TO_RESULT_JS).
 */
function scrollToResult() {
  if (!window.matchMedia("(max-width: 768px)").matches) return;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  state.els.resultCard.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
}

function onAnalyze() {
  const text = state.els.text.value;
  if (state.model === null) return;
  if (!text || !text.trim()) {
    state.els.result.replaceChildren(emptyStateView());
    state.els.signals.replaceChildren();
    return;
  }
  const result = analyze(text, state.model);
  state.els.result.replaceChildren(resultCardView(result.verdict, result.pAi));
  const T = state.texts;
  renderSignals(highlightPieces(text, result.signals, { ai: T.SIGNAL_CATEGORY_AI, human: T.SIGNAL_CATEGORY_HUMAN }));
  scrollToResult();
}

function onClear() {
  state.els.text.value = "";
  state.els.result.replaceChildren(emptyStateView());
  state.els.signals.replaceChildren();
  onTextChange();
}

function onExample(index) {
  state.els.text.value = state.examples[index].text;
  onTextChange();
}

// ---------------------------------------------------------------------------------------------
// Page.
// ---------------------------------------------------------------------------------------------

function render() {
  const T = state.texts;
  const els = state.els;

  els.text = h("textarea", {
    class: "gi-textarea",
    id: "gi-text",
    rows: 12,
    placeholder: T.PLACEHOLDER,
    "aria-labelledby": "gi-title-text",
    spellcheck: "false",
  });
  els.text.addEventListener("input", onTextChange);
  els.counter = h("div", { class: "gi-counter", id: "gi-counter", "aria-live": "polite" });
  els.clear = button(T.BUTTON_CLEAR, "eraser", "gi-secondary", { id: "gi-clear" });
  els.clear.addEventListener("click", onClear);
  els.analyze = button(T.BUTTON_ANALYZE, "scan-text", "gi-primary", { id: "gi-analyze", disabled: true });
  els.analyze.addEventListener("click", onAnalyze);
  const exampleButtons = T.EXAMPLE_LABELS.map((label, index) => {
    const b = button(label, "file-text", "gi-secondary gi-button-sm gi-example");
    b.addEventListener("click", () => onExample(index));
    return b;
  });

  els.result = h("div", { id: "gi-result", "aria-live": "polite" }, [emptyStateView()]);
  els.resultCard = h("section", { class: "gi-panel", id: "gi-result-card", "aria-labelledby": "gi-title-result" }, [
    h("h2", { class: "gi-card-title", id: "gi-title-result", text: T.CARD_RESULT }),
    els.result,
  ]);
  els.signals = h("div", { class: "gi-signals", id: "gi-signals" });

  const inputCard = h("section", { class: "gi-panel", "aria-labelledby": "gi-title-text" }, [
    h("h2", { class: "gi-card-title", id: "gi-title-text", text: T.CARD_YOUR_TEXT }),
    els.text,
    els.counter,
    els.loading,
    h("div", { class: "gi-actions" }, [els.clear, els.analyze]),
    h("h3", { class: "gi-examples-title", text: T.EXAMPLES_TITLE }),
    h("div", { class: "gi-examples" }, exampleButtons),
  ]);
  const whyCard = h("section", { class: "gi-panel", "aria-labelledby": "gi-title-why" }, [
    h("h2", { class: "gi-card-title", id: "gi-title-why", text: T.CARD_WHY }),
    h("p", { class: "gi-help", text: T.SIGNALS_HELP }),
    legendView(),
    els.signals,
  ]);

  const panels = {
    analyze: [stepsView(), h("div", { class: "gi-main" }, [inputCard, els.resultCard]), whyCard],
    how: paragraphsView(T.HOW_IT_WORKS_PARAGRAPHS),
    limits: paragraphsView(T.LIMITS_PRIVACY_PARAGRAPHS),
    about: paragraphsView(T.ABOUT_PARAGRAPHS),
  };

  document.title = T.APP_TITLE;
  document
    .getElementById("gi-app")
    .replaceChildren(
      headerView(),
      h("main", {}, tabsView(panels)),
      h("footer", {}, [
        noticeView("triangle-alert", T.WARNING, "gi-warning"),
        noticeView("shield-check", T.PRIVACY, "gi-privacy"),
      ]),
    );
  selectTab("analyze", false);
  onTextChange();
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}

async function start() {
  state.els.loading = document.getElementById("gi-loading");
  try {
    const [texts, examples, modelJson] = await Promise.all([
      fetchJson("./data/texts.json"),
      fetchJson("./data/examples.json"),
      fetchJson("./data/model.json"),
      Promise.all(ICON_NAMES.map(fetchIcon)),
    ]);
    state.texts = texts;
    state.examples = examples;
    state.thresholds = modelJson.thresholds;
    render();
    // Let the page paint before decoding the weights.
    await new Promise((resolve) => setTimeout(resolve, 0));
    state.model = loadModel(modelJson);
    performance.mark("ghostink-model-ready");
    state.els.loading.hidden = true;
    onTextChange();
  } catch {
    state.els.loading.textContent = LOADING_ERROR;
    state.els.loading.classList.add("gi-loading-error");
  }
}

start();
