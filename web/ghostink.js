/**
 * Ghostink v2 inference in plain JavaScript.
 *
 * Pure functions only: no DOM, no network. The model comes from web/data/model.json, written by
 * scripts/export_web_model.py. Every step reproduces the Python code described in the inference
 * specification of progress.md (WP0): normalize_text (src/human_or_ai/normalize.py), the
 * TextVectorization layer with custom_standardization (src/human_or_ai/models.py), the Keras
 * network (Embedding, masked GlobalAveragePooling1D, Dense with sigmoid), decide
 * (src/human_or_ai/calibrate.py), Detector.signals (src/human_or_ai/predict.py) and highlight
 * (app/app.py).
 *
 * Two kinds of text appear below:
 * - raw text: what the user typed;
 * - normalized text: the output of normalizeText(raw), the only text the model and the word
 *   count see (as in Detector.predict).
 */

// ---------------------------------------------------------------------------------------------
// Python character classes.
// ---------------------------------------------------------------------------------------------

// Trap: Python \s (and str.isspace, str.strip, str.split) is not JavaScript \s. JavaScript \s
// contains U+FEFF, which is not a space in Python; Python contains U+001C to U+001F and U+0085,
// which are not in JavaScript \s. This is the exact list of code points for which str.isspace()
// is true in Python 3.13.3 (Unicode 15.1), measured over all code points. U+200B and U+FEFF are
// deliberately absent.
const PY_SPACE_CHARS =
  "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const PY_SPACE = `[${PY_SPACE_CHARS}]`;
const PY_NON_SPACE = `[^${PY_SPACE_CHARS}]`;

// Trap: Python \w and \d are Unicode-aware; JavaScript \w and \d are ASCII only, even with the
// u flag. Python \w is str.isalnum() or "_", reproduced by [\p{L}\p{N}_] with the u flag;
// Python \d is a Unicode decimal digit, \p{Nd}. Checked over all code points: identical for
// every code point assigned in Unicode 15.1 (the version of Python 3.13.3); the only differences
// are characters added in a later Unicode version, which the JavaScript engine may know.
const PY_WORD = "[\\p{L}\\p{N}_]";
const PY_DIGIT = "\\p{Nd}";
// Trap: Python \b is a boundary between \w and non-\w, with Unicode \w. JavaScript \b uses the
// ASCII \w, so it is replaced by lookarounds. Each \b of the Python patterns sits right before or
// right after a word character, so "\b" becomes "not preceded by \w" (before) or "not followed by
// \w" (after).
const WORD_START = `(?<!${PY_WORD})`;
const WORD_END = `(?!${PY_WORD})`;

const PY_SPACE_RUN_RE = new RegExp(`${PY_SPACE}+`, "gu");
const PY_STRIP_RE = new RegExp(`^${PY_SPACE}+|${PY_SPACE}+$`, "gu");

/**
 * Python str.strip() with no argument: removes leading and trailing Python whitespace.
 * Trap: String.prototype.trim() would also remove U+FEFF, and would keep U+001C to U+001F and
 * U+0085.
 * @param {string} s
 * @returns {string}
 */
function pyStrip(s) {
  return s.replace(PY_STRIP_RE, "");
}

/**
 * Python str.split() with no argument: non-empty pieces separated by Python whitespace.
 * @param {string} s
 * @returns {string[]}
 */
function pySplit(s) {
  return s.split(PY_SPACE_RUN_RE).filter((piece) => piece.length > 0);
}

// Trap: Python str.splitlines() cuts on \n, \r, \r\n, \v, \f, \x1c, \x1d, \x1e, \x85, U+2028 and
// U+2029 (not on \x1f). "\r\n" comes first so that it counts as a single break.
const PY_LINE_BREAK_RE = /\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/u;

// ---------------------------------------------------------------------------------------------
// 1. Normalization (normalize_text).
// ---------------------------------------------------------------------------------------------

// Python: (\w) n't\b
const SPLIT_NT_RE = new RegExp(`(${PY_WORD}) n't${WORD_END}`, "gu");
// Python: (\w) '(s|re|ll|ve|m|d)\b   (case-sensitive)
const SPLIT_CLITIC_RE = new RegExp(`(${PY_WORD}) '(s|re|ll|ve|m|d)${WORD_END}`, "gu");
// Python: https?://\S+|www\.\S+   (\S is "not a Python space")
const URL_RE = new RegExp(`https?://${PY_NON_SPACE}+|www\\.${PY_NON_SPACE}+`, "gu");
// Python: \burl_?\d+\b with re.IGNORECASE
const URL_PLACEHOLDER_RE = new RegExp(`${WORD_START}url_?${PY_DIGIT}+${WORD_END}`, "giu");
// Python: \s+([,.;:!?%)\]])
const SPACE_BEFORE_PUNCT_RE = new RegExp(`${PY_SPACE}+([,.;:!?%)\\]])`, "gu");
// Python: ([(\[])\s+
const SPACE_AFTER_OPEN_RE = new RegExp(`([(\\[])${PY_SPACE}+`, "gu");

/**
 * Same result as normalize_text in src/human_or_ai/normalize.py.
 * Works on the raw text and returns the normalized text.
 * @param {string} text raw text
 * @returns {string} normalized text (single U+0020 spaces, no leading or trailing space)
 */
export function normalizeText(text) {
  // 1. Trap: NFKC with String.prototype.normalize, which follows the Unicode version of the
  //    JavaScript engine (Python 3.13.3 uses 15.1): a difference is possible only for
  //    characters added after Unicode 15.1.
  let t = String(text ?? "").normalize("NFKC");
  // 2. The two characters "\" + "n" become a real line break.
  t = t.replaceAll("\\n", "\n");
  // 3. Typographic quotes become straight quotes.
  t = t.replaceAll("\u2019", "'").replaceAll("\u2018", "'");
  t = t.replaceAll("\u201c", '"').replaceAll("\u201d", '"');
  // 4. Rejoin tokenized contractions: "do n't" -> "don't", "it 's" -> "it's".
  t = t.replace(SPLIT_NT_RE, "$1n't");
  t = t.replace(SPLIT_CLITIC_RE, "$1'$2");
  // 5. Remove URLs and their placeholder tokens (URL_0, url12, ...).
  t = t.replace(URL_RE, " ");
  t = t.replace(URL_PLACEHOLDER_RE, " ");
  // 6. No space before closing punctuation, no space after an opening bracket.
  t = t.replace(SPACE_BEFORE_PUNCT_RE, "$1");
  t = t.replace(SPACE_AFTER_OPEN_RE, "$1");
  // 7. Drop layout: Python splitlines, strip each line, drop empty lines, join with a space.
  t = t
    .split(PY_LINE_BREAK_RE)
    .map(pyStrip)
    .filter((line) => line.length > 0)
    .join(" ");
  // 8. Collapse Python whitespace, then Python strip.
  return pyStrip(t.replace(PY_SPACE_RUN_RE, " "));
}

/**
 * Number of words used for min_words: len(normalized.split()) in Python.
 * Works on the normalized text (call normalizeText first, as analyze does).
 * @param {string} text normalized text
 * @returns {number}
 */
export function countWords(text) {
  return pySplit(String(text ?? "")).length;
}

// ---------------------------------------------------------------------------------------------
// 2. Standardization (custom_standardization and shortcuts.standardize).
// ---------------------------------------------------------------------------------------------

const HTML_TAG_RE = /<[^>]+>/gu;
// The 32 characters of Python string.punctuation (ASCII only; other punctuation is kept).
const ASCII_PUNCT_RE = /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/gu;

/**
 * Lowercase, HTML tags replaced by a space, ASCII punctuation removed. Same result as
 * custom_standardization (TensorFlow, used by the model) and shortcuts.standardize (Python, used
 * for the signals).
 * Works on the normalized text (or on one word of it, for highlightPieces).
 * @param {string} text normalized text
 * @returns {string}
 */
export function standardize(text) {
  // Trap: tf.strings.lower(encoding="utf-8") and Python str.lower() apply the full Unicode
  // lowercase mapping, with context (final sigma). toLowerCase() does the same: U+0130 (capital
  // I with dot above) becomes "i" + U+0307 (two code points), and capital sigma, alpha, sigma
  // becomes small sigma, alpha, final sigma (U+03C2) in all three, checked on examples against
  // TensorFlow. toLocaleLowerCase() is not used, so the result does not depend on the user's
  // language.
  const lower = String(text ?? "").toLowerCase();
  return lower.replace(HTML_TAG_RE, " ").replace(ASCII_PUNCT_RE, "");
}

// Trap: TextVectorization(split="whitespace") calls tf.strings.split, which cuts only on the
// ASCII whitespace \t \n \v \f \r and the space (not on NBSP, U+2003, U+3000, U+200B, U+FEFF,
// U+0085 or U+001C), and drops empty pieces.
const TF_WHITESPACE_RE = /[\t\n\v\f\r ]+/u;

/**
 * Word ids of the TextVectorization layer: standardize, split on whitespace as TensorFlow does,
 * look each word up (missing word = 1, the [UNK] index), keep the first sequenceLength ids and
 * pad with 0 on the right.
 * Works on the normalized text.
 * @param {string} text normalized text
 * @param {Map<string, number>} vocabIndex word -> id (built by loadModel)
 * @param {number} sequenceLength fixed output length (250 for v2)
 * @returns {Int32Array} ids, length sequenceLength
 */
export function tokenize(text, vocabIndex, sequenceLength) {
  const words = standardize(text)
    .split(TF_WHITESPACE_RE)
    .filter((w) => w.length > 0);
  const ids = new Int32Array(sequenceLength);
  const n = Math.min(words.length, sequenceLength);
  for (let i = 0; i < n; i++) {
    const id = vocabIndex.get(words[i]);
    ids[i] = id === undefined ? 1 : id;
  }
  return ids;
}

// ---------------------------------------------------------------------------------------------
// 3. Network.
// ---------------------------------------------------------------------------------------------

const f32 = Math.fround;

/**
 * P(AI) for one sequence of ids: Embedding, masked average, Dense(1), sigmoid.
 * Trap: Keras works in float32, so every operation is rounded to float32 with Math.fround: the
 * sum of the vectors, the division by the number of ids, each product with the kernel and its
 * sum, the bias and the sigmoid.
 * Trap: the masked average counts only ids different from 0 (the [UNK] id 1 counts). When no id
 * is different from 0, Keras divides 0 by 0 and returns NaN; NaN is reproduced here (not the
 * sigmoid of a zero vector), as measured in the specification.
 * @param {ArrayLike<number>} ids output of tokenize
 * @param {object} model output of loadModel
 * @returns {number} P(AI), or NaN when every id is 0
 */
export function predictProba(ids, model) {
  const dim = model.embeddingDim;
  const emb = model.embedding;
  const sum = new Float32Array(dim);
  let count = 0;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (id === 0) continue;
    count += 1;
    const row = id * dim;
    for (let j = 0; j < dim; j++) sum[j] = f32(sum[j] + emb[row + j]);
  }
  if (count === 0) return NaN;
  const denom = f32(count);
  let z = 0;
  for (let j = 0; j < dim; j++) {
    const mean = f32(sum[j] / denom);
    z = f32(z + f32(mean * model.denseKernel[j]));
  }
  z = f32(z + model.denseBias);
  return sigmoid32(z);
}

/**
 * Sigmoid in float32, as Keras computes it: computed in double precision, then rounded once to
 * float32, which stays within one float32 rounding step of the TensorFlow value.
 * @param {number} z float32 value
 * @returns {number}
 */
function sigmoid32(z) {
  return f32(1 / (1 + Math.exp(-z)));
}

// ---------------------------------------------------------------------------------------------
// 4. Decision rule (calibrate.decide).
// ---------------------------------------------------------------------------------------------

/**
 * Verdict for one text, in this order: not enough words, AI, Human, Uncertain.
 * With NaN both comparisons are false, so the verdict is "Uncertain" when nWords >= min_words,
 * exactly as in Python.
 * @param {number} pAi output of predictProba
 * @param {number} nWords output of countWords on the normalized text
 * @param {{t_human: number, t_ai: number, min_words: number}} thresholds from calibration.json
 * @returns {"Not enough text" | "AI" | "Human" | "Uncertain"}
 */
export function decide(pAi, nWords, thresholds) {
  if (nWords < thresholds.min_words) return "Not enough text";
  if (pAi >= thresholds.t_ai) return "AI";
  if (pAi <= thresholds.t_human) return "Human";
  return "Uncertain";
}

// ---------------------------------------------------------------------------------------------
// 5. Signals (Detector.signals) and highlighting (app.highlight).
// ---------------------------------------------------------------------------------------------

/** Number of signals returned by Detector.signals (N_SIGNALS in predict.py). */
export const N_SIGNALS = 10;

/**
 * The strongest words of the text: unique words in order of first appearance (after the Python
 * standardization and str.split), kept when they are in the vocabulary (index 0 and 1 excluded),
 * sorted by decreasing absolute score with a stable sort, first k.
 * Works on the normalized text.
 * @param {string} text normalized text
 * @param {object} model output of loadModel
 * @param {number} [k=N_SIGNALS]
 * @returns {Array<[string, number]>} [word, score] pairs, positive score = toward AI
 */
export function topSignals(text, model, k = N_SIGNALS) {
  const seen = new Set();
  const scored = [];
  for (const word of pySplit(standardize(text))) {
    if (seen.has(word)) continue;
    seen.add(word);
    const score = model.wordScores.get(word);
    if (score !== undefined) scored.push([word, score]);
  }
  // Array.prototype.sort is stable, like Python sorted.
  scored.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  return scored.slice(0, k);
}

/**
 * Same pieces as highlight in app/app.py: each word of normalizeText(text) followed by a space,
 * tagged when standardize(word), Python-stripped, is one of the signals (AI label when the score
 * is > 0, human label otherwise), untagged (null) otherwise.
 * Works on the raw text (it normalizes it itself, as highlight does).
 * @param {string} text raw text
 * @param {Array<[string, number]>} signals output of topSignals or analyze
 * @param {{ai: string, human: string}} [labels] tags; the Gradio app uses SIGNAL_CATEGORY_AI and
 *   SIGNAL_CATEGORY_HUMAN of texts.json
 * @returns {Array<[string, string | null]>}
 */
export function highlightPieces(text, signals, labels = { ai: "AI", human: "Human" }) {
  const scores = new Map(signals);
  return pySplit(normalizeText(text)).map((word) => {
    const score = scores.get(pyStrip(standardize(word)));
    if (score === undefined) return [word + " ", null];
    return [word + " ", score > 0 ? labels.ai : labels.human];
  });
}

// ---------------------------------------------------------------------------------------------
// 6. Model loading and full analysis.
// ---------------------------------------------------------------------------------------------

/**
 * Decode base64 float32 little-endian bytes (format of export_web_model.encode_float32).
 * @param {string} b64
 * @returns {Float32Array}
 */
function decodeFloat32(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  if (bytes.length % 4 !== 0) throw new Error("Invalid float32 data length");
  // DataView reads little-endian explicitly, whatever the byte order of the device.
  const view = new DataView(bytes.buffer);
  const out = new Float32Array(bytes.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}

/**
 * Float32 dot product of a row of `matrix` (starting at `offset`) with `vector`, in the same
 * order as the numpy float32 product `embeddings @ dense` of shortcuts.word_scores.
 * Trap: the signal scores reach about 130, where one float32 step is 1.5e-5, so a different
 * summation order can move a score by more than 1e-5. A plain left-to-right float32 sum matched
 * numpy for 45% of the 10000 words only, and a double sum rounded once for 69%. numpy (numpy 2.5,
 * OpenBLAS, AVX2 with FMA) uses 8 float32 lanes: lane l holds row[l] * v[l], then each further
 * block of 8 is added with a fused multiply-add; the 8 lanes are then reduced as
 * (l, l + 4) -> 4 values, (0 + 1), (2 + 3) -> 2 values, then their sum. Reproducing that order
 * gives the numpy value bit for bit for all 10000 words (measured). A fused multiply-add of
 * float32 numbers is emulated exactly enough by Math.fround(a * b + c): the product of two
 * float32 values is exact in double precision.
 * Other lengths than a multiple of 8 fall back to a left-to-right float32 sum.
 * @param {Float32Array} matrix
 * @param {number} offset
 * @param {Float32Array} vector
 * @param {number} n length of the product
 * @returns {number} float32 value
 */
function dot32(matrix, offset, vector, n) {
  if (n % 8 !== 0) {
    let s = 0;
    for (let j = 0; j < n; j++) s = f32(s + f32(matrix[offset + j] * vector[j]));
    return s;
  }
  const lanes = new Float64Array(8);
  for (let l = 0; l < 8; l++) lanes[l] = f32(matrix[offset + l] * vector[l]);
  for (let j = 8; j < n; j += 8) {
    for (let l = 0; l < 8; l++) lanes[l] = f32(matrix[offset + j + l] * vector[j + l] + lanes[l]);
  }
  const a0 = f32(lanes[0] + lanes[4]);
  const a1 = f32(lanes[1] + lanes[5]);
  const a2 = f32(lanes[2] + lanes[6]);
  const a3 = f32(lanes[3] + lanes[7]);
  return f32(f32(a0 + a1) + f32(a2 + a3));
}

/**
 * Build the model from the parsed content of web/data/model.json: weights decoded to
 * Float32Array, vocabulary index word -> id, and the score of each vocabulary word
 * (embedding row . kernel, float32, no bias), as in shortcuts.word_scores.
 * @param {object} json parsed model.json
 * @returns {object} model for tokenize, predictProba, topSignals and analyze
 */
export function loadModel(json) {
  const [vocabSize, embeddingDim] = json.embedding_shape;
  const vocabulary = json.vocabulary;
  if (vocabulary.length !== vocabSize || embeddingDim !== json.embedding_dim) {
    throw new Error("model.json: inconsistent shapes");
  }
  const embedding = decodeFloat32(json.embedding);
  const denseKernel = decodeFloat32(json.dense_kernel);
  const bias = decodeFloat32(json.dense_bias);
  if (embedding.length !== vocabSize * embeddingDim || denseKernel.length !== embeddingDim || bias.length !== 1) {
    throw new Error("model.json: unexpected weight sizes");
  }

  const vocabIndex = new Map();
  for (let i = 0; i < vocabulary.length; i++) {
    if (!vocabIndex.has(vocabulary[i])) vocabIndex.set(vocabulary[i], i);
  }

  // Score of each word of index >= 2 (index 0 is the padding, 1 is [UNK]), in float32.
  const wordScores = new Map();
  for (let i = 2; i < vocabSize; i++) {
    wordScores.set(vocabulary[i], dot32(embedding, i * embeddingDim, denseKernel, embeddingDim));
  }

  return {
    modelVersion: json.model_version,
    sequenceLength: json.sequence_length,
    embeddingDim,
    vocabulary,
    vocabIndex,
    embedding,
    denseKernel,
    denseBias: bias[0],
    thresholds: { ...json.thresholds },
    wordScores,
  };
}

/**
 * Text seen by the model (standardize, split, ids, network): the normalized text cut at its
 * first U+0000, everything after it is dropped.
 * Trap: Detector.predict passes the texts through np.asarray(dtype=str) and tf.data, which end
 * each string at the first U+0000 (C string). The word count and the signals do not go through
 * that path, so they keep the whole normalized text.
 * @param {string} normalized normalized text (output of normalizeText)
 * @returns {string} the part before the first U+0000 (the whole text when there is none)
 */
export function modelInput(normalized) {
  return normalized.split("\u0000")[0];
}

/**
 * Full analysis of one raw text, as Detector.predict: normalize, then count the words, decide
 * and pick the signals on the whole normalized text, and compute P(AI) on modelInput(normalized),
 * the normalized text cut at its first U+0000.
 * @param {string} text raw text
 * @param {object} model output of loadModel
 * @returns {{pAi: number, verdict: string, nWords: number, signals: Array<[string, number]>}}
 */
export function analyze(text, model) {
  const normalized = normalizeText(text);
  const nWords = countWords(normalized);
  // Trap: only the model input is cut at the first U+0000 (see modelInput).
  const ids = tokenize(modelInput(normalized), model.vocabIndex, model.sequenceLength);
  const pAi = predictProba(ids, model);
  return {
    pAi,
    verdict: decide(pAi, nWords, model.thresholds),
    nWords,
    signals: topSignals(normalized, model, N_SIGNALS),
  };
}
