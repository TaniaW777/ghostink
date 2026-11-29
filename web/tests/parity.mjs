/**
 * Parity test: web/ghostink.js against the values computed by the Python code.
 *
 * Usage (from any folder):
 *   node web/tests/parity.mjs [fixtures.json]
 *
 * By default it reads web/data/model.json and web/tests/fixtures.json, both resolved from the
 * location of this file. The optional argument replaces the fixtures path (resolved from the
 * current folder); it exists only to check that the test fails on a modified copy.
 *
 * The fixtures are written by scripts/make_parity_fixtures.py. For each case it checks:
 * normalized text, the 250 word ids, the word count, the verdict, P(AI) within 1e-5 (null in the
 * fixtures means NaN) and the signals (same words, same order, scores within 1e-5).
 * The word ids are computed on modelInput(normalized), the normalized text cut at its first
 * U+0000, as analyze does.
 * Exit code 0 when every case matches, 1 on any difference, 2 when the files cannot be used.
 */

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { analyze, loadModel, modelInput, normalizeText, tokenize } from "../ghostink.js";

const TOLERANCE = 1e-5;
const MAX_DETAILS = 20;

const modelPath = fileURLToPath(new URL("../data/model.json", import.meta.url));
const fixturesPath = process.argv[2]
  ? resolve(process.cwd(), process.argv[2])
  : fileURLToPath(new URL("./fixtures.json", import.meta.url));

function fail(message) {
  console.error(`parity: ERROR: ${message}`);
  process.exit(2);
}

function readJson(path) {
  try {
    return JSON.parse(readFileSync(path, "utf8"));
  } catch (err) {
    return fail(`cannot read ${path}: ${err.message}`);
  }
}

const modelJson = readJson(modelPath);
const fixtures = readJson(fixturesPath);

// The fixtures must come from the same model and calibration as model.json.
const expectedSha = modelJson.sha256_source ?? {};
const source = fixtures.source ?? {};
if (source.model_sha256 !== expectedSha["model.keras"]) {
  fail(
    `fixtures model_sha256 ${source.model_sha256} != model.json sha256_source model.keras ` +
      `${expectedSha["model.keras"]}; regenerate with python scripts/make_parity_fixtures.py`,
  );
}
if (source.calibration_sha256 !== expectedSha["calibration.json"]) {
  fail(
    `fixtures calibration_sha256 ${source.calibration_sha256} != model.json sha256_source ` +
      `calibration.json ${expectedSha["calibration.json"]}; regenerate with ` +
      `python scripts/make_parity_fixtures.py`,
  );
}
if (!Array.isArray(fixtures.cases) || fixtures.cases.length === 0) {
  fail("fixtures contain no cases");
}

const model = loadModel(modelJson);

function fmt(x) {
  return Number.isNaN(x) ? "NaN" : x.toExponential(3);
}

/** P(AI) difference: 0 when both are NaN, Infinity when only one is NaN. */
function probaGap(expected, actual) {
  const e = expected === null ? NaN : expected;
  if (Number.isNaN(e) && Number.isNaN(actual)) return 0;
  if (Number.isNaN(e) || Number.isNaN(actual)) return Infinity;
  return Math.abs(e - actual);
}

function checkCase(c) {
  const problems = [];
  const expectedP = c.p_ai === null ? NaN : c.p_ai;

  const normalized = normalizeText(c.text);
  if (normalized !== c.normalized) {
    let i = 0;
    while (i < normalized.length && i < c.normalized.length && normalized[i] === c.normalized[i]) i++;
    problems.push(
      `normalized text differs at char ${i}: expected ${JSON.stringify(c.normalized.slice(i, i + 20))}, ` +
        `got ${JSON.stringify(normalized.slice(i, i + 20))}`,
    );
  }

  const ids = tokenize(modelInput(normalized), model.vocabIndex, model.sequenceLength);
  if (ids.length !== c.ids.length) {
    problems.push(`ids length: expected ${c.ids.length}, got ${ids.length}`);
  } else {
    for (let i = 0; i < ids.length; i++) {
      if (ids[i] !== c.ids[i]) {
        problems.push(`first different id at position ${i}: expected ${c.ids[i]}, got ${ids[i]}`);
        break;
      }
    }
  }

  const result = analyze(c.text, model);
  if (result.nWords !== c.n_words) {
    problems.push(`n_words: expected ${c.n_words}, got ${result.nWords}`);
  }
  if (result.verdict !== c.verdict) {
    problems.push(`verdict: expected ${c.verdict}, got ${result.verdict}`);
  }
  const pGap = probaGap(c.p_ai, result.pAi);
  if (!(pGap <= TOLERANCE)) {
    problems.push(`p_ai: expected ${expectedP}, got ${result.pAi}, delta ${fmt(pGap)}`);
  }

  let sGap = 0;
  const exp = c.signals;
  const got = result.signals;
  if (exp.length !== got.length) {
    problems.push(`signals count: expected ${exp.length}, got ${got.length}`);
  }
  const n = Math.min(exp.length, got.length);
  for (let i = 0; i < n; i++) {
    if (exp[i][0] !== got[i][0]) {
      problems.push(
        `first different signal at position ${i}: expected ${JSON.stringify(exp[i][0])}, ` +
          `got ${JSON.stringify(got[i][0])}`,
      );
      break;
    }
    const gap = Math.abs(exp[i][1] - got[i][1]);
    if (gap > sGap) sGap = gap;
    if (!(gap <= TOLERANCE)) {
      problems.push(
        `signal ${JSON.stringify(exp[i][0])} score: expected ${exp[i][1]}, got ${got[i][1]}, delta ${fmt(gap)}`,
      );
      break;
    }
  }

  return { problems, pGap, sGap };
}

let ok = 0;
let maxP = 0;
let maxS = 0;
const failures = [];
for (const c of fixtures.cases) {
  const { problems, pGap, sGap } = checkCase(c);
  if (Number.isFinite(pGap) && pGap > maxP) maxP = pGap;
  if (sGap > maxS) maxS = sGap;
  if (problems.length === 0) ok += 1;
  else failures.push({ id: c.id, problems });
}

const total = fixtures.cases.length;
console.log(`parity: ${ok}/${total} cases OK`);
console.log(`parity: max p_ai gap ${fmt(maxP)}, max signal score gap ${fmt(maxS)} (tolerance ${fmt(TOLERANCE)})`);
for (const f of failures.slice(0, MAX_DETAILS)) {
  console.log(`FAIL ${f.id}`);
  for (const p of f.problems) console.log(`  ${p}`);
}
if (failures.length > MAX_DETAILS) {
  console.log(`... ${failures.length - MAX_DETAILS} more failing cases not shown`);
}
process.exit(failures.length === 0 ? 0 : 1);
