// Measure the checked-in (or re-exported) browser models on cropped FER-2013 images.
const fs = require("node:fs");
const crypto = require("node:crypto");
const path = require("node:path");
const readline = require("node:readline");
const tf = require("../web/component/vendor/tf.min.js");
const {expressionComponents, EXPRESSION_CONFIG} = require("../web/component/vision.js");
const {loadWebModel} = require("./load_web_model");

const labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"];

function stats() {
  return {count: 0, correct: 0, accepted: 0, acceptedCorrect: 0, logLoss: 0,
    confusion: Array.from({length: 7}, () => Array(7).fill(0))};
}

function accumulate(result, scores, truth, threshold) {
  if (scores.length !== 7 || scores.some(p => !Number.isFinite(p) || p < 0)) {
    throw new Error("Invalid model scores");
  }
  const best = Math.max(...scores), prediction = scores.indexOf(best);
  result.count++;
  result.correct += Number(prediction === truth);
  result.confusion[truth][prediction]++;
  result.logLoss -= Math.log(Math.max(scores[truth], 1e-12));
  if (best >= threshold) {
    result.accepted++;
    result.acceptedCorrect += Number(prediction === truth);
  }
}

function summarize(s) {
  if (!s.count) throw new Error("Selected FER-2013 split is empty");
  const f1 = s.confusion.map((row, i) => {
    const tp = row[i], actual = row.reduce((a,b) => a+b, 0);
    const predicted = s.confusion.reduce((a,r) => a+r[i], 0);
    return actual + predicted ? 2*tp/(actual+predicted) : 0;
  });
  return {
    images: s.count, top1Accuracy: s.correct/s.count,
    macroF1: f1.reduce((a,b) => a+b, 0)/7,
    uncertainRate: 1-s.accepted/s.count,
    acceptedAccuracy: s.accepted ? s.acceptedCorrect/s.accepted : null,
    logLoss: s.logLoss/s.count, confusionMatrix: s.confusion
  };
}

// FER-2013 contains simple comma-separated fields, with an optional quoted pixels field.
function parseRow(line, columns) {
  const fields = line.split(",").map(value => value.trim().replace(/^"(.*)"$/, "$1"));
  const usage = fields[columns.Usage];
  const emotion = Number(fields[columns.emotion]);
  const pixels = fields[columns.pixels]?.split(/\s+/).map(Number);
  if (!fields[columns.emotion] || !Number.isInteger(emotion) || emotion < 0 || emotion > 6 ||
      !pixels || pixels.length !== 2304 || pixels.some(p => !Number.isFinite(p) || p < 0 || p > 255)) {
    throw new Error("Malformed FER-2013 row");
  }
  return {usage, emotion, pixels};
}

async function sha256(file) {
  const hash = crypto.createHash("sha256");
  for await (const chunk of fs.createReadStream(file)) hash.update(chunk);
  return hash.digest("hex");
}

async function benchmark(csvPath, split = "PublicTest", threshold = EXPRESSION_CONFIG.threshold) {
  if (!["PublicTest", "PrivateTest"].includes(split)) throw new Error("Use PublicTest or PrivateTest");
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) throw new Error("Threshold must be in [0, 1]");
  const component = path.join(__dirname, "../web/component");
  let original, mini;
  const results = {original: stats(), mini: stats(), combined: stats()};
  const batch = [];
  async function flush() {
    if (!batch.length) return;
    const gray = tf.tensor4d(batch.map(r => r.pixels).flat(), [batch.length, 48, 48, 1]);
    let predictions;
    try {
      predictions = expressionComponents(tf, original, mini, gray);
      for (const name of Object.keys(results)) {
        const scores = await predictions[name].array();
        for (let i = 0; i < batch.length; i++) accumulate(results[name], scores[i], batch[i].emotion, threshold);
      }
    } finally {
      gray.dispose();
      if (predictions) tf.dispose(predictions);
      batch.length = 0;
    }
  }
  try {
    original = await loadWebModel(tf, path.join(component, "expression"));
    mini = await loadWebModel(tf, path.join(component, EXPRESSION_CONFIG.miniFolder));
    const lines = readline.createInterface({input: fs.createReadStream(csvPath), crlfDelay: Infinity});
    let columns;
    for await (const line of lines) {
      if (!columns) {
        const header = line.replace(/^\uFEFF/, "").split(",").map(s => s.trim().replace(/^"(.*)"$/, "$1"));
        columns = Object.fromEntries(["emotion", "pixels", "Usage"].map(k => [k, header.indexOf(k)]));
        if (Object.values(columns).some(i => i < 0)) throw new Error("Missing FER-2013 CSV column");
        continue;
      }
      if (!line.trim()) continue;
      const row = parseRow(line, columns);
      if (row.usage !== split) continue;
      batch.push(row);
      if (batch.length === 32) await flush();
    }
    await flush();
    const artifactHashes = {};
    for (const folder of ["expression", EXPRESSION_CONFIG.miniFolder]) {
      for (const file of ["model.json", "weights.bin"]) {
        artifactHashes[`${folder}/${file}`] = await sha256(path.join(component, folder, file));
      }
    }
    return {split, threshold, labels, expressionConfig: EXPRESSION_CONFIG, datasetSha256: await sha256(csvPath), artifactSha256: artifactHashes,
      models: Object.fromEntries(Object.entries(results).map(([k,s]) => [k,summarize(s)]))};
  } finally {
    original?.dispose();
    mini?.dispose();
  }
}

if (require.main === module) {
  benchmark(process.argv[2] || "data/fer2013.csv", process.argv[3] || "PublicTest",
    process.argv[4] === undefined ? EXPRESSION_CONFIG.threshold : Number(process.argv[4]))
    .then(result => console.log(JSON.stringify(result, null, 2)))
    .catch(error => { console.error(error.message); process.exitCode = 1; });
}

module.exports = {benchmark, parseRow, accumulate, summarize, stats};
