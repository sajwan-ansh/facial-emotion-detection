const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("../web/component/vendor/tf.min.js");
const {expressionScores, searchAreas, faceBox} = require("../web/component/vision.js");

function load(folder) {
  const dir = path.join(__dirname, "../web/component", folder);
  const model = JSON.parse(fs.readFileSync(path.join(dir, "model.json")));
  const [manifest] = model.weightsManifest;
  const weights = fs.readFileSync(path.join(dir, manifest.paths[0]));
  return tf.loadLayersModel(tf.io.fromMemory({
    modelTopology: model.modelTopology,
    weightSpecs: manifest.weights,
    weightData: Uint8Array.from(weights).buffer
  }));
}

test("letterboxing and zoom map back to the same frame coordinates", () => {
  const [full, zoom] = searchAreas(640, 360, true);
  const center = {left: 280, top: 140, size: 80};
  assert.deepEqual(faceBox({topLeft: [56, 56], bottomRight: [72, 72]}, full, 640, 360), center);
  assert.deepEqual(faceBox({topLeft: [48, 48], bottomRight: [80, 80]}, zoom, 640, 360), center);
  assert.equal(faceBox({topLeft: [40, 2], bottomRight: [56, 12]}, full, 640, 360), null);
});

test("portrait crops stay inside the image at the edges", () => {
  const [full] = searchAreas(360, 640, false);
  const box = faceBox({topLeft: [90, 114], bottomRight: [108, 132]}, full, 360, 640);
  assert.equal(box.left + box.size, 360);
  assert.equal(box.top + box.size, 640);
});

test("both exported models produce seven finite scores without leaking tensors", async () => {
  const original = await load("expression");
  const mini = await load("mini");
  const gray = tf.randomUniform([1, 128, 128, 1], 0, 255, "float32", 42);
  const count = tf.memory().numTensors;
  const scores = expressionScores(tf, original, mini, gray);
  const values = await scores.data();
  assert.deepEqual(scores.shape, [1, 7]);
  assert.ok(values.every(x => Number.isFinite(x) && x >= 0));
  assert.ok(Math.abs(values.reduce((a,b) => a+b, 0) - 1) < 1e-5);
  scores.dispose();
  assert.equal(tf.memory().numTensors, count);
  gray.dispose();
  original.dispose();
  mini.dispose();
});
