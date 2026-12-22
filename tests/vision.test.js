const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("../web/component/vendor/tf.min.js");
const {expressionScores, expressionComponents, boxIoU, searchAreas, faceBox} = require("../web/component/vision.js");

const {loadWebModel} = require("../tools/load_web_model");
const {benchmark} = require("../tools/benchmark_web");
const os = require("node:os");

function load(folder) {
  return loadWebModel(tf, path.join(__dirname, "../web/component", folder));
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


test("box IoU requires real overlap and rejects a large size change", () => {
  assert.equal(boxIoU({left:0, top:0, size:100}, {left:0, top:0, size:100}), 1);
  assert.equal(boxIoU({left:0, top:0, size:100}, {left:101, top:0, size:100}), 0);
  assert.equal(boxIoU({left:0, top:0, size:100}, {left:0, top:0, size:10}), 0.01);
});

test("batch inference matches individual browser predictions", async () => {
  const original = await load("expression"), mini = await load("mini");
  const gray = tf.randomUniform([2, 48, 48, 1], 0, 255, "float32", 2);
  const count = tf.memory().numTensors;
  const components = expressionComponents(tf, original, mini, gray);
  const batch = await components.combined.array();
  for (let i=0; i<2; i++) {
    const single = tf.tidy(() => expressionScores(tf, original, mini, gray.slice([i,0,0,0], [1,48,48,1])));
    const scores = Array.from(await single.data());
    assert.ok(scores.every((v,j) => Math.abs(v - batch[i][j]) < 1e-5));
    single.dispose();
  }
  tf.dispose(components);
  assert.equal(tf.memory().numTensors, count);
  gray.dispose(); original.dispose(); mini.dispose();
});

test("benchmark uses only the requested split and reports all three models", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "fer-bench-"));
  try {
    const csv = path.join(dir, "fer.csv"), pixels = "128 ".repeat(2304).trim();
    fs.writeFileSync(csv, `emotion,pixels,Usage\n0,${pixels},Training\n1,"${pixels}",PublicTest\n2,${pixels},PrivateTest\n`);
    const result = await benchmark(csv, "PublicTest", 0.45);
    assert.deepEqual(Object.keys(result.models), ["original", "mini", "combined"]);
    for (const metrics of Object.values(result.models)) {
      assert.equal(metrics.images, 1);
      assert.ok(Number.isFinite(metrics.logLoss));
      assert.equal(metrics.confusionMatrix[1].reduce((a,b) => a+b,0), 1);
    }
  } finally { fs.rmSync(dir, {recursive:true, force:true}); }
});
