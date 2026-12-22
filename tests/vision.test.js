const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("../web/component/vendor/tf.min.js");
const {EXPRESSION_CONFIG, expressionScores, expressionComponents, boxIoU, searchAreas, faceBox, facePose, formatExpressionScore, elapsedSmoothingAlpha, faceLighting} = require("../web/component/vision.js");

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
  const mini = await load(EXPRESSION_CONFIG.miniFolder);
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
  const original = await load("expression"), mini = await load(EXPRESSION_CONFIG.miniFolder);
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

test("validation-selected ensemble matches explicit crop and flip calculation", async () => {
  const original = await load("expression"), mini = await load(EXPRESSION_CONFIG.miniFolder);
  const gray = tf.randomUniform([1,48,48,1], 0, 255, "float32", 17);
  const selected = expressionScores(tf, original, mini, gray);
  const expected = tf.tidy(() => {
    const resized = tf.image.resizeBilinear(gray, [64,64], false, true).div(127.5).sub(1);
    const crop = gray.slice([0,2,2,0],[1,44,44,1]);
    const adjusted = tf.image.resizeBilinear(crop, [64,64], false, true).div(127.5).sub(1);
    const raw = gray.div(255);
    const avg = (model, x) => model.predict(x).add(model.predict(x.reverse(2))).div(2);
    const p = avg(mini,resized).add(avg(mini,adjusted)).mul(0.45).add(avg(original,raw).mul(0.1));
    return p.div(p.sum(1,true));
  });
  const a = Array.from(await selected.data()), b = Array.from(await expected.data());
  assert.ok(a.every((v,i) => Math.abs(v-b[i])<1e-5));
  tf.dispose([gray, selected, expected]);
  original.dispose(); mini.dispose();
});


test("eye landmarks deskew tilted faces and preserve straightforward crops", () => {
  const area = {x:0,y:0,side:128}, box = {left:20,top:20,size:90};
  assert.deepEqual(facePose({landmarks:[[45,44],[80,44]]}, area, box), {angle:0, expansion:1});
  const angle = Math.atan2(11,35);
  const pose = facePose({landmarks:[[80,55],[45,44]]}, area, box);
  assert.ok(Math.abs(pose.angle-angle)<1e-10);
  assert.equal(pose.expansion,1.2);
  assert.deepEqual(facePose({landmarks:[[45,44],[46,44]]}, area, box), {angle:0,expansion:1});
  assert.deepEqual(facePose({},area,box), {angle:0,expansion:1});
});

test("tiny nonzero scores stay distinguishable from exact zero", () => {
  assert.equal(formatExpressionScore(0),"0.0%");
  assert.equal(formatExpressionScore(0.0001),"<0.1%");
  assert.equal(formatExpressionScore(0.004),"0.4%");
  assert.equal(formatExpressionScore(0.703),"70.3%");
});

test("slower camera inference does not hold stale scores for several seconds", () => {
  assert.ok(Math.abs(elapsedSmoothingAlpha(.35,80)-.35)<1e-12);
  assert.ok(elapsedSmoothingAlpha(.35,500)>.9);
});

test("lighting quality rejects a washed-out face against a bright background", () => {
  const width = 64, height = 48, box = {left:20,top:12,size:24};
  function frame(faceMean, variation, background) {
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let y=0;y<height;y++) for(let x=0;x<width;x++) {
      const inside = x>=box.left && x<box.left+box.size && y>=box.top && y<box.top+box.size;
      const value = inside ? faceMean + (x%2 ? variation : -variation) :
        (x<16 ? background : 90);
      const i=(y*width+x)*4;
      rgba.set([value,value,value,255],i);
    }
    return rgba;
  }
  assert.match(faceLighting(frame(112,17,232),width,height,box), /Backlit/);
  assert.equal(faceLighting(frame(80,30,232),width,height,box), null);
  assert.equal(faceLighting(frame(65,18,100),width,height,box), null);
  assert.equal(faceLighting(frame(160,18,232),width,height,box), null);
  assert.match(faceLighting(frame(100,3,100),width,height,box), /low face contrast/);
  assert.equal(faceLighting(frame(110,30,100),width,height,{left:0,top:0,size:2}), null);
});
