// Invoked by export_parity.py with an actual freshly saved checkpoint.
const fs = require("node:fs");
const tf = require("../web/component/vendor/tf.min.js");
const {loadWebModel} = require("../tools/load_web_model");

(async () => {
  const model = await loadWebModel(tf, process.argv[2]);
  const raw = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
  const input = tf.tensor4d(raw.values, raw.shape);
  const scores = model.predict(input);
  try {
    process.stdout.write(JSON.stringify(await scores.array()));
  } finally {
    tf.dispose([input, scores]);
    model.dispose();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
