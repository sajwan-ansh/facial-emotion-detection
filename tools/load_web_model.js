// Load the exact same weight files used by the browser, in Node without extra packages.
const fs = require("node:fs");
const path = require("node:path");

function loadWebModel(tf, directory) {
  const manifest = JSON.parse(fs.readFileSync(path.join(directory, "model.json"), "utf8"));
  const specs = [];
  const buffers = [];
  for (const group of manifest.weightsManifest) {
    specs.push(...group.weights);
    for (const file of group.paths) buffers.push(fs.readFileSync(path.join(directory, file)));
  }
  return tf.loadLayersModel(tf.io.fromMemory({
    modelTopology: manifest.modelTopology,
    weightSpecs: specs,
    weightData: Uint8Array.from(Buffer.concat(buffers)).buffer
  }));
}

module.exports = {loadWebModel};
