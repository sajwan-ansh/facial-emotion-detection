// FER-2013 validation-selected inference parameters. Keep these shared by UI and benchmark.
const EXPRESSION_CONFIG = Object.freeze({
  miniFolder: "mini",
  cropFraction: 0.04,
  cropWeight: 0.5,
  customWeight: 0.1,
  flipCustom: true,
  temperature: 1.0,
  threshold: 0.44
});

function flipAverage(tf, model, input) {
  const batch = input.shape[0];
  const predictions = model.predict(tf.concat([input, input.reverse(2)], 0));
  const original = predictions.slice([0, 0], [batch, 7]);
  const mirrored = predictions.slice([batch, 0], [batch, 7]);
  return {original, average: original.add(mirrored).mul(0.5)};
}

// Both checkpoints use FER-2013 labels but different input sizes and ranges.
function expressionComponents(tf, original, mini, gray, config = EXPRESSION_CONFIG) {
  return tf.tidy(() => {
    const resize = (image, size) => tf.image.resizeBilinear(image, [size, size], false, true);
    const small = resize(gray, 48).div(255);
    const large = resize(gray, 64).div(127.5).sub(1);
    const baseMini = flipAverage(tf, mini, large).average;
    const custom = config.flipCustom ? flipAverage(tf, original, small) :
      {original: original.predict(small)};
    let miniScores = baseMini;
    if (config.cropWeight > 0) {
      const margin = Math.round(Math.min(gray.shape[1], gray.shape[2]) * config.cropFraction);
      if (margin > 0) {
        const crop = gray.slice([0, margin, margin, 0],
          [gray.shape[0], gray.shape[1]-2*margin, gray.shape[2]-2*margin, gray.shape[3]]);
        const cropped = flipAverage(tf, mini, resize(crop, 64).div(127.5).sub(1)).average;
        miniScores = baseMini.mul(1-config.cropWeight).add(cropped.mul(config.cropWeight));
      }
    }
    const combined = miniScores.mul(1-config.customWeight)
      .add((custom.average || custom.original).mul(config.customWeight));
    // Temperature scaling changes score calibration, not the highest-scoring class.
    const scaled = config.temperature === 1 ? combined :
      tf.pow(combined.clipByValue(1e-9, 1), 1/config.temperature);
    return {original: custom.original, mini: baseMini, combined: scaled.div(scaled.sum(1, true))};
  });
}

function expressionScores(tf, original, mini, gray) {
  return tf.tidy(() => expressionComponents(tf, original, mini, gray).combined);
}

function boxIoU(a, b) {
  const width = Math.max(0, Math.min(a.left + a.size, b.left + b.size) - Math.max(a.left, b.left));
  const height = Math.max(0, Math.min(a.top + a.size, b.top + b.size) - Math.max(a.top, b.top));
  const intersection = width * height;
  const union = a.size ** 2 + b.size ** 2 - intersection;
  return union > 0 ? intersection / union : 0;
}

// Search the full image without stretching it. A second pass helps small faces.
function searchAreas(width, height, live) {
  const side = Math.max(width, height);
  const zoom = Math.min(width, height, Math.round(side * 0.5));
  const areas = [{x: (width-side)/2, y: (height-side)/2, side},
                 {x: (width-zoom)/2, y: (height-zoom)/2, side: zoom}];
  if (!live) {
    for (const x of [0, width - zoom]) {
      for (const y of [0, height - zoom]) areas.push({x, y, side: zoom});
    }
  }
  return areas;
}

function faceBox(face, area, width, height) {
  const [left, top] = face.topLeft, [right, bottom] = face.bottomRight;
  const scale = area.side / 128;
  const cx = area.x + (left+right) * scale / 2;
  const cy = area.y + (top+bottom) * scale / 2;
  const size = Math.min(width, height, Math.round(Math.max(right-left, bottom-top) * scale));
  if (cx < 0 || cx >= width || cy < 0 || cy >= height || size < 16) return null;
  return {
    left: Math.max(0, Math.min(width-size, Math.round(cx-size/2))),
    top: Math.max(0, Math.min(height-size, Math.round(cy-size/2))),
    size
  };
}

if (typeof module !== "undefined") module.exports = {EXPRESSION_CONFIG, expressionScores, expressionComponents, boxIoU, searchAreas, faceBox};
