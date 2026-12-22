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


// BlazeFace's first two landmarks are the eyes. Map them back to the input
// frame before estimating in-plane roll; sort by x for mirrored camera frames.
function facePose(face, area, box) {
  const straight = {angle: 0, expansion: 1};
  if (!Array.isArray(face.landmarks) || face.landmarks.length < 2) return straight;
  const eyes = face.landmarks.slice(0, 2);
  if (eyes.some(e => !Array.isArray(e) || e.length < 2 || !e.slice(0, 2).every(Number.isFinite))) return straight;
  const scale = area.side / 128;
  const [left, right] = eyes.map(([x,y]) => [area.x+x*scale, area.y+y*scale])
    .sort((a,b) => a[0]-b[0]);
  const dx = right[0]-left[0], dy = right[1]-left[1];
  const distance = Math.hypot(dx,dy);
  // Reject unreliable or implausible landmark pairs; retain the original crop.
  if (distance < 0.15*box.size || distance > 0.85*box.size || dx <= 0) return straight;
  const angle = Math.atan2(dy,dx), magnitude = Math.abs(angle);
  if (magnitude < Math.PI/36 || magnitude > Math.PI/4) return straight;
  // Near-frontal faces keep their original crop. Rotated faces get up to 20%
  // extra margin so deskewing doesn't cut off eyebrows, cheeks or jaw.
  return {angle, expansion: 1 + Math.min(0.2, (magnitude-Math.PI/36)/(Math.PI/18)*0.2)};
}

function formatExpressionScore(score) {
  const percent = score * 100;
  if (percent > 0 && percent < 0.1) return "<0.1%";
  return percent.toFixed(1) + "%";
}

// Maintain the 80 ms reference smoothing rate even on slower devices.
function elapsedSmoothingAlpha(alpha, elapsedMs) {
  return 1 - Math.pow(1-alpha, Math.max(1, elapsedMs/80));
}

// Input-quality heuristic, not a classifier or a skin-tone test. Compare a
// face's local contrast against the bright surroundings; ignore the outer
// face border, which can contain hair, clothing, or a display overlay.
function faceLighting(rgba, width, height, box) {
  let count = 0, sum = 0, squares = 0, background = 0, bright = 0;
  const margin = box.size * 0.1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const value = rgba[i] * 0.299 + rgba[i+1] * 0.587 + rgba[i+2] * 0.114;
      if (x >= box.left + margin && x < box.left + box.size - margin &&
          y >= box.top + margin && y < box.top + box.size - margin) {
        count++; sum += value; squares += value * value;
      } else if (x < box.left || x >= box.left + box.size ||
                 y < box.top || y >= box.top + box.size) {
        background++;
        if (value >= 220) bright++;
      }
    }
  }
  if (count < 16) return null;
  const mean = sum / count;
  const contrast = Math.sqrt(Math.max(0, squares / count - mean * mean));
  if (contrast < 22 && background && bright / background >= 0.1 && 220 - mean > 75) {
    return "Backlit face — turn toward the light or move away from the bright background.";
  }
  if (contrast < 10) return "Very low face contrast — use even lighting and clean the camera lens.";
  return null;
}

if (typeof module !== "undefined") module.exports = {EXPRESSION_CONFIG, expressionScores, expressionComponents, boxIoU, searchAreas, faceBox, facePose, formatExpressionScore, elapsedSmoothingAlpha, faceLighting};
