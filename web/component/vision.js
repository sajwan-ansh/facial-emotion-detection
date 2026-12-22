// Both checkpoints use FER-2013 label order, but different input sizes and ranges.
function expressionComponents(tf, original, mini, gray) {
  return tf.tidy(() => {
    const input = size => tf.image.resizeBilinear(gray, [size, size], false, true);
    const small = input(48).div(255);
    const large = input(64).div(127.5).sub(1);
    const both = tf.concat([large, large.reverse(2)], 0);
    const scores = mini.predict(both);
    const batch = gray.shape[0];
    const average = scores.slice([0, 0], [batch, 7]).add(scores.slice([batch, 0], [batch, 7])).mul(0.5);
    const custom = original.predict(small);
    return {original: custom, mini: average, combined: average.mul(0.9).add(custom.mul(0.1))};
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

if (typeof module !== "undefined") module.exports = {expressionScores, expressionComponents, boxIoU, searchAreas, faceBox};
