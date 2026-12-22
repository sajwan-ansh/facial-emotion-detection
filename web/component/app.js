"use strict";
const $ = selector => document.querySelector(selector);
const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
const frame = document.createElement("canvas");
const camera = $("#camera"), statusLine = $("#status");
const scan = document.createElement("canvas");
scan.width = scan.height = 128;
const scanCtx = scan.getContext("2d", {willReadFrequently: true});
const crop = document.createElement("canvas");
crop.width = crop.height = 128;
const cropCtx = crop.getContext("2d", {willReadFrequently: true});
const quality = document.createElement("canvas");
const qualityCtx = quality.getContext("2d", {willReadFrequently: true});
let settings, classifier, mini, detector, generation = 0, previous = null, busy = false;

function notify(type, data) {
  parent.postMessage({ isStreamlitMessage: true, type: "streamlit:" + type, ...data }, "*");
}

function resize() {
  notify("setFrameHeight", { height: Math.ceil(document.body.getBoundingClientRect().height) + 4 });
}

window.addEventListener("message", event => {
  if (event.source !== parent || event.data?.type !== "streamlit:render") return;
  document.body.classList.toggle("dark", event.data.theme?.base === "dark");
  if (!settings) {
    settings = event.data.args;
    initialize();
  }
  resize();
});
new ResizeObserver(resize).observe(document.body);
notify("componentReady", { apiVersion: 1 });

async function initialize() {
  for (const label of settings.labels) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = '<span></span><div class="track"><div class="bar"></div></div><b>—</b>';
    row.querySelector("span").textContent = label;
    row.querySelector(".bar").style.width = "0";
    $("#scores").append(row);
  }
  try {
    try {
      tf.wasm.setWasmPaths(new URL("vendor/", document.baseURI).href);
      tf.wasm.setThreadsCount(1);
      if (!await tf.setBackend("wasm")) throw new Error("WebAssembly unavailable");
    } catch {
      await tf.setBackend("cpu");
    }
    await tf.ready();
    [classifier, mini, detector] = await Promise.all([
      tf.loadLayersModel("expression/model.json"),
      tf.loadLayersModel(EXPRESSION_CONFIG.miniFolder + "/model.json"),
      blazeface.load({modelUrl: "detector/model.json", maxFaces: 6})
    ]);
    document.querySelectorAll("button").forEach(button => button.disabled = false);
    $("#prompt").textContent = "Choose a camera or photo";
    statusLine.textContent = "For best results, face the camera in even light.";
  } catch (error) {
    console.error(error);
    $("#prompt").textContent = "Models unavailable";
    statusLine.textContent = "Could not load the models. Refresh the page or try a different browser.";
  }
}

function display(scores, waiting = "Waiting for a face", lighting = null) {
  if (scores && (scores.length !== settings.labels.length || scores.some(p => !Number.isFinite(p) || p < 0))) {
    throw new Error("Invalid model probabilities");
  }
  const best = scores ? Math.max(...scores) : 0;
  $("#prediction").textContent = lighting ? "Improve lighting" : !scores ? waiting :
    best < EXPRESSION_CONFIG.threshold ? "Uncertain" : settings.labels[scores.indexOf(best)];
  $("#detail").textContent = lighting ? "Prediction paused until facial details are clearer." : scores ?
    (best < EXPRESSION_CONFIG.threshold ? "Closest match: " + settings.labels[scores.indexOf(best)] + " · " : "Top score ") +
      (best * 100).toFixed(1) + "%" :
    "Scores will appear here.";
  document.querySelectorAll(".row").forEach((row, i) => {
    const score = scores?.[i] || 0;
    row.querySelector("b").textContent = scores ? formatExpressionScore(score) : "—";
    row.querySelector(".bar").style.width = (score * 100) + "%";
  });
}

function stop() {
  generation++;
  previous = null;
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  video.hidden = true;
  camera.querySelector("span").textContent = "Start camera";
  camera.disabled = false;
  $("#source").hidden = $("#credit").hidden = canvas.hidden = true;
  $("#empty").hidden = false;
  $("#prompt").textContent = "Choose a camera or photo";
  canvas.width = frame.width = 1;
  qualityCtx.clearRect(0, 0, quality.width, quality.height);
  cropCtx.clearRect(0, 0, 128, 128);
  scanCtx.clearRect(0, 0, 128, 128);
  display(null);
  statusLine.textContent = "Camera off.";
  return generation;
}

function capture(source, live) {
  const w = source.videoWidth || source.naturalWidth;
  const h = source.videoHeight || source.naturalHeight;
  const scale = Math.min(1, (live ? 640 : 1200) / Math.max(w, h));
  const width = Math.max(1, Math.round(w * scale));
  const height = Math.max(1, Math.round(h * scale));
  if (width !== frame.width) frame.width = width;
  if (height !== frame.height) frame.height = height;
  const context = frame.getContext("2d", {willReadFrequently: true});
  context.setTransform(live ? -1 : 1, 0, 0, 1, live ? frame.width : 0, 0);
  context.clearRect(0, 0, frame.width, frame.height);
  context.drawImage(source, 0, 0, frame.width, frame.height);
}

async function detect(live, id) {
  const {width, height} = frame;
  for (const area of searchAreas(width, height, live)) {
    const scale = 128 / area.side;
    scanCtx.fillStyle = "#808080";
    scanCtx.fillRect(0, 0, 128, 128);
    scanCtx.imageSmoothingQuality = "high";
    scanCtx.drawImage(frame, -area.x*scale, -area.y*scale, width*scale, height*scale);
    const faces = await detector.estimateFaces(scan);
    if (id !== generation) return [];
    const boxes = faces.flatMap(face => {
      const box = faceBox(face, area, width, height);
      return box ? [{...box, ...facePose(face, area, box)}] : [];
    });
    if (boxes.length) return boxes.sort((a, b) => b.size - a.size);
  }
  return [];
}

function checkLighting(box) {
  const scale = Math.min(1, 128 / Math.max(frame.width, frame.height));
  const width = Math.max(1, Math.round(frame.width * scale));
  const height = Math.max(1, Math.round(frame.height * scale));
  if (quality.width !== width) quality.width = width;
  if (quality.height !== height) quality.height = height;
  qualityCtx.drawImage(frame, 0, 0, width, height);
  return faceLighting(qualityCtx.getImageData(0, 0, width, height).data, width, height,
    {left: box.left * scale, top: box.top * scale, size: box.size * scale});
}

function classify({left, top, size, angle = 0, expansion = 1}) {
  return tf.tidy(() => {
    cropCtx.save();
    try {
      cropCtx.fillStyle = "#808080";
      cropCtx.fillRect(0, 0, 128, 128);
      cropCtx.imageSmoothingQuality = "high";
      if (angle === 0 && expansion === 1) {
        cropCtx.drawImage(frame, left, top, size, size, 0, 0, 128, 128);
      } else {
        const scale = 128 / (size * expansion);
        cropCtx.translate(64, 64);
        cropCtx.scale(scale, scale);
        cropCtx.rotate(-angle);
        cropCtx.translate(-(left + size/2), -(top + size/2));
        cropCtx.drawImage(frame, 0, 0);
      }
    } finally {
      cropCtx.restore();
    }
    const gray = tf.browser.fromPixels(crop).mul([0.299, 0.587, 0.114])
      .sum(2).reshape([1, 128, 128, 1]);
    return expressionScores(tf, classifier, mini, gray);
  });
}

async function analyze(source, title, id) {
  const live = source === video;
  if (id !== generation) return;
  if (busy) {
    setTimeout(() => analyze(source, title, id), 60);
    return;
  }
  busy = true;
  const started = performance.now();
  try {
    capture(source, live);
    const faces = await detect(live, id);
    if (id !== generation) return;
    const box = faces[0];
    let scores;
    const lighting = box?.size > 1 ? checkLighting(box) : null;
    if (box?.size > 1 && !lighting) {
      const prediction = classify(box);
      try { scores = Array.from(await prediction.data()); }
      finally { prediction.dispose(); }
      if (id !== generation) return;
      if (live && previous && boxIoU(box, previous) >= 0.3 &&
          Math.abs(box.angle - previous.angle) < Math.PI/18) {
        const alpha = elapsedSmoothingAlpha(settings.alpha, started - previous.time);
        scores = scores.map((p, i) => alpha * p + (1-alpha) * previous.scores[i]);
      }
      previous = { ...box, scores, time: started };
    } else {
      previous = null;
    }
    if (canvas.width !== frame.width) canvas.width = frame.width;
    if (canvas.height !== frame.height) canvas.height = frame.height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!live) ctx.drawImage(frame, 0, 0);
    if (scores || lighting) {
      ctx.strokeStyle = lighting ? "#f8b84e" : "#52ffce";
      ctx.lineWidth = Math.max(2, frame.width / 180);
      ctx.strokeRect(box.left, box.top, box.size, box.size);
    }
    $("#empty").hidden = true;
    canvas.hidden = $("#source").hidden = false;
    $("#source").textContent = title;
    display(scores, "No face detected", lighting);
    statusLine.textContent = lighting || (!scores ? "Try a closer, front-facing photo with even lighting." :
      faces.length > 1 ? "Multiple faces detected. Scores refer to the largest face, outlined in green." :
      "Scores refer to the face outlined in green.");
    if (live) setTimeout(() => analyze(video, title, id), Math.max(12, 80 - (performance.now()-started)));
  } catch (error) {
    if (id === generation) {
      console.error(error);
      stop();
      statusLine.textContent = "Could not process the image. Try another photo or browser.";
    }
  } finally { busy = false; }
}

camera.onclick = async () => {
  if (video.srcObject) return stop();
  const id = stop();
  camera.disabled = true;
  statusLine.textContent = "Allow camera access in your browser to begin.";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: {ideal: 640} }, audio: false
    });
    if (id !== generation) return stream.getTracks().forEach(track => track.stop());
    video.srcObject = stream;
    stream.getVideoTracks()[0].onended = () => { if (id === generation) stop(); };
    await video.play();
    if (id !== generation) return;
    video.hidden = false;
    $("#empty").hidden = true;
    camera.disabled = false;
    camera.querySelector("span").textContent = "Stop camera";
    statusLine.textContent = "Finding a face…";
    analyze(video, "Live camera", id);
  } catch (error) {
    if (id !== generation) return;
    stop();
    statusLine.textContent = "Camera unavailable. Check browser permissions or open a photo instead.";
  }
};

async function photo(file) {
  const id = stop();
  if (file && (file.size > 12 * 1024 * 1024 || !/^image\/(jpeg|png|webp)$/.test(file.type))) {
    statusLine.textContent = "Choose a JPEG, PNG or WebP image up to 12 MB.";
    return;
  }
  const url = file ? URL.createObjectURL(file) : "astronaut.png";
  const image = new Image();
  statusLine.textContent = "Finding a face…";
  try {
    image.src = url;
    await image.decode();
    if (id !== generation) return;
    $("#credit").hidden = Boolean(file);
    await analyze(image, file ? "Photo" : "Sample", id);
  } catch {
    if (id === generation) statusLine.textContent = "Unable to read this photo. Please try another.";
  } finally { if (file) URL.revokeObjectURL(url); }
}

$("#sample").onclick = () => photo(null);
$("#upload").onclick = () => $("#file").click();
$("#file").onchange = event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) photo(file);
};
window.addEventListener("pagehide", stop);
document.addEventListener("visibilitychange", () => {
  if (document.hidden && (video.srcObject || camera.disabled && classifier)) stop();
});
