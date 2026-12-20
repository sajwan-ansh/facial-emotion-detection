"use strict";
const $ = selector => document.querySelector(selector);
const video = $("video"), canvas = $("canvas"), ctx = canvas.getContext("2d");
const frame = document.createElement("canvas");
const camera = $("#camera"), statusLine = $("#status");
let settings, classifier, detector, generation = 0, previous = null, busy = false;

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
    // Use the same backend on devices with and without hardware acceleration.
    await tf.setBackend("cpu");
    await tf.ready();
    [classifier, detector] = await Promise.all([
      tf.loadLayersModel("expression/model.json"),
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

function display(scores, waiting = "Waiting for a face") {
  const best = scores ? Math.max(...scores) : 0;
  $("#prediction").textContent = !scores ? waiting :
    best < settings.threshold ? "Uncertain" : settings.labels[scores.indexOf(best)];
  $("#detail").textContent = scores ?
    "Top score " + Math.round(best * 100) + "% · threshold " + Math.round(settings.threshold * 100) + "%" :
    "Scores will appear here.";
  document.querySelectorAll(".row").forEach((row, i) => {
    const percent = Math.round((scores?.[i] || 0) * 100) + "%";
    row.querySelector("b").textContent = scores ? percent : "—";
    row.querySelector(".bar").style.width = percent;
  });
}

function stop() {
  generation++;
  previous = null;
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  camera.querySelector("span").textContent = "Start camera";
  camera.disabled = false;
  $("#source").hidden = $("#credit").hidden = canvas.hidden = true;
  $("#empty").hidden = false;
  $("#prompt").textContent = "Choose a camera or photo";
  canvas.width = frame.width = 1;
  display(null);
  statusLine.textContent = "Camera off.";
  return generation;
}

function capture(source, live) {
  const w = source.videoWidth || source.naturalWidth;
  const h = source.videoHeight || source.naturalHeight;
  const scale = Math.min(1, (live ? 640 : 1200) / Math.max(w, h));
  frame.width = Math.max(1, Math.round(w * scale));
  frame.height = Math.max(1, Math.round(h * scale));
  const context = frame.getContext("2d", {willReadFrequently: true});
  if (live) context.setTransform(-1, 0, 0, 1, frame.width, 0);
  context.drawImage(source, 0, 0, frame.width, frame.height);
}

function square(face) {
  const [x, y] = face.topLeft, [right, bottom] = face.bottomRight;
  const size = Math.min(frame.width, frame.height, Math.round(Math.max(right-x, bottom-y)));
  return {
    left: Math.max(0, Math.min(frame.width-size, Math.round((x+right-size)/2))),
    top: Math.max(0, Math.min(frame.height-size, Math.round((y+bottom-size)/2))),
    size
  };
}

function classify({left, top, size}) {
  return tf.tidy(() => {
    const crop = tf.browser.fromPixels(frame).slice([top, left, 0], [size, size, 3]);
    const gray = tf.image.resizeBilinear(crop, [48, 48], false, true)
      .mul([0.299, 0.587, 0.114]).sum(2).div(255).reshape([1, 48, 48, 1]);
    return classifier.predict(gray);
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
  try {
    capture(source, live);
    const faces = await detector.estimateFaces(frame);
    if (id !== generation) return;
    const box = faces.map(square).sort((a, b) => b.size - a.size)[0];
    let scores;
    if (box?.size > 1) {
      const prediction = classify(box);
      try { scores = Array.from(await prediction.data()); }
      finally { prediction.dispose(); }
      if (id !== generation) return;
      if (live && previous && Math.hypot(box.left - previous.left, box.top - previous.top) < box.size / 2) {
        scores = scores.map((p, i) => settings.alpha * p + (1-settings.alpha) * previous.scores[i]);
      }
      previous = { ...box, scores };
    } else {
      previous = null;
    }
    canvas.width = frame.width;
    canvas.height = frame.height;
    ctx.drawImage(frame, 0, 0);
    if (scores) {
      ctx.strokeStyle = "#52ffce";
      ctx.lineWidth = Math.max(2, frame.width / 180);
      ctx.strokeRect(box.left, box.top, box.size, box.size);
    }
    $("#empty").hidden = true;
    canvas.hidden = $("#source").hidden = false;
    $("#source").textContent = title;
    display(scores, "No face detected");
    statusLine.textContent = !scores ? "Try a closer, front-facing photo with even lighting." :
      faces.length > 1 ? "Multiple faces detected. Scores refer to the largest face, outlined in green." :
      "Scores refer to the face outlined in green.";
    if (live) setTimeout(() => analyze(video, title, id), 65);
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
