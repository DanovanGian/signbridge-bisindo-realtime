import { HandLandmarker, FilesetResolver, DrawingUtils } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const video = document.getElementById("video");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const letterEl = document.getElementById("letter");
const infoEl = document.getElementById("info");
const drawing = new DrawingUtils(ctx);

const SEND_EVERY = 120; // ms
const THRESH = 0.35;
let landmarker, busy = false, lastSend = 0;

async function init() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 2,
  });
  video.srcObject = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480 },
  });
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  infoEl.textContent = "Siap. Peragakan huruf di depan kamera.";
  requestAnimationFrame(loop);
}

async function send(landmarks) {
  if (!landmarks.length) {
    letterEl.textContent = "-";
    infoEl.textContent = "Tangan tidak terdeteksi";
    return;
  }
  busy = true;
  try {
    const hands = landmarks.slice(0, 2).map(h => h.map(p => [p.x, p.y]));
    const r = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hands }),
    });
    const d = await r.json();
    if (d.label && d.confidence >= THRESH) {
      letterEl.textContent = d.label;
      infoEl.textContent = "Keyakinan " + d.confidence.toFixed(2);
    } else {
      letterEl.textContent = "?";
      infoEl.textContent = "Tidak yakin";
    }
  } catch (e) {
    infoEl.textContent = "Gagal terhubung ke server";
  } finally {
    busy = false;
  }
}

function loop() {
  if (video.readyState >= 2) {
    const now = performance.now();
    const res = landmarker.detectForVideo(video, now);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const lm of res.landmarks) {
      drawing.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS,
        { color: "#22c55e", lineWidth: 3 });
      drawing.drawLandmarks(lm, { color: "#ef4444", radius: 3 });
    }
    if (!busy && now - lastSend > SEND_EVERY) {
      lastSend = now;
      send(res.landmarks);
    }
  }
  requestAnimationFrame(loop);
}

init().catch(e => { infoEl.textContent = "Error: " + e.message; });
