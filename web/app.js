import { HandLandmarker, FilesetResolver, DrawingUtils } from
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const $ = (id) => document.getElementById(id);
const video = $("video"), canvas = $("overlay"), ctx = canvas.getContext("2d");
const drawing = new DrawingUtils(ctx);

const SEND_EVERY = 120;      // ms
const THRESH = 0.35;         // keyakinan minimum
const HOLD_MS = 1000;        // lama menahan huruf
const NOHAND_SPACE_MS = 2500;
const KEY = "signbridge_words";

let landmarker, busy = false, lastSend = 0;
let candidate = null, since = 0, locked = false, lastHand = performance.now();
let current = "";
let words = [];
let freq = {};

try { freq = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { freq = {}; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(freq)); } catch (e) {} }

// ---------- penyusun kata ----------
function commitWord() {
  if (!current) return;
  words.push(current);
  freq[current] = (freq[current] || 0) + 1;
  current = "";
  save(); render();
}
function backspace() {
  if (current) current = current.slice(0, -1);
  else if (words.length) {
    const w = words.pop();
    freq[w] = (freq[w] || 1) - 1;
    if (freq[w] <= 0) delete freq[w];
    current = w.slice(0, -1);
    save();
  }
  render();
}
function clearAll() { current = ""; words = []; render(); }
const sentence = () => (words.join(" ") + (current ? (words.length ? " " : "") + current : "")).trim();

function render() {
  const el = $("composed");
  el.textContent = sentence();
  const cur = document.createElement("span");
  cur.className = "cursor"; cur.textContent = "|";
  el.appendChild(cur);

  const entries = Object.entries(freq).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const ul = $("summary"); ul.innerHTML = "";
  for (const [w, n] of entries) {
    const li = document.createElement("li");
    const a = document.createElement("span"); a.textContent = w;
    const b = document.createElement("span"); b.textContent = "× " + n;
    li.append(a, b); ul.appendChild(li);
  }
  const total = entries.reduce((s, [, n]) => s + n, 0);
  $("stats").textContent = entries.length ? `(${entries.length} unik, ${total} total)` : "(belum ada kata)";
}

function setProgress(p) { $("progress").style.width = (p * 100) + "%"; }

function onLetter(label, now) {
  lastHand = now;
  if (label !== candidate) { candidate = label; since = now; locked = false; }
  if (locked) { setProgress(1); return; }
  const p = Math.min((now - since) / HOLD_MS, 1);
  setProgress(p);
  if (p >= 1) { current += label; locked = true; render(); }
}
function onUnsure(now) { lastHand = now; if (!locked) setProgress(0); }
function onNoHand(now) {
  candidate = null; locked = false; setProgress(0);
  if ($("autoSpace").checked && current && now - lastHand > NOHAND_SPACE_MS) commitWord();
}

// ---------- tombol ----------
$("btnSpace").onclick = commitWord;
$("btnBack").onclick = backspace;
$("btnClear").onclick = clearAll;
$("btnSpeak").onclick = () => {
  const t = sentence(); if (!t) return;
  const u = new SpeechSynthesisUtterance(t); u.lang = "id-ID";
  speechSynthesis.cancel(); speechSynthesis.speak(u);
};
$("btnCopy").onclick = () => { const t = sentence(); if (t) navigator.clipboard.writeText(t); };
$("btnReset").onclick = () => { if (confirm("Hapus semua rangkuman kata?")) { freq = {}; save(); render(); } };
$("btnDownload").onclick = () => {
  const lines = Object.entries(freq).sort((a, b) => b[1] - a[1]).map(([w, n]) => `${w}\t${n}`);
  const blob = new Blob(["kata\tjumlah\n" + lines.join("\n")], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "rangkuman_kata.txt"; a.click();
};
document.addEventListener("keydown", (e) => {
  if (e.code === "Space") { e.preventDefault(); commitWord(); }
  if (e.code === "Backspace") { e.preventDefault(); backspace(); }
});

// ---------- kamera + prediksi ----------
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
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  $("info").textContent = "Siap. Tahan satu huruf selama 1 detik untuk memasukkannya.";
  render();
  requestAnimationFrame(loop);
}

async function send(landmarks, now) {
  if (!landmarks.length) {
    $("letter").textContent = "-";
    $("info").textContent = "Tangan tidak terdeteksi";
    onNoHand(now);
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
    const t = performance.now();
    if (d.label && d.confidence >= THRESH) {
      $("letter").textContent = d.label;
      $("info").textContent = "Keyakinan " + d.confidence.toFixed(2);
      onLetter(d.label, t);
    } else {
      $("letter").textContent = "?";
      $("info").textContent = "Tidak yakin";
      onUnsure(t);
    }
  } catch (e) {
    $("info").textContent = "Gagal terhubung ke server";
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
      drawing.drawConnectors(lm, HandLandmarker.HAND_CONNECTIONS, { color: "#22c55e", lineWidth: 3 });
      drawing.drawLandmarks(lm, { color: "#ef4444", radius: 3 });
    }
    if (!busy && now - lastSend > SEND_EVERY) {
      lastSend = now;
      send(res.landmarks, now);
    }
  }
  requestAnimationFrame(loop);
}

init().catch(e => { $("info").textContent = "Error: " + e.message; });
