/**
 * CNN lab — RGB convolution playground + tiny CNN (TensorFlow.js).
 */

const G = 16;
const SIDE = 28;
const C = 3;
const LOSS_W = 720;
const LOSS_H = 180;

/** @type {Float32Array} NHWC: (r*G+c)*3 + ch */
let playgroundIn = new Float32Array(G * G * C);

/** @type {tf.LayersModel | null} */
let currentModel = null;
let lossHistory = [];
let stopRequested = false;

const KERNEL_FLAT = {
  sobel_x: [-1, 0, 1, -2, 0, 2, -1, 0, 1],
  sobel_y: [-1, -2, -1, 0, 0, 0, 1, 2, 1],
  laplace: [0, 1, 0, 1, -4, 1, 0, 1, 0],
  blur: [1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9],
  sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
  identity: [0, 0, 0, 0, 1, 0, 0, 0, 0],
};

function lrFromSlide(v) {
  const t = (v - 1) / 59;
  return 0.00035 * Math.pow(40, t);
}

/** Synthetic RGB: label 0 horizontal warm bias, 1 vertical cool bias */
function synthRgb28(label) {
  const out = new Float32Array(SIDE * SIDE * C);
  for (let r = 0; r < SIDE; r++) {
    for (let c = 0; c < SIDE; c++) {
      const i = (r * SIDE + c) * C;
      const n = Math.random() * 0.09;
      if (label === 0) {
        const h = Math.pow(Math.abs(Math.sin(r * 0.52)), 1.22);
        const vweak = Math.pow(Math.abs(Math.sin(c * 0.52)), 1.05) * 0.2;
        out[i + 0] = Math.min(1, n + 0.55 * h + 0.1 * Math.sin((c + r) * 0.14));
        out[i + 1] = Math.min(1, n + 0.4 * h + 0.08 * Math.cos(r * 0.38) + vweak * 0.15);
        out[i + 2] = Math.min(1, n + 0.28 * h + vweak * 0.45 + 0.06);
      } else {
        const v = Math.pow(Math.abs(Math.sin(c * 0.52)), 1.22);
        const hweak = Math.pow(Math.abs(Math.sin(r * 0.52)), 1.05) * 0.2;
        out[i + 0] = Math.min(1, n + 0.28 * v + hweak * 0.45 + 0.06);
        out[i + 1] = Math.min(1, n + 0.4 * v + 0.08 * Math.sin(c * 0.38) + hweak * 0.15);
        out[i + 2] = Math.min(1, n + 0.55 * v + 0.1 * Math.sin((r - c) * 0.14));
      }
    }
  }
  return out;
}

function synthDatasetTensor(n) {
  const xs = new Float32Array(n * SIDE * SIDE * C);
  const ys = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const lbl = Math.random() < 0.5 ? 0 : 1;
    ys[i] = lbl;
    const slice = synthRgb28(lbl);
    xs.set(slice, i * SIDE * SIDE * C);
  }
  return {
    xs: tf.tensor4d(xs, [n, SIDE, SIDE, C]),
    ys: tf.tensor2d(ys, [n, 1]),
  };
}

function patternHorizontal(arr) {
  for (let r = 0; r < G; r++) {
    for (let c = 0; c < G; c++) {
      const i = (r * G + c) * C;
      const h = Math.min(
        1,
        0.04 + Math.random() * 0.06 + 0.55 * Math.pow(Math.abs(Math.sin(r * 0.72)), 1.15)
      );
      const vw = Math.min(
        1,
        0.08 + Math.random() * 0.05 + 0.14 * Math.pow(Math.abs(Math.cos(c * 0.72)), 1.08)
      );
      arr[i + 0] = Math.min(1, h * 0.95 + 0.08);
      arr[i + 1] = Math.min(1, h * 0.75 + vw * 0.18 + 0.05);
      arr[i + 2] = Math.min(1, h * 0.55 + vw * 0.32 + 0.07);
    }
  }
}

function patternVertical(arr) {
  for (let r = 0; r < G; r++) {
    for (let c = 0; c < G; c++) {
      const i = (r * G + c) * C;
      const v = Math.min(
        1,
        0.04 + Math.random() * 0.06 + 0.55 * Math.pow(Math.abs(Math.cos(c * 0.72)), 1.15)
      );
      const hw = Math.min(
        1,
        0.08 + Math.random() * 0.05 + 0.14 * Math.pow(Math.abs(Math.sin(r * 0.72)), 1.08)
      );
      arr[i + 0] = Math.min(1, v * 0.55 + hw * 0.32 + 0.07);
      arr[i + 1] = Math.min(1, v * 0.75 + hw * 0.18 + 0.05);
      arr[i + 2] = Math.min(1, v * 0.95 + 0.08);
    }
  }
}

function patternCorner(arr) {
  for (let r = 0; r < G; r++) {
    for (let c = 0; c < G; c++) {
      const i = (r * G + c) * C;
      const d = Math.hypot(r - G * 0.35, c - G * 0.35);
      const fall = Math.max(0, 1 - d / 6);
      const base = Math.min(1, 0.1 + Math.random() * 0.1 + fall);
      arr[i + 0] = Math.min(1, base * 0.75 + (1 - fall) * 0.25);
      arr[i + 1] = Math.min(1, base * 0.85 + fall * 0.12);
      arr[i + 2] = Math.min(1, base * 0.65 + (r / G) * 0.25);
    }
  }
}

function patternNoise(arr) {
  for (let i = 0; i < arr.length; i++) {
    arr[i] = Math.random();
  }
}

function drawNormalized(canvas, data, rows, cols) {
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  let mn = Infinity;
  let mx = -Infinity;
  for (let j = 0; j < data.length; j++) {
    mn = Math.min(mn, data[j]);
    mx = Math.max(mx, data[j]);
  }
  if (!Number.isFinite(mn)) mn = 0;
  if (!Number.isFinite(mx)) mx = 1;
  const span = mx - mn || 1;
  const cw = canvas.width / cols;
  const ch = canvas.height / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const t = (data[r * cols + c] - mn) / span;
      const g = Math.max(0, Math.min(255, Math.round(t * 255)));
      ctx.fillStyle = `rgb(${g},${g},${g})`;
      ctx.fillRect(Math.floor(c * cw), Math.floor(r * ch), Math.ceil(cw), Math.ceil(ch));
    }
  }
}

function drawRgb01(canvas, data, rows, cols) {
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  const cw = canvas.width / cols;
  const ch = canvas.height / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const b = (r * cols + c) * C;
      const rr = Math.max(0, Math.min(255, Math.round(data[b + 0] * 255)));
      const gg = Math.max(0, Math.min(255, Math.round(data[b + 1] * 255)));
      const bb = Math.max(0, Math.min(255, Math.round(data[b + 2] * 255)));
      ctx.fillStyle = `rgb(${rr},${gg},${bb})`;
      ctx.fillRect(Math.floor(c * cw), Math.floor(r * ch), Math.ceil(cw), Math.ceil(ch));
    }
  }
}

function clearPoolCanvas(reason) {
  const el = document.getElementById("cPool");
  const ctx = el.getContext("2d");
  ctx.fillStyle = "#06080f";
  ctx.fillRect(0, 0, el.width, el.height);
  if (reason) {
    ctx.fillStyle = "#5c647a";
    ctx.font = "13px Noto Sans, sans-serif";
    ctx.fillText(reason, el.width / 2 - ctx.measureText(reason).width / 2, el.height / 2);
  }
}

function disposeModel() {
  if (currentModel) {
    currentModel.dispose();
    currentModel = null;
  }
}

function buildCNN(lr) {
  disposeModel();
  const m = tf.sequential();
  m.add(
    tf.layers.conv2d({
      filters: 8,
      kernelSize: 3,
      activation: "relu",
      padding: "valid",
      inputShape: [SIDE, SIDE, C],
    })
  );
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.conv2d({ filters: 16, kernelSize: 3, activation: "relu", padding: "valid" }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.flatten());
  m.add(tf.layers.dense({ units: 32, activation: "relu" }));
  m.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
  m.compile({ optimizer: tf.train.adam(lr), loss: "binaryCrossentropy", metrics: ["accuracy"] });
  currentModel = m;
  return m;
}

/** Same 3×3 weights on R,G,B → filter [3,3,3,1] (TF sums over input channels) */
function kernelFilterRgb(name) {
  const w = KERNEL_FLAT[name];
  return tf.tidy(() => {
    const plane = tf.tensor(w).reshape([3, 3, 1]);
    return tf.concat([plane, plane, plane], 2).reshape([3, 3, 3, 1]);
  });
}

function refreshKernelCells() {
  const key = document.getElementById("kernelPreset").value;
  const grid = document.getElementById("kernelGrid");
  grid.innerHTML = "";
  const flat = KERNEL_FLAT[key];
  for (let i = 0; i < 9; i++) {
    const div = document.createElement("div");
    div.className = "kcell";
    div.textContent = Number(flat[i]).toFixed(3);
    grid.appendChild(div);
  }
}

function playgroundApply() {
  const key = document.getElementById("kernelPreset").value;
  const useRelu = document.getElementById("reluAfterConv").checked;
  const usePool = document.getElementById("showPool").checked;

  const input = tf.tensor4d(playgroundIn, [1, G, G, C]);
  const filt = kernelFilterRgb(key);
  let feat = tf.conv2d(input, filt, [1, 1], "valid");
  input.dispose();
  filt.dispose();
  let after = feat;
  if (useRelu) {
    after = tf.relu(feat);
    feat.dispose();
  }
  const sh = after.shape;
  const h = sh[1];
  const w = sh[2];
  const convArr = Float32Array.from(after.dataSync());
  drawNormalized(document.getElementById("cConv"), convArr, h, w);

  if (usePool) {
    const p = tf.maxPool(after, [2, 2], [2, 2], "valid");
    const ph = p.shape[1];
    const pw = p.shape[2];
    const parr = Float32Array.from(p.dataSync());
    drawNormalized(document.getElementById("cPool"), parr, ph, pw);
    p.dispose();
  } else {
    clearPoolCanvas("ปิด max-pool");
  }
  after.dispose();
}

function trainAccuracy(m, xs, ys) {
  return tf.tidy(() =>
    tf
      .mean(
        tf.cast(
          tf.equal(tf.greaterEqual(m.predict(xs), 0.5), ys),
          "float32"
        )
      )
      .dataSync()[0]
  );
}

function clearLossChart() {
  const c = document.getElementById("lossCanvas");
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#06080f";
  ctx.fillRect(0, 0, LOSS_W, LOSS_H);
  ctx.strokeStyle = "#374151";
  ctx.strokeRect(0.5, 0.5, LOSS_W - 1, LOSS_H - 1);
  ctx.fillStyle = "#757b90";
  ctx.font = "12px Noto Sans, sans-serif";
  ctx.fillText("training loss · binary CE (RGB)", 10, 18);
}

function drawLossChart() {
  clearLossChart();
  if (lossHistory.length < 2) return;
  const padL = 36;
  const padR = 12;
  const padT = 28;
  const padB = 22;
  const innerW = LOSS_W - padL - padR;
  const innerH = LOSS_H - padT - padB;
  let maxL = 1e-6;
  for (const x of lossHistory) maxL = Math.max(maxL, x);
  const ctx = document.getElementById("lossCanvas").getContext("2d");
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < lossHistory.length; i++) {
    const t = i / Math.max(lossHistory.length - 1, 1);
    const x = padL + t * innerW;
    const y = padT + innerH * (1 - lossHistory[i] / maxL);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function syncTrainPills() {
  document.getElementById("nSamplesVal").textContent = document.getElementById("nSamples").value;
  document.getElementById("lrVal").textContent = lrFromSlide(+document.getElementById("lrSlide").value).toFixed(5);
  document.getElementById("epochsVal").textContent = document.getElementById("epochs").value;
}

async function runTrain() {
  const n = +document.getElementById("nSamples").value;
  const epochs = +document.getElementById("epochs").value;
  const lr = lrFromSlide(+document.getElementById("lrSlide").value);
  const els = document;

  els.getElementById("trainHint").textContent = "";
  stopRequested = false;
  els.getElementById("btnTrain").disabled = true;
  els.getElementById("btnStop").disabled = false;
  els.getElementById("statStatus").textContent = "training…";

  lossHistory = [];
  drawLossChart();

  const model = buildCNN(lr);
  const { xs, ys } = synthDatasetTensor(n);
  const CHUNK = 10;

  try {
    for (let done = 0; done < epochs && !stopRequested; ) {
      const chunk = Math.min(CHUNK, epochs - done);
      await model.fit(xs, ys, {
        epochs: chunk,
        shuffle: true,
        callbacks: {
          onEpochEnd: async (_, logs) => {
            done++;
            lossHistory.push(logs.loss);
            els.getElementById("statLoss").textContent = logs.loss.toFixed(4);
            const acc = trainAccuracy(model, xs, ys);
            els.getElementById("statAcc").textContent = `${(acc * 100).toFixed(1)}%`;
            drawLossChart();
            await tf.nextFrame();
          },
        },
      });
    }
  } catch (err) {
    console.error(err);
    els.getElementById("trainHint").textContent = String(err.message || err);
  } finally {
    xs.dispose();
    ys.dispose();
    els.getElementById("btnTrain").disabled = false;
    els.getElementById("btnStop").disabled = true;
    els.getElementById("statStatus").textContent = stopRequested ? "stopped" : "done";
  }
}

function renderThumbsPredict() {
  const row = document.getElementById("thumbRow");
  row.innerHTML = "";
  if (!currentModel) {
    row.textContent = "เทรนโมเดลก่อน แล้วกดภาพทดสอบ";
    row.classList.add("muted", "small");
    return;
  }
  row.classList.remove("muted", "small");
  const m = currentModel;
  for (let i = 0; i < 8; i++) {
    const truth = Math.random() < 0.5 ? 0 : 1;
    const img = synthRgb28(truth);

    const wrap = document.createElement("div");
    wrap.className = "thumb-wrap";
    const cav = document.createElement("canvas");
    cav.width = cav.height = 84;
    drawRgb01(cav, img, SIDE, SIDE);
    wrap.appendChild(cav);

    const t = tf.tensor4d(img, [1, SIDE, SIDE, C]);
    const p = m.predict(t);
    const score = p.dataSync()[0];
    t.dispose();
    p.dispose();

    const cap = document.createElement("div");
    cap.className = "lbl";
    cap.innerHTML =
      `<span>${truth === 0 ? "จริง · แนวนอน" : "จริง · แนวตั้ง"}</span><br/>` +
      `P(V)=${score.toFixed(2)}`;

    wrap.appendChild(cap);
    row.appendChild(wrap);
  }
}

function wireEvents() {
  document.getElementById("patH").addEventListener("click", () => {
    patternHorizontal(playgroundIn);
    drawRgb01(document.getElementById("cIn"), playgroundIn, G, G);
    playgroundApply();
  });
  document.getElementById("patV").addEventListener("click", () => {
    patternVertical(playgroundIn);
    drawRgb01(document.getElementById("cIn"), playgroundIn, G, G);
    playgroundApply();
  });
  document.getElementById("patEdge").addEventListener("click", () => {
    patternCorner(playgroundIn);
    drawRgb01(document.getElementById("cIn"), playgroundIn, G, G);
    playgroundApply();
  });
  document.getElementById("patNoise").addEventListener("click", () => {
    patternNoise(playgroundIn);
    drawRgb01(document.getElementById("cIn"), playgroundIn, G, G);
    playgroundApply();
  });

  function onPlaygroundUiChange() {
    refreshKernelCells();
    playgroundApply();
  }

  document.getElementById("kernelPreset").addEventListener("change", onPlaygroundUiChange);
  document.getElementById("reluAfterConv").addEventListener("change", onPlaygroundUiChange);
  document.getElementById("showPool").addEventListener("change", onPlaygroundUiChange);

  document.getElementById("btnApplyConv").addEventListener("click", () => playgroundApply());

  document.getElementById("nSamples").addEventListener("input", syncTrainPills);
  document.getElementById("lrSlide").addEventListener("input", syncTrainPills);
  document.getElementById("epochs").addEventListener("input", syncTrainPills);
  document.getElementById("btnTrain").addEventListener("click", () => runTrain());
  document.getElementById("btnStop").addEventListener("click", () => {
    stopRequested = true;
  });
  document.getElementById("btnSynthTest").addEventListener("click", () => renderThumbsPredict());
}

async function main() {
  await tf.ready();
  syncTrainPills();
  refreshKernelCells();
  patternHorizontal(playgroundIn);
  drawRgb01(document.getElementById("cIn"), playgroundIn, G, G);
  playgroundApply();
  clearLossChart();
  wireEvents();

  renderThumbsPredict();
}

main().catch((e) => {
  console.error(e);
  document.getElementById("trainHint").textContent =
    "TensorFlow.js failed: " + (e.message || String(e));
});
