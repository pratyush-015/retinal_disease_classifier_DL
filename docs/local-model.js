"use strict";
// The static deployment uses the same ONNX graph and class order as the HTTP API.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./vendor/", document.baseURI).href;
let modelPromise;
const labelNames = [
  "Choroidal neovascularization",
  "Diabetic macular edema",
  "Drusen",
  "Normal retina",
];

async function loadModel() {
  if (!modelPromise) {
    modelPromise = Promise.all([
      fetch("./inference.json").then((r) => r.json()),
      ort.InferenceSession.create("./retinal.onnx", {
        executionProviders: ["wasm"],
      }),
    ]).catch((err) => {
      modelPromise = undefined;
      throw err;
    });
  }
  return modelPromise;
}
function makeCanvas(w, h) {
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  return canvas;
}
function renderPixels(values, width, height) {
  const canvas = makeCanvas(width, height);
  const ctx = canvas.getContext("2d");
  const pixels = ctx.createImageData(width, height);
  for (let i = 0; i < values.length; i++) {
    pixels.data.fill(values[i], i * 4, i * 4 + 3);
    pixels.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(pixels, 0, 0);
  return canvas;
}
async function readScan(blob, size) {
  if (blob.size > 8 * 1024 * 1024)
    throw new Error("Choose a file of up to 8 MiB.");
  if (!["image/jpeg", "image/png"].includes(blob.type))
    throw new Error("Use a single-frame PNG or JPEG image.");
  const bitmap = await createImageBitmap(blob).catch(() => {
    throw new Error("The file could not be decoded.");
  });
  try {
    const side = Math.min(bitmap.width, bitmap.height);
    if (side < 32 || bitmap.width * bitmap.height > 12000000)
      throw new Error(
        "Use at least 32 pixels per side and at most 12 megapixels.",
      );
    const canvas = makeCanvas(size, size);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(
      bitmap,
      (bitmap.width - side) / 2,
      (bitmap.height - side) / 2,
      side,
      side,
      0,
      0,
      size,
      size,
    );
    const rgba = ctx.getImageData(0, 0, size, size).data;
    const gray = new Uint8Array(size * size);
    let chroma = 0,
      sum = 0,
      sum2 = 0;
    for (let i = 0; i < gray.length; i++) {
      const [r, g, b] = [rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]];
      chroma += Math.max(r, g, b) - Math.min(r, g, b);
      gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
      sum += gray[i];
      sum2 += gray[i] * gray[i];
    }
    if (chroma / gray.length > 14)
      throw new Error(
        "Use a grayscale retinal OCT B-scan. Color photos are unsupported.",
      );
    if (sum2 / gray.length - (sum / gray.length) ** 2 < 9)
      throw new Error(
        "The image has too little grayscale variation to analyze.",
      );
    return gray;
  } finally {
    bitmap.close();
  }
}
function heatOverlay(gray, size, maps, index) {
  const [, , h, w] = maps.dims;
  const slice = maps.data.subarray(index * h * w, (index + 1) * h * w);
  const lo = Math.min(...slice),
    hi = Math.max(...slice);
  const scan = renderPixels(gray, size, size);
  if (hi - lo < 1e-8) return scan.toDataURL();
  const heat = renderPixels(
    slice.map((v) => (255 * (v - lo)) / (hi - lo)),
    w,
    h,
  );
  const blended = makeCanvas(size, size);
  const ctx = blended.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(heat, 0, 0, size, size);
  const frame = ctx.getImageData(0, 0, size, size);
  const stops = [0, 0.4, 0.7, 1],
    colors = [
      [34, 43, 76],
      [23, 139, 145],
      [244, 172, 56],
      [255, 93, 56],
    ];
  for (let i = 0; i < gray.length; i++) {
    const v = frame.data[i * 4] / 255;
    const k = v < 0.4 ? 0 : v < 0.7 ? 1 : 2;
    const frac = (v - stops[k]) / (stops[k + 1] - stops[k]);
    const alpha = 0.12 + 0.57 * v;
    for (let c = 0; c < 3; c++) {
      const color = colors[k][c] + frac * (colors[k + 1][c] - colors[k][c]);
      frame.data[i * 4 + c] = (1 - alpha) * gray[i] + alpha * color;
    }
  }
  ctx.putImageData(frame, 0, 0);
  return blended.toDataURL();
}
async function localPrediction(blob) {
  const [props, session] = await loadModel();
  const gray = await readScan(blob, props.size);
  const data = Float32Array.from(gray, (v) => v / 127.5 - 1);
  const input = new ort.Tensor("float32", data, [1, 1, props.size, props.size]);
  const { logits, class_maps: maps } = await session.run({ image: input });
  try {
    const values = Array.from(logits.data);
    const max = Math.max(...values);
    const index = values.indexOf(max);
    const exp = values.map((v) => Math.exp((v - max) / props.temperature));
    const total = exp.reduce((a, b) => a + b);
    return {
      prediction: props.classes[index],
      name: labelNames[index],
      scores: Object.fromEntries(
        props.classes.map((c, i) => [c, exp[i] / total]),
      ),
      input_preview: renderPixels(gray, props.size, props.size).toDataURL(),
      activation_overlay: heatOverlay(gray, props.size, maps, index),
    };
  } finally {
    input.dispose();
    logits.dispose();
    maps.dispose();
  }
}
