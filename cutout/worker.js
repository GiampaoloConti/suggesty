// Background removal, run off the main thread so the page stays responsive.
// This file is served as it is and is not bundled with the app. The page talks
// to it through src/lib/cutout.ts.

import { AutoModel, AutoProcessor, env, RawImage } from './vendor/transformers.min.js';

// Model weights come from the Hugging Face hub and are cached by the browser.
// The runtime itself is served from this app (see scripts/copy-cutout-runtime.js).
env.allowLocalModels = false;
env.backends.onnx.wasm.wasmPaths = {
  mjs: new URL('./vendor/ort-wasm-simd-threaded.mjs', import.meta.url).href,
  wasm: new URL('./vendor/ort-wasm-simd-threaded.wasm', import.meta.url).href,
};

/** Pixels with less alpha than this count as background. */
const ALPHA_FLOOR = 24;

const segmenters = new Map();

/** Loads a model and its image processor once, and reuses them for later photos. */
function loadSegmenter(id, { model, dtype, device }) {
  const key = `${model}|${dtype}|${device}`;
  if (!segmenters.has(key)) {
    const promise = Promise.all([
      AutoModel.from_pretrained(model, {
        dtype,
        device,
        progress_callback: (event) => {
          if (event.status === 'progress' && String(event.file).endsWith('.onnx')) {
            self.postMessage({ id, type: 'progress', loaded: event.loaded, total: event.total });
          }
        },
      }),
      AutoProcessor.from_pretrained(model),
    ]).then(([network, processor]) => ({ network, processor }));
    // A failed download must not be remembered, or every later try fails too.
    promise.catch(() => segmenters.delete(key));
    segmenters.set(key, promise);
  }
  return segmenters.get(key);
}

/**
 * Runs the model on a photo and returns its pixels with the background made
 * transparent. The model answers with a small mask, which is brought to the
 * range 0 to 255 and scaled back to the size of the photo.
 */
async function removeBackground({ network, processor }, canvas) {
  const image = RawImage.fromCanvas(canvas);
  const { pixel_values } = await processor(image);
  const inputName = network.sessions.model.inputNames[0];
  const outputs = await network({ [inputName]: pixel_values });
  const outputName = network.sessions.model.outputNames[0];
  const maskTensor = outputs[outputName];

  const values = maskTensor.data;
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (values[i] < min) min = values[i];
    if (values[i] > max) max = values[i];
  }
  // Some models answer with raw scores instead of values between 0 and 1.
  const rawScores = min < -0.01 || max > 1.01;
  const range = max - min || 1;
  const [maskHeight, maskWidth] = maskTensor.dims.slice(-2);
  const small = new Uint8ClampedArray(maskWidth * maskHeight);
  for (let i = 0; i < small.length; i++) {
    small[i] = rawScores
      ? 255 / (1 + Math.exp(-values[i]))
      : ((values[i] - min) / range) * 255;
  }

  const mask = await new RawImage(small, maskWidth, maskHeight, 1).resize(image.width, image.height);
  const pixels = new Uint8ClampedArray(image.rgba().data);
  for (let i = 0; i < mask.data.length; i++) {
    const alpha = mask.data[i];
    pixels[i * 4 + 3] = alpha < ALPHA_FLOOR ? 0 : alpha;
  }
  return { pixels, width: image.width, height: image.height };
}

/** Reads the photo with its rotation applied, scaled so its longer side is at most maxSide. */
async function readPhoto(blob, maxSide) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = new OffscreenCanvas(width, height);
  canvas.getContext('2d').drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  return canvas;
}

/** Box around everything that is not background, or null when nothing is left. */
function findBounds(data, width, height) {
  let left = width;
  let top = height;
  let right = -1;
  let bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (data[(y * width + x) * 4 + 3] >= ALPHA_FLOOR) {
        if (x < left) left = x;
        if (x > right) right = x;
        if (y < top) top = y;
        if (y > bottom) bottom = y;
      }
    }
  }
  return right < 0 ? null : { left, top, width: right - left + 1, height: bottom - top + 1 };
}

/**
 * Main color of the garment as a hex value: the most common color among the
 * opaque pixels, after grouping similar colors together.
 */
function mainColor(data) {
  const buckets = new Map();
  for (let i = 0; i < data.length; i += 16) {
    if (data[i + 3] < 200) continue;
    const key = ((data[i] >> 4) << 8) | ((data[i + 1] >> 4) << 4) | (data[i + 2] >> 4);
    const bucket = buckets.get(key) ?? [0, 0, 0, 0];
    bucket[0] += data[i];
    bucket[1] += data[i + 1];
    bucket[2] += data[i + 2];
    bucket[3] += 1;
    buckets.set(key, bucket);
  }
  let best = null;
  for (const bucket of buckets.values()) {
    if (best == null || bucket[3] > best[3]) best = bucket;
  }
  if (best == null) return '#808080';
  const hex = (sum) => Math.round(sum / best[3]).toString(16).padStart(2, '0');
  return `#${hex(best[0])}${hex(best[1])}${hex(best[2])}`;
}

async function cutout(id, request) {
  const started = performance.now();
  const segmenter = await loadSegmenter(id, request);
  const loaded = performance.now();
  self.postMessage({ id, type: 'stage', stage: 'cutting' });

  const photo = await readPhoto(request.image, request.maxInput);
  const { pixels, width, height } = await removeBackground(segmenter, photo);
  const inferred = performance.now();

  const bounds = findBounds(pixels, width, height);
  if (bounds == null) {
    throw new Error('No garment was found in the photo.');
  }

  const full = new OffscreenCanvas(width, height);
  full.getContext('2d').putImageData(new ImageData(pixels, width, height), 0, 0);

  const scale = Math.min(1, request.maxOutput / Math.max(bounds.width, bounds.height));
  const outWidth = Math.max(1, Math.round(bounds.width * scale));
  const outHeight = Math.max(1, Math.round(bounds.height * scale));
  const cropped = new OffscreenCanvas(outWidth, outHeight);
  const context = cropped.getContext('2d');
  context.imageSmoothingQuality = 'high';
  context.drawImage(
    full,
    bounds.left,
    bounds.top,
    bounds.width,
    bounds.height,
    0,
    0,
    outWidth,
    outHeight,
  );

  const color = mainColor(context.getImageData(0, 0, outWidth, outHeight).data);
  // Browsers that cannot write WebP answer with a PNG instead.
  const blob = await cropped.convertToBlob({ type: 'image/webp', quality: 0.9 });

  self.postMessage({
    id,
    type: 'result',
    blob,
    width: outWidth,
    height: outHeight,
    color,
    // Share of the photo that was kept, to spot empty or failed cutouts.
    coverage: (bounds.width * bounds.height) / (width * height),
    ms: { model: Math.round(loaded - started), cutout: Math.round(inferred - loaded) },
  });
}

self.onmessage = (event) => {
  const { id, type, ...request } = event.data;
  if (type !== 'cutout') return;
  cutout(id, request).catch((error) => {
    self.postMessage({ id, type: 'error', message: String(error?.message ?? error) });
  });
};
