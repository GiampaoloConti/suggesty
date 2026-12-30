// Background removal, run off the main thread so the page stays responsive.
// This file is served as it is and is not bundled with the app. The page talks
// to it through src/lib/cutout.ts.
//
// A photo is handled in up to two steps. `cutout` removes the background and
// keeps the piece in the middle of what is left. When the page later learns
// where the piece is, because the tagger answered with a box around it, points
// on it and points on the other things in the photo, `refine` checks the
// cutout against them and cuts the same photo again when they disagree.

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

/** Pixels at least this opaque are taken to be a solid part of an object. */
const SOLID = 128;

/** Pixels at least this opaque are ones the background model is sure of. */
const FIRM = 245;

/** Lowest score at which the picker's answer to a single point is believed. */
const SURE = 0.75;

/** Lowest score at which its answer is believed when it was told several points. */
const UNSURE = 0.5;

/** A shape smaller than this share of what was kept around the point is a detail of the piece. */
const PART = 0.15;

/** A box around the piece is widened by this share of its size on each side. */
const BOX_MARGIN = 0.03;

const models = new Map();

/** Bytes received and expected for each weights file, to report one total. */
const downloads = new Map();

/** Loads a model and its image processor once, and reuses them for later photos. */
function loadModel(id, { model, dtype, device }) {
  const key = `${model}|${dtype}|${device}`;
  if (!models.has(key)) {
    const promise = Promise.all([
      AutoModel.from_pretrained(model, {
        dtype,
        device,
        progress_callback: (event) => {
          // Some models keep their weights in a file next to the .onnx one.
          if (event.status === 'progress' && /\.onnx(_data)?$/.test(String(event.file))) {
            downloads.set(`${model}/${event.file}`, event);
            let loaded = 0;
            let total = 0;
            for (const file of downloads.values()) {
              loaded += file.loaded;
              total += file.total;
            }
            self.postMessage({ id, type: 'progress', loaded, total });
          }
        },
      }),
      AutoProcessor.from_pretrained(model),
    ]).then(([network, processor]) => ({ network, processor }));
    // A failed download must not be remembered, or every later try fails too.
    promise.catch(() => models.delete(key));
    models.set(key, promise);
  }
  return models.get(key);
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

/**
 * Distance of every pixel to the nearest pixel of `mask`, counted as 3 for a
 * step to the side and 4 for a diagonal one. With `edges`, the outside of the
 * picture counts as part of the mask.
 */
function distanceTo(mask, width, height, edges = false) {
  const size = width * height;
  const distance = new Uint16Array(size);
  for (let i = 0; i < size; i++) distance[i] = mask[i] ? 0 : 65535;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      let value = distance[i];
      if (value === 0) continue;
      if (edges && (x === 0 || y === 0)) value = 3;
      if (x > 0 && distance[i - 1] + 3 < value) value = distance[i - 1] + 3;
      if (y > 0) {
        const above = i - width;
        if (distance[above] + 3 < value) value = distance[above] + 3;
        if (x > 0 && distance[above - 1] + 4 < value) value = distance[above - 1] + 4;
        if (x < width - 1 && distance[above + 1] + 4 < value) value = distance[above + 1] + 4;
      }
      distance[i] = value;
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    for (let x = width - 1; x >= 0; x--) {
      const i = y * width + x;
      let value = distance[i];
      if (value === 0) continue;
      if (edges && (x === width - 1 || y === height - 1) && value > 3) value = 3;
      if (x < width - 1 && distance[i + 1] + 3 < value) value = distance[i + 1] + 3;
      if (y < height - 1) {
        const below = i + width;
        if (distance[below] + 3 < value) value = distance[below] + 3;
        if (x < width - 1 && distance[below + 1] + 4 < value) value = distance[below + 1] + 4;
        if (x > 0 && distance[below - 1] + 4 < value) value = distance[below - 1] + 4;
      }
      distance[i] = value;
    }
  }
  return distance;
}

/**
 * The point that lies deepest inside the solid shapes, with a preference for
 * the middle of the photo. The piece to keep is the one around this point.
 */
function deepestPoint(toBackground, width, height) {
  let best = 0;
  let found = null;
  for (let y = 0; y < height; y += 2) {
    const offCenterY = (y / height - 0.5) * 2;
    for (let x = 0; x < width; x += 2) {
      const depth = toBackground[y * width + x];
      if (depth === 0) continue;
      const offCenterX = (x / width - 0.5) * 2;
      const score = depth * (1 - 0.35 * Math.min(1, Math.hypot(offCenterX, offCenterY)));
      if (score > best) {
        best = score;
        found = { x, y };
      }
    }
  }
  return found;
}

/** The part of `mask` that is joined to the point, or null when the point is outside it. */
function joinedTo(mask, point, width, height) {
  const start = point.y * width + point.x;
  if (!mask[start]) return null;
  const joined = new Uint8Array(width * height);
  const queue = new Int32Array(width * height);
  let tail = 0;
  joined[start] = 1;
  queue[tail++] = start;
  for (let head = 0; head < tail; head++) {
    const i = queue[head];
    const x = i % width;
    if (x > 0 && mask[i - 1] && !joined[i - 1]) (joined[i - 1] = 1), (queue[tail++] = i - 1);
    if (x < width - 1 && mask[i + 1] && !joined[i + 1]) (joined[i + 1] = 1), (queue[tail++] = i + 1);
    if (i >= width && mask[i - width] && !joined[i - width]) {
      joined[i - width] = 1;
      queue[tail++] = i - width;
    }
    if (i + width < joined.length && mask[i + width] && !joined[i + width]) {
      joined[i + width] = 1;
      queue[tail++] = i + width;
    }
  }
  return joined;
}

/** The parts of `mask` that are joined to any of the points, or null when none is on it. */
function joinedToAny(mask, points, width, height) {
  let joined = null;
  for (const point of points) {
    if (joined != null && joined[point.y * width + point.x]) continue;
    const part = joinedTo(mask, point, width, height);
    if (part == null) continue;
    if (joined == null) {
      joined = part;
    } else {
      for (let i = 0; i < part.length; i++) joined[i] |= part[i];
    }
  }
  return joined;
}

/** The largest group of joined pixels of `mask`, or null when the mask is empty. */
function largestPart(mask, width, height) {
  const size = width * height;
  const seen = new Uint8Array(size);
  const queue = new Int32Array(size);
  let best = -1;
  let bestCount = 0;
  for (let start = 0; start < size; start++) {
    if (!mask[start] || seen[start]) continue;
    let tail = 0;
    seen[start] = 1;
    queue[tail++] = start;
    for (let head = 0; head < tail; head++) {
      const i = queue[head];
      const x = i % width;
      if (x > 0 && mask[i - 1] && !seen[i - 1]) (seen[i - 1] = 1), (queue[tail++] = i - 1);
      if (x < width - 1 && mask[i + 1] && !seen[i + 1]) (seen[i + 1] = 1), (queue[tail++] = i + 1);
      if (i >= width && mask[i - width] && !seen[i - width]) {
        seen[i - width] = 1;
        queue[tail++] = i - width;
      }
      if (i + width < size && mask[i + width] && !seen[i + width]) {
        seen[i + width] = 1;
        queue[tail++] = i + width;
      }
    }
    if (tail > bestCount) {
      bestCount = tail;
      best = start;
    }
  }
  return best < 0 ? null : joinedTo(mask, { x: best % width, y: Math.floor(best / width) }, width, height);
}

/** Fills what `mask` encloses, such as a print the picker left out. */
function fillHoles(mask, width, height) {
  const size = width * height;
  const outside = new Uint8Array(size);
  const queue = new Int32Array(size);
  let tail = 0;
  const reach = (i) => {
    if (!mask[i] && !outside[i]) {
      outside[i] = 1;
      queue[tail++] = i;
    }
  };
  for (let x = 0; x < width; x++) {
    reach(x);
    reach(size - width + x);
  }
  for (let y = 0; y < height; y++) {
    reach(y * width);
    reach(y * width + width - 1);
  }
  for (let head = 0; head < tail; head++) {
    const i = queue[head];
    const x = i % width;
    if (x > 0) reach(i - 1);
    if (x < width - 1) reach(i + 1);
    if (i >= width) reach(i - width);
    if (i + width < size) reach(i + width);
  }
  for (let i = 0; i < size; i++) mask[i] = outside[i] ? 0 : 1;
}

/** Has the picker look at a photo. This is its slow part and is done once for each photo. */
async function lookAt(picker, photo) {
  const image = RawImage.fromCanvas(photo);
  const { pixel_values } = await picker.processor(image);
  const seen = await picker.network.get_image_embeddings({ pixel_values });
  return { picker, image, seen };
}

/**
 * Asks the picker for an object. It is told where the object is with points
 * on it (`yes`), points on other things (`no`) and a box around it, in any
 * combination, and answers with a few shapes, from a part of the object to
 * the whole of it, each with a score.
 *
 * A single point is all the first cut has. Its best scored shape is taken,
 * and only when the picker is sure of it, because a point on stripes or on a
 * print gets unsure answers, often a single stripe. It can also be sure of a
 * detail of a print, so a shape that is a small part of what the background
 * model kept around the point is not taken either.
 *
 * With more to go by, the shapes scored close to the best are compared. A
 * shape with a point of another thing on it is out. Of the rest, the one with
 * the most points of the piece on it is taken, and among equals the one that
 * covers the most. It has to have at least half of those points on it. A
 * shape much smaller than the box is a part of the object only, and a shape
 * that lies largely on the background is not an object.
 */
async function pickPiece(view, solid, { yes = [], no = [], box = null }, width, height) {
  const { processor, network } = view.picker;
  const guided = box != null || no.length > 0 || yes.length > 1;
  const where = {};
  if (yes.length + no.length > 0) {
    where.input_points = [[[...yes, ...no].map((point) => [point.x, point.y])]];
    where.input_labels = [[[...yes.map(() => 1), ...no.map(() => 0)]]];
  }
  if (box != null) where.input_boxes = [[[box.left, box.top, box.right, box.bottom]]];
  const { pixel_values, original_sizes, reshaped_input_sizes, ...prompt } = await processor(
    view.image,
    where,
  );
  const outputs = await network({ ...view.seen, ...prompt });
  const [shapes] = await processor.post_process_masks(
    outputs.pred_masks,
    original_sizes,
    reshaped_input_sizes,
  );
  const scores = outputs.iou_scores.data;
  const size = width * height;
  if (shapes.data.length !== scores.length * size) return null;

  let best = 0;
  for (let k = 1; k < scores.length; k++) {
    if (scores[k] > scores[best]) best = k;
  }
  // A box alone gets low scores for good shapes, so those are judged by their fit only.
  const pointed = yes.length + no.length > 0;
  if (pointed && scores[best] < (guided ? UNSURE : SURE)) return null;

  const at = (point) => point.y * width + point.x;
  let least = 0;
  if (!guided) {
    const around = joinedTo(solid, yes[0], width, height);
    for (let i = 0; around != null && i < size; i++) least += around[i];
    least *= PART;
  }
  let chosen = null;
  let chosenHits = -1;
  let most = 0;
  for (let k = 0; k < scores.length; k++) {
    if (guided ? scores[k] < scores[best] - 0.1 : k !== best) continue;
    const answer = shapes.data.subarray(k * size, (k + 1) * size);
    if (no.some((point) => answer[at(point)])) continue;
    const shape =
      yes.length > 0
        ? joinedToAny(answer, yes, width, height)
        : largestPart(answer, width, height);
    if (shape == null) continue;
    let area = 0;
    let onBackground = 0;
    let outside = 0;
    let left = width;
    let right = 0;
    let top = height;
    let bottom = 0;
    for (let i = 0; i < size; i++) {
      if (!shape[i]) continue;
      const x = i % width;
      const y = (i - x) / width;
      area++;
      if (!solid[i]) onBackground++;
      if (box != null && (x < box.left || x > box.right || y < box.top || y > box.bottom)) {
        outside++;
      }
      if (x < left) left = x;
      if (x > right) right = x;
      if (y < top) top = y;
      if (y > bottom) bottom = y;
    }
    if (onBackground > area * 0.25 || outside > area * 0.15) continue;
    if (box != null) {
      const boxArea = (box.right - box.left) * (box.bottom - box.top);
      if ((right - left) * (bottom - top) < boxArea * 0.5) continue;
    }
    const hits = yes.filter((point) => shape[at(point)]).length;
    const inPlace = area - onBackground - outside;
    if (inPlace < least || hits * 2 < yes.length) continue;
    if (hits > chosenHits || (hits === chosenHits && inPlace > most)) {
      chosenHits = hits;
      most = inPlace;
      chosen = shape;
    }
  }
  if (chosen == null) return null;
  fillHoles(chosen, width, height);
  return chosen;
}

/**
 * The piece, widened up to the background around it. The picker draws a rough
 * outline, so where the piece ends against the background the finer edge of
 * the background model is used. Where it ends against another object, the
 * picker's outline stays.
 */
function widenToEdge(piece, toBackground, width, height, reach) {
  const toPiece = distanceTo(piece, width, height);
  const wide = new Uint8Array(piece.length);
  for (let i = 0; i < wide.length; i++) {
    wide[i] = toPiece[i] === 0 || (toPiece[i] <= reach * 3 && toBackground[i] <= reach * 3) ? 1 : 0;
  }
  return wide;
}

/** Share of each of 512 colors among the given pixels, and their average color. */
function colorsOf(pixels, members, count) {
  const shares = new Float32Array(512);
  const mean = [0, 0, 0];
  for (let m = 0; m < count; m++) {
    const p = members[m] * 4;
    shares[((pixels[p] >> 5) << 6) | ((pixels[p + 1] >> 5) << 3) | (pixels[p + 2] >> 5)] += 1 / count;
    mean[0] += pixels[p] / count;
    mean[1] += pixels[p + 1] / count;
    mean[2] += pixels[p + 2] / count;
  }
  return { shares, mean };
}

/**
 * True when two sets of pixels are in like colors: they have at least the
 * given share of their colors in common, or nearly the same average color.
 */
function alike(a, b, common = 0.4) {
  let both = 0;
  for (let i = 0; i < 512; i++) both += Math.min(a.shares[i], b.shares[i]);
  const apart = Math.hypot(a.mean[0] - b.mean[0], a.mean[1] - b.mean[1], a.mean[2] - b.mean[2]);
  return both >= common || apart <= 24;
}

/**
 * Goes through the solid shapes outside the piece and adds the ones that
 * belong to it. Returns true when something was added.
 * - A shape of the same colors and about the same size is the other one of a
 *   pair, such as the second shoe.
 * - A shape that touches the piece is a part the picker left out, such as a
 *   collar or the sleeves of a two-colored shirt, when it is smaller than the
 *   piece, fully opaque and fully inside the photo. Other objects in a photo
 *   are mostly cut by its frame, and a patch of background taken for an
 *   object is half transparent.
 * - A sliver of the same colors that touches the piece was left out by the
 *   picker's rough outline.
 * Everything else is another object: a second garment, a pillow, a slipper.
 *
 * When the tagger said where things are, its word comes first: a shape with a
 * point of the piece on it belongs, and one with a point of another thing on
 * it does not.
 */
function addOwnParts(piece, wide, solid, pixels, width, height, yes = [], no = []) {
  const size = width * height;
  const marked = new Map();
  for (const point of yes) marked.set(point.y * width + point.x, 1);
  for (const point of no) marked.set(point.y * width + point.x, 2);
  const queue = new Int32Array(size);
  let pieceArea = 0;
  for (let i = 0; i < size; i++) {
    if (piece[i] && solid[i]) queue[pieceArea++] = i;
  }
  if (pieceArea === 0) return false;
  const pieceColors = colorsOf(pixels, queue, pieceArea);

  const seen = new Uint8Array(size);
  let added = false;
  for (let start = 0; start < size; start++) {
    if (!solid[start] || wide[start] || seen[start]) continue;
    let tail = 0;
    let touchesPiece = false;
    let touchesFrame = false;
    let opacity = 0;
    let named = 0;
    seen[start] = 1;
    queue[tail++] = start;
    const visit = (i) => {
      if (wide[i]) {
        touchesPiece = true;
      } else if (solid[i] && !seen[i]) {
        seen[i] = 1;
        queue[tail++] = i;
      }
    };
    for (let head = 0; head < tail; head++) {
      const i = queue[head];
      const x = i % width;
      opacity += pixels[i * 4 + 3];
      if (marked.size > 0) named |= marked.get(i) ?? 0;
      if (x === 0 || x === width - 1 || i < width || i + width >= size) touchesFrame = true;
      if (x > 0) visit(i - 1);
      if (x < width - 1) visit(i + 1);
      if (i >= width) visit(i - width);
      if (i + width < size) visit(i + width);
    }
    const share = tail / pieceArea;
    const sameColors = alike(pieceColors, colorsOf(pixels, queue, tail));
    const pair = sameColors && share >= 0.35 && share <= 3;
    const part = !touchesFrame && share >= 0.02 && share <= 0.6 && opacity / tail >= 235;
    const sliver = sameColors && share < 0.02;
    const own = named === 1 || (named === 0 && (pair || (touchesPiece && (part || sliver))));
    if (own) {
      for (let m = 0; m < tail; m++) piece[queue[m]] = 1;
      added = true;
    }
  }
  return added;
}

/**
 * Removes patches of background from the piece. The background model is sure
 * of a garment and makes it fully opaque, while a pillow or a lit sheet next
 * to it comes out slightly transparent, and the picker can take such a patch
 * for a part of the piece, or enclose it between a sleeve and the body.
 *
 * A patch is a group of pixels of one color, away from the opaque part of the
 * piece, whose color is rare in that part. At the edge of the piece it is
 * removed. Inside the piece it is removed only when it is clearly
 * transparent, so that a print stays. Nothing is removed from a piece that is
 * slightly transparent as a whole, which happens when it has nearly the color
 * of the background.
 */
function dropHaze(wide, pixels, width, height) {
  const size = width * height;
  let pieceArea = 0;
  for (let i = 0; i < size; i++) {
    if (wide[i] && pixels[i * 4 + 3] >= SOLID) pieceArea++;
  }
  if (pieceArea === 0) return;

  const seen = new Uint8Array(size);
  const queue = new Int32Array(size);
  const groupFrom = (start, belongs) => {
    let tail = 0;
    seen[start] = 1;
    queue[tail++] = start;
    for (let head = 0; head < tail; head++) {
      const i = queue[head];
      const x = i % width;
      if (x > 0 && !seen[i - 1] && belongs(i - 1, i)) (seen[i - 1] = 1), (queue[tail++] = i - 1);
      if (x < width - 1 && !seen[i + 1] && belongs(i + 1, i)) {
        seen[i + 1] = 1;
        queue[tail++] = i + 1;
      }
      if (i >= width && !seen[i - width] && belongs(i - width, i)) {
        seen[i - width] = 1;
        queue[tail++] = i - width;
      }
      if (i + width < size && !seen[i + width] && belongs(i + width, i)) {
        seen[i + width] = 1;
        queue[tail++] = i + width;
      }
    }
    return tail;
  };

  // The opaque part of the piece, without the opaque specks inside a patch.
  const core = new Uint8Array(size);
  const coreMembers = new Int32Array(size);
  let coreArea = 0;
  const firm = (i) => wide[i] === 1 && pixels[i * 4 + 3] >= FIRM;
  for (let start = 0; start < size; start++) {
    if (seen[start] || !firm(start)) continue;
    const count = groupFrom(start, firm);
    if (count < pieceArea * 0.005) continue;
    for (let m = 0; m < count; m++) {
      core[queue[m]] = 1;
      coreMembers[coreArea++] = queue[m];
    }
  }
  if (coreArea < pieceArea * 0.3) return;
  const coreColors = colorsOf(pixels, coreMembers, coreArea);

  // The soft edge of the piece reaches a few pixels from its opaque part.
  // What lies farther out is looked at in groups of neighbors of one color.
  const feather = Math.max(2, Math.round(Math.max(width, height) * 0.003)) * 3;
  const toCore = distanceTo(core, width, height);
  const far = (i, from) => {
    if (!wide[i] || toCore[i] <= feather) return false;
    if (from == null) return true;
    const p = i * 4;
    const q = from * 4;
    return (
      Math.abs(pixels[p] - pixels[q]) +
        Math.abs(pixels[p + 1] - pixels[q + 1]) +
        Math.abs(pixels[p + 2] - pixels[q + 2]) <=
      40
    );
  };
  const patch = new Uint8Array(size);
  let found = false;
  seen.fill(0);
  for (let start = 0; start < size; start++) {
    if (seen[start] || !far(start)) continue;
    const count = groupFrom(start, far);
    if (count < coreArea * 0.001 || count > coreArea * 0.4) continue;
    let atEdge = false;
    let opacity = 0;
    for (let m = 0; m < count; m++) {
      const i = queue[m];
      const x = i % width;
      opacity += pixels[i * 4 + 3];
      atEdge ||=
        x === 0 ||
        x === width - 1 ||
        i < width ||
        i + width >= size ||
        !wide[i - 1] ||
        !wide[i + 1] ||
        !wide[i - width] ||
        !wide[i + width];
    }
    // A small group, or one inside the piece, goes only when it is clearly transparent.
    const faint = opacity / count < 200;
    if (!faint && (!atEdge || count < coreArea * 0.003)) continue;
    // A soft part of the piece itself is in colors that the opaque part has plenty of.
    if (alike(coreColors, colorsOf(pixels, queue, count), 0.2)) continue;
    for (let m = 0; m < count; m++) patch[queue[m]] = 1;
    found = true;
  }
  if (!found) return;

  // A patch goes together with the strip between it and the opaque part.
  const toPatch = distanceTo(patch, width, height);
  for (let i = 0; i < size; i++) {
    if (patch[i] || (wide[i] && !core[i] && toPatch[i] <= feather && toCore[i] > 3)) wide[i] = 0;
  }
}

/**
 * Makes the soft parts of the piece opaque. The background model is unsure
 * of a dark sleeve on a dark sheet and leaves it half transparent, or lets it
 * fade out toward its end. Where the picker's outline says the piece is, a
 * pixel in a color that the opaque part of the piece has plenty of becomes
 * opaque as well. The rim of the outline is left as it is, because the picker
 * draws it roughly, and so is what the background model removed entirely,
 * because the gap between a sleeve and the body is inside the outline too.
 */
function firmUp(piece, wide, pixels, width, height) {
  const size = width * height;
  const members = new Int32Array(size);
  let firm = 0;
  let solid = 0;
  for (let i = 0; i < size; i++) {
    if (!wide[i]) continue;
    const alpha = pixels[i * 4 + 3];
    if (alpha >= SOLID) solid++;
    if (alpha >= FIRM) members[firm++] = i;
  }
  if (firm === 0 || firm < solid * 0.3) return;
  const { shares } = colorsOf(pixels, members, firm);

  const outside = new Uint8Array(size);
  for (let i = 0; i < size; i++) outside[i] = piece[i] && wide[i] ? 0 : 1;
  const inside = distanceTo(outside, width, height);
  const rim = Math.max(2, Math.round(Math.max(width, height) * 0.003)) * 3;
  for (let i = 0; i < size; i++) {
    const p = i * 4;
    if (inside[i] <= rim || pixels[p + 3] < ALPHA_FLOOR || pixels[p + 3] >= FIRM) continue;
    const color = ((pixels[p] >> 5) << 6) | ((pixels[p + 1] >> 5) << 3) | (pixels[p + 2] >> 5);
    if (shares[color] >= 0.02) pixels[p + 3] = 255;
  }
}

/**
 * Leaves one piece in the cutout. The background model keeps everything that
 * stands out from the background, so a second garment next to the piece, a
 * pillow or a slipper would stay in the picture. The picker outlines the
 * piece, and the rest is made transparent, together with the haze that is
 * left where the background was unclear.
 *
 * Without a guide, the piece is the object in the middle of what was kept.
 * When the picker is missing or unsure, the whole shape around the middle is
 * kept, and only what is apart from it goes. A guide says where the piece is:
 * points on it (`yes`), points on other things (`no`) and a box around it.
 * With a guide, null is returned when the picker finds no piece.
 *
 * Returns how the piece was found, which solid pixels were kept and how many
 * were removed.
 */
async function keepOnePiece(view, pixels, width, height, guide) {
  const size = width * height;
  const solid = new Uint8Array(size);
  const background = new Uint8Array(size);
  let solidBefore = 0;
  for (let i = 0; i < size; i++) {
    solid[i] = pixels[i * 4 + 3] >= SOLID ? 1 : 0;
    background[i] = 1 - solid[i];
    solidBefore += solid[i];
  }
  const toBackground = distanceTo(background, width, height, true);

  let piece = null;
  let how = 'guide';
  if (guide != null) {
    try {
      piece = view == null ? null : await pickPiece(view, solid, guide, width, height);
    } catch {
      // The earlier cutout stays.
    }
    if (piece == null) return null;
  } else {
    const middle = deepestPoint(toBackground, width, height);
    if (middle == null) return { how: 'nothing', kept: solid, removed: 0 };
    if (view != null) {
      try {
        piece = await pickPiece(view, solid, { yes: [middle] }, width, height);
      } catch {
        // The shape around the middle is used instead.
      }
    }
    how = piece == null ? 'shape' : 'picker';
    piece ??= joinedTo(solid, middle, width, height);
  }

  const reach = Math.max(3, Math.round(Math.max(width, height) * 0.006));
  let wide = widenToEdge(piece, toBackground, width, height, reach);
  if (addOwnParts(piece, wide, solid, pixels, width, height, guide?.yes, guide?.no)) {
    wide = widenToEdge(piece, toBackground, width, height, reach);
  }
  dropHaze(wide, pixels, width, height);
  // Without the picker's outline there is nothing to say what the soft parts are.
  if (how !== 'shape') firmUp(piece, wide, pixels, width, height);

  // The outline against another object is softened over three pixels.
  const across = new Uint16Array(size);
  for (let i = 0; i < size; i++) {
    const x = i % width;
    across[i] = (x > 0 ? wide[i - 1] : wide[i]) + wide[i] + (x < width - 1 ? wide[i + 1] : wide[i]);
  }
  const kept = new Uint8Array(size);
  let solidAfter = 0;
  for (let i = 0; i < size; i++) {
    const around =
      (i >= width ? across[i - width] : across[i]) +
      across[i] +
      (i + width < size ? across[i + width] : across[i]);
    const alpha = Math.round((pixels[i * 4 + 3] * around) / 9);
    pixels[i * 4 + 3] = alpha < ALPHA_FLOOR ? 0 : alpha;
    if (alpha >= SOLID) {
      kept[i] = 1;
      solidAfter++;
    }
  }
  return { how, kept, removed: solidBefore - solidAfter };
}

/**
 * True when the piece that was kept is the object in the box: little of it
 * lies outside the box, and it is not much smaller than the box.
 */
function fitsBox(kept, box, width, height) {
  let area = 0;
  let outside = 0;
  let left = width;
  let right = 0;
  let top = height;
  let bottom = 0;
  for (let i = 0; i < kept.length; i++) {
    if (!kept[i]) continue;
    const x = i % width;
    const y = (i - x) / width;
    area++;
    if (x < box.left || x > box.right || y < box.top || y > box.bottom) outside++;
    if (x < left) left = x;
    if (x > right) right = x;
    if (y < top) top = y;
    if (y > bottom) bottom = y;
  }
  const boxArea = (box.right - box.left) * (box.bottom - box.top);
  return outside <= area * 0.08 && (right - left) * (bottom - top) >= boxArea * 0.6;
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

/**
 * Crops the pixels to what is left in them and writes the picture, scaled so
 * its longer side is at most maxSide. Returns null when nothing is left.
 */
async function encode(pixels, width, height, maxSide) {
  const bounds = findBounds(pixels, width, height);
  if (bounds == null) return null;

  const full = new OffscreenCanvas(width, height);
  full.getContext('2d').putImageData(new ImageData(pixels, width, height), 0, 0);

  const scale = Math.min(1, maxSide / Math.max(bounds.width, bounds.height));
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
  return { blob, width: outWidth, height: outHeight, color, bounds };
}

/**
 * The last photo, kept so that `refine` can cut it again: everything the
 * background model kept, what the picker saw, the piece that was kept, and
 * the part of the photo that the picture sent for tagging shows.
 */
let last = null;

async function cutout(id, request) {
  const started = performance.now();
  last = null;
  // The cutout is still made when the picker cannot be loaded.
  const [segmenter, picker] = await Promise.all([
    loadModel(id, request),
    request.picker == null ? null : loadModel(id, request.picker).catch(() => null),
  ]);
  const loaded = performance.now();
  self.postMessage({ id, type: 'stage', stage: 'cutting' });

  const photo = await readPhoto(request.image, request.maxInput);
  const { pixels, width, height } = await removeBackground(segmenter, photo);
  const inferred = performance.now();

  let view = null;
  if (picker != null) {
    try {
      view = await lookAt(picker, photo);
    } catch {
      // Without the picker, only what is apart from the piece is removed.
    }
  }
  const everything = pixels.slice();
  const found = await keepOnePiece(view, pixels, width, height, null);
  const picked = performance.now();

  const cut = await encode(pixels, width, height, request.maxOutput);
  if (cut == null) {
    throw new Error('No garment was found in the photo.');
  }
  // The tagger is shown everything that was kept whenever something was
  // removed, so that it can say where the piece is among the other objects.
  const whole =
    found.removed > width * height * 0.005
      ? await encode(everything, width, height, request.maxOutput)
      : null;
  last = {
    id,
    everything,
    width,
    height,
    view,
    how: found.how,
    kept: found.kept,
    shown: (whole ?? cut).bounds,
  };

  self.postMessage({
    id,
    type: 'result',
    blob: cut.blob,
    width: cut.width,
    height: cut.height,
    color: cut.color,
    whole: whole?.blob ?? null,
    // Share of the photo that was kept, to spot empty or failed cutouts.
    coverage: (cut.bounds.width * cut.bounds.height) / (width * height),
    // How the piece was told from other objects: 'picker', or 'shape' when the
    // picker was missing or unsure. A second cut answers 'guide'.
    found: found.how,
    ms: {
      model: Math.round(loaded - started),
      cutout: Math.round(inferred - loaded),
      piece: Math.round(picked - inferred),
    },
  });
}

/**
 * Checks the last cutout against what the tagger said and cuts the photo
 * again when they disagree. The tagger says where the piece is in the picture
 * it was sent: a box around it, points on it (`on`) and points on the other
 * things in the picture (`off`), all in shares of that picture.
 *
 * The photo is cut again when a point of another thing lies on what was kept,
 * when a point of the piece lies on something that was removed, or when the
 * box does not fit: the picker was unsure, or its piece reaches outside the
 * box or is much smaller. The picker is then asked with all of it at once.
 * A box that takes up nearly the whole picture says nothing and is left out,
 * and a box is made a little larger, because one that cuts into the piece
 * makes the picker cut it too.
 *
 * Answers `unchanged` when the first cutout stays: the photo is no longer
 * kept, nothing disagrees, or the picker finds no piece.
 */
async function refine(id, request) {
  const photo = last;
  if (photo == null || photo.id !== request.of || photo.view == null) {
    self.postMessage({ id, type: 'result', unchanged: true });
    return;
  }
  const started = performance.now();
  const { shown, width, height, everything, kept } = photo;
  const inPhoto = (point) => ({
    x: Math.min(width - 1, Math.max(0, Math.round(shown.left + point.x * shown.width))),
    y: Math.min(height - 1, Math.max(0, Math.round(shown.top + point.y * shown.height))),
  });
  const isSolid = (point) => everything[(point.y * width + point.x) * 4 + 3] >= SOLID;
  const isKept = (point) => kept[point.y * width + point.x] === 1;
  // A point of the piece that just misses it is moved onto it.
  const reach = Math.round(Math.max(width, height) * 0.01);
  const ontoSolid = (point) => {
    if (isSolid(point)) return point;
    for (let r = 2; r <= reach; r += 2) {
      for (let k = 0; k < 8; k++) {
        const near = {
          x: Math.round(point.x + r * Math.cos((k * Math.PI) / 4)),
          y: Math.round(point.y + r * Math.sin((k * Math.PI) / 4)),
        };
        if (near.x < 0 || near.y < 0 || near.x >= width || near.y >= height) continue;
        if (isSolid(near)) return near;
      }
    }
    return null;
  };
  const yes = (request.on ?? []).map((point) => ontoSolid(inPhoto(point))).filter(Boolean);
  const no = (request.off ?? []).map(inPhoto).filter(isSolid);

  let box = null;
  const asked = request.box;
  if (asked != null) {
    const share = (asked.right - asked.left) * (asked.bottom - asked.top);
    if (share >= 0.02 && share < 0.92) {
      const padX = (asked.right - asked.left) * BOX_MARGIN;
      const padY = (asked.bottom - asked.top) * BOX_MARGIN;
      box = {
        left: Math.max(0, shown.left + (asked.left - padX) * shown.width),
        top: Math.max(0, shown.top + (asked.top - padY) * shown.height),
        right: Math.min(width - 1, shown.left + (asked.right + padX) * shown.width),
        bottom: Math.min(height - 1, shown.top + (asked.bottom + padY) * shown.height),
      };
    }
  }

  const wrong = no.some(isKept) || yes.some((point) => !isKept(point));
  const misfit = box != null && (photo.how !== 'picker' || !fitsBox(kept, box, width, height));
  let cut = null;
  let found = null;
  if ((wrong || misfit) && (yes.length > 0 || box != null)) {
    const pixels = everything.slice();
    found = await keepOnePiece(photo.view, pixels, width, height, { yes, no, box });
    cut = found == null ? null : await encode(pixels, width, height, request.maxOutput);
  }
  if (cut == null) {
    self.postMessage({ id, type: 'result', unchanged: true });
    return;
  }
  self.postMessage({
    id,
    type: 'result',
    blob: cut.blob,
    width: cut.width,
    height: cut.height,
    color: cut.color,
    whole: null,
    coverage: (cut.bounds.width * cut.bounds.height) / (width * height),
    found: found.how,
    ms: { piece: Math.round(performance.now() - started) },
  });
}

self.onmessage = (event) => {
  const { id, type, ...request } = event.data;
  const work = type === 'cutout' ? cutout : type === 'refine' ? refine : null;
  if (work == null) return;
  work(id, request).catch((error) => {
    self.postMessage({ id, type: 'error', message: String(error?.message ?? error) });
  });
};
