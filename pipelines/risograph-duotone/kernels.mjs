/**
 * Per-pipeline custom LamFlow JS kernel for /studio/risograph-duotone.
 *
 * Vite automatically code-splits this file into its own tiny chunk and loads it
 * inside the Studio Web Worker ONLY when this pipeline runs.
 * Registered natively into `lamflow::Graph` via `register_js_kernel()`.
 */

const INK_PAIRS = {
  cobalt_rose: {
    paper: [248, 243, 232],
    darkInk: [24, 58, 168],     // Cobalt Blue (shadows)
    midInk: [255, 62, 128],     // Fluorescent Pink (midtones)
  },
  indigo_vermilion: {
    paper: [246, 241, 229],
    darkInk: [22, 34, 82],      // Deep Indigo
    midInk: [236, 72, 42],      // Vermilion Red
  },
  forest_amber: {
    paper: [247, 244, 231],
    darkInk: [15, 92, 68],      // Pine Green
    midInk: [245, 158, 11],     // Warm Amber
  },
  noir_mint: {
    paper: [244, 248, 246],
    darkInk: [24, 26, 36],      // Charcoal Ink
    midInk: [16, 185, 148],     // Mint Teal
  },
};

function clamp255(v) {
  return v <= 0 ? 0 : v >= 255 ? 255 : v | 0;
}

export const kernels = {
  /**
   * RisographDuotone: two-plate rotated AM halftone screen with ink overprint
   * multiply blending, optional physical plate misregistration, and warm paper grain.
   */
  RisographDuotone(ctx) {
    const { data, width, height } = ctx.readRgba(0);
    const pairKey = ctx.optionString("ink_pair", "cobalt_rose");
    const dotSize = Math.max(2, Math.min(18, ctx.optionNumber("dot_size", 6)));
    const contrast = Math.max(0.5, Math.min(2.4, ctx.optionNumber("contrast", 1.25)));
    const shift = Math.round(Math.max(0, Math.min(14, ctx.optionNumber("ink_shift", 3))));
    const grain = Math.max(0, Math.min(0.45, ctx.optionNumber("grain", 0.14)));

    const palette = INK_PAIRS[pairKey] || INK_PAIRS.cobalt_rose;
    const [pr, pg, pb] = palette.paper;
    const [dr, dg, db] = palette.darkInk;
    const [mr, mg, mb] = palette.midInk;

    // Precompute luminance plane for fast shifted-plate sampling
    const total = width * height;
    const luma = new Float32Array(total);
    for (let i = 0; i < total; i++) {
      const p = i * 4;
      const y = (0.2126 * data[p] + 0.7152 * data[p + 1] + 0.0722 * data[p + 2]) / 255;
      let c = (y - 0.5) * contrast + 0.5;
      if (c < 0) c = 0;
      else if (c > 1) c = 1;
      luma[i] = c;
    }

    // Two halftone screen rotation angles (15 deg for dark plate, 75 deg for midtone plate)
    const cos1 = 0.9659258;
    const sin1 = 0.2588190;
    const cos2 = 0.2588190;
    const sin2 = 0.9659258;
    const invDot = 1 / dotSize;
    const maxR = 0.72;

    const out = new Uint8Array(data.length);
    let darkCoverageSum = 0;

    for (let y = 0; y < height; y++) {
      const row = y * width;
      const sy = y + shift < height ? y + shift : height - 1;
      const srow = sy * width;

      for (let x = 0; x < width; x++) {
        const idx = row + x;
        const l1 = luma[idx];
        const sx = x + shift < width ? x + shift : width - 1;
        const l2 = luma[srow + sx];

        // Plate 1 (dark ink): carries deep shadows + structure
        const darkDensity = Math.max(0, Math.min(1, (0.68 - l1) * 1.48));
        const u1 = (x * cos1 - y * sin1) * invDot;
        const v1 = (x * sin1 + y * cos1) * invDot;
        const fu1 = u1 - Math.floor(u1) - 0.5;
        const fv1 = v1 - Math.floor(v1) - 0.5;
        const d1 = Math.sqrt(fu1 * fu1 + fv1 * fv1);
        const r1 = Math.sqrt(darkDensity) * maxR;
        const ink1 = Math.max(0, Math.min(1, (r1 - d1) * 5.2 + 0.5)) * (0.28 + 0.72 * darkDensity);

        // Plate 2 (fluorescent/accent ink): carries warm midtones + highlight accents
        const midDensity = Math.max(0, Math.min(1, (0.94 - l2) * 1.18));
        const u2 = (x * cos2 - y * sin2) * invDot;
        const v2 = (x * sin2 + y * cos2) * invDot;
        const fu2 = u2 - Math.floor(u2) - 0.5;
        const fv2 = v2 - Math.floor(v2) - 0.5;
        const d2 = Math.sqrt(fu2 * fu2 + fv2 * fv2);
        const r2 = Math.sqrt(midDensity) * maxR;
        const ink2 = Math.max(0, Math.min(1, (r2 - d2) * 4.8 + 0.5)) * (0.22 + 0.78 * midDensity);

        darkCoverageSum += ink1;

        // Subtractive Risograph multiply overprint on cream archival paper
        const mR = 1 - ink2 * (1 - mr / 255);
        const mG = 1 - ink2 * (1 - mg / 255);
        const mB = 1 - ink2 * (1 - mb / 255);
        const kR = 1 - ink1 * (1 - dr / 255);
        const kG = 1 - ink1 * (1 - dg / 255);
        const kB = 1 - ink1 * (1 - db / 255);

        // Deterministic fine paper grain hash
        let gNoise = 0;
        if (grain > 0.001) {
          let h = Math.imul(x * 374761393 + y * 668265263, 1274126177);
          h ^= h >>> 16;
          gNoise = (((h & 255) / 255) - 0.5) * 255 * grain;
        }

        const p = idx * 4;
        out[p] = clamp255(pr * mR * kR + gNoise);
        out[p + 1] = clamp255(pg * mG * kG + gNoise);
        out[p + 2] = clamp255(pb * mB * kB + gNoise);
        out[p + 3] = data[p + 3];
      }
    }

    ctx.emitRgba(0, out, width, height, {
      kernel_runtime: "js",
      ink_pair: pairKey,
      dark_ink_coverage: Number((darkCoverageSum / Math.max(1, total)).toFixed(3)),
    });
  },
};
