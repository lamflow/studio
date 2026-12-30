/**
 * Per-pipeline custom LamFlow JS kernel for /studio/ascii-art.
 *
 * Demonstrates a 2-input branch-and-merge hybrid graph:
 *   Port 0 (RGBA): smoothed color plane from Rust StudioEdgeSmooth
 *   Port 1 (Gray): anti-aliased Sobel edge mask from Rust StudioEdgeInk (paper=255, ink=0)
 *
 * Pure compute only; code-split and lazy-loaded inside the Studio Web Worker only on this route.
 */

// Compact 5x7 bitmap glyphs stored as 7 rows of 5-bit MSB-first masks.
// Density ramp: ' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'
const RAMP_GLYPHS = Object.freeze([
  Object.freeze([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]), // ' '
  Object.freeze([0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x0c]), // '.'
  Object.freeze([0x00, 0x0c, 0x0c, 0x00, 0x0c, 0x0c, 0x00]), // ':'
  Object.freeze([0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00]), // '-'
  Object.freeze([0x00, 0x00, 0x1f, 0x00, 0x1f, 0x00, 0x00]), // '='
  Object.freeze([0x00, 0x04, 0x04, 0x1f, 0x04, 0x04, 0x00]), // '+'
  Object.freeze([0x00, 0x15, 0x0e, 0x1f, 0x0e, 0x15, 0x00]), // '*'
  Object.freeze([0x0a, 0x0a, 0x1f, 0x0a, 0x1f, 0x0a, 0x0a]), // '#'
  Object.freeze([0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13]), // '%'
  Object.freeze([0x0e, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0e]), // '@'
]);

// Directional contour glyphs: '-', '|', '/', ''
const EDGE_GLYPHS = Object.freeze([
  Object.freeze([0x00, 0x00, 0x00, 0x1f, 0x00, 0x00, 0x00]), // 0: horizontal '-'
  Object.freeze([0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]), // 1: vertical '|'
  Object.freeze([0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10]), // 2: NE-SW '/'
  Object.freeze([0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01]), // 3: NW-SE '\'
]);

const THEMES = Object.freeze({
  matrix: Object.freeze({
    bg: Object.freeze([5, 11, 8]),
    fg: Object.freeze([42, 245, 118]),
    edge: Object.freeze([168, 255, 198]),
    invert: false,
    trueColor: false,
  }),
  amber: Object.freeze({
    bg: Object.freeze([14, 9, 3]),
    fg: Object.freeze([255, 178, 36]),
    edge: Object.freeze([255, 228, 146]),
    invert: false,
    trueColor: false,
  }),
  color: Object.freeze({
    bg: Object.freeze([9, 13, 22]),
    fg: Object.freeze([226, 232, 240]),
    edge: Object.freeze([255, 255, 255]),
    invert: false,
    trueColor: true,
  }),
  paper: Object.freeze({
    bg: Object.freeze([246, 242, 232]),
    fg: Object.freeze([26, 29, 38]),
    edge: Object.freeze([10, 12, 18]),
    invert: true,
    trueColor: false,
  }),
});

function clamp255(v) {
  return v <= 0 ? 0 : v >= 255 ? 255 : v | 0;
}

export const kernels = {
  /**
   * AsciiArtRender: merges denoised RGBA color (port 0) with Sobel edge mask (port 1)
   * into an edge-directional 5x7 bitmap ASCII frame with optional CRT scanlines.
   */
  AsciiArtRender(ctx) {
    const { data, width, height } = ctx.readRgba(0);
    const hasEdges = !ctx.inputIsEmpty(1);
    const edgePlane = hasEdges ? ctx.readGray(1) : null;
    const edgeData = edgePlane && edgePlane.width === width && edgePlane.height === height ? edgePlane.data : null;

    const themeKey = ctx.optionString("theme", "matrix");
    const theme = THEMES[themeKey] || THEMES.matrix;
    const cellW = Math.round(Math.max(6, Math.min(18, ctx.optionNumber("cell_size", 8))));
    const cellH = Math.max(7, Math.round(cellW * 1.25));
    const contrast = Math.max(0.5, Math.min(2.4, ctx.optionNumber("contrast", 1.25)));
    const edgeBoost = Math.max(0, Math.min(1, ctx.optionNumber("edge_boost", 0.45)));
    const scanlines = ctx.optionBool("scanlines", true);

    const [bgR, bgG, bgB] = theme.bg;
    const [fgR, fgG, fgB] = theme.fg;
    const [edR, edG, edB] = theme.edge;

    const out = new Uint8Array(data.length);
    const cols = Math.ceil(width / cellW);
    const rows = Math.ceil(height / cellH);
    const rampMax = RAMP_GLYPHS.length - 1;
    const edgeThreshold = edgeBoost > 0.01 ? 0.52 - edgeBoost * 0.34 : 2.0;

    let edgeCellCount = 0;

    for (let cy = 0; cy < rows; cy++) {
      const y0 = cy * cellH;
      const y1 = y0 + cellH < height ? y0 + cellH : height;
      const ch = y1 - y0;
      const midY = y0 + (ch >> 1);

      for (let cx = 0; cx < cols; cx++) {
        const x0 = cx * cellW;
        const x1 = x0 + cellW < width ? x0 + cellW : width;
        const cw = x1 - x0;
        const midX = x0 + (cw >> 1);

        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let sumEdge = 0;
        let qTL = 0;
        let qTR = 0;
        let qBL = 0;
        let qBR = 0;
        let nTL = 0;
        let nTR = 0;
        let nBL = 0;
        let nBR = 0;
        let count = 0;

        // Sample pixels inside the cell for average RGB, quadrant luminance, and Sobel edge energy
        for (let y = y0; y < y1; y++) {
          const rowOff = y * width;
          const isTop = y < midY;
          for (let x = x0; x < x1; x++) {
            const idx = rowOff + x;
            const p = idx * 4;
            const r = data[p];
            const g = data[p + 1];
            const b = data[p + 2];
            sumR += r;
            sumG += g;
            sumB += b;

            const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if (isTop) {
              if (x < midX) {
                qTL += l;
                nTL++;
              } else {
                qTR += l;
                nTR++;
              }
            } else if (x < midX) {
              qBL += l;
              nBL++;
            } else {
              qBR += l;
              nBR++;
            }

            if (edgeData) {
              // StudioEdgeInk encodes paper=255, full_ink=0
              sumEdge += 255 - edgeData[idx];
            }
            count++;
          }
        }

        const invCount = count > 0 ? 1 / count : 0;
        const avgR = sumR * invCount;
        const avgG = sumG * invCount;
        const avgB = sumB * invCount;
        const rawLuma = (0.2126 * avgR + 0.7152 * avgG + 0.0722 * avgB) / 255;
        let luma = (rawLuma - 0.5) * contrast + 0.5;
        if (luma < 0) luma = 0;
        else if (luma > 1) luma = 1;

        const edgeStrength = edgeData ? (sumEdge * invCount) / 255 : 0;
        let glyph = null;
        let isEdgeGlyph = false;

        if (edgeStrength > edgeThreshold && nTL > 0 && nTR > 0 && nBL > 0 && nBR > 0) {
          const tl = qTL / nTL;
          const tr = qTR / nTR;
          const bl = qBL / nBL;
          const br = qBR / nBR;
          const gx = (tr + br) - (tl + bl);
          const gy = (bl + br) - (tl + tr);
          const ax = Math.abs(gx);
          const ay = Math.abs(gy);
          if (ax + ay > 10) {
            isEdgeGlyph = true;
            edgeCellCount++;
            if (ay > ax * 2.1) {
              glyph = EDGE_GLYPHS[0]; // '-'
            } else if (ax > ay * 2.1) {
              glyph = EDGE_GLYPHS[1]; // '|'
            } else if (gx * gy > 0) {
              glyph = EDGE_GLYPHS[2]; // '/'
            } else {
              glyph = EDGE_GLYPHS[3]; // ''
            }
          }
        }

        if (!glyph) {
          const density = theme.invert ? 1 - luma : luma;
          const rampIdx = Math.min(rampMax, Math.max(0, Math.round(density * rampMax)));
          glyph = RAMP_GLYPHS[rampIdx];
        }

        // Compute cell foreground ink color
        let inkR;
        let inkG;
        let inkB;
        if (theme.trueColor) {
          // Lift chroma & readability slightly so characters pop crisply on dark background
          const lift = isEdgeGlyph ? 1.24 : 0.72 + luma * 0.52;
          const edgeMix = isEdgeGlyph ? edgeBoost * 0.25 : 0;
          inkR = clamp255(avgR * lift * (1 - edgeMix) + 255 * edgeMix);
          inkG = clamp255(avgG * lift * (1 - edgeMix) + 255 * edgeMix);
          inkB = clamp255(avgB * lift * (1 - edgeMix) + 255 * edgeMix);
        } else if (theme.invert) {
          const k = isEdgeGlyph ? 1 : 0.35 + (1 - luma) * 0.65;
          inkR = clamp255(bgR + ((isEdgeGlyph ? edR : fgR) - bgR) * k);
          inkG = clamp255(bgG + ((isEdgeGlyph ? edG : fgG) - bgG) * k);
          inkB = clamp255(bgB + ((isEdgeGlyph ? edB : fgB) - bgB) * k);
        } else {
          const k = isEdgeGlyph ? Math.min(1, 0.78 + edgeStrength * 0.28) : 0.28 + luma * 0.72;
          const baseR = isEdgeGlyph ? edR : fgR;
          const baseG = isEdgeGlyph ? edG : fgG;
          const baseB = isEdgeGlyph ? edB : fgB;
          inkR = clamp255(bgR + (baseR - bgR) * k);
          inkG = clamp255(bgG + (baseG - bgG) * k);
          inkB = clamp255(bgB + (baseB - bgB) * k);
        }

        // Subtle phosphor halo tint inside dark terminal cells
        const haloMix = !theme.invert && scanlines ? (isEdgeGlyph ? 0.14 : 0.08 * luma) : 0;
        const cellBgR = clamp255(bgR + (inkR - bgR) * haloMix);
        const cellBgG = clamp255(bgG + (inkG - bgG) * haloMix);
        const cellBgB = clamp255(bgB + (inkB - bgB) * haloMix);

        // Render 5x7 glyph bitmap inside cell with clean 1px breathing room on larger cells
        const padX = cellW >= 8 ? 1 : 0;
        const padY = cellH >= 10 ? 1 : 0;
        const innerW = Math.max(1, cellW - padX * 2);
        const innerH = Math.max(1, cellH - padY * 2);

        for (let y = y0; y < y1; y++) {
          const ly = y - y0;
          const scanScale = scanlines && !theme.invert && (y & 1) === 1 ? 0.84 : 1.0;
          let rowMask = 0;
          if (ly >= padY && ly < padY + innerH) {
            const gy = Math.min(6, Math.floor(((ly - padY) * 7) / innerH));
            rowMask = glyph[gy];
          }
          const outRow = y * width;

          for (let x = x0; x < x1; x++) {
            const lx = x - x0;
            let on = false;
            if (rowMask !== 0 && lx >= padX && lx < padX + innerW) {
              const gx = Math.min(4, Math.floor(((lx - padX) * 5) / innerW));
              on = ((rowMask >> (4 - gx)) & 1) === 1;
            }
            const p = (outRow + x) * 4;
            if (on) {
              out[p] = clamp255(inkR * scanScale);
              out[p + 1] = clamp255(inkG * scanScale);
              out[p + 2] = clamp255(inkB * scanScale);
            } else {
              out[p] = clamp255(cellBgR * scanScale);
              out[p + 1] = clamp255(cellBgG * scanScale);
              out[p + 2] = clamp255(cellBgB * scanScale);
            }
            out[p + 3] = 255;
          }
        }
      }
    }

    ctx.emitRgba(0, out, width, height, {
      theme: themeKey,
      cells_x: cols,
      cells_y: rows,
      edge_cells: edgeCellCount,
      edge_ratio: Number((edgeCellCount / Math.max(1, cols * rows)).toFixed(3)),
    });
  },
};
