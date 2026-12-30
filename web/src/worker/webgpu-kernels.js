/**
 * LamFlow Studio WebGPU Compute Shader Acceleration Engine
 *
 * Accelerates the two highest-cost browser image pipelines with mathematically
 * aligned WGSL compute kernels, VRAM buffer pooling, source-image caching, and
 * optional hardware GPU timestamp-query per-node profiling:
 *
 *   1. Cartoon 5-node branch-and-merge DAG:
 *        rgba -+-> StudioEdgeSmooth -> StudioCelPosterize -+-> StudioCartoonMerge -> out
 *              +-> StudioRgbaToGray -> StudioEdgeInk ------+
 *   2. AI Matting & Hair-Level Silhouette postprocess subgraph:
 *        (matte, rgba) -> StudioMatteUpsample -> StudioGuidedRefine
 *                      -> StudioMatteCompose / StudioSilhouetteCompose -> (out, refined_alpha)
 *
 * Every kernel matches the reference Rust lamflow::Kernel math in
 * studio/crates/studio-wasm/src/{cartoon,matting}.rs and gracefully falls back
 * to the Rust WASM CPU executor when WebGPU hardware is absent or unavailable.
 */

const UNIFORM_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment
const UNIFORM_SLOTS = 28;
const TIMESTAMP_CAPACITY = 16; // Up to 8 logical LamFlow nodes (start + end)

const COMMON_WGSL = /* wgsl */ `
fn unpack_rgba(p: u32) -> vec4<f32> {
  return vec4<f32>(
    f32(p & 255u),
    f32((p >> 8u) & 255u),
    f32((p >> 16u) & 255u),
    f32((p >> 24u) & 255u)
  );
}

fn clamp_u8(v: f32) -> u32 {
  return u32(clamp(round(v), 0.0, 255.0));
}

fn pack_rgba(c: vec4<f32>) -> u32 {
  return clamp_u8(c.x)
    | (clamp_u8(c.y) << 8u)
    | (clamp_u8(c.z) << 16u)
    | (clamp_u8(c.w) << 24u);
}
`;

// Model input preprocessing (RGBA8 -> normalized NCHW float32). The output
// GPUBuffer is passed directly to ONNX Runtime Web, avoiding a CPU tensor copy.
const PREPROCESS_WGSL = COMMON_WGSL + /* wgsl */ `
struct PreprocessParams {
  sw: u32,
  sh: u32,
  dw: u32,
  dh: u32,
  mean_r: f32,
  mean_g: f32,
  mean_b: f32,
  std_r: f32,
  std_g: f32,
  std_b: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> pp_u: PreprocessParams;
@group(0) @binding(1) var<storage, read> pp_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> pp_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn resize_normalize(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= pp_u.dw || gid.y >= pp_u.dh) { return; }
  let sw = f32(pp_u.sw);
  let sh = f32(pp_u.sh);
  let dw = f32(pp_u.dw);
  let dh = f32(pp_u.dh);
  let scale_x = sw / dw;
  let scale_y = sh / dh;
  let fx = clamp((f32(gid.x) + 0.5) * scale_x - 0.5, 0.0, sw - 1.0);
  let fy = clamp((f32(gid.y) + 0.5) * scale_y - 0.5, 0.0, sh - 1.0);
  let x0 = u32(floor(fx));
  let y0 = u32(floor(fy));
  let x1 = min(x0 + 1u, pp_u.sw - 1u);
  let y1 = min(y0 + 1u, pp_u.sh - 1u);
  let wx = fx - floor(fx);
  let wy = fy - floor(fy);
  let p00 = unpack_rgba(pp_src[y0 * pp_u.sw + x0]).xyz;
  let p10 = unpack_rgba(pp_src[y0 * pp_u.sw + x1]).xyz;
  let p01 = unpack_rgba(pp_src[y1 * pp_u.sw + x0]).xyz;
  let p11 = unpack_rgba(pp_src[y1 * pp_u.sw + x1]).xyz;
  let w00 = (1.0 - wx) * (1.0 - wy);
  let w10 = wx * (1.0 - wy);
  let w01 = (1.0 - wx) * wy;
  let w11 = wx * wy;
  let rgb = (p00 * w00 + p10 * w10 + p01 * w01 + p11 * w11) * (1.0 / 255.0);
  let mean = vec3<f32>(pp_u.mean_r, pp_u.mean_g, pp_u.mean_b);
  let stddev = vec3<f32>(pp_u.std_r, pp_u.std_g, pp_u.std_b);
  let plane = pp_u.dw * pp_u.dh;
  let idx = gid.y * pp_u.dw + gid.x;
  let norm = (rgb - mean) / stddev;
  pp_dst[idx] = norm.x;
  pp_dst[plane + idx] = norm.y;
  pp_dst[2u * plane + idx] = norm.z;
}
`;

const CARTOON_WGSL = COMMON_WGSL + /* wgsl */ `
struct BilateralParams {
  w: u32,
  h: u32,
  radius: i32,
  axis: u32,       // 0 = horizontal, 1 = vertical
  inv_2s2: f32,
  inv_2c2: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> bi_u: BilateralParams;
@group(0) @binding(1) var<storage, read> bi_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> bi_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn bilateral_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= bi_u.w || gid.y >= bi_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let wi = i32(bi_u.w);
  let hi = i32(bi_u.h);
  let ci = gid.y * bi_u.w + gid.x;
  let cpx = unpack_rgba(bi_src[ci]);
  let r = bi_u.radius;

  var wsum_rgb = vec3<f32>(0.0);
  var wsum = 0.0;

  if (bi_u.axis == 0u) {
    let row = gid.y * bi_u.w;
    for (var d = -r; d <= r; d = d + 1) {
      let nx = u32(clamp(x + d, 0, wi - 1));
      let npx = unpack_rgba(bi_src[row + nx]);
      let diff = abs(cpx.x - npx.x) + abs(cpx.y - npx.y) + abs(cpx.z - npx.z);
      let df = diff * 0.5773503;
      let wt = exp(-f32(d * d) * bi_u.inv_2s2 - (df * df) * bi_u.inv_2c2);
      wsum_rgb += npx.xyz * wt;
      wsum += wt;
    }
  } else {
    for (var d = -r; d <= r; d = d + 1) {
      let ny = u32(clamp(y + d, 0, hi - 1));
      let npx = unpack_rgba(bi_src[ny * bi_u.w + gid.x]);
      let diff = abs(cpx.x - npx.x) + abs(cpx.y - npx.y) + abs(cpx.z - npx.z);
      let df = diff * 0.5773503;
      let wt = exp(-f32(d * d) * bi_u.inv_2s2 - (df * df) * bi_u.inv_2c2);
      wsum_rgb += npx.xyz * wt;
      wsum += wt;
    }
  }

  let inv = 1.0 / max(wsum, 1e-6);
  bi_dst[ci] = pack_rgba(vec4<f32>(wsum_rgb * inv, cpx.w));
}

// 1D separable halo tile: 32x16 for horizontal pass, 16x32 for vertical pass.
var<workgroup> bi_tile: array<u32, 512>;

@compute @workgroup_size(16, 16)
fn bilateral_pass_shared(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
  let wi = i32(bi_u.w);
  let hi = i32(bi_u.h);
  let r = bi_u.radius;
  let base = vec2<u32>(gid.x / 16u, gid.y / 16u) * 16u;

  // Larger radii amortize the 512-pixel workgroup halo tile. Small radii or
  // ad-hoc radii > 8 use the global-memory branch without staging.
  let use_tile = r >= 5 && r <= 8;
  if (use_tile) {
    if (bi_u.axis == 0u) {
      for (var i = lid; i < 512u; i = i + 256u) {
        let tx = i % 32u;
        let ty = i / 32u;
        let sx = u32(clamp(i32(base.x) + i32(tx) - 8, 0, wi - 1));
        let sy = u32(clamp(i32(base.y) + i32(ty), 0, hi - 1));
        bi_tile[i] = bi_src[sy * bi_u.w + sx];
      }
    } else {
      for (var i = lid; i < 512u; i = i + 256u) {
        let tx = i % 16u;
        let ty = i / 16u;
        let sx = u32(clamp(i32(base.x) + i32(tx), 0, wi - 1));
        let sy = u32(clamp(i32(base.y) + i32(ty) - 8, 0, hi - 1));
        bi_tile[i] = bi_src[sy * bi_u.w + sx];
      }
    }
    workgroupBarrier();
  }

  if (gid.x >= bi_u.w || gid.y >= bi_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let ci = gid.y * bi_u.w + gid.x;

  var wsum_rgb = vec3<f32>(0.0);
  var wsum = 0.0;
  var cpx: vec4<f32>;

  if (use_tile) {
    if (bi_u.axis == 0u) {
      let lx = (gid.x % 16u) + 8u;
      let ly = gid.y % 16u;
      let row_base = ly * 32u;
      cpx = unpack_rgba(bi_tile[row_base + lx]);
      for (var d = -r; d <= r; d = d + 1) {
        let npx = unpack_rgba(bi_tile[row_base + u32(i32(lx) + d)]);
        let diff = abs(cpx.x - npx.x) + abs(cpx.y - npx.y) + abs(cpx.z - npx.z);
        let df = diff * 0.5773503;
        let wt = exp(-f32(d * d) * bi_u.inv_2s2 - (df * df) * bi_u.inv_2c2);
        wsum_rgb += npx.xyz * wt;
        wsum += wt;
      }
    } else {
      let lx = gid.x % 16u;
      let ly = (gid.y % 16u) + 8u;
      cpx = unpack_rgba(bi_tile[ly * 16u + lx]);
      for (var d = -r; d <= r; d = d + 1) {
        let npx = unpack_rgba(bi_tile[u32(i32(ly) + d) * 16u + lx]);
        let diff = abs(cpx.x - npx.x) + abs(cpx.y - npx.y) + abs(cpx.z - npx.z);
        let df = diff * 0.5773503;
        let wt = exp(-f32(d * d) * bi_u.inv_2s2 - (df * df) * bi_u.inv_2c2);
        wsum_rgb += npx.xyz * wt;
        wsum += wt;
      }
    }
  } else {
    cpx = unpack_rgba(bi_src[ci]);
    if (bi_u.axis == 0u) {
      for (var d = -r; d <= r; d = d + 1) {
        let npx = unpack_rgba(bi_src[gid.y * bi_u.w + u32(clamp(x + d, 0, wi - 1))]);
        let diff = abs(cpx.x - npx.x) + abs(cpx.y - npx.y) + abs(cpx.z - npx.z);
        let df = diff * 0.5773503;
        let wt = exp(-f32(d * d) * bi_u.inv_2s2 - (df * df) * bi_u.inv_2c2);
        wsum_rgb += npx.xyz * wt;
        wsum += wt;
      }
    } else {
      for (var d = -r; d <= r; d = d + 1) {
        let npx = unpack_rgba(bi_src[u32(clamp(y + d, 0, hi - 1)) * bi_u.w + gid.x]);
        let diff = abs(cpx.x - npx.x) + abs(cpx.y - npx.y) + abs(cpx.z - npx.z);
        let df = diff * 0.5773503;
        let wt = exp(-f32(d * d) * bi_u.inv_2s2 - (df * df) * bi_u.inv_2c2);
        wsum_rgb += npx.xyz * wt;
        wsum += wt;
      }
    }
  }

  let inv = 1.0 / max(wsum, 1e-6);
  bi_dst[ci] = pack_rgba(vec4<f32>(wsum_rgb * inv, cpx.w));
}

struct CelParams {
  w: u32,
  h: u32,
  levels: f32,
  saturation: f32,
  softness: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> cel_u: CelParams;
@group(0) @binding(1) var<storage, read> cel_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> cel_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn cel_posterize(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cel_u.w || gid.y >= cel_u.h) { return; }
  let i = gid.y * cel_u.w + gid.x;
  let spx = unpack_rgba(cel_src[i]);
  var rgb = spx.xyz / 255.0;

  let luma = 0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
  rgb = clamp(vec3<f32>(luma) + (rgb - vec3<f32>(luma)) * cel_u.saturation, vec3<f32>(0.0), vec3<f32>(1.0));

  let new_luma = clamp(0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z, 1e-4, 1.0);
  let step_v = 1.0 / max(cel_u.levels - 1.0, 1.0);
  let scaled = new_luma / step_v;
  let floor_v = floor(scaled);
  let frac = scaled - floor_v;
  let edge = clamp((frac - (0.5 - cel_u.softness)) / (2.0 * cel_u.softness), 0.0, 1.0);
  let smooth_v = edge * edge * (3.0 - 2.0 * edge);
  let q_luma = clamp((floor_v + smooth_v) * step_v, 0.0, 1.0);

  let ratio = q_luma / new_luma;
  let out_rgb = clamp(rgb * ratio, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0;
  cel_dst[i] = pack_rgba(vec4<f32>(out_rgb, spx.w));
}

struct DimParams {
  w: u32,
  h: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> gray_u: DimParams;
@group(0) @binding(1) var<storage, read> gray_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> gray_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn rgba_to_gray(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gray_u.w || gid.y >= gray_u.h) { return; }
  let i = gid.y * gray_u.w + gid.x;
  let p = gray_src[i];
  let r = p & 255u;
  let g = (p >> 8u) & 255u;
  let b = (p >> 16u) & 255u;
  let y = (77u * r + 150u * g + 29u * b) >> 8u;
  gray_dst[i] = f32(y);
}

@group(0) @binding(0) var<uniform> g3_u: DimParams;
@group(0) @binding(1) var<storage, read> g3_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> g3_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn ink_gauss3x3(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= g3_u.w || gid.y >= g3_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let wi = i32(g3_u.w);
  let hi = i32(g3_u.h);
  let xm = u32(max(x - 1, 0));
  let xp = u32(min(x + 1, wi - 1));
  let ym = u32(max(y - 1, 0));
  let yp = u32(min(y + 1, hi - 1));
  let w = g3_u.w;

  let sum = g3_src[ym * w + xm]
    + 2.0 * g3_src[ym * w + gid.x]
    + g3_src[ym * w + xp]
    + 2.0 * g3_src[gid.y * w + xm]
    + 4.0 * g3_src[gid.y * w + gid.x]
    + 2.0 * g3_src[gid.y * w + xp]
    + g3_src[yp * w + xm]
    + 2.0 * g3_src[yp * w + gid.x]
    + g3_src[yp * w + xp];
  g3_dst[gid.y * w + gid.x] = sum * (1.0 / 16.0);
}

struct InkParams {
  w: u32,
  h: u32,
  low: f32,
  inv_span: f32,
  edge_strength: f32,
  rad: i32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> ink_u: InkParams;
@group(0) @binding(1) var<storage, read> ink_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> ink_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn ink_sobel(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ink_u.w || gid.y >= ink_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let wi = i32(ink_u.w);
  let hi = i32(ink_u.h);
  let xm = u32(max(x - 1, 0));
  let xp = u32(min(x + 1, wi - 1));
  let ym = u32(max(y - 1, 0));
  let yp = u32(min(y + 1, hi - 1));
  let w = ink_u.w;

  let tl = ink_src[ym * w + xm];
  let tc = ink_src[ym * w + gid.x];
  let tr = ink_src[ym * w + xp];
  let ml = ink_src[gid.y * w + xm];
  let mr = ink_src[gid.y * w + xp];
  let bl = ink_src[yp * w + xm];
  let bc = ink_src[yp * w + gid.x];
  let br = ink_src[yp * w + xp];

  let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
  let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
  let mag = sqrt(gx * gx + gy * gy) * 0.25;
  let t = clamp((mag - ink_u.low) * ink_u.inv_span, 0.0, 1.0);
  let smooth_v = t * t * (3.0 - 2.0 * t);
  ink_dst[gid.y * w + gid.x] = clamp(smooth_v * ink_u.edge_strength, 0.0, 1.0);
}

@compute @workgroup_size(16, 16)
fn ink_dilate_encode(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= ink_u.w || gid.y >= ink_u.h) { return; }
  let x = i32(gid.x);
  let y = i32(gid.y);
  let wi = i32(ink_u.w);
  let hi = i32(ink_u.h);
  let rad = ink_u.rad;
  let w = ink_u.w;

  var mx = 0.0;
  if (rad <= 0) {
    mx = ink_src[gid.y * w + gid.x];
  } else {
    for (var dy = -rad; dy <= rad; dy = dy + 1) {
      let ny = u32(clamp(y + dy, 0, hi - 1));
      let row = ny * w;
      for (var dx = -rad; dx <= rad; dx = dx + 1) {
        let nx = u32(clamp(x + dx, 0, wi - 1));
        mx = max(mx, ink_src[row + nx]);
      }
    }
  }
  // Match Rust edges u8 mask: 255 = clean paper, 0 = full ink
  ink_dst[gid.y * w + gid.x] = clamp(round((1.0 - mx) * 255.0), 0.0, 255.0);
}

struct MergeParams {
  w: u32,
  h: u32,
  ink_opacity: f32,
  _pad0: f32,
  ink_r: f32,
  ink_g: f32,
  ink_b: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> mrg_u: MergeParams;
@group(0) @binding(1) var<storage, read> mrg_cel: array<u32>;
@group(0) @binding(2) var<storage, read> mrg_edges: array<f32>;
@group(0) @binding(3) var<storage, read_write> mrg_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn cartoon_merge(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mrg_u.w || gid.y >= mrg_u.h) { return; }
  let i = gid.y * mrg_u.w + gid.x;
  let cel = unpack_rgba(mrg_cel[i]);
  let ink_amt = (1.0 - mrg_edges[i] / 255.0) * mrg_u.ink_opacity;
  let keep = 1.0 - ink_amt;
  let ink_rgb = vec3<f32>(mrg_u.ink_r, mrg_u.ink_g, mrg_u.ink_b);
  let out_rgb = cel.xyz * keep + ink_rgb * ink_amt;
  mrg_dst[i] = pack_rgba(vec4<f32>(out_rgb, cel.w));
}
`;

const MATTING_WGSL = COMMON_WGSL + /* wgsl */ `
struct UpsampleParams {
  dw: u32,
  dh: u32,
  mw: u32,
  mh: u32,
  norm_min: f32,
  norm_inv_span: f32,
  gamma: f32,
  _pad0: f32,
};

@group(0) @binding(0) var<uniform> up_u: UpsampleParams;
@group(0) @binding(1) var<storage, read> up_matte: array<f32>;
@group(0) @binding(2) var<storage, read_write> up_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn matte_upsample(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= up_u.dw || gid.y >= up_u.dh) { return; }
  let scale_x = f32(up_u.mw) / f32(up_u.dw);
  let scale_y = f32(up_u.mh) / f32(up_u.dh);

  let fy = clamp((f32(gid.y) + 0.5) * scale_y - 0.5, 0.0, f32(up_u.mh - 1u));
  let fx = clamp((f32(gid.x) + 0.5) * scale_x - 0.5, 0.0, f32(up_u.mw - 1u));
  let y0 = u32(floor(fy));
  let x0 = u32(floor(fx));
  let y1 = min(y0 + 1u, up_u.mh - 1u);
  let x1 = min(x0 + 1u, up_u.mw - 1u);
  let wy = fy - f32(y0);
  let wx = fx - f32(x0);

  let n00 = clamp((up_matte[y0 * up_u.mw + x0] - up_u.norm_min) * up_u.norm_inv_span, 0.0, 1.0);
  let n10 = clamp((up_matte[y0 * up_u.mw + x1] - up_u.norm_min) * up_u.norm_inv_span, 0.0, 1.0);
  let n01 = clamp((up_matte[y1 * up_u.mw + x0] - up_u.norm_min) * up_u.norm_inv_span, 0.0, 1.0);
  let n11 = clamp((up_matte[y1 * up_u.mw + x1] - up_u.norm_min) * up_u.norm_inv_span, 0.0, 1.0);

  var v = (n00 * (1.0 - wx) + n10 * wx) * (1.0 - wy)
    + (n01 * (1.0 - wx) + n11 * wx) * wy;
  v = clamp(v, 0.0, 1.0);
  if (abs(up_u.gamma - 1.0) > 1e-3) {
    v = pow(v, up_u.gamma);
  }
  let u8v = clamp(round(v * 255.0), 0.0, 255.0);
  up_dst[gid.y * up_u.dw + gid.x] = u8v / 255.0;
}

struct DimParams {
  w: u32,
  h: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> gp_u: DimParams;
@group(0) @binding(1) var<storage, read> gp_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> gp_alpha: array<f32>;
@group(0) @binding(3) var<storage, read_write> gp_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn guided_prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gp_u.w || gid.y >= gp_u.h) { return; }
  let i = gid.y * gp_u.w + gid.x;
  let px = unpack_rgba(gp_rgba[i]);
  let g = (0.299 * px.x + 0.587 * px.y + 0.114 * px.z) * (1.0 / 255.0);
  let p = gp_alpha[i];
  gp_dst[i] = vec4<f32>(g, p, g * p, g * g);
}

struct BoxParams {
  w: u32,
  h: u32,
  radius: i32,
  axis: u32, // 0 = H, 1 = V
};

@group(0) @binding(0) var<uniform> box_u: BoxParams;
@group(0) @binding(1) var<storage, read> box_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> box_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn box_mean_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
  // Each thread owns eight adjacent outputs. The first clamped window is summed
  // directly, then advanced with one subtract + one add per output:
  // O(pixels * (1 + radius / 8)) instead of O(pixels * radius). Dispatch dimensions are selected by axis.
  let r = box_u.radius;
  let w = i32(box_u.w);
  let h = i32(box_u.h);

  if (box_u.axis == 0u) {
    let base_x = i32(gid.x) * 8;
    let y = i32(gid.y);
    if (base_x >= w || y >= h) { return; }
    let row = y * w;
    let first_x0 = max(base_x - r, 0);
    let first_x1 = min(base_x + r + 1, w);
    var acc = vec4<f32>(0.0);
    for (var nx = first_x0; nx < first_x1; nx = nx + 1) {
      acc += box_src[row + nx];
    }
    var lo = first_x0;
    var hi = first_x1;
    box_dst[row + base_x] = acc / f32(hi - lo);
    for (var step = 1; step < 8; step = step + 1) {
      let x = base_x + step;
      if (x >= w) { break; }
      let leaving = x - r - 1;
      let entering = x + r;
      if (leaving >= 0) { acc -= box_src[row + leaving]; }
      if (entering < w) { acc += box_src[row + entering]; }
      lo = max(x - r, 0);
      hi = min(x + r + 1, w);
      box_dst[row + x] = acc / f32(hi - lo);
    }
  } else {
    let base_y = i32(gid.y) * 8;
    let x = i32(gid.x);
    if (x >= w || base_y >= h) { return; }
    let first_y0 = max(base_y - r, 0);
    let first_y1 = min(base_y + r + 1, h);
    var acc = vec4<f32>(0.0);
    for (var ny = first_y0; ny < first_y1; ny = ny + 1) {
      acc += box_src[ny * w + x];
    }
    var lo = first_y0;
    var hi = first_y1;
    box_dst[base_y * w + x] = acc / f32(hi - lo);
    for (var step = 1; step < 8; step = step + 1) {
      let y = base_y + step;
      if (y >= h) { break; }
      let leaving = y - r - 1;
      let entering = y + r;
      if (leaving >= 0) { acc -= box_src[leaving * w + x]; }
      if (entering < h) { acc += box_src[entering * w + x]; }
      lo = max(y - r, 0);
      hi = min(y + r + 1, h);
      box_dst[y * w + x] = acc / f32(hi - lo);
    }
  }
}

struct GuidedParams {
  w: u32,
  h: u32,
  eps: f32,
  blend: f32,
};

@group(0) @binding(0) var<uniform> gab_u: GuidedParams;
@group(0) @binding(1) var<storage, read> gab_means: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> gab_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn guided_ab(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gab_u.w || gid.y >= gab_u.h) { return; }
  let i = gid.y * gab_u.w + gid.x;
  let m = gab_means[i];
  let cov = m.z - m.x * m.y;
  let var_i = max(m.w - m.x * m.x, 0.0);
  let a = cov / (var_i + gab_u.eps);
  let b = m.y - a * m.x;
  gab_dst[i] = vec4<f32>(a, b, 0.0, 0.0);
}

@group(0) @binding(0) var<uniform> gap_u: GuidedParams;
@group(0) @binding(1) var<storage, read> gap_mean_ab: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gap_gp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> gap_dst: array<f32>;

@compute @workgroup_size(16, 16)
fn guided_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gap_u.w || gid.y >= gap_u.h) { return; }
  let i = gid.y * gap_u.w + gid.x;
  let ab = gap_mean_ab[i];
  let gp = gap_gp[i];
  let guided = clamp(ab.x * gp.x + ab.y, 0.0, 1.0);
  gap_dst[i] = guided * gap_u.blend + gp.y * (1.0 - gap_u.blend);
}

struct GaussParams {
  w: u32,
  h: u32,
  radius: i32,
  axis: u32,
  weights: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> gs_u: GaussParams;
@group(0) @binding(1) var<storage, read> gs_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> gs_dst: array<f32>;

fn gauss_weight(idx: u32) -> f32 {
  return gs_u.weights[idx >> 2u][idx & 3u];
}

@compute @workgroup_size(16, 16)
fn gauss_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= gs_u.w || gid.y >= gs_u.h) { return; }
  let r = gs_u.radius;
  let w = gs_u.w;
  var acc = 0.0;

  if (gs_u.axis == 0u) {
    let x = i32(gid.x);
    let wi = i32(w);
    let row = gid.y * w;
    for (var d = -r; d <= r; d = d + 1) {
      let nx = u32(clamp(x + d, 0, wi - 1));
      acc += gs_src[row + nx] * gauss_weight(u32(d + r));
    }
    gs_dst[row + gid.x] = acc;
  } else {
    let y = i32(gid.y);
    let hi = i32(gs_u.h);
    for (var d = -r; d <= r; d = d + 1) {
      let ny = u32(clamp(y + d, 0, hi - 1));
      acc += gs_src[ny * w + gid.x] * gauss_weight(u32(d + r));
    }
    gs_dst[gid.y * w + gid.x] = acc;
  }
}

struct PackAlphaParams {
  n: u32,
  n_u32: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> pa_u: PackAlphaParams;
@group(0) @binding(1) var<storage, read> pa_src: array<f32>;
@group(0) @binding(2) var<storage, read_write> pa_quant: array<f32>;
@group(0) @binding(3) var<storage, read_write> pa_packed: array<u32>;

@compute @workgroup_size(64)
fn quantize_pack_alpha(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= pa_u.n_u32) { return; }
  let base = idx * 4u;
  var packed = 0u;
  for (var k = 0u; k < 4u; k = k + 1u) {
    let p = base + k;
    if (p < pa_u.n) {
      let q = clamp_u8(clamp(pa_src[p], 0.0, 1.0) * 255.0);
      pa_quant[p] = f32(q) / 255.0;
      packed = packed | (q << (k * 8u));
    }
  }
  pa_packed[idx] = packed;
}

@group(0) @binding(0) var<uniform> dc_u: DimParams;
@group(0) @binding(1) var<storage, read> dc_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> dc_alpha: array<f32>;
@group(0) @binding(3) var<storage, read_write> dc_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn decontam_prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dc_u.w || gid.y >= dc_u.h) { return; }
  let i = gid.y * dc_u.w + gid.x;
  let px = unpack_rgba(dc_rgba[i]);
  let a = dc_alpha[i];
  let wt = a * a;
  dc_dst[i] = vec4<f32>(px.xyz * wt, wt);
}

@group(0) @binding(0) var<uniform> r2v_u: DimParams;
@group(0) @binding(1) var<storage, read> r2v_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> r2v_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn rgba_to_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= r2v_u.w || gid.y >= r2v_u.h) { return; }
  let i = gid.y * r2v_u.w + gid.x;
  let px = unpack_rgba(r2v_rgba[i]);
  r2v_dst[i] = vec4<f32>(px.xyz, 255.0);
}

struct MatteComposeParams {
  w: u32,
  h: u32,
  bg_mode: u32,
  decontaminate: u32,
  bg1_r: f32,
  bg1_g: f32,
  bg1_b: f32,
  _pad0: f32,
  bg2_r: f32,
  bg2_g: f32,
  bg2_b: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> mc_u: MatteComposeParams;
@group(0) @binding(1) var<storage, read> mc_rgba: array<u32>;
@group(0) @binding(2) var<storage, read> mc_alpha: array<f32>;
@group(0) @binding(3) var<storage, read> mc_decontam: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> mc_blur_bg: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> mc_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn matte_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= mc_u.w || gid.y >= mc_u.h) { return; }
  let i = gid.y * mc_u.w + gid.x;
  let src = unpack_rgba(mc_rgba[i]);
  let a = mc_alpha[i];
  let inv_a = 1.0 - a;

  var fg = src.xyz;
  if (mc_u.decontaminate != 0u && a > 0.02 && a < 0.92) {
    let m = mc_decontam[i];
    if (m.w > 1e-4) {
      let est = clamp(m.xyz / m.w, vec3<f32>(0.0), vec3<f32>(255.0));
      let t = (1.0 - a) * 0.72;
      fg = clamp(round(src.xyz * (1.0 - t) + est * t), vec3<f32>(0.0), vec3<f32>(255.0));
    }
  }

  let bg1 = vec3<f32>(mc_u.bg1_r, mc_u.bg1_g, mc_u.bg1_b);
  let bg2 = vec3<f32>(mc_u.bg2_r, mc_u.bg2_g, mc_u.bg2_b);

  if (mc_u.bg_mode == 1u) {
    mc_dst[i] = pack_rgba(vec4<f32>(fg * a + bg1 * inv_a, 255.0));
  } else if (mc_u.bg_mode == 2u) {
    let denom_x = f32(max(mc_u.w - 1u, 1u));
    let denom_y = f32(max(mc_u.h - 1u, 1u));
    let gx = f32(gid.x) / denom_x;
    let gy = f32(gid.y) / denom_y;
    let t = clamp(0.35 * gx + 0.65 * gy, 0.0, 1.0);
    let bg = bg1 * (1.0 - t) + bg2 * t;
    mc_dst[i] = pack_rgba(vec4<f32>(fg * a + bg * inv_a, 255.0));
  } else if (mc_u.bg_mode == 3u) {
    let bg_img = clamp(round(mc_blur_bg[i].xyz), vec3<f32>(0.0), vec3<f32>(255.0));
    mc_dst[i] = pack_rgba(vec4<f32>(fg * a + bg_img * inv_a, 255.0));
  } else {
    mc_dst[i] = pack_rgba(vec4<f32>(fg, a * 255.0));
  }
}

struct SilhouetteParams {
  w: u32,
  h: u32,
  bg_mode: u32,
  contrast: f32,
  fg_r: f32,
  fg_g: f32,
  fg_b: f32,
  _pad0: f32,
  bg1_r: f32,
  bg1_g: f32,
  bg1_b: f32,
  _pad1: f32,
  bg2_r: f32,
  bg2_g: f32,
  bg2_b: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> sil_u: SilhouetteParams;
@group(0) @binding(1) var<storage, read> sil_alpha: array<f32>;
@group(0) @binding(2) var<storage, read_write> sil_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn silhouette_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= sil_u.w || gid.y >= sil_u.h) { return; }
  let i = gid.y * sil_u.w + gid.x;
  var a = sil_alpha[i];
  if (abs(sil_u.contrast - 1.0) > 1e-3) {
    a = clamp((a - 0.5) * sil_u.contrast + 0.5, 0.0, 1.0);
  }
  let inv_a = 1.0 - a;
  let fg = vec3<f32>(sil_u.fg_r, sil_u.fg_g, sil_u.fg_b);
  let bg1 = vec3<f32>(sil_u.bg1_r, sil_u.bg1_g, sil_u.bg1_b);
  let bg2 = vec3<f32>(sil_u.bg2_r, sil_u.bg2_g, sil_u.bg2_b);

  if (sil_u.bg_mode == 1u) {
    sil_dst[i] = pack_rgba(vec4<f32>(fg * a + bg1 * inv_a, 255.0));
  } else if (sil_u.bg_mode == 2u) {
    let denom_x = f32(max(sil_u.w - 1u, 1u));
    let denom_y = f32(max(sil_u.h - 1u, 1u));
    let gx = f32(gid.x) / denom_x;
    let gy = f32(gid.y) / denom_y;
    let t = clamp(0.3 * gx + 0.7 * gy, 0.0, 1.0);
    let bg = bg1 * (1.0 - t) + bg2 * t;
    sil_dst[i] = pack_rgba(vec4<f32>(fg * a + bg * inv_a, 255.0));
  } else {
    sil_dst[i] = pack_rgba(vec4<f32>(fg, a * 255.0));
  }
}
`;


const COLOR_WGSL = COMMON_WGSL + /* wgsl */ `
struct ColorParams {
  w: u32,
  h: u32,
  kind: u32,
  _pad0: u32,
  lo_f: f32,
  inv_span: f32,
  blend: f32,
  vib: f32,
  warm: f32,
  cool: f32,
  gamma: f32,
  gain: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var<uniform> co_u: ColorParams;
@group(0) @binding(1) var<storage, read> co_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> co_dst: array<u32>;

fn color_vibrance(c: vec3<f32>, amount: f32) -> vec3<f32> {
  let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
  let mx = max(c.r, max(c.g, c.b));
  let mn = min(c.r, min(c.g, c.b));
  let sat = select((mx - mn) / mx, 0.0, mx <= 1e-4);
  let gain = 1.0 + amount * (1.0 - sat * 0.65);
  return clamp(luma + (c - vec3<f32>(luma)) * gain, vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(16, 16)
fn color_grade(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= co_u.w || gid.y >= co_u.h) { return; }
  let i = gid.y * co_u.w + gid.x;
  let src = unpack_rgba(co_src[i]);
  var rgb = src.rgb * (1.0 / 255.0);
  if (co_u.kind == 0u) {
    let tone = clamp((rgb - vec3<f32>(co_u.lo_f)) * co_u.inv_span, vec3<f32>(0.0), vec3<f32>(1.0));
    rgb = rgb + (tone - rgb) * co_u.blend;
  } else if (co_u.kind == 1u) {
    let x = rgb;
    let curve = x * x * (3.0 - 2.0 * x);
    rgb = x + (curve - x) * (co_u.blend * 0.75);
    let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    rgb += vec3<f32>(co_u.warm * luma, co_u.warm * 0.35 * luma, co_u.cool * (1.0 - luma));
  } else {
    let luma = max(dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
    let lifted = min(pow(luma, co_u.gamma) * co_u.gain, 1.0);
    let soft = lifted / (1.0 + 0.25 * lifted) * 1.25;
    rgb *= min(soft / luma, 2.8);
  }
  rgb = color_vibrance(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), co_u.vib);
  co_dst[i] = pack_rgba(vec4<f32>(rgb * 255.0, src.a));
}
`;

const VIDEO_WGSL = COMMON_WGSL + /* wgsl */ `
struct VideoParams {
  w: u32,
  h: u32,
  style: u32,
  _pad0: u32,
  mix: f32,
  audio_level: f32,
  progress: f32,
  chroma_shift: f32,
  reactive: u32,
  _pad1: u32,
  _pad2: u32,
  _pad3: u32,
};

@group(0) @binding(0) var<uniform> vi_u: VideoParams;
@group(0) @binding(1) var<storage, read> vi_src: array<u32>;
@group(0) @binding(2) var<storage, read_write> vi_dst: array<u32>;

fn video_round(v: f32) -> f32 {
  return floor(v + 0.5);
}

fn video_clamp_byte(v: f32) -> f32 {
  return clamp(video_round(v), 0.0, 255.0);
}

fn video_hud(rgb: vec3<f32>, x: i32, y: i32) -> vec3<f32> {
  if (vi_u.reactive == 0u || vi_u.w < 64u || vi_u.h < 48u) { return rgb; }
  let w = f32(vi_u.w);
  let h = f32(vi_u.h);
  let fy = f32(y);
  let bar_band_h = max(22.0, video_round(h * 0.11));
  let y_start = h - bar_band_h;
  if (fy < y_start) { return rgb; }
  var faded = rgb * (1.0 - ((fy - y_start) / bar_band_h) * 0.55);
  var out = vec3<f32>(video_clamp_byte(faded.r), video_clamp_byte(faded.g), video_clamp_byte(faded.b));
  let pad_x = max(12.0, video_round(w * 0.04));
  let usable_w = max(16.0, w - 2.0 * pad_x);
  let slot_w = usable_w / 28.0;
  let bar_w = max(2.0, floor(slot_w * 0.64));
  let max_bar_h = max(8.0, bar_band_h - 10.0);
  let approx = floor((f32(x) - pad_x) / slot_w);
  for (var delta = -1; delta <= 1; delta = delta + 1) {
    let b = approx + f32(delta);
    if (b < 0.0 || b >= 28.0) { continue; }
    let x0 = video_round(pad_x + b * slot_w);
    let x1 = min(w - 1.0, x0 + bar_w);
    if (f32(x) < x0 || f32(x) >= x1) { continue; }
    let u = b / 27.0;
    let center = 1.0 - abs(u - 0.5) * 1.25;
    let wave = 0.5 + 0.5 * sin(b * 0.85 + vi_u.progress * 34.0 + vi_u.audio_level * 5.0);
    let energy = clamp(0.12 + vi_u.audio_level * (0.45 + 0.75 * wave) * (0.45 + 0.55 * center), 0.1, 1.0);
    let bh = max(2.0, video_round(energy * max_bar_h));
    let y_top = max(y_start + 2.0, h - 6.0 - bh);
    if (fy >= y_top && fy <= h - 6.0) {
      let color = vec3<f32>(
        video_round(52.0 + u * 185.0),
        video_round(211.0 - u * 25.0),
        video_round(153.0 + (1.0 - u) * 85.0),
      );
      let mixed = out * 0.22 + color * 0.78;
      out = vec3<f32>(video_round(mixed.r), video_round(mixed.g), video_round(mixed.b));
    }
  }
  let progress_x = video_round(w * vi_u.progress);
  if ((fy == h - 2.0 || fy == h - 1.0) && f32(x) < progress_x) {
    out = vec3<f32>(52.0, 211.0, 153.0);
  }
  return clamp(out, vec3<f32>(0.0), vec3<f32>(255.0));
}

@compute @workgroup_size(16, 16)
fn video_stylize(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= vi_u.w || gid.y >= vi_u.h) { return; }
  let i = gid.y * vi_u.w + gid.x;
  let src = unpack_rgba(vi_src[i]);
  let x = f32(gid.x);
  let y = f32(gid.y);
  let w = f32(vi_u.w);
  let h = f32(vi_u.h);
  let nx = (x - w * 0.5) / (w * 0.5);
  let ny = (y - h * 0.5) / (h * 0.5);
  let lum = dot(src.rgb, vec3<f32>(0.299, 0.587, 0.114)) / 255.0;
  var styled = src.rgb;
  if (vi_u.mix > 0.0) {
    if (vi_u.style == 0u) {
      let vig = clamp(1.0 - (nx * nx + ny * ny) * 0.24, 0.56, 1.0);
      let curve = select(1.0 - 2.0 * (1.0 - lum) * (1.0 - lum), 2.0 * lum * lum, lum < 0.5);
      let boost = 0.72 + 0.42 * curve;
      let warm = clamp((lum - 0.38) * 1.4, 0.0, 1.0);
      let cool = clamp((0.55 - lum) * 1.4, 0.0, 1.0);
      styled = vec3<f32>((src.r * boost + warm * 24.0 - cool * 14.0) * vig, (src.g * boost + warm * 6.0 + cool * 8.0) * vig, (src.b * boost - warm * 18.0 + cool * 26.0) * vig);
    } else if (vi_u.style == 1u) {
      let shift = i32(vi_u.chroma_shift);
      let xr = clamp(i32(gid.x) + shift, 0, i32(vi_u.w) - 1);
      let xb = clamp(i32(gid.x) - shift, 0, i32(vi_u.w) - 1);
      let row = gid.y * vi_u.w;
      let rs = f32((vi_src[row + u32(xr)] >> 0u) & 255u);
      let bs = f32((vi_src[row + u32(xb)] >> 16u) & 255u);
      let vig = clamp(1.0 - (nx * nx + ny * ny) * 0.32, 0.5, 1.0);
      let scan = select(1.0, 0.84, i32(gid.y) % 2 == 1);
      styled = vec3<f32>((rs * 1.08 + 10.0) * scan * vig, (src.g * 1.02 + 6.0) * scan * vig, (bs * 0.94 + 14.0) * scan * vig);
    } else if (vi_u.style == 2u) {
      let c = pow(clamp(lum, 0.0, 1.0), 0.92);
      if (c < 0.55) {
        let t = c / 0.55;
        styled = mix(vec3<f32>(20.0, 24.0, 78.0), vec3<f32>(16.0, 185.0, 148.0), t);
      } else {
        let t = (c - 0.55) / 0.45;
        styled = mix(vec3<f32>(16.0, 185.0, 148.0), vec3<f32>(250.0, 224.0, 96.0), t);
      }
    } else if (vi_u.style == 3u) {
      let vig = clamp(1.0 - (nx * nx + ny * ny) * 0.36, 0.45, 1.0);
      let film = clamp((lum - 0.5) * 1.38 + 0.5, 0.0, 1.0) * 255.0 * vig;
      styled = vec3<f32>(film * 1.02, film, film * 0.96);
    }
  }
  var out = src.rgb * (1.0 - vi_u.mix) + styled * vi_u.mix;
  out = video_hud(vec3<f32>(video_clamp_byte(out.r), video_clamp_byte(out.g), video_clamp_byte(out.b)), i32(gid.x), i32(gid.y));
  vi_dst[i] = pack_rgba(vec4<f32>(out, src.a));
}
`;

/**
 * Mirror StudioImageAnalyze's deterministic <=16K sample telemetry. This tiny
 * CPU pass drives graph routing; all pixel work remains on the GPU.
 */
export function analyzeImageTelemetry(rgba, w, h) {
  const n = w * h;
  if (!n) throw new Error("analyzeImageTelemetry: empty image");
  if (rgba.byteLength < n * 4) throw new Error("analyzeImageTelemetry: invalid RGBA size");
  const stride = Math.max(1, Math.floor(n / 16384));
  let count = 0, sumL = 0, sumL2 = 0, sumSat = 0, dark = 0, bright = 0;
  for (let i = 0; i < n; i += stride) {
    const p = i * 4;
    const r = rgba[p] / 255, g = rgba[p + 1] / 255, b = rgba[p + 2] / 255;
    const luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    sumL += luma;
    sumL2 += luma * luma;
    sumSat += mx > 1e-6 ? (mx - mn) / mx : 0;
    if (luma < 0.25) dark++;
    if (luma > 0.92) bright++;
    count++;
  }
  const inv = 1 / Math.max(1, count);
  const meanLuma = sumL * inv;
  const round3 = (v) => Math.round(v * 1000) / 1000;
  return {
    mean_luma: round3(meanLuma),
    contrast: round3(Math.sqrt(Math.max(sumL2 * inv - meanLuma * meanLuma, 0))),
    saturation: round3(sumSat * inv),
    shadow_ratio: round3(dark * inv),
    highlight_clip: round3(bright * inv),
  };
}

/** Exact StudioAutoTone percentile histogram, in integer luma bins. */
export function computeAutoToneRange(rgba, w, h) {
  const n = w * h;
  if (!n) throw new Error("computeAutoToneRange: empty image");
  if (rgba.byteLength < n * 4) throw new Error("computeAutoToneRange: invalid RGBA size");
  const histogram = new Uint32Array(256);
  for (let p = 0; p < n * 4; p += 4) {
    histogram[(54 * rgba[p] + 183 * rgba[p + 1] + 19 * rgba[p + 2]) >> 8]++;
  }
  const lowTarget = Math.trunc(n * 0.02), highTarget = Math.trunc(n * 0.98);
  let lo = 0, hi = 255, cumulative = 0, foundLo = false, foundHi = false;
  for (let i = 0; i < 256; i++) {
    cumulative += histogram[i];
    if (!foundLo && cumulative >= lowTarget) { lo = i; foundLo = true; }
    if (!foundHi && cumulative >= highTarget) { hi = i; foundHi = true; break; }
  }
  if (hi <= lo + 8) { lo = 0; hi = 255; }
  return { lo, hi, loF: lo / 255, invSpan: 1 / Math.max((hi - lo) / 255, 0.05) };
}

function clampNum(v, lo, hi, fallback) {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(hi, Math.max(lo, n));
}

function parseHexRgb(hex, fallback) {
  const s = String(hex || "").trim().replace(/^#/, "");
  if (s.length === 6) {
    const r = parseInt(s.slice(0, 2), 16);
    const g = parseInt(s.slice(2, 4), 16);
    const b = parseInt(s.slice(4, 6), 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  if (s.length === 3) {
    const r = parseInt(s[0] + s[0], 16);
    const g = parseInt(s[1] + s[1], 16);
    const b = parseInt(s[2] + s[2], 16);
    if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
      return [r, g, b];
    }
  }
  return fallback;
}

function isSoftwareAdapter(adapter) {
  if (!adapter) return true;
  if (adapter.isFallbackAdapter) return true;
  const info = adapter.info || {};
  if (info.isFallbackAdapter) return true;
  const desc = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ");
  return /swiftshader|llvmpipe|softpipe|lavapipe|microsoft basic render|warp/i.test(desc);
}


const DEPTH_WGSL = COMMON_WGSL + /* wgsl */ `
struct DepthPrepParams {
  w: u32,
  h: u32,
  boost: f32,
  _pad0: f32,
};

@group(0) @binding(0) var<uniform> dp_u: DepthPrepParams;
@group(0) @binding(1) var<storage, read> dp_rgba: array<u32>;
@group(0) @binding(2) var<storage, read_write> dp_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn depth_highlight_prep(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dp_u.w || gid.y >= dp_u.h) { return; }
  let ci = gid.y * dp_u.w + gid.x;
  let px = unpack_rgba(dp_rgba[ci]);
  var rgb = px.xyz;
  if (dp_u.boost > 0.001) {
    let lum = (0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z) * (1.0 / 255.0);
    let hi = clamp((lum - 0.72) / 0.28, 0.0, 1.0);
    let gain = 1.0 + hi * hi * dp_u.boost;
    rgb = rgb * gain;
  }
  dp_dst[ci] = vec4<f32>(rgb, px.w);
}

struct ResampleParams {
  sw: u32,
  sh: u32,
  dw: u32,
  dh: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
  _pad3: u32,
};

@group(0) @binding(0) var<uniform> rs_u: ResampleParams;
@group(0) @binding(1) var<storage, read> rs_src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> rs_dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn depth_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= rs_u.dw || gid.y >= rs_u.dh) { return; }
  let x0 = min(gid.x * 2u, rs_u.sw - 1u);
  let y0 = min(gid.y * 2u, rs_u.sh - 1u);
  let x1 = min(x0 + 1u, rs_u.sw - 1u);
  let y1 = min(y0 + 1u, rs_u.sh - 1u);
  let a = rs_src[y0 * rs_u.sw + x0];
  let b = rs_src[y0 * rs_u.sw + x1];
  let c = rs_src[y1 * rs_u.sw + x0];
  let d = rs_src[y1 * rs_u.sw + x1];
  rs_dst[gid.y * rs_u.dw + gid.x] = (a + b + c + d) * 0.25;
}

@compute @workgroup_size(16, 16)
fn depth_upsample(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= rs_u.dw || gid.y >= rs_u.dh) { return; }
  let max_x = f32(rs_u.sw - 1u);
  let max_y = f32(rs_u.sh - 1u);
  let sx = clamp((f32(gid.x) + 0.5) * f32(rs_u.sw) / f32(rs_u.dw) - 0.5, 0.0, max_x);
  let sy = clamp((f32(gid.y) + 0.5) * f32(rs_u.sh) / f32(rs_u.dh) - 0.5, 0.0, max_y);
  let x0 = u32(floor(sx));
  let y0 = u32(floor(sy));
  let x1 = min(x0 + 1u, rs_u.sw - 1u);
  let y1 = min(y0 + 1u, rs_u.sh - 1u);
  let fx = sx - floor(sx);
  let fy = sy - floor(sy);
  let top = mix(rs_src[y0 * rs_u.sw + x0], rs_src[y0 * rs_u.sw + x1], fx);
  let bottom = mix(rs_src[y1 * rs_u.sw + x0], rs_src[y1 * rs_u.sw + x1], fx);
  rs_dst[gid.y * rs_u.dw + gid.x] = mix(top, bottom, fy);
}

struct DepthBokehParams {
  w: u32,
  h: u32,
  mode: u32,        // 0 = optical, 1 = portrait_pop, 2 = depth_fog, 3 = tilt_shift
  _pad0: u32,
  focus_depth: f32,
  focus_range: f32,
  inv_span: f32,
  inv_h: f32,
  fog_r: f32,
  fog_g: f32,
  fog_b: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> db_u: DepthBokehParams;
@group(0) @binding(1) var<storage, read> db_src: array<u32>;
@group(0) @binding(2) var<storage, read> db_depth: array<f32>;
@group(0) @binding(3) var<storage, read> db_b1: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> db_b2: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> db_b3: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> db_dst: array<u32>;

@compute @workgroup_size(16, 16)
fn depth_bokeh_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= db_u.w || gid.y >= db_u.h) { return; }
  let ci = gid.y * db_u.w + gid.x;
  let orig = unpack_rgba(db_src[ci]);
  let d = clamp(db_depth[ci], 0.0, 1.0);
  let yn = (f32(gid.y) + 0.5) * db_u.inv_h;

  var raw_dist = abs(d - db_u.focus_depth);
  if (db_u.mode == 3u) {
    let band_dist = abs(yn - (1.0 - db_u.focus_depth));
    raw_dist = band_dist * 0.72 + raw_dist * 0.28;
  }

  let t = clamp((raw_dist - db_u.focus_range * 0.5) * db_u.inv_span * 1.45, 0.0, 1.0);
  let coc = t * t * (3.0 - 2.0 * t);

  let c0 = orig.xyz;
  let c1 = db_b1[ci].xyz;
  let c2 = db_b2[ci].xyz;
  let c3 = db_b3[ci].xyz;

  let scaled = coc * 3.0;
  var rgb = c0;
  if (scaled <= 1.0) {
    rgb = mix(c0, c1, scaled);
  } else if (scaled <= 2.0) {
    rgb = mix(c1, c2, scaled - 1.0);
  } else {
    rgb = mix(c2, c3, clamp(scaled - 2.0, 0.0, 1.0));
  }

  if (db_u.mode == 1u) {
    let in_focus = 1.0 - coc;
    let lum = 0.299 * rgb.x + 0.587 * rgb.y + 0.114 * rgb.z;
    let sat_gain = 1.0 + in_focus * 0.10 - coc * 0.14;
    let bri_gain = 1.0 + in_focus * 0.04 - coc * 0.10;
    let sat = vec3<f32>(lum) + (rgb - vec3<f32>(lum)) * sat_gain;
    rgb = vec3<f32>(sat.x * bri_gain, sat.y * bri_gain, sat.z * (bri_gain + coc * 0.03));
  } else if (db_u.mode == 2u) {
    let far = clamp(1.0 - d, 0.0, 1.0);
    let fog = clamp(far * far * 0.52, 0.0, 0.58);
    let fog_c = vec3<f32>(db_u.fog_r, db_u.fog_g, db_u.fog_b);
    rgb = mix(rgb, fog_c, fog);
  }

  db_dst[ci] = pack_rgba(vec4<f32>(rgb, orig.w));
}
`;

/**
 * Every entry point uses binding 0 as a dynamically-offset uniform. Explicit layouts
 * let us reuse one bind group for every uniform slot in the shared slab instead of
 * allocating a fresh bind group for each dispatch.
 */
function createStudioPipeline(device, module, entryPoint, bindingKinds) {
  const bindGroupLayout = device.createBindGroupLayout({
    label: `lamflow-studio-layout-${entryPoint}`,
    entries: bindingKinds.map((kind, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer: kind === "u"
        ? { type: "uniform", hasDynamicOffset: true, minBindingSize: 0 }
        : { type: kind === "rw" ? "storage" : "read-only-storage" },
    })),
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  return device.createComputePipeline({
    label: `lamflow-studio-${entryPoint}`,
    layout: pipelineLayout,
    compute: { module, entryPoint },
  });
}

class UniformSlab {
  constructor(device) {
    this.device = device;
    this.buf = device.createBuffer({
      size: UNIFORM_STRIDE * UNIFORM_SLOTS,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.arrayBuf = new ArrayBuffer(UNIFORM_STRIDE * UNIFORM_SLOTS);
    this.dv = new DataView(this.arrayBuf);
    this.cursor = 0;
  }

  reset() {
    this.cursor = 0;
  }

  alloc(size, writer) {
    if (this.cursor >= UNIFORM_SLOTS) {
      throw new Error("WebGPU UniformSlab overflow");
    }
    const offset = this.cursor * UNIFORM_STRIDE;
    this.cursor += 1;
    new Uint8Array(this.arrayBuf, offset, size).fill(0);
    writer(this.dv, offset);
    return { buffer: this.buf, offset, size };
  }

  flush() {
    if (this.cursor === 0) return;
    this.device.queue.writeBuffer(this.buf, 0, this.arrayBuf, 0, this.cursor * UNIFORM_STRIDE);
  }

  destroy() {
    this.buf?.destroy();
  }
}

export class WebGpuStudioEngine {
  constructor() {
    this.initPromise = null;
    this._initMode = null;
    this.ready = false;
    this.device = null;
    this.adapterInfo = null;
    this.isSoftware = false;
    this.hasTimestamp = false;
    this.hasF16 = false;
    this.maxStorageBinding = 0;

    this.slab = null;
    this.querySet = null;
    this.queryResolveBuf = null;
    this.queryReadBuf = null;

    this.cartoonPipes = null;
    this.mattingPipes = null;
    this.depthPipes = null;
    this.preprocessPipe = null;
    this.colorPipe = null;
    this.videoPipe = null;

    this.pool = null;
    this.uploadedImageKey = null;
    this.matteBuf = null;
    this.matteKey = null;
    this.matteLen = 0;

    // Bind groups are stable for a pipeline + resource-buffer tuple. Dynamic
    // uniform offsets are supplied at dispatch time and intentionally excluded
    // from the cache key so all slab slots share the same bind group.
    this._bindGroupCache = new Map();
    this._pipelineIds = new WeakMap();
    this._bufferIds = new WeakMap();
    this._nextPipelineId = 1;
    this._nextBufferId = 1;
    this._passes = new WeakMap();
  }

  async init(mode = "auto") {
    if (mode === "off") {
      this.dispose();
      return { available: false, reason: "disabled" };
    }
    if (this.initPromise && this._initMode === mode) {
      return this.initPromise;
    }
    this._initMode = mode;
    this.initPromise = this._doInit(mode);
    return this.initPromise;
  }

  async _doInit(mode) {
    try {
      if (!self.navigator?.gpu) {
        return { available: false, reason: "no-navigator-gpu" };
      }
      let adapter = await self.navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter && mode === "force") {
        adapter = await self.navigator.gpu.requestAdapter({ forceFallbackAdapter: true });
      }
      if (!adapter) {
        return { available: false, reason: "no-adapter" };
      }

      const software = isSoftwareAdapter(adapter);
      if (software && mode !== "force") {
        const info = adapter.info || {};
        return {
          available: false,
          reason: "software-adapter",
          isSoftware: true,
          vendor: info.vendor || "",
          architecture: info.architecture || "",
          device: info.device || "",
          description: info.description || "",
        };
      }

      const wantTimestamp = adapter.features?.has("timestamp-query") ?? false;
      const hasF16 = adapter.features?.has("shader-f16") ?? false;
      let device = null;
      let hasTimestamp = false;
      let deviceHasF16 = false;
      // ORT's FP16 WebGPU EP needs shader-f16 enabled on the SAME device used
      // by our compute pipelines; otherwise a second device and CPU round-trip
      // would be required between preprocessing and inference.
      const requiredFeatures = [];
      if (wantTimestamp) requiredFeatures.push("timestamp-query");
      if (hasF16) requiredFeatures.push("shader-f16");
      try {
        device = await adapter.requestDevice({ requiredFeatures });
        hasTimestamp = wantTimestamp;
        deviceHasF16 = hasF16;
      } catch {
        const fallbackFeatures = wantTimestamp ? ["timestamp-query"] : [];
        try {
          device = await adapter.requestDevice({ requiredFeatures: fallbackFeatures });
          hasTimestamp = wantTimestamp;
        } catch {
          device = await adapter.requestDevice();
          hasTimestamp = false;
        }
      }

      this.device = device;
      this.adapterInfo = adapter.info || {};
      this.isSoftware = software;
      this.hasTimestamp = hasTimestamp;
      this.hasF16 = deviceHasF16;
      this.maxStorageBinding = device.limits?.maxStorageBufferBindingSize || 134217728;
      this.slab = new UniformSlab(device);

      if (hasTimestamp) {
        this.querySet = device.createQuerySet({ type: "timestamp", count: TIMESTAMP_CAPACITY });
        this.queryResolveBuf = device.createBuffer({
          size: TIMESTAMP_CAPACITY * 8,
          usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        this.queryReadBuf = device.createBuffer({
          size: TIMESTAMP_CAPACITY * 8,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }

      device.lost.then(() => {
        this.dispose();
      });

      this.ready = true;
      return {
        available: true,
        isSoftware: software,
        hasTimestamp,
        hasF16: deviceHasF16,
        vendor: this.adapterInfo.vendor || "",
        architecture: this.adapterInfo.architecture || "",
        device: this.adapterInfo.device || "",
        description: this.adapterInfo.description || "",
      };
    } catch (err) {
      this.dispose();
      return { available: false, reason: err?.message || String(err) };
    }
  }

  dispose() {
    this.ready = false;
    this.initPromise = null;
    this.cartoonPipes = null;
    this.mattingPipes = null;
    this.depthPipes = null;
    this.preprocessPipe = null;
    this.colorPipe = null;
    this.videoPipe = null;
    this._destroyPool();
    this.matteBuf?.destroy();
    this.matteBuf = null;
    this.matteKey = null;
    this.matteLen = 0;
    this.slab?.destroy();
    this.slab = null;
    this.querySet?.destroy();
    this.querySet = null;
    this.queryResolveBuf?.destroy();
    this.queryResolveBuf = null;
    this.queryReadBuf?.destroy();
    this.queryReadBuf = null;
    try {
      this.device?.destroy();
    } catch {
      // ignore
    }
    this.device = null;
  }

  releaseBuffers() {
    this._destroyPool();
    if (this.matteBuf) {
      try {
        this.matteBuf.destroy();
      } catch {
        // ignore
      }
      this.matteBuf = null;
      this.matteKey = null;
      this.matteLen = 0;
    }
  }

  _destroyPool() {
    this._bindGroupCache.clear();
    if (!this.pool) return;
    for (const buf of Object.values(this.pool)) {
      if (buf && typeof buf.destroy === "function") {
        buf.destroy();
      }
    }
    this.pool = null;
    this.uploadedImageKey = null;
  }

  _ensurePool(w, h, needVec4, needDepth = false) {
    const n = w * h;
    const rgbaBytes = n * 4;
    const vec4Bytes = n * 16;
    const packedAlphaBytes = Math.ceil(n / 4) * 4;

    if (needVec4 && vec4Bytes > this.maxStorageBinding) {
      throw new Error("Image exceeds WebGPU maxStorageBufferBindingSize");
    }
    if (rgbaBytes > this.maxStorageBinding) {
      throw new Error("Image exceeds WebGPU maxStorageBufferBindingSize");
    }

    if (this.pool && this.pool.w === w && this.pool.h === h) {
      if (needVec4 && !this.pool.vec4A) {
        const S = GPUBufferUsage.STORAGE;
        this.pool.vec4A = this.device.createBuffer({ size: vec4Bytes, usage: S });
        this.pool.vec4B = this.device.createBuffer({ size: vec4Bytes, usage: S });
        this.pool.vec4C = this.device.createBuffer({ size: vec4Bytes, usage: S });
        this.pool.packedAlpha = this.device.createBuffer({
          size: packedAlphaBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.pool.readAlpha = this.device.createBuffer({
          size: packedAlphaBytes,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }
      if (needDepth && !this.pool.vec4D) {
        const S = GPUBufferUsage.STORAGE;
        this.pool.vec4D = this.device.createBuffer({ size: vec4Bytes, usage: S });
        this.pool.vec4E = this.device.createBuffer({ size: vec4Bytes, usage: S });
        const halfW = Math.ceil(w / 2), halfH = Math.ceil(h / 2);
        const quarterW = Math.ceil(halfW / 2), quarterH = Math.ceil(halfH / 2);
        this.pool.pyramidHalfA = this.device.createBuffer({ size: halfW * halfH * 16, usage: S });
        this.pool.pyramidHalfB = this.device.createBuffer({ size: halfW * halfH * 16, usage: S });
        this.pool.pyramidQuarterA = this.device.createBuffer({ size: quarterW * quarterH * 16, usage: S });
        this.pool.pyramidQuarterB = this.device.createBuffer({ size: quarterW * quarterH * 16, usage: S });
      }
      return this.pool;
    }

    this._destroyPool();
    const d = this.device;
    const S = GPUBufferUsage.STORAGE;
    const pool = {
      w,
      h,
      n,
      rgbaBytes,
      packedAlphaBytes,
      srcRgba: d.createBuffer({ size: rgbaBytes, usage: S | GPUBufferUsage.COPY_DST }),
      rgbaA: d.createBuffer({ size: rgbaBytes, usage: S | GPUBufferUsage.COPY_SRC }),
      rgbaB: d.createBuffer({ size: rgbaBytes, usage: S | GPUBufferUsage.COPY_DST }),
      scalarA: d.createBuffer({ size: rgbaBytes, usage: S }),
      scalarB: d.createBuffer({ size: rgbaBytes, usage: S }),
      readRgba: d.createBuffer({ size: rgbaBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      vec4A: null,
      vec4B: null,
      vec4C: null,
      vec4D: null,
      vec4E: null,
      pyramidHalfA: null,
      pyramidHalfB: null,
      pyramidQuarterA: null,
      pyramidQuarterB: null,
      packedAlpha: null,
      readAlpha: null,
    };
    if (needVec4) {
      pool.vec4A = d.createBuffer({ size: vec4Bytes, usage: S });
      pool.vec4B = d.createBuffer({ size: vec4Bytes, usage: S });
      pool.vec4C = d.createBuffer({ size: vec4Bytes, usage: S });
      pool.packedAlpha = d.createBuffer({ size: packedAlphaBytes, usage: S | GPUBufferUsage.COPY_SRC });
      pool.readAlpha = d.createBuffer({ size: packedAlphaBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    if (needDepth) {
      pool.vec4D = d.createBuffer({ size: vec4Bytes, usage: S });
      pool.vec4E = d.createBuffer({ size: vec4Bytes, usage: S });
      const halfW = Math.ceil(w / 2), halfH = Math.ceil(h / 2);
      const quarterW = Math.ceil(halfW / 2), quarterH = Math.ceil(halfH / 2);
      pool.pyramidHalfA = d.createBuffer({ size: halfW * halfH * 16, usage: S });
      pool.pyramidHalfB = d.createBuffer({ size: halfW * halfH * 16, usage: S });
      pool.pyramidQuarterA = d.createBuffer({ size: quarterW * quarterH * 16, usage: S });
      pool.pyramidQuarterB = d.createBuffer({ size: quarterW * quarterH * 16, usage: S });
    }
    this.pool = pool;
    return pool;
  }

  _uploadSourceRgba(pool, rgba, imageKey) {
    const key = imageKey ? imageKey + "@" + pool.w + "x" + pool.h : null;
    if (key && this.uploadedImageKey === key) {
      return;
    }
    this.device.queue.writeBuffer(pool.srcRgba, 0, rgba.buffer, rgba.byteOffset, pool.rgbaBytes);
    this.uploadedImageKey = key;
  }

  _uploadMatte(matte, mw, mh, cacheKey) {
    const len = mw * mh;
    const bytes = len * 4;
    const key = cacheKey ? cacheKey + "@" + mw + "x" + mh : null;
    if (this.matteBuf && key && this.matteKey === key && this.matteLen === len) {
      return this.matteBuf;
    }
    if (!this.matteBuf || this.matteLen !== len) {
      this._bindGroupCache.clear();
      this.matteBuf?.destroy();
      this.matteBuf = this.device.createBuffer({
        size: Math.max(4, bytes),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.matteLen = len;
    }
    this.device.queue.writeBuffer(this.matteBuf, 0, matte.buffer, matte.byteOffset, bytes);
    this.matteKey = key;
    return this.matteBuf;
  }

  _ensureColorPipeline() {
    if (this.colorPipe) return this.colorPipe;
    const mod = this.device.createShaderModule({ label: "lamflow-studio-color", code: COLOR_WGSL });
    this.colorPipe = createStudioPipeline(this.device, mod, "color_grade", ["u", "ro", "rw"]);
    return this.colorPipe;
  }

  _ensureVideoPipeline() {
    if (this.videoPipe) return this.videoPipe;
    const mod = this.device.createShaderModule({ label: "lamflow-studio-video", code: VIDEO_WGSL });
    this.videoPipe = createStudioPipeline(this.device, mod, "video_stylize", ["u", "ro", "rw"]);
    return this.videoPipe;
  }

  async _runSinglePass(pipe, rgba, w, h, uniformSize, writer, nodeName, imageKey = null) {
    const pool = this._ensurePool(w, h, false);
    this._uploadSourceRgba(pool, rgba, imageKey);
    const slab = this.slab;
    slab.reset();
    const uniform = slab.alloc(uniformSize, writer);
    slab.flush();
    const enc = this.device.createCommandEncoder({ label: `lamflow-studio-${nodeName}` });
    this._dispatch2d(
      enc,
      pipe,
      [uniform, { buffer: pool.srcRgba }, { buffer: pool.rgbaA }],
      Math.ceil(w / 16),
      Math.ceil(h / 16),
      this._tsDesc(0, 1),
    );
    this._endPass(enc);
    enc.copyBufferToBuffer(pool.rgbaA, 0, pool.readRgba, 0, pool.rgbaBytes);
    const nodeNames = [nodeName];
    if (this.hasTimestamp && this.querySet) {
      enc.resolveQuerySet(this.querySet, 0, 2, this.queryResolveBuf, 0);
      enc.copyBufferToBuffer(this.queryResolveBuf, 0, this.queryReadBuf, 0, 16);
    }
    const t0 = performance.now();
    this.device.queue.submit([enc.finish()]);
    await pool.readRgba.mapAsync(GPUMapMode.READ);
    const outRgba = new Uint8Array(pool.readRgba.getMappedRange().slice(0, pool.rgbaBytes));
    pool.readRgba.unmap();
    const { timings, nodeStats } = await this._readTimestamps(nodeNames, performance.now() - t0);
    return { rgba: outRgba, width: w, height: h, timings, nodeStats, steps: 1 };
  }

  async runColorKernel(kind, rgba, w, h, params = {}, imageKey = null) {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const kinds = { auto: 0, film: 1, lowlight: 2 };
    const code = kinds[kind];
    if (code === undefined) throw new Error(`Unknown WebGPU color kernel: ${kind}`);
    const pipe = this._ensureColorPipeline();
    const strength = clampNum(params.strength, 0, 1.5, 0.75);
    const vibrance = clampNum(params.vibrance, -0.5, 1, kind === "auto" ? 0.28 : 0.22);
    const blend = Math.min(1, strength * (kind === "auto" ? 0.85 : 0.65));
    const vib = vibrance * Math.min(strength, 1);
    const range = kind === "auto" ? computeAutoToneRange(rgba, w, h) : { loF: 0, invSpan: 1 };
    const shadowLift = clampNum(params.shadow_lift, 0, 1, 0.55);
    const gamma = Math.min(1, Math.max(0.38, 1 / (1 + 0.95 * strength * shadowLift)));
    const gain = 1 + 0.35 * strength;
    const result = await this._runSinglePass(
      pipe,
      rgba,
      w,
      h,
      64,
      (dv, o) => {
        dv.setUint32(o + 0, w, true);
        dv.setUint32(o + 4, h, true);
        dv.setUint32(o + 8, code, true);
        dv.setFloat32(o + 16, range.loF, true);
        dv.setFloat32(o + 20, range.invSpan, true);
        dv.setFloat32(o + 24, blend, true);
        dv.setFloat32(o + 28, vib, true);
        dv.setFloat32(o + 32, kind === "film" ? 0.045 * blend : 0, true);
        dv.setFloat32(o + 36, kind === "film" ? 0.04 * blend : 0, true);
        dv.setFloat32(o + 40, gamma, true);
        dv.setFloat32(o + 44, gain, true);
      },
      kind === "auto" ? "auto_tone" : kind === "film" ? "film_grade" : "low_light",
      imageKey,
    );
    return { ...result, routeBranch: kind === "auto" ? "tone_stretch" : kind === "film" ? "film_grade" : "night_boost" };
  }

  async runVideoStylize(rgba, w, h, params = {}, imageKey = null, nodeName = "video_fx") {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const pipe = this._ensureVideoPipeline();
    const style = String(params.style ?? params.video_style ?? "cinema").toLowerCase();
    const styleCode =
      style === "cinema"
        ? 0
        : style === "retro_crt" || style === "crt"
          ? 1
          : style === "duotone"
            ? 2
            : style === "bw_noir" || style === "noir"
              ? 3
              : 4;
    const rawIntensity = params.intensity ?? params.video_intensity;
    const mix = clampNum(Number(rawIntensity) / 100, 0, 1, 0.8);
    const audioLevel = clampNum(params.audio_level, 0, 1, 0.35);
    const progress = clampNum(params.frame_progress, 0, 1, 0);
    const chromaShift = styleCode === 1 ? Math.max(1, Math.round(w * 0.004 * mix)) : 0;
    const reactive = params.audio_reactive === false || params.audio_reactive === "false" ? 0 : 1;
    return this._runSinglePass(
      pipe,
      rgba,
      w,
      h,
      48,
      (dv, o) => {
        dv.setUint32(o + 0, w, true);
        dv.setUint32(o + 4, h, true);
        dv.setUint32(o + 8, styleCode, true);
        dv.setFloat32(o + 16, mix, true);
        dv.setFloat32(o + 20, audioLevel, true);
        dv.setFloat32(o + 24, progress, true);
        dv.setFloat32(o + 28, chromaShift, true);
        dv.setUint32(o + 32, reactive, true);
      },
      nodeName,
      imageKey,
    );
  }

  _ensurePreprocessPipeline() {
    if (this.preprocessPipe) return this.preprocessPipe;
    const mod = this.device.createShaderModule({ label: "lamflow-studio-preprocess", code: PREPROCESS_WGSL });
    this.preprocessPipe = createStudioPipeline(this.device, mod, "resize_normalize", ["u", "ro", "rw"]);
    return this.preprocessPipe;
  }

  /**
   * Produce an ORT-compatible NCHW tensor without reading it back to the CPU.
   * The caller owns the returned GPUBuffer and must destroy it after inference.
   * Source uploads still use the shared pool, so subsequent postprocess passes
   * can reuse the same image when its dimensions are unchanged.
   */
  runModelInput(rgba, w, h, modelSpec, targetW, targetH, imageKey = null) {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const dw = Math.max(1, Math.round(targetW));
    const dh = Math.max(1, Math.round(targetH));
    if (rgba.byteLength < w * h * 4) throw new Error("Invalid RGBA input size");
    const bytes = 3 * dw * dh * 4;
    if (bytes > this.maxStorageBinding) throw new Error("Model input exceeds WebGPU maxStorageBufferBindingSize");

    const pool = this._ensurePool(w, h, false);
    this._uploadSourceRgba(pool, rgba, imageKey);
    const pipe = this._ensurePreprocessPipeline();
    const output = this.device.createBuffer({
      label: "lamflow-ort-model-input",
      size: bytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    let destroyed = false;
    const destroy = () => {
      if (destroyed) return;
      destroyed = true;
      try { output.destroy(); } catch { /* already destroyed */ }
    };

    const t0 = performance.now();
    const slab = this.slab;
    slab.reset();
    const [mr, mg, mb] = modelSpec.mean;
    const [sr, sg, sb] = modelSpec.std;
    const uniform = slab.alloc(48, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setUint32(o + 8, dw, true);
      dv.setUint32(o + 12, dh, true);
      dv.setFloat32(o + 16, mr, true);
      dv.setFloat32(o + 20, mg, true);
      dv.setFloat32(o + 24, mb, true);
      dv.setFloat32(o + 28, sr, true);
      dv.setFloat32(o + 32, sg, true);
      dv.setFloat32(o + 36, sb, true);
    });
    slab.flush();

    const enc = this.device.createCommandEncoder({ label: "model-resize-normalize" });
    // Bypass _bindGroupCache because `output` is a per-call ephemeral GPUBuffer.
    this._dispatch2d(
      enc,
      pipe,
      [uniform, { buffer: pool.srcRgba }, { buffer: output, size: bytes }],
      Math.ceil(dw / 16),
      Math.ceil(dh / 16),
      undefined,
      false,
    );
    this._endPass(enc);
    this.device.queue.submit([enc.finish()]);
    return {
      buffer: output,
      shape: [1, 3, dh, dw],
      byteLength: bytes,
      ms: Math.max(0.1, performance.now() - t0),
      destroy,
    };
  }

  _ensureCartoonPipelines() {
    if (this.cartoonPipes) return this.cartoonPipes;
    const d = this.device;
    const mod = d.createShaderModule({ label: "lamflow-studio-cartoon", code: CARTOON_WGSL });
    const three = ["u", "ro", "rw"];
    const four = ["u", "ro", "ro", "rw"];
    const mk = (entryPoint, kinds = three) => createStudioPipeline(d, mod, entryPoint, kinds);
    this.cartoonPipes = {
      bilateral: mk("bilateral_pass"),
      bilateralShared: mk("bilateral_pass_shared"),
      cel: mk("cel_posterize"),
      gray: mk("rgba_to_gray"),
      gauss3: mk("ink_gauss3x3"),
      sobel: mk("ink_sobel"),
      dilate: mk("ink_dilate_encode"),
      merge: mk("cartoon_merge", four),
    };
    return this.cartoonPipes;
  }

  _ensureMattingPipelines() {
    if (this.mattingPipes) return this.mattingPipes;
    const d = this.device;
    const mod = d.createShaderModule({ label: "lamflow-studio-matting", code: MATTING_WGSL });
    const three = ["u", "ro", "rw"];
    const four = ["u", "ro", "ro", "rw"];
    const mk = (entryPoint, kinds = three) => createStudioPipeline(d, mod, entryPoint, kinds);
    this.mattingPipes = {
      upsample: mk("matte_upsample"),
      guidedPrepare: mk("guided_prepare", four),
      boxMean: mk("box_mean_vec4"),
      guidedAb: mk("guided_ab"),
      guidedApply: mk("guided_apply", four),
      gaussF32: mk("gauss_f32"),
      packAlpha: mk("quantize_pack_alpha", ["u", "ro", "rw", "rw"]),
      decontamPrepare: mk("decontam_prepare", four),
      rgbaToVec4: mk("rgba_to_vec4"),
      matteCompose: mk("matte_compose", ["u", "ro", "ro", "ro", "ro", "rw"]),
      silhouetteCompose: mk("silhouette_compose"),
    };
    return this.mattingPipes;
  }

  _ensureDepthPipelines() {
    if (this.depthPipes) return this.depthPipes;
    const d = this.device;
    const mod = d.createShaderModule({ label: "lamflow-studio-depth", code: DEPTH_WGSL });
    const three = ["u", "ro", "rw"];
    const mk = (entryPoint, kinds = three) => createStudioPipeline(d, mod, entryPoint, kinds);
    this.depthPipes = {
      highlightPrep: mk("depth_highlight_prep"),
      downsample: mk("depth_downsample"),
      upsample: mk("depth_upsample"),
      bokehCompose: mk("depth_bokeh_compose", ["u", "ro", "ro", "ro", "ro", "ro", "rw"]),
    };
    return this.depthPipes;
  }

  _pipelineId(pipeline) {
    let id = this._pipelineIds.get(pipeline);
    if (!id) {
      id = this._nextPipelineId++;
      this._pipelineIds.set(pipeline, id);
    }
    return id;
  }

  _bufferId(buffer) {
    let id = this._bufferIds.get(buffer);
    if (!id) {
      id = this._nextBufferId++;
      this._bufferIds.set(buffer, id);
    }
    return id;
  }

  _createBindGroup(pipeline, bindings) {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: bindings.map((resource, binding) => ({
        binding,
        // Binding 0 uses a dynamic offset. Its bind-group resource must stay at
        // offset zero; the slab slot is supplied to setBindGroup() below.
        resource: binding === 0
          ? { buffer: resource.buffer, size: resource.size || undefined }
          : resource,
      })),
    });
  }

  _bindGroup(pipeline, bindings) {
    const key = this._pipelineId(pipeline) + ":" + bindings
      .map((resource, binding) => binding === 0
        ? `${this._bufferId(resource.buffer)}@dynamic/${resource.size || 0}`
        : `${this._bufferId(resource.buffer)}@${resource.offset || 0}/${resource.size || 0}`)
      .join(",");
    let entry = this._bindGroupCache.get(key);
    if (entry) return entry;
    entry = { group: this._createBindGroup(pipeline, bindings) };
    if (this._bindGroupCache.size >= 512) this._bindGroupCache.clear();
    this._bindGroupCache.set(key, entry);
    return entry;
  }

  _endPass(encoder) {
    const current = this._passes.get(encoder);
    if (!current) return;
    current.pass.end();
    this._passes.delete(encoder);
  }

  _dispatch2d(encoder, pipeline, bindings, wgX, wgY, tsWrites = undefined, cacheBindGroup = true) {
    if (tsWrites) this._endPass(encoder);
    let current = this._passes.get(encoder);
    if (!current) {
      current = {
        pass: encoder.beginComputePass(tsWrites ? { timestampWrites: tsWrites } : undefined),
      };
      this._passes.set(encoder, current);
    }
    const bg = cacheBindGroup
      ? this._bindGroup(pipeline, bindings).group
      : this._createBindGroup(pipeline, bindings);
    const dynamicOffset = bindings[0]?.offset || 0;
    current.pass.setPipeline(pipeline);
    current.pass.setBindGroup(0, bg, [dynamicOffset]);
    current.pass.dispatchWorkgroups(wgX, wgY);
  }

  _dispatchBox(encoder, pipeline, bindings, w, h, axis) {
    const wgX = axis === 0 ? Math.ceil(w / 128) : Math.ceil(w / 16);
    const wgY = axis === 0 ? Math.ceil(h / 16) : Math.ceil(h / 128);
    this._dispatch2d(encoder, pipeline, bindings, wgX, wgY);
  }

  _tsDesc(startIdx, endIdx) {
    if (!this.hasTimestamp || !this.querySet) return undefined;
    const d = { querySet: this.querySet };
    if (startIdx !== null && startIdx !== undefined) d.beginningOfPassWriteIndex = startIdx;
    if (endIdx !== null && endIdx !== undefined) d.endOfPassWriteIndex = endIdx;
    return d;
  }

  async _readTimestamps(nodeNames, fallbackWallMs) {
    const timings = {};
    const nodeStats = [];
    let gotGpuTicks = false;

    if (this.hasTimestamp && this.queryReadBuf) {
      await this.queryReadBuf.mapAsync(GPUMapMode.READ);
      const raw = new BigUint64Array(this.queryReadBuf.getMappedRange().slice(0, nodeNames.length * 2 * 8));
      this.queryReadBuf.unmap();

      let totalNs = 0n;
      const nodeNs = [];
      for (let i = 0; i < nodeNames.length; i++) {
        const t0 = raw[i * 2];
        const t1 = raw[i * 2 + 1];
        const dt = t1 > t0 ? t1 - t0 : 0n;
        nodeNs.push(dt);
        totalNs += dt;
      }

      if (totalNs > 0n) {
        gotGpuTicks = true;
        for (let i = 0; i < nodeNames.length; i++) {
          const us = Number(nodeNs[i]) / 1000;
          const ms = Math.max(0.05, Number((us / 1000).toFixed(2)));
          timings[nodeNames[i]] = ms;
          nodeStats.push({
            nodeName: nodeNames[i],
            calls: 1,
            totalProcessUs: Math.round(us),
            maxProcessUs: Math.round(us),
          });
        }
      }
    }

    if (!gotGpuTicks) {
      const perNodeMs = Math.max(0.05, Number((fallbackWallMs / Math.max(1, nodeNames.length)).toFixed(2)));
      const perNodeUs = Math.round(perNodeMs * 1000);
      for (const name of nodeNames) {
        timings[name] = perNodeMs;
        nodeStats.push({
          nodeName: name,
          calls: 1,
          totalProcessUs: perNodeUs,
          maxProcessUs: perNodeUs,
        });
      }
    }
    return { timings, nodeStats };
  }

  async runCartoon(rgba, w, h, params = {}, imageKey = null) {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const tWall0 = performance.now();
    const pool = this._ensurePool(w, h, false);
    const pipes = this._ensureCartoonPipelines();
    this._uploadSourceRgba(pool, rgba, imageKey);

    const radius = Math.round(clampNum(params.smooth_radius ?? params.radius, 1, 8, 3));
    const sigmaColor = clampNum(params.sigma_color, 6.0, 120.0, 32.0);
    const passes = Math.round(clampNum(params.passes, 1, 4, 2));
    const levels = Math.round(clampNum(params.levels, 3, 16, 6));
    const saturation = clampNum(params.saturation, 0.5, 2.2, 1.25);
    const softness = clampNum(params.softness, 0.02, 0.5, 0.22);
    const threshold = clampNum(params.edge_threshold ?? params.threshold, 5.0, 140.0, 28.0);
    const edgeStrength = clampNum(params.edge_strength, 0.0, 2.0, 0.9);
    const inkWidth = Math.round(clampNum(params.ink_width, 1, 3, 1));
    const inkOpacity = clampNum(params.ink_opacity, 0.0, 1.0, 0.88);
    const inkRgb = parseHexRgb(params.ink_color, [24, 24, 31]);

    const sigmaS = Math.max(radius * 0.85, 1.0);
    const inv2s2 = 0.5 / (sigmaS * sigmaS);
    const inv2c2 = 0.5 / (sigmaColor * sigmaColor);
    const low = threshold * 0.55;
    const high = Math.max(threshold * 2.1, low + 8.0);
    const invSpan = 1.0 / (high - low);

    const slab = this.slab;
    slab.reset();

    const uBiH = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setInt32(o + 8, radius, true);
      dv.setUint32(o + 12, 0, true);
      dv.setFloat32(o + 16, inv2s2, true);
      dv.setFloat32(o + 20, inv2c2, true);
    });
    const uBiV = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setInt32(o + 8, radius, true);
      dv.setUint32(o + 12, 1, true);
      dv.setFloat32(o + 16, inv2s2, true);
      dv.setFloat32(o + 20, inv2c2, true);
    });
    const uCel = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, levels, true);
      dv.setFloat32(o + 12, saturation, true);
      dv.setFloat32(o + 16, softness, true);
    });
    const uDim = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
    });
    const uInk = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, low, true);
      dv.setFloat32(o + 12, invSpan, true);
      dv.setFloat32(o + 16, edgeStrength, true);
      dv.setInt32(o + 20, inkWidth - 1, true);
    });
    const uMerge = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, inkOpacity, true);
      dv.setFloat32(o + 16, inkRgb[0], true);
      dv.setFloat32(o + 20, inkRgb[1], true);
      dv.setFloat32(o + 24, inkRgb[2], true);
    });
    slab.flush();

    const wgX = Math.ceil(w / 16);
    const wgY = Math.ceil(h / 16);
    const enc = this.device.createCommandEncoder({ label: "cartoon-dag" });

    // Workgroup shared memory is beneficial on hardware GPUs but substantially
    // slower on SwiftShader/llvmpipe, so software adapters keep the global path.
    const bilateralPipe = !this.isSoftware && radius >= 5 && radius <= 8 ? pipes.bilateralShared : pipes.bilateral;
    for (let p = 0; p < passes; p++) {
      const srcBuf = p === 0 ? pool.srcRgba : pool.rgbaA;
      const tsSmooth = p === 0 ? this._tsDesc(0, 1) : undefined;
      this._dispatch2d(enc, bilateralPipe, [uBiH, { buffer: srcBuf }, { buffer: pool.rgbaB }], wgX, wgY, tsSmooth);
      this._dispatch2d(enc, bilateralPipe, [uBiV, { buffer: pool.rgbaB }, { buffer: pool.rgbaA }], wgX, wgY);
    }

    this._dispatch2d(
      enc,
      pipes.cel,
      [uCel, { buffer: pool.rgbaA }, { buffer: pool.rgbaB }],
      wgX,
      wgY,
      this._tsDesc(2, 3)
    );

    this._dispatch2d(
      enc,
      pipes.gray,
      [uDim, { buffer: pool.srcRgba }, { buffer: pool.scalarA }],
      wgX,
      wgY,
      this._tsDesc(4, 5)
    );

    this._dispatch2d(
      enc,
      pipes.gauss3,
      [uDim, { buffer: pool.scalarA }, { buffer: pool.scalarB }],
      wgX,
      wgY,
      this._tsDesc(6, 7)
    );
    this._dispatch2d(enc, pipes.sobel, [uInk, { buffer: pool.scalarB }, { buffer: pool.scalarA }], wgX, wgY);
    this._dispatch2d(
      enc,
      pipes.dilate,
      [uInk, { buffer: pool.scalarA }, { buffer: pool.scalarB }],
      wgX,
      wgY
    );

    this._dispatch2d(
      enc,
      pipes.merge,
      [uMerge, { buffer: pool.rgbaB }, { buffer: pool.scalarB }, { buffer: pool.rgbaA }],
      wgX,
      wgY,
      this._tsDesc(8, 9)
    );

    this._endPass(enc);
    enc.copyBufferToBuffer(pool.rgbaA, 0, pool.readRgba, 0, pool.rgbaBytes);
    const nodeNames = ["smooth", "cel", "gray", "ink", "merge"];
    if (this.hasTimestamp && this.querySet) {
      enc.resolveQuerySet(this.querySet, 0, nodeNames.length * 2, this.queryResolveBuf, 0);
      enc.copyBufferToBuffer(this.queryResolveBuf, 0, this.queryReadBuf, 0, nodeNames.length * 2 * 8);
    }

    this.device.queue.submit([enc.finish()]);
    await pool.readRgba.mapAsync(GPUMapMode.READ);
    const outRgba = new Uint8Array(pool.readRgba.getMappedRange().slice(0, pool.rgbaBytes));
    pool.readRgba.unmap();

    const wallMs = performance.now() - tWall0;
    const { timings, nodeStats } = await this._readTimestamps(nodeNames, wallMs);

    return {
      rgba: outRgba,
      width: w,
      height: h,
      timings,
      nodeStats,
      steps: 5,
    };
  }

  async runMattingPost(slug, rgba, w, h, matte, mw, mh, params = {}, opts = {}) {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const tWall0 = performance.now();
    const pool = this._ensurePool(w, h, true);
    const pipes = this._ensureMattingPipelines();
    this._uploadSourceRgba(pool, rgba, opts.imageKey || null);
    const matteBuf = this._uploadMatte(matte, mw, mh, opts.matteCacheKey || null);

    const autoNormalize = Boolean(opts.autoNormalize);
    let normMin = 0.0;
    let normInvSpan = 1.0;
    if (autoNormalize) {
      if (opts.matteMinMax) {
        normMin = opts.matteMinMax.min;
        normInvSpan = opts.matteMinMax.invSpan;
      } else {
        let mn = Infinity;
        let mx = -Infinity;
        const plane = Math.min(matte.length, mw * mh);
        for (let i = 0; i < plane; i++) {
          const v = matte[i];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
        normMin = Number.isFinite(mn) ? mn : 0.0;
        normInvSpan = 1.0 / Math.max((Number.isFinite(mx) ? mx : 1.0) - normMin, 1e-6);
      }
    }

    const gamma = clampNum(params.gamma, 0.25, 4.0, 1.0);
    const refineRadius = Math.round(clampNum(params.refine_radius ?? params.radius, 1, 16, 4));
    const eps = clampNum(params.eps, 1e-6, 0.25, 1e-3);
    const feather = clampNum(params.feather, 0.0, 3.0, 0.5);
    const refineStrength = clampNum(params.refine_strength, 0.0, 1.0, 1.0);

    const slab = this.slab;
    slab.reset();

    const uUpsample = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setUint32(o + 8, mw, true);
      dv.setUint32(o + 12, mh, true);
      dv.setFloat32(o + 16, normMin, true);
      dv.setFloat32(o + 20, normInvSpan, true);
      dv.setFloat32(o + 24, gamma, true);
    });
    const uDim = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
    });
    const uBoxRefH = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setInt32(o + 8, refineRadius, true);
      dv.setUint32(o + 12, 0, true);
    });
    const uBoxRefV = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setInt32(o + 8, refineRadius, true);
      dv.setUint32(o + 12, 1, true);
    });
    const uGuided = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, eps, true);
      dv.setFloat32(o + 12, refineStrength, true);
    });

    let uGaussH = null;
    let uGaussV = null;
    if (feather > 0.15) {
      const gRad = Math.min(6, Math.max(1, Math.ceil(feather * 2.5)));
      const inv2s2 = 0.5 / (feather * feather);
      const weights = new Float32Array(16);
      let ksum = 0;
      for (let d = -gRad; d <= gRad; d++) {
        const val = Math.exp(-(d * d) * inv2s2);
        weights[d + gRad] = val;
        ksum += val;
      }
      for (let i = 0; i < 2 * gRad + 1; i++) {
        weights[i] /= ksum;
      }
      const writeGauss = (axis) =>
        slab.alloc(80, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, gRad, true);
          dv.setUint32(o + 12, axis, true);
          for (let i = 0; i < 16; i++) {
            dv.setFloat32(o + 16 + i * 4, weights[i], true);
          }
        });
      uGaussH = writeGauss(0);
      uGaussV = writeGauss(1);
    }

    const nU32 = Math.ceil(pool.n / 4);
    const uPackAlpha = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, pool.n, true);
      dv.setUint32(o + 4, nU32, true);
    });

    const isSilhouette = slug === "silhouette";
    let uBoxDecH = null;
    let uBoxDecV = null;
    let uBoxBlurH = null;
    let uBoxBlurV = null;
    let uMatteCompose = null;
    let uSilhouette = null;
    let doDecontaminate = false;
    let doBlurBg = false;
    let useCustomBg = false;
    let customBgBlur = false;

    if (!isSilhouette) {
      const bgModeStr = String(params.bg_mode || "transparent").toLowerCase();
      const hasCustomBg = bgModeStr === "custom" && opts.bgRgba && opts.bgRgba.byteLength === pool.rgbaBytes;
      const bgModeCode =
        hasCustomBg
          ? 3
          : bgModeStr === "solid"
          ? 1
          : bgModeStr === "gradient"
          ? 2
          : bgModeStr === "blur"
          ? 3
          : 0;
      const defaultC1 = bgModeStr === "gradient" ? "#312e81" : "#ffffff";
      const defaultC2 = bgModeStr === "gradient" ? "#0ea5e9" : "#0f172a";
      const bg1 = parseHexRgb(params.bg_color || defaultC1, [49, 46, 129]);
      const bg2 = parseHexRgb(params.bg_color_2 || defaultC2, [14, 165, 233]);
      const blurRadius = hasCustomBg
        ? Math.round(clampNum(params.bg_blur ?? 0, 0, 32, 0))
        : Math.round(clampNum(params.blur_radius, 2, 48, 14));
      doDecontaminate = params.decontaminate !== false;
      useCustomBg = hasCustomBg;
      customBgBlur = hasCustomBg && blurRadius > 0;
      doBlurBg = (!hasCustomBg && bgModeCode === 3 && blurRadius > 0) || customBgBlur;
      if (useCustomBg) {
        this.device.queue.writeBuffer(pool.rgbaB, 0, opts.bgRgba.buffer, opts.bgRgba.byteOffset, pool.rgbaBytes);
      }

      if (doDecontaminate) {
        uBoxDecH = slab.alloc(16, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, 5, true);
          dv.setUint32(o + 12, 0, true);
        });
        uBoxDecV = slab.alloc(16, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, 5, true);
          dv.setUint32(o + 12, 1, true);
        });
      }
      if (doBlurBg) {
        uBoxBlurH = slab.alloc(16, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, blurRadius, true);
          dv.setUint32(o + 12, 0, true);
        });
        uBoxBlurV = slab.alloc(16, (dv, o) => {
          dv.setUint32(o + 0, w, true);
          dv.setUint32(o + 4, h, true);
          dv.setInt32(o + 8, blurRadius, true);
          dv.setUint32(o + 12, 1, true);
        });
      }

      uMatteCompose = slab.alloc(48, (dv, o) => {
        dv.setUint32(o + 0, w, true);
        dv.setUint32(o + 4, h, true);
        dv.setUint32(o + 8, bgModeCode, true);
        dv.setUint32(o + 12, doDecontaminate ? 1 : 0, true);
        dv.setFloat32(o + 16, bg1[0], true);
        dv.setFloat32(o + 20, bg1[1], true);
        dv.setFloat32(o + 24, bg1[2], true);
        dv.setFloat32(o + 32, bg2[0], true);
        dv.setFloat32(o + 36, bg2[1], true);
        dv.setFloat32(o + 40, bg2[2], true);
      });
    } else {
      const fg = parseHexRgb(params.fg_color, [12, 13, 16]);
      const preset = String(params.bg_preset || "").toLowerCase();
      let bgModeCode = 0;
      let bg1 = [247, 244, 238];
      let bg2 = [228, 222, 211];
      if (preset) {
        if (preset === "sunset") {
          bgModeCode = 2;
          bg1 = [251, 146, 60];
          bg2 = [225, 29, 72];
        } else if (preset === "film") {
          bgModeCode = 1;
          bg1 = [247, 244, 238];
          bg2 = [228, 222, 211];
        } else if (preset === "neon") {
          bgModeCode = 2;
          bg1 = [49, 46, 129];
          bg2 = [14, 116, 144];
        } else if (preset === "green") {
          bgModeCode = 1;
          bg1 = [0, 177, 64];
          bg2 = [0, 177, 64];
        } else {
          bgModeCode = 0;
        }
      } else {
        const bm = String(params.bg_mode || "transparent").toLowerCase();
        bgModeCode = bm === "solid" ? 1 : bm === "gradient" ? 2 : 0;
        bg1 = parseHexRgb(params.bg_color, [247, 244, 238]);
        bg2 = parseHexRgb(params.bg_color_2, [228, 222, 211]);
      }
      const contrast = clampNum(params.contrast ?? params.alpha_contrast, 0.5, 2.5, 1.0);

      uSilhouette = slab.alloc(64, (dv, o) => {
        dv.setUint32(o + 0, w, true);
        dv.setUint32(o + 4, h, true);
        dv.setUint32(o + 8, bgModeCode, true);
        dv.setFloat32(o + 12, contrast, true);
        dv.setFloat32(o + 16, fg[0], true);
        dv.setFloat32(o + 20, fg[1], true);
        dv.setFloat32(o + 24, fg[2], true);
        dv.setFloat32(o + 32, bg1[0], true);
        dv.setFloat32(o + 36, bg1[1], true);
        dv.setFloat32(o + 40, bg1[2], true);
        dv.setFloat32(o + 48, bg2[0], true);
        dv.setFloat32(o + 52, bg2[1], true);
        dv.setFloat32(o + 56, bg2[2], true);
      });
    }

    slab.flush();

    const wgX = Math.ceil(w / 16);
    const wgY = Math.ceil(h / 16);
    const enc = this.device.createCommandEncoder({ label: slug + "-post" });

    this._dispatch2d(
      enc,
      pipes.upsample,
      [uUpsample, { buffer: matteBuf }, { buffer: pool.scalarA }],
      wgX,
      wgY,
      this._tsDesc(0, 1)
    );

    this._dispatch2d(
      enc,
      pipes.guidedPrepare,
      [uDim, { buffer: pool.srcRgba }, { buffer: pool.scalarA }, { buffer: pool.vec4A }],
      wgX,
      wgY,
      this._tsDesc(2, 3)
    );
    this._dispatchBox(enc, pipes.boxMean, [uBoxRefH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], w, h, 0);
    this._dispatchBox(enc, pipes.boxMean, [uBoxRefV, { buffer: pool.vec4B }, { buffer: pool.vec4C }], w, h, 1);
    this._dispatch2d(enc, pipes.guidedAb, [uGuided, { buffer: pool.vec4C }, { buffer: pool.vec4B }], wgX, wgY);
    this._dispatchBox(enc, pipes.boxMean, [uBoxRefH, { buffer: pool.vec4B }, { buffer: pool.vec4C }], w, h, 0);
    this._dispatchBox(enc, pipes.boxMean, [uBoxRefV, { buffer: pool.vec4C }, { buffer: pool.vec4B }], w, h, 1);
    this._dispatch2d(
      enc,
      pipes.guidedApply,
      [uGuided, { buffer: pool.vec4B }, { buffer: pool.vec4A }, { buffer: pool.scalarA }],
      wgX,
      wgY
    );
    if (uGaussH && uGaussV) {
      this._dispatch2d(enc, pipes.gaussF32, [uGaussH, { buffer: pool.scalarA }, { buffer: pool.scalarB }], wgX, wgY);
      this._dispatch2d(enc, pipes.gaussF32, [uGaussV, { buffer: pool.scalarB }, { buffer: pool.scalarA }], wgX, wgY);
    }
    this._dispatch2d(
      enc,
      pipes.packAlpha,
      [uPackAlpha, { buffer: pool.scalarA }, { buffer: pool.scalarB }, { buffer: pool.packedAlpha }],
      Math.ceil(nU32 / 64),
      1
    );

    if (!isSilhouette) {
      let startedComposeTs = false;
      if (doDecontaminate) {
        this._dispatch2d(
          enc,
          pipes.decontamPrepare,
          [uDim, { buffer: pool.srcRgba }, { buffer: pool.scalarB }, { buffer: pool.vec4A }],
          wgX,
          wgY,
          this._tsDesc(4, 5)
        );
        startedComposeTs = true;
        this._dispatchBox(enc, pipes.boxMean, [uBoxDecH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], w, h, 0);
        this._dispatchBox(enc, pipes.boxMean, [uBoxDecV, { buffer: pool.vec4B }, { buffer: pool.vec4C }], w, h, 1);
      }
      if (useCustomBg || doBlurBg) {
        this._dispatch2d(
          enc,
          pipes.rgbaToVec4,
          [uDim, { buffer: useCustomBg ? pool.rgbaB : pool.srcRgba }, { buffer: pool.vec4A }],
          wgX,
          wgY,
          startedComposeTs ? undefined : this._tsDesc(4, 5)
        );
        startedComposeTs = true;
        if (doBlurBg) {
          this._dispatchBox(enc, pipes.boxMean, [uBoxBlurH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], w, h, 0);
          this._dispatchBox(enc, pipes.boxMean, [uBoxBlurV, { buffer: pool.vec4B }, { buffer: pool.vec4A }], w, h, 1);
          this._dispatchBox(enc, pipes.boxMean, [uBoxBlurH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], w, h, 0);
          this._dispatchBox(enc, pipes.boxMean, [uBoxBlurV, { buffer: pool.vec4B }, { buffer: pool.vec4A }], w, h, 1);
        }
      }
      this._dispatch2d(
        enc,
        pipes.matteCompose,
        [
          uMatteCompose,
          { buffer: pool.srcRgba },
          { buffer: pool.scalarB },
          { buffer: pool.vec4C },
          { buffer: pool.vec4A },
          { buffer: pool.rgbaA },
        ],
        wgX,
        wgY,
        startedComposeTs ? undefined : this._tsDesc(4, 5)
      );
    } else {
      this._dispatch2d(
        enc,
        pipes.silhouetteCompose,
        [uSilhouette, { buffer: pool.scalarB }, { buffer: pool.rgbaA }],
        wgX,
        wgY,
        this._tsDesc(4, 5)
      );
    }

    this._endPass(enc);
    enc.copyBufferToBuffer(pool.rgbaA, 0, pool.readRgba, 0, pool.rgbaBytes);
    const readAlpha = opts.readAlpha !== false;
    if (readAlpha) enc.copyBufferToBuffer(pool.packedAlpha, 0, pool.readAlpha, 0, pool.packedAlphaBytes);

    const nodeNames = ["upsample", "refine", isSilhouette ? "silhouette" : "compose"];
    if (this.hasTimestamp && this.querySet) {
      enc.resolveQuerySet(this.querySet, 0, nodeNames.length * 2, this.queryResolveBuf, 0);
      enc.copyBufferToBuffer(this.queryResolveBuf, 0, this.queryReadBuf, 0, nodeNames.length * 2 * 8);
    }

    this.device.queue.submit([enc.finish()]);
    const pendingMaps = [pool.readRgba.mapAsync(GPUMapMode.READ)];
    if (readAlpha) pendingMaps.push(pool.readAlpha.mapAsync(GPUMapMode.READ));
    await Promise.all(pendingMaps);
    const outRgba = new Uint8Array(pool.readRgba.getMappedRange().slice(0, pool.rgbaBytes));
    const outAlpha = readAlpha ? new Uint8Array(pool.readAlpha.getMappedRange().slice(0, pool.n)) : null;
    pool.readRgba.unmap();
    if (readAlpha) pool.readAlpha.unmap();

    const wallMs = performance.now() - tWall0;
    const { timings, nodeStats } = await this._readTimestamps(nodeNames, wallMs);

    return {
      rgba: outRgba,
      alpha: outAlpha,
      width: w,
      height: h,
      timings,
      nodeStats,
      steps: 3,
    };
  }
  async runDepthBokehPost(
    rgba,
    w,
    h,
    rawDepth,
    dw,
    dh,
    params = {},
    opts = {}
  ) {
    if (!this.ready) throw new Error("WebGPU engine not initialized");
    const tWall0 = performance.now();
    const pool = this._ensurePool(w, h, true, true);
    const mPipes = this._ensureMattingPipelines();
    const dPipes = this._ensureDepthPipelines();
    this._uploadSourceRgba(pool, rgba, opts.imageKey || null);
    const depthBuf = this._uploadMatte(rawDepth, dw, dh, opts.depthCacheKey || null);

    const guidedRadius = Math.round(clampNum(params.guided_radius, 0, 12, 4));
    const eps = clampNum(params.eps, 1e-5, 0.2, 0.002);
    const focusDepth = clampNum(params.focus_depth, 0.0, 1.0, 0.78);
    const focusRange = clampNum(params.focus_range, 0.02, 0.45, 0.14);
    const aperture = clampNum(params.aperture, 0.0, 28.0, 14.0);
    const highlightBoost = clampNum(params.highlight_boost, 0.0, 1.0, 0.35);
    const modeStr = String(params.bokeh_mode || "optical").toLowerCase();
    const mode =
      modeStr === "portrait_pop" ? 1 : modeStr === "depth_fog" ? 2 : modeStr === "tilt_shift" ? 3 : 0;
    const fogRgb = parseHexRgb(params.fog_color, [219, 234, 254]);

    const rMax = Math.round(aperture);
    const rad1 = Math.max(rMax > 0 ? 1 : 0, Math.round(aperture * 0.28));
    const rad2 = Math.max(rad1, Math.round(aperture * 0.60));
    const rad3 = rMax;
    const halfW = Math.ceil(w / 2);
    const halfH = Math.ceil(h / 2);
    const quarterW = Math.ceil(halfW / 2);
    const quarterH = Math.ceil(halfH / 2);
    const rad2Half = Math.max(0, Math.round(rad2 / 2));
    const rad3Quarter = Math.max(0, Math.round(rad3 / 4));
    // Reduced-resolution pyramids trade a small amount of edge fidelity for a
    // large bandwidth win. Keep exact full-resolution blur on smaller canvases;
    // callers may override this for deterministic quality/performance testing.
    const usePyramid = typeof opts.usePyramid === "boolean" ? opts.usePyramid : w * h >= 2_000_000;

    const minV = opts.depthMinMax ? opts.depthMinMax.min : 0.0;
    const invSpanNorm = opts.depthMinMax ? opts.depthMinMax.invSpan : 1.0;

    const nU32 = Math.ceil(pool.n / 4);
    const slab = this.slab;
    slab.reset();

    const uUpsample = slab.alloc(32, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setUint32(o + 8, dw, true);
      dv.setUint32(o + 12, dh, true);
      dv.setFloat32(o + 16, minV, true);
      dv.setFloat32(o + 20, invSpanNorm, true);
      dv.setFloat32(o + 24, 1.0, true);
      dv.setUint32(o + 28, 0, true);
    });
    const uDim = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
    });
    const allocBoxAt = (rad, axis, bw, bh) =>
      slab.alloc(16, (dv, o) => {
        dv.setUint32(o + 0, bw, true);
        dv.setUint32(o + 4, bh, true);
        dv.setInt32(o + 8, rad, true);
        dv.setUint32(o + 12, axis, true);
      });
    const allocBox = (rad, axis) => allocBoxAt(rad, axis, w, h);
    const allocResample = (sw, sh, dw, dh) =>
      slab.alloc(32, (dv, o) => {
        dv.setUint32(o + 0, sw, true);
        dv.setUint32(o + 4, sh, true);
        dv.setUint32(o + 8, dw, true);
        dv.setUint32(o + 12, dh, true);
      });
    const uBoxRefH = guidedRadius > 0 ? allocBox(guidedRadius, 0) : null;
    const uBoxRefV = guidedRadius > 0 ? allocBox(guidedRadius, 1) : null;
    const uGuided = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, eps, true);
      dv.setFloat32(o + 12, 1.0, true);
    });
    const uPackAlpha = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, pool.n, true);
      dv.setUint32(o + 4, nU32, true);
    });
    const uPrep = slab.alloc(16, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setFloat32(o + 8, highlightBoost * 0.65, true);
    });

    const uR1H = allocBox(rad1, 0);
    const uR1V = allocBox(rad1, 1);
    const uR2H = allocBox(rad2, 0);
    const uR2V = allocBox(rad2, 1);
    const uR3H = allocBox(rad3, 0);
    const uR3V = allocBox(rad3, 1);
    const uR2HalfH = allocBoxAt(rad2Half, 0, halfW, halfH);
    const uR2HalfV = allocBoxAt(rad2Half, 1, halfW, halfH);
    const uR3QuarterH = allocBoxAt(rad3Quarter, 0, quarterW, quarterH);
    const uR3QuarterV = allocBoxAt(rad3Quarter, 1, quarterW, quarterH);
    const uDownHalf = allocResample(w, h, halfW, halfH);
    const uDownQuarter = allocResample(halfW, halfH, quarterW, quarterH);
    const uUpHalf = allocResample(halfW, halfH, w, h);
    const uUpQuarter = allocResample(quarterW, quarterH, w, h);

    const invSpanCoc = 1.0 / Math.max(1.0 - focusRange, 0.08);
    const uBokeh = slab.alloc(48, (dv, o) => {
      dv.setUint32(o + 0, w, true);
      dv.setUint32(o + 4, h, true);
      dv.setUint32(o + 8, mode, true);
      dv.setUint32(o + 12, 0, true);
      dv.setFloat32(o + 16, focusDepth, true);
      dv.setFloat32(o + 20, focusRange, true);
      dv.setFloat32(o + 24, invSpanCoc, true);
      dv.setFloat32(o + 28, 1.0 / Math.max(1, h), true);
      dv.setFloat32(o + 32, fogRgb[0], true);
      dv.setFloat32(o + 36, fogRgb[1], true);
      dv.setFloat32(o + 40, fogRgb[2], true);
    });

    slab.flush();

    const wgX = Math.ceil(w / 16);
    const wgY = Math.ceil(h / 16);
    const enc = this.device.createCommandEncoder({ label: "depth-bokeh-post" });

    // Node 1: depth_norm (upsample + optional GuidedFilter + pack depth u8)
    this._dispatch2d(
      enc,
      mPipes.upsample,
      [uUpsample, { buffer: depthBuf }, { buffer: pool.scalarA }],
      wgX,
      wgY,
      this._tsDesc(0, 1)
    );
    if (guidedRadius > 0) {
      this._dispatch2d(enc, mPipes.guidedPrepare, [uDim, { buffer: pool.srcRgba }, { buffer: pool.scalarA }, { buffer: pool.vec4A }], wgX, wgY);
      this._dispatchBox(enc, mPipes.boxMean, [uBoxRefH, { buffer: pool.vec4A }, { buffer: pool.vec4B }], w, h, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uBoxRefV, { buffer: pool.vec4B }, { buffer: pool.vec4C }], w, h, 1);
      this._dispatch2d(enc, mPipes.guidedAb, [uGuided, { buffer: pool.vec4C }, { buffer: pool.vec4B }], wgX, wgY);
      this._dispatchBox(enc, mPipes.boxMean, [uBoxRefH, { buffer: pool.vec4B }, { buffer: pool.vec4C }], w, h, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uBoxRefV, { buffer: pool.vec4C }, { buffer: pool.vec4B }], w, h, 1);
      this._dispatch2d(enc, mPipes.guidedApply, [uGuided, { buffer: pool.vec4B }, { buffer: pool.vec4A }, { buffer: pool.scalarA }], wgX, wgY);
    }
    this._dispatch2d(
      enc,
      mPipes.packAlpha,
      [uPackAlpha, { buffer: pool.scalarA }, { buffer: pool.scalarB }, { buffer: pool.packedAlpha }],
      Math.ceil(nU32 / 64),
      1
    );

    // Node 2: bokeh (highlight prep -> 3-level blur pyramid -> optical CoC composite)
    this._dispatch2d(
      enc,
      dPipes.highlightPrep,
      [uPrep, { buffer: pool.srcRgba }, { buffer: pool.vec4D }],
      wgX,
      wgY,
      this._tsDesc(2, 3)
    );
    // Blur level 1 -> vec4A
    this._dispatchBox(enc, mPipes.boxMean, [uR1H, { buffer: pool.vec4D }, { buffer: pool.vec4E }], w, h, 0);
    this._dispatchBox(enc, mPipes.boxMean, [uR1V, { buffer: pool.vec4E }, { buffer: pool.vec4A }], w, h, 1);
    this._dispatchBox(enc, mPipes.boxMean, [uR1H, { buffer: pool.vec4A }, { buffer: pool.vec4E }], w, h, 0);
    this._dispatchBox(enc, mPipes.boxMean, [uR1V, { buffer: pool.vec4E }, { buffer: pool.vec4A }], w, h, 1);

    // Blur level 2 -> vec4B. Coarse levels run on a reduced-resolution pyramid;
    // radius zero keeps the exact full-resolution copy path.
    if (usePyramid && rad2 > 0) {
      this._dispatch2d(enc, dPipes.downsample, [uDownHalf, { buffer: pool.vec4D }, { buffer: pool.pyramidHalfA }], Math.ceil(halfW / 16), Math.ceil(halfH / 16));
      if (rad3 > 0) {
        this._dispatch2d(enc, dPipes.downsample, [uDownQuarter, { buffer: pool.pyramidHalfA }, { buffer: pool.pyramidQuarterA }], Math.ceil(quarterW / 16), Math.ceil(quarterH / 16));
      }
      this._dispatchBox(enc, mPipes.boxMean, [uR2HalfH, { buffer: pool.pyramidHalfA }, { buffer: pool.pyramidHalfB }], halfW, halfH, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uR2HalfV, { buffer: pool.pyramidHalfB }, { buffer: pool.pyramidHalfA }], halfW, halfH, 1);
      this._dispatchBox(enc, mPipes.boxMean, [uR2HalfH, { buffer: pool.pyramidHalfA }, { buffer: pool.pyramidHalfB }], halfW, halfH, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uR2HalfV, { buffer: pool.pyramidHalfB }, { buffer: pool.pyramidHalfA }], halfW, halfH, 1);
      this._dispatch2d(enc, dPipes.upsample, [uUpHalf, { buffer: pool.pyramidHalfA }, { buffer: pool.vec4B }], wgX, wgY);
    } else {
      this._dispatchBox(enc, mPipes.boxMean, [uR2H, { buffer: pool.vec4D }, { buffer: pool.vec4E }], w, h, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uR2V, { buffer: pool.vec4E }, { buffer: pool.vec4B }], w, h, 1);
      this._dispatchBox(enc, mPipes.boxMean, [uR2H, { buffer: pool.vec4B }, { buffer: pool.vec4E }], w, h, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uR2V, { buffer: pool.vec4E }, { buffer: pool.vec4B }], w, h, 1);
    }

    // Blur level 3 -> vec4C
    if (usePyramid && rad3 > 0) {
      this._dispatchBox(enc, mPipes.boxMean, [uR3QuarterH, { buffer: pool.pyramidQuarterA }, { buffer: pool.pyramidQuarterB }], quarterW, quarterH, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uR3QuarterV, { buffer: pool.pyramidQuarterB }, { buffer: pool.pyramidQuarterA }], quarterW, quarterH, 1);
      this._dispatchBox(enc, mPipes.boxMean, [uR3QuarterH, { buffer: pool.pyramidQuarterA }, { buffer: pool.pyramidQuarterB }], quarterW, quarterH, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uR3QuarterV, { buffer: pool.pyramidQuarterB }, { buffer: pool.pyramidQuarterA }], quarterW, quarterH, 1);
      this._dispatch2d(enc, dPipes.upsample, [uUpQuarter, { buffer: pool.pyramidQuarterA }, { buffer: pool.vec4C }], wgX, wgY);
    } else {
      this._dispatchBox(enc, mPipes.boxMean, [uR3H, { buffer: pool.vec4D }, { buffer: pool.vec4E }], w, h, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uR3V, { buffer: pool.vec4E }, { buffer: pool.vec4C }], w, h, 1);
      this._dispatchBox(enc, mPipes.boxMean, [uR3H, { buffer: pool.vec4C }, { buffer: pool.vec4E }], w, h, 0);
      this._dispatchBox(enc, mPipes.boxMean, [uR3V, { buffer: pool.vec4E }, { buffer: pool.vec4C }], w, h, 1);
    }

    this._dispatch2d(
      enc,
      dPipes.bokehCompose,
      [
        uBokeh,
        { buffer: pool.srcRgba },
        { buffer: pool.scalarB },
        { buffer: pool.vec4A },
        { buffer: pool.vec4B },
        { buffer: pool.vec4C },
        { buffer: pool.rgbaA },
      ],
      wgX,
      wgY
    );

    this._endPass(enc);
    enc.copyBufferToBuffer(pool.rgbaA, 0, pool.readRgba, 0, pool.rgbaBytes);
    const readAlpha = opts.readAlpha !== false;
    if (readAlpha) enc.copyBufferToBuffer(pool.packedAlpha, 0, pool.readAlpha, 0, pool.packedAlphaBytes);

    const nodeNames = ["depth_norm", "bokeh"];
    if (this.hasTimestamp && this.querySet) {
      enc.resolveQuerySet(this.querySet, 0, nodeNames.length * 2, this.queryResolveBuf, 0);
      enc.copyBufferToBuffer(this.queryResolveBuf, 0, this.queryReadBuf, 0, nodeNames.length * 2 * 8);
    }

    this.device.queue.submit([enc.finish()]);
    const pendingMaps = [pool.readRgba.mapAsync(GPUMapMode.READ)];
    if (readAlpha) pendingMaps.push(pool.readAlpha.mapAsync(GPUMapMode.READ));
    await Promise.all(pendingMaps);
    const outRgba = new Uint8Array(pool.readRgba.getMappedRange().slice(0, pool.rgbaBytes));
    const outDepth = readAlpha ? new Uint8Array(pool.readAlpha.getMappedRange().slice(0, pool.n)) : null;
    pool.readRgba.unmap();
    if (readAlpha) pool.readAlpha.unmap();

    const wallMs = performance.now() - tWall0;
    const { timings, nodeStats } = await this._readTimestamps(nodeNames, wallMs);

    return {
      rgba: outRgba,
      alpha: outDepth,
      width: w,
      height: h,
      timings,
      nodeStats,
      steps: 2,
    };
  }
}

