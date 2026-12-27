#!/usr/bin/env node
/**
 * LMFlow Studio Pipeline Validator
 * Checks every pipelines/<slug>/{manifest.json, graph.yaml, [kernels.mjs]} against the
 * Studio schema, DAG referential integrity, YAML placeholder bindings, custom JS kernels,
 * and known browser kernels.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const pipelinesDir = path.join(rootDir, "pipelines");

const KNOWN_BROWSER_KERNELS = new Set([
  "StudioDownsample",
  "StudioPaletteQuantize",
  "StudioNearestUpscale",
  "StudioEdgeSmooth",
  "StudioCelPosterize",
  "StudioRgbaToGray",
  "StudioEdgeInk",
  "StudioCartoonMerge",
  "StudioResizeNormalize",
  "StudioMatteUpsample",
  "StudioGuidedRefine",
  "StudioMatteCompose",
  "StudioBgImageCompose",
  "StudioSilhouetteCompose",
  "StudioDepthNormalize",
  "StudioDepthBokeh",
  "StudioSrTilePreprocess",
  "StudioSrScaleFinish",
  "StudioDetailEnhance",
  "StudioImageAnalyze",
  "StudioLowLightBoost",
  "StudioAutoTone",
  "StudioFilmGrade",
  "StudioRouteJoin",
  "StudioFeedbackEcho",
  "OnnxRuntimeMatting",
  "OnnxRuntimeDepth",
  "OnnxRuntimeSuperRes",
]);

const SYSTEM_YAML_PLACEHOLDERS = new Set([
  "width",
  "height",
  "target_width",
  "target_height",
  "auto_normalize",
  "input",
  "output",
]);

const VALID_CATEGORIES = new Set(["image", "video"]);
const VALID_RUNTIMES = new Set(["wasm", "backend"]);
const VALID_TONES = new Set(["indigo", "sky", "cyan", "emerald", "amber"]);
const VALID_CONTROL_TYPES = new Set(["range", "chips", "swatches", "toggle", "model", "bg_image"]);
const VALID_NODE_KINDS = new Set(["io", "lmflow", "onnx", "route", "kernel", "js"]);
const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const GITHUB_HANDLE_RE = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?$/;
const KERNEL_NAME_RE = /^[A-Za-z][A-Za-z0-9_]{1,63}$/;

const FORBIDDEN_KERNEL_PATTERNS = [
  { re: /\beval\s*\(/, label: "eval()" },
  { re: /\bnew\s+Function\s*\(/, label: "new Function()" },
  { re: /\bimportScripts\s*\(/, label: "importScripts()" },
  { re: /\b(fetch|XMLHttpRequest|WebSocket|EventSource)\b/, label: "network API" },
  { re: /\b(window|document|localStorage|sessionStorage|indexedDB)\b/, label: "DOM/storage API" },
];

const errors = [];
const warnings = [];
const fail = (slug, msg) => errors.push("[" + slug + "] " + msg);
const warn = (slug, msg) => warnings.push("[" + slug + "] " + msg);

function isValidKernelSpec(spec) {
  if (typeof spec === "function") return true;
  if (spec && typeof spec === "object") {
    if (typeof spec.process === "function") return true;
    if (typeof spec.create === "function") return true;
  }
  return false;
}

if (!fs.existsSync(pipelinesDir)) {
  console.error("Missing pipelines/ directory:", pipelinesDir);
  process.exit(1);
}

const entries = fs
  .readdirSync(pipelinesDir, { withFileTypes: true })
  .filter((d) => d.isDirectory())
  .sort((a, b) => a.name.localeCompare(b.name));

if (entries.length === 0) {
  console.error("No pipelines found under pipelines/");
  process.exit(1);
}

const seenSlugs = new Set();
const seenOrders = new Map();
const globalCustomKernels = new Map();

for (const dir of entries) {
  const slugDir = dir.name;
  const base = path.join(pipelinesDir, slugDir);
  const manifestPath = path.join(base, "manifest.json");
  const yamlPath = path.join(base, "graph.yaml");
  const kernelsPath = path.join(base, "kernels.mjs");

  if (!SLUG_RE.test(slugDir)) {
    fail(slugDir, "Directory name must be lowercase kebab-case.");
  }
  if (!fs.existsSync(manifestPath)) {
    fail(slugDir, "Missing manifest.json.");
    continue;
  }
  if (!fs.existsSync(yamlPath)) {
    fail(slugDir, "Missing graph.yaml.");
    continue;
  }

  let manifest;
  try {
    manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  } catch (err) {
    fail(slugDir, "Invalid JSON in manifest.json: " + err.message);
    continue;
  }

  if (manifest.slug !== slugDir) {
    fail(slugDir, "manifest.slug (" + manifest.slug + ") must equal directory name (" + slugDir + ").");
  }
  if (seenSlugs.has(manifest.slug)) fail(slugDir, "Duplicate slug: " + manifest.slug);
  seenSlugs.add(manifest.slug);

  if (!Number.isInteger(manifest.order) || manifest.order < 1) {
    fail(slugDir, "manifest.order must be a positive integer.");
  } else {
    if (seenOrders.has(manifest.order)) {
      warn(slugDir, "Shares display order " + manifest.order + " with " + seenOrders.get(manifest.order));
    }
    seenOrders.set(manifest.order, slugDir);
  }

  for (const field of ["name", "nameEn", "summary", "summaryEn"]) {
    if (typeof manifest[field] !== "string" || manifest[field].trim().length === 0) {
      fail(slugDir, "Missing or empty required string field: " + field);
    }
  }

  if (!VALID_CATEGORIES.has(manifest.category)) {
    fail(slugDir, "Invalid category: " + manifest.category);
  }
  if (manifest.runtimeTone && !VALID_TONES.has(manifest.runtimeTone)) {
    fail(slugDir, "Invalid runtimeTone: " + manifest.runtimeTone);
  }
  if (!Array.isArray(manifest.runtimes) || manifest.runtimes.length === 0) {
    fail(slugDir, "manifest.runtimes must be a non-empty array.");
  } else {
    for (const r of manifest.runtimes) {
      if (!VALID_RUNTIMES.has(r)) fail(slugDir, "Invalid runtime: " + r);
    }
    if (!manifest.runtimes.includes(manifest.defaultRuntime)) {
      fail(slugDir, "defaultRuntime must be listed in runtimes.");
    }
  }

  if (!manifest.author || typeof manifest.author !== "object" || !manifest.author.name) {
    warn(slugDir, "Recommended field author: { name, github } is missing.");
  } else if (manifest.author.github && !GITHUB_HANDLE_RE.test(manifest.author.github)) {
    fail(slugDir, "Invalid author.github handle: " + manifest.author.github);
  }

  if (!manifest.defaults || typeof manifest.defaults !== "object" || Array.isArray(manifest.defaults)) {
    fail(slugDir, "manifest.defaults must be an object.");
  }
  if (!Array.isArray(manifest.controls)) {
    fail(slugDir, "manifest.controls must be an array.");
  } else {
    const controlKeys = new Set();
    for (const ctrl of manifest.controls) {
      if (!ctrl.key || !ctrl.type || !ctrl.label) {
        fail(slugDir, "Control missing key/type/label: " + JSON.stringify(ctrl));
        continue;
      }
      if (!VALID_CONTROL_TYPES.has(ctrl.type)) {
        fail(slugDir, "Unknown control type " + ctrl.type + " on " + ctrl.key);
      }
      if (controlKeys.has(ctrl.key)) fail(slugDir, "Duplicate control key: " + ctrl.key);
      controlKeys.add(ctrl.key);
      if (manifest.defaults && !(ctrl.key in manifest.defaults)) {
        fail(slugDir, "Control " + ctrl.key + " missing default in manifest.defaults.");
      }
      if (ctrl.type === "range") {
        if (typeof ctrl.min !== "number" || typeof ctrl.max !== "number" || ctrl.min >= ctrl.max) {
          fail(slugDir, "Range control " + ctrl.key + " requires numeric min < max.");
        }
      }
      if (ctrl.type === "chips") {
        if (!Array.isArray(ctrl.options) || ctrl.options.length < 2) {
          fail(slugDir, "Control " + ctrl.key + " requires at least 2 options.");
        }
      }
    }
  }

  if (!manifest.dag || !Array.isArray(manifest.dag.nodes) || !Array.isArray(manifest.dag.edges)) {
    fail(slugDir, "manifest.dag must have nodes[] and edges[].");
  } else {
    const nodeIds = new Set();
    for (const n of manifest.dag.nodes) {
      if (!n.id || !n.title) {
        fail(slugDir, "DAG node missing id/title: " + JSON.stringify(n));
        continue;
      }
      if (nodeIds.has(n.id)) fail(slugDir, "Duplicate DAG node id: " + n.id);
      nodeIds.add(n.id);
      if (!VALID_NODE_KINDS.has(n.kind)) {
        fail(slugDir, "Invalid DAG node kind " + n.kind + " on " + n.id);
      }
      if (typeof n.x !== "number" || typeof n.y !== "number") {
        fail(slugDir, "DAG node " + n.id + " requires numeric x and y coordinates.");
      }
    }
    for (const e of manifest.dag.edges) {
      if (!nodeIds.has(e.from)) fail(slugDir, "DAG edge unknown from node: " + e.from);
      if (!nodeIds.has(e.to)) fail(slugDir, "DAG edge unknown to node: " + e.to);
    }
  }

  // Optional per-pipeline lazy JS custom kernels (pipelines/<slug>/kernels.mjs)
  const localCustomKernels = new Set();
  if (fs.existsSync(kernelsPath)) {
    const src = fs.readFileSync(kernelsPath, "utf8");
    for (const rule of FORBIDDEN_KERNEL_PATTERNS) {
      if (rule.re.test(src)) {
        fail(slugDir, "kernels.mjs uses forbidden pattern (" + rule.label + "); kernels must be pure compute.");
      }
    }
    try {
      const mod = await import(pathToFileURL(kernelsPath).href);
      const exported = mod.kernels ?? mod.default;
      if (!exported || typeof exported !== "object" || Array.isArray(exported)) {
        fail(slugDir, "kernels.mjs must export `export const kernels = { ... }` (or default object).");
      } else {
        const names = Object.keys(exported);
        if (names.length === 0) {
          fail(slugDir, "kernels.mjs exports an empty kernels object.");
        }
        for (const kname of names) {
          if (!KERNEL_NAME_RE.test(kname)) {
            fail(slugDir, "Invalid custom JS kernel name in kernels.mjs: " + kname);
          }
          if (KNOWN_BROWSER_KERNELS.has(kname)) {
            fail(slugDir, "Custom JS kernel " + kname + " shadows a built-in Rust kernel.");
          }
          if (globalCustomKernels.has(kname)) {
            fail(
              slugDir,
              "Custom JS kernel " + kname + " conflicts with pipelines/" + globalCustomKernels.get(kname) + "/kernels.mjs."
            );
          }
          if (!isValidKernelSpec(exported[kname])) {
            fail(
              slugDir,
              "Custom JS kernel " + kname + " must be a function, class with process(ctx), { process(ctx) }, or { create() }."
            );
          }
          localCustomKernels.add(kname);
          globalCustomKernels.set(kname, slugDir);
        }
      }
    } catch (err) {
      fail(slugDir, "Failed to import kernels.mjs: " + err.message);
    }
  }

  const yamlText = fs.readFileSync(yamlPath, "utf8");
  if (yamlText.trim().length < 20) fail(slugDir, "graph.yaml appears empty.");
  if (!/^executors:/m.test(yamlText)) fail(slugDir, "graph.yaml must declare executors:");
  if (!/^nodes:/m.test(yamlText)) fail(slugDir, "graph.yaml must declare nodes:");

  const placeholders = new Set();
  for (const m of yamlText.matchAll(/\{\{\s*([a-zA-Z0-9_]+)\s*\}\}/g)) {
    placeholders.add(m[1]);
  }
  for (const ph of placeholders) {
    if (!SYSTEM_YAML_PLACEHOLDERS.has(ph) && !(manifest.defaults && ph in manifest.defaults)) {
      fail(slugDir, "graph.yaml placeholder {{" + ph + "}} is not defined in manifest.defaults.");
    }
  }

  if (manifest.defaultRuntime === "wasm") {
    if (/^name\s*:/m.test(yamlText)) {
      fail(slugDir, "graph.yaml must not declare top-level name: (not a valid LMFlow GraphConfig field).");
    }
    for (const m of yamlText.matchAll(/^\s*kernel:\s*([A-Za-z0-9_]+)\s*$/gm)) {
      const kname = m[1];
      if (!KNOWN_BROWSER_KERNELS.has(kname) && !localCustomKernels.has(kname)) {
        fail(
          slugDir,
          "Unknown browser kernel " +
            kname +
            " in graph.yaml (not a built-in Rust kernel and not exported by pipelines/" +
            slugDir +
            "/kernels.mjs)."
        );
      }
    }
  }
}

console.log(
  "[validate-pipelines] Checked " +
    entries.length +
    " pipelines in pipelines/ (" +
    globalCustomKernels.size +
    " custom JS kernel(s))"
);
for (const w of warnings) console.warn("  WARN ", w);
if (errors.length > 0) {
  for (const e of errors) console.error("  ERROR", e);
  console.error("\nValidation failed with " + errors.length + " error(s).");
  process.exit(1);
}
console.log("OK: All pipelines passed schema, DAG integrity, placeholder binding, and kernel validation.");
