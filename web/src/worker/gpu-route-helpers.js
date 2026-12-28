/**
 * Pure YAML inspection & option-extraction helpers for WebGPU fast-path routes
 * in studio-worker.js. Kept free of browser/WASM imports so Node unit tests can
 * directly verify route matching, threshold parsing, and option parity.
 */

const NUMBER_RE = "([-+]?(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][-+]?\\d+)?)";

function stripYamlComment(raw) {
  const s = String(raw ?? "");
  let quote = null;
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (quote) {
      if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "#") {
      return s.slice(0, i).trim();
    }
  }
  return s.trim();
}

function unquoteYamlScalar(raw) {
  const s = stripYamlComment(raw);
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1);
  }
  return s;
}

export function parseYamlNodes(yaml) {
  const lines = String(yaml || "").split(/\r?\n/);
  const nodes = [];
  let inNodes = false;
  let current = null;

  for (const line of lines) {
    if (!inNodes) {
      if (/^nodes\s*:\s*(?:#.*)?$/.test(line)) {
        inNodes = true;
      }
      continue;
    }
    if (/^[A-Za-z0-9_]+\s*:/.test(line)) {
      break;
    }
    const nameMatch = line.match(/^\s*-\s+name\s*:\s*(.+)$/);
    if (nameMatch) {
      if (current) nodes.push(current);
      current = {
        name: unquoteYamlScalar(nameMatch[1]),
        kernel: null,
        type: null,
        lines: [line],
      };
      continue;
    }
    if (!current) continue;
    current.lines.push(line);
    const kernelMatch = line.match(/^\s*kernel\s*:\s*(.+)$/);
    if (kernelMatch) current.kernel = unquoteYamlScalar(kernelMatch[1]);
    const typeMatch = line.match(/^\s*type\s*:\s*(.+)$/);
    if (typeMatch) current.type = unquoteYamlScalar(typeMatch[1]);
  }
  if (current) nodes.push(current);

  return nodes.map((n) => ({
    ...n,
    raw: n.lines.join("\n"),
  }));
}

export function yamlOptionScalar(scopeText, key) {
  const lines = String(scopeText || "").split(/\r?\n/);
  const keyRe = new RegExp("^\\s*" + key + "\\s*:\\s*(.+)$");
  for (const line of lines) {
    const m = line.match(keyRe);
    if (m) return unquoteYamlScalar(m[1]);
  }
  return null;
}

export function yamlNumber(yaml, key, fallback, kernelName = null) {
  const text = String(yaml || "");
  let scope = text;
  if (kernelName) {
    const node = parseYamlNodes(text).find((n) => n.kernel === kernelName);
    if (node) scope = node.raw;
  }
  const match = scope.match(new RegExp("^\\s*" + key + ":\\s*" + NUMBER_RE + "\\s*(?:#.*)?$", "m"));
  const value = match ? Number(match[1]) : Number(fallback);
  return Number.isFinite(value) ? value : Number(fallback);
}

function parseRouteThreshold(routerRaw, metadataKey) {
  const re = new RegExp(
    "when\\s*:\\s*\\{[^}\\n]*metadata\\s*:\\s*" +
      metadataKey +
      "\\s*,[^}\\n]*op\\s*:\\s*lt\\s*,[^}\\n]*value\\s*:\\s*" +
      NUMBER_RE +
      "[^}\\n]*\\}"
  );
  const match = String(routerRaw || "").match(re);
  if (!match) return null;
  const value = Number(match[1]);
  return Number.isFinite(value) ? value : null;
}

function parseBoolOption(raw, fallback) {
  if (raw === null || raw === undefined || raw === "") return fallback;
  if (typeof raw === "boolean") return raw;
  const s = String(raw).trim().toLowerCase();
  if (s === "false" || s === "0" || s === "no" || s === "off") return false;
  if (s === "true" || s === "1" || s === "yes" || s === "on") return true;
  return fallback;
}

function parseNumOption(raw, fallback) {
  if (raw === null || raw === undefined || raw === "") return fallback;
  const n = Number(raw);
  return Number.isFinite(n) ? n : fallback;
}

/**
 * Extract AvVideoStylize options from the hydrated video YAML, falling back to
 * caller params (supporting both canonical and manifest key names) and defaults.
 */
export function parseVideoStylizeOptions(yaml, fallbackParams = {}) {
  const node = parseYamlNodes(yaml).find((n) => n.kernel === "AvVideoStylize");
  const scope = node ? node.raw : String(yaml || "");
  const p = fallbackParams || {};

  const styleRaw = yamlOptionScalar(scope, "style");
  const intensityRaw = yamlOptionScalar(scope, "intensity");
  const reactiveRaw = yamlOptionScalar(scope, "audio_reactive");
  const audioLevelRaw = yamlOptionScalar(scope, "audio_level");
  const progressRaw = yamlOptionScalar(scope, "frame_progress");

  return {
    style: styleRaw ?? p.style ?? p.video_style ?? "cinema",
    intensity: parseNumOption(intensityRaw, parseNumOption(p.intensity ?? p.video_intensity, 80)),
    audio_reactive: parseBoolOption(reactiveRaw, parseBoolOption(p.audio_reactive, true)),
    audio_level: parseNumOption(audioLevelRaw, parseNumOption(p.audio_level, 0.35)),
    frame_progress: parseNumOption(progressRaw, parseNumOption(p.frame_progress, 0)),
  };
}

/**
 * Detect single-pass / conditional-route RGBA graphs that have an equivalent
 * WebGPU fast path, extracting exact node IDs and thresholds from the YAML.
 */
export function inspectRgbaGpuRoute(yaml) {
  const text = String(yaml || "");
  if (/(^|\n)\s*back_edges\s*:/m.test(text)) return null;

  const nodes = parseYamlNodes(text);
  const kernelNodes = nodes.filter((n) => n.kernel);
  const kernelNames = [...new Set(kernelNodes.map((n) => n.kernel))];

  if (nodes.length === 1 && kernelNodes.length === 1 && kernelNodes[0].kernel === "AvVideoStylize") {
    return {
      kind: "video",
      nodeName: kernelNodes[0].name || "video_fx",
    };
  }

  const allowed = new Set([
    "StudioImageAnalyze",
    "StudioRouteJoin",
    "StudioLowLightBoost",
    "StudioAutoTone",
    "StudioFilmGrade",
  ]);
  const routerNode = nodes.find((n) => n.type === "route");
  if (!routerNode || !kernelNames.every((name) => allowed.has(name))) {
    return null;
  }

  const analyzeNode = kernelNodes.find((n) => n.kernel === "StudioImageAnalyze");
  const joinNode = kernelNodes.find((n) => n.kernel === "StudioRouteJoin");
  const lowlightNode = kernelNodes.find((n) => n.kernel === "StudioLowLightBoost");
  const autoNode = kernelNodes.find((n) => n.kernel === "StudioAutoTone");
  const filmNode = kernelNodes.find((n) => n.kernel === "StudioFilmGrade");
  if (!analyzeNode || !joinNode || !lowlightNode || !autoNode || !filmNode) {
    return null;
  }

  if (!/\bmode\s*:\s*first\b/.test(routerNode.raw)) return null;
  if (!/\bunmatched\s*:\s*balanced_branch\b/.test(routerNode.raw)) return null;

  const darkIdx = routerNode.raw.search(/metadata\s*:\s*mean_luma\s*,\s*op\s*:\s*lt\b/);
  const contrastIdx = routerNode.raw.search(/metadata\s*:\s*contrast\s*,\s*op\s*:\s*lt\b/);
  if (darkIdx < 0 || contrastIdx < 0 || darkIdx >= contrastIdx) return null;

  const darkThreshold = parseRouteThreshold(routerNode.raw, "mean_luma");
  const contrastThreshold = parseRouteThreshold(routerNode.raw, "contrast");
  if (darkThreshold === null || contrastThreshold === null) return null;

  return {
    kind: "color",
    kernelNames,
    analyzeNode: analyzeNode.name || "analyze",
    joinNode: joinNode.name || "join",
    darkThreshold,
    contrastThreshold,
    branches: {
      lowlight: {
        kind: "lowlight",
        node: lowlightNode.name || "night_boost",
        kernel: "StudioLowLightBoost",
        route: "night_boost",
      },
      auto: {
        kind: "auto",
        node: autoNode.name || "tone_stretch",
        kernel: "StudioAutoTone",
        route: "tone_stretch",
      },
      film: {
        kind: "film",
        node: filmNode.name || "film_grade",
        kernel: "StudioFilmGrade",
        route: "film_grade",
      },
    },
  };
}

/**
 * Evaluate Smart Auto-Enhance routing against image telemetry and produce
 * CPU-compatible branch selection, skipped node IDs, and flat outputMeta.
 */
export function resolveSmartEnhanceRoute(route, telemetry) {
  const branch =
    telemetry.mean_luma < route.darkThreshold
      ? route.branches.lowlight
      : telemetry.contrast < route.contrastThreshold
        ? route.branches.auto
        : route.branches.film;

  const skippedNodes = Object.values(route.branches)
    .filter((b) => b.node !== branch.node)
    .map((b) => b.node);

  const outputMeta = {
    ...telemetry,
    route_branch: branch.route,
  };

  return { branch, skippedNodes, outputMeta };
}
