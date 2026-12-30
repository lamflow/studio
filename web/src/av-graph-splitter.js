/**
 * Generic LamFlow Browser Video / Video+Audio Graph YAML Splitter
 *
 * Allows ANY community pipeline with `category: "video"` and `defaultRuntime: "wasm"`
 * to reuse the browser `#avStage` workbench (camera+mic recording, file upload,
 * dubbing, synced playback, and MP4/WebM export) without any frontend code changes.
 *
 * Supported graph topologies inside `pipelines/<slug>/graph.yaml`:
 *  1. Dual-branch Video + Audio graph (`input_ports: [rgba, audio]`, `output_ports: [video_out, audio_out]`):
 *     Automatically partitioned by port reachability into:
 *       - Video subgraph (`input_ports: [rgba]`, `output_ports: [out]`) run per frame
 *       - Audio subgraph (`input_ports: [audio]`, `output_ports: [out]`) run on the audio track
 *  2. Pure-video browser WASM graph (`input_ports: [rgba]`, `output_ports: [out]` or `[video_out]`):
 *     Runs the video subgraph per frame while passing the original / dubbed audio track through.
 *
 * Optional live system placeholders available in video nodes:
 *   - `{{audio_level}}`: normalized [0, 1] RMS envelope from the active audio track at the frame's timestamp
 *   - `{{frame_progress}}`: normalized [0, 1] timeline position `t / duration`
 *   - `{{width}}`, `{{height}}`, `{{sample_rate}}`
 */

function stripYamlComment(line) {
  let inSingle = false;
  let inDouble = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === "'" && !inDouble) inSingle = !inSingle;
    else if (ch === '"' && !inSingle && line[i - 1] !== "\\") inDouble = !inDouble;
    else if (ch === "#" && !inSingle && !inDouble && (i === 0 || /\s/.test(line[i - 1]))) {
      return line.slice(0, i);
    }
  }
  return line;
}

function unquoteScalar(raw) {
  const s = String(raw || "").trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1).trim();
  }
  return s;
}

function parseInlineList(raw) {
  const m = String(raw || "").match(/\[(.*)\]/);
  if (!m) return [];
  return m[1]
    .split(",")
    .map((s) => unquoteScalar(s))
    .filter(Boolean);
}

function lineIndent(line) {
  const m = line.match(/^(\s*)/);
  return m ? m[1].length : 0;
}

function parseListField(lines, startIdx, fieldIndent) {
  const firstCode = stripYamlComment(lines[startIdx]).trim();
  const colonIdx = firstCode.indexOf(":");
  const rest = colonIdx >= 0 ? firstCode.slice(colonIdx + 1).trim() : "";
  if (rest.startsWith("[")) {
    return { items: parseInlineList(rest), nextIdx: startIdx + 1 };
  }
  const items = [];
  let i = startIdx + 1;
  while (i < lines.length) {
    const code = stripYamlComment(lines[i]);
    if (!code.trim()) {
      i++;
      continue;
    }
    const ind = lineIndent(code);
    const trimmed = code.trim();
    if (ind <= fieldIndent && !trimmed.startsWith("-")) break;
    if (ind < fieldIndent) break;
    if (trimmed.startsWith("-")) {
      const val = unquoteScalar(trimmed.slice(1));
      if (val) items.push(val);
      i++;
      continue;
    }
    break;
  }
  return { items, nextIdx: i };
}

function splitItemBlocks(sectionLines) {
  const blocks = [];
  let baseIndent = null;
  let current = null;
  for (const rawLine of sectionLines) {
    const code = stripYamlComment(rawLine);
    const trimmed = code.trim();
    if (!trimmed) {
      if (current) current.push(rawLine);
      continue;
    }
    const ind = lineIndent(code);
    if (baseIndent === null && trimmed.startsWith("-")) {
      baseIndent = ind;
    }
    if (baseIndent !== null && ind === baseIndent && trimmed.startsWith("-")) {
      if (current) blocks.push(current);
      current = [rawLine];
    } else if (current) {
      current.push(rawLine);
    }
  }
  if (current) blocks.push(current);
  // Trim trailing blank lines inside each block
  return blocks.map((b) => {
    const copy = b.slice();
    while (copy.length > 0 && !copy[copy.length - 1].trim()) copy.pop();
    return copy;
  });
}

function parseExecutorBlock(rawLines) {
  let name = "";
  for (const rawLine of rawLines) {
    const code = stripYamlComment(rawLine).trim();
    if (!code) continue;
    const inlineMatch = code.match(/name\s*:\s*([^,}\s]+)/);
    if (inlineMatch) {
      name = unquoteScalar(inlineMatch[1]);
      break;
    }
  }
  return { name, rawLines };
}

function parseNodeBlock(rawLines) {
  let name = "";
  let kernel = "";
  let type = "";
  let executor = "";
  let inputPorts = [];
  let outputPorts = [];
  let backEdges = [];
  const routeTargets = [];

  for (let i = 0; i < rawLines.length; i++) {
    const code = stripYamlComment(rawLines[i]);
    const trimmed = code.trim();
    if (!trimmed) continue;
    const ind = lineIndent(code);

    // Strip leading "- " for the first field on the list marker line
    const body = trimmed.startsWith("- ") ? trimmed.slice(2).trim() : trimmed;
    const bodyIndent = trimmed.startsWith("- ") ? ind + 2 : ind;

    if (body.startsWith("name:")) {
      if (!name) name = unquoteScalar(body.slice(5));
    } else if (body.startsWith("kernel:")) {
      kernel = unquoteScalar(body.slice(7));
    } else if (body.startsWith("type:") && !type) {
      // Avoid matching nested input_policy: { type: immediate } or nested indented type:
      if (bodyIndent <= 4) type = unquoteScalar(body.slice(5));
    } else if (body.startsWith("executor:")) {
      executor = unquoteScalar(body.slice(9));
    } else if (body.startsWith("input_ports:") || body.startsWith("inputs:")) {
      const parsed = parseListField(rawLines, i, bodyIndent);
      inputPorts = parsed.items;
      i = parsed.nextIdx - 1;
    } else if (body.startsWith("output_ports:") || body.startsWith("outputs:")) {
      const parsed = parseListField(rawLines, i, bodyIndent);
      outputPorts = parsed.items;
      i = parsed.nextIdx - 1;
    } else if (body.startsWith("back_edges:")) {
      const parsed = parseListField(rawLines, i, bodyIndent);
      backEdges = parsed.items;
      i = parsed.nextIdx - 1;
    } else if (body.startsWith("unmatched:")) {
      const target = unquoteScalar(body.slice(10));
      if (target) routeTargets.push(target);
    } else if (body.startsWith("to:")) {
      const target = unquoteScalar(body.slice(3));
      if (target) routeTargets.push(target);
    }
  }

  return {
    name,
    kernel,
    type,
    executor,
    inputPorts,
    outputPorts,
    backEdges,
    routeTargets,
    rawLines,
  };
}

function replacePortTokenInListExpr(text, fromPort, toPort) {
  return text.replace(/\[(.*)\]/, (whole, inner) => {
    const items = inner.split(",").map((part) => {
      const leading = part.match(/^\s*/)[0];
      const trailing = part.match(/\s*$/)[0];
      const core = part.trim();
      const unq = unquoteScalar(core);
      if (unq === fromPort) {
        const quoted =
          (core.startsWith('"') && core.endsWith('"')) || (core.startsWith("'") && core.endsWith("'"));
        const replacement = quoted ? core[0] + toPort + core[0] : toPort;
        return leading + replacement + trailing;
      }
      return part;
    });
    return "[" + items.join(",") + "]";
  });
}

function rewritePortNameInNodeLines(rawLines, fromPort, toPort) {
  if (!fromPort || !toPort || fromPort === toPort) return rawLines.slice();
  const out = [];
  let activePortListIndent = null;

  for (let i = 0; i < rawLines.length; i++) {
    const rawLine = rawLines[i];
    const code = stripYamlComment(rawLine);
    const comment = rawLine.slice(code.length);
    const trimmed = code.trim();
    if (!trimmed) {
      out.push(rawLine);
      continue;
    }
    const ind = lineIndent(code);

    if (activePortListIndent !== null) {
      if (trimmed.startsWith("-") && ind >= activePortListIndent) {
        const afterDash = trimmed.slice(1);
        const val = unquoteScalar(afterDash);
        if (val === fromPort) {
          const prefix = code.slice(0, code.indexOf("-") + 1);
          const leadingSp = afterDash.match(/^\s*/)[0] || " ";
          out.push(prefix + leadingSp + toPort + comment);
          continue;
        }
        out.push(rawLine);
        continue;
      }
      if (ind <= activePortListIndent) {
        activePortListIndent = null;
      }
    }

    const body = trimmed.startsWith("- ") ? trimmed.slice(2).trim() : trimmed;
    const bodyIndent = trimmed.startsWith("- ") ? ind + 2 : ind;

    if (
      body.startsWith("output_ports:") ||
      body.startsWith("outputs:") ||
      body.startsWith("input_ports:") ||
      body.startsWith("inputs:") ||
      body.startsWith("back_edges:")
    ) {
      const colonIdx = code.indexOf(":");
      const head = code.slice(0, colonIdx + 1);
      const tail = code.slice(colonIdx + 1);
      if (tail.includes("[")) {
        out.push(head + replacePortTokenInListExpr(tail, fromPort, toPort) + comment);
      } else {
        activePortListIndent = bodyIndent;
        out.push(rawLine);
      }
      continue;
    }

    if (body.startsWith("to:") || body.startsWith("unmatched:")) {
      const colonIdx = code.indexOf(":");
      const head = code.slice(0, colonIdx + 1);
      const tail = code.slice(colonIdx + 1);
      if (unquoteScalar(tail) === fromPort) {
        const leadingSp = tail.match(/^\s*/)[0] || " ";
        out.push(head + leadingSp + toPort + comment);
        continue;
      }
    }

    out.push(rawLine);
  }
  return out;
}

function collectReachableNodes(allNodes, seedPort) {
  const knownPorts = new Set([seedPort]);
  const selected = new Set();
  let changed = true;
  while (changed) {
    changed = false;
    for (let idx = 0; idx < allNodes.length; idx++) {
      if (selected.has(idx)) continue;
      const node = allNodes[idx];
      const touches = node.inputPorts.some((p) => knownPorts.has(p));
      if (touches) {
        selected.add(idx);
        for (const outP of node.outputPorts) knownPorts.add(outP);
        for (const rt of node.routeTargets) knownPorts.add(rt);
        changed = true;
      }
    }
  }
  const nodes = allNodes.filter((_, idx) => selected.has(idx));
  return { nodes, indices: selected, ports: knownPorts };
}

function pickTerminalOutputPort(branchNodes, graphOutputs, preferredNames) {
  const produced = new Set();
  for (const n of branchNodes) {
    for (const p of n.outputPorts) produced.add(p);
  }
  for (const pref of preferredNames) {
    if (graphOutputs.includes(pref) && produced.has(pref)) return pref;
  }
  for (const gOut of graphOutputs) {
    if (produced.has(gOut)) return gOut;
  }
  for (const pref of preferredNames) {
    if (produced.has(pref)) return pref;
  }
  for (let i = branchNodes.length - 1; i >= 0; i--) {
    if (branchNodes[i].outputPorts.length > 0) {
      return branchNodes[i].outputPorts[0];
    }
  }
  return null;
}

function emitSubgraphYaml({ topScalars, executors, branchNodes, inputPort, terminalPort }) {
  const usedExecNames = new Set(branchNodes.map((n) => n.executor).filter(Boolean));
  const selectedExecutors =
    usedExecNames.size > 0
      ? executors.filter((ex) => !ex.name || usedExecNames.has(ex.name))
      : executors;
  const finalExecutors = selectedExecutors.length > 0 ? selectedExecutors : executors;

  // Guard against the pathological case where an internal non-terminal port is literally named "out"
  const branchPorts = new Set();
  for (const n of branchNodes) {
    for (const p of n.inputPorts) branchPorts.add(p);
    for (const p of n.outputPorts) branchPorts.add(p);
    for (const p of n.backEdges) branchPorts.add(p);
  }
  const needsInternalOutEscape = terminalPort !== "out" && branchPorts.has("out");

  const renderedNodeBlocks = branchNodes.map((node) => {
    let lines = node.rawLines.slice();
    if (needsInternalOutEscape) {
      lines = rewritePortNameInNodeLines(lines, "out", "__lamflow_internal_out");
    }
    if (terminalPort && terminalPort !== "out") {
      lines = rewritePortNameInNodeLines(lines, terminalPort, "out");
    }
    return lines.join("\n");
  });

  const out = [];
  let hasStats = false;
  for (const line of topScalars) {
    if (/^stats\s*:/.test(line.trim())) hasStats = true;
    out.push(line);
  }
  if (!hasStats) out.push("stats: full");

  out.push("executors:");
  if (finalExecutors.length > 0) {
    for (const ex of finalExecutors) {
      out.push(ex.rawLines.join("\n"));
    }
  } else {
    out.push("  - { name: web, type: DelegatingExecutor }");
  }

  out.push("input_ports: [" + inputPort + "]");
  out.push("output_ports: [out]");
  out.push("nodes:");
  for (const block of renderedNodeBlocks) {
    out.push(block);
  }
  return out.join("\n");
}

/**
 * Hydrate `{{param}}` placeholders in a browser Video / Video+Audio graph template,
 * supporting both pipeline `manifest.defaults` and live system placeholders
 * (`audio_level`, `frame_progress`, `sample_rate`, `width`, `height`).
 */
export function hydrateAvGraphTemplate(yamlTemplate, params = {}, defaults = {}, extra = {}) {
  const rawAudioLevel = extra.audio_level ?? extra.audioLevel;
  const rawFrameProgress = extra.frame_progress ?? extra.frameProgress;
  const rawSampleRate = extra.sample_rate ?? extra.sampleRate;

  const systemFallbacks = {
    width: extra.width ?? 640,
    height: extra.height ?? 360,
    sample_rate: rawSampleRate ?? 24000,
    audio_level:
      rawAudioLevel !== undefined
        ? Number(Math.max(0, Math.min(1, Number(rawAudioLevel))).toFixed(3))
        : 0.35,
    frame_progress:
      rawFrameProgress !== undefined
        ? Number(Math.max(0, Math.min(1, Number(rawFrameProgress))).toFixed(4))
        : 0,
    auto_normalize: extra.auto_normalize ?? false,
  };

  return String(yamlTemplate || "").replace(/\{\{\s*([a-zA-Z0-9_]+)\s*\}\}/g, (_, key) => {
    if (key === "audio_level" && rawAudioLevel !== undefined) return String(systemFallbacks.audio_level);
    if (key === "frame_progress" && rawFrameProgress !== undefined) return String(systemFallbacks.frame_progress);
    if (key === "sample_rate" && rawSampleRate !== undefined) return String(systemFallbacks.sample_rate);
    if (extra[key] !== undefined) return String(extra[key]);
    if (params && params[key] !== undefined) return String(params[key]);
    if (defaults && defaults[key] !== undefined) return String(defaults[key]);
    if (systemFallbacks[key] !== undefined) return String(systemFallbacks[key]);
    return "";
  });
}

/**
 * Partition an arbitrary browser Video / Video+Audio LamFlow `graph.yaml` into:
 *   - `videoYaml`: standalone `input_ports: [rgba]` -> `output_ports: [out]` graph
 *   - `audioYaml`: optional standalone `input_ports: [audio]` -> `output_ports: [out]` graph (or `null` for video-only passthrough)
 */
export function splitAvGraphYaml(yamlText) {
  const text = String(yamlText || "");
  const lines = text.split(/\r?\n/);

  const topScalars = [];
  let graphInputs = [];
  let graphOutputs = [];
  const executorLines = [];
  const nodeLines = [];
  let section = null;

  for (let i = 0; i < lines.length; i++) {
    const rawLine = lines[i];
    const code = stripYamlComment(rawLine);
    const trimmed = code.trim();

    if (!trimmed) {
      if (section === "executors") executorLines.push(rawLine);
      else if (section === "nodes") nodeLines.push(rawLine);
      continue;
    }

    const ind = lineIndent(code);
    if (ind === 0) {
      if (trimmed.startsWith("executors:")) {
        section = "executors";
        continue;
      }
      if (trimmed.startsWith("nodes:")) {
        section = "nodes";
        continue;
      }
      if (trimmed.startsWith("input_ports:") || trimmed.startsWith("inputs:")) {
        section = null;
        const parsed = parseListField(lines, i, 0);
        graphInputs = parsed.items;
        i = parsed.nextIdx - 1;
        continue;
      }
      if (trimmed.startsWith("output_ports:") || trimmed.startsWith("outputs:")) {
        section = null;
        const parsed = parseListField(lines, i, 0);
        graphOutputs = parsed.items;
        i = parsed.nextIdx - 1;
        continue;
      }
      section = null;
      topScalars.push(rawLine);
      continue;
    }

    if (section === "executors") {
      executorLines.push(rawLine);
    } else if (section === "nodes") {
      nodeLines.push(rawLine);
    }
  }

  const executors = splitItemBlocks(executorLines).map(parseExecutorBlock);
  const nodes = splitItemBlocks(nodeLines).map(parseNodeBlock);

  if (nodes.length === 0) {
    return {
      ok: false,
      error: "Browser video graph.yaml must declare at least one node under nodes:.",
      hasVideoBranch: false,
      hasAudioBranch: false,
      videoYaml: null,
      audioYaml: null,
      videoNodeNames: [],
      audioNodeNames: [],
      videoKernelNames: [],
      audioKernelNames: [],
      videoOutputPort: null,
      audioOutputPort: null,
      usesAudioReactive: false,
    };
  }

  const videoReach = collectReachableNodes(nodes, "rgba");
  const audioReach = collectReachableNodes(nodes, "audio");

  const crossBranchNodes = [];
  for (const idx of videoReach.indices) {
    if (audioReach.indices.has(idx)) {
      crossBranchNodes.push(nodes[idx].name || ("node#" + idx));
    }
  }
  if (crossBranchNodes.length > 0) {
    return {
      ok: false,
      error:
        "Node(s) " +
        crossBranchNodes.join(", ") +
        " mix video (rgba) and audio ports. Browser WASM video pipelines execute video and audio as separate branches (use {{audio_level}} to pass live audio RMS energy into video nodes).",
      hasVideoBranch: videoReach.nodes.length > 0,
      hasAudioBranch: audioReach.nodes.length > 0,
      videoYaml: null,
      audioYaml: null,
      videoNodeNames: videoReach.nodes.map((n) => n.name).filter(Boolean),
      audioNodeNames: audioReach.nodes.map((n) => n.name).filter(Boolean),
      videoKernelNames: videoReach.nodes.map((n) => n.kernel).filter(Boolean),
      audioKernelNames: audioReach.nodes.map((n) => n.kernel).filter(Boolean),
      videoOutputPort: null,
      audioOutputPort: null,
      usesAudioReactive: false,
    };
  }

  if (videoReach.nodes.length === 0) {
    return {
      ok: false,
      error: "Browser video graph.yaml must have a video branch consuming input port `rgba`.",
      hasVideoBranch: false,
      hasAudioBranch: audioReach.nodes.length > 0,
      videoYaml: null,
      audioYaml: null,
      videoNodeNames: [],
      audioNodeNames: audioReach.nodes.map((n) => n.name).filter(Boolean),
      videoKernelNames: [],
      audioKernelNames: audioReach.nodes.map((n) => n.kernel).filter(Boolean),
      videoOutputPort: null,
      audioOutputPort: null,
      usesAudioReactive: false,
    };
  }

  const videoOutputPort = pickTerminalOutputPort(videoReach.nodes, graphOutputs, ["out", "video_out"]);
  if (!videoOutputPort) {
    return {
      ok: false,
      error: "Video branch in graph.yaml has no output port.",
      hasVideoBranch: true,
      hasAudioBranch: audioReach.nodes.length > 0,
      videoYaml: null,
      audioYaml: null,
      videoNodeNames: videoReach.nodes.map((n) => n.name).filter(Boolean),
      audioNodeNames: audioReach.nodes.map((n) => n.name).filter(Boolean),
      videoKernelNames: videoReach.nodes.map((n) => n.kernel).filter(Boolean),
      audioKernelNames: audioReach.nodes.map((n) => n.kernel).filter(Boolean),
      videoOutputPort: null,
      audioOutputPort: null,
      usesAudioReactive: false,
    };
  }

  const hasAudioBranch = audioReach.nodes.length > 0;
  let audioOutputPort = null;
  if (hasAudioBranch) {
    audioOutputPort = pickTerminalOutputPort(audioReach.nodes, graphOutputs, ["audio_out", "out"]);
    if (!audioOutputPort) {
      return {
        ok: false,
        error: "Audio branch in graph.yaml has no output port.",
        hasVideoBranch: true,
        hasAudioBranch: true,
        videoYaml: null,
        audioYaml: null,
        videoNodeNames: videoReach.nodes.map((n) => n.name).filter(Boolean),
        audioNodeNames: audioReach.nodes.map((n) => n.name).filter(Boolean),
        videoKernelNames: videoReach.nodes.map((n) => n.kernel).filter(Boolean),
        audioKernelNames: audioReach.nodes.map((n) => n.kernel).filter(Boolean),
        videoOutputPort,
        audioOutputPort: null,
        usesAudioReactive: false,
      };
    }
  } else if (graphInputs.includes("audio")) {
    return {
      ok: false,
      error: "graph.yaml declares `audio` in input_ports but no node consumes `audio`.",
      hasVideoBranch: true,
      hasAudioBranch: false,
      videoYaml: null,
      audioYaml: null,
      videoNodeNames: videoReach.nodes.map((n) => n.name).filter(Boolean),
      audioNodeNames: [],
      videoKernelNames: videoReach.nodes.map((n) => n.kernel).filter(Boolean),
      audioKernelNames: [],
      videoOutputPort,
      audioOutputPort: null,
      usesAudioReactive: false,
    };
  }

  const videoYaml = emitSubgraphYaml({
    topScalars,
    executors,
    branchNodes: videoReach.nodes,
    inputPort: "rgba",
    terminalPort: videoOutputPort,
  });

  const audioYaml = hasAudioBranch
    ? emitSubgraphYaml({
        topScalars,
        executors,
        branchNodes: audioReach.nodes,
        inputPort: "audio",
        terminalPort: audioOutputPort,
      })
    : null;

  const usesAudioReactive = /audio_level|audio_reactive/.test(videoYaml);

  return {
    ok: true,
    error: null,
    hasVideoBranch: true,
    hasAudioBranch,
    videoYaml,
    audioYaml,
    videoNodeNames: videoReach.nodes.map((n) => n.name).filter(Boolean),
    audioNodeNames: audioReach.nodes.map((n) => n.name).filter(Boolean),
    videoKernelNames: videoReach.nodes.map((n) => n.kernel).filter(Boolean),
    audioKernelNames: audioReach.nodes.map((n) => n.kernel).filter(Boolean),
    videoOutputPort,
    audioOutputPort,
    usesAudioReactive,
  };
}

/**
 * Hydrate and split a browser Video / Video+Audio pipeline (manifest object or raw YAML string)
 * into runnable video and optional audio subgraphs.
 */
export function buildAvBranchYamls(pplOrYaml, params = {}, runtimeCtx = {}) {
  const isObj = pplOrYaml && typeof pplOrYaml === "object";
  const yamlTemplate = isObj ? pplOrYaml.yamlTemplate || "" : String(pplOrYaml || "");
  const defaults = isObj ? pplOrYaml.defaults || {} : {};
  const hydrated = hydrateAvGraphTemplate(yamlTemplate, params, defaults, runtimeCtx);
  const split = splitAvGraphYaml(hydrated);
  if (!split.ok) {
    throw new Error(split.error || "Invalid browser video LamFlow graph YAML");
  }
  return split;
}

export function buildAvVideoSubgraphYaml(pplOrYaml, params = {}, runtimeCtx = {}) {
  return buildAvBranchYamls(pplOrYaml, params, runtimeCtx).videoYaml;
}

export function buildAvAudioSubgraphYaml(pplOrYaml, params = {}, runtimeCtx = {}) {
  return buildAvBranchYamls(pplOrYaml, params, runtimeCtx).audioYaml;
}
