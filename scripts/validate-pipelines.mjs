#!/usr/bin/env node
/**
 * LamFlow Studio Pipeline Validator
 * Checks every pipelines/<slug>/{manifest.json, graph.yaml, [kernels.mjs]} against the
 * Studio schema, DAG referential integrity, YAML placeholder bindings, custom JS kernels,
 * and known browser kernels.
 *
 * SECURITY & TRUST BOUNDARY: Custom JS kernels (pipelines/<slug>/kernels.mjs) are validated
 * exclusively via static ESTree AST analysis (rollup/parseAst) so untrusted PR code is NEVER
 * imported or executed during CI validation. Static AST checks are a code-admission policy—
 * NOT a runtime sandbox—and the Studio Web Worker provides thread/DOM execution isolation,
 * NOT a security boundary for arbitrary untrusted JS. Maintainer review is still required.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseAst } from "rollup/parseAst";
import { hydrateAvGraphTemplate, splitAvGraphYaml } from "../web/src/av-graph-splitter.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const defaultPipelinesDir = path.join(rootDir, "pipelines");

export const KNOWN_BROWSER_KERNELS = new Set([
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
  "sample_rate",
  "audio_level",
  "frame_progress",
  "input",
  "output",
]);

const VALID_CATEGORIES = new Set(["image", "video", "audio"]);
const VALID_RUNTIMES = new Set(["wasm", "backend"]);
const VALID_TONES = new Set(["indigo", "sky", "cyan", "emerald", "amber"]);
const VALID_CONTROL_TYPES = new Set(["range", "chips", "swatches", "toggle", "model", "bg_image"]);
const VALID_NODE_KINDS = new Set(["io", "lamflow", "onnx", "route", "kernel", "js"]);
const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const GITHUB_HANDLE_RE = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,37}[a-zA-Z0-9])?$/;
const KERNEL_NAME_RE = /^[A-Za-z][A-Za-z0-9_]{1,63}$/;

// Global identifiers forbidden as evaluated references inside custom pure-compute kernels.
const FORBIDDEN_IDENTIFIERS = new Set([
  "eval",
  "Function",
  "AsyncFunction",
  "GeneratorFunction",
  "AsyncGeneratorFunction",
  "importScripts",
  "globalThis",
  "global",
  "self",
  "window",
  "document",
  "process",
  "Buffer",
  "require",
  "module",
  "exports",
  "__dirname",
  "__filename",
  "fetch",
  "XMLHttpRequest",
  "WebSocket",
  "EventSource",
  "navigator",
  "location",
  "localStorage",
  "sessionStorage",
  "indexedDB",
  "caches",
  "Worker",
  "SharedWorker",
  "ServiceWorker",
  "Deno",
  "Bun",
  "Reflect",
  "Proxy",
  "postMessage",
  "addEventListener",
  "removeEventListener",
  "setTimeout",
  "setInterval",
  "setImmediate",
  "queueMicrotask",
]);

// Member property names forbidden on MemberExpression (blocks prototype/Function escapes).
const FORBIDDEN_MEMBER_PROPS = new Set([
  "constructor",
  "__proto__",
  "prototype",
  "__defineGetter__",
  "__defineSetter__",
  "__lookupGetter__",
  "__lookupSetter__",
  "eval",
  "Function",
  "globalThis",
  "process",
  "require",
  "child_process",
  "mainModule",
  "getPrototypeOf",
  "setPrototypeOf",
  "defineProperty",
  "defineProperties",
  "getOwnPropertyDescriptor",
  "getOwnPropertyDescriptors",
]);

const ALLOWED_TOP_LEVEL_STATEMENTS = new Set([
  "VariableDeclaration",
  "FunctionDeclaration",
  "ClassDeclaration",
  "ExportNamedDeclaration",
  "ExportDefaultDeclaration",
  "EmptyStatement",
]);

const ALLOWED_TOP_LEVEL_NEW_CTORS = new Set([
  "Int8Array",
  "Uint8Array",
  "Uint8ClampedArray",
  "Int16Array",
  "Uint16Array",
  "Int32Array",
  "Uint32Array",
  "Float32Array",
  "Float64Array",
  "Array",
  "Set",
  "Map",
]);

function unwrapParens(node) {
  let cur = node;
  while (cur && cur.type === "ParenthesizedExpression") {
    cur = cur.expression;
  }
  return cur;
}

/**
 * Evaluate constant string expressions (string literals, template literals with
 * constant expressions, and "+" string concatenations) without executing code.
 */
function evalStaticString(node) {
  const n = unwrapParens(node);
  if (!n || typeof n !== "object") return null;
  if (n.type === "Literal" && typeof n.value === "string") {
    return n.value;
  }
  if (n.type === "TemplateLiteral") {
    let out = "";
    for (let i = 0; i < n.quasis.length; i++) {
      const cooked = n.quasis[i].value?.cooked ?? n.quasis[i].value?.raw ?? "";
      out += cooked;
      if (i < n.expressions.length) {
        const part = evalStaticString(n.expressions[i]);
        if (part === null) return null;
        out += part;
      }
    }
    return out;
  }
  if (n.type === "BinaryExpression" && n.operator === "+") {
    const left = evalStaticString(n.left);
    const right = evalStaticString(n.right);
    if (left !== null && right !== null) return left + right;
  }
  return null;
}

function getStaticPropertyKey(node) {
  if (!node) return null;
  if (node.computed) return null;
  if (node.key?.type === "Identifier") return node.key.name;
  if (node.key?.type === "Literal" && typeof node.key.value === "string") return node.key.value;
  return null;
}

function isObjectFreezeCall(node) {
  const n = unwrapParens(node);
  return (
    n?.type === "CallExpression" &&
    n.callee?.type === "MemberExpression" &&
    !n.callee.computed &&
    n.callee.object?.type === "Identifier" &&
    n.callee.object.name === "Object" &&
    n.callee.property?.type === "Identifier" &&
    n.callee.property.name === "freeze" &&
    Array.isArray(n.arguments) &&
    n.arguments.length === 1
  );
}

function isMathCall(node) {
  const n = unwrapParens(node);
  return (
    n?.type === "CallExpression" &&
    n.callee?.type === "MemberExpression" &&
    !n.callee.computed &&
    n.callee.object?.type === "Identifier" &&
    n.callee.object.name === "Math" &&
    n.callee.property?.type === "Identifier"
  );
}

function walkAst(node, visitor, parent = null, prop = null) {
  if (!node || typeof node !== "object") return;
  if (Array.isArray(node)) {
    for (const item of node) walkAst(item, visitor, parent, prop);
    return;
  }
  if (typeof node.type !== "string") return;

  const descend = visitor(node, parent, prop);
  if (descend === false) return;

  for (const key of Object.keys(node)) {
    if (key === "type" || key === "start" || key === "end" || key === "loc" || key === "range") {
      continue;
    }
    const val = node[key];
    if (val && typeof val === "object") {
      walkAst(val, visitor, node, key);
    }
  }
}

function isNonEvaluatedIdentifier(node, parent, prop) {
  if (!parent) return false;
  switch (parent.type) {
    case "MemberExpression":
      return prop === "property" && !parent.computed;
    case "Property":
      // For shorthand `{ process }`, ESTree sets key AND value to Identifier("process").
      // Skipping `key` still visits `value`, so `{ process }` is still caught as an evaluated ref,
      // while `{ process(ctx) {} }` and `{ process: fn }` allow the valid method/property name.
      return prop === "key" && !parent.computed;
    case "MethodDefinition":
    case "PropertyDefinition":
      return prop === "key" && !parent.computed;
    case "LabeledStatement":
    case "BreakStatement":
    case "ContinueStatement":
      return prop === "label";
    case "ExportSpecifier":
      return prop === "exported";
    case "FunctionDeclaration":
    case "FunctionExpression":
    case "ClassDeclaration":
    case "ClassExpression":
      return prop === "id";
    case "VariableDeclarator":
      return prop === "id";
    default:
      return false;
  }
}

function validateTopLevelExpression(expr, issues) {
  walkAst(expr, (node) => {
    if (
      node.type === "FunctionExpression" ||
      node.type === "ArrowFunctionExpression" ||
      node.type === "FunctionDeclaration" ||
      node.type === "ClassDeclaration" ||
      node.type === "ClassExpression"
    ) {
      return false;
    }

    if (node.type === "CallExpression") {
      if (!isObjectFreezeCall(node) && !isMathCall(node)) {
        issues.push(
          "kernels.mjs disallows top-level function calls (only pure declarations, Math.*, or Object.freeze are allowed at module top level)."
        );
        return false;
      }
    } else if (node.type === "NewExpression") {
      const ctor = node.callee?.type === "Identifier" ? node.callee.name : null;
      if (!ctor || !ALLOWED_TOP_LEVEL_NEW_CTORS.has(ctor)) {
        issues.push(
          "kernels.mjs disallows top-level new expressions outside pure typed-array/collection literals."
        );
        return false;
      }
    } else if (
      node.type === "AwaitExpression" ||
      node.type === "YieldExpression" ||
      node.type === "TaggedTemplateExpression" ||
      node.type === "AssignmentExpression" ||
      node.type === "UpdateExpression"
    ) {
      issues.push("kernels.mjs disallows top-level side-effect expression (" + node.type + ").");
      return false;
    }
    return true;
  });
}

function classHasProcessMethod(classNode) {
  if (!classNode?.body || classNode.body.type !== "ClassBody") return false;
  for (const member of classNode.body.body || []) {
    if (
      member.type === "MethodDefinition" &&
      !member.static &&
      member.kind === "method" &&
      getStaticPropertyKey(member) === "process"
    ) {
      return true;
    }
  }
  return false;
}

function isFunctionLikeAst(node, bindings, seen = new Set()) {
  const n = unwrapParens(node);
  if (!n) return false;
  if (n.type === "FunctionExpression" || n.type === "ArrowFunctionExpression") {
    return true;
  }
  if (n.type === "Identifier") {
    if (seen.has(n.name)) return false;
    seen.add(n.name);
    if (bindings.fnDecls.has(n.name)) return true;
    if (bindings.varDecls.has(n.name)) {
      return isFunctionLikeAst(bindings.varDecls.get(n.name), bindings, seen);
    }
  }
  return false;
}

function isValidKernelSpecAst(node, bindings, seen = new Set()) {
  const n = unwrapParens(node);
  if (!n) return false;

  if (isObjectFreezeCall(n)) {
    return isValidKernelSpecAst(n.arguments[0], bindings, seen);
  }
  if (n.type === "FunctionExpression" || n.type === "ArrowFunctionExpression") {
    return true;
  }
  if (n.type === "ClassExpression") {
    return classHasProcessMethod(n);
  }
  if (n.type === "ObjectExpression") {
    for (const prop of n.properties || []) {
      if (prop.type !== "Property") continue;
      const key = getStaticPropertyKey(prop);
      if ((key === "process" || key === "create") && isFunctionLikeAst(prop.value, bindings)) {
        return true;
      }
    }
    return false;
  }
  if (n.type === "Identifier") {
    if (seen.has(n.name)) return false;
    seen.add(n.name);
    if (bindings.fnDecls.has(n.name)) return true;
    if (bindings.classDecls.has(n.name)) {
      return classHasProcessMethod(bindings.classDecls.get(n.name));
    }
    if (bindings.varDecls.has(n.name)) {
      return isValidKernelSpecAst(bindings.varDecls.get(n.name), bindings, seen);
    }
  }
  return false;
}

function resolveExportedObjectAst(node, bindings, seen = new Set()) {
  const n = unwrapParens(node);
  if (!n) return null;
  if (isObjectFreezeCall(n)) {
    return resolveExportedObjectAst(n.arguments[0], bindings, seen);
  }
  if (n.type === "ObjectExpression") {
    return n;
  }
  if (n.type === "Identifier") {
    if (seen.has(n.name)) return null;
    seen.add(n.name);
    if (bindings.varDecls.has(n.name)) {
      return resolveExportedObjectAst(bindings.varDecls.get(n.name), bindings, seen);
    }
  }
  return null;
}

/**
 * Pure static AST validator for pipelines/<slug>/kernels.mjs.
 * Never imports or executes the source string.
 * Returns { errors: string[], kernelNames: string[], slug: string }.
 */
export function validateKernelSource(src, slugDir = "<kernel>") {
  const issues = [];
  const kernelNames = [];

  let ast;
  try {
    ast = parseAst(src);
  } catch (err) {
    issues.push("kernels.mjs failed static JS parse: " + err.message);
    return { errors: issues, kernelNames, slug: slugDir };
  }

  const seenIssueKeys = new Set();
  const reportOnce = (key, msg) => {
    if (!seenIssueKeys.has(key)) {
      seenIssueKeys.add(key);
      issues.push(msg);
    }
  };

  walkAst(ast, (node, parent, prop) => {
    switch (node.type) {
      case "ImportDeclaration":
        reportOnce(
          "import-decl",
          "kernels.mjs uses static import declaration; custom kernels must be self-contained pure compute with zero imports."
        );
        return false;
      case "ImportExpression":
        reportOnce(
          "dynamic-import",
          "kernels.mjs uses forbidden dynamic import(); custom kernels must be self-contained pure compute."
        );
        return false;
      case "ExportAllDeclaration":
        reportOnce("export-all", "kernels.mjs uses forbidden export * from ...");
        return false;
      case "ExportNamedDeclaration":
        if (node.source) {
          reportOnce("re-export", "kernels.mjs uses forbidden re-export (export ... from ...).");
          return false;
        }
        break;
      case "MetaProperty":
        if (node.meta?.name === "import") {
          reportOnce("import-meta", "kernels.mjs uses forbidden import.meta.");
        }
        break;
      case "WithStatement":
        reportOnce("with-stmt", "kernels.mjs uses forbidden with statement.");
        break;
      case "DebuggerStatement":
        reportOnce("debugger", "kernels.mjs uses forbidden debugger statement.");
        break;
      case "Identifier": {
        if (!isNonEvaluatedIdentifier(node, parent, prop) && FORBIDDEN_IDENTIFIERS.has(node.name)) {
          reportOnce(
            "ident:" + node.name,
            "kernels.mjs references forbidden global/API " + node.name + "; kernels must be pure compute."
          );
        }
        break;
      }
      case "MemberExpression": {
        if (!node.computed && node.property?.type === "Identifier") {
          const pname = node.property.name;
          if (FORBIDDEN_MEMBER_PROPS.has(pname)) {
            reportOnce("member:" + pname, "kernels.mjs accesses forbidden property ." + pname + ".");
          }
        } else if (node.computed) {
          const staticProp = evalStaticString(node.property);
          if (
            staticProp !== null &&
            (FORBIDDEN_MEMBER_PROPS.has(staticProp) || FORBIDDEN_IDENTIFIERS.has(staticProp))
          ) {
            reportOnce(
              "cmember:" + staticProp,
              "kernels.mjs accesses forbidden computed property [" + JSON.stringify(staticProp) + "]."
            );
          }
        }
        break;
      }
      case "Property": {
        const keyStr = node.computed ? evalStaticString(node.key) : getStaticPropertyKey(node);
        if (keyStr === "__proto__") {
          reportOnce("prop:__proto__", "kernels.mjs uses forbidden __proto__ object property.");
        } else if (parent?.type === "ObjectPattern" && keyStr && FORBIDDEN_MEMBER_PROPS.has(keyStr)) {
          reportOnce(
            "pat-prop:" + keyStr,
            "kernels.mjs destructures forbidden property " + keyStr + "."
          );
        }
        break;
      }
      default:
        break;
    }
    return true;
  });

  const bindings = {
    varDecls: new Map(),
    fnDecls: new Set(),
    classDecls: new Map(),
  };

  let namedKernelsExpr = null;
  let defaultExportExpr = null;

  const recordDecl = (decl) => {
    if (!decl) return;
    if (decl.type === "VariableDeclaration") {
      for (const d of decl.declarations || []) {
        if (d.id?.type === "Identifier") {
          bindings.varDecls.set(d.id.name, d.init || null);
        }
        if (d.init) validateTopLevelExpression(d.init, issues);
      }
    } else if (decl.type === "FunctionDeclaration" && decl.id?.name) {
      bindings.fnDecls.add(decl.id.name);
    } else if (decl.type === "ClassDeclaration" && decl.id?.name) {
      bindings.classDecls.set(decl.id.name, decl);
    }
  };

  for (const stmt of ast.body || []) {
    if (!ALLOWED_TOP_LEVEL_STATEMENTS.has(stmt.type)) {
      reportOnce(
        "top-stmt:" + stmt.type,
        "kernels.mjs has forbidden top-level executable statement (" +
          stmt.type +
          "); move logic inside exported kernel functions."
      );
      continue;
    }

    if (
      stmt.type === "VariableDeclaration" ||
      stmt.type === "FunctionDeclaration" ||
      stmt.type === "ClassDeclaration"
    ) {
      recordDecl(stmt);
    } else if (stmt.type === "ExportNamedDeclaration") {
      if (stmt.declaration) {
        recordDecl(stmt.declaration);
        if (stmt.declaration.type === "VariableDeclaration") {
          for (const d of stmt.declaration.declarations || []) {
            if (d.id?.type === "Identifier" && d.id.name === "kernels") {
              namedKernelsExpr = d.init || null;
            }
          }
        }
      }
      for (const spec of stmt.specifiers || []) {
        const exportedName =
          spec.exported?.type === "Identifier" ? spec.exported.name : spec.exported?.value;
        if (exportedName === "kernels" && spec.local?.type === "Identifier") {
          namedKernelsExpr = spec.local;
        }
      }
    } else if (stmt.type === "ExportDefaultDeclaration") {
      if (stmt.declaration) {
        if (
          stmt.declaration.type !== "FunctionDeclaration" &&
          stmt.declaration.type !== "ClassDeclaration"
        ) {
          validateTopLevelExpression(stmt.declaration, issues);
        }
        defaultExportExpr = stmt.declaration;
      }
    }
  }

  const exportTarget = namedKernelsExpr ?? defaultExportExpr;
  const kernelsObj = resolveExportedObjectAst(exportTarget, bindings);
  if (!kernelsObj) {
    issues.push(
      "kernels.mjs must statically export export const kernels = { ... } (or default object literal)."
    );
    return { errors: issues, kernelNames, slug: slugDir };
  }

  if (!Array.isArray(kernelsObj.properties) || kernelsObj.properties.length === 0) {
    issues.push("kernels.mjs exports an empty kernels object.");
    return { errors: issues, kernelNames, slug: slugDir };
  }

  const seenLocal = new Set();
  for (const prop of kernelsObj.properties) {
    if (prop.type === "SpreadElement") {
      issues.push("kernels.mjs exported kernels object must not use spread elements (...).");
      continue;
    }
    if (prop.computed) {
      issues.push("kernels.mjs exported kernels object must not use computed property keys.");
      continue;
    }
    const kname = getStaticPropertyKey(prop);
    if (!kname) {
      issues.push("kernels.mjs contains a kernel entry with an unrecognized key.");
      continue;
    }
    if (!KERNEL_NAME_RE.test(kname)) {
      issues.push("Invalid custom JS kernel name in kernels.mjs: " + kname);
      continue;
    }
    if (seenLocal.has(kname)) {
      issues.push("Duplicate custom JS kernel name in kernels.mjs: " + kname);
      continue;
    }
    seenLocal.add(kname);

    if (KNOWN_BROWSER_KERNELS.has(kname)) {
      issues.push("Custom JS kernel " + kname + " shadows a built-in Rust kernel.");
      continue;
    }
    if (!isValidKernelSpecAst(prop.value, bindings)) {
      issues.push(
        "Custom JS kernel " +
          kname +
          " must be a function, class with process(ctx), { process(ctx) }, or { create() }."
      );
      continue;
    }
    kernelNames.push(kname);
  }

  return { errors: issues, kernelNames, slug: slugDir };
}

export function validatePipelinesDir(pipelinesDir = defaultPipelinesDir) {
  const errors = [];
  const warnings = [];
  const fail = (slug, msg) => errors.push("[" + slug + "] " + msg);
  const warn = (slug, msg) => warnings.push("[" + slug + "] " + msg);

  if (!fs.existsSync(pipelinesDir)) {
    return {
      pipelineCount: 0,
      customKernelCount: 0,
      errors: ["Missing pipelines/ directory: " + pipelinesDir],
      warnings,
    };
  }

  const entries = fs
    .readdirSync(pipelinesDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .sort((a, b) => a.name.localeCompare(b.name));

  if (entries.length === 0) {
    return {
      pipelineCount: 0,
      customKernelCount: 0,
      errors: ["No pipelines found under " + pipelinesDir],
      warnings,
    };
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

    if (manifest.extraInputs !== undefined) {
      if (!Array.isArray(manifest.extraInputs)) {
        fail(slugDir, "manifest.extraInputs must be an array when present.");
      } else {
        const seenExtra = new Set();
        for (const inp of manifest.extraInputs) {
          if (!inp || typeof inp !== "object" || !inp.key || !inp.label) {
            fail(slugDir, "extraInputs entry missing key/label: " + JSON.stringify(inp));
            continue;
          }
          if (!/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(inp.key) || inp.key === "input" || inp.key === "output") {
            fail(slugDir, "Invalid extraInputs key: " + inp.key);
          }
          if (seenExtra.has(inp.key)) fail(slugDir, "Duplicate extraInputs key: " + inp.key);
          seenExtra.add(inp.key);
          if (inp.kind && !VALID_CATEGORIES.has(inp.kind)) {
            fail(slugDir, "Invalid extraInputs kind: " + inp.kind);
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
    // Validated purely via static AST analysis — NEVER dynamically imported or executed.
    const localCustomKernels = new Set();
    if (fs.existsSync(kernelsPath)) {
      const src = fs.readFileSync(kernelsPath, "utf8");
      const res = validateKernelSource(src, slugDir);
      for (const msg of res.errors) {
        fail(slugDir, msg);
      }
      for (const kname of res.kernelNames) {
        if (globalCustomKernels.has(kname)) {
          fail(
            slugDir,
            "Custom JS kernel " +
              kname +
              " conflicts with pipelines/" +
              globalCustomKernels.get(kname) +
              "/kernels.mjs."
          );
          continue;
        }
        localCustomKernels.add(kname);
        globalCustomKernels.set(kname, slugDir);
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
        fail(slugDir, "graph.yaml must not declare top-level name: (not a valid LamFlow GraphConfig field).");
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
      if (manifest.category === "video") {
        const hydrated = hydrateAvGraphTemplate(yamlText, manifest.defaults || {}, manifest.defaults || {});
        const split = splitAvGraphYaml(hydrated);
        if (!split.ok) {
          fail(slugDir, "Browser video graph.yaml cannot be split for #avStage: " + split.error);
        }
      }
    }
  }

  return {
    pipelineCount: entries.length,
    customKernelCount: globalCustomKernels.size,
    errors,
    warnings,
  };
}

function parseCliPipelinesDir(argv) {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--pipelines-dir" && argv[i + 1]) {
      return path.resolve(argv[i + 1]);
    }
  }
  return defaultPipelinesDir;
}

const isEntrypoint =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isEntrypoint) {
  const dir = parseCliPipelinesDir(process.argv.slice(2));
  const result = validatePipelinesDir(dir);
  console.log(
    "[validate-pipelines] Checked " +
      result.pipelineCount +
      " pipelines in " +
      (path.relative(rootDir, dir) || ".") +
      " (" +
      result.customKernelCount +
      " custom JS kernel(s); static AST mode)"
  );
  for (const w of result.warnings) console.warn("  WARN ", w);
  if (result.errors.length > 0) {
    for (const e of result.errors) console.error("  ERROR", e);
    console.error("\nValidation failed with " + result.errors.length + " error(s).");
    process.exit(1);
  }
  console.log("OK: All pipelines passed schema, DAG integrity, placeholder binding, and static AST kernel validation.");
}
