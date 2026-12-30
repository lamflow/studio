import { getLang } from "./i18n.js";

const STORAGE_ENDPOINT_KEY = "lamflow_studio_engine_endpoint";
const STORAGE_TOKEN_KEY = "lamflow_studio_engine_token";
export const DEFAULT_REMOTE_ENDPOINT = "http://127.0.0.1:8787";

export const STUDIO_CLIENT_PROTOCOL_MAJOR = 1;
export const STUDIO_CLIENT_PROTOCOL_SEMVER = "1.2.0";

const listeners = new Set();

const engineState = {
  status: "disconnected", // disconnected | connecting | connected | error
  endpoint: loadStoredEndpoint(),
  token: loadStoredToken(),
  health: null,
  capabilities: null,
  negotiation: null,
  error: null,
};

function loadStoredEndpoint() {
  try {
    if (typeof localStorage === "undefined") return DEFAULT_REMOTE_ENDPOINT;
    return localStorage.getItem(STORAGE_ENDPOINT_KEY) || DEFAULT_REMOTE_ENDPOINT;
  } catch {
    return DEFAULT_REMOTE_ENDPOINT;
  }
}

function loadStoredToken() {
  try {
    if (typeof sessionStorage === "undefined") return "";
    return sessionStorage.getItem(STORAGE_TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

function saveConnectionPrefs(endpoint, token) {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(STORAGE_ENDPOINT_KEY, endpoint);
    }
    if (typeof sessionStorage !== "undefined") {
      if (token) sessionStorage.setItem(STORAGE_TOKEN_KEY, token);
      else sessionStorage.removeItem(STORAGE_TOKEN_KEY);
    }
  } catch {
    // ignore private mode storage restrictions
  }
}

function emit() {
  const snapshot = getRemoteEngineState();
  for (const fn of listeners) {
    try {
      fn(snapshot);
    } catch (err) {
      console.error("[remote-engine] listener error:", err);
    }
  }
}

export function normalizeEndpoint(raw) {
  let s = String(raw || "").trim();
  if (!s) s = DEFAULT_REMOTE_ENDPOINT;
  if (!/^https?:\/\//i.test(s)) s = "http://" + s;
  return s.replace(/\/+$/, "");
}

/**
 * Pure protocol negotiation between Studio Web (protocol v1.1.0, major 1)
 * and `lamflow studio` companion runtime (/v1/health + /v1/capabilities).
 * Backward compatible with v1.0 servers that omit `protocol_semver` and range fields.
 */
export function negotiateProtocol(health, caps = null, lang = null) {
  const en = (lang ?? getLang()) === "en";
  if (!health?.ok || health.service !== "lamflow-studio") {
    return {
      ok: false,
      error: en
        ? "Target URL is not a valid lamflow studio runtime service"
        : "目标地址不是有效的 LamFlow Studio 引擎服务",
    };
  }

  const rawMajor = Number(caps?.protocol_version ?? health.protocol_version ?? 1);
  const minMajor = Number(
    caps?.min_protocol_version ?? health.min_protocol_version ?? (Number.isFinite(rawMajor) ? rawMajor : 1)
  );
  const maxMajor = Number(
    caps?.max_protocol_version ?? health.max_protocol_version ?? (Number.isFinite(rawMajor) ? rawMajor : 1)
  );

  if (
    !Number.isFinite(minMajor) ||
    !Number.isFinite(maxMajor) ||
    STUDIO_CLIENT_PROTOCOL_MAJOR < minMajor ||
    STUDIO_CLIENT_PROTOCOL_MAJOR > maxMajor
  ) {
    return {
      ok: false,
      error: en
        ? `Incompatible companion protocol: runtime supports v${minMajor}..v${maxMajor}, Studio requires v${STUDIO_CLIENT_PROTOCOL_MAJOR}. Please upgrade lamflow CLI or refresh Studio.`
        : `协议版本不兼容：本机引擎支持 v${minMajor}..v${maxMajor}，当前 Studio 需要 v${STUDIO_CLIENT_PROTOCOL_MAJOR}，请升级 lamflow CLI 或刷新页面。`,
    };
  }

  const protocolSemver = String(caps?.protocol_semver || health.protocol_semver || "1.0.0");
  const legacyV1 = !caps?.protocol_semver && !health.protocol_semver;
  const rawFeatures = Array.isArray(caps?.protocol_features)
    ? caps.protocol_features
    : Array.isArray(health.protocol_features)
    ? health.protocol_features
    : legacyV1
    ? ["check_config", "sse_events", "job_trace", "job_diag_dot", "range_download"]
    : [];
  const protocolFeatures = [...new Set(rawFeatures.map((f) => String(f)))];
  const hostFeatures = Array.isArray(caps?.host_features)
    ? caps.host_features.map((f) => String(f))
    : [];

  return {
    ok: true,
    clientProtocol: STUDIO_CLIENT_PROTOCOL_SEMVER,
    protocolMajor: STUDIO_CLIENT_PROTOCOL_MAJOR,
    minProtocolVersion: minMajor,
    maxProtocolVersion: maxMajor,
    protocolSemver,
    legacyV1,
    coreAbiVersion: caps?.core_abi_version ?? health.core_abi_version ?? null,
    pluginAbiVersion: caps?.plugin_abi_version ?? health.plugin_abi_version ?? null,
    hostFeatures,
    protocolFeatures,
    sandbox: caps?.sandbox || health.sandbox || { allow_host_paths: false },
  };
}

export function getRemoteEngineState() {
  return {
    ...engineState,
    kernels: engineState.capabilities?.kernels || [],
    plugins: engineState.capabilities?.plugins || [],
    tools: engineState.capabilities?.tools || {},
    negotiation: engineState.negotiation,
  };
}

export function hasRemoteFeature(featureName) {
  const feats = engineState.negotiation?.protocolFeatures;
  return Array.isArray(feats) && feats.includes(featureName);
}

export function subscribeRemoteEngine(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function authHeaders(extra = {}) {
  const headers = { ...extra };
  if (engineState.token) {
    headers["Authorization"] = "Bearer " + engineState.token;
  }
  // Only send custom protocol header when server advertises v1.1+ CORS support
  if (engineState.negotiation && !engineState.negotiation.legacyV1) {
    headers["X-LamFlow-Client-Protocol"] = STUDIO_CLIENT_PROTOCOL_SEMVER;
  }
  return headers;
}

export function buildRemoteUrl(path, queryParams = {}, includeToken = false) {
  const base = normalizeEndpoint(engineState.endpoint);
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(queryParams || {})) {
    if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
  }
  if (includeToken && engineState.token) {
    qs.set("token", engineState.token);
  }
  const suffix = qs.toString() ? "?" + qs.toString() : "";
  return base + path + suffix;
}

export function buildRemoteOutputUrl(jobId, { download = false } = {}) {
  return buildRemoteUrl(
    "/v1/jobs/" + encodeURIComponent(jobId) + "/output",
    download ? { download: "1" } : {},
    true
  );
}

function isPrivateOrLoopbackUrl(rawUrl) {
  try {
    const parsed = new URL(rawUrl);
    const host = parsed.hostname.replace(/^\[|\]$/g, "").toLowerCase();
    if (host === "localhost" || host === "::1" || host.endsWith(".local")) return true;
    if (/^127\.\d+\.\d+\.\d+$/.test(host)) return true;
    if (/^10\.\d+\.\d+\.\d+$/.test(host)) return true;
    if (/^192\.168\.\d+\.\d+$/.test(host)) return true;
    const m172 = host.match(/^172\.(\d+)\.\d+\.\d+$/);
    if (m172 && Number(m172[1]) >= 16 && Number(m172[1]) <= 31) return true;
    return false;
  } catch {
    return false;
  }
}

export async function queryLocalNetworkPermissionState() {
  if (typeof navigator === "undefined" || !navigator.permissions?.query) return null;
  const names = ["local-network-access", "loopback-network", "local-network"];
  let fallbackState = null;
  for (const name of names) {
    try {
      const res = await navigator.permissions.query({ name });
      if (res?.state === "denied") return "denied";
      if (res?.state === "granted") fallbackState = "granted";
      else if (!fallbackState && res?.state) fallbackState = res.state;
    } catch {
      // Browser does not support this permission descriptor
    }
  }
  return fallbackState;
}

async function diagnoseNetworkError(url) {
  const en = getLang() === "en";
  const isHttpsPage =
    typeof window !== "undefined" && window.location?.protocol === "https:";
  if (isHttpsPage && isPrivateOrLoopbackUrl(url)) {
    const perm = await queryLocalNetworkPermissionState();
    if (perm === "denied") {
      return en
        ? "Browser blocked Local Network Access: click the site settings icon beside the URL bar, allow Local Network Access, then reconnect."
        : "浏览器已拦截本地网络访问权限：请点击地址栏左侧的「网站设置 / 权限」图标，允许「本地网络访问 (Local Network Access)」后重新点击连接";
    }
    return en
      ? "Cannot reach local engine: ensure `lamflow studio` is running in your terminal and allow the browser Local Network Access prompt."
      : "无法连接到本机引擎：请确认已在终端运行 lamflow studio；若浏览器弹出「访问本地网络设备」提示请点击允许（Chrome 可在地址栏左侧权限设置中开启）";
  }
  return en
    ? "Cannot reach engine endpoint. Ensure `lamflow studio` is running or check URL / firewall settings."
    : "无法连接到引擎地址，请确认已在终端运行 lamflow studio，或检查地址/防火墙设置";
}

async function fetchJson(url, opts = {}) {
  let resp;
  try {
    resp = await fetch(url, opts);
  } catch {
    throw new Error(await diagnoseNetworkError(url));
  }

  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }

  if (!resp.ok) {
    const en = getLang() === "en";
    if (resp.status === 401) {
      throw new Error(
        en
          ? "Access token rejected (401). Please verify the token printed in your terminal."
          : "访问令牌校验失败（401），请核对终端显示的 Token"
      );
    }
    if (resp.status === 403) {
      throw new Error(
        data?.error ||
          (en
            ? "Origin not authorized (403). Restart with --allow-origin."
            : "当前站点域名未获授权（403），启动时请加 --allow-origin")
      );
    }
    throw new Error(data?.error || (en ? "Engine error (HTTP " + resp.status + ")" : "引擎返回错误（HTTP " + resp.status + "）"));
  }
  return data;
}

export async function connectRemoteEngine(endpointInput, tokenInput, { silent = false } = {}) {
  const endpoint = normalizeEndpoint(endpointInput ?? engineState.endpoint);
  const token = String(tokenInput ?? engineState.token ?? "").trim();

  engineState.endpoint = endpoint;
  engineState.token = token;
  engineState.status = "connecting";
  engineState.error = null;
  emit();

  try {
    // Keep /v1/health a CORS simple request (no custom headers) so v1.0 & v1.1 servers both respond cleanly
    const health = await fetchJson(endpoint + "/v1/health", {
      method: "GET",
      mode: "cors",
    });

    const preNeg = negotiateProtocol(health, null);
    if (!preNeg.ok) {
      throw new Error(preNeg.error);
    }
    if (health.auth_required && !token) {
      const en = getLang() === "en";
      throw new Error(
        en
          ? "This runtime requires an access token. Enter the token printed by lamflow studio."
          : "该引擎已开启令牌校验，请填入终端打印的 Token"
      );
    }

    const capHeaders = token ? { Authorization: "Bearer " + token } : {};
    if (!preNeg.legacyV1) {
      capHeaders["X-LamFlow-Client-Protocol"] = STUDIO_CLIENT_PROTOCOL_SEMVER;
    }

    const caps = await fetchJson(endpoint + "/v1/capabilities", {
      method: "GET",
      mode: "cors",
      headers: capHeaders,
    });

    const negotiation = negotiateProtocol(health, caps);
    if (!negotiation.ok) {
      throw new Error(negotiation.error);
    }

    engineState.health = health;
    engineState.capabilities = caps;
    engineState.negotiation = negotiation;
    engineState.status = "connected";
    engineState.error = null;
    saveConnectionPrefs(endpoint, token);
    emit();
    return caps;
  } catch (err) {
    engineState.health = null;
    engineState.capabilities = null;
    engineState.negotiation = null;
    engineState.status = silent ? "disconnected" : "error";
    engineState.error = silent ? null : err?.message || String(err);
    emit();
    if (!silent) throw err;
    return null;
  }
}

export function disconnectRemoteEngine() {
  engineState.status = "disconnected";
  engineState.health = null;
  engineState.capabilities = null;
  engineState.negotiation = null;
  engineState.error = null;
  engineState.token = "";
  saveConnectionPrefs(engineState.endpoint, "");
  emit();
}

export function parsePairingFromLocation() {
  if (typeof window === "undefined") return null;
  const hash = (window.location.hash || "").replace(/^#/, "");
  if (!hash || (!hash.includes("engine=") && !hash.includes("token="))) {
    return null;
  }
  const params = new URLSearchParams(hash);
  const engine = params.get("engine");
  const token = params.get("token");
  if (!engine && !token) return null;

  // Immediately strip sensitive pairing token from URL bar
  try {
    const cleanUrl = window.location.pathname + window.location.search;
    window.history.replaceState(window.history.state, "", cleanUrl);
  } catch {
    // ignore history errors
  }
  return {
    endpoint: engine ? normalizeEndpoint(engine) : engineState.endpoint,
    token: token || "",
  };
}

export async function bootstrapRemoteEngineFromHash() {
  const paired = parsePairingFromLocation();
  if (paired) {
    try {
      const caps = await connectRemoteEngine(paired.endpoint, paired.token);
      return { paired: true, connected: Boolean(caps) };
    } catch (err) {
      return { paired: true, connected: false, error: err?.message || String(err) };
    }
  }

  // Silent reconnect if user already paired in this browser tab session
  if (engineState.token && engineState.endpoint) {
    const caps = await connectRemoteEngine(engineState.endpoint, engineState.token, {
      silent: true,
    });
    return { paired: false, connected: Boolean(caps) };
  }
  return { paired: false, connected: false };
}

export function uploadFileToRemoteEngine(file, onProgress) {
  if (engineState.status !== "connected") {
    return Promise.reject(new Error("尚未连接本机或远程 LamFlow 引擎"));
  }
  if (typeof XMLHttpRequest === "undefined") {
    return (async () => {
      const data = await fetchJson(buildRemoteUrl("/v1/uploads"), {
        method: "POST",
        mode: "cors",
        headers: authHeaders({
          "X-File-Name": encodeURIComponent(file.name || "input.bin"),
          "Content-Type": file.type || "application/octet-stream",
        }),
        body: file,
      });
      if (typeof onProgress === "function") {
        onProgress({ loaded: file.size || 0, total: file.size || 0, percent: 100 });
      }
      return data;
    })();
  }
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", buildRemoteUrl("/v1/uploads"), true);
    if (engineState.token) {
      xhr.setRequestHeader("Authorization", "Bearer " + engineState.token);
    }
    xhr.setRequestHeader("X-File-Name", encodeURIComponent(file.name || "input.bin"));
    xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");

    xhr.upload.onprogress = (ev) => {
      if (typeof onProgress === "function" && ev.lengthComputable && ev.total > 0) {
        onProgress({
          loaded: ev.loaded,
          total: ev.total,
          percent: Math.round((ev.loaded / ev.total) * 100),
        });
      }
    };

    xhr.onload = () => {
      let data = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        data = null;
      }
      if (xhr.status >= 200 && xhr.status < 300 && data?.ok) {
        resolve(data);
      } else {
        reject(new Error(data?.error || "文件上传失败（HTTP " + xhr.status + "）"));
      }
    };

    xhr.onerror = () => reject(new Error("上传中断：与 LamFlow 引擎的连接已断开"));
    xhr.onabort = () => reject(new Error("文件上传已取消"));
    xhr.send(file);
  });
}

export async function deleteRemoteUpload(uploadId) {
  if (!hasRemoteFeature("upload_delete")) {
    return { ok: false, skipped: true };
  }
  return fetchJson(buildRemoteUrl("/v1/uploads/" + encodeURIComponent(uploadId)), {
    method: "DELETE",
    mode: "cors",
    headers: authHeaders(),
  });
}

export async function fetchRemoteKernels({ contracts = true } = {}) {
  if (!hasRemoteFeature("kernel_contracts")) {
    return {
      ok: true,
      contracts_included: false,
      kernels: engineState.capabilities?.kernels || [],
    };
  }
  return fetchJson(
    buildRemoteUrl("/v1/kernels", { contracts: contracts ? "1" : "0" }),
    {
      method: "GET",
      mode: "cors",
      headers: authHeaders(),
    }
  );
}

export async function fetchRemotePlugins() {
  if (!hasRemoteFeature("plugins")) {
    return { ok: true, plugins: engineState.capabilities?.plugins || [] };
  }
  return fetchJson(buildRemoteUrl("/v1/plugins"), {
    method: "GET",
    mode: "cors",
    headers: authHeaders(),
  });
}

export async function fetchRemoteJobs() {
  if (engineState.status !== "connected") {
    return { ok: false, jobs: [] };
  }
  return fetchJson(buildRemoteUrl("/v1/jobs"), {
    method: "GET",
    mode: "cors",
    headers: authHeaders(),
  });
}

export async function submitRemoteJob({
  pipeline,
  yaml,
  params = {},
  uploadId = null,
  uploads = null,
  outputName = "output.mp4",
}) {
  if (engineState.status !== "connected") {
    throw new Error("尚未连接本机或远程 LamFlow 引擎");
  }
  const payload = {
    pipeline,
    yaml,
    params,
    upload_id: uploadId ?? uploads?.input ?? null,
    output_name: outputName,
    trace: true,
    diag_dot: true,
  };
  if (uploads && typeof uploads === "object" && Object.keys(uploads).length > 0) {
    payload.uploads = uploads;
  }
  return fetchJson(buildRemoteUrl("/v1/jobs"), {
    method: "POST",
    mode: "cors",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
}

export async function fetchRemoteJob(jobId) {
  return fetchJson(buildRemoteUrl("/v1/jobs/" + encodeURIComponent(jobId)), {
    method: "GET",
    mode: "cors",
    headers: authHeaders(),
  });
}

export async function fetchRemoteJobTrace(jobId) {
  return fetchJson(
    buildRemoteUrl("/v1/jobs/" + encodeURIComponent(jobId) + "/trace"),
    {
      method: "GET",
      mode: "cors",
      headers: authHeaders(),
    }
  );
}

export async function fetchRemoteJobDiagDot(jobId) {
  const resp = await fetch(
    buildRemoteUrl("/v1/jobs/" + encodeURIComponent(jobId) + "/diag-dot"),
    {
      method: "GET",
      mode: "cors",
      headers: authHeaders(),
    }
  );
  if (!resp.ok) throw new Error("Failed to fetch diag-dot (HTTP " + resp.status + ")");
  return resp.text();
}

export async function fetchRemoteJobMetrics(jobId) {
  const resp = await fetch(
    buildRemoteUrl("/v1/jobs/" + encodeURIComponent(jobId) + "/metrics"),
    {
      method: "GET",
      mode: "cors",
      headers: authHeaders(),
    }
  );
  if (!resp.ok) throw new Error("Failed to fetch job metrics (HTTP " + resp.status + ")");
  return resp.text();
}

export async function fetchRemoteJobYaml(jobId) {
  const resp = await fetch(
    buildRemoteUrl("/v1/jobs/" + encodeURIComponent(jobId) + "/yaml"),
    {
      method: "GET",
      mode: "cors",
      headers: authHeaders(),
    }
  );
  if (!resp.ok) throw new Error("Failed to fetch job yaml (HTTP " + resp.status + ")");
  return resp.text();
}

export async function cancelRemoteJob(jobId) {
  return fetchJson(buildRemoteUrl("/v1/jobs/" + encodeURIComponent(jobId)), {
    method: "DELETE",
    mode: "cors",
    headers: authHeaders(),
  });
}

export async function checkRemoteConfig(yaml, params = {}, { includeDot = false } = {}) {
  const payload = { yaml, params };
  if (includeDot && hasRemoteFeature("check_config_dot")) {
    payload.include_dot = true;
  }
  const resp = await fetch(buildRemoteUrl("/v1/check-config"), {
    method: "POST",
    mode: "cors",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (resp.ok || (resp.status === 422 && data && typeof data === "object")) {
    return data;
  }
  const en = getLang() === "en";
  if (resp.status === 401) {
    throw new Error(en ? "Token invalid or expired (HTTP 401)" : "Token 无效或已过期（HTTP 401）");
  }
  throw new Error(
    data?.error || (en ? "Engine error (HTTP " + resp.status + ")" : "引擎返回错误（HTTP " + resp.status + "）")
  );
}

export function watchRemoteJob(jobId, handlers = {}) {
  let closed = false;
  let settled = false;
  let es = null;
  let lastEventId = 0;
  let resumeAttempts = 0;
  const maxResumeAttempts = 3;

  const closeStream = () => {
    if (es) {
      es.close();
      es = null;
    }
  };

  const close = () => {
    if (closed) return;
    closed = true;
    closeStream();
  };

  const finish = (type, payload) => {
    if (settled) return;
    settled = true;
    close();
    if (type === "done") handlers.onDone?.(payload);
    else if (type === "cancelled") handlers.onCancelled?.(payload);
    else handlers.onError?.(payload);
  };

  const parseData = (ev) => {
    const eid = Number(ev?.lastEventId);
    if (Number.isFinite(eid) && eid > lastEventId) {
      lastEventId = eid;
    }
    try {
      return JSON.parse(ev.data);
    } catch {
      return { message: ev.data };
    }
  };

  const openStream = () => {
    if (closed || settled) return;
    const query =
      lastEventId > 0 && hasRemoteFeature("sse_last_event_id")
        ? { after_event_id: String(lastEventId) }
        : {};
    const url = buildRemoteUrl(
      "/v1/jobs/" + encodeURIComponent(jobId) + "/events",
      query,
      true
    );

    try {
      es = new EventSource(url);
      es.addEventListener("status", (ev) => handlers.onStatus?.(parseData(ev)));
      es.addEventListener("progress", (ev) => handlers.onProgress?.(parseData(ev)));
      es.addEventListener("log", (ev) => handlers.onLog?.(parseData(ev)));
      es.addEventListener("done", (ev) => finish("done", parseData(ev)));
      es.addEventListener("cancelled", (ev) => finish("cancelled", parseData(ev)));
      es.addEventListener("error", (ev) => {
        if (ev.data) {
          finish("error", parseData(ev));
          return;
        }
        if (settled || closed) return;
        closeStream();
        fetchRemoteJob(jobId)
          .then((snap) => {
            if (settled || closed) return;
            if (snap.status === "completed") finish("done", snap);
            else if (snap.status === "cancelled") finish("cancelled", snap);
            else if (snap.status === "failed") finish("error", snap);
            else if (
              hasRemoteFeature("sse_last_event_id") &&
              resumeAttempts < maxResumeAttempts
            ) {
              resumeAttempts += 1;
              setTimeout(openStream, 350 * resumeAttempts);
            } else {
              finish("error", { message: "与引擎的实时事件流已断开" });
            }
          })
          .catch((err) => {
            finish("error", { message: err?.message || "无法获取任务状态" });
          });
      });
    } catch (err) {
      finish("error", { message: err?.message || "无法建立实时任务流" });
    }
  };

  openStream();
  return { close };
}

/* ==========================================================
   PURE RUNTIME INSPECTION, CONTRACT & TELEMETRY HELPERS
   ========================================================== */

/**
 * Extract unique kernel names referenced in a LamFlow Graph YAML document.
 */
export function extractYamlKernelNames(yamlText) {
  const names = new Set();
  for (const rawLine of String(yamlText || "").split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, "");
    const m = line.match(/^\s*(?:-\s*)?kernel\s*:\s*["']?([A-Za-z0-9_.:/-]+)["']?\s*$/);
    if (m && m[1]) {
      names.add(m[1]);
    }
  }
  return [...names];
}

/**
 * Format a compact human-readable port contract summary from /v1/capabilities kernel entry.
 */
export function formatKernelContractSummary(kernel) {
  if (!kernel || typeof kernel !== "object") return "";
  const c = kernel.contract;
  if (!c || typeof c !== "object") return "";
  if (c.status !== "declared") return c.status || "";
  const fmtPorts = (ports) => {
    if (!Array.isArray(ports) || ports.length === 0) return "∅";
    return ports
      .map((p) => {
        const name = p?.name || "?";
        const ty = p?.type_name ? `:${p.type_name}` : "";
        return `${name}${ty}`;
      })
      .join(", ");
  };
  return `in[${fmtPorts(c.inputs)}] → out[${fmtPorts(c.outputs)}]`;
}

/**
 * Build a ready-to-insert YAML node snippet from a native runtime kernel & its static contract.
 */
export function buildNativeKernelSnippet(kernel) {
  const name = typeof kernel === "string" ? kernel : kernel?.name || "Node";
  const nodeId = name
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .toLowerCase()
    .replace(/[^a-z0-9_]/g, "_");
  const contract = typeof kernel === "object" ? kernel?.contract : null;
  const inputs =
    contract?.status === "declared" && Array.isArray(contract.inputs) && contract.inputs.length > 0
      ? contract.inputs.map((p) => p.name || "in")
      : ["in"];
  const outputs =
    contract?.status === "declared" && Array.isArray(contract.outputs) && contract.outputs.length > 0
      ? contract.outputs.map((p) => p.name || "out")
      : ["out"];
  return [
    `  - name: ${nodeId}`,
    `    kernel: ${name}`,
    `    input_ports: [${inputs.join(", ")}]`,
    `    output_ports: [${outputs.join(", ")}]`,
  ].join("\n");
}

/**
 * Compare required kernels in a pipeline YAML against a connected runtime's capabilities.
 */
export function checkPipelineRuntimeReadiness(yamlText, capabilities) {
  const required = extractYamlKernelNames(yamlText);
  const kernelMap = new Map();
  for (const k of capabilities?.kernels || []) {
    const kName = typeof k === "string" ? k : k?.name;
    if (kName) kernelMap.set(kName, typeof k === "string" ? { name: k } : k);
  }
  const available = [];
  const missing = [];
  const matchedKernels = [];
  for (const req of required) {
    if (kernelMap.has(req)) {
      available.push(req);
      matchedKernels.push(kernelMap.get(req));
    } else {
      missing.push(req);
    }
  }
  const incompatiblePlugins = (capabilities?.plugins || []).filter((p) => p && p.compatible === false);
  return {
    ready: missing.length === 0,
    totalRequired: required.length,
    available,
    missing,
    matchedKernels,
    incompatiblePlugins,
  };
}

/**
 * Aggregate per-node execution durations (ms) from LamFlow Chrome Trace Event JSON.
 */
export function extractNodeTimingsFromTrace(traceJson) {
  const events = Array.isArray(traceJson)
    ? traceJson
    : Array.isArray(traceJson?.traceEvents)
    ? traceJson.traceEvents
    : [];
  const timings = {};
  let spanCount = 0;
  let minTs = Infinity;
  let maxEnd = -Infinity;

  for (const ev of events) {
    if (!ev || ev.ph !== "X" || typeof ev.dur !== "number") continue;
    const name = String(ev.args?.node || ev.name || "").trim();
    if (!name) continue;
    const ms = Math.max(0, ev.dur / 1000);
    timings[name] = (timings[name] || 0) + ms;
    spanCount += 1;
    if (typeof ev.ts === "number") {
      if (ev.ts < minTs) minTs = ev.ts;
      if (ev.ts + ev.dur > maxEnd) maxEnd = ev.ts + ev.dur;
    }
  }
  const wallMs =
    Number.isFinite(minTs) && Number.isFinite(maxEnd) && maxEnd >= minTs
      ? (maxEnd - minTs) / 1000
      : Object.values(timings).reduce((a, b) => a + b, 0);

  return { timings, spanCount, wallMs };
}
