import { getLang } from "./i18n.js";

const STORAGE_ENDPOINT_KEY = "lmflow_studio_engine_endpoint";
const STORAGE_TOKEN_KEY = "lmflow_studio_engine_token";
export const DEFAULT_REMOTE_ENDPOINT = "http://127.0.0.1:8787";

const listeners = new Set();

const engineState = {
  status: "disconnected", // disconnected | connecting | connected | error
  endpoint: loadStoredEndpoint(),
  token: loadStoredToken(),
  health: null,
  capabilities: null,
  error: null,
};

function loadStoredEndpoint() {
  try {
    return localStorage.getItem(STORAGE_ENDPOINT_KEY) || DEFAULT_REMOTE_ENDPOINT;
  } catch {
    return DEFAULT_REMOTE_ENDPOINT;
  }
}

function loadStoredToken() {
  try {
    return sessionStorage.getItem(STORAGE_TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

function saveConnectionPrefs(endpoint, token) {
  try {
    localStorage.setItem(STORAGE_ENDPOINT_KEY, endpoint);
    if (token) sessionStorage.setItem(STORAGE_TOKEN_KEY, token);
    else sessionStorage.removeItem(STORAGE_TOKEN_KEY);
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

export function getRemoteEngineState() {
  return {
    ...engineState,
    kernels: engineState.capabilities?.kernels || [],
    tools: engineState.capabilities?.tools || {},
  };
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
      ? "Cannot reach local engine: ensure `lmflow studio` is running in your terminal and allow the browser Local Network Access prompt."
      : "无法连接到本机引擎：请确认已在终端运行 lmflow studio；若浏览器弹出「访问本地网络设备」提示请点击允许（Chrome 可在地址栏左侧权限设置中开启）";
  }
  return en
    ? "Cannot reach engine endpoint. Ensure `lmflow studio` is running or check URL / firewall settings."
    : "无法连接到引擎地址，请确认已在终端运行 lmflow studio，或检查地址/防火墙设置";
}

async function fetchJson(url, opts = {}) {
  let resp;
  try {
    resp = await fetch(url, opts);
  } catch (err) {
    throw new Error(await diagnoseNetworkError(url));
  }

  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }

  if (!resp.ok) {
    if (resp.status === 401) {
      throw new Error("访问令牌校验失败（401），请核对终端显示的 Token");
    }
    if (resp.status === 403) {
      throw new Error(
        data?.error || "当前站点域名未获授权（403），启动时请加 --allow-origin"
      );
    }
    throw new Error(data?.error || "引擎返回错误（HTTP " + resp.status + "）");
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
    const health = await fetchJson(endpoint + "/v1/health", {
      method: "GET",
      mode: "cors",
    });
    if (!health?.ok || health.service !== "lmflow-studio") {
      throw new Error("目标地址不是有效的 LMFlow Studio 引擎服务");
    }
    if (health.auth_required && !token) {
      throw new Error("该引擎已开启令牌校验，请填入终端打印的 Token");
    }

    const caps = await fetchJson(endpoint + "/v1/capabilities", {
      method: "GET",
      mode: "cors",
      headers: token ? { Authorization: "Bearer " + token } : {},
    });

    engineState.health = health;
    engineState.capabilities = caps;
    engineState.status = "connected";
    engineState.error = null;
    saveConnectionPrefs(endpoint, token);
    emit();
    return caps;
  } catch (err) {
    engineState.health = null;
    engineState.capabilities = null;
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
  engineState.error = null;
  engineState.token = "";
  saveConnectionPrefs(engineState.endpoint, "");
  emit();
}

export function parsePairingFromLocation() {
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
    return Promise.reject(new Error("尚未连接本机或远程 LMFlow 引擎"));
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

    xhr.onerror = () => reject(new Error("上传中断：与 LMFlow 引擎的连接已断开"));
    xhr.onabort = () => reject(new Error("文件上传已取消"));
    xhr.send(file);
  });
}

export async function submitRemoteJob({
  pipeline,
  yaml,
  params = {},
  uploadId = null,
  outputName = "output.mp4",
}) {
  if (engineState.status !== "connected") {
    throw new Error("尚未连接本机或远程 LMFlow 引擎");
  }
  return fetchJson(buildRemoteUrl("/v1/jobs"), {
    method: "POST",
    mode: "cors",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      pipeline,
      yaml,
      params,
      upload_id: uploadId,
      output_name: outputName,
      trace: true,
      diag_dot: true,
    }),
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

export async function cancelRemoteJob(jobId) {
  return fetchJson(buildRemoteUrl("/v1/jobs/" + encodeURIComponent(jobId)), {
    method: "DELETE",
    mode: "cors",
    headers: authHeaders(),
  });
}

export async function checkRemoteConfig(yaml, params = {}) {
  return fetchJson(buildRemoteUrl("/v1/check-config"), {
    method: "POST",
    mode: "cors",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ yaml, params }),
  });
}

export function watchRemoteJob(jobId, handlers = {}) {
  const url = buildRemoteUrl(
    "/v1/jobs/" + encodeURIComponent(jobId) + "/events",
    {},
    true
  );
  let closed = false;
  let settled = false;
  let es = null;

  const finish = (type, payload) => {
    if (settled) return;
    settled = true;
    close();
    if (type === "done") handlers.onDone?.(payload);
    else if (type === "cancelled") handlers.onCancelled?.(payload);
    else handlers.onError?.(payload);
  };

  const close = () => {
    if (closed) return;
    closed = true;
    if (es) {
      es.close();
      es = null;
    }
  };

  const parseData = (ev) => {
    try {
      return JSON.parse(ev.data);
    } catch {
      return { message: ev.data };
    }
  };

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
      // EventSource connection dropped: verify final state once via REST
      close();
      fetchRemoteJob(jobId)
        .then((snap) => {
          if (snap.status === "completed") finish("done", snap);
          else if (snap.status === "cancelled") finish("cancelled", snap);
          else if (snap.status === "failed") finish("error", snap);
          else finish("error", { message: "与引擎的实时事件流已断开" });
        })
        .catch((err) => {
          finish("error", { message: err?.message || "无法获取任务状态" });
        });
    });
  } catch (err) {
    finish("error", { message: err?.message || "无法建立实时任务流" });
  }

  return { close };
}
