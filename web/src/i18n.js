const STORAGE_LANG_KEY = "lmflow_studio_lang";
const listeners = new Set();

function detectInitialLang() {
  try {
    const qs = new URLSearchParams(window.location.search).get("lang");
    if (qs === "en" || qs === "zh") return qs;
  } catch {
    // ignore
  }
  try {
    const saved = localStorage.getItem(STORAGE_LANG_KEY);
    if (saved === "en" || saved === "zh") return saved;
  } catch {
    // ignore
  }
  try {
    const nav = (navigator.language || navigator.userLanguage || "").toLowerCase();
    if (nav.startsWith("zh")) return "zh";
    if (nav) return "en";
  } catch {
    // ignore
  }
  return "zh";
}

let currentLang = typeof window !== "undefined" ? detectInitialLang() : "zh";

export function getLang() {
  return currentLang;
}

export function setLang(lang) {
  const next = lang === "en" ? "en" : "zh";
  if (next === currentLang) return currentLang;
  currentLang = next;
  try {
    localStorage.setItem(STORAGE_LANG_KEY, next);
  } catch {
    // ignore
  }
  if (typeof document !== "undefined") {
    document.documentElement.lang = next === "en" ? "en" : "zh-CN";
  }
  for (const fn of listeners) {
    try {
      fn(next);
    } catch (err) {
      console.error("[i18n] listener error:", err);
    }
  }
  return currentLang;
}

export function toggleLang() {
  return setLang(currentLang === "zh" ? "en" : "zh");
}

export function onLangChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function pick(obj, field) {
  if (!obj) return "";
  if (currentLang === "en") {
    const enVal = obj[field + "En"];
    if (enVal !== undefined && enVal !== null) return enVal;
  }
  return obj[field] ?? "";
}

const MESSAGES = {
  zh: {
    siteTitle: "LMFlow Studio — LMFlow-AI",
    brandSubtitle: "开箱即用的可视化管线工坊",
    searchPlaceholder: "搜索预设管线，例如 景深 / 超分 / 剪影 / 抠像 / 卡通 / 视频...",
    engineReadyShort: "已就绪",
    engineGpuShort: "硬件加速",
    enginePreparing: "正在准备引擎…",
    enginePreparingShort: "准备中…",
    engineLocalReady: "LMFlow-AI · 本地就绪",
    engineGpuReady: "LMFlow-AI · 硬件加速",
    engineRemoteShort: "已连引擎",
    engineRemoteConnected: "LMFlow-AI · 已连本机引擎",
    engineRemoteVersion: "LMFlow-AI · 本机引擎 v{version}",
    heroTitle: "打开一个链接，直接运行一条 LMFlow 管线",
    heroDesc:
      "内置深度景深、AI 超分、抠像、发丝剪影、实时摄像头与本机视频管线。零上传纯本地运行，每条管线都对应真实可复用的 LMFlow Graph YAML 与时间线剖析。",
    statOnlineLabel: "在线直跑管线",
    statKernelsLabel: "LMFlow 算子",
    statPrivacyVal: "0 上传",
    statPrivacyLabel: "本地隐私运行",
    catAll: "全部",
    catImage: "图像管线",
    catVideo: "视频管线",
    openPplBtn: "打开 PPL →",
    copyShort: "复制",
    copyCardTitle: "点击复制此 PPL 直达链接",
    addCardTitle: "扩展新的预制 PPL",
    addCardDescHtml:
      "在仓库新增一个 <code>pipelines/&lt;slug&gt;/</code> 目录<br />构建自动生成 <code>/studio/&lt;slug&gt;</code> 独立分享链接",
    footerNote: "全链路基于 LMFlow 图调度引擎本地运行 · 无需上传文件",
    backLabel: "全部 PPL",
    shareCleanBtn: "复制直达链接",
    shareCleanShort: "链接",
    shareParamBtn: "分享当前参数",
    shareParamShort: "分享",
    samplesLabel: "样例",
    uploadBtn: "上传图片",
    uploadShort: "上传",
    webcamBtn: "实时摄像头",
    webcamStopBtn: "关闭摄像头",
    webcamPauseBtn: "定格画面",
    webcamResumeBtn: "继续实时",
    webcamFlipBtn: "切换镜头",
    webcamLiveBadge: "LIVE",
    webcamPausedBadge: "已定格",
    webcamUnsupported: "当前浏览器不支持摄像头采集，或需要 HTTPS 安全环境",
    webcamDenied: "无法访问摄像头：{msg}",
    webcamStarted: "已开启实时摄像头流式处理",
    webcamStopped: "已关闭实时摄像头",
    webcamFrozen: "已定格当前帧，可拖动对比或导出 PNG",
    webcamDropLabel: "丢帧",
    viewCompare: "对比",
    viewResult: "结果",
    viewAlpha: "Alpha 蒙版",
    viewDepthMap: "深度热力图",
    beforeTag: "原图 · {w}×{h}",
    depthRefocusHint: "点击画面任意位置即可实时重新对焦",
    depthRefocusToast: "已对焦至深度 {depth}（{x}%, {y}%）",
    dropOverlayText: "释放图片，立即使用当前管线处理",
    modelPromptTitle: "需要加载 AI 视觉模型",
    modelPromptDesc:
      "首次使用需按需下载 {label} ({size}) 至本地缓存，完成后可离线复用，或直接拖入你的图片开始生成。",
    modelPromptBtn: "下载 {label} ({size}) 并生成",
    progressDefault: "正在运行 {name}…",
    videoEngineDisconnectedTitle: "未连接本机 / 远程 LMFlow 引擎",
    videoEngineDisconnectedSubHtml:
      "在终端运行 <code>lmflow studio --open</code> 即可自动配对，直接上传视频并实时查看进度与成品。",
    videoEngineConnectBtn: "连接引擎",
    videoEngineManageBtn: "管理连接",
    videoEngineConnectedTitle: "已连接 LMFlow 引擎 v{version}（{count} 个原生算子 · {ffTag}）",
    videoEngineConnectedSub:
      "引擎地址：{endpoint} · 选择本地视频后点击右侧“运行视频管线”即可直接处理。",
    ffmpegReady: "FFmpeg 可用",
    ffmpegMissing: "未检测到 FFmpeg",
    videoDropTitle: "拖入视频文件或点击选择（MP4 / MOV / WebM）",
    videoDropDesc: "选择视频后，点击右侧「运行视频管线」即可通过本机/远程 LMFlow 引擎直接处理并流式回放成品",
    chooseVideoBtn: "选择本地视频",
    copyStudioCmdBtn: "复制 lmflow studio --open",
    videoViewSource: "原始视频",
    videoViewResult: "处理成品",
    changeVideoBtn: "更换视频",
    cancelBtn: "取消",
    videoCliTitle: "本机 / 远程 LMFlow CLI 执行命令",
    copyBtn: "复制",
    paramsTitle: "参数调节",
    ctaVideoRunning: "正在运行视频管线…",
    ctaVideoRun: "运行视频管线",
    ctaVideoPick: "选择视频并运行",
    ctaVideoConnect: "连接本机引擎运行",
    ctaVideoDownload: "下载成品视频",
    ctaProcessing: "正在处理…",
    ctaDownloadAndRun: "下载 {label} 并生成",
    ctaRetry: "重试生成",
    ctaExportPng: "导出 PNG",
    ctaExportMask: "导出 {label} PNG",
    ctaExportLiveFrame: "抓取并导出当前帧 PNG",
    sidebarFootnote: "所有计算均在当前设备完成，不上传任何图片或摄像头画面。",
    tabDag: "算子拓扑 DAG",
    tabTimeline: "时间线剖析",
    tabYaml: "LMFlow Graph YAML",
    tabTiming: "节点耗时",
    inspectorExpand: "展开面板",
    inspectorCollapse: "收起面板",
    copyYamlBtn: "复制 YAML",
    copyCliBtn: "复制 CLI 命令",
    inspectorReadOnly: "只读预设管线 · 底层结构固定，所有页面交互仅修改参数",
    modalTitle: "LMFlow-AI 引擎与模型状态",
    modalLocalEngine: "LMFlow-AI 引擎",
    modalEngineReady: "LMFlow-AI 引擎已就绪",
    modalEnginePreparing: "正在准备本地引擎…",
    modalAccelLabel: "本地加速模式",
    modalAccelGpu: "硬件加速可用（AI 与图像算子）",
    modalAccelCpu: "本地高速模式",
    modalRemoteTitle: "本机 / 远程 LMFlow 引擎（用于视频与原生插件）",
    modalStatusConnected: "已连接",
    modalStatusConnecting: "连接中…",
    modalStatusFailed: "连接失败",
    modalStatusDisconnected: "未连接",
    modalQuickStartHtml:
      '在本机终端运行 <code id="rtStudioCmdText">lmflow studio --open</code> 即可自动配对；也可手动填入地址与令牌。',
    modalEndpointLabel: "引擎地址",
    modalTokenLabel: "访问令牌（Token）",
    modalTokenPlaceholder: "终端显示的 32 位令牌（--no-auth 时可留空）",
    modalConnectBtn: "测试并连接",
    modalReconnectBtn: "重新检测",
    modalDisconnectBtn: "断开连接",
    modalRemoteHint: "支持本机 127.0.0.1 或远程 GPU 服务器",
    modalConnectingHint: "正在握手检测引擎能力…",
    modalConnectedHint: "已连接到 {endpoint}",
    modalBuiltInKernels: "当前加载的 LMFlow 算子",
    modalKernelUnit: "{count} 个",
    modalModelCache: "AI 模型本地缓存",
    modalClearCacheBtn: "清空模型缓存",
    modalOkBtn: "知道了",
    modelCached: "已缓存",
    modelOnDemand: "按需下载",
    modelOnDemandShort: "按需",
    cacheHitMatte: " · 蒙版缓存",
    cacheHitDepth: " · 深度缓存",
    cacheHitSr: " · 超分缓存",
    timingEngine: "引擎: {label}",
    timingTotal: "总耗时: {ms} ms",
    timingSteps: "调度步数: {steps} 步",
    timingCacheHit: "缓存命中 (0 ms)",
    timingCached: "cached",
    timelineEmpty: "运行一次管线后，将在此显示每个算子的并行时间线与瓶颈占比。",
    timelineSourceLocal: "本地 LMFlow 调度时间线",
    timelineSourceNative: "本机 lmflow 原生 Trace（/v1/jobs/:id/trace）",
    timelineExportBtn: "导出 Chrome Trace (.json)",
    timelineBottleneck: "主要瓶颈: {name} ({pct}%)",
    timelineSpans: "{count} 个 Span",
    timelineThreads: "{count} 个执行轨道",
    timelineWall: "总墙钟: {ms} ms",
    timelineExported: "已导出 Chrome Trace JSON（可在 ui.perfetto.dev 打开）",
    toastCopied: "已复制到剪贴板",
    toastCopyLink: "已复制直达链接：/studio/{slug}",
    toastCopyShareLink: "已复制分享链接：/studio/{slug}",
    toastCopyParamLink: "已复制带当前参数的直达分享链接",
    toastInvalidImage: "请拖入 PNG / JPG / WebP 图片文件",
    toastNoResult: "结果尚未生成，请稍候或先加载模型",
    toastExported: "已导出 {name}",
    toastRunErr: "管线执行出错：{msg}",
    toastConnectFirst: "请先连接本机或远程 lmflow studio 引擎",
    toastPickVideoFirst: "请先选择要处理的本地视频",
    toastVideoDone: "视频处理完成，可直接播放或下载成品",
    toastVideoFail: "视频任务失败：{msg}",
    toastNeedVideoResult: "请先运行视频管线后再下载成品",
    toastStartVideoDownload: "开始下载成品视频",
    toastCopyStudioCmd: "已复制启动命令：lmflow studio --open",
    toastCopyCli: "已复制原生 lmflow CLI 命令",
    toastCopyYaml: "已复制 Graph YAML",
    toastCacheCleared: "已清空本地模型缓存",
    toastCacheClearErr: "清空缓存失败：{msg}",
    toastConnected: "已连接 LMFlow 引擎 v{version}（{count} 个算子）",
    toastConnectErr: "连接引擎失败",
    toastDisconnected: "已断开本机/远程引擎连接",
    toastAutoPaired: "已自动连接本机 LMFlow 引擎",
    toastAutoPairErr: "自动连接失败：{msg}",
    toastCancelSent: "已请求取消视频任务",
    toastCancelErr: "取消失败：{msg}",
    toastEngineInitErr: "LMFlow-AI 引擎初始化失败：{msg}",
    videoUploading: "正在上传视频：{name}…",
    videoUploadPct: "正在上传视频至引擎：{pct}%",
    videoSubmitted: "已上传完成，正在提交 LMFlow 管线任务…",
    videoRunning: "LMFlow 引擎正在执行管线…",
    videoProgressPct: "处理进度 {pct}%",
    videoDonePlay: "视频管线执行完成，已切换为成品流式回放",
    videoDoneNoFile: "管线执行完成（未检测到视频输出文件）",
    videoCancelled: "任务已取消",
    videoFailedPrefix: "执行失败：{msg}",
    videoSubmitFailedPrefix: "提交失败：{msg}",
    nativeKernelsMeta: "原生算子 {count} 个",
    builtInSample: "内置样例",
    liveCameraSource: "实时摄像头",
    langToggleTitle: "Switch to English",
    pasteBtn: "粘贴图片",
    pasteShort: "粘贴",
    pasteBtnTitle: "粘贴剪贴板图片 (Ctrl+V)",
    copyResultImgBtn: "复制结果",
    ctaExportOpen: "导出 / 拼图",
    ctaExportLiveFrame: "导出 / 拼图当前帧",
    toastPastedImage: "已从剪贴板导入图片",
    toastPasteNoImage: "剪贴板中未检测到图片，可直接截图后按 Ctrl+V 粘贴",
    toastPasteHint: "请直接按 Ctrl+V / ⌘V 粘贴剪贴板图片",
    toastCopiedImage: "已复制结果图到剪贴板 ({size})",
    toastCopyImageUnsupported: "当前浏览器不支持写入图片到剪贴板，请使用下载",
    webcamRecStart: "录制视频",
    webcamRecStop: "停止 {time}",
    toastRecStarted: "开始录制实时管线视频（最长 60 秒）",
    toastRecSaved: "已保存录制视频 {name} ({size})",
    toastRecUnsupported: "当前浏览器不支持画布视频录制",
    exportModalTitle: "导出图像与对比拼图",
    exportLayoutLabel: "导出构图",
    exportLayoutResult: "单张结果",
    exportLayoutSide: "左右对比拼图",
    exportLayoutTopBottom: "上下对比拼图",
    exportLayoutSplit: "分屏定格图",
    exportFormatLabel: "文件格式",
    exportQualityLabel: "编码质量",
    exportWatermarkLabel: "附加 LMFlow-AI 角标",
    exportWatermarkHint: "适合在社交媒体或 README 分享对比成果",
    exportCopyBtn: "复制图片到剪贴板",
    exportDownloadBtn: "下载文件",
    exportBeforeTag: "原图",
    exportAfterTag: "结果",
    bgImageUploadBtn: "+ 上传自定义背景",
    bgImagePresetCyber: "赛博霓虹",
    bgImagePresetBotanical: "林间光影",
    bgImagePresetStudio: "极简影棚",
    bgImagePresetSunset: "暖阳晚霞",
    bgImageCustomTag: "已加载自定义背景",
    toastBgLoaded: "已加载自定义背景图，正在融合…",
    embedBtn: "嵌入 / CLI",
    embedBtnTitle: "嵌入网页 (iframe) 或复制原生 lmflow CLI 脚本",
    embedModalTitle: "嵌入网页与本机 CLI 复现",
    embedTabIframe: "嵌入网页 (iframe)",
    embedTabCli: "本机 CLI 脚本",
    embedIframeDesc: "可直接粘贴到文档、博客、Notion 或项目主页，零上传运行交互式 LMFlow 管线。",
    embedHeightLabel: "高度:",
    embedHideControls: "隐藏参数栏（纯画布）",
    embedOpenPreview: "新窗口预览嵌入效果 ↗",
    embedCopyIframe: "复制 iframe 代码",
    embedCliDesc: "将当前配置（含自定义 Playground YAML）导出为本机 lmflow CLI 复现命令，支持 Chrome Trace 与诊断 DOT。",
    embedCopyCli: "复制完整 CLI 脚本",
    embedOpenFull: "在 LMFlow Studio 完整打开 ↗",
    toastCopiedEmbed: "已复制 iframe 嵌入代码",
    yamlCustomActive: "Playground 自定义模式",
    yamlEditBtn: "编辑运行 (Playground)",
    yamlViewBtn: "退出编辑",
    yamlRunBtn: "▶ 运行 YAML",
    yamlShareBtn: "分享 YAML 链接",
    yamlInsertKernelBtn: "+ 插入算子",
    yamlResetBtn: "重置预设",
    yamlPresetLabel: "混搭模板:",
    toastYamlRunOk: "自定义 LMFlow YAML 执行成功 ({ms} ms)",
    toastYamlShareCopied: "已复制可分享的自定义 YAML 链接",
    toastYamlLoadedFromUrl: "已从分享链接加载自定义 LMFlow YAML 管线",
    toastKernelInserted: "已插入算子节点：{name}",
    routeTelemetryPrefix: "条件路由命中",
    routeBranchNight: "暗光提亮",
    routeBranchTone: "对比拉伸",
    routeBranchFilm: "电影调色",
    routeSkippedCount: "零开销跳过 {count} 条支路",
    authorBy: "by {name}",
    contributeCardAction: "提交你的 PPL ↗",
  },
  en: {
    siteTitle: "LMFlow Studio — LMFlow-AI",
    brandSubtitle: "Instant Visual Pipeline Workbench",
    searchPlaceholder: "Search pipelines: depth, upscale, silhouette, matting, cartoon, video...",
    engineReadyShort: "Ready",
    engineGpuShort: "GPU",
    enginePreparing: "Initializing engine…",
    enginePreparingShort: "Loading…",
    engineLocalReady: "LMFlow-AI · Local Ready",
    engineGpuReady: "LMFlow-AI · GPU Accelerated",
    engineRemoteShort: "Local CLI",
    engineRemoteConnected: "LMFlow-AI · Native Engine Connected",
    engineRemoteVersion: "LMFlow-AI · Native v{version}",
    heroTitle: "Open a link, run a real LMFlow pipeline instantly",
    heroDesc:
      "Built-in Depth Bokeh, 4× AI Super-Resolution, Portrait Matting, Hair Silhouette, Live Webcam, and Native Video pipelines. Zero uploads — every tool runs a real LMFlow Graph YAML with live timeline profiling.",
    statOnlineLabel: "Browser Pipelines",
    statKernelsLabel: "LMFlow Kernels",
    statPrivacyVal: "0 Uploads",
    statPrivacyLabel: "100% Local Privacy",
    catAll: "All",
    catImage: "Image",
    catVideo: "Video",
    openPplBtn: "Open PPL →",
    copyShort: "Copy",
    copyCardTitle: "Copy direct shareable URL for this pipeline",
    addCardTitle: "Add a New Preset PPL",
    addCardDescHtml:
      "Drop a <code>pipelines/&lt;slug&gt;/</code> folder into the repo<br />CI auto-generates <code>/studio/&lt;slug&gt;</code> standalone route",
    footerNote: "Powered locally by the LMFlow graph execution engine · Zero file uploads",
    backLabel: "All PPLs",
    shareCleanBtn: "Copy Link",
    shareCleanShort: "Link",
    shareParamBtn: "Share Preset",
    shareParamShort: "Share",
    samplesLabel: "Samples",
    uploadBtn: "Upload Image",
    uploadShort: "Upload",
    webcamBtn: "Live Camera",
    webcamStopBtn: "Stop Camera",
    webcamPauseBtn: "Freeze",
    webcamResumeBtn: "Resume",
    webcamFlipBtn: "Flip",
    webcamLiveBadge: "LIVE",
    webcamPausedBadge: "FROZEN",
    webcamUnsupported: "Camera capture is unavailable in this browser or requires HTTPS",
    webcamDenied: "Camera access denied: {msg}",
    webcamStarted: "Live webcam pipeline streaming started",
    webcamStopped: "Live webcam stopped",
    webcamFrozen: "Frame frozen — drag compare slider or export PNG",
    webcamDropLabel: "dropped",
    viewCompare: "Compare",
    viewResult: "Result",
    viewAlpha: "Alpha Mask",
    viewDepthMap: "Depth Map",
    beforeTag: "Original · {w}×{h}",
    depthRefocusHint: "Click anywhere on the image to refocus depth in real time",
    depthRefocusToast: "Focused at depth {depth} ({x}%, {y}%)",
    dropOverlayText: "Drop an image to run through this pipeline",
    modelPromptTitle: "AI Vision Model Required",
    modelPromptDesc:
      "First run downloads {label} ({size}) into local browser cache for instant offline reuse. Drop your own image or click below to begin.",
    modelPromptBtn: "Download {label} ({size}) & Run",
    progressDefault: "Running {name}…",
    videoEngineDisconnectedTitle: "Local / Remote LMFlow Engine Not Connected",
    videoEngineDisconnectedSubHtml:
      "Run <code>lmflow studio --open</code> in your terminal to auto-pair, upload local videos, and stream results in real time.",
    videoEngineConnectBtn: "Connect Engine",
    videoEngineManageBtn: "Manage",
    videoEngineConnectedTitle: "Connected to LMFlow Engine v{version} ({count} native kernels · {ffTag})",
    videoEngineConnectedSub:
      "Endpoint: {endpoint} · Pick a local video and click Run Video Pipeline on the right.",
    ffmpegReady: "FFmpeg ready",
    ffmpegMissing: "FFmpeg not found",
    videoDropTitle: "Drop a video file or click to pick (MP4 / MOV / WebM)",
    videoDropDesc: "Process locally via your connected native LMFlow engine with live SSE progress and streaming playback",
    chooseVideoBtn: "Choose Video",
    copyStudioCmdBtn: "Copy lmflow studio --open",
    videoViewSource: "Source Video",
    videoViewResult: "Output Video",
    changeVideoBtn: "Change Video",
    cancelBtn: "Cancel",
    videoCliTitle: "Native LMFlow CLI Command",
    copyBtn: "Copy",
    paramsTitle: "Parameters",
    ctaVideoRunning: "Running Video Pipeline…",
    ctaVideoRun: "Run Video Pipeline",
    ctaVideoPick: "Choose Video & Run",
    ctaVideoConnect: "Connect Native Engine",
    ctaVideoDownload: "Download Output Video",
    ctaProcessing: "Processing…",
    ctaDownloadAndRun: "Download {label} & Run",
    ctaRetry: "Retry",
    ctaExportPng: "Export PNG",
    ctaExportMask: "Export {label} PNG",
    ctaExportLiveFrame: "Capture & Export Frame PNG",
    sidebarFootnote: "All computation runs locally on your device — images and camera frames never leave your browser.",
    tabDag: "Operator DAG",
    tabTimeline: "Timeline Profiler",
    tabYaml: "LMFlow Graph YAML",
    tabTiming: "Node Latency",
    inspectorExpand: "Expand",
    inspectorCollapse: "Collapse",
    copyYamlBtn: "Copy YAML",
    copyCliBtn: "Copy CLI",
    inspectorReadOnly: "Read-only preset graph · Topology is fixed; UI controls bind directly to graph options",
    modalTitle: "LMFlow-AI Engine & Model Cache",
    modalLocalEngine: "LMFlow-AI Engine",
    modalEngineReady: "LMFlow-AI Engine Ready",
    modalEnginePreparing: "Preparing local engine…",
    modalAccelLabel: "Hardware Acceleration",
    modalAccelGpu: "GPU Compute Active (AI & Image Kernels)",
    modalAccelCpu: "Local High-Speed Mode",
    modalRemoteTitle: "Local / Remote LMFlow Engine (Video & Native Plugins)",
    modalStatusConnected: "Connected",
    modalStatusConnecting: "Connecting…",
    modalStatusFailed: "Failed",
    modalStatusDisconnected: "Disconnected",
    modalQuickStartHtml:
      'Run <code id="rtStudioCmdText">lmflow studio --open</code> in your terminal to auto-pair, or enter endpoint & token below.',
    modalEndpointLabel: "Engine URL",
    modalTokenLabel: "Access Token",
    modalTokenPlaceholder: "32-char token printed by CLI (empty if --no-auth)",
    modalConnectBtn: "Test & Connect",
    modalReconnectBtn: "Re-test",
    modalDisconnectBtn: "Disconnect",
    modalRemoteHint: "Works with localhost 127.0.0.1 or remote GPU servers",
    modalConnectingHint: "Handshaking & querying engine capabilities…",
    modalConnectedHint: "Connected to {endpoint}",
    modalBuiltInKernels: "Loaded LMFlow Kernels",
    modalKernelUnit: "{count}",
    modalModelCache: "AI Model Local Cache",
    modalClearCacheBtn: "Clear Model Cache",
    modalOkBtn: "Done",
    modelCached: "Cached",
    modelOnDemand: "On-demand",
    modelOnDemandShort: "Download",
    cacheHitMatte: " · Matte Cached",
    cacheHitDepth: " · Depth Cached",
    cacheHitSr: " · 4× Cached",
    timingEngine: "Engine: {label}",
    timingTotal: "Total: {ms} ms",
    timingSteps: "Steps: {steps}",
    timingCacheHit: "Cache Hit (0 ms)",
    timingCached: "cached",
    timelineEmpty: "Run a pipeline to inspect parallel node execution spans and bottleneck breakdown.",
    timelineSourceLocal: "Local LMFlow DAG Timeline",
    timelineSourceNative: "Native lmflow Trace (/v1/jobs/:id/trace)",
    timelineExportBtn: "Export Chrome Trace (.json)",
    timelineBottleneck: "Bottleneck: {name} ({pct}%)",
    timelineSpans: "{count} spans",
    timelineThreads: "{count} lanes",
    timelineWall: "Wall: {ms} ms",
    timelineExported: "Exported Chrome Trace JSON (open in ui.perfetto.dev)",
    toastCopied: "Copied to clipboard",
    toastCopyLink: "Copied direct link: /studio/{slug}",
    toastCopyShareLink: "Copied share link: /studio/{slug}",
    toastCopyParamLink: "Copied shareable link with current parameters",
    toastInvalidImage: "Please drop a PNG / JPG / WebP image file",
    toastNoResult: "No output image yet — please wait or load the model first",
    toastExported: "Exported {name}",
    toastRunErr: "Pipeline error: {msg}",
    toastConnectFirst: "Please connect a local or remote lmflow studio engine first",
    toastPickVideoFirst: "Please choose a local video file first",
    toastVideoDone: "Video pipeline finished — ready to play or download",
    toastVideoFail: "Video job failed: {msg}",
    toastNeedVideoResult: "Run the video pipeline first before downloading",
    toastStartVideoDownload: "Downloading output video…",
    toastCopyStudioCmd: "Copied: lmflow studio --open",
    toastCopyCli: "Copied native lmflow CLI command",
    toastCopyYaml: "Copied Graph YAML",
    toastCacheCleared: "Cleared local AI model cache",
    toastCacheClearErr: "Failed to clear cache: {msg}",
    toastConnected: "Connected to LMFlow v{version} ({count} kernels)",
    toastConnectErr: "Connection failed",
    toastDisconnected: "Disconnected from native engine",
    toastAutoPaired: "Auto-paired with local LMFlow engine",
    toastAutoPairErr: "Auto-pairing failed: {msg}",
    toastCancelSent: "Cancellation requested",
    toastCancelErr: "Cancel failed: {msg}",
    toastEngineInitErr: "LMFlow-AI engine init failed: {msg}",
    videoUploading: "Uploading video: {name}…",
    videoUploadPct: "Uploading to engine: {pct}%",
    videoSubmitted: "Upload complete — submitting LMFlow job…",
    videoRunning: "LMFlow engine running pipeline…",
    videoProgressPct: "Progress {pct}%",
    videoDonePlay: "Video pipeline completed — switched to output stream",
    videoDoneNoFile: "Pipeline finished (no output video file detected)",
    videoCancelled: "Job cancelled",
    videoFailedPrefix: "Failed: {msg}",
    videoSubmitFailedPrefix: "Submit failed: {msg}",
    nativeKernelsMeta: "{count} native kernels",
    builtInSample: "Built-in Sample",
    liveCameraSource: "Live Camera",
    langToggleTitle: "切换为中文",
    pasteBtn: "Paste",
    pasteShort: "Paste",
    pasteBtnTitle: "Paste image from clipboard (Ctrl+V)",
    copyResultImgBtn: "Copy Image",
    ctaExportOpen: "Export / Collage",
    ctaExportLiveFrame: "Export / Collage Frame",
    toastPastedImage: "Imported image from clipboard",
    toastPasteNoImage: "No image in clipboard — take a screenshot and press Ctrl+V",
    toastPasteHint: "Press Ctrl+V / ⌘V directly to paste an image",
    toastCopiedImage: "Copied result image to clipboard ({size})",
    toastCopyImageUnsupported: "Browser blocked clipboard image write — please download instead",
    webcamRecStart: "Record",
    webcamRecStop: "Stop {time}",
    toastRecStarted: "Recording live pipeline video (up to 60s)",
    toastRecSaved: "Saved recorded video {name} ({size})",
    toastRecUnsupported: "Canvas video recording is unavailable in this browser",
    exportModalTitle: "Export Image & Before/After Collage",
    exportLayoutLabel: "Layout",
    exportLayoutResult: "Result Only",
    exportLayoutSide: "Side-by-Side",
    exportLayoutTopBottom: "Top / Bottom",
    exportLayoutSplit: "Split Frame",
    exportFormatLabel: "Format",
    exportQualityLabel: "Quality",
    exportWatermarkLabel: "LMFlow-AI Corner Badge",
    exportWatermarkHint: "Clean badge for social posts or README showcases",
    exportCopyBtn: "Copy Image",
    exportDownloadBtn: "Download File",
    exportBeforeTag: "Before",
    exportAfterTag: "After",
    bgImageUploadBtn: "+ Upload Custom Backdrop",
    bgImagePresetCyber: "Cyber Neon",
    bgImagePresetBotanical: "Botanical",
    bgImagePresetStudio: "Soft Studio",
    bgImagePresetSunset: "Warm Sunset",
    bgImageCustomTag: "Custom Backdrop",
    toastBgLoaded: "Custom backdrop loaded — fusing dual-input graph…",
  },
};

export function t(key, vars = null) {
  const dict = MESSAGES[currentLang] || MESSAGES.zh;
  let str = dict[key] ?? MESSAGES.zh[key] ?? key;
  if (vars) {
    str = str.replace(/\{([a-zA-Z0-9_]+)\}/g, (_, k) =>
      vars[k] !== undefined ? String(vars[k]) : ""
    );
  }
  return str;
}

export function applyStaticI18n(root = document) {
  if (!root) return;
  document.documentElement.lang = currentLang === "en" ? "en" : "zh-CN";
  root.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (key) el.textContent = t(key);
  });
  root.querySelectorAll("[data-i18n-html]").forEach((el) => {
    const key = el.getAttribute("data-i18n-html");
    if (key) el.innerHTML = t(key);
  });
  root.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const key = el.getAttribute("data-i18n-placeholder");
    if (key) el.setAttribute("placeholder", t(key));
  });
  root.querySelectorAll("[data-i18n-title]").forEach((el) => {
    const key = el.getAttribute("data-i18n-title");
    if (key) el.setAttribute("title", t(key));
  });
  root.querySelectorAll(".lang-toggle-btn").forEach((btn) => {
    btn.textContent = currentLang === "zh" ? "EN" : "中文";
    btn.title = t("langToggleTitle");
  });
}
