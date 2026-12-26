export const AI_MODELS = {
  modnet_q8: {
    id: "modnet_q8",
    task: "matting",
    label: "MODNet 轻量",
    labelEn: "MODNet Light",
    size: "6.6 MB",
    bytes: 6632188,
    hint: "轻量人像抠像，下载快、本地运行极速",
    hintEn: "Lightweight portrait matting — fast download and instant local inference",
    repoPath: "Xenova/modnet/resolve/main/onnx/model_quantized.onnx",
    mode: "shortest_edge",
    shortestEdge: 512,
    maxEdge: 768,
    cpuShortestEdge: 384,
    cpuMaxEdge: 512,
    divisibleBy: 32,
    mean: [0.5, 0.5, 0.5],
    std: [0.5, 0.5, 0.5],
    autoNormalize: false,
    preferWebGpu: false,
  },
  modnet_fp16: {
    id: "modnet_fp16",
    task: "matting",
    label: "MODNet 平衡高清",
    labelEn: "MODNet Balanced HD",
    size: "12.4 MB",
    bytes: 12984781,
    hint: "半精度高清人像抠像，体积减半、硬件加速更流畅",
    hintEn: "Half-precision portrait matting — half the size, fast GPU acceleration",
    repoPath: "Xenova/modnet/resolve/main/onnx/model_fp16.onnx",
    mode: "shortest_edge",
    shortestEdge: 512,
    maxEdge: 768,
    cpuShortestEdge: 384,
    cpuMaxEdge: 512,
    divisibleBy: 32,
    mean: [0.5, 0.5, 0.5],
    std: [0.5, 0.5, 0.5],
    autoNormalize: false,
    preferWebGpu: true,
    requiresShaderF16: true,
  },
  modnet_fp32: {
    id: "modnet_fp32",
    task: "matting",
    label: "MODNet 高精",
    labelEn: "MODNet High Precision",
    size: "25.9 MB",
    bytes: 25888640,
    hint: "全精度人像抠像，发丝与边缘细节最完整",
    hintEn: "Full-precision portrait matting with sharpest hair strand detail",
    repoPath: "Xenova/modnet/resolve/main/onnx/model.onnx",
    mode: "shortest_edge",
    shortestEdge: 512,
    maxEdge: 768,
    cpuShortestEdge: 384,
    cpuMaxEdge: 512,
    divisibleBy: 32,
    mean: [0.5, 0.5, 0.5],
    std: [0.5, 0.5, 0.5],
    autoNormalize: false,
    preferWebGpu: true,
  },
  rmbg14_q8: {
    id: "rmbg14_q8",
    task: "matting",
    label: "RMBG-1.4 通用",
    labelEn: "RMBG-1.4 Universal",
    size: "44.4 MB",
    bytes: 44403226,
    hint: "通用主体抠像（人物 / 宠物 / 商品 / 动漫），适合复杂场景",
    hintEn: "Universal foreground segmentation for portraits, pets, products & anime",
    repoPath: "briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx",
    mode: "fixed",
    width: 1024,
    height: 1024,
    mean: [0.5, 0.5, 0.5],
    std: [1.0, 1.0, 1.0],
    autoNormalize: true,
    preferWebGpu: false,
  },
  depth_v2_int8: {
    id: "depth_v2_int8",
    task: "depth",
    label: "Depth Anything V2 Small",
    labelEn: "Depth Anything V2 Small",
    size: "26.0 MB",
    bytes: 27258801,
    hint: "单目全场景相对深度估计，支持任意画面点选重对焦与光学虚化",
    hintEn: "Monocular dense depth estimation for click-to-refocus optical bokeh",
    repoPath: "onnx-community/depth-anything-v2-small/resolve/main/onnx/model_int8.onnx",
    mode: "shortest_edge",
    shortestEdge: 308,
    maxEdge: 448,
    divisibleBy: 14,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    autoNormalize: true,
    preferWebGpu: false,
  },
  depth_v2_fp16: {
    id: "depth_v2_fp16",
    task: "depth",
    label: "Depth Anything V2 FP16",
    labelEn: "Depth Anything V2 FP16",
    size: "47.3 MB",
    bytes: 49642442,
    hint: "高精半精度深度估计模型，细小物体景深层次更准确",
    hintEn: "High-precision FP16 depth model with finer depth layer separation",
    repoPath: "onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx",
    mode: "shortest_edge",
    shortestEdge: 392,
    maxEdge: 518,
    cpuShortestEdge: 308,
    cpuMaxEdge: 448,
    divisibleBy: 14,
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    autoNormalize: true,
    preferWebGpu: true,
    requiresShaderF16: true,
  },
  clear_reality_x4: {
    id: "clear_reality_x4",
    task: "superres",
    label: "ClearReality 4×",
    labelEn: "ClearReality 4×",
    size: "1.8 MB",
    bytes: 1904717,
    hint: "超轻量化 4× 画质重建模型，下载秒完、细节锐利自然",
    hintEn: "Ultra-compact 1.8 MB 4× super-resolution model — instant download & crisp texture",
    repoPath: "yuvraj108c/ComfyUI-Upscaler-Onnx/resolve/main/4x-ClearRealityV1.onnx",
    scaleFactor: 4,
    preferWebGpu: true,
  },
  realesrgan_x4v3: {
    id: "realesrgan_x4v3",
    task: "superres",
    label: "Real-ESRGAN x4v3",
    labelEn: "Real-ESRGAN x4v3",
    size: "4.6 MB",
    bytes: 4866429,
    hint: "经典通用超分模型，兼顾摄影、动漫与低清压缩图修复",
    hintEn: "Classic general-purpose 4× upscaler for photos, anime & compressed imagery",
    repoPath: "Samo629/real-esrgan-onnx/resolve/main/realesr-general-x4v3-dynfix.onnx",
    scaleFactor: 4,
    preferWebGpu: true,
  },
};

/**
 * Determine whether a model will actually execute on WebGPU or CPU given current runtime capabilities.
 */
export function getModelEffectiveBackend(modelSpec, runtimeInfo = null) {
  if (!modelSpec) return { isGpu: false, reason: "unknown" };
  if (!modelSpec.preferWebGpu) {
    return { isGpu: false, reason: "cpu-optimized" };
  }
  const gpuAvailable = Boolean(runtimeInfo?.webgpuAvailable);
  if (!gpuAvailable) {
    return { isGpu: false, reason: "no-webgpu" };
  }
  const hasF16 = Boolean(runtimeInfo?.webgpuInfo?.hasF16);
  if (modelSpec.requiresShaderF16 && !hasF16) {
    return { isGpu: false, reason: "no-shader-f16" };
  }
  return { isGpu: true, reason: "webgpu" };
}

/**
 * Pick the optimal default AI model for a task based on current device GPU & shader-f16 capabilities.
 */
export function pickRecommendedModelForTask(task, runtimeInfo = null) {
  const gpuAvailable = Boolean(runtimeInfo?.webgpuAvailable);
  const hasF16 = Boolean(runtimeInfo?.webgpuInfo?.hasF16);
  if (task === "matting") {
    if (gpuAvailable && hasF16) return "modnet_fp16";
    if (gpuAvailable) return "modnet_fp32";
    return "modnet_q8";
  }
  if (task === "depth") {
    if (gpuAvailable && hasF16) return "depth_v2_fp16";
    return "depth_v2_int8";
  }
  if (task === "superres") {
    return "clear_reality_x4";
  }
  return null;
}

export function computeModelInputDims(modelSpec, srcW, srcH, overrides = null) {
  if (!modelSpec || modelSpec.mode === "fixed") {
    return {
      width: modelSpec?.width || 1024,
      height: modelSpec?.height || 1024,
    };
  }
  const div = modelSpec.divisibleBy || 32;
  const useCpuCompact = Boolean(overrides?.useCpuCompact);
  const shortTarget =
    overrides?.shortestEdge ||
    (useCpuCompact && modelSpec.cpuShortestEdge ? modelSpec.cpuShortestEdge : modelSpec.shortestEdge) ||
    512;
  const maxEdge =
    overrides?.maxEdge ||
    (useCpuCompact && modelSpec.cpuMaxEdge ? modelSpec.cpuMaxEdge : modelSpec.maxEdge) ||
    768;

  const minSide = Math.max(1, Math.min(srcW, srcH));
  let scale = shortTarget / minSide;
  let tw = srcW * scale;
  let th = srcH * scale;
  if (Math.max(tw, th) > maxEdge) {
    const down = maxEdge / Math.max(tw, th);
    tw *= down;
    th *= down;
  }
  const snap = (v) => Math.max(div, Math.round(v / div) * div);
  return { width: snap(tw), height: snap(th) };
}
