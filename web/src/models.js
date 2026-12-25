export const AI_MODELS = {
  modnet_q8: {
    id: "modnet_q8",
    label: "MODNet 轻量",
    size: "6.6 MB",
    bytes: 6632188,
    hint: "INT8 量化人像抠像，下载快、WASM SIMD 浏览器直跑极速",
    repoPath: "Xenova/modnet/resolve/main/onnx/model_quantized.onnx",
    mode: "shortest_edge",
    shortestEdge: 512,
    maxEdge: 768,
    divisibleBy: 32,
    mean: [0.5, 0.5, 0.5],
    std: [0.5, 0.5, 0.5],
    autoNormalize: false,
    preferWebGpu: false,
  },
  modnet_fp32: {
    id: "modnet_fp32",
    label: "MODNet 高精",
    size: "25.9 MB",
    bytes: 25888640,
    hint: "FP32 全精度人像抠像，支持 WebGPU 硬件加速（自动降级 WASM）",
    repoPath: "Xenova/modnet/resolve/main/onnx/model.onnx",
    mode: "shortest_edge",
    shortestEdge: 512,
    maxEdge: 768,
    divisibleBy: 32,
    mean: [0.5, 0.5, 0.5],
    std: [0.5, 0.5, 0.5],
    autoNormalize: false,
    preferWebGpu: true,
  },
  rmbg14_q8: {
    id: "rmbg14_q8",
    label: "RMBG-1.4 通用",
    size: "44.4 MB",
    bytes: 44403226,
    hint: "通用主体抠像（人物 / 宠物 / 商品 / 动漫），1024×1024 高分输入",
    repoPath: "briaai/RMBG-1.4/resolve/main/onnx/model_quantized.onnx",
    mode: "fixed",
    width: 1024,
    height: 1024,
    mean: [0.5, 0.5, 0.5],
    std: [1.0, 1.0, 1.0],
    autoNormalize: true,
    preferWebGpu: false,
  },
};

export function computeModelInputDims(modelSpec, srcW, srcH) {
  if (!modelSpec || modelSpec.mode === "fixed") {
    return {
      width: modelSpec?.width || 1024,
      height: modelSpec?.height || 1024,
    };
  }
  const div = modelSpec.divisibleBy || 32;
  const shortTarget = modelSpec.shortestEdge || 512;
  const maxEdge = modelSpec.maxEdge || 768;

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
