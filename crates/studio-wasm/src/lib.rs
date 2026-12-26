//! LMFlow Studio WASM Runtime — Pure-Rust `lmflow::Kernel` suite + LMFlow dataflow scheduler.
//!
//! Compiles into a single standalone `.wasm` module with zero COOP/COEP or SharedArrayBuffer
//! requirements, executing real LMFlow YAML graphs via `DelegatingExecutor`.

mod buffer;
mod cartoon;
mod depth;
mod matting;
mod pixelate;
mod superres;

use std::collections::HashMap;
use std::sync::Once;

use js_sys::{Float32Array, Object, Reflect, Uint8Array};
use lmflow::config::{ExecutorConfig, GraphConfig};
use lmflow::{register_kernel, DotView, Error, Graph, Timestamp};
use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::buffer::{make_f32_tensor, make_rgba, read_f32_tensor, read_gray, read_rgba};

const AUTO_DELEGATING_EXECUTOR: &str = "__studio_delegating";

static REGISTER_ONCE: Once = Once::new();

/// Register all built-in LMFlow Studio Rust kernels into the global LMFlow registry (idempotent).
pub fn register_all_kernels() {
    REGISTER_ONCE.call_once(|| {
        let _ = register_kernel::<pixelate::StudioDownsample>("StudioDownsample");
        let _ = register_kernel::<pixelate::StudioPaletteQuantize>("StudioPaletteQuantize");
        let _ = register_kernel::<pixelate::StudioNearestUpscale>("StudioNearestUpscale");

        let _ = register_kernel::<cartoon::StudioEdgeSmooth>("StudioEdgeSmooth");
        let _ = register_kernel::<cartoon::StudioCelPosterize>("StudioCelPosterize");
        let _ = register_kernel::<cartoon::StudioRgbaToGray>("StudioRgbaToGray");
        let _ = register_kernel::<cartoon::StudioEdgeInk>("StudioEdgeInk");
        let _ = register_kernel::<cartoon::StudioCartoonMerge>("StudioCartoonMerge");

        let _ = register_kernel::<matting::StudioResizeNormalize>("StudioResizeNormalize");
        let _ = register_kernel::<matting::StudioMatteUpsample>("StudioMatteUpsample");
        let _ = register_kernel::<matting::StudioGuidedRefine>("StudioGuidedRefine");
        let _ = register_kernel::<matting::StudioMatteCompose>("StudioMatteCompose");
        let _ = register_kernel::<matting::StudioSilhouetteCompose>("StudioSilhouetteCompose");

        let _ = register_kernel::<depth::StudioDepthNormalize>("StudioDepthNormalize");
        let _ = register_kernel::<depth::StudioDepthBokeh>("StudioDepthBokeh");

        let _ = register_kernel::<superres::StudioSrTilePreprocess>("StudioSrTilePreprocess");
        let _ = register_kernel::<superres::StudioSrScaleFinish>("StudioSrScaleFinish");
        let _ = register_kernel::<superres::StudioDetailEnhance>("StudioDetailEnhance");
    });
}

fn prepare_wasm_config(yaml: &str) -> lmflow::Result<GraphConfig> {
    let mut cfg = GraphConfig::from_yaml(yaml)?;
    let mut exec_types: HashMap<String, String> = HashMap::new();
    for exec in &cfg.executors {
        exec_types.insert(exec.name.clone(), exec.r#type.clone());
    }

    let mut need_auto = false;
    for node in &mut cfg.nodes {
        if node.executor.is_empty() {
            need_auto = true;
            node.executor = AUTO_DELEGATING_EXECUTOR.to_string();
        } else {
            let et = exec_types.get(&node.executor).map(String::as_str).unwrap_or("");
            if et != "DelegatingExecutor" {
                return Err(Error::Unsupported(format!(
                    "node `{}` uses non-WASM executor `{}` (use DelegatingExecutor)",
                    node.name, node.executor
                )));
            }
        }
    }

    if need_auto && !exec_types.contains_key(AUTO_DELEGATING_EXECUTOR) {
        cfg.executors.push(ExecutorConfig {
            name: AUTO_DELEGATING_EXECUTOR.to_string(),
            r#type: "DelegatingExecutor".to_string(),
            num_threads: 0,
            affinity: Vec::new(),
            priority: 0,
        });
    }

    Ok(cfg)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct NodeStatDto {
    node_name: String,
    kernel_name: String,
    processed: u64,
    errors: u64,
    total_process_us: i64,
    max_process_us: i64,
    packets_in: u64,
    packets_out: u64,
}

struct GraphTelemetry {
    stats_json: String,
    dot: String,
    steps: usize,
}

fn collect_telemetry(graph: &Graph, steps: usize) -> GraphTelemetry {
    let mut stats = Vec::with_capacity(graph.node_count());
    for i in 0..graph.node_count() {
        if let Some(s) = graph.node_stats(i) {
            stats.push(NodeStatDto {
                node_name: s.node_name,
                kernel_name: s.kernel_name,
                processed: s.processed,
                errors: s.errors,
                total_process_us: s.total_process_us,
                max_process_us: s.max_process_us,
                packets_in: s.packets_in,
                packets_out: s.packets_out,
            });
        }
    }
    GraphTelemetry {
        stats_json: serde_json::to_string(&stats).unwrap_or_else(|_| "[]".to_string()),
        dot: graph.to_dot_with_view(DotView::Topology),
        steps,
    }
}

fn pump_to_completion(graph: &Graph) -> usize {
    let mut total = 0usize;
    loop {
        let done = graph.pump_steps(4096);
        total += done;
        if done < 4096 {
            break;
        }
    }
    total
}

fn run_rgba_graph_inner(
    yaml: &str,
    rgba: &[u8],
    width: usize,
    height: usize,
) -> lmflow::Result<(Vec<u8>, usize, usize, GraphTelemetry)> {
    register_all_kernels();
    let cfg = prepare_wasm_config(yaml)?;
    let graph = Graph::from_config(cfg)?;
    let out = graph.add_poller("out")?;
    graph.start()?;

    let pkt = make_rgba(width, height, rgba)?.at(Timestamp(0));
    graph.input("rgba")?.send(pkt)?;
    graph.close_all_inputs();
    let steps = pump_to_completion(&graph);

    if let Some(err) = graph.last_error() {
        return Err(Error::Kernel(err));
    }

    let out_pkt = out
        .try_next()
        .ok_or_else(|| Error::Kernel("graph produced no packet on port `out`".into()))?;
    let (ow, oh, bytes) = read_rgba(&out_pkt)?;
    let telemetry = collect_telemetry(&graph, steps);
    Ok((bytes.to_vec(), ow, oh, telemetry))
}

fn run_preprocess_graph_inner(
    yaml: &str,
    rgba: &[u8],
    width: usize,
    height: usize,
) -> lmflow::Result<(Vec<f32>, [usize; 4], GraphTelemetry)> {
    register_all_kernels();
    let cfg = prepare_wasm_config(yaml)?;
    let graph = Graph::from_config(cfg)?;
    let out = graph.add_poller("tensor")?;
    graph.start()?;

    let pkt = make_rgba(width, height, rgba)?.at(Timestamp(0));
    graph.input("rgba")?.send(pkt)?;
    graph.close_all_inputs();
    let steps = pump_to_completion(&graph);

    if let Some(err) = graph.last_error() {
        return Err(Error::Kernel(err));
    }

    let out_pkt = out
        .try_next()
        .ok_or_else(|| Error::Kernel("preprocess graph produced no packet on port `tensor`".into()))?;
    let (dims, values) = read_f32_tensor(&out_pkt)?;
    let telemetry = collect_telemetry(&graph, steps);
    Ok((values, dims, telemetry))
}

fn run_postprocess_graph_inner(
    yaml: &str,
    rgba: &[u8],
    width: usize,
    height: usize,
    matte: &[f32],
    matte_w: usize,
    matte_h: usize,
) -> lmflow::Result<(Vec<u8>, Option<Vec<u8>>, usize, usize, GraphTelemetry)> {
    register_all_kernels();
    let cfg = prepare_wasm_config(yaml)?;
    let graph = Graph::from_config(cfg)?;
    let out = graph.add_poller("out")?;
    let alpha_poller = graph.add_poller("refined_alpha").ok();
    graph.start()?;

    let rgba_pkt = make_rgba(width, height, rgba)?.at(Timestamp(0));
    let matte_pkt = make_f32_tensor([1, 1, matte_h, matte_w], matte)?.at(Timestamp(0));
    graph.input("rgba")?.send(rgba_pkt)?;
    graph.input("matte")?.send(matte_pkt)?;
    graph.close_all_inputs();
    let steps = pump_to_completion(&graph);

    if let Some(err) = graph.last_error() {
        return Err(Error::Kernel(err));
    }

    let out_pkt = out
        .try_next()
        .ok_or_else(|| Error::Kernel("postprocess graph produced no packet on port `out`".into()))?;
    let (ow, oh, bytes) = read_rgba(&out_pkt)?;
    let alpha_bytes = alpha_poller.and_then(|p| {
        p.try_next()
            .and_then(|pkt| read_gray(&pkt).ok().map(|(_, _, b)| b.to_vec()))
    });
    let telemetry = collect_telemetry(&graph, steps);
    Ok((bytes.to_vec(), alpha_bytes, ow, oh, telemetry))
}

fn run_dual_rgba_graph_inner(
    yaml: &str,
    rgba_a: &[u8],
    wa: usize,
    ha: usize,
    rgba_b: &[u8],
    wb: usize,
    hb: usize,
) -> lmflow::Result<(Vec<u8>, usize, usize, GraphTelemetry)> {
    register_all_kernels();
    let cfg = prepare_wasm_config(yaml)?;
    let graph = Graph::from_config(cfg)?;
    let out = graph.add_poller("out")?;
    graph.start()?;

    let pkt_a = make_rgba(wa, ha, rgba_a)?.at(Timestamp(0));
    let pkt_b = make_rgba(wb, hb, rgba_b)?.at(Timestamp(0));
    graph.input("rgba")?.send(pkt_a)?;
    graph.input("sr_rgba")?.send(pkt_b)?;
    graph.close_all_inputs();
    let steps = pump_to_completion(&graph);

    if let Some(err) = graph.last_error() {
        return Err(Error::Kernel(err));
    }

    let out_pkt = out
        .try_next()
        .ok_or_else(|| Error::Kernel("dual-rgba graph produced no packet on port `out`".into()))?;
    let (ow, oh, bytes) = read_rgba(&out_pkt)?;
    let telemetry = collect_telemetry(&graph, steps);
    Ok((bytes.to_vec(), ow, oh, telemetry))
}

fn map_err(err: Error) -> JsValue {
    js_sys::Error::new(&err.to_string()).into()
}

/// Initialize LMFlow Studio kernels and return runtime metadata as JSON.
#[wasm_bindgen]
pub fn init_studio() -> String {
    register_all_kernels();
    let kernels = lmflow::kernel::registered_names();
    serde_json::json!({
        "studioVersion": env!("CARGO_PKG_VERSION"),
        "lmflowAbiVersion": lmflow::ffi::lmflow_abi_version(),
        "kernels": kernels,
    })
    .to_string()
}

/// Execute an RGBA -> RGBA LMFlow YAML graph (Pixelate, Cartoonize, or custom graph).
#[wasm_bindgen]
pub fn run_rgba_graph(
    yaml: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> std::result::Result<JsValue, JsValue> {
    let (out_bytes, ow, oh, telemetry) =
        run_rgba_graph_inner(yaml, rgba, width as usize, height as usize).map_err(map_err)?;

    let res = Object::new();
    let arr = Uint8Array::from(out_bytes.as_slice());
    Reflect::set(&res, &JsValue::from_str("rgba"), &arr)?;
    Reflect::set(&res, &JsValue::from_str("width"), &JsValue::from(ow as u32))?;
    Reflect::set(&res, &JsValue::from_str("height"), &JsValue::from(oh as u32))?;
    Reflect::set(
        &res,
        &JsValue::from_str("nodeStatsJson"),
        &JsValue::from_str(&telemetry.stats_json),
    )?;
    Reflect::set(
        &res,
        &JsValue::from_str("dot"),
        &JsValue::from_str(&telemetry.dot),
    )?;
    Reflect::set(
        &res,
        &JsValue::from_str("steps"),
        &JsValue::from(telemetry.steps as u32),
    )?;
    Ok(res.into())
}

/// Execute the Stage 1 AI matting preprocess LMFlow YAML graph (RGBA8 -> NCHW F32).
#[wasm_bindgen]
pub fn run_preprocess_graph(
    yaml: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> std::result::Result<JsValue, JsValue> {
    let (tensor, dims, telemetry) =
        run_preprocess_graph_inner(yaml, rgba, width as usize, height as usize).map_err(map_err)?;

    let res = Object::new();
    let arr = Float32Array::from(tensor.as_slice());
    let shape_js = js_sys::Array::new();
    for d in dims {
        shape_js.push(&JsValue::from(d as u32));
    }
    Reflect::set(&res, &JsValue::from_str("tensor"), &arr)?;
    Reflect::set(&res, &JsValue::from_str("shape"), &shape_js)?;
    Reflect::set(
        &res,
        &JsValue::from_str("nodeStatsJson"),
        &JsValue::from_str(&telemetry.stats_json),
    )?;
    Reflect::set(
        &res,
        &JsValue::from_str("dot"),
        &JsValue::from_str(&telemetry.dot),
    )?;
    Reflect::set(
        &res,
        &JsValue::from_str("steps"),
        &JsValue::from(telemetry.steps as u32),
    )?;
    Ok(res.into())
}

/// Execute the Stage 3 AI matting / hair-level silhouette postprocess LMFlow YAML graph.
#[wasm_bindgen]
pub fn run_postprocess_graph(
    yaml: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
    matte: &[f32],
    matte_w: u32,
    matte_h: u32,
) -> std::result::Result<JsValue, JsValue> {
    let (out_bytes, alpha_bytes, ow, oh, telemetry) = run_postprocess_graph_inner(
        yaml,
        rgba,
        width as usize,
        height as usize,
        matte,
        matte_w as usize,
        matte_h as usize,
    )
    .map_err(map_err)?;

    let res = Object::new();
    let arr = Uint8Array::from(out_bytes.as_slice());
    Reflect::set(&res, &JsValue::from_str("rgba"), &arr)?;
    if let Some(alpha) = alpha_bytes {
        let alpha_arr = Uint8Array::from(alpha.as_slice());
        Reflect::set(&res, &JsValue::from_str("alpha"), &alpha_arr)?;
    }
    Reflect::set(&res, &JsValue::from_str("width"), &JsValue::from(ow as u32))?;
    Reflect::set(&res, &JsValue::from_str("height"), &JsValue::from(oh as u32))?;
    Reflect::set(
        &res,
        &JsValue::from_str("nodeStatsJson"),
        &JsValue::from_str(&telemetry.stats_json),
    )?;
    Reflect::set(
        &res,
        &JsValue::from_str("dot"),
        &JsValue::from_str(&telemetry.dot),
    )?;
    Reflect::set(
        &res,
        &JsValue::from_str("steps"),
        &JsValue::from(telemetry.steps as u32),
    )?;
    Ok(res.into())
}

/// Execute a dual-RGBA LMFlow YAML graph (Super-Resolution scale finish + detail enhancement).
#[wasm_bindgen]
pub fn run_dual_rgba_graph(
    yaml: &str,
    rgba: &[u8],
    width: u32,
    height: u32,
    sr_rgba: &[u8],
    sr_width: u32,
    sr_height: u32,
) -> std::result::Result<JsValue, JsValue> {
    let (out_bytes, ow, oh, telemetry) = run_dual_rgba_graph_inner(
        yaml,
        rgba,
        width as usize,
        height as usize,
        sr_rgba,
        sr_width as usize,
        sr_height as usize,
    )
    .map_err(map_err)?;

    let res = Object::new();
    let arr = Uint8Array::from(out_bytes.as_slice());
    Reflect::set(&res, &JsValue::from_str("rgba"), &arr)?;
    Reflect::set(&res, &JsValue::from_str("width"), &JsValue::from(ow as u32))?;
    Reflect::set(&res, &JsValue::from_str("height"), &JsValue::from(oh as u32))?;
    Reflect::set(
        &res,
        &JsValue::from_str("nodeStatsJson"),
        &JsValue::from_str(&telemetry.stats_json),
    )?;
    Reflect::set(
        &res,
        &JsValue::from_str("dot"),
        &JsValue::from_str(&telemetry.dot),
    )?;
    Reflect::set(
        &res,
        &JsValue::from_str("steps"),
        &JsValue::from(telemetry.steps as u32),
    )?;
    Ok(res.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_rgba(w: usize, h: usize) -> Vec<u8> {
        let mut buf = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                // Foreground bright circle on dark gradient background
                let dx = x as f32 - (w as f32 * 0.5);
                let dy = y as f32 - (h as f32 * 0.5);
                let inside = (dx * dx + dy * dy).sqrt() < (w.min(h) as f32 * 0.32);
                if inside {
                    buf[i] = 235;
                    buf[i + 1] = 160;
                    buf[i + 2] = 95;
                } else {
                    buf[i] = ((x * 255) / w.max(1)) as u8;
                    buf[i + 1] = ((y * 180) / h.max(1)) as u8;
                    buf[i + 2] = 90;
                }
                buf[i + 3] = 255;
            }
        }
        buf
    }

    #[test]
    fn pixelate_graph_end_to_end() {
        let w = 64;
        let h = 48;
        let rgba = synthetic_rgba(w, h);
        let yaml = r#"
executors:
  - { name: wasm, type: DelegatingExecutor }
nodes:
  - name: downsample
    kernel: StudioDownsample
    executor: wasm
    input_ports: [rgba]
    output_ports: [grid]
    options: { pixel_size: 8 }
  - name: quantize
    kernel: StudioPaletteQuantize
    executor: wasm
    input_ports: [grid]
    output_ports: [quantized]
    options: { palette: pico8, colors: 16, dither: true, dither_strength: 0.35 }
  - name: upscale
    kernel: StudioNearestUpscale
    executor: wasm
    input_ports: [quantized]
    output_ports: [out]
    options: { pixel_size: 8, target_width: 64, target_height: 48, grid_lines: 0.1 }
input_ports: [rgba]
output_ports: [out]
"#;
        let (out, ow, oh, tele) = run_rgba_graph_inner(yaml, &rgba, w, h).unwrap();
        assert_eq!((ow, oh), (w, h));
        assert_eq!(out.len(), w * h * 4);
        assert!(tele.dot.contains("downsample"));
        assert!(tele.dot.contains("quantize"));
        assert!(tele.dot.contains("upscale"));
        assert!(tele.stats_json.contains("StudioPaletteQuantize"));
    }

    #[test]
    fn cartoon_branch_and_merge_dag_end_to_end() {
        let w = 64;
        let h = 48;
        let rgba = synthetic_rgba(w, h);
        let yaml = r##"
executors:
  - { name: wasm, type: DelegatingExecutor }
nodes:
  - name: smooth
    kernel: StudioEdgeSmooth
    executor: wasm
    input_ports: [rgba]
    output_ports: [smoothed]
    options: { radius: 3, sigma_color: 30.0, passes: 2 }
  - name: cel
    kernel: StudioCelPosterize
    executor: wasm
    input_ports: [smoothed]
    output_ports: [cel_rgba]
    options: { levels: 6, saturation: 1.25 }
  - name: gray
    kernel: StudioRgbaToGray
    executor: wasm
    input_ports: [rgba]
    output_ports: [luma]
  - name: ink
    kernel: StudioEdgeInk
    executor: wasm
    input_ports: [luma]
    output_ports: [edges]
    options: { threshold: 24.0, edge_strength: 0.9, ink_width: 1 }
  - name: merge
    kernel: StudioCartoonMerge
    executor: wasm
    input_ports: [cel_rgba, edges]
    output_ports: [out]
    options: { ink_opacity: 0.92, ink_color: "#18181f" }
input_ports: [rgba]
output_ports: [out]
"##;
        let (out, ow, oh, tele) = run_rgba_graph_inner(yaml, &rgba, w, h).unwrap();
        assert_eq!((ow, oh), (w, h));
        assert_eq!(out.len(), w * h * 4);
        assert!(tele.stats_json.contains("StudioCartoonMerge"));
        // Verify ink edges darkened at least some boundary pixels relative to flat interior
        let dark_pixels = out
            .chunks_exact(4)
            .filter(|px| px[0] < 45 && px[1] < 45 && px[2] < 50)
            .count();
        assert!(dark_pixels > 20, "expected visible cartoon ink boundary, got {dark_pixels}");
    }

    #[test]
    fn matting_and_silhouette_shared_postprocess_graphs() {
        let w = 64;
        let h = 48;
        let rgba = synthetic_rgba(w, h);

        let pre_yaml = r#"
executors:
  - { name: wasm, type: DelegatingExecutor }
nodes:
  - name: preprocess
    kernel: StudioResizeNormalize
    executor: wasm
    input_ports: [rgba]
    output_ports: [tensor]
    options: { target_width: 32, target_height: 32, mean_r: 0.5, mean_g: 0.5, mean_b: 0.5, std_r: 0.5, std_g: 0.5, std_b: 0.5 }
input_ports: [rgba]
output_ports: [tensor]
"#;
        let (tensor, dims, _) = run_preprocess_graph_inner(pre_yaml, &rgba, w, h).unwrap();
        assert_eq!(dims, [1, 3, 32, 32]);
        assert_eq!(tensor.len(), 3 * 32 * 32);
        assert!(tensor.iter().all(|v| (-1.01..=1.01).contains(v)));

        // Synthetic soft circular matte (32x32)
        let mut matte = vec![0.0f32; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                let dx = x as f32 - 16.0;
                let dy = y as f32 - 16.0;
                let dist = (dx * dx + dy * dy).sqrt();
                matte[y * 32 + x] = ((11.0 - dist) / 3.0).clamp(0.0, 1.0);
            }
        }

        let matting_yaml = r#"
executors:
  - { name: wasm, type: DelegatingExecutor }
nodes:
  - name: upsample
    kernel: StudioMatteUpsample
    executor: wasm
    input_ports: [matte, rgba]
    output_ports: [soft_alpha]
    options: { auto_normalize: false, gamma: 1.0 }
  - name: refine
    kernel: StudioGuidedRefine
    executor: wasm
    input_ports: [rgba, soft_alpha]
    output_ports: [refined_alpha]
    options: { radius: 4, eps: 0.001, feather: 0.5 }
  - name: compose
    kernel: StudioMatteCompose
    executor: wasm
    input_ports: [rgba, refined_alpha]
    output_ports: [out]
    options: { bg_mode: transparent, decontaminate: true }
input_ports: [rgba, matte]
output_ports: [out]
"#;
        let (mat_out, _mat_alpha, mw, mh, mat_tele) =
            run_postprocess_graph_inner(matting_yaml, &rgba, w, h, &matte, 32, 32).unwrap();
        assert_eq!((mw, mh), (w, h));
        assert!(mat_tele.stats_json.contains("StudioGuidedRefine"));
        // Center is foreground opaque, corner is transparent
        let center_a = mat_out[((h / 2) * w + (w / 2)) * 4 + 3];
        let corner_a = mat_out[3];
        assert!(center_a > 230, "expected opaque foreground center, got {center_a}");
        assert!(corner_a < 25, "expected transparent background corner, got {corner_a}");

        // Hair-level silhouette shares upsample + refine and swaps only the tail node!
        let sil_yaml = r##"
executors:
  - { name: wasm, type: DelegatingExecutor }
nodes:
  - name: upsample
    kernel: StudioMatteUpsample
    executor: wasm
    input_ports: [matte, rgba]
    output_ports: [soft_alpha]
  - name: refine
    kernel: StudioGuidedRefine
    executor: wasm
    input_ports: [rgba, soft_alpha]
    output_ports: [refined_alpha]
    options: { radius: 4, eps: 0.001, feather: 0.5 }
  - name: silhouette
    kernel: StudioSilhouetteCompose
    executor: wasm
    input_ports: [refined_alpha]
    output_ports: [out]
    options: { fg_color: "#000000", bg_preset: "transparent", contrast: 1.0 }
input_ports: [rgba, matte]
output_ports: [out, refined_alpha]
"##;
        let (sil_out, sil_alpha, sw, sh, sil_tele) =
            run_postprocess_graph_inner(sil_yaml, &rgba, w, h, &matte, 32, 32).unwrap();
        assert_eq!((sw, sh), (w, h));
        assert_eq!(sil_alpha.as_ref().map(Vec::len), Some(w * h));
        assert!(sil_tele.stats_json.contains("StudioSilhouetteCompose"));
        let center = ((h / 2) * w + (w / 2)) * 4;
        assert_eq!(&sil_out[center..center + 3], &[0, 0, 0]);
        assert!(sil_out[center + 3] > 230);
        // Verify soft transitional alpha values exist (NOT hard binary!)
        let mid_alpha_count = sil_out
            .chunks_exact(4)
            .filter(|px| px[3] > 15 && px[3] < 240)
            .count();
        assert!(
            mid_alpha_count > 10,
            "expected preserved soft alpha edge pixels (no hard binarization), got {mid_alpha_count}"
        );
    }

    #[test]
    fn depth_bokeh_graph_end_to_end() {
        let (w, h) = (64, 48);
        let rgba = synthetic_rgba(w, h);
        // Synthetic depth map (32x32): center near (10.0), outer far (1.0)
        let mut raw_depth = vec![1.0f32; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                let dx = x as f32 - 16.0;
                let dy = y as f32 - 16.0;
                if dx * dx + dy * dy < 81.0 {
                    raw_depth[y * 32 + x] = 10.0;
                }
            }
        }
        let depth_yaml = r##"
executors:
  - { name: wasm, type: DelegatingExecutor }
nodes:
  - name: depth_norm
    kernel: StudioDepthNormalize
    executor: wasm
    input_ports: [rgba, matte]
    output_ports: [refined_alpha]
    options: { guided_radius: 3, eps: 0.002 }
  - name: bokeh
    kernel: StudioDepthBokeh
    executor: wasm
    input_ports: [rgba, refined_alpha]
    output_ports: [out]
    options: { focus_depth: 0.9, focus_range: 0.15, aperture: 8.0, bokeh_mode: "optical", highlight_boost: 0.35 }
input_ports: [rgba, matte]
output_ports: [out, refined_alpha]
"##;
        let (out, depth_u8, ow, oh, tele) =
            run_postprocess_graph_inner(depth_yaml, &rgba, w, h, &raw_depth, 32, 32).unwrap();
        assert_eq!((ow, oh), (w, h));
        let dmap = depth_u8.expect("depth map should be returned on refined_alpha");
        assert_eq!(dmap.len(), w * h);
        assert!(tele.stats_json.contains("StudioDepthNormalize"));
        assert!(tele.stats_json.contains("StudioDepthBokeh"));
        // Center is near (high depth), corner is far (low depth)
        let center_d = dmap[(h / 2) * w + (w / 2)];
        let corner_d = dmap[0];
        assert!(center_d > 200, "expected near center depth > 200, got {center_d}");
        assert!(corner_d < 60, "expected far corner depth < 60, got {corner_d}");
        assert_eq!(out.len(), w * h * 4);
    }

    #[test]
    fn super_res_graph_end_to_end() {
        let (w, h) = (32, 24);
        let rgba = synthetic_rgba(w, h);
        let pre_yaml = r#"
executors:
  - { name: wasm, type: DelegatingExecutor }
nodes:
  - name: tile_pre
    kernel: StudioSrTilePreprocess
    executor: wasm
    input_ports: [rgba]
    output_ports: [tensor]
    options: { tile_x: 0, tile_y: 0, tile_w: 16, tile_h: 16 }
input_ports: [rgba]
output_ports: [tensor]
"#;
        let (tensor, dims, _) = run_preprocess_graph_inner(pre_yaml, &rgba, w, h).unwrap();
        assert_eq!(dims, [1, 3, 16, 16]);
        assert!(tensor.iter().all(|v| (0.0..=1.0).contains(v)));

        // Simulated 4x AI output (128x96) downsampled to supersampled 2x (64x48) + detail enhanced
        let sr_rgba = synthetic_rgba(w * 4, h * 4);
        let post_yaml = r#"
executors:
  - { name: wasm, type: DelegatingExecutor }
nodes:
  - name: scale_finish
    kernel: StudioSrScaleFinish
    executor: wasm
    input_ports: [sr_rgba]
    output_ports: [sr_scaled]
    options: { target_width: 64, target_height: 48 }
  - name: detail_enhance
    kernel: StudioDetailEnhance
    executor: wasm
    input_ports: [rgba, sr_scaled]
    output_ports: [out]
    options: { sharpen: 0.3, natural_blend: 0.1 }
input_ports: [rgba, sr_rgba]
output_ports: [out]
"#;
        let (out, ow, oh, tele) =
            run_dual_rgba_graph_inner(post_yaml, &rgba, w, h, &sr_rgba, w * 4, h * 4).unwrap();
        assert_eq!((ow, oh), (64, 48));
        assert_eq!(out.len(), 64 * 48 * 4);
        assert!(tele.stats_json.contains("StudioSrScaleFinish"));
        assert!(tele.stats_json.contains("StudioDetailEnhance"));
    }
}
