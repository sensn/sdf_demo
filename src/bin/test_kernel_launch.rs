//! Headless-Runtime-Test: kompiliert den Raymarch-Kernel über CubeCL
//! (WGSL-Codegen) und führt einen echten Launch aus — ohne Fenster.
//! Fängt Compile-Fehler, die `cargo check` nicht sieht (Runtime-Codegen).

#[path = "../app_state.rs"]
mod app_state;
#[path = "../gpu_iced.rs"]
mod gpu_iced;
#[path = "../kernel/mod.rs"]
mod kernel;
#[path = "../sdf_preprocessor.rs"]
mod sdf_preprocessor;

use app_state::ApplicationState;
use gpu_iced::SdfPipeline;
use iced::widget::shader::Pipeline;
use std::sync::{Arc, Mutex};

#[tokio::main(flavor = "current_thread")]
async fn main() {
    // Headless-Instanz (kein Surface) — Adapter/Device wie im View.
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        flags: wgpu::InstanceFlags::empty(),
        backend_options: wgpu::BackendOptions::default(),
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
        display: None,
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .expect("Kein GPU-Adapter (headless)");
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("headless-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await
        .expect("Device-Anfrage fehlgeschlagen");

    // 🟢 Adapter/Device im OnceLock registrieren (SdfPipeline::new liest sie von dort).
    gpu_iced::set_wgpu_adapter(instance, adapter);

    // Pipeline ohne Surface initialisieren — kompiliert den Kernel.
    let width = 64u32;
    let height = 64u32;
    let mut pipeline = SdfPipeline::new(&device, &queue, wgpu::TextureFormat::Bgra8UnormSrgb);
    pipeline.resize(width, height);

    let state = Arc::new(Mutex::new(ApplicationState::default()));
    {
        let s = state.lock().unwrap();
        // Scene-Buffer (inkl. SDF-Grid) schreiben wie im Render-Loop.
        pipeline.write_state_buffers(&s);
        // Ein Kernel-Launch — triggert den CubeCL-Kernel-Compile (WGSL).
        pipeline.launch_kernel(width, height, &s, 0.0);
    }

    // Readback: Output-Buffer lesen und Pixel-Statistik prüfen.
    let pixels = pipeline
        .client
        .read_async(vec![pipeline.output_handle.clone()])
        .await
        .expect("Output-Readback fehlgeschlagen");

    let bytes = &pixels[0];
    let floats: &[f32] = bytemuck::cast_slice(bytes);
    let n = floats.len() / 3;
    let mut non_black = 0usize;
    let mut sum = 0.0f32;
    let mut max_v = 0.0f32;
    for px in 0..n {
        let (r, g, b) = (floats[3 * px], floats[3 * px + 1], floats[3 * px + 2]);
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum += lum;
        if lum > max_v {
            max_v = lum;
        }
        if lum > 0.01 {
            non_black += 1;
        }
    }
    let avg = sum / n as f32;
    println!(
        "Pixel: {n}, nicht-schwarz: {non_black} ({:.1}%), Ø-Luminanz: {avg:.4}, Max: {max_v:.3}",
        100.0 * non_black as f32 / n as f32
    );
    assert!(max_v > 0.05, "Output ist komplett schwarz — Kernel defekt?");

    // 🟢 GLOW v3: Emissives Material setzen und Glow-Messung prüfen.
    // Material 6 (Crystal Red, Slot 0) bekommt emissive=8 → der volumetrische
    // Glow (0.01/(d+0.02)·albedo·emissive) muss die Ø-Luminanz deutlich
    // anheben (Crystal steht bei (0,-1.8,0) vor der Kamera).
    let state_glow = Arc::new(Mutex::new({
        let mut s = ApplicationState::default();
        // Mat-Tab-Quelle: Material 6 emissive hoch.
        s.mats[6].emissive = 8.0;
        // Legacy-Quelle: Slot-0-Slider ebenfalls (max-Logik im Kernel).
        s.slot_emissive[0] = 8.0;
        s
    }));
    {
        let s = state_glow.lock().unwrap();
        pipeline.write_state_buffers(&s);
        pipeline.launch_kernel(width, height, &s, 0.0);
    }
    let pixels_glow = pipeline
        .client
        .read_async(vec![pipeline.output_handle.clone()])
        .await
        .expect("Glow-Readback fehlgeschlagen");
    let floats_glow: &[f32] = bytemuck::cast_slice(&pixels_glow[0]);
    let mut sum_glow = 0.0f32;
    let mut max_glow = 0.0f32;
    for px in 0..n {
        let (r, g, b) = (
            floats_glow[3 * px],
            floats_glow[3 * px + 1],
            floats_glow[3 * px + 2],
        );
        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum_glow += lum;
        if lum > max_glow {
            max_glow = lum;
        }
    }
    let avg_glow = sum_glow / n as f32;
    println!(
        "Glow-Test: Ø-Luminanz {avg_glow:.4} (Baseline {avg:.4}), Max: {max_glow:.3} — Delta {:+.4}",
        avg_glow - avg
    );
    assert!(
        avg_glow > avg * 1.15,
        "Glow wirkt nicht: Ø-Luminanz {avg:.4} → {avg_glow:.4} (erwartet +15%)"
    );

    println!("✅ Headless-Launch OK — Kernel kompilierte fehlerfrei (WGSL-Codegen)");
}
