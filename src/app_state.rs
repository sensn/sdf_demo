//! Geteilter Anwendungs-Zustand (CPU-seitig) + Packing in die GPU-Register.
//!
//! Die Struktur ist bewusst flach und `pub`: GUI (gui.rs), Input (input.rs)
//! und Render-Loop (render_loop.rs) greifen über `Arc<Mutex<ApplicationState>>`
//! auf dieselben Felder zu. Die `*_data()`-Methoden packen den State 1:1 in
//! die Tensor-4/5/6-Register-Arrays, die jede Frame per `queue.write_buffer`
//! in die cubecl-Buffer geschrieben werden.

use crate::gpu_iced::to_gpu;
/// Kompilierte Kernel-Register (Tensor 4/5/6) — Reihenfolge ist ABI mit
/// src/kernel.rs (env/arch/fold-Blöcke). NICHT umsortieren!
#[derive(Clone, Debug)]
pub struct ApplicationState {
    // 🟢 DYNAMISCHES SLOT-SYSTEM STATE
    pub current_selected_slot: usize,
    pub active_slots_count: f32,
    pub slot_types: Vec<f32>,
    pub slot_sizes: Vec<f32>,
    pub slot_offsets_x: Vec<f32>,
    pub slot_offsets_y: Vec<f32>, // 🟢 NEU: Jetzt als echter State-Vektor
    pub slot_offsets_z: Vec<f32>,
    pub slot_r: Vec<f32>,
    pub slot_g: Vec<f32>,
    pub slot_b: Vec<f32>,
    // 🟢 NEU: Die 4 parallelen Vektoren für das PBR-Modell
    pub slot_roughness: Vec<f32>,
    pub slot_metallic: Vec<f32>,
    pub slot_emissive: Vec<f32>,
    pub slot_specular: Vec<f32>,
    // 🟢 NEU: Rotations-Vektoren (Euler-Winkel in Radianten) pro Slot
    pub slot_rot_x: Vec<f32>,
    pub slot_rot_y: Vec<f32>,
    pub slot_rot_z: Vec<f32>,
    // Kamera
    pub cam_x: f32,
    pub cam_y: f32,
    pub cam_z: f32,
    pub cam_yaw: f32,
    pub cam_pitch: f32,

    // Bewegungs-Flags (WASD)
    pub w_pressed: bool,
    pub a_pressed: bool,
    pub s_pressed: bool,
    pub d_pressed: bool,
    // 🟢 NEU: Kamera hoch/runter (Q/E)
    pub q_pressed: bool,
    pub e_pressed: bool,

    // Licht & Schatten
    pub light_intensity: f32,
    pub ambient_strength: f32,
    pub enable_ao_mode: u32,
    pub current_shadow_mode: u32,
    pub enable_key: u32,
    pub enable_fill: u32,
    pub enable_rim: u32,
    pub dynamic_blend_factor: f32,

    // 🟢 TENSOR 4: Umwelt-Register (Environmental Control)
    pub key_light_x: f32,
    pub key_light_y: f32,
    pub key_light_z: f32,
    pub key_r: f32,
    pub key_g: f32,
    pub key_b: f32,
    pub bg_r: f32,
    pub bg_g: f32,
    pub bg_b: f32,
    // 🟢 NEU: Dedizierte Nebelfarbe für das App-State-Management
    pub fog_r: f32,
    pub fog_g: f32,
    pub fog_b: f32,

    pub fog_density: f32,
    pub fog_enabled: u32,
    
    

    // 🟢 TENSOR 5: Tempel-Architektur (data-driven)
    pub pillar_dist: f32,
    pub pillar_thick: f32,
    pub room_height: f32,
    pub ceiling_thick: f32,
    pub arch_radius: f32,
    pub arch_height: f32,
    pub decor_freq: f32,
    pub decor_depth: f32,
    pub decor_thick: f32,

    // 🟢 TENSOR 6: Unendliche Raumfaltung (modulo grid)
    pub cell_size: f32,
    pub fold_speed: f32,

    // 🟢 PARAM-GUI: Atmosphäre & Lighting (Env-Tab)
 // 🟢 NEU: Parameter-GUI Steuerung für den volumetrischen Nebel
    pub volumetric_fog_steps: u32,  // Nebel-Integrationsschritte (z.B. Default: 16)
    pub fog_density_falloff: f32,   // Höhenprofil-Falloff (z.B. Default: 0.08)
    pub min_height_falloff: f32,    // Minimale Dichte in der Höhe (z.B. Default: 0.1)
    pub max_optical_depth: f32,     // Grenzwert für Opazitäts-Abbruch (z.B. Default: 4.605)
    pub fog_sample_offset: f32,     // Sampling-Position im Segment (z.B. Default: 0.5)
    
    pub ao_iterations: u32,        // AO-Sampling-Iterationen (1..10)
    pub shadow_softness_k: f32,     // Weichheits-Konstante (1.0..64.0)

    // 🟢 PARAM-GUI: Infinite Repetition (Fold-Tab)
    pub pillar_spacing: f32,       // XZ-Wiederholungs-Abstand (2.0..20.0)
    pub pillar_height: f32,        // Pfeilerhöhe (1.0..10.0)

    // 🟢 PARAM-GUI: Materialien & Reflexionen (Mat-Tab)
    pub reflection_max_steps: u32,     // Sekundär-Schritte (8..64)
    pub reflection_roughness_gate: f32, // Aktivierungsschwelle (0.05..1.0)
    pub fresnel_strength_factor: f32,  // Reflexions-Stärke (0.0..1.0)
    pub pillar_roughness: f32,         // Pfeiler PBR (ID 1)

    // 🟢 SDF-OBJEKT-TENSOR: N Grid-Objekt-Slots (Analogie zum dynamischen
    // Slot-Mechanismus). Jeder Slot: Pfad zum gebackenen Grid (leer =
    // inaktiv) + Transform + Albedo/PBR. Parallele Vektoren, Index =
    // Slot-Index (0..MAX_SDF_OBJECTS).
    pub sdf_paths: Vec<String>,
    pub sdf_bytes: Vec<Option<Vec<u8>>>,
    pub sdf_active: Vec<bool>,
    pub sdf_sizes: Vec<f32>,
    pub sdf_center_x: Vec<f32>,
    pub sdf_center_y: Vec<f32>,
    pub sdf_center_z: Vec<f32>,
    pub sdf_rot_x: Vec<f32>,
    pub sdf_rot_y: Vec<f32>,
    pub sdf_rot_z: Vec<f32>,
    pub sdf_r: Vec<f32>,
    pub sdf_g: Vec<f32>,
    pub sdf_b: Vec<f32>,
    pub sdf_roughness: Vec<f32>,
    pub sdf_metallic: Vec<f32>,
    pub sdf_emissive: Vec<f32>,
    pub sdf_specular: Vec<f32>,
    pub current_selected_sdf_object: usize,

    // 🟢 PARAM-GUI: Objekt / Statue-Konfiguration (Obj-Tab)
    pub bounding_sphere_radius_offset: f32, // Proximity-Schranke (default 0.1)
    pub mesh_scale_factor: f32,             // Mesh-Normalisierung (0.1..1.0, default 0.8)

    // 🟢 MATERIAL_ID_FEATURE: Einheitliches Material-Register (MATERIAL_ID_FEATURE.md §2).
    // Index = mat_id (0..16); mat_id 0 = None. Jede Komponente liest ihr
    // Material aus dieser Tabelle: Arch 1..5, Slots 6..20, Grid-Objekte 21..24.
    pub mats: Vec<MaterialDef>,
    /// Aktuell in der GUI ausgewähltes Material (Mat-Tab Bibliothek).
    pub current_selected_material: usize,
    /// SDF-Grid-Objekte: Reflektions-Gate (mat_id 21..24, RenderSettings-Fallback).
    pub sdf_reflection_gate: f32,

    // 🟢 MATS v2 (Design wie Slot-Objekte):
    /// Zuweisung der 5 Arch-Komponenten: [Floor, Ceiling, Pillars, WallArches, Decor]
    /// → Index in `mats` (Default 1..5 = die 5 Arch-Stein-Materialien).
    pub arch_mat_ids: [usize; 5],
    /// Zuweisung pro Slot-Objekt (Index = Slot) → Material-Index (Default 6+i).
    pub slot_mat_assign: Vec<usize>,
    /// Zuweisung pro SDF-Grid-Objekt (Index = Grid-Slot) → Material-Index
    /// (Default: mat_id = 21+i — d.h. außerhalb der Bibliothek → Grid-Header-
    /// Fallback; sobald der User ein Material zuweist, gilt es einheitlich).
    pub sdf_mat_assign: Vec<usize>,
}

/// 🟢 MATERIAL_ID_FEATURE: Ein Material der Bibliothek (12 floats im MATS-Tensor).
#[derive(Clone, Debug)]
pub struct MaterialDef {
    pub name: String,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: f32,
    pub specular: f32,
    /// Per-Material Reflektions-Gate (0 = nie, 1 = immer reflektieren).
    pub reflection_gate: f32,
}

impl MaterialDef {
    pub fn default_grey() -> Self {
        Self {
            name: "Default Grey".to_string(),
            r: 0.55, g: 0.52, b: 0.50,
            roughness: 0.5, metallic: 0.0, emissive: 0.0,
            specular: 0.5, reflection_gate: 1.0,
        }
    }
}

impl Default for ApplicationState {
    fn default() -> Self {
        Self {
        // 
            current_selected_slot: 0,
            active_slots_count: 5.0,
            slot_types: vec![1.0, 2.0, 3.0, 0.0, 0.0],
            slot_sizes: vec![1.0, 1.0, 1.0, 1.0, 1.0],
            slot_offsets_x: vec![0.0, -1.8, 1.8, 0.0, 0.0],
            slot_offsets_y: vec![0.0,  0.0, 0.0, 0.0, 0.0], // 🟢 Initialisiert auf der Nullebene
            slot_offsets_z: vec![0.0, 0.0, 0.0, 1.8, -1.8],
            // Farb-Zuordnung (Rot, Grün, Blau, Weiß, Weiß)
            slot_r:         vec![1.0, 0.0, 0.0, 1.0, 1.0],
            slot_g:         vec![0.0, 1.0, 0.0, 1.0, 1.0],
            slot_b:         vec![0.0, 0.0, 1.0, 1.0, 1.0],
        
            // 🟢 NEU: PBR-Startwerte für die 5 Slots aus der Doc
            slot_roughness: vec![0.2, 0.5, 0.1, 0.5, 0.5], 
            slot_metallic:  vec![1.0, 0.0, 0.8, 0.0, 0.0], 
            slot_emissive:  vec![0.0, 0.0, 0.0, 0.0, 0.0],
            slot_specular:  vec![1.0, 0.5, 1.0, 0.5, 0.5],
            // 🟢 NEU: Rotation (Euler-Winkel in Radianten) — initial 0
            slot_rot_x: vec![0.0, 0.0, 0.0, 0.0, 0.0],
            slot_rot_y: vec![0.0, 0.0, 0.0, 0.0, 0.0],
            slot_rot_z: vec![0.0, 0.0, 0.0, 0.0, 0.0],
            // ... restliche Felder ...
            cam_x: 0.0,
            cam_y: 0.0,
            cam_z: -5.0,
            cam_yaw: 0.0,
            cam_pitch: 0.0,
            w_pressed: false,
            a_pressed: false,
            s_pressed: false,
            d_pressed: false,
            q_pressed: false,
            e_pressed: false,
            light_intensity: 1.0,
            ambient_strength: 0.1,
            enable_ao_mode: 1,
            current_shadow_mode: 1,
            enable_key: 1,
            enable_fill: 1,
            enable_rim: 1,
            dynamic_blend_factor: 0.5,

            // 🟢 TENSOR 4: Umwelt-Defaults (Blueprint: Environmental Control Tensor)
            key_light_x: 4.0,
            key_light_y: 7.0,
            key_light_z: -4.0,
            key_r: 1.00,
            key_g: 0.95,
            key_b: 0.85,
            bg_r: 0.35,
            bg_g: 0.45,
            bg_b: 0.60,
            fog_density: 0.5,
            // Original-Kernel hatte keinen Nebel-Block → default AUS,
            // damit die Szene exakt wie das Original aussieht.
            fog_enabled: 0,

            // 🟢 TENSOR 5: Tempel-Architektur-Defaults
            pillar_dist: 5.0,
            pillar_thick: 0.6,
            room_height: 3.0,
            ceiling_thick: 0.1,
            arch_radius: 3.2,
            arch_height: 1.0,
            decor_freq: 2.0,
            decor_depth: 0.03,
            decor_thick: 0.01,

            // 🟢 TENSOR 6: Raumfaltungs-Defaults
            cell_size: 10.0,
            fold_speed: 1.0,

          
            // 🟢 NEU: Standard-Nebelfarbe (z.B. ein neutrales Grauweiß/Nebelgrau)
            fog_r: 0.7,
            fog_g: 0.7,
            fog_b: 0.7,

            // 🟢 PARAM-GUI: Atmosphäre & Lighting-Defaults
            volumetric_fog_steps: 16,
            fog_density_falloff: 0.08,
            
            // 🟢 NEU: Die neuen erweiterten Nebel-Parameter
            min_height_falloff: 0.1,      // Verhindert das komplette Verschwinden in der Höhe
            max_optical_depth: 4.605,     // Entspricht ~1% Restlicht (optimaler Abbruchwert)
            fog_sample_offset: 0.5,       // Standard-Raymarching (Mitte des Segments)

            ao_iterations: 5,
            shadow_softness_k: 8.0,

            // 🟢 PARAM-GUI: Infinite Repetition-Defaults
            pillar_spacing: 6.0,
            pillar_height: 4.0,

            // 🟢 PARAM-GUI: Materialien & Reflexionen-Defaults
            reflection_max_steps: 32,
            reflection_roughness_gate: 0.25,
            fresnel_strength_factor: 0.35,
            pillar_roughness: 0.8,

            // 🟢 SDF-OBJEKT-TENSOR-Defaults: Slot 1 = Statue (Ex-Verhalten
            // 1:1 erhalten: Zentrum (0,-1.4,0), Größe 4.0, Albedo
            // (0.85,0.7,0.3), roughness 0.35, metallic 0.8). Slots 2..4 inaktiv.
            sdf_paths: vec![
                "assets/statue.obj".to_string(),
                String::new(),
                String::new(),
                String::new(),
            ],
            sdf_bytes: vec![
    #[cfg(target_arch = "wasm32")]
    Some(include_bytes!("../assets/statue.obj").to_vec()),
    #[cfg(not(target_arch = "wasm32"))]
    None,
    None,
    None,
    None,
],
            sdf_active: vec![true, false, false, false],
            sdf_sizes: vec![4.0, 4.0, 4.0, 4.0],
            sdf_center_x: vec![0.0, 3.0, -3.0, 0.0],
            sdf_center_y: vec![-1.4, -1.4, -1.4, -1.4],
            sdf_center_z: vec![0.0, 0.0, 0.0, 3.0],
            sdf_rot_x: vec![0.0, 0.0, 0.0, 0.0],
            sdf_rot_y: vec![0.0, 0.0, 0.0, 0.0],
            sdf_rot_z: vec![0.0, 0.0, 0.0, 0.0],
            sdf_r: vec![0.85, 0.7, 0.6, 0.6],
            sdf_g: vec![0.7, 0.8, 0.7, 0.7],
            sdf_b: vec![0.3, 0.85, 0.75, 0.75],
            sdf_roughness: vec![0.35, 0.4, 0.4, 0.4],
            sdf_metallic: vec![0.8, 0.3, 0.3, 0.3],
            sdf_emissive: vec![0.0, 0.0, 0.0, 0.0],
            sdf_specular: vec![0.5, 0.5, 0.5, 0.5],
            current_selected_sdf_object: 0,

            // 🟢 PARAM-GUI: Objekt / Statue-Konfiguration-Defaults
            bounding_sphere_radius_offset: 0.1,
            mesh_scale_factor: 0.8,

            // 🟢 MATERIAL_ID_FEATURE: Default-Bibliothek (MATERIAL_ID_FEATURE.md §2.6).
            // Index 0 = None (ungenutzt); 1..5 Arch; 6..8 Slot-Defaults;
            // 9..20 Default Grey; 21..24 Statue Gold.
            mats: default_material_library(),
            current_selected_material: 1,
            sdf_reflection_gate: 0.25,

            // 🟢 MATS v2: Arch liest Floor/Ceiling/Pillars/WallArches/Decor aus
            // Material 1..5 (Stein-Defaults), Slots aus 6+i, Grid via Header.
            arch_mat_ids: [1, 2, 3, 4, 5],
            slot_mat_assign: (0..15).map(|i| 6 + i).collect(),
            sdf_mat_assign: (0..4).map(|i| 21 + i).collect(),
        }
    }
}

/// 🟢 MATERIAL_ID_FEATURE: Standard-Materialbibliothek (16 Einträge).
pub fn default_material_library() -> Vec<MaterialDef> {
    let mut m = Vec::with_capacity(16);
    m.push(MaterialDef::default_grey()); // mat_id 0 = None
    // mat_id 1..5: Arch-Komponenten (Stein-Optik wie bisher hardcodiert).
    for (name, r, g, b) in [
        ("Floor Stone", 0.7, 0.7, 0.7),
        ("Ceiling Stone", 0.7, 0.7, 0.7),
        ("Pillar Stone", 0.7, 0.7, 0.7),
        ("Wall Arch", 0.7, 0.7, 0.7),
        ("Decor", 0.7, 0.7, 0.7),
    ] {
        m.push(MaterialDef {
            name: name.to_string(),
            r, g, b,
            roughness: 0.8, metallic: 0.0, emissive: 0.0,
            specular: 0.2, reflection_gate: 0.25,
        });
    }
    // mat_id 6..8: Alte Slot-Defaults (Crystal/Gyroid/Torus).
    for (name, r, g, b, rough, metal, spec) in [
        ("Crystal Red", 1.0, 0.0, 0.0, 0.2, 1.0, 1.0),
        ("Gyroid Green", 0.0, 1.0, 0.0, 0.5, 0.0, 0.5),
        ("Torus Blue", 0.0, 0.0, 1.0, 0.1, 0.8, 1.0),
    ] {
        m.push(MaterialDef {
            name: name.to_string(),
            r, g, b,
            roughness: rough, metallic: metal, emissive: 0.0,
            specular: spec, reflection_gate: 0.25,
        });
    }
    // mat_id 9..20: Default Grey.
    while m.len() < 21 {
        m.push(MaterialDef::default_grey());
    }
    // mat_id 21..24: Statue Gold (alte Statue-Defaults).
    for i in 0..4 {
        m.push(MaterialDef {
            name: format!("Statue {}", i + 1),
            r: 0.85, g: 0.7, b: 0.3,
            roughness: 0.35, metallic: 0.8, emissive: 0.0,
            specular: 0.5, reflection_gate: 0.25,
        });
    }
    m
}

use crate::kernel::{
    ArchParamsLaunch, CameraSettingsLaunch, EnvSettingsLaunch, FoldParamsLaunch,
    GpuVec3Launch, RenderSettingsLaunch,
};
// 🟢 Bringe den zentralen Typ-Alias in den Scope (Passe den Pfad ggf. an deine Struktur an)
 use crate::gpu_iced::GpuFloat;
use std::sync::Arc;


impl ApplicationState {
    /// Kamera-Struct (params5): Position + Yaw/Pitch als 16-Byte-Alignment-Struct.
  pub fn camera_launch(&self) -> CameraSettingsLaunch<GpuFloat> {
        CameraSettingsLaunch::<GpuFloat> {
            position: GpuVec3Launch {
                // Wenn deine State-Variablen (cam_x, etc.) normale f32 sind,
                // mappen sie direkt ohne Cast, solange GpuFloat = f32 ist.
                x: to_gpu(self.cam_x),
                y: to_gpu(self.cam_y),
                z: to_gpu(self.cam_z),
                _pad: to_gpu(0.0_f32), // Verhindert future-incompatibility Warnungen
            },
            yaw: to_gpu(self.cam_yaw),
            pitch: to_gpu(self.cam_pitch),
        }
    }
    /// Slots-Tensor: Packt alle parallelen Slot-Vektoren in das vom 
    /// Kernel erwartete Interleaved-Format [Typ, Größe, X, Z, ...].
     /// Slots-Tensor: Packt alle parallelen Slot-Vektoren in das vom 
    /// Kernel erwartete 8er-Stride Interleaved-Format [Typ, Größe, X, Y, Z, R, G, B, ...].
    /// Slots-Tensor: Packt alle 8 CPU-Kanäle dynamisch und ohne Abstraktionsverlust
    /// in das vom Kernel geforderte Stride-8 Interleaved Format.
  /// Packt Slots, Materials und Rotations in einen einzigen, zusammenhängenden f32-Buffer (Größe: 1500 f32s)
pub fn scene_data(&self) -> Vec<GpuFloat> {
    const MAX_SLOTS: usize = 100;
    
    // Gesamtgröße: (100 * 8) + (100 * 4) + (100 * 3) = 1500 Elemente
    const TOTAL_SIZE: usize = (MAX_SLOTS * 8) + (MAX_SLOTS * 4) + (MAX_SLOTS * 3);
    
    // Mit typisierten Nullen vorinitialisieren (GpuFloat)
    let mut packed_data = vec![to_gpu(0.0_f32); TOTAL_SIZE];
    
    // Exakte Start-Offsets im Ziel-Array definieren
    let slots_offset = 0;
    let materials_offset = MAX_SLOTS * 8;                  // Index 800
    let rotations_offset = materials_offset + (MAX_SLOTS * 4); // Index 1200

    // Schleife über alle aktuell existierenden CPU-Einträge (maximal bis MAX_SLOTS)
    for i in 0..self.slot_types.len() {
        if i >= MAX_SLOTS { break; }

        // 1. SKALARE & POSITIONS-SLOTS PACKEN (Stride 8)
        let s_base = slots_offset + (i * 8);
        packed_data[s_base]     = to_gpu(self.slot_types[i]);      // Typ
        packed_data[s_base + 1] = to_gpu(self.slot_sizes[i]);      // Größe (Scale)
        packed_data[s_base + 2] = to_gpu(self.slot_offsets_x[i]);  // Position X
        packed_data[s_base + 3] = to_gpu(self.slot_offsets_y[i]);  // Position Y
        packed_data[s_base + 4] = to_gpu(self.slot_offsets_z[i]);  // Position Z
        packed_data[s_base + 5] = to_gpu(self.slot_r[i]);          // Farbe R
        packed_data[s_base + 6] = to_gpu(self.slot_g[i]);          // Farbe G
        packed_data[s_base + 7] = to_gpu(self.slot_b[i]);          // Farbe B

        // 2. MATERIALIEN PACKEN (Stride 4)
        let m_base = materials_offset + (i * 4);
        packed_data[m_base]     = to_gpu(self.slot_roughness[i]);
        packed_data[m_base + 1] = to_gpu(self.slot_metallic[i]);
        packed_data[m_base + 2] = to_gpu(self.slot_emissive[i]);
        packed_data[m_base + 3] = to_gpu(self.slot_specular[i]);

        // 3. ROTATIONEN PACKEN (Stride 3)
        // 🟢 FIX: Deklaration von r_base wieder hinzugefügt!
        let r_base = rotations_offset + (i * 3);
        packed_data[r_base]     = to_gpu(*self.slot_rot_x.get(i).unwrap_or(&0.0_f32));
        packed_data[r_base + 1] = to_gpu(*self.slot_rot_y.get(i).unwrap_or(&0.0_f32));
        packed_data[r_base + 2] = to_gpu(*self.slot_rot_z.get(i).unwrap_or(&0.0_f32));
    }

    // 🟢 SDF-OBJEKT-TENSOR: Das gebackene Grid hängt NICHT mehr am
    // Mega-Scene-Buffer — es lebt im separaten Objekt-Tensor
    // (siehe sdf_objects_data()). Die Größe ist wieder 1500 f32.
    packed_data
}

/// 🟢 OPTIMIZATION 1: Slots separat packen (Stride 8 → Flat-F32-Buffer).
/// Ersetzt `scene_data()` + Offsets zugunsten eines eigenen GPU-Buffers.
pub fn slots_data(&self) -> Vec<GpuFloat> {
    const MAX_SLOTS: usize = 100;
    let mut packed = vec![to_gpu(0.0_f32); MAX_SLOTS * 8];
    for i in 0..self.slot_types.len() {
        if i >= MAX_SLOTS { break; }
        let base = i * 8;
        packed[base]     = to_gpu(self.slot_types[i]);
        packed[base + 1] = to_gpu(self.slot_sizes[i]);
        packed[base + 2] = to_gpu(self.slot_offsets_x[i]);
        packed[base + 3] = to_gpu(self.slot_offsets_y[i]);
        packed[base + 4] = to_gpu(self.slot_offsets_z[i]);
        packed[base + 5] = to_gpu(self.slot_r[i]);
        packed[base + 6] = to_gpu(self.slot_g[i]);
        packed[base + 7] = to_gpu(self.slot_b[i]);
    }
    packed
}

/// 🟢 OPTIMIZATION 1: Materialien separat packen (Stride 4 → Flat-F32-Buffer).
pub fn materials_data(&self) -> Vec<GpuFloat> {
    const MAX_SLOTS: usize = 100;
    let mut packed = vec![to_gpu(0.0_f32); MAX_SLOTS * 4];
    for i in 0..self.slot_types.len() {
        if i >= MAX_SLOTS { break; }
        let base = i * 4;
        packed[base]     = to_gpu(self.slot_roughness[i]);
        packed[base + 1] = to_gpu(self.slot_metallic[i]);
        packed[base + 2] = to_gpu(self.slot_emissive[i]);
        packed[base + 3] = to_gpu(self.slot_specular[i]);
    }
    packed
}

/// 🟢 OPTIMIZATION 1: Rotationen separat packen (Stride 3 → Flat-F32-Buffer).
///
/// 🟢 OPTIMIZATION A (FPS): Statt 3 Euler-Winkeln pro Slot werden die **9 floats
/// der inversen 3×3-Rotationsmatrix** (Row-major, R⁻¹ = Rz⁻¹·Ry⁻¹·Rx⁻¹) auf der
/// CPU vorberechnet. Der Kernel ersetzt damit 6 sin/cos pro Slot × pro
/// SDF-Auswertung durch 9 FMA-Multiplies (siehe OPTIMIZATION_STRATEGY.md).
/// Layout: [m00 m01 m02 | m10 m11 m12 | m20 m21 m22] pro Slot (Stride 9).
pub fn rotations_data(&self) -> Vec<GpuFloat> {
    const MAX_SLOTS: usize = 100;
    const ROT_STRIDE: usize = 9;
    let mut packed = vec![to_gpu(0.0_f32); MAX_SLOTS * ROT_STRIDE];
    // Identität als Default (Slot inaktiv → ungenutzt, aber sicher).
    for slot in 0..MAX_SLOTS {
        let base = slot * ROT_STRIDE;
        packed[base]     = to_gpu(1.0_f32);
        packed[base + 4] = to_gpu(1.0_f32);
        packed[base + 8] = to_gpu(1.0_f32);
    }
    for i in 0..self.slot_types.len() {
        if i >= MAX_SLOTS { break; }
        let base = i * ROT_STRIDE;
        let rx = *self.slot_rot_x.get(i).unwrap_or(&0.0_f32);
        let ry = *self.slot_rot_y.get(i).unwrap_or(&0.0_f32);
        let rz = *self.slot_rot_z.get(i).unwrap_or(&0.0_f32);

        // Euler-Winkel (identische Konvention wie der alte Kernel-Code:
        // inverse Rotation Z → Y → X rückwärts).
        let (cx, sx) = (rx.cos(), rx.sin());
        let (cy, sy) = (ry.cos(), ry.sin());
        let (cz, sz) = (rz.cos(), rz.sin());

        // Kernel-Mathe (vor Optimierung A), Schritt für Schritt:
        //   Z:  rx1 =  x*cz + y*sz ;  ry1 = -x*sz + y*cz
        //   Y:  rx2 = rx1*cy - z*sy ;  rz2 = rx1*sy + z*cy
        //   X:  ry3 = ry1*cx + rz2*sx ;  rz3 = -ry1*sx + rz2*cx
        // Kombinierte Matrix M = X·Y·Z (v' = M·v liefert exakt (rx2, ry3, rz3)),
        // verifiziert gegen 90°-Einzelachsenrotationen (siehe OPTIMIZATION_STRATEGY.md):
        let m00 = cz * cy;
        let m01 = sz * cy;
        let m02 = -sy;
        let m10 = cz * sy * sx - sz * cx;
        let m11 = cz * cx + sz * sy * sx;
        let m12 = cy * sx;
        let m20 = sz * sx + cz * sy * cx;
        let m21 = sz * sy * cx - cz * sx;
        let m22 = cy * cx;

        packed[base]     = to_gpu(m00);
        packed[base + 1] = to_gpu(m01);
        packed[base + 2] = to_gpu(m02);
        packed[base + 3] = to_gpu(m10);
        packed[base + 4] = to_gpu(m11);
        packed[base + 5] = to_gpu(m12);
        packed[base + 6] = to_gpu(m20);
        packed[base + 7] = to_gpu(m21);
        packed[base + 8] = to_gpu(m22);
    }
    packed
}

/// 🟢 SDF-OBJEKT-TENSOR: Packt die N Grid-Objekt-Slots in den separaten
/// Objekt-Tensor. Layout (doc/feature/SDF_OBJECT_TENSOR.md):
/// `[ Header 0 (Stride 24) ]…[ Header N-1 ][ Grid 0 (64³) ]…[ Grid N-1 ]`
///
/// Header (f32): active, res, size, pad, center(3)+pad, rot(3)+pad,
/// albedo(3)+roughness, metallic+emissive+specular+pad.
/// Grids kommen aus dem Prozess-Cache (`get_or_bake_grid`) — leere/
/// inaktive Slots schreiben ein "weit weg"-Grid (d = 1e6).
pub fn sdf_objects_data(&self) -> Vec<GpuFloat> {
    use crate::gpu_iced::{MAX_SDF_OBJECTS, SDF_HEADER_STRIDE, SDF_GRID_COUNT};

    const N: usize = MAX_SDF_OBJECTS;
    let grid_count = SDF_GRID_COUNT;
    let total = N * SDF_HEADER_STRIDE + N * grid_count;
    let mut packed = vec![to_gpu(0.0_f32); total];

    // Leeres "weit weg"-Grid für inaktive Slots (prozessweit geteilt).
    static EMPTY_GRID: std::sync::OnceLock<Arc<Vec<f32>>> = std::sync::OnceLock::new();
    let empty = EMPTY_GRID.get_or_init(|| Arc::new(vec![1.0e6_f32; grid_count]));

       let mut grids: Vec<Arc<Vec<f32>>> = Vec::with_capacity(N);
    for slot in 0..N {
        let path = self.sdf_paths.get(slot).map(|s| s.as_str()).unwrap_or("");
        let scale = self.mesh_scale_factor;
        if !path.is_empty() && self.sdf_active.get(slot).copied().unwrap_or(false) {
            if let Some(Some(bytes)) = self.sdf_bytes.get(slot) {
                grids.push(crate::sdf_preprocessor::get_or_bake_grid_from_bytes(
                    path, bytes, scale,
                ));
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                grids.push(crate::sdf_preprocessor::get_or_bake_grid(path, scale));

                #[cfg(target_arch = "wasm32")]
                grids.push(empty.clone());
            }
        } else {
            grids.push(empty.clone());
        }
    }


    for slot in 0..N {
        // --- Header (Stride 24) ---
        let hdr = slot * SDF_HEADER_STRIDE;
        let active = self.sdf_active.get(slot).copied().unwrap_or(false)
            && !self.sdf_paths.get(slot).map(|s| s.is_empty()).unwrap_or(true);
        packed[hdr]     = if active { to_gpu(1.0) } else { to_gpu(0.0) };
        packed[hdr + 1] = to_gpu(crate::gpu_iced::SDF_GRID_RES as f32); // res
        packed[hdr + 2] = to_gpu(*self.sdf_sizes.get(slot).unwrap_or(&4.0));
        packed[hdr + 3] = to_gpu(0.0); // pad
        packed[hdr + 4] = to_gpu(*self.sdf_center_x.get(slot).unwrap_or(&0.0));
        packed[hdr + 5] = to_gpu(*self.sdf_center_y.get(slot).unwrap_or(&0.0));
        packed[hdr + 6] = to_gpu(*self.sdf_center_z.get(slot).unwrap_or(&0.0));
        packed[hdr + 7] = to_gpu(0.0); // pad
        packed[hdr + 8]  = to_gpu(*self.sdf_rot_x.get(slot).unwrap_or(&0.0));
        packed[hdr + 9]  = to_gpu(*self.sdf_rot_y.get(slot).unwrap_or(&0.0));
        packed[hdr + 10] = to_gpu(*self.sdf_rot_z.get(slot).unwrap_or(&0.0));
        packed[hdr + 11] = to_gpu(0.0); // pad
        packed[hdr + 12] = to_gpu(*self.sdf_r.get(slot).unwrap_or(&0.85));
        packed[hdr + 13] = to_gpu(*self.sdf_g.get(slot).unwrap_or(&0.7));
        packed[hdr + 14] = to_gpu(*self.sdf_b.get(slot).unwrap_or(&0.3));
        packed[hdr + 15] = to_gpu(*self.sdf_roughness.get(slot).unwrap_or(&0.35));
        packed[hdr + 16] = to_gpu(*self.sdf_metallic.get(slot).unwrap_or(&0.8));
        packed[hdr + 17] = to_gpu(*self.sdf_emissive.get(slot).unwrap_or(&0.0));
        packed[hdr + 18] = to_gpu(*self.sdf_specular.get(slot).unwrap_or(&0.5));
        // 19..23 pad — bleiben 0 (vec-initialisiert)
    }

    // --- Grids hinter den Headern ---
    for slot in 0..N {
        let g_base = N * SDF_HEADER_STRIDE + slot * grid_count;
        let grid = &grids[slot];
        for (k, val) in grid.iter().enumerate() {
            packed[g_base + k] = to_gpu(*val);
        }
    }

    packed
}

    /// 🟢 MATS v2: MATS-Tensor packen — Bibliothek dynamisch (12 floats pro
    /// Material), aufgerundet auf Vielfache von 12. Slot-Assignments (mat_id
    /// 6..20) und Arch-Gate-Fallbacks reisen in ArchParams/RenderSettings.
    /// Layout pro Material: [r,g,b, rough,metal,emiss,spec, gate,
    /// glow_r,glow_g,glow_b, pad]; glow_rgb = albedo·emissive (CPU-precompute).
    ///
    /// 🟢 GLOW-BRIDGE: Für Slot-Objekte (mat_id 6..20) ist die GUI-Quelle der
    /// Wahrheit der Legacy-`materials`-Tensor (slot_*-Slider im Obj-Tab).
    /// Dessen Werte werden hier in die MATS-Einträge gemischt — Glow/PBR der
    /// Slots reagieren damit BOTH auf die Slot-Slider UND die Mat-Tab-Edits.
    /// Blend: MATS-Wert, falls der User ihn im Mat-Tab geändert hat, sonst
    /// der Slot-Slider-Wert. Praktisch: MATS gewinnt bei Albedo/PBR, der
    /// Slot-emissive-Slider gewinnt beim Glow (max + additive Mischung).
    pub fn mats_data(&self) -> Vec<GpuFloat> {
        let n_mats = self.mats.len().max(1);
        let count = n_mats * crate::gpu_iced::MATS_STRIDE;
        let mut packed = vec![to_gpu(0.0_f32); count];
        for (id, mat) in self.mats.iter().enumerate() {
            let base = id * crate::gpu_iced::MATS_STRIDE;
            packed[base]     = to_gpu(mat.r);
            packed[base + 1] = to_gpu(mat.g);
            packed[base + 2] = to_gpu(mat.b);
            packed[base + 3] = to_gpu(mat.roughness);
            packed[base + 4] = to_gpu(mat.metallic);
            packed[base + 5] = to_gpu(mat.emissive);
            packed[base + 6] = to_gpu(mat.specular);
            packed[base + 7] = to_gpu(mat.reflection_gate);
            packed[base + 8] = to_gpu(mat.r * mat.emissive);
            packed[base + 9] = to_gpu(mat.g * mat.emissive);
            packed[base + 10] = to_gpu(mat.b * mat.emissive);
            packed[base + 11] = to_gpu(0.0_f32); // pad
        }
        // 🟢 GLOW-BRIDGE (Slots): slot_emissive (Obj-Tab-Slider) → MATS.
        for i in 0..self.slot_types.len().min(15) {
            let mat_id = *self.slot_mat_assign.get(i).unwrap_or(&(6 + i));
            if mat_id >= n_mats { continue; }
            let emiss = self.slot_emissive.get(i).copied().unwrap_or(0.0);
            if emiss <= 0.0 { continue; }
            let base = mat_id * crate::gpu_iced::MATS_STRIDE;
            // Glow-Farbe aus dem Slot-Albedo (slot_r/g/b) × emissive.
            let sr = self.slot_r.get(i).copied().unwrap_or(1.0);
            let sg = self.slot_g.get(i).copied().unwrap_or(1.0);
            let sb = self.slot_b.get(i).copied().unwrap_or(1.0);
            // Emissive: MAX aus Mat-Tab und Slot-Slider (beide Quellen wirken).
            let mat_emiss = self.mats[mat_id].emissive;
            let e = emiss.max(mat_emiss);
            packed[base + 5] = to_gpu(e);
            packed[base + 8]  = to_gpu(sr * e);
            packed[base + 9]  = to_gpu(sg * e);
            packed[base + 10] = to_gpu(sb * e);
        }
        packed
    }

    /// 🟢 MATERIAL_ID_FEATURE: Bibliothek als Textformat speichern/laden
    /// (1 Zeile pro Material: name|r,g,b,rough,metal,emiss,spec,gate —
    /// ohne serde-Dependency, robust, Menschen-lesbar).
    pub fn materials_to_text(&self) -> String {
        let mut out = String::new();
        for mat in &self.mats {
            out.push_str(&format!(
                "{}|{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}\n",
                mat.name.replace('|', "_"),
                mat.r, mat.g, mat.b,
                mat.roughness, mat.metallic, mat.emissive,
                mat.specular, mat.reflection_gate
            ));
        }
        out
    }

    pub fn materials_from_text(&mut self, text: &str) {
        let mut mats = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() { continue; }
            let (name, vals) = match line.split_once('|') {
                Some(nv) => nv,
                None => continue,
            };
            let v: Vec<f32> = vals
                .split(',')
                .filter_map(|s| s.trim().parse::<f32>().ok())
                .collect();
            if v.len() < 8 { continue; }
            mats.push(MaterialDef {
                name: name.to_string(),
                r: v[0], g: v[1], b: v[2],
                roughness: v[3], metallic: v[4], emissive: v[5],
                specular: v[6], reflection_gate: v[7],
            });
        }
        if !mats.is_empty() {
            self.mats = mats;
            // 🟢 MATS v2: Assignments auf neue Bibliotheksgröße klemmen.
            let n = self.mats.len();
            for a in self.arch_mat_ids.iter_mut() {
                *a = (*a).min(n - 1);
            }
            for a in self.slot_mat_assign.iter_mut() {
                *a = (*a).min(n - 1);
            }
            for a in self.sdf_mat_assign.iter_mut() {
                *a = (*a).min(n - 1);
            }
        }
    }

    /// Umwelt-Struct (ersetzt Tensor 4 / env_data()[16]): Licht, Farben, Nebel.
    /// fog_enabled als u32-Flag 0/1 (params3) statt f32.
   pub fn env_launch(&self) -> EnvSettingsLaunch<GpuFloat> {
        EnvSettingsLaunch::<GpuFloat> {
            key_light_pos: GpuVec3Launch {
                x: to_gpu(self.key_light_x),
                y: to_gpu(self.key_light_y),
                z: to_gpu(self.key_light_z),
                _pad: to_gpu(0.0_f32),
            },
            light_intensity: to_gpu(self.light_intensity),
            key_color: GpuVec3Launch {
                x: to_gpu(self.key_r),
                y: to_gpu(self.key_g),
                z: to_gpu(self.key_b),
                _pad: to_gpu(0.0_f32),
            },
            ambient_strength: to_gpu(self.ambient_strength),
            bg_color: GpuVec3Launch {
                x: to_gpu(self.bg_r),
                y: to_gpu(self.bg_g),
                z: to_gpu(self.bg_b),
                _pad: to_gpu(0.0_f32),
            },
            // 🟢 KORREKTUR: Typparameter auf GpuFloat umgestellt
            fog_color: GpuVec3Launch::<GpuFloat> {
                x: to_gpu(self.fog_r),
                y: to_gpu(self.fog_g),
                z: to_gpu(self.fog_b),
                _pad: to_gpu(0.0_f32),
            },
            fog_density: to_gpu(self.fog_density),
            // Ein Boolean bleibt im Host-Struct erhalten, da CubeLaunch ihn für den Verzweigungs-Zustand mappt
            fog_enabled: self.fog_enabled, 
            
            // 🟢 PARAM-GUI: Atmosphäre & Lighting
            volumetric_fog_steps: self.volumetric_fog_steps, // bleibt Ganzzahl (u32/i32)
            fog_density_falloff: to_gpu(self.fog_density_falloff),
            
            // 🟢 NEU: Die erweiterten Nebelsteuerungsparameter übergeben
            min_height_falloff: to_gpu(self.min_height_falloff),
            max_optical_depth: to_gpu(self.max_optical_depth),
            fog_sample_offset: to_gpu(self.fog_sample_offset),
            
            ao_iterations: self.ao_iterations, // bleibt Ganzzahl
            shadow_softness_k: to_gpu(self.shadow_softness_k),
        }
    }

    /// Architektur-Struct (ersetzt Tensor 5 / arch_data()[12]).
    pub fn arch_launch(&self) -> ArchParamsLaunch<GpuFloat> {
        // 🟢 MATS v2 (Design wie Slots): mat_id-Assignments als 5 x 12 floats
        // in den Arch-Params — der Kernel liest PBR/Glow/Gate fuer die
        // Architektur direkt aus ArchParams (kein separater MATS-Lookup mehr).
        let mut arch_mats = [[0.0_f32; 12]; 5];
        for (comp, mat_id) in arch_mats.iter_mut().zip(self.arch_mat_ids.iter()) {
            if let Some(mat) = self.mats.get(*mat_id) {
                for (dst, src) in comp.iter_mut().zip([
                    mat.r, mat.g, mat.b, mat.roughness, mat.metallic, mat.emissive,
                    mat.specular, mat.reflection_gate,
                    mat.r * mat.emissive, mat.g * mat.emissive, mat.b * mat.emissive, 0.0,
                ]) {
                    *dst = src;
                }
            }
        }
        let m = |comp: usize, f: usize| to_gpu(arch_mats[comp][f]);
        ArchParamsLaunch::<GpuFloat> {
            pillar_dist: to_gpu(self.pillar_dist),
            pillar_thick: to_gpu(self.pillar_thick),
            room_height: to_gpu(self.room_height),
            ceiling_thick: to_gpu(self.ceiling_thick),
            arch_radius: to_gpu(self.arch_radius),
            arch_height: to_gpu(self.arch_height),
            decor_freq: to_gpu(self.decor_freq),
            decor_depth: to_gpu(self.decor_depth),
            decor_thick: to_gpu(self.decor_thick),
            floor_mat_r: m(0, 0), floor_mat_g: m(0, 1), floor_mat_b: m(0, 2),
            floor_mat_rough: m(0, 3), floor_mat_metal: m(0, 4),
            floor_mat_emiss: m(0, 5), floor_mat_spec: m(0, 6), floor_mat_gate: m(0, 7),
            floor_mat_glow_r: m(0, 8), floor_mat_glow_g: m(0, 9), floor_mat_glow_b: m(0, 10),
            ceil_mat_r: m(1, 0), ceil_mat_g: m(1, 1), ceil_mat_b: m(1, 2),
            ceil_mat_rough: m(1, 3), ceil_mat_metal: m(1, 4),
            ceil_mat_emiss: m(1, 5), ceil_mat_spec: m(1, 6), ceil_mat_gate: m(1, 7),
            ceil_mat_glow_r: m(1, 8), ceil_mat_glow_g: m(1, 9), ceil_mat_glow_b: m(1, 10),
            pillar_mat_r: m(2, 0), pillar_mat_g: m(2, 1), pillar_mat_b: m(2, 2),
            pillar_mat_rough: m(2, 3), pillar_mat_metal: m(2, 4),
            pillar_mat_emiss: m(2, 5), pillar_mat_spec: m(2, 6), pillar_mat_gate: m(2, 7),
            pillar_mat_glow_r: m(2, 8), pillar_mat_glow_g: m(2, 9), pillar_mat_glow_b: m(2, 10),
            arch_mat_r: m(3, 0), arch_mat_g: m(3, 1), arch_mat_b: m(3, 2),
            arch_mat_rough: m(3, 3), arch_mat_metal: m(3, 4),
            arch_mat_emiss: m(3, 5), arch_mat_spec: m(3, 6), arch_mat_gate: m(3, 7),
            arch_mat_glow_r: m(3, 8), arch_mat_glow_g: m(3, 9), arch_mat_glow_b: m(3, 10),
            decor_mat_r: m(4, 0), decor_mat_g: m(4, 1), decor_mat_b: m(4, 2),
            decor_mat_rough: m(4, 3), decor_mat_metal: m(4, 4),
            decor_mat_emiss: m(4, 5), decor_mat_spec: m(4, 6), decor_mat_gate: m(4, 7),
            decor_mat_glow_r: m(4, 8), decor_mat_glow_g: m(4, 9), decor_mat_glow_b: m(4, 10),
        }
    }

    /// Faltungs-Struct (ersetzt Tensor 6 / fold_data()[4]).
    pub fn fold_launch(&self) -> FoldParamsLaunch<GpuFloat> {
        FoldParamsLaunch::<GpuFloat> {
            cell_size: to_gpu(self.cell_size),
            // 🟢 KORREKTUR: Multiplikation mit typisiertem Suffix, um Fallback-Warnungen zu umgehen
            half_cell: to_gpu(self.cell_size * 0.5_f32),
            fold_speed: to_gpu(self.fold_speed),
            // 🟢 PARAM-GUI: Infinite Repetition
            pillar_spacing: to_gpu(self.pillar_spacing),
            pillar_height: to_gpu(self.pillar_height),
        }
    }


    /// Render-Struct (ersetzt Meta-Tensor + 12 lose Launch-Skalare).
    /// active_slots als u32-Count (params3).
    pub fn render_launch(&self, time: GpuFloat, width: u32, height: u32) -> RenderSettingsLaunch<GpuFloat> {
        RenderSettingsLaunch::<GpuFloat> {
            time,
            width,
            height,
            blend_factor: to_gpu(self.dynamic_blend_factor),
            active_slots: self.active_slots_count as u32,
            shadow_mode: self.current_shadow_mode,
            enable_ao_mode: self.enable_ao_mode,
            enable_key: self.enable_key,
            enable_fill: self.enable_fill,
            enable_rim: self.enable_rim,
            
            // 🟢 PARAM-GUI: Materialien & Reflexionen
            reflection_max_steps: self.reflection_max_steps, // bleibt u32 / Ganzzahl
            reflection_roughness_gate: to_gpu(self.reflection_roughness_gate),
            fresnel_strength_factor: to_gpu(self.fresnel_strength_factor),
            pillar_roughness: to_gpu(self.pillar_roughness),

            // 🟢 SDF-OBJEKT-TENSOR: Zentrum/Größe/PBR pro Slot im Objekt-Tensor.
            bounding_sphere_radius_offset: to_gpu(self.bounding_sphere_radius_offset),

            // 🟢 MATERIAL_ID_FEATURE: Grid-Reflektions-Gate (RenderSettings-Fallback).
            sdf_reflection_gate: to_gpu(self.sdf_reflection_gate),

            // 🟢 MATS v2: 15 Slot-Assignments (slot i → Material arch_mat_ids...)
            // — als mat-IDs gepackt, Kernel übersetzt im Slot-Loop.
            slot_mat_ids: [
                self.mat_id_for_slot(0), self.mat_id_for_slot(1), self.mat_id_for_slot(2),
                self.mat_id_for_slot(3), self.mat_id_for_slot(4), self.mat_id_for_slot(5),
                self.mat_id_for_slot(6), self.mat_id_for_slot(7), self.mat_id_for_slot(8),
                self.mat_id_for_slot(9), self.mat_id_for_slot(10), self.mat_id_for_slot(11),
                self.mat_id_for_slot(12), self.mat_id_for_slot(13), self.mat_id_for_slot(14),
            ],

            // 🟢 MATS v2: 4 SDF-Grid-Assignments — Default: Statue-Gold-Defaults
            // (letzte 4 Bibliothekseinträge), damit Glow/PBR der Statue SOFORT
            // aus der Bibliothek kommen statt nur aus dem Grid-Header.
            sdf_mat_ids: [
                self.mat_id_for_grid(0), self.mat_id_for_grid(1),
                self.mat_id_for_grid(2), self.mat_id_for_grid(3),
            ],
        }
    }

    /// 🟢 MATS v2: mat_id des Slots i aus den GUI-Zuweisungen (default: 6+i).
    fn mat_id_for_slot(&self, i: usize) -> u32 {
        match self.slot_mat_assign.get(i) {
            Some(v) => *v as u32,
            None => (6 + i) as u32,
        }
    }

    /// 🟢 MATS v2: mat_id des Grid-Objekts i aus der GUI-Zuweisung —
    /// Default (unassigned): Statue-Gold-Defaults (letzte 4 Einträge).
    fn mat_id_for_grid(&self, i: usize) -> u32 {
        let n = self.mats.len();
        match self.sdf_mat_assign.get(i) {
            Some(v) if *v < n => *v as u32,
            _ => {
                let gold_start = n.saturating_sub(4);
                (gold_start + i.min(3)) as u32
            }
        }
    }

}
