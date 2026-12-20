//! `kernel/main_kernel.rs` — Haupt-Render-Kernel: raymarch_sdf_kernel (March, Licht, Fog, Reflexion, Output).
//! (Auto-extrahiert aus kernel.rs — Funktionalität unverändert.)
#![allow(warnings)]

use cubecl::frontend::CubeType;
use cubecl::prelude::*;


use crate::gpu_iced::{SDF_GRID_RES, MATERIALS_COUNT, ROTATIONS_COUNT, SLOTS_COUNT};

use super::ao::calculate_ao;
use super::fog::integrate_volumetric_fog;
use super::pbr::{aces_tonemap, cook_torrance_light};
use super::reflection::trace_reflection;
use super::scene::{scene_sdf, scene_sdf_normal_offsets, scene_sdf_dist_id, lookup_scene_material, accumulate_glow, material_gate, arch_material, arch_gate, arch_glow, mats_stride};
use super::shadows::calculate_soft_shadow;
use super::statue_grid::{calculate_normal, objects_min_bound_distance, scene_map_with_material, sdf_object_pbr};
use super::types::{ArchParams, CameraSettings, EnvSettings, FoldParams, RenderSettings, SdfResult, Vec3};
//
// ALTE IMPORTS ENTFERNEN UND DURCH DIESE ERSETZEN:
//use cubek::tile::{
use cubecl::tile::{
    Axis, Space,          // Kam aus space
    Partitioning,         // Kam aus partition
    Launcher,   // Kam aus launch
    Tile, Scratch,        // Direkt re-exportiert aus dem Tile-Modul
};
//use cubecl::tile::launch::TileArg;
//
// =========================================================================
// BLUEPRINT & HOST-SIDE CONFIGURATION
// =========================================================================

#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub struct RaymarchBlueprint {
    pub tile_width: u32,
    pub tile_height: u32,
    pub max_active_slots: u32,
    pub use_advanced_fusing: bool,
}

pub enum RaymarchStrategy {
    StandardFolded,
    LinearCoalesced,
}

pub struct DerivedKernelConfig {
    pub strategy: RaymarchStrategy,
    pub max_slots: usize,
    pub vector_width: u32,
}

impl DerivedKernelConfig {
    pub fn new(blueprint: RaymarchBlueprint, vector_width: u32, props: &DeviceProperties) -> Self {
        // Entscheide die Strategie anhand der Hardwareeigenschaften (Adaptation Workflow)
let strategy = if vector_width >= 4 {
            RaymarchStrategy::LinearCoalesced
        } else {
            RaymarchStrategy::StandardFolded
        };

        Self {
            strategy,
            max_slots: usize::cast_from(blueprint.max_active_slots),
            vector_width,
        }
    }
}

//LAUNCH
// 💡 KORREKTUR: launch_unchecked erlaubt voll-generische Shader-Einstiegspunkte!
// 🟢 OPTIMIZATION 2: Control float contraction per kernel for SDF precision
// Disable contraction (AllowContraction) to prevent surface acne/overshoot artifacts
// while keeping other fast math optimizations.
#[cube(launch, fast_math = FastMath::all().difference(FastMath::AllowContraction.into()))]
pub fn raymarch_sdf_kernel<F: Float + LaunchArg, N: Size>(
    output: &mut Tensor<F>,
    slots: &Tensor<F>,           // 🟢 OPTIMIZATION 1: Flat buffer for SlotData (100 * 8 = 800)
    materials: &Tensor<F>,       // 🟢 OPTIMIZATION 1: Flat buffer for MaterialData (100 * 4 = 400)
    rotations: &Tensor<F>,       // 🟢 OPTIMIZATION A: CPU-precomputed 3×3 matrices (100 * 9 = 900)
    objects: &Tensor<F>,         // SDF-Objekt-Tensor [header*N|grid*N]
    mats: &Tensor<F>,            // 🟢 MATERIAL_ID_FEATURE: Material-Register (16 × 12 = 192)
    camera: CameraSettings<F>,
    env: EnvSettings<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
    render: RenderSettings<F>,
) {
    // Each GPU thread computes `N` horizontally adjacent pixels:
    // pixel_x = base_x + 0 .. base_x + (N - 1)
   // let base_x = ABSOLUTE_POS_X * u32::cast_from(N::VALUE);
    let base_x = ABSOLUTE_POS_X * u32::cast_from(N::value());

    let y = ABSOLUTE_POS_Y;


    let w_val = render.width;
    let h_val = render.height;
    let t_val = render.time;
    let b_factor = render.blend_factor;
    let grid_res = u32::cast_from(SDF_GRID_RES);
    let bound_offset = render.bounding_sphere_radius_offset;
    let pillar_spacing = fold.pillar_spacing;
    let pillar_height = fold.pillar_height;
    // 🟢 SDF-OBJEKT-TENSOR: Zentrum/Größe/PBR kommen jetzt aus den
    // per-Slot-Headern im Objekt-Tensor (statue_center/sdf_grid_size/
    // statue_metallic aus RenderSettings entfallen).

 // if x < w_val && y < h_val {
 if base_x < w_val && y < h_val {

        // =========================================================================
        // 🟢 PARAMETER-STRUCTS: Umwelt direkt aus EnvSettings (params2/params4)
        // =========================================================================
        // Block 0: Licht-Vektor und Intensität
        let key_light_pos = Vec3::<F>::new(
            env.key_light_pos.x,
            env.key_light_pos.y,
            env.key_light_pos.z,
        );
        let l_intensity = env.light_intensity;

        // Block 1: Licht-Farben und globale Umgebung
        let key_r = env.key_color.x;
        let key_g = env.key_color.y;
        let key_b = env.key_color.z;
        let a_strength = env.ambient_strength;

        // Block 2: Hintergrund-Farbe und Nebel-Dichte
        let bg_r = env.bg_color.x;
        let bg_g = env.bg_color.y;
        let bg_b = env.bg_color.z;
        let fog_density = env.fog_density;

        // Block 3: Schalter (params3: u32-Flag 0/1)
        let fog_enabled = env.fog_enabled;
        
        // 🟢 NEU - Block 4: Dedizierte Nebelfarbe (Komponenten-Entpackung)
        let fog_r = env.fog_color.x;
        let fog_g = env.fog_color.y;
        let fog_b = env.fog_color.z;

        // 🟢 NEU - Block 5: Erweiterte Nebel-Parameter für den Kernel-Aufruf
        let fog_steps = env.volumetric_fog_steps;
        let fog_falloff = env.fog_density_falloff;
        let fog_min_falloff = env.min_height_falloff;
        let fog_max_depth = env.max_optical_depth;
        let fog_sample_offset = env.fog_sample_offset;

              let w_f = F::cast_from(w_val);
        let h_f = F::cast_from(h_val);
        let uv_y = ((h_f * F::new(0.5)) - F::cast_from(y)) / h_f;

        let cos_y = camera.yaw.cos();
        let sin_y = camera.yaw.sin();
        let cos_p = camera.pitch.cos();
        let sin_p = camera.pitch.sin();

        let rd_y1 = uv_y * cos_p - F::new(1.2) * sin_p;
        let rd_z1 = uv_y * sin_p + F::new(1.2) * cos_p;

        let ro = Vec3::<F>::new(camera.position.x, camera.position.y, camera.position.z);
        let y_idx = usize::cast_from(y);
        let w_idx = usize::cast_from(w_val);

        #[unroll]
        for lane in 0..N::value() {
            let px = base_x + u32::cast_from(lane);
            if px < w_val {
                let uv_x = (F::cast_from(px) - (w_f * F::new(0.5))) / h_f;
                let final_rd = Vec3::<F>::new(
                    uv_x * cos_y + rd_z1 * sin_y,
                    rd_y1,
                    -uv_x * sin_y + rd_z1 * cos_y,
                )
                .normalize();

                // --- YOUR EXISTING LINES 173..488 STAY RIGHT HERE UNCHANGED ---

        let mut t = F::new(0.1);
        let mut hit_dist = F::new(100.0);
        
        // 🟢 OPTIMIZATION (Hot-Loop): Welches Objekt hat den Strahl getroffen?
        //   1 = Slot-Objekt (scene_sdf), 2 = Grid-Bounding-Shell, 3 = Grid selbst.
        // Statt 8 PBR-Felder pro Schritt zu entpacken, merken wir uns nur die
        // Quelle und holen das Material EINMAL am Trefferpunkt (S3).
        let mut hit_mat_source = u32::new(0);
        let mut hit_mat_id = F::new(0.0);

        let mut ray_step = u32::new(0);

        // 🟢 OPTIMIZATION E (Recycling): SdfResult + Distanz des letzten
        // Marsch-Schritts. Der Hit-Test bricht bei d < eps ab — p ist dann
        // exakt der Trefferpunkt, also ist step_res das Material AM Treffer
        // und d die SDF-Distanz dort. Damit entfallen nach dem Marsch:
        // 1× komplette scene_sdf (Material) + 1× scene_sdf_dist (Normal-Zentrum).
        // 🟢 MATERIAL_ID_FEATURE: Material kommt nach dem Marsch aus MATS
        // (hit_mat_id) — hit_res dient nur noch als Hit-Distanz-Träger.
        let mut hit_res = SdfResult::<F> {
            d: F::new(0.0), r: F::new(0.55), g: F::new(0.52), b: F::new(0.5),
            roughness: render.pillar_roughness, metallic: F::new(0.0),
            emissive: F::new(0.0), specular: F::new(0.5),
        };
        let mut hit_d = F::new(0.001);

        // 🟢 MATERIAL_ID_FEATURE: Glow-Akkumulator (Vec3 — accumulate_glow
        // gibt den neuen Akkumulator zurück).
        let mut glow_rgb = Vec3::<F>::new(F::new(0.0), F::new(0.0), F::new(0.0));
        let mut hit_mat_id_march = F::new(0.0);
        // 🟢 MATS v2: Grenze der Bibliothek (Elemente) für sichere MATS-Reads.
        let mats_len = mats.len();
        
        let mut glow_r = F::new(0.0);
        let mut glow_g = F::new(0.0);
        let mut glow_b = F::new(0.0);

        
        loop {
            if ray_step >= u32::new(100) {
                break;
            }

            let current_ro = ro.clone();
            let current_rd = final_rd.clone();
            let p = current_ro.add(current_rd.scale(t));

            // 1) Slot-SDF (schnelle analytische Formen) — immer nötig.
            // 🟢 MATS v2: dist_id liefert (d, mat_id) des nächsten Objekts —
            // Slot-mat_ids kommen aus render.slot_mat_ids (GUI-Zuweisung).
            let step_hit = scene_sdf_dist_id::<F>(
                p.clone(), t_val, b_factor, render.active_slots, slots, rotations,
                arch.clone(), fold.clone(), render.slot_mat_ids
            );
            let mut d = step_hit.d;
                       let mut step_mat_id = step_hit.mat_id;
            let mut step_source = u32::new(1);

            // 2) Grid-Slots NUR sampeln, wenn sie überhaupt näher sein könnten.
            //    `objects_min_bound_distance` liest nur 4×24 Header-Werte statt
            //    ~4 MB Voxel-Daten. Liegt der Strahl außerhalb aller Kugeln,
            //    entfällt der teure Speicherzugriff komplett.
            let grid_bound_d = objects_min_bound_distance::<F>(
                p.clone(), objects, bound_offset,
            );
            if grid_bound_d < d {
                let plan_res = scene_map_with_material::<F>(
                    p.clone(), objects, bound_offset, true,
                );
                if plan_res.d < d {
                    d = plan_res.d;
                    // 3 = echtes Grid (MATS via sdf_mat_ids), 2 = Bounding-Shell.
                    step_source = select(plan_res.mat_id > F::new(1.5), u32::new(3), u32::new(2));
                    // 🟢 MATS v2: Grid-mat_id (21+slot) → Bibliotheks-ID übersetzen:
                    // slot = mat_id − 21; danach slot_mat_ids-Semantik (Arch = 1..5
                    // bleibt, Shell = 0 bleibt).
                    let grid_slot_f = (plan_res.mat_id - F::new(21.0)).max(F::new(0.0));
                    let grid_slot_us = usize::cast_from(u32::cast_from(grid_slot_f.floor().min(F::new(3.0))));
                    let mapped = F::cast_from(render.sdf_mat_ids[grid_slot_us]);
                    hit_mat_id = plan_res.mat_id;           // Roh-ID für Header-Fallback
                    step_mat_id = select(
                        plan_res.mat_id > F::new(20.5),
                        mapped,
                        plan_res.mat_id,
                    );
                }
            }

            // 3) Glow-Akkumulation: 🟢 GLOW v3 — Routing exakt wie beim Treffer-Material!
            //    Primitive Register (glow_r/g/b) statt Struct-Mutation (CubeCL Expand-Safety).
            let is_shell = step_source == u32::new(2);
            let is_arch_step = (step_mat_id >= F::new(0.5)) && (step_mat_id < F::new(5.5));
            let n_mats_step_f: F = F::cast_from((mats_len / mats_stride()) as u32);
            let is_in_mats_step = (step_mat_id >= F::new(5.5)) && (step_mat_id < n_mats_step_f);

            if !is_shell {
                if is_arch_step {
                    // A) Architektur-Komponenten (mat_id 1..5) aus ArchParams
                    let arch_mat = arch_glow::<F>(arch.clone(), step_mat_id);
                    let kernel = F::new(0.01) / (d + F::new(0.02));
                    glow_r += kernel * arch_mat.x;
                    glow_g += kernel * arch_mat.y;
                    glow_b += kernel * arch_mat.z;
                } else if is_in_mats_step {
                    // B) Slot-Objekte (6..20) & gemappte Grid-Objekte (21..24 -> mapped)
let glow_add = accumulate_glow::<F>(mats, slots, materials, step_mat_id, d, mats_len);


                    glow_r += glow_add.x;
                    glow_g += glow_add.y;
                    glow_b += glow_add.z;
                } else if step_source == u32::new(3) {
                    // C) Grid-Objekt ohne MATS-Zuweisung -> Header-PBR-Fallback
                    let m = sdf_object_pbr::<F>(objects, hit_mat_id);
                    let kernel = F::new(0.01) / (d + F::new(0.02));
                    glow_r += kernel * m.emissive * m.r;
                    glow_g += kernel * m.emissive * m.g;
                    glow_b += kernel * m.emissive * m.b;
                }
            }

            // 4) NaN-sicherer Hit-Test (CubeCL #2121): `!(d >= eps)` ist wahr,
            //    wenn d < eps ODER d == NaN — der Strahl bricht sofort ab,
            //    statt alle 100 Schritte leer zu drehen.
            if !(d >= F::new(0.001)) {
                hit_dist = t;
                hit_mat_source = step_source;
                // 🟢 MATERIAL_ID_FEATURE: mat_id des Treffers für MATS-Lookup.
                hit_mat_id_march = step_mat_id;
                hit_d = d;
                break;
            }
            t += d;

            if t > F::new(40.0) {
                break;
            }
            ray_step += u32::new(1);
        }

        // 🟢 TENSOR 4: Hintergrund-Farbe dynamisch aus dem Umwelt-Register
        let bg_r = bg_r - uv_y * F::new(0.10);
        let bg_g = bg_g - uv_y * F::new(0.12);
        let bg_b = bg_b - uv_y * F::new(0.15);

        let mut final_color_x = bg_r;
        let mut final_color_y = bg_g;
        let mut final_color_z = bg_b;

                if hit_dist < F::new(40.0) {
            let p = ro.add(final_rd.scale(hit_dist));
            
            // 🟢 MATS v2: Material am Treffer — Arch-Komponenten (1..5) direkt
            // aus ArchParams, Slots (6..20) und Grid (21..24) aus der MATS-
            // Bibliothek (mit mats_len-Grenze). Grid mat_id >= Bibliotheks-
            // größe → Grid-Header-Fallback.
            // (Feldweise Zuweisung — SdfResult-If-Else-Assign ist im Expand-
            // Context nicht erlaubt, siehe KERNEL_ARCHITECTURE_GUIDE.md §7.)
            let id_arch_lo = hit_mat_id_march >= F::new(0.5);
            let id_arch_hi = hit_mat_id_march < F::new(5.5);
            let hit_mat_source_arch = (hit_mat_source == u32::new(2)) || (id_arch_lo && id_arch_hi);
            let n_mats_f: F = F::cast_from((mats_len / mats_stride()) as u32);
            let id_in_lo = hit_mat_id_march >= F::new(0.0);
            let id_in_hi = hit_mat_id_march < n_mats_f;
            let hit_in_mats = id_in_lo && id_in_hi;

            let mut hit_r = F::new(0.55);
            let mut hit_g = F::new(0.52);
            let mut hit_b = F::new(0.5);
            let mut hit_rough = F::new(0.8);
            let mut hit_metal = F::new(0.0);
            let mut hit_emiss = F::new(0.0);
            let mut hit_spec = F::new(0.5);

                       if hit_mat_source_arch {
                let m = arch_material::<F>(arch.clone(), hit_mat_id_march);
                hit_r = m.r;
                hit_g = m.g;
                hit_b = m.b;
                hit_rough = m.roughness;
                hit_metal = m.metallic;
                hit_emiss = m.emissive;
                hit_spec = m.specular;
            } else if hit_in_mats {
                let m = lookup_scene_material::<F>(mats, hit_mat_id_march, mats_len);
                hit_r = m.r;
                hit_g = m.g;
                hit_b = m.b;
                hit_rough = m.roughness;
                hit_metal = m.metallic;
                hit_emiss = m.emissive;
                hit_spec = m.specular;

                // 🟢 GLOW v3: Legacy slot_emissive (Obj-Tab-Slider) dynamisch einmischen —
                // max mit dem MATS-Emissive, damit beide GUI-Quellen wirken.
                let max_legacy_slots = materials.len() / usize::new(4);
                //let max_legacy_slots = usize::new(MATERIALS_COUNT);
                let max_slot_id_f = F::new(6.0) + F::cast_from(max_legacy_slots as u32);

                let is_slot_hit = (hit_mat_id_march >= F::new(6.0))
                    && (hit_mat_id_march < max_slot_id_f);

                let slot_us = usize::cast_from(u32::cast_from(
                    (hit_mat_id_march - F::new(6.0)).max(F::new(0.0)).floor(),
                ));

                // Index vor dem Buffer-Read sicher begrenzen (verhindert GPU Out-of-Bounds)
                let max_valid_idx = max_legacy_slots.saturating_sub(usize::new(1));
                let safe_slot_us = slot_us.min(max_valid_idx);

                let l_e_raw = materials[safe_slot_us * usize::new(4) + usize::new(2)];
                let l_e = select(is_slot_hit && (slot_us < max_legacy_slots), l_e_raw, F::new(0.0));
                hit_emiss = hit_emiss.max(l_e);
            } else {
                // Grid-Objekt ohne Bibliotheks-Zuweisung: Header-PBR-Fallback.
                let m = sdf_object_pbr::<F>(objects, hit_mat_id);
                hit_r = m.r;
                hit_g = m.g;
                hit_b = m.b;
                hit_rough = m.roughness;
                hit_metal = m.metallic;
                hit_emiss = m.emissive;
                hit_spec = m.specular;
            }
            // 🟢 MATS v2: Gate — Arch aus ArchParams, sonst MATS/RenderSettings.
            let hit_refl_gate = if hit_mat_source_arch {
                arch_gate::<F>(arch.clone(), hit_mat_id_march)
            } else if hit_in_mats {
                material_gate::<F>(mats, hit_mat_id_march, mats_len)
            } else {
                render.sdf_reflection_gate
            };

            // 🟢 OPTIMIZATION (S3): Normale NUR über die Map, die wirklich den
            // Treffer geliefert hat. Der alte Code lief bei JEDEM Treffer in
            // die Grid-Normale (6 × 64³-Voxel-Sampling), sobald irgendwann
            // einmal plan_res.d < hit_d war — auch bei bloßen Pfeiler-Treffern.
            let mut n_x = F::new(0.0);
            let mut n_y = F::new(1.0);
            let mut n_z = F::new(0.0);

            if hit_mat_source >= u32::new(2) {
                let n = calculate_normal::<F>(
                    p.clone(), objects, bound_offset,
                );
                n_x = n.x;
                n_y = n.y;
                n_z = n.z;
            } else {
                // 🟢 OPTIMIZATION E: Normale mit wiederverwendeter Zentral-Distanz
                // (hit_d aus dem Marsch-Schritt am Trefferpunkt) — 3 statt 4
                // scene_sdf_dist-Aufrufe.
                let n = scene_sdf_normal_offsets::<F>(
                    p.clone(), hit_d, t_val, b_factor, render.active_slots, slots, rotations,
                    arch.clone(), fold.clone(),
                );
                n_x = n.x;
                n_y = n.y;
                n_z = n.z;
            }
            let normal = Vec3::<F>::new(n_x, n_y, n_z);

            // 🟢 TENSOR 4: Key-Licht-Position dynamisch aus dem Umwelt-Register
            let fill_light_pos = Vec3::<F>::new(F::new(-5.0), F::new(3.0), F::new(-3.0));
            let rim_light_pos = Vec3::<F>::new(F::new(0.0), F::new(6.0), F::new(5.0));

            let key_dir = key_light_pos.sub(p.clone()).normalize();
            let fill_dir = fill_light_pos.sub(p.clone()).normalize();
            let rim_dir = rim_light_pos.sub(p.clone()).normalize();

            let view_dir = final_rd.scale(F::new(-1.0)).normalize();

            // 🟢 Schatten nur aufs Key-Licht
            let mut key_visibility = F::new(1.0);
            if render.shadow_mode == u32::new(1) {
                let offset_p = p.add(normal.scale(F::new(0.02)));
                let shadow_factor = calculate_soft_shadow::<F>(
                    offset_p, key_dir.clone(), t_val, b_factor, render.active_slots,
                    slots, rotations, mats,
                    arch.clone(), fold.clone(), objects, bound_offset, env.shadow_softness_k,
                );
                key_visibility = shadow_factor;
            }

            let mut ao_factor = F::new(1.0);
            if render.enable_ao_mode == u32::new(1) {
                ao_factor = calculate_ao::<F>(
                    p.clone(), normal.clone(), t_val, b_factor, render.active_slots,
                    slots, rotations, mats,
                    arch.clone(), fold.clone(), objects, bound_offset, env.ao_iterations
                );
            }

            // 🟢 TENSOR 4: Licht-Farben (Key dynamisch, Fill/Rim fix)
            let key_color = Vec3::<F>::new(key_r, key_g, key_b);
            let fill_color = Vec3::<F>::new(F::new(0.25), F::new(0.40), F::new(0.60));
            let rim_color = Vec3::<F>::new(F::new(0.50), F::new(0.70), F::new(1.00));

            let key_on = render.enable_key != u32::new(0);
            let fill_on = render.enable_fill != u32::new(0);
            let rim_on = render.enable_rim != u32::new(0);

            let albedo = Vec3::<F>::new(hit_r, hit_g, hit_b);

            // =========================================================================
            // 🟢 COOK-TORRANCE PBR
            // =========================================================================
            let mut light_r = F::new(0.0);
            let mut light_g = F::new(0.0);
            let mut light_b = F::new(0.0);

            if key_on {
                let contrib = cook_torrance_light::<F>(
                    albedo.clone(), normal.clone(), key_dir.clone(), view_dir.clone(),
                    key_color, l_intensity, hit_rough, hit_metal, hit_spec,
                );
                light_r += contrib.x * key_visibility;
                light_g += contrib.y * key_visibility;
                light_b += contrib.z * key_visibility;
            }
            if fill_on {
                let contrib = cook_torrance_light::<F>(
                    albedo.clone(), normal.clone(), fill_dir.clone(), view_dir.clone(),
                    fill_color, F::new(1.0), hit_rough, hit_metal, hit_spec,
                );
                light_r += contrib.x;
                light_g += contrib.y;
                light_b += contrib.z;
            }
            if rim_on {
                let contrib = cook_torrance_light::<F>(
                    albedo.clone(), normal.clone(), rim_dir.clone(), view_dir.clone(),
                    rim_color, F::new(1.0), hit_rough, hit_metal, hit_spec,
                );
                light_r += contrib.x;
                light_g += contrib.y;
                light_b += contrib.z;
            }

            // 🟢 Ambient: konstant
            let ambient_r = a_strength * hit_r;
            let ambient_g = a_strength * hit_g;
            let ambient_b = a_strength * hit_b;

            // 🟢 Emissive: farbig statt weiß (Slot-Farbe × Emissive-Skalar)
            let emissive_r = hit_emiss * hit_r;
            let emissive_g = hit_emiss * hit_g;
            let emissive_b = hit_emiss * hit_b;

            // Finaler Farb-Kanal-Zusammenbau inklusive AO & Emission
            final_color_x = (light_r + ambient_r) * ao_factor + emissive_r;
            final_color_y = (light_g + ambient_g) * ao_factor + emissive_g;
            final_color_z = (light_b + ambient_b) * ao_factor + emissive_b;
            
            // 🟢 PLAN STEP 7: 1-Bounce-Reflexion — 🟢 MATERIAL_ID_FEATURE:
            // per-Material Gate: das strengere (kleinere) von globalem und
            // materiellem Gate entscheidet.
            let effective_gate = hit_refl_gate.min(render.reflection_roughness_gate);
            if hit_rough < effective_gate {
                let refl_dir = final_rd.sub(normal.scale(F::new(2.0) * final_rd.dot(normal.clone()))).normalize();

                // 💡 KORREKTUR: Reicht `slots/materials/rotations` statt der Slices an trace_reflection weiter
                let refl_color = trace_reflection::<F>(
                    p.add(normal.scale(F::new(0.02))),
                    refl_dir,
                    t_val,
                    b_factor,
                    render.active_slots,
                    slots,
                    materials,
                    rotations,
                    arch.clone(),
                    fold.clone(),
                    objects,
                    mats,
                    bound_offset,
                    Vec3::<F>::new(bg_r, bg_g, bg_b), // 💡 KORREKTUR: Turbofisch hinzugefügt
                    F::new(40.0),
                    render.reflection_max_steps,
                    env.clone(),
                    render.clone(),
                );
                
                // Fresnel-artige Mischung: glatte Flächen spiegeln stärker.
                let refl_strength = (F::new(1.0) - hit_rough) * render.fresnel_strength_factor;
                final_color_x += refl_color.x * refl_strength;
                final_color_y += refl_color.y * refl_strength;
                final_color_z += refl_color.z * refl_strength;
            }
        }
        // 🟢 PLAN STEP 6: Glow-Anteil addieren (primitive Register statt Struct-Mutation)
       /* final_color_x += glow_r;
        final_color_y += glow_g;
        final_color_z += glow_b;  */
        
        final_color_x += glow_r.min(F::new(1.5));
final_color_y += glow_g.min(F::new(1.5));
final_color_z += glow_b.min(F::new(1.5));
 //=====================================================================
        // 🟢 PLAN STEP 7: VOLUMETRISCHER NEBEL (Beer-Lambert-Integration)
        // =====================================================================
        let mut fog_transmittance = F::new(1.0);
        
        if fog_enabled > u32::new(0) {
            fog_transmittance = integrate_volumetric_fog::<F>(
                ro.clone(),
                final_rd.clone(),
                hit_dist,
                F::new(40.0), // Hardcoded 40.0
                fog_density,
                fog_steps,          // Lokal entpackt
                fog_falloff,        // Lokal entpackt
                fog_min_falloff,    // Neu hinzugefügt (lokal entpackt)
                fog_max_depth,      // Neu hinzugefügt (lokal entpackt)
                fog_sample_offset,  // Neu hinzugefügt (lokal entpackt)
            );
        }

        // Korrektes Blending unter Verwendung der dedizierten Nebelfarbe
        let fog_absorption = F::new(1.0) - fog_transmittance;

        final_color_x = final_color_x * fog_transmittance + fog_r * fog_absorption;
        final_color_y = final_color_y * fog_transmittance + fog_g * fog_absorption;
        final_color_z = final_color_z * fog_transmittance + fog_b * fog_absorption;

                         // 🟢 ACES-TONE-MAPPING
                final_color_x = aces_tonemap::<F>(final_color_x);
                final_color_y = aces_tonemap::<F>(final_color_y);
                final_color_z = aces_tonemap::<F>(final_color_z);

                // 🟢 LINEARE ZUWEISUNG IM GENERISCHEN VRAM-PUFFER
                let pixel_index = (y_idx * w_idx + usize::cast_from(px)) * usize::new(3);
                output[pixel_index] = final_color_x;
                output[pixel_index + usize::new(1)] = final_color_y;
                output[pixel_index + usize::new(2)] = final_color_z;
            }
        }
    } // closes `if base_x < w_val && y < h_val`
} // closes `raymarch_sdf_kernel`

