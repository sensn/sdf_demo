//! `kernel/scene.rs` — Szenen-Map: scene_sdf (Slots + Arch) + scene_sdf_normal.
//! (Auto-extrahiert aus kernel.rs — Funktionalität unverändert.)
#![allow(warnings)]

use cubecl::frontend::CubeType;
use cubecl::prelude::*;

use super::objects::{evaluate_dynamic_crystal, evaluate_dynamic_gyroid, evaluate_dynamic_torus};
use super::types::{ArchParams, FoldParams, SdfResult, Vec2, Vec3};

/// 🟢 MATERIAL_ID_FEATURE:mat_id-Konventionen (MATERIAL_ID_FEATURE.md §2.1)
///   0 = None/Bounding-Shell, 1..5 = Arch (Floor, Ceiling, Pillars, WallArches, Decor)
///   6..20 = Slot-Objekte (6 + slot_index), 21..24 = SDF-Grid-Objekte (21 + slot_index)
/// 🟢 MATS v2: Bibliothek dynamisch (12 floats pro Material im MATS-Tensor);
/// Arch-Materialien reisen direkt in ArchParams (5×12 floats, selbes Layout),
/// Slot-Assignments in RenderSettings.slot_mat_ids. Grenze: mat_id < mats_len
/// wird als Parameter übergeben (mats_len_in_mats), damit der Kernel nie
/// außerhalb des Tensors liest.
#[cube]
pub fn mats_stride() -> usize {
    usize::new(12)
}

/// 🟢 MATS v2: Material aus der MATS-Tabelle laden (dynamische Bibliothek,
/// mats_len = Anzahl Materialien × 12 Elemente). Ungültige mat_id →
/// Neutralwerte (Stein).
#[cube]
pub fn lookup_scene_material<F: Float>(
    mats: &Tensor<F>,
    mat_id: F,
    mats_len_elems: usize,
) -> SdfResult<F> {
    let id_f = mat_id.floor();
    let n_mats = mats_len_elems / mats_stride();
    let ok = (id_f >= F::new(0.0)) && (id_f < F::cast_from(n_mats as u32));
    let idx = usize::cast_from(u32::cast_from(id_f.max(F::new(0.0))));
    let base = idx * mats_stride();

    let r = select(ok, mats[base], F::new(0.55));
    let g = select(ok, mats[base + usize::new(1)], F::new(0.52));
    let b = select(ok, mats[base + usize::new(2)], F::new(0.50));
    let rough = select(ok, mats[base + usize::new(3)], F::new(0.8));
    let metal = select(ok, mats[base + usize::new(4)], F::new(0.0));
    let emiss = select(ok, mats[base + usize::new(5)], F::new(0.0));
    let spec = select(ok, mats[base + usize::new(6)], F::new(0.5));

    SdfResult::<F> {
        d: F::new(0.0),
        r,
        g,
        b,
        roughness: rough,
        metallic: metal,
        emissive: emiss,
        specular: spec,
    }
}

/// 🟢 MATS v2: Glow-Beitrag eines Materials am Punkt d (feldweise Rückgabe —
/// Struct-Assign ist im Expand-Context nicht erlaubt).
/// glow_rgb (MATS[8..11]) ist CPU-seitig = albedo·emissive vorgerechnet —
/// hier bleibt nur der 1/(d)-Kernel. mat_id<0 oder >= n_mats → kein Beitrag.
///
/// 🟢 GLOW v3: Zwei Quellen werden kombiniert —
///   1. MATS glow_rgb (Mat-Tab-Emissive über alle Objekt-Typen),
///   2. Legacy-Materials-Tensor (slot_emissive-Slider, stride 4: [rough,
///      metal, EMISSIVE, spec]) für Slot-Objekte (mat_id 6..20 → slot =
///      mat_id − 6). max() aus beiden Quellen; Glow-Farbe = albedo.
#[cube]
pub fn accumulate_glow<F: Float>(
    mats: &Tensor<F>,
    slots: &Tensor<F>,
    legacy_emiss: &Tensor<F>,
    mat_id: F,
    d: F,
    mats_len_elems: usize,
) -> Vec3<F> {
    let kernel = F::new(0.005) / (d + F::new(0.03)); // etwas sanfter gegen Weiß-Ausbrennen
    let id_f = mat_id.floor();
    let n_mats = mats_len_elems / mats_stride();
    let ok = (id_f >= F::new(0.0)) && (id_f < F::cast_from(n_mats as u32));

    let raw_idx = usize::cast_from(u32::cast_from(id_f.max(F::new(0.0))));
    let max_mat_idx = n_mats.saturating_sub(usize::new(1));
    let safe_idx = raw_idx.min(max_mat_idx);
    let base = safe_idx * mats_stride();

    // Quelle 1: MATS glow_rgb + Albedo
    let m_gr = select(ok, mats[base + usize::new(8)], F::new(0.0));
    let m_gg = select(ok, mats[base + usize::new(9)], F::new(0.0));
    let m_gb = select(ok, mats[base + usize::new(10)], F::new(0.0));
    let m_e = select(ok, mats[base + usize::new(5)], F::new(0.0));
    let m_r = select(ok, mats[base], F::new(1.0));
    let m_g = select(ok, mats[base + usize::new(1)], F::new(1.0));
    let m_b = select(ok, mats[base + usize::new(2)], F::new(1.0));

    // Quelle 2: Legacy Slot-Farbe (aus `slots`) + Legacy Emissive (aus `materials`)
    let max_legacy = usize::new(crate::gpu_iced::MATERIALS_COUNT as i64);
    let max_slot_id_f = F::new(6.0) + F::cast_from(max_legacy as u32);
    let is_slot = (id_f >= F::new(6.0)) && (id_f < max_slot_id_f);

    let slot_us = usize::cast_from(u32::cast_from((id_f - F::new(6.0)).max(F::new(0.0))));
    let max_legacy_idx = max_legacy.saturating_sub(usize::new(1));
    let safe_slot_us = slot_us.min(max_legacy_idx);

    let l_base = safe_slot_us * usize::new(4);
    let slot_e_raw = legacy_emiss[l_base + usize::new(2)];
    let slot_ok = is_slot && (slot_us < max_legacy);
    let l_e = select(slot_ok, slot_e_raw, F::new(0.0));

    // Echte Slot-RGB-Farbe aus dem `slots`-Tensor (Stride 8, Offset 5..7)
    let s_base = safe_slot_us * usize::new(8);
    let s_r = select(slot_ok, slots[s_base + usize::new(5)], m_r);
    let s_g = select(slot_ok, slots[s_base + usize::new(6)], m_g);
    let s_b = select(slot_ok, slots[s_base + usize::new(7)], m_b);

    //let use_legacy = l_e > m_e;
     let use_legacy = true;
    let gr = select(use_legacy, s_r * l_e, m_gr);
    let gg = select(use_legacy, s_g * l_e, m_gg);
    let gb = select(use_legacy, s_b * l_e, m_gb);

    Vec3::<F>::new(kernel * gr, kernel * gg, kernel * gb)
}



/// 🟢 MATS v2: Gate-Beitrag (Reflection-Gate) eines Materials aus MATS.
#[cube]
pub fn material_gate<F: Float>(mats: &Tensor<F>, mat_id: F, mats_len_elems: usize) -> F {
    let id_f = mat_id.floor();
    let n_mats = mats_len_elems / mats_stride();
    let ok = (id_f >= F::new(0.0)) && (id_f < F::cast_from(n_mats as u32));
    let idx = usize::cast_from(u32::cast_from(id_f.max(F::new(0.0))));
    select(ok, mats[idx * mats_stride() + usize::new(7)], F::new(1.0))
}

/// 🟢 MATS v2: PBR + Gate einer Arch-Komponente direkt aus ArchParams
/// (die 5×12 Material-Floats reisen im Arch-Struct — kein MATS-Read).
/// arch_mat_id: 1=Floor, 2=Ceiling, 3=Pillars, 4=WallArches, 5=Decor.
/// Rückgabe: SdfResult (d=0) mit specular=gate (gate reist im spec-Slot nicht —
/// eigenes Feld: wir nutzen den Rückgabewert über 2 Funktionen, siehe unten).
#[cube]
pub fn arch_material<F: Float>(arch: ArchParams<F>, arch_mat_id: F) -> SdfResult<F> {
    let id = arch_mat_id.floor();
    // Floor
    let is_floor = (id >= F::new(0.5)) && (id < F::new(1.5));
    let r = select(is_floor, arch.floor_mat_r, F::new(0.55));
    let g = select(is_floor, arch.floor_mat_g, F::new(0.52));
    let b = select(is_floor, arch.floor_mat_b, F::new(0.50));
    let rough = select(is_floor, arch.floor_mat_rough, F::new(0.8));
    let metal = select(is_floor, arch.floor_mat_metal, F::new(0.0));
    let emiss = select(is_floor, arch.floor_mat_emiss, F::new(0.0));
    let spec = select(is_floor, arch.floor_mat_spec, F::new(0.5));
    let gate = select(is_floor, arch.floor_mat_gate, F::new(1.0));
    // Ceiling
    let is_ceil = (id >= F::new(1.5)) && (id < F::new(2.5));
    let r = select(is_ceil, arch.ceil_mat_r, r);
    let g = select(is_ceil, arch.ceil_mat_g, g);
    let b = select(is_ceil, arch.ceil_mat_b, b);
    let rough = select(is_ceil, arch.ceil_mat_rough, rough);
    let metal = select(is_ceil, arch.ceil_mat_metal, metal);
    let emiss = select(is_ceil, arch.ceil_mat_emiss, emiss);
    let spec = select(is_ceil, arch.ceil_mat_spec, spec);
    let gate = select(is_ceil, arch.ceil_mat_gate, gate);
    // Pillars
    let is_pill = (id >= F::new(2.5)) && (id < F::new(3.5));
    let r = select(is_pill, arch.pillar_mat_r, r);
    let g = select(is_pill, arch.pillar_mat_g, g);
    let b = select(is_pill, arch.pillar_mat_b, b);
    let rough = select(is_pill, arch.pillar_mat_rough, rough);
    let metal = select(is_pill, arch.pillar_mat_metal, metal);
    let emiss = select(is_pill, arch.pillar_mat_emiss, emiss);
    let spec = select(is_pill, arch.pillar_mat_spec, spec);
    let gate = select(is_pill, arch.pillar_mat_gate, gate);
    // Wall Arches
    let is_arch = (id >= F::new(3.5)) && (id < F::new(4.5));
    let r = select(is_arch, arch.arch_mat_r, r);
    let g = select(is_arch, arch.arch_mat_g, g);
    let b = select(is_arch, arch.arch_mat_b, b);
    let rough = select(is_arch, arch.arch_mat_rough, rough);
    let metal = select(is_arch, arch.arch_mat_metal, metal);
    let emiss = select(is_arch, arch.arch_mat_emiss, emiss);
    let spec = select(is_arch, arch.arch_mat_spec, spec);
    let gate = select(is_arch, arch.arch_mat_gate, gate);
    // Decor
    let is_decor = (id >= F::new(4.5)) && (id < F::new(5.5));
    let r = select(is_decor, arch.decor_mat_r, r);
    let g = select(is_decor, arch.decor_mat_g, g);
    let b = select(is_decor, arch.decor_mat_b, b);
    let rough = select(is_decor, arch.decor_mat_rough, rough);
    let metal = select(is_decor, arch.decor_mat_metal, metal);
    let emiss = select(is_decor, arch.decor_mat_emiss, emiss);
    let spec = select(is_decor, arch.decor_mat_spec, spec);
    let gate = select(is_decor, arch.decor_mat_gate, gate);

    SdfResult::<F> {
        d: F::new(0.0),
        r, g, b,
        roughness: rough,
        metallic: metal,
        emissive: emiss,
        specular: spec + gate, // gate reist additiv im spec-Feld (siehe Arch-Gate-Doku unten)
    }
}

/// 🟢 MATS v2: Arch-Gate isoliert (ohne den spec+gate-Trick — rechnet das
/// additive Packen von arch_material wieder auseinander).
#[cube]
pub fn arch_gate<F: Float>(arch: ArchParams<F>, arch_mat_id: F) -> F {
    let id = arch_mat_id.floor();
    let is_floor = (id >= F::new(0.5)) && (id < F::new(1.5));
    let gate = select(is_floor, arch.floor_mat_gate, F::new(1.0));
    let is_ceil = (id >= F::new(1.5)) && (id < F::new(2.5));
    let gate = select(is_ceil, arch.ceil_mat_gate, gate);
    let is_pill = (id >= F::new(2.5)) && (id < F::new(3.5));
    let gate = select(is_pill, arch.pillar_mat_gate, gate);
    let is_arch = (id >= F::new(3.5)) && (id < F::new(4.5));
    let gate = select(is_arch, arch.arch_mat_gate, gate);
    let is_decor = (id >= F::new(4.5)) && (id < F::new(5.5));
    select(is_decor, arch.decor_mat_gate, gate)
}

/// 🟢 MATS v2: Glow-RGB einer Arch-Komponente direkt aus ArchParams.
#[cube]
pub fn arch_glow<F: Float>(arch: ArchParams<F>, arch_mat_id: F) -> Vec3<F> {
    let id = arch_mat_id.floor();
    let is_floor = (id >= F::new(0.5)) && (id < F::new(1.5));
    let gr = select(is_floor, arch.floor_mat_glow_r, F::new(0.0));
    let gg = select(is_floor, arch.floor_mat_glow_g, F::new(0.0));
    let gb = select(is_floor, arch.floor_mat_glow_b, F::new(0.0));
    let is_ceil = (id >= F::new(1.5)) && (id < F::new(2.5));
    let gr = select(is_ceil, arch.ceil_mat_glow_r, gr);
    let gg = select(is_ceil, arch.ceil_mat_glow_g, gg);
    let gb = select(is_ceil, arch.ceil_mat_glow_b, gb);
    let is_pill = (id >= F::new(2.5)) && (id < F::new(3.5));
    let gr = select(is_pill, arch.pillar_mat_glow_r, gr);
    let gg = select(is_pill, arch.pillar_mat_glow_g, gg);
    let gb = select(is_pill, arch.pillar_mat_glow_b, gb);
    let is_arch = (id >= F::new(3.5)) && (id < F::new(4.5));
    let gr = select(is_arch, arch.arch_mat_glow_r, gr);
    let gg = select(is_arch, arch.arch_mat_glow_g, gg);
    let gb = select(is_arch, arch.arch_mat_glow_b, gb);
    let is_decor = (id >= F::new(4.5)) && (id < F::new(5.5));
    let gr = select(is_decor, arch.decor_mat_glow_r, gr);
    let gg = select(is_decor, arch.decor_mat_glow_g, gg);
    let gb = select(is_decor, arch.decor_mat_glow_b, gb);
    Vec3::<F>::new(gr, gg, gb)
}

/// Smooth-Min-Blend (identisch zur früheren Inline-Logik im Slot-Loop):
/// erster Treffer (min_dist noch 1000) → d_obj direkt, sonst polynomialer Blend.
#[cube]
fn blend<F: Float>(min_dist: F, d_obj: F, blend_factor: F) -> F {
    if min_dist > F::new(999.0) {
        d_obj
    } else {
        let h = (blend_factor - (min_dist - d_obj).abs()).max(F::new(0.0)) / blend_factor;
        min_dist.min(d_obj) - h * h * blend_factor * F::new(0.25)
    }
}

#[cube]
pub fn scene_sdf<F: Float>(
    p: Vec3<F>,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,           // 🟢 OPTIMIZATION 1: Flat f32 buffer for SlotData (100 * 8 = 800 f32)
    materials: &Tensor<F>,       // 🟢 OPTIMIZATION 1: Flat f32 buffer for MaterialData (100 * 4 = 400 f32)
    rotations: &Tensor<F>,       // 🟢 OPTIMIZATION A: CPU-precomputed 3×3-Matrix (100 * 9 = 900 f32)
    arch: ArchParams<F>,
    fold: FoldParams<F>,
) -> SdfResult<F> {
    // 🟢 TENSOR 6: Modulo-Grid-Konstanten dynamisch aus dem Faltungs-Register
    let cell_size = fold.cell_size;
    let half_cell = fold.half_cell;

    let grid_p_x = p.x - cell_size * ((p.x + half_cell) / cell_size).floor();
    let grid_p_y = p.y - cell_size * ((p.y + half_cell) / cell_size).floor();
    let grid_p_z = p.z - cell_size * ((p.z + half_cell) / cell_size).floor();

    let local_p = Vec3::<F>::new(grid_p_x, grid_p_y, grid_p_z);

    let mut min_dist = F::new(1000.0);

    let mut sum_r = F::new(0.0);
    let mut sum_g = F::new(0.0);
    let mut sum_b = F::new(0.0);
    let mut sum_rough = F::new(0.0);
    let mut sum_metal = F::new(0.0);
    let mut sum_emiss = F::new(0.0);
    let mut sum_spec = F::new(0.0);
    let mut sum_w = F::new(0.0);

    // 🟢 OPTIMIZATION 1: Stride-Adressierung in den 3 separaten Buffern.
    // SlotData stride = 8, MaterialData stride = 4, RotationData stride = 9 (Optimierung A: 3×3-Matrix).
    let slots_stride = usize::new(8);
    let materials_stride = usize::new(4);
    let rotations_stride = usize::new(9);

    let active_slots_us = usize::cast_from(active_slots);

    let mut i = usize::new(0);
    loop {
        if i >= usize::new(100) || i >= active_slots_us {
            break;
        }

        let slot_base = i * slots_stride;
        let obj_type = u32::cast_from(slots[slot_base]);

        if obj_type > u32::new(0) {
            let obj_size: F = slots[slot_base + usize::new(1)];
            let offset_x: F = slots[slot_base + usize::new(2)];
            let offset_y: F = slots[slot_base + usize::new(3)];
            let offset_z: F = slots[slot_base + usize::new(4)];
            let obj_r: F = slots[slot_base + usize::new(5)];
            let obj_g: F = slots[slot_base + usize::new(6)];
            let obj_b: F = slots[slot_base + usize::new(7)];

            let rot_base = i * rotations_stride;

            // 1. Die relative Position des Objekts berechnen (Translation)
            let shifted_p_x: F = p.x - offset_x;
            let shifted_p_y: F = p.y - offset_y;
            let shifted_p_z: F = p.z - offset_z;

            //=================================================================
            // 🟢 OPTIMIZATION A: Inverse Euler-Rotation als CPU-Precomputed
            // 3×3-Matrix (Z -> Y -> X rueckwaerts) — 9 FMA statt 6 sin/cos.
            // NOTE (Optimierung B): KEIN Bounding-Sphere-Skip auf shifted_p —
            // die Objekte werden per Fold in JEDER Zelle wiederholt (kopien
            // bei offset + k·cell); eine Kugel um das Slot-Offset würde ferne
            // Kopien auslöschen. Das Trig-Skip passiert korrekt IN
            // evaluate_dynamic_* auf dem gefalteten p_slot (objects.rs).
            //=================================================================
            let m00: F = rotations[rot_base];
            let m01: F = rotations[rot_base + usize::new(1)];
            let m02: F = rotations[rot_base + usize::new(2)];
            let m10: F = rotations[rot_base + usize::new(3)];
            let m11: F = rotations[rot_base + usize::new(4)];
            let m12: F = rotations[rot_base + usize::new(5)];
            let m20: F = rotations[rot_base + usize::new(6)];
            let m21: F = rotations[rot_base + usize::new(7)];
            let m22: F = rotations[rot_base + usize::new(8)];

            let rx2: F = m00 * shifted_p_x + m01 * shifted_p_y + m02 * shifted_p_z;
            let ry3: F = m10 * shifted_p_x + m11 * shifted_p_y + m12 * shifted_p_z;
            let rz3: F = m20 * shifted_p_x + m21 * shifted_p_y + m22 * shifted_p_z;

            let rotated_p = Vec3::<F>::new(rx2, ry3, rz3);

            // =========================================================================
            // UNENDLICHES RAUMFALTUNGS-GRID (auf rotierten lokalen Punkt)
            // =========================================================================
            let grid_p_x: F = rotated_p.x - cell_size * ((rotated_p.x + half_cell) / cell_size).floor();
            let grid_p_y: F = rotated_p.y - cell_size * ((rotated_p.y + half_cell) / cell_size).floor();
            let grid_p_z: F = rotated_p.z - cell_size * ((rotated_p.z + half_cell) / cell_size).floor();

            let p_slot = Vec3::<F>::new(grid_p_x, grid_p_y, grid_p_z);

            let mut d_obj: F = F::new(1000.0);
            if obj_type == u32::new(1) {
                d_obj = evaluate_dynamic_crystal::<F>(p_slot.clone(), time, obj_size);
            }
            if obj_type == u32::new(2) {
                d_obj = evaluate_dynamic_gyroid::<F>(p_slot.clone(), time, obj_size);
            }
            if obj_type == u32::new(3) {
                d_obj = evaluate_dynamic_torus::<F>(p_slot.clone(), time, obj_size);
            }

            if min_dist > F::new(999.0) {
                min_dist = d_obj;
            } else {
                let h = (blend_factor - (min_dist - d_obj).abs()).max(F::new(0.0)) / blend_factor;
                min_dist = min_dist.min(d_obj) - h * h * blend_factor * F::new(0.25);
            }

            //=================================================================
            // 🟢 OPTIMIZATION C: Material-Reads nur bei potentiellem Beitrag.
            // Der gewichtete PBR-Akkumulator (w = 1/max(d,0.025)²) liefert bei
            // d > 0.5 einen Beitrag < 4 — bei mehreren Slots vernachlässigbar;
            // Glow braucht nur `emissive`. Nur bei d < 0.5 (nah = sichtbar
            // relevant) werden alle 4 Material-Floats gelesen.
            //=================================================================
            if d_obj < F::new(0.5) {
                let mat_base = i * materials_stride;
                let obj_rough: F = materials[mat_base];
                let obj_metal: F = materials[mat_base + usize::new(1)];
                let obj_emiss: F = materials[mat_base + usize::new(2)];
                let obj_spec: F = materials[mat_base + usize::new(3)];

                // Unzerstörbarer, gewichteter Akkumulator für physikalische Eigenschaften
                let dist_max = d_obj.max(F::new(0.025));
                let w = F::new(1.0) / (dist_max * dist_max);

                sum_r += obj_r * w;
                sum_g += obj_g * w;
                sum_b += obj_b * w;
                sum_rough += obj_rough * w;
                sum_metal += obj_metal * w;
                sum_emiss += obj_emiss * w;
                sum_spec += obj_spec * w;
                sum_w += w;
            }
        }
        i += usize::new(1);
    }


       let mut core_r = F::new(1.0);
    let mut core_g = F::new(1.0);
    let mut core_b = F::new(1.0);
    let mut core_rough = F::new(0.5);
    let mut core_metal = F::new(0.0);
    let mut core_emiss = F::new(0.0);
    let mut core_spec = F::new(0.5);

    if sum_w > F::new(0.0) {
        core_r = sum_r / sum_w;
        core_g = sum_g / sum_w;
        core_b = sum_b / sum_w;
        core_rough = sum_rough / sum_w;
        core_metal = sum_metal / sum_w;
        core_emiss = sum_emiss / sum_w;
        core_spec = sum_spec / sum_w;
    }
    let core_system = SdfResult::<F> {
        d: min_dist,
        r: core_r,
        g: core_g,
        b: core_b,
        roughness: core_rough,
        metallic: core_metal,
        emissive: core_emiss,
        specular: core_spec,
    };

    // =========================================================================
    // 🟢 TENSOR 5: ARCHITEKTUR-GENERIERUNG (Datengetrieben statt starr)
    // =========================================================================
    let pillar_dist = arch.pillar_dist;
    let pillar_thick = arch.pillar_thick;
    let room_height = arch.room_height;
    let ceiling_thick = arch.ceiling_thick;
    let arch_radius = arch.arch_radius;
    let arch_height = arch.arch_height;
    let decor_freq = arch.decor_freq;
    let decor_depth = arch.decor_depth;
    let decor_thick = arch.decor_thick;

    let pillar_x = (local_p.x.abs() - pillar_dist).abs() - pillar_thick;
    let pillar_z = (local_p.z.abs() - pillar_dist).abs() - pillar_thick;
    let corner_pillars = pillar_x.max(pillar_z);

    let room_floor = local_p.y + room_height;
    let room_ceiling = room_height - local_p.y;
    let floor_and_ceiling = room_floor.min(room_ceiling) - ceiling_thick;

    let arch_z =
        (local_p.x * local_p.x + (local_p.y - arch_height) * (local_p.y - arch_height)).sqrt()
            - arch_radius;
    let arch_x =
        (local_p.z * local_p.z + (local_p.y - arch_height) * (local_p.y - arch_height)).sqrt()
            - arch_radius;
    let wall_arches = arch_z.min(arch_x);

    let mut arch_d = corner_pillars.min(floor_and_ceiling);
    arch_d = arch_d.max(-wall_arches);

    let pillar_holes = ((local_p.x * decor_freq).sin().abs()
        + (local_p.y * decor_freq).cos().abs()
        + (local_p.z * decor_freq).sin().abs())
        * decor_depth;
    arch_d = arch_d.max(-(pillar_holes - decor_thick));

    // (Starre Raumarchitektur erhält Standard-PBR-Werte: Mattstein = roughness 0.8, metallic 0.0)
    let architecture = SdfResult::<F> {
        d: arch_d,
        r: F::new(0.7),
        g: F::new(0.7),
        b: F::new(0.7),
        roughness: F::new(0.8),
        metallic: F::new(0.0),
        emissive: F::new(0.0),
        specular: F::new(0.2),
    };


    // =========================================================================
    // FINALE REINE SCHNITTAUSWERTUNG (Muss zwingend auf primitiver Ebene erfolgen!)
    // =========================================================================
        let mut final_d = F::new(1000.0);
    let mut final_r = F::new(1.0);
    let mut final_g = F::new(1.0);
    let mut final_b = F::new(1.0);

    // 🟢 NEU: Primitive Register für die PBR-Materialien anlegen
    let mut final_rough = F::new(0.5);
    let mut final_metal = F::new(0.0);
    let mut final_emiss = F::new(0.0);
    let mut final_spec = F::new(0.5);

    let check_core = core_system.clone();
    let check_arch = architecture.clone();

    if check_core.d < check_arch.d {
        final_d = check_core.d;
        final_r = check_core.r;
        final_g = check_core.g;
        final_b = check_core.b;
        // PBR-Zuweisung vom Core-System
        final_rough = check_core.roughness;
        final_metal = check_core.metallic;
        final_emiss = check_core.emissive;
        final_spec = check_core.specular;
    } else {
        final_d = check_arch.d;
        final_r = check_arch.r;
        final_g = check_arch.g;
        final_b = check_arch.b;
        // PBR-Zuweisung von der starren Raum-Architektur
        final_rough = check_arch.roughness;
        final_metal = check_arch.metallic;
        final_emiss = check_arch.emissive;
        final_spec = check_arch.specular;
    }

    // Baue das SdfResult erst ganz am Ende beim return frisch zusammen
    SdfResult::<F> {
        d: final_d,
        r: final_r,
        g: final_g,
        b: final_b,
        roughness: final_rough,
        metallic: final_metal,
        emissive: final_emiss,
        specular: final_spec,
    }
}

#[cube]
pub fn scene_sdf_normal<F: Float>(
    p: Vec3<F>,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,
    materials: &Tensor<F>,
    rotations: &Tensor<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
) -> Vec3<F> {
    let eps = F::new(0.002);
    let d = scene_sdf_dist::<F>(
        p.clone(), time, blend_factor, active_slots, slots, rotations, arch.clone(), fold.clone()
    );
    
    let p_x = Vec3::<F>::new(p.x + eps, p.y, p.z);
    let p_y = Vec3::<F>::new(p.x, p.y + eps, p.z);
    let p_z = Vec3::<F>::new(p.x, p.y, p.z + eps);
    
    let nx = scene_sdf_dist::<F>(p_x, time, blend_factor, active_slots, slots, rotations, arch.clone(), fold.clone()) - d;
    let ny = scene_sdf_dist::<F>(p_y, time, blend_factor, active_slots, slots, rotations, arch.clone(), fold.clone()) - d;
    let nz = scene_sdf_dist::<F>(p_z, time, blend_factor, active_slots, slots, rotations, arch, fold) - d;
    
    let len_sq = nx * nx + ny * ny + nz * nz;
    let mut out_x = F::new(0.0);
    let mut out_y = F::new(1.0);
    let mut out_z = F::new(0.0);

    if len_sq > F::new(1e-12) {
        let n = Vec3::<F>::new(nx, ny, nz).normalize();
        out_x = n.x;
        out_y = n.y;
        out_z = n.z;
    }

    Vec3::<F>::new(out_x, out_y, out_z)
}

/// 🟢 OPTIMIZATION E: Normalen-Variante, die die zentrale Distanz `d0`
/// (z. B. aus dem letzten Marsch-Schritt am Trefferpunkt) wiederverwendet —
/// 3 statt 4 scene_sdf_dist-Aufrufe.
#[cube]
pub fn scene_sdf_normal_offsets<F: Float>(
    p: Vec3<F>,
    d0: F,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,
    rotations: &Tensor<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
) -> Vec3<F> {
    let eps = F::new(0.002);
    let p_x = Vec3::<F>::new(p.x + eps, p.y, p.z);
    let p_y = Vec3::<F>::new(p.x, p.y + eps, p.z);
    let p_z = Vec3::<F>::new(p.x, p.y, p.z + eps);
    
    let nx = scene_sdf_dist::<F>(p_x, time, blend_factor, active_slots, slots, rotations, arch.clone(), fold.clone()) - d0;
    let ny = scene_sdf_dist::<F>(p_y, time, blend_factor, active_slots, slots, rotations, arch.clone(), fold.clone()) - d0;
    let nz = scene_sdf_dist::<F>(p_z, time, blend_factor, active_slots, slots, rotations, arch, fold) - d0;
    
    let len_sq = nx * nx + ny * ny + nz * nz;
    let mut out_x = F::new(0.0);
    let mut out_y = F::new(1.0);
    let mut out_z = F::new(0.0);

    if len_sq > F::new(1e-12) {
        let n = Vec3::<F>::new(nx, ny, nz).normalize();
        out_x = n.x;
        out_y = n.y;
        out_z = n.z;
    }

    Vec3::<F>::new(out_x, out_y, out_z)
}

#[cube]
pub fn scene_sdf_dist<F: Float>(
    p: Vec3<F>,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,
    rotations: &Tensor<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
) -> F {
    let cell_size = fold.cell_size;
    let half_cell = fold.half_cell;

    let local_p = Vec3::<F>::new(
        p.x - cell_size * ((p.x + half_cell) / cell_size).floor(),
        p.y - cell_size * ((p.y + half_cell) / cell_size).floor(),
        p.z - cell_size * ((p.z + half_cell) / cell_size).floor(),
    );

    let mut min_dist = F::new(1000.0);
    let slots_stride = usize::new(8);
    let rotations_stride = usize::new(9); // 🟢 OPTIMIZATION A: 3×3-Matrix (CPU-precomputed)
    let active_slots_us = usize::cast_from(active_slots);

    let mut i = usize::new(0);
    loop {
        if i >= usize::new(100) || i >= active_slots_us {
            break;
        }

        let slot_base = i * slots_stride;
        let obj_type = u32::cast_from(slots[slot_base]);

        if obj_type > u32::new(0) {
            let obj_size: F = slots[slot_base + usize::new(1)];
            let shifted_p_x: F = p.x - slots[slot_base + usize::new(2)];
            let shifted_p_y: F = p.y - slots[slot_base + usize::new(3)];
            let shifted_p_z: F = p.z - slots[slot_base + usize::new(4)];

            let rot_base = i * rotations_stride;

            //=================================================================
            // 🟢 OPTIMIZATION A: Inverse Euler-Rotation als CPU-Precomputed
            // 3×3-Matrix (Z -> Y -> X rueckwaerts) — 9 FMA statt 6 sin/cos.
            // NOTE (Optimierung B): KEIN Bounding-Sphere-Skip auf shifted_p —
            // die Objekte werden per Fold in JEDER Zelle wiederholt (kopien
            // bei offset + k·cell); eine Kugel um das Slot-Offset würde ferne
            // Kopien auslöschen. Das Trig-Skip passiert korrekt IN
            // evaluate_dynamic_* auf dem gefalteten p_slot (objects.rs).
            //=================================================================
            let m00: F = rotations[rot_base];
            let m01: F = rotations[rot_base + usize::new(1)];
            let m02: F = rotations[rot_base + usize::new(2)];
            let m10: F = rotations[rot_base + usize::new(3)];
            let m11: F = rotations[rot_base + usize::new(4)];
            let m12: F = rotations[rot_base + usize::new(5)];
            let m20: F = rotations[rot_base + usize::new(6)];
            let m21: F = rotations[rot_base + usize::new(7)];
            let m22: F = rotations[rot_base + usize::new(8)];

            let rx2: F = m00 * shifted_p_x + m01 * shifted_p_y + m02 * shifted_p_z;
            let ry3: F = m10 * shifted_p_x + m11 * shifted_p_y + m12 * shifted_p_z;
            let rz3: F = m20 * shifted_p_x + m21 * shifted_p_y + m22 * shifted_p_z;

            // UNENDLICHES RAUMFALTUNGS-GRID (auf rotierten lokalen Punkt)
            let p_slot = Vec3::<F>::new(
                rx2 - cell_size * ((rx2 + half_cell) / cell_size).floor(),
                ry3 - cell_size * ((ry3 + half_cell) / cell_size).floor(),
                rz3 - cell_size * ((rz3 + half_cell) / cell_size).floor(),
            );

            if obj_type == u32::new(1) {
                let d_obj = evaluate_dynamic_crystal::<F>(p_slot, time, obj_size);
                min_dist = blend::<F>(min_dist, d_obj, blend_factor);
            }
            if obj_type == u32::new(2) {
                let d_obj = evaluate_dynamic_gyroid::<F>(p_slot, time, obj_size);
                min_dist = blend::<F>(min_dist, d_obj, blend_factor);
            }
            if obj_type == u32::new(3) {
                let d_obj = evaluate_dynamic_torus::<F>(p_slot, time, obj_size);
                min_dist = blend::<F>(min_dist, d_obj, blend_factor);
            }
        }
        i += usize::new(1);
    }

    let pillar_x = (local_p.x.abs() - arch.pillar_dist).abs() - arch.pillar_thick;
    let pillar_z = (local_p.z.abs() - arch.pillar_dist).abs() - arch.pillar_thick;
    let corner_pillars = pillar_x.max(pillar_z);

    let room_floor = local_p.y + arch.room_height;
    let room_ceiling = arch.room_height - local_p.y;
    let floor_and_ceiling = room_floor.min(room_ceiling) - arch.ceiling_thick;

    let arch_z =
        (local_p.x * local_p.x + (local_p.y - arch.arch_height) * (local_p.y - arch.arch_height)).sqrt()
            - arch.arch_radius;
    let arch_x =
        (local_p.z * local_p.z + (local_p.y - arch.arch_height) * (local_p.y - arch.arch_height)).sqrt()
            - arch.arch_radius;
    let wall_arches = arch_z.min(arch_x);

    let mut arch_d = corner_pillars.min(floor_and_ceiling).max(-wall_arches);

    let pillar_holes = ((local_p.x * arch.decor_freq).sin().abs()
        + (local_p.y * arch.decor_freq).cos().abs()
        + (local_p.z * arch.decor_freq).sin().abs())
        * arch.decor_depth;
    arch_d = arch_d.max(-(pillar_holes - arch.decor_thick));

    min_dist.min(arch_d)
}

/// 🟢 MATERIAL_ID_FEATURE: Hit-Ergebnis mit Material-ID (MATERIAL_ID_FEATURE.md §2.1).
#[derive(Copy, Clone, CubeType)]
#[cube(derive(Copy, Clone))]
pub struct SceneHit<F: Float> {
    pub mat: SdfResult<F>,
    pub mat_id: F,
}

#[cube]
pub fn scene_sdf_id<F: Float>(
    p: Vec3<F>,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,
    materials: &Tensor<F>,
    rotations: &Tensor<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
) -> SceneHit<F> {
    let mat = scene_sdf::<F>(
        p, time, blend_factor, active_slots, slots, materials, rotations, arch, fold,
    );
    // PBR kommt aus MATS am Hit-Punkt (main_kernel ruft lookup_scene_material);
    // hier genügt die Distanz-Quelle: Slots dominieren normalerweise beim
    // Material-Mix. Arch-Overwrite passiert in scene_sdf_arch_id (Hot-Loop).
    SceneHit::<F> { mat, mat_id: F::new(0.0) }
}

/// 🟢 MATS v2: Distanz + mat_id des nächstliegenden Objekts.
/// Slot-Loop: mat_id aus `slot_mat_ids[i]` (GUI-Zuweisung, RenderSettings).
/// Arch-Komponenten werden einzeln bewertet; PBR/Glow/Gates reisen direkt in
/// ArchParams (5×12 floats, vom Host aus der Bibliothek gepackt).
#[cube]
pub fn scene_sdf_dist_id<F: Float>(
    p: Vec3<F>,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,
    rotations: &Tensor<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
    slot_mat_ids: [u32; 15],
) -> Vec2<F> {
    let cell_size = fold.cell_size;
    let half_cell = fold.half_cell;

    let local_p = Vec3::<F>::new(
        p.x - cell_size * ((p.x + half_cell) / cell_size).floor(),
        p.y - cell_size * ((p.y + half_cell) / cell_size).floor(),
        p.z - cell_size * ((p.z + half_cell) / cell_size).floor(),
    );

    let mut min_dist = F::new(1000.0);
    let mut min_id = F::new(0.0);
    let slots_stride = usize::new(8);
    let rotations_stride = usize::new(9);
    let active_slots_us = usize::cast_from(active_slots);

    let mut i = usize::new(0);
    loop {
        if i >= usize::new(15) || i >= active_slots_us {
            break;
        }

        let slot_base = i * slots_stride;
        let obj_type = u32::cast_from(slots[slot_base]);

        if obj_type > u32::new(0) {
            let obj_size: F = slots[slot_base + usize::new(1)];
            let shifted_p_x: F = p.x - slots[slot_base + usize::new(2)];
            let shifted_p_y: F = p.y - slots[slot_base + usize::new(3)];
            let shifted_p_z: F = p.z - slots[slot_base + usize::new(4)];

            let rot_base = i * rotations_stride;
            let m00: F = rotations[rot_base];
            let m01: F = rotations[rot_base + usize::new(1)];
            let m02: F = rotations[rot_base + usize::new(2)];
            let m10: F = rotations[rot_base + usize::new(3)];
            let m11: F = rotations[rot_base + usize::new(4)];
            let m12: F = rotations[rot_base + usize::new(5)];
            let m20: F = rotations[rot_base + usize::new(6)];
            let m21: F = rotations[rot_base + usize::new(7)];
            let m22: F = rotations[rot_base + usize::new(8)];

            let rx2: F = m00 * shifted_p_x + m01 * shifted_p_y + m02 * shifted_p_z;
            let ry3: F = m10 * shifted_p_x + m11 * shifted_p_y + m12 * shifted_p_z;
            let rz3: F = m20 * shifted_p_x + m21 * shifted_p_y + m22 * shifted_p_z;

            let p_slot = Vec3::<F>::new(
                rx2 - cell_size * ((rx2 + half_cell) / cell_size).floor(),
                ry3 - cell_size * ((ry3 + half_cell) / cell_size).floor(),
                rz3 - cell_size * ((rz3 + half_cell) / cell_size).floor(),
            );

            // 🟢 MATS v2: mat_id aus der GUI-Zuweisung (slot_mat_ids[i]).
            let slot_mat_id = F::cast_from(slot_mat_ids[usize::cast_from(u32::cast_from(i))]);

            let mut d_obj: F = F::new(1000.0);
            if obj_type == u32::new(1) {
                d_obj = evaluate_dynamic_crystal::<F>(p_slot.clone(), time, obj_size);
            }
            if obj_type == u32::new(2) {
                d_obj = evaluate_dynamic_gyroid::<F>(p_slot.clone(), time, obj_size);
            }
            if obj_type == u32::new(3) {
                d_obj = evaluate_dynamic_torus::<F>(p_slot.clone(), time, obj_size);
            }

            if min_dist > F::new(999.0) {
                min_dist = d_obj;
                min_id = slot_mat_id;
            } else {
                let h = (blend_factor - (min_dist - d_obj).abs()).max(F::new(0.0)) / blend_factor;
                let old = min_dist;
                min_dist = old.min(d_obj) - h * h * blend_factor * F::new(0.25);
                // mat_id des nächstliegenden (Blends: das kleinere d gewinnt).
                min_id = select(d_obj < old, slot_mat_id, min_id);
            }
        }
        i += usize::new(1);
    }

    // ---- Architektur: Einzelbewertung mit mat_id 1..4 ----
    let pillar_x = (local_p.x.abs() - arch.pillar_dist).abs() - arch.pillar_thick;
    let pillar_z = (local_p.z.abs() - arch.pillar_dist).abs() - arch.pillar_thick;
    let corner_pillars = pillar_x.max(pillar_z);

    let room_floor = local_p.y + arch.room_height;
    let room_ceiling = arch.room_height - local_p.y;
    let floor_and_ceiling = room_floor.min(room_ceiling) - arch.ceiling_thick;

    let arch_z =
        (local_p.x * local_p.x + (local_p.y - arch.arch_height) * (local_p.y - arch.arch_height)).sqrt()
            - arch.arch_radius;
    let arch_x =
        (local_p.z * local_p.z + (local_p.y - arch.arch_height) * (local_p.y - arch.arch_height)).sqrt()
            - arch.arch_radius;
    let wall_arches = arch_z.min(arch_x);

    let mut arch_d = corner_pillars.min(floor_and_ceiling).max(-wall_arches);

    let pillar_holes = ((local_p.x * arch.decor_freq).sin().abs()
        + (local_p.y * arch.decor_freq).cos().abs()
        + (local_p.z * arch.decor_freq).sin().abs())
        * arch.decor_depth;
    arch_d = arch_d.max(-(pillar_holes - arch.decor_thick));

    // mat_id der Arch-Komponente: diejenige mit der kleinsten **Rohdistanz**
    // (VOR dem max-Trim — nach dem Trim sind floor/ceiling überall gleich,
    // was die Stripes auf der Decke verursachte).
    // 1 = Floor, 2 = Ceiling, 3 = Pillars, 4 = Wall Arches.
    // Floor vs Ceiling über das Vorzeichen der Rohdistanz:
    //   room_floor = y + H (negativ unter dem Boden), room_ceiling = H − y.
    let raw_floor_ceil = room_floor.min(room_ceiling);
    let base_id = select(
        corner_pillars <= raw_floor_ceil,
        F::new(3.0),
        select(local_p.y <= F::new(0.0), F::new(1.0), F::new(2.0)),
    );
    // Wall-Arch-Dominanz: nur wenn der Arch-Anteil die Rohdistanz wirklich
    // bestimmt (wall_arches liegt NÄHER an 0 als floor/ceiling/pillars) —
    // das max(-wall_arches)-Trim macht arch_d nur an der Arch-Fläche selbst
    // kleiner; verglichen wird gegen die ungetrimmte Rohdistanz.
    let raw_min = corner_pillars.min(raw_floor_ceil);
    let arch_id = select(
        wall_arches < raw_min,
        F::new(4.0),
        base_id,
    );

    let is_arch = arch_d < min_dist;
    Vec2::<F> {
        d: min_dist.min(arch_d),
        mat_id: select(is_arch, arch_id, min_id),
    }
}


