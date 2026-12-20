//! `kernel/reflection.rs` — 1-Bounce-Reflexion (optimized for Vega 8).
#![allow(warnings)]

use cubecl::frontend::CubeType;
use cubecl::prelude::*;

use super::pbr::cook_torrance_light;
use super::scene::{scene_sdf_normal, scene_sdf_dist_id, lookup_scene_material, accumulate_glow, material_gate, arch_material, arch_glow, mats_stride};
use super::statue_grid::{
    calculate_normal, objects_min_bound_distance, scene_map_with_material,
};
use super::types::{ArchParams, EnvSettings, FoldParams, RenderSettings, Vec3};

#[cube]
pub fn trace_reflection<F: Float>(
    ro: Vec3<F>,
    rd: Vec3<F>,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,
    materials: &Tensor<F>,
    rotations: &Tensor<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
    objects: &Tensor<F>,
    mats: &Tensor<F>,
    bound_offset: F,
    bg_color: Vec3<F>,
    max_dist: F,
    reflection_max_steps: u32,
    env: EnvSettings<F>,
    render: RenderSettings<F>,
) -> Vec3<F> {
    let mut t = F::new(0.02);
    let mut hit_dist = max_dist;
    let mut i = u32::new(0);

    // 1 = Slot/Arch (scene_sdf), 2 = Bounding-Shell, 3 = Grid
    let mut hit_mat_source = u32::new(0);
    let mut hit_mat_id = F::new(0.0);

    // 🟢 MATS v2: Glow über MATS (Slots/Grid) und ArchParams (Arch).
    let mut glow_rgb = Vec3::<F>::new(F::new(0.0), F::new(0.0), F::new(0.0));
    // 🟢 MATS v2: Grenze der Bibliothek (Elemente) für sichere MATS-Reads.
    let mats_len = mats.len();

    loop {
        if i >= reflection_max_steps {
            break;
        }
        let p = ro.clone().add(rd.clone().scale(t));

        // 🟢 MATS v2: dist_id liefert (d, mat_id) des nächsten Objekts —
        // Slot-mat_ids kommen aus render.slot_mat_ids (GUI-Zuweisung).
        let step_hit = scene_sdf_dist_id::<F>(
            p.clone(), time, blend_factor, active_slots,
            slots, rotations, arch.clone(), fold.clone(), render.slot_mat_ids,
        );
        let mut d = step_hit.d;
        let mut step_mat_id = step_hit.mat_id;
        let mut step_source = u32::new(1);

        // Guard 3D voxel grid lookup with cheap bounding sphere check
        let grid_bound_d = objects_min_bound_distance::<F>(
            p.clone(), objects, bound_offset,
        );
        if grid_bound_d < d {
            let plan_res = scene_map_with_material::<F>(
                p.clone(), objects, bound_offset, false,
            );
            if plan_res.d < d {
                d = plan_res.d;
                step_source = select(plan_res.mat_id > F::new(1.5), u32::new(3), u32::new(2));
                // 🟢 MATS v2: Grid-mat_id (21+slot) → Bibliotheks-ID übersetzen.
                let grid_slot_f = (plan_res.mat_id - F::new(21.0)).max(F::new(0.0));
                let grid_slot_us = usize::cast_from(u32::cast_from(grid_slot_f.floor().min(F::new(3.0))));
                let mapped = F::cast_from(render.sdf_mat_ids[grid_slot_us]);
                hit_mat_id = select(
                    plan_res.mat_id > F::new(20.5),
                    mapped,
                    plan_res.mat_id,
                );
                step_mat_id = hit_mat_id;
            }
        }

        // 🟢 MATS v2: Glow — Slot/Grid über MATS (mats_len-Grenze), Arch aus
        // ArchParams. (Feldweise Addition — Vec3-Assign im Expand-Context verboten.)
        let arch_lo = step_mat_id >= F::new(0.5);
        let arch_hi = step_mat_id < F::new(5.5);
        let is_arch_hit = arch_lo && arch_hi;
        if is_arch_hit {
            let arch_mat = arch_glow::<F>(arch.clone(), step_mat_id);
            let kernel = F::new(0.01) / (d + F::new(0.02));
            glow_rgb.x += kernel * arch_mat.x;
            glow_rgb.y += kernel * arch_mat.y;
            glow_rgb.z += kernel * arch_mat.z;
        } else {
let glow_add = accumulate_glow::<F>(mats, slots, materials, step_mat_id, d, mats_len);
            glow_rgb.x += glow_add.x;
            glow_rgb.y += glow_add.y;
            glow_rgb.z += glow_add.z;
        }

        if !(d >= F::new(0.002)) {
            hit_dist = t;
            hit_mat_source = step_source;
            hit_mat_id = step_mat_id;
            break;
        }

        t += d;
        if t > max_dist {
            break;
        }
        i += u32::new(1);
    }

    let mut out_r = bg_color.x;
    let mut out_g = bg_color.y;
    let mut out_b = bg_color.z;

    if hit_dist < max_dist {
        let p = ro.add(rd.clone().scale(hit_dist));

        // 🟢 MATS v2: Material am Treffer — Arch aus ArchParams, sonst MATS
        // (feldweise Zuweisung — If-Else-Struct-Assign ist expand-unsafe).
        let h_arch_lo = hit_mat_id >= F::new(0.5);
        let h_arch_hi = hit_mat_id < F::new(5.5);
        let is_arch_hit = h_arch_lo && h_arch_hi;

        let mut hit_r = bg_color.x;
        let mut hit_g = bg_color.y;
        let mut hit_b = bg_color.z;
        let mut hit_rough = F::new(0.5);
        let mut hit_metal = F::new(0.0);
        let mut hit_emiss = F::new(0.0);
        let mut hit_spec = F::new(0.5);

        if is_arch_hit {
            let m = arch_material::<F>(arch.clone(), hit_mat_id);
            hit_r = m.r;
            hit_g = m.g;
            hit_b = m.b;
            hit_rough = m.roughness;
            hit_metal = m.metallic;
            hit_emiss = m.emissive;
            hit_spec = m.specular;
        } else {
            let m = lookup_scene_material::<F>(mats, hit_mat_id, mats_len);
            hit_r = m.r;
            hit_g = m.g;
            hit_b = m.b;
            hit_rough = m.roughness;
            hit_metal = m.metallic;
            hit_emiss = m.emissive;
            hit_spec = m.specular;
        }

        // Compute ONLY the normal for the surface actually hit (saves 4–6 SDF evaluations!)
        let mut n_x = F::new(0.0);
        let mut n_y = F::new(1.0);
        let mut n_z = F::new(0.0);

        if hit_mat_source >= u32::new(2) {
            let n = calculate_normal::<F>(p.clone(), objects, bound_offset);
            n_x = n.x;
            n_y = n.y;
            n_z = n.z;
        } else {
            let n = scene_sdf_normal::<F>(
                p.clone(), time, blend_factor, active_slots,
                slots, materials, rotations, arch.clone(), fold.clone(),
            );
            n_x = n.x;
            n_y = n.y;
            n_z = n.z;
        }
        let normal = Vec3::<F>::new(n_x, n_y, n_z);

        let key_light_pos = Vec3::<F>::new(
            env.key_light_pos.x,
            env.key_light_pos.y,
            env.key_light_pos.z,
        );
        let key_color = Vec3::<F>::new(env.key_color.x, env.key_color.y, env.key_color.z);
        let fill_light_pos = Vec3::<F>::new(F::new(-5.0), F::new(3.0), F::new(-3.0));
        let rim_light_pos = Vec3::<F>::new(F::new(0.0), F::new(6.0), F::new(5.0));

        let key_dir = key_light_pos.sub(p.clone()).normalize();
        let fill_dir = fill_light_pos.sub(p.clone()).normalize();
        let rim_dir = rim_light_pos.sub(p).normalize();
        let view_dir = rd.scale(F::new(-1.0)).normalize();

        let fill_color = Vec3::<F>::new(F::new(0.25), F::new(0.40), F::new(0.60));
        let rim_color = Vec3::<F>::new(F::new(0.50), F::new(0.70), F::new(1.00));
        let albedo = Vec3::<F>::new(hit_r, hit_g, hit_b);

        let mut light_r = F::new(0.0);
        let mut light_g = F::new(0.0);
        let mut light_b = F::new(0.0);

        if render.enable_key != u32::new(0) {
            let contrib = cook_torrance_light::<F>(
                albedo.clone(), normal.clone(), key_dir, view_dir.clone(),
                key_color, env.light_intensity, hit_rough, hit_metal, hit_spec,
            );
            light_r += contrib.x;
            light_g += contrib.y;
            light_b += contrib.z;
        }
        if render.enable_fill != u32::new(0) {
            let contrib = cook_torrance_light::<F>(
                albedo.clone(), normal.clone(), fill_dir, view_dir.clone(),
                fill_color, F::new(1.0), hit_rough, hit_metal, hit_spec,
            );
            light_r += contrib.x;
            light_g += contrib.y;
            light_b += contrib.z;
        }
        if render.enable_rim != u32::new(0) {
            let contrib = cook_torrance_light::<F>(
                albedo, normal, rim_dir, view_dir,
                rim_color, F::new(1.0), hit_rough, hit_metal, hit_spec,
            );
            light_r += contrib.x;
            light_g += contrib.y;
            light_b += contrib.z;
        }

        out_r = light_r + env.ambient_strength * hit_r + hit_emiss * hit_r;
        out_g = light_g + env.ambient_strength * hit_g + hit_emiss * hit_g;
        out_b = light_b + env.ambient_strength * hit_b + hit_emiss * hit_b;
    }

    out_r += glow_rgb.x;
    out_g += glow_rgb.y;
    out_b += glow_rgb.z;

    Vec3::<F>::new(out_r, out_g, out_b)
}
