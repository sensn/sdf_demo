//! `kernel/shadows.rs` — Weiche Schatten: calculate_soft_shadow (optimized).
#![allow(warnings)]

use cubecl::frontend::CubeType;
use cubecl::prelude::*;

use super::scene::scene_sdf_dist;
use super::statue_grid::{objects_min_bound_distance, scene_map_with_material};
use super::types::{ArchParams, FoldParams, Vec3};

#[cube]
pub fn calculate_soft_shadow<F: Float>(
    ro: Vec3<F>,
    rd: Vec3<F>,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,
    rotations: &Tensor<F>,
    mats: &Tensor<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
    objects: &Tensor<F>,
    bound_offset: F,
    shadow_softness_k: F,
) -> F {
    let mut res = F::new(1.0);
    let mut t = F::new(0.04);
    let t_max = F::new(25.0);

    let mut step = u32::new(0);
    loop {
        if step >= u32::new(24) {
            break;
        }

        let p = ro.clone().add(rd.clone().scale(t));
        
        // Distance-only SDF (skips all 8 PBR channel reads & weighted blending!)
        // 🟢 MATERIAL_ID_FEATURE: mats-Param (ABI-Konsistenz; Distanz braucht
        // keine Materialien — scene_sdf_dist bleibt dist-only).
        let mut h = scene_sdf_dist::<F>(
            p.clone(), time, blend_factor, active_slots,
            slots, rotations,
            arch.clone(), fold.clone(),
        );
        
        // Guard expensive 3D voxel grid lookup with cheap header sphere check
        let grid_bound_d = objects_min_bound_distance::<F>(
            p.clone(), objects, bound_offset,
        );
        if grid_bound_d < h {
            let plan_res = scene_map_with_material::<F>(
                p, objects, bound_offset, false,
            );
            if plan_res.d < h {
                h = plan_res.d;
            }
        }

        if h < F::new(0.001) {
            res = F::new(0.0);
            break;
        }
        
        res = res.min(shadow_softness_k * h / t);
        
        if res < F::new(0.02) {
            res = F::new(0.0);
            break;
        }

        t += h.max(F::new(0.04));
        if t > t_max {
            break;
        }

        step += u32::new(1);
    }

    res.max(F::new(0.2))
}
