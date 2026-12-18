//! `kernel/ao.rs` — Ambient Occlusion: calculate_ao (optimized).
#![allow(warnings)]

use cubecl::frontend::CubeType;
use cubecl::prelude::*;

use super::scene::scene_sdf_dist;
use super::statue_grid::{objects_min_bound_distance, scene_map_with_material};
use super::types::{ArchParams, FoldParams, Vec3};

#[cube]
pub fn calculate_ao<F: Float>(
    p: Vec3<F>,
    normal: Vec3<F>,
    time: F,
    blend_factor: F,
    active_slots: u32,
    slots: &Tensor<F>,
    materials: &Tensor<F>,
    rotations: &Tensor<F>,
    arch: ArchParams<F>,
    fold: FoldParams<F>,
    objects: &Tensor<F>,
    bound_offset: F,
    ao_iterations: u32,
) -> F {
    let mut occ = F::new(0.0);
    let mut sca = F::new(1.0);

    let mut i = u32::new(0);
    loop {
        if i >= ao_iterations {
            break;
        }
        i += u32::new(1);

        let hr = F::cast_from(i) * F::new(0.15);
        let ao_pos = p.clone().add(normal.clone().scale(hr));

        // Distance-only SDF (skips all 8 PBR channel reads & weighted blending!)
        let mut dd = scene_sdf_dist::<F>(
            ao_pos.clone(), time, blend_factor, active_slots,
            slots, rotations,
            arch.clone(), fold.clone(),
        );
        
        // Only sample the 3D voxel grid if ao_pos is inside a bounding sphere
        let grid_bound_d = objects_min_bound_distance::<F>(
            ao_pos.clone(), objects, bound_offset,
        );
        if grid_bound_d < dd {
            let plan_res = scene_map_with_material::<F>(
                ao_pos, objects, bound_offset, false,
            );
            if plan_res.d < dd {
                dd = plan_res.d;
            }
        }

        occ += (hr - dd) * sca;
        sca *= F::new(0.90);
    }

    (F::new(1.0) - (occ * F::new(0.5))).max(F::new(0.3))
}
