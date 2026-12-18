//! `kernel/pbr.rs` — PBR: Cook-Torrance (f16-safe).
#![allow(warnings)]

use cubecl::frontend::CubeType;
use cubecl::prelude::*;

use super::types::Vec3;

#[cube]
pub fn fresnel_schlick<F: Float>(cos_theta: F, f0: F) -> F {
    // Clamp away from 0.0 so powf(0.0, 5.0) never triggers exp2(-Inf) -> NaN in FastMath
    let one_minus = (F::new(1.0) - cos_theta).clamp(F::new(0.0005), F::new(1.0));
    let m2 = one_minus * one_minus;
    let f = m2 * m2 * one_minus; // Faster & NaN-free alternative to powf(5.0)!
    f0 + (F::new(1.0) - f0) * f
}

/// GGX-Normalverteilung: f16-sicher (verhindert d*d Subnormal-Underflow -> Inf/NaN).
#[cube]
pub fn d_ggx<F: Float>(n_dot_h: F, alpha: F) -> F {
    // Minimum alpha prevents a2 and d*d from underflowing f16 (~6.1e-5)
    let safe_alpha = alpha.max(F::new(0.035));
    let a2 = safe_alpha * safe_alpha;
    let d = (n_dot_h * n_dot_h * (a2 - F::new(1.0)) + F::new(1.0)).max(F::new(0.005));
    let pi = F::new(355.0) / F::new(113.0);
    let denom = (pi * d * d).max(F::new(0.0005));
    (a2 / denom).clamp(F::new(0.0), F::new(100.0))
}

/// Smith-Schlick-Geometrie: Maskierung/Schattierung der Mikrofacetten.
#[cube]
pub fn g_smith<F: Float>(n_dot_v: F, n_dot_l: F, alpha: F) -> F {
    let k = (alpha + F::new(1.0)) * (alpha + F::new(1.0)) / F::new(8.0);
    let gv = n_dot_v / (n_dot_v * (F::new(1.0) - k) + k).max(F::new(0.001));
    let gl = n_dot_l / (n_dot_l * (F::new(1.0) - k) + k).max(F::new(0.001));
    gv * gl
}

/// ACES-Narkowicz-Tone-Mapping: verhindert f16 x*x > 65504 Overflow.
#[cube]
pub fn aces_tonemap<F: Float>(x: F) -> F {
    let xc = x.clamp(F::new(0.0), F::new(120.0));
    let a = F::new(2.51);
    let b = F::new(0.03);
    let c = F::new(2.43);
    let d = F::new(0.59);
    let e = F::new(0.14);
    (xc * (a * xc + b)) / (xc * (c * xc + d) + e)
}

#[cube]
pub fn cook_torrance_light<F: Float>(
    albedo: Vec3<F>,
    normal: Vec3<F>,
    light_dir: Vec3<F>,
    view_dir: Vec3<F>,
    light_color: Vec3<F>,
    intensity: F,
    roughness: F,
    metallic: F,
    specular: F,
) -> Vec3<F> {
    let eps: F = F::new(0.002);
    let pi: F = F::new(355.0) / F::new(113.0);
    let n_dot_l = normal.dot(light_dir.clone()).max(F::new(0.0));
    let n_dot_v = normal.dot(view_dir.clone()).max(eps);
    let h = light_dir.add(view_dir).normalize();
    let n_dot_h = normal.dot(h.clone()).max(F::new(0.0));
    let l_dot_h = light_dir.dot(h).max(F::new(0.0));

    let f0_scalar = F::new(0.04) * (F::new(1.0) + specular * F::new(3.0));

    let albedo_x: F = albedo.x;
    let albedo_y: F = albedo.y;
    let albedo_z: F = albedo.z;

    let f0 = Vec3::<F>::new(
        f0_scalar + (albedo_x - f0_scalar) * metallic,
        f0_scalar + (albedo_y - f0_scalar) * metallic,
        f0_scalar + (albedo_z - f0_scalar) * metallic,
    );

    let alpha = roughness * roughness;
    let d = d_ggx::<F>(n_dot_h, alpha);
    let g = g_smith::<F>(n_dot_v, n_dot_l, alpha);

    let f0_x: F = f0.x;
    let f0_y: F = f0.y;
    let f0_z: F = f0.z;
    let f = fresnel_schlick::<F>(l_dot_h, f0_x);

    let denom = (n_dot_v * n_dot_l * F::new(4.0)).max(eps);
    let spec_brdf = (d * g * f / denom).clamp(F::new(0.0), F::new(50.0));

    let kd = (F::new(1.0) - f) * (F::new(1.0) - metallic);

    let diff_r = kd * albedo_x / pi * n_dot_l;
    let diff_g = kd * albedo_y / pi * n_dot_l;
    let diff_b = kd * albedo_z / pi * n_dot_l;

    let spec_r = spec_brdf * f0_x;
    let spec_g = spec_brdf * f0_y;
    let spec_b = spec_brdf * f0_z;

    let lc_x: F = light_color.x;
    let lc_y: F = light_color.y;
    let lc_z: F = light_color.z;

    Vec3::<F>::new(
        (diff_r + spec_r) * lc_x * intensity,
        (diff_g + spec_g) * lc_y * intensity,
        (diff_b + spec_b) * lc_z * intensity,
    )
}
