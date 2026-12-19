---
name: sdf-kernel-architecture
description: Describes the complete CPU/GPU architecture of the SDF demo (CubeCL kernel, wgpu pipeline, ApplicationState packing, render loop, MATS material system) enabling agents to add new kernel features, host parameters, and wire them end-to-end. Links into KERNEL_ARCHITECTURE_GUIDE.md for in-depth implementation details and carries a self-update rule after kernel changes.
---

# SDF Kernel Architecture — Agent Skill

**Master reference:** `KERNEL_ARCHITECTURE_GUIDE.md` (repo root). This skill is a
compact map; the guide holds the details. Paragraph references like (G §5.2)
point into that file.

**Golden rule (G §18):** After ANY change to `src/kernel/`, `src/app_state.rs`,
`src/gpu_iced.rs`, or `src/shader_program.rs` — update the affected paragraphs of
KERNEL_ARCHITECTURE_GUIDE.md (§3 inventory, §5 ABI tables incl. §5.6 MATS, header
"Stand:" line) and this skill if paragraph numbers or core facts moved. Do this
as the last step of your task, unprompted. Material-system specifics:
MATERIAL_ID_FEATURE.md.

---

## 1. Stack in one paragraph

Rust `#[cube]`-annotated functions → CubeCL codegen → WGSL → wgpu compute on the
user's GPU (Vulkan / BrowserWebGPU). One entry point kernel
(`raymarch_sdf_kernel`, G §6) plus ~25 device helper functions (G §3). Host side:
`ApplicationState` (flat struct, G §12.1) → packing methods → wgpu buffers →
CubeCL launch (G §12.2). Rendering into an iced app via `shader::Primitive`
(G §13). All numbers below were verified against commit `c9b39ec2`.

## 2. File map (G §2)

| Path | Role |
|---|---|
| `src/kernel/types.rs` | `Vec3`/`SdfResult`/`smin` + **all Launch structs (ABI)** |
| `src/kernel/scene.rs` | `scene_sdf` (slots+arch+PBR), `scene_sdf_dist`, `scene_sdf_dist_id` (mat_id), `scene_sdf_normal(_offsets)`, `lookup_scene_material`, `accumulate_glow`, `blend` |
| `src/kernel/objects.rs` | 3 dynamic primitives: crystal (1), gyroid (2), torus (3) |
| `src/kernel/statue_grid.rs` | SDF grid-object tensor: trilinear sampling, sphere-bound guard, PBR, normals |
| `src/kernel/shadows.rs` / `ao.rs` / `fog.rs` | soft shadow (24 steps) / AO (GUI iterations) / Beer-Lambert fog |
| `src/kernel/pbr.rs` | Cook-Torrance + ACES (f16-safe clamps) |
| `src/kernel/reflection.rs` | 1-bounce reflection march |
| `src/kernel/main_kernel.rs` | `raymarch_sdf_kernel` entry point |
| `src/kernel/blur.rs` | INACTIVE experiment (cubek::tile API) — not linked in mod.rs |
| `src/app_state.rs` | state + `*_data()`/`*_launch()` packing |
| `src/gpu_iced.rs` | pipeline, handles, launch config, `GpuFloat` |
| `src/shader_program.rs` | iced primitive, **RENDER_SCALE** (currently 0.25) |
| `src/bin/test_kernel_launch.rs` | headless GPU test (readback, non-black assert) |

## 3. Tensor ABI at a glance (G §5 for full layouts)

| Tensor | Size (elements) | Layout |
|---|---|---|
| `output` (mut) | `w·h·3` | linear RGB, 3 floats/pixel |
| `slots` | 800 | 100 × stride 8: `[type, size, ox, oy, oz, r, g, b]` (G §5.2) |
| `materials` | 400 | 100 × stride 4 — **Legacy**, materialführend ist MATS (G §5.2) |
| `rotations` | **900** | 100 × stride **9**: CPU-precomputed 3×3 inverse rotation matrix, row-major (G §5.3) — replaces 6 sin/cos per slot per evaluation with 9 FMAs |
| `objects` | 1 048 672 | 4 headers × 24 f32 (`active,res,size,pad,center+pad,rotEuler+pad,PBR`) then 4 grids × 64³ ZYX (G §5.4) |
| `mats` | **dynamic** (n×12) | 🟢 MATS v2: library `[r,g,b, rough,metal,emiss,spec, gate, glow_r,glow_g,glow_b, pad]`, glow_rgb = albedo·emissive CPU-packed; buffer grows with library (G §5.6, MATERIAL_ID_FEATURE.md) |

**mat_id convention (MATS v2):** 0 = None/Shell · 1..5 = Arch defaults
(Floor, Ceiling, Pillars, WallArches, Decor) — packed into **ArchParams**
(5×12 floats, immediately visual) · 6..20 = slot objects, assignment via
`RenderSettings.slot_mat_ids: [u32; 15]` · 21..24 = SDF grid objects
(assignment via `sdf_mat_assign`, fallback: grid header + `sdf_reflection_gate`).
Kernel helpers: `lookup_scene_material(mats, id, mats_len)` (hit PBR),
`accumulate_glow(mats, id, d, mats_len)` (march glow),
`material_gate(mats, id, mats_len)`, `arch_material/arch_gate/arch_glow`
(ArchParams select chains), `scene_sdf_dist_id(p, …, slot_mat_ids)` →
`Vec2{d, mat_id}`.

Launch structs live in `types.rs`; their field order IS the ABI — mirror exactly
in `ApplicationState::*_launch()` (G §5.5). `vec3` params use `GpuVec3` with `_pad`.

## 4. How a frame flows (G §6, §13)

1. `SdfPrimitive::prepare` → `RENDER_SCALE` resize → `run_frame`.
2. `write_state_buffers`: 4 `queue.write_buffer` calls (same wgpu queue as
   CubeCL → ordering guaranteed).
3. `launch_kernel`: grid 8×8 threads, **N = 4usize** pixels per thread
   sequentially unrolled; CubeCount currently divides by VEC_N=2 (discrepancy,
   see G §15.2). `GpuFloat = f32` (G §15.1 — f16 gives no speedup on this
   backend: WGSL sin/cos/sqrt are f32-only, no v_pk codegen; f16 output also
   breaks the u32 blit → black screen).
4. Per pixel: camera ray → march ≤100 steps (`scene_sdf_dist_id` + guarded grid map,
   NaN-safe hit test `!(d >= 0.001)`, **MATS glow: slots/grid via accumulate_glow,
   arch via arch_glow(ArchParams)**) → material 3-way: arch ids 1..5 →
   `arch_material(ArchParams)`; in-library → `lookup_scene_material(mats, id,
   mats_len)`; else grid-header fallback → per-material gate
   (`min(MATS/Arch gate, global gate)`) → normal (3 dist-calls using march
   `hit_d`) → shadow (24 steps) → AO → Cook-Torrance ×3 lights → optional
   1-bounce reflection (≤32 steps, same MATS path) → glow + fog + ACES →
   write 3 floats.

## 5. Scene evaluation model (G §7, §8, §9)

- **Space fold**: `p − cell·floor((p+half)/cell)` applied (a) globally for the
  architecture and (b) per-slot after inverse rotation. Consequence: each slot
  object exists in EVERY fold cell (`offset + k·cell`). **Never** add a
  bounding-sphere skip on the un-folded `shifted_p` — it would delete far
  copies (documented rejection, G §14). Legal early-outs only inside
  `evaluate_dynamic_*` on the finite `p_slot`.
- **Slot loop cost**: runs in EVERY of the ~170 SDF evaluations per pixel
  (100 march + 24 shadow + 5 AO + ~36 normals/reflection). Per slot per
  evaluation: 9 FMA (matrix, after Opt A) + 3 div+floor (fold) + primitive
  trig. Materials (4 floats + 8 accumulator ops) only read when `d_obj < 0.5`.
- **Grid objects**: two-stage guard — `objects_min_bound_distance` (header-only
  sphere lower bound) gates the 4 MB trilinear voxel sampling. Grid headers
  still carry Euler angles (6 sin/cos when inside the sphere — rare by design).

## 6. Adding a feature end-to-end (G §17 checklist)

1. Kernel helper: `#[cube]`, generic `F: Float`, `F::new(...)` literals,
   turbofish constructors (`Vec3::<F>::new`), no early `return` mid-function.
2. New slot type: add `evaluate_dynamic_*` + dispatch in **both** loops
   (`scene_sdf` AND `scene_sdf_dist`).
3. New param: launch-struct field (types.rs, exact order) + `*_launch()` packer
   (app_state.rs) + kernel usage.
4. New buffer: constants (`*_COUNT`/`*_BYTES`) + handle + alloc + write +
   TensorArg in gpu_iced.rs; thread the param through all intermediate
   signatures (scene_sdf, scene_sdf_dist, shadows, ao, reflection, normals).
5. GUI: use skill `sdf-gui-mechanism`.
6. Verify: `cargo check` → `cargo run --release --bin test_kernel_launch`
   (expect ≈99% non-black, Ø-luminance ~0.17) → visual `sdf_demo_iced`.
7. **Update the guide (G §18) + this skill if facts moved.**

## 7. CubeCL gotchas (G §1, §16)

- E0283 on helper call → turbofish the generic: `blend::<F>(...)`.
- Struct assign in expand context (E0599 `__expand_assign_method`) → copy
  field-by-field (pattern: main_kernel.rs hit_res copy).
- Black output: `GpuFloat = f16` breaks the u32-word blit (G §15.1); keep f32
  or rework `shader.wgsl` pairing.
- Headless panic "WGPU_ADAPTER muss ... initialisiert sein" → call
  `gpu_iced::set_wgpu_adapter(instance, adapter)` before `SdfPipeline::new`
  (test_kernel_launch.rs does this).
- Per-function FastMath: everything except `AllowContraction`
  (contraction causes surface acne in SDF marching) (G §15.3).

## 8. Optimization state (G §14, OPTIMIZATION_STRATEGY.md, MATERIAL_ID_FEATURE.md)

Implemented: **A** matrix precompute (rotations stride 9, verified 2.8e-14),
**C** lazy material reads, **E** hit recycling + `scene_sdf_normal_offsets`,
**MATS v2** material system (slot-object-style library: 5 starter materials,
"+ New" button grows it, sliders edit selected material, dropdown assignment
in Obj/SDF tabs; arch materials packed in ArchParams — immediately visual;
uniform PBR + emissive glow for arch/slots/grid, per-material reflection gate),
RENDER_SCALE=0.25. Rejected: scene-level bounding skip (fold semantics),
f16/N-vectorization as FPS levers, pillar_holes skip. Full rationale:
`OPTIMIZATION_STRATEGY.md`; material system: `MATERIAL_ID_FEATURE.md`.
