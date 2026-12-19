# KERNEL_ARCHITECTURE_GUIDE.md

**SDF Demo — CubeCL-Raymarch-Kernel: komplette Architektur-Referenz**
**Stand:** 2026-12-19 · **Branch:** `fp16` · **Basis:** `c9b39ec2` + MATERIAL_ID_FEATURE (MATS) · **CubeCL:** 0.12.0-pre.2

> Dieser Guide beschreibt Syntax, Struktur und algorithmisches Design des
> Kernels in `src/kernel/` **und aller Hilfsfunktionen**. Zahlen-/ABI-Fakten
> wurden direkt aus dem Code verifiziert (nicht aus älteren Docs).
> Verwandte Dokumente: `OPTIMIZATION_STRATEGY.md` (FPS-Hebel, Begründungen),
> Skill `sdf-kernel-architecture` (Kurzfassung für Agents), Skill
> `sdf-gui-mechanism` (GUI-Seite).

---

## 0. Schnellnavigation (Paragraph-Index)

| § | Thema |
|---|---|
| 1 | [CubeCL-Syntax-Grundlagen](#1-cubecl-syntax-grundlagen) |
| 2 | [Modulstruktur & Dateiliste](#2-modulstruktur--dateiliste) |
| 3 | [Funktions-Inventar (alle 26 Funktionen)](#3-funktions-inventar) |
| 4 | [Aufrufgraph](#4-aufrufgraph) |
| 5 | [Daten-ABI: alle Tensoren & Launch-Structs](#5-daten-abi) |
| 6 | [`raymarch_sdf_kernel` — Haupt-Renderer (Algorithmus)](#6-raymarch_sdf_kernel--haupt-renderer) |
| 7 | [Scene-Module im Detail (scene.rs)](#7-scenemodule-im-detail) |
| 8 | [Dynamische Objekte (objects.rs)](#8-dynamische-objekte-objectsrs) |
| 9 | [SDF-Grid-Objekte (statue_grid.rs)](#9-sdf-grid-objekte-statue_gridrs) |
| 10 | [Shading-Helfer (shadows, ao, fog, pbr, reflection)](#10-shading-helfer) |
| 11 | [types.rs: Vec3/SdfResult/smin + Launch-Structs](#11-typesrs) |
| 12 | [Host-Seite: app_state.rs, gpu_iced.rs, Launch-Konfiguration](#12-host-seite) |
| 13 | [Render-Loop & Blit (shader_program.rs, shader.wgsl)](#13-render-loop--blit) |
| 14 | [Optimierungs-Implementierungsdetails (A/C/E + verworfene B)](#14-optimierungs-implementierungsdetails) |
| 15 | [f16 / Vektorisierung / FastMath — Fakten](#15-f16--vektorisierung--fastmath--fakten) |
| 16 | [Pitfalls & Debugging](#16-pitfalls--debugging) |
| 17 | [Checkliste: neue Kernel-Feature end-to-end](#17-checkliste-neue-kernel-feature-end-to-end) |
| 18 | [Self-Update-Protokoll dieses Guides](#18-self-update-protokoll) |

---

## 1. CubeCL-Syntax-Grundlagen

Der Kernel ist **kein** WGSL-Text, sondern normales Rust, das über das
`#[cube]`-Attribut-Macro in WGSL code-generiert wird (cubecl-wgpu-Backend).

| Element | Bedeutung | Beispiel aus dem Code |
|---|---|---|
| `#[cube]` | Markiert eine Funktion für Codegen (Kernel oder device-Helfer) | `#[cube] pub fn scene_sdf<F: Float>(…)` |
| `#[cube(launch, …)]` | Macht die Funktion zum Kernel-Einstiegspunkt; generiert `launch::<F>(…)`-Host-API | [main_kernel.rs:75](src/kernel/main_kernel.rs#L75) |
| `#[cube(fast_math = …)]` | Per-Funktion FastMath-Set (EnumSet) | [statue_grid.rs:121](src/kernel/statue_grid.rs#L121) |
| `#[cube(fast_math = FastMath::all().difference(FastMath::AllowContraction.into()))]` | **Alle** FastMath-Optimierungen außer Float-Contraction (FMA-Fusion) — verhindert Surface-Acne im Raymarch | Haupt-Attribut des Projekts |
| `F: Float` | Generischer Float-Typ (f32, f16, flex32, bf16 …) — **niemals** `f32` hart kodieren | jede Signatur |
| `F::new(1.0)` | Literal im Kernel (const-context) | überall |
| `F::cast_from(u32_val)` | Int→Float-Konvertierung im Kernel | `F::cast_from(y)` |
| `u32::cast_from(f)` / `usize::cast_from(…)` | Rück-/Quer-Konvertierungen | `usize::cast_from(active_slots)` |
| `usize::new(8)` | Const-Index-Literal (kein Rust-Literal möglich) | `slots[slot_base + usize::new(1)]` |
| `Tensor<F>` | Device-Buffer-Referenz; Index via `[usize]` | `rotations[rot_base]` |
| `#[cube(derive(Copy, Clone))]` auf `#[derive(CubeType)]`-Structs | Device-Struct mit passendem Expand-Typ | `Vec3<F>`, `SdfResult<F>` in types.rs |
| `#[derive(CubeType, CubeLaunch)]` | Struct als Kernel-Parameter (Host packt `XLaunch`-Typ) | `CameraSettings`, `EnvSettings`, `RenderSettings` … |
| `#[unroll] for lane in 0..N::value()` | Compile-Zeit-Loop-Entrollung (`N: Size`) | [main_kernel.rs:165](src/kernel/main_kernel.rs#L165) |
| `select(cond, a, b)` | Branchless-Ternary (WGSL `select`) | [main_kernel.rs:239](src/kernel/main_kernel.rs#L239) |
| `loop { if cond { break; } … }` | WGSL-Loop-Muster (kein `while`-Codegen in allen Versionen sicher) | alle Marches |
| `ABSOLUTE_POS_X/Y`, `UNIT_POS_X` | Builtin-Thread-Indices | [main_kernel.rs:91](src/kernel/main_kernel.rs#L91) |
| Turbofisch `Vec3::<F>::new(…)` | **Pflicht** bei Struct-Konstruktoren im Codegen (Inferenzabbruch sonst) | überall |
| Feldweise Kopie statt Struct-Assign | `SdfResultExpand` unterstützt kein ganzheitliches Assign im Expand-Context | [main_kernel.rs:261-268](src/kernel/main_kernel.rs#L261) |

**Wichtigste Regeln:**
1. **Kein `f32`/`f16` hart kodieren** — immer `F: Float` + `GpuFloat`-Alias hostseitig.
2. **Kein `return` in `#[cube]`-Funktionen** mit frühen Exits in der Mitte —
   Struktur über `if`/`mut` + finales Expression-Return (siehe fog.rs-Kommentar
   „Gültigkeitsprüfung ohne 'return'").
3. Struct-Konstruktoren immer mit Turbofisch.
4. `N: Size`-Generics werden beim `launch` als `usize`-Argument übergeben
   (z. B. `4usize`), im Kernel via `N::value()` gelesen.

---

## 2. Modulstruktur & Dateiliste

```
src/kernel/
├── mod.rs          Re-Exports (alter crate::kernel::X-Pfad bleibt gültig)
├── types.rs        Vec3/Vec2/SdfResult/GpuVec3, smin, smin_material, ALLE Launch-Structs (ABI)
├── objects.rs      3 dynamische SDF-Primitive: Crystal, Gyroid, Torus
├── scene.rs        scene_sdf / scene_sdf_dist / scene_sdf_normal(_offsets) + blend
├── statue_grid.rs  SDF-Grid-Objekt-Tensor: Sampling, Bounds, PBR, Normalen
├── shadows.rs      calculate_soft_shadow (24-Step-March)
├── ao.rs           calculate_ao (N-Iterationen, GUI-gesteuert)
├── fog.rs          integrate_volumetric_fog (Beer-Lambert)
├── reflection.rs   trace_reflection (1-Bounce)
├── pbr.rs          Cook-Torrance + ACES
├── main_kernel.rs  raymarch_sdf_kernel (Einstiegspunkt) + Blueprint-Structs (host, inaktiv)
└── blur.rs         fast_tiled_blur_kernel — INAKTIV (Experiment, nutzt cubek::tile-API, nicht gelinkt in mod.rs)
```

**Host-Dateien (nicht in `src/kernel/`, aber Teil der Kernel-Architektur):**
`src/app_state.rs` (State + Packing), `src/gpu_iced.rs` (Pipeline, Handles,
Launch), `src/shader_program.rs` (iced-Shader-Primitive, RENDER_SCALE),
`src/shader.wgsl` (Blit-Fragment), `src/sdf_preprocessor.rs` (OBJ→SDF-Bake),
`src/main_iced.rs` (iced-App), `src/bin/test_kernel_launch.rs` (Headless-Test).

---

## 3. Funktions-Inventar

Alle 26 Funktionen (Stand 2026-12-18, Zeilen verifiziert):

### main_kernel.rs
| Funktion | Signatur-Kurzform | Zeile | Aufgabe |
|---|---|---|---|
| `raymarch_sdf_kernel` | `(output, slots, materials, rotations, objects, camera, env, arch, fold, render)`, `F: Float + LaunchArg, N: Size`, `#[cube(launch, fast_math…)]` | 76 | Pro-Thread-Einstieg: N Pixel × 1 Raymarch + Shading + Output |
| `DerivedKernelConfig::new` | (host-only Rust, kein `#[cube]`) | 54 | Blueprint→Strategie (derzeit ungenutzt/Tod-Code) |

### scene.rs
| Funktion | Signatur-Kurzform | Zeile | Aufgabe |
|---|---|---|---|
| `mats_stride` | `() -> usize` | 14 | 🟢 MATS: Stride 12 als Konstante |
| `lookup_scene_material` | `(mats, mat_id) -> SdfResult<F>` | 24 | 🟢 MATS: PBR aus Material-Register (mat_id 1..16, sonst Stein-Default) |
| `accumulate_glow` | `(mats, mat_id, d) -> Vec3<F>` | 62 | 🟢 MATS: Glow-Beitrag `0.01/(d+0.02) · glow_rgb` (feldweise Addition nötig — kein Struct-Assign) |
| `blend` | `(min_dist, d_obj, blend_factor) -> F` (privat) | 79 | Polynomialer Smooth-Min + First-Hit-Sonderfall (min_dist>999) |
| `scene_sdf` | `(p, time, blend_factor, active_slots, slots, materials, rotations, arch, fold) -> SdfResult<F>` | 89 | Distanz + gewichtetes PBR-Material (Legacy-Pfad; materialführend ist jetzt MATS) |
| `scene_sdf_normal` | `(p, …, slots, materials, rotations, arch, fold) -> Vec3<F>` | 370 | Zentrale Differenzen, 4 × `scene_sdf_dist` |
| `scene_sdf_normal_offsets` | `(p, d0, …) -> Vec3<F>` | 413 | 🟢 OPT E: wie oben, aber Zentral-Distanz `d0` wird übergeben → 3 Aufrufe |
| `scene_sdf_dist` | `(p, time, blend_factor, active_slots, slots, rotations, arch, fold) -> F` | 449 | Distanz-only (keine Materials-Reads) für Schatten/AO/Normalen |
| `SceneHit` / `scene_sdf_id` | Struct `(mat, mat_id)` / Wrapper | 562/571 | 🟢 MATS: Hit+ID-Struct (Wrapper, mat_id=0 — Material via MATS am Hit) |
| `scene_sdf_dist_id` | `(p, …, slot_mat_ids: [u32;15]) -> Vec2{d, mat_id}` | 612 | 🟢 MATS v2: Distanz + mat_id; Slots mat_id aus GUI-Zuweisung (slot_mat_ids), Arch-Einzelbewertung (Floor=1, Ceiling=2, Pillars=3, WallArches=4) |
| `arch_material` / `arch_gate` / `arch_glow` | `(arch, arch_mat_id)` | 97/164/180 | 🟢 MATS v2: Arch-PBR/Gate/Glow direkt aus ArchParams (5×12 floats) — select-Kette über Floor/Ceiling/Pillars/WallArches/Decor |

### objects.rs
| Funktion | Zeile | SDF-Formel | Trig-Kosten |
|---|---|---|---|
| `evaluate_dynamic_crystal(p, time, size)` | 11 | Oktaeder `(|x|+|y|+|z|−size)·0.577` + 3 sin-Wellen (0.04 Amp., rotierend um Y mit `0.4·time`) | 2 + 3 sin |
| `evaluate_dynamic_gyroid(p, time, size)` | 28 | `sphere(p − [0, 0.2·sin(3.5t), 0], size) . max( gyroid/6 )` mit klassischem Gyroid `sin·cos+cos·sin+sin·cos` | 1 + 6 |
| `evaluate_dynamic_torus(p, time, size)` | 44 | Torus `r_major=size, r_minor=0.15·size`, animiert doppelt-rotiert (X: 0.6t, Y: 0.3t) | 4 |

### statue_grid.rs (SDF-Grid-Objekt-Tensor)
| Funktion | Zeile | Aufgabe |
|---|---|---|
| `sdf_grid_start()` | 29 | Basis-Offset der Grids hinter den N Headern (`MAX_SDF_OBJECTS·SDF_HEADER_STRIDE`) |
| `sdf_header_start(slot)` | 35 | `slot · SDF_HEADER_STRIDE` |
| `sample_sdf_grid(p, objects, grid_start, res, size)` | 48 | Trilineares Sampling eines 64³-Grids (ZYX-flattened, Clamp auf [0, res−2]) |
| `objects_min_bound_distance(p, objects, bound_offset)` | 122 | 🟢 Guard: min über Sphere-Bounds aller aktiven Grid-Slots (liest nur Header) |
| `sdf_object_pbr(objects, mat_id)` | 162 | PBR aus Header (mat_id = 2 + slot), Neutralwerte für mat_id 0 |
| `scene_map_with_material(p, objects, bound_offset, use_sphere_bound)` | 207 | Alle Grid-Slots: Sphere-Cull → Euler-Rotation → trilineares Sampling → (d, mat_id) |
| `calculate_normal(p, objects, bound_offset)` | 284 | Zentrale Differenzen über `scene_map_with_material` (4 Aufrufe) |

### shadows.rs / ao.rs / fog.rs
| Funktion | Zeile | Algorithmus |
|---|---|---|
| `calculate_soft_shadow(ro, rd, time, blend, active, slots, materials, rotations, arch, fold, objects, bound_offset, k)` (shadows.rs:12) | 24-Step-Marsch: `res = min(k·h/t)`, Abbruch bei `h<0.001` → 0, `res<0.02` → 0, `t>25` → Ende; Floor 0.2 |
| `calculate_ao(p, normal, time, blend, active, slots, materials, rotations, arch, fold, objects, bound_offset, ao_iterations)` (ao.rs:12) | Standard-SAO: `occ += (hr − dd)·sca`, `sca·=0.90`, `hr = i·0.15`; Clamp 0.3 |

| `integrate_volumetric_fog(ro, rd, hit_dist, max_dist, density, steps, falloff, min_falloff, max_depth, sample_offset)` (fog.rs:15) | Beer-Lambert: Riemann-Summe über `density·(1−y·falloff).max(min)` × step_len; Früh-Abbruch bei `optical_depth > max_depth`; `exp(−depth·sample_offset)` |

### pbr.rs
| Funktion | Zeile | Formel / Besonderheit |
|---|---|---|
| `fresnel_schlick(cos_theta, f0)` | 10 | `f0 + (1−f0)·(1−cos)⁵` — als `m²·m²·(1−cos)`, **NaN-frei** (clamp 0.0005) |
| `d_ggx(n_dot_h, alpha)` | 20 | GGX-Distribution; `alpha.min 0.035`, `d.max 0.005` (f16-Underflow-Schutz) |
| `g_smith(n_dot_v, n_dot_l, alpha)` | 32 | Smith-Schlick mit `k=(α+1)²/8`, div-Guards |
| `aces_tonemap(x)` | 41 | Narkowicz-ACES, Input-Clamp 120 |
| `cook_torrance_light(albedo, normal, light_dir, view_dir, light_color, intensity, roughness, metallic, specular)` | 52 | Vollständiges Cook-Torrance; `f0 = 0.04·(1+3·specular)` metall-lerped |

### reflection.rs
| Funktion | Zeile | Aufgabe |
|---|---|---|
| `trace_reflection(ro, rd, time, blend, active, slots, materials, rotations, arch, fold, objects, bound_offset, bg_color, max_dist, reflection_max_steps, env, render)` | 15 | 1-Bounce-Marsch (bis 32 Steps) mit `objects_min_bound_distance`-Guard, Glow-Akkumulation, Material pro Trefferquelle (1=Slot, 2=Shell, 3=Grid), Normale nur für den getroffenen Pfad, PBR mit Key/Fill/Rim |

### types.rs
| Funktion | Zeile | Aufgabe |
|---|---|---|
| `smin_material(a, b, k)` | 23 | Smooth-Min auf ganzen `SdfResult` (d + 7 PBR-Kanäle linear gemischt) — derzeit **ungenutzt** im Renderpfad (scene.rs blendet inline) |
| `smin(a, b, k)` | 123 | Skalarer Smooth-Min — derzeit **ungenutzt** |
| `Vec3::new/add/sub/scale/dot/length_sq/length/normalize` | 67–119 | Branchless normalize (1/len via max+sqrt — Wave64-Divergenz-Vermeidung auf Vega 8) |

### blur.rs (INAKTIV)
`fast_tiled_blur_kernel` (Zeile 14): Tile-basierter 3×3-Blur über
`cubek::tile`-API (`TileArg`, `Walk`, `SharedMemory`, `sync_notification`).
Nicht in `mod.rs` exportiert, nicht gelinkt — Experiment für spätere
Post-Processing-Pässe. **Nicht** anfassen ohne die cubek::tile-Doku.

---

## 4. Aufrufgraph

```
raymarch_sdf_kernel (F, N)
│
├─[per lane, unroll N]────────────────────────────────────────────────┐
│ ▸ PRIMÄR-MARSCH (max 100 Steps, t≤40)                               │
│   ├─ scene_sdf ──────────── blend ◄─ evaluate_dynamic_{crystal|gyroid|torus}
│   ├─ objects_min_bound_distance   (Header-Guard)                    │
│   └─ scene_map_with_material ◄─ sample_sdf_grid                     │
│        (nur wenn grid_bound_d < d)                                  │
│                                                                     │
│ ▸ HIT-SHADING (hit_dist<40):                                        │
│   ├─ Material: hit_res (Recycling) │ sdf_object_pbr                 │
│   ├─ Normale:  calculate_normal (Grid)                              │
│   │            scene_sdf_normal_offsets (Slots, d0 aus Marsch)      │
│   ├─ calculate_soft_shadow ─ scene_sdf_dist (24×)                   │
│   │                        └─ scene_map_with_material (guarded)     │
│   ├─ calculate_ao ────────── scene_sdf_dist (ao_iterations×)        │
│   │                        └─ scene_map_with_material (guarded)     │
│   ├─ cook_torrance_light × (key, fill, rim)                         │
│   └─ trace_reflection ────── scene_sdf (bis 32×)                    │
│            ├─ objects_min_bound_distance / scene_map_with_material  │
│            ├─ scene_sdf_normal_offsets | calculate_normal           │
│            └─ cook_torrance_light × 3                               │
│                                                                     │
│ ▸ FOG: integrate_volumetric_fog (Beer-Lambert, steps)               │
│ ▸ aces_tonemap × 3                                                  │
│ ▸ output[y·w + px] · 3 (R,G,B)                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**SDF-Aufruf-Budget pro Pixel** (Defaults: 100 march steps, 24 shadow, 5 AO,
32 reflection + 4+3 normalen): **~170 Szene-Evaluationen** — jeder davon
durchläuft den Slot-Loop (`active_slots`-Iteration). Deshalb dominieren die
Slot-Loop-Kosten die Frame-Zeit (Details: §14, `OPTIMIZATION_STRATEGY.md`).

---

## 5. Daten-ABI

### 5.1 Die 5 Tensoren (Kernel-Parameter)

| # | Tensor | Größe (Elemente) | Layout |
|---|---|---|---|
| 1 | `output` (mut) | `w·h·3` | RGB linear, 3 floats/Pixel (nicht gepackt) |
| 2 | `slots` | 800 | 100 × stride 8 (§5.2) |
| 3 | `materials` | 400 | 100 × stride 4 (§5.2) — Legacy, materialführend ist MATS |
| 4 | `rotations` | **900** | 100 × stride **9** — 🟢 OPT A: CPU-Matrizen (§5.3) |
| 5 | `objects` | 1 048 672 | 4 Header × 24 + 4 Grids × 262 144 (§5.4) |
| 6 | `mats` | **dynamisch** (n×12) | 🟢 MATS v2: Bibliothek (§5.6), Shape folgt der GUI-Bibliothek, Buffer wächst per Re-Allokation |

Dazu 5 Launch-Structs (§5.5) als Wert-Parameter.

### 5.2 slots + materials (dynamische Objekte)

```
slots[i*8 + 0] = obj_type   (0=inaktiv, 1=crystal, 2=gyroid, 3=torus)
slots[i*8 + 1] = obj_size
slots[i*8 + 2..5] = offset_x, offset_y, offset_z   (Objekt-Zentrum, Welt)
slots[i*8 + 5..8] = obj_r, obj_g, obj_b            (Albedo)

materials[i*4 + 0..4] = roughness, metallic, emissive, specular
```
Host: `ApplicationState::slots_data()` / `materials_data()` ([app_state.rs:374](src/app_state.rs#L374), [393](src/app_state.rs#L393)).
`active_slots` (in `RenderSettings`) begrenzt die Loop-Iteration (max 100).

### 5.3 rotations — OPT A: 3×3-Matrizen (Stride 9)

```
rotations[i*9 + 0..9] = m00 m01 m02 | m10 m11 m12 | m20 m21 m22   (row-major)
```
Bedeutung: `v' = M·v` mit `v = p − offset` liefert **exakt** die alte
Schritt-für-Schritt-Invers-Rotation (Z→Y→X rückwärts):
```
rx2 = m00·x + m01·y + m02·z      (m00=cz·cy,   m01=sz·cy,   m02=−sy)
ry3 = m10·x + m11·y + m12·z      (m10=cz·sy·sx−sz·cx, m11=cz·cx+sz·sy·sx, m12=cy·sx)
rz3 = m20·x + m21·y + m22·z      (m20=sz·sx+cz·sy·cx, m21=sz·sy·cx−cz·sx, m22=cy·cx)
```
Verifiziert: max-Fehler 2,8e-14 über 10 000 Zufalls-Rotationen, exakt bei
90°-Achstests (Python-Gegenprobe, siehe OPTIMIZATION_STRATEGY.md §8).
Host: `ApplicationState::rotations_data()` ([app_state.rs:408](src/app_state.rs#L408)),
Konstante `ROTATIONS_COUNT = MAX_SLOTS·9 = 900` ([gpu_iced.rs:49](src/gpu_iced.rs#L49)).

### 5.4 objects — SDF-Grid-Objekt-Tensor

```
[0 .. 96)                    HEADER: 4 Slots × 24 f32
  hdr+0  active (0/1)
  hdr+1  res   (64)
  hdr+2  size  (Welt-Ausdehnung, Kantenlänge)
  hdr+3  pad
  hdr+4..7 center (x, y, z, pad)
  hdr+8..11 rot (x, y, z Euler, pad)
  hdr+12..15 r, g, b, roughness
  hdr+16..18 metallic, emissive, specular
  hdr+19..23 pad
[96 .. 96+262144)            GRID 0 (64³, ZYX, index = x + res·(y + res·z))
[...]                        GRID 1..3
```
Host: `ApplicationState::sdf_objects_data()` ([app_state.rs:429](src/app_state.rs#L429))
— inaktive Slots bekommen ein geteiltes „weit-weg"-Grid (1e6, `OnceLock<Arc>`).

### 5.6 mats — MATS-Material-Register (🟢 MATS v2)

```
Dynamische Bibliothek: n Materialien × 12 floats, Stride 12:
  [0..3]   r, g, b            (Albedo)
  [3]      roughness
  [4]      metallic
  [5]      emissive
  [6]      specular
  [7]      reflection_gate    (per-Material Reflection-Gate 0..1)
  [8..11]  glow_r, glow_g, glow_b  (CPU-precompute = albedo·emissive)
  [11]     pad
```
**mat_id-Konvention** (MATERIAL_ID_FEATURE.md §2.1, v2):
`0` = None/Shell · `1..5` = Arch-Defaults (Floor, Ceiling, Pillars, WallArches,
Decor) — gepackt in **ArchParams** (5×12 floats, sofort visuell wirksam)
· `6..20` = Slot-Objekte (`6 + slot_index`, Zuweisung per **slot_mat_ids** in
RenderSettings) · `21..24` = SDF-Grid-Objekte (Zuweisung per `sdf_mat_assign`,
Fallback Grid-Header + `sdf_reflection_gate`).
Host: `ApplicationState::mats_data()` (dynamisch), Bibliothek `mats:
Vec<MaterialDef>` (wächst per „+ New“-Button), Assignments `arch_mat_ids`,
`slot_mat_assign`, `sdf_mat_assign`; Save/Load via `materials_to/from_text()`.
Kernel: `lookup_scene_material` / `accumulate_glow` / `material_gate`
(mit `mats.len()`-Grenze), `arch_material` / `arch_gate` / `arch_glow`
(ArchParams), `scene_sdf_dist_id` (mat_id-Ermittlung).

### 5.5 Launch-Structs (kernel/types.rs — ABI-Kontrakt)

| Struct | Felder (Reihenfolge = ABI!) |
|---|---|
| `CameraSettings<F>` | `position: GpuVec3<F>` (x,y,z,_pad), `yaw`, `pitch` |
| `EnvSettings<F>` | `key_light_pos: GpuVec3`, `light_intensity`, `key_color: GpuVec3`, `ambient_strength`, `bg_color: GpuVec3`, `fog_color: GpuVec3`, `fog_density`, `fog_enabled: u32`, `volumetric_fog_steps: u32`, `fog_density_falloff`, `min_height_falloff`, `max_optical_depth`, `fog_sample_offset`, `ao_iterations: u32`, `shadow_softness_k` |
| `ArchParams<F>` | `pillar_dist, pillar_thick, room_height, ceiling_thick, arch_radius, arch_height, decor_freq, decor_depth, decor_thick` |
| `FoldParams<F>` | `cell_size, half_cell, fold_speed, pillar_spacing, pillar_height` |
| `RenderSettings<F>` | `time, width: u32, height: u32, blend_factor, active_slots: u32, shadow_mode: u32, enable_ao_mode: u32, enable_key: u32, enable_fill: u32, enable_rim: u32, reflection_max_steps: u32, reflection_roughness_gate, fresnel_strength_factor, pillar_roughness, bounding_sphere_radius_offset, sdf_reflection_gate (🟢 MATS: Grid-Gate-Fallback) |

**Regel:** Feld-Reihenfolge hier = Feld-Reihenfolge im `*_launch()`-Packer in
app_state.rs. `vec3` immer als `GpuVec3` mit `_pad` (16-Byte-Alignment).

---

## 6. raymarch_sdf_kernel — Haupt-Renderer

**Signatur** ([main_kernel.rs:75-88](src/kernel/main_kernel.rs#L75)):
```rust
#[cube(launch, fast_math = FastMath::all().difference(FastMath::AllowContraction.into()))]
pub fn raymarch_sdf_kernel<F: Float + LaunchArg, N: Size>(
    output: &mut Tensor<F>,
    slots: &Tensor<F>, materials: &Tensor<F>, rotations: &Tensor<F>,
    objects: &Tensor<F>, mats: &Tensor<F>,   // 🟢 MATS: Kernel-Param #6
    camera: CameraSettings<F>, env: EnvSettings<F>,
    arch: ArchParams<F>, fold: FoldParams<F>, render: RenderSettings<F>,
)
```

**Thread-Modell:** 1 Thread = `N` horizontal benachbarte Pixel
(`base_x = ABSOLUTE_POS_X · N`). Grid: 8×8 Threads (CUBE_DIM), CubeCount über
`dw.div_ceil(8·N) × dh.div_ceil(8)`. **Achtung:** Host übergibt `N = 4usize`
([gpu_iced.rs:233](src/gpu_iced.rs#L233)), aber `VEC_N = 2` für die CubeCount-
Berechnung ([gpu_iced.rs:177](src/gpu_iced.rs#L177)) — die Discrepanz ist
funktional (weil `px < w_val` guardt), kostet aber 2× tote Threads in X
(siehe §15.3).

**Ablauf pro Lane (Pixel):**

1. **Kamerastrahl**: `uv_x/uv_y` aus Pixel+Auflösung, Pitch/Yaw-Rotation,
   `1.2` = Focal-Faktor, `normalize()`.
2. **Primär-Marsch** (max 100 Steps, `t ≤ 40`, Start `t = 0.1`):
   - 🟢 MATS: `scene_sdf_dist_id(p, …)` → `(d, mat_id)` des nächsten Objekts
     (Slots mat_id = 6+i, Arch 1..4).
   - Guard: `objects_min_bound_distance(p) < d` → `scene_map_with_material`
     (Grid-Slots); `step_source = 1|2|3` (Slot / Bounding-Shell / echtes Grid);
     Grid-mat_id übernimmt plan_res.mat_id (21..24).
   - Glow: 🟢 MATS — `accumulate_glow(mats, mat_id, d)` für **alle** Quellen
     (Slot/Grid/Arch); `glow_rgb = albedo·emissive` aus MATS (CPU-gepackt),
     feldweise Addition in den Akkumulator.
   - **NaN-sicherer Hit-Test**: `!(d >= 0.001)` — wahr bei `d<eps` ODER NaN
     (CubeCL #2121); bricht sofort ab statt 100 Steps leer zu drehen.
   - **OPT E Recycling**: beim Abbruch werden `mat_id` (hit_mat_id_march) und
     `d` (hit_d) gemerkt — `p` ist exakt der Trefferpunkt.
   - `t += d`; Abbruch bei `t > 40`.
3. **Material am Treffer**: 🟢 MATS — `lookup_scene_material(mats,
   hit_mat_id_march)` liefert PBR **einheitlich** für alle Quellen;
   Reflection-Gate: `min(MATS[mat_id].gate, render.reflection_roughness_gate)`
   (Grid: `render.sdf_reflection_gate` als Fallback).
4. **Normale**: source ≥ 2 → `calculate_normal` (Grid); sonst
   `scene_sdf_normal_offsets(p, hit_d, …)` — Zentral-Distanz aus dem Marsch
   wiederverwendet (3 statt 4 dist-Calls).
5. **Licht**: Key (Position aus env) mit `calculate_soft_shadow` als
   `key_visibility` (nur wenn `shadow_mode==1`), Fill `(-5,3,-3)` und Rim
   `(0,6,5)` fix; 3× `cook_torrance_light`.
6. **Zusammenbau**: `(light + ambient)·ao_factor + emissive·albedo`.
7. **Reflexion**: wenn `hit_rough < effective_gate` (per-Material, siehe 3):
   `trace_reflection` (bis 32 Steps, ebenfalls MATS-Material/Glow),
   Fresnel-Mix `(1−rough)·fresnel_strength`.
8. **Glow** addieren; **Fog**: `integrate_volumetric_fog` (wenn enabled),
   Blending `color·T + fog_color·(1−T)`; **ACES** pro Kanal; Output als
   3 lineare floats bei `(y·w + px)·3`.

---

## 7. Scenemodule im Detail

### 7.1 `scene_sdf` (scene.rs:24) — Distanz + PBR-Gewichtung

```
1. Fold des GLOBALEN p (Architektur lebt im Fold-Raum):
   local_p = p − cell_size·floor((p + half_cell)/cell_size)     (3× div+floor)
2. Slot-Loop (i < min(100, active_slots)):
   a. obj_type aus slots[i·8]; wenn 0 → skip
   b. shifted_p = p − offset_i
   c. 🟢 OPT A: rotated_p = M_i · shifted_p     (9 FMA statt 6 sin/cos)
   d. p_slot = fold(rotated_p)                  (3× div+floor)
   e. d_obj = evaluate_dynamic_{type}(p_slot, time, size)
   f. blend: erster Hit → direkt; sonst polynomialer Smooth-Min
      (h = (k − |a−b|)+ / k;  min − h²·k·0.25)
   g. 🟢 OPT C: nur wenn d_obj < 0.5: 4 Materials-Reads +
      gewichtete PBR-Akkumulation w = 1/max(d_obj, 0.025)²
3. Normalisierung der Akkumulatoren (sum_w>0) → core_system (SdfResult)
4. Architektur-SDF auf local_p:
   - corner_pillars: 2D-Box-Kreuz (|x|·Abstand−Dicke, max)
   - floor/ceiling: min(y+H, H−y) − ceiling_thick
   - wall_arches: 2× sqrt(x²+(y−h)²) − radius, min  → Subtraktion (Ausschnitt)
   - pillar_holes: (|sin(freq·x)|+|cos(freq·y)|+|sin(freq·z)|)·depth
     → max(-(holes − thick))  [3 trig, NICHT optimierbar — max wirkt global]
5. Finale: core vs arch (Vergleich d) → SdfResult
```

**Wichtig (Optimierung B, verworfen):** Kein Bounding-Sphere-Skip auf
`shifted_p`! Der Fold (`p_slot`) wiederholt jedes Objekt in **jeder** Zelle
(`offset + k·cell`) — eine Kugel um das Slot-Offset würde ferne Kopien
auslöschen. Die Trig-/SDF-Ersparnis sitzt stattdessen **in**
`evaluate_dynamic_*` auf dem endlichen `p_slot` (§8).

### 7.2 `scene_sdf_dist` (scene.rs:384) — Distanz-only

Identischer Slot-Loop, aber: keine Materials, keine PBR-Akkumulation, blend
über die `blend`-Hilfsfunktion, direkt `min(arch_d)` als `F`. Wird von
Schatten (24×), AO (N×) und Normalen (3–4×) gerufen — deshalb ist seine
Kostenstruktur (Matrix statt Trig) der wichtigste FPS-Hebel.

### 7.3 `scene_sdf_normal` / `scene_sdf_normal_offsets`

Zentrale Vorwärts-Differenzen mit eps=0.002, Fallback (0,1,0) bei
degeneriertem Gradienten. `_offsets`-Variante nimmt `d0` vorberechnet
(OPT E: das Marsch-`hit_d`).

---

## 8. Dynamische Objekte (objects.rs)

Alle drei nehmen den **gefalteten** lokalen Punkt `p_slot` (∈ [-half_cell,
half_cell]³ pro Achse) und `time` (Animationsphase):

| Objekt | Formel | Bounds (max. Ausdehnung um Zentrum) |
|---|---|---|
| **Crystal** (type 1) | Oktaeder `(‖p‖₁ − size)·(1/√3)` + Wellen `sin(6x)·sin(6y)·sin(6z)·0.04` auf rotiertem Punkt (Y-Achse, `0.4t`) | ≈ `size/√3·√3 = size`… konservativ `1.15·size` |
| **Gyroid** (type 2) | `max(sphere(p − [0, 0.2·sin(3.5t), 0], size), gyroid(p)/6·0.5)` mit `gyroid = sin(6x)cos(6y)+cos(6x)sin(6z)+sin(6y)cos(6z)` | `size` + Gyroid-Überschreitung (≈0.08) |
| **Torus** (type 3) | Standard-Torus `r=size`, `r_minor=0.15·size` nach doppelter Animation (X 0.6t, Y 0.3t) | `1.15·size` |

**Trig-Bilanz pro Auswertung:** Crystal 2+3, Gyroid 1+6, Torus 4 — insgesamt
die teuerste Klasse im Kernel. Die `gyroid`-Formel ist eine
Kombination aus 6 sin/cos (skaliert mit 6.0 → Frequenz 6).
Für Early-Out-Ansätze auf diesen Formeln: `OPTIMIZATION_STRATEGY.md` §3/§14
(Objects-Level-Bounds sind erlaubt, da `p_slot` endlich ist — im Gegensatz
zum Scene-Level, siehe §7.1-Note).

---

## 9. SDF-Grid-Objekte (statue_grid.rs)

### 9.1 ABI (siehe §5.4)

Header-Stride 24, Grids dahinter; `mat_id = 2 + slot` (0 = Bounding-Shell,
1 = dynamische Slots, 2+ = Grid-Objekte).

### 9.2 Der zweistufige Guard (zentral für Performance!)

**Stufe 1 — `objects_min_bound_distance`** (statue_grid.rs:122):
Iteriert nur die 4 Header (je 4 relevante floats: active, size, center).
Liefert `min_i(dist_to_sphere_i − size_i/2 − bound_offset)` — eine garantierte
**Untergrenze** der echten Grid-Distanz (die Kugel umschließt das Grid).
Aufrufer: `if bound_d < d { … Szene sampeln … }` — liegt der Strahl außerhalb
aller Kugeln, entfallen ~4 MB Voxel-Lookups komplett.

**Stufe 2 — `scene_map_with_material`** (statue_grid.rs:207):
Pro aktivem Slot: nochmal Sphere-Cull (jetzt mit `use_sphere_bound`-Flag),
dann Euler-Rotation (hier **noch** 6 sin/cos pro Slot — Grid-Header halten
Euler-Winkel, kein Matrix-Precompute; bewusst: der Guard macht den Fall
selten) → `sample_sdf_grid` (8 Voxel-Loads + 7 Lerp) → min + mat_id.
`use_sphere_bound=true` (nur Primärmarsch): außerhalb der Kugel wird die
Shell-Distanz als grober Wert zurückgegeben (mat_id=0) — die Kugel selbst
ist unsichtbar, aber der Marsch tastet sie ab (schnell, statt Voxel).

### 9.3 `sample_sdf_grid` (statue_grid.rs:48)

Trilinear: `(p + size/2)/size · (res−1)` → Clamp [0, res−2] → 8 Ecken
(ZYX-Flattening) → 7 Lerps. Kein Gradient-Trick, kein Cache.

### 9.4 `calculate_normal` (statue_grid.rs:284)

4× `scene_map_with_material(..., false)` (Zentrum + 3 Achsen, eps 0.001)
→ `Vec3::normalize`.

---

## 10. Shading-Helfer

### 10.1 `calculate_soft_shadow` (shadows.rs:12)

```
res=1, t=0.04, t_max=25, 24 Steps:
  h = scene_sdf_dist(p)               ← distance-only!
  guard: objects_min_bound_distance < h → scene_map_with_material min
  h < 0.001        → res=0, break
  res = min(res, k·h/t)               ← k = env.shadow_softness_k (GUI 1..64)
  res < 0.02        → res=0, break
  t += max(h, 0.04);  t > 25 → break
return max(res, 0.2)                  ← Floor verhindert pitch-black
```

### 10.2 `calculate_ao` (ao.rs:12)

```
occ=0, sca=1, i=1..ao_iterations (GUI 1..10, default 5):
  hr = i·0.15
  dd = scene_sdf_dist(p + normal·hr)  (+ guarded Grid-Min)
  occ += (hr − dd)·sca;  sca·=0.90
return max(1 − occ·0.5, 0.3)
```

### 10.3 `integrate_volumetric_fog` (fog.rs:15)

Beer-Lambert mit Höhenprofil:
```
step_len = min(hit_dist, 40)/steps
optical_depth += density·(1 − y·falloff).max(min_falloff)·step_len
Früh-Abbruch bei optical_depth > max_optical_depth (default 4.605 ≈ 1% Rest)
transmittance = exp(−depth·sample_offset)     [sample_offset als Debug-Knopf]
```

### 10.4 Cook-Torrance (pbr.rs:52)

Standard-BRDF: `D·G·F / (4·n·l·n·v)` + Lambert `kd·albedo/π`, mit
f16-sicheren Clamps (§3 pbr-Tabelle). F0 skaliert mit dem `specular`-Kanal
(0.04 → 0.16), metall-lerped. Aufruf 3× (Key mit Shadow, Fill, Rim fix).

### 10.5 `trace_reflection` (reflection.rs:15)

1-Bounce-Marsch (max `reflection_max_steps`): gleiche Szenen-Map wie der
Primärmarsch (scene_sdf + guarded Grid), Glow-Akkumulation, Material je
Trefferquelle, Normale nur für die getroffene Map, dann PBR (Key/Fill/Rim
ohne Schatten/AO — bewusst, um Kosten zu begrenzen). Rückgabe: RGB.

---

## 11. types.rs

### Vec3<F> (types.rs:58)
`#[cube] impl`: `new, add, sub, scale, dot, length_sq, length, normalize`.
`normalize` ist **branchless** (`1/max(len_sq,1e-12).sqrt()`) — vermeidet
Wave-Divergenz auf Vega 8.

### SdfResult<F> (types.rs:8)
`{ d, r, g, b, roughness, metallic, emissive, specular }` — das universelle
Distanz+Material-Struct. `#[cube(derive(Copy, Clone))]`.
**Expand-Context-Regel:** Zuweisung nur **feldweise** (kein
`a = b` auf `SdfResultExpand`) — siehe main_kernel.rs:261.

### smin / smin_material (types.rs:23, 123)
Polynomialer Smooth-Min. Derzeit **tot** im Renderpfad (scene.rs blendet
inline über `blend()`/Inline-Code), aber API-stabil für künftige Nutzung.

### Launch-Structs
Siehe §5.5. Alle `#[derive(CubeType, CubeLaunch, Clone, Copy)]`.

---

## 12. Host-Seite

### 12.1 app_state.rs

`ApplicationState` = flache struct mit allen Parametern (GUI schreibt direkt
hinein). Packing-Methoden (je Frame aus `write_state_buffers` gerufen):

| Methode | Produziert | Bemerkung |
|---|---|---|
| `camera_launch()` | `CameraSettingsLaunch<GpuFloat>` | GpuVec3 mit `_pad` |
| `env_launch()` | `EnvSettingsLaunch<GpuFloat>` | Reihenfolge = §5.5! |
| `arch_launch()` | `ArchParamsLaunch<GpuFloat>` | |
| `fold_launch()` | `FoldParamsLaunch<GpuFloat>` | `half_cell = cell_size·0.5` hier berechnet |
| `render_launch(time, w, h)` | `RenderSettingsLaunch<GpuFloat>` | `active_slots = active_slots_count as u32` |
| `slots_data()` | `Vec<GpuFloat>` 800 | stride 8 |
| `materials_data()` | `Vec<GpuFloat>` 400 | stride 4 (Legacy — materialführend ist MATS) |
| `rotations_data()` | `Vec<GpuFloat>` 900 | 🟢 OPT A: Euler→Matrix-Precompute (CPU: 6 sin/cos pro Slot **einmal** statt pro GPU-Auswertung) |
| `mats_data()` | `Vec<GpuFloat>` 192 | 🟢 MATS: 16 Materialien × 12 floats, glow_rgb = albedo·emissive vorgerechnet |
| `sdf_objects_data()` | `Vec<GpuFloat>` ~1 M | Header + Grids aus dem Bake-Cache |
| `materials_to/from_text()` | String / parse | 🟢 MATS: Bibliothek speichern/laden (Textformat, .mats) |
| `scene_data()` | 1500 (Legacy) | noch vorhanden, ungenutzt |

Defaults: 5 Slots (crystal/gyroid/torus + 2 inaktiv), cell_size=10,
AO an, Shadow an, alle 3 Lichter an, fog aus.

### 12.2 gpu_iced.rs

```rust
pub type GpuFloat = f32;          // Zeile 33 — zentraler Precision-Switch (f16: siehe §15)
const CUBE_DIM_X/Y = 8;           // Workgroup 8×8
const VEC_N = 2;                  // CubeCount-Teiler (historisch; N=4 wird gelinkt!)
ROTATIONS_COUNT = MAX_SLOTS·9     // 900 (OPT A)
MATS_COUNT = 16·12 = 192          // 🟢 MATS (MATERIAL_ID_FEATURE)
SLOTS_COUNT=800, MATERIALS_COUNT=400, SDF_OBJECTS_FLOATS=1_048_672
```

`SdfPipeline`:
- `write_state_buffers(&state)`: 5 Buffers per `queue.write_buffer` (slots,
  materials, rotations, objects, **mats** — 🟢 MATERIAL_ID_FEATURE) — gleiche
  wgpu-Queue wie cubecl → Ordnung garantiert.
- `launch_kernel(dw, dh, state, time)`: TensorArgs via
  `TensorArg::from_raw_parts(handle, shape, strides)`; Launch:
  `raymarch_sdf_kernel::launch::<GpuFloat>(&client, cube_count, cube_dim,
  4usize /*N*/, output, slots, materials, rotations, objects, mats, camera,
  env, arch, fold, render)`.
- `set_wgpu_adapter(instance, adapter)` (Zeile 26): Test-Support für den
  Headless-Launch (OnceLock-Befüllung ohne iced-Task).
- `resize(w, h)`: Output-Buffer neu allokieren + BindGroup rebuild.

### 12.3 Launch-Mathematik

```
cube_dim  = (8, 8, 1)
cube_count= (ceil(dw/(8·VEC_N=2)), ceil(dh/8), 1)     // VEC_N=2 (siehe §15.3)
N (kernel) = 4 → jeder Thread marcht 4 Pixel: base_x = ABSOLUTE_POS_X·4
```

---

## 13. Render-Loop & Blit

### 13.1 shader_program.rs (iced-Integration)

`SdfScene` (Program) → `SdfPrimitive` (Primitive, trägt State-Clone + time) →
`SdfPipeline::prepare()`: **RENDER_SCALE = 0.25** (Zeile 93, einstellbar;
1.0 = nativ) → `resize` bei Änderung → `run_frame(state, w, h, time)`.
`render()` macht den Blit in die Surface.

### 13.2 shader.wgsl (Blit)

Fullscreen-Triangle; liest `cubecl_output` als `array<u32>`:
- **f32-Pfad (aktiv):** `output`-Tensor ist `array<f32>` (w·h·3), aber das
  Blit liest **u32-Wörter** und bitcastet implizit via
  `unpack2x16float`-freiem Pfad? — Nein: das aktive Blit liest
  `read_f16(elem_idx)` mit `unpack2x16float`! Das ist der **f16-Blit**.
  Bei `GpuFloat = f32` schreibt der Kernel 3 f32 je Pixel = 3 u32-Wörter;
  der Blit liest `base_index = (y·w + x)·3` als f16-Elementindex und unpackt
  Paare → **falsche Werte** (Luminanz-Verzerrung/Verdopplung), nicht schwarz.
  ⚠️ **Bekannter Inkonsistenz-Punkt:** Blit (`read_f16`) und Kernel
  (`Tensor<f32>`-Output) sind nicht aufeinander abgestimmt. Für korrektes
  f32-Rendering: Blit auf direktes `f32`-Lesen umstellen
  (`cubecl_output[base_index]` als `f32` via bitcast oder `array<f32>`-Binding).
  Für f16-Rendering: siehe §15.1.

### 13.3 Framesequenz (run_frame)

```
write_state_buffers(state)   → 4× queue.write_buffer
launch_kernel(w, h, state, time)  → cubecl dispatch (gleiche Queue!)
render(target, encoder)      → Blit-Renderpass (separater Encoder)
```

---

## 14. Optimierungs-Implementierungsdetails

Vollständige Begründungen + erwartete Gewinne: `OPTIMIZATION_STRATEGY.md`.
Hier der Code-Bezug:

| Opt | Wo | Was |
|---|---|---|
| **A** — Matrix-Precompute | app_state.rs `rotations_data()`, scene.rs beide Loops (stride 9), gpu_iced.rs `ROTATIONS_COUNT=900` | 6 sin/cos → 9 FMA pro Slot×Auswertung; CPU: 6 sin/cos pro Slot **einmal**. Matrix verifiziert (2.8e-14). |
| **B** — Bounding-Skip | **verworfen** (scene.rs-Kommentar in beiden Loops dokumentiert) | Fold wiederholt Objekte in jeder Zelle; Kugel um Slot-Offset löscht Kopien. Objects-Level-Skips (in `evaluate_dynamic_*`) sind erlaubt — dort ist p endlich. |
| **C** — Materials-Lazy | scene.rs scene_sdf (Zeile ~141) | 4 Material-Reads + 8 Akkumulatr-Adds nur bei `d_obj < 0.5` |
| **E** — Recycling | main_kernel.rs (hit_res/hit_d, Zeilen 191-268, 303-354) + scene.rs `scene_sdf_normal_offsets` | −1× scene_sdf (Material), −1× scene_sdf_dist (Normale) pro Hit-Pixel |
| **MATS** — Material-Register | scene.rs (`lookup_scene_material`, `accumulate_glow`, `scene_sdf_dist_id`), main_kernel.rs (Glow/Gate), reflection.rs, app_state.rs, gpu_iced.rs, main_iced.rs (Mat-Tab) | 🟢 Einheitliche PBR/Glow/Gate-Quelle für Arch+Slots+Grid (MATERIAL_ID_FEATURE.md); Glow für Grid-Objekte (vorher: kein Glow), per-Material Reflection-Gate |
| Objects-Early-Outs | objects.rs — **aktuell NICHT im Code** (nach Commit c9b39ec2 wieder Original-Formeln) | Die frühere Version mit `bound_d`-Skip wurde revidiert; Ansatz bleibt in OPTIMIZATION_STRATEGY.md §3 dokumentiert (legal auf p_slot-Ebene) |
| RENDER_SCALE | shader_program.rs:93 (=0.25) | Auflösungs-Skalierung — der größte einfache FPS-Regler (0.25² = 6% der Pixel) |

**Nicht umgesetzt (bewusst):** Grid-Header-Matrix-Precompute (ABI-Risiko),
FastMath::ReducedPrecision (Artefakt-Risiko), pillar_holes-Skip (math.
falsch). Begründungen: OPTIMIZATION_STRATEGY.md §7.

---

## 15. f16 / Vektorisierung / FastMath — Fakten

### 15.1 f16 (`GpuFloat = half::f16`)

- Schalter: [gpu_iced.rs:32-33](src/gpu_iced.rs#L32) (aktuell **f32 aktiv**).
- **WGSL-Backend-Realität** (cubecl-wgpu 0.12.0-pre.2, verifiziert im Vendor-Code):
  `f16` wird zum WGSL-Typ `f16` gemappt, aber **sin/cos/exp/sqrt sind in WGSL
  f32-only** — der Codegen castet vor/nach jeder Transzendenten. **Keine**
  `v_pk_*_f16`-Paar-Instruktionen entstehen → **kein Throughput-Gewinn**, nur
  Genauigkeits-/Underflow-Risiken (deshalb die Guards in pbr.rs).
- **Output-Problem:** `output[pixel_index] = …` schreibt je Aufruf **ein**
  f16-Element (16-bit-Slot im u32-Wort). 3 f16 je Pixel = 1,5 u32-Wörter →
  das Blit (u32-basiert, `read_f16` mit `unpack2x16float`) erwartet gepackte
  Paare. Bei ungeraden Element-Indices bleibt die Wort-Hälfte uninitialisiert
  → **schwarzes/Flacker-Bild** (der beobachtete „f16 = black output"-Bug,
  Commit 7cfa296b).
- **Fazit:** f16 bringt für diesen Kernel nichts und erfordert Blit-Rework
  (gepaarte f16-Wörter schreiben oder Blit auf f16-tensor-Lesen umstellen).
  Siehe OPTIMIZATION_STRATEGY.md §2/§7.

### 15.2 N-Vektorisierung (`N: Size`)

- Kernel-seitig: `#[unroll] for lane in 0..N::value()` — jeder Thread
  rechnet N Pixel **sequenziell** (Registerdruck ×N, keine v_pk-Nutzung).
- Host: `4usize` wird übergeben (gpu_iced.rs:233), CubeCount teilt aber nur
  durch `CUBE_DIM_X · VEC_N = 8·2 = 16` — **Discrepanz**: Threads
  `base_x .. base_x+3`, CubeCount deckt nur `16·thread_count` Pixel ab →
  bei N=4 werden ~2× zu viele Threads gestartet (Threads mit `base_x ≥ w`
  springen per Guard weg). Funktional korrekt, aber ineffizient.
  **Fix-Option:** `VEC_N` in der CubeCount-Berechnung auf den tatsächlichen
  N-Wert setzen (oder konsequenterweise N=1 fahren, solange kein v_pk-Codegen
  existiert).

### 15.3 FastMath

- Kernel-weit: `FastMath::all() − AllowContraction` (FMA-Fusion aus,
  Rest an). Begründung: Contraction erzeugt Surface-Acne im SDF-Marsch.
- `objects_min_bound_distance` hat dasselbe Attribut explizit.
- `FastMath::ReducedPrecision` wäre ein weiterer Hebel (schnellere
  intrinsische Transzendenten) — riskant für SDF-Genauigkeit; nicht aktiv.

---

## 16. Pitfalls & Debugging

| Symptom | Ursache | Fix |
|---|---|---|
| Output schwarz | f16-Output + u32-Blit (§15.1) oder Hit-Test-Fehler | `GpuFloat = f32` + Blit-Konsistenz prüfen; Headless-Test läuft? |
| Headless-Test panik: „WGPU_ADAPTER muss … initialisiert sein" | OnceLock leer (Test ohne iced-Task) | `gpu_iced::set_wgpu_adapter(instance, adapter)` vor `SdfPipeline::new` rufen (macht test_kernel_launch.rs) |
| `cargo check` ok, aber Launch crasht | WGSL-Codegen-Fehler (erst zur Laufzeit) | `cargo run --release --bin test_kernel_launch` |
| E0283 „type annotations needed" bei `#[cube]`-Hilfsfunktion | Turbofisch fehlt beim Generics-Call | `blend::<F>(…)` statt `blend(…)` |
| E0599 `__expand_assign_method … not satisfied` | Struct-Assign im Expand-Context | Feldweise kopieren (main_kernel.rs:261 als Muster) |
| Fläche „Acne"/Überschießen | FastMath-AllowContraction an | Attribut-Kette prüfen (alle SDF-Pfade ohne Contraction) |
| Grid-Objekte verschwunden/phantom | Header falsch gepackt (active/size/center) oder `bound_offset` zu groß | `sdf_objects_data()` gegen §5.4 prüfen |
| Slot-Objekte nur in einer Zelle sichtbar | Fold-Verständnis: Objekte wiederholen sich pro Zelle (§7.1) | Erwartetes Verhalten; Skip-Optimierungen nur auf p_slot-Ebene |
| FPS-Messung nach Optimierung „falsch" | RENDER_SCALE=0.25 aktiv (shader_program.rs) | Skala berücksichtigen oder auf 1.0 setzen |

---

## 17. Checkliste: neue Kernel-Feature end-to-end

1. **Kernel-Helfer** in passendem Modul (`#[cube]`, `F: Float`, keine
   hartkodierten f32-Literale — `F::new(...)`).
2. Falls neuer **Slot-Typ** (4+): `evaluate_dynamic_*` in objects.rs +
   Dispatch in **beiden** Loops (scene_sdf + scene_sdf_dist) erweitern;
   obj_type-Konvention dokumentieren (§5.2).
3. Falls neuer **Parameter**: Feld in `RenderSettings`/`EnvSettings`/… (types.rs,
   §5.5-Reihenfolge!) + `*_launch()`-Packer (app_state.rs) + Verwendung im Kernel.
4. Falls neuer **Buffer**: Konstanten in gpu_iced.rs (`*_COUNT`, `*_BYTES`),
   Handle in `SdfPipeline`, Allokation in `new()`, Write in
   `write_state_buffers`, TensorArg in `launch_kernel`, Parameter durch alle
   Zwischenfunktionen reichen (signatur-Änderungen: scene_sdf,
   scene_sdf_dist, shadows, ao, reflection, normalen — konsistent!).
5. **GUI** (falls sichtbar): siehe Skill `sdf-gui-mechanism`.
6. **Testen**: `cargo check` → `cargo run --release --bin
   test_kernel_launch` (99%+ nicht-schwarz = OK) → visuell mit
   `sdf_demo_iced`.
7. **Docs updaten**: diesen Guide (§3/§5/§… je nach Ort) + ggf.
   OPTIMIZATION_STRATEGY.md — siehe §18 Self-Update-Protokoll.

---

## 18. Self-Update-Protokoll

Dieser Guide kodiert ABI und Verhalten, die sich mit dem Code ändern können.
**Nach jeder relevanten Kernel-Änderung aktualisieren** — relevant ist:

- Signatur-Änderung an einer Funktion aus §3 (Inventar) oder an
  `raymarch_sdf_kernel`
- ABI-Änderung: Strides/Größen in §5, Launch-Struct-Felder, Tensor-Layouts,
  Konstanten in gpu_iced.rs
- Neuer/gelöschter `#[cube]`-Helfer oder Modul
- Algorithmische Änderung an Marsch/Blending/Shading/Guard-Logik (§6-§10)
- Wechsel von `GpuFloat`, N/VEC_N, FastMath-Attributen (§15)
- Optimierungs-Implementierung/ -Rückbau (§14)

**Protokoll (3 Schritte):**
1. **Diff prüfen**: `git log --oneline -5 -- src/kernel src/app_state.rs
   src/gpu_iced.rs src/shader_program.rs` — bei Commits, die diese Pfade
   berühren: betreffende Paragraphen hier gegen den Code neu verifizieren
   (Zeilennummern, Formeln, ABI-Tabellen).
2. **Guide patchen**: geänderte Paragraphen aktualisieren; Kopfzeile
   „Stand:" + Commit-Hash oben setzen. Inventar-Tabelle (§3) ist die
   Master-Liste — neue Funktionen dort eintragen, entfernte löschen.
3. **Skill synchron halten**: Der Skill `sdf-kernel-architecture`
   (`.bricks/skills/sdf-kernel-architecture/SKILL.md`) referenziert die
   Paragraphen dieses Guides. Wenn sich Paragraphen-Nummern oder Kernfakten
   (ABI-Größen, Funktionsnamen) ändern, den Skill mitziehen (dort steht die
   Update-Regel ebenfalls).

**Agent-Regel:** Wenn du (Agent) eine Kernel-Änderung umsetzt, ist der
letzte Schritt deiner Aufgabe, §18 zu befolgen — nicht erst auf Aufforderung.

---

*Ende des Guides. Fragen zur GUI-Seite: Skill `sdf-gui-mechanism`.
Fragen zu FPS-Optimierung: OPTIMIZATION_STRATEGY.md.*
