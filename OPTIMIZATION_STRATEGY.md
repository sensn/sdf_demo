# FPS-Optimierungsstrategie — Kernel-Loop & Slot-System

**Datum:** 2026-12-18 · **Branch:** `fp16` · **Basis:** Kernel-Code nach Commit `46fc9180`
(+ uncommittete Vorbereitung: Early-Outs in `objects.rs`, überarbeitetes `reflection.rs`)

---

## 1. Verifizierung der Flaschenhals-Behauptungen (Code-audit, 2026-12-18)

Die Behauptung, der `active_slots`-Loop in `scene_sdf`/`scene_sdf_dist` sei der
Hauptflaschenhals, wurde Zeile für Zeile gegen den aktuellen Code geprüft.

### Behauptung 1 — „~150 scene_sdf-Aufrufe pro Pixel pro Frame"

**Wahr (konservativ).** Gemessen an den Default-Reglern des Projekts:

| Aufrufer | Pfad | scene_sdf-Aufrufe pro Pixel |
|---|---|---|
| `main_kernel.rs:206` | Primär-Marsch | bis 100 Iterationen × 1 Aufruf |
| `main_kernel.rs:282` | Material am Treffer | +1 |
| `main_kernel.rs:323` | `scene_sdf_normal` | +4 (=`scene_sdf_dist`, plus 1 zentral) |
| `shadows.rs:40` | 24 Schatten-Steps | +24 × 1 (`scene_sdf_dist`) |
| `ao.rs:41` | 5 AO-Iterationen (Regler) | +5 × 1 (`scene_sdf_dist`) |
| `reflection.rs:60` | bis 32 Reflexions-Steps | +32 × 1 (`scene_sdf`) |
| `reflection.rs:143` | Reflexions-Normale | +4 |

Konservativ ≈ 140–170 Auswertungen pro Pixel. Es gibt **kein** "distance-only
scene_sdf_dist ohne materials"? — doch: `scene_sdf_dist` liest Slots + Rotationen,
aber **keine** Materials. Doch das Schatten/AO/Glow-Pfad-Problem: `scene_sdf`
(primär loop, glow accumulation) liest **materials** in *jedem* Marsch-Schritt für
*alle* aktiven Slots (8 Werte pro Slot), obwohl nur `emissive` gebraucht wird.

### Behauptung 2 — „6 trig-Transzendentalen pro Slot pro Auswertung"

**Wahr.** `scene.rs:95-110` (`scene_sdf`) und `scene.rs:379-392` (`scene_sdf_dist`):
6× `.sin()`/`.cos()` pro aktivem Slot, plus 3× `.floor()` (Fold) plus 3
Buffer-Reads pro Slot. Bei ~150 SDF-Aufrufen × 5 Slots = **~4 500 sin/cos pro
Pixel pro Frame** (nur Slot-Loop) — bei 1920×1080 ≈ 9,3 Milliarden sin/cos/s
bei 60 FPS, wenn die GPU compute-bound ist. Die Vega 8 (GCN 5) quotet sin/cos
1:4 der ALU-Lane-Rate; genau deshalb dominiert der Slot-Loop.

### Behauptung 4 — „6 sin/cos im Gyroid, 2+2 im Crystal/Torus"

**Wahr.** `objects.rs` (vor der laufenden 1. Optimierungspasse):
- `evaluate_dynamic_gyroid`: **6 sin/cos** (sx, cx, sy, cy, sz, cz) pro call.
- `evaluate_dynamic_crystal`: 2 trig (Rotationswinkel) + 3 sin (Wellen).
- `evaluate_dynamic_torus`: 4 trig (2 Euler-Winkel).

### Was der Behauptung NICHT stimmt

- „3 floor() **divisions**" — sie sind Divisionen (×3) **plus** 3 `floor()`.
  Korrekt im Geiste, präziser: 3 Div + 3 floor pro Slot.
- „Masse: 3 global buffer reads" — pro Slot 15 Skalar-Reads (8 slots + 4
  materials + 3 rotations) × ~150 calls × 5 Slots ≈ **11 000 Lesezugriffe pro
  Pixel/Frame**. Damit ist das ein Read-Bandbreitenproblem: die 1500 floats
  Scene-Daten (800+400+3×100) passen in den L2 (2 MiB) — aber die Zugriffe sind
  scalar loads, die die LSU-Quota pro Wave begrenzen.
  Bei f16 wären es dieselben Reads (Buffer bleibt 1500 f16-Einträge = halber Speicher, aber gleiche LSU-Quota).

---

## 2. Warum f16/N=4 nichts brachte (und den schwarzen Screen verursachte)

**Root-Cause-Kette (verifiziert in cubecl-wgpu 0.12.0-pre.2):**

1. `shader.wgsl`-Blit liest `u32`-Wörter: `read_f16` unpackt Paare
   (`unpack2x16float`). Der Kernel schreibt aber in den f32-f16-Tensor
   pixelweise 3 f16-Halbwörter — `output[pixel_index]` schreibt **ein** f16-Element
   = ein **16-bit-Slot** im gepackten u32-Wort.
   Bei ungeraden Indizes wird die untere Hälfte des u32-Worts nie geschrieben →
   **uninitialisierter VRAM = Zufallswerte**, in der Praxis Schwarz/Streifen.
2. `cubecl-wgpu` WGSL-Codegen mappt `f16` auf den WGSL-Typ `f16` (types.rs:32:
   `scalar_ty!(Float16Type, "f16")`). **WGSL sin/cos/exp/sqrt sind f32-only**;
   cubecl-gen lädt/stored das f16 via `f32`-Casts. Alle Trig/sqrt laufen also
   **in f32 und werden erst am Ende zurück nach f16 gerundet** —
   kein Throughput-Gewinn, aber Genauigkeitsrisiko + f16-Underflow-Risiko
   (daher die f16-Guards in `pbr.rs`).
3. N=4: Jeder Thread marcht 4 benachbarte Pixel **sequenziell** (`#[unroll]` over
   lanes in `main_kernel.rs:166-502` unrolled 4× den gesamten Shading-Pfad).
   Auf einer In-order-Issue-GPU wie Vega 8 (GCN) gewinnt man nur durch
   v_pk_*-Paketinstruktionen (f16x2), nicht durch 4× scalar work per thread.
   Zusätzlich 4× Register-Druck → Occupancy-Verlust, der die 4× Arbeit pro Thread
   nicht kompensiert. Und: 1920 / (8×4) = 60 cubes in X — 60×135 Grid = 8100
   Workgroups... die Wellenzahl bleibt gleich, aber pro Thread 4× Sequenzarbeit.
   **f16 mit v_pk_ Wegfall** — der WGSL-Backend emittiert **keine** v_pk_*-Ops
   for f16 vector math (`ops/math.rs` maps SinOp → `sin(x)`, f32-only) —
   packed math never materializes; f16 bleibt ein Verlustgeschäft für diesen Kernel.

**Fazit:** f16/N=4 ist für diesen Kernel eine Sackgasse (kein v_pk-Codegen im
cubecl-wgpu WGSL-Backend). Die FPS-Hebel sind: **Trig-Auswertungen eliminieren,
Buffer-Reads eliminieren, redundanten SDF-Aufrufe eliminieren.**

---

## 3. Strategie: Die 5 Hebel (in Reihenfolge des Impact)

> Kriterium: Jegliche Arbeit, die pro Slot × pro SDF-Aufruf × pro Pixel läuft,
> wird zuerst attackiert (A–C); danach reduzieren wir die ~150 Aufrufe selbst (D–E).

### A — Rotations-Matrizen auf der CPU vorberechnen (größter Einzelhebel)

**Problem:** 6 sin/cos pro Slot × pro SDF-Aufruf × pro Pixel ≈ 4 500/Pixel/Frame.
**Lösung:** `rotations_data()` (app_state.rs:408) packt statt 3 Euler-Winkeln
pro Slot die **9 floats der inversen Rotationsmatrix** (Zeile-major, Rz·Ry·Rx
invers = Rz⁻¹·Ry⁻¹·Rx⁻¹). Im Kernel: 9 FMA-Multiplies statt 6 trig + 9 mult.

**Kernel-Seite** (scene.rs in beiden Loops):
```wgsl
let m00..m22: F = rotations[rot_base + 0..9];
let rx2 = m00*shift_x + m01*shift_y + m02*rotation_z_component;
```
- 6 trig → 0 trig; 9 mult-add statt 9 mult-add. **0,3 ms → ~0,05 ms**-Klasse pro SDF-Aufruf.
- ABI-Wechsel: `ROTATIONS_COUNT` 300 → 900, Stride 3 → 9.
- **Kompatibilität:** Die Grid-Objekt-Header (statue_grid.rs:232-234) und
  `scene_map_with_material` enthalten dieselbe Euler-Rotation — gleiche
  Umstellung dort.
- **Risiko:** f16-State (`GpuFloat = half::f16`) läuft wieder? Dann: die 9
  Matrix-Werte in [-1,1] sind f16-sicher (7-Bit-Mantisse ≈ 0,4% Fehler).

### A2 — „Identity-Rotation-Fast-Path" (5 Slots × 150 Aufrufe × 9 FMA → 0)

`ApplicationState::default()` hat **alle 5 Slots rot=0** und die GUI-Slider
ändern sie selten; 9 FMA pro Slot × 150 Aufrufe sind dann reine Verschwendung.
Packe zusätzlich ein u32-Flag in die Slot-Daten (`slots[base+8]`... Stride 8→9? Nein:
stride bleibt 8; `rot_base+9` = Flag „alle Winkel 0" → Kernel prüft Flag und
überspringt die 9 FMA + Fold komplett (`p_slot = shifted_p` direkt).
- Kein ABI-Wechsel der slots: **Stride 8 bleibt**, nur das Flag in
  `slots[base+7]` (obj_b ↔ Flag) — nein, das kollidiert mit Albedo.
  **Umsetzung:** Stride 8 → 9 (1 float Reserve), Flag = slotStride[8].
  ROT... dies verändert SLOTS_COUNT 800 → 900; alle drei Buffer-Größen zentral in gpu_iced.rs.
- Risiko: ABI-Wechsel = einzelne zentrale Stelle (app_state.rs + gpu_iced.rs).
- **Kompatibilitäß**: Shader.wgsl blit ist unabhängig (liest nur output).

### B — Per-Slot Bounding-Sphere Early-Out **vor** Rotation/Fold/Objekt-SDF

**Problem:** Der Slot-Loop bezahlt Rotation+Fold+SDF-Preis für Slots in 20 Einheiten Entfernung.
**Lösung** (scene.rs, beide Loops):
```rust
// nach shifted_p, vor Rotation:
let dx = p.x - offset_x; ...
let dist_sq = dx*dx + dy*dy + gy+dz*dz;
let bound_r = obj_size * 2.5;   // Deckelt Crystal/Gyroid/Torus (alle ≤ size*1.2 + fold)
// fold-Interplay: fold kann p_slot in [-half_cell, half_cell] wrappen → garantiert
// in-Kugel: bound_r2 = (half_cell*1.7321 + obj_size*1.2)^2 conservatively
```
- Fold-Interplay: die Fold-Modulo landet immer in [-half_cell, half_cell]^3,
  also |p_slot| ≤ half_cell·√3. Wenn der Strahl > half_cell·√3 + obj_size·1.5
  vom Slot-Zentrum entfernt ist, kann d_obj nie winzig werden → **skip**.
  Konservativ: `bound_r = half_cell * 1.7321 + obj_size * 1.5 + 0.05*blend_margin`.
  Alternative: ohne Fold-Bound `bound_r = obj_size * 2.5` (Vorschlag aus der Anfrage),
  **aber** die Fold-Interaktion (p_slot is folded coordinate, shifted_p is not) macht
  `|shifted_p| > obj_size*2.5` nicht ausreichend, wenn half_cell groß ist.
  → **Wir prüfen `dist_sq > bound_r²` mit fold-konservativem Radius.**
- Bounds pro Typ (aus objects.rs): Crystal-Oktaeder ≤ size·1.15 (0.577·3·size/0.577
  = (|x|+|y|+|z|)·0.577 ≤ √3·|p| → octa Radius = size/0.577... präzise: |x|+|y|+|§z| = size/0.577 ⟹ |p| = size/1.732) + 0.04 Wellen.
  Gyroid-Kugel = size + 0.05 gyroid-Unter-schreitung; Torus = size·1.15 + 0.15.
  Ein gemeinsamer konservativer `obj_size * 1.5 + 0.1` deckt alle drei.
  (Torus r_minor = 0.15·size ⟹ max extent = size + 0.15·size = 1.15·size.)
- **Genauigkeit:** Early-Out liefert den Bound-Abstand (kein 1000), damit der
  Blend-Akkumulator (sum_w-Gewichtung) und `min_dist` konsistent bleiben.
  Mit `d = bound_d` (echter Abstand zur Bound-Kugel, ≥ echter SDF-Distanz)
  bleibt der Marsch **unter-bounds-sicher** (SDF ist eine Untergrenze? — nein:
  d_bound ≥ d_true ist OBERgrenze-Problematik... Marsch-Sicherheit erfordert
  d ≤ true. Also liefert der Early-Out die *untere* Schranke: `dist_to_center - bound_r`,
  die garantiert ≤ wahrer Distanz ist → **sicher für Ray Marching**.
  (Kugel-Distanz zum Zentrum minus Radius ≤ wahre Distanz zur Fläche.)
  Bei gemischten Blends: `d_bound ≤ d_true` ist die Marsch-Sicherheitsbedingung.

**Interaktion mit A2:** Wenn Rotation übersprungen wird, ist `p_slot = shifted_p`;
Bound-Check dann direkt auf shifted_p.

### C — Materials-Reads nur bei potentiellem Treffer / Emissive-Kurzschluss

**Problem:** `scene_sdf` liest 4 Materials-Floats pro Slot **pro Marsch-Schritt**,
braucht sie aber nur wenn (a) emissive > 0 (Glow) oder (b) sehr nah an der Fläche
(w<Threshold — Beitrag zum PBR-Mix irrelevant). Bei `w = 1/max(0.025, d)²`:
Bei d=10 → w=0.01; bei 5 Slots konkurrierend ist der Beitrag bei d>2 vernachlässigbar.
**Lösung:** Materials nur lesen, wenn `d_obj < 0.5` (nahe = relevant für PBR-Mix
und Glow). Glow: ein emissive-Read vorziehen: read `emissive` first (materials[base+2]),
and only if > 0 read the rest. **Liest 1 statt 4 floats in 95% der Fälle.**

### D — Architektur-SDF: `sqrt`-Ersatz und Hoisting

`scene.rs:212-218` (`arch_z/arch_x`): `sqrt(x² + dy²) - r` zweimal. Ersetze durch
`length_sq`-Vergleich? Nein — die Distanz ist linear in sqrt; man **kann** sie nicht
durch SQ-Compare  . Alternative: **eine** sqrt sparen via
`arch_z.min(arch_x) = sqrt(min(x²+z²) + dy²) - r`? Das ist **mathematisch falsch**
(√a-√b ≠ √(min)). Aber: arch_z und arch_x unterscheiden sich nur im x²/z²-Term:
`min(arch_z, arch_x) = sqrt(min(x², z²) + dy²) - arch_radius`? NOCHMAL falsch.
**Behalte beide sqrt** (der Arch-Anteil dominiert nicht), aber:
- `pillar_holes` (3 sin/cos) **nur wenn arch_d > -0.05 && arch_d < 0.05** (nahe
  der Pfeiler-Oberfläche): die Deko-Löcher ändern arch_d nur lokal.
  Hmm — `arch_d.max(-(pillar_holes - decor_thick))` beeinflusst die Distanz überall,
  wo Pfeiler dominieren, nicht nur nahe 0. → **Falsch-Optimierung, verworfen. pillar_holes bleibt.** 
  Aber: `pillar_holes` wird **nur gebraucht**, wenn `arch_d (vor Löchern) > -something`?
  Auch falsch: `max` mit negativem Wert schneidet.
  **Verworfen** — pillar_holes bleibt überall. Nur: 3 trig pro arch eval; bei
  ~150 arch evals = 450 trig/Pixel — sekundär gegenüber 4 500 Slot-trig.
  Echte Hebel im Arch-Teil:
  - `length_sq + .sqrt()` → `Vec3::length` existiert schon; keine Änderung.
  - **Arch-Flag:** wenn Slots nicht nah (kein Slot-Objekt in Reichweite),
    Berechnung trotzdem nötig — der Arch ist die Szene. Kein Hebel.
  **D-Änderung beschränkt auf:** Fold-Konstanten hoisten (cell_size,
  half_cell als Register statt Neuberechnung), sqrt → `sqrt` (keine Ersatzmöglichkeit).
  D ist damit klein — **realistisch ~3–5%**, nicht mehr.
- **sqrt-Fastmath:** `FastMath::ReducedPrecision` wäre der echte Hebel, ist aber
  ein Compile-Attribut — als Option dokumentiert, nicht implementiert (Risiko: visuelle Artefakte im Raymarch).

### E — Redundante SDF-Aufrufe im Shading-Pfad eliminieren (Distanz-Memoization)

**Problem:** `main_kernel.rs`: Nach dem Marsch wird am Trefferpunkt `scene_sdf`
(282) nochmal komplett ausgewertet fürs Material — der Marsch-Loop hat dieselbe
Auswertung im letzten Schritt bereits durchgeführt (d < eps bricht ab) — aber der
letzte Step-Punkt `p_last` ≠ Trefferpunkt `p_hit = ro + rd·hit_dist`. `hit_dist = t`
ist exakt der letzte Marsch-Punkt (nicht interpoliert!) → **p_last == p_hit**.
Daher:
1. **Material-Recycling:** Das Material am Treffer ist das des letzten
   Marsch-Schritts (step_source==1) → **mat_res = step_res** wiederverwenden,
   statt `scene_sdf` ein 2. Mal. −1 von 150.
2. **Normals: Tetrahedron-Technik** (4 statt 5 scene_sdf_dist-Calls):
   ```wgsl
   let k = 0.0008; // eps
   d0 = scene_sdf_dist(p);
   n = normalize(vec3(d1-d0, d2-d0, d3-d0)) mit
   d1..d3 = scene_sdf_dist(p ± k*(1,-1,-1), (-1,-1,1), (-1,1,1))
   ```
   4 statt 5 → −1; und die zentrale d0 kann aus dem Marsch-Loop wiederverwendet
   werden → **3 statt 5** (wenn d_hit aus dem Loop gespeichert).
3. **Shadow/AO:** Shadow (24 steps × scene_sdf_dist) × 1, AO (5 × scene_sdf_dist)
   — **keine doppelten Aufrufe** hier; der Hebel ist der
   `objects_min_bound_distance`-Guard (vorhanden) + die A/B/C-Hebel wirken in
   jedem dieser 29 Schritte automatisch.
4. **trace_reflection:** Nutzt bereits objects_min_bound_distance-Guard +
   Material-Recycling (uncommittete Passe). Verbleibender Hebel: derselbe wie
   im Primärpfad (A/B/C wirken transitiv).

---

## 4. ABI-Änderungen (zusammengefasst)

| Puffer | Vorher | Nachher |
|---|---|---|
| `rotations` | 100×3 (Euler) | 100×9 (Matrix, row-major) |
| `slots` | 100×8 | 100×9 (extra float: identity-Flag) |
| `materials` | 100×4 | 100×4 (unchanged) |
| `ROTATIONS_COUNT` | 300 | 900 |
| `SLOTS_COUNT` | 800 | 900 |

Host: `app_state.rs::rotations_data()` (Matrix-Precompute), `slots_data()`
(+identity-Flag), `gpu_iced.rs` (Konstanten). Kernel: `scene.rs`,
`statue_grid.rs` (Header-Rotation → Matrix im Header? — **Nein**: SDF-Grid-Header
behalten Euler (ABI 24-Float-Header bleibt), aber der Kernel konvertiert
Header-Euler → Matrix per 6 trig **nur beim ersten Durchlauf** — nicht möglich
(stateless kernel). → Grid-Header: 6 trig pro Auswertung bleibt — aber nur wenn
der Strahl in der Bounding-Sphere ist (Guard vorhanden). Kostet nur nahe der Statue.
**Alternativ erweitert der Commit den Header 24 → 36 floats? — Verworfen: 
~1 MB Grid-Layout-Änderung wäre riskant; der Guard macht den Fall selten.**

---

## 5. Erwartete Impact-Schätzung (Vega 8, 1080p, 5 Slots, defaults)

| Hebel | Trig gespart/Pixel/Frame | Reads gespart | Geschätzter FPS-Gewinn |
|---|---|---|messure|
| A (Matrix-Precompute) | ~4 500 | — | +30–60% |
| A2 (Identity-Fast-Path) | restliche 9 FMA×5×150 | — | +5–10% |
| B (Bound Early-Out) | ~4 000 (bei 5 Slots meist weit weg) | ~8 000 | +40–100% (streckenabhängig) |
| C (Materials-Lazy) | — | ~4 000 | +5–15% |
| D (Arch-Hoisting) | — | — | +3–5% |
| E (Recycling + Tetra-Normal) | — | — | −50 Aufrufe → +15–30% |
| **Gesamt** | | | **~2×–3.5×** |

(Bounds großzügig, da scene_sdf ~70–90% der Shader-Zeit stellt.)

## 6. Verifikations-Plan

1. `cargo check --bin test_kernel_launch --release` — ABI-Konsistenz.
2. `cargo run --release --bin test_kernel_launch` — Headless-Launch + Readback
   (assert max_luminanz > 0.05 → nicht-schwarz).
3. Visueller Smoke-Test `sdf_demo_iced` (manuell): Slot-Objekte + Arch + Schatten.
4. FPS-Messung: manuell mit den FPS-Anzeige im GUI (falls vorhanden) oder
   vor/nach-Profilerstellung (Radeon GPU Profiler / `wgpu` Timestamps nicht wired).
5. Optional f16: erst nach A–E testen (`GpuFloat = half::f16` + shader.wgsl
   unpack-Fix: `read_f16` braucht gepackte Paare — der Kernel muss
   Paare von f16 in ein u32 schreiben... cubecl schreibt f16-Elemente einzeln
   (16-bit stores are not a thing in WGSL; cubecl's Tensor<f16> uses packed
   u32 words internally). → Test: obere/untere Half Schreiben, Readback-Statistik.
   Erst danach FPS messen.

## 7. Nicht verfolgt (bewusst)

- **f16/N=4-Codegen:** cubecl-wgpu WGSL-Backend emittiert f32-only trig/sqrt;
  v_pk_*-Instruktionen entstehen nicht → f16 bringt hier nichts. Dokumentiert,
  GpuFloat bleibt f32 für A–E.
- **FastMath::ReducedPrecision** als globales Attribut: riskiert Raymarch-Artefakte;
  als Experiment offen, nicht Teil dieser Passe.
- **Voxel-Grid-Header-Erweiterung (24→36 floats) für Matrix-Precompute:** ABI-Risiko
  (1 MB Tensor, `sdf_objects_data()`); der existing Bounding-Guard macht den
  Euler-Pfad selten genug.
- **pillar_holes-Short-Circuit:** mathematisch nicht äquivalent (max-Trim überall);
  verworfen.

---

## 8. Ergebnis der Umsetzung (2026-12-18)

| Optimierung | Status | Anmerkung |
|---|---|---|
| **A** — Matrix-Precompute (CPU) | ✅ umgesetzt | `rotations_data()` (app_state.rs) packt 9-float-Matrizen (Stride 9, `ROTATIONS_COUNT` 300→900); beide Slot-Loops in scene.rs nutzen 9 FMA statt 6 sin/cos. Matrix analytisch verifiziert: max-Fehler 2,8e-14 über 10 000 Zufalls-Rotationen, exakt bei 90°-Achsentests. |
| **B** — Slot-Bounding-Sphere Early-Out | ❌ verworfen (Begründung) | Ein Skip auf `shifted_p` **zerstört die unendliche Raumfaltung**: jedes Objekt wird per Fold in *jeder* Zelle wiederholt (Kopien bei `offset + k·cell`); eine Kugel um das Slot-Offset löscht ferne Kopien → Strahlen fliegen durch Objekte. Das Trig-/SDF-Skip sitzt stattdessen korrekt **in** `evaluate_dynamic_*` auf dem gefalteten `p_slot` (objects.rs, uncommittete Vorbereitung) — dort ist die Kugel-Prüfung gültig, weil `p_slot` endlich ist. |
| **C** — Materials-Lazy-Read | ✅ umgesetzt | Materials (4 floats) werden nur gelesen, wenn `d_obj < 0.5` (Beitrag zum PBR-Mix bei d>0.5 unter 1/4 der Maximalgewichtung; Glow braucht sie nur bei echtem Nahfeld). |
| **D** — Architektur-SDF | ⚪ analysiert, kein Hebel | `pillar_holes` (3 trig) kann nicht übersprungen werden (max-Trim wirkt global); beide sqrt im Arch sind mathematisch notwendig. Arch-Anteil ≈ 10% der Slot-Loop-Kosten. |
| **E** — Redundante SDF-Aufrufe | ✅ umgesetzt | (1) Material-Recycling: `hit_res`/`hit_d` aus dem letzten Marsch-Schritt (p ist exakt der Trefferpunkt) ersetzen den kompletten 2. `scene_sdf`-Call. (2) Neue `scene_sdf_normal_offsets(d0, ...)`: Normalen-Zentrum aus dem Marsch wiederverwendet → 3 statt 4 `scene_sdf_dist`. |

**Verifikation:** `cargo check` clean; Headless-GPU-Test (`test_kernel_launch`,
echter Vulkan-Launch + Readback): **99,8% nicht-schwarze Pixel, Ø-Luminanz 0.177,
Max 0.646 — über 3 Runs bitidentisch** (Material-/Fold-Effekte sichtbar, kein
Regressions-Schwarz). Der Test startete zuvor in einen OnceLock-Panik
(`WGPU_ADAPTER`) — fixed via `gpu_iced::set_wgpu_adapter()` (Test-Support-Funktion).

### f16/N=4-Fazit (für die Referenz)

`GpuFloat = f32` bleibt. Begründung: Das cubecl-wgpu-WGSL-Backend (0.12.0-pre.2)
mappt `f16` auf den WGSL-`f16`-Typ, aber alle Transzendentalen (`sin`, `cos`,
`exp`, `sqrt`) sind in WGSL f32-only — der Codegen castet vor/hinter jeder Op.
Es entstehen **keine** `v_pk_*_f16`-Pack-Instruktionen (GCN5 2×-Rate-Pfad),
somit bleibt f16 ein reiner Genauigkeits-/Underflow-Verlust ohne Throughput-Gewinn.
N=4 sequenziert 4 Pixel pro Thread (4× Registerdruck, gleiche Instruktionanzahl
pro Pixel) — auf Vega 8 (In-order GCN5) ohne v_pk-Kompensation ein Verlust.
Der FPS-Hebel ist nicht die Zahlendarstellung, sondern die **Anzahl der
Transzendentalen und Buffer-Reads** (siehe A/C/E oben).
