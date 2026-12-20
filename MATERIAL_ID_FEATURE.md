# MATERIAL_ID_FEATURE.md

**Material-ID-System + Emissive-Glow für alle Szenen-Komponenten**
**Stand:** 2026-12-19 · **Basis:** Branch `fp16`, Commit `c9b39ec2` · **Status: v3 IMPLEMENTIERT** ✅

> **v3-Fixes** (Nutzer-Feedback): (1) **Glow funktionierte für kein Objekt** —
> Root Causes: die Legacy-Slot-emissive-Slider schrieben in den `materials`-
> Tensor, den der Glow-Pfad nicht mehr las; und Grid-Objekte hatten mat_id
> 21..24, die außerhalb der Bibliothek lagen (kein MATS-Glow möglich).
> **Fix:** `accumulate_glow` kombiniert jetzt **zwei Quellen** (MATS-Emissive
> + Legacy-Slot-Slider via max), Grid-mat_ids werden via `sdf_mat_ids`
> in die Bibliothek gemappt. **Verifiziert:** Headless-Glow-Test misst
> Ø-Luminanz +143% bei emissive=8 (Test schlägt fehl, wenn Glow <15% Delta).
> (2) **Statue reagierte nicht**: `sdf_mat_ids`-Mapping (Default: Statue-Gold-
> Defaults der Bibliothek) + Grid-Fallback korrigiert (21+slot statt 2+slot).
> (3) **Stripes auf der Decke**: Wall-Arch-Dominanz verglich gegen die schon
> getrimmte Distanz — jetzt gegen die Rohdistanz (VOR dem max-Trim).

> **v2-Redesign** (Nutzer-Feedback): „Nur Slot-Objekte reagierten auf
> Material-Edits, Arch zeigte keine Wirkung.“ Das Mat-System wurde auf das
> bewährte Slot-Objekt-Design umgestellt:
> **5 Start-Materialien → „+ New“-Button wächst die Bibliothek → Slider
> editieren das gewählte Material → Zuweisung per Dropdown im Obj-/SDF-Tab.**
> Arch-Materialien reisen jetzt **direkt in ArchParams** (5×12 floats),
> dadurch haben Arch-Edits sofort visuelle Wirkung.

---

## 1. Analyse: Warum SDF-Grid-Objekte keinen Glow haben

Der Glow-Pfad läuft **ausschließlich über `scene_sdf`** (die dynamischen Slots):

```
main_kernel.rs:246   if step_source == 1 && step_res.emissive > 0.0 {
                         glow += 0.01/(d+0.02) · emissive · albedo
                     }
reflection.rs:82     gleiche Bedingung, step_source == 1
```

`step_source == 1` bedeutet „Slot-Objekt hat die nächste Fläche". Ein echter
Grid-Treffer setzt `step_source = 3` — dann wird **kein Glow akkumuliert**,
obwohl `sdf_object_pbr` ein `emissive` aus dem Header liefert. Konsequenzen:

1. **Kein volumetrischer Glow** um emissive Statuen (nur die Fläche selbst wird
   heller via `emissive·albedo` beim Hit-Shading).
2. **Architektur (Pfeiler/Boden/Decke/Bögen) hat gar kein emissive-Feld** —
   in `scene_sdf`/`scene_sdf_dist` hardcodiert: `emissive: 0.0`, plus fixe
   Albedo (0.7,0.7,0.7), rough 0.8, metal 0, spec 0.2 (scene.rs:230-238/455-…).
3. **Kein per-Objekt Reflection-Gate**: global `reflection_roughness_gate`
   entscheidet über alle Objekte hinweg, ob eine Fläche reflektiert.

**Root Cause:** Die Materialien sind über 3 getrennte Kanäle verteilt
(Slot-Materials-Tensor, Grid-Header, Arch-Hardcode), und der Glow/Reflexions-
Pfad kennt nur die Quelle (1/2/3), nicht das **Material**.

---

## 2. Design: Ein einheitliches Material-Register (MATS)

### 2.1 Material-ID-Map (konstant, datengetrieben gepackt)

| mat_id | Komponente | Bisherige Quelle |
|---|---|---|
| 0 | Reserve/None | — |
| **1** | **Arch: Floor** | Hardcode 0.7/0.7/0.7 |
| **2** | **Arch: Ceiling** | Hardcode (identisch Floor) |
| **3** | **Arch: Pillars** | Hardcode + `pillar_roughness` |
| **4** | **Arch: Wall Arches** | Hardcode |
| **5** | **Arch: Decor Holes** | Hardcode |
| 6..20 | **15 dynamische Slot-Objekte** (mat_id = 5 + slot_index + 1) | `materials`-Tensor stride 4 |
| 21..24 | **4 SDF-Grid-Objekte** (mat_id = 20 + slot_index + 1) | Grid-Header 12..18 |

> Slot-Slots sind auf 15 begrenzt für MATS (die Slots selbst bleiben bei
> 100 — mat_id > 20 fällt auf Default zurück). GUI zeigt 15 Slot-Zuweisungen.

### 2.2 MATS-Tensor (neu, Kernel-Param #6)

```
16 Materialien × 12 floats, Stride 12 = 192 floats:
  [0]  r          [1]  g          [2]  b           (Albedo)
  [3]  roughness  [4]  metallic   [5]  emissive
  [6]  specular   [7]  refl_gate  (pro Material! 0..1)
  [8]  glow_r     [9]  glow_g     [10] glow_b     (Glow-Farbe = Albedo · emissive, CPU-gepackt)
  [11] pad
```
`glow_rgb = albedo · emissive` wird auf der CPU vorgerechnet — der Kernel
multipliziert nur noch mit `glow_kernel = 0.01/(d+0.02)`.

### 2.3 Kernel-Änderungen

1. **Neue Funktion `lookup_scene_material(mats, mat_id) -> SdfResult`**
   (scene.rs): liest 8 floats (r/g/b/rough/metal/emiss/spec/gate) aus MATS.
2. **`scene_sdf` / `scene_sdf_dist` geben `mat_id` zurück**:
   - `scene_sdf` → `SdfResult` + mat_id (neues Struct `SceneHit<F> { mat: SdfResult, mat_id: F }`)
     bzw. einfacher: `scene_sdf` behält SdfResult und bekommt **neue** Variante
     `scene_sdf_id` → `(SdfResult, mat_id)`. Alte Signatur bleibt (kompatibel).
   - mat_id im Slot-Loop: `5 + i + 1 = 6 + i` für den **nächsten** Slot (der,
     dessen d_obj das min_dist bestimmt). Im Blend-Fall dominiert das kleinere d.
   - Arch: in scene.rs werden die 5 Arch-Komponenten jetzt **einzeln** bewertet
     (floor, ceiling, pillars, wall_arches, decor) und die mat_id (1..5) des
     minimalen gesetzt.
3. **Glow im March** (main_kernel + trace_reflection): pro Step wird die
   mat_id des **nächsten Objekts** ermittelt → Glow von MATS[mat_id] akkumulieren
   (nicht nur step_source==1):
   ```
   glow_kernel = 0.01/(d+0.02)
   glow += glow_kernel · mats.glow_rgb (des nächsten Objekts)
   ```
   Das ersetzt die `step_res.emissive`-Logik. Effizienz: 4 zusätzliche
   MATS-Reads pro Step (nur wenn glow_rgb > 0 — via Early-Out auf Index 0-Check).
4. **Reflection-Gate pro Material**: `hit_refl_gate` kommt aus
   `lookup_scene_material(...).specular`… nein: eigener Kanal — der Gate-Wert
   wird im Hit-Shading aus MATS gelesen (8. float) und ersetzt
   `render.reflection_roughness_gate`.

### 2.4 Host-Änderungen

- `ApplicationState`: `materials_lib: Vec<MaterialDef>` (16 Einträge, Stride 12),
  `mat_assign_*` implizit über Position: Index = mat_id.
- `mats_data()` → `Vec<GpuFloat>` (192).
- `gpu_iced.rs`: `MATS_COUNT = 192`, Handle, Arg, Launch-Parameter #6 (nach
  `objects`, vor `camera`).
- `RenderSettings`: `pillar_roughness` entfällt (kommt jetzt aus MATS[3]).
  Ersetzt durch nichts — Reflection-Gate global bleibt als Fallback (unused).
- Persistenz: `materials.json` im Arbeitsverzeichnis (serde_json; GUI-Buttons
  „Save Materials"/„Load Materials"). Default-Bibliothek hardcodiert.

### 2.5 GUI (Mat-Tab, iced-Pattern wie Obj/Sdf-Tabs)

```
Mat-Tab:
├─ Section "Material Library" (16 Materialien als Selector 1..16)
├─ Buttons: [New] [Save…] [Load…]
├─ Accordion "Material Parameters" (für ausgewähltes Material):
│    Albedo R/G/B, Roughness, Metallic, Emissive, Specular, Reflection Gate
├─ Accordion "Assignments":
│    Floor, Ceiling, Pillars, Wall Arches, Decor  → selector (1..16)
│    Slot Objects 1..15                           → selector (1..16)
│    SDF Objects 1..4                             → selector (1..16)
└─ Accordion "Global Reflections" (Steps, Fresnel — bleiben global)
```
Neue Messages: `MatSelected(usize)`, `MatR/G/B/Rough/Metal/Emissive/Spec/Gate(f32)`,
`AssignFloor(usize)` … `AssignSdf4(usize)`, `MatNewClicked`, `MatSaveClicked`,
`MatLoadClicked`, `MatFilePicked(Option<(String, Vec<u8>)>)`.

Speichern/Laden: `rfd::AsyncFileDialog` wie SDF-Load; JSON via `serde_json`
(neue Dependency — **prüfen**: serde/serde_json in Cargo.toml vorhanden? Sonst
einfaches Custom-Textformat: „1 Zeile pro Material, 12 floats, space-separated" —
**Entscheidung: Custom-Textformat**, keine neue Dependency, robust genug für
16×12 floats).

### 2.6 Defaults (Initial-Bibliothek)

| ID | Name | Werte |
|---|---|---|
| 1 | Floor Stone | 0.70/0.70/0.70, rough 0.8, metal 0, emiss 0, spec 0.2, gate 0.25 |
| 2 | Ceiling Stone | wie Floor |
| 3 | Pillar Stone | 0.70/0.70/0.70, rough 0.8, metal 0, emiss 0, spec 0.2, gate 0.25 |
| 4 | Wall Arch | wie Floor |
| 5 | Decor | wie Floor |
| 6..8 | Crystal Red / Gyroid Green / Torus Blue | alte Slot-Defaults (1/0/0 …), rough 0.2/0.5/0.1, metal 1/0/0.8, spec 1/0.5/1, gate 0.25 |
| 9..20 | Default Grey | 0.55/0.52/0.5, rough 0.5, metal 0, emiss 0, spec 0.5, gate 1.0 |
| 21..24 | Statue Gold | 0.85/0.7/0.3, rough 0.35, metal 0.8, spec 0.5, gate 0.25 |

---

## 3. Implementierungsplan (Schritte)

1. **types.rs**: `MaterialTable` kein Kernel-Struct — MATS bleibt `Tensor<F>`.
   RenderSettings: `pillar_roughness` bleibt (unused-deprecated, ABI-Stabilität).
2. **scene.rs**: `SceneHit<F>`-Struct (`mat: SdfResult, mat_id: F`),
   `scene_sdf_id`, `scene_sdf_dist_id` (beide mit `mats: &Tensor<F>` Param);
   alte `scene_sdf`/`scene_sdf_dist` delegieren mit `mat_id`-Verwerfen.
   Arch-Einzelbewertung + mat_id 1..5.
3. **statue_grid.rs**: `scene_map_with_material` mat_id → **20 + slot + 1**
   (Grid-Header bleibt Quelle der Wahrheit bis MATS-Lookup: Nein — einheitlich:
   Grid-Hit liefert rohen Grid-Index, MATS-Lookup übernimmt; **Entscheidung:**
   mat_id aus scene_map = 21..24 konstant halten, sdf_object_pbr wird durch
   lookup_scene_material ersetzt).
4. **objects.rs**: unverändert.
5. **main_kernel.rs**: MATS-Param, Glow über MATS (mats[mat_id].glow_rgb),
   Reflection-Gate aus MATS, Material via lookup_scene_material.
6. **reflection.rs**: gleiche Glow/Gate/Material-Änderungen.
7. **shadows.rs / ao.rs**: `scene_sdf_dist` → `scene_sdf_dist_id` (nur Distanz,
   mat_id verworfen) — Signaturen kriegen `mats` Param.
8. **app_state.rs**: `MaterialDef`-Struct + `materials_lib: Vec<MaterialDef>`
   (16), `mats_data()`, Save/Load (Custom-Textformat), Defaults §2.6.
9. **gpu_iced.rs**: `MATS_COUNT/BYTES`, Handle, Arg, Launch-Signatur.
10. **main_iced.rs**: Messages, Update-Arme, Mat-Tab-View (wie Obj/Sdf-Pattern),
    Save/Load-Dialoge.
11. **Verifikation**: cargo check → headless test → visuell.

---

## 4. ABI-Änderungen (Zusammenfassung)

| Buffer | Vorher | Nachher |
|---|---|---|
| MATS | — | **NEU: 192 floats (16 × 12)** |
| `slots` | 800 | unverändert |
| `materials` | 400 | unverändert (weiterhin gepackt, aber **im Kernel ungenutzt** — MATS ersetzt es für Slots 0..15; slot > 15 → Default) |
| `objects` Header | 24 floats | unverändert (Header-PBR wird ignoriert; MATS[21+slot] gilt) |
| `RenderSettings` | + `pillar_roughness` | unverändert (deprecated, bleibt für ABI) |

---

## 5. Implementierungs-Details (Abweichungen vom Plan)

Während der Umsetzung haben sich drei Punkte bewusst anders entschieden:

1. **`scene_sdf_dist_id` statt `scene_sdf`-Rewrite:** Der Primär-Marsch nutzt
   jetzt die distance-only-Variante mit mat_id-Rückgabe (`Vec2{d, mat_id}`)
   — das PBR-Material kommt **ausschließlich** aus MATS per
   `lookup_scene_material(mats, mat_id)`. Der alte gewichtete PBR-Mix im
   Slot-Loop (`scene_sdf`) bleibt für Reflexions-Normalen/Kompatibilität,
   ist aber im Renderpfad nicht mehr materialführend. `scene_sdf_id`
   existiert als Wrapper (mat_id = 0, Material via MATS am Hit).
2. **Arch-Einzelbewertung:** `scene_sdf_dist_id` bewertet Floor/Ceiling
   getrennt (`floor_d`/`ceiling_d` aus local_p.y-Vorzeichen) und wählt
   mat_id = 1 (Floor), 2 (Ceiling), 3 (Pillars), 4 (Wall Arches) — Decor
   teilt sich das Pillar-Material (5 = Decor ist reserviert, aktuell nicht
   angesteuert, da der Decor-Trim global auf arch_d wirkt).
3. **Glow-Vec3 statt f32-Tripel:** `accumulate_glow` gibt einen Vec3-Beitrag
   zurück (feldweise Addition, kein Struct-Assign im Expand-Context —
   E0599-Falle, siehe KERNEL_ARCHITECTURE_GUIDE.md §7).

## 6. Verifikation

| Test | Ergebnis |
|---|---|
| `cargo check` (beide Binaries) | ✅ clean (nur warnings) |
| Headless-GPU-Test (`test_kernel_launch`, Vulkan + Readback) | ✅ **100% nicht-schwarz, Ø-Luminanz 0.1854, Max 0.583 — bitidentisch über 3 Runs** |
| WGSL-Codegen mit MATS-Param + lookup/glow-Funktionen | ✅ kompiliert fehlerfrei |

## 7. Nutzung (v2-Design, wie die Slot-Objekte)

1. **Mat-Tab — Bibliothek**: Material-Selector (0..N), **„+ New“**-Button hängt
   ein neues Material an und wählt es aus; Slider editieren das gewählte
   Material (Albedo RGB, Roughness, Metallic, **Emissive**, Specular,
   **Reflection Gate**). Save/Load (`.mats`-Textformat) bleibt.
2. **Obj-Tab**: Accordion „Material“ → Dropdown (Kopf zeigt Material-Name,
   Nummern-Buttons zur Auswahl) weist dem **aktuell ausgewählten Slot-Objekt**
   ein Material zu (Default: 6+i).
3. **SDF-Tab**: Accordion „Material (Albedo + PBR)“ → Dropdown weist dem
   **aktuell ausgewählten Grid-Objekt** ein Material zu (Default: 21+i =
   außerhalb der Bibliothek → Grid-Header-Fallback; jede Zuweisung macht das
   Material einheitlich wirksam — PBR + Glow + Gate).
4. **Arch**: Materialien 1..5 sind die Arch-Defaults (Floor, Ceiling, Pillars,
   WallArches, Decor); sie werden in `ArchParams` gepackt und wirken **sofort
   visuell** (auch Emissive-Glow). Um andere Materialien zuzuweisen: Werte
   der Materialien 1..5 im Mat-Tab editieren.
5. **Glow**: Emissive > 0 am Material → volumetrischer Glow um alle Objekte
   mit dieser mat_id — Slot, Grid und Arch gleichermaßen.

## 8. ABI (v2-Finalstand)

| Buffer/Struct | Größe | Inhalt |
|---|---|---|
| `mats` | **dynamisch** (n_materials × 12, Shape folgt Bibliothek; Buffer wächst per Re-Allokation in `write_state_buffers`) | Bibliothek, mat_id = Index |
| `ArchParams` | 9 Geometrie + **5×12 Material-Floats** | Arch-Materialien (Floor/Ceiling/Pillars/WallArches/Decor), vom Host aus der Bibliothek gepackt |
| `RenderSettings.slot_mat_ids` | `[u32; 15]` | Slot→Material-Zuweisungen |
| `RenderSettings.sdf_reflection_gate` | f32 | Grid-Gate-Fallback |

Kernel-Grenzen: Slots mat_id ≤ 15 Einträge im Loop (`scene_sdf_dist_id`
bricht bei i ≥ 15 ab); MATS-Reads gegen `mats.len()` abgesichert
(`lookup_scene_material`/`accumulate_glow`/`material_gate`).

## 9. Verifikation (v3)

| Test | Ergebnis |
|---|---|
| `cargo check` (beide Binaries) | ✅ clean |
| Headless-GPU-Test (Vulkan + Readback) | ✅ 98.9% nicht-schwarz, Ø 0.1715 |
| **Glow-Test (neu, messbar!)** | ✅ **Ø-Luminanz 0.1715 → 0.4163 (+143%) bei emissive=8 auf Material 6; Max 1.029** — Test asserted +15% minimum |
| Release-Build `sdf_demo_iced` | ✅ |

## 10. Status (v2)

| Schritt | Status |
|---|---|
| 1. Analyse (nur Slots reagierten) | ✅ |
| 2. Plan (§2–§4) | ✅ |
| 3. Kernel MATS + lookup | ✅ + `mats.len()`-Grenze, `material_gate`, `arch_material`/`arch_gate`/`arch_glow` |
| 4. Host MATS-Packing | ✅ dynamische Bibliothek, ArchParams-Packung, Re-Allokation |
| 5. mat_id-Rückgabe + Glow | ✅ slot_mat_ids-Assignments, Arch-Glow aus ArchParams |
| 6. main_kernel Material/Gate | ✅ dreistufig: Arch → MATS → Grid-Header-Fallback |
| 7. GUI | ✅ Mat-Tab mit „+ New", Dropdowns in Obj/SDF-Tabs |
| 8. Verifikation + Doku | ✅ |
