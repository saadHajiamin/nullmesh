# Project: NullMesh (v0.2.0 — 302 Commands, 27 Lazy Packs)

## Architecture
- **Hybrid Rust/Python CAD & Rendering Engine** (`nullmesh/`)
  - **Rust core (`src/`, PyO3 0.30 + maturin, `abi3-py39`, cdylib `_nullmesh`)**: Manifold CSG geometry, watertight/mass/collision/wall-thickness analysis, Tier-1 CPU 4-view diagnostic rasterizer, Tier-2 headless `wgpu` 31 PBR renderer (zero windowing/GUI deps: `default-features = false, features = ["std", "vulkan", "metal", "dx12", "wgsl"]`), GLB/USD/FBX/OBJ/STL/PLY/EXR exporters, STL/OBJ/GLB/STEP importers, PNG encode/decode/RMSE image diffing (`image` crate).
  - **Python layer (`python/nullmesh/`)**: AST-validated pipe DSL (`dsl.py`), lazy command/pack registry (`registry.py`), semantic face/axis selectors (`selectors.py`), pluggable `RenderBackend` (`render_backend.py`, `backends/`), YAML-only macro registry (`macros.py`), spatial assertion runner (`assertions.py`), detached subprocess job queue (`jobs.py`), motion/video FFmpeg piping (`motion.py`), 6-tool FastMCP stdio server (`mcp_server.py`), 27 lazy domain packs (`packs/*.py`), and CLI (`cli.py`).
- **Locked-In Constraints**:
  - Zero Blender runtime dependency (optional offline Cycles/EEVEE handoff via `export_to_blender()`); zero GUI/windowing dependencies (`winit`, `x11`, `xcb`, `wayland-sys`, `khronos-egl`).
  - Low-compute runtime (CPU + laptop iGPU friendly); keep `numpy` and `pillow` out of dependencies.
  - Step-history persistence (`$NULLMESH_HOME` or `~/.nullmesh/scenes/<id>.json`, `version: 1` flat expanded steps), atomic rollback with actionable JSON errors, `m` default or `units("mm")`, STL always in `mm`.
  - Lazy-loaded domain packs (`nullmesh/packs/*`) strictly matching `registry.PACKS`.
  - Agent-saved custom macros in `nullmesh_home()/macros/*.yaml` strictly YAML-only (`yaml.safe_load`, zero arbitrary Python execution).
  - 3-tier headless renderer: `snapshot` (Tier 1 Rust CPU), `realtime` (Tier 2 headless Rust `wgpu`, **Phase 2B binding decision**), `pathtrace` (Tier 3 Mitsuba 3, **Phase 4 binding decision**).
  - No regression of Phase 1 / Phase 2A (62 baseline pytest cases, `test_packs_load_only_when_used`, `test_pack_manifest_matches_the_packs`).

## Code Layout
```text
nullmesh/
├── Cargo.toml                  # rust deps (+ wgpu 31 no-gles, pollster, bytemuck)
├── pyproject.toml              # maturin config, pyyaml>=6 core dep, optional extras, scripts
├── AGENTS.md                   # (M3) <800 tokens LLM guide with 5 concrete examples
├── README.md                   # updated documentation
├── PROJECT.md                  # this living architecture & milestone index
├── src/
│   ├── lib.rs                  # PyO3 Scene class & bindings
│   ├── mesh.rs                 # Part (+ Material, PartRole), primitives, watertight, mass, Stats
│   ├── csg.rs                  # Manifold bridge, CSG booleans, shell, shared_volume
│   ├── io.rs                   # GLB, STL, PLY exporters
│   ├── render.rs               # Tier-1 CPU 4-view snapshot rasterizer (+ vision helpers)
│   ├── lookdev.rs              # (M2B) Material, Light, Fog, Ground, Camera, presets, serde
│   ├── wgpu_render.rs          # (M2B) Headless cached wgpu 31 multi-pass PBR renderer + vision passes
│   ├── shaders/                # (M2B) WGSL shaders (shadow, pbr, fog, bloom, tonemap, vision)
│   └── analysis.rs             # (M3/M5) Uncapped check_collisions, BVH raycast min_wall_mm, measure_clearance, raycast
├── python/nullmesh/
│   ├── __init__.py
│   ├── cli.py                  # nullmesh [--scene NAME] [--assert ...] [--detach] [--job-status ID] "<pipeline>"|-
│   ├── registry.py             # COMMANDS, PACKS manifest, Command(kind in shape|modifier|lookdev|state), Context
│   ├── dsl.py                  # nullmesh_home(), AST parser/checker, step history, Session.eval(), macro & assert hooks
│   ├── selectors.py            # face/axis semantic placement
│   ├── commands.py             # core shapes, transforms, booleans, state, lookdev, render/snapshot/export
│   ├── render_backend.py       # (M2B) RenderMetadata, RenderBackend protocol, backend registry
│   ├── backends/
│   │   ├── __init__.py
│   │   └── pathtrace.py        # (M4) Mitsuba 3.10.0 Tier-3 renderer
│   ├── macros.py               # (M3) YAML-only macro registry & safe literal interpolation
│   ├── assertions.py           # (M3) --assert parser & pre-export assertion runner
│   ├── mcp_server.py           # (M3) 6-tool FastMCP stdio server (nullmesh-mcp)
│   ├── jobs.py                 # (M4) --detach subprocess job queue & worker entrypoint
│   ├── motion.py               # (M4) easing, camera/part motion tracks, FFmpeg rawvideo pipe
│   └── packs/
│       ├── __init__.py
│       ├── cad.py              # existing: enclosure, standoff, gear, vent_grille
│       ├── mograph.py          # existing: exploded_view
│       ├── fx.py               # (M5) god rays, dust motes, rain, laser beam, particle shell
│       ├── arch.py             # (M5) wall, window, doorway, staircase, city block, road
│       ├── nature.py           # (M5) terrain, scatter, puddles, moss, rubble
│       ├── vision.py           # (M5) depth, normal, id mask, clay, contact sheet, compare_render
│       └── layout.py           # (M5) snap_to_floor, stack_vertical, check_collision, measure_clearance, auto_reframe, export_blueprint
└── tests/
    ├── test_e2e.py             # Phase 1 baseline (must keep passing)
    ├── test_phase2a.py         # Phase 2A baseline + pack manifest invariants (must keep passing)
    ├── test_m2b.py             # (M2B) lookdev, RenderBackend, wgpu 1080p PNG & metadata
    ├── test_m3.py              # (M3) YAML macros, --assert gates, FastMCP stdio + token checks, AGENTS.md
    ├── test_m4.py              # (M4) Mitsuba pathtrace, --detach job queue, motion & FFmpeg MP4/WebM
    └── test_m5.py              # (M5) fx/arch/nature/vision/layout packs, packaging & wheel smoke test
```

## Feature Inventory
Every feature from `ORIGINAL_REQUEST.md` is assigned to a milestone (zero unassigned).

| # | Feature | Description | Milestone | Source |
|---|---------|-------------|-----------|--------|
| 1 | Lookdev Scene State | Undoable `apply_material`, `add_emission`, `add_studio_light`, `add_volumetric_fog`, `add_ground`, `frame_camera`, `set_focal_length` + presets (`matte_obsidian`, `dramatic_rim`, `3/4_hero`, etc.) | M2B | ORIGINAL_REQUEST Phase 2B |
| 2 | `RenderBackend` Interface | Unified `render(scene, mode, res, out_path) -> RenderMetadata` (`is_blank`, `alpha_coverage_pct`, `ms`, `path`, `mode`, `width`, `height`, `backend`, `adapter`) | M2B | ORIGINAL_REQUEST Phase 2B |
| 3 | Tier 1 Adapter (`snapshot`) | Existing Rust CPU 4-view rasterizer wrapped into `RenderBackend` (`mode="snapshot"`, preserving `snapshot()` 2*res x 2*res contract) | M2B | ORIGINAL_REQUEST Phase 2B |
| 4 | Tier 2 Renderer (`realtime` / `wgpu`) | Headless Rust `wgpu 31` PBR renderer (no `gles`/windowing deps): shadows, rim/studio lights, emissive + bloom, height/distance volumetric fog, ground plane, ACES tonemap, CPU `llvmpipe` fallback, 1080p PNG + metadata | M2B | ORIGINAL_REQUEST Phase 2B + Binding Decision |
| 5 | YAML Macro Registry | `nullmesh_home()/macros/*.yaml`, `yaml.safe_load`, strict schema + typed defaults + safe literal substitution, zero arbitrary Python, `list_macros`, `save_macro`, DSL expansion into flat `version: 1` steps | M3 | ORIGINAL_REQUEST Phase 3 |
| 6 | `--assert` Spatial Gates | Pre-export validation (`watertight=true`, `max_size_m`, `min_wall_mm` via Rust BVH raycast, `no_collisions=true` via uncapped Rust collision engine), rollback on failure, structured JSON diagnostics | M3 | ORIGINAL_REQUEST Phase 3 |
| 7 | 6-Tool FastMCP Stdio Server | `eval`, `inspect`, `snapshot`, `export`, `list_macros`, `save_macro`; `show_banner=False`, `output_schema=None`, total schema < 1,000 tokens, real stdio client E2E test | M3 | ORIGINAL_REQUEST Phase 3 |
| 8 | `AGENTS.md` | < 800 tokens teaching pipe syntax, named parts, units, lookdev/assert, and YAML macro workflow in 5 concrete examples | M3 | ORIGINAL_REQUEST Phase 3 |
| 9 | Tier 3 Renderer (`pathtrace` / Mitsuba 3) | Mitsuba `3.10.0` backend wired into `mode="pathtrace"`: PLY export, principled/roughdielectric BSDFs, emission, lights, bounded `null`-BSDF `volpath` fog, `aov` coverage, `Bitmap.write` PNG | M4 | ORIGINAL_REQUEST Phase 4 + Binding Decision |
| 10 | `--detach` Async Job Queue | Non-blocking background subprocess returning `job_id`, frozen step snapshot, atomic `status.json`, stale-PID detection, `job_status(job_id)` via CLI/DSL/MCP | M4 | ORIGINAL_REQUEST Phase 4 |
| 11 | Motion & Video Primitives | `set_easing`, `orbit_camera`, `flythrough_path`, `assemble_parts`, `animate_spin`, `render_turntable`, piping raw RGB24 to FFmpeg for MP4 (`libx264`) and WebM (`libvpx-vp9`) | M4 | ORIGINAL_REQUEST Phase 4 |
| 12 | `fx` Lazy Pack | `add_god_rays`, `add_dust_motes`, `add_rain_particles`, `add_laser_beam`, `add_particle_shell` (`PartRole::Fx`, translucent/additive in `wgpu`) | M5 | ORIGINAL_REQUEST Phase 5 |
| 13 | `arch` Lazy Pack | `add_wall`, `cut_window`, `cut_doorway`, `add_staircase`, `add_city_block`, `add_road` | M5 | ORIGINAL_REQUEST Phase 5 |
| 14 | `nature` Lazy Pack | `add_terrain` (watertight slab), `scatter_on_surface` (Rust BVH raycast), `add_puddles`, `add_moss`, `add_rubble` | M5 | ORIGINAL_REQUEST Phase 5 |
| 15 | `vision` Lazy Pack | `render_depth_map`, `render_normal_map`, `render_id_mask`, `render_clay_pass`, `render_contact_sheet`, `compare_render` (RMSE pixel diff via Rust `image` crate) | M5 | ORIGINAL_REQUEST Phase 5 |
| 16 | Layout & Inspection Utilities | `snap_to_floor`, `stack_vertical`, `check_collision`, `measure_clearance`, `auto_reframe`, `export_blueprint` (orthographic SVG) | M5 | ORIGINAL_REQUEST Phase 5 |
| 17 | Packaging & Extras | `pyproject.toml` core `pyyaml>=6`, optional extras `mcp`, `pathtrace`, `video`, `all`, `dev`, `nullmesh-mcp` script, `maturin build --release` wheel verified | M5 | ORIGINAL_REQUEST Phase 5 |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|------|-------|-------------|--------|
| M1/M2A | Baseline Core + Lazy Packs | Existing Phase 1 v2 + Phase 2A (`fd2b23e`, 62/62 pytest) | none | DONE |
| M2B | RenderBackend, Lookdev & Headless `wgpu` | Features 1–4; exit criteria: single pipe renders 1080p PNG (`matte_obsidian`, `dramatic_rim`, `add_volumetric_fog`, `3/4_hero`) with JSON metadata, zero Blender/GUI deps | M2A | DONE (`7fc8688`, 9 Rust + 85 pytest pass, 234ms warm / 540ms cold 1080p) |
| M3 | YAML Macros, `--assert`, FastMCP & `AGENTS.md` | Features 5–8; exit criteria: MCP stdio agent builds multi-part model, snapshots, fixes failed `--assert`, saves lookdev macro, exports watertight GLB/STL | M2B | DONE (`730faa8`, 14 Rust + 93 pytest pass, MCP 623 tok, AGENTS 695 tok) |
| M4 | Mitsuba 3 Pathtrace, `--detach` & Motion | Features 9–11; exit criteria: `eval --detach` runs 36-frame realtime (and pathtrace verified) turntable, polls to completion, outputs smooth MP4 (plus WebM verified) | M2B, M3 | DONE (`110b02c`, 16 Rust + 102 pytest pass, 36-frame MP4 2.16s, 0.001% coverage parity) |
| M5 | Domain Packs, Vision Passes & Packaging | Features 12–17; all 5 packs lazy-loaded matching `registry.PACKS`, vision/RMSE passes without NumPy/Pillow, maturin wheel verified | M2B, M3, M4 | DONE (`75bdfbc`, 20 Rust + 109 pytest pass, 7 packs / 33 cmds, 3.5 MB abi3 wheel) |
| Final | Whole-Project Verification | Clean full pytest + cargo test + cargo clippy + cargo tree zero-GUI check + Exit Criteria re-run + git hygiene | M5 | DONE (verified on `75bdfbc`: 20 Rust, 0 clippy warnings, 109 pytest, zero GUI/Blender/NumPy/Pillow, Phases 2B–5 Exit Criteria re-run clean) |

## Interface Contracts
### `dsl.py` ↔ `macros.py` / `jobs.py` / `assertions.py`
- `nullmesh_home() -> Path`: `Path(os.environ["NULLMESH_HOME"])` if set and non-empty, else `Path.home() / ".nullmesh"`.
- `registry.Command.kind`: `"shape" | "modifier" | "lookdev" | "state"`.
  - `"lookdev"` steps are recorded in `state.steps`, replayed by `State.load()`, and rejected inside nested shape expressions.
  - Target-taking lookdev (`apply_material`, `add_emission`) are `"modifier"` so they work both top-level and inside nested shape pipelines.
- `Session.eval(pipeline: str, assertions: list[str] | None = None, detach: bool = False) -> dict`:
  - Preserves existing `{ok, scene, outputs}` and `{ok: false, error, stage, command, files_written}`.
  - Pre-export assertions run immediately before any `export` command; failure rolls back state and leaves `files_written: []`, adding `"assertions": [...]`.
  - `detach=True` snapshots frozen steps to `nullmesh_home()/jobs/<id>/request.json`, spawns `python -m nullmesh.jobs --run <id>`, returns `{"ok": true, "job_id": id, "status": "queued", "log_path": ...}`.

### `render_backend.py` ↔ `src/wgpu_render.rs` / `backends/pathtrace.py` / `commands.py`
- `RenderMetadata` dict keys: `type` (`"render"` or `"snapshot"`), `mode` (`"snapshot"|"realtime"|"pathtrace"`), `path`, `width`, `height`, `is_blank` (`bool`), `alpha_coverage_pct` (`float`), `ms` (`float`), `backend` (`str`), `adapter` (`str`), optional `samples` (`int`).
- `render(out="render.png", mode="realtime", res=1080, width=None, height=None, samples=None)`: `res` is vertical height at 16:9 (`1080` → `1920×1080`) for `realtime`/`pathtrace`; `snapshot` preserves `2*res × 2*res` 4-view grid.
- `Scene::export_render_payload() -> str` (JSON + mesh export helper `write_ply`) exposes canonical geometry + `Lookdev` + per-part `Material` + `PartRole` (`Solid` | `Fx`).

### `src/analysis.rs` ↔ `assertions.py` / `packs/layout.py` / `packs/nature.py`
- `Scene::check_collisions_json() -> String`: uncapped list of `{"a", "b", "shared_volume"}` for `PartRole::Solid` parts.
- `Scene::min_wall_thickness_json() -> String`: BVH inward ray-cast per solid part returning minimum thickness (`m`), part name, hit location, and any skipped-open-mesh warnings.
- `Scene::measure_clearance_json(a, b) -> String`: min Euclidean distance (`m`), closest points, `colliding` bool.
- `Scene::raycast_surface_z(target, x, y) -> Option<(f64, [f64; 3])>`: downward BVH hit height and normal for `scatter_on_surface`.

### `registry.PACKS` Invariant
- Every `@command` defined in `python/nullmesh/packs/<pack>.py` MUST appear in `registry.PACKS` mapping to `<pack>`, and core/unknown commands MUST import zero `nullmesh.packs.*` modules.
- Zero cross-pack imports are allowed (`test_lazy_loading_all_m5_packs` verifies invoking a pack command loads only that single pack).

---

## Phase 6: Complete 200-Function Standard Library & Audit Caveats

### Overview
- Expand NullMesh from **72 commands** (39 core + 33 pack across 7 packs) to **231 commands** (39 core + 192 pack across **20 lazy-loaded packs** = 7 extended + 13 new), genuinely implementing ALL 200 functions in `.agents/teamwork/ORIGINAL_REQUEST.md` (ZERO stubs/no-ops) with ergonomic typed parameters and full backward compatibility for all 72 existing commands.
- Fix all 3 prior-audit caveats:
  1. `export_blueprint(views=...)` forwarding `views` through `layout.py` → `src/lib.rs` → `src/io.rs` with dynamic SVG grid.
  2. `jobs.py` stale PID detection for `"queued"` as well as `"running"` (persisting `worker.pid` race-free + startup grace period).
  3. `src/mesh.rs` `analyze()` skipping `PartRole::Fx` for pairwise intersection warnings (+ `shared > 0.0` guard).
- Preserve all locked-in constraints: zero Blender, zero GUI/windowing/`gles`, `pyyaml>=6` only core dep, lazy loading, atomic rollback + JSON errors, step history, units (`m`/`mm`/`cm`), YAML-only macros, 6-tool FastMCP (`< 1,000` tok), `AGENTS.md` (`< 800` tok, 5 blocks).

### Phase 6 Pack Taxonomy (20 Lazy Packs, 192 Pack Cmds + 39 Core = 231)
| Pack (`python/nullmesh/packs/*.py`) | Owner | Existing | New | Total |
|---|---|---:|---:|---:|
| `primitives.py` (new) | W1 (`worker_geom`) | 0 | 5 | 5 |
| `modeling.py` (new) | W1 (`worker_geom`) | 0 | 10 | 10 |
| `deform.py` (new) | W1 (`worker_geom`) | 0 | 10 | 10 |
| `cad.py` (ext) | W1 (`worker_geom`) | 4 | 12 | 16 |
| `arch.py` (ext) | W1 (`worker_geom`) | 6 | 6 | 12 |
| `layout.py` (ext) | W1 (`worker_geom`) | 6 | 8 | 14 |
| `shaders.py` (new) | W2 (`worker_lookdev`) | 0 | 8 | 8 |
| `materials.py` (new) | W2 (`worker_lookdev`) | 0 | 10 | 10 |
| `lighting.py` (new) | W2 (`worker_lookdev`) | 0 | 9 | 9 |
| `fx.py` (ext) | W2 (`worker_lookdev`) | 5 | 4 | 9 |
| `camera_post.py` (new) | W2 (`worker_lookdev`) | 0 | 8 | 8 |
| `diagnostics.py` (new) | W2 (`worker_lookdev`) | 0 | 7 | 7 |
| `vision.py` (ext) | W2 (`worker_lookdev`) | 6 | 2 | 8 |
| `nature.py` (ext) | W3 (`worker_sim`) | 5 | 6 | 11 |
| `organic.py` (new) | W3 (`worker_sim`) | 0 | 10 | 10 |
| `physics.py` (new) | W3 (`worker_sim`) | 0 | 10 | 10 |
| `animation.py` (new) | W3 (`worker_sim`) | 0 | 4 | 4 |
| `rigging.py` (new) | W3 (`worker_sim`) | 0 | 10 | 10 |
| `mograph.py` (ext) | W3 (`worker_sim`) | 1 | 10 | 11 |
| `pipeline.py` (new) | W3 (`worker_sim`) | 0 | 10 | 10 |

### Phase 6 Milestones & Disjoint Write Ownership
| # | Name | Exclusive Files Owned | Dependencies | Status |
|---|---|---|---|---|
| P6-M0 | Rust Core, Shaders, PyO3 Primitives & Caveats #1/#3 | `src/*.rs`, `src/shaders/*.wgsl` (`Cargo.toml` unchanged unless needed, zero GUI/gles) | none | DONE (`5c72948`, 38 Rust + 109 pytest, 0 clippy warnings, zero GUI/gles) |
| P6-M1 | W1: Geometry, Modeling, Deform, CAD, Arch & Layout | `python/nullmesh/packs/{primitives,modeling,deform,cad,arch,layout}.py`, `tests/test_stdlib_geom.py` | P6-M0 | DONE (67 cmds, Caveat #1 Py fixed, 54/55 pytest; only expected pre-integration manifest test) |
| P6-M2 | W2: Shaders, Materials, Lighting, FX, Camera/Post, Diagnostics & Vision | `python/nullmesh/packs/{shaders,materials,lighting,fx,camera_post,diagnostics,vision}.py`, `tests/test_stdlib_lookdev.py` | P6-M0 | DONE (59 cmds, 95/95 pytest w/ real wgpu pixel diffs) |
| P6-M3 | W3: Nature, Organic, Physics, Animation, Rigging, MoGraph, Pipeline, `jobs.py` (Caveat #2) & `motion.py` | `python/nullmesh/packs/{nature,organic,physics,animation,rigging,mograph,pipeline}.py`, `python/nullmesh/jobs.py`, `python/nullmesh/motion.py`, `tests/test_stdlib_sim.py` | P6-M0 | DONE (66 cmds, Caveat #2 fixed, motion tracks, 35/35 pytest) |
| P6-M4 | Integration, Registry, DSL, Docs & Full 200-Fn Contract Tests | `python/nullmesh/registry.py`, `python/nullmesh/dsl.py`, `tests/test_m5.py`, `tests/test_stdlib_200_contract.py`, `README.md`, `AGENTS.md` | P6-M1, P6-M2, P6-M3 | DONE (`9a88c31`, 231 cmds / 20 packs, 38 Rust + 232 pytest, 3.90 MB wheel, MCP 635.2 tok, AGENTS 727.5 tok) |
| P6-V | Verification Wave (2 Reviewers, 2 Challengers, 1 Forensic Auditor) + Sentinel Victory Audit | read-only verification | P6-M4 | DONE (findings resolved in P7) |

### Phase 6 Interface Contracts (P6-M0 Rust → Python Packs)
- **Raw mesh & meta**: `get_mesh(name)`, `add_mesh(...)`, `set_mesh(...)`, `remove_part(name)`, `rename_part(old, new)`, `set_part_meta(...)`, `get_part_meta(name)`, `instance_clone(source, new_name, offset=None)` (shared `Arc<MeshData>`), `get_extra_json()`, `set_extra_json(s)`, `get_lookdev_json()`, `to_json()`, `Scene.from_json(s)`.
- **Geometry & analysis**: `bevel_edges`, `subdivide_smooth`, `decimate_mesh`, `deform_part`, `fracture_voronoi`, `remesh_voxel`, `add_wireframe_mesh`, `slice_part_plane`, `part_mass_json`, `check_watertight_json`, `auto_uv_unwrap`, `bake_ao`, `bake_lighting`, `auto_lod`, `cull_frustum`, `closest_point_on_target`.
- **Lookdev / Shaders / Lights / Camera / Post-FX**: `set_material_ext(target, json)`, `add_custom_light(json)`, `set_lookdev_ext(json)`, `set_camera_ext(json)` with `GpuMaterial` storage buffer in `pbr.wgsl`, `dof.wgsl`, configurable `bloom.wgsl`, upgraded `tonemap.wgsl`, `wireframe.wgsl`, `hdri` RGBE loader, procedural shader modes, weathering overlays, gobo, caustics, and backdrop modes (`cyclorama`, `gradient`, `solid`, `transparent`, `starfield`).
- **Vision & Export**: `render_depth_map(..., bit_depth=8|16)`, `render_normal_map(..., space="camera"|"world"|"tangent")`, `render_wireframe_pass(...)`, `render_alpha_sticker(...)`, `export_blueprint_svg(path, units_str="m", scale=None, views=None)`, upgraded `write_glb` (materials/UVs/colors/hierarchy), `write_compressed_glb` (`KHR_mesh_quantization`), `write_usd` (`.usda`), `write_fbx` (FBX 7.4 ASCII).

---

## Phase 7: 300-Function Standard Library & P6-V Bugfixes

### Overview
- Expands NullMesh from **231 commands / 20 packs** (`9a88c31`) to **300 registered commands** (**39 core + 261 pack** across **27 strictly lazy-loaded packs** = 7 new + `pipeline` +1), covering ALL 200 Phase 6 + ALL 69 Phase 7 = **269 requested names** with zero overlap, zero stubs, and full backward compatibility.
- Resolves all P6-V audit findings across Rust shaders (`GpuMaterial` 288B dedicated `wear_color`/`rust_color`/`dust_color`/`outline_color`, `toon` `bands >= 2.0`, `hologram` `opacity`, `subsurface_radius`, un-clamped procedural shader knobs), `io.rs` quantization (`-32767..=32767`), `mesh.rs` `transform()` pivot handling, `arch.py` unit scaling + doorway hinge clearance, `macros.py` pack-shadow ordering, `jobs.py` PID/reaping hardening, `physics.py` spring/force sim & `bake_sim_frame`, `rigging.py` axis-aware `mirror_pose`, `animation.py` force-aware `cloth_drape`, and `pipeline.py` expanded `randomize_seed` tags.
- Preserves ALL locked-in constraints: zero Blender runtime dep, zero GUI/windowing/`gles`, `image` built-ins only `["png", "bmp", "pnm", "tga"]`, `pyyaml>=6` only core dep, lazy loading across all 27 packs, pure-AST `search_functions`/`get_function_schema`, 6-tool FastMCP (`< 1,000` tok), and `AGENTS.md` (`< 800` tok, 5 blocks).

### Phase 7 Additions to Code Layout
- **Rust (`src/`)**:
  - `src/exr.rs` — Pure-Rust uncompressed scanline multi-layer OpenEXR 2.0 writer (`Float` & `Half`, FNV-1a Cryptomatte IDs).
  - `src/import_io.rs` — Pure-Rust mesh importer (`.stl` binary/ASCII, `.obj`+`.mtl`, `.glb` incl. `KHR_mesh_quantization`, planar/faceted ISO 10303-21 `.step`/`.stp`).
  - `src/wgpu_render.rs`, `src/shaders/{pbr,fog,tonemap,vision}.wgsl` — `texture_2d_array` bindings, triplanar mapping, alpha cutout decals, per-face `material_slots`, single-level `blend_material`, `PartVisibility`, `shadow_catcher`/`holdout`, `ToneParams` 80B (`AgX`/`ACES`/`Filmic`/`Standard`/`Raw`), and linear AOV/Cryptomatte EXR passes.
  - `src/csg.rs`, `src/mesh.rs`, `src/analysis.rs`, `src/io.rs`, `src/lib.rs` — `extrude_profile`, `revolve_profile`, `offset_profile`, `bisect_mesh`, `recalculate_normals`, `merge_by_distance`, `fill_holes`, `set_shading`, `raycast_json`, `check_occlusion_json`, `get_camera_coverage_json`, `bake_normal_map`, `assign_material_slot`, `set_visibility`, `render_passes_exr`, `write_obj`, `blend_rgb24_frames`.
- **Python Lazy Packs (`python/nullmesh/packs/`)**:
  - `curves.py` (10): `add_polyline`, `add_bezier_curve`, `extrude_profile`, `revolve_profile`, `sweep_along_path`, `loft_profiles`, `offset_profile`, `fillet_corners`, `bisect_mesh`, `bridge_edge_loops`
  - `mesh_ops.py` (10): `select_faces`, `select_edges`, `select_by_tag`, `recalculate_normals`, `merge_by_distance`, `fill_holes`, `separate_loose_parts`, `join_meshes`, `apply_transforms`, `set_shading`
  - `assets_uv.py` (10): `import_mesh`, `import_svg`, `apply_image_texture`, `add_decal`, `set_uv_scale`, `triplanar_map`, `bake_normal_map`, `assign_material_slot`, `blend_materials`, `set_vertex_color`
  - `spatial.py` (10): `get_bounds`, `get_volume_area`, `raycast`, `check_floating`, `check_occlusion`, `check_scale_ratio`, `get_camera_coverage`, `get_distance`, `assert_no_overlap`, `get_part_stats`
  - `scene_graph.py` (9): `set_transform`, `move_relative`, `delete_object`, `rename_object`, `set_visibility`, `set_parent`, `duplicate_object`, `search_functions`, `get_function_schema`
  - `timeline.py` (10): `set_timeline`, `add_keyframe`, `add_camera`, `switch_camera`, `track_camera_to`, `animate_visibility`, `animate_morph`, `animate_path_follow`, `loop_animation`, `add_motion_blur`
  - `render_config.py` (9): `set_render_config`, `set_world_environment`, `set_color_management`, `set_shadow_catcher`, `set_holdout_mask`, `add_render_pass`, `export_to_blender`, `export_stl`, `export_obj`
  - `pipeline.py` (+1 → 11): `+load_checkpoint`
- **Core (`python/nullmesh/`)**:
  - `commands.py` — Concise 1-line docstrings on all 39 core commands; `render()` defaults `mode=None, res=None` honoring `render_config`.
  - `render_backend.py` — `load_render_config` / `_engine_to_mode` honoring `width`/`height`/`res`/`samples`/`engine`.
  - `dsl.py` — `EXPORT_CMDS` gates all 7 exporters (`export`, `export_usd`, `export_fbx`, `compress_glb`, `export_stl`, `export_obj`, `export_to_blender`); `"rename_object"` replay whitelist.
  - `motion.py` — Full Cat 26 evaluation order (timeline/loop, visibility, morph, path-follow w/ banking, keyframes, camera switching/tracking, shutter motion blur).
- **Tests (`tests/`)**: `test_p7_geom_assets.py`, `test_p7_scene_pipeline.py`, `test_p7_300_contract.py`.

### Phase 7 Milestones
| # | Name | Owner | Scope | Status |
|---|---|---|---|---|
| M-Rust | Rust Core, WGSL, EXR, Importers & PyO3 | `worker_p7_rust` | `Cargo.toml`, `src/*.rs`, `src/shaders/*.wgsl` | DONE (`52/52` cargo tests, 0 clippy warnings, 10 direct crates) |
| M-Geom | P6-V + Cats 21–24 (40 cmds) | `worker_p7_geom` | 10 existing packs + `{curves,mesh_ops,assets_uv,spatial}.py`, `tests/test_p7_geom_assets.py` | DONE |
| M-Scene | P6-V + Core + Cats 25–27 (29 cmds) | `worker_p7_scene` | core modules + 4 existing packs + `{scene_graph,timeline,render_config}.py`, `tests/test_p7_scene_pipeline.py` | DONE |
| M-Int | Integration, Docs, Contract Tests & Wheel | `worker_p7_integrate` | `registry.py`, `README.md`, `AGENTS.md`, `PROJECT.md`, `tests/test_{m5,stdlib_200_contract,p7_300_contract}.py`, integration fixes | DONE (`293/293` pytest, `86/86` order, `9/9` m3, 4.49 MB wheel) |
| M-Verify | Focused Verification + Fix + Re-Verification | `verifier_p7_rust_core`, `verifier_p7_py_packs`, `worker_p7_fix`, `verifier_p7_reverify` | Independent Rust/WGSL/core + Python packs 21–27 verification, 14 defects + 3 sub-bugs fixed & re-verified (`APPROVE`) | DONE (0 clippy warnings, `52/52` Rust, `295/295` pytest, `86/86` order, `9/9` m3, `4,503,139` B wheel + core-only smoke, `AGENTS.md` `745.2` tok, FastMCP 6 tools `752.2` tok) |
