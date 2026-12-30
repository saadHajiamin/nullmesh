# NullMesh Agent Guide

Headless Z-up scene-authoring engine (300 cmds, 27 lazy packs): build, set up, validate & preview scenes here, then hand off final production renders to Blender via `export_to_blender()`. Use `nullmesh` CLI or 6 MCP tools (`eval`, `inspect`, `snapshot`, `export`, `list_macros`, `save_macro`). Output is JSON; failures roll back.

## Rules
- **Discovery**: call `search_functions("query")` / `get_function_schema("cmd")` in pipes or MCP `eval` (pure AST, zero pack imports).
- **Pipes**: `cmd(args) | cmd(args)`. Literal args only (nested shapes inside `group`, `cut`, `union`, `intersect`, `boolean_*`, `swap_asset`, `scatter_on_surface`).
- **Targets**: set `name="part"`; target `"part"`, prefix `"grp"`, or `"all"`. Drop target in nested shapes.
- **Units**: `m` default; `units("mm")`/`"cm"` before geometry. `.glb` = m Y-up; `.stl` = mm Z-up.
- **Lookdev & Render**: `apply_material`, `add_emission`, `add_studio_light` (`dramatic_rim`, `soft_studio`, `three_point`, `top_spot`), `add_volumetric_fog`, `add_ground`, `frame_camera` (`3/4_hero`, `front`, `side`, `top`, `iso`, etc.), `set_focal_length`, `set_color_management`. Use `snapshot()`/`render()` for fast headless previews; use `export_to_blender(out_dir)` for final Cycles/EEVEE renders in Blender.
- **Assertions**: `--assert k=v` or MCP `assertions`: `watertight=true`, `max_size_m=0.5`, `min_wall_mm=1.2`, `no_collisions=true`. Gates all `export*` & `compress_glb`.
- **Macros**: `save_macro(name, pipeline, params, description)` saves `$NULLMESH_HOME/macros/<name>.yaml` (`str|int|float|bool|vec3`, `{param}` literal subst). `list_macros()` lists them.
- **CLI**: `nullmesh --scene bot --assert watertight=true "pipeline"`

## 5 Examples

1. **Named parts, cut, placement, snapshot & GLB**
```nullmesh
box(2, 2, 1, name="base") | cut("base", cylinder(0.2, 1.2), face="top", pos=[0.5, 0.5]) | union("base", cylinder(0.3, 0.6), face="top", pos="center") | snapshot("check.png") | export("part.glb")
```

2. **Hollow mm tray & STL export**
```nullmesh
units("mm") | box(60, 40, 20, name="tray") | shell("tray", 2.0, open="top") | export("tray.stl")
```

3. **Lookdev & headless `wgpu` render**
```nullmesh
rounded_box(1, 1, 1, 0.1, name="hero") | apply_material("hero", "matte_obsidian") | add_studio_light("dramatic_rim") | add_volumetric_fog() | add_ground() | frame_camera("3/4_hero") | render("hero.png", mode="realtime", res=512)
```

4. **Groups, array & mirror**
```nullmesh
group(box(0.4, 0.4, 1.0) | translate(x=-0.5), cylinder(0.18, 1.0) | translate(x=0.5), name="pair") | array("pair", x=2, gap=0.3) | mirror("pair", axis="y", at=1.2) | export("assembly.glb")
```

5. **Save & list a YAML macro**
```nullmesh
save_macro("obsidian_stage", ["apply_material({target}, 'matte_obsidian')", "add_studio_light('dramatic_rim')", "add_volumetric_fog()", "frame_camera('3/4_hero')"], params={"target": {"type": "str", "default": "all"}}, description="Hero look") | list_macros()
```
Invoke: `box(1, 1, 1, name="item") | obsidian_stage(target="item") | render("out.png")`.
