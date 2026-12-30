# NullMesh Agent Guide

Headless Z-up CAD + PBR engine (200-fn stdlib, 20 lazy packs, 231 cmds). Use `nullmesh` CLI or 6 MCP tools (`eval`, `inspect`, `snapshot`, `export`, `list_macros`, `save_macro`). Output is JSON; failures roll back state.

## Rules
- **Pipes**: `cmd(args) | cmd(args)`. Literal args only (nested shapes inside `group`, `cut`, `union`, `intersect`, `boolean_*`, `swap_asset`, `scatter_on_surface`).
- **Targets**: set `name="part"`; target `"part"`, group prefix `"grp"`, or `"all"`. Drop target inside nested shapes.
- **Units**: `m` default; `units("mm")`/`"cm"` before geometry. `.glb` = m Y-up; `.stl` = always mm Z-up.
- **Lookdev**: `apply_material`, `add_emission`, `add_studio_light` (`dramatic_rim`, `soft_studio`, `three_point`, `top_spot`), `add_volumetric_fog`, `add_ground`, `frame_camera` (`3/4_hero`, `front`, `side`, `top`, `iso`), `set_focal_length`. `snapshot()` = 4-view CPU check; `render(out, mode="realtime", res=1080)` = headless `wgpu`.
- **Assertions**: CLI `--assert k=v` (repeatable/comma) or MCP `assertions`: `watertight=true`, `max_size_m=0.5`, `min_wall_mm=1.2`, `no_collisions=true`. Run before `export`/`compress_glb`/`export_usd`/`export_fbx`; failure skips writing and exits 1.
- **Macros**: `save_macro(name, pipeline, params, description)` saves `$NULLMESH_HOME/macros/<name>.yaml` (`str|int|float|bool|vec3`, literal `{param}` substitution). `list_macros()` lists them. Macros expand flatly into saved scenes.
- **CLI**: `nullmesh --scene bot --assert watertight=true "pipeline"`

## 5 Examples

1. **Named parts, cut, semantic placement, snapshot & GLB**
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

5. **Save & list a YAML lookdev macro**
```nullmesh
save_macro("obsidian_stage", ["apply_material({target}, 'matte_obsidian')", "add_studio_light('dramatic_rim')", "add_volumetric_fog()", "frame_camera('3/4_hero')"], params={"target": {"type": "str", "default": "all"}}, description="Hero look") | list_macros()
```
Invoke later: `box(1, 1, 1, name="item") | obsidian_stage(target="item") | render("out.png")`.
