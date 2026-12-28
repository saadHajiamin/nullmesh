"""6-tool FastMCP stdio server wrapping the NullMesh engine."""

from typing import List, Optional

from fastmcp import FastMCP

from . import assertions as _assertions
from . import macros as _macros
from .dsl import PipelineError, Session, State, load_state, scene_path
from .registry import NullMeshError

mcp = FastMCP("nullmesh")


@mcp.tool(output_schema=None)
def eval(
    pipeline: str,
    scene: Optional[str] = None,
    assertions: Optional[List[str]] = None,
    detach: bool = False,
) -> dict:
    """Run a NullMesh pipe DSL pipeline."""
    return Session(scene).eval(pipeline, assertions=assertions, detach=detach)


@mcp.tool(output_schema=None)
def inspect(
    scene: Optional[str] = None,
    checks: Optional[List[str]] = None,
) -> dict:
    """Return scene stats, step history, and optional spatial checks."""
    try:
        state = load_state(scene_path(scene)) if scene is not None else State()
        out = {"ok": True, "scene": state.stats(), "steps": list(state.steps)}
        if checks:
            parsed = _assertions.parse_assertions(checks)
            results = _assertions.run_assertions(state, parsed)
            out["assertions"] = results
            out["ok"] = all(r["passed"] for r in results)
            if not out["ok"]:
                out["error"] = _assertions.format_failure(results)
        return out
    except (PipelineError, NullMeshError, ValueError, TypeError, OSError) as e:
        return {"ok": False, "error": str(e)}


@mcp.tool(output_schema=None)
def snapshot(
    scene: Optional[str] = None,
    out: str = "check.png",
    res: int = 512,
    mode: str = "snapshot",
) -> dict:
    """Render a scene view and return metadata."""
    if isinstance(res, bool) or not isinstance(res, int):
        return {"ok": False, "error": f"res must be an integer, got {res!r}"}
    if mode == "snapshot":
        pipeline = f"snapshot({out!r}, res={res})"
    else:
        pipeline = f"render({out!r}, mode={mode!r}, res={res})"
    return Session(scene).eval(pipeline)


@mcp.tool(output_schema=None)
def export(
    path: str,
    scene: Optional[str] = None,
    assertions: Optional[List[str]] = None,
) -> dict:
    """Validate assertions and export GLB or STL."""
    return Session(scene).eval(f"export({path!r})", assertions=assertions)


@mcp.tool(output_schema=None)
def list_macros() -> dict:
    """List saved YAML macros and parameters."""
    try:
        return {"ok": True, **_macros.list_macros_payload()}
    except (NullMeshError, OSError) as e:
        return {"ok": False, "error": str(e)}


@mcp.tool(output_schema=None)
def save_macro(
    name: str,
    pipeline: List[str],
    params: Optional[dict] = None,
    description: str = "",
) -> dict:
    """Validate and save a YAML macro."""
    try:
        return {
            "ok": True,
            **_macros.save_macro(name, pipeline, params=params, description=description),
        }
    except (PipelineError, NullMeshError, ValueError, TypeError, OSError) as e:
        return {"ok": False, "error": str(e)}


def main() -> None:
    mcp.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
