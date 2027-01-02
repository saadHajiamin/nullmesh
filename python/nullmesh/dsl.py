"""Pipe DSL: `box(2, 2, 1, name="base") | cut("base", cylinder(0.5, 3))`.

A pipeline is valid Python expression syntax, so the stdlib `ast` module does the
parsing. Nothing is ever eval'd: arguments are literals or nested shape pipelines.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import difflib
import inspect
import json
import os
import re
import tempfile
from pathlib import Path

from . import commands  # noqa: F401  (registers the core commands)
from .registry import COMMANDS, Context, NullMeshError, lookup, names


EXPORT_CMDS = frozenset({
    "export",
    "export_usd",
    "export_fbx",
    "compress_glb",
    "export_stl",
    "export_obj",
    "export_to_blender",
    "export_blueprint",
})


def resolve_output_path(path: str, suffixes: tuple[str, ...] | None = None) -> Path:
    """Validate an output path and enforce optional NULLMESH_OUTPUT_ROOT confinement."""
    if not isinstance(path, str) or not path or "\x00" in path:
        raise NullMeshError(f"output path must be a non-empty string without NUL bytes, got {path!r}")
    p = Path(path)
    if suffixes is not None and p.suffix.lower() not in suffixes:
        allowed = " or ".join(suffixes)
        raise NullMeshError(f"output path must end in {allowed}, got {path!r}")
    raw_root = os.environ.get("NULLMESH_OUTPUT_ROOT", "").strip()
    if raw_root:
        root = Path(raw_root).expanduser().resolve()
        resolved = p.expanduser().resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            raise NullMeshError(
                f"output path '{path}' escapes allowed NULLMESH_OUTPUT_ROOT '{root}'"
            ) from None
    return p


@contextlib.contextmanager
def _advisory_lock(lock_path: Path):
    """Cross-platform advisory file lock for scene/job metadata updates."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as fh:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


class PipelineError(NullMeshError):
    def __init__(self, message: str, stage: int | None = None, command: str | None = None):
        super().__init__(message)
        self.stage, self.command = stage, command


# Parsing and execution.

def split(node) -> list:
    """Flatten `a() | b() | c()` into its stages, left to right."""
    stages = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        stages.append(node.right)
        node = node.left
    stages.append(node)
    return stages[::-1]


def is_shape(node) -> bool:
    return isinstance(node, ast.Call) or (
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr))


def parse(pipeline: str) -> list:
    if not pipeline.strip():
        raise PipelineError("pipeline is empty")
    try:
        # Parentheses allow multi-line pipelines with leading "|".
        return split(ast.parse(f"({pipeline}\n)", mode="eval").body)
    except (SyntaxError, ValueError, RecursionError) as e:
        raise PipelineError(f"syntax error: {getattr(e, 'msg', e)}") from None


def check(call, stage, position=None):
    """Validate one call before anything runs. `position` is set inside a shape."""
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
        raise PipelineError("each stage must look like name(args)", stage)
    name = call.func.id

    def fail(message):
        raise PipelineError(message, stage, name)

    try:
        entry = lookup(name)  # imports the pack that owns it, if any
    except ImportError as e:
        fail(f"could not load the pack for '{name}': {e}")
    if entry is None:
        from . import macros

        available = sorted(set(names()) | set(macros.macro_names()))
        close = difflib.get_close_matches(name, available, n=1)
        hint = f"did you mean '{close[0]}'? " if close else ""
        fail(f"unknown command '{name}'; {hint}available: {', '.join(available)}")
    kind, fn, takes = entry
    if position == 0 and kind != "shape":
        fail("a shape must start with a shape command such as box() or group()")
    if position and kind != "modifier":
        fail("inside a shape, only modifiers can follow the first call")
    if any(k.arg is None for k in call.keywords):
        fail("** is not allowed")

    signature = inspect.signature(fn)
    params = list(signature.parameters.values())
    has_pos_target = len(params) > 1 and params[1].name in ("target", "targets")
    implicit = [None] if kind == "modifier" and position is not None and has_pos_target else []
    drop_target = "inside a shape, modifiers apply to the shape itself: drop the target"
    # A leading string is a misplaced target, unless the first real argument is text.
    if (implicit and call.args and isinstance(getattr(call.args[0], "value", None), str)
            and not (len(params) > 2
                     and (isinstance(params[2].default, str) or params[2].name == "material"))):
        if (
            len(params) > 2
            and params[2].default is inspect.Parameter.empty
            and params[2].name in ("on", "reference", "surface", "other")
        ):
            fail(
                f"inside a shape, '{name}()' cannot reference external scene objects "
                f"('{params[2].name}' requires a scene part; apply outside the shape)"
            )
        fail(drop_target)
    try:
        bound = signature.bind(None, *implicit, *call.args,
                               **{k.arg: k.value for k in call.keywords})
    except TypeError as e:
        usage = f"{name}({', '.join(map(str, params[1:]))})"
        if implicit and "target" in str(e):
            fail(drop_target)
        if kind == "modifier" and "'target'" in str(e):
            fail(f'name the target, e.g. {name}("box1", ...) or "all"; usage: {usage}')
        fail(f"{e}; usage: {usage}")
    if position is not None and "name" in bound.arguments:
        fail("name the group, not the shapes inside it")

    def check_shape(node):
        for i, inner in enumerate(split(node)):
            check(inner, stage, i)

    def check_tool(node):
        if is_shape(node):
            check_shape(node)
        elif position is not None or not isinstance(getattr(node, "value", None), str):
            fail("a tool is a shape such as cylinder(1, 5), or the name of a part")

    for param_name, bound_val in bound.arguments.items():
        if param_name == params[0].name:
            continue
        if implicit and param_name == params[1].name and bound_val is None:
            continue
        if takes == "shapes" and param_name == "shapes":
            for arg in bound_val:
                if not is_shape(arg):
                    fail('group() takes shapes, e.g. group(box(1,1,1), name="g")')
                check_shape(arg)
        elif takes == "tools" and param_name == "tools":
            for arg in bound_val:
                check_tool(arg)
        elif takes == "tools" and param_name in ("tool", "shape"):
            check_tool(bound_val)
        else:
            _literal(bound_val, fail)


def _literal(node, fail):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        fail(
            'arguments must be literals (numbers, "quoted strings", booleans '
            "True/False, None, lists, tuples, or dicts); only shape-taking commands "
            "(such as group(), cut(), union(), intersect(), boolean_cut(), "
            "boolean_union(), boolean_intersect(), scatter_on_surface(), and "
            "swap_asset()) take shapes"
        )


def _arguments(ctx, call):
    def value(node):
        return _build(ctx, node) if is_shape(node) else ast.literal_eval(node)

    return [value(a) for a in call.args], {k.arg: value(k.value) for k in call.keywords}


def _build(ctx, node):
    """Evaluate a shape expression into its own scene, in the same units."""
    shape = Context(ctx.units)
    for call in split(node):
        entry = COMMANDS[call.func.id]
        args, kwargs = _arguments(ctx, call)
        params = list(inspect.signature(entry.fn).parameters.values())
        has_pos_target = len(params) > 1 and params[1].name in ("target", "targets")
        prefix = ["all"] if entry.kind == "modifier" and has_pos_target else []
        entry.fn(shape, *prefix, *args, **kwargs)
    return shape.scene


def run(state, call):
    entry = COMMANDS[call.func.id]
    args, kwargs = _arguments(state, call)
    result = entry.fn(state, *args, **kwargs)
    if entry.kind != "state":
        state.steps.append(ast.unparse(call))
    return result


class State(Context):
    """A scene, its unit and the steps that rebuild it."""

    def __init__(self, steps=()):
        self.load(steps)

    def load(self, steps):
        prev_cb = getattr(self, "progress_cb", None)
        super().__init__(progress_cb=prev_cb)
        self.steps = []
        for source in steps:
            (call,) = parse(source)
            check(call, None)
            # Replaying history must never write files.
            if COMMANDS[call.func.id].kind == "state" and call.func.id not in ("units", "rename_object"):
                raise PipelineError(f"saved history contains a non-geometry step: {source}")
            run(self, call)

    def copy(self):
        clone = State()
        clone.scene, clone.units, clone.steps = self.scene.copy(), self.units, list(self.steps)
        clone.motion = copy.deepcopy(self.motion)
        clone.progress_cb = self.progress_cb
        return clone

    def stats(self) -> dict:
        return {"units": self.units, **json.loads(self.scene.analyze())}


# Saved scenes: $NULLMESH_HOME (default ~/.nullmesh)/scenes/<id>.json

def nullmesh_home() -> Path:
    raw = os.environ.get("NULLMESH_HOME")
    return Path(raw) if raw else Path.home() / ".nullmesh"


def scene_path(scene_id: str) -> Path:
    if not isinstance(scene_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", scene_id):
        raise PipelineError("scene id must be 1-64 letters, digits, _ or -")
    return nullmesh_home() / "scenes" / f"{scene_id}.json"


def load_state(path: Path) -> State:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError(f"unsupported version {data['version']}")
        return State(data["steps"])
    except FileNotFoundError:
        return State()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, PipelineError) as e:
        raise PipelineError(f"cannot load saved scene {path}: {e}") from None


def save_steps(path: Path, steps: list):
    """Atomic write, so an interrupted run cannot leave half a file."""
    tmp_path: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
                "w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8") as tmp:
            tmp_path = tmp.name
            json.dump({"version": 1, "steps": steps}, tmp, indent=1)
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError as e:
        raise PipelineError(f"cannot save scene: {e}") from None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def expand_calls(
    calls: list,
    seen: frozenset[str] = frozenset(),
    stage_override: int | None = None,
    _budget: list[int] | None = None,
) -> list[tuple[ast.Call, int]]:
    """Expand YAML macro calls into flat primitive `(call, stage)` pairs."""
    from . import macros
    from .registry import PACKS

    if _budget is None:
        _budget = [macros.MAX_EXPANDED_STAGES]
    out: list[tuple[ast.Call, int]] = []
    for idx, call in enumerate(calls, 1):
        stage = idx if stage_override is None else stage_override
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
            _budget[0] -= 1
            if _budget[0] < 0:
                raise PipelineError(
                    f"macro expansion stage limit exceeded ({macros.MAX_EXPANDED_STAGES})", stage, None
                )
            out.append((call, stage))
            continue
        name = call.func.id
        if seen and name == "save_macro":
            raise PipelineError("save_macro() cannot be called inside a macro pipeline", stage, name)
        if name in COMMANDS or name in PACKS:
            _budget[0] -= 1
            if _budget[0] < 0:
                raise PipelineError(
                    f"macro expansion stage limit exceeded ({macros.MAX_EXPANDED_STAGES})", stage, name
                )
            out.append((call, stage))
            continue
        if name in seen:
            raise PipelineError(f"macro recursion detected: '{name}'", stage, name)
        try:
            macro = macros.load_macro(name)
        except NullMeshError as e:
            raise PipelineError(str(e), stage, name) from None
        if macro is None:
            _budget[0] -= 1
            if _budget[0] < 0:
                raise PipelineError(
                    f"macro expansion stage limit exceeded ({macros.MAX_EXPANDED_STAGES})", stage, name
                )
            out.append((call, stage))
            continue
        if len(seen) >= macros.MAX_EXPANSION_DEPTH:
            raise PipelineError(
                f"macro expansion depth exceeded ({macros.MAX_EXPANSION_DEPTH})", stage, name
            )
        try:
            values = macros.bind_macro_args(macro, call)
            expanded_stages = macros.substitute_pipeline(macro, values)
        except NullMeshError as e:
            raise PipelineError(str(e), stage, name) from None
        sub_calls = []
        for source in expanded_stages:
            try:
                sub_calls.extend(parse(source))
            except PipelineError as e:
                raise PipelineError(
                    f"macro '{name}' expanded to invalid syntax: {e}", stage, name
                ) from None
        out.extend(expand_calls(sub_calls, seen=seen | {name}, stage_override=stage, _budget=_budget))
    return out


class Session:
    """One scene, in memory or, with `scene_id`, saved between processes.

    A failing pipeline or assertion changes nothing in the scene. Pre-export
    assertions abort before `export()` writes a file.
    """

    def __init__(self, scene_id: str | None = None):
        self.scene_id = scene_id
        self.state = State()

    def eval(
        self,
        pipeline: str,
        assertions: list[str] | str | None = None,
        detach: bool = False,
    ) -> dict:
        from . import assertions as _assertions

        outputs = []
        assert_results: list[dict] | None = None
        try:
            parsed_assertions = _assertions.parse_assertions(assertions)
        except NullMeshError as e:
            return {
                "ok": False,
                "error": str(e),
                "stage": "assert",
                "command": None,
                "files_written": [],
                "assertions": [],
            }

        try:
            path = None if self.scene_id is None else scene_path(self.scene_id)
            lock_ctx = (
                _advisory_lock(path.with_suffix(".lock"))
                if path is not None
                else contextlib.nullcontext()
            )
            with lock_ctx:
                work = load_state(path) if path else self.state.copy()
                before = list(work.steps)
                expanded = expand_calls(parse(pipeline))
                for call, stage in expanded:
                    check(call, stage)

                if detach:
                    from . import jobs

                    raw_assertions = (
                        [assertions] if isinstance(assertions, str) else list(assertions)
                        if assertions is not None
                        else None
                    )
                    try:
                        return jobs.submit_job(
                            scene_id=self.scene_id,
                            steps=before,
                            pipeline=pipeline,
                            assertions=raw_assertions,
                            units=work.units,
                            expanded_pipeline=[ast.unparse(call) for call, _ in expanded],
                        )
                    except (NullMeshError, OSError, ValueError, TypeError) as e:
                        raise PipelineError(str(e), None, "detach") from None

                assertions_dirty = bool(parsed_assertions)
                for call, stage in expanded:
                    cmd = call.func.id
                    if cmd in EXPORT_CMDS and parsed_assertions:
                        try:
                            assert_results = _assertions.run_assertions(work, parsed_assertions)
                        except (NullMeshError, ValueError, TypeError, OSError) as e:
                            raise PipelineError(str(e), stage, cmd) from None
                        if not all(r["passed"] for r in assert_results):
                            return {
                                "ok": False,
                                "error": _assertions.format_failure(assert_results),
                                "stage": "assert",
                                "command": cmd,
                                "files_written": [o["path"] for o in outputs if "path" in o],
                                "assertions": assert_results,
                            }
                        assertions_dirty = False
                    try:
                        result = run(work, call)
                    except (
                        PipelineError,
                        NullMeshError,
                        ValueError,
                        TypeError,
                        KeyError,
                        ZeroDivisionError,
                        OverflowError,
                        OSError,
                    ) as e:
                        raise PipelineError(str(e), stage, cmd) from None
                    if result:
                        outputs.append(result)
                    if parsed_assertions and (
                        COMMANDS[cmd].kind != "state"
                        or cmd in ("units", "undo", "reset", "load_checkpoint")
                    ):
                        assertions_dirty = True

                if parsed_assertions and assertions_dirty:
                    try:
                        assert_results = _assertions.run_assertions(work, parsed_assertions)
                    except (NullMeshError, ValueError, TypeError, OSError) as e:
                        raise PipelineError(str(e), None, None) from None
                    if not all(r["passed"] for r in assert_results):
                        return {
                            "ok": False,
                            "error": _assertions.format_failure(assert_results),
                            "stage": "assert",
                            "command": None,
                            "files_written": [o["path"] for o in outputs if "path" in o],
                            "assertions": assert_results,
                        }

                if path and work.steps != before:
                    save_steps(path, work.steps)
        except PipelineError as e:
            return {
                "ok": False,
                "error": str(e),
                "stage": e.stage,
                "command": e.command,
                "files_written": [o["path"] for o in outputs if "path" in o],
            }

        self.state = work
        payload = {"ok": True, "scene": work.stats(), "outputs": outputs}
        if assert_results is not None:
            payload["assertions"] = assert_results
        return payload
