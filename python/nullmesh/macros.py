"""YAML-only macro registry stored under `nullmesh_home() / "macros" / "<name>.yaml"`.

Uses `yaml.safe_load` exclusively with strict schema validation and safe `{param}`
literal substitution. Zero `eval`, `exec`, or `str.format`.
"""

from __future__ import annotations

import ast
import inspect
import io
import keyword
import math
import os
import re
import tempfile
import tokenize
from pathlib import Path

import yaml

from .registry import COMMANDS, PACKS, NullMeshError

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
PLACEHOLDER_RE = re.compile(r"\{([^{}]*)\}|\{|\}")
ALLOWED_TOP_KEYS = {"version", "name", "description", "params", "pipeline"}
ALLOWED_PARAM_KEYS = {"type", "default", "min", "max"}
ALLOWED_PARAM_TYPES = {"str", "int", "float", "bool", "vec3"}
MAX_EXPANSION_DEPTH = 8
MAX_EXPANDED_STAGES = 1024


def macros_dir() -> Path:
    from .dsl import nullmesh_home

    return nullmesh_home() / "macros"


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_param_value(param_name: str, spec: dict, value, macro_name: str = ""):
    prefix = f"macro '{macro_name}' param '{param_name}'" if macro_name else f"param '{param_name}'"
    ptype = spec["type"]
    if ptype == "bool":
        if not isinstance(value, bool):
            raise NullMeshError(f"{prefix} must be bool, got {value!r}")
        return value
    if ptype == "int":
        if not isinstance(value, int) or isinstance(value, bool):
            raise NullMeshError(f"{prefix} must be int, got {value!r}")
        out = value
    elif ptype == "float":
        if not _is_number(value):
            raise NullMeshError(f"{prefix} must be float, got {value!r}")
        out = float(value)
    elif ptype == "str":
        if not isinstance(value, str):
            raise NullMeshError(f"{prefix} must be str, got {value!r}")
        return value
    elif ptype == "vec3":
        if (
            not isinstance(value, (list, tuple))
            or len(value) != 3
            or any(not _is_number(x) for x in value)
        ):
            raise NullMeshError(f"{prefix} must be a 3-number list/tuple, got {value!r}")
        return tuple(float(x) for x in value)
    else:
        raise NullMeshError(f"{prefix} has unsupported type {ptype!r}")

    if "min" in spec and out < spec["min"]:
        raise NullMeshError(f"{prefix} must be >= {spec['min']}, got {out!r}")
    if "max" in spec and out > spec["max"]:
        raise NullMeshError(f"{prefix} must be <= {spec['max']}, got {out!r}")
    return out


def _validate_name(name, expected_stem: str | None = None) -> str:
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise NullMeshError(
            f"invalid macro name {name!r}: must match ^[A-Za-z][A-Za-z0-9_]{{0,63}}$"
        )
    if keyword.iskeyword(name):
        raise NullMeshError(f"macro name '{name}' cannot be a Python keyword")
    if expected_stem is not None and name != expected_stem:
        raise NullMeshError(
            f"macro name '{name}' does not match filename '{expected_stem}.yaml'"
        )
    if name in PACKS:
        raise NullMeshError(
            f"macro name '{name}' cannot shadow pack command '{name}' (pack '{PACKS[name]}')"
        )
    if name in COMMANDS:
        raise NullMeshError(f"macro name '{name}' cannot shadow core command '{name}'")
    return name


def _split_pipeline_string(pipeline: str) -> list[str]:
    if not pipeline.strip():
        raise NullMeshError("macro pipeline must not be empty")
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    escaped = False

    for ch in pipeline:
        if quote is not None:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                raise NullMeshError("macro pipeline has unmatched closing bracket")
            buf.append(ch)
        elif ch == "|" and depth == 0:
            stage = "".join(buf).strip()
            if not stage:
                raise NullMeshError("macro pipeline contains an empty stage")
            parts.append(stage)
            buf = []
        else:
            buf.append(ch)

    if quote is not None:
        raise NullMeshError("macro pipeline has an unclosed string literal")
    if depth != 0:
        raise NullMeshError("macro pipeline has an unclosed bracket")
    tail = "".join(buf).strip()
    if not tail:
        raise NullMeshError("macro pipeline contains an empty stage")
    parts.append(tail)
    return parts


def _normalize_pipeline(pipeline) -> list[str]:
    if isinstance(pipeline, str):
        return _split_pipeline_string(pipeline)
    if not isinstance(pipeline, list) or not pipeline:
        raise NullMeshError("macro pipeline must be a non-empty list of strings")
    stages: list[str] = []
    for i, item in enumerate(pipeline):
        if not isinstance(item, str) or not item.strip():
            raise NullMeshError(f"macro pipeline stage {i + 1} must be a non-empty string")
        stages.append(item.strip())
    return stages


def _yaml_value(value):
    if isinstance(value, tuple):
        return [_yaml_value(v) for v in value]
    if isinstance(value, list):
        return [_yaml_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _yaml_value(v) for k, v in value.items()}
    return value


def validate_macro(data, expected_stem: str | None = None) -> dict:
    if not isinstance(data, dict):
        raise NullMeshError("macro YAML root must be a mapping")
    extra = set(data) - ALLOWED_TOP_KEYS
    if extra:
        raise NullMeshError(f"unknown macro key(s): {', '.join(sorted(extra))}")
    version = data.get("version")
    if isinstance(version, bool) or version != 1:
        raise NullMeshError(f"macro version must be 1, got {version!r}")

    name = _validate_name(data.get("name"), expected_stem=expected_stem)

    description = data.get("description", "")
    if not isinstance(description, str):
        raise NullMeshError("macro description must be a string")

    raw_params = data.get("params", {})
    if raw_params is None:
        raw_params = {}
    if not isinstance(raw_params, dict):
        raise NullMeshError("macro params must be a mapping")

    params: dict[str, dict] = {}
    for pname, raw_spec in raw_params.items():
        if not isinstance(pname, str) or not NAME_RE.fullmatch(pname) or keyword.iskeyword(pname):
            raise NullMeshError(f"invalid parameter name {pname!r} in macro '{name}'")
        if not isinstance(raw_spec, dict):
            raise NullMeshError(f"macro '{name}' param '{pname}' spec must be a mapping")
        extra_spec = set(raw_spec) - ALLOWED_PARAM_KEYS
        if extra_spec:
            raise NullMeshError(
                f"macro '{name}' param '{pname}' has unknown key(s): {', '.join(sorted(extra_spec))}"
            )
        ptype = raw_spec.get("type")
        if ptype not in ALLOWED_PARAM_TYPES:
            raise NullMeshError(
                f"macro '{name}' param '{pname}' type must be one of "
                f"{sorted(ALLOWED_PARAM_TYPES)}, got {ptype!r}"
            )
        if "default" not in raw_spec:
            raise NullMeshError(f"macro '{name}' param '{pname}' is missing 'default'")

        spec: dict = {"type": ptype}
        if ptype not in ("int", "float") and ("min" in raw_spec or "max" in raw_spec):
            raise NullMeshError(
                f"macro '{name}' param '{pname}' of type '{ptype}' cannot specify min/max"
            )
        for bound_key in ("min", "max"):
            if bound_key in raw_spec:
                bound = raw_spec[bound_key]
                if not _is_number(bound):
                    raise NullMeshError(
                        f"macro '{name}' param '{pname}' {bound_key} must be finite number, got {bound!r}"
                    )
                spec[bound_key] = bound
        if "min" in spec and "max" in spec and spec["min"] > spec["max"]:
            raise NullMeshError(
                f"macro '{name}' param '{pname}' min ({spec['min']}) > max ({spec['max']})"
            )
        spec["default"] = _yaml_value(
            validate_param_value(pname, spec, raw_spec["default"], macro_name=name)
        )
        params[pname] = spec

    pipeline = _normalize_pipeline(data.get("pipeline"))
    return {
        "version": 1,
        "name": name,
        "description": description,
        "params": params,
        "pipeline": pipeline,
    }


def _substitute_stage_tokens(stage: str, name: str, resolved: dict) -> str:
    """Replace `{ident}` placeholders at token boundaries only (never inside string literals)."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(stage).readline))
    except (tokenize.TokenError, IndentationError) as e:
        raise NullMeshError(f"invalid syntax in macro '{name}' pipeline: {e}") from None

    # Build character offsets per 1-based line number for exact slicing.
    lines = stage.splitlines(keepends=True)
    line_offsets = [0]
    for ln in lines:
        line_offsets.append(line_offsets[-1] + len(ln))

    def to_offset(pos: tuple[int, int]) -> int:
        row, col = pos
        if row - 1 < len(line_offsets):
            return line_offsets[row - 1] + col
        return len(stage)

    replacements: list[tuple[int, int, str]] = []
    i = 0
    n = len(tokens)
    dict_brace_depths: list[int] = []
    brace_depth = 0

    while i < n:
        tok = tokens[i]
        if tok.type == tokenize.STRING:
            # Reject `{param}` placed inside quoted strings to prevent quote-breakout injection.
            for m in PLACEHOLDER_RE.finditer(tok.string):
                ident = m.group(1)
                if ident is not None and ident in resolved:
                    raise NullMeshError(
                        f"placeholder '{{{ident}}}' in macro '{name}' cannot appear inside a string literal; pass {{{ident}}} unquoted"
                    )
            i += 1
            continue

        if tok.type == tokenize.OP and tok.string == "{":
            # Case 1: exact `{ident}` placeholder token sequence.
            if (
                i + 2 < n
                and tokens[i + 1].type == tokenize.NAME
                and tokens[i + 2].type == tokenize.OP
                and tokens[i + 2].string == "}"
            ):
                ident = tokens[i + 1].string
                if not NAME_RE.fullmatch(ident):
                    raise NullMeshError(
                        f"invalid placeholder '{{{ident}}}' in macro '{name}'; only simple parameter names are allowed"
                    )
                if ident not in resolved:
                    raise NullMeshError(f"unknown parameter '{ident}' referenced in macro '{name}'")
                replacements.append((to_offset(tok.start), to_offset(tokens[i + 2].end), repr(resolved[ident])))
                i += 3
                continue

            # Case 2: allow genuine dict literals (`{}` or `{k: v, ...}`), reject set/expression braces.
            if i + 1 < n and tokens[i + 1].type == tokenize.OP and tokens[i + 1].string == "}":
                i += 2
                continue
            has_colon_at_depth = False
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                tj = tokens[j]
                if tj.type == tokenize.OP:
                    if tj.string in ("{", "[", "("):
                        depth += 1
                    elif tj.string in ("}", "]", ")"):
                        depth -= 1
                    elif tj.string == ":" and depth == 1:
                        has_colon_at_depth = True
                j += 1
            if depth != 0:
                raise NullMeshError(f"invalid unmatched brace in macro '{name}' pipeline")
            if not has_colon_at_depth:
                raise NullMeshError(
                    f"invalid placeholder in macro '{name}'; only simple parameter names are allowed"
                )
            brace_depth += 1
            dict_brace_depths.append(brace_depth)
            i += 1
            continue

        if tok.type == tokenize.OP and tok.string == "}":
            if dict_brace_depths and dict_brace_depths[-1] == brace_depth:
                dict_brace_depths.pop()
                brace_depth -= 1
                i += 1
                continue
            raise NullMeshError(f"invalid unmatched brace in macro '{name}' pipeline")

        i += 1

    if not replacements:
        return stage
    out_parts: list[str] = []
    cursor = 0
    for start_off, end_off, rep in replacements:
        out_parts.append(stage[cursor:start_off])
        out_parts.append(rep)
        cursor = end_off
    out_parts.append(stage[cursor:])
    return "".join(out_parts)


def substitute_pipeline(macro: dict, values: dict) -> list[str]:
    """Safely replace `{ident}` placeholders with `repr(validated_value)` at token boundaries only."""
    name = macro["name"]
    params = macro["params"]
    resolved = {}
    for pname, spec in params.items():
        raw_val = values[pname] if pname in values else spec["default"]
        resolved[pname] = validate_param_value(pname, spec, raw_val, macro_name=name)

    return [_substitute_stage_tokens(stage, name, resolved) for stage in macro["pipeline"]]


def bind_macro_args(macro: dict, call: ast.Call) -> dict:
    """Bind AST literal arguments from a DSL call against a macro's declared params."""
    name = macro["name"]
    if any(k.arg is None for k in call.keywords):
        raise NullMeshError(f"** is not allowed when calling macro '{name}'")

    sig_params = [
        inspect.Parameter(
            pname,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=spec["default"],
        )
        for pname, spec in macro["params"].items()
    ]
    sig = inspect.Signature(sig_params)
    try:
        bound = sig.bind(*call.args, **{k.arg: k.value for k in call.keywords})
    except TypeError as e:
        usage = f"{name}({', '.join(f'{k}={v!r}' for k, v in ((p, s['default']) for p, s in macro['params'].items()))})"
        raise NullMeshError(f"{e}; usage: {usage}") from None

    values = {}
    for pname, spec in macro["params"].items():
        if pname in bound.arguments:
            node = bound.arguments[pname]
            try:
                raw_val = ast.literal_eval(node)
            except (ValueError, TypeError, SyntaxError):
                raise NullMeshError(
                    f"macro '{name}' argument '{pname}' must be a literal"
                ) from None
        else:
            raw_val = spec["default"]
        values[pname] = validate_param_value(pname, spec, raw_val, macro_name=name)
    return values


def _load_macro_file(path: Path, expected_stem: str | None = None) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise NullMeshError(f"cannot read macro '{path.name}': {e}") from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise NullMeshError(f"invalid YAML in macro '{path.name}': {e}") from None
    return validate_macro(data, expected_stem=expected_stem)


def macro_names() -> list[str]:
    d = macros_dir()
    if not d.is_dir():
        return []
    try:
        return sorted(p.stem for p in d.glob("*.yaml") if NAME_RE.fullmatch(p.stem))
    except OSError:
        return []


def load_macro(name: str) -> dict | None:
    if not NAME_RE.fullmatch(name):
        return None
    path = macros_dir() / f"{name}.yaml"
    if not path.is_file():
        return None
    return _load_macro_file(path, expected_stem=name)


def list_macros_payload() -> dict:
    d = macros_dir()
    if not d.is_dir():
        return {"type": "macros", "macros": [], "errors": []}
    macros = []
    errors = []
    for path in sorted(d.glob("*.yaml")):
        try:
            macros.append(_load_macro_file(path, expected_stem=path.stem))
        except NullMeshError as e:
            errors.append({"file": path.name, "error": str(e)})
    return {"type": "macros", "macros": macros, "errors": errors}


def _validate_expanded_macro(macro: dict, stage_idx: int | None = None) -> None:
    from . import dsl

    defaults = {k: v["default"] for k, v in macro["params"].items()}
    expanded = substitute_pipeline(macro, defaults)
    calls = []
    for s in expanded:
        calls.extend(dsl.parse(s))
    flat = dsl.expand_calls(calls, seen=frozenset({macro["name"]}), stage_override=stage_idx)
    for call, st in flat:
        dsl.check(call, st)
        if call.func.id == "save_macro":
            raise dsl.PipelineError("save_macro() cannot be called inside a macro pipeline", st, "save_macro")


def save_macro(name: str, pipeline, params: dict | None = None, description: str = "") -> dict:
    data = {
        "version": 1,
        "name": name,
        "description": description,
        "params": {} if params is None else params,
        "pipeline": pipeline,
    }
    macro = validate_macro(data)
    _validate_expanded_macro(macro)

    target = macros_dir() / f"{macro['name']}.yaml"
    tmp_path: str | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        dumped = yaml.safe_dump(macro, sort_keys=False, allow_unicode=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=target.parent, suffix=".tmp", delete=False, encoding="utf-8"
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(dumped)
        os.replace(tmp_path, target)
        tmp_path = None
    except (OSError, yaml.YAMLError) as e:
        raise NullMeshError(f"cannot save macro '{macro['name']}': {e}") from None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return {
        "type": "macro_saved",
        "name": macro["name"],
        "path": str(target),
        "macro": macro,
    }
