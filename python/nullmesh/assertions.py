"""Spatial assertion parser and runner for pre-export `--assert` gates."""

from __future__ import annotations

import json
import math

from .registry import METERS, NullMeshError

VALID_KEYS = ("watertight", "max_size_m", "min_wall_mm", "no_collisions")


def _parse_bool(key: str, raw: str) -> bool:
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise NullMeshError(f"assertion '{key}' expects true or false, got {raw!r}")


def _parse_pos_float(key: str, raw: str) -> float:
    try:
        val = float(raw)
    except ValueError:
        raise NullMeshError(f"assertion '{key}' expects a positive number, got {raw!r}") from None
    if not (math.isfinite(val) and val > 0.0):
        raise NullMeshError(f"assertion '{key}' expects a finite positive number, got {raw!r}")
    return val


def parse_assertions(items: list[str] | str | None) -> list[tuple[str, object]]:
    """Parse repeatable or comma-separated `key=val` spatial assertions."""
    if items is None:
        return []
    raw_items = [items] if isinstance(items, str) else list(items)
    parsed: list[tuple[str, object]] = []
    for entry in raw_items:
        if not isinstance(entry, str):
            raise NullMeshError(f"assertion must be a string 'key=val', got {entry!r}")
        for part in entry.split(","):
            token = part.strip()
            if not token:
                raise NullMeshError(
                    f"empty assertion in {entry!r}; expected one of: {', '.join(VALID_KEYS)}"
                )
            if "=" not in token:
                raise NullMeshError(
                    f"invalid assertion {token!r}; expected key=val ({', '.join(VALID_KEYS)})"
                )
            key, val_str = token.split("=", 1)
            key = key.strip()
            val_str = val_str.strip()
            if key in ("watertight", "no_collisions"):
                parsed.append((key, _parse_bool(key, val_str)))
            elif key in ("max_size_m", "min_wall_mm"):
                parsed.append((key, _parse_pos_float(key, val_str)))
            else:
                raise NullMeshError(
                    f"unknown assertion '{key}'; valid keys: {', '.join(VALID_KEYS)}"
                )
    return parsed


def run_assertions(state, specs: list[tuple[str, object]]) -> list[dict]:
    """Evaluate parsed assertions against the current working `State`."""
    stats = None
    results: list[dict] = []
    meters = METERS[state.units]

    for key, expected in specs:
        if key == "watertight":
            if stats is None:
                stats = state.stats()
            actual = bool(stats["watertight"])
            passed = actual == expected
            detail = (
                "all parts are watertight"
                if actual
                else (
                    "scene is empty"
                    if not stats["parts"]
                    else "scene has non-watertight geometry"
                )
            )
            results.append({
                "check": key,
                "passed": passed,
                "actual": actual,
                "expected": expected,
                "detail": detail,
            })

        elif key == "max_size_m":
            if stats is None:
                stats = state.stats()
            bbox = stats.get("bbox")
            if bbox is None:
                results.append({
                    "check": key,
                    "passed": False,
                    "actual": None,
                    "expected": expected,
                    "detail": "scene is empty; cannot measure max_size_m",
                })
                continue
            actual_m = round(max(bbox["size"]) * meters, 9)
            passed = actual_m <= float(expected) + 1e-9
            detail = f"max bbox dimension is {actual_m} m (limit {expected} m)"
            results.append({
                "check": key,
                "passed": passed,
                "actual": actual_m,
                "expected": expected,
                "detail": detail,
            })

        elif key == "min_wall_mm":
            report = json.loads(state.scene.min_wall_thickness_json())
            raw_min = report.get("min_wall_m")
            if raw_min is None:
                warn_text = "; ".join(report.get("warnings", [])) or "scene has no solid parts"
                results.append({
                    "check": key,
                    "passed": False,
                    "actual": None,
                    "expected": expected,
                    "detail": f"could not measure wall thickness ({warn_text})",
                })
                continue
            actual_mm = float(f"{raw_min * meters * 1000.0:.6g}")
            passed = (raw_min * meters * 1000.0) + 1e-5 >= float(expected)
            part = report.get("part")
            loc = report.get("location")
            detail = f"min wall {actual_mm} mm on '{part}' at {loc} (limit >= {expected} mm)"
            if report.get("warnings"):
                detail += f"; warnings: {'; '.join(report['warnings'])}"
            results.append({
                "check": key,
                "passed": passed,
                "actual": actual_mm,
                "expected": expected,
                "detail": detail,
            })

        elif key == "no_collisions":
            pairs = json.loads(state.scene.check_collisions_json())
            count = len(pairs)
            actual = count == 0
            passed = actual == expected
            if count == 0:
                detail = "no solid part collisions detected"
            else:
                preview = ", ".join(f"{p['a']}<->{p['b']}" for p in pairs[:5])
                suffix = f" (+{count - 5} more)" if count > 5 else ""
                detail = f"{count} colliding pair(s): {preview}{suffix}"
            entry = {
                "check": key,
                "passed": passed,
                "actual": actual,
                "expected": expected,
                "detail": detail,
            }
            if count > 0:
                entry["collisions"] = pairs
            results.append(entry)

    return results


def format_failure(results: list[dict]) -> str:
    failed = [r for r in results if not r["passed"]]
    return "assertion failed: " + "; ".join(f"{r['check']}: {r['detail']}" for r in failed)
