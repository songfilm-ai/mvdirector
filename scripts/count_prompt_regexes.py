# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Canonical AST regex counter for prompt-layer modules.

Counts ``re.compile(...)`` definitions and direct ``re.<op>(...)`` calls across the
prompt-compilation, planning, resolution, rendering, and linting modules. Supports
optional ``--extra-root`` + ``--extra-module`` flags so downstream repos can track a
combined metric with the same canonical script.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

_RE_CALL_FUNCS = frozenset(
    {"search", "match", "sub", "subn", "findall", "finditer", "split", "fullmatch"}
)

DEFAULT_MVD_PROMPT_MODULES: tuple[str, ...] = (
    "src/mvdirector/planning/prompts.py",
    "src/mvdirector/planning/planner.py",
    "src/mvdirector/planning/prompt_intent.py",
    "src/mvdirector/planning/prompt_audit.py",
    "src/mvdirector/planning/resolver.py",
    "src/mvdirector/planning/renderer.py",
    "src/mvdirector/planning/glitch_guard.py",
    "src/mvdirector/planning/age.py",
    "src/mvdirector/planning/wardrobe.py",
    "src/mvdirector/planning/world_state.py",
    "src/mvdirector/planning/multicut.py",
    "src/mvdirector/planning/coverage.py",
    "src/mvdirector/retry.py",
)


@dataclass(frozen=True)
class ModuleRegexCount:
    """AST regex counts for one Python source file."""

    path: str
    exists: bool
    compiled: int
    inline_calls: int

    @property
    def total(self) -> int:
        return self.compiled + self.inline_calls


def count_file_regexes(path: Path, *, display_path: str | None = None) -> ModuleRegexCount:
    """Count ``re.compile`` and inline ``re.*`` calls in a single Python file."""
    label = display_path or str(path)
    if not path.is_file():
        return ModuleRegexCount(path=label, exists=False, compiled=0, inline_calls=0)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    compiled = 0
    inline_calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "re"
        ):
            if func.attr == "compile":
                compiled += 1
            elif func.attr in _RE_CALL_FUNCS:
                inline_calls += 1
    return ModuleRegexCount(
        path=label,
        exists=True,
        compiled=compiled,
        inline_calls=inline_calls,
    )


def collect_counts(
    repo_root: Path,
    modules: tuple[str, ...] = DEFAULT_MVD_PROMPT_MODULES,
    *,
    extra_roots: list[tuple[Path, list[str]]] | None = None,
) -> dict[str, object]:
    """Collect canonical regex counts across repo prompt-layer modules."""
    entries: list[ModuleRegexCount] = [
        count_file_regexes(repo_root / rel, display_path=rel) for rel in modules
    ]
    for root, rels in extra_roots or []:
        prefix = root.name
        for rel in rels:
            entries.append(count_file_regexes(root / rel, display_path=f"{prefix}/{rel}"))

    total_compiled = sum(e.compiled for e in entries)
    total_inline = sum(e.inline_calls for e in entries)
    return {
        "total": total_compiled + total_inline,
        "compiled": total_compiled,
        "inline_calls": total_inline,
        "modules": [{**asdict(e), "total": e.total} for e in entries if e.exists],
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root containing prompt-layer modules.",
    )
    parser.add_argument(
        "--extra-root",
        type=Path,
        default=None,
        help="Optional downstream repository root to include.",
    )
    parser.add_argument(
        "--extra-module",
        action="append",
        default=[],
        help="Relative module path under --extra-root (repeatable).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument(
        "--max-total",
        type=int,
        default=None,
        help="Exit non-zero if total regex count exceeds this ceiling.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    extra = (
        [(args.extra_root, list(args.extra_module))]
        if args.extra_root and args.extra_module
        else []
    )
    report = collect_counts(args.root, extra_roots=extra)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Prompt-layer regexes: {report['total']} total "
            f"({report['compiled']} compiled, {report['inline_calls']} inline)"
        )
        for mod in report["modules"]:  # type: ignore[union-attr]
            print(
                f"  {mod['total']:4d} "
                f"(compile={mod['compiled']:3d}, inline={mod['inline_calls']:2d}) "
                f"{mod['path']}"
            )
    if args.max_total is not None and int(report["total"]) > args.max_total:  # type: ignore[arg-type]
        print(
            f"FAIL: total regex count {report['total']} exceeds ceiling {args.max_total}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
