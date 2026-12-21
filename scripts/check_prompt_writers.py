# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""AST CI gate enforcing the single-writer ``ShotSpec`` contract.

Fails when production code:
1. Directly assigns to legacy mirrored fields (``*.still_prompt = ...``,
   ``*.motion_prompt = ...``, ``*.framing = ...``) outside ``update_shot_spec`` or
   explicitly allowlisted deserialization/migration code.
2. Calls ``*.model_copy(update={...})`` updating ``still_prompt``, ``motion_prompt``, or
   ``framing`` without also updating ``spec`` in the same call.
3. Concatenates text onto a post-render prompt variable in ``generation/runner.py``
   (e.g. ``prompt += ...`` or ``prompt = f"{prompt} ..."``).
4. Omits an explicit ``kind=...`` keyword argument on ``resolve_shot_intent`` or
   ``compile_shot_for_qc`` calls in ``generation/runner.py``, ``qc/video.py``, or
   motion/end-frame helpers in ``planning/prompts.py`` (preventing silent omission of
   ``video.retry_override`` / ``video.prompt_override``).
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

MIRRORED_FIELDS: frozenset[str] = frozenset({"still_prompt", "motion_prompt", "framing"})
EXPLICIT_KIND_CALLEES: frozenset[str] = frozenset({"resolve_shot_intent", "compile_shot_for_qc"})
VIDEO_PROMPTS_HELPERS: frozenset[str] = frozenset(
    {
        "resolve_motion_intent",
        "compose_motion_clauses",
        "compose_motion_prompt_with_intent",
        "compose_motion_prompt",
        "compose_end_frame_prompt",
        "compile_shot_prompts",
    }
)

# Narrow allowlist of (relative_path_suffix, enclosing_function_name) where direct writes are
# intentionally part of the single-writer helper or DTO alias normalization.
DEFAULT_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("models.py", "update_shot_spec"),
        ("planning/planner.py", "_sync_scene_action_aliases"),
        ("planning/mix_planner.py", "_make_shot"),
    }
)


def _dict_keys(node: ast.AST) -> set[str]:
    if not isinstance(node, ast.Dict):
        return set()
    keys: set[str] = set()
    for k in node.keys:
        if isinstance(k, ast.Constant) and isinstance(k.value, str):
            keys.add(k.value)
    return keys


def _fstring_references_var(node: ast.AST, var_name: str) -> bool:
    if not isinstance(node, ast.JoinedStr):
        return False
    for val in node.values:
        if isinstance(val, ast.FormattedValue):
            for sub in ast.walk(val.value):
                if isinstance(sub, ast.Name) and sub.id == var_name:
                    return True
    return False


def _binop_references_var(node: ast.AST, var_name: str) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return False
    return any(isinstance(sub, ast.Name) and sub.id == var_name for sub in ast.walk(node))


class _PromptWriterVisitor(ast.NodeVisitor):
    def __init__(
        self,
        rel_path: str,
        *,
        allowlist: frozenset[tuple[str, str]],
        check_runner_concat: bool,
    ) -> None:
        self.rel_path = rel_path
        self.allowlist = allowlist
        self.check_runner_concat = check_runner_concat
        self._fn_stack: list[str] = []
        self.violations: list[tuple[str, int, str]] = []

    def _is_allowed(self) -> bool:
        if not self._fn_stack:
            return False
        cur_fn = self._fn_stack[-1]
        return any(self.rel_path.endswith(suffix) and cur_fn == fn for suffix, fn in self.allowlist)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._fn_stack.append(node.name)
        self.generic_visit(node)
        self._fn_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._fn_stack.append(node.name)
        self.generic_visit(node)
        self._fn_stack.pop()

    @staticmethod
    def _iter_assign_targets(target: ast.AST) -> list[ast.AST]:
        if isinstance(target, (ast.Tuple, ast.List)):
            out: list[ast.AST] = []
            for elt in target.elts:
                out.extend(_PromptWriterVisitor._iter_assign_targets(elt))
            return out
        if isinstance(target, ast.Starred):
            return _PromptWriterVisitor._iter_assign_targets(target.value)
        return [target]

    def _check_target_value(self, target: ast.AST, value: ast.AST | None, lineno: int) -> None:
        if isinstance(target, ast.Attribute) and target.attr in MIRRORED_FIELDS:
            self.violations.append(
                (
                    self.rel_path,
                    lineno,
                    f"direct assignment to '.{target.attr}' (use update_shot_spec instead)",
                )
            )
        if (
            self.check_runner_concat
            and value is not None
            and isinstance(target, ast.Name)
            and target.id in ("prompt", "still_prompt", "motion_prompt")
            and (
                _fstring_references_var(value, target.id) or _binop_references_var(value, target.id)
            )
        ):
            self.violations.append(
                (
                    self.rel_path,
                    lineno,
                    f"post-render string concatenation onto '{target.id}' in runner.py",
                )
            )

    def visit_Assign(self, node: ast.Assign) -> None:
        if not self._is_allowed():
            for raw_target in node.targets:
                for target in self._iter_assign_targets(raw_target):
                    self._check_target_value(target, node.value, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None and not self._is_allowed():
            for target in self._iter_assign_targets(node.target):
                self._check_target_value(target, node.value, node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if not self._is_allowed():
            if isinstance(node.target, ast.Attribute) and node.target.attr in MIRRORED_FIELDS:
                self.violations.append(
                    (
                        self.rel_path,
                        node.lineno,
                        f"direct augmented assignment to '.{node.target.attr}' "
                        "(use update_shot_spec instead)",
                    )
                )
            if (
                self.check_runner_concat
                and isinstance(node.target, ast.Name)
                and node.target.id in ("prompt", "still_prompt", "motion_prompt")
                and isinstance(node.op, ast.Add)
            ):
                self.violations.append(
                    (
                        self.rel_path,
                        node.lineno,
                        f"post-render '+=' concatenation onto '{node.target.id}' in runner.py",
                    )
                )
        self.generic_visit(node)

    @staticmethod
    def _is_spec_receiver(target: ast.AST) -> bool:
        if isinstance(target, ast.Attribute) and target.attr == "spec":
            return True
        return isinstance(target, ast.Name) and (target.id == "spec" or target.id.endswith("_spec"))

    @staticmethod
    def _callee_name(func: ast.AST) -> str | None:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
        return None

    def _requires_explicit_kind(self) -> bool:
        if self.rel_path.endswith(("generation/runner.py", "qc/video.py", "retry.py")):
            return True
        if self.rel_path.endswith("planning/prompts.py") and self._fn_stack:
            return any(fn in VIDEO_PROMPTS_HELPERS for fn in self._fn_stack)
        return False

    def visit_Call(self, node: ast.Call) -> None:
        if (
            not self._is_allowed()
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "model_copy"
            and not self._is_spec_receiver(node.func.value)
        ):
            for kw in node.keywords:
                if kw.arg == "update":
                    keys = _dict_keys(kw.value)
                    touched = keys & MIRRORED_FIELDS
                    if touched and "spec" not in keys:
                        self.violations.append(
                            (
                                self.rel_path,
                                node.lineno,
                                f"model_copy(update=...) touches {sorted(touched)} without 'spec'",
                            )
                        )
        callee = self._callee_name(node.func)
        if callee in EXPLICIT_KIND_CALLEES and self._requires_explicit_kind():
            has_kind_kw = any(kw.arg == "kind" for kw in node.keywords)
            if not has_kind_kw:
                self.violations.append(
                    (
                        self.rel_path,
                        node.lineno,
                        f"{callee}() in {self.rel_path} must pass explicit 'kind=' keyword",
                    )
                )
        self.generic_visit(node)


def scan_tree(
    repo_root: Path,
    targets: list[str] | None = None,
    *,
    allowlist: frozenset[tuple[str, str]] = DEFAULT_ALLOWLIST,
) -> tuple[int, list[tuple[str, int, str]]]:
    """Scan Python source files under ``targets`` and return ``(file_count, violations)``."""
    resolved_targets = targets or ["src/mvdirector"]
    files: list[Path] = []
    for rel in resolved_targets:
        candidate = (repo_root / rel).resolve()
        if candidate.is_file() and candidate.suffix == ".py":
            files.append(candidate)
        elif candidate.is_dir():
            files.extend(sorted(candidate.rglob("*.py")))

    violations: list[tuple[str, int, str]] = []
    for path in files:
        try:
            rel_path = path.relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel_path = path.as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel_path)
        visitor = _PromptWriterVisitor(
            rel_path,
            allowlist=allowlist,
            check_runner_concat=rel_path.endswith("generation/runner.py"),
        )
        visitor.visit(tree)
        violations.extend(visitor.violations)
    return len(files), violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Optional relative directories or files to scan (defaults to src/mvdirector).",
    )
    args = parser.parse_args(argv)
    count, violations = scan_tree(args.root, list(args.paths) if args.paths else None)
    if violations:
        for rel, lineno, msg in violations:
            print(f"FAIL: {rel}:{lineno}: {msg}", file=sys.stderr)
        return 1
    print(f"OK: checked {count} Python source file(s); zero illegal prompt-writer mutations found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
