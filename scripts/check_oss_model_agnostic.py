# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""CI gate enforcing the model-agnostic OSS boundary on prompt-feedback modules.

Rejects commercial LLM/cloud provider names and generation model names in OSS
core prompt-feedback, telemetry, lint, repair, and verification files.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

VENDOR_AND_MODEL_RE = re.compile(
    r"\b(?:"
    r"anthropic|openai|claude|chatgpt|gemini|replicate|fal\.ai|runpod|"
    r"ltx|wan\d|wan[_-]|qwen[_-]?image|qwen_edit|qwen_t2i|flux\d|klein|"
    r"minimax|seedance|infinite_?talk|longcat|krea\d?|z-?image|hunyuan|"
    r"lightx2v|magi2|kling|skyreels|multitalk|seedream|nano[_ -]?banana"
    r")\b",
    re.IGNORECASE,
)

DEFAULT_TARGET_PATHS: tuple[str, ...] = (
    "src/mvdirector/planning/telemetry.py",
    "src/mvdirector/planning/prompt_lint.py",
    "src/mvdirector/planning/prompt_repair.py",
    "src/mvdirector/bench/prompt_lint.py",
    "scripts/verify_prompt_candidate.py",
    "tests/test_prompt_feedback_loop.py",
)


def scan_paths(repo_root: Path, rel_paths: list[str]) -> list[tuple[str, int, str]]:
    """Return ``(rel_path, line_number, matched_token)`` for any vendor/model violation.

    A missing target is reported as a violation so a renamed or deleted file can never make
    the gate pass vacuously.
    """
    violations: list[tuple[str, int, str]] = []
    for rel in rel_paths:
        path = repo_root / rel
        if not path.is_file():
            violations.append((rel, 0, "<missing file>"))
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            for match in VENDOR_AND_MODEL_RE.finditer(line):
                violations.append((rel, lineno, match.group(0)))
    return violations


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
        help="Optional relative file paths to check (defaults to prompt-feedback OSS targets).",
    )
    args = parser.parse_args(argv)
    targets = list(args.paths) if args.paths else list(DEFAULT_TARGET_PATHS)
    violations = scan_paths(args.root, targets)
    if violations:
        for rel, lineno, token in violations:
            detail = (
                "target file is missing"
                if lineno == 0
                else f"forbidden vendor/model token {token!r}"
            )
            print(f"FAIL: OSS boundary violation in {rel}:{lineno}: {detail}", file=sys.stderr)
        return 1
    print(f"OK: checked {len(targets)} OSS file(s); zero vendor/model references found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
