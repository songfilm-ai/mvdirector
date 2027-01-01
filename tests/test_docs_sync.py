# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Guardrails ensuring repository documentation stays synchronized with code."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import tomllib

from mvdirector.comfy.provider import ShotAwareComfyProvider
from mvdirector.comfy.workflow import WorkflowBindings
from mvdirector.config import ProjectConfig
from mvdirector.mcp.jobs import JobManager
from mvdirector.mcp.tools import WorkspaceGuard, build_tool_registry
from mvdirector.models import MANIFEST_SCHEMA_VERSION
from mvdirector.plugins import ALLOWED_GROUPS

ROOT = Path(__file__).parent.parent

DOC_FILES: tuple[str, ...] = (
    "README.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "CLA.md",
    "TRADEMARK.md",
    "mvdirector_engineering_guide.md",
    "docs/architecture.md",
    "docs/library.md",
    "docs/local-quickstart.md",
    "docs/mcp.md",
    "docs/pipeline-and-qc.md",
    "docs/setup.md",
    "docs/workflows.md",
    "src/mvdirector/mcp/SKILL.md",
    "src/mvdirector/mcp/BOOTSTRAP.md",
    "src/mvdirector/templates/workflows/README.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
)

_FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
_MCP_TOOL_RE = re.compile(r"`(mvd_[a-z][a-z0-9_]*)`")
_SKILL_MCP_TOOL_RE = re.compile(r"`(mvd_[a-z][a-z0-9_]*)(?:`|\()")


def _github_anchor_slug(heading: str) -> str:
    cleaned = re.sub(r"[`*]", "", heading.strip()).lower()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    return re.sub(r"\s", "-", cleaned)


def _pyproject() -> dict[str, object]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_documentation_relative_links_and_anchors_resolve() -> None:
    anchors: dict[Path, set[str]] = {}
    for rel in DOC_FILES:
        path = (ROOT / rel).resolve()
        text = _FENCED_BLOCK_RE.sub("", path.read_text(encoding="utf-8"))
        anchors[path] = {_github_anchor_slug(m.group(1)) for m in _HEADING_RE.finditer(text)}

    broken: list[str] = []
    for rel in DOC_FILES:
        path = (ROOT / rel).resolve()
        text = _FENCED_BLOCK_RE.sub("", path.read_text(encoding="utf-8"))
        for match in _LINK_RE.finditer(text):
            target = match.group(2).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if target.startswith("#"):
                target_path = path
                frag: str | None = target[1:]
            elif "#" in target:
                rel_part, frag = target.split("#", 1)
                target_path = (path.parent / rel_part).resolve()
            else:
                target_path = (path.parent / target).resolve()
                frag = None
            if not target_path.exists():
                broken.append(f"{rel} -> {target} (missing file)")
            elif frag and target_path in anchors and frag not in anchors[target_path]:
                broken.append(f"{rel} -> {target} (missing anchor #{frag})")
    assert not broken, "Broken documentation links:\n" + "\n".join(broken)


def test_docs_reflect_current_package_version_and_supported_major() -> None:
    project_meta = _pyproject()["project"]
    assert isinstance(project_meta, dict)
    version = str(project_meta["version"])
    major = version.split(".", 1)[0]

    for rel in ("README.md", "docs/local-quickstart.md", "docs/setup.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert f"v{version}" in text, f"{rel} does not mention current release v{version}"

    guide_text = (ROOT / "mvdirector_engineering_guide.md").read_text(encoding="utf-8")
    assert f"Version {major}." in guide_text
    assert "`v1.0.0` is the **first stable release**" not in guide_text

    security_text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"| `{major}.x` | Yes |" in security_text
    assert f"| `< {major}.0.0` | No |" in security_text


def test_all_mcp_tools_are_documented() -> None:
    registry = build_tool_registry(guard=WorkspaceGuard(), jobs=JobManager())
    registered = set(registry)
    mcp_doc = (ROOT / "docs/mcp.md").read_text(encoding="utf-8")
    skill_doc = (ROOT / "src/mvdirector/mcp/SKILL.md").read_text(encoding="utf-8")

    documented_in_mcp = set(_MCP_TOOL_RE.findall(mcp_doc))
    documented_in_skill = set(_SKILL_MCP_TOOL_RE.findall(skill_doc))
    missing_mcp = sorted(registered - documented_in_mcp)
    extra_mcp = sorted(documented_in_mcp - registered)
    missing_skill = sorted(registered - documented_in_skill)
    extra_skill = sorted(documented_in_skill - registered)

    assert not missing_mcp, f"MCP tools missing from docs/mcp.md: {missing_mcp}"
    assert not extra_mcp, f"Unknown MCP tools listed in docs/mcp.md: {extra_mcp}"
    assert not missing_skill, f"MCP tools missing from src/mvdirector/mcp/SKILL.md: {missing_skill}"
    assert not extra_skill, f"Unknown MCP tools in src/mvdirector/mcp/SKILL.md: {extra_skill}"

    async_section = mcp_doc.split("## Async Background Jobs", 1)[1].split("## Tool Reference", 1)[0]
    default_async = sorted(
        name
        for name, spec in registry.items()
        if spec.input_schema.get("properties", {}).get("background", {}).get("default") is True
    )
    missing_async = [name for name in default_async if f"`{name}`" not in async_section]
    assert not missing_async, f"Default-async tools missing from Async section: {missing_async}"


def test_all_plugin_entry_point_groups_and_builtin_hooks_are_documented() -> None:
    arch_doc = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    lib_doc = (ROOT / "docs/library.md").read_text(encoding="utf-8")
    for group in sorted(ALLOWED_GROUPS):
        assert f"`{group}`" in arch_doc, f"{group} missing from docs/architecture.md"
        assert f"`{group}`" in lib_doc, f"{group} missing from docs/library.md"

    project_meta = _pyproject()["project"]
    assert isinstance(project_meta, dict)
    entry_points = project_meta.get("entry-points", {})
    assert isinstance(entry_points, dict)
    post_hooks = entry_points.get("mvdirector.post_assemble", {})
    assert isinstance(post_hooks, dict)
    for hook_name in sorted(post_hooks):
        assert f"`{hook_name}`" in arch_doc
        assert f"`{hook_name}`" in lib_doc


def test_workflows_docs_match_slot_priority_schema() -> None:
    annotation = WorkflowBindings.model_fields["slot_priority"].annotation
    assert annotation is not None
    allowed = tuple(annotation.__args__)
    workflows_doc = (ROOT / "docs/workflows.md").read_text(encoding="utf-8")
    template_readme = (ROOT / "src/mvdirector/templates/workflows/README.md").read_text(
        encoding="utf-8"
    )
    for literal_val in allowed:
        assert f'"{literal_val}"' in workflows_doc
        assert f'"{literal_val}"' in template_readme
    assert "ordered list of reference parameter names" not in workflows_doc
    assert "`lora_strength`" in workflows_doc
    assert "`lora_strength`" in template_readme


def test_architecture_source_map_lists_all_package_modules() -> None:
    arch_doc = (ROOT / "docs/architecture.md").read_text(encoding="utf-8")
    source_map = arch_doc.split("## 4. Source Code Map", 1)[1].split("## 5.", 1)[0]
    block_match = re.search(r"```text\n(.*?)```", source_map, re.DOTALL)
    assert block_match is not None, "Section 4 source map code block missing"

    sections: dict[str, list[str]] = {"": []}
    current_dir = ""
    for line in block_match.group(1).splitlines():
        if line.startswith("src/mvdirector/"):
            continue
        dir_match = re.match(r"^  ([a-z0-9_]+)/\s+(.*)$", line)
        if dir_match:
            current_dir = dir_match.group(1)
            sections.setdefault(current_dir, []).append(dir_match.group(2))
        elif line.startswith("  ") and not line.startswith("   "):
            current_dir = ""
            sections[""].append(line.strip())
        else:
            sections.setdefault(current_dir, []).append(line.strip())

    section_text = {key: " ".join(lines) for key, lines in sections.items()}
    src_root = ROOT / "src" / "mvdirector"
    missing: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        if py_file.name in ("__init__.py", "__main__.py"):
            continue
        rel = py_file.relative_to(src_root)
        parent = "" if len(rel.parts) == 1 else rel.parts[0]
        haystack = section_text.get(parent, "")
        token_re = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(py_file.name)}(?![A-Za-z0-9_])")
        if not token_re.search(haystack):
            missing.append(str(rel))
    assert not missing, f"Source modules missing from docs/architecture.md Section 4: {missing}"


def test_engineering_guide_key_defaults_match_code() -> None:
    cfg = ProjectConfig()
    guide_text = (ROOT / "mvdirector_engineering_guide.md").read_text(encoding="utf-8")
    assert f"MANIFEST_SCHEMA_VERSION = {MANIFEST_SCHEMA_VERSION}" in guide_text
    assert f"`{cfg.video.min_clip_seconds} s`" in guide_text
    assert f"`{cfg.planning.lipsync_widest_framing.value}`" in guide_text
    assert f"`{cfg.qc.video.lipsync_max_lag_seconds} s`" in guide_text
    assert re.search(
        rf"`vision_spec`[^\n]*\|\s*`{re.escape(str(cfg.qc.weights['vision_spec']))}`\s*\|",
        guide_text,
    ), "vision_spec default weight row in mvdirector_engineering_guide.md drifted from config"
    assert "`color_exposure_drift`" in guide_text
    assert "`color_drift`" not in guide_text
    assert "`manifest.json` is version 1" not in guide_text
    assert "CAMERA_PLACEMENT_NOTE" not in guide_text

    security_text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    template_yaml = (ROOT / "src/mvdirector/templates/project.yaml").read_text(encoding="utf-8")
    for field in (
        "comfy.base_url",
        "comfy.headers",
        "comfy.api_key_comfy_org",
        "comfy.output_dir",
        "llm.base_url",
        "qc.syncnet_model_path",
    ):
        assert field in security_text, f"{field} missing from SECURITY.md"
        assert field in template_yaml, f"{field} missing from templates/project.yaml"


def test_setup_docs_match_llm_max_retries_and_dev_extra() -> None:
    cfg = ProjectConfig()
    assert cfg.llm.max_retries is None
    setup_doc = (ROOT / "docs/setup.md").read_text(encoding="utf-8")
    assert "max_retries: null" in setup_doc
    assert "max_retries: 3" not in setup_doc

    project_meta = _pyproject()["project"]
    assert isinstance(project_meta, dict)
    optional_deps = project_meta.get("optional-dependencies", {})
    assert isinstance(optional_deps, dict)
    dev_deps = optional_deps.get("dev", [])
    assert isinstance(dev_deps, list)
    dev_has_pip_audit = any("pip-audit" in str(dep) for dep in dev_deps)
    dev_row_match = re.search(r"^\|\s*`dev`\s*\|[^\n]+$", setup_doc, re.MULTILINE)
    assert dev_row_match is not None, "dev extra row missing from docs/setup.md"
    assert ("pip-audit" in dev_row_match.group(0)) is dev_has_pip_audit


def test_library_doc_matches_shot_aware_comfy_provider_signature() -> None:
    sig = inspect.signature(ShotAwareComfyProvider.lease_for_shot)
    shot_id_param = sig.parameters["shot_id"]
    assert shot_id_param.kind is inspect.Parameter.KEYWORD_ONLY

    lib_doc = (ROOT / "docs/library.md").read_text(encoding="utf-8")
    assert "lease_for_shot(project, *, shot_id" in lib_doc
    assert "lease_for_shot(project, shot" not in lib_doc


def test_local_quickstart_cloud_setup_examples_pass_llm_provider() -> None:
    quickstart_doc = (ROOT / "docs/local-quickstart.md").read_text(encoding="utf-8")
    joined = re.sub(r"\\\n\s*", " ", quickstart_doc)

    assert "## Track B: Cloud Mode" in joined
    track_b = joined.split("## Track B: Cloud Mode", 1)[1].split("## Step 3:", 1)[0]
    check_only_cmds = re.findall(r"mvd setup[^\n]*--check-only[^\n]*", track_b)
    assert check_only_cmds, "Expected Cloud Mode mvd setup --check-only example in Track B"
    for cmd in check_only_cmds:
        assert "--llm-provider" in cmd, f"Cloud Mode --check-only missing --llm-provider: {cmd}"

    cloud_non_interactive = re.search(
        r"# Cloud Mode[^\n]*\n(mvd setup[^\n]*--non-interactive[^\n]*)", joined
    )
    assert cloud_non_interactive is not None, "Expected Cloud Mode --non-interactive example"
    assert "--llm-provider" in cloud_non_interactive.group(1)


def test_qc_and_workflow_docs_avoid_nonexistent_config_keys() -> None:
    cfg = ProjectConfig()
    assert hasattr(cfg.qc.video, "motion_jitter_enabled")
    assert not hasattr(cfg.qc.video, "motion_jitter_hard")
    pipeline_doc = (ROOT / "docs/pipeline-and-qc.md").read_text(encoding="utf-8")
    assert "motion_jitter_hard" not in pipeline_doc
    assert "qc.video.motion_jitter_enabled" in pipeline_doc

    template_readme = (ROOT / "src/mvdirector/templates/workflows/README.md").read_text(
        encoding="utf-8"
    )
    assert "(`ordinal`)" not in template_readme
