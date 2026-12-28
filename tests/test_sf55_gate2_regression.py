# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Gate 2 regression tests for SF-55 video_params_hook numeric-vs-bool guard."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from mvdirector.comfy.workflow import Binding, OutputSpec, WorkflowBindings, WorkflowTemplate
from mvdirector.config import ProjectConfig
from mvdirector.generation.runner import RunBudget, ShotRunner
from mvdirector.models import Attempt, RetryStrategy
from mvdirector.qc.factory import QualityGates
from mvdirector.retry import RetryPolicy
from tests.test_sf55_expressive_singing import _PassGate, _setup_video_project, _StubComfy


def test_video_params_hook_rejects_bool_for_numeric_template_params(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Boolean values from video_params_hook must not silently slip into numeric params."""
    proj, manifest, shot, dst = _setup_video_project(tmp_path, monkeypatch)
    comfy = _StubComfy()

    bindings = WorkflowBindings(
        workflow="lipsync.api.json",
        inputs={
            "positive_prompt": [Binding(node="1", field="text")],
            "negative_prompt": [Binding(node="2", field="text")],
            "seed": [Binding(node="3", field="seed")],
            "image": [Binding(node="4", field="image")],
            "width": [Binding(node="5", field="width")],
            "height": [Binding(node="5", field="height")],
            "num_frames": [Binding(node="6", field="num_frames")],
            "duration": [Binding(node="7", field="duration")],
            "fps": [Binding(node="8", field="fps")],
            "audio": [Binding(node="9", field="audio")],
            "schedule_mix_steps": [Binding(node="20", field="schedule_mix_steps")],
            "schedule_mix_alpha": [Binding(node="20", field="schedule_mix_alpha")],
            "debug_toggle": [Binding(node="20", field="debug_toggle")],
        },
        defaults={
            "schedule_mix_steps": 4,
            "schedule_mix_alpha": 1.0,
            "debug_toggle": False,
        },
        output=OutputSpec(node="6", extensions=[".mp4"]),
    )
    graph: dict[str, Any] = {
        "1": {"inputs": {"text": ""}},
        "2": {"inputs": {"text": ""}},
        "3": {"inputs": {"seed": 0}},
        "4": {"inputs": {"image": ""}},
        "5": {"inputs": {"width": 1280, "height": 704}},
        "6": {"inputs": {"num_frames": 97}},
        "7": {"inputs": {"duration": 4.0}},
        "8": {"inputs": {"fps": 24}},
        "9": {"inputs": {"audio": ""}},
        "20": {
            "inputs": {
                "schedule_mix_steps": 4,
                "schedule_mix_alpha": 1.0,
                "debug_toggle": False,
            }
        },
    }
    tpl = WorkflowTemplate("lipsync", bindings, graph)
    gates = QualityGates(image=_PassGate(), video=_PassGate(), face_analyzer=None)  # type: ignore[arg-type]

    runner = ShotRunner(
        proj,
        manifest,
        comfy,  # type: ignore[arg-type]
        gates,
        RetryPolicy(ProjectConfig().retry, ProjectConfig().seed, None),
        {"lipsync": tpl},
        RunBudget(10),
        video_params_hook=lambda _s, _t, _p: {
            "schedule_mix_steps": True,
            "schedule_mix_alpha": False,
            "debug_toggle": True,
        },
    )
    attempt = Attempt(number=1, strategy=RetryStrategy.INITIAL, seed=42, prompt="motion p")
    with caplog.at_level(logging.WARNING):
        runner._generate_video(shot, attempt, dst, prop_refs=[], client=comfy, profile=None)  # type: ignore[arg-type]

    assert len(comfy.graphs) == 1
    node20 = comfy.graphs[0]["20"]["inputs"]
    # Boolean toggle must still be accepted, while numeric params must keep their numeric defaults.
    assert node20["debug_toggle"] is True
    assert node20["schedule_mix_steps"] == 4
    assert type(node20["schedule_mix_steps"]) is int
    assert node20["schedule_mix_alpha"] == 1.0
    assert type(node20["schedule_mix_alpha"]) is float
