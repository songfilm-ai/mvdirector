# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Regression tests for CI test sharding, optional-ML isolation, and ComfyClient sleep hooks."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
from types import SimpleNamespace

import pytest

from mvdirector.comfy.client import ComfyClient
from mvdirector.config import ComfyConfig
from tests import conftest as test_conftest


class _FakeHook:
    def __init__(self) -> None:
        self.deselected: list[object] = []

    def pytest_deselected(self, items: list[object]) -> None:
        self.deselected.extend(items)


def _fake_config() -> SimpleNamespace:
    return SimpleNamespace(hook=_FakeHook())


def test_shard_collection_partitions_deterministically_and_completely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    all_items = [f"item_{i}" for i in range(10)]
    seen: list[str] = []
    for shard in ("1/3", " 2/3 ", "3/3"):
        monkeypatch.setenv("MVD_TEST_SHARD", shard)
        items = list(all_items)
        cfg = _fake_config()
        test_conftest.pytest_collection_modifyitems(cfg, items)  # type: ignore[arg-type]
        assert len(items) + len(cfg.hook.deselected) == len(all_items)
        seen.extend(items)
    assert sorted(seen) == sorted(all_items)


@pytest.mark.parametrize(
    "bad_value",
    ["0/3", "4/3", "1/0", "0/0", "-1/3", "1/-3", "abc", "1/2/3", "²/3", "1/²", "/3", "1/"],
)
def test_shard_collection_rejects_malformed_env(
    monkeypatch: pytest.MonkeyPatch, bad_value: str
) -> None:
    monkeypatch.setenv("MVD_TEST_SHARD", bad_value)
    with pytest.raises(pytest.UsageError):
        test_conftest.pytest_collection_modifyitems(_fake_config(), ["a", "b"])  # type: ignore[arg-type]


@pytest.mark.skipif(
    os.environ.get("MVD_TEST_ALLOW_ML") == "1",
    reason="the optional-ML blocker is disabled by MVD_TEST_ALLOW_ML=1",
)
def test_optional_ml_blocker_blocks_real_imports_but_allows_sys_modules_stubs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real optional ML packages are blocked and hidden from find_spec.
    assert importlib.util.find_spec("mosqito") is None
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("mosqito")

    # Explicit sys.modules stubs take precedence over the blocker.
    fake = types.ModuleType("mosqito")
    fake.sentinel = 42  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mosqito", fake)
    assert importlib.import_module("mosqito").sentinel == 42

    # Meta path registration is idempotent (no duplicate blockers).
    blockers = [f for f in sys.meta_path if type(f).__name__ == "_OptionalMLBlocker"]
    assert len(blockers) == 1


def test_comfy_client_default_sleep_respects_time_sleep_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[float] = []
    monkeypatch.setattr("time.sleep", calls.append)
    client = ComfyClient(ComfyConfig(base_url="http://127.0.0.1:8188"))
    client._sleep(0.25)
    assert calls == [0.25]

    explicit: list[float] = []
    client_custom = ComfyClient(
        ComfyConfig(base_url="http://127.0.0.1:8188"), sleep=explicit.append
    )
    client_custom._sleep(0.5)
    assert explicit == [0.5]
    assert calls == [0.25]
