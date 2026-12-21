# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Failure behavior of the language-model layer: what counts as unavailable, what is retried, and
when the application stops asking.

These cover the cases a run hits when a model is misconfigured, a server is down, or a local
model cannot read images, which are the cases where the cost of a wrong response is a long wait.
"""

from __future__ import annotations

import logging

import anthropic
import httpx
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from mvdirector.cli import app
from mvdirector.config import LLMConfig, ProjectConfig, load_config
from mvdirector.errors import ConfigError, ImagesNotSupportedError, LLMError, LLMUnavailableError
from mvdirector.llm.check import ping_llm
from mvdirector.models import AssetKind, Manifest
from mvdirector.planning.planner import build_manifest
from mvdirector.qc.common import vision_checks
from mvdirector.qc.vision import MAX_UNAVAILABLE_IN_A_ROW, VisionJudge, VisionVerdict
from tests.test_llm import (
    FakeAnthropic,
    FakeServer,
    a_png_block,
    anthropic_backend,
    ask,
    build,
    error_reply,
    openai_reply,
)
from tests.test_vision import _shot

REQUEST = httpx.Request("POST", "http://x")
IMAGE_ERROR = "this model is missing data required for image input"

# ------------------------------------------------------- the model must be named explicitly


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_other_providers_need_an_explicit_model(provider):
    """The default model name is an Ollama model, which no other provider has."""
    with pytest.raises(
        ValueError, match=f"llm.model must be set when llm.provider is '{provider}'"
    ):
        LLMConfig(provider=provider)
    assert LLMConfig(provider=provider, model="some-model").model == "some-model"


def test_the_default_is_a_local_ollama_model():
    config = LLMConfig()
    assert (config.provider, config.model) == ("ollama", "gemma3:12b")
    assert LLMConfig(provider="ollama").model == "gemma3:12b"


def test_a_yaml_file_that_forgets_the_model_gets_a_clear_message(tmp_path):
    path = tmp_path / "project.yaml"
    path.write_text("title: t\nllm: {provider: gemini}\n")
    with pytest.raises(ConfigError, match="llm.model must be set when llm.provider is 'gemini'"):
        load_config(path)
    path.write_text("title: t\nllm: {provider: gemini, model: some-model}\n")
    assert load_config(path).llm.model == "some-model"


def test_a_config_written_back_to_yaml_still_loads(tmp_path):
    """A full dump names every field, including the model, so it never trips the rule."""
    config = ProjectConfig()
    config.llm.provider = "ollama"
    config.llm.model = "llama"
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    assert load_config(path).llm.provider == "ollama"


# --------------------------------------- image rejection reported as a server error (not retried)


@pytest.mark.parametrize("provider", ["ollama", "openai_compatible", "gemini"])
def test_a_500_that_says_the_model_cannot_read_images_is_recognised_at_once(provider):
    sleeps: list[float] = []
    server = FakeServer(httpx.Response(500, json={"error": IMAGE_ERROR}))
    client = build(server, sleeps, provider=provider)
    with pytest.raises(ImagesNotSupportedError, match="missing data required for image input"):
        ask(client, [a_png_block()])
    assert len(server.requests) == 1 and sleeps == []


def test_other_server_errors_with_images_are_still_retried():
    sleeps: list[float] = []
    server = FakeServer(httpx.Response(500, json={"error": "out of memory"}))
    with pytest.raises(LLMError) as raised:
        ask(build(server, sleeps, provider="ollama"), [a_png_block()])
    assert not isinstance(raised.value, ImagesNotSupportedError)
    assert len(server.requests) == 3 and sleeps == [2.0, 4.0]


def test_a_text_only_request_is_never_blamed_on_images():
    server = FakeServer(error_reply(400, "image buffer was empty"))
    with pytest.raises(LLMError) as raised:
        ask(build(server, provider="openai_compatible"))
    assert not isinstance(raised.value, ImagesNotSupportedError)


# ------------------------------------------------- what counts as "unavailable"


@pytest.mark.parametrize(
    "outcome",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("too slow"),
        error_reply(401, "bad key"),
        error_reply(403, "forbidden"),
        error_reply(404, "model not found"),
    ],
    ids=["unreachable", "timeout", "401", "403", "404"],
)
def test_failures_that_retrying_cannot_fix_are_unavailable(outcome):
    with pytest.raises(LLMUnavailableError):
        ask(build(FakeServer(outcome), provider="openai"))


def test_gemini_reports_a_bad_key_as_a_400_and_it_is_unavailable():
    server = FakeServer(error_reply(400, "API key not valid. Please pass a valid API key."))
    with pytest.raises(LLMUnavailableError, match="credentials"):
        ask(build(server, provider="gemini"))


def test_a_bad_reply_from_a_working_model_is_not_unavailable():
    server = FakeServer(openai_reply("not json at all"))
    with pytest.raises(LLMError) as raised:
        ask(build(server, provider="openai_compatible"))
    assert not isinstance(raised.value, LLMUnavailableError)


def test_rate_limiting_is_not_unavailable():
    server = FakeServer(httpx.Response(429, json={"error": {"message": "slow down"}}))
    with pytest.raises(LLMError, match="rate limiting") as raised:
        ask(build(server, provider="openai"))
    assert not isinstance(raised.value, LLMUnavailableError)


def test_anthropic_errors_map_onto_the_same_taxonomy():
    def status_error(cls, status):
        return cls("nope", response=httpx.Response(status, request=REQUEST), body=None)

    unavailable = [
        anthropic.APIConnectionError(request=REQUEST),
        status_error(anthropic.AuthenticationError, 401),
        status_error(anthropic.PermissionDeniedError, 403),
        status_error(anthropic.NotFoundError, 404),
    ]
    for failure in unavailable:
        with pytest.raises(LLMUnavailableError):
            ask(anthropic_backend(FakeAnthropic(failure)))
    with pytest.raises(LLMError) as raised:
        ask(anthropic_backend(FakeAnthropic(status_error(anthropic.BadRequestError, 400))))
    assert not isinstance(raised.value, LLMUnavailableError)

    from mvdirector.errors import LLMQuotaError

    low_credit = anthropic.BadRequestError(
        "Your credit balance is too low to access the Anthropic API.",
        response=httpx.Response(400, request=REQUEST),
        body=None,
    )
    with pytest.raises(LLMQuotaError):
        ask(anthropic_backend(FakeAnthropic(low_credit)))


def test_run_llm_check_classifies_auth_quota_and_rate_limit_errors():
    from mvdirector.errors import LLMQuotaError
    from mvdirector.llm.check import run_llm_check

    res_auth = run_llm_check(
        ScriptedLLM(LLMUnavailableError("OpenAI rejected the credentials (invalid_api_key).")),
        check_vision=True,
    )
    assert not res_auth.json_ok and res_auth.json_error_kind == "auth"

    res_quota = run_llm_check(
        ScriptedLLM(LLMQuotaError("OpenAI usage or quota limit reached (insufficient_quota).")),
        check_vision=True,
    )
    assert not res_quota.json_ok and res_quota.json_error_kind == "quota"

    res_rate = run_llm_check(
        ScriptedLLM(LLMError("OpenAI is rate limiting requests (slow down).")),
        check_vision=False,
    )
    assert not res_rate.json_ok and res_rate.json_error_kind == "rate_limit"


# ---------------------------------------------------- the judge stops asking when it should


class ScriptedLLM:
    """Plays back outcomes in order: an exception is raised, anything else is the verdict."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def complete_json(self, *, system, content, schema):
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


VERDICT = VisionVerdict(spec_match=0.9, artifact_free=0.9, character_match=0.9)
DOWN = LLMUnavailableError("connection refused")
MANIFEST = Manifest(title="t", duration=4.0, fps=24)


def judge_once(judge):
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    return vision_checks(judge, [image], _shot(), MANIFEST, AssetKind.STILL, 0.3, 0.4)


def test_the_judge_gives_up_after_repeated_unavailability_with_one_warning(caplog):
    llm = ScriptedLLM(DOWN)
    judge = VisionJudge(llm)
    with caplog.at_level(logging.WARNING):
        results = [judge_once(judge) for _ in range(MAX_UNAVAILABLE_IN_A_ROW + 2)]
    assert llm.calls == MAX_UNAVAILABLE_IN_A_ROW  # the later attempts never reached the model
    assert caplog.text.count("Vision checks are off for the rest of this run") == 1
    last = results[-1]
    assert last[0].name == "vision_spec"
    assert last[0].status.value == "failed" and last[0].hard
    assert last[0].metrics.get("vision_unverified") == 1.0
    assert "vision unverified:" in last[0].detail
    assert f"unavailable {MAX_UNAVAILABLE_IN_A_ROW} times in a row" in last[0].detail
    assert "connection refused" in last[0].detail
    assert all(c.status.value == "skipped" for c in last[1:])


def test_transient_503_and_429_retry_with_backoff_and_never_disable_judge(monkeypatch):
    import mvdirector.qc.common as qc_common

    sleeps: list[float] = []
    monkeypatch.setattr(qc_common.time, "sleep", lambda s: sleeps.append(s))

    # Recovers on retry within a single shot evaluation.
    transient_503 = LLMError("Provider returned HTTP 503: high demand, try again later")
    transient_429 = LLMError("Provider is rate limiting requests (HTTP 429). Try again shortly.")
    llm = ScriptedLLM(transient_503, transient_429, VERDICT)
    judge = VisionJudge(llm)
    recovered = judge_once(judge)
    assert llm.calls == 3
    assert len(sleeps) == 2
    assert judge.disabled_reason is None
    assert recovered[0].status.value == "passed"

    # Exhausting transient 503/timeout across many shots fails each shot as unverified
    # without permanently turning Vision QC off for later shots once the service recovers.
    sleeps.clear()
    timeout_err = LLMUnavailableError(
        "The request to https://api.example.com timed out after 60 s."
    )
    outage_outcomes = [transient_503] * 9 + [timeout_err] * 9 + [VERDICT]
    llm2 = ScriptedLLM(*outage_outcomes)
    judge2 = VisionJudge(llm2)
    for _ in range(6):
        failed_batch = judge_once(judge2)
        assert failed_batch[0].status.value == "failed" and failed_batch[0].hard
        assert failed_batch[0].metrics.get("vision_unverified") == 1.0
        assert judge2.disabled_reason is None
    after_recovery = judge_once(judge2)
    assert after_recovery[0].status.value == "passed"
    assert judge2.disabled_reason is None


def test_quota_error_is_not_transient_and_still_trips_breaker(monkeypatch):
    import mvdirector.qc.common as qc_common
    from mvdirector.errors import LLMQuotaError

    sleeps: list[float] = []
    monkeypatch.setattr(qc_common.time, "sleep", lambda s: sleeps.append(s))

    quota_err = LLMQuotaError("Provider quota exceeded (HTTP 429: insufficient_quota)")
    llm = ScriptedLLM(quota_err)
    judge = VisionJudge(llm)
    for _ in range(MAX_UNAVAILABLE_IN_A_ROW + 1):
        res = judge_once(judge)
        assert res[0].status.value == "failed" and res[0].metrics.get("vision_unverified") == 1.0
    assert llm.calls == MAX_UNAVAILABLE_IN_A_ROW
    assert sleeps == []
    assert judge.disabled_reason is not None


def test_vision_unverified_does_not_trigger_repair_rewrite_or_escalation():
    from mvdirector.config import ProfileEscalationRule, RetryConfig
    from mvdirector.models import Attempt, CheckResult, CheckStatus, QCReport, RetryStrategy
    from mvdirector.retry import (
        RetryPolicy,
        classify_model_limit_failure,
        select_escalation_profile,
    )

    unverified_check = CheckResult(
        name="vision_spec",
        status=CheckStatus.FAILED,
        hard=True,
        score=None,
        detail="vision unverified: Provider returned HTTP 503: service unavailable",
        metrics={"vision_unverified": 1.0},
    )
    report = QCReport(passed=False, score=0.9, checks=[unverified_check])
    shot = _shot()
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=42,
            prompt="Medium shot in rain",
            path="stills/s010_01.png",
            profile_id="still",
            qc=report,
        )
    )
    policy = RetryPolicy(RetryConfig(in_place_repair=True), project_seed=1, llm=None)
    assert not policy.can_repair_still(shot.still)
    assert policy._strategy_for(shot.still) is RetryStrategy.NEW_SEED
    assert classify_model_limit_failure(report) is None
    rules = [
        ProfileEscalationRule(
            from_profile="still",
            to_profiles=["fallback_still"],
            on_failed_checks=["vision_spec"],
            min_failures=1,
        )
    ]
    assert (
        select_escalation_profile(
            shot.still,
            rules,
            current_profile_id="still",
            available_profiles={"still", "fallback_still"},
        )
        is None
    )
    from mvdirector.generation.runner import _find_frame1_defect_check

    tricky_unverified = CheckResult(
        name="vision_spec",
        status=CheckStatus.FAILED,
        hard=True,
        score=None,
        detail="vision unverified: upstream proxy reported broken in frame 1",
        metrics={"vision_unverified": 1.0},
    )
    assert _find_frame1_defect_check([tricky_unverified]) is None


def test_vision_unverified_bounds_and_sanitizes_oversized_error_messages(monkeypatch):
    import mvdirector.qc.common as qc_common

    monkeypatch.setattr(qc_common.time, "sleep", lambda _: None)
    huge_html = "HTTP 503\r\n" + ("<html>service overloaded</html>\n" * 500)
    llm = ScriptedLLM(LLMError(huge_html))
    judge = VisionJudge(llm)
    res = judge_once(judge)
    detail = res[0].detail
    assert detail.startswith("vision unverified: ")
    assert "\n" not in detail and "\r" not in detail
    assert len(detail) <= len("vision unverified: ") + qc_common._MAX_VISION_ERROR_DETAIL_CHARS
    assert detail.endswith("...")


def test_bad_replies_never_make_the_judge_give_up():
    llm = ScriptedLLM(LLMError("the reply was not valid JSON"))
    judge = VisionJudge(llm)
    for _ in range(10):
        judge_once(judge)
    assert llm.calls == 10 and judge.disabled_reason is None


def test_a_success_resets_the_count():
    llm = ScriptedLLM(DOWN, DOWN, VERDICT, DOWN, DOWN, DOWN)
    judge = VisionJudge(llm)
    for _ in range(5):
        judge_once(judge)
    assert judge.disabled_reason is None  # two, a success, then two: never three in a row
    judge_once(judge)
    assert judge.disabled_reason is not None


# -------------------------------------------------------------------- the early check


class Answers:
    def __init__(self, ok=True, error=None):
        self.ok, self.error = ok, error

    def complete_json(self, *, system, content, schema):
        if self.error:
            raise self.error
        return schema(ok=self.ok, word="ready")


def test_ping_passes_when_the_model_answers():
    ping_llm(Answers())


def test_ping_fails_when_the_model_answers_wrongly():
    with pytest.raises(LLMError, match="not as instructed"):
        ping_llm(Answers(ok=False))


def test_ping_lets_unavailability_through():
    with pytest.raises(LLMUnavailableError):
        ping_llm(Answers(error=DOWN))


def prepare_generation(project, analysis, enabled):
    config = project.config
    config.llm.enabled, config.llm.provider, config.llm.model = enabled, "ollama", "some-model"
    config.qc.on_missing_dependency = "skip"
    (project.root / "project.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    project.save_manifest(build_manifest(config, analysis, "lyrics", "style", llm=None))


def test_generation_stops_before_any_work_when_the_model_is_unusable(
    project, analysis, monkeypatch
):
    prepare_generation(project, analysis, enabled=True)
    monkeypatch.setattr("mvdirector.api.ping_llm", lambda client: (_ for _ in ()).throw(DOWN))
    result = CliRunner().invoke(app, ["stills", "--skip-preflight", "-p", str(project.root)])
    assert result.exit_code == 1
    assert "The language model is not usable: connection refused" in result.output
    assert "mvd llm-check" in result.output and "llm.enabled: false" in result.output
    assert "ComfyUI" not in result.output  # it never got as far as the GPU server
    assert not project.is_locked


def test_generation_does_not_ping_a_model_that_is_switched_off(project, analysis, monkeypatch):
    prepare_generation(project, analysis, enabled=False)
    pinged = []
    monkeypatch.setattr("mvdirector.api.ping_llm", lambda client: pinged.append(client))

    class StopHere:
        def __init__(self, *args, **kwargs):
            raise LLMError("stop before the GPU server")

    monkeypatch.setattr("mvdirector.comfy.provider.ComfyClient", StopHere)
    result = CliRunner().invoke(app, ["stills", "--skip-preflight", "-p", str(project.root)])
    assert pinged == [] and "stop before the GPU server" in result.output


def test_ping_never_caches_anonymous_clients():
    # Anonymous clients used to be cached by id(); a new client reusing a garbage-collected
    # client's address then skipped its ping. Same object, flipped answer: must re-ping.
    client = Answers()
    ping_llm(client)
    client.ok = False
    with pytest.raises(LLMError, match="not as instructed"):
        ping_llm(client)


def test_unverified_results_flag_a_disabled_judge(monkeypatch):
    import mvdirector.qc.common as qc_common
    from mvdirector.models import QCReport
    from mvdirector.retry import is_vision_unretryable_failure

    monkeypatch.setattr(qc_common.time, "sleep", lambda _: None)
    # A transient outage that outlasts the retries is unverified, but the judge stays on.
    transient = judge_once(VisionJudge(ScriptedLLM(LLMError("HTTP 503 service unavailable"))))
    assert transient[0].metrics.get("vision_unverified") == 1.0
    assert "vision_judge_disabled" not in transient[0].metrics
    assert not is_vision_unretryable_failure(QCReport(passed=False, score=0.5, checks=transient))

    llm = ScriptedLLM(LLMUnavailableError("connection refused"))
    judge = VisionJudge(llm)
    results = [judge_once(judge) for _ in range(MAX_UNAVAILABLE_IN_A_ROW + 1)]
    # The call that trips the breaker and every later call are flagged as unretryable.
    assert "vision_judge_disabled" not in results[0][0].metrics
    for res in results[MAX_UNAVAILABLE_IN_A_ROW - 1 :]:
        assert res[0].metrics.get("vision_judge_disabled") == 1.0
        assert is_vision_unretryable_failure(QCReport(passed=False, score=0.5, checks=res))


def test_unretryable_requires_every_hard_failure_to_be_unverified():
    from mvdirector.models import CheckResult, CheckStatus, QCReport
    from mvdirector.retry import is_vision_unretryable_failure

    unverified = CheckResult(
        name="vision_spec",
        status=CheckStatus.FAILED,
        hard=True,
        detail="vision unverified: off",
        metrics={"vision_unverified": 1.0, "vision_judge_disabled": 1.0},
    )
    blurry = CheckResult(name="sharpness", status=CheckStatus.FAILED, hard=True, detail="blurry")
    assert is_vision_unretryable_failure(QCReport(passed=False, score=0.5, checks=[unverified]))
    # A real, fixable defect still deserves a new attempt.
    assert not is_vision_unretryable_failure(
        QCReport(passed=False, score=0.5, checks=[unverified, blurry])
    )
    assert not is_vision_unretryable_failure(None)


def test_vision_unverified_never_reaches_rewrite_drift_or_bench_tags():
    from mvdirector.bench.dataset import _infer_tags_from_qc
    from mvdirector.config import RetryConfig
    from mvdirector.models import Attempt, CheckResult, CheckStatus, QCReport, RetryStrategy
    from mvdirector.retry import RetryPolicy, is_background_drift_failure

    # Provider error text that would otherwise look like background drift.
    unverified = CheckResult(
        name="vision_spec",
        status=CheckStatus.FAILED,
        hard=True,
        score=None,
        detail="vision unverified: a new pedestrian appears in the background of HTTP 503",
        metrics={"vision_unverified": 1.0},
    )
    real = CheckResult(
        name="vision_artifacts",
        status=CheckStatus.FAILED,
        hard=True,
        score=0.3,
        detail="malformed hand",
    )
    report = QCReport(passed=False, score=0.4, checks=[unverified, real])
    assert not is_background_drift_failure(QCReport(passed=False, score=0.4, checks=[unverified]))

    shot = _shot()
    shot.still.attempts.append(
        Attempt(
            number=1,
            strategy=RetryStrategy.INITIAL,
            seed=1,
            prompt="p",
            path="stills/s010_01.png",
            qc=report,
        )
    )
    seen: list[str] = []

    class _CapturingLLM:
        def complete_json(self, *, system, content, schema):
            seen.append(content[0]["text"] if isinstance(content[0], dict) else str(content[0]))
            return schema(still_scene="rewritten prompt")

    policy = RetryPolicy(RetryConfig(), project_seed=1, llm=_CapturingLLM())  # type: ignore[arg-type]
    action = policy._propose_retry_action(shot, AssetKind.STILL, shot.still)
    assert action.still_scene == "rewritten prompt"
    assert seen and "malformed hand" in seen[0]
    assert "vision unverified" not in seen[0] and "HTTP 503" not in seen[0]

    assert _infer_tags_from_qc(shot, 1) == ["artifact"]
