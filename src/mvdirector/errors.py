# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Exception hierarchy. Every error the pipeline raises on purpose derives from MVDError."""

from __future__ import annotations


class MVDError(Exception):
    """Base class for all expected pipeline errors."""


class UnknownIdError(KeyError):
    """A lookup by id (shot, chapter, job) found nothing.

    Subclasses ``KeyError`` so existing ``except KeyError`` handlers keep working, but renders its
    message verbatim: ``str(KeyError("No shot ..."))`` is the *repr* of the message, which surfaced
    to users as ``Error: "No shot with id 's9'"`` with stray quotes and doubled backslashes.
    """

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class ConfigError(MVDError):
    """The project configuration or layout is invalid."""


class MediaToolError(MVDError):
    """ffmpeg or ffprobe is missing or returned an error."""


class ComfyError(MVDError):
    """Base class for ComfyUI errors."""


class ComfyConnectionError(ComfyError):
    """ComfyUI could not be reached. The run should stop; retrying a shot will not help."""


class ComfyJobError(ComfyError):
    """ComfyUI accepted the request but the job failed. Counts as a failed attempt."""


class ComfyTimeoutError(ComfyJobError):
    """ComfyUI job timed out while waiting for completion. Counts as a failed attempt."""

    def __init__(self, timeout_s: float, prompt_id: str) -> None:
        self.prompt_id = prompt_id
        self.timeout_seconds = float(timeout_s)
        super().__init__(f"ComfyUI job timed out after {self.timeout_seconds:g}s")


class ComfyCancelledError(ComfyError):
    """ComfyUI job was cancelled cooperatively. Unwinds without counting as a failed attempt."""


class ComfyResourceError(ComfyError):
    """ComfyUI is reachable but lacks the free GPU memory to start work.

    The run should stop: retrying shots would only use up their attempts without rendering.
    """


class WorkflowBindingError(MVDError):
    """A workflow template and its bindings file do not agree."""


class LLMError(MVDError):
    """The language model call failed or returned unusable output."""


class LLMUnavailableError(LLMError):
    """The model cannot be used at all: unreachable, bad credentials, or no such model.

    Unlike a single bad reply, trying the next request will not help, so callers stop asking.
    """


class LLMQuotaError(LLMUnavailableError):
    """The provider account hit its usage, billing, or quota limit.

    Subclasses ``LLMUnavailableError`` so callers fail fast instead of retrying or hammering an
    exhausted account on every shot.
    """


class ImagesNotSupportedError(LLMError):
    """The configured model or server does not accept image input."""


class DependencyMissing(MVDError):
    """An optional dependency needed for a requested feature is not installed."""


class BudgetExceeded(MVDError):
    """The per-run generation budget is used up."""


class ProjectLocked(MVDError):
    """Another generation run holds the project lock."""
