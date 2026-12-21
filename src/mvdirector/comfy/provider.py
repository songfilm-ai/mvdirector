# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Where a ComfyUI client comes from.

The engine delegates ComfyUI client acquisition to a `ComfyEndpointProvider`, which yields a
leased client and releases it when the stage is done. The default `StaticComfyProvider` reads
`comfy.base_url` from the project config; callers can supply a custom implementation.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from mvdirector.comfy.client import ComfyClient

if TYPE_CHECKING:
    from mvdirector.project import Project


@runtime_checkable
class ComfyEndpointProvider(Protocol):
    def lease(self, project: Project) -> AbstractContextManager[ComfyClient]:
        """Return a context manager yielding a ready client; exiting it releases the endpoint."""


@runtime_checkable
class ProfileAwareComfyProvider(ComfyEndpointProvider, Protocol):
    def lease_for_profile(
        self,
        project: Project,
        *,
        profile_id: str,
        vram_class: str,
    ) -> AbstractContextManager[ComfyClient]:
        """Lease a ComfyClient compatible with ``profile_id`` and ``vram_class``."""


@runtime_checkable
class ShotAwareComfyProvider(ComfyEndpointProvider, Protocol):
    def lease_for_shot(
        self,
        project: Project,
        *,
        shot_id: str,
        profile_id: str | None = None,
        vram_class: str = "",
        asset_kind: str = "",
    ) -> AbstractContextManager[ComfyClient]:
        """Lease a ComfyClient routed specifically for ``shot_id`` and optional profile metadata."""


class StaticComfyProvider:
    """Use the endpoint named in the project's `comfy` config. This is the CLI behavior."""

    def lease(self, project: Project) -> AbstractContextManager[ComfyClient]:
        return ComfyClient(project.config.comfy, upload_subfolder=project.comfy_subfolder)
