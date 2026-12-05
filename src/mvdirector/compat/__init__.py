# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Deprecated compatibility shims for model-specific behavior from mvdirector 1.0-1.2.

The rest of ``mvdirector`` is model-agnostic. Everything that still knows a model family by name
lives in :mod:`mvdirector.compat.legacy` (plus the legacy starter templates it lists) so older
projects, configs, and integrations keep working unchanged through 1.x. All of it is scheduled for
removal in 2.0.
"""
