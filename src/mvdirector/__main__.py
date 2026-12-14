# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Allow running the mvdirector CLI via ``python -m mvdirector``."""

from __future__ import annotations

from mvdirector.cli import app

if __name__ == "__main__":
    app()
