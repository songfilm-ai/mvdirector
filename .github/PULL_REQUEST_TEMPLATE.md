## Summary

<!-- Describe what this pull request changes and why. -->

## Checklist

- [ ] `pytest`, `ruff check .`, `ruff format --check .`, and `mypy` pass locally.
- [ ] OSS boundary & prompt checks pass (`scripts/check_oss_model_agnostic.py`, `scripts/check_prompt_writers.py`, `scripts/verify_prompt_candidate.py`, `scripts/count_prompt_regexes.py --max-total 327`, `pip-audit`).
- [ ] If `models.py` or `timeline.py` changed, regenerated JSON Schemas with `mvd schema schemas`.
- [ ] Any new `.py` or `docker/*.sh` files include the MPL-2.0 license header.
- [ ] I have read and agree to the [SongFilm Contributor License Agreement](https://github.com/songfilm-ai/mvdirector/blob/main/CLA.md).
