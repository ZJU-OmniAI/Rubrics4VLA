<!-- Modified for Rubrics4VLA; derived from RLinf. See UPSTREAM.md. -->
# Contributing to Rubrics4VLA

Open issues and pull requests at https://github.com/qiu-66/rubrics4vla-test. Explain the observed problem, expected behavior, and relevant validation. Never include API credentials, private datasets or machine-specific experiment logs.

Preserve original author/license notices. Document modifications to inherited files, and update `scripts/release/provenance/files.json` with `python scripts/release/provenance.py` before a source export. The archived RLinf contribution guide is in `docs/upstream/CONTRIBUTING.md` for historical attribution; its maintainer/CI procedures do not apply to this repository.

Run relevant tests. The paper contract runner is `python scripts/release/test_contract.py`; environment-adapter checks require their dependencies and `--with-env-adapters`. Real VLM calls require explicit credentials and opt-in, and must not run as part of routine offline testing. Follow the existing Python style and Ruff settings, and retain regression coverage when changing reward, evolution or trajectory handling.

The source release does not include RLinf's private-runner workflows or CODEOWNERS routing. No automatic GPU CI coverage is implied. Record GPU/live-provider validation separately when it is performed.

By contributing, follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and the applicable [LICENSE](../../LICENSE) and [third-party notices](../../UPSTREAM.md#notices).
