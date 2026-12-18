# Review checklist

Checks run locally on 2026-12-18 with Python 3.13.13.

| Check | Result |
|---|---|
| Nine named models, distinct weight hashes and pinned revisions | Pass |
| Reconstruct prompt hashes and verify 117 stored completions | Pass |
| Check 9 × 11 comparison rows and every quoted anchor | Pass |
| Rebuild 108 decisions and compare the exact CSV | Pass |
| Exercise eight replay tests with two independent local databases | Pass |
| Upstream layout check | Pass |
| Upstream public smoke tests | 10 passed |

## Reproduce from the repository root

```sh
cd research/ai_generated_agi_architectures
python3 -B experiment/report.py
python3 -B experiment/replay.py -v
cd ../..
python3 scripts/check_conos_repo_layout.py
python3 -m pytest -q tests/test_public_repo_smoke.py
```

The final two commands follow the minimum checks in [CONTRIBUTING.md](../../CONTRIBUTING.md) at revision `e20d2ff4d5c84d4c11c87218c4ae9a04ab0046ca`. They require the project's test environment. The local run disabled third-party pytest plugin autoload and the disk cache. These checks do not cover the full upstream suite or a live integration.
