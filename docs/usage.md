---
description: >-
  How to run ML-Linter on Python scripts and Jupyter notebooks: command line options,
  JSON output, noqa comments, pre-commit hook and CI.
---

# Usage

## Install

```bash
pip install ml-linter
```

Python 3.10 or later (tested on 3.10 to 3.13). ML-Linter has no dependencies and never imports your code.

## Run

```bash
ml-linter analysis.py notebook.ipynb   # files
ml-linter src/ notebooks/              # folders (.py and .ipynb, recursively)
```

The exit code is `1` when something is found, `0` otherwise.

| Option | Effect |
|---|---|
| `--format json` | JSON output (fields: `file`, `line`, `column`, `rule`, `severity`, `confidence`, `message`, `why`, `fix`, `cell`) |
| `--select ML001,ML005` | run only these rules |
| `--ignore ML004` | skip these rules |
| `--show-low` | also show low-confidence findings |
| `--lang fr` | messages in French (English by default) |

## Severity and confidence

- **Severity** is the likely impact on your score if the bug is real (high, medium, low).
- **Confidence** is how sure the linter is (high, medium, low). Low-confidence findings are
  hidden unless you pass `--show-low`.

## Silence a finding

Add a comment on the reported line:

```python
X_s = StandardScaler().fit_transform(X)  # noqa: ML001
```

`# noqa` alone silences every rule on that line.

## Pre-commit

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/lokmen-abid/ML-Linter
    rev: v0.3.0
    hooks:
      - id: ml-linter
```

## GitHub Actions

```yaml
- run: pip install ml-linter
- run: ml-linter .
```