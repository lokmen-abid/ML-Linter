# ml-linter
[![tests](https://github.com/lokmen-abid/ML-Linter/actions/workflows/tests.yml/badge.svg)](https://github.com/lokmen-abid/ML-Linter/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/ml-linter)](https://pypi.org/project/ml-linter/)
[![Python](https://img.shields.io/pypi/pyversions/ml-linter)](https://pypi.org/project/ml-linter/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/lokmen-abid/ML-Linter/blob/main/LICENSE)


📖 Documentation: https://lokmen-abid.github.io/ML-Linter/
📝 Article: [Five silent bugs that inflate your ML scores](https://lokmenabid.medium.com/five-silent-bugs-that-inflate-your-ml-scores-9fa9b334942f)

**Catch the silent bugs that make your ML results look better than they are.**

Data leakage, test-set tuning, missing seeds… these bugs don't crash your notebook.
They just give you a score you can't trust. `ml-linter` reads your `.py` and `.ipynb`
files and flags them **before** they reach a report, a Kaggle submission or production.

```python
scaler = StandardScaler().fit(X)          # fitted on ALL the data
X_train, X_test = train_test_split(X)     # split happens too late → leakage
```

> ⚠️ Early stage: 9 rules available (preprocessing, feature selection, text vectorizers and resampling before the split,
cross-validation without a pipeline, fitting or tuning on the test set, evaluating on the training data, missing seeds). Feedback and stars welcome!

## Install

```bash
pip install ml-linter
```

Python 3.10+. **Zero dependencies**: no need to install scikit-learn, pandas or Jupyter.

## Usage

```bash
ml-linter notebook.ipynb
ml-linter src/ notebooks/          # whole folders
ml-linter . --format json          # machine-readable output
ml-linter . --lang fr              # messages in French
```

Example output:

```
analysis.ipynb:cell 4:1:7 ML001 [severity: high, confidence: high]
  TargetEncoder is fitted on df with fit() (cell 4, line 1) before train_test_split (cell 6, line 2).
  The target of test rows leaks into the features: the score can be heavily inflated.
  Fix: split first, then fit on the training set only, or use a Pipeline.

1 problem(s) found.

```

Exit code is `1` when problems are found, `0` otherwise, ready for CI.

## Rules

| Code  | Problem                                           | Status  |
|-------|---------------------------------------------------|---------|
| ML001 | Preprocessing fitted before train_test_split (data leakage) | ✅       |
| ML002 | Model or transformer fitted on the test set       | ✅       |
| ML003 | Cross-validation on already preprocessed data     | ✅       |
| ML004 | Random split or search without `random_state`     | ✅       |
| ML005 | Feature selection before the split                | ✅       |
| ML006 | Model evaluated on its training data              | ✅  |
| ML007 | Text vectorizer fitted before the split           | ✅       |
| ML008 | Oversampling (SMOTE…) before the split            | ✅       |
| ML009 | Hyperparameters tuned on the test score           | ✅       |

Every rule is backed by a reproducible experiment showing how much the bug inflates the score
([experiments/experiments_article.py](experiments/experiments_article.py)). 
Full rule pages: [documentation](https://lokmen-abid.github.io/ML-Linter/).


## Options

| Option | Effect |
|--------|--------|
| `--select ML004,ML001` | Run only these rules |
| `--ignore ML004` | Skip these rules |
| `--show-low` | Also show low-confidence findings |
| `--format text\|json` | Output format |
| `--lang en\|fr` | Message language (default: English) |

## Silence a finding

```python
X_tr, X_te = train_test_split(X)  # noqa: ML004
```

`# noqa` alone silences every rule on that line.

## pre-commit

```yaml
repos:
  - repo: https://github.com/lokmen-abid/ML-Linter
    rev: v0.5.0
    hooks:
      - id: ml-linter
```

## Safe by design

`ml-linter` only **parses** your code with Python's `ast` module.
It never runs, imports or evaluates the files it checks.

## Contributing

Ideas for new rules, false positives, or notebooks where the linter got it wrong:
please [open an issue](https://github.com/lokmen-abid/ml-linter/issues).

📖 Documentation :
📝 Article: [Five silent bugs that inflate your ML scores] https://lokmenabid.medium.com/five-silent-bugs-that-inflate-your-ml-scores-9fa9b334942f

## License

MIT
