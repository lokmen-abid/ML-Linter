---
title: "ML-Linter: catch data leakage in scikit-learn code"
description: >-
  ML-Linter is a static linter that detects data leakage in scikit-learn notebooks
  and scripts: scalers, encoders, feature selection or SMOTE fitted before
  train_test_split, and hyperparameters tuned on the test set.
---

# ML-Linter: catch data leakage in scikit-learn code

**ML-Linter** reads your Python scripts and Jupyter notebooks and flags the silent bugs
that make a machine learning score look better than it is: **data leakage** between the
training and test sets, tuning on the test set, and missing random seeds.

The code runs, no warning is raised, and the score looks plausible. That is why these bugs
survive code review. A static analysis of 100,000 public notebooks found data leakage in
nearly 30% of them ([Yang et al., ASE 2022](https://arxiv.org/abs/2209.03345)).

```bash
pip install ml-linter
ml-linter notebook.ipynb
```

```text
notebook.ipynb:cell 3:1:7 ML001 [severity: high, confidence: high]
  TargetEncoder is fitted on df with fit() (cell 3, line 1) before train_test_split (cell 4, line 1).
  The target of test rows leaks into the features: the score can be heavily inflated.
  Fix: split first, then fit on the training set only, or use a Pipeline.
```

## Why ML-Linter

- **Static**: it parses your code with Python's `ast` module and never runs it. No data, no GPU,
  no scikit-learn installation needed.
- **Zero dependencies**, under a second per notebook.
- **Follows your data**: it knows that `X_s` comes from `X`, across statements and notebook cells,
  so it can tell a scaler fitted on `X_train` from one fitted on the full data.
- **Precise**: every finding has a severity and a confidence. When it is not sure, it stays quiet.
- **Fits your workflow**: exit code 1 for CI, a pre-commit hook, JSON output, `# noqa`,
  messages in English or French.

## Rules

| Rule | Bug | Severity |
|---|---|---|
| [ML001](rules/ml001.md) | Preprocessing (scaler, imputer, target encoder, `fillna(mean)`) fitted before the split | high / medium |
| [ML002](rules/ml002.md) | Model or transformer fitted on the test set (`scaler.fit_transform(X_test)`) | high |
| [ML003](rules/ml003.md) | Cross-validation on already preprocessed data, without a `Pipeline` | high / medium |
| [ML004](rules/ml004.md) | Missing `random_state` on a split, a search or a resampler | low |
| [ML005](rules/ml005.md) | Feature selection (`SelectKBest`, `df.corr()`) before the split | high |
| [ML006](rules/ml006.md) | Model evaluated only on its training data | medium |
| [ML007](rules/ml007.md) | Text vectorizer (`TfidfVectorizer`, Keras `Tokenizer`) fitted before the split | medium |
| [ML008](rules/ml008.md) | Oversampling (SMOTE, `resample`) before the split or cross-validation | high |
| [ML009](rules/ml009.md) | Hyperparameters chosen on the test set | medium |



## How much does it matter?

Measured on random data, where the honest score is 0.5:

| Bug | Leaky score | Honest score |
|---|---|---|
| Feature selection before the split (ML005) | 0.80 accuracy | 0.53 |
| Target encoder fitted before the split (ML001) | 0.76 AUC | 0.50 |
| Feature selection before cross-validation (ML003) | 0.75 accuracy | 0.48 |
| Random forest scored on its training data (ML006) | 1.00 accuracy | 0.48 |
| Best k chosen on the test set (ML009) | 0.58 accuracy | 0.52 |

The full write-up, with the code of every experiment, is in the
[experiments script](https://github.com/lokmen-abid/ML-Linter/blob/main/experiments/experiments_article.py).

## Contributing

False positives and missed bugs are the most useful reports you can send:
[open an issue](https://github.com/lokmen-abid/ML-Linter/issues).