# ML-Linter
Static linter for ML notebooks and scripts that catches silent bugs like data leakage, test-set tuning and missing seeds before they corrupt your results.


## pre-commit

```yaml
repos:
  - repo: https://github.com/lokmen-abid/ML-Linter
    rev: v0.2.0
    hooks:
      - id: ml-linter
        args: [--lang, fr]   # optionnel
``` 
