# Solvendo take-home: record matching and claim verification

See [REVIEW.md](REVIEW.md) for the full analysis, results and design decisions.

## Problem A: company record matching
Pure Python 3 standard library, no installs.

```
# put register_a.csv, register_b.csv, sample_key.csv in problem_a/data/
cd problem_a
python3 match.py data matches.csv --cv 5
```

- `normalize.py`: name, legal-form, date, city and address normalisation
- `features.py`: blocking and pair features
- `match.py`: prefilter, logistic regression trained on the sample key, CV threshold, output
- `matches.csv`: final output (no header)
- `cv_errors.tsv`: held-out false positives / negatives

5-fold CV on the sample key: P 0.988, R 0.936, F1 0.961.

## Problem B: claim verification
- `problem_b/build_answers.py`: verdicts, confidences, sources and reasoning
- `problem_b/answers.json`: generated output

The input data files are not included in this repository.
