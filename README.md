# Linear regression from scratch

[![CI](https://github.com/Deepu2k/linear-regression-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/Deepu2k/linear-regression-from-scratch/actions/workflows/ci.yml)

I wanted to understand linear regression properly, not just call `.fit()`. So I wrote it twice
with nothing but NumPy, once with the normal equation and once with gradient descent, and used it
to predict something everyone has an opinion about: **New York taxi fares**.

The data is 6,427 real trips from March 2019. The model learned:

> **fare ≈ $2.42 + $2.13 per mile + $0.28 per minute**

That's close to the real 2019 meter ($2.50 to start, $2.50 a mile, 50 cents a minute in slow
traffic). On trips it hadn't seen, it's off by 67 cents on a typical ride, and 58 cents once a simple rule
handles JFK's flat fare.

The interesting part is where it goes wrong. What the loss curve and the residuals told me is in
**[RESULTS.md](RESULTS.md)**.

![Predicted vs actual](outputs/plots/predicted_vs_actual.png)

## Running it

You need Python 3.10 or newer.

```bash
pip install -e ".[dev]"
python -m linreg
```

It downloads the trips (and checks it's the exact file I used), fits everything, and writes to
`outputs/`:

- `results.json`: coefficients, test scores, and the comparison with scikit-learn
- `worst_errors.md`: the ten biggest misses, each with a likely reason
- `plots/`: the loss curve, mini-batch comparison, predicted vs actual, residuals, and the learning curve

The notebook [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) goes through the same
steps with the output showing.

Tests (38, about three seconds):

```bash
pytest
```

## What's in the code

The model itself is in [`src/linreg/model.py`](src/linreg/model.py), under 150 lines with comments:

- **Normal equation:** solves `(XᵀX) θ = Xᵀy` with `np.linalg.solve`, which is faster and more
  accurate than inverting `XᵀX`. If a feature never changes, that matrix can't be solved, so it
  falls back to least squares.
- **Gradient descent:** starts at zero and keeps stepping downhill on the mean squared error, on
  standardized features, until the loss stops improving or blows up.
- **Mini-batch and stochastic gradient descent:** the same idea, but stepping after every small
  batch of trips (or every single trip), with an optional shrinking learning rate.
- **The learning-rate limit:** computed from the data (1 / largest eigenvalue of `XᵀX / n`), which
  predicts exactly where gradient descent starts to diverge.
- **Back to real units:** coefficients learned on standardized features are converted back to
  dollars per mile and per minute.

How I checked it:

| Check | Result |
| --- | --- |
| Normal equation vs scikit-learn | same coefficients to 13 decimal places |
| Gradient descent vs scikit-learn | coefficients within 0.00001, predictions within $0.0002 |
| Gradient vs finite differences | matches (test) |
| Known coefficients on synthetic data | recovered by both methods (test) |
| Learning rate just above / below the limit | diverges / converges (test) |

scikit-learn is only a development dependency, used to check my answer, never to fit the model.

## What I found

| | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Trained on every trip, tested on every trip | $3.99 | $0.96 | 0.869 |
| Trained without broken records, tested on real rides | $1.47 | $0.67 | 0.981 |
| Same, plus the JFK flat-fare rule | $1.12 | $0.58 | 0.989 |

1. **The worst errors were broken records.** $52 and $80 fares for zero miles in under a minute.
   77 trips (1.2%) look like that, and they caused most of the error.
2. **The model drifts on long trips.** Residuals lean negative past 15 miles, which points at JFK's
   $52 flat fare.
3. **A JFK yes/no column doesn't fix it.** A flat fare replaces the meter instead of adding to it,
   and a straight line can't say "ignore distance here".
4. **A rule does.** All 110 JFK–Manhattan trips cost exactly $52, so those get $52 and everything
   else gets the line. RMSE drops from $1.47 to $1.12, and the long-trip lean mostly goes away.
5. **Small batches get there faster.** After one pass over the data, mini-batch gradient descent
   (32 trips per step) is within 2 cents of the exact answer; full batch needs about 330 passes.
6. **More data wouldn't help much.** The learning curve shows training and test error meeting at
   around 50–100 trips. After that, the line has learned all three numbers can hold.

The details, with charts, are in [RESULTS.md](RESULTS.md).

## Layout

```
src/linreg/
  data.py      loading the trips, features, train/test split
  model.py     normal equation, gradient descent, standardizing
  metrics.py   RMSE, MAE, R²
  errors.py    the worst misses and their likely reasons
  rules.py     the JFK flat-fare rule applied on top of the line
  learning.py  the learning curve
  compare.py   checking against scikit-learn
  plots.py     the charts
  __main__.py  python -m linreg
notebooks/     the walkthrough (built by scripts/build_notebook.py)
tests/         tests for each piece, plus a full run on synthetic trips
outputs/       results, worst errors and charts from the latest run
```

## Data

NYC Taxi & Limousine Commission trip records, March 2019, using the 6,433-trip sample in
[seaborn-data](https://github.com/mwaskom/seaborn-data). Six trips that ended the moment they
started are removed; everything else is kept. Details in [data/README.md](data/README.md).
