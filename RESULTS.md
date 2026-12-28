# What the model is telling me

I fitted a straight-line model to 6,427 NYC taxi trips: fare from distance and trip time. These
are my notes on what came out, and what the loss curve and the residuals say, in plain words.
Numbers come from `python -m linreg` (see `outputs/results.json`).

## The answer

Trained without the broken records (more on those below):

> **fare ≈ $2.42 + $2.13 per mile + $0.28 per minute**

That's close to how the meter actually worked in 2019: $2.50 to start, $2.50 a mile, and 50 cents
a minute when the cab is stuck in slow traffic. The model can't tell "moving" minutes from "stuck"
minutes, so it splits the difference between miles and minutes, but it lands in the right place.

On trips it had never seen, the typical miss is **67 cents**, and 86% of predictions are within a
dollar.

My normal equation gives the same coefficients as scikit-learn to 13 decimal places. Gradient
descent's coefficients are within 0.00001 of that exact answer: it stops once an extra step changes
the loss by less than one part in a trillion.

## The loss curve

![Loss curve](outputs/plots/loss_curve.png)

The loss is the average squared error on the training trips. The chart shows how far it still is
from the best possible value at each step of gradient descent, on a log scale.

What it tells me:

- **It works, and it goes downhill the whole way.** With a learning rate of 0.1 the loss drops at
  every single step and settles after 332 steps. A curve that never goes back up means the steps
  are small enough not to overshoot.
- **The straight part is a good sign.** On a log scale, a straight line means every step closes the
  same fraction of the remaining gap. That's what gradient descent should do on a problem shaped
  like a smooth bowl, which this one is.
- **The kink near the start is the two features fighting.** Distance and trip time are strongly
  related (longer trips take longer), so the first steps quickly fix the overall level, then it
  takes longer to sort out how much credit goes to miles versus minutes.
- **The learning rate decides everything.** 0.01 gets there, but takes 3,040 steps. 0.49 takes only
  68. At 0.58 it falls apart: each step jumps past the bottom of the bowl and lands higher up
  the other side, so the loss explodes. The limit for this data is 0.55, and it isn't a guess: it's
  1 divided by the largest eigenvalue of the feature matrix, and the curves switch from settling
  to exploding right there.
- **Standardizing the features made this possible.** Distance is in single-digit miles and duration
  in tens of minutes. Without rescaling them both to the same range, no single learning rate would
  suit both, and the curve would crawl.

## Full batch, mini-batch, or one trip at a time

![Mini-batch](outputs/plots/minibatch.png)

Ordinary gradient descent looks at all 5,081 training trips before taking a single step. That's
accurate but expensive: on millions of rows, each step would take ages. Mini-batch gradient descent
takes a step after every small batch of trips instead. Each step is a rougher guess at the right
direction, but you get many more of them for the same amount of work. With a batch of one trip it's
called stochastic gradient descent.

I ran all of them for 30 passes over the training trips:

| | steps taken | loss above the best, after 1 pass | after 30 passes | furthest coefficient from the exact answer |
| --- | ---: | ---: | ---: | ---: |
| full batch (all trips per step) | 30 | 160 | 0.24 | $0.39 |
| mini-batch of 32 trips | 4,770 | 0.003 | 0.0008 | $0.02 |
| one trip per step | 152,430 | 0.17 | 0.15 | $0.39 |
| one trip per step, shrinking learning rate | 152,430 | 0.17 | 0.018 | $0.16 |

(For scale, the best possible training loss is 7.05.)

What it tells me:

- **Many small steps beat a few big ones.** After a single pass over the data, mini-batch is already
  practically at the answer: $2.44 + $2.12/mile + $0.285/minute, against the exact $2.42 + $2.13 +
  $0.284. Full batch has taken one step by then, and after 30 passes it's still at $2.04 + $1.91 +
  $0.35. It needs about 330 passes to settle.
- **Small batches never quite stop.** Each step is based on a few trips, so the loss keeps jiggling
  around the bottom instead of landing on it. With 32 trips per step the jiggle is tiny. With one
  trip per step it's big: one weird fare (like the $68 miss in the training data) yanks the line
  every time it comes up.
- **Shrinking the learning rate settles it.** Cutting the step size a little each pass
  (rate ÷ (1 + 0.5 × pass)) lets the one-trip version calm down, ending about 8 times closer to the
  best loss than with a fixed rate.
- **For this dataset, none of this beats the normal equation.** Three coefficients and 5,000 rows
  are solved exactly in a millisecond. Mini-batch gradient descent matters when the data is too big
  to fit in memory, or for models that have no formula to solve directly, like neural networks.
  That's why it's the version most real training uses.

## The residuals

A residual is the actual fare minus the predicted fare. Above zero, the model guessed too low.
Below zero, too high.

![Predicted vs actual](outputs/plots/predicted_vs_actual.png)

**First lesson: the biggest errors were bad data, not a bad model.** Trained on every trip, the
test RMSE was $3.99 but the average miss (MAE) was only 96 cents. When RMSE is four times MAE, a
handful of huge misses are doing most of the damage. Those misses were all records like these:

| fare | predicted | miles | minutes |
| ---: | ---: | ---: | ---: |
| $80.00 | $2.71 | 0.00 | 0.1 |
| $66.00 | $4.45 | 0.81 | 0.1 |
| $52.00 | $2.75 | 0.00 | 0.2 |

An $80 fare for zero miles in a few seconds isn't a ride the meter could have produced. 77 trips
(1.2%) have zero distance or last under a minute. Leaving them out of the evaluation, the same
model's RMSE drops from $3.99 to $1.46. Leaving them out of training as well barely changes the
per-mile and per-minute prices, but the starting fare moves from $2.69 to $2.42, closer to the real
$2.50. Squared error punishes big misses hard, so a few broken rows were pulling the line toward
them.

![Residuals](outputs/plots/residuals.png)

**Second lesson: the model is great for short trips and drifts on long ones.** On the real rides:

| trip length | trips | average miss | typical size of a miss |
| --- | ---: | ---: | ---: |
| 0–3 miles | 935 | +$0.05 | $0.44 |
| 3–8 miles | 213 | −$0.16 | $0.82 |
| 8–15 miles | 86 | −$0.79 | $1.26 |
| 15+ miles | 35 | −$2.28 | $4.51 |

Two things show up. The misses get bigger as trips get longer, because there's more room for
traffic, detours and waiting. And long trips are overpredicted on average, which a good straight
line shouldn't do. When residuals lean one way for one group of trips, the model is missing
something about that group.

**What it's missing: the JFK flat fare.** In the predicted-vs-actual chart there's a flat row of
points at exactly $52. That's the flat fare between JFK and Manhattan: $52 whether the trip was 15
miles or 28, and whether the meter would have said $45 or $77. The single worst miss on real rides
is a 28-mile trip to JFK that the model priced at $77.

I tried adding a "JFK trip" yes/no column. It hardly helped (RMSE went from $1.47 to $1.51 on the
test trips). That makes sense once you think about it: a yes/no column can only add or subtract a
fixed amount, but a flat fare *replaces* the meter. A straight line has no way to say "for these
trips, ignore distance". You'd need a separate rule for airport trips, or a model that can learn
interactions.

**So I added the rule.** All 110 trips between JFK and Manhattan in the data cost exactly $52, no
exceptions, so for those trips the prediction is now $52 instead of whatever the line says
(`src/linreg/rules.py`). Everything else still comes from the straight line.

| | typical miss (MAE) | RMSE | R² | average miss on 15+ mile trips |
| --- | ---: | ---: | ---: | ---: |
| straight line only | $0.67 | $1.47 | 0.981 | −$2.28 |
| straight line + JFK rule | $0.58 | $1.12 | 0.989 | −$0.37 |

The rule changed only 21 of the 1,269 test trips, but those were among the biggest misses, so the
RMSE dropped by almost a quarter. The long-trip lean in the residuals mostly disappears too, which
confirms that was the flat fare and not something else. The worst misses now are ordinary trips
that cost more or less than the meter formula suggests, like a $35 ride to LaGuardia that the model
priced at $18.

## The learning curve

![Learning curve](outputs/plots/learning_curve.png)

To see how much data this model actually needs, I trained it on random handfuls of trips, from 3
up to all 5,081 real rides in the training set, 30 different random draws for each size. For each
one I measured the typical miss (MAE) on the trips it learned from and on the 1,269 test trips it
never saw.

What it tells me:

- **With 3 trips it memorizes instead of learning.** The model has exactly 3 numbers to learn, so
  it can fit 3 trips perfectly: training error $0.00. But on new trips the typical miss is $1.11,
  and one random draw in ten misses by $6.40 or more, depending on which 3 trips it happened to
  get. That gap between "perfect on what it saw" and "bad on anything new" is overfitting.
- **By 50 to 100 trips, the two curves meet.** From there on, training and test error stay around
  50 to 75 cents, and the spread between lucky and unlucky draws narrows (50 to 68 cents at 2,000
  trips).
- **More data stops helping early.** All 5,081 trips give a typical miss of 58 cents, about the same
  as 50 trips. When both curves are flat and close together, the model is limited by its shape, not
  by the amount of data: a straight line with three numbers has learned all it can. The way to do
  better is a better model or better features. The JFK rule, one line of logic, improved RMSE more
  than going from 100 trips to 5,000 did.

Two things that look odd at first:

- **Training error ends up slightly above test error** ($0.68 vs $0.58). That's not a bug. The
  training trips happen to include 25 rides the model misses by more than $10 (up to $68), and the
  test trips include fewer of those. With only three numbers to learn there's nothing to overfit,
  so the two sets are just different samples of the same messy reality.
- **I used MAE here, not RMSE.** RMSE jumps whenever a random draw happens to include one of those
  odd $68 fares, which hides the pattern. MAE shows the typical trip.

## In one paragraph

The loss curve says gradient descent is doing its job: with a sensible learning rate it walks
steadily down to the same answer the normal equation gets in one step, and too large a learning
rate makes it blow up, exactly where the math says it should. The residuals say the straight line
is a good description of how taxi fares work, a base fare plus a price per mile and per minute, as
long as the trip was actually metered. The big errors came from records that can't be real rides,
and the remaining pattern came from JFK's flat fare, which a straight line can't represent. One
simple rule on top of the line fixed most of that. And the learning curve says more data wouldn't
help much: after about 100 trips, the line has learned everything three numbers can hold.
