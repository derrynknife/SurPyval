# An independent check of likelihood-ratio bounds

For #2521, a quicker search for the `method="lr"` bounds. Nothing here uses
SurPyval's search or its likelihoods.

- `families.py`: the likelihoods of 15 one-sample families and of the laws they
  tend to, with a second set of formulas in 40 digits.
- `referee.py`: the end of a bound by a profile of its own, and a verdict on a
  bound (its docstring says how).
- `study.py`: random small samples, their bounds by any version, the verdicts.

```bash
PYTHONPATH=<checkout> python study.py run  out.jsonl 0 340     # data sets 0..339
python study.py judge out.jsonl verdicts.jsonl                 # no surpyval needed
python study.py table verdicts.jsonl
```

One bound of a fitted model:

```python
from referee import Referee
r = Referee.of(model)
said, end = r.judge(("sf", 20.0), 0.05, "upper", bound)   # two-sided
print(said, end.value, float(r.exact(end.th)), end.critical)
```

The deviance is measured from the highest likelihood found, the limits of the
family included, as SurPyval measures it.

## Where not to trust it

On truncated data a law can run off towards an exponential one that the level
allows, and a side then has no end. The referee loses its digits on the way and
names an end that is not there. In two sets of random samples (268 in all) it
did so 45 times, listed in `open_ends.json` with their data: spreads from 94 of
the data's ranges up, a location (and the quantile that goes with it) 87 ranges
away, and survivals from 2e-12 down to 1e-251. Worked out in 150 digits, the
deviance is below the level at each of these ends and at 10, 1e3 and 1e6 times
further out.

So where a bound is given as open and the referee has an end that far out, work
the deviance out in many digits, at its end and beyond, before believing it. It
can also miss a narrow second valley of a profile.
