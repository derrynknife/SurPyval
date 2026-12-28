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
