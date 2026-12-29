# A law of the user's own is answered from its own functions (#2360)

A class that a user makes from one of SurPyval's distributions or processes,
or a copy of one with functions set on it, has a law of its own as soon as a
function of the law is written anew. The fit, its bounds, its verdict and its
posterior then come from those functions. These scripts look for a formula of
the family that is still used.

## The idea of the check

`law.py` makes a law of the user's own that is a family of ours with its
parameters measured otherwise: a scale half the size, a location one lower,
the other of two chances. It is the same curve at other parameters, so all of
its right answers are known: the same likelihood, functions and bounds, and
parameters that map to the family's. A formula of the family that is used by
mistake reads the parameters as the family's and gives itself away.

It is not a proof. A formula that does not depend on how the parameters are
measured is not found this way. For those there is the list in the test
`test_every_method_of_a_family_is_decided_on`: every method that a family has
beyond the general ones is either dropped for a law of the user's own or named
there as true of any law.

## The scripts

    python -W ignore fits.py PART PARTS class|object|two FOLDER
    python -W ignore models.py PART FOLDER            (PART 0 to 3)
    python -W ignore bits.py PART PARTS FOLDER/bits_NAME
    python bits_compare.py FOLDER/

- `fits.py`: 26 families, 11 kinds of data, seven more ways to fit; estimates,
  functions, Wald and likelihood-ratio bounds. `class` writes a subclass,
  `object` sets the functions on a copy, `two` writes `Hf` and `hf` alone.
- `models.py`: regressions, competing risks, mixtures, posteriors, repair
  models, frailties, event processes.
- `bits.py`, `bits_compare.py`: SurPyval's own laws, before the change (the
  files `bits_m7_*`) against after (`bits_ol_*`), every number compared as
  hexadecimal, with the time of each fit.

A line of output is a difference. `SILENT` is one that no warning tells of.

## What is decided

- **Whose law.** A class or a copy that changes no function of the law is
  SurPyval's still, whatever it is called: it has the closed forms, the
  theorems and the exact bounds. One that changes a function has none of them.
  What only makes a fit or draws numbers (`fit*`, `from_*`, `random*`) is not
  the law, on a copy or in a class.
- **Names.** A law that is not ours does not carry one of our names: it is
  called "Weibull (changed)", and the user is told where they named it so.
- **Theorems.** A law of the user's own is never refused by a theorem on ours.
  Where ours would refuse the data, or the search stopped level with a limit
  of ours, the fit says so in a warning; the same holds of event processes.
- **Laws built on the Uniform** have no covariance and no Wald bound: whether
  such a law has moving ends is not known.
- **What `super()` gives.** Asked for by `super()`, every function of a family,
  and its quantiles, moments and draws, are the family's own. Of a class built
  on another changed class they are those of that class's law.
- **An offset.** A changed law with an offset, whose likelihood rises without
  limit as the offset closes on the first failure, is fitted at its highest
  peak before that, as ours are, and `maximum` is `"not proven"`. Nothing more
  is said: that the likelihood is unbounded is proven of our families only.

## What it costs

A fit of SurPyval's own laws takes as long as before (small fits within 3%:
the best of 14 runs of each side in turn). A changed law is searched for
where the family has a formula, and its moments are integrals of its own
functions, so it is slower. By `how="MOM"` a changed ExpoWeibull takes 13 s
and a changed GeneralizedGamma three minutes for 30 ages (a changed Beta4
longer). Before the change each took 0.1 s, and gave the family's own answer:
the parameters were those of the other law.
