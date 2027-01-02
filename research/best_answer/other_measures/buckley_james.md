# Buckley-James fits that are at no root

**200 units** (`buckley_james_large.py`, seeds 0 to 59; two normal covariates,
slopes 0.5 and -0.3 on the log age, normal errors, exponential censoring of
mean 3): 39 of 60 fits have an exact root beside them. 21 do not, and 17 of
those say `converged=True`.

*How much it matters there: little.* One more round moves the largest
difference in a linear predictor by 0.0001 to 0.003, with coefficients of 0.2
to 0.7. The iteration goes round a short cycle, and the fit reports its middle.

**5 to 19 units, one covariate** (`buckley_james_study.py`): 220 of 826 samples
have no root anywhere, by a search of every piece; 59 of those say
`converged=True`. In the sample of `root_beside`'s docstring a round moves the
linear predictor by more than 0.01.

## What the fit should say (for an issue, not changed here)

`_fit_beta` returns `converged=True` in two cases: a round leaves the slopes
where they are (to `tol`), and a round comes back to the slopes of two rounds
before, a cycle. Only the first is a root. In a cycle:

- the estimates stay as they are, the middle of the cycle;
- `converged` is `False`;
- one warning, which names the cycle and its size. For example: "Buckley-James
  did not converge: after 32 rounds its slopes go back and forth between two
  values, up to 0.12 apart (coef_0), and the ones reported are their middle.
  The equations need not have a solution, and with few units often have none.
  Fit WeibullAFT or LogNormalAFT, or use more data." The other warning, of
  `max_iter` rounds, stays for a search that does neither.

To settle first: whether a cycle as small as those with 200 units (0.0001 to
0.003 in a linear predictor) should warn too, or only one that is more than
some share of a standard error; the bootstrap's refits, which should stay
quiet; and the module's docstring, which says that the cycle is "resolved by
averaging".

A test: ages 5.96, 0.13, 0.92, 2.81, 3.92 and 1.97 with a covariate of 2, 1, 0,
2, 0 and 3 and c = 1, 0, 0, 0, 1, 1 have no root, and the fit says today that it
converged.

`root_beside` looks for a root on the fit's own piece and by three Newton
steps from it. A root a little further off is not ruled out: "no root beside".
