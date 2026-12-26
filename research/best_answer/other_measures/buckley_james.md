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

What could be said: `converged` is True for a cycle as well as for a root. A
fit that stops in a cycle could say so, with its size.

`root_beside` looks for a root on the fit's own piece and by three Newton
steps from it. A root a little further off is not ruled out: "no root beside".
