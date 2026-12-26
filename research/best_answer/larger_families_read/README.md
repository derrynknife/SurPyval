# Reading the larger families

Read at `dd76d51e` of `claude/proof-larger-families`. The verdict on the
mathematics is by hand. These scripts only look for mistakes, in the algebra
and in the code.

- `ggfacts.py`: the constants and formulas of the GeneralizedGamma's argument
  in 40 digits. `ggtail.py`: the tails' error against 50 digits.
- `ggfit.py`, `ggref.py`: what is proven of a GeneralizedGamma against a
  search over the shape, and which data are refused.
- `ewfit.py`, `ewtail.py`, `e4.py`: the same for the ExpoWeibull, and the step
  beyond a large `mu` that is false by 5e-14.
- `gfb4.py`: the GeneralizedF against laws with two tails, and the Beta4's
  path to no upper limit (`gf` or `b4`).
- `peaks.py`, `peaks2.py`: samples whose likelihood has two peaks or more, a
  value above a ceiling on either side of it, and one of each family again in
  40 digits.
- `ewpk.py`: two ExpoWeibull samples walked at 90 digits, with two peaks each.
  `peaks3.py`: which of the peaks the fit ends at.
- `ewN.py`: the ExpoWeibull's ceilings between shapes with and without the
  factor `N` on the known function. The code at `dd76d51e` left it out.
- `bounds.py`: each bound by itself against members inside its own cell (`gg`,
  `gf`, and `nb` for the NegativeBinomial in windows).
- `gfs.py`, `gft.py`: the GeneralizedF's bound along `s` that breaks, and the
  error of `_TwoShapes.tails` against 80 digits, which breaks it.
