# Repair models: is there a best answer, and is the fit it?

Working notes, in commits of their own. The arguments are in the docstrings of
`surpyval/recurrent/renewal/`: `_repair_ceiling.py` (Kijima, ARA),
`_repair_proof.py` (what it comes to), `_g1_proof.py`, `_ari_proof.py` and
`_repair_boxes.py` (one covariate that is a number).

## Where it stands

| Model | Life or baseline | Is there a best answer? | Is this fit it? |
|---|---|---|---|
| G1 | Weibull, Exponential, Rayleigh, LogNormal, LogLogistic | exact | at every fit (1 ms) |
| G1 with covariates | Weibull, Exponential, Rayleigh | refused on a proof; otherwise shown by the proof at the fit | at every fit |
| Kijima I and II | Weibull, Rayleigh, Exponential | exact, but for the open cases below | at a fit of up to 20 rows; else on request |
| ARA, any memory | the same | exact | at a fit of up to 40 rows; else on request |
| Kijima, ARA with covariates that name groups | the same | the same | the same |
| Kijima, ARA with one covariate that is a number | Weibull | on request | on request: ARA in nearly every case, Kijima in about two of three |
| ARI | power law, Duane, CoxLewis | exact | on request, about a second |
| ARI with groups, or one number | the same | on request | on request, about a second |
| Any of them | other lives | open (G1: refusals only) | open |

"On request" is `check_fit` in `_repair_proof.py` and in `_ari_proof.py`.

## What was found

- **Kijima's q can run off across a valley.** As q grows and the shape goes to
  1 the likelihood nears that of gaps of constant rates (one for first gaps,
  one after repairs; Kijima II: a trend). That limit can be above every
  ordinary peak, and the fit used to report the peak. With a life of shape 2
  and 3 to 6 rows an item (`rate.py`, 180 data sets a line):

  | Items | Kijima I | Kijima II |
  |---|---|---|
  | 1 to 2 | 9 of 180 | 15 of 180 |
  | 3 to 5 | 4 of 180 | 8 of 180 |

  None of 30 with 8 to 12 items (the run was cut there). These data are now
  refused. There can be an ordinary peak all the same, which the fit used to
  give, so this is a change that users with a few items will see.
- **Two failures of an item at one time** leave the Weibull virtual-age
  likelihood without an upper limit, whatever else is in the data: a perfect
  repair takes the item to age 0, where a falling hazard is infinite. The fit
  is kept and called a local maximum. (ARI has no such point.)
- **Two failures and no more**, the second gap the shorter: some repair always
  puts both at one age, and the shape runs off. ARA and Kijima are refused.
- **The search takes the lower peak** in 1 of 855 random fits
  (`lower_peak.py`), and one more was met in another trial. The proof meets the higher one and the fit moves there.

## Open

- Kijima with a failure at the same instant and a Rayleigh life, where the
  failures' places average to the highest place watched.
- Kijima where the limit's rates have no trend, or the slope there is next to
  0, and nothing found is above it: about 1 in 100 small data sets. The state
  is then "not proven".
- Kijima with a number as covariate, where items with a scale each beat the
  fit for every large q: the bound outside the box is too loose.
- Two or more covariates that are numbers: four or more parameters to search.
- ARI with CoxLewis where no item failed after a repair: the best point can be
  `rho = 1` with a trend of exactly 0. After a repair the intensity is then 0
  for a falling baseline and above it for a rising one, so the likelihood has a
  corner there and not a zero slope. The fit is at it, a grid agrees, and it is
  called "unverified"; the search by boxes does not settle it (1 of 70 fits of
  CoxLewis in one trial).
- Lives other than the three: the scale has no closed form, and the likelihood
  at one q is not concave in every case. The search by boxes has three numbers
  then, and each life needs its own argument for the tails.

## Scripts

Each compares with a likelihood written out again and a direct search, for a
minute, from a seed given as the first argument: `cells.py` (the ceiling and
the tail), `groups.py`, `g1.py`, `ari.py`, `one_number.py`. In all of them
nothing was found above a proven ceiling.
