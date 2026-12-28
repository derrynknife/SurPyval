# Likelihood-ratio bounds of a model with an offset

What the page `docs/proofs/offset_bounds.rst` proves is in the package
(`surpyval/univariate/parametric/fitters/_offset_bounds.py`, `_offset_floor.py`).
Here is the trial beside the searches, and notes on what is left.

- `sweep.py FIRST LAST OUT`: random models (`models.draw`) of a Weibull, a
  LogNormal and a LogLogistic with an offset, by seed; three questions each,
  asked twice of the version on `PYTHONPATH`: with the bounds that are shown, and
  with them switched off.
- `compare.py OUT..`: every end that differs by more than 1e-6 of the interval's
  width, every warning that differs, and why a question was left.
- `split.py OUT`: the times by what became of the question. ("Refused at once"
  and "shown" are told apart by the time alone.)

        OMP_NUM_THREADS=1 PYTHONPATH=TREE python -W ignore sweep.py 0 100 out.0
        python compare.py out.0; python split.py out.0

## What came of it

288 questions (at the first version of the code): no end moved, no warning
differed.

| what became of the question | number | s with | s without |
|---|---|---|---|
| shown | 62 | 48 | 281 |
| asked and left | 52 | 237 | 240 |
| refused at once: a failure between two ages | 51 | 954 | 972 |
| `hf`, `df`, the means | 47 | 790 | 804 |
| no bound either way | 76 | 164 | 164 |

## What is left, and what it needs

- **A failure known only to lie between two ages** (the most time). The theorems
  of the page hold as they are; what is missing is ranges for `log(F(z2) -
  F(z1))` and its first two derivatives. An idea, not tried: with `w = z2 - z1`
  it is `log w` plus the log of the mean density between them, whose slopes are
  means of the score over the interval, and whose second slopes are a mean and a
  variance; these have simple bounds that hold for a narrow interval, but do not
  close as the cell shrinks. A wide interval needs the exact forms beside them.
- **An infinite end, or one reached as the offset runs off.** The cells already
  go to an offset of minus infinity, where the family is its limit. Needed: a
  statement that the end is then the limit's own bound at the same level.
- **A time that an offset of the region can be past.** Needed: a floor as the
  offset comes to the time from below.
- **A region that reaches the first failure.** The likelihood has no upper end
  there, so the piece that holds the estimate has none; what the bound should be
  is a question of definition before it is one of proof.
- **Late entry.** The log-likelihood at one offset is then not concave, so
  Theorems 1 to 3 do not apply. It needs a new theorem.
- **`hf`, `df` and the means.** With one held, what is left at an offset is not a
  line. They need a new theorem.
- **Gamma.** Its survival is not linear in its parameters at an offset; a bound on
  its shape or rate has one free number and could be done in the same way.
- **An offset beside a limited share.** Not begun. The share is a second line to
  cover.
