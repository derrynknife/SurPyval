# Putting a page of docs/proofs into Lean

Only what Lean has checked is called *proven* in SurPyval. This is how the theorems of a page get there, so that many
pages can be done at once and still fit together.

## Set up

```
bash research/lean/setup.sh WORK                                   # once; 1.4 GB to fetch, 10 GB on disk
LEAN_WORK=WORK python3 research/lean/build.py NAME ...             # checks files and what they import
```

`import Mathlib` takes some seconds for each run, and minutes the first time after the machine started, while it is read from
disk. Keep files below about 600 lines and below a minute of Lean. Name the files to check: without a name everything is
checked, which takes an hour and is of no use to one page.

## What a file is

- `docs/proofs/lean/SurpyvalProofs/<Page><What>.lean`, such as `NormalDirectSteps.lean`: the name begins with the page's, in
  one word, so that no two pages use the same. Everything is in a namespace of that name,
  `namespace Surpyval.NormalDirectSteps`. Theorem names are plain words (`one_best`, `best_iff`), and no two theorems of
  this folder have the same last name: begin them with the family or the model (`gamma_one_best`). `build.py` tells of a name
  that another file has.
- The docstring of a theorem begins with what it is of the page: `/-- **Theorem 2 (a)** of normal_direct.rst. ... -/`, and
  says in one plain sentence what it says.
- At the end of a file `#print axioms` for each theorem of the page. No `sorry`, no `axiom`, no `native_decide`.
- Definitions are the page's and the package's own: the density, the chance to live longer, the rows with their windows, the
  parameters as SurPyval has them. Use what is there (`Definitions.lean` has the rows and the Weibull, `LogisticSolved.lean` a
  law on the log odds, `NormalRegression.lean` the normal law, `KaplanMeier.lean` and `Turnbull.lean` any distribution).
  Mathlib has the Gaussian (`ProbabilityTheory.gaussianReal`), Gamma and its log's convexity (`Real.convexOn_log_Gamma`),
  strict convexity, the mean value theorem, the intermediate value theorem and compactness.
- A new definition of a likelihood is tried against the package on some random samples with a few lines of Python, and the
  note says so.

## What there is to build on

The steps that most pages take are there once, for any function. A file about one family gives its own slopes and limits, and
the rest follows.

| For | Import | Look at |
| --- | --- | --- |
| Concave, strictly or not, from the second slopes; of many numbers, line by line | `GeneralBest` | `strictConcaveOn_of_derivs`, `strictConcaveOn_of_lines` |
| Where the slopes are 0 is the best; one best at most; no peak and no top but the best | `GeneralBest` | `highest_of_flat`, `highest_iff_slope`, `highest_unique`, `highest_of_top` |
| There is a best answer: `-oo` at both ends of an interval, of the numbers above 0, of a line, or far out in any direction | `GeneralBest` | `exists_highest_Ioo`, `exists_highest_pos`, `exists_highest_line`, `exists_highest_far`; one row that falls is enough: `sum_tendsto_atBot` |
| A slope that crosses 0 once, downwards, without concavity | `GeneralBest` | `one_root_of_anti`, `risesFalls_of_slope`, `risesFalls_highest`, `risesFalls_top` |
| A parameter and its log, or any other parameters | `GeneralBest` | `highest_exp`, `isPeakOf_exp`, `isPeakOf_exp_fst`, `isPeakOf_exp_both`, `highest_comp`, `isPeakOf_comp` |
| The log of `f`, `F`, `S` and, jointly in both ends, of `F b - F a` is concave, for any law with a log-concave density | `GeneralLogConcave` | `LogConcaveLaw`, `of_density`, `log_range_strictConcave`; the laws `normal_law`, `sev_law` (Weibull), `logistic_law`, `log_gamma_law` |
| The inequality of Prekopa and Leindler in any number of variables; an integral over some of the variables of a log-concave function is log-concave | `GeneralLeindler` | `leindler`, `integral_logConcave` |
| An inequality over boxes, checked by the kernel: lower and upper ends as whole numbers over `2 ^ p`, for `+ - * /`, `e^(-x)`, `(1 - e^(-x)) / x`, `2 (e^(-x) - 1 + x) / x²` and the log; boxes that are halved until the check holds | `GeneralIntervals` | `Lo`, `Hi`, `lt_of_hi_lo`, `gLo_spec`, `gHi_spec`, `log_spec`, `cover_spec`, `allBelow_spec` |
| The same with a centre and slopes in up to three numbers in place of intervals: the error is of the second order, so far fewer boxes; `+ - *`, `1 / x`, roots and `e^(-x)`, `(1 - e^(-x)) / x` and the next. A worked example is at the end of the file | `GeneralTaylor` | `Near`, `Near.mul`, `inv_spec`, `root_spec`, `gs_spec`, `Near.pos`, `example_exp` |
| Newton's steps with halving, or any direction down with halving, arrive from any start | `GeneralDescent` | `Halves`, `halving_arrives` |
| Any other steps that go down (one number at a time, EM) arrive | `GeneralDescent` | `steps_arrive`, `steps_arrive_of_cont` |
| Newton's steps for a root from one side never pass it, and arrive | `GeneralDescent` | `newton_from_left`, `newton_from_right` |
| The peaks of a likelihood are those of the curve of the best values at each shape | `Ridge`, `RidgeConcave` | `peaks_bijOn`, `peaks_bijOn_highCurve` |

A lemma of your own that another page could use: say so in your note, and it is moved into a `General...` file when the
branches are put together.

## What saves time

- Look for a lemma with `grep -rn "theorem .*name" WORK/mathlib/Mathlib`; a name that you remember is often there with another
  ending. `exact?` works, but takes long.
- Names that changed in 2026 (the old ones still work, but `simp` and `rw` show the new ones): `mem_ofPred_eq` for
  `mem_setOf_eq`, `ite_eq_left` / `ite_eq_right` for `if_pos` / `if_neg`, `dite_eq_left` for `dif_pos`,
  `OpenPartialHomeomorph` for `PartialHomeomorph`.
- Slopes: build the term (`((h1.mul h2).log h3)`) and end it with `.congr_deriv (by field_simp; ring)`. Do not let `simpa` find
  the function: it rewrites it. Where Lean does not see that two functions are the same, `(... : HasDerivAt (fun x => ...) _ _)`.
- `nlinarith` and `positivity` before `field_simp`, not after. An equation: `linear_combination` is quicker than `nlinarith`, and
  the multiplier is mostly what one would multiply by on paper. An inequality of numbers: `norm_num`, and bounds of `exp` and
  `log` from Mathlib's `Real.exp_bound`, `Real.add_one_le_exp`, `Real.log_two_gt_d9`.
- A sum over rows: prove the row's statement first, for each kind of row, and then `Finset.sum_le_sum`, `HasDerivAt.fun_sum`,
  `StrictConcaveOn` for one row that says something and `ConcaveOn` for the others.
- Put a part that is done into a file of its own and import it: then only the part in work is checked again.
- State the theorem of the page first, with every condition the page names, and prove it last. Lean says at the end which of
  the conditions were not used: take those out, and tell of a condition that is missing.

## What to prove

- **The statement of the page, whole**: every kind of row, every kind of window, weights, ties, edges. A theorem that is
  true of less than the page says is a *part*, and the note says of what.
- The proof need not be the page's. Any that Lean takes is as good, and a shorter one is better.
- A statement may be put more generally, if that of the page follows in one step that is written out.
- **Where a statement of the page turns out to be false, or needs a condition that the page does not name, stop there and say
  so at once.** That is what this is for. The page is then put right first, and the code if it rests on it.
- What cannot be a theorem of Lean is said in the note: a number that was computed and not shown; a theorem quoted from
  elsewhere that Mathlib does not have (prove it, or take it as a named hypothesis, and then the theorem is a part);
  anything about rounding, which is about the program.
- First the theorems that a solved fit, a bound, a refusal or a "verified" rests on; then the others.

## What goes with it

`docs/proofs/lean/notes/<page>.md`, one row for each theorem, lemma and corollary of the page:

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |

- The first column names the theorem as the page does: `Theorem 3`, `Theorem 2 (a)`, `Lemma 1`, `Corollary`. A theorem in parts
  has a row for each part, also for one that is not in Lean. A row with another name is passed over when the record is made.
- *What is left out* is empty only if the Lean theorem says the whole of it, for every law and model that the theorem of the page
  is about. Else it says what is missing, and names the laws as SurPyval does (`LogisticPO`, `Weibull`).
- Under the table: what was tried against the package, and what was found wrong on the page.
- Two people on one page: `<page>_<part>.md`, such as `nonparametric_g.md`, with the rows of each in its own.
- The line `Read: READY at <commit>` under the title is put in when the branches are put together, once the reader has said so.
  Without it the page does not count as checked by Lean.

`python3 research/lean/put_together.py --check` tells of a theorem of the page without a row, of a name that is not on the page,
and of a Lean theorem that is not in the file beside it.

A branch adds files, and changes none of these: `README.md`, `SurpyvalProofs.lean`, another page's files,
`surpyval/utils/theorems.py`, `docs/Proof Record.rst`. They are made from the notes when the branches are put together.

## A computation in Lean

- First look for a proof without one. Where a quantity is an integral above `q`, differentiate it in `q`: often only the sign of
  its slope at a zero is needed, and that is elementary.
- Then leave out variables: a direction in which the inequality is a quadratic needs no boxes.
- Write the check with `Nat.add`, `Nat.mul`, `Nat.div`, `Nat.shiftRight` themselves, on whole numbers: a step costs the kernel
  about 2 microseconds. `+` on `Nat` costs a few times that, a structure with several numbers some 60 microseconds, a product in
  `GeneralTaylor` 200, and Mathlib's dyadic intervals 1 to 10 milliseconds. Try the same check in Python first, number for number, and count the boxes.
- Give the kernel the boxes that pass, not a search for them: a box that fails costs as much as one that passes.
- The theorem is closed by one `decide +kernel` for many boxes.

## Before it counts

Lean vouches for the proof. Whether the statement is that of the page, and its definitions those of the package, is read by
somebody who did not write it, theorem by theorem. Only then is the word *proven* used. The reader asks:

1. Is it the statement of the page, whole: every kind of row, window, weight, tie and edge? Or a part, and does the note name
   what is left out?
2. Are the definitions those of the package: density, tails, rows, parameters, windows? Where they are new, try them on some
   random rows with a few lines of Python of your own.
3. Is there a hypothesis that the page does not name, or one that no data meet, so that the theorem says nothing? Name one data
   set that meets them all.
4. Lean's traps: `log 0 = 0`, `x / 0 = 0`, whole numbers that stop at 0 when subtracted, an empty set, a supremum that is not
   there, a definition that hides the claim.
5. No `sorry`, no axiom, no `native_decide`; the axioms printed are the three of Mathlib.
6. Take each number that the program computes for a verdict (ceilings, floors, gaps, shortcuts by kind of row) and compare it
   with what the Lean theorem gives for that very case, above all where the code treats a kind of row by a rule of its own.

The answer is READY for a page at a commit, or one complete list. It goes to the writer and to whoever puts the pages together.
