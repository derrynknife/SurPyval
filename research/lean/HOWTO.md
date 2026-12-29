# Putting a page of docs/proofs into Lean

Only what Lean has checked is called *proven* in SurPyval. This is how the theorems of a page get there, so that many
pages can be done at once and still fit together.

## Set up

```
bash research/lean/setup.sh WORK                                   # once; 1.4 GB to fetch, 10 GB on disk
LEAN_WORK=WORK python3 research/lean/build.py NAME ...             # checks files and what they import
```

`import Mathlib` takes some seconds for each run. Keep files below about 600 lines and below a minute of Lean.

## What a file is

- `docs/proofs/lean/SurpyvalProofs/<Page><What>.lean`, such as `NormalDirectSteps.lean`: the name begins with the page's, in
  one word, so that no two pages use the same. Everything is in a namespace of that name,
  `namespace Surpyval.NormalDirectSteps`. Theorem names are plain words (`one_best`, `best_iff`), and no two theorems of
  this folder have the same last name: begin them with the family or the model (`gamma_one_best`).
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

*What is left out* is empty only if the Lean theorem says the whole of it. Under the table: what was tried against the
package, and what was found wrong on the page.

A branch adds files, and changes none of these: `README.md`, `SurpyvalProofs.lean`, another page's files,
`surpyval/utils/theorems.py`, `docs/Proof Record.rst`. They are made from the notes when the branches are put together.

## Before it counts

Lean vouches for the proof. Whether the statement is that of the page, and its definitions those of the package, is read by
somebody who did not write it, theorem by theorem. Only then is the word *proven* used.
