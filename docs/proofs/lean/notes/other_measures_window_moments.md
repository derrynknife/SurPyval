# other_measures.rst: moments of units seen through windows

Read: READY at 7393c2b96e1039ccbff32bee74025767fecf6e9d

Theorems 37 to 39. All of it is about exact numbers: no theorem here covers rounding, or the error of an integral worked out at points.

- **Ages in windows.** Each unit has an age, a count above 0, and a window of its own from a start of 0 or later and before its age, to an end at its age or later, or none (`AgesInWindows`). Every unit failed at a known age.
- **The equations** (`Solves`) are that the sum of the ages, and that of their squares, is the sum of what the law expects given each unit's window.
- **The windows have an order** (`InOrder`) if of any two one starts and ends no later than the other.
- **`BelowW`** is the rule of Theorem 38: the mean square of the ages is below that of the power law with the same mean, where there is such a law and its mean square is finite.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 37 | For a Weibull, one scale at most gives the mean at each shape; the shapes that have one are all those above a number, or none; and if the windows have an order the mean square falls along them, so at most one Weibull solves the equations. | Failures at known ages, each with a window of its own; for the last two parts windows with an order | `one_scale`, `shapes_upward`, `shapes_exactly`, `shape_held`, `squares_fall`, `one_answer` | `MeasureWindowMoments.lean`, `MeasureWindowMomentsAnswer.lean` | |
| Theorem 38 | There is a solution if some unit failed neither at the last age nor at the end of its window, and the ages are spread less than the power law with their mean, or no more than some Weibull with their mean; and if the windows have an order there is one only then. | The same | `solves_if`, `solves_of_above`, `none_if_gathered`, `answer`; the power law `power_finite`, `power_late`, `power_whole`; with one window for all `one_window`, `late_entry`, `common_end` | `MeasureWindowMomentsAnswer.lean`, `MeasureWindowMomentsSteep.lean` | |
| Theorem 39 | With the shape held (1 for an Exponential, 2 for a Rayleigh) there is just one solution if some window has no end, or if the power law of that shape has a mean above that of the ages, and else none. | The same | `shape_held` | `MeasureWindowMoments.lean` | |

The Lean proof of Theorem 37 is another than the page's: it compares two Weibulls with the same mean directly, where the page takes slopes. Of the paragraph after Theorem 39 Lean has the Exponential: the slope of the log-likelihood in
the rate is 0 exactly where the mean is that of the ages (`exponential_is_likelihood`). The example with two solutions is not in Lean, nor that the package's search finds every solution where one window lies inside another.
