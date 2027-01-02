# other_measures.rst: a Weibull with an offset by least squares, on units seen from the start

Read: READY at 253e5b5603d20171fd63522332e8040edb40dae5

The rows are for Theorems 40, 41, 41a and 42 of the section "A Weibull with an offset". It is about Weibulls with an offset, a scale and a shape, and so are these files. All of it is about exact numbers:
nothing here covers rounding, or shows that a cover of cells ends.

- **The points** (`Points`) are at any ages with weights above 0 and chances from 0 to 1, and there is an age before the last at which, or by which, one is known to have failed (`E`). Ages can be equal
  but for Theorem 41a, which takes them from the first to the last, with equal ones next to each other or taken together; `settled_for_the_data` joins this to the sum over the data's own points.
- **The members** (`members`) are all offsets below `E`, scales above 0 and shapes above 0. Shapes below 1 are among them.
- **The box** has `s` from 0 to 1 and `lambda` from 0 to infinity. `N` is the integral of the page. Where `s u` is 1 or more the page has it infinite; here the chance is set to 0 there, by cases.
- **A cell's number** (`CellNumber`) is one of three: by the corners (Theorem 40, 3), by the parabola (Theorem 41) or that of steep laws (Theorem 41a, 1), for a cell that goes to infinity. All that the joined
  theorems ask of a cell is inequalities between such numbers. That the program's numbers are these was compared, not proven.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 40 (1) | The Weibulls with an offset below `E` are the points of the box with `lambda` above 0 and `s` between 0 and 1, each once, with the same chances. | Any points | `members_are_the_box`, `squares_over_the_box` | `MeasureOffsetSquares.lean` | |
| Theorem 40 (2) | The sides `s = 0` and `s = 1` are the Gumbels and the Weibulls that start at `E`, no members, and the sum goes to theirs. | Any points | `side_of_gumbels`, `side_of_offset_E`, `sides_are_no_members`, `squares_to_the_sides`, `squares_continuous` | `MeasureOffsetSquares.lean` | |
| Theorem 40 (3) | Which way a point's chance goes with each of the three numbers, and the bound of the sum over a cell by its corners, also with a side at infinity. | Any points | `chance_rises_with_b`, `chance_falls_above`, `chance_rises_below`, `chance_level`, `chance_to_infinity`, `offset_chance_between`, `corners_bound` | `MeasureOffsetSquares.lean` | |
| Theorem 40 (4) | Points at one age are one point with their mean, and a fixed sum. | Any points | `points_at_one_age`, `sum_together`, `squares_together`, `ages_in_order` | `MeasureOffsetSquares.lean` | |
| Theorem 41 (1) | The slopes of `N` and the second derivatives of the sum, and that over a cell each lies between two numbers. | Any points, a cell with finite sides | `N_slope`, `N1_slope`, `N_closed`, `N1_closed`, `N2_closed`, `N_rises`, `N_falls`, `second_derivative_along_a_line`, `slopes_and_bends`, `bends_between` | `MeasureOffsetSquaresBend.lean`, `MeasureOffsetSquares.lean` | |
| Theorem 41 (2) | The bound of the sum over a cell by a parabola. | The same | `parabola_below`, `no_eigenvalue_below_zero`, `parabola_by_numbers`, `some_mu` | `MeasureOffsetSquaresBend.lean` | |
| Theorem 41a (1) | A number that no law with a `lambda` of `Lambda` or more is below. | Any points | `log_hazard_rises`, `steep_laws`, `steep_number_holds`, `steep_number_there` | `MeasureOffsetSquaresFar.lean` | |
| Theorem 41a (2) | Two numbers that no law with a smaller `lambda` and a `b` far out is below. | Any points | `chance_far_above`, `chance_far_below`, `squares_far_above`, `squares_far_below` | `MeasureOffsetSquaresFar.lean` | |
| Theorem 42 (1) | If every cell of a cover is settled for a number, no member has a sum below it. | Any points | `offset_fit_by_cells`; outside the cover `pivot_above`, `above_by_the_pivot`, `outside_by_numbers`; an example `example_settled` | `MeasureOffsetSquaresBest.lean`, `MeasureOffsetSquaresExamples.lean` | |
| Theorem 42 (2) | If a member is as low as that and the cells at the sides are above it there is a best answer. | The same | `offset_best_by_cells`; an example `example_best` | `MeasureOffsetSquaresBest.lean`, `MeasureOffsetSquaresExamples.lean` | |
| Theorem 42 (3) | If a law of the side `s = 0` or `s = 1` has the number, and in each cell all are above it or the sum goes one way with `s`, every member has a better one. | The same | `offset_none_by_cells`, `near_the_sides`; examples `example_none`, `example_far` | `MeasureOffsetSquaresBest.lean`, `MeasureOffsetSquaresExamples.lean` | |
| Theorem 42 (4) | The slope of the sum in `s` over a cell, also at the side `s = 1`. | The same | `slope_within`, `edge_slope`, `never_rises`, `rises_by_slope`, `falls_by_slope`, `rises_by_numbers`, `falls_by_numbers`; an example `example_slopes` | `MeasureOffsetSquaresBest.lean`, `MeasureOffsetSquaresExamples.lean` | |
| Theorem 42 (5) | If a point at `E` has a chance above 0, a law that starts at `E` with a shape below 1 is not as good as some member; and with it part 2 asks nothing of the cells of such shapes. | The same | `edge_chance_slow`, `lower_before_the_edge`, `better_than_at_E`, `offset_best_near_E`; an example `example_best_near_E` | `MeasureOffsetSquaresEdge.lean`, `MeasureOffsetSquaresBest.lean`, `MeasureOffsetSquaresExamples.lean` | |
| Theorem 42 | Theorems 40 to 42 joined: what inequalities between the numbers of a cover say of the sum over the data's own points: no member is lower, there is a best one, or there is none. | The same | `settled_by_numbers`, `settled_for_the_data` | `MeasureOffsetSquaresBest.lean` | |
