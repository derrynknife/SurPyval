# direct_moments_and_spacings.rst: a Weibull with an offset fitted by spacings, in windows

Read: READY at 3c7702057

The rows are for Theorem 6a of the section "Spacings in windows". It is about Weibulls with an offset, a scale and a shape, and so are these files. All of it is about exact numbers: nothing here covers
rounding, the search, or whether the cells of a given fit are settled, which the program works out.

- **The product** (`windowSpacings`) is written out as on the page, in the chance to fail by an age and the density, and not as a likelihood. `spacedRows` are the made-up rows, and `keptRows` those of them
  that do not fill their window, or all if all do, as the package keeps them. The cells of the package are for the kept rows, up to the first known age of all the made-up rows, which can be earlier than that of the kept ones (`program_ceiling`).
- **The laws** are those that give every window a chance above 0 (`WindowsOpen`), as in `OffsetWindowBest.lean`. Without one a factor is over 0, which is nothing on the page and 0 in Lean.
  At the offset itself the density of a shape other than 1 is 0 in Lean; for a shape below 1 it has no value on paper.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 6a (1) | The product of spacings is the likelihood of made-up rows, for every offset, scale and shape, and the made-up rows make sense; each adds a factor of at most 1, but for the density of a tied failure. Without a failure at a known age it is the likelihood of the rows. | Any rows, any windows, with one unit or more in a row of failures | `windowSpacings_is_likelihood`, `windowSpacings_log`, `spaced_row_at_most`, `windowSpacings_no_exact`; the first gap `first_gap_start` | `MeasureOffsetWindowSpacings.lean` | |
| Theorem 6a (2) | If strips cover the offsets, and each is settled for a ceiling as in Theorem 11h of `offsets_mixtures.rst`, no Weibull with an offset and a shape of 1 or more has a product above it, and if one is within a number of it, none of the others is above that one by more than that number. The same with the made-up rows that fill their window left out. | The same | `windowSpacings_ceiling`, `windowSpacings_within`; with the rows that the package keeps `keptRows_same`, `keptRows_ceiling`, `keptRows_within`, and up to the first known age of all `program_ceiling`; an example `spaced_ceiling_can_hold` | `MeasureOffsetWindowSpacings.lean`, `MeasureOffsetWindowKept.lean` | |
| Theorem 6a (3) | If two units or more failed at the first age at which, or by which, one is known to have failed, the product has no upper limit, and none has the highest. | The same, with such a tie | `windowSpacings_no_limit`, `windowSpacings_no_best`; an example `tied_first_can_hold` | `MeasureOffsetWindowSpacings.lean` | |
