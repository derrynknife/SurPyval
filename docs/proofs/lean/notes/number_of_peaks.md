# number_of_peaks.rst in Lean

Read: READY at 66a03b64d

*How Many Peaks a Likelihood Can Have.* The page rests on theorems that it quotes (K1 to K6) and Mathlib does not have. Theorem 4 needs none of them and is proven whole. The others are proven *given* the quoted ones: each is a named statement (`K1`, `K3`, `K4`, `K5`) and a hypothesis of the theorems that use it. So these
are parts, and what is missing is the quoted theorems themselves and Lemma 3 for more than one dimension. Nothing on the page rests on (K6), and it is not here. (K2) is not used: (K3) holds what it says.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 (a) | At most countably many strict peaks, and tops of at most countably many values. | any function | `numberOfPeaks_countable` | `NumberOfPeaksBound` | – |
| Lemma 1 (b) | A continuous `ℓ` is constant on each flat top, and a strict peak is one by itself. | any function | `numberOfPeaks_flat` | `NumberOfPeaksBound` | – |
| Lemma 2 | A function with definable slopes is definable. | – | `numberOfPeaks_primitive` | `NumberOfPeaksPrimitive` | Rests on (K4), as `RolleClosed` |
| Lemma 3 | `Φ` is definable. | – | `numberOfPeaks_normal` | `NumberOfPeaksFunctions` | **`Φ_n` for `n ≥ 2`**; rests on (K3), (K4) |
| Theorem 1 | One number bounds the strict peaks and the flat tops for all data. | all, any function that is definable | `numberOfPeaks_bound` | `NumberOfPeaksBound` | Rests on (K1), a hypothesis |
| Theorem 2, closure | Sums, products, quotients, one in another, inverses and highest values of definable functions are definable. | – | `numberOfPeaks_arith`, `numberOfPeaks_finite`, `numberOfPeaks_comp`, `numberOfPeaks_inverse`, `numberOfPeaks_highest` | `NumberOfPeaksFunctions` | – |
| Theorem 2, 1 | `e^x`, `log x` and `x^a`. | – | `numberOfPeaks_exp` | `NumberOfPeaksFunctions` | Rests on (K3) |
| Theorem 2, 2 | `Γ` and `B`. | – | `numberOfPeaks_gamma` | `NumberOfPeaksFunctions` | Rests on (K3) |
| Theorem 2, 3 | `Φ` and its inverse. | – | `numberOfPeaks_normal` | `NumberOfPeaksFunctions` | **`Φ_n` for `n ≥ 2`**; rests on (K3), (K4) |
| Theorem 2, 4 | The incomplete Gamma and Beta functions with their shapes held. | – | `numberOfPeaks_incomplete` | `NumberOfPeaksFunctions` | Rests on (K3), (K4) |
| Theorem 2, 5 | The entries of `e^(t Q)`, for real eigenvalues. | visits | `numberOfPeaks_states` | `NumberOfPeaksMatrices` | Rests on (K3) |
| Theorem 2, 5, the models | The eigenvalues are real for two states, with no way back, in a row, and for groups of these. | visits | `numberOfPeaks_two`, `numberOfPeaks_onward`, `numberOfPeaks_row`, `numberOfPeaks_groups` | `NumberOfPeaksMatrices` | – |
| "A parameter that is a whole number" | At most as many whole `N` better than both neighbours as `h` has flat tops. | – | `numberOfPeaks_whole` | `NumberOfPeaksBound` | – |
| Theorem 3 (a), (b), (c) | An analytic `ℓ` has finitely many strict peaks in a closed and bounded part, above a level, and as good as the best. | given data | `numberOfPeaks_compact`, `numberOfPeaks_high`, `numberOfPeaks_best` | `NumberOfPeaksAnalytic` | Rests on (K1), (K5) |
| Theorem 4 | Three units at two visits, three states in a circle: a strict peak at `a = b = c = s_j`. | visits | `numberOfPeaks_circle`, `numberOfPeaks_infinite` | `NumberOfPeaksCircle` | – |

("Rests on (K3)" in the rows for `e^x`, `Γ` and `e^(t Q)`: the theorems ask for `Good L`, a structure as `numberOfPeaks_structure` finds it from (K3) and (K4) together. In Theorem 3 (c) the hypothesis on the closed part `B` follows from the page's "highest limit"; that step is not in Lean.)

There is a structure in which all of Theorem 2 holds, given (K3) and (K4): `numberOfPeaks_structure`. The definable sets are Mathlib's `Set.Definable`, with real numbers for parameters.

**What differs from the page.** Theorem 4 is proven for *every* `j ≥ 1`, where the page has "from some one on", by a shorter way: the sum of the three chances is `1 + 2 e^(-σ/2) cos ω`, and the mean of the logs is no higher than the log of the mean. It needs no limit. Theorem 2, 5 is proven through limits of matrices with a
basis of eigenvectors and not through Newton's interpolation.

**Not a theorem here:** the table of the models, which says of each likelihood that it is made of the functions of Theorem 2. That each row of the table is so has been read and not proven in Lean.

**Tried against the package.** The chances and the log-likelihood of Theorem 4 against `PanelMultiState`, at 300 random sets of intensities: the largest relative difference was 5e-16. At `s_1`, `s_2` and `s_3` each of 2,000 points at the distance 0.02 is lower.

**Found wrong on the page:** nothing.
