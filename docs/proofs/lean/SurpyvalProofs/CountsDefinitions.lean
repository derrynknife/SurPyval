import Mathlib

/-!
# Counts: the rows, the laws and the likelihood

What the theorems of `docs/proofs/counts.rst` are about. A unit's count is `y = k - 1`, the trials that it survived, where `k = 1, 2, ...` is the trial of its failure as SurPyval's `Geometric`, `NegativeBinomial` and
`BetaGeometric` have it. (A `Poisson` has `y` itself.)

* A law is its *mass function* `f : ℕ → ℝ`. The masses may add up to less than 1: what is missing is the chance that the unit never fails, as in the edge laws `neverOr w`.
* `chance f s b` is the chance that `y` is from `s` to `b`: a finite sum, and without an end (`b = ⊤`) one less a finite sum. `chance_top_eq_tsum`: for a law whose masses add up to 1 it is the sum of the masses from `s` on.
* `Row` is a line of the data. In SurPyval's words, with the count `k`: a failure on trial `k` is `s = b = k - 1`; a unit still running after trial `k` is `s = k`, `b = ⊤`; one found failed by `k` is `s = 0`, `b = k - 1`; one that failed
  after `l` and by `r` is `s = l`, `b = r - 1`. The window is `e = tl` (0 without one) and `d = tr - 1` (`⊤` without one).
* `lik rows f` is the likelihood, a product of powers. It is 0 where some row is impossible, so that `lik rows f ≤ lik rows g` is right for edge laws too, where `Real.log 0 = 0` would not be. `counts_log_lik`: its log is the log-likelihood where every
  row is possible.
-/

open Real Set Filter Topology Finset

namespace Surpyval.CountsDefinitions

/-! ## Laws and rows -/

/-- The chance that the count is from `s` to `b`, under the law with the masses `f`. -/
noncomputable def chance (f : ℕ → ℝ) (s : ℕ) : ℕ∞ → ℝ
  | ⊤ => 1 - ∑ y ∈ range s, f y
  | (b : ℕ) => ∑ y ∈ Icc s b, f y

/-- One line of the data: `n` units whose count is known to be from `s` to `b`, each in the data only because its count was from `e` to `d`. -/
structure Row where
  /-- the least that the count can be -/
  s : ℕ
  /-- the most that it can be, `⊤` for no end -/
  b : ℕ∞
  /-- the first count of the window; `0` without late entry -/
  e : ℕ := 0
  /-- the last count of the window; `⊤` without an end -/
  d : ℕ∞ := ⊤
  /-- how many units, or a weight -/
  n : ℝ

/-- The rows that make sense and say something: a weight above 0, the range in the window, and not all of it. -/
structure Row.Legal (r : Row) : Prop where
  weight : 0 < r.n
  start : r.e ≤ r.s
  order : (r.s : ℕ∞) ≤ r.b
  stop : r.b ≤ r.d
  tells : r.e < r.s ∨ r.b < r.d

/-- No window: watched from the start, and in the data whatever became of it. -/
def Row.Plain (r : Row) : Prop := r.e = 0 ∧ r.d = ⊤

/-- The row *ends*. -/
def Row.Ends (r : Row) : Prop := r.b < ⊤

/-- The row *starts late*. -/
def Row.StartsLate (r : Row) : Prop := 1 ≤ r.s

/-- The chance of what is known, given the window. -/
noncomputable def Row.share (r : Row) (f : ℕ → ℝ) : ℝ := chance f r.s r.b / chance f r.e r.d

/-- The likelihood of the data. -/
noncomputable def lik (rows : List Row) (f : ℕ → ℝ) : ℝ := (rows.map fun r => r.share f ^ r.n).prod

/-- The log-likelihood of the data (`model.log_likelihood`), for laws under which every row is possible. -/
noncomputable def logLik (rows : List Row) (f : ℕ → ℝ) : ℝ := (rows.map fun r => r.n * log (r.share f)).sum

/-! ## The families -/

/-- The masses of SurPyval's `Poisson` with the mean `m`. -/
noncomputable def poisson (m : ℝ) (y : ℕ) : ℝ := exp (-m) * m ^ y / y.factorial

/-- The masses of SurPyval's `Geometric`. -/
noncomputable def geometric (p : ℝ) (y : ℕ) : ℝ := p * (1 - p) ^ y

/-- The masses of SurPyval's `NegativeBinomial`: `y` trials survived beside the last. `negBin_eq_gamma` has its usual form. -/
noncomputable def negBin (r p : ℝ) (y : ℕ) : ℝ := p ^ r * ∏ j ∈ range y, ((r + j) * (1 - p) / (j + 1))

/-- The chance to pass trial `j` (the first is 0) under a BetaGeometric whose `a` and `b` have `pi = a / (a + b)` and `theta = 1 / (a + b)`, having passed those before. -/
noncomputable def passes (pi theta : ℝ) (j : ℕ) : ℝ := (1 - pi + j * theta) / (1 + j * theta)

/-- The masses of SurPyval's `BetaGeometric`. `betaGeo_eq_beta` has its usual form. -/
noncomputable def betaGeo (pi theta : ℝ) (y : ℕ) : ℝ := (∏ j ∈ range y, passes pi theta j) * (1 - passes pi theta y)

/-- The edge law `N_w`: the unit fails on its first trial, or, with the chance `w`, never. -/
def neverOr (w : ℝ) (y : ℕ) : ℝ := if y = 0 then 1 - w else 0

/-! ## Checks of the definitions -/

lemma chance_coe (f : ℕ → ℝ) (s b : ℕ) : chance f s (b : ℕ∞) = ∑ y ∈ Icc s b, f y := rfl

lemma chance_top (f : ℕ → ℝ) (s : ℕ) : chance f s ⊤ = 1 - ∑ y ∈ range s, f y := rfl

/-- Everything is certain. -/
lemma chance_all (f : ℕ → ℝ) : chance f 0 ⊤ = 1 := by simp [chance_top]

/-- Where the masses add up to 1, the chance without an end is the sum of the masses from `s` on. -/
lemma chance_top_eq_tsum {f : ℕ → ℝ} (h : HasSum f 1) (s : ℕ) : chance f s ⊤ = ∑' y, f (y + s) := by
  have := h.summable.sum_add_tsum_nat_add s
  rw [h.tsum_eq] at this
  rw [chance_top]; linarith

lemma share_plain {r : Row} (h : r.Plain) (f : ℕ → ℝ) : r.share f = chance f r.s r.b := by
  rw [Row.share, h.1, h.2, chance_all, div_one]

/-- The log of the likelihood is the log-likelihood where every row is possible. -/
theorem counts_log_lik {rows : List Row} {f : ℕ → ℝ} (h : ∀ r ∈ rows, 0 < r.share f) : log (lik rows f) = logLik rows f := by
  induction rows with
  | nil => simp [lik, logLik]
  | cons r rest ih =>
    have hr := h r (by simp)
    have hrest : ∀ r ∈ rest, 0 < r.share f := fun q hq => h q (by simp [hq])
    have pos : 0 < lik rest f := by
      unfold lik
      exact List.prod_pos (by simpa using fun q hq => rpow_pos_of_pos (hrest q hq) _)
    have e1 : lik (r :: rest) f = r.share f ^ r.n * lik rest f := by simp [lik]
    have e2 : logLik (r :: rest) f = r.n * log (r.share f) + logLik rest f := by simp [logLik]
    rw [e1, e2, log_mul (rpow_pos_of_pos hr _).ne' pos.ne', log_rpow hr, ih hrest]

lemma lik_pos {rows : List Row} {f : ℕ → ℝ} (h : ∀ r ∈ rows, 0 < r.share f) : 0 < lik rows f := by
  unfold lik
  exact List.prod_pos (by simpa using fun q hq => rpow_pos_of_pos (h q hq) _)

/-- The masses of the NegativeBinomial in their usual form. -/
theorem negBin_eq_gamma {r p : ℝ} (hr : 0 < r) (y : ℕ) :
    negBin r p y = Gamma (y + r) / (y.factorial * Gamma r) * p ^ r * (1 - p) ^ y := by
  unfold negBin
  induction y with
  | zero => simp [(Gamma_pos_of_pos hr).ne']
  | succ y ih =>
    have hy : (0:ℝ) < y + r := by positivity
    rw [prod_range_succ, ← mul_assoc, ih, Nat.factorial_succ]
    have : ((y + 1 : ℕ) : ℝ) + r = (y + r) + 1 := by push_cast; ring
    rw [this, Gamma_add_one hy.ne']
    have h1 := (Gamma_pos_of_pos hr).ne'
    have h2 : (y.factorial : ℝ) ≠ 0 := by positivity
    have h3 : (y : ℝ) + 1 ≠ 0 := by positivity
    push_cast
    field_simp
    ring

/-- The masses of the BetaGeometric in their usual form, `B(a + 1, b + y) / B(a, b)`. -/
theorem betaGeo_eq_beta {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (y : ℕ) :
    betaGeo (a / (a + b)) (1 / (a + b)) y
      = Gamma (a + 1) * Gamma (b + y) / Gamma (a + 1 + (b + y)) / (Gamma a * Gamma b / Gamma (a + b)) := by
  have hab : 0 < a + b := by positivity
  have hp : ∀ j : ℕ, passes (a / (a + b)) (1 / (a + b)) j = (b + j) / (a + b + j) := by
    intro j
    have : 0 < a + b + j := by positivity
    have h2 : 1 + (j:ℝ) * (1 / (a + b)) = (a + b + j) / (a + b) := by field_simp
    have h3 : 1 - a / (a + b) + (j:ℝ) * (1 / (a + b)) = (b + j) / (a + b) := by field_simp; ring
    rw [passes, h2, h3]; field_simp
  have hprod : ∏ j ∈ range y, passes (a / (a + b)) (1 / (a + b)) j
      = Gamma (b + y) / Gamma b * (Gamma (a + b) / Gamma (a + b + y)) := by
    induction y with
    | zero => simp [(Gamma_pos_of_pos hb).ne', (Gamma_pos_of_pos hab).ne']
    | succ y ih =>
      have h1 : (0:ℝ) < b + y := by positivity
      have h2 : (0:ℝ) < a + b + y := by positivity
      rw [prod_range_succ, ih, hp]
      have e1 : b + ((y + 1 : ℕ) : ℝ) = (b + y) + 1 := by push_cast; ring
      have e2 : a + b + ((y + 1 : ℕ) : ℝ) = (a + b + y) + 1 := by push_cast; ring
      rw [e1, e2, Gamma_add_one h1.ne', Gamma_add_one h2.ne']
      have := (Gamma_pos_of_pos h2).ne'
      have := (Gamma_pos_of_pos hb).ne'
      field_simp
  have h2 : (0:ℝ) < a + b + y := by positivity
  rw [betaGeo, hprod, hp]
  have e2 : a + 1 + (b + (y:ℝ)) = (a + b + y) + 1 := by ring
  rw [e2, Gamma_add_one h2.ne', Gamma_add_one ha.ne']
  have := (Gamma_pos_of_pos h2).ne'
  have := (Gamma_pos_of_pos ha).ne'
  have := (Gamma_pos_of_pos hb).ne'
  have := (Gamma_pos_of_pos hab).ne'
  field_simp
  ring

end Surpyval.CountsDefinitions

#print axioms Surpyval.CountsDefinitions.counts_log_lik
#print axioms Surpyval.CountsDefinitions.negBin_eq_gamma
#print axioms Surpyval.CountsDefinitions.betaGeo_eq_beta
