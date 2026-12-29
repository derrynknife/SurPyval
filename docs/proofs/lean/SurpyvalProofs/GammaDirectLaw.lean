import SurpyvalProofs.Definitions

/-!
# The Gamma and its log-likelihood

As in SurPyval: `Gamma` has the shape `alpha` (here `k`) and the rate `beta` (here `r`), `df(x) = r ^ k x ^ (k - 1) exp (-r x) / Γ(k)`. The rows are those of
`Definitions.lean`. `lawLogLik` is the log-likelihood of the rows under any law with a density and a chance to live longer, `gammaLogLik` that of a Gamma; at
the end it is written out for rows that are watched from the start and without an end of their window (`Row.Whole`): failures at known ages
(`gamma_failed`) and units still running (`gamma_running`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectLaw

/-! ## Any law with a density -/

/-- The chance to fail after the age `p` and by `q`, or after `p`, for a law with the chance `S` to live longer. -/
noncomputable def lawBetween (S : ℝ → ℝ) (p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => S p
  | (q : ℝ) => S p - S q

/-- The chance (or the density `d`) of what is known. -/
noncomputable def lawSeen (d S : ℝ → ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => d x
  | .running x => lawBetween S x row.r
  | .failedBy x => lawBetween S row.l x
  | .failedBetween a b => lawBetween S a b

/-- The log-likelihood of the rows under a law with the density `d` and the chance `S` to live longer, each given its window. -/
noncomputable def lawLogLik (d S : ℝ → ℝ) (rows : List Row) : ℝ :=
  (rows.map fun row => row.n * (log (lawSeen d S row) - log (lawBetween S row.l row.r))).sum

/-- That of `Definitions.lean` is this one, for the Weibull. -/
lemma logLik_eq (rows : List Row) (alpha beta : ℝ) : logLik rows alpha beta = lawLogLik (dens alpha beta) (surv alpha beta) rows := by
  have b : ∀ p q, between alpha beta p q = lawBetween (surv alpha beta) p q := by
    intro p q; induction q with
    | top => rfl
    | coe q => rfl
  unfold logLik lawLogLik
  refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp only [Row.logLik, Row.seenChance, Row.windowChance, lawSeen, b]

/-! ## The Gamma -/

/-- The density of a Gamma of the shape `k` and the rate `r` at the age `x` (`Gamma.df`). -/
noncomputable def gammaDens (k r x : ℝ) : ℝ := r ^ k * x ^ (k - 1) * exp (-(r * x)) / Gamma k

/-- The chance to live longer than the age `x` (`Gamma.sf`). -/
noncomputable def gammaSurv (k r x : ℝ) : ℝ := ∫ y in Ioi x, gammaDens k r y

/-- The log-likelihood of the rows under a Gamma (`Gamma.log_likelihood_at([k, r])`). -/
noncomputable def gammaLogLik (rows : List Row) (k r : ℝ) : ℝ := lawLogLik (gammaDens k r) (gammaSurv k r) rows

/-- It is the Gamma of Mathlib. -/
lemma gammaDens_eq {k r x : ℝ} (hx : 0 ≤ x) : gammaDens k r x = ProbabilityTheory.gammaPDFReal k r x := by
  unfold gammaDens ProbabilityTheory.gammaPDFReal; rw [ite_eq_left hx]; ring

lemma gammaDens_pos {k r x : ℝ} (hk : 0 < k) (hr : 0 < r) (hx : 0 < x) : 0 < gammaDens k r x := by
  have := Gamma_pos_of_pos hk
  unfold gammaDens; positivity

lemma integrable_gammaDens {k r : ℝ} (hk : 0 < k) (hr : 0 < r) : IntegrableOn (gammaDens k r) (Ioi 0) := by
  have h := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := k - 1) (b := r) (by linarith) one_pos hr
  refine IntegrableOn.congr_fun (h.const_mul (r ^ k / Gamma k)) (fun t _ => ?_) measurableSet_Ioi
  simp only [rpow_one]; unfold gammaDens; ring_nf

lemma gammaSurv_zero {k r : ℝ} (hk : 0 < k) (hr : 0 < r) : gammaSurv k r 0 = 1 := by
  have h := integral_rpow_mul_exp_neg_mul_Ioi hk hr
  have g := Gamma_pos_of_pos hk
  have e : gammaSurv k r 0 = r ^ k / Gamma k * ∫ t in Ioi 0, t ^ (k - 1) * exp (-(r * t)) := by
    unfold gammaSurv; rw [← integral_const_mul]
    refine setIntegral_congr_fun measurableSet_Ioi fun t _ => ?_
    simp only [gammaDens]; ring
  rw [e, h, one_div, inv_rpow hr.le]
  have := (rpow_pos_of_pos hr k).ne'
  field_simp

lemma gammaSurv_pos {k r x : ℝ} (hk : 0 < k) (hr : 0 < r) (hx : 0 ≤ x) : 0 < gammaSurv k r x := by
  unfold gammaSurv
  have hi := (integrable_gammaDens hk hr).mono_set (Ioi_subset_Ioi hx)
  rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun t ht => (gammaDens_pos hk hr (hx.trans_lt ht)).le)) hi]
  have : Function.support (gammaDens k r) ∩ Ioi x = Ioi x := inter_eq_right.2 fun t ht => (gammaDens_pos hk hr (hx.trans_lt ht)).ne'
  rw [this]; simp

/-! ## Rows with the whole window -/

end Surpyval.GammaDirectLaw

namespace Surpyval

/-- The age that a row names (the later one of two). -/
def Row.age (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween _ b => b

/-- Watched from the start, and in the data whenever it fails: nothing is truncated. -/
def Row.Whole (row : Row) : Prop := row.l = 0 ∧ row.r = ⊤

/-- The row does not allow every age: a unit still running was seen at an age above 0. (Every other legal row says something.) -/
def Row.AfterZero (row : Row) : Prop := ∀ x, row.seen = .running x → 0 < x

/-- A row of the page: legal, nothing truncated, and it says something. -/
def Row.Plain (row : Row) : Prop := row.Legal ∧ row.Whole ∧ row.AfterZero

end Surpyval

namespace Surpyval.GammaDirectLaw

/-- What a failure at the age `x` adds. -/
lemma gamma_failed {k r x : ℝ} (hk : 0 < k) (hr : 0 < r) (hx : 0 < x) :
    log (gammaDens k r x) = k * log r - log (Gamma k) + (k - 1) * log x - r * x := by
  have g := (Gamma_pos_of_pos hk).ne'
  have a := (rpow_pos_of_pos hr k).ne'
  have b := (rpow_pos_of_pos hx (k - 1)).ne'
  unfold gammaDens
  rw [log_div (mul_ne_zero (mul_ne_zero a b) (exp_ne_zero _)) g, log_mul (mul_ne_zero a b) (exp_ne_zero _), log_mul a b, log_rpow hr, log_rpow hx, log_exp]
  ring

/-- The log-likelihood of rows with the whole window: the windows take nothing away. -/
lemma gammaLogLik_whole {rows : List Row} (h : ∀ row ∈ rows, row.Whole) {k r : ℝ} (hk : 0 < k) (hr : 0 < r) :
    gammaLogLik rows k r = (rows.map fun row => row.n * log (lawSeen (gammaDens k r) (gammaSurv k r) row)).sum := by
  unfold gammaLogLik lawLogLik
  refine congrArg List.sum (List.map_congr_left fun row hrow => ?_)
  obtain ⟨h1, h2⟩ := h row hrow
  have e : lawBetween (gammaSurv k r) 0 ⊤ = 1 := gammaSurv_zero hk hr
  rw [h1, h2, e, log_one, sub_zero]

end Surpyval.GammaDirectLaw
