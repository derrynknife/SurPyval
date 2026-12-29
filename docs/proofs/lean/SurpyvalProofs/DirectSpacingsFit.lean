import Mathlib
import SurpyvalProofs.DirectSpacingsRows

/-!
# The product of spacings of seven families

`docs/proofs/direct_moments_and_spacings.rst`, Theorem 5. `Data.measure` is the log of the product of spacings as the package has it (`how="MPS"`; its own measure is minus
this over the number of units), for any distribution function `F` and density `f`. The seven families are `Family`, each with the
distribution function of the package (`weibull_ff` and the others say so).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.DirectSpacingsFit

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsNewton Surpyval.DirectSpacingsRows

/-! ## The data and the measure -/

/-- The data: the different ages of the failures in order, how many failed at each, and the censored units, `true` for one still
running and `false` for one found failed, with the number of each. -/
structure Data where
  k : ℕ
  x : Fin (k + 1) → ℝ
  n : Fin (k + 1) → ℕ
  C : Type
  [fin : Fintype C]
  age : C → ℝ
  runs : C → Bool
  m : C → ℝ
  ordered : StrictMono x
  some_failed : ∀ j, 1 ≤ n j
  some_seen : ∀ c, 0 < m c

attribute [instance] Data.fin

variable (d : Data)

/-- The log of the product of spacings, for the distribution function `F` and the density `f`. -/
noncomputable def Data.measure (F f : ℝ → ℝ) : ℝ :=
  log (F (d.x 0)) + ∑ j : Fin d.k, log (F (d.x j.succ) - F (d.x j.castSucc)) + log (1 - F (d.x (Fin.last d.k))) +
    ∑ j, ((d.n j : ℝ) - 1) * log (f (d.x j)) +
    ∑ c, d.m c * if d.runs c then log (1 - F (d.age c)) else log (F (d.age c))

/-- What Theorem 5 asks of them: failures at two different ages, or two or more at one age and a unit found failed before
it or still running after it. -/
def Data.Enough : Prop :=
  1 ≤ d.k ∨ d.k = 0 ∧ 2 ≤ d.n 0 ∧
    ∃ c, d.runs c = true ∧ d.x 0 < d.age c ∨ d.runs c = false ∧ d.age c < d.x 0

/-! ## The seven families -/

/-- A family: the law of `(u - mu) / sigma`, where `u` is the age, or its log. -/
structure Family where
  law : Law
  logs : Bool

/-- The age, or its log. -/
noncomputable def Family.line (D : Family) (x : ℝ) : ℝ := if D.logs then log x else x
/-- The slope of that. -/
noncomputable def Family.dline (D : Family) (x : ℝ) : ℝ := if D.logs then 1 / x else 1
/-- Its distribution function and density, by a place and a spread. -/
noncomputable def Family.ff (D : Family) (mu sigma x : ℝ) : ℝ := D.law.F ((D.line x - mu) / sigma)
noncomputable def Family.df (D : Family) (mu sigma x : ℝ) : ℝ := D.law.phi ((D.line x - mu) / sigma) / sigma * D.dline x

/-- A life has ages above 0. -/
def Family.Fits (D : Family) : Prop := D.logs = true → (∀ j, 0 < d.x j) ∧ ∀ c, 0 < d.age c

/-- The measure at `(a, b)`: `mu = a / b` and `sigma = 1 / b`. -/
noncomputable def measureAt (D : Family) (p : ℝ × ℝ) : ℝ := d.measure (D.ff (p.1 / p.2) (1 / p.2)) (D.df (p.1 / p.2) (1 / p.2))

/-! ## It is a log-likelihood -/

/-- The made-up rows: the tied failures, one unit between each two neighbours, one found failed at the first age, one still running at the
last, and the censored units. -/
noncomputable def rows (D : Family) : Fin (d.k + 1) ⊕ Fin d.k ⊕ Bool ⊕ d.C → Known
  | .inl j => .failedAt (D.line (d.x j))
  | .inr (.inl j) => .failedBetween (D.line (d.x j.castSucc)) (D.line (d.x j.succ))
  | .inr (.inr (.inl false)) => .failedBy (D.line (d.x 0))
  | .inr (.inr (.inl true)) => .running (D.line (d.x (Fin.last d.k)))
  | .inr (.inr (.inr c)) => if d.runs c then .running (D.line (d.age c)) else .failedBy (D.line (d.age c))

noncomputable def weights : Fin (d.k + 1) ⊕ Fin d.k ⊕ Bool ⊕ d.C → ℝ
  | .inl j => (d.n j : ℝ) - 1
  | .inr (.inl _) => 1
  | .inr (.inr (.inl _)) => 1
  | .inr (.inr (.inr c)) => d.m c

lemma line_lt {D : Family} {x y : ℝ} (h : D.logs = true → 0 < x) (hxy : x < y) : D.line x < D.line y := by
  unfold Family.line
  split_ifs with hl
  · exact log_lt_log (h hl) hxy
  · exact hxy

lemma dline_pos {D : Family} {x : ℝ} (h : D.logs = true → 0 < x) : 0 < D.dline x := by
  unfold Family.dline
  split_ifs with hl
  · exact one_div_pos.2 (h hl)
  · exact one_pos

/-- The place, and what a density by the age has more. -/
lemma measure_eq {D : Family} (hf : D.Fits d) {p : ℝ × ℝ} (hp : p ∈ Dom) :
    measureAt d D p = ell D.law (weights d) (rows d D) p + ∑ j, ((d.n j : ℝ) - 1) * log (D.dline (d.x j)) := by
  have hb : 0 < p.2 := hp
  have e : ∀ x, D.ff (p.1 / p.2) (1 / p.2) x = D.law.F (p.2 * D.line x - p.1) := fun x => by
    unfold Family.ff; congr 1; field_simp
  have e' : ∀ j, log (D.df (p.1 / p.2) (1 / p.2) (d.x j)) =
      (log p.2 + D.law.h (p.2 * D.line (d.x j) - p.1)) + log (D.dline (d.x j)) := fun j => by
    have hd := dline_pos (D := D) (x := d.x j) fun h => (hf h).1 j
    have hφ := D.law.phi_pos (p.2 * D.line (d.x j) - p.1)
    rw [Family.df, show (D.line (d.x j) - p.1 / p.2) / (1 / p.2) = p.2 * D.line (d.x j) - p.1 by field_simp,
      div_div_eq_mul_div, div_one, log_mul (by positivity) hd.ne', log_mul hφ.ne' hb.ne', Law.phi, log_exp]
    ring
  have eS : ∀ w, 1 - D.law.F w = D.law.S w := fun w => by linarith [D.law.F_add_S w]
  have ec : ∀ c, (d.m c * if d.runs c = true then log (1 - D.law.F (p.2 * D.line (d.age c) - p.1))
      else log (D.law.F (p.2 * D.line (d.age c) - p.1))) =
      d.m c * (if d.runs c = true then Known.running (D.line (d.age c)) else .failedBy (D.line (d.age c))).val D.law p := fun c => by
    split_ifs <;> simp [Known.val, eS]
  simp only [measureAt, Data.measure, e, e', ec]
  simp only [ell, Fintype.sum_sum_type, rows, weights, Fintype.sum_bool, Known.val, eS, one_mul, mul_add, Finset.sum_add_distrib]
  ring

lemma rows_held {D : Family} (hf : D.Fits d) (h : d.Enough) : Held (weights d) (rows d D) := by
  have hx : ∀ j, D.logs = true → 0 < d.x j := fun j hl => (hf hl).1 j
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro (j | j | (_ | _) | c)
    · trivial
    · exact line_lt (hx _) (d.ordered (Fin.castSucc_lt_succ))
    · trivial
    · trivial
    · simp only [rows]; split_ifs <;> trivial
  · rintro (j | j | j | c)
    · have : (1 : ℝ) ≤ d.n j := by exact_mod_cast d.some_failed j
      exact sub_nonneg.2 this
    · exact zero_le_one
    · exact zero_le_one
    · exact (d.some_seen c).le
  · rcases h with h | ⟨-, h, -⟩
    · exact ⟨.inr (.inl ⟨0, h⟩), one_pos, trivial⟩
    · have : (2 : ℝ) ≤ d.n 0 := by exact_mod_cast h
      exact ⟨.inl 0, by simp only [weights]; linarith, trivial⟩
  · rcases h with h | ⟨h0, -, c, ⟨hr, hc⟩ | ⟨hr, hc⟩⟩
    · refine ⟨.inr (.inr (.inl true)), .inr (.inr (.inl false)), _, _, rfl, rfl, one_pos, one_pos, ?_⟩
      exact line_lt (hx _) (d.ordered (by
        rw [Fin.lt_def]; simp only [Fin.val_zero, Fin.val_last]; omega))
    · refine ⟨.inr (.inr (.inr c)), .inr (.inr (.inl false)), D.line (d.age c), _, by simp [rows, hr], rfl, d.some_seen c, one_pos, ?_⟩
      exact line_lt (hx _) hc
    · have hl : Fin.last d.k = 0 := by ext; simp [h0]
      refine ⟨.inr (.inr (.inl true)), .inr (.inr (.inr c)), _, D.line (d.age c), rfl, by simp [rows, hr], one_pos, d.some_seen c, ?_⟩
      rw [hl]
      exact line_lt (fun hl => (hf hl).2 c) hc

/-- A hill stays one if what is added is a constant, and it only has to be so where the parameters are. -/
lemma hill_congr {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {f g : E → ℝ} {O : Set E} (h : Hill f O) (k : ℝ)
    (hg : ∀ x ∈ O, g x = f x + k) : Hill g O where
  opened := h.opened
  convex := h.convex
  smooth := (h.smooth.add contDiffOn_const).congr hg
  bends x hx v hv := by
    have e1 : ∀ y ∈ O, D1 g y = D1 f y := fun y hy => by
      have : g =ᶠ[𝓝 y] fun x => f x + k := by filter_upwards [h.opened.mem_nhds hy] using hg
      change fderiv ℝ g y = fderiv ℝ f y
      rw [this.fderiv_eq, fderiv_add_const]
    have e2 : D2 g x = D2 f x := by
      have : fderiv ℝ g =ᶠ[𝓝 x] fderiv ℝ f := by filter_upwards [h.opened.mem_nhds hx] using e1
      exact this.fderiv_eq
    rw [e2]; exact h.bends x hx v hv
  held x hx := by
    have : {y | y ∈ O ∧ g x ≤ g y} = {y | y ∈ O ∧ f x ≤ f y} := by
      ext y
      constructor
      · rintro ⟨h1, h2⟩; rw [hg x hx, hg y h1] at h2; exact ⟨h1, by linarith⟩
      · rintro ⟨h1, h2⟩; exact ⟨h1, by rw [hg x hx, hg y h1]; linarith⟩
    rw [this]; exact h.held x hx

/-- **Theorem 5** of direct_moments_and_spacings.rst, for any family of a law whose log density has a second slope below 0. On data with failures at two different ages,
or two or more at one age and a unit found failed before it or still running after it, the matrix of second slopes of the
log of the product of spacings in `a = mu / sigma` and `b = 1 / sigma` is below 0 in every direction at every `b > 0`. There is one best answer. Newton's steps,
halved until `b > 0` and enough is gained, converge to it from any start; and from some step on the whole step is
taken, and the distance after it is at most a constant times the square of that before. -/
theorem spacings_newton {D : Family} (hf : D.Fits d) (h : d.Enough) :
    (∀ p ∈ Dom, ∀ v ≠ 0, fderiv ℝ (fderiv ℝ (measureAt d D)) p v v < 0) ∧
    ∃ best ∈ Dom, (∀ p ∈ Dom, p ≠ best → measureAt d D p < measureAt d D best) ∧ ∀ start ∈ Dom,
      Tendsto (fun i => (next (measureAt d D) Dom)^[i] start) atTop (𝓝 best) ∧
      ∃ c, ∀ᶠ i in atTop, halvings (measureAt d D) Dom ((next (measureAt d D) Dom)^[i] start) = 0 ∧
        ‖(next (measureAt d D) Dom)^[i + 1] start - best‖ ≤ c * ‖(next (measureAt d D) Dom)^[i] start - best‖ ^ 2 := by
  have H : Hill (measureAt d D) Dom := hill_congr (rows_hill (K := D.law) (rows_held d hf h)) _ fun p hp => measure_eq d hf hp
  exact ⟨H.bends, halved_newton_arrives H ⟨(0, 1), (one_pos : (0 : ℝ) < 1)⟩⟩

/-- The same answer by the place and the spread: there is one best member of the family. -/
theorem spacings_one_best {D : Family} (hf : D.Fits d) (h : d.Enough) :
    ∃ mu sigma, 0 < sigma ∧ ∀ mu' sigma', 0 < sigma' → (mu', sigma') ≠ (mu, sigma) →
      d.measure (D.ff mu' sigma') (D.df mu' sigma') < d.measure (D.ff mu sigma) (D.df mu sigma) := by
  obtain ⟨-, best, hb, hu, -⟩ := spacings_newton d hf h
  have hb' : 0 < best.2 := hb
  refine ⟨best.1 / best.2, 1 / best.2, by positivity, fun mu' sigma' hs hne => ?_⟩
  have := hu (mu' / sigma', 1 / sigma') (show 0 < 1 / sigma' by positivity) fun e => hne ?_
  · simpa [measureAt, hs.ne'] using this
  · rw [← e]; ext
    · simp only; field_simp
    · simp only; field_simp

/-! ## The laws -/

/-- A law from its distribution function. -/
lemma of_cdf {h G : ℝ → ℝ} (hG : ∀ w, HasDerivAt G (exp (h w)) w) (l0 : Tendsto G atBot (𝓝 0)) (l1 : Tendsto G atTop (𝓝 1)) :
    Integrable (fun w => exp (h w)) ∧ ∫ w, exp (h w) = 1 := by
  have hl := Law.integrable_left hG (fun w => (exp_pos _).le) l0 0
  have hr : IntegrableOn (fun w => exp (h w)) (Ioi 0) := by
    refine integrableOn_Ioi_deriv_of_nonneg' (fun w _ => hG w) (fun w _ => (exp_pos _).le) l1
  have hi : Integrable (fun w => exp (h w)) := by
    rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]; exact hl.union hr
  exact ⟨hi, by rw [integral_of_hasDerivAt_of_tendsto hG hi l0 l1, sub_zero]⟩

lemma F_of_cdf (K : Law) {G : ℝ → ℝ} (hG : ∀ w, HasDerivAt G (K.phi w) w) (l0 : Tendsto G atBot (𝓝 0)) (w : ℝ) : K.F w = G w := by
  rw [Law.F, integral_Iic_of_hasDerivAt_of_tendsto' (fun x _ => hG x) K.integrable_phi.integrableOn l0, sub_zero]

lemma smallest_slope (w : ℝ) : HasDerivAt (fun w => 1 - exp (-exp w)) (exp (w - exp w)) w := by
  have h : HasDerivAt (fun w => -exp w) (-exp w) w := (hasDerivAt_exp w).neg
  exact ((h.exp).const_sub 1).congr_deriv (by rw [sub_eq_add_neg, exp_add]; ring)

/-- The smallest extreme value: a Weibull's log age, and a Gumbel. -/
noncomputable def smallest : Law where
  h w := w - exp w
  h1 w := 1 - exp w
  h2 w := -exp w
  smooth := contDiff_id.sub contDiff_exp
  d1 w := (hasDerivAt_id w).sub (hasDerivAt_exp w)
  d2 w := ((hasDerivAt_exp w).const_sub 1)
  bends w := neg_neg_of_pos (exp_pos w)
  whole := (of_cdf (G := fun w => 1 - exp (-exp w))
    smallest_slope
    (by have := (tendsto_exp_atBot.neg.rexp).const_sub 1; simpa using this)
    (by simpa using (tendsto_exp_neg_atTop_nhds_zero.comp tendsto_exp_atTop).const_sub 1)).1
  one := (of_cdf (G := fun w => 1 - exp (-exp w))
    smallest_slope
    (by have := (tendsto_exp_atBot.neg.rexp).const_sub 1; simpa using this)
    (by simpa using (tendsto_exp_neg_atTop_nhds_zero.comp tendsto_exp_atTop).const_sub 1)).2

lemma smallest_F (w : ℝ) : smallest.F w = 1 - exp (-exp w) :=
  F_of_cdf smallest smallest_slope
    (by have := (tendsto_exp_atBot.neg.rexp).const_sub 1; simpa using this) w

/-- The logistic law. -/
lemma logistic_slope (w : ℝ) : HasDerivAt (fun w => 1 - 1 / (1 + exp w)) (exp (w - 2 * log (1 + exp w))) w := by
  have hp : 0 < 1 + exp w := by positivity
  have h := ((((hasDerivAt_exp w).const_add 1).inv hp.ne')).const_sub 1
  simp only [one_div]
  refine h.congr_deriv ?_
  rw [exp_sub, show 2 * log (1 + exp w) = log ((1 + exp w) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity)]
  ring

lemma logistic_low : Tendsto (fun w => 1 - 1 / (1 + exp w)) atBot (𝓝 0) := by
  have := ((tendsto_exp_atBot.const_add 1).inv₀ (by norm_num)).const_sub 1
  simpa using this

lemma logistic_high : Tendsto (fun w => 1 - 1 / (1 + exp w)) atTop (𝓝 1) := by
  have := ((tendsto_atTop_add_const_left _ 1 tendsto_exp_atTop).inv_tendsto_atTop).const_sub 1
  simpa using this

noncomputable def logistic : Law where
  h w := w - 2 * log (1 + exp w)
  h1 w := 1 - 2 * (1 - 1 / (1 + exp w))
  h2 w := -(2 * exp (w - 2 * log (1 + exp w)))
  smooth := contDiff_id.sub (contDiff_const.mul ((contDiff_const.add contDiff_exp).log fun w => by positivity))
  d1 w := by
    have hp : 0 < 1 + exp w := by positivity
    refine ((hasDerivAt_id w).sub ((((hasDerivAt_exp w).const_add 1).log hp.ne').const_mul 2)).congr_deriv ?_
    field_simp
    ring
  d2 w := (((logistic_slope w).const_mul 2).const_sub 1)
  bends w := by have := exp_pos (w - 2 * log (1 + exp w)); linarith
  whole := (of_cdf logistic_slope logistic_low logistic_high).1
  one := (of_cdf logistic_slope logistic_low logistic_high).2

lemma logistic_F (w : ℝ) : logistic.F w = 1 / (1 + exp (-w)) := by
  rw [F_of_cdf logistic logistic_slope logistic_low w, exp_neg]
  field_simp
  ring

/-- The normal law. -/
noncomputable def normal : Law where
  h w := -(1 / 2) * w ^ 2 - log (√(2 * π))
  h1 w := -w
  h2 _ := -1
  smooth := (contDiff_const.mul (contDiff_id.pow 2)).sub contDiff_const
  d1 w := ((((hasDerivAt_id w).pow 2).const_mul (-(1 / 2))).sub_const _).congr_deriv (by simp)
  d2 w := hasDerivAt_neg w
  bends _ := by norm_num
  whole := by
    simp only [exp_sub]
    exact (integrable_exp_neg_mul_sq (b := 1 / 2) (by norm_num)).div_const _
  one := by
    have hp : 0 < √(2 * π) := by positivity
    simp only [exp_sub, exp_log hp]
    rw [integral_div, integral_gaussian, show π / (1 / 2) = 2 * π by ring, div_self hp.ne']

/-- The seven families. -/
noncomputable def Weibull : Family := ⟨smallest, true⟩
noncomputable def Gumbel : Family := ⟨smallest, false⟩
noncomputable def GumbelLEV : Family := ⟨smallest.mirror, false⟩
noncomputable def LogLogistic : Family := ⟨logistic, true⟩
noncomputable def Logistic : Family := ⟨logistic, false⟩
noncomputable def LogNormal : Family := ⟨normal, true⟩
noncomputable def Normal : Family := ⟨normal, false⟩

lemma power {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) : exp ((log x - log alpha) / (1 / beta)) = (x / alpha) ^ beta := by
  rw [rpow_def_of_pos (div_pos hx ha), log_div hx.ne' ha.ne']; congr 1; field_simp

/-- Each has the distribution function of the package. A Weibull's `mu` is `log alpha` and its `sigma` is `1 / beta`; so are a LogLogistic's. -/
theorem weibull_ff {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) :
    Weibull.ff (log alpha) (1 / beta) x = 1 - exp (-(x / alpha) ^ beta) := by
  simp only [Family.ff, Weibull, Family.line, ite_true, smallest_F, power ha hx]

theorem loglogistic_ff {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) :
    LogLogistic.ff (log alpha) (1 / beta) x = 1 / (1 + (x / alpha) ^ (-beta)) := by
  simp only [Family.ff, LogLogistic, Family.line, ite_true, logistic_F]
  rw [exp_neg, power ha hx, rpow_neg (by positivity)]

theorem gumbel_ff (mu sigma x : ℝ) : Gumbel.ff mu sigma x = 1 - exp (-exp ((x - mu) / sigma)) := by
  simp [Family.ff, Gumbel, Family.line, smallest_F]

theorem gumbel_lev_ff (mu sigma x : ℝ) : GumbelLEV.ff mu sigma x = exp (-exp (-((x - mu) / sigma))) := by
  have h := smallest.mirror.F_eq ((x - mu) / sigma)
  have h2 := smallest.S_eq (-((x - mu) / sigma))
  rw [neg_neg] at h2
  have h3 := smallest.F_add_S (-((x - mu) / sigma))
  rw [smallest_F] at h3
  simp only [Family.ff, GumbelLEV, Family.line, Bool.false_eq_true, ite_false]
  linarith

theorem logistic_ff (mu sigma x : ℝ) : Logistic.ff mu sigma x = 1 / (1 + exp (-((x - mu) / sigma))) := by
  simp [Family.ff, Logistic, Family.line, logistic_F]

/-- The share below `(x - mu) / sigma` of the standard normal law. -/
theorem normal_ff (mu sigma x : ℝ) :
    Normal.ff mu sigma x = ∫ w in Iic ((x - mu) / sigma), exp (-w ^ 2 / 2) / √(2 * π) := by
  have hp : 0 < √(2 * π) := by positivity
  simp only [Family.ff, Normal, Family.line, Bool.false_eq_true, ite_false, Law.F]
  refine setIntegral_congr_fun measurableSet_Iic fun w _ => ?_
  simp only [Law.phi, normal, exp_sub, exp_log hp]
  congr 2; ring

theorem lognormal_ff (mu sigma x : ℝ) : LogNormal.ff mu sigma x = Normal.ff mu sigma (log x) := by
  simp [Family.ff, LogNormal, Normal, Family.line]

end Surpyval.DirectSpacingsFit

#print axioms Surpyval.DirectSpacingsFit.spacings_newton
#print axioms Surpyval.DirectSpacingsFit.spacings_one_best
#print axioms Surpyval.DirectSpacingsFit.weibull_ff
#print axioms Surpyval.DirectSpacingsFit.loglogistic_ff
#print axioms Surpyval.DirectSpacingsFit.gumbel_ff
#print axioms Surpyval.DirectSpacingsFit.gumbel_lev_ff
#print axioms Surpyval.DirectSpacingsFit.logistic_ff
#print axioms Surpyval.DirectSpacingsFit.normal_ff
#print axioms Surpyval.DirectSpacingsFit.lognormal_ff
