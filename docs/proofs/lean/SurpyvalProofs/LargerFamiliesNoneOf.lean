import SurpyvalProofs.LargerFamiliesNone
import SurpyvalProofs.LargerFamiliesExpoLimits

/-!
**Theorem 7** of larger_families.rst, for the GeneralizedGamma, and **Theorem 12**, for the ExpoWeibull: below a shape that is given, every member is less
likely than the best power law that stops at the last failure; so if the others are too, there is no best answer.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesNone Surpyval.LargerFamiliesGammaLimits
open Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesTypes
open Surpyval.LargerFamiliesExpoLimits

namespace Surpyval.LargerFamiliesNoneOf

/-! ## The two families at small shapes -/

/-- `∫ e^{x - e^{x / k} / b} dx` from `u ≥ 0` on, for `k ≤ 1`: with `e^x ≤ e^{x / k}` the integral is known. -/
lemma tail_le {k b : ℝ} (hk : 0 < k) (hk1 : k ≤ 1) (hb : 0 < b) {D : ℝ → ℝ} {c : ℝ} (hc : 0 ≤ c) (hD : Integrable D)
    (h : ∀ x, D x ≤ c * exp (x - exp (x / k) / b)) {u : ℝ} (hu : 0 ≤ u) :
    ∫ x in Ici u, D x ≤ b * exp (-(1 / b)) * k * c * exp (-(u / (b * k))) := by
  let F : ℝ → ℝ := fun x => -(b * k * exp (-(exp (x / k) / b)))
  have hd : ∀ x ∈ Ici u, HasDerivAt F (exp (x / k) * exp (-(exp (x / k) / b))) x := fun x _ => by
    have h1 : HasDerivAt (fun x : ℝ => exp (x / k)) (exp (x / k) * (1 / k)) x := ((hasDerivAt_id x).div_const k).exp
    have h2 : HasDerivAt (fun x : ℝ => -(exp (x / k) / b)) (-(exp (x / k) * (1 / k) / b)) x := (h1.div_const b).neg
    exact ((h2.exp.const_mul (b * k)).neg).congr_deriv (by field_simp)
  have lim : Tendsto F atTop (𝓝 0) := by
    have h1 : Tendsto (fun x : ℝ => exp (x / k) / b) atTop atTop := (tendsto_exp_atTop.comp (tendsto_id.atTop_div_const hk)).atTop_div_const hb
    have := ((tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp h1)).const_mul (b * k)).neg
    simpa using this
  have pos : ∀ x ∈ Ioi u, 0 ≤ exp (x / k) * exp (-(exp (x / k) / b)) := fun x _ => by positivity
  have hi := integrableOn_Ioi_deriv_of_nonneg' hd pos lim
  have hv := integral_Ioi_of_hasDerivAt_of_nonneg' hd pos lim
  rw [integral_Ici_eq_integral_Ioi]
  have h1 : ∫ x in Ioi u, D x ≤ ∫ x in Ioi u, c * (exp (x / k) * exp (-(exp (x / k) / b))) := by
    refine setIntegral_mono_on hD.integrableOn (hi.const_mul c) measurableSet_Ioi fun x hx => (h x).trans (mul_le_mul_of_nonneg_left ?_ hc)
    have hx0 : 0 ≤ x := hu.trans (le_of_lt hx)
    rw [← exp_add, exp_le_exp]
    have : x ≤ x / k := by rw [le_div_iff₀ hk]; nlinarith
    linarith
  refine h1.trans ?_
  rw [integral_const_mul, hv]
  simp only [F, zero_sub, neg_neg]
  have h2 : exp (-(exp (u / k) / b)) ≤ exp (-(1 / b)) * exp (-(u / (b * k))) := by
    rw [← exp_add, exp_le_exp]
    have h3 := add_one_le_exp (u / k)
    have e : 1 / b + u / (b * k) = (u / k + 1) / b := by field_simp; ring
    have := div_le_div_of_nonneg_right h3 hb.le
    linarith
  calc c * (b * k * exp (-(exp (u / k) / b))) ≤ c * (b * k * (exp (-(1 / b)) * exp (-(u / (b * k))))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 (by positivity)) hc
    _ = _ := by ring

/-- `-log Γ(1 + k) ≤ γ k`. -/
lemma gamma_ge {k : ℝ} (hk : 0 < k) : -log (Gamma (k + 1)) ≤ eulerMascheroniConstant * k := by
  have hd : HasDerivAt (fun x => log (Gamma x)) (-eulerMascheroniConstant) 1 := by
    have h := hasDerivAt_Gamma_one.log (by rw [Gamma_one]; exact one_ne_zero)
    simpa [Gamma_one] using h
  have h := convexOn_log_Gamma.le_slope_of_hasDerivAt (mem_Ioi.2 one_pos) (mem_Ioi.2 (show 0 < k + 1 by linarith)) (by linarith) hd
  rw [slope_def_field] at h
  simp only [Function.comp, Gamma_one, log_one, sub_zero, add_sub_cancel_right] at h
  rw [le_div_iff₀ hk] at h
  linarith

/-- The GeneralizedGamma's density of `u = k log G`. -/
noncomputable def gD (k u : ℝ) : ℝ := gfamily.dens k (u - k * log k)

lemma gD_eq {k : ℝ} (hk : 0 < k) (u : ℝ) : gD k u = exp (-log (Gamma (k + 1)) + (u - exp (u / k))) := by
  show exp (gc k + gpsi (k, u - k * log k)) = _
  have e : exp ((u - k * log k) / k) = exp (u / k) / k := by
    have : (u - k * log k) / k = u / k - log k := by field_simp
    rw [this, exp_sub, exp_log hk]
  congr 1
  simp only [gc, gpsi, e]
  field_simp; ring

lemma gg_small {k : ℝ} (hk : 0 < k) (hk1 : k ≤ 1) : SmallLaw (gD k) k eulerMascheroniConstant 1 (exp (-1)) := by
  have hi : Integrable (gD k) := by
    have h : Integrable (gfamily.dens k) := by
      have := (gfamily.integrable k hk).const_mul (exp (gfamily.C k))
      refine this.congr (.of_forall fun u => ?_)
      show _ = exp (gfamily.C k + gfamily.psi (k, u))
      rw [exp_add]
    exact h.comp_sub_right _
  have hγ : 0 ≤ eulerMascheroniConstant := by linarith [one_half_lt_eulerMascheroniConstant]
  have hd : ∀ u, gD k u ≤ exp (eulerMascheroniConstant * k) * exp (u - exp (u / k) / 1) := fun u => by
    rw [gD_eq hk, ← exp_add, exp_le_exp, div_one]
    linarith [gamma_ge hk]
  refine ⟨hk, one_pos, exp_pos _, hγ, fun u => exp_pos _, hi, ?_, fun u => ?_, fun u hu => ?_⟩
  · show ∫ u, gfamily.dens k (u - k * log k) = 1
    rw [integral_sub_right_eq_self]; exact gfamily_integral k hk
  · refine (hd u).trans (le_of_eq ?_)
    rw [← exp_add]; congr 1; ring
  · refine (tail_le hk hk1 one_pos (exp_pos _).le hi hd hu).trans (le_of_eq ?_)
    rw [one_div_one]; ring

lemma gD_placed (k ρ a : ℝ) : placed (gfamily.dens k) ρ a = placed (gD k) ρ (a - k * log k) := by
  ext y; simp only [placed, gD]; congr 2; ring

/-- The ExpoWeibull's density of `u = μ z`. -/
noncomputable def eD (k u : ℝ) : ℝ := efamily.dens k (u - k * log k)

lemma eD_eq {k : ℝ} (hk : 0 < k) (u : ℝ) : eD k u = exp ((k - 1) * ell (u / k) + u / k - exp (u / k)) := by
  show exp ((k * log k - k) + epsi (k, u - k * log k)) = _
  have e : (u - k * log k) / k + log k = u / k := by field_simp; ring
  simp only [epsi, e]
  congr 1; ring

lemma ell_ge (z : ℝ) : z - exp z / 2 ≤ ell z := by
  have hv := exp_pos z
  -- `1 - e^{-v} ≥ v e^{-v / 2}`
  have hs := self_le_sinh_iff.2 (show 0 ≤ exp z / 2 by positivity)
  rw [sinh_eq] at hs
  have h1 : exp z * exp (-(exp z / 2)) ≤ 1 - exp (-exp z) := by
    have e1 : exp (exp z / 2) * exp (-(exp z / 2)) = 1 := by rw [← exp_add]; simp
    have e2 : exp (-(exp z / 2)) * exp (-(exp z / 2)) = exp (-exp z) := by rw [← exp_add]; ring_nf
    have := mul_le_mul_of_nonneg_right hs (exp_pos (-(exp z / 2))).le
    nlinarith
  have := log_le_log (by positivity) h1
  rw [log_mul hv.ne' (exp_pos _).ne', log_exp, log_exp] at this
  rw [ell]; linarith

lemma ew_small {k : ℝ} (hk : 0 < k) (hk1 : k ≤ 1) : SmallLaw (eD k) k 0 2 (2 * exp (-(1 / 2))) := by
  have hi : Integrable (eD k) := by
    have h : Integrable (efamily.dens k) := by
      have := (efamily.integrable k hk).const_mul (exp (efamily.C k))
      refine this.congr (.of_forall fun u => ?_)
      show _ = exp (efamily.C k + efamily.psi (k, u))
      rw [exp_add]
    exact h.comp_sub_right _
  have hd : ∀ u, eD k u ≤ 1 * exp (u - exp (u / k) / 2) := fun u => by
    rw [eD_eq hk, one_mul, exp_le_exp]
    have h1 := mul_le_mul_of_nonpos_left (ell_ge (u / k)) (show k - 1 ≤ 0 by linarith)
    have h2 : k * (u / k) = u := by field_simp
    have h3 := mul_pos hk (exp_pos (u / k))
    nlinarith
  refine ⟨hk, two_pos, by positivity, le_rfl, fun u => exp_pos _, hi, ?_, fun u => ?_, fun u hu => ?_⟩
  · show ∫ u, efamily.dens k (u - k * log k) = 1
    rw [integral_sub_right_eq_self]; exact expow_integral k hk
  · refine (hd u).trans (le_of_eq ?_)
    rw [one_mul]; congr 1; ring
  · refine (tail_le hk hk1 two_pos zero_le_one hi hd hu).trans (le_of_eq ?_)
    rw [zero_mul, exp_zero]

lemma eD_placed (k ρ a : ℝ) : placed (efamily.dens k) ρ a = placed (eD k) ρ (a - k * log k) := by
  ext y; simp only [placed, eD]; congr 2; ring

/-! ## The theorems -/

variable {rows : List Row} {m r lam C k : ℝ}

/-- What is asked of the law and the rows, as on the page: it stops at an age `m` at which there are failures, and none later; every range that begins
somewhere begins before `m`; with the slopes, `lam`, that of the failures at `m`, makes them add up to 0 and is below 1; and `r` is the best rate. -/
structure LastLaw (rows : List Row) (m r lam : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  rate_pos : 0 < r
  fits : ∀ row ∈ rows, Fits m row.known
  last : 0 < atLast rows m
  below_one : lam < 1
  zero : (rows.map fun row => row.n * slopeSum m r lam row.known).sum = 0
  rate : r * (rows.map fun row => row.n * slopeAges m r row.known).sum = -fails rows

/-- The shape `k` is small enough: `k ≤ 1`, `b k t ≤ 1` for every row, and `k < k₀ = n_T / (b A) e^{1 - C / A}` with `A = n_T (1 - lam)` and `C` the sum by
weight of `g` and `(1 + t) M` (or more). -/
structure Small (rows : List Row) (m r lam g b M C k : ℝ) : Prop where
  pos : 0 < k
  one : k ≤ 1
  tees : ∀ row ∈ rows, b * k * rowT m r row.known ≤ 1
  big : bigC rows m r g M ≤ C
  below : k < atLast rows m / (b * (atLast rows m * (1 - lam))) * exp (1 - C / (atLast rows m * (1 - lam)))

lemma small_below (L : LastLaw rows m r lam) {D : ℝ → ℝ} {g b M : ℝ} (S : SmallLaw D k g b M) (hs : Small rows m r lam g b M C k) {ρ : ℝ} (hρ : 0 < ρ)
    (a : ℝ) : logLik rows (placed D ρ a) < logLik rows (powerLaw m r) := by
  have h1 := families_small_shapes S L.legal L.rate_pos L.below_one L.fits hs.tees L.zero L.rate hρ a
  have hA : 0 < atLast rows m * (1 - lam) := mul_pos L.last (by linarith [L.below_one])
  have h2 := families_small_enough hs.pos S.hb hA L.last hs.below
  have e : atLast rows m * (1 - lam) / atLast rows m = 1 - lam := by have := L.last.ne'; field_simp
  rw [e] at h2
  have h3 := mul_le_mul_of_nonneg_left (add_le_add_right hs.big (atLast rows m * ((1 - lam) * (log (b * k * (1 - lam)) - 1)))) hs.pos.le
  linarith

lemma power_possible (L : LastLaw rows m r lam) : PossibleD rows (powerLaw m r) := by
  intro row hr
  have h := L.legal row hr
  have hf := L.fits row hr
  have r0 := L.rate_pos
  obtain ⟨known, n⟩ := row
  cases known with
  | failedAt y =>
    show 0 < powerLaw m r y
    rw [powerLaw, ite_eq_left (show y ≤ m from hf)]; positivity
  | running y =>
    show 0 < ∫ z in Ici y, powerLaw m r z
    rw [power_after m r0 hf]; linarith [exp_lt_one_iff.2 (mul_neg_of_pos_of_neg r0 (sub_neg.2 hf))]
  | failedBy y =>
    show 0 < ∫ z in Iic y, powerLaw m r z
    rw [power_upto m r0]; split_ifs <;> positivity
  | failedBetween l z =>
    show 0 < ∫ x in Icc l z, powerLaw m r x
    rw [power_between m r0 h.2 hf]
    split_ifs with hz
    · have := exp_lt_exp.2 (mul_lt_mul_of_pos_left (sub_lt_sub_right h.2 m) r0); linarith
    · linarith [exp_lt_one_iff.2 (mul_neg_of_pos_of_neg r0 (sub_neg.2 hf))]

/-- **Theorem 7** of larger_families.rst: every GeneralizedGamma with `Q > 0` and `k = 1 / Q²` below `k₀` is less likely than the law. -/
theorem ggamma_small_below (L : LastLaw rows m r lam) (hs : Small rows m r lam eulerMascheroniConstant 1 (exp (-1)) C k) {ρ : ℝ} (hρ : 0 < ρ) (a : ℝ) :
    logLik rows (ggamma (a / ρ) (√k / ρ) (1 / √k)) < logLik rows (powerLaw m r) := by
  rw [ggamma_eq_placed hs.pos hρ, gD_placed]
  exact small_below L (gg_small hs.pos hs.one) hs hρ _

/-- **Theorem 7**, the rest: if every other member is less likely than the law too, there is no best answer. (`k₁` is a shape such that every one below it is
small enough.) -/
theorem ggamma_none (L : LastLaw rows m r lam) {k₁ : ℝ} (hk : ∀ k, 0 < k → k < k₁ → Small rows m r lam eulerMascheroniConstant 1 (exp (-1)) C k)
    (others : ∀ mu s Q, 0 < s → (Q ≤ 0 ∨ k₁ ≤ 1 / Q ^ 2) → logLik rows (ggLaw mu s Q) < logLik rows (powerLaw m r)) : ¬∃ g, IsBest GG rows g := by
  rintro ⟨g, hg, hb⟩
  obtain ⟨s, hs, -, hlim⟩ := powerLaw_near m L.rate_pos
  have dens : ∀ g ∈ GG, IsDensity g := fun g hg => ⟨fun y => (gg_laws.pos g hg y).le, gg_laws.integrable g hg, gg_laws.one g hg⟩
  have h1 : logLik rows (powerLaw m r) ≤ logLik rows g :=
    le_of_tendsto' (logLik_tendsto (fun n => dens _ (hs n)) (powerLaw_density m L.rate_pos) hlim (power_possible L)) fun n => hb _ (hs n)
  obtain ⟨mu, σ, Q, hσ, rfl⟩ := hg
  refine absurd h1 (not_le.2 ?_)
  by_cases h : Q ≤ 0 ∨ k₁ ≤ 1 / Q ^ 2
  · exact others mu σ Q hσ h
  · push Not at h
    obtain ⟨hQ, hk1⟩ := h
    have hk0 : 0 < 1 / Q ^ 2 := by positivity
    have e : √(1 / Q ^ 2) = 1 / Q := by rw [sqrt_eq_iff_mul_self_eq hk0.le (by positivity)]; field_simp
    have := ggamma_small_below L (hk _ hk0 hk1) (show 0 < 1 / Q / σ by positivity) (mu * (1 / Q / σ))
    rw [e] at this
    have e2 : ggLaw mu σ Q = ggamma (mu * (1 / Q / σ) / (1 / Q / σ)) (1 / Q / (1 / Q / σ)) (1 / (1 / Q)) := by
      ext y; rw [ggLaw, ite_eq_right hQ.ne']; congr 1 <;> field_simp
    rwa [e2]

/-- **Theorem 12** of larger_families.rst: every ExpoWeibull with `μ` below `k₀` is less likely than the law. -/
theorem expow_small_below (L : LastLaw rows m r lam) (hs : Small rows m r lam 0 2 (2 * exp (-(1 / 2))) C k) {ρ : ℝ} (hρ : 0 < ρ) (a : ℝ) :
    logLik rows (placed (efamily.dens k) ρ a) < logLik rows (powerLaw m r) := by
  rw [eD_placed]
  exact small_below L (ew_small hs.pos hs.one) hs hρ _

/-- **Theorem 12**, the rest: if every other member is less likely than the law too, there is no best answer. -/
theorem expow_none (L : LastLaw rows m r lam) {k₁ : ℝ} (hk : ∀ k, 0 < k → k < k₁ → Small rows m r lam 0 2 (2 * exp (-(1 / 2))) C k)
    (others : ∀ alpha beta mu, 0 < alpha → 0 < beta → 0 < mu → k₁ ≤ mu → logLik rows (expow alpha beta mu) < logLik rows (powerLaw m r)) :
    ¬∃ g, IsBest EW rows g := by
  rintro ⟨g, hg, hb⟩
  obtain ⟨s, hs, hlim⟩ := ew_power_near m L.rate_pos
  have h1 : logLik rows (powerLaw m r) ≤ logLik rows g :=
    le_of_tendsto' (logLik_tendsto (fun n => ew_density (hs n)) (powerLaw_density m L.rate_pos) hlim (power_possible L)) fun n => hb _ (hs n)
  obtain ⟨al, be, mu, ha, hbe, hmu, rfl⟩ := hg
  refine absurd h1 (not_le.2 ?_)
  rcases le_or_gt k₁ mu with h | h
  · exact others al be mu ha hbe hmu h
  · rw [expow_member ha hbe hmu]
    exact expow_small_below L (hk _ hmu h) (mul_pos hmu hbe) _

end Surpyval.LargerFamiliesNoneOf

#print axioms Surpyval.LargerFamiliesNoneOf.ggamma_small_below
#print axioms Surpyval.LargerFamiliesNoneOf.ggamma_none
#print axioms Surpyval.LargerFamiliesNoneOf.expow_small_below
#print axioms Surpyval.LargerFamiliesNoneOf.expow_none
