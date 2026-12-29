import SurpyvalProofs.RegressionsByMomentsClimb
import SurpyvalProofs.RegressionsByMomentsModels
import SurpyvalProofs.TwoLawsLeast

/-!
# LogNormal and LogLogistic regressions by spacings

Theorem 3 of `docs/proofs/regressions_by_moments_two_laws.rst`: the coefficients come from the means or from the
logs, the ages are brought to the covariates 0 with them, and the law with the highest product of spacings is fitted.
The parameters are the place `mu` and the spread `sigma` of the log age; a LogLogistic has `mu = log alpha` and
`sigma = 1 / beta`.
-/

open Real Set Filter Topology Matrix Surpyval
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsShape Surpyval.RegressionsByMomentsSpacings
open Surpyval.RegressionsByMomentsClimb Surpyval.RegressionsByMomentsModels Surpyval.TwoLawsLeast
open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsNewton Surpyval.DirectSpacingsRows Surpyval.DirectSpacingsFit

namespace Surpyval.TwoLawsSpacings

variable {ι : Type*} [Fintype ι] [Nonempty ι] {p : ℕ} {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- `(mu, sigma)` has the highest product of spacings of the ages `y` among the members of the family. -/
def BestMember (D : Family) (n y : ι → ℝ) (mu sigma : ℝ) : Prop :=
  0 < sigma ∧ ∀ mu' sigma', 0 < sigma' →
    sampleMeasure n y (D.ff mu' sigma') (D.df mu' sigma') ≤ sampleMeasure n y (D.ff mu sigma) (D.df mu sigma)

/-- The coefficients from the means or from the logs. -/
def FromEither (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : Prop :=
  SolvesMoments n x z theta ∨ IsLeast n x z theta

/-! ## Two different ages -/

section two
variable {D : Family} {y : ι → ℝ}

lemma at_member {mu sigma : ℝ} (hs : 0 < sigma) :
    sampleAt D n y (mu / sigma, 1 / sigma) = sampleMeasure n y (D.ff mu sigma) (D.df mu sigma) := by
  have h1 : mu / sigma / (1 / sigma) = mu := by field_simp
  have h2 : 1 / (1 / sigma) = sigma := by field_simp
  rw [sampleAt]; simp only [h1, h2]

lemma two_best (hn : ∀ i, 1 ≤ n i) (hy : ∀ i, 0 < y i) {i j : ι} (h : y i ≠ y j) :
    ∃ mu sigma, BestMember D n y mu sigma ∧ (∀ mu' sigma', BestMember D n y mu' sigma' → mu' = mu ∧ sigma' = sigma) ∧
      ∀ start ∈ Dom, Tendsto (fun k => (next (sampleAt D n y) Dom)^[k] start) atTop (𝓝 (mu / sigma, 1 / sigma)) := by
  obtain ⟨top, htop, hu, hsteps⟩ := halved_newton_arrives (sample_hill (D := D) hn hy h)
    ⟨(0, 1), (one_pos : (0 : ℝ) < 1)⟩
  have hb : 0 < top.2 := htop
  have hplace : (top.1 / top.2 / (1 / top.2), 1 / (1 / top.2)) = top := by ext <;> simp only <;> field_simp
  have hval := at_member (D := D) (n := n) (y := y) (mu := top.1 / top.2) (one_div_pos.mpr hb)
  rw [hplace] at hval
  refine ⟨top.1 / top.2, 1 / top.2, ⟨one_div_pos.mpr hb, fun mu' sigma' hs => ?_⟩, fun mu' sigma' hbest => ?_, ?_⟩
  · rw [← hval, ← at_member hs]
    by_cases he : (mu' / sigma', 1 / sigma') = top
    · rw [he]
    · exact (hu _ (one_div_pos.mpr hs) he).le
  · obtain ⟨hs, h1⟩ := hbest
    have h2 := h1 (top.1 / top.2) (1 / top.2) (one_div_pos.mpr hb)
    rw [← hval, ← at_member hs] at h2
    have he : (mu' / sigma', 1 / sigma') = top := by
      by_contra hne; exact absurd h2 (not_le.mpr (hu _ (one_div_pos.mpr hs) hne))
    have e1 := congrArg Prod.fst he
    have e2 := congrArg Prod.snd he
    simp only at e1 e2
    rw [← e1, ← e2]
    constructor <;> field_simp
  · intro start hstart
    rw [hplace]; exact (hsteps start hstart).1

end two

/-! ## All at one age -/

section one
variable {D : Family} {y : ι → ℝ} {t : ℝ}

/-- With its median at the one age, the steeper law is the better one, without limit. -/
lemma one_age_none (hD : D.logs = true) (hn : ∀ i, 1 ≤ n i) (hy : ∀ i, 0 < y i) (hsame : ∀ i, y i = t)
    (hN : 1 < ∑ i, n i) (hmid : D.law.F 0 = 1 / 2) (hmode : ∀ w, D.law.phi w ≤ D.law.phi 0) (mu sigma : ℝ) :
    ¬BestMember D n y mu sigma := by
  rintro ⟨hs, hbest⟩
  have ht : 0 < t := by obtain ⟨i⟩ := ‹Nonempty ι›; rw [← hsame i]; exact hy i
  have hmem : ∀ c ∈ ages y, c = t := by simp [ages_same hsame]
  have hnb : neighbours y = ∅ := by
    refine Finset.eq_empty_of_forall_notMem fun q hq => ?_
    obtain ⟨h3, h4, -⟩ := Finset.mem_filter.mp hq
    have h5 := Finset.mem_product.mp h3
    rw [hmem _ h5.1, hmem _ h5.2] at h4
    exact absurd h4 (lt_irrefl t)
  have hval : ∀ F f : ℝ → ℝ, sampleMeasure n y F f =
      log (F t) + log (1 - F t) + (∑ i, n i - 1) * log (f t) := by
    intro F f
    rw [sampleMeasure, hmem _ (min_mem y), hmem _ (max_mem y), hnb, Finset.sum_empty,
      Finset.sum_congr (ages_same hsame) fun _ _ => rfl, Finset.sum_singleton, count_same hsame]
    ring
  have hline : D.line t = log t := by rw [Family.line, hD]; rfl
  have hdl : D.dline t = 1 / t := by rw [Family.dline, hD]; rfl
  -- the law with half the spread and its median at `t`
  have h1 := hbest (log t) (sigma / 2) (by positivity)
  rw [hval, hval] at h1
  set w := (log t - mu) / sigma with hw
  have e1 : D.ff (log t) (sigma / 2) t = 1 / 2 := by
    rw [Family.ff, hline, sub_self, zero_div, hmid]
  have e2 : D.ff mu sigma t = D.law.F w := by rw [Family.ff, hline]
  have e3 : D.df (log t) (sigma / 2) t = 2 * (D.law.phi 0 / sigma * (1 / t)) := by
    rw [Family.df, hline, hdl, sub_self, zero_div]; field_simp
  have e4 : D.df mu sigma t = D.law.phi w / sigma * (1 / t) := by rw [Family.df, hline, hdl]
  rw [e1, e2, e3, e4] at h1
  have p0 := D.law.phi_pos 0
  have pw := D.law.phi_pos w
  -- the two chances are at most those at the median
  have hF0 : 0 < D.law.F w := D.law.F_pos w
  have hF1 : 0 < 1 - D.law.F w := by have := D.law.S_pos w; have := D.law.F_add_S w; linarith
  have h2 : log (D.law.F w) + log (1 - D.law.F w) ≤ log (1 / 2) + log (1 - 1 / 2) := by
    rw [← log_mul hF0.ne' hF1.ne', ← log_mul (by norm_num) (by norm_num)]
    exact log_le_log (by positivity) (by nlinarith [sq_nonneg (D.law.F w - 1 / 2)])
  -- and the density is at most half of that of the steeper one
  have h3 : log (D.law.phi w / sigma * (1 / t)) < log (2 * (D.law.phi 0 / sigma * (1 / t))) := by
    refine log_lt_log (by positivity) ?_
    have h4 : D.law.phi w / sigma * (1 / t) ≤ D.law.phi 0 / sigma * (1 / t) := by gcongr; exact hmode w
    have h5 : 0 < D.law.phi 0 / sigma * (1 / t) := by positivity
    linarith
  nlinarith [mul_lt_mul_of_pos_left h3 (by linarith : 0 < ∑ i, n i - 1)]

lemma logistic_mid : logistic.F 0 = 1 / 2 := by rw [logistic_F]; norm_num
lemma logistic_mode (w : ℝ) : logistic.phi w ≤ logistic.phi 0 := by
  have h : ∀ w, logistic.phi w = exp w / (1 + exp w) ^ 2 := fun w => by
    show exp (w - 2 * log (1 + exp w)) = _
    rw [exp_sub, show 2 * log (1 + exp w) = log ((1 + exp w) ^ 2) by rw [log_pow]; norm_num,
      exp_log (by positivity)]
  rw [h, h, exp_zero, div_le_div_iff₀ (by positivity) (by norm_num)]
  nlinarith [sq_nonneg (1 - exp w)]

lemma normal_mode (w : ℝ) : normal.phi w ≤ normal.phi 0 := by
  show exp (-(1 / 2) * w ^ 2 - _) ≤ exp (-(1 / 2) * 0 ^ 2 - _)
  exact exp_le_exp.mpr (by nlinarith [sq_nonneg w])

lemma normal_mid : normal.F 0 = 1 / 2 := by
  have h1 := normal.F_add_S 0
  have h2 : normal.F 0 = normal.S 0 := by
    have h3 : ∀ w, normal.phi (-w) = normal.phi w := fun w => by
      show exp (-(1 / 2) * (-w) ^ 2 - _) = exp (-(1 / 2) * w ^ 2 - _)
      rw [neg_sq]
    show ∫ w in Iic (0 : ℝ), normal.phi w = ∫ w in Ioi (0 : ℝ), normal.phi w
    have h4 := integral_comp_neg_Iic (0 : ℝ) normal.phi
    simp only [h3, neg_zero] at h4
    exact h4
  linarith

end one

/-! ## The ages brought to the covariates 0 -/

lemma same_either (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z) {theta : Fin (p + 1) → ℝ}
    (h : FromEither n x z theta) :
    (∀ i j, broughtAge x z theta i = broughtAge x z theta j) ↔ Explained x z := by
  constructor
  · intro hs
    obtain ⟨i⟩ := ‹Nonempty ι›
    refine ⟨Fin.cons (log (broughtAge x z theta i)) fun j => theta j.succ, fun k => ?_⟩
    rw [eta_cons, hs i k, broughtAge, log_mul (hx k).ne' (exp_pos _).ne', log_exp, dotProduct]; ring
  · intro hexp i j
    rcases h with h | h
    · exact (same_iff hn hx hR h).mpr hexp i j
    · have h1 := least_explained hn h hexp
      have h2 : ∀ k, broughtAge x z theta k = exp (theta 0) := fun k => by
        rw [broughtAge_eq, ratio, ← h1 k, exp_neg, exp_log (hx k), mul_inv_cancel₀ (hx k).ne', mul_one]
      rw [h2, h2]

/-- the two laws of the page -/
def IsOne (D : Family) : Prop := D = LogNormal ∨ D = LogLogistic

lemma one_facts {D : Family} (h : IsOne D) :
    D.logs = true ∧ D.law.F 0 = 1 / 2 ∧ ∀ w, D.law.phi w ≤ D.law.phi 0 := by
  rcases h with rfl | rfl
  · exact ⟨rfl, normal_mid, normal_mode⟩
  · exact ⟨rfl, logistic_mid, logistic_mode⟩

/-- **Theorem 3** of regressions_by_moments_two_laws.rst: for a LogNormal and a LogLogistic, with the coefficients
from the means or from the logs, there is exactly one best law of the ages brought to the covariates 0 if the
covariates do not explain every age, and Newton's steps reach it from any start. -/
theorem two_laws_spacings_one {D : Family} (_hD : IsOne D) (hn : ∀ i, 1 ≤ n i) (hx : ∀ i, 0 < x i)
    (hR : FullRank z) {theta : Fin (p + 1) → ℝ} (h : FromEither n x z theta) (hexp : ¬Explained x z) :
    ∃ mu sigma, BestMember D n (broughtAge x z theta) mu sigma ∧
      (∀ mu' sigma', BestMember D n (broughtAge x z theta) mu' sigma' → mu' = mu ∧ sigma' = sigma) ∧
      ∀ start ∈ Dom, Tendsto (fun k => (next (sampleAt D n (broughtAge x z theta)) Dom)^[k] start) atTop
        (𝓝 (mu / sigma, 1 / sigma)) := by
  rw [← same_either (fun i => one_pos.trans_le (hn i)) hx hR h] at hexp
  push Not at hexp
  obtain ⟨i, j, hij⟩ := hexp
  exact two_best hn (broughtAge_pos hx theta) hij

/-- **Theorem 3** of regressions_by_moments_two_laws.rst: if the covariates explain every age, all brought ages
are the same, and with two units or more there is no best law. -/
theorem two_laws_spacings_none {D : Family} (hD : IsOne D) (hn : ∀ i, 1 ≤ n i) (hN : 2 ≤ ∑ i, n i)
    (hx : ∀ i, 0 < x i) (hR : FullRank z) {theta : Fin (p + 1) → ℝ} (h : FromEither n x z theta)
    (hexp : Explained x z) :
    (∀ i j, broughtAge x z theta i = broughtAge x z theta j) ∧
      ¬∃ mu sigma, BestMember D n (broughtAge x z theta) mu sigma := by
  have hs := (same_either (fun i => one_pos.trans_le (hn i)) hx hR h).mpr hexp
  obtain ⟨h1, h2, h3⟩ := one_facts hD
  refine ⟨hs, ?_⟩
  rintro ⟨mu, sigma, hbest⟩
  obtain ⟨i⟩ := ‹Nonempty ι›
  exact one_age_none h1 hn (broughtAge_pos hx theta) (fun j => hs j i) (by linarith) h2 h3 mu sigma hbest

/-! ## Other units -/

section units
variable {k : ℝ} {D : Family}

lemma ff_time (hD : D.logs = true) (hk : 0 < k) {t : ℝ} (ht : 0 < t) (mu sigma : ℝ) :
    D.ff (mu + log k) sigma (k * t) = D.ff mu sigma t := by
  have h1 : ∀ s, D.line s = log s := fun s => by rw [Family.line, hD]; rfl
  rw [Family.ff, Family.ff, h1, h1, log_mul hk.ne' ht.ne']; congr 2; ring

lemma df_time (hD : D.logs = true) (hk : 0 < k) {t : ℝ} (ht : 0 < t) (mu sigma : ℝ) :
    D.df (mu + log k) sigma (k * t) = D.df mu sigma t / k := by
  have h1 : ∀ s, D.line s = log s := fun s => by rw [Family.line, hD]; rfl
  have h2 : ∀ s, D.dline s = 1 / s := fun s => by rw [Family.dline, hD]; rfl
  rw [Family.df, Family.df, h1, h1, h2, h2, log_mul hk.ne' ht.ne']
  have : log k + log t - (mu + log k) = log t - mu := by ring
  rw [this]; field_simp

lemma sample_time (hD : D.logs = true) (hk : 0 < k) {y : ι → ℝ} (hy : ∀ i, 0 < y i) {mu sigma : ℝ}
    (hs : 0 < sigma) : sampleMeasure n (fun i => k * y i) (D.ff (mu + log k) sigma) (D.df (mu + log k) sigma) =
      sampleMeasure n y (D.ff mu sigma) (D.df mu sigma) - (∑ t ∈ ages y, (countAt n y t - 1)) * log k := by
  have hinj : Function.Injective fun t : ℝ => k * t := fun s t h => mul_left_cancel₀ hk.ne' h
  have hinj2 : Function.Injective fun q : ℝ × ℝ => (k * q.1, k * q.2) := fun q r h =>
    Prod.ext (hinj (Prod.mk.inj h).1) (hinj (Prod.mk.inj h).2)
  have hmin : (ages fun i => k * y i).min' (ages_nonempty _) = k * (ages y).min' (ages_nonempty y) := by
    refine le_antisymm (Finset.min'_le _ _ ?_) (Finset.le_min' _ _ _ ?_)
    · rw [ages_time]; exact Finset.mem_image_of_mem _ (min_mem y)
    · intro t ht
      rw [ages_time] at ht
      obtain ⟨s, hs, rfl⟩ := Finset.mem_image.mp ht
      have := Finset.min'_le _ _ hs
      gcongr
  have hmax : (ages fun i => k * y i).max' (ages_nonempty _) = k * (ages y).max' (ages_nonempty y) := by
    refine le_antisymm (Finset.max'_le _ _ _ ?_) (Finset.le_max' _ _ ?_)
    · intro t ht
      rw [ages_time] at ht
      obtain ⟨s, hs, rfl⟩ := Finset.mem_image.mp ht
      have := Finset.le_max' _ _ hs
      gcongr
    · rw [ages_time]; exact Finset.mem_image_of_mem _ (max_mem y)
  have hd : ∀ t ∈ ages y, (countAt n (fun i => k * y i) (k * t) - 1) *
      log (D.df (mu + log k) sigma (k * t)) =
      (countAt n y t - 1) * log (D.df mu sigma t) - (countAt n y t - 1) * log k := by
    intro t ht
    have ht0 := ages_pos hy ht
    have h1 : 0 < D.df mu sigma t := by
      rw [Family.df]
      have := D.law.phi_pos ((D.line t - mu) / sigma)
      have := dline_pos (D := D) (x := t) fun _ => ht0
      positivity
    rw [countAt_time hk, df_time hD hk ht0, log_div h1.ne' hk.ne']; ring
  have hf : ∀ q ∈ neighbours y, log (D.ff (mu + log k) sigma (k * q.2) - D.ff (mu + log k) sigma (k * q.1)) =
      log (D.ff mu sigma q.2 - D.ff mu sigma q.1) := fun q hq => by
    obtain ⟨h1, -⟩ := Finset.mem_filter.mp hq
    rw [ff_time hD hk (ages_pos hy (Finset.mem_product.mp h1).2),
      ff_time hD hk (ages_pos hy (Finset.mem_product.mp h1).1)]
  rw [sampleMeasure, sampleMeasure, hmin, hmax, neighbours_time hk, Finset.sum_image hinj2.injOn, ages_time,
    Finset.sum_image hinj.injOn, Finset.sum_congr rfl hd, Finset.sum_congr rfl hf, Finset.sum_sub_distrib,
    ← Finset.sum_mul, ff_time hD hk (ages_pos hy (min_mem y)), ff_time hD hk (ages_pos hy (max_mem y))]
  ring

/-- With all brought ages times `k` the best law is the same, its scale times `k`: `mu + log k`. -/
lemma best_time (hD : D.logs = true) (hk : 0 < k) {y : ι → ℝ} (hy : ∀ i, 0 < y i) {mu sigma : ℝ}
    (h : BestMember D n y mu sigma) : BestMember D n (fun i => k * y i) (mu + log k) sigma := by
  refine ⟨h.1, fun mu' sigma' hs => ?_⟩
  have h1 := h.2 (mu' - log k) sigma' hs
  have h2 := sample_time (n := n) hD hk hy (mu := mu' - log k) hs
  rw [sub_add_cancel] at h2
  rw [h2, sample_time hD hk hy h.1]; linarith

lemma least_time (hx : ∀ i, 0 < x i) (hk : 0 < k) {theta : Fin (p + 1) → ℝ} (h : IsLeast n x z theta) :
    IsLeast n (fun i => k * x i) z (theta + lift p (log k)) := by
  have h1 : ∀ v, squares n (fun i => k * x i) z (v + lift p (log k)) = squares n x z v := fun v => by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [eta_shift, log_mul hk.ne' (hx i).ne']; ring
  intro v
  have h2 := h (v - lift p (log k))
  rwa [← h1, ← h1, sub_add_cancel] at h2

/-- **Theorem 3** of regressions_by_moments_two_laws.rst, another unit of the ages: with all ages times `k` the
coefficients of the covariates and the spread stay, and the scale is times `k` (`mu + log k`). Those from the means
stay from the means, and those from the logs from the logs. -/
theorem two_laws_spacings_time (hD : IsOne D) (hk : 0 < k) (hx : ∀ i, 0 < x i) {theta : Fin (p + 1) → ℝ}
    {mu sigma : ℝ} (hbest : BestMember D n (broughtAge x z theta) mu sigma) :
    ∃ theta', (SolvesMoments n x z theta → SolvesMoments n (fun i => k * x i) z theta') ∧
      (IsLeast n x z theta → IsLeast n (fun i => k * x i) z theta') ∧ (∀ j : Fin p, theta' j.succ = theta j.succ) ∧
      BestMember D n (broughtAge (fun i => k * x i) z theta') (mu + log k) sigma := by
  have hs : ∀ j : Fin p, (theta + lift p (log k)) j.succ = theta j.succ := fun j => by
    rw [Pi.add_apply, lift_succ, add_zero]
  refine ⟨theta + lift p (log k), (solves_time hk theta).mpr, least_time hx hk, hs, ?_⟩
  have h4 : broughtAge (fun i => k * x i) z (theta + lift p (log k)) = fun i => k * broughtAge x z theta i := by
    funext i; simp only [broughtAge, hs, mul_assoc]
  rw [h4]
  exact best_time (one_facts hD).1 hk (broughtAge_pos hx theta) hbest

variable {B : Matrix (Fin p) (Fin p) ℝ} {h0 : Fin p → ℝ}

lemma least_moved (hB : IsUnit B.det) {theta : Fin (p + 1) → ℝ} (h : IsLeast n x z theta) :
    IsLeast n x (fun i => B *ᵥ z i + h0) (moved theta ((B⁻¹)ᵀ *ᵥ fun j => theta j.succ) h0) := by
  have h1 : ∀ v : Fin (p + 1) → ℝ, squares n x (fun i => B *ᵥ z i + h0)
      (moved v ((B⁻¹)ᵀ *ᵥ fun j => v j.succ) h0) = squares n x z v := fun v => by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [eta_moved fun j => congrFun (forth hB _) j]
  intro v
  -- `v` is the image of some place too
  set c : Fin p → ℝ := Bᵀ *ᵥ fun j => v j.succ with hc
  have h2 : (B⁻¹)ᵀ *ᵥ c = fun j => v j.succ := by
    rw [hc, mulVec_mulVec, ← transpose_mul, mul_nonsing_inv B hB, transpose_one, one_mulVec]
  have h3 : moved (Fin.cons (v 0 + (fun j => v j.succ) ⬝ᵥ h0) c) ((B⁻¹)ᵀ *ᵥ c) h0 = v := by
    rw [h2]; funext j
    refine Fin.cases ?_ (fun j => ?_) j
    · simp [moved]
    · simp [moved]
  have h4 := h1 (Fin.cons (v 0 + (fun j => v j.succ) ⬝ᵥ h0) c)
  simp only [Fin.cons_succ] at h4
  rw [h3] at h4
  rw [h1, h4]
  exact h _

/-- **Theorem 3** of regressions_by_moments_two_laws.rst, other units of the covariates: for `B z + h`, `B` with an
inverse, there are coefficients with the same fitted middle age at each unit (from the means if they were, from the
logs if they were), the spread stays, and the law at each unit is the same: `mu + γ' z̃ = mu + γ z`. -/
theorem two_laws_spacings_covariates (hD : IsOne D) (hx : ∀ i, 0 < x i) (hB : IsUnit B.det)
    {theta : Fin (p + 1) → ℝ} {mu sigma : ℝ}
    (hbest : BestMember D n (broughtAge x z theta) mu sigma) :
    ∃ theta' mu', (SolvesMoments n x z theta → SolvesMoments n x (fun i => B *ᵥ z i + h0) theta') ∧
      (IsLeast n x z theta → IsLeast n x (fun i => B *ᵥ z i + h0) theta') ∧
      BestMember D n (broughtAge x (fun i => B *ᵥ z i + h0) theta') mu' sigma ∧
      ∀ w : Fin p → ℝ, mu' + (fun j => theta' j.succ) ⬝ᵥ (B *ᵥ w + h0) = mu + (fun j => theta j.succ) ⬝ᵥ w := by
  set v := (B⁻¹)ᵀ *ᵥ fun j => theta j.succ with hv
  have hv' : ∀ j, (Bᵀ *ᵥ v) j = theta j.succ := fun j => congrFun (forth hB _) j
  refine ⟨moved theta v h0, mu + log (exp (-(v ⬝ᵥ h0))),
    solves_moved hv', least_moved hB, ?_, fun w => ?_⟩
  · have h4 : broughtAge x (fun i => B *ᵥ z i + h0) (moved theta v h0) =
        fun i => exp (-(v ⬝ᵥ h0)) * broughtAge x z theta i := by
      funext i
      rw [broughtAge_eq, broughtAge_eq, ratio_moved hv', moved, Fin.cons_zero, sub_eq_add_neg, exp_add]; ring
    rw [h4]
    exact best_time (one_facts hD).1 (exp_pos _) (broughtAge_pos hx theta) hbest
  · have h5 : (fun j : Fin p => moved theta v h0 j.succ) = v := by funext j; simp [moved]
    have h6 : v ⬝ᵥ (B *ᵥ w) = (fun j => theta j.succ) ⬝ᵥ w := by
      rw [dotProduct_mulVec, ← mulVec_transpose]; congr 1; funext j; exact hv' j
    rw [h5, log_exp, dotProduct_add, h6]; ring

end units

end Surpyval.TwoLawsSpacings

#print axioms Surpyval.TwoLawsSpacings.two_laws_spacings_one
#print axioms Surpyval.TwoLawsSpacings.two_laws_spacings_none
#print axioms Surpyval.TwoLawsSpacings.two_laws_spacings_time
#print axioms Surpyval.TwoLawsSpacings.two_laws_spacings_covariates
