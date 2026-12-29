import Mathlib
import SurpyvalProofs.DirectSpacingsRows
import SurpyvalProofs.DirectSpacingsFit

/-!
# Two clocks: the likelihood

`docs/proofs/equivalence_ageing.rst`, the model and its Lemma 1. A reading is a pair `(h, s)`, one number for each clock, and `k` turns it into the age `h + k s`. The life is any law of the log age with a place `a` and a shape `β`: that of a Weibull, a LogNormal or a LogLogistic
is one (`DirectSpacingsLaw.lean`, `DirectSpacingsFit.lean`). The likelihood is written as a product, which is 0 where the log-likelihood would be minus infinity.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceModel

open Surpyval.DirectSpacingsLaw

/-- What is known of a unit, by the readings of its two clocks. -/
inductive Row where
  | failedAt (r : ℝ × ℝ)
  | running (r : ℝ × ℝ)
  | failedBy (r : ℝ × ℝ)
  | failedBetween (l r : ℝ × ℝ)

/-- A reading that some use has gone into: neither clock below 0, and not both at 0. -/
def Used (r : ℝ × ℝ) : Prop := 0 ≤ r.1 ∧ 0 ≤ r.2 ∧ 0 < r.1 + r.2

/-- Readings that make sense; an interval goes forward on at least one clock, and back on neither. -/
def Row.Legal : Row → Prop
  | .failedAt r => Used r
  | .running r => Used r
  | .failedBy r => Used r
  | .failedBetween l r => Used l ∧ l.1 ≤ r.1 ∧ l.2 ≤ r.2 ∧ l ≠ r

/-- The age at the share `t` of the second clock: `(1 - t) h + t s`. With `k = t / (1 - t)` it is `h + k s` but for a factor. At `t = 1` it is the second clock alone. -/
def age (t : ℝ) (r : ℝ × ℝ) : ℝ := (1 - t) * r.1 + t * r.2

variable (K : Law)

/-- The chance to have failed by the age `T`, for the place `a` of the log age and the shape `b`. -/
noncomputable def cdf (a b T : ℝ) : ℝ := if 0 < T then K.F (b * log T - a) else 0

/-- What a failure at a known age `T` has: the density of the log age. -/
noncomputable def dens (a b T : ℝ) : ℝ := if 0 < T then b * K.phi (b * log T - a) else 0

/-- What a row has, by the ages `A` that the readings are turned into. -/
noncomputable def Row.term (A : ℝ × ℝ → ℝ) (a b : ℝ) : Row → ℝ
  | .failedAt r => dens K a b (A r)
  | .running r => 1 - cdf K a b (A r)
  | .failedBy r => cdf K a b (A r)
  | .failedBetween l r => cdf K a b (A r) - cdf K a b (A l)

variable {ι : Type*} [Fintype ι]

/-- The data: rows with their weights. -/
structure Data (ι : Type*) where
  row : ι → Row
  n : ι → ℝ

/-- The likelihood. -/
noncomputable def Data.lik (D : Data ι) (A : ℝ × ℝ → ℝ) (a b : ℝ) : ℝ := ∏ i, (D.row i).term K A a b ^ D.n i

/-- Weights above 0 and rows that make sense. -/
structure Data.Legal (D : Data ι) : Prop where
  rows : ∀ i, (D.row i).Legal
  weights : ∀ i, 0 < D.n i

/-- **Lemma 1** of equivalence_ageing.rst. The density of the log age `log T` is the density `f` of the age times `T`, and along a unit's use the age rises at `T / h` for each unit of the first clock (at `T / s` for each of the second). So a failure at `(h, s)` has the density
`f T · T / h` by the first clock, whose log is `log β + η(β log T - a)` and `- log h`, a term without parameters; and a pace `c = e^(γ z)` of a covariate, by which every age is multiplied, only adds `log c = γ z` to `log T`. -/
theorem two_clocks_density {a b T h c : ℝ} (hb : 0 < b) (hT : 0 < T) (hh : 0 < h) (hc : 0 < c) :
    let f := fun T => deriv (fun T => K.F (b * log T - a)) T
    f T = b * K.phi (b * log T - a) / T ∧
      log (f T * (T / h)) = log b + K.h (b * log T - a) - log h ∧
      log (c * (T / h) * f (c * T)) = log b + K.h (b * (log T + log c) - a) - log h := by
  intro f
  have hf : ∀ T, 0 < T → f T = b * K.phi (b * log T - a) / T := fun T hT => by
    have hl : HasDerivAt (fun T => b * log T - a) (b * T⁻¹) T := ((hasDerivAt_log hT.ne').const_mul b).sub_const a
    exact (((K.hasDerivAt_F _).comp T hl).congr_deriv (by ring)).deriv
  have hlog : ∀ w, log (b * K.phi w / h) = log b + K.h w - log h := fun w => by
    rw [log_div (mul_pos hb (K.phi_pos w)).ne' hh.ne', log_mul hb.ne' (K.phi_pos w).ne', Law.phi, log_exp]
  refine ⟨hf T hT, ?_, ?_⟩
  · rw [hf T hT, ← hlog]; congr 1; field_simp
  · rw [hf _ (mul_pos hc hT), log_mul hc.ne' hT.ne', ← hlog, add_comm (log T)]; congr 1; field_simp

/-! ## The share in the place of `k` -/

variable {K}

lemma cdf_scale {a b T c : ℝ} (hc : 0 < c) : cdf K (a + b * log c) b (c * T) = cdf K a b T := by
  unfold cdf
  by_cases h : 0 < T
  · rw [ite_eq_left h, ite_eq_left (mul_pos hc h), log_mul hc.ne' h.ne']; congr 1; ring
  · rw [ite_eq_right h, ite_eq_right (fun hh => h ((mul_pos_iff_of_pos_left hc).1 hh))]

lemma dens_scale {a b T c : ℝ} (hc : 0 < c) : dens K (a + b * log c) b (c * T) = dens K a b T := by
  unfold dens
  by_cases h : 0 < T
  · rw [ite_eq_left h, ite_eq_left (mul_pos hc h), log_mul hc.ne' h.ne']; congr 2; ring
  · rw [ite_eq_right h, ite_eq_right (fun hh => h ((mul_pos_iff_of_pos_left hc).1 hh))]

/-- One factor for all ages only moves `a`. -/
lemma lik_scale (D : Data ι) (A : ℝ × ℝ → ℝ) {a b c : ℝ} (hc : 0 < c) : D.lik K (fun r => c * A r) (a + b * log c) b = D.lik K A a b := by
  unfold Data.lik
  refine Finset.prod_congr rfl fun i _ => ?_
  congr 1
  cases D.row i <;> simp only [Row.term, cdf_scale hc, dens_scale hc]

/-- The model in `k`, at the share `k / (1 + k)`. -/
lemma lik_share (D : Data ι) {k : ℝ} (hk : 0 ≤ k) (a b : ℝ) :
    D.lik K (fun r => r.1 + k * r.2) a b = D.lik K (age (k / (1 + k))) (a + b * log (1 / (1 + k))) b := by
  have hd : 0 < 1 + k := by linarith
  rw [← lik_scale D (fun r => r.1 + k * r.2) (one_div_pos.2 hd)]
  congr 1
  funext r
  unfold age; field_simp; ring

/-- And back. -/
lemma lik_share' (D : Data ι) {t : ℝ} (h1 : t < 1) (a b : ℝ) :
    D.lik K (age t) a b = D.lik K (fun r => r.1 + t / (1 - t) * r.2) (a - b * log (1 - t)) b := by
  have hd : 0 < 1 - t := by linarith
  rw [← lik_scale D (fun r => r.1 + t / (1 - t) * r.2) hd, sub_add_cancel]
  congr 1
  funext r
  unfold age; field_simp

/-! ## The size and the continuity of a term -/

lemma age_nonneg {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) {r : ℝ × ℝ} (h1 : 0 ≤ r.1) (h2 : 0 ≤ r.2) : 0 ≤ age t r :=
  add_nonneg (mul_nonneg (sub_nonneg.2 ht.2) h1) (mul_nonneg ht.1 h2)

/-- Between the ends every age is above 0. -/
lemma age_pos {t : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) {r : ℝ × ℝ} (hr : Used r) : 0 < age t r := by
  obtain ⟨h1, h2, h3⟩ := hr
  have a1 : 0 < 1 - t := by linarith [ht.2]
  unfold age
  rcases h1.eq_or_lt with h | h
  · rw [← h] at h3 ⊢; rw [mul_zero, zero_add]; exact mul_pos ht.1 (by linarith)
  · have := mul_pos a1 h; have := mul_nonneg ht.1.le h2; linarith

lemma cdf_nonneg (a b T : ℝ) : 0 ≤ cdf K a b T := by
  unfold cdf; split_ifs; exacts [K.F_nonneg _, le_rfl]
lemma cdf_lt_one (a b T : ℝ) : cdf K a b T < 1 := by
  unfold cdf; split_ifs; exacts [K.F_lt_one _, one_pos]
lemma cdf_mono {a b T U : ℝ} (hb : 0 < b) (h : T ≤ U) : cdf K a b T ≤ cdf K a b U := by
  unfold cdf
  by_cases hT : 0 < T
  · rw [ite_eq_left hT, ite_eq_left (hT.trans_le h)]
    exact K.F_strictMono.monotone (by have := log_le_log hT h; have := mul_le_mul_of_nonneg_left this hb.le; linarith)
  · rw [ite_eq_right hT]; split_ifs; exacts [K.F_nonneg _, le_rfl]
lemma dens_nonneg {a b : ℝ} (hb : 0 < b) (T : ℝ) : 0 ≤ dens K a b T := by
  unfold dens; split_ifs; exacts [(mul_pos hb (K.phi_pos _)).le, le_rfl]

lemma age_le {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) {l r : ℝ × ℝ} (h1 : l.1 ≤ r.1) (h2 : l.2 ≤ r.2) : age t l ≤ age t r :=
  add_le_add (mul_le_mul_of_nonneg_left h1 (sub_nonneg.2 ht.2)) (mul_le_mul_of_nonneg_left h2 ht.1)

lemma term_nonneg {R : Row} (hR : R.Legal) {t a b : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hb : 0 < b) : 0 ≤ R.term K (age t) a b := by
  cases R with
  | failedAt r => exact dens_nonneg hb _
  | running r => exact sub_nonneg.2 (cdf_lt_one _ _ _).le
  | failedBy r => exact cdf_nonneg _ _ _
  | failedBetween l r => exact sub_nonneg.2 (cdf_mono hb (age_le ht hR.2.1 hR.2.2.1))

/-- A failure at a known age or not. -/
def Row.exact : Row → ℝ
  | .failedAt _ => 1
  | _ => 0

lemma exists_top : ∃ M, 1 ≤ M ∧ ∀ w, K.phi w ≤ M := by
  obtain ⟨M, h0, h⟩ := Surpyval.DirectSpacingsRows.exists_top K
  exact ⟨exp M, one_le_exp h0, fun w => exp_le_exp.2 (h w)⟩

/-- The tails, both by one pair of numbers: the density, and the chances beyond, fall at least as fast as an exponential. -/
lemma tails (K : Law) : ∃ C k, 1 ≤ C ∧ 0 < k ∧ (∀ w, K.phi w ≤ C * exp (-(k * |w|))) ∧ (∀ w, K.F w ≤ C * exp (k * w)) ∧ ∀ w, K.S w ≤ C * exp (-(k * w)) := by
  obtain ⟨C1, k1, hk1, h1⟩ := Surpyval.DirectSpacingsRows.log_F_le K
  obtain ⟨C2, k2, hk2, h2⟩ := Surpyval.DirectSpacingsRows.log_S_le K
  obtain ⟨w1, e1⟩ := K.exists_rise
  obtain ⟨w2, e2⟩ := K.mirror.exists_rise
  have e2' : K.h1 (-w2) < 0 := neg_pos.1 e2
  set k := min (min k1 k2) (min (K.h1 w1) (-K.h1 (-w2))) with hk
  have hk0 : 0 < k := lt_min (lt_min hk1 hk2) (lt_min e1 (neg_pos.2 e2'))
  have a1 : k ≤ k1 := (min_le_left _ _).trans (min_le_left _ _)
  have a2 : k ≤ k2 := (min_le_left _ _).trans (min_le_right _ _)
  have a3 : k ≤ K.h1 w1 := (min_le_right _ _).trans (min_le_left _ _)
  have a4 : k ≤ -K.h1 (-w2) := (min_le_right _ _).trans (min_le_right _ _)
  set C := max (max (exp C1) (exp C2)) (max 1 (max (exp (K.h w1 - K.h1 w1 * w1)) (exp (K.h (-w2) + K.h1 (-w2) * w2)))) with hC
  have c1 : exp C1 ≤ C := (le_max_left _ _).trans (le_max_left _ _)
  have c2 : exp C2 ≤ C := (le_max_right _ _).trans (le_max_left _ _)
  have c0 : 1 ≤ C := (le_max_left _ _).trans (le_max_right _ _)
  have c3 : exp (K.h w1 - K.h1 w1 * w1) ≤ C := ((le_max_left _ _).trans (le_max_right _ _)).trans (le_max_right _ _)
  have c4 : exp (K.h (-w2) + K.h1 (-w2) * w2) ≤ C := ((le_max_right _ _).trans (le_max_right _ _)).trans (le_max_right _ _)
  refine ⟨C, k, c0, hk0, fun w => ?_, fun w => ?_, fun w => ?_⟩
  · rcases le_total 0 w with hw | hw
    · have := K.tangent (-w2) w
      calc K.phi w ≤ exp (K.h (-w2) + K.h1 (-w2) * w2) * exp (K.h1 (-w2) * w) := by
            rw [← exp_add]; exact exp_le_exp.2 (by linarith)
        _ ≤ C * exp (-(k * |w|)) := by
            rw [abs_of_nonneg hw]; gcongr; nlinarith
    · have := K.tangent w1 w
      calc K.phi w ≤ exp (K.h w1 - K.h1 w1 * w1) * exp (K.h1 w1 * w) := by
            rw [← exp_add]; exact exp_le_exp.2 (by linarith)
        _ ≤ C * exp (-(k * |w|)) := by
            rw [abs_of_nonpos hw]; gcongr; nlinarith
  · rcases le_total 0 w with hw | hw
    · calc K.F w ≤ 1 := (K.F_lt_one w).le
        _ ≤ C * exp (k * w) := by nlinarith [one_le_exp (by positivity : 0 ≤ k * w)]
    · have := exp_le_exp.2 (h1 w)
      rw [exp_log (K.F_pos w), exp_add] at this
      exact this.trans (mul_le_mul c1 (exp_le_exp.2 (mul_le_mul_of_nonpos_right a1 hw)) (exp_pos _).le (by linarith))
  · rcases le_total w 0 with hw | hw
    · calc K.S w ≤ 1 := (K.S_lt_one w).le
        _ ≤ C * exp (-(k * w)) := by nlinarith [one_le_exp (by nlinarith : 0 ≤ -(k * w))]
    · have := exp_le_exp.2 (h2 w)
      rw [exp_log (K.S_pos w), sub_eq_add_neg, exp_add] at this
      exact this.trans (mul_le_mul c2 (exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right a2 hw))) (exp_pos _).le (by linarith))

lemma tendsto_S (K : Law) : Tendsto K.S atTop (𝓝 0) := by
  have h := K.mirror.tendsto_F.comp tendsto_neg_atTop_atBot
  exact h.congr fun w => (K.S_eq w).symm

lemma cont_F (K : Law) : Continuous K.F := continuous_iff_continuousAt.2 fun w => (K.hasDerivAt_F w).continuousAt

/-- The chance and the density by age are continuous in the age, the place and the shape together, down to the age 0. -/
lemma cont_cdf : ContinuousOn (fun p : ℝ × ℝ × ℝ => cdf K p.2.1 p.2.2 p.1) {p | 0 ≤ p.1 ∧ 0 < p.2.2} := by
  rintro ⟨T, a, b⟩ ⟨hT, hb⟩
  simp only at hT hb
  rcases hT.eq_or_lt with rfl | hT'
  · -- next to the age 0 the chance is small
    have hlim : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.2 * log p.1 - p.2.1) (𝓝 ((0 : ℝ), a, b) ⊓ 𝓟 {p | 0 < p.1}) atBot := by
      have t1 : Tendsto (fun p : ℝ × ℝ × ℝ => log p.1) (𝓝 ((0 : ℝ), a, b) ⊓ 𝓟 {p | 0 < p.1}) atBot := by
        refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
        · exact (continuous_fst.tendsto _).mono_left inf_le_left
        · exact (eventually_principal.2 fun p hp => hp).filter_mono inf_le_right
      have t2 : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.2) (𝓝 ((0 : ℝ), a, b) ⊓ 𝓟 {p | 0 < p.1}) (𝓝 b) :=
        ((continuous_snd.comp continuous_snd).tendsto _).mono_left inf_le_left
      have t3 : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.1) (𝓝 ((0 : ℝ), a, b) ⊓ 𝓟 {p | 0 < p.1}) (𝓝 a) :=
        ((continuous_fst.comp continuous_snd).tendsto _).mono_left inf_le_left
      have := (t2.pos_mul_atBot hb t1).atBot_add t3.neg
      simpa [sub_eq_add_neg] using this
    have h0 : cdf K a b 0 = 0 := by simp [cdf]
    rw [ContinuousWithinAt, show cdf K ((0 : ℝ), a, b).2.1 ((0 : ℝ), a, b).2.2 ((0 : ℝ), a, b).1 = 0 from h0, Metric.tendsto_nhdsWithin_nhds]
    intro e he
    have h1 := (K.tendsto_F.comp hlim).eventually (gt_mem_nhds he)
    rw [eventually_inf_principal, Metric.eventually_nhds_iff] at h1
    obtain ⟨d, hd, h2⟩ := h1
    refine ⟨d, hd, fun {p} _ hpd => ?_⟩
    rw [dist_zero_right, norm_eq_abs, abs_of_nonneg (cdf_nonneg _ _ _)]
    unfold cdf
    split_ifs with hp
    · exact h2 hpd hp
    · exact he
  · have hc : ContinuousAt (fun p : ℝ × ℝ × ℝ => K.F (p.2.2 * log p.1 - p.2.1)) (T, a, b) := by
      refine (cont_F K).continuousAt.comp ?_
      exact ((continuous_snd.comp continuous_snd).continuousAt.mul ((continuous_fst.continuousAt).log hT'.ne')).sub (continuous_fst.comp continuous_snd).continuousAt
    refine (hc.congr ?_).continuousWithinAt
    filter_upwards [(continuous_fst.tendsto (T, a, b)).eventually (lt_mem_nhds hT')] with p hp
    exact (ite_eq_left hp).symm

lemma cont_dens : ContinuousOn (fun p : ℝ × ℝ × ℝ => dens K p.2.1 p.2.2 p.1) {p | 0 ≤ p.1 ∧ 0 < p.2.2} := by
  rintro ⟨T, a, b⟩ ⟨hT, hb⟩
  simp only at hT hb
  rcases hT.eq_or_lt with rfl | hT'
  · obtain ⟨C, k, hC, hk, h1, -, -⟩ := tails K
    have hlim : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.2 * (C * exp (-(k * |p.2.2 * log p.1 - p.2.1|)))) (𝓝 ((0 : ℝ), a, b) ⊓ 𝓟 {p | 0 < p.1}) (𝓝 0) := by
      have t1 : Tendsto (fun p : ℝ × ℝ × ℝ => log p.1) (𝓝 ((0 : ℝ), a, b) ⊓ 𝓟 {p | 0 < p.1}) atBot := by
        refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
        · exact (continuous_fst.tendsto _).mono_left inf_le_left
        · exact (eventually_principal.2 fun p hp => hp).filter_mono inf_le_right
      have t2 : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.2) (𝓝 ((0 : ℝ), a, b) ⊓ 𝓟 {p | 0 < p.1}) (𝓝 b) :=
        ((continuous_snd.comp continuous_snd).tendsto _).mono_left inf_le_left
      have t3 : Tendsto (fun p : ℝ × ℝ × ℝ => p.2.1) (𝓝 ((0 : ℝ), a, b) ⊓ 𝓟 {p | 0 < p.1}) (𝓝 a) :=
        ((continuous_fst.comp continuous_snd).tendsto _).mono_left inf_le_left
      have h4 := (t2.pos_mul_atBot hb t1).atBot_add t3.neg
      have h5 := ((tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_abs_atBot_atTop.comp h4).const_mul_atTop hk)).const_mul C)
      have h6 := t2.mul h5
      simpa [sub_eq_add_neg, Function.comp_def] using h6
    have h0 : dens K a b 0 = 0 := by simp [dens]
    rw [ContinuousWithinAt, show dens K ((0 : ℝ), a, b).2.1 ((0 : ℝ), a, b).2.2 ((0 : ℝ), a, b).1 = 0 from h0, Metric.tendsto_nhdsWithin_nhds]
    intro e he
    have h2 := hlim.eventually (gt_mem_nhds he)
    rw [eventually_inf_principal, Metric.eventually_nhds_iff] at h2
    obtain ⟨d, hd, h2⟩ := h2
    refine ⟨d, hd, fun {p} hpS hpd => ?_⟩
    have hpb : 0 < p.2.2 := hpS.2
    rw [dist_zero_right, norm_eq_abs, abs_of_nonneg (dens_nonneg hpb _)]
    unfold dens
    split_ifs with hp
    · exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left (h1 _) hpb.le) (h2 hpd hp)
    · exact he
  · have hc : ContinuousAt (fun p : ℝ × ℝ × ℝ => p.2.2 * K.phi (p.2.2 * log p.1 - p.2.1)) (T, a, b) := by
      refine (continuous_snd.comp continuous_snd).continuousAt.mul (K.cont_phi.continuousAt.comp ?_)
      exact ((continuous_snd.comp continuous_snd).continuousAt.mul ((continuous_fst.continuousAt).log hT'.ne')).sub (continuous_fst.comp continuous_snd).continuousAt
    refine (hc.congr ?_).continuousWithinAt
    filter_upwards [(continuous_fst.tendsto (T, a, b)).eventually (lt_mem_nhds hT')] with p hp
    exact (ite_eq_left hp).symm

/-- Where the share, the place and the shape are. -/
def Box : Set (ℝ × ℝ × ℝ) := Icc 0 1 ×ˢ univ ×ˢ Ioi 0

lemma cont_age (r : ℝ × ℝ) : ContinuousOn (fun p : ℝ × ℝ × ℝ => (age p.1 r, p.2)) Box := by
  have : Continuous fun p : ℝ × ℝ × ℝ => (age p.1 r, p.2) := by unfold age; fun_prop
  exact this.continuousOn

lemma maps_age {r : ℝ × ℝ} (h1 : 0 ≤ r.1) (h2 : 0 ≤ r.2) :
    MapsTo (fun p : ℝ × ℝ × ℝ => (age p.1 r, p.2)) Box {p | 0 ≤ p.1 ∧ 0 < p.2.2} := by
  intro p hp
  exact ⟨age_nonneg hp.1 h1 h2, hp.2.2⟩

lemma cont_cdf_age {r : ℝ × ℝ} (h1 : 0 ≤ r.1) (h2 : 0 ≤ r.2) : ContinuousOn (fun p : ℝ × ℝ × ℝ => cdf K p.2.1 p.2.2 (age p.1 r)) Box :=
  ContinuousOn.comp (g := fun p : ℝ × ℝ × ℝ => cdf K p.2.1 p.2.2 p.1) (f := fun p : ℝ × ℝ × ℝ => (age p.1 r, p.2)) cont_cdf (cont_age r) (maps_age h1 h2)

lemma cont_dens_age {r : ℝ × ℝ} (h1 : 0 ≤ r.1) (h2 : 0 ≤ r.2) : ContinuousOn (fun p : ℝ × ℝ × ℝ => dens K p.2.1 p.2.2 (age p.1 r)) Box :=
  ContinuousOn.comp (g := fun p : ℝ × ℝ × ℝ => dens K p.2.1 p.2.2 p.1) (f := fun p : ℝ × ℝ × ℝ => (age p.1 r, p.2)) cont_dens (cont_age r) (maps_age h1 h2)

lemma cont_term {R : Row} (hr : R.Legal) : ContinuousOn (fun p : ℝ × ℝ × ℝ => R.term K (age p.1) p.2.1 p.2.2) Box := by
  cases R with
  | failedAt r => exact cont_dens_age hr.1 hr.2.1
  | running r => exact continuousOn_const.sub (cont_cdf_age hr.1 hr.2.1)
  | failedBy r => exact cont_cdf_age hr.1 hr.2.1
  | failedBetween l r => exact (cont_cdf_age (hr.1.1.trans hr.2.1) (hr.1.2.1.trans hr.2.2.1)).sub (cont_cdf_age hr.1.1 hr.1.2.1)

/-- The likelihood is continuous in the share, the place and the shape, ends of the share included. -/
lemma cont_lik {D : Data ι} (hD : D.Legal) : ContinuousOn (fun p : ℝ × ℝ × ℝ => D.lik K (age p.1) p.2.1 p.2.2) Box := by
  have each : ∀ i, ContinuousOn (fun p : ℝ × ℝ × ℝ => (D.row i).term K (age p.1) p.2.1 p.2.2 ^ D.n i) Box := fun i =>
    (cont_term (K := K) (hD.rows i)).rpow_const fun p _ => .inr (hD.weights i).le
  exact continuousOn_finsetProd _ fun i _ => each i

/-! ## The two clocks change places -/

def Row.swap : Row → Row
  | .failedAt r => .failedAt r.swap
  | .running r => .running r.swap
  | .failedBy r => .failedBy r.swap
  | .failedBetween l r => .failedBetween l.swap r.swap

def Data.swap (D : Data ι) : Data ι := ⟨fun i => (D.row i).swap, D.n⟩

lemma age_swap (t : ℝ) (r : ℝ × ℝ) : age (1 - t) r.swap = age t r := by simp only [age, Prod.fst_swap, Prod.snd_swap]; ring

lemma lik_swap (D : Data ι) (t a b : ℝ) : D.swap.lik K (age (1 - t)) a b = D.lik K (age t) a b := by
  unfold Data.lik Data.swap
  refine Finset.prod_congr rfl fun i _ => ?_
  congr 1
  change (D.row i).swap.term K (age (1 - t)) a b = _
  cases D.row i <;> simp only [Row.swap, Row.term, age_swap]

lemma used_swap {r : ℝ × ℝ} (h : Used r) : Used r.swap := ⟨h.2.1, h.1, by have := h.2.2; simp only [Prod.fst_swap, Prod.snd_swap]; linarith⟩

lemma legal_swap {D : Data ι} (hD : D.Legal) : D.swap.Legal where
  weights := hD.weights
  rows i := by
    have := hD.rows i
    simp only [Data.swap]
    cases h : D.row i with
    | failedAt r => rw [h] at this; exact used_swap this
    | running r => rw [h] at this; exact used_swap this
    | failedBy r => rw [h] at this; exact used_swap this
    | failedBetween l r => rw [h] at this; exact ⟨used_swap this.1, this.2.2.1, this.2.1, fun e => this.2.2.2 (Prod.swap_injective e)⟩

end Surpyval.EquivalenceModel

#print axioms Surpyval.EquivalenceModel.two_clocks_density
