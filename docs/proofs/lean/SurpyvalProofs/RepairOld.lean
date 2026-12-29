import SurpyvalProofs.RepairLives
import SurpyvalProofs.RepairOnce
import SurpyvalProofs.NormalHazard
import SurpyvalProofs.NormalRegression

/-!
# Imperfect repair: a very old item (`docs/proofs/repair.rst`, Theorem 17)

Kijima I and II without covariates, with a LogNormal or a LogLogistic life. The life moves with the repair `q` (a `Way`): its median is at the first
gap, and its scale falls as `q` grows.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairOld

open RepairAges RepairRows Rows RepairKijima RepairOnce RepairPeaks RepairLives GeneralLogConcave

variable {ι : Type*} [Fintype ι] {S : Rows ι 0}

/-- What the proof asks of a life that moves with `q`: at `x₁` the log of its density grows like `g log q`, up to `x₁` it is passed with a chance of a
half or more, and at ages between `A q` and `B q ^ d` its hazard is between two multiples of `q / t`. -/
structure Way (x₁ g : ℝ) (f s : ℝ → ℝ → ℝ) : Prop where
  new : ∀ᶠ q in atTop, s q 0 = 1
  density : ∀ᶠ q in atTop, ∀ t, 0 < t → HasDerivAt (s q) (-f q t) t ∧ 0 < s q t ∧ 0 < f q t
  top : ∃ C, ∀ᶠ q in atTop, g * log q - log (log q) / 2 - C ≤ log (f q x₁)
  half : ∀ᶠ q in atTop, ∀ t, 0 < t → t ≤ x₁ → 1 / 2 ≤ s q t
  hazard : ∀ A > 0, ∀ B > 0, ∀ d : ℕ, ∃ k > 0, ∃ K > 0, ∀ᶠ q in atTop, ∀ t, A * q ≤ t → t ≤ B * q ^ d →
    k * (q / t) ≤ f q t / s q t ∧ f q t / s q t ≤ K * (q / t)

/-- Over a gap in which the hazard is at most `K` the log of the chance of passing falls by at most `K` times the gap. -/
lemma log_pass_ge {f s : ℝ → ℝ} (hd : ∀ t, 0 < t → HasDerivAt s (-f t) t ∧ 0 < s t) {v x K : ℝ} (hv : 0 < v) (hx : 0 ≤ x)
    (hK : ∀ t, v ≤ t → t ≤ v + x → f t / s t ≤ K) : -(K * x) ≤ log (s (v + x)) - log (s v) := by
  rcases hx.eq_or_lt with rfl | hx0
  · simp
  · have hlog : ∀ t, 0 < t → HasDerivAt (fun t => log (s t)) (-f t / s t) t := fun t ht => (hd t ht).1.log (hd t ht).2.ne'
    obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun t => log (s t)) (fun t => -f t / s t) (show v < v + x by linarith)
      (fun t ht => (hlog t (hv.trans_le ht.1)).continuousAt.continuousWithinAt) fun t ht => hlog t (hv.trans ht.1)
    have h1 := hK c hc.1.le hc.2.le
    rw [add_sub_cancel_left, eq_div_iff hx0.ne', neg_div] at e
    have := mul_le_mul_of_nonneg_right h1 hx
    linarith

/-- How a row's part grows with `log q`. -/
noncomputable def growthOf (S : Rows ι 0) (g : ℝ) (r : ι) : ℝ :=
  if S.fail r then (if S.d r = 0 then g else -((S.d r : ℝ) - 1)) else 0

omit [Fintype ι] in
lemma row_grows (h : S.Legal) {x₁ g : ℝ} (hx₁ : ∀ r, S.d r = 0 → S.fail r = true → S.x r = x₁) (hle : ∀ r, S.d r = 0 → S.x r ≤ x₁)
    {f s : ℝ → ℝ → ℝ} (W : Way x₁ g f s) (r : ι) : ∃ C, ∀ᶠ q in atTop, growthOf S g r * log q - log (log q) / 2 - C ≤
      (if S.fail r then log (f q (S.u r q)) else log (s q (S.u r q))) - log (s q (S.v r q)) := by
  have ll : ∀ᶠ q : ℝ in atTop, 0 ≤ log (log q) := by
    filter_upwards [(tendsto_log_atTop.comp tendsto_log_atTop).eventually_ge_atTop 0] with q hq using hq
  rcases Nat.eq_zero_or_pos (S.d r) with hd | hd
  · -- a first gap
    have hv := (h.start r hd).2
    have hu : ∀ q, S.u r q = S.x r := fun q => by rw [Rows.u, hv, zero_add]
    have hx : 0 < S.x r := by have := h.first_pos r; rwa [(h.start r hd).1] at this
    by_cases hf : S.fail r = true
    · obtain ⟨C, hC⟩ := W.top
      refine ⟨C, ?_⟩
      filter_upwards [hC, W.new] with q h1 h2
      rw [growthOf, ite_eq_left hf, ite_eq_left hd, ite_eq_left hf, hu, hv, h2, log_one, hx₁ r hd hf, sub_zero]
      exact h1
    · refine ⟨log 2, ?_⟩
      filter_upwards [W.half, W.new, ll] with q h1 h2 h3
      rw [growthOf, ite_eq_right hf, ite_eq_right hf, hu, hv, h2, log_one]
      have h4 := log_le_log (by norm_num) (h1 (S.x r) hx (hle r hd))
      rw [one_div, log_inv] at h4
      linarith
  · -- a later one
    have hV := (h.later r hd).1
    have ha := hV.lead
    have hx := h.x_nonneg r
    set B := S.v r 1 + S.x r
    have hB : 0 < B := by have := hV.pos hd one_pos; positivity
    obtain ⟨k, hk, K, hK, hhaz⟩ := W.hazard (S.a r) ha B hB (S.d r)
    refine ⟨K / S.a r * S.x r + |log (k / B)|, ?_⟩
    filter_upwards [hhaz, W.density, ll, eventually_ge_atTop 1] with q h1 h2 h3 hq
    have hq0 : 0 < q := by linarith
    have hvq : S.a r * q ≤ S.v r q := calc
      S.a r * q ≤ S.a r * q ^ S.d r := mul_le_mul_of_nonneg_left (le_self_pow₀ hq hd.ne') ha.le
      _ ≤ _ := hV.lead_le hd hq0.le
    have hv0 : 0 < S.v r q := (mul_pos ha hq0).trans_le hvq
    have huq : S.u r q ≤ B * q ^ S.d r := by
      have h4 := hV.le_lead hq
      have h5 : S.x r ≤ S.x r * q ^ S.d r := le_mul_of_one_le_right hx (one_le_pow₀ hq)
      rw [Rows.u]; simp only [B]; linarith
    have hu0 : 0 < S.u r q := hv0.trans_le (h.v_le_u r q)
    have haz : ∀ t, S.v r q ≤ t → t ≤ S.u r q → f q t / s q t ≤ K / S.a r := fun t h4 h5 => by
      have h6 := (h1 t (hvq.trans h4) (h5.trans huq)).2
      have ht : 0 < t := hv0.trans_le h4
      refine h6.trans ?_
      rw [mul_div_assoc', div_le_div_iff₀ ht ha]
      have := mul_le_mul_of_nonneg_left (hvq.trans h4) hK.le
      linarith
    have h7 := log_pass_ge (f := f q) (s := s q) (fun t ht => ⟨(h2 t ht).1, (h2 t ht).2.1⟩) hv0 hx haz
    have hpass : -(K / S.a r * S.x r) ≤ log (s q (S.u r q)) - log (s q (S.v r q)) := h7
    have hdr : ¬S.d r = 0 := hd.ne'
    by_cases hf : S.fail r = true
    · rw [growthOf, ite_eq_left hf, ite_eq_right hdr, ite_eq_left hf]
      obtain ⟨-, hs, hfpos⟩ := h2 _ hu0
      have h8 := (h1 _ (hvq.trans (h.v_le_u r q)) huq).1
      have hqd : 0 < q ^ S.d r := by positivity
      have h9 : k / B * (q / q ^ S.d r) ≤ f q (S.u r q) / s q (S.u r q) := by
        refine le_trans ?_ h8
        rw [div_mul_div_comm, mul_div_assoc']
        exact div_le_div_of_nonneg_left (by positivity) hu0 huq
      have h10 := log_le_log (by positivity) h9
      rw [log_mul (by positivity) (by positivity), log_div hq0.ne' hqd.ne', log_pow, log_div hfpos.ne' hs.ne'] at h10
      have := neg_abs_le (log (k / B))
      linarith
    · rw [growthOf, ite_eq_right hf, ite_eq_right hf]
      have := abs_nonneg (log (k / B))
      linarith

/-- **Theorem 17 (a)** of repair.rst, of rows, for a life that moves so: every first gap that ended in a failure is `x₁`, no first gap is longer, and
`g n₁` is above the sum of `d - 1` over the later failures: the likelihood has no upper limit. (That no failure is tied is not needed.) -/
theorem old_no_ceiling (h : S.Legal) {x₁ g : ℝ} (hx₁ : ∀ r, S.d r = 0 → S.fail r = true → S.x r = x₁) (hle : ∀ r, S.d r = 0 → S.x r ≤ x₁)
    (hg : ∑ r with S.fail r = true ∧ 0 < S.d r, ((S.d r : ℝ) - 1) < g * #{r | S.fail r = true ∧ S.d r = 0})
    {f s : ℝ → ℝ → ℝ} (W : Way x₁ g f s) : Tendsto (fun q => lifeLik S (f q) (s q) q) atTop atTop := by
  choose C hC using row_grows h hx₁ hle W
  set c := ∑ r, growthOf S g r
  have hc : 0 < c := by
    have e : c = g * #{r | S.fail r = true ∧ S.d r = 0} - ∑ r with S.fail r = true ∧ 0 < S.d r, ((S.d r : ℝ) - 1) := by
      rw [mul_comm, ← nsmul_eq_mul, ← sum_const, sum_filter, sum_filter, ← sum_sub_distrib]
      refine sum_congr rfl fun r _ => ?_
      rw [growthOf]
      by_cases hf : S.fail r = true <;> rcases Nat.eq_zero_or_pos (S.d r) with hd | hd
      · simp [hf, hd]
      · simp [hf, hd, hd.ne']
      · simp [hf]
      · simp [hf]
    rw [e]; linarith
  set n : ℝ := (Fintype.card ι : ℝ)
  -- `log log q` is small beside `log q`
  have small : ∀ᶠ q : ℝ in atTop, n / 2 * log (log q) ≤ c / 2 * log q := by
    have h1 : Tendsto (fun L : ℝ => n / 2 * (log L / L)) atTop (𝓝 (n / 2 * 0)) := by
      have : Tendsto (fun L : ℝ => log L / L) atTop (𝓝 0) := isLittleO_log_id_atTop.tendsto_div_nhds_zero
      exact this.const_mul _
    rw [mul_zero] at h1
    filter_upwards [tendsto_log_atTop.eventually (h1.eventually_lt_const (show 0 < c / 2 by positivity)),
      tendsto_log_atTop.eventually_gt_atTop 0] with q h2 h3
    rw [mul_div_assoc', div_lt_iff₀ h3] at h2
    exact h2.le
  have lim : Tendsto (fun q => c / 2 * log q - ∑ r, C r) atTop atTop :=
    tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.const_mul_atTop (by positivity))
  refine tendsto_atTop_mono' _ ?_ lim
  filter_upwards [(eventually_all).2 hC, small] with q h1 h2
  have h3 := sum_le_sum fun r (_ : r ∈ univ) => h1 r
  rw [sum_sub_distrib, sum_sub_distrib, ← sum_mul, sum_const, card_univ, nsmul_eq_mul] at h3
  rw [lifeLik]
  linarith

/-! ## The two lives -/

/-- The member of a law whose log has the location `μ` and the scale `σ`: its density, ... -/
noncomputable def logDens (g : ℝ → ℝ) (μ σ t : ℝ) : ℝ := g ((log t - μ) / σ) / (σ * t)

/-- ... and its chance of passing. -/
noncomputable def logPass (F : ℝ → ℝ) (μ σ t : ℝ) : ℝ := if t ≤ 0 then 1 else 1 - F ((log t - μ) / σ)

variable {F g ψ : ℝ → ℝ}

lemma logPass_facts (h : LogConcaveLaw F g ψ) (μ : ℝ) {σ : ℝ} (hσ : 0 < σ) {t : ℝ} (ht : 0 < t) :
    HasDerivAt (logPass F μ σ) (-logDens g μ σ t) t ∧ 0 < logPass F μ σ t ∧ 0 < logDens g μ σ t := by
  refine ⟨?_, ?_, ?_⟩
  · have hz : HasDerivAt (fun t => (log t - μ) / σ) (t⁻¹ / σ) t := ((hasDerivAt_log ht.ne').sub_const μ).div_const σ
    refine ((((h.density _).comp t hz).const_sub 1).congr_deriv ?_).congr_of_eventuallyEq ?_
    · rw [logDens]; field_simp
    · filter_upwards [Ioi_mem_nhds ht] with t (ht : 0 < t)
      exact ite_eq_right (not_le.2 ht)
  · rw [logPass, ite_eq_right (not_le.2 ht)]; exact sub_pos.2 (h.F_lt_one _)
  · have := h.pos ((log t - μ) / σ); rw [logDens]; positivity

lemma logHazard_eq (μ : ℝ) {σ t : ℝ} (ht : 0 < t) :
    logDens g μ σ t / logPass F μ σ t = g ((log t - μ) / σ) / (1 - F ((log t - μ) / σ)) / (σ * t) := by
  rw [logDens, logPass, ite_eq_right (not_le.2 ht), div_right_comm]

/-- The hazard of the Logistic is its chance of being below. -/
lemma logistic_hazard (z : ℝ) : lam z / (1 - Lam z) = Lam z := by
  have h1 := law_logistic.F_lt_one z
  have : lam z = Lam z * (1 - Lam z) := rfl
  rw [this, mul_div_cancel_right₀ _ (sub_pos.2 h1).ne']

lemma Lam_zero : Lam 0 = 1 / 2 := by simp [Lam]; norm_num

lemma lam_zero : lam 0 = 1 / 4 := by simp [lam]; norm_num

lemma normal_hazard (z : ℝ) : phi z / (1 - Phi z) = hazN z := by
  have hA : 0 < √(2 * π) := by positivity
  have h1 : Phi z = area z / √(2 * π) := by rw [Phi, area, MeasureTheory.integral_div]; rfl
  rw [h1, hazN, tailN, allArea_eq, phi, bell, one_sub_div hA.ne', div_div_div_cancel_right₀ hA.ne']

/-- Far out it is between `z` and `2 z`. -/
lemma normal_hazard_far {z : ℝ} (hz : 2 ≤ z) : z ≤ phi z / (1 - Phi z) ∧ phi z / (1 - Phi z) ≤ 2 * z := by
  rw [normal_hazard]
  refine ⟨(lt_hazN z).le, (hazN_far hz).2.trans ?_⟩
  have h1 : 1 / z ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hz
  have h2 : 2 / z ^ 3 ≤ 2 / 2 ^ 3 := by gcongr
  norm_num at h2
  linarith

/-- The LogLogistic with the median `x₁` and the shape `q`. -/
theorem way_logLogistic {x₁ : ℝ} (hx : 0 < x₁) :
    Way x₁ 1 (fun q => logDens lam (log x₁) (1 / q)) (fun q => logPass Lam (log x₁) (1 / q)) where
  new := Eventually.of_forall fun q => ite_eq_left le_rfl
  density := by
    filter_upwards [eventually_gt_atTop 0] with q hq t ht using logPass_facts law_logistic _ (by positivity) ht
  top := by
    refine ⟨log (4 * x₁), ?_⟩
    filter_upwards [eventually_gt_atTop 0, (tendsto_log_atTop.comp tendsto_log_atTop).eventually_ge_atTop 0] with q hq h1
    have h2 : 0 ≤ log (log q) := h1
    rw [logDens, sub_self, zero_div, lam_zero, show (1 : ℝ) / 4 / (1 / q * x₁) = q / (4 * x₁) by field_simp,
      log_div hq.ne' (by positivity)]
    linarith
  half := by
    filter_upwards [eventually_gt_atTop 0] with q hq t ht hle
    rw [logPass, ite_eq_right (not_le.2 ht)]
    have h1 : Lam ((log t - log x₁) / (1 / q)) ≤ Lam 0 := law_logistic.strictMono.monotone
      (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 (log_le_log ht hle)) (by positivity))
    rw [Lam_zero] at h1; linarith
  hazard A hA B _ d := by
    refine ⟨1 / 2, by norm_num, 1, one_pos, ?_⟩
    filter_upwards [eventually_gt_atTop 0, eventually_ge_atTop (x₁ / A)] with q hq h1 t h2 _
    have ht1 : x₁ ≤ t := by rw [div_le_iff₀ hA] at h1; linarith
    have ht : 0 < t := hx.trans_le ht1
    rw [logHazard_eq _ ht, logistic_hazard, show ∀ y : ℝ, y / (1 / q * t) = y * (q / t) by intro y; field_simp]
    have h3 : Lam 0 ≤ Lam ((log t - log x₁) / (1 / q)) := law_logistic.strictMono.monotone
      (div_nonneg (sub_nonneg.2 (log_le_log hx ht1)) (by positivity))
    rw [Lam_zero] at h3
    have h4 := (law_logistic.F_lt_one ((log t - log x₁) / (1 / q))).le
    have hqt : 0 ≤ q / t := by positivity
    exact ⟨mul_le_mul_of_nonneg_right h3 hqt, mul_le_mul_of_nonneg_right h4 hqt⟩

/-- `σ` of the page's LogNormal: `σ² = log q / q`. -/
noncomputable def sig (q : ℝ) : ℝ := √(log q / q)

lemma sig_facts {q : ℝ} (hq : 1 < q) : 0 < sig q ∧ sig q * sig q = log q / q := by
  have h1 := log_pos hq
  have h2 : 0 < log q / q := by positivity
  exact ⟨sqrt_pos.2 h2, mul_self_sqrt h2.le⟩

lemma sig_small : Tendsto sig atTop (𝓝 0) := by
  have h1 : Tendsto (fun q : ℝ => log q / q) atTop (𝓝 0) := isLittleO_log_id_atTop.tendsto_div_nhds_zero
  have := h1.sqrt
  rwa [sqrt_zero] at this

lemma Phi_zero_le : 1 / 2 ≤ 1 - Phi 0 := by
  have h1 := law_normal.flip
  have h2 : ∀ z, HasDerivAt (fun z => Phi z - (1 - Phi (-z))) 0 z := fun z => by
    refine ((law_normal.density z).sub (h1.density z)).congr_deriv ?_
    simp [phi]
  have h3 : ∀ x y, Phi x - (1 - Phi (-x)) = Phi y - (1 - Phi (-y)) :=
    is_const_of_deriv_eq_zero (fun z => (h2 z).differentiableAt) fun z => (h2 z).deriv
  have h4 : Tendsto (fun z => Phi z - (1 - Phi (-z))) atTop (𝓝 (1 - 1)) := law_normal.high.sub h1.high
  have h5 := tendsto_nhds_unique h4 (tendsto_const_nhds.congr fun z => h3 0 z)
  simp only [neg_zero] at h5
  linarith

/-- The LogNormal with the median `x₁` and `σ² = log q / q`. -/
theorem way_logNormal {x₁ : ℝ} (hx : 0 < x₁) :
    Way x₁ (1 / 2) (fun q => logDens phi (log x₁) (sig q)) (fun q => logPass Phi (log x₁) (sig q)) where
  new := Eventually.of_forall fun q => ite_eq_left le_rfl
  density := by
    filter_upwards [eventually_gt_atTop 1] with q hq t ht using logPass_facts law_normal _ (sig_facts hq).1 ht
  top := by
    refine ⟨-log (phi 0 / x₁), ?_⟩
    filter_upwards [eventually_gt_atTop 1] with q hq
    have hp := law_normal.pos 0
    have hl := log_pos hq
    have hq0 : 0 < q := by linarith
    rw [logDens, sub_self, zero_div, show phi 0 / (sig q * x₁) = phi 0 / x₁ / sig q by field_simp,
      log_div (by positivity) (sig_facts hq).1.ne', sig, log_sqrt (by positivity), log_div hl.ne' hq0.ne']
    linarith
  half := by
    filter_upwards [eventually_gt_atTop 1] with q hq t ht hle
    rw [logPass, ite_eq_right (not_le.2 ht)]
    have h1 : Phi ((log t - log x₁) / sig q) ≤ Phi 0 := law_normal.strictMono.monotone
      (div_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 (log_le_log ht hle)) (sig_facts hq).1.le)
    linarith [Phi_zero_le]
  hazard A hA B hB d := by
    refine ⟨1 / 2, by norm_num, 2 * (d + 1), by positivity, ?_⟩
    have e1 : ∀ᶠ q : ℝ in atTop, |log A - log x₁| ≤ log q / 2 := by
      filter_upwards [tendsto_log_atTop.eventually_ge_atTop (2 * |log A - log x₁|)] with q hq; linarith
    have e2 : ∀ᶠ q : ℝ in atTop, |log B - log x₁| ≤ log q := tendsto_log_atTop.eventually_ge_atTop _
    have e3 : ∀ᶠ q : ℝ in atTop, sig q < 1 / 4 := sig_small.eventually_lt_const (by norm_num)
    have e4 : ∀ᶠ q : ℝ in atTop, 1 ≤ log q := tendsto_log_atTop.eventually_ge_atTop 1
    filter_upwards [eventually_gt_atTop 1, e1, e2, e3, e4] with q hq h1 h2 h3 h4 t h5 h6
    have hq0 : 0 < q := by linarith
    obtain ⟨hσ, hσ2⟩ := sig_facts hq
    have ht : 0 < t := (mul_pos hA hq0).trans_le h5
    have l1 := log_le_log (mul_pos hA hq0) h5
    have l2 := log_le_log ht h6
    rw [log_mul hA.ne' hq0.ne'] at l1
    rw [log_mul hB.ne' (by positivity), log_pow] at l2
    -- `log (t / x₁)` between a half and `d + 1` of `log q`
    have m1 : log q / 2 ≤ log t - log x₁ := by linarith [neg_abs_le (log A - log x₁)]
    have m2 : log t - log x₁ ≤ (d + 1) * log q := by linarith [le_abs_self (log B - log x₁)]
    set y := (log t - log x₁) / sig q
    have hy : 2 ≤ y := by
      simp only [y]; rw [le_div_iff₀ hσ]; linarith
    obtain ⟨b1, b2⟩ := normal_hazard_far hy
    rw [logHazard_eq _ ht]
    have e : y / (sig q * t) = (log t - log x₁) / log q * (q / t) := by
      simp only [y]
      rw [div_div, show sig q * (sig q * t) = (sig q * sig q) * t by ring, hσ2]
      field_simp
    have hqt : 0 ≤ q / t := by positivity
    have hst : 0 < sig q * t := by positivity
    have hl : 0 < log q := by linarith
    constructor
    · refine le_trans ?_ (div_le_div_of_nonneg_right b1 hst.le)
      rw [e]
      refine mul_le_mul_of_nonneg_right ?_ hqt
      rw [le_div_iff₀ hl]; linarith
    · refine (div_le_div_of_nonneg_right b2 hst.le).trans ?_
      rw [mul_div_assoc, e, ← mul_assoc]
      refine mul_le_mul_of_nonneg_right ?_ hqt
      refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
      rw [div_le_iff₀ hl]; exact m2

/-! ## Theorem 17 (b) -/

/-- **Theorem 17 (b)** of repair.rst, of rows, for a life whose hazard goes to 0 with age: where no item failed twice and some item was watched after
its failure, the likelihood is higher with the same life and some older repair. -/
theorem older_is_likelier (h : S.Legal) (h2 : ¬Twice S) (h3 : ∃ r, 0 < S.d r) {f s : ℝ → ℝ} (hs0 : s 0 = 1)
    (hd : ∀ t, 0 < t → HasDerivAt s (-f t) t ∧ 0 < s t ∧ 0 < f t) (hc : ContinuousOn s (Set.Ici 0))
    (hz : Tendsto (fun t => f t / s t) atTop (𝓝 0)) {q : ℝ} (hq : 0 ≤ q) : ∃ q', q ≤ q' ∧ lifeLik S f s q < lifeLik S f s q' := by
  have hx := h.x_pos (untied_of_once h h2)
  set A := ∑ r, if S.d r = 0 then (if S.fail r then log (f (S.x r)) else log (s (S.x r))) else 0
  -- the later rows alone depend on `q`
  have split : ∀ q, lifeLik S f s q = A + ∑ r, if S.d r = 0 then 0 else log (s (S.u r q)) - log (s (S.v r q)) := fun q => by
    rw [lifeLik, ← sum_add_distrib]
    refine sum_congr rfl fun r _ => ?_
    by_cases h0 : S.d r = 0
    · rw [ite_eq_left h0, ite_eq_left h0, Rows.u, (h.start r h0).2, zero_add, hs0, log_one, sub_zero, add_zero]
    · have hf : ¬S.fail r = true := fun hf => h2 ⟨r, hf, Nat.pos_of_ne_zero h0⟩
      rw [ite_eq_right h0, ite_eq_right h0, ite_eq_right hf, zero_add]
  have anti : StrictAntiOn s (Set.Ici 0) := by
    refine strictAntiOn_of_deriv_neg (convex_Ici 0) hc fun t ht => ?_
    rw [interior_Ici] at ht
    rw [(hd t ht).1.deriv]; linarith [(hd t ht).2.2]
  have neg : (∑ r, if S.d r = 0 then 0 else log (s (S.u r q)) - log (s (S.v r q))) < 0 := by
    have each : ∀ r, S.d r ≠ 0 → log (s (S.u r q)) - log (s (S.v r q)) < 0 := fun r _ => by
      have hv := h.v_nonneg r hq
      have hu := h.u_pos (hx r) hq
      exact sub_neg.2 (log_lt_log (hd _ hu).2.1 (anti hv hu.le (lt_add_of_pos_right _ (hx r))))
    obtain ⟨r, hr⟩ := h3
    refine sum_neg' (fun r _ => ?_) ⟨r, mem_univ _, ?_⟩
    · split_ifs with h0
      · exact le_rfl
      · exact (each r h0).le
    · rw [ite_eq_right hr.ne']; exact each r hr.ne'
  have lim : Tendsto (fun q => ∑ r, if S.d r = 0 then 0 else log (s (S.u r q)) - log (s (S.v r q))) atTop (𝓝 0) := by
    rw [show 𝓝 (0 : ℝ) = 𝓝 (∑ _r : ι, (0 : ℝ)) by simp]
    refine tendsto_finsetSum _ fun r _ => ?_
    split_ifs with h0
    · exact tendsto_const_nhds
    · have hV := (h.later r (Nat.pos_of_ne_zero h0)).1
      have far : Tendsto (S.v r) atTop atTop := by
        refine tendsto_atTop_mono' _ ?_ (tendsto_id.const_mul_atTop hV.lead)
        filter_upwards [eventually_ge_atTop 1] with q hq
        calc S.a r * q ≤ S.a r * q ^ S.d r := mul_le_mul_of_nonneg_left (le_self_pow₀ hq h0) hV.lead.le
          _ ≤ _ := hV.lead_le (Nat.pos_of_ne_zero h0) (by linarith)
      rw [Metric.tendsto_atTop']
      intro ε hε
      obtain ⟨T, hT⟩ := eventually_atTop.1 (hz.eventually_lt_const (show 0 < ε / (2 * S.x r) by have := hx r; positivity))
      obtain ⟨Q, hQ⟩ := eventually_atTop.1 (far.eventually_ge_atTop (max T 1))
      refine ⟨max Q 0, fun q hq => ?_⟩
      have h4 := hQ q ((le_max_left _ _).trans hq.le)
      have hq0 : 0 ≤ q := (le_max_right _ _).trans hq.le
      have hv1 : 1 ≤ S.v r q := (le_max_right _ _).trans h4
      have h5 := log_pass_ge (f := f) (s := s) (fun t ht => ⟨(hd t ht).1, (hd t ht).2.1⟩) (show 0 < S.v r q by linarith) (hx r).le
        fun t h6 _ => (hT t (((le_max_left _ _).trans h4).trans h6)).le
      have hu := h.u_pos (hx r) hq0
      have h7 : log (s (S.u r q)) - log (s (S.v r q)) < 0 :=
        sub_neg.2 (log_lt_log (hd _ hu).2.1 (anti (h.v_nonneg r hq0) hu.le (lt_add_of_pos_right _ (hx r))))
      have h8 : ε / (2 * S.x r) * S.x r = ε / 2 := by have := (hx r).ne'; field_simp
      rw [h8] at h5
      have h9 : -(ε / 2) ≤ log (s (S.u r q)) - log (s (S.v r q)) := h5
      rw [Real.dist_eq, sub_zero, abs_of_neg h7]
      linarith
  obtain ⟨q', h4, h5⟩ := ((lim.eventually_const_lt neg).and (eventually_ge_atTop q)).exists
  exact ⟨q', h5, by rw [split, split]; linarith⟩

lemma logPass_continuous (h : LogConcaveLaw F g ψ) (μ : ℝ) {σ : ℝ} (hσ : 0 < σ) : ContinuousOn (logPass F μ σ) (Set.Ici 0) := by
  intro x hx
  rcases (show 0 ≤ x from hx).eq_or_lt with rfl | hx0
  · have h0 : logPass F μ σ 0 = 1 := ite_eq_left le_rfl
    rw [ContinuousWithinAt, h0]
    have lim : Tendsto (fun x => 1 - F ((log x - μ) / σ)) (𝓝[>] 0) (𝓝 (1 - 0)) :=
      (h.low.comp ((tendsto_atBot_add_const_right _ (-μ) tendsto_log_nhdsGT_zero).atBot_div_const hσ)).const_sub 1
    rw [sub_zero] at lim
    rw [← Set.insert_Ioi, nhdsWithin_insert, tendsto_sup]
    refine ⟨by have := tendsto_pure_nhds (logPass F μ σ) 0; rwa [h0] at this, lim.congr' ?_⟩
    filter_upwards [self_mem_nhdsWithin] with x (hx : 0 < x)
    exact (ite_eq_right (not_le.2 hx)).symm
  · exact (logPass_facts h μ hσ hx0).1.continuousAt.continuousWithinAt

lemma logLogistic_tires (μ : ℝ) {σ : ℝ} (hσ : 0 < σ) : Tendsto (fun t => logDens lam μ σ t / logPass Lam μ σ t) atTop (𝓝 0) := by
  have lim : Tendsto (fun t => 1 / (σ * t)) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_id.const_mul_atTop hσ)
  refine squeeze_zero' ?_ ?_ lim <;> filter_upwards [eventually_gt_atTop 0] with t ht <;> rw [logHazard_eq _ ht, logistic_hazard]
  · have := law_logistic.F_pos ((log t - μ) / σ); positivity
  · exact div_le_div_of_nonneg_right (law_logistic.F_lt_one _).le (by positivity)

lemma logNormal_tires (μ : ℝ) {σ : ℝ} (hσ : 0 < σ) : Tendsto (fun t => logDens phi μ σ t / logPass Phi μ σ t) atTop (𝓝 0) := by
  have l1 : Tendsto (fun t : ℝ => log t / t) atTop (𝓝 0) := isLittleO_log_id_atTop.tendsto_div_nhds_zero
  have l2 : Tendsto (fun t : ℝ => μ / t) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
  have lim : Tendsto (fun t => 2 / (σ * σ) * (log t / t - μ / t)) atTop (𝓝 0) := by
    simpa using (l1.sub l2).const_mul (2 / (σ * σ))
  have big : ∀ᶠ t : ℝ in atTop, 2 ≤ (log t - μ) / σ :=
    ((tendsto_atTop_add_const_right _ (-μ) tendsto_log_atTop).atTop_div_const hσ).eventually_ge_atTop 2
  refine squeeze_zero' ?_ ?_ lim <;> filter_upwards [eventually_gt_atTop 0, big] with t ht hy <;> rw [logHazard_eq _ ht] <;>
    obtain ⟨b1, b2⟩ := normal_hazard_far hy
  · exact div_nonneg (by linarith) (by positivity)
  · refine (div_le_div_of_nonneg_right b2 (by positivity)).trans (le_of_eq ?_)
    field_simp

#print axioms old_no_ceiling
#print axioms way_logLogistic
#print axioms way_logNormal
#print axioms older_is_likelier

end Surpyval.RepairOld
