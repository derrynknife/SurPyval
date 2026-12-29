import SurpyvalProofs.MultistateIllness

/-!
# Healthy, ill and dead without recovery: two best answers

Theorem 14 of `docs/proofs/multistate.rst`: the only moves are from healthy to ill and from ill to dead, and of units seen healthy only
their deaths are seen, at the known times `t i` later (a unit for each `i`). The density is `both lam mu (t i)`, that of the
sum of two Exponential times.
-/

open Real Set Filter Topology MeasureTheory
open Surpyval.MultistateWindows

namespace Surpyval.MultistateIllness

variable {ρ : Type*} [Fintype ρ]

/-- The log-likelihood of the deaths. -/
noncomputable def deaths (t : ρ → ℝ) (lam mu : ℝ) : ℝ := ∑ i, log (both lam mu (t i))

def IsBestPair (t : ρ → ℝ) (lam mu : ℝ) : Prop :=
  0 < lam ∧ 0 < mu ∧ ∀ l m, 0 < l → 0 < m → deaths t l m ≤ deaths t lam mu

lemma both_pos {lam mu t : ℝ} (hl : 0 < lam) (hm : 0 < mu) (ht : 0 < t) : 0 < both lam mu t :=
  mul_pos (mul_pos hl hm) (g_pos _ _ ht)

lemma deaths_comm (t : ρ → ℝ) (lam mu : ℝ) : deaths t lam mu = deaths t mu lam :=
  Finset.sum_congr rfl fun i _ => by rw [both_comm]

/-- `sinh x ≥ x + x³ / 6`. -/
lemma sinh_ge {x : ℝ} (hx : 0 ≤ x) : x + x ^ 3 / 6 ≤ sinh x := by
  have h1 : ∀ x : ℝ, 0 ≤ x → 0 ≤ sinh x - x := fun x hx => nonneg_of_deriv (f := fun x => sinh x - x)
    (fun x => (hasDerivAt_sinh x).sub (hasDerivAt_id x)) (by simp) (fun x _ => by linarith [one_le_cosh x]) hx
  have h2 : ∀ x : ℝ, 0 ≤ x → 0 ≤ cosh x - (1 + x ^ 2 / 2) := fun x hx =>
    nonneg_of_deriv (f := fun x => cosh x - (1 + x ^ 2 / 2)) (f' := fun x => sinh x - x)
      (fun x => ((hasDerivAt_cosh x).sub (((hasDerivAt_pow 2 x).div_const 2).const_add 1)).congr_deriv (by simp)) (by simp) h1 hx
  have := nonneg_of_deriv (f := fun x => sinh x - (x + x ^ 3 / 6)) (f' := fun x => cosh x - (1 + x ^ 2 / 2))
    (fun x => ((hasDerivAt_sinh x).sub ((hasDerivAt_id x).add ((hasDerivAt_pow 3 x).div_const 6))).congr_deriv (by
      simp; ring)) (by simp) h2 hx
  linarith

/-- At `σ + h` and `σ - h` the density is that at `σ`, twice, times `(1 - h² / σ²) sinh (h t) / (h t)`. -/
lemma both_split {σ h t : ℝ} (hσ : 0 < σ) (hh : 0 < h) (ht : 0 < t) (hhσ : h < σ) :
    both σ σ t * ((1 - h ^ 2 / σ ^ 2) * (1 + h ^ 2 * t ^ 2 / 6)) ≤ both (σ + h) (σ - h) t := by
  have h1 := g_mul (σ + h) (σ - h) t
  have e0 : g σ σ t = t * exp (-(σ * t)) := by
    have : (fun u : ℝ => exp (-(σ * u) - σ * (t - u))) = fun _ => exp (-(σ * t)) := by ext u; congr 1; ring
    rw [g, this]; simp
  have e1 : exp (-((σ - h) * t)) - exp (-((σ + h) * t)) = exp (-(σ * t)) * (2 * sinh (h * t)) := by
    rw [sinh_eq, show -((σ - h) * t) = -(σ * t) + h * t by ring, show -((σ + h) * t) = -(σ * t) + -(h * t) by ring,
      exp_add, exp_add]; ring
  have e2 : g (σ + h) (σ - h) t = exp (-(σ * t)) * (sinh (h * t) / h) := by
    have : (σ + h - (σ - h)) = 2 * h := by ring
    rw [this, e1] at h1
    field_simp
    linarith
  have h2 : t * (1 + h ^ 2 * t ^ 2 / 6) ≤ sinh (h * t) / h := by
    rw [le_div_iff₀ hh]
    refine le_trans (le_of_eq ?_) (sinh_ge (mul_pos hh ht).le)
    ring
  have h3 : 0 < (σ + h) * (σ - h) := mul_pos (by linarith) (by linarith)
  have h4 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 (exp_pos (-(σ * t))).le) h3.le
  unfold both
  rw [e0, e2]
  refine le_trans (le_of_eq ?_) h4
  field_simp
  ring

/-- **Theorem 14** of multistate.rst, more than one: if `∑ t² / n > 1.5 (∑ t / n)²` no best answer has two equal rates, and the one with the
rates exchanged is another, as good. -/
theorem illness_two_best [Nonempty ρ] {t : ρ → ℝ} (ht : ∀ i, 0 < t i)
    (hspread : 1.5 * ((∑ i, t i) / Fintype.card ρ) ^ 2 < (∑ i, t i ^ 2) / Fintype.card ρ) {lam mu : ℝ}
    (hb : IsBestPair t lam mu) : lam ≠ mu ∧ IsBestPair t mu lam := by
  refine ⟨?_, hb.2.1, hb.1, fun l m hl hm => by rw [deaths_comm t mu lam]; exact hb.2.2 l m hl hm⟩
  rintro rfl
  obtain ⟨hσ, -, hb⟩ := hb
  set n : ℝ := (Fintype.card ρ : ℝ)
  have hn : 0 < n := Nat.cast_pos.mpr Fintype.card_pos
  have hT : 0 < ∑ i, t i := Finset.sum_pos (fun i _ => ht i) Finset.univ_nonempty
  -- with equal rates, `σ = 2 n / ∑ t`
  have e0 : ∀ s, 0 < s → deaths t s s = 2 * n * log s - s * ∑ i, t i + ∑ i, log (t i) := fun s hs => by
    have : ∀ i, log (both s s (t i)) = 2 * log s - s * t i + log (t i) := fun i => by
      have e : g s s (t i) = t i * exp (-(s * t i)) := by
        have : (fun u : ℝ => exp (-(s * u) - s * (t i - u))) = fun _ => exp (-(s * t i)) := by ext u; congr 1; ring
        rw [g, this]; simp
      rw [both, e, log_mul (mul_pos hs hs).ne' (mul_pos (ht i) (exp_pos _)).ne', log_mul hs.ne' hs.ne',
        log_mul (ht i).ne' (exp_pos _).ne', log_exp]; ring
    rw [deaths, Finset.sum_congr rfl fun i _ => this i, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, nsmul_eq_mul, Finset.mul_sum]; ring
  have hσ' : 2 * n / lam = ∑ i, t i := by
    have hd : HasDerivAt (fun s => 2 * n * log s - s * ∑ i, t i + ∑ i, log (t i)) (2 * n * lam⁻¹ - 1 * ∑ i, t i) lam :=
      (((hasDerivAt_log hσ.ne').const_mul (2 * n)).sub ((hasDerivAt_id lam).mul_const _)).add_const _
    have hmax : IsLocalMax (fun s => 2 * n * log s - s * ∑ i, t i + ∑ i, log (t i)) lam := by
      filter_upwards [lt_mem_nhds hσ] with s hs
      rw [← e0 s hs, ← e0 lam hσ]; exact hb s s hs hs
    have := hmax.hasDerivAt_eq_zero hd
    rw [div_eq_mul_inv]; linarith
  -- in `y = h²` the gain has a slope above 0
  have hgain : HasDerivAt (fun y : ℝ => ∑ i, (log (1 - y / lam ^ 2) + log (1 + y * t i ^ 2 / 6)))
      (∑ i, (-(1 / lam ^ 2) + t i ^ 2 / 6)) 0 := by
    refine HasDerivAt.fun_sum fun i _ => ?_
    have a1 : HasDerivAt (fun y : ℝ => 1 - y / lam ^ 2) (-(1 / lam ^ 2)) 0 := ((hasDerivAt_id (0 : ℝ)).div_const _).const_sub 1
    have a2 : HasDerivAt (fun y : ℝ => 1 + y * t i ^ 2 / 6) (1 * t i ^ 2 / 6) 0 :=
      (((hasDerivAt_id (0 : ℝ)).mul_const _).div_const 6).const_add 1
    exact ((a1.log (by simp)).add (a2.log (by simp))).congr_deriv (by simp)
  have hslope : 0 < ∑ i, (-(1 / lam ^ 2) + t i ^ 2 / 6) := by
    have h1 : ∑ i, (-(1 / lam ^ 2) + t i ^ 2 / 6) = (∑ i, t i ^ 2) / 6 - n / lam ^ 2 := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Finset.sum_div]; ring
    rw [h1, sub_pos]
    have h2 : n / lam ^ 2 = (∑ i, t i) ^ 2 / (4 * n) := by rw [← hσ']; field_simp; ring
    rw [h2, div_lt_div_iff₀ (by positivity) (by norm_num)]
    have h3 : 1.5 * ((∑ i, t i) / n) ^ 2 * n ^ 2 < (∑ i, t i ^ 2) / n * n ^ 2 := mul_lt_mul_of_pos_right hspread (by positivity)
    have e1 : 1.5 * ((∑ i, t i) / n) ^ 2 * n ^ 2 = 1.5 * (∑ i, t i) ^ 2 := by field_simp
    have e2 : (∑ i, t i ^ 2) / n * n ^ 2 = (∑ i, t i ^ 2) * n := by field_simp
    rw [e1, e2] at h3
    nlinarith
  have hpos := hgain.tendsto_slope_zero_right.eventually (lt_mem_nhds hslope)
  have hsmall : ∀ᶠ y : ℝ in 𝓝[>] 0, y < lam ^ 2 := nhdsWithin_le_nhds (Iio_mem_nhds (by positivity))
  obtain ⟨y, ⟨hy, hys⟩, hyg⟩ := ((eventually_mem_nhdsWithin.and hsmall).and hpos).exists
  have hy : 0 < y := hy
  simp only [zero_add, zero_div, sub_zero, zero_mul, add_zero, log_one, Finset.sum_const_zero, smul_eq_mul] at hyg
  have hg := (mul_pos_iff_of_pos_left (inv_pos.mpr hy)).mp hyg
  set h := √y
  have hh : 0 < h := sqrt_pos.mpr hy
  have hh2 : h ^ 2 = y := sq_sqrt hy.le
  have hlt : h < lam := by rw [← hh2] at hys; exact lt_of_pow_lt_pow_left₀ 2 hσ.le hys
  have hfac : 0 < 1 - y / lam ^ 2 := by rw [sub_pos, div_lt_one (by positivity)]; exact hys
  have : deaths t lam lam + ∑ i, (log (1 - y / lam ^ 2) + log (1 + y * t i ^ 2 / 6)) ≤ deaths t (lam + h) (lam - h) := by
    rw [deaths, deaths, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have h1 := both_split hσ hh (ht i) hlt
    rw [hh2] at h1
    have h2 : 0 < 1 + y * t i ^ 2 / 6 := by have := ht i; positivity
    have h3 := both_pos hσ hσ (ht i)
    have h4 := log_le_log (mul_pos h3 (mul_pos hfac h2)) h1
    rwa [log_mul h3.ne' (mul_pos hfac h2).ne', log_mul hfac.ne' h2.ne'] at h4
  linarith [hb (lam + h) (lam - h) (by linarith) (by linarith)]

/-! ## There is a best answer -/

/-- With one rate larger the density is at most that of the other time, times `a / (a - b)`. -/
lemma both_le_ratio {a b t : ℝ} (hb : 0 < b) (hab : b < a) : both a b t ≤ a / (a - b) * (b * exp (-(b * t))) := by
  have h := g_mul a b t
  have hd : 0 < a - b := by linarith
  have e : both a b t = a / (a - b) * (b * (exp (-(b * t)) - exp (-(a * t)))) := by
    rw [← h]; unfold both; field_simp
  rw [e]
  have : 0 < a := by linarith
  refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith [exp_pos (-(a * t))]) hb.le) (by positivity)

/-- The density of the sum is at most the highest of that of either time. -/
lemma both_le_rate {a b t : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (ht : 0 ≤ t) : both a b t ≤ b := by
  have e : both a b t = ∫ u in (0 : ℝ)..t, b * exp (-(b * (t - u))) * (a * exp (-(a * u))) := by
    rw [both, g, ← intervalIntegral.integral_const_mul]
    congr 1; ext u; rw [sub_eq_add_neg, exp_add]; ring
  rw [e]
  have h1 : ∫ u in (0 : ℝ)..t, b * exp (-(b * (t - u))) * (a * exp (-(a * u))) ≤ ∫ u in (0 : ℝ)..t, b * (a * exp (-(a * u))) := by
    refine intervalIntegral.integral_mono_on ht (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _) fun u hu => ?_
    refine mul_le_mul_of_nonneg_right (mul_le_of_le_one_right hb (exp_le_one_iff.mpr ?_)) (by positivity)
    nlinarith [mul_nonneg hb (sub_nonneg.mpr hu.2)]
  refine h1.trans ?_
  rw [intervalIntegral.integral_const_mul]
  exact mul_le_of_le_one_right hb (rate_integral_le a 0 t le_rfl ha)

lemma both_continuousAt {lam mu t : ℝ} (ht : 0 < t) (hl : 0 < lam) (hm : 0 < mu) :
    ContinuousAt (fun q : ℝ × ℝ => log (both q.1 q.2 t)) (lam, mu) := by
  have hg : Continuous fun q : ℝ × ℝ => g q.1 q.2 t :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (by fun_prop) _ _
  have hb : Continuous fun q : ℝ × ℝ => both q.1 q.2 t := (continuous_fst.mul continuous_snd).mul hg
  exact hb.continuousAt.log (both_pos hl hm ht).ne'

/-- **Theorem 14** of multistate.rst: there is a best answer. -/
theorem illness_best_exists [Nonempty ρ] {t : ρ → ℝ} (ht : ∀ i, 0 < t i) : ∃ lam mu, IsBestPair t lam mu := by
  set n : ℝ := (Fintype.card ρ : ℝ)
  have hn : 0 < n := Nat.cast_pos.mpr Fintype.card_pos
  have hT : 0 < ∑ i, t i := Finset.sum_pos (fun i _ => ht i) Finset.univ_nonempty
  -- one time alone, and its best rate
  set one : ℝ → ℝ := fun v => n * log v - v * ∑ i, t i
  have eone : ∀ v, ∑ i, (log v - v * t i) = one v := fun v => by
    simp only [one]
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Finset.mul_sum]
  set v := n / ∑ i, t i
  have hv : 0 < v := div_pos hn hT
  have hone : ∀ m, 0 < m → one m ≤ one v := fun m hm => by
    have h1 : log m ≤ log v + (m - v) / v := by
      have h := log_le_sub_one_of_pos (div_pos hm hv)
      rw [log_div hm.ne' hv.ne'] at h
      rw [sub_div, div_self hv.ne']; linarith
    have h2 := mul_le_mul_of_nonneg_left h1 hn.le
    have e : n * ((m - v) / v) = (m - v) * ∑ i, t i := by simp only [v]; field_simp
    simp only [one]
    rw [mul_add, e] at h2
    linarith
  -- two times can be better than one
  obtain ⟨a, hav, ha⟩ : ∃ a, v < a ∧ one v < deaths t a v := by
    have key : ∀ i, ∀ᶠ a : ℝ in atTop, v < a ∧ log v - v * t i < log (both a v (t i)) := fun i => by
      have h1 : Tendsto (fun a : ℝ => a * exp (-(t i * a))) atTop (𝓝 0) := by
        have := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 1 (t i) (ht i))
        simpa using this
      have h2 : ∀ᶠ a : ℝ in atTop, a * exp (-(t i * a)) < v * exp (-(v * t i)) :=
        h1.eventually (gt_mem_nhds (mul_pos hv (exp_pos _)))
      filter_upwards [eventually_gt_atTop v, h2] with a hav h2
      refine ⟨hav, ?_⟩
      have ha0 : 0 < a := hv.trans hav
      have h3 := g_mul a v (t i)
      have hd : 0 < a - v := by linarith
      have h4 : v * exp (-(v * t i)) < both a v (t i) := by
        have e : (a - v) * both a v (t i) = a * v * (exp (-(v * t i)) - exp (-(a * t i))) := by rw [← h3]; unfold both; ring
        refine lt_of_mul_lt_mul_left ?_ hd.le
        rw [e]
        rw [mul_comm (t i) a] at h2
        nlinarith [mul_lt_mul_of_pos_left h2 hv]
      have h5 := log_lt_log (mul_pos hv (exp_pos _)) h4
      rw [log_mul hv.ne' (exp_pos _).ne', log_exp] at h5
      linarith
    obtain ⟨a, ha⟩ := (eventually_all.mpr key).exists
    refine ⟨a, (ha (Classical.arbitrary ρ)).1, ?_⟩
    rw [← eone]
    exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => (ha i).2
  set L := deaths t a v
  -- the ratio of the rates of a pair that is as good is bounded
  obtain ⟨c, hc1, hc⟩ : ∃ c : ℝ, 1 < c ∧ ∀ x y, 0 < y → c * y ≤ x → deaths t x y < L := by
    have hd : 0 < (L - one v) / n := div_pos (by linarith) hn
    have he : 1 < exp ((L - one v) / n) := one_lt_exp_iff.mpr hd
    set q := exp ((L - one v) / n)
    obtain ⟨c, hc1, hc2⟩ : ∃ c : ℝ, 1 < c ∧ c / (c - 1) < q := by
      refine ⟨2 * q / (q - 1), ?_, ?_⟩
      · rw [lt_div_iff₀ (by linarith)]; linarith
      · have h1 : 2 * q / (q - 1) - 1 = (q + 1) / (q - 1) := by field_simp [(by linarith : q - 1 ≠ 0)]; ring
        rw [h1, div_div_div_cancel_right₀ (by linarith : q - 1 ≠ 0), div_lt_iff₀ (by linarith)]
        nlinarith
    refine ⟨c, hc1, fun x y hy hxy => ?_⟩
    have hyx : y < x := by nlinarith
    have hx : 0 < x := hy.trans hyx
    have h1 : x / (x - y) ≤ c / (c - 1) := by
      rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith
    have h2 : ∀ i, log (both x y (t i)) ≤ log (x / (x - y)) + (log y - y * t i) := fun i => by
      have h3 := log_le_log (both_pos hx hy (ht i)) (both_le_ratio (t := t i) hy hyx)
      have h4 : 0 < x / (x - y) := div_pos hx (by linarith)
      rw [log_mul h4.ne' (mul_pos hy (exp_pos _)).ne', log_mul hy.ne' (exp_pos _).ne', log_exp] at h3
      linarith
    have h3 : deaths t x y ≤ n * log (x / (x - y)) + one y := by
      refine (Finset.sum_le_sum fun i _ => h2 i).trans (le_of_eq ?_)
      rw [Finset.sum_add_distrib, eone, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    have h4 : log (x / (x - y)) < (L - one v) / n := by
      rw [← log_exp ((L - one v) / n)]
      exact log_lt_log (div_pos hx (by linarith)) (lt_of_le_of_lt h1 hc2)
    have h5 : n * log (x / (x - y)) < L - one v := by
      have := mul_lt_mul_of_pos_left h4 hn
      rwa [mul_div_cancel₀ _ hn.ne'] at this
    linarith [hone y hy]
  -- so are the rates, up and down
  have hup : Tendsto (fun y : ℝ => n * log c + ∑ i, log (t i) + (2 * n * log y - y * ∑ i, t i)) atTop atBot := by
    refine tendsto_atBot_add_const_left _ _ ?_
    have hlog : Tendsto (fun L : ℝ => 2 * n * (log L / L) - ∑ i, t i) atTop (𝓝 (2 * n * 0 - ∑ i, t i)) :=
      ((isLittleO_log_id_atTop.tendsto_div_nhds_zero : Tendsto (fun x => log x / id x) atTop (𝓝 0)).const_mul _).sub_const _
    refine (tendsto_id.atTop_mul_neg (by linarith : 2 * n * 0 - ∑ i, t i < 0) hlog).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with L hL
    simp only [id]; field_simp
  obtain ⟨U, hU⟩ := eventually_atTop.mp (hup.eventually (eventually_lt_atBot L))
  set lo := min (exp ((L - 1) / n)) (min v a)
  set hi := c * max U (max v a)
  have hlo : 0 < lo := lt_min (exp_pos _) (lt_min hv (hv.trans hav))
  have hM : 0 < max U (max v a) := lt_max_of_lt_right (lt_max_of_lt_left hv)
  have hcov : ∀ x y, 0 < y → y ≤ x → L ≤ deaths t x y → lo ≤ y ∧ x ≤ hi := fun x y hy hyx hL => by
    have hx : 0 < x := lt_of_lt_of_le hy hyx
    have hratio : x < c * y := by
      by_contra h
      exact absurd (hc x y hy (not_lt.mp h)) (not_lt.mpr hL)
    constructor
    · have h1 : deaths t x y ≤ n * log y := by
        refine (Finset.sum_le_sum fun i _ => log_le_log (both_pos hx hy (ht i)) (both_le_rate hx.le hy.le (ht i).le)).trans
          (le_of_eq ?_)
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      have h2 : (L - 1) / n ≤ log y := by rw [div_le_iff₀ hn]; linarith
      exact (min_le_left _ _).trans ((exp_le_exp.mpr h2).trans (exp_log hy).le)
    · have h1 : deaths t x y ≤ n * log c + ∑ i, log (t i) + (2 * n * log y - y * ∑ i, t i) := by
        have h2 : ∀ i, log (both x y (t i)) ≤ log c + log (t i) + (2 * log y - y * t i) := fun i => by
          have h3 : both x y (t i) ≤ (c * y) * y * (t i * exp (-(y * t i))) := by
            have : g x y (t i) ≤ t i * exp (-(y * t i)) := by
              have h4 : g x y (t i) ≤ ∫ _ in (0 : ℝ)..t i, exp (-(y * t i)) := by
                refine intervalIntegral.integral_mono_on (ht i).le ((cont _ _ _).intervalIntegrable _ _)
                  (Continuous.intervalIntegrable (by fun_prop) _ _) fun u hu => exp_le_exp.mpr ?_
                nlinarith [mul_le_mul_of_nonneg_right hyx hu.1]
              simpa using h4
            exact mul_le_mul (mul_le_mul_of_nonneg_right hratio.le hy.le) this (g_nonneg _ _ (ht i).le) (by positivity)
          have hc0 : 0 < c := by linarith
          have h5 := log_le_log (both_pos hx hy (ht i)) h3
          rw [log_mul (by positivity) (mul_pos (ht i) (exp_pos _)).ne', log_mul (by positivity) hy.ne', log_mul hc0.ne' hy.ne',
            log_mul (ht i).ne' (exp_pos _).ne', log_exp] at h5
          linarith
        refine (Finset.sum_le_sum fun i _ => h2 i).trans (le_of_eq ?_)
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const, Finset.sum_const,
          Finset.card_univ, nsmul_eq_mul, nsmul_eq_mul, Finset.mul_sum]; ring
      have h3 : y < U := by
        by_contra h
        have := hU y (not_lt.mp h)
        linarith
      exact hratio.le.trans (mul_le_mul_of_nonneg_left (h3.le.trans (le_max_left _ _)) (by linarith))
  have hmem : (a, v) ∈ Icc lo hi ×ˢ Icc lo hi := by
    have h1 : lo ≤ v := (min_le_right _ _).trans (min_le_left _ _)
    have h2 : lo ≤ a := (min_le_right _ _).trans (min_le_right _ _)
    have h3 : max U (max v a) ≤ hi := by simp only [hi]; nlinarith
    exact ⟨⟨h2, ((le_max_right _ _).trans (le_max_right _ _)).trans h3⟩,
      ⟨h1, ((le_max_left _ _).trans (le_max_right _ _)).trans h3⟩⟩
  have hcont : ContinuousOn (fun q : ℝ × ℝ => deaths t q.1 q.2) (Icc lo hi ×ˢ Icc lo hi) := fun q hq =>
    (tendsto_finsetSum _ fun i _ => both_continuousAt (ht i) (lt_of_lt_of_le hlo hq.1.1) (lt_of_lt_of_le hlo hq.2.1)).mono_left
      nhdsWithin_le_nhds
  obtain ⟨⟨x, y⟩, hq, hmax⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMaxOn ⟨_, hmem⟩ hcont
  have hLbest : L ≤ deaths t x y := isMaxOn_iff.mp hmax (a, v) hmem
  refine ⟨x, y, lt_of_lt_of_le hlo hq.1.1, lt_of_lt_of_le hlo hq.2.1, ?_⟩
  -- any other pair is in the square, or not as good
  have fin : ∀ l m, 0 < m → m ≤ l → deaths t l m ≤ deaths t x y := fun l m hm hml => by
    by_cases h : L ≤ deaths t l m
    · obtain ⟨h1, h2⟩ := hcov l m hm hml h
      exact isMaxOn_iff.mp hmax (l, m) ⟨⟨h1.trans hml, h2⟩, ⟨h1, hml.trans h2⟩⟩
    · linarith
  intro l m hl hm
  rcases le_total m l with h | h
  · exact fin l m hm h
  · rw [deaths_comm]; exact fin m l hl h

end Surpyval.MultistateIllness

#print axioms Surpyval.MultistateIllness.illness_two_best
#print axioms Surpyval.MultistateIllness.illness_best_exists
