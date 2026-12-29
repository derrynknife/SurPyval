import SurpyvalProofs.GrowthInflectionNone

/-!
# `InflectionS`: a condition on the data that is enough for a best curve

Theorem 9a of `docs/proofs/growth.rst`: every system watched from the time 0, failures at known times, two of them different and none 0. `growth_best_beside_flat` is the first condition, at the best of the rates `1 / (1 + τ t) ^ 2`, and `growth_best_beside_rise` the second, at the best of the exponentially rising rates.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionEnough

open GrowthRates GrowthInflectionCurve GrowthInflectionModel GrowthInflectionShares GrowthInflectionBeyond GrowthInflectionLimits GrowthInflectionWays GrowthInflectionSlopes GrowthInflectionNone

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-- The data of Theorem 9a: counts are not among them. -/
structure From0 [IsEmpty κ] (D : History ι κ σ) : Prop where
  legal : D.Legal
  a : ∀ j, D.a j = 0
  x : ∀ i, 0 < D.x i
  two : ∃ i i', D.x i ≠ D.x i'

variable [IsEmpty κ]

lemma early_sig (h : From0 D) {b ψ : ℝ} (hb : 0 < b) (hψ : -1 < ψ) (hs : 0 ≤ sig (b, ψ)) : profile D (infl b ψ) = profile D (early 0 (b ^ 2 / 4) (sig (b, ψ))) := by
  have p : 0 < 1 + ψ := by linarith
  have f0 : From D 0 := ⟨le_rfl, h.legal.a_nonneg⟩
  have c : 0 < b * (1 + ψ) / (1 + ψ) ^ 2 := by positivity
  refine (profile_of h.legal f0 c (fun t ht => ?_) (early_profile h.legal f0 (by positivity) hs).1).2
  have e := (infl_eq hb hψ le_rfl ht).2
  simp only [cc_zero, ss_zero, mul_zero, mul_one, add_zero, zero_add] at e
  have y := yy_pos (β := b ^ 2 / 4) hs (sub_nonneg.2 ht)
  have e2 : (1 + ψ) * cc (b ^ 2 / 4) (t - 0) + b / 2 * (1 - ψ) * ss (b ^ 2 / 4) (t - 0) = (1 + ψ) * yy (b ^ 2 / 4) (sig (b, ψ)) (t - 0) := by unfold yy sig; field_simp
  rw [e, e2]; unfold early; field_simp

lemma some_x (h : From0 D) : Nonempty ι := ⟨h.two.choose⟩

/-- As `σ` goes to infinity. -/
lemma start_falls (h : From0 D) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) {B : ℝ} (tb : Tendsto (fun n => (u n).1) atTop (𝓝 B)) (ts : Tendsto (fun n => sig (u n)) atTop atTop) : Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop atBot := by
  classical
  have := some_x h
  have := some_stretch h.legal
  obtain ⟨j0, hj0⟩ := Finite.exists_min D.e
  have he : 0 < D.e j0 := by have := h.legal.a_lt j0; rwa [h.a] at this
  set β₁ := (B + 1) ^ 2 / 4 with eβ
  set W := ∑ i, D.w i with eW
  have W0 : 0 < W := Finset.sum_pos (fun i _ => h.legal.w_pos i) Finset.univ_nonempty
  set q := cc β₁ (D.e j0) / ss β₁ (D.e j0) with eq
  have hq : 0 < q := div_pos (one_pos.trans_le (one_le_cc _ _)) (ss_pos _ he)
  set K := -(2 * ∑ i, D.w i * log (D.x i)) + D.N * log (1 + q) - D.N * log (GrowthNear.from0J D) with eK
  have lim : Tendsto (fun n => K - W * log (sig (u n))) atTop atBot := by
    have := (tendsto_log_atTop.comp ts).const_mul_atTop W0
    exact tendsto_atBot_add_const_left _ K (tendsto_neg_atTop_atBot.comp this) |>.congr fun n => by simp only [Function.comp]; ring
  refine tendsto_atBot_mono' _ ?_ lim
  have B1 : ∀ᶠ n in atTop, (u n).1 < B + 1 := tb.eventually (gt_mem_nhds (by linarith))
  filter_upwards [B1, ts.eventually_ge_atTop 1] with n h1 h2
  have hb := (hu n).1
  have hS : 0 < sig (u n) := by linarith
  have e := early_sig h hb (hu n).2 hS.le
  rw [e]
  have hβ : (u n).1 ^ 2 / 4 ≤ β₁ := by rw [eβ]; have := pow_le_pow_left₀ hb.le h1.le 2; linarith
  have t := growth_early h.legal h.x ⟨j0, h.a j0⟩ he (fun j _ => hj0 j) (β := (u n).1 ^ 2 / 4) (τ := sig (u n)) (by positivity) hβ hS le_rfl
  refine t.trans ?_
  unfold earlyTail notFrom0N
  simp only [Finset.univ_eq_empty (α := κ), Finset.sum_empty, add_zero]
  have l : log (1 + q / sig (u n)) ≤ log (1 + q) := log_le_log (by positivity) (by have := div_le_self hq.le h2; linarith)
  have := mul_le_mul_of_nonneg_left l h.legal.N_pos.le
  linarith

/-- As `b` goes to infinity. -/
lemma steep_falls (h : From0 D) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) (tb : Tendsto (fun n => (u n).1) atTop atTop) : Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop atBot := by
  have := some_x h
  have := some_stretch h.legal
  obtain ⟨j1, hj1⟩ := Finite.exists_max D.e
  have own : Own D (fun _ : ι => j1) (fun _ : κ => j1) := ⟨fun i => by
    obtain ⟨j, -, h2⟩ := h.legal.x_in i
    exact ⟨by show D.a j1 ≤ _; rw [h.a]; exact (h.x i).le, h2.trans (hj1 j)⟩, fun k => isEmptyElim k⟩
  obtain ⟨i, i', hne⟩ := h.two
  have hii : i ≠ i' := fun e => hne (by rw [e])
  set w := min (D.w i) (D.w i') with ew
  have w0 : 0 < w := lt_min (h.legal.w_pos i) (h.legal.w_pos i')
  set δ := w * |D.x i - D.x i'| with eδ
  have δ0 : 0 < δ := mul_pos w0 (abs_pos.2 (sub_ne_zero.2 hne))
  have far : ∀ y, δ ≤ ∑ k, D.w k * |D.x k - y| := fun y => by
    classical
    have a : ∑ k ∈ ({i, i'} : Finset ι), D.w k * |D.x k - y| ≤ ∑ k, D.w k * |D.x k - y| := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun k _ _ => mul_nonneg (h.legal.w_pos k).le (abs_nonneg _)
    rw [Finset.sum_pair hii] at a
    have b : |D.x i - D.x i'| ≤ |D.x i - y| + |D.x i' - y| := by
      have := abs_sub_le (D.x i) y (D.x i'); rwa [abs_sub_comm y] at this
    have c := mul_le_mul_of_nonneg_left b w0.le
    have d1 := mul_le_mul_of_nonneg_right (min_le_left (D.w i) (D.w i')) (abs_nonneg (D.x i - y))
    have d2 := mul_le_mul_of_nonneg_right (min_le_right (D.w i) (D.w i')) (abs_nonneg (D.x i' - y))
    rw [← ew] at d1 d2; rw [mul_add] at c; linarith
  set W := ∑ i, D.w i with eW
  have wid : 0 < D.e j1 - D.a j1 := sub_pos.2 (h.legal.a_lt j1)
  set K := ∑ i, D.w i * log (ci 1 (D.x i) (D.e j1 - D.a j1)) with eK
  have lim : Tendsto (fun b : ℝ => K + (W * log b - δ * b)) atTop atBot := by
    have a : Tendsto (fun b : ℝ => b * (W * (log b / b) - δ)) atTop atBot := by
      have l : Tendsto (fun b : ℝ => log b / b) atTop (𝓝 0) := isLittleO_log_id_atTop.tendsto_div_nhds_zero
      have := (l.const_mul W).sub_const δ
      rw [mul_zero, zero_sub] at this
      exact tendsto_id.atTop_mul_neg (neg_neg_of_pos δ0) this
    refine tendsto_atBot_add_const_left _ K (a.congr' ?_)
    filter_upwards [eventually_gt_atTop 0] with b hb
    field_simp
  refine tendsto_atBot_mono' _ ?_ (lim.comp tb)
  filter_upwards [tb.eventually_ge_atTop 1] with n hn
  have hb := (hu n).1
  obtain ⟨ν, t⟩ := growth_steep h.legal own h.x hb (hu n).2
  refine t.trans ?_
  unfold steepTop
  simp only [Finset.univ_eq_empty (α := κ), Finset.sum_empty, add_zero, off_point, Function.comp]
  set b := (u n).1
  have s : ∀ k, D.w k * (log b + log (ci b (D.x k) (D.e j1 - D.a j1)) - b * |D.x k - clip (D.a j1) (D.e j1) ν|) ≤ D.w k * log b + D.w k * log (ci 1 (D.x k) (D.e j1 - D.a j1)) - b * (D.w k * |D.x k - clip (D.a j1) (D.e j1) ν|) := fun k => by
    have := mul_le_mul_of_nonneg_left (log_le_log (ci_pos hb wid) (ci_falls one_pos hn (h.x k) wid)) (h.legal.w_pos k).le
    linarith
  refine (Finset.sum_le_sum fun k _ => s k).trans ?_
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum]
  have := mul_le_mul_of_nonneg_left (far (clip (D.a j1) (D.e j1) ν)) hb.le
  linarith

/-- With these data there is a best curve if some curve is above all the limits' rates. -/
lemma best_above (h : From0 D) {p : ℝ × ℝ} (hp : p ∈ Shapes) (h1 : ∀ τ, 0 ≤ τ → profile D (fun t => 1 / (1 + τ * t) ^ 2) < profile D (infl p.1 p.2)) (h2 : ∀ b, 0 < b → profile D (fun t => exp (b * t)) < profile D (infl p.1 p.2)) : ∃ a b ψ, BestInflection D a b ψ := by
  have f0 : From D 0 := ⟨le_rfl, h.legal.a_nonneg⟩
  refine growth_best_exists h.legal f0 hp fun u hu w => ?_
  have val := growth_limit_values h.legal f0 hu
  have down : Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop atBot → limsup (fun n => (profile D (infl (u n).1 (u n).2) : EReal)) atTop < profile D (infl p.1 p.2) := fun t => by
    rw [(EReal.tendsto_coe_nhds_bot_iff.2 t).limsup_eq]; exact EReal.bot_lt_coe _
  have conv : ∀ {V : ℝ}, Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop (𝓝 V) → V < profile D (infl p.1 p.2) → limsup (fun n => (profile D (infl (u n).1 (u n).2) : EReal)) atTop < profile D (infl p.1 p.2) := fun t l => by
    rw [(EReal.tendsto_coe.2 t).limsup_eq]; exact EReal.coe_lt_coe_iff.2 l
  cases w with
  | flat τ hτ _ tb tw => exact conv (val.1 τ hτ tb tw) (by simpa only [sub_zero] using h1 τ hτ)
  | edge b hs => exact absurd hs (lt_irrefl _)
  | corner hs => exact absurd hs (lt_irrefl _)
  | start b _ _ tb ts => exact down (start_falls h hu tb ts)
  | rising b hb tb _ tw => exact conv (val.2.2.2 b tb tw) (h2 b hb)
  | steep tb => exact down (steep_falls h hu tb)

/-- `G` of the page. -/
noncomputable def GG (τ t : ℝ) : ℝ := t ^ 2 * (3 + τ * t) / (6 * (1 + τ * t))
/-- `F` of the page. -/
noncomputable def FF (τ t : ℝ) : ℝ := t / (1 + τ * t)

lemma e_pos (h : From0 D) (j : σ) : 0 < D.e j := by have := h.legal.a_lt j; rwa [h.a] at this

/-- **Theorem 9a** of growth.rst, the first condition: `τ` gives the greatest `P` of the rates `1 / (1 + τ t) ^ 2`, no exponentially rising rate has a greater one, and the failures' sum of `2 G` is below what that rate expects. -/
theorem growth_best_beside_flat (h : From0 D) {τ : ℝ} (hτ : 0 ≤ τ) (h1 : ∀ τ', 0 ≤ τ' → profile D (fun t => 1 / (1 + τ' * t) ^ 2) ≤ profile D fun t => 1 / (1 + τ * t) ^ 2) (h2 : ∀ b, 0 < b → profile D (fun t => exp (b * t)) ≤ profile D fun t => 1 / (1 + τ * t) ^ 2)
    (cond : 2 * ∑ i, D.w i * GG τ (D.x i) < D.N * ((∑ j, FF τ (D.e j) * (GG τ (D.e j) - D.e j ^ 2 / 6)) / ∑ j, FF τ (D.e j))) : ∃ a b ψ, BestInflection D a b ψ := by
  have f0 : From D 0 := ⟨le_rfl, h.legal.a_nonneg⟩
  have E : (fun t => 1 / (1 + τ * t) ^ 2) = early 0 0 τ := by funext t; unfold early yy; rw [cc_flat, ss_flat, sub_zero]
  have sl : 0 < earlyS D 0 0 τ := by
    have ex : ∀ j, expd (fun _ => 0) (fun t => log (yy 0 τ (t - 0))) (fun w => log (ss 0 w)) (D.a j) (D.e j) = FF τ (D.e j) := fun j => by
      have e := e_pos h j
      have y := yy_pos (β := 0) hτ e.le
      unfold expd
      beta_reduce
      rw [h.a j]; simp only [sub_zero]; rw [yy_zero, log_one, zero_add, sub_zero, exp_sub, exp_log (ss_pos 0 e), exp_log y, ss_flat]; unfold FF yy; rw [cc_flat, ss_flat]
    unfold earlyS chartS
    simp only [ex]
    simp only [Finset.univ_eq_empty (α := κ), Finset.sum_empty, add_zero, sub_zero, h.a]
    have a1 : ∑ i, D.w i * -(2 * ySl 0 τ (D.x i)) = -(2 * ∑ i, D.w i * GG τ (D.x i)) := by
      rw [Finset.mul_sum, ← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [ySl_flat hτ (h.x i).le]; unfold GG; ring
    have a2 : ∑ j, FF τ (D.e j) * (ySl 0 τ 0 + ySl 0 τ (D.e j) - sSl 0 (D.e j)) = ∑ j, FF τ (D.e j) * (GG τ (D.e j) - D.e j ^ 2 / 6) := Finset.sum_congr rfl fun j _ => by
      rw [ySl_flat hτ le_rfl, ySl_flat hτ (e_pos h j).le, sSl_flat]; unfold GG; simp
    rw [a1, a2]; linarith
  have d := (hasDerivWithinAt_iff_tendsto_slope' self_notMem_Ioi).1 ((early_slope h.legal f0 le_rfl hτ).mono Ioi_subset_Ici_self)
  obtain ⟨β, g, hβ⟩ := ((d.eventually (lt_mem_nhds sl)).and self_mem_nhdsWithin).exists
  have hβ : 0 < β := hβ
  rw [slope_def_field, sub_zero, lt_div_iff₀ hβ, zero_mul, sub_pos] at g
  obtain ⟨p, hp, ep⟩ := early_model h.legal f0 hβ hτ (by rw [ss_zero, mul_zero, cc_zero]; exact one_pos)
  have V : profile D (fun t => 1 / (1 + τ * t) ^ 2) < profile D (infl p.1 p.2) := by rw [ep, E, (early_profile h.legal f0 le_rfl hτ).2]; exact g
  exact best_above h hp (fun τ' ht => (h1 τ' ht).trans_lt V) fun b hb => (h2 b hb).trans_lt V

/-- **Theorem 9a** of growth.rst, the second condition: `b` gives the greatest `P` of the exponentially rising rates, no rate `1 / (1 + τ t) ^ 2` has a greater one, and the failures' sum of `2 e^(b x)` is below what that rate expects. -/
theorem growth_best_beside_rise (h : From0 D) {b : ℝ} (hb : 0 < b) (h1 : ∀ τ, 0 ≤ τ → profile D (fun t => 1 / (1 + τ * t) ^ 2) ≤ profile D fun t => exp (b * t)) (h2 : ∀ b', 0 < b' → profile D (fun t => exp (b' * t)) ≤ profile D fun t => exp (b * t))
    (cond : 2 * ∑ i, D.w i * exp (b * D.x i) < D.N * ((∑ j, (exp (b * D.e j) - 1) * (exp (b * D.e j) + 1)) / ∑ j, (exp (b * D.e j) - 1))) : ∃ a b ψ, BestInflection D a b ψ := by
  have sl : 0 < riseS D b 0 := by
    have ex : ∀ j, expd (fun t => b * t) (fun t => log (1 + 0 * exp (b * t))) (fun w => log (ee b w)) (D.a j) (D.e j) = (exp (b * D.e j) - 1) / b := fun j => by
      unfold expd
      rw [h.a j]; simp only [mul_zero, zero_mul, add_zero, log_one, sub_zero, zero_add]
      rw [exp_log (ee_pos b (e_pos h j)), ee_eq hb.ne']
    have t0 : ∀ t, tt b 0 t = exp (b * t) := fun t => by simp [tt]
    unfold riseS chartS
    simp only [ex]
    simp only [Finset.univ_eq_empty (α := κ), Finset.sum_empty, add_zero, sub_zero, h.a, t0, mul_zero, exp_zero]
    have a1 : ∑ i, D.w i * -(2 * exp (b * D.x i)) = -(2 * ∑ i, D.w i * exp (b * D.x i)) := by
      rw [Finset.mul_sum, ← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    have a2 : ∑ j, (exp (b * D.e j) - 1) / b * (1 + exp (b * D.e j)) = (∑ j, (exp (b * D.e j) - 1) * (exp (b * D.e j) + 1)) / b := by
      rw [Finset.sum_div]; exact Finset.sum_congr rfl fun j _ => by ring
    rw [a1, a2, ← Finset.sum_div, div_div_div_cancel_right₀ hb.ne']; linarith
  have d := ((hasDerivAt_iff_tendsto_slope.1 (rise_slope h.legal b le_rfl)).mono_left (nhdsWithin_mono _ (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => (ne_of_gt hx : x ≠ 0))))
  obtain ⟨q, g, hq⟩ := ((d.eventually (lt_mem_nhds sl)).and self_mem_nhdsWithin).exists
  have hq : 0 < q := hq
  rw [slope_def_field, sub_zero, lt_div_iff₀ hq, zero_mul, sub_pos] at g
  obtain ⟨hp, ep⟩ := rise_model h.legal hb hq
  have V : profile D (fun t => exp (b * t)) < profile D (infl b (1 / q)) := by rw [ep, ← rise_flat, (rise_profile h.legal b le_rfl).2]; exact g
  exact best_above h hp (fun τ' ht => (h1 τ' ht).trans_lt V) fun b hb => (h2 b hb).trans_lt V

/-- For one system watched to `T` whose best limit is a constant rate: the failures' mean square time is below `T ^ 2 / 3`. -/
theorem growth_enough_flat (h : From0 D) [Unique σ] : (2 * ∑ i, D.w i * GG 0 (D.x i) < D.N * ((∑ j, FF 0 (D.e j) * (GG 0 (D.e j) - D.e j ^ 2 / 6)) / ∑ j, FF 0 (D.e j))) ↔ (∑ i, D.w i * D.x i ^ 2) / D.N < D.e default ^ 2 / 3 := by
  have e := e_pos h default
  have g : ∀ t, GG 0 t = t ^ 2 / 2 := fun t => by unfold GG; ring
  have f : ∀ t, FF 0 t = t := fun t => by unfold FF; ring
  have s : 2 * ∑ i, D.w i * (D.x i ^ 2 / 2) = ∑ i, D.w i * D.x i ^ 2 := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  simp only [g, f, s, Fintype.sum_unique]
  rw [div_lt_iff₀ h.legal.N_pos, mul_div_cancel_left₀ _ e.ne']
  constructor <;> intro H <;> linarith

end Surpyval.GrowthInflectionEnough

#print axioms Surpyval.GrowthInflectionEnough.growth_best_beside_flat
#print axioms Surpyval.GrowthInflectionEnough.growth_best_beside_rise
#print axioms Surpyval.GrowthInflectionEnough.growth_enough_flat
