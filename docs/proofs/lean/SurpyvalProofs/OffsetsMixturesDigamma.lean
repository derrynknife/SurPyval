import SurpyvalProofs.DirectMomentsCurve

/-!
# The slope of the log of the gamma function

For "A Gamma on exact failures" of `docs/proofs/offsets_mixtures.rst`; general, and not about a likelihood. With `ψ` the slope of
`log Γ` (`psi`), both sums over `n = 0, 1, …` with `y = k + n`:

`log k - ψ k = 1 / (2 k) + ∑ ((y + 1/2) / (y (y + 1)) - log (1 + 1 / y))`, `ψ' k = 1 / k + 1 / (2 k²) + ∑ 1 / (2 y² (y + 1)²)`.

They are the first and second slopes of Stirling's series. From them come the page's bound of `ψ'` and its bounds on the slope of `Λ`,
which the page has from Binet's integral. Here the second differences over the whole numbers do it.
-/

open Set Filter Topology Real

namespace Surpyval.OffsetsMixturesDigamma

open DirectMomentsCurve

/-- A term of Stirling's series, the size of its slope, and its second slope. -/
noncomputable def stir (y : ℝ) : ℝ := (y + 1 / 2) * (log (y + 1) - log y) - 1
noncomputable def rho (y : ℝ) : ℝ := (y + 1 / 2) / (y * (y + 1)) - (log (y + 1) - log y)
noncomputable def tee (y : ℝ) : ℝ := 1 / (2 * y ^ 2 * (y + 1) ^ 2)

lemma log_step {y : ℝ} (hy : 0 < y) : HasDerivAt (fun y => log (y + 1) - log y) (1 / (y + 1) - y⁻¹) y :=
  (((hasDerivAt_id' y).add_const 1).log (by positivity)).sub (hasDerivAt_log hy.ne')

lemma hasDerivAt_stir {y : ℝ} (hy : 0 < y) : HasDerivAt stir (-rho y) y := by
  have h : HasDerivAt stir (1 * (log (y + 1) - log y) + (y + 1 / 2) * (1 / (y + 1) - y⁻¹)) y :=
    (((hasDerivAt_id' y).add_const (1 / 2 : ℝ)).mul (log_step hy)).sub_const 1
  refine h.congr_deriv ?_
  unfold rho; field_simp; ring

lemma hasDerivAt_rho {y : ℝ} (hy : 0 < y) : HasDerivAt rho (-tee y) y := by
  have h2 : HasDerivAt (fun y : ℝ => y * (y + 1)) (1 * (y + 1) + y * 1) y := (hasDerivAt_id' y).mul ((hasDerivAt_id' y).add_const 1)
  have h : HasDerivAt rho ((1 * (y * (y + 1)) - (y + 1 / 2) * (1 * (y + 1) + y * 1)) / (y * (y + 1)) ^ 2 - (1 / (y + 1) - y⁻¹)) y :=
    (((hasDerivAt_id' y).add_const (1 / 2 : ℝ)).div h2 (by positivity)).sub (log_step hy)
  refine h.congr_deriv ?_
  unfold tee; field_simp; ring

lemma lim0 {α : Type*} {l : Filter α} {f : α → ℝ} {a : ℝ} (h : Tendsto f l (𝓝 a)) (ha : a = 0) : Tendsto f l (𝓝 0) := ha ▸ h

lemma tee_pos {y : ℝ} (hy : 0 < y) : 0 < tee y := by unfold tee; positivity

lemma log_step_far : Tendsto (fun y : ℝ => log (y + 1) - log y) atTop (𝓝 0) := by
  have h : Tendsto (fun y : ℝ => log (1 + 1 / y)) atTop (𝓝 0) := by
    have h1 : Tendsto (fun y : ℝ => 1 + 1 / y) atTop (𝓝 (1 + 0)) := tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)
    simpa using h1.log (by norm_num)
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with y hy
  rw [← log_div (by positivity) hy.ne']; congr 1; field_simp

lemma inv_pow_far (n : ℕ) (hn : n ≠ 0) : Tendsto (fun y : ℝ => 1 / y ^ n) atTop (𝓝 0) :=
  tendsto_const_nhds.div_atTop (tendsto_pow_atTop hn)

lemma rho_far : Tendsto rho atTop (𝓝 0) := by
  have h2 : Tendsto (fun y : ℝ => (y + 1 / 2) / (y * (y + 1))) atTop (𝓝 0) := by
    refine squeeze_zero' ?_ ?_ (inv_pow_far 1 one_ne_zero)
    · filter_upwards [eventually_gt_atTop 0] with y hy; positivity
    · filter_upwards [eventually_gt_atTop 0] with y hy
      rw [pow_one, div_le_div_iff₀ (by positivity) hy]; nlinarith
  have := h2.sub log_step_far
  rw [sub_zero] at this; exact this

/-- What falls to 0 is above 0. -/
lemma pos_of_falls_to {f f' : ℝ → ℝ} (hf : ∀ y, 0 < y → HasDerivAt f (f' y) y) (h : ∀ y, 0 < y → f' y < 0) (h0 : Tendsto f atTop (𝓝 0)) {y : ℝ} (hy : 0 < y) :
    0 < f y := by
  have anti : StrictAntiOn f (Ioi 0) := strictAntiOn_of_hasDerivWithinAt_neg (convex_Ioi 0) (fun x hx => (hf x hx).continuousAt.continuousWithinAt)
    (fun x hx => (hf x (interior_subset hx)).hasDerivWithinAt) fun x hx => h x (interior_subset hx)
  have h1 : 0 ≤ f (y + 1) := by
    refine le_of_tendsto h0 ?_
    filter_upwards [eventually_ge_atTop (y + 1)] with z hz
    exact anti.antitoneOn (show 0 < y + 1 by linarith) (show 0 < z by linarith) hz
  exact h1.trans_lt (anti hy (show 0 < y + 1 by linarith) (by linarith))

/-- The slope of `1 / y^n - 1 / (y + 1)^n`. -/
lemma inv_step {n : ℕ} {y : ℝ} (hy : 0 < y) : HasDerivAt (fun y : ℝ => 1 / y ^ n - 1 / (y + 1) ^ n)
    (-(n * (1 / y ^ (n + 1) - 1 / (y + 1) ^ (n + 1)))) y := by
  have one {z : ℝ} (hz : 0 < z) : HasDerivAt (fun z : ℝ => 1 / z ^ n) (-(n * (1 / z ^ (n + 1)))) z := by
    have h := (hasDerivAt_pow n z).inv (pow_pos hz n).ne'
    simp only [one_div]
    refine h.congr_deriv ?_
    rcases n with _ | n
    · simp
    · simp only [Nat.add_sub_cancel]; push_cast; field_simp; ring
  refine ((one hy).sub ((one (show 0 < y + 1 by linarith)).comp y ((hasDerivAt_id y).add_const 1))).congr_deriv ?_
  ring

lemma inv_step_far {n : ℕ} (hn : n ≠ 0) : Tendsto (fun y : ℝ => 1 / y ^ n - 1 / (y + 1) ^ n) atTop (𝓝 0) := by
  have := (inv_pow_far n hn).sub ((inv_pow_far n hn).comp (tendsto_atTop_add_const_right _ 1 tendsto_id))
  simpa using this

lemma rho_pos {y : ℝ} (hy : 0 < y) : 0 < rho y :=
  pos_of_falls_to (fun _ h => hasDerivAt_rho h) (fun _ h => neg_neg_of_pos (tee_pos h)) rho_far hy

lemma tee_lt {y : ℝ} (hy : 0 < y) : tee y < 1 / 6 * (1 / y ^ 3 - 1 / (y + 1) ^ 3) := by
  have h : 1 / 6 * (1 / y ^ 3 - 1 / (y + 1) ^ 3) - tee y = 1 / (6 * y ^ 3 * (y + 1) ^ 3) := by unfold tee; field_simp; ring
  have : 0 < 1 / (6 * y ^ 3 * (y + 1) ^ 3) := by positivity
  linarith

lemma rho_lt {y : ℝ} (hy : 0 < y) : rho y < 1 / 12 * (1 / y ^ 2 - 1 / (y + 1) ^ 2) := by
  have := pos_of_falls_to (f := fun y => 1 / 12 * (1 / y ^ 2 - 1 / (y + 1) ^ 2) - rho y) (fun y h => ((inv_step (n := 2) h).const_mul _).sub (hasDerivAt_rho h))
    (fun y h => by have := tee_lt h; push_cast; linarith) (lim0 (((inv_step_far two_ne_zero).const_mul (1 / 12)).sub rho_far) (by norm_num)) hy
  linarith

lemma stir_far : Tendsto stir atTop (𝓝 0) := by
  have h1 := tendsto_mul_log_one_add_div_atTop 1
  have h2 := (h1.add (log_step_far.const_mul (1 / 2))).sub_const 1
  simp only [mul_zero, add_zero, sub_self] at h2
  refine h2.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with y hy
  have : log (1 + 1 / y) = log (y + 1) - log y := by rw [← log_div (by positivity) hy.ne']; congr 1; field_simp
  rw [this, stir]; ring

lemma stir_pos {y : ℝ} (hy : 0 < y) : 0 < stir y :=
  pos_of_falls_to (fun _ h => hasDerivAt_stir h) (fun _ h => neg_neg_of_pos (rho_pos h)) stir_far hy

lemma stir_lt {y : ℝ} (hy : 0 < y) : stir y < 1 / 12 * (1 / y ^ 1 - 1 / (y + 1) ^ 1) := by
  have := pos_of_falls_to (f := fun y => 1 / 12 * (1 / y ^ 1 - 1 / (y + 1) ^ 1) - stir y) (fun y h => ((inv_step (n := 1) h).const_mul _).sub (hasDerivAt_stir h))
    (fun y h => by have := rho_lt h; push_cast; linarith) (lim0 (((inv_step_far one_ne_zero).const_mul (1 / 12)).sub stir_far) (by norm_num)) hy
  linarith

/-! ## The sums -/

lemma far_nat (k : ℝ) : Tendsto (fun n : ℕ => k + n) atTop atTop := tendsto_atTop_add_const_left _ k tendsto_natCast_atTop_atTop

/-- A sum of steps of what goes to 0. -/
lemma steps_sum {g : ℝ → ℝ} {k : ℝ} (hg : ∀ n : ℕ, g (k + n + 1) ≤ g (k + n)) (h0 : Tendsto g atTop (𝓝 0)) :
    HasSum (fun n : ℕ => g (k + n) - g (k + n + 1)) (g k) := by
  rw [hasSum_iff_tendsto_nat_of_nonneg fun n => sub_nonneg.mpr (hg n)]
  have h := (h0.comp (far_nat k)).const_sub (g k)
  rw [sub_zero] at h
  refine h.congr fun n => ?_
  have := Finset.sum_range_sub' (fun n : ℕ => g (k + n)) n
  simp only [Nat.cast_add, Nat.cast_one, Nat.cast_zero, add_zero, ← add_assoc] at this
  exact this.symm

lemma inv_falls {n : ℕ} {y : ℝ} (hy : 0 < y) : 1 / (y + 1) ^ n ≤ 1 / y ^ n :=
  one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ hy.le (by linarith) n)

/-- A sum below steps. -/
lemma below_steps {f : ℝ → ℝ} {c : ℝ} {m : ℕ} (hm : m ≠ 0) (h0 : ∀ y, 0 < y → 0 < f y) (h1 : ∀ y, 0 < y → f y < c * (1 / y ^ m - 1 / (y + 1) ^ m))
    {k : ℝ} (hk : 0 < k) : Summable (fun n : ℕ => f (k + n)) ∧ 0 < ∑' n : ℕ, f (k + n) ∧ ∑' n : ℕ, f (k + n) < c / k ^ m := by
  have y0 (n : ℕ) : 0 < k + n := by positivity
  have hs := (steps_sum (g := fun y => 1 / y ^ m) (k := k) (fun n => inv_falls (y0 n)) (inv_pow_far m hm)).mul_left c
  have sm : Summable (fun n : ℕ => f (k + n)) := Summable.of_nonneg_of_le (fun n => (h0 _ (y0 n)).le) (fun n => (h1 _ (y0 n)).le) hs.summable
  refine ⟨sm, sm.tsum_pos (fun n => (h0 _ (y0 n)).le) 0 (h0 _ (y0 0)), ?_⟩
  have := sm.tsum_lt_tsum (i := 0) (fun n => (h1 _ (y0 n)).le) (h1 _ (y0 0)) hs.summable
  rw [hs.tsum_eq] at this
  exact this.trans_eq (by ring)

noncomputable def sR (k : ℝ) : ℝ := ∑' n : ℕ, stir (k + n)
noncomputable def sP (k : ℝ) : ℝ := ∑' n : ℕ, rho (k + n)
noncomputable def sQ (k : ℝ) : ℝ := ∑' n : ℕ, tee (k + n)

lemma sR_facts {k : ℝ} (hk : 0 < k) : Summable (fun n : ℕ => stir (k + n)) ∧ 0 < sR k ∧ sR k < 1 / 12 / k ^ 1 :=
  below_steps one_ne_zero (fun _ => stir_pos) (fun _ => stir_lt) hk
lemma sP_facts {k : ℝ} (hk : 0 < k) : Summable (fun n : ℕ => rho (k + n)) ∧ 0 < sP k ∧ sP k < 1 / 12 / k ^ 2 :=
  below_steps two_ne_zero (fun _ => rho_pos) (fun _ => rho_lt) hk
lemma sQ_facts {k : ℝ} (hk : 0 < k) : Summable (fun n : ℕ => tee (k + n)) ∧ 0 < sQ k ∧ sQ k < 1 / 6 / k ^ 3 :=
  below_steps three_ne_zero (fun _ => tee_pos) (fun _ => tee_lt) hk

lemma falls_of {f f' : ℝ → ℝ} (hf : ∀ y, 0 < y → HasDerivAt f (f' y) y) (h : ∀ y, 0 < y → f' y ≤ 0) {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) : f y ≤ f x :=
  antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioi 0) (fun x hx => (hf x hx).continuousAt.continuousWithinAt)
    (fun x hx => (hf x (interior_subset hx)).hasDerivWithinAt) (fun x hx => h x (interior_subset hx)) hx (hx.trans_le hxy) hxy

/-- The slope of such a sum, term by term. -/
lemma sum_slope {f g : ℝ → ℝ} (hf : ∀ y, 0 < y → HasDerivAt f (-g y) y) (g0 : ∀ y, 0 < y → 0 < g y) (gm : ∀ x y, 0 < x → x ≤ y → g y ≤ g x)
    (sf : ∀ k, 0 < k → Summable fun n : ℕ => f (k + n)) (sg : ∀ k, 0 < k → Summable fun n : ℕ => g (k + n)) {k : ℝ} (hk : 0 < k) :
    HasDerivAt (fun k => ∑' n : ℕ, f (k + n)) (-∑' n : ℕ, g (k + n)) k := by
  have hk2 : k ∈ Ioi (k / 2) := by simp only [mem_Ioi]; linarith
  have h := hasDerivAt_tsum_of_isPreconnected (g := fun (n : ℕ) k => f (k + n)) (g' := fun (n : ℕ) k => -g (k + n)) (sg (k / 2) (by linarith))
    isOpen_Ioi isPreconnected_Ioi (t := Ioi (k / 2)) (fun n y hy => ?_) (fun n y hy => ?_) hk2 (sf k hk) hk2
  · rwa [tsum_neg] at h
  · have y0 : 0 < y + n := by have h1 : k / 2 < y := hy; have h2 : (0 : ℝ) ≤ n := n.cast_nonneg; linarith
    exact ((hf _ y0).comp y ((hasDerivAt_id y).add_const (n : ℝ))).congr_deriv (by ring)
  · have hy' : k / 2 < y := hy
    have h2 : (0 : ℝ) ≤ n := n.cast_nonneg
    have y0 : 0 < y + n := by linarith
    rw [norm_neg, norm_of_nonneg (g0 _ y0).le]
    exact gm _ _ (by positivity) (by linarith)

lemma sR_slope {k : ℝ} (hk : 0 < k) : HasDerivAt sR (-sP k) k :=
  sum_slope (fun _ => hasDerivAt_stir) (fun _ => rho_pos) (fun _ _ hx h => falls_of (fun _ => hasDerivAt_rho) (fun _ hy => (neg_neg_of_pos (tee_pos hy)).le) hx h)
    (fun _ h => (sR_facts h).1) (fun _ h => (sP_facts h).1) hk

lemma tee_falls {x y : ℝ} (hx : 0 < x) (h : x ≤ y) : tee y ≤ tee x := by unfold tee; gcongr

lemma sP_slope {k : ℝ} (hk : 0 < k) : HasDerivAt sP (-sQ k) k :=
  sum_slope (fun _ => hasDerivAt_rho) (fun _ => tee_pos) (fun _ _ => tee_falls) (fun _ h => (sP_facts h).1) (fun _ h => (sQ_facts h).1) hk

/-! ## Stirling's series -/

noncomputable def tT (y : ℝ) : ℝ := y - (y - 1 / 2) * log y

lemma stir_is (y : ℝ) : stir y = tT y - tT (y + 1) - log y := by unfold stir tT; ring

lemma stir_partial (x : ℝ) (N : ℕ) : ∑ m ∈ Finset.range N, stir (x + m) = tT x - tT (x + N) - ∑ m ∈ Finset.range N, log (x + m) := by
  induction N with
  | zero => simp
  | succ N ih => rw [Finset.sum_range_succ, Finset.sum_range_succ, ih, stir_is]; push_cast; rw [← add_assoc]; ring

lemma tT_far {a : ℝ} (ha : 0 < a) : Tendsto (fun n : ℕ => tT (a + n) + (a - 1 / 2) * log n + n * log n - n) atTop (𝓝 0) := by
  have h1 := (tendsto_mul_log_one_add_div_atTop a).comp (tendsto_natCast_atTop_atTop (R := ℝ))
  have h2 : Tendsto (fun n : ℕ => log (1 + a / n)) atTop (𝓝 0) := by
    have h : Tendsto (fun n : ℕ => 1 + a / (n : ℝ)) atTop (𝓝 (1 + 0)) := tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_natCast_atTop_atTop)
    simpa using h.log (by norm_num)
  have h3 := (h1.add (h2.const_mul (a - 1 / 2))).const_sub a
  simp only [mul_zero, add_zero, sub_self] at h3
  refine h3.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have : log (a + n) = log n + log (1 + a / n) := by rw [← log_mul hn'.ne' (by positivity)]; congr 1; field_simp; ring
  simp only [Function.comp, tT, this]; ring

/-- Stirling's series, up to its constant. -/
theorem log_gamma_is {x : ℝ} (hx : 0 < x) : log (Gamma x) = sR x - tT x + (tT 1 - sR 1) := by
  have h1 := ((sR_facts hx).1.hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)).sub ((sR_facts one_pos).1.hasSum.tendsto_sum_nat.comp (tendsto_add_atTop_nat 1))
  have g := (BohrMollerup.tendsto_log_gamma hx).sub (BohrMollerup.tendsto_log_gamma one_pos)
  have w := (tT_far (show 0 < x + 1 by linarith)).sub (tT_far (show (0 : ℝ) < 1 + 1 by norm_num))
  have key := tendsto_nhds_unique (h1.congr fun n => ?_) ((g.sub w).const_add (tT x - tT 1))
  · simp only [Gamma_one, log_one, sub_zero, sub_self] at key
    change sR x - sR 1 = _ at key
    linarith
  · simp only [Function.comp, stir_partial, BohrMollerup.logGammaSeq]
    push_cast
    rw [show x + ((n : ℝ) + 1) = x + 1 + n by ring, show 1 + ((n : ℝ) + 1) = 1 + 1 + n by ring]
    ring

/-- `ψ`, its difference from the log, and its slope. -/
theorem psi_is {k : ℝ} (hk : 0 < k) : log k - psi k = 1 / (2 * k) + sP k := by
  have h1 := hasDerivAt_logGamma hk
  have h2 : HasDerivAt (fun x => log (Gamma x)) (-sP k - (1 - (1 * log k + (k - 1 / 2) * k⁻¹))) k := by
    have t : HasDerivAt tT (1 - (1 * log k + (k - 1 / 2) * k⁻¹)) k :=
      (hasDerivAt_id k).sub (((hasDerivAt_id k).sub_const (1 / 2)).mul (hasDerivAt_log hk.ne'))
    refine (((sR_slope hk).sub t).add_const (tT 1 - sR 1)).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hk] with x hx using log_gamma_is hx
  rw [h1.unique h2]; field_simp; ring

theorem hasDerivAt_psi {k : ℝ} (hk : 0 < k) : HasDerivAt psi (1 / k + 1 / (2 * k ^ 2) + sQ k) k := by
  have h : HasDerivAt (fun k => log k - (1 / 2 * k⁻¹ + sP k)) (k⁻¹ - (1 / 2 * (-(k ^ 2)⁻¹) + -sQ k)) k :=
    (hasDerivAt_log hk.ne').sub (((hasDerivAt_inv hk.ne').const_mul _).add (sP_slope hk))
  refine (h.congr_of_eventuallyEq ?_).congr_deriv (by field_simp; ring)
  filter_upwards [Ioi_mem_nhds hk] with x hx
  have hx' : 0 < x := hx
  have := psi_is hx'
  have e : 1 / (2 * x) = 1 / 2 * x⁻¹ := by field_simp
  linarith

/-- The page's bound: `ψ' k` is between `1 / k + 1 / (2 k²)` and that plus `1 / (6 k³)`. -/
theorem psi_slope_bounds {k : ℝ} (hk : 0 < k) : 1 / k + 1 / (2 * k ^ 2) < deriv psi k ∧ deriv psi k < 1 / k + 1 / (2 * k ^ 2) + 1 / (6 * k ^ 3) := by
  obtain ⟨-, h1, h2⟩ := sQ_facts hk
  rw [(hasDerivAt_psi hk).deriv]
  have e : (1 / 6 : ℝ) / k ^ 3 = 1 / (6 * k ^ 3) := by field_simp
  rw [e] at h2
  exact ⟨by linarith [show 0 < sQ k from h1], by linarith [show sQ k < _ from h2]⟩

/-! ## The slope of `Λ` -/

lemma sum_first {f : ℝ → ℝ} {k : ℝ} (h : Summable fun n : ℕ => f (k + n)) : ∑' n : ℕ, f (k + n) - ∑' n : ℕ, f (k + 1 + n) = f k := by
  rw [h.tsum_eq_zero_add]
  have : ∀ n : ℕ, f (k + (n + 1 : ℕ)) = f (k + 1 + n) := fun n => by push_cast; congr 1; ring
  simp only [this, Nat.cast_zero, add_zero, add_sub_cancel_right]

/-- What goes to 0 along `k, k + 1, …` and bends up is not below 0. -/
lemma nonneg_of_bend {u : ℝ → ℝ} {k : ℝ} (h0 : Tendsto (fun n : ℕ => u (k + n)) atTop (𝓝 0))
    (h : ∀ n : ℕ, 0 ≤ u (k + n) - 2 * u (k + n + 1) + u (k + n + 2)) : 0 ≤ u k := by
  have h1 := h0.comp (tendsto_add_atTop_nat 1)
  have hw := h0.sub h1
  rw [sub_zero] at hw
  have w : Antitone fun n : ℕ => u (k + n) - u (k + (n + 1 : ℕ)) := antitone_nat_of_succ_le fun n => by
    have := h n
    push_cast
    rw [show k + ((n : ℝ) + 1 + 1) = k + n + 2 by ring, show k + ((n : ℝ) + 1) = k + n + 1 by ring]; linarith
  have hu : Antitone fun n : ℕ => u (k + n) := antitone_nat_of_succ_le fun n => sub_nonneg.mp (w.le_of_tendsto hw n)
  simpa using hu.le_of_tendsto h0 0

/-- `k ψ' k - 1 - log k + ψ k`, on which the slope of `Λ` rests. -/
noncomputable def emm (k : ℝ) : ℝ := k * sQ k - sP k

lemma emm_bend {k : ℝ} (hk : 0 < k) : emm k - 2 * emm (k + 1) + emm (k + 2) = -log (1 - 1 / (k + 1) ^ 2) - 1 / (k + 1) ^ 2 := by
  have h1 : 0 < k + 1 := by linarith
  have q1 : sQ k - sQ (k + 1) = tee k := sum_first (sQ_facts hk).1
  have q2 : sQ (k + 1) - sQ (k + 1 + 1) = tee (k + 1) := sum_first (sQ_facts h1).1
  have p1 : sP k - sP (k + 1) = rho k := sum_first (sP_facts hk).1
  have p2 : sP (k + 1) - sP (k + 1 + 1) = rho (k + 1) := sum_first (sP_facts h1).1
  have e : k + 1 + 1 = k + 2 := by ring
  rw [e] at q2 p2
  have l : log (1 - 1 / (k + 1) ^ 2) = log (k + 2) + log k - 2 * log (k + 1) := by
    have : 1 - 1 / (k + 1) ^ 2 = (k + 2) * k / (k + 1) ^ 2 := by field_simp; ring
    rw [this, log_div (by positivity) (by positivity), log_mul (by positivity) hk.ne', log_pow]; push_cast; ring
  have h : emm k - 2 * emm (k + 1) + emm (k + 2) = k * tee k - (k + 2) * tee (k + 1) - rho k + rho (k + 1) := by
    unfold emm
    linear_combination k * q1 - (k + 2) * q2 - p1 + p2
  rw [h, l]; unfold tee rho; rw [e]; field_simp; ring

lemma rises_from {f f' : ℝ → ℝ} (hf : ∀ x ∈ Ico (0 : ℝ) 1, HasDerivAt f (f' x) x) (h : ∀ x ∈ Ico (0 : ℝ) 1, 0 ≤ f' x) (h0 : f 0 = 0) {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) :
    0 ≤ f x := by
  have := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ico 0 1) (fun x hx => (hf x hx).continuousAt.continuousWithinAt)
    (fun x hx => (hf x (interior_subset hx)).hasDerivWithinAt) (fun x hx => h x (interior_subset hx)) (left_mem_Ico.mpr one_pos) hx hx.1
  rwa [h0] at this

lemma log_slope {x : ℝ} (hx : x < 1) : HasDerivAt (fun x => -log (1 - x) - x) (x / (1 - x)) x := by
  have h : 1 - x ≠ 0 := by linarith
  refine ((((hasDerivAt_id x).const_sub 1).log h).neg.sub (hasDerivAt_id x)).congr_deriv ?_
  simp only [id]; field_simp; ring

lemma upper_slope {x : ℝ} (hx : x < 1) : HasDerivAt (fun x : ℝ => x ^ 2 * (3 - x) / (6 * (1 - x) ^ 2)) ((6 * x - 3 * x ^ 2 + x ^ 3) / (6 * (1 - x) ^ 3)) x := by
  have h : 1 - x ≠ 0 := by linarith
  refine (((hasDerivAt_pow 2 x).mul ((hasDerivAt_id x).const_sub 3)).div ((((hasDerivAt_id x).const_sub 1).pow 2).const_mul 6) (by simp only [id]; exact mul_ne_zero (by norm_num) (pow_ne_zero 2 h))).congr_deriv ?_
  simp only [id, Pi.pow_apply, Pi.mul_apply]; push_cast; field_simp; ring

lemma log_upper {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) : -log (1 - x) - x ≤ x ^ 2 * (3 - x) / (6 * (1 - x) ^ 2) := by
  have := rises_from (f := fun x => x ^ 2 * (3 - x) / (6 * (1 - x) ^ 2) - (-log (1 - x) - x)) (fun x hx => (upper_slope hx.2).sub (log_slope hx.2)) (fun x hx => ?_) (by simp) hx
  · linarith
  · have h : 0 < 1 - x := by linarith [hx.2]
    have e : (6 * x - 3 * x ^ 2 + x ^ 3) / (6 * (1 - x) ^ 3) - x / (1 - x) = x ^ 2 * (9 - 5 * x) / (6 * (1 - x) ^ 3) := by field_simp; ring
    rw [e]
    have : 0 ≤ 9 - 5 * x := by linarith [hx.2]
    positivity

lemma log_lower {x : ℝ} (hx : x ∈ Ico (0 : ℝ) 1) :
    x ^ 2 * (3 - x) / (6 * (1 - x) ^ 2) - x ^ 2 / 20 * ((1 + 6 * x + x ^ 2) / (1 - x) ^ 4 - 1) ≤ -log (1 - x) - x := by
  have d (x : ℝ) (hx : x < 1) : HasDerivAt (fun x : ℝ => x ^ 2 / 20 * ((1 + 6 * x + x ^ 2) / (1 - x) ^ 4 - 1))
      (1 / 20 * ((2 * x + 20 * x ^ 2 + 10 * x ^ 3) / (1 - x) ^ 5 - 2 * x)) x := by
    have h : 1 - x ≠ 0 := by linarith
    have n : HasDerivAt (fun x : ℝ => 1 + 6 * x + x ^ 2) (6 * 1 + 2 * x) x := by
      refine ((((hasDerivAt_id x).const_mul 6).const_add 1).add (hasDerivAt_pow 2 x)).congr_deriv ?_
      push_cast; ring
    refine (((hasDerivAt_pow 2 x).div_const 20).mul ((n.div (((hasDerivAt_id x).const_sub 1).pow 4) (by simp only [id]; exact pow_ne_zero 4 h)).sub_const 1)).congr_deriv ?_
    simp only [id, Pi.pow_apply, Pi.div_apply]; push_cast; field_simp; ring
  have := rises_from (f := fun x => -log (1 - x) - x - (x ^ 2 * (3 - x) / (6 * (1 - x) ^ 2) - x ^ 2 / 20 * ((1 + 6 * x + x ^ 2) / (1 - x) ^ 4 - 1)))
    (fun x hx => (log_slope hx.2).sub ((upper_slope hx.2).sub (d x hx.2))) (fun x hx => ?_) (by simp) hx
  · linarith
  · have h : 0 < 1 - x := by linarith [hx.2]
    have e : x / (1 - x) - ((6 * x - 3 * x ^ 2 + x ^ 3) / (6 * (1 - x) ^ 3) - 1 / 20 * ((2 * x + 20 * x ^ 2 + 10 * x ^ 3) / (1 - x) ^ 5 - 2 * x)) =
        x ^ 3 * (200 - 130 * x + 20 * x ^ 2 + 6 * x ^ 3) / (60 * (1 - x) ^ 5) := by field_simp; ring
    rw [e]
    have h0 := hx.1
    have : 0 ≤ 200 - 130 * x + 20 * x ^ 2 + 6 * x ^ 3 := by have := hx.2; have := pow_nonneg h0 3; have := pow_nonneg h0 2; linarith
    positivity

lemma emm_far {k : ℝ} (hk : 0 < k) : Tendsto (fun n : ℕ => emm (k + n)) atTop (𝓝 0) := by
  have g : Tendsto (fun y : ℝ => 1 / 6 * (1 / y ^ 2)) atTop (𝓝 0) := lim0 ((inv_pow_far 2 two_ne_zero).const_mul (1 / 6)) (by norm_num)
  refine squeeze_zero_norm (fun n => ?_) (g.comp (far_nat k))
  have hy : 0 < k + n := by positivity
  obtain ⟨-, q0, q1⟩ := sQ_facts hy
  obtain ⟨-, p0, p1⟩ := sP_facts hy
  change 0 < sQ (k + n) at q0
  change sQ (k + n) < _ at q1
  change 0 < sP (k + n) at p0
  change sP (k + n) < _ at p1
  set y := k + n
  have a1 := mul_pos hy q0
  have a2 : y * sQ y < 1 / 6 * (1 / y ^ 2) := by
    have := mul_lt_mul_of_pos_left q1 hy
    refine this.trans_eq ?_; field_simp
  have a3 : (1 / 12 : ℝ) / y ^ 2 ≤ 1 / 6 * (1 / y ^ 2) := by
    have : 0 < 1 / y ^ 2 := by positivity
    rw [div_eq_mul_one_div]; linarith
  simp only [Function.comp, Real.norm_eq_abs, emm]
  rw [abs_le]; constructor <;> linarith

lemma small_square {k : ℝ} (hk : 0 < k) : 1 / (k + 1) ^ 2 ∈ Ico (0 : ℝ) 1 :=
  ⟨by positivity, by rw [div_lt_one (by positivity)]; nlinarith⟩

lemma upper_is {y : ℝ} (hy : 0 < y) : (1 / (y + 1) ^ 2) ^ 2 * (3 - 1 / (y + 1) ^ 2) / (6 * (1 - 1 / (y + 1) ^ 2) ^ 2) =
    1 / 12 * (1 / y ^ 2) - 2 * (1 / 12 * (1 / (y + 1) ^ 2)) + 1 / 12 * (1 / (y + 2) ^ 2) := by
  have : 1 - 1 / (y + 1) ^ 2 = (y + 2) * y / (y + 1) ^ 2 := by field_simp; ring
  rw [this]; field_simp; ring

lemma lower_is {y : ℝ} (hy : 0 < y) :
    (1 / (y + 1) ^ 2) ^ 2 / 20 * ((1 + 6 * (1 / (y + 1) ^ 2) + (1 / (y + 1) ^ 2) ^ 2) / (1 - 1 / (y + 1) ^ 2) ^ 4 - 1) =
      1 / 40 * (1 / y ^ 4) - 2 * (1 / 40 * (1 / (y + 1) ^ 4)) + 1 / 40 * (1 / (y + 2) ^ 4) := by
  have : 1 - 1 / (y + 1) ^ 2 = (y + 2) * y / (y + 1) ^ 2 := by field_simp; ring
  rw [this]; field_simp; ring

lemma emm_le {k : ℝ} (hk : 0 < k) : emm k ≤ 1 / (12 * k ^ 2) := by
  have := nonneg_of_bend (u := fun k => 1 / 12 * (1 / k ^ 2) - emm k) (k := k) ?_ fun n => ?_
  · have e : 1 / (12 * k ^ 2) = 1 / 12 * (1 / k ^ 2) := by field_simp
    rw [e]; linarith
  · exact lim0 ((((inv_pow_far 2 two_ne_zero).comp (far_nat k)).const_mul (1 / 12)).sub (emm_far hk)) (by norm_num)
  · have hy : 0 < k + n := by positivity
    have h1 := emm_bend hy
    have h2 := log_upper (small_square hy)
    rw [upper_is hy] at h2
    linarith

lemma le_emm {k : ℝ} (hk : 0 < k) : 1 / (12 * k ^ 2) - 1 / (40 * k ^ 4) ≤ emm k := by
  have := nonneg_of_bend (u := fun k => emm k - (1 / 12 * (1 / k ^ 2) - 1 / 40 * (1 / k ^ 4))) (k := k) ?_ fun n => ?_
  · have e : 1 / (12 * k ^ 2) = 1 / 12 * (1 / k ^ 2) := by field_simp
    have e2 : 1 / (40 * k ^ 4) = 1 / 40 * (1 / k ^ 4) := by field_simp
    rw [e, e2]; linarith
  · exact lim0 ((emm_far hk).sub ((((inv_pow_far 2 two_ne_zero).comp (far_nat k)).const_mul (1 / 12)).sub
      (((inv_pow_far 4 four_ne_zero).comp (far_nat k)).const_mul (1 / 40)))) (by norm_num)
  · have hy : 0 < k + n := by positivity
    have h1 := emm_bend hy
    have h2 := log_lower (small_square hy)
    rw [upper_is hy, lower_is hy] at h2
    linarith

/-- `l k = log k - ψ k` of the page, and `Λ τ = l (1 / τ) / τ`. -/
noncomputable def ell (k : ℝ) : ℝ := log k - psi k
noncomputable def Lam (τ : ℝ) : ℝ := ell (1 / τ) / τ

lemma hasDerivAt_ell {k : ℝ} (hk : 0 < k) : HasDerivAt ell (-(1 / (2 * k ^ 2) + sQ k)) k :=
  ((hasDerivAt_log hk.ne').sub (hasDerivAt_psi hk)).congr_deriv (by field_simp; ring)

/-- "A Gamma on exact failures" of offsets_mixtures.rst: the slope of `Λ` is between `1 / 12 - τ² / 40` and `1 / 12`. -/
theorem lambda_slope {τ : ℝ} (hτ : 0 < τ) : ∃ m, HasDerivAt Lam m τ ∧ 1 / 12 - τ ^ 2 / 40 ≤ m ∧ m ≤ 1 / 12 := by
  have hk : 0 < 1 / τ := by positivity
  have hi : HasDerivAt (fun τ : ℝ => 1 / τ) (-(τ ^ 2)⁻¹) τ := by simpa [one_div] using hasDerivAt_inv hτ.ne'
  have h := ((hasDerivAt_ell hk).comp τ hi).div (hasDerivAt_id τ) hτ.ne'
  refine ⟨emm (1 / τ) / τ ^ 2, h.congr_deriv ?_, ?_, ?_⟩
  · simp only [Function.comp, id, emm]
    rw [ell, psi_is hk]; field_simp; ring
  · rw [le_div_iff₀ (by positivity)]
    refine le_trans (le_of_eq ?_) (le_emm hk); field_simp
  · rw [div_le_iff₀ (by positivity)]
    refine (emm_le hk).trans (le_of_eq ?_); field_simp

/-- `l` falls, from infinity to 0, and its slope against `τ = 1 / k` is below `1 / 2 + 1 / (6 k)`. -/
theorem ell_facts : StrictAntiOn ell (Ioi 0) ∧ Tendsto ell atTop (𝓝 0) ∧ (∀ k, 0 < k → 1 / (2 * k) < ell k) ∧
    ∀ k, 0 < k → k ^ 2 * (deriv psi k - 1 / k) < 1 / 2 + 1 / (6 * k) := by
  refine ⟨?_, ?_, fun k hk => ?_, fun k hk => ?_⟩
  · refine strictAntiOn_of_hasDerivWithinAt_neg (convex_Ioi 0) (fun x hx => (hasDerivAt_ell hx).continuousAt.continuousWithinAt)
      (fun x hx => (hasDerivAt_ell (interior_subset hx)).hasDerivWithinAt) fun x hx => ?_
    have hx' : 0 < x := interior_subset hx
    have : 0 < sQ x := (sQ_facts hx').2.1
    have : 0 < 1 / (2 * x ^ 2) := by positivity
    linarith
  · have h : Tendsto (fun k : ℝ => 1 / 2 * (1 / k ^ 1) + 1 / 12 * (1 / k ^ 2)) atTop (𝓝 0) := by
      exact lim0 (((inv_pow_far 1 one_ne_zero).const_mul (1 / 2)).add ((inv_pow_far 2 two_ne_zero).const_mul (1 / 12))) (by norm_num)
    refine squeeze_zero' ?_ ?_ h
    · filter_upwards [eventually_gt_atTop 0] with k hk
      have : 0 < sP k := (sP_facts hk).2.1
      rw [ell, psi_is hk]; positivity
    · filter_upwards [eventually_gt_atTop 0] with k hk
      have : sP k < 1 / 12 / k ^ 2 := (sP_facts hk).2.2
      rw [ell, psi_is hk, pow_one]
      have e1 : 1 / (2 * k) = 1 / 2 * (1 / k) := by field_simp
      have e2 : 1 / 12 / k ^ 2 = 1 / 12 * (1 / k ^ 2) := by field_simp
      linarith
  · have : 0 < sP k := (sP_facts hk).2.1
    rw [ell, psi_is hk]; linarith
  · have h := (psi_slope_bounds hk).2
    have h2 := mul_lt_mul_of_pos_left (sub_lt_sub_right h (1 / k)) (pow_pos hk 2)
    refine h2.trans_eq ?_; field_simp; ring

end Surpyval.OffsetsMixturesDigamma

#print axioms Surpyval.OffsetsMixturesDigamma.log_gamma_is
#print axioms Surpyval.OffsetsMixturesDigamma.psi_is
#print axioms Surpyval.OffsetsMixturesDigamma.psi_slope_bounds
#print axioms Surpyval.OffsetsMixturesDigamma.lambda_slope
#print axioms Surpyval.OffsetsMixturesDigamma.ell_facts
