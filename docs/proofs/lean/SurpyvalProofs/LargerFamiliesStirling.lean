import SurpyvalProofs.LargerFamiliesTilt

/-!
Lemma 5 of larger_families.rst: how the log of the highest density of the GeneralizedGamma's `w` bends in `Q` next to the Normal. The page has
it from Binet's formula. Here the rest of Stirling's formula is a sum over the numbers `x, x + 1, ...`, whose second slope is that of a
ratio of polynomials, and each bound is one of its terms.
-/

open Real Set Filter Topology

namespace Surpyval.LargerFamiliesStirling

/-! ## The terms -/

noncomputable def st (x : ℝ) : ℝ := (x + 1 / 2) * (log (x + 1) - log x) - 1
noncomputable def st1 (x : ℝ) : ℝ := log (x + 1) - log x - (x + 1 / 2) / (x * (x + 1))
noncomputable def st2 (x : ℝ) : ℝ := 1 / (2 * x ^ 2 * (x + 1) ^ 2)

lemma hasDeriv_logs {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x => log (x + 1) - log x) (1 / (x + 1) - 1 / x) x := by
  have h1 := ((hasDerivAt_id x).add_const (1 : ℝ)).log (show id x + 1 ≠ 0 by simp only [id]; linarith)
  exact (h1.sub (hasDerivAt_log hx.ne')).congr_deriv (by simp [one_div])

lemma hasDeriv_st {x : ℝ} (hx : 0 < x) : HasDerivAt st (st1 x) x := by
  refine ((((hasDerivAt_id x).add_const (1 / 2 : ℝ)).mul (hasDeriv_logs hx)).sub_const 1).congr_deriv ?_
  simp only [id, st1]; have : x + 1 ≠ 0 := by linarith
  field_simp; ring

lemma hasDeriv_st1 {x : ℝ} (hx : 0 < x) : HasDerivAt st1 (st2 x) x := by
  have h1 : x + 1 ≠ 0 := by linarith
  refine ((hasDeriv_logs hx).sub (((hasDerivAt_id x).add_const (1 / 2 : ℝ)).div ((hasDerivAt_id x).mul ((hasDerivAt_id x).add_const (1 : ℝ)))
    (mul_ne_zero hx.ne' h1))).congr_deriv ?_
  simp only [id, st2, Pi.mul_apply]; field_simp; ring

lemma logs_tendsto : Tendsto (fun x : ℝ => log (x + 1) - log x) atTop (𝓝 0) := by
  have h : Tendsto (fun x : ℝ => log (1 + x⁻¹)) atTop (𝓝 0) := by
    have := (tendsto_inv_atTop_zero (𝕜 := ℝ)).const_add 1
    rw [add_zero] at this
    simpa using this.log one_ne_zero
  refine h.congr' ((eventually_gt_atTop 0).mono fun x hx => ?_)
  have hx : (0 : ℝ) < x := hx
  show _ = log (x + 1) - log x
  rw [← log_div (by linarith) hx.ne']; congr 1; field_simp

/-- A function that tends to 0 and has slopes of one sign has the other sign. -/
lemma nonneg_of_falls {f f' : ℝ → ℝ} {a : ℝ} (hd : ∀ x, a < x → HasDerivAt f (f' x) x) (hf : ∀ x, a < x → f' x ≤ 0)
    (h0 : Tendsto f atTop (𝓝 0)) {x : ℝ} (hx : a < x) : 0 ≤ f x := by
  have anti : AntitoneOn f (Ioi a) := antitoneOn_of_deriv_nonpos (convex_Ioi a) (fun z hz => (hd z hz).continuousAt.continuousWithinAt)
    (fun z hz => (hd z (by rwa [interior_Ioi] at hz)).differentiableAt.differentiableWithinAt)
    fun z hz => by rw [interior_Ioi] at hz; rw [(hd z hz).deriv]; exact hf z hz
  exact le_of_tendsto h0 ((eventually_ge_atTop x).mono fun z hz => anti hx (lt_of_lt_of_le hx hz) hz)

lemma tendsto_pow_inv (c : ℝ) {n : ℕ} (hn : n ≠ 0) : Tendsto (fun x : ℝ => c / x ^ n) atTop (𝓝 0) :=
  tendsto_const_nhds.div_atTop (tendsto_pow_atTop hn)

lemma tendsto_pow_inv_shift (c : ℝ) {n : ℕ} (hn : n ≠ 0) : Tendsto (fun x : ℝ => c / (x + 1) ^ n) atTop (𝓝 0) :=
  (tendsto_pow_inv c hn).comp (tendsto_atTop_add_const_right _ 1 tendsto_id)

lemma st1_tendsto : Tendsto st1 atTop (𝓝 0) := by
  have h : Tendsto (fun x : ℝ => (x + 1 / 2) / (x * (x + 1))) atTop (𝓝 0) := by
    refine squeeze_zero' ((eventually_gt_atTop 0).mono fun x hx => ?_) ((eventually_gt_atTop 0).mono fun x hx => ?_) (tendsto_pow_inv 1 one_ne_zero)
    · have hx : (0 : ℝ) < x := hx
      positivity
    · have hx : (0 : ℝ) < x := hx
      rw [pow_one, div_le_div_iff₀ (by positivity) hx]; nlinarith
  have := logs_tendsto.sub h
  rw [sub_zero] at this
  exact this

lemma hasDeriv_inv_pow (c : ℝ) (n : ℕ) {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x : ℝ => c / x ^ n) (-(n * c) / x ^ (n + 1)) x := by
  refine ((hasDerivAt_const x c).div (hasDerivAt_pow n x) (pow_ne_zero n hx.ne')).congr_deriv ?_
  rcases n with _ | n
  · simp
  · simp only [Nat.add_sub_cancel]; field_simp; push_cast; ring

lemma hasDeriv_inv_pow_shift (c : ℝ) (n : ℕ) {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x : ℝ => c / (x + 1) ^ n) (-(n * c) / (x + 1) ^ (n + 1)) x := by
  exact ((hasDeriv_inv_pow c n (show 0 < x + 1 by linarith)).comp x ((hasDerivAt_id x).add_const (1 : ℝ))).congr_deriv (mul_one _)

/-- `-1 / (12 x²) + 1 / (120 x⁴) - 1 / (252 x⁶)`, and its slope. -/
noncomputable def lowP (x : ℝ) : ℝ := -1 / 12 / x ^ 2 + 1 / 120 / x ^ 4 + -1 / 252 / x ^ 6
noncomputable def upP (x : ℝ) : ℝ := 1 / 6 / x ^ 3 + -1 / 30 / x ^ 5 + 1 / 42 / x ^ 7

lemma hasDeriv_lowP {x : ℝ} (hx : 0 < x) : HasDerivAt lowP (upP x) x := by
  refine (((hasDeriv_inv_pow (-1 / 12) 2 hx).add (hasDeriv_inv_pow (1 / 120) 4 hx)).add (hasDeriv_inv_pow (-1 / 252) 6 hx)).congr_deriv ?_
  simp only [upP]; push_cast; congr 2 <;> norm_num

lemma lowP_tendsto : Tendsto lowP atTop (𝓝 0) := by
  have := ((tendsto_pow_inv (-1 / 12) two_ne_zero).add (tendsto_pow_inv (1 / 120) four_ne_zero)).add
    (tendsto_pow_inv (-1 / 252) (n := 6) (by norm_num))
  rw [add_zero, add_zero] at this
  exact this

lemma st2_le {x : ℝ} (hx : 0 < x) : st2 x ≤ upP x - upP (x + 1) := by
  have h : upP x - upP (x + 1) - st2 x = (63 * x ^ 4 + 126 * x ^ 3 + 98 * x ^ 2 + 35 * x + 5) / (210 * x ^ 7 * (x + 1) ^ 7) := by
    have : x + 1 ≠ 0 := by linarith
    simp only [upP, st2]; field_simp; ring
  have : 0 ≤ upP x - upP (x + 1) - st2 x := by rw [h]; positivity
  linarith

/-- What `S''` is at least. -/
noncomputable def lowQ (x : ℝ) : ℝ := 1 / 6 / x ^ 3 + -1 / 30 / x ^ 5 + 1 / 100 / x ^ 7

lemma le_st2 {x : ℝ} (hx : 1 ≤ x) : lowQ x - lowQ (x + 1) ≤ st2 x := by
  obtain ⟨y, hy, rfl⟩ : ∃ y : ℝ, 0 ≤ y ∧ x = 1 + y := ⟨x - 1, by linarith, by ring⟩
  have h : st2 (1 + y) - (lowQ (1 + y) - lowQ (1 + y + 1)) =
      (29 * y ^ 6 + 261 * y ^ 5 + 925 * y ^ 4 + 1635 * y ^ 3 + 1477 * y ^ 2 + 597 * y + 59) / (300 * (1 + y) ^ 7 * (1 + y + 1) ^ 7) := by
    have h1 : 1 + y ≠ 0 := by linarith
    have h2 : 1 + y + 1 ≠ 0 := by linarith
    simp only [lowQ, st2]; field_simp; ring
  have : 0 ≤ st2 (1 + y) - (lowQ (1 + y) - lowQ (1 + y + 1)) := by rw [h]; positivity
  linarith

lemma st2_nonneg (x : ℝ) : 0 ≤ st2 x := by unfold st2; positivity

/-- `st1` is at least the difference of `lowP`, and at most 0. -/
lemma le_st1 {x : ℝ} (hx : 0 < x) : lowP x - lowP (x + 1) ≤ st1 x := by
  have h := nonneg_of_falls (f := fun x => st1 x - (lowP x - lowP (x + 1))) (f' := fun x => st2 x - (upP x - upP (x + 1))) (a := 0)
    (fun z hz => by
      have h1 := (hasDeriv_lowP (show 0 < z + 1 by linarith)).comp z ((hasDerivAt_id z).add_const (1 : ℝ))
      exact ((hasDeriv_st1 hz).sub ((hasDeriv_lowP hz).sub h1)).congr_deriv (by ring))
    (fun z hz => by linarith [st2_le hz])
    (by
      have := st1_tendsto.sub (lowP_tendsto.sub (lowP_tendsto.comp (tendsto_atTop_add_const_right _ 1 tendsto_id)))
      rw [sub_zero, sub_zero] at this
      exact this) hx
  linarith

lemma st1_nonpos {x : ℝ} (hx : 0 < x) : st1 x ≤ 0 := by
  have h := nonneg_of_falls (f := fun x => -st1 x) (f' := fun x => -st2 x) (a := 0) (fun z hz => (hasDeriv_st1 hz).neg)
    (fun z _ => neg_nonpos.2 (st2_nonneg z)) (by have := st1_tendsto.neg; rw [neg_zero] at this; exact this) hx
  linarith

/-- Simple bounds, for the sums. -/
lemma st1_ge {x : ℝ} (hx : 0 < x) : -(1 / 6 / x ^ 3) ≤ st1 x := by
  have h := nonneg_of_falls (f := fun x => st1 x + 1 / 6 / x ^ 3) (f' := fun x => st2 x + -((3 : ℕ) * (1 / 6)) / x ^ (3 + 1)) (a := 0)
    (fun z hz => (hasDeriv_st1 hz).add (hasDeriv_inv_pow (1 / 6) 3 hz))
    (fun z hz => by
      have : st2 z ≤ 1 / 2 / z ^ 4 := by
        rw [st2, div_div]
        refine div_le_div_of_nonneg_left zero_le_one (by positivity) ?_
        have h1 : (1 : ℝ) ≤ z + 1 := by linarith
        have h2 : z ^ 2 ≤ (z + 1) ^ 2 := pow_le_pow_left₀ hz.le (by linarith) 2
        nlinarith [mul_le_mul_of_nonneg_left h2 (sq_nonneg z)]
      have e : -((3 : ℕ) * (1 / 6 : ℝ)) / z ^ (3 + 1) = -(1 / 2 / z ^ 4) := by push_cast; norm_num; ring
      rw [e]; linarith)
    (by have := st1_tendsto.add (tendsto_pow_inv (1 / 6) three_ne_zero); rw [add_zero] at this; exact this) hx
  linarith

lemma st_tendsto : Tendsto st atTop (𝓝 0) := by
  -- `x (log (x + 1) - log x) → 1`
  have h1 : Tendsto (fun x : ℝ => x * log (1 + 1 / x)) atTop (𝓝 1) := by
    simpa using Real.tendsto_mul_log_one_add_div_atTop 1
  have h2 := (h1.add (logs_tendsto.const_mul (1 / 2))).sub_const 1
  rw [mul_zero, add_zero, sub_self] at h2
  refine h2.congr' ((eventually_gt_atTop 0).mono fun x hx => ?_)
  have hx : (0 : ℝ) < x := hx
  have e : log (1 + 1 / x) = log (x + 1) - log x := by rw [← log_div (by linarith) hx.ne']; congr 1; field_simp
  rw [e, st]; ring

lemma st_nonneg {x : ℝ} (hx : 0 < x) : 0 ≤ st x :=
  nonneg_of_falls (a := 0) (fun _ hz => hasDeriv_st hz) (fun _ hz => st1_nonpos hz) st_tendsto hx

lemma st_le {x : ℝ} (hx : 0 < x) : st x ≤ 1 / 12 / x ^ 2 := by
  have h := nonneg_of_falls (f := fun x => 1 / 12 / x ^ 2 - st x) (f' := fun x => -((2 : ℕ) * (1 / 12)) / x ^ (2 + 1) - st1 x) (a := 0)
    (fun z hz => (hasDeriv_inv_pow (1 / 12) 2 hz).sub (hasDeriv_st hz))
    (fun z hz => by
      have e : -((2 : ℕ) * (1 / 12 : ℝ)) / z ^ (2 + 1) = -(1 / 6 / z ^ 3) := by push_cast; norm_num; ring
      rw [e]; linarith [st1_ge hz])
    (by have := (tendsto_pow_inv (1 / 12) two_ne_zero).sub st_tendsto; rw [sub_zero] at this; exact this) hx
  linarith

/-! ## The sums -/

noncomputable def S (x : ℝ) : ℝ := ∑' n : ℕ, st (x + n)
noncomputable def S1 (x : ℝ) : ℝ := ∑' n : ℕ, st1 (x + n)
noncomputable def S2 (x : ℝ) : ℝ := ∑' n : ℕ, st2 (x + n)

lemma shift_pos {x : ℝ} (hx : 0 < x) (n : ℕ) : 0 < x + n := by positivity

lemma sum_inv {a c : ℝ} (ha : 0 < a) {p : ℕ} (hp : 2 ≤ p) : Summable fun n : ℕ => c / (a + n) ^ p := by
  have h : Summable fun n : ℕ => 1 / ((n : ℝ) + a) ^ p := by
    have h2 : Summable fun n : ℕ => 1 / ((n : ℝ)) ^ p := summable_one_div_nat_pow.2 (by omega)
    refine Summable.of_norm_bounded_eventually_nat (h2.mul_left 1) ((eventually_gt_atTop 0).mono fun n hn => ?_)
    have hn : (0 : ℝ) < n := by exact_mod_cast hn
    rw [Real.norm_of_nonneg (by positivity), one_mul]
    exact div_le_div_of_nonneg_left zero_le_one (by positivity) (pow_le_pow_left₀ hn.le (by linarith) p)
  refine (h.mul_left c).congr fun n => ?_
  rw [add_comm a]; ring

lemma summable_st {x : ℝ} (hx : 0 < x) : Summable fun n : ℕ => st (x + n) :=
  Summable.of_nonneg_of_le (fun n => st_nonneg (shift_pos hx n)) (fun n => st_le (shift_pos hx n)) (sum_inv hx le_rfl)

lemma summable_st1 {x : ℝ} (hx : 0 < x) : Summable fun n : ℕ => st1 (x + n) := by
  refine Summable.of_norm_bounded (sum_inv (c := 1 / 6) hx (p := 3) (by norm_num)) fun n => ?_
  have := shift_pos hx n
  rw [Real.norm_eq_abs, abs_of_nonpos (st1_nonpos this)]; linarith [st1_ge this]

lemma st2_bound {x : ℝ} (hx : 0 < x) : st2 x ≤ 1 / 2 / x ^ 4 := by
  rw [st2, div_div]
  refine div_le_div_of_nonneg_left zero_le_one (by positivity) ?_
  have h2 : x ^ 2 ≤ (x + 1) ^ 2 := pow_le_pow_left₀ hx.le (by linarith) 2
  nlinarith [mul_le_mul_of_nonneg_left h2 (sq_nonneg x)]

lemma summable_st2 {x : ℝ} (hx : 0 < x) : Summable fun n : ℕ => st2 (x + n) :=
  Summable.of_nonneg_of_le (fun n => st2_nonneg _) (fun n => st2_bound (shift_pos hx n)) (sum_inv hx (by norm_num))

/-- A sum of terms with slopes under a sum that converges. -/
lemma hasDeriv_sum {f f' : ℝ → ℝ} {c : ℝ} {p : ℕ} (hp : 2 ≤ p) (hd : ∀ x, 0 < x → HasDerivAt f (f' x) x)
    (hb : ∀ x, 0 < x → |f' x| ≤ c / x ^ p) (hc : 0 ≤ c) (hs : ∀ x, 0 < x → Summable fun n : ℕ => f (x + n)) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (fun x => ∑' n : ℕ, f (x + n)) (∑' n : ℕ, f' (x + n)) x := by
  have ha : 0 < x / 2 := by linarith
  have h1 : ∀ (n : ℕ) (y : ℝ), y ∈ Ioi (x / 2) → HasDerivAt (fun y => f (y + n)) (f' (y + n)) y := fun n y hy => by
    have hy : x / 2 < y := hy
    exact ((hd (y + n) (shift_pos (by linarith) n)).comp y ((hasDerivAt_id y).add_const (n : ℝ))).congr_deriv (mul_one _)
  have h2 : ∀ (n : ℕ) (y : ℝ), y ∈ Ioi (x / 2) → ‖f' (y + n)‖ ≤ c / (x / 2 + n) ^ p := fun n y hy => by
    have hy : x / 2 < y := hy
    refine (hb _ (shift_pos (by linarith) n)).trans ?_
    exact div_le_div_of_nonneg_left hc (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) p)
  have hx2 : x ∈ Ioi (x / 2) := show x / 2 < x by linarith
  exact hasDerivAt_tsum_of_isPreconnected (g := fun (n : ℕ) y => f (y + n)) (g' := fun (n : ℕ) y => f' (y + n)) (sum_inv (c := c) ha hp)
    isOpen_Ioi isPreconnected_Ioi h1 h2 hx2 (hs x hx) hx2

lemma hasDeriv_S {x : ℝ} (hx : 0 < x) : HasDerivAt S (S1 x) x :=
  hasDeriv_sum (c := 1 / 6) (p := 3) (by norm_num) (fun _ h => hasDeriv_st h)
    (fun z hz => by rw [abs_of_nonpos (st1_nonpos hz)]; linarith [st1_ge hz]) (by norm_num) (fun _ h => summable_st h) hx

lemma hasDeriv_S1 {x : ℝ} (hx : 0 < x) : HasDerivAt S1 (S2 x) x :=
  hasDeriv_sum (c := 1 / 2) (p := 4) (by norm_num) (fun _ h => hasDeriv_st1 h)
    (fun z hz => by rw [abs_of_nonneg (st2_nonneg z)]; exact st2_bound hz) (by norm_num) (fun _ h => summable_st1 h) hx

/-- A sum of differences. -/
lemma telescope {q : ℝ → ℝ} (h0 : Tendsto q atTop (𝓝 0)) (x : ℝ) (hs : Summable fun n : ℕ => q (x + n) - q (x + n + 1)) :
    ∑' n : ℕ, (q (x + n) - q (x + n + 1)) = q x := by
  refine (hs.hasSum_iff_tendsto_nat.2 ?_).tsum_eq
  have e : ∀ N : ℕ, ∑ n ∈ Finset.range N, (q (x + n) - q (x + n + 1)) = q x - q (x + N) := fun N => by
    have := Finset.sum_range_sub' (fun n : ℕ => q (x + n)) N
    simp only [Nat.cast_add, Nat.cast_one, Nat.cast_zero, add_zero, ← add_assoc] at this
    exact this
  simp only [e]
  have := (h0.comp (tendsto_atTop_add_const_left _ x tendsto_natCast_atTop_atTop)).const_sub (q x)
  simpa using this

lemma S1_ge {x : ℝ} (hx : 0 < x) : lowP x ≤ S1 x := by
  have s1 : ∀ (c : ℝ) (p : ℕ), 2 ≤ p → Summable fun n : ℕ => c / (x + n) ^ p := fun c p hp => sum_inv hx hp
  have s2 : ∀ (c : ℝ) (p : ℕ), 2 ≤ p → Summable fun n : ℕ => c / (x + n + 1) ^ p := fun c p hp => by
    refine (sum_inv (c := c) (show 0 < x + 1 by linarith) hp).congr fun n => ?_
    rw [show x + 1 + (n : ℝ) = x + n + 1 by ring]
  have hs : Summable fun n : ℕ => lowP (x + n) - lowP (x + n + 1) := by
    simp only [lowP]
    exact (((s1 _ 2 le_rfl).add (s1 _ 4 (by norm_num))).add (s1 _ 6 (by norm_num))).sub
      (((s2 _ 2 le_rfl).add (s2 _ 4 (by norm_num))).add (s2 _ 6 (by norm_num)))
  rw [← telescope lowP_tendsto x hs]
  exact hs.tsum_le_tsum (fun n => le_st1 (shift_pos hx n)) (summable_st1 hx)

lemma S2_ge {x : ℝ} (hx : 1 ≤ x) : lowQ x ≤ S2 x := by
  have hx0 : 0 < x := by linarith
  have s1 : ∀ (c : ℝ) (p : ℕ), 2 ≤ p → Summable fun n : ℕ => c / (x + n) ^ p := fun c p hp => sum_inv hx0 hp
  have s2 : ∀ (c : ℝ) (p : ℕ), 2 ≤ p → Summable fun n : ℕ => c / (x + n + 1) ^ p := fun c p hp => by
    refine (sum_inv (c := c) (show 0 < x + 1 by linarith) hp).congr fun n => ?_
    rw [show x + 1 + (n : ℝ) = x + n + 1 by ring]
  have hs : Summable fun n : ℕ => lowQ (x + n) - lowQ (x + n + 1) := by
    simp only [lowQ]
    exact (((s1 _ 3 (by norm_num)).add (s1 _ 5 (by norm_num))).add (s1 _ 7 (by norm_num))).sub
      (((s2 _ 3 (by norm_num)).add (s2 _ 5 (by norm_num))).add (s2 _ 7 (by norm_num)))
  have h0 : Tendsto lowQ atTop (𝓝 0) := by
    have := ((tendsto_pow_inv (1 / 6) three_ne_zero).add (tendsto_pow_inv (-1 / 30) (n := 5) (by norm_num))).add
      (tendsto_pow_inv (1 / 100) (n := 7) (by norm_num))
    rw [add_zero, add_zero] at this
    exact this
  rw [← telescope h0 x hs]
  exact hs.tsum_le_tsum (fun n => le_st2 (by have : (0 : ℝ) ≤ n := Nat.cast_nonneg n; linarith)) (summable_st2 hx0)

/-! ## The log of the gamma function -/

/-- The number that makes the Gamma function 1 at 1 (it is `log √(2 π)`, which is not needed). -/
noncomputable def K : ℝ := 1 - S 1

/-- Stirling's formula with its rest. -/
theorem log_gamma_rest {x : ℝ} (hx : 0 < x) : log (Gamma x) = (x - 1 / 2) * log x - x + S x + K := by
  let f : ℝ → ℝ := fun x => (x - 1 / 2) * log x - x + S x + K
  have d1 : ∀ x, 0 < x → HasDerivAt f (log x - 1 / 2 / x ^ 1 + S1 x) x := fun x hx => by
    refine (((((hasDerivAt_id x).sub_const (1 / 2 : ℝ)).mul (hasDerivAt_log hx.ne')).sub (hasDerivAt_id x)).add (hasDeriv_S hx)).add_const K
      |>.congr_deriv ?_
    simp only [id]; field_simp; ring
  have d2 : ∀ x, 0 < x → HasDerivAt (fun x => log x - 1 / 2 / x ^ 1 + S1 x) (x⁻¹ + 1 / 2 / x ^ 2 + S2 x) x := fun x hx => by
    refine (((hasDerivAt_log hx.ne').sub (hasDeriv_inv_pow (1 / 2) 1 hx)).add (hasDeriv_S1 hx)).congr_deriv ?_
    push_cast; ring
  have conv : ConvexOn ℝ (Ioi 0) f := by
    have e : ∀ x ∈ Ioi (0 : ℝ), deriv f =ᶠ[𝓝 x] fun x => log x - 1 / 2 / x ^ 1 + S1 x := fun x hx =>
      Filter.eventually_of_mem (Ioi_mem_nhds (show 0 < x from hx)) fun z hz => (d1 z hz).deriv
    refine convexOn_of_deriv2_nonneg' (convex_Ioi 0) (fun x hx => (d1 x hx).differentiableAt.differentiableWithinAt)
      (fun x hx => ((d2 x hx).congr_of_eventuallyEq (e x hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id]
    rw [((d2 x hx).congr_of_eventuallyEq (e x hx)).deriv]
    have hx : 0 < x := hx
    have : 0 ≤ S2 x := tsum_nonneg fun n => st2_nonneg _
    positivity
  have feq : ∀ x, 0 < x → f (x + 1) = log x + f x := fun x hx => by
    have h1 := (summable_st hx).tsum_eq_zero_add
    have h2 : S x = st x + S (x + 1) := by
      show ∑' n : ℕ, st (x + n) = _
      rw [h1, S]
      congr 1
      · simp
      · refine tsum_congr fun n => ?_
        push_cast; congr 1; ring
    simp only [f, h2, st]; ring
  have key := eq_Gamma_of_log_convex (f := fun x => exp (f x)) (by
      have : log ∘ (fun x => exp (f x)) = f := by ext x; simp
      rw [this]; exact conv) (fun {y} hy => by rw [feq y hy, exp_add, exp_log hy]) (fun {y} _ => exp_pos _) (by
      have : f 1 = 0 := by simp only [f, K, log_one]; ring
      simp only [this, exp_zero])
  rw [← key hx, log_exp]

/-! ## Lemma 5 -/

open Surpyval.LargerFamiliesTilt

attribute [local irreducible] S S1 S2

/-- `c_w(Q)` is minus the rest at `1 / Q²`, and a number. -/
lemma cw_eq {Q : ℝ} (hQ : Q ≠ 0) : cw Q = -K - S (1 / Q ^ 2) := by
  have hk : 0 < 1 / Q ^ 2 := by positivity
  have hl : log (1 / Q ^ 2) = -(2 * log |Q|) := by
    rw [one_div, log_inv, ← sq_abs, log_pow]; push_cast; ring
  rw [cw, log_gamma_rest hk, hl]; ring

noncomputable def cw1 (Q : ℝ) : ℝ := 2 / Q ^ 3 * S1 (1 / Q ^ 2)
noncomputable def cw2 (Q : ℝ) : ℝ := -6 / Q ^ 4 * S1 (1 / Q ^ 2) - 4 / Q ^ 6 * S2 (1 / Q ^ 2)

lemma hasDeriv_inv_sq {Q : ℝ} (hQ : Q ≠ 0) : HasDerivAt (fun Q : ℝ => 1 / Q ^ 2) (-2 / Q ^ 3) Q := by
  refine ((hasDerivAt_const Q (1 : ℝ)).div (hasDerivAt_pow 2 Q) (pow_ne_zero 2 hQ)).congr_deriv ?_
  field_simp; push_cast; ring

lemma hasDeriv_cw {Q : ℝ} (hQ : Q ≠ 0) : HasDerivAt cw (cw1 Q) Q := by
  have hk : 0 < 1 / Q ^ 2 := by positivity
  have near : cw =ᶠ[𝓝 Q] fun Q => -K - S (1 / Q ^ 2) := by
    filter_upwards [isOpen_ne.mem_nhds hQ] with q hq
    exact cw_eq hq
  have hS : HasDerivAt (fun Q : ℝ => S (1 / Q ^ 2)) (S1 (1 / Q ^ 2) * (-2 / Q ^ 3)) Q := (hasDeriv_S hk).comp Q (hasDeriv_inv_sq hQ)
  have h := (hS.const_sub (-K)).congr_of_eventuallyEq near
  exact h.congr_deriv (by rw [cw1]; ring)

lemma hasDeriv_cw1 {Q : ℝ} (hQ : Q ≠ 0) : HasDerivAt cw1 (cw2 Q) Q := by
  have hk : 0 < 1 / Q ^ 2 := by positivity
  have hS : HasDerivAt (fun Q : ℝ => S1 (1 / Q ^ 2)) (S2 (1 / Q ^ 2) * (-2 / Q ^ 3)) Q := (hasDeriv_S1 hk).comp Q (hasDeriv_inv_sq hQ)
  have h2 : HasDerivAt (fun Q : ℝ => 2 / Q ^ 3) (-6 / Q ^ 4) Q := by
    refine ((hasDerivAt_const Q (2 : ℝ)).div (hasDerivAt_pow 3 Q) (pow_ne_zero 3 hQ)).congr_deriv ?_
    field_simp; push_cast; ring
  refine (h2.mul hS).congr_deriv ?_
  rw [cw2]; field_simp; ring

/-- **Lemma 5** of larger_families.rst. The log of the highest density of `w`, `c_w(Q)`, has a second derivative in `Q` of at most
`-1/6 + Q⁴ / 12`. (The page has it for `|Q| ≤ 1/4`; it holds up to 1.) -/
theorem ggamma_top_bend {Q : ℝ} (hQ : Q ≠ 0) (hQ1 : |Q| ≤ 1) :
    HasDerivAt cw (cw1 Q) Q ∧ HasDerivAt cw1 (cw2 Q) Q ∧ cw2 Q ≤ -1 / 6 + Q ^ 4 / 12 := by
  have hk : 0 < 1 / Q ^ 2 := by positivity
  refine ⟨hasDeriv_cw hQ, hasDeriv_cw1 hQ, ?_⟩
  have h1k : 1 ≤ 1 / Q ^ 2 := by
    rw [le_div_iff₀ (by positivity), one_mul, ← sq_abs]; exact pow_le_one₀ (abs_nonneg Q) hQ1
  have a := mul_le_mul_of_nonneg_left (S1_ge hk) (show 0 ≤ 6 / Q ^ 4 by positivity)
  have b := mul_le_mul_of_nonneg_left (S2_ge h1k) (show 0 ≤ 4 / Q ^ 6 by positivity)
  have e : 4 / Q ^ 6 * lowQ (1 / Q ^ 2) + 6 / Q ^ 4 * lowP (1 / Q ^ 2) = 1 / 6 - Q ^ 4 / 12 + 17 / 1050 * Q ^ 8 := by
    simp only [lowQ, lowP]; field_simp; ring
  have c : 0 ≤ 17 / 1050 * Q ^ 8 := by positivity
  have f : cw2 Q = -(6 / Q ^ 4 * S1 (1 / Q ^ 2)) - 4 / Q ^ 6 * S2 (1 / Q ^ 2) := by rw [cw2]; ring
  rw [f]; linarith

end Surpyval.LargerFamiliesStirling

#print axioms Surpyval.LargerFamiliesStirling.log_gamma_rest
#print axioms Surpyval.LargerFamiliesStirling.ggamma_top_bend
