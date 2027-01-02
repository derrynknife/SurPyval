import SurpyvalProofs.WeibullRegressionsBowl

/-!
# How fast Newton's steps end, and how far off the lowest point is, from one look

The last part of Theorem 2 of `docs/proofs/weibull_direct_regressions.rst` (from some step on the whole step is taken, and each distance to
the lowest point is at most a constant times the square of the one before), and steps (2) and (3) of its Theorem 3, for any `Bowl` that is
`Good`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.WeibullRegressions

variable {m : Type*} [Fintype m] [DecidableEq m]

/-! ## Sizes -/

omit [DecidableEq m] in
lemma norm_mulVec_le (A : Matrix m m ℝ) {a : ℝ} (ha : 0 ≤ a) (h : ∀ i j, |A i j| ≤ a) (u : m → ℝ) : ‖A *ᵥ u‖ ≤ Fintype.card m * a * ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  rw [Real.norm_eq_abs, mulVec, dotProduct]
  calc |∑ j, A i j * u j| ≤ ∑ j, |A i j * u j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j : m, a * ‖u‖ := Finset.sum_le_sum fun j _ => by rw [abs_mul]; exact mul_le_mul (h i j) (norm_le_pi_norm u j) (abs_nonneg _) ha
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_assoc]

omit [DecidableEq m] in
lemma abs_dot_le (a b : m → ℝ) : |a ⬝ᵥ b| ≤ Fintype.card m * ‖a‖ * ‖b‖ := by
  rw [dotProduct]
  calc |∑ j, a j * b j| ≤ ∑ j, |a j * b j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j : m, ‖a‖ * ‖b‖ := Finset.sum_le_sum fun j _ => by rw [abs_mul]; exact mul_le_mul (norm_le_pi_norm a j) (norm_le_pi_norm b j) (abs_nonneg _) (norm_nonneg _)
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_assoc]

/-- `√(r' H⁻¹ r)`: `κ(r)` of the page. -/
noncomputable def reach (H : Matrix m m ℝ) (r : m → ℝ) : ℝ := √(r ⬝ᵥ (H⁻¹ *ᵥ r))

/-- `√(h' H h)`: the length `|h|` of the page. -/
noncomputable def len (H : Matrix m m ℝ) (h : m → ℝ) : ℝ := √(h ⬝ᵥ (H *ᵥ h))

lemma reach_nonneg (H : Matrix m m ℝ) (r : m → ℝ) : 0 ≤ reach H r := sqrt_nonneg _

omit [DecidableEq m] in
lemma len_nonneg (H : Matrix m m ℝ) (h : m → ℝ) : 0 ≤ len H h := sqrt_nonneg _

omit [DecidableEq m] in
lemma quad_nonneg {H : Matrix m m ℝ} (hH : H.PosDef) (h : m → ℝ) : 0 ≤ h ⬝ᵥ (H *ᵥ h) := by simpa using hH.posSemidef.dotProduct_mulVec_nonneg h

omit [DecidableEq m] in
lemma len_sq {H : Matrix m m ℝ} (hH : H.PosDef) (h : m → ℝ) : len H h ^ 2 = h ⬝ᵥ (H *ᵥ h) := sq_sqrt (quad_nonneg hH h)

omit [DecidableEq m] in
lemma len_smul (H : Matrix m m ℝ) (h : m → ℝ) {c : ℝ} (hc : 0 ≤ c) : len H (c • h) = c * len H h := by
  rw [len, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc, sqrt_mul (mul_nonneg hc hc), sqrt_mul_self hc, len]

/-- `r'h` is at most `√(r'H⁻¹r) √(h'Hh)`. -/
lemma dot_le_reach {H : Matrix m m ℝ} (hH : H.PosDef) (r h : m → ℝ) : |r ⬝ᵥ h| ≤ reach H r * len H h := by
  have hu : IsUnit H.det := hH.det_pos.ne'.isUnit
  have sym : ∀ a b : m → ℝ, a ⬝ᵥ (H *ᵥ b) = b ⬝ᵥ (H *ᵥ a) := fun a b => by
    have ht : Hᵀ = H := by simpa using hH.isHermitian.eq
    rw [dotProduct_mulVec, ← mulVec_transpose, ht, dotProduct_comm]
  set q := H⁻¹ *ᵥ r with hq
  have hHq : H *ᵥ q = r := by rw [hq, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  have e1 : r ⬝ᵥ q = q ⬝ᵥ (H *ᵥ q) := by rw [hHq, dotProduct_comm]
  have e2 : r ⬝ᵥ h = q ⬝ᵥ (H *ᵥ h) := by rw [sym, hHq, dotProduct_comm]
  have hq2 : ∀ t : ℝ, 0 ≤ (r ⬝ᵥ q) * (t * t) + 2 * (r ⬝ᵥ h) * t + h ⬝ᵥ (H *ᵥ h) := fun t => by
    have := quad_nonneg hH (t • q + h)
    simp only [mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul] at this
    rw [sym h q, ← e1, ← e2] at this
    linarith
  have disc := discrim_le_zero hq2
  have a0 : 0 ≤ r ⬝ᵥ q := e1 ▸ quad_nonneg hH q
  rw [reach, len, ← sqrt_mul a0]
  refine abs_le_sqrt ?_
  rw [discrim] at disc; linarith

namespace Bowl

variable {B : Bowl m} {θ θ' h : m → ℝ}

/-! ## The end of the steps -/

omit [DecidableEq m] in
/-- Near a place the second slopes change no faster than the place does. -/
lemma Good.near (hB : B.Good) (hθ : θ ∈ B.Dom) :
    ∃ L > 0, ∃ r > 0, ∀ x ∈ Metric.ball θ r, x ∈ B.Dom ∧ ∀ y ∈ Metric.ball θ r, ∀ u, ‖(B.hess x - B.hess y) *ᵥ u‖ ≤ L * ‖x - y‖ * ‖u‖ := by
  obtain ⟨K, t, ht, hL⟩ := (hB.smooth θ hθ).exists_lipschitzOnWith
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.1 (Filter.inter_mem ht (B.isOpen_dom.mem_nhds hθ))
  refine ⟨Fintype.card m * K + 1, by positivity, r, hr, fun x hx => ⟨(hball hx).2, fun y hy u => ?_⟩⟩
  have a := hL.dist_le_mul x (hball hx).1 y (hball hy).1
  rw [dist_eq_norm, dist_eq_norm] at a
  have b := norm_mulVec_le (B.hess x - B.hess y) (a := K * ‖x - y‖) (by positivity) (fun i j => ?_) u
  · refine b.trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg u))
    nlinarith [norm_nonneg (x - y)]
  · have c := (norm_le_pi_norm (((fun i j => B.hess x i j) : m → m → ℝ) - fun i j => B.hess y i j) i).trans a
    exact (norm_le_pi_norm ((((fun i j => B.hess x i j) : m → m → ℝ) - fun i j => B.hess y i j) i) j).trans c

omit [DecidableEq m] in
/-- The slope there is that of its tangent, but for a square. -/
lemma Good.taylor (hB : B.Good) {L r : ℝ} (hL : 0 < L)
    (hn : ∀ x ∈ Metric.ball θ r, x ∈ B.Dom ∧ ∀ y ∈ Metric.ball θ r, ∀ u, ‖(B.hess x - B.hess y) *ᵥ u‖ ≤ L * ‖x - y‖ * ‖u‖)
    {x y : m → ℝ} (hx : x ∈ Metric.ball θ r) (hy : y ∈ Metric.ball θ r) : ‖B.grad y - B.grad x - B.hess x *ᵥ (y - x)‖ ≤ L * ‖y - x‖ ^ 2 := by
  have sub : segment ℝ x y ⊆ Metric.ball θ r := (convex_ball θ r).segment_subset hx hy
  have key := Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le (𝕜 := ℝ) (s := segment ℝ x y) (C := L * ‖y - x‖) (x := x) (y := y)
    (f := fun z => B.grad z - B.hess x *ᵥ z)
    (f' := fun z => LinearMap.toContinuousLinearMap (B.hess z).mulVecLin - LinearMap.toContinuousLinearMap (B.hess x).mulVecLin)
    (fun z hz => ((hB.dg z (hn z (sub hz)).1).sub (LinearMap.toContinuousLinearMap (B.hess x).mulVecLin).hasFDerivAt).hasFDerivWithinAt)
    (fun z hz => ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun u => by
      have a := (hn z (sub hz)).2 x hx u
      rw [sub_mulVec] at a
      refine a.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ hL.le) (norm_nonneg u))
      exact norm_sub_le_of_mem_segment hz)
    (convex_segment x y) (left_mem_segment ℝ x y) (right_mem_segment ℝ x y)
  have e : B.grad y - B.grad x - B.hess x *ᵥ (y - x) = B.grad y - B.hess x *ᵥ y - (B.grad x - B.hess x *ᵥ x) := by rw [mulVec_sub]; module
  rw [e]; refine key.trans (le_of_eq (by ring))

/-- Near the lowest point the whole step is taken, and it squares the distance but for a constant. -/
theorem Good.newton_squares (hB : B.Good) {θs : m → ℝ} (hs : B.Lowest θs) :
    ∃ C, ∀ᶠ x in 𝓝 θs, B.taken x = 1 ∧ ‖B.newton x - θs‖ ≤ C * ‖x - θs‖ ^ 2 := by
  classical
  obtain ⟨L, hL, r, hr, hn⟩ := hB.near hs.1
  set c : ℝ := (Fintype.card m : ℝ)
  have c0 : 0 ≤ c := Nat.cast_nonneg _
  -- a bound of the inverse
  obtain ⟨K, hK, hinv⟩ : ∃ K > 0, ∀ᶠ x in 𝓝 θs, ∀ i j, |(B.hess x)⁻¹ i j| ≤ K := by
    have ci := hB.continuousAt_inv hs.1
    let K := ∑ i, ∑ j, |(B.hess θs)⁻¹ i j| + 1
    have K0 : 0 < K := by positivity
    refine ⟨K, K0, eventually_all.2 fun i => eventually_all.2 fun j => ?_⟩
    have a : ContinuousAt (fun x => |(B.hess x)⁻¹ i j|) θs :=
      (ContinuousAt.comp (f := fun x => (B.hess x)⁻¹) (g := fun A : Matrix m m ℝ => A i j) (continuous_apply_apply i j).continuousAt ci).abs
    suffices hlt : |(B.hess θs)⁻¹ i j| < K from (a.eventually (gt_mem_nhds hlt)).mono fun x hx => le_of_lt hx
    have h1 : |(B.hess θs)⁻¹ i j| ≤ ∑ j, |(B.hess θs)⁻¹ i j| := Finset.single_le_sum (f := fun j => |(B.hess θs)⁻¹ i j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j)
    have h2 : ∑ j, |(B.hess θs)⁻¹ i j| ≤ ∑ i, ∑ j, |(B.hess θs)⁻¹ i j| :=
      Finset.single_le_sum (f := fun i => ∑ j, |(B.hess θs)⁻¹ i j|) (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ i)
    linarith
  -- the step is short near the lowest point
  have d0 : B.dir θs = 0 := by rw [dir, hB.flat hs]; simp
  have cd := (hB.continuousAt_dir hs.1).norm
  have small : ∀ e > 0, ∀ᶠ x in 𝓝 θs, ‖B.dir x‖ < e := fun e he => cd.eventually (gt_mem_nhds (by simpa [d0] using he))
  refine ⟨c * K * L, ?_⟩
  filter_upwards [hinv, small (r / 2) (half_pos hr), small (1 / (10 * (c * L * K + 1))) (by positivity), Metric.ball_mem_nhds θs (half_pos hr)] with x hi hs1 hs2 hx
  have hx' : x ∈ Metric.ball θs r := Metric.ball_subset_ball (by linarith) hx
  have hxD := (hn x hx').1
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, x + t • B.dir x ∈ Metric.ball θs r := fun t ht => by
    rw [Metric.mem_ball, dist_eq_norm] at *
    calc ‖x + t • B.dir x - θs‖ = ‖(x - θs) + t • B.dir x‖ := by congr 1; module
      _ ≤ ‖x - θs‖ + ‖t • B.dir x‖ := norm_add_le _ _
      _ ≤ ‖x - θs‖ + ‖B.dir x‖ := by
        rw [norm_smul, Real.norm_of_nonneg ht.1]; have := mul_le_of_le_one_left (norm_nonneg (B.dir x)) ht.2; linarith
      _ < r := by linarith
  -- the slope on the way
  have way : ∀ t ∈ Icc (0 : ℝ) 1, B.grad (x + t • B.dir x) ⬝ᵥ B.dir x ≤ -((1 - t) * B.dec2 x) + c * L * ‖B.dir x‖ ^ 3 := fun t ht => by
    have T := hB.taylor hL hn hx' (mem t ht)
    rw [add_sub_cancel_left, mulVec_smul, hB.hess_dir hxD, norm_smul, Real.norm_of_nonneg ht.1] at T
    set R := B.grad (x + t • B.dir x) - B.grad x - t • -B.grad x with hR
    have e : B.grad (x + t • B.dir x) = R + (1 - t) • B.grad x := by rw [hR]; module
    have n0 := norm_nonneg (B.dir x)
    have a := (le_abs_self _).trans (abs_dot_le R (B.dir x))
    have b : ‖R‖ ≤ L * ‖B.dir x‖ ^ 2 := T.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (mul_nonneg ht.1 n0) (mul_le_of_le_one_left n0 ht.2) 2) hL.le)
    rw [e, add_dotProduct, smul_dotProduct, B.dec2_eq, smul_eq_mul]
    have : c * ‖R‖ * ‖B.dir x‖ ≤ c * (L * ‖B.dir x‖ ^ 2) * ‖B.dir x‖ := by gcongr
    calc _ ≤ c * (L * ‖B.dir x‖ ^ 2) * ‖B.dir x‖ + (1 - t) * -B.dec2 x := by linarith
      _ = _ := by ring
  -- its length is that of `λ`
  have hlen : ‖B.dir x‖ ^ 2 ≤ K * B.dec2 x := by
    have l2 : B.dir x ⬝ᵥ (B.hess x *ᵥ B.dir x) = B.dec2 x := by rw [hB.hess_dir hxD, dotProduct_neg, dotProduct_comm, B.dec2_eq, neg_neg]
    have d2 := hB.dec2_nonneg hxD
    have n : ‖B.dir x‖ ≤ √(K * B.dec2 x) := by
      refine (pi_norm_le_iff_of_nonneg (sqrt_nonneg _)).2 fun i => ?_
      have a := dot_le_reach (hB.pos x hxD) (Pi.single i 1) (B.dir x)
      rw [single_dotProduct, one_mul, reach, len, l2, single_dotProduct, one_mul, mulVec_single_one, col_apply] at a
      rw [Real.norm_eq_abs, sqrt_mul hK.le]
      exact a.trans (mul_le_mul_of_nonneg_right (sqrt_le_sqrt ((le_abs_self _).trans (hi i i))) (sqrt_nonneg _))
    calc _ ≤ √(K * B.dec2 x) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) n 2
      _ = _ := sq_sqrt (mul_nonneg hK.le d2)
  have cube : c * L * ‖B.dir x‖ ^ 3 ≤ B.dec2 x / 10 := by
    have d2 := hB.dec2_nonneg hxD
    have a : ‖B.dir x‖ * (10 * (c * L * K + 1)) ≤ 1 := by rw [← le_div_iff₀ (by positivity)]; exact hs2.le
    have n0 := norm_nonneg (B.dir x)
    calc c * L * ‖B.dir x‖ ^ 3 = c * L * ‖B.dir x‖ * ‖B.dir x‖ ^ 2 := by ring
      _ ≤ c * L * ‖B.dir x‖ * (K * B.dec2 x) := by gcongr
      _ = ‖B.dir x‖ * (10 * (c * L * K)) * B.dec2 x / 10 := by ring
      _ ≤ 1 * B.dec2 x / 10 := by gcongr; nlinarith
      _ = _ := by ring
  -- so the whole step is enough
  have one : B.dir x = (1 : ℝ) • B.dir x := (one_smul _ _).symm
  have hy : x + B.dir x ∈ B.Dom := by rw [one]; exact (hn _ (mem 1 ⟨zero_le_one, le_rfl⟩)).1
  have hmid : x + (1 / 2 : ℝ) • B.dir x ∈ B.Dom := (hn _ (mem (1 / 2) ⟨by norm_num, by norm_num⟩)).1
  have enough : B.Enough x 1 := by
    have t1 := hB.above_tangent' hmid hxD
    have t2 := hB.above_tangent' hy hmid
    have e1 : x - (x + (1 / 2 : ℝ) • B.dir x) = -(1 / 2 : ℝ) • B.dir x := by module
    have e2 : x + (1 / 2 : ℝ) • B.dir x - (x + B.dir x) = -(1 / 2 : ℝ) • B.dir x := by module
    rw [e1, dotProduct_smul, smul_eq_mul] at t1
    rw [e2, dotProduct_smul, smul_eq_mul] at t2
    have w1 := way (1 / 2) ⟨by norm_num, by norm_num⟩
    have w2 := way 1 ⟨by norm_num, by norm_num⟩
    rw [one_smul] at w2
    have d2 := hB.dec2_nonneg hxD
    unfold Enough; rw [one_smul]; linarith
  have first : B.firstLen x = 1 := ite_eq_right (not_le.2 hy)
  have hh : B.halvings x = 0 := by
    have hex := hB.bowl_halving_ends hxD
    rw [halvings, dite_eq_left hex]
    exact (Nat.find_eq_zero hex).2 (by rw [pow_zero, div_one, first]; exact enough)
  have tk : B.taken x = 1 := by rw [taken, first, hh]; norm_num
  refine ⟨tk, ?_⟩
  have T := hB.taylor hL hn hx' (Metric.mem_ball_self hr)
  rw [hB.flat hs, zero_sub] at T
  have e : B.newton x - θs = (B.hess x)⁻¹ *ᵥ (-B.grad x - B.hess x *ᵥ (θs - x)) := by
    rw [newton, tk, one_smul, dir, mulVec_sub, mulVec_mulVec, nonsing_inv_mul _ (hB.isUnit hxD), one_mulVec, mulVec_neg]; module
  rw [e, norm_sub_rev x θs]
  calc _ ≤ c * K * ‖-B.grad x - B.hess x *ᵥ (θs - x)‖ := norm_mulVec_le _ hK.le hi _
    _ ≤ c * K * (L * ‖θs - x‖ ^ 2) := mul_le_mul_of_nonneg_left T (by positivity)
    _ = _ := by ring

/-! ## From one look -/

/-- `u + (1 - u) log(1 - u)`. -/
noncomputable def offBy (u : ℝ) : ℝ := u + (1 - u) * log (1 - u)

/-- What step (1) of Theorem 3 says: in a move of the length 1 or less than `T`, `b` stays above 0, and the second slope stays above
`e^(-Λ t)` times that of `Hb` at `θ`. -/
def Slow (B : Bowl m) (θ : m → ℝ) (Hb : Matrix m m ℝ) (Λ T : ℝ) : Prop :=
  ∀ h, h ⬝ᵥ (Hb *ᵥ h) = 1 → ∀ t, 0 ≤ t → t ≤ T → θ + t • h ∈ B.Dom ∧ exp (-(Λ * t)) ≤ h ⬝ᵥ (B.hess (θ + t • h) *ᵥ h)

/-- **Theorem 3**, steps (2) and (3). -/
theorem Good.look (hB : B.Good) (hθ : θ ∈ B.Dom) {Hb : Matrix m m ℝ} (hH : Hb.PosDef) {Λ : ℝ} (hΛ : 0 < Λ) (hu : reach Hb (B.grad θ) * Λ ≤ 1 / 2)
    (hS : B.Slow θ Hb Λ (-log (1 - reach Hb (B.grad θ) * Λ) / Λ)) :
    ∃ θs, B.Lowest θs ∧ (∀ θ', B.Lowest θ' → θ' = θs) ∧ B.G θ - B.G θs ≤ offBy (reach Hb (B.grad θ) * Λ) / Λ ^ 2 ∧
      len Hb (θs - θ) ≤ -log (1 - reach Hb (B.grad θ) * Λ) / Λ := by
  set l := reach Hb (B.grad θ) with hl
  set u := l * Λ with hud
  have l0 : 0 ≤ l := reach_nonneg _ _
  have u0 : 0 ≤ u := mul_nonneg l0 hΛ.le
  have u1 : 0 < 1 - u := by linarith
  set T := -log (1 - u) / Λ with hT
  have MT : Λ * T = -log (1 - u) := by rw [hT]; field_simp
  have T0 : 0 ≤ T := div_nonneg (neg_nonneg.2 (log_nonpos u1.le (by linarith))) hΛ.le
  have eT : exp (-(Λ * T)) = 1 - u := by rw [MT, neg_neg, exp_log u1]
  -- along a direction of the length 1
  have grows : ∀ h, h ⬝ᵥ (Hb *ᵥ h) = 1 → ∀ t ∈ Icc 0 T, -l + (1 - exp (-(Λ * t))) / Λ ≤ B.grad (θ + t • h) ⬝ᵥ h ∧
      B.G θ - l * t + (exp (-(Λ * t)) - 1 + Λ * t) / Λ ^ 2 ≤ B.G (θ + t • h) := fun h h1 => by
    have s := hS h h1
    have d1 : ∀ t ∈ Icc (0 : ℝ) T, HasDerivAt (fun t : ℝ => B.grad (θ + t • h) ⬝ᵥ h - (1 - exp (-(Λ * t))) / Λ) (h ⬝ᵥ (B.hess (θ + t • h) *ᵥ h) - exp (-(Λ * t))) t := fun t ht => by
      have b : HasDerivAt (fun t : ℝ => (1 - exp (-(Λ * t))) / Λ) (exp (-(Λ * t))) t := by
        refine (((((hasDerivAt_id t).const_mul Λ).neg.exp).const_sub 1).div_const Λ).congr_deriv ?_
        simp only [id, mul_one, Pi.neg_apply]; field_simp
      exact (hB.line2 (s t ht.1 ht.2).1).sub b
    have m1 : MonotoneOn (fun t : ℝ => B.grad (θ + t • h) ⬝ᵥ h - (1 - exp (-(Λ * t))) / Λ) (Icc 0 T) :=
      monotoneOn_of_deriv_nonneg (convex_Icc 0 T) (fun t ht => (d1 t ht).continuousAt.continuousWithinAt) (fun t ht => (d1 t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
        have ht := interior_subset ht
        rw [(d1 t ht).deriv]; linarith [(s t ht.1 ht.2).2]
    have s0 : -l ≤ B.grad θ ⬝ᵥ h := by
      have := dot_le_reach hH (B.grad θ) h
      rw [len, h1, sqrt_one, mul_one] at this
      exact (abs_le.1 this).1
    have low : ∀ t ∈ Icc (0 : ℝ) T, -l + (1 - exp (-(Λ * t))) / Λ ≤ B.grad (θ + t • h) ⬝ᵥ h := fun t ht => by
      have := m1 (left_mem_Icc.2 T0) ht ht.1
      simp only [zero_smul, add_zero, mul_zero, neg_zero, exp_zero, sub_self, zero_div, sub_zero] at this
      linarith
    have d2 : ∀ t ∈ Icc (0 : ℝ) T, HasDerivAt (fun t : ℝ => B.G (θ + t • h) + l * t - (exp (-(Λ * t)) - 1 + Λ * t) / Λ ^ 2)
        (B.grad (θ + t • h) ⬝ᵥ h + l - (1 - exp (-(Λ * t))) / Λ) t := fun t ht => by
      have b : HasDerivAt (fun t : ℝ => (exp (-(Λ * t)) - 1 + Λ * t) / Λ ^ 2) ((1 - exp (-(Λ * t))) / Λ) t := by
        refine (((((hasDerivAt_id t).const_mul Λ).neg.exp).sub_const 1).add ((hasDerivAt_id t).const_mul Λ)).div_const (Λ ^ 2) |>.congr_deriv ?_
        simp only [id, mul_one, Pi.neg_apply]; field_simp; ring
      have c : HasDerivAt (fun t : ℝ => l * t) l t := by simpa using (hasDerivAt_id t).const_mul l
      exact ((hB.line (s t ht.1 ht.2).1).add c).sub b
    have m2 : MonotoneOn (fun t : ℝ => B.G (θ + t • h) + l * t - (exp (-(Λ * t)) - 1 + Λ * t) / Λ ^ 2) (Icc 0 T) :=
      monotoneOn_of_deriv_nonneg (convex_Icc 0 T) (fun t ht => (d2 t ht).continuousAt.continuousWithinAt) (fun t ht => (d2 t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
        have ht := interior_subset ht
        rw [(d2 t ht).deriv]; linarith [low t ht]
    refine fun t ht => ⟨low t ht, ?_⟩
    have := m2 (left_mem_Icc.2 T0) ht ht.1
    simp only [zero_smul, add_zero, mul_zero, neg_zero, exp_zero, sub_self, zero_div, sub_zero] at this
    linarith
  -- a move and its direction
  have unit : ∀ h, 0 < len Hb h → ((len Hb h)⁻¹ • h) ⬝ᵥ (Hb *ᵥ ((len Hb h)⁻¹ • h)) = 1 := fun h hp => by
    rw [← len_sq hH, len_smul _ _ (inv_nonneg.2 hp.le), inv_mul_cancel₀ hp.ne', one_pow]
  have zero : ∀ h, len Hb h = 0 → h = 0 := fun h h0 => by
    by_contra hne
    have : 0 < h ⬝ᵥ (Hb *ᵥ h) := by simpa using hH.dotProduct_mulVec_pos hne
    rw [← len_sq hH, h0] at this; simp at this
  let K : Set (m → ℝ) := {h | len Hb h ≤ T}
  have ball : ∀ h ∈ K, θ + h ∈ B.Dom := fun h hh => by
    rcases (len_nonneg Hb h).eq_or_lt with h0 | hp
    · rw [zero h h0.symm, add_zero]; exact hθ
    · have := (hS _ (unit h hp) (len Hb h) hp.le hh).1
      rwa [smul_smul, mul_inv_cancel₀ hp.ne', one_smul] at this
  have cont : Continuous (len Hb) := by
    unfold len; exact continuous_sqrt.comp (by unfold dotProduct mulVec dotProduct; fun_prop)
  have hK : IsCompact K := by
    refine (isCompact_univ_pi fun i : m => isCompact_Icc (a := -(reach Hb (Pi.single i 1) * T)) (b := reach Hb (Pi.single i 1) * T)).of_isClosed_subset (isClosed_le cont continuous_const) fun h hh i _ => ?_
    have := (dot_le_reach hH (Pi.single i 1) h).trans (mul_le_mul_of_nonneg_left hh (reach_nonneg _ _))
    rw [single_dotProduct, one_mul] at this
    exact abs_le.1 this
  have hc : ContinuousOn (fun h => B.G (θ + h)) K := fun h hh =>
    (ContinuousAt.comp (g := B.G) (f := fun h => θ + h) (hB.continuousAt (ball h hh)) (by fun_prop)).continuousWithinAt
  have l00 : len Hb (0 : m → ℝ) = 0 := by simp [len]
  obtain ⟨h1, hh1, hmin⟩ := hK.exists_isMinOn ⟨0, show len Hb 0 ≤ T by rw [l00]; exact T0⟩ hc
  have low : B.Lowest (θ + h1) := by
    refine ⟨ball h1 hh1, fun y hy => ?_⟩
    set h := y - θ with hh
    have ey : y = θ + h := by rw [hh]; module
    rcases le_or_gt (len Hb h) T with hin | hout
    · rw [ey]; exact hmin hin
    -- beyond the ball: the slope at its edge points up
    have L0 : 0 < len Hb h := T0.trans_lt hout
    set e := (len Hb h)⁻¹ • h with he
    have e1 := unit h L0
    have hle : len Hb (T • e) = T := by
      have : len Hb e = 1 := by rw [len, e1, sqrt_one]
      rw [len_smul _ _ T0, this, mul_one]
    refine (hmin (show T • e ∈ K from hle.le)).trans ?_
    have hd := (hS e e1 T T0 le_rfl).1
    have t1 := hB.above_tangent' hd hy
    have up : 0 ≤ B.grad (θ + T • e) ⬝ᵥ e := by
      have g := (grows e e1 T (right_mem_Icc.2 T0)).1
      rw [eT] at g
      have e0 : -l + (1 - (1 - u)) / Λ = 0 := by rw [hud]; field_simp; ring
      linarith
    have ed : y - (θ + T • e) = (len Hb h - T) • e := by
      have : len Hb h • e = h := by rw [he, smul_smul, mul_inv_cancel₀ L0.ne', one_smul]
      rw [sub_smul, this, hh]; module
    rw [ed, dotProduct_smul, smul_eq_mul] at t1
    have := mul_nonneg (sub_nonneg.2 hout.le) up
    show B.G (θ + T • e) ≤ B.G y
    linarith
  refine ⟨θ + h1, low, fun θ' h' => hB.lowest_unique h' low, ?_, by rw [add_sub_cancel_left]; exact hh1⟩
  -- how much lower
  have tan : ∀ t, (1 - u) * (1 - Λ * t - log (1 - u)) ≤ exp (-(Λ * t)) := fun t => by
    have a := add_one_le_exp (-(Λ * t) - log (1 - u))
    rw [exp_sub, exp_log u1, le_div_iff₀ u1] at a; linarith
  have key : ∀ t, -offBy u / Λ ^ 2 ≤ -(l * t) + (exp (-(Λ * t)) - 1 + Λ * t) / Λ ^ 2 := fun t => by
    have e2 : -(l * t) = -(u * (Λ * t)) / Λ ^ 2 := by rw [hud]; field_simp
    rw [e2, ← add_div]
    refine div_le_div_of_nonneg_right ?_ (sq_nonneg Λ)
    rw [offBy]; nlinarith [tan t]
  rcases (len_nonneg Hb h1).eq_or_lt with h0 | hp
  · have k := key 0
    rw [zero h1 h0.symm, add_zero, sub_self]
    simp only [mul_zero, neg_zero, exp_zero, sub_self, add_zero, zero_div] at k
    rw [neg_div] at k; linarith
  · have g := (grows _ (unit h1 hp) (len Hb h1) ⟨hp.le, hh1⟩).2
    rw [smul_smul, mul_inv_cancel₀ hp.ne', one_smul] at g
    have k := key (len Hb h1)
    rw [neg_div] at k; linarith

/-- The number of Theorem 3 as a series: `λ̄² (1/2 + u/6 + u²/12 + ...)`, the coefficient of `u^k` being `1 / ((k + 1) (k + 2))`. -/
theorem offBy_series {l Λ : ℝ} (hΛ : 0 < Λ) (h0 : 0 ≤ l) (h1 : l * Λ < 1) :
    HasSum (fun k : ℕ => l ^ 2 * ((l * Λ) ^ k / ((k + 1) * (k + 2)))) (offBy (l * Λ) / Λ ^ 2) := by
  set u := l * Λ with hu
  have u0 : 0 ≤ u := mul_nonneg h0 hΛ.le
  have ab : |u| < 1 := by rwa [abs_of_nonneg u0]
  -- `-log(1 - u) = Σ u^(k+1)/(k+1)`
  have s := hasSum_pow_div_log_of_abs_lt_one ab
  -- `-log(1 - u) - u = Σ u^(k+2)/(k+2)`
  have s1 : HasSum (fun k : ℕ => u ^ (k + 2) / ((k : ℝ) + 2)) (-log (1 - u) - u) := by
    have := (hasSum_nat_add_iff' 1).2 s
    simp only [Finset.range_one, Finset.sum_singleton, zero_add, pow_one, Nat.cast_zero, div_one] at this
    refine this.congr_fun fun k => ?_
    push_cast; ring
  have s2 := s.mul_left u
  have s3 := s2.sub s1
  have e : u * -log (1 - u) - (-log (1 - u) - u) = offBy u := by rw [offBy]; ring
  rw [e] at s3
  refine (s3.div_const (Λ ^ 2)).congr_fun fun k => ?_
  have hk : ((k : ℝ) + 1) ≠ 0 := by positivity
  have hk2 : ((k : ℝ) + 2) ≠ 0 := by positivity
  have hu2 : l ^ 2 = u ^ 2 / Λ ^ 2 := by rw [hu]; field_simp
  rw [hu2]; field_simp; ring

end Bowl

end Surpyval.WeibullRegressions

#print axioms Surpyval.WeibullRegressions.Bowl.Good.newton_squares
#print axioms Surpyval.WeibullRegressions.Bowl.Good.look
#print axioms Surpyval.WeibullRegressions.Bowl.offBy_series
