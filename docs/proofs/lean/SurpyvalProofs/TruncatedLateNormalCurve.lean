import SurpyvalProofs.NormalHazard

/-!
# The hazard of the normal law beside the curves that touch it

Steps 1 and 2 of the proof of Theorem 8a of `docs/proofs/truncated.rst`. With the hazard `α = hazN` and the names of the page: `g = α - v`, `M = 1 / g`, `N = M' = M² - v M - 1`, `e = M² (1 - N) / (1 + N)`, `K = M (1 + N)` and `x = v + M`.

* Step 1 (`curve_sizes`): `0 < N < 1`, `N² < e < N < 2 e`, `e < 1`. The page takes them from series far out up to the sixth power, worked out by a program for symbols. Here only the limits of `N` and `e` are needed, both 1: each inequality, once broken, would stay broken, and cannot in the limit.
* Step 2 (`curve_between`): `0 < D < τ² / M` at every other `v`, for `D = K - K₀ + e₀ τ - 2 τ N + τ² N / M`, `τ = x - x₀`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedLateNormalCurve

noncomputable def M (v : ℝ) : ℝ := 1 / (hazN v - v)
noncomputable def N (v : ℝ) : ℝ := M v ^ 2 - v * M v - 1
noncomputable def e (v : ℝ) : ℝ := M v ^ 2 * (1 - N v) / (1 + N v)
noncomputable def K (v : ℝ) : ℝ := M v * (1 + N v)
noncomputable def X (v : ℝ) : ℝ := v + M v

variable {v : ℝ}

lemma M_pos (v : ℝ) : 0 < M v := one_div_pos.2 (sub_pos.2 (lt_hazN v))

/-- `N` in the slope of the hazard, and `1 - N` in its bend. -/
lemma N_pos (v : ℝ) : 0 < N v := by
  have hg := sub_pos.2 (lt_hazN v)
  have h := (hazN_slope v).2
  have : N v = (1 - hazN v * (hazN v - v)) / (hazN v - v) ^ 2 := by unfold N M; field_simp; ring
  rw [this]; exact div_pos (by linarith) (by positivity)

lemma N_lt (v : ℝ) : N v < 1 := by
  have hg := sub_pos.2 (lt_hazN v)
  have h := hazN_bend v
  have h := pos_of_mul_pos_right h (hazN_pos v).le
  have : 1 - N v = ((hazN v - v) ^ 2 + hazN v * (hazN v - v) - 1) / (hazN v - v) ^ 2 := by unfold N M; field_simp; ring
  have := div_pos h (pow_pos hg 2)
  linarith

lemma e_pos (v : ℝ) : 0 < e v := div_pos (mul_pos (pow_pos (M_pos v) 2) (by linarith [N_lt v])) (by linarith [N_pos v])

lemma e_eq (v : ℝ) : e v * (1 + N v) = M v ^ 2 * (1 - N v) := by rw [e, div_mul_cancel₀ _ (by linarith [N_pos v])]

lemma v_eq (v : ℝ) : v * M v = M v ^ 2 - 1 - N v := by unfold N; ring

/-! ## Slopes -/

lemma hasDeriv_M (v : ℝ) : HasDerivAt M (N v) v := by
  have hg := (sub_pos.2 (lt_hazN v)).ne'
  refine ((hasDerivAt_const v (1 : ℝ)).div ((hasDeriv_hazN v).sub (hasDerivAt_id v)) hg).congr_deriv ?_
  unfold N M; simp only [Pi.sub_apply, id]; field_simp; ring

lemma hasDeriv_N (v : ℝ) : HasDerivAt N ((1 + N v) * (N v - e v) / M v) v := by
  have hM := (M_pos v).ne'
  refine ((((hasDeriv_M v).pow 2).sub ((hasDerivAt_id v).mul (hasDeriv_M v))).sub_const 1).congr_deriv ?_
  rw [eq_div_iff hM]
  simp only [id]; push_cast
  linear_combination -N v * v_eq v + e_eq v

lemma hasDeriv_e (v : ℝ) : HasDerivAt e (2 * e v * (e v - N v ^ 2) / (M v * (1 - N v))) v := by
  have hM := (M_pos v).ne'
  have h1 : 1 + N v ≠ 0 := by linarith [N_pos v]
  have h2 : 1 - N v ≠ 0 := by linarith [N_lt v]
  refine ((((hasDeriv_M v).pow 2).mul ((hasDeriv_N v).const_sub 1)).div ((hasDeriv_N v).const_add 1) h1).congr_deriv ?_
  have he : e v = M v ^ 2 * (1 - N v) / (1 + N v) := rfl
  simp only [Pi.pow_apply, Pi.mul_apply]
  push_cast
  rw [he]; field_simp; ring

lemma hasDeriv_K (v : ℝ) : HasDerivAt K ((1 + N v) * (2 * N v - e v)) v := by
  have hM := (M_pos v).ne'
  refine ((hasDeriv_M v).mul ((hasDeriv_N v).const_add 1)).congr_deriv ?_
  field_simp; ring

lemma hasDeriv_X (v : ℝ) : HasDerivAt X (1 + N v) v := (hasDerivAt_id v).add (hasDeriv_M v)

lemma X_mono : StrictMono X := strictMono_of_deriv_pos fun v => by rw [(hasDeriv_X v).deriv]; linarith [N_pos v]

/-! ## Far out -/

/-- More terms of the area far out. -/
lemma tailN_series {z : ℝ} (hz : 0 < z) : bell z * (1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7) < tailN z ∧
    tailN z < bell z * (1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7 + 105 / z ^ 9) := by
  have e1 : ∀ z : ℝ, 1 / z ^ 1 = 1 / z := fun z => by rw [pow_one]
  have l1 := inv_far 1 one_ne_zero
  have l3 := inv_far 3 three_ne_zero
  have l5 := (inv_far 5 (by norm_num)).const_mul 3
  have l7 := (inv_far 7 (by norm_num)).const_mul 15
  have l9 := (inv_far 9 (by norm_num)).const_mul 105
  constructor
  · have := pos_of_falls (F := fun z => tailN z - bell z * (1 / z ^ 1 - 1 / z ^ 3 + 3 * (1 / z ^ 5) - 15 * (1 / z ^ 7)))
      (F' := fun z => -(105 * bell z / z ^ 8)) (a := 0) (fun x hx => by
        have h := (hasDeriv_tailN x).sub ((hasDeriv_bell x).mul ((((hasDeriv_invPow 1 hx).sub (hasDeriv_invPow 3 hx)).add ((hasDeriv_invPow 5 hx).const_mul 3)).sub ((hasDeriv_invPow 7 hx).const_mul 15)))
        refine h.congr_deriv ?_
        have := (show 0 < x from hx).ne'
        simp only [Pi.sub_apply, Pi.add_apply]; push_cast; field_simp; ring)
      (fun x hx => by have := bell_pos x; have : 0 < x := hx; have : 0 < 105 * bell x / x ^ 8 := by positivity
                      linarith)
      (by
        have t := bell_over (f := fun z => 1 / z ^ 1 - 1 / z ^ 3 + 3 * (1 / z ^ 5) - 15 * (1 / z ^ 7)) (by
          simpa only [sub_zero, mul_zero, add_zero] using ((l1.sub l3).add l5).sub l7)
        simpa only [sub_zero] using tailN_atTop.sub t) z hz
    rw [e1, show 3 * (1 / z ^ 5) = 3 / z ^ 5 by ring, show 15 * (1 / z ^ 7) = 15 / z ^ 7 by ring] at this; linarith
  · have := pos_of_falls (F := fun z => bell z * (1 / z ^ 1 - 1 / z ^ 3 + 3 * (1 / z ^ 5) - 15 * (1 / z ^ 7) + 105 * (1 / z ^ 9)) - tailN z)
      (F' := fun z => -(945 * bell z / z ^ 10)) (a := 0) (fun x hx => by
        have h := ((hasDeriv_bell x).mul (((((hasDeriv_invPow 1 hx).sub (hasDeriv_invPow 3 hx)).add ((hasDeriv_invPow 5 hx).const_mul 3)).sub ((hasDeriv_invPow 7 hx).const_mul 15)).add ((hasDeriv_invPow 9 hx).const_mul 105))).sub (hasDeriv_tailN x)
        refine h.congr_deriv ?_
        have := (show 0 < x from hx).ne'
        simp only [Pi.sub_apply, Pi.add_apply]; push_cast; field_simp; ring)
      (fun x hx => by have := bell_pos x; have : 0 < x := hx; have : 0 < 945 * bell x / x ^ 10 := by positivity
                      linarith)
      (by
        have t := bell_over (f := fun z => 1 / z ^ 1 - 1 / z ^ 3 + 3 * (1 / z ^ 5) - 15 * (1 / z ^ 7) + 105 * (1 / z ^ 9)) (by
          simpa only [sub_zero, mul_zero, add_zero] using (((l1.sub l3).add l5).sub l7).add l9)
        simpa only [sub_zero] using t.sub tailN_atTop) z hz
    rw [e1, show 3 * (1 / z ^ 5) = 3 / z ^ 5 by ring, show 15 * (1 / z ^ 7) = 15 / z ^ 7 by ring, show 105 * (1 / z ^ 9) = 105 / z ^ 9 by ring] at this; linarith

/-- `ω` is `z² (1 - z m)`, `m` the area over the density, and `ρ` what is left of the series, small. -/
noncomputable def om (z : ℝ) : ℝ := z ^ 2 * (1 - z * (tailN z / bell z))
noncomputable def rr (z : ℝ) : ℝ := (1 - 3 / z ^ 2 + 15 / z ^ 4 - om z) * z ^ 4 / 105

lemma om_eq {z : ℝ} (hz : 0 < z) : om z = 1 - 3 * (1 / z ^ 2) + 15 * (1 / z ^ 2) ^ 2 - 105 * (1 / z ^ 2) ^ 2 * rr z := by
  have := hz.ne'
  unfold rr; field_simp; ring

lemma rr_bound {z : ℝ} (hz : 0 < z) : 0 ≤ rr z ∧ rr z ≤ 1 / z ^ 2 := by
  obtain ⟨h1, h2⟩ := tailN_series hz
  have hb := bell_pos z
  have k1 : 1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7 < tailN z / bell z := by rw [lt_div_iff₀ hb]; linarith
  have k2 : tailN z / bell z < 1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7 + 105 / z ^ 9 := by rw [div_lt_iff₀ hb]; linarith
  set m := tailN z / bell z with hm
  have e0 : rr z = (m - (1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7) ) * z ^ 7 / 105 + (1 - 3 / z ^ 2 + 15 / z ^ 4 - z ^ 2 * (1 - z * (1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7))) * z ^ 4 / 105 := by
    unfold rr om; rw [← hm]; ring
  have e2 : (1 - 3 / z ^ 2 + 15 / z ^ 4 - z ^ 2 * (1 - z * (1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7))) * z ^ 4 / 105 = 0 := by
    have := hz.ne'; field_simp; ring
  rw [e0, e2, add_zero]
  constructor
  · have : 0 < m - (1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7) := by linarith
    positivity
  · have : m - (1 / z - 1 / z ^ 3 + 3 / z ^ 5 - 15 / z ^ 7) ≤ 105 / z ^ 9 := by linarith
    calc _ ≤ 105 / z ^ 9 * z ^ 7 / 105 := by gcongr
      _ = 1 / z ^ 2 := by have := hz.ne'; field_simp

lemma om_pos {z : ℝ} (hz : 0 < z) : 0 < om z := by
  have hb := bell_pos z
  have h := lt_hazN z
  unfold hazN at h
  rw [lt_div_iff₀ (tailN_pos z)] at h
  have : z * (tailN z / bell z) < 1 := by rw [← mul_div_assoc, div_lt_one hb]; exact h
  exact mul_pos (pow_pos hz 2) (by linarith)

lemma M_far {z : ℝ} (hz : 0 < z) : M z = z * (1 - 1 / z ^ 2 * om z) / om z := by
  have hb := bell_pos z
  have ht := tailN_pos z
  have h := lt_hazN z
  have ho := om_pos hz
  have e0 : 1 - 1 / z ^ 2 * om z = z * (tailN z / bell z) := by unfold om; have := hz.ne'; field_simp; ring
  rw [e0, eq_div_iff ho.ne', M]
  unfold hazN at h ⊢
  rw [lt_div_iff₀ ht] at h
  have h' : bell z - tailN z * z ≠ 0 := by have : tailN z * z = z * tailN z := mul_comm _ _; rw [this]; linarith
  unfold om
  have h2 : bell z / tailN z - z = (bell z - tailN z * z) / tailN z := by field_simp
  rw [h2]; field_simp

/-- `(1 - N) z²` in `s = 1 / z²`, `ω` and `ρ`, without a division by `s`. -/
noncomputable def lead (s r w : ℝ) : ℝ :=
  let q := 3 - 15 * s + 105 * s * r
  let t := q - 15 + 105 * r
  (-4 * q + 2 * s * q ^ 2 - t + 2 * w + s * w * t) / w ^ 2

lemma N_far {z : ℝ} (hz : 0 < z) : N z = 1 - 1 / z ^ 2 * lead (1 / z ^ 2) (rr z) (om z) := by
  have ho := (om_pos hz).ne'
  have hz' := hz.ne'
  have h1 := om_eq hz
  have e1 : N z = (1 - 1 / z ^ 2 * om z) * (1 - om z - 1 / z ^ 2 * om z) / (1 / z ^ 2 * om z ^ 2) - 1 := by
    rw [N, M_far hz]; field_simp; ring
  have e2 : 1 - om z - 1 / z ^ 2 * om z = 1 / z ^ 2 * (3 - 15 * (1 / z ^ 2) + 105 * (1 / z ^ 2) * rr z - om z) := by linear_combination (-1) * h1
  rw [e1, e2]
  have hs : 1 / z ^ 2 ≠ 0 := by positivity
  unfold lead
  generalize 1 / z ^ 2 = s at *
  generalize om z = w at *
  generalize rr z = r at *
  field_simp
  rw [h1]; ring

lemma far_limits : Tendsto N atTop (𝓝 1) ∧ Tendsto e atTop (𝓝 1) := by
  have ls : Tendsto (fun z : ℝ => 1 / z ^ 2) atTop (𝓝 0) := inv_far 2 two_ne_zero
  have lr : Tendsto rr atTop (𝓝 0) := by
    refine squeeze_zero' ?_ ?_ ls
    · filter_upwards [eventually_gt_atTop (0:ℝ)] with z hz using (rr_bound hz).1
    · filter_upwards [eventually_gt_atTop (0:ℝ)] with z hz using (rr_bound hz).2
  have lw : Tendsto om atTop (𝓝 1) := by
    have h := ((((ls.const_mul 3).const_sub 1).add ((ls.pow 2).const_mul 15)).sub (((ls.pow 2).const_mul 105).mul lr))
    refine (Tendsto.congr' ?_ h).trans (by norm_num)
    filter_upwards [eventually_gt_atTop (0:ℝ)] with z hz using (om_eq hz).symm
  have ll : Tendsto (fun z => lead (1 / z ^ 2) (rr z) (om z)) atTop (𝓝 2) := by
    have q := ((ls.const_mul 15).const_sub 3).add ((ls.const_mul 105).mul lr)
    have t := (q.sub_const 15).add (lr.const_mul 105)
    have h := ((((q.const_mul (-4)).add ((ls.const_mul 2).mul (q.pow 2))).sub t).add (lw.const_mul 2)).add ((ls.mul lw).mul t)
    have h := h.div (lw.pow 2) (by norm_num)
    refine h.trans (by norm_num)
  have lN : Tendsto N atTop (𝓝 1) := by
    have h := (ls.mul ll).const_sub 1
    refine (Tendsto.congr' ?_ h).trans (by norm_num)
    filter_upwards [eventually_gt_atTop (0:ℝ)] with z hz using (N_far hz).symm
  refine ⟨lN, ?_⟩
  have h := ((((ls.mul lw).const_sub 1).div lw one_ne_zero).pow 2).mul (ll.div (lN.const_add 1) (by norm_num))
  refine (Tendsto.congr' ?_ h).trans (by norm_num)
  filter_upwards [eventually_gt_atTop (0:ℝ)] with z hz
  have h1 : 1 + N z ≠ 0 := by linarith [N_pos z]
  have hz' := hz.ne'
  have ho := (om_pos hz).ne'
  have e1 : 1 - N z = 1 / z ^ 2 * lead (1 / z ^ 2) (rr z) (om z) := by rw [N_far hz]; ring
  simp only [Pi.div_apply]
  rw [e, e1, M_far hz]
  field_simp

/-! ## Step 1 -/

/-- What falls wherever it is 0 stays at or below 0 once it is there. -/
lemma stays {d d' : ℝ → ℝ} {a b : ℝ} (h : ∀ x ∈ Icc a b, HasDerivAt d (d' x) x) (h0 : ∀ x ∈ Ico a b, d x = 0 → d' x < 0) (ha : d a ≤ 0) : ∀ x ∈ Icc a b, d x ≤ 0 :=
  fun x hx => image_le_of_deriv_right_lt_deriv_boundary (f := d) (f' := d') (B := fun _ => 0) (B' := fun _ => 0) (fun x hx => (h x hx).continuousAt.continuousWithinAt)
    (fun x hx => (h x (Ico_subset_Icc_self hx)).hasDerivWithinAt) ha (fun _ => hasDerivAt_const _ _) (fun x hx => h0 x hx) hx

/-- A function that does not rise and has a limit is at least that. -/
lemma ge_limit {f f' : ℝ → ℝ} {a l : ℝ} (h : ∀ x, HasDerivAt f (f' x) x) (h0 : ∀ x, a ≤ x → f' x ≤ 0) (hl : Tendsto f atTop (𝓝 l)) : l ≤ f a := by
  have anti : AntitoneOn f (Ici a) := antitoneOn_of_deriv_nonpos (convex_Ici a) (fun _ _ => (h _).continuousAt.continuousWithinAt) (fun _ _ => (h _).differentiableAt.differentiableWithinAt)
    fun x hx => by rw [(h x).deriv]; rw [interior_Ici] at hx; exact h0 x hx.le
  exact le_of_tendsto hl (by filter_upwards [eventually_ge_atTop a] with x hx using anti (mem_Ici.2 le_rfl) hx hx)

lemma e_lt_N (v : ℝ) : e v < N v := by
  by_contra hcon
  push Not at hcon
  have low : ∀ x, v ≤ x → N x - e x ≤ 0 := fun x hx =>
    stays (d := fun x => N x - e x) (a := v) (b := x) (fun y _ => (hasDeriv_N y).sub (hasDeriv_e y)) (fun y _ hy => by
      have h1 := N_pos y
      have h2 := N_lt y
      have hM := M_pos y
      have he : e y = N y := by linarith
      rw [he, sub_self, mul_zero, zero_div, zero_sub, neg_lt_zero]
      refine div_pos (mul_pos (by positivity) (by nlinarith)) (mul_pos hM (by linarith))) (by linarith) x ⟨hx, le_rfl⟩
  have := ge_limit (a := v) hasDeriv_N (fun x hx => div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (by linarith [N_pos x]) (low x hx)) (M_pos x).le) far_limits.1
  linarith [N_lt v]

lemma e_lt_one (v : ℝ) : e v < 1 := (e_lt_N v).trans (N_lt v)

lemma sq_lt_e (v : ℝ) : N v ^ 2 < e v := by
  by_contra hcon
  push Not at hcon
  have dN : ∀ y, 0 < (1 + N y) * (N y - e y) / M y := fun y => div_pos (mul_pos (by linarith [N_pos y]) (sub_pos.2 (e_lt_N y))) (M_pos y)
  have low : ∀ x, v ≤ x → e x - N x ^ 2 ≤ 0 := fun x hx =>
    stays (d := fun x => e x - N x ^ 2) (a := v) (b := x) (fun y _ => (hasDeriv_e y).sub ((hasDeriv_N y).pow 2)) (fun y _ hy => by
      have hy : e y - N y ^ 2 = 0 := hy
      rw [hy, mul_zero, zero_div, zero_sub, neg_lt_zero]
      have := N_pos y
      have := dN y
      push_cast; positivity) (by linarith) x ⟨hx, le_rfl⟩
  have := ge_limit (a := v) hasDeriv_e (fun x hx => div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (by linarith [e_pos x]) (low x hx)) (mul_nonneg (M_pos x).le (by linarith [N_lt x]))) far_limits.2
  linarith [e_lt_one v]

lemma N_lt_two_e (v : ℝ) : N v < 2 * e v := by
  by_contra hcon
  push Not at hcon
  have low : ∀ x, v ≤ x → 2 * e x - N x ≤ 0 := fun x hx =>
    stays (d := fun x => 2 * e x - N x) (a := v) (b := x) (fun y _ => ((hasDeriv_e y).const_mul 2).sub (hasDeriv_N y)) (fun y _ hy => by
      have hy : 2 * e y - N y = 0 := hy
      have h1 := N_pos y
      have h2 : 0 < 1 - N y := by linarith [N_lt y]
      have hM := M_pos y
      have he : e y = N y / 2 := by linarith
      have : 2 * (2 * e y * (e y - N y ^ 2) / (M y * (1 - N y))) - (1 + N y) * (N y - e y) / M y = -(N y * (3 * N y ^ 2 - 2 * N y + 1)) / (2 * (M y * (1 - N y))) := by
        rw [he]; field_simp; ring
      rw [this]
      refine div_neg_of_neg_of_pos (neg_neg_of_pos (mul_pos h1 (by nlinarith [sq_nonneg (N y - 1), sq_nonneg (N y)]))) (by positivity)) (by linarith) x ⟨hx, le_rfl⟩
  have := le_of_tendsto ((far_limits.2.const_mul 2).sub far_limits.1) (by filter_upwards [eventually_ge_atTop v] with x hx using low x hx)
  linarith

/-- **Step 1** of the proof of Theorem 8a of truncated.rst. -/
theorem curve_sizes (v : ℝ) : 0 < N v ∧ N v < 1 ∧ N v ^ 2 < e v ∧ e v < N v ∧ N v < 2 * e v := ⟨N_pos v, N_lt v, sq_lt_e v, e_lt_N v, N_lt_two_e v⟩

lemma N_mono : StrictMono N := strictMono_of_deriv_pos fun v => by
  rw [(hasDeriv_N v).deriv]; exact div_pos (mul_pos (by linarith [N_pos v]) (sub_pos.2 (e_lt_N v))) (M_pos v)

lemma e_mono : StrictMono e := strictMono_of_deriv_pos fun v => by
  rw [(hasDeriv_e v).deriv]; exact div_pos (mul_pos (by linarith [e_pos v]) (sub_pos.2 (sq_lt_e v))) (mul_pos (M_pos v) (by linarith [N_lt v]))

lemma K_mono : StrictMono K := strictMono_of_deriv_pos fun v => by
  rw [(hasDeriv_K v).deriv]; exact mul_pos (by linarith [N_pos v]) (by linarith [N_pos v, e_lt_N v])

/-- `Δ` of the page. -/
noncomputable def Dl (v : ℝ) : ℝ := (N v - e v) * (1 - N v ^ 2) - e v * (e v - N v ^ 2)

lemma dN_pos (v : ℝ) : 0 < (1 + N v) * (N v - e v) / M v := div_pos (mul_pos (by linarith [N_pos v]) (sub_pos.2 (e_lt_N v))) (M_pos v)

lemma Kdot_slope (v : ℝ) : 2 * ((1 + N v) * (N v - e v) / M v) - 2 * e v * (e v - N v ^ 2) / (M v * (1 - N v)) = 2 * Dl v / (M v * (1 - N v)) := by
  have hM := (M_pos v).ne'
  have h2 : 1 - N v ≠ 0 := by linarith [N_lt v]
  unfold Dl; field_simp; ring

lemma hasDeriv_Kdot (v : ℝ) : HasDerivAt (fun v => 2 * N v - e v) (2 * Dl v / (M v * (1 - N v))) v := by
  rw [← Kdot_slope]; exact ((hasDeriv_N v).const_mul 2).sub (hasDeriv_e v)

lemma Dl_pos (v : ℝ) : 0 < Dl v := by
  by_contra hcon
  push Not at hcon
  have low : ∀ x, v ≤ x → Dl x ≤ 0 := fun x hx =>
    stays (d := Dl) (a := v) (b := x) (d' := fun y => (1 + N y) * (N y - e y) / M y * (1 - 3 * N y ^ 2 + 4 * e y * N y) + 2 * e y * (e y - N y ^ 2) / (M y * (1 - N y)) * (-1 + 2 * N y ^ 2 - 2 * e y))
      (fun y _ => by
        have hN := hasDeriv_N y
        have he := hasDeriv_e y
        refine (((hN.sub he).mul ((hN.pow 2).const_sub 1)).sub (he.mul (he.sub (hN.pow 2)))).congr_deriv ?_
        simp only [Pi.sub_apply, Pi.pow_apply]; push_cast; ring) (fun y _ hy => by
      have k := Kdot_slope y
      rw [hy, mul_zero, zero_div] at k
      have h1 := dN_pos y
      have h2 := N_lt y
      have h3 := N_pos y
      have h4 := e_pos y
      set a := (1 + N y) * (N y - e y) / M y
      have ea : 2 * e y * (e y - N y ^ 2) / (M y * (1 - N y)) = 2 * a := by linarith
      rw [ea]
      have : a * (1 - 3 * N y ^ 2 + 4 * e y * N y) + 2 * a * (-1 + 2 * N y ^ 2 - 2 * e y) = -(a * ((1 - N y) * (1 + N y + 4 * e y))) := by ring
      rw [this, neg_lt_zero]
      exact mul_pos h1 (mul_pos (by linarith) (by positivity))) hcon x ⟨hx, le_rfl⟩
  have := ge_limit (a := v) hasDeriv_Kdot (fun x hx => div_nonpos_of_nonpos_of_nonneg (by linarith [low x hx]) (mul_nonneg (M_pos x).le (by linarith [N_lt x])))
    ((far_limits.1.const_mul 2).sub far_limits.2)
  nlinarith [sq_lt_e v, sq_nonneg (N v - 1)]

/-- `K̇ = 2 N - e` rises: `K` is convex in `x`. -/
lemma Kdot_mono : StrictMono fun v => 2 * N v - e v := strictMono_of_deriv_pos fun v => by
  rw [(hasDeriv_Kdot v).deriv]; exact div_pos (by linarith [Dl_pos v]) (mul_pos (M_pos v) (by linarith [N_lt v]))

/-! ## Step 2 -/

/-- `D` of the page. -/
noncomputable def D (v0 v : ℝ) : ℝ := K v - K v0 + e v0 * (X v - X v0) - 2 * (X v - X v0) * N v + (X v - X v0) ^ 2 * N v / M v

/-- What has the slope 0 or above on each side, away from where it is 0, is above 0. -/
lemma pos_of_sides {f f' : ℝ → ℝ} {a : ℝ} (h : ∀ x, HasDerivAt f (f' x) x) (h0 : f a = 0) (hr : ∀ x, a < x → 0 < f' x) (hl : ∀ x, x < a → f' x < 0) {x : ℝ} (hx : x ≠ a) : 0 < f x := by
  rcases lt_or_gt_of_ne hx with hx | hx
  · have : StrictAntiOn f (Iic a) := strictAntiOn_of_deriv_neg (convex_Iic a) (fun x _ => (h x).continuousAt.continuousWithinAt) fun x hx => by
      rw [(h x).deriv]; rw [interior_Iic] at hx; exact hl x hx
    rw [← h0]; exact this hx.le (mem_Iic.2 le_rfl) hx
  · have : StrictMonoOn f (Ici a) := strictMonoOn_of_deriv_pos (convex_Ici a) (fun x _ => (h x).continuousAt.continuousWithinAt) fun x hx => by
      rw [(h x).deriv]; rw [interior_Ici] at hx; exact hr x hx
    rw [← h0]; exact this (mem_Ici.2 le_rfl) hx.le hx

lemma D_above {v0 v : ℝ} (hv : v ≠ v0) : D v0 v < (X v - X v0) ^ 2 / M v := by
  have hM := M_pos v
  -- the page has integrals here; a slope does
  have k := pos_of_sides (f := fun v => 2 * (X v - X v0) * (N v - N v0) - (K v - K v0 - (2 * N v0 - e v0) * (X v - X v0)))
    (f' := fun v => (1 + N v) * (e v - e v0) + 2 * (X v - X v0) * ((1 + N v) * (N v - e v) / M v)) (a := v0) (fun x => by
      have h := (((hasDeriv_X x).sub_const (X v0)).const_mul 2).mul ((hasDeriv_N x).sub_const (N v0))
      refine (h.sub (((hasDeriv_K x).sub_const (K v0)).sub (((hasDeriv_X x).sub_const (X v0)).const_mul (2 * N v0 - e v0)))).congr_deriv ?_
      ring) (by ring) (fun x hx => by
      have h1 := e_mono hx
      have h2 := X_mono hx
      have h3 := dN_pos x
      have h4 := N_pos x
      have := mul_pos (by linarith : 0 < 1 + N x) (sub_pos.2 h1)
      have := mul_pos (sub_pos.2 h2) h3
      linarith) (fun x hx => by
      have h1 := e_mono hx
      have h2 := X_mono hx
      have h3 := dN_pos x
      have h4 := N_pos x
      have := mul_pos (by linarith : 0 < 1 + N x) (sub_pos.2 h1)
      have := mul_pos (sub_pos.2 h2) h3
      linarith) hv
  have h2 : 0 < (X v - X v0) ^ 2 * (1 - N v) / M v := div_pos (mul_pos (by have := X_mono.injective.ne hv; have := sub_ne_zero.2 this; positivity) (by linarith [N_lt v])) hM
  have : (X v - X v0) ^ 2 / M v - D v0 v = (X v - X v0) ^ 2 * (1 - N v) / M v + (2 * (X v - X v0) * (N v - N v0) - (K v - K v0 - (2 * N v0 - e v0) * (X v - X v0))) := by unfold D; ring
  linarith

/-- `K` is above its tangent in `x`. -/
lemma K_tangent {v0 v : ℝ} (hv : v ≠ v0) : (2 * N v0 - e v0) * (X v - X v0) < K v - K v0 := by
  have k := pos_of_sides (f := fun v => K v - K v0 - (2 * N v0 - e v0) * (X v - X v0)) (f' := fun v => (1 + N v) * ((2 * N v - e v) - (2 * N v0 - e v0))) (a := v0) (fun x => by
      refine (((hasDeriv_K x).sub_const (K v0)).sub (((hasDeriv_X x).sub_const (X v0)).const_mul (2 * N v0 - e v0))).congr_deriv ?_; ring) (by ring)
    (fun x hx => mul_pos (by linarith [N_pos x]) (sub_pos.2 (Kdot_mono hx))) (fun x hx => mul_neg_of_pos_of_neg (by linarith [N_pos x]) (sub_neg.2 (Kdot_mono hx))) hv
  linarith

/-- `P = M / N`. -/
noncomputable def P (v : ℝ) : ℝ := M v / N v

lemma P_pos (v : ℝ) : 0 < P v := div_pos (M_pos v) (N_pos v)

lemma hasDeriv_P (v : ℝ) : HasDerivAt P ((e v * (1 + N v) - N v) / N v ^ 2) v := by
  refine ((hasDeriv_M v).div (hasDeriv_N v) (N_pos v).ne').congr_deriv ?_
  have := (M_pos v).ne'
  have := (N_pos v).ne'
  field_simp; ring

lemma D_right {v0 v : ℝ} (hv : v0 < v) : 0 < D v0 v := by
  have hM := M_pos v
  have hN := N_pos v
  have t := K_tangent hv.ne'
  have hx := sub_pos.2 (X_mono hv)
  -- `W`
  have w : StrictMonoOn (fun v => v - M v + 2 * N v0 * P v) (Ici v0) := strictMonoOn_of_deriv_pos (convex_Ici v0)
    (fun x _ => (((hasDerivAt_id x).sub (hasDeriv_M x)).add ((hasDeriv_P x).const_mul (2 * N v0))).continuousAt.continuousWithinAt) fun x hx => by
      rw [interior_Ici] at hx
      have hx : v0 < x := hx
      have h := (((hasDerivAt_id x).sub (hasDeriv_M x)).add ((hasDeriv_P x).const_mul (2 * N v0))).deriv
      have h : deriv (fun v => v - M v + 2 * N v0 * P v) x = 1 - N x + 2 * N v0 * ((e x * (1 + N x) - N x) / N x ^ 2) := h
      rw [h]
      have h1 := N_pos x
      have h0 := N_pos v0
      have h2 := N_mono hx
      have h3 := N_lt x
      rcases le_or_gt 0 ((e x * (1 + N x) - N x) / N x ^ 2) with hp | hp
      · have : 0 ≤ 2 * N v0 * ((e x * (1 + N x) - N x) / N x ^ 2) := by positivity
        linarith
      · have a : 2 * N x * ((e x * (1 + N x) - N x) / N x ^ 2) < 2 * N v0 * ((e x * (1 + N x) - N x) / N x ^ 2) := mul_lt_mul_of_neg_right (by linarith) hp
        have b : 1 - N x + 2 * N x * ((e x * (1 + N x) - N x) / N x ^ 2) = (1 + N x) * (2 * e x - N x) / N x := by field_simp; ring
        have c : 0 < (1 + N x) * (2 * e x - N x) / N x := div_pos (mul_pos (by linarith) (by linarith [N_lt_two_e x])) h1
        linarith
  have w1 := w (mem_Ici.2 le_rfl) hv.le hv
  simp only at w1
  have w0 : v0 - M v0 + 2 * N v0 * P v0 = X v0 := by have := (N_pos v0).ne'; unfold P X; field_simp; ring
  rw [w0] at w1
  have b : (X v - X v0) * N v / M v - 2 * (N v - N v0) = (v - M v + 2 * N v0 * P v - X v0) / P v := by
    unfold P X; have := hM.ne'; have := hN.ne'; field_simp; ring
  have c : 0 < (X v - X v0) * N v / M v - 2 * (N v - N v0) := by rw [b]; exact div_pos (by linarith) (P_pos v)
  have d := mul_pos hx c
  have : D v0 v = (K v - K v0 - (2 * N v0 - e v0) * (X v - X v0)) + (X v - X v0) * ((X v - X v0) * N v / M v - 2 * (N v - N v0)) := by unfold D; ring
  linarith

lemma D_zero (v0 : ℝ) : D v0 v0 = 0 := by unfold D; ring

/-- The slope of `D`. -/
noncomputable def D1 (v0 v : ℝ) : ℝ := (1 + N v) * (e v0 - e v) + 2 * (X v - X v0) * ((1 + N v) * e v / M v) + (X v - X v0) ^ 2 * (((1 + N v) * (N v - e v) - N v ^ 2) / M v ^ 2)

lemma hasDeriv_D (v0 v : ℝ) : HasDerivAt (D v0) (D1 v0 v) v := by
  have hM := (M_pos v).ne'
  have hX := (hasDeriv_X v).sub_const (X v0)
  have hN := hasDeriv_N v
  refine (((((hasDeriv_K v).sub_const (K v0)).add (hX.const_mul (e v0))).sub ((hX.const_mul 2).mul hN)).add (((hX.pow 2).mul hN).div (hasDeriv_M v) hM)).congr_deriv ?_
  simp only [Pi.pow_apply, Pi.mul_apply]
  push_cast; unfold D1; field_simp; ring

/-- Just below `v0`, `D` is above 0. -/
lemma D_near (v0 : ℝ) : ∃ l < v0, ∀ m, l < m → m < v0 → 0 < D v0 m := by
  have hM := M_pos v0
  have hN := N_pos v0
  have hN1 : 0 < 1 - N v0 := by linarith [N_lt v0]
  have he := e_pos v0
  have he1 : 0 < 1 - e v0 := by linarith [e_lt_one v0]
  have d : HasDerivAt (D1 v0) (2 * (1 + N v0) * e v0 * (1 - e v0) / (M v0 * (1 - N v0))) v0 := by
    have hM' := hM.ne'
    have hN' := hN1.ne'
    have dX := (hasDeriv_X v0).sub_const (X v0)
    have dN := hasDeriv_N v0
    have de := hasDeriv_e v0
    have dM := hasDeriv_M v0
    have h := (((dN.const_add 1).mul (de.const_sub (e v0))).add ((dX.const_mul 2).mul (((dN.const_add 1).mul de).div dM hM'))).add
      ((dX.pow 2).mul ((((dN.const_add 1).mul (dN.sub de)).sub (dN.pow 2)).div (dM.pow 2) (pow_ne_zero 2 hM')))
    refine h.congr_deriv ?_
    simp only [Pi.sub_apply, Pi.pow_apply, Pi.mul_apply, Pi.div_apply, sub_self]
    push_cast; field_simp; ring
  have pos : 0 < 2 * (1 + N v0) * e v0 * (1 - e v0) / (M v0 * (1 - N v0)) := by positivity
  have z : D1 v0 v0 = 0 := by unfold D1; ring
  have sl := (hasDerivAt_iff_tendsto_slope.1 d).eventually (lt_mem_nhds pos)
  have sl := sl.filter_mono (nhdsWithin_mono v0 (s := Iio v0) (t := {v0}ᶜ) fun x hx => (show x < v0 from hx).ne)
  obtain ⟨l, hl, hs⟩ := (mem_nhdsLT_iff_exists_Ioo_subset).1 sl
  refine ⟨l, hl, fun m h1 h2 => ?_⟩
  have anti : StrictAntiOn (D v0) (Icc m v0) := strictAntiOn_of_deriv_neg (convex_Icc m v0) (fun x _ => (hasDeriv_D v0 x).continuousAt.continuousWithinAt) fun x hx => by
    rw [interior_Icc] at hx
    rw [(hasDeriv_D v0 x).deriv]
    have k : 0 < slope (D1 v0) v0 x := hs ⟨h1.trans hx.1, hx.2⟩
    rw [slope_def_field, z, sub_zero] at k
    have hx2 := sub_neg.2 hx.2
    exact (div_pos_iff.1 k).elim (fun h => absurd h.2 (not_lt.2 hx2.le)) fun h => h.1
  have := anti ⟨le_rfl, h2.le⟩ ⟨h2.le, le_rfl⟩ h2
  rwa [D_zero] at this

/-- `ψ` of the algebra below: `K - 2 M + e (M - v) = 0`. -/
lemma K_eq (v : ℝ) : K v = 2 * M v - e v * (M v - v) := by
  have hM := (M_pos v).ne'
  have h1 := e_eq v
  have h2 := v_eq v
  have : M v * (K v - (2 * M v - e v * (M v - v))) = 0 := by unfold K; linear_combination -e v * h2 + h1
  have := (mul_eq_zero.1 this).resolve_left hM
  linarith

lemma D_left {v0 v : ℝ} (hv : v < v0) : 0 < D v0 v := by
  by_contra hcon
  push Not at hcon
  obtain ⟨l, hl, near⟩ := D_near v0
  set b := (max l v + v0) / 2 with hb
  have m1 : max l v < v0 := max_lt hl hv
  have b1 : l < b := by have := le_max_left l v; linarith
  have b2 : v < b := by have := le_max_right l v; linarith
  have b3 : b < v0 := by linarith
  have low := stays (d := fun x => P x * D v0 x) (a := v) (b := b) (fun x _ => (hasDeriv_P x).mul (hasDeriv_D v0 x)) (fun x hx hz => by
    have hx0 : x < v0 := hx.2.trans b3
    -- names of the page
    have hM := M_pos x
    have hN := N_pos x
    have hN1 : 0 < 1 - N x := by linarith [N_lt x]
    have hP := P_pos x
    have hs : 0 < X v0 - X x := sub_pos.2 (X_mono hx0)
    have he := sub_pos.2 (e_mono hx0)
    have hJ : 0 < K v0 - K x + e v0 * (X v0 - X x) := add_pos (sub_pos.2 (K_mono hx0)) (mul_pos (e_pos v0) hs)
    have ePN : P x * N x = M x := div_mul_cancel₀ _ hN.ne'
    have eq := e_eq x
    set J := K v0 - K x + e v0 * (X v0 - X x) with eJ
    set s := X v0 - X x with es
    have hz : P x * D v0 x = 0 := hz
    have Q0 : s ^ 2 + 2 * s * M x = P x * J := by
      have : P x * D v0 x = s ^ 2 + 2 * s * M x - P x * J := by
        rw [eJ, es]; unfold D P; field_simp; ring
      linarith
    -- the slope there
    have slope : (e x * (1 + N x) - N x) / N x ^ 2 * D v0 x + P x * D1 v0 x =
        -2 * s + (1 + N x) * P x * (e v0 - e x) - (e x * (1 + N x) - N x) / N x ^ 2 * J := by
      have D0 : D v0 x = 0 := (mul_eq_zero.1 hz).resolve_left hP.ne'
      have J0 : J = (s ^ 2 + 2 * s * M x) * N x / M x := by rw [Q0]; unfold P; field_simp
      rw [D0, J0, D1, show X x - X v0 = -s by rw [es]; ring]
      unfold P; field_simp; ring
    show (e x * (1 + N x) - N x) / N x ^ 2 * D v0 x + P x * D1 v0 x < 0
    rw [slope]
    -- `s` is above `P (e0 - e)`
    have s1 : P x * (e v0 - e x) < s := by
      have t := K_tangent hx0.ne'
      have t2 : (2 * N x - e x + e v0) * s < J := by rw [eJ]; linarith
      have t3 := mul_lt_mul_of_pos_left t2 hP
      rw [← Q0] at t3
      have t4 : P x * ((2 * N x - e x + e v0) * s) = (2 * M x + P x * (e v0 - e x)) * s := by rw [← ePN]; ring
      rw [t4] at t3
      have : (2 * M x + P x * (e v0 - e x)) * s < (s + 2 * M x) * s := by linarith
      linarith [lt_of_mul_lt_mul_right this hs.le]
    set d := e v0 - e x with ed
    have C1 : -2 * s + (1 + N x) * P x * d < -((1 - N x) * s) := by nlinarith
    set p := (e x * (1 + N x) - N x) / N x ^ 2 with ep
    rcases le_or_gt 0 p with hp | hp
    · have := mul_nonneg hp hJ.le
      have := mul_pos hN1 hs
      linarith
    · have ha : 0 < M x ^ 2 - N x := by
        have h1 := mul_pos (hazN_pos x) hM
        have h2 : hazN x * M x = 1 + x * M x := by unfold M; have := (sub_pos.2 (lt_hazN x)).ne'; field_simp; ring
        have := v_eq x
        linarith
      have f1 : 1 + p = (1 - N x) * (M x ^ 2 - N x) / N x ^ 2 := by
        rw [ep]; have := hN.ne'; field_simp; linear_combination eq
      have f2 : 0 < 1 + p := by rw [f1]; positivity
      have e2 : P x + x = (1 + N x) * (M x ^ 2 - N x) / (M x * N x) := by
        unfold P; have := hN.ne'; have := hM.ne'; field_simp; linear_combination N x * v_eq x
      have e3 : -2 * s + (1 + N x) * P x * d + J = d * (P x + x) - 2 * (1 - e v0) * (v0 - x) := by
        rw [eJ, ed, es, K_eq v0, K_eq x]; unfold X
        linear_combination (e v0 - e x) * ePN
      have br : -p * (P x + x) ≤ (1 + p) * ((1 - N x) * P x) := by
        have : (1 + p) * ((1 - N x) * P x) - -p * (P x + x) = (M x ^ 2 - N x) * (1 + N x) * (2 * e x - N x) / (N x ^ 3 * M x) := by
          rw [f1, e2, ep]; unfold P; have := hN.ne'; have := hM.ne'; field_simp
          linear_combination (-(1 - N x)) * eq
        have h2 := N_lt_two_e x
        have : 0 ≤ (M x ^ 2 - N x) * (1 + N x) * (2 * e x - N x) / (N x ^ 3 * M x) := div_nonneg (mul_nonneg (mul_nonneg ha.le (by linarith)) (by linarith)) (by positivity)
        linarith
      have g1 := mul_le_mul_of_nonneg_right br he.le
      have g2 := mul_lt_mul_of_pos_left C1 f2
      have g3 := mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_left s1 hN1) f2
      have g4 : 0 < -p * (2 * (1 - e v0) * (v0 - x)) := mul_pos (by linarith) (mul_pos (by linarith [e_lt_one v0]) (sub_pos.2 hx0))
      have g5 : -p * (-2 * s + (1 + N x) * P x * d + J) = -p * (d * (P x + x) - 2 * (1 - e v0) * (v0 - x)) := by rw [e3]
      nlinarith) (mul_nonpos_of_nonneg_of_nonpos (P_pos v).le hcon) b ⟨b2.le, le_rfl⟩
  exact absurd (mul_pos (P_pos b) (near b b1 b3)) (not_lt.2 low)

/-- **Step 2** of the proof of Theorem 8a of truncated.rst: `0 < D < τ² / M` at every other `v`. -/
theorem curve_between {v0 v : ℝ} (hv : v ≠ v0) : 0 < D v0 v ∧ D v0 v < (X v - X v0) ^ 2 / M v :=
  ⟨(lt_or_gt_of_ne hv).elim D_left D_right, D_above hv⟩

/-- `x` takes every value. -/
lemma X_onto (a : ℝ) : ∃ v, X v = a := by
  have hc : Continuous X := continuous_iff_continuousAt.2 fun v => (hasDeriv_X v).continuousAt
  have t1 : Tendsto X atTop atTop := tendsto_atTop_mono (fun v => by show v ≤ v + M v; linarith [M_pos v]) tendsto_id
  have t0 : Tendsto X atBot atBot := by
    have t : Tendsto (fun v : ℝ => v + M 0) atBot atBot := tendsto_atBot_add_const_right _ (M 0) tendsto_id
    refine tendsto_atBot_mono' _ ?_ t
    filter_upwards [eventually_le_atBot (0:ℝ)] with v hv
    have : Monotone M := monotone_of_deriv_nonneg (fun v => (hasDeriv_M v).differentiableAt) fun v => by rw [(hasDeriv_M v).deriv]; exact (N_pos v).le
    show v + M v ≤ v + M 0; linarith [this hv]
  exact hc.surjective t1 t0 a

end Surpyval.TruncatedLateNormalCurve

#print axioms Surpyval.TruncatedLateNormalCurve.curve_sizes
#print axioms Surpyval.TruncatedLateNormalCurve.curve_between
