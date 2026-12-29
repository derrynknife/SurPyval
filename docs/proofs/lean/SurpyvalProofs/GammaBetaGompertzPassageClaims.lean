import SurpyvalProofs.GammaBetaGompertzPassageBends

/-!
# The three claims of Theorem 13

`docs/proofs/gamma_beta_gompertz.rst`, the proof of Theorem 13, "The three claims", for each kind of range: with the lower end at 0 or above it, with an upper end or without.
-/

open Real Set Filter Topology

namespace Surpyval.GammaBetaGompertzPassageClaims

open DirectSpacingsLaw DirectSpacingsFit GammaBetaGompertzPassage GammaBetaGompertzPassageEnds GammaBetaGompertzPassageLower GammaBetaGompertzPassageBends

/-- `F` times minus the second derivatives of `log P` in `v` and in `h`, and `F` times the mixed one over `v h`, and what that one is below `1 / v h`: from the chance `F` of the range and the integrals `M`, `K`, `M2`, `K2` of `x f`, `f / x`, `x² f`, `f / x²`. -/
noncomputable def bendV (v F M M2 : ℝ) : ℝ := M - v ^ 2 * (M2 - M ^ 2 / F)
noncomputable def bendH (h F K K2 : ℝ) : ℝ := K + F / h ^ 2 - h ^ 2 * (K2 - K ^ 2 / F)
noncomputable def mixed (v h F M K : ℝ) : ℝ := F / (v * h) + F - M * K / F
noncomputable def against (F M K : ℝ) : ℝ := M * K / F - F

/-- What Theorem 13 says of a range, in these numbers. -/
structure Good (v h F M K M2 K2 : ℝ) : Prop where
  chance : 0 < F
  first : 0 ≤ bendV v F M M2
  second : 0 ≤ bendH h F K K2
  third : 0 ≤ mixed v h F M K
  fourth : 0 ≤ against F M K

variable {v h : ℝ}

/-- The numbers of a range move with its ends, so what holds of ranges next to one holds of it. -/
lemma Good.of_limit {l : Filter ℝ} [l.NeBot] {F M K M2 K2 : ℝ → ℝ} {F0 M0 K0 P0 Q0 : ℝ} (h0 : 0 < F0) (lF : Tendsto F l (𝓝 F0)) (lM : Tendsto M l (𝓝 M0)) (lK : Tendsto K l (𝓝 K0)) (lM2 : Tendsto M2 l (𝓝 P0)) (lK2 : Tendsto K2 l (𝓝 Q0))
    (H : ∀ᶠ t in l, Good v h (F t) (M t) (K t) (M2 t) (K2 t)) : Good v h F0 M0 K0 P0 Q0 where
  chance := h0
  first := ge_of_tendsto (lM.sub ((lM2.sub ((lM.pow 2).div lF h0.ne')).const_mul (v ^ 2))) (H.mono fun _ g => g.first)
  second := ge_of_tendsto ((lK.add (lF.div_const (h ^ 2))).sub ((lK2.sub ((lK.pow 2).div lF h0.ne')).const_mul (h ^ 2))) (H.mono fun _ g => g.second)
  third := ge_of_tendsto (((lF.div_const (v * h)).add lF).sub ((lM.mul lK).div lF h0.ne')) (H.mono fun _ g => g.third)
  fourth := ge_of_tendsto (((lM.mul lK).div lF h0.ne').sub lF) (H.mono fun _ g => g.fourth)

/-! ## A unit found failed by `b`: its chance in `h` -/

/-- `w S(w) ≤ φ(w)` for the normal law. -/
lemma mills (w : ℝ) : w * normal.S w ≤ normal.phi w := by
  rcases le_or_gt w 0 with hw | hw
  · exact (mul_nonpos_of_nonpos_of_nonneg hw (normal.S_pos w).le).trans (normal.phi_pos w).le
  · have h1 : 0 < normal.mirror.h1 (-w) := by change 0 < -(-(-(-w))); linarith
    have h2 := normal.mirror.F_le_here h1
    rw [← normal.S_eq, normal.mirror_phi, neg_neg, le_div_iff₀ h1] at h2
    have e : normal.mirror.h1 (-w) = w := by change -(-(-(-w))) = w; ring
    rw [e] at h2; linarith

/-- The chance to have passed by `b` is log-concave in `h`. -/
lemma found_second (hv : 0 < v) (hh : 0 < h) {b : ℝ} (hb : 0 < b) : 0 ≤ bendH h (pas v h b) (pasDown v h b) (pasDown2 v h b) := by
  obtain ⟨y, y0, rfl⟩ : ∃ y : ℝ, 0 < y ∧ b = y ^ 2 := ⟨√b, sqrt_pos.2 hb, (sq_sqrt hb.le).symm⟩
  have e : √(y ^ 2) = y := sqrt_sq y0.le
  set A := lo v h (y ^ 2) with hA
  set B := hi v h (y ^ 2) with hB
  set E := normal.phi A with hE
  have E0 : 0 < E := normal.phi_pos A
  have eA : A = (h - v * y ^ 2) / y := by rw [hA, lo, e]
  have eB : B = (h + v * y ^ 2) / y := by rw [hB, hi, e]
  set X := normal.S A / E with hX
  set Y := exp (2 * v * h) * normal.S B / E with hY
  have X0 : 0 < X := div_pos (normal.S_pos A) E0
  have Y0 : 0 < Y := div_pos (mul_pos (exp_pos _) (normal.S_pos B)) E0
  have hXA : A * X ≤ 1 := by rw [hX, ← mul_div_assoc, div_le_one E0]; exact mills A
  have hYB : B * Y ≤ 1 := by
    rw [hY, ← mul_div_assoc, div_le_one E0, hE, hA, ← reflect hb, ← hB]
    have := mul_le_mul_of_nonneg_left (mills B) (exp_pos (2 * v * h)).le
    linarith
  have sum : 0 ≤ A + B := by rw [eA, eB, ← add_div]; exact div_nonneg (by linarith) y0.le
  -- the inequality in `A`, `B`, `X` and `Y`
  have key : X * (3 * A - B) + Y * (3 * B - A) + (B - A) ^ 2 * X * Y ≤ 4 := by
    have h1 := mul_nonneg sum (add_nonneg (mul_nonneg Y0.le (sub_nonneg.2 hXA)) (mul_nonneg X0.le (sub_nonneg.2 hYB)))
    have h2 := mul_nonneg (sub_nonneg.2 hXA) (sub_nonneg.2 hYB)
    nlinarith
  have ep : direct v h (y ^ 2) = E * X := by rw [hX]; field_simp; rfl
  have eq : turned v h (y ^ 2) = E * Y := by rw [hY]; field_simp; rfl
  have ed : pasDens v h (y ^ 2) = h / y ^ 3 * E := by unfold pasDens; rw [e, ← hA, ← hE]; field_simp
  have s : 0 < X + Y := add_pos X0 Y0
  have total : bendH h (pas v h (y ^ 2)) (pasDown v h (y ^ 2)) (pasDown2 v h (y ^ 2)) = E / (X + Y) / y ^ 2 * (4 - (X * (3 * A - B) + Y * (3 * B - A) + (B - A) ^ 2 * X * Y)) := by
    unfold bendH pasDown2 pasDown pasUp pas
    rw [ep, eq, ed, eA, eB]
    have hv' := hv.ne'
    have hh' := hh.ne'
    have h3 : E * X + E * Y ≠ 0 := by positivity
    field_simp; ring
  rw [total]
  exact mul_nonneg (by positivity) (by linarith)

/-! ## A range without an upper end -/

lemma tends_age (hv : 0 < v) (hh : 0 < h) {a : ℝ} (ha : 0 < a) (l : Filter ℝ) (hl : l ≤ 𝓝 a) : Tendsto (pas v h) l (𝓝 (pas v h a)) ∧ Tendsto (pasUp v h) l (𝓝 (pasUp v h a)) ∧ Tendsto (pasDown v h) l (𝓝 (pasDown v h a)) ∧ Tendsto (pasUp2 v h) l (𝓝 (pasUp2 v h a)) ∧ Tendsto (pasDown2 v h) l (𝓝 (pasDown2 v h a)) := by
  obtain ⟨d1, d2, d3, d4, d5⟩ := slope_age hv hh ha
  exact ⟨d1.continuousAt.tendsto.mono_left hl, d2.continuousAt.tendsto.mono_left hl, d3.continuousAt.tendsto.mono_left hl, d4.continuousAt.tendsto.mono_left hl, d5.continuousAt.tendsto.mono_left hl⟩

/-- The first and the third claim for a unit still running at `a`: the lower end comes down from infinity, and at 0 both are 0. -/
lemma open_claims (hv : 0 < v) (hh : 0 < h) : ∀ a ∈ Ioi (0 : ℝ), 0 ≤ bendV v (1 - pas v h a) (h / v - pasUp v h a) ((h / v + h ^ 2) / v ^ 2 - pasUp2 v h a) ∧ 0 ≤ mixed v h (1 - pas v h a) (h / v - pasUp v h a) ((1 + v * h) / h ^ 2 - pasDown v h a) := by
  have U := upper_open hv hh
  obtain ⟨r1, -, r3⟩ := lower_fall hv hh U
  obtain ⟨t0, t1, t2, t3, t4⟩ := at_infinity hv hh
  obtain ⟨z0, z1, z2, z3, z4⟩ := at_zero (v := v) hh
  have hv' := hv.ne'
  have hh' := hh.ne'
  intro a ha
  constructor
  · refine down_then_up (N := fun a => bendV v (1 - pas v h a) (h / v - pasUp v h a) ((h / v + h ^ 2) / v ^ 2 - pasUp2 v h a)) (N' := fun a => -(pasDens v h a * (a - v ^ 2 * ((h / v - pasUp v h a) / (1 - pas v h a) - a) ^ 2))) ordConnected_Ioi (fun t ht => ?_) (fun t ht ε hε => ?_) (fun t ht ε hε => ?_)
      (fun t ht hn u hu hut => ?_) a ha
    · obtain ⟨d1, d2, -, d4, -⟩ := lower_slopes hv hh 1 (h / v) 0 ((h / v + h ^ 2) / v ^ 2) 0 ht
      have Fp := (U.chance t ht).ne'
      refine (d2.sub ((d4.sub ((d2.pow 2).div d1 Fp)).const_mul (v ^ 2))).congr_deriv ?_
      simp only [Pi.pow_apply]; push_cast; field_simp; ring
    · have lim : Tendsto (fun u => (h / v - pasUp v h u) - v ^ 2 * ((h / v + h ^ 2) / v ^ 2 - pasUp2 v h u)) atTop (𝓝 0) := lim_to ((t1.const_sub (h / v)).sub ((t3.const_sub ((h / v + h ^ 2) / v ^ 2)).const_mul (v ^ 2))) (by ring)
      obtain ⟨u, hu, hN⟩ := near_of le_rfl lim (eventually_ge_atTop t) hε
      have hu0 : u ∈ Ioi (0 : ℝ) := lt_of_lt_of_le (mem_Ioi.1 ht) hu
      refine ⟨u, hu0, hu, hN.trans ?_⟩
      have := mul_nonneg (sq_nonneg v) (div_nonneg (sq_nonneg (h / v - pasUp v h u)) (U.chance u hu0).le)
      unfold bendV; linarith
    · have lim : Tendsto (fun a => bendV v (1 - pas v h a) (h / v - pasUp v h a) ((h / v + h ^ 2) / v ^ 2 - pasUp2 v h a)) (𝓝[>] 0) (𝓝 0) := by
        refine lim_to ((z1.const_sub (h / v)).sub (((z3.const_sub ((h / v + h ^ 2) / v ^ 2)).sub (((z1.const_sub (h / v)).pow 2).div (z0.const_sub 1) (by norm_num))).const_mul (v ^ 2))) ?_
        field_simp; ring
      obtain ⟨u, hu, hN⟩ := near_of le_rfl lim (Ioo_mem_nhdsGT ht : ∀ᶠ u in 𝓝[>] (0 : ℝ), u ∈ Ioo 0 t) hε
      exact ⟨u, hu.1, hu.2.le, hN⟩
    · have ht0 : 0 < t := ht
      have hu0 : 0 < u := hu
      have ft := pasDens_pos (v := v) hh ht0
      have fu := pasDens_pos (v := v) hh hu0
      have h1 := r1 hu ht hut
      simp only at h1
      have h2 : t - v ^ 2 * ((h / v - pasUp v h t) / (1 - pas v h t) - t) ^ 2 < 0 := by
        by_contra hc; have := mul_nonneg ft.le (not_lt.1 hc); linarith
      have h3 : 1 / v ^ 2 < ((h / v - pasUp v h t) / (1 - pas v h t) - t) ^ 2 / t := by rw [div_lt_div_iff₀ (by positivity) ht0]; linarith
      have h4 := h3.trans_le h1
      rw [div_lt_div_iff₀ (by positivity) hu0] at h4
      have := mul_nonpos_of_nonneg_of_nonpos fu.le (show u - v ^ 2 * ((h / v - pasUp v h u) / (1 - pas v h u) - u) ^ 2 ≤ 0 by linarith)
      linarith
  · refine down_then_up (N := fun a => mixed v h (1 - pas v h a) (h / v - pasUp v h a) ((1 + v * h) / h ^ 2 - pasDown v h a)) (N' := fun a => -(pasDens v h a * (1 / (v * h) - ((h / v - pasUp v h a) / (1 - pas v h a) - a) * (1 / a - ((1 + v * h) / h ^ 2 - pasDown v h a) / (1 - pas v h a))))) ordConnected_Ioi (fun t ht => ?_) (fun t ht ε hε => ?_) (fun t ht ε hε => ?_)
      (fun t ht hn u hu hut => ?_) a ha
    · obtain ⟨d1, d2, d3, -⟩ := lower_slopes hv hh 1 (h / v) ((1 + v * h) / h ^ 2) 0 0 ht
      have Fp := (U.chance t ht).ne'
      have t0 : t ≠ 0 := ne_of_gt ht
      refine (((d1.div_const (v * h)).add d1).sub ((d2.mul d3).div d1 Fp)).congr_deriv ?_
      simp only [Pi.mul_apply]
      generalize 1 - pas v h t = F at Fp ⊢
      generalize h / v - pasUp v h t = M
      generalize (1 + v * h) / h ^ 2 - pasDown v h t = K
      generalize pasDens v h t = f
      field_simp; ring
    · have lim : Tendsto (fun u => -(h / v - pasUp v h u) * (1 / t)) atTop (𝓝 0) := lim_to ((t1.const_sub (h / v)).neg.mul_const (1 / t)) (by ring)
      obtain ⟨u, hu, hN⟩ := near_of le_rfl lim (eventually_ge_atTop t) hε
      have ht0 : 0 < t := ht
      have hu0 : 0 < u := ht0.trans_le hu
      refine ⟨u, hu0, hu, hN.trans ?_⟩
      have Fp := U.chance u hu0
      have m1 := U.mean u hu0
      have m2 := U.other u hu0
      have M0 : 0 ≤ h / v - pasUp v h u := (mul_pos hu0 Fp).le.trans m1
      have h1 : (h / v - pasUp v h u) * ((1 + v * h) / h ^ 2 - pasDown v h u) / (1 - pas v h u) ≤ (h / v - pasUp v h u) * (1 / t) := by
        rw [mul_div_assoc]; refine mul_le_mul_of_nonneg_left ?_ M0
        refine (div_le_div_of_nonneg_right m2 Fp.le).trans ?_
        rw [div_right_comm, div_self Fp.ne']; exact one_div_le_one_div_of_le ht0 hu
      have h2 : 0 ≤ (1 - pas v h u) / (v * h) := by positivity
      unfold mixed; linarith
    · have lim : Tendsto (fun a => mixed v h (1 - pas v h a) (h / v - pasUp v h a) ((1 + v * h) / h ^ 2 - pasDown v h a)) (𝓝[>] 0) (𝓝 0) := by
        refine lim_to ((((z0.const_sub 1).div_const (v * h)).add (z0.const_sub 1)).sub (((z1.const_sub (h / v)).mul (z2.const_sub ((1 + v * h) / h ^ 2))).div (z0.const_sub 1) (by norm_num))) ?_
        field_simp; ring
      obtain ⟨u, hu, hN⟩ := near_of le_rfl lim (Ioo_mem_nhdsGT ht : ∀ᶠ u in 𝓝[>] (0 : ℝ), u ∈ Ioo 0 t) hε
      exact ⟨u, hu.1, hu.2.le, hN⟩
    · have ft := pasDens_pos (v := v) hh ht
      have fu := pasDens_pos (v := v) hh hu
      have h1 := r3 hu ht hut
      simp only at h1
      have h2 : 1 / (v * h) - ((h / v - pasUp v h t) / (1 - pas v h t) - t) * (1 / t - ((1 + v * h) / h ^ 2 - pasDown v h t) / (1 - pas v h t)) < 0 := by
        by_contra hc; have := mul_nonneg ft.le (not_lt.1 hc); linarith
      have := mul_nonpos_of_nonneg_of_nonpos fu.le (show 1 / (v * h) - ((h / v - pasUp v h u) / (1 - pas v h u) - u) * (1 / u - ((1 + v * h) / h ^ 2 - pasDown v h u) / (1 - pas v h u)) ≤ 0 by linarith)
      linarith

/-! ## The second claim -/

/-- The second claim: the lower end comes down to 0, where it holds. -/
lemma second_claim {F0 M0 K0 Q0 : ℝ} {J : Set ℝ} (hv : 0 < v) (hh : 0 < h) (U : Upper v h J F0 M0 K0) (F0p : 0 < F0) (oJ : J.OrdConnected) (low : ∀ t ∈ J, Ioc 0 t ⊆ J)
    (start : ∀ t ∈ J, ∀ ε > 0, ∃ u ∈ J, t ≤ u ∧ -ε ≤ (K0 - pasDown v h u) + (F0 - pas v h u) / h ^ 2 - h ^ 2 * (Q0 - pasDown2 v h u)) (stop : 0 ≤ bendH h F0 K0 Q0) : ∀ a ∈ J, 0 ≤ bendH h (F0 - pas v h a) (K0 - pasDown v h a) (Q0 - pasDown2 v h a) := by
  obtain ⟨-, r2, -⟩ := lower_fall hv hh U
  obtain ⟨z0, z1, z2, z3, z4⟩ := at_zero (v := v) hh
  have h2p : 0 < h ^ 2 := by positivity
  refine down_then_up (N' := fun a => -(pasDens v h a * (1 / a + 1 / h ^ 2 - h ^ 2 * (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) ^ 2))) oJ (fun t ht => ?_) (fun t ht ε hε => ?_) (fun t ht ε hε => ?_) (fun t ht hn u hu hut => ?_)
  · obtain ⟨d1, -, d3, -, d5⟩ := lower_slopes hv hh F0 M0 K0 0 Q0 (U.above t ht)
    have Fp := (U.chance t ht).ne'
    have t0 := (U.above t ht).ne'
    have hh' := hh.ne'
    refine ((d3.add (d1.div_const (h ^ 2))).sub ((d5.sub ((d3.pow 2).div d1 Fp)).const_mul (h ^ 2))).congr_deriv ?_
    simp only [Pi.pow_apply]; push_cast
    generalize F0 - pas v h t = F at Fp ⊢
    generalize K0 - pasDown v h t = K
    generalize pasDens v h t = f
    field_simp; ring
  · obtain ⟨u, hu, h1, h2⟩ := start t ht ε hε
    refine ⟨u, hu, h1, h2.trans ?_⟩
    have := mul_nonneg (sq_nonneg h) (div_nonneg (sq_nonneg (K0 - pasDown v h u)) (U.chance u hu).le)
    unfold bendH; linarith
  · have lim : Tendsto (fun a => bendH h (F0 - pas v h a) (K0 - pasDown v h a) (Q0 - pasDown2 v h a)) (𝓝[>] 0) (𝓝 (bendH h F0 K0 Q0)) := by
      have e : bendH h F0 K0 Q0 = bendH h (F0 - 0) (K0 - 0) (Q0 - 0) := by simp only [sub_zero]
      rw [e]
      exact ((z2.const_sub K0).add ((z0.const_sub F0).div_const (h ^ 2))).sub (((z4.const_sub Q0).sub (((z2.const_sub K0).pow 2).div (z0.const_sub F0) (by simpa using F0p.ne'))).const_mul (h ^ 2))
    obtain ⟨u, hu, hN⟩ := near_of stop lim (Ioo_mem_nhdsGT (U.above t ht) : ∀ᶠ u in 𝓝[>] (0 : ℝ), u ∈ Ioo 0 t) hε
    exact ⟨u, low t ht ⟨hu.1, hu.2.le⟩, hu.2.le, hN⟩
  · have ht0 := U.above t ht
    have hu0 := U.above u hu
    have ft := pasDens_pos (v := v) hh ht0
    have fu := pasDens_pos (v := v) hh hu0
    have h1 := r2 hu ht hut
    simp only at h1
    have h2 : 1 / t + 1 / h ^ 2 - h ^ 2 * (1 / t - (K0 - pasDown v h t) / (F0 - pas v h t)) ^ 2 < 0 := by
      by_contra hc; have := mul_nonneg ft.le (not_lt.1 hc); linarith
    revert h1 h2
    generalize 1 / t - (K0 - pasDown v h t) / (F0 - pas v h t) = η
    generalize 1 / u - (K0 - pasDown v h u) / (F0 - pas v h u) = ζ
    intro h1 h2
    have h3 : 1 + t / h ^ 2 < h ^ 2 * (η ^ 2 * t) := by
      have := mul_lt_mul_of_pos_right h2 ht0
      have e : (1 / t + 1 / h ^ 2 - h ^ 2 * η ^ 2) * t = 1 + t / h ^ 2 - h ^ 2 * (η ^ 2 * t) := by field_simp
      rw [e] at this; linarith
    have h4 : u / h ^ 2 ≤ t / h ^ 2 := div_le_div_of_nonneg_right hut h2p.le
    have h5 := mul_le_mul_of_nonneg_left h1 h2p.le
    have h6 : (1 / u + 1 / h ^ 2 - h ^ 2 * ζ ^ 2) * u ≤ 0 := by
      have e : (1 / u + 1 / h ^ 2 - h ^ 2 * ζ ^ 2) * u = 1 + u / h ^ 2 - h ^ 2 * (ζ ^ 2 * u) := by field_simp
      rw [e]; linarith
    have h7 : 1 / u + 1 / h ^ 2 - h ^ 2 * ζ ^ 2 ≤ 0 := by by_contra hc; have := mul_pos (not_le.1 hc) hu0; linarith
    have := mul_nonpos_of_nonneg_of_nonpos fu.le h7
    linarith

end Surpyval.GammaBetaGompertzPassageClaims
