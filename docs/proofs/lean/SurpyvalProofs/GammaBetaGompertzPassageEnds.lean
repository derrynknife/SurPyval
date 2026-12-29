import SurpyvalProofs.GammaBetaGompertzPassage

/-!
# Four inequalities for a range of ages of an InverseGaussian

`docs/proofs/gamma_beta_gompertz.rst`, the proof of Theorem 13: (U1), (U2), (D1) and (D2), with their denominators taken to the other side. `F` is the chance of the range, `M` and `K` the integrals of `x f` and `f / x` over it, so that the page's `m` is `M / F`, `κ` is `K / F` and `ρ` is `F / f`.
-/

open Real Set Filter Topology

namespace Surpyval.GammaBetaGompertzPassageEnds

open GammaBetaGompertzPassage

/-- `I ≤ F² / g` where `g > 0`, if both sides are 0 at the start and the right one changes at least as fast from there while `g > 0`. -/
lemma outrun {F I g F' I' g' : ℝ → ℝ} {s z : ℝ} (hsz : s < z) (dF : ∀ t ∈ Icc s z, HasDerivAt F (F' t) t) (dI : ∀ t ∈ Icc s z, HasDerivAt I (I' t) t) (dg : ∀ t ∈ Icc s z, HasDerivAt g (g' t) t) (F0 : F s = 0) (I0 : I s = 0)
    (Fp : ∀ t ∈ Ioc s z, 0 < F t) (Ip : ∀ t ∈ Icc s z, 0 ≤ I' t) (g0 : 0 < g s) (step : ∀ t ∈ Ioo s z, 0 < g t → I' t * g t ^ 2 ≤ 2 * F t * F' t * g t - F t ^ 2 * g' t) : I z * g z ≤ F z ^ 2 := by
  have I_nonneg : ∀ t ∈ Icc s z, 0 ≤ I t := fun t ht => by
    have m : MonotoneOn I (Icc s z) := monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun t ht => (dI t ht).continuousAt.continuousWithinAt) (fun t ht => (dI t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
      rw [(dI t (interior_subset ht)).deriv]; exact Ip t (interior_subset ht)
    rw [← I0]; exact m (left_mem_Icc.2 hsz.le) ht ht.1
  by_contra hlt
  rw [not_le] at hlt
  set Y : ℝ → ℝ := fun t => F t ^ 2 - I t * g t with hY
  have cY : ContinuousOn Y (Icc s z) := fun t ht => (((dF t ht).continuousAt.pow 2).sub ((dI t ht).continuousAt.mul (dg t ht).continuousAt)).continuousWithinAt
  have Yz : Y z < 0 := by simp only [hY]; linarith
  have Ys : Y s = 0 := by simp only [hY]; rw [F0, I0]; ring
  -- the last place before `z` at which it holds
  set A := Icc s z ∩ Y ⁻¹' Ici 0 with hA
  have cA : IsCompact A := isCompact_Icc.of_isClosed_subset (cY.preimage_isClosed_of_isClosed isClosed_Icc isClosed_Ici) inter_subset_left
  have nA : A.Nonempty := ⟨s, ⟨le_rfl, hsz.le⟩, by simp [Ys]⟩
  obtain ⟨u, hu, hmax⟩ := cA.exists_isGreatest nA
  have Yu : 0 ≤ Y u := hu.2
  have uz : u < z := lt_of_le_of_ne hu.1.2 fun h => by rw [h] at Yu; linarith
  have after : ∀ t ∈ Ioc u z, Y t < 0 := fun t ht => by
    by_contra h
    exact absurd (hmax ⟨⟨hu.1.1.trans ht.1.le, ht.2⟩, not_lt.1 h⟩) (not_le.2 ht.1)
  have Yu0 : Y u = 0 := by
    refine le_antisymm ?_ Yu
    have : Tendsto Y (𝓝[>] u) (𝓝 (Y u)) := (((dF u hu.1).continuousAt.pow 2).sub ((dI u hu.1).continuousAt.mul (dg u hu.1).continuousAt)).tendsto.mono_left nhdsWithin_le_nhds
    exact le_of_tendsto this (by filter_upwards [Ioo_mem_nhdsGT uz] with t ht using (after t ⟨ht.1, ht.2.le⟩).le)
  have pos_of : ∀ t ∈ Icc s z, 0 < I t * g t → 0 < g t := fun t ht h => (pos_iff_pos_of_mul_pos h).1 (lt_of_le_of_ne (I_nonneg t ht) fun h' => by rw [← h', zero_mul] at h; exact lt_irrefl _ h)
  have gp : ∀ t ∈ Icc u z, 0 < g t := fun t ht => by
    have hts : t ∈ Icc s z := ⟨hu.1.1.trans ht.1, ht.2⟩
    rcases eq_or_lt_of_le ht.1 with h | h
    · rcases eq_or_lt_of_le hu.1.1 with h' | h'
      · rw [← h, ← h']; exact g0
      · refine pos_of t hts ?_
        rw [← h]
        have := pow_pos (Fp u ⟨h', hu.1.2⟩) 2
        simp only [hY] at Yu0; linarith
    · refine pos_of t hts ?_
      have := after t ⟨h, ht.2⟩; simp only [hY] at this; nlinarith [sq_nonneg (F t)]
  -- from there on `F² / g - I` rises
  have sub : Icc u z ⊆ Icc s z := Icc_subset_Icc_left hu.1.1
  have dJ : ∀ t ∈ Icc u z, HasDerivAt (fun t => F t ^ 2 / g t - I t) ((2 * F t * F' t * g t - F t ^ 2 * g' t) / g t ^ 2 - I' t) t := fun t ht => by
    refine ((((dF t (sub ht)).pow 2).div (dg t (sub ht)) (gp t ht).ne').sub (dI t (sub ht))).congr_deriv ?_
    simp only [Pi.pow_apply]; push_cast; ring
  have m : MonotoneOn (fun t => F t ^ 2 / g t - I t) (Icc u z) := monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun t ht => (dJ t ht).continuousAt.continuousWithinAt) (fun t ht => (dJ t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
    have ht' := interior_subset ht
    rw [(dJ t ht').deriv, sub_nonneg, le_div_iff₀ (pow_pos (gp t ht') 2)]
    rw [interior_Icc] at ht
    exact step t ⟨hu.1.1.trans_lt ht.1, ht.2⟩ (gp t ht')
  have h1 := m (left_mem_Icc.2 uz.le) (right_mem_Icc.2 uz.le) uz.le
  simp only at h1
  have e : F u ^ 2 / g u - I u = 0 := by
    have := (gp u (left_mem_Icc.2 uz.le)).ne'
    simp only [hY] at Yu0
    rw [show F u ^ 2 = I u * g u by linarith]; field_simp; ring
  rw [e, sub_nonneg, le_div_iff₀ (gp z (right_mem_Icc.2 uz.le))] at h1
  linarith

/-- The quadratic of the page, `1 - ρ D + ρ² / 4 z² ≥ 0`, with the density taken to the other side. -/
lemma quadratic {f F D z : ℝ} (hf : 0 < f) (hF : 0 < F) (hz : 0 < z) (h : 1 / z < D → F * D ≤ f) : 0 ≤ f ^ 2 - F * f * D + F ^ 2 / (4 * z ^ 2) := by
  rcases lt_or_ge (1 / z) D with h1 | h1
  · have h2 := mul_le_mul_of_nonneg_left (h h1) hf.le
    have : 0 ≤ F ^ 2 / (4 * z ^ 2) := by positivity
    nlinarith
  · have h2 := mul_le_mul_of_nonneg_left h1 (mul_pos hF hf).le
    have e : f ^ 2 - F * f * (1 / z) + F ^ 2 / (4 * z ^ 2) = (f - F / (2 * z)) ^ 2 := by field_simp; ring
    nlinarith [sq_nonneg (f - F / (2 * z))]

section

variable {v h : ℝ}

/-- The chance of a range that is not empty is above 0. -/
lemma pas_lt (hv : 0 < v) (hh : 0 < h) {a b : ℝ} (ha : 0 < a) (hab : a < b) : pas v h a < pas v h b := by
  have m : StrictMonoOn (pas v h) (Ioi 0) := strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun x hx => (slope_age hv hh hx).1.continuousAt.continuousWithinAt) fun x hx => by
    rw [interior_Ioi] at hx; rw [(slope_age hv hh hx).1.deriv]; exact pasDens_pos hh hx
  exact m (mem_Ioi.2 ha) (mem_Ioi.2 (ha.trans hab)) hab

/-- What the density at an end bounds: with `X' ≥ c f` on the way, `c F ≤ X(b) - X(a)`. -/
lemma carried (hv : 0 < v) (hh : 0 < h) {a b c : ℝ} (ha : 0 < a) (hab : a ≤ b) {X X' : ℝ → ℝ} (dX : ∀ x ∈ Icc a b, HasDerivAt X (X' x) x) (hX : ∀ x ∈ Icc a b, c * pasDens v h x ≤ X' x) : c * (pas v h b - pas v h a) ≤ X b - X a := by
  have d : ∀ x ∈ Icc a b, HasDerivAt (fun x => X x - c * pas v h x) (X' x - c * pasDens v h x) x := fun x hx => (dX x hx).sub ((slope_age hv hh (ha.trans_le hx.1)).1.const_mul c)
  have m : MonotoneOn (fun x => X x - c * pas v h x) (Icc a b) := monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => by
    rw [(d x (interior_subset hx)).deriv]; linarith [hX x (interior_subset hx)]
  have := m (left_mem_Icc.2 hab) (right_mem_Icc.2 hab) hab
  simp only at this; linarith

/-- The slope of `x f`, and of `x² f`. -/
lemma slope_first {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x => x * pasDens v h x) (pasDens v h x * (h ^ 2 / (2 * x) - v ^ 2 * x / 2 - 1 / 2)) x :=
  ((hasDerivAt_id x).mul (slope_dens hx)).congr_deriv (by simp only [id]; field_simp; ring)

lemma slope_second {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x => x ^ 2 * pasDens v h x) (pasDens v h x * (h ^ 2 / 2 - v ^ 2 * x ^ 2 / 2 + x / 2)) x :=
  (((hasDerivAt_id x).pow 2).mul (slope_dens hx)).congr_deriv (by simp only [id, Pi.pow_apply]; push_cast; field_simp; ring)

variable (hv : 0 < v) (hh : 0 < h) {a b : ℝ} (ha : 0 < a) (hab : a < b)

include hv hh ha hab

/-- **(U1)** of the proof of Theorem 13 in gamma_beta_gompertz.rst: `(b - m) (1 / ρ + 1 / 2 b) ≤ 1`, with `f` at `b`. -/
theorem end_up_one : (b * (pas v h b - pas v h a) - (pasUp v h b - pasUp v h a)) * (pasDens v h b + (pas v h b - pas v h a) / (2 * b)) ≤ (pas v h b - pas v h a) ^ 2 := by
  have p : ∀ t ∈ Icc a b, 0 < t := fun t ht => ha.trans_le ht.1
  refine outrun (F := fun t => pas v h t - pas v h a) (I := fun t => t * (pas v h t - pas v h a) - (pasUp v h t - pasUp v h a)) (g := fun t => pasDens v h t + (pas v h t - pas v h a) / (2 * t)) (F' := pasDens v h) (I' := fun t => pas v h t - pas v h a)
    (g' := fun t => pasDens v h t * (h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2 - 3 / (2 * t)) + (pasDens v h t / (2 * t) - (pas v h t - pas v h a) / (2 * t ^ 2))) hab (fun t ht => ?_) (fun t ht => ?_) (fun t ht => ?_) (by simp) (by simp) (fun t ht => ?_) (fun t ht => ?_) ?_ (fun t ht hg => ?_)
  · exact (slope_age hv hh (p t ht)).1.sub_const _
  · obtain ⟨d1, d2, -⟩ := slope_age hv hh (p t ht)
    exact (((hasDerivAt_id t).mul (d1.sub_const (pas v h a))).sub (d2.sub_const (pasUp v h a))).congr_deriv (by simp only [id]; ring)
  · have t0 := p t ht
    refine ((slope_dens t0).add (((slope_age hv hh t0).1.sub_const (pas v h a)).div ((hasDerivAt_id t).const_mul 2) (by simp only [id]; positivity))).congr_deriv ?_
    simp only [id]; field_simp
  · exact sub_pos.2 (pas_lt hv hh ha ht.1)
  · rcases eq_or_lt_of_le ht.1 with h' | h'
    · rw [← h', sub_self]
    · exact (sub_pos.2 (pas_lt hv hh ha h')).le
  · simpa using pasDens_pos hh ha
  · have t0 : 0 < t := ha.trans ht.1
    have hF := sub_pos.2 (pas_lt hv hh ha ht.1)
    have hf := pasDens_pos (v := v) hh t0
    set F := pas v h t - pas v h a with hFd
    set f := pasDens v h t with hfd
    have q := quadratic (D := h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2 - 1 / t) hf hF t0 fun hD => by
      -- `F (t D + 1 / 2) ≤ t f`
      have c := carried hv hh ha ht.1.le (c := h ^ 2 / (2 * t) - v ^ 2 * t / 2 - 1 / 2) (X := fun x => x * pasDens v h x) (fun x hx => slope_first (ha.trans_le hx.1)) fun x hx => by
        have x0 : 0 < x := ha.trans_le hx.1
        rw [mul_comm]; refine mul_le_mul_of_nonneg_left ?_ (pasDens_pos hh x0).le
        have h1 : h ^ 2 / (2 * t) ≤ h ^ 2 / (2 * x) := div_le_div_of_nonneg_left (sq_nonneg h) (by linarith) (by linarith [hx.2])
        have h2 := mul_le_mul_of_nonneg_left hx.2 (sq_nonneg v)
        linarith

      have fa := mul_pos ha (pasDens_pos (v := v) hh ha)
      have e : (h ^ 2 / (2 * t) - v ^ 2 * t / 2 - 1 / 2) * F = t * (F * (h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2 - 1 / t)) + F / 2 := by field_simp; ring
      rw [← hFd, e, ← hfd] at c
      have : t * (F * (h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2 - 1 / t)) ≤ t * f := by linarith
      exact le_of_mul_le_mul_left this t0
    have e : 2 * F * f * (f + F / (2 * t)) - F ^ 2 * (f * (h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2 - 3 / (2 * t)) + (f / (2 * t) - F / (2 * t ^ 2))) - F * (f + F / (2 * t)) ^ 2 = F * (f ^ 2 - F * f * (h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2 - 1 / t) + F ^ 2 / (4 * t ^ 2)) := by field_simp; ring
    have := mul_nonneg hF.le q
    linarith

/-- **(U2)** of the proof of Theorem 13 in gamma_beta_gompertz.rst: `(κ - 1 / b) (b² / ρ - b / 2) ≤ 1`, with `f` at `b`. -/
theorem end_up_two : ((pasDown v h b - pasDown v h a) - (pas v h b - pas v h a) / b) * (b ^ 2 * pasDens v h b - b * (pas v h b - pas v h a) / 2) ≤ (pas v h b - pas v h a) ^ 2 := by
  have p : ∀ t ∈ Icc a b, 0 < t := fun t ht => ha.trans_le ht.1
  refine outrun (F := fun t => pas v h t - pas v h a) (I := fun t => (pasDown v h t - pasDown v h a) - (pas v h t - pas v h a) / t) (g := fun t => t ^ 2 * pasDens v h t - t * (pas v h t - pas v h a) / 2) (F' := pasDens v h) (I' := fun t => (pas v h t - pas v h a) / t ^ 2)
    (g' := fun t => pasDens v h t * (h ^ 2 / 2 - v ^ 2 * t ^ 2 / 2 + t / 2) - ((pas v h t - pas v h a) + t * pasDens v h t) / 2) hab (fun t ht => ?_) (fun t ht => ?_) (fun t ht => ?_) (by simp) (by simp) (fun t ht => ?_) (fun t ht => ?_) ?_ (fun t ht hg => ?_)
  · exact (slope_age hv hh (p t ht)).1.sub_const _
  · have t0 := p t ht
    obtain ⟨d1, -, d3, -⟩ := slope_age hv hh t0
    refine ((d3.sub_const (pasDown v h a)).sub ((d1.sub_const (pas v h a)).div (hasDerivAt_id t) t0.ne')).congr_deriv ?_
    simp only [id]; field_simp; ring
  · have t0 := p t ht
    refine ((slope_second t0).sub (((hasDerivAt_id t).mul ((slope_age hv hh t0).1.sub_const (pas v h a))).div_const 2)).congr_deriv ?_
    simp only [id]; ring
  · exact sub_pos.2 (pas_lt hv hh ha ht.1)
  · rcases eq_or_lt_of_le ht.1 with h' | h'
    · rw [← h', sub_self, zero_div]
    · exact (div_pos (sub_pos.2 (pas_lt hv hh ha h')) (pow_pos (ha.trans h') 2)).le
  · have := pasDens_pos (v := v) hh ha
    simp only [sub_self, mul_zero, zero_div, sub_zero]; positivity
  · have t0 : 0 < t := ha.trans ht.1
    have hF := sub_pos.2 (pas_lt hv hh ha ht.1)
    have hf := pasDens_pos (v := v) hh t0
    set F := pas v h t - pas v h a with hFd
    set f := pasDens v h t with hfd
    have q := quadratic (D := h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2) hf hF t0 fun hD => by
      have c := carried hv hh ha ht.1.le (c := h ^ 2 / 2 - v ^ 2 * t ^ 2 / 2) (X := fun x => x ^ 2 * pasDens v h x) (fun x hx => slope_second (ha.trans_le hx.1)) fun x hx => by
        have x0 : 0 < x := ha.trans_le hx.1
        rw [mul_comm]; refine mul_le_mul_of_nonneg_left ?_ (pasDens_pos hh x0).le
        have h2 := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ x0.le hx.2 2) (sq_nonneg v)
        linarith

      have fa := mul_pos (pow_pos ha 2) (pasDens_pos (v := v) hh ha)
      have e : (h ^ 2 / 2 - v ^ 2 * t ^ 2 / 2) * F = t ^ 2 * (F * (h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2)) := by field_simp
      rw [← hFd, e, ← hfd] at c
      have : t ^ 2 * (F * (h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2)) ≤ t ^ 2 * f := by linarith
      exact le_of_mul_le_mul_left this (pow_pos t0 2)
    have e : 2 * F * f * (t ^ 2 * f - t * F / 2) - F ^ 2 * (f * (h ^ 2 / 2 - v ^ 2 * t ^ 2 / 2 + t / 2) - (F + t * f) / 2) - F / t ^ 2 * (t ^ 2 * f - t * F / 2) ^ 2 = t ^ 2 * F * (f ^ 2 - F * f * (h ^ 2 / (2 * t ^ 2) - v ^ 2 / 2) + F ^ 2 / (4 * t ^ 2)) := by field_simp; ring
    have := mul_nonneg (mul_pos (pow_pos t0 2) hF).le q
    linarith

end

end Surpyval.GammaBetaGompertzPassageEnds
