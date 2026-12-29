import SurpyvalProofs.GammaBetaGompertzPassageLower

/-!
# How the chance of a range of an InverseGaussian bends

`docs/proofs/gamma_beta_gompertz.rst`, the proof of Theorem 13, "What they say of an end that moves out" and "The three claims", for a range with two ends above 0 and for one without an upper end.
-/

open Real Set Filter Topology

namespace Surpyval.GammaBetaGompertzPassageBends

open DirectSpacingsLaw DirectSpacingsFit GammaBetaGompertzPassage GammaBetaGompertzPassageEnds GammaBetaGompertzPassageLower

/-- What starts at 0 or above, rises first and then falls, if at all, and ends at 0 or above is nowhere below 0. -/
lemma up_then_down {N N' : ℝ → ℝ} {J : Set ℝ} (hJ : J.OrdConnected) (d : ∀ t ∈ J, HasDerivAt N (N' t) t) (start : ∀ t ∈ J, ∀ ε > 0, ∃ u ∈ J, u ≤ t ∧ -ε ≤ N u) (stop : ∀ t ∈ J, ∀ ε > 0, ∃ u ∈ J, t ≤ u ∧ -ε ≤ N u)
    (once : ∀ t ∈ J, N' t < 0 → ∀ u ∈ J, t ≤ u → N' u ≤ 0) : ∀ t ∈ J, 0 ≤ N t := by
  intro t ht
  refine le_of_forall_pos_le_add fun ε hε => ?_
  by_cases hc : ∃ s ∈ J, s ≤ t ∧ N' s < 0
  · obtain ⟨s, hs, hst, hneg⟩ := hc
    obtain ⟨u, hu, htu, hN⟩ := stop t ht ε hε
    have sub : Icc t u ⊆ J := hJ.out ht hu
    have m : AntitoneOn N (Icc t u) := antitoneOn_of_deriv_nonpos (convex_Icc _ _) (fun x hx => (d x (sub hx)).continuousAt.continuousWithinAt) (fun x hx => (d x (sub (interior_subset hx))).differentiableAt.differentiableWithinAt) fun x hx => by
      have hx' := interior_subset hx
      rw [(d x (sub hx')).deriv]; exact once s hs hneg x (sub hx') (hst.trans hx'.1)
    have := m (left_mem_Icc.2 htu) (right_mem_Icc.2 htu) htu
    linarith
  · push Not at hc
    obtain ⟨u, hu, hut, hN⟩ := start t ht ε hε
    have sub : Icc u t ⊆ J := hJ.out hu ht
    have m : MonotoneOn N (Icc u t) := monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun x hx => (d x (sub hx)).continuousAt.continuousWithinAt) (fun x hx => (d x (sub (interior_subset hx))).differentiableAt.differentiableWithinAt) fun x hx => by
      have hx' := interior_subset hx
      rw [(d x (sub hx')).deriv]; exact hc x (sub hx') hx'.2
    have := m (left_mem_Icc.2 hut) (right_mem_Icc.2 hut) hut
    linarith

/-- The same for an end that moves down. -/
lemma down_then_up {N N' : ℝ → ℝ} {J : Set ℝ} (hJ : J.OrdConnected) (d : ∀ t ∈ J, HasDerivAt N (N' t) t) (start : ∀ t ∈ J, ∀ ε > 0, ∃ u ∈ J, t ≤ u ∧ -ε ≤ N u) (stop : ∀ t ∈ J, ∀ ε > 0, ∃ u ∈ J, u ≤ t ∧ -ε ≤ N u)
    (once : ∀ t ∈ J, 0 < N' t → ∀ u ∈ J, u ≤ t → 0 ≤ N' u) : ∀ t ∈ J, 0 ≤ N t := by
  intro t ht
  have hK : ((fun x : ℝ => -x) ⁻¹' J).OrdConnected := ⟨fun x hx y hy z hz => hJ.out hy hx ⟨neg_le_neg hz.2, neg_le_neg hz.1⟩⟩
  have res := up_then_down (N := fun x => N (-x)) (N' := fun x => -N' (-x)) hK (fun x hx => ((d _ hx).comp x (hasDerivAt_neg x)).congr_deriv (by ring)) (fun x hx ε hε => by
      obtain ⟨u, hu, h1, h2⟩ := start _ hx ε hε
      exact ⟨-u, by simpa using hu, by linarith, by simpa using h2⟩) (fun x hx ε hε => by
      obtain ⟨u, hu, h1, h2⟩ := stop _ hx ε hε
      exact ⟨-u, by simpa using hu, by linarith, by simpa using h2⟩) (fun x hx hn u hu hxu => by
      have := once _ hx (by linarith) _ hu (by linarith); linarith) (-t) (by simpa using ht)
  simpa using res

/-- From a limit. -/
lemma near_of {N : ℝ → ℝ} {l : Filter ℝ} [l.NeBot] {y : ℝ} (hy : 0 ≤ y) (lim : Tendsto N l (𝓝 y)) {P : ℝ → Prop} (hP : ∀ᶠ u in l, P u) {ε : ℝ} (hε : 0 < ε) : ∃ u, P u ∧ -ε ≤ N u := by
  obtain ⟨u, h1, h2⟩ := (hP.and (lim.eventually (lt_mem_nhds (by linarith : -ε < y)))).exists
  exact ⟨u, h1, h2.le⟩

section Finite

variable {v h : ℝ}

/-- The integrals of the five functions over the range from `a` to `b`. -/
noncomputable def F (v h a b : ℝ) : ℝ := pas v h b - pas v h a
noncomputable def M (v h a b : ℝ) : ℝ := pasUp v h b - pasUp v h a
noncomputable def K (v h a b : ℝ) : ℝ := pasDown v h b - pasDown v h a
noncomputable def M2 (v h a b : ℝ) : ℝ := pasUp2 v h b - pasUp2 v h a
noncomputable def K2 (v h a b : ℝ) : ℝ := pasDown2 v h b - pasDown2 v h a

variable (hv : 0 < v) (hh : 0 < h)

include hv hh

lemma F_pos {a b : ℝ} (ha : 0 < a) (hab : a < b) : 0 < F v h a b := sub_pos.2 (pas_lt hv hh ha hab)

/-- The mean of the age, and that of one over it, are in the range. -/
lemma means {a b : ℝ} (ha : 0 < a) (hab : a < b) : a * F v h a b ≤ M v h a b ∧ M v h a b ≤ b * F v h a b ∧ F v h a b / b ≤ K v h a b ∧ K v h a b ≤ F v h a b / a := by
  have b0 := ha.trans hab
  have p : ∀ x ∈ Icc a b, 0 < x := fun x hx => ha.trans_le hx.1
  have f0 : ∀ x ∈ Icc a b, 0 ≤ pasDens v h x := fun x hx => (pasDens_pos hh (p x hx)).le
  have c1 := carried hv hh ha hab.le (c := a) (X := pasUp v h) (fun x hx => (slope_age hv hh (p x hx)).2.1) fun x hx => mul_le_mul_of_nonneg_right hx.1 (f0 x hx)
  have c2 := carried hv hh ha hab.le (c := -b) (X := fun x => -pasUp v h x) (fun x hx => (slope_age hv hh (p x hx)).2.1.neg) fun x hx => by have := mul_le_mul_of_nonneg_right hx.2 (f0 x hx); linarith
  have c3 := carried hv hh ha hab.le (c := 1 / b) (X := pasDown v h) (fun x hx => (slope_age hv hh (p x hx)).2.2.1) fun x hx => by
    have := mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le (p x hx) hx.2) (f0 x hx)
    have e := div_eq_mul_one_div (pasDens v h x) x
    linarith
  have c4 := carried hv hh ha hab.le (c := -(1 / a)) (X := fun x => -pasDown v h x) (fun x hx => (slope_age hv hh (p x hx)).2.2.1.neg) fun x hx => by
    have := mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le ha hx.1) (f0 x hx)
    have e := div_eq_mul_one_div (pasDens v h x) x
    linarith
  unfold F M K
  rw [div_eq_mul_one_div, div_eq_mul_one_div _ a]
  refine ⟨c1, by linarith, by linarith, by linarith⟩

/-- `m = M / F` and `κ = K / F` move with the upper end. -/
lemma upper_slopes {a t : ℝ} (ha : 0 < a) (ht : a < t) : HasDerivAt (F v h a) (pasDens v h t) t ∧ HasDerivAt (M v h a) (t * pasDens v h t) t ∧ HasDerivAt (K v h a) (pasDens v h t / t) t ∧ HasDerivAt (M2 v h a) (t ^ 2 * pasDens v h t) t ∧ HasDerivAt (K2 v h a) (pasDens v h t / t ^ 2) t := by
  obtain ⟨d1, d2, d3, d4, d5⟩ := slope_age hv hh (ha.trans ht)
  exact ⟨d1.sub_const _, d2.sub_const _, d3.sub_const _, d4.sub_const _, d5.sub_const _⟩

/-- What (U1) says of an end that moves out: `(b - m)² / b` rises. With (U2), `(b - m) (κ - 1 / b)` rises. -/
lemma upper_rise {a : ℝ} (ha : 0 < a) : MonotoneOn (fun t => (t - M v h a t / F v h a t) ^ 2 / t) (Ioi a) ∧ MonotoneOn (fun t => (t - M v h a t / F v h a t) * (K v h a t / F v h a t - 1 / t)) (Ioi a) := by
  have all : ∀ t ∈ Ioi a, 0 ≤ t - M v h a t / F v h a t ∧ 0 ≤ K v h a t / F v h a t - 1 / t ∧ (t - M v h a t / F v h a t) * (pasDens v h t / F v h a t + 1 / (2 * t)) ≤ 1 ∧ (K v h a t / F v h a t - 1 / t) * (t ^ 2 * (pasDens v h t / F v h a t) - t / 2) ≤ 1 := fun t ht => by
    have t0 : 0 < t := ha.trans ht
    have Fp := F_pos hv hh ha ht
    obtain ⟨-, m2, m3, -⟩ := means hv hh ha ht
    have u1 := end_up_one hv hh ha ht
    have u2 := end_up_two hv hh ha ht
    refine ⟨by rw [sub_nonneg, div_le_iff₀ Fp]; exact m2, by rw [sub_nonneg, div_le_div_iff₀ t0 Fp, one_mul]; rw [div_le_iff₀ t0] at m3; exact m3, ?_, ?_⟩
    · have e : (t - M v h a t / F v h a t) * (pasDens v h t / F v h a t + 1 / (2 * t)) = (t * F v h a t - M v h a t) * (pasDens v h t + F v h a t / (2 * t)) / F v h a t ^ 2 := by field_simp
      rw [e, div_le_one (pow_pos Fp 2)]; exact u1
    · have e : (K v h a t / F v h a t - 1 / t) * (t ^ 2 * (pasDens v h t / F v h a t) - t / 2) = (K v h a t - F v h a t / t) * (t ^ 2 * pasDens v h t - t * F v h a t / 2) / F v h a t ^ 2 := by field_simp
      rw [e, div_le_one (pow_pos Fp 2)]; exact u2
  have dm : ∀ t ∈ Ioi a, HasDerivAt (fun t => t - M v h a t / F v h a t) (1 - (t - M v h a t / F v h a t) * (pasDens v h t / F v h a t)) t := fun t ht => by
    obtain ⟨d1, d2, -⟩ := upper_slopes hv hh ha ht
    have Fp := (F_pos hv hh ha ht).ne'
    refine ((hasDerivAt_id t).sub (d2.div d1 Fp)).congr_deriv ?_
    field_simp
  have dk : ∀ t ∈ Ioi a, HasDerivAt (fun t => K v h a t / F v h a t - 1 / t) (1 / t ^ 2 - (K v h a t / F v h a t - 1 / t) * (pasDens v h t / F v h a t)) t := fun t ht => by
    obtain ⟨d1, -, d3, -⟩ := upper_slopes hv hh ha ht
    have Fp := (F_pos hv hh ha ht).ne'
    have t0 : t ≠ 0 := (ha.trans ht).ne'
    refine ((d3.div d1 Fp).sub ((hasDerivAt_const t (1 : ℝ)).div (hasDerivAt_id t) t0)).congr_deriv ?_
    simp only [id]; field_simp; ring
  constructor
  · have d : ∀ t ∈ Ioi a, HasDerivAt (fun t => (t - M v h a t / F v h a t) ^ 2 / t) (2 * (t - M v h a t / F v h a t) / t * (1 - (t - M v h a t / F v h a t) * (pasDens v h t / F v h a t + 1 / (2 * t)))) t := fun t ht => by
      have t0 : t ≠ 0 := (ha.trans ht).ne'
      refine (((dm t ht).pow 2).div (hasDerivAt_id t) t0).congr_deriv ?_
      simp only [id, Pi.pow_apply]; push_cast
      generalize t - M v h a t / F v h a t = δ
      generalize pasDens v h t / F v h a t = r
      field_simp; ring
    refine monotoneOn_of_deriv_nonneg (convex_Ioi a) (fun t ht => (d t ht).continuousAt.continuousWithinAt) (fun t ht => (d t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht' := interior_subset ht
    obtain ⟨h1, -, h3, -⟩ := all t ht'
    have t0 : 0 < t := ha.trans ht'
    rw [(d t ht').deriv]
    exact mul_nonneg (by positivity) (by linarith)
  · refine monotoneOn_of_deriv_nonneg (convex_Ioi a) (fun t ht => ((dm t ht).mul (dk t ht)).continuousAt.continuousWithinAt) (fun t ht => ((dm t (interior_subset ht)).mul (dk t (interior_subset ht))).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht' := interior_subset ht
    obtain ⟨h1, h2, h3, h4⟩ := all t ht'
    have t0 : 0 < t := ha.trans ht'
    have hd := ((dm t ht').mul (dk t ht')).deriv
    have e : deriv (fun t => (t - M v h a t / F v h a t) * (K v h a t / F v h a t - 1 / t)) t = (1 - (t - M v h a t / F v h a t) * (pasDens v h t / F v h a t)) * (K v h a t / F v h a t - 1 / t) + (t - M v h a t / F v h a t) * (1 / t ^ 2 - (K v h a t / F v h a t - 1 / t) * (pasDens v h t / F v h a t)) := hd
    rw [e]
    revert h1 h2 h3 h4
    generalize t - M v h a t / F v h a t = δ
    generalize K v h a t / F v h a t - 1 / t = η
    generalize pasDens v h t / F v h a t = r
    intro h1 h2 h3 h4
    have a1 := mul_le_mul_of_nonneg_left h3 h2
    have a2 := mul_le_mul_of_nonneg_left h4 (mul_nonneg h1 (by positivity : 0 ≤ 1 / t ^ 2))
    have e2 : δ * (1 / t ^ 2) * (η * (t ^ 2 * r - t / 2)) = δ * η * r - δ * η * (1 / (2 * t)) := by field_simp
    rw [e2] at a2
    nlinarith

end Finite

/-! ## The lower end -/

/-- The numbers of the upper end, and what is known of every range that ends there. -/
structure Upper (v h : ℝ) (J : Set ℝ) (F0 M0 K0 : ℝ) : Prop where
  way : Convex ℝ J
  above : ∀ a ∈ J, 0 < a
  free : IsOpen J
  chance : ∀ a ∈ J, 0 < F0 - pas v h a
  mean : ∀ a ∈ J, a * (F0 - pas v h a) ≤ M0 - pasUp v h a
  other : ∀ a ∈ J, K0 - pasDown v h a ≤ (F0 - pas v h a) / a
  one : ∀ a ∈ J, ((M0 - pasUp v h a) - a * (F0 - pas v h a)) * (pasDens v h a - (F0 - pas v h a) / (2 * a)) ≤ (F0 - pas v h a) ^ 2
  two : ∀ a ∈ J, ((F0 - pas v h a) / a - (K0 - pasDown v h a)) * (a ^ 2 * pasDens v h a + a * (F0 - pas v h a) / 2) ≤ (F0 - pas v h a) ^ 2

/-- A finite upper end. -/
lemma upper_finite {v h b : ℝ} (hv : 0 < v) (hh : 0 < h) : Upper v h (Ioo 0 b) (pas v h b) (pasUp v h b) (pasDown v h b) where
  way := convex_Ioo 0 b
  above _ ha := ha.1
  free := isOpen_Ioo
  chance _ ha := F_pos hv hh ha.1 ha.2
  mean _ ha := (means hv hh ha.1 ha.2).1
  other _ ha := (means hv hh ha.1 ha.2).2.2.2
  one _ ha := end_down_one hv hh ha.1 ha.2
  two _ ha := end_down_two hv hh ha.1 ha.2

/-- No upper end. -/
lemma upper_open {v h : ℝ} (hv : 0 < v) (hh : 0 < h) : Upper v h (Ioi 0) 1 (h / v) ((1 + v * h) / h ^ 2) := by
  obtain ⟨t0, t1, t2, -⟩ := at_infinity hv hh
  refine ⟨convex_Ioi 0, fun _ ha => ha, isOpen_Ioi, fun a ha => ?_, fun a ha => ?_, fun a ha => ?_, fun a ha => (end_down_open hv hh ha).1, fun a ha => (end_down_open hv hh ha).2⟩
  · have ha : 0 < a := ha
    have h1 : pas v h a < pas v h (a + 1) := pas_lt hv hh ha (by linarith)
    refine lt_of_lt_of_le (sub_pos.2 h1) (sub_le_sub_right (ge_of_tendsto t0 ?_) _)
    filter_upwards [eventually_gt_atTop (a + 1)] with b hb using (pas_lt hv hh (by linarith) hb).le
  · refine le_of_tendsto_of_tendsto ((t0.sub_const (pas v h a)).const_mul a) (t1.sub_const (pasUp v h a)) ?_
    filter_upwards [eventually_gt_atTop a] with b hb using (means hv hh ha hb).1
  · refine le_of_tendsto_of_tendsto (t2.sub_const (pasDown v h a)) ((t0.sub_const (pas v h a)).div_const a) ?_
    filter_upwards [eventually_gt_atTop a] with b hb using (means hv hh ha hb).2.2.2

/-- How the five move with the lower end. -/
lemma lower_slopes {v h : ℝ} (hv : 0 < v) (hh : 0 < h) (F0 M0 K0 P0 Q0 : ℝ) {a : ℝ} (ha : 0 < a) : HasDerivAt (fun a => F0 - pas v h a) (-pasDens v h a) a ∧ HasDerivAt (fun a => M0 - pasUp v h a) (-(a * pasDens v h a)) a ∧ HasDerivAt (fun a => K0 - pasDown v h a) (-(pasDens v h a / a)) a ∧
    HasDerivAt (fun a => P0 - pasUp2 v h a) (-(a ^ 2 * pasDens v h a)) a ∧ HasDerivAt (fun a => Q0 - pasDown2 v h a) (-(pasDens v h a / a ^ 2)) a := by
  obtain ⟨d1, d2, d3, d4, d5⟩ := slope_age hv hh ha
  exact ⟨d1.const_sub _, d2.const_sub _, d3.const_sub _, d4.const_sub _, d5.const_sub _⟩

/-- What (D1) and (D2) say of a lower end that moves: as it falls, `(m - a)² / a`, `(1 / a - κ)² a` and `(m - a) (1 / a - κ)` rise. -/
lemma lower_fall {v h F0 M0 K0 : ℝ} {J : Set ℝ} (hv : 0 < v) (hh : 0 < h) (U : Upper v h J F0 M0 K0) :
    AntitoneOn (fun a => ((M0 - pasUp v h a) / (F0 - pas v h a) - a) ^ 2 / a) J ∧ AntitoneOn (fun a => (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) ^ 2 * a) J ∧
      AntitoneOn (fun a => ((M0 - pasUp v h a) / (F0 - pas v h a) - a) * (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a))) J := by
  have all : ∀ a ∈ J, 0 ≤ (M0 - pasUp v h a) / (F0 - pas v h a) - a ∧ 0 ≤ 1 / a - (K0 - pasDown v h a) / (F0 - pas v h a) ∧ ((M0 - pasUp v h a) / (F0 - pas v h a) - a) * (pasDens v h a / (F0 - pas v h a) - 1 / (2 * a)) ≤ 1 ∧
      (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) * (a ^ 2 * (pasDens v h a / (F0 - pas v h a)) + a / 2) ≤ 1 := fun a ha => by
    have a0 := U.above a ha
    have Fp := U.chance a ha
    have m1 := U.mean a ha
    have m2 := U.other a ha
    have u1 := U.one a ha
    have u2 := U.two a ha
    refine ⟨by rw [sub_nonneg, le_div_iff₀ Fp]; exact m1, by rw [sub_nonneg, div_le_div_iff₀ Fp a0, one_mul]; rw [le_div_iff₀ a0] at m2; exact m2, ?_, ?_⟩
    · have e : ((M0 - pasUp v h a) / (F0 - pas v h a) - a) * (pasDens v h a / (F0 - pas v h a) - 1 / (2 * a)) = ((M0 - pasUp v h a) - a * (F0 - pas v h a)) * (pasDens v h a - (F0 - pas v h a) / (2 * a)) / (F0 - pas v h a) ^ 2 := by field_simp
      rw [e, div_le_one (pow_pos Fp 2)]; exact u1
    · have e : (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) * (a ^ 2 * (pasDens v h a / (F0 - pas v h a)) + a / 2) = ((F0 - pas v h a) / a - (K0 - pasDown v h a)) * (a ^ 2 * pasDens v h a + a * (F0 - pas v h a) / 2) / (F0 - pas v h a) ^ 2 := by field_simp
      rw [e, div_le_one (pow_pos Fp 2)]; exact u2
  have dm : ∀ a ∈ J, HasDerivAt (fun a => (M0 - pasUp v h a) / (F0 - pas v h a) - a) (((M0 - pasUp v h a) / (F0 - pas v h a) - a) * (pasDens v h a / (F0 - pas v h a)) - 1) a := fun a ha => by
    obtain ⟨d1, d2, -⟩ := lower_slopes hv hh F0 M0 K0 0 0 (U.above a ha)
    have Fp := (U.chance a ha).ne'
    refine ((d2.div d1 Fp).sub (hasDerivAt_id a)).congr_deriv ?_
    field_simp; ring
  have dk : ∀ a ∈ J, HasDerivAt (fun a => 1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) (-(1 / a ^ 2) + (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) * (pasDens v h a / (F0 - pas v h a))) a := fun a ha => by
    obtain ⟨d1, -, d3, -⟩ := lower_slopes hv hh F0 M0 K0 0 0 (U.above a ha)
    have Fp := (U.chance a ha).ne'
    have a0 := (U.above a ha).ne'
    refine (((hasDerivAt_const a (1 : ℝ)).div (hasDerivAt_id a) a0).sub (d3.div d1 Fp)).congr_deriv ?_
    simp only [id]; field_simp; ring
  refine ⟨?_, ?_, ?_⟩
  · have d : ∀ a ∈ J, HasDerivAt (fun a => ((M0 - pasUp v h a) / (F0 - pas v h a) - a) ^ 2 / a) (2 * ((M0 - pasUp v h a) / (F0 - pas v h a) - a) / a * (((M0 - pasUp v h a) / (F0 - pas v h a) - a) * (pasDens v h a / (F0 - pas v h a) - 1 / (2 * a)) - 1)) a := fun a ha => by
      have a0 := (U.above a ha).ne'
      refine (((dm a ha).pow 2).div (hasDerivAt_id a) a0).congr_deriv ?_
      simp only [id, Pi.pow_apply]; push_cast
      generalize (M0 - pasUp v h a) / (F0 - pas v h a) - a = δ
      generalize pasDens v h a / (F0 - pas v h a) = r
      field_simp; ring
    refine antitoneOn_of_deriv_nonpos U.way (fun t ht => (d t ht).continuousAt.continuousWithinAt) (fun t ht => (d t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht' := interior_subset ht
    obtain ⟨h1, -, h3, -⟩ := all t ht'
    have t0 := U.above t ht'
    rw [(d t ht').deriv]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  · have d : ∀ a ∈ J, HasDerivAt (fun a => (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) ^ 2 * a) (2 * (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) / a * ((1 / a - (K0 - pasDown v h a) / (F0 - pas v h a)) * (a ^ 2 * (pasDens v h a / (F0 - pas v h a)) + a / 2) - 1)) a := fun a ha => by
      have a0 := (U.above a ha).ne'
      refine (((dk a ha).pow 2).mul (hasDerivAt_id a)).congr_deriv ?_
      simp only [id, Pi.pow_apply]; push_cast
      generalize 1 / a - (K0 - pasDown v h a) / (F0 - pas v h a) = δ
      generalize pasDens v h a / (F0 - pas v h a) = r
      field_simp; ring
    refine antitoneOn_of_deriv_nonpos U.way (fun t ht => (d t ht).continuousAt.continuousWithinAt) (fun t ht => (d t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht' := interior_subset ht
    obtain ⟨-, h2, -, h4⟩ := all t ht'
    have t0 := U.above t ht'
    rw [(d t ht').deriv]
    exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith)
  · refine antitoneOn_of_deriv_nonpos U.way (fun t ht => ((dm t ht).mul (dk t ht)).continuousAt.continuousWithinAt) (fun t ht => ((dm t (interior_subset ht)).mul (dk t (interior_subset ht))).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht' := interior_subset ht
    obtain ⟨h1, h2, h3, h4⟩ := all t ht'
    have t0 := U.above t ht'
    have hd := ((dm t ht').mul (dk t ht')).deriv
    have e : deriv (fun a => ((M0 - pasUp v h a) / (F0 - pas v h a) - a) * (1 / a - (K0 - pasDown v h a) / (F0 - pas v h a))) t = (((M0 - pasUp v h t) / (F0 - pas v h t) - t) * (pasDens v h t / (F0 - pas v h t)) - 1) * (1 / t - (K0 - pasDown v h t) / (F0 - pas v h t)) +
        ((M0 - pasUp v h t) / (F0 - pas v h t) - t) * (-(1 / t ^ 2) + (1 / t - (K0 - pasDown v h t) / (F0 - pas v h t)) * (pasDens v h t / (F0 - pas v h t))) := hd
    rw [e]
    revert h1 h2 h3 h4
    generalize (M0 - pasUp v h t) / (F0 - pas v h t) - t = δ
    generalize 1 / t - (K0 - pasDown v h t) / (F0 - pas v h t) = η
    generalize pasDens v h t / (F0 - pas v h t) = r
    intro h1 h2 h3 h4
    have a1 := mul_le_mul_of_nonneg_left h3 h2
    have a2 := mul_le_mul_of_nonneg_left h4 (mul_nonneg h1 (by positivity : 0 ≤ 1 / t ^ 2))
    have e2 : δ * (1 / t ^ 2) * (η * (t ^ 2 * r + t / 2)) = δ * η * r + δ * η * (1 / (2 * t)) := by field_simp
    rw [e2] at a2
    nlinarith

end Surpyval.GammaBetaGompertzPassageBends
