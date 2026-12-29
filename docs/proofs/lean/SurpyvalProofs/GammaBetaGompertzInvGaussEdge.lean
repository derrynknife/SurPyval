import SurpyvalProofs.GammaBetaGompertzInvGauss

/-!
# The ways out of an InverseGaussian, and its edge

`docs/proofs/gamma_beta_gompertz.rst`, for Theorem 4: the half plane `v ≥ 0, h > 0` with its edge `v = 0`, on which the mean is infinite. No row's chance is 0 there; if no one age explains every row, the points of it at which the log-likelihood is at least any number are a closed and bounded set; and along the edge it is strictly concave in
`log h`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzInvGaussEdge

open DirectSpacingsLaw DirectSpacingsFit GammaBetaGompertzPassage GammaBetaGompertzPassageLower GammaBetaGompertzPassageBends GammaBetaGompertzPassageRange GammaBetaGompertzInvGauss

variable {v h x : ℝ}

/-! ## Any drift -/

lemma pas_age_slope (hx : 0 < x) : HasDerivAt (pas v h) (pasDens v h x) x := by
  have s := sqrt_pos.2 hx
  exact ((slope_direct hx).add (slope_turned hx)).congr_deriv (by unfold pasDens; field_simp; ring)

lemma pas_mono (hh : 0 < h) : StrictMonoOn (pas v h) (Ioi 0) := strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun x hx => (pas_age_slope hx).continuousAt.continuousWithinAt) fun x hx => by
  rw [interior_Ioi] at hx; rw [(pas_age_slope hx).deriv]; exact pasDens_pos hh hx

lemma pas_above (hh : 0 < h) (hx : 0 < x) : 0 < pas v h x := by
  have h1 : 0 ≤ pas v h (x / 2) := by
    refine le_of_tendsto (at_zero (v := v) hh).1 ?_
    filter_upwards [Ioo_mem_nhdsGT (show 0 < x / 2 by linarith)] with u hu using (pas_mono hh (mem_Ioi.2 hu.1) (mem_Ioi.2 (by linarith : 0 < x / 2)) hu.2).le
  exact h1.trans_lt (pas_mono hh (mem_Ioi.2 (by linarith : 0 < x / 2)) (mem_Ioi.2 hx) (by linarith))

lemma pas_below (hh : 0 < h) (hx : 0 < x) : pas v h x < 1 := by
  obtain ⟨i, e⟩ := run_form hx (p := (v, h)) hh
  have : 0 < ∫ s in Ioi 0, exp (place x (v, h) s) := by
    rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (exp_pos _).le) i]
    have : Function.support (fun s => exp (place x (v, h) s)) ∩ Ioi 0 = Ioi 0 := inter_eq_right.2 fun t _ => (exp_pos _).ne'
    rw [this]; simp
  rw [← e] at this; linarith

lemma cum_zero (v h : ℝ) : cum ((0 : ℝ) : WithTop ℝ) v h = 0 := ite_eq_left le_rfl
lemma cum_top (v h : ℝ) : cum ⊤ v h = 1 := rfl

lemma cum_range {a : ℝ} {b : WithTop ℝ} (hh : 0 < h) (ha : 0 ≤ a) (hab : (a : WithTop ℝ) < b) : 0 ≤ cum a v h ∧ cum a v h < cum b v h ∧ cum b v h ≤ 1 := by
  rcases eq_or_lt_of_le ha with rfl | ha
  · rw [cum_zero]
    induction b with
    | top => rw [cum_top]; exact ⟨le_rfl, one_pos, le_rfl⟩
    | coe b =>
      have hb : 0 < b := WithTop.coe_lt_coe.1 hab
      rw [cum_age hb]; exact ⟨le_rfl, pas_above hh hb, (pas_below hh hb).le⟩
  · rw [cum_age ha]
    induction b with
    | top => rw [cum_top]; exact ⟨(pas_above hh ha).le, pas_below hh ha, le_rfl⟩
    | coe b =>
      have hb : a < b := WithTop.coe_lt_coe.1 hab
      rw [cum_age (ha.trans hb)]; exact ⟨(pas_above hh ha).le, pas_mono hh (mem_Ioi.2 ha) (mem_Ioi.2 (ha.trans hb)) hb, (pas_below hh (ha.trans hb)).le⟩

lemma cont_S : Continuous normal.S := continuous_iff_continuousAt.2 fun w => (hasDerivAt_S w).continuousAt

lemma cont_pas (x : ℝ) : Continuous fun p : ℝ × ℝ => pas p.1 p.2 x := by
  have h1 : Continuous fun p : ℝ × ℝ => lo p.1 p.2 x := by unfold lo; fun_prop
  have h2 : Continuous fun p : ℝ × ℝ => hi p.1 p.2 x := by unfold hi; fun_prop
  exact (cont_S.comp h1).add ((by fun_prop : Continuous fun p : ℝ × ℝ => exp (2 * p.1 * p.2)).mul (cont_S.comp h2))

lemma cont_cum (e : WithTop ℝ) : Continuous fun p : ℝ × ℝ => cum e p.1 p.2 := by
  induction e with
  | top => exact continuous_const
  | coe x =>
    rcases le_or_gt x 0 with hx | hx
    · have : (fun p : ℝ × ℝ => cum (x : WithTop ℝ) p.1 p.2) = fun _ => 0 := funext fun p => ite_eq_left hx
      rw [this]; exact continuous_const
    · simp only [cum_age hx]; exact cont_pas x

/-- What a row that is a range adds. -/
lemma part_range {row : Row} (hx : ∀ x, row.seen ≠ .failedAt x) (v h : ℝ) : part row v h = log (cum (highEnd row) v h - cum (lowEnd row) v h) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd rfl (hx x)
  | _ => rfl

lemma part_cont {row : Row} (hr : row.Plain) : ContinuousOn (fun p : ℝ × ℝ => part row p.1 p.2) {p | 0 < p.2} := by
  by_cases hx : ∃ x, row.seen = .failedAt x
  · obtain ⟨x, hx⟩ := hx
    obtain ⟨⟨-, hl0, hl⟩, -, -⟩ := hr
    obtain ⟨seen, l, r, n⟩ := row
    simp only at hx; subst hx
    have x0 : 0 < x := lt_of_le_of_lt hl0 hl.1
    have : ContinuousOn (fun p : ℝ × ℝ => log p.2 - (p.2 - p.1 * x) ^ 2 / (2 * x) - (log (x * √x) + log (√(2 * π)))) {p | 0 < p.2} := by
      refine ((ContinuousOn.log (by fun_prop) fun p hp => (ne_of_gt hp)).sub (by fun_prop)).sub continuousOn_const
    exact this.congr fun p hp => exact_form hp x0
  · push Not at hx
    obtain ⟨h1, h2, -⟩ := ends_of hr hx
    simp only [part_range hx]
    exact ContinuousOn.log ((cont_cum _).sub (cont_cum _)).continuousOn fun p hp => (sub_pos.2 (cum_range hp h1 h2).2.1).ne'

lemma pasLik_cont {rows : List Row} (h : ∀ row ∈ rows, row.Plain) : ContinuousOn (fun p : ℝ × ℝ => pasLik rows p.1 p.2) {p | 0 < p.2} := by
  induction rows with
  | nil => simpa [pasLik] using continuousOn_const
  | cons row rows ih =>
    have := (continuousOn_const (c := row.n)).mul (part_cont (h row List.mem_cons_self)) |>.add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))
    exact this.congr fun p _ => by simp [pasLik]

/-! ## Bounds of a row -/

/-- `Φ(-z) ≤ e^{-z²/2} / 2` for `z ≥ 0`. -/
lemma half_tail {z : ℝ} (hz : 0 ≤ z) : normal.S z ≤ exp (-(1 / 2) * z ^ 2) / 2 := by
  have S0 : normal.S 0 = 1 / 2 := by
    have even : normal.mirror.phi = normal.phi := by funext w; rw [normal.mirror_phi, phi_form, phi_form]; congr 2; ring
    have h1 : normal.S 0 = normal.F 0 := by rw [normal.S_eq, neg_zero]; unfold Law.F; rw [even]
    have := normal.F_add_S 0; linarith
  have p : 0 < √(2 * π) := by positivity
  have d : ∀ t : ℝ, HasDerivAt (fun t => exp (-(1 / 2) * t ^ 2) / 2 - normal.S t) (exp (-(1 / 2) * t ^ 2) * (1 / √(2 * π) - t / 2)) t := fun t => by
    have h1 : HasDerivAt (fun t : ℝ => -(1 / 2) * t ^ 2) (-t) t := (((hasDerivAt_id t).pow 2).const_mul (-(1 / 2))).congr_deriv (by simp)
    refine ((h1.exp.div_const 2).sub (hasDerivAt_S t)).congr_deriv ?_
    rw [phi_form]; ring
  have res := up_then_down (J := Ici (0 : ℝ)) ordConnected_Ici (fun t _ => d t) (fun t ht ε hε => ⟨0, mem_Ici.2 le_rfl, ht, by simp only [S0]; norm_num; linarith⟩) (fun t ht ε hε => ?_) (fun t ht hn u hu htu => ?_) z hz
  · linarith
  · have lim : Tendsto (fun t => exp (-(1 / 2) * t ^ 2) / 2 - normal.S t) atTop (𝓝 0) := by
      have h1 : Tendsto (fun t : ℝ => exp (-(1 / 2) * t ^ 2)) atTop (𝓝 0) := by
        have h2 : Tendsto (fun t : ℝ => -(1 / 2) * t ^ 2) atTop atBot := (tendsto_pow_atTop two_ne_zero).const_mul_atTop_of_neg (by norm_num)
        exact tendsto_exp_atBot.comp h2
      exact lim_to ((h1.div_const 2).sub tendsto_S_top) (by ring)
    obtain ⟨u, hu, hN⟩ := near_of le_rfl lim (eventually_ge_atTop t) hε
    exact ⟨u, le_trans (mem_Ici.1 ht) hu, hu, hN⟩
  · have h1 : 1 / √(2 * π) - t / 2 < 0 := by by_contra hc; have := mul_nonneg (exp_pos (-(1 / 2) * t ^ 2)).le (not_lt.1 hc); linarith
    exact mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (by linarith)

/-- Before the age that the law gathers at the chance to have passed is small, and beyond it that to run on. -/
lemma gathers (hv : 0 ≤ v) (hh : 0 < h) (hx : 0 < x) : (v * x ≤ h → pas v h x ≤ exp (-((h - v * x) ^ 2 / (2 * x)))) ∧ (h ≤ v * x → 1 - pas v h x ≤ exp (-((h - v * x) ^ 2 / (2 * x)))) := by
  have s := sqrt_pos.2 hx
  have r := sq_sqrt hx.le
  have e : exp (-(1 / 2) * lo v h x ^ 2) = exp (-((h - v * x) ^ 2 / (2 * x))) := by unfold lo; rw [div_pow, r]; congr 1; field_simp
  constructor
  · intro hc
    have a0 : 0 ≤ lo v h x := div_nonneg (by linarith) s.le
    have b0 : 0 ≤ hi v h x := div_nonneg (by positivity) s.le
    have h1 := half_tail a0
    have h2 := mul_le_mul_of_nonneg_left (half_tail b0) (exp_pos (2 * v * h)).le
    have e2 : exp (2 * v * h) * (exp (-(1 / 2) * hi v h x ^ 2) / 2) = exp (-(1 / 2) * lo v h x ^ 2) / 2 := by
      rw [← mul_div_assoc, ← exp_add]; congr 2
      unfold lo hi; rw [div_pow, div_pow, r]; field_simp; ring
    rw [e2] at h2
    rw [← e]; unfold pas direct turned; linarith
  · intro hc
    have a0 : 0 ≤ -lo v h x := by unfold lo; rw [← neg_div]; exact div_nonneg (by linarith) s.le
    have h1 := half_tail a0
    have even : normal.mirror.phi = normal.phi := by funext w; rw [normal.mirror_phi, phi_form, phi_form]; congr 2; ring
    have h2 : normal.S (-lo v h x) = normal.F (lo v h x) := by rw [normal.S_eq, neg_neg]; unfold Law.F; rw [even]
    have h3 := normal.F_add_S (lo v h x)
    have h4 : 0 < turned v h x := mul_pos (exp_pos _) (normal.S_pos _)
    rw [← e]
    have h5 := exp_pos (-(1 / 2) * lo v h x ^ 2)
    rw [neg_sq] at h1
    unfold pas direct; linarith

/-! ## The ways out -/

/-- The half plane with its edge. -/
def Half : Set (ℝ × ℝ) := {p | 0 ≤ p.1 ∧ 0 < p.2}

lemma half_convex : Convex ℝ Half := ((convex_Ici (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)).inter ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ))

/-- No age explains every row: some unit was known to run past an age at or before which another was known to have failed. -/
lemma crossed {rows : List Row} (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) : ∃ A ∈ rows, ∃ B ∈ rows, ∃ q : ℝ, highEnd B = q ∧ 0 < q ∧ q < lowEnd A := by
  classical
  by_contra hc
  push Not at hc
  have up_pos : ∀ B ∈ rows, ∀ q : ℝ, highEnd B = q → 0 < q := fun B hB q hq => by
    obtain ⟨⟨-, hl0, hl⟩, ⟨h0, h1⟩, hs⟩ := h B hB
    obtain ⟨seen, l, r, n⟩ := B
    simp only at h0; subst h0
    cases seen with
    | failedAt x => have : x = q := WithTop.coe_inj.1 hq
                    rw [← this]; exact hl.1
    | running x => exact absurd hq (by simp [highEnd])
    | failedBy x => have : x = q := WithTop.coe_inj.1 hq
                    rw [← this]; exact hl.1
    | failedBetween a b => have : b = q := WithTop.coe_inj.1 hq
                           rw [← this]; exact lt_of_le_of_lt hl.1 hl.2.1
  have order : ∀ A ∈ rows, ∀ B ∈ rows, ∀ q : ℝ, highEnd B = q → lowEnd A ≤ q := fun A hA B hB q hq => hc A hA B hB q hq (up_pos B hB q hq)
  -- an age that is not before what any unit reached, and not after what any failed by
  have explains : ∀ t : ℝ, 0 < t → (∀ A ∈ rows, lowEnd A ≤ t) → (∀ B ∈ rows, ∀ q : ℝ, highEnd B = q → t ≤ q) → OneAgeExplains rows := fun t ht h1 h2 => ⟨t, ht, fun row hr => by
    have a1 := h1 row hr
    have a2 := h2 row hr
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => exact ⟨a1, fun _ => a2 x rfl⟩
    | running x => exact fun _ => a1
    | failedBy x => exact fun _ => a2 x rfl
    | failedBetween a b => exact ⟨fun _ => a1, fun _ => a2 b rfl⟩⟩
  have low0 : ∀ A ∈ rows, 0 ≤ lowEnd A := fun A hA => by
    obtain ⟨⟨-, hl0, hl⟩, ⟨h0, h1⟩, hs⟩ := h A hA
    obtain ⟨seen, l, r, n⟩ := A
    simp only at h0; subst h0
    cases seen with
    | failedAt x => exact hl.1.le
    | running x => exact hl.1
    | failedBy x => exact le_rfl
    | failedBetween a b => exact hl.1
  by_cases hne : rows = []
  · exact hno ⟨1, one_pos, by simp [hne]⟩
  have ne : rows.toFinset.Nonempty := by obtain ⟨r, hr⟩ := List.exists_mem_of_ne_nil rows hne; exact ⟨r, List.mem_toFinset.2 hr⟩
  obtain ⟨A, hA, hmax⟩ := rows.toFinset.exists_max_image lowEnd ne
  rw [List.mem_toFinset] at hA
  rcases eq_or_lt_of_le (low0 A hA) with h0 | h0
  · -- all were found failed
    obtain ⟨B, hB, hmin⟩ := rows.toFinset.exists_min_image highEnd ne
    rw [List.mem_toFinset] at hB
    have fin : ∀ B ∈ rows, ∃ q : ℝ, highEnd B = q := fun B hB => by
      have hl := hmax B (List.mem_toFinset.2 hB)
      rw [← h0] at hl
      obtain ⟨⟨-, -, hle⟩, -, hs⟩ := h B hB
      obtain ⟨seen, l, r, n⟩ := B
      cases seen with
      | failedAt x => exact ⟨x, rfl⟩
      | running x => exact absurd (hs x rfl) (not_lt.2 hl)
      | failedBy x => exact ⟨x, rfl⟩
      | failedBetween a b => exact ⟨b, rfl⟩
    obtain ⟨q, hq⟩ := fin B hB
    refine hno (explains q (up_pos B hB q hq) (fun A' hA' => order A' hA' B hB q hq) fun C hC q' hq' => ?_)
    have := hmin C (List.mem_toFinset.2 hC)
    rw [hq, hq'] at this; exact WithTop.coe_le_coe.1 this
  · exact hno (explains (lowEnd A) h0 (fun A' hA' => hmax A' (List.mem_toFinset.2 hA')) fun B hB q hq => order A hA B hB q hq)

/-- No row adds more than a constant and `h`. -/
lemma part_most {row : Row} (hr : row.Plain) : ∃ C, 0 ≤ C ∧ ∀ v h, 0 < h → part row v h ≤ C + h := by
  by_cases hx : ∃ x, row.seen = .failedAt x
  · obtain ⟨x, hx⟩ := hx
    obtain ⟨⟨-, hl0, hl⟩, -, -⟩ := hr
    obtain ⟨seen, l, r, n⟩ := row
    simp only at hx; subst hx
    have x0 : 0 < x := lt_of_le_of_lt hl0 hl.1
    refine ⟨|log (x * √x) + log (√(2 * π))|, abs_nonneg _, fun v h hh => ?_⟩
    change log (pasDens v h x) ≤ _
    rw [exact_form hh x0]
    have h1 := log_le_sub_one_of_pos hh
    have h2 := neg_abs_le (log (x * √x) + log (√(2 * π)))
    have h3 : 0 ≤ (h - v * x) ^ 2 / (2 * x) := by positivity
    linarith
  · push Not at hx
    obtain ⟨h1, h2, -⟩ := ends_of hr hx
    refine ⟨0, le_rfl, fun v h hh => ?_⟩
    rw [part_range hx]
    obtain ⟨c1, c2, c3⟩ := cum_range (v := v) hh h1 h2
    have := log_nonpos (sub_pos.2 c2).le (by linarith : cum (highEnd row) v h - cum (lowEnd row) v h ≤ 1)
    linarith

/-- A row that had failed by `q` where the law gathers later, and one that ran past `p` where it gathers before. -/
lemma part_off {row : Row} (hr : row.Plain) : ∃ C, ∀ v h, 0 ≤ v → 0 < h →
    (∀ q : ℝ, highEnd row = q → v * q ≤ h → part row v h ≤ C + h - (h - v * q) ^ 2 / (2 * q)) ∧ (0 < lowEnd row → h ≤ v * lowEnd row → part row v h ≤ C + h - (h - v * lowEnd row) ^ 2 / (2 * lowEnd row)) := by
  by_cases hx : ∃ x, row.seen = .failedAt x
  · obtain ⟨x, hx⟩ := hx
    obtain ⟨⟨-, hl0, hl⟩, -, -⟩ := hr
    obtain ⟨seen, l, r, n⟩ := row
    simp only at hx; subst hx
    have x0 : 0 < x := lt_of_le_of_lt hl0 hl.1
    refine ⟨-(log (x * √x) + log (√(2 * π))), fun v h hv hh => ?_⟩
    have key : part ⟨.failedAt x, l, r, n⟩ v h ≤ -(log (x * √x) + log (√(2 * π))) + h - (h - v * x) ^ 2 / (2 * x) := by
      change log (pasDens v h x) ≤ _
      rw [exact_form hh x0]
      linarith [log_le_sub_one_of_pos hh]
    refine ⟨fun q hq _ => ?_, fun _ _ => key⟩
    have : x = q := WithTop.coe_inj.1 hq
    rw [← this]; exact key
  · push Not at hx
    obtain ⟨h1, h2, -⟩ := ends_of hr hx
    refine ⟨0, fun v h hv hh => ?_⟩
    rw [part_range hx]
    obtain ⟨c1, c2, c3⟩ := cum_range (v := v) hh h1 h2
    have pos := sub_pos.2 c2
    constructor
    · intro q hq hvq
      have q0 : 0 < q := lt_of_le_of_lt h1 (WithTop.coe_lt_coe.1 (hq ▸ h2))
      rw [hq] at pos ⊢
      have hb : cum q v h - cum (lowEnd row) v h ≤ exp (-((h - v * q) ^ 2 / (2 * q))) := by
        have := (gathers hv hh q0).1 hvq
        rw [cum_age q0]; linarith
      have := log_le_log pos hb
      rw [log_exp] at this; linarith
    · intro p0 hvp
      have hb : cum (highEnd row) v h - cum (lowEnd row) v h ≤ exp (-((h - v * lowEnd row) ^ 2 / (2 * lowEnd row))) := by
        have := (gathers hv hh p0).2 hvp
        rw [cum_age p0]; linarith
      have := log_le_log pos hb
      rw [log_exp] at this; linarith

lemma sum_most {rows : List Row} (h : ∀ row ∈ rows, row.Plain) : ∃ C N, 0 ≤ C ∧ 0 ≤ N ∧ ∀ v h, 0 < h → pasLik rows v h ≤ C + N * h := by
  induction rows with
  | nil => exact ⟨0, 0, le_rfl, le_rfl, fun v h _ => by simp [pasLik]⟩
  | cons row rows ih =>
    obtain ⟨C, N, hC, hN, hb⟩ := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    have hp := h row List.mem_cons_self
    obtain ⟨D, hD, hd⟩ := part_most hp
    have n0 := hp.1.1.le
    refine ⟨C + row.n * D, N + row.n, by positivity, by positivity, fun v h hh => ?_⟩
    have h1 := hb v h hh
    have h2 := mul_le_mul_of_nonneg_left (hd v h hh) n0
    simp only [pasLik, List.map_cons, List.sum_cons] at h1 ⊢
    linarith

/-- One row apart from the others. -/
lemma sum_apart {rows : List Row} (h : ∀ row ∈ rows, row.Plain) {A : Row} (hA : A ∈ rows) : ∃ C N, 0 ≤ C ∧ 0 ≤ N ∧ ∀ v h, 0 < h → pasLik rows v h ≤ A.n * part A v h + (C + N * h) := by
  obtain ⟨s, t, rfl⟩ := List.append_of_mem hA
  have sub : ∀ r ∈ s ++ t, r.Plain := fun r hr => h r (by
    rcases List.mem_append.1 hr with hr | hr
    · exact List.mem_append.2 (.inl hr)
    · exact List.mem_append.2 (.inr (List.mem_cons_of_mem _ hr)))
  obtain ⟨C, N, hC, hN, hb⟩ := sum_most sub
  refine ⟨C, N, hC, hN, fun v h hh => ?_⟩
  have h1 := hb v h hh
  simp only [pasLik, List.map_append, List.sum_append, List.map_cons, List.sum_cons] at h1 ⊢
  linarith

/-- The chance to run past an age above 0 goes to 0 with `h`: if a unit is known to have done so, the points at which the log-likelihood is at least a number are a closed set, which stays away from `h = 0`. -/
theorem half_closed {rows : List Row} (h : ∀ row ∈ rows, row.Plain) {A : Row} (hA : A ∈ rows) (p0 : 0 < lowEnd A) (c : ℝ) : IsClosed {p : ℝ × ℝ | p ∈ Half ∧ c ≤ pasLik rows p.1 p.2} := by
  obtain ⟨CA, NA, hCA, hNA, restA⟩ := sum_apart h hA
  have nA := (h A hA).1.1
  set p := lowEnd A with hp
  refine isClosed_of_closure_subset fun z hz => ?_
  obtain ⟨u, hu, lim⟩ := mem_closure_iff_seq_limit.1 hz
  have l1 : Tendsto (fun j => (u j).1) atTop (𝓝 z.1) := (continuous_fst.tendsto z).comp lim
  have l2 : Tendsto (fun j => (u j).2) atTop (𝓝 z.2) := (continuous_snd.tendsto z).comp lim
  have z1 : 0 ≤ z.1 := ge_of_tendsto' l1 fun j => (hu j).1.1
  have z2 : 0 ≤ z.2 := ge_of_tendsto' l2 fun j => (hu j).1.2.le
  rcases eq_or_lt_of_le z2 with h0 | h0
  · exfalso
    -- the row `A` alone goes below any number
    have small : Tendsto (fun j => A.n * part A (u j).1 (u j).2) atTop atBot := by
      refine Tendsto.const_mul_atBot nA ?_
      by_cases hx : ∃ x, A.seen = .failedAt x
      · obtain ⟨x, hx⟩ := hx
        have e : ∀ v h, part A v h = log (pasDens v h x) := fun v h => by unfold part; rw [hx]
        have ex : x = p := by rw [hp]; unfold lowEnd; rw [hx]
        have x0 : 0 < x := by rw [ex]; exact p0
        have l3 : Tendsto (fun j => log (u j).2) atTop atBot := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨by rw [h0]; exact l2, Eventually.of_forall fun j => (hu j).1.2⟩)
        refine tendsto_atBot_mono (fun j => ?_) (tendsto_atBot_add_const_right _ (-(log (x * √x) + log (√(2 * π)))) l3)
        rw [e, exact_form (hu j).1.2 x0]
        have : 0 ≤ ((u j).2 - (u j).1 * x) ^ 2 / (2 * x) := by positivity
        linarith
      · push Not at hx
        obtain ⟨h1, h2, -⟩ := ends_of (h A hA) hx
        have l3 : Tendsto (fun j => 1 - pas (u j).1 (u j).2 p) atTop (𝓝 0) := by
          have h3 := ((cont_pas p).tendsto z).comp lim
          have h4 : pas z.1 z.2 p = 1 := by
            have s := sqrt_pos.2 p0
            have e1 : lo z.1 z.2 p = -hi z.1 z.2 p := by unfold lo hi; rw [← h0]; ring
            have even : normal.mirror.phi = normal.phi := by funext w; rw [normal.mirror_phi, phi_form, phi_form]; congr 2; ring
            have h2 : normal.S (-hi z.1 z.2 p) = normal.F (hi z.1 z.2 p) := by rw [normal.S_eq, neg_neg]; unfold Law.F; rw [even]
            unfold pas direct turned
            rw [e1, h2, ← h0, mul_zero, exp_zero, one_mul]; exact normal.F_add_S _
          rw [h4] at h3
          simpa using h3.const_sub 1
        have pos : ∀ j, 0 < 1 - pas (u j).1 (u j).2 p := fun j => sub_pos.2 (pas_below (hu j).1.2 p0)
        have l4 : Tendsto (fun j => log (1 - pas (u j).1 (u j).2 p)) atTop atBot := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨l3, Eventually.of_forall pos⟩)
        refine tendsto_atBot_mono (fun j => ?_) l4
        rw [part_range hx]
        obtain ⟨c1, c2, c3⟩ := cum_range (v := (u j).1) (hu j).1.2 h1 h2
        refine log_le_log (sub_pos.2 c2) ?_
        rw [← hp, cum_age p0]; linarith
    have l5 : Tendsto (fun j => A.n * part A (u j).1 (u j).2 + (CA + NA * (u j).2)) atTop atBot := small.atBot_add ((l2.const_mul NA).const_add CA)
    obtain ⟨j, hj⟩ := (l5.eventually (eventually_lt_atBot c)).exists
    linarith [restA (u j).1 (u j).2 (hu j).1.2, (hu j).2]
  · refine ⟨⟨z1, h0⟩, ?_⟩
    have h3 : Tendsto (fun j => pasLik rows (u j).1 (u j).2) atTop (𝓝 (pasLik rows z.1 z.2)) :=
      ((pasLik_cont h).continuousAt ((isOpen_lt continuous_const continuous_snd).mem_nhds h0)).tendsto.comp lim
    exact ge_of_tendsto' h3 fun j => (hu j).2

/-- If no age explains every row, the points of the half plane at which the log-likelihood is at least any number are a closed and bounded set. -/
theorem half_compact {rows : List Row} (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) (c : ℝ) : IsCompact {p : ℝ × ℝ | p ∈ Half ∧ c ≤ pasLik rows p.1 p.2} := by
  obtain ⟨A, hA, B, hB, q, hq, q0, hqp⟩ := crossed h hno
  set p := lowEnd A with hp
  have p0 : 0 < p := q0.trans hqp
  obtain ⟨CA, NA, hCA, hNA, restA⟩ := sum_apart h hA
  obtain ⟨CB, NB, hCB, hNB, restB⟩ := sum_apart h hB
  obtain ⟨DA, offA⟩ := part_off (h A hA)
  obtain ⟨DB, offB⟩ := part_off (h B hB)
  have nA := (h A hA).1.1
  have nB := (h B hB).1.1
  -- a square beats a line
  have beats : ∀ {k E M : ℝ}, 0 < k → ∃ T, 0 < T ∧ ∀ z, 0 ≤ z → c ≤ E + M * z - k * z ^ 2 → z ≤ T := fun {k E M} hk => by
    refine ⟨(|E| + |M| + |c| + 1) / k + 1, by positivity, fun z hz hc => ?_⟩
    by_contra hlt
    rw [not_le] at hlt
    have h1 : 1 ≤ z := by have : 0 ≤ (|E| + |M| + |c| + 1) / k := by positivity
                          linarith
    have h2 : |E| + |M| + |c| + 1 < k * z := by
      have : (|E| + |M| + |c| + 1) / k < z := by linarith
      rw [div_lt_iff₀ hk] at this; linarith
    have h3 := mul_lt_mul_of_pos_right h2 (by linarith : 0 < z)
    have h4 := le_abs_self E
    have h5 := mul_le_mul_of_nonneg_right (le_abs_self M) hz
    have h6 := neg_abs_le c
    nlinarith [mul_nonneg (abs_nonneg E) (by linarith : 0 ≤ z - 1), mul_nonneg (abs_nonneg c) (by linarith : 0 ≤ z - 1)]
  set m := (p + q) / 2 with hm
  have m0 : 0 < m := by positivity
  have qm : q < m := by linarith
  have mp : m < p := by linarith
  -- where the law gathers beyond `m`, `h` is bounded; where before, `v`
  set kB := B.n * ((1 - q / m) ^ 2 / (2 * q)) with hkB
  have kB0 : 0 < kB := by
    have : 0 < 1 - q / m := by rw [sub_pos, div_lt_one m0]; exact qm
    positivity
  set kA := A.n * ((p - m) ^ 2 / (2 * p)) with hkA
  have kA0 : 0 < kA := by have : 0 < p - m := by linarith
                          positivity
  obtain ⟨T1, T10, hT1⟩ := beats (E := B.n * DB + CB) (M := B.n + NB) kB0
  obtain ⟨T2, T20, hT2⟩ := beats (E := A.n * DA + CA) (M := (A.n + NA) * m) kA0
  have bounded : ∀ z : ℝ × ℝ, z ∈ Half → c ≤ pasLik rows z.1 z.2 → z.1 ≤ T1 / m + T2 ∧ z.2 ≤ T1 + T2 * m := by
    rintro ⟨v, k⟩ ⟨hv, hk⟩ hc
    simp only at hv hk hc ⊢
    rcases le_total (v * m) k with hvm | hvm
    · have hvq : v * q ≤ k := (mul_le_mul_of_nonneg_left qm.le hv).trans hvm
      have h1 := mul_le_mul_of_nonneg_left ((offB v k hv hk).1 q hq hvq) nB.le
      have h2 := restB v k hk
      have h3 : (k * (1 - q / m)) ^ 2 ≤ (k - v * q) ^ 2 := by
        refine pow_le_pow_left₀ (mul_nonneg hk.le (by rw [sub_nonneg, div_le_one m0]; exact qm.le)) ?_ 2
        have : v * q ≤ k * (q / m) := by rw [← mul_div_assoc, le_div_iff₀ m0]; nlinarith
        linarith
      have h4 : (k * (1 - q / m)) ^ 2 / (2 * q) ≤ (k - v * q) ^ 2 / (2 * q) := div_le_div_of_nonneg_right h3 (by positivity)
      have h5 := mul_le_mul_of_nonneg_left h4 nB.le
      have h6 : kB * k ^ 2 = B.n * ((k * (1 - q / m)) ^ 2 / (2 * q)) := by rw [hkB]; ring
      have h7 := hT1 k hk.le (by linarith)
      have h8 : v ≤ T1 / m := by rw [le_div_iff₀ m0]; linarith
      exact ⟨by linarith, by nlinarith⟩
    · have hvp : k ≤ v * p := hvm.trans (mul_le_mul_of_nonneg_left mp.le hv)
      have h1 := mul_le_mul_of_nonneg_left ((offA v k hv hk).2 p0 hvp) nA.le
      rw [← hp] at h1
      have h2 := restA v k hk
      have h3 : (v * (p - m)) ^ 2 ≤ (k - v * p) ^ 2 := by
        rw [← neg_sq (k - v * p)]
        exact pow_le_pow_left₀ (mul_nonneg hv (by linarith)) (by linarith) 2
      have h4 : (v * (p - m)) ^ 2 / (2 * p) ≤ (k - v * p) ^ 2 / (2 * p) := div_le_div_of_nonneg_right h3 (by positivity)
      have h5 := mul_le_mul_of_nonneg_left h4 nA.le
      have h6 : kA * v ^ 2 = A.n * ((v * (p - m)) ^ 2 / (2 * p)) := by rw [hkA]; ring
      have h8 := mul_le_mul_of_nonneg_left hvm (by positivity : 0 ≤ A.n + NA)
      have h7 := hT2 v hv (by linarith)
      have h9 : 0 ≤ T1 / m := by positivity
      exact ⟨by linarith, by nlinarith⟩
  have closed := half_closed h hA p0 c
  refine (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc 0 (T1 / m + T2) ×ˢ Icc 0 (T1 + T2 * m))).of_isClosed_subset closed fun z hz => ?_
  obtain ⟨b1, b2⟩ := bounded z hz.1 hz.2
  exact ⟨⟨hz.1.1, b1⟩, ⟨hz.1.2.le, b2⟩⟩

end Surpyval.GammaBetaGompertzInvGaussEdge
