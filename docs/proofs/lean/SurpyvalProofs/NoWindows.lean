import SurpyvalProofs.Definitions

/-!
# One peak at most without truncation

The data have no windows: every unit is watched from the start, and no unit is in the data only because
it failed by some age. They may hold failures at known ages, units still running, units found failed and
ranges, in any mix. With `s = beta` and `c = -beta * log alpha` the log-likelihood is strictly concave in
`(s, c)` together (`strict_no_windows`), if some failure has a known age or the ranges have two different
ends (`TwoAges`). So there are never two peaks, nor two tops, and a top is the best answer
(`one_top_no_windows`, `top_is_best_no_windows`). This is Theorem 1 of the page "Proofs That a Fit Has a Solution" for
the Weibull. Without the condition it is not true: with some units found failed at 5 and as many still
running at 5, every Weibull with `S(5) = 1/2` is a best answer (`two_tops_at_one_age`).
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The logs of the three kinds of chance -/

lemma strictConcave_of_derivs {D : Set ℝ} (hD : Convex ℝ D) {f f' f'' : ℝ → ℝ}
    (h : ∀ t ∈ D, HasDerivAt f (f' t) t ∧ HasDerivAt f' (f'' t) t ∧ f'' t < 0) :
    StrictConcaveOn ℝ D f := by
  have ha : StrictAntiOn f' D := by
    apply strictAntiOn_of_deriv_neg hD
    · exact fun t ht => (h t ht).2.1.continuousAt.continuousWithinAt
    · intro t ht
      rw [(h t (interior_subset ht)).2.1.deriv]; exact (h t (interior_subset ht)).2.2
  apply StrictAntiOn.strictConcaveOn_of_deriv hD
  · exact fun t ht => (h t ht).1.continuousAt.continuousWithinAt
  · intro a har b hbr hab
    rw [(h a (interior_subset har)).1.deriv, (h b (interior_subset hbr)).1.deriv]
    exact ha (interior_subset har) (interior_subset hbr) hab

/-- the log of `S`, with `z = beta * log x - beta * log alpha` -/
lemma strictConcave_logS : StrictConcaveOn ℝ univ (fun z : ℝ => -exp z) :=
  strictConvexOn_exp.neg

/-- the log of `F` -/
lemma strictConcave_logF : StrictConcaveOn ℝ univ (fun z : ℝ => log (1 - exp (-exp z))) := by
  apply strictConcave_of_derivs convex_univ (f' := fun z => exp z / (exp (exp z) - 1))
    (f'' := fun z => exp z * (exp (exp z) - 1 - exp z * exp (exp z)) / (exp (exp z) - 1) ^ 2)
  intro z _
  have hu : 0 < exp z := exp_pos z
  have hp : 0 < exp (exp z) - 1 := by linarith [add_one_lt_exp hu.ne']
  have he : exp (-exp z) * exp (exp z) = 1 := by rw [← exp_add]; simp
  have hq : 0 < 1 - exp (-exp z) := by
    have : exp (-exp z) < 1 := by rw [exp_lt_one_iff]; linarith
    linarith
  refine ⟨?_, ?_, ?_⟩
  · have h1 : HasDerivAt (fun z => 1 - exp (-exp z)) (exp (-exp z) * exp z) z := by
      simpa using ((hasDerivAt_exp z).neg.exp).const_sub 1
    refine (h1.log hq.ne').congr_deriv ?_
    rw [div_eq_div_iff hq.ne' hp.ne']
    linear_combination exp z * he
  · have h1 : HasDerivAt (fun z => exp (exp z) - 1) (exp (exp z) * exp z) z :=
      ((hasDerivAt_exp z).exp).sub_const 1
    refine ((hasDerivAt_exp z).div h1 hp.ne').congr_deriv ?_
    ring
  · apply div_neg_of_neg_of_pos _ (by positivity)
    apply mul_neg_of_pos_of_neg hu
    have h1 : 1 - exp z < exp (-exp z) := by
      linarith [add_one_lt_exp (neg_ne_zero.mpr hu.ne')]
    have h2 := mul_lt_mul_of_pos_right h1 (exp_pos (exp z))
    rw [he] at h2
    linarith

/-- The log of the chance of a range, as a function of both of its ends at once. The mean of two values is
below the value at the mean of the two pairs of ends. -/
lemma strictConcave_logRange {p0 q0 p1 q1 a b : ℝ} (h0 : p0 < q0) (h1 : p1 < q1) (ha : 0 < a)
    (hb : 0 < b) (hab : a + b = 1) (hne : p0 ≠ p1 ∨ q0 ≠ q1) :
    a * log (exp (-exp p0) - exp (-exp q0)) + b * log (exp (-exp p1) - exp (-exp q1)) <
      log (exp (-exp (a * p0 + b * p1)) - exp (-exp (a * q0 + b * q1))) := by
  set d := p1 - p0 with hd
  set e := q1 - q0 with he
  set Z := fun t : ℝ => p0 + d * t with hZ
  set W := fun t : ℝ => q0 + e * t with hW
  set P := fun t : ℝ => exp (-exp (Z t)) - exp (-exp (W t)) with hP
  set N := fun t : ℝ => e * (exp (W t) * exp (-exp (W t))) - d * (exp (Z t) * exp (-exp (Z t)))
    with hN
  set M := fun t : ℝ => e ^ 2 * ((1 - exp (W t)) * (exp (W t) * exp (-exp (W t)))) -
    d ^ 2 * ((1 - exp (Z t)) * (exp (Z t) * exp (-exp (Z t)))) with hM
  have hde : d ≠ 0 ∨ e ≠ 0 := by
    rcases hne with h | h
    · exact Or.inl (sub_ne_zero.mpr h.symm)
    · exact Or.inr (sub_ne_zero.mpr h.symm)
  have key : StrictConcaveOn ℝ (Icc (0:ℝ) 1) (fun t => log (P t)) := by
    apply strictConcave_of_derivs (convex_Icc 0 1) (f' := fun t => N t / P t)
      (f'' := fun t => (M t * P t - N t * N t) / P t ^ 2)
    intro t ht
    have hzw : Z t < W t := by
      have e1 : W t - Z t = (1 - t) * (q0 - p0) + t * (q1 - p1) := by simp only [hZ, hW, hd, he]; ring
      have : 0 < W t - Z t := by
        rw [e1]
        rcases eq_or_lt_of_le ht.1 with h | h
        · rw [← h]; linarith
        · have := mul_pos h (sub_pos.mpr h1)
          have := mul_nonneg (sub_nonneg.mpr ht.2) (sub_pos.mpr h0).le
          linarith
      linarith
    have huv : exp (Z t) < exp (W t) := exp_lt_exp.mpr hzw
    have hPt : 0 < P t := sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg huv))
    have dZ : HasDerivAt Z d t :=
      (((hasDerivAt_id t).const_mul d).const_add p0).congr_deriv (mul_one d)
    have dW : HasDerivAt W e t :=
      (((hasDerivAt_id t).const_mul e).const_add q0).congr_deriv (mul_one e)
    have dEZ := dZ.exp
    have dEW := dW.exp
    have dSZ := dEZ.neg.exp
    have dSW := dEW.neg.exp
    have dP : HasDerivAt P (N t) t := by
      refine (dSZ.sub dSW).congr_deriv ?_
      simp only [hN, Pi.neg_apply]; ring
    have dN : HasDerivAt N (M t) t := by
      refine (((dEW.mul dSW).const_mul e).sub ((dEZ.mul dSZ).const_mul d)).congr_deriv ?_
      simp only [hM, Pi.neg_apply]; ring
    refine ⟨dP.log hPt.ne', dN.div dP hPt.ne', ?_⟩
    apply div_neg_of_neg_of_pos _ (by positivity)
    -- the two ends, in units of the cumulative hazard
    set u := exp (Z t) with hu
    set v := exp (W t) with hv
    have hu0 : 0 < u := exp_pos _
    have hv0 : 0 < v := exp_pos _
    have hU : 0 < exp (-u) := exp_pos _
    have hV : 0 < exp (-v) := exp_pos _
    have eq1 : exp (-v) = exp (-u) * exp (-(v - u)) := by rw [← exp_add]; ring_nf
    have eq2 : exp (-u) = exp (-v) * exp (v - u) := by rw [← exp_add]; ring_nf
    have l1 : (1 - (v - u)) * exp (-u) < exp (-v) := by
      have := add_one_lt_exp (x := -(v - u)) (by linarith)
      rw [eq1]; nlinarith
    have l2 : (1 + (v - u)) * exp (-v) < exp (-u) := by
      have := add_one_lt_exp (x := v - u) (by linarith)
      rw [eq2]; nlinarith
    have hPe : P t = exp (-u) - exp (-v) := rfl
    have hNe : N t = e * (v * exp (-v)) - d * (u * exp (-u)) := rfl
    have hMe : M t = e ^ 2 * ((1 - v) * (v * exp (-v))) - d ^ 2 * ((1 - u) * (u * exp (-u))) := rfl
    have b1 : (1 - v) * P t < v * exp (-v) - u * exp (-u) := by rw [hPe]; linarith
    have b2 : v * exp (-v) - u * exp (-u) < (1 - u) * P t := by rw [hPe]; linarith
    set f1 := u * exp (-u) with hf1
    set f2 := v * exp (-v) with hf2
    have f1p : 0 < f1 := by positivity
    have f2p : 0 < f2 := by positivity
    have s1 : e ^ 2 * f2 * ((1 - v) * P t) ≤ e ^ 2 * f2 * (f2 - f1) := by gcongr
    have s2 : d ^ 2 * f1 * (f2 - f1) ≤ d ^ 2 * f1 * ((1 - u) * P t) := by gcongr
    have s3 : (e * f2 - d * f1) * (e * f2 - d * f1) - (e ^ 2 * f2 - d ^ 2 * f1) * (f2 - f1) =
        f1 * f2 * (d - e) ^ 2 := by ring
    have s4 : 0 ≤ f1 * f2 * (d - e) ^ 2 := by positivity
    have s5 : M t * P t = e ^ 2 * f2 * ((1 - v) * P t) - d ^ 2 * f1 * ((1 - u) * P t) := by
      rw [hMe]; ring
    rw [hNe, s5]
    rcases hde with h | h
    · have : d ^ 2 * f1 * (f2 - f1) < d ^ 2 * f1 * ((1 - u) * P t) := by gcongr
      nlinarith
    · have : e ^ 2 * f2 * ((1 - v) * P t) < e ^ 2 * f2 * (f2 - f1) := by gcongr
      nlinarith
  have := key.2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_ne_one ha hb hab
  simp only [smul_eq_mul, mul_zero, mul_one, zero_add, hP, hZ, hW, add_zero] at this
  have ea : a = 1 - b := by linarith
  have e1 : p0 + d = p1 := by rw [hd]; ring
  have e2 : q0 + e = q1 := by rw [he]; ring
  have e3 : p0 + d * b = a * p0 + b * p1 := by rw [hd, ea]; ring
  have e4 : q0 + e * b = a * q0 + b * q1 := by rw [he, ea]; ring
  rwa [e1, e2, e3, e4] at this

/-! ## The rows -/

/-- The unit is watched from the start, and in the data whenever it fails. -/
def Row.NoWindow (row : Row) : Prop := row.l = 0 ∧ row.r = ⊤

/-- The ages above `0` at which what is known of a unit starts or ends. -/
def Row.HasEnd (e : ℝ) (row : Row) : Prop :=
  0 < e ∧ match row.seen with
    | .failedAt x => e = x
    | .running x => e = x
    | .failedBy x => e = x
    | .failedBetween a b => e = a ∨ e = b

/-- Some failure has a known age, or there are two different ends in the data. -/
def TwoAges (rows : List Row) : Prop :=
  (∃ row ∈ rows, ∃ x, row.seen = .failedAt x) ∨
    ∃ e e' : ℝ, e ≠ e' ∧ (∃ row ∈ rows, row.HasEnd e) ∧ ∃ row ∈ rows, row.HasEnd e'

/-- the log-likelihood in `s = beta` and `c = -beta * log alpha` -/
noncomputable def lineRow (row : Row) (p : ℝ × ℝ) : ℝ := row.logLik (exp (-p.2 / p.1)) p.1

lemma power_line {s c x : ℝ} (hs : 0 < s) (hx : 0 < x) :
    (x / exp (-c / s)) ^ s = exp (s * log x + c) := by
  rw [rpow_def_of_pos (by positivity), log_div hx.ne' (exp_ne_zero _), log_exp]
  congr 1; field_simp; ring

lemma surv_line {s c x : ℝ} (hs : 0 < s) (hx : 0 < x) :
    surv (exp (-c / s)) s x = exp (-exp (s * log x + c)) := by
  rw [surv, power_line hs hx]

lemma log_dens_line {s c x : ℝ} (hs : 0 < s) (hx : 0 < x) :
    log (dens (exp (-c / s)) s x) = log s + (s * log x + c) - log x + -exp (s * log x + c) := by
  have hq : 0 < x / exp (-c / s) := by positivity
  have e : dens (exp (-c / s)) s x =
      s * exp (s * log x + c) / x * exp (-exp (s * log x + c)) := by
    unfold dens
    rw [rpow_sub_one hq.ne', power_line hs hx]
    field_simp
  rw [e, log_mul (by positivity) (exp_ne_zero _), log_div (by positivity) hx.ne',
    log_mul hs.ne' (exp_ne_zero _), log_exp, log_exp]

lemma strictConcave_pair {f : ℝ → ℝ} (hf : StrictConcaveOn ℝ univ f) {y0 y1 a b : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * f y0 + b * f y1 ≤ f (a * y0 + b * y1) ∧
      (y0 ≠ y1 → a * f y0 + b * f y1 < f (a * y0 + b * y1)) :=
  ⟨hf.concaveOn.2 (mem_univ _) (mem_univ _) ha.le hb.le hab,
    fun h => hf.2 (mem_univ _) (mem_univ _) h ha hb hab⟩

lemma row_mean {row : Row} (h : row.Legal) (hw : row.NoWindow) {s0 c0 s1 c1 a b : ℝ}
    (h0 : 0 < s0) (h1 : 0 < s1) (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * lineRow row (s0, c0) + b * lineRow row (s1, c1) ≤
        lineRow row (a * s0 + b * s1, a * c0 + b * c1) ∧
      ((((∃ x, row.seen = .failedAt x) ∧ (s0 ≠ s1 ∨ c0 ≠ c1)) ∨
        ∃ e, row.HasEnd e ∧ s0 * log e + c0 ≠ s1 * log e + c1) →
      a * lineRow row (s0, c0) + b * lineRow row (s1, c1) <
        lineRow row (a * s0 + b * s1, a * c0 + b * c1)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ r = ⊤ := hw
  obtain ⟨hn, -, h⟩ := h
  have hm : 0 < a * s0 + b * s1 := by positivity
  -- it is enough to look at the log of the chance
  have red : ∀ {A B C : ℝ} {S : Prop}, (a * A + b * B ≤ C ∧ (S → a * A + b * B < C)) →
      (a * (n * (A - 0)) + b * (n * (B - 0)) ≤ n * (C - 0) ∧
        (S → a * (n * (A - 0)) + b * (n * (B - 0)) < n * (C - 0))) := by
    intro A B C S ⟨x1, x2⟩
    have e : a * (n * (A - 0)) + b * (n * (B - 0)) = n * (a * A + b * B) := by ring
    rw [e, sub_zero]
    exact ⟨mul_le_mul_of_nonneg_left x1 hn.le, fun hS => mul_lt_mul_of_pos_left (x2 hS) hn⟩
  have mid : ∀ x : ℝ, (a * s0 + b * s1) * log x + (a * c0 + b * c1) =
      a * (s0 * log x + c0) + b * (s1 * log x + c1) := fun x => by ring
  have w : ∀ {s : ℝ} (t : ℝ), 0 < s → log (between t s 0 ⊤) = 0 := fun t hs => by
    rw [window_from_zero hs, log_one]
  simp only [lineRow, Row.logLik, Row.windowChance]
  rw [w _ h0, w _ h1, w _ hm]
  apply red
  cases seen with
  | failedAt x =>
    have hx : 0 < x := h.1
    simp only [Row.seenChance]
    rw [log_dens_line h0 hx, log_dens_line h1 hx, log_dens_line hm hx, mid]
    have k1 := strictConcave_pair strictConcave_logS (y0 := s0 * log x + c0) (y1 := s1 * log x + c1)
      ha hb hab
    have k2 : a * log s0 + b * log s1 ≤ log (a * s0 + b * s1) :=
      strictConcaveOn_log_Ioi.concaveOn.2 h0 h1 ha.le hb.le hab
    have k3 : a * log x + b * log x = log x := by rw [← add_mul, hab, one_mul]
    refine ⟨by linarith [k1.1], fun hS => ?_⟩
    by_cases hs : s0 = s1
    · have hy : s0 * log x + c0 ≠ s1 * log x + c1 := by
        rcases hS with ⟨-, h' | h'⟩ | ⟨e, ⟨-, he⟩, h'⟩
        · exact absurd hs h'
        · rw [hs]; exact fun h'' => h' (add_left_cancel h'')
        · have he : e = x := he
          rwa [he] at h'
      linarith [k1.2 hy]
    · have k2' : a * log s0 + b * log s1 < log (a * s0 + b * s1) :=
        strictConcaveOn_log_Ioi.2 h0 h1 hs ha hb hab
      linarith [k1.1]
  | running x =>
    have hx : 0 ≤ x := h.1
    simp only [Row.seenChance, between]
    rcases hx.eq_or_lt with hx | hx
    · subst hx
      rw [surv_zero h0, surv_zero h1, surv_zero hm]
      refine ⟨by simp, ?_⟩
      rintro (⟨⟨y, hy⟩, -⟩ | ⟨e, ⟨he0, he⟩, -⟩)
      · exact absurd hy (by simp)
      · have he : e = 0 := he
        exact absurd he he0.ne'
    · rw [surv_line h0 hx, surv_line h1 hx, surv_line hm hx, log_exp, log_exp, log_exp, mid]
      have k1 := strictConcave_pair strictConcave_logS (y0 := s0 * log x + c0)
        (y1 := s1 * log x + c1) ha hb hab
      refine ⟨k1.1, ?_⟩
      rintro (⟨⟨y, hy⟩, -⟩ | ⟨e, ⟨-, he⟩, h'⟩)
      · exact absurd hy (by simp)
      · have he : e = x := he
        rw [he] at h'
        exact k1.2 h'
  | failedBy x =>
    have hx : 0 < x := h.1
    simp only [Row.seenChance, between]
    rw [surv_zero h0, surv_zero h1, surv_zero hm, surv_line h0 hx, surv_line h1 hx,
      surv_line hm hx, mid]
    have k1 := strictConcave_pair strictConcave_logF (y0 := s0 * log x + c0)
      (y1 := s1 * log x + c1) ha hb hab
    refine ⟨k1.1, ?_⟩
    rintro (⟨⟨y, hy⟩, -⟩ | ⟨e, ⟨-, he⟩, h'⟩)
    · exact absurd hy (by simp)
    · have he : e = x := he
      rw [he] at h'
      exact k1.2 h'
  | failedBetween p q =>
    have hp : 0 ≤ p := h.1
    have hpq : p < q := h.2.1
    have hq : 0 < q := lt_of_le_of_lt hp hpq
    simp only [Row.seenChance, between]
    rcases hp.eq_or_lt with hp | hp
    · subst hp
      rw [surv_zero h0, surv_zero h1, surv_zero hm, surv_line h0 hq, surv_line h1 hq,
        surv_line hm hq, mid]
      have k1 := strictConcave_pair strictConcave_logF (y0 := s0 * log q + c0)
        (y1 := s1 * log q + c1) ha hb hab
      refine ⟨k1.1, ?_⟩
      rintro (⟨⟨y, hy⟩, -⟩ | ⟨e, ⟨he0, he⟩, h'⟩)
      · exact absurd hy (by simp)
      · rcases (show e = 0 ∨ e = q from he) with he | he
        · exact absurd he he0.ne'
        · rw [he] at h'; exact k1.2 h'
    · rw [surv_line h0 hp, surv_line h1 hp, surv_line hm hp, surv_line h0 hq, surv_line h1 hq,
        surv_line hm hq, mid, mid]
      have hl : log p < log q := log_lt_log hp hpq
      have g0 : s0 * log p + c0 < s0 * log q + c0 := by gcongr
      have g1 : s1 * log p + c1 < s1 * log q + c1 := by gcongr
      have k : s0 * log p + c0 ≠ s1 * log p + c1 ∨ s0 * log q + c0 ≠ s1 * log q + c1 → _ :=
        strictConcave_logRange g0 g1 ha hb hab
      constructor
      · by_cases h' : s0 * log p + c0 ≠ s1 * log p + c1 ∨ s0 * log q + c0 ≠ s1 * log q + c1
        · exact (k h').le
        · rw [not_or, not_not, not_not] at h'
          rw [h'.1, h'.2, ← add_mul, ← add_mul, ← add_mul, hab, one_mul, one_mul, one_mul]
      · rintro (⟨⟨y, hy⟩, -⟩ | ⟨e, ⟨-, he⟩, h'⟩)
        · exact absurd hy (by simp)
        · rcases (show e = p ∨ e = q from he) with he | he
          · rw [he] at h'; exact k (Or.inl h')
          · rw [he] at h'; exact k (Or.inr h')

/-- the sum of rows none of which is above, and one of which is below -/
lemma sum_mean {rows : List Row} {f g : Row → ℝ} (h : ∀ row ∈ rows, f row ≤ g row) :
    (rows.map f).sum ≤ (rows.map g).sum ∧
      ((∃ row ∈ rows, f row < g row) → (rows.map f).sum < (rows.map g).sum) :=
  ⟨List.sum_le_sum h, fun ⟨row, hrow, hlt⟩ => List.sum_lt_sum f g h ⟨row, hrow, hlt⟩⟩

/-- **Strictly concave in both parameters at once.** -/
theorem strict_no_windows {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) (h2 : TwoAges rows) :
    StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1} (fun p => logLik rows (exp (-p.2 / p.1)) p.1) := by
  refine ⟨?_, ?_⟩
  · intro p hp q hq a b ha hb hab
    show 0 < a * p.1 + b * q.1
    have hp : 0 < p.1 := hp
    have hq : 0 < q.1 := hq
    rcases ha.eq_or_lt with h' | h'
    · have : b = 1 := by linarith
      rw [← h', this]; linarith
    · have := mul_pos h' hp
      have := mul_nonneg hb hq.le
      linarith
  · rintro ⟨s0, c0⟩ h0 ⟨s1, c1⟩ h1 hne a b ha hb hab
    have h0 : 0 < s0 := h0
    have h1 : 0 < s1 := h1
    have hne : s0 ≠ s1 ∨ c0 ≠ c1 := by
      by_contra hc
      rw [not_or, not_not, not_not] at hc
      exact hne (Prod.ext hc.1 hc.2)
    have key := sum_mean (rows := rows)
      (f := fun row => a * lineRow row (s0, c0) + b * lineRow row (s1, c1))
      (g := fun row => lineRow row (a * s0 + b * s1, a * c0 + b * c1))
      (fun row hrow => (row_mean (h row hrow) (hw row hrow) h0 h1 ha hb hab).1)
    have e : (rows.map fun row => a * lineRow row (s0, c0) + b * lineRow row (s1, c1)).sum =
        a * logLik rows (exp (-c0 / s0)) s0 + b * logLik rows (exp (-c1 / s1)) s1 := by
      rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left]; rfl
    rw [e] at key
    refine key.2 ?_
    have strict := fun row hrow =>
      (row_mean (h row hrow) (hw row hrow) (c0 := c0) (c1 := c1) h0 h1 ha hb hab).2
    rcases h2 with ⟨row, hrow, hx⟩ | ⟨e, e', hee, ⟨row, hrow, he⟩, row', hrow', he'⟩
    · exact ⟨row, hrow, strict row hrow (Or.inl ⟨hx, hne⟩)⟩
    · by_cases k : s0 * log e + c0 = s1 * log e + c1
      · refine ⟨row', hrow', strict row' hrow' (Or.inr ⟨e', he', fun k' => ?_⟩)⟩
        -- two ages fix both parameters
        have hl : log e ≠ log e' := fun hl => hee (log_injOn_pos he.1 he'.1 hl)
        have hs : (s0 - s1) * (log e - log e') = 0 := by linarith
        rcases mul_eq_zero.mp hs with hs | hs
        · have hs : s0 = s1 := sub_eq_zero.mp hs
          rcases hne with h' | h'
          · exact h' hs
          · rw [hs] at k; exact h' (add_left_cancel k)
        · exact hl (sub_eq_zero.mp hs)
      · exact ⟨row, hrow, strict row hrow (Or.inr ⟨e, he, k⟩)⟩

/-! ## Back to the scale and the shape -/

lemma line_of_scale {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    exp (-(-(beta * log alpha)) / beta) = alpha := by
  rw [neg_neg, mul_div_cancel_left₀ _ hb.ne', exp_log ha]

/-- **A top is the best answer, and strictly better than every other Weibull.** -/
theorem top_is_best_no_windows {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) (h2 : TwoAges rows) {alpha beta : ℝ}
    (ht : IsTop rows alpha beta) :
    ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → logLik rows a b < logLik rows alpha beta := by
  obtain ⟨ha, hb, ht⟩ := ht
  have hc := strict_no_windows h hw h2
  set f := fun p : ℝ × ℝ => logLik rows (exp (-p.2 / p.1)) p.1 with hf
  set p0 : ℝ × ℝ := (beta, -(beta * log alpha)) with hp0
  have hv : f p0 = logLik rows alpha beta := by
    simp only [hf, hp0]; rw [line_of_scale ha hb]
  have hcont : ContinuousAt (fun p : ℝ × ℝ => (exp (-p.2 / p.1), p.1)) p0 := by
    refine ContinuousAt.prodMk ?_ continuousAt_fst
    exact (continuousAt_snd.neg.div continuousAt_fst hb.ne').rexp
  have hloc : IsLocalMaxOn f {p : ℝ × ℝ | 0 < p.1} p0 := by
    have e0 : (fun p : ℝ × ℝ => (exp (-p.2 / p.1), p.1)) p0 = (alpha, beta) := by
      simp only [hp0]; rw [line_of_scale ha hb]
    have := hcont.eventually (by rw [e0]; exact ht)
    refine Filter.Eventually.filter_mono nhdsWithin_le_nhds ?_
    filter_upwards [this] with p hp
    rw [hv]; exact hp
  have hm : IsMaxOn f {p : ℝ × ℝ | 0 < p.1} p0 :=
    IsMaxOn.of_isLocalMaxOn_of_concaveOn hb hloc hc.concaveOn
  intro a b ha' hb' hne
  have hv' : f (b, -(b * log a)) = logLik rows a b := by
    simp only [hf]; rw [line_of_scale ha' hb']
  have hle : f (b, -(b * log a)) ≤ f p0 := hm (show (0:ℝ) < b from hb')
  refine lt_of_le_of_ne (by rw [← hv, ← hv']; exact hle) fun heq => hne ?_
  have hm' : IsMaxOn f {p : ℝ × ℝ | 0 < p.1} (b, -(b * log a)) := by
    intro q hq
    show f q ≤ _
    rw [hv', heq, ← hv]; exact hm hq
  have := hc.eq_of_isMaxOn hm' hm (show (0:ℝ) < b from hb') (show (0:ℝ) < beta from hb)
  have e1 : b = beta := congrArg Prod.fst this
  have e2 : -(b * log a) = -(beta * log alpha) := congrArg Prod.snd this
  rw [e1] at e2
  have e3 : log a = log alpha := mul_left_cancel₀ hb.ne' (neg_injective e2)
  exact Prod.ext (log_injOn_pos ha' ha e3) e1

/-- **One peak at most.** Two tops are the same point. -/
theorem one_top_no_windows {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hw : ∀ row ∈ rows, row.NoWindow) (h2 : TwoAges rows) {a b a' b' : ℝ}
    (ht : IsTop rows a b) (ht' : IsTop rows a' b') : a = a' ∧ b = b' := by
  by_contra hne
  have hne : (a, b) ≠ (a', b') := fun e => hne (Prod.mk.inj e)
  exact lt_asymm (top_is_best_no_windows h hw h2 ht' a b ht.1 ht.2.1 hne)
    (top_is_best_no_windows h hw h2 ht a' b' ht'.1 ht'.2.1 hne.symm)

/-! ## The condition is needed -/

/-- One unit found failed at 5 and one still running at 5. -/
def oneAge : List Row := [⟨.failedBy 5, 0, ⊤, 1⟩, ⟨.running 5, 0, ⊤, 1⟩]

lemma oneAge_logLik {alpha beta : ℝ} (hb : 0 < beta) :
    logLik oneAge alpha beta = log (1 - surv alpha beta 5) + log (surv alpha beta 5) := by
  simp [logLik, oneAge, Row.logLik, Row.seenChance, Row.windowChance, between, surv_zero hb]

lemma oneAge_best {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta)
    (hs : surv alpha beta 5 = 1 / 2) : IsBest oneAge alpha beta := by
  refine ⟨ha, hb, fun a b ha' hb' => ?_⟩
  have h1 : surv a b 5 < 1 := by
    rw [← surv_zero (alpha := a) hb']; exact surv_lt ha' hb' le_rfl (by norm_num)
  have h0 : 0 < surv a b 5 := exp_pos _
  rw [oneAge_logLik hb', oneAge_logLik hb, hs, ← log_mul (by linarith) h0.ne',
    ← log_mul (by norm_num) (by norm_num)]
  apply log_le_log (mul_pos (by linarith) h0)
  nlinarith [sq_nonneg (surv a b 5 - 1 / 2)]

/-- **Without `TwoAges` it is not true.** All rows of these data are legal and have no window, and two
different Weibulls are tops, even best answers. -/
theorem two_tops_at_one_age : (∀ row ∈ oneAge, row.Legal ∧ row.NoWindow) ∧
    ∃ a b a' b' : ℝ, b ≠ b' ∧ (IsTop oneAge a b ∧ IsBest oneAge a b) ∧
      (IsTop oneAge a' b' ∧ IsBest oneAge a' b') := by
  have top : ∀ {a b : ℝ}, IsBest oneAge a b → IsTop oneAge a b ∧ IsBest oneAge a b := by
    intro a b h
    refine ⟨⟨h.1, h.2.1, ?_⟩, h⟩
    have h1 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), 0 < p.1 :=
      continuousAt_fst.eventually (lt_mem_nhds h.1)
    have h2 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), 0 < p.2 :=
      continuousAt_snd.eventually (lt_mem_nhds h.2.1)
    filter_upwards [h1, h2] with p h1 h2 using h.2.2 _ _ h1 h2
  -- the scale at which half have failed by 5
  have half : ∀ b : ℝ, 0 < b → IsBest oneAge (exp (-(log (log 2) - b * log 5) / b)) b := by
    intro b hb
    refine oneAge_best (exp_pos _) hb ?_
    rw [surv_line hb (by norm_num), add_sub_cancel, exp_log (log_pos (by norm_num)), exp_neg,
      exp_log (by norm_num)]
    norm_num
  refine ⟨?_, _, 1, _, 2, by norm_num, top (half 1 one_pos), top (half 2 two_pos)⟩
  intro row hrow
  simp only [oneAge, List.mem_cons, List.not_mem_nil, or_false] at hrow
  rcases hrow with rfl | rfl
  · exact ⟨⟨one_pos, le_rfl, by norm_num, le_top⟩, rfl, rfl⟩
  · exact ⟨⟨one_pos, le_rfl, by norm_num, WithTop.coe_lt_top _⟩, rfl, rfl⟩

end Surpyval

#print axioms Surpyval.strict_no_windows
#print axioms Surpyval.top_is_best_no_windows
#print axioms Surpyval.one_top_no_windows
#print axioms Surpyval.two_tops_at_one_age
