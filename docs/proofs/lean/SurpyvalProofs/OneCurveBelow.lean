import SurpyvalProofs.MiddleRule

/-!
# One curve with right truncation, up to a shape

Corollary 1 of `docs/proofs/ph_one_curve.rst`. The shapes at which a row has the middle rule are all,
none, or those up to some shape (`middleRule_shapes`). Let every row have it at the shape `beta₁`. Then the
peaks of a Weibull regression with a shape below `beta₁` are one to one with those of the one curve
(`ph_peaks_of_curve_below`), for any covariates of full rank. And there is a best scale with best
coefficients at every shape up to `beta₁`, or at none of them (`best_iff_middleRule`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-! ## At which shapes a row has the rule -/

/-- What is known is in the window, in the right order. -/
lemma Row.ordered {row : Row} (h : row.Legal) {q r : ℝ} (hq : row.stop = q) (hr : row.r = r) :
    0 ≤ row.l ∧ row.l ≤ row.start ∧ row.start ≤ q ∧ q ≤ r := by
  obtain ⟨seen, l, r', n⟩ := row
  simp only at hr
  subst hr
  obtain ⟨-, hl, h⟩ := h
  cases seen with
  | failedAt x =>
    obtain rfl : x = q := WithTop.coe_injective hq
    exact ⟨hl, h.1.le, le_rfl, WithTop.coe_le_coe.mp h.2⟩
  | running x =>
    obtain rfl : r = q := WithTop.coe_injective hq
    exact ⟨hl, h.1, (WithTop.coe_lt_coe.mp h.2).le, le_rfl⟩
  | failedBy x =>
    obtain rfl : x = q := WithTop.coe_injective hq
    exact ⟨hl, le_rfl, h.1.le, WithTop.coe_le_coe.mp h.2⟩
  | failedBetween a b =>
    obtain rfl : b = q := WithTop.coe_injective hq
    exact ⟨hl, h.1, h.2.1.le, WithTop.coe_le_coe.mp h.2.2⟩

/-- Four points on a concave power. -/
lemma power_four {p L A B R : ℝ} (hp : 0 ≤ p) (hp1 : p ≤ 1) (hL : 0 ≤ L) (hLA : L ≤ A) (hAB : A ≤ B)
    (hBR : B ≤ R) (h : L + R ≤ A + B) : L ^ p + R ^ p ≤ A ^ p + B ^ p := by
  have hc := Real.concaveOn_rpow hp hp1
  rcases (hLA.trans (hAB.trans hBR)).eq_or_lt with he | hlt
  · have e1 : A = L := by linarith
    have e2 : B = R := by linarith
    rw [e1, e2]
  · have hd : 0 < R - L := sub_pos.mpr hlt
    set t := (R - B) / (R - L) with ht
    have t0 : 0 ≤ t := div_nonneg (by linarith) hd.le
    have t1 : t ≤ 1 := by rw [ht, div_le_one hd]; linarith
    have hLm : L ∈ Ici (0:ℝ) := hL
    have hRm : R ∈ Ici (0:ℝ) := hL.trans hlt.le
    have htR : t * (R - L) = R - B := by rw [ht]; field_simp
    have h1 := hc.2 hLm hRm (show 0 ≤ 1 - t by linarith) t0 (by ring)
    have h2 := hc.2 hLm hRm t0 (show 0 ≤ 1 - t by linarith) (by ring)
    simp only [smul_eq_mul] at h1 h2
    have e2 : t * L + (1 - t) * R = B := by linear_combination -htR
    have e1 : (1 - t) * L + t * R = L + R - B := by linear_combination htR
    rw [e2] at h2
    rw [e1] at h1
    have h3 : (L + R - B) ^ p ≤ A ^ p := rpow_le_rpow (by linarith) (by linarith) hp
    linarith

/-- A row that has the rule at a shape has it at every smaller one. -/
theorem middleRule_mono {row : Row} (h : row.Legal) {beta beta' : ℝ} (hb' : 0 < beta')
    (hle : beta' ≤ beta) (hm : row.MiddleRule beta) : row.MiddleRule beta' := by
  intro q r hq hr
  obtain ⟨h0, h1, h2, h3⟩ := Row.ordered h hq hr
  have hb : 0 < beta := hb'.trans_le hle
  have hs := h0.trans h1
  have hq0 := hs.trans h2
  have e : ∀ x : ℝ, 0 ≤ x → x ^ beta' = (x ^ beta) ^ (beta' / beta) := fun x hx => by
    rw [← rpow_mul hx]; congr 1; field_simp
  rw [e _ h0, e _ (hq0.trans h3), e _ hs, e _ hq0]
  exact power_four (by positivity) ((div_le_one hb).mpr hle) (rpow_nonneg h0 _)
    (rpow_le_rpow h0 h1 hb.le) (rpow_le_rpow hs h2 hb.le) (rpow_le_rpow hq0 h3 hb.le) (hm q r hq hr)

/-- **Corollary 1 (a).** The shapes at which a row has the rule are all, none, or those up to some
shape. -/
theorem middleRule_shapes {row : Row} (h : row.Legal) :
    {beta | 0 < beta ∧ row.MiddleRule beta} = Ioi 0 ∨
      {beta | 0 < beta ∧ row.MiddleRule beta} = ∅ ∨
      ∃ top, 0 < top ∧ {beta | 0 < beta ∧ row.MiddleRule beta} = Ioc 0 top := by
  set T := {beta | 0 < beta ∧ row.MiddleRule beta} with hT
  by_cases hall : T = Ioi 0
  · exact Or.inl hall
  by_cases hne : T = ∅
  · exact Or.inr (Or.inl hne)
  right; right
  -- some shape has not the rule, and it is above all that have
  obtain ⟨b₁, hb₁, hn⟩ : ∃ b₁, 0 < b₁ ∧ ¬row.MiddleRule b₁ := by
    by_contra hcon
    push Not at hcon
    exact hall (Set.ext fun b => ⟨fun hb => hb.1, fun hb => ⟨hb, hcon b hb⟩⟩)
  have hbd : BddAbove T := ⟨b₁, fun b hb => by
    by_contra hcon
    exact hn (middleRule_mono h hb₁ (not_le.mp hcon).le hb.2)⟩
  obtain ⟨b₀, hb₀⟩ := ne_empty_iff_nonempty.mp hne
  have hpos : 0 < sSup T := hb₀.1.trans_le (le_csSup hbd hb₀)
  -- it holds at the highest too, by continuity
  have hsup : row.MiddleRule (sSup T) := by
    intro q r hq hr
    obtain ⟨h0, h1, h2, h3⟩ := Row.ordered h hq hr
    have cont : ∀ x : ℝ, 0 ≤ x → ContinuousAt (fun b : ℝ => x ^ b) (sSup T) := by
      intro x hx
      rcases hx.eq_or_lt with rfl | hx
      · refine (continuousAt_const (y := (0:ℝ))).congr ?_
        filter_upwards [Ioi_mem_nhds hpos] with b hb
        exact (zero_rpow (ne_of_gt hb)).symm
      · exact continuousAt_const.rpow continuousAt_id (Or.inl hx.ne')
    have hs := h0.trans h1
    have hq0 := hs.trans h2
    have hl := (cont _ h0).add (cont _ (hq0.trans h3))
    have hu := (cont _ hs).add (cont _ hq0)
    refine le_of_tendsto_of_tendsto (hl.tendsto.mono_left (nhdsWithin_le_nhds (s := Iio (sSup T))))
      (hu.tendsto.mono_left nhdsWithin_le_nhds) ?_
    filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds hpos)] with b hb hb0
    obtain ⟨b', hb', hlt⟩ := exists_lt_of_lt_csSup ⟨b₀, hb₀⟩ hb
    exact middleRule_mono h hb0 hlt.le hb'.2 q r hq hr
  refine ⟨sSup T, hpos, Set.ext fun b => ⟨fun hb => ⟨hb.1, le_csSup hbd hb⟩, fun hb => ?_⟩⟩
  exact ⟨hb.1, middleRule_mono h hb.1 hb.2 hsup⟩

/-- For a failure at the age `x`, watched from the start and in the data because it came by `r > x`, it
is those up to `log 2 / log (r / x)`. -/
theorem middleRule_exact {x r n beta : ℝ} (hx : 0 < x) (hxr : x < r) (hb : 0 < beta) :
    Row.MiddleRule ⟨.failedAt x, 0, (r : ℝ), n⟩ beta ↔ beta ≤ log 2 / log (r / x) := by
  have hr : 0 < r := hx.trans hxr
  have hl : 0 < log (r / x) := log_pos ((one_lt_div hx).mpr hxr)
  have h1 : Row.MiddleRule ⟨.failedAt x, 0, (r : ℝ), n⟩ beta ↔ r ^ beta ≤ 2 * x ^ beta := by
    constructor
    · intro h
      have := h x r rfl rfl
      simp only [Row.start, zero_rpow hb.ne'] at this
      linarith
    · intro h q r' hq hr'
      obtain rfl : x = q := WithTop.coe_injective hq
      obtain rfl : r = r' := WithTop.coe_injective hr'
      simp only [Row.start, zero_rpow hb.ne']; linarith
  rw [h1, le_div_iff₀ hl, ← div_le_iff₀ (by positivity), ← div_rpow hr.le hx.le,
    ← log_le_log_iff (by positivity) two_pos, log_rpow (by positivity)]

/-- **At some shape or at none.** A row whose range `[a, b]` is not its whole window `[l, r]` has the rule
at some shape exactly if `l = 0 < a`, or `l > 0` and `a * b > l * r`. -/
theorem middleRule_somewhere {row : Row} (h : row.Legal) {q r : ℝ} (hq : row.stop = q)
    (hr : row.r = r) (hne : row.l < row.start ∨ q < r) :
    (∃ beta, 0 < beta ∧ row.MiddleRule beta) ↔
      (row.l = 0 ∧ 0 < row.start) ∨ (0 < row.l ∧ row.l * r < row.start * q) := by
  obtain ⟨h0, h1, h2, h3⟩ := Row.ordered h hq hr
  set l := row.l with hl
  set a := row.start with ha
  have rule : ∀ beta, row.MiddleRule beta ↔ l ^ beta + r ^ beta ≤ a ^ beta + q ^ beta := by
    intro beta
    constructor
    · exact fun hm => hm q r hq hr
    · intro hm q' r' hq' hr'
      rw [hq] at hq'; rw [hr] at hr'
      obtain rfl := WithTop.coe_injective hq'
      obtain rfl := WithTop.coe_injective hr'
      exact hm
  simp only [rule]
  have lt : ∀ x y b : ℝ, 0 ≤ x → x < y → 0 < b → x ^ b < y ^ b := fun x y b hx hxy hb =>
    rpow_lt_rpow hx hxy hb
  have le : ∀ x y b : ℝ, 0 ≤ x → x ≤ y → 0 < b → x ^ b ≤ y ^ b := fun x y b hx hxy hb =>
    rpow_le_rpow hx hxy hb.le
  have hr0 : 0 < r := by
    rcases hne with h4 | h4 <;> linarith
  constructor
  · rintro ⟨b, hb, hm⟩
    rcases h0.eq_or_lt with h4 | h4
    · left
      refine ⟨h4.symm, lt_of_le_of_ne (h0.trans h1) fun h5 => ?_⟩
      rw [← h4, ← h5, zero_rpow hb.ne', zero_add, zero_add] at hm
      have h6 : q < r := hne.resolve_left (by rw [← h4, ← h5]; exact lt_irrefl _)
      exact absurd (lt q r b ((h0.trans h1).trans h2) h6 hb) (not_lt.mpr hm)
    · right
      refine ⟨h4, ?_⟩
      by_contra hcon
      -- with the product no greater the sum is smaller
      have ha0 : 0 < a := h4.trans_le h1
      have hq0 : 0 < q := ha0.trans_le h2
      have p1 : a ^ b * q ^ b ≤ l ^ b * r ^ b := by
        rw [← mul_rpow ha0.le hq0.le, ← mul_rpow h4.le hr0.le]
        exact rpow_le_rpow (by positivity) (not_lt.mp hcon) hb.le
      have hA : 0 < a ^ b := rpow_pos_of_pos ha0 _
      have k1 := le l a b h4.le h1 hb
      have k2 := le a q b ha0.le h2 hb
      have k3 := le q r b hq0.le h3 hb
      have k4 : 0 ≤ (a ^ b - l ^ b) * (r ^ b - a ^ b) := mul_nonneg (by linarith) (by linarith)
      rcases hne with h5 | h5
      · have k5 := lt l a b h4.le h5 hb
        rcases (h2.trans h3).eq_or_lt with h6 | h6
        · have e : q = r := le_antisymm h3 (h6 ▸ h2)
          rw [h6, e] at p1
          have := rpow_pos_of_pos hr0 b
          have k6 : r ^ b ≤ l ^ b := le_of_mul_le_mul_right p1 this
          rw [h6] at k5; linarith
        · have k6 := lt a r b ha0.le h6 hb
          have k7 : 0 < (a ^ b - l ^ b) * (r ^ b - a ^ b) := mul_pos (by linarith) (by linarith)
          nlinarith
      · have k5 := lt q r b hq0.le h5 hb
        nlinarith
  · rintro (⟨h4, h5⟩ | ⟨h4, h5⟩)
    · have hq0 : 0 < q := h5.trans_le h2
      have cont : ∀ x : ℝ, 0 < x → Tendsto (fun b : ℝ => x ^ b) (𝓝[>] 0) (𝓝 1) := by
        intro x hx
        have h6 : ContinuousAt (fun b : ℝ => x ^ b) 0 :=
          continuousAt_const.rpow continuousAt_id (Or.inl hx.ne')
        have h7 := h6.tendsto
        rw [rpow_zero] at h7
        exact h7.mono_left nhdsWithin_le_nhds
      obtain ⟨b, hb, hb0⟩ := (((cont r hr0).eventually_lt ((cont a h5).add (cont q hq0))
        (by norm_num)).and self_mem_nhdsWithin).exists
      have hb0 : 0 < b := hb0
      refine ⟨b, hb0, ?_⟩
      rw [h4, zero_rpow hb0.ne', zero_add]; exact hb.le
    · have ha0 : 0 < a := h4.trans_le h1
      have hq0 : 0 < q := ha0.trans_le h2
      have d : ∀ x : ℝ, 0 < x → HasDerivAt (fun b : ℝ => x ^ b) (log x) 0 := by
        intro x hx
        simpa using (hasStrictDerivAt_const_rpow hx 0).hasDerivAt
      have d1 := ((d a ha0).add (d q hq0)).sub ((d l h4).add (d r hr0))
      have hpos : 0 < log a + log q - (log l + log r) := by
        rw [← log_mul ha0.ne' hq0.ne', ← log_mul h4.ne' hr0.ne', sub_pos]
        exact log_lt_log (by positivity) h5
      have h6 := (hasDerivAt_iff_tendsto_slope.mp d1).mono_left
        (nhdsWithin_mono (0:ℝ) (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => ne_of_gt hx))
      obtain ⟨b, hb, hb0⟩ := ((h6.eventually_const_lt hpos).and self_mem_nhdsWithin).exists
      have hb0 : 0 < b := hb0
      refine ⟨b, hb0, ?_⟩
      simp only [slope_def_field, Pi.add_apply, Pi.sub_apply, rpow_zero, sub_zero] at hb
      have h7 := (div_pos_iff_of_pos_right hb0).mp hb
      linarith

/-! ## One row that has the rule, far out -/

/-- What is known ends sooner than the window, and the window has no end. -/
def Row.EndsOpen (row : Row) : Prop := row.EndsInside ∧ row.r = ⊤

lemma logMass_le_wider {B C : ℝ} (hB : 0 < B) (hBC : B ≤ C) {t : ℝ} (ht : 0 < t) :
    logMass (B : ℝ) t ≤ logMass (C : ℝ) t := by
  have h1 : exp (-(B * t)) < 1 := by rw [exp_lt_one_iff]; linarith [mul_pos hB ht]
  have h2 : exp (-(C * t)) ≤ exp (-(B * t)) := by
    rw [exp_le_exp]; linarith [mul_le_mul_of_nonneg_right hBC ht.le]
  exact log_le_log (by linarith) (by linarith)

/-- A chance to fail in a short time is not much smaller than the time. -/
lemma log_le_logMass {C t : ℝ} (hC : 0 < C) (ht : 0 < t) :
    log C + log t - C * t ≤ logMass (C : ℝ) t := by
  have hw : 0 < C * t := mul_pos hC ht
  have h1 := add_one_le_exp (C * t)
  have h2 : exp (C * t) * exp (-(C * t)) = 1 := by rw [← exp_add]; simp
  have h3 : C * t * exp (-(C * t)) ≤ 1 - exp (-(C * t)) := by
    nlinarith [exp_pos (-(C * t))]
  have h4 := log_le_log (by positivity) h3
  rw [log_mul hw.ne' (exp_ne_zero _), log_exp, log_mul hC.ne' ht.ne'] at h4
  exact (by linarith : log C + log t - C * t ≤ log C + log t + -(C * t)).trans h4

lemma rangeIn_le {A B C : ℝ} (hB : 0 < B) (hBC : B < C) (s : ℝ) :
    rangeIn A B C s ≤ -(A * exp s) := by
  have := logMass_le_wider hB hBC.le (exp_pos s)
  unfold rangeIn; linarith

lemma ruled_bounded {row : Row} (h : row.Legal) {beta : ℝ} (hb : 0 < beta)
    (hm : row.MiddleRule beta) : ∃ M, ∀ s, row.inLogRate beta s ≤ M := by
  have hn : 0 < row.n := h.1
  by_cases hr : row.r = ⊤
  · exact row_bounded h hr hb
  obtain ⟨r, hr⟩ := WithTop.ne_top_iff_exists.mp hr
  rcases row_kinds h hr.symm hb with ⟨-, -, e⟩ | ⟨A, B, C, hA, hB, hBC, -, -, -, e⟩ |
    ⟨A, C, K, hA, hC, -, h1, -, e⟩
  · exact ⟨0, fun s => (e s).le⟩
  · refine ⟨0, fun s => ?_⟩
    rw [e]
    have h1 := rangeIn_le (A := A) hB hBC s
    have h2 := mul_nonneg hA (exp_pos s).le
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (by linarith)
  · refine ⟨row.n * max (exactIn A C K 0) (K - log C + |C - A|), fun s => ?_⟩
    rw [e]
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    rcases le_total 0 s with hs | hs
    · exact (antitone_exactIn hC (h1.mp hm) hs).trans (le_max_left _ _)
    · refine le_trans ?_ (le_max_right _ _)
      have h2 := log_le_logMass hC (exp_pos s)
      rw [log_exp] at h2
      have h3 : (C - A) * exp s ≤ |C - A| := by
        refine (mul_le_mul_of_nonneg_right (le_abs_self _) (exp_pos s).le).trans ?_
        exact mul_le_of_le_one_right (abs_nonneg _) (exp_le_one_iff.mpr hs)
      unfold exactIn; linarith

lemma ruled_atTop {row : Row} (h : row.Legal) {beta : ℝ} (hb : 0 < beta) (hs : row.StartsInside) :
    Tendsto (row.inLogRate beta) atTop atBot := by
  have hn : 0 < row.n := h.1
  by_cases hr : row.r = ⊤
  · exact row_atTop h hr hb hs
  obtain ⟨r, hr⟩ := WithTop.ne_top_iff_exists.mp hr
  have far : ∀ a c : ℝ, 0 < a → Tendsto (fun s => c + -a * exp s) atTop atBot := fun a c ha =>
    tendsto_atBot_add_const_left _ _ (tendsto_exp_atTop.const_mul_atTop_of_neg (by linarith))
  rcases row_kinds h hr.symm hb with ⟨h1, -, -⟩ | ⟨A, B, C, -, hB, hBC, h1, -, -, e⟩ |
    ⟨A, C, K, hA, hC, -, -, -, e⟩
  · exact absurd (Row.says_of_inside (Or.inl hs)) h1
  · refine tendsto_atBot_mono (fun s => ?_) ((far A 0 (h1.mp hs)).const_mul_atBot hn)
    rw [e]
    exact mul_le_mul_of_nonneg_left (by linarith [rangeIn_le (A := A) hB hBC s]) hn.le
  · refine tendsto_atBot_mono' _ ?_ ((far (A / 2) (K + (-log (A / 2) - 1) - logMass (C : ℝ) 1)
      (half_pos hA)).const_mul_atBot hn)
    filter_upwards [eventually_ge_atTop 0] with s hs0
    rw [e]
    have h2 := logMass_mono (WithTop.coe_pos.mpr hC) one_pos (one_le_exp hs0)
    have h3 := line_sub_exp_le (half_pos hA) s
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    unfold exactIn; linarith

lemma ruled_not_falls {row : Row} (h : row.Legal) {beta : ℝ} (hb : 0 < beta)
    (hm : row.MiddleRule beta) {v : ℝ} (h1 : row.StartsInside → v ≤ 0) (h2 : row.EndsOpen → 0 ≤ v)
    (s : ℝ) : row.inLogRate beta s ≤ row.inLogRate beta (s + v) := by
  have hn : 0 < row.n := h.1
  by_cases hr : row.r = ⊤
  · exact row_not_falls h hr hb h1 (fun he => h2 ⟨he, hr⟩) s
  obtain ⟨r, hr⟩ := WithTop.ne_top_iff_exists.mp hr
  rcases row_kinds h hr.symm hb with ⟨-, -, e⟩ | ⟨A, B, C, -, hB, hBC, h3, h4, -, e⟩ |
    ⟨A, C, K, -, hC, h3, h4, -, e⟩
  · rw [e, e]
  · have h5 := h4.mp hm
    have hv := h1 (h3.mpr (by linarith))
    rw [e, e]
    exact mul_le_mul_of_nonneg_left (antitone_rangeIn hB hBC h5 (by linarith)) hn.le
  · have hv := h1 h3
    rw [e, e]
    exact mul_le_mul_of_nonneg_left (antitone_exactIn hC (h4.mp hm) (by linarith)) hn.le

/-! ## The sample -/

variable {p : ℕ}

/-- As `NotSeparated`, but of the rows that end inside only those in windows without an end count. -/
def NotSeparatedOpen (rows : List (PHRow p)) : Prop :=
  ∀ (c : ℝ) (kappa : Fin p → ℝ),
    (∀ r ∈ rows, (r.row.StartsInside → c + kappa ⬝ᵥ r.z ≤ 0) ∧
      (r.row.EndsOpen → 0 ≤ c + kappa ⬝ᵥ r.z)) → c = 0 ∧ kappa = 0

/-- **Strictly concave** in the log rate and all coefficients together, at a shape at which every row
has the middle rule. -/
theorem strictConcave_ruled {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : FullRank rows) {b : ℝ} (hb : 0 < b) (hm : ∀ r ∈ rows, r.row.MiddleRule b) :
    StrictConcaveOn ℝ univ (linLik rows b) := by
  refine ⟨convex_univ, fun k _ k' _ hne s t hs ht hst => ?_⟩
  have hex : ∃ r ∈ rows, r.row.Says ∧ k.1 + k.2 ⬝ᵥ r.z ≠ k'.1 + k'.2 ⬝ᵥ r.z := by
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, h2⟩ := hf (k.1 - k'.1) (k.2 - k'.2) fun r hrr hs => by
      rw [sub_dotProduct]; linarith [hcon r hrr hs]
    exact hne (Prod.ext (sub_eq_zero.mp h1) (sub_eq_zero.mp h2))
  have lin : ∀ z : Fin p → ℝ, (s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ z =
      s • (k.1 + k.2 ⬝ᵥ z) + t • (k'.1 + k'.2 ⬝ᵥ z) := by
    intro z
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct,
      smul_dotProduct, smul_eq_mul]
    ring
  have le : ∀ r ∈ rows, s * r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) +
      t * r.row.inLogRate b (k'.1 + k'.2 ⬝ᵥ r.z) ≤
      r.row.inLogRate b ((s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ r.z) := by
    intro r hrr
    rw [lin]
    exact ((concave_iff_middleRule (h r hrr) hb).mpr (hm r hrr)).2 (mem_univ _) (mem_univ _)
      hs.le ht.le hst
  have lt : ∃ r ∈ rows, s * r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) +
      t * r.row.inLogRate b (k'.1 + k'.2 ⬝ᵥ r.z) <
      r.row.inLogRate b ((s • k + t • k').1 + (s • k + t • k').2 ⬝ᵥ r.z) := by
    obtain ⟨r, hrr, hsays, hd⟩ := hex
    refine ⟨r, hrr, ?_⟩
    rw [lin]
    exact (strict_of_middleRule (h r hrr) hb (hm r hrr) hsays).2 (mem_univ _) (mem_univ _) hd
      hs ht hst
  have e : s • linLik rows b k + t • linLik rows b k' =
      (rows.map fun r => s * r.row.inLogRate b (k.1 + k.2 ⬝ᵥ r.z) +
        t * r.row.inLogRate b (k'.1 + k'.2 ⬝ᵥ r.z)).sum := by
    simp only [linLik, smul_eq_mul, List.sum_map_add, List.sum_map_mul_left]
  rw [e]
  exact List.sum_lt_sum _ _ le lt

/-- **Corollary 1 (b), when there is a best.** At a shape at which every row has the middle rule there
is a best scale with best coefficients if and only if no mix of the 1 and the covariates, but the empty
one, is at most 0 for each row that starts inside its window and at least 0 for each that ends inside a
window without an end. The shape is not in that condition. -/
theorem best_iff_middleRule {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : FullRank rows) {beta : ℝ} (hb : 0 < beta) (hm : ∀ r ∈ rows, r.row.MiddleRule beta) :
    beta ∈ bestPHShapes rows ↔ NotSeparatedOpen rows := by
  have hc := strictConcave_ruled h hf hb hm
  rw [← curveSet_linLik]
  constructor
  · rintro ⟨-, k, hk⟩ c kappa hdir
    by_contra hne
    have h1 : linLik rows beta k ≤ linLik rows beta (k + (c, kappa)) := by
      refine List.sum_le_sum fun r hrr => ?_
      have e : (k + (c, kappa)).1 + (k + (c, kappa)).2 ⬝ᵥ r.z =
          (k.1 + k.2 ⬝ᵥ r.z) + (c + kappa ⬝ᵥ r.z) := by
        simp only [Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
      rw [e]
      exact ruled_not_falls (h r hrr) hb (hm r hrr) (hdir r hrr).1 (hdir r hrr).2 _
    have h2 := hk.lt hc (mem_univ (k + (c, kappa))) (fun he => ?_)
    · exact absurd h1 (not_le.mpr h2)
    · have h3 : (c, kappa) = (0 : ℝ × (Fin p → ℝ)) := by simpa using he
      exact hne ⟨congrArg Prod.fst h3, congrArg Prod.snd h3⟩
  · intro hsep
    refine ⟨hb, exists_highest_of_lines hc.concaveOn (linLik_continuous h hb) fun d hd => ?_⟩
    have hex : ∃ r ∈ rows, (r.row.StartsInside ∧ 0 < d.1 + d.2 ⬝ᵥ r.z) ∨
        (r.row.EndsOpen ∧ d.1 + d.2 ⬝ᵥ r.z < 0) := by
      by_contra hcon
      push Not at hcon
      obtain ⟨h1, h2⟩ := hsep d.1 d.2 fun r hrr => hcon r hrr
      exact hd (Prod.ext h1 h2)
    have hlim : Tendsto (fun t : ℝ => linLik rows beta (t • d)) atTop atBot := by
      have e : ∀ (t : ℝ) (z : Fin p → ℝ), (t • d).1 + (t • d).2 ⬝ᵥ z = (d.1 + d.2 ⬝ᵥ z) * t := by
        intro t z
        simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul]; ring
      simp only [linLik, e]
      refine sum_atBot (F := fun r t => r.row.inLogRate beta ((d.1 + d.2 ⬝ᵥ r.z) * t)) ?_ ?_
      · intro r hrr
        obtain ⟨M, hM⟩ := ruled_bounded (h r hrr) hb (hm r hrr)
        exact ⟨M, fun t => hM _⟩
      · obtain ⟨r, hrr, ⟨hs, hv⟩ | ⟨hs, hv⟩⟩ := hex
        · exact ⟨r, hrr, (ruled_atTop (h r hrr) hb hs).comp (tendsto_id.const_mul_atTop hv)⟩
        · exact ⟨r, hrr, (row_atBot (h r hrr) hs.2 hb hs.1).comp
            (tendsto_id.const_mul_atTop_of_neg hv)⟩
    obtain ⟨t, ht, ht0⟩ := ((hlim.eventually_lt_atBot (linLik rows beta 0)).and
      (eventually_gt_atTop 0)).exists
    exact ⟨t, ht0, ht⟩

/-- So there is a best at every shape up to one at which every row has the rule, or at none of them. -/
theorem best_below {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hf : FullRank rows)
    {beta₁ : ℝ} (hm : ∀ r ∈ rows, r.row.MiddleRule beta₁) :
    (∀ beta, 0 < beta → beta ≤ beta₁ → beta ∈ bestPHShapes rows) ∨
      ∀ beta, 0 < beta → beta ≤ beta₁ → beta ∉ bestPHShapes rows := by
  have iff : ∀ beta, 0 < beta → beta ≤ beta₁ → (beta ∈ bestPHShapes rows ↔ NotSeparatedOpen rows) :=
    fun beta hb hle => best_iff_middleRule h hf hb fun r hr =>
      middleRule_mono (h r hr) hb hle (hm r hr)
  by_cases hsep : NotSeparatedOpen rows
  · exact Or.inl fun beta hb hle => (iff beta hb hle).mpr hsep
  · exact Or.inr fun beta hb hle hc => hsep ((iff beta hb hle).mp hc)

/-! ## The curve below a shape -/

/-- Only what is near counts for a peak. -/
lemma isPeakOf_inter {X : Type*} [TopologicalSpace X] {f : X → ℝ} {S O : Set X} {x : X}
    (hO : IsOpen O) (hx : x ∈ O) : IsPeakOf f (S ∩ O) x ↔ IsPeakOf f S x := by
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨h1.1, ?_⟩
    filter_upwards [h2, hO.mem_nhds hx] with y hy hyO hyS hne using hy ⟨hyS, hyO⟩ hne
  · rintro ⟨h1, h2⟩
    refine ⟨⟨h1, hx⟩, ?_⟩
    filter_upwards [h2] with y hy hyS hne using hy hyS.1 hne

/-- Below a shape at which every row has the middle rule, `(alpha, beta, gamma)` is a peak if and only
if `alpha` and `gamma` are the best at `beta`, and `beta` is a peak of the curve. -/
theorem isPHPeak_iff_curve_below {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : FullRank rows) {beta₁ : ℝ} (hm : ∀ r ∈ rows, r.row.MiddleRule beta₁) {alpha beta : ℝ}
    {gamma : Fin p → ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hb₁ : beta < beta₁) :
    IsPHPeak rows alpha beta gamma ↔
      (∀ a g, 0 < a → phLogLik rows a beta g ≤ phLogLik rows alpha beta gamma) ∧
        IsPeakOf (bestPHLik rows) (bestPHShapes rows) beta := by
  have H : ∀ b ∈ Ioo 0 beta₁, StrictConcaveOn ℝ univ (linLik rows b) := fun b hb =>
    strictConcave_ruled h hf hb.1 fun r hr => middleRule_mono (h r hr) hb.1 hb.2.le (hm r hr)
  have hcont : ContinuousOn (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2)
      (Ioo 0 beta₁ ×ˢ univ) :=
    (continuousOn_linLik h).mono (prod_mono (fun b hb => hb.1) subset_rfl)
  have key := isPeak_iff_highCurve isOpen_Ioo isOpen_univ hcont H
    (b := beta) (k := (logRate alpha beta, gamma))
  have e1 : (Ioo 0 beta₁ ×ˢ univ : Set (ℝ × (ℝ × (Fin p → ℝ)))) =
      (Ioi 0 ×ˢ univ) ∩ (Iio beta₁ ×ˢ univ) := by
    ext q; simp [and_comm]
  have e2 : curveSet (linLik rows) (Ioo 0 beta₁) univ = bestPHShapes rows ∩ Iio beta₁ := by
    rw [← curveSet_linLik]
    ext b
    exact ⟨fun hb => ⟨⟨hb.1.1, hb.2⟩, hb.1.2⟩, fun hb => ⟨⟨hb.1.1, hb.2⟩, hb.1.2⟩⟩
  rw [e1, e2, isPeakOf_inter (isOpen_Iio.prod isOpen_univ) (show (beta, (logRate alpha beta, gamma)) ∈
    Iio beta₁ ×ˢ (univ : Set (ℝ × (Fin p → ℝ))) from ⟨hb₁, mem_univ _⟩),
    isPeakOf_inter isOpen_Iio hb₁] at key
  rw [isPHPeak_iff_logRate ha hb, key]
  constructor
  · rintro ⟨hbR, he, hp⟩
    refine ⟨(highest_iff ha hb).mp ?_, isPeakOf_congr (highCurve_linLik rows) hp⟩
    rw [he]
    have h1 := hbR.1
    rw [← curveSet_linLik] at h1
    exact highestAt_spec h1.2
  · rintro ⟨hmax, hp⟩
    have h1 := (highest_iff ha hb).mpr hmax
    exact ⟨⟨hp.1, hb₁⟩, (Highest.unique (H beta ⟨hb, hb₁⟩) h1 (highestAt_spec ⟨_, h1⟩)).symm,
      isPeakOf_congr (highCurve_linLik rows).symm hp⟩

/-- **Corollary 1 (b).** Let the rows be legal, in any windows, and the covariates of full rank, and let
every row have the middle rule at the shape `beta₁`. Then the peaks of the log-likelihood with a shape
below `beta₁` are one to one with the peaks of the curve below `beta₁`. -/
theorem ph_peaks_of_curve_below {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal)
    (hf : FullRank rows) {beta₁ : ℝ} (hm : ∀ r ∈ rows, r.row.MiddleRule beta₁) :
    BijOn (fun q : ℝ × ℝ × (Fin p → ℝ) => q.2.1)
      {q | IsPHPeak rows q.1 q.2.1 q.2.2 ∧ q.2.1 < beta₁}
      {beta | IsPeakOf (bestPHLik rows) (bestPHShapes rows) beta ∧ beta < beta₁} := by
  refine ⟨?_, ?_, ?_⟩
  · rintro q ⟨hq, hq₁⟩
    exact ⟨((isPHPeak_iff_curve_below h hf hm hq.1 hq.2.1 hq₁).mp hq).2, hq₁⟩
  · rintro ⟨a, b, g⟩ ⟨hq, hq₁⟩ ⟨a', b', g'⟩ ⟨hq', -⟩ (rfl : b = b')
    have ha : 0 < a := hq.1
    have ha' : 0 < a' := hq'.1
    have hb : 0 < b := hq.2.1
    have hc := strictConcave_ruled h hf hb fun r hr =>
      middleRule_mono (h r hr) hb (le_of_lt hq₁) (hm r hr)
    have h1 := (highest_iff ha hb).mpr ((isPHPeak_iff_curve_below h hf hm ha hb hq₁).mp hq).1
    have h2 := (highest_iff ha' hb).mpr ((isPHPeak_iff_curve_below h hf hm ha' hb hq₁).mp hq').1
    have e := Highest.unique hc h2 h1
    have e1 : logRate a b = logRate a' b := congrArg Prod.fst e
    have e2 : g = g' := congrArg Prod.snd e
    have e3 : a = a' := by rw [← scaleAt_logRate ha hb, e1, scaleAt_logRate ha' hb]
    rw [e2, e3]
  · rintro beta ⟨hbeta, hb₁⟩
    obtain ⟨hb, alpha, gamma, ha, hmax⟩ := hbeta.1
    exact ⟨(alpha, beta, gamma),
      ⟨(isPHPeak_iff_curve_below h hf hm ha hb hb₁).mpr ⟨hmax, hbeta⟩, hb₁⟩, rfl⟩

end Surpyval

#print axioms Surpyval.middleRule_shapes
#print axioms Surpyval.middleRule_exact
#print axioms Surpyval.middleRule_somewhere
#print axioms Surpyval.best_iff_middleRule
#print axioms Surpyval.best_below
#print axioms Surpyval.ph_peaks_of_curve_below
