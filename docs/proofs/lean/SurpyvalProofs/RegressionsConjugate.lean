import SurpyvalProofs.RegressionsCeiling

/-!
# The other baselines: how much `g*` bends

Lemma 7 of `docs/proofs/regressions.rst`: the second slope of `g*` is one over `|g''|` (`conj_slope`, `conj_bend`), `|g''|` rises, falls, or rises and then falls (`bend_risesThenFalls`), so that its least over a cell's numbers is at an end (`bend_least_at_end`, `gbar_of_ends`). And which numbers are slopes: `slopes_odds`, `slopes_haz`.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsConjugate

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsCurves Surpyval.RegressionsCeiling

/-! ## The slope and the second slope of `g*` -/

/-- **Lemma 7**, its first part: at the slope of `g` at `z`, `g*` has the slope `-z`, and the slope of that is `1 / |g''(z)|`. Asked of `g` is a second slope that is below 0 and continuous. -/
theorem conj_slope_bend (K : Law) (q : Part) {g'' : ℝ → ℝ} (hg : ∀ z, HasDerivAt (gSlope K q) (g'' z) z) (hc : Continuous g'') (neg : ∀ z, g'' z < 0) (z : ℝ) :
    HasDerivAt (conj K q) (-z) (gSlope K q z) ∧ HasDerivAt (deriv (conj K q)) (1 / |g'' z|) (gSlope K q z) := by
  have strict : ∀ z, HasStrictDerivAt (gSlope K q) (g'' z) z := fun z => hasStrictDerivAt_of_hasDerivAt_of_continuousAt (Eventually.of_forall hg) hc.continuousAt
  have inj : Function.Injective (gSlope K q) := (strictAnti_of_hasDerivAt_neg hg neg).injective
  -- the slope, at each place
  have first : ∀ z, HasDerivAt (conj K q) (-z) (gSlope K q z) := fun z => by
    set Z := (strict z).localInverse (gSlope K q) (g'' z) z (neg z).ne with hZ
    have dZ : HasDerivAt Z (g'' z)⁻¹ (gSlope K q z) := ((strict z).to_localInverse (neg z).ne).hasDerivAt
    have ev : ∀ᶠ s in 𝓝 (gSlope K q z), gSlope K q (Z s) = s := ((strict z).hasStrictFDerivAt_equiv (neg z).ne).eventually_right_inverse
    have Zz : Z (gSlope K q z) = z := inj ev.self_of_nhds
    have e : conj K q =ᶠ[𝓝 (gSlope K q z)] fun s => gOf K q (Z s) - s * Z s := by
      filter_upwards [ev] with s hs
      have := (conj_at K q (Z s)).2; rwa [hs] at this
    have d1 : HasDerivAt (fun s => gOf K q (Z s)) (gSlope K q z * (g'' z)⁻¹) (gSlope K q z) := by
      have a := g_hasDeriv K q (Z (gSlope K q z)); have := a.comp _ dZ; rw [Zz] at this; exact this
    have d2 : HasDerivAt (fun s => s * Z s) (1 * Z (gSlope K q z) + gSlope K q z * (g'' z)⁻¹) (gSlope K q z) := (hasDerivAt_id _).mul dZ
    refine ((d1.sub d2).congr_deriv ?_).congr_of_eventuallyEq e
    rw [Zz]; ring
  refine ⟨first z, ?_⟩
  set Z := (strict z).localInverse (gSlope K q) (g'' z) z (neg z).ne with hZ
  have dZ : HasDerivAt Z (g'' z)⁻¹ (gSlope K q z) := ((strict z).to_localInverse (neg z).ne).hasDerivAt
  have ev : ∀ᶠ s in 𝓝 (gSlope K q z), gSlope K q (Z s) = s := ((strict z).hasStrictFDerivAt_equiv (neg z).ne).eventually_right_inverse
  refine (dZ.neg.congr_deriv ?_).congr_of_eventuallyEq ?_
  · rw [abs_of_neg (neg z), one_div, inv_neg]
  · filter_upwards [ev] with s hs
    have := (first (Z s)).deriv; rw [hs] at this; exact this

/-! ## `|g''|` of the two laws -/

/-- `s = w / (e^w - 1)`, the slope of `log (1 - e^(-w))` by `log w`. -/
noncomputable def share (w : ℝ) : ℝ := w / (exp w - 1)

lemma em1_pos {w : ℝ} (h : 0 < w) : 0 < exp w - 1 := by linarith [add_one_lt_exp h.ne']

lemma share_pos {w : ℝ} (h : 0 < w) : 0 < share w := div_pos h (em1_pos h)

lemma share_lt_one {w : ℝ} (h : 0 < w) : share w < 1 := by rw [share, div_lt_one (em1_pos h)]; linarith [add_one_lt_exp h.ne']

/-- `q = w + s - 1`. -/
noncomputable def rest (w : ℝ) : ℝ := w + share w - 1

lemma rest_pos {w : ℝ} (h : 0 < w) : 0 < rest w := by
  have e := em1_pos h
  have a : 1 - w < exp (-w) := by linarith [add_one_lt_exp (neg_ne_zero.2 h.ne')]
  have b : (1 - w) * exp w < 1 := by
    have := mul_lt_mul_of_pos_right a (exp_pos w); rwa [← exp_add, neg_add_cancel, exp_zero] at this
  have : rest w = (1 - (1 - w) * exp w) / (exp w - 1) := by unfold rest share; field_simp; ring
  rw [this]; exact div_pos (by linarith) e

lemma share_slope {w : ℝ} (h : 0 < w) : HasDerivAt share (-(share w * rest w) / w) w := by
  have e := em1_pos h
  refine ((hasDerivAt_id w).div ((hasDerivAt_exp w).sub_const 1) e.ne').congr_deriv ?_
  unfold rest share; simp only [id]; field_simp; ring

/-- `|g''|` as the page has it, by the `z` of the row. -/
noncomputable def bendHaz : Part → ℝ → ℝ
  | .exact, z => exp z
  | .running, z => exp z
  | .found, z => share (exp z) * rest (exp z)

noncomputable def bendOdds : Part → ℝ → ℝ
  | .exact, z => 2 * (logisticLaw.F z * (1 - logisticLaw.F z))
  | .running, z => logisticLaw.F z * (1 - logisticLaw.F z)
  | .found, z => logisticLaw.F z * (1 - logisticLaw.F z)

/-- The slopes under the hazards: `1 - w`, `-w` and `w / (e^w - 1)`. -/
lemma slope_haz (q : Part) (z : ℝ) : gSlope minLaw q z = match q with | .exact => 1 - exp z | .running => -exp z | .found => share (exp z) := by
  cases q with
  | exact => rfl
  | running =>
    show -(exp (z - exp z) / (1 - (1 - exp (-exp z)))) = -exp z
    rw [sub_sub_cancel, sub_eq_add_neg, exp_add]; field_simp
  | found =>
    show exp (z - exp z) / (1 - exp (-exp z)) = share (exp z)
    have e := em1_pos (exp_pos z)
    have e2 : 1 - exp (-exp z) = (exp (exp z) - 1) / exp (exp z) := by rw [exp_neg]; field_simp
    rw [e2, exp_sub, share]; field_simp

lemma logistic_F_exp (z : ℝ) : logisticLaw.F z = exp z / (1 + exp z) := by
  show 1 / (1 + exp (-z)) = _
  rw [exp_neg]; have := exp_pos z; field_simp; ring

lemma logistic_f (z : ℝ) : logisticLaw.f z = logisticLaw.F z * (1 - logisticLaw.F z) := by
  rw [logistic_F_exp]
  show exp (z - 2 * log (1 + exp z)) = _
  have p : 0 < 1 + exp z := by positivity
  rw [exp_sub, two_mul, exp_add, exp_log p]; field_simp; ring

lemma logistic_h' (z : ℝ) : logisticLaw.h' z = 1 - 2 * logisticLaw.F z := by rw [logistic_F_exp]; rfl

/-- And under the odds: `1 - 2p`, `-p` and `1 - p`. -/
lemma slope_odds (q : Part) (z : ℝ) : gSlope logisticLaw q z = match q with | .exact => 1 - 2 * logisticLaw.F z | .running => -logisticLaw.F z | .found => 1 - logisticLaw.F z := by
  have e : logisticLaw.f z = logisticLaw.F z * (1 - logisticLaw.F z) := logistic_f z
  have p := logisticLaw.F_pos z; have q0 := one_sub logisticLaw z
  cases q with
  | exact => exact logistic_h' z
  | running => show -(logisticLaw.f z / (1 - logisticLaw.F z)) = _; rw [e]; field_simp
  | found => show logisticLaw.f z / logisticLaw.F z = _; rw [e]; field_simp

theorem bend_haz (q : Part) (z : ℝ) : HasDerivAt (gSlope minLaw q) (-bendHaz q z) z ∧ 0 < bendHaz q z := by
  have w0 := exp_pos z
  rw [show gSlope minLaw q = fun z => _ from funext (slope_haz q)]
  cases q with
  | exact => exact ⟨((hasDerivAt_exp z).const_sub 1), w0⟩
  | running => exact ⟨(hasDerivAt_exp z).fun_neg, w0⟩
  | found =>
    refine ⟨?_, mul_pos (share_pos w0) (rest_pos w0)⟩
    have := (share_slope w0).comp z (hasDerivAt_exp z)
    refine (show HasDerivAt (fun z => share (exp z)) _ z from this).congr_deriv ?_
    show _ = -(share (exp z) * rest (exp z)); field_simp

theorem bend_odds (q : Part) (z : ℝ) : HasDerivAt (gSlope logisticLaw q) (-bendOdds q z) z ∧ 0 < bendOdds q z := by
  have p := logisticLaw.F_pos z; have q0 := one_sub logisticLaw z
  have dF : HasDerivAt logisticLaw.F (logisticLaw.F z * (1 - logisticLaw.F z)) z := by
    have : HasDerivAt logisticLaw.F (logisticLaw.f z) z := logisticLaw.slope_F z
    rwa [logistic_f] at this
  rw [show gSlope logisticLaw q = fun z => _ from funext (slope_odds q)]
  cases q with
  | exact => exact ⟨((dF.const_mul 2).const_sub 1), by unfold bendOdds; positivity⟩
  | running => exact ⟨dF.fun_neg, mul_pos p q0⟩
  | found => exact ⟨dF.const_sub 1, mul_pos p q0⟩

/-! ## `|g''|` rises, falls, or rises and then falls -/

/-- Up to each place it rises, or from there on it falls. -/
def RisesThenFalls (f : ℝ → ℝ) : Prop := ∀ u, MonotoneOn f (Iic u) ∨ AntitoneOn f (Ici u)

/-- The least between two places is at one of them. -/
lemma RisesThenFalls.least {f : ℝ → ℝ} (h : RisesThenFalls f) {z u w : ℝ} (hu : u ∈ uIcc z w) : min (f z) (f w) ≤ f u := by
  rcases le_total z w with hz | hz
  · rw [uIcc_of_le hz] at hu
    rcases h u with m | m
    · exact (min_le_left _ _).trans (m hu.1 (mem_Iic.2 le_rfl) hu.1)
    · exact (min_le_right _ _).trans (m (mem_Ici.2 le_rfl) hu.2 hu.2)
  · rw [uIcc_of_ge hz] at hu
    rcases h u with m | m
    · exact (min_le_right _ _).trans (m hu.1 (mem_Iic.2 le_rfl) hu.1)
    · exact (min_le_left _ _).trans (m (mem_Ici.2 le_rfl) hu.2 hu.2)

/-- `2 sinh`. -/
lemma sinh_ge {w : ℝ} (h : 0 ≤ w) : 2 * w ≤ exp w - exp (-w) := by
  have := self_le_sinh_iff.2 h; rw [sinh_eq] at this; linarith

/-- `(1 - s) / w` does not rise, and `w + 2s` does not fall. -/
lemma share_facts {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) : (1 - share b) / b ≤ (1 - share a) / a ∧ a + 2 * share a ≤ b + 2 * share b := by
  have pos : ∀ w ∈ Icc a b, 0 < w := fun w hw => ha.trans_le hw.1
  constructor
  · have d : ∀ w, 0 < w → HasDerivAt (fun w => (1 - share w) / w) (-(1 / w ^ 2) + exp w / (exp w - 1) ^ 2) w := fun w hw => by
      have e := em1_pos hw
      refine (((share_slope hw).const_sub 1).div (hasDerivAt_id w) hw.ne').congr_deriv ?_
      unfold rest share; simp only [id]; field_simp; ring
    refine antitoneOn_of_deriv_nonpos (convex_Icc a b) (fun w hw => (d w (pos w hw)).continuousAt.continuousWithinAt) (fun w hw => (d w (pos w (interior_subset hw))).differentiableAt.differentiableWithinAt) (fun w hw => ?_) (left_mem_Icc.2 hab) (right_mem_Icc.2 hab) hab
    have w0 := pos w (interior_subset hw)
    rw [(d w w0).deriv]
    have e := em1_pos w0
    -- `w ≤ 2 sinh (w / 2)`
    have s := sinh_ge (half_pos w0).le
    have s2 : w * exp (w / 2) ≤ exp w - 1 := by
      have := mul_le_mul_of_nonneg_right s (exp_pos (w / 2)).le
      rw [sub_mul, ← exp_add, ← exp_add, add_halves, neg_add_cancel, exp_zero] at this; linarith
    have s3 : w ^ 2 * exp w ≤ (exp w - 1) ^ 2 := by
      have := pow_le_pow_left₀ (by positivity) s2 2
      rwa [mul_pow, ← exp_natCast_mul, show ((2 : ℕ) : ℝ) * (w / 2) = w by push_cast; ring] at this
    have : exp w / (exp w - 1) ^ 2 ≤ 1 / w ^ 2 := by rw [div_le_div_iff₀ (by positivity) (by positivity)]; linarith
    linarith
  · have d : ∀ w, 0 < w → HasDerivAt (fun w => w + 2 * share w) (1 + 2 * (-(share w * rest w) / w)) w := fun w hw => (hasDerivAt_id w).add ((share_slope hw).const_mul 2)
    refine monotoneOn_of_deriv_nonneg (convex_Icc a b) (fun w hw => (d w (pos w hw)).continuousAt.continuousWithinAt) (fun w hw => (d w (pos w (interior_subset hw))).differentiableAt.differentiableWithinAt) (fun w hw => ?_) (left_mem_Icc.2 hab) (right_mem_Icc.2 hab) hab
    have w0 := pos w (interior_subset hw)
    rw [(d w w0).deriv]
    have e := em1_pos w0
    have s := sinh_ge w0.le
    have s2 : 2 * w * exp w ≤ exp w ^ 2 - 1 := by
      have := mul_le_mul_of_nonneg_right s (exp_pos w).le
      rw [sub_mul, ← exp_add (-w), neg_add_cancel, exp_zero] at this; nlinarith
    have : 1 + 2 * (-(share w * rest w) / w) = (exp w ^ 2 - 1 - 2 * w * exp w) / (exp w - 1) ^ 2 := by unfold rest share; field_simp; ring
    rw [this]; exact div_nonneg (by linarith) (by positivity)

/-- **Lemma 7**, for a unit found failed under the hazards: `s q` rises in `z`, and from some place on falls. Its slope is `s [w - q (q + s)]`. -/
theorem found_risesThenFalls : RisesThenFalls (bendHaz .found) := by
  have d : ∀ z, HasDerivAt (bendHaz .found) (share (exp z) * (exp z - rest (exp z) * (rest (exp z) + share (exp z)))) z := fun z => by
    have w0 := exp_pos z
    have d1 : HasDerivAt (fun z => share (exp z)) (-(share (exp z) * rest (exp z))) z := by
      have := (share_slope w0).comp z (hasDerivAt_exp z)
      refine (show HasDerivAt (fun z => share (exp z)) _ z from this).congr_deriv ?_; field_simp
    have d2 : HasDerivAt (fun z => rest (exp z)) (exp z + -(share (exp z) * rest (exp z))) z := ((hasDerivAt_exp z).add d1).sub_const 1
    refine (d1.mul d2).congr_deriv ?_; ring
  -- `q (q + s) / w` does not fall
  have r : ∀ a b, 0 < a → a ≤ b → rest a * (rest a + share a) / a ≤ rest b * (rest b + share b) / b := fun a b ha hab => by
    have hb := ha.trans_le hab
    obtain ⟨f1, f2⟩ := share_facts ha hab
    have ea : ∀ w, 0 < w → rest w * (rest w + share w) / w = (1 - (1 - share w) / w) * (w + 2 * share w - 1) := fun w hw => by unfold rest; field_simp; ring
    rw [ea a ha, ea b hb]
    have p1 : 0 ≤ 1 - (1 - share b) / b := by rw [sub_nonneg, div_le_one hb]; have := rest_pos hb; unfold rest at this; linarith
    have p2 : 0 ≤ a + 2 * share a - 1 := by have := rest_pos ha; have := share_pos ha; unfold rest at *; linarith
    exact mul_le_mul (by linarith) (by linarith) p2 p1
  intro u
  rcases le_total (rest (exp u) * (rest (exp u) + share (exp u)) / exp u) 1 with h | h
  · left
    refine monotoneOn_of_deriv_nonneg (convex_Iic u) (fun z _ => (d z).continuousAt.continuousWithinAt) (fun z _ => (d z).differentiableAt.differentiableWithinAt) fun z hz => ?_
    rw [(d z).deriv]
    have a := (r (exp z) (exp u) (exp_pos z) (exp_le_exp.2 (interior_subset hz))).trans h
    rw [div_le_one (exp_pos z)] at a
    exact mul_nonneg (share_pos (exp_pos z)).le (by linarith)
  · right
    refine antitoneOn_of_deriv_nonpos (convex_Ici u) (fun z _ => (d z).continuousAt.continuousWithinAt) (fun z _ => (d z).differentiableAt.differentiableWithinAt) fun z hz => ?_
    rw [(d z).deriv]
    have a := h.trans (r (exp u) (exp z) (exp_pos u) (exp_le_exp.2 (interior_subset hz)))
    rw [one_le_div (exp_pos z)] at a
    exact mul_nonpos_of_nonneg_of_nonpos (share_pos (exp_pos z)).le (by linarith)

/-- **Lemma 7** of regressions.rst, its second part: `|g''|` rises, or falls, or rises and then falls, for both laws and each part. By the `z` of the row; the slope `s` falls as `z` rises (`gSlope_anti`), so it is the same by `s`. -/
theorem bend_risesThenFalls (q : Part) : RisesThenFalls (bendHaz q) ∧ RisesThenFalls (bendOdds q) := by
  have odd : RisesThenFalls fun z => logisticLaw.F z * (1 - logisticLaw.F z) := fun u => by
    have F := logisticLaw.F_strictMono.monotone
    rcases le_total (logisticLaw.F u) (1 / 2) with h | h
    · left; intro a ha b hb hab
      have x := F hab; have y := (F (mem_Iic.1 hb)).trans h; show _ * _ ≤ _ * _; nlinarith
    · right; intro a ha b hb hab
      have x := F hab; have y := h.trans (F (mem_Ici.1 ha)); show _ * _ ≤ _ * _; nlinarith
  constructor
  · cases q with
    | exact => exact fun u => Or.inl (exp_monotone.monotoneOn _)
    | running => exact fun u => Or.inl (exp_monotone.monotoneOn _)
    | found => exact found_risesThenFalls
  · cases q with
    | exact => exact fun u => (odd u).imp (fun m a ha b hb hab => mul_le_mul_of_nonneg_left (m ha hb hab) zero_le_two) (fun m a ha b hb hab => mul_le_mul_of_nonneg_left (m ha hb hab) zero_le_two)
    | running => exact odd
    | found => exact odd

/-- The two laws of `z` that the package has, with their `|g''|`. -/
inductive TwoLaws : Law → (Part → ℝ → ℝ) → Prop where
  | haz : TwoLaws minLaw bendHaz
  | odds : TwoLaws logisticLaw bendOdds

variable {K : Law} {bend : Part → ℝ → ℝ}

lemma TwoLaws.facts (h : TwoLaws K bend) (q : Part) : (∀ z, HasDerivAt (gSlope K q) (-bend q z) z) ∧ (∀ z, 0 < bend q z) ∧ RisesThenFalls (bend q) := by
  cases h with
  | haz => exact ⟨fun z => (bend_haz q z).1, fun z => (bend_haz q z).2, (bend_risesThenFalls q).1⟩
  | odds => exact ⟨fun z => (bend_odds q z).1, fun z => (bend_odds q z).2, (bend_risesThenFalls q).2⟩

lemma gSlope_anti (h : TwoLaws K bend) (q : Part) : StrictAnti (gSlope K q) :=
  strictAnti_of_hasDerivAt_neg (h.facts q).1 fun z => neg_neg_of_pos ((h.facts q).2.1 z)

/-- **Lemma 7** of regressions.rst, its last sentence: between two slopes, the second slope of `g*` is at most the larger of its values at the two. -/
theorem gbar_of_ends (h : TwoLaws K bend) (q : Part) {z u w : ℝ} (h1 : gSlope K q w ≤ gSlope K q u) (h2 : gSlope K q u ≤ gSlope K q z) : 1 / bend q u ≤ max (1 / bend q z) (1 / bend q w) := by
  have m := (h.facts q).2.2.least (z := z) (w := w) (u := u) (by
    have a := (gSlope_anti h q).le_iff_ge.1 h1; have b := (gSlope_anti h q).le_iff_ge.1 h2
    rw [uIcc_of_le (b.trans a)]; exact ⟨b, a⟩)
  have pz := (h.facts q).2.1 z; have pw := (h.facts q).2.1 w
  rcases min_le_iff.1 m with a | a
  · exact (one_div_le_one_div_of_le pz a).trans (le_max_left _ _)
  · exact (one_div_le_one_div_of_le pw a).trans (le_max_right _ _)

/-- The formulas that `_most_conjugate` has for `|g''|` by the slope `s`. -/
theorem bend_by_slope (q : Part) (z : ℝ) :
    (bendHaz q z = match q with | .exact => 1 - gSlope minLaw q z | .running => -gSlope minLaw q z | .found => gSlope minLaw q z * (exp z - (1 - gSlope minLaw q z))) ∧
    (bendOdds q z = match q with | .exact => 2 * ((1 + gSlope logisticLaw q z) / 2 * (1 - (1 + gSlope logisticLaw q z) / 2)) | _ => |gSlope logisticLaw q z| * (1 - |gSlope logisticLaw q z|)) := by
  have p := logisticLaw.F_pos z; have q0 := one_sub logisticLaw z
  rw [slope_haz, slope_odds]
  cases q with
  | exact => simp only [bendHaz, bendOdds]; constructor <;> ring
  | running => simp only [bendHaz, bendOdds]; rw [abs_neg, abs_of_pos p]; exact ⟨by ring, rfl⟩
  | found => simp only [bendHaz, bendOdds, rest]; rw [abs_of_pos q0]; constructor <;> ring

/-! ## Which numbers are slopes -/

/-- Under the odds: those from -1 to 1, from -1 to 0, and from 0 to 1. -/
theorem slopes_odds (q : Part) (s : ℝ) : (∃ z, gSlope logisticLaw q z = s) ↔ match q with | .exact => -1 < s ∧ s < 1 | .running => -1 < s ∧ s < 0 | .found => 0 < s ∧ s < 1 := by
  have F : ∀ p : ℝ, 0 < p → p < 1 → ∃ z, logisticLaw.F z = p := fun p h0 h1 => by
    have q0 : 0 < 1 - p := by linarith
    refine ⟨-log ((1 - p) / p), ?_⟩
    show 1 / (1 + exp (-(-log ((1 - p) / p)))) = p
    rw [neg_neg, exp_log (div_pos q0 h0)]; field_simp; ring
  constructor
  · rintro ⟨z, rfl⟩
    have p := logisticLaw.F_pos z; have q0 := logisticLaw.F_lt_one z
    rw [slope_odds]; cases q <;> simp only <;> constructor <;> linarith
  · intro h
    cases q with
    | exact => obtain ⟨z, hz⟩ := F ((1 - s) / 2) (by linarith [h.2]) (by linarith [h.1]); exact ⟨z, by rw [slope_odds]; simp only [hz]; ring⟩
    | running => obtain ⟨z, hz⟩ := F (-s) (by linarith [h.2]) (by linarith [h.1]); exact ⟨z, by rw [slope_odds]; simp only [hz]; ring⟩
    | found => obtain ⟨z, hz⟩ := F (1 - s) (by linarith [h.2]) (by linarith [h.1]); exact ⟨z, by rw [slope_odds]; simp only [hz]; ring⟩

/-- Under the hazards: those below 1, below 0, and from 0 to 1. -/
theorem slopes_haz (q : Part) (s : ℝ) : (∃ z, gSlope minLaw q z = s) ↔ match q with | .exact => s < 1 | .running => s < 0 | .found => 0 < s ∧ s < 1 := by
  constructor
  · rintro ⟨z, rfl⟩
    have w0 := exp_pos z
    rw [slope_haz]; cases q <;> simp only
    · linarith
    · linarith
    · exact ⟨share_pos w0, share_lt_one w0⟩
  · intro h
    cases q with
    | exact => exact ⟨log (1 - s), by rw [slope_haz]; simp only; rw [exp_log (by linarith [show s < 1 from h])]; ring⟩
    | running => exact ⟨log (-s), by rw [slope_haz]; simp only; rw [exp_log (by linarith [show s < 0 from h])]; ring⟩
    | found =>
      obtain ⟨s0, s1⟩ := h
      set a := 1 - s with ha
      have a0 : 0 < a := by linarith
      set b := 2 * (1 - s) / s with hb
      have b0 : 0 < b := by have : 0 < 1 - s := a0; positivity
      have hab : a ≤ b := by rw [hb, le_div_iff₀ s0]; nlinarith
      have ca : s ≤ share a := by
        have e := em1_pos a0
        have t : (1 - a) * exp a ≤ 1 := by
          have := mul_le_mul_of_nonneg_right (add_one_le_exp (-a)) (exp_pos a).le
          rw [← exp_add, neg_add_cancel, exp_zero] at this; linarith
        rw [share, le_div_iff₀ e]; nlinarith
      have cb : share b ≤ s := by
        have e := em1_pos b0
        have t := quadratic_le_exp_of_nonneg b0.le
        have sb : s * b = 2 * (1 - s) := by rw [hb]; field_simp
        rw [share, div_le_iff₀ e]; nlinarith
      obtain ⟨w, hw, e⟩ := intermediate_value_Icc' hab (f := share) (fun w hw => (share_slope (a0.trans_le hw.1)).continuousAt.continuousWithinAt) ⟨cb, ca⟩
      exact ⟨log w, by rw [slope_haz]; simp only; rw [exp_log (a0.trans_le hw.1), e]⟩

end Surpyval.RegressionsConjugate

#print axioms Surpyval.RegressionsConjugate.conj_slope_bend
#print axioms Surpyval.RegressionsConjugate.bend_haz
#print axioms Surpyval.RegressionsConjugate.bend_odds
#print axioms Surpyval.RegressionsConjugate.bend_risesThenFalls
#print axioms Surpyval.RegressionsConjugate.gbar_of_ends
#print axioms Surpyval.RegressionsConjugate.bend_by_slope
#print axioms Surpyval.RegressionsConjugate.slopes_odds
#print axioms Surpyval.RegressionsConjugate.slopes_haz
