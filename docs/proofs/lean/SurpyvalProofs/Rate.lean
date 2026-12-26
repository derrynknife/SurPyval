import SurpyvalProofs.Row
import SurpyvalProofs.Definitions

/-!
# One best scale at each shape

At a held shape `beta` the log-likelihood is looked at as a function of the rate
`lam = alpha ^ (-beta)`, which is one to one with the scale. Every row that makes sense gives a concave
function of it, whatever its window (`row_concave_rate`), and so does the sample (`sample_concave_rate`).
It is strictly concave if some row is *curved* (`sample_strict_rate`): a failure at a known age, or a
range narrower than its window that is not just a unit still running in a window without an end. In
every sample in which some row says something the log-likelihood rises strictly up to one best rate and
falls strictly from there on, or it is strictly monotone (`rate_shape`). This is Theorem 2 of
`docs/proofs/counting_peaks.rst` for the Weibull.
-/

open Real Set Filter Topology

namespace Surpyval

/-- The scale of the Weibull with the rate `lam = alpha ^ (-beta)`. -/
noncomputable def scaleAt (beta lam : ℝ) : ℝ := lam ^ (-1 / beta)

lemma scaleAt_pos {beta lam : ℝ} (hl : 0 < lam) : 0 < scaleAt beta lam := rpow_pos_of_pos hl _

/-- `scaleAt` is the scale with that rate. -/
lemma rate_scaleAt {beta lam : ℝ} (hb : 0 < beta) (hl : 0 < lam) :
    scaleAt beta lam ^ (-beta) = lam := by
  unfold scaleAt
  rw [← rpow_mul hl.le, show -1 / beta * -beta = 1 by field_simp, rpow_one]

/-- Every scale is the scale of its rate. -/
lemma scaleAt_rate {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    scaleAt beta (alpha ^ (-beta)) = alpha := by
  unfold scaleAt
  rw [← rpow_mul ha.le, show -beta * (-1 / beta) = 1 by field_simp, rpow_one]

lemma power_scaleAt {beta lam x : ℝ} (hb : 0 < beta) (hl : 0 < lam) (hx : 0 ≤ x) :
    (x / scaleAt beta lam) ^ beta = x ^ beta * lam := by
  have h := scaleAt_pos (beta := beta) hl
  rw [div_rpow hx h.le, div_eq_mul_inv, ← rpow_neg h.le, rate_scaleAt hb hl]

lemma surv_scaleAt {beta lam x : ℝ} (hb : 0 < beta) (hl : 0 < lam) (hx : 0 ≤ x) :
    surv (scaleAt beta lam) beta x = exp (-(x ^ beta * lam)) := by
  rw [surv, power_scaleAt hb hl hx]

lemma log_dens_scaleAt {beta lam x : ℝ} (hb : 0 < beta) (hl : 0 < lam) (hx : 0 < x) :
    log (dens (scaleAt beta lam) beta x) = log lam + log (beta * x ^ beta / x) - x ^ beta * lam := by
  have h := scaleAt_pos (beta := beta) hl
  have hq : 0 < x / scaleAt beta lam := by positivity
  have e : dens (scaleAt beta lam) beta x = lam * (beta * x ^ beta / x) * exp (-(x ^ beta * lam)) := by
    unfold dens
    rw [rpow_sub_one hq.ne', power_scaleAt hb hl hx.le]
    field_simp
  rw [e, log_mul (by positivity) (exp_ne_zero _), log_mul hl.ne' (by positivity), log_exp]
  ring

/-! ## Functions with a falling slope -/

/-- `f` has two derivatives on the rates, and its slope does not rise; if `strict`, it falls. -/
def Falls (strict : Prop) (f : ℝ → ℝ) : Prop :=
  ∃ f' f'' : ℝ → ℝ, ∀ r, 0 < r →
    HasDerivAt f (f' r) r ∧ HasDerivAt f' (f'' r) r ∧ f'' r ≤ 0 ∧ (strict → f'' r < 0)

lemma Falls.imp {s t : Prop} {f : ℝ → ℝ} (h : Falls s f) (hst : t → s) : Falls t f := by
  obtain ⟨f', f'', h⟩ := h
  exact ⟨f', f'', fun r hr => ⟨(h r hr).1, (h r hr).2.1, (h r hr).2.2.1, fun ht => (h r hr).2.2.2 (hst ht)⟩⟩

lemma Falls.add {s t : Prop} {f g : ℝ → ℝ} (hf : Falls s f) (hg : Falls t g) :
    Falls (s ∨ t) (fun r => f r + g r) := by
  obtain ⟨f', f'', hf⟩ := hf
  obtain ⟨g', g'', hg⟩ := hg
  refine ⟨fun r => f' r + g' r, fun r => f'' r + g'' r, fun r hr => ?_⟩
  obtain ⟨a1, a2, a3, a4⟩ := hf r hr
  obtain ⟨b1, b2, b3, b4⟩ := hg r hr
  refine ⟨a1.add b1, a2.add b2, by linarith, ?_⟩
  rintro (h | h)
  · linarith [a4 h]
  · linarith [b4 h]

lemma Falls.const_mul {s : Prop} {f : ℝ → ℝ} (hf : Falls s f) {n : ℝ} (hn : 0 < n) :
    Falls s (fun r => n * f r) := by
  obtain ⟨f', f'', hf⟩ := hf
  refine ⟨fun r => n * f' r, fun r => n * f'' r, fun r hr => ?_⟩
  obtain ⟨a1, a2, a3, a4⟩ := hf r hr
  exact ⟨a1.const_mul n, a2.const_mul n, mul_nonpos_of_nonneg_of_nonpos hn.le a3,
    fun h => mul_neg_of_pos_of_neg hn (a4 h)⟩

lemma Falls.congr {s : Prop} {f g : ℝ → ℝ} (hf : Falls s f) (h : ∀ r, 0 < r → g r = f r) :
    Falls s g := by
  obtain ⟨f', f'', hf⟩ := hf
  refine ⟨f', f'', fun r hr => ⟨?_, (hf r hr).2⟩⟩
  refine (hf r hr).1.congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds hr] with t ht using h t ht

lemma Falls.concave {s : Prop} {f : ℝ → ℝ} (hf : Falls s f) : ConcaveOn ℝ (Ioi 0) f := by
  obtain ⟨f', f'', hf⟩ := hf
  apply concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ioi 0) (f' := f') (f'' := f'')
  · exact fun r hr => (hf r hr).1.continuousAt.continuousWithinAt
  · intro r hr; rw [interior_Ioi] at hr ⊢; exact (hf r hr).1.hasDerivWithinAt
  · intro r hr; rw [interior_Ioi] at hr ⊢; exact (hf r hr).2.1.hasDerivWithinAt
  · intro r hr; rw [interior_Ioi] at hr; exact (hf r hr).2.2.1

lemma slope_strictAnti {f' f'' : ℝ → ℝ} (h : ∀ r, 0 < r → HasDerivAt f' (f'' r) r ∧ f'' r < 0) :
    StrictAntiOn f' (Ioi 0) := by
  apply strictAntiOn_of_deriv_neg (convex_Ioi 0)
  · exact fun r hr => (h r hr).1.continuousAt.continuousWithinAt
  · intro r hr; rw [interior_Ioi] at hr; rw [(h r hr).1.deriv]; exact (h r hr).2

lemma Falls.strict {s : Prop} {f : ℝ → ℝ} (hf : Falls s f) (hs : s) :
    StrictConcaveOn ℝ (Ioi 0) f := by
  obtain ⟨f', f'', hf⟩ := hf
  have ha : StrictAntiOn f' (Ioi 0) :=
    slope_strictAnti fun r hr => ⟨(hf r hr).2.1, (hf r hr).2.2.2 hs⟩
  apply StrictAntiOn.strictConcaveOn_of_deriv (convex_Ioi 0)
  · exact fun r hr => (hf r hr).1.continuousAt.continuousWithinAt
  · rw [interior_Ioi]
    intro a har b hbr hab
    rw [(hf a har).1.deriv, (hf b hbr).1.deriv]
    exact ha har hbr hab

/-- **The shape of the curve in the rate.** `f` rises strictly up to one best rate and falls strictly
from there on, or it is strictly monotone. -/
def RisesThenFalls (f : ℝ → ℝ) : Prop :=
  (∃ m, 0 < m ∧ StrictMonoOn f (Ioc 0 m) ∧ StrictAntiOn f (Ici m)) ∨
    StrictMonoOn f (Ioi 0) ∨ StrictAntiOn f (Ioi 0)

lemma Falls.risesThenFalls {s : Prop} {f : ℝ → ℝ} (hf : Falls s f) (hs : s) : RisesThenFalls f := by
  obtain ⟨f', f'', hf⟩ := hf
  have ha : StrictAntiOn f' (Ioi 0) :=
    slope_strictAnti fun r hr => ⟨(hf r hr).2.1, (hf r hr).2.2.2 hs⟩
  have hc : ContinuousOn f (Ioi 0) := fun r hr => (hf r hr).1.continuousAt.continuousWithinAt
  have hc' : ContinuousOn f' (Ioi 0) := fun r hr => (hf r hr).2.1.continuousAt.continuousWithinAt
  by_cases hz : ∃ m, 0 < m ∧ f' m = 0
  · left
    obtain ⟨m, hm, hz⟩ := hz
    refine ⟨m, hm, ?_, ?_⟩
    · apply strictMonoOn_of_deriv_pos (convex_Ioc 0 m) (hc.mono fun r hr => hr.1)
      intro r hr
      rw [interior_Ioc] at hr
      rw [(hf r hr.1).1.deriv, ← hz]
      exact ha hr.1 hm hr.2
    · apply strictAntiOn_of_deriv_neg (convex_Ici m) (hc.mono fun r hr => lt_of_lt_of_le hm hr)
      intro r hr
      rw [interior_Ici] at hr
      have hr0 : 0 < r := lt_trans hm hr
      rw [(hf r hr0).1.deriv, ← hz]
      exact ha hm hr0 hr
  · right
    push Not at hz
    -- without a zero the slope keeps its sign
    have sign : (∀ r, 0 < r → 0 < f' r) ∨ (∀ r, 0 < r → f' r < 0) := by
      by_contra hn
      push Not at hn
      obtain ⟨⟨a, ha0, ha1⟩, ⟨b, hb0, hb1⟩⟩ := hn
      have := (isPreconnected_Ioi (a := (0:ℝ))).intermediate_value ha0 hb0 hc' ⟨ha1, hb1⟩
      obtain ⟨m, hm, hz'⟩ := this
      exact hz m hm hz'
    rcases sign with h | h
    · left
      apply strictMonoOn_of_deriv_pos (convex_Ioi 0) hc
      intro r hr; rw [interior_Ioi] at hr; rw [(hf r hr).1.deriv]; exact h r hr
    · right
      apply strictAntiOn_of_deriv_neg (convex_Ioi 0) hc
      intro r hr; rw [interior_Ioi] at hr; rw [(hf r hr).1.deriv]; exact h r hr

/-! ## Stretches -/

/-- The log of the chance to fail within `d` more, in units of the cumulative hazard at the rate 1. -/
noncomputable def logMass : WithTop ℝ → ℝ → ℝ
  | ⊤ => fun _ => 0
  | (d : ℝ) => fun r => log (1 - exp (-(d * r)))

noncomputable def massSlope : WithTop ℝ → ℝ → ℝ
  | ⊤ => fun _ => 0
  | (d : ℝ) => rateSlope d

/-- by how much the slope of `logMass` falls -/
noncomputable def massFall : WithTop ℝ → ℝ → ℝ
  | ⊤ => fun _ => 0
  | (d : ℝ) => fun r => (d / (2 * sinh (d * r / 2))) ^ 2

lemma hasDeriv_mass {d : WithTop ℝ} (hd : 0 < d) {r : ℝ} (hr : 0 < r) :
    HasDerivAt (logMass d) (massSlope d r) r ∧ HasDerivAt (massSlope d) (-massFall d r) r := by
  induction d with
  | top =>
    refine ⟨hasDerivAt_const r 0, ?_⟩
    show HasDerivAt (fun _ : ℝ => (0:ℝ)) (-0) r
    rw [neg_zero]; exact hasDerivAt_const r 0
  | coe d =>
    have hd : 0 < d := WithTop.coe_pos.mp hd
    exact ⟨hasDeriv_logMass hd hr, hasDeriv_rateSlope hd hr⟩

lemma sinh_slope_strict {x y : ℝ} (hx : 0 < x) (hxy : x < y) : y * sinh x < x * sinh y := by
  have hy : 0 < y := lt_trans hx hxy
  have hc : StrictConvexOn ℝ (Ici (0:ℝ)) sinh := by
    apply strictConvexOn_of_deriv2_pos (convex_Ici 0) continuous_sinh.continuousOn
    intro t ht
    rw [interior_Ici] at ht
    simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id,
      Real.deriv_sinh, Real.deriv_cosh]
    exact sinh_pos_iff.mpr ht
  have h := hc.2 (mem_Ici.mpr hy.le) (mem_Ici.mpr (le_refl (0:ℝ))) hy.ne'
    (div_pos hx hy) (sub_pos.mpr ((div_lt_one hy).mpr hxy)) (by ring)
  simp only [smul_eq_mul, sinh_zero, mul_zero, add_zero] at h
  rw [div_mul_cancel₀ x hy.ne'] at h
  calc y * sinh x < y * (x / y * sinh y) := by gcongr
    _ = x * sinh y := by field_simp

/-- The narrower stretch has the larger fall. -/
lemma massFall_lt {d D : WithTop ℝ} (hd : 0 < d) (hdD : d < D) {r : ℝ} (hr : 0 < r) :
    massFall D r < massFall d r := by
  induction d with
  | top => exact absurd hdD (not_lt.mpr le_top)
  | coe d =>
    have hd : 0 < d := WithTop.coe_pos.mp hd
    have s1 : 0 < sinh (d * r / 2) := sinh_pos_iff.mpr (by positivity)
    induction D with
    | top => show (0:ℝ) < (d / (2 * sinh (d * r / 2))) ^ 2; positivity
    | coe D =>
      have hdD : d < D := WithTop.coe_lt_coe.mp hdD
      have hD : 0 < D := lt_trans hd hdD
      have s2 : 0 < sinh (D * r / 2) := sinh_pos_iff.mpr (by positivity)
      have h := sinh_slope_strict (x := d * r / 2) (y := D * r / 2) (by positivity) (by gcongr)
      have : D * sinh (d * r / 2) < d * sinh (D * r / 2) := by
        have h' : (r / 2) * (D * sinh (d * r / 2)) < (r / 2) * (d * sinh (D * r / 2)) := by
          linarith [h]
        exact lt_of_mul_lt_mul_left h' (by positivity)
      show (D / (2 * sinh (D * r / 2))) ^ 2 < (d / (2 * sinh (d * r / 2))) ^ 2
      gcongr ?_ ^ 2
      rw [div_lt_div_iff₀ (by positivity) (by positivity)]
      linarith

/-- The fall of any stretch is below that of a failure at a known age. -/
lemma massFall_lt_exact {D : WithTop ℝ} (hD : 0 < D) {r : ℝ} (hr : 0 < r) :
    massFall D r < (r ^ 2)⁻¹ := by
  induction D with
  | top => show (0:ℝ) < (r ^ 2)⁻¹; positivity
  | coe D =>
    have hD : 0 < D := WithTop.coe_pos.mp hD
    have hs : D * r / 2 < sinh (D * r / 2) := self_lt_sinh_iff.mpr (by positivity)
    have h0 : 0 < D * r / 2 := by positivity
    show (D / (2 * sinh (D * r / 2))) ^ 2 < (r ^ 2)⁻¹
    rw [← inv_pow]
    gcongr ?_ ^ 2
    rw [inv_eq_one_div, div_lt_div_iff₀ (by positivity) hr]
    linarith

/-- the length of a stretch, in units of the cumulative hazard at the rate 1 -/
noncomputable def gap (beta p : ℝ) : WithTop ℝ → WithTop ℝ
  | ⊤ => ⊤
  | (q : ℝ) => ((q ^ beta - p ^ beta : ℝ) : WithTop ℝ)

lemma gap_pos {beta p : ℝ} {q : WithTop ℝ} (hb : 0 < beta) (hp : 0 ≤ p) (h : (p : WithTop ℝ) < q) :
    0 < gap beta p q := by
  induction q with
  | top => exact WithTop.coe_lt_top 0
  | coe q => exact WithTop.coe_pos.mpr (sub_pos.mpr (rpow_lt_rpow hp (WithTop.coe_lt_coe.mp h) hb))

/-- A range inside a window is no longer than it. -/
lemma gap_le {beta l a : ℝ} {b r : WithTop ℝ} (hb : 0 < beta) (hl : 0 ≤ l) (hla : l ≤ a)
    (hab : (a : WithTop ℝ) < b) (hbr : b ≤ r) : gap beta a b ≤ gap beta l r := by
  induction r with
  | top => exact le_top
  | coe r =>
    induction b with
    | top => exact absurd hbr (not_le.mpr (WithTop.coe_lt_top r))
    | coe b =>
      have hbr : b ≤ r := WithTop.coe_le_coe.mp hbr
      have hab : a < b := WithTop.coe_lt_coe.mp hab
      refine WithTop.coe_le_coe.mpr ?_
      linarith [rpow_le_rpow hl hla hb.le, rpow_le_rpow (by linarith) hbr hb.le]

/-- It is shorter if one of its ends is inside, unless neither has an end. -/
lemma gap_lt {beta l a : ℝ} {b r : WithTop ℝ} (hb : 0 < beta) (hl : 0 ≤ l) (hla : l ≤ a)
    (hab : (a : WithTop ℝ) < b) (hbr : b ≤ r) (h : (l < a ∧ b ≠ ⊤) ∨ b < r) :
    gap beta a b < gap beta l r := by
  induction b with
  | top =>
    rcases h with h | h
    · exact absurd rfl h.2
    · exact absurd h (not_lt.mpr le_top)
  | coe b =>
    have hab : a < b := WithTop.coe_lt_coe.mp hab
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r =>
      have hbr : b ≤ r := WithTop.coe_le_coe.mp hbr
      refine WithTop.coe_lt_coe.mpr ?_
      rcases h with h | h
      · linarith [rpow_lt_rpow hl h.1 hb, rpow_le_rpow (by linarith) hbr hb.le]
      · linarith [rpow_le_rpow hl hla hb.le,
          rpow_lt_rpow (by linarith) (WithTop.coe_lt_coe.mp h) hb]

/-! ## The rows -/

lemma log_between_scaleAt {beta lam p : ℝ} {q : WithTop ℝ} (hb : 0 < beta) (hlam : 0 < lam)
    (hp : 0 ≤ p) (hpq : (p : WithTop ℝ) < q) :
    log (between (scaleAt beta lam) beta p q) = -(p ^ beta * lam) + logMass (gap beta p q) lam := by
  induction q with
  | top => simp [between, surv_scaleAt hb hlam hp, gap, logMass]
  | coe q =>
    have hpq : p < q := WithTop.coe_lt_coe.mp hpq
    have hg : 0 < q ^ beta - p ^ beta := sub_pos.mpr (rpow_lt_rpow hp hpq hb)
    have hs : exp (-((q ^ beta - p ^ beta) * lam)) < 1 := by
      rw [exp_lt_one_iff]; nlinarith [mul_pos hg hlam]
    have e : between (scaleAt beta lam) beta p (q : WithTop ℝ) =
        exp (-(p ^ beta * lam)) * (1 - exp (-((q ^ beta - p ^ beta) * lam))) := by
      show surv _ _ _ - surv _ _ _ = _
      rw [surv_scaleAt hb hlam hp, surv_scaleAt hb hlam (by linarith), mul_sub, mul_one, ← exp_add]
      ring_nf
    rw [e, log_mul (exp_ne_zero _) (by linarith), log_exp]
    rfl

/-- A stretch in a longer one. -/
lemma falls_range {d D : WithTop ℝ} (A : ℝ) (hd : 0 < d) (hdD : d ≤ D) :
    Falls (d < D) (fun r => A * r + (logMass d r - logMass D r)) := by
  have hD : 0 < D := lt_of_lt_of_le hd hdD
  refine ⟨fun r => A + (massSlope d r - massSlope D r), fun r => -massFall d r - -massFall D r,
    fun r hr => ⟨?_, ?_, ?_, ?_⟩⟩
  · have h0 : HasDerivAt (fun r : ℝ => A * r) A r := by simpa using (hasDerivAt_id r).const_mul A
    exact h0.add ((hasDeriv_mass hd hr).1.sub (hasDeriv_mass hD hr).1)
  · exact ((hasDeriv_mass hd hr).2.sub (hasDeriv_mass hD hr).2).const_add A
  · rcases hdD.eq_or_lt with h | h
    · rw [h]; simp
    · linarith [massFall_lt hd h hr]
  · intro h; linarith [massFall_lt hd h hr]

/-- A failure at a known age in a stretch. -/
lemma falls_exact {D : WithTop ℝ} (A B : ℝ) (hD : 0 < D) :
    Falls True (fun r => (log r + B) + (A * r - logMass D r)) := by
  refine ⟨fun r => r⁻¹ + (A - massSlope D r), fun r => -(r ^ 2)⁻¹ + (-(-massFall D r)),
    fun r hr => ?_⟩
  have key := massFall_lt_exact hD hr
  refine ⟨?_, ?_, by linarith, fun _ => by linarith⟩
  · have h0 : HasDerivAt (fun r : ℝ => A * r) A r := by simpa using (hasDerivAt_id r).const_mul A
    exact ((hasDerivAt_log hr.ne').add_const B).add (h0.sub (hasDeriv_mass hD hr).1)
  · exact (hasDerivAt_inv hr.ne').add ((hasDeriv_mass hD hr).2.const_sub A)

/-- The row says something: what is known is not just that the unit is in its window. -/
def Row.Says (row : Row) : Prop :=
  match row.seen with
  | .failedAt _ => True
  | .running x => row.l < x
  | .failedBy x => (x : WithTop ℝ) < row.r
  | .failedBetween a b => row.l < a ∨ (b : WithTop ℝ) < row.r

/-- The row says something, and more than that a unit is still running in a window without an end. -/
def Row.Curved (row : Row) : Prop :=
  match row.seen with
  | .failedAt _ => True
  | .running x => row.l < x ∧ row.r ≠ ⊤
  | .failedBy x => (x : WithTop ℝ) < row.r
  | .failedBetween a b => row.l < a ∨ (b : WithTop ℝ) < row.r

/-- What is known as a range in a window. -/
lemma falls_logRange {beta l a : ℝ} {b r : WithTop ℝ} (hb : 0 < beta) (hl : 0 ≤ l) (hla : l ≤ a)
    (hab : (a : WithTop ℝ) < b) (hbr : b ≤ r) :
    Falls ((l < a ∧ b ≠ ⊤) ∨ b < r) (fun lam => log (between (scaleAt beta lam) beta a b) -
      log (between (scaleAt beta lam) beta l r)) := by
  have hlr : (l : WithTop ℝ) < r :=
    lt_of_lt_of_le (lt_of_le_of_lt (WithTop.coe_le_coe.mpr hla) hab) hbr
  have h := falls_range (l ^ beta - a ^ beta) (gap_pos hb (le_trans hl hla) hab)
    (gap_le hb hl hla hab hbr)
  refine (h.imp fun h' => gap_lt hb hl hla hab hbr h').congr ?_
  intro lam hlam
  rw [log_between_scaleAt hb hlam (le_trans hl hla) hab, log_between_scaleAt hb hlam hl hlr]
  ring

lemma falls_row {row : Row} (h : row.Legal) {beta : ℝ} (hb : 0 < beta) :
    Falls row.Curved (fun lam => row.logLik (scaleAt beta lam) beta) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  cases seen with
  | failedAt x =>
    have hlx : l < x := h.1
    have hlr : (l : WithTop ℝ) < r := lt_of_lt_of_le (WithTop.coe_lt_coe.mpr hlx) h.2
    refine ((falls_exact (l ^ beta - x ^ beta) (log (beta * x ^ beta / x))
      (gap_pos hb hl hlr)).congr ?_).const_mul hn
    intro lam hlam
    simp only [Row.seenChance, Row.windowChance]
    rw [log_dens_scaleAt hb hlam (lt_of_le_of_lt hl hlx), log_between_scaleAt hb hlam hl hlr]
    ring
  | running x =>
    exact ((falls_logRange hb hl h.1 h.2 le_rfl).imp fun h' => Or.inl h').const_mul hn
  | failedBy x =>
    exact ((falls_logRange hb hl le_rfl (WithTop.coe_lt_coe.mpr h.1) h.2).imp
      fun h' => Or.inr h').const_mul hn
  | failedBetween a b =>
    refine ((falls_logRange hb hl h.1 (WithTop.coe_lt_coe.mpr h.2.1) h.2.2).imp ?_).const_mul hn
    rintro (h' | h')
    · exact Or.inl ⟨h', WithTop.coe_ne_top⟩
    · exact Or.inr h'

lemma falls_sample {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {beta : ℝ} (hb : 0 < beta) :
    Falls (∃ row ∈ rows, row.Curved) (fun lam => logLik rows (scaleAt beta lam) beta) := by
  induction rows with
  | nil =>
    refine ⟨fun _ => 0, fun _ => 0, fun r _ => ⟨?_, hasDerivAt_const r 0, le_rfl, ?_⟩⟩
    · simpa [logLik] using hasDerivAt_const r (0:ℝ)
    · rintro ⟨row, hrow, -⟩; exact absurd hrow List.not_mem_nil
  | cons row rows ih =>
    have h1 := falls_row (h row List.mem_cons_self) hb
    have h2 := ih fun row' h' => h row' (List.mem_cons_of_mem _ h')
    refine ((h1.add h2).imp ?_).congr fun lam _ => by simp [logLik]
    rintro ⟨row', hrow', hc⟩
    rcases List.mem_cons.mp hrow' with rfl | h'
    · exact Or.inl hc
    · exact Or.inr ⟨row', h', hc⟩

/-! ## The theorems -/

/-- **One row.** Whatever is known of a unit and whatever its window, what the row adds to the
log-likelihood is concave in the rate `lam = alpha ^ (-beta)` at every held shape. -/
theorem row_concave_rate {row : Row} (h : row.Legal) {beta : ℝ} (hb : 0 < beta) :
    ConcaveOn ℝ (Ioi 0) (fun lam => row.logLik (scaleAt beta lam) beta) :=
  (falls_row h hb).concave

/-- It is strictly concave if the row is curved. -/
theorem row_strict_rate {row : Row} (h : row.Legal) (hc : row.Curved) {beta : ℝ} (hb : 0 < beta) :
    StrictConcaveOn ℝ (Ioi 0) (fun lam => row.logLik (scaleAt beta lam) beta) :=
  (falls_row h hb).strict hc

/-- **The sample.** The log-likelihood is concave in the rate at every held shape. -/
theorem sample_concave_rate {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {beta : ℝ}
    (hb : 0 < beta) : ConcaveOn ℝ (Ioi 0) (fun lam => logLik rows (scaleAt beta lam) beta) :=
  (falls_sample h hb).concave

/-- It is strictly concave if some row is curved. -/
theorem sample_strict_rate {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hc : ∃ row ∈ rows, row.Curved) {beta : ℝ} (hb : 0 < beta) :
    StrictConcaveOn ℝ (Ioi 0) (fun lam => logLik rows (scaleAt beta lam) beta) :=
  (falls_sample h hb).strict hc

/-- A row that is not curved is a straight line in the rate, and falls if it says something. -/
lemma row_line {row : Row} (h : row.Legal) (hc : ¬row.Curved) {beta : ℝ} (hb : 0 < beta) :
    ∃ k : ℝ, 0 ≤ k ∧ (row.Says → 0 < k) ∧
      ∀ lam, 0 < lam → row.logLik (scaleAt beta lam) beta = -(k * lam) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  cases seen with
  | failedAt x => exact absurd trivial hc
  | running x =>
    have hlx : l ≤ x := h.1
    by_cases h' : l < x
    · have hr : r = ⊤ := by by_contra hr; exact hc ⟨h', hr⟩
      subst hr
      have hk : 0 < n * (x ^ beta - l ^ beta) := mul_pos hn (sub_pos.mpr (rpow_lt_rpow hl h' hb))
      refine ⟨_, hk.le, fun _ => hk, fun lam hlam => ?_⟩
      simp only [Row.logLik, Row.seenChance, Row.windowChance]
      rw [log_between_scaleAt hb hlam (hl.trans hlx) (WithTop.coe_lt_top x),
        log_between_scaleAt hb hlam hl (WithTop.coe_lt_top l)]
      simp only [gap, logMass]; ring
    · have e : l = x := le_antisymm hlx (not_lt.mp h')
      subst e
      exact ⟨0, le_rfl, fun hs => absurd hs h', fun lam _ => by
        simp [Row.logLik, Row.seenChance, Row.windowChance]⟩
  | failedBy x =>
    have e : (x : WithTop ℝ) = r := le_antisymm h.2 (not_lt.mp hc)
    subst e
    exact ⟨0, le_rfl, fun hs => absurd hs hc, fun lam _ => by
      simp [Row.logLik, Row.seenChance, Row.windowChance]⟩
  | failedBetween a b =>
    have hc' : ¬(l < a ∨ (b : WithTop ℝ) < r) := hc
    rw [not_or] at hc'
    have e1 : l = a := le_antisymm h.1 (not_lt.mp hc'.1)
    have e2 : (b : WithTop ℝ) = r := le_antisymm h.2.2 (not_lt.mp hc'.2)
    subst e1 e2
    exact ⟨0, le_rfl, fun hs => absurd hs hc, fun lam _ => by
      simp [Row.logLik, Row.seenChance, Row.windowChance]⟩

lemma sample_line {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hc : ∀ row ∈ rows, ¬row.Curved) {beta : ℝ} (hb : 0 < beta) :
    ∃ k : ℝ, 0 ≤ k ∧ ((∃ row ∈ rows, row.Says) → 0 < k) ∧
      ∀ lam, 0 < lam → logLik rows (scaleAt beta lam) beta = -(k * lam) := by
  induction rows with
  | nil =>
    exact ⟨0, le_rfl, fun ⟨row, hrow, _⟩ => absurd hrow List.not_mem_nil,
      fun lam _ => by simp [logLik]⟩
  | cons row rows ih =>
    obtain ⟨k1, a1, b1, c1⟩ := row_line (h row List.mem_cons_self) (hc row List.mem_cons_self) hb
    obtain ⟨k2, a2, b2, c2⟩ := ih (fun r hr => h r (List.mem_cons_of_mem _ hr))
      (fun r hr => hc r (List.mem_cons_of_mem _ hr))
    refine ⟨k1 + k2, by linarith, ?_, fun lam hlam => ?_⟩
    · rintro ⟨row', hrow', hs⟩
      rcases List.mem_cons.mp hrow' with rfl | h'
      · linarith [b1 hs]
      · linarith [b2 ⟨row', h', hs⟩]
    · have e : logLik (row :: rows) (scaleAt beta lam) beta =
          row.logLik (scaleAt beta lam) beta + logLik rows (scaleAt beta lam) beta := by
        simp [logLik]
      rw [e, c1 lam hlam, c2 lam hlam]; ring

/-- **At most one best scale at each shape.** If some row says something, the log-likelihood at a held
shape rises strictly up to one best rate and falls strictly from there on, or it is strictly monotone. -/
theorem rate_shape {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says)
    {beta : ℝ} (hb : 0 < beta) :
    RisesThenFalls (fun lam => logLik rows (scaleAt beta lam) beta) := by
  by_cases hc : ∃ row ∈ rows, row.Curved
  · exact (falls_sample h hb).risesThenFalls hc
  · have hc' : ∀ row ∈ rows, ¬row.Curved := fun row hrow hr => hc ⟨row, hrow, hr⟩
    obtain ⟨k, -, hk, e⟩ := sample_line h hc' hb
    refine Or.inr (Or.inr ?_)
    intro a ha b hb' hab
    simp only
    rw [e a ha, e b hb']
    linarith [mul_lt_mul_of_pos_left hab (hk hs)]

end Surpyval

#print axioms Surpyval.row_concave_rate
#print axioms Surpyval.row_strict_rate
#print axioms Surpyval.sample_concave_rate
#print axioms Surpyval.sample_strict_rate
#print axioms Surpyval.rate_shape
