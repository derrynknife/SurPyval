import SurpyvalProofs.MeasureOffsetMomentsCubes
import SurpyvalProofs.MeasureOffsetMomentsAlong

/-!
# One window: one answer at most from its start on, and two in all

Theorem 8 of `docs/proofs/moments_offset_windows.rst`. The window is `(a, b]`, and the start and the end can be infinite. Two Weibulls with offsets `a ≤ γ₁ < γ₂` have the same mean given it.

* `var_order_from_start` (part 1): if `β₁ ≤ β₂` the first has the higher variance. `var_order_one_shape` is that for one shape.
* `cube_order_from_start` (part 2): so with the same variance `β₁ > β₂`, and the first has the lower mean cube.
* `one_from_start`, `one_each_side` and `two_at_most` (the last part): for the ages of a sample with one window there is at most one answer with an offset of `a` or more; if no answer has the
  shape 1 and an offset of no more than `a`, of two answers one has its offset before `a` and the other not, and both have shapes below 1; so there are at most two.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsFromStart

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsWindow MeasureOffsetMomentsDensity
  MeasureOffsetMomentsOthers MeasureOffsetMomentsSpreads MeasureOffsetMomentsCubes MeasureOffsetMomentsAlong
open MeasureWindowMeans MeasureWindowMoments

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## One shape -/

section Scale

variable {γ α α' β : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

/-- The mean given the window strictly rises with the scale. -/
lemma mean_by_scale (hα : 0 < α) (hαα : α < α') (hβ : 0 < β) (h : Sees γ a b) : meanOf (lawGiven γ α β a b) < meanOf (lawGiven γ α' β a b) := by
  have hα' := hα.trans hαα
  have F := weibull_begins hα hβ h
  have G := weibull_begins hα' hβ h
  obtain ⟨s, hs⟩ : ∃ s : ℝ, max a (γ : WithBot ℝ) = s := ⟨_, (WithBot.coe_unbot _ ((WithBot.bot_lt_coe γ).trans_le (le_max_right _ _)).ne').symm⟩
  rw [hs] at F G
  have sub : openWindow (s : WithBot ℝ) b ⊆ Ioi γ := after_late (hs ▸ le_max_right _ _)
  have c : α' ^ (-β) < α ^ (-β) := rpow_lt_rpow_of_neg hα hαα (by linarith)
  have lt : ∀ x ∈ openWindow (s : WithBot ℝ) b, logSlope γ (α ^ (-β)) β x < logSlope γ (α' ^ (-β)) β x := fun x hx => by
    have := mul_lt_mul_of_pos_right (mul_lt_mul_of_pos_right c hβ) (rpow_pos_of_pos (sub_pos.mpr (sub hx)) (β - 1))
    unfold logSlope; linarith
  exact mean_order F G le_rfl (not_same F G le_rfl (by obtain ⟨x, hx⟩ := F.some; exact ⟨x, hx, (lt x hx).ne⟩)) fun x hx => (lt x hx).le

/-- The mean on `(0, s B]` with the scale `s α` is `s` times that on `(0, B]` with the scale `α`. -/
lemma mean_scaled (hα : 0 < α) {s B : ℝ} (hs : 0 < s) (hB : 0 < B) :
    meanPower (dens (s * α) β) 1 0 ((s * B : ℝ) : WithTop ℝ) = s * meanPower (dens α β) 1 0 (B : WithTop ℝ) := by
  have e : ∀ x, dens α β x = s * dens (s * α) β (s * x) := fun x => by
    rw [dens, dens, mul_div_mul_left _ _ hs.ne']; field_simp
  have sB := mul_pos hs hB
  have i0 : ∫ x in (0 : ℝ)..B, dens α β x = ∫ x in (0 : ℝ)..s * B, dens (s * α) β x := by
    rw [intervalIntegral.integral_congr (g := fun x => s * dens (s * α) β (s * x)) fun x _ => e x, intervalIntegral.integral_const_mul,
      intervalIntegral.integral_comp_mul_left _ hs.ne', mul_zero, smul_eq_mul, mul_inv_cancel_left₀ hs.ne']
  have i1 : s * ∫ x in (0 : ℝ)..B, x ^ 1 * dens α β x = ∫ x in (0 : ℝ)..s * B, x ^ 1 * dens (s * α) β x := by
    have k : ∀ x, x ^ 1 * dens α β x = (fun y => y ^ 1 * dens (s * α) β y) (s * x) := fun x => by simp only; rw [e x]; ring
    rw [intervalIntegral.integral_congr (g := fun x => (fun y => y ^ 1 * dens (s * α) β y) (s * x)) fun x _ => k x,
      intervalIntegral.integral_comp_mul_left (fun y => y ^ 1 * dens (s * α) β y) hs.ne', mul_zero, smul_eq_mul, mul_inv_cancel_left₀ hs.ne']
  rw [meanPower, meanPower, window_coe, window_coe, ← intervalIntegral.integral_of_le sB.le, ← intervalIntegral.integral_of_le sB.le, ← intervalIntegral.integral_of_le hB.le,
    ← intervalIntegral.integral_of_le hB.le, ← i0, ← i1, mul_div_assoc]

end Scale

section Weib

variable {γ₁ α₁ β₁ γ₂ α₂ β₂ β : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

lemma start_late {γ : ℝ} (ha : a ≤ (γ : WithBot ℝ)) : start γ a = 0 := by
  induction a using WithBot.recBotCoe with
  | bot => rfl
  | coe a => exact max_eq_right (by linarith [WithBot.coe_le_coe.mp ha])

lemma mean_late {γ α : ℝ} (hα : 0 < α) (hβ : 0 < β) (ha : a ≤ (γ : WithBot ℝ)) (hb : (γ : WithTop ℝ) < b) : meanOf (lawGiven γ α β a b) = meanPower (dens α β) 1 0 (stop γ b) + γ := by
  have F := weibull_late hα hβ ha hb
  have := (moved_moments hα hβ (γ := γ) (a := a) (b := b) ⟨hb, F.some.mono (after_sub F.from_start)⟩).1
  rw [start_late ha] at this
  exact F.mean.trans this

/-- With one shape and one mean the Weibull that starts later has the lower scale. -/
lemma later_lower_scale (hα₁ : 0 < α₁) (hα₂ : 0 < α₂) (hβ : 0 < β) (ha : a ≤ (γ₁ : WithBot ℝ)) (hγ : γ₁ < γ₂) (hb : (γ₂ : WithTop ℝ) < b)
    (e : meanOf (lawGiven γ₁ α₁ β a b) = meanOf (lawGiven γ₂ α₂ β a b)) : α₂ < α₁ := by
  have hb₁ := (WithTop.coe_lt_coe.mpr hγ).trans hb
  have F := weibull_late hα₁ hβ ha hb₁
  have sees : Sees γ₁ a b := ⟨hb₁, F.some.mono (after_sub F.from_start)⟩
  have up : ∀ {α α'}, 0 < α' → meanOf (lawGiven γ₁ α β a b) < meanOf (lawGiven γ₁ α' β a b) → α < α' := fun {α α'} h0 h => by
    by_contra q
    rcases (not_lt.mp q).eq_or_lt with r | r
    · rw [r] at h; exact lt_irrefl _ h
    · exact absurd h (mean_by_scale h0 r hβ sees).not_gt
  have m2 := mean_late hα₂ hβ (ha.trans (WithBot.coe_le_coe.mpr hγ.le)) hb
  rw [← e] at m2
  induction b using WithTop.recTopCoe with
  | top =>
    refine up hα₁ ?_
    rw [mean_late hα₂ hβ ha hb₁, m2]
    change meanPower (dens α₂ β) 1 0 ⊤ + γ₁ < meanPower (dens α₂ β) 1 0 ⊤ + γ₂; linarith
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    have b1 : 0 < b - γ₁ := by linarith
    have b2 : 0 < b - γ₂ := by linarith
    obtain ⟨s, hs⟩ : ∃ s, s = (b - γ₁) / (b - γ₂) := ⟨_, rfl⟩
    have s1 : 1 < s := by rw [hs, one_lt_div b2]; linarith
    have s0 : 0 < s := by linarith
    have sB : s * (b - γ₂) = b - γ₁ := by rw [hs, div_mul_cancel₀ _ b2.ne']
    have scaled := mean_scaled (β := β) hα₂ s0 b2
    rw [sB] at scaled
    have below : meanOf (lawGiven γ₁ α₁ β a b) < b := WithTop.coe_lt_coe.mp F.mean_inside.2
    have lt : meanOf (lawGiven γ₁ (s * α₂) β a b) < meanOf (lawGiven γ₁ α₁ β a b) := by
      rw [mean_late (mul_pos s0 hα₂) hβ ha hb₁]
      change meanPower (dens (s * α₂) β) 1 0 ((b - γ₁ : ℝ) : WithTop ℝ) + γ₁ < _
      rw [scaled]
      change meanOf (lawGiven γ₁ α₁ β a b) = meanPower (dens α₂ β) 1 0 ((b - γ₂ : ℝ) : WithTop ℝ) + γ₂ at m2
      nlinarith [mul_pos (sub_pos.mpr s1) (sub_pos.mpr below)]
    have := up hα₁ lt
    nlinarith

/-- **Theorem 8, part 1, with one shape.** -/
theorem var_order_one_shape (hα₁ : 0 < α₁) (hα₂ : 0 < α₂) (hβ : 0 < β) (ha : a ≤ (γ₁ : WithBot ℝ)) (hγ : γ₁ < γ₂) (hb : (γ₂ : WithTop ℝ) < b)
    (e : meanOf (lawGiven γ₁ α₁ β a b) = meanOf (lawGiven γ₂ α₂ β a b)) : varOf (lawGiven γ₂ α₂ β a b) < varOf (lawGiven γ₁ α₁ β a b) := by
  have F := weibull_late hα₁ hβ ha ((WithTop.coe_lt_coe.mpr hγ).trans hb)
  have G := weibull_late hα₂ hβ (ha.trans (WithBot.coe_le_coe.mpr hγ.le)) hb
  have u := WithBot.coe_lt_coe.mpr hγ
  have c₂ := rpow_pos_of_pos hα₂ (-β)
  refine var_order F G u.le (not_same_start F G u) e fun t => ?_
  have t := t.mono (after_late le_rfl)
  rcases le_or_gt β 1 with h | h
  · obtain ⟨-, -, y, hy, -, -, k⟩ := two_points t
    have hy : γ₂ < y := hy
    have y1 : 0 < y - γ₁ := by linarith
    have y2 : 0 < y - γ₂ := by linarith
    have c := rpow_lt_rpow_of_neg hα₂ (later_lower_scale hα₁ hα₂ hβ ha hγ hb e) (show -β < 0 by linarith)
    have p := rpow_le_rpow_of_nonpos y2 (show y - γ₂ ≤ y - γ₁ by linarith) (show β - 1 ≤ 0 by linarith)
    have q := mul_le_mul (mul_lt_mul_of_pos_right c hβ).le p (rpow_pos_of_pos y1 _).le (by positivity)
    have r := div_le_div_of_nonneg_left (show 0 ≤ 1 - β by linarith) y2 (show y - γ₂ ≤ y - γ₁ by linarith)
    have r1 : ∀ z : ℝ, (β - 1) / z = -((1 - β) / z) := fun z => by ring
    unfold logSlope at k
    rw [r1, r1] at k; linarith
  · obtain ⟨z, -, k⟩ := Q_turns hγ t
    obtain ⟨hx, k⟩ := k 0 (by norm_num)
    obtain ⟨t0, t1⟩ := share_in hγ hx
    have e0 := mul_pos (mul_pos c₂ hβ) (rpow_pos_of_pos (sub_pos.mpr (show γ₂ < z 0 from hx)) β)
    have : QAt γ₁ β γ₂ (α₂ ^ (-β)) β (z 0) = (β - 1) * (1 - share γ₁ γ₂ (z 0)) * (1 + β * share γ₁ γ₂ (z 0) + α₂ ^ (-β) * β * (z 0 - γ₂) ^ β) := by unfold QAt Q; ring
    have : 0 < QAt γ₁ β γ₂ (α₂ ^ (-β)) β (z 0) := by
      rw [this]; exact mul_pos (mul_pos (by linarith) (by linarith)) (by positivity)
    simp only [pow_zero, mul_one] at k; linarith

/-! ## Theorem 8 -/

/-- One unit whose age is the mean. -/
noncomputable def atMean (m : ℝ) (ha : a < (m : WithBot ℝ)) (hb : (m : WithTop ℝ) < b) : AgesThroughWindows Unit where
  x := fun _ => m
  n := fun _ => 1
  a := fun _ => a
  b := fun _ => b
  after := fun _ => ha
  before := fun _ => hb.le
  weight := fun _ => one_pos

/-- With one offset and one mean the higher shape has the lower variance, and if there is a Weibull with the mean for one shape there is for each above it (Theorem 37 of the page on other
measures). -/
lemma by_shape {γ α : ℝ} (hα : 0 < α) (hβ₁ : 0 < β₁) (hββ : β₁ < β₂) (h : Sees γ a b) :
    (∃ α', 0 < α' ∧ meanOf (lawGiven γ α' β₂ a b) = meanOf (lawGiven γ α β₁ a b)) ∧
      ∀ α', 0 < α' → meanOf (lawGiven γ α' β₂ a b) = meanOf (lawGiven γ α β₁ a b) → varOf (lawGiven γ α' β₂ a b) < varOf (lawGiven γ α β₁ a b) := by
  have hβ₂ := hβ₁.trans hββ
  have F := weibull_begins hα hβ₁ h
  have inn := F.mean_inside
  obtain ⟨m, hm⟩ : ∃ m, m = meanOf (lawGiven γ α β₁ a b) := ⟨_, rfl⟩
  change meanOf (lawGiven γ α β₁ a b) ∈ _ at inn
  rw [← hm] at inn
  have gm : ∀ i : Unit, γ < (atMean m ((le_max_left _ _).trans_lt inn.1) inn.2).x i := fun _ => WithBot.coe_lt_coe.mp ((le_max_right _ _).trans_lt inn.1)
  generalize hD : atMean m ((le_max_left _ _).trans_lt inn.1) inn.2 = D at gm
  have t1 : D.total 1 = m := by rw [← hD]; simp [AgesThroughWindows.total, atMean]
  have ex : ∀ α β k, D.expected γ α β k = momentGiven γ α β k a b := fun α β k => by rw [← hD]; simp [AgesThroughWindows.expected, atMean]
  have mean : ∀ {α β}, 0 < α → 0 < β → meanOf (lawGiven γ α β a b) = momentGiven γ α β 1 a b := fun h1 h2 => (weibull_begins h1 h2 h).mean
  have var : ∀ {α β}, 0 < α → 0 < β → varOf (lawGiven γ α β a b) = momentGiven γ α β 2 a b - momentGiven γ α β 1 a b ^ 2 := fun h1 h2 => (weibull_begins h1 h2 h).var
  have e0 : D.total 1 = D.expected γ α β₁ 1 := by rw [t1, ex, ← mean hα hβ₁, hm]
  constructor
  · obtain ⟨α', h1, h2⟩ := shapes_upward _ hβ₁ hββ.le ⟨α, hα, (mean_iff D gm hα hβ₁).mp e0⟩
    refine ⟨α', h1, ?_⟩
    rw [mean h1 hβ₂, ← ex, ← (mean_iff D gm h1 hβ₂).mpr h2, t1, hm]
  · intro α' h1 h2
    have e' : D.total 1 = D.expected γ α' β₂ 1 := by rw [t1, hm, ← h2, ex, mean h1 hβ₂]
    have ho : D.InOrder := one_window_order (a := a) (b := b) D (by rw [← hD]; exact fun _ => ⟨rfl, rfl⟩)
    have := square_shape D ho gm hα h1 hβ₁ hββ e0 e'
    rw [ex, ex] at this
    rw [var h1 hβ₂, var hα hβ₁, ← mean h1 hβ₂, ← mean hα hβ₁, h2]; linarith

/-- **Theorem 8, part 1**. Two Weibulls with offsets `a ≤ γ₁ < γ₂` and the same mean given the window: if `β₁ ≤ β₂` the variance of the first is above that of the second. -/
theorem var_order_from_start (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (ha : a ≤ (γ₁ : WithBot ℝ)) (hγ : γ₁ < γ₂) (hb : (γ₂ : WithTop ℝ) < b) (hβ : β₁ ≤ β₂)
    (e : meanOf (lawGiven γ₁ α₁ β₁ a b) = meanOf (lawGiven γ₂ α₂ β₂ a b)) : varOf (lawGiven γ₂ α₂ β₂ a b) < varOf (lawGiven γ₁ α₁ β₁ a b) := by
  rcases hβ.eq_or_lt with rfl | hβ
  · exact var_order_one_shape hα₁ hα₂ hβ₁ ha hγ hb e
  · have hb₁ := (WithTop.coe_lt_coe.mpr hγ).trans hb
    have F := weibull_late hα₁ hβ₁ ha hb₁
    obtain ⟨⟨α', h1, h2⟩, h3⟩ := by_shape hα₁ hβ₁ hβ (γ := γ₁) (a := a) (b := b) ⟨hb₁, F.some.mono (after_sub F.from_start)⟩
    exact (var_order_one_shape h1 hα₂ (hβ₁.trans hβ) ha hγ hb (h2.trans e)).trans (h3 α' h1 h2)

/-- **Theorem 8, part 2**. So if the variances are the same too, `β₁ > β₂`, and the mean cube of the first is below that of the second. -/
theorem cube_order_from_start (hα₁ : 0 < α₁) (hβ₁ : 0 < β₁) (hα₂ : 0 < α₂) (hβ₂ : 0 < β₂) (ha : a ≤ (γ₁ : WithBot ℝ)) (hγ : γ₁ < γ₂) (hb : (γ₂ : WithTop ℝ) < b)
    (e1 : momentGiven γ₁ α₁ β₁ 1 a b = momentGiven γ₂ α₂ β₂ 1 a b) (e2 : momentGiven γ₁ α₁ β₁ 2 a b = momentGiven γ₂ α₂ β₂ 2 a b) :
    β₂ < β₁ ∧ momentGiven γ₁ α₁ β₁ 3 a b < momentGiven γ₂ α₂ β₂ 3 a b := by
  have ha₂ := ha.trans_lt (WithBot.coe_lt_coe.mpr hγ)
  have F := weibull_late hα₁ hβ₁ ha ((WithTop.coe_lt_coe.mpr hγ).trans hb)
  have G := weibull_late hα₂ hβ₂ ha₂.le hb
  obtain ⟨m, v⟩ := (squares_same F G).mpr ⟨e1, e2⟩
  have s : β₂ < β₁ := by
    by_contra q
    exact absurd v (var_order_from_start hα₁ hβ₁ hα₂ ha hγ hb (not_lt.mp q) m).ne'
  exact ⟨s, cube_order_after hα₁ hβ₁ hα₂ hβ₂ hγ ha₂ hb e1 e2 fun q => absurd q.1 (not_lt.mpr s.le)⟩

end Weib

/-! ## The answers of a sample -/

section Sample

variable {ι : Type*} [Fintype ι] [Nonempty ι] (D : AgesThroughWindows ι) {a : WithBot ℝ} {b : WithTop ℝ} {γ α β γ' α' β' : ℝ}

/-- **Theorem 8, the last part: at most one answer with an offset of `a` or more**, with one window for all units. -/
theorem one_from_start (hw : D.OneWindow a b) (h : D.Answer γ α β) (h' : D.Answer γ' α' β') (ha : a ≤ (γ : WithBot ℝ)) (ha' : a ≤ (γ' : WithBot ℝ)) : (γ, α, β) = (γ', α', β') := by
  have key : ∀ {γ α β γ' α' β'}, D.Answer γ α β → D.Answer γ' α' β' → a ≤ (γ : WithBot ℝ) → ¬γ < γ' := fun {γ α β γ' α' β'} h h' ha q => by
    have s := answers_same D hw h h'
    have := (cube_order_from_start h.1.2.1 h.1.2.2 h'.1.2.1 h'.1.2.2 ha q (sees_one D hw h'.1.1).1 (s 1 le_rfl (by norm_num)) (s 2 (by norm_num) (by norm_num))).2
    rw [s 3 (by norm_num) le_rfl] at this; exact lt_irrefl _ this
  rcases lt_trichotomy γ γ' with q | rfl | q
  · exact absurd q (key h h' ha)
  · obtain ⟨e1, e2⟩ := one_at_offset D (one_window_order D hw) ⟨h.1, h.2 1 le_rfl (by norm_num), h.2 2 (by norm_num) (by norm_num)⟩
      ⟨h'.1, h'.2 1 le_rfl (by norm_num), h'.2 2 (by norm_num) (by norm_num)⟩
    rw [e1, e2]
  · exact absurd q (key h' h ha')

/-- **Theorem 8, the last part: of two answers one is on each side of the start**, and both have shapes below 1, if no answer has the shape 1 and an offset of no more than `a`. -/
theorem one_each_side (hw : D.OneWindow a b) (hn : ¬∃ γ α : ℝ, (γ : WithBot ℝ) ≤ a ∧ D.Answer γ α 1) (h : D.Answer γ α β) (h' : D.Answer γ' α' β') (hne : (γ, α, β) ≠ (γ', α', β')) :
    (((γ : WithBot ℝ) < a ∧ a ≤ (γ' : WithBot ℝ)) ∨ ((γ' : WithBot ℝ) < a ∧ a ≤ (γ : WithBot ℝ))) ∧ β < 1 ∧ β' < 1 := by
  have low : β < 1 ∧ β' < 1 := by
    rcases two_answers D hw h h' hne with ⟨⟨⟨k, -⟩, -⟩, q, -⟩ | ⟨k, -⟩
    · exact absurd ⟨γ, α, q, k ▸ h⟩ hn
    · exact k
  refine ⟨?_, low⟩
  rcases lt_or_ge (γ : WithBot ℝ) a with q | q <;> rcases lt_or_ge (γ' : WithBot ℝ) a with q' | q'
  · exfalso
    have s1 := sees_one D hw h.1.1
    have s2 := sees_one D hw h'.1.1
    have s := answers_same D hw h h'
    rcases le_total γ γ' with r | r
    · have := (both_before h.1.2.1 h.1.2.2 h'.1.2.1 h'.1.2.2 r s2.1 s2.2 s hne q'.le).1.1; linarith [low.1]
    · have := (both_before h'.1.2.1 h'.1.2.2 h.1.2.1 h.1.2.2 r s1.1 s1.2 (fun k k1 k3 => (s k k1 k3).symm) hne.symm q.le).1.1; linarith [low.2]
  · exact Or.inl ⟨q, q'⟩
  · exact Or.inr ⟨q', q⟩
  · exact absurd (one_from_start D hw h h' q q') hne

/-- **Theorem 8, the last part: at most two answers**, with one window for all units, unless one has the shape 1 and an offset of no more than `a`. -/
theorem two_at_most (hw : D.OneWindow a b) (hn : ¬∃ γ α : ℝ, (γ : WithBot ℝ) ≤ a ∧ D.Answer γ α 1) {γ'' α'' β'' : ℝ} (h : D.Answer γ α β) (h' : D.Answer γ' α' β') (h'' : D.Answer γ'' α'' β'') :
    (γ, α, β) = (γ', α', β') ∨ (γ, α, β) = (γ'', α'', β'') ∨ (γ', α', β') = (γ'', α'', β'') := by
  by_contra q
  push Not at q
  obtain ⟨q1, q2, q3⟩ := q
  have r1 := (one_each_side D hw hn h h' q1).1
  have r2 := (one_each_side D hw hn h h'' q2).1
  have r3 := (one_each_side D hw hn h' h'' q3).1
  rcases r1 with ⟨k1, k2⟩ | ⟨k1, k2⟩
  · rcases r2 with ⟨l1, l2⟩ | ⟨l1, l2⟩
    · exact q3 (one_from_start D hw h' h'' k2 l2)
    · exact absurd k1 (not_lt.mpr l2)
  · rcases r2 with ⟨l1, l2⟩ | ⟨l1, l2⟩
    · exact absurd l1 (not_lt.mpr k2)
    · rcases r3 with ⟨m1, m2⟩ | ⟨m1, m2⟩
      · exact absurd l1 (not_lt.mpr m2)
      · exact absurd k1 (not_lt.mpr m2)

end Sample

end Surpyval.MeasureOffsetMomentsFromStart

#print axioms Surpyval.MeasureOffsetMomentsFromStart.var_order_from_start
#print axioms Surpyval.MeasureOffsetMomentsFromStart.cube_order_from_start
#print axioms Surpyval.MeasureOffsetMomentsFromStart.one_from_start
#print axioms Surpyval.MeasureOffsetMomentsFromStart.one_each_side
#print axioms Surpyval.MeasureOffsetMomentsFromStart.two_at_most
