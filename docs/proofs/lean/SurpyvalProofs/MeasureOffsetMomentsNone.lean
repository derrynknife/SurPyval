import SurpyvalProofs.MeasureOffsetMomentsBounds
import SurpyvalProofs.MeasureOffsetMomentsEntry

/-!
# Ages in one window with an end that no offset Weibull has

The list of Theorem 9 of `docs/proofs/moments_offset_windows.rst`, and how many answers there can be. All units have the window `(a, b]` with `-∞ ≤ a < b < ∞`, and `m`, `V` and `g` are the mean,
the variance and the skewness of the ages. `T` is the law whose density goes as `e ^ (c x)` and has the mean `m`, and `V_T` its variance.

* `none_too_wide`: no answer if `V ≥ max (V_a, V_T)`.
* `none_below_gumbel`: none if `g` is no more than the skewness of a Gumbel with this mean and variance given the window. (The page has `V < V_T` too, which is not needed.)
* `none_below_start`: none if `V > V_T` and `g` is below the skewness of the Weibull with the offset `a` with this mean and variance.
* `none_over_bounds`: none if `g` is no less than the bounds of parts 1 and 2 that go with `V`.
* `one_if_narrow`: at most one answer if `V < V_T`. `none_before_start` and `none_from_start`: which bound leaves no answer on one side of `a`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsNone

open MeasureOffsetMomentsTurns MeasureOffsetMomentsSlopes MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsWindow MeasureOffsetMomentsDensity
  MeasureOffsetMomentsOthers MeasureOffsetMomentsSpreads MeasureOffsetMomentsCubes MeasureOffsetMomentsFromStart MeasureOffsetMomentsBounds MeasureOffsetMomentsEntry MeasureOffsetMomentsAlong

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {ι : Type*} [Fintype ι] [Nonempty ι] (D : AgesThroughWindows ι) {a : WithBot ℝ} {b γ α β : ℝ}

/-- An answer has the mean, the variance and the skewness of the ages. -/
theorem answer_numbers {b : WithTop ℝ} (hw : D.OneWindow a b) (h : D.Answer γ α β) :
    meanOf (lawGiven γ α β a b) = sampleM D ∧ varOf (lawGiven γ α β a b) = sampleV D ∧ skewOf (lawGiven γ α β a b) = sampleG D := by
  have F := weibull_begins h.1.2.1 h.1.2.2 (sees_one D hw h.1.1)
  have n := number_pos D
  have e : ∀ k : ℕ, 1 ≤ k → k ≤ 3 → momentBy (offsetDens γ α β) k a b = D.total k / ∑ i, D.n i := fun k k1 k3 => by
    rw [h.2 k k1 k3, expected_one D hw, mul_div_cancel_left₀ _ n.ne']; rfl
  obtain ⟨s1, s2, s3⟩ := sample_by_totals D
  have m := F.mean
  have v := F.var
  have s := F.skew
  rw [e 1 le_rfl (by norm_num)] at m
  rw [e 1 le_rfl (by norm_num), e 2 (by norm_num) (by norm_num)] at v
  rw [e 1 le_rfl (by norm_num), e 2 (by norm_num) (by norm_num), e 3 (by norm_num) le_rfl] at s
  exact ⟨m.trans s1.symm, v.trans s2.symm, s.trans s3.symm⟩

lemma window_start (hw : D.OneWindow a b) : a < (b : WithBot ℝ) := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  exact ((hw i).1 ▸ D.after i).trans_le (WithBot.coe_le_coe.mpr (WithTop.coe_le_coe.mp ((hw i).2 ▸ D.before i)))

/-- **Theorem 9, the list, the first**: no answer if `V ≥ max (V_a, V_T)`. -/
theorem none_too_wide (hw : D.OneWindow a b) {c : ℝ} (hc : meanOf (tiltLaw c a b) = sampleM D) (h : max (widest b (sampleM D) a) (varOf (tiltLaw c a b)) ≤ sampleV D) :
    ¬∃ γ α β, D.Answer γ α β := by
  rintro ⟨γ, α, β, q⟩
  obtain ⟨m, v, -⟩ := answer_numbers D hw q
  have := spread_most q.1.2.1 q.1.2.2 (WithTop.coe_lt_coe.mp (sees_one D hw q.1.1).1) (window_start D hw) (hc.trans m.symm)
  rw [m, v] at this
  exact absurd h (not_le.mpr this)

/-- **Theorem 9, the list, the second**: no answer if `g` is no more than the skewness of a Gumbel with this mean and variance given the window. -/
theorem none_below_gumbel {b : WithTop ℝ} (hw : D.OneWindow a b) {κ μ : ℝ} (hκ : 0 < κ) (hμ : 0 < μ) (hm : meanOf (gumbelLaw κ μ a b) = sampleM D) (hv : varOf (gumbelLaw κ μ a b) = sampleV D)
    (h : sampleG D ≤ skewOf (gumbelLaw κ μ a b)) : ¬∃ γ α β, D.Answer γ α β := by
  rintro ⟨γ, α, β, q⟩
  obtain ⟨m, v, s⟩ := answer_numbers D hw q
  have see := sees_one D hw q.1.1
  have F := weibull_begins q.1.2.1 q.1.2.2 see
  have G := gumbel_begins hκ hμ (a := a) (b := b) (by obtain ⟨x, hx⟩ := F.some; exact ⟨x, (le_max_left _ _).trans_lt hx.1, hx.2⟩)
  obtain ⟨e1, e2⟩ := (squares_same F G).mp ⟨m.trans hm.symm, v.trans hv.symm⟩
  have := (skew_by_cube G F e1.symm e2.symm).mpr (cube_order_gumbel q.1.2.1 q.1.2.2 hκ hμ see e1 e2)
  change skewOf (gumbelLaw κ μ a b) < skewOf (lawGiven γ α β a b) at this
  rw [s] at this; exact absurd h (not_le.mpr this)

/-- **Theorem 9, the list, the third**: no answer if `V > V_T` and `g` is below the skewness of the Weibull with the offset `a` that has this mean and variance. -/
theorem none_below_start {a α₀ β₀ c : ℝ} (hw : D.OneWindow a b) (hc : meanOf (tiltLaw c a b) = sampleM D) (hV : varOf (tiltLaw c a b) < sampleV D) (hα₀ : 0 < α₀) (hβ₀ : 0 < β₀)
    (hm : meanOf (lawGiven a α₀ β₀ a b) = sampleM D) (hv : varOf (lawGiven a α₀ β₀ a b) = sampleV D) (h : sampleG D < skewOf (lawGiven a α₀ β₀ a b)) : ¬∃ γ α β, D.Answer γ α β := by
  rintro ⟨γ, α, β, q⟩
  obtain ⟨m, v, s⟩ := answer_numbers D hw q
  have see := sees_one D hw q.1.1
  have hab := WithBot.coe_lt_coe.mp (window_start D hw)
  have F := weibull_begins q.1.2.1 q.1.2.2 see
  have G := weibull_early hα₀ hβ₀ (le_refl a) (WithTop.coe_lt_coe.mpr hab)
  obtain ⟨e1, e2⟩ := (squares_same F G).mp ⟨m.trans hm.symm, v.trans hv.symm⟩
  have lt : momentGiven γ α β 3 a b < momentGiven a α₀ β₀ 3 a b := (skew_by_cube F G e1 e2).mp (by
    change skewOf (lawGiven γ α β a b) < skewOf (lawGiven a α₀ β₀ a b); rwa [s])
  rcases lt_trichotomy γ a with r | r | r
  · have hne : lawGiven γ α β a b ≠ lawGiven a α₀ β₀ a b := fun k => by rw [← k, s] at h; exact lt_irrefl _ h
    have low : β < 1 := by
      obtain ⟨k1, k2, -⟩ := spread_and_tilt q.1.2.1 q.1.2.2 r.le hab (hc.trans m.symm)
      rw [v] at k1 k2
      by_contra w
      rcases (not_lt.mp w).eq_or_lt with w | w
      · exact absurd (k2 w.symm) hV.ne'
      · exact absurd (k1 w) hV.not_gt
    rcases cube_order_before q.1.2.1 q.1.2.2 hα₀ hβ₀ r le_rfl (WithTop.coe_lt_coe.mpr hab) e1 e2 hne with ⟨⟨k1, k2⟩, -⟩ | ⟨-, k⟩
    · linarith
    · exact absurd lt k.not_gt
  · subst r
    have t : ∀ {α β}, 0 < α → 0 < β → momentGiven γ α β 1 γ b = D.total 1 / (∑ i, D.n i) → momentGiven γ α β 2 γ b = D.total 2 / (∑ i, D.n i) → Two D γ α β := fun {α β} h1 h2 k1 k2 => by
      have n := number_pos D
      refine ⟨⟨q.1.1, h1, h2⟩, ?_, ?_⟩
      · rw [expected_one D hw, k1, mul_div_cancel₀ _ n.ne']
      · rw [expected_one D hw, k2, mul_div_cancel₀ _ n.ne']
    have t1 : Two D γ α β := ⟨q.1, q.2 1 le_rfl (by norm_num), q.2 2 (by norm_num) (by norm_num)⟩
    have n := (number_pos D).ne'
    have k1 : momentGiven γ α₀ β₀ 1 γ b = D.total 1 / (∑ i, D.n i) := by rw [t1.2.1, expected_one D hw, mul_div_cancel_left₀ _ n]; exact e1.symm
    have k2 : momentGiven γ α₀ β₀ 2 γ b = D.total 2 / (∑ i, D.n i) := by rw [t1.2.2, expected_one D hw, mul_div_cancel_left₀ _ n]; exact e2.symm
    obtain ⟨r1, r2⟩ := one_at_offset D (one_window_order D hw) t1 (t hα₀ hβ₀ k1 k2)
    rw [r1, r2] at lt; exact lt_irrefl _ lt
  · exact absurd lt (cube_order_from_start hα₀ hβ₀ q.1.2.1 q.1.2.2 le_rfl r see.1 e1.symm e2.symm).2.not_gt

/-- `g` is no less than the skewness of `P_h` with `V_h = V`, or of the Weibull with this mean and variance and an offset at the age of a unit: the first age is the one that the page has. -/
def AboveRising (a : WithBot ℝ) (b : ℝ) : Prop :=
  (∃ h : ℝ, h < sampleM D ∧ widest b (sampleM D) h = sampleV D ∧ skewOf (risingTo h b (sampleM D)) ≤ sampleG D) ∨
    ∃ i α₁ β₁, (D.x i < b ∧ 0 < α₁ ∧ 0 < β₁) ∧ (meanOf (lawGiven (D.x i) α₁ β₁ a b) = sampleM D ∧ varOf (lawGiven (D.x i) α₁ β₁ a b) = sampleV D) ∧
      skewOf (lawGiven (D.x i) α₁ β₁ a b) ≤ sampleG D

/-- `g` is no less than the skewness of a law of part 2 with this mean and variance. -/
def AbovePower (a b : ℝ) : Prop := ∃ h q : ℝ, ((h < a ∨ h = a ∧ q < 1) ∧ q ≠ 0) ∧ (meanOf (distancePower h (-q) a b) = sampleM D ∧ varOf (distancePower h (-q) a b) = sampleV D) ∧
  skewOf (distancePower h (-q) a b) ≤ sampleG D

/-- No answer with an offset of `a` or more, or with a shape of 1 or more and `V < V_a`, if `g` is no less than one of the first two bounds. -/
lemma none_rising (hw : D.OneWindow a b) (h : AboveRising D a b) (q : D.Answer γ α β) (hg : a ≤ (γ : WithBot ℝ) ∨ 1 ≤ β) (hV : sampleV D < widest b (sampleM D) a) : False := by
  obtain ⟨m, v, s⟩ := answer_numbers D hw q
  have see := sees_one D hw q.1.1
  rcases h with ⟨h, h1, h2, h3⟩ | ⟨i, α₁, β₁, ⟨h1, h2, h3⟩, ⟨h4, h5⟩, h6⟩
  · have := (skew_below_rising q.1.2.1 q.1.2.2 see m h1 (v.trans h2.symm) (by rwa [h2]) hg).2
    rw [s] at this; exact absurd h3 (not_le.mpr this)
  · have F := weibull_begins q.1.2.1 q.1.2.2 see
    have ha : a < (D.x i : WithBot ℝ) := (hw i).1 ▸ D.after i
    have G := weibull_late h2 h3 ha.le (WithTop.coe_lt_coe.mpr h1)
    obtain ⟨e1, e2⟩ := (squares_same F G).mp ⟨m.trans h4.symm, v.trans h5.symm⟩
    have lt : momentGiven γ α β 3 a b < momentGiven (D.x i) α₁ β₁ 3 a b := by
      rcases hg with r | r
      · exact (cube_order_from_start q.1.2.1 q.1.2.2 h2 h3 r (q.1.1 i) (WithTop.coe_lt_coe.mpr h1) e1 e2).2
      · exact cube_order_after q.1.2.1 q.1.2.2 h2 h3 (q.1.1 i) ha (WithTop.coe_lt_coe.mpr h1) e1 e2 fun k => by linarith [k.1, k.2]
    have := (skew_by_cube F G e1 e2).mpr lt
    change skewOf (lawGiven γ α β a b) < skewOf (lawGiven (D.x i) α₁ β₁ a b) at this
    rw [s] at this; exact absurd h6 (not_le.mpr this)

/-- **Theorem 9, how many: none with an offset of `a` or more** if `g` is no less than the skewness of `P_h`, or than that of the Weibull with the offset `x₍₁₎`, with this mean and variance. -/
theorem none_from_start (hw : D.OneWindow a b) (h : AboveRising D a b) : ¬∃ γ α β : ℝ, a ≤ (γ : WithBot ℝ) ∧ D.Answer γ α β := by
  rintro ⟨γ, α, β, r, q⟩
  obtain ⟨m, v, -⟩ := answer_numbers D hw q
  obtain ⟨k1, k2⟩ := spread_from_start q.1.2.1 q.1.2.2 r (WithTop.coe_lt_coe.mp (sees_one D hw q.1.1).1)
  rw [m, v] at k1
  rw [m] at k2
  exact none_rising D hw h q (Or.inl r) (k1.trans_le k2)

/-- **Theorem 9, how many: none with an offset of no more than `a`** if `g` is no less than the skewness of a law of part 2 with this mean and variance. (The page has `V > V_T` too, which is not
needed.) -/
theorem none_before_start {a : ℝ} (hw : D.OneWindow a b) (h : AbovePower D a b) : ¬∃ γ α β, γ ≤ a ∧ D.Answer γ α β := by
  rintro ⟨γ, α, β, r, q⟩
  obtain ⟨m, v, s⟩ := answer_numbers D hw q
  obtain ⟨h, p, ⟨h1, h2⟩, ⟨h3, h4⟩, h5⟩ := h
  have := skew_below_power q.1.2.1 q.1.2.2 r (WithBot.coe_lt_coe.mp (window_start D hw)) h1 h2 (m.trans h3.symm) (v.trans h4.symm)
  rw [s] at this; exact absurd h5 (not_le.mpr this)

/-- **Theorem 9, the list, the last**: no answer if `g` is no less than each of these: if `V < V_a`, the skewness of `P_h` or that of the Weibull with the offset `x₍₁₎` and this mean and variance;
and if `V` is between `V_a` and `V_T`, or is `V_a` and below `V_T`, that of a law of part 2 with this mean and variance. Without a start of the window only the first is asked. -/
theorem none_over_bounds (hw : D.OneWindow a b) {c : ℝ} (hc : meanOf (tiltLaw c a b) = sampleM D) (h1 : sampleV D < widest b (sampleM D) a → AboveRising D a b)
    (h2 : ∀ a' : ℝ, a = a' → (widest b (sampleM D) a ≤ sampleV D ∧ sampleV D < varOf (tiltLaw c a b) ∨ varOf (tiltLaw c a b) < sampleV D ∧ sampleV D < widest b (sampleM D) a) → AbovePower D a' b) :
    ¬∃ γ α β, D.Answer γ α β := by
  rintro ⟨γ, α, β, q⟩
  obtain ⟨m, v, -⟩ := answer_numbers D hw q
  rcases le_or_gt a (γ : WithBot ℝ) with r | r
  · obtain ⟨k1, k2⟩ := spread_from_start q.1.2.1 q.1.2.2 r (WithTop.coe_lt_coe.mp (sees_one D hw q.1.1).1)
    rw [m, v] at k1
    rw [m] at k2
    exact none_rising D hw (h1 (k1.trans_le k2)) q (Or.inl r) (k1.trans_le k2)
  · induction a using WithBot.recBotCoe with
    | bot => exact absurd r (not_lt.mpr bot_le)
    | coe a =>
      have r := WithBot.coe_lt_coe.mp r
      have hab := WithBot.coe_lt_coe.mp (window_start D hw)
      obtain ⟨t1, t2, t3⟩ := spread_and_tilt q.1.2.1 q.1.2.2 r.le hab (hc.trans m.symm)
      have low := fun k => spread_before_low q.1.2.1 q.1.2.2 r hab k
      rw [m, v] at low
      rw [v] at t1 t2 t3
      rcases lt_or_ge β 1 with k | k
      · exact none_before_start D hw (h2 a rfl (Or.inr ⟨t3 k, low k.le⟩)) ⟨γ, α, β, r.le, q⟩
      · rcases lt_or_ge (sampleV D) (widest b (sampleM D) a) with w | w
        · exact none_rising D hw (h1 w) q (Or.inr k) w
        · have k : 1 < β := k.lt_of_ne fun e => absurd (low e.symm.le) (not_lt.mpr w)
          exact none_before_start D hw (h2 a rfl (Or.inl ⟨w, t1 k⟩)) ⟨γ, α, β, r.le, q⟩

/-- **Theorem 9, how many: at most one answer if `V < V_T`.** -/
theorem one_if_narrow (hw : D.OneWindow a b) {c : ℝ} (hc : meanOf (tiltLaw c a b) = sampleM D) (hV : sampleV D < varOf (tiltLaw c a b)) {γ' α' β' : ℝ} (h : D.Answer γ α β) (h' : D.Answer γ' α' β') :
    (γ, α, β) = (γ', α', β') := by
  have key : ∀ {γ α β : ℝ}, D.Answer γ α β → (γ : WithBot ℝ) ≤ a → ¬β ≤ 1 := fun {γ α β} q r k => by
    obtain ⟨m, v, -⟩ := answer_numbers D hw q
    induction a using WithBot.recBotCoe with
    | bot => exact absurd r (not_le.mpr (WithBot.bot_lt_coe γ))
    | coe a =>
      obtain ⟨-, t2, t3⟩ := spread_and_tilt q.1.2.1 q.1.2.2 (WithBot.coe_le_coe.mp r) (WithBot.coe_lt_coe.mp (window_start D hw)) (hc.trans m.symm)
      rw [v] at t2 t3
      rcases k.eq_or_lt with k | k
      · exact absurd (t2 k) hV.ne
      · exact absurd (t3 k) hV.not_gt
  by_contra hne
  obtain ⟨r, k1, k2⟩ := one_each_side D hw (fun ⟨γ, α, r, q⟩ => key q r le_rfl) h h' hne
  rcases r with ⟨r, -⟩ | ⟨r, -⟩
  · exact key h r.le k1.le
  · exact key h' r.le k2.le

end Surpyval.MeasureOffsetMomentsNone

#print axioms Surpyval.MeasureOffsetMomentsNone.none_too_wide
#print axioms Surpyval.MeasureOffsetMomentsNone.none_below_gumbel
#print axioms Surpyval.MeasureOffsetMomentsNone.none_below_start
#print axioms Surpyval.MeasureOffsetMomentsNone.none_over_bounds
#print axioms Surpyval.MeasureOffsetMomentsNone.one_if_narrow
#print axioms Surpyval.MeasureOffsetMomentsNone.none_before_start
#print axioms Surpyval.MeasureOffsetMomentsNone.none_from_start
