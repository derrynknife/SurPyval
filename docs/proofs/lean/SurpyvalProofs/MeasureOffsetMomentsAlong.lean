import SurpyvalProofs.MeasureOffsetMomentsWindow

/-!
# Windows of their own: along the offsets

Theorem 5 of `docs/proofs/moments_offset_windows.rst`. The units have windows of their own (`AgesThroughWindows`), with an order in which starts and ends both rise, or stay (`InOrder`). `Two γ α β`
says that the Weibull is a member and has the mean and the mean square of the ages.

* `one_at_offset` (part 1): at each offset at most one has both. It rests on `MeasureWindowMoments.one_answer`, Theorem 37 of `other_measures.rst`, for the ages since the offset and their windows
  (`moved`, `two_iff_solves`). `third γ` is the `T(γ)` of the page, and `answer_by_third` says that the answers are where it is the sum of the cubes.
* `near_offsets` (part 2): where there is one at an offset there is one at all offsets near it, and `third` is continuous there. `answer_between`: so there is an answer between an offset with too high and
  one with too low a `third`, if there is one at each offset from the one to the other.
* `one_way_before` (part 3): with one window for all units `third` strictly rises or strictly falls on a stretch of offsets of no more than its start at each of which there is one, none of them with the
  shape 1.
* `exponential_offsets` (the last part): an Exponential that is an answer with an offset of no more than each start is one with each such offset.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsAlong

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMoments MeasureOffsetMomentsLaw MeasureOffsetMomentsPlace MeasureOffsetMomentsWindow

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The moments are continuous in the offset, the scale and the shape -/

section Cont

variable {τ : Type*} {l : Filter τ} [l.IsCountablyGenerated] {G A B : τ → ℝ} {γ α β : ℝ} {a : WithBot ℝ} {b : WithTop ℝ}

/-- **The moments given a window are continuous in the three numbers of the Weibull together.** -/
theorem moment_cont (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) (hG : Tendsto G l (𝓝 γ)) (hA : Tendsto A l (𝓝 α)) (hB : Tendsto B l (𝓝 β)) (k : ℕ) :
    Tendsto (fun p => momentGiven (G p) (A p) (B p) k a b) l (𝓝 (momentGiven γ α β k a b)) := by
  have haz : ∀ x : ℝ, Tendsto (fun p => hazard (G p) (A p) (B p) x) l (𝓝 (hazard γ α β x)) := fun x => by
    rw [hazard_max hβ]
    have : Tendsto (fun p => (max (x - G p) 0 / A p) ^ B p) l (𝓝 ((max (x - γ) 0 / α) ^ β)) :=
      (((hG.const_sub x).max tendsto_const_nhds).div hA hα.ne').rpow hB (Or.inr hβ)
    refine this.congr' ?_
    filter_upwards [hB.eventually (lt_mem_nhds hβ)] with p hp using (hazard_max hp x).symm
  have hat : Tendsto (fun p => hazardAt (G p) (A p) (B p) a) l (𝓝 (hazardAt γ α β a)) := by
    induction a using WithBot.recBotCoe with
    | bot => exact tendsto_const_nhds
    | coe a => exact haz a
  have chance : Tendsto (fun p => chanceIn (G p) (A p) (B p) a b) l (𝓝 (chanceIn γ α β a b)) := by
    induction b using WithTop.recTopCoe with
    | top => exact tendsto_const_nhds
    | coe b => exact (((continuous_exp.tendsto _).comp ((haz b).sub hat).neg)).const_sub 1
  have sees : ∀ᶠ p in l, Sees (G p) a b := by
    have : ∀ᶠ p in l, (G p : WithTop ℝ) < b := by
      induction b using WithTop.recTopCoe with
      | top => exact Eventually.of_forall fun p => WithTop.coe_lt_top _
      | coe b => filter_upwards [hG.eventually (gt_mem_nhds (WithTop.coe_lt_coe.mp h.1))] with p hp using WithTop.coe_lt_coe.mpr hp
    filter_upwards [this] with p hp using ⟨hp, h.2⟩
  have hi : Tendsto (fun p => 1 / B p) l (𝓝 (1 / β)) := tendsto_const_nhds.div hB hβ.ne'
  obtain ⟨p0, p1⟩ := chance_above hα hβ h
  have a0 := hazardAt_nonneg (γ := γ) (a := a) hα hβ
  have C : Tendsto (fun p => |G p| + A p * (hazardAt (G p) (A p) (B p) a + 1) ^ (1 / B p)) l (𝓝 (|γ| + α * (hazardAt γ α β a + 1) ^ (1 / β))) :=
    hG.abs.add (hA.mul ((hat.add_const 1).rpow hi (Or.inl (by linarith))))
  rw [moment_by_exponential hα hβ h]
  have L : Tendsto (fun p => ∫ s, place (G p) (A p) (B p) a b s ^ k ∂expo) l (𝓝 (∫ s, place γ α β a b s ^ k ∂expo)) := by
    refine moment_limit (B := fun s => (|γ| + α * (hazardAt γ α β a + 1) ^ (1 / β) + 1) * (1 + s) ^ (1 / β + 1)) k (Eventually.of_forall fun p => (place_meas _ _ _ _ _).aestronglyMeasurable) ?_
      (growth_pow k) fun s hs => ?_
    · filter_upwards [sees, hA.eventually (lt_mem_nhds hα), hB.eventually (lt_mem_nhds hβ), C.eventually (gt_mem_nhds (lt_add_one _)), hi.eventually (gt_mem_nhds (lt_add_one _))]
        with p q1 q2 q3 q4 q5 s hs
      refine (place_growth q2 q3 q1 hs).trans ?_
      have n : 0 ≤ |G p| + A p * (hazardAt (G p) (A p) (B p) a + 1) ^ (1 / B p) :=
        add_nonneg (abs_nonneg _) (mul_nonneg q2.le (rpow_nonneg (by linarith [hazardAt_nonneg (γ := G p) (a := a) q2 q3]) _))
      exact mul_le_mul q4.le (rpow_le_rpow_of_exponent_le (by linarith) q5.le) (rpow_nonneg (by linarith) _) (n.trans q4.le)
    · have i := (exp_pos _).trans_le (lag_inside p1 hs.le)
      have lagc : Tendsto (fun p => lag (chanceIn (G p) (A p) (B p) a b) s) l (𝓝 (lag (chanceIn γ α β a b) s)) := (((chance.mul_const _).const_sub 1).log i.ne').neg
      have := lag_pos p0 p1 hs
      exact hG.add (hA.mul ((hat.add lagc).rpow hi (Or.inl (by linarith))))
  refine L.congr' ?_
  filter_upwards [sees, hA.eventually (lt_mem_nhds hα), hB.eventually (lt_mem_nhds hβ)] with p q1 q2 q3 using (moment_by_exponential q2 q3 q1 k).symm

end Cont

/-! ## The ages since an offset -/

section Data

variable {ι : Type*} [Fintype ι] (D : AgesThroughWindows ι) {γ α β : ℝ}

/-- The windows have an order in which their starts and their ends both rise, or stay. -/
def _root_.Surpyval.MeasureOffsetMomentsWindow.AgesThroughWindows.InOrder (D : AgesThroughWindows ι) : Prop := ∀ i j, (D.a i ≤ D.a j ∧ D.b i ≤ D.b j) ∨ (D.a j ≤ D.a i ∧ D.b j ≤ D.b i)

lemma start_mono {a a' : WithBot ℝ} (h : a ≤ a') : start γ a ≤ start γ a' := by
  induction a using WithBot.recBotCoe with
  | bot => exact start_not_below
  | coe a =>
    induction a' using WithBot.recBotCoe with
    | bot => exact absurd h (not_le.mpr (WithBot.bot_lt_coe a))
    | coe a' => exact max_le_max (by linarith [WithBot.coe_le_coe.mp h]) le_rfl

lemma stop_mono {b b' : WithTop ℝ} (h : b ≤ b') : stop γ b ≤ stop γ b' := by
  induction b' using WithTop.recTopCoe with
  | top => exact le_top
  | coe b' =>
    induction b using WithTop.recTopCoe with
    | top => exact absurd h (not_le.mpr (WithTop.coe_lt_top b'))
    | coe b => exact WithTop.coe_le_coe.mpr (by linarith [WithTop.coe_le_coe.mp h])

/-- The ages since the offset, and their windows from `max (a i - γ) 0` to `b i - γ`. -/
noncomputable def moved (h : ∀ i, γ < D.x i) : AgesInWindows ι where
  x := fun i => D.x i - γ
  n := D.n
  a := fun i => start γ (D.a i)
  b := fun i => stop γ (D.b i)
  start := fun _ => start_not_below
  after := fun i => ((mem_moved (D.x i)).mp ⟨⟨D.after i, D.before i⟩, h i⟩).1
  before := fun i => ((mem_moved (D.x i)).mp ⟨⟨D.after i, D.before i⟩, h i⟩).2
  weight := D.weight

lemma moved_order (h : ∀ i, γ < D.x i) (ho : D.InOrder) : (moved D h).InOrder := fun i j => by
  rcases ho i j with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · exact Or.inl ⟨start_mono h1, stop_mono h2⟩
  · exact Or.inr ⟨start_mono h1, stop_mono h2⟩

/-- The mean and the mean square by those of the age since the offset. -/
lemma moved_moments {a : WithBot ℝ} {b : WithTop ℝ} (hα : 0 < α) (hβ : 0 < β) (h : Sees γ a b) :
    momentGiven γ α β 1 a b = meanPower (dens α β) 1 (start γ a) (stop γ b) + γ ∧
      momentGiven γ α β 2 a b = meanPower (dens α β) 2 (start γ a) (stop γ b) + 2 * γ * meanPower (dens α β) 1 (start γ a) (stop γ b) + γ ^ 2 := by
  have sl := start_before_stop h
  have s0 : 0 ≤ start γ a := start_not_below
  have I : ∀ k : ℕ, IntegrableOn (fun y => y ^ k * dens α β y) (window (start γ a) (stop γ b)) := fun k => by
    refine (MeasureWindowWeibull.fits (rpow_pos_of_pos hα (-β)) hβ s0 sl k).dens.congr_fun (fun x hx => ?_) (window_meas _ _)
    simp only; rw [dens_rate hα (s0.trans_lt hx.1)]
  have J := fun k => integrable_moved (I k)
  have e0 : ∫ x in span a b, offsetDens γ α β x = ∫ y in window (start γ a) (stop γ b), dens α β y := integral_moved _
  have p0 := window_mass hα hβ h
  rw [e0] at p0
  have sq : ∀ f : ℝ → ℝ, ∀ x, since γ f x = if x ≤ γ then 0 else f (x - γ) := fun _ _ => rfl
  have i1 : IntegrableOn (fun x => γ * since γ (fun y => y ^ 0 * dens α β y) x) (span a b) := (J 0).const_mul γ
  have i2 : IntegrableOn (fun x => 2 * γ * since γ (fun y => y ^ 1 * dens α β y) x) (span a b) := (J 1).const_mul (2 * γ)
  have i3 : IntegrableOn (fun x => γ ^ 2 * since γ (fun y => y ^ 0 * dens α β y) x) (span a b) := (J 0).const_mul (γ ^ 2)
  have i4 : IntegrableOn (fun x => since γ (fun y => y ^ 2 * dens α β y) x + 2 * γ * since γ (fun y => y ^ 1 * dens α β y) x) (span a b) := (J 2).add i2
  have e1 : ∫ x in span a b, x ^ 1 * offsetDens γ α β x = (∫ y in window (start γ a) (stop γ b), y ^ 1 * dens α β y) + γ * ∫ y in window (start γ a) (stop γ b), dens α β y := by
    have : ∀ x, x ^ 1 * offsetDens γ α β x = since γ (fun y => y ^ 1 * dens α β y) x + γ * since γ (fun y => y ^ 0 * dens α β y) x := fun x => by
      rw [offsetDens, sq, sq]; split_ifs <;> ring
    rw [setIntegral_congr_fun (span_meas a b) fun x _ => this x, integral_add (J 1) i1, integral_const_mul, integral_moved, integral_moved]
    simp only [pow_zero, one_mul]
  have e2 : ∫ x in span a b, x ^ 2 * offsetDens γ α β x = (∫ y in window (start γ a) (stop γ b), y ^ 2 * dens α β y) +
      2 * γ * (∫ y in window (start γ a) (stop γ b), y ^ 1 * dens α β y) + γ ^ 2 * ∫ y in window (start γ a) (stop γ b), dens α β y := by
    have : ∀ x, x ^ 2 * offsetDens γ α β x = since γ (fun y => y ^ 2 * dens α β y) x + 2 * γ * since γ (fun y => y ^ 1 * dens α β y) x +
        γ ^ 2 * since γ (fun y => y ^ 0 * dens α β y) x := fun x => by
      rw [offsetDens, sq, sq, sq]; split_ifs <;> ring
    rw [setIntegral_congr_fun (span_meas a b) fun x _ => this x, integral_add i4 i3, integral_add (J 2) i2, integral_const_mul, integral_const_mul, integral_moved, integral_moved,
      integral_moved]
    simp only [pow_zero, one_mul]
  unfold momentGiven meanPower
  rw [e0, e1, e2]
  have := p0.ne'
  constructor <;> field_simp

/-- A member with the mean and the mean square of the ages. -/
def Two (γ α β : ℝ) : Prop := D.Member γ α β ∧ D.total 1 = D.expected γ α β 1 ∧ D.total 2 = D.expected γ α β 2

lemma moved_sums (h : ∀ i, γ < D.x i) (hα : 0 < α) (hβ : 0 < β) :
    ((moved D h).total 1 = D.total 1 - γ * ∑ i, D.n i ∧ (moved D h).under (dens α β) 1 = D.expected γ α β 1 - γ * ∑ i, D.n i) ∧
      (moved D h).total 2 = D.total 2 - 2 * γ * D.total 1 + γ ^ 2 * ∑ i, D.n i ∧
      (moved D h).under (dens α β) 2 = D.expected γ α β 2 - 2 * γ * D.expected γ α β 1 + γ ^ 2 * ∑ i, D.n i := by
  have m := fun i => moved_moments hα hβ (D.sees h i)
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · simp only [AgesInWindows.total, AgesThroughWindows.total, moved, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  · simp only [AgesInWindows.under, AgesThroughWindows.expected, moved, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [(m i).1]; ring
  · simp only [AgesInWindows.total, AgesThroughWindows.total, moved, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  · simp only [AgesInWindows.under, AgesThroughWindows.expected, moved, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [(m i).1, (m i).2]; ring

lemma mean_iff (h : ∀ i, γ < D.x i) (hα : 0 < α) (hβ : 0 < β) : D.total 1 = D.expected γ α β 1 ↔ (moved D h).MeanHolds α β := by
  rw [AgesInWindows.MeanHolds, (moved_sums D h hα hβ).1.1, (moved_sums D h hα hβ).1.2]; constructor <;> intro <;> linarith

/-- **The equations at an offset are those of Theorem 37 for the ages since it.** -/
theorem two_iff_solves (h : ∀ i, γ < D.x i) (hα : 0 < α) (hβ : 0 < β) : Two D γ α β ↔ (moved D h).Solves α β := by
  obtain ⟨-, s2, s3⟩ := moved_sums D h hα hβ
  rw [AgesInWindows.Solves, ← mean_iff D h hα hβ, s2, s3]
  constructor
  · rintro ⟨-, h1, h2⟩; exact ⟨h1, by rw [h1, h2]⟩
  · rintro ⟨h1, h2⟩; exact ⟨⟨h, hα, hβ⟩, h1, by rw [h1] at h2; linarith⟩

variable [Nonempty ι]

/-- **Theorem 5, part 1**: at each offset at most one Weibull has the mean and the mean square of the ages. -/
theorem one_at_offset (ho : D.InOrder) {α' β' : ℝ} (h : Two D γ α β) (h' : Two D γ α' β') : α = α' ∧ β = β' := by
  obtain ⟨⟨hx, hα, hβ⟩, -⟩ := id h
  obtain ⟨⟨-, hα', hβ'⟩, -⟩ := id h'
  exact one_answer _ (moved_order D hx ho) hα hα' hβ hβ' ((two_iff_solves D hx hα hβ).mp h) ((two_iff_solves D hx hα' hβ').mp h')

open Classical in
/-- `T(γ)`: the sum of the mean cubes under the Weibull with the offset `γ` that has the mean and the mean square of the ages (and 0 where there is none). -/
noncomputable def third (γ : ℝ) : ℝ := if h : ∃ p : ℝ × ℝ, Two D γ p.1 p.2 then D.expected γ h.choose.1 h.choose.2 3 else 0

lemma third_is (ho : D.InOrder) (h : Two D γ α β) : third D γ = D.expected γ α β 3 := by
  have e : ∃ p : ℝ × ℝ, Two D γ p.1 p.2 := ⟨(α, β), h⟩
  obtain ⟨k1, k2⟩ := one_at_offset D ho h e.choose_spec
  rw [third, dite_eq_left e, ← k1, ← k2]

/-- **Theorem 5, part 1**: the answers are where `T` is the sum of the cubes of the ages. -/
theorem answer_by_third (ho : D.InOrder) : (∃ α β, D.Answer γ α β) ↔ (∃ α β, Two D γ α β) ∧ third D γ = D.total 3 := by
  constructor
  · rintro ⟨α, β, h⟩
    have t : Two D γ α β := ⟨h.1, h.2 1 le_rfl (by norm_num), h.2 2 (by norm_num) (by norm_num)⟩
    exact ⟨⟨α, β, t⟩, (third_is D ho t).trans (h.2 3 (by norm_num) le_rfl).symm⟩
  · rintro ⟨⟨α, β, t⟩, h⟩
    refine ⟨α, β, t.1, fun k k1 k3 => ?_⟩
    interval_cases k
    exacts [t.2.1, t.2.2, by rw [← h, third_is D ho t]]

/-! ## Near an offset -/

lemma expected_cont {τ : Type*} {l : Filter τ} [l.IsCountablyGenerated] {G A B : τ → ℝ} (h : D.Member γ α β) (hG : Tendsto G l (𝓝 γ)) (hA : Tendsto A l (𝓝 α)) (hB : Tendsto B l (𝓝 β)) (k : ℕ) :
    Tendsto (fun p => D.expected (G p) (A p) (B p) k) l (𝓝 (D.expected γ α β k)) :=
  tendsto_finsetSum _ fun i _ => (moment_cont h.2.1 h.2.2 (D.sees h.1 i) hG hA hB k).const_mul _

lemma before_all_near {τ : Type*} {l : Filter τ} {G : τ → ℝ} (h : ∀ i, γ < D.x i) (hG : Tendsto G l (𝓝 γ)) : ∀ᶠ p in l, ∀ i, G p < D.x i :=
  eventually_all.mpr fun i => hG.eventually (gt_mem_nhds (h i))

/-- The mean strictly rises with the scale. -/
lemma mean_scale (h : ∀ i, γ < D.x i) {α α' : ℝ} (hα : 0 < α) (hαα : α < α') (hβ : 0 < β) : D.expected γ α β 1 < D.expected γ α' β 1 := by
  have hα' := hα.trans hαα
  have := under_falls (moved D h) (rpow_pos_of_pos hα' (-β)) (rate_lt hα hαα hβ) hβ le_rfl
  rw [← under_dens _ hα, ← under_dens _ hα', (moved_sums D h hα hβ).1.2, (moved_sums D h hα' hβ).1.2] at this
  linarith

/-- The scale with the mean is continuous in the offset and the shape. -/
lemma scale_tends {τ : Type*} {l : Filter τ} [l.IsCountablyGenerated] {G A B : τ → ℝ} (h : D.Member γ α β) (e : D.total 1 = D.expected γ α β 1) (hG : Tendsto G l (𝓝 γ))
    (hB : Tendsto B l (𝓝 β)) (hA : ∀ᶠ p in l, 0 < A p ∧ D.total 1 = D.expected (G p) (A p) (B p) 1) : Tendsto A l (𝓝 α) := by
  refine tendsto_order.mpr ⟨fun x hx => ?_, fun x hx => ?_⟩
  · rcases le_or_gt x 0 with q | q
    · filter_upwards [hA] with p hp using q.trans_lt hp.1
    · have := mean_scale D h.1 q hx h.2.2
      rw [← e] at this
      filter_upwards [hA, before_all_near D h.1 hG, hB.eventually (lt_mem_nhds h.2.2),
        (expected_cont D (α := x) ⟨h.1, q, h.2.2⟩ hG tendsto_const_nhds hB 1).eventually (gt_mem_nhds this)] with p p1 p2 p3 p4
      by_contra r
      rcases (not_lt.mp r).eq_or_lt with r | r
      · rw [← r] at p4; exact absurd p1.2 p4.ne'
      · have := mean_scale D p2 p1.1 r p3
        linarith [p1.2]
  · have hx0 := h.2.1.trans hx
    have := mean_scale D h.1 h.2.1 hx h.2.2
    rw [← e] at this
    filter_upwards [hA, before_all_near D h.1 hG, hB.eventually (lt_mem_nhds h.2.2),
      (expected_cont D (α := x) ⟨h.1, hx0, h.2.2⟩ hG tendsto_const_nhds hB 1).eventually (lt_mem_nhds this)] with p p1 p2 p3 p4
    by_contra r
    rcases (not_lt.mp r).eq_or_lt with r | r
    · rw [r] at p4; exact absurd p1.2 p4.ne
    · have := mean_scale D p2 hx0 r p3
      linarith [p1.2]

/-- Near an offset and a shape with a scale that has the mean there is one too. -/
lemma scale_near {τ : Type*} {l : Filter τ} [l.IsCountablyGenerated] {G B : τ → ℝ} (h : D.Member γ α β) (e : D.total 1 = D.expected γ α β 1) (hG : Tendsto G l (𝓝 γ))
    (hB : Tendsto B l (𝓝 β)) : ∀ᶠ p in l, ∃ A, 0 < A ∧ D.total 1 = D.expected (G p) A (B p) 1 := by
  have h1 : 0 < α / 2 := half_pos h.2.1
  have h2 : 0 < 2 * α := by linarith [h.2.1]
  have k1 := mean_scale D h.1 h1 (half_lt_self h.2.1) h.2.2
  have k2 := mean_scale D h.1 h.2.1 (show α < 2 * α by linarith [h.2.1]) h.2.2
  rw [← e] at k1 k2
  filter_upwards [before_all_near D h.1 hG, hB.eventually (lt_mem_nhds h.2.2), (expected_cont D (α := α / 2) ⟨h.1, h1, h.2.2⟩ hG tendsto_const_nhds hB 1).eventually (gt_mem_nhds k1),
    (expected_cont D (α := 2 * α) ⟨h.1, h2, h.2.2⟩ hG tendsto_const_nhds hB 1).eventually (lt_mem_nhds k2)] with p p2 p3 p4 p5
  have c : ContinuousOn (fun A => D.expected (G p) A (B p) 1) (Icc (α / 2) (2 * α)) := fun A hA =>
    ContinuousAt.continuousWithinAt (expected_cont D (α := A) ⟨p2, h1.trans_le hA.1, p3⟩ tendsto_const_nhds tendsto_id tendsto_const_nhds 1)
  obtain ⟨A, hA, q⟩ := intermediate_value_Icc (by linarith) c ⟨p4.le, p5.le⟩
  exact ⟨A, h1.trans_le hA.1, q.symm⟩

/-- At one offset the mean square strictly falls in the shape, each with the scale that has the mean. -/
lemma square_shape (ho : D.InOrder) (h : ∀ i, γ < D.x i) {α α' β β' : ℝ} (hα : 0 < α) (hα' : 0 < α') (hβ : 0 < β) (hββ : β < β') (e : D.total 1 = D.expected γ α β 1)
    (e' : D.total 1 = D.expected γ α' β' 1) : D.expected γ α' β' 2 < D.expected γ α β 2 := by
  have hβ' := hβ.trans hββ
  have := squares_fall _ (moved_order D h ho) hα hα' hβ hββ ((mean_iff D h hα hβ).mp e) ((mean_iff D h hα' hβ').mp e')
  rw [(moved_sums D h hα hβ).2.2, (moved_sums D h hα' hβ').2.2, ← e, ← e'] at this
  linarith

/-- Near an offset at which there is one there is one with a shape as near as one likes. -/
lemma two_near (ho : D.InOrder) (h : Two D γ α β) {ε : ℝ} (hε : 0 < ε) : ∀ᶠ γ' in 𝓝 γ, ∃ α' β', Two D γ' α' β' ∧ β - ε < β' ∧ β' < β + ε := by
  obtain ⟨m, e1, e2⟩ := h
  have near := scale_near D (l := 𝓝 γ ×ˢ 𝓝 β) m e1 tendsto_fst tendsto_snd
  obtain ⟨U, hU, V, hV, hUV⟩ := eventually_prod_iff.mp near
  obtain ⟨δ, δ0, hδ⟩ := Metric.eventually_nhds_iff.mp hV
  set η := min (min (δ / 2) (ε / 2)) (β / 2) with hη
  have η0 : 0 < η := lt_min (lt_min (by linarith) (by linarith)) (by linarith [m.2.2])
  have b1 : η ≤ δ / 2 := (min_le_left _ _).trans (min_le_left _ _)
  have b2 : η ≤ ε / 2 := (min_le_left _ _).trans (min_le_right _ _)
  have b3 : η ≤ β / 2 := min_le_right _ _
  have all : ∀ᶠ γ' in 𝓝 γ, ∀ β' ∈ Icc (β - η) (β + η), ∃ A, 0 < A ∧ D.total 1 = D.expected γ' A β' 1 := by
    filter_upwards [hU] with γ' hγ' β' hβ'
    refine hUV hγ' (hδ ?_)
    rw [Real.dist_eq, abs_lt]; constructor <;> linarith [hβ'.1, hβ'.2]
  have in1 : β - η ∈ Icc (β - η) (β + η) := ⟨le_rfl, by linarith⟩
  have in2 : β + η ∈ Icc (β - η) (β + η) := ⟨by linarith, le_rfl⟩
  have p1 : 0 < β - η := by linarith [m.2.2]
  have p2 : 0 < β + η := by linarith [m.2.2]
  obtain ⟨α₁, a1, k1⟩ := all.self_of_nhds _ in1
  obtain ⟨α₂, a2, k2⟩ := all.self_of_nhds _ in2
  have s1 := square_shape D ho m.1 a1 m.2.1 p1 (by linarith) k1 e1
  have s2 := square_shape D ho m.1 m.2.1 a2 m.2.2 (by linarith) e1 k2
  rw [← e2] at s1 s2
  -- the scales next to the offset at the two shapes
  have choice : ∀ β' ∈ Icc (β - η) (β + η), ∃ f : ℝ → ℝ, ∀ᶠ γ' in 𝓝 γ, 0 < f γ' ∧ D.total 1 = D.expected γ' (f γ') β' 1 := fun β' hβ' => by
    have : ∀ γ', ∃ A, (∃ A, 0 < A ∧ D.total 1 = D.expected γ' A β' 1) → 0 < A ∧ D.total 1 = D.expected γ' A β' 1 := fun γ' => by
      by_cases q : ∃ A, 0 < A ∧ D.total 1 = D.expected γ' A β' 1
      · obtain ⟨A, hA⟩ := q; exact ⟨A, fun _ => hA⟩
      · exact ⟨0, fun r => absurd r q⟩
    choose f hf using this
    exact ⟨f, by filter_upwards [all] with γ' hγ' using hf γ' (hγ' β' hβ')⟩
  obtain ⟨f₁, hf₁⟩ := choice _ in1
  obtain ⟨f₂, hf₂⟩ := choice _ in2
  have t1 := scale_tends D (A := f₁) (G := fun γ' => γ') (B := fun _ => β - η) ⟨m.1, a1, p1⟩ k1 tendsto_id tendsto_const_nhds hf₁
  have t2 := scale_tends D (A := f₂) (G := fun γ' => γ') (B := fun _ => β + η) ⟨m.1, a2, p2⟩ k2 tendsto_id tendsto_const_nhds hf₂
  have q1 := (expected_cont D (G := fun γ' => γ') (B := fun _ => β - η) ⟨m.1, a1, p1⟩ tendsto_id t1 tendsto_const_nhds 2).eventually (lt_mem_nhds s1)
  have q2 := (expected_cont D (G := fun γ' => γ') (B := fun _ => β + η) ⟨m.1, a2, p2⟩ tendsto_id t2 tendsto_const_nhds 2).eventually (gt_mem_nhds s2)
  filter_upwards [all, hf₁, hf₂, q1, q2, before_all_near D m.1 (G := fun γ' => γ') tendsto_id] with γ' h0 h1 h2 h3 h4 hx
  have ch : ∀ β', ∃ A, β' ∈ Icc (β - η) (β + η) → 0 < A ∧ D.total 1 = D.expected γ' A β' 1 := fun β' => by
    by_cases q : β' ∈ Icc (β - η) (β + η)
    · obtain ⟨A, hA⟩ := h0 β' q; exact ⟨A, fun _ => hA⟩
    · exact ⟨0, fun r => absurd r q⟩
  choose g hg using ch
  have one : ∀ {A A' β' : ℝ}, 0 < β' → 0 < A → 0 < A' → D.total 1 = D.expected γ' A β' 1 → D.total 1 = D.expected γ' A' β' 1 → A = A' := fun {A A' β'} hβ' hA hA' r r' => by
    rcases lt_trichotomy A A' with q | q | q
    · have := mean_scale D hx hA q hβ'; linarith
    · exact q
    · have := mean_scale D hx hA' q hβ'; linarith
  have cont : ContinuousOn (fun β' => D.expected γ' (g β') β' 2) (Icc (β - η) (β + η)) := fun β' hβ' => by
    have pos : 0 < β' := p1.trans_le hβ'.1
    obtain ⟨r1, r2⟩ := hg β' hβ'
    have id' : Tendsto (fun x : ℝ => x) (𝓝[Icc (β - η) (β + η)] β') (𝓝 β') := nhdsWithin_le_nhds
    have sc := scale_tends D (l := 𝓝[Icc (β - η) (β + η)] β') (G := fun _ => γ') (A := g) (B := fun x => x) ⟨hx, r1, pos⟩ r2 tendsto_const_nhds id'
      (by filter_upwards [self_mem_nhdsWithin] with x hx' using hg x hx')
    exact expected_cont D ⟨hx, r1, pos⟩ tendsto_const_nhds sc id' 2
  have v1 : D.total 2 ≤ D.expected γ' (g (β - η)) (β - η) 2 := by
    rw [one p1 (hg _ in1).1 h1.1 (hg _ in1).2 h1.2]; exact h3.le
  have v2 : D.expected γ' (g (β + η)) (β + η) 2 ≤ D.total 2 := by
    rw [one p2 (hg _ in2).1 h2.1 (hg _ in2).2 h2.2]; exact h4.le
  obtain ⟨β', hβ', r⟩ := intermediate_value_Icc' (by linarith) cont ⟨v2, v1⟩
  exact ⟨g β', β', ⟨⟨hx, (hg β' hβ').1, p1.trans_le hβ'.1⟩, (hg β' hβ').2, r.symm⟩, by linarith [hβ'.1], by linarith [hβ'.2]⟩

/-- **Theorem 5, part 2**: where there is one at an offset there is one at all offsets near it, and `T` is continuous there. -/
theorem near_offsets (ho : D.InOrder) (h : Two D γ α β) : (∀ᶠ γ' in 𝓝 γ, ∃ α' β', Two D γ' α' β') ∧ ContinuousAt (third D) γ := by
  have ex : ∀ᶠ γ' in 𝓝 γ, ∃ α' β', Two D γ' α' β' := (two_near D ho h one_pos).mono fun γ' ⟨α', β', h', _⟩ => ⟨α', β', h'⟩
  refine ⟨ex, ?_⟩
  have ch : ∀ γ', ∃ p : ℝ × ℝ, (∃ α' β', Two D γ' α' β') → Two D γ' p.1 p.2 := fun γ' => by
    by_cases q : ∃ α' β', Two D γ' α' β'
    · obtain ⟨α', β', h'⟩ := q; exact ⟨(α', β'), fun _ => h'⟩
    · exact ⟨(0, 0), fun r => absurd r q⟩
  choose f hf using ch
  have tB : Tendsto (fun γ' => (f γ').2) (𝓝 γ) (𝓝 β) := by
    refine tendsto_order.mpr ⟨fun x hx => ?_, fun x hx => ?_⟩
    · filter_upwards [two_near D ho h (sub_pos.mpr hx)] with γ' ⟨α', β', h', h1, _⟩
      rw [(one_at_offset D ho (hf γ' ⟨α', β', h'⟩) h').2]; linarith
    · filter_upwards [two_near D ho h (sub_pos.mpr hx)] with γ' ⟨α', β', h', _, h1⟩
      rw [(one_at_offset D ho (hf γ' ⟨α', β', h'⟩) h').2]; linarith
  have tA : Tendsto (fun γ' => (f γ').1) (𝓝 γ) (𝓝 α) := scale_tends D (G := fun γ' => γ') h.1 h.2.1 tendsto_id tB (by
    filter_upwards [ex] with γ' hγ' using ⟨(hf γ' hγ').1.2.1, (hf γ' hγ').2.1⟩)
  rw [ContinuousAt, third_is D ho h]
  refine (expected_cont D (G := fun γ' => γ') h.1 tendsto_id tA tB 3).congr' ?_
  filter_upwards [ex] with γ' hγ' using (third_is D ho (hf γ' hγ')).symm

/-- **Theorem 5, part 2**: if there is one at each offset from `u` to `v`, and `T` is above the sum of the cubes at the one and below it at the other, there is an answer with an offset between them. -/
theorem answer_between (ho : D.InOrder) {u v : ℝ} (huv : u ≤ v) (h : ∀ γ ∈ Icc u v, ∃ α β, Two D γ α β)
    (hT : third D u < D.total 3 ∧ D.total 3 < third D v ∨ third D v < D.total 3 ∧ D.total 3 < third D u) : ∃ γ α β, u < γ ∧ γ < v ∧ D.Answer γ α β := by
  have c : ContinuousOn (third D) (Icc u v) := fun γ hγ => by
    obtain ⟨α, β, t⟩ := h γ hγ; exact (near_offsets D ho t).2.continuousWithinAt
  obtain ⟨γ, hγ, e⟩ : ∃ γ ∈ Icc u v, third D γ = D.total 3 := by
    rcases hT with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact intermediate_value_Icc huv c ⟨h1.le, h2.le⟩
    · exact intermediate_value_Icc' huv c ⟨h1.le, h2.le⟩
  obtain ⟨α, β, a⟩ := (answer_by_third D ho).mpr ⟨h γ hγ, e⟩
  have nu : γ ≠ u := fun q => by rw [q] at e; rcases hT with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> linarith
  have nv : γ ≠ v := fun q => by rw [q] at e; rcases hT with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> linarith
  exact ⟨γ, α, β, lt_of_le_of_ne hγ.1 nu.symm, lt_of_le_of_ne hγ.2 nv, a⟩

/-! ## One window -/

/-- A continuous function on a stretch that takes no value twice strictly rises or strictly falls. -/
lemma one_way_on {f : ℝ → ℝ} {S : Set ℝ} (hS : S.OrdConnected) (hc : ContinuousOn f S) (hi : InjOn f S) : StrictMonoOn f S ∨ StrictAntiOn f S := by
  by_contra q
  push Not at q
  obtain ⟨q1, q2⟩ := q
  simp only [StrictMonoOn, StrictAntiOn, not_forall, not_lt] at q1 q2
  obtain ⟨x, hx, y, hy, hxy, h1⟩ := q1
  obtain ⟨u, hu, v, hv, huv, h2⟩ := q2
  have m1 : min x u ∈ S := by rcases min_choice x u with r | r <;> rw [r] <;> assumption
  have m2 : max y v ∈ S := by rcases max_choice y v with r | r <;> rw [r] <;> assumption
  have sub := hS.out m1 m2
  have le : min x u ≤ max y v := (min_le_left _ _).trans (hxy.le.trans (le_max_left _ _))
  have ix : x ∈ Icc (min x u) (max y v) := ⟨min_le_left _ _, hxy.le.trans (le_max_left _ _)⟩
  have iy : y ∈ Icc (min x u) (max y v) := ⟨(min_le_left _ _).trans hxy.le, le_max_left _ _⟩
  have iu : u ∈ Icc (min x u) (max y v) := ⟨min_le_right _ _, huv.le.trans (le_max_right _ _)⟩
  have iv : v ∈ Icc (min x u) (max y v) := ⟨(min_le_right _ _).trans huv.le, le_max_right _ _⟩
  rcases ContinuousOn.strictMonoOn_of_injOn_Icc' le (hc.mono sub) (hi.mono sub) with r | r
  · exact absurd (r ix iy hxy) (not_lt.mpr h1)
  · exact absurd (r iu iv huv) (not_lt.mpr h2)

lemma one_window_order {a : WithBot ℝ} {b : WithTop ℝ} (hw : D.OneWindow a b) : D.InOrder := fun i j => Or.inl
  ⟨((hw i).1.trans (hw j).1.symm).le, ((hw i).2.trans (hw j).2.symm).le⟩

/-- **Theorem 5, part 3**: with one window `(a, b]` for all units and a finite `a`, on a stretch of offsets of no more than `a` at each of which there is one, none of them with the shape 1, `T` strictly
rises or strictly falls. -/
theorem one_way_before {a : ℝ} {b : WithTop ℝ} (hw : D.OneWindow a b) {S : Set ℝ} (hS : S.OrdConnected) (ha : ∀ γ ∈ S, γ ≤ a) (h : ∀ γ ∈ S, ∃ α β, Two D γ α β)
    (h1 : ∀ γ ∈ S, ∀ α β, Two D γ α β → β ≠ 1) : StrictMonoOn (third D) S ∨ StrictAntiOn (third D) S := by
  have ho := one_window_order D hw
  refine one_way_on hS (fun γ hγ => ?_) fun γ hγ γ' hγ' e => ?_
  · obtain ⟨α, β, t⟩ := h γ hγ; exact (near_offsets D ho t).2.continuousWithinAt
  · obtain ⟨α, β, t⟩ := h γ hγ
    obtain ⟨α', β', t'⟩ := h γ' hγ'
    rw [third_is D ho t, third_is D ho t'] at e
    have N := (number_pos D).ne'
    have same : SameMoments γ α β γ' α' β' a b := fun k k1 k3 => by
      have : D.expected γ α β k = D.expected γ' α' β' k := by
        interval_cases k
        exacts [t.2.1.symm.trans t'.2.1, t.2.2.symm.trans t'.2.2, e]
      rw [expected_one D hw, expected_one D hw] at this
      exact mul_left_cancel₀ N this
    have s := sees_one D hw t.1.1
    have s' := sees_one D hw t'.1.1
    by_contra q
    have ne : (γ, α, β) ≠ (γ', α', β') := fun r => q (congrArg Prod.fst r)
    rcases le_total γ γ' with r | r
    · exact h1 γ hγ α β t (both_before t.1.2.1 t.1.2.2 t'.1.2.1 t'.1.2.2 r s'.1 s'.2 same ne (WithBot.coe_le_coe.mpr (ha γ' hγ'))).1.1
    · exact h1 γ hγ α β t (both_before t'.1.2.1 t'.1.2.2 t.1.2.1 t.1.2.2 r s.1 s.2 (fun k k1 k3 => (same k k1 k3).symm) ne.symm (WithBot.coe_le_coe.mpr (ha γ hγ))).1.2

/-- **Theorem 5, the last part**: for any windows, if an answer has the shape 1 and an offset of no more than each start, every Weibull with this shape and scale and such an offset is an answer. -/
theorem exponential_offsets (h : D.Answer γ α 1) (ha : ∀ i, (γ : WithBot ℝ) ≤ D.a i) {γ' : ℝ} (ha' : ∀ i, (γ' : WithBot ℝ) ≤ D.a i) : D.Answer γ' α 1 := by
  have mem : ∀ i, γ' < D.x i := fun i => WithBot.coe_lt_coe.mp ((ha' i).trans_lt (D.after i))
  refine ⟨⟨mem, h.1.2⟩, fun k k1 k3 => ?_⟩
  rw [h.2 k k1 k3]
  refine Finset.sum_congr rfl fun i _ => ?_
  have s1 := D.sees h.1.1 i
  have s2 := D.sees mem i
  rw [moment_is_of_law h.1.2.1 one_pos s1, moment_is_of_law h.1.2.1 one_pos s2]
  have e1 := ha i
  have e2 := ha' i
  have af := D.after i
  have be := D.before i
  generalize D.a i = a at e1 e2 af ⊢
  generalize D.b i = b at be ⊢
  induction a using WithBot.recBotCoe with
  | bot => exact absurd e1 (not_le.mpr (WithBot.bot_lt_coe γ))
  | coe a =>
    have hab : (a : WithTop ℝ) < b := (WithTop.coe_lt_coe.mpr (WithBot.coe_lt_coe.mp af)).trans_le be
    rw [law_of_exponential h.1.2.1 hab (WithBot.coe_le_coe.mp e1) (WithBot.coe_le_coe.mp e2)]

end Data

end Surpyval.MeasureOffsetMomentsAlong

#print axioms Surpyval.MeasureOffsetMomentsAlong.one_at_offset
#print axioms Surpyval.MeasureOffsetMomentsAlong.answer_by_third
#print axioms Surpyval.MeasureOffsetMomentsAlong.near_offsets
#print axioms Surpyval.MeasureOffsetMomentsAlong.answer_between
#print axioms Surpyval.MeasureOffsetMomentsAlong.one_way_before
#print axioms Surpyval.MeasureOffsetMomentsAlong.exponential_offsets
