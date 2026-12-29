import SurpyvalProofs.SolvedManyPeaksRanges
import SurpyvalProofs.SolvedManyPeaksZero

/-!
# Every short stretch is settled

For Theorem 4 (b) and (c) of `docs/proofs/solved_many_peaks.rst`. `FlatShape rows b`: at the shape `b` some rate has both slopes 0, so `ℓ*` has the slope 0 at a
best rate above 0. `Settled rows u v`: the stretch is shown to be of the first, second or third kind of the counting page's Theorem 18 (c), the first by one of the two tests of its (d) (`Tested`).

* `settled_near`: near a shape where the two conditions (2) and (3) of the page hold, every short stretch is settled, but for one with such a shape at an end; and
  there is no other such shape near it.
* `settled_in_the_end`: so on a closed stretch of shapes there are finitely many of them, and there is a length below which every piece is settled.
* `never_settled`, `never_settled_at_zero`: (c), where they do not hold no stretch about the shape is of the second or third kind.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksSettled

open SolvedManyPeaksBest SolvedManyPeaksBend SolvedManyPeaksCeiling SolvedManyPeaksRanges

variable {rows : List Row}

/-- Both slopes are 0 at the shape `b` and some rate. -/
def FlatShape (rows : List Row) (b : ℝ) : Prop := ∃ k, 0 < k ∧ FlatAt rows b k

/-- **A test of the counting page's Theorem 18 (d) passes**, by which a stretch is of the first kind. Every row known to have failed has a window that ends, and all over the stretch the slope in the rate at the rate 0 is below 0; or for some `K > 0` the
slope in the rate is below 0 at `K`, and the slope in the shape, with the hazard at some age `e ^ τ` held, is not 0 at any rate up to `K`. -/
def Tested (rows : List Row) (u v : ℝ) : Prop := (∀ row ∈ rows, row.Gone → row.r ≠ ⊤) ∧
  ((∀ b ∈ Icc u v, startSlope rows b < 0) ∨ ∃ K τ : ℝ, 0 < K ∧ (∀ b ∈ Icc u v, rateSum rows b K < 0) ∧ ∀ b ∈ Icc u v, ∀ k, 0 < k → k ≤ K → lineSum rows (-τ) b k ≠ 0)

lemma tested_first (h : ∀ row ∈ rows, row.Legal) {u v : ℝ} (hu : 0 < u) (H : Tested rows u v) : FirstKind rows u v := by
  obtain ⟨win, neg | ⟨K, τ, hK, neg, held⟩⟩ := H
  · exact first_by_start h hu win neg
  · exact first_by_rate h hu (fun _ _ => hK) neg held

/-- The stretch is of one of the three kinds. -/
def Settled (rows : List Row) (u v : ℝ) : Prop := Tested rows u v ∨ SecondKind rows u v ∨ ∃ φ L R, ThirdKind rows φ u v L R

lemma flatAt_of {b k : ℝ} (h0 : rateSum rows b k = 0) {φ : ℝ} (h1 : lineSum rows φ b k = 0) : FlatAt rows b k :=
  ⟨h0, fun ψ => (line_same h0 ψ φ).trans h1⟩

/-- The slope in the shape at a held factor `k` of the hazard. -/
lemma inShape_is (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : inShape (inTwo rows) (b, k) = lineSum rows 0 b k := by
  have h₁ := hasDeriv_inShape (isOpen_domain rows) ((inTwo_smooth h).of_le one_le_two) (mem_domain (rows := rows) hb hk)
  have h₂ := (path_slopes h (hasDerivAt_const b (log k)) hb).1
  rw [exp_log hk] at h₂
  refine h₁.unique (h₂.congr_of_eventuallyEq ?_)
  filter_upwards [lt_mem_nhds hb] with x hx
  rw [← inTwo_eq h hx hk, ← logLik_sumRows h hx hk]; rfl

lemma rate_is (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : rateSum rows b k = inRate (inTwo rows) (b, k) * k := (inRate_rows h hb hk).symm

/-- At a shape there is a rate above 0 at which the slope in it is 0, or 0 is the best rate: then the rate 0 is in the domain, and the slope there is not above 0. -/
lemma best_or_zero (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a : ℝ} (ha : 0 < a) :
    (∃ c₀, rateSum rows a (exp c₀) = 0) ∨ ((a, 0) ∈ domain rows ∧ inRate (inTwo rows) (a, 0) ≤ 0 ∧ highest rows a = inTwo rows (a, 0)) := by
  obtain ⟨lo, hi, hdom, hlo, hall⟩ := rate_between h hD ha (B := a)
  obtain ⟨t, ht, -, top, hh⟩ := hall a ⟨le_rfl, le_rfl⟩
  have hin : (a, t) ∈ domain rows := hdom ⟨⟨le_rfl, le_rfl⟩, ht⟩
  rcases (hlo.trans ht.1).eq_or_lt with e | e
  · subst e
    refine Or.inr ⟨hin, ?_, hh⟩
    have d := (inTwo_deriv h hin).1.hasDerivWithinAt (s := Ioi 0)
    rw [hasDerivWithinAt_iff_tendsto_slope, sdiff_singleton_eq_self (by simp)] at d
    refine le_of_tendsto d ?_
    filter_upwards [self_mem_nhdsWithin] with k hk
    rw [slope_def_field]
    exact div_nonpos_of_nonpos_of_nonneg (by linarith [top k hk]) (by simpa using (mem_Ioi.mp hk).le)
  · refine Or.inl ⟨log t, ?_⟩
    rw [exp_log e, rate_is h ha e]
    have : IsLocalMax (fun k => inTwo rows (a, k)) t := (lt_mem_nhds e).mono fun k hk => top k hk
    rw [this.hasDerivAt_eq_zero (inTwo_deriv h hin).1, zero_mul]

/-- The slope in the rate falls as the rate grows. -/
lemma rate_falls (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k k' : ℝ} (hb : 0 < b) (hk : 0 ≤ k) (hin : (b, k) ∈ domain rows) (hkk : k < k') :
    inRate (inTwo rows) (b, k') < inRate (inTwo rows) (b, k) := by
  have inD : ∀ x ∈ Icc k k', (b, x) ∈ domain rows := fun x hx => by
    rcases hx.1.eq_or_lt with e | e
    · rwa [← e]
    · exact mem_domain hb (hk.trans_lt e)
  refine strictAntiOn_of_deriv_neg (convex_Icc k k') (f := fun k => inRate (inTwo rows) (b, k)) (fun x hx => (inTwo_deriv h (inD x hx)).2.continuousAt.continuousWithinAt)
    (fun x hx => ?_) ⟨le_rfl, hkk.le⟩ ⟨hkk.le, le_rfl⟩ hkk
  have hx' := interior_subset hx
  rw [(inTwo_deriv h (inD x hx')).2.deriv]
  exact inRate_bends_down h hD hb (hk.trans hx'.1) (inD x hx')

lemma twice_smooth (h : ∀ row ∈ rows, row.Legal) : ContDiffOn ℝ ((1:ℕ) + 1) (inTwo rows) (domain rows) := by simpa [one_add_one_eq_two] using inTwo_smooth h

open SolvedManyPeaksRows in
/-- `σ` of the page is the slope in the rate at the rate 0. -/
lemma startSlope_is (h : ∀ row ∈ rows, row.Legal) {b : ℝ} (hin : (b, 0) ∈ domain rows) : startSlope rows b = inRate (inTwo rows) (b, 0) := by
  have h0 : SolvedManyPeaksRows.openFound rows = 0 := hin.2.resolve_right (lt_irrefl _)
  have first : HasDerivAt (fun k => inTwo rows (b, k)) (sumRows rows fun row => Row.smoothSlope row b 0) 0 := by
    have : (fun k => inTwo rows (b, k)) = fun k => sumRows rows fun row => Row.smoothPart row (b, k) := by
      funext k; simp [inTwo, h0, SolvedManyPeaksRows.smoothPart]
    rw [this]
    exact sum_hasDeriv (F := fun row k => Row.smoothPart row (b, k)) rows fun row => hasDeriv_smooth row b 0
  rw [(inTwo_deriv h hin).1.unique first]
  refine sumRows_congr fun row _ => ?_
  simp only [Row.smoothSlope, zero_mul, SolvedManyPeaksZero.shareSlope_zero]
  congr 1
  generalize row.r = r
  generalize row.goneBy = q
  induction r <;> induction q <;> simp only [onEnd] <;> ring

lemma windows_end (h : ∀ row ∈ rows, row.Legal) (h0 : SolvedManyPeaksRows.openFound rows = 0) : ∀ row ∈ rows, row.Gone → row.r ≠ ⊤ := by
  intro row hr hg hr'
  obtain ⟨hn, -, -, -, -, hkind⟩ := row.parts (h row hr)
  have ho := (mul_eq_zero.mp (SolvedManyPeaksZero.each_closed h h0 row hr)).resolve_left hn.ne'
  unfold Row.Gone at hg
  rw [hr'] at ho
  generalize row.goneBy = q at *
  rcases hkind with ⟨h₁, h₂, -⟩ | ⟨h₁, h₂⟩
  · rw [h₁, h₂] at ho; simp [onEnd] at ho
  · rw [h₁] at ho hg
    induction q with
    | top => simp at hg
    | coe q => simp [onEnd] at ho

/-- **A best rate of 0**: on every stretch near enough to the shape a test of the counting page's Theorem 18 (d) passes, the first if the slope in the rate at 0 is below 0, and the second if it is 0 and that in the shape is not. -/
theorem first_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a : ℝ} (ha : 0 < a) (hin : (a, 0) ∈ domain rows) (hle : inRate (inTwo rows) (a, 0) ≤ 0)
    (h3 : inRate (inTwo rows) (a, 0) = 0 → inShape (inTwo rows) (a, 0) ≠ 0) : ∃ δ > 0, δ ≤ a ∧ ∀ u v, a - δ < u → v < a + δ → Tested rows u v := by
  have h0 : SolvedManyPeaksRows.openFound rows = 0 := hin.2.resolve_right (lt_irrefl _)
  have win := windows_end h h0
  have inD : ∀ b k, 0 < b → (b, k) ∈ domain rows := fun b k hb => ⟨hb, Or.inl h0⟩
  have cr : ∀ k, ContinuousAt (inRate (inTwo rows)) (a, k) := fun k => (inRate_smooth (isOpen_domain rows) (twice_smooth h)).continuousOn.continuousAt ((isOpen_domain rows).mem_nhds (inD a k ha))
  have cs : ContinuousAt (inShape (inTwo rows)) (a, 0) := (inShape_smooth (isOpen_domain rows) (twice_smooth h)).continuousOn.continuousAt ((isOpen_domain rows).mem_nhds hin)
  have pos : ∀ {δ b : ℝ}, δ ≤ a → |b - a| < δ → 0 < b := fun hδ hb => by linarith [(abs_lt.mp hb).1]
  have ins : ∀ {δ u v b : ℝ}, a - δ < u → v < a + δ → b ∈ Icc u v → |b - a| < δ := fun hu hv hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
  rcases hle.lt_or_eq with neg | zero
  · obtain ⟨r, hr, hall⟩ := box (P := fun b k => inRate (inTwo rows) (b, k) < 0) ((cr 0).eventually (gt_mem_nhds neg))
    refine ⟨min r a, lt_min hr ha, min_le_right _ _, fun u v hu hv => ⟨win, Or.inl fun b hb => ?_⟩⟩
    have hb := ins hu hv hb
    rw [startSlope_is h (inD b 0 (pos (min_le_right _ _) hb))]
    exact hall b 0 (hb.trans_le (min_le_left _ _)) (by simpa using hr)
  · obtain ⟨r, hr, hall⟩ := box (P := fun b k => inShape (inTwo rows) (b, k) ≠ 0) (cs.eventually_ne (h3 zero))
    have K0 : 0 < r / 2 := half_pos hr
    have down : inRate (inTwo rows) (a, r / 2) < 0 := zero ▸ rate_falls h hD ha le_rfl hin K0
    obtain ⟨r', hr', hall'⟩ := box (P := fun b k => inRate (inTwo rows) (b, k) < 0) ((cr (r / 2)).eventually (gt_mem_nhds down))
    refine ⟨min (min r r') a, lt_min (lt_min hr hr') ha, min_le_right _ _, fun u v hu hv => ⟨win, Or.inr ⟨r / 2, 0, K0, fun b hb => ?_, fun b hb k hk hkK => ?_⟩⟩⟩
    · have hb := ins hu hv hb
      rw [rate_is h (pos (min_le_right _ _) hb) K0]
      exact mul_neg_of_neg_of_pos (hall' b (r / 2) (hb.trans_le ((min_le_left _ _).trans (min_le_right _ _))) (by simpa using hr')) K0
    · have hb := ins hu hv hb
      rw [neg_zero, ← inShape_is h (pos (min_le_right _ _) hb) hk]
      exact hall b k (hb.trans_le ((min_le_left _ _).trans (min_le_left _ _))) (by rw [sub_zero, abs_of_pos hk]; linarith)

/-- **Near a shape every short stretch is settled**, if (2) and (3) of Theorem 4 (b) hold there, but for one with a shape of slope 0 at an end; and no other shape
near it has the slope 0 at a best rate above 0. -/
theorem settled_near (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a : ℝ} (ha : 0 < a) (h2 : ∀ k, 0 < k → FlatAt rows a k → curveBend rows 0 a k ≠ 0)
    (h3 : (a, 0) ∈ domain rows → inRate (inTwo rows) (a, 0) = 0 → inShape (inTwo rows) (a, 0) ≠ 0) :
    ∃ δ > 0, (∀ u v, u ≤ v → a - δ < u → v < a + δ → ¬FlatShape rows u → ¬FlatShape rows v → Settled rows u v) ∧ ∀ b, |b - a| < δ → FlatShape rows b → b = a := by
  have hs := apart_says hD
  rcases best_or_zero h hD ha with ⟨c₀, h0⟩ | ⟨hin, hle, -⟩
  · by_cases hz : lineSum rows 0 a (exp c₀) = 0
    · have hne := h2 _ (exp_pos c₀) (flatAt_of h0 hz)
      obtain ⟨φ, δ, hδ, hall⟩ := third_near h hD ha h0 hne
      -- there is a best rate above 0 near it, and the slope moves
      obtain ⟨μ, hμ, f, hall₁⟩ := ranges_shrink h hD ha h0 0
      obtain ⟨δ₁, hδ₁, hall₁⟩ := hall₁ 1 one_pos
      have rates : ∀ b, ∃ c, |b - a| < δ₁ → 0 < b ∧ rateSum rows b (exp c) = 0 := fun b => by
        by_cases hb : |b - a| < δ₁
        · obtain ⟨c, s, -, -, -, hdata⟩ := hall₁ b b b ⟨le_rfl, le_rfl⟩ (by linarith [(abs_lt.mp hb).1]) (by linarith [(abs_lt.mp hb).2])
          have hb' : b ∈ Icc b b := ⟨le_rfl, le_rfl⟩
          obtain ⟨x, -, x0, hx⟩ := rate_near h hdata.start (lineK_pos c 0 b b) hμ hdata.below hdata.delta (hdata.small b hb') (hdata.steep b hb')
          exact ⟨log (x * lineK c 0 b b), fun _ => ⟨hdata.start, by rw [exp_log (mul_pos x0 (lineK_pos _ _ _ _))]; exact hx⟩⟩
        · exact ⟨0, fun hc => absurd hc hb⟩
      choose K hK using rates
      have only : ∀ {b k : ℝ}, |b - a| < δ₁ → 0 < k → rateSum rows b k = 0 → k = exp (K b) := fun {b k} hb hk e => by
        have t := best_rate h hs (hK b hb).1 (hK b hb).2
        rcases lt_trichotomy (log k) (K b) with c | c | c
        · have := t.2.1 _ c; rw [exp_log hk, e] at this; exact absurd this (lt_irrefl _)
        · rw [← c, exp_log hk]
        · have := t.2.2 _ c; rw [exp_log hk, e] at this; exact absurd this (lt_irrefl _)
      have self : |a - a| < δ₁ := by simpa using hδ₁
      have eK : exp (K a) = exp c₀ := (only self (exp_pos c₀) h0).symm
      have wide : ∀ b ∈ Icc (a - δ₁ / 2) (a + δ₁ / 2), |b - a| < δ₁ := fun b hb => abs_lt.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
      have u0 : 0 < a - δ₁ / 2 := (hK _ (wide _ ⟨le_rfl, by linarith⟩)).1
      have moves := (curve_slopes h hs (φ := 0) u0 (v := a + δ₁ / 2) (K := K) (fun b hb => (hK b (wide b hb)).2) (b := a) ⟨by linarith, by linarith⟩ (bendSum_pos h hD ha (exp_pos _))).2
      rw [eK] at moves
      have alone := moves.eventually_ne (c := 0) hne
      rw [eventually_nhdsWithin_iff] at alone
      obtain ⟨δ₂, hδ₂, alone⟩ := Metric.eventually_nhds_iff.mp alone
      have one : ∀ b, |b - a| < min δ₁ δ₂ → FlatShape rows b → b = a := fun b hb ⟨k, hk, hf⟩ => by
        by_contra hba
        have b₁ := hb.trans_le (min_le_left _ _)
        refine alone (y := b) (by rw [Real.dist_eq]; exact hb.trans_le (min_le_right _ _)) hba ?_
        rw [← only b₁ hk hf.1]; exact hf.2 0
      refine ⟨min δ (min δ₁ δ₂), lt_min hδ (lt_min hδ₁ hδ₂), fun u v huv hu hv nu nv => ?_, fun b hb => one b (hb.trans_le (min_le_right _ _))⟩
      have d := min_le_left δ (min δ₁ δ₂)
      obtain ⟨L, R, hT⟩ := hall u v huv (by linarith) (by linarith) (fun k hk e₁ e₂ => nu ⟨k, hk, flatAt_of e₁ e₂⟩) fun k hk e₁ e₂ => nv ⟨k, hk, flatAt_of e₁ e₂⟩
      exact Or.inr (Or.inr ⟨φ, L, R, hT⟩)
    · obtain ⟨δ, hδ, hall⟩ := second_near h hD ha h0 hz
      refine ⟨δ, hδ, fun u v huv hu hv _ _ => Or.inr (Or.inl (hall u v huv hu hv)), fun b hb ⟨k, hk, hf⟩ => ?_⟩
      have hb := abs_lt.mp hb
      exact absurd hf (second_is_first h hs (hall b b le_rfl (by linarith) (by linarith)) b ⟨le_rfl, le_rfl⟩ k hk)
  · obtain ⟨δ, hδ, hδa, hall⟩ := first_near h hD ha hin hle (h3 hin)
    refine ⟨δ, hδ, fun u v _ hu hv _ _ => Or.inl (hall u v hu hv), fun b hb ⟨k, hk, hf⟩ => ?_⟩
    have hb := abs_lt.mp hb
    exact absurd hf (tested_first h (show 0 < b by linarith) (hall b b (by linarith) (by linarith)) b ⟨le_rfl, le_rfl⟩ k hk)

/-- (2) of Theorem 4 (b): where the slope of `ℓ*` is 0 at a best rate above 0, the second slope is not 0. -/
def NoMeeting (rows : List Row) (S : Set ℝ) : Prop := ∀ b ∈ S, ∀ k, 0 < k → FlatAt rows b k → curveBend rows 0 b k ≠ 0

/-- (3) of Theorem 4 (b): where the slope in the rate is 0 at a rate of 0, that in the shape is not 0 there. -/
def NoCorner (rows : List Row) (S : Set ℝ) : Prop := ∀ b ∈ S, (b, 0) ∈ domain rows → inRate (inTwo rows) (b, 0) = 0 → inShape (inTwo rows) (b, 0) ≠ 0

/-- **Short pieces are settled.** On a closed stretch of shapes where (2) and (3) hold there are finitely many shapes of slope 0 at a best rate above 0, and there is a
length below which every piece is of one of the three kinds, but for one with such a shape at an end. -/
theorem settled_in_the_end (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b₀ B : ℝ} (hb₀ : 0 < b₀) (h2 : NoMeeting rows (Icc b₀ B)) (h3 : NoCorner rows (Icc b₀ B)) :
    {b ∈ Icc b₀ B | FlatShape rows b}.Finite ∧
      ∃ w > 0, ∀ u v, b₀ ≤ u → u ≤ v → v ≤ B → v - u < w → ¬FlatShape rows u → ¬FlatShape rows v → Settled rows u v := by
  have ex : ∀ a, ∃ δ > 0, a ∈ Icc b₀ B → (∀ u v, u ≤ v → a - δ < u → v < a + δ → ¬FlatShape rows u → ¬FlatShape rows v → Settled rows u v) ∧
      ∀ b, |b - a| < δ → FlatShape rows b → b = a := fun a => by
    by_cases ha : a ∈ Icc b₀ B
    · obtain ⟨δ, hδ, hall⟩ := settled_near h hD (hb₀.trans_le ha.1) (h2 a ha) (h3 a ha)
      exact ⟨δ, hδ, fun _ => hall⟩
    · exact ⟨1, one_pos, fun hc => absurd hc ha⟩
  choose δ hδ hall using ex
  constructor
  · obtain ⟨t, ht, hcov⟩ := isCompact_Icc.elim_nhds_subcover (fun a => Metric.ball a (δ a)) (fun a (_ : a ∈ Icc b₀ B) => Metric.ball_mem_nhds a (hδ a))
    refine t.finite_toSet.subset fun b ⟨hb, hf⟩ => ?_
    obtain ⟨a, ha, hba⟩ := mem_iUnion₂.mp (hcov hb)
    rw [Metric.mem_ball, Real.dist_eq] at hba
    rw [(hall a (ht a ha)).2 b hba hf]; exact ha
  · obtain ⟨w, hw, hleb⟩ := lebesgue_number_lemma_of_metric (s := Icc b₀ B) (c := fun a : Icc b₀ B => Metric.ball (a : ℝ) (δ a)) isCompact_Icc
      (fun _ => Metric.isOpen_ball) (fun a ha => mem_iUnion.mpr ⟨⟨a, ha⟩, Metric.mem_ball_self (hδ a)⟩)
    refine ⟨w, hw, fun u v hu huv hv hvu nu nv => ?_⟩
    obtain ⟨a, ha⟩ := hleb u ⟨hu, huv.trans hv⟩
    have h₁ := ha (Metric.mem_ball_self hw)
    have h₂ := ha (show v ∈ Metric.ball u w by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith)
    rw [Metric.mem_ball, Real.dist_eq, abs_lt] at h₁ h₂
    exact (hall a a.2).1 u v huv (by linarith [h₁.1]) (by linarith [h₂.2]) nu nv

/-! ## Where it does not end -/

/-- The second slope of `ℓ*` does not depend on the line. -/
lemma bend_same (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) (h0 : rateSum rows b k = 0) (φ ψ : ℝ) :
    curveBend rows φ b k = curveBend rows ψ b k := by
  have hB := bendSum_pos h hD hb hk
  have tw := twice_sum hb h hk
  rw [h0, zero_sub] at tw
  obtain ⟨δ, rfl⟩ : ∃ δ, φ = ψ + δ := ⟨φ - ψ, by ring⟩
  have e₁ : (sumRows rows fun row => row.inRateMoves (ψ + δ) b k) = (sumRows rows fun row => row.inRateMoves ψ b k) + δ * sumRows rows fun row => row.rateTwice b k := by
    rw [← sumRows_scaled, ← sumRows_add]; exact sumRows_congr fun row _ => turn_moves _ _
  have e₂ : (sumRows rows fun row => row.bendsAlong (ψ + δ) b k) = (sumRows rows fun row => row.bendsAlong ψ b k) + 2 * δ * (sumRows rows fun row => row.inRateMoves ψ b k) +
      δ ^ 2 * sumRows rows fun row => row.rateTwice b k := by
    rw [← sumRows_scaled, ← sumRows_scaled, ← sumRows_add, ← sumRows_add]; exact sumRows_congr fun row _ => turn_bends _ _
  unfold curveBend
  rw [e₁, e₂, tw]; field_simp; ring

/-- **Theorem 4 (c)** of solved_many_peaks.rst: where a peak and a pass have met (both slopes of `ℓ*` are 0 at a best rate above 0), no stretch with that shape on it
is of any of the three kinds, however short. -/
theorem never_settled (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a k : ℝ} (hk : 0 < k) (hf : FlatAt rows a k) (h2 : curveBend rows 0 a k = 0) {u v : ℝ}
    (hu : 0 < u) (huv : u < v) (ha : a ∈ Icc u v) : ¬Settled rows u v := by
  have hs := apart_says hD
  rintro (h₁ | h₁ | ⟨φ, L, R, h₁⟩)
  · exact tested_first h hu h₁ a ha k hk hf
  · exact second_is_first h hs h₁ a ha k hk hf
  · have hC := (third_is_curved h hs huv h₁).1
    have a0 := hC.start.trans_le ha.1
    rw [bend_same h hD a0 hk hf.1 0 φ] at h2
    rcases hC.oneWay with c | c
    · exact (c a ha k hk hf.1).ne h2
    · exact (c a ha k hk hf.1).ne' h2

/-- **Theorem 4 (c)**, at a rate of 0: if both slopes are 0 at the shape `a` and the rate 0, no stretch with `a` on it is of the second or the third kind, and neither test of
the counting page's Theorem 18 (d) for the first kind can be passed with a margin: the slope at the rate 0 is not below 0, and with the hazard at any age held the slope goes to 0
with the rate. -/
theorem never_settled_at_zero (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {a : ℝ} (hin : (a, 0) ∈ domain rows) (hr : inRate (inTwo rows) (a, 0) = 0)
    (hb : inShape (inTwo rows) (a, 0) = 0) {u v : ℝ} (ha : a ∈ Icc u v) :
    ¬SecondKind rows u v ∧ (∀ φ L R, ¬ThirdKind rows φ u v L R) ∧ (∀ g < 0, ∃ b ∈ Icc u v, ¬inRate (inTwo rows) (b, 0) ≤ g) ∧
      ∀ τ, Tendsto (fun k => lineSum rows (-τ) a k) (𝓝[>] 0) (𝓝 0) := by
  have a0 : 0 < a := hin.1
  have neg : ∀ k, 0 < k → rateSum rows a k ≠ 0 := fun k hk => by
    rw [rate_is h a0 hk]
    exact (mul_neg_of_neg_of_pos (hr ▸ rate_falls h hD a0 le_rfl hin hk) hk).ne
  have data : ∀ {φ m c₀ s μ f q₁ q₂ r₁ r₂ : ℝ}, ¬StripData rows φ u v m c₀ s μ f q₁ q₂ r₁ r₂ := fun hd => by
    obtain ⟨x, -, x0, hx⟩ := rate_near h (hd.start.trans_le ha.1) (lineK_pos _ _ _ a) hd.mu hd.below hd.delta (hd.small a ha) (hd.steep a ha)
    exact neg _ (mul_pos x0 (lineK_pos _ _ _ _)) hx
  refine ⟨?_, ?_, fun g hg => ⟨a, ha, by rw [hr]; exact not_le.mpr hg⟩, fun τ => ?_⟩
  · rintro ⟨φ, m, c₀, s, μ, f, q₁, q₂, r₁, r₂, hd, -⟩; exact data hd
  · rintro φ L R ⟨⟨m, c₀, s, μ, f, q₁, q₂, r₁, r₂, hd, -⟩, -⟩; exact data hd
  · have path : Tendsto (fun k : ℝ => (a, k)) (𝓝[>] 0) (𝓝 (a, 0)) := (Continuous.prodMk_right a).continuousAt.tendsto.mono_left nhdsWithin_le_nhds
    have cs := ((inShape_smooth (isOpen_domain rows) (twice_smooth h)).continuousOn.continuousAt ((isOpen_domain rows).mem_nhds hin)).tendsto.comp path
    have cr := ((inRate_smooth (isOpen_domain rows) (twice_smooth h)).continuousOn.continuousAt ((isOpen_domain rows).mem_nhds hin)).tendsto.comp path
    rw [hb] at cs
    rw [hr] at cr
    have t := cs.add (((cr.mul (tendsto_id.mono_left nhdsWithin_le_nhds : Tendsto (fun k : ℝ => k) (𝓝[>] 0) (𝓝 0)))).const_mul (-τ))
    rw [mul_zero, mul_zero, add_zero] at t
    refine t.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with k hk
    have hk : 0 < k := hk
    have e := turn_sum (rows := rows) 0 (-τ) a k
    rw [zero_add] at e
    simp only [Function.comp, e, inShape_is h a0 hk, rate_is h a0 hk, id]

end Surpyval.SolvedManyPeaksSettled

#print axioms Surpyval.SolvedManyPeaksSettled.settled_near
#print axioms Surpyval.SolvedManyPeaksSettled.settled_in_the_end
#print axioms Surpyval.SolvedManyPeaksSettled.never_settled
#print axioms Surpyval.SolvedManyPeaksSettled.never_settled_at_zero
