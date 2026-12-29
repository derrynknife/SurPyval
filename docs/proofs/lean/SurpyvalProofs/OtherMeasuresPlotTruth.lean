import SurpyvalProofs.OtherMeasuresPlotStar
import SurpyvalProofs.OtherMeasuresLine
import SurpyvalProofs.OtherMeasuresLeastTruth

/-!
# The line goes to the truth

`docs/proofs/other_measures.rst`, Theorem 29: the line of a probability plot goes to the truth as the number of units grows, for either direction, and the correlation goes to 1. Cases 1, 3 and 4 are one theorem (`plot_to_truth`), with `C = ⊤` in case 1 and `C = L` in case 3
(`complete_sees`, `stopped_sees`); case 2 is `plot_to_truth_type2`. The Exponential and the Rayleigh are `plot_to_truth_ray` and `plot_to_truth_ray_type2`. What is asked of a law, `Tame`, is shown for them in `OtherMeasuresTame`.
-/

open Set Filter Topology Real MeasureTheory ProbabilityTheory
open Surpyval.OtherMeasuresTruth Surpyval.OtherMeasuresTruthCounts Surpyval.OtherMeasuresTruthSample Surpyval.OtherMeasuresLeastTruth Surpyval.OtherMeasuresPlotData Surpyval.OtherMeasuresPlotStar Surpyval.OtherMeasuresLine

namespace Surpyval.OtherMeasuresPlotTruth

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr] {T : ℕ → Ω → ℝ} {C : ℕ → Ω → EReal} {Φ : ℝ → ℝ} {u b : ℝ}

/-- The chances of failure of the member `(u, b)`. -/
noncomputable def member (Φ : ℝ → ℝ) (u b y : ℝ) : ℝ := Φ ((y - u) / b)

/-- **Every rule for the positions** goes to the true chances, uniformly up to an age that a unit can still be on test at. -/
theorem position_uniform {pos : Position} (hr : Rule pos) {G : ℝ → ℝ} (h : Sample Pr T C G) {a : ℝ} (ha : 0 < testShare Pr T C a) :
    ∀ᵐ ω ∂Pr, ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ≤ a, |pos (T · ω) (C · ω) n x - G x| ≤ ε := by
  obtain ⟨M, hM⟩ := hr.near
  filter_upwards [chance_uniform h ha, counts h a] with ω h1 h2 ε hε
  have y := (h2 a (self_mem_grid a)).2
  set β := testShare Pr T C a with hβ
  -- the bound on the distance from Nelson-Aalen's goes to 0
  have inv : Tendsto (fun n : ℕ => (1:ℝ) / n) atTop (𝓝 0) := tendsto_const_div_atTop_nhds_zero_nat 1
  have lim : Tendsto (fun n : ℕ => |M| * (((onTest (T · ω) (C · ω) n a : ℝ) / n)⁻¹ ^ 2 * (1 / n) + 1 / n)) atTop (𝓝 (|M| * (β⁻¹ ^ 2 * 0 + 0))) := (((y.inv₀ ha.ne').pow 2 |>.mul inv).add inv).const_mul _
  rw [mul_zero, zero_add, mul_zero] at lim
  have many : ∀ᶠ n : ℕ in atTop, 2 ≤ onTest (T · ω) (C · ω) n a := by
    filter_upwards [y.eventually_const_lt (show β / 2 < β by linarith), tendsto_natCast_atTop_atTop.eventually_gt_atTop (4 / β), eventually_gt_atTop 0] with n a1 a2 n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    rw [lt_div_iff₀ n0'] at a1
    rw [div_lt_iff₀ ha] at a2
    have : (2:ℝ) ≤ onTest (T · ω) (C · ω) n a := by linarith
    exact_mod_cast this
  filter_upwards [h1 (ε / 2) (half_pos hε), lim.eventually_lt_const (half_pos hε), many, eventually_gt_atTop 0] with n a1 a2 a3 n0 x hx
  have n0' : (0:ℝ) < n := by exact_mod_cast n0
  have y0 : (0:ℝ) < onTest (T · ω) (C · ω) n a := by exact_mod_cast (show 0 < onTest (T · ω) (C · ω) n a by omega)
  have b := hM (T · ω) (C · ω) n a a3 x hx
  have e : ((onTest (T · ω) (C · ω) n a : ℝ) / n)⁻¹ ^ 2 * (1 / n) = n / (onTest (T · ω) (C · ω) n a : ℝ) ^ 2 := by field_simp
  rw [e] at a2
  have b' : |pos (T · ω) (C · ω) n x - chance (T · ω) (C · ω) n x| ≤ ε / 2 := b.trans ((mul_le_mul_of_nonneg_right (le_abs_self M) (by positivity)).trans a2.le)
  have := abs_sub_le (pos (T · ω) (C · ω) n x) (chance (T · ω) (C · ω) n x) (G x)
  linarith [a1 x hx]

/-- What is known of a plot in the end: it settles, as `line_to_truth` asks, and a share of the points is at places with a chance above 0. The points are units `k`, at the ages `ζ (T k)` on the scale of the truth. -/
def Told29 (Φ : ℝ → ℝ) (S : ℕ → Finset ℕ) (z : ℕ → ℝ) (p : ℕ → ℕ → ℝ) : Prop :=
  Settling S z (fun n k => placeOf Φ (p n k)) ∧ ∃ η l : ℝ, 0 < η ∧ 0 < Φ l ∧ ∀ᶠ n : ℕ in atTop, η * n ≤ ((S n).filter fun k => l ≤ z k).card

/-- Failures in a stretch over which the share seen to fail grows are in the end a share of `n`. -/
lemma held_between {t : ℕ → ℝ} {c : ℕ → EReal} {P : ℕ → Finset ℕ} {x y A A' : ℝ} (lx : Tendsto (fun n : ℕ => (failed t c n x : ℝ) / n) atTop (𝓝 A)) (ly : Tendsto (fun n : ℕ => (failed t c n y : ℝ) / n) atTop (𝓝 A'))
    (lt : A < A') (hP : ∀ᶠ n in atTop, ∀ k < n, Fails t c k → t k ≤ y → k ∈ P n) : ∀ᶠ n : ℕ in atTop, (A' - A) / 2 * n ≤ ((P n).filter fun k => x < t k ∧ t k ≤ y).card := by
  classical
  filter_upwards [(ly.sub lx).eventually_const_lt (show (A' - A) / 2 < A' - A by linarith), hP, eventually_gt_atTop 0] with n a1 a2 n0
  have n0' : (0:ℝ) < n := by exact_mod_cast n0
  rw [← sub_div, lt_div_iff₀ n0'] at a1
  have key : failed t c n y ≤ failed t c n x + ((P n).filter fun k => x < t k ∧ t k ≤ y).card := by
    refine (Finset.card_le_card fun k hk => ?_).trans (Finset.card_union_le _ _)
    obtain ⟨k1, k2, k3⟩ := Finset.mem_filter.1 hk
    rw [Finset.mem_union]
    rcases le_or_gt (t k) x with q | q
    · exact Or.inl (Finset.mem_filter.2 ⟨k1, k2, q⟩)
    · exact Or.inr (Finset.mem_filter.2 ⟨a2 k (Finset.mem_range.1 k1) k2 k3, q, k3⟩)
  have key' : (failed t c n y : ℝ) ≤ failed t c n x + ((P n).filter fun k => x < t k ∧ t k ≤ y).card := by exact_mod_cast key
  linarith

/-- What is known of a plot, put together. -/
lemma told_of {S : ℕ → Finset ℕ} {t : ℕ → ℝ} {p : ℕ → ℕ → ℝ} (hb : 0 < b) (sub : ∀ n, S n ⊆ Finset.range n) (star : Tendsto (fun n : ℕ => (∑ k ∈ S n, ((t k - u) / b - placeOf Φ (p n k)) ^ 2) / n) atTop (𝓝 0))
    (held : ∃ M : ℝ, ∀ᶠ n : ℕ in atTop, ∀ S ⊆ Finset.range n, ∑ k ∈ S, ((t k - u) / b) ^ 2 ≤ M * n) {l r l' r' η η' : ℝ} (o : r < l') (g : 0 < member Φ u b l) (hη : 0 < η) (hη' : 0 < η')
    (H1 : ∀ᶠ n : ℕ in atTop, η * n ≤ ((S n).filter fun k => l < t k ∧ t k ≤ r).card) (H2 : ∀ᶠ n : ℕ in atTop, η' * n ≤ ((S n).filter fun k => l' < t k ∧ t k ≤ r').card) :
    Told29 Φ S (fun k => (t k - u) / b) p := by
  have up : StrictMono fun y : ℝ => (y - u) / b := fun x y hxy => div_lt_div_of_pos_right (by linarith) hb
  obtain ⟨M, hM⟩ := held
  refine ⟨⟨fun n => (Finset.card_le_card (sub n)).trans (Finset.card_range n).le, star, ⟨M, hM.mono fun n k => k _ (sub n)⟩, ?_⟩, η, (l - u) / b, hη, g, ?_⟩
  · refine ⟨min η η', (r - u) / b, (l' - u) / b, lt_min hη hη', up o, ?_⟩
    filter_upwards [H1, H2] with n a1 a2
    constructor
    · refine (mul_le_mul_of_nonneg_right (min_le_left _ _) n.cast_nonneg).trans (a1.trans ?_)
      exact_mod_cast Finset.card_le_card fun k hk => by obtain ⟨k1, k2⟩ := Finset.mem_filter.1 hk; exact Finset.mem_filter.2 ⟨k1, up.monotone k2.2⟩
    · refine (mul_le_mul_of_nonneg_right (min_le_right _ _) n.cast_nonneg).trans (a2.trans ?_)
      exact_mod_cast Finset.card_le_card fun k hk => by obtain ⟨k1, k2⟩ := Finset.mem_filter.1 hk; exact Finset.mem_filter.2 ⟨k1, up.monotone k2.1.le⟩
  · filter_upwards [H1] with n a1
    refine a1.trans ?_
    exact_mod_cast Finset.card_le_card fun k hk => by obtain ⟨k1, k2⟩ := Finset.mem_filter.1 hk; exact Finset.mem_filter.2 ⟨k1, up.monotone k2.1.le⟩

lemma points_sub (pos : Position) (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) : points pos t c n ⊆ Finset.range n := by
  classical
  exact (Finset.filter_subset _ _).trans (Finset.filter_subset _ _)

/-- Where the positions are near the true chances up to `a`, with `G a < 1`, all failures up to `a` are points. -/
lemma all_points {pos : Position} {G : ℝ → ℝ} {t : ℕ → ℝ} {c : ℕ → EReal} {a : ℝ} (mono : Monotone G) (lt : G a < 1) (h : ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ≤ a, |pos t c n x - G x| ≤ ε) :
    ∀ᶠ n in atTop, ∀ k < n, Fails t c k → t k ≤ a → k ∈ points pos t c n := by
  classical
  filter_upwards [h ((1 - G a) / 2) (by linarith)] with n a2 k hk f le
  refine Finset.mem_filter.2 ⟨Finset.mem_filter.2 ⟨Finset.mem_range.2 hk, f⟩, ?_⟩
  have b1 := (abs_le.1 (a2 (t k) le)).2
  have b2 := mono le
  linarith

/-- The same for the points of data, in cases 1, 3 and 4. -/
lemma told_data {pos : Position} (hr : Rule pos) (hΦ : Tame Φ) (hb : 0 < b) {t : ℕ → ℝ} {c : ℕ → EReal} (inj : ∀ i j, t i = t j → i = j) (inner : ∀ ε > 0, Inner pos (member Φ u b) (fun y => (y - u) / b) t c ε)
    (held : ∃ M : ℝ, ∀ᶠ n : ℕ in atTop, ∀ S ⊆ Finset.range n, ∑ k ∈ S, ((t k - u) / b) ^ 2 ≤ M * n) {A : ℝ → ℝ} {l r l' r' : ℝ} (o1 : r < l') (o2 : l' < r') (g : 0 < member Φ u b l) (g1 : A l < A r) (g2 : A l' < A r') (G1 : member Φ u b r' < 1)
    (lim : ∀ x ∈ ({l, r, l', r'} : Set ℝ), Tendsto (fun n : ℕ => (failed t c n x : ℝ) / n) atTop (𝓝 (A x))) (near : ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ≤ r', |pos t c n x - member Φ u b x| ≤ ε) :
    Told29 Φ (points pos t c) (fun k => (t k - u) / b) fun n k => pos t c n (t k) := by
  have up : StrictMono fun y : ℝ => (y - u) / b := fun x y hxy => div_lt_div_of_pos_right (by linarith) hb
  have mono : Monotone (member Φ u b) := fun x y hxy => hΦ.mono (up.monotone hxy)
  have pts := all_points mono G1 near
  have st : Tendsto (fun n : ℕ => (∑ k ∈ points pos t c n, ((t k - u) / b - placeOf Φ (pos t c n (t k))) ^ 2) / n) atTop (𝓝 0) :=
    star (ζ := fun y => (y - u) / b) (Φ := Φ) (pos := pos) (t := t) (c := c) hr hΦ inj up fun ε hε => by have := inner ε hε; unfold member at this; exact this
  have H1 : ∀ᶠ n : ℕ in atTop, (A r - A l) / 2 * n ≤ ((points pos t c n).filter fun k => l < t k ∧ t k ≤ r).card :=
    held_between (lim l (by simp)) (lim r (by simp)) g1 (pts.mono fun n a k hk f le => a k hk f (le.trans (o1.trans o2).le))
  have H2 : ∀ᶠ n : ℕ in atTop, (A r' - A l') / 2 * n ≤ ((points pos t c n).filter fun k => l' < t k ∧ t k ≤ r').card := held_between (lim l' (by simp)) (lim r' (by simp)) g2 pts
  exact told_of (p := fun n k => pos t c n (t k)) hb (points_sub pos t c) st held o1 g (half_pos (sub_pos.2 g1)) (half_pos (sub_pos.2 g2)) H1 H2

/-- What is asked of the data: the true law is that of the member `(u, b)`, and has a second moment. -/
structure Truth (Pr : Measure Ω) (T : ℕ → Ω → ℝ) (C : ℕ → Ω → EReal) (Φ : ℝ → ℝ) (u b : ℝ) : Prop where
  sample : Sample Pr T C (member Φ u b)
  second : Integrable (fun ω => ((T 0 ω - u) / b) ^ 2) Pr

section
variable (hΦ : Tame Φ) (hb : 0 < b) (h : Truth Pr T C Φ u b)
include h

/-- The sum of the squares of all ages stays bounded, over `n`. -/
lemma squares_held : ∀ᵐ ω ∂Pr, ∃ M : ℝ, ∀ᶠ n : ℕ in atTop, ∀ S ⊆ Finset.range n, ∑ k ∈ S, ((T k ω - u) / b) ^ 2 ≤ M * n := by
  have m : Measurable fun q : ℝ × EReal => ((q.1 - u) / b) ^ 2 := by fun_prop
  filter_upwards [mean_law h.sample m h.second] with ω hω
  refine ⟨∫ ω, ((T 0 ω - u) / b) ^ 2 ∂Pr + 1, ?_⟩
  filter_upwards [hω.eventually_lt_const (lt_add_one _), eventually_gt_atTop 0] with n a n0 S hS
  have n0' : (0:ℝ) < n := by exact_mod_cast n0
  rw [div_lt_iff₀ n0'] at a
  exact (Finset.sum_le_sum_of_subset_of_nonneg hS fun _ _ _ => sq_nonneg _).trans a.le

include hΦ hb

lemma scale_mono : StrictMono fun y : ℝ => (y - u) / b := fun x y hxy => div_lt_div_of_pos_right (by linarith) hb

/-- The failures outside of a long stretch of ages are few, and their squares add up to little. -/
lemma inner_all {pos : Position} (hr : Rule pos) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, ∀ ε > 0, Inner pos (member Φ u b) (fun y => (y - u) / b) (T · ω) (C · ω) ε := by
  have hs := h.sample
  -- the stretches
  have e1 : ∀ m : ℕ, ∃ a, member Φ u b a = 1 / ((m:ℝ) + 2) := fun m => by
    obtain ⟨x, hx⟩ := ((G_low hs).eventually_lt_const (show (0:ℝ) < 1 / ((m:ℝ) + 2) by positivity)).exists
    obtain ⟨y, hy⟩ := ((G_high hs).eventually_const_lt (show 1 / ((m:ℝ) + 2) < 1 by rw [div_lt_one (by positivity)]; linarith [(Nat.cast_nonneg m : (0:ℝ) ≤ m)])).exists
    exact mem_range_of_exists_le_of_exists_ge hs.cont ⟨x, hx.le⟩ ⟨y, hy.le⟩
  have e2 : ∀ m : ℕ, ∃ a, 0 < testShare Pr T C a ∧ overShare Pr T C a ≤ 1 / ((m:ℝ) + 1) := fun m => exists_end hs some (by positivity)
  choose a₁ h1 using e1
  choose a₂ h2 h3 using e2
  -- the failures outside of them
  set E : ℕ → Set (ℝ × EReal) := fun m => {q | (q.1 : EReal) ≤ q.2 ∧ ¬(a₁ m < q.1 ∧ q.1 ≤ a₂ m)} with hE
  have mE : ∀ m, MeasurableSet (E m) := fun m =>
    (measurableSet_le (measurable_coe_real_ereal.comp measurable_fst) measurable_snd).inter (measurable_fst (measurableSet_Ioc (a := a₁ m) (b := a₂ m))).compl
  set A : ℕ → Set Ω := fun m => {ω | (T 0 ω, C 0 ω) ∈ E m} with hA
  have nA : ∀ m, NullMeasurableSet (A m) Pr := fun m => (pair_meas hs).nullMeasurableSet_preimage (mE m)
  have small : ∀ m, Pr.real (A m) ≤ 2 * (1 / ((m:ℝ) + 1)) := fun m => by
    have sub : A m ⊆ {ω | T 0 ω ≤ a₁ m} ∪ {ω | a₂ m < T 0 ω ∧ (a₂ m : EReal) < C 0 ω} := fun ω k => by
      obtain ⟨k1, k2⟩ : (T 0 ω : EReal) ≤ C 0 ω ∧ ¬(a₁ m < T 0 ω ∧ T 0 ω ≤ a₂ m) := k
      by_cases q : a₁ m < T 0 ω
      · have : a₂ m < T 0 ω := not_le.1 fun r => k2 ⟨q, r⟩
        exact Or.inr ⟨this, (EReal.coe_lt_coe_iff.2 this).trans_le k1⟩
      · exact Or.inl (not_lt.1 q)
    have b1 : Pr.real {ω | T 0 ω ≤ a₁ m} ≤ 1 / ((m:ℝ) + 1) := by rw [hs.law, h1]; exact one_div_le_one_div_of_le (by positivity) (by linarith)
    have := (measureReal_mono (μ := Pr) sub (measure_ne_top _ _)).trans (measureReal_union_le _ _)
    have b2 := h3 m
    unfold overShare at b2; linarith
  have zero : Tendsto (fun m => Pr (A m)) atTop (𝓝 0) := by
    have r : Tendsto (fun m => Pr.real (A m)) atTop (𝓝 0) :=
      squeeze_zero (fun _ => measureReal_nonneg) small (by simpa using (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul 2)
    exact (ENNReal.tendsto_toReal_iff (fun m => measure_ne_top _ _) ENNReal.zero_ne_top).1 (by simpa [Measure.real] using r)
  have sq0 : Tendsto (fun m => ∫ ω in A m, ((T 0 ω - u) / b) ^ 2 ∂Pr) atTop (𝓝 0) := h.second.tendsto_setIntegral_nhds_zero zero
  -- the laws of large numbers
  have l1 : ∀ᵐ ω ∂Pr, ∀ m, ∀ ε > 0, ∀ᶠ n in atTop, ∀ x ≤ a₂ m, |pos (T · ω) (C · ω) n x - member Φ u b x| ≤ ε := ae_all_iff.2 fun m => position_uniform hr hs (h2 m)
  have l2 := ae_all_iff.2 fun m => share hs (mE m)
  have l3 : ∀ᵐ ω ∂Pr, ∀ m, Tendsto (fun n : ℕ => (∑ k ∈ Finset.range n, (E m).indicator (fun q => ((q.1 - u) / b) ^ 2) (T k ω, C k ω)) / n) atTop (𝓝 (∫ ω in A m, ((T 0 ω - u) / b) ^ 2 ∂Pr)) := ae_all_iff.2 fun m => by
    have me : Measurable ((E m).indicator fun q : ℝ × EReal => ((q.1 - u) / b) ^ 2) := (by fun_prop : Measurable fun q : ℝ × EReal => ((q.1 - u) / b) ^ 2).indicator (mE m)
    have e : (fun ω => (E m).indicator (fun q : ℝ × EReal => ((q.1 - u) / b) ^ 2) (T 0 ω, C 0 ω)) = (A m).indicator fun ω => ((T 0 ω - u) / b) ^ 2 := rfl
    have := mean_law hs me (by rw [e]; exact h.second.indicator₀ (nA m))
    rwa [e, integral_indicator₀ (nA m)] at this
  filter_upwards [l1, l2, l3] with ω w1 w2 w3 ε hε
  obtain ⟨m, m1, m2⟩ := ((((tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul 2).eventually_lt_const (show 2 * 0 < ε by simpa using hε)).and (sq0.eventually_lt_const hε)).exists
  refine ⟨a₁ m, a₂ m, by rw [h1]; positivity, G_lt_one hs (h2 m), w1 m, ?_⟩
  filter_upwards [(w2 m).eventually_lt_const ((small m).trans_lt m1), (w3 m).eventually_lt_const m2, eventually_gt_atTop 0] with n b1 b2 n0
  have n0' : (0:ℝ) < n := by exact_mod_cast n0
  rw [div_lt_iff₀ n0'] at b1 b2
  classical
  have e : outer (T · ω) (C · ω) n (a₁ m) (a₂ m) = (Finset.range n).filter fun k => (T k ω, C k ω) ∈ E m := by
    ext k; simp only [outer, allFails, Finset.mem_filter, and_assoc]; rfl
  constructor
  · rw [e]; refine le_trans (le_of_eq ?_) b1.le; congr!
  · rw [e, Finset.sum_filter]
    refine le_trans (le_of_eq (Finset.sum_congr rfl fun k _ => ?_)) b2.le
    simp only [Set.indicator_apply]

/-- Cases 1, 3 and 4. -/
theorem plot_told {pos : Position} (hr : Rule pos) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, Told29 Φ (points pos (T · ω) (C · ω)) (fun k => (T k ω - u) / b) fun n k => pos (T · ω) (C · ω) n (T k ω) := by
  classical
  have hs := h.sample
  obtain ⟨z, hz⟩ := fail_high hs some
  obtain ⟨l, r, l', r', o1, o2, o3, g0, g1, g2, g3⟩ := two_stretches (fail_cont hs) fail_mono (fail_low hs) hz le_rfl
  -- a unit can still be on test at `r'`
  have hr' : 0 < testShare Pr T C r' := by
    have lz : r' ≤ z := by by_contra k; exact absurd (fail_mono (Pr := Pr) (T := T) (C := C) (not_le.1 k).le) g3.not_ge
    have := fail_cell hs lz
    have m : Pr.real {ω | (r' < T 0 ω ∧ T 0 ω ≤ z) ∧ Fails (T · ω) (C · ω) 0} ≤ testShare Pr T C r' :=
      measureReal_mono (fun ω k => ⟨k.1.1.le, (EReal.coe_le_coe_iff.2 k.1.1.le).trans k.2⟩) (measure_ne_top _ _)
    linarith
  have G1 := G_lt_one hs hr'
  filter_upwards [inner_all hΦ hb h hr some, no_ties hs, squares_held h, counts hs l, counts hs r, counts hs l', counts hs r', position_uniform hr hs hr'] with ω w1 w2 w3 w4 w5 w6 w7 w8
  refine told_data hr hΦ hb w2 w1 w3 o2 o3 (g0.trans_le (fail_le_G hs l)) g1 g2 G1 (fun x hx => ?_) w8
  simp only [mem_insert_iff, mem_singleton_iff] at hx
  rcases hx with rfl | rfl | rfl | rfl
  · exact (w4 _ (self_mem_grid _)).1
  · exact (w5 _ (self_mem_grid _)).1
  · exact (w6 _ (self_mem_grid _)).1
  · exact (w7 _ (self_mem_grid _)).1

end

/-! ## Case 2 -/

/-- Samples that end at the failure `r n`, where `r n / n` stays above some number above 0. -/
theorem plot_told_type2 (hΦ : Tame Φ) (hb : 0 < b) (h : Truth Pr T (fun _ _ => ⊤) Φ u b) {pos : Position} (hr : Rule pos) {r : ℕ → ℕ} {ρ : ℝ} (hρ : 0 < ρ) (hrn : ∀ᶠ n : ℕ in atTop, ρ * n ≤ r n) {L : ℕ → Ω → ℝ}
    (hL : ∀ᵐ ω ∂Pr, ∀ᶠ n in atTop, EndsAt (T · ω) n (r n) (L n ω)) :
    ∀ᵐ ω ∂Pr, Told29 Φ (fun n => points pos (T · ω) (fun _ => (L n ω : EReal)) n) (fun k => (T k ω - u) / b) fun n k => pos (T · ω) (fun _ => (L n ω : EReal)) n (T k ω) := by
  classical
  have hs := h.sample
  have all : failShare Pr T (fun _ _ => ⊤) = member Φ u b := funext fun z => by rw [← hs.law]; simp [failShare, Fails]
  obtain ⟨z, hz⟩ : ∃ z, min ρ (1/2) ≤ member Φ u b z := by
    obtain ⟨z, hz⟩ := ((G_high hs).eventually_const_lt (show (1/2:ℝ) < 1 by norm_num)).exists
    exact ⟨z, (min_le_right _ _).trans hz.le⟩
  obtain ⟨l, s, l', s', o1, o2, o3, g0, g1, g2, g3⟩ := two_stretches hs.cont (G_mono hs) (G_low hs) (lt_min hρ (by norm_num)) hz
  have tests : ∀ a, member Φ u b a < 1 → 0 < testShare Pr T (fun _ _ => ⊤) a := fun a ha => by
    rw [test_prod hs]
    have : kept Pr (fun _ _ => (⊤ : EReal)) a = 1 := by simp [kept]
    rw [this]; linarith
  have G1 : member Φ u b s' < 1 := g3.trans_le ((min_le_right _ _).trans (by norm_num))
  filter_upwards [plot_told hΦ hb h hr (by rw [complete_sees]; exact one_pos), no_ties hs, squares_held h, counts hs l, counts hs s, counts hs l', counts hs s', position_uniform hr hs (tests s' G1), hL] with ω w1 w2 w3 w4 w5 w6 w7 w8 w9
  rw [all] at w4 w5 w6 w7
  have before : ∀ᶠ n in atTop, s' < L n ω := by
    filter_upwards [(w7 s' (self_mem_grid s')).1.eventually_lt_const (g3.trans_le (min_le_left _ _)), hrn, w9, eventually_gt_atTop 0] with n a1 a2 a3 n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    rw [div_lt_iff₀ n0'] at a1
    have lt : failed (T · ω) (fun _ => ⊤) n s' < r n := by exact_mod_cast a1.trans_le a2
    by_contra k
    refine absurd lt (not_lt.2 ?_)
    rw [← a3.2]
    refine Finset.card_le_card fun j hj => ?_
    simp only [Finset.mem_filter, Fails, le_top, true_and] at hj ⊢
    exact ⟨hj.1, hj.2.trans (not_lt.1 k)⟩
  -- the points are those of the complete sample up to the end
  have pts : ∀ n k, k ∈ points pos (T · ω) (fun _ => (L n ω : EReal)) n ↔ k ∈ points pos (T · ω) (fun _ => ⊤) n ∧ T k ω ≤ L n ω := fun n k => by
    simp only [points, allFails, Finset.mem_filter, Fails, EReal.coe_le_coe_iff, le_top, and_true]
    constructor
    · rintro ⟨⟨a, b⟩, c⟩; rw [hr.stopped (T · ω) n (L n ω) (T k ω) b] at c; exact ⟨⟨a, c⟩, b⟩
    · rintro ⟨⟨a, c⟩, b⟩; refine ⟨⟨a, b⟩, ?_⟩; rw [hr.stopped (T · ω) n (L n ω) (T k ω) b]; exact c
  have inside : ∀ᶠ n in atTop, ∀ k < n, Fails (T · ω) (fun _ => ⊤) k → T k ω ≤ s' → k ∈ points pos (T · ω) (fun _ => (L n ω : EReal)) n := by
    filter_upwards [all_points (G_mono hs) G1 w8, before] with n a a3 k hk f le
    exact (pts n k).2 ⟨a k hk f le, le.trans a3.le⟩
  refine told_of hb (fun n => points_sub pos _ _ n) ?_ w3 o2 g0 (half_pos (sub_pos.2 g1)) (half_pos (sub_pos.2 g2))
    (held_between (w4 l (self_mem_grid l)).1 (w5 s (self_mem_grid s)).1 g1 (inside.mono fun n a k hk f le => a k hk f (le.trans (o2.trans o3).le)))
    (held_between (w6 l' (self_mem_grid l')).1 (w7 s' (self_mem_grid s')).1 g2 inside)
  refine squeeze_zero (fun n => div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) n.cast_nonneg) (fun n => div_le_div_of_nonneg_right ?_ n.cast_nonneg) w1.1.star
  refine (Finset.sum_le_sum fun k hk => le_of_eq ?_).trans (Finset.sum_le_sum_of_subset_of_nonneg (fun k hk => ((pts n k).1 hk).1) fun _ _ _ => sq_nonneg _)
  simp only [hr.stopped (T · ω) n (L n ω) (T k ω) ((pts n k).1 hk).2]

/-! ## Theorem 29 -/

/-- What Theorem 29 says of a plot: the points `S n` at the ages `X`, with the positions `p n`. For either direction the place of the line goes to `u` and its spread to `b`, and the correlation goes to 1. -/
def LineGoes (Φ : ℝ → ℝ) (u b : ℝ) (S : ℕ → Finset ℕ) (X : ℕ → ℝ) (p : ℕ → ℕ → ℝ) : Prop :=
  (Tendsto (fun n => placeXY (S n) X fun k => placeOf Φ (p n k)) atTop (𝓝 u) ∧ Tendsto (fun n => spreadXY (S n) X fun k => placeOf Φ (p n k)) atTop (𝓝 b)) ∧
    (Tendsto (fun n => placeYX (S n) X fun k => placeOf Φ (p n k)) atTop (𝓝 u) ∧ Tendsto (fun n => spreadYX (S n) X fun k => placeOf Φ (p n k)) atTop (𝓝 b)) ∧
    Tendsto (fun n => corr (S n) X fun k => placeOf Φ (p n k)) atTop (𝓝 1)

/-- And through the origin: both spreads go to `b`. -/
def RayGoes (Φ : ℝ → ℝ) (b : ℝ) (S : ℕ → Finset ℕ) (X : ℕ → ℝ) (p : ℕ → ℕ → ℝ) : Prop :=
  Tendsto (fun n => (∑ k ∈ S n, X k ^ 2) / ∑ k ∈ S n, placeOf Φ (p n k) * X k) atTop (𝓝 b) ∧ Tendsto (fun n => (∑ k ∈ S n, placeOf Φ (p n k) * X k) / ∑ k ∈ S n, placeOf Φ (p n k) ^ 2) atTop (𝓝 b)

lemma told_line (hb : 0 < b) {S : ℕ → Finset ℕ} {X : ℕ → ℝ} {p : ℕ → ℕ → ℝ} (h : Told29 Φ S (fun k => (X k - u) / b) p) : LineGoes Φ u b S X p := by
  have := line_to_truth h.1 u hb
  have e : (fun k => u + b * ((X k - u) / b)) = X := funext fun k => by field_simp; ring
  rw [e] at this; exact this

lemma told_ray (low : ∀ z ≤ 0, Φ z = 0) (hb : 0 < b) {S : ℕ → Finset ℕ} {X : ℕ → ℝ} {p : ℕ → ℕ → ℝ} (h : Told29 Φ S (fun k => (X k - 0) / b) p) : RayGoes Φ b S X p := by
  obtain ⟨s, η, l, hη, hl, hS⟩ := h
  have l0 : 0 < l := by by_contra k; rw [low l (not_lt.1 k)] at hl; exact lt_irrefl _ hl
  have := ray_to_truth s.star s.held ⟨η, l, hη, l0, hS⟩ hb
  have e : ∀ k, b * ((X k - 0) / b) = X k := fun k => by field_simp; ring
  simp only [e] at this; exact this

/-- **Theorem 29** of other_measures.rst, cases 1, 3 and 4. The ages of `n` independent units come from the member `(u, b)`, and each is taken off at an age of its own if it still runs then, with a chance above 0 to see a failure. The positions are by Nelson-Aalen (`nelson_rule`),
Kaplan-Meier (`kaplan_rule`) or the mean order numbers (`order_rule`). With probability 1 the line goes to the truth for both directions, and the correlation goes to 1. -/
theorem plot_to_truth (hΦ : Tame Φ) (hb : 0 < b) (h : Truth Pr T C Φ u b) {pos : Position} (hr : Rule pos) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, LineGoes Φ u b (points pos (T · ω) (C · ω)) (T · ω) fun n k => pos (T · ω) (C · ω) n (T k ω) :=
  (plot_told hΦ hb h hr some).mono fun _ hω => told_line hb hω

/-- **Theorem 29** of other_measures.rst, case 2: samples that end at their failure `r n`, where `r n / n` stays above some number above 0. -/
theorem plot_to_truth_type2 (hΦ : Tame Φ) (hb : 0 < b) (h : Truth Pr T (fun _ _ => ⊤) Φ u b) {pos : Position} (hr : Rule pos) {r : ℕ → ℕ} {ρ : ℝ} (hρ : 0 < ρ) (hrn : ∀ᶠ n : ℕ in atTop, ρ * n ≤ r n) {L : ℕ → Ω → ℝ}
    (hL : ∀ᵐ ω ∂Pr, ∀ᶠ n in atTop, EndsAt (T · ω) n (r n) (L n ω)) :
    ∀ᵐ ω ∂Pr, LineGoes Φ u b (fun n => points pos (T · ω) (fun _ => (L n ω : EReal)) n) (T · ω) fun n k => pos (T · ω) (fun _ => (L n ω : EReal)) n (T k ω) :=
  (plot_told_type2 hΦ hb h hr hρ hrn hL).mono fun _ hω => told_line hb hω

/-- **Theorem 29** of other_measures.rst for the Exponential and the Rayleigh, whose line goes through the origin. -/
theorem plot_to_truth_ray (hΦ : Tame Φ) (low : ∀ z ≤ 0, Φ z = 0) (hb : 0 < b) (h : Truth Pr T C Φ 0 b) {pos : Position} (hr : Rule pos) (some : 0 < Pr.real {ω | Fails (T · ω) (C · ω) 0}) :
    ∀ᵐ ω ∂Pr, RayGoes Φ b (points pos (T · ω) (C · ω)) (T · ω) fun n k => pos (T · ω) (C · ω) n (T k ω) :=
  (plot_told hΦ hb h hr some).mono fun _ hω => told_ray low hb hω

/-- **Theorem 29** of other_measures.rst for them, case 2. -/
theorem plot_to_truth_ray_type2 (hΦ : Tame Φ) (low : ∀ z ≤ 0, Φ z = 0) (hb : 0 < b) (h : Truth Pr T (fun _ _ => ⊤) Φ 0 b) {pos : Position} (hr : Rule pos) {r : ℕ → ℕ} {ρ : ℝ} (hρ : 0 < ρ) (hrn : ∀ᶠ n : ℕ in atTop, ρ * n ≤ r n)
    {L : ℕ → Ω → ℝ} (hL : ∀ᵐ ω ∂Pr, ∀ᶠ n in atTop, EndsAt (T · ω) n (r n) (L n ω)) :
    ∀ᵐ ω ∂Pr, RayGoes Φ b (fun n => points pos (T · ω) (fun _ => (L n ω : EReal)) n) (T · ω) fun n k => pos (T · ω) (fun _ => (L n ω : EReal)) n (T k ω) :=
  (plot_told_type2 hΦ hb h hr hρ hrn hL).mono fun _ hω => told_ray low hb hω

end Surpyval.OtherMeasuresPlotTruth

#print axioms Surpyval.OtherMeasuresPlotTruth.position_uniform
#print axioms Surpyval.OtherMeasuresPlotTruth.plot_to_truth
#print axioms Surpyval.OtherMeasuresPlotTruth.plot_to_truth_type2
#print axioms Surpyval.OtherMeasuresPlotTruth.plot_to_truth_ray
#print axioms Surpyval.OtherMeasuresPlotTruth.plot_to_truth_ray_type2
