import SurpyvalProofs.MeasureWindowBendsKnown
import SurpyvalProofs.MeasureWindowNone

/-!
# Units seen through windows: that there is no best answer, for each of the laws

Theorem 36c, part 1, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`), for the Weibull, the Gumbel and the GumbelLEV, and with the shape
held. `MeasureWindowNone.lean` shows that every member in a rectangle `K` at a limit is above a limit, from bounds `A₁`, `A₂` and `B` of the second derivatives over `K`. Here
what is asked at the limit is written as on the page:

* `RisesAtTheFoot`, for a limit `(h₀, 0)` and `K` with `h` from `u₀` to `u₁` and `β` from 0 to `v₁`: the slope up, `S_β`, is enough for all of `K`; or `S` is convex over `K`, and
  the slope along the side is next to none of the slope up, `2 A₂ |S_h| < B S_β`. This last is not asked for where `B` is 0, nor at the corner, `h₀ = 0`, if `S` does not fall along
  the side there;
* `RisesAtTheSide`, the same for a limit `(0, β₀)`, with `h` and `β` changed about.

Outside `K` every member has a sum of squares of `f` or more, with an `f` above that of the limit. Then there is no best answer:

* `none_at_the_foot`, `none_at_the_side`, `gumbel_none_at_the_foot`, `gumbel_none_at_the_side`, `lev_none_at_the_foot`, `lev_none_at_the_side` are the page's sentence, for any bounds
  of the second derivatives, and `line_none_at_the_end` is that with the shape held, where one limit has `h = 0`, and `S_hh` alone counts;
* `package_none_from_the_foot`, `package_none_from_the_side`, `gumbel_none_from_the_foot`, `gumbel_none_from_the_side`, `lev_none_from_the_foot`, `lev_none_from_the_side` and
  `line_none_from_the_end` are the same with what the package works out: the bounds are its own, from the sides of `K`, the ages, the windows and the plotted chances alone
  (Theorems 36a and 36b: `PackageBends`), and outside `K` every member is in a rectangle that is settled for `f`.
-/

open Real Set

namespace Surpyval.MeasureWindowNoneLaws

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells MeasureWindowEdges MeasureWindowBends MeasureWindowBendsRules MeasureWindowBendsFit MeasureWindowBendsKnown
open MeasureWindowNone

set_option linter.unusedSectionVars false

/-! ## What is asked at the limit -/

/-- **From the limit `(h₀, 0)` `S` rises into `K`**, by the slopes at the limit and the bounds `A₁ ≤ S_hh`, `A₂ ≤ S_ββ` and `|S_hβ| ≤ B` over `K`, in one of two ways. `s` is how far
`K` goes along the side. -/
def RisesAtTheFoot (S : ℝ → ℝ → ℝ) (h₀ u₀ u₁ v₁ A₁ A₂ B : ℝ) : Prop :=
  (∃ s, (h₀ - u₀ ≤ s ∧ u₁ - h₀ ≤ s) ∧ B * s < slopeB S h₀ 0 + min A₂ 0 / 2 * v₁) ∨
    (0 < A₂ ∧ B ^ 2 ≤ A₁ * A₂ ∧ 0 < slopeB S h₀ 0 ∧ (B = 0 ∨ (h₀ = 0 ∧ 0 ≤ slopeH S h₀ 0) ∨ 2 * A₂ * |slopeH S h₀ 0| < B * slopeB S h₀ 0))

/-- **From the limit `(0, β₀)` `S` rises into `K`**, in the same two ways. -/
def RisesAtTheSide (S : ℝ → ℝ → ℝ) (β₀ v₀ v₁ u₁ A₁ A₂ B : ℝ) : Prop :=
  (∃ s, (β₀ - v₀ ≤ s ∧ v₁ - β₀ ≤ s) ∧ B * s < slopeH S 0 β₀ + min A₁ 0 / 2 * u₁) ∨
    (0 < A₁ ∧ B ^ 2 ≤ A₁ * A₂ ∧ 0 < slopeH S 0 β₀ ∧ (B = 0 ∨ (β₀ = 0 ∧ 0 ≤ slopeB S 0 β₀) ∨ 2 * A₁ * |slopeB S 0 β₀| < B * slopeH S 0 β₀))

/-- What the slope `g` along the side can take off on the way from `c` to `t`: at most its size for each unit, and nothing at a corner from which it goes up. (`v` is the slope up,
and `T` the bound of the second derivative that way.) -/
lemma taken_off {g c B T u v : ℝ} (hu : 0 ≤ u) (B0 : 0 ≤ B) (h : B = 0 ∨ (c = 0 ∧ 0 ≤ g) ∨ 2 * T * |g| < B * v) (pv : 0 < v) :
    ∃ m, (∀ t, u ≤ t → -(m * |t - c|) ≤ g * (t - c)) ∧ (B ≠ 0 → 2 * T * m < B * v) := by
  have own : ∀ t, -(|g| * |t - c|) ≤ g * (t - c) := fun t => by rw [← abs_mul]; exact neg_abs_le _
  rcases h with h | ⟨rfl, h⟩ | h
  · exact ⟨|g|, fun t _ => own t, fun k => absurd h k⟩
  · refine ⟨0, fun t ht => ?_, fun k => ?_⟩
    · rw [zero_mul, neg_zero, sub_zero]; exact mul_nonneg h (hu.trans ht)
    · rw [mul_zero]; exact mul_pos (lt_of_le_of_ne B0 (Ne.symm k)) pv
  · exact ⟨|g|, fun t _ => own t, fun _ => h⟩

/-! ## The Weibull -/

section Weibulls

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P u₀ u₁ v₀ v₁ A₁ A₂ B h₀ β₀ f : ℝ}

/-- **The package's bounds of the second derivatives over a rectangle**, worked out from its sides, the ages, the windows and the plotted chances alone (`package_bends`): `A₁` is at
most the lower end of its range for `S_hh`, `A₂` at most that for `S_ββ`, and its range for `S_hβ` lies from `-B` to `B`. -/
def PackageBends (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (A P u₀ u₁ v₀ v₁ A₁ A₂ B : ℝ) : Prop :=
  ∃ more : ι → Bool, ∃ E : ι → Known, ∃ f : ι → Five, (∀ i, E i = packageKnown A P u₀ u₁ v₀ v₁ (a i) (x i) (b i)) ∧
    (∀ i, f i = pointBounds A P u₀ u₁ v₀ v₁ (more i) (E i) (a i) (x i) (b i)) ∧
    (A₁ : EReal) ≤ (Bounds.sumOf w fun i => partHH (E i) (p i) (f i)).lo ∧ (A₂ : EReal) ≤ (Bounds.sumOf w fun i => partBB (E i) (p i) (f i)).lo ∧
    ((-B : ℝ) : EReal) ≤ (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).lo ∧ (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).hi ≤ (B : EReal)

lemma PackageBends.worked (hK : PackageBends w p a x b A P u₀ u₁ v₀ v₁ A₁ A₂ B) (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P)
    (hu : 0 ≤ u₀) (hv : 0 ≤ v₀) (hv' : v₀ ≤ v₁) : Worked w p a x b A P u₀ u₁ v₀ v₁ A₁ A₂ B := by
  obtain ⟨more, E, f, hE, hf, h1, h2, h3, h4⟩ := hK
  exact package_worked hs hA hP ha hx hu hv hv' more hE hf h1 h2 h3 h4

variable {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep}

/-- **Theorem 36c, part 1, as on the page, for the Weibull and a limit `(h₀, 0)`.** `K` is the rectangle with `h` from `u₀` to `u₁` and `β` from 0 to `v₁`, and `A₁`, `A₂` and `B` are any
bounds of the second derivatives over it. `S` rises from the limit into `K`, and each Weibull outside `K` has a sum of squares of `f` or more, with an `f` above that of the limit. Then
there is no best answer. -/
theorem none_at_the_foot (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (B0 : 0 ≤ B) (hu : 0 ≤ u₀) (hin : h₀ ∈ Icc u₀ u₁)
    (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B)
    (way : RisesAtTheFoot (squaresAt w p a x b A P) h₀ u₀ u₁ v₁ A₁ A₂ B) (hf : squaresAt w p a x b A P h₀ 0 < f)
    (far : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc 0 v₁) ∨ f ≤ squares w p a x b α β) : ¬∃ α β, IsLeast w p a x b α β := by
  obtain ⟨h', hh', low⟩ := isCompact_Icc.exists_isMinOn ⟨h₀, hin⟩
    (((plane_smooth hs hA hP ha).continuous.comp (by fun_prop : Continuous fun h : ℝ => (h, (0 : ℝ)))).continuousOn (s := Icc u₀ u₁))
  have low : ∀ h ∈ Icc u₀ u₁, squaresAt w p a x b A P h' 0 ≤ squaresAt w p a x b A P h 0 := fun h hh => low hh
  refine none_of_limit hs (sides_are_limits hs hA hP ha (hu.trans hh'.1) le_rfl (Or.inr rfl)) fun α β hα hβ => ?_
  change squaresAt w p a x b A P h' 0 < _
  rcases far α β hα hβ with k | k
  · rw [squares_by_height hs hA hP hα hβ]
    rcases way with ⟨s, hs', up⟩ | ⟨p₂, conv, up, left⟩
    · exact (low _ k.1).trans_lt (rises_from_the_foot hs hA hP ha B0 hb hin hs' up _ k.1 _ k.2 hβ)
    · obtain ⟨m, k1, k2⟩ := taken_off hu B0 left up
      rcases foot_by_convexity hs hA hP ha B0 p₂ conv hb hin up (fun h hh => k1 h hh.1) k2 _ k.1 _ k.2 hβ with c | c
      · exact (low _ k.1).trans_lt c
      · exact (low _ hin).trans_lt c
  · exact ((low _ hin).trans_lt hf).trans_le k

/-- **The same for a limit `(0, β₀)`**, where `K` has `h` from 0 to `u₁` and `β` from `v₀` to `v₁`. -/
theorem none_at_the_side (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (B0 : 0 ≤ B) (hv : 0 ≤ v₀) (hin : β₀ ∈ Icc v₀ v₁)
    (hb : ∀ h ∈ Icc 0 u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B)
    (way : RisesAtTheSide (squaresAt w p a x b A P) β₀ v₀ v₁ u₁ A₁ A₂ B) (hf : squaresAt w p a x b A P 0 β₀ < f)
    (far : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc 0 u₁ ∧ β ∈ Icc v₀ v₁) ∨ f ≤ squares w p a x b α β) : ¬∃ α β, IsLeast w p a x b α β := by
  obtain ⟨β', hβ', low⟩ := isCompact_Icc.exists_isMinOn ⟨β₀, hin⟩
    (((plane_smooth hs hA hP ha).continuous.comp (by fun_prop : Continuous fun β : ℝ => ((0 : ℝ), β))).continuousOn (s := Icc v₀ v₁))
  have low : ∀ β ∈ Icc v₀ v₁, squaresAt w p a x b A P 0 β' ≤ squaresAt w p a x b A P 0 β := fun β hβ => low hβ
  refine none_of_limit hs (sides_are_limits hs hA hP ha le_rfl (hv.trans hβ'.1) (Or.inl rfl)) fun α β hα hβ => ?_
  change squaresAt w p a x b A P 0 β' < _
  rcases far α β hα hβ with k | k
  · rw [squares_by_height hs hA hP hα hβ]
    have hh := height_pos hA hP hα hβ
    rcases way with ⟨s, hs', up⟩ | ⟨p₁, conv, up, left⟩
    · exact (low _ k.2).trans_lt (rises_from_the_side hs hA hP ha B0 hb hin hs' up _ k.2 _ k.1 hh)
    · obtain ⟨m, k1, k2⟩ := taken_off hv B0 left up
      rcases side_by_convexity hs hA hP ha B0 p₁ conv hb hin up (fun β hβ => k1 β hβ.1) k2 _ k.2 _ k.1 hh with c | c
      · exact (low _ k.2).trans_lt c
      · exact (low _ hin).trans_lt c
  · exact ((low _ hin).trans_lt hf).trans_le k

/-- **The same with the shape held** at `β` (1 for an Exponential, 2 for a Rayleigh). The limit is the power law, at `h = 0`, and `m` is any bound of `S_hh` over `h` from 0 to `t`. -/
theorem line_none_at_the_end {β m t : ℝ} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (hβ : 0 < β) (hb : ∀ h ∈ Icc 0 t, m ≤ bendHH (squaresAt w p a x b A P) h β)
    (up : 0 < slopeH (squaresAt w p a x b A P) 0 β) (way : 0 < m ∨ 0 < slopeH (squaresAt w p a x b A P) 0 β + m / 2 * t)
    (hf : off w p (MeasureWindowOne.powerAt a x b β) < f) (far : ∀ α, 0 < α → height A P α β ≤ t ∨ f ≤ squares w p a x b α β) :
    ¬∃ α, MeasureWindowOne.IsBest w p a x b β α :=
  MeasureWindowOne.line_none_of_limit hs hβ (Or.inl rfl) fun α hα => by
    have hh := height_pos hA hP hα hβ
    rcases far α hα with k | k
    · rw [squares_by_height hs hA hP hα hβ]
      refine MeasureWindowOne.rises_from_power hβ hb up.le ?_ hh k
      rcases way with h | h
      · have := mul_pos h (hh.trans_le k); linarith
      · linarith
    · exact hf.trans_le k

/-! With the package's numbers, over rectangles that it settles. -/

/-- **Theorem 36c, part 1, with the package's numbers, for the Weibull and a limit `(h₀, 0)`.** All windows start at `A` or later, and no age is after `P`. `S` rises from the
limit into `K`, the rectangle with `h` from `u₀` to `u₁` and `β` from 0 to `v₁`. Each Weibull is in `K` or in a rectangle that is settled for `f`, which is above the sum of
squares of the limit. Then there is no best answer. -/
theorem package_none_from_the_foot (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (B0 : 0 ≤ B) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁)
    (hv₁ : 0 < v₁) (hin : h₀ ∈ Icc u₀ u₁) (hK : PackageBends w p a x b A P u₀ u₁ 0 v₁ A₁ A₂ B) (way : RisesAtTheFoot (squaresAt w p a x b A P) h₀ u₀ u₁ v₁ A₁ A₂ B)
    (hf : squaresAt w p a x b A P h₀ 0 < f)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k))
    (cover : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc 0 v₁) ∨ Covered A P flat steep α β) : ¬∃ α β, IsLeast w p a x b α β := by
  exact none_at_the_foot hs hA hP ha B0 hu hin (bends_bounded hs hA hP ha hu hu₁ le_rfl hv₁ (hK.worked hs hA hP ha hx hu le_rfl hv₁.le)) way hf fun α β hα hβ =>
    (cover α β hα hβ).imp_right (covered_bound hs hA hP ha sides sides' settled settled' hα hβ)

/-- **The same for a limit `(0, β₀)`**, where `K` has `h` from 0 to `u₁` and `β` from `v₀` to `v₁`. -/
theorem package_none_from_the_side (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hx : ∀ i, x i ≤ P) (B0 : 0 ≤ B) (hv : 0 ≤ v₀) (hu₁ : 0 < u₁)
    (hv₁ : 0 < v₁) (hin : β₀ ∈ Icc v₀ v₁) (hK : PackageBends w p a x b A P 0 u₁ v₀ v₁ A₁ A₂ B) (way : RisesAtTheSide (squaresAt w p a x b A P) β₀ v₀ v₁ u₁ A₁ A₂ B)
    (hf : squaresAt w p a x b A P 0 β₀ < f)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k))
    (cover : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc 0 u₁ ∧ β ∈ Icc v₀ v₁) ∨ Covered A P flat steep α β) : ¬∃ α β, IsLeast w p a x b α β := by
  exact none_at_the_side hs hA hP ha B0 hv hin (bends_bounded hs hA hP ha le_rfl hu₁ hv hv₁ (hK.worked hs hA hP ha hx le_rfl hv (hin.1.trans hin.2))) way hf fun α β hα hβ =>
    (cover α β hα hβ).imp_right (covered_bound hs hA hP ha sides sides' settled settled' hα hβ)

/-- **And with the shape held** at `β`. The lowest law met is the power law, the limit with `h = 0`. Its slope up is above 0,
and the package's bound `m` of `S_hh` over `h` from 0 to `t` is above 0 too, or the slope is enough up to `t`. Every `h` beyond is in a piece settled for an `f` above the limit. Then
there is no best answer. -/
theorem line_none_from_the_end {β m t : ℝ} {κ : Type*} {piece : κ → MeasureWindowOne.Piece} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i)
    (hx : ∀ i, x i ≤ P) (hβ : 0 < β) (ht : 0 < t) (more : ι → Bool)
    (hm : (m : EReal) ≤ (Bounds.sumOf w fun i => partHH (packageKnown A P 0 t β β (a i) (x i) (b i)) (p i)
      (pointBounds A P 0 t β β (more i) (packageKnown A P 0 t β β (a i) (x i) (b i)) (a i) (x i) (b i))).lo)
    (up : 0 < slopeH (squaresAt w p a x b A P) 0 β) (way : 0 < m ∨ 0 < slopeH (squaresAt w p a x b A P) 0 β + m / 2 * t)
    (hf : off w p (MeasureWindowOne.powerAt a x b β) < f) (sides : ∀ k, 0 ≤ (piece k).h0) (settled : ∀ k, MeasureWindowOne.PieceSettled w p a x b A P β f (piece k))
    (cover : ∀ h, 0 < h → h ≤ t ∨ ∃ k, (piece k).Holds h) : ¬∃ α, MeasureWindowOne.IsBest w p a x b β α := by
  refine line_none_at_the_end hs hA hP hβ (line_package_bends hs hA hP ha hx hβ le_rfl ht more hm) up way hf fun α hα => ?_
  have hh := height_pos hA hP hα hβ
  refine (cover _ hh).imp_right fun ⟨k, hk⟩ => ?_
  rw [squares_by_height hs hA hP hα hβ]
  exact MeasureWindowOne.line_piece_bound hs hβ hA hP (sides k) (settled k) hh hk

end Weibulls

/-! ## The Gumbel and the GumbelLEV -/

section Gumbels

open MeasureWindowGumbel

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {m : ι → WithBot ℝ} {b : ι → WithTop ℝ} {D : WithBot ℝ} {Q u₀ u₁ v₀ v₁ A₁ A₂ B h₀ β₀ f : ℝ}
variable {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep}

/-- **Theorem 36c, part 1, as on the page, for the Gumbel and a limit `(h₀, 0)`.** `D` is the first start and `Q` the last age, and `S` the sum of squares over the plane of `h` and
`β = 1 / σ`, which is that of the Weibull at the exponentials of the ages. -/
theorem gumbel_none_at_the_foot (hs : Ages w p m x b) (hD : D < Q) (ha : ∀ i, D ≤ m i) (B0 : 0 ≤ B) (hu : 0 ≤ u₀) (hin : h₀ ∈ Icc u₀ u₁)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q))
    (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, A₁ ≤ bendHH S h β ∧ A₂ ≤ bendBB S h β ∧ |bendHB S h β| ≤ B) (way : RisesAtTheFoot S h₀ u₀ u₁ v₁ A₁ A₂ B) (hf : S h₀ 0 < f)
    (far : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc 0 v₁) ∨ f ≤ gumbelSquares w p m x b μ σ) : ¬∃ μ σ, Best (gumbelSquares w p m x b) μ σ := by
  subst eS
  rw [gumbel_exists]
  refine none_at_the_foot (weibull_points hs) (start_nonneg D) (start_lt hD) (fun i => start_le (ha i)) B0 hu hin hb way hf fun α β hα hβ => ?_
  have k := far (log α) (1 / β) (one_div_pos.mpr hβ)
  rwa [← height_is (one_div_pos.mpr hβ), exp_log hα, one_div_one_div, ← weibull_squares hα hβ] at k

/-- **The same for a limit `(0, β₀)`.** -/
theorem gumbel_none_at_the_side (hs : Ages w p m x b) (hD : D < Q) (ha : ∀ i, D ≤ m i) (B0 : 0 ≤ B) (hv : 0 ≤ v₀) (hin : β₀ ∈ Icc v₀ v₁)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q))
    (hb : ∀ h ∈ Icc 0 u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH S h β ∧ A₂ ≤ bendBB S h β ∧ |bendHB S h β| ≤ B) (way : RisesAtTheSide S β₀ v₀ v₁ u₁ A₁ A₂ B) (hf : S 0 β₀ < f)
    (far : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc 0 u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ f ≤ gumbelSquares w p m x b μ σ) : ¬∃ μ σ, Best (gumbelSquares w p m x b) μ σ := by
  subst eS
  rw [gumbel_exists]
  refine none_at_the_side (weibull_points hs) (start_nonneg D) (start_lt hD) (fun i => start_le (ha i)) B0 hv hin hb way hf fun α β hα hβ => ?_
  have k := far (log α) (1 / β) (one_div_pos.mpr hβ)
  rwa [← height_is (one_div_pos.mpr hβ), exp_log hα, one_div_one_div, ← weibull_squares hα hβ] at k

/-- **For the GumbelLEV** it is that at the points turned round: the ages `-x i`, the windows `[-b i, -m i)` and the plotted chances `1 - p i`, where the GumbelLEV `(μ, σ)` is the
Gumbel `(-μ, σ)`. `Q` is the last of these ages and `D` the first of these starts. -/
theorem lev_none_at_the_foot (hs : Ages w p m x b) (hD : D < Q) (ha : ∀ i, D ≤ turnEnd (b i)) (B0 : 0 ≤ B) (hu : 0 ≤ u₀) (hin : h₀ ∈ Icc u₀ u₁)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q))
    (hb : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc 0 v₁, A₁ ≤ bendHH S h β ∧ A₂ ≤ bendBB S h β ∧ |bendHB S h β| ≤ B) (way : RisesAtTheFoot S h₀ u₀ u₁ v₁ A₁ A₂ B) (hf : S h₀ 0 < f)
    (far : ∀ μ σ, 0 < σ → (gumbelHeight D Q (-μ) σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc 0 v₁) ∨ f ≤ levSquares w p m x b μ σ) : ¬∃ μ σ, Best (levSquares w p m x b) μ σ := by
  rw [lev_exists hs]
  refine gumbel_none_at_the_foot (turned_points hs) hD ha B0 hu hin eS hb way hf fun μ σ hσ => ?_
  have k := far (-μ) σ hσ
  rwa [neg_neg, lev_squares hs hσ, neg_neg] at k

/-- **The same for a limit `(0, β₀)`.** -/
theorem lev_none_at_the_side (hs : Ages w p m x b) (hD : D < Q) (ha : ∀ i, D ≤ turnEnd (b i)) (B0 : 0 ≤ B) (hv : 0 ≤ v₀) (hin : β₀ ∈ Icc v₀ v₁)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q))
    (hb : ∀ h ∈ Icc 0 u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH S h β ∧ A₂ ≤ bendBB S h β ∧ |bendHB S h β| ≤ B) (way : RisesAtTheSide S β₀ v₀ v₁ u₁ A₁ A₂ B) (hf : S 0 β₀ < f)
    (far : ∀ μ σ, 0 < σ → (gumbelHeight D Q (-μ) σ ∈ Icc 0 u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ f ≤ levSquares w p m x b μ σ) : ¬∃ μ σ, Best (levSquares w p m x b) μ σ := by
  rw [lev_exists hs]
  refine gumbel_none_at_the_side (turned_points hs) hD ha B0 hv hin eS hb way hf fun μ σ hσ => ?_
  have k := far (-μ) σ hσ
  rwa [neg_neg, lev_squares hs hσ, neg_neg] at k

/-! With the package's numbers, over rectangles that it settles. -/

/-- **Theorem 36c, part 1, with the package's numbers, for the Gumbel and a limit `(h₀, 0)`.** -/
theorem gumbel_none_from_the_foot (hs : Ages w p m x b) (hc : AllSettled w p m x b D Q f flat steep) (hx : ∀ i, x i ≤ Q) (B0 : 0 ≤ B) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁)
    (hv₁ : 0 < v₁) (hin : h₀ ∈ Icc u₀ u₁)
    (hK : PackageBends w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q) u₀ u₁ 0 v₁ A₁ A₂ B)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q))
    (way : RisesAtTheFoot S h₀ u₀ u₁ v₁ A₁ A₂ B) (hf : S h₀ 0 < f)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc 0 v₁) ∨ GumbelCovered D Q flat steep μ σ) : ¬∃ μ σ, Best (gumbelSquares w p m x b) μ σ := by
  subst eS
  rw [gumbel_exists]
  refine package_none_from_the_foot (weibull_points hs) (start_nonneg D) (start_lt hc.before) (fun i => start_le (hc.first i)) (fun i => exp_le_exp.mpr (hx i)) B0 hu hu₁ hv₁ hin hK
    way hf hc.sides hc.sides' hc.settled hc.settled' fun α β hα hβ => ?_
  have k := cover (log α) (1 / β) (one_div_pos.mpr hβ)
  rwa [← covered_is (one_div_pos.mpr hβ), ← height_is (one_div_pos.mpr hβ), exp_log hα, one_div_one_div] at k

/-- **The same for a limit `(0, β₀)`.** -/
theorem gumbel_none_from_the_side (hs : Ages w p m x b) (hc : AllSettled w p m x b D Q f flat steep) (hx : ∀ i, x i ≤ Q) (B0 : 0 ≤ B) (hv : 0 ≤ v₀) (hu₁ : 0 < u₁)
    (hv₁ : 0 < v₁) (hin : β₀ ∈ Icc v₀ v₁)
    (hK : PackageBends w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q) 0 u₁ v₀ v₁ A₁ A₂ B)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q))
    (way : RisesAtTheSide S β₀ v₀ v₁ u₁ A₁ A₂ B) (hf : S 0 β₀ < f)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc 0 u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ GumbelCovered D Q flat steep μ σ) : ¬∃ μ σ, Best (gumbelSquares w p m x b) μ σ := by
  subst eS
  rw [gumbel_exists]
  refine package_none_from_the_side (weibull_points hs) (start_nonneg D) (start_lt hc.before) (fun i => start_le (hc.first i)) (fun i => exp_le_exp.mpr (hx i)) B0 hv hu₁ hv₁ hin hK
    way hf hc.sides hc.sides' hc.settled hc.settled' fun α β hα hβ => ?_
  have k := cover (log α) (1 / β) (one_div_pos.mpr hβ)
  rwa [← covered_is (one_div_pos.mpr hβ), ← height_is (one_div_pos.mpr hβ), exp_log hα, one_div_one_div] at k

/-- **Theorem 36c, part 1, with the package's numbers, for the GumbelLEV and a limit `(h₀, 0)`**, at the points turned round. -/
theorem lev_none_from_the_foot (hs : Ages w p m x b)
    (hc : AllSettled w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (m i)) D Q f flat steep) (hx : ∀ i, -x i ≤ Q) (B0 : 0 ≤ B)
    (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv₁ : 0 < v₁) (hin : h₀ ∈ Icc u₀ u₁)
    (hK : PackageBends w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q) u₀ u₁ 0 v₁ A₁ A₂ B)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q))
    (way : RisesAtTheFoot S h₀ u₀ u₁ v₁ A₁ A₂ B) (hf : S h₀ 0 < f)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc 0 v₁) ∨ GumbelCovered D Q flat steep μ σ) : ¬∃ μ σ, Best (levSquares w p m x b) μ σ := by
  rw [lev_exists hs]
  exact gumbel_none_from_the_foot (turned_points hs) hc hx B0 hu hu₁ hv₁ hin hK eS way hf cover

/-- **The same for a limit `(0, β₀)`.** -/
theorem lev_none_from_the_side (hs : Ages w p m x b)
    (hc : AllSettled w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (m i)) D Q f flat steep) (hx : ∀ i, -x i ≤ Q) (B0 : 0 ≤ B)
    (hv : 0 ≤ v₀) (hu₁ : 0 < u₁) (hv₁ : 0 < v₁) (hin : β₀ ∈ Icc v₀ v₁)
    (hK : PackageBends w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q) 0 u₁ v₀ v₁ A₁ A₂ B)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q))
    (way : RisesAtTheSide S β₀ v₀ v₁ u₁ A₁ A₂ B) (hf : S 0 β₀ < f)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc 0 u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ GumbelCovered D Q flat steep μ σ) : ¬∃ μ σ, Best (levSquares w p m x b) μ σ := by
  rw [lev_exists hs]
  exact gumbel_none_from_the_side (turned_points hs) hc hx B0 hv hu₁ hv₁ hin hK eS way hf cover

end Gumbels

end Surpyval.MeasureWindowNoneLaws

#print axioms Surpyval.MeasureWindowNoneLaws.none_at_the_foot
#print axioms Surpyval.MeasureWindowNoneLaws.none_at_the_side
#print axioms Surpyval.MeasureWindowNoneLaws.line_none_at_the_end
#print axioms Surpyval.MeasureWindowNoneLaws.gumbel_none_at_the_foot
#print axioms Surpyval.MeasureWindowNoneLaws.gumbel_none_at_the_side
#print axioms Surpyval.MeasureWindowNoneLaws.lev_none_at_the_foot
#print axioms Surpyval.MeasureWindowNoneLaws.lev_none_at_the_side
#print axioms Surpyval.MeasureWindowNoneLaws.package_none_from_the_foot
#print axioms Surpyval.MeasureWindowNoneLaws.package_none_from_the_side
#print axioms Surpyval.MeasureWindowNoneLaws.line_none_from_the_end
#print axioms Surpyval.MeasureWindowNoneLaws.gumbel_none_from_the_foot
#print axioms Surpyval.MeasureWindowNoneLaws.gumbel_none_from_the_side
#print axioms Surpyval.MeasureWindowNoneLaws.lev_none_from_the_foot
#print axioms Surpyval.MeasureWindowNoneLaws.lev_none_from_the_side
