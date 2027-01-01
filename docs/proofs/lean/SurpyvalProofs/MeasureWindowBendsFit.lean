import SurpyvalProofs.MeasureWindowBendsRules

/-!
# Units seen through windows: the package's bounds of the second derivatives

Theorem 36b, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows"), for the two-parameter Weibull, and what it gives for Theorem 36. The rectangle
is that of the `h` from `u₀` to `u₁` and the `β` from `v₀` to `v₁`; `u₀` and `v₀` can be 0, and `u₁` and `v₁` are finite and above 0.

* `Known` are the numbers between which `ρ`, `σ` and the chance of a point lie over the rectangle. That they do (`Known.Holds`) is a hypothesis in this file: Theorem 36a gives
  such numbers, and `MeasureWindowBendsKnown.lean` puts them in.
* `pointBounds` are the ranges of the five slopes of a point's chance, as the package works them out (`_derivatives`), and `point_holds` says that they hold over the whole
  rectangle, its sides with `h = 0` and `β = 0` too.
* `Worked`: the numbers `A₁`, `A₂` and `B` are worked out as the package does it (`slopes`). **`bends_bounded`: then `S_hh ≥ A₁`, `S_ββ ≥ A₂` and `|S_hβ| ≤ B` over the whole
  rectangle.** This is the hypothesis `hb` of `parabola_bound`, `rises_to_the_side`, `rises_to_the_foot` and `best_by_cells_and_bends`.
* So with the package's numbers: `parabola_by_bends` and `settled_by_bends` (Theorem 36, part 2), `side_by_bends` and `foot_by_bends` (part 4), `best_by_bends` (parts 3 and 4).
* With the shape held (an Exponential, a Rayleigh) the side of shapes is one number: `line_bends`, `line_settled_by_bends`, `line_end_by_bends`. The Gumbel has the Weibull's
  theorems at the points of `exp y`: `gumbel_settled_by_bends`, `gumbel_best_by_bends`; and the GumbelLEV the Gumbel's at the points turned round: `lev_best_by_bends`.

All of it is about exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowBendsFit

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells MeasureWindowKappa MeasureWindowEdges MeasureWindowBends MeasureWindowBendsRules

set_option linter.unusedSectionVars false

/-! ## One point -/

/-- For one point and a rectangle of `(h, β)`: two numbers between which `ρ` lies, two for `σ` and two for the chance. -/
structure Known where
  r₀ : ℝ
  r₁ : ℝ
  s₀ : ℝ
  s₁ : ℝ
  f₀ : ℝ
  f₁ : ℝ

/-- The numbers are such: `ρ`, `σ` (if the window has an end) and the chance lie between them at every Weibull (`h, β > 0`) in the rectangle of the `h` from `u₀` to `u₁`
and the `β` from `v₀` to `v₁`, and `r₀` and `s₀` are not below 0. Theorem 36, part 1, and Theorem 36a give such numbers. -/
structure Known.Holds (E : Known) (A P u₀ u₁ v₀ v₁ a x : ℝ) (b : WithTop ℝ) : Prop where
  rho_low : 0 ≤ E.r₀
  rho : ∀ β ∈ Icc v₀ v₁, 0 < β → rho A P β a x ∈ Icc E.r₀ E.r₁
  sigma_low : 0 ≤ E.s₀
  sigma : ∀ c : ℝ, b = (c : WithTop ℝ) → ∀ β ∈ Icc v₀ v₁, 0 < β → MeasureWindowCorners.rho A P β a c ∈ Icc E.s₀ E.s₁
  chance : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, 0 < h → 0 < β → chanceAt A P h β a x b ∈ Icc E.f₀ E.f₁

section Point

variable (A P u₀ u₁ v₀ v₁ : ℝ)

/-- The range of `log (v / P) + s κ' (β s)` with `s = log (v / u)`: the slope of `log (ρ / σ)` is that for the age less that for the end. -/
noncomputable def shareSlope (u v : ℝ) : Bounds := (Bounds.of (log (v / P)) (log (v / P))).plus (sizeSlope v₀ v₁ (log (v / u)))

/-- **The ranges that the package gives the five slopes of a point's chance** over the rectangle: `withoutEnd`, or `expForm` of the difference of two `endPart`. For a point
with a start where the first start is 0 those by `ρ` itself as well, and of the two the narrower; the package leaves the second out where its numbers could be too large
for the computer (`more` is false). -/
noncomputable def pointBounds (more : Bool) (E : Known) (a x : ℝ) : WithTop ℝ → Five
  | ⊤ =>
    let first := withoutEnd u₀ u₁ E.r₀ E.r₁ (slopeBounds A P v₀ v₁ a x) (bendBounds A P v₀ v₁ a x)
    if A = 0 ∧ 0 < a ∧ more then first.both (withoutEndByRho u₀ u₁ E.r₀ E.r₁ (powBounds P v₀ v₁ 1 a x) (powBounds P v₀ v₁ 2 a x)) else first
  | (b : ℝ) =>
    let first := expForm (.of E.f₀ E.f₁) ((endPart u₀ u₁ E.r₀ E.r₁ (slopeBounds A P v₀ v₁ a x) (bendBounds A P v₀ v₁ a x)).less
      (endPart u₀ u₁ E.s₀ E.s₁ (slopeBounds A P v₀ v₁ a b) (bendBounds A P v₀ v₁ a b)))
    if A = 0 ∧ 0 < a ∧ more then first.both (expForm (.of E.f₀ E.f₁)
      ((endPartByRho u₀ u₁ E.r₀ E.r₁ (powBounds P v₀ v₁ 1 a x) (powBounds P v₀ v₁ 2 a x) (shareSlope P v₀ v₁ a x) (sizeBend v₀ v₁ (log (x / a)))).less
        (endPartByRho u₀ u₁ E.s₀ E.s₁ (powBounds P v₀ v₁ 1 a b) (powBounds P v₀ v₁ 2 a b) (shareSlope P v₀ v₁ a b) (sizeBend v₀ v₁ (log (b / a))))))
      else first

variable {A P u₀ u₁ v₀ v₁ a x h β : ℝ} {b : WithTop ℝ} {E : Known} {more : Bool}

/-- The slopes of the chance of a Weibull in the rectangle lie in the package's ranges. -/
lemma point_inside (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (hu : 0 ≤ u₀) (hv : 0 ≤ v₀)
    (hE : E.Holds A P u₀ u₁ v₀ v₁ a x b) (hh : h ∈ Icc u₀ u₁) (hβ : β ∈ Icc v₀ v₁) (h0 : 0 < h) (b0 : 0 < β) :
    (pointBounds A P u₀ u₁ v₀ v₁ more E a x b).Has (fun h β => chanceAt A P h β a x b) h β := by
  have r := hE.rho β hβ b0
  have one := slopeBounds_holds (v₁ := v₁) hA hP ha hx hv b0 hβ
  have two := bendBounds_holds (v₁ := v₁) hA hP ha hx hv b0 hβ
  induction b using WithTop.recTopCoe with
  | top =>
    have first : (withoutEnd u₀ u₁ E.r₀ E.r₁ (slopeBounds A P v₀ v₁ a x) (bendBounds A P v₀ v₁ a x)).Has (fun h β => chanceAt A P h β a x ⊤) h β := by
      obtain ⟨-, e1, e2, e3, e4, e5⟩ := slopes_without_an_end hA hP ha hx (fun _ _ => b0) h rfl rfl rfl
      rw [Five.Has, e1, e2, e3, e4, e5]
      exact withoutEnd_holds hu hh hE.rho_low r one two
    change (if _ then _ else _ : Five).Has _ h β
    split_ifs with c
    · obtain ⟨rfl, a0, -⟩ := c
      refine first.both ?_
      obtain ⟨e1, e2, e3, e4, e5⟩ := slopes_by_rho_itself hP a0 hx h β rfl rfl rfl
      rw [e1, e2, e3, e4, e5]
      exact withoutEndByRho_holds hu hh hE.rho_low r (powBounds_holds 1 hβ) (powBounds_holds 2 hβ)
    · exact first
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    have s := hE.sigma b rfl β hβ b0
    have F := Bounds.has_iff.mpr (hE.chance h hh β hβ h0 b0)
    have first : (expForm (.of E.f₀ E.f₁) ((endPart u₀ u₁ E.r₀ E.r₁ (slopeBounds A P v₀ v₁ a x) (bendBounds A P v₀ v₁ a x)).less
        (endPart u₀ u₁ E.s₀ E.s₁ (slopeBounds A P v₀ v₁ a b) (bendBounds A P v₀ v₁ a b)))).Has (fun h β => chanceAt A P h β a x (b : ℝ)) h β := by
      obtain ⟨-, e1, e2, e3, e4, e5⟩ := slopes_with_an_end hA hP ha hx hb (fun _ _ => b0) h rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl rfl
      rw [Five.Has, e1, e2, e3, e4, e5]
      exact expForm_holds F ((endPart_holds hu hh hE.rho_low r one two).less (endPart_holds hu hh hE.sigma_low s
        (slopeBounds_holds (v₁ := v₁) hA hP ha (hx.trans hb) hv b0 hβ) (bendBounds_holds (v₁ := v₁) hA hP ha (hx.trans hb) hv b0 hβ)))
    change (if _ then _ else _ : Five).Has _ h β
    split_ifs with c
    · obtain ⟨rfl, a0, -⟩ := c
      refine first.both ?_
      have x0 := a0.trans hx
      have n0 := x0.trans hb
      have s1 := (log_pos ((one_lt_div a0).mpr hx)).le
      have s2 := (log_pos ((one_lt_div a0).mpr (hx.trans hb))).le
      obtain ⟨-, e1, e2, e3, e4, e5⟩ := slopes_by_rho_itself_with_an_end hP a0 hx hb h β rfl rfl rfl rfl rfl rfl
        (l₁ := (log (x / P) + log (x / a) * kappa1 (β * log (x / a))) - (log (b / P) + log (b / a) * kappa1 (β * log (b / a))))
        (by rw [log_div x0.ne' hP.ne', log_div n0.ne' hP.ne', log_div x0.ne' n0.ne']; ring) rfl rfl rfl
        (Lb := (kappa1 (h * rho 0 P β a x) * (h * rhoBy 1 P a x β) + (log (x / P) + log (x / a) * kappa1 (β * log (x / a)))) -
          (kappa1 (h * rho 0 P β a b) * (h * rhoBy 1 P a b β) + (log (b / P) + log (b / a) * kappa1 (β * log (b / a))))) (by ring) rfl rfl
        (Lbb := (kappa2 (h * rho 0 P β a x) * (h * rhoBy 1 P a x β) ^ 2 + kappa1 (h * rho 0 P β a x) * (h * rhoBy 2 P a x β) +
          log (x / a) ^ 2 * kappa2 (β * log (x / a))) - (kappa2 (h * rho 0 P β a b) * (h * rhoBy 1 P a b β) ^ 2 +
          kappa1 (h * rho 0 P β a b) * (h * rhoBy 2 P a b β) + log (b / a) ^ 2 * kappa2 (β * log (b / a)))) (by ring)
      rw [e1, e2, e3, e4, e5]
      exact expForm_holds F ((endPartByRho_holds hu hh hE.rho_low r (powBounds_holds 1 hβ) (powBounds_holds 2 hβ) ((of_self _).plus (sizeSlope_holds hv hβ s1))
        (sizeBend_holds hv hβ s1)).less (endPartByRho_holds hu hh hE.sigma_low s (powBounds_holds 1 hβ) (powBounds_holds 2 hβ)
        ((of_self _).plus (sizeSlope_holds hv hβ s2)) (sizeBend_holds hv hβ s2)))
    · exact first

end Point

/-! ## Up to the sides where `h` or `β` is 0 -/

section Closure

variable {u₀ u₁ v₀ v₁ : ℝ}

/-- What holds for a continuous function at the `h, β > 0` of a rectangle holds at all of it. -/
lemma to_the_sides {G : ℝ → ℝ → ℝ} (hG : Continuous fun z : ℝ × ℝ => G z.1 z.2) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁) {r : Bounds}
    (k : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, 0 < h → 0 < β → r.Has (G h β)) : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, r.Has (G h β) := fun h hh β hβ => by
  have c : Continuous fun t : ℝ => G (h + t * (u₁ - h)) (β + t * (v₁ - β)) :=
    hG.comp (by fun_prop : Continuous fun t : ℝ => ((h + t * (u₁ - h), β + t * (v₁ - β)) : ℝ × ℝ))
  have cl : IsClosed {t : ℝ | r.Has (G (h + t * (u₁ - h)) (β + t * (v₁ - β)))} := r.has_closed.preimage c
  have sub : Ioc (0 : ℝ) 1 ⊆ {t : ℝ | r.Has (G (h + t * (u₁ - h)) (β + t * (v₁ - β)))} := fun t ht => by
    have go : ∀ {y y₀ y₁ : ℝ}, 0 ≤ y₀ → 0 < y₁ → y ∈ Icc y₀ y₁ → y + t * (y₁ - y) ∈ Icc y₀ y₁ ∧ 0 < y + t * (y₁ - y) := fun {y y₀ y₁} h0 h1 hy => by
      have k1 := mul_nonneg ht.1.le (sub_nonneg.mpr hy.2)
      have k2 := mul_nonneg (sub_nonneg.mpr ht.2) (sub_nonneg.mpr hy.2)
      have k3 := mul_nonneg (sub_nonneg.mpr ht.2) (h0.trans hy.1)
      have k4 := mul_pos ht.1 h1
      exact ⟨⟨by linarith [hy.1], by linarith⟩, by linarith⟩
    obtain ⟨a1, a2⟩ := go hu hu₁ hh
    obtain ⟨b1, b2⟩ := go hv hv₁ hβ
    exact k _ a1 _ b1 a2 b2
  have m : (0 : ℝ) ∈ closure (Ioc (0 : ℝ) 1) := by rw [closure_Ioc zero_ne_one]; exact left_mem_Icc.mpr zero_le_one
  have := cl.closure_subset_iff.mpr sub m
  simpa using this

/-- The five slopes of a smooth function are continuous. -/
lemma slopes_continuous {F : ℝ → ℝ → ℝ} (hF : ContDiff ℝ 2 fun z : ℝ × ℝ => F z.1 z.2) : (Continuous fun z : ℝ × ℝ => slopeH F z.1 z.2) ∧
    (Continuous fun z : ℝ × ℝ => slopeB F z.1 z.2) ∧ (Continuous fun z : ℝ × ℝ => bendHH F z.1 z.2) ∧ (Continuous fun z : ℝ × ℝ => bendHB F z.1 z.2) ∧
    Continuous fun z : ℝ × ℝ => bendBB F z.1 z.2 := by
  have hF' := hF.contDiffOn (s := univ)
  have c1 : Continuous (fderiv ℝ fun z : ℝ × ℝ => F z.1 z.2) := hF.continuous_fderiv two_ne_zero
  have c2 : Continuous (fderiv ℝ (fderiv ℝ fun z : ℝ × ℝ => F z.1 z.2)) := (hF.fderiv_right (m := 1) (by norm_num)).continuous_fderiv one_ne_zero
  have s := fun z : ℝ × ℝ => slopes_are isOpen_univ hF' (mem_univ z)
  have t := fun z : ℝ × ℝ => bends_are isOpen_univ hF' (mem_univ z)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp only [fun z => (s z).1]; exact c1.clm_apply continuous_const
  · simp only [fun z => (s z).2]; exact c1.clm_apply continuous_const
  · simp only [fun z => (t z).1]; exact (c2.clm_apply continuous_const).clm_apply continuous_const
  · simp only [fun z => (t z).2.1]; exact (c2.clm_apply continuous_const).clm_apply continuous_const
  · simp only [fun z => (t z).2.2]; exact (c2.clm_apply continuous_const).clm_apply continuous_const

variable {A P a x : ℝ} {b : WithTop ℝ} {E : Known} {more : Bool}

/-- **Theorem 36b, part 3, for one point.** Over the whole rectangle, its sides with `h = 0` and `β = 0` too, the chance lies between `f₀` and `f₁`, and its five slopes in
the package's ranges. -/
theorem point_holds (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁)
    (hE : E.Holds A P u₀ u₁ v₀ v₁ a x b) : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, chanceAt A P h β a x b ∈ Icc E.f₀ E.f₁ ∧
      (pointBounds A P u₀ u₁ v₀ v₁ more E a x b).Has (fun h β => chanceAt A P h β a x b) h β := fun h hh β hβ => by
  have sm := chance_plane hA hP ha hx hb
  obtain ⟨c1, c2, c3, c4, c5⟩ := slopes_continuous (F := fun h β => chanceAt A P h β a x b) sm
  have k := fun h hh β hβ h0 b0 => point_inside (more := more) hA hP ha hx hb hu hv hE (h := h) (β := β) hh hβ h0 b0
  exact ⟨Bounds.has_iff.mp (to_the_sides sm.continuous hu hu₁ hv hv₁ (fun h hh β hβ h0 b0 => Bounds.has_iff.mpr (hE.chance h hh β hβ h0 b0)) h hh β hβ),
    to_the_sides c1 hu hu₁ hv hv₁ (fun h hh β hβ h0 b0 => (k h hh β hβ h0 b0).1) h hh β hβ,
    to_the_sides c2 hu hu₁ hv hv₁ (fun h hh β hβ h0 b0 => (k h hh β hβ h0 b0).2.1) h hh β hβ,
    to_the_sides c3 hu hu₁ hv hv₁ (fun h hh β hβ h0 b0 => (k h hh β hβ h0 b0).2.2.1) h hh β hβ,
    to_the_sides c4 hu hu₁ hv hv₁ (fun h hh β hβ h0 b0 => (k h hh β hβ h0 b0).2.2.2.1) h hh β hβ,
    to_the_sides c5 hu hu₁ hv hv₁ (fun h hh β hβ h0 b0 => (k h hh β hβ h0 b0).2.2.2.2) h hh β hβ⟩

end Closure

/-! ## The sum of squares -/

section Sum

variable {ι : Type*} [Fintype ι]

/-- The range of `F_h ^ 2 + (F - p) F_hh`, from those of the chance and its slopes. -/
noncomputable def partHH (E : Known) (p : ℝ) (f : Five) : Bounds := f.h.square.plus ((Bounds.of (E.f₀ - p) (E.f₁ - p)).times f.hh)
/-- The range of `F_h F_β + (F - p) F_hβ`. -/
noncomputable def partHB (E : Known) (p : ℝ) (f : Five) : Bounds := (f.h.times f.b).plus ((Bounds.of (E.f₀ - p) (E.f₁ - p)).times f.hb)
/-- The range of `F_β ^ 2 + (F - p) F_ββ`. -/
noncomputable def partBB (E : Known) (p : ℝ) (f : Five) : Bounds := f.b.square.plus ((Bounds.of (E.f₀ - p) (E.f₁ - p)).times f.bb)

variable {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P u₀ u₁ v₀ v₁ A₁ A₂ B f : ℝ}

/-- **`A₁`, `A₂` and `B` are worked out as the package does it** over the rectangle of the `h` from `u₀` to `u₁` and the `β` from `v₀` to `v₁`: from numbers `E i` between
which `ρ`, `σ` and the chance of each point lie, by `pointBounds` and the ranges of the sums. `A₁` and `A₂` are (at most) the lower ends of the ranges of `S_hh` and `S_ββ`,
and `-B` and `B` are (at least as far out as) the two ends of that of `S_hβ`. -/
def Worked (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (A P u₀ u₁ v₀ v₁ A₁ A₂ B : ℝ) : Prop :=
  ∃ (more : ι → Bool) (E : ι → Known), (∀ i, (E i).Holds A P u₀ u₁ v₀ v₁ (a i) (x i) (b i)) ∧
    let f := fun i => pointBounds A P u₀ u₁ v₀ v₁ (more i) (E i) (a i) (x i) (b i)
    (A₁ : EReal) ≤ (Bounds.sumOf w fun i => partHH (E i) (p i) (f i)).lo ∧ (A₂ : EReal) ≤ (Bounds.sumOf w fun i => partBB (E i) (p i) (f i)).lo ∧
      ((-B : ℝ) : EReal) ≤ (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).lo ∧ (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).hi ≤ (B : EReal)

/-- The second derivatives of `S` lie in the ranges of the sums, over the whole rectangle. -/
theorem sums_hold (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁)
    (more : ι → Bool) {E : ι → Known} (hE : ∀ i, (E i).Holds A P u₀ u₁ v₀ v₁ (a i) (x i) (b i)) {h β : ℝ} (hh : h ∈ Icc u₀ u₁) (hβ : β ∈ Icc v₀ v₁) :
    let f := fun i => pointBounds A P u₀ u₁ v₀ v₁ (more i) (E i) (a i) (x i) (b i)
    (Bounds.sumOf w fun i => partHH (E i) (p i) (f i)).Has (bendHH (squaresAt w p a x b A P) h β) ∧
      (Bounds.sumOf w fun i => partHB (E i) (p i) (f i)).Has (bendHB (squaresAt w p a x b A P) h β) ∧
      (Bounds.sumOf w fun i => partBB (E i) (p i) (f i)).Has (bendBB (squaresAt w p a x b A P) h β) := by
  intro f
  have k := fun i => point_holds (more := more i) hA hP (ha i) (hs.after i) (hs.before i) hu hu₁ hv hv₁ (hE i) h hh β hβ
  have o : ∀ i, (Bounds.of ((E i).f₀ - p i) ((E i).f₁ - p i)).Has (chanceAt A P h β (a i) (x i) (b i) - p i) := fun i =>
    Bounds.has_iff.mpr ⟨sub_le_sub_right (k i).1.1 _, sub_le_sub_right (k i).1.2 _⟩
  obtain ⟨-, -, e3, e4, e5⟩ := squares_slopes hs hA hP ha (F := fun i h β => chanceAt A P h β (a i) (x i) (b i)) (fun _ => rfl) h β
  rw [e3, e4, e5]
  exact ⟨Bounds.Has.sumOf (fun i => (hs.weight i).le) fun i => (k i).2.1.square.plus ((o i).times (k i).2.2.2.1),
    Bounds.Has.sumOf (fun i => (hs.weight i).le) fun i => ((k i).2.1.times (k i).2.2.1).plus ((o i).times (k i).2.2.2.2.1),
    Bounds.Has.sumOf (fun i => (hs.weight i).le) fun i => (k i).2.2.1.square.plus ((o i).times (k i).2.2.2.2.2)⟩

/-- **Theorem 36b, part 3.** The numbers that the package works out bound the second derivatives of `S` over the whole rectangle: `S_hh ≥ A₁`, `S_ββ ≥ A₂` and `|S_hβ| ≤ B`, at
its sides with `h = 0` and `β = 0` too. -/
theorem bends_bounded (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁)
    (hW : Worked w p a x b A P u₀ u₁ v₀ v₁ A₁ A₂ B) : ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧
      A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧ |bendHB (squaresAt w p a x b A P) h β| ≤ B := fun h hh β hβ => by
  obtain ⟨more, E, hE, k1, k2, k3, k4⟩ := hW
  obtain ⟨l1, l2, l3⟩ := sums_hold hs hA hP ha hu hu₁ hv hv₁ more hE hh hβ
  exact ⟨EReal.coe_le_coe_iff.mp (k1.trans l1.1), EReal.coe_le_coe_iff.mp (k2.trans l3.1),
    abs_le.mpr ⟨EReal.coe_le_coe_iff.mp (k3.trans l2.1), EReal.coe_le_coe_iff.mp (l2.2.trans k4)⟩⟩

end Sum

/-! ## Theorem 36 with the package's numbers -/

section Used

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P u₀ u₁ v₀ v₁ h₀ β₀ A₁ A₂ B f r : ℝ}
variable (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i)
include hs hA hP ha

/-- **Theorem 36, part 2, with the package's numbers**: from the middle of a rectangle with finite sides, which can begin at 0, and half its sides. -/
theorem parabola_by_bends (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁) (hW : Worked w p a x b A P u₀ u₁ v₀ v₁ A₁ A₂ B) {h β : ℝ} (hh : 0 < h) (hβ : 0 < β)
    (hin : h ∈ Icc u₀ u₁ ∧ β ∈ Icc v₀ v₁) :
    boxFloor (squaresAt w p a x b A P ((u₀ + u₁) / 2) ((v₀ + v₁) / 2)) (slopeH (squaresAt w p a x b A P) ((u₀ + u₁) / 2) ((v₀ + v₁) / 2))
      (slopeB (squaresAt w p a x b A P) ((u₀ + u₁) / 2) ((v₀ + v₁) / 2)) A₁ A₂ B ((u₁ - u₀) / 2) ((v₁ - v₀) / 2) ≤ squaresAt w p a x b A P h β := by
  have k := bends_bounded hs hA hP ha hu hu₁ hv hv₁ hW
  have hu' := hin.1.1.trans hin.1.2
  have hv' := hin.2.1.trans hin.2.2
  have up : ∀ {y z : ℝ}, (y : WithTop ℝ) ≤ (z : WithTop ℝ) → y ≤ z := fun h => WithTop.coe_le_coe.mp h
  refine parabola_bound (R := ⟨u₀, u₁, v₀, v₁⟩) hs hA hP ⟨by linarith, by linarith⟩ ⟨⟨by change u₀ ≤ _; linarith, WithTop.coe_le_coe.mpr (by linarith)⟩,
    by change v₀ ≤ _; linarith, WithTop.coe_le_coe.mpr (by linarith)⟩ (fun h β hR => ?_) (fun h β _ _ hR => k h ⟨hR.1.1, up hR.1.2⟩ β ⟨hR.2.1, up hR.2.2⟩) hh hβ
    ⟨⟨hin.1.1, WithTop.coe_le_coe.mpr hin.1.2⟩, hin.2.1, WithTop.coe_le_coe.mpr hin.2.2⟩
  have e1 : u₀ ≤ h := hR.1.1
  have e2 := up hR.1.2
  have e3 : v₀ ≤ β := hR.2.1
  have e4 := up hR.2.2
  exact ⟨abs_le.mpr ⟨by linarith, by linarith⟩, abs_le.mpr ⟨by linarith, by linarith⟩⟩

/-- **A rectangle is settled by the package's numbers** (`Settled`, which Theorem 36, part 3, asks of each rectangle of the cover): nothing is taken as known of the second
derivatives. -/
theorem settled_by_bends (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hu' : u₀ ≤ u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁) (hv' : v₀ ≤ v₁) (hW : Worked w p a x b A P u₀ u₁ v₀ v₁ A₁ A₂ B)
    (hf : f ≤ boxFloor (squaresAt w p a x b A P ((u₀ + u₁) / 2) ((v₀ + v₁) / 2)) (slopeH (squaresAt w p a x b A P) ((u₀ + u₁) / 2) ((v₀ + v₁) / 2))
      (slopeB (squaresAt w p a x b A P) ((u₀ + u₁) / 2) ((v₀ + v₁) / 2)) A₁ A₂ B ((u₁ - u₀) / 2) ((v₁ - v₀) / 2)) : Settled w p a x b A P f ⟨u₀, u₁, v₀, v₁⟩ := by
  have k := bends_bounded hs hA hP ha hu hu₁ hv hv₁ hW
  have up : ∀ {y z : ℝ}, (y : WithTop ℝ) ≤ (z : WithTop ℝ) → y ≤ z := fun h => WithTop.coe_le_coe.mp h
  refine .parabola ⟨by linarith, by linarith⟩ ⟨⟨by change u₀ ≤ _; linarith, WithTop.coe_le_coe.mpr (by linarith)⟩, by change v₀ ≤ _; linarith,
    WithTop.coe_le_coe.mpr (by linarith)⟩ (fun h β hR => ?_) (fun h β _ _ hR => k h ⟨hR.1.1, up hR.1.2⟩ β ⟨hR.2.1, up hR.2.2⟩) hf
  have e1 : u₀ ≤ h := hR.1.1
  have e2 := up hR.1.2
  have e3 : v₀ ≤ β := hR.2.1
  have e4 := up hR.2.2
  exact ⟨abs_le.mpr ⟨by linarith, by linarith⟩, abs_le.mpr ⟨by linarith, by linarith⟩⟩

/-- **Theorem 36, part 4, with the package's numbers**: below every limit with `h = 0`. `r` is what `β` can win back, in one of the ways of `WinsBack`; the page's is
`(|S_β| + B h₀) ^ 2 / (2 A₂)`. -/
theorem side_by_bends (hv : 0 ≤ v₀) (hu₁ : 0 < u₁) (hv₁ : 0 < v₁) (hW : Worked w p a x b A P 0 u₁ v₀ v₁ A₁ A₂ B) (hin : h₀ ∈ Icc 0 u₁ ∧ β₀ ∈ Icc v₀ v₁)
    (hr : WinsBack β₀ v₁ (slopeB (squaresAt w p a x b A P) h₀ β₀) A₂ B h₀ r)
    (rise : 0 < 1 / 2 * A₁ * h₀ ^ 2 - |slopeH (squaresAt w p a x b A P) h₀ β₀| * h₀ - r) :
    ∀ β ∈ Icc v₀ v₁, squaresAt w p a x b A P h₀ β₀ < squaresAt w p a x b A P 0 β :=
  rise_by_h hs hA hP ha hv (bends_bounded hs hA hP ha le_rfl hu₁ hv hv₁ hW) hin hr rise

/-- **The same with `h` and `β` changed about**: below every limit with `β = 0`. -/
theorem foot_by_bends (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv₁ : 0 < v₁) (hW : Worked w p a x b A P u₀ u₁ 0 v₁ A₁ A₂ B) (hin : h₀ ∈ Icc u₀ u₁ ∧ β₀ ∈ Icc 0 v₁)
    (hr : WinsBack h₀ u₁ (slopeH (squaresAt w p a x b A P) h₀ β₀) A₁ B β₀ r)
    (rise : 0 < 1 / 2 * A₂ * β₀ ^ 2 - |slopeB (squaresAt w p a x b A P) h₀ β₀| * β₀ - r) :
    ∀ h ∈ Icc u₀ u₁, squaresAt w p a x b A P h₀ β₀ < squaresAt w p a x b A P h 0 :=
  rise_by_shape hs hA hP ha hu (bends_bounded hs hA hP ha hu hu₁ le_rfl hv₁ hW) hin hr rise

/-- Both: no point of the rectangle with a 0 is as low as the member, if each side that begins at 0 has the numbers for it. -/
theorem below_the_limits (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁) (hin : h₀ ∈ Icc u₀ u₁ ∧ β₀ ∈ Icc v₀ v₁)
    (hW : Worked w p a x b A P u₀ u₁ v₀ v₁ A₁ A₂ B)
    (side : 0 < u₀ ∨ ∃ r, WinsBack β₀ v₁ (slopeB (squaresAt w p a x b A P) h₀ β₀) A₂ B h₀ r ∧
      0 < 1 / 2 * A₁ * h₀ ^ 2 - |slopeH (squaresAt w p a x b A P) h₀ β₀| * h₀ - r)
    (foot : 0 < v₀ ∨ ∃ r, WinsBack h₀ u₁ (slopeH (squaresAt w p a x b A P) h₀ β₀) A₁ B β₀ r ∧
      0 < 1 / 2 * A₂ * β₀ ^ 2 - |slopeB (squaresAt w p a x b A P) h₀ β₀| * β₀ - r) :
    ∀ h ∈ Icc u₀ u₁, ∀ β ∈ Icc v₀ v₁, h = 0 ∨ β = 0 → squaresAt w p a x b A P h₀ β₀ ≤ squaresAt w p a x b A P h β := fun h hh β hβ h0 => by
  rcases h0 with rfl | rfl
  · obtain rfl : u₀ = 0 := le_antisymm hh.1 hu
    obtain ⟨r, hr, k⟩ := side.resolve_left (lt_irrefl _)
    exact (side_by_bends hs hA hP ha hv hu₁ hv₁ hW hin hr k β hβ).le
  · obtain rfl : v₀ = 0 := le_antisymm hβ.1 hv
    obtain ⟨r, hr, k⟩ := foot.resolve_left (lt_irrefl _)
    exact (foot_by_bends hs hA hP ha hu hu₁ hv₁ hW hin hr k h hh).le

/-- **Theorem 36, parts 3 and 4, with the package's numbers**: the rectangles are settled for `f` (by ranges, or by `settled_by_bends`) and cover every Weibull outside `K`, a
member `(h₀, β₀)` of `K` has an `S` of at most `f`, and where `K` begins at 0 the numbers worked out over `K` show the member to be below the limits there. Then there is a
best answer, and one is in `K`. -/
theorem best_by_bends {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} (hu : 0 ≤ u₀) (hv : 0 ≤ v₀) (hh₀ : 0 < h₀) (hβ₀ : 0 < β₀)
    (hin : h₀ ∈ Icc u₀ u₁ ∧ β₀ ∈ Icc v₀ v₁) (hf : squaresAt w p a x b A P h₀ β₀ ≤ f) (hW : Worked w p a x b A P u₀ u₁ v₀ v₁ A₁ A₂ B)
    (side : 0 < u₀ ∨ ∃ r, WinsBack β₀ v₁ (slopeB (squaresAt w p a x b A P) h₀ β₀) A₂ B h₀ r ∧
      0 < 1 / 2 * A₁ * h₀ ^ 2 - |slopeH (squaresAt w p a x b A P) h₀ β₀| * h₀ - r)
    (foot : 0 < v₀ ∨ ∃ r, WinsBack h₀ u₁ (slopeH (squaresAt w p a x b A P) h₀ β₀) A₁ B β₀ r ∧
      0 < 1 / 2 * A₂ * β₀ ^ 2 - |slopeB (squaresAt w p a x b A P) h₀ β₀| * β₀ - r)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k))
    (cover : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc v₀ v₁) ∨ Covered A P flat steep α β) :
    ∃ α β, (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc v₀ v₁) ∧ IsLeast w p a x b α β :=
  best_by_cells_to_limits hs hA hP ha hu hv hh₀ hβ₀ hin hf
    (below_the_limits hs hA hP ha hu (hh₀.trans_le hin.1.2) hv (hβ₀.trans_le hin.2.2) hin hW side foot) sides sides' settled settled' cover

end Used

/-! ## With the shape held -/

section Line

open MeasureWindowOne

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P u₀ u₁ h₀ β m f : ℝ}

/-- With the shape held at `β` the side of shapes is the one number `β`, and only `S_hh` counts: `m` is (at most) the lower end of its range. -/
def LineWorked (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (A P β u₀ u₁ m : ℝ) : Prop :=
  ∃ (more : ι → Bool) (E : ι → Known), (∀ i, (E i).Holds A P u₀ u₁ β β (a i) (x i) (b i)) ∧
    (m : EReal) ≤ (Bounds.sumOf w fun i => partHH (E i) (p i) (pointBounds A P u₀ u₁ β β (more i) (E i) (a i) (x i) (b i))).lo

variable (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (hβ : 0 < β)
include hs hA hP ha hβ

/-- **Theorem 36b, part 3, with the shape held**: `S_hh ≥ m` for the `h` from `u₀` to `u₁`, 0 too. -/
theorem line_bends (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hW : LineWorked w p a x b A P β u₀ u₁ m) : ∀ h ∈ Icc u₀ u₁, m ≤ bendHH (squaresAt w p a x b A P) h β := fun h hh => by
  obtain ⟨more, E, hE, k⟩ := hW
  exact EReal.coe_le_coe_iff.mp (k.trans (sums_hold hs hA hP ha hu hu₁ hβ.le hβ more hE hh ⟨le_rfl, le_rfl⟩).1.1)

/-- An interval of `h` is settled by the package's numbers. -/
theorem line_settled_by_bends (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hu' : u₀ ≤ u₁) (hW : LineWorked w p a x b A P β u₀ u₁ m)
    (hf : f ≤ pieceFloor (squaresAt w p a x b A P ((u₀ + u₁) / 2) β) (slopeH (squaresAt w p a x b A P) ((u₀ + u₁) / 2) β) m ((u₁ - u₀) / 2)) :
    PieceSettled w p a x b A P β f ⟨u₀, u₁⟩ := by
  have k := line_bends hs hA hP ha hβ hu hu₁ hW
  refine .parabola ⟨by change u₀ ≤ _; linarith, WithTop.coe_le_coe.mpr (by linarith)⟩ (fun h hI => ?_) (fun h hI => k h ⟨hI.1, WithTop.coe_le_coe.mp hI.2⟩) hf
  have e1 : u₀ ≤ h := hI.1
  have e2 := WithTop.coe_le_coe.mp hI.2
  exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- **Theorem 36, part 4, with the shape held and the package's number**: the member is below the power law, the one limit with `h = 0`. -/
theorem line_end_by_bends (hh₀ : 0 < h₀) (hu₁ : h₀ ≤ u₁) (hW : LineWorked w p a x b A P β 0 u₁ m)
    (rise : 0 < 1 / 2 * m * h₀ ^ 2 - |slopeH (squaresAt w p a x b A P) h₀ β| * h₀) : squaresAt w p a x b A P h₀ β < off w p (powerAt a x b β) :=
  rises_from_the_end hβ hh₀.le (fun h hh => line_bends hs hA hP ha hβ le_rfl (hh₀.trans_le hu₁) hW h ⟨hh.1, hh.2.trans hu₁⟩) rise

end Line

/-! ## The Gumbel and the GumbelLEV -/

section Gumbels

open MeasureWindowGumbel

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {m : ι → WithBot ℝ} {b : ι → WithTop ℝ} {D : WithBot ℝ} {Q u₀ u₁ v₀ v₁ μ₀ σ₀ A₁ A₂ B f : ℝ}

/-- At the Gumbel's points, those of the Weibull of `exp y`, the logs in the ranges are differences of the ages themselves: `log (v / P)` is `v - P`, and `log (v / u)` is
`v - u`. -/
lemma logs_are_differences (u v : ℝ) : log (exp v / exp u) = v - u := by rw [← exp_sub, log_exp]

/-- **A rectangle is settled by the package's numbers, for the Gumbel**: the Weibull's theorem at the Weibull's points. -/
theorem gumbel_settled_by_bends (hs : Ages w p m x b) (hD : D < Q) (first : ∀ i, D ≤ m i) (hu : 0 ≤ u₀) (hu₁ : 0 < u₁) (hu' : u₀ ≤ u₁) (hv : 0 ≤ v₀) (hv₁ : 0 < v₁)
    (hv' : v₀ ≤ v₁) (hW : Worked w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q) u₀ u₁ v₀ v₁ A₁ A₂ B)
    (hf : let S := squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q)
      f ≤ boxFloor (S ((u₀ + u₁) / 2) ((v₀ + v₁) / 2)) (slopeH S ((u₀ + u₁) / 2) ((v₀ + v₁) / 2)) (slopeB S ((u₀ + u₁) / 2) ((v₀ + v₁) / 2)) A₁ A₂ B ((u₁ - u₀) / 2)
        ((v₁ - v₀) / 2)) :
    Settled w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q) f ⟨u₀, u₁, v₀, v₁⟩ :=
  settled_by_bends (weibull_points hs) (start_nonneg D) (start_lt hD) (fun i => start_le (first i)) hu hu₁ hu' hv hv₁ hv' hW hf

/-- **A best Gumbel, with the package's numbers**: `best_by_bends` for the Gumbel. (For a GumbelLEV `gumbel_settled_by_bends` is used at the points turned round,
`turned_points`.) -/
theorem gumbel_best_by_bends {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} (hs : Ages w p m x b) (hc : AllSettled w p m x b D Q f flat steep) (hu : 0 ≤ u₀)
    (hv : 0 ≤ v₀) (hσ₀ : 0 < σ₀) (hin : gumbelHeight D Q μ₀ σ₀ ∈ Icc u₀ u₁ ∧ 1 / σ₀ ∈ Icc v₀ v₁) (hf : gumbelSquares w p m x b μ₀ σ₀ ≤ f)
    (hW : Worked w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q) u₀ u₁ v₀ v₁ A₁ A₂ B)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q)) {h₀ β₀ : ℝ}
    (eh : h₀ = gumbelHeight D Q μ₀ σ₀) (eβ : β₀ = 1 / σ₀)
    (side : 0 < u₀ ∨ ∃ r, WinsBack β₀ v₁ (slopeB S h₀ β₀) A₂ B h₀ r ∧ 0 < 1 / 2 * A₁ * h₀ ^ 2 - |slopeH S h₀ β₀| * h₀ - r)
    (foot : 0 < v₀ ∨ ∃ r, WinsBack h₀ u₁ (slopeH S h₀ β₀) A₁ B β₀ r ∧ 0 < 1 / 2 * A₂ * β₀ ^ 2 - |slopeB S h₀ β₀| * β₀ - r)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ GumbelCovered D Q flat steep μ σ) :
    ∃ μ σ, (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∧ Best (gumbelSquares w p m x b) μ σ := by
  subst eS eh eβ
  have hA := start_nonneg D
  have hP := start_lt hc.before
  have pσ := one_div_pos.mpr hσ₀
  have h0 : 0 < gumbelHeight D Q μ₀ σ₀ := by rw [← height_is hσ₀]; exact height_pos hA hP (exp_pos μ₀) pσ
  have same : gumbelSquares w p m x b μ₀ σ₀ =
      squaresAt w p (fun i => start (m i)) (fun i => exp (x i)) (fun i => finish (b i)) (start D) (exp Q) (gumbelHeight D Q μ₀ σ₀) (1 / σ₀) := by
    rw [gumbel_squares hσ₀, squares_by_height (weibull_points hs) hA hP (exp_pos μ₀) pσ, height_is hσ₀]
  refine gumbel_best_by_cells_to_limits hs hc hu hv hσ₀ hin hf ?_ cover
  rw [same]
  exact below_the_limits (weibull_points hs) hA hP (fun i => start_le (hc.first i)) hu (h0.trans_le hin.1.2) hv (pσ.trans_le hin.2.2) hin hW side foot

/-- **A best GumbelLEV, with the package's numbers**: that of the Gumbel at the points turned round, the ages `-x i`, the windows `[-b i, -m i)` and the plotted chances
`1 - p i`, where the GumbelLEV `(μ, σ)` is the Gumbel `(-μ, σ)`. -/
theorem lev_best_by_bends {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} (hs : Ages w p m x b)
    (hc : AllSettled w (fun i => 1 - p i) (fun i => turnEnd (b i)) (fun i => -x i) (fun i => turnStart (m i)) D Q f flat steep) (hu : 0 ≤ u₀) (hv : 0 ≤ v₀) (hσ₀ : 0 < σ₀)
    (hin : gumbelHeight D Q (-μ₀) σ₀ ∈ Icc u₀ u₁ ∧ 1 / σ₀ ∈ Icc v₀ v₁) (hf : levSquares w p m x b μ₀ σ₀ ≤ f)
    (hW : Worked w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q) u₀ u₁ v₀ v₁ A₁ A₂ B)
    {S : ℝ → ℝ → ℝ} (eS : S = squaresAt w (fun i => 1 - p i) (fun i => start (turnEnd (b i))) (fun i => exp (-x i)) (fun i => finish (turnStart (m i))) (start D) (exp Q))
    {h₀ β₀ : ℝ} (eh : h₀ = gumbelHeight D Q (-μ₀) σ₀) (eβ : β₀ = 1 / σ₀)
    (side : 0 < u₀ ∨ ∃ r, WinsBack β₀ v₁ (slopeB S h₀ β₀) A₂ B h₀ r ∧ 0 < 1 / 2 * A₁ * h₀ ^ 2 - |slopeH S h₀ β₀| * h₀ - r)
    (foot : 0 < v₀ ∨ ∃ r, WinsBack h₀ u₁ (slopeH S h₀ β₀) A₁ B β₀ r ∧ 0 < 1 / 2 * A₂ * β₀ ^ 2 - |slopeB S h₀ β₀| * β₀ - r)
    (cover : ∀ μ σ, 0 < σ → (gumbelHeight D Q μ σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∨ GumbelCovered D Q flat steep μ σ) :
    ∃ μ σ, (gumbelHeight D Q (-μ) σ ∈ Icc u₀ u₁ ∧ 1 / σ ∈ Icc v₀ v₁) ∧ Best (levSquares w p m x b) μ σ := by
  rw [lev_squares hs hσ₀] at hf
  obtain ⟨μ, σ, k, h⟩ := gumbel_best_by_bends (turned_points hs) hc hu hv hσ₀ hin hf hW eS eh eβ side foot cover
  exact ⟨-μ, σ, by rwa [neg_neg], (lev_least hs).mpr (by rwa [neg_neg])⟩

end Gumbels

end Surpyval.MeasureWindowBendsFit

#print axioms Surpyval.MeasureWindowBendsFit.point_holds
#print axioms Surpyval.MeasureWindowBendsFit.bends_bounded
#print axioms Surpyval.MeasureWindowBendsFit.settled_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.best_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.line_settled_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.line_end_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.parabola_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.side_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.foot_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.line_bends
#print axioms Surpyval.MeasureWindowBendsFit.gumbel_settled_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.gumbel_best_by_bends
#print axioms Surpyval.MeasureWindowBendsFit.lev_best_by_bends
