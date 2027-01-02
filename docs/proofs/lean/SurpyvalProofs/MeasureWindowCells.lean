import SurpyvalProofs.MeasureWindowCorners
import SurpyvalProofs.MeasureSquaresCells

/-!
# The proof by computation that a fit to units seen through windows is the best

Theorem 36, parts 2 and 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows"), for the two-parameter Weibull. The points and the measure are
those of `MeasureWindowSquares.lean`, and the coordinates `(h, β)` and the rectangles those of `MeasureWindowCorners.lean`.

* `floor_below` (part 2): any function of two numbers that is twice continuously differentiable is at least the number `boxFloor` over a rectangle on which its second
  derivatives are bounded. `parabola_bound` is this for the sum of squares, which `squares_smooth` shows to be such a function.
* `Settled` and `SteepSettled` are the rectangles that a search has done with, by part 1 or by part 2. `fit_by_cells` (part 3): if every Weibull is in one of the
  rectangles and each is settled for the number `f`, no Weibull has a sum of squares below `f`. `covers` shows that the package's cover leaves none out.
* `fit_within`: a fit within `ε` of `f` is within `ε` of every other Weibull. `best_by_cells` and `none_by_cells`: that there is a best answer, and that there is none,
  where a part around the lowest law is left out of the cover.
* `limits_too`: where the rectangles cover all Weibulls, `f` is not above the sum of squares of any limit law.

**Taken as known:** that the numbers `A₁`, `A₂` and `B` bound the second derivatives over a rectangle (the package works them out factor by factor), and in
`none_by_cells` that the sum of squares is above that of the limit in the part left out. All of it is about exact numbers. A bound on the rounding is not proven.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowCells

open MeasureWindowSquares MeasureWindowCorners

set_option linter.unusedSectionVars false

/-! ## A parabola below a function of two numbers -/

/-- The slope of `S` by its first number. -/
noncomputable def slopeH (S : ℝ → ℝ → ℝ) (h β : ℝ) : ℝ := deriv (fun t => S t β) h
/-- The slope of `S` by its second number. -/
noncomputable def slopeB (S : ℝ → ℝ → ℝ) (h β : ℝ) : ℝ := deriv (fun t => S h t) β
/-- The second derivative by the first number twice. -/
noncomputable def bendHH (S : ℝ → ℝ → ℝ) (h β : ℝ) : ℝ := deriv (fun t => slopeH S t β) h
/-- The mixed second derivative. -/
noncomputable def bendHB (S : ℝ → ℝ → ℝ) (h β : ℝ) : ℝ := deriv (fun t => slopeH S h t) β
/-- The second derivative by the second number twice. -/
noncomputable def bendBB (S : ℝ → ℝ → ℝ) (h β : ℝ) : ℝ := deriv (fun t => slopeB S h t) β

/-- The bound of Theorem 36, part 2, from the value `s` and the slopes `g₁` and `g₂` at one point, bounds of the second derivatives and the half sides `d₁` and `d₂`:
`s - |g₁| d₁ - |g₂| d₂ - A₁⁻ d₁ ^ 2 / 2 - A₂⁻ d₂ ^ 2 / 2 - (B - √(A₁⁺ A₂⁺))⁺ d₁ d₂`. -/
noncomputable def boxFloor (s g₁ g₂ A₁ A₂ B d₁ d₂ : ℝ) : ℝ :=
  s - |g₁| * d₁ - |g₂| * d₂ - 1 / 2 * max (-A₁) 0 * d₁ ^ 2 - 1 / 2 * max (-A₂) 0 * d₂ ^ 2 - max (B - √(max A₁ 0 * max A₂ 0)) 0 * d₁ * d₂

section General

variable {S : ℝ → ℝ → ℝ} {U : Set (ℝ × ℝ)}

lemma floor_low {B : ℝ} (hB : 0 ≤ B) (s g₁ g₂ A₁ A₂ : ℝ) {d₁ d₂ e₁ e₂ : ℝ} (h1 : |e₁| ≤ d₁) (h2 : |e₂| ≤ d₂) :
    boxFloor s g₁ g₂ A₁ A₂ B d₁ d₂ ≤ s + (g₁ * e₁ + g₂ * e₂) + 1 / 2 * (A₁ * e₁ ^ 2 + A₂ * e₂ ^ 2 - 2 * B * |e₁ * e₂|) := by
  have neg : ∀ A : ℝ, max (-A) 0 = -min A 0 := fun A => by rcases le_total A 0 with h | h <;> simp [h]
  have e : ∀ C : ℝ, |C| = B → boxFloor s g₁ g₂ A₁ A₂ B d₁ d₂ = MeasureSquares.boxBound s g₁ g₂ A₁ C A₂ d₁ d₂ := fun C hC => by
    rw [boxFloor, MeasureSquares.boxBound, hC, neg, neg]; ring
  rcases le_total 0 (e₁ * e₂) with h | h
  · rw [e (-B) (by rw [abs_neg, abs_of_nonneg hB])]
    refine (MeasureSquares.box_low s g₁ g₂ A₁ (-B) A₂ h1 h2).trans (le_of_eq ?_)
    rw [abs_of_nonneg h]; ring
  · rw [e B (abs_of_nonneg hB)]
    refine (MeasureSquares.box_low s g₁ g₂ A₁ B A₂ h1 h2).trans (le_of_eq ?_)
    rw [abs_of_nonpos h]; ring

/-- A function on a stretch whose second derivative is at least `m` lies above a parabola. -/
lemma line_low {g g1 g2 : ℝ → ℝ} {m : ℝ} (d1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt g (g1 t) t) (d2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt g1 (g2 t) t)
    (hm : ∀ t ∈ Icc (0 : ℝ) 1, m ≤ g2 t) : g 0 + g1 0 + m / 2 ≤ g 1 := by
  set G : ℝ → ℝ := fun t => g t - g1 0 * t - m / 2 * t ^ 2 with hG
  have e1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt G (g1 t - g1 0 - m * t) t := fun t ht => by
    have k := ((d1 t ht).sub ((hasDerivAt_id t).const_mul (g1 0))).sub (((hasDerivAt_id t).pow 2).const_mul (m / 2))
    refine k.congr_deriv ?_
    simp; ring
  have e2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => g1 t - g1 0 - m * t) (g2 t - m) t := fun t ht => by
    have k := ((d2 t ht).sub_const (g1 0)).sub ((hasDerivAt_id t).const_mul m)
    refine k.congr_deriv ?_
    simp
  have cv : ConvexOn ℝ (Icc (0 : ℝ) 1) G := by
    refine convexOn_of_hasDerivWithinAt2_nonneg (convex_Icc 0 1) (fun t ht => (e1 t ht).continuousAt.continuousWithinAt) (f' := fun t => g1 t - g1 0 - m * t)
      (f'' := fun t => g2 t - m) (fun t ht => (e1 t (interior_subset ht)).hasDerivWithinAt) (fun t ht => (e2 t (interior_subset ht)).hasDerivWithinAt) fun t ht => ?_
    linarith [hm t (interior_subset ht)]
  have k := cv.le_slope_of_hasDerivAt (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) one_pos (e1 0 (left_mem_Icc.mpr zero_le_one))
  simp only [hG, slope_def_field] at k
  norm_num at k
  linarith

/-- The derivatives by one number and by the other, as derivatives of the function of pairs. -/
lemma slopes_are (hU : IsOpen U) (hS : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => S z.1 z.2) U) {z : ℝ × ℝ} (hz : z ∈ U) :
    slopeH S z.1 z.2 = fderiv ℝ (fun z : ℝ × ℝ => S z.1 z.2) z (1, 0) ∧ slopeB S z.1 z.2 = fderiv ℝ (fun z : ℝ × ℝ => S z.1 z.2) z (0, 1) := by
  have d := ((hS.contDiffAt (hU.mem_nhds hz)).differentiableAt two_ne_zero).hasFDerivAt
  have l1 : HasDerivAt (fun t : ℝ => (t, z.2)) ((1 : ℝ), (0 : ℝ)) z.1 := (hasDerivAt_id _).prodMk (hasDerivAt_const _ _)
  have l2 : HasDerivAt (fun t : ℝ => (z.1, t)) ((0 : ℝ), (1 : ℝ)) z.2 := (hasDerivAt_const _ _).prodMk (hasDerivAt_id _)
  exact ⟨(HasFDerivAt.comp_hasDerivAt (x := z.1) (f := fun t : ℝ => (t, z.2)) (l := fun z : ℝ × ℝ => S z.1 z.2) d l1).deriv,
    (HasFDerivAt.comp_hasDerivAt (x := z.2) (f := fun t : ℝ => (z.1, t)) (l := fun z : ℝ × ℝ => S z.1 z.2) d l2).deriv⟩

lemma bends_are (hU : IsOpen U) (hS : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => S z.1 z.2) U) {z : ℝ × ℝ} (hz : z ∈ U) :
    bendHH S z.1 z.2 = fderiv ℝ (fderiv ℝ fun z : ℝ × ℝ => S z.1 z.2) z (1, 0) (1, 0) ∧
      bendHB S z.1 z.2 = fderiv ℝ (fderiv ℝ fun z : ℝ × ℝ => S z.1 z.2) z (0, 1) (1, 0) ∧
      bendBB S z.1 z.2 = fderiv ℝ (fderiv ℝ fun z : ℝ × ℝ => S z.1 z.2) z (0, 1) (0, 1) := by
  have d : HasFDerivAt (fderiv ℝ fun z : ℝ × ℝ => S z.1 z.2) (fderiv ℝ (fderiv ℝ fun z : ℝ × ℝ => S z.1 z.2) z) z :=
    (((hS.contDiffAt (hU.mem_nhds hz)).fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero).hasFDerivAt
  have l1 : HasDerivAt (fun t : ℝ => (t, z.2)) ((1 : ℝ), (0 : ℝ)) z.1 := (hasDerivAt_id _).prodMk (hasDerivAt_const _ _)
  have l2 : HasDerivAt (fun t : ℝ => (z.1, t)) ((0 : ℝ), (1 : ℝ)) z.2 := (hasDerivAt_const _ _).prodMk (hasDerivAt_id _)
  have n1 : ∀ᶠ t in 𝓝 z.1, (t, z.2) ∈ U := l1.continuousAt.eventually (hU.mem_nhds hz)
  have n2 : ∀ᶠ t in 𝓝 z.2, (z.1, t) ∈ U := l2.continuousAt.eventually (hU.mem_nhds hz)
  have c1 := HasFDerivAt.comp_hasDerivAt (x := z.1) (f := fun t : ℝ => (t, z.2)) (l := fderiv ℝ fun z : ℝ × ℝ => S z.1 z.2) d l1
  have c2 := HasFDerivAt.comp_hasDerivAt (x := z.2) (f := fun t : ℝ => (z.1, t)) (l := fderiv ℝ fun z : ℝ × ℝ => S z.1 z.2) d l2
  refine ⟨?_, ?_, ?_⟩
  · have e : (fun t => slopeH S t z.2) =ᶠ[𝓝 z.1] fun t => fderiv ℝ (fun z : ℝ × ℝ => S z.1 z.2) (t, z.2) (1, 0) := n1.mono fun t ht => (slopes_are hU hS ht).1
    rw [bendHH, e.deriv_eq]
    exact (c1.clm_apply (hasDerivAt_const _ _)).deriv.trans (by simp)
  · have e : (fun t => slopeH S z.1 t) =ᶠ[𝓝 z.2] fun t => fderiv ℝ (fun z : ℝ × ℝ => S z.1 z.2) (z.1, t) (1, 0) := n2.mono fun t ht => (slopes_are hU hS ht).1
    rw [bendHB, e.deriv_eq]
    exact (c2.clm_apply (hasDerivAt_const _ _)).deriv.trans (by simp)
  · have e : (fun t => slopeB S z.1 t) =ᶠ[𝓝 z.2] fun t => fderiv ℝ (fun z : ℝ × ℝ => S z.1 z.2) (z.1, t) (0, 1) := n2.mono fun t ht => (slopes_are hU hS ht).2
    rw [bendBB, e.deriv_eq]
    exact (c2.clm_apply (hasDerivAt_const _ _)).deriv.trans (by simp)

/-- **Theorem 36, part 2, for any function** `S` that is twice continuously differentiable on an open set `U` of pairs. Let `K` be a convex part of `U` on which the
second derivatives are at least `A₁` (by the first number) and `A₂` (by the second), and the mixed one at most `B` in size, and let `c` and `θ` be two points of it, no
further apart than `d₁` and `d₂`. Then `S θ` is at least the number `boxFloor` worked out at `c`. (With `c` the middle of a rectangle `d₁` and `d₂` are half its sides.)
-/
theorem floor_below (hU : IsOpen U) (hS : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => S z.1 z.2) U) {K : Set (ℝ × ℝ)} (hK : Convex ℝ K) (hKU : K ⊆ U) {A₁ A₂ B d₁ d₂ : ℝ}
    (hb : ∀ z ∈ K, A₁ ≤ bendHH S z.1 z.2 ∧ A₂ ≤ bendBB S z.1 z.2 ∧ |bendHB S z.1 z.2| ≤ B) {c θ : ℝ × ℝ} (hc : c ∈ K) (hθ : θ ∈ K)
    (h1 : |θ.1 - c.1| ≤ d₁) (h2 : |θ.2 - c.2| ≤ d₂) :
    boxFloor (S c.1 c.2) (slopeH S c.1 c.2) (slopeB S c.1 c.2) A₁ A₂ B d₁ d₂ ≤ S θ.1 θ.2 := by
  have B0 : 0 ≤ B := (abs_nonneg _).trans (hb c hc).2.2
  refine (floor_low B0 _ _ _ A₁ A₂ h1 h2).trans ?_
  set f : ℝ × ℝ → ℝ := fun z => S z.1 z.2 with hf
  set e : ℝ × ℝ := θ - c with he
  have e1 : θ.1 - c.1 = e.1 := rfl
  have e2 : θ.2 - c.2 = e.2 := rfl
  rw [e1, e2]
  have ee : e = e.1 • ((1 : ℝ), (0 : ℝ)) + e.2 • ((0 : ℝ), (1 : ℝ)) := by ext <;> simp
  have on : ∀ t ∈ Icc (0 : ℝ) 1, c + t • e ∈ K := fun t ht => hK.add_smul_sub_mem hc hθ ht
  have line : ∀ t : ℝ, HasDerivAt (fun t : ℝ => c + t • e) e t := fun t => by
    have := ((hasDerivAt_id t).smul_const e).const_add c
    simpa using this
  have D1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => f (c + t • e)) (fderiv ℝ f (c + t • e) e) t := fun t ht => by
    have d := ((hS.contDiffAt (hU.mem_nhds (hKU (on t ht)))).differentiableAt two_ne_zero).hasFDerivAt
    exact HasFDerivAt.comp_hasDerivAt (x := t) (f := fun t : ℝ => c + t • e) (l := f) d (line t)
  have D2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => fderiv ℝ f (c + t • e) e) (fderiv ℝ (fderiv ℝ f) (c + t • e) e e) t := fun t ht => by
    have d := (((hS.contDiffAt (hU.mem_nhds (hKU (on t ht)))).fderiv_right (m := 1) (by norm_num)).differentiableAt one_ne_zero).hasFDerivAt
    have k := HasFDerivAt.comp_hasDerivAt (x := t) (f := fun t : ℝ => c + t • e) (l := fderiv ℝ f) d (line t)
    exact (k.clm_apply (hasDerivAt_const _ e)).congr_deriv (by simp)
  have low : ∀ t ∈ Icc (0 : ℝ) 1, A₁ * e.1 ^ 2 + A₂ * e.2 ^ 2 - 2 * B * |e.1 * e.2| ≤ fderiv ℝ (fderiv ℝ f) (c + t • e) e e := fun t ht => by
    have hz := hKU (on t ht)
    obtain ⟨b1, b2, b3⟩ := hb _ (on t ht)
    obtain ⟨k1, k2, k3⟩ := bends_are hU hS hz
    have sym := (hS.contDiffAt (hU.mem_nhds hz)).isSymmSndFDerivAt (by simp) ((1 : ℝ), (0 : ℝ)) ((0 : ℝ), (1 : ℝ))
    rw [k1] at b1; rw [k3] at b2; rw [k2] at b3
    set Q := fderiv ℝ (fderiv ℝ f) (c + t • e)
    have expand : Q e e = Q (1, 0) (1, 0) * e.1 ^ 2 + Q (0, 1) (0, 1) * e.2 ^ 2 + 2 * (Q (0, 1) (1, 0) * (e.1 * e.2)) := by
      conv_lhs => rw [ee]
      simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
      rw [sym]; ring
    rw [expand]
    have m1 := mul_le_mul_of_nonneg_right b1 (sq_nonneg e.1)
    have m2 := mul_le_mul_of_nonneg_right b2 (sq_nonneg e.2)
    have m3 := neg_abs_le (Q (0, 1) (1, 0) * (e.1 * e.2))
    rw [abs_mul] at m3
    have m4 := mul_le_mul_of_nonneg_right b3 (abs_nonneg (e.1 * e.2))
    linarith
  have k := line_low D1 D2 low
  obtain ⟨s1, s2⟩ := slopes_are hU hS (hKU hc)
  have g0 : fderiv ℝ f (c + (0 : ℝ) • e) e = slopeH S c.1 c.2 * e.1 + slopeB S c.1 c.2 * e.2 := by
    rw [zero_smul, add_zero, s1, s2]
    conv_lhs => rw [ee]
    simp only [map_add, map_smul, smul_eq_mul]; ring
  have g1 : f (c + (1 : ℝ) • e) = S θ.1 θ.2 := by rw [one_smul, he, add_sub_cancel]
  have g2 : f (c + (0 : ℝ) • e) = S c.1 c.2 := by rw [zero_smul, add_zero]
  simp only [g0, g1, g2] at k
  linarith

end General

/-! ## The sum of squares over `(h, β)` is smooth -/

/-- The pairs `(h, β)` of the Weibulls: both above 0. -/
def quadrant : Set (ℝ × ℝ) := {z | 0 < z.1 ∧ 0 < z.2}

lemma quadrant_open : IsOpen quadrant := by
  change IsOpen ({z : ℝ × ℝ | 0 < z.1} ∩ {z : ℝ × ℝ | 0 < z.2})
  exact (isOpen_lt continuous_const continuous_fst).inter (isOpen_lt continuous_const continuous_snd)

lemma quadrant_convex : Convex ℝ quadrant := by
  have e : quadrant = Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ) := by ext z; simp [quadrant]
  rw [e]; exact (convex_Ioi 0).prod (convex_Ioi 0)

section Smooth

variable {A P a x : ℝ} {b : WithTop ℝ}

lemma pow_smooth {y : ℝ} (hy : 0 ≤ y) : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => y ^ z.2) quadrant := by
  rcases hy.eq_or_lt with rfl | hy
  · have : ContDiffOn ℝ 2 (fun _ : ℝ × ℝ => (0 : ℝ)) quadrant := contDiffOn_const
    exact this.congr fun z hz => zero_rpow hz.2.ne'
  · have : ContDiff ℝ 2 fun z : ℝ × ℝ => exp (log y * z.2) := by fun_prop
    exact this.contDiffOn.congr fun z _ => rpow_def_of_pos hy z.2

lemma gone_smooth {u v : ℝ} (hA : 0 ≤ A) (hP : A < P) (hu : 0 ≤ u) (hv : u < v) : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => gone (z.1 * rho A P z.2 u v)) quadrant := by
  have r : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => rho A P z.2 u v) quadrant := by
    have top := (pow_smooth (hu.trans hv.le)).sub (pow_smooth hu)
    have all := (pow_smooth (hA.trans hP.le)).sub (pow_smooth hA)
    refine (top.div all fun z hz => ?_).congr fun z hz => rho_of_pos hz.2
    exact (pow_pos_sub hA hP hz.2).ne'
  exact contDiffOn_const.sub ((contDiff_fst.contDiffOn.mul r).neg.exp)

lemma chance_smooth (hA : 0 ≤ A) (hP : A < P) (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) :
    ContDiffOn ℝ 2 (fun z : ℝ × ℝ => chanceAt A P z.1 z.2 a x b) quadrant := by
  induction b using WithTop.recTopCoe with
  | top => exact gone_smooth hA hP ha hx
  | coe b =>
    have hb := hx.trans (WithTop.coe_lt_coe.mp hb)
    refine ((gone_smooth hA hP ha hx).div (gone_smooth hA hP ha hb) fun z hz => ?_).congr fun z hz => chanceAt_coe hA hP hz.1 hz.2 ha hb
    exact (gone_pos (mul_pos hz.1 (rho_pos hA hP hz.2 ha hb))).ne'

end Smooth

/-! ## Rectangles that are settled, and the cover -/

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P f : ℝ}

/-- `S` is twice continuously differentiable over the `(h, β)` of the Weibulls. -/
theorem squares_smooth (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => squaresAt w p a x b A P z.1 z.2) quadrant :=
  ContDiffOn.sum fun i _ => contDiffOn_const.mul (((chance_smooth hA hP (hs.start i) (hs.after i) (hs.before i)).sub contDiffOn_const).pow 2)

/-- **Theorem 36, part 2, for the sum of squares of a Weibull.** `c` is a point of the rectangle `R` with `h` and `β` above 0, its middle or another one, from which no
point of `R` is further than `d₁` and `d₂`. `A₁`, `A₂` and `B` are numbers that bound the second derivatives of `S` at the Weibulls in `R`; that the package's numbers
do so is a hypothesis here. -/
theorem parabola_bound {R : Rect} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) {c₁ c₂ d₁ d₂ A₁ A₂ B : ℝ} (hc : 0 < c₁ ∧ 0 < c₂) (hc' : R.Holds c₁ c₂)
    (hd : ∀ h β, R.Holds h β → |h - c₁| ≤ d₁ ∧ |β - c₂| ≤ d₂)
    (hb : ∀ h β, 0 < h → 0 < β → R.Holds h β → A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧
      |bendHB (squaresAt w p a x b A P) h β| ≤ B)
    {h β : ℝ} (hh : 0 < h) (hβ : 0 < β) (hR : R.Holds h β) :
    boxFloor (squaresAt w p a x b A P c₁ c₂) (slopeH (squaresAt w p a x b A P) c₁ c₂) (slopeB (squaresAt w p a x b A P) c₁ c₂) A₁ A₂ B d₁ d₂ ≤
      squaresAt w p a x b A P h β := by
  have cv : Convex ℝ {z : ℝ × ℝ | R.Holds z.1 z.2} := by
    have up : ∀ t : WithTop ℝ, Convex ℝ {y : ℝ | (y : WithTop ℝ) ≤ t} := fun t => by
      induction t using WithTop.recTopCoe with
      | top =>
        have e : {y : ℝ | (y : WithTop ℝ) ≤ ⊤} = univ := by ext; simp
        rw [e]; exact convex_univ
      | coe t =>
        have e : {y : ℝ | (y : WithTop ℝ) ≤ (t : WithTop ℝ)} = Iic t := by ext; simp
        rw [e]; exact convex_Iic t
    have e : {z : ℝ × ℝ | R.Holds z.1 z.2} = (Ici R.h0 ∩ {y : ℝ | (y : WithTop ℝ) ≤ R.h1}) ×ˢ (Ici R.b0 ∩ {y : ℝ | (y : WithTop ℝ) ≤ R.b1}) := by
      ext z; rfl
    rw [e]
    exact ((convex_Ici _).inter (up _)).prod ((convex_Ici _).inter (up _))
  have d := hd h β hR
  exact floor_below (S := squaresAt w p a x b A P) quadrant_open (squares_smooth hs hA hP) (quadrant_convex.inter cv) inter_subset_left
    (fun z hz => hb z.1 z.2 hz.1.1 hz.1.2 hz.2) (c := (c₁, c₂)) (θ := (h, β)) ⟨hc, hc'⟩ ⟨⟨hh, hβ⟩, hR⟩ d.1 d.2

/-- A rectangle `R` of `(h, β)` is settled for the number `f` in one of two ways.

* `range` (part 1): the plotted chances are outside ranges of the chances over `R` by as much as gives `f` or more;
* `parabola` (part 2): the number below the parabola is `f` or more. The bounds `A₁`, `A₂` and `B` of the second derivatives over `R` are taken as known. -/
inductive Settled (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (A P f : ℝ) (R : Rect) : Prop
  | range {l u : ι → ℝ} (hl : ∀ i, LowBy A P R (a i) (x i) (b i) (l i)) (hu : ∀ i, HighBy A P R (a i) (x i) (b i) (u i))
      (hf : f ≤ rangeBound w p l u) : Settled w p a x b A P f R
  | parabola {c₁ c₂ d₁ d₂ A₁ A₂ B : ℝ} (hc : 0 < c₁ ∧ 0 < c₂) (hc' : R.Holds c₁ c₂) (hd : ∀ h β, R.Holds h β → |h - c₁| ≤ d₁ ∧ |β - c₂| ≤ d₂)
      (hb : ∀ h β, 0 < h → 0 < β → R.Holds h β → A₁ ≤ bendHH (squaresAt w p a x b A P) h β ∧ A₂ ≤ bendBB (squaresAt w p a x b A P) h β ∧
        |bendHB (squaresAt w p a x b A P) h β| ≤ B)
      (hf : f ≤ boxFloor (squaresAt w p a x b A P c₁ c₂) (slopeH (squaresAt w p a x b A P) c₁ c₂) (slopeB (squaresAt w p a x b A P) c₁ c₂) A₁ A₂ B d₁ d₂) :
        Settled w p a x b A P f R

/-- A steep rectangle of `(α, β)` is settled by its ranges (part 1). -/
def SteepSettled (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (f : ℝ) (R : Steep) : Prop :=
  f ≤ rangeBound w p (fun i => steepLow R (a i) (x i) (b i)) fun i => steepHigh R (a i) (x i) (b i)

/-- No Weibull in a settled rectangle has a sum of squares below its number. -/
theorem settled_bound {R : Rect} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0)
    (hR : Settled w p a x b A P f R) {h β : ℝ} (hh : 0 < h) (hβ : 0 < β) (hin : R.Holds h β) : f ≤ squaresAt w p a x b A P h β := by
  cases hR with
  | range hl hu hf => exact hf.trans (cell_bound hs hA hP ha h0 b0 hl hu hh hβ hin)
  | parabola hc hc' hd hb hf => exact hf.trans (parabola_bound hs hA hP hc hc' hd hb hh hβ hin)

/-- With `h` above 1 the scale is below the last age. -/
lemma scale_below {α β : ℝ} (hA : 0 ≤ A) (hP : A < P) (hα : 0 < α) (hβ : 0 < β) (h : 1 < height A P α β) : α ≤ P := by
  by_contra hn
  have k := rpow_le_one (div_nonneg (hA.trans hP.le) hα.le) ((div_le_one hα).mpr (not_le.mp hn).le) hβ.le
  have := rpow_nonneg (div_nonneg hA hα.le) β
  rw [height] at h; linarith

/-- **Theorem 36, part 3, with rectangles of `(h, β)` alone.** They cover all `(h, β)` above 0, and each is settled for the number `f`. Then no Weibull has a sum of
squares below `f`. -/
theorem fit_by_rectangles {κ : Type*} {flat : κ → Rect} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0)
    (settled : ∀ k, Settled w p a x b A P f (flat k)) (cover : ∀ h β, 0 < h → 0 < β → ∃ k, (flat k).Holds h β) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) :
    f ≤ squares w p a x b α β := by
  have hh := height_pos hA hP hα hβ
  obtain ⟨k, hk⟩ := cover _ β hh hβ
  rw [squares_by_height hs hA hP hα hβ]
  exact settled_bound hs hA hP ha (sides k).1 (sides k).2 (settled k) hh hβ hk

/-- The Weibull `(α, β)` is in one of the rectangles: of `(h, β)`, by its `h`, or of `(α, β)`. -/
def Covered {κ κ' : Type*} (A P : ℝ) (flat : κ → Rect) (steep : κ' → Steep) (α β : ℝ) : Prop := (∃ k, (flat k).Holds (height A P α β) β) ∨ ∃ k, (steep k).Holds α β

/-- **The cover of the package** leaves no Weibull out: rectangles of `(h, β)` for all pairs with a shape `β` up to `t`, and for those with `h` up to 1; and rectangles
of `(α, β)` for the shapes from `t` up and the scales `α` up to the last age `P`. -/
theorem covers {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} {t : ℝ} (hA : 0 ≤ A) (hP : A < P)
    (cover : ∀ h β, 0 < h → 0 < β → β ≤ t ∨ h ≤ 1 → ∃ k, (flat k).Holds h β)
    (cover' : ∀ α β, 0 < α → α ≤ P → 0 < β → t ≤ β → ∃ k, (steep k).Holds α β) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) : Covered A P flat steep α β := by
  by_cases c : β ≤ t ∨ height A P α β ≤ 1
  · exact Or.inl (cover _ β (height_pos hA hP hα hβ) hβ c)
  · push Not at c
    exact Or.inr (cover' α β hα (scale_below hA hP hα hβ c.2) hβ c.1.le)

lemma covered_bound {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k)) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (c : Covered A P flat steep α β) : f ≤ squares w p a x b α β := by
  rcases c with ⟨k, hk⟩ | ⟨k, hk⟩
  · rw [squares_by_height hs hA hP hα hβ]
    exact settled_bound hs hA hP ha (sides k).1 (sides k).2 (settled k) (height_pos hA hP hα hβ) hβ hk
  · exact (settled' k).trans (steep_bound hs (sides' k).1 (sides' k).2 hα hβ hk)

/-- **Theorem 36, part 3.** `P` is the last age and `A` the first start (any `A < P` with no start before `A` will do). Every Weibull is in one of the rectangles `flat
k` of `(h, β)` or `steep k` of `(α, β)`, and each of these is settled for the number `f`. Then no Weibull has a sum of squares below `f`. -/
theorem fit_by_cells {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k)) (cover : ∀ α β, 0 < α → 0 < β → Covered A P flat steep α β) :
    ∀ α β, 0 < α → 0 < β → f ≤ squares w p a x b α β := fun α β hα hβ => covered_bound hs hA hP ha sides sides' settled settled' hα hβ (cover α β hα hβ)

/-- What it says of a fit: where no Weibull is below `f`, one within `ε` of `f` is within `ε` of every other. -/
theorem fit_within {α₀ β₀ ε : ℝ} (low : ∀ α β, 0 < α → 0 < β → f ≤ squares w p a x b α β) (h : squares w p a x b α₀ β₀ ≤ f + ε) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) :
    squares w p a x b α₀ β₀ ≤ squares w p a x b α β + ε := by linarith [low α β hα hβ]

/-- Where no Weibull is below `f`, no limit law is. (So `f` is never above the sum of squares of a limit law when the rectangles cover all Weibulls: to show that there
is no best answer a rectangle around the limit has to be left out, as in `none_by_cells`.) -/
theorem limits_too (hs : Points w p a x b) (low : ∀ α β, 0 < α → 0 < β → f ≤ squares w p a x b α β) {L : ι → ℝ} (hL : IsLimitLaw a x b L) : f ≤ off w p L :=
  closure_minimal (s := members a x b) (t := {F | f ≤ off w p F}) (by rintro _ ⟨α, β, h1, h2, rfl⟩; exact low α β h1 h2) (isClosed_le continuous_const off_continuous)
    (reached hs hL)

/-- **No best answer, by a cover.** `L` is a limit law with a sum of squares below `f`. The rectangles are settled for `f`, and every Weibull is in one of them or in a
part `N` left out, in which each is above `L` (that is taken as known here). Then there is no best answer. -/
theorem none_by_cells {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} {N : ℝ → ℝ → Prop} {L : ι → ℝ} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P)
    (ha : ∀ i, A ≤ a i) (hL : IsLimitLaw a x b L) (hf : off w p L < f) (rises : ∀ α β, 0 < α → 0 < β → N α β → off w p L < squares w p a x b α β)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k)) (cover : ∀ α β, 0 < α → 0 < β → N α β ∨ Covered A P flat steep α β) : ¬∃ α β, IsLeast w p a x b α β := by
  refine none_of_limit hs hL fun α β hα hβ => ?_
  rcases cover α β hα hβ with k | k
  · exact rises α β hα hβ k
  · exact hf.trans_le (covered_bound hs hA hP ha sides sides' settled settled' hα hβ k)

/-- **A best answer, by a cover.** The rectangles are settled for `f`, and every Weibull is in one of them or has its `h` between `u₀` and `u₁` and its `β` between `v₀`
and `v₁`, all four above 0. One of these has a sum of squares of at most `f`. Then there is a best answer. -/
theorem best_by_cells {κ κ' : Type*} {flat : κ → Rect} {steep : κ' → Steep} {u₀ u₁ v₀ v₁ h₀ β₀ : ℝ} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P)
    (ha : ∀ i, A ≤ a i) (hu : 0 < u₀) (hv : 0 < v₀) (hin : h₀ ∈ Icc u₀ u₁ ∧ β₀ ∈ Icc v₀ v₁) (hf : squaresAt w p a x b A P h₀ β₀ ≤ f)
    (sides : ∀ k, 0 ≤ (flat k).h0 ∧ 0 ≤ (flat k).b0) (sides' : ∀ k, 0 ≤ (steep k).a0 ∧ 0 ≤ (steep k).b0) (settled : ∀ k, Settled w p a x b A P f (flat k))
    (settled' : ∀ k, SteepSettled w p a x b f (steep k))
    (cover : ∀ α β, 0 < α → 0 < β → (height A P α β ∈ Icc u₀ u₁ ∧ β ∈ Icc v₀ v₁) ∨ Covered A P flat steep α β) : ∃ α β, IsLeast w p a x b α β := by
  have sub : Icc u₀ u₁ ×ˢ Icc v₀ v₁ ⊆ quadrant := fun z hz => ⟨hu.trans_le hz.1.1, hv.trans_le hz.2.1⟩
  obtain ⟨⟨h', β'⟩, hz, hmin⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMinOn ⟨(h₀, β₀), hin⟩ ((squares_smooth (A := A) (P := P) hs hA hP).continuousOn.mono sub)
  obtain ⟨α', hα', e⟩ := height_onto hA hP (sub hz).1 (sub hz).2
  have same : squares w p a x b α' β' = squaresAt w p a x b A P h' β' := by rw [squares_by_height hs hA hP hα' (sub hz).2, e]
  refine ⟨α', β', hα', (sub hz).2, fun α β hα hβ => ?_⟩
  rw [same]
  rcases cover α β hα hβ with k | k
  · rw [squares_by_height hs hA hP hα hβ]
    exact hmin (a := (height A P α β, β)) k
  · exact ((hmin (a := (h₀, β₀)) hin).trans hf).trans (covered_bound hs hA hP ha sides sides' settled settled' hα hβ k)

end Surpyval.MeasureWindowCells

#print axioms Surpyval.MeasureWindowCells.floor_below
#print axioms Surpyval.MeasureWindowCells.squares_smooth
#print axioms Surpyval.MeasureWindowCells.parabola_bound
#print axioms Surpyval.MeasureWindowCells.fit_by_rectangles
#print axioms Surpyval.MeasureWindowCells.covers
#print axioms Surpyval.MeasureWindowCells.fit_by_cells
#print axioms Surpyval.MeasureWindowCells.limits_too
#print axioms Surpyval.MeasureWindowCells.none_by_cells
#print axioms Surpyval.MeasureWindowCells.best_by_cells
