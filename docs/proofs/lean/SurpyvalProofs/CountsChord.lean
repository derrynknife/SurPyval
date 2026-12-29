import SurpyvalProofs.GeneralBest

/-!
# The ceiling over two numbers of which one is settled by concavity

**Theorem 15 and Lemmas 4 and 5** of `docs/proofs/counts.rst`, for any functions.

* `below_chord`: the chord with `K w² λ (1 - λ) / 2` on top. `P x` is any number that some `L x s` reaches and none passes; `s` may be of any kind. `below_chord_convex` asks only that `L(x, s) + K x² / 2` is convex, `below_chord` that the second derivative is at least `-K`.
* `chord_ceiling`: its highest point over the range.
* `best_from_above`: Lemma 4.
* `log_sum_bend`, `log_integral_bend`: Lemma 5, for a sum and for an integral.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountsChord

variable {S : Type*} {L : ℝ → S → ℝ} {P : ℝ → ℝ} {x₀ x₁ K : ℝ}

/-- `P` is the highest of `L(x, s)` over `s`, at every `x` of the range, and is reached. -/
structure IsMaxOver (L : ℝ → S → ℝ) (P : ℝ → ℝ) (x₀ x₁ : ℝ) : Prop where
  above : ∀ x ∈ Icc x₀ x₁, ∀ s, L x s ≤ P x
  reached : ∀ x ∈ Icc x₀ x₁, ∃ s, L x s = P x

/-- `s` is best at some `x` of the range. -/
def BestSomewhere (L : ℝ → S → ℝ) (P : ℝ → ℝ) (x₀ x₁ : ℝ) (s : S) : Prop := ∃ x ∈ Icc x₀ x₁, L x s = P x

/-- The chord, for functions that bend down no more than `K x² / 2` does. -/
theorem below_chord_convex (h : IsMaxOver L P x₀ x₁) (hc : ∀ s, BestSomewhere L P x₀ x₁ s → ConvexOn ℝ (Icc x₀ x₁) fun x => L x s + K / 2 * x ^ 2) {l : ℝ} (h0 : 0 ≤ l) (h1 : l ≤ 1) (h01 : x₀ ≤ x₁) :
    P (x₀ + l * (x₁ - x₀)) ≤ (1 - l) * P x₀ + l * P x₁ + 1 / 2 * K * (x₁ - x₀) ^ 2 * (l * (1 - l)) := by
  have m0 : x₀ ∈ Icc x₀ x₁ := ⟨le_rfl, h01⟩
  have m1 : x₁ ∈ Icc x₀ x₁ := ⟨h01, le_rfl⟩
  have mx : x₀ + l * (x₁ - x₀) ∈ Icc x₀ x₁ := ⟨by nlinarith, by nlinarith⟩
  obtain ⟨s, hs⟩ := h.reached _ mx
  have k := (hc s ⟨_, mx, hs⟩).2 m0 m1 (sub_nonneg.2 h1) h0 (by ring)
  simp only [smul_eq_mul] at k
  rw [show (1 - l) * x₀ + l * x₁ = x₀ + l * (x₁ - x₀) by ring, hs] at k
  have a := mul_le_mul_of_nonneg_left (h.above _ m0 s) (sub_nonneg.2 h1)
  have b := mul_le_mul_of_nonneg_left (h.above _ m1 s) h0
  nlinarith

/-- With a second derivative of at least `-K`, `L + K x² / 2` is convex. -/
lemma convex_of_bend {L₁ L₂ : ℝ → S → ℝ} (hd : ∀ s, BestSomewhere L P x₀ x₁ s → ∀ x ∈ Icc x₀ x₁, HasDerivWithinAt (fun x => L x s) (L₁ x s) (Icc x₀ x₁) x ∧ HasDerivWithinAt (fun x => L₁ x s) (L₂ x s) (Icc x₀ x₁) x ∧ -K ≤ L₂ x s) (s : S)
    (hs : BestSomewhere L P x₀ x₁ s) : ConvexOn ℝ (Icc x₀ x₁) fun x => L x s + K / 2 * x ^ 2 := by
  have o : interior (Icc x₀ x₁) = Ioo x₀ x₁ := interior_Icc
  refine convexOn_of_hasDerivWithinAt2_nonneg (f' := fun x => L₁ x s + K * x) (f'' := fun x => L₂ x s + K) (convex_Icc _ _) (fun x hx => ?_) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
  · exact ((hd s hs x hx).1.continuousWithinAt).add (by fun_prop : Continuous fun x : ℝ => K / 2 * x ^ 2).continuousWithinAt
  · have hx' := interior_subset hx
    have q : HasDerivAt (fun x : ℝ => K / 2 * x ^ 2) (K * x) x := ((hasDerivAt_pow 2 x).const_mul (K / 2)).congr_deriv (by push_cast; ring)
    exact ((hd s hs x hx').1.mono interior_subset).add q.hasDerivWithinAt
  · have hx' := interior_subset hx
    exact ((hd s hs x hx').2.1.mono interior_subset).add (((hasDerivAt_id x).const_mul K).congr_deriv (mul_one K)).hasDerivWithinAt
  · linarith [(hd s hs x (interior_subset hx)).2.2]

/-- **Theorem 15** of counts.rst, the chord. If the second derivative of `L` in `x` is at least `-K` for every `s` that is best somewhere in the range, the highest `L` over `s` is at most the chord between its values at the ends, and `K w² λ (1 - λ) / 2`. -/
theorem below_chord (h : IsMaxOver L P x₀ x₁) {L₁ L₂ : ℝ → S → ℝ} (hd : ∀ s, BestSomewhere L P x₀ x₁ s → ∀ x ∈ Icc x₀ x₁, HasDerivWithinAt (fun x => L x s) (L₁ x s) (Icc x₀ x₁) x ∧ HasDerivWithinAt (fun x => L₁ x s) (L₂ x s) (Icc x₀ x₁) x ∧ -K ≤ L₂ x s)
    {l : ℝ} (h0 : 0 ≤ l) (h1 : l ≤ 1) (h01 : x₀ ≤ x₁) : P (x₀ + l * (x₁ - x₀)) ≤ (1 - l) * P x₀ + l * P x₁ + 1 / 2 * K * (x₁ - x₀) ^ 2 * (l * (1 - l)) :=
  below_chord_convex h (convex_of_bend hd) h0 h1 h01

/-- The highest point of the parabola: with `c = K w²`. -/
lemma parabola (A B : ℝ) {c l : ℝ} (hc : 0 ≤ c) (h0 : 0 ≤ l) (h1 : l ≤ 1) :
    (1 / 2 * c ≤ |B - A| → (1 - l) * A + l * B + 1 / 2 * c * (l * (1 - l)) ≤ max A B) ∧ (|B - A| < 1 / 2 * c → (1 - l) * A + l * B + 1 / 2 * c * (l * (1 - l)) ≤ 1 / 2 * (A + B) + |B - A| ^ 2 / (2 * c) + 1 / 8 * c) := by
  constructor
  · intro h
    rcases abs_cases (B - A) with ⟨e, hs⟩ | ⟨e, hs⟩
    · refine le_trans ?_ (le_max_right _ _)
      rw [e] at h
      have : 0 ≤ (1 - l) * (B - A - 1 / 2 * c * l) := mul_nonneg (by linarith) (by nlinarith)
      nlinarith
    · refine le_trans ?_ (le_max_left _ _)
      rw [e] at h
      have : 0 ≤ l * (A - B - 1 / 2 * c * (1 - l)) := mul_nonneg h0 (by nlinarith)
      nlinarith
  · intro h
    have hc' : 0 < c := by have := abs_nonneg (B - A); linarith
    rw [sq_abs]
    have e : 1 / 2 * (A + B) + (B - A) ^ 2 / (2 * c) + 1 / 8 * c - ((1 - l) * A + l * B + 1 / 2 * c * (l * (1 - l))) = (B - A - c * (l - 1 / 2)) ^ 2 / (2 * c) := by field_simp; ring
    have : 0 ≤ (B - A - c * (l - 1 / 2)) ^ 2 / (2 * c) := by positivity
    linarith

/-- The page's ceiling over a range. -/
noncomputable def ceiling (K x₀ x₁ A B : ℝ) : ℝ := if 1 / 2 * (K * (x₁ - x₀) ^ 2) ≤ |B - A| then max A B else 1 / 2 * (A + B) + |B - A| ^ 2 / (2 * (K * (x₁ - x₀) ^ 2)) + 1 / 8 * (K * (x₁ - x₀) ^ 2)

/-- The ceiling, for functions that bend down no more than `K x² / 2` does. -/
theorem chord_ceiling_convex (hK : 0 ≤ K) (h : IsMaxOver L P x₀ x₁) (hc : ∀ s, BestSomewhere L P x₀ x₁ s → ConvexOn ℝ (Icc x₀ x₁) fun x => L x s + K / 2 * x ^ 2)
    {x : ℝ} (hx : x ∈ Icc x₀ x₁) : P x ≤ ceiling K x₀ x₁ (P x₀) (P x₁) := by
  have h01 := hx.1.trans hx.2
  rcases h01.eq_or_lt with e | hlt
  · have : x = x₀ := le_antisymm (e ▸ hx.2) hx.1
    subst this; subst e; simp [ceiling]
  have w : 0 < x₁ - x₀ := sub_pos.2 hlt
  have key := below_chord_convex h hc (l := (x - x₀) / (x₁ - x₀)) (div_nonneg (sub_nonneg.2 hx.1) w.le) (by rw [div_le_one w]; linarith [hx.2]) h01
  rw [div_mul_cancel₀ _ w.ne', add_sub_cancel, mul_assoc (1 / 2) K] at key
  obtain ⟨a, b⟩ := parabola (P x₀) (P x₁) (c := K * (x₁ - x₀) ^ 2) (l := (x - x₀) / (x₁ - x₀)) (by positivity) (div_nonneg (sub_nonneg.2 hx.1) w.le) (by rw [div_le_one w]; linarith [hx.2])
  unfold ceiling
  split_ifs with hs
  · exact key.trans (a hs)
  · exact key.trans (b (not_le.1 hs))

/-- **Theorem 15** of counts.rst, the ceiling. Over the range the highest `L` is at most the higher of its two ends if they differ by `K w² / 2` or more, and else at most `(P(x₀) + P(x₁)) / 2 + d² / (2 K w²) + K w² / 8`. -/
theorem chord_ceiling (hK : 0 ≤ K) (h : IsMaxOver L P x₀ x₁) {L₁ L₂ : ℝ → S → ℝ} (hd : ∀ s, BestSomewhere L P x₀ x₁ s → ∀ x ∈ Icc x₀ x₁, HasDerivWithinAt (fun x => L x s) (L₁ x s) (Icc x₀ x₁) x ∧ HasDerivWithinAt (fun x => L₁ x s) (L₂ x s) (Icc x₀ x₁) x ∧ -K ≤ L₂ x s)
    {x : ℝ} (hx : x ∈ Icc x₀ x₁) : P x ≤ ceiling K x₀ x₁ (P x₀) (P x₁) :=
  chord_ceiling_convex hK h (convex_of_bend hd) hx

/-- **Lemma 4** of counts.rst. Where `f` is concave on `J`, with the slope `g` at `s₀` and one of the other sign, or 0, at `s₁`, `f` is nowhere above `f s₀ + |g| |s₁ - s₀|`. -/
theorem best_from_above {f : ℝ → ℝ} {J : Set ℝ} (hf : ConcaveOn ℝ J f) {s₀ s₁ g g₁ : ℝ} (h0 : s₀ ∈ J) (h1 : s₁ ∈ J) (d0 : HasDerivAt f g s₀) (d1 : HasDerivAt f g₁ s₁) (hs : g * g₁ ≤ 0) {s : ℝ} (hsJ : s ∈ J) :
    f s ≤ f s₀ + |g| * |s₁ - s₀| := by
  have tang : ∀ {a m : ℝ}, a ∈ J → HasDerivAt f m a → ∀ b ∈ J, f b ≤ f a + m * (b - a) := fun {a m} ha hd b hb => by
    refine GeneralBest.le_tangent hf ha hb ?_
    have h2 : HasDerivAt (fun t : ℝ => a + t • (b - a)) (b - a) 0 := by simpa using ((hasDerivAt_id (0:ℝ)).mul_const (b - a)).const_add a
    exact HasDerivAt.comp (h₂ := f) 0 (by simpa using hd) h2
  have a := tang h0 d0 s hsJ
  have b := tang h1 d1 s hsJ
  have c := tang h0 d0 s₁ h1
  have c' := tang h1 d1 s₀ h0
  have ab := le_abs_self (g * (s₁ - s₀))
  rw [abs_mul] at ab
  have nn : 0 ≤ |g| * |s₁ - s₀| := by positivity
  rcases lt_trichotomy g 0 with hg | hg | hg
  · -- the best is below `s₀`
    have g1 : 0 ≤ g₁ := by nlinarith
    rcases le_or_gt s₀ s with h | h
    · nlinarith
    · rcases le_or_gt s s₁ with h' | h'
      · nlinarith
      · nlinarith
  · rw [hg, zero_mul] at a; linarith
  · have g1 : g₁ ≤ 0 := by nlinarith
    rcases le_or_gt s s₀ with h | h
    · nlinarith
    · rcases le_or_gt s₁ s with h' | h'
      · nlinarith
      · nlinarith

/-! ## Lemma 5 -/

/-- The square of a weighted mean is at most the mean of the squares: for a sum. -/
lemma mean_square_sum {ι : Type*} (A : Finset ι) {f a : ι → ℝ} (h : ∀ j ∈ A, 0 ≤ f j) : (∑ j ∈ A, f j * a j) ^ 2 ≤ (∑ j ∈ A, f j) * ∑ j ∈ A, f j * a j ^ 2 := by
  have k : ∀ c : ℝ, 0 ≤ (∑ j ∈ A, f j * a j ^ 2) - 2 * c * (∑ j ∈ A, f j * a j) + c ^ 2 * ∑ j ∈ A, f j := fun c => by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_nonneg fun j hj => ?_
    have := mul_nonneg (h j hj) (sq_nonneg (a j - c))
    linarith
  rcases (Finset.sum_nonneg h).eq_or_lt with p | p
  · -- all weights are 0
    have z := (Finset.sum_eq_zero_iff_of_nonneg h).1 p.symm
    have : ∑ j ∈ A, f j * a j = 0 := Finset.sum_eq_zero fun j hj => by rw [z j hj, zero_mul]
    rw [this, ← p]; simp
  · have h1 := k ((∑ j ∈ A, f j * a j) / ∑ j ∈ A, f j)
    have h2 := mul_nonneg p.le h1
    have em : (∑ j ∈ A, f j * a j) / (∑ j ∈ A, f j) * ∑ j ∈ A, f j = ∑ j ∈ A, f j * a j := by field_simp
    nlinarith

/-- **Lemma 5** of counts.rst, for a sum. Let `f j` be above 0, with `a j` the slope of its log and `b j` the slope of `a j`. Then the log of `∑ f j` has a second derivative that is at least the mean of the `b j`, weighted by the `f j`. -/
theorem log_sum_bend {ι : Type*} (A : Finset ι) (hA : A.Nonempty) {f a : ι → ℝ → ℝ} {b : ι → ℝ} {U : Set ℝ} (hU : IsOpen U) {x : ℝ} (hx : x ∈ U) (pos : ∀ j ∈ A, ∀ y ∈ U, 0 < f j y) (d1 : ∀ j ∈ A, ∀ y ∈ U, HasDerivAt (fun y => log (f j y)) (a j y) y)
    (d2 : ∀ j ∈ A, HasDerivAt (a j) (b j) x) :
    ∃ D : ℝ → ℝ, ∃ D₂, (∀ y ∈ U, HasDerivAt (fun y => log (∑ j ∈ A, f j y)) (D y) y) ∧ HasDerivAt D D₂ x ∧ (∑ j ∈ A, f j x * b j) / ∑ j ∈ A, f j x ≤ D₂ := by
  have df : ∀ j ∈ A, ∀ y ∈ U, HasDerivAt (f j) (f j y * a j y) y := fun j hj y hy => by
    have := (d1 j hj y hy).exp
    rw [exp_log (pos j hj y hy)] at this
    refine this.congr_of_eventuallyEq ?_
    filter_upwards [hU.mem_nhds hy] with z hz
    exact (exp_log (pos j hj z hz)).symm
  have sp : ∀ y ∈ U, 0 < ∑ j ∈ A, f j y := fun y hy => Finset.sum_pos (fun j hj => pos j hj y hy) hA
  have dF : ∀ y ∈ U, HasDerivAt (fun y => ∑ j ∈ A, f j y) (∑ j ∈ A, f j y * a j y) y := fun y hy => HasDerivAt.fun_sum fun j hj => df j hj y hy
  have dG : HasDerivAt (fun y => ∑ j ∈ A, f j y * a j y) (∑ j ∈ A, (f j x * a j x * a j x + f j x * b j)) x := HasDerivAt.fun_sum fun j hj => (df j hj x hx).mul (d2 j hj)
  refine ⟨fun y => (∑ j ∈ A, f j y * a j y) / ∑ j ∈ A, f j y, _, fun y hy => (dF y hy).log (sp y hy).ne', dG.div (dF x hx) (sp x hx).ne', ?_⟩
  have p := sp x hx
  have cs := mean_square_sum A (f := fun j => f j x) (a := fun j => a j x) fun j hj => (pos j hj x hx).le
  rw [Finset.sum_add_distrib, div_le_div_iff₀ p (by positivity)]
  have e : ∑ j ∈ A, f j x * a j x * a j x = ∑ j ∈ A, f j x * a j x ^ 2 := Finset.sum_congr rfl fun j _ => by ring
  rw [e]
  nlinarith [mul_le_mul_of_nonneg_left cs p.le]

/-- The same for an integral. -/
lemma mean_square_integral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f a : Ω → ℝ} (h : ∀ᵐ ω ∂μ, 0 ≤ f ω) (h0 : Integrable f μ) (h1 : Integrable (fun ω => f ω * a ω) μ) (h2 : Integrable (fun ω => f ω * a ω ^ 2) μ) (p : 0 < ∫ ω, f ω ∂μ) :
    (∫ ω, f ω * a ω ∂μ) ^ 2 ≤ (∫ ω, f ω ∂μ) * ∫ ω, f ω * a ω ^ 2 ∂μ := by
  set m := (∫ ω, f ω * a ω ∂μ) / ∫ ω, f ω ∂μ with hm
  have k : 0 ≤ ∫ ω, f ω * (a ω - m) ^ 2 ∂μ := integral_nonneg_of_ae (h.mono fun ω h => mul_nonneg h (sq_nonneg _))
  have e : ∫ ω, f ω * (a ω - m) ^ 2 ∂μ = (∫ ω, f ω * a ω ^ 2 ∂μ) - 2 * m * (∫ ω, f ω * a ω ∂μ) + m ^ 2 * ∫ ω, f ω ∂μ := by
    rw [← integral_const_mul, ← integral_const_mul, ← integral_sub h2 (h1.const_mul _)]
    refine Eq.trans ?_ (integral_add (h2.sub (h1.const_mul _)) (h0.const_mul _))
    congr 1; ext ω; ring
  have em : m * ∫ ω, f ω ∂μ = ∫ ω, f ω * a ω ∂μ := by rw [hm]; field_simp
  rw [e] at k
  have : 0 ≤ (∫ ω, f ω ∂μ) * ((∫ ω, f ω * a ω ^ 2 ∂μ) - 2 * m * (∫ ω, f ω * a ω ∂μ) + m ^ 2 * ∫ ω, f ω ∂μ) := mul_nonneg p.le k
  nlinarith

/-- **Lemma 5** of counts.rst, for an integral, where the slopes may be taken under it (`dF`, `dG`). -/
theorem log_integral_bend {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f a : Ω → ℝ → ℝ} {b : Ω → ℝ} {U : Set ℝ} {x : ℝ} (hx : x ∈ U) (pos : ∀ y ∈ U, 0 < ∫ ω, f ω y ∂μ) (nn : ∀ᵐ ω ∂μ, 0 ≤ f ω x)
    (i0 : Integrable (fun ω => f ω x) μ) (i1 : Integrable (fun ω => f ω x * a ω x) μ) (i2 : Integrable (fun ω => f ω x * a ω x ^ 2) μ) (i3 : Integrable (fun ω => f ω x * b ω) μ)
    (dF : ∀ y ∈ U, HasDerivAt (fun y => ∫ ω, f ω y ∂μ) (∫ ω, f ω y * a ω y ∂μ) y) (dG : HasDerivAt (fun y => ∫ ω, f ω y * a ω y ∂μ) (∫ ω, (f ω x * a ω x ^ 2 + f ω x * b ω) ∂μ) x) :
    ∃ D : ℝ → ℝ, ∃ D₂, (∀ y ∈ U, HasDerivAt (fun y => log (∫ ω, f ω y ∂μ)) (D y) y) ∧ HasDerivAt D D₂ x ∧ (∫ ω, f ω x * b ω ∂μ) / ∫ ω, f ω x ∂μ ≤ D₂ := by
  refine ⟨fun y => (∫ ω, f ω y * a ω y ∂μ) / ∫ ω, f ω y ∂μ, _, fun y hy => (dF y hy).log (pos y hy).ne', dG.div (dF x hx) (pos x hx).ne', ?_⟩
  have p := pos x hx
  have cs := mean_square_integral nn i0 i1 i2 p
  rw [integral_add i2 i3, div_le_div_iff₀ p (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_left cs p.le]

end Surpyval.CountsChord

#print axioms Surpyval.CountsChord.below_chord
#print axioms Surpyval.CountsChord.chord_ceiling
#print axioms Surpyval.CountsChord.best_from_above
#print axioms Surpyval.CountsChord.log_sum_bend
#print axioms Surpyval.CountsChord.log_integral_bend
