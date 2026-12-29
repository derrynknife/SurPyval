import SurpyvalProofs.LargerFamiliesCells
import SurpyvalProofs.LargerFamiliesExpoProfile
import SurpyvalProofs.LargerFamiliesExpoBars
import SurpyvalProofs.LargerFamiliesMeans

/-!
**Theorem 11** of larger_families.rst, the ceiling of the ExpoWeibull: numbers known at a list of shapes, and two for the shapes past the last,
bound the log-likelihood of every member.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesShapes Surpyval.LargerFamiliesCells Surpyval.LargerFamiliesExpoShape
open Surpyval.LargerFamiliesExpoStep Surpyval.LargerFamiliesExpoProfile Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneAge
open Surpyval.LargerFamiliesExpoLarge Surpyval.LargerFamiliesExpoBeyond Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneSided

namespace Surpyval.LargerFamiliesExpoCeiling

/-! ## The best at a shape -/

lemma ewW_eq (rows : List Row) {p : ℝ × ℝ × ℝ} (hp : p ∈ Params) : ewW rows p = lik rows p.1 p.2.1 p.2.2 := by
  rw [ewW, expow_eq_placed hp.1 hp.2]; rfl

lemma values_eq (rows : List Row) {m : ℝ} (hm : 0 < m) : ewW rows '' {z | z ∈ Params ∧ z.1 = m} = values rows m := by
  ext x; constructor
  · rintro ⟨z, ⟨hz, rfl⟩, rfl⟩; exact ⟨z.2.1, hz.2, z.2.2, ewW_eq rows hz⟩
  · rintro ⟨r, hr, a, rfl⟩
    exact ⟨(m, r, a), ⟨⟨hm, hr⟩, rfl⟩, ewW_eq rows (p := (m, r, a)) ⟨hm, hr⟩⟩

lemma top_eq (rows : List Row) {m : ℝ} (hm : 0 < m) : top (ewW rows) m = best rows m := by rw [top, values_eq rows hm, best]

variable {rows : List Row}

lemma ew_topBdd (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) : TopBdd (ewW rows) := by
  obtain ⟨B, hB⟩ := values_bounded h hno
  intro m hm
  rw [values_eq rows hm]
  exact ⟨B, fun x hx => hB m hm x hx⟩

/-- The known part of Theorem 8, `N (μ log μ - μ)`, is convex. -/
lemma low_convex (h : ∀ row ∈ rows, row.Legal) : ConvexOn ℝ (Ioi 0) fun m => total rows * (m * log m - m) := ew_shape_convex h

lemma low_zero (rows : List Row) : Tendsto (fun m => total rows * (m * log m - m)) (𝓝[>] 0) (𝓝 0) := by
  have h : Continuous fun m : ℝ => total rows * (m * log m - m) := continuous_const.mul (continuous_mul_log.sub continuous_id)
  simpa using (h.tendsto 0).mono_left nhdsWithin_le_nhds

/-- And that of Theorem 9, `-N (1.75 log μ + log² μ / 8)`, for `μ ≥ 1`. -/
lemma high_convex (h : ∀ row ∈ rows, row.Legal) : ConvexOn ℝ (Ici 1) fun m => -(total rows * bent m) := by
  have hc : ConcaveOn ℝ (Ici 1) bent := by
    have pos : ∀ m ∈ Ici (1 : ℝ), 0 < m := fun m hm => zero_lt_one.trans_le hm
    refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ici 1) (fun m hm => (hasDeriv_bent (pos m hm)).continuousAt.continuousWithinAt)
      (f' := fun m => (7 / 4 + log m / 4) / m) (f'' := fun m => -((3 / 2 + 1 / 4 * log m) / m ^ 2))
      (fun m hm => (hasDeriv_bent (pos m (interior_subset hm))).hasDerivWithinAt)
      (fun m hm => (hasDeriv_bent2 (pos m (interior_subset hm))).hasDerivWithinAt) fun m hm => ?_
    have h1 : 1 ≤ m := interior_subset hm
    have := log_nonneg h1
    have : 0 ≤ (3 / 2 + 1 / 4 * log m) / m ^ 2 := by positivity
    linarith
  exact (hc.smul (Surpyval.LargerFamiliesBounded.total_nonneg h)).neg

/-! ## The ceiling -/

/-- What is known of a cell `[k₁, k₂]`: with the two lines, or with one of them. -/
def Cell (S : Set ℝ) (C F : ℝ → ℝ) (B k₁ k₂ : ℝ) : Prop := CellBelow S C F B k₁ k₂ ∨ CellAfter S C F B k₁ k₂ ∨ CellBefore S C F B k₁ k₂

lemma cell_le {S : Set ℝ} {C F : ℝ → ℝ} (hF : ConcaveOn ℝ S F) {B k₁ k₂ : ℝ} (hC : ConvexOn ℝ (Icc k₁ k₂) C) (hc : Cell S C F B k₁ k₂) {k : ℝ}
    (hk : k ∈ Icc k₁ k₂) (hkS : k ∈ S) : C k + F k ≤ B := by
  rcases hc with hc | hc | hc
  · exact families_cell_below hF hC hc hk
  · exact families_cell_after hF hC hc hk hkS
  · exact families_cell_before hF hC hc hk hkS

/-- What is known of the shape `μ ≤ e^L`: it is in a cell of Lemma 3 with Theorem 8, or in the one down to 0, or in one with Theorem 9; and the
numbers of that cell are at most `B`. -/
inductive Covered (rows : List Row) (B m : ℝ) : Prop
  | zero (k : ℝ) (hm : m ≤ k) (cell : CellBelow0 (fun m => total rows * (m * log m - m)) (fun m => best rows m - total rows * (m * log m - m)) B k)
  | low (k₁ k₂ : ℝ) (hm : m ∈ Icc k₁ k₂) (h0 : 0 < k₁)
      (cell : Cell (Ioi 0) (fun m => total rows * (m * log m - m)) (fun m => best rows m - total rows * (m * log m - m)) B k₁ k₂)
  | high (k₁ k₂ : ℝ) (hm : m ∈ Icc k₁ k₂) (h1 : 1 ≤ k₁)
      (cell : Cell (Ici 1) (fun m => -(total rows * bent m)) (fun m => best rows m + total rows * bent m) B k₁ k₂)

lemma below_of_covered (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) {B m : ℝ} (hm : 0 < m)
    (hc : Covered rows B m) : best rows m ≤ B := by
  have hb := ew_topBdd h hno
  have low : ConcaveOn ℝ (Ioi 0) fun m => best rows m - total rows * (m * log m - m) :=
    (top_concave (ew_rest_concave h) hb).congr fun m hm => by simp only [top_eq rows (mem_Ioi.1 hm)]
  have bdd : Bdd rows := fun m hm => by have := hb m (by linarith); rwa [values_eq rows (by linarith)] at this
  rcases hc with ⟨k, hk, cell⟩ | ⟨k₁, k₂, hk, h0, cell⟩ | ⟨k₁, k₂, hk, h1, cell⟩
  · have := families_cell_below_zero low ((low_convex h).subset (fun x hx => hx.1) (convex_Ioc 0 k)) (low_zero rows) cell hm hk
    simpa using this
  · have := cell_le low ((low_convex h).subset (fun x hx => h0.trans_le hx.1) (convex_Icc k₁ k₂)) cell hk (h0.trans_le hk.1)
    simpa using this
  · have := cell_le (expow_profile_bends h bdd) ((high_convex h).subset (fun x hx => h1.trans hx.1) (convex_Icc k₁ k₂)) cell hk
      (h1.trans hk.1)
    simpa using this

/-- **Theorem 11** of larger_families.rst, first half. If every shape up to `e^L`, `L ≥ 15`, is in a cell whose numbers are at most `B`, and the two
numbers of Theorem 10 are at most `B`, no member of the family has a log-likelihood above `B`. (With `B` the log-likelihood of the fit and `ε`:
no parameter values are above the fit by more than `ε`.) The rows `i` and `j` are two of which one begins after the other ends, which there are
if no age explains every row (`two_apart`); `ν` is not above any weight. -/
theorem expow_ceiling (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) {B L : ℝ} (hL : 15 ≤ L)
    (cells : ∀ m, 0 < m → m ≤ exp L → Covered rows B m) {i j : Row} (hi : i ∈ rows) (hj : j ∈ rows) {l q : ℝ} (hql : q < l)
    (hli : i.known.range ⊆ Ici l) (hqj : j.known.range ⊆ Iic q) {ν : ℝ} (hν : 0 < ν) (hνn : ∀ row ∈ rows, ν ≤ row.n)
    (hE : failures rows ≤ ν * (cost L + 3)) (first : ∀ r a, Near L rows r a → barLik L rows r a + total rows * exp (-cost L) ≤ B)
    (second : failures rows * log (15 * (cost L + 3) / (14 * (l - q))) - ν * (cost L - 1) ≤ B) :
    ∀ g ∈ EW, logLik rows g ≤ B := by
  intro g hg
  obtain ⟨m, r, a, hm, hr, rfl⟩ := Surpyval.LargerFamiliesExpoLimits.of_mem_ew hg
  rcases le_total m (exp L) with hmL | hmL
  · obtain ⟨B', hB'⟩ := values_bounded h hno
    exact (le_csSup ⟨B', fun x hx => hB' m hm x hx⟩ ⟨r, hr, a, rfl⟩).trans (below_of_covered h hno hm (cells m hm hmL))
  · -- on the scale of `w`
    have h1 : 1 < m := lt_of_lt_of_le (one_lt_exp_iff.2 (by linarith)) hmL
    have hl : 0 < log m := log_pos h1
    set r' := r / (m / log m) with hr'
    set a' := (a - m * (log m - log (log m))) / (m / log m) with ha'
    have hs : 0 < m / log m := by positivity
    have e : placed (efamily.dens m) r a = placed (largeD m) r' a' := by
      ext y
      show r * efamily.dens m (r * y - a) =
        r' * ((m / log m) * efamily.dens m ((m / log m) * (r' * y - a') - m * (log m - log (log m))))
      have e1 : r' * (m / log m) = r := by rw [hr']; field_simp
      have e2 : m / log m * (r' * y - a') - m * (log m - log (log m)) = r * y - a := by
        rw [mul_sub, ← mul_assoc, mul_comm (m / log m) r', e1, ha', mul_div_cancel₀ _ hs.ne']; ring
      rw [e2, ← mul_assoc, e1]
    rw [e]
    rcases expow_beyond hL h hi hj hql hli hqj hν hνn hE hmL (div_pos hr hs) a' with ⟨hn, hle⟩ | hle
    · exact hle.trans (first _ _ hn)
    · exact hle.trans second

/-- What is known of the limit laws: the member `g` is no lower than any under which the data are possible. -/
def AboveLimits (rows : List Row) (g : ℝ → ℝ) : Prop :=
  ∀ r, 0 < r → ∀ a, (PossibleD rows (Surpyval.LargerFamiliesGammaLimits.powerLaw a r) →
      logLik rows (Surpyval.LargerFamiliesGammaLimits.powerLaw a r) ≤ logLik rows g) ∧
    (PossibleD rows (Surpyval.LargerFamiliesExpoLimits.frechetLaw r a) → logLik rows (Surpyval.LargerFamiliesExpoLimits.frechetLaw r a) ≤ logLik rows g)

/-- **Theorem 11**, second half: a member that is no lower than both limit laws, and than `V` where every row is one-sided, shows that there is a
best answer. -/
theorem expow_exists (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) {g : ℝ → ℝ} (hg : g ∈ EW)
    (hlim : AboveLimits rows g)
    (hV : (∃ row ∈ rows, Surpyval.LargerFamiliesBounded.Near row.known) ∨ OneSided rows ∧ level rows ≤ logLik rows g) :
    ∃ g, IsBest EW rows g := by
  rcases hV with hn | ⟨hs, hV⟩
  · exact (Surpyval.LargerFamiliesExpoLimits.ew_best_iff h hno hn).2 ⟨g, hg, hlim⟩
  · exact Surpyval.LargerFamiliesMeans.ew_best_one_sided h hs hno hg hV hlim

end Surpyval.LargerFamiliesExpoCeiling

#print axioms Surpyval.LargerFamiliesExpoCeiling.expow_ceiling
#print axioms Surpyval.LargerFamiliesExpoCeiling.expow_exists
