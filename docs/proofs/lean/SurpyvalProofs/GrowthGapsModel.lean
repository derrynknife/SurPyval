import Mathlib

/-!
# LittlewoodVerrall

The model of `docs/proofs/growth.rst`, Theorems 16 to 19a. `growth_gap_unbounded`: Theorem 16. `growth_gap_profile`: the log-likelihood in terms of `P`; `growth_gap_best_iff`: a best fit is a highest point of `P` over the triangle.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthGapsModel

/-- The gaps `t` between the failures, the time `since` the last one, and the place `g` of each gap between the first (0) and the one after the last failure (1). -/
structure GapData (ι : Type*) where
  t : ι → ℝ
  since : ℝ
  g : ι → ℝ
  first : ι

variable {ι : Type*} [Fintype ι] {D : GapData ι}

/-- There are two gaps at least, all above 0, and `g` is 0 for the first alone and below 1. -/
structure GapData.Legal (D : GapData ι) : Prop where
  t_pos : ∀ i, 0 < D.t i
  since_nonneg : 0 ≤ D.since
  g_first : D.g D.first = 0
  g_pos : ∀ i, i ≠ D.first → 0 < D.g i
  g_lt : ∀ i, D.g i < 1
  two : ∃ i, i ≠ D.first

/-- The gaps with the time since the last failure as one more, at the place 1. -/
def GapData.tt (D : GapData ι) : Option ι → ℝ
  | none => D.since
  | some i => D.t i

def GapData.gg (D : GapData ι) : Option ι → ℝ
  | none => 1
  | some i => D.g i

/-- `ψ` at the place `g`, linear from `p₀` to `p₁`. -/
def psi (p₀ p₁ g : ℝ) : ℝ := p₀ * (1 - g) + p₁ * g

/-- The log-likelihood: the density `α ψ ^ α / (t + ψ) ^ (α + 1)` for each gap, and the chance of none since the last failure. -/
noncomputable def gapLik (D : GapData ι) (α p₀ p₁ : ℝ) : ℝ :=
  ∑ i, (log α + α * log (psi p₀ p₁ (D.g i)) - (α + 1) * log (D.t i + psi p₀ p₁ (D.g i))) + α * (log (psi p₀ p₁ 1) - log (D.since + psi p₀ p₁ 1))

/-- `ψ` is above 0 at every gap and at the next one if it is at the two ends. -/
lemma psi_pos {p₀ p₁ g : ℝ} (h0 : 0 < p₀) (h1 : 0 < p₁) (g0 : 0 ≤ g) (g1 : g ≤ 1) : 0 < psi p₀ p₁ g := by
  unfold psi
  rcases g0.eq_or_lt with e | l
  · rw [← e]; simpa using h0
  · exact add_pos_of_nonneg_of_pos (mul_nonneg h0.le (by linarith)) (mul_pos h1 l)

/-- **Theorem 16** of growth.rst: if a gap is 0 the likelihood has no upper bound. (Here the gaps are 0 or above, and the places are any from 0 to 1.) -/
theorem growth_gap_unbounded (ht : ∀ i, 0 ≤ D.t i) (hs : 0 ≤ D.since) {k : ι} (hk : D.t k = 0) (M : ℝ) : ∃ α p₀ p₁, 0 < α ∧ 0 < p₀ ∧ 0 < p₁ ∧ M < gapLik D α p₀ p₁ := by
  classical
  set n : ℝ := (Fintype.card ι : ℝ) with hn
  have n0 : 0 ≤ n := Nat.cast_nonneg _
  set α : ℝ := 1 / (2 * (n + 1)) with hα
  have α0 : 0 < α := by positivity
  have αn : α * (n + 1) = 1 / 2 := by rw [hα]; field_simp
  -- a bound in `E = log (1 / ε)`
  set C := ∑ i, (log α - (α + 1) * log (1 + D.t i)) - α * log (1 + D.since) with hC
  have bound : ∀ E : ℝ, 0 ≤ E → C + E / 2 ≤ gapLik D α (exp (-E)) (exp (-E)) := fun E hE => by
    have c : ∀ g, psi (exp (-E)) (exp (-E)) g = exp (-E) := fun g => by unfold psi; ring
    have e1 : exp (-E) ≤ 1 := exp_le_one_iff.2 (by linarith)
    have e0 := exp_pos (-E)
    unfold gapLik
    simp only [c, log_exp]
    have up : ∀ s, 0 ≤ s → log (s + exp (-E)) ≤ log (1 + s) := fun s hs => log_le_log (by linarith) (by linarith)
    have each : ∀ i, (log α - (α + 1) * log (1 + D.t i)) - α * E + (if i = k then E else 0) ≤ log α + α * -E - (α + 1) * log (D.t i + exp (-E)) := fun i => by
      split_ifs with hi
      · subst hi; rw [hk, zero_add, log_exp, add_zero, log_one]; nlinarith
      · have := mul_le_mul_of_nonneg_left (up _ (ht i)) (show 0 ≤ α + 1 by linarith); linarith
    have s := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => each i
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const, Finset.sum_ite_eq' Finset.univ k, ite_eq_left (Finset.mem_univ k), Finset.card_univ, nsmul_eq_mul, ← hn] at s
    have l := mul_le_mul_of_nonneg_left (up _ hs) α0.le
    have : n * (α * E) + α * E = E / 2 := by rw [← add_one_mul, ← mul_assoc, mul_comm (n + 1), αn]; ring
    rw [hC]; linarith
  refine ⟨α, _, _, α0, exp_pos _, exp_pos _, lt_of_lt_of_le ?_ (bound (max 0 (2 * (M - C) + 1)) (le_max_left _ _))⟩
  have := le_max_right 0 (2 * (M - C) + 1)
  linarith

/-! ## `P` over the triangle -/

/-- A linear number of the place `x`: `m + x₂ u` with `m = x₀ (1 - g) + x₁ g`. -/
def ell (g u : ℝ) (x : ℝ × ℝ × ℝ) : ℝ := x.1 * (1 - g) + x.2.1 * g + x.2.2 * u

/-- `A` of the page. -/
noncomputable def gapA (D : GapData ι) (x : ℝ × ℝ × ℝ) : ℝ := ∑ i, ∫ u in (0:ℝ)..(D.tt i), (ell (D.gg i) u x)⁻¹

/-- The first sum of `P`. -/
noncomputable def gapF (D : GapData ι) (x : ℝ × ℝ × ℝ) : ℝ := -∑ i, log (ell (D.g i) (D.t i) x)

noncomputable def gapP (D : GapData ι) (x : ℝ × ℝ × ℝ) : ℝ := gapF D x - Fintype.card ι * log (gapA D x)

/-- The places of the models: the triangle without its edges. -/
def Models : Set (ℝ × ℝ × ℝ) := {x | 0 < x.1 ∧ 0 < x.2.1 ∧ 0 < x.2.2 ∧ x.1 + x.2.1 + x.2.2 = 1}

/-- The same gaps in units of `c`. -/
noncomputable def GapData.over (D : GapData ι) (c : ℝ) : GapData ι where
  t i := D.t i / c
  since := D.since / c
  g := D.g
  first := D.first

lemma over_legal (h : D.Legal) {c : ℝ} (hc : 0 < c) : (D.over c).Legal where
  t_pos i := div_pos (h.t_pos i) hc
  since_nonneg := div_nonneg h.since_nonneg hc.le
  g_first := h.g_first
  g_pos := h.g_pos
  g_lt := h.g_lt
  two := h.two

lemma g_nonneg (h : D.Legal) (i : ι) : 0 ≤ D.g i := by
  by_cases e : i = D.first
  · rw [e, h.g_first]
  · exact (h.g_pos i e).le

lemma gg_range (h : D.Legal) : ∀ i, 0 ≤ D.gg i ∧ D.gg i ≤ 1
  | none => ⟨zero_le_one, le_rfl⟩
  | some i => ⟨g_nonneg h i, (h.g_lt i).le⟩

lemma tt_nonneg (h : D.Legal) : ∀ i, 0 ≤ D.tt i
  | none => h.since_nonneg
  | some i => (h.t_pos i).le

lemma card_pos (_ : D.Legal) : (0:ℝ) < Fintype.card ι := by
  have : Nonempty ι := ⟨D.first⟩
  exact_mod_cast Fintype.card_pos

/-- `P` does not change where the place is multiplied by a number. -/
lemma gapP_scale {x : ℝ × ℝ × ℝ} (hA : 0 < gapA D x) (hF : ∀ i, 0 < ell (D.g i) (D.t i) x) {r : ℝ} (hr : 0 < r) : gapP D (r • x) = gapP D x := by
  have e : ∀ g u, ell g u (r • x) = r * ell g u x := fun g u => by simp only [ell, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  have a : gapA D (r • x) = r⁻¹ * gapA D x := by
    unfold gapA; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← intervalIntegral.integral_const_mul]
    simp only [e, mul_inv]
  have f : gapF D (r • x) = gapF D x - Fintype.card ι * log r := by
    unfold gapF
    simp only [e]
    rw [Finset.sum_congr rfl fun i _ => log_mul hr.ne' (hF i).ne', Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, Finset.card_univ]; ring
  unfold gapP
  rw [a, f, log_mul (inv_pos.2 hr).ne' hA.ne', log_inv]; ring

/-- An integral of the page. -/
lemma cell_int {m b s : ℝ} (hm : 0 < m) (hb : 0 < b) (hs : 0 ≤ s) : ∫ u in (0:ℝ)..s, (m + b * u)⁻¹ = log (1 + b * s / m) / b := by
  have d : ∀ u ∈ uIcc 0 s, HasDerivAt (fun u => log (m + b * u) / b) (m + b * u)⁻¹ u := fun u hu => by
    rw [uIcc_of_le hs] at hu
    have p : 0 < m + b * u := by have := mul_nonneg hb.le hu.1; linarith
    have := ((((hasDerivAt_id u).const_mul b).const_add m).log p.ne').div_const b
    refine this.congr_deriv ?_
    simp only [id]; field_simp
  have c : ContinuousOn (fun u => (m + b * u)⁻¹) (uIcc 0 s) := by
    have k : Continuous fun u : ℝ => m + b * u := by fun_prop
    refine k.continuousOn.inv₀ fun u hu => ?_
    rw [uIcc_of_le hs] at hu
    have := mul_nonneg hb.le hu.1
    exact (show 0 < m + b * u by linarith).ne'
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d c.intervalIntegrable, mul_zero, add_zero, ← sub_div, ← log_div (by have := mul_nonneg hb.le hs; linarith) hm.ne']
  congr 2; field_simp

/-- The sum of the logs over which `α` is `n`. -/
noncomputable def lamSum (D : GapData ι) (p₀ p₁ : ℝ) : ℝ := ∑ i, log (1 + D.tt i / psi p₀ p₁ (D.gg i))

lemma lamSum_pos (h : D.Legal) {p₀ p₁ : ℝ} (h0 : 0 < p₀) (h1 : 0 < p₁) : 0 < lamSum D p₀ p₁ := by
  refine Finset.sum_pos' (fun i _ => log_nonneg ?_) ⟨some D.first, Finset.mem_univ _, log_pos ?_⟩
  · have := div_nonneg (tt_nonneg h i) (psi_pos h0 h1 (gg_range h i).1 (gg_range h i).2).le; linarith
  · have := div_pos (h.t_pos D.first) (psi_pos h0 h1 (gg_range h (some D.first)).1 (gg_range h (some D.first)).2)
    show 1 < 1 + D.t D.first / _; linarith

/-- The log-likelihood of **LittlewoodVerrall** in growth.rst, in terms of `P`: with the times in units of `c`, `P` is the log-likelihood at the best `α`, which is `n` over the sum of the logs, but for a number; at any other `α` it is less. -/
theorem growth_gap_profile (h : D.Legal) {c α p₀ p₁ : ℝ} (hc : 0 < c) (hα : 0 < α) (h0 : 0 < p₀) (h1 : 0 < p₁) :
    gapLik D α p₀ p₁ = gapP (D.over c) (p₀, p₁, c) + Fintype.card ι * (log (Fintype.card ι) - 1 - log c) - Fintype.card ι * (α * lamSum D p₀ p₁ / Fintype.card ι - 1 - log (α * lamSum D p₀ p₁ / Fintype.card ι)) := by
  have n0 := card_pos h
  have L0 := lamSum_pos h h0 h1
  have pp := fun i => psi_pos h0 h1 (gg_range h i).1 (gg_range h i).2
  have a : gapA (D.over c) (p₀, p₁, c) = lamSum D p₀ p₁ / c := by
    unfold gapA lamSum; rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun i => ?_
    have e1 : (D.over c).gg i = D.gg i := by cases i <;> rfl
    have e2 : (D.over c).tt i = D.tt i / c := by cases i <;> rfl
    rw [e1, e2]
    intro _
    have := cell_int (pp i) hc (div_nonneg (tt_nonneg h i) hc.le)
    rw [mul_div_cancel₀ _ hc.ne'] at this
    exact this
  have f : gapF (D.over c) (p₀, p₁, c) = -∑ i, log (D.t i + psi p₀ p₁ (D.g i)) := by
    unfold gapF; congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1
    show p₀ * (1 - D.g i) + p₁ * D.g i + c * (D.t i / c) = _
    rw [mul_div_cancel₀ _ hc.ne']; unfold psi; ring
  have l : gapLik D α p₀ p₁ = Fintype.card ι * log α - α * lamSum D p₀ p₁ - ∑ i, log (D.t i + psi p₀ p₁ (D.g i)) := by
    have g : ∀ i, log (1 + D.tt i / psi p₀ p₁ (D.gg i)) = log (D.tt i + psi p₀ p₁ (D.gg i)) - log (psi p₀ p₁ (D.gg i)) := fun i => by
      have := pp i; have := tt_nonneg h i
      rw [← log_div (by linarith) (pp i).ne']; congr 1; field_simp; ring
    unfold gapLik lamSum
    simp only [g]
    rw [Fintype.sum_option]
    have k : ∀ i, log α + α * log (psi p₀ p₁ (D.g i)) - (α + 1) * log (D.t i + psi p₀ p₁ (D.g i)) = log α - α * (log (D.t i + psi p₀ p₁ (D.g i)) - log (psi p₀ p₁ (D.g i))) - log (D.t i + psi p₀ p₁ (D.g i)) := fun i => by ring
    simp only [k]
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, Finset.card_univ, ← Finset.mul_sum]
    simp only [GapData.tt, GapData.gg]; ring
  rw [l, gapP, a, f, log_div L0.ne' hc.ne', log_div (mul_pos hα L0).ne' n0.ne', log_mul hα.ne' L0.ne']
  field_simp; ring

/-- There is no more likely model. -/
def IsGapBest (D : GapData ι) (α p₀ p₁ : ℝ) : Prop := (0 < α ∧ 0 < p₀ ∧ 0 < p₁) ∧ ∀ α' p₀' p₁', 0 < α' → 0 < p₀' → 0 < p₁' → gapLik D α' p₀' p₁' ≤ gapLik D α p₀ p₁

/-- `P` has a highest point in the triangle. -/
def Highest (D : GapData ι) : Prop := ∃ x ∈ Models, ∀ y ∈ Models, gapP D y ≤ gapP D x

lemma model_parts (h : D.Legal) {x : ℝ × ℝ × ℝ} (h0 : 0 < x.1) (h1 : 0 < x.2.1) (h2 : 0 < x.2.2) : 0 < gapA D x ∧ ∀ i, 0 < ell (D.g i) (D.t i) x := by
  have pp := fun i => psi_pos h0 h1 (gg_range h i).1 (gg_range h i).2
  constructor
  · have v : ∀ i, ∫ u in (0:ℝ)..(D.tt i), (ell (D.gg i) u x)⁻¹ = log (1 + x.2.2 * D.tt i / psi x.1 x.2.1 (D.gg i)) / x.2.2 := fun i => cell_int (pp i) h2 (tt_nonneg h i)
    unfold gapA
    simp only [v]
    refine Finset.sum_pos' (fun i _ => div_nonneg (log_nonneg ?_) h2.le) ⟨some D.first, Finset.mem_univ _, div_pos (log_pos ?_) h2⟩
    · have := div_nonneg (mul_nonneg h2.le (tt_nonneg h i)) (pp i).le; linarith
    · have p : 0 < D.tt (some D.first) := h.t_pos D.first
      have := div_pos (mul_pos h2 p) (pp (some D.first)); linarith
  · exact fun i => add_pos (pp (some i)) (mul_pos h2 (h.t_pos i))

/-- **There is a best fit exactly if `P` has a highest point in the triangle**, in any unit `c` of the time. -/
theorem growth_gap_best_iff (h : D.Legal) {c : ℝ} (hc : 0 < c) : (∃ α p₀ p₁, IsGapBest D α p₀ p₁) ↔ Highest (D.over c) := by
  have n0 := card_pos h
  have h' := over_legal h hc
  -- the place of a model, in the triangle
  have norm : ∀ {p₀ p₁ : ℝ}, 0 < p₀ → 0 < p₁ → ((p₀ + p₁ + c)⁻¹ • ((p₀, p₁, c) : ℝ × ℝ × ℝ)) ∈ Models ∧ gapP (D.over c) ((p₀ + p₁ + c)⁻¹ • ((p₀, p₁, c) : ℝ × ℝ × ℝ)) = gapP (D.over c) (p₀, p₁, c) := fun {p₀ p₁} h0 h1 => by
    have s : 0 < p₀ + p₁ + c := by positivity
    have s' := inv_pos.2 s
    obtain ⟨a, f⟩ := model_parts h' (x := (p₀, p₁, c)) h0 h1 hc
    refine ⟨⟨mul_pos s' h0, mul_pos s' h1, mul_pos s' hc, ?_⟩, gapP_scale a f s'⟩
    simp only [Prod.smul_mk, smul_eq_mul]; field_simp
  have best : ∀ {ρ : ℝ}, 0 < ρ → 0 ≤ ρ - 1 - log ρ := fun hρ => by linarith [log_le_sub_one_of_pos hρ]
  constructor
  · rintro ⟨α, p₀, p₁, ⟨hα, h0, h1⟩, hb⟩
    refine ⟨_, (norm h0 h1).1, fun y ⟨y0, y1, y2, _⟩ => ?_⟩
    rw [(norm h0 h1).2]
    -- the model at `y`
    have q0 := mul_pos (div_pos hc y2) y0
    have q1 := mul_pos (div_pos hc y2) y1
    have L := lamSum_pos h q0 q1
    have b := hb (Fintype.card ι / lamSum D (c / y.2.2 * y.1) (c / y.2.2 * y.2.1)) _ _ (div_pos n0 L) q0 q1
    rw [growth_gap_profile h hc (div_pos n0 L) q0 q1, growth_gap_profile h hc hα h0 h1, div_mul_cancel₀ _ L.ne', div_self n0.ne', log_one] at b
    have e : ((c / y.2.2 * y.1, c / y.2.2 * y.2.1, c) : ℝ × ℝ × ℝ) = (c / y.2.2) • y := by
      ext
      · rfl
      · rfl
      · show c = c / y.2.2 * y.2.2; rw [div_mul_cancel₀ _ y2.ne']
    obtain ⟨a, f⟩ := model_parts h' y0 y1 y2
    rw [e, gapP_scale a f (div_pos hc y2)] at b
    have := mul_nonneg n0.le (best (div_pos (mul_pos hα (lamSum_pos h h0 h1)) n0))
    linarith
  · rintro ⟨x, ⟨x0, x1, x2, _⟩, hb⟩
    have q0 := mul_pos (div_pos hc x2) x0
    have q1 := mul_pos (div_pos hc x2) x1
    have L := lamSum_pos h q0 q1
    refine ⟨Fintype.card ι / lamSum D (c / x.2.2 * x.1) (c / x.2.2 * x.2.1), _, _, ⟨div_pos n0 L, q0, q1⟩, fun α p₀ p₁ hα h0 h1 => ?_⟩
    rw [growth_gap_profile h hc (div_pos n0 L) q0 q1, growth_gap_profile h hc hα h0 h1, div_mul_cancel₀ _ L.ne', div_self n0.ne', log_one]
    have e : ((c / x.2.2 * x.1, c / x.2.2 * x.2.1, c) : ℝ × ℝ × ℝ) = (c / x.2.2) • x := by
      ext
      · rfl
      · rfl
      · show c = c / x.2.2 * x.2.2; rw [div_mul_cancel₀ _ x2.ne']
    obtain ⟨a, f⟩ := model_parts h' x0 x1 x2
    rw [e, gapP_scale a f (div_pos hc x2)]
    have := hb _ (norm h0 h1).1
    rw [(norm h0 h1).2] at this
    have := mul_nonneg n0.le (best (div_pos (mul_pos hα (lamSum_pos h h0 h1)) n0))
    linarith

#print axioms growth_gap_unbounded
#print axioms growth_gap_profile
#print axioms growth_gap_best_iff

end Surpyval.GrowthGapsModel
