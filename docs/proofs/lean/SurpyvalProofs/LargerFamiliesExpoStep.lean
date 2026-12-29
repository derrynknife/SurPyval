import SurpyvalProofs.LargerFamiliesExpoPaths
import SurpyvalProofs.LargerFamiliesOneAge

/-!
Theorem 9 of larger_families.rst, from one member to another: between two members with the shapes `m₁ < m₂` there is, at every shape between,
one whose log-likelihood is no lower than the line between theirs but for `N K log μ`, where `K / μ²` bounds how the log density bends.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesExpoWeibull Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesPrekopa
open Surpyval.LargerFamiliesExpoPaths Surpyval.LargerFamiliesOneAge

namespace Surpyval.LargerFamiliesExpoStep

/-! ## The weights -/

lemma powers_lt {x y α β : ℝ} (hx : 0 < x) (hxy : x < y) (hαβ : β < α) : x ^ α * y ^ β < x ^ β * y ^ α := by
  have hy : 0 < y := hx.trans hxy
  have e1 : x ^ α = x ^ β * x ^ (α - β) := by rw [← rpow_add hx]; ring_nf
  have e2 : y ^ α = y ^ β * y ^ (α - β) := by rw [← rpow_add hy]; ring_nf
  have h := rpow_lt_rpow hx.le hxy (sub_pos.2 hαβ)
  have h1 := rpow_pos_of_pos hx β
  have h2 := rpow_pos_of_pos hy β
  rw [e1, e2]
  nlinarith [mul_lt_mul_of_pos_left h (mul_pos h1 h2)]

/-- What the member at `m₁` weighs at `m`, and what the one at `m₂`. -/
noncomputable def wL (α β m₁ m₂ m : ℝ) : ℝ := (m ^ β * m₂ ^ α - m ^ α * m₂ ^ β) / (m₁ ^ β * m₂ ^ α - m₁ ^ α * m₂ ^ β)
noncomputable def wR (α β m₁ m₂ m : ℝ) : ℝ := (m₁ ^ β * m ^ α - m₁ ^ α * m ^ β) / (m₁ ^ β * m₂ ^ α - m₁ ^ α * m₂ ^ β)

variable {α β m₁ m₂ : ℝ}

lemma gap_pos (h1 : 0 < m₁) (h12 : m₁ < m₂) (hαβ : β < α) : 0 < m₁ ^ β * m₂ ^ α - m₁ ^ α * m₂ ^ β := sub_pos.2 (powers_lt h1 h12 hαβ)

lemma weights_pos (h1 : 0 < m₁) (h12 : m₁ < m₂) (hαβ : β < α) {m : ℝ} (hm : m ∈ Icc m₁ m₂) :
    0 ≤ wL α β m₁ m₂ m ∧ 0 ≤ wR α β m₁ m₂ m ∧ (m < m₂ → 0 < wL α β m₁ m₂ m) ∧ (m₁ < m → 0 < wR α β m₁ m₂ m) := by
  have hg := gap_pos h1 h12 hαβ
  have h0 : 0 < m := h1.trans_le hm.1
  have a : m < m₂ → 0 < wL α β m₁ m₂ m := fun h => div_pos (sub_pos.2 (powers_lt h0 h hαβ)) hg
  have b : m₁ < m → 0 < wR α β m₁ m₂ m := fun h => div_pos (sub_pos.2 (powers_lt h1 h hαβ)) hg
  refine ⟨?_, ?_, a, b⟩
  · rcases hm.2.eq_or_lt with h | h
    · rw [wL, h]; simp [mul_comm]
    · exact (a h).le
  · rcases hm.1.eq_or_lt with h | h
    · rw [wR, ← h]; simp [mul_comm]
    · exact (b h).le

/-- The solution that is `x` at `m₁` and `y` at `m₂`. -/
lemma sol_through (h1 : 0 < m₁) (h12 : m₁ < m₂) (hαβ : β < α) (x y : ℝ) : ∃ c e, ∀ m, sol α β c e m = wL α β m₁ m₂ m * x + wR α β m₁ m₂ m * y := by
  have hg := (gap_pos h1 h12 hαβ).ne'
  refine ⟨(m₁ ^ β * y - m₂ ^ β * x) / (m₁ ^ β * m₂ ^ α - m₁ ^ α * m₂ ^ β), (m₂ ^ α * x - m₁ ^ α * y) / (m₁ ^ β * m₂ ^ α - m₁ ^ α * m₂ ^ β),
    fun m => ?_⟩
  rw [sol, wL, wR]; field_simp; ring

lemma weights_ends (h1 : 0 < m₁) (h12 : m₁ < m₂) (hαβ : β < α) :
    wL α β m₁ m₂ m₁ = 1 ∧ wR α β m₁ m₂ m₁ = 0 ∧ wL α β m₁ m₂ m₂ = 0 ∧ wR α β m₁ m₂ m₂ = 1 := by
  have hg := (gap_pos h1 h12 hαβ).ne'
  refine ⟨div_self hg, ?_, ?_, div_self hg⟩
  · rw [wR]; simp [mul_comm]
  · rw [wL]; simp [mul_comm]

/-- What bounds the bending of the log density along a path, from `m₁` to `m₂`. -/
def Core (m₁ m₂ p z₀ K : ℝ) : Prop :=
  ∀ m ∈ Icc m₁ m₂, ∀ z, cee (exp z) ^ 2 / bend m (exp z) + p * (z - z₀) * rise m (exp z) + p ≤ K

variable {p z₀ K : ℝ}

/-- One place of the log age: at `q = s m₁ + t m₂` the log density with the log of the spread is no lower than the line, but for `K log μ`. -/
lemma point (h1 : 0 < m₁) (h12 : m₁ < m₂) (hαβ : β < α) (hα : α ^ 2 + α = p) (hβ : β ^ 2 + β = p) (core : Core m₁ m₂ p z₀ K)
    {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) {x y j k : ℝ} (hj : 0 < j) (hk : 0 < k) :
    s * (log j + Phi m₁ x + K * log m₁) + t * (log k + Phi m₂ y + K * log m₂) ≤
      log (wL α β m₁ m₂ (s * m₁ + t * m₂) * j + wR α β m₁ m₂ (s * m₁ + t * m₂) * k) +
        Phi (s * m₁ + t * m₂) (z₀ + (wL α β m₁ m₂ (s * m₁ + t * m₂) * (x - z₀) + wR α β m₁ m₂ (s * m₁ + t * m₂) * (y - z₀))) +
        K * log (s * m₁ + t * m₂) := by
  obtain ⟨c, e, hce⟩ := sol_through h1 h12 hαβ (x - z₀) (y - z₀)
  obtain ⟨c', e', hce'⟩ := sol_through h1 h12 hαβ j k
  have hJ : ∀ m ∈ Icc m₁ m₂, 0 < sol α β c' e' m := by
    intro m hm
    obtain ⟨a1, a2, a3, a4⟩ := weights_pos h1 h12 hαβ hm
    rw [hce']
    rcases hm.2.eq_or_lt with h | h
    · exact add_pos_of_nonneg_of_pos (mul_nonneg a1 hj.le) (mul_pos (a4 (h ▸ h12)) hk)
    · exact add_pos_of_pos_of_nonneg (mul_pos (a3 h) hj) (mul_nonneg a2 hk.le)
  have h := (path_concave h1 hα hβ core c e c' e' hJ).2 (left_mem_Icc.2 h12.le) (right_mem_Icc.2 h12.le) hs.le ht.le hst
  obtain ⟨b1, b2, b3, b4⟩ := weights_ends h1 h12 hαβ
  simp only [hce, hce', b1, b2, b3, b4, smul_eq_mul, one_mul, zero_mul, add_zero, zero_add] at h
  have e1 : z₀ + (x - z₀) = x := by ring
  have e2 : z₀ + (y - z₀) = y := by ring
  rwa [e1, e2] at h

/-! ## Members by the place `z` -/

lemma Phi_eq (m z : ℝ) (hm : 0 < m) : Phi m z = log m + (m * log m - m) + epsi (m, m * z - m * log m) := by
  have e : (m * z - m * log m) / m + log m = z := by field_simp; ring
  simp only [epsi, e, Phi]; ring

lemma Phi_concave {m : ℝ} (hm : 0 < m) : ConcaveOn ℝ univ (Phi m) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have h := (epsi_shape hm).2 (mem_univ (m * x - m * log m)) (mem_univ (m * y - m * log m)) ha hb hab
  simp only [smul_eq_mul] at h ⊢
  have e : a * (m * x - m * log m) + b * (m * y - m * log m) = m * (a * x + b * y) - m * log m := by
    linear_combination (-(m * log m)) * hab
  rw [e] at h
  rw [Phi_eq m x hm, Phi_eq m y hm, Phi_eq m _ hm]
  have e2 : (a + b) * (log m + (m * log m - m)) = log m + (m * log m - m) := by rw [hab, one_mul]
  linarith

lemma Phi_integrable {m : ℝ} (hm : 0 < m) : Integrable fun z => exp (Phi m z) := by
  have h := (((epsi_integrable hm).comp_sub_right (m * log m)).comp_mul_left' hm.ne').const_mul (exp (log m + (m * log m - m)))
  refine h.congr (.of_forall fun z => ?_)
  simp only [Phi_eq m z hm, exp_add]

lemma Phi_bounded {m : ℝ} (hm : 0 < m) (z : ℝ) : exp (Phi m z) ≤ m := by
  rw [Phi_eq m z hm, add_assoc, exp_add, exp_log hm, exp_add]
  refine mul_le_of_le_one_right hm.le ?_
  calc exp (m * log m - m) * exp (epsi (m, m * z - m * log m)) ≤ exp (m * log m - m) * exp (-(m * log m - m)) :=
        mul_le_mul_of_nonneg_left (epsi_bounded hm _) (exp_pos _).le
    _ = 1 := by rw [← exp_add]; simp

/-- The member `(μ, ρ, a)` by the place `z = A y + b`: `A = ρ / μ` and `b = log μ - a / μ`. -/
lemma member_z {m : ℝ} (hm : 0 < m) (A b : ℝ) :
    placed (efamily.dens m) (m * A) (m * (log m - b)) = placed (fun z => exp (Phi m z)) A (-b) := by
  ext y
  simp only [placed, Family.dens]
  rw [Phi_eq m _ hm, add_assoc (log m), exp_add (log m), exp_log hm]
  have e : m * A * y - m * (log m - b) = m * (A * y - -b) - m * log m := by ring
  rw [e]
  show m * A * exp (m * log m - m + epsi _) = _
  ring

lemma member_z' {m : ℝ} (hm : 0 < m) (r a : ℝ) :
    placed (efamily.dens m) r a = placed (fun z => exp (Phi m z)) (r / m) (-(log m - a / m)) := by
  rw [← member_z hm]; congr 1 <;> field_simp
  ring

/-- The log density of `z` within a range of the ages. -/
noncomputable def ranged (S : Set ℝ) (m A b : ℝ) : ℝ → ℝ := indicator {z | (z + -b) / A ∈ S} fun z => exp (Phi m z)

lemma ranged_in {S : Set ℝ} {m A b z : ℝ} (h : (z + -b) / A ∈ S) : ranged S m A b z = exp (Phi m z) :=
  indicator_of_mem (show z ∈ {z | (z + -b) / A ∈ S} from h) _

lemma ranged_out {S : Set ℝ} {m A b z : ℝ} (h : (z + -b) / A ∉ S) : ranged S m A b z = 0 :=
  indicator_of_notMem (show z ∉ {z | (z + -b) / A ∈ S} from h) _

lemma ranged_nonneg (S : Set ℝ) (m A b z : ℝ) : 0 ≤ ranged S m A b z := indicator_nonneg (fun _ _ => (exp_pos _).le) _

lemma ranged_logConcave {S : Set ℝ} (hS : Convex ℝ S) {m A : ℝ} (hm : 0 < m) (b : ℝ) : LogConcave (ranged S m A b) := by
  refine ⟨ranged_nonneg S m A b, fun x y s t hs ht hst => ?_⟩
  by_cases hx : (x + -b) / A ∈ S
  swap
  · rw [ranged_out hx, zero_rpow hs.ne', zero_mul]; exact ranged_nonneg S m A b _
  by_cases hy : (y + -b) / A ∈ S
  swap
  · rw [ranged_out hy, zero_rpow ht.ne', mul_zero]; exact ranged_nonneg S m A b _
  have hxy : (s • x + t • y + -b) / A ∈ S := by
    have := hS hx hy hs.le ht.le hst
    convert this using 1
    simp only [smul_eq_mul]
    have : (s * x + t * y + -b) = s * (x + -b) + t * (y + -b) := by linear_combination b * hst
    rw [this]; ring
  rw [ranged_in hx, ranged_in hy, ranged_in hxy, ← exp_mul, ← exp_mul, ← exp_add, exp_le_exp]
  have := (Phi_concave hm).2 (mem_univ x) (mem_univ y) hs.le ht.le hst
  simp only [smul_eq_mul] at this ⊢
  linarith

lemma ranged_integrable {S : Set ℝ} (hS : Convex ℝ S) {m : ℝ} (hm : 0 < m) (A b : ℝ) : Integrable (ranged S m A b) :=
  (Phi_integrable hm).indicator (measurable_allowed hS.ordConnected.measurableSet _ _)

lemma ranged_bdd (S : Set ℝ) {m : ℝ} (hm : 0 < m) (A b : ℝ) : BddAbove (range (ranged S m A b)) := by
  refine ⟨m, ?_⟩
  rintro _ ⟨z, rfl⟩
  unfold ranged indicator; split_ifs
  · exact Phi_bounded hm z
  · exact hm.le

/-! ## One row, and all -/

/-- One row, with the weights of the path. -/
lemma row_step (h1 : 0 < m₁) (h12 : m₁ < m₂) (hαβ : β < α) (hα : α ^ 2 + α = p) (hβ : β ^ 2 + β = p) (core : Core m₁ m₂ p z₀ K)
    {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) {A₁ A₂ : ℝ} (hA₁ : 0 < A₁) (hA₂ : 0 < A₂) (b₁ b₂ : ℝ) {w v q : ℝ}
    (hq : q = s * m₁ + t * m₂) (hw : w = wL α β m₁ m₂ q) (hv : v = wR α β m₁ m₂ q) (known : Known)
    (l1 : 0 < known.lik (placed (fun z => exp (Phi m₁ z)) A₁ (-b₁))) (l2 : 0 < known.lik (placed (fun z => exp (Phi m₂ z)) A₂ (-b₂))) :
    s * (log (known.lik (placed (fun z => exp (Phi m₁ z)) A₁ (-b₁))) + K * log m₁) +
        t * (log (known.lik (placed (fun z => exp (Phi m₂ z)) A₂ (-b₂))) + K * log m₂) ≤
      log (known.lik (placed (fun z => exp (Phi q z)) (w * A₁ + v * A₂) (-(z₀ + (w * (b₁ - z₀) + v * (b₂ - z₀)))))) + K * log q := by
  have hqm : q ∈ Ioo m₁ m₂ := by rw [hq]; constructor <;> nlinarith
  have h2 : 0 < m₂ := h1.trans h12
  have h0 : 0 < q := h1.trans hqm.1
  obtain ⟨-, -, a3, a4⟩ := weights_pos h1 h12 hαβ (Ioo_subset_Icc_self hqm)
  have hw0 : 0 < w := hw ▸ a3 hqm.2
  have hv0 : 0 < v := hv ▸ a4 hqm.1
  have hA : 0 < w * A₁ + v * A₂ := by positivity
  have pt := @point α β m₁ m₂ p z₀ K h1 h12 hαβ hα hβ core s t hs ht hst
  rw [← hq, ← hw, ← hv] at pt
  have ranges : ∀ S : Set ℝ, Convex ℝ S → 0 < ∫ y in S, placed (fun z => exp (Phi m₁ z)) A₁ (-b₁) y →
      0 < ∫ y in S, placed (fun z => exp (Phi m₂ z)) A₂ (-b₂) y →
      s * (log (∫ y in S, placed (fun z => exp (Phi m₁ z)) A₁ (-b₁) y) + K * log m₁) +
        t * (log (∫ y in S, placed (fun z => exp (Phi m₂ z)) A₂ (-b₂) y) + K * log m₂) ≤
      log (∫ y in S, placed (fun z => exp (Phi q z)) (w * A₁ + v * A₂) (-(z₀ + (w * (b₁ - z₀) + v * (b₂ - z₀)))) y) + K * log q := by
    intro S hS p1 p2
    have hm := hS.ordConnected.measurableSet
    rw [integral_placed _ hA₁ _ hm] at p1 ⊢
    rw [integral_placed _ hA₂ _ hm] at p2 ⊢
    rw [integral_placed _ hA _ hm]
    set E := exp (s * (K * log m₁) + t * (K * log m₂) - K * log q) with hE
    have key := prekopa_weights (E := E) (c := z₀ - w * z₀ - v * z₀) (ranged_logConcave hS h1 b₁) (ranged_logConcave hS h2 b₂)
      (ranged_nonneg S q (w * A₁ + v * A₂) (z₀ + (w * (b₁ - z₀) + v * (b₂ - z₀)))) (ranged_bdd S h1 A₁ b₁) (ranged_bdd S h2 A₂ b₂)
      (ranged_integrable hS h1 A₁ b₁) (ranged_integrable hS h2 A₂ b₂) (ranged_integrable hS h0 _ _) hs ht hst hw0 hv0 (exp_pos _) ?_
    · have p1 : 0 < ∫ z, ranged S m₁ A₁ b₁ z := p1
      have p2 : 0 < ∫ z, ranged S m₂ A₂ b₂ z := p2
      have := log_le_log (by have := rpow_pos_of_pos p1 s; have := rpow_pos_of_pos p2 t; positivity) key
      rw [log_mul (exp_pos _).ne' (mul_pos (rpow_pos_of_pos p1 s) (rpow_pos_of_pos p2 t)).ne',
        log_mul (rpow_pos_of_pos p1 s).ne' (rpow_pos_of_pos p2 t).ne', log_rpow p1, log_rpow p2, log_exp] at this
      simp only [ranged] at this
      linarith
    · intro x y
      by_cases hx : (x + -b₁) / A₁ ∈ S
      swap
      · rw [ranged_out hx, zero_rpow hs.ne', zero_mul, mul_zero]; exact ranged_nonneg _ _ _ _ _
      by_cases hy : (y + -b₂) / A₂ ∈ S
      swap
      · rw [ranged_out hy, zero_rpow ht.ne', mul_zero, mul_zero]; exact ranged_nonneg _ _ _ _ _
      have hxy : (w * x + v * y + (z₀ - w * z₀ - v * z₀) + -(z₀ + (w * (b₁ - z₀) + v * (b₂ - z₀)))) / (w * A₁ + v * A₂) ∈ S := by
        have := hS hx hy (a := w * A₁ / (w * A₁ + v * A₂)) (b := v * A₂ / (w * A₁ + v * A₂)) (by positivity) (by positivity)
          (by rw [← add_div, div_self hA.ne'])
        convert this using 1
        simp only [smul_eq_mul]; field_simp; ring
      rw [ranged_in hx, ranged_in hy, ranged_in hxy, ← exp_mul, ← exp_mul, ← exp_add,
        rpow_def_of_pos (by positivity), rpow_def_of_pos (by positivity), ← exp_add, ← exp_add, ← exp_add, exp_le_exp]
      have h := pt (x := x) (y := y) (j := s / w) (k := t / v) (by positivity) (by positivity)
      have e1 : w * (s / w) + v * (t / v) = 1 := by field_simp; exact hst
      have e2 : z₀ + (w * (x - z₀) + v * (y - z₀)) = w * x + v * y + (z₀ - w * z₀ - v * z₀) := by ring
      rw [e1, log_one, e2] at h
      linarith
  match known with
  | .failedAt y =>
    show s * (log (A₁ * exp (Phi m₁ (A₁ * y - -b₁))) + _) + t * (log (A₂ * exp (Phi m₂ (A₂ * y - -b₂))) + _) ≤
      log ((w * A₁ + v * A₂) * exp (Phi q ((w * A₁ + v * A₂) * y - -(z₀ + (w * (b₁ - z₀) + v * (b₂ - z₀)))))) + _
    rw [log_mul hA₁.ne' (exp_pos _).ne', log_mul hA₂.ne' (exp_pos _).ne', log_mul hA.ne' (exp_pos _).ne', log_exp, log_exp, log_exp]
    have h := pt (x := A₁ * y - -b₁) (y := A₂ * y - -b₂) hA₁ hA₂
    have e : z₀ + (w * (A₁ * y - -b₁ - z₀) + v * (A₂ * y - -b₂ - z₀)) =
        (w * A₁ + v * A₂) * y - -(z₀ + (w * (b₁ - z₀) + v * (b₂ - z₀))) := by ring
    rwa [e] at h
  | .running y => exact ranges (Ici y) (convex_Ici y) l1 l2
  | .failedBy y => exact ranges (Iic y) (convex_Iic y) l1 l2
  | .failedBetween y z => exact ranges (Icc y z) (convex_Icc y z) l1 l2

/-- The log-likelihood of the member `(μ, ρ, a)`. -/
noncomputable def lik (rows : List Row) (m r a : ℝ) : ℝ := logLik rows (placed (efamily.dens m) r a)

lemma dens_facts {m : ℝ} (hm : 0 < m) {r : ℝ} (hr : 0 < r) (a : ℝ) :
    (∀ y, 0 < placed (efamily.dens m) r a y) ∧ Integrable (placed (efamily.dens m) r a) := by
  refine ⟨fun y => mul_pos hr (exp_pos _), ?_⟩
  have h : Integrable (efamily.dens m) := by
    have := (epsi_integrable hm).const_mul (exp (m * log m - m))
    refine this.congr (.of_forall fun u => ?_)
    show _ = exp (m * log m - m + epsi (m, u))
    rw [exp_add]
  exact ((h.comp_sub_right a).comp_mul_left' hr.ne').const_mul r

/-- **Between two members.** At every shape between `m₁` and `m₂` there is a member whose log-likelihood with `N K log μ` is no lower than the
line between those of the two. -/
theorem step (h1 : 0 < m₁) (h12 : m₁ < m₂) (hp : 0 < p) (core : Core m₁ m₂ p z₀ K) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) {r₁ r₂ : ℝ} (hr₁ : 0 < r₁) (hr₂ : 0 < r₂) (a₁ a₂ : ℝ) :
    ∃ r > 0, ∃ a, s * (lik rows m₁ r₁ a₁ + total rows * (K * log m₁)) + t * (lik rows m₂ r₂ a₂ + total rows * (K * log m₂)) ≤
      lik rows (s * m₁ + t * m₂) r a + total rows * (K * log (s * m₁ + t * m₂)) := by
  have h2 : 0 < m₂ := h1.trans h12
  -- the two powers
  obtain ⟨α, β, hαβ, hα, hβ⟩ : ∃ α β : ℝ, β < α ∧ α ^ 2 + α = p ∧ β ^ 2 + β = p := by
    have hd : √(1 + 4 * p) ^ 2 = 1 + 4 * p := sq_sqrt (by linarith)
    have hd0 : 0 < √(1 + 4 * p) := sqrt_pos.2 (by linarith)
    exact ⟨(-1 + √(1 + 4 * p)) / 2, (-1 - √(1 + 4 * p)) / 2, by linarith, by linear_combination hd / 4, by linear_combination hd / 4⟩
  obtain ⟨q, hq⟩ : ∃ q, q = s * m₁ + t * m₂ := ⟨_, rfl⟩
  have hqm : q ∈ Ioo m₁ m₂ := by rw [hq]; constructor <;> nlinarith
  have h0 : 0 < q := h1.trans hqm.1
  obtain ⟨-, -, a3, a4⟩ := weights_pos h1 h12 hαβ (Ioo_subset_Icc_self hqm)
  obtain ⟨w, hw⟩ : ∃ w, w = wL α β m₁ m₂ q := ⟨_, rfl⟩
  obtain ⟨v, hv⟩ : ∃ v, v = wR α β m₁ m₂ q := ⟨_, rfl⟩
  have hw0 : 0 < w := hw ▸ a3 hqm.2
  have hv0 : 0 < v := hv ▸ a4 hqm.1
  set A := w * (r₁ / m₁) + v * (r₂ / m₂) with hA
  set b := z₀ + (w * (log m₁ - a₁ / m₁ - z₀) + v * (log m₂ - a₂ / m₂ - z₀)) with hb
  have hA0 : 0 < A := by positivity
  refine ⟨q * A, by positivity, q * (log q - b), ?_⟩
  rw [← hq]
  have each : ∀ row ∈ rows, s * (row.n * (log (row.known.lik (placed (efamily.dens m₁) r₁ a₁)) + K * log m₁)) +
      t * (row.n * (log (row.known.lik (placed (efamily.dens m₂) r₂ a₂)) + K * log m₂)) ≤
      row.n * (log (row.known.lik (placed (efamily.dens q) (q * A) (q * (log q - b)))) + K * log q) := by
    intro row hrow
    have p1 := lik_pos (dens_facts h1 hr₁ a₁).1 (dens_facts h1 hr₁ a₁).2 (h row hrow)
    have p2 := lik_pos (dens_facts h2 hr₂ a₂).1 (dens_facts h2 hr₂ a₂).2 (h row hrow)
    rw [member_z' h1] at p1 ⊢
    rw [member_z' h2] at p2 ⊢
    rw [member_z h0]
    have := mul_le_mul_of_nonneg_left (row_step h1 h12 hαβ hα hβ core hs ht hst (div_pos hr₁ h1) (div_pos hr₂ h2) _ _ hq hw hv row.known p1 p2)
      (h row hrow).1.le
    refine le_trans (le_of_eq ?_) this
    ring
  have sum : ∀ m r a, lik rows m r a + total rows * (K * log m) =
      (rows.map fun row => row.n * (log (row.known.lik (placed (efamily.dens m) r a)) + K * log m)).sum := by
    intro m r a
    rw [lik, logLik, total, ← List.sum_map_mul_right, ← List.sum_map_add]
    exact congrArg List.sum (List.map_congr_left fun row _ => by ring)
  rw [sum, sum, sum, ← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
  exact List.sum_le_sum each

end Surpyval.LargerFamiliesExpoStep

#print axioms Surpyval.LargerFamiliesExpoStep.step
