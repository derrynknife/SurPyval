import SurpyvalProofs.LargerFamiliesExpoStep
import SurpyvalProofs.LargerFamiliesLocal
import SurpyvalProofs.LargerFamiliesExpoLimits

/-!
**Theorem 9** of larger_families.rst: how much the best log-likelihood of the ExpoWeibull at the shape `μ ≥ 1` bends in `μ`.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesExpoWeibull Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesExpoSecond
open Surpyval.LargerFamiliesExpoStep Surpyval.LargerFamiliesLocal Surpyval.LargerFamiliesBounded Surpyval.LargerFamiliesLaws
open Surpyval.LargerFamiliesDensity Surpyval.LargerFamiliesOneAge

namespace Surpyval.LargerFamiliesExpoProfile

/-! ## The peak, and the bound from one shape to one close to it -/

/-- The place of the highest density. -/
lemma exists_top {m : ℝ} (hm : 1 ≤ m) : ∃ v, 1 ≤ v ∧ rise m v = 0 := by
  have cont : ContinuousOn (rise m) (Icc 1 m) := by
    have hd : ContinuousOn (fun x : ℝ => exp x - 1) (Icc 1 m) := (continuous_exp.sub continuous_const).continuousOn
    have h : ContinuousOn (fun x : ℝ => x / (exp x - 1)) (Icc 1 m) :=
      continuousOn_id.div hd fun x hx => (exp_gap (show 0 < x by linarith [hx.1])).ne'
    have h' : ContinuousOn (fun x : ℝ => (m - 1) * (x / (exp x - 1))) (Icc 1 m) := continuousOn_const.mul h
    exact (h'.add continuousOn_const).sub continuousOn_id
  have h1 : 0 ≤ rise m 1 := by
    have := mul_nonneg (sub_nonneg.2 hm) (kap_pos one_pos).le
    rw [rise]; linarith
  have h2 : rise m m ≤ 0 := by
    have := mul_le_mul_of_nonneg_left (kap_lt_one (show 0 < m by linarith)).le (sub_nonneg.2 hm)
    rw [rise]; linarith
  obtain ⟨v, hv, h0⟩ := intermediate_value_Icc' hm cont (show (0 : ℝ) ∈ Icc _ _ from ⟨h2, h1⟩)
  exact ⟨v, hv.1, h0⟩

/-- It moves to the right with the shape, and not by more. -/
lemma top_moves {m n v w : ℝ} (hm : 1 ≤ m) (hmn : m ≤ n) (hv : 1 ≤ v) (hw : 1 ≤ w) (h1 : rise m v = 0) (h2 : rise n w = 0) :
    0 ≤ log w - log v ∧ log w - log v ≤ n - m := by
  have hv0 : 0 < v := by linarith
  have hw0 : 0 < w := by linarith
  rw [rise] at h1 h2
  have hvw : v ≤ w := by
    by_contra! h
    have a := mul_le_mul_of_nonneg_left (kap_anti hw0 h.le) (sub_nonneg.2 hm)
    have b := mul_le_mul_of_nonneg_right (sub_le_sub_right hmn 1) (kap_pos hw0).le
    linarith
  have hd : w - v ≤ n - m := by
    have a := mul_le_mul_of_nonneg_left (kap_anti hv0 hvw) (sub_nonneg.2 hm)
    have b := mul_le_mul_of_nonneg_left (kap_lt_one hw0).le (sub_nonneg.2 hmn)
    linarith
  refine ⟨sub_nonneg.2 (log_le_log hv0 hvw), ?_⟩
  rw [← log_div hw0.ne' hv0.ne']
  have := log_le_sub_one_of_pos (div_pos hw0 hv0)
  have e : w / v - 1 = (w - v) / v := by field_simp
  have : (w - v) / v ≤ w - v := div_le_self (by linarith) hv
  linarith

/-- The bound of a path from `m₁` to `m₂`, with one `p` and one `z₀` for all shapes between. -/
lemma core_near {m₁ m₂ v : ℝ} (h1 : 1 ≤ m₁) (h12 : m₁ ≤ m₂) (hv : 1 ≤ v) (h0 : rise m₁ v = 0) :
    Core m₁ m₂ (1 / 2 + log m₂ / 4) (log v) (1 + (1 / 2 + log m₂ / 4) + (1 / 2 + log m₂ / 4) * ((m₂ - m₁) * m₂)) := by
  intro m hm z
  have hm1 : 1 ≤ m := h1.trans hm.1
  obtain ⟨w, hw, hw0⟩ := exists_top hm1
  obtain ⟨a1, a2⟩ := top_moves h1 hm.1 hv hw h0 hw0
  have hz := exp_pos z
  have hw' : 0 < w := by linarith
  have core := expoweibull_second_core hm1 hw' hw0 hz
  rw [log_exp] at core
  set P := 1 / 2 + log m₂ / 4 with hP
  have hP0 : 0 ≤ P := by have := log_nonneg (h1.trans h12); positivity
  have hp : 1 / 2 + log m / 4 ≤ P := by have := log_le_log (by linarith) hm.2; linarith
  set f := rise m (exp z) with hf
  -- the slope is of the other sign than the distance from the top
  have sign : (z - log w) * f ≤ 0 := by
    have hr : rise m w = 0 := hw0
    rw [rise] at hr
    rcases le_total (log w) z with h | h
    · have hle : w ≤ exp z := (log_le_iff_le_exp hw').1 h
      have a := mul_le_mul_of_nonneg_left (kap_anti hw' hle) (sub_nonneg.2 hm1)
      exact mul_nonpos_of_nonneg_of_nonpos (by linarith) (by rw [hf, rise]; linarith)
    · have hle : exp z ≤ w := (le_log_iff_exp_le hw').1 h
      have a := mul_le_mul_of_nonneg_left (kap_anti hz hle) (sub_nonneg.2 hm1)
      exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (by rw [hf, rise]; linarith)
  have hfm : f ≤ m₂ := by
    have a := mul_le_mul_of_nonneg_left (kap_lt_one hz).le (sub_nonneg.2 hm1)
    rw [hf, rise]; linarith [hm.2]
  have b1 : P * ((z - log w) * f) ≤ (1 / 2 + log m / 4) * ((z - log w) * f) := by nlinarith
  have b2 : (log w - log v) * f ≤ (m₂ - m₁) * m₂ := by
    have hm2 : 0 ≤ m₂ := by linarith
    rcases le_total 0 f with h | h
    · exact mul_le_mul (by linarith [hm.2]) hfm h (by linarith)
    · exact (mul_nonpos_of_nonneg_of_nonpos a1 h).trans (mul_nonneg (by linarith) hm2)
  have b3 := mul_le_mul_of_nonneg_left b2 hP0
  have e : P * (z - log v) * f = P * ((z - log w) * f) + P * ((log w - log v) * f) := by ring
  rw [e]
  linarith

/-! ## The best at a shape -/

/-- The log-likelihoods of the members with the shape `μ`. -/
def values (rows : List Row) (m : ℝ) : Set ℝ := {x | ∃ r > 0, ∃ a, x = lik rows m r a}

/-- `Λ(μ)`, the best over the spread and the place. -/
noncomputable def best (rows : List Row) (m : ℝ) : ℝ := sSup (values rows m)

lemma values_nonempty (rows : List Row) (m : ℝ) : (values rows m).Nonempty := ⟨_, 1, one_pos, 0, rfl⟩

/-- If no age explains every row, the log-likelihood is bounded, so `Λ` is a number at every shape. -/
theorem values_bounded {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) :
    ∃ B, ∀ m, 0 < m → ∀ x ∈ values rows m, x ≤ B := by
  obtain ⟨K, hK2, high⟩ := high_bound ew_laws h hno 0
  have hN := Surpyval.LargerFamiliesBounded.total_nonneg h
  refine ⟨total rows * log K, fun m hm x hx => ?_⟩
  obtain ⟨r, hr, a, rfl⟩ := hx
  have hK0 : 0 ≤ log K := log_nonneg (by linarith)
  rcases le_total 0 (lik rows m r a) with h0 | h0
  swap
  · exact h0.trans (mul_nonneg hN hK0)
  have hg := Surpyval.LargerFamiliesExpoLimits.mem_ew hm hr a
  obtain ⟨t, ht⟩ := Surpyval.LargerFamiliesExpoLimits.ew_peak hg
  have hKt := high _ hg h0 t ht
  rw [lik, logLik, total, ← List.sum_map_mul_right]
  refine List.sum_le_sum fun row hrow => mul_le_mul_of_nonneg_left ?_ (h row hrow).1.le
  exact log_le_log (lik_pos ht.pos ht.integrable (h row hrow)) ((lik_le ht row.known).trans (max_le hKt (by linarith)))

/-- What Theorem 9 needs of the data: the log-likelihood is bounded at each shape. -/
def Bdd (rows : List Row) : Prop := ∀ m, 1 ≤ m → BddAbove (values rows m)

/-- Between two shapes, with `N K log μ`. -/
lemma best_concave_near {m₁ m₂ p z₀ K : ℝ} (h1 : 1 ≤ m₁) (hp : 0 < p) (core : Core m₁ m₂ p z₀ K) {rows : List Row}
    (h : ∀ row ∈ rows, row.Legal) (hb : Bdd rows) : ConcaveOn ℝ (Icc m₁ m₂) fun m => best rows m + total rows * (K * log m) := by
  have key : ∀ x ∈ Icc m₁ m₂, ∀ y ∈ Icc m₁ m₂, x < y → ∀ s t : ℝ, 0 < s → 0 < t → s + t = 1 →
      s * (best rows x + total rows * (K * log x)) + t * (best rows y + total rows * (K * log y)) ≤
        best rows (s * x + t * y) + total rows * (K * log (s * x + t * y)) := by
    intro x hx y hy hxy s t hs ht hst
    have hx0 : 0 < x := by linarith [hx.1]
    have hq : 1 ≤ s * x + t * y := by nlinarith [hx.1, hy.1]
    have c : Core x y p z₀ K := fun m hm => core m ⟨hx.1.trans hm.1, hm.2.trans hy.2⟩
    have hxy' : ∀ X ∈ values rows x, ∀ Y ∈ values rows y, s * (X + total rows * (K * log x)) + t * (Y + total rows * (K * log y)) ≤
        best rows (s * x + t * y) + total rows * (K * log (s * x + t * y)) := by
      rintro _ ⟨r₁, hr₁, a₁, rfl⟩ _ ⟨r₂, hr₂, a₂, rfl⟩
      obtain ⟨r, hr, a, hle⟩ := step hx0 hxy hp c h hs ht hst hr₁ hr₂ a₁ a₂
      have : lik rows (s * x + t * y) r a ≤ best rows (s * x + t * y) := le_csSup (hb _ hq) ⟨r, hr, a, rfl⟩
      linarith
    set Z := best rows (s * x + t * y) + total rows * (K * log (s * x + t * y))
    have h2 : ∀ Y ∈ values rows y, best rows x ≤ (Z - t * (Y + total rows * (K * log y))) / s - total rows * (K * log x) := fun Y hY =>
      csSup_le (values_nonempty rows x) fun X hX => by
        have := hxy' X hX Y hY
        rw [le_sub_iff_add_le, le_div_iff₀ hs]; linarith
    have h3 : best rows y ≤ (Z - s * (best rows x + total rows * (K * log x))) / t - total rows * (K * log y) :=
      csSup_le (values_nonempty rows y) fun Y hY => by
        have := h2 Y hY
        rw [le_sub_iff_add_le, le_div_iff₀ hs] at this
        rw [le_sub_iff_add_le, le_div_iff₀ ht]; linarith
    rw [le_sub_iff_add_le, le_div_iff₀ ht] at h3
    linarith
  refine concaveOn_iff_pairwise_pos.2 ⟨convex_Icc _ _, fun x hx y hy hne s t hs ht hst => ?_⟩
  simp only [smul_eq_mul]
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · exact key x hx y hy hlt s t hs ht hst
  · have := key y hy x hx hgt t s ht hs (by linarith)
    rw [add_comm (t * y)] at this
    linarith

/-- `1.75 log μ + log² μ / 8`, whose second derivative is `-(1.5 + 0.25 log μ) / μ²`. -/
noncomputable def bent (m : ℝ) : ℝ := 7 / 4 * log m + log m ^ 2 / 8

lemma hasDeriv_bent {m : ℝ} (hm : 0 < m) : HasDerivAt bent ((7 / 4 + log m / 4) / m) m := by
  refine (((hasDerivAt_log hm.ne').const_mul (7 / 4)).add (((hasDerivAt_log hm.ne').pow 2).div_const 8)).congr_deriv ?_
  push_cast; field_simp; ring

lemma hasDeriv_bent2 {m : ℝ} (hm : 0 < m) : HasDerivAt (fun m => (7 / 4 + log m / 4) / m) (-((3 / 2 + 1 / 4 * log m) / m ^ 2)) m := by
  refine ((((hasDerivAt_log hm.ne').div_const 4).const_add (7 / 4)).div (hasDerivAt_id m) hm.ne').congr_deriv ?_
  simp only [id]; field_simp; ring

/-- **Theorem 9** of larger_families.rst. On `μ ≥ 1` the best log-likelihood `Λ(μ)` over the spread and the place is a concave function less
`N (1.75 log μ + log² μ / 8)`: it bends by at most `N (1.5 + 0.25 log μ) / μ²`, which is minus the second derivative of that
(`hasDeriv_bent`, `hasDeriv_bent2`). For every kind of row and any weights, if `Λ` is a number (`values_bounded`). The page has it for
`log μ ≤ 160`; that is not needed. -/
theorem expow_profile_bends {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hb : Bdd rows) :
    ConcaveOn ℝ (Ici 1) fun m => best rows m + total rows * bent m := by
  have hN := Surpyval.LargerFamiliesBounded.total_nonneg h
  set N := total rows with hNd
  -- with a little of a strictly concave function
  have little : ∀ e > 0, ConcaveOn ℝ (Ici 1) fun m => best rows m + N * bent m + e * log m := by
    intro e he
    refine concave_of_next (convex_Ici 1) fun x hx => ?_
    have hx : 1 ≤ x := hx
    set P := 1 / 2 + log (x + 1) / 4 with hP
    have hP0 : 0 < P := by have := log_nonneg (show 1 ≤ x + 1 by linarith); positivity
    set Q := 1 / 4 + P * (x + 1) with hQ
    have hQ0 : 0 < Q := by positivity
    set d := min 1 (e / (4 * (N + 1) * Q)) with hd
    have hd0 : 0 < d := lt_min one_pos (by positivity)
    have hd1 : d ≤ 1 := min_le_left _ _
    have hd2 : 4 * (N + 1) * Q * d ≤ e := by
      have : d ≤ e / (4 * (N + 1) * Q) := min_le_right _ _
      rw [le_div_iff₀ (by positivity)] at this; linarith
    set m₁ := max 1 (x - d) with hm₁
    set m₂ := x + d with hm₂
    have h1 : 1 ≤ m₁ := le_max_left _ _
    have h12 : m₁ < m₂ := max_lt (by linarith) (by linarith)
    have hlen : m₂ - m₁ ≤ 2 * d := by have := le_max_right 1 (x - d); linarith
    have hm2x : m₂ ≤ x + 1 := by linarith
    have set_eq : Ici 1 ∩ Icc (x - d) (x + d) = Icc m₁ m₂ := by
      ext y; simp only [mem_inter_iff, mem_Ici, mem_Icc, hm₁, max_le_iff]; tauto
    refine ⟨d, hd0, ?_⟩
    rw [set_eq]
    obtain ⟨v, hv, hv0⟩ := exists_top h1
    set p := 1 / 2 + log m₂ / 4 with hp
    have hm2 : 0 < m₂ := by linarith
    have hp0 : 0 < p := by have := log_nonneg (show 1 ≤ m₂ by linarith); positivity
    have hpP : p ≤ P := by have := log_le_log hm2 hm2x; linarith
    set K := 1 + p + p * ((m₂ - m₁) * m₂) with hK
    have conc := best_concave_near h1 hp0 (core_near h1 h12.le hv hv0) h hb
    -- what is left is strictly concave
    have rest : StrictConcaveOn ℝ (Icc m₁ m₂) fun m => N * (bent m - K * log m) + e * log m := by
      have pos : ∀ m ∈ Icc m₁ m₂, 0 < m := fun m hm => by linarith [hm.1]
      have g1 : ∀ m ∈ Icc m₁ m₂, HasDerivAt (fun m => N * (bent m - K * log m) + e * log m)
          (N * ((7 / 4 + log m / 4) / m - K * m⁻¹) + e * m⁻¹) m := fun m hm =>
        (((hasDeriv_bent (pos m hm)).sub ((hasDerivAt_log (pos m hm).ne').const_mul K)).const_mul N).add
          ((hasDerivAt_log (pos m hm).ne').const_mul e)
      have g2 : ∀ m ∈ Icc m₁ m₂, HasDerivAt (fun m => N * ((7 / 4 + log m / 4) / m - K * m⁻¹) + e * m⁻¹)
          (N * (-((3 / 2 + 1 / 4 * log m) / m ^ 2) - K * -(m ^ 2)⁻¹) + e * -(m ^ 2)⁻¹) m := fun m hm =>
        (((hasDeriv_bent2 (pos m hm)).sub ((hasDerivAt_inv (pos m hm).ne').const_mul K)).const_mul N).add
          ((hasDerivAt_inv (pos m hm).ne').const_mul e)
      have int : interior (Icc m₁ m₂) = Ioo m₁ m₂ := interior_Icc
      have d1 : ∀ m ∈ Ioo m₁ m₂, deriv (fun m => N * (bent m - K * log m) + e * log m) =ᶠ[𝓝 m]
          fun m => N * ((7 / 4 + log m / 4) / m - K * m⁻¹) + e * m⁻¹ := fun m hm =>
        eventually_of_mem (Ioo_mem_nhds hm.1 hm.2) fun u hu => (g1 u (Ioo_subset_Icc_self hu)).deriv
      refine strictConcaveOn_of_deriv2_neg (convex_Icc _ _) (fun m hm => (g1 m hm).continuousAt.continuousWithinAt) fun m hm => ?_
      rw [int] at hm
      have hm' := Ioo_subset_Icc_self hm
      have hm0 := pos m hm'
      simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id]
      rw [((g2 m hm').congr_of_eventuallyEq (d1 m hm)).deriv]
      -- `K - 3/2 - log m / 4 ≤ 2 d Q`
      have k1 : log m₂ - log m ≤ m₂ - m₁ := by
        rw [← log_div hm2.ne' hm0.ne']
        have a := log_le_sub_one_of_pos (div_pos hm2 hm0)
        have b : m₂ / m - 1 = (m₂ - m) / m := by field_simp
        have c : (m₂ - m) / m ≤ m₂ - m := div_le_self (by linarith [hm.2]) (by linarith [hm.1])
        linarith [hm.1]
      have k2 : p * ((m₂ - m₁) * m₂) ≤ P * (2 * d * (x + 1)) :=
        mul_le_mul hpP (mul_le_mul hlen hm2x hm2.le (by linarith)) (mul_nonneg (by linarith) hm2.le) hP0.le
      have k3 : K - 3 / 2 - 1 / 4 * log m ≤ 2 * d * Q := by
        have : 2 * d * Q = 2 * d / 4 + P * (2 * d * (x + 1)) := by rw [hQ]; ring
        rw [this]; linarith
      have k4 : N * (K - 3 / 2 - 1 / 4 * log m) ≤ N * (2 * d * Q) := mul_le_mul_of_nonneg_left k3 hN
      have k5 : N * (2 * d * Q) < e := by
        have : 0 < d * Q := by positivity
        nlinarith
      have e1 : N * (-((3 / 2 + 1 / 4 * log m) / m ^ 2) - K * -(m ^ 2)⁻¹) + e * -(m ^ 2)⁻¹ =
          (N * (K - 3 / 2 - 1 / 4 * log m) - e) / m ^ 2 := by field_simp; ring
      rw [e1]
      exact div_neg_of_neg_of_pos (by linarith) (by positivity)
    refine (conc.add_strictConcaveOn rest).congr fun m _ => ?_
    simp only [Pi.add_apply]; ring
  -- and none of it
  refine ⟨convex_Ici 1, fun x hx y hy s t hs ht hst => ?_⟩
  simp only [smul_eq_mul]
  set D := |log (s * x + t * y) - s * log x - t * log y| with hD
  have hD0 : 0 ≤ D := abs_nonneg _
  refine le_of_forall_pos_le_add fun e he => ?_
  have := (little (e / (D + 1)) (by positivity)).2 hx hy hs ht hst
  simp only [smul_eq_mul] at this
  have h2 : e / (D + 1) * (log (s * x + t * y) - s * log x - t * log y) ≤ e := by
    calc _ ≤ e / (D + 1) * (D + 1) := mul_le_mul_of_nonneg_left ((le_abs_self _).trans (by linarith)) (by positivity)
      _ = e := div_mul_cancel₀ e (by positivity)
  linarith

end Surpyval.LargerFamiliesExpoProfile

#print axioms Surpyval.LargerFamiliesExpoProfile.values_bounded
#print axioms Surpyval.LargerFamiliesExpoProfile.expow_profile_bends
