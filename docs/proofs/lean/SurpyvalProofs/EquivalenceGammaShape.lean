import SurpyvalProofs.GammaDirectDigamma
import SurpyvalProofs.GeneralBest

/-!
# The shape of a Gamma at failures alone

`docs/proofs/equivalence_ageing.rst`, Theorems 3 and 5 and the Gamma's variant of Theorem 11. `rise α = α log α - α - log Γ(α)`; at failures alone, with the best scale, the log-likelihood is `N (rise α - α D)` and a constant, `D` the log of the mean age less the mean of the logs. `topOf D` is
its highest value over the shapes, the page's `G`.
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceGammaShape

open Surpyval.GammaDirectDigamma Surpyval.GeneralBest

/-- `α log α - α - log Γ(α)`. -/
noncomputable def rise (a : ℝ) : ℝ := a * log a - a - log (Gamma a)

lemma hasDerivAt_rise {a : ℝ} (ha : 0 < a) : HasDerivAt rise (gap a) a := by
  have h := ((((hasDerivAt_id a).mul (hasDerivAt_log ha.ne')).sub (hasDerivAt_id a))).sub (hasDerivAt_logGamma ha)
  refine h.congr_deriv ?_
  simp only [gap, id]; field_simp; ring

/-- It is strictly concave: its second slope is `1 / α - ψ'(α) < 0`. -/
lemma rise_strict : StrictConcaveOn ℝ (Ioi 0) rise := by
  refine strictConcaveOn_of_derivs (f' := gap) (f'' := fun a => -spread a / a ^ 2) (convex_Ioi 0) fun a (ha : 0 < a) => ⟨hasDerivAt_rise ha, hasDerivAt_gap ha, ?_⟩
  have := (spread_bounds ha).1
  exact div_neg_of_neg_of_pos (by linarith) (by positivity)

lemma gap_bounds {a : ℝ} (ha : 0 < a) : 1 / 2 * a⁻¹ < gap a ∧ gap a < a⁻¹ := by
  obtain ⟨h1, h2⟩ := beta_bounds ha
  have e : gap a = beta a * a⁻¹ := by simp only [gap, beta]; field_simp
  have hi := inv_pos.2 ha
  rw [e]; exact ⟨mul_lt_mul_of_pos_right h1 hi, by nlinarith⟩

lemma less_log {c : ℝ} {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) : ((∀ a, 0 < a → c * a⁻¹ ≤ gap a) → rise x - c * log x ≤ rise y - c * log y) ∧ ((∀ a, 0 < a → gap a ≤ c * a⁻¹) → rise y - c * log y ≤ rise x - c * log x) := by
  have d : ∀ a ∈ Ioi (0 : ℝ), HasDerivAt (fun a => rise a - c * log a) (gap a - c * a⁻¹) a := fun a ha => (hasDerivAt_rise ha).sub ((hasDerivAt_log (ne_of_gt ha)).const_mul c)
  have hc : ContinuousOn (fun a => rise a - c * log a) (Ioi 0) := fun a ha => (d a ha).continuousAt.continuousWithinAt
  have hy : 0 < y := hx.trans_le hxy
  constructor
  · intro h
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) hc (fun a ha => ?_) (fun a ha => ?_) hx hy hxy <;> rw [interior_Ioi] at ha
    · exact (d a ha).differentiableAt.differentiableWithinAt
    · rw [(d a ha).deriv]; linarith [h a ha]
  · intro h
    refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) hc (fun a ha => ?_) (fun a ha => ?_) hx hy hxy <;> rw [interior_Ioi] at ha
    · exact (d a ha).differentiableAt.differentiableWithinAt
    · rw [(d a ha).deriv]; linarith [h a ha]

/-- It rises without limit, but no faster than `log α`; and falls without limit towards the shape 0. -/
lemma rise_bounds : (∀ a, 1 ≤ a → rise 1 + 1 / 2 * log a ≤ rise a ∧ rise a ≤ rise 1 + log a) ∧ ∀ a, 0 < a → a ≤ 1 → rise a ≤ rise 1 + 1 / 2 * log a := by
  refine ⟨fun a ha => ⟨?_, ?_⟩, fun a h0 ha => ?_⟩
  · have := (less_log (c := 1 / 2) one_pos ha).1 fun a ha => (gap_bounds ha).1.le
    rw [log_one] at this; linarith
  · have := (less_log (c := 1) one_pos ha).2 fun a ha => by rw [one_mul]; exact (gap_bounds ha).2.le
    rw [log_one] at this; linarith
  · have := (less_log (c := 1 / 2) h0 ha).1 fun a ha => (gap_bounds ha).1.le
    rw [log_one] at this; linarith

lemma rise_tendsto : Tendsto rise atTop atTop := by
  have h : Tendsto (fun a : ℝ => rise 1 + 1 / 2 * log a) atTop atTop := tendsto_atTop_add_const_left _ _ (tendsto_log_atTop.const_mul_atTop (by norm_num))
  exact tendsto_atTop_mono' _ (by filter_upwards [eventually_ge_atTop 1] with a ha using (rise_bounds.1 a ha).1) h

lemma strict_less (d : ℝ) : StrictConcaveOn ℝ (Ioi 0) fun a => rise a - a * d := by
  have h : ConcaveOn ℝ (Ioi 0) fun a : ℝ => -(a * d) := by
    refine ⟨convex_Ioi 0, fun x _ y _ a b _ _ _ => ?_⟩
    simp only [smul_eq_mul]; linarith
  exact (rise_strict.add_concaveOn h).congr fun a _ => by simp only [Pi.add_apply]; ring

/-- For `D > 0` some shape is the best. -/
theorem best_shape {d : ℝ} (hd : 0 < d) : ∃ a, 0 < a ∧ ∀ b, 0 < b → rise b - b * d ≤ rise a - a * d := by
  have hc : ContinuousOn (fun a => rise a - a * d) (Ioi 0) := fun a ha => ((hasDerivAt_rise ha).continuousAt.sub (by fun_prop)).continuousWithinAt
  have h0 : Tendsto (fun a => rise a - a * d) (𝓝[>] 0) atBot := by
    have h : Tendsto (fun a : ℝ => rise 1 + 1 / 2 * log a) (𝓝[>] 0) atBot := tendsto_atBot_add_const_left _ _ ((tendsto_log_nhdsGT_zero).const_mul_atBot (by norm_num))
    refine tendsto_atBot_mono' _ ?_ h
    filter_upwards [Ioo_mem_nhdsGT one_pos] with a ha
    have := rise_bounds.2 a ha.1 ha.2.le; have := mul_pos ha.1 hd; linarith
  have h1 : Tendsto (fun a => rise a - a * d) atTop atBot := by
    have h : Tendsto (fun a : ℝ => rise 1 + a * (log a / a - d)) atTop atBot := by
      refine tendsto_atBot_add_const_left _ _ ?_
      have h2 : Tendsto (fun a : ℝ => log a / a - d) atTop (𝓝 (0 - d)) := (isLittleO_log_id_atTop.tendsto_div_nhds_zero).sub_const d
      exact tendsto_id.atTop_mul_neg (by linarith : 0 - d < 0) h2
    refine tendsto_atBot_mono' _ ?_ h
    filter_upwards [eventually_ge_atTop 1] with a ha
    have h2 := (rise_bounds.1 a ha).2
    have h3 : a * (log a / a - d) = log a - a * d := by field_simp
    rw [h3]; linarith
  obtain ⟨a, ha, hm⟩ := exists_highest_pos hc h0 h1
  exact ⟨a, ha, fun b hb => hm b hb⟩

/-- The page's `G`: the highest of `rise α - α d` over the shapes. -/
noncomputable def topOf (d : ℝ) : ℝ := sSup ((fun a => rise a - a * d) '' Ioi 0)

lemma le_topOf {d : ℝ} (hd : 0 < d) {a : ℝ} (ha : 0 < a) : rise a - a * d ≤ topOf d := by
  obtain ⟨b, _, hb⟩ := best_shape hd
  exact le_csSup ⟨_, by rintro _ ⟨c, hc, rfl⟩; exact hb c hc⟩ (mem_image_of_mem _ ha)

lemma topOf_eq {d : ℝ} (hd : 0 < d) : ∃ a, 0 < a ∧ topOf d = rise a - a * d := by
  obtain ⟨a, ha, h⟩ := best_shape hd
  exact ⟨a, ha, le_antisymm (csSup_le ⟨_, mem_image_of_mem _ (mem_Ioi.2 (one_pos : (0 : ℝ) < 1))⟩ (by rintro _ ⟨c, hc, rfl⟩; exact h c hc)) (le_topOf hd ha)⟩

/-- `G` falls strictly. -/
lemma topOf_anti : StrictAntiOn topOf (Ioi 0) := by
  intro d hd e he hde
  obtain ⟨a, ha, h⟩ := topOf_eq he
  rw [h]
  have := le_topOf hd ha
  have := mul_lt_mul_of_pos_left hde ha
  linarith

/-! ## One ceiling at every value of the free number -/

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- The log-likelihood of failures alone from a Gamma, of the log age. `z i` is the log of the rate times the age: `a + γ x i + y i q`, `a` a constant, `x i` the covariates, `y i q` the log of the age at the free number `q`. `C q` gathers what has no parameter but `q`. -/
noncomputable def failures (n : ι → ℝ) (x : ι → Fin p → ℝ) (y : ι → ℝ → ℝ) (C : ℝ → ℝ) (al a : ℝ) (gam : Fin p → ℝ) (q : ℝ) : ℝ :=
  ∑ i, n i * (al * (a + gam ⬝ᵥ x i + y i q) - exp (a + gam ⬝ᵥ x i + y i q) - log (Gamma al)) + C q

/-- One line in the shape, whatever the sign of `S`. -/
lemma one_line_gamma [Nonempty ι] {n e : ι → ℝ} (hn : ∀ i, 0 < n i) (he : ∀ i, 0 < e i) {x : ι → Fin p → ℝ} (h1 : ∑ i, n i * e i = ∑ i, n i) (h2 : ∀ j, ∑ i, n i * e i * x i j = ∑ i, n i * x i j)
    {y : ι → ℝ → ℝ} {C : ℝ → ℝ} {al a : ℝ} (hal : 0 < al) (gam : Fin p → ℝ) (q : ℝ) :
    let N := ∑ i, n i
    let S := ∑ i, n i * (e i - 1) * y i q - ∑ i, n i * e i * log (e i)
    failures n x y C al a gam q ≤ N * rise al - al * S + C q := by
  intro N S
  have hN : 0 < N := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  have row : ∀ i, al * (a + gam ⬝ᵥ x i + y i q) - exp (a + gam ⬝ᵥ x i + y i q) - log (Gamma al) ≤
      al * (a + gam ⬝ᵥ x i + y i q) - al * e i * (1 + (a + gam ⬝ᵥ x i + y i q) - log (al * e i)) - log (Gamma al) := fun i => by
    set z := a + gam ⬝ᵥ x i + y i q
    have hp : 0 < al * e i := mul_pos hal (he i)
    have h3 := add_one_le_exp (z - log (al * e i))
    rw [exp_sub, exp_log hp, le_div_iff₀ hp] at h3
    linarith
  have hg : ∑ i, n i * (e i - 1) * (gam ⬝ᵥ x i) = 0 := by
    have h4 : ∀ i, n i * (e i - 1) * (gam ⬝ᵥ x i) = ∑ j, gam j * (n i * e i * x i j - n i * x i j) := fun i => by
      rw [dotProduct, Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
    simp only [h4]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, h2 j, sub_self, mul_zero]
  have ha : ∑ i, n i * (e i - 1) = 0 := by
    have : ∑ i, n i * (e i - 1) = ∑ i, n i * e i - ∑ i, n i := by rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [this, h1, sub_self]
  have total : ∑ i, n i * (al * (a + gam ⬝ᵥ x i + y i q) - al * e i * (1 + (a + gam ⬝ᵥ x i + y i q) - log (al * e i)) - log (Gamma al)) = N * rise al - al * S := by
    have e1 : ∀ i, n i * (al * (a + gam ⬝ᵥ x i + y i q) - al * e i * (1 + (a + gam ⬝ᵥ x i + y i q) - log (al * e i)) - log (Gamma al)) =
        -(al * a) * (n i * (e i - 1)) - al * (n i * (e i - 1) * (gam ⬝ᵥ x i)) - al * (n i * (e i - 1) * y i q) + al * (n i * e i * log (e i)) + (al * log al - al) * (n i * e i) - log (Gamma al) * n i := fun i => by
      rw [log_mul hal.ne' (he i).ne']; ring
    simp only [e1]
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib]
    simp only [← Finset.mul_sum]
    rw [ha, hg, h1]; simp only [rise, N, S]; ring
  rw [failures, ← total]
  exact add_le_add_left (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (row i) (hn i).le) _

/-- **Theorem 11** of equivalence_ageing.rst, its variant for a Gamma, failures alone: for any `e i > 0` with `Σ n e = N` and `Σ n e x = Σ n x` no parameters are above `N G(S(q) / N) + C(q)`, `S = Σ n (e - 1) y - Σ n e log e`, where `S(q) > 0`. -/
theorem equivalence_one_ceiling_gamma [Nonempty ι] {n e : ι → ℝ} (hn : ∀ i, 0 < n i) (he : ∀ i, 0 < e i) {x : ι → Fin p → ℝ} (h1 : ∑ i, n i * e i = ∑ i, n i) (h2 : ∀ j, ∑ i, n i * e i * x i j = ∑ i, n i * x i j)
    {y : ι → ℝ → ℝ} {C : ℝ → ℝ} {al a : ℝ} (hal : 0 < al) (gam : Fin p → ℝ) (q : ℝ) :
    let N := ∑ i, n i
    let S := ∑ i, n i * (e i - 1) * y i q - ∑ i, n i * e i * log (e i)
    0 < S → failures n x y C al a gam q ≤ N * topOf (S / N) + C q := by
  intro N S hS
  have hN : 0 < N := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  have h5 : failures n x y C al a gam q ≤ N * rise al - al * S + C q := one_line_gamma (y := y) (C := C) hn he h1 h2 hal (a := a) gam q
  refine h5.trans (add_le_add_left ?_ _)
  have h6 := mul_le_mul_of_nonneg_left (le_topOf (div_pos hS hN) hal) hN.le
  calc _ = N * (rise al - al * (S / N)) := by field_simp
    _ ≤ _ := h6

end Surpyval.EquivalenceGammaShape

#print axioms Surpyval.EquivalenceGammaShape.equivalence_one_ceiling_gamma
