import SurpyvalProofs.OtherMeasuresSpacings
import SurpyvalProofs.OtherMeasuresGammaLaw
import SurpyvalProofs.OtherMeasuresSquaresFamilies

/-!
# Spacings with every unit at one age, for other families

`docs/proofs/other_measures.rst`, after Theorem 7. With one failure and every unit at its age `x` the product of spacings depends on the chance `F(x)` alone. So a family that gives `x` every chance between 0 and 1 has a whole set of best answers: the members that give it the share of the rows found failed.
The Gamma, the InverseGaussian and the BirnbaumSaunders do.
-/

open Set Filter Topology Real

namespace Surpyval.OtherMeasuresAnyChance

open Surpyval.DirectSpacingsFit Surpyval.OtherMeasuresSpacings Surpyval.OtherMeasuresGammaLaw Surpyval.OtherMeasuresSquaresFamilies

/-- The weights of the made-up rows found failed, and still running. -/
noncomputable def foundWeight (d : Data) : ℝ := 1 + ∑ c, if d.runs c then 0 else d.m c
noncomputable def runWeight (d : Data) : ℝ := 1 + ∑ c, if d.runs c then d.m c else 0

/-- For any family of laws that gives the age every chance: there is a best answer, and the best answers are the members that give it the share `E / (E + R)`. -/
theorem any_chance_best {Θ : Type*} {d : Data} (hk : d.k = 0) (hn : d.n 0 = 1) (at' : ∀ c, d.age c = d.x 0) {F f : Θ → ℝ → ℝ} (inside : ∀ θ, F θ (d.x 0) ∈ Ioo (0:ℝ) 1) (every : ∀ u ∈ Ioo (0:ℝ) 1, ∃ θ, F θ (d.x 0) = u) :
    (∃ θ, ∀ θ', d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ)) ∧ ∀ θ, (∀ θ', d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ)) ↔ F θ (d.x 0) = foundWeight d / (foundWeight d + runWeight d) := by
  have E0 : 0 < foundWeight d := by
    have : 0 ≤ ∑ c, if d.runs c then 0 else d.m c := Finset.sum_nonneg fun c _ => by split_ifs <;> [exact le_rfl; exact (d.some_seen c).le]
    unfold foundWeight; linarith
  have R0 : 0 < runWeight d := by
    have : 0 ≤ ∑ c, if d.runs c then d.m c else 0 := Finset.sum_nonneg fun c _ => by split_ifs <;> [exact (d.some_seen c).le; exact le_rfl]
    unfold runWeight; linarith
  have last : Fin.last d.k = 0 := by ext; simp [hk]
  have form : ∀ G g : ℝ → ℝ, d.measure G g = foundWeight d * log (G (d.x 0)) + runWeight d * log (1 - G (d.x 0)) := fun G g => by
    have none : ∑ j : Fin d.k, log (G (d.x j.succ) - G (d.x j.castSucc)) = 0 := Finset.sum_eq_zero fun j _ => absurd j.2 (by omega)
    have ties : ∑ j, ((d.n j : ℝ) - 1) * log (g (d.x j)) = 0 := Finset.sum_eq_zero fun j _ => by
      have : j = 0 := by ext; have := j.2; simp only [Fin.val_zero]; omega
      rw [this, hn]; simp
    have cens : ∑ c, d.m c * (if d.runs c then log (1 - G (d.age c)) else log (G (d.age c))) = (∑ c, if d.runs c then 0 else d.m c) * log (G (d.x 0)) + (∑ c, if d.runs c then d.m c else 0) * log (1 - G (d.x 0)) := by
      rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [at' c]; split_ifs <;> ring
    unfold Data.measure
    rw [none, ties, last, cens]; unfold foundWeight runWeight; ring
  have q : foundWeight d / (foundWeight d + runWeight d) ∈ Ioo (0:ℝ) 1 := ⟨by positivity, (div_lt_one (by positivity)).2 (by linarith)⟩
  have top : ∀ θ θ', F θ (d.x 0) = foundWeight d / (foundWeight d + runWeight d) → d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ) := fun θ θ' e => by
    rw [form, form, e]; exact (share_best E0 R0 (inside θ').1 (inside θ').2).1
  obtain ⟨θ₀, e₀⟩ := every _ q
  refine ⟨⟨θ₀, fun θ' => top _ _ e₀⟩, fun θ => ⟨fun h => ?_, fun e θ' => top _ _ e⟩⟩
  have a := (h θ₀)
  have b := top θ₀ θ e₀
  have c := le_antisymm b a
  rw [form, form, e₀] at c
  exact (share_best E0 R0 (inside θ).1 (inside θ).2).2 c

/-- The Gamma of any shape `a` gives an age every chance, by its rate. -/
theorem gamma_any_chance {x a : ℝ} (hx : 0 < x) (ha : 0 < a) {u : ℝ} (hu : u ∈ Ioo (0:ℝ) 1) : ∃ r, 0 < r ∧ share a (r * x) = u := by
  obtain ⟨z, z0, hz⟩ := share_reach ha hu
  exact ⟨z / x, div_pos z0 hx, by rw [div_mul_cancel₀ _ hx.ne', hz]⟩

/-- The chance of a BirnbaumSaunders with the shape `α` and the scale `β` to have failed by `x`. -/
noncomputable def birnbaumSaundersF (α β x : ℝ) : ℝ := normal.F ((√(x / β) - √(β / x)) / α)

/-- With any shape it gives an age every chance, by its scale. -/
theorem birnbaum_saunders_any_chance {x α : ℝ} (hx : 0 < x) (ha : 0 < α) {u : ℝ} (hu : u ∈ Ioo (0:ℝ) 1) : ∃ β, 0 < β ∧ birnbaumSaundersF α β x = u := by
  obtain ⟨z, hz⟩ := reach normal hu
  -- `r - 1 / r = α z`
  set v := α * z
  set r := (v + √(v ^ 2 + 4)) / 2 with hr
  have s := sq_sqrt (show 0 ≤ v ^ 2 + 4 by positivity)
  have big : |v| < √(v ^ 2 + 4) := lt_sqrt_of_sq_lt (by rw [sq_abs]; linarith)
  have r0 : 0 < r := by have := neg_abs_le v; rw [hr]; linarith
  have rr : r ^ 2 = v * r + 1 := by rw [hr]; nlinarith
  refine ⟨x / r ^ 2, by positivity, ?_⟩
  have e1 : x / (x / r ^ 2) = r ^ 2 := by field_simp
  have e2 : x / r ^ 2 / x = (1 / r) ^ 2 := by field_simp
  rw [birnbaumSaundersF, e1, e2, sqrt_sq r0.le, sqrt_sq (by positivity)]
  have e3 : (r - 1 / r) / α = z := by
    have : r - 1 / r = v := by field_simp; linarith
    rw [this]; simp only [v]; field_simp
  rw [e3, hz]

/-- The chance of an InverseGaussian with the mean `μ` and the shape `lam` to have failed by `x`. -/
noncomputable def inverseGaussianF (μ lam x : ℝ) : ℝ := normal.F (√(lam / x) * (x / μ - 1)) + exp (2 * lam / μ) * normal.F (-(√(lam / x) * (x / μ + 1)))

/-- With the mean twice the age it gives the age every chance, by its shape. -/
theorem inverse_gaussian_any_chance {x : ℝ} (hx : 0 < x) {u : ℝ} (hu : u ∈ Ioo (0:ℝ) 1) : ∃ lam, 0 < lam ∧ inverseGaussianF (2 * x) lam x = u := by
  -- by `r`, the root of `lam / x`
  set G : ℝ → ℝ := fun r => normal.F (r * (-(1 / 2))) + exp (r ^ 2) * normal.F (-(r * (3 / 2))) with hG
  have cF : Continuous normal.F := OtherMeasuresSquaresFamilies.F_cont normal
  have c : Continuous G := (cF.comp (by fun_prop)).add ((by fun_prop : Continuous fun r : ℝ => exp (r ^ 2)).mul (cF.comp (by fun_prop)))
  have half : normal.F 0 = 1 / 2 := by
    have a := normal.F_add_S 0
    have b : normal.S 0 = normal.F 0 := by
      rw [normal.S_eq, neg_zero]
      unfold Surpyval.DirectSpacingsLaw.Law.F
      refine MeasureTheory.setIntegral_congr_fun measurableSet_Iic fun w _ => ?_
      show exp (normal.h (-w)) = exp (normal.h w)
      simp [normal]
    linarith
  have g0 : G 0 = 1 := by simp only [hG]; norm_num [half]
  have far : Tendsto G atTop (𝓝 0) := by
    have a1 : Tendsto (fun r : ℝ => normal.F (r * (-(1 / 2)))) atTop (𝓝 0) := normal.tendsto_F.comp (tendsto_id.atTop_mul_const_of_neg (by norm_num))
    have a2 : Tendsto (fun r : ℝ => exp (-(r ^ 2 / 8))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_pow_atTop two_ne_zero).atTop_div_const (by norm_num))
    have s := a1.add a2
    rw [add_zero] at s
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds s (.of_forall fun r => add_nonneg (normal.F_pos _).le (mul_nonneg (exp_pos _).le (normal.F_pos _).le)) ?_
    filter_upwards [eventually_ge_atTop 0] with r hr
    refine add_le_add le_rfl ?_
    calc exp (r ^ 2) * normal.F (-(r * (3 / 2))) ≤ exp (r ^ 2) * exp (-((r * (3 / 2)) ^ 2 / 2)) := mul_le_mul_of_nonneg_left (normal_left (by positivity)) (exp_pos _).le
      _ = _ := by rw [← exp_add]; ring_nf
  obtain ⟨R, hR, R0⟩ := ((far.eventually_lt_const hu.1).and (eventually_gt_atTop 0)).exists
  obtain ⟨r, hr, e⟩ := intermediate_value_Ioo' R0.le c.continuousOn (show u ∈ Ioo (G R) (G 0) from ⟨hR, by rw [g0]; exact hu.2⟩)
  refine ⟨x * r ^ 2, by have := hr.1; positivity, ?_⟩
  rw [← e, inverseGaussianF, show x * r ^ 2 / x = r ^ 2 by field_simp, sqrt_sq hr.1.le]
  have a : x / (2 * x) - 1 = -(1 / 2) := by field_simp; norm_num
  have b : x / (2 * x) + 1 = 3 / 2 := by field_simp; norm_num
  have g : 2 * (x * r ^ 2) / (2 * x) = r ^ 2 := by field_simp
  rw [a, b, g]

end Surpyval.OtherMeasuresAnyChance

#print axioms Surpyval.OtherMeasuresAnyChance.any_chance_best
#print axioms Surpyval.OtherMeasuresAnyChance.gamma_any_chance
#print axioms Surpyval.OtherMeasuresAnyChance.birnbaum_saunders_any_chance
#print axioms Surpyval.OtherMeasuresAnyChance.inverse_gaussian_any_chance
