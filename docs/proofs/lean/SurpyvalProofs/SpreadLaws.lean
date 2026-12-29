import SurpyvalProofs.GeneralLogConcave

/-!
# The laws of a place and a spread, and what each kind of row adds

What `Distributional` and `AcceleratedLife` share in `docs/proofs/additive_distributional.rst`. `SpreadLaw` has the seven laws of a place and a spread, of the age or of its log. Each comes with the
chance `F` to be below `z`, the density `g` and the slope `ψ` of `log g`, all of the law with the place 0 and the spread 1, and is one of `GeneralLogConcave.lean` (`SpreadLaw.lc`) with
`ψ` 0 at 0 only (`SpreadLaw.psi_zero`, `SpreadLaw.psi_anti`). `SpreadLaw.add` is what a row adds: the log of the density, of the chance to be above `z`, or of that to be below it. All three are strictly concave
(`add_strictConcave`), the logs of chances are below 0, and the log of the density is at most `A - k |z|` (`density_tails`, Lemma 2 of the first page).
-/

open Real Set Filter Topology

namespace Surpyval.SpreadLaws

open GeneralLogConcave

/-- The seven laws. -/
inductive SpreadLaw where
  | weibull | gumbel | gumbelLEV | logLogistic | logistic | logNormal | normal

/-- What is known of a unit at its age: it failed there, it was still running, or it was found failed. -/
inductive Known where
  | failed | running | found

namespace SpreadLaw

/-- The age or its log. -/
noncomputable def y : SpreadLaw → ℝ → ℝ
  | weibull, x | logLogistic, x | logNormal, x => log x
  | _, x => x

/-- The chance to be below `z`. -/
noncomputable def F : SpreadLaw → ℝ → ℝ
  | weibull, z | gumbel, z => 1 - exp (-exp z)
  | gumbelLEV, z => 1 - (1 - exp (-exp (-z)))
  | logLogistic, z | logistic, z => (1 + exp (-z))⁻¹
  | logNormal, z | normal, z => ∫ u in Iic z, exp (-u ^ 2 / 2) / √(2 * π)

/-- The density. -/
noncomputable def g : SpreadLaw → ℝ → ℝ
  | weibull, z | gumbel, z => exp (z - exp z)
  | gumbelLEV, z => exp (-z - exp (-z))
  | logLogistic, z | logistic, z => (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)
  | logNormal, z | normal, z => exp (-z ^ 2 / 2) / √(2 * π)

/-- The slope of the log of the density. -/
noncomputable def ψ : SpreadLaw → ℝ → ℝ
  | weibull, z | gumbel, z => 1 - exp z
  | gumbelLEV, z => -(1 - exp (-z))
  | logLogistic, z | logistic, z => 1 - 2 * (1 + exp (-z))⁻¹
  | logNormal, z | normal, z => -z

lemma lc (L : SpreadLaw) : LogConcaveLaw L.F L.g L.ψ := by
  cases L
  exacts [sev_law, sev_law, sev_law.flip, logistic_law, logistic_law, normal_law, normal_law]

lemma psi_anti (L : SpreadLaw) : StrictAnti L.ψ := by
  have hl : StrictAnti fun z : ℝ => 1 - 2 * (1 + exp (-z))⁻¹ := fun x y hxy => by
    have := inv_strictAnti₀ (by positivity : 0 < 1 + exp (-y)) (show 1 + exp (-y) < 1 + exp (-x) by linarith [exp_lt_exp.2 (neg_lt_neg hxy)])
    dsimp only; linarith
  have hg : StrictAnti fun z : ℝ => -(1 - exp (-z)) := fun x y hxy => by
    have := exp_lt_exp.2 (neg_lt_neg hxy); dsimp only; linarith
  have hn : StrictAnti fun z : ℝ => -z := fun _ _ h => neg_lt_neg h
  cases L
  exacts [sev_slope_falls, sev_slope_falls, hg, hl, hl, hn, hn]

lemma psi_zero (L : SpreadLaw) : L.ψ 0 = 0 := by
  cases L <;> simp only [ψ, neg_zero, exp_zero] <;> norm_num

/-- What a row adds at `z`: the log of the density, of the chance to be above `z`, or of that to be below it. -/
noncomputable def add (L : SpreadLaw) : Known → ℝ → ℝ
  | .failed, z => log (L.g z)
  | .running, z => log (1 - L.F z)
  | .found, z => log (L.F z)

/-- Its slope. -/
noncomputable def slope (L : SpreadLaw) : Known → ℝ → ℝ
  | .failed, z => L.ψ z
  | .running, z => -(L.g z / (1 - L.F z))
  | .found, z => L.g z / L.F z

lemma hasDeriv_add (L : SpreadLaw) (k : Known) (z : ℝ) : HasDerivAt (L.add k) (L.slope k z) z := by
  have h1 := L.lc.F_lt_one z
  cases k with
  | failed => exact ((L.lc.slope z).log (L.lc.pos z).ne').congr_deriv (mul_div_cancel_left₀ _ (L.lc.pos z).ne')
  | running => exact (((L.lc.density z).const_sub 1).log (by linarith)).congr_deriv (by simp only [slope]; ring)
  | found => exact (L.lc.hasDeriv_log_below z).1

lemma continuous_add (L : SpreadLaw) (k : Known) : Continuous (L.add k) := continuous_iff_continuousAt.2 fun z => (L.hasDeriv_add k z).continuousAt

lemma add_strictConcave (L : SpreadLaw) (k : Known) : StrictConcaveOn ℝ univ (L.add k) := by
  cases k
  exacts [L.lc.log_density_strictConcave L.psi_anti, L.lc.log_above_strictConcave L.psi_anti, L.lc.log_below_strictConcave L.psi_anti]

/-- A row that is no failure at a known age takes from the log-likelihood. -/
lemma add_neg (L : SpreadLaw) {k : Known} (hk : k ≠ .failed) (z : ℝ) : L.add k z < 0 := by
  have h0 := L.lc.F_pos z
  have h1 := L.lc.F_lt_one z
  cases k with
  | failed => exact absurd rfl hk
  | running => exact log_neg (by linarith) (by linarith)
  | found => exact log_neg h0 h1

/-- The function lies below its tangents. -/
lemma add_tangent (L : SpreadLaw) (k : Known) (z z0 : ℝ) : L.add k z ≤ L.add k z0 + L.slope k z0 * (z - z0) := by
  have hc := (L.add_strictConcave k).concaveOn
  rcases lt_trichotomy z z0 with h | h | h
  · have := hc.le_slope_of_hasDerivAt (mem_univ z) (mem_univ z0) h (L.hasDeriv_add k z0)
    rw [slope_def_field, le_div_iff₀ (by linarith)] at this
    linarith
  · subst h; simp
  · have := hc.slope_le_of_hasDerivAt (mem_univ z0) (mem_univ z) h (L.hasDeriv_add k z0)
    rw [slope_def_field, div_le_iff₀ (by linarith)] at this
    linarith

/-- **Lemma 2 of the first page**: the log of the density is at most `A - k |z|`, for some `k > 0`. -/
lemma density_tails (L : SpreadLaw) : ∃ A k : ℝ, 0 < k ∧ ∀ z, log (L.g z) ≤ A - k * |z| := by
  have h1 : L.ψ 1 < 0 := by rw [← L.psi_zero]; exact L.psi_anti one_pos
  have h2 : 0 < L.ψ (-1) := by rw [← L.psi_zero]; exact L.psi_anti (by norm_num)
  refine ⟨max (log (L.g 1) - L.ψ 1) (log (L.g (-1)) + L.ψ (-1)), min (-L.ψ 1) (L.ψ (-1)), lt_min (neg_pos.2 h1) h2, fun z => ?_⟩
  have t1 : log (L.g z) ≤ log (L.g 1) + L.ψ 1 * (z - 1) := L.add_tangent .failed z 1
  have t2 : log (L.g z) ≤ log (L.g (-1)) + L.ψ (-1) * (z - -1) := L.add_tangent .failed z (-1)
  rcases le_total 0 z with h | h
  · rw [abs_of_nonneg h]
    have := mul_le_mul_of_nonneg_right (min_le_left (-L.ψ 1) (L.ψ (-1))) h
    linarith [le_max_left (log (L.g 1) - L.ψ 1) (log (L.g (-1)) + L.ψ (-1))]
  · rw [abs_of_nonpos h]
    have := mul_le_mul_of_nonneg_right (min_le_right (-L.ψ 1) (L.ψ (-1))) (neg_nonneg.2 h)
    linarith [le_max_right (log (L.g 1) - L.ψ 1) (log (L.g (-1)) + L.ψ (-1))]

/-- The log of the density goes to minus infinity on both sides, and that of a chance on its own. -/
lemma add_far (L : SpreadLaw) : Tendsto (L.add .failed) atTop atBot ∧ Tendsto (L.add .failed) atBot atBot ∧ Tendsto (L.add .running) atTop atBot ∧
    Tendsto (L.add .found) atBot atBot := by
  obtain ⟨A, k, hk, h⟩ := L.density_tails
  refine ⟨tendsto_atBot_mono h ?_, tendsto_atBot_mono h ?_, ?_, ?_⟩
  · exact tendsto_atBot_add_const_left _ A (tendsto_neg_atTop_atBot.comp (tendsto_abs_atTop_atTop.const_mul_atTop hk))
  · exact tendsto_atBot_add_const_left _ A (tendsto_neg_atTop_atBot.comp (tendsto_abs_atBot_atTop.const_mul_atTop hk))
  · refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨by simpa using L.lc.high.const_sub 1, Eventually.of_forall fun z => ?_⟩)
    exact sub_pos.2 (L.lc.F_lt_one z)
  · exact tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨L.lc.low, Eventually.of_forall fun z => L.lc.F_pos z⟩)

end SpreadLaw

end Surpyval.SpreadLaws

#print axioms Surpyval.SpreadLaws.SpreadLaw.density_tails
#print axioms Surpyval.SpreadLaws.SpreadLaw.add_far
