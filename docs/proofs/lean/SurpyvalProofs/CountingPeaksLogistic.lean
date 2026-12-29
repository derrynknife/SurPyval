import SurpyvalProofs.Ridge
import SurpyvalProofs.TruncatedDefinitions

/-!
# Two peaks in the place of a Logistic

**Theorem 3** of `docs/proofs/counting_peaks.rst`: with the spread held at 1, one failure at 5 of a unit that entered at 0 and three at 40 of units that entered at 30 leave two peaks in the place (`logistic_two_places`). So (H) fails for the Logistic
with several ages of entry, and with it for the LogLogistic on the log of the age.

The page's signs `+, -, +, -` of the slope are shown at the places 2, 15, 35 and 45. All sizes are powers of `A = e ^ 5`.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksLogistic

open TruncatedDefinitions

/-- Where the slope of an analytic function goes from above 0 to below 0 there is a peak between. -/
lemma peak_between {g g' : ℝ → ℝ} (an : AnalyticOnNhd ℝ g univ) (d : ∀ x, HasDerivAt g (g' x) x) {a b : ℝ} (hab : a < b) (ha : 0 < g' a) (hb : g' b < 0) : ∃ x ∈ Ioo a b, IsPeakOf g univ x := by
  have cont : Continuous g := continuous_iff_continuousAt.mpr fun x => (d x).continuousAt
  obtain ⟨x, hx, top⟩ := isCompact_Icc.exists_isMaxOn ⟨a, ⟨le_rfl, hab.le⟩⟩ cont.continuousOn
  have top : ∀ y ∈ Icc a b, g y ≤ g x := fun y hy => top hy
  have ne_a : x ≠ a := fun e => by
    have s := hasDerivAt_iff_tendsto_slope.mp (d a)
    rw [slope_fun_def_field] at s
    have s := s.mono_left (nhdsWithin_mono a (show Ioi a ⊆ {a}ᶜ from fun y hy => ne_of_gt hy))
    obtain ⟨y, h1, h2⟩ := ((s.eventually (lt_mem_nhds ha)).and (Ioo_mem_nhdsGT hab)).exists
    have := top y ⟨h2.1.le, h2.2.le⟩
    rw [e] at this
    exact absurd h1 (not_lt.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith [h2.1])))
  have ne_b : x ≠ b := fun e => by
    have s := hasDerivAt_iff_tendsto_slope.mp (d b)
    rw [slope_fun_def_field] at s
    have s := s.mono_left (nhdsWithin_mono b (show Iio b ⊆ {b}ᶜ from fun y hy => ne_of_lt hy))
    obtain ⟨y, h1, h2⟩ := ((s.eventually (gt_mem_nhds hb)).and (Ioo_mem_nhdsLT hab)).exists
    have := top y ⟨h2.1.le, h2.2.le⟩
    rw [e] at this
    exact absurd h1 (not_lt.mpr (div_nonneg_of_nonpos (by linarith) (by linarith [h2.2])))
  have hin : x ∈ Ioo a b := ⟨lt_of_le_of_ne hx.1 (Ne.symm ne_a), lt_of_le_of_ne hx.2 ne_b⟩
  refine ⟨x, hin, mem_univ _, ?_⟩
  have near : ∀ᶠ y in 𝓝 x, g y ≤ g x := (Icc_mem_nhds hin.1 hin.2 |> fun h => mem_of_superset h fun y hy => top y hy)
  rcases ((an x (mem_univ _)).sub (analyticAt_const (v := g x))).eventually_eq_zero_or_eventually_ne_zero with z | z
  · -- else it is level all over
    have lev := an.eqOn_of_preconnected_of_eventuallyEq (analyticOnNhd_const (v := g x)) isPreconnected_univ (mem_univ x) (z.mono fun y hy => sub_eq_zero.mp hy)
    have : g' a = 0 := (d a).unique ((hasDerivAt_const a (g x)).congr_of_eventuallyEq (Eventually.of_forall fun y => lev (mem_univ y)))
    exact absurd this ha.ne'
  · rw [eventually_nhdsWithin_iff] at z
    filter_upwards [z, near] with y h1 h2 _ hne
    exact lt_of_le_of_ne h2 fun e => h1 hne (sub_eq_zero.mpr e)

/-- One failure at 5 of a unit that entered at 0, and three at 40 of units that entered at 30. -/
noncomputable def lateRows : Fin 2 → LineRow := ![⟨.at 5, (0:ℝ), ⊤, 1⟩, ⟨.at 40, (30:ℝ), ⊤, 3⟩]

lemma one_row (y l b : ℝ) (n : ℝ) : logistic.add 1 b ⟨.at y, (l:ℝ), ⊤, n⟩ = n * (y - 2 * log (exp y + exp (-b)) + log (exp l + exp (-b))) := by
  have p : ∀ t : ℝ, 0 < exp t + exp (-b) := fun t => by positivity
  have e : ∀ t : ℝ, 1 + exp (-(1 * t + b)) = (exp t + exp (-b)) / exp t := fun t => by
    rw [one_mul, neg_add, exp_add, exp_neg t]; field_simp
  have dens : log (logistic.dens 1 b y) = y - b - 2 * log (exp y + exp (-b)) := by
    simp only [Law.dens, logistic, one_mul]
    have e' := e y
    rw [one_mul] at e'
    rw [e', log_div (exp_pos _).ne' (by have := p y; positivity), log_exp, log_pow, log_div (p y).ne' (exp_pos _).ne', log_exp]; push_cast; ring
  have wind : log (logistic.chance 1 b l ⊤) = -b - log (exp l + exp (-b)) := by
    change log (1 - 1 / (1 + exp (-(1 * l + b)))) = _
    rw [e l, show 1 - 1 / ((exp l + exp (-b)) / exp l) = exp (-b) / (exp l + exp (-b)) by have := (p l).ne'; field_simp; ring, log_div (exp_pos _).ne' (p l).ne', log_exp]
  change n * (log (logistic.dens 1 b y) - log (logistic.chance 1 b l ⊤)) = _
  rw [dens, wind]; ring

/-- **Theorem 3** of counting_peaks.rst. -/
theorem logistic_two_places : (∀ i, (lateRows i).Legal) ∧ ∃ mu mu' : ℝ, mu < mu' ∧ IsPeakOf (fun mu => logistic.lik lateRows 1 (-mu)) univ mu ∧ IsPeakOf (fun mu => logistic.lik lateRows 1 (-mu)) univ mu' := by
  refine ⟨fun i => ?_, ?_⟩
  · fin_cases i
    · exact ⟨one_pos, EReal.coe_lt_coe_iff.mpr (by norm_num), le_top⟩
    · exact ⟨by norm_num [lateRows], EReal.coe_lt_coe_iff.mpr (by norm_num), le_top⟩
  set g : ℝ → ℝ := fun mu => 1 * (5 - 2 * log (exp 5 + exp mu) + log (exp 0 + exp mu)) + 3 * (40 - 2 * log (exp 40 + exp mu) + log (exp 30 + exp mu)) with hg
  have same : (fun mu => logistic.lik lateRows 1 (-mu)) = g := by
    funext mu
    simp only [Law.lik, Fin.sum_univ_two, hg]
    have a := one_row 5 0 (-mu) 1
    have b := one_row 40 30 (-mu) 3
    rw [neg_neg] at a b
    rw [← a, ← b]; rfl
  rw [same]
  set g' : ℝ → ℝ := fun mu => 1 * (0 - 2 * (exp mu / (exp 5 + exp mu)) + exp mu / (exp 0 + exp mu)) + 3 * (0 - 2 * (exp mu / (exp 40 + exp mu)) + exp mu / (exp 30 + exp mu)) with hg'
  have part : ∀ t mu : ℝ, HasDerivAt (fun mu => log (exp t + exp mu)) (exp mu / (exp t + exp mu)) mu := fun t mu => ((hasDerivAt_exp mu).const_add _).log (by positivity)
  have d : ∀ mu, HasDerivAt g (g' mu) mu := fun mu =>
    ((((hasDerivAt_const mu (5:ℝ)).sub ((part 5 mu).const_mul 2)).add (part 0 mu)).const_mul 1).add ((((hasDerivAt_const mu (40:ℝ)).sub ((part 40 mu).const_mul 2)).add (part 30 mu)).const_mul 3)
  have an : AnalyticOnNhd ℝ g univ := fun mu _ => by
    have l : ∀ t : ℝ, AnalyticAt ℝ (fun mu => log (exp t + exp mu)) mu := fun t => (analyticAt_const.add analyticAt_rexp).log (show 0 < exp t + exp mu by positivity)
    exact (analyticAt_const.mul ((analyticAt_const.sub (analyticAt_const.mul (l 5))).add (l 0))).add (analyticAt_const.mul ((analyticAt_const.sub (analyticAt_const.mul (l 40))).add (l 30)))
  -- the sizes
  set A := exp 5 with hA
  have A1 : 100 ≤ A := by
    have h1 : (2.7 : ℝ) ≤ exp 1 := by linarith [Real.exp_one_gt_d9]
    have : exp 5 = exp 1 ^ 5 := by rw [← exp_natCast_mul]; norm_num
    rw [hA, this]
    calc (100:ℝ) ≤ 2.7 ^ 5 := by norm_num
      _ ≤ _ := pow_le_pow_left₀ (by norm_num) h1 5
  have pw : ∀ k : ℕ, exp (5 * k) = A ^ k := fun k => by rw [hA, ← exp_natCast_mul]; congr 1; ring
  have e30 : exp 30 = A ^ 6 := by rw [← pw]; norm_num
  have e40 : exp 40 = A ^ 8 := by rw [← pw]; norm_num
  have slope : ∀ mu, g' mu = exp mu * ((1 / (1 + exp mu) - 2 / (A + exp mu)) + 3 * (1 / (A ^ 6 + exp mu) - 2 / (A ^ 8 + exp mu))) := fun mu => by
    simp only [hg']; rw [exp_zero, e30, e40]; ring
  have A0 : 0 < A := by linarith
  -- a power of `A` is at least 100 times the one before
  have up : ∀ k : ℕ, 100 * A ^ k ≤ A ^ (k + 1) := fun k => by rw [pow_succ']; exact mul_le_mul_of_nonneg_right A1 (by positivity)
  have pos : ∀ k : ℕ, 0 < A ^ k := fun k => by positivity
  have big : ∀ k : ℕ, 1 ≤ A ^ k := fun k => one_le_pow₀ (by linarith)
  have u1 : 100 * A ≤ A ^ 2 := by simpa using up 1
  have u2 : 100 * A ^ 2 ≤ A ^ 3 := up 2
  have u3 : 100 * A ^ 3 ≤ A ^ 4 := up 3
  have u4 : 100 * A ^ 4 ≤ A ^ 5 := up 4
  have u5 : 100 * A ^ 5 ≤ A ^ 6 := up 5
  have u6 : 100 * A ^ 6 ≤ A ^ 7 := up 6
  have u7 : 100 * A ^ 7 ≤ A ^ 8 := up 7
  have u8 : 100 * A ^ 8 ≤ A ^ 9 := up 8
  have s1 : 0 < g' 2 := by
    rw [slope]
    have w0 := exp_pos 2
    have w1 : exp 2 ≤ 9 := by
      have h1 : exp 1 ≤ 3 := by linarith [Real.exp_one_lt_d9]
      have : exp 2 = exp 1 ^ 2 := by rw [← exp_natCast_mul]; norm_num
      rw [this]; nlinarith [exp_pos 1]
    refine mul_pos w0 (add_pos (sub_pos.mpr ?_) (mul_pos three_pos (sub_pos.mpr ?_)))
    · rw [div_lt_div_iff₀ (by linarith) (by linarith)]; linarith
    · rw [div_lt_div_iff₀ (by have := pos 8; linarith) (by have := pos 6; linarith)]
      linarith [big 6]
  have s2 : g' 15 < 0 := by
    rw [slope, show exp 15 = A ^ 3 by rw [← pw]; norm_num]
    set w := A ^ 3
    have hw : A ^ 6 = w ^ 2 := by simp only [w]; ring
    have w0 : 0 < w := pos 3
    have w1 : 10000 * A ≤ w := by linarith
    have x : 1 / (1 + w) - 2 / (A + w) ≤ -(1 / (4 * w)) := by
      rw [div_sub_div _ _ (by positivity) (by positivity), ← neg_div, div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [mul_le_mul_of_nonneg_left w1 w0.le, mul_pos A0 w0]
    have y : 1 / (A ^ 6 + w) - 2 / (A ^ 8 + w) ≤ 1 / w ^ 2 := by
      have h1 : 1 / (A ^ 6 + w) ≤ 1 / w ^ 2 := one_div_le_one_div_of_le (by positivity) (by rw [hw]; linarith)
      have h2 : 0 ≤ 2 / (A ^ 8 + w) := by have := pos 8; positivity
      linarith
    have z : 3 * (1 / w ^ 2) < 1 / (4 * w) := by
      rw [← mul_div_assoc, mul_one, div_lt_div_iff₀ (by positivity) (by positivity)]; nlinarith
    exact mul_neg_of_pos_of_neg w0 (by linarith)
  have s3 : 0 < g' 35 := by
    rw [slope, show exp 35 = A ^ 7 by rw [← pw]; norm_num]
    set w := A ^ 7
    have w0 : 0 < w := pos 7
    have w1 : 100 ≤ w := by linarith [big 6]
    have p6 := pos 6
    have h1 : 9 / 10 * (1 / w) ≤ 1 / (1 + w) := by rw [← mul_div_assoc, mul_one, div_le_div_iff₀ w0 (by positivity)]; linarith
    have h2 : 2 / (A + w) ≤ 2 * (1 / w) := by rw [← mul_div_assoc, mul_one]; exact div_le_div_of_nonneg_left (by norm_num) w0 (by linarith)
    have h3 : 9 / 10 * (1 / w) ≤ 1 / (A ^ 6 + w) := by rw [← mul_div_assoc, mul_one, div_le_div_iff₀ w0 (by positivity)]; linarith
    have h4 : 2 / (A ^ 8 + w) ≤ 1 / 10 * (1 / w) := by rw [← mul_div_assoc, mul_one, div_le_div_iff₀ (by have := pos 8; positivity) w0]; linarith
    have r := one_div_pos.mpr w0
    exact mul_pos w0 (by linarith)
  have s4 : g' 45 < 0 := by
    rw [slope, show exp 45 = A ^ 9 by rw [← pw]; norm_num]
    have p8 := pos 8
    have p6 := pos 6
    have h0 : 100 * A ≤ A ^ 9 := by linarith [pos 2, pos 3, pos 4, pos 5, pos 6, pos 7, pos 8]
    set w := A ^ 9
    have w0 : 0 < w := pos 9
    have h1 : 1 / (1 + w) ≤ 1 / w := one_div_le_one_div_of_le w0 (by linarith)
    have h2 : 3 / 2 * (1 / w) ≤ 2 / (A + w) := by rw [← mul_div_assoc, mul_one, div_le_div_iff₀ w0 (by positivity)]; linarith
    have h3 : 1 / (A ^ 6 + w) ≤ 1 / w := one_div_le_one_div_of_le w0 (by linarith)
    have h4 : 3 / 2 * (1 / w) ≤ 2 / (A ^ 8 + w) := by rw [← mul_div_assoc, mul_one, div_le_div_iff₀ w0 (by positivity)]; linarith
    have r := one_div_pos.mpr w0
    exact mul_neg_of_pos_of_neg w0 (by linarith)
  obtain ⟨x, hx, px⟩ := peak_between an d (by norm_num) s1 s2
  obtain ⟨y, hy, py⟩ := peak_between an d (by norm_num) s3 s4
  exact ⟨x, y, by linarith [hx.2, hy.1], px, py⟩

end Surpyval.CountingPeaksLogistic

#print axioms Surpyval.CountingPeaksLogistic.logistic_two_places
