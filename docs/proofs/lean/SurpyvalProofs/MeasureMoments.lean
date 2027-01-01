import SurpyvalProofs.CeilingRows
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.Analysis.SpecialFunctions.Gamma.BohrMollerup

/-!
# The Weibull with the mean and the variance of the ages

Theorem 4 of `docs/proofs/other_measures.rst` for the Weibull (`how="MOM"`). The data are failures at known ages alone, not below 0; a fit by moments takes no other
rows. If the ages are not all the same, exactly one Weibull has their mean and their variance; if they are, none has.

The mean and the variance of a Weibull are its own: integrals over its density (`weibullMean`, `weibullVar`). `weibull_mean_eq` and `weibull_var_eq` work them out:
`alpha * Gamma (1 + t)` and `alpha ^ 2 * (Gamma (1 + 2 t) - Gamma (1 + t) ^ 2)` with `t = 1 / beta`.

The proof is the second one of `docs/proofs/direct_moments_and_spacings.rst` ("As a product"): `log (Gamma (1 + 2 t) / Gamma (1 + t) ^ 2)` is a limit of sums of terms
that all rise with `t`, and the first of them rises without limit.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureMoments

/-! ## The equation for the shape -/

/-- `G(t)`: the log of the mean square over the square of the mean, of the Weibull with the shape `1 / t`. -/
noncomputable def logRatio (t : ℝ) : ℝ := log (Gamma (1 + 2 * t)) - 2 * log (Gamma (1 + t))

/-- One term of the sum: `log ((1 + t / k) ^ 2 / (1 + 2 t / k))` with `k = m + 1`, and a number that does not hang on `t`. -/
noncomputable def term (m : ℕ) (t : ℝ) : ℝ := 2 * log (1 + t + m) - log (1 + 2 * t + m)

lemma term_rises (m : ℕ) {u w : ℝ} (hu : 0 ≤ u) (huw : u < w) : term m u < term m w := by
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  have hw := hu.trans_lt huw
  have p1 : 0 < 1 + u + m := by linarith
  have p2 : 0 < 1 + 2 * u + m := by linarith
  have p3 : 0 < 1 + w + m := by linarith
  have p4 : 0 < 1 + 2 * w + m := by linarith
  have key : (1 + u + m) ^ 2 * (1 + 2 * w + m) < (1 + w + m) ^ 2 * (1 + 2 * u + m) := by
    nlinarith [mul_pos (sub_pos.mpr huw) (show 0 < (1 + m) * (w + u) + 2 * u * w by nlinarith [mul_nonneg hu hw.le, mul_nonneg hm hw.le, mul_nonneg hm hu])]
  have k := log_lt_log (by positivity) key
  rw [log_mul (by positivity) p4.ne', log_mul (by positivity) p2.ne', log_pow, log_pow] at k
  unfold term
  push_cast at k; linarith

/-- The rise of `G` from `u` to `w` is the limit of that of the sums. -/
lemma rise_is_limit {u w : ℝ} (hu : 0 ≤ u) (hw : 0 ≤ w) :
    Tendsto (fun n : ℕ => ∑ m ∈ Finset.range (n + 1), (term m w - term m u)) atTop (𝓝 (logRatio w - logRatio u)) := by
  have lim : ∀ t, 0 ≤ t → Tendsto (fun n => BohrMollerup.logGammaSeq (1 + 2 * t) n - 2 * BohrMollerup.logGammaSeq (1 + t) n) atTop (𝓝 (logRatio t)) := fun t ht =>
    (BohrMollerup.tendsto_log_gamma (by linarith)).sub ((BohrMollerup.tendsto_log_gamma (by linarith)).const_mul 2)
  refine ((lim w hw).sub (lim u hu)).congr fun n => ?_
  simp only [BohrMollerup.logGammaSeq, term, Finset.sum_sub_distrib, ← Finset.mul_sum]
  ring

/-- `G` rises by more than its first term does. -/
lemma rise_ge {u w : ℝ} (hu : 0 ≤ u) (huw : u < w) : term 0 w - term 0 u ≤ logRatio w - logRatio u := by
  refine ge_of_tendsto (rise_is_limit hu (hu.trans huw.le)) (Eventually.of_forall fun n => ?_)
  exact Finset.single_le_sum (f := fun m => term m w - term m u) (fun m _ => (sub_pos.mpr (term_rises m hu huw)).le) (Finset.mem_range.mpr n.succ_pos)

lemma logRatio_mono : StrictMonoOn logRatio (Ici 0) := fun u hu w _ huw => by
  have := rise_ge hu huw
  have := term_rises 0 hu huw
  linarith

lemma logRatio_zero : logRatio 0 = 0 := by simp [logRatio]

lemma logRatio_continuous : ContinuousOn logRatio (Ici 0) := by
  have c : ∀ s : ℝ, 0 < s → ContinuousAt (fun s => log (Gamma s)) s := fun s hs => by
    refine (differentiableAt_Gamma fun m => ?_).continuousAt.log (Gamma_pos_of_pos hs).ne'
    exact (neg_lt_iff_pos_add.mpr (add_pos_of_pos_of_nonneg hs (Nat.cast_nonneg m))).ne'
  intro t ht
  have ht : 0 ≤ t := ht
  refine ContinuousAt.continuousWithinAt ?_
  have c1 : ContinuousAt (fun t : ℝ => log (Gamma (1 + 2 * t))) t := ContinuousAt.comp (f := fun t : ℝ => 1 + 2 * t) (c _ (by linarith)) (by fun_prop)
  have c2 : ContinuousAt (fun t : ℝ => log (Gamma (1 + t))) t := ContinuousAt.comp (f := fun t : ℝ => 1 + t) (c _ (by linarith)) (by fun_prop)
  exact c1.sub (c2.const_mul 2)

/-- `G` has no upper limit: it is at least `log ((1 + t) ^ 2 / (1 + 2 t))`. -/
lemma logRatio_unbounded (c : ℝ) : ∃ t, 0 < t ∧ c < logRatio t := by
  set s := 2 * exp |c| + 2 with hs
  have s0 : 0 < s := by positivity
  refine ⟨s, s0, ?_⟩
  have k := rise_ge le_rfl s0
  rw [logRatio_zero, sub_zero] at k
  refine lt_of_lt_of_le ?_ k
  have e : term 0 s - term 0 0 = log ((1 + s) ^ 2 / (1 + 2 * s)) := by
    rw [log_div (by positivity) (by positivity), log_pow]
    simp [term]
  rw [e, lt_log_iff_exp_lt (by positivity), lt_div_iff₀ (by positivity)]
  have k1 : exp c ≤ exp |c| := exp_le_exp.mpr (le_abs_self c)
  have k2 : exp |c| = s / 2 - 1 := by rw [hs]; ring
  have k3 := exp_pos c
  nlinarith

/-- Each value above 0 is taken once. -/
theorem one_shape {c : ℝ} (hc : 0 < c) : ∃! t, 0 < t ∧ logRatio t = c := by
  obtain ⟨T, hT, hT'⟩ := logRatio_unbounded c
  obtain ⟨t, ht, e⟩ := intermediate_value_Icc hT.le (logRatio_continuous.mono fun t ht => ht.1) ⟨by rw [logRatio_zero]; exact hc.le, hT'.le⟩
  have t0 : 0 < t := lt_of_le_of_ne ht.1 fun k => by rw [← k, logRatio_zero] at e; exact hc.ne e
  refine ⟨t, ⟨t0, e⟩, fun t' ⟨h1, h2⟩ => ?_⟩
  exact logRatio_mono.injOn (mem_Ici.mpr h1.le) (mem_Ici.mpr t0.le) (h2.trans e.symm)

/-! ## The mean and the variance of a Weibull -/

/-- The mean of the Weibull `(alpha, beta)`. -/
noncomputable def weibullMean (alpha beta : ℝ) : ℝ := ∫ x in Ioi 0, x * dens alpha beta x

/-- Its variance. -/
noncomputable def weibullVar (alpha beta : ℝ) : ℝ := ∫ x in Ioi 0, (x - weibullMean alpha beta) ^ 2 * dens alpha beta x

variable {a b : ℝ}

/-- `∫ x ^ k f(x) dx = alpha ^ k Gamma (1 + k / beta)`. -/
lemma power_mean (ha : 0 < a) (hb : 0 < b) {k : ℝ} (hk : 0 ≤ k) : ∫ x in Ioi 0, x ^ k * dens a b x = a ^ k * Gamma (1 + k * (1 / b)) ∧
    IntegrableOn (fun x => x ^ k * dens a b x) (Ioi 0) := by
  have hA : 0 < a ^ (-b) := rpow_pos_of_pos ha _
  have e : ∀ x ∈ Ioi (0 : ℝ), x ^ k * dens a b x = b * a ^ (-b) * (x ^ (b - 1 + k) * exp (-a ^ (-b) * x ^ b)) := by
    intro x hx
    have hx : 0 < x := hx
    have e1 : (x / a) ^ b = a ^ (-b) * x ^ b := by rw [div_rpow hx.le ha.le, rpow_neg ha.le]; ring
    have e2 : b / a * (x / a) ^ (b - 1) = b * a ^ (-b) * x ^ (b - 1) := by
      rw [div_rpow hx.le ha.le, rpow_neg ha.le, rpow_sub_one ha.ne' b]
      have := (rpow_pos_of_pos ha b).ne'
      field_simp
    rw [dens, e1, e2, rpow_add hx, neg_mul]; ring
  have val : ∫ x in Ioi 0, x ^ k * dens a b x = a ^ k * Gamma (1 + k * (1 / b)) := by
    rw [setIntegral_congr_fun measurableSet_Ioi e, integral_const_mul, integral_rpow_mul_exp_neg_mul_rpow hb (by linarith) hA, ← rpow_mul ha.le,
      show -b * (-(b - 1 + k + 1) / b) = b + k by field_simp; ring, rpow_add ha, rpow_neg ha.le, show (b - 1 + k + 1) / b = 1 + k * (1 / b) by field_simp; ring]
    have := (rpow_pos_of_pos ha b).ne'
    field_simp
  refine ⟨val, ?_⟩
  by_contra hn
  have h0 : ∫ x in Ioi 0, x ^ k * dens a b x = 0 := integral_undef hn
  rw [val] at h0
  have : 0 < a ^ k * Gamma (1 + k * (1 / b)) := mul_pos (rpow_pos_of_pos ha _) (Gamma_pos_of_pos (by positivity))
  exact this.ne' h0

/-- The mean of a Weibull is `alpha Gamma (1 + 1 / beta)`. -/
theorem weibull_mean_eq (ha : 0 < a) (hb : 0 < b) : weibullMean a b = a * Gamma (1 + 1 / b) := by
  have := (power_mean ha hb zero_le_one).1
  simpa [weibullMean] using this

/-- The density is one of a law: its chances add up to 1. -/
theorem weibull_total (ha : 0 < a) (hb : 0 < b) : ∫ x in Ioi 0, dens a b x = 1 := by
  have := (power_mean ha hb le_rfl).1
  simpa using this

/-- The variance of a Weibull is `alpha ^ 2 (Gamma (1 + 2 / beta) - Gamma (1 + 1 / beta) ^ 2)`. -/
theorem weibull_var_eq (ha : 0 < a) (hb : 0 < b) : weibullVar a b = a ^ 2 * (Gamma (1 + 2 * (1 / b)) - Gamma (1 + 1 / b) ^ 2) := by
  obtain ⟨v0, i0⟩ := power_mean ha hb (le_refl (0 : ℝ))
  obtain ⟨v1, i1⟩ := power_mean ha hb (zero_le_one (α := ℝ))
  obtain ⟨v2, i2⟩ := power_mean ha hb (zero_le_two (α := ℝ))
  set m := weibullMean a b with hm
  have em : m = a * Gamma (1 + 1 / b) := weibull_mean_eq ha hb
  have e : ∀ x ∈ Ioi (0 : ℝ), (x - m) ^ 2 * dens a b x = x ^ (2 : ℝ) * dens a b x - 2 * m * (x ^ (1 : ℝ) * dens a b x) + m ^ 2 * (x ^ (0 : ℝ) * dens a b x) := by
    intro x _
    rw [rpow_two, rpow_one, rpow_zero]; ring
  have s1 : ∫ x in Ioi 0, (x ^ (2 : ℝ) * dens a b x - 2 * m * (x ^ (1 : ℝ) * dens a b x)) = _ := integral_sub i2 (i1.const_mul (2 * m))
  have s2 : ∫ x in Ioi 0, (x ^ (2 : ℝ) * dens a b x - 2 * m * (x ^ (1 : ℝ) * dens a b x) + m ^ 2 * (x ^ (0 : ℝ) * dens a b x)) = _ :=
    integral_add (i2.sub (i1.const_mul (2 * m))) (i0.const_mul (m ^ 2))
  rw [weibullVar, ← hm, setIntegral_congr_fun measurableSet_Ioi e, s2, s1, integral_const_mul, integral_const_mul, v0, v1, v2, em]
  simp only [rpow_two, rpow_one, rpow_zero, zero_mul, add_zero, Gamma_one, one_mul, mul_one]
  ring

/-- **Theorem 4** for the Weibull: for a mean and a variance above 0 there is exactly one Weibull that has them. -/
theorem one_weibull_by_moments {m v : ℝ} (hm : 0 < m) (hv : 0 < v) :
    ∃! θ : ℝ × ℝ, (0 < θ.1 ∧ 0 < θ.2) ∧ weibullMean θ.1 θ.2 = m ∧ weibullVar θ.1 θ.2 = v := by
  have hc : 0 < log (1 + v / m ^ 2) := log_pos (by have := div_pos hv (pow_pos hm 2); linarith)
  obtain ⟨t, ⟨t0, ht⟩, honly⟩ := one_shape hc
  -- the two equations, for a mean that is right, are `G (1 / b) = log (1 + v / m ^ 2)`
  have key : ∀ a b, 0 < a → 0 < b → a * Gamma (1 + 1 / b) = m → (weibullVar a b = v ↔ logRatio (1 / b) = log (1 + v / m ^ 2)) := by
    intro a b ha hb e
    have g1 : 0 < Gamma (1 + 1 / b) := Gamma_pos_of_pos (by positivity)
    have g2 : 0 < Gamma (1 + 2 * (1 / b)) := Gamma_pos_of_pos (by positivity)
    have e1 : logRatio (1 / b) = log (Gamma (1 + 2 * (1 / b)) / Gamma (1 + 1 / b) ^ 2) := by
      rw [log_div g2.ne' (by positivity), log_pow]; rfl
    rw [weibull_var_eq ha hb, e1, (log_injOn_pos.eq_iff (mem_Ioi.mpr (by positivity)) (mem_Ioi.mpr (by positivity))), ← e]
    generalize Gamma (1 + 1 / b) = p at *
    generalize Gamma (1 + 2 * (1 / b)) = q at *
    constructor
    · rintro rfl; field_simp; ring
    · intro k
      field_simp at k
      linarith
  have b0 : 0 < 1 / t := one_div_pos.mpr t0
  have gt : 0 < Gamma (1 + t) := Gamma_pos_of_pos (by linarith)
  refine ⟨(m / Gamma (1 + t), 1 / t), ⟨⟨div_pos hm gt, b0⟩, ?_, ?_⟩, ?_⟩
  · rw [weibull_mean_eq (div_pos hm gt) b0, one_div_one_div]; field_simp
  · refine (key _ _ (div_pos hm gt) b0 (by rw [one_div_one_div]; field_simp)).mpr ?_
    rw [one_div_one_div]; exact ht
  · rintro ⟨a, b⟩ ⟨⟨ha, hb⟩, e1, e2⟩
    have e1' : a * Gamma (1 + 1 / b) = m := by rw [← weibull_mean_eq ha hb]; exact e1
    have k := honly (1 / b) ⟨one_div_pos.mpr hb, (key a b ha hb e1').mp e2⟩
    have g1 : 0 < Gamma (1 + 1 / b) := Gamma_pos_of_pos (by have := one_div_pos.mpr hb; linarith)
    rw [k] at e1' g1
    refine Prod.ext ?_ ?_
    · show a = m / Gamma (1 + t)
      rw [← e1']; field_simp
    · show b = 1 / t
      rw [← k, one_div_one_div]

/-- Every Weibull has a mean and a variance above 0. -/
lemma moments_pos (ha : 0 < a) (hb : 0 < b) : 0 < weibullMean a b ∧ 0 < weibullVar a b := by
  have hb' := one_div_pos.mpr hb
  have g1 : 0 < Gamma (1 + 1 / b) := Gamma_pos_of_pos (by linarith)
  have g2 : 0 < Gamma (1 + 2 * (1 / b)) := Gamma_pos_of_pos (by linarith)
  refine ⟨by rw [weibull_mean_eq ha hb]; positivity, ?_⟩
  rw [weibull_var_eq ha hb]
  refine mul_pos (by positivity) (sub_pos.mpr ?_)
  have k := logRatio_mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hb'.le) hb'
  rw [logRatio_zero, logRatio] at k
  rw [← log_lt_log_iff (by positivity) g2, log_pow]
  push_cast; linarith

/-! ## The ages of a sample -/

/-- The mean of the ages of the rows, by the number of units in each. -/
noncomputable def sampleMean (rows : List Row) : ℝ := (rows.map fun row => row.n * row.aliveAt).sum / (rows.map Row.n).sum

/-- Their variance: the mean of the squares of the distances to the mean. -/
noncomputable def sampleVar (rows : List Row) : ℝ := (rows.map fun row => row.n * (row.aliveAt - sampleMean rows) ^ 2).sum / (rows.map Row.n).sum

/-- What a fit by moments takes: one row or more, of failures at known ages, none below 0. (`Row.aliveAt` is then the age.) -/
def OnlyFailures (rows : List Row) : Prop := rows ≠ [] ∧ ∀ row ∈ rows, 0 < row.n ∧ ∃ x, row.seen = .failedAt x ∧ 0 ≤ x

/-- Two failures have different ages. -/
def TwoDifferent (rows : List Row) : Prop := ∃ r₁ ∈ rows, ∃ r₂ ∈ rows, r₁.aliveAt ≠ r₂.aliveAt

variable {rows : List Row}

lemma plain_total_pos (h : OnlyFailures rows) : 0 < (rows.map Row.n).sum := by
  refine List.sum_pos _ (fun y hy => ?_) (by simpa using h.1)
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
  exact (h.2 row hr).1

lemma aliveAt_nonneg (h : OnlyFailures rows) {row : Row} (hr : row ∈ rows) : 0 ≤ row.aliveAt := by
  obtain ⟨-, x, hs, hx⟩ := h.2 row hr
  rw [Row.aliveAt, hs]; exact hx

lemma sample_pos (h : OnlyFailures rows) (h2 : TwoDifferent rows) : 0 < sampleMean rows ∧ 0 < sampleVar rows := by
  obtain ⟨r₁, m₁, r₂, m₂, hne⟩ := h2
  have hN := plain_total_pos h
  have pos : ∀ f : Row → ℝ, (∀ row ∈ rows, 0 ≤ f row) → (∃ row ∈ rows, 0 < f row) → 0 < (rows.map f).sum := by
    rintro f h0 ⟨row, hr, h1⟩
    exact h1.trans_le (List.single_le_sum (fun y hy => by obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy; exact h0 row hr) _ (List.mem_map_of_mem hr))
  constructor
  · refine div_pos (pos _ (fun row hr => mul_nonneg (h.2 row hr).1.le (aliveAt_nonneg h hr)) ?_) hN
    rcases (aliveAt_nonneg h m₁).eq_or_lt with e | e
    · exact ⟨r₂, m₂, mul_pos (h.2 r₂ m₂).1 (lt_of_le_of_ne (aliveAt_nonneg h m₂) (e ▸ hne))⟩
    · exact ⟨r₁, m₁, mul_pos (h.2 r₁ m₁).1 e⟩
  · refine div_pos (pos _ (fun row hr => mul_nonneg (h.2 row hr).1.le (sq_nonneg _)) ?_) hN
    by_cases e : r₁.aliveAt = sampleMean rows
    · exact ⟨r₂, m₂, mul_pos (h.2 r₂ m₂).1 (by have : r₂.aliveAt - sampleMean rows ≠ 0 := fun k => hne (by rw [e]; linarith); positivity)⟩
    · exact ⟨r₁, m₁, mul_pos (h.2 r₁ m₁).1 (by have := sub_ne_zero.mpr e; positivity)⟩

/-- **Theorem 4** for the Weibull and a sample: exactly one Weibull has the mean and the variance of the ages if they are not all the same, and none has if they are. -/
theorem moments_fit_iff (h : OnlyFailures rows) :
    ((∃! θ : ℝ × ℝ, (0 < θ.1 ∧ 0 < θ.2) ∧ weibullMean θ.1 θ.2 = sampleMean rows ∧ weibullVar θ.1 θ.2 = sampleVar rows) ↔ TwoDifferent rows) ∧
      ((∃ a b, 0 < a ∧ 0 < b ∧ weibullMean a b = sampleMean rows ∧ weibullVar a b = sampleVar rows) ↔ TwoDifferent rows) := by
  have none : ∀ a b, 0 < a → 0 < b → weibullVar a b = sampleVar rows → TwoDifferent rows := by
    intro a b ha hb e
    by_contra hn
    have same : ∀ r₁ ∈ rows, ∀ r₂ ∈ rows, r₁.aliveAt = r₂.aliveAt := by simpa [TwoDifferent] using hn
    obtain ⟨r, hr⟩ := List.exists_mem_of_ne_nil _ h.1
    have hN := plain_total_pos h
    have em : sampleMean rows = r.aliveAt := by
      rw [sampleMean, div_eq_iff hN.ne', ← List.sum_map_mul_left]
      exact congrArg List.sum (List.map_congr_left fun row hr' => by rw [same row hr' r hr]; ring)
    have ev : sampleVar rows = 0 := by
      rw [sampleVar, List.sum_eq_zero, zero_div]
      intro y hy
      obtain ⟨row, hr', rfl⟩ := List.mem_map.mp hy
      rw [em, same row hr' r hr]; ring
    exact (moments_pos ha hb).2.ne' (e.trans ev)
  have one : TwoDifferent rows → ∃! θ : ℝ × ℝ, (0 < θ.1 ∧ 0 < θ.2) ∧ weibullMean θ.1 θ.2 = sampleMean rows ∧ weibullVar θ.1 θ.2 = sampleVar rows := fun h2 => by
    obtain ⟨h1, h2⟩ := sample_pos h h2
    exact one_weibull_by_moments h1 h2
  constructor
  · exact ⟨fun ⟨_, ⟨⟨h1, h2⟩, _, e⟩, _⟩ => none _ _ h1 h2 e, one⟩
  · refine ⟨fun ⟨a, b, ha, hb, _, e⟩ => none a b ha hb e, fun k => ?_⟩
    obtain ⟨θ, ⟨⟨h1, h2⟩, h3, h4⟩, -⟩ := one k
    exact ⟨θ.1, θ.2, h1, h2, h3, h4⟩

end Surpyval.MeasureMoments

#print axioms Surpyval.MeasureMoments.one_shape
#print axioms Surpyval.MeasureMoments.weibull_mean_eq
#print axioms Surpyval.MeasureMoments.weibull_var_eq
#print axioms Surpyval.MeasureMoments.one_weibull_by_moments
#print axioms Surpyval.MeasureMoments.moments_fit_iff
