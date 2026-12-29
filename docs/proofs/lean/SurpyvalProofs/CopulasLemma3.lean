import SurpyvalProofs.CopulasBest
import SurpyvalProofs.CopulasLemma2

/-!
# Lemma 3 of copulas.rst, from independence on

`docs/proofs/copulas.rst`, Lemma 3: `out_bound` holds from some `θ` on; up to there the likelihood of a row is
continuous, so bounded.
-/

open Set Filter Topology

namespace Surpyval.CopulasRows

/-- A bound far out, for a function that is continuous, is one everywhere. -/
lemma bound_all {f h : ℝ → ℝ} {t0 : ℝ} (hf : ContinuousOn f (Ici t0)) (hh : ContinuousOn h (Ici t0))
    (pos : ∀ t ∈ Ici t0, 0 < h t) {C : ℝ} (far : ∀ᶠ t in atTop, f t ≤ C * h t) :
    ∃ C > 0, ∀ t ∈ Ici t0, f t ≤ C * h t := by
  obtain ⟨T, hT⟩ := far.exists_forall_of_atTop
  have c : ContinuousOn (fun t => f t / h t) (Icc t0 (max T t0)) :=
    (hf.div hh fun t ht => (pos t ht).ne').mono Icc_subset_Ici_self
  obtain ⟨m, -, hm⟩ := isCompact_Icc.exists_isMaxOn ⟨t0, le_rfl, le_max_right _ _⟩ c
  refine ⟨max 1 (max C (f m / h m)), lt_max_of_lt_left one_pos, fun t ht => ?_⟩
  have p := pos t ht
  rcases le_total T t with k | k
  · exact (hT t k).trans (mul_le_mul_of_nonneg_right ((le_max_left _ _).trans (le_max_right _ _)) p.le)
  · have := hm (show t ∈ Icc t0 (max T t0) from ⟨ht, k.trans (le_max_left _ _)⟩)
    have : f t / h t ≤ f m / h m := this
    rw [div_le_iff₀ p] at this
    exact this.trans (mul_le_mul_of_nonneg_right ((le_max_right _ _).trans (le_max_right _ _)) p.le)

variable {G : ℝ → Gen} {γ : ℝ → ℝ} {t0 : ℝ}

lemma like_cont_row (hG : Family G γ t0) {s : Says} (hs : s.Legal) : ContinuousOn (fun t => (G t).like s) (Ici t0) :=
  fun t ht => (hG.moves t ht).like hs

lemma base_cont (h0 : 0 ≤ t0) (D : ℕ) : ContinuousOn (fun t : ℝ => (1 + t) ^ D) (Ici t0) ∧
    ∀ t ∈ Ici t0, 0 < (1 + t) ^ D :=
  ⟨by fun_prop, fun t ht => pow_pos (by have := h0.trans ht; linarith) D⟩

/-- **Lemma 3** of copulas.rst, first sentence: a row that is ruled out, at every parameter. -/
theorem lemma3_out (hG : Family G γ t0) (h0 : 0 ≤ t0) {s : Says} (hs : s.Legal) (h : ∀ p, ¬s.Can p) (D : ℕ) :
    ∃ d > 0, ∃ C > 0, ∀ t ∈ Ici t0, (G t).like s ≤ C * ((1 + t) ^ D * Real.exp (-(t * d))) := by
  obtain ⟨d, d0, C, C0, N, far⟩ := out_bound hG.runs hs h
  obtain ⟨bc, bp⟩ := base_cont h0 D
  refine ⟨d / 2, half_pos d0, bound_all (C := C) (like_cont_row hG hs) (bc.mul (by fun_prop))
    (fun t ht => mul_pos (bp t ht) (Real.exp_pos _)) ?_⟩
  -- the power goes into the exponential
  have pw : Tendsto (fun t : ℝ => t ^ N * Real.exp (-(d / 2) * t)) atTop (𝓝 0) := by
    have := Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero N
    have k := (this.comp (tendsto_id.const_mul_atTop (half_pos d0))).const_mul (((d / 2) ^ N)⁻¹)
    rw [mul_zero] at k
    refine k.congr fun t => ?_
    simp only [Function.comp, id]
    rw [mul_pow, ← neg_mul]; field_simp
  filter_upwards [far, pw.eventually_le_const one_pos, eventually_ge_atTop 0] with t h1 h2 h3
  have e : Real.exp (-(d * t)) = Real.exp (-(d / 2) * t) * Real.exp (-(t * (d / 2))) := by
    rw [← Real.exp_add]; ring_nf
  have q := Real.exp_pos (-(t * (d / 2)))
  have one : (1 : ℝ) ≤ (1 + t) ^ D := one_le_pow₀ (by linarith)
  calc (G t).like s ≤ C * t ^ N * Real.exp (-(d * t)) := h1
    _ = C * (t ^ N * Real.exp (-(d / 2) * t) * Real.exp (-(t * (d / 2)))) := by rw [e]; ring
    _ ≤ C * ((1 + t) ^ D * Real.exp (-(t * (d / 2)))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (h2.trans one) q.le) C0.le

/-- **Lemma 3** of copulas.rst, second sentence: any other row of `D` series. -/
theorem lemma3_other (hG : Family G γ t0) (h0 : 0 ≤ t0) {s : Says} (hs : s.Legal) (h : ∃ p, s.Can p) {D : ℕ}
    (hD : s.seen.length ≤ D) : ∃ C > 0, ∀ t ∈ Ici t0, (G t).like s ≤ C * (1 + t) ^ (D - 1) := by
  obtain ⟨bc, bp⟩ := base_cont h0 (D - 1)
  by_cases n : s.seen = []
  · refine ⟨1, one_pos, fun t ht => ?_⟩
    have g := hG.good t ht
    have : (G t).like s ≤ 1 := by
      obtain ⟨l, r⟩ := s
      simp only at n; subst n
      simpa [Gen.like] using g.rng_le_one hs.2 (le_refl (0 : ℝ))
    rw [one_mul]
    exact this.trans (one_le_pow₀ (by have := h0.trans ht; linarith))
  · obtain ⟨p, hp⟩ := h
    refine bound_all (C := (γ p)⁻¹ ^ s.seen.length * rng (logs (γ p)) flat s.seen.length (s.ranges.map (place p))
      s.seen.length + 1) (like_cont_row hG hs) bc bp ?_
    have L := seen_limit hG.runs hs n hp
    have P := seen_limit_pos hG.runs hs n hp
    filter_upwards [L.eventually_le_const (lt_add_one _), eventually_ge_atTop 1] with t h1 h2
    have tp : 0 < t ^ (s.seen.length - 1) := pow_pos (by linarith) _
    rw [div_le_iff₀ tp] at h1
    refine h1.trans (mul_le_mul_of_nonneg_left ?_ (by linarith))
    calc t ^ (s.seen.length - 1) ≤ (1 + t) ^ (s.seen.length - 1) := pow_le_pow_left₀ (by linarith) (by linarith) _
      _ ≤ (1 + t) ^ (D - 1) := pow_le_pow_right₀ (by linarith) (by omega)

/-- **The limit for `S = 0`** (copulas.rst, after Theorem 1): if the likelihood of each row over its power of `θ`
tends to a number above 0, the log-likelihood tends to the sum of the logs of these, by the weights. -/
theorem zero_limit (G : ℝ → Gen) (rows : List Row) (w : Row → ℝ) (hw : ∀ r ∈ rows, 0 < w r)
    (like0 : ∀ r ∈ rows, ∀ᶠ t in atTop, 0 < (G t).like r.told)
    (h : ∀ r ∈ rows, Tendsto (fun t : ℝ => (G t).like r.told / t ^ r.told.power) atTop (𝓝 (w r)))
    (S0 : powerSum rows = 0) :
    Tendsto (fun t => logLik rows (G t)) atTop (𝓝 (rows.map fun r => r.n * Real.log (w r)).sum) := by
  have all : ∀ rows : List Row, (∀ r ∈ rows, 0 < w r) → (∀ r ∈ rows, ∀ᶠ t in atTop, 0 < (G t).like r.told) →
      (∀ r ∈ rows, Tendsto (fun t : ℝ => (G t).like r.told / t ^ r.told.power) atTop (𝓝 (w r))) →
      Tendsto (fun t => logLik rows (G t) - powerSum rows * Real.log t) atTop
        (𝓝 (rows.map fun r => r.n * Real.log (w r)).sum) := by
    intro rows
    induction rows with
    | nil => intro _ _ _; simp [logLik, powerSum]
    | cons r rows ih =>
      intro h1 h2 h3
      have m := List.mem_cons_self (a := r) (l := rows)
      have one := ((h3 r m).log (h1 r m).ne').const_mul r.n
      have rest := ih (fun q hq => h1 q (List.mem_cons_of_mem r hq)) (fun q hq => h2 q (List.mem_cons_of_mem r hq))
        fun q hq => h3 q (List.mem_cons_of_mem r hq)
      simp only [List.map_cons, List.sum_cons]
      refine (one.add rest).congr' ?_
      filter_upwards [h2 r m, eventually_gt_atTop 0] with t a b
      rw [Real.log_div a.ne' (Real.rpow_pos_of_pos b _).ne', Real.log_rpow b]
      simp only [logLik, powerSum, List.map_cons, List.sum_cons]
      ring
  have := all rows hw like0 h
  simpa only [S0, zero_mul, sub_zero] using this

end Surpyval.CopulasRows

#print axioms Surpyval.CopulasRows.lemma3_out
#print axioms Surpyval.CopulasRows.lemma3_other
#print axioms Surpyval.CopulasRows.zero_limit
