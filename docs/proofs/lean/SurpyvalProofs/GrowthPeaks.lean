import SurpyvalProofs.GrowthTwo
import SurpyvalProofs.GrowthZeros

/-!
# Growth models: a ceiling for the number of peaks

Theorem 4a of `docs/proofs/growth.rst`. `K` is the number of different counted intervals (`cells`), `J` that of different stretches (`spells`). `P` is the same at every shape, or it has at most `2 ^ (K + 1) J` peaks and `2 ^ (K + 2) J - 1` places with the slope 0; for `YamadaDelayedS` at most `(K + 3) 2 ^ (K + 1) J - 1` such places.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory Polynomial
open scoped Pointwise

namespace Surpyval.GrowthPeaks

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthZeros

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-- The degree of the polynomials: 1 for `YamadaDelayedS`. -/
def deg : Kind → ℕ
  | .yamada => 1
  | _ => 0

/-- An integral of the rate is `E / s ^ (deg + 1)`, with `E` a sum of two exponentials at most. -/
lemma cell_rep (K : Kind) {l r : ℝ} (h : Times l r) : ∃ (L : Finset ℝ) (E E' : ℝ → ℝ), L.card ≤ 2 ∧ Rep (deg K) L E ∧ Rep (deg K) L E' ∧ (∀ s, HasDerivAt E (E' s) s) ∧ (K = .cox → E 0 = 0) ∧
    ∀ s ∈ K.shapes, s ≠ 0 → it (fun z => z) (Tm K l r) s = E s / s ^ (deg K + 1) := by
  classical
  have two : ∀ a b : ℝ, ({a, b} : Finset ℝ).card ≤ 2 := fun a b => Finset.card_le_two
  -- a polynomial for each of two exponents
  have rep : ∀ (n : ℕ) (a b : ℝ), a ≠ b → ∀ p q : ℝ[X], p.natDegree ≤ n → q.natDegree ≤ n → Rep n {a, b} fun s => p.eval s * exp (a * s) + q.eval s * exp (b * s) := fun n a b hab p q hp hq =>
    ⟨fun l => if l = a then p else q, fun l => by show (if l = a then p else q).natDegree ≤ n; split_ifs <;> assumption, fun s => by rw [Finset.sum_pair hab]; simp [hab.symm]⟩
  have ex : ∀ a s : ℝ, HasDerivAt (fun s => exp (a * s)) (a * exp (a * s)) s := fun a s => (((hasDerivAt_id s).const_mul a).exp).congr_deriv (by simp only [id]; ring)
  have h0 := h.1
  have h1 := h.2
  -- the form without a weight, between `a` and `b`
  have plain : ∀ a b : ℝ, a < b → deg K = 0 → (∀ s ∈ K.shapes, it (fun z => z) (Tm K l r) s = ∫ z in a..b, exp (s * z)) → ∃ (L : Finset ℝ) (E E' : ℝ → ℝ), L.card ≤ 2 ∧ Rep (deg K) L E ∧ Rep (deg K) L E' ∧ (∀ s, HasDerivAt E (E' s) s) ∧ (K = .cox → E 0 = 0) ∧
      ∀ s ∈ K.shapes, s ≠ 0 → it (fun z => z) (Tm K l r) s = E s / s ^ (deg K + 1) := fun a b hab hd hi => by
    rw [hd]
    refine ⟨{b, a}, fun s => (1 : ℝ[X]).eval s * exp (b * s) + (-1 : ℝ[X]).eval s * exp (a * s), fun s => (C b).eval s * exp (b * s) + (-C a).eval s * exp (a * s), two _ _, rep 0 b a hab.ne' _ _ (by simp) (by simp), rep 0 b a hab.ne' _ _ (by simp) (by simp), fun s => ?_, fun _ => by simp, fun s hs hs0 => ?_⟩
    · simp only [eval_one, eval_neg, eval_C]
      exact (((ex b s).const_mul 1).add ((ex a s).const_mul (-1))).congr_deriv (by ring)
    · have d : ∀ z ∈ uIcc a b, HasDerivAt (fun z => exp (s * z) / s) (exp (s * z)) z := fun z _ => ((ex s z).div_const s).congr_deriv (by field_simp)
      rw [hi s hs, intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _)]
      simp only [eval_one, eval_neg, zero_add, pow_one, mul_comm s]; ring
  have toI : ∀ {a b : ℝ} (f : ℝ → ℝ), a ≤ b → ∫ z in Ioo a b, f z = ∫ z in a..b, f z := fun f hab => by
    rw [intervalIntegral.integral_of_le hab, integral_Ioc_eq_integral_Ioo]
  cases K with
  | goel => exact plain (-r) (-l) (by linarith) rfl fun s _ => by rw [it, integral_Tm h, ← toI _ (by linarith)]; simp only [span, Span.set, rho, one_mul]
  | rayleigh => exact plain (-r ^ 2 / 2) (-l ^ 2 / 2) (by nlinarith) rfl fun s _ => by rw [it, integral_Tm h, ← toI _ (by nlinarith)]; simp only [span, Span.set, rho, one_mul]
  | cox => exact plain l r h1 rfl fun s _ => by rw [it, integral_Tm h, ← toI _ h1.le]; simp only [span, Span.set, rho, one_mul]
  | power =>
    by_cases hl : l = 0
    · subst hl
      refine ⟨{log r}, fun s => exp (log r * s), fun s => log r * exp (log r * s), by simp, ⟨fun _ => 1, fun _ => by simp [deg], fun s => by simp⟩, ⟨fun _ => C (log r), fun _ => by simp [deg], fun s => by simp⟩, fun s => ex _ s, fun e => absurd e (by simp), fun s hs _ => ?_⟩
      have hs : 0 < s := hs
      have p := it_pos (Tm_ne (K := .power) h) (dm_of h (Or.inl hs))
      have := GrowthEnds.lg_from0 h1 hs
      unfold lg at this
      rw [← exp_log p, this, exp_sub, exp_log hs]; simp [deg, mul_comm]
    · have l0 : 0 < l := lt_of_le_of_ne h0 (Ne.symm hl)
      exact plain (log l) (log r) (log_lt_log l0 h1) rfl fun s _ => by rw [it, integral_Tm h, ← toI _ (log_le_log l0 h1.le)]; simp only [span, Span.set, rho, one_mul, ite_eq_right hl]
  | yamada =>
    have ne : -l ≠ -r := by linarith |> fun h : l ≠ r => fun e => h (neg_injective e)
    refine ⟨{-l, -r}, fun s => (1 + C l * X : ℝ[X]).eval s * exp (-l * s) + (-(1 + C r * X) : ℝ[X]).eval s * exp (-r * s), fun s => (-(C (l ^ 2) * X) : ℝ[X]).eval s * exp (-l * s) + (C (r ^ 2) * X : ℝ[X]).eval s * exp (-r * s), two _ _,
      rep 1 _ _ ne _ _ (by compute_degree) (by compute_degree), rep 1 _ _ ne _ _ (by compute_degree) (by compute_degree), fun s => ?_, fun e => absurd e (by simp), fun s hs hs0 => ?_⟩
    · simp only [eval_add, eval_mul, eval_neg, eval_one, eval_C, eval_X]
      have a : ∀ q : ℝ, HasDerivAt (fun s => (1 + q * s) * exp (-q * s)) (-(q ^ 2 * s) * exp (-q * s)) s := fun q => by
        refine ((((hasDerivAt_id s).const_mul q).const_add 1).mul (ex (-q) s)).congr_deriv ?_
        simp only [id]; ring
      have b := (a l).sub (a r)
      refine (b.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)).congr_deriv ?_
      · simp only [Pi.sub_apply]; ring
      · ring
    · have d : ∀ z ∈ uIcc (-r) (-l), HasDerivAt (fun z => (-z / s + 1 / s ^ 2) * exp (s * z)) (-z * exp (s * z)) z := fun z _ => by
        refine (((((hasDerivAt_id z).neg).div_const s).add_const (1 / s ^ 2)).mul (ex s z)).congr_deriv ?_
        simp only [id, Pi.neg_apply]; field_simp; ring
      have e1 : it (fun z => z) (Tm .yamada l r) s = ∫ z in (-r)..(-l), -z * exp (s * z) := by
        rw [it, integral_Tm h, ← toI _ (by linarith)]; simp only [span, Span.set, rho]
      rw [e1, intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _)]
      simp only [eval_add, eval_mul, eval_neg, eval_one, eval_C, eval_X, deg]
      rw [show s * -l = -l * s by ring, show s * -r = -r * s by ring]
      field_simp; ring

open Classical in
/-- The different counted intervals, and the different stretches. -/
noncomputable def cells (D : History ι κ σ) : Finset (ℝ × ℝ) := Finset.univ.image fun k => (D.l k, D.r k)
open Classical in
noncomputable def spells (D : History ι κ σ) : Finset (ℝ × ℝ) := Finset.univ.image fun j => (D.a j, D.e j)

lemma alg {s w : ℝ} (hs : s ≠ 0) (hw : w ≠ 0) (w' g p : ℝ) : s * w * p * (w' / w - g / s) = (s * w' - g * w) * p := by field_simp

/-- The slope of `P`, times what makes it a sum of exponentials. -/
lemma slope_rep (h : D.Legal) : ∃ (L : Finset ℝ) (F : ℝ → ℝ), L.card ≤ 2 ^ ((cells D).card + 1) * (spells D).card ∧ Rep (deg K * ((cells D).card + 1) + 1) L F ∧ (∀ s ∈ K.shapes, slopeP K D s = 0 → F s = 0) ∧ ∀ s ∈ K.shapes, s ≠ 0 → F s = 0 → slopeP K D s = 0 := by
  classical
  have tc : ∀ c ∈ cells D, Times c.1 c.2 := fun c hc => by obtain ⟨k, -, rfl⟩ := Finset.mem_image.1 hc; exact h.cell k
  have tb : ∀ c ∈ spells D, Times c.1 c.2 := fun c hc => by obtain ⟨j, -, rfl⟩ := Finset.mem_image.1 hc; exact h.watch j
  have rc : ∀ c : ℝ × ℝ, ∃ (L : Finset ℝ) (E E' : ℝ → ℝ), Times c.1 c.2 → L.card ≤ 2 ∧ Rep (deg K) L E ∧ Rep (deg K) L E' ∧ (∀ s, HasDerivAt E (E' s) s) ∧ (K = .cox → E 0 = 0) ∧ ∀ s ∈ K.shapes, s ≠ 0 → it (fun z => z) (Tm K c.1 c.2) s = E s / s ^ (deg K + 1) := fun c => by
    by_cases t : Times c.1 c.2
    · obtain ⟨L, E, E', p⟩ := cell_rep K t; exact ⟨L, E, E', fun _ => p⟩
    · exact ⟨∅, fun _ => 0, fun _ => 0, fun t' => absurd t' t⟩
  choose Lc E E' hE using rc
  -- weights of the different ones
  set nc : ℝ × ℝ → ℝ := fun c => ∑ k ∈ Finset.univ.filter (fun k => (D.l k, D.r k) = c), D.n k with hnc
  set mb : ℝ × ℝ → ℝ := fun c => ((Finset.univ.filter fun j => (D.a j, D.e j) = c).card : ℝ) with hmb
  have sumk : ∀ f : ℝ × ℝ → ℝ, ∑ k, D.n k * f (D.l k, D.r k) = ∑ c ∈ cells D, nc c * f c := fun f => by
    rw [← Finset.sum_fiberwise_of_maps_to (g := fun k => (D.l k, D.r k)) (t := cells D) fun k hk => Finset.mem_image_of_mem _ hk]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [hnc]; simp only; rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun k hk => by rw [(Finset.mem_filter.1 hk).2]
  have sumj : ∀ f : ℝ × ℝ → ℝ, ∑ j, f (D.a j, D.e j) = ∑ c ∈ spells D, mb c * f c := fun f => by
    rw [← Finset.sum_fiberwise_of_maps_to (g := fun j => (D.a j, D.e j)) (t := spells D) fun j hj => Finset.mem_image_of_mem _ hj]
    refine Finset.sum_congr rfl fun c _ => ?_
    rw [Finset.sum_congr rfl fun j hj => by rw [(Finset.mem_filter.1 hj).2], Finset.sum_const, nsmul_eq_mul]
  set g : ℝ := (deg K : ℝ) + 1 with hg
  set W : ℝ → ℝ := fun s => ∑ c ∈ spells D, mb c * E c s with hW
  set W' : ℝ → ℝ := fun s => ∑ c ∈ spells D, mb c * E' c s with hW'
  set LW : Finset ℝ := (spells D).biUnion Lc with hLW
  set LA : Finset ℝ := ∑ c ∈ cells D, Lc c with hLA
  set PA : ℝ → ℝ := fun s => ∏ c ∈ cells D, E c s with hPA
  set T : ℝ × ℝ → ℝ → ℝ := fun c s => (s * E' c s - g * E c s) * ∏ c' ∈ (cells D).erase c, E c' s with hT
  set F : ℝ → ℝ := fun s => Zx K D * s * (W s * PA s) + ∑ c ∈ cells D, nc c * (W s * T c s) - D.N * ((s * W' s - g * W s) * PA s) with hF
  -- it is `s W Π E` times the slope
  have key : ∀ s ∈ K.shapes, s ≠ 0 → F s = s * W s * PA s * slopeP K D s ∧ s * W s * PA s ≠ 0 := fun s hs s0 => by
    have pw : s ^ (deg K + 1) ≠ 0 := pow_ne_zero _ s0
    have nz : ∀ c, Times c.1 c.2 → E c s ≠ 0 := fun c t e => by
      have := (hE c t).2.2.2.2.2 s hs s0
      rw [e, zero_div] at this
      exact (it_pos (Tm_ne t) (dm_of t (Or.inl hs))).ne' this
    have near : ∀ᶠ u in 𝓝 s, u ∈ K.shapes ∧ u ≠ 0 := by filter_upwards [shapes_open.mem_nhds hs, isOpen_ne.mem_nhds s0] with u a b using ⟨a, b⟩
    -- the mean over an interval
    have mean : ∀ (μ : Measure ℝ) (e e' : ℝ → ℝ), s ∈ Dm (fun z => z) μ → HasDerivAt e (e' s) s → e s ≠ 0 → (∀ u ∈ K.shapes, u ≠ 0 → it (fun z => z) μ u = e u / u ^ (deg K + 1)) → mn (fun z => z) μ s = e' s / e s - g / s := fun μ e e' dm de ne hu => by
      have d1 : HasDerivAt (it (fun z => z) μ) (∫ z, z * exp (s * z) ∂μ) s := ProbabilityTheory.hasDerivAt_mgf dm
      have d2 : HasDerivAt (it (fun z => z) μ) ((e' s * s ^ (deg K + 1) - e s * ((deg K + 1 : ℕ) * s ^ deg K)) / (s ^ (deg K + 1)) ^ 2) s := by
        refine (de.div (hasDerivAt_pow (deg K + 1) s) pw).congr_of_eventuallyEq ?_
        filter_upwards [near] with u hu' using hu u hu'.1 hu'.2
      unfold mn
      rw [d1.unique d2, hu s hs s0, hg, pow_succ]; push_cast
      have := pow_ne_zero (deg K) s0
      field_simp
    have mk : ∀ c ∈ cells D, mn (fun z => z) (Tm K c.1 c.2) s = E' c s / E c s - g / s := fun c hc => mean _ _ _ (dm_of (tc c hc) (Or.inl hs)) ((hE c (tc c hc)).2.2.2.1 s) (nz c (tc c hc)) (hE c (tc c hc)).2.2.2.2.2
    have itW : ∀ u ∈ K.shapes, u ≠ 0 → it (fun z => z) (Wm K D) u = W u / u ^ (deg K + 1) := fun u hu u0 => by
      rw [it_W h (Or.inl hu), sumj fun c => it (fun z => z) (Tm K c.1 c.2) u, hW, Finset.sum_div]
      exact Finset.sum_congr rfl fun c hc => by rw [(hE c (tb c hc)).2.2.2.2.2 u hu u0]; ring
    have Wn : W s ≠ 0 := fun e => by
      have := itW s hs s0
      rw [e, zero_div] at this
      exact (it_pos (Wm_ne h) (dm_W h (Or.inl hs))).ne' this
    have dW : HasDerivAt W (W' s) s := HasDerivAt.fun_sum fun c hc => ((hE c (tb c hc)).2.2.2.1 s).const_mul (mb c)
    have mw := mean _ W W' (dm_W h (Or.inl hs)) dW Wn itW
    have PAn : PA s ≠ 0 := Finset.prod_ne_zero_iff.2 fun c hc => nz c (tc c hc)
    refine ⟨?_, mul_ne_zero (mul_ne_zero s0 Wn) PAn⟩
    have eT : ∀ c ∈ cells D, T c s = s * PA s * (E' c s / E c s - g / s) := fun c hc => by
      have : PA s = E c s * ∏ c' ∈ (cells D).erase c, E c' s := (Finset.mul_prod_erase _ _ hc).symm
      rw [this, hT]; have := nz c (tc c hc); simp only; field_simp
    have eS : slopeP K D s = Zx K D + ∑ c ∈ cells D, nc c * (E' c s / E c s - g / s) - D.N * (W' s / W s - g / s) := by
      unfold slopeP mI mW
      rw [sumk fun c => mn (fun z => z) (Tm K c.1 c.2) s, mw, Finset.sum_congr rfl fun c hc => by rw [mk c hc]]
    have eF : F s = Zx K D * s * (W s * PA s) + ∑ c ∈ cells D, nc c * (W s * T c s) - D.N * ((s * W' s - g * W s) * PA s) := rfl
    rw [eF, eS]
    have a1 : ∑ c ∈ cells D, nc c * (W s * T c s) = s * W s * PA s * ∑ c ∈ cells D, nc c * (E' c s / E c s - g / s) := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun c hc => by rw [eT c hc]; ring
    have a2 : s * W s * PA s * (W' s / W s - g / s) = (s * W' s - g * W s) * PA s := alg s0 Wn _ _ _
    rw [a1]
    linear_combination D.N * a2
  -- how it is made
  have rE : ∀ c ∈ cells D, Rep (deg K) (Lc c) (E c) ∧ Rep (deg K + 1) (Lc c) fun s => s * E' c s - g * E c s := fun c hc => by
    obtain ⟨-, r1, r2, -⟩ := hE c (tc c hc)
    refine ⟨r1, ?_⟩
    have a := (r2.poly_mul (X : ℝ[X]) (m := 1) (by simp)).mono (show 1 + deg K ≤ deg K + 1 by omega)
    have b := (r1.const_mul (-g)).mono (show deg K ≤ deg K + 1 by omega)
    have := a.add b
    simp only [eval_X] at this
    exact (by simpa [sub_eq_add_neg] using this)
  have rW : Rep (deg K) LW W ∧ Rep (deg K) LW W' := by
    have sub : ∀ c ∈ spells D, Lc c ⊆ LW := fun c hc => Finset.subset_biUnion_of_mem Lc hc
    exact ⟨Rep.sum _ fun c hc => ((hE c (tb c hc)).2.1.superset (sub c hc)).const_mul (mb c), Rep.sum _ fun c hc => ((hE c (tb c hc)).2.2.1.superset (sub c hc)).const_mul (mb c)⟩
  have rA : Rep (deg K * (cells D).card) LA PA := by
    have := Rep.prod (cells D) fun c hc => (rE c hc).1
    rwa [Finset.sum_const, smul_eq_mul, mul_comm] at this
  have rT : ∀ c ∈ cells D, Rep (deg K * (cells D).card + 1) LA (T c) := fun c hc => by
    have a : Rep (∑ c' ∈ (cells D).erase c, deg K) (∑ c' ∈ (cells D).erase c, Lc c') fun s => ∏ c' ∈ (cells D).erase c, E c' s := Rep.prod _ fun c' hc' => (rE c' (Finset.mem_of_mem_erase hc')).1
    have b := (rE c hc).2.mul a
    have e1 : Lc c + ∑ c' ∈ (cells D).erase c, Lc c' = LA := Finset.add_sum_erase _ _ hc
    have e2 : deg K + 1 + ∑ c' ∈ (cells D).erase c, deg K = deg K * (cells D).card + 1 := by
      have : deg K + ∑ c' ∈ (cells D).erase c, deg K = ∑ c' ∈ cells D, deg K := Finset.add_sum_erase _ (fun _ => deg K) hc
      have t : ∑ _c' ∈ cells D, deg K = deg K * (cells D).card := by rw [Finset.sum_const, smul_eq_mul, mul_comm]
      omega
    rw [e1, e2] at b; exact b
  have total : deg K + (deg K * (cells D).card + 1) = deg K * ((cells D).card + 1) + 1 := by ring
  have rF : Rep (deg K * ((cells D).card + 1) + 1) (LW + LA) F := by
    have a := ((rW.1.mul rA).poly_mul (C (Zx K D) * X) (m := 1) (by compute_degree)).mono (show 1 + (deg K + deg K * (cells D).card) ≤ deg K * ((cells D).card + 1) + 1 by rw [← total]; omega)
    have b : Rep (deg K * ((cells D).card + 1) + 1) (LW + LA) fun s => ∑ c ∈ cells D, nc c * (W s * T c s) := Rep.sum _ fun c hc => by
      have := (rW.1.mul (rT c hc)).const_mul (nc c); rwa [total] at this
    have c1 : Rep (deg K + 1) LW fun s => s * W' s - g * W s := by
      have a := (rW.2.poly_mul (X : ℝ[X]) (m := 1) (by simp)).mono (show 1 + deg K ≤ deg K + 1 by omega)
      have := a.add ((rW.1.const_mul (-g)).mono (show deg K ≤ deg K + 1 by omega))
      simp only [eval_X] at this
      exact (by simpa [sub_eq_add_neg] using this)
    have c := ((c1.mul rA).const_mul (-D.N)).mono (show deg K + 1 + deg K * (cells D).card ≤ deg K * ((cells D).card + 1) + 1 by rw [← total]; omega)
    have := (a.add b).add c
    simp only [eval_mul, eval_C, eval_X] at this
    obtain ⟨p, dp, ep⟩ := this
    exact ⟨p, dp, fun s => by rw [← ep]; simp only [hF]; ring⟩
  refine ⟨LW + LA, F, ?_, rF, fun s hs hz => ?_, fun s hs s0 hz => ?_⟩
  · refine Finset.card_add_le.trans ?_
    have c1 : LW.card ≤ (spells D).card * 2 := Finset.card_biUnion_le_card_mul _ _ _ fun c hc => (hE c (tb c hc)).1
    have c2 : LA.card ≤ 2 ^ (cells D).card := card_sum _ fun c hc => (hE c (tc c hc)).1
    calc _ ≤ (spells D).card * 2 * 2 ^ (cells D).card := Nat.mul_le_mul c1 c2
      _ = _ := by rw [pow_succ]; ring
  · by_cases s0 : s = 0
    · -- only for `CoxLewis`
      have hK : K = .cox := by subst s0; cases K <;> first | rfl | exact absurd hs (show ¬(0:ℝ) < 0 from lt_irrefl 0)
      have W0 : W 0 = 0 := Finset.sum_eq_zero fun c hc => by rw [(hE c (tb c hc)).2.2.2.2.1 hK, mul_zero]
      subst s0
      simp only [hF]; rw [W0]; simp
    · rw [(key s hs s0).1, hz, mul_zero]
  · obtain ⟨k1, k2⟩ := key s hs s0
    rw [k1] at hz
    exact (mul_eq_zero.1 hz).resolve_left k2

/-- **Theorem 4a** of growth.rst. `P` is the same at every shape; or the places with the slope 0 are fewer than `2 ^ (K + 1) J` times 2, or for `YamadaDelayedS` times `K + 3`, and there are at most half as many peaks. -/
theorem growth_most_peaks (h : D.Legal) : (∀ s ∈ K.shapes, ∀ s' ∈ K.shapes, prof K D s = prof K D s') ∨
    (∀ Z : Finset ℝ, (∀ s ∈ Z, s ∈ K.shapes ∧ slopeP K D s = 0) → Z.card + 1 ≤ 2 ^ ((cells D).card + 1) * (spells D).card * (deg K * ((cells D).card + 1) + 2)) ∧
    ∀ Q : Finset ℝ, (∀ s ∈ Q, s ∈ K.shapes ∧ IsLocalMax (prof K D) s) → 2 * Q.card ≤ 2 ^ ((cells D).card + 1) * (spells D).card * (deg K * ((cells D).card + 1) + 2) := by
  classical
  obtain ⟨L, F, cL, rF, z1, z2⟩ := slope_rep (K := K) h
  rcases rF.zeros with all | few
  · -- the slope is 0 everywhere
    left
    have zero : ∀ s ∈ K.shapes, slopeP K D s = 0 := fun s hs => by
      by_cases s0 : s = 0
      · -- by continuity
        have c := (prof_slopes h (Or.inl hs)).2.continuousAt
        have t : Tendsto (slopeP K D) (𝓝[≠] s) (𝓝 0) := by
          refine tendsto_const_nhds.congr' ?_
          filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (shapes_open.mem_nhds hs)] with u hu hu'
          exact (z2 u hu' (by rw [← s0]; exact hu) (all u)).symm
        exact tendsto_nhds_unique (c.tendsto.mono_left nhdsWithin_le_nhds) t
      · exact z2 s hs s0 (all s)
    intro s hs s' hs'
    refine shapes_convex.is_const_of_fderivWithin_eq_zero (𝕜 := ℝ) (f := prof K D) (fun x hx => (prof_slopes h (Or.inl hx)).1.differentiableAt.differentiableWithinAt) (fun x hx => ?_) hs hs'
    have := (prof_slopes h (Or.inl hx)).1
    rw [zero x hx] at this
    rw [fderivWithin_of_isOpen shapes_open hx, this.hasFDerivAt.fderiv]; ext; simp
  · right
    have bound : ∀ Z : Finset ℝ, (∀ s ∈ Z, s ∈ K.shapes ∧ slopeP K D s = 0) → Z.card + 1 ≤ 2 ^ ((cells D).card + 1) * (spells D).card * (deg K * ((cells D).card + 1) + 2) := fun Z hZ =>
      (few Z fun s hs => z1 s (hZ s hs).1 (hZ s hs).2).trans (Nat.mul_le_mul_right _ cL)
    refine ⟨bound, fun Q hQ => ?_⟩
    have fin : {x ∈ K.shapes | slopeP K D x = 0}.Finite := by
      by_contra hinf
      obtain ⟨Z, hZ, cZ⟩ := (show {x ∈ K.shapes | slopeP K D x = 0}.Infinite from hinf).exists_subset_card_eq (2 ^ ((cells D).card + 1) * (spells D).card * (deg K * ((cells D).card + 1) + 2))
      have := bound Z fun s hs => hZ hs
      omega
    obtain ⟨Z, hZ, cQ⟩ := peaks_slopes shapes_convex shapes_open (fun x hx => (prof_slopes h (Or.inl hx)).1) fin Q hQ
    exact cQ.trans (bound Z hZ)

/-- **Theorem 4a** of growth.rst in the numbers of the page, for all but `YamadaDelayedS`: at most `2 ^ (K + 2) J - 1` places with the slope 0, and `2 ^ (K + 1) J` peaks. -/
theorem growth_most_peaks_plain (hK : K ≠ .yamada) (h : D.Legal) : (∀ s ∈ K.shapes, ∀ s' ∈ K.shapes, prof K D s = prof K D s') ∨
    (∀ Z : Finset ℝ, (∀ s ∈ Z, s ∈ K.shapes ∧ slopeP K D s = 0) → Z.card ≤ 2 ^ ((cells D).card + 2) * (spells D).card - 1) ∧
    ∀ Q : Finset ℝ, (∀ s ∈ Q, s ∈ K.shapes ∧ IsLocalMax (prof K D) s) → Q.card ≤ 2 ^ ((cells D).card + 1) * (spells D).card := by
  have d : deg K = 0 := by cases K <;> first | rfl | exact absurd rfl hK
  have := growth_most_peaks (K := K) h
  rw [d] at this
  refine this.imp_right fun ⟨a, b⟩ => ⟨fun Z hZ => ?_, fun Q hQ => ?_⟩
  · have := a Z hZ
    have e : 2 ^ ((cells D).card + 2) * (spells D).card = 2 ^ ((cells D).card + 1) * (spells D).card * (0 * ((cells D).card + 1) + 2) := by rw [pow_succ]; ring
    omega
  · have := b Q hQ
    omega

/-- **Theorem 4a** of growth.rst for `YamadaDelayedS`: at most `(K + 3) 2 ^ (K + 1) J - 1` places with the slope 0. -/
theorem growth_most_peaks_yamada (h : D.Legal) : (∀ s ∈ Kind.yamada.shapes, ∀ s' ∈ Kind.yamada.shapes, prof .yamada D s = prof .yamada D s') ∨
    ∀ Z : Finset ℝ, (∀ s ∈ Z, s ∈ Kind.yamada.shapes ∧ slopeP .yamada D s = 0) → Z.card ≤ ((cells D).card + 3) * 2 ^ ((cells D).card + 1) * (spells D).card - 1 := by
  refine (growth_most_peaks (K := .yamada) h).imp_right fun ⟨a, _⟩ Z hZ => ?_
  have := a Z hZ
  have e : ((cells D).card + 3) * 2 ^ ((cells D).card + 1) * (spells D).card = 2 ^ ((cells D).card + 1) * (spells D).card * (deg .yamada * ((cells D).card + 1) + 2) := by simp only [deg]; ring
  omega

end Surpyval.GrowthPeaks

#print axioms Surpyval.GrowthPeaks.growth_most_peaks
#print axioms Surpyval.GrowthPeaks.growth_most_peaks_plain
#print axioms Surpyval.GrowthPeaks.growth_most_peaks_yamada
