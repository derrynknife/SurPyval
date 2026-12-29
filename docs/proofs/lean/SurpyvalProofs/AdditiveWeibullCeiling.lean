import SurpyvalProofs.AdditiveWeibullHighest

/-!
# The ceiling at a shape, over a range of shapes, and of the fit in hand

**Lemma 1 and Theorems 1, 2, 4, 6, 11 and 17** of `docs/proofs/additive_weibull.rst`.

At a fixed shape the hazard of a unit is `t a i + β ⬝ᵥ z i` and what its time watched costs `t l i + Δ i (β ⬝ᵥ z i)`: linear in `t` and `β`. `lin` is the log-likelihood in these words.
A *limit* is a number `t α + β ⬝ᵥ ζ` that is not below 0 on the support: each hazard is one, and each cumulative hazard. Multipliers of the limits that balance give a ceiling.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveWeibullCeiling

open Surpyval.AdditiveDefinitions Surpyval.AdditiveWeibullData Surpyval.AdditiveWeibullFar Surpyval.AdditiveWeibullHighest

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {p : ℕ} {D : WatchData ι p}

/-- The log-likelihood where the hazards are `t a i + β ⬝ᵥ z i` and the losses `t l i + Δ i (β ⬝ᵥ z i)`. -/
noncomputable def lin (D : WatchData ι p) (a l : ι → ℝ) (t : ℝ) (β : Fin p → ℝ) : ℝ :=
  ∑ i ∈ D.failed, D.n i * log (t * a i + β ⬝ᵥ D.z i) - ∑ i, D.n i * (t * l i + D.time i * (β ⬝ᵥ D.z i))

/-- `K(q) = - ∑ n (1 + log (q / n))` over the failures. -/
noncomputable def ceil (D : WatchData ι p) (q : ι → ℝ) : ℝ := -∑ i ∈ D.failed, D.n i * (1 + log (q i / D.n i))

lemma lin_eq {B : Base} {a l : ι → ℝ} {t : ℝ} (ha : ∀ i, B.haz (D.x i) = t * a i) (hl : ∀ i, B.cum (D.x i) - B.cum (D.e i) = t * l i) (β : Fin p → ℝ) :
    D.logLik B β = lin D a l t β := by
  simp only [WatchData.logLik, lin, WatchData.haz, WatchData.loss, ha, hl]

/-! ### Lemma 1 -/

/-- **Lemma 1** of additive_weibull.rst (and what Theorem 11 says of it). For baselines `fam t` that are `t` times the same functions, as those of one shape are, the support in `(t, β)`
is convex, so is its part where the log-likelihood is a number, and there it is concave. (Elsewhere in the support it is minus infinity.) -/
theorem fixed_shape_concave (hD : D.Legal) {fam : ℝ → Base} {a c : ℝ → ℝ} (ha : ∀ t x, 0 < x → (fam t).haz x = t * a x) (hc : ∀ t x, 0 ≤ x → (fam t).cum x = t * c x) :
    Convex ℝ {y : ℝ × (Fin p → ℝ) | 0 < y.1 ∧ D.InSupport (fam y.1) y.2} ∧ Convex ℝ {y : ℝ × (Fin p → ℝ) | 0 < y.1 ∧ D.Finite (fam y.1) y.2} ∧
      ConcaveOn ℝ {y : ℝ × (Fin p → ℝ) | 0 < y.1 ∧ D.Finite (fam y.1) y.2} fun y => D.logLik (fam y.1) y.2 := by
  have hh : ∀ (y z : ℝ × (Fin p → ℝ)) (u v : ℝ) i, D.haz (fam (u • y + v • z).1) (u • y + v • z).2 i = u * D.haz (fam y.1) y.2 i + v * D.haz (fam z.1) z.2 i := fun y z u v i => by
    simp only [WatchData.haz, ha _ _ (hD.x_pos i), Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  have hk : ∀ (y z : ℝ × (Fin p → ℝ)) (u v : ℝ) i x, 0 ≤ x → D.cumAt (fam (u • y + v • z).1) (u • y + v • z).2 i x = u * D.cumAt (fam y.1) y.2 i x + v * D.cumAt (fam z.1) z.2 i x :=
    fun y z u v i x hx => by
      simp only [WatchData.cumAt, hc _ _ hx, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  have hg : ∀ (y z : ℝ × (Fin p → ℝ)) (u v : ℝ) i, D.loss (fam (u • y + v • z).1) (u • y + v • z).2 i = u * D.loss (fam y.1) y.2 i + v * D.loss (fam z.1) z.2 i := fun y z u v i => by
    simp only [WatchData.loss, hc _ _ (hD.x_pos i).le, hc _ _ (hD.e_nonneg i), Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  have pos : ∀ {y z : ℝ × (Fin p → ℝ)} {u v : ℝ}, 0 < y.1 → 0 < z.1 → 0 ≤ u → 0 ≤ v → u + v = 1 → 0 < (u • y + v • z).1 := fun {y z u v} h1 h2 hu hv huv => by
    simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]
    rcases hu.eq_or_lt with h | h
    · rw [← h] at huv ⊢; rw [zero_add] at huv; rw [huv]; simpa using h2
    · nlinarith [mul_pos h h1, mul_nonneg hv h2.le]
  have sup : ∀ {y z : ℝ × (Fin p → ℝ)} {u v : ℝ}, D.InSupport (fam y.1) y.2 → D.InSupport (fam z.1) z.2 → 0 ≤ u → 0 ≤ v → D.InSupport (fam (u • y + v • z).1) (u • y + v • z).2 :=
    fun {y z u v} h1 h2 hu hv i => by
      rw [hh, hk _ _ _ _ _ _ (hD.x_pos i).le, hk _ _ _ _ _ _ (hD.e_nonneg i)]
      exact ⟨add_nonneg (mul_nonneg hu (h1 i).1) (mul_nonneg hv (h2 i).1), add_nonneg (mul_nonneg hu (h1 i).2.1) (mul_nonneg hv (h2 i).2.1),
        add_nonneg (mul_nonneg hu (h1 i).2.2) (mul_nonneg hv (h2 i).2.2)⟩
  have fin : Convex ℝ {y : ℝ × (Fin p → ℝ) | 0 < y.1 ∧ D.Finite (fam y.1) y.2} := fun y hy z hz u v hu hv huv => by
    refine ⟨pos hy.1 hz.1 hu hv huv, sup hy.2.1 hz.2.1 hu hv, fun i hi => ?_⟩
    rw [hh]
    rcases hu.eq_or_lt with h | h
    · rw [← h] at huv ⊢; rw [zero_add] at huv; rw [huv]; simpa using hz.2.2 i hi
    · nlinarith [mul_pos h (hy.2.2 i hi), mul_nonneg hv (hz.2.2 i hi).le]
  refine ⟨fun y hy z hz u v hu hv huv => ⟨pos hy.1 hz.1 hu hv huv, sup hy.2 hz.2 hu hv⟩, fin, fin, fun y hy z hz u v hu hv huv => ?_⟩
  simp only [WatchData.logLik, smul_eq_mul]
  have e1 : ∑ i ∈ D.failed, (u * (D.n i * log (D.haz (fam y.1) y.2 i)) + v * (D.n i * log (D.haz (fam z.1) z.2 i))) ≤
      ∑ i ∈ D.failed, D.n i * log (D.haz (fam (u • y + v • z).1) (u • y + v • z).2 i) := by
    refine Finset.sum_le_sum fun i hi => ?_
    have := strictConcaveOn_log_Ioi.concaveOn.2 (show D.haz (fam y.1) y.2 i ∈ Ioi 0 from hy.2.2 i hi) (show D.haz (fam z.1) z.2 i ∈ Ioi 0 from hz.2.2 i hi) hu hv huv
    rw [hh]
    simp only [smul_eq_mul] at this
    have m := mul_le_mul_of_nonneg_left this (hD.n_pos i).le
    refine le_trans (le_of_eq ?_) m
    ring
  have e2 : ∑ i, D.n i * D.loss (fam (u • y + v • z).1) (u • y + v • z).2 i = u * ∑ i, D.n i * D.loss (fam y.1) y.2 i + v * ∑ i, D.n i * D.loss (fam z.1) z.2 i := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [hg]; ring
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at e1
  rw [e2]; linarith

/-! ### Theorem 1 -/

section limits

variable {κ : Type*} [Fintype κ]

/-- **The ceiling from any limits.** `m k ≥ 0` are the multipliers of numbers `t α k + β ⬝ᵥ ζ k ≥ 0`, among them, by `of`, the hazards of the failures, whose multipliers are above 0. If they
balance, the log-likelihood is at most `K(m)`. -/
lemma ceiling_of_limits (hD : D.Legal) {a l : ι → ℝ} {α : κ → ℝ} {ζ : κ → Fin p → ℝ} {m : κ → ℝ} {of : ι → κ} (inj : Set.InjOn of D.failed) (hα : ∀ i ∈ D.failed, α (of i) = a i)
    (hζ : ∀ i ∈ D.failed, ζ (of i) = D.z i) (hm : ∀ k, 0 ≤ m k) (hq : ∀ i ∈ D.failed, 0 < m (of i)) (h1 : ∑ k, m k * α k ≤ ∑ i, D.n i * l i)
    (h2 : ∑ k, m k • ζ k = ∑ i, (D.n i * D.time i) • D.z i) {t : ℝ} (ht : 0 ≤ t) {β : Fin p → ℝ} (hs : ∀ k, 0 ≤ t * α k + β ⬝ᵥ ζ k)
    (hh : ∀ i ∈ D.failed, 0 < t * a i + β ⬝ᵥ D.z i) : lin D a l t β ≤ ceil D fun i => m (of i) := by
  classical
  have e1 : ∑ i ∈ D.failed, m (of i) * (t * a i + β ⬝ᵥ D.z i) ≤ ∑ k, m k * (t * α k + β ⬝ᵥ ζ k) := by
    have : ∑ i ∈ D.failed, m (of i) * (t * a i + β ⬝ᵥ D.z i) = ∑ k ∈ D.failed.image of, m k * (t * α k + β ⬝ᵥ ζ k) := by
      rw [Finset.sum_image inj]; exact Finset.sum_congr rfl fun i hi => by rw [hα i hi, hζ i hi]
    rw [this]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun k _ _ => mul_nonneg (hm k) (hs k)
  have e2 : ∑ k, m k * (t * α k + β ⬝ᵥ ζ k) = t * ∑ k, m k * α k + β ⬝ᵥ ∑ k, m k • ζ k := by
    rw [dotProduct_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by rw [dotProduct_smul, smul_eq_mul]; ring
  have e3 : ∑ i, D.n i * (t * l i + D.time i * (β ⬝ᵥ D.z i)) = t * ∑ i, D.n i * l i + β ⬝ᵥ ∑ i, (D.n i * D.time i) • D.z i := by
    rw [dotProduct_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by rw [dotProduct_smul, smul_eq_mul]; ring
  have e4 : ∑ i ∈ D.failed, D.n i * log (t * a i + β ⬝ᵥ D.z i) ≤ ∑ i ∈ D.failed, m (of i) * (t * a i + β ⬝ᵥ D.z i) + ceil D fun i => m (of i) := by
    rw [ceil, ← sub_eq_add_neg, ← Finset.sum_sub_distrib]
    refine Finset.sum_le_sum fun i hi => ?_
    have n0 := hD.n_pos i
    have h0 := hh i hi
    have q0 := hq i hi
    have := log_le_sub_one_of_pos (show 0 < m (of i) / D.n i * (t * a i + β ⬝ᵥ D.z i) by positivity)
    rw [log_mul (by positivity) h0.ne'] at this
    have e : D.n i * (m (of i) / D.n i * (t * a i + β ⬝ᵥ D.z i)) = m (of i) * (t * a i + β ⬝ᵥ D.z i) := by field_simp
    nlinarith
  rw [lin, e3, ← h2]
  rw [e2] at e1
  have := mul_le_mul_of_nonneg_left h1 ht
  linarith

/-- The limits of the package: each hazard, and each cumulative hazard at the last age and at the entry. -/
lemma sum_three {f : ι ⊕ ι ⊕ ι → ℝ} : ∑ k, f k = ∑ i, f (.inl i) + (∑ i, f (.inr (.inl i)) + ∑ i, f (.inr (.inr i))) := by
  rw [Fintype.sum_sum_type, Fintype.sum_sum_type]

/-- **Theorem 11** of additive_weibull.rst, of Theorem 1. Let `q i ≥ 0`, above 0 for the failures, `r i ≥ 0` and `r' i ≥ 0` belong to the hazard, and to the cumulative hazard at the last age and at
the entry. If they balance (the first equation with `≤`), the log-likelihood is at most `K(q)` for every scale `t` and all coefficients of the support. `a`, `b`, `c` are the baseline's
hazard at `x i`, and its cumulative hazards at `x i` and `e i`, over `t`. -/
theorem multipliers_ceiling (hD : D.Legal) {q r r' a b c : ι → ℝ} (hq : ∀ i, 0 ≤ q i) (hqF : ∀ i ∈ D.failed, 0 < q i) (hr : ∀ i, 0 ≤ r i) (hr' : ∀ i, 0 ≤ r' i)
    (h1 : ∑ i, q i * a i + ∑ i, r i * b i + ∑ i, r' i * c i ≤ ∑ i, D.n i * (b i - c i))
    (h2 : ∑ i, q i • D.z i + ∑ i, (r i * D.x i) • D.z i + ∑ i, (r' i * D.e i) • D.z i = ∑ i, (D.n i * D.time i) • D.z i) {B : Base} {t : ℝ} (ht : 0 < t)
    (ha : ∀ i, B.haz (D.x i) = t * a i) (hb : ∀ i, B.cum (D.x i) = t * b i) (hc : ∀ i, B.cum (D.e i) = t * c i) {β : Fin p → ℝ} (hf : D.Finite B β) :
    D.logLik B β ≤ ceil D q := by
  rw [lin_eq ha (fun i => by rw [hb, hc]; ring) β (l := fun i => b i - c i)]
  refine ceiling_of_limits (κ := ι ⊕ ι ⊕ ι) hD (α := Sum.elim a (Sum.elim b c)) (ζ := Sum.elim D.z (Sum.elim (fun i => D.x i • D.z i) fun i => D.e i • D.z i))
    (m := Sum.elim q (Sum.elim r r')) (of := Sum.inl) (Sum.inl_injective.injOn) (fun _ _ => rfl) (fun _ _ => rfl) ?_ hqF ?_ ?_ ht.le ?_ ?_
  · rintro (i | i | i)
    exacts [hq i, hr i, hr' i]
  · rw [sum_three]; simp only [Sum.elim_inl, Sum.elim_inr]; linarith
  · rw [Fintype.sum_sum_type, Fintype.sum_sum_type, ← h2]
    simp only [Sum.elim_inl, Sum.elim_inr, smul_smul, add_assoc]
  · rintro (i | i | i)
    · simp only [Sum.elim_inl]; rw [← ha]; exact (hf.1 i).1
    · simp only [Sum.elim_inl, Sum.elim_inr, dotProduct_smul, smul_eq_mul]; rw [← hb]; exact (hf.1 i).2.1
    · simp only [Sum.elim_inr, dotProduct_smul, smul_eq_mul]; rw [← hc]; exact (hf.1 i).2.2
  · intro i hi
    have := hf.2 i hi
    rwa [WatchData.haz, ha] at this

end limits

/-- **Theorem 1** of additive_weibull.rst: a Weibull at the shape `s`, without late entry. -/
theorem weibull_multipliers (D : AddData ι p) (hD : D.Legal) {xb s t : ℝ} (hs : 0 < s) (ht : 0 < t) {q r : ι → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hqF : ∀ i ∈ D.failed, 0 < q i) (hr : ∀ i, 0 ≤ r i) (h1 : ∑ i, q i * (s * (D.x i / xb) ^ s / D.x i) + ∑ i, r i * (D.x i / xb) ^ s ≤ ∑ i, D.n i * (D.x i / xb) ^ s)
    (h2 : ∑ i, q i • D.z i + ∑ i, (r i * D.x i) • D.z i = ∑ i, (D.n i * D.x i) • D.z i) {β : Fin p → ℝ} (hf : D.Finite (weib xb s t) β) :
    D.logLik (weib xb s t) β ≤ -∑ i ∈ D.failed, D.n i * (1 + log (q i / D.n i)) := by
  have c0 : (weib xb s t).cum 0 = 0 := by simp [weib, zero_rpow hs.ne']
  obtain ⟨e1, e2⟩ := WatchData.ofAdd_same D c0 β
  rw [← e1]
  refine multipliers_ceiling (D := WatchData.ofAdd D) (WatchData.ofAdd_legal hD) (r' := fun _ => 0) (a := fun i => s * (D.x i / xb) ^ s / D.x i) (b := fun i => (D.x i / xb) ^ s)
    (c := fun _ => 0) hq hqF hr (fun _ => le_rfl) ?_ ?_ ht (fun _ => rfl) (fun _ => rfl) (fun i => by rw [mul_zero]; exact c0) (e2.2 hf)
  · simpa [WatchData.ofAdd] using h1
  · simpa [WatchData.ofAdd, WatchData.time] using h2

/-- **Theorem 1** for a Gompertz baseline of any shape `a` (additive_weibull.rst says that it holds as it stands). -/
theorem gompertz_multipliers (D : AddData ι p) (hD : D.Legal) {xb a t : ℝ} (ht : 0 < t) {q r : ι → ℝ} (hq : ∀ i, 0 ≤ q i)
    (hqF : ∀ i ∈ D.failed, 0 < q i) (hr : ∀ i, 0 ≤ r i)
    (h1 : ∑ i, q i * (exp (a * D.x i) / grow a xb) + ∑ i, r i * (grow a (D.x i) / grow a xb) ≤ ∑ i, D.n i * (grow a (D.x i) / grow a xb))
    (h2 : ∑ i, q i • D.z i + ∑ i, (r i * D.x i) • D.z i = ∑ i, (D.n i * D.x i) • D.z i) {β : Fin p → ℝ} (hf : D.Finite (gomp xb a t) β) :
    D.logLik (gomp xb a t) β ≤ -∑ i ∈ D.failed, D.n i * (1 + log (q i / D.n i)) := by
  have c0 : (gomp xb a t).cum 0 = 0 := by by_cases h : a = 0 <;> simp [gomp, h]
  obtain ⟨e1, e2⟩ := WatchData.ofAdd_same D c0 β
  rw [← e1]
  refine multipliers_ceiling (D := WatchData.ofAdd D) (WatchData.ofAdd_legal hD) (r' := fun _ => 0) (a := fun i => exp (a * D.x i) / grow a xb) (b := fun i => grow a (D.x i) / grow a xb)
    (c := fun _ => 0) hq hqF hr (fun _ => le_rfl) ?_ ?_ ht (fun i => gomp_haz_eq _) (fun i => gomp_cum_eq _) (fun i => by rw [mul_zero]; exact c0) (e2.2 hf)
  · simpa [WatchData.ofAdd] using h1
  · simpa [WatchData.ofAdd, WatchData.time] using h2

/-! ### Theorem 2 -/

section ranges

variable {κ m : Type*} [Fintype κ] [Fintype m] [DecidableEq m]

attribute [local instance] Matrix.linftyOpNormedRing Matrix.linftyOpNormedAddCommGroup Matrix.linftyOpNormedAlgebra Matrix.linftyOpNormedSpace

/-- **Theorem 2** of additive_weibull.rst, the equations at one shape. `G w = g` are `m` equations, `w` any column, `E` any matrix with `m` columns and `M` any square one, `ρ = g - G w`. If
`‖1 - M G E‖ ≤ e < 1` in the norm of the largest row sum, and no entry of `M ρ` is above `σ` in size, some `λ` has `G (w + E λ) = g` and is within `e σ / (1 - e)` of `M ρ`. -/
theorem moved_multipliers (G : Matrix m κ ℝ) (E : Matrix κ m ℝ) (M : Matrix m m ℝ) (w : κ → ℝ) (g : m → ℝ) {e σ : ℝ} (he : ‖1 - M * G * E‖ ≤ e) (he1 : e < 1)
    (hσ : ∀ j, |(M *ᵥ (g - G *ᵥ w)) j| ≤ σ) : ∃ lam : m → ℝ, G *ᵥ (w + E *ᵥ lam) = g ∧ ∀ j, |lam j - (M *ᵥ (g - G *ᵥ w)) j| ≤ e * σ / (1 - e) := by
  have e0 : 0 ≤ e := (norm_nonneg _).trans he
  have p1 : 0 < 1 - e := by linarith
  -- `M G E` has an inverse, and so has `G E`
  have u : IsUnit (M * (G * E)) := by
    have := isUnit_one_sub_of_norm_lt_one (x := 1 - M * G * E) (he.trans_lt he1)
    rwa [sub_sub_cancel, Matrix.mul_assoc] at this
  have uG : IsUnit (G * E) := by
    rw [Matrix.isUnit_iff_isUnit_det] at u ⊢
    rw [Matrix.det_mul] at u
    exact isUnit_of_mul_isUnit_right u
  set ρ := g - G *ᵥ w with hρ
  set lam := (G * E)⁻¹ *ᵥ ρ with hlam
  have sol : (G * E) *ᵥ lam = ρ := by
    rw [hlam, mulVec_mulVec, Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 uG), one_mulVec]
  refine ⟨lam, by rw [mulVec_add, mulVec_mulVec, sol, hρ]; abel, ?_⟩
  -- `λ - M ρ = (1 - M G E) λ`
  have fix : lam - M *ᵥ ρ = (1 - M * G * E) *ᵥ lam := by
    rw [sub_mulVec, one_mulVec, ← sol, mulVec_mulVec, Matrix.mul_assoc]
  have n1 : ‖lam - M *ᵥ ρ‖ ≤ e * ‖lam‖ := by
    rw [fix]; exact (Matrix.linfty_opNorm_mulVec _ _).trans (mul_le_mul_of_nonneg_right he (norm_nonneg _))
  rcases isEmpty_or_nonempty m with hm | ⟨⟨j₀⟩⟩
  · exact fun j => hm.elim j
  have σ0 : 0 ≤ σ := (abs_nonneg _).trans (hσ j₀)
  have n2 : ‖M *ᵥ ρ‖ ≤ σ := (pi_norm_le_iff_of_nonneg σ0).2 fun j => by rw [Real.norm_eq_abs]; exact hσ j
  have n3 : ‖lam‖ ≤ σ / (1 - e) := by
    rw [le_div_iff₀ p1]
    have : ‖lam‖ ≤ ‖lam - M *ᵥ ρ‖ + ‖M *ᵥ ρ‖ := by simpa using norm_add_le (lam - M *ᵥ ρ) (M *ᵥ ρ)
    linarith
  intro j
  have := norm_le_pi_norm (lam - M *ᵥ ρ) j
  rw [Pi.sub_apply, Real.norm_eq_abs] at this
  refine this.trans (n1.trans ?_)
  calc e * ‖lam‖ ≤ e * (σ / (1 - e)) := mul_le_mul_of_nonneg_left n3 e0
    _ = e * σ / (1 - e) := by ring

/-- What the code has for a range `I` of shapes: limits with `α s k` and `ζ k`; multipliers `w s` near balance; `E` and `M`; `e < 1` and `σ`; and, for every `λ` as near `M ρ(s)` as Theorem 2
says, multipliers `w s + E λ` not below 0, above 0 for the failures, with `K` at most `C`. The equations are the balance: the first of them for `t`, the others for the coefficients.
The first is solved with `up s k ≥ α s k`: the code adds `10⁻⁸` to these numbers at large shapes. -/
structure RangeProof (D : WatchData ι p) (a l : ℝ → ι → ℝ) (I : Set ℝ) (C : ℝ) (κ : Type*) [Fintype κ] where
  α : ℝ → κ → ℝ
  up : ℝ → κ → ℝ
  ζ : κ → Fin p → ℝ
  of : ι → κ
  α_le : ∀ s ∈ I, ∀ k, α s k ≤ up s k
  inj : Set.InjOn of D.failed
  hα : ∀ s ∈ I, ∀ i ∈ D.failed, α s (of i) = a s i
  hζ : ∀ i ∈ D.failed, ζ (of i) = D.z i
  w : ℝ → κ → ℝ
  E : Matrix κ (Option (Fin p)) ℝ
  M : Matrix (Option (Fin p)) (Option (Fin p)) ℝ
  /-- the right side of the first equation, at most what the units lose -/
  g₀ : ℝ → ℝ
  g₀_le : ∀ s ∈ I, g₀ s ≤ ∑ i, D.n i * l s i
  e : ℝ
  σ : ℝ
  e_lt : e < 1
  near : ∀ s ∈ I, ‖1 - M * Matrix.of (fun (o : Option (Fin p)) k => o.elim (up s k) (ζ k)) * E‖ ≤ e
  size : ∀ s ∈ I, ∀ j, |(M *ᵥ ((fun o : Option (Fin p) => o.elim (g₀ s) fun c => ∑ i, D.n i * D.time i * D.z i c) -
    Matrix.of (fun (o : Option (Fin p)) k => o.elim (up s k) (ζ k)) *ᵥ w s)) j| ≤ σ
  good : ∀ s ∈ I, ∀ lam : Option (Fin p) → ℝ, (∀ j, |lam j - (M *ᵥ ((fun o : Option (Fin p) => o.elim (g₀ s) fun c => ∑ i, D.n i * D.time i * D.z i c) -
      Matrix.of (fun (o : Option (Fin p)) k => o.elim (up s k) (ζ k)) *ᵥ w s)) j| ≤ e * σ / (1 - e)) →
    (∀ k, 0 ≤ (w s + E *ᵥ lam) k) ∧ (∀ i ∈ D.failed, 0 < (w s + E *ᵥ lam) (of i)) ∧ ceil D (fun i => (w s + E *ᵥ lam) (of i)) ≤ C

/-- **Theorem 2** of additive_weibull.rst, the ceiling over a range of shapes: with such numbers no point of a shape in `I` at which the limits hold is above `C`. -/
theorem range_ceiling (hD : D.Legal) {a l : ℝ → ι → ℝ} {I : Set ℝ} {C : ℝ} (R : RangeProof D a l I C κ) {s : ℝ} (hs : s ∈ I) {t : ℝ} (ht : 0 ≤ t) {β : Fin p → ℝ}
    (hlim : ∀ k, 0 ≤ t * R.α s k + β ⬝ᵥ R.ζ k) (hh : ∀ i ∈ D.failed, 0 < t * a s i + β ⬝ᵥ D.z i) : lin D (a s) (l s) t β ≤ C := by
  obtain ⟨lam, h1, h2⟩ := moved_multipliers _ R.E R.M (R.w s) _ (R.near s hs) R.e_lt (R.size s hs)
  obtain ⟨g1, g2, g3⟩ := R.good s hs lam h2
  refine (ceiling_of_limits hD (α := R.α s) (ζ := R.ζ) (m := R.w s + R.E *ᵥ lam) R.inj (R.hα s hs) R.hζ g1 g2 ?_ ?_ ht hlim hh).trans g3
  · have := congrFun h1 none
    simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, Option.elim_none] at this
    refine le_trans ?_ (R.g₀_le s hs)
    rw [← this]
    refine Finset.sum_le_sum fun k _ => ?_
    rw [mul_comm (R.up s k)]
    exact mul_le_mul_of_nonneg_left (R.α_le s hs k) (g1 k)
  · funext c
    have := congrFun h1 (some c)
    simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, Option.elim_some] at this
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rw [← this]
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _

end ranges

/-! ### Theorem 4 -/

/-- **Theorem 4** of additive_weibull.rst, with late entry as Theorem 17 has it. Numbers `q i ≥ 0`, above 0 for the failures, that balance the coefficients, and that are no more than what is lost
at every shape up to `ε`, give one ceiling for a Weibull at all these shapes. -/
theorem weibull_next_to_zero (hD : D.Legal) {xb ε : ℝ} (hxb : 0 < xb) {q : ι → ℝ} (hq : ∀ i, 0 ≤ q i) (hqF : ∀ i ∈ D.failed, 0 < q i)
    (h2 : ∑ i, q i • D.z i = ∑ i, (D.n i * D.time i) • D.z i)
    (h1 : ∀ s, 0 < s → s ≤ ε → ∑ i, q i * (s * (D.x i / xb) ^ s / D.x i) ≤ ∑ i, D.n i * ((D.x i / xb) ^ s - (D.e i / xb) ^ s)) {s t : ℝ} (hs : 0 < s) (hsε : s ≤ ε) (ht : 0 < t)
    {β : Fin p → ℝ} (hf : D.Finite (weib xb s t) β) : D.logLik (weib xb s t) β ≤ ceil D q :=
  multipliers_ceiling hD (r := fun _ => 0) (r' := fun _ => 0) (a := fun i => s * (D.x i / xb) ^ s / D.x i) (b := fun i => (D.x i / xb) ^ s) (c := fun i => (D.e i / xb) ^ s) hq hqF
    (fun _ => le_rfl) (fun _ => le_rfl) (by simpa using h1 s hs hsε) (by simpa using h2) ht (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) hf

/-! ### Theorems 6 and 17: the fit in hand -/

section cover

/-- No member with a shape in `I` is above `C`. -/
def Under (D : WatchData ι p) (fam : ℝ → ℝ → Base) (I : Set ℝ) (C : ℝ) : Prop := ∀ s ∈ I, ∀ t, 0 < t → ∀ β, D.Finite (fam s t) β → D.logLik (fam s t) β ≤ C

variable {κ : Type*} [Fintype κ]

/-- The limits that the code uses are the package's: `t α + β ⬝ᵥ ζ` is, for each `k`, a unit's hazard, or its cumulative hazard at the last age or the entry. -/
def FromSupport (D : WatchData ι p) (fam : ℝ → ℝ → Base) (I : Set ℝ) (u : ℝ → ℝ) (α : ℝ → κ → ℝ) (ζ : κ → Fin p → ℝ) : Prop :=
  ∀ s ∈ I, ∀ t, 0 < t → ∀ β, ∀ k, (∃ i, u s * t * α s k + β ⬝ᵥ ζ k = D.haz (fam s t) β i) ∨ (∃ i, u s * t * α s k + β ⬝ᵥ ζ k = D.cumAt (fam s t) β i (D.x i)) ∨
    ∃ i, u s * t * α s k + β ⬝ᵥ ζ k = D.cumAt (fam s t) β i (D.e i)

/-- A range that the code settles is under its ceiling. The scale is counted as `u s * t`: `u = 1`, or `u s = s` next to the shape 0 of a Weibull of which every unit entered late. -/
lemma under_of_range (hD : D.Legal) {fam : ℝ → ℝ → Base} {a l : ℝ → ι → ℝ} {I : Set ℝ} {C : ℝ} {u : ℝ → ℝ} (hu : ∀ s ∈ I, 0 ≤ u s) (R : RangeProof D a l I C κ)
    (hR : FromSupport D fam I u R.α R.ζ) (ha : ∀ s ∈ I, ∀ t, 0 < t → ∀ i, (fam s t).haz (D.x i) = u s * t * a s i)
    (hl : ∀ s ∈ I, ∀ t, 0 < t → ∀ i, (fam s t).cum (D.x i) - (fam s t).cum (D.e i) = u s * t * l s i) : Under D fam I C := fun s hs t ht β hβ => by
  rw [lin_eq (ha s hs t ht) (hl s hs t ht) β]
  refine range_ceiling hD R hs (mul_nonneg (hu s hs) ht.le) (fun k => ?_) fun i hi => ?_
  · rcases hR s hs t ht β k with ⟨i, h⟩ | ⟨i, h⟩ | ⟨i, h⟩
    · rw [h]; exact (hβ.1 i).1
    · rw [h]; exact (hβ.1 i).2.1
    · rw [h]; exact (hβ.1 i).2.2
  · rw [← ha s hs t ht i]; exact hβ.2 i hi

/-- What the code has when it reports a gap `g` for a Weibull: a shape `ε` up to which Theorem 4 has a ceiling, ranges of shapes that cover those from `ε` to `S`, each with the numbers of Theorem 2,
and Theorem 3 or 12 from `S` on; no ceiling more than `g` above `L`. -/
structure WeibullCover (D : WatchData ι p) (xb L g : ℝ) : Prop where
  holds : ∃ ε S, 0 < ε ∧
    (∃ q : ι → ℝ, (∀ i, 0 ≤ q i) ∧ (∀ i ∈ D.failed, 0 < q i) ∧ ∑ i, q i • D.z i = ∑ i, (D.n i * D.time i) • D.z i ∧
      (∀ s, 0 < s → s ≤ ε → ∑ i, q i * (s * (D.x i / xb) ^ s / D.x i) ≤ ∑ i, D.n i * ((D.x i / xb) ^ s - (D.e i / xb) ^ s)) ∧ ceil D q ≤ L + g) ∧
    (∃ Is : Finset (ℝ × ℝ), Icc ε S ⊆ ⋃ r ∈ Is, Icc r.1 r.2 ∧ ∀ r ∈ Is, 0 < r.1 ∧
      ∃ R : RangeProof D (fun s i => s * (D.x i / xb) ^ s / D.x i) (fun s i => (D.x i / xb) ^ s - (D.e i / xb) ^ s) (Icc r.1 r.2) (L + g) (ι ⊕ ι ⊕ ι),
        FromSupport D (weib xb) (Icc r.1 r.2) (fun _ => 1) R.α R.ζ) ∧
    1 ≤ S ∧ ∃ (B : Finset ι) (w : ι → ℝ) (k : ι) (J : Finset ι) (Bf : ι → Finset ι) (v : ι → ι → ℝ) (h : Late D B w k J Bf v),
      weightF D ≤ S * ∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f) ∧
      ∑ f ∈ J, D.n f * log (sumA D Bf v f) - (∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f)) * S - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
        max 0 (weightF D * log (S * weightF D / kappa D B J w k ⟨k, h.mem⟩ (1 - (D.e k / D.x k) ^ S)) - weightF D) ≤ L + g

/-- With such a cover no member is above `L + g`. -/
theorem weibull_cover_under (hD : D.Legal) {xb L g : ℝ} (hxb : 0 < xb) (h : WeibullCover D xb L g) : Under D (weib xb) (Ioi 0) (L + g) := by
  intro s hs t ht β hβ
  obtain ⟨ε, S, ε0, ⟨q, q1, q2, q3, q4, q5⟩, ⟨Is, cov, hIs⟩, S1, B, w, k, J, Bf, v, hl, hSR, far⟩ := h.holds
  rcases le_total s ε with h1 | h1
  · exact (weibull_next_to_zero hD hxb q1 q2 q3 q4 hs h1 ht hβ).trans q5
  rcases le_total S s with h2 | h2
  · exact (weibull_far_up hl hD hxb ht S1 h2 hSR hβ).trans far
  obtain ⟨r, hr, hsr⟩ := mem_iUnion₂.1 (cov ⟨h1, h2⟩)
  obtain ⟨-, R, hR⟩ := hIs r hr
  exact under_of_range hD (fun _ _ => zero_le_one) R hR (fun s _ t _ i => by simp only [weib, one_mul]) (fun s _ t _ i => by simp only [weib, one_mul]; ring) s hsr t ht β hβ

/-- **Theorems 6 and 17** of additive_weibull.rst, for a Weibull of which some unit was watched from 0 (all of them, in Theorem 6). `L` is no more than the log-likelihood of the fit. If the code
reports the gap `g`, no shape, scale and coefficients are more than `g` above the fit. -/
theorem weibull_fit_in_hand (hD : D.Legal) {xb L g : ℝ} (hxb : 0 < xb) (h : WeibullCover D xb L g) {s₀ t₀ : ℝ} {β₀ : Fin p → ℝ} (_ : D.Finite (weib xb s₀ t₀) β₀) (hL : L ≤ D.logLik (weib xb s₀ t₀) β₀) :
    ∀ s t β, 0 < s → 0 < t → D.Finite (weib xb s t) β → D.logLik (weib xb s t) β ≤ D.logLik (weib xb s₀ t₀) β₀ + g :=
  fun s t β hs ht hβ => (weibull_cover_under hD hxb h s hs t ht β hβ).trans (add_le_add_left hL g)

/-- The same for a Gompertz: ranges that cover the shapes from `-S'` to `S`; from `S` on Theorem 8 (without late entry) or 12; from `-S'` down Theorem 9 (without) or 13.
In a range the scale can be counted in any units `u a > 0`: the code counts that of a falling hazard from the first entry. -/
structure GompertzCover (D : WatchData ι p) (xb L g : ℝ) : Prop where
  holds : ∃ S S', 0 < S ∧ 0 < S' ∧
    (∃ Is : Finset (ℝ × ℝ), Icc (-S') S ⊆ ⋃ r ∈ Is, Icc r.1 r.2 ∧ ∀ r ∈ Is, ∃ u : ℝ → ℝ, (∀ a ∈ Icc r.1 r.2, 0 < u a) ∧
      ∃ R : RangeProof D (fun a i => exp (a * D.x i) / grow a xb / u a) (fun a i => (grow a (D.x i) / grow a xb - grow a (D.e i) / grow a xb) / u a) (Icc r.1 r.2) (L + g) (ι ⊕ ι ⊕ ι),
        FromSupport D (gomp xb) (Icc r.1 r.2) u R.α R.ζ) ∧
    (∃ (B : Finset ι) (w : ι → ℝ) (k : ι) (J : Finset ι) (Bf : ι → Finset ι) (v : ι → ι → ℝ) (h : Late D B w k J Bf v),
      weightF D ≤ S * ∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f) ∧
      ((∀ i, D.e i = 0) ∧ ∑ f ∈ J, D.n f * log (sumV Bf v f / D.x k) - (∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) * S - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.x i) +
          max 0 (weightF D * log (S * D.x k / (1 - exp (-(S * D.x k))) * weightF D / (w k / D.x k * B.inf' ⟨k, h.mem⟩ fun i => half D B J i * D.x i / w i)) - weightF D) ≤ L + g ∨
        ∑ f ∈ J, D.n f * log (sumV Bf v f / D.x k) - (∑ f ∈ J, D.n f * (D.x k - lastAge D Bf f)) * S - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
          max 0 (weightF D * log (S * upFactor (D.x k) S * weightF D / kappa D B J w k ⟨k, h.mem⟩ (if D.e k = 0 then 1 else 1 - exp (-(S * D.time k)))) - weightF D) ≤ L + g)) ∧
    ∃ (B : Finset ι) (w : ι → ℝ) (J : Finset ι) (Bf : ι → Finset ι) (v : ι → ι → ℝ), J ⊆ D.failed ∧ J.Nonempty ∧ (∀ f ∈ J, Balance D (Bf f) (v f)) ∧ (∀ f ∈ J, f ∈ Bf f) ∧ Balance D B w ∧
      ((∃ hB : B.Nonempty, (∀ i, D.e i = 0) ∧ ∑ f ∈ J, D.n f ≤ S' * ∑ f ∈ J, D.n f * firstAge D Bf f ∧
          ∑ f ∈ J, D.n f * log (sumV Bf v f * (1 / (1 - exp (-(S' * xb))))) - (∑ f ∈ J, D.n f * firstAge D Bf f) * S' - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.x i) +
            (∑ f ∈ J, D.n f) * log (S' * (∑ f ∈ J, D.n f) / ((B.inf' hB fun i => half D B J i * D.x i / w i) * ∑ i ∈ B, w i / D.x i * (1 - exp (-(S' * D.x i))))) - ∑ f ∈ J, D.n f ≤ L + g) ∨
        ∃ (j : ι) (hj : j ∈ B), ∑ f ∈ J, D.n f ≤ S' * ∑ f ∈ J, D.n f * (firstAge D Bf f - D.e j) ∧
          ∑ f ∈ J, D.n f * log (sumV Bf v f) - (∑ f ∈ J, D.n f * (firstAge D Bf f - D.e j)) * S' - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
            (∑ f ∈ J, D.n f) * log (S' * (∑ f ∈ J, D.n f) / (w j / D.time j * (1 - exp (-(S' * D.time j))) * least D B J w ⟨j, hj⟩)) - ∑ f ∈ J, D.n f ≤ L + g)

/-- With such a cover no member of the Gompertz family is above `L + g`. -/
theorem gompertz_cover_under (hD : D.Legal) {xb L g : ℝ} (hxb : 0 < xb) (h : GompertzCover D xb L g) : Under D (gomp xb) univ (L + g) := by
  intro a _ t ht β hβ
  obtain ⟨S, S', S0, S0', ⟨Is, cov, hIs⟩, ⟨B, w, k, J, Bf, v, hl, hSR, up⟩, B', w', J', Bf', v', j1, j2, j3, j4, j5, down⟩ := h.holds
  rcases le_total S a with h1 | h1
  · rcases up with ⟨he, up⟩ | up
    · exact (gompertz_far_up_from_zero hl hD he hxb ht S0 h1 hSR hβ).trans up
    · split_ifs at up with hk
      · exact (gompertz_far_up_last_from_zero hl hD hk hxb ht S0 h1 hSR hβ).trans up
      · exact (gompertz_far_up hl hD hxb ht S0 h1 hSR hβ).trans up
  rcases le_total a (-S') with h2 | h2
  · rcases down with ⟨hB, he, hR, dn⟩ | ⟨j, hj, hR, dn⟩
    · exact (gompertz_far_down_from_zero hD he j1 j2 j3 j4 j5 hB hxb ht S0' h2 hR hβ).trans dn
    · exact (gompertz_far_down hD j1 j2 j3 j4 j5 hj hxb ht S0' h2 hR hβ).trans dn
  obtain ⟨r, hr, hsr⟩ := mem_iUnion₂.1 (cov ⟨h2, h1⟩)
  obtain ⟨u, u0, R, hR⟩ := hIs r hr
  exact under_of_range hD (fun a ha => (u0 a ha).le) R hR (fun a ha t _ i => by rw [gomp_haz_eq]; have := (u0 a ha).ne'; field_simp)
    (fun a ha t _ i => by rw [gomp_cum_eq, gomp_cum_eq]; have := (u0 a ha).ne'; field_simp) a hsr t ht β hβ

/-- **Theorems 10 and 17** of additive_weibull.rst, of Theorem 6: the same for a Gompertz, with late entry or without. -/
theorem gompertz_fit_in_hand (hD : D.Legal) {xb L g : ℝ} (hxb : 0 < xb) (h : GompertzCover D xb L g) {a₀ t₀ : ℝ} {β₀ : Fin p → ℝ} (_ : D.Finite (gomp xb a₀ t₀) β₀) (hL : L ≤ D.logLik (gomp xb a₀ t₀) β₀) :
    ∀ a t β, 0 < t → D.Finite (gomp xb a t) β → D.logLik (gomp xb a t) β ≤ D.logLik (gomp xb a₀ t₀) β₀ + g :=
  fun a t β ht hβ => (gompertz_cover_under hD hxb h a (mem_univ a) t ht β hβ).trans (add_le_add_left hL g)

/-! ### A Weibull of which every unit entered late -/

/-- What the time watched costs over `v = s t`, at the shape `s`; at 0 the log of the last age over the entry. -/
noncomputable def lossNext (D : WatchData ι p) (xb s : ℝ) (i : ι) : ℝ := if s = 0 then log (D.x i / D.e i) else ((D.x i / xb) ^ s - (D.e i / xb) ^ s) / s

/-- `ℓ₀` of Theorem 14: the log-likelihood of the hazard `v / x + β ⬝ᵥ z`. -/
noncomputable def limitLik (D : WatchData ι p) (v : ℝ) (β : Fin p → ℝ) : ℝ := lin D (fun i => 1 / D.x i) (fun i => log (D.x i / D.e i)) v β

/-- What the code has where every unit entered late: ranges that cover the shapes from 0 to 1 in `v = s t`, with the limits of the hazards alone; ranges that cover those from 1 to `S`; and Theorem 12
from `S` on. -/
structure LateCover (D : WatchData ι p) (xb L g : ℝ) : Prop where
  holds : ∃ S, 1 ≤ S ∧
    (∃ Is : Finset (ℝ × ℝ), Icc 0 1 ⊆ ⋃ r ∈ Is, Icc r.1 r.2 ∧ ∀ r ∈ Is, 0 ≤ r.1 ∧
      ∃ R : RangeProof D (fun s i => (D.x i / xb) ^ s / D.x i) (lossNext D xb) (Icc r.1 r.2) (L + g) ι, ∀ i, (∀ s, R.α s i = (D.x i / xb) ^ s / D.x i) ∧ R.ζ i = D.z i) ∧
    (∃ Is : Finset (ℝ × ℝ), Icc 1 S ⊆ ⋃ r ∈ Is, Icc r.1 r.2 ∧ ∀ r ∈ Is, 0 < r.1 ∧
      ∃ R : RangeProof D (fun s i => s * (D.x i / xb) ^ s / D.x i) (fun s i => (D.x i / xb) ^ s - (D.e i / xb) ^ s) (Icc r.1 r.2) (L + g) (ι ⊕ ι ⊕ ι),
        FromSupport D (weib xb) (Icc r.1 r.2) (fun _ => 1) R.α R.ζ) ∧
    ∃ (B : Finset ι) (w : ι → ℝ) (k : ι) (J : Finset ι) (Bf : ι → Finset ι) (v : ι → ι → ℝ) (h : Late D B w k J Bf v),
      weightF D ≤ S * ∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f) ∧
      ∑ f ∈ J, D.n f * log (sumA D Bf v f) - (∑ f ∈ J, D.n f * log (D.x k / lastAge D Bf f)) * S - ∑ i ∈ D.failed \ J, D.n i * log (theta B i * D.time i) +
        max 0 (weightF D * log (S * weightF D / kappa D B J w k ⟨k, h.mem⟩ (1 - (D.e k / D.x k) ^ S)) - weightF D) ≤ L + g

/-- With such a cover no member is above `L + g`, and no point of the limit `ℓ₀` at the shape 0 either. -/
theorem late_cover_under (hD : D.Legal) {xb L g : ℝ} (hxb : 0 < xb) (h : LateCover D xb L g) : Under D (weib xb) (Ioi 0) (L + g) ∧
    ∀ v β, 0 ≤ v → (∀ i, 0 ≤ v / D.x i + β ⬝ᵥ D.z i) → (∀ i ∈ D.failed, 0 < v / D.x i + β ⬝ᵥ D.z i) → limitLik D v β ≤ L + g := by
  obtain ⟨S, S1, ⟨I0, cov0, h0⟩, ⟨Is, cov, hIs⟩, B, w, k, J, Bf, v, hl, hSR, far⟩ := h.holds
  constructor
  · intro s hs t ht β hβ
    have s0 : 0 < s := hs
    rcases le_total S s with h2 | h2
    · exact (weibull_far_up hl hD hxb ht S1 h2 hSR hβ).trans far
    rcases le_total s 1 with h1 | h1
    · obtain ⟨r, hr, hsr⟩ := mem_iUnion₂.1 (cov0 ⟨s0.le, h1⟩)
      obtain ⟨-, R, hR⟩ := h0 r hr
      have ha : ∀ i, (weib xb s t).haz (D.x i) = s * t * ((D.x i / xb) ^ s / D.x i) := fun i => by simp only [weib]; ring
      have hlo : ∀ i, (weib xb s t).cum (D.x i) - (weib xb s t).cum (D.e i) = s * t * lossNext D xb s i := fun i => by
        simp only [weib, lossNext, if_neg s0.ne']; field_simp
      rw [lin_eq ha hlo β]
      refine range_ceiling hD R hsr (by positivity) (fun i => ?_) fun i hi => ?_
      · rw [(hR i).1, (hR i).2, ← ha]; exact (hβ.1 i).1
      · rw [← ha]; exact hβ.2 i hi
    · obtain ⟨r, hr, hsr⟩ := mem_iUnion₂.1 (cov ⟨h1, h2⟩)
      obtain ⟨-, R, hR⟩ := hIs r hr
      exact under_of_range hD (fun _ _ => zero_le_one) R hR (fun s _ t _ i => by simp only [weib, one_mul]) (fun s _ t _ i => by simp only [weib, one_mul]; ring) s hsr t ht β hβ
  · intro v β hv hs hh
    obtain ⟨r, hr, hsr⟩ := mem_iUnion₂.1 (cov0 ⟨le_rfl, zero_le_one⟩)
    obtain ⟨-, R, hR⟩ := h0 r hr
    have e1 : (fun i => (D.x i / xb) ^ (0 : ℝ) / D.x i) = fun i => 1 / D.x i := by funext i; rw [rpow_zero]
    have e2 : lossNext D xb 0 = fun i => log (D.x i / D.e i) := by funext i; rw [lossNext, if_pos rfl]
    have := range_ceiling hD R hsr hv (β := β) (fun i => by rw [(hR i).1, (hR i).2, rpow_zero, mul_one_div]; exact hs i) (fun i hi => by rw [rpow_zero, mul_one_div]; exact hh i hi)
    rw [e1, e2] at this
    exact this

/-- **Theorem 17** of additive_weibull.rst, for a Weibull of which every unit entered late: no member, and no limit of members at the shape 0, is more than the gap above the fit. -/
theorem weibull_late_fit_in_hand (hD : D.Legal) {xb L g : ℝ} (hxb : 0 < xb) (h : LateCover D xb L g) {s₀ t₀ : ℝ} {β₀ : Fin p → ℝ} (_ : D.Finite (weib xb s₀ t₀) β₀) (hL : L ≤ D.logLik (weib xb s₀ t₀) β₀) :
    (∀ s t β, 0 < s → 0 < t → D.Finite (weib xb s t) β → D.logLik (weib xb s t) β ≤ D.logLik (weib xb s₀ t₀) β₀ + g) ∧
      ∀ v β, 0 ≤ v → (∀ i, 0 ≤ v / D.x i + β ⬝ᵥ D.z i) → (∀ i ∈ D.failed, 0 < v / D.x i + β ⬝ᵥ D.z i) → limitLik D v β ≤ D.logLik (weib xb s₀ t₀) β₀ + g := by
  obtain ⟨a, b⟩ := late_cover_under hD hxb h
  exact ⟨fun s t β hs ht hβ => (a s hs t ht β hβ).trans (add_le_add_left hL g), fun v β h1 h2 h3 => (b v β h1 h2 h3).trans (add_le_add_left hL g)⟩

end cover

end Surpyval.AdditiveWeibullCeiling

#print axioms Surpyval.AdditiveWeibullCeiling.fixed_shape_concave
#print axioms Surpyval.AdditiveWeibullCeiling.multipliers_ceiling
#print axioms Surpyval.AdditiveWeibullCeiling.weibull_multipliers
#print axioms Surpyval.AdditiveWeibullCeiling.gompertz_multipliers
#print axioms Surpyval.AdditiveWeibullCeiling.moved_multipliers
#print axioms Surpyval.AdditiveWeibullCeiling.range_ceiling
#print axioms Surpyval.AdditiveWeibullCeiling.weibull_next_to_zero
#print axioms Surpyval.AdditiveWeibullCeiling.weibull_fit_in_hand
#print axioms Surpyval.AdditiveWeibullCeiling.gompertz_fit_in_hand
#print axioms Surpyval.AdditiveWeibullCeiling.weibull_late_fit_in_hand
