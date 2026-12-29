import SurpyvalProofs.OtherMeasuresPlotZeros
import SurpyvalProofs.Plotting

/-!
# A most for the number of peaks over the offsets of a plot

Theorem 31 of other_measures.rst: for each number of plotted ages there is a number that the correlation has no more peaks than, whatever the ages, the positions and the family.
-/

set_option linter.deprecated false

open Finset Real Filter Topology
open Surpyval Surpyval.OtherMeasuresPlotZeros

/-! ## What the slope of the correlation is made of -/

namespace Surpyval.OtherMeasuresPlotZeros.Small

variable {k : ℕ} {d e D E : ℕ} {q r : Mix k}

lemma mono (h : Small d D q) (hd : d ≤ e) (hD : D ≤ E) : Small e E q := ⟨fun m hm => h.few m (hd.trans_lt hm), fun m => (h.low m).trans hD⟩

lemma add (h : Small d D q) (h' : Small d D r) : Small d D (q + r) :=
  ⟨fun m hm => by rw [MvPolynomial.coeff_add, h.few m hm, h'.few m hm, add_zero],
    fun m => by rw [MvPolynomial.coeff_add]; exact (Polynomial.natDegree_add_le _ _).trans (max_le (h.low m) (h'.low m))⟩

lemma sub (h : Small d D q) (h' : Small d D r) : Small d D (q - r) :=
  ⟨fun m hm => by rw [MvPolynomial.coeff_sub, h.few m hm, h'.few m hm, sub_zero],
    fun m => by rw [MvPolynomial.coeff_sub]; exact (Polynomial.natDegree_sub_le _ _).trans (max_le (h.low m) (h'.low m))⟩

lemma zero : Small d D (0 : Mix k) := ⟨fun m _ => by simp, fun m => by simp⟩

lemma sum {α : Type*} (s : Finset α) {f : α → Mix k} (h : ∀ i ∈ s, Small d D (f i)) : Small d D (∑ i ∈ s, f i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using zero
  | insert a s ha ih =>
    rw [sum_insert ha]
    exact (h a (mem_insert_self a s)).add (ih fun i hi => h i (mem_insert_of_mem hi))

lemma mul (h : Small d D q) (h' : Small e E r) : Small (d + e) (D + E) (q * r) := by
  classical
  constructor
  · intro m hm
    rw [MvPolynomial.coeff_mul]
    refine sum_eq_zero fun x hx => ?_
    have hx' := mem_antidiagonal.1 hx
    have : x.1.degree + x.2.degree = m.degree := by rw [← hx', map_add]
    rcases Nat.lt_or_ge d x.1.degree with h1 | h1
    · rw [h.few _ h1, zero_mul]
    · rw [h'.few _ (by omega), mul_zero]
  · intro m
    rw [MvPolynomial.coeff_mul]
    exact Polynomial.natDegree_sum_le_of_forall_le _ _ fun x _ => Polynomial.natDegree_mul_le.trans (add_le_add (h.low _) (h'.low _))

lemma C {R : Co} (hR : R.natDegree ≤ D) : Small 0 D (MvPolynomial.C R : Mix k) := by
  classical
  constructor
  · intro m hm
    rw [MvPolynomial.coeff_C, ite_eq_right]
    rintro rfl; simp at hm
  · intro m
    rw [MvPolynomial.coeff_C]
    split_ifs
    · exact hR
    · simp

lemma X (i : Fin k) : Small 1 0 (MvPolynomial.X i : Mix k) := by
  classical
  constructor
  · intro m hm
    rw [MvPolynomial.X, MvPolynomial.coeff_monomial, ite_eq_right]
    rintro rfl; simp at hm
  · intro m
    rw [MvPolynomial.X, MvPolynomial.coeff_monomial]
    split_ifs <;> simp

end Surpyval.OtherMeasuresPlotZeros.Small

namespace Surpyval.OtherMeasuresPlotPeaks

variable {ι : Type*} {S : Finset ι} {k : ℕ}

/-- The mean and the sum of products about the means, of mixes. -/
noncomputable def avgM (S : Finset ι) (F : ι → Mix k) : Mix k := MvPolynomial.C (Polynomial.C (1 / (#S : ℝ))) * ∑ i ∈ S, F i
noncomputable def covM (S : Finset ι) (F G : ι → Mix k) : Mix k := ∑ i ∈ S, (F i - avgM S F) * (G i - avgM S G)

lemma ev_avgM (p : Fin k → ℝ) (g : ℝ) (F : ι → Mix k) : ev p g (avgM S F) = avg S fun i => ev p g (F i) := by
  rw [avgM, map_mul, ev_C, map_sum, Polynomial.eval_C, avg]; ring

lemma ev_covM (p : Fin k → ℝ) (g : ℝ) (F G : ι → Mix k) : ev p g (covM S F G) = cov S (fun i => ev p g (F i)) fun i => ev p g (G i) := by
  rw [covM, map_sum, cov]
  exact sum_congr rfl fun i _ => by rw [map_mul, map_sub, map_sub, ev_avgM, ev_avgM]

lemma small_avgM {d D : ℕ} {F : ι → Mix k} (h : ∀ i ∈ S, Small d D (F i)) : Small d D (avgM S F) := by
  have := (Small.C (k := k) (D := 0) (R := Polynomial.C (1 / (#S : ℝ))) (by simp)).mul (Small.sum S h)
  exact this.mono (by omega) (by omega)

lemma small_covM {d D e E : ℕ} {F G : ι → Mix k} (h : ∀ i ∈ S, Small d D (F i)) (h' : ∀ i ∈ S, Small e E (G i)) : Small (d + e) (D + E) (covM S F G) :=
  Small.sum S fun i hi => ((h i hi).sub (small_avgM h)).mul ((h' i hi).sub (small_avgM h'))

/-- The numerator of the slope of the correlation, times the product of the ages less the offset: a mix of at most two logs, with polynomials of a degree of at most `k`. -/
noncomputable def top (S : Finset ι) (p : Fin k → ℝ) (c : ι → Fin k) (Y : ι → ℝ) : Mix k :=
  covM S (fun i => MvPolynomial.C (-W1 p (c i))) (fun i => MvPolynomial.C (Polynomial.C (Y i))) * covM S (fun i => MvPolynomial.X (c i)) (fun i => MvPolynomial.X (c i)) -
    covM S (fun i => MvPolynomial.X (c i)) (fun i => MvPolynomial.C (Polynomial.C (Y i))) * covM S (fun i => MvPolynomial.X (c i)) (fun i => MvPolynomial.C (-W1 p (c i)))

lemma top_small (p : Fin k → ℝ) (c : ι → Fin k) (Y : ι → ℝ) : Small 2 k (top S p c Y) := by
  have a : ∀ i ∈ S, Small 0 k (MvPolynomial.C (-W1 p (c i)) : Mix k) := fun i _ => Small.C (by rw [Polynomial.natDegree_neg]; exact W1_degree p _)
  have b : ∀ i ∈ S, Small 0 0 (MvPolynomial.C (Polynomial.C (Y i)) : Mix k) := fun i _ => Small.C (by simp)
  have x : ∀ i ∈ S, Small 1 0 (MvPolynomial.X (c i) : Mix k) := fun i _ => Small.X _
  exact (((small_covM a b).mul (small_covM x x)).mono (by norm_num) (by omega)).sub (((small_covM x b).mul (small_covM x a)).mono (by norm_num) (by omega))

/-- **The slope of the correlation** is the mix, over numbers above 0. -/
lemma slope_by_mix {x Y : ι → ℝ} {p : Fin k → ℝ} {c : ι → Fin k} (hc : ∀ i ∈ S, p (c i) = x i) {g : ℝ} (hg : ∀ i, g < p i)
    (hu : 0 < cov S (fun i => log (x i - g)) fun i => log (x i - g)) (hY : 0 < cov S Y Y) :
    HasDerivAt (offsetCorr S x Y) (ev p g (top S p c Y) / ((W p).eval g * √(cov S (fun i => log (x i - g)) fun i => log (x i - g)) ^ 3 * √(cov S Y Y))) g := by
  set X : ℝ → ι → ℝ := fun g i => log (x i - g) with hX
  set X1 : ι → ℝ := fun i => -(1 / (x i - g)) with hX1
  have d : ∀ i ∈ S, HasDerivAt (fun g => X g i) (X1 i) g := fun i hi =>
    (((hasDerivAt_id g).const_sub (x i)).log (sub_pos.2 (hc i hi ▸ hg (c i))).ne').congr_deriv (by simp only [hX1, id]; ring)
  have davg : ∀ {F : ℝ → ι → ℝ} {F' : ι → ℝ}, (∀ i ∈ S, HasDerivAt (fun s => F s i) (F' i) g) → HasDerivAt (fun s => avg S (F s)) (avg S F') g :=
    fun h => (HasDerivAt.fun_sum h).div_const _
  have dcov : ∀ {F G : ℝ → ι → ℝ} {F' G' : ι → ℝ}, (∀ i ∈ S, HasDerivAt (fun s => F s i) (F' i) g) → (∀ i ∈ S, HasDerivAt (fun s => G s i) (G' i) g) →
      HasDerivAt (fun s => cov S (F s) (G s)) (cov S F' (G g) + cov S (F g) G') g := fun {F G F' G'} h hG => by
    have := HasDerivAt.fun_sum fun i hi => ((h i hi).sub (davg h)).mul ((hG i hi).sub (davg hG))
    refine this.congr_deriv ?_
    unfold cov; rw [← sum_add_distrib]; rfl
  have hu : 0 < cov S (X g) (X g) := hu
  have c1 := dcov (F := X) (G := fun _ => Y) (G' := fun _ => 0) d fun i _ => hasDerivAt_const g (Y i)
  have c2 := (dcov d d).sqrt hu.ne'
  have p1 := sqrt_pos.2 hu
  have p2 := sqrt_pos.2 hY
  have hd := c1.div (c2.mul_const (√(cov S Y Y))) (by positivity)
  have z : cov S (X g) (fun _ : ι => (0 : ℝ)) = 0 := by unfold cov avg; simp
  -- and the mix is that, times a number
  have W1e : ∀ i ∈ S, (-W1 p (c i)).eval g = (W p).eval g * X1 i := fun i hi => by
    have := (sub_pos.2 (hg (c i))).ne'
    rw [Polynomial.eval_neg, eval_W1, eval_W, ← mul_prod_erase _ _ (mem_univ (c i)), hX1]
    simp only [← hc i hi]; field_simp
  have congr : ∀ {f f' h h' : ι → ℝ}, (∀ i ∈ S, f i = f' i) → (∀ i ∈ S, h i = h' i) → cov S f h = cov S f' h' := fun {f f' h h'} h1 h2 => by
    have a1 : avg S f = avg S f' := by unfold avg; rw [sum_congr rfl h1]
    have a2 : avg S h = avg S h' := by unfold avg; rw [sum_congr rfl h2]
    unfold cov; rw [a1, a2]; exact sum_congr rfl fun i hi => by rw [h1 i hi, h2 i hi]
  have hS : S.Nonempty := by
    rw [nonempty_iff_ne_empty]; rintro rfl; simp [cov] at hY
  rw [top, map_sub, map_mul, map_mul, ev_covM, ev_covM, ev_covM, ev_covM]
  simp only [ev_C, ev_X, Polynomial.eval_C]
  have b1 : cov S (fun i => (-W1 p (c i)).eval g) Y = (W p).eval g * cov S X1 Y := by
    rw [congr (f' := fun i => (W p).eval g * X1 i) (h' := Y) W1e fun _ _ => rfl, cov_smul hS]
  have b2 : cov S (fun i => log (p (c i) - g)) (fun i => (-W1 p (c i)).eval g) = (W p).eval g * cov S (X g) X1 := by
    rw [congr (f' := X g) (h' := fun i => (W p).eval g * X1 i) (fun i hi => by simp only [hX, hc i hi]) W1e, cov_comm, cov_smul hS, cov_comm]
  have b3 : cov S (fun i => log (p (c i) - g)) (fun i => log (p (c i) - g)) = cov S (X g) (X g) :=
    congr (fun i hi => by simp only [hX, hc i hi]) fun i hi => by simp only [hX, hc i hi]
  have b4 : cov S (fun i => log (p (c i) - g)) Y = cov S (X g) Y := congr (fun i hi => by simp only [hX, hc i hi]) fun _ _ => rfl
  have hW := W_pos hg
  refine hd.congr_deriv ?_
  rw [b1, b2, b3, b4, z, cov_comm X1 (X g)]
  change _ = _ / ((W p).eval g * √(cov S (X g) (X g)) ^ 3 * √(cov S Y Y))
  set a := √(cov S (X g) (X g)) with ha
  have a2 : cov S (X g) (X g) = a ^ 2 := (sq_sqrt hu.le).symm
  rw [a2]; field_simp; ring

set_option maxHeartbeats 1000000 in
/-- **Theorem 31** of other_measures.rst. For each number `k` of plotted ages there is a number `B`, such that the correlation of any plot with `k` different ages, three of them or more of failures with positions that
rise, has at most `B` peaks over the offsets below the first age: whatever the ages, the positions, and how many points are at one age. -/
theorem plot_peaks_bounded (k : ℕ) : ∃ B : ℕ, ∀ {ι : Type} (S : Finset ι) (x Y : ι → ℝ) (E : ℝ), #(S.image x) = k → Rises S x Y → (∀ i ∈ S, E ≤ x i) → (∃ i ∈ S, x i = E) →
    (∃ i ∈ S, ∃ j ∈ S, E < x i ∧ x i < x j ∧ Y i < Y j) → {gam | gam < E ∧ IsLocalMax (offsetCorr S x Y) gam}.encard ≤ B := by
  obtain ⟨B, hB⟩ := zeros_bounded k 2 (Finset.finsuppAntidiag (Finset.univ : Finset (Fin k)) 2).card k
  refine ⟨B, ?_⟩
  intro ι S x Y E hk h hE h1 h3
  classical
  -- the ages, numbered
  have hS := h.nonempty
  let en := (S.image x).equivFinOfCardEq hk
  let p : Fin k → ℝ := fun j => (en.symm j : ℝ)
  have ex : ∀ i : ι, ∃ j : Fin k, i ∈ S → p j = x i := fun i => by
    by_cases hi : i ∈ S
    · exact ⟨en ⟨x i, mem_image_of_mem x hi⟩, fun _ => by simp only [p, Equiv.symm_apply_apply]⟩
    · obtain ⟨i0, hi0⟩ := hS
      exact ⟨en ⟨x i0, mem_image_of_mem x hi0⟩, fun h => absurd h hi⟩
  choose c hc using ex
  have below : ∀ g ∈ Set.Iio E, ∀ j, g < p j := fun g hg j => by
    obtain ⟨i, hi, e⟩ := mem_image.1 (en.symm j).2
    exact (Set.mem_Iio.1 hg).trans_le ((hE i hi).trans_eq e)
  have hY := h.right_pos
  have var : ∀ g ∈ Set.Iio E, 0 < cov S (fun i => log (x i - g)) fun i => log (x i - g) := fun g hg =>
    (rises_log h fun i hi => (Set.mem_Iio.1 hg).trans_le (hE i hi)).left_pos
  have slope := fun g (hg : g ∈ Set.Iio E) => slope_by_mix (Y := Y) (fun i hi => hc i hi) (below g hg) (var g hg) hY
  -- the mix is not 0 throughout: the correlation rises next to the first age
  have notall : ∃ g ∈ Set.Iio E, ev p g (top S p c Y) ≠ 0 := by
    by_contra hall
    push Not at hall
    obtain ⟨lim, g1, hg1, hgt⟩ := offset_first h hE h1 h3
    -- then the slope is 0 everywhere, and the correlation one number
    have slope0 : ∀ g ∈ Set.Iio E, HasDerivAt (offsetCorr S x Y) 0 g := fun g hg => by
      have := slope g hg
      rwa [hall g hg, zero_div] at this
    have const : ∀ g ∈ Set.Iio E, offsetCorr S x Y g = offsetCorr S x Y g1 := fun g hg =>
      (convex_Iio E).is_const_of_fderivWithin_eq_zero (𝕜 := ℝ) (fun y hy => (slope0 y hy).differentiableAt.differentiableWithinAt)
        (fun y hy => by
          rw [fderivWithin_of_isOpen isOpen_Iio hy, (slope0 y hy).hasFDerivAt.fderiv]; ext; simp) hg hg1
    have : Tendsto (offsetCorr S x Y) (𝓝[<] E) (𝓝 (offsetCorr S x Y g1)) :=
      tendsto_const_nhds.congr' (by filter_upwards [self_mem_nhdsWithin] with g hg using (const g hg).symm)
    exact hgt.ne (tendsto_nhds_unique lim this)
  refine (Set.encard_le_encard fun g hg => ?_).trans (hB (top S p c Y) p (Set.Iio E) (top_small p c Y) (tops_le 2 _) isOpen_Iio Set.ordConnected_Iio below notall)
  have e := hg.2.hasDerivAt_eq_zero (slope g hg.1)
  have w := W_pos (below g hg.1)
  have s1 := sqrt_pos.2 (var g hg.1)
  have s2 := sqrt_pos.2 hY
  exact ⟨hg.1, (div_eq_zero_iff.1 e).resolve_right (by positivity)⟩

end Surpyval.OtherMeasuresPlotPeaks

#print axioms Surpyval.OtherMeasuresPlotPeaks.plot_peaks_bounded
