import Mathlib

/-!
# How many peaks: the Gaussian and the AMH copula of two series

`docs/proofs/copulas.rst`, Theorem 2 and Theorem 4 (a), (b): every row is seen in both series. A
*top* is a point near which nothing in the range is higher; a peak is one.
-/

open Set Finset Polynomial

namespace Surpyval.CopulasPeaks

/-! ## Counting -/

/-- Between two tops of a function there is a point at which its slope is 0. -/
lemma flat_between {f f' : ℝ → ℝ} {a b : ℝ} (hab : a < b) (hf : ContinuousOn f (Icc a b))
    (hd : ∀ x ∈ Ioo a b, HasDerivAt f (f' x) x) (ha : IsLocalMaxOn f (Icc a b) a)
    (hb : IsLocalMaxOn f (Icc a b) b) : ∃ c ∈ Ioo a b, f' c = 0 := by
  obtain ⟨c, hc, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hab.le) hf
  -- where the lowest point is an end, the function is level near it
  have level : ∀ e, e = a ∨ e = b → IsLocalMaxOn f (Icc a b) e → IsMinOn f (Icc a b) e →
      ∃ c ∈ Ioo a b, f' c = 0 := by
    intro e he hM hm
    have hev : ∀ᶠ x in nhdsWithin e (Icc a b), f x = f e := by
      filter_upwards [hM, self_mem_nhdsWithin] with x h1 h2 using le_antisymm h1 (hm h2)
    obtain ⟨U, hU, he', hsub⟩ := mem_nhdsWithin.mp hev
    have : (U ∩ Ioo a b).Nonempty := by
      have hcl : e ∈ closure (Ioo a b) := by
        rw [closure_Ioo hab.ne]; rcases he with rfl | rfl
        · exact left_mem_Icc.mpr hab.le
        · exact right_mem_Icc.mpr hab.le
      exact mem_closure_iff.mp hcl U hU he'
    obtain ⟨x, hx1, hx2⟩ := this
    refine ⟨x, hx2, ?_⟩
    have : f =ᶠ[nhds x] fun _ => f e := by
      filter_upwards [(hU.inter isOpen_Ioo).mem_nhds ⟨hx1, hx2⟩] with y hy
      exact hsub ⟨hy.1, Ioo_subset_Icc_self hy.2⟩
    exact (hd x hx2).unique ((hasDerivAt_const x (f e)).congr_of_eventuallyEq this)
  rcases eq_or_lt_of_le hc.1 with h | h
  · exact level c (Or.inl h.symm) (h ▸ ha) hmin
  rcases eq_or_lt_of_le hc.2 with h' | h'
  · exact level c (Or.inr h') (h' ▸ hb) hmin
  · refine ⟨c, ⟨h, h'⟩, ?_⟩
    have : IsLocalMin f c := hmin.isLocalMin (Icc_mem_nhds h h')
    exact this.hasDerivAt_eq_zero (hd c ⟨h, h'⟩)

/-- `q` tops have `q - 1` zeros of the slope strictly between them. -/
lemma flats_between {f f' : ℝ → ℝ} {I : Set ℝ} (hI : I.OrdConnected) (hf : ContinuousOn f I)
    (hd : ∀ x ∈ interior I, HasDerivAt f (f' x) x) (S : Finset ℝ)
    (hS : ∀ x ∈ S, x ∈ I ∧ IsLocalMaxOn f I x) :
    ∃ Z : Finset ℝ, S.card ≤ Z.card + 1 ∧ Disjoint Z S ∧
      ∀ z ∈ Z, f' z = 0 ∧ z ∈ interior I ∧ ∃ x ∈ S, z < x := by
  classical
  induction S using Finset.induction_on_max with
  | empty => exact ⟨∅, by simp, by simp, by simp⟩
  | insert x S hx ih =>
    obtain ⟨Z, h1, h2, h3⟩ := ih fun y hy => hS y (Finset.mem_insert_of_mem hy)
    rcases S.eq_empty_or_nonempty with rfl | hne
    · exact ⟨∅, by simp, by simp, by simp⟩
    set y := S.max' hne with hy
    have hyS : y ∈ S := S.max'_mem hne
    have hyx : y < x := hx y hyS
    obtain ⟨Iy, my⟩ := hS y (Finset.mem_insert_of_mem hyS)
    obtain ⟨Ix, mx⟩ := hS x (Finset.mem_insert_self _ _)
    have sub : Icc y x ⊆ I := hI.out Iy Ix
    have sub' : Ioo y x ⊆ interior I := by
      rw [← interior_Icc]; exact interior_mono sub
    obtain ⟨c, hc, hc0⟩ := flat_between hyx (hf.mono sub) (fun z hz => hd z (sub' hz))
      (my.on_subset sub) (mx.on_subset sub)
    have big : ∀ z ∈ Z, z < y := fun z hz => by
      obtain ⟨w, hw, hzw⟩ := (h3 z hz).2.2
      exact hzw.trans_le (S.le_max' w hw)
    have hcZ : c ∉ Z := fun h => lt_asymm (big c h) hc.1
    refine ⟨insert c Z, ?_, ?_, ?_⟩
    · rw [Finset.card_insert_of_notMem hcZ,
        Finset.card_insert_of_notMem fun h => lt_irrefl _ (hx x h)]
      omega
    · rw [Finset.disjoint_left]
      intro z hz hz'
      rcases Finset.mem_insert.mp hz with rfl | hz
      · rcases Finset.mem_insert.mp hz' with h | h
        · exact hc.2.ne h
        · exact absurd (S.le_max' _ h) (not_le.mpr hc.1)
      · rcases Finset.mem_insert.mp hz' with h | h
        · exact absurd (big z hz) (by rw [h]; exact not_lt.mpr hyx.le)
        · exact (Finset.disjoint_left.mp h2) hz h
    · intro z hz
      rcases Finset.mem_insert.mp hz with rfl | hz
      · exact ⟨hc0, sub' hc, x, Finset.mem_insert_self _ _, hc.2⟩
      · obtain ⟨w, hw, h⟩ := (h3 z hz).2.2
        exact ⟨(h3 z hz).1, (h3 z hz).2.1, w, Finset.mem_insert_of_mem hw, h⟩

/-- Where the slope has the zeros of a polynomial that is not 0: `q` tops, `e` of them at an end of
the range, need a degree of at least `2 q - 1 - e`. -/
lemma tops_le {f f' : ℝ → ℝ} {I : Set ℝ} (hI : I.OrdConnected) (hf : ContinuousOn f I)
    (hd : ∀ x ∈ interior I, HasDerivAt f (f' x) x) {P : ℝ[X]} (hP : P ≠ 0)
    (hz : ∀ x ∈ interior I, f' x = 0 → P.eval x = 0) (S E : Finset ℝ)
    (hS : ∀ x ∈ S, x ∈ I ∧ IsLocalMaxOn f I x) (hE : ∀ x ∈ S, x ∉ interior I → x ∈ E) :
    2 * S.card ≤ P.natDegree + 1 + E.card := by
  classical
  obtain ⟨Z, h1, h2, h3⟩ := flats_between hI hf hd S hS
  have sub : Z ∪ (S \ E) ⊆ P.roots.toFinset := by
    intro z hz'
    rw [Multiset.mem_toFinset, mem_roots hP, IsRoot.def]
    rcases Finset.mem_union.mp hz' with h | h
    · exact hz z (h3 z h).2.1 (h3 z h).1
    · obtain ⟨hzS, hzE⟩ := Finset.mem_sdiff.mp h
      have hi : z ∈ interior I := by
        by_contra hn; exact hzE (hE z hzS hn)
      exact hz z hi
        (((hS z hzS).2.isLocalMax (mem_interior_iff_mem_nhds.mp hi)).hasDerivAt_eq_zero (hd z hi))
  have c1 := (Finset.card_le_card sub).trans
    ((Multiset.toFinset_card_le _).trans (card_roots' P))
  rw [Finset.card_union_of_disjoint (h2.mono_right Finset.sdiff_subset)] at c1
  have c2 := Finset.le_card_sdiff E S
  omega

/-! ## The Gaussian -/

/-- The density of the Gaussian copula at the normal scores `a`, `b`. -/
noncomputable def gauss (r a b : ℝ) : ℝ :=
  (1 - r ^ 2) ^ (-(1 / 2) : ℝ)
    * Real.exp (-(r ^ 2 * (a ^ 2 + b ^ 2) - 2 * r * a * b) / (2 * (1 - r ^ 2)))

/-- Its log-likelihood on rows seen in both series, with the weights `n`. -/
noncomputable def gaussLik {I : Type*} [Fintype I] (n a b : I → ℝ) (r : ℝ) : ℝ :=
  ∑ i, n i * Real.log (gauss r (a i) (b i))

lemma log_gauss {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b : ℝ) :
    Real.log (gauss r a b) = -(1 / 2) * Real.log (1 - r ^ 2)
      - (r ^ 2 * (a ^ 2 + b ^ 2) - 2 * r * a * b) / (2 * (1 - r ^ 2)) := by
  have h : 0 < 1 - r ^ 2 := by nlinarith [hr.1, hr.2]
  rw [gauss, Real.log_mul (Real.rpow_pos_of_pos h _).ne' (Real.exp_ne_zero _),
    Real.log_rpow h, Real.log_exp]
  ring

/-- The cubic of the page. -/
noncomputable def cubic (N A B : ℝ) : ℝ[X] :=
  C (-N) * X ^ 3 + C B * X ^ 2 + C (N - A) * X + C B

lemma gauss_slope {I : Type*} [Fintype I] (n a b : I → ℝ) {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) :
    HasDerivAt (gaussLik n a b) ((cubic (∑ i, n i) (∑ i, n i * (a i ^ 2 + b i ^ 2))
      (∑ i, n i * (a i * b i))).eval r / (1 - r ^ 2) ^ 2) r := by
  have h : 0 < 1 - r ^ 2 := by nlinarith [hr.1, hr.2]
  have one : ∀ i, HasDerivAt (fun r => n i * Real.log (gauss r (a i) (b i)))
      (n i * ((r * (1 - r ^ 2) + a i * b i * (1 + r ^ 2) - (a i ^ 2 + b i ^ 2) * r)
        / (1 - r ^ 2) ^ 2)) r := by
    intro i
    refine HasDerivAt.const_mul _ ?_
    have d0 : HasDerivAt (fun r : ℝ => 1 - r ^ 2) (-(2 * r)) r := by
      simpa using ((hasDerivAt_id r).pow 2).const_sub 1
    have d1 : HasDerivAt (fun r : ℝ => r ^ 2 * (a i ^ 2 + b i ^ 2) - 2 * r * a i * b i)
        (2 * r * (a i ^ 2 + b i ^ 2) - 2 * a i * b i) r := by
      have x1 := ((hasDerivAt_id r).pow 2).mul_const (a i ^ 2 + b i ^ 2)
      have x2 := (((hasDerivAt_id r).const_mul 2).mul_const (a i)).mul_const (b i)
      simpa using x1.fun_sub x2
    have d2 := ((d0.log h.ne').const_mul (-(1 / 2) : ℝ)).sub
      (d1.div (d0.const_mul 2) (mul_pos two_pos h).ne')
    refine (d2.congr_of_eventuallyEq ?_).congr_deriv ?_
    · filter_upwards [isOpen_Ioo.mem_nhds hr] with s hs using log_gauss hs _ _
    · field_simp
      ring
  refine (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => one i).congr_deriv ?_
  simp only [cubic, eval_add, eval_mul, eval_C, eval_pow, eval_X, Finset.sum_mul, ← Finset.sum_sub_distrib,
    ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib, Finset.sum_div]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- **Theorem 4 (a)** of copulas.rst. Let every row be seen in both series. The Gaussian copula has
at most two tops. -/
theorem gauss_two_peaks {I : Type*} [Fintype I] (n a b : I → ℝ) (hN : 0 < ∑ i, n i)
    (S : Finset ℝ) (hS : ∀ r ∈ S, r ∈ Ioo (-1 : ℝ) 1 ∧
      IsLocalMaxOn (gaussLik n a b) (Ioo (-1) 1) r) : S.card ≤ 2 := by
  set P := cubic (∑ i, n i) (∑ i, n i * (a i ^ 2 + b i ^ 2)) (∑ i, n i * (a i * b i)) with hP
  have deg : P.natDegree ≤ 3 := by
    rw [hP, cubic]; compute_degree
  have hP0 : P ≠ 0 := by
    intro h
    have : P.coeff 3 = 0 := by rw [h]; simp
    rw [hP, cubic] at this
    generalize (∑ i, n i) = N at this hN
    simp only [coeff_add, coeff_C_mul, coeff_X_pow, coeff_X, coeff_C] at this
    norm_num at this
    linarith
  have := tops_le (f := gaussLik n a b) (I := Ioo (-1 : ℝ) 1) ordConnected_Ioo
    (fun r hr => (gauss_slope n a b hr).continuousAt.continuousWithinAt)
    (fun r hr => gauss_slope n a b (interior_subset hr)) hP0
    (fun r hr h => by
      have hr := interior_subset hr
      have h1 : 0 < 1 - r ^ 2 := by nlinarith [hr.1, hr.2]
      exact (div_eq_zero_iff.mp h).resolve_right (pow_ne_zero 2 h1.ne'))
    S ∅ hS (fun r hr h => absurd (by rw [interior_Ioo]; exact (hS r hr).1) h)
  simp only [Finset.card_empty, add_zero] at this
  omega

end Surpyval.CopulasPeaks

#print axioms Surpyval.CopulasPeaks.gauss_two_peaks
