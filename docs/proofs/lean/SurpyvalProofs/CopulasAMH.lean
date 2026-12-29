import SurpyvalProofs.CopulasPeaks

/-!
# The AMH copula of two series

`docs/proofs/copulas.rst`, Theorem 2 (there is always a best answer, truncation included) and
Theorem 4 (b) (at most `(3 K + 2) / 2` peaks for `K` different rows seen in both series).
-/

open Set Finset Polynomial

namespace Surpyval.CopulasAMH

/-! ## The copula -/

/-- The AMH copula: the chance that the two probabilities are at most `u` and `v`. -/
noncomputable def cop (t u v : ℝ) : ℝ := u * v / (1 - t * (1 - u) * (1 - v))

/-- Its slope in `u`: the chance that the second is at most `v`, given the first at `u`. -/
noncomputable def giv (t u v : ℝ) : ℝ := v * (1 - t * (1 - v)) / (1 - t * (1 - u) * (1 - v)) ^ 2

/-- Its density. -/
noncomputable def den (t u v : ℝ) : ℝ :=
  ((1 - t) * (1 - t * (1 - u) * (1 - v)) + 2 * t * (u * v)) / (1 - t * (1 - u) * (1 - v)) ^ 3

/-- What a row says of one series: its probability is `u`, or is in the range from `a` to `b`. -/
inductive Side
  | seen (u : ℝ)
  | range (a b : ℝ)

/-- A seen probability is above 0 and below 1; a range is an interval of positive length. -/
def Side.Legal : Side → Prop
  | .seen u => 0 < u ∧ u < 1
  | .range a b => 0 ≤ a ∧ a < b ∧ b ≤ 1

/-- The likelihood of a row. -/
noncomputable def like (t : ℝ) : Side → Side → ℝ
  | .seen u, .seen v => den t u v
  | .seen u, .range a b => giv t u b - giv t u a
  | .range a b, .seen v => giv t v b - giv t v a
  | .range a b, .range a' b' => cop t b b' - cop t a b' - (cop t b a' - cop t a a')

lemma base_pos {t u v : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hu : u ∈ Icc (0 : ℝ) 1)
    (hv : v ∈ Icc (0 : ℝ) 1) (h : 0 < u ∨ 0 < v) : 0 < 1 - t * (1 - u) * (1 - v) := by
  have h1 : 0 ≤ (1 - u) * (1 - v) := mul_nonneg (by linarith [hu.2]) (by linarith [hv.2])
  have h2 : (1 - u) * (1 - v) < 1 := by
    rcases h with h | h
    · nlinarith [hu.2, hv.1, hv.2]
    · nlinarith [hv.2, hu.1, hu.2]
  nlinarith [ht.1, ht.2]

lemma top_pos {t u v : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hu : u ∈ Ioo (0 : ℝ) 1)
    (hv : v ∈ Ioo (0 : ℝ) 1) : 0 < (1 - t) * (1 - t * (1 - u) * (1 - v)) + 2 * t * (u * v) := by
  have hb := base_pos ht (Ioo_subset_Icc_self hu) (Ioo_subset_Icc_self hv) (Or.inl hu.1)
  have p : 0 < u * v := mul_pos hu.1 hv.1
  rcases le_or_gt 0 t with h | h
  · rcases eq_or_lt_of_le ht.2 with rfl | h1
    · nlinarith
    · nlinarith [mul_pos (sub_pos.mpr h1) hb, mul_nonneg h p.le]
  · have m : 0 < (1 - u) * (1 - v) := mul_pos (by linarith [hu.2]) (by linarith [hv.2])
    have k : u * v < 1 := by nlinarith [hu.1, hu.2, hv.1, hv.2]
    -- `(1 - t) (1 + |t| m) - 2 |t| p`, with `p < 1 + m - (2 - u - v) ...`
    have q : u * v = 1 - (1 - u) - (1 - v) + (1 - u) * (1 - v) := by ring
    have s1 : 0 < 1 - u := by linarith [hu.2]
    have s2 : 0 < 1 - v := by linarith [hv.2]
    have k2 : (1 - u) * (1 - v) < 1 - u := by nlinarith [hv.1]
    nlinarith [ht.1, mul_pos (neg_pos.mpr h) p, mul_pos (neg_pos.mpr h) m,
      mul_nonneg (neg_pos.mpr h).le (by linarith [ht.1] : 0 ≤ 1 + t)]

lemma den_pos {t u v : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hu : u ∈ Ioo (0 : ℝ) 1)
    (hv : v ∈ Ioo (0 : ℝ) 1) : 0 < den t u v :=
  div_pos (top_pos ht hu hv)
    (pow_pos (base_pos ht (Ioo_subset_Icc_self hu) (Ioo_subset_Icc_self hv) (Or.inl hu.1)) 3)

/-- `giv` is the slope of the copula in its first argument. -/
lemma cop_slope {t u v : ℝ} (h : 1 - t * (1 - u) * (1 - v) ≠ 0) :
    HasDerivAt (fun u => cop t u v) (giv t u v) u := by
  have d0 : HasDerivAt (fun u : ℝ => 1 - t * (1 - u) * (1 - v)) (t * (1 - v)) u := by
    have := ((((hasDerivAt_id u).const_sub 1).const_mul t).mul_const (1 - v)).const_sub 1
    simpa using this
  refine (((hasDerivAt_id u).mul_const v).fun_div d0 h).congr_deriv ?_
  rw [giv]
  simp only [id]
  congr 1
  ring

/-- `den` is the slope of `giv` in the second. -/
lemma giv_slope {t u v : ℝ} (h : 1 - t * (1 - u) * (1 - v) ≠ 0) :
    HasDerivAt (fun v => giv t u v) (den t u v) v := by
  have d0 : HasDerivAt (fun v : ℝ => 1 - t * (1 - u) * (1 - v)) (t * (1 - u)) v := by
    have := (((hasDerivAt_id v).const_sub 1).const_mul (t * (1 - u))).const_sub 1
    simpa using this
  have d1 : HasDerivAt (fun v : ℝ => v * (1 - t * (1 - v))) (1 - t * (1 - v) + v * t) v := by
    have := (hasDerivAt_id v).fun_mul ((((hasDerivAt_id v).const_sub 1).const_mul t).const_sub 1)
    simpa using this
  refine (d1.fun_div (d0.fun_pow 2) (pow_ne_zero 2 h)).congr_deriv ?_
  rw [den, div_eq_div_iff (pow_ne_zero 2 (pow_ne_zero 2 h)) (pow_ne_zero 3 h)]
  simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one]
  ring

lemma cop_symm (t u v : ℝ) : cop t u v = cop t v u := by
  rw [cop, cop, mul_comm u v, mul_right_comm t]

lemma giv_mono {t u : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (hu : u ∈ Ioo (0 : ℝ) 1) :
    StrictMonoOn (fun v => giv t u v) (Icc 0 1) := by
  have b : ∀ v ∈ Icc (0 : ℝ) 1, 1 - t * (1 - u) * (1 - v) ≠ 0 := fun v hv =>
    (base_pos ht (Ioo_subset_Icc_self hu) hv (Or.inl hu.1)).ne'
  refine strictMonoOn_of_deriv_pos (convex_Icc 0 1)
    (fun v hv => (giv_slope (b v hv)).continuousAt.continuousWithinAt) fun v hv => ?_
  rw [interior_Icc] at hv
  rw [(giv_slope (b v (Ioo_subset_Icc_self hv))).deriv]
  exact den_pos ht hu hv

lemma rect_mono {t a b : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) (ha : 0 ≤ a) (hab : a < b) (hb : b ≤ 1) :
    StrictMonoOn (fun u => cop t u b - cop t u a) (Icc 0 1) := by
  have cont : ∀ v ∈ Icc (0 : ℝ) 1, ContinuousOn (fun u => cop t u v) (Icc 0 1) := by
    intro v hv
    rcases hv.1.eq_or_lt with rfl | h
    · simp only [cop, mul_zero, zero_div]; exact continuousOn_const
    · exact fun u hu => (cop_slope (base_pos ht hu hv (Or.inr h)).ne').continuousAt.continuousWithinAt
  have ma : a ∈ Icc (0 : ℝ) 1 := ⟨ha, hab.le.trans hb⟩
  have mb : b ∈ Icc (0 : ℝ) 1 := ⟨ha.trans hab.le, hb⟩
  refine strictMonoOn_of_deriv_pos (convex_Icc 0 1) ((cont b mb).sub (cont a ma)) fun u hu => ?_
  rw [interior_Icc] at hu
  have hu' := Ioo_subset_Icc_self hu
  rw [((cop_slope (base_pos ht hu' mb (Or.inl hu.1)).ne').fun_sub
    (cop_slope (base_pos ht hu' ma (Or.inl hu.1)).ne')).deriv]
  exact sub_pos.mpr (giv_mono ht hu ma mb hab)

/-- Every row has a likelihood above 0, at every parameter, the ends included. -/
lemma like_pos {t : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) {s s' : Side} (h : s.Legal) (h' : s'.Legal) :
    0 < like t s s' := by
  cases s with
  | seen u => cases s' with
    | seen v => exact den_pos ht h h'
    | range a b =>
      exact sub_pos.mpr (giv_mono ht h ⟨h'.1, h'.2.1.le.trans h'.2.2⟩
        ⟨h'.1.trans h'.2.1.le, h'.2.2⟩ h'.2.1)
  | range a b => cases s' with
    | seen v =>
      exact sub_pos.mpr (giv_mono ht h' ⟨h.1, h.2.1.le.trans h.2.2⟩
        ⟨h.1.trans h.2.1.le, h.2.2⟩ h.2.1)
    | range a' b' =>
      have := rect_mono ht h'.1 h'.2.1 h'.2.2 ⟨h.1, h.2.1.le.trans h.2.2⟩
        ⟨h.1.trans h.2.1.le, h.2.2⟩ h.2.1
      simp only [like] at this ⊢
      linarith

lemma cop_cont {u v : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) :
    ContinuousOn (fun t => cop t u v) (Icc (-1) 1) := by
  rcases hu.1.eq_or_lt with rfl | h
  · simp only [cop, zero_mul, zero_div]; exact continuousOn_const
  · have c1 : Continuous fun t : ℝ => 1 - t * (1 - u) * (1 - v) := by fun_prop
    exact continuousOn_const.div c1.continuousOn fun t ht => (base_pos ht hu hv (Or.inl h)).ne'

lemma giv_cont {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Icc (0 : ℝ) 1) :
    ContinuousOn (fun t => giv t u v) (Icc (-1) 1) := by
  have c1 : Continuous fun t : ℝ => (1 - t * (1 - u) * (1 - v)) ^ 2 := by fun_prop
  have c2 : Continuous fun t : ℝ => v * (1 - t * (1 - v)) := by fun_prop
  exact c2.continuousOn.div c1.continuousOn fun t ht =>
    pow_ne_zero 2 (base_pos ht (Ioo_subset_Icc_self hu) hv (Or.inl hu.1)).ne'

lemma like_cont {s s' : Side} (h : s.Legal) (h' : s'.Legal) :
    ContinuousOn (fun t => like t s s') (Icc (-1) 1) := by
  cases s with
  | seen u => cases s' with
    | seen v =>
      have c1 : Continuous fun t : ℝ => (1 - t * (1 - u) * (1 - v)) ^ 3 := by fun_prop
      have c2 : Continuous fun t : ℝ =>
          (1 - t) * (1 - t * (1 - u) * (1 - v)) + 2 * t * (u * v) := by fun_prop
      exact c2.continuousOn.div c1.continuousOn fun t ht => pow_ne_zero 3
        (base_pos ht (Ioo_subset_Icc_self h) (Ioo_subset_Icc_self h') (Or.inl h.1)).ne'
    | range a b =>
      exact (giv_cont h ⟨h'.1.trans h'.2.1.le, h'.2.2⟩).sub
        (giv_cont h ⟨h'.1, h'.2.1.le.trans h'.2.2⟩)
  | range a b =>
    have ma : a ∈ Icc (0 : ℝ) 1 := ⟨h.1, h.2.1.le.trans h.2.2⟩
    have mb : b ∈ Icc (0 : ℝ) 1 := ⟨h.1.trans h.2.1.le, h.2.2⟩
    cases s' with
    | seen v => exact (giv_cont h' mb).sub (giv_cont h' ma)
    | range a' b' =>
      have ma' : a' ∈ Icc (0 : ℝ) 1 := ⟨h'.1, h'.2.1.le.trans h'.2.2⟩
      have mb' : b' ∈ Icc (0 : ℝ) 1 := ⟨h'.1.trans h'.2.1.le, h'.2.2⟩
      exact ((cop_cont mb mb').sub (cop_cont ma mb')).sub ((cop_cont mb ma').sub (cop_cont ma ma'))

/-! ## Theorem 2 -/

/-- A row: what it says of each series, the window of each (0 to 1 where there is none), and its
count or weight. -/
structure Row where
  one : Side
  two : Side
  window : (ℝ × ℝ) × (ℝ × ℝ)
  n : ℝ

/-- What is said of each series is legal, and so are the windows. -/
def Row.Legal (r : Row) : Prop :=
  r.one.Legal ∧ r.two.Legal ∧ (Side.range r.window.1.1 r.window.1.2).Legal ∧
    (Side.range r.window.2.1 r.window.2.2).Legal

/-- The log-likelihood: the mass of a row's window divides its likelihood. -/
noncomputable def logLik (rows : List Row) (t : ℝ) : ℝ :=
  (rows.map fun r => r.n * Real.log (like t r.one r.two /
    like t (.range r.window.1.1 r.window.1.2) (.range r.window.2.1 r.window.2.2))).sum

/-- **Theorem 2** of copulas.rst. The AMH always has a best answer: any rows, any truncation. -/
theorem amh_best (rows : List Row) (h : ∀ r ∈ rows, r.Legal) :
    ∃ t ∈ Icc (-1 : ℝ) 1, ∀ s ∈ Icc (-1 : ℝ) 1, logLik rows s ≤ logLik rows t := by
  have cont : ContinuousOn (logLik rows) (Icc (-1) 1) := by
    unfold logLik
    refine continuousOn_list_sum rows fun r hr => ?_
    obtain ⟨h1, h2, h3, h4⟩ := h r hr
    exact continuousOn_const.mul (ContinuousOn.log
      ((like_cont h1 h2).div (like_cont h3 h4) fun t ht => (like_pos ht h3 h4).ne')
      fun t ht => (div_pos (like_pos ht h1 h2) (like_pos ht h3 h4)).ne')
  exact isCompact_Icc.exists_isMaxOn ⟨0, by norm_num, by norm_num⟩ cont

/-! ## Theorem 4 (b) -/

/-- The log-likelihood of rows seen in both series, one for each pair in `K`, with its weight. -/
noncomputable def seenLik (K : Finset (ℝ × ℝ)) (n : ℝ × ℝ → ℝ) (t : ℝ) : ℝ :=
  ∑ k ∈ K, n k * Real.log (den t k.1 k.2)

/-- `1 - t (1 - u) (1 - v)` as a polynomial in `t`. -/
noncomputable def lin (k : ℝ × ℝ) : ℝ[X] := C 1 - C ((1 - k.1) * (1 - k.2)) * X

/-- The cubic under `Q`. -/
noncomputable def under (k : ℝ × ℝ) : ℝ[X] :=
  lin k * ((C 1 - X) * lin k + C (2 * (k.1 * k.2)) * X)

/-- `Q` of the page, with `m = (1 - u) (1 - v)` and `p = u v`. -/
noncomputable def quad (k : ℝ × ℝ) : ℝ[X] :=
  C (2 * ((1 - k.1) * (1 - k.2)) + 2 * (k.1 * k.2) - 1)
    + C (2 * ((1 - k.1) * (1 - k.2)) * (2 * (k.1 * k.2) - (1 - k.1) * (1 - k.2))) * X
    + C (((1 - k.1) * (1 - k.2)) ^ 2) * X ^ 2

lemma under_pos {t : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) {k : ℝ × ℝ} (h1 : k.1 ∈ Ioo (0 : ℝ) 1)
    (h2 : k.2 ∈ Ioo (0 : ℝ) 1) : 0 < (under k).eval t := by
  have a := base_pos ht (Ioo_subset_Icc_self h1) (Ioo_subset_Icc_self h2) (Or.inl h1.1)
  have b := top_pos ht h1 h2
  have : (under k).eval t = (1 - t * (1 - k.1) * (1 - k.2)) *
      ((1 - t) * (1 - t * (1 - k.1) * (1 - k.2)) + 2 * t * (k.1 * k.2)) := by
    simp only [under, lin, eval_mul, eval_add, eval_sub, eval_C, eval_X]; ring
  rw [this]; exact mul_pos a b

lemma log_den_slope {t : ℝ} (ht : t ∈ Icc (-1 : ℝ) 1) {k : ℝ × ℝ} (h1 : k.1 ∈ Ioo (0 : ℝ) 1)
    (h2 : k.2 ∈ Ioo (0 : ℝ) 1) : HasDerivAt (fun t => Real.log (den t k.1 k.2))
      ((quad k).eval t / (under k).eval t) t := by
  have a := (base_pos ht (Ioo_subset_Icc_self h1) (Ioo_subset_Icc_self h2) (Or.inl h1.1)).ne'
  have b := (top_pos ht h1 h2).ne'
  have d0 : HasDerivAt (fun t : ℝ => 1 - t * (1 - k.1) * (1 - k.2)) (-((1 - k.1) * (1 - k.2))) t := by
    have := (((hasDerivAt_id t).mul_const (1 - k.1)).mul_const (1 - k.2)).const_sub 1
    simpa using this
  have d1 : HasDerivAt (fun t : ℝ => (1 - t) * (1 - t * (1 - k.1) * (1 - k.2))
      + 2 * t * (k.1 * k.2)) (-1 * (1 - t * (1 - k.1) * (1 - k.2))
      + (1 - t) * (-((1 - k.1) * (1 - k.2))) + 2 * (k.1 * k.2)) t := by
    have x1 := ((hasDerivAt_id t).const_sub 1).fun_mul d0
    have x2 := ((hasDerivAt_id t).const_mul 2).mul_const (k.1 * k.2)
    simpa using x1.fun_add x2
  have := (d1.fun_div (d0.fun_pow 3) (pow_ne_zero 3 a)).log (div_ne_zero b (pow_ne_zero 3 a))
  refine this.congr_deriv ?_
  have e : (under k).eval t = (1 - t * (1 - k.1) * (1 - k.2)) *
      ((1 - t) * (1 - t * (1 - k.1) * (1 - k.2)) + 2 * t * (k.1 * k.2)) := by
    simp only [under, lin, eval_mul, eval_add, eval_sub, eval_C, eval_X]; ring
  have e' : (quad k).eval t = (2 * ((1 - k.1) * (1 - k.2)) + 2 * (k.1 * k.2) - 1)
      + (2 * ((1 - k.1) * (1 - k.2)) * (2 * (k.1 * k.2) - (1 - k.1) * (1 - k.2))) * t
      + ((1 - k.1) * (1 - k.2)) ^ 2 * t ^ 2 := by
    simp only [quad, eval_mul, eval_add, eval_C, eval_X, eval_pow]
  rw [e, e']
  simp only [Nat.cast_ofNat, Nat.add_one_sub_one]
  set D := 1 - t * (1 - k.1) * (1 - k.2) with hD
  set E := (1 - t) * D + 2 * t * (k.1 * k.2) with hE
  rw [div_div_eq_mul_div, div_mul_eq_mul_div, div_div, div_eq_div_iff
    (mul_ne_zero (pow_ne_zero 2 (pow_ne_zero 3 a)) b) (mul_ne_zero a b)]
  rw [hE, hD]
  ring

/-- The numerator of the slope of the log-likelihood. -/
noncomputable def numer (K : Finset (ℝ × ℝ)) (n : ℝ × ℝ → ℝ) : ℝ[X] :=
  open Classical in ∑ k ∈ K, C (n k) * quad k * ∏ j ∈ K.erase k, under j

lemma under_degree (k : ℝ × ℝ) : (under k).natDegree ≤ 3 := by
  unfold under lin; compute_degree

lemma quad_degree (k : ℝ × ℝ) : (quad k).natDegree ≤ 2 := by
  unfold quad; compute_degree

lemma numer_degree (K : Finset (ℝ × ℝ)) (n : ℝ × ℝ → ℝ) :
    (numer K n).natDegree + 1 ≤ 3 * K.card ∨ K = ∅ := by
  classical
  rcases K.eq_empty_or_nonempty with h | h
  · exact Or.inr h
  left
  have hc : 1 ≤ K.card := h.card_pos
  have : (numer K n).natDegree ≤ 2 + 3 * (K.card - 1) := by
    refine natDegree_sum_le_of_forall_le K _ fun k hk => ?_
    refine (natDegree_mul_le).trans (add_le_add ((natDegree_C_mul_le _ _).trans (quad_degree k)) ?_)
    refine (natDegree_prod_le _ _).trans ?_
    refine (Finset.sum_le_card_nsmul _ _ 3 fun j _ => under_degree j).trans ?_
    rw [Finset.card_erase_of_mem hk, smul_eq_mul, mul_comm]
  omega

/-- **Theorem 4 (b)** of copulas.rst. Let every row be seen in both series, and let there be `K`
different ones. The AMH has at most `(3 K + 2) / 2` tops, unless the log-likelihood is the same at
every parameter. -/
theorem amh_peaks (K : Finset (ℝ × ℝ)) (n : ℝ × ℝ → ℝ)
    (hK : ∀ k ∈ K, k.1 ∈ Ioo (0 : ℝ) 1 ∧ k.2 ∈ Ioo (0 : ℝ) 1)
    (S : Finset ℝ) (hS : ∀ t ∈ S, t ∈ Icc (-1 : ℝ) 1 ∧
      IsLocalMaxOn (seenLik K n) (Icc (-1) 1) t) :
    2 * S.card ≤ 3 * K.card + 2 ∨
      ∀ s ∈ Icc (-1 : ℝ) 1, ∀ t ∈ Icc (-1 : ℝ) 1, seenLik K n s = seenLik K n t := by
  classical
  have slope : ∀ t ∈ Icc (-1 : ℝ) 1, HasDerivAt (seenLik K n)
      ((numer K n).eval t / ∏ k ∈ K, (under k).eval t) t := by
    intro t ht
    refine (HasDerivAt.fun_sum fun k hk =>
      (log_den_slope ht (hK k hk).1 (hK k hk).2).const_mul (n k)).congr_deriv ?_
    rw [numer, eval_finsetSum, Finset.sum_div]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [eval_mul, eval_mul, eval_C, eval_prod, ← Finset.mul_prod_erase K _ hk]
    have h1 := (under_pos ht (hK k hk).1 (hK k hk).2).ne'
    have h2 : ∏ j ∈ K.erase k, (under j).eval t ≠ 0 := Finset.prod_ne_zero_iff.mpr fun j hj =>
      (under_pos ht (hK j (Finset.mem_of_mem_erase hj)).1 (hK j (Finset.mem_of_mem_erase hj)).2).ne'
    field_simp
  rcases eq_or_ne (numer K n) 0 with h0 | h0
  · right
    intro s hs t ht
    refine (convex_Icc (-1 : ℝ) 1).is_const_of_fderivWithin_eq_zero (𝕜 := ℝ)
      (fun x hx => (slope x hx).differentiableAt.differentiableWithinAt) (fun x hx => ?_) hs ht
    have := (slope x hx)
    rw [h0, eval_zero, zero_div] at this
    rw [(this.hasFDerivAt.hasFDerivWithinAt).fderivWithin
      (uniqueDiffOn_Icc (by norm_num : (-1 : ℝ) < 1) x hx)]
    ext; simp
  · left
    have := CopulasPeaks.tops_le (f := seenLik K n) (I := Icc (-1 : ℝ) 1) ordConnected_Icc
      (fun t ht => (slope t ht).continuousAt.continuousWithinAt)
      (fun t ht => slope t (interior_subset ht)) h0
      (fun t ht h => by
        have ht := interior_subset ht
        refine (div_eq_zero_iff.mp h).resolve_right (Finset.prod_ne_zero_iff.mpr fun k hk => ?_)
        exact (under_pos ht (hK k hk).1 (hK k hk).2).ne')
      S {-1, 1} hS (fun t ht h => by
        rw [interior_Icc] at h
        have := (hS t ht).1
        simp only [Finset.mem_insert, Finset.mem_singleton]
        by_contra hn
        push Not at hn
        exact h ⟨lt_of_le_of_ne this.1 (Ne.symm hn.1), lt_of_le_of_ne this.2 hn.2⟩)
    have e : ({-1, 1} : Finset ℝ).card ≤ 2 := Finset.card_le_two
    rcases numer_degree K n with h | h
    · omega
    · exact absurd (by simp [numer, h]) h0

end Surpyval.CopulasAMH

#print axioms Surpyval.CopulasAMH.amh_best
#print axioms Surpyval.CopulasAMH.amh_peaks
