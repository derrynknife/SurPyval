import SurpyvalProofs.GrowthInflectionLimits

/-!
# A change at a time: `ChangePoint` of `GoelOkumoto` and `CoxLewis`

`docs/proofs/growth.rst`, "A change at a time": the model, Theorems 13 and 14.

One system is watched from `s` to `T`, with failures at known times (`OneSystem`, with a weight each). Up to `τ` the clock is the time, and after it runs at the pace `k`; the rate is a multiple of `e^(-b clock)` times the pace. With `b > 0` that is `GoelOkumoto`, and with any real `b` `CoxLewis`, whose `β` is `-b`. The page's `c` is `b k`.

A failure at `τ` counts before the change (`paced`); as a limit, with the change just before a failure, it counts after it (`pacedL`). `changeP` is `P` with any choice `E` of the failures that count before.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthChangeModel

open GrowthRates GrowthInflectionModel GrowthInflectionLimits

/-- One system, watched from `s` to `T`, its failures at `x i`, `m i` of them at each. -/
structure OneSystem (ι : Type*) where
  s : ℝ
  T : ℝ
  x : ι → ℝ
  m : ι → ℝ

variable {ι : Type*} [Fintype ι] {D : OneSystem ι}

structure OneSystem.Legal (D : OneSystem ι) : Prop where
  s_nonneg : 0 ≤ D.s
  x_in : ∀ i, D.s ≤ D.x i ∧ D.x i ≤ D.T
  long : D.s < D.T
  m_pos : ∀ i, 0 < D.m i
  some : Nonempty ι

/-- The same as data of the first part of the page. -/
def OneSystem.hist (D : OneSystem ι) : History ι Empty Unit where
  x := D.x
  w := D.m
  l := Empty.elim
  r := Empty.elim
  n := Empty.elim
  a := fun _ => D.s
  e := fun _ => D.T

lemma hist_legal (h : D.Legal) : D.hist.Legal where
  w_pos := h.m_pos
  n_pos := fun k => k.elim
  l_nonneg := fun k => k.elim
  l_lt := fun k => k.elim
  a_nonneg := fun _ => h.s_nonneg
  a_lt := fun _ => h.long
  x_in := fun i => ⟨(), h.x_in i⟩
  k_in := fun k => k.elim
  some_event := ⟨Sum.inl h.some.some⟩

/-- How many failures there are, in all, and in a part of them. -/
noncomputable def OneSystem.N (D : OneSystem ι) : ℝ := ∑ i, D.m i
noncomputable def OneSystem.many (D : OneSystem ι) (E : Finset ι) : ℝ := ∑ i ∈ E, D.m i

lemma hist_N : D.hist.N = D.N := by unfold History.N OneSystem.N; simp [OneSystem.hist]

lemma N_pos (h : D.Legal) : 0 < D.N := by have := h.some; exact Finset.sum_pos (fun i _ => h.m_pos i) Finset.univ_nonempty

/-! ## The rate -/

/-- The clock. -/
noncomputable def clock (k τ t : ℝ) : ℝ := if t ≤ τ then t else τ + k * (t - τ)

/-- The rate, to a scale: a failure at `τ` is before the change. -/
noncomputable def paced (b k τ t : ℝ) : ℝ := if t ≤ τ then exp (-(b * t)) else k * exp (-(b * (τ + k * (t - τ))))
/-- The rate with the change just before `τ`. -/
noncomputable def pacedL (b k τ t : ℝ) : ℝ := if t < τ then exp (-(b * t)) else k * exp (-(b * (τ + k * (t - τ))))

/-- The clock's time from `s` to `T`. -/
noncomputable def len (D : OneSystem ι) (k τ : ℝ) : ℝ := τ - D.s + k * (D.T - τ)

lemma len_pos {k τ : ℝ} (hk : 0 < k) (h1 : D.s ≤ τ) (h2 : τ ≤ D.T) (h : D.s < D.T) : 0 < len D k τ := by
  unfold len
  rcases h1.eq_or_lt with e | e
  · rw [← e, sub_self, zero_add]; exact mul_pos hk (sub_pos.2 h)
  · exact add_pos_of_pos_of_nonneg (sub_pos.2 e) (mul_nonneg hk.le (sub_nonneg.2 h2))

lemma paced_int {b k τ : ℝ} (h1 : D.s ≤ τ) (h2 : τ ≤ D.T) :
    (∫ t in D.s..D.T, paced b k τ t) = exp (-(b * D.s)) * ee (-b) (len D k τ) ∧ (∫ t in D.s..D.T, pacedL b k τ t) = exp (-(b * D.s)) * ee (-b) (len D k τ) := by
  have c1 : Continuous fun t => exp (-(b * t)) := by fun_prop
  have c2 : Continuous fun t => k * exp (-(b * (τ + k * (t - τ)))) := by fun_prop
  have i1 : ∫ t in D.s..τ, exp (-(b * t)) = exp (-(b * D.s)) * ee (-b) (τ - D.s) := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => exp (-(b * D.s)) * ee (-b) (t - D.s)) (fun t _ => ?_) (c1.intervalIntegrable _ _)]
    · have : ee (-b) (D.s - D.s) = 0 := by simp [ee]
      rw [this, mul_zero, sub_zero]
    · have d : HasDerivAt (fun t => ee (-b) (t - D.s)) (exp (-b * (t - D.s))) t := by simpa using (ee_slope (-b) (t - D.s)).comp_sub_const t D.s
      refine (d.const_mul _).congr_deriv ?_
      rw [← exp_add]; ring_nf
  have i2 : ∫ t in τ..D.T, k * exp (-(b * (τ + k * (t - τ)))) = exp (-(b * D.s)) * ee (-b) (len D k τ) - exp (-(b * D.s)) * ee (-b) (τ - D.s) := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => exp (-(b * D.s)) * ee (-b) (τ - D.s + k * (t - τ))) (fun t _ => ?_) (c2.intervalIntegrable _ _)]
    · unfold len; simp
    · have d0 : HasDerivAt (fun t => τ - D.s + k * (t - τ)) k t := by simpa using (((hasDerivAt_id t).sub_const τ).const_mul k).const_add (τ - D.s)
      have d := (ee_slope (-b) (τ - D.s + k * (t - τ))).comp t d0
      refine (d.const_mul _).congr_deriv ?_
      rw [mul_left_comm, ← mul_assoc, ← exp_add, mul_comm]; ring_nf
  have a1 : ∀ f : ℝ → ℝ, (∀ t, t < τ → f t = exp (-(b * t))) → (∀ t, τ < t → f t = k * exp (-(b * (τ + k * (t - τ))))) → ∫ t in D.s..D.T, f t = exp (-(b * D.s)) * ee (-b) (len D k τ) := fun f f1 f2 => by
    have e1 : ∀ᵐ t, t ∈ uIoc D.s τ → f t = exp (-(b * t)) := by
      filter_upwards [measure_eq_zero_iff_ae_notMem.1 (volume_singleton (a := τ))] with t ht hm
      rw [uIoc_of_le h1] at hm; exact f1 t (lt_of_le_of_ne hm.2 ht)
    have e2 : ∀ᵐ t, t ∈ uIoc τ D.T → f t = k * exp (-(b * (τ + k * (t - τ)))) := Eventually.of_forall fun t hm => by
      rw [uIoc_of_le h2] at hm; exact f2 t hm.1
    have j1 : IntervalIntegrable f volume D.s τ := (c1.intervalIntegrable _ _).congr_ae ((ae_restrict_iff' measurableSet_uIoc).2 (e1.mono fun t ht hm => (ht hm).symm))
    have j2 : IntervalIntegrable f volume τ D.T := (c2.intervalIntegrable _ _).congr_ae ((ae_restrict_iff' measurableSet_uIoc).2 (e2.mono fun t ht hm => (ht hm).symm))
    rw [← intervalIntegral.integral_add_adjacent_intervals j1 j2, intervalIntegral.integral_congr_ae e1, intervalIntegral.integral_congr_ae e2, i1, i2]; ring
  exact ⟨a1 _ (fun t ht => ite_eq_left ht.le) fun t ht => ite_eq_right (not_le.2 ht), a1 _ (fun t ht => ite_eq_left ht) fun t ht => ite_eq_right (not_lt.2 ht.le)⟩

/-! ## `P` -/

open Classical in
/-- The page's `A_1` and `A_2`, with the failures of `E` before the change. -/
noncomputable def A1 (D : OneSystem ι) (E : Finset ι) (τ : ℝ) : ℝ := ∑ i ∈ E, D.m i * (D.x i - D.s) + D.many Eᶜ * (τ - D.s)
open Classical in
noncomputable def A2 (D : OneSystem ι) (E : Finset ι) (τ : ℝ) : ℝ := ∑ i ∈ Eᶜ, D.m i * (D.x i - τ)

open Classical in
/-- `P` with the failures of `E` before the change. -/
noncomputable def changeP (D : OneSystem ι) (E : Finset ι) (b k τ : ℝ) : ℝ := D.many Eᶜ * log k - b * A1 D E τ - b * k * A2 D E τ - D.N * log (ee (-b) (len D k τ))

open Classical in
lemma many_add (E : Finset ι) : D.many E + D.many Eᶜ = D.N := Finset.sum_add_sum_compl E D.m

open Classical in
/-- The page's `P`, for `b > 0` and `c = b k`. -/
theorem change_page_form (E : Finset ι) {b k τ : ℝ} (hb : 0 < b) (hk : 0 < k) (hl : 0 < len D k τ) :
    changeP D E b k τ = D.many E * log b + D.many Eᶜ * log (b * k) - b * A1 D E τ - b * k * A2 D E τ - D.N * log (1 - exp (-(b * (τ - D.s) + b * k * (D.T - τ)))) := by
  have m := ee_mul (-b) (len D k τ)
  have p := ee_pos (-b) hl
  have e : 1 - exp (-(b * (τ - D.s) + b * k * (D.T - τ))) = b * ee (-b) (len D k τ) := by
    have : -b * len D k τ = -(b * (τ - D.s) + b * k * (D.T - τ)) := by unfold len; ring
    rw [this] at m; linarith
  rw [e, log_mul hb.ne' p.ne', log_mul hb.ne' hk.ne', ← many_add E]; unfold changeP; rw [← many_add E]; ring

open Classical in
lemma split_profile (h : D.Legal) {b k τ : ℝ} (hk : 0 < k) (h1 : D.s ≤ τ) (h2 : τ ≤ D.T) {E : Finset ι} {f : ℝ → ℝ} (f1 : ∀ i ∈ E, f (D.x i) = exp (-(b * D.x i))) (f2 : ∀ i ∉ E, f (D.x i) = k * exp (-(b * (τ + k * (D.x i - τ)))))
    (I : ∫ t in D.s..D.T, f t = exp (-(b * D.s)) * ee (-b) (len D k τ)) : D.hist.Finite f ∧ profile D.hist f = changeP D E b k τ := by
  have L := len_pos hk h1 h2 h.long
  have p := ee_pos (-b) L
  have G : D.hist.G f = exp (-(b * D.s)) * ee (-b) (len D k τ) := by unfold History.G; simp only [OneSystem.hist, Finset.univ_unique, Finset.sum_singleton]; exact I
  have fp : ∀ i, 0 < f (D.x i) := fun i => by
    by_cases hi : i ∈ E
    · rw [f1 i hi]; exact exp_pos _
    · rw [f2 i hi]; exact mul_pos hk (exp_pos _)
  refine ⟨⟨fp, fun k => k.elim, by rw [G]; exact mul_pos (exp_pos _) p⟩, ?_⟩
  have S : ∑ i, D.m i * log (f (D.x i)) = ∑ i ∈ E, D.m i * -(b * D.x i) + ∑ i ∈ Eᶜ, D.m i * (log k - b * (τ + k * (D.x i - τ))) := by
    rw [← Finset.sum_add_sum_compl E]
    congr 1
    · exact Finset.sum_congr rfl fun i hi => by rw [f1 i hi, log_exp]
    · exact Finset.sum_congr rfl fun i hi => by rw [f2 i (Finset.mem_compl.1 hi), log_mul hk.ne' (exp_pos _).ne', log_exp]; ring
  have P : profile D.hist f = ∑ i, D.m i * log (f (D.x i)) - D.N * (-(b * D.s) + log (ee (-b) (len D k τ))) := by
    unfold profile; rw [hist_N, G, log_mul (exp_pos _).ne' p.ne', log_exp]; simp [OneSystem.hist]
  rw [P, S]; unfold changeP A1 A2
  rw [← many_add E]; unfold OneSystem.many
  have e1 : ∑ i ∈ E, D.m i * -(b * D.x i) = -(b * ∑ i ∈ E, D.m i * (D.x i - D.s)) - b * D.s * ∑ i ∈ E, D.m i := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  have e2 : ∑ i ∈ Eᶜ, D.m i * (log k - b * (τ + k * (D.x i - τ))) = (∑ i ∈ Eᶜ, D.m i) * (log k - b * τ) - b * k * ∑ i ∈ Eᶜ, D.m i * (D.x i - τ) := by
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e1, e2]; ring

/-- The failures up to `τ`, and those before it. -/
noncomputable def upTo (D : OneSystem ι) (τ : ℝ) : Finset ι := Finset.univ.filter fun i => D.x i ≤ τ
noncomputable def before (D : OneSystem ι) (τ : ℝ) : Finset ι := Finset.univ.filter fun i => D.x i < τ

/-- `P` of the model with a change at `τ`, and just before it. -/
theorem change_profile (h : D.Legal) {b k τ : ℝ} (hk : 0 < k) (h1 : D.s ≤ τ) (h2 : τ ≤ D.T) :
    (D.hist.Finite (paced b k τ) ∧ profile D.hist (paced b k τ) = changeP D (upTo D τ) b k τ) ∧ (D.hist.Finite (pacedL b k τ) ∧ profile D.hist (pacedL b k τ) = changeP D (before D τ) b k τ) := by
  obtain ⟨i1, i2⟩ := paced_int (D := D) (b := b) (k := k) h1 h2
  exact ⟨split_profile h hk h1 h2 (fun i hi => ite_eq_left (Finset.mem_filter.1 hi).2) (fun i hi => ite_eq_right fun l => hi (Finset.mem_filter.2 ⟨Finset.mem_univ i, l⟩)) i1,
    split_profile h hk h1 h2 (fun i hi => ite_eq_left (Finset.mem_filter.1 hi).2) (fun i hi => ite_eq_right fun l => hi (Finset.mem_filter.2 ⟨Finset.mem_univ i, l⟩)) i2⟩

/-! ## Theorem 13 -/

/-- The log of an integral of `e^(-b y)` is concave in its end. -/
lemma log_ee_concave (b : ℝ) : ConcaveOn ℝ (Ioi 0) fun w => log (ee b w) := by
  have d : ∀ w ∈ Ioi (0:ℝ), HasDerivAt (fun w => log (ee b w)) (exp (b * w) / ee b w) w := fun w hw => (ee_slope b w).log (ee_pos b hw).ne'
  have form : ∀ w ∈ Ioi (0:ℝ), exp (b * w) / ee b w = (ee (-b) w)⁻¹ := fun w hw => by
    rw [ee_neg, mul_inv, ← exp_neg, neg_neg, div_eq_mul_inv]
  refine AntitoneOn.concaveOn_of_deriv (convex_Ioi 0) (fun w hw => (d w hw).continuousAt.continuousWithinAt) (fun w hw => (d w (interior_subset hw)).differentiableAt.differentiableWithinAt) ?_
  rw [interior_Ioi]
  intro x hx y hy hxy
  rw [(d x hx).deriv, (d y hy).deriv, form x hx, form y hy]
  refine inv_anti₀ (ee_pos _ hx) ?_
  have c : Continuous fun z => exp (-b * z) := by fun_prop
  unfold ee
  exact intervalIntegral.integral_mono_interval le_rfl (le_of_lt hx) hxy (Eventually.of_forall fun z => (exp_pos _).le) (c.intervalIntegrable _ _)

open Classical in
/-- **Theorem 13** of growth.rst: with the same failures before the change `P` is convex in its time, for a rate that falls, rises or is constant. -/
theorem growth_change_convex (h : D.Legal) (E : Finset ι) (b : ℝ) {k : ℝ} (hk : 0 < k) : ConvexOn ℝ (Icc D.s D.T) fun τ => changeP D E b k τ := by
  refine ⟨convex_Icc _ _, fun x hx y hy p q hp hq hpq => ?_⟩
  simp only [smul_eq_mul]
  have Lx := len_pos (D := D) hk hx.1 hx.2 h.long
  have Ly := len_pos (D := D) hk hy.1 hy.2 h.long
  have c := (log_ee_concave (-b)).2 (show len D k x ∈ Ioi (0:ℝ) from Lx) (show len D k y ∈ Ioi (0:ℝ) from Ly) hp hq hpq
  simp only [smul_eq_mul] at c
  have q1 : q = 1 - p := by linarith
  have eL : p * len D k x + q * len D k y = len D k (p * x + q * y) := by unfold len; rw [q1]; ring
  rw [eL] at c
  have e1 : A1 D E (p * x + q * y) = p * A1 D E x + q * A1 D E y := by unfold A1; rw [q1]; ring
  have e2 : A2 D E (p * x + q * y) = p * A2 D E x + q * A2 D E y := by
    unfold A2; rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [q1]; ring
  have := mul_le_mul_of_nonneg_left c (N_pos h).le
  unfold changeP; rw [e1, e2]
  have q2 : D.many Eᶜ * log k = p * (D.many Eᶜ * log k) + q * (D.many Eᶜ * log k) := by rw [← add_mul, hpq, one_mul]
  linarith

open Classical in
lemma changeP_cont (E : Finset ι) (b : ℝ) {k z : ℝ} (L : 0 < len D k z) : ContinuousAt (fun τ => changeP D E b k τ) z := by
  have a1 : Continuous (A1 D E) := by unfold A1; fun_prop
  have a2 : Continuous (A2 D E) := by unfold A2; fun_prop
  have a : ContinuousAt (fun τ => len D k τ) z := by unfold len; fun_prop
  have cl : ContinuousAt (fun τ => log (ee (-b) (len D k τ))) z :=
    (ContinuousAt.comp (f := fun τ => len D k τ) (g := ee (-b)) (x := z) (ee_slope (-b) _).continuousAt a).log (ee_pos _ L).ne'
  unfold changeP
  exact (((continuousAt_const).sub (a1.continuousAt.const_mul b)).sub (a2.continuousAt.const_mul (b * k))).sub (cl.const_mul D.N)

/-- **Theorem 13** of growth.rst: no failure is between `y` and `z`; then over all changes from `y` on and before `z` the likelihood is no higher than with the change at `y`, or, as a limit, just before `z`. -/
theorem growth_change_ends (h : D.Legal) {y z τ b k : ℝ} (hk : 0 < k) (hy : D.s ≤ y) (hz : z ≤ D.T) (no : ∀ i, ¬(y < D.x i ∧ D.x i < z)) (h1 : y ≤ τ) (h2 : τ < z) :
    profile D.hist (paced b k τ) ≤ max (profile D.hist (paced b k y)) (profile D.hist (pacedL b k z)) ∧ Tendsto (fun τ => profile D.hist (paced b k τ)) (𝓝[<] z) (𝓝 (profile D.hist (pacedL b k z))) := by
  have yz := h1.trans_lt h2
  have same : ∀ t, y ≤ t → t < z → upTo D t = upTo D y := fun t a b => by
    ext i; simp only [upTo, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun l => not_lt.1 fun m => no i ⟨m, l.trans_lt b⟩, fun l => l.trans a⟩
  have same' : before D z = upTo D y := by
    ext i; simp only [upTo, before, Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun l => not_lt.1 fun m => no i ⟨m, l⟩, fun l => l.trans_lt yz⟩
  have val : ∀ t, y ≤ t → t < z → profile D.hist (paced b k t) = changeP D (upTo D y) b k t := fun t a c => by rw [(change_profile h hk (hy.trans a) (c.le.trans hz)).1.2, same t a c]
  have valz : profile D.hist (pacedL b k z) = changeP D (upTo D y) b k z := by rw [(change_profile h hk (hy.trans yz.le) hz).2.2, same']
  constructor
  · rw [val τ h1 h2, val y le_rfl yz, valz]
    exact ((growth_change_convex h (upTo D y) b hk).subset (Icc_subset_Icc hy hz) (convex_Icc _ _)).le_max_of_mem_Icc (left_mem_Icc.2 yz.le) (right_mem_Icc.2 yz.le) ⟨h1, h2.le⟩
  · rw [valz]
    have c := changeP_cont (upTo D y) b (len_pos (D := D) hk (hy.trans yz.le) hz h.long)
    refine (c.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_
    filter_upwards [Ico_mem_nhdsLT yz] with t ht using (val t ht.1 ht.2).symm

end Surpyval.GrowthChangeModel

#print axioms Surpyval.GrowthChangeModel.change_page_form
#print axioms Surpyval.GrowthChangeModel.change_profile
#print axioms Surpyval.GrowthChangeModel.growth_change_convex
#print axioms Surpyval.GrowthChangeModel.growth_change_ends
