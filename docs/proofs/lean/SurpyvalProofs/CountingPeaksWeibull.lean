import SurpyvalProofs.CountingPeaksUnits

/-!
# The two ends of the count for a Weibull

**Theorem 4 (b) and (c)** of `docs/proofs/counting_peaks.rst` for a Weibull, whose units may have been watched from the start (`weibUnits` of `CountingPeaksUnits.lean`):

* `weib_top`: there is a `b₁`, unless each failure is at the last age at which a unit was watched, or at the end of its own window;
* `weib_none`: (c), no best rate at any shape up to `b₀`, and `weib_none_there`: there is such a `b₀`;
* `weib_low`: where a unit was watched from the start and some failure has no end of its own, or was watched from the start, there is a `b₀` by (b).
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksWeibull

open CountingPeaksWatched CountingPeaksWindows CountingPeaksSteps CountingPeaksEnds CountingPeaksUnits

/-- A size on the logs of the ages, from the age `p` on, which may be 0. -/
lemma haz_bounds {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : (∀ g < log q, ∃ κ > 0, ∀ b, 1 ≤ b → κ * exp (b * g) ≤ hazSize p q b) ∧ ∀ b, 1 ≤ b → hazSize p q b ≤ 1 * exp (b * log q) := by
  have q0 := hp.trans_lt hpq
  constructor
  · intro g hg
    set p' := max p (exp ((g + log q) / 2)) with hp'
    have h1 : 0 < p' := (exp_pos _).trans_le (le_max_right _ _)
    have h2 : p' < q := max_lt hpq (by rw [← exp_log q0, exp_lt_exp, log_exp]; linarith)
    have lt := log_lt_log h1 h2
    obtain ⟨κ, hκ, lo⟩ := (size_bounds lt).1 g hg
    refine ⟨κ, hκ, fun b hb => (lo b hb).trans ?_⟩
    have b0 : 0 < b := by linarith
    rw [ageSize_haz lt b0, exp_log h1, exp_log q0]
    unfold hazSize
    have := rpow_le_rpow hp (le_max_left p (exp ((g + log q) / 2))) b0.le
    exact div_le_div_of_nonneg_right (by linarith) b0.le
  · intro b hb
    have b0 : 0 < b := by linarith
    have e : exp (b * log q) = q ^ b := by rw [mul_comm, rpow_def_of_pos q0]
    rw [e, one_mul]
    unfold hazSize
    rw [div_le_iff₀ b0]
    have := rpow_nonneg hp b
    have := rpow_nonneg q0.le b
    nlinarith

variable {ι : Type*} [Fintype ι] {D : ι → Row} (h : ∀ i, (D i).Through) (hf : ∃ i x, (D i).seen = .failedAt x)
include h hf

lemma weib_M_top {s : ℝ} (hs : ∀ i, log (D i).aliveAt ≤ s) (hj : ∃ j, log (D j).aliveAt = s) : Tendsto (weibUnits D).M atTop (𝓝 s) := by
  have g := weib_good h hf
  obtain ⟨j, hj⟩ := hj
  have : Nonempty ι := ⟨j⟩
  refine mean_to_top (A_sized g) (fun b hb => show (0:ℝ) < b from lt_of_lt_of_le one_pos (mem_Ici.mp hb)) (convex_Ioi 0) isOpen_Ioi (fun g' hg' => ?_) ⟨∑ i, (D i).n, Finset.sum_pos (fun i _ => (h i).1.1) Finset.univ_nonempty, fun b hb => ?_⟩
  · obtain ⟨κ, hκ, lo⟩ := (haz_bounds (h j).1.2.1 (h j).2.1).1 g' (by rw [hj]; exact hg')
    refine ⟨(D j).n * κ, mul_pos (h j).1.1 hκ, fun b hb => ?_⟩
    have a := mul_le_mul_of_nonneg_left (lo b hb) (h j).1.1.le
    have b' : (D j).n * hazSize (D j).l (D j).aliveAt b ≤ ∑ i, (D i).n * hazSize (D i).l (D i).aliveAt b :=
      Finset.single_le_sum (f := fun i => (D i).n * hazSize (D i).l (D i).aliveAt b) (fun i _ => mul_nonneg (h i).1.1.le (hazSize_pos (h i).1.2.1 (h i).2.1 (by linarith)).le) (Finset.mem_univ j)
    rw [mul_assoc]; exact a.trans b'
  · rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (((haz_bounds (h i).1.2.1 (h i).2.1).2 b hb).trans ?_) (h i).1.1.le
    rw [one_mul]; exact exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hs i) (by linarith))

/-- **Theorem 4 (b)** of counting_peaks.rst, the upper end for a Weibull: with `s` the log of the last age at which a unit was watched, there is a `b₁` with the sum below 0, unless each failure is at that age or at the end of its own window. -/
theorem weib_top {s : ℝ} (hs : ∀ i, log (D i).aliveAt ≤ s) (hj : ∃ j, log (D j).aliveAt = s)
    (some' : (∃ i ∈ openOnes D, log (D i).aliveAt ≠ s) ∨ ∃ i ∈ shutOnes D, log (D i).aliveAt ≠ s ∧ (D i).aliveAt ≠ windowEnd (D i)) (B₀ : ℝ) : ∃ b₁, B₀ < b₁ ∧ 0 < b₁ ∧ (weibUnits D).lowSum b₁ < 0 := by
  have pos : ∀ i, 0 < (D i).aliveAt := fun i => (h i).1.2.1.trans_lt (h i).2.1
  have le : ∀ i ∈ shutOnes D, log (D i).aliveAt ≤ log (windowEnd (D i)) := fun i hi => log_le_log (pos i) (shut_end h hi).1
  have mw : ∀ i ∈ shutOnes D, Tendsto (ageMean (D i).l (windowEnd (D i))) atTop (𝓝 (log (windowEnd (D i)))) := fun i hi => by
    have lt := (h i).2.1.trans_le (shut_end h hi).1
    obtain ⟨b1, b2⟩ := haz_bounds (h i).1.2.1 lt
    exact mean_to_top (haz_sized (h i).1.2.1 lt) (fun b hb => mem_Ioi.mpr (lt_of_lt_of_le one_pos (mem_Ici.mp hb))) (convex_Ioi 0) isOpen_Ioi b1 ⟨1, one_pos, b2⟩
  have lim : Tendsto (weibUnits D).lowSum atTop (𝓝 (∑ i ∈ openOnes D, (D i).n * (log (D i).aliveAt - s) + ∑ i ∈ shutOnes D, (D i).n * (log (D i).aliveAt - min s (log (windowEnd (D i)))))) := by
    refine (tendsto_finsetSum _ fun i _ => ((weib_M_top h hf hs hj).const_sub (log (D i).aliveAt)).const_mul (D i).n).add (tendsto_finsetSum _ fun i hi => ?_)
    exact (((weib_M_top h hf hs hj).min (mw i hi)).const_sub (log (D i).aliveAt)).const_mul (D i).n
  have a : ∀ i ∈ openOnes D, (D i).n * (log (D i).aliveAt - s) ≤ 0 := fun i _ => mul_nonpos_of_nonneg_of_nonpos (h i).1.1.le (by linarith [hs i])
  have b : ∀ i ∈ shutOnes D, (D i).n * (log (D i).aliveAt - min s (log (windowEnd (D i)))) ≤ 0 := fun i hi => mul_nonpos_of_nonneg_of_nonpos (h i).1.1.le (by linarith [le_min (hs i) (le i hi)])
  have neg : ∑ i ∈ openOnes D, (D i).n * (log (D i).aliveAt - s) + ∑ i ∈ shutOnes D, (D i).n * (log (D i).aliveAt - min s (log (windowEnd (D i)))) < 0 := by
    rcases some' with ⟨i, hi, ne⟩ | ⟨i, hi, ne, ne'⟩
    · exact add_neg_of_neg_of_nonpos (Finset.sum_neg' a ⟨i, hi, mul_neg_of_pos_of_neg (h i).1.1 (by linarith [lt_of_le_of_ne (hs i) ne])⟩) (Finset.sum_nonpos b)
    · have := log_lt_log (pos i) (lt_of_le_of_ne (shut_end h hi).1 ne')
      exact add_neg_of_nonpos_of_neg (Finset.sum_nonpos a) (Finset.sum_neg' b ⟨i, hi, mul_neg_of_pos_of_neg (h i).1.1 (by linarith [lt_min (lt_of_le_of_ne (hs i) ne) this])⟩)
  obtain ⟨b₁, h1, h2⟩ := ((lim.eventually (gt_mem_nhds neg)).and (eventually_gt_atTop (max B₀ 0))).exists
  exact ⟨b₁, (le_max_left _ _).trans_lt h2, (le_max_right _ _).trans_lt h2, h1⟩

/-- **Theorem 4 (c)** of counting_peaks.rst: no failure without an end of its own, a unit `j` watched from the start, and no failure watched from the start. Under the page's inequality at `b₀` there is no best rate at any shape up to it. -/
theorem weib_none (hO : openOnes D = ∅) {j : ι} (hj : (D j).l = 0) (hU : ∀ i ∈ shutOnes D, 0 < (D i).l) {b₀ : ℝ}
    (ineq : ∑ i ∈ shutOnes D, (D i).n * (b₀ * (log (windowEnd (D i)) - log (D i).l) * exp (b₀ * max (log (windowEnd (D i)) - log (D j).aliveAt) 0)) < 2 * (D j).n) {b : ℝ} (hb : 0 < b) (hbb : b ≤ b₀) :
    ¬∃ θ, IsBestRate (weibUnits D) b θ := by
  have g := weib_good h hf
  rw [best_iff g (show b ∈ (weibUnits D).B from hb)]
  have hO' : (weibUnits D).O = ∅ := hO
  rw [hO', not_or, not_lt]
  refine ⟨Finset.not_nonempty_empty, ?_⟩
  have xj : 0 < (D j).aliveAt := by have := (h j).2.1; rw [hj] at this; exact this
  set Y := log (D j).aliveAt
  -- the hazard of the unit watched from the start
  have low : (D j).n * (exp (b * Y) / b) ≤ (weibUnits D).A b := by
    have e : hazSize (D j).l (D j).aliveAt b = exp (b * Y) / b := by unfold hazSize; rw [hj, zero_rpow hb.ne', sub_zero, mul_comm b Y, rpow_def_of_pos xj]
    rw [← e]
    exact Finset.single_le_sum (f := fun i => (D i).n * hazSize (D i).l (D i).aliveAt b) (fun i _ => mul_nonneg (h i).1.1.le (hazSize_pos (h i).1.2.1 (h i).2.1 hb).le) (Finset.mem_univ j)
  have b0 : 0 < b₀ := hb.trans_le hbb
  have up : ∑ i ∈ shutOnes D, (D i).n * hazSize (D i).l (windowEnd (D i)) b ≤ exp (b * Y) / b * ∑ i ∈ shutOnes D, (D i).n * (b₀ * (log (windowEnd (D i)) - log (D i).l) * exp (b₀ * max (log (windowEnd (D i)) - Y) 0)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have l0 := hU i hi
    have lt := (h i).2.1.trans_le (shut_end h hi).1
    have lg := log_lt_log l0 lt
    have s := (size_bounds lg).2.1 b hb.le
    rw [ageSize_haz lg hb, exp_log l0, exp_log (l0.trans lt)] at s
    have k : exp (b * log (windowEnd (D i))) ≤ exp (b * Y) * exp (b₀ * max (log (windowEnd (D i)) - Y) 0) := by
      rw [← exp_add, exp_le_exp]
      have a1 := mul_le_mul_of_nonneg_left (le_max_left (log (windowEnd (D i)) - Y) 0) hb.le
      have a2 := mul_le_mul_of_nonneg_right hbb (le_max_right (log (windowEnd (D i)) - Y) 0)
      linarith
    have w : 0 ≤ log (windowEnd (D i)) - log (D i).l := by linarith
    calc (D i).n * hazSize (D i).l (windowEnd (D i)) b ≤ (D i).n * ((log (windowEnd (D i)) - log (D i).l) * (exp (b * Y) * exp (b₀ * max (log (windowEnd (D i)) - Y) 0))) :=
          mul_le_mul_of_nonneg_left (s.trans (mul_le_mul_of_nonneg_left k w)) (h i).1.1.le
      _ = exp (b * Y) / b * ((D i).n * (b * (log (windowEnd (D i)) - log (D i).l) * exp (b₀ * max (log (windowEnd (D i)) - Y) 0))) := by field_simp
      _ ≤ _ := by
          have := (h i).1.1.le
          gcongr
  have p : 0 < exp (b * Y) / b := by positivity
  have := mul_lt_mul_of_pos_left ineq p
  change ∑ i ∈ shutOnes D, (D i).n * hazSize (D i).l (windowEnd (D i)) b ≤ 2 * (weibUnits D).A b
  linarith

omit [Fintype ι] h hf in
/-- There is such a `b₀`, as near to 0 as one likes. -/
lemma weib_none_there {U : Finset ι} {n w v : ι → ℝ} {N : ℝ} (hN : 0 < N) {B₀ : ℝ} (hB : 0 < B₀) : ∃ b₀, 0 < b₀ ∧ b₀ < B₀ ∧ ∑ i ∈ U, n i * (b₀ * w i * exp (b₀ * v i)) < 2 * N := by
  have c : Continuous fun b : ℝ => ∑ i ∈ U, n i * (b * w i * exp (b * v i)) := by fun_prop
  have t := c.tendsto 0
  simp only [zero_mul, mul_zero, Finset.sum_const_zero] at t
  obtain ⟨b₀, h1, h2⟩ := (((t.eventually (gt_mem_nhds (show 0 < 2 * N by linarith))).filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsGT hB)).exists
  exact ⟨b₀, h2.1, h2.2, h1⟩

omit [Fintype ι] h hf in
/-- A unit watched from the start, next to the shape 0. -/
lemma start_near {x : ℝ} (hx : 0 < x) : Tendsto (fun b => b * hazSize 0 x b) (𝓝[>] 0) (𝓝 1) ∧ Tendsto (fun b => b ^ 2 * (hazSize 0 x b * ageMean 0 x b)) (𝓝[>] 0) (𝓝 (-1)) ∧
    ∀ b, 0 < b → ageMean 0 x b = log x - 1 / b := by
  have pw : Tendsto (fun b : ℝ => x ^ b) (𝓝[>] 0) (𝓝 1) := by
    have := (continuous_const_rpow hx.ne').tendsto (0:ℝ)
    rw [rpow_zero] at this; exact this.mono_left nhdsWithin_le_nhds
  have mean : ∀ b, 0 < b → ageMean 0 x b = log x - 1 / b := fun b hb => by
    have := (rpow_pos_of_pos hx b).ne'
    unfold ageMean; rw [zero_rpow hb.ne']; field_simp; ring
  refine ⟨pw.congr' ?_, ?_, mean⟩
  · filter_upwards [self_mem_nhdsWithin] with b hb
    have hb : 0 < b := hb
    unfold hazSize; rw [zero_rpow hb.ne']; field_simp; ring
  · have t : Tendsto (fun b : ℝ => x ^ b * (b * log x - 1)) (𝓝[>] 0) (𝓝 (1 * (0 * log x - 1))) :=
      pw.mul (((tendsto_id.mono_left nhdsWithin_le_nhds).mul_const _).sub_const 1)
    rw [show (1:ℝ) * (0 * log x - 1) = -1 by ring] at t
    refine t.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb
    have hb : 0 < b := hb
    rw [mean b hb]; unfold hazSize; rw [zero_rpow hb.ne']; field_simp; ring

omit [Fintype ι] h hf in
/-- And one that entered late. -/
lemma late_near {l x : ℝ} (hl : 0 < l) (hx : l < x) : Tendsto (fun b => b * hazSize l x b) (𝓝[>] 0) (𝓝 0) ∧ Tendsto (fun b => b ^ 2 * (hazSize l x b * ageMean l x b)) (𝓝[>] 0) (𝓝 0) := by
  have lt := log_lt_log hl hx
  have cs : Tendsto (ageSize (log l) (log x)) (𝓝[>] 0) (𝓝 (ageSize (log l) (log x) 0)) := (hasDeriv_ageSize lt 0).continuousAt.tendsto.mono_left nhdsWithin_le_nhds
  have cm : Tendsto (ageTilt (log l) (log x)) (𝓝[>] 0) (𝓝 (ageTilt (log l) (log x) 0)) := (hasDeriv_ageTilt lt 0).continuousAt.tendsto.mono_left nhdsWithin_le_nhds
  have id' : Tendsto (fun b : ℝ => b) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  constructor
  · have := id'.mul cs
    rw [zero_mul] at this
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb
    rw [ageSize_haz lt hb, exp_log hl, exp_log (hl.trans hx)]
  · have := (id'.pow 2).mul (cs.mul cm)
    rw [show (0:ℝ) ^ 2 * (ageSize (log l) (log x) 0 * ageTilt (log l) (log x) 0) = 0 by ring] at this
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb
    rw [ageSize_haz lt hb, ageTilt_haz lt hb, exp_log hl, exp_log (hl.trans hx)]

/-- The mean of the ages watched runs off as the shape goes to 0, if some unit was watched from the start. -/
lemma weib_M_low (hj : ∃ j, (D j).l = 0) : Tendsto (weibUnits D).M (𝓝[>] 0) atBot := by
  classical
  have g := weib_good h hf
  set N := ∑ i, if (D i).l = 0 then (D i).n else 0 with hN
  have N0 : 0 < N := by
    obtain ⟨j, hj⟩ := hj
    refine Finset.sum_pos' (fun i _ => by split_ifs; exacts [(h i).1.1.le, le_rfl]) ⟨j, Finset.mem_univ j, by rw [ite_eq_left hj]; exact (h j).1.1⟩
  have a : Tendsto (fun b => ∑ i, (D i).n * (b * hazSize (D i).l (D i).aliveAt b)) (𝓝[>] 0) (𝓝 N) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    by_cases hl : (D i).l = 0
    · rw [ite_eq_left hl, hl]
      have := (start_near (by have := (h i).2.1; rwa [hl] at this)).1.const_mul (D i).n
      rwa [mul_one] at this
    · rw [ite_eq_right hl]
      have := (late_near (lt_of_le_of_ne (h i).1.2.1 (Ne.symm hl)) (h i).2.1).1.const_mul (D i).n
      rwa [mul_zero] at this
  have m : Tendsto (fun b => ∑ i, (D i).n * (b ^ 2 * (hazSize (D i).l (D i).aliveAt b * ageMean (D i).l (D i).aliveAt b))) (𝓝[>] 0) (𝓝 (-N)) := by
    rw [hN, ← Finset.sum_neg_distrib]
    refine tendsto_finsetSum _ fun i _ => ?_
    by_cases hl : (D i).l = 0
    · rw [ite_eq_left hl, hl]
      have := (start_near (by have := (h i).2.1; rwa [hl] at this)).2.1.const_mul (D i).n
      rwa [mul_neg_one] at this
    · rw [ite_eq_right hl, neg_zero]
      have := (late_near (lt_of_le_of_ne (h i).1.2.1 (Ne.symm hl)) (h i).2.1).2.const_mul (D i).n
      rwa [mul_zero] at this
  have q := m.div a N0.ne'
  rw [neg_div, div_self N0.ne'] at q
  refine (Tendsto.neg_mul_atTop (by norm_num) q tendsto_inv_nhdsGT_zero).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with b hb
  have hb : 0 < b := hb
  have p := (A_pos g (show b ∈ (weibUnits D).B from hb)).ne'
  have e1 : ∑ i, (D i).n * (b * hazSize (D i).l (D i).aliveAt b) = b * (weibUnits D).A b := by unfold Watched.A; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by simp only [weibUnits]; ring
  have e2 : ∑ i, (D i).n * (b ^ 2 * (hazSize (D i).l (D i).aliveAt b * ageMean (D i).l (D i).aliveAt b)) = b ^ 2 * ((weibUnits D).M b * (weibUnits D).A b) := by
    unfold Watched.M; rw [div_mul_cancel₀ _ p, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by simp only [weibUnits]; ring
  simp only [Pi.div_apply]
  rw [e1, e2]; field_simp

/-- For a Weibull with a unit watched from the start there is a `b₀` by (b), if some failure has no end of its own or was watched from the start itself. -/
theorem weib_low (hj : ∃ j, (D j).l = 0) (hc : (openOnes D).Nonempty ∨ ∃ i ∈ shutOnes D, (D i).l = 0) {B₀ : ℝ} (hB : 0 < B₀) : ∃ b₀, 0 < b₀ ∧ b₀ < B₀ ∧ 0 < (weibUnits D).highSum b₀ := by
  classical
  have Ml := weib_M_low h hf hj
  have pos : ∀ i, 0 < (D i).aliveAt := fun i => (h i).1.2.1.trans_lt (h i).2.1
  set lw := fun i => log (windowEnd (D i))
  -- what each term is at least, for small shapes
  have term : ∀ᶠ b in 𝓝[>] 0, (∀ i ∈ openOnes D, 0 ≤ (D i).n * (log (D i).aliveAt - (weibUnits D).M b)) ∧
      ∀ i ∈ shutOnes D, (D i).n * (log (D i).aliveAt - lw i) ≤ (D i).n * (log (D i).aliveAt - max ((weibUnits D).M b) (ageMean (D i).l (windowEnd (D i)) b)) := by
    refine Filter.Eventually.and ?_ ?_
    · refine (Finset.eventually_all _).mpr fun i _ => ?_
      filter_upwards [Ml.eventually (eventually_le_atBot (log (D i).aliveAt))] with b hb
      exact mul_nonneg (h i).1.1.le (by linarith)
    · refine (Finset.eventually_all _).mpr fun i hi => ?_
      filter_upwards [Ml.eventually (eventually_le_atBot (lw i)), self_mem_nhdsWithin] with b hb hb0
      have := (ageMean_in (b := b) hb0 (h i).1.2.1 ((h i).2.1.trans_le (shut_end h hi).1)).1
      exact mul_le_mul_of_nonneg_left (by linarith [max_le hb this]) (h i).1.1.le
  have goes : Tendsto (weibUnits D).highSum (𝓝[>] 0) atTop := by
    rcases hc with hO | ⟨i₀, hi₀, hl⟩
    · have o : Tendsto (fun b => ∑ i ∈ openOnes D, (D i).n * (log (D i).aliveAt - (weibUnits D).M b)) (𝓝[>] 0) atTop := by
        have n0 : 0 < ∑ i ∈ openOnes D, (D i).n := Finset.sum_pos (fun i _ => (h i).1.1) hO
        have t : Tendsto (fun b => ∑ i ∈ openOnes D, (D i).n * log (D i).aliveAt + (∑ i ∈ openOnes D, (D i).n) * -(weibUnits D).M b) (𝓝[>] 0) atTop :=
          tendsto_atTop_add_const_left _ _ ((tendsto_neg_atBot_atTop.comp Ml).const_mul_atTop n0)
        refine t.congr fun b => ?_
        rw [Finset.sum_mul, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
      refine tendsto_atTop_add_right_of_le' _ (∑ i ∈ shutOnes D, (D i).n * (log (D i).aliveAt - lw i)) o ?_
      filter_upwards [term] with b hb using Finset.sum_le_sum hb.2
    · have x0 : 0 < windowEnd (D i₀) := (pos i₀).trans_le (shut_end h hi₀).1
      have u : Tendsto (fun b => (D i₀).n * (log (D i₀).aliveAt - max ((weibUnits D).M b) (ageMean (D i₀).l (windowEnd (D i₀)) b))) (𝓝[>] 0) atTop := by
        have m1 : Tendsto (ageMean (D i₀).l (windowEnd (D i₀))) (𝓝[>] 0) atBot := by
          rw [hl]
          have t : Tendsto (fun b : ℝ => lw i₀ + -b⁻¹) (𝓝[>] 0) atBot := tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp tendsto_inv_nhdsGT_zero)
          refine t.congr' ?_
          filter_upwards [self_mem_nhdsWithin] with b hb
          rw [(start_near x0).2.2 b hb]; simp only [lw]; ring
        have m2 : Tendsto (fun b => max ((weibUnits D).M b) (ageMean (D i₀).l (windowEnd (D i₀)) b)) (𝓝[>] 0) atBot := by
          refine tendsto_atBot.2 fun K => ?_
          filter_upwards [tendsto_atBot.1 Ml K, tendsto_atBot.1 m1 K] with b h1 h2 using max_le h1 h2
        exact (tendsto_atTop_add_const_left _ _ (tendsto_neg_atBot_atTop.comp m2)).const_mul_atTop (h i₀).1.1
      refine tendsto_atTop_mono' _ ?_ (tendsto_atTop_add_const_right _ (∑ i ∈ (shutOnes D).erase i₀, (D i).n * (log (D i).aliveAt - lw i)) u)
      filter_upwards [term] with b hb
      have k1 : 0 ≤ ∑ i ∈ openOnes D, (D i).n * (log (D i).aliveAt - (weibUnits D).M b) := Finset.sum_nonneg hb.1
      have k2 := Finset.add_sum_erase (shutOnes D) (fun i => (D i).n * (log (D i).aliveAt - max ((weibUnits D).M b) (ageMean (D i).l (windowEnd (D i)) b))) hi₀
      have k3 : ∑ i ∈ (shutOnes D).erase i₀, (D i).n * (log (D i).aliveAt - lw i) ≤ ∑ i ∈ (shutOnes D).erase i₀, (D i).n * (log (D i).aliveAt - max ((weibUnits D).M b) (ageMean (D i).l (windowEnd (D i)) b)) :=
        Finset.sum_le_sum fun i hi => hb.2 i (Finset.mem_of_mem_erase hi)
      change _ ≤ ∑ i ∈ openOnes D, (D i).n * (log (D i).aliveAt - (weibUnits D).M b) + ∑ i ∈ shutOnes D, (D i).n * (log (D i).aliveAt - max ((weibUnits D).M b) (ageMean (D i).l (windowEnd (D i)) b))
      rw [← k2]; linarith
  obtain ⟨b₀, h1, h2⟩ := ((goes.eventually (eventually_gt_atTop 0)).and (Ioo_mem_nhdsGT hB)).exists
  exact ⟨b₀, h2.1, h2.2, h1⟩

end Surpyval.CountingPeaksWeibull

#print axioms Surpyval.CountingPeaksWeibull.weib_top
#print axioms Surpyval.CountingPeaksWeibull.weib_none
#print axioms Surpyval.CountingPeaksWeibull.weib_low
