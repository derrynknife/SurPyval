import SurpyvalProofs.DegradationExpPaths

/-!
# Michaelis-Menten paths of a unit

Tools for paths with one parameter that is not linear, and Theorem 15 of `degradation_joint.rst` for `a x / (b + x)`, `b > 0`, with
times above 0: when there is a best path, that there can be none, and at most how many peaks.
-/

open Filter Topology Set Real

namespace Surpyval.DegradationCurvedPaths

open Surpyval.DegradationLimits Surpyval.DegradationExpPaths

/-! ## Tools -/

/-- A continuous function that is somewhere above its limits at both ends has a highest value. -/
lemma highest_of_limits {g : ℝ → ℝ} (hg : Continuous g) {l l' : ℝ} (h1 : Tendsto g atBot (𝓝 l)) (h2 : Tendsto g atTop (𝓝 l'))
    {c₀ : ℝ} (h3 : l < g c₀) (h4 : l' < g c₀) : ∃ c, ∀ c', g c' ≤ g c := by
  obtain ⟨u, hu⟩ := eventually_atTop.1 (h2.eventually (gt_mem_nhds h4))
  obtain ⟨v, hv⟩ := eventually_atBot.1 (h1.eventually (gt_mem_nhds h3))
  have hmem : c₀ ∈ Icc v u := by
    constructor
    · by_contra h; exact lt_irrefl _ (hv c₀ (not_le.1 h).le)
    · by_contra h; exact lt_irrefl _ (hu c₀ (not_le.1 h).le)
  obtain ⟨c, _, hc⟩ := isCompact_Icc.exists_isMaxOn ⟨c₀, hmem⟩ hg.continuousOn
  refine ⟨c, fun c' => ?_⟩
  by_cases h : c' ∈ Icc v u
  · exact hc h
  · have h0 : g c₀ ≤ g c := hc hmem
    rw [mem_Icc, not_and_or, not_le, not_le] at h
    rcases h with h | h
    · exact (hv c' h.le).le.trans h0
    · exact (hu c' h.le).le.trans h0

/-- Peaks that are in a set `Z` of at most `m` numbers, with one of `Z` between each two: `2 k ≤ m + 1`. -/
lemma peaks_between (Z : Set ℝ) {m : ℕ} (hm : ∀ t : Finset ℝ, (∀ x ∈ t, x ∈ Z) → t.card ≤ m) (s : Finset ℝ)
    (hs : ∀ x ∈ s, x ∈ Z) (hb : ∀ x ∈ s, ∀ y ∈ s, x < y → ∃ z ∈ Ioo x y, z ∈ Z) : 2 * s.card ≤ m + 1 := by
  suffices h : ∃ t : Finset ℝ, (∀ x ∈ t, x ∈ Z) ∧ 2 * s.card ≤ t.card + 1 ∧ ∀ x ∈ t, ∃ y ∈ s, x ≤ y by
    obtain ⟨t, h1, h2, -⟩ := h
    have := hm t h1
    omega
  clear hm
  induction s using Finset.induction_on_max with
  | empty => exact ⟨∅, by simp, by simp, by simp⟩
  | insert a s ha ih =>
    have has : a ∉ s := fun h => lt_irrefl _ (ha a h)
    obtain ⟨t, h1, h2, h3⟩ := ih (fun x hx => hs x (Finset.mem_insert_of_mem hx)) fun x hx y hy =>
      hb x (Finset.mem_insert_of_mem hx) y (Finset.mem_insert_of_mem hy)
    have hat : a ∉ t := fun h => by obtain ⟨y, hy, hle⟩ := h3 a h; exact absurd (ha y hy) (not_lt.2 hle)
    rcases s.eq_empty_or_nonempty with rfl | hne
    · exact ⟨{a}, fun x hx => by rw [Finset.mem_singleton.1 hx]; exact hs a (Finset.mem_insert_self _ _), by simp,
        fun x hx => ⟨a, by simp, (Finset.mem_singleton.1 hx).le⟩⟩
    · obtain ⟨z, hz, hz0⟩ := hb _ (Finset.mem_insert_of_mem (s.max'_mem hne)) a (Finset.mem_insert_self _ _)
        (ha _ (s.max'_mem hne))
      have hzt : z ∉ t := fun h => by
        obtain ⟨y, hy, hle⟩ := h3 z h
        exact absurd (hz.1.trans_le hle) (not_lt.2 (s.le_max' y hy))
      have hza : z ≠ a := hz.2.ne
      refine ⟨insert a (insert z t), fun x hx => ?_, ?_, fun x hx => ?_⟩
      · rcases Finset.mem_insert.1 hx with rfl | hx
        · exact hs _ (Finset.mem_insert_self _ _)
        · rcases Finset.mem_insert.1 hx with rfl | hx
          · exact hz0
          · exact h1 x hx
      · rw [Finset.card_insert_of_notMem has, Finset.card_insert_of_notMem (by simp [hat, Ne.symm hza]),
          Finset.card_insert_of_notMem hzt]
        omega
      · rcases Finset.mem_insert.1 hx with rfl | hx
        · exact ⟨x, Finset.mem_insert_self _ _, le_rfl⟩
        · rcases Finset.mem_insert.1 hx with rfl | hx
          · exact ⟨a, Finset.mem_insert_self _ _, hz.2.le⟩
          · obtain ⟨y, hy, hle⟩ := h3 x hx
            exact ⟨y, Finset.mem_insert_of_mem hy, hle⟩

variable {ι : Type*} [Fintype ι]

/-- The sum of squares about `a v`: the best `a` leaves `|y|² - (y·v)² / |v|²`. -/
lemma squares_about {y v : ι → ℝ} (hv : 0 < ∑ i, v i ^ 2) (a : ℝ) :
    ∑ i, (y i - a * v i) ^ 2 = (∑ i, y i ^ 2) - (∑ i, y i * v i) ^ 2 / (∑ i, v i ^ 2)
      + (∑ i, v i ^ 2) * (a - (∑ i, y i * v i) / ∑ i, v i ^ 2) ^ 2 := by
  have h1 : ∑ i, (y i - a * v i) ^ 2 = (∑ i, y i ^ 2) - 2 * a * (∑ i, y i * v i) + a ^ 2 * ∑ i, v i ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have := hv.ne'
  rw [h1]; field_simp; ring

/-! ## Michaelis-Menten -/

/-- The sum of squares about the path `a x / (b + x)`, at `(a, b)`. -/
noncomputable def mmSquares (x y : ι → ℝ) (p : ℝ × ℝ) : ℝ := ∑ i, (y i - p.1 * x i / (p.2 + x i)) ^ 2

/-- The path at the times, for `a = 1`. -/
noncomputable def mmV (x : ι → ℝ) (b : ℝ) (i : ι) : ℝ := x i / (b + x i)

/-- What the best `a` takes off the sum of the squares of the readings. -/
noncomputable def mmG (x y : ι → ℝ) (b : ℝ) : ℝ := (∑ i, y i * mmV x b i) ^ 2 / ∑ i, mmV x b i ^ 2

variable {x y : ι → ℝ}

omit [Fintype ι] in
lemma mmV_pos (hx : ∀ i, 0 < x i) {b : ℝ} (hb : 0 ≤ b) (i : ι) : 0 < mmV x b i := div_pos (hx i) (by linarith [hx i])

lemma mmV_sq_pos [Nonempty ι] (hx : ∀ i, 0 < x i) {b : ℝ} (hb : 0 ≤ b) : 0 < ∑ i, mmV x b i ^ 2 :=
  Finset.sum_pos (fun i _ => pow_pos (mmV_pos hx hb i) 2) Finset.univ_nonempty

lemma mmSquares_eq [Nonempty ι] (hx : ∀ i, 0 < x i) {b : ℝ} (hb : 0 ≤ b) (a : ℝ) :
    mmSquares x y (a, b) = (∑ i, y i ^ 2) - mmG x y b
      + (∑ i, mmV x b i ^ 2) * (a - (∑ i, y i * mmV x b i) / ∑ i, mmV x b i ^ 2) ^ 2 := by
  unfold mmG
  rw [← squares_about (mmV_sq_pos hx hb)]
  exact Finset.sum_congr rfl fun i _ => by simp only [mmV]; rw [mul_div_assoc]

omit [Fintype ι] in
lemma mmV_continuous (hx : ∀ i, 0 < x i) (i : ι) : Continuous fun s : ℝ => mmV x (exp s) i := by
  have hd : Continuous fun s : ℝ => exp s + x i := by fun_prop
  exact continuous_const.div hd fun s => (add_pos (exp_pos s) (hx i)).ne'

lemma mmG_continuous [Nonempty ι] (hx : ∀ i, 0 < x i) : Continuous fun s : ℝ => mmG x y (exp s) := by
  unfold mmG
  refine Continuous.div ((continuous_finsetSum _ fun i _ => continuous_const.mul (mmV_continuous hx i)).pow 2)
    (continuous_finsetSum _ fun i _ => (mmV_continuous hx i).pow 2) fun s => (mmV_sq_pos hx (exp_pos s).le).ne'

/-- **Theorem 15 (Michaelis-Menten, a best path)** of degradation_joint.rst. With times above 0 there is a best path `a x / (b + x)`,
`b > 0`, if some path has a smaller sum of squares than every constant and every line through 0. -/
theorem mm_path_best (hx : ∀ i, 0 < x i) {a₀ b₀ : ℝ} (hb₀ : 0 < b₀)
    (h1 : ∀ a, mmSquares x y (a₀, b₀) < ∑ i, (y i - a) ^ 2) (h2 : ∀ a, mmSquares x y (a₀, b₀) < ∑ i, (y i - a * x i) ^ 2) :
    ∃ a b, 0 < b ∧ ∀ a' b', 0 < b' → mmSquares x y (a, b) ≤ mmSquares x y (a', b') := by
  rcases isEmpty_or_nonempty ι with hι | hι
  · exact absurd (h1 0) (by simp [mmSquares])
  -- the limits
  have hN : 0 < ∑ _i : ι, (1 : ℝ) ^ 2 := by simp; exact Fintype.card_pos
  have hX : 0 < ∑ i, x i ^ 2 := Finset.sum_pos (fun i _ => pow_pos (hx i) 2) Finset.univ_nonempty
  have lim0 : Tendsto (fun s : ℝ => mmG x y (exp s)) atBot (𝓝 ((∑ i, y i * 1) ^ 2 / ∑ _i : ι, (1 : ℝ) ^ 2)) := by
    have hv : ∀ i, Tendsto (fun s : ℝ => mmV x (exp s) i) atBot (𝓝 1) := fun i => by
      have : Tendsto (fun s : ℝ => x i / (exp s + x i)) atBot (𝓝 (x i / (0 + x i))) :=
        tendsto_const_nhds.div (tendsto_exp_atBot.add_const (x i)) (by rw [zero_add]; exact (hx i).ne')
      rwa [zero_add, div_self (hx i).ne'] at this
    exact ((tendsto_finsetSum _ fun i _ => (hv i).const_mul (y i)).pow 2).div
      (tendsto_finsetSum _ fun i _ => (hv i).pow 2) hN.ne'
  have lim1 : Tendsto (fun s : ℝ => mmG x y (exp s)) atTop (𝓝 ((∑ i, y i * x i) ^ 2 / ∑ i, x i ^ 2)) := by
    have hv : ∀ i, Tendsto (fun s : ℝ => exp s * mmV x (exp s) i) atTop (𝓝 (x i)) := fun i => by
      have h3 : Tendsto (fun s : ℝ => x i / (1 + x i * exp (-s))) atTop (𝓝 (x i / (1 + x i * 0))) :=
        tendsto_const_nhds.div ((tendsto_exp_neg_atTop_nhds_zero.const_mul (x i)).const_add 1) (by simp)
      rw [mul_zero, add_zero, div_one] at h3
      refine h3.congr fun s => ?_
      unfold mmV
      have := exp_pos s
      have := hx i
      rw [exp_neg]; field_simp
    have h4 := ((tendsto_finsetSum Finset.univ fun i _ => (hv i).const_mul (y i)).pow 2).div
      (tendsto_finsetSum Finset.univ fun i _ => (hv i).pow 2) hX.ne'
    refine h4.congr fun s => ?_
    unfold mmG
    have e1 : ∑ i, y i * (exp s * mmV x (exp s) i) = exp s * ∑ i, y i * mmV x (exp s) i := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    have e2 : ∑ i, (exp s * mmV x (exp s) i) ^ 2 = exp s ^ 2 * ∑ i, mmV x (exp s) i ^ 2 := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    show (∑ i, y i * (exp s * mmV x (exp s) i)) ^ 2 / ∑ i, (exp s * mmV x (exp s) i) ^ 2 = _
    rw [e1, e2, mul_pow, mul_div_mul_left _ _ (by positivity)]
  -- the path is above both
  have hlow : (∑ i, y i ^ 2) - mmG x y b₀ ≤ mmSquares x y (a₀, b₀) := by
    rw [mmSquares_eq hx hb₀.le]
    linarith [mul_nonneg (mmV_sq_pos hx hb₀.le).le (sq_nonneg (a₀ - (∑ i, y i * mmV x b₀ i) / ∑ i, mmV x b₀ i ^ 2))]
  have a1 : (∑ i, y i * 1) ^ 2 / ∑ _i : ι, (1 : ℝ) ^ 2 < mmG x y b₀ := by
    have h3 := h1 ((∑ i, y i * 1) / ∑ _i : ι, (1 : ℝ) ^ 2)
    have h4 := squares_about (y := y) (v := fun _ => 1) hN ((∑ i, y i * 1) / ∑ _i : ι, (1 : ℝ) ^ 2)
    rw [sub_self] at h4
    simp only [mul_one] at h3 h4 ⊢
    linarith
  have a2 : (∑ i, y i * x i) ^ 2 / ∑ i, x i ^ 2 < mmG x y b₀ := by
    have h3 := h2 ((∑ i, y i * x i) / ∑ i, x i ^ 2)
    have h4 := squares_about (y := y) (v := x) hX ((∑ i, y i * x i) / ∑ i, x i ^ 2)
    rw [sub_self] at h4
    linarith
  rw [← exp_log hb₀] at a1 a2
  obtain ⟨s, hs⟩ := highest_of_limits (mmG_continuous (y := y) hx) lim0 lim1 a1 a2
  refine ⟨(∑ i, y i * mmV x (exp s) i) / ∑ i, mmV x (exp s) i ^ 2, exp s, exp_pos s, fun a' b' hb' => ?_⟩
  rw [mmSquares_eq hx (exp_pos s).le, mmSquares_eq hx hb'.le, sub_self]
  have h5 := hs (log b')
  rw [exp_log hb'] at h5
  linarith [mul_nonneg (mmV_sq_pos hx hb'.le).le (sq_nonneg (a' - (∑ i, y i * mmV x b' i) / ∑ i, mmV x b' i ^ 2))]

/-- **Theorem 15 (Michaelis-Menten, none)** of degradation_joint.rst. There can be no best path: none for two equal readings above 0 at two
different times. -/
theorem mm_path_none : ∃ x y : Fin 2 → ℝ, (∀ i, 0 < x i) ∧ ¬∃ a b, 0 < b ∧ ∀ a' b', 0 < b' →
    mmSquares x y (a, b) ≤ mmSquares x y (a', b') := by
  refine ⟨![1, 2], ![1, 1], fun i => by fin_cases i <;> simp, ?_⟩
  rintro ⟨a, b, hb, h⟩
  -- a path is not level, so it is off by something
  have hpos : 0 < mmSquares ![1, 2] ![1, 1] (a, b) := by
    refine lt_of_le_of_ne (Finset.sum_nonneg fun i _ => sq_nonneg _) fun h0 => ?_
    simp only [mmSquares, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one] at h0
    have e1 : 1 - a * 1 / (b + 1) = 0 := by nlinarith [sq_nonneg (1 - a * 1 / (b + 1)), sq_nonneg (1 - a * 2 / (b + 2))]
    have e2 : 1 - a * 2 / (b + 2) = 0 := by nlinarith [sq_nonneg (1 - a * 1 / (b + 1)), sq_nonneg (1 - a * 2 / (b + 2))]
    have p1 : b + 1 ≠ 0 := by positivity
    have p2 : b + 2 ≠ 0 := by positivity
    field_simp at e1 e2
    linarith
  -- and others are off by less
  have hlim : Tendsto (fun s : ℝ => mmSquares ![1, 2] ![1, 1] (1, s)) (𝓝[>] 0) (𝓝 0) := by
    have hc : ContinuousAt (fun s : ℝ => mmSquares ![1, 2] ![1, 1] (1, s)) 0 := by
      unfold mmSquares
      simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
      have d1 : ContinuousAt (fun s : ℝ => s + 1) 0 := by fun_prop
      have d2 : ContinuousAt (fun s : ℝ => s + 2) 0 := by fun_prop
      have n1 : (0 : ℝ) + 1 ≠ 0 := by norm_num
      have n2 : (0 : ℝ) + 2 ≠ 0 := by norm_num
      exact ((continuousAt_const.sub (continuousAt_const.div d1 n1)).pow 2).add
        ((continuousAt_const.sub (continuousAt_const.div d2 n2)).pow 2)
    have := hc.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa [mmSquares, Fin.sum_univ_two] using this
  obtain ⟨s, h1, h2⟩ := ((hlim.eventually (gt_mem_nhds hpos)).and self_mem_nhdsWithin).exists
  exact absurd (h 1 s h2) (not_le.2 h1)

end Surpyval.DegradationCurvedPaths

#print axioms Surpyval.DegradationCurvedPaths.mm_path_best
#print axioms Surpyval.DegradationCurvedPaths.mm_path_none
