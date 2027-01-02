import SurpyvalProofs.MassesOnSets

/-!
# The EM algorithm for masses on sets

**Theorem 4** of `docs/proofs/nonparametric.rst`. `em B n T p t` are the masses after `t` steps from `p`.

* `em_never_falls`: no step makes the rows less likely.
* `em_rate`: after `t` steps the log-likelihood is within `N / (t + 1) * ∑ p* log (p* / p⁰)` of the best.
* `em_rate_equal`: from equal masses on `K` points it is within `N log K / (t + 1)` of that of any distribution whatever.
-/

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι] {X : Type*} [MeasurableSpace X] {B : ι → Set X} {n : ι → ℝ} {T : Finset X} {p q : T → ℝ}

/-- `∑ q log (q / p)` is never below 0. -/
lemma gibbs {κ : Type*} [Fintype κ] {q p : κ → ℝ} (hq : IsMasses q) (hp : IsMasses p) (h : ∀ y, 0 < p y) :
    0 ≤ ∑ y, q y * Real.log (q y / p y) := by
  have h1 : ∀ y, q y - p y ≤ q y * Real.log (q y / p y) := fun y => by
    rcases (hq.1 y).eq_or_lt with e | hy
    · rw [← e]; simpa using (h y).le
    · have := Real.log_le_sub_one_of_pos (div_pos (h y) hy)
      rw [← neg_neg (Real.log (q y / p y)), ← Real.log_inv, inv_div]
      have e : q y * (p y / q y - 1) = p y - q y := by field_simp
      nlinarith [mul_le_mul_of_nonneg_left this hy.le]
  have := Finset.sum_le_sum fun y (_ : y ∈ Finset.univ) => h1 y
  rw [Finset.sum_sub_distrib, hq.2, hp.2, sub_self] at this
  exact this

omit [Fintype ι] [MeasurableSpace X] in
/-- Every chosen point is in some row. -/
lemma point_in_row [Nonempty ι] (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T) (y : T) : ∃ i, (y : X) ∈ B i := by
  by_contra hc
  push Not at hc
  obtain ⟨x, hx⟩ := hne (Classical.arbitrary ι)
  have := hT.largest y y.2 x fun i hi => absurd hi (hc i)
  exact hc _ (show Classical.arbitrary ι ∈ seen B (y : X) from this ▸ hx)

omit [Fintype ι] in
/-- If every mass is above 0, so is every row's chance. -/
lemma row_pos (hB : ∀ i, MeasurableSet (B i)) (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T) (h : ∀ y, 0 < p y) (i : ι) :
    0 < (masses T p).real (B i) := by
  classical
  obtain ⟨x, hx⟩ := hne i
  obtain ⟨y, hy, hxy⟩ := hT.covers x
  rw [masses_real (fun y => (h y).le) (hB i)]
  refine Finset.sum_pos' (fun z _ => by split_ifs <;> [exact (h z).le; exact le_rfl]) ⟨⟨y, hy⟩, Finset.mem_univ _, ?_⟩
  have : y ∈ B i := hxy hx
  simpa [this] using h ⟨y, hy⟩

open Classical in
/-- The page's `∑ p_k G_k`, for any numbers in the place of `p`. -/
lemma sum_mul_gain (f : T → ℝ) (P : Measure X) :
    ∑ y : T, f y * gain B n P y = ∑ i, n i / P.real (B i) * ∑ y : T, if (y : X) ∈ B i then f y else 0 := by
  simp only [gain, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun y _ => ?_
  split_ifs <;> ring

variable [Nonempty ι]

lemma total_pos (hn : ∀ i, 0 < n i) : 0 < ∑ i, n i := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty

/-- A step gives masses again, and keeps every mass above 0. -/
lemma emStep_masses (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T) (hp : IsMasses p)
    (h : ∀ y, 0 < p y) : IsMasses (emStep B n T p) ∧ ∀ y, 0 < emStep B n T p y := by
  classical
  have hr := row_pos hB hne hT h
  have hN := total_pos hn
  have pos : ∀ y, 0 < emStep B n T p y := fun y => by
    obtain ⟨i, hi⟩ := point_in_row hne hT y
    refine div_pos (mul_pos (h y) (Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ _, ?_⟩)) hN
    · split_ifs <;> [exact (div_pos (hn j) (hr j)).le; exact le_rfl]
    · simpa [hi] using div_pos (hn i) (hr i)
  refine ⟨⟨fun y => (pos y).le, ?_⟩, pos⟩
  simp only [emStep]
  rw [← Finset.sum_div, sum_mul_gain, div_eq_one_iff_eq hN.ne']
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← masses_real hp.1 (hB i), div_mul_cancel₀ _ (hr i).ne']

lemma em_masses (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T) (hp : IsMasses p)
    (h : ∀ y, 0 < p y) (t : ℕ) : IsMasses (em B n T p t) ∧ ∀ y, 0 < em B n T p t y := by
  induction t with
  | zero => exact ⟨hp, h⟩
  | succ t ih =>
    have e : em B n T p (t + 1) = emStep B n T (em B n T p t) := Function.iterate_succ_apply' _ _ _
    rw [e]; exact emStep_masses hB hn hne hT ih.1 ih.2

/-- One step never makes the rows less likely. -/
lemma emStep_ge (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T) (hp : IsMasses p)
    (h : ∀ y, 0 < p y) : setLik B n (masses T p) ≤ setLik B n (masses T (emStep B n T p)) := by
  classical
  obtain ⟨hm, hpos⟩ := emStep_masses hB hn hne hT hp h
  set p' := emStep B n T p with hp'
  have hr := row_pos hB hne hT h
  have hr' := row_pos hB hne hT hpos
  have hN := total_pos hn
  rw [← Real.log_le_log_iff (setLik_pos hr) (setLik_pos hr'), log_setLik _ _ _ hr, log_setLik _ _ _ hr', ← sub_nonneg,
    ← Finset.sum_sub_distrib]
  -- Jensen's inequality, row by row
  have row : ∀ i, n i / (masses T p).real (B i) * (∑ y : T, if (y : X) ∈ B i then p y * Real.log (p' y / p y) else 0) ≤
      n i * Real.log ((masses T p').real (B i)) - n i * Real.log ((masses T p).real (B i)) := fun i => by
    have u := hr i
    have hw : ∑ y : T, (if (y : X) ∈ B i then p y else 0) / (masses T p).real (B i) = 1 := by
      rw [← Finset.sum_div, ← masses_real hp.1 (hB i), div_self u.ne']
    have J := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := Finset.univ) (w := fun y : T => (if (y : X) ∈ B i then p y else 0) / (masses T p).real (B i))
      (p := fun y => p' y / p y) (fun y _ => div_nonneg (by split_ifs <;> [exact hp.1 y; exact le_rfl]) u.le) hw
      (fun y _ => div_pos (hpos y) (h y))
    simp only [smul_eq_mul] at J
    have e1 : ∑ y : T, (if (y : X) ∈ B i then p y else 0) / (masses T p).real (B i) * (p' y / p y) =
        (masses T p').real (B i) / (masses T p).real (B i) := by
      rw [masses_real hm.1 (hB i), Finset.sum_div]
      refine Finset.sum_congr rfl fun y _ => ?_
      have := (h y).ne'
      split_ifs <;> [field_simp; simp]
    have e2 : ∑ y : T, (if (y : X) ∈ B i then p y else 0) / (masses T p).real (B i) * Real.log (p' y / p y) =
        (∑ y : T, if (y : X) ∈ B i then p y * Real.log (p' y / p y) else 0) / (masses T p).real (B i) := by
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun y _ => ?_
      split_ifs <;> [ring; simp]
    rw [e1, e2, Real.log_div (hr' i).ne' u.ne'] at J
    calc _ = n i * ((∑ y : T, if (y : X) ∈ B i then p y * Real.log (p' y / p y) else 0) / (masses T p).real (B i)) := by ring
      _ ≤ n i * (Real.log ((masses T p').real (B i)) - Real.log ((masses T p).real (B i))) := mul_le_mul_of_nonneg_left J (hn i).le
      _ = _ := by ring
  refine le_trans ?_ (Finset.sum_le_sum fun i _ => row i)
  rw [← sum_mul_gain (fun y => p y * Real.log (p' y / p y))]
  have e : ∑ y : T, p y * Real.log (p' y / p y) * gain B n (masses T p) y = (∑ i, n i) * ∑ y : T, p' y * Real.log (p' y / p y) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun y _ => ?_
    have : (∑ i, n i) * p' y = p y * gain B n (masses T p) y := by rw [hp', emStep]; field_simp
    rw [← mul_assoc, this]; ring
  rw [e]
  exact mul_nonneg hN.le (gibbs hm hp h)

/-- **Theorem 4, first half: the likelihood never falls.** -/
theorem em_never_falls (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T) (hp : IsMasses p)
    (h : ∀ y, 0 < p y) : Monotone fun t => setLik B n (masses T (em B n T p t)) := by
  refine monotone_nat_of_le_succ fun t => ?_
  obtain ⟨a, b⟩ := em_masses hB hn hne hT hp h t
  have e : em B n T p (t + 1) = emStep B n T (em B n T p t) := Function.iterate_succ_apply' _ _ _
  simp only [e]; exact emStep_ge hB hn hne hT a b

/-- What one step gains on a best answer `q`. -/
lemma step_gain (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T)
    (h : ∀ y, 0 < p y) (hq : IsMasses q) (hb : SetBest B n (masses T q)) :
    Real.log (setLik B n (masses T q)) - Real.log (setLik B n (masses T p)) ≤
      (∑ i, n i) * ∑ y : T, q y * Real.log (gain B n (masses T p) y / ∑ i, n i) := by
  classical
  have hN := total_pos hn
  set N := ∑ i, n i with hNdef
  have hr := row_pos hB hne hT h
  have hs := best_pos hB hn hne hb
  have := hb.1
  have G := (best_iff_gain hB hn hs).1 hb
  -- where the best answer has mass, its `G` is `N`
  have hG : ∀ y : T, q y ≠ 0 → gain B n (masses T q) y = N := by
    have tot : ∑ y : T, q y * (N - gain B n (masses T q) y) = 0 := by
      simp only [mul_sub]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hq.2, one_mul, sum_mul_gain, sub_eq_zero]
      exact Finset.sum_congr rfl fun i _ => by rw [← masses_real hq.1 (hB i), div_mul_cancel₀ _ (hs i).ne']
    intro y hy
    have := (Finset.sum_eq_zero_iff_of_nonneg fun z _ => mul_nonneg (hq.1 z) (sub_nonneg.2 (G z))).1 tot y (Finset.mem_univ _)
    rcases mul_eq_zero.1 this with a | a
    · exact absurd a hy
    · linarith
  -- Jensen's inequality, point by point
  have pt : ∀ y : T, q y * ∑ i, (if (y : X) ∈ B i then n i / (N * (masses T q).real (B i)) *
      Real.log ((masses T q).real (B i) / (masses T p).real (B i)) else 0) ≤ q y * Real.log (gain B n (masses T p) y / N) := fun y => by
    rcases eq_or_ne (q y) 0 with e | hy
    · simp [e]
    refine mul_le_mul_of_nonneg_left ?_ (hq.1 y)
    have hw : ∑ i, (if (y : X) ∈ B i then n i / (N * (masses T q).real (B i)) else 0) = 1 := by
      have := hG y hy
      rw [gain] at this
      rw [← div_self hN.ne']
      nth_rewrite 2 [← this]
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun i _ => ?_
      have := (hs i).ne'
      split_ifs <;> [field_simp; simp]
    have J := strictConcaveOn_log_Ioi.concaveOn.le_map_sum (t := Finset.univ) (w := fun i => if (y : X) ∈ B i then n i / (N * (masses T q).real (B i)) else 0)
      (p := fun i => (masses T q).real (B i) / (masses T p).real (B i))
      (fun i _ => by split_ifs <;> [exact (div_pos (hn i) (mul_pos hN (hs i))).le; exact le_rfl]) hw (fun i _ => div_pos (hs i) (hr i))
    simp only [smul_eq_mul, ite_mul, zero_mul] at J
    refine J.trans (le_of_eq (congrArg Real.log ?_))
    rw [gain, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := (hs i).ne'; have := (hr i).ne'
    split_ifs <;> [field_simp; simp]
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun y _ => pt y) hN.le)
  rw [log_setLik _ _ _ hs, log_setLik _ _ _ hr, ← Finset.sum_sub_distrib]
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  have a := (hs i).ne'
  have b := (hr i).ne'
  have c : ∑ y : T, N * (q y * if (y : X) ∈ B i then n i / (N * (masses T q).real (B i)) *
      Real.log ((masses T q).real (B i) / (masses T p).real (B i)) else 0) =
      (n i / (masses T q).real (B i) * Real.log ((masses T q).real (B i) / (masses T p).real (B i))) * ∑ y : T, if (y : X) ∈ B i then q y else 0 := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun y _ => ?_
    split_ifs <;> [field_simp; simp]
  rw [c, ← masses_real hq.1 (hB i), Real.log_div a b]
  field_simp

/-- **Theorem 4, second half.** After `t` steps from masses `p` that are all above 0, the log-likelihood is this near to the best one. `q` is any best answer on the points. -/
theorem em_rate (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T) (hp : IsMasses p)
    (h : ∀ y, 0 < p y) (hq : IsMasses q) (hb : SetBest B n (masses T q)) (t : ℕ) :
    Real.log (setLik B n (masses T q)) - Real.log (setLik B n (masses T (em B n T p t))) ≤
      (∑ i, n i) / (t + 1) * ∑ y : T, q y * Real.log (q y / p y) := by
  have hN := total_pos hn
  let L : ℕ → ℝ := fun s => Real.log (setLik B n (masses T (em B n T p s)))
  let d : ℕ → ℝ := fun s => ∑ y : T, q y * Real.log (q y / em B n T p s y)
  have hm := em_masses hB hn hne hT hp h
  have mono : Monotone L := fun a b hab =>
    Real.log_le_log (setLik_pos (row_pos hB hne hT (hm a).2)) (em_never_falls hB hn hne hT hp h hab)
  have step : ∀ s, Real.log (setLik B n (masses T q)) - L s ≤ (∑ i, n i) * (d s - d (s + 1)) := fun s => by
    refine (step_gain hB hn hne hT (hm s).2 hq hb).trans (le_of_eq ?_)
    congr 1
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun y _ => ?_
    rcases eq_or_ne (q y) 0 with e | hy
    · simp [e]
    have e : em B n T p (s + 1) y = em B n T p s y * (gain B n (masses T (em B n T p s)) y / ∑ i, n i) := by
      rw [show em B n T p (s + 1) = emStep B n T (em B n T p s) from Function.iterate_succ_apply' _ _ _, emStep, mul_div_assoc]
    have p1 := (hm s).2 y
    have p2 := (hm (s + 1)).2 y
    have g : gain B n (masses T (em B n T p s)) y / ∑ i, n i ≠ 0 := fun h0 => by rw [e, h0, mul_zero] at p2; exact p2.false
    rw [Real.log_div hy p1.ne', Real.log_div hy p2.ne', e, Real.log_mul p1.ne' g]; ring
  have all : ∀ s : ℕ, (s : ℝ) * Real.log (setLik B n (masses T q)) - ∑ k ∈ Finset.range s, L k ≤ (∑ i, n i) * (d 0 - d s) := fun s => by
    induction s with
    | zero => simp
    | succ s ih => rw [Finset.sum_range_succ]; push_cast; linarith [step s]
  have last := all (t + 1)
  have low : ∑ k ∈ Finset.range (t + 1), L k ≤ (t + 1 : ℕ) * L t := by
    have := Finset.sum_le_card_nsmul (Finset.range (t + 1)) L (L t) fun k hk => mono (Nat.lt_succ_iff.1 (Finset.mem_range.1 hk))
    simpa using this
  have dn : 0 ≤ d (t + 1) := gibbs hq (hm (t + 1)).1 (hm (t + 1)).2
  have t0 : (0 : ℝ) < t + 1 := by positivity
  rw [div_mul_eq_mul_div, le_div_iff₀ t0]
  push_cast at last low
  have : (∑ i, n i) * (d 0 - d (t + 1)) ≤ (∑ i, n i) * d 0 := mul_le_mul_of_nonneg_left (by linarith) hN.le
  change (Real.log (setLik B n (masses T q)) - L t) * (t + 1) ≤ (∑ i, n i) * d 0
  linarith

/-- **From equal masses** on `K` points the log-likelihood after `t` steps is within `N log K / (t + 1)` of that of every distribution. -/
theorem em_rate_equal (hB : ∀ i, MeasurableSet (B i)) (hn : ∀ i, 0 < n i) (hne : ∀ i, (B i).Nonempty) (hT : IsPoints B T) (t : ℕ)
    (Q : Measure X) [IsProbabilityMeasure Q] (hQ : ∀ i, 0 < Q.real (B i)) :
    Real.log (setLik B n Q) - Real.log (setLik B n (masses T (em B n T (fun _ => (T.card : ℝ)⁻¹) t))) ≤
      (∑ i, n i) * Real.log T.card / (t + 1) := by
  have hX : Nonempty X := ⟨(hne (Classical.arbitrary ι)).some⟩
  obtain ⟨q, hq, hb⟩ := exists_setBest hB hn hT.covers
  have hK : 0 < (T.card : ℝ) := by
    obtain ⟨y, hy, _⟩ := hT.covers hX.some
    exact Nat.cast_pos.2 (Finset.card_pos.2 ⟨y, hy⟩)
  have hp : IsMasses fun _ : T => (T.card : ℝ)⁻¹ := ⟨fun _ => (inv_pos.2 hK).le, by simp [hK.ne']⟩
  have R := em_rate hB hn hne hT hp (fun _ => inv_pos.2 hK) hq hb t
  have top := Real.log_le_log (setLik_pos hQ) (hb.2 Q inferInstance)
  have t0 : (0 : ℝ) < t + 1 := by positivity
  have hN := total_pos hn
  have e : ∑ y : T, q y * Real.log (q y / (T.card : ℝ)⁻¹) ≤ Real.log T.card := by
    calc ∑ y : T, q y * Real.log (q y / (T.card : ℝ)⁻¹) ≤ ∑ y : T, q y * Real.log T.card := Finset.sum_le_sum fun y _ => by
          rcases (hq.1 y).eq_or_lt with e | hy
          · simp [← e]
          have q1 : q y ≤ 1 := hq.2 ▸ Finset.single_le_sum (fun z _ => hq.1 z) (Finset.mem_univ y)
          refine mul_le_mul_of_nonneg_left (Real.log_le_log (by positivity) ?_) hy.le
          rw [div_inv_eq_mul]; nlinarith
      _ = _ := by rw [← Finset.sum_mul, hq.2, one_mul]
  have := mul_le_mul_of_nonneg_left e (div_pos hN t0).le
  rw [mul_div_right_comm]
  linarith

end Surpyval.NP

#print axioms Surpyval.NP.em_never_falls
#print axioms Surpyval.NP.em_rate
#print axioms Surpyval.NP.em_rate_equal
