import SurpyvalProofs.CopulasJointFourteen

/-!
# For the AMH the two laws may be of different kinds

`docs/proofs/copulas.rst`, after Theorem 14. The proof is shorter than the theorem's: no term grows with the
copula's number.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw FirstPageMembers
open CopulasGauss (Score)

variable {I : Type*} [Fintype I]

/-- One scale: the logs against the spread. -/
lemma one_scale {M c : ℝ} (hM : 0 < M) (hc : 0 < c) : ∃ S, ∀ b, ∃ e > 0, ∃ U, ∀ s > 0,
    -(M * log s) - c / s ≤ S ∧ (b ≤ -(M * log s) - c / s → e ≤ s ∧ s ≤ U) := by
  refine ⟨-M - M * log (c / M), fun b => ?_⟩
  obtain ⟨e, he, small⟩ := small_scale hM.le hc b
  refine ⟨e, he.1, exp (-b / M), fun s hs => ⟨?_, fun hb => ⟨?_, ?_⟩⟩⟩
  · have := log_le_sub_one_of_pos (show 0 < c / M * s⁻¹ by positivity)
    rw [log_mul (by positivity) (by positivity), log_inv] at this
    have := mul_le_mul_of_nonneg_left this hM.le
    have e1 : M * (c / M * s⁻¹ - 1) = c / s - M := by field_simp
    rw [e1] at this
    linarith
  · by_contra h
    push Not at h
    have := small s ⟨hs, h⟩
    linarith
  · rw [← log_le_iff_le_exp hs, le_div_iff₀ hM]
    have : 0 < c / s := by positivity
    linarith

/-- A row seen in both series, each on its own law. -/
lemma amh_row {K L : Law} (hK : Tame K) (hL : Tame L) : ∃ C, ∃ k > 0, ∀ t ∈ Icc (-1 : ℝ) 1, ∀ z₁ z₂,
    log (CopulasAMH.den t (K.F z₁) (L.F z₂)) + log (K.φ z₁) + log (L.φ z₂) ≤ C - k * (|z₁| + |z₂|) := by
  -- the two densities over the larger chance, for the smaller chance in the first
  have half : ∀ {K L : Law}, Tame K → Tame L → ∃ D > 0, ∃ k > 0, ∀ z₁ z₂, K.F z₁ ≤ L.F z₂ →
      K.φ z₁ * L.φ z₂ / L.F z₂ ≤ D * exp (-k * (|z₁| + |z₂|)) := by
    intro K L hK hL
    obtain ⟨A, B, A0, B0, a⟩ := K.density_tails
    obtain ⟨A', B', A0', B0', a'⟩ := L.density_tails
    obtain ⟨C, C0, hC⟩ := hK (1 / 4) (by norm_num)
    obtain ⟨C', C0', hC'⟩ := hL (1 / 4) (by norm_num)
    obtain ⟨P, P0, Q, Q0, s⟩ := side_tail K
    obtain ⟨P', P0', Q', Q0', s'⟩ := side_tail L
    set k := min (min B B') (min (Q / 4) (Q' / 4)) with hk
    have k0 : 0 < k := by positivity
    have k1 : k ≤ B := (min_le_left _ _).trans (min_le_left _ _)
    have k2 : k ≤ B' := (min_le_left _ _).trans (min_le_right _ _)
    have k3 : k ≤ Q / 4 := (min_le_right _ _).trans (min_le_left _ _)
    have k4 : k ≤ Q' / 4 := (min_le_right _ _).trans (min_le_right _ _)
    refine ⟨2 * (A * A') + C * C' * (P * P') ^ (1 / 4 : ℝ), by positivity, k, k0, fun z₁ z₂ h => ?_⟩
    have f1 := K.F_pos z₁
    have f2 := L.F_pos z₂
    have p1 := K.φ_pos z₁
    have p2 := L.φ_pos z₂
    have n1 := abs_nonneg z₁
    have n2 := abs_nonneg z₂
    have E0 := exp_pos (-k * (|z₁| + |z₂|))
    have T0 : 0 < C * C' * (P * P') ^ (1 / 4 : ℝ) := by positivity
    have T1 : 0 < 2 * (A * A') := by positivity
    rcases le_or_gt (1 / 2) (L.F z₂) with v | v
    · have b1 : K.φ z₁ * L.φ z₂ / L.F z₂ ≤ 2 * (K.φ z₁ * L.φ z₂) := by
        rw [div_le_iff₀ f2]; nlinarith [mul_pos p1 p2]
      have b2 : K.φ z₁ * L.φ z₂ ≤ A * exp (-B * |z₁|) * (A' * exp (-B' * |z₂|)) :=
        mul_le_mul (a z₁) (a' z₂) p2.le (by positivity)
      have b3 : exp (-B * |z₁|) * exp (-B' * |z₂|) ≤ exp (-k * (|z₁| + |z₂|)) := by
        rw [← exp_add, exp_le_exp]; nlinarith
      have b4 := mul_le_mul_of_nonneg_left b3 (mul_pos A0 A0').le
      nlinarith [mul_pos T0 E0]
    · have e1 : side K z₁ = K.F z₁ := min_eq_left (by linarith)
      have e2 : side L z₂ = L.F z₂ := min_eq_left (by linarith)
      have q := quarter (e := 1 / 4) f1 h (L.F_lt_one z₂).le (by norm_num) le_rfl
      have r1 : L.φ z₂ / L.F z₂ ≤ C' * L.F z₂ ^ (-(1 / 4) : ℝ) := by
        rw [div_le_iff₀ f2, mul_assoc]
        have : L.F z₂ ^ (-(1 / 4) : ℝ) * L.F z₂ = L.F z₂ ^ (1 - 1 / 4 : ℝ) := by
          nth_rw 2 [← rpow_one (L.F z₂)]
          rw [← rpow_add f2]; norm_num
        rw [this]; exact (hC' z₂).1
      have r2 : (K.F z₁ * L.F z₂) ^ (1 / 4 : ℝ) ≤ (P * P') ^ (1 / 4 : ℝ) * exp (-k * (|z₁| + |z₂|)) := by
        have a1 := s z₁
        have a2 := s' z₂
        rw [e1] at a1; rw [e2] at a2
        calc (K.F z₁ * L.F z₂) ^ (1 / 4 : ℝ)
            ≤ (P * exp (-(Q * |z₁|)) * (P' * exp (-(Q' * |z₂|)))) ^ (1 / 4 : ℝ) :=
              rpow_le_rpow (by positivity) (mul_le_mul a1 a2 f2.le (by positivity)) (by norm_num)
          _ = (P * P') ^ (1 / 4 : ℝ) * exp ((-(Q * |z₁|) + -(Q' * |z₂|)) * (1 / 4)) := by
              rw [show P * exp (-(Q * |z₁|)) * (P' * exp (-(Q' * |z₂|)))
                = P * P' * exp (-(Q * |z₁|) + -(Q' * |z₂|)) by rw [exp_add]; ring,
                mul_rpow (by positivity) (exp_pos _).le, ← exp_mul]
          _ ≤ _ := by
              refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (by positivity)
              nlinarith
      calc K.φ z₁ * L.φ z₂ / L.F z₂ = K.φ z₁ * (L.φ z₂ / L.F z₂) := by ring
        _ ≤ C * K.F z₁ ^ (1 - 1 / 4 : ℝ) * (C' * L.F z₂ ^ (-(1 / 4) : ℝ)) :=
            mul_le_mul (hC z₁).1 r1 (by positivity) (by positivity)
        _ = C * C' * (K.F z₁ ^ (1 - 1 / 4 : ℝ) * L.F z₂ ^ (-(1 / 4) : ℝ)) := by ring
        _ ≤ C * C' * ((P * P') ^ (1 / 4 : ℝ) * exp (-k * (|z₁| + |z₂|))) :=
            mul_le_mul_of_nonneg_left (q.trans r2) (by positivity)
        _ ≤ _ := by nlinarith [mul_pos T1 E0]
  obtain ⟨D, D0, k, k0, h⟩ := half hK hL
  obtain ⟨D', D0', k', k0', h'⟩ := half hL hK
  refine ⟨log 3 + max (log D) (log D'), min k k', lt_min k0 k0', fun t ht z₁ z₂ => ?_⟩
  have hu := F_mem K z₁
  have hv := F_mem L z₂
  have p1 := K.φ_pos z₁
  have p2 := L.φ_pos z₂
  have M0 : 0 < max (K.F z₁) (L.F z₂) := lt_max_of_lt_left hu.1
  have c := log_le_log (CopulasAMH.den_pos ht hu hv) (amh_den_le ht hu hv)
  rw [log_div three_ne_zero M0.ne'] at c
  have S : 0 ≤ |z₁| + |z₂| := by positivity
  have m1 := mul_le_mul_of_nonneg_right (min_le_left k k') S
  have m2 := mul_le_mul_of_nonneg_right (min_le_right k k') S
  rcases le_total (K.F z₁) (L.F z₂) with e | e
  · have := log_le_log (div_pos (mul_pos p1 p2) hv.1) (h z₁ z₂ e)
    rw [log_div (mul_pos p1 p2).ne' hv.1.ne', log_mul p1.ne' p2.ne', log_mul D0.ne' (exp_pos _).ne', log_exp] at this
    rw [max_eq_right e] at c
    linarith [le_max_left (log D) (log D')]
  · have := log_le_log (div_pos (mul_pos p2 p1) hu.1) (h' z₂ z₁ e)
    rw [log_div (mul_pos p2 p1).ne' hu.1.ne', log_mul p2.ne' p1.ne', log_mul D0'.ne' (exp_pos _).ne', log_exp] at this
    rw [max_eq_left e] at c
    linarith [le_max_right (log D) (log D')]

/-- The log-likelihood with a law for each series. -/
noncomputable def kindsLik (K L : Law) (one two : I → Score) (n : I → ℝ) (p : Par) : ℝ :=
  ∑ i, n i * (log (CopulasAMH.like p.2.2.2.2 (toSide K (put p.1 p.2.1 (one i)))
      (toSide L (put p.2.2.1 p.2.2.2.1 (two i))))
    + ownLog K p.1 p.2.1 (one i) + ownLog L p.2.2.1 p.2.2.2.1 (two i))

lemma kinds_cont (K L : Law) {one two : I → Score} (h1 : ∀ i, (one i).Legal) (h2 : ∀ i, (two i).Legal)
    (n : I → ℝ) : ContinuousOn (kindsLik K L one two n) (Allowed (Icc (-1) 1)) := by
  unfold kindsLik
  refine continuousOn_finsetSum _ fun i _ => continuousOn_const.mul ?_
  have a : ContinuousOn (fun p : Par => log (CopulasAMH.like p.2.2.2.2 (toSide K (put p.1 p.2.1 (one i)))
      (toSide L (put p.2.2.1 p.2.2.2.1 (two i))))) (Allowed (Icc (-1) 1)) := by
    refine ContinuousOn.log (fun p hp => ?_) fun p hp => (CopulasAMH.like_pos hp.2.2
      (toSide_legal K (put_legal hp.1 (h1 i))) (toSide_legal L (put_legal hp.2.1 (h2 i)))).ne'
    have c : ∀ f : Par → ℝ, Continuous f → Tendsto f (𝓝[Allowed (Icc (-1 : ℝ) 1)] p) (𝓝 (f p)) := fun f hf =>
      (hf.tendsto p).mono_left nhdsWithin_le_nhds
    exact amh_move hp.2.2 (c (fun p => p.2.2.2.2) (by fun_prop))
      (put_move K (c (fun p => p.1) (by fun_prop)) (c (fun p => p.2.1) (by fun_prop)) hp.1 (h1 i))
      (put_move L (c (fun p => p.2.2.1) (by fun_prop)) (c (fun p => p.2.2.2.1) (by fun_prop)) hp.2.1 (h2 i))
  have b : ContinuousOn (fun p : Par => ownLog K p.1 p.2.1 (one i)) (Allowed (Icc (-1) 1)) :=
    (ownLog_cont K (one i)).comp (f := fun p : Par => (p.1, p.2.1)) (by fun_prop) fun p hp => hp.1
  have c : ContinuousOn (fun p : Par => ownLog L p.2.2.1 p.2.2.2.1 (two i)) (Allowed (Icc (-1) 1)) :=
    (ownLog_cont L (two i)).comp (f := fun p : Par => (p.2.2.1, p.2.2.2.1)) (by fun_prop) fun p hp => hp.2.1
  exact (a.add b).add c

/-- Every row together. -/
lemma kinds_above {K L : Law} (hK : Tame K) (hL : Tame L) {one two : I → Score} (h1 : ∀ i, (one i).Legal)
    (h2 : ∀ i, (two i).Legal) {n : I → ℝ} (hn : ∀ i, 0 < n i) : ∃ C, ∃ k > 0, ∀ p ∈ Allowed (Icc (-1) 1),
    kindsLik K L one two n p ≤ C - k * ∑ i ∈ bothRows one two, n i * (|(spot (one i) - p.1) / p.2.1|
        + |(spot (two i) - p.2.2.1) / p.2.2.2.1|)
      - (∑ i ∈ bothRows one two, n i + soleWeight one two one n) * log p.2.1
      - (∑ i ∈ bothRows one two, n i + soleWeight one two two n) * log p.2.2.2.1 := by
  classical
  obtain ⟨C, k, k0, row⟩ := amh_row hK hL
  obtain ⟨A, B, A0, B0, a⟩ := K.density_tails
  obtain ⟨A', B', A0', B0', a'⟩ := L.density_tails
  set C' := |C| + |log A| + |log A'| with hC'
  refine ⟨∑ i, n i * C', k, k0, fun p hp => ?_⟩
  obtain ⟨s1, s2, tp⟩ := hp
  set w : I → ℝ := fun i => |(spot (one i) - p.1) / p.2.1| + |(spot (two i) - p.2.2.1) / p.2.2.2.1|
  have cap : ∀ (L : Law) (A B : ℝ), 0 < A → 0 < B → (∀ w, L.φ w ≤ A * exp (-B * |w|)) → ∀ z, log (L.φ z) ≤ |log A| := by
    intro L A B A0 B0 a z
    have := log_le_log (L.φ_pos z) (a z)
    rw [log_mul A0.ne' (exp_pos _).ne', log_exp] at this
    nlinarith [le_abs_self (log A), abs_nonneg z]
  have x1 := abs_nonneg C
  have x2 := abs_nonneg (log A)
  have x3 := abs_nonneg (log A')
  have each : ∀ i, n i * (log (CopulasAMH.like p.2.2.2.2 (toSide K (put p.1 p.2.1 (one i)))
      (toSide L (put p.2.2.1 p.2.2.2.1 (two i))))
        + ownLog K p.1 p.2.1 (one i) + ownLog L p.2.2.1 p.2.2.2.1 (two i))
      ≤ n i * C' + ((if SeenBoth (one i) (two i) then -(k * (n i * w i)) - n i * log p.2.1 - n i * log p.2.2.2.1
          else 0) - (if ¬SeenBoth (one i) (two i) ∧ ∃ y, one i = .at y then n i else 0) * log p.2.1
        - (if ¬SeenBoth (one i) (two i) ∧ ∃ y, two i = .at y then n i else 0) * log p.2.2.2.1) := by
    intro i
    have hni := (hn i).le
    have le := fun h => log_nonpos (CopulasAMH.like_pos tp (toSide_legal K (put_legal (m := p.1) s1 (h1 i)))
      (toSide_legal L (put_legal (m := p.2.2.1) s2 (h2 i)))).le (by
        have hs := put_legal (m := p.1) s1 (h1 i)
        have hq := put_legal (m := p.2.2.1) s2 (h2 i)
        exact kinds_le_one tp K L hs hq h)
    rcases e1 : one i with y | ⟨c, d⟩ <;> rcases e2 : two i with y' | ⟨c', d'⟩
    · have := row _ tp ((y - p.1) / p.2.1) ((y' - p.2.2.1) / p.2.2.2.1)
      have := mul_le_mul_of_nonneg_left (this.trans (sub_le_sub_right
        ((le_abs_self C).trans (show |C| ≤ C' by linarith)) _)) hni
      simp only [SeenBoth, ite_true, not_true, false_and, ite_false, zero_mul, ownLog, put, toSide,
        CopulasAMH.like, w, e1, e2, spot]
      linarith
    · have l := le (by rw [e1, e2]; simp [SeenBoth, put])
      have g := cap K A B A0 B0 a ((y - p.1) / p.2.1)
      rw [e1, e2] at l
      have := mul_le_mul_of_nonneg_left (show log (CopulasAMH.like p.2.2.2.2 (toSide K (put p.1 p.2.1 (.at y)))
        (toSide L (put p.2.2.1 p.2.2.2.1 (.range c' d')))) + log (K.φ ((y - p.1) / p.2.1)) ≤ C' by linarith) hni
      simp only [SeenBoth, ite_false, not_false_eq_true, true_and, ownLog]
      simp
      linarith
    · have l := le (by rw [e1, e2]; simp [SeenBoth, put])
      have g := cap L A' B' A0' B0' a' ((y' - p.2.2.1) / p.2.2.2.1)
      rw [e1, e2] at l
      have := mul_le_mul_of_nonneg_left (show log (CopulasAMH.like p.2.2.2.2 (toSide K (put p.1 p.2.1 (.range c d)))
        (toSide L (put p.2.2.1 p.2.2.2.1 (.at y')))) + log (L.φ ((y' - p.2.2.1) / p.2.2.2.1)) ≤ C' by linarith) hni
      simp only [SeenBoth, ite_false, not_false_eq_true, true_and, ownLog]
      simp
      linarith
    · have l := le (by rw [e1, e2]; simp [SeenBoth, put])
      rw [e1, e2] at l
      have := mul_le_mul_of_nonneg_left (l.trans (show 0 ≤ C' by linarith)) hni
      simp only [SeenBoth, ite_false, not_false_eq_true, true_and, ownLog]
      simp
      linarith
  refine (Finset.sum_le_sum fun i _ => each i).trans (le_of_eq ?_)
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul,
    ← Finset.sum_mul, ← Finset.sum_filter]
  have e3 : ∑ i ∈ Finset.univ.filter (fun i => SeenBoth (one i) (two i)),
      (-(k * (n i * w i)) - n i * log p.2.1 - n i * log p.2.2.2.1)
      = -(k * ∑ i ∈ bothRows one two, n i * w i) - (∑ i ∈ bothRows one two, n i) * log p.2.1
        - (∑ i ∈ bothRows one two, n i) * log p.2.2.2.1 := by
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
      ← Finset.sum_mul]
    rfl
  have e4 : (∑ i, if ¬SeenBoth (one i) (two i) ∧ ∃ y, one i = .at y then n i else 0) = soleWeight one two one n := by
    unfold soleWeight; congr!
  have e5 : (∑ i, if ¬SeenBoth (one i) (two i) ∧ ∃ y, two i = .at y then n i else 0) = soleWeight one two two n := by
    unfold soleWeight; congr!
  rw [e3, e4, e5]
  show _ = (∑ i, n i) * C' - k * ∑ i ∈ bothRows one two, n i * w i - _ - _
  ring

/-- **For the AMH the two laws may be of different kinds** (copulas.rst, after Theorem 14). No line is needed:
two rows seen in both series with different first ages, and two with different second ages, are enough. -/
theorem amh_kinds {K L : Law} (hK : Tame K) (hL : Tame L) {one two : I → Score} (h1 : ∀ i, (one i).Legal)
    (h2 : ∀ i, (two i).Legal) {n : I → ℝ} (hn : ∀ i, 0 < n i)
    (d1 : ∃ i ∈ bothRows one two, ∃ j ∈ bothRows one two, spot (one i) ≠ spot (one j))
    (d2 : ∃ i ∈ bothRows one two, ∃ j ∈ bothRows one two, spot (two i) ≠ spot (two j)) :
    ∃ p ∈ Allowed (Icc (-1) 1), ∀ q ∈ Allowed (Icc (-1) 1), kindsLik K L one two n q ≤ kindsLik K L one two n p := by
  classical
  obtain ⟨i, hi, j, hj, hij⟩ := d1
  obtain ⟨i', hi', j', hj', hij'⟩ := d2
  obtain ⟨c₁, c₁0, sp1⟩ := spread_out (x := fun i => spot (one i)) hn hi hj hij
  obtain ⟨c₂, c₂0, sp2⟩ := spread_out (x := fun i => spot (two i)) hn hi' hj' hij'
  obtain ⟨C, k, k0, above⟩ := kinds_above hK hL h1 h2 hn
  set B := bothRows one two
  have N0 : 0 < ∑ i ∈ B, n i := Finset.sum_pos (fun i _ => hn i) ⟨i, hi⟩
  have N1 := soleWeight_nonneg (one := one) (two := two) (q := one) hn
  have N2 := soleWeight_nonneg (one := one) (two := two) (q := two) hn
  obtain ⟨S₁, H1⟩ := one_scale (M := ∑ i ∈ B, n i + soleWeight one two one n) (c := k / 2 * c₁) (by linarith) (by positivity)
  obtain ⟨S₂, H2⟩ := one_scale (M := ∑ i ∈ B, n i + soleWeight one two two n) (c := k / 2 * c₂) (by linarith) (by positivity)
  set p₀ : Par := (0, 1, 0, 1, 0)
  have hp₀ : p₀ ∈ Allowed (Icc (-1 : ℝ) 1) := ⟨one_pos, one_pos, by norm_num [p₀]⟩
  set b := kindsLik K L one two n p₀
  obtain ⟨e₁, e₁0, U₁, r1⟩ := H1 (b - C - S₂)
  obtain ⟨e₂, e₂0, U₂, r2⟩ := H2 (b - C - S₁)
  set V := (C + S₁ + S₂ - b) / (k / 2) with hV
  set R₁ := V / n i with hR₁
  set R₂ := V / n i' with hR₂
  have key : ∀ p ∈ Allowed (Icc (-1 : ℝ) 1), b ≤ kindsLik K L one two n p →
      (e₁ ≤ p.2.1 ∧ p.2.1 ≤ U₁) ∧ (e₂ ≤ p.2.2.2.1 ∧ p.2.2.2.1 ≤ U₂) ∧
        |p.1| ≤ |spot (one i)| + U₁ * R₁ ∧ |p.2.2.1| ≤ |spot (two i')| + U₂ * R₂ := by
    intro p hp hb
    have up := hb.trans (above p hp)
    obtain ⟨s1, s2, -⟩ := hp
    set z₁ : I → ℝ := fun i => (spot (one i) - p.1) / p.2.1 with hz₁
    set z₂ : I → ℝ := fun i => (spot (two i) - p.2.2.1) / p.2.2.2.1 with hz₂
    have W := show ∑ i ∈ B, n i * (|z₁ i| + |z₂ i|) = ∑ i ∈ B, n i * |z₁ i| + ∑ i ∈ B, n i * |z₂ i| by
      rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    have w1 := sp1 p.1 p.2.1 s1
    have w2 := sp2 p.2.2.1 p.2.2.2.1 s2
    have w1' := mul_le_mul_of_nonneg_left w1 (half_pos k0).le
    have w2' := mul_le_mul_of_nonneg_left w2 (half_pos k0).le
    rw [← mul_div_assoc] at w1' w2'
    rw [W] at up
    obtain ⟨a1, a2⟩ := r1 p.2.1 s1
    obtain ⟨b1, b2⟩ := r2 p.2.2.2.1 s2
    have g1 : n i * |z₁ i| ≤ ∑ i ∈ B, n i * |z₁ i| := Finset.single_le_sum (f := fun i => n i * |z₁ i|)
      (fun i _ => mul_nonneg (hn i).le (abs_nonneg _)) hi
    have g2 : n i' * |z₂ i'| ≤ ∑ i ∈ B, n i * |z₂ i| := Finset.single_le_sum (f := fun i => n i * |z₂ i|)
      (fun i _ => mul_nonneg (hn i).le (abs_nonneg _)) hi'
    have g3 : 0 ≤ n i * |z₁ i| := mul_nonneg (hn i).le (abs_nonneg _)
    have g4 : 0 ≤ n i' * |z₂ i'| := mul_nonneg (hn i').le (abs_nonneg _)
    have c1 := a2 (by nlinarith)
    have c2 := b2 (by nlinarith)
    have v1 : |z₁ i| ≤ R₁ := by
      rw [hR₁, le_div_iff₀ (hn i), hV, le_div_iff₀ (half_pos k0)]; nlinarith
    have v2 : |z₂ i'| ≤ R₂ := by
      rw [hR₂, le_div_iff₀ (hn i'), hV, le_div_iff₀ (half_pos k0)]; nlinarith
    refine ⟨c1, c2, ?_, ?_⟩
    · have q : p.1 = spot (one i) - p.2.1 * z₁ i := by rw [hz₁]; field_simp; ring
      have : |p.2.1 * z₁ i| ≤ U₁ * R₁ := by
        rw [abs_mul, abs_of_pos s1]; exact mul_le_mul c1.2 v1 (abs_nonneg _) (s1.le.trans c1.2)
      calc |p.1| = |spot (one i) - p.2.1 * z₁ i| := by rw [← q]
        _ ≤ _ := (abs_sub _ _).trans (by linarith)
    · have q : p.2.2.1 = spot (two i') - p.2.2.2.1 * z₂ i' := by rw [hz₂]; field_simp; ring
      have : |p.2.2.2.1 * z₂ i'| ≤ U₂ * R₂ := by
        rw [abs_mul, abs_of_pos s2]; exact mul_le_mul c2.2 v2 (abs_nonneg _) (s2.le.trans c2.2)
      calc |p.2.2.1| = |spot (two i') - p.2.2.2.1 * z₂ i'| := by rw [← q]
        _ ≤ _ := (abs_sub _ _).trans (by linarith)
  set X := |spot (one i)| + U₁ * R₁
  set Y := |spot (two i')| + U₂ * R₂
  let T : Set Par := Icc (-X) X ×ˢ Icc e₁ U₁ ×ˢ Icc (-Y) Y ×ˢ Icc e₂ U₂ ×ˢ Icc (-1) 1
  have cT : IsCompact T := isCompact_Icc.prod (isCompact_Icc.prod (isCompact_Icc.prod
    (isCompact_Icc.prod isCompact_Icc)))
  have sT : T ⊆ Allowed (Icc (-1 : ℝ) 1) := fun p hp =>
    ⟨e₁0.trans_le hp.2.1.1, e₂0.trans_le hp.2.2.2.1.1, hp.2.2.2.2⟩
  have inT : ∀ p ∈ Allowed (Icc (-1 : ℝ) 1), b ≤ kindsLik K L one two n p → p ∈ T := fun p hp hb => by
    obtain ⟨x, y, z, w⟩ := key p hp hb
    exact ⟨abs_le.mp z, x, abs_le.mp w, y, hp.2.2⟩
  obtain ⟨p, hp, best⟩ := cT.exists_isMaxOn ⟨_, inT _ hp₀ le_rfl⟩ ((kinds_cont K L h1 h2 n).mono sT)
  refine ⟨p, sT hp, fun q hq => ?_⟩
  rcases le_total b (kindsLik K L one two n q) with h | h
  · exact best (inT q hq h)
  · exact h.trans (best (inT _ hp₀ le_rfl))

/-! ## One series turned, or both -/

/-- The chances of a series, turned or not. -/
noncomputable def seenAs (e : Bool) (s : CopulasAMH.Side) : CopulasAMH.Side := if e then CopulasFrankTwo.turn s else s

/-- The log-likelihood where the copula has the first series turned (`e`), the second (`f`), both or none. -/
noncomputable def kindsTurned (e f : Bool) (K L : Law) (one two : I → Score) (n : I → ℝ) (p : Par) : ℝ :=
  ∑ i, n i * (log (CopulasAMH.like p.2.2.2.2 (seenAs e (toSide K (put p.1 p.2.1 (one i))))
      (seenAs f (toSide L (put p.2.2.1 p.2.2.2.1 (two i)))))
    + ownLog K p.1 p.2.1 (one i) + ownLog L p.2.2.1 p.2.2.2.1 (two i))

lemma ownLog_mirror (L : Law) (m s : ℝ) (q : Score) : ownLog L.mirror (-m) s q.turn = ownLog L m s q := by
  cases q with
  | «at» y =>
    simp only [ownLog, Score.turn]
    rw [show (-y - -m) / s = -((y - m) / s) by ring]
    simp only [mirror_φ, neg_neg]
  | range a b => rfl

/-- The same for a copula with one series turned, or both. -/
theorem amh_kinds_turned (e f : Bool) {K L : Law} (hK : Tame K) (hL : Tame L) {one two : I → Score}
    (h1 : ∀ i, (one i).Legal) (h2 : ∀ i, (two i).Legal) {n : I → ℝ} (hn : ∀ i, 0 < n i)
    (d1 : ∃ i ∈ bothRows one two, ∃ j ∈ bothRows one two, spot (one i) ≠ spot (one j))
    (d2 : ∃ i ∈ bothRows one two, ∃ j ∈ bothRows one two, spot (two i) ≠ spot (two j)) :
    ∃ p ∈ Allowed (Icc (-1) 1), ∀ q ∈ Allowed (Icc (-1) 1),
      kindsTurned e f K L one two n q ≤ kindsTurned e f K L one two n p := by
  classical
  let g : Bool → ℝ → ℝ := fun e m => if e then -m else m
  let lw : Bool → Law → Law := fun e L => if e then L.mirror else L
  let sc : Bool → Score → Score := fun e s => if e then s.turn else s
  have tame : ∀ e L, Tame L → Tame (lw e L) := fun e L h => by cases e; exacts [h, h.mirror]
  have leg : ∀ e (s : Score), s.Legal → (sc e s).Legal := fun e s h => by
    cases e; exacts [h, CopulasGauss.Score.turn_legal h]
  have both : bothRows (fun i => sc e (one i)) (fun i => sc f (two i)) = bothRows one two := by
    ext i
    simp only [bothRows, Finset.mem_filter, Finset.mem_univ, true_and]
    cases e <;> cases f <;> cases one i <;> cases two i <;> simp [SeenBoth, Score.turn, sc]
  have spots : ∀ e (s q : Score), spot s ≠ spot q → spot (sc e s) ≠ spot (sc e q) := fun e s q h => by
    have t : ∀ q : Score, spot q.turn = -spot q := fun q => by cases q <;> simp [spot, Score.turn]
    cases e
    · exact h
    · show spot s.turn ≠ spot q.turn
      rw [t, t]; exact fun k => h (neg_injective k)
  obtain ⟨p, hp, best⟩ := amh_kinds (tame e K hK) (tame f L hL) (fun i => leg e _ (h1 i)) (fun i => leg f _ (h2 i)) hn
    (by rw [both]; obtain ⟨i, hi, j, hj, h⟩ := d1; exact ⟨i, hi, j, hj, spots e _ _ h⟩)
    (by rw [both]; obtain ⟨i, hi, j, hj, h⟩ := d2; exact ⟨i, hi, j, hj, spots f _ _ h⟩)
  have side : ∀ e L m s q, seenAs e (toSide L (put m s q)) = toSide (lw e L) (put (g e m) s (sc e q)) := fun e L m s q => by
    cases e
    · rfl
    · show CopulasFrankTwo.turn _ = toSide L.mirror (put (-m) s q.turn)
      rw [← toSide_turn, put_turn]
  have own : ∀ e L m s q, ownLog L m s q = ownLog (lw e L) (g e m) s (sc e q) := fun e L m s q => by
    cases e
    · rfl
    · exact (ownLog_mirror L m s q).symm
  have same : ∀ q : Par, kindsTurned e f K L one two n q = kindsLik (lw e K) (lw f L) (fun i => sc e (one i))
      (fun i => sc f (two i)) n (g e q.1, q.2.1, g f q.2.2.1, q.2.2.2.1, q.2.2.2.2) := fun q =>
    Finset.sum_congr rfl fun i _ => by simp only [side e, side f, own e K, own f L]
  have gg : ∀ e m, g e (g e m) = m := fun e m => by cases e <;> simp [g]
  refine ⟨(g e p.1, p.2.1, g f p.2.2.1, p.2.2.2.1, p.2.2.2.2), hp, fun q hq => ?_⟩
  rw [same, same]
  simp only [gg]
  exact best _ hq

end Surpyval.CopulasJoint

#print axioms Surpyval.CopulasJoint.amh_kinds
#print axioms Surpyval.CopulasJoint.amh_kinds_turned
