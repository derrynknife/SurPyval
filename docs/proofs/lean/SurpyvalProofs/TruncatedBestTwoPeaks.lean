import SurpyvalProofs.TruncatedBestTie

/-!
# Two entry ages: two peaks for the LogLogistic, Theorem 7e

`docs/proofs/truncated.rst`, Theorem 7e: ten units that entered at 10 and failed at 15, and one that entered at 1 and failed at 4.

The page shows a highest value inside each of two rectangles by a computation. Here it is shown without one: with the shape 3 the likelihood is below `0.35` at every scale (`barrier`), it is above
`0.35` at a member with the shape 2.75 and at one with the shape 6, and it ends below `0.35` on every way out (Theorem 1). So it has a highest value on each side of the shape 3, and that is a peak.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedBestTwoPeaks

open TruncatedDefinitions TruncatedLimits TruncatedLimitsWhole TruncatedLimitsReached TruncatedFour TruncatedLateRatio TruncatedBestLate

/-! ## A barrier between two peaks -/

section
variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- If no member with the shape `m` reaches `M`, and `B < M`, and a member on one side of `m` reaches it, there is a peak on that side (`s = 1` for the shapes above `m`, `s = -1` for those below). -/
lemma peak_beside {F : Family} (h : Late D) (hk : SomeKnown D) (ht : ¬∃ t : ℝ, Explains D t) {M m s : ℝ} (s0 : s ≠ 0) (hB : bestConstant D < M) (hm : ∀ b, F.law.lik D m b < M)
    {a0 b0 : ℝ} (h0 : 0 < a0) (hs : 0 ≤ s * (a0 - m)) (hM : M ≤ F.law.lik D a0 b0) :
    ∃ q : ℝ × ℝ, 0 < q.1 ∧ 0 < s * (q.1 - m) ∧ M ≤ F.law.lik D q.1 q.2 ∧ IsLocalMax (fun q : ℝ × ℝ => F.law.lik D q.1 q.2) q := by
  have hD := late_data h hk
  obtain ⟨hN, top⟩ := late_limit h hk ht
  have lev : LevAllowed F D := fun _ i y _ => by obtain ⟨l, p, -, -, -, hr, -⟩ := h i; rw [hr]; exact EReal.coe_lt_top y
  obtain ⟨u, A, R, u0, box⟩ := below_limits (M := M) F.usual (lev.ends.steepFalls F.tame hD) hD hN (by rw [top]; exact EReal.coe_lt_coe_iff.mpr hB)
  obtain ⟨K, hK⟩ : ∃ K : Set (ℝ × ℝ), K = (Icc u A ×ˢ Icc (-R) R) ∩ {q | 0 ≤ s * (q.1 - m)} := ⟨_, rfl⟩
  have comp : IsCompact K := hK ▸ (isCompact_Icc.prod isCompact_Icc).inter_right (isClosed_le continuous_const (continuous_const.mul (continuous_fst.sub continuous_const)))
  have mem : ∀ a b, 0 < a → 0 ≤ s * (a - m) → M ≤ F.law.lik D a b → (a, b) ∈ K := fun a b ha hs hM => by
    obtain ⟨k1, k2, k3⟩ := box a b ha hM
    rw [hK]
    exact ⟨⟨⟨k1, k2⟩, abs_le.mp k3⟩, hs⟩
  have pos : ∀ q ∈ K, 0 < q.1 ∧ 0 ≤ s * (q.1 - m) := fun q hq => by rw [hK] at hq; exact ⟨u0.trans_le hq.1.1.1, hq.2⟩
  have cont : ContinuousOn (fun q : ℝ × ℝ => F.law.lik D q.1 q.2) K := (continuousOn_lik F.law hD.legal).mono fun q hq => (pos q hq).1
  have m0 : (a0, b0) ∈ K := mem a0 b0 h0 hs hM
  obtain ⟨q, hq, top'⟩ := comp.exists_isMaxOn ⟨(a0, b0), m0⟩ cont
  have best : ∀ p : ℝ × ℝ, p ∈ K → F.law.lik D p.1 p.2 ≤ F.law.lik D q.1 q.2 := fun p hp => isMaxOn_iff.mp top' p hp
  have qM : M ≤ F.law.lik D q.1 q.2 := hM.trans (best (a0, b0) m0)
  have q0 : 0 < q.1 := (pos q hq).1
  have side : 0 < s * (q.1 - m) := by
    refine lt_of_le_of_ne (pos q hq).2 fun e => ?_
    rcases mul_eq_zero.mp e.symm with e | e
    · exact absurd e s0
    · rw [sub_eq_zero.mp e] at qM; exact absurd (hm q.2) (not_lt.mpr qM)
  refine ⟨q, q0, side, qM, ?_⟩
  have c1 : Continuous fun p : ℝ × ℝ => s * (p.1 - m) := continuous_const.mul (continuous_fst.sub continuous_const)
  have n1 : ∀ᶠ p : ℝ × ℝ in 𝓝 q, 0 < p.1 := (isOpen_lt continuous_const continuous_fst).mem_nhds q0
  have n2 : ∀ᶠ p : ℝ × ℝ in 𝓝 q, 0 < s * (p.1 - m) := (isOpen_lt continuous_const c1).mem_nhds side
  have near := n1.and n2
  filter_upwards [near] with p hp
  by_cases c : M ≤ F.law.lik D p.1 p.2
  · exact best p (mem p.1 p.2 hp.1 hp.2.le c)
  · exact (not_le.mp c).le.trans qM
end

/-! ## The data -/

/-- Ten units that entered at 10 and failed at 15, and one that entered at 1 and failed at 4, on the logs. -/
noncomputable def twoAges : Fin 2 → LineRow := ![⟨.at (log 15 : ℝ), (log 10 : ℝ), ⊤, 10⟩, ⟨.at (log 4 : ℝ), (log 1 : ℝ), ⊤, 1⟩]

lemma twoAges_late : Late twoAges := by
  intro i
  fin_cases i
  · exact ⟨log 10, log 15, log_lt_log (by norm_num) (by norm_num), by norm_num [twoAges], rfl, rfl, .inl rfl⟩
  · exact ⟨log 1, log 4, log_lt_log (by norm_num) (by norm_num), by norm_num [twoAges], rfl, rfl, .inl rfl⟩

lemma twoAges_known : SomeKnown twoAges := ⟨0, log 15, rfl⟩

lemma twoAges_apart : ¬∃ t : ℝ, Explains twoAges t := by
  rintro ⟨t, h1, h2⟩
  have e1 : ((log 15 : ℝ) : EReal) ≤ t := by
    refine le_trans ?_ ((le_iSup (fun i => insideStart (twoAges i)) 0).trans h1)
    have : (twoAges 0).l < (twoAges 0).starts := EReal.coe_lt_coe_iff.mpr (log_lt_log (by norm_num) (by norm_num))
    rw [insideStart, ite_eq_left this]; exact le_rfl
  have e2 : (t : EReal) ≤ ((log 4 : ℝ) : EReal) := by
    refine (h2.trans (iInf_le (fun i => insideEnd (twoAges i)) 1)).trans ?_
    have : (twoAges 1).stops < (twoAges 1).r := EReal.coe_lt_top _
    rw [insideEnd, ite_eq_left this]; exact le_rfl
  have := EReal.coe_le_coe_iff.mp (e1.trans e2)
  exact absurd this (not_le.mpr (log_lt_log (by norm_num) (by norm_num)))

/-- `B < log 0.35`. -/
lemma twoAges_flat : bestConstant twoAges < log (35 / 100) := by
  have f0 : failed (twoAges 0) = 10 := failed_at (p := log 15) rfl
  have f1 : failed (twoAges 1) = 1 := failed_at (p := log 4) rfl
  have w0 : watched (twoAges 0) = 10 * (log 15 - log 10) := rfl
  have w1 : watched (twoAges 1) = 1 * (log 4 - log 1) := rfl
  rw [bestConstant, Fin.sum_univ_two, Fin.sum_univ_two, f0, f1, w0, w1, log_one]
  have a1 : (1 : ℝ) / 3 ≤ log 15 - log 10 := by
    rw [← log_div (by norm_num) (by norm_num)]
    have := one_sub_inv_le_log_of_pos (show (0 : ℝ) < 15 / 10 by norm_num)
    norm_num at this ⊢; linarith
  have a2 : log 4 = 2 * log 2 := by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow]; norm_num
  have a3 := log_two_gt_d9
  have a4 := log_two_lt_d9
  have b1 : (4.7 : ℝ) ≤ 10 * (log 15 - log 10) + 1 * (log 4 - 0) := by rw [a2]; linarith
  have b2 : log ((10 + 1) / (10 * (log 15 - log 10) + 1 * (log 4 - 0))) ≤ log (2 * (1.18 : ℝ)) := by
    refine log_le_log (div_pos (by norm_num) (by linarith)) ?_
    rw [div_le_iff₀ (by linarith)]; linarith
  have b3 : log (2 * (1.18 : ℝ)) ≤ 0.6932 + 0.18 := by
    rw [log_mul (by norm_num) (by norm_num)]
    have := log_le_sub_one_of_pos (show (0 : ℝ) < 1.18 by norm_num)
    linarith
  have b4 : -(1.08 : ℝ) < log (35 / 100) := by
    have k : log (35 / 100 : ℝ) = log 1.4 - 2 * log 2 := by rw [← a2, ← log_div (by norm_num) (by norm_num)]; norm_num
    have := one_sub_inv_le_log_of_pos (show (0 : ℝ) < 1.4 / 1.19 by norm_num)
    have k2 : log (1.4 : ℝ) = log (1.4 / 1.19) + log 1.19 := by rw [← log_mul (by norm_num) (by norm_num)]; norm_num
    have := one_sub_inv_le_log_of_pos (show (0 : ℝ) < 1.19 by norm_num)
    rw [k, k2]; norm_num at *; linarith
  linarith

/-! ## The likelihood -/

/-- What a failure adds: with `p` and `l` the odds to have failed by the failure and by the entry. -/
noncomputable def val (p l : ℝ) : ℝ := p * (1 + l) / (1 + p) ^ 2

lemma val_pos {p l : ℝ} (hp : 0 < p) (hl : 0 < l) : 0 < val p l := by unfold val; positivity

lemma add_failure {a b y l n : ℝ} (ha : 0 < a) : logistic.add a b ⟨.at y, (l : ℝ), ⊤, n⟩ = n * log (a * val (exp (a * y + b)) (exp (a * l + b))) := by
  have e1 := exp_pos (a * y + b)
  have e2 := exp_pos (a * l + b)
  have d : logistic.dens a b y = a * (exp (a * y + b) / (1 + exp (a * y + b)) ^ 2) := by simp only [Law.dens, logistic, exp_neg]; field_simp; ring
  have c : logistic.chance a b l ⊤ = 1 / (1 + exp (a * l + b)) := by simp only [Law.chance, Law.upTo_top, Law.upTo_coe, logistic, exp_neg]; field_simp; ring
  simp only [Law.add, Law.seen]
  rw [d, c, ← log_div (by positivity) (by positivity)]
  congr 2; unfold val; field_simp

lemma lik_twoAges {a : ℝ} (ha : 0 < a) (b : ℝ) : logistic.lik twoAges a b =
    log ((a * val (exp (a * log 15 + b)) (exp (a * log 10 + b))) ^ 10 * (a * val (exp (a * log 4 + b)) (exp (a * log 1 + b)))) := by
  have p1 := mul_pos ha (val_pos (exp_pos (a * log 15 + b)) (exp_pos (a * log 10 + b)))
  have p2 := mul_pos ha (val_pos (exp_pos (a * log 4 + b)) (exp_pos (a * log 1 + b)))
  rw [log_mul (pow_pos p1 _).ne' p2.ne', log_pow, Law.lik, Fin.sum_univ_two]
  have := add_failure (b := b) (y := log 15) (l := log 10) (n := 10) ha
  have := add_failure (b := b) (y := log 4) (l := log 1) (n := 1) ha
  simp only [twoAges, Matrix.cons_val_zero, Matrix.cons_val_one]
  push_cast; linarith

/-! ## The shape 3 -/

/-- The two parts with the shape 3, by the odds `s` to have failed by 15. -/
noncomputable def near (s : ℝ) : ℝ := s * (1 + 8 / 27 * s) / (1 + s) ^ 2
noncomputable def far (s : ℝ) : ℝ := 64 / 3375 * s * (1 + s / 3375) / (1 + 64 / 3375 * s) ^ 2

lemma near_falls {u v : ℝ} (hu : 27 / 11 ≤ u) (huv : u ≤ v) : near v ≤ near u := by
  have u0 : 0 < u := by linarith
  have v0 := u0.trans_le huv
  unfold near
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have k : 27 + 8 * (u + v) ≤ 11 * (u * v) := by nlinarith [mul_nonneg (sub_nonneg.mpr hu) (sub_nonneg.mpr (hu.trans huv))]
  have e : u * (1 + 8 / 27 * u) * (1 + v) ^ 2 - v * (1 + 8 / 27 * v) * (1 + u) ^ 2 = (v - u) * (11 * (u * v) - 27 - 8 * (u + v)) / 27 := by ring
  have := mul_nonneg (sub_nonneg.mpr huv) (show 0 ≤ 11 * (u * v) - 27 - 8 * (u + v) by linarith)
  linarith

lemma near_top {s : ℝ} (hs : 0 < s) : near s ≤ near (27 / 11) := by
  unfold near
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [sq_nonneg (11 * s - 27)]

lemma far_top {s : ℝ} (hs : 0 < s) : far s ≤ 16 / 63 := by
  unfold far
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [sq_nonneg (31 * (64 / 3375 * s) - 32)]

lemma far_rises {u v : ℝ} (hu : 0 < u) (huv : u ≤ v) (hv : v ≤ 54) : far u ≤ far v := by
  unfold far
  have v0 := hu.trans_le huv
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have k : 62 * ((64 / 3375 * u) * (64 / 3375 * v)) ≤ 64 + 64 / 3375 * u + 64 / 3375 * v := by
    nlinarith [mul_nonneg (sub_nonneg.mpr (huv.trans hv)) (sub_nonneg.mpr hv), mul_pos hu v0]
  have e : 64 / 3375 * v * (1 + v / 3375) * (1 + 64 / 3375 * u) ^ 2 - 64 / 3375 * u * (1 + u / 3375) * (1 + 64 / 3375 * v) ^ 2 =
      (v - u) * (64 + 64 / 3375 * u + 64 / 3375 * v - 62 * ((64 / 3375 * u) * (64 / 3375 * v))) / 3375 := by ring
  have := mul_nonneg (sub_nonneg.mpr huv) (sub_nonneg.mpr k)
  linarith

lemma near_pos {s : ℝ} (hs : 0 < s) : 0 < near s := by unfold near; positivity
lemma far_pos {s : ℝ} (hs : 0 < s) : 0 < far s := by unfold far; positivity

/-- On a stretch from `u` to `v` the likelihood is not above the falling part at `u` times the rising part at `v`. -/
lemma stretch {u v s : ℝ} (hu : 27 / 11 ≤ u) (hv : v ≤ 54) (hc : 3 ^ 11 * near u ^ 10 * far v < 35 / 100) (h1 : u ≤ s) (h2 : s ≤ v) : 3 ^ 11 * near s ^ 10 * far s < 35 / 100 := by
  have s0 : 0 < s := by linarith
  refine lt_of_le_of_lt ?_ hc
  have a1 := pow_le_pow_left₀ (near_pos s0).le (near_falls hu h1) 10
  have a2 := far_rises s0 h2 hv
  exact mul_le_mul (mul_le_mul_of_nonneg_left a1 (by norm_num)) a2 (far_pos s0).le (by have := near_pos (show 0 < u by linarith); positivity)

/-- **With the shape 3 the likelihood is below 0.35** at every scale. -/
lemma below {s : ℝ} (hs : 0 < s) : 3 ^ 11 * near s ^ 10 * far s < 35 / 100 := by
  rcases le_total s 3 with h | h
  · refine lt_of_le_of_lt ?_ (show 3 ^ 11 * near (27 / 11) ^ 10 * far 3 < 35 / 100 by norm_num [near, far])
    exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (near_pos hs).le (near_top hs) 10) (by norm_num)) (far_rises hs h (by norm_num)) (far_pos hs).le (by norm_num [near])
  rcases le_total s (77/20) with h | h
  · exact stretch (u := 3) (v := 77/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (87/20) with h | h
  · exact stretch (u := 77/20) (v := 87/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (19/4) with h | h
  · exact stretch (u := 87/20) (v := 19/4) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (51/10) with h | h
  · exact stretch (u := 19/4) (v := 51/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (27/5) with h | h
  · exact stretch (u := 51/10) (v := 27/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (57/10) with h | h
  · exact stretch (u := 27/5) (v := 57/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (119/20) with h | h
  · exact stretch (u := 57/10) (v := 119/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (31/5) with h | h
  · exact stretch (u := 119/20) (v := 31/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (129/20) with h | h
  · exact stretch (u := 31/5) (v := 129/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (67/10) with h | h
  · exact stretch (u := 129/20) (v := 67/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (139/20) with h | h
  · exact stretch (u := 67/10) (v := 139/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (36/5) with h | h
  · exact stretch (u := 139/20) (v := 36/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (15/2) with h | h
  · exact stretch (u := 36/5) (v := 15/2) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (39/5) with h | h
  · exact stretch (u := 15/2) (v := 39/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (81/10) with h | h
  · exact stretch (u := 39/5) (v := 81/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (169/20) with h | h
  · exact stretch (u := 81/10) (v := 169/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (44/5) with h | h
  · exact stretch (u := 169/20) (v := 44/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (46/5) with h | h
  · exact stretch (u := 44/5) (v := 46/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (48/5) with h | h
  · exact stretch (u := 46/5) (v := 48/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (201/20) with h | h
  · exact stretch (u := 48/5) (v := 201/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (211/20) with h | h
  · exact stretch (u := 201/20) (v := 211/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (111/10) with h | h
  · exact stretch (u := 211/20) (v := 111/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (117/10) with h | h
  · exact stretch (u := 111/10) (v := 117/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (62/5) with h | h
  · exact stretch (u := 117/10) (v := 62/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (66/5) with h | h
  · exact stretch (u := 62/5) (v := 66/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (141/10) with h | h
  · exact stretch (u := 66/5) (v := 141/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (303/20) with h | h
  · exact stretch (u := 141/10) (v := 303/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (82/5) with h | h
  · exact stretch (u := 303/20) (v := 82/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (179/10) with h | h
  · exact stretch (u := 82/5) (v := 179/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (99/5) with h | h
  · exact stretch (u := 179/10) (v := 99/5) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (223/10) with h | h
  · exact stretch (u := 99/5) (v := 223/10) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (517/20) with h | h
  · exact stretch (u := 223/10) (v := 517/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  rcases le_total s (639/20) with h | h
  · exact stretch (u := 517/20) (v := 639/20) (by norm_num) (by norm_num) (by norm_num [near, far]) (by assumption) h
  refine lt_of_le_of_lt ?_ (show 3 ^ 11 * near (639 / 20) ^ 10 * (16 / 63) < 35 / 100 by norm_num [near])
  exact mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (near_pos hs).le (near_falls (by norm_num) h) 10) (by norm_num)) (far_top hs) (far_pos hs).le (by norm_num [near])

lemma barrier (b : ℝ) : logistic.lik twoAges 3 b < log (35 / 100) := by
  have e : ∀ t : ℝ, 0 < t → exp (3 * log t + b) = t ^ 3 * exp b := fun t ht => by rw [exp_add, show (3 : ℝ) * log t = (3 : ℕ) * log t by norm_num, exp_natCast_mul, exp_log ht]
  rw [lik_twoAges (by norm_num), e 15 (by norm_num), e 10 (by norm_num), e 4 (by norm_num), e 1 (by norm_num)]
  have p := exp_pos b
  have v1 := val_pos (show 0 < 15 ^ 3 * exp b by positivity) (show 0 < 10 ^ 3 * exp b by positivity)
  have v2 := val_pos (show 0 < 4 ^ 3 * exp b by positivity) (show 0 < 1 ^ 3 * exp b by positivity)
  refine log_lt_log (by positivity) (lt_of_eq_of_lt ?_ (below (show 0 < 3375 * exp b by positivity)))
  have k1 : val (15 ^ 3 * exp b) (10 ^ 3 * exp b) = near (3375 * exp b) := by unfold val near; ring_nf
  have k2 : val (4 ^ 3 * exp b) (1 ^ 3 * exp b) = far (3375 * exp b) := by unfold val far; ring_nf
  rw [k1, k2]; ring

/-! ## A member on each side -/

lemma high_six : log (35 / 100) < logistic.lik twoAges 6 (log (1376 / 10 ^ 10)) := by
  have e : ∀ t : ℝ, 0 < t → exp (6 * log t + log (1376 / 10 ^ 10)) = t ^ 6 * (1376 / 10 ^ 10) := fun t ht => by
    rw [exp_add, show (6 : ℝ) * log t = (6 : ℕ) * log t by norm_num, exp_natCast_mul, exp_log ht, exp_log (by norm_num)]
  rw [lik_twoAges (by norm_num), e 15 (by norm_num), e 10 (by norm_num), e 4 (by norm_num), e 1 (by norm_num)]
  exact log_lt_log (by norm_num) (by norm_num [val])

/-- `val` with its parts in between. -/
lemma val_ge {p l p1 p2 l1 : ℝ} (h1 : 0 < p1) (h2 : p1 ≤ p) (h3 : p ≤ p2) (h4 : 0 < l1) (h5 : l1 ≤ l) : p1 * (1 + l1) / (1 + p2) ^ 2 ≤ val p l := by
  have p0 := h1.trans_le h2
  have l0 := h4.trans_le h5
  unfold val
  exact div_le_div₀ (by positivity) (mul_le_mul h2 (by linarith) (by positivity) p0.le) (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) 2)

lemma high_low : log (35 / 100) < logistic.lik twoAges (11 / 4) (log (885 / 10 ^ 5)) := by
  have e : ∀ t : ℝ, exp (11 / 4 * log t + log (885 / 10 ^ 5)) = exp (11 / 4 * log t) * (885 / 10 ^ 5) := fun t => by rw [exp_add, exp_log (by norm_num)]
  have f : ∀ t : ℝ, 0 < t → exp (11 / 4 * log t) ^ 4 = t ^ 11 := fun t ht => by
    rw [← exp_natCast_mul, show ((4 : ℕ) : ℝ) * (11 / 4 * log t) = (11 : ℕ) * log t by push_cast; ring, exp_natCast_mul, exp_log ht]
  have up : ∀ t x : ℝ, 0 < t → 0 ≤ x → t ^ 11 ≤ x ^ 4 → exp (11 / 4 * log t) ≤ x := fun t x ht hx h => le_of_pow_le_pow_left₀ (n := 4) (by norm_num) hx (by rw [f t ht]; exact h)
  have dn : ∀ t x : ℝ, 0 < t → x ^ 4 ≤ t ^ 11 → x ≤ exp (11 / 4 * log t) := fun t x ht h => le_of_pow_le_pow_left₀ (n := 4) (by norm_num) (exp_pos _).le (by rw [f t ht]; exact h)
  have a1 := dn 15 (17149 / 10) (by norm_num) (by norm_num)
  have a2 := up 15 1715 (by norm_num) (by norm_num) (by norm_num)
  have a3 := dn 10 (5623 / 10) (by norm_num) (by norm_num)
  have a4 := dn 4 (4525 / 100) (by norm_num) (by norm_num)
  have a5 := up 4 (4526 / 100) (by norm_num) (by norm_num) (by norm_num)
  have a6 : exp (11 / 4 * log 1) = 1 := by simp
  have c0 : (0 : ℝ) ≤ 885 / 10 ^ 5 := by norm_num
  rw [lik_twoAges (by norm_num), e 15, e 10, e 4, e 1, a6]
  have v1 := val_ge (p := exp (11 / 4 * log 15) * (885 / 10 ^ 5)) (l := exp (11 / 4 * log 10) * (885 / 10 ^ 5)) (by norm_num) (mul_le_mul_of_nonneg_right a1 c0) (mul_le_mul_of_nonneg_right a2 c0) (by norm_num) (mul_le_mul_of_nonneg_right a3 c0)
  have v2 := val_ge (p := exp (11 / 4 * log 4) * (885 / 10 ^ 5)) (l := 1 * (885 / 10 ^ 5)) (by norm_num) (mul_le_mul_of_nonneg_right a4 c0) (mul_le_mul_of_nonneg_right a5 c0) (by norm_num) le_rfl
  refine log_lt_log (by norm_num) (lt_of_lt_of_le ?_ (mul_le_mul (pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left v1 (by norm_num : (0 : ℝ) ≤ 11 / 4)) 10) (mul_le_mul_of_nonneg_left v2 (by norm_num : (0 : ℝ) ≤ 11 / 4)) (by positivity)
    (pow_nonneg (mul_nonneg (by norm_num) (val_pos (by positivity) (by positivity)).le) _)))
  norm_num

/-- **Theorem 7e** of truncated.rst. For the LogLogistic (the Logistic on the logs), ten units that entered at 10 and failed at 15 and one that entered at 1 and failed at 4: the log-likelihood has two
peaks, one with a shape below 3 and one with a shape above 3. Both are above `log 0.35`, and every member with the shape 3 is below that. -/
theorem logistic_two_peaks : ∃ q1 q2 : ℝ × ℝ, 0 < q1.1 ∧ q1.1 < 3 ∧ 3 < q2.1 ∧
    IsLocalMax (fun q : ℝ × ℝ => logistic.lik twoAges q.1 q.2) q1 ∧ IsLocalMax (fun q : ℝ × ℝ => logistic.lik twoAges q.1 q.2) q2 ∧
    log (35 / 100) ≤ logistic.lik twoAges q1.1 q1.2 ∧ log (35 / 100) ≤ logistic.lik twoAges q2.1 q2.2 ∧ ∀ b, logistic.lik twoAges 3 b < log (35 / 100) := by
  obtain ⟨q1, a1, a2, a3, a4⟩ := peak_beside (F := .logistic) (s := -1) twoAges_late twoAges_known twoAges_apart (by norm_num) twoAges_flat barrier (by norm_num) (by norm_num) high_low.le
  obtain ⟨q2, b1, b2, b3, b4⟩ := peak_beside (F := .logistic) (s := 1) twoAges_late twoAges_known twoAges_apart (by norm_num) twoAges_flat barrier (by norm_num) (by norm_num) high_six.le
  exact ⟨q1, q2, a1, by linarith, by linarith, a4, b4, a3, b3, barrier⟩

end Surpyval.TruncatedBestTwoPeaks

#print axioms Surpyval.TruncatedBestTwoPeaks.logistic_two_peaks
