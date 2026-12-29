import SurpyvalProofs.RepairBest

/-!
# Imperfect repair: ARA has a best answer exactly when (`docs/proofs/repair.rst`, Theorems 3 and 18)

`best_on` is the harder half of Theorem 3 on any closed and bounded set of repairs, which Theorems 4 and 5 use too.
`repair_ara_weibull` and `repair_ara_rayleigh` are the theorem; `repair_exponential` is Theorem 18.
-/

open Finset Real

namespace Surpyval.RepairAra

open RepairAges RepairRows Rows RepairBest

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : Rows ι p}

/-! ## A large shape -/

/-- By how much the ages at `q` miss what `e` says: at the failures either way, at the other rows upwards. -/
noncomputable def missed (S : Rows ι p) (q : ℝ) (e : ℝ × (Fin p → ℝ)) : ℝ :=
  ∑ r, ((if S.fail r then |log (S.u r q) - eta S e r| else 0) + max (log (S.u r q) - eta S e r) 0)

omit [Fintype ι] in
lemma missed_term_nonneg (q : ℝ) (e : ℝ × (Fin p → ℝ)) (r : ι) :
    0 ≤ (if S.fail r then |log (S.u r q) - eta S e r| else 0) + max (log (S.u r q) - eta S e r) 0 :=
  add_nonneg (by split_ifs <;> simp) (le_max_right _ _)

lemma missed_pos {q : ℝ} (h1 : ¬S.OneAge q) (e : ℝ × (Fin p → ℝ)) : 0 < missed S q e := by
  refine lt_of_le_of_ne (sum_nonneg fun r _ => missed_term_nonneg q e r) fun e0 => ?_
  have each := (sum_eq_zero_iff_of_nonneg fun r _ => missed_term_nonneg (S := S) q e r).1 e0.symm
  refine h1 ⟨e, fun r hf => ?_, fun r => ?_⟩
  · have h1 := each r (mem_univ r)
    rw [ite_eq_left hf] at h1
    exact sub_eq_zero.1 (abs_nonpos_iff.1 (by linarith [le_max_right (log (S.u r q) - eta S e r) 0]))
  · have h1 := each r (mem_univ r)
    have h2 : 0 ≤ (if S.fail r then |log (S.u r q) - eta S e r| else 0) := by split_ifs <;> simp
    linarith [le_max_left (log (S.u r q) - eta S e r) 0]

lemma felt_neg_le {q U : ℝ} (hU : ∀ r, |log (S.u r q)| ≤ U) (e : ℝ × (Fin p → ℝ)) :
    felt S (-e) ≤ missed S q e + Fintype.card ι * (2 * U) := by
  rw [missed, ← nsmul_eq_mul, ← card_univ, ← sum_const, ← sum_add_distrib, felt]
  refine sum_le_sum fun r _ => ?_
  have h1 := abs_le.1 (hU r)
  have h2 : max (eta S (-e) r) 0 ≤ max (log (S.u r q) - eta S e r) 0 + U := by
    rw [eta_neg]
    refine max_le ?_ (add_nonneg (le_max_right _ _) (by linarith))
    linarith [le_max_left (log (S.u r q) - eta S e r) 0]
  by_cases hf : S.fail r = true
  · rw [ite_eq_left hf, ite_eq_left hf, eta_neg, abs_neg]
    rw [eta_neg] at h2
    have h3 : |eta S e r| ≤ |log (S.u r q) - eta S e r| + |log (S.u r q)| := by
      have := abs_sub (log (S.u r q)) (log (S.u r q) - eta S e r)
      simp only [sub_sub_cancel] at this
      linarith
    linarith [hU r]
  · rw [ite_eq_right hf, ite_eq_right hf]
    linarith [(abs_nonneg _).trans (hU r)]

/-- **Theorem 3 of repair.rst, a large shape**: if one age explains the data at no `q` of a closed and bounded set, then every
`q` and every `e` miss by some one number or more. -/
lemma exists_missed (h : S.Legal) (ht : ¬S.Tied) (hs : ¬S.Separates) {K : Set ℝ} (hK : IsCompact K) (hK0 : ∀ q ∈ K, 0 ≤ q)
    (h1 : ∀ q ∈ K, ¬S.OneAge q) : ∃ c > 0, ∀ q ∈ K, ∀ e, c ≤ missed S q e := by
  obtain ⟨U, hU0, hU⟩ := exists_log_bound h ht hK hK0
  obtain ⟨κ, hκ, hfar⟩ := exists_felt h hs
  set R := (1 + Fintype.card ι * (2 * U)) / κ
  have hc : ContinuousOn (fun P : ℝ × (ℝ × (Fin p → ℝ)) => missed S P.1 P.2) (K ×ˢ Metric.closedBall 0 R) := by
    unfold missed
    refine continuousOn_finsetSum _ fun r _ => ?_
    have hw : ContinuousOn (fun P : ℝ × (ℝ × (Fin p → ℝ)) => log (S.u r P.1) - eta S P.2 r) (K ×ˢ Metric.closedBall 0 R) := by
      refine ContinuousOn.sub (fun P hP => ?_) ((continuous_eta r).comp continuous_snd).continuousOn
      exact (((h.continuous_u r).continuousAt.comp continuousAt_fst).log
        (h.u_pos (h.x_pos ht r) (hK0 _ hP.1)).ne').continuousWithinAt
    have hf : ContinuousOn (fun P : ℝ × (ℝ × (Fin p → ℝ)) => if S.fail r then |log (S.u r P.1) - eta S P.2 r| else 0)
        (K ×ˢ Metric.closedBall 0 R) := by
      cases S.fail r
      · simpa using continuousOn_const
      · simpa using hw.abs
    exact hf.add (hw.sup continuousOn_const)
  rcases (K ×ˢ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R).eq_empty_or_nonempty with he | hne
  · refine ⟨1, one_pos, fun q hq e => ?_⟩
    have : (q, (0 : ℝ × (Fin p → ℝ))) ∈ K ×ˢ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R :=
      ⟨hq, Metric.mem_closedBall_self (by positivity)⟩
    rw [he] at this
    exact absurd this (Set.notMem_empty _)
  · obtain ⟨P, hP, hmin⟩ := (hK.prod (isCompact_closedBall _ _)).exists_isMinOn hne hc
    refine ⟨min 1 (missed S P.1 P.2), lt_min one_pos (missed_pos (h1 _ hP.1) _), fun q hq e => ?_⟩
    by_cases hR : ‖e‖ ≤ R
    · exact (min_le_right _ _).trans (isMinOn_iff.1 hmin (q, e) (Set.mk_mem_prod hq (by simpa using hR)))
    · refine (min_le_left _ _).trans ?_
      have h2 := hfar (-e)
      have h3 := felt_neg_le (hU q hq) e
      rw [norm_neg] at h2
      have h4 : κ * R < κ * ‖e‖ := mul_lt_mul_of_pos_left (not_le.1 hR) hκ
      have h5 : κ * R = 1 + Fintype.card ι * (2 * U) := by simp only [R]; field_simp
      linarith

lemma three_sub_mul_exp_le {j : ℝ} (hj : 0 < j) (s : ℝ) : s - j * exp s ≤ -(2 * s) + 3 * (-log (j / 3) - 1) := by
  have := sub_mul_exp_le (show 0 < j / 3 by positivity) s
  linarith

/-- The parameters at a shape `b` for which the page writes `η = log b - b y`, with `y` the `η` of `e`. -/
noncomputable def gathered (b : ℝ) (e : ℝ × (Fin p → ℝ)) : ℝ × (Fin p → ℝ) := (log b, 0) + (-b) • e

omit [Fintype ι] in
lemma eta_gathered (b : ℝ) (e : ℝ × (Fin p → ℝ)) (r : ι) : eta S (gathered b e) r = log b - b * eta S e r := by
  rw [gathered, eta_add, eta_smul, eta_const]; ring

lemma exists_gathered {b : ℝ} (hb : 0 < b) (θ : ℝ × (Fin p → ℝ)) : ∃ e, θ = gathered b e := by
  refine ⟨(b⁻¹) • ((log b, 0) - θ), ?_⟩
  rw [gathered, smul_smul, neg_mul, mul_inv_cancel₀ hb.ne', neg_one_smul]
  abel

/-- **Theorem 3 of repair.rst, a large shape**: the likelihood is at most `N log b - c b + C`, for some `c > 0`. -/
lemma large_shape (h : S.Legal) (ht : ¬S.Tied) (hs : ¬S.Separates) {K : Set ℝ} (hK : IsCompact K) (hK0 : ∀ q ∈ K, 0 ≤ q)
    (h1 : ∀ q ∈ K, ¬S.OneAge q) : ∃ c > 0, ∃ C, ∀ q ∈ K, ∀ b, 1 ≤ b → ∀ θ, S.logLik q b θ ≤ fails S * log b - c * b + C := by
  obtain ⟨c, hc, hmiss⟩ := exists_missed h ht hs hK hK0 h1
  obtain ⟨U, hU0, hU⟩ := exists_log_bound h ht hK hK0
  obtain ⟨V, hV1, hV⟩ := exists_age_bound h hK hK0
  obtain ⟨r₀, -⟩ := h.some_fail
  obtain ⟨ξ, hξ0, hξ⟩ : ∃ ξ > 0, ∀ r, ξ ≤ S.x r := by
    have : Nonempty ι := ⟨r₀⟩
    obtain ⟨r, hr⟩ := Finite.exists_min S.x
    exact ⟨_, h.x_pos ht r, hr⟩
  have hV0 : 0 < V := by linarith
  set δ := ξ / V
  have hδ : 0 < δ := by positivity
  set C := |3 * (-log (δ / 3) - 1)| + |(-log δ - 1)| + U
  refine ⟨c, hc, Fintype.card ι * C, fun q hq b hb θ => ?_⟩
  have hb0 : 0 < b := by linarith
  obtain ⟨e, rfl⟩ := exists_gathered hb0 θ
  have hq0 := hK0 q hq
  have row : ∀ r, term S q b (gathered b e) r ≤ (if S.fail r then log b else 0) -
      b * ((if S.fail r then |log (S.u r q) - eta S e r| else 0) + max (log (S.u r q) - eta S e r) 0) + C := fun r => by
    have hu := h.u_pos (h.x_pos ht r) hq0
    have hlog := abs_le.1 (hU q hq r)
    -- the integral of the row, over the scale, has a floor
    have hJ : δ * exp (b * (log (S.u r q) - eta S e r)) ≤ exp (eta S (gathered b e) r) * S.J r q b := by
      have e1 : exp (eta S (gathered b e) r) * S.J r q b = exp (-(b * eta S e r)) * (S.u r q ^ b - S.v r q ^ b) := by
        rw [eta_gathered, Rows.J, sub_eq_add_neg, exp_add, exp_log hb0]; field_simp
      have e2 : exp (b * (log (S.u r q) - eta S e r)) = exp (-(b * eta S e r)) * S.u r q ^ b := by
        rw [rpow_def_of_pos hu, ← exp_add]; congr 1; ring
      rw [e1, e2, mul_left_comm]
      refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
      -- `1 - (v / u) ^ b ≥ x / u`
      have hv0 := h.v_nonneg r hq0
      have hvu := h.v_le_u r q
      have h2 : (S.v r q / S.u r q) ^ b ≤ S.v r q / S.u r q := by
        have h3 : S.v r q / S.u r q ≤ 1 := (div_le_one hu).2 hvu
        rcases hv0.eq_or_lt with h4 | h4
        · rw [← h4, zero_div, zero_rpow hb0.ne']
        · calc _ ≤ (S.v r q / S.u r q) ^ (1 : ℝ) := rpow_le_rpow_of_exponent_ge (by positivity) h3 hb
            _ = _ := rpow_one _
      rw [div_rpow hv0 hu.le, div_le_iff₀ (rpow_pos_of_pos hu b)] at h2
      have h5 : δ ≤ S.x r / S.u r q := div_le_div₀ (h.x_nonneg r) (hξ r) hu (hV q hq r)
      have h6 : S.x r / S.u r q = 1 - S.v r q / S.u r q := by
        rw [eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq hu.ne', Rows.u, add_comm]
      have := mul_le_mul_of_nonneg_right h5 (rpow_pos_of_pos hu b).le
      rw [h6, sub_mul, one_mul] at this
      linarith
    set w := log (S.u r q) - eta S e r
    by_cases hf : S.fail r = true
    · rw [term, ite_eq_left hf, ite_eq_left hf, ite_eq_left hf]
      have e3 : eta S (gathered b e) r + (b - 1) * log (S.u r q) = log b + b * w - log (S.u r q) := by
        rw [eta_gathered]; simp only [w]; ring
      rw [e3]
      rcases le_total 0 w with h0 | h0
      · rw [abs_of_nonneg h0, max_eq_left h0]
        have := three_sub_mul_exp_le hδ (b * w)
        simp only [C]
        linarith [le_abs_self (3 * (-log (δ / 3) - 1)), abs_nonneg (-log δ - 1)]
      · rw [abs_of_nonpos h0, max_eq_right h0]
        have := mul_pos hδ (exp_pos (b * w))
        simp only [C]
        linarith [abs_nonneg (3 * (-log (δ / 3) - 1)), abs_nonneg (-log δ - 1)]
    · rw [term, ite_eq_right hf, ite_eq_right hf, ite_eq_right hf]
      simp only [C]
      rcases le_total 0 w with h0 | h0
      · rw [max_eq_left h0]
        have := neg_mul_exp_le hδ (b * w)
        linarith [le_abs_self (-log δ - 1), abs_nonneg (3 * (-log (δ / 3) - 1))]
      · rw [max_eq_right h0]
        have := mul_pos hδ (exp_pos (b * w))
        linarith [abs_nonneg (3 * (-log (δ / 3) - 1)), abs_nonneg (-log δ - 1)]
  calc S.logLik q b (gathered b e) ≤ ∑ r, ((if S.fail r then log b else 0) -
      b * ((if S.fail r then |log (S.u r q) - eta S e r| else 0) + max (log (S.u r q) - eta S e r) 0) + C) := by
        rw [logLik_eq]; exact sum_le_sum fun r _ => row r
    _ = fails S * log b - b * missed S q e + Fintype.card ι * C := by
        rw [sum_add_distrib, sum_sub_distrib, sum_fail_const, ← mul_sum, sum_const, card_univ, nsmul_eq_mul, missed]
    _ ≤ _ := by linarith [mul_le_mul_of_nonneg_left (hmiss q hq e) hb0.le, mul_comm c b]

/-! ## There is a best answer -/

/-- The likelihood is continuous where no failure is at the age 0. -/
lemma continuousOn_logLik (h : S.Legal) :
    ContinuousOn (fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => S.logLik P.1 P.2.1 P.2.2)
      {P | 0 < P.2.1 ∧ ∀ r, S.fail r = true → 0 < S.u r P.1} := by
  have c1 : ∀ r, Continuous fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => eta S P.2.2 r := fun r => by unfold eta; fun_prop
  have c2 : ∀ r, Continuous fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => S.u r P.1 := fun r => (h.continuous_u r).comp continuous_fst
  have c3 : ∀ r, ContinuousOn (fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => S.J r P.1 P.2.1) {P | 0 < P.2.1} := fun r =>
    ContinuousOn.comp (g := fun P : ℝ × ℝ => S.J r P.1 P.2) (h.continuousOn_J r)
      (f := fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => (P.1, P.2.1)) (by fun_prop) fun P hP => ⟨Set.mem_univ _, hP⟩
  unfold Rows.logLik
  refine ContinuousOn.sub (continuousOn_finsetSum _ fun r _ => ?_) (continuousOn_finsetSum _ fun r _ => ?_)
  · cases hf : S.fail r
    · simpa using continuousOn_const
    · have c4 : ContinuousOn (fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => log (S.u r P.1))
          {P | 0 < P.2.1 ∧ ∀ r, S.fail r = true → 0 < S.u r P.1} := (c2 r).continuousOn.log fun P hP => (hP.2 r hf).ne'
      have c5 : Continuous fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => P.2.1 - 1 := by fun_prop
      have c6 := (c1 r).continuousOn.add (c5.continuousOn.mul c4)
      simp only [if_true]
      exact c6
  · exact (c1 r).rexp.continuousOn.mul ((c3 r).mono fun P hP => hP.1)

/-- **Theorem 3** of repair.rst, the three conditions are enough, on any closed and bounded set of repairs: all points as good as
`M` are in a closed and bounded part of the parameters. -/
theorem repair_bounded_on (h : S.Legal) (ht : ¬S.Tied) (hs : ¬S.Separates) {K : Set ℝ} (hK : IsCompact K) (hK0 : ∀ q ∈ K, 0 ≤ q)
    (h1 : ∀ q ∈ K, ¬S.OneAge q) (M : ℝ) : ∃ b₀ > 0, ∃ b₁ R, ∀ q ∈ K, ∀ b, 0 < b → ∀ θ, M ≤ S.logLik q b θ →
      b₀ ≤ b ∧ b ≤ b₁ ∧ ‖θ‖ ≤ R := by
  obtain ⟨C, hC⟩ := small_shape h ht hK hK0
  obtain ⟨c, hc, D, hD⟩ := large_shape h ht hs hK hK0 h1
  have hN : (0 : ℝ) < fails S := by exact_mod_cast fails_pos h
  set b₀ := min 1 (exp ((M - C) / fails S))
  set b₁ := max 1 ((fails S * (-log (c / (2 * fails S)) - 1) + D - M) / (c / 2))
  have hb₀ : 0 < b₀ := lt_min one_pos (exp_pos _)
  have low : ∀ q ∈ K, ∀ b, 0 < b → ∀ θ, M ≤ S.logLik q b θ → b₀ ≤ b := fun q hq b hb θ hM => by
    rcases le_total b 1 with h2 | h2
    · refine (min_le_right _ _).trans ?_
      rw [← le_log_iff_exp_le hb, div_le_iff₀ hN]
      linarith [hC q hq b hb h2 θ, mul_comm (log b) (fails S : ℝ)]
    · exact (min_le_left _ _).trans h2
  have high : ∀ q ∈ K, ∀ b, 0 < b → ∀ θ, M ≤ S.logLik q b θ → b ≤ b₁ := fun q hq b hb θ hM => by
    rcases le_total b 1 with h2 | h2
    · exact h2.trans (le_max_left _ _)
    · refine le_trans ?_ (le_max_right _ _)
      rw [le_div_iff₀ (by positivity)]
      have h3 := sub_mul_exp_le (show 0 < c / (2 * fails S) by positivity) (log b)
      rw [exp_log hb] at h3
      have h4 := mul_le_mul_of_nonneg_left h3 hN.le
      have h5 : (fails S : ℝ) * (log b - c / (2 * fails S) * b) = fails S * log b - c / 2 * b := by field_simp
      linarith [hD q hq b h2 θ]
  obtain ⟨U, hU0, hU⟩ := exists_log_bound h ht hK hK0
  -- in the middle
  set Q := K ×ˢ Set.Icc b₀ b₁
  have hQ : ∀ P ∈ Q, 0 ≤ P.1 ∧ 0 < P.2 := fun P hP => ⟨hK0 _ hP.1, hb₀.trans_le hP.2.1⟩
  have hQc : IsCompact Q := hK.prod isCompact_Icc
  have hj : ∀ r, ∃ j > 0, ∀ P ∈ Q, j ≤ S.J r P.1 P.2 := fun r => by
    rcases Q.eq_empty_or_nonempty with he | hne
    · exact ⟨1, one_pos, fun P hP => absurd (he ▸ hP) (Set.notMem_empty _)⟩
    · obtain ⟨P, hP, hmin⟩ := hQc.exists_isMinOn hne ((h.continuousOn_J r).mono fun P hP => ⟨Set.mem_univ _, (hQ P hP).2⟩)
      exact ⟨_, h.J_pos (h.x_pos ht r) (hQ P hP).1 (hQ P hP).2, fun P' hP' => hmin hP'⟩
  choose j hj0 hj using hj
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  obtain ⟨r₁, hr₁⟩ := Finite.exists_min j
  obtain ⟨R, hR⟩ := middle_shape h hs hQ (hj0 r₁) (fun P hP r _ => (hr₁ r).trans (hj r P hP)) (C₀ := (b₁ + 1) * U)
    (fun P hP r _ => by
      have h2 := hU _ hP.1 r
      have h3 : |P.2 - 1| ≤ b₁ + 1 := abs_le.2 ⟨by linarith [(hQ P hP).2, hP.2.2], by linarith [hP.2.2]⟩
      calc _ ≤ |(P.2 - 1) * log (S.u r P.1)| := le_abs_self _
        _ = |P.2 - 1| * |log (S.u r P.1)| := abs_mul _ _
        _ ≤ _ := mul_le_mul h3 h2 (abs_nonneg _) ((abs_nonneg _).trans h3)) M
  exact ⟨b₀, hb₀, b₁, R, fun q hq b hb θ hM => ⟨low q hq b hb θ hM, high q hq b hb θ hM,
    hR (q, b) ⟨hq, low q hq b hb θ hM, high q hq b hb θ hM⟩ θ hM⟩⟩

lemma dom_of_untied (h : S.Legal) (ht : ¬S.Tied) {K B : Set ℝ} (hK0 : ∀ q ∈ K, 0 ≤ q) {P : ℝ × ℝ × (ℝ × (Fin p → ℝ))} :
    P ∈ S.Dom K B ↔ P.1 ∈ K ∧ P.2.1 ∈ B :=
  ⟨fun hP => ⟨hP.1, hP.2.1⟩, fun hP => ⟨hP.1, hP.2, Or.inr fun r _ => h.u_pos (h.x_pos ht r) (hK0 _ hP.1)⟩⟩

/-- **Theorem 3** of repair.rst, the three conditions are enough, on any closed and bounded set of repairs. -/
theorem best_on (h : S.Legal) (ht : ¬S.Tied) (hs : ¬S.Separates) {K : Set ℝ} (hK : IsCompact K) (hne : K.Nonempty)
    (hK0 : ∀ q ∈ K, 0 ≤ q) (h1 : ∀ q ∈ K, ¬S.OneAge q) : S.HasBest K (Set.Ioi 0) := by
  obtain ⟨q₀, hq₀⟩ := hne
  obtain ⟨b₀, hb₀, b₁, R, hb⟩ := repair_bounded_on h ht hs hK hK0 h1 (S.logLik q₀ 1 0)
  obtain ⟨h2, h3, h4⟩ := hb q₀ hq₀ 1 one_pos 0 le_rfl
  have hC : IsCompact (K ×ˢ (Set.Icc b₀ b₁ ×ˢ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R)) :=
    hK.prod (isCompact_Icc.prod (isCompact_closedBall _ _))
  obtain ⟨P, hP, hmax⟩ := hC.exists_isMaxOn ⟨(q₀, 1, 0), hq₀, ⟨h2, h3⟩, by simpa using h4⟩
    ((continuousOn_logLik h).mono fun P hP => ⟨hb₀.trans_le hP.2.1.1, fun r _ => h.u_pos (h.x_pos ht r) (hK0 _ hP.1)⟩)
  refine ⟨P, (dom_of_untied h ht hK0).2 ⟨hP.1, hb₀.trans_le hP.2.1.1⟩, fun P' hP' => ?_⟩
  obtain ⟨hq, hb'⟩ := (dom_of_untied h ht hK0).1 hP'
  have h5 : S.logLik q₀ 1 0 ≤ S.logLik P.1 P.2.1 P.2.2 :=
    isMaxOn_iff.1 hmax (q₀, 1, 0) (Set.mk_mem_prod hq₀ (Set.mk_mem_prod ⟨h2, h3⟩ (by simpa using h4)))
  rcases le_total (S.logLik q₀ 1 0) (S.logLik P'.1 P'.2.1 P'.2.2) with h6 | h6
  · obtain ⟨h7, h8, h9⟩ := hb _ hq _ hb' _ h6
    exact isMaxOn_iff.1 hmax P' ⟨hq, ⟨h7, h8⟩, by simpa using h9⟩
  · exact h6.trans h5

end Surpyval.RepairAra
