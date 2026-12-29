import SurpyvalProofs.RepairAra
import SurpyvalProofs.GeneralBest

/-!
# Imperfect repair: when there is no best answer, and Theorems 3 and 18 (`docs/proofs/repair.rst`)

`no_best_of_separates`, `no_ceiling_of_tied`, `no_ceiling_of_oneAge`: each condition of Theorem 3 is needed, on any set of
repairs. Then `repair_ara_weibull` and `repair_ara_rayleigh` (**Theorem 3**) and `repair_exponential` (**Theorem 18**), of the
rows of items.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairNone

open RepairAges RepairRows Rows RepairBest RepairAra

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : Rows ι p}

/-- **Theorem 3** of repair.rst, condition 2 is needed: if the covariates separate, every point has one above it. -/
theorem no_best_of_separates (h : S.Legal) {K B : Set ℝ} (hK0 : ∀ q ∈ K, 0 ≤ q) (hB : ∀ b ∈ B, 0 < b) (hs : S.Separates) :
    ¬S.HasBest K B := by
  rintro ⟨⟨q, b, θ⟩, hP, hbest⟩
  obtain ⟨θ', h0, hle, r₁, hr₁⟩ := hs
  have hq := hK0 q hP.1
  have hb := hB b hP.2.1
  refine absurd (hbest (q, b, θ + θ') ⟨hP.1, hP.2.1, hP.2.2⟩) (not_le.2 ?_)
  simp only [Rows.logLik]
  have e1 : (∑ r, if S.fail r then eta S (θ + θ') r + (b - 1) * log (S.u r q) else 0) =
      ∑ r, if S.fail r then eta S θ r + (b - 1) * log (S.u r q) else 0 := sum_congr rfl fun r _ => by
    split_ifs with hf
    · rw [eta_add, h0 r hf, add_zero]
    · rfl
  rw [e1]
  refine sub_lt_sub_left (sum_lt_sum (fun r _ => ?_) ⟨r₁, mem_univ _, ?_⟩) _
  · refine mul_le_mul_of_nonneg_right (exp_le_exp.2 ?_) (h.J_nonneg r hq hb)
    rw [eta_add]; linarith [hle r]
  · have hf : S.fail r₁ = false := by
      cases hf : S.fail r₁
      · rfl
      · exact absurd (h0 r₁ hf) hr₁.ne
    refine mul_lt_mul_of_pos_right (exp_lt_exp.2 ?_) (h.J_pos (h.running r₁ hf) hq hb)
    rw [eta_add]; linarith

/-- **Theorem 3** of repair.rst, condition 3 is needed: if one age explains the data at a `q` at which no failure is at the age 0,
the likelihood has no upper limit there. -/
theorem no_ceiling_of_oneAge (h : S.Legal) {q : ℝ} (hq : 0 ≤ q) (hu : ∀ r, S.fail r = true → 0 < S.u r q) (h1 : S.OneAge q)
    (M : ℝ) : ∃ b, 1 ≤ b ∧ ∃ θ, M < S.logLik q b θ := by
  obtain ⟨e, h2, h3⟩ := h1
  have hN : (0 : ℝ) < fails S := by exact_mod_cast fails_pos h
  set C := (∑ r, if S.fail r then log (S.u r q) else 0) + Fintype.card ι
  have low : ∀ b, 1 ≤ b → fails S * log b - C ≤ S.logLik q b (gathered b e) := fun b hb => by
    have hb0 : 0 < b := by linarith
    have e1 : (∑ r, if S.fail r then eta S (gathered b e) r + (b - 1) * log (S.u r q) else 0) =
        fails S * log b - ∑ r, if S.fail r then log (S.u r q) else 0 := by
      rw [← sum_fail_const, ← sum_sub_distrib]
      refine sum_congr rfl fun r _ => ?_
      split_ifs with hf
      · rw [eta_gathered, h2 r hf]; ring
      · simp
    have e2 : ∑ r, exp (eta S (gathered b e) r) * S.J r q b ≤ Fintype.card ι := by
      have : ∀ r ∈ (univ : Finset ι), exp (eta S (gathered b e) r) * S.J r q b ≤ 1 := fun r _ => by
        have hur : 0 < S.u r q := by
          cases hf : S.fail r
          · exact h.u_pos (h.running r hf) hq
          · exact hu r hf
        have e3 : exp (eta S (gathered b e) r) * S.J r q b = exp (-(b * eta S e r)) * (S.u r q ^ b - S.v r q ^ b) := by
          rw [eta_gathered, Rows.J, sub_eq_add_neg, exp_add, exp_log hb0]; field_simp
        have e4 : exp (-(b * eta S e r)) * S.u r q ^ b ≤ 1 := by
          rw [rpow_def_of_pos hur, ← exp_add, exp_le_one_iff]
          have := mul_le_mul_of_nonneg_left (h3 r) hb0.le
          linarith
        rw [e3, mul_sub]
        linarith [mul_nonneg (exp_pos (-(b * eta S e r))).le (rpow_nonneg (h.v_nonneg r hq) b)]
      simpa using sum_le_card_nsmul _ _ 1 this
    rw [Rows.logLik, e1]
    simp only [C]
    linarith
  obtain ⟨b, hb1, hb⟩ := ((eventually_ge_atTop (1 : ℝ)).and
    ((tendsto_log_atTop.const_mul_atTop hN).eventually_gt_atTop (M + C))).exists
  exact ⟨b, hb1, gathered b e, by linarith [low b hb1]⟩

/-- **Theorem 3** of repair.rst, condition 1 is needed: with a tied failure the likelihood has no upper limit, at the shape 1/2 and as
the repair becomes perfect. -/
theorem no_ceiling_of_tied (h : S.Legal) (ht : S.Tied) (M : ℝ) : ∀ᶠ q in 𝓝[>] 0, M < S.logLik q (1 / 2) 0 := by
  obtain ⟨s, hs, hx⟩ := ht
  have hds : 0 < S.d s := Nat.pos_of_ne_zero fun e => by
    have := h.first_pos s
    rw [(h.start s e).1, hx] at this
    exact lt_irrefl _ this
  have hvs := (h.later s hds).1
  obtain ⟨V, hV1, hV⟩ := exists_age_bound h (isCompact_Icc (a := (0 : ℝ)) (b := 1)) fun q hq => hq.1
  -- the failure that is tied
  have key : Tendsto (fun q => -(1 / 2) * log (S.u s q)) (𝓝[>] 0) atTop := by
    have h1 : Tendsto (S.u s) (𝓝[>] 0) (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, eventually_nhdsWithin_of_forall fun q hq => ?_⟩
      · have := (h.continuous_u s).tendsto 0
        rw [Rows.u, h.v_zero, hx, add_zero] at this
        exact this.mono_left nhdsWithin_le_nhds
      · show 0 < S.v s q + S.x s
        rw [hx, add_zero]; exact hvs.pos hds hq
    exact (tendsto_log_nhdsGT_zero.comp h1).const_mul_atBot_of_neg (by norm_num)
  set C := Fintype.card ι * (1 / 2 * log V) + Fintype.card ι * (2 * V ^ (1 / 2 : ℝ))
  filter_upwards [key.eventually_gt_atTop (M + C), Ioc_mem_nhdsGT one_pos] with q hq hq1
  have hq0 : 0 < q := hq1.1
  have hqK : q ∈ Set.Icc (0 : ℝ) 1 := ⟨hq0.le, hq1.2⟩
  have hlV : 0 ≤ 1 / 2 * log V := mul_nonneg (by norm_num) (log_nonneg hV1)
  have hupos : ∀ r, 0 < S.u r q := fun r => by
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · have := h.first_pos r
      rw [(h.start r e).1] at this
      exact h.u_pos this hq0.le
    · exact lt_of_lt_of_le ((h.later r e).1.pos e hq0) (h.v_le_u r q)
  have e0 : ∀ r, eta S 0 r = 0 := fun r => eta_zero r
  have h1 : -(1 / 2) * log (S.u s q) - Fintype.card ι * (1 / 2 * log V) ≤
      ∑ r, if S.fail r then eta S 0 r + (1 / 2 - 1) * log (S.u r q) else 0 := by
    classical
    rw [← add_sum_erase _ _ (mem_univ s), ite_eq_left hs, e0]
    have : -(Fintype.card ι * (1 / 2 * log V)) ≤ ∑ r ∈ univ.erase s, if S.fail r then eta S 0 r + (1 / 2 - 1) * log (S.u r q) else 0 := by
      calc -(Fintype.card ι * (1 / 2 * log V)) ≤ #(univ.erase s) • -(1 / 2 * log V) := by
            rw [nsmul_eq_mul, mul_neg, neg_le_neg_iff]
            exact mul_le_mul_of_nonneg_right (by exact_mod_cast card_le_univ _) hlV
        _ ≤ _ := card_nsmul_le_sum _ _ _ fun r _ => by
            split_ifs
            · rw [e0]
              have := log_le_log (hupos r) (hV q hqK r)
              linarith
            · linarith
    linarith
  have h2 : ∑ r, exp (eta S 0 r) * S.J r q (1 / 2) ≤ Fintype.card ι * (2 * V ^ (1 / 2 : ℝ)) := by
    have : ∀ r ∈ (univ : Finset ι), exp (eta S 0 r) * S.J r q (1 / 2) ≤ 2 * V ^ (1 / 2 : ℝ) := fun r _ => by
      have h3 := rpow_le_rpow (hupos r).le (hV q hqK r) (show (0 : ℝ) ≤ 1 / 2 by norm_num)
      have h4 := rpow_nonneg (h.v_nonneg r hq0.le) (1 / 2 : ℝ)
      rw [e0, exp_zero, one_mul, Rows.J]
      linarith
    simpa using sum_le_card_nsmul _ _ _ this
  rw [Rows.logLik]
  simp only [C] at hq
  linarith

/-! ## Theorem 3 -/

/-- **Theorem 3** of repair.rst for a Weibull life, of rows: a highest point exactly when no failure is tied, the covariates do not
separate, and one age explains the data at no `q` from 0 to 1. -/
theorem best_iff_weibull (h : S.Legal) : S.HasBest (Set.Icc 0 1) (Set.Ioi 0) ↔
    ¬S.Tied ∧ ¬S.Separates ∧ ∀ q ∈ Set.Icc (0 : ℝ) 1, ¬S.OneAge q := by
  refine ⟨fun hbest => ?_, fun ⟨ht, hs, h1⟩ => best_on h ht hs isCompact_Icc ⟨0, by simp⟩ (fun q hq => hq.1) h1⟩
  have ht : ¬S.Tied := fun ht => by
    obtain ⟨P, -, hP⟩ := hbest
    obtain ⟨q, hq, hq1⟩ := ((no_ceiling_of_tied h ht (S.logLik P.1 P.2.1 P.2.2)).and (Ioc_mem_nhdsGT one_pos)).exists
    refine absurd (hP (q, 1 / 2, 0) ⟨⟨hq1.1.le, hq1.2⟩, by simp, Or.inr fun r _ => ?_⟩) (not_le.2 hq)
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · have := h.first_pos r
      rw [(h.start r e).1] at this
      exact h.u_pos this hq1.1.le
    · exact lt_of_lt_of_le ((h.later r e).1.pos e hq1.1) (h.v_le_u r q)
  refine ⟨ht, fun hs => no_best_of_separates h (fun q (hq : q ∈ Set.Icc (0 : ℝ) 1) => hq.1) (fun b hb => hb) hs hbest, fun q hq h1 => ?_⟩
  obtain ⟨P, -, hP⟩ := hbest
  have hu : ∀ r, 0 < S.u r q := fun r => h.u_pos (h.x_pos ht r) hq.1
  obtain ⟨b, hb, θ, hlt⟩ := no_ceiling_of_oneAge h hq.1 (fun r _ => hu r) h1 (S.logLik P.1 P.2.1 P.2.2)
  exact absurd (hP (q, b, θ) ⟨hq, show (0 : ℝ) < b by linarith, Or.inr fun r _ => hu r⟩) (not_le.2 hlt)

/-- **Theorem 3** of repair.rst, the Rayleigh, on any closed and bounded set of repairs with one above 0: ties do no harm. -/
theorem best_on_rayleigh (h : S.Legal) (hs : ¬S.Separates) {K : Set ℝ} (hK : IsCompact K) (hK0 : ∀ q ∈ K, 0 ≤ q) {q₀ : ℝ}
    (hq₀ : q₀ ∈ K) (h0 : 0 < q₀) : S.HasBest K {2} := by
  obtain ⟨V, hV1, hV⟩ := exists_age_bound h hK hK0
  have hlV : 0 ≤ log V := log_nonneg hV1
  have hlog : ∀ q ∈ K, ∀ r, log (S.u r q) ≤ log V := fun q hq r => by
    rcases (h.u_nonneg r (hK0 q hq)).eq_or_lt with e | e
    · rw [← e, log_zero]; exact hlV
    · exact log_le_log e (hV q hq r)
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  -- the integrals of the rows that are not tied
  have hj : ∀ r, ∃ j > 0, 0 < S.x r → ∀ q ∈ K, j ≤ S.J r q 2 := fun r => by
    by_cases hx : 0 < S.x r
    · refine ⟨S.x r ^ 2 / 2, by positivity, fun _ q hq => ?_⟩
      have hv := h.v_nonneg r (hK0 q hq)
      rw [Rows.J, Rows.u, rpow_two, rpow_two]
      nlinarith [mul_nonneg hv hx.le]
    · exact ⟨1, one_pos, fun h => absurd h hx⟩
  choose j hj0 hj using hj
  obtain ⟨r₁, hr₁⟩ := Finite.exists_min j
  set M := S.logLik q₀ 2 0
  obtain ⟨R, hR⟩ := middle_shape h hs (Q := K ×ˢ {2}) (fun P hP => ⟨hK0 _ hP.1, by rw [show P.2 = 2 from hP.2]; norm_num⟩)
    (hj0 r₁) (fun P hP r hx => by rw [show P.2 = 2 from hP.2]; exact (hr₁ r).trans (hj r hx _ hP.1))
    (C₀ := log V) (fun P hP r _ => by rw [show P.2 = 2 from hP.2]; linarith [hlog _ hP.1 r]) M
  -- a bound on every `η`
  have hA : ∀ r, ∃ A, ∀ θ ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R, |eta S θ r| ≤ A := fun r => by
    obtain ⟨A, hA⟩ := ((isCompact_closedBall (0 : ℝ × (Fin p → ℝ)) R).image (continuous_eta r).abs).bddAbove
    exact ⟨A, fun θ hθ => hA (Set.mem_image_of_mem _ hθ)⟩
  choose A hA using hA
  set D := ∑ r, |A r|
  have hAD : ∀ r, ∀ θ ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R, |eta S θ r| ≤ D := fun r θ hθ =>
    ((hA r θ hθ).trans (le_abs_self _)).trans (single_le_sum (f := fun r => |A r|) (fun r _ => abs_nonneg (A r)) (mem_univ r))
  have hD : 0 ≤ D := sum_nonneg fun r _ => abs_nonneg (A r)
  set ε := exp (M - Fintype.card ι * (D + log V) - D)
  have hages : ∀ q ∈ K, ∀ θ, M ≤ S.logLik q 2 θ → ∀ r, S.fail r = true → 0 < S.u r q → ε ≤ S.u r q :=
    fun q hq θ hM r hf hu => by
      have hθ : θ ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R := by simpa using hR (q, 2) ⟨hq, rfl⟩ θ hM
      have t0 : ∀ r, 0 ≤ exp (eta S θ r) * S.J r q 2 := fun r => mul_nonneg (exp_pos _).le (h.J_nonneg r (hK0 q hq) (by norm_num))
      have hup : ∀ r, term S q 2 θ r ≤ D + log V := fun r => by
        rw [term]
        split_ifs
        · linarith [t0 r, hlog q hq r, le_abs_self (eta S θ r), hAD r θ hθ]
        · linarith [t0 r]
      have h1 := term_ge (add_nonneg hD hlV) hup (hM.trans_eq (logLik_eq q 2 θ)) r
      rw [term, ite_eq_left hf] at h1
      rw [← le_log_iff_exp_le hu]
      linarith [t0 r, le_abs_self (eta S θ r), hAD r θ hθ]
  set C : Set (ℝ × ℝ × (ℝ × (Fin p → ℝ))) := (K ∩ {q | ∀ r, S.fail r = true → ε ≤ S.u r q}) ×ˢ (({2} : Set ℝ) ×ˢ Metric.closedBall 0 R)
  have hC : IsCompact C := by
    refine IsCompact.prod (hK.inter_right ?_) (isCompact_singleton.prod (isCompact_closedBall _ _))
    simp only [Set.setOf_forall]
    exact isClosed_iInter fun r => isClosed_iInter fun _ => isClosed_le continuous_const (h.continuous_u r)
  have hu0 : ∀ r, 0 < S.u r q₀ := fun r => by
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · have := h.first_pos r
      rw [(h.start r e).1] at this
      exact h.u_pos this h0.le
    · exact lt_of_lt_of_le ((h.later r e).1.pos e h0) (h.v_le_u r q₀)
  refine GeneralBest.exists_highest_of_bounded (J := S.Dom K {2}) (f := fun P => S.logLik P.1 P.2.1 P.2.2) hC ?_ ?_
    (x₀ := (q₀, 2, 0)) ⟨hq₀, rfl, Or.inr fun r _ => hu0 r⟩ ?_ |>.imp fun P hP => ⟨hP.1, fun P' hP' => hP.2 P' hP'⟩
  · rintro ⟨q, b, θ⟩ ⟨⟨h1, h2⟩, h3, -⟩
    exact ⟨h1, h3, Or.inr fun r hf => (exp_pos _).trans_le (h2 r hf)⟩
  · refine (continuousOn_logLik h).mono ?_
    rintro ⟨q, b, θ⟩ ⟨⟨h1, h2⟩, h3, -⟩
    simp only [Set.mem_singleton_iff] at h3
    exact ⟨by simp [h3], fun r hf => (exp_pos _).trans_le (h2 r hf)⟩
  · rintro ⟨q, b, θ⟩ ⟨h1, h2, h3⟩ hM
    obtain rfl : b = 2 := h2
    have h4 : ∀ r, S.fail r = true → 0 < S.u r q := h3.resolve_left (by norm_num)
    exact ⟨⟨h1, fun r hf => hages q h1 θ hM r hf (h4 r hf)⟩, rfl, by simpa using hR (q, 2) ⟨h1, rfl⟩ θ hM⟩

/-- **Theorem 3** of repair.rst for a Rayleigh life, of rows: a highest point exactly when the covariates do not separate. -/
theorem best_iff_rayleigh (h : S.Legal) : S.HasBest (Set.Icc 0 1) {2} ↔ ¬S.Separates :=
  ⟨fun hbest hs => no_best_of_separates h (fun q (hq : q ∈ Set.Icc (0 : ℝ) 1) => hq.1)
    (fun b (hb : b = 2) => by rw [hb]; norm_num) hs hbest,
    fun hs => best_on_rayleigh h hs isCompact_Icc (fun q hq => hq.1) (q₀ := 1) (by simp) one_pos⟩

/-! ## Theorem 18: an Exponential life -/

/-- **Theorem 18** of repair.rst: the likelihood of an Exponential life does not depend on the repair. -/
theorem logLik_exponential (q : ℝ) (θ : ℝ × (Fin p → ℝ)) :
    S.logLik q 1 θ = (∑ r, if S.fail r then eta S θ r else 0) - ∑ r, exp (eta S θ r) * S.x r := by
  simp [Rows.logLik, Rows.J, Rows.u]

/-- **Theorem 18** of repair.rst, of rows: a highest point exactly when the covariates do not separate, on any set of repairs, ... -/
theorem best_iff_exponential (h : S.Legal) {K : Set ℝ} (hne : K.Nonempty) (hK0 : ∀ q ∈ K, 0 ≤ q) :
    S.HasBest K {1} ↔ ¬S.Separates := by
  refine ⟨fun hbest hs => no_best_of_separates h hK0 (fun b (hb : b = 1) => by rw [hb]; norm_num) hs hbest, fun hs => ?_⟩
  obtain ⟨q₀, hq₀⟩ := hne
  have hJ : ∀ r q, S.J r q 1 = S.x r := fun r q => by simp [Rows.J, Rows.u]
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  have hj : ∀ r, ∃ j > 0, 0 < S.x r → j ≤ S.x r := fun r => by
    by_cases hx : 0 < S.x r
    · exact ⟨S.x r, hx, fun _ => le_rfl⟩
    · exact ⟨1, one_pos, fun h => absurd h hx⟩
  choose j hj0 hj using hj
  obtain ⟨r₁, hr₁⟩ := Finite.exists_min j
  obtain ⟨R, hR⟩ := middle_shape h hs (Q := {(q₀, 1)}) (by rintro P rfl; exact ⟨hK0 _ hq₀, one_pos⟩)
    (hj0 r₁) (by rintro P rfl r hx; rw [hJ]; exact (hr₁ r).trans (hj r hx))
    (C₀ := 0) (by rintro P rfl r -; simp) (S.logLik q₀ 1 0)
  have hc : Continuous fun θ => S.logLik q₀ 1 θ := by
    simp only [logLik_exponential]
    refine Continuous.sub (continuous_finsetSum _ fun r _ => ?_) (continuous_finsetSum _ fun r _ => ?_)
    · cases S.fail r
      · simpa using continuous_const
      · simpa using continuous_eta r
    · exact (continuous_eta r).rexp.mul continuous_const
  obtain ⟨θ, -, hθ⟩ := GeneralBest.exists_highest_of_bounded (J := Set.univ) (isCompact_closedBall (0 : ℝ × (Fin p → ℝ)) R)
    (Set.subset_univ _) hc.continuousOn (x₀ := 0) (Set.mem_univ _) fun θ _ hM => by simpa using hR (q₀, 1) rfl θ hM
  refine ⟨(q₀, 1, θ), ⟨hq₀, rfl, Or.inl rfl⟩, ?_⟩
  rintro ⟨q, b, θ'⟩ ⟨-, hb, -⟩
  obtain rfl : b = 1 := hb
  have := hθ θ' (Set.mem_univ _)
  simp only [logLik_exponential] at this ⊢
  exact this

/-- **Theorem 18** of repair.rst: ... it is reached at every repair, ... -/
theorem exponential_every_repair {q q' : ℝ} {θ : ℝ × (Fin p → ℝ)} :
    (∀ θ', S.logLik q 1 θ' ≤ S.logLik q 1 θ) ↔ ∀ θ', S.logLik q' 1 θ' ≤ S.logLik q' 1 θ := by simp only [logLik_exponential]

/-- **Theorem 18** of repair.rst: ... and without covariates it is `N log (N / ∑ x) - N`, at `k = N / ∑ x`. -/
theorem exponential_height {S : Rows ι 0} (h : S.Legal) (q : ℝ) : (∀ θ, S.logLik q 1 θ ≤
      fails S * log (fails S / ∑ r, S.x r) - fails S) ∧
    S.logLik q 1 (log (fails S / ∑ r, S.x r), 0) = fails S * log (fails S / ∑ r, S.x r) - fails S := by
  have hN : (0 : ℝ) < fails S := by exact_mod_cast fails_pos h
  obtain ⟨r₀, -⟩ := h.some_fail
  have hX : 0 < ∑ r, S.x r := lt_of_lt_of_le (h.first_pos r₀) (single_le_sum (fun r _ => h.x_nonneg r) (mem_univ _))
  have e : ∀ θ : ℝ × (Fin 0 → ℝ), S.logLik q 1 θ = fails S * θ.1 - exp θ.1 * ∑ r, S.x r := fun θ => by
    have : ∀ r, eta S θ r = θ.1 := fun r => by simp [eta]
    rw [logLik_exponential]
    simp only [this, sum_fail_const, mul_sum]
  refine ⟨fun θ => ?_, ?_⟩
  · have := mul_le_mul_of_nonneg_left (sub_mul_exp_le (show 0 < (∑ r, S.x r) / fails S by positivity) θ.1) hN.le
    rw [e, log_div hN.ne' hX.ne']
    rw [log_div hX.ne' hN.ne'] at this
    have e2 : (fails S : ℝ) * (θ.1 - (∑ r, S.x r) / fails S * exp θ.1) = fails S * θ.1 - exp θ.1 * ∑ r, S.x r := by field_simp
    linarith
  · rw [e, exp_log (by positivity)]
    field_simp

/-! ## Of the rows of items -/

variable {κ : Type*} [Fintype κ]

/-- **Theorem 3** of repair.rst, a Weibull life: of items under ARA with any memory and any covariates. -/
theorem repair_ara_weibull {m : Option ℕ} (hm : m ≠ some 0) {I : κ → Item p} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) :
    (ofItems (.ara m) I).HasBest (Set.Icc 0 1) (Set.Ioi 0) ↔
      ¬(ofItems (.ara m) I).Tied ∧ ¬(ofItems (.ara m) I).Separates ∧ ∀ q ∈ Set.Icc (0 : ℝ) 1, ¬(ofItems (.ara m) I).OneAge q :=
  best_iff_weibull (ofItems_legal (R := .ara m) hm hI hf hz)

/-- **Theorem 3** of repair.rst, a Rayleigh life: of items under ARA with any memory and any covariates. -/
theorem repair_ara_rayleigh {m : Option ℕ} (hm : m ≠ some 0) {I : κ → Item p} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) :
    (ofItems (.ara m) I).HasBest (Set.Icc 0 1) {2} ↔ ¬(ofItems (.ara m) I).Separates :=
  best_iff_rayleigh (ofItems_legal (R := .ara m) hm hI hf hz)

/-- **Theorem 18** of repair.rst: of items under any repair, on its whole range. -/
theorem repair_exponential {R : Repair} (hR : R.Legal) {I : κ → Item p} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) {K : Set ℝ} (hne : K.Nonempty) (hK0 : ∀ q ∈ K, 0 ≤ q) :
    (ofItems R I).HasBest K {1} ↔ ¬(ofItems R I).Separates :=
  best_iff_exponential (ofItems_legal hR hI hf hz) hne hK0

#print axioms repair_ara_weibull
#print axioms repair_ara_rayleigh
#print axioms repair_exponential
#print axioms logLik_exponential
#print axioms exponential_every_repair
#print axioms exponential_height

end Surpyval.RepairNone
