import SurpyvalProofs.RepairKijima

/-!
# Imperfect repair: Kijima I and II have a best answer exactly when (`docs/proofs/repair.rst`, Lemma 4 and Theorem 4)
-/

open Finset Real Filter Topology

namespace Surpyval.RepairKijimaBest

open RepairAges RepairRows Rows RepairBest RepairAra RepairNone RepairKijima

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : Rows ι p}

/-- Any row of an item weighs on each failure of the item: `R` names one for each. -/
lemma sum_share_le' (h : S.Legal) {R : ι → ι} (hR : ∀ r, S.z (R r) = S.z r) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b)
    (θ : ℝ × (Fin p → ℝ)) :
    (∑ r, if S.fail r then S.J (R r) q b / Fintype.card ι * exp (eta S θ r) else 0) ≤ ∑ r, exp (eta S θ r) * S.J r q b := by
  set T := ∑ r, exp (eta S θ r) * S.J r q b
  have t0 : ∀ r, 0 ≤ exp (eta S θ r) * S.J r q b := fun r => mul_nonneg (exp_pos _).le (h.J_nonneg r hq hb)
  have hT : 0 ≤ T := sum_nonneg fun r _ => t0 r
  obtain ⟨r₀, -⟩ := h.some_fail
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.2 ⟨r₀⟩
  calc _ ≤ ∑ _r : ι, T / Fintype.card ι := by
        refine sum_le_sum fun r _ => ?_
        split_ifs
        · have h1 := single_le_sum (f := fun r => exp (eta S θ r) * S.J r q b) (fun r _ => t0 r) (mem_univ (R r))
          have e : eta S θ (R r) = eta S θ r := by rw [eta, eta, hR]
          simp only [e] at h1
          rw [div_mul_eq_mul_div, mul_comm]
          gcongr
        · positivity
    _ = T := by rw [sum_const, card_univ, nsmul_eq_mul]; field_simp

/-- A floor of a row's integral for `b ≥ 1`: its last age to the power `b`, times its gap over that age, over `b`. -/
lemma J_floor (h : S.Legal) {r : ι} (hx : 0 < S.x r) {q b : ℝ} (hq : 0 ≤ q) (hb : 1 ≤ b) :
    S.x r / b * exp ((b - 1) * log (S.u r q)) ≤ S.J r q b := by
  have hb0 : 0 < b := by linarith
  have hu := h.u_pos hx hq
  have hv0 := h.v_nonneg r hq
  have hvu := h.v_le_u r q
  have h2 : S.v r q ^ b ≤ S.v r q * S.u r q ^ (b - 1) := by
    rcases hv0.eq_or_lt with h4 | h4
    · rw [← h4, zero_rpow hb0.ne', zero_mul]
    · calc S.v r q ^ b = S.v r q * S.v r q ^ (b - 1) := by rw [← rpow_one_add' hv0 (by linarith)]; congr 1; ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (rpow_le_rpow hv0 hvu (by linarith)) hv0
  have h3 : S.u r q ^ b = S.u r q * S.u r q ^ (b - 1) := by rw [← rpow_one_add' hu.le (by linarith)]; congr 1; ring
  rw [mul_comm (b - 1), ← rpow_def_of_pos hu, Rows.J, div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ hb0.le
  have e : S.x r = S.u r q - S.v r q := by rw [Rows.u]; ring
  rw [e, h3, sub_mul]
  linarith

/-- **Lemma 4** of repair.rst, a large shape: where an item failed twice the likelihood at the shapes from 2 on goes to `-∞` with
`q`, all shapes and scales together. -/
lemma old_large_shape (h : S.Legal) (ht : ¬S.Tied) (h2 : Twice S) (M : ℝ) :
    ∀ᶠ q in atTop, ∀ b, 2 ≤ b → ∀ θ, S.logLik q b θ < M := by
  classical
  obtain ⟨s, hs, hd⟩ := h2
  have hv := (h.later s hd).1
  have hs1 := (h.later s hd).2
  have hne : S.first s ≠ s := fun e => by have := h.first_new s; rw [e] at this; omega
  obtain ⟨r₀, -⟩ := h.some_fail
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.2 ⟨r₀⟩
  obtain ⟨ξ, hξ0, hξ⟩ : ∃ ξ > 0, ∀ r, ξ ≤ S.x r := by
    have : Nonempty ι := ⟨r₀⟩
    obtain ⟨r, hr⟩ := Finite.exists_min S.x
    exact ⟨_, h.x_pos ht r, hr⟩
  -- the first failure of the item is weighed by the later one, every other by its own row
  set R : ι → ι := fun r => if r = S.first s then s else r
  have hR : ∀ r, S.z (R r) = S.z r := fun r => by
    simp only [R]; split_ifs with e
    · rw [e, h.same]
    · rfl
  set K := -log (ξ / Fintype.card ι) - 1
  set N : ℝ := (fails S : ℝ)
  have hN : 0 < N := by simp only [N]; exact_mod_cast fails_pos h
  set x₁ := S.x (S.first s)
  have main : ∀ q, 1 ≤ q → ∀ b, 2 ≤ b → ∀ θ, S.logLik q b θ ≤ N * log b + N * K - (b - 1) * (log q + log (S.a s) - log x₁) := by
    intro q hq b hb θ
    have hq0 : 0 < q := by linarith
    have hb0 : 0 < b := by linarith
    have h3 := sum_share_le' h hR hq0.le hb0 θ
    have row : ∀ r, S.fail r = true → eta S θ r + (b - 1) * log (S.u r q) - S.J (R r) q b / Fintype.card ι * exp (eta S θ r) ≤
        log b + K + (b - 1) * (log (S.u r q) - log (S.u (R r) q)) := fun r _ => by
      have h4 := J_floor h (h.x_pos ht (R r)) hq0.le (show 1 ≤ b by linarith)
      have hj : 0 < ξ / Fintype.card ι * (b⁻¹ * exp ((b - 1) * log (S.u (R r) q))) := by positivity
      have h5 := sub_mul_exp_le hj (eta S θ r)
      have h6 : ξ / Fintype.card ι * (b⁻¹ * exp ((b - 1) * log (S.u (R r) q))) * exp (eta S θ r) ≤
          S.J (R r) q b / Fintype.card ι * exp (eta S θ r) := by
        refine mul_le_mul_of_nonneg_right ?_ (exp_pos _).le
        calc _ ≤ S.x (R r) / Fintype.card ι * (b⁻¹ * exp ((b - 1) * log (S.u (R r) q))) := by
              have := hξ (R r); gcongr
          _ = S.x (R r) / b * exp ((b - 1) * log (S.u (R r) q)) / Fintype.card ι := by field_simp
          _ ≤ _ := div_le_div_of_nonneg_right h4 hn.le
      have h7 : log (ξ / Fintype.card ι * (b⁻¹ * exp ((b - 1) * log (S.u (R r) q)))) =
          log (ξ / Fintype.card ι) - log b + (b - 1) * log (S.u (R r) q) := by
        rw [log_mul (by positivity) (by positivity), log_mul (by positivity) (exp_pos _).ne', log_inv, log_exp]; ring
      rw [h7] at h5
      simp only [K]
      linarith
    have h8 : log (S.u (S.first s) q) - log (S.u (R (S.first s)) q) ≤ -(log q + log (S.a s) - log x₁) := by
      have e : R (S.first s) = s := by simp [R]
      have h9 : S.a s * q ≤ S.u s q := calc
        S.a s * q ≤ S.a s * q ^ S.d s := mul_le_mul_of_nonneg_left (le_self_pow₀ hq hd.ne') hv.lead.le
        _ ≤ _ := (hv.lead_le hd hq0.le).trans (h.v_le_u s q)
      have h10 := log_le_log (mul_pos hv.lead hq0) h9
      rw [log_mul hv.lead.ne' hq0.ne'] at h10
      rw [e, h.u_first]
      linarith
    calc S.logLik q b θ ≤ ∑ r, (if S.fail r then log b + K else 0) +
          ∑ r, (if r = S.first s then -((b - 1) * (log q + log (S.a s) - log x₁)) else 0) := by
          refine (sub_le_sub_left h3 _).trans ?_
          rw [← sum_sub_distrib, ← sum_add_distrib]
          refine sum_le_sum fun r _ => ?_
          by_cases hf : S.fail r = true
          · rw [ite_eq_left hf, ite_eq_left hf, ite_eq_left hf]
            refine (row r hf).trans ?_
            by_cases e : r = S.first s
            · rw [ite_eq_left e, e]
              have := mul_le_mul_of_nonneg_left h8 (show 0 ≤ b - 1 by linarith)
              linarith
            · have e2 : R r = r := by simp [R, e]
              rw [ite_eq_right e, e2, sub_self, mul_zero]
          · have e : r ≠ S.first s := fun e => hf (by rw [e]; exact hs1)
            rw [ite_eq_right hf, ite_eq_right hf, ite_eq_right hf, ite_eq_right e]
            simp
      _ = _ := by rw [sum_fail_const, sum_ite_eq' univ, ite_eq_left (mem_univ _)]; ring
  -- `N log b ≤ N (b - 1)`
  have lim : ∀ᶠ q : ℝ in atTop, N + |N * K| + |M| < log q + log (S.a s) - log x₁ := by
    have : Tendsto (fun q : ℝ => log q + (log (S.a s) - log x₁)) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_log_atTop
    filter_upwards [this.eventually_gt_atTop (N + |N * K| + |M|)] with q hq
    linarith
  filter_upwards [lim, eventually_ge_atTop 1] with q hq hq1 b hb θ
  have h1 := main q hq1 b hb θ
  have h2 : N * log b ≤ N * (b - 1) := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (by linarith)) hN.le
  have h3 : (b - 1) * (N + |N * K| + |M|) < (b - 1) * (log q + log (S.a s) - log x₁) := mul_lt_mul_of_pos_left hq (by linarith)
  have h4 : |N * K| + |M| ≤ (b - 1) * (|N * K| + |M|) := le_mul_of_one_le_left (by positivity) (by linarith)
  linarith [le_abs_self (N * K), neg_abs_le M, mul_comm N (b - 1), mul_add (b - 1) N (|N * K| + |M|)]

/-- **Lemma 4** of repair.rst, the upper limit: with `B` a ceiling of `F`, every likelihood is below `B + ε` from some `q` on, all
shapes and scales together. -/
theorem old_upper_limit (h : S.Legal) (ht : ¬S.Tied) (hs : ¬S.Separates) (h2 : Twice S) {B : ℝ} (hB : ∀ θ c, edge S θ c ≤ B)
    {ε : ℝ} (hε : 0 < ε) : ∀ᶠ q in atTop, ∀ b, 0 < b → ∀ θ, S.logLik q b θ < B + ε := by
  obtain ⟨C, hC0, hC⟩ := logLik_le_edge h ht
  obtain ⟨R, hR⟩ := edge_bounded h ht h2 hs (B - C)
  -- how near 1 a shape is near
  set κ := ε / (2 * (C + 1))
  have hκ : 0 < κ := by positivity
  have big : ∀ᶠ q : ℝ in atTop, |R| < κ * log q := (tendsto_log_atTop.const_mul_atTop hκ).eventually_gt_atTop _
  filter_upwards [old_large_shape h ht h2 (B + ε), big, eventually_ge_atTop 1] with q h1 h3 hq b hb θ
  rcases le_total 2 b with h4 | h4
  · exact h1 b h4 θ
  obtain ⟨θ', h5⟩ := hC q hq b hb θ
  by_cases h6 : |b - 1| ≤ κ
  · have h7 : C * |b - 1| < ε := calc
      C * |b - 1| ≤ C * κ := mul_le_mul_of_nonneg_left h6 hC0
      _ < (C + 1) * κ := mul_lt_mul_of_pos_right (by linarith) hκ
      _ = ε / 2 := by simp only [κ]; field_simp
      _ < ε := by linarith
    linarith [hB θ' ((b - 1) * log q)]
  · have h7 : |b - 1| ≤ 1 := abs_le.2 ⟨by linarith, by linarith⟩
    have h8 : C * |b - 1| ≤ C := mul_le_of_le_one_right hC0 h7
    have hlq : 0 ≤ log q := log_nonneg hq
    have h9 : edge S θ' ((b - 1) * log q) < B - C := by
      by_contra h10
      have h11 := (hR _ _ (not_lt.1 h10)).2
      rw [abs_mul, abs_of_nonneg hlq] at h11
      have := mul_le_mul_of_nonneg_right (not_le.1 h6).le hlq
      linarith [le_abs_self R]
    linarith

/-- **Theorem 4** of repair.rst, of rows: where some item failed twice there is a highest point exactly when no failure is tied, the
covariates do not separate, one age explains the data at no `q ≥ 0`, and the likelihood is somewhere at least `B`, the highest value
of `F`. -/
theorem kijima_best_iff (h : S.Legal) (h2 : Twice S) : S.HasBest (Set.Ici 0) (Set.Ioi 0) ↔
    ¬S.Tied ∧ ¬S.Separates ∧ (∀ q, 0 ≤ q → ¬S.OneAge q) ∧
      ∃ P ∈ S.Dom (Set.Ici 0) (Set.Ioi 0), ∀ θ c, edge S θ c ≤ S.logLik P.1 P.2.1 P.2.2 := by
  have K0 : ∀ q ∈ Set.Ici (0 : ℝ), 0 ≤ q := fun q hq => hq
  constructor
  · intro hbest
    have ht : ¬S.Tied := fun ht => by
      obtain ⟨P, -, hP⟩ := hbest
      obtain ⟨q, hq, hq1⟩ := ((no_ceiling_of_tied h ht (S.logLik P.1 P.2.1 P.2.2)).and (Ioc_mem_nhdsGT one_pos)).exists
      refine absurd (hP (q, 1 / 2, 0) ⟨hq1.1.le, by simp, Or.inr fun r _ => ?_⟩) (not_le.2 hq)
      rcases Nat.eq_zero_or_pos (S.d r) with e | e
      · have := h.first_pos r
        rw [(h.start r e).1] at this
        exact h.u_pos this hq1.1.le
      · exact lt_of_lt_of_le ((h.later r e).1.pos e hq1.1) (h.v_le_u r q)
    refine ⟨ht, fun hs => no_best_of_separates h K0 (fun b hb => hb) hs hbest, fun q hq h1 => ?_, ?_⟩
    · obtain ⟨P, -, hP⟩ := hbest
      have hu : ∀ r, 0 < S.u r q := fun r => h.u_pos (h.x_pos ht r) hq
      obtain ⟨b, hb, θ, hlt⟩ := no_ceiling_of_oneAge h hq (fun r _ => hu r) h1 (S.logLik P.1 P.2.1 P.2.2)
      exact absurd (hP (q, b, θ) ⟨hq, show (0 : ℝ) < b by linarith, Or.inr fun r _ => hu r⟩) (not_le.2 hlt)
    · obtain ⟨P, hPd, hP⟩ := hbest
      refine ⟨P, hPd, fun θ c => le_of_not_gt fun hlt => ?_⟩
      have hlim := logLik_tendsto_edge h ht θ c
      have hb : ∀ᶠ q : ℝ in atTop, 0 < 1 + c / log q := by
        have : Tendsto (fun q => 1 + c / log q) atTop (𝓝 1) := by
          simpa using (tendsto_const_nhds.div_atTop tendsto_log_atTop).const_add (1 : ℝ)
        exact this.eventually_const_lt one_pos
      obtain ⟨q, ⟨h3, h4⟩, h5⟩ := ((hlim.eventually_const_lt hlt).and hb |>.and (eventually_ge_atTop 0)).exists
      exact absurd (hP (q, 1 + c / log q, θ) ((dom_of_untied h ht K0).2 ⟨h5, h4⟩)) (not_le.2 h3)
  · rintro ⟨ht, hs, h1, P, hPd, hP⟩
    by_cases hbest : ∀ P' ∈ S.Dom (Set.Ici 0) (Set.Ioi 0), S.logLik P'.1 P'.2.1 P'.2.2 ≤ S.logLik P.1 P.2.1 P.2.2
    · exact ⟨P, hPd, hbest⟩
    · push Not at hbest
      obtain ⟨P₂, h3, h4⟩ := hbest
      set B := S.logLik P.1 P.2.1 P.2.2
      set L₂ := S.logLik P₂.1 P₂.2.1 P₂.2.2
      obtain ⟨Q, hQ⟩ := eventually_atTop.1 (old_upper_limit h ht hs h2 hP (sub_pos.2 h4))
      obtain ⟨h5, h6⟩ := (dom_of_untied h ht K0).1 h3
      have hlow : P₂.1 ≤ max Q 0 := by
        by_contra h7
        have := hQ P₂.1 ((le_max_left Q 0).trans (not_le.1 h7).le) P₂.2.1 h6 P₂.2.2
        linarith
      obtain ⟨P₃, h8, h9⟩ := best_on h ht hs (K := Set.Icc 0 (max Q 0)) isCompact_Icc ⟨0, by simp⟩ (fun q hq => hq.1) fun q hq => h1 q hq.1
      obtain ⟨h10, h11⟩ := (dom_of_untied h ht fun q (hq : q ∈ Set.Icc 0 (max Q 0)) => hq.1).1 h8
      have h12 := h9 P₂ ((dom_of_untied h ht fun q (hq : q ∈ Set.Icc 0 (max Q 0)) => hq.1).2 ⟨⟨h5, hlow⟩, h6⟩)
      refine ⟨P₃, (dom_of_untied h ht K0).2 ⟨h10.1, h11⟩, fun P' hP' => ?_⟩
      obtain ⟨h13, h14⟩ := (dom_of_untied h ht K0).1 hP'
      rcases le_total P'.1 (max Q 0) with h15 | h15
      · exact h9 P' ((dom_of_untied h ht fun q (hq : q ∈ Set.Icc 0 (max Q 0)) => hq.1).2 ⟨⟨h13, h15⟩, h14⟩)
      · have := hQ P'.1 ((le_max_left Q 0).trans h15) P'.2.1 h14 P'.2.2
        linarith

/-! ## The Rayleigh life, no failure tied -/

/-- Where no item failed twice, a perfect repair is best at a shape of 1 or more, whatever the other numbers. -/
lemma perfect_is_best (h : S.Legal) (h2 : ¬Twice S) {q b : ℝ} (hq : 0 ≤ q) (hb : 1 ≤ b) (θ : ℝ × (Fin p → ℝ)) :
    S.logLik q b θ ≤ S.logLik 0 b θ := by
  have hb0 : 0 < b := by linarith
  have hfail : ∀ r, S.fail r = true → S.u r q = S.u r 0 := fun r hr => by
    have hd : S.d r = 0 := Nat.eq_zero_of_not_pos fun hd => h2 ⟨r, hr, hd⟩
    rw [Rows.u, Rows.u, (h.start r hd).2, (h.start r hd).2]
  refine sub_le_sub (le_of_eq (sum_congr rfl fun r _ => ?_)) (sum_le_sum fun r _ => mul_le_mul_of_nonneg_left ?_ (exp_pos _).le)
  · split_ifs with hf
    · rw [hfail r hf]
    · rfl
  · -- the integral over a gap rises with the age at its start
    have hv := h.v_nonneg r hq
    have hx := h.x_nonneg r
    have key : ∀ v, 0 ≤ v → S.x r ^ b + v ^ b ≤ (v + S.x r) ^ b := fun v hv => by
      rw [add_comm v]; exact add_rpow_le_rpow_add hx hv hb
    have := key _ hv
    rw [Rows.J, Rows.J, Rows.u, Rows.u, h.v_zero, zero_add, zero_rpow hb0.ne', sub_zero]
    exact div_le_div_of_nonneg_right (by linarith) hb0.le

/-- **Kijima I and II with a Rayleigh life** of repair.rst, of rows, no failure tied: a highest point exactly when the covariates do
not separate. -/
theorem kijima_best_iff_rayleigh (h : S.Legal) (ht : ¬S.Tied) : S.HasBest (Set.Ici 0) {2} ↔ ¬S.Separates := by
  have K0 : ∀ q ∈ Set.Ici (0 : ℝ), 0 ≤ q := fun q hq => hq
  refine ⟨fun hbest hs => no_best_of_separates h K0 (fun b (hb : b = 2) => by rw [hb]; norm_num) hs hbest, fun hs => ?_⟩
  by_cases h2 : Twice S
  · obtain ⟨Q, hQ⟩ := eventually_atTop.1 (old_large_shape h ht h2 (S.logLik 1 2 0))
    have K1 : ∀ q ∈ Set.Icc (0 : ℝ) (max Q 1), 0 ≤ q := fun q hq => hq.1
    obtain ⟨P, h3, h4⟩ := best_on_rayleigh h hs isCompact_Icc K1 (q₀ := 1) ⟨zero_le_one, le_max_right _ _⟩ one_pos
    obtain ⟨h5, h6⟩ := (dom_of_untied h ht K1).1 h3
    refine ⟨P, (dom_of_untied h ht K0).2 ⟨h5.1, h6⟩, ?_⟩
    rintro ⟨q, b, θ⟩ hP'
    obtain ⟨h7, h8⟩ := (dom_of_untied h ht K0).1 hP'
    obtain rfl : b = 2 := h8
    rcases le_total q (max Q 1) with h9 | h9
    · exact h4 (q, 2, θ) ((dom_of_untied h ht K1).2 ⟨⟨h7, h9⟩, rfl⟩)
    · exact (hQ q ((le_max_left _ _).trans h9) 2 le_rfl θ).le.trans
        (h4 (1, 2, 0) ((dom_of_untied h ht K1).2 ⟨⟨zero_le_one, le_max_right _ _⟩, rfl⟩))
  · have K1 : ∀ q ∈ Set.Icc (0 : ℝ) 1, 0 ≤ q := fun q hq => hq.1
    obtain ⟨⟨q₀, b₀, θ₀⟩, h3, h4⟩ := best_on_rayleigh h hs isCompact_Icc K1 (q₀ := 1) ⟨zero_le_one, le_rfl⟩ one_pos
    obtain rfl : b₀ = 2 := h3.2.1
    refine ⟨(0, 2, θ₀), (dom_of_untied h ht K0).2 ⟨Set.self_mem_Ici, rfl⟩, ?_⟩
    rintro ⟨q, b, θ⟩ hP'
    obtain ⟨h7, h8⟩ := (dom_of_untied h ht K0).1 hP'
    obtain rfl : b = 2 := h8
    calc S.logLik q 2 θ ≤ S.logLik 0 2 θ := perfect_is_best h h2 h7 (by norm_num) θ
      _ ≤ S.logLik q₀ 2 θ₀ := h4 (0, 2, θ) ((dom_of_untied h ht K1).2 ⟨⟨le_rfl, zero_le_one⟩, rfl⟩)
      _ ≤ _ := perfect_is_best h h2 h3.1.1 (by norm_num) θ₀

/-! ## Of the rows of items -/

variable {κ : Type*} [Fintype κ]

/-- **Theorem 4** of repair.rst: of items under Kijima I or II, one of which failed twice, with any covariates. -/
theorem repair_kijima_weibull {R : Repair} (hR : R = .kijimaI ∨ R = .kijimaII) {I : κ → Item p} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) (h2 : Twice (ofItems R I)) :
    (ofItems R I).HasBest (Set.Ici 0) (Set.Ioi 0) ↔ ¬(ofItems R I).Tied ∧ ¬(ofItems R I).Separates ∧
      (∀ q, 0 ≤ q → ¬(ofItems R I).OneAge q) ∧
      ∃ P ∈ (ofItems R I).Dom (Set.Ici 0) (Set.Ioi 0), ∀ θ c, edge (ofItems R I) θ c ≤ (ofItems R I).logLik P.1 P.2.1 P.2.2 :=
  kijima_best_iff (ofItems_legal (by rcases hR with rfl | rfl <;> trivial) hI hf hz) h2

#print axioms edge_has_best
#print axioms edge_bounded
#print axioms logLik_tendsto_edge
#print axioms old_upper_limit
#print axioms repair_kijima_weibull
#print axioms kijima_best_iff_rayleigh

end Surpyval.RepairKijimaBest
