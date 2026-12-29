import SurpyvalProofs.RepairAri
import SurpyvalProofs.GeneralBest

/-!
# Imperfect repair: ARI has a best answer exactly when (`docs/proofs/repair.rst`, Theorem 12)
-/

open Finset Real Filter Topology MeasureTheory

namespace Surpyval.RepairAriBest

open RepairAri RepairAri.Rows

variable {ι : Type*} [Fintype ι] {p : ℕ} {S : Rows ι p} {B : Base}

/-! ## The conditions are needed -/

/-- **Theorem 12** of repair.rst, condition 1 is needed: if the covariates separate, every point has one above it. -/
theorem ari_no_best_of_separates (h : S.Legal) {Sh : Set ℝ} (hSh : Sh ⊆ B.shapes) (hs : S.Separates) : ¬S.HasBest B Sh := by
  rintro ⟨⟨s, b, θ⟩, ⟨h1, h2, h3⟩, hbest⟩
  obtain ⟨θ', h0, hle, r₁, hr₁⟩ := hs
  refine absurd (hbest (s, b, θ + θ') ⟨h1, h2, h3⟩) (not_le.2 ?_)
  have add : ∀ r, S.eta (θ + θ') r = S.eta θ r + S.eta θ' r := fun r => by
    simp only [Rows.eta, Prod.fst_add, Prod.snd_add, dotProduct_add]; ring
  simp only [Rows.logLik]
  have e1 : (∑ r, if S.fail r then S.eta (θ + θ') r + log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) =
      ∑ r, if S.fail r then S.eta θ r + log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0 := sum_congr rfl fun r _ => by
    split_ifs with hf
    · rw [add, h0 r hf, add_zero]
    · rfl
  rw [e1]
  refine sub_lt_sub_left (sum_lt_sum (fun r _ => ?_) ⟨S.first r₁, mem_univ _, ?_⟩) _
  · exact mul_le_mul_of_nonneg_right (exp_le_exp.2 (by rw [add]; linarith [hle r])) (h.risk_nonneg r s b)
  · refine mul_lt_mul_of_pos_right (exp_lt_exp.2 (by rw [add, h.eta_first θ' r₁]; linarith)) ?_
    rw [h.risk_first]
    obtain ⟨-, hx, -⟩ := h.first_lo r₁
    have there := h.φ_there (S.first r₁) (B := B) (hSh h2)
    rw [(h.first_lo r₁).1] at there
    exact intervalIntegral.intervalIntegral_pos_of_pos_on there (fun t ht => B.φ_pos b ht.1) hx

lemma one_mem_dom (h : S.Legal) {Sh : Set ℝ} {b : ℝ} (hb : b ∈ Sh) (θ : ℝ × (Fin p → ℝ)) : ((1 : ℝ), b, θ) ∈ S.Dom B Sh :=
  ⟨⟨zero_le_one, le_rfl⟩, hb, fun r _ => by rw [inten_one]; exact B.φ_pos b (h.hi_pos r)⟩

lemma log_φ (B : Base) (b : ℝ) {t : ℝ} (ht : 0 < t) : log (B.φ b t) = match B with | .power => (b - 1) * log t | .coxLewis => b * t := by
  cases B
  · exact log_rpow ht _
  · exact log_exp _

/-- **Theorem 12** of repair.rst, condition 2 is needed: with every failure at its item's last age, and these on a line, the likelihood has no
upper limit, without a repair (`s = 1`) and as `b` grows. -/
theorem ari_no_ceiling_of_allLast (h : S.Legal) (hl : S.AllLast B) (M : ℝ) : ∃ b ≥ 1, ∃ θ, M < S.logLik B 1 b θ := by
  obtain ⟨hlast, e, he, hle⟩ := hl
  set N : ℝ := (#{r | S.fail r = true} : ℝ)
  obtain ⟨r₀, hr₀⟩ := h.some_fail
  have hN : 0 < N := by simp only [N]; exact_mod_cast card_pos.2 ⟨r₀, by simp [hr₀]⟩
  set C := (∑ r, if S.fail r then |log (S.hi r)| else 0) + Fintype.card ι
  -- the page's `η = log b - b (α + γ ⬝ z)`
  have low : ∀ b, 1 ≤ b → N * log b - C ≤ S.logLik B 1 b (RepairAra.gathered b e) := fun b hb => by
    have hb0 : 0 < b := by linarith
    have hη : ∀ r, S.eta (RepairAra.gathered b e) r = log b - b * S.eta e r := fun r => by
      simp only [Rows.eta, RepairAra.gathered, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, zero_add, dotProduct_smul, smul_eq_mul]
      ring
    have hbS : b ∈ B.shapes := by
      cases B
      · exact hb0
      · exact Set.mem_univ _
    have h1 : N * log b - (∑ r, if S.fail r then |log (S.hi r)| else 0) ≤
        ∑ r, if S.fail r then S.eta (RepairAra.gathered b e) r + log (inten (B.φ b) 1 (S.hist r) (S.hi r)) else 0 := by
      have e1 : N * log b = ∑ r, if S.fail r then log b else 0 := by
        rw [← sum_filter, sum_const, nsmul_eq_mul]
      rw [e1, ← sum_sub_distrib]
      refine sum_le_sum fun r _ => ?_
      split_ifs with hf
      · rw [hη, inten_one, log_φ B b (h.hi_pos r), ← he r hf, ← hlast r hf]
        cases B
        · simp only [Base.scale]
          linarith [neg_abs_le (log (S.hi r)), le_abs_self (log (S.hi r))]
        · simp only [Base.scale]
          linarith [abs_nonneg (log (S.hi r))]
      · simp
    have h2 : ∑ r, exp (S.eta (RepairAra.gathered b e) r) * S.risk B r 1 b ≤ Fintype.card ι := by
      have : ∀ r ∈ (univ : Finset ι), exp (S.eta (RepairAra.gathered b e) r) * S.risk B r 1 b ≤ 1 := fun r _ => by
        have h3 := h.risk_le r (B := B) (s := 1) ⟨zero_le_one, le_rfl⟩ hbS
        rw [φ_integral hbS hb0.ne'] at h3
        have h4 : S.risk B r 1 b ≤ exp (b * B.scale (S.hi (S.last r))) / b := by
          refine h3.trans (div_le_div_of_nonneg_right ?_ hb0.le)
          have hm := h.last_hi r
          have hp := h.hi_pos r
          cases B
          · simp only [Base.scale]
            have e2 : exp (b * log (S.hi (S.last r))) = S.hi (S.last r) ^ b := by rw [rpow_def_of_pos (h.hi_pos _), mul_comm]
            rw [e2]
            linarith [rpow_le_rpow hp.le hm hb0.le, rpow_nonneg (h.lo_nonneg r) b]
          · simp only [Base.scale]
            linarith [exp_le_exp.2 (mul_le_mul_of_nonneg_left hm hb0.le), exp_pos (b * S.lo r)]
        refine (mul_le_mul_of_nonneg_left h4 (exp_pos _).le).trans ?_
        rw [hη, sub_eq_add_neg, exp_add, exp_log hb0]
        have e3 : b * exp (-(b * S.eta e r)) * (exp (b * B.scale (S.hi (S.last r))) / b) =
            exp (b * (B.scale (S.hi (S.last r)) - S.eta e r)) := by
          rw [mul_sub, sub_eq_add_neg, exp_add]; field_simp
        rw [e3, exp_le_one_iff]
        exact mul_nonpos_of_nonneg_of_nonpos hb0.le (sub_nonpos.2 (hle r))
      simpa using sum_le_card_nsmul _ _ 1 this
    rw [Rows.logLik]
    simp only [C]
    linarith
  obtain ⟨b, hb1, hb⟩ := ((eventually_ge_atTop (1 : ℝ)).and
    ((tendsto_log_atTop.const_mul_atTop hN).eventually_gt_atTop (M + C))).exists
  exact ⟨b, hb1, _, by linarith [low b hb1]⟩

/-! ## They are enough: the bounds -/

/-- The number of failures. -/
def fails (S : Rows ι p) : ℕ := #{r | S.fail r = true}

lemma fails_pos (h : S.Legal) : 0 < fails S := by
  obtain ⟨r, hr⟩ := h.some_fail
  exact card_pos.2 ⟨r, by simp [hr]⟩

lemma sum_fail_const (c : ℝ) : (∑ r, if S.fail r then c else 0) = fails S * c := by
  rw [← sum_filter, sum_const, nsmul_eq_mul, fails]

/-- The likelihood is at most that of rows that each stand alone, with a constant rate, if every item's integral has the floor `j` and every
failure's log of the baseline the ceiling `C`. -/
lemma le_constant (h : S.Legal) {s b j C : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) (hj : ∀ r, j ≤ S.risk B (S.first r) s b)
    (hd : ∀ r, S.fail r = true → 0 < inten (B.φ b) s (S.hist r) (S.hi r)) (hC : ∀ r, S.fail r = true → log (B.φ b (S.hi r)) ≤ C)
    (θ : ℝ × (Fin p → ℝ)) : S.logLik B s b θ ≤ fails S * C + (alone S fun _ => j / Fintype.card ι).logLik 0 1 θ := by
  obtain ⟨r₀, -⟩ := h.some_fail
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.2 ⟨r₀⟩
  rw [RepairNone.logLik_exponential, Rows.logLik]
  have h1 := sum_share h (B := B) (R := S.first) (fun r => (h.same r).1) s b θ
  have h2 : ∑ r, exp (S.eta θ r) * (j / Fintype.card ι) ≤ ∑ r, exp (S.eta θ r) * (S.risk B (S.first r) s b / Fintype.card ι) :=
    sum_le_sum fun r _ => mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (hj r) hn.le) (exp_pos _).le
  have h3 : (∑ r, if S.fail r then S.eta θ r + log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) ≤
      fails S * C + ∑ r, if S.fail r then S.eta θ r else 0 := by
    rw [← sum_fail_const, ← sum_add_distrib]
    refine sum_le_sum fun r _ => ?_
    split_ifs with hf
    · have := log_le_log (hd r hf) (inten_le hs (h.hist_nonneg r b) (S.hi r))
      linarith [hC r hf]
    · simp
  have e : ∀ r, RepairRows.eta (alone S fun _ => j / Fintype.card ι) θ r = S.eta θ r := fun r => rfl
  simp only [e]
  show _ ≤ fails S * C + ((∑ r, if S.fail r then S.eta θ r else 0) - ∑ r, exp (S.eta θ r) * (j / Fintype.card ι))
  linarith

/-- A constant rate gives at most `N log (1 / j)` and a number. -/
lemma constant_le (h : S.Legal) {j : ℝ} (hj : 0 < j) (θ : ℝ × (Fin p → ℝ)) :
    (alone S fun _ => j).logLik 0 1 θ ≤ fails S * (-log j - 1) := by
  rw [RepairNone.logLik_exponential, ← sum_fail_const, ← sum_sub_distrib]
  refine sum_le_sum fun r _ => ?_
  show (if S.fail r then S.eta θ r else 0) - exp (S.eta θ r) * j ≤ if S.fail r then -log j - 1 else 0
  split_ifs
  · linarith [RepairBest.sub_mul_exp_le hj (S.eta θ r)]
  · linarith [mul_pos (exp_pos (S.eta θ r)) hj]

/-- A constant rate that is as good as `M` has bounded coefficients, if the covariates do not separate. -/
lemma constant_bounded (h : S.Legal) (hs : ¬S.Separates) {j : ℝ} (hj : 0 < j) (M : ℝ) :
    ∃ R, ∀ θ, M ≤ (alone S fun _ => j).logLik 0 1 θ → ‖θ‖ ≤ R := by
  have hL := alone_legal h (x := fun _ => j) fun _ => hj
  obtain ⟨R, hR⟩ := RepairBest.middle_shape hL (by rwa [alone_separates]) (Q := {((0 : ℝ), (1 : ℝ))})
    (by rintro P rfl; exact ⟨le_rfl, one_pos⟩) hj (by rintro P rfl r -; simp [RepairRows.Rows.J, RepairRows.Rows.u, alone])
    (C₀ := 0) (by rintro P rfl r -; simp) M
  exact ⟨R, fun θ hM => hR (0, 1) rfl θ hM⟩

/-- **Theorem 12** of repair.rst, a power law whose shape goes to 0. -/
lemma power_small (h : S.Legal) : ∃ C, ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ b, 0 < b → b ≤ 1 →
    (∀ r, S.fail r = true → 0 < inten (Base.power.φ b) s (S.hist r) (S.hi r)) → ∀ θ, S.logLik .power s b θ ≤ fails S * log b + C := by
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  obtain ⟨r₁, hr₁⟩ := Finite.exists_min fun r => min 1 (S.hi (S.first r))
  set m := min 1 (S.hi (S.first r₁))
  have hm : 0 < m := lt_min one_pos (h.first_lo r₁).2.1
  set U := ∑ r, |log (S.hi r)|
  have hU : ∀ r, |log (S.hi r)| ≤ U := fun r => single_le_sum (f := fun r => |log (S.hi r)|) (fun r _ => abs_nonneg _) (mem_univ r)
  refine ⟨fails S * U + fails S * (-log (m / Fintype.card ι) - 1), fun s hs b hb hb1 hd θ => ?_⟩
  have hj : ∀ r, m / b ≤ S.risk .power (S.first r) s b := fun r => by
    have hx := (h.first_lo r).2.1
    rw [h.risk_first, φ_integral (B := .power) hb hb.ne', zero_rpow hb.ne', sub_zero]
    refine div_le_div_of_nonneg_right ((hr₁ r).trans ?_) hb.le
    rcases le_total 1 (S.hi (S.first r)) with h1 | h1
    · exact (min_le_left _ _).trans (one_le_rpow h1 hb.le)
    · calc _ ≤ S.hi (S.first r) := min_le_right _ _
        _ = S.hi (S.first r) ^ (1 : ℝ) := (rpow_one _).symm
        _ ≤ _ := rpow_le_rpow_of_exponent_ge hx h1 hb1
  have h1 := le_constant h (B := .power) hs hj hd (C := U) (fun r _ => by
    rw [log_φ .power b (h.hi_pos r)]
    calc (b - 1) * log (S.hi r) ≤ |(b - 1) * log (S.hi r)| := le_abs_self _
      _ = |b - 1| * |log (S.hi r)| := abs_mul _ _
      _ ≤ 1 * U := mul_le_mul (abs_le.2 ⟨by linarith, by linarith⟩) (hU r) (abs_nonneg _) zero_le_one
      _ = U := one_mul U) θ
  have h2 := constant_le h (show 0 < m / b / Fintype.card ι by positivity) θ
  have h3 : log (m / b / Fintype.card ι) = log (m / Fintype.card ι) - log b := by rw [div_right_comm, log_div (by positivity) hb.ne']
  rw [h3] at h2
  linarith

/-- **Theorem 12** of repair.rst, Cox-Lewis with a shape that goes to `-∞`. -/
lemma cox_small (h : S.Legal) : ∃ c > 0, ∃ C, ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ b, b ≤ -1 →
    (∀ r, S.fail r = true → 0 < inten (Base.coxLewis.φ b) s (S.hist r) (S.hi r)) → ∀ θ,
      S.logLik .coxLewis s b θ ≤ fails S * log (-b) + c * b + C := by
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  obtain ⟨r₁, hr₁⟩ := Finite.exists_min fun r => S.hi (S.first r)
  obtain ⟨r₂, hr₂⟩ := Finite.exists_min S.hi
  set x := S.hi (S.first r₁)
  have hx : 0 < x := (h.first_lo r₁).2.1
  set m := 1 - exp (-x)
  have hm : 0 < m := sub_pos.2 (exp_lt_one_iff.2 (by linarith))
  have hN : (0 : ℝ) < fails S := by exact_mod_cast fails_pos h
  refine ⟨fails S * S.hi r₂, mul_pos hN (h.hi_pos r₂), fails S * (-log (m / Fintype.card ι) - 1), fun s hs b hb hd θ => ?_⟩
  have hb0 : 0 < -b := by linarith
  have hj : ∀ r, m / -b ≤ S.risk .coxLewis (S.first r) s b := fun r => by
    rw [h.risk_first, φ_integral (B := .coxLewis) (Set.mem_univ b) (by linarith : b ≠ 0)]
    simp only [mul_zero, exp_zero]
    rw [show (exp (b * S.hi (S.first r)) - 1) / b = (1 - exp (b * S.hi (S.first r))) / -b by rw [div_neg, ← neg_div]; congr 1; ring]
    refine div_le_div_of_nonneg_right ?_ hb0.le
    have h1 : b * S.hi (S.first r) ≤ -x := by
      have := hr₁ r
      nlinarith
    linarith [exp_le_exp.2 h1]
  have h1 := le_constant h (B := .coxLewis) hs hj hd (C := b * S.hi r₂) (fun r _ => by
    rw [log_φ .coxLewis b (h.hi_pos r)]
    exact mul_le_mul_of_nonpos_left (hr₂ r) (by linarith)) θ
  have h2 := constant_le h (show 0 < m / -b / Fintype.card ι by positivity) θ
  have h3 : log (m / -b / Fintype.card ι) = log (m / Fintype.card ι) - log (-b) := by rw [div_right_comm, log_div (by positivity) hb0.ne']
  rw [h3] at h2
  linarith

/-- For a rising baseline the last row of an item takes off at least a share `δ` of what the baseline alone would up to the item's last age. -/
lemma exists_last_share (h : S.Legal) (B : Base) : ∃ δ > 0, ∀ r, ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ b, 2 ≤ b →
    δ * exp (b * B.scale (S.hi (S.last r))) / b ≤ S.risk B (S.last r) s b := by
  have one : ∀ r, ∃ δ > 0, ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ b, 2 ≤ b →
      δ * exp (b * B.scale (S.hi (S.last r))) / b ≤ S.risk B (S.last r) s b := fun r => by
    set l := S.last r
    set V := S.lo l
    set M := S.hi l
    have hV : 0 ≤ V := h.lo_nonneg l
    have hVM : V < M := h.last_len r
    set m := (V + M) / 2
    have hm1 : V < m := by simp only [m]; linarith
    have hm2 : m < M := by simp only [m]; linarith
    have hm0 : 0 < m := hV.trans_lt hm1
    have hM0 : 0 < M := hm0.trans hm2
    -- what is left of the baseline above its value at `V`, and of the integral above `m`
    set δ₁ := match B with | .power => 1 - V / m | .coxLewis => 1 - exp (-(m - V))
    set δ₂ := match B with | .power => 1 - m / M | .coxLewis => 1 - exp (-(M - m))
    have d1 : 0 < δ₁ := by
      cases B
      · exact sub_pos.2 ((div_lt_one hm0).2 hm1)
      · exact sub_pos.2 (exp_lt_one_iff.2 (by linarith))
    have d2 : 0 < δ₂ := by
      cases B
      · exact sub_pos.2 ((div_lt_one hM0).2 hm2)
      · exact sub_pos.2 (exp_lt_one_iff.2 (by linarith))
    refine ⟨δ₁ * δ₂, mul_pos d1 d2, fun s hs b hb => ?_⟩
    have hb0 : 0 < b := by linarith
    have hbS : b ∈ B.shapes := by
      cases B
      · exact hb0
      · exact Set.mem_univ _
    have rises : ∀ t, 0 ≤ t → t ≤ V → B.φ b t ≤ B.φ b V := fun t h1 h2 => by
      cases B
      · exact rpow_le_rpow h1 h2 (by linarith)
      · exact exp_le_exp.2 (mul_le_mul_of_nonneg_left h2 hb0.le)
    have share : ∀ t, m ≤ t → δ₁ * B.φ b t ≤ B.φ b t - B.φ b V := fun t ht => by
      have ht0 : 0 < t := hm0.trans_le ht
      cases B
      · show (1 - V / m) * t ^ (b - 1) ≤ t ^ (b - 1) - V ^ (b - 1)
        have h1 : V ^ (b - 1) ≤ V / m * t ^ (b - 1) := by
          have h2 : (V / t) ^ (b - 1) ≤ V / m := by
            have h3 : V / t ≤ V / m := div_le_div_of_nonneg_left hV hm0 ht
            have h4 : V / t ≤ 1 := (div_le_one ht0).2 (by linarith)
            refine le_trans ?_ h3
            rcases hV.eq_or_lt with e | e
            · rw [← e, zero_div, zero_rpow (by linarith)]
            · calc (V / t) ^ (b - 1) ≤ (V / t) ^ (1 : ℝ) := rpow_le_rpow_of_exponent_ge (by positivity) h4 (by linarith)
                _ = _ := rpow_one _
          rwa [div_rpow hV ht0.le, div_le_iff₀ (rpow_pos_of_pos ht0 _)] at h2
        linarith
      · show (1 - exp (-(m - V))) * exp (b * t) ≤ exp (b * t) - exp (b * V)
        have h1 : exp (b * V) ≤ exp (-(m - V)) * exp (b * t) := by
          rw [← exp_add, exp_le_exp]
          nlinarith
        linarith
    have whole : δ₂ * exp (b * B.scale M) / b ≤ ∫ t in m..M, B.φ b t := by
      rw [φ_integral hbS hb0.ne']
      refine div_le_div_of_nonneg_right ?_ hb0.le
      cases B
      · show (1 - m / M) * exp (b * log M) ≤ M ^ b - m ^ b
        have e1 : exp (b * log M) = M ^ b := by rw [rpow_def_of_pos hM0, mul_comm]
        have h1 : (m / M) ^ b ≤ m / M := by
          have h4 : m / M ≤ 1 := (div_le_one hM0).2 hm2.le
          calc (m / M) ^ b ≤ (m / M) ^ (1 : ℝ) := rpow_le_rpow_of_exponent_ge (by positivity) h4 (by linarith)
            _ = _ := rpow_one _
        rw [div_rpow hm0.le hM0.le, div_le_iff₀ (rpow_pos_of_pos hM0 _)] at h1
        rw [e1]; linarith
      · show (1 - exp (-(M - m))) * exp (b * M) ≤ exp (b * M) - exp (b * m)
        have h1 : exp (b * m) ≤ exp (-(M - m)) * exp (b * M) := by
          rw [← exp_add, exp_le_exp]
          nlinarith
        linarith
    have ithere := h.risk_there l hbS s
    have φthere := h.φ_there l hbS
    have sub : Set.uIcc m M ⊆ Set.uIcc V M := by
      rw [Set.uIcc_of_le hm2.le, Set.uIcc_of_le hVM.le]; exact Set.Icc_subset_Icc_left hm1.le
    calc δ₁ * δ₂ * exp (b * B.scale M) / b = δ₁ * (δ₂ * exp (b * B.scale M) / b) := by ring
      _ ≤ δ₁ * ∫ t in m..M, B.φ b t := mul_le_mul_of_nonneg_left whole d1.le
      _ = ∫ t in m..M, δ₁ * B.φ b t := (intervalIntegral.integral_const_mul _ _).symm
      _ ≤ ∫ t in m..M, max (inten (B.φ b) s (S.hist l) t) 0 := by
          refine intervalIntegral.integral_mono_on hm2.le ((φthere.mono_set sub).const_mul _) (ithere.mono_set sub) fun t ht => ?_
          refine (share t ht.1).trans (le_trans ?_ (le_max_left _ _))
          exact le_inten hs (B.φ_nonneg b hV) (fun u hu => rises u (h.before l u hu).1.le (h.before l u hu).2) t
      _ ≤ ∫ t in V..M, max (inten (B.φ b) s (S.hist l) t) 0 := by
          refine intervalIntegral.integral_mono_interval hm1.le hm2.le le_rfl ?_ ithere
          exact Eventually.of_forall fun t => le_max_right _ _
  choose δ hδ0 hδ using one
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  obtain ⟨r₁, hr₁⟩ := Finite.exists_min δ
  refine ⟨δ r₁, hδ0 r₁, fun r s hs b hb => le_trans ?_ (hδ r s hs b hb)⟩
  have hb0 : 0 < b := by linarith
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (hr₁ r) (exp_pos _).le) hb0.le

/-- **Theorem 12** of repair.rst, a shape that goes to `∞`: the likelihood is at most `N log b - c b` and a number, for some `c > 0`. -/
lemma ari_large (h : S.Legal) (hs : ¬S.Separates) (hl : ¬S.AllLast B) : ∃ c > 0, ∃ C, ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ b, 2 ≤ b →
    (∀ r, S.fail r = true → 0 < inten (B.φ b) s (S.hist r) (S.hi r)) → ∀ θ, S.logLik B s b θ ≤ fails S * log b - c * b + C := by
  obtain ⟨δ, hδ0, hδ⟩ := exists_last_share h B
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  set j := δ / Fintype.card ι
  have hj : 0 < j := by positivity
  -- how much before its item's last age a failure is, on the baseline's scale, and what is missed
  set gap : ι → ℝ := fun r => if S.fail r then B.scale (S.hi (S.last r)) - B.scale (S.hi r) else 0
  have mono : ∀ r, B.scale (S.hi r) ≤ B.scale (S.hi (S.last r)) := fun r => by
    cases B
    · exact log_le_log (h.hi_pos r) (h.last_hi r)
    · exact h.last_hi r
  have gap0 : ∀ r, 0 ≤ gap r := fun r => by
    simp only [gap]; split_ifs
    · exact sub_nonneg.2 (mono r)
    · exact le_rfl
  set x : ι → ℝ := fun r => exp (B.scale (S.hi (S.last r)))
  have hx : ∀ r, 0 < x r := fun r => exp_pos _
  set A := alone S x
  have hA : A.Legal := alone_legal h hx
  have logu : ∀ r, log (A.u r 0) = B.scale (S.hi (S.last r)) := fun r => by rw [alone_u, log_exp]
  obtain ⟨c, hc, key⟩ : ∃ c > 0, ∀ e, c ≤ ∑ r, gap r + RepairAra.missed A 0 e := by
    have m0 : ∀ e, 0 ≤ RepairAra.missed A 0 e := fun e => sum_nonneg fun r _ => RepairAra.missed_term_nonneg 0 e r
    by_cases hall : ∀ r, S.fail r = true → S.hi r = S.hi (S.last r)
    · have h1 : ¬A.OneAge 0 := fun ⟨e, h1, h2⟩ => hl ⟨hall, e, fun r hr => by rw [← logu]; exact h1 r hr, fun r => by rw [← logu]; exact h2 r⟩
      obtain ⟨c, hc, h2⟩ := RepairAra.exists_missed hA (alone_untied hx) (by rwa [alone_separates]) isCompact_singleton
        (fun q (hq : q ∈ ({0} : Set ℝ)) => (Set.mem_singleton_iff.1 hq).ge) fun q hq => by rw [Set.mem_singleton_iff.1 hq]; exact h1
      exact ⟨c, hc, fun e => (h2 0 rfl e).trans (le_add_of_nonneg_left (sum_nonneg fun r _ => gap0 r))⟩
    · push Not at hall
      obtain ⟨r, hr, hne⟩ := hall
      have hlt : B.scale (S.hi r) < B.scale (S.hi (S.last r)) := by
        have h3 := lt_of_le_of_ne (h.last_hi r) hne
        cases B
        · exact log_lt_log (h.hi_pos r) h3
        · exact h3
      have h2 : 0 < gap r := by simp only [gap, hr, ite_true]; linarith
      exact ⟨gap r, h2, fun e => le_add_of_le_of_nonneg (single_le_sum (fun r _ => gap0 r) (mem_univ r)) (m0 e)⟩
  set U := ∑ r, |log (S.hi r)|
  have hU : ∀ r, |log (S.hi r)| ≤ U := fun r => single_le_sum (f := fun r => |log (S.hi r)|) (fun r _ => abs_nonneg _) (mem_univ r)
  set C := |3 * (-log (j / 3) - 1)| + |(-log j - 1)| + U
  refine ⟨c, hc, Fintype.card ι * C, fun s hs' b hb hd θ => ?_⟩
  have hb0 : 0 < b := by linarith
  obtain ⟨e, rfl⟩ := RepairAra.exists_gathered hb0 θ
  have hη : ∀ r, S.eta (RepairAra.gathered b e) r = log b - b * S.eta e r := fun r => by
    simp only [Rows.eta, RepairAra.gathered, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, zero_add, dotProduct_smul, smul_eq_mul]
    ring
  have h1 := sum_share h (B := B) (R := S.last) (fun r => (h.same r).2) s b (RepairAra.gathered b e)
  have row : ∀ r, (if S.fail r then S.eta (RepairAra.gathered b e) r + log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) -
      exp (S.eta (RepairAra.gathered b e) r) * (S.risk B (S.last r) s b / Fintype.card ι) ≤ (if S.fail r then log b else 0) - b * gap r -
        b * ((if S.fail r then |B.scale (S.hi (S.last r)) - S.eta e r| else 0) + max (B.scale (S.hi (S.last r)) - S.eta e r) 0) + C := fun r => by
    set w := B.scale (S.hi (S.last r)) - S.eta e r
    have h2 : j * exp (b * w) ≤ exp (S.eta (RepairAra.gathered b e) r) * (S.risk B (S.last r) s b / Fintype.card ι) := by
      have h3 := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (hδ r s hs' b hb) hn.le) (exp_pos (S.eta (RepairAra.gathered b e) r)).le
      refine le_trans (le_of_eq ?_) h3
      rw [hη, sub_eq_add_neg, exp_add, exp_log hb0]
      have e4 : exp (b * w) = exp (-(b * S.eta e r)) * exp (b * B.scale (S.hi (S.last r))) := by
        rw [← exp_add]; congr 1; simp only [w]; ring
      rw [e4]; simp only [j]; field_simp
    have hC0 : 0 ≤ C := by simp only [C]; have := (abs_nonneg _).trans (hU r); positivity
    by_cases hf : S.fail r = true
    · simp only [gap, hf, ite_true]
      have h4 : log (inten (B.φ b) s (S.hist r) (S.hi r)) ≤ b * B.scale (S.hi r) + U := by
        refine (log_le_log (hd r hf) (inten_le hs' (h.hist_nonneg r b) (S.hi r))).trans ?_
        rw [log_φ B b (h.hi_pos r)]
        have h5 := hU r
        cases B
        · simp only [Base.scale]; linarith [neg_abs_le (log (S.hi r))]
        · simp only [Base.scale]; linarith [abs_nonneg (log (S.hi r))]
      rw [hη] at h2 ⊢
      rcases le_total 0 w with h0 | h0
      · rw [abs_of_nonneg h0, max_eq_left h0]
        have := RepairAra.three_sub_mul_exp_le hj (b * w)
        simp only [C, w] at this h2 ⊢
        linarith [le_abs_self (3 * (-log (j / 3) - 1)), abs_nonneg (-log j - 1)]
      · rw [abs_of_nonpos h0, max_eq_right h0]
        have := mul_pos hj (exp_pos (b * w))
        simp only [C, w] at this h2 ⊢
        linarith [abs_nonneg (3 * (-log (j / 3) - 1)), abs_nonneg (-log j - 1)]
    · simp only [gap, hf, Bool.false_eq_true, ite_false]
      rcases le_total 0 w with h0 | h0
      · rw [max_eq_left h0]
        have := RepairBest.neg_mul_exp_le hj (b * w)
        simp only [C]
        linarith [le_abs_self (-log j - 1), abs_nonneg (3 * (-log (j / 3) - 1)), (abs_nonneg _).trans (hU r)]
      · rw [max_eq_right h0]
        have := mul_pos hj (exp_pos (b * w))
        linarith
  calc S.logLik B s b (RepairAra.gathered b e) ≤ ∑ r, ((if S.fail r then S.eta (RepairAra.gathered b e) r +
        log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) -
          exp (S.eta (RepairAra.gathered b e) r) * (S.risk B (S.last r) s b / Fintype.card ι)) := by
        rw [Rows.logLik, sum_sub_distrib]; linarith
    _ ≤ _ := sum_le_sum fun r _ => row r
    _ = fails S * log b - b * (∑ r, gap r + RepairAra.missed A 0 e) + Fintype.card ι * C := by
        have e5 : RepairAra.missed A 0 e = ∑ r, ((if S.fail r then |B.scale (S.hi (S.last r)) - S.eta e r| else 0) +
            max (B.scale (S.hi (S.last r)) - S.eta e r) 0) := by
          rw [RepairAra.missed]
          exact sum_congr rfl fun r _ => by rw [logu]; rfl
        rw [e5, sum_add_distrib, sum_sub_distrib, sum_sub_distrib, sum_fail_const, ← mul_sum, ← mul_sum, sum_const, card_univ, nsmul_eq_mul]
        ring
    _ ≤ _ := by linarith [mul_le_mul_of_nonneg_left (key e) hb0.le, mul_comm c b]

/-! ## They are enough: the middle -/

omit [Fintype ι] in
lemma continuousOn_φ {t : ℝ} (ht : 0 < t) : Continuous fun b => B.φ b t := by
  cases B
  · exact (continuous_const.rpow (by fun_prop : Continuous fun b : ℝ => b - 1) fun _ => Or.inl ht.ne')
  · exact (by fun_prop : Continuous fun b : ℝ => exp (b * t))

omit [Fintype ι] in
/-- The intensity at an age above 0 is continuous in both parameters. -/
lemma continuous_inten (h : S.Legal) (r : ι) {t : ℝ} (ht : 0 < t) :
    Continuous fun P : ℝ × ℝ => inten (B.φ P.2) P.1 (S.hist r) t := by
  unfold inten
  refine ((continuousOn_φ ht).comp continuous_snd).sub ((by fun_prop : Continuous fun P : ℝ × ℝ => 1 - P.1).mul
    (continuous_finsetSum _ fun j hj => ?_))
  exact (continuous_fst.pow j).mul ((continuousOn_φ (h.before r _ (getD_mem hj)).1).comp continuous_snd)

omit [Fintype ι] in
/-- What a row takes off is continuous in both parameters. -/
lemma continuousOn_risk (h : S.Legal) (r : ι) : ContinuousOn (fun P : ℝ × ℝ => S.risk B r P.1 P.2) (Set.univ ×ˢ B.shapes) := by
  rcases h.start r with e | hlo
  · have eq : ∀ s b, S.risk B r s b = ∫ t in (0 : ℝ)..S.hi r, B.φ b t := fun s b => by
      have := h.risk_first (B := B) r s b; rwa [e] at this
    simp only [eq]
    cases B
    · refine ContinuousOn.congr (f := fun P : ℝ × ℝ => S.hi r ^ P.2 / P.2) (fun P hP => ?_) fun P hP => ?_
      · have hb : (0 : ℝ) < P.2 := hP.2
        exact ((continuousAt_const.rpow continuousAt_snd (Or.inr hb)).div continuousAt_snd hb.ne').continuousWithinAt
      · have hb : (0 : ℝ) < P.2 := hP.2
        show ∫ t in (0 : ℝ)..S.hi r, Base.power.φ P.2 t = _
        rw [φ_integral (B := .power) hP.2 hb.ne', zero_rpow hb.ne', sub_zero]
    · have : Continuous fun P : ℝ × ℝ => ∫ t in (0 : ℝ)..S.hi r, exp (P.2 * t) :=
        intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (f := fun (P : ℝ × ℝ) t => exp (P.2 * t))
          (by unfold Function.uncurry; fun_prop) _ _
      exact this.continuousOn
  · -- the ages are above `lo > 0`: put the larger of `t` and `lo` for `t`
    have c1 : Continuous fun Q : (ℝ × ℝ) × ℝ => B.φ Q.1.2 (max Q.2 (S.lo r)) := by
      have hne : ∀ Q : (ℝ × ℝ) × ℝ, max Q.2 (S.lo r) ≠ 0 := fun Q => (hlo.trans_le (le_max_right _ _)).ne'
      cases B
      · exact (by fun_prop : Continuous fun Q : (ℝ × ℝ) × ℝ => max Q.2 (S.lo r)).rpow
          (by fun_prop : Continuous fun Q : (ℝ × ℝ) × ℝ => Q.1.2 - 1) fun Q => Or.inl (hne Q)
      · exact (by fun_prop : Continuous fun Q : (ℝ × ℝ) × ℝ => exp (Q.1.2 * max Q.2 (S.lo r)))
    have c2 : Continuous fun Q : (ℝ × ℝ) × ℝ => (1 - Q.1.1) * ∑ j ∈ range (S.hist r).length, Q.1.1 ^ j * B.φ Q.1.2 ((S.hist r).getD j 0) := by
      refine (by fun_prop : Continuous fun Q : (ℝ × ℝ) × ℝ => 1 - Q.1.1).mul (continuous_finsetSum _ fun j hj => ?_)
      exact ((continuous_fst.comp continuous_fst).pow j).mul
        ((continuousOn_φ (h.before r _ (getD_mem hj)).1).comp (continuous_snd.comp continuous_fst))
    have c : Continuous fun P : ℝ × ℝ => ∫ t in S.lo r..S.hi r,
        max (B.φ P.2 (max t (S.lo r)) - (1 - P.1) * ∑ j ∈ range (S.hist r).length, P.1 ^ j * B.φ P.2 ((S.hist r).getD j 0)) 0 :=
      intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (f := fun (P : ℝ × ℝ) t =>
        max (B.φ P.2 (max t (S.lo r)) - (1 - P.1) * ∑ j ∈ range (S.hist r).length, P.1 ^ j * B.φ P.2 ((S.hist r).getD j 0)) 0)
        ((c1.sub c2).max continuous_const) _ _
    refine c.continuousOn.congr fun P _ => ?_
    refine intervalIntegral.integral_congr fun t ht => ?_
    rw [Set.uIcc_of_le (h.lo_le r)] at ht
    show max (inten _ _ _ _) 0 = max _ 0
    rw [inten, max_eq_left ht.1]

/-- With the shapes that are as good as one point in a closed and bounded set, there is a highest point. -/
lemma ari_exists (h : S.Legal) (hs : ¬S.Separates) {Sh K : Set ℝ} (hSh : Sh ⊆ B.shapes) (hK : IsCompact K) (hKS : K ⊆ Sh) {b₀ : ℝ} (hb₀ : b₀ ∈ Sh)
    (hin : ∀ P ∈ S.Dom B Sh, S.logLik B 1 b₀ 0 ≤ S.logLik B P.1 P.2.1 P.2.2 → P.2.1 ∈ K) : S.HasBest B Sh := by
  set M := S.logLik B 1 b₀ 0
  obtain ⟨r₀, -⟩ := h.some_fail
  have : Nonempty ι := ⟨r₀⟩
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hbK : b₀ ∈ K := hin _ (one_mem_dom h hb₀ 0) le_rfl
  -- a floor of the integrals of the first rows, and a ceiling of the logs of the baseline
  have floor : ∀ r, ∃ j > 0, ∀ b ∈ K, ∀ s, j ≤ S.risk B (S.first r) s b := fun r => by
    have c : ContinuousOn (fun b => S.risk B (S.first r) 0 b) K :=
      (continuousOn_risk h (S.first r)).comp (f := fun b : ℝ => ((0 : ℝ), b)) (by fun_prop) fun b hb => ⟨Set.mem_univ _, hSh (hKS hb)⟩
    obtain ⟨b, hb, hmin⟩ := hK.exists_isMinOn ⟨b₀, hbK⟩ c
    refine ⟨S.risk B (S.first r) 0 b, ?_, fun b' hb' s => ?_⟩
    · show 0 < S.risk B (S.first r) 0 b
      rw [h.risk_first]
      have there := h.φ_there (S.first r) (B := B) (hSh (hKS hb))
      rw [(h.first_lo r).1] at there
      exact intervalIntegral.intervalIntegral_pos_of_pos_on there (fun t ht => B.φ_pos b ht.1) (h.first_lo r).2.1
    · have := isMinOn_iff.1 hmin b' hb'
      simp only [h.risk_first] at this ⊢
      exact this
  choose j hj0 hj using floor
  obtain ⟨r₁, hr₁⟩ := Finite.exists_min j
  have ceil : ∀ r, ∃ C, ∀ b ∈ K, log (B.φ b (S.hi r)) ≤ C := fun r => by
    have c : ContinuousOn (fun b => log (B.φ b (S.hi r))) K :=
      ((continuousOn_φ (B := B) (h.hi_pos r)).log fun b => (B.φ_pos b (h.hi_pos r)).ne').continuousOn
    obtain ⟨C, hC⟩ := (hK.image_of_continuousOn c).bddAbove
    exact ⟨C, fun b hb => hC (Set.mem_image_of_mem _ hb)⟩
  choose C hC using ceil
  set D := ∑ r, |C r|
  have hCD : ∀ r, C r ≤ D := fun r => (le_abs_self _).trans (single_le_sum (f := fun r => |C r|) (fun r _ => abs_nonneg _) (mem_univ r))
  have hD0 : 0 ≤ D := sum_nonneg fun r _ => abs_nonneg _
  have hjn : 0 < j r₁ / Fintype.card ι := div_pos (hj0 r₁) hn
  obtain ⟨R, hR⟩ := constant_bounded h hs hjn (M - fails S * D)
  have ball : ∀ P ∈ S.Dom B Sh, M ≤ S.logLik B P.1 P.2.1 P.2.2 → ‖P.2.2‖ ≤ R := fun P hP hM => by
    have h1 := le_constant h (B := B) hP.1 (fun r => (hr₁ r).trans (hj r _ (hin P hP hM) P.1)) hP.2.2
      (C := D) (fun r _ => (hC r _ (hin P hP hM)).trans (hCD r)) P.2.2
    exact hR _ (by linarith)
  -- a bound on every `η`, and so a floor of the intensity at every failure
  have cη : ∀ r, Continuous fun θ => S.eta θ r := fun r => by unfold Rows.eta; fun_prop
  have hA : ∀ r, ∃ A, ∀ θ ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R, |S.eta θ r| ≤ A := fun r => by
    obtain ⟨A, hA⟩ := ((isCompact_closedBall (0 : ℝ × (Fin p → ℝ)) R).image (cη r).abs).bddAbove
    exact ⟨A, fun θ hθ => hA (Set.mem_image_of_mem _ hθ)⟩
  choose A hA using hA
  set E := ∑ r, |A r|
  have hAE : ∀ r, ∀ θ ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R, |S.eta θ r| ≤ E := fun r θ hθ =>
    ((hA r θ hθ).trans (le_abs_self _)).trans (single_le_sum (f := fun r => |A r|) (fun r _ => abs_nonneg _) (mem_univ r))
  have hE : 0 ≤ E := sum_nonneg fun r _ => abs_nonneg _
  set ε := exp (M - Fintype.card ι * (E + D) - E)
  have alive : ∀ P ∈ S.Dom B Sh, M ≤ S.logLik B P.1 P.2.1 P.2.2 → ∀ r, S.fail r = true → ε ≤ inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r) :=
    fun P hP hM r hf => by
      have hθ : P.2.2 ∈ Metric.closedBall (0 : ℝ × (Fin p → ℝ)) R := by simpa using ball P hP hM
      set f : ι → ℝ := fun r => (if S.fail r then S.eta P.2.2 r + log (inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r)) else 0) -
        exp (S.eta P.2.2 r) * S.risk B r P.1 P.2.1
      have t0 : ∀ r, 0 ≤ exp (S.eta P.2.2 r) * S.risk B r P.1 P.2.1 := fun r => mul_nonneg (exp_pos _).le (h.risk_nonneg r _ _)
      have hup : ∀ r, f r ≤ E + D := fun r => by
        simp only [f]
        by_cases hf : S.fail r = true
        · rw [ite_eq_left hf]
          have h1 := log_le_log (hP.2.2 r hf) (inten_le hP.1 (h.hist_nonneg r P.2.1) (S.hi r))
          linarith [t0 r, (hC r _ (hin P hP hM)).trans (hCD r), le_abs_self (S.eta P.2.2 r), hAE r _ hθ]
        · rw [ite_eq_right hf]; linarith [t0 r]
      have h2 := RepairBest.term_ge (add_nonneg hE hD0) hup (hM.trans_eq (by simp only [f]; rw [sum_sub_distrib]; rfl)) r
      simp only [f, hf, ite_true] at h2
      rw [← le_log_iff_exp_le (hP.2.2 r hf)]
      linarith [t0 r, le_abs_self (S.eta P.2.2 r), hAE r _ hθ]
  set W : Set (ℝ × ℝ × (ℝ × (Fin p → ℝ))) := (Set.Icc 0 1 ×ˢ (K ×ˢ Metric.closedBall 0 R)) ∩
    {P | ∀ r, S.fail r = true → ε ≤ inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r)}
  have cI : ∀ r, Continuous fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r) := fun r =>
    (continuous_inten h r (h.hi_pos r)).comp (continuous_fst.prodMk (continuous_fst.comp continuous_snd))
  have hW : IsCompact W := by
    refine (isCompact_Icc.prod (hK.prod (isCompact_closedBall _ _))).inter_right ?_
    simp only [Set.setOf_forall]
    exact isClosed_iInter fun r => isClosed_iInter fun _ => isClosed_le continuous_const (cI r)
  have hWD : W ⊆ S.Dom B Sh := fun P hP => ⟨hP.1.1, hKS hP.1.2.1, fun r hf => (exp_pos _).trans_le (hP.2 r hf)⟩
  have cont : ContinuousOn (fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => S.logLik B P.1 P.2.1 P.2.2) W := by
    unfold Rows.logLik
    have cη' : ∀ r, Continuous fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => S.eta P.2.2 r := fun r => (cη r).comp (continuous_snd.comp continuous_snd)
    have cr : ∀ r, ContinuousOn (fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => S.risk B r P.1 P.2.1) W := fun r =>
      ContinuousOn.comp (g := fun P : ℝ × ℝ => S.risk B r P.1 P.2) (continuousOn_risk h r)
        (f := fun P : ℝ × ℝ × (ℝ × (Fin p → ℝ)) => (P.1, P.2.1)) (by fun_prop) fun P hP => ⟨Set.mem_univ _, hSh (hKS hP.1.2.1)⟩
    refine ContinuousOn.sub (continuousOn_finsetSum _ fun r _ => ?_) (continuousOn_finsetSum _ fun r _ => (cη' r).rexp.continuousOn.mul (cr r))
    cases hf : S.fail r
    · simpa using continuousOn_const
    · simp only [ite_true]
      exact (cη' r).continuousOn.add ((cI r).continuousOn.log fun P hP => ((exp_pos _).trans_le (hP.2 r hf)).ne')
  obtain ⟨P, hP⟩ := GeneralBest.exists_highest_of_bounded (J := S.Dom B Sh) (f := fun P => S.logLik B P.1 P.2.1 P.2.2) hW hWD cont
    (x₀ := (1, b₀, 0)) (one_mem_dom h hb₀ 0) fun P hP hM =>
      ⟨⟨hP.1, hin P hP hM, by simpa using ball P hP hM⟩, alive P hP hM⟩
  exact ⟨P, hP.1, hP.2⟩

/-- **Theorem 12** of repair.rst, of rows: a highest point exactly when the covariates do not separate and it is not so that every failure is at its
item's last age with these on a line. -/
theorem repair_ari_best (h : S.Legal) : S.HasBest B B.shapes ↔ ¬S.Separates ∧ ¬S.AllLast B := by
  refine ⟨fun hbest => ⟨fun hs => ari_no_best_of_separates h le_rfl hs hbest, fun hl => ?_⟩, fun ⟨hs, hl⟩ => ?_⟩
  · obtain ⟨P, -, hP⟩ := hbest
    obtain ⟨b, hb, θ, hlt⟩ := ari_no_ceiling_of_allLast h hl (S.logLik B P.1 P.2.1 P.2.2)
    have hbS : b ∈ B.shapes := by
      cases B
      · exact show (0 : ℝ) < b by linarith
      · exact Set.mem_univ _
    exact absurd (hP _ (one_mem_dom h hbS θ)) (not_le.2 hlt)
  · have hN : (0 : ℝ) < fails S := by exact_mod_cast fails_pos h
    obtain ⟨c, hc, C, hC⟩ := ari_large h hs hl
    set M := S.logLik B 1 1 0
    -- past some shape nothing is as good
    set b₁ := max 2 ((fails S * (-log (c / (2 * fails S)) - 1) + C - M) / (c / 2))
    have high : ∀ P ∈ S.Dom B B.shapes, M ≤ S.logLik B P.1 P.2.1 P.2.2 → P.2.1 ≤ b₁ := fun P hP hM => by
      rcases le_total P.2.1 2 with h2 | h2
      · exact h2.trans (le_max_left _ _)
      · refine le_trans ?_ (le_max_right _ _)
        have hb : 0 < P.2.1 := by linarith
        rw [le_div_iff₀ (by positivity)]
        have h3 := RepairBest.sub_mul_exp_le (show 0 < c / (2 * fails S) by positivity) (log P.2.1)
        rw [exp_log hb] at h3
        have h4 := mul_le_mul_of_nonneg_left h3 hN.le
        have h5 : (fails S : ℝ) * (log P.2.1 - c / (2 * fails S) * P.2.1) = fails S * log P.2.1 - c / 2 * P.2.1 := by field_simp
        linarith [hC P.1 hP.1 P.2.1 h2 hP.2.2 P.2.2]
    cases B
    · obtain ⟨D, hD⟩ := power_small h
      set b₀ := min 1 (exp ((M - D) / fails S))
      have hb₀ : 0 < b₀ := lt_min one_pos (exp_pos _)
      refine ari_exists h hs (K := Set.Icc b₀ b₁) le_rfl isCompact_Icc (fun b hb => show (0 : ℝ) < b from hb₀.trans_le hb.1)
        (show (0 : ℝ) < 1 from one_pos) fun P hP hM => ⟨?_, high P hP hM⟩
      have hb : 0 < P.2.1 := hP.2.1
      rcases le_total P.2.1 1 with h2 | h2
      · refine (min_le_right _ _).trans ?_
        rw [← le_log_iff_exp_le hb, div_le_iff₀ hN]
        linarith [hD P.1 hP.1 P.2.1 hb h2 hP.2.2 P.2.2, mul_comm (log P.2.1) (fails S : ℝ)]
      · exact (min_le_left _ _).trans h2
    · obtain ⟨d, hd, D, hD⟩ := cox_small h
      set b₀ := max 1 ((fails S * (-log (d / (2 * fails S)) - 1) + D - M) / (d / 2))
      refine ari_exists h hs (K := Set.Icc (-b₀) b₁) le_rfl isCompact_Icc (Set.subset_univ _) (Set.mem_univ (1 : ℝ))
        fun P hP hM => ⟨?_, high P hP hM⟩
      rcases le_total (-1) P.2.1 with h2 | h2
      · have : 1 ≤ b₀ := le_max_left _ _
        linarith
      · rw [neg_le]
        refine le_trans ?_ (le_max_right _ _)
        have hb : 0 < -P.2.1 := by linarith
        rw [le_div_iff₀ (by positivity)]
        have h3 := RepairBest.sub_mul_exp_le (show 0 < d / (2 * fails S) by positivity) (log (-P.2.1))
        rw [exp_log hb] at h3
        have h4 := mul_le_mul_of_nonneg_left h3 hN.le
        have h5 : (fails S : ℝ) * (log (-P.2.1) - d / (2 * fails S) * -P.2.1) = fails S * log (-P.2.1) - d / 2 * -P.2.1 := by field_simp
        linarith [hD P.1 hP.1 P.2.1 h2 hP.2.2 P.2.2]

/-- **Theorem 12** of repair.rst, "with a constant baseline 1 alone" (a power law whose `b` is known to be 1), of rows. -/
theorem repair_ari_constant (h : S.Legal) : S.HasBest .power {1} ↔ ¬S.Separates := by
  have sub : ({1} : Set ℝ) ⊆ Base.power.shapes := fun b hb => by rw [Set.mem_singleton_iff.1 hb]; exact show (0 : ℝ) < 1 from one_pos
  exact ⟨fun hbest hs => ari_no_best_of_separates h sub hs hbest,
    fun hs => ari_exists h hs sub isCompact_singleton le_rfl rfl fun P hP _ => hP.2.1⟩

#print axioms ari_no_best_of_separates
#print axioms ari_no_ceiling_of_allLast
#print axioms repair_ari_best
#print axioms repair_ari_constant

end Surpyval.RepairAriBest
