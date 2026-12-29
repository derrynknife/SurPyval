import SurpyvalProofs.RepairAriBest
import SurpyvalProofs.RepairHand

/-!
# Imperfect repair: the bounds outside the box (`docs/proofs/repair.rst`, under Theorem 13, and "The height of the edges")

What a fit of ARI, or of Kijima or ARA with one covariate, that is said to be proven rests on beside the search in boxes: a number that no
likelihood outside the box passes. The rows are in groups, each with a scale of its own (`ariScaled`); a covariate's values taken as groups are no
less likely, as `ari_le_scaled` says.
-/

open Finset Real MeasureTheory

namespace Surpyval.RepairOutside

open RepairAri
open RepairAriBest (fails)

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ} {B : Base}

/-- The ARI log-likelihood with a scale for each group. -/
noncomputable def ariScaled (S : Rows ι p) (G : ι → γ) (B : Base) (s b : ℝ) (η : γ → ℝ) : ℝ :=
  (∑ r, if S.fail r then η (G r) + log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) - ∑ r, exp (η (G r)) * S.risk B r s b

/-- The number of failures of a group. -/
def groupCount (S : Rows ι p) (G : ι → γ) (g : γ) : ℕ := #{r | G r = g ∧ S.fail r = true}

/-- With the values of the covariates as groups, the likelihood is one of these. -/
lemma ari_le_scaled (s b : ℝ) (θ : ℝ × (Fin p → ℝ)) {η : γ → ℝ} (h : ∀ r, S.eta θ r = η (G r)) : S.logLik B s b θ = ariScaled S G B s b η := by
  simp only [Rows.logLik, ariScaled, h]

/-- What the failures' own numbers add up to, group by group. -/
lemma sum_fail_groups (f : γ → ℝ) : ∑ g, (groupCount S G g : ℝ) * f g = ∑ r, if S.fail r then f (G r) else 0 := by
  rw [← sum_fiberwise (s := univ) (g := G)]
  refine sum_congr rfl fun g _ => ?_
  rw [groupCount, ← nsmul_eq_mul, ← sum_const, ← filter_filter, sum_filter]
  exact sum_congr rfl fun r hr => by rw [(mem_filter.1 hr).2]

/-- With floors `e` of the groups' integrals, the likelihood is at most what comes of them at the best scales. -/
lemma le_of_floors (h : S.Legal) {s b : ℝ} (e : γ → ℝ) (he : ∀ g, 0 < groupCount S G g → 0 < e g ∧ e g ≤ ∑ r with G r = g, S.risk B r s b)
    (η : γ → ℝ) : ariScaled S G B s b η ≤ (∑ r, if S.fail r then log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) +
      ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (e g)) := by
  have e1 : ariScaled S G B s b η = (∑ r, if S.fail r then log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) +
      ∑ g, ((groupCount S G g : ℝ) * η g - exp (η g) * ∑ r with G r = g, S.risk B r s b) := by
    rw [ariScaled, sum_sub_distrib, sum_fail_groups, add_sub_assoc', ← sum_add_distrib]
    congr 1
    · exact sum_congr rfl fun r _ => by split_ifs <;> ring
    · rw [← sum_fiberwise (s := univ) (g := G)]
      refine sum_congr rfl fun g _ => ?_
      rw [mul_sum]
      exact sum_congr rfl fun r hr => by rw [(mem_filter.1 hr).2]
  rw [e1]
  refine add_le_add_right (sum_le_sum fun g _ => ?_) _
  rcases Nat.eq_zero_or_pos (groupCount S G g) with h0 | h0
  · rw [h0, Nat.cast_zero, zero_mul, zero_mul, zero_sub]
    exact neg_nonpos.2 (mul_nonneg (exp_pos _).le (sum_nonneg fun r _ => h.risk_nonneg r s b))
  · obtain ⟨h1, h2⟩ := he g h0
    have hn : (0 : ℝ) < groupCount S G g := by exact_mod_cast h0
    have h3 := mul_le_mul_of_nonneg_left h2 (exp_pos (η g)).le
    have h4 := add_one_le_exp (η g + log (e g) - log (groupCount S G g))
    rw [exp_sub, exp_add, exp_log h1, exp_log hn, le_div_iff₀ hn] at h4
    linarith

/-- `N log b - b σ` falls from `b = N / σ` on. -/
lemma line_falls {N σ b b' : ℝ} (hN : 0 ≤ N) (hb : 0 < b) (h : N ≤ b * σ) (hle : b ≤ b') : N * log b' - b' * σ ≤ N * log b - b * σ := by
  have hb' : 0 < b' := hb.trans_le hle
  have h1 := log_le_sub_one_of_pos (div_pos hb' hb)
  rw [log_div hb'.ne' hb.ne'] at h1
  have h2 := mul_le_mul_of_nonneg_left h1 hN
  have h3 : N * (b' / b - 1) ≤ b * σ * (b' / b - 1) := mul_le_mul_of_nonneg_right h (sub_nonneg.2 ((one_le_div hb).2 hle))
  have h4 : b * σ * (b' / b - 1) = b' * σ - b * σ := by field_simp
  linarith

/-! ## A large shape -/

/-- The bracket of the page for a power law: the share of `M ^ b / b` that a row from `r M` to `M` has at least. -/
noncomputable def sharePower (r b : ℝ) : ℝ := 1 - r ^ b - b * (1 - r) * r ^ (b - 1)

lemma sharePower_eq {r b : ℝ} (hr : 0 ≤ r) (hb : 1 ≤ b) : sharePower r b = 1 - r ^ (b - 1) * (r + b * (1 - r)) := by
  have : r ^ b = r ^ (b - 1) * r := by rw [← rpow_add_one' hr (by linarith)]; congr 1; ring
  rw [sharePower, this]; ring

/-- **Theorem 13** of repair.rst, "The bracket rises with `b ≥ 1`", and it is above 0 past 1. -/
theorem sharePower_rises {r b b' : ℝ} (hr : 0 ≤ r) (hr1 : r < 1) (hb : 1 < b) (hle : b ≤ b') : 0 < sharePower r b ∧ sharePower r b ≤ sharePower r b' := by
  have bend : ∀ h, 0 < h → r ^ h ≤ exp (-(h * (1 - r))) := fun h hh => by
    rcases hr.eq_or_lt with rfl | h0
    · rw [zero_rpow hh.ne']; exact (exp_pos _).le
    · rw [rpow_def_of_pos h0]
      refine exp_le_exp.2 ?_
      nlinarith [log_le_sub_one_of_pos h0]
  rw [sharePower_eq hr hb.le, sharePower_eq hr (hb.le.trans hle)]
  constructor
  · have h1 := bend (b - 1) (by linarith)
    have hx : 0 < (b - 1) * (1 - r) := mul_pos (by linarith) (by linarith)
    have h2 := add_one_lt_exp hx.ne'
    have h3 : r + b * (1 - r) = (b - 1) * (1 - r) + 1 := by ring
    rw [h3, sub_pos]
    calc _ ≤ exp (-((b - 1) * (1 - r))) * ((b - 1) * (1 - r) + 1) := mul_le_mul_of_nonneg_right h1 (by linarith)
      _ < exp (-((b - 1) * (1 - r))) * exp ((b - 1) * (1 - r)) := mul_lt_mul_of_pos_left h2 (exp_pos _)
      _ = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
  · refine sub_le_sub_left ?_ 1
    rcases hle.eq_or_lt with rfl | hlt
    · exact le_rfl
    · set A := r + b * (1 - r)
      set y := (b' - b) * (1 - r)
      have hy : 0 ≤ y := mul_nonneg (by linarith) (by linarith)
      have hA : 1 ≤ A := by simp only [A]; nlinarith
      have h1 : r ^ (b' - 1) = r ^ (b - 1) * r ^ (b' - b) := by rw [← rpow_add' hr (by linarith)]; congr 1; ring
      have h2 : r + b' * (1 - r) = A + y := by simp only [A, y]; ring
      rw [h1, h2, mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (rpow_nonneg hr _)
      calc r ^ (b' - b) * (A + y) ≤ exp (-y) * (A + y) := mul_le_mul_of_nonneg_right (bend _ (by linarith)) (by linarith)
        _ ≤ exp (-y) * (A * exp y) := by
            refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
            have := mul_le_mul_of_nonneg_left (add_one_le_exp y) (show 0 ≤ A by linarith)
            nlinarith
        _ = A := by rw [mul_left_comm, ← exp_add, neg_add_cancel, exp_zero, mul_one]

/-- For a rising baseline a row's integral is at least that of the baseline above its value at the row's start. -/
lemma risk_floor (h : S.Legal) (r : ι) {s b : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) (hb : b ∈ B.shapes)
    (rises : ∀ t, 0 ≤ t → t ≤ S.lo r → B.φ b t ≤ B.φ b (S.lo r)) :
    (∫ t in S.lo r..S.hi r, B.φ b t) - B.φ b (S.lo r) * (S.hi r - S.lo r) ≤ S.risk B r s b := by
  have h1 : (∫ t in S.lo r..S.hi r, B.φ b t) - B.φ b (S.lo r) * (S.hi r - S.lo r) = ∫ t in S.lo r..S.hi r, (B.φ b t - B.φ b (S.lo r)) := by
    rw [intervalIntegral.integral_sub (h.φ_there r hb) intervalIntegrable_const, intervalIntegral.integral_const, smul_eq_mul, mul_comm (S.hi r - _)]
  rw [h1]
  refine intervalIntegral.integral_mono_on (h.lo_le r) ((h.φ_there r hb).sub intervalIntegrable_const) (h.risk_there r hb s) fun t _ => ?_
  exact (le_inten hs (B.φ_nonneg b (h.lo_nonneg r)) (fun u hu => rises u (h.before r u hu).1.le (h.before r u hu).2) t).trans (le_max_left _ _)

lemma risk_le_group (h : S.Legal) {g : γ} {r : ι} (hr : G r = g) (s b : ℝ) : S.risk B r s b ≤ ∑ r with G r = g, S.risk B r s b :=
  single_le_sum (f := fun r => S.risk B r s b) (fun r _ => h.risk_nonneg r s b) (mem_filter.2 ⟨mem_univ r, hr⟩)

/-- What a failure's intensity adds is at most the baseline's. -/
lemma sum_log_inten_le (h : S.Legal) {s b : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) (hd : ∀ r, S.fail r = true → 0 < inten (B.φ b) s (S.hist r) (S.hi r)) :
    (∑ r, if S.fail r then log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) ≤ ∑ r, if S.fail r then log (B.φ b (S.hi r)) else 0 := by
  refine sum_le_sum fun r _ => ?_
  split_ifs with hf
  · exact log_le_log (hd r hf) (inten_le hs (h.hist_nonneg r b) _)
  · exact le_rfl

/-- The bound for a power law at the shape `b`, with a row `R g` of each group. -/
noncomputable def outPower (S : Rows ι p) (G : ι → γ) (R : γ → ι) (b : ℝ) : ℝ :=
  -(b - 1) * (∑ r, if S.fail r then log (S.hi (R (G r))) - log (S.hi r) else 0) + fails S * log b +
    ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (S.hi (R g)) - log (sharePower (S.lo (R g) / S.hi (R g)) b))

/-- **Theorem 13** of repair.rst, "ARI, large `b`", a power law: with a row `R g` of each group, and `σ` the sum over the failures of the log of its last
age over the failure's, the number at one shape `b₀ > 1` with `N ≤ b₀ σ` is a bound at every larger shape, every repair and all scales. -/
theorem outside_large_power (h : S.Legal) {R : γ → ι} (hR : ∀ g, G (R g) = g) (hlen : ∀ g, S.lo (R g) < S.hi (R g)) {b₀ b s : ℝ} (hb₀ : 1 < b₀)
    (hσ : fails S ≤ b₀ * ∑ r, if S.fail r then log (S.hi (R (G r))) - log (S.hi r) else 0) (hb : b₀ ≤ b) (hs : s ∈ Set.Icc (0 : ℝ) 1)
    (hd : ∀ r, S.fail r = true → 0 < inten (Base.power.φ b) s (S.hist r) (S.hi r)) (η : γ → ℝ) :
    ariScaled S G .power s b η ≤ outPower S G R b₀ := by
  have hb1 : 1 < b := hb₀.trans_le hb
  have hb0 : 0 < b := by linarith
  have hr0 : ∀ g, 0 ≤ S.lo (R g) / S.hi (R g) := fun g => div_nonneg (h.lo_nonneg _) (h.hi_pos _).le
  have hr1 : ∀ g, S.lo (R g) / S.hi (R g) < 1 := fun g => (div_lt_one (h.hi_pos _)).2 (hlen g)
  have key := le_of_floors h (B := .power) (s := s) (b := b) (G := G)
    (fun g => S.hi (R g) ^ b / b * sharePower (S.lo (R g) / S.hi (R g)) b) (fun g _ => by
      have hM := h.hi_pos (R g)
      refine ⟨mul_pos (by positivity) (sharePower_rises (hr0 g) (hr1 g) hb1 le_rfl).1, le_trans ?_ (risk_le_group h (hR g) s b)⟩
      refine le_trans (le_of_eq ?_) (risk_floor h (R g) hs (show (0 : ℝ) < b from hb0) fun t h1 h2 => rpow_le_rpow h1 h2 (by linarith))
      rw [φ_integral (B := .power) (show (0 : ℝ) < b from hb0) hb0.ne']
      show _ = (S.hi (R g) ^ b - S.lo (R g) ^ b) / b - S.lo (R g) ^ (b - 1) * (S.hi (R g) - S.lo (R g))
      have e1 : S.hi (R g) ^ b = S.hi (R g) ^ (b - 1) * S.hi (R g) := by rw [← rpow_add_one hM.ne']; congr 1; ring
      rw [sharePower, div_rpow (h.lo_nonneg _) hM.le, div_rpow (h.lo_nonneg _) hM.le, e1]
      have : 0 < S.hi (R g) ^ (b - 1) := by positivity
      field_simp) η
  refine (key.trans (add_le_add_left (sum_log_inten_le h hs hd) _)).trans ?_
  -- the parts, put together
  have e2 : (∑ r, if S.fail r then log (Base.power.φ b (S.hi r)) else 0) + ∑ g, (groupCount S G g : ℝ) *
      (log (groupCount S G g) - 1 - log (S.hi (R g) ^ b / b * sharePower (S.lo (R g) / S.hi (R g)) b)) = outPower S G R b := by
    have e3 : ∀ g, log (S.hi (R g) ^ b / b * sharePower (S.lo (R g) / S.hi (R g)) b) =
        b * log (S.hi (R g)) - log b + log (sharePower (S.lo (R g) / S.hi (R g)) b) := fun g => by
      have hM := h.hi_pos (R g)
      rw [log_mul (by positivity) (sharePower_rises (hr0 g) (hr1 g) hb1 le_rfl).1.ne', log_div (by positivity) hb0.ne', log_rpow hM]
    have e4 : ∀ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (S.hi (R g) ^ b / b * sharePower (S.lo (R g) / S.hi (R g)) b)) =
        (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (S.hi (R g)) - log (sharePower (S.lo (R g) / S.hi (R g)) b)) +
          (groupCount S G g : ℝ) * (-(b - 1) * log (S.hi (R g)) + log b) := fun g => by rw [e3]; ring
    rw [sum_congr rfl fun g _ => e4 g, sum_add_distrib, sum_fail_groups fun g => -(b - 1) * log (S.hi (R g)) + log b, outPower, mul_sum,
      ← RepairAriBest.sum_fail_const, add_left_comm, add_comm, ← sum_add_distrib, ← sum_add_distrib]
    congr 1
    refine sum_congr rfl fun r _ => ?_
    split_ifs
    · rw [show log (Base.power.φ b (S.hi r)) = (b - 1) * log (S.hi r) from RepairAriBest.log_φ .power b (h.hi_pos r)]; ring
    · ring
  rw [e2, outPower, outPower]
  refine add_le_add ?_ (sum_le_sum fun g _ => mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  · have := line_falls (N := fails S) (Nat.cast_nonneg _) (by linarith) hσ hb
    linarith
  · obtain ⟨h1, h2⟩ := sharePower_rises (hr0 g) (hr1 g) hb₀ hb
    exact sub_le_sub_left (log_le_log h1 h2) _

/-- The bracket for Cox-Lewis, with `w = b (M - V)`. -/
noncomputable def shareCox (w : ℝ) : ℝ := 1 - (1 + w) * exp (-w)

/-- **Theorem 13** of repair.rst, the bracket of Cox-Lewis "rises", and is above 0. -/
theorem shareCox_rises {w w' : ℝ} (hw : 0 < w) (hle : w ≤ w') : 0 < shareCox w ∧ shareCox w ≤ shareCox w' := by
  constructor
  · have h1 := add_one_lt_exp hw.ne'
    rw [shareCox, sub_pos, exp_neg, ← div_eq_mul_inv, div_lt_one (exp_pos _)]; linarith
  · refine sub_le_sub_left ?_ 1
    have h1 := add_one_le_exp (w' - w)
    have h2 : 1 + w' ≤ (1 + w) * exp (w' - w) := by nlinarith
    calc (1 + w') * exp (-w') ≤ (1 + w) * exp (w' - w) * exp (-w') := mul_le_mul_of_nonneg_right h2 (exp_pos _).le
      _ = _ := by rw [mul_assoc, ← exp_add]; congr 2; ring

/-- The bound for Cox-Lewis at the shape `b`. -/
noncomputable def outCox (S : Rows ι p) (G : ι → γ) (R : γ → ι) (b : ℝ) : ℝ :=
  -b * (∑ r, if S.fail r then S.hi (R (G r)) - S.hi r else 0) + fails S * log b +
    ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (shareCox (b * (S.hi (R g) - S.lo (R g)))))

/-- **Theorem 13** of repair.rst, "ARI, large `b`", Cox-Lewis: the same, with `σ` the sum of the ages from the failures to the last. -/
theorem outside_large_cox (h : S.Legal) {R : γ → ι} (hR : ∀ g, G (R g) = g) (hlen : ∀ g, S.lo (R g) < S.hi (R g)) {b₀ b s : ℝ} (hb₀ : 0 < b₀)
    (hσ : fails S ≤ b₀ * ∑ r, if S.fail r then S.hi (R (G r)) - S.hi r else 0) (hb : b₀ ≤ b) (hs : s ∈ Set.Icc (0 : ℝ) 1)
    (hd : ∀ r, S.fail r = true → 0 < inten (Base.coxLewis.φ b) s (S.hist r) (S.hi r)) (η : γ → ℝ) :
    ariScaled S G .coxLewis s b η ≤ outCox S G R b₀ := by
  have hb0 : 0 < b := hb₀.trans_le hb
  have hw : ∀ g, 0 < S.hi (R g) - S.lo (R g) := fun g => sub_pos.2 (hlen g)
  have key := le_of_floors h (B := .coxLewis) (s := s) (b := b) (G := G)
    (fun g => exp (b * S.hi (R g)) / b * shareCox (b * (S.hi (R g) - S.lo (R g)))) (fun g _ => by
      refine ⟨mul_pos (by positivity) (shareCox_rises (mul_pos hb0 (hw g)) le_rfl).1, le_trans ?_ (risk_le_group h (hR g) s b)⟩
      refine le_trans (le_of_eq ?_) (risk_floor h (R g) hs (Set.mem_univ b) fun t _ h2 => exp_le_exp.2 (mul_le_mul_of_nonneg_left h2 hb0.le))
      rw [φ_integral (B := .coxLewis) (Set.mem_univ b) hb0.ne']
      show _ = (exp (b * S.hi (R g)) - exp (b * S.lo (R g))) / b - exp (b * S.lo (R g)) * (S.hi (R g) - S.lo (R g))
      have e1 : exp (b * S.lo (R g)) = exp (b * S.hi (R g)) * exp (-(b * (S.hi (R g) - S.lo (R g)))) := by rw [← exp_add]; congr 1; ring
      rw [shareCox, e1]
      field_simp; ring) η
  refine (key.trans (add_le_add_left (sum_log_inten_le h hs hd) _)).trans ?_
  have e2 : (∑ r, if S.fail r then log (Base.coxLewis.φ b (S.hi r)) else 0) + ∑ g, (groupCount S G g : ℝ) *
      (log (groupCount S G g) - 1 - log (exp (b * S.hi (R g)) / b * shareCox (b * (S.hi (R g) - S.lo (R g))))) = outCox S G R b := by
    have e4 : ∀ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (exp (b * S.hi (R g)) / b * shareCox (b * (S.hi (R g) - S.lo (R g))))) =
        (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (shareCox (b * (S.hi (R g) - S.lo (R g))))) +
          (groupCount S G g : ℝ) * (-b * S.hi (R g) + log b) := fun g => by
      rw [log_mul (by positivity) (shareCox_rises (mul_pos hb0 (hw g)) le_rfl).1.ne', log_div (exp_pos _).ne' hb0.ne', log_exp]; ring
    rw [sum_congr rfl fun g _ => e4 g, sum_add_distrib, sum_fail_groups fun g => -b * S.hi (R g) + log b, outCox, mul_sum,
      ← RepairAriBest.sum_fail_const, add_left_comm, add_comm, ← sum_add_distrib, ← sum_add_distrib]
    congr 1
    refine sum_congr rfl fun r _ => ?_
    split_ifs
    · rw [show log (Base.coxLewis.φ b (S.hi r)) = b * S.hi r from RepairAriBest.log_φ .coxLewis b (h.hi_pos r)]; ring
    · ring
  rw [e2, outCox, outCox]
  refine add_le_add ?_ (sum_le_sum fun g _ => mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  · have := line_falls (N := fails S) (Nat.cast_nonneg _) hb₀ hσ hb
    linarith
  · obtain ⟨h1, h2⟩ := shareCox_rises (mul_pos hb₀ (hw g)) (mul_le_mul_of_nonneg_right hb (hw g).le)
    exact sub_le_sub_left (log_le_log h1 h2) _

/-! ## A small shape -/

/-- The items' first rows in a group. -/
noncomputable def firstRows (S : Rows ι p) (G : ι → γ) (g : γ) : Finset ι := by classical exact {r | G r = g ∧ S.first r = r}

omit [Fintype γ] in
lemma firstRows_sum (h : S.Legal) (g : γ) (s b : ℝ) (f : ι → ℝ) (hf : ∀ r, S.first r = r → f r ≤ S.risk B r s b) :
    ∑ r ∈ firstRows S G g, f r ≤ ∑ r with G r = g, S.risk B r s b := by
  classical
  refine (sum_le_sum fun r hr => hf r (mem_filter.1 hr).2.2).trans (sum_le_sum_of_subset_of_nonneg (fun r hr => ?_) fun r _ _ => h.risk_nonneg r s b)
  exact mem_filter.2 ⟨mem_univ r, (mem_filter.1 hr).2.1⟩

omit [Fintype γ] in
/-- A group with a failure has a first row. -/
lemma firstRows_nonempty (h : S.Legal) (hG : ∀ r, G (S.first r) = G r) {g : γ} (h0 : 0 < groupCount S G g)
    (hff : ∀ r, S.first (S.first r) = S.first r) : (firstRows S G g).Nonempty := by
  classical
  obtain ⟨r, hr⟩ := card_pos.1 h0
  exact ⟨S.first r, mem_filter.2 ⟨mem_univ _, (hG r).trans (mem_filter.1 hr).2.1, hff r⟩⟩

/-- **Theorem 13** of repair.rst, "ARI, small `b`", a power law: the number at one `b₀` is a bound at every shape from 0 to it, every repair and all
scales. -/
theorem outside_small_power (h : S.Legal) (hG : ∀ r, G (S.first r) = G r) (hff : ∀ r, S.first (S.first r) = S.first r) {b₀ b s : ℝ} (hb : 0 < b)
    (hle : b ≤ b₀) (hs : s ∈ Set.Icc (0 : ℝ) 1) (hd : ∀ r, S.fail r = true → 0 < inten (Base.power.φ b) s (S.hist r) (S.hi r)) (η : γ → ℝ) :
    ariScaled S G .power s b η ≤ (∑ r, if S.fail r then max (-log (S.hi r)) (-(1 - b₀) * log (S.hi r)) else 0) + fails S * log b₀ +
      ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (∑ r ∈ firstRows S G g, min 1 (S.hi r ^ b₀))) := by
  have hb₀ : 0 < b₀ := hb.trans_le hle
  have hpos : ∀ g, 0 < groupCount S G g → 0 < ∑ r ∈ firstRows S G g, min 1 (S.hi r ^ b₀) := fun g h0 =>
    sum_pos (fun r _ => lt_min one_pos (rpow_pos_of_pos (h.hi_pos r) _)) (firstRows_nonempty h hG h0 hff)
  have key := le_of_floors h (B := .power) (s := s) (b := b) (G := G) (fun g => (∑ r ∈ firstRows S G g, min 1 (S.hi r ^ b₀)) / b) (fun g h0 => by
      refine ⟨div_pos (hpos g h0) hb, ?_⟩
      rw [sum_div]
      refine firstRows_sum h g s b _ fun r hr => ?_
      have hx := h.hi_pos r
      have e := h.risk_first (B := .power) r s b
      rw [hr, φ_integral (B := .power) (show (0 : ℝ) < b from hb) hb.ne'] at e
      rw [e]
      show _ ≤ (S.hi r ^ b - 0 ^ b) / b
      rw [zero_rpow hb.ne', sub_zero]
      refine div_le_div_of_nonneg_right ?_ hb.le
      rcases le_total 1 (S.hi r) with h1 | h1
      · exact (min_le_left _ _).trans (one_le_rpow h1 hb.le)
      · exact (min_le_right _ _).trans (rpow_le_rpow_of_exponent_ge hx h1 hle)) η
  refine (key.trans (add_le_add_left (sum_log_inten_le h hs hd) _)).trans ?_
  have e4 : ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log ((∑ r ∈ firstRows S G g, min 1 (S.hi r ^ b₀)) / b)) =
      fails S * log b + ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (∑ r ∈ firstRows S G g, min 1 (S.hi r ^ b₀))) := by
    rw [← RepairAriBest.sum_fail_const, ← sum_fail_groups (G := G) fun _ => log b, ← sum_add_distrib]
    refine sum_congr rfl fun g _ => ?_
    rcases Nat.eq_zero_or_pos (groupCount S G g) with h0 | h0
    · rw [h0]; simp
    · rw [log_div (hpos g h0).ne' hb.ne']; ring
  rw [e4, ← add_assoc]
  refine add_le_add_left (add_le_add (sum_le_sum fun r _ => ?_) (mul_le_mul_of_nonneg_left (log_le_log hb hle) (Nat.cast_nonneg _))) _
  split_ifs
  · rw [show log (Base.power.φ b (S.hi r)) = (b - 1) * log (S.hi r) from RepairAriBest.log_φ .power b (h.hi_pos r)]
    rcases le_total 0 (log (S.hi r)) with h1 | h1
    · exact le_max_of_le_right (by nlinarith)
    · exact le_max_of_le_left (by nlinarith)
  · exact le_rfl

/-- **Theorem 13** of repair.rst, "ARI, small `b`", Cox-Lewis: `-|b| ∑ t + N log |b|` "falls past `|b| = N / ∑ t`": the number at one `b₀` there is a
bound at every shape `-b` with `b` larger. -/
theorem outside_small_cox (h : S.Legal) (hG : ∀ r, G (S.first r) = G r) (hff : ∀ r, S.first (S.first r) = S.first r) {b₀ b s : ℝ} (hb₀ : 0 < b₀)
    (hσ : fails S ≤ b₀ * ∑ r, if S.fail r then S.hi r else 0) (hle : b₀ ≤ b) (hs : s ∈ Set.Icc (0 : ℝ) 1)
    (hd : ∀ r, S.fail r = true → 0 < inten (Base.coxLewis.φ (-b)) s (S.hist r) (S.hi r)) (η : γ → ℝ) :
    ariScaled S G .coxLewis s (-b) η ≤ -b₀ * (∑ r, if S.fail r then S.hi r else 0) + fails S * log b₀ +
      ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (∑ r ∈ firstRows S G g, (1 - exp (-(b₀ * S.hi r))))) := by
  have hb : 0 < b := hb₀.trans_le hle
  have each : ∀ r, 0 < 1 - exp (-(b₀ * S.hi r)) := fun r => sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos hb₀ (h.hi_pos r))))
  have hpos : ∀ g, 0 < groupCount S G g → 0 < ∑ r ∈ firstRows S G g, (1 - exp (-(b₀ * S.hi r))) := fun g h0 =>
    sum_pos (fun r _ => each r) (firstRows_nonempty h hG h0 hff)
  have key := le_of_floors h (B := .coxLewis) (s := s) (b := -b) (G := G) (fun g => (∑ r ∈ firstRows S G g, (1 - exp (-(b₀ * S.hi r)))) / b)
    (fun g h0 => by
      refine ⟨div_pos (hpos g h0) hb, ?_⟩
      rw [sum_div]
      refine firstRows_sum h g s (-b) _ fun r hr => ?_
      have hx := h.hi_pos r
      have e := h.risk_first (B := .coxLewis) r s (-b)
      rw [hr, φ_integral (B := .coxLewis) (Set.mem_univ _) (neg_ne_zero.2 hb.ne')] at e
      rw [e]
      show _ ≤ (exp (-b * S.hi r) - exp (-b * 0)) / -b
      rw [mul_zero, exp_zero, div_neg, ← neg_div, neg_sub, neg_mul]
      refine div_le_div_of_nonneg_right (sub_le_sub_left (exp_le_exp.2 (neg_le_neg ?_)) 1) hb.le
      gcongr) η
  refine (key.trans (add_le_add_left (sum_log_inten_le h hs hd) _)).trans ?_
  have e4 : ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log ((∑ r ∈ firstRows S G g, (1 - exp (-(b₀ * S.hi r)))) / b)) =
      fails S * log b + ∑ g, (groupCount S G g : ℝ) * (log (groupCount S G g) - 1 - log (∑ r ∈ firstRows S G g, (1 - exp (-(b₀ * S.hi r))))) := by
    rw [← RepairAriBest.sum_fail_const, ← sum_fail_groups (G := G) fun _ => log b, ← sum_add_distrib]
    refine sum_congr rfl fun g _ => ?_
    rcases Nat.eq_zero_or_pos (groupCount S G g) with h0 | h0
    · rw [h0]; simp
    · rw [log_div (hpos g h0).ne' hb.ne']; ring
  rw [e4, ← add_assoc]
  refine add_le_add_left ?_ _
  have e5 : (∑ r, if S.fail r then log (Base.coxLewis.φ (-b) (S.hi r)) else 0) = -b * ∑ r, if S.fail r then S.hi r else 0 := by
    rw [mul_sum]
    refine sum_congr rfl fun r _ => ?_
    split_ifs
    · exact RepairAriBest.log_φ .coxLewis (-b) (h.hi_pos r)
    · ring
  rw [e5]
  have := line_falls (N := fails S) (Nat.cast_nonneg _) hb₀ hσ hle
  linarith

#print axioms sharePower_rises
#print axioms shareCox_rises
#print axioms outside_large_power
#print axioms outside_large_cox
#print axioms outside_small_power
#print axioms outside_small_cox

end Surpyval.RepairOutside
