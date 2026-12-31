import SurpyvalProofs.RingTurns
import SurpyvalProofs.TurningCount

/-!
# The number of zeros as a limit

Theorem 1 of `docs/proofs/turning_count.rst` for any analytic function (`TurningCount` has it for a polynomial): the means of `log |G|` over `N` points of two rings about 0 give the number of zeros inside, and the error falls like a power `lam ^ N` (`ring_limit`).
-/

open Set Filter Topology Complex
open scoped Real Nat

namespace Surpyval.RingTurns

open Turning

/-- An analytic function is a product of a factor for each zero and one without zeros. -/
lemma factors {D : Set ℂ} (one : IsPreconnected D) (Z : Finset ℂ) (ZD : ∀ z ∈ Z, z ∈ D) (n : ℕ) : ∀ f : ℂ → ℂ, AnalyticOnNhd ℂ f D → (∃ z ∈ D, f z ≠ 0) → (∀ z ∈ D, f z = 0 → z ∈ Z) →
    ∑ z ∈ Z, analyticOrderNatAt f z = n → ∃ (a : Fin n → ℂ) (g : ℂ → ℂ), (∀ i, a i ∈ D ∧ f (a i) = 0) ∧ AnalyticOnNhd ℂ g D ∧ (∀ z ∈ D, g z ≠ 0) ∧ ∀ z, f z = g z * ∏ i, (z - a i) := by
  have ordf : ∀ f : ℂ → ℂ, AnalyticOnNhd ℂ f D → (∃ z ∈ D, f z ≠ 0) → ∀ z ∈ D, analyticOrderAt f z ≠ ⊤ := fun f hf ⟨w, hw, w0⟩ z hz => by
    refine hf.analyticOrderAt_ne_top_of_isPreconnected one hw hz ?_
    rw [((hf w hw).analyticOrderAt_eq_zero).mpr w0]; simp
  induction n with
  | zero =>
    intro f hf ex all sum
    refine ⟨Fin.elim0, f, fun i => i.elim0, hf, fun z hz e => ?_, fun z => by simp⟩
    have := (Finset.sum_eq_zero_iff.mp sum) z (all z hz e)
    have a := (hf z hz).analyticOrderAt_ne_zero.mpr e
    rw [← Nat.cast_analyticOrderNatAt (ordf f hf ex z hz), this] at a
    exact a rfl
  | succ n ih =>
    intro f hf ex all sum
    obtain ⟨z₀, hz₀, ne⟩ : ∃ z ∈ Z, analyticOrderNatAt f z ≠ 0 := by
      by_contra! hc
      rw [Finset.sum_eq_zero hc] at sum; omega
    have fz : f z₀ = 0 := apply_eq_zero_of_analyticOrderNatAt_ne_zero ne
    have eq : ∀ z, f z = (z - z₀) * dslope f z₀ z := fun z => by
      have := sub_smul_dslope f z₀ z
      rw [smul_eq_mul, fz, sub_zero] at this; exact this.symm
    have hg : AnalyticOnNhd ℂ (dslope f z₀) D := fun z hz => dslope_analytic (hf z hz)
    have g0 : ∃ z ∈ D, dslope f z₀ z ≠ 0 := by
      obtain ⟨w, hw, w0⟩ := ex
      exact ⟨w, hw, fun e => w0 (by rw [eq, e, mul_zero])⟩
    have fe : f = (fun z => z - z₀) * dslope f z₀ := funext eq
    have ord : ∀ z ∈ Z, analyticOrderNatAt f z = (if z = z₀ then 1 else 0) + analyticOrderNatAt (dslope f z₀) z := fun z hz => by
      have la : AnalyticAt ℂ (fun z => z - z₀) z := analyticAt_id.sub analyticAt_const
      have lo : analyticOrderAt (fun z => z - z₀) z = if z = z₀ then 1 else 0 := by
        split_ifs with e
        · subst e; exact analyticOrderAt_id_sub_const_self
        · exact analyticOrderAt_id_sub_const_of_ne e
      have := analyticOrderNatAt_mul la (hg z (ZD z hz)) (by rw [lo]; split_ifs <;> simp) (ordf _ hg g0 z (ZD z hz))
      rw [← fe] at this
      rw [this]; congr 1
      rw [analyticOrderNatAt, lo]; split_ifs <;> rfl
    have sum' : ∑ z ∈ Z, analyticOrderNatAt (dslope f z₀) z = n := by
      rw [Finset.sum_congr rfl ord, Finset.sum_add_distrib, Finset.sum_ite_eq' Z z₀, ite_eq_left hz₀] at sum; omega
    obtain ⟨a, g, ha, ag, gn, e⟩ := ih _ hg g0 (fun z hz e => all z hz (by rw [eq, e, mul_zero])) sum'
    refine ⟨Fin.cons z₀ a, g, fun i => ?_, ag, gn, fun z => ?_⟩
    · refine Fin.cases ⟨ZD _ hz₀, fz⟩ (fun i => ?_) i
      rw [Fin.cons_succ]
      exact ⟨(ha i).1, by rw [eq, (ha i).2, mul_zero]⟩
    · rw [Fin.prod_univ_succ, Fin.cons_zero, eq, e]
      simp only [Fin.cons_succ]; ring

/-- The powers of the points of a ring add up to 0, up to the `N`th. -/
lemma powers_cancel {N m : ℕ} (h0 : 0 < m) (hm : m < N) (R : ℝ) : ∑ j ∈ Finset.range N, ringPoint N R j ^ m = 0 := by
  have hz := isPrimitiveRoot_exp N (by omega)
  set w := exp (2 * π * I / N) with hw
  have ne : w ^ m ≠ 1 := fun e => by
    have := Nat.le_of_dvd h0 ((hz.pow_eq_one_iff_dvd m).mp e); omega
  have geo := mul_neg_geom_sum (w ^ m) N
  rw [← pow_mul, mul_comm m N, pow_mul, hz.pow_eq_one, one_pow, sub_self] at geo
  have s0 := (mul_eq_zero.mp geo).resolve_left (sub_ne_zero.mpr (Ne.symm ne))
  have : ∀ j ∈ Finset.range N, ringPoint N R j ^ m = (R : ℂ) ^ m * (w ^ m) ^ j := fun j _ => by
    unfold ringPoint; rw [mul_pow, ← pow_mul, ← pow_mul, mul_comm j m]
  rw [Finset.sum_congr rfl this, ← Finset.mul_sum, s0, mul_zero]

lemma ringPoint_norm {N : ℕ} (hN : 0 < N) {R : ℝ} (hR : 0 ≤ R) (j : ℕ) : ‖ringPoint N R j‖ = R := by
  have hz := (isPrimitiveRoot_exp N hN.ne').norm'_eq_one hN.ne'
  rw [ringPoint, norm_mul, norm_pow, hz, one_pow, mul_one, norm_real, Real.norm_of_nonneg hR]

/-- **The mean over the points of a ring** of an analytic function is its value in the middle, with an error that falls like a power. -/
lemma mean_analytic {Q : ℂ → ℂ} {R ρ : ℝ} (hR : 0 < R) (hρ : R < ρ) (hQ : AnalyticOnNhd ℂ Q (Metric.closedBall 0 ρ)) :
    ∃ C, 0 ≤ C ∧ ∀ N : ℕ, 0 < N → ‖(∑ j ∈ Finset.range N, Q (ringPoint N R j)) / N - Q 0‖ ≤ C * (R / ρ) ^ N := by
  have p0 := hR.trans hρ
  have dQ : DifferentiableOn ℂ Q (Metric.ball 0 ρ) := (hQ.mono Metric.ball_subset_closedBall).differentiableOn
  have cl : DiffContOnCl ℂ Q (Metric.ball 0 ρ) := ⟨dQ, by rw [closure_ball _ p0.ne']; exact hQ.continuousOn⟩
  obtain ⟨M, hM⟩ := (isCompact_closedBall (0:ℂ) ρ).exists_bound_of_continuousOn hQ.continuousOn
  have M0 : 0 ≤ M := (norm_nonneg _).trans (hM 0 (Metric.mem_closedBall_self p0.le))
  set q : ℕ → ℂ := fun n => (n ! : ℂ)⁻¹ * iteratedDeriv n Q 0 with hq
  have bq : ∀ n, ‖q n‖ ≤ M / ρ ^ n := fun n => by
    have := norm_iteratedDeriv_le_of_forall_mem_sphere_norm_le n p0 cl fun z hz => hM z (Metric.sphere_subset_closedBall hz)
    rw [hq]; simp only [norm_mul, norm_inv, norm_natCast]
    have f0 : (0:ℝ) < n ! := by exact_mod_cast n.factorial_pos
    rw [inv_mul_le_iff₀ f0]; refine this.trans (le_of_eq (by ring))
  have x0 : 0 < R / ρ := div_pos hR p0
  have x1 : R / ρ < 1 := (div_lt_one p0).mpr hρ
  refine ⟨M * (1 - R / ρ)⁻¹, mul_nonneg M0 (inv_nonneg.mpr (by linarith)), fun N hN => ?_⟩
  have N0 : (N : ℂ) ≠ 0 := by exact_mod_cast hN.ne'
  have NR : (0 : ℝ) < N := by exact_mod_cast hN
  have ser : ∀ j, HasSum (fun n => q n * ringPoint N R j ^ n) (Q (ringPoint N R j)) := fun j => by
    have := hasSum_taylorSeries_on_ball dQ (z := ringPoint N R j) (by rw [Metric.mem_ball, dist_zero_right, ringPoint_norm hN hR.le]; exact hρ)
    have e : (fun n : ℕ => (n ! : ℂ)⁻¹ • (ringPoint N R j - 0) ^ n • iteratedDeriv n Q 0) = fun n => q n * ringPoint N R j ^ n := by
      ext n; simp only [hq, sub_zero, smul_eq_mul]; ring
    rw [e] at this; exact this
  have tot := hasSum_sum (s := Finset.range N) fun j _ => ser j
  have tail := (hasSum_nat_add_iff' N).mpr tot
  have head : ∑ n ∈ Finset.range N, ∑ j ∈ Finset.range N, q n * ringPoint N R j ^ n = N * Q 0 := by
    rw [Finset.sum_eq_single 0]
    · simp [hq]
    · intro m hm h0
      rw [← Finset.mul_sum, powers_cancel (Nat.pos_of_ne_zero h0) (Finset.mem_range.mp hm), mul_zero]
    · intro hc; exact absurd (Finset.mem_range.mpr hN) hc
  rw [head] at tail
  have geo := (hasSum_geometric_of_lt_one x0.le x1).mul_left (N * M * (R / ρ) ^ N)
  have bd := tail.norm_le_of_bounded geo fun n => by
    calc _ ≤ ∑ j ∈ Finset.range N, ‖q (n + N) * ringPoint N R j ^ (n + N)‖ := norm_sum_le _ _
      _ ≤ ∑ j ∈ Finset.range N, M * (R / ρ) ^ (n + N) := Finset.sum_le_sum fun j _ => by
          rw [norm_mul, norm_pow, ringPoint_norm hN hR.le, div_pow, mul_div_assoc', mul_comm M, mul_div_assoc, mul_comm (R ^ _)]
          exact mul_le_mul_of_nonneg_right (bq _) (by positivity)
      _ = _ := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, pow_add]; ring
  have e : (∑ j ∈ Finset.range N, Q (ringPoint N R j)) / N - Q 0 = (∑ j ∈ Finset.range N, Q (ringPoint N R j) - N * Q 0) / N := by field_simp
  rw [e, norm_div, norm_natCast, div_le_iff₀ NR]
  refine bd.trans (le_of_eq (by ring))

/-- What a zero adds to the error. -/
lemma log_near_one {w : ℂ} (hw : ‖w‖ < 1) : |Real.log ‖1 - w‖| ≤ ‖w‖ / (1 - ‖w‖) := by
  have a : 1 - ‖w‖ ≤ ‖1 - w‖ := by have := norm_sub_norm_le (1:ℂ) w; rwa [norm_one] at this
  have b : ‖1 - w‖ ≤ 1 + ‖w‖ := by have := norm_sub_le (1:ℂ) w; rwa [norm_one] at this
  have p : 0 < 1 - ‖w‖ := by linarith
  have t := p.trans_le a
  have n := norm_nonneg w
  have up : Real.log ‖1 - w‖ ≤ ‖w‖ := (Real.log_le_sub_one_of_pos t).trans (by linarith)
  have dn : -Real.log ‖1 - w‖ ≤ ‖w‖ / (1 - ‖w‖) := by
    rw [← Real.log_inv]
    refine (Real.log_le_sub_one_of_pos (inv_pos.mpr t)).trans ?_
    have : ‖1 - w‖⁻¹ ≤ (1 - ‖w‖)⁻¹ := inv_anti₀ p a
    have e : ‖w‖ / (1 - ‖w‖) = (1 - ‖w‖)⁻¹ - 1 := by field_simp; ring
    rw [e]; linarith
  have more : ‖w‖ ≤ ‖w‖ / (1 - ‖w‖) := by rw [le_div_iff₀ p]; nlinarith
  exact abs_le.mpr ⟨by linarith, up.trans more⟩

/-- What a zero `a` inside both rings adds to the error, over all `N`. -/
lemma zero_error {a : ℂ} {R lam : ℝ} (hR : 0 < R) (ha : ‖a‖ < R) (hl : ‖a‖ / R < lam) : ∃ C, 0 ≤ C ∧ ∀ N : ℕ, 0 < N → |Real.log ‖1 - (a / R) ^ N‖| ≤ C * lam ^ N := by
  set x := ‖a‖ / R with hx
  have x0 : 0 ≤ x := by positivity
  have x1 : x < 1 := (div_lt_one hR).mpr ha
  refine ⟨(1 - x)⁻¹, inv_nonneg.mpr (by linarith), fun N hN => ?_⟩
  have e : ‖(a / R) ^ N‖ = x ^ N := by rw [norm_pow, norm_div, norm_real, Real.norm_of_nonneg hR.le]
  have small : x ^ N ≤ x := pow_le_of_le_one x0 x1.le hN.ne'
  have := log_near_one (w := (a / R) ^ N) (by rw [e]; linarith)
  rw [e] at this
  refine this.trans ?_
  rw [div_eq_inv_mul]
  exact mul_le_mul (inv_anti₀ (by linarith) (by linarith)) (pow_le_pow_left₀ x0 hl.le N) (pow_nonneg x0 N) (inv_nonneg.mpr (by linarith))

/-- **Theorem 1.** `G` is analytic for `|v| < ρ`, and all its zeros there are in `|v| < R₁`. Then the means of `log |G|` over `N` points of the rings `R₁ < R₂ < ρ`, one minus the other, divided by `log (R₂ / R₁)`, go to the number of zeros, each as often as it counts. The error is below a constant times `lam ^ N`,
for every `lam` above `R₂ / ρ` and all `|a| / R₁`, `a` a zero. -/
theorem ring_limit {G : ℂ → ℂ} {ρ R₁ R₂ : ℝ} (hG : AnalyticOnNhd ℂ G (Metric.ball 0 ρ)) (h₁ : 0 < R₁) (h₁₂ : R₁ < R₂) (h₂ : R₂ < ρ) (inside : ∀ z, ‖z‖ < ρ → G z = 0 → ‖z‖ < R₁) :
    ∃ Z : Finset ℂ, (∀ z, z ∈ Z ↔ ‖z‖ < ρ ∧ G z = 0) ∧ (∀ z ∈ Z, 1 ≤ analyticOrderNatAt G z) ∧
      (∀ lam, R₂ / ρ < lam → (∀ z ∈ Z, ‖z‖ / R₁ < lam) →
        ∃ C, ∀ N : ℕ, 0 < N → |(meanLog G N R₂ - meanLog G N R₁) / Real.log (R₂ / R₁) - (∑ z ∈ Z, analyticOrderNatAt G z : ℕ)| ≤ C * lam ^ N) ∧
      Tendsto (fun N => (meanLog G N R₂ - meanLog G N R₁) / Real.log (R₂ / R₁)) atTop (𝓝 (∑ z ∈ Z, analyticOrderNatAt G z : ℕ)) := by
  have r2 := h₁.trans h₁₂
  have r0 := r2.trans h₂
  -- the zeros
  have fixed : ∀ ρ', R₂ < ρ' → ρ' < ρ → AnalyticOnNhd ℂ G (Metric.closedBall 0 ρ') ∧ ∀ θ : ℝ, G ((0 : ℂ) + ρ' * exp (θ * I)) ≠ 0 := fun ρ' a b => by
    refine ⟨hG.mono (Metric.closedBall_subset_ball b), fun θ e => ?_⟩
    have n : ‖(0 : ℂ) + ρ' * exp (θ * I)‖ = ρ' := by rw [zero_add, norm_mul, norm_exp_ofReal_mul_I, mul_one, norm_real, Real.norm_of_nonneg (r2.trans a).le]
    have := inside _ (by rw [n]; exact b) e
    rw [n] at this; linarith
  obtain ⟨ρ₀, a₀, b₀⟩ := exists_between h₂
  obtain ⟨Z, hZ, one, -⟩ := turns_eq_zeros (circle_loop 0 (r2.trans a₀)) (fixed ρ₀ a₀ b₀).1 (fixed ρ₀ a₀ b₀).2
  have hZ' : ∀ z, z ∈ Z ↔ ‖z‖ < ρ ∧ G z = 0 := fun z => by
    rw [hZ, mem_closedBall_zero_iff]
    exact ⟨fun h => ⟨h.1.trans_lt b₀, h.2⟩, fun h => ⟨((inside z h.1 h.2).trans (h₁₂.trans a₀)).le, h.2⟩⟩
  have L : 0 < Real.log (R₂ / R₁) := Real.log_pos ((one_lt_div h₁).mpr h₁₂)
  have main : ∀ lam, R₂ / ρ < lam → (∀ z ∈ Z, ‖z‖ / R₁ < lam) →
      ∃ C, ∀ N : ℕ, 0 < N → |(meanLog G N R₂ - meanLog G N R₁) / Real.log (R₂ / R₁) - (∑ z ∈ Z, analyticOrderNatAt G z : ℕ)| ≤ C * lam ^ N := by
    intro lam hl hl'
    have l0 : 0 < lam := (div_pos r2 r0).trans hl
    obtain ⟨ρ', a, b⟩ := exists_between (max_lt h₂ (show R₂ / lam < ρ by rw [div_lt_iff₀ l0]; rwa [div_lt_iff₀ r0, mul_comm] at hl))
    have a1 := (le_max_left _ _).trans_lt a
    have a2 := (le_max_right _ _).trans_lt a
    have p0 := r2.trans a1
    have q2 : R₂ / ρ' ≤ lam := by rw [div_lt_iff₀ l0] at a2; rw [div_le_iff₀ p0]; linarith
    have q1 : R₁ / ρ' ≤ lam := (div_le_div_of_nonneg_right h₁₂.le p0.le).trans q2
    have E := circle_loop 0 p0
    obtain ⟨af, n0⟩ := fixed ρ' a1 b
    set M := ∑ z ∈ Z, analyticOrderNatAt G z with hM
    obtain ⟨z, g, hz, ag, gn, e⟩ := factors E.one_piece Z (fun w hw => mem_closedBall_zero_iff.mpr ((inside w ((hZ' w).mp hw).1 ((hZ' w).mp hw).2).trans (h₁₂.trans a1)).le) M G af ⟨_, E.on 0, n0 0⟩
      (fun w hw e => (hZ' w).mpr ⟨(mem_closedBall_zero_iff.mp hw).trans_lt b, e⟩) rfl
    obtain ⟨Q, aQ, eQ⟩ := analytic_log E ag gn
    have inZ : ∀ i, z i ∈ Z := fun i => (hZ' _).mpr ⟨(mem_closedBall_zero_iff.mp (hz i).1).trans_lt b, (hz i).2⟩
    have small : ∀ i, ‖z i‖ < R₁ := fun i => inside _ ((hZ' _).mp (inZ i)).1 (hz i).2
    -- one ring
    have ring : ∀ R, R₁ ≤ R → R ≤ R₂ → ∃ C, 0 ≤ C ∧ ∀ N : ℕ, 0 < N → |meanLog G N R - ((Q 0).re + M * Real.log R)| ≤ C * lam ^ N := by
      intro R k1 k2
      have R0 := h₁.trans_le k1
      have Rρ := k2.trans_lt a1
      obtain ⟨C₀, c0, hC₀⟩ := mean_analytic R0 Rρ aQ
      choose C c hC using fun i => zero_error R0 ((small i).trans_le k1) (lt_of_le_of_lt (div_le_div_of_nonneg_left (norm_nonneg (z i)) h₁ k1) (hl' _ (inZ i)))
      refine ⟨C₀ + ∑ i, C i, add_nonneg c0 (Finset.sum_nonneg fun i _ => c i), fun N hN => ?_⟩
      have NR : (0 : ℝ) < N := by exact_mod_cast hN
      have on : ∀ j, ringPoint N R j ∈ Metric.closedBall (0:ℂ) ρ' := fun j => by rw [mem_closedBall_zero_iff, ringPoint_norm hN R0.le]; exact Rρ.le
      have split : meanLog G N R = (∑ j ∈ Finset.range N, (Q (ringPoint N R j)).re) / N + meanLog (fun v => 1 * ∏ i, (v - z i)) N R := by
        unfold meanLog
        rw [← add_div, ← Finset.sum_add_distrib]
        congr 1
        refine Finset.sum_congr rfl fun j _ => ?_
        have ne := Finset.prod_ne_zero_iff.mpr fun i (_ : i ∈ Finset.univ) => (mean_one hN ((small i).trans_le k1)).1 j
        rw [e, ← eQ _ (on j), norm_mul, Real.log_mul (norm_ne_zero_iff.mpr (exp_ne_zero _)) (norm_ne_zero_iff.mpr ne), norm_exp, Real.log_exp]
        simp only [one_mul]
      rw [split, mean_poly one_ne_zero (fun i => (small i).trans_le k1) hN, norm_one, Real.log_one, zero_add]
      have t1 : |(∑ j ∈ Finset.range N, (Q (ringPoint N R j)).re) / N - (Q 0).re| ≤ C₀ * lam ^ N := by
        have := (abs_re_le_norm _).trans (hC₀ N hN)
        rw [sub_re, div_natCast_re, re_sum] at this
        refine this.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (div_pos R0 p0).le ((div_le_div_of_nonneg_right k2 p0.le).trans q2) N) c0)
      have t2 : |(∑ i, Real.log ‖1 - (z i / R) ^ N‖) / N| ≤ (∑ i, C i) * lam ^ N := by
        rw [abs_div, abs_of_pos NR]
        refine (div_le_self (abs_nonneg _) (by exact_mod_cast hN)).trans ((Finset.abs_sum_le_sum_abs _ _).trans ?_)
        rw [Finset.sum_mul]
        exact Finset.sum_le_sum fun i _ => hC i N hN
      calc _ = |((∑ j ∈ Finset.range N, (Q (ringPoint N R j)).re) / N - (Q 0).re) + (∑ i, Real.log ‖1 - (z i / R) ^ N‖) / N| := by congr 1; ring
        _ ≤ _ := abs_add_le _ _
        _ ≤ _ := by rw [add_mul]; exact add_le_add t1 t2
    obtain ⟨C₁, -, hC₁⟩ := ring R₁ le_rfl h₁₂.le
    obtain ⟨C₂, -, hC₂⟩ := ring R₂ h₁₂.le le_rfl
    refine ⟨(C₂ + C₁) / Real.log (R₂ / R₁), fun N hN => ?_⟩
    have el : Real.log (R₂ / R₁) = Real.log R₂ - Real.log R₁ := Real.log_div r2.ne' h₁.ne'
    have e : (meanLog G N R₂ - meanLog G N R₁) / Real.log (R₂ / R₁) - M =
        ((meanLog G N R₂ - ((Q 0).re + M * Real.log R₂)) - (meanLog G N R₁ - ((Q 0).re + M * Real.log R₁))) / Real.log (R₂ / R₁) := by
      field_simp; rw [el]; ring
    rw [e, abs_div, abs_of_pos L, div_mul_eq_mul_div]
    refine div_le_div_of_nonneg_right ((abs_sub _ _).trans ?_) L.le
    rw [add_mul]; exact add_le_add (hC₂ N hN) (hC₁ N hN)
  refine ⟨Z, hZ', one, main, ?_⟩
  -- the limit: some `lam` below 1 will do
  obtain ⟨lam, l1, l2⟩ : ∃ lam, lam < 1 ∧ R₂ / ρ < lam ∧ ∀ z ∈ Z, ‖z‖ / R₁ < lam := by
    have : ∀ᶠ lam in 𝓝[<] (1:ℝ), R₂ / ρ < lam ∧ ∀ z ∈ Z, ‖z‖ / R₁ < lam := by
      refine Filter.Eventually.and ((lt_mem_nhds ((div_lt_one r0).mpr h₂)).filter_mono nhdsWithin_le_nhds) ((Finset.eventually_all Z).mpr fun z hz => ?_)
      exact (lt_mem_nhds ((div_lt_one h₁).mpr (inside z ((hZ' z).mp hz).1 ((hZ' z).mp hz).2))).filter_mono nhdsWithin_le_nhds
    obtain ⟨lam, k, l⟩ := (this.and self_mem_nhdsWithin).exists
    exact ⟨lam, l, k⟩
  obtain ⟨C, hC⟩ := main lam l2.1 l2.2
  have g0 : Tendsto (fun N : ℕ => C * lam ^ N) atTop (𝓝 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one ((div_pos r2 r0).trans l2.1).le l1).const_mul C
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ g0
  filter_upwards [eventually_gt_atTop 0] with N hN
  exact hC N hN

end Surpyval.RingTurns

#print axioms Surpyval.RingTurns.ring_limit
