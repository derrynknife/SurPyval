import SurpyvalProofs.GammaBetaGompertzGompertzBest

/-!
# A Gompertz with two peaks

Theorem 8 of `docs/proofs/gamma_beta_gompertz.rst`: 50 units still running at the age 1, 10 found failed by 5, 100 still running at 30 and 10 found failed by 100. The likelihood of a Gompertz has a peak with a falling hazard and one with a rising one.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzTwoPeaks

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzGompertz GammaBetaGompertzOneSided

/-- The page's data. -/
noncomputable def data : List Row := [⟨.running 1, 0, ⊤, 50⟩, ⟨.failedBy 5, 0, ⊤, 10⟩, ⟨.running 30, 0, ⊤, 100⟩, ⟨.failedBy 100, 0, ⊤, 10⟩]

lemma data_plain : ∀ row ∈ data, row.Plain := by
  intro row hr
  simp only [data, List.mem_cons, List.not_mem_nil, or_false] at hr
  have run : ∀ x n : ℝ, 0 < x → 0 < n → Row.Plain ⟨.running x, 0, ⊤, n⟩ := fun x n hx hn => ⟨⟨hn, le_rfl, hx.le, WithTop.coe_lt_top x⟩, ⟨rfl, rfl⟩, fun y e => by cases e; exact hx⟩
  have fail : ∀ x n : ℝ, 0 < x → 0 < n → Row.Plain ⟨.failedBy x, 0, ⊤, n⟩ := fun x n hx hn => ⟨⟨hn, le_rfl, hx, le_top⟩, ⟨rfl, rfl⟩, fun y e => by cases e⟩
  rcases hr with rfl | rfl | rfl | rfl
  · exact run 1 50 (by norm_num) (by norm_num)
  · exact fail 5 10 (by norm_num) (by norm_num)
  · exact run 30 100 (by norm_num) (by norm_num)
  · exact fail 100 10 (by norm_num) (by norm_num)

/-- The log-likelihood. -/
lemma data_lik (s r : ℝ) : lawLogLik (gompDens s r) (gompSurv s r) data = -(50 * gompHaz s r 1) + 10 * log (1 - exp (-gompHaz s r 5)) - 100 * gompHaz s r 30 + 10 * log (1 - exp (-gompHaz s r 100)) := by
  rw [lawLogLik_whole data_plain (surv_start s r)]
  have a : ∀ x : ℝ, lawSeen (gompDens s r) (gompSurv s r) ⟨.failedBy x, 0, ⊤, 10⟩ = 1 - exp (-gompHaz s r x) := fun x => by change gompSurv s r 0 - gompSurv s r x = _; rw [surv_start]; rfl
  have b : ∀ x n : ℝ, lawSeen (gompDens s r) (gompSurv s r) ⟨.running x, 0, ⊤, n⟩ = exp (-gompHaz s r x) := fun _ _ => rfl
  simp only [data, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, a, b, log_exp]; ring

/-- With a constant hazard the log-likelihood is below -58.3. -/
lemma line_low {r : ℝ} (hr : 0 < r) : lawLogLik (gompDens 0 r) (gompSurv 0 r) data < -58.3 := by
  rw [data_lik]
  have H : ∀ x, gompHaz 0 r x = r * x := fun x => by simp [gompHaz]
  simp only [H]
  have k : ∀ x : ℝ, 0 < x → log (1 - exp (-(r * x))) ≤ log x + log r := fun x hx => by
    have p : 0 < r * x := by positivity
    rw [← log_mul hx.ne' hr.ne']
    refine log_le_log (by linarith [exp_lt_one_iff.2 (by linarith : -(r * x) < 0)]) (by linarith [add_one_le_exp (-(r * x))])
  have k5 := k 5 (by norm_num)
  have k100 := k 100 (by norm_num)
  -- `20 log r` is below its tangent at `2 / 305`
  have t := log_le_sub_one_of_pos (by positivity : 0 < r * (305 / 2))
  rw [log_mul hr.ne' (by norm_num)] at t
  have v : log 5 + log 100 - 2 * log (305 / 2) < -3.83 := by
    rw [← log_mul (by norm_num) (by norm_num), show (2 : ℝ) * log (305 / 2) = log ((305 / 2) ^ 2) by rw [log_pow]; norm_num, ← log_div (by norm_num) (by norm_num), log_lt_iff_lt_exp (by norm_num)]
    have e1 := exp_one_lt_d9
    have e2 := sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 0.17) 4
    have e4 : exp 4 < 54.6 := by
      have : exp 4 = exp 1 ^ 4 := by rw [← exp_natCast_mul]; norm_num
      rw [this]
      calc exp 1 ^ 4 < (2.7182818286 : ℝ) ^ 4 := pow_lt_pow_left₀ e1 (exp_pos 1).le (by norm_num)
        _ < 54.6 := by norm_num
    have split : exp (-3.83) = exp 0.17 / exp 4 := by rw [← exp_sub]; norm_num
    norm_num [Finset.sum_range_succ, Nat.factorial] at e2
    rw [split, lt_div_iff₀ (exp_pos _)]
    norm_num at e4 ⊢
    linarith
  linarith

/-- `log(1 - e^{-H})` from below: `H ≥ h`, `e^h ≥ 1 / (1 - z)` and `e^q ≥ 1 / z`. -/
lemma log_from {H h z q : ℝ} (hH : h ≤ H) (z0 : 0 < z) (z1 : z < 1) (e1 : (1 - z)⁻¹ ≤ exp h) (e2 : z⁻¹ ≤ exp q) : -q ≤ log (1 - exp (-H)) := by
  have a : exp (-H) ≤ 1 - z := by
    rw [exp_neg, inv_le_comm₀ (exp_pos _) (by linarith)]; exact e1.trans (exp_le_exp.2 hH)
  have b : exp (-q) ≤ z := by rw [exp_neg, inv_le_comm₀ (exp_pos _) z0]; exact e2
  rw [le_log_iff_exp_le (by linarith)]; linarith

/-- The first few terms of the exponential's sum. -/
lemma exp_from {x : ℝ} (hx : 0 ≤ x) : 1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 + x ^ 5 / 120 + x ^ 6 / 720 + x ^ 7 / 5040 + x ^ 8 / 40320 ≤ exp x := by
  have := sum_le_exp_of_nonneg hx 9
  norm_num [Finset.sum_range_succ, Nat.factorial] at this
  linarith

/-- And from above, by the sum at `-x`'s other side. -/
lemma exp_to {x c : ℝ} (hx : 0 ≤ x) (h : c⁻¹ ≤ 1 - x) (hc : 0 < c) : exp x ≤ c := by
  have : 1 - x ≤ exp (-x) := by linarith [add_one_le_exp (-x)]
  have := h.trans this
  rwa [exp_neg, inv_le_inv₀ hc (exp_pos _)] at this

/-- **Theorem 8** of gamma_beta_gompertz.rst, its numbers: at the shape `-0.5` and the rate 0.08 the log-likelihood is above -58.3. -/
lemma falling_high : -58.3 < lawLogLik (gompDens (-0.5) 0.08) (gompSurv (-0.5) 0.08) data := by
  rw [data_lik]
  have H : ∀ x, gompHaz (-0.5) 0.08 x = 0.16 * (1 - exp (-(x / 2))) := fun x => by
    unfold gompHaz; rw [ite_eq_right (by norm_num)]
    rw [show (-0.5 : ℝ) * x = -(x / 2) by ring]; ring
  simp only [H]
  have e1 := exp_one_lt_d9
  have e1' := exp_one_gt_d9
  -- `e^{-1/2}`
  have half : 0.6065 ≤ exp (-(1 / 2)) := by
    have sq : exp (1 / 2) ^ 2 = exp 1 := by rw [← exp_natCast_mul]; norm_num
    have : exp (1 / 2) ≤ 1.6488 := by
      by_contra k; push Not at k
      have : (1.6488 : ℝ) ^ 2 < exp (1 / 2) ^ 2 := pow_lt_pow_left₀ k (by norm_num) (by norm_num)
      rw [sq] at this; norm_num at this; linarith
    rw [exp_neg, le_inv_comm₀ (by norm_num) (exp_pos _)]
    exact this.trans (by norm_num)
  have five : exp (-(5 / 2)) ≤ 0.0825 := by
    rw [exp_neg, inv_le_comm₀ (exp_pos _) (by norm_num)]
    refine le_trans ?_ (exp_from (by norm_num))
    norm_num
  have hundred : exp (-(100 / 2)) ≤ 0.001 := by
    rw [exp_neg, inv_le_comm₀ (exp_pos _) (by norm_num)]
    refine le_trans ?_ (exp_from (by norm_num))
    norm_num
  have l5 := log_from (H := 0.16 * (1 - exp (-(5 / 2)))) (h := 0.1468) (z := 0.1365) (q := 1.995) (by linarith) (by norm_num) (by norm_num) (le_trans (by norm_num) (exp_from (by norm_num))) (le_trans (by norm_num) (exp_from (by norm_num)))
  have l100 := log_from (H := 0.16 * (1 - exp (-(100 / 2)))) (h := 0.15984) (z := 0.1476) (q := 1.915) (by linarith) (by norm_num) (by norm_num) (le_trans (by norm_num) (exp_from (by norm_num))) (le_trans (by norm_num) (exp_from (by norm_num)))
  have p30 := exp_pos (-(30 / 2 : ℝ))
  norm_num at half five hundred l5 l100 p30 ⊢
  linarith

/-- **Theorem 8** of gamma_beta_gompertz.rst, its numbers: at the shape 0.03 and the rate 0.0028 the log-likelihood is above -58.3. -/
lemma rising_high : -58.3 < lawLogLik (gompDens 0.03 0.0028) (gompSurv 0.03 0.0028) data := by
  rw [data_lik]
  have H : ∀ x, gompHaz 0.03 0.0028 x = 7 / 75 * (exp (3 * x / 100) - 1) := fun x => by
    unfold gompHaz; rw [ite_eq_right (by norm_num)]
    rw [show (0.03 : ℝ) * x = 3 * x / 100 by ring]; norm_num
  simp only [H]
  have one : exp (3 * 1 / 100) ≤ 1.031 := exp_to (by norm_num) (by norm_num) (by norm_num)
  have five : 0.1618 ≤ exp (3 * 5 / 100) - 1 := by
    have := exp_from (x := 3 * 5 / 100) (by norm_num); norm_num at this ⊢; linarith
  have thirty : exp (3 * 30 / 100) ≤ 2.47 := by
    have a := exp_from (x := 0.1) (by norm_num)
    have b := exp_one_lt_d9
    have : exp (3 * 30 / 100) = exp 1 / exp 0.1 := by rw [← exp_sub]; norm_num
    rw [this, div_le_iff₀ (exp_pos _)]; norm_num at a b ⊢; linarith
  have hundred : 20 ≤ exp (3 * 100 / 100) := by
    refine le_trans ?_ (exp_from (by norm_num))
    norm_num
  have l5 := log_from (H := 7 / 75 * (exp (3 * 5 / 100) - 1)) (h := 0.0151) (z := 0.01498) (q := 4.25) (by linarith) (by norm_num) (by norm_num) (le_trans (by norm_num) (exp_from (by norm_num))) (le_trans (by norm_num) (exp_from (by norm_num)))
  have l100 := log_from (H := 7 / 75 * (exp (3 * 100 / 100) - 1)) (h := 1.77) (z := 0.829) (q := 0.19) (by linarith) (by norm_num) (by norm_num) (le_trans (by norm_num) (exp_from (by norm_num))) (le_trans (by norm_num) (exp_from (by norm_num)))
  norm_num at one five thirty hundred l5 l100 ⊢
  linarith

lemma data_sided : ∀ row ∈ data, Sided (Ioi 0) row := by
  intro row hr
  simp only [data, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl | rfl | rfl
  · exact ⟨⟨1, by norm_num, fun _ => rfl⟩, by norm_num [failWeight, runWeight]⟩
  · exact ⟨⟨5, by norm_num, fun _ => rfl⟩, by norm_num [failWeight, runWeight]⟩
  · exact ⟨⟨30, by norm_num, fun _ => rfl⟩, by norm_num [failWeight, runWeight]⟩
  · exact ⟨⟨100, by norm_num, fun _ => rfl⟩, by norm_num [failWeight, runWeight]⟩

lemma data_unexplained : ¬OneAgeExplains data := by
  rintro ⟨t, ht, h⟩
  have a := h ⟨.failedBy 5, 0, ⊤, 10⟩ (by simp [data])
  have b := h ⟨.running 30, 0, ⊤, 100⟩ (by simp [data])
  have a : t ≤ 5 := a (WithTop.coe_lt_top _)
  have b : 30 ≤ t := b (by norm_num)
  linarith

/-- The page's `E` is below -58.3. -/
lemma flat_low : flatLik (marks (Ioi 0) data) < -58.3 := by
  have f : fails (marks (Ioi 0) data) = 20 := by norm_num [fails, marks, data, markOf, failWeight]
  have r : runs (marks (Ioi 0) data) = 150 := by norm_num [runs, marks, data, markOf, runWeight]
  unfold flatLik share
  rw [f, r]
  have a : log (20 / (20 + 150)) ≤ -2.1 := by
    rw [log_le_iff_le_exp (by norm_num), exp_neg, le_inv_comm₀ (by norm_num) (exp_pos _)]
    have e1 := exp_one_lt_d9
    have h : exp 2.1 = exp 1 ^ 2 * exp 0.1 := by rw [← exp_natCast_mul, ← exp_add]; norm_num
    have t : exp 0.1 ≤ 1.12 := exp_to (by norm_num) (by norm_num) (by norm_num)
    rw [h]
    calc exp 1 ^ 2 * exp 0.1 ≤ (2.7182818286 : ℝ) ^ 2 * 1.12 := mul_le_mul (pow_le_pow_left₀ (exp_pos 1).le e1.le 2) t (exp_pos _).le (by norm_num)
      _ ≤ _ := by norm_num
  have b := log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 1 - 20 / (20 + 150))
  norm_num at a b ⊢
  linarith

/-- On one side of the constant hazards, if a member there is above -58.3, there is a peak. -/
lemma peak_on {H : Set (ℝ × ℝ)} (cH : IsClosed H) {O : Set (ℝ × ℝ)} (oO : IsOpen O) (sub : O ⊆ H) (edge : ∀ p ∈ H, p ∉ O → p.1 = 0) {q : ℝ × ℝ} (hq : q ∈ H) (high : -58.3 < gLik data q) :
    ∃ p ∈ O, ∀ᶠ w in 𝓝 p, gLik data w ≤ gLik data p := by
  obtain ⟨K, -, cK, low⟩ := gompertz_ways_flat data_plain data_sided data_unexplained (-58.3) flat_low
  have qK : q ∈ K := by by_contra k; linarith [low q (mem_univ _) k]
  obtain ⟨p, hp, top⟩ := (cK.inter_right cH).exists_isMaxOn ⟨q, qK, hq⟩ (gLik_continuous data_plain).continuousOn
  have hpq : -58.3 < gLik data p := high.trans_le (top ⟨qK, hq⟩)
  have pO : p ∈ O := by
    by_contra k
    have e := edge p hp.2 k
    have l := line_low (exp_pos p.2)
    unfold gLik at hpq
    rw [e] at hpq; linarith
  refine ⟨p, pO, ?_⟩
  filter_upwards [oO.mem_nhds pO] with w hw
  by_cases hK : w ∈ K
  · exact top ⟨hK, sub hw⟩
  · linarith [low w (mem_univ _) hK]

/-- **Theorem 8** of gamma_beta_gompertz.rst. On 50 units still running at the age 1, 10 found failed by 5, 100 still running at 30 and 10 found failed by 100, the likelihood of a Gompertz has at least two peaks: one with a shape below 0 and one with a shape above 0. -/
theorem gompertz_two_peaks : ∃ s₁ r₁ s₂ r₂ : ℝ, s₁ < 0 ∧ 0 < s₂ ∧ 0 < r₁ ∧ 0 < r₂ ∧
    IsLocalMax (fun p : ℝ × ℝ => lawLogLik (gompDens p.1 p.2) (gompSurv p.1 p.2) data) (s₁, r₁) ∧ IsLocalMax (fun p : ℝ × ℝ => lawLogLik (gompDens p.1 p.2) (gompSurv p.1 p.2) data) (s₂, r₂) := by
  -- from the log of the rate to the rate
  have move : ∀ p : ℝ × ℝ, (∀ᶠ w in 𝓝 p, gLik data w ≤ gLik data p) → IsLocalMax (fun p : ℝ × ℝ => lawLogLik (gompDens p.1 p.2) (gompSurv p.1 p.2) data) (p.1, exp p.2) := fun p h => by
    have c : ContinuousAt (fun q : ℝ × ℝ => (q.1, log q.2)) (p.1, exp p.2) := continuousAt_fst.prodMk (continuousAt_snd.log (exp_pos _).ne')
    have h' : ∀ᶠ w in 𝓝 ((fun q : ℝ × ℝ => (q.1, log q.2)) (p.1, exp p.2)), gLik data w ≤ gLik data p := by simpa using h
    filter_upwards [c.eventually h', continuousAt_snd.eventually (lt_mem_nhds (exp_pos p.2))] with q hq q0
    unfold gLik at hq
    simpa only [exp_log q0] using hq
  obtain ⟨p, hp, tp⟩ := peak_on (H := {p | p.1 ≤ 0}) (O := {p | p.1 < 0}) (isClosed_le continuous_fst continuous_const) (isOpen_lt continuous_fst continuous_const) (fun p (hp : p.1 < 0) => hp.le) (fun p h1 h2 => le_antisymm h1 (not_lt.1 h2))
    (q := (-0.5, log 0.08)) (by norm_num) (by unfold gLik; simp only; rw [exp_log (by norm_num)]; exact falling_high)
  obtain ⟨q, hq, tq⟩ := peak_on (H := {p | 0 ≤ p.1}) (O := {p | 0 < p.1}) (isClosed_le continuous_const continuous_fst) (isOpen_lt continuous_const continuous_fst) (fun p (hp : 0 < p.1) => hp.le) (fun p h1 h2 => le_antisymm (not_lt.1 h2) h1)
    (q := (0.03, log 0.0028)) (by norm_num) (by unfold gLik; simp only; rw [exp_log (by norm_num)]; exact rising_high)
  exact ⟨p.1, exp p.2, q.1, exp q.2, hp, hq, exp_pos _, exp_pos _, move p tp, move q tq⟩

end Surpyval.GammaBetaGompertzTwoPeaks

#print axioms Surpyval.GammaBetaGompertzTwoPeaks.gompertz_two_peaks
