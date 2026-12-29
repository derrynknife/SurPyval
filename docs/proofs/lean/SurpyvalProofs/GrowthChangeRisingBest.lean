import SurpyvalProofs.GrowthChangeRising

/-!
# A change at a time in `YamadaDelayedS` and `RayleighDefects`: Theorem 15a

Theorem 15a of `docs/proofs/growth.rst` (`growth_rising_best`): over the changes in a stretch between two failures, the ends counted in, and all `p` between 0 and 1 and `r ≥ 0`, `P` has a highest value (`rising_reached`), and it is reached at one of the two ends (`slopes_clash` is the contradiction of the page).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthChangeRisingBest

open GrowthRates GrowthChangeModel GrowthChangeBest GrowthChangeRising

variable {ι : Type*} [Fintype ι] {D : OneSystem ι}

/-! ## The integral -/

/-- What is expected, with the clock from `σ` to 1. -/
noncomputable def Zz (K : ℕ) (r σ : ℝ) : ℝ := ∫ v in σ..1, wv K r v

lemma Zz_cont (K : ℕ) : Continuous fun q : ℝ × ℝ => Zz K q.1 q.2 := by
  have c : Continuous fun q : (ℝ × ℝ) × ℝ => wv K q.1.1 q.2 := by unfold wv; fun_prop
  have a := intervalIntegral.continuous_parametric_intervalIntegral_of_continuous (μ := volume) (a₀ := 1) (f := fun (q : ℝ × ℝ) (v : ℝ) => wv K q.1 v) (s := fun q : ℝ × ℝ => q.2) c continuous_snd
  refine a.neg.congr fun q => ?_
  unfold Zz; rw [intervalIntegral.integral_symm]; rfl

lemma Zz_pos (K : ℕ) (r : ℝ) {σ : ℝ} (h0 : 0 ≤ σ) (h1 : σ < 1) : 0 < Zz K r σ :=
  intervalIntegral.intervalIntegral_pos_of_pos_on ((wv_cont K r).intervalIntegrable _ _) (fun _ hv => wv_pos K r (h0.trans_lt hv.1)) h1

lemma pow_line (K : ℕ) {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) (hy : y ≤ 1) : y ^ K ≤ x ^ K + K * (y - x) := by
  induction K with
  | zero => simp
  | succ K ih =>
    have y0 := hx.trans hxy
    have a : y ^ K ≤ 1 := pow_le_one₀ y0 hy
    have b := mul_le_mul_of_nonneg_left ih hx
    have c := mul_le_mul_of_nonneg_left a (sub_nonneg.2 hxy)
    have d : x * (K * (y - x)) ≤ K * (y - x) := mul_le_of_le_one_left (mul_nonneg (Nat.cast_nonneg K) (sub_nonneg.2 hxy)) (hxy.trans hy)
    rw [pow_succ, pow_succ]; push_cast; nlinarith

/-- The log of the integral falls no faster than `r σ ^ K` and a log. -/
lemma Zz_low (K : ℕ) {r σ σ₁ : ℝ} (hr : 0 ≤ r) (h0 : 0 ≤ σ) (h1 : σ ≤ σ₁) (h2 : σ₁ < 1) : -log (Zz K r σ) ≤ r * σ ^ K + 2 * log (1 + r) + (K + log 2 - 2 * log (1 - σ₁)) := by
  have s1 : 0 < 1 - σ := by linarith
  have r1 : 0 < 1 + r := by linarith
  set δ := (1 - σ) / (1 + r) with eδ
  have δ0 : 0 < δ := div_pos s1 r1
  have δ1 : δ ≤ 1 - σ := div_le_self s1.le (by linarith)
  have rδ : r * δ ≤ 1 := by rw [eδ, mul_div_assoc', div_le_one r1]; nlinarith
  have cw := wv_cont K r
  have c2 : Continuous fun v => exp (-(r * σ ^ K + K)) * (v - σ) := by fun_prop
  have a : ∫ v in σ..(σ + δ), exp (-(r * σ ^ K + K)) * (v - σ) ≤ ∫ v in σ..(σ + δ), wv K r v :=
    intervalIntegral.integral_mono_on (by linarith) (c2.intervalIntegrable _ _) (cw.intervalIntegrable _ _) fun v hv => by
      have v1 : v ≤ 1 := by linarith [hv.2]
      have p := pow_line K h0 hv.1 v1
      have q := mul_le_mul_of_nonneg_left p hr
      have t : r * (K * (v - σ)) ≤ K := by
        have x : r * (v - σ) ≤ 1 := (mul_le_mul_of_nonneg_left (by linarith [hv.2] : v - σ ≤ δ) hr).trans rδ
        have := mul_le_mul_of_nonneg_left x (Nat.cast_nonneg (α := ℝ) K); linarith
      unfold wv
      rw [mul_comm v]
      exact mul_le_mul (exp_le_exp.2 (by linarith)) (by linarith) (sub_nonneg.2 hv.1) (exp_pos _).le
  have b : ∫ v in σ..(σ + δ), wv K r v ≤ Zz K r σ :=
    intervalIntegral.integral_mono_interval le_rfl (by linarith) (by linarith) (by filter_upwards [ae_restrict_mem measurableSet_Ioc] with v hv using (wv_pos K r (h0.trans_lt hv.1)).le) (cw.intervalIntegrable _ _)
  have i : ∫ v in σ..(σ + δ), exp (-(r * σ ^ K + K)) * (v - σ) = exp (-(r * σ ^ K + K)) * (δ ^ 2 / 2) := by
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun v => (v - σ) ^ 2 / 2) (fun v _ => ?_) ((by fun_prop : Continuous fun v => v - σ).intervalIntegrable _ _)]
    · ring
    · refine ((((hasDerivAt_id v).sub_const σ).pow 2).div_const 2).congr_deriv ?_; simp
  rw [i] at a
  have l := log_le_log (by positivity) (a.trans b)
  rw [log_mul (exp_pos _).ne' (by positivity), log_exp, log_div (by positivity) two_ne_zero, log_pow, eδ, log_div s1.ne' r1.ne'] at l
  have m := log_le_log (by linarith : 0 < 1 - σ₁) (by linarith : 1 - σ₁ ≤ 1 - σ)
  push_cast at l; linarith

/-! ## The highest value is reached -/

section
variable {E : Finset ι} {y z : ℝ} (h : D.Legal) (hx : ∀ i, 0 < D.x i) (hyz : y ≤ z) (p1 : Place D E y) (p2 : Place D E z)
include h hx hyz p1 p2

lemma in_place {τ : ℝ} (ht : τ ∈ Icc y z) : Place D E τ :=
  ⟨p1.after.trans_le ht.1, ht.2.trans_lt p2.till, fun i hi => (p1.early i hi).trans ht.1, fun i hi => ht.2.trans (p2.late i hi), p1.some, p1.other⟩

/-- Where the failures are on the clock. -/
lemma places_in {τ p : ℝ} (ht : τ ∈ Icc y z) (hp : p ∈ Ioo (0:ℝ) 1) : 0 ≤ (1 - p) * D.s / τ ∧ (1 - p) * D.s / τ ≤ D.s / y ∧ (∀ i, (1 - p) * D.s / τ ≤ z1 τ p (D.x i)) ∧ ∀ i ∉ E, 1 - p ≤ z2 D τ p (D.x i) ∧ z2 D τ p (D.x i) ≤ 1 ∧ (1 - p) * D.s / τ ≤ z2 D τ p (D.x i) := by
  have pl := in_place h hx hyz p1 p2 ht
  have s0 := h.s_nonneg
  have t0 := s0.trans_lt pl.after
  have y0 := s0.trans_lt p1.after
  have q := sub_pos.2 hp.2
  have T := sub_pos.2 pl.till
  have a : (1 - p) * D.s / τ ≤ 1 - p := by rw [div_le_iff₀ t0]; exact mul_le_mul_of_nonneg_left pl.after.le q.le
  refine ⟨div_nonneg (mul_nonneg q.le s0) t0.le, ?_, fun i => ?_, fun i hi => ?_⟩
  · exact div_le_div₀ s0 (mul_le_of_le_one_left s0 (by linarith [hp.1])) y0 ht.1
  · exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (h.x_in i).1 q.le) t0.le
  · have l := sub_nonneg.2 (pl.late i hi)
    have b : 0 ≤ p * (D.x i - τ) / (D.T - τ) := div_nonneg (mul_nonneg hp.1.le l) T.le
    have c : p * (D.x i - τ) / (D.T - τ) ≤ p := by rw [div_le_iff₀ T]; exact mul_le_mul_of_nonneg_left (by linarith [(h.x_in i).2]) hp.1.le
    unfold z2; exact ⟨by linarith, by linarith, by linarith⟩

open Classical in
lemma rising_cont (K : ℕ) : ContinuousOn (fun q : ℝ × ℝ × ℝ => riseQ K D E q.1 q.2.1 q.2.2) (Icc y z ×ˢ Ici 0 ×ˢ Ioo 0 1) := by
  have form : ∀ q ∈ Icc y z ×ˢ (Ici (0:ℝ) ×ˢ Ioo (0:ℝ) 1), riseQ K D E q.1 q.2.1 q.2.2 = _ := fun q hq => rise_page_form h hx (in_place h hx hyz p1 p2 hq.1).after (in_place h hx hyz p1 p2 hq.1).till K E q.2.1 hq.2.2
  refine ContinuousOn.congr ?_ form
  rintro ⟨τ, r, p⟩ ⟨ht, hr, hp⟩
  have pl := in_place h hx hyz p1 p2 ht
  obtain ⟨σ0, σ1, -, late⟩ := places_in h hx hyz p1 p2 ht hp
  have y0 := h.s_nonneg.trans_lt p1.after
  have t0 : τ ≠ 0 := (h.s_nonneg.trans_lt pl.after).ne'
  have T : D.T - τ ≠ 0 := (sub_pos.2 pl.till).ne'
  have a : p ≠ 0 := hp.1.ne'
  have b : 1 - p ≠ 0 := (sub_pos.2 hp.2).ne'
  have ct : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.1) (τ, r, p) := by fun_prop
  have cr : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) (τ, r, p) := by fun_prop
  have cp : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.2) (τ, r, p) := by fun_prop
  have cT : ContinuousAt (fun q : ℝ × ℝ × ℝ => D.T - q.1) (τ, r, p) := by fun_prop
  have cq : ContinuousAt (fun q : ℝ × ℝ × ℝ => 1 - q.2.2) (τ, r, p) := by fun_prop
  have cz1 : ∀ x, ContinuousAt (fun q : ℝ × ℝ × ℝ => z1 q.1 q.2.2 x) (τ, r, p) := fun x => by unfold z1; exact (cq.mul continuousAt_const).div ct t0
  have cz2 : ∀ x, ContinuousAt (fun q : ℝ × ℝ × ℝ => z2 D q.1 q.2.2 x) (τ, r, p) := fun x => by unfold z2; exact cq.add ((cp.mul (continuousAt_const.sub ct)).div cT T)
  have cσ : ContinuousAt (fun q : ℝ × ℝ × ℝ => (1 - q.2.2) * D.s / q.1) (τ, r, p) := (cq.mul continuousAt_const).div ct t0
  have cI : ContinuousAt (fun q : ℝ × ℝ × ℝ => log (∫ v in ((1 - q.2.2) * D.s / q.1)..1, wv K q.2.1 v)) (τ, r, p) := by
    have e : ContinuousAt (fun q : ℝ × ℝ × ℝ => Zz K q.2.1 ((1 - q.2.2) * D.s / q.1)) (τ, r, p) := ContinuousAt.comp (g := fun q : ℝ × ℝ => Zz K q.1 q.2) (f := fun q : ℝ × ℝ × ℝ => (q.2.1, (1 - q.2.2) * D.s / q.1)) (Zz_cont K).continuousAt (cr.prodMk cσ)
    exact e.log (Zz_pos K r σ0 (σ1.trans_lt ((div_lt_one y0).2 p1.after))).ne'
  have s1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => ∑ i ∈ Eᶜ, D.m i * log (z2 D q.1 q.2.2 (D.x i))) (τ, r, p) := by
    refine tendsto_finsetSum _ fun i hi => ?_
    exact ((cz2 _).log ((sub_pos.2 hp.2).trans_le (late i (Finset.mem_compl.1 hi)).1).ne').const_mul _
  have s2 : ContinuousAt (fun q : ℝ × ℝ × ℝ => ∑ i ∈ E, D.m i * z1 q.1 q.2.2 (D.x i) ^ K) (τ, r, p) := tendsto_finsetSum _ fun i _ => ((cz1 _).pow K).const_mul _
  have s3 : ContinuousAt (fun q : ℝ × ℝ × ℝ => ∑ i ∈ Eᶜ, D.m i * z2 D q.1 q.2.2 (D.x i) ^ K) (τ, r, p) := tendsto_finsetSum _ fun i _ => ((cz2 _).pow K).const_mul _
  exact (((((((cq.log b).const_mul _).add ((cp.log a).const_mul _)).add s1).sub (cr.mul (s2.add s3))).sub (cI.const_mul _)).add ((continuousAt_const.sub ((ct.log t0).const_mul _)).sub ((cT.log T).const_mul _))).continuousWithinAt

/-- **Theorem 15a** of growth.rst, the first part: the highest value is reached. -/
theorem rising_reached {K : ℕ} (hK : 1 ≤ K) (later : ∃ i, i ∉ E ∧ z < D.x i) :
    ∃ τ ∈ Icc y z, ∃ r ∈ Ici (0:ℝ), ∃ p ∈ Ioo (0:ℝ) 1, ∀ τ' ∈ Icc y z, ∀ r' ∈ Ici (0:ℝ), ∀ p' ∈ Ioo (0:ℝ) 1, riseQ K D E τ' r' p' ≤ riseQ K D E τ r p := by
  classical
  obtain ⟨n1, n2⟩ := counts_pos h p1
  have n2' : 0 < D.many Eᶜ := by have := many_add (D := D) E; linarith
  obtain ⟨j, hj, lj⟩ := later
  have y0 := h.s_nonneg.trans_lt p1.after
  have Tz := sub_pos.2 p2.till
  have σ1 : D.s / y < 1 := (div_lt_one y0).2 p1.after
  set η := min (1 - D.s / y) ((D.x j - z) / (D.T - z)) with eη
  have η0 : 0 < η := lt_min (by linarith) (div_pos (sub_pos.2 lj) Tz)
  set m := D.m j * η ^ K with em
  have m0 : 0 < m := mul_pos (h.m_pos j) (pow_pos η0 K)
  set C := D.N * (K + log 2 - 2 * log (1 - D.s / y)) + (∑ i ∈ E, D.m i * log (D.x i) - 2 * D.many E * log y - D.many Eᶜ * log (D.T - z)) with eC
  refine strip_highest (f := fun q : ℝ × ℝ × ℝ => riseQ K D E q.1 q.2.1 q.2.2) hyz isClosed_Ici (self_mem_Ici (a := (0:ℝ))) (rising_cont h hx hyz p1 p2 K) (C := C) (α := D.many Eᶜ) (β := 2 * D.many E) (N := 2 * D.N) (m := m) n2' (by linarith) (by linarith [N_pos h]) m0 fun τ ht r hr p hp => ?_
  have hr : 0 ≤ r := hr
  have pl := in_place h hx hyz p1 p2 ht
  obtain ⟨σ0, σle, early, late⟩ := places_in h hx hyz p1 p2 ht hp
  set σ := (1 - p) * D.s / τ with eσ
  have t0 := h.s_nonneg.trans_lt pl.after
  have T := sub_pos.2 pl.till
  have q := sub_pos.2 hp.2
  beta_reduce
  rw [rise_page_form h hx pl.after pl.till K E r hp, abs_of_nonneg hr]
  have b1 := mul_le_mul_of_nonneg_left (Zz_low K hr σ0 σle σ1) (N_pos h).le
  have b2 : ∑ i ∈ Eᶜ, D.m i * log (z2 D τ p (D.x i)) ≤ 0 := Finset.sum_nonpos fun i hi => by
    obtain ⟨l1, l2, -⟩ := late i (Finset.mem_compl.1 hi)
    exact mul_nonpos_of_nonneg_of_nonpos (h.m_pos i).le (log_nonpos (q.le.trans l1) l2)
  have b3 : D.N * σ ^ K + m ≤ ∑ i ∈ E, D.m i * z1 τ p (D.x i) ^ K + ∑ i ∈ Eᶜ, D.m i * z2 D τ p (D.x i) ^ K := by
    have g : σ ^ K + η ^ K ≤ z2 D τ p (D.x j) ^ K := by
      have far : σ + η ≤ z2 D τ p (D.x j) := by
        have g1 : σ ≤ (1 - p) * (D.s / y) := by rw [eσ, mul_div_assoc]; exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left h.s_nonneg y0 ht.1) q.le
        have g2 : (D.x j - z) / (D.T - z) ≤ (D.x j - τ) / (D.T - τ) := by
          rw [div_le_div_iff₀ Tz T]; nlinarith [ht.2, (h.x_in j).2]
        have g3 := mul_le_mul_of_nonneg_left (min_le_left (1 - D.s / y) ((D.x j - z) / (D.T - z))) q.le
        have g4 := mul_le_mul_of_nonneg_left ((min_le_right (1 - D.s / y) ((D.x j - z) / (D.T - z))).trans g2) hp.1.le
        rw [← eη] at g3 g4
        unfold z2; rw [mul_div_assoc]; nlinarith
      exact (pow_add_pow_le σ0 η0.le (by omega)).trans (pow_le_pow_left₀ (add_nonneg σ0 η0.le) far K)
    have e1 : ∑ i ∈ E, D.m i * σ ^ K ≤ ∑ i ∈ E, D.m i * z1 τ p (D.x i) ^ K := Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (pow_le_pow_left₀ σ0 (early i) K) (h.m_pos i).le
    have e2 : ∑ i ∈ Eᶜ, (D.m i * σ ^ K + if i = j then m else 0) ≤ ∑ i ∈ Eᶜ, D.m i * z2 D τ p (D.x i) ^ K := Finset.sum_le_sum fun i hi => by
      split_ifs with e
      · subst e
        have := mul_le_mul_of_nonneg_left g (h.m_pos i).le; rw [em]; linarith
      · rw [add_zero]; exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ σ0 (late i (Finset.mem_compl.1 hi)).2.2 K) (h.m_pos i).le
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Eᶜ j, ite_eq_left (Finset.mem_compl.2 hj), ← Finset.sum_mul] at e2
    rw [← Finset.sum_mul] at e1
    have e3 : D.N * σ ^ K = (∑ i ∈ E, D.m i) * σ ^ K + (∑ i ∈ Eᶜ, D.m i) * σ ^ K := by rw [← add_mul, Finset.sum_add_sum_compl]; rfl
    linarith
  have b4 := mul_le_mul_of_nonneg_left b3 hr
  have b5 := mul_le_mul_of_nonneg_left (log_le_log y0 ht.1) (by linarith : 0 ≤ 2 * D.many E)
  have b6 := mul_le_mul_of_nonneg_left (log_le_log Tz (by linarith [ht.2] : D.T - z ≤ D.T - τ)) n2'.le
  have b7 : -(D.N * log (∫ v in σ..1, wv K r v)) = D.N * -log (Zz K r σ) := by unfold Zz; ring
  linarith
end

/-! ## At an end -/

/-- `h` of the page's proof, the slope of `log (v e^(-r v ^ K))`. -/
noncomputable def hL (K : ℕ) (r v : ℝ) : ℝ := v⁻¹ - r * (K * v ^ (K - 1))

lemma logw_slope (K : ℕ) (r : ℝ) {f : ℝ → ℝ} {f' x : ℝ} (hf : HasDerivAt f f' x) (h0 : 0 < f x) : HasDerivAt (fun t => log (f t) - r * f t ^ K) (hL K r (f x) * f') x := by
  refine ((hf.log h0.ne').sub ((hf.pow K).const_mul r)).congr_deriv ?_
  unfold hL; rw [div_eq_mul_inv]; ring

lemma int_slope (K : ℕ) (r : ℝ) {f g : ℝ → ℝ} {f' g' x : ℝ} (hf : HasDerivAt f f' x) (hg : HasDerivAt g g' x) : HasDerivAt (fun t => ∫ v in (f t)..(g t), wv K r v) (wv K r (g x) * g' - wv K r (f x) * f') x := by
  have c := wv_cont K r
  have F : ∀ u, HasDerivAt (fun u => ∫ v in (0:ℝ)..u, wv K r v) (wv K r u) u := fun u => intervalIntegral.integral_hasDerivAt_right (c.intervalIntegrable _ _) (c.stronglyMeasurableAtFilter _ _) c.continuousAt
  have e : (fun t => ∫ v in (f t)..(g t), wv K r v) = fun t => (∫ v in (0:ℝ)..(g t), wv K r v) - ∫ v in (0:ℝ)..(f t), wv K r v := by
    funext t; exact (intervalIntegral.integral_interval_sub_left (c.intervalIntegrable _ _) (c.intervalIntegrable _ _)).symm
  rw [e]; exact ((F _).comp x hg).sub ((F _).comp x hf)

section
variable {E : Finset ι} {τ : ℝ} (h : D.Legal) (hx : ∀ i, 0 < D.x i) (pl : Place D E τ) {b c r : ℝ} (hb : 0 < b) (hc : 0 < c) (hr : 0 ≤ r) {K : ℕ}
include h hx pl hb hc

open Classical in
lemma slope_tau : HasDerivAt (fun t => riseL K D E r b c t) ((b - c) * (∑ i ∈ Eᶜ, D.m i * hL K r (vl b c τ (D.x i)) - D.N * (wv K r (vl b c τ D.T) / ∫ v in (b * D.s)..(vl b c τ D.T), wv K r v))) τ := by
  have dv : ∀ x, HasDerivAt (fun t => vl b c t x) (b - c) τ := fun x => by
    unfold vl; exact (((hasDerivAt_id τ).const_mul b).add (((hasDerivAt_id τ).const_sub x).const_mul c)).congr_deriv (by ring)
  have d2 : HasDerivAt (fun t => ∑ i ∈ Eᶜ, D.m i * (log c + log (vl b c t (D.x i)) - r * vl b c t (D.x i) ^ K)) (∑ i ∈ Eᶜ, D.m i * (hL K r (vl b c τ (D.x i)) * (b - c))) τ := by
    refine HasDerivAt.fun_sum fun i hi => ?_
    have := ((logw_slope K r (dv (D.x i)) (vl_pos h hx hb hc pl.after pl.till (pl.late i (Finset.mem_compl.1 hi)))).const_add (log c)).const_mul (D.m i)
    simpa only [add_sub_assoc] using this
  have d3 := (int_slope K r (hasDerivAt_const τ (b * D.s)) (dv D.T)).log (whole_pos h hx hb hc pl.after pl.till K r).ne'
  refine ((d2.const_add (∑ i ∈ E, D.m i * (log b + log (b * D.x i) - r * (b * D.x i) ^ K))).sub (d3.const_mul D.N)).congr_deriv ?_
  have e : ∑ i ∈ Eᶜ, D.m i * (hL K r (vl b c τ (D.x i)) * (b - c)) = (b - c) * ∑ i ∈ Eᶜ, D.m i * hL K r (vl b c τ (D.x i)) := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]; ring

open Classical in
lemma slope_b : HasDerivAt (fun b => riseL K D E r b c τ) (∑ i ∈ E, D.m i * (b⁻¹ + hL K r (b * D.x i) * D.x i) + τ * ∑ i ∈ Eᶜ, D.m i * hL K r (vl b c τ (D.x i)) - D.N * ((wv K r (vl b c τ D.T) * τ - wv K r (b * D.s) * D.s) / ∫ v in (b * D.s)..(vl b c τ D.T), wv K r v)) b := by
  have dv : ∀ x, HasDerivAt (fun b => vl b c τ x) τ b := fun x => by
    unfold vl; exact (((hasDerivAt_id b).mul_const τ).add_const _).congr_deriv (by ring)
  have dx : ∀ x, HasDerivAt (fun b : ℝ => b * x) x b := fun x => by simpa using (hasDerivAt_id b).mul_const x
  have d1 : HasDerivAt (fun b => ∑ i ∈ E, D.m i * (log b + log (b * D.x i) - r * (b * D.x i) ^ K)) (∑ i ∈ E, D.m i * (b⁻¹ + hL K r (b * D.x i) * D.x i)) b := by
    refine HasDerivAt.fun_sum fun i _ => ?_
    have := ((hasDerivAt_log hb.ne').add (logw_slope K r (dx (D.x i)) (mul_pos hb (hx i)))).const_mul (D.m i)
    refine this.congr_of_eventuallyEq (Eventually.of_forall fun b => ?_)
    simp only [Pi.add_apply]; ring
  have d2 : HasDerivAt (fun b => ∑ i ∈ Eᶜ, D.m i * (log c + log (vl b c τ (D.x i)) - r * vl b c τ (D.x i) ^ K)) (∑ i ∈ Eᶜ, D.m i * (hL K r (vl b c τ (D.x i)) * τ)) b := by
    refine HasDerivAt.fun_sum fun i hi => ?_
    have := ((logw_slope K r (dv (D.x i)) (vl_pos h hx hb hc pl.after pl.till (pl.late i (Finset.mem_compl.1 hi)))).const_add (log c)).const_mul (D.m i)
    simpa only [add_sub_assoc] using this
  have d3 := (int_slope K r (dx D.s) (dv D.T)).log (whole_pos h hx hb hc pl.after pl.till K r).ne'
  refine ((d1.add d2).sub (d3.const_mul D.N)).congr_deriv ?_
  have e : ∑ i ∈ Eᶜ, D.m i * (hL K r (vl b c τ (D.x i)) * τ) = τ * ∑ i ∈ Eᶜ, D.m i * hL K r (vl b c τ (D.x i)) := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]

include hr in
/-- The two slopes cannot both be 0 where the paces differ. -/
lemma slopes_clash (hK : 1 ≤ K) (hne : b ≠ c) (s1 : HasDerivAt (fun t => riseL K D E r b c t) 0 τ) (s2 : HasDerivAt (fun b => riseL K D E r b c τ) 0 b) : False := by
  classical
  have w := whole_pos h hx hb hc pl.after pl.till K r
  set M := ∫ v in (b * D.s)..(vl b c τ D.T), wv K r v
  have e1 := (slope_tau h hx pl hb hc (r := r) (K := K)).unique s1
  have e2 := (slope_b h hx pl hb hc (r := r) (K := K)).unique s2
  set H := ∑ i ∈ Eᶜ, D.m i * hL K r (vl b c τ (D.x i))
  have eH : H = D.N * (wv K r (vl b c τ D.T) / M) := by
    rcases mul_eq_zero.1 e1 with z | z
    · exact absurd (sub_eq_zero.1 z) hne
    · linarith
  have H0 : 0 < H := by rw [eH]; exact mul_pos (N_pos h) (div_pos (wv_pos K r (vl_pos h hx hb hc pl.after pl.till pl.till.le)) w)
  -- some late failure has a slope above 0
  obtain ⟨j, hj, lj⟩ : ∃ j ∈ Eᶜ, 0 < D.m j * hL K r (vl b c τ (D.x j)) := by
    by_contra n
    push Not at n
    exact absurd (Finset.sum_nonpos n) (not_le.2 H0)
  have lj := pos_of_mul_pos_right lj (h.m_pos j).le
  have vj := vl_pos h hx hb hc pl.after pl.till (pl.late j (Finset.mem_compl.1 hj))
  have below : ∀ v, 0 < v → v * hL K r v = 1 - K * (r * v ^ K) := fun v hv => by
    have : v ^ K = v * v ^ (K - 1) := by rw [← pow_succ']; congr 1; omega
    unfold hL; rw [this]; field_simp
  have small : K * (r * vl b c τ (D.x j) ^ K) < 1 := by have := mul_pos vj lj; rw [below _ vj] at this; linarith
  have up : ∀ i ∈ E, 0 < D.m i * (b⁻¹ + hL K r (b * D.x i) * D.x i) := fun i hi => by
    have bx := mul_pos hb (hx i)
    have le : b * D.x i ≤ vl b c τ (D.x j) := by
      unfold vl
      have := mul_le_mul_of_nonneg_left (pl.early i hi) hb.le
      have := mul_nonneg hc.le (sub_nonneg.2 (pl.late j (Finset.mem_compl.1 hj))); linarith
    have p : K * (r * (b * D.x i) ^ K) ≤ K * (r * vl b c τ (D.x j) ^ K) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ bx.le le K) hr) (Nat.cast_nonneg K)
    have q : hL K r (b * D.x i) * D.x i = b⁻¹ * (1 - K * (r * (b * D.x i) ^ K)) := by rw [← below _ bx]; field_simp
    rw [q]
    have bi := inv_pos.2 hb
    exact mul_pos (h.m_pos i) (add_pos bi (mul_pos bi (by linarith)))
  have U : 0 < ∑ i ∈ E, D.m i * (b⁻¹ + hL K r (b * D.x i) * D.x i) := Finset.sum_pos up pl.some
  have last : 0 ≤ D.N * (wv K r (b * D.s) * D.s / M) := mul_nonneg (N_pos h).le (div_nonneg (mul_nonneg (mul_nonneg (mul_nonneg hb.le h.s_nonneg) (exp_pos _).le) h.s_nonneg) w.le)
  have : D.N * ((wv K r (vl b c τ D.T) * τ - wv K r (b * D.s) * D.s) / M) = τ * H - D.N * (wv K r (b * D.s) * D.s / M) := by rw [eH]; ring
  rw [this] at e2; linarith
end

section
variable {E : Finset ι} {y z : ℝ} (h : D.Legal) (hx : ∀ i, 0 < D.x i) (hyz : y ≤ z) (p1 : Place D E y) (p2 : Place D E z)
include h hx hyz p1 p2

/-- **Theorem 15a** of growth.rst. `E` are the failures before every time from `y` to `z`, the others are after it, and one of them after `z`. Over all these times, all `p` and all `r ≥ 0`, `P` has a highest value, and it is reached at `y` or at `z`. -/
theorem growth_rising_best {K : ℕ} (hK : 1 ≤ K) (later : ∃ i, i ∉ E ∧ z < D.x i) :
    ∃ τ, (τ = y ∨ τ = z) ∧ ∃ r ∈ Ici (0:ℝ), ∃ p ∈ Ioo (0:ℝ) 1, ∀ τ' ∈ Icc y z, ∀ r' ∈ Ici (0:ℝ), ∀ p' ∈ Ioo (0:ℝ) 1, riseQ K D E τ' r' p' ≤ riseQ K D E τ r p := by
  classical
  obtain ⟨τ, ht, r, hr, p, hp, top⟩ := rising_reached h hx hyz p1 p2 hK later
  by_cases hi : y < τ ∧ τ < z
  swap
  · refine ⟨τ, ?_, r, hr, p, hp, top⟩
    by_contra n
    push Not at n
    exact hi ⟨lt_of_le_of_ne ht.1 (Ne.symm n.1), lt_of_le_of_ne ht.2 n.2⟩
  have hr : 0 ≤ r := hr
  have pl := in_place h hx hyz p1 p2 ht
  have t0 := h.s_nonneg.trans_lt pl.after
  have hb : 0 < (1 - p) / τ := div_pos (sub_pos.2 hp.2) t0
  have hc : 0 < p / (D.T - τ) := div_pos hp.1 (sub_pos.2 pl.till)
  set b := (1 - p) / τ with eb
  set c := p / (D.T - τ) with ec
  -- any paces are no better, with the same `r`
  have all : ∀ t ∈ Icc y z, ∀ b' c', 0 < b' → 0 < c' → riseL K D E r b' c' t ≤ riseL K D E r b c τ := fun t ht' b' c' hb' hc' => by
    have pt := in_place h hx hyz p1 p2 ht'
    obtain ⟨a1, a2, a3⟩ := rise_places h hx pt.after pt.till K r pt.late hb' hc'
    rw [a3]; exact top t ht' _ (mul_nonneg hr (pow_pos a2 K).le) _ a1
  rcases eq_or_ne b c with e | e
  · -- no change: the value is the same at `y`
    have same : ∀ t, riseL K D E r b b t = riseL K D E r b b τ := fun t => by
      have : ∀ t x, vl b b t x = b * x := fun t x => by unfold vl; ring
      unfold riseL; simp only [this]
    have py := in_place h hx hyz p1 p2 (left_mem_Icc.2 hyz)
    obtain ⟨a1, a2, a3⟩ := rise_places h hx py.after py.till K r py.late hb hb
    refine ⟨y, Or.inl rfl, _, mul_nonneg hr (pow_pos a2 K).le, _, a1, fun τ' ht' r' hr' p' hp' => (top τ' ht' r' hr' p' hp').trans (le_of_eq ?_)⟩
    rw [← a3, same y]; unfold riseQ; rw [← eb, ← ec, ← e]
  · exfalso
    have m1 : IsLocalMax (fun t => riseL K D E r b c t) τ := by filter_upwards [Icc_mem_nhds hi.1 hi.2] with t ht' using all t ht' b c hb hc
    have m2 : IsLocalMax (fun b => riseL K D E r b c τ) b := by filter_upwards [lt_mem_nhds hb] with b' hb' using all τ ht b' c hb' hc
    have d1 := slope_tau h hx pl hb hc (r := r) (K := K)
    have d2 := slope_b h hx pl hb hc (r := r) (K := K)
    exact slopes_clash h hx pl hb hc hr hK e (by have := d1; rwa [m1.hasDerivAt_eq_zero d1] at this) (by have := d2; rwa [m2.hasDerivAt_eq_zero d2] at this)
end

end Surpyval.GrowthChangeRisingBest

#print axioms Surpyval.GrowthChangeRisingBest.rising_reached
#print axioms Surpyval.GrowthChangeRisingBest.growth_rising_best
