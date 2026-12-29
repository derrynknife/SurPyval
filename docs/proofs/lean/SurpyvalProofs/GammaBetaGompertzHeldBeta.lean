import SurpyvalProofs.GammaBetaGompertzHeld
import SurpyvalProofs.GammaBetaGompertzBetaBest

/-!
# One parameter held: the Beta

Theorem 5 of `docs/proofs/gamma_beta_gompertz.rst` for a Beta with one of its shapes held: there is a best value of the other exactly when some unit is known to have failed by an age below 1, and some unit to have outlived one above 0.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzHeld

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzBetaLaw GammaBetaGompertzBetaOneAge GammaBetaGompertzBetaBest

variable {rows : List Row} {a b x : ℝ}

/-- With one more in `b` the failure is sooner, with more in `a` later. -/
lemma b_sooner {b' : ℝ} (ha : 0 < a) (hb : 0 < b) (h : b < b') (hx : x ∈ Ioo (0 : ℝ) 1) : betaSurv a b' x < betaSurv a b x := by
  have hb' := hb.trans h
  refine later (s := Ioo 0 1) (ρ := fun x => ProbabilityTheory.beta a b' / ProbabilityTheory.beta a b * (1 - x) ^ (b - b')) isOpen_Ioo hx hx.1.le (law ha hb') (law ha hb) (fun x hx => GammaBetaGompertzBetaOneAge.dens_pos ha hb' hx) (fun x hx => ?_) fun x hx y hy hxy => ?_
  · have x1 : 0 < 1 - x := by linarith [hx.2]
    have k1 := (beta_eq (v := (a, b)) ⟨ha, hb⟩).1
    have k2 := (beta_eq (v := (a, b')) ⟨ha, hb'⟩).1
    rw [show betaDens a b x = _ from dens_inside (v := (a, b)) ⟨ha, hb⟩ hx, show betaDens a b' x = _ from dens_inside (v := (a, b')) ⟨ha, hb'⟩ hx]
    have e : exp (ages (a, b) x) = (1 - x) ^ (b - b') * exp (ages (a, b') x) := by
      rw [rpow_def_of_pos x1, ← exp_add]; congr 1; unfold ages; ring
    simp only at k1 k2
    rw [e]; field_simp
  · have y1 : 0 < 1 - y := by linarith [hy.2]
    have k1 := (beta_eq (v := (a, b)) ⟨ha, hb⟩).1
    have k2 := (beta_eq (v := (a, b')) ⟨ha, hb'⟩).1
    exact mul_lt_mul_of_pos_left (rpow_lt_rpow_of_neg y1 (by linarith) (by linarith)) (div_pos k2 k1)

lemma a_later {a' : ℝ} (ha : 0 < a) (hb : 0 < b) (h : a < a') (hx : x ∈ Ioo (0 : ℝ) 1) : betaSurv a b x < betaSurv a' b x := by
  have ha' := ha.trans h
  refine later (s := Ioo 0 1) (ρ := fun x => ProbabilityTheory.beta a b / ProbabilityTheory.beta a' b * x ^ (a' - a)) isOpen_Ioo hx hx.1.le (law ha hb) (law ha' hb) (fun x hx => GammaBetaGompertzBetaOneAge.dens_pos ha hb hx) (fun x hx => ?_) fun x hx y hy hxy => ?_
  · have k1 := (beta_eq (v := (a, b)) ⟨ha, hb⟩).1
    have k2 := (beta_eq (v := (a', b)) ⟨ha', hb⟩).1
    rw [show betaDens a b x = _ from dens_inside (v := (a, b)) ⟨ha, hb⟩ hx, show betaDens a' b x = _ from dens_inside (v := (a', b)) ⟨ha', hb⟩ hx]
    have e : exp (ages (a', b) x) = x ^ (a' - a) * exp (ages (a, b) x) := by
      rw [rpow_def_of_pos hx.1, ← exp_add]; congr 1; unfold ages; ring
    simp only at k1 k2
    rw [e]; field_simp
  · have k1 := (beta_eq (v := (a, b)) ⟨ha, hb⟩).1
    have k2 := (beta_eq (v := (a', b)) ⟨ha', hb⟩).1
    exact mul_lt_mul_of_pos_left (rpow_lt_rpow hx.1.le hxy (by linarith)) (div_pos k1 k2)

lemma dens_cont (hx : x ∈ Ioo (0 : ℝ) 1) : ContinuousOn (fun v : ℝ × ℝ => betaDens v.1 v.2 x) Both := by
  have e : EqOn (fun v : ℝ × ℝ => betaDens v.1 v.2 x) (fun v => exp (ages v x - logB v)) Both := fun v hv => by
    simp only
    rw [show betaDens v.1 v.2 x = _ from dens_inside hv hx, ← (beta_eq hv).2, exp_sub, exp_log (beta_eq hv).1]
  refine ContinuousOn.congr (ContinuousOn.rexp (ContinuousOn.sub ?_ logB_cont)) e
  unfold ages; fun_prop

/-- The density at an age goes to 0 as `b` goes to infinity. -/
lemma dens_b_top (ha : 0 < a) (hx : x ∈ Ioo (0 : ℝ) 1) : Tendsto (fun b => betaDens a b x) atTop (𝓝 0) := by
  obtain ⟨C, N0, C0, hN0, h⟩ := GammaBetaGompertzBetaWays.dens_le_around hx
  set d := x / 8 with hd
  have d0 : 0 < d := by have := hx.1; positivity
  have T : Tendsto (fun b : ℝ => d ^ 2 * (a + b)) atTop atTop := (tendsto_atTop_add_const_left _ a tendsto_id).const_mul_atTop (by positivity)
  have k := ((tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp T).const_mul (C * exp 1 / d ^ 2)
  rw [mul_zero] at k
  refine squeeze_zero' (by filter_upwards [eventually_gt_atTop 0] with b hb using (GammaBetaGompertzBetaOneAge.dens_pos ha hb hx).le) ?_ k
  filter_upwards [eventually_gt_atTop 0, eventually_ge_atTop N0, eventually_ge_atTop (4 * a / x), eventually_ge_atTop (2 / x)] with b hb h1 h2 h3
  have x0 := hx.1
  have N : 0 < a + b := by linarith
  have g := h a b ha hb (by linarith)
  rw [div_le_iff₀ x0] at h2 h3
  have a1 : a / (a + b) + 2 * d ≤ x / 2 := by
    have : a / (a + b) ≤ x / 4 := by rw [div_le_iff₀ N]; nlinarith
    rw [hd]; linarith
  have a2 : 1 / (a + b) ≤ x / 2 := by rw [div_le_iff₀ N]; nlinarith
  have t := GammaBetaGompertzBetaWays.tail_up ha hb d0 (by linarith [hx.2] : x / 2 ≤ 1) a1
  have m := GammaBetaGompertzBetaWays.ch_mono ha hb (U := Icc (x - 1 / (a + b)) (x + 1 / (a + b))) (V := Ici (x / 2)) fun y hy => by have := hy.1; exact mem_Ici.2 (by linarith)
  simp only [Function.comp, pow_one]
  calc betaDens a b x ≤ C * (a + b) * exp (1 - d ^ 2 * (a + b)) := g.trans (mul_le_mul_of_nonneg_left (m.trans t) (by positivity))
    _ = _ := by rw [sub_eq_add_neg, exp_add]; field_simp

lemma dens_b_zero (ha : 0 < a) (hx : x ∈ Ioo (0 : ℝ) 1) : Tendsto (fun b => betaDens a b x) (𝓝[>] 0) (𝓝 0) := by
  obtain ⟨C, C0, h⟩ := GammaBetaGompertzBetaWays.dens_flat (max a 1)
  have x1 : 0 < 1 - x := by linarith [hx.2]
  have x0 := hx.1
  have k : Tendsto (fun b : ℝ => C * b * (x * (1 - x))⁻¹) (𝓝[>] 0) (𝓝 0) := by
    have := ((tendsto_nhdsWithin_of_tendsto_nhds (tendsto_id (α := ℝ) (x := 𝓝 0)) (s := Ioi 0)).const_mul C).mul_const ((x * (1 - x))⁻¹)
    simpa using this
  refine squeeze_zero' (by filter_upwards [self_mem_nhdsWithin] with b hb using (GammaBetaGompertzBetaOneAge.dens_pos ha hb hx).le) ?_ k
  filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (gt_mem_nhds one_pos)] with b hb h1
  exact (h a b ha hb (le_max_left _ _) ((le_of_lt h1).trans (le_max_right _ _)) x hx).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (min_le_right _ _) C0.le) (by positivity))

lemma dens_turn (a b x : ℝ) : betaDens a b x = betaDens b a (1 - x) := GammaBetaGompertzBetaWays.dens_flip a b x

lemma turned (hx : x ∈ Ioo (0 : ℝ) 1) : 1 - x ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [hx.2], by linarith [hx.1]⟩

lemma surv_b_top (ha : 0 < a) (hx : x ∈ Ioo (0 : ℝ) 1) : Tendsto (fun b => betaSurv a b x) atTop (𝓝 0) := by
  have k : Tendsto (fun b : ℝ => a / (a + b) / x) atTop (𝓝 0) := by
    simpa using (Tendsto.const_div_atTop (tendsto_atTop_add_const_left _ a tendsto_id) a).div_const x
  exact squeeze_zero' (by filter_upwards [eventually_gt_atTop 0] with b hb using (surv_pos ha hb hx).le) (by filter_upwards [eventually_gt_atTop 0] with b hb using outlive_le ha hb hx.1) k

lemma below_one' (ha : 0 < a) (hb : 0 < b) (hx : x ∈ Ioo (0 : ℝ) 1) : betaSurv a b x ≤ 1 := by
  have := surv_falls ha hb (Or.inl rfl) hx.1; rw [surv_one ha hb] at this; exact this.le

lemma surv_b_zero (ha : 0 < a) (hx : x ∈ Ioo (0 : ℝ) 1) : Tendsto (fun b => betaSurv a b x) (𝓝[>] 0) (𝓝 1) := by
  have k : Tendsto (fun b : ℝ => 1 - b / (a + b) / (1 - x)) (𝓝[>] 0) (𝓝 1) := by
    have c : ContinuousAt (fun b : ℝ => 1 - b / (a + b) / (1 - x)) 0 := by
      have : a + 0 ≠ 0 := by simpa using ha.ne'
      fun_prop (disch := assumption)
    have := c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa using this
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' k tendsto_const_nhds ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with b hb
    linarith [fail_le ha hb hx]
  · filter_upwards [self_mem_nhdsWithin] with b hb using below_one' ha hb hx

lemma surv_a_zero (hb : 0 < b) (hx : x ∈ Ioo (0 : ℝ) 1) : Tendsto (fun a => betaSurv a b x) (𝓝[>] 0) (𝓝 0) := by
  have k : Tendsto (fun a : ℝ => a / (a + b) / x) (𝓝[>] 0) (𝓝 0) := by
    have c : ContinuousAt (fun a : ℝ => a / (a + b) / x) 0 := by
      have : 0 + b ≠ 0 := by simpa using hb.ne'
      fun_prop (disch := assumption)
    have := c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa using this
  exact squeeze_zero' (by filter_upwards [self_mem_nhdsWithin] with a ha using (surv_pos ha hb hx).le) (by filter_upwards [self_mem_nhdsWithin] with a ha using outlive_le ha hb hx.1) k

lemma surv_a_top (hb : 0 < b) (hx : x ∈ Ioo (0 : ℝ) 1) : Tendsto (fun a => betaSurv a b x) atTop (𝓝 1) := by
  have k : Tendsto (fun a : ℝ => 1 - b / (a + b) / (1 - x)) atTop (𝓝 1) := by
    simpa using ((Tendsto.const_div_atTop (tendsto_atTop_add_const_right _ b tendsto_id) b).div_const (1 - x)).const_sub 1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' k tendsto_const_nhds ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with a ha
    linarith [fail_le ha hb hx]
  · filter_upwards [eventually_gt_atTop 0] with a ha using below_one' ha hb hx

lemma beta_a_sweep (ha : 0 < a) : Sweep (Ioo 0 1) (fun u => betaDens a (exp u)) (fun u => betaSurv a (exp u)) where
  ages := fun x hx => hx.1
  start := fun u => surv_one ha (exp_pos u)
  fall := fun u x y hx h => surv_falls ha (exp_pos u) hx h
  live := fun u x hx => surv_pos ha (exp_pos u) hx
  gone := fun u x hx h => surv_gone ha (exp_pos u) (not_lt.1 fun q => hx ⟨h, q⟩)
  dens := fun u x hx => GammaBetaGompertzBetaOneAge.dens_pos ha (exp_pos u) hx
  cont := fun x hx => (surv_cont hx).comp_continuous (f := fun u : ℝ => (a, exp u)) (by fun_prop) fun u => ⟨ha, exp_pos u⟩
  cont_dens := fun x hx => (dens_cont hx).comp_continuous (f := fun u : ℝ => (a, exp u)) (by fun_prop) fun u => ⟨ha, exp_pos u⟩
  sooner := fun x hx u v h => b_sooner ha (exp_pos u) (exp_lt_exp.2 h) hx
  top := fun x hx => (surv_b_top ha hx).comp tendsto_exp_atTop
  bot := fun x hx => (surv_b_zero ha hx).comp tendsto_exp_atBot_nhdsGT
  dens_top := fun x hx => (dens_b_top ha hx).comp tendsto_exp_atTop
  dens_bot := fun x hx => (dens_b_zero ha hx).comp tendsto_exp_atBot_nhdsGT

lemma beta_b_sweep (hb : 0 < b) : Sweep (Ioo 0 1) (fun u => betaDens (exp (-u)) b) (fun u => betaSurv (exp (-u)) b) where
  ages := fun x hx => hx.1
  start := fun u => surv_one (exp_pos _) hb
  fall := fun u x y hx h => surv_falls (exp_pos _) hb hx h
  live := fun u x hx => surv_pos (exp_pos _) hb hx
  gone := fun u x hx h => surv_gone (exp_pos _) hb (not_lt.1 fun q => hx ⟨h, q⟩)
  dens := fun u x hx => GammaBetaGompertzBetaOneAge.dens_pos (exp_pos _) hb hx
  cont := fun x hx => (surv_cont hx).comp_continuous (f := fun u : ℝ => (exp (-u), b)) (by fun_prop) fun u => ⟨exp_pos _, hb⟩
  cont_dens := fun x hx => (dens_cont hx).comp_continuous (f := fun u : ℝ => (exp (-u), b)) (by fun_prop) fun u => ⟨exp_pos _, hb⟩
  sooner := fun x hx u v h => a_later (exp_pos _) hb (exp_lt_exp.2 (neg_lt_neg h)) hx
  top := fun x hx => (surv_a_zero hb hx).comp (tendsto_exp_atBot_nhdsGT.comp tendsto_neg_atTop_atBot)
  bot := fun x hx => (surv_a_top hb hx).comp (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)
  dens_top := fun x hx => ((dens_b_zero hb (turned hx)).comp (tendsto_exp_atBot_nhdsGT.comp tendsto_neg_atTop_atBot)).congr fun u => (dens_turn _ _ _).symm
  dens_bot := fun x hx => ((dens_b_top hb (turned hx)).comp (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)).congr fun u => (dens_turn _ _ _).symm

/-- **Theorem 5** of gamma_beta_gompertz.rst for the Beta with `a` held. No row allows every age. There is a best `b` exactly when some unit is known to have failed by an age below 1, and some unit to have outlived one above 0. -/
theorem beta_first_held_iff (ha : 0 < a) (h : ∀ row ∈ rows, InUnit row) (ne : rows ≠ []) (speaks : ∀ row ∈ rows, FailedIn (Ioo 0 1) row ∨ Outlived (Ioo 0 1) row) :
    (∃ b, 0 < b ∧ ∀ b', 0 < b' → betaLogLik rows a b' ≤ betaLogLik rows a b) ↔ (∃ row ∈ rows, FailedIn (Ioo 0 1) row) ∧ ∃ row ∈ rows, Outlived (Ioo 0 1) row := by
  rw [← held_best_iff (beta_a_sweep ha) (beta_inAges h) ne speaks]
  constructor
  · rintro ⟨r, hr, best⟩; exact ⟨log r, fun u' => by rw [exp_log hr]; exact best _ (exp_pos _)⟩
  · rintro ⟨u, best⟩; exact ⟨exp u, exp_pos _, fun r' hr => by have := best (log r'); rwa [exp_log hr] at this⟩

/-- **Theorem 5** of gamma_beta_gompertz.rst for the Beta with `b` held. No row allows every age. There is a best `a` exactly when some unit is known to have failed by an age below 1, and some unit to have outlived one above 0. -/
theorem beta_second_held_iff (hb : 0 < b) (h : ∀ row ∈ rows, InUnit row) (ne : rows ≠ []) (speaks : ∀ row ∈ rows, FailedIn (Ioo 0 1) row ∨ Outlived (Ioo 0 1) row) :
    (∃ a, 0 < a ∧ ∀ a', 0 < a' → betaLogLik rows a' b ≤ betaLogLik rows a b) ↔ (∃ row ∈ rows, FailedIn (Ioo 0 1) row) ∧ ∃ row ∈ rows, Outlived (Ioo 0 1) row := by
  rw [← held_best_iff (beta_b_sweep hb) (beta_inAges h) ne speaks]
  constructor
  · rintro ⟨k, hk, best⟩; exact ⟨-log k, fun u' => by rw [neg_neg, exp_log hk]; exact best _ (exp_pos _)⟩
  · rintro ⟨u, best⟩; exact ⟨exp (-u), exp_pos _, fun k' hk => by have := best (-log k'); rwa [neg_neg, exp_log hk] at this⟩

end Surpyval.GammaBetaGompertzHeld

#print axioms Surpyval.GammaBetaGompertzHeld.beta_first_held_iff
#print axioms Surpyval.GammaBetaGompertzHeld.beta_second_held_iff
