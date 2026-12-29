import SurpyvalProofs.GammaBetaGompertzHeld
import SurpyvalProofs.GammaBetaGompertzGompertzBest
import SurpyvalProofs.GammaBetaGompertzGammaOneSided

/-!
# One parameter held: the Gompertz and the Gamma

Theorem 5 of `docs/proofs/gamma_beta_gompertz.rst` for a Gompertz with its shape or its rate held, and a Gamma with its shape or its rate held. There is a best value of the other exactly when some unit is known to have failed, and some unit to have outlived an age. (The Beta is in `GammaBetaGompertzHeldBeta.lean`.)
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzHeld

open GammaDirectLaw GammaDirectScale GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzGompertz GammaBetaGompertzExists GammaBetaGompertzGamma

variable {rows : List Row}

/-- `y^n e^{-y}` goes to 0. -/
lemma pow_falls (n : ℕ) : Tendsto (fun y : ℝ => y ^ n * exp (-y)) atTop (𝓝 0) := tendsto_pow_mul_exp_neg_atTop_nhds_zero n

/-! ## The Gompertz with its shape held -/

lemma gomp_dens_top (b : ℝ) {x : ℝ} (hx : 0 < x) : Tendsto (fun u => gompDens b (exp u) x) atTop (𝓝 0) := by
  have W := unit_pos b hx
  have T : Tendsto (fun u => exp u * unitHaz b x) atTop atTop := tendsto_exp_atTop.atTop_mul_const W
  have k := ((pow_falls 1).comp T).const_mul (exp (b * x) / unitHaz b x)
  rw [mul_zero] at k
  refine k.congr fun u => ?_
  simp only [Function.comp, pow_one]
  unfold gompDens; rw [haz_scale b (exp u)]
  generalize exp (-(exp u * unitHaz b x)) = z
  have := W.ne'
  field_simp

lemma gomp_dens_bot (b x : ℝ) : Tendsto (fun u => gompDens b (exp u) x) atBot (𝓝 0) := by
  have a : Tendsto (fun u => exp u * exp (b * x)) atBot (𝓝 0) := by simpa using tendsto_exp_atBot.mul_const (exp (b * x))
  have c : Tendsto (fun u => exp (-(exp u * unitHaz b x))) atBot (𝓝 1) := by simpa using (tendsto_exp_atBot.mul_const (unitHaz b x)).neg.rexp
  have k := a.mul c
  rw [zero_mul] at k
  exact k.congr fun u => by unfold gompDens; rw [haz_scale b (exp u)]

lemma surv_scale (b r x : ℝ) : gompSurv b r x = exp (-(r * unitHaz b x)) := by unfold gompSurv; rw [haz_scale]

lemma gomp_sooner (b : ℝ) {x : ℝ} (hx : 0 < x) : StrictAnti fun u => gompSurv b (exp u) x := fun u v h => by
  simp only [surv_scale]
  exact exp_lt_exp.2 (neg_lt_neg (mul_lt_mul_of_pos_right (exp_lt_exp.2 h) (unit_pos b hx)))

lemma gomp_top (b : ℝ) {x : ℝ} (hx : 0 < x) : Tendsto (fun u => gompSurv b (exp u) x) atTop (𝓝 0) := by
  simp only [surv_scale]
  exact tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (tendsto_exp_atTop.atTop_mul_const (unit_pos b hx)))

lemma gomp_bot (b x : ℝ) : Tendsto (fun u => gompSurv b (exp u) x) atBot (𝓝 1) := by
  simp only [surv_scale]
  simpa using (tendsto_exp_atBot.mul_const (unitHaz b x)).neg.rexp

lemma gomp_cont (b x : ℝ) : Continuous (fun u => gompSurv b (exp u) x) ∧ Continuous fun u => gompDens b (exp u) x := by
  have c : Continuous fun u : ℝ => (b, u) := by fun_prop
  have h1 := (surv_continuous x).comp c
  have h2 := (dens_continuous x).comp c
  simp only [Function.comp_def] at h1 h2
  exact ⟨h1, h2⟩

lemma gomp_dens_pos (b x : ℝ) {r : ℝ} (hr : 0 < r) : 0 < gompDens b r x := by unfold gompDens; positivity

lemma gomp_fall (b : ℝ) {r x y : ℝ} (hr : 0 < r) (h : x < y) : gompSurv b r y < gompSurv b r x := exp_lt_exp.2 (neg_lt_neg (haz_mono hr h))

lemma gompertz_shape_sweep (b : ℝ) : Sweep (Ioi 0) (fun u => gompDens b (exp u)) (fun u => gompSurv b (exp u)) where
  ages := fun x hx => hx
  start := fun u => surv_start b _
  fall := fun u x y _ h => gomp_fall b (exp_pos u) h
  live := fun u x _ => exp_pos _
  gone := fun u x hx h => absurd h hx
  dens := fun u x _ => gomp_dens_pos b x (exp_pos u)
  cont := fun x _ => (gomp_cont b x).1
  cont_dens := fun x _ => (gomp_cont b x).2
  sooner := fun x hx => gomp_sooner b hx
  top := fun x hx => gomp_top b hx
  bot := fun x _ => gomp_bot b x
  dens_top := fun x hx => gomp_dens_top b hx
  dens_bot := fun x _ => gomp_dens_bot b x

/-- **Theorem 5** of gamma_beta_gompertz.rst for the Gompertz with its shape held at `b`, any number. No row allows every age. There is a best rate exactly when some unit is known to have failed, and some unit to have outlived an age. -/
theorem gompertz_shape_held_iff (b : ℝ) (h : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) (speaks : ∀ row ∈ rows, FailedIn (Ioi 0) row ∨ Outlived (Ioi 0) row) :
    (∃ r, 0 < r ∧ ∀ r', 0 < r' → lawLogLik (gompDens b r') (gompSurv b r') rows ≤ lawLogLik (gompDens b r) (gompSurv b r) rows) ↔ (∃ row ∈ rows, FailedIn (Ioi 0) row) ∧ ∃ row ∈ rows, Outlived (Ioi 0) row := by
  rw [← held_best_iff (gompertz_shape_sweep b) (inAges_all h) ne speaks]
  constructor
  · rintro ⟨r, hr, best⟩; exact ⟨log r, fun u' => by rw [exp_log hr]; exact best _ (exp_pos _)⟩
  · rintro ⟨u, best⟩; exact ⟨exp u, exp_pos _, fun r' hr => by have := best (log r'); rwa [exp_log hr] at this⟩

/-! ## The Gompertz with its rate held -/

lemma unit_mono {x : ℝ} (hx : 0 < x) : StrictMono fun s => unitHaz s x := fun s s' h => by
  have form : ∀ s : ℝ, unitHaz s x = ∫ t in Ioo 0 x, exp (s * t) := fun s => by
    have := gompHaz_integral s 1 hx.le
    rw [haz_zero, sub_zero, one_mul] at this; exact this
  have i : ∀ s : ℝ, IntegrableOn (fun t => exp (s * t)) (Ioo 0 x) := fun s => (by fun_prop : Continuous fun t : ℝ => exp (s * t)).integrableOn_Icc.mono_set Ioo_subset_Icc_self
  have p := piece_pos (h := fun t => exp (s' * t) - exp (s * t)) measurableSet_Ioo ((i s').sub (i s)) hx Subset.rfl fun t ht => sub_pos.2 (exp_lt_exp.2 (mul_lt_mul_of_pos_right h ht.1))
  rw [integral_sub (i s') (i s), ← form, ← form] at p
  exact sub_pos.1 p

lemma unit_grows {x : ℝ} (hx : 0 < x) {s : ℝ} (hs : 0 < s) : s * (x ^ 2 / 2) ≤ unitHaz s x := by
  have e := unit_eq s x
  have q := quadratic_le_exp_of_nonneg (mul_nonneg hs.le hx.le)
  have : s * (s * (x ^ 2 / 2)) ≤ s * unitHaz s x := by nlinarith [mul_pos hs hx]
  exact le_of_mul_le_mul_left this hs

lemma unit_top {x : ℝ} (hx : 0 < x) : Tendsto (fun s => unitHaz s x) atTop atTop :=
  tendsto_atTop_mono' _ (by filter_upwards [eventually_gt_atTop 0] with s hs using unit_grows hx hs) (tendsto_id.atTop_mul_const (by positivity : 0 < x ^ 2 / 2))

lemma unit_bot {x : ℝ} (hx : 0 < x) : Tendsto (fun s => unitHaz s x) atBot (𝓝 0) := by
  refine squeeze_zero' (Eventually.of_forall fun s => (unit_pos s hx).le) ?_ (tendsto_inv_atTop_zero.comp tendsto_neg_atBot_atTop)
  filter_upwards [eventually_lt_atBot 0] with s hs
  have e := unit_eq s x
  have := exp_pos (s * x)
  simp only [Function.comp]
  rw [← one_div, le_div_iff₀ (by linarith)]; linarith

lemma gompertz_rate_sweep {r : ℝ} (hr : 0 < r) : Sweep (Ioi 0) (fun u => gompDens u r) (fun u => gompSurv u r) where
  ages := fun x hx => hx
  start := fun u => surv_start u r
  fall := fun u x y _ h => exp_lt_exp.2 (neg_lt_neg (haz_mono hr h))
  live := fun u x _ => exp_pos _
  gone := fun u x hx h => absurd h hx
  dens := fun u x _ => by unfold gompDens; positivity
  cont := fun x _ => by
    have := (surv_continuous x).comp (by fun_prop : Continuous fun u : ℝ => (u, log r))
    simpa only [Function.comp_def, exp_log hr] using this
  cont_dens := fun x _ => by
    have := (dens_continuous x).comp (by fun_prop : Continuous fun u : ℝ => (u, log r))
    simpa only [Function.comp_def, exp_log hr] using this
  sooner := fun x hx u v h => by
    refine exp_lt_exp.2 (neg_lt_neg ?_)
    rw [haz_scale, haz_scale v]; exact mul_lt_mul_of_pos_left (unit_mono hx h) hr
  top := fun x hx => by
    refine tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp ?_)
    simp only [haz_scale _ r]; exact (unit_top hx).const_mul_atTop hr
  bot := fun x hx => by
    have : Tendsto (fun u => exp (-(r * unitHaz u x))) atBot (𝓝 1) := by simpa using ((unit_bot hx).const_mul r).neg.rexp
    exact this.congr fun u => by unfold gompSurv; rw [haz_scale]
  dens_top := fun x hx => by
    have hx : 0 < x := hx
    have T := (unit_top hx).const_mul_atTop hr
    have k0 := (pow_falls 0).comp T
    have k2 := (pow_falls 2).comp T
    have k := (k0.const_mul r).add (k2.const_mul (2 / (x ^ 2 * r)))
    rw [mul_zero, mul_zero, add_zero] at k
    refine squeeze_zero' (Eventually.of_forall fun u => by unfold gompDens; positivity) ?_ k
    filter_upwards [eventually_gt_atTop 0] with u hu
    have e := unit_eq u x
    have g := unit_grows hx hu
    have W := unit_pos u hx
    simp only [Function.comp, pow_zero, one_mul]
    unfold gompDens; rw [haz_scale u r]
    have a : u * unitHaz u x ≤ 2 / x ^ 2 * unitHaz u x ^ 2 := by
      have : u ≤ 2 / x ^ 2 * unitHaz u x := by rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]; linarith
      calc u * unitHaz u x ≤ (2 / x ^ 2 * unitHaz u x) * unitHaz u x := mul_le_mul_of_nonneg_right this W.le
        _ = _ := by ring
    have b : r * exp (u * x) ≤ r + 2 / (x ^ 2 * r) * (r * unitHaz u x) ^ 2 := by
      have : 2 / (x ^ 2 * r) * (r * unitHaz u x) ^ 2 = r * (2 / x ^ 2 * unitHaz u x ^ 2) := by field_simp
      rw [this]; nlinarith
    calc _ ≤ (r + 2 / (x ^ 2 * r) * (r * unitHaz u x) ^ 2) * exp (-(r * unitHaz u x)) := mul_le_mul_of_nonneg_right b (exp_pos _).le
      _ = _ := by ring
  dens_bot := fun x hx => by
    have hx : 0 < x := hx
    have k : Tendsto (fun u : ℝ => r * exp (u * x)) atBot (𝓝 0) := by simpa using (tendsto_exp_atBot.comp (tendsto_id.atBot_mul_const hx)).const_mul r
    refine squeeze_zero (fun u => by unfold gompDens; positivity) (fun u => ?_) k
    unfold gompDens
    exact mul_le_of_le_one_right (by positivity) (exp_le_one_iff.2 (by linarith [haz_pos (s := u) hr hx]))

/-- **Theorem 5** of gamma_beta_gompertz.rst for the Gompertz with its rate held. No row allows every age. There is a best shape, any number, exactly when some unit is known to have failed, and some unit to have outlived an age. -/
theorem gompertz_rate_held_iff {r : ℝ} (hr : 0 < r) (h : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) (speaks : ∀ row ∈ rows, FailedIn (Ioi 0) row ∨ Outlived (Ioi 0) row) :
    (∃ b, ∀ b', lawLogLik (gompDens b' r) (gompSurv b' r) rows ≤ lawLogLik (gompDens b r) (gompSurv b r) rows) ↔ (∃ row ∈ rows, FailedIn (Ioi 0) row) ∧ ∃ row ∈ rows, Outlived (Ioi 0) row :=
  held_best_iff (gompertz_rate_sweep hr) (inAges_all h) ne speaks

/-! ## The Gamma -/

lemma gamma_surv_cont {x : ℝ} (hx : 0 < x) : Continuous fun p : ℝ × ℝ => gammaSurv (exp p.1) (exp p.2) x := by
  have c : Continuous fun p : ℝ × ℝ => logSeen ⟨.running x, 0, ⊤, 1⟩ p.1 p.2 := continuous_logSeen ⟨⟨one_pos, le_rfl, hx.le, WithTop.coe_lt_top x⟩, ⟨rfl, rfl⟩, fun y e => by cases e; exact hx⟩
  have c' := (c.comp (by fun_prop : Continuous fun p : ℝ × ℝ => (p.1, p.1 - p.2))).rexp
  refine c'.congr fun p => ?_
  simp only [Function.comp]
  unfold logSeen
  change exp (log (gammaSurv (exp p.1) (exp (p.1 - (p.1 - p.2))) x)) = _
  rw [exp_log (gammaSurv_pos (exp_pos _) (exp_pos _) hx.le), sub_sub_cancel]

lemma gamma_dens_cont {x : ℝ} (hx : 0 < x) : Continuous fun p : ℝ × ℝ => gammaDens (exp p.1) (exp p.2) x := by
  have c : Continuous fun p : ℝ × ℝ => logSeen ⟨.failedAt x, 0, ⊤, 1⟩ p.1 p.2 := continuous_logSeen ⟨⟨one_pos, le_rfl, hx, le_top⟩, ⟨rfl, rfl⟩, fun y e => by cases e⟩
  have c' := (c.comp (by fun_prop : Continuous fun p : ℝ × ℝ => (p.1, p.1 - p.2))).rexp
  refine c'.congr fun p => ?_
  simp only [Function.comp]
  unfold logSeen
  change exp (log (gammaDens (exp p.1) (exp (p.1 - (p.1 - p.2))) x)) = _
  rw [exp_log (gammaDens_pos (exp_pos _) (exp_pos _) hx), sub_sub_cancel]

lemma gamma_shape_sweep {k : ℝ} (hk : 0 < k) : Sweep (Ioi 0) (fun u => gammaDens k (exp u)) (fun u => gammaSurv k (exp u)) where
  ages := fun x hx => hx
  start := fun u => gammaSurv_zero hk (exp_pos u)
  fall := fun u x y hx h => GammaBetaGompertzGammaOneSided.surv_falls hk (exp_pos u) (hx.elim (fun e => e.ge) fun h => le_of_lt h) h
  live := fun u x hx => gammaSurv_pos hk (exp_pos u) (le_of_lt hx)
  gone := fun u x hx h => absurd h hx
  dens := fun u x hx => gammaDens_pos hk (exp_pos u) hx
  cont := fun x hx => by
    have := (gamma_surv_cont hx).comp (by fun_prop : Continuous fun u : ℝ => (log k, u))
    simpa only [Function.comp_def, exp_log hk] using this
  cont_dens := fun x hx => by
    have := (gamma_dens_cont hx).comp (by fun_prop : Continuous fun u : ℝ => (log k, u))
    simpa only [Function.comp_def, exp_log hk] using this
  sooner := fun x hx u v h => rate_lt hk (exp_pos u) (exp_lt_exp.2 h) hx
  top := fun x hx => (rate_at_infinity hk hx).comp tendsto_exp_atTop
  bot := fun x hx => (rate_at_zero hk hx).comp tendsto_exp_atBot_nhdsGT
  dens_top := fun x hx => by
    have hx : 0 < x := hx
    have k' := ((tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero k x hx).comp tendsto_exp_atTop).const_mul (x ^ (k - 1) / Gamma k)
    rw [mul_zero] at k'
    refine k'.congr fun u => ?_
    simp only [Function.comp]; unfold gammaDens; rw [neg_mul, mul_comm x]; ring
  dens_bot := fun x hx => by
    have hx : 0 < x := hx
    have a : Tendsto (fun u : ℝ => exp u ^ k) atBot (𝓝 0) := by
      have : Tendsto (fun u : ℝ => exp (u * k)) atBot (𝓝 0) := tendsto_exp_atBot.comp (tendsto_id.atBot_mul_const hk)
      exact this.congr fun u => by rw [exp_mul]
    have b := (((a.mul_const (x ^ (k - 1))).mul (tendsto_exp_atBot.mul_const x).neg.rexp).div_const (Gamma k))
    simpa [gammaDens] using b

/-- **Theorem 5** of gamma_beta_gompertz.rst for the Gamma with its shape held. No row allows every age. There is a best rate exactly when some unit is known to have failed, and some unit to have outlived an age. -/
theorem gamma_shape_held_iff {k : ℝ} (hk : 0 < k) (h : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) (speaks : ∀ row ∈ rows, FailedIn (Ioi 0) row ∨ Outlived (Ioi 0) row) :
    (∃ r, 0 < r ∧ ∀ r', 0 < r' → gammaLogLik rows k r' ≤ gammaLogLik rows k r) ↔ (∃ row ∈ rows, FailedIn (Ioi 0) row) ∧ ∃ row ∈ rows, Outlived (Ioi 0) row := by
  rw [← held_best_iff (gamma_shape_sweep hk) (inAges_all h) ne speaks]
  constructor
  · rintro ⟨r, hr, best⟩; exact ⟨log r, fun u' => by rw [exp_log hr]; exact best _ (exp_pos _)⟩
  · rintro ⟨u, best⟩; exact ⟨exp u, exp_pos _, fun r' hr => by have := best (log r'); rwa [exp_log hr] at this⟩

/-- With the same rate a higher shape fails later. -/
lemma shape_gt {k k' r t : ℝ} (hk : 0 < k) (h : k < k') (hr : 0 < r) (ht : 0 < t) : gammaSurv k r t < gammaSurv k' r t := by
  have hk' := hk.trans h
  have G := Gamma_pos_of_pos hk
  have G' := Gamma_pos_of_pos hk'
  refine later (s := Ioi 0) (ρ := fun x => (r ^ (k' - k) * Gamma k / Gamma k') * x ^ (k' - k)) isOpen_Ioi ht ht.le (gamma_isLaw hk hr) (gamma_isLaw hk' hr) (fun x hx => gammaDens_pos hk hr hx) (fun x hx => ?_) fun x hx y _ hxy => ?_
  · have hx : 0 < x := hx
    unfold gammaDens
    rw [rpow_sub_one hx.ne' k, rpow_sub_one hx.ne' k', rpow_sub hr k' k, rpow_sub hx k' k]
    have := rpow_pos_of_pos hr k
    have := rpow_pos_of_pos hx k
    field_simp
  · exact mul_lt_mul_of_pos_left (rpow_lt_rpow (le_of_lt hx) hxy (by linarith)) (by positivity)

lemma far_shape {r x : ℝ} (hr : 0 < r) (hx : 0 < x) : ∀ᶠ k : ℝ in atTop, 0 < k ∧ log (x * r / k) ≤ -3 ∧ 1 ≤ k := by
  filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop (x * r / exp (-3))] with k h1 h2
  have hk : 0 < k := by linarith
  refine ⟨hk, ?_, h1⟩
  rw [log_le_iff_le_exp (by positivity), div_le_iff₀ hk]
  rw [div_le_iff₀ (exp_pos _)] at h2; linarith

lemma gamma_shape_top {r x : ℝ} (hr : 0 < r) (hx : 0 < x) : Tendsto (fun k => gammaSurv k r x) atTop (𝓝 1) := by
  have a : Tendsto (fun k : ℝ => 1 - exp (-k)) atTop (𝓝 1) := by simpa using tendsto_exp_neg_atTop_nhds_zero.const_sub 1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' a tendsto_const_nhds ?_ ?_
  · filter_upwards [far_shape hr hx] with k hk
    obtain ⟨h0, h3, -⟩ := hk
    have q := lower_le (q := log (x * r / k)) h0
    rw [← surv_above h0 hr hx, min_eq_left (by linarith)] at q
    have p := phi_ge_abs (log (x * r / k))
    rw [abs_of_nonpos (by linarith)] at p
    have : exp (-(k * phi (log (x * r / k)))) ≤ exp (-k) := exp_le_exp.2 (by nlinarith)
    linarith
  · filter_upwards [eventually_gt_atTop 0] with k hk
    exact (surv_lt_one hk hr hx).le

lemma dens_core {k r x : ℝ} (hk : 0 < k) (hr : 0 < r) (hx : 0 < x) : gammaDens k r x = core k (log (x * r / k)) / bigN k / x := by
  rw [← gammaDens_scaled hk hr hx]; field_simp

lemma gamma_dens_shape_top {r x : ℝ} (hr : 0 < r) (hx : 0 < x) : Tendsto (fun k => gammaDens k r x) atTop (𝓝 0) := by
  have a := (pow_falls 1).div_const x
  rw [zero_div] at a
  refine squeeze_zero' (by filter_upwards [eventually_gt_atTop 0] with k hk using (gammaDens_pos hk hr hx).le) ?_ a
  filter_upwards [far_shape hr hx] with k hk
  obtain ⟨h0, h3, h1⟩ := hk
  rw [dens_core h0 hr hx, pow_one]
  refine div_le_div_of_nonneg_right ?_ hx.le
  have p := phi_ge_abs (log (x * r / k))
  rw [abs_of_nonpos (by linarith)] at p
  have hN := bigN_pos h0
  have n := logN_large h1
  have n1 : (bigN k)⁻¹ ≤ k := by
    rw [inv_le_comm₀ hN h0, ← exp_log (inv_pos.2 h0), log_inv]
    exact (le_log_iff_exp_le hN).1 (by linarith)
  have c : core k (log (x * r / k)) ≤ exp (-k) := exp_le_exp.2 (by nlinarith)
  rw [div_eq_mul_inv, mul_comm]
  exact mul_le_mul n1 c (core_pos _ _).le h0.le

lemma gamma_dens_shape_zero {r x : ℝ} (hr : 0 < r) (hx : 0 < x) : Tendsto (fun k => gammaDens k r x) (𝓝[>] 0) (𝓝 0) := by
  have l : Tendsto (fun k : ℝ => exp (log k / 2 - 1) / x) (𝓝[>] 0) (𝓝 0) := by
    have := (tendsto_exp_atBot.comp (tendsto_atBot_add_const_right _ (-1) (tendsto_log_nhdsGT_zero.atBot_div_const (by norm_num : (0 : ℝ) < 2)))).div_const x
    rw [zero_div] at this; exact this
  refine squeeze_zero' (by filter_upwards [self_mem_nhdsWithin] with k hk using (gammaDens_pos hk hr hx).le) ?_ l
  filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (gt_mem_nhds one_pos)] with k hk h1
  have hk : 0 < k := hk
  have hN := bigN_pos hk
  have n := logN_small hk (le_of_lt h1)
  rw [dens_core hk hr hx]
  refine div_le_div_of_nonneg_right ((div_le_div_of_nonneg_right (core_le_one hk _) hN.le).trans ?_) hx.le
  rw [one_div, inv_le_comm₀ hN (exp_pos _), ← exp_neg]
  exact (le_log_iff_exp_le hN).1 (by linarith)

lemma gamma_rate_sweep {r : ℝ} (hr : 0 < r) : Sweep (Ioi 0) (fun u => gammaDens (exp (-u)) r) (fun u => gammaSurv (exp (-u)) r) where
  ages := fun x hx => hx
  start := fun u => gammaSurv_zero (exp_pos _) hr
  fall := fun u x y hx h => GammaBetaGompertzGammaOneSided.surv_falls (exp_pos _) hr (hx.elim (fun e => e.ge) fun h => le_of_lt h) h
  live := fun u x hx => gammaSurv_pos (exp_pos _) hr (le_of_lt hx)
  gone := fun u x hx h => absurd h hx
  dens := fun u x hx => gammaDens_pos (exp_pos _) hr hx
  cont := fun x hx => by
    have := (gamma_surv_cont hx).comp (by fun_prop : Continuous fun u : ℝ => (-u, log r))
    simpa only [Function.comp_def, exp_log hr] using this
  cont_dens := fun x hx => by
    have := (gamma_dens_cont hx).comp (by fun_prop : Continuous fun u : ℝ => (-u, log r))
    simpa only [Function.comp_def, exp_log hr] using this
  sooner := fun x hx u v h => shape_gt (exp_pos _) (exp_lt_exp.2 (neg_lt_neg h)) hr hx
  top := fun x hx => by
    have hx : 0 < x := hx
    have a : Tendsto (fun u : ℝ => exp (-u) / r / x) atTop (𝓝 0) := by simpa using (tendsto_exp_neg_atTop_nhds_zero.div_const r).div_const x
    exact squeeze_zero (fun u => (gammaSurv_pos (exp_pos _) hr hx.le).le) (fun u => GammaBetaGompertzGammaOneSided.outlive_le (exp_pos _) hr hx) a
  bot := fun x hx => (gamma_shape_top hr hx).comp (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)
  dens_top := fun x hx => (gamma_dens_shape_zero hr hx).comp (tendsto_exp_atBot_nhdsGT.comp tendsto_neg_atTop_atBot)
  dens_bot := fun x hx => (gamma_dens_shape_top hr hx).comp (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)

/-- **Theorem 5** of gamma_beta_gompertz.rst for the Gamma with its rate held. No row allows every age. There is a best shape exactly when some unit is known to have failed, and some unit to have outlived an age. -/
theorem gamma_rate_held_iff {r : ℝ} (hr : 0 < r) (h : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) (speaks : ∀ row ∈ rows, FailedIn (Ioi 0) row ∨ Outlived (Ioi 0) row) :
    (∃ k, 0 < k ∧ ∀ k', 0 < k' → gammaLogLik rows k' r ≤ gammaLogLik rows k r) ↔ (∃ row ∈ rows, FailedIn (Ioi 0) row) ∧ ∃ row ∈ rows, Outlived (Ioi 0) row := by
  rw [← held_best_iff (gamma_rate_sweep hr) (inAges_all h) ne speaks]
  constructor
  · rintro ⟨k, hk, best⟩; exact ⟨-log k, fun u' => by rw [neg_neg, exp_log hk]; exact best _ (exp_pos _)⟩
  · rintro ⟨u, best⟩; exact ⟨exp (-u), exp_pos _, fun k' hk => by have := best (-log k'); rwa [neg_neg, exp_log hk] at this⟩

end Surpyval.GammaBetaGompertzHeld

#print axioms Surpyval.GammaBetaGompertzHeld.gompertz_shape_held_iff
#print axioms Surpyval.GammaBetaGompertzHeld.gompertz_rate_held_iff
#print axioms Surpyval.GammaBetaGompertzHeld.gamma_shape_held_iff
#print axioms Surpyval.GammaBetaGompertzHeld.gamma_rate_held_iff
