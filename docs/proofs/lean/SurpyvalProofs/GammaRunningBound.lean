import SurpyvalProofs.GammaRunningRest

/-!
# Shapes from 2 on: the part without the direction is large enough

Part 2 of the proof of Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`, its bounds. `R_enough`: for `0 ≤ a ≤ 1/2`, `Rz` is at least `m r² / (2 m - 1)` times the density, `m = E[X - q]` and `r = rv` of `GammaRunningRest`. Above `q = k` its slope is below `-1 / (18 k)` times the density; below, it is above what
`d_low` and `d_near` can carry.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaRunningBound

open GammaDirectDigamma GammaRunningCurve GammaRunningSmall GammaRunningSeries GammaDirectRunning GammaRunningRest

variable (κ a : ℝ)

/-! ## The slope -/

lemma inv_facts (hk : 2 ≤ exp κ) : 0 < 1 / exp κ ∧ 1 / exp κ ≤ 1 / 2 ∧ 1 / exp κ ^ 3 ≤ 1 / 4 * (1 / exp κ) := by
  have k0 := exp_pos κ
  have h : 1 / exp κ ≤ 1 / 2 := one_div_le_one_div_of_le (by norm_num) hk
  have p : 0 < 1 / exp κ := by positivity
  refine ⟨p, h, ?_⟩
  have : 1 / exp κ ^ 3 = (1 / exp κ) ^ 2 * (1 / exp κ) := by field_simp
  rw [this]; refine mul_le_mul_of_nonneg_right ?_ p.le
  calc (1 / exp κ) ^ 2 ≤ (1 / 2) ^ 2 := pow_le_pow_left₀ p.le h 2
    _ = _ := by norm_num

/-- The numbers of the slope: `k² ψ' - k` and `β` beside 1/2. -/
lemma parts (hk : 2 ≤ exp κ) : (19 / 120 * (1 / exp κ) ≤ spread (exp κ) - 1 / 2 ∧ spread (exp κ) - 1 / 2 ≤ 1 / 6 * (1 / exp κ)) ∧ (39 / 480 * (1 / exp κ) ≤ beta (exp κ) - 1 / 2 ∧ beta (exp κ) - 1 / 2 ≤ 1 / 12 * (1 / exp κ)) := by
  have k0 := exp_pos κ
  obtain ⟨-, -, c⟩ := inv_facts κ hk
  have s1 := spread_low k0; have s2 := spread_le_half_add k0; have b1 := beta_low k0; have b2 := beta_le_half_add k0
  have e1 : 1 / (6 * exp κ) = 1 / 6 * (1 / exp κ) := by field_simp
  have e2 : 1 / (12 * exp κ) = 1 / 12 * (1 / exp κ) := by field_simp
  have e3 : 1 / (30 * exp κ ^ 3) = 1 / 30 * (1 / exp κ ^ 3) := by field_simp
  have e4 : 1 / (120 * exp κ ^ 3) = 1 / 120 * (1 / exp κ ^ 3) := by field_simp
  rw [e1] at s1 s2; rw [e2] at b1 b2; rw [e3] at s1; rw [e4] at b1
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith

/-- From `q = k` on. -/
lemma J_right (hk : 2 ≤ exp κ) (a0 : 0 ≤ a) (a1 : a ≤ 1 / 2) {z : ℝ} (hz : κ ≤ z) : rv κ z ≤ 1 / 6 * (1 / exp κ) ∧ Jz κ a z ≤ -(1 / 18 * (1 / exp κ)) := by
  have hy : 0 ≤ z - κ := by linarith
  have k0 := exp_pos κ
  obtain ⟨p, -, -⟩ := inv_facts κ hk
  obtain ⟨r0, r1⟩ := rv_bounds κ z
  obtain ⟨g0, g1, -⟩ := G2_bounds (z - κ)
  have r2 : rv κ z ≤ 1 / 6 * (1 / exp κ) := by
    rw [mul_one_div, le_div_iff₀ k0]
    exact (mul_le_mul_of_nonneg_left (exp_le_exp.2 hz) r0).trans (r1.trans g1)
  refine ⟨r2, ?_⟩
  obtain ⟨⟨s, -⟩, -, b⟩ := parts κ hk
  unfold Jz
  have t1 : (G (z - κ) - 1) * G2 (z - κ) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith [G_right hy]) g0
  have t2 : 0 ≤ (1 - a) * (1 / 2 + G1 (z - κ)) := mul_nonneg (by linarith) (by linarith [G1_right hy])
  have t3 : a * (beta (exp κ) - 1 / 2) ≤ 1 / 2 * (1 / 12 * (1 / exp κ)) := by
    have b0 := (beta_bounds k0).1
    exact mul_le_mul a1 b (by linarith) (by norm_num)
  have t4 : G2 (z - κ) * rv κ z ≤ 1 / 6 * (1 / 6 * (1 / exp κ)) := mul_le_mul g1 r2 r0 (by norm_num)
  have t5 : 0 ≤ exp z * rv κ z ^ 2 := by positivity
  linarith

/-- Up to `q = k`, for `a = 1/2` and for `a = 0`. -/
lemma J_left (hk : 2 ≤ exp κ) {z : ℝ} (hz : z ≤ κ) : (1 - exp (z - κ)) * (1 / 4 - exp (z - κ) / 12) - 121 / 960 * (1 / exp κ) ≤ Jz κ (1 / 2) z ∧ (1 - exp (z - κ)) * (1 / 4) - 1 / 6 * (1 / exp κ) ≤ Jz κ 0 z := by
  have hy : z - κ ≤ 0 := by linarith
  obtain ⟨r0, r1⟩ := rv_bounds κ z
  obtain ⟨g0, g1, -⟩ := G2_bounds (z - κ)
  obtain ⟨l1, l2⟩ := lead_left hy
  obtain ⟨⟨-, s⟩, b, -⟩ := parts κ hk
  have t : 0 ≤ 2 * G2 (z - κ) * rv κ z - exp z * rv κ z ^ 2 := by
    have : exp z * rv κ z ^ 2 = rv κ z * exp z * rv κ z := by ring
    rw [this]
    have := mul_le_mul_of_nonneg_right r1 r0
    have := mul_nonneg g0 r0
    linarith
  unfold Jz
  constructor <;> linarith

/-! ## Above `q = k` -/

lemma R_top_low (hk : 2 ≤ exp κ) (a0 : 0 ≤ a) (a1 : a ≤ 1 / 2) {z : ℝ} (hz : κ ≤ z) : -(exp κ ^ 2 * L2z κ z + a * exp κ * (Lz κ z - psi (exp κ) * Fz κ z) + (4 + 4 * exp κ) * dn κ z) ≤ Rz κ a z := by
  have hy : 0 ≤ z - κ := by linarith
  have k0 := exp_pos κ
  have hF := F_pos κ z; have hM := M_pos κ z; have hd := dn_pos κ z
  have dp : 0 ≤ dpsi κ := by
    have := (spread_bounds k0).1
    have e : spread (exp κ) = exp κ ^ 2 * dpsi κ - exp κ := rfl
    rw [e] at this
    by_contra h
    have := mul_neg_of_pos_of_neg (by positivity : 0 < exp κ ^ 2) (not_le.1 h)
    linarith
  obtain ⟨r2, -⟩ := J_right κ a hk a0 a1 hz
  obtain ⟨r0, -⟩ := rv_bounds κ z
  have i := (inv_facts κ hk).2.1
  have g := G_right hy; have g' := G_pos (z - κ); have h1 := G1_neg (z - κ); have h2 := G1_low (z - κ)
  have sq : (Mz κ z * G (z - κ) + Vv κ z) ^ 2 / (Fz κ z * Mz κ z) ≤ 4 * exp κ := by
    have e : (Mz κ z * G (z - κ) + Vv κ z) ^ 2 / (Fz κ z * Mz κ z) = Mz κ z / Fz κ z * (G (z - κ) + rv κ z) ^ 2 := by unfold rv; field_simp
    have m : Mz κ z / Fz κ z ≤ exp κ := by rw [div_le_iff₀ hF]; exact M_le κ (by linarith) z
    have s : (G (z - κ) + rv κ z) ^ 2 ≤ 2 ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
    rw [e]
    calc _ ≤ exp κ * 2 ^ 2 := mul_le_mul m s (sq_nonneg _) k0.le
      _ = _ := by ring
  have br : G (z - κ) + G1 (z - κ) + G (z - κ) * G1 (z - κ) - a * G (z - κ) + (Mz κ z * G (z - κ) + Vv κ z) ^ 2 / (Fz κ z * Mz κ z) ≤ 4 + 4 * exp κ := by
    have := mul_nonpos_of_nonneg_of_nonpos g'.le h1
    have := mul_nonneg a0 g'.le
    linarith
  have t1 := mul_le_mul_of_nonneg_left br hd.le
  have t2 : 0 ≤ exp κ ^ 2 * (dpsi κ * Fz κ z + Lz κ z ^ 2 / Fz κ z) := by positivity
  unfold Rz; linarith

lemma R_right (hk : 2 ≤ exp κ) (a0 : 0 ≤ a) (a1 : a ≤ 1 / 2) {z : ℝ} (hz : κ ≤ z) : 1 / 18 * (1 / exp κ) * Fz κ z ≤ Rz κ a z := by
  set c := 1 / 18 * (1 / exp κ) with hc
  have d : ∀ x, HasDerivAt (fun z => Rz κ a z - c * Fz κ z) (dn κ x * (Jz κ a x + c)) x := fun x => ((R_slope κ a x).sub ((F_slope κ x).const_mul c)).congr_deriv (by ring)
  have anti : AntitoneOn (fun z => Rz κ a z - c * Fz κ z) (Ici κ) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici κ) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [interior_Ici] at hx
    rw [(d x).deriv]
    exact mul_nonpos_of_nonneg_of_nonpos (dn_pos κ x).le (by linarith [(J_right κ a hk a0 a1 (mem_Ioi.1 hx).le).2])
  have lim : Tendsto (fun z => -(exp κ ^ 2 * L2z κ z + a * exp κ * (Lz κ z - psi (exp κ) * Fz κ z) + (4 + 4 * exp κ) * dn κ z) - c * Fz κ z) atTop (𝓝 0) := by
    have l2 := (tail_top ((small_time κ).mul_int (small_time κ))).const_mul (exp κ ^ 2)
    have l1 := ((tail_top (small_time κ).int).sub ((F_top κ).const_mul (psi (exp κ)))).const_mul (a * exp κ)
    have := (((l2.add l1).add ((dn_top κ).const_mul (4 + 4 * exp κ))).neg).sub ((F_top κ).const_mul c)
    simp only [mul_zero, sub_zero, add_zero, neg_zero] at this; exact this
  have : 0 ≤ Rz κ a z - c * Fz κ z := by
    refine le_of_tendsto lim ((eventually_ge_atTop z).mono fun x hx => ?_)
    have h1 := anti (mem_Ici.2 hz) (mem_Ici.2 (hz.trans hx)) hx
    have h2 := R_top_low κ a hk a0 a1 (hz.trans hx)
    simp only at h1; linarith
  linarith

/-! ## Below `q = k` -/

/-- The chance up to `q`. -/
noncomputable def Pz (z : ℝ) : ℝ := 1 - Fz κ z

lemma P_slope (z : ℝ) : HasDerivAt (Pz κ) (dn κ z) z := ((F_slope κ z).const_sub 1).congr_deriv (by ring)

lemma P_bot : Tendsto (Pz κ) atBot (𝓝 0) := by
  have := (F_bot κ).const_sub 1
  rw [sub_self] at this; exact this

/-- A function that rises up to `z`, from 0 at the far left, is not below 0 there. -/
lemma nonneg_of_rises {H H' : ℝ → ℝ} {z : ℝ} (d : ∀ x, HasDerivAt H (H' x) x) (n : ∀ x ≤ z, 0 ≤ H' x) (l : Tendsto H atBot (𝓝 0)) : 0 ≤ H z := by
  have mono : MonotoneOn H (Iic z) := by
    refine monotoneOn_of_deriv_nonneg (convex_Iic z) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [interior_Iic] at hx
    rw [(d x).deriv]; exact n x (mem_Iio.1 hx).le
  exact le_of_tendsto l ((eventually_le_atBot z).mono fun x hx => mono (mem_Iic.2 hx) self_mem_Iic hx)

lemma P_nonneg (z : ℝ) : 0 ≤ Pz κ z := nonneg_of_rises (P_slope κ) (fun x _ => (dn_pos κ x).le) (P_bot κ)

lemma P_le_one (z : ℝ) : Pz κ z ≤ 1 := by unfold Pz; linarith [F_pos κ z]

/-- The chance up to `q` is at most the density over `k (1 - q / k)`. -/
lemma d_low (z : ℝ) : (exp κ - exp z) * Pz κ z ≤ dn κ z := by
  have h := nonneg_of_rises (z := z) (H := fun z => dn κ z - (exp κ - exp z) * Pz κ z) (H' := fun x => exp x * Pz κ x) (fun x => by
    refine ((dn_slope κ x).sub (((hasDerivAt_exp x).const_sub (exp κ)).mul (P_slope κ x))).congr_deriv ?_; ring) (fun x _ => mul_nonneg (exp_pos x).le (P_nonneg κ x)) (by
    have := (dn_bot κ).sub (((tendsto_exp_atBot.const_sub (exp κ))).mul (P_bot κ))
    simpa using this)
  linarith

/-- And at most `1/2 + t/3 + t²/6 + t³/9 ≤ 10/9` of the density, `t = q / k ≤ 1`, for shapes from 2 on. -/
lemma d_near (hk : 2 ≤ exp κ) {z : ℝ} (hz : z ≤ κ) : Pz κ z ≤ 10 / 9 * dn κ z := by
  set f : ℝ → ℝ := fun t => 1 / 2 + t / 3 + t ^ 2 / 6 + t ^ 3 / 9 with hf
  have et : ∀ x, HasDerivAt (fun x => exp (x - κ)) (exp (x - κ)) x := fun x => shift κ hasDerivAt_exp x
  have df : ∀ x, HasDerivAt (fun x => f (exp (x - κ))) (exp (x - κ) / 3 + exp (x - κ) ^ 2 / 3 + exp (x - κ) ^ 3 / 3) x := fun x => by
    have := ((((et x).div_const 3).const_add (1 / 2)).add (((et x).fun_pow 2).div_const 6)).add (((et x).fun_pow 3).div_const 9)
    refine this.congr_deriv ?_
    norm_num; ring
  have small : ∀ x ≤ κ, exp (x - κ) ≤ 1 := fun x hx => exp_le_one_iff.2 (by linarith)
  have h := nonneg_of_rises (z := z) (H := fun z => f (exp (z - κ)) * dn κ z - Pz κ z) (H' := fun x => ((exp (x - κ) / 3 + exp (x - κ) ^ 2 / 3 + exp (x - κ) ^ 3 / 3) + f (exp (x - κ)) * (exp κ - exp x) - 1) * dn κ x)
    (fun x => (((df x).mul (dn_slope κ x)).sub (P_slope κ x)).congr_deriv (by ring)) (fun x hx => by
      refine mul_nonneg ?_ (dn_pos κ x).le
      have t0 := exp_pos (x - κ)
      have t1 := small x (hx.trans hz)
      rw [e_shift κ x]
      set t := exp (x - κ)
      have f0 : 0 ≤ f t := by simp only [hf]; positivity
      have : f t * (2 * (1 - t)) ≤ f t * (exp κ - exp κ * t) := by
        refine mul_le_mul_of_nonneg_left ?_ f0
        have : exp κ - exp κ * t = exp κ * (1 - t) := by ring
        rw [this]; exact mul_le_mul_of_nonneg_right hk (by linarith)
      have e : t / 3 + t ^ 2 / 3 + t ^ 3 / 3 + f t * (2 * (1 - t)) - 1 = 2 / 9 * t ^ 3 * (1 - t) := by simp only [hf]; ring
      have : 0 ≤ 2 / 9 * t ^ 3 * (1 - t) := mul_nonneg (by positivity) (by linarith)
      linarith) (by
    have l : Tendsto (fun z => f (exp (z - κ))) atBot (𝓝 (f 0)) := by
      have c : Continuous f := by simp only [hf]; fun_prop
      exact (c.tendsto 0).comp (tendsto_exp_atBot.comp (tendsto_atBot_add_const_right _ _ tendsto_id))
    have := (l.mul (dn_bot κ)).sub (P_bot κ)
    rw [mul_zero, sub_zero] at this; exact this)
  have t0 := exp_pos (z - κ)
  have t1 := small z hz
  have : f (exp (z - κ)) ≤ 10 / 9 := by
    simp only [hf]
    have := pow_le_one₀ (n := 2) t0.le t1
    have := pow_le_one₀ (n := 3) t0.le t1
    linarith
  have := mul_le_mul_of_nonneg_right this (dn_pos κ z).le
  linarith

/-- What vanishes at the far left: the density times a square of `C (1 + |z|)`. -/
lemma d_square {f : ℝ → ℝ} {C : ℝ} (h : ∀ᶠ z in atBot, |f z| ≤ C * (1 + |z|)) : Tendsto (fun z => dn κ z * f z ^ 2) atBot (𝓝 0) := by
  have s : Small κ fun z => 1 + |z| := by
    obtain ⟨c, D, D0, hD⟩ := small_time κ
    exact ⟨by fun_prop, 1 + D, by linarith, fun τ => by
      have p := GammaDirectSlopes.pOf_nonneg κ κ τ
      have d := hD τ
      simp only at d ⊢
      rw [abs_of_nonneg (by positivity)]; linarith⟩
  have v := (s.vanish s (p_grows κ).2).const_mul (C ^ 2)
  rw [mul_zero] at v
  refine squeeze_zero' (Eventually.of_forall fun z => mul_nonneg (dn_pos κ z).le (sq_nonneg _)) (h.mono fun z hz => ?_) v
  have : f z ^ 2 ≤ (C * (1 + |z|)) ^ 2 := by rw [← sq_abs (f z)]; exact pow_le_pow_left₀ (abs_nonneg _) hz 2
  calc dn κ z * f z ^ 2 ≤ dn κ z * (C * (1 + |z|)) ^ 2 := mul_le_mul_of_nonneg_left this (dn_pos κ z).le
    _ = _ := by ring

lemma G_growth {y : ℝ} (hy : y ≤ 0) : G y ≤ 1 + |y| := by
  have mono : Monotone fun y => G y + y := monotone_of_deriv_nonneg (fun y => ((G_slope y).add (hasDerivAt_id y)).differentiableAt) fun y => by
    have := ((G_slope y).add (hasDerivAt_id y)).deriv
    rw [show (fun y => G y + y) = G + id from rfl, this]; linarith [G1_low y]
  have := mono hy
  simp only [at_zero.1, add_zero] at this
  rw [abs_of_nonpos hy]; linarith

lemma R_bot : Tendsto (Rz κ a) atBot (𝓝 0) := by
  have k0 := exp_pos κ
  have F := F_bot κ
  have L := tail_bot (small_time κ).int
  rw [total_time] at L
  have L2 := tail_bot ((small_time κ).mul_int (small_time κ))
  rw [total_square] at L2
  have t1 := ((((F.const_mul (dpsi κ)).sub L2).add ((L.pow 2).div F one_ne_zero)).const_mul (exp κ ^ 2))
  have t2 := ((L.sub (F.const_mul (psi (exp κ)))).const_mul (a * exp κ))
  -- the first terms of the bracket
  have ev := (eventually_le_atBot κ).and (eventually_le_atBot 0)
  have b1 : Tendsto (fun z => dn κ z * (G (z - κ) + G1 (z - κ) + G (z - κ) * G1 (z - κ) - a * G (z - κ))) atBot (𝓝 0) := by
    have q := d_square κ (f := fun z => 1 + |z - κ|) (C := 1 + |κ|) (Eventually.of_forall fun z => by
      have := abs_sub z κ; have := abs_nonneg z; have := abs_nonneg κ
      rw [abs_of_nonneg (by positivity)]; nlinarith)
    have q := q.const_mul (3 + |a|)
    rw [mul_zero] at q
    refine squeeze_zero_norm' (ev.mono fun z hz => ?_) q
    have hy : z - κ ≤ 0 := by linarith [hz.1]
    have g := G_growth hy; have g' := G_pos (z - κ); have h1 := G1_neg (z - κ); have h2 := G1_low (z - κ)
    set w := 1 + |z - κ|
    have w1 : 1 ≤ w := by simp only [w]; linarith [abs_nonneg (z - κ)]
    have ww : w ≤ w ^ 2 := by nlinarith
    have hG1 : |G1 (z - κ)| ≤ 1 := by rw [abs_le]; constructor <;> linarith
    have hGw : |G (z - κ)| ≤ w := by rw [abs_of_pos g']; exact g
    rw [norm_mul, norm_of_nonneg (dn_pos κ z).le, norm_eq_abs]
    have big : |G (z - κ) + G1 (z - κ) + G (z - κ) * G1 (z - κ) - a * G (z - κ)| ≤ (3 + |a|) * w := by
      refine (abs_sub _ _).trans ?_
      have x1 := abs_add_le (G (z - κ) + G1 (z - κ)) (G (z - κ) * G1 (z - κ))
      have x2 := abs_add_le (G (z - κ)) (G1 (z - κ))
      have x3 : |G (z - κ) * G1 (z - κ)| ≤ w * 1 := by rw [abs_mul]; exact mul_le_mul hGw hG1 (abs_nonneg _) (by linarith)
      have x4 : |a * G (z - κ)| ≤ |a| * w := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hGw (abs_nonneg _)
      linarith
    calc _ ≤ dn κ z * ((3 + |a|) * w) := mul_le_mul_of_nonneg_left big (dn_pos κ z).le
      _ ≤ dn κ z * ((3 + |a|) * w ^ 2) := by have := dn_pos κ z; gcongr
      _ = _ := by ring
  have b2 : Tendsto (fun z => dn κ z * (Mz κ z * G (z - κ) + Vv κ z) ^ 2) atBot (𝓝 0) := by
    refine d_square κ (C := exp κ * (|psi (exp κ)| + 2) + 1) ?_
    have l1 : ∀ᶠ z in atBot, |Lz κ z| ≤ |psi (exp κ)| + 1 := (L.abs.eventually (gt_mem_nhds (by linarith : |psi (exp κ)| < |psi (exp κ)| + 1))).mono fun z hz => le_of_lt hz
    refine l1.mono fun z hz => ?_
    have e : Mz κ z * G (z - κ) + Vv κ z = exp κ * (Lz κ z - z * Fz κ z) - G1 (z - κ) * Fz κ z := by unfold Vv Qz; ring
    have f0 := F_pos κ z
    have f1 : Fz κ z ≤ 1 := by have := P_nonneg κ z; unfold Pz at this; linarith
    have h1 := G1_neg (z - κ); have h2 := G1_low (z - κ)
    have hG1 : |G1 (z - κ)| ≤ 1 := by rw [abs_le]; constructor <;> linarith
    rw [e]
    have x1 := abs_sub (exp κ * (Lz κ z - z * Fz κ z)) (G1 (z - κ) * Fz κ z)
    have x2 : |exp κ * (Lz κ z - z * Fz κ z)| ≤ exp κ * (|psi (exp κ)| + 1 + |z|) := by
      rw [abs_mul, abs_of_pos k0]
      refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add hz ?_)) k0.le
      rw [abs_mul, abs_of_pos f0]; exact mul_le_of_le_one_right (abs_nonneg _) f1
    have x3 : |G1 (z - κ) * Fz κ z| ≤ 1 := by rw [abs_mul, abs_of_pos f0]; exact (mul_le_mul hG1 f1 f0.le zero_le_one).trans (by norm_num)
    have z0 := abs_nonneg z
    have p0 := abs_nonneg (psi (exp κ))
    have : 0 ≤ exp κ * (|psi (exp κ)| * |z|) := by positivity
    have : 0 ≤ exp κ * |z| := by positivity
    linarith
  have b3 := b2.div (F.mul (M_bot κ)) (mul_ne_zero one_ne_zero k0.ne')
  have all := ((t1.sub t2).sub b1).sub b3
  have e : exp κ ^ 2 * (dpsi κ * 1 - (dpsi κ + psi (exp κ) ^ 2) + psi (exp κ) ^ 2 / 1) - a * exp κ * (psi (exp κ) - psi (exp κ) * 1) - 0 - 0 / (1 * exp κ) = 0 := by simp
  rw [e] at all
  refine all.congr fun z => ?_
  have hF := (F_pos κ z).ne'; have hM := (M_pos κ z).ne'
  simp only [Pi.div_apply, Pi.mul_apply, Pi.pow_apply]
  unfold Rz Lz L2z
  ring

/-- Below `q = k`: `J` and `c` with `slope ≥ (1 - t) J - c`, `J` falling, give `Rz ≥ J` times the density over `k`, less `c` times the chance up to `q`. -/
lemma R_left {z c : ℝ} {Jt : ℝ → ℝ} (h : ∀ x ≤ z, (1 - exp (x - κ)) * Jt x - c ≤ Jz κ a x) (anti : ∀ x ≤ z, Jt z ≤ Jt x) (hz : z ≤ κ) : Jt z * (1 / exp κ) * dn κ z - c * Pz κ z ≤ Rz κ a z := by
  have k0 := exp_pos κ
  have := nonneg_of_rises (z := z) (H := fun x => Rz κ a x - (Jt z * (1 / exp κ) * dn κ x - c * Pz κ x)) (H' := fun x => dn κ x * (Jz κ a x - ((1 - exp (x - κ)) * Jt z - c))) (fun x => by
    refine ((R_slope κ a x).sub (((dn_slope κ x).const_mul (Jt z * (1 / exp κ))).sub ((P_slope κ x).const_mul c))).congr_deriv ?_
    rw [e_shift κ x]; field_simp) (fun x hx => by
      refine mul_nonneg (dn_pos κ x).le ?_
      have t : 0 ≤ 1 - exp (x - κ) := by have := exp_le_one_iff.2 (by linarith : x - κ ≤ 0); linarith
      have := mul_le_mul_of_nonneg_left (anti x hx) t
      linarith [h x hx]) (by
    have := (R_bot κ a).sub (((dn_bot κ).const_mul (Jt z * (1 / exp κ))).sub ((P_bot κ).const_mul c))
    simpa using this)
  linarith

/-! ## Enough -/

/-- What `Rz` has to be, over the density: `m r² / (2 m - 1)` with `m = E[X - q]`. -/
noncomputable def need (z : ℝ) : ℝ := Mz κ z * rv κ z ^ 2 / (2 * Mz κ z - Fz κ z)

lemma need_le (hk : 1 ≤ exp κ) (z : ℝ) : need κ z ≤ rv κ z ^ 2 := by
  have m := F_le_M κ hk z
  have f := F_pos κ z
  unfold need
  rw [div_le_iff₀ (by linarith)]
  have := mul_nonneg (sq_nonneg (rv κ z)) (by linarith : 0 ≤ Mz κ z - Fz κ z)
  linarith

/-- Up to `q = k`, `Vv ≤ -(1/3 + G₁)` times the chance. -/
lemma V_far (hk : 1 ≤ exp κ) {z : ℝ} (hz : z ≤ κ) : Vv κ z ≤ (-(1 / 3) - G1 (z - κ)) * Fz κ z := by
  have d : ∀ x, HasDerivAt (fun z => Vv κ z / Fz κ z + G1 (z - κ)) (Vv κ x * dn κ x / Fz κ x ^ 2) x := fun x => by
    have hF := (F_pos κ x).ne'
    refine (((V_slope κ x).div (F_slope κ x) hF).add (shift κ G1_slope x)).congr_deriv ?_
    field_simp; ring
  have mono : Monotone fun z => Vv κ z / Fz κ z + G1 (z - κ) := monotone_of_deriv_nonneg (fun x => (d x).differentiableAt) fun x => by
    rw [(d x).deriv]; exact div_nonneg (mul_nonneg (V_nonneg κ x) (dn_pos κ x).le) (sq_nonneg _)
  have h := mono hz
  have k0 := exp_pos κ
  have f := F_pos κ κ
  have top : Vv κ κ / Fz κ κ ≤ 1 / 6 := by
    rw [div_le_iff₀ f]
    have v := V_le κ κ
    rw [sub_self, at_zero.2.2.1] at v
    have m := M_le κ hk κ
    have : Vv κ κ * exp κ ≤ 1 / 6 * Fz κ κ * exp κ := by linarith
    exact le_of_mul_le_mul_right this k0
  simp only [sub_self, at_zero.2.1] at h
  have : Vv κ z / Fz κ z ≤ -(1 / 3) - G1 (z - κ) := by linarith
  rwa [div_le_iff₀ (F_pos κ z)] at this

/-- From `q = k` on. -/
lemma enough_right (hk : 2 ≤ exp κ) (a0 : 0 ≤ a) (a1 : a ≤ 1 / 2) {z : ℝ} (hz : κ ≤ z) : dn κ z * need κ z ≤ Rz κ a z := by
  have k0 := exp_pos κ
  have f := F_pos κ z
  obtain ⟨p, -, -⟩ := inv_facts κ hk
  obtain ⟨r0, r1⟩ := rv_bounds κ z
  have g1 := (G2_bounds (z - κ)).2.1
  obtain ⟨r2, -⟩ := J_right κ a hk a0 a1 hz
  have R := R_right κ a hk a0 a1 hz
  have d : dn κ z ≤ exp z * Fz κ z := by have := M_le κ (by linarith) z; unfold Mz at this; linarith
  have q : exp z * rv κ z ^ 2 ≤ 1 / 6 * (1 / 6 * (1 / exp κ)) := by
    have : exp z * rv κ z ^ 2 = rv κ z * exp z * rv κ z := by ring
    rw [this]; exact mul_le_mul (r1.trans g1) r2 r0 (by norm_num)
  calc dn κ z * need κ z ≤ dn κ z * rv κ z ^ 2 := mul_le_mul_of_nonneg_left (need_le κ (by linarith) z) (dn_pos κ z).le
    _ ≤ exp z * Fz κ z * rv κ z ^ 2 := mul_le_mul_of_nonneg_right d (sq_nonneg _)
    _ = exp z * rv κ z ^ 2 * Fz κ z := by ring
    _ ≤ 1 / 6 * (1 / 6 * (1 / exp κ)) * Fz κ z := mul_le_mul_of_nonneg_right q f.le
    _ ≤ 1 / 18 * (1 / exp κ) * Fz κ z := by refine mul_le_mul_of_nonneg_right ?_ f.le; linarith
    _ ≤ _ := R

/-- `k` times what is needed, up to `q = k`: `1 / (72 t²)` everywhere, `t = q / k`, and where `t ≤ 0.34` at most `(0.92 p - 0.25333…)² / (p (4 p - 1))`, `p = 1 - t`. -/
lemma need_left (hk : 2 ≤ exp κ) {z : ℝ} (hz : z ≤ κ) : exp κ * need κ z * (72 * exp (z - κ) ^ 2) ≤ 1 ∧
    (exp (z - κ) ≤ 0.34 → exp κ * need κ z * ((1 - exp (z - κ)) * (4 * (1 - exp (z - κ)) - 1)) ≤ (0.92 * (1 - exp (z - κ)) - 19 / 75) ^ 2) := by
  have k0 := exp_pos κ
  have f := F_pos κ z
  have hM := M_pos κ z
  have t0 := exp_pos (z - κ)
  obtain ⟨r0, r1⟩ := rv_bounds κ z
  have g1 := (G2_bounds (z - κ)).2.1
  have n := need_le κ (by linarith) z
  rw [e_shift κ z] at r1
  set t := exp (z - κ) with ht
  constructor
  · have h : rv κ z * (exp κ * t) ≤ 1 / 6 := r1.trans g1
    have h2 : (rv κ z * (exp κ * t)) ^ 2 ≤ (1 / 6) ^ 2 := pow_le_pow_left₀ (by positivity) h 2
    have h3 : exp κ * (rv κ z ^ 2 * t ^ 2) * 2 ≤ exp κ * (rv κ z ^ 2 * t ^ 2) * exp κ := mul_le_mul_of_nonneg_left hk (by positivity)
    have h4 : exp κ * need κ z * (72 * t ^ 2) ≤ exp κ * rv κ z ^ 2 * (72 * t ^ 2) := by gcongr
    have h5 : (rv κ z * (exp κ * t)) ^ 2 = exp κ * (rv κ z ^ 2 * t ^ 2) * exp κ := by ring
    rw [h5] at h2
    linarith
  · intro ht1
    -- far to the left
    have hy : z - κ ≤ -1 := by
      by_contra h
      have h1 : exp (-1 : ℝ) < t := exp_lt_exp.2 (not_le.1 h)
      have h2 := exp_one_lt_d9
      have h3 : exp (-1 : ℝ) * exp 1 = 1 := by rw [← exp_add]; simp
      have h4 := mul_lt_mul_of_pos_left h2 (exp_pos (-1))
      rw [h3] at h4; linarith
    have g := G1_far hy
    have v := V_far κ (by linarith) hz
    have vn := V_nonneg κ z
    rw [← ht] at g
    set p := 1 - t with hp
    have p1 : 0.66 ≤ p := by linarith
    have v2 : Vv κ z ≤ (0.92 * p - 19 / 75) * Fz κ z := v.trans (mul_le_mul_of_nonneg_right (by linarith) f.le)
    have m1 : exp κ * p * Fz κ z ≤ Mz κ z := by
      have : exp κ * p = exp κ - exp z := by rw [hp, e_shift κ z]; ring
      rw [this]; unfold Mz; linarith [dn_pos κ z]
    have m2 : 2 * p * Fz κ z ≤ Mz κ z := le_trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hk (by linarith)) f.le) m1
    -- `need = V² / (M (2 M - F))`
    have e : need κ z = Vv κ z ^ 2 / (Mz κ z * (2 * Mz κ z - Fz κ z)) := by
      have : 2 * Mz κ z - Fz κ z ≠ 0 := by have := F_le_M κ (by linarith) z; linarith
      unfold need rv; field_simp
    have den : 0 < Mz κ z * (2 * Mz κ z - Fz κ z) := mul_pos hM (by linarith [F_le_M κ (by linarith) z])
    rw [e, mul_div_assoc', div_mul_eq_mul_div, div_le_iff₀ den]
    have s1 : Vv κ z ^ 2 ≤ ((0.92 * p - 19 / 75) * Fz κ z) ^ 2 := pow_le_pow_left₀ vn v2 2
    have q0 : 0 ≤ p * (4 * p - 1) := mul_nonneg (by linarith) (by linarith)
    have s2 : exp κ * p * Fz κ z * ((4 * p - 1) * Fz κ z) ≤ Mz κ z * (2 * Mz κ z - Fz κ z) := mul_le_mul m1 (by linarith) (mul_nonneg (by linarith) f.le) hM.le
    calc exp κ * Vv κ z ^ 2 * (p * (4 * p - 1)) ≤ exp κ * ((0.92 * p - 19 / 75) * Fz κ z) ^ 2 * (p * (4 * p - 1)) := by gcongr
      _ = (0.92 * p - 19 / 75) ^ 2 * (exp κ * p * Fz κ z * ((4 * p - 1) * Fz κ z)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left s2 (sq_nonneg _)

/-- Up to `q = k`, for `a = 0` and for `a = 1/2`. -/
lemma enough_left (hk : 2 ≤ exp κ) {z : ℝ} (hz : z ≤ κ) : dn κ z * need κ z ≤ Rz κ 0 z ∧ dn κ z * need κ z ≤ Rz κ (1 / 2) z := by
  have k0 := exp_pos κ
  have hd := dn_pos κ z
  have t0 := exp_pos (z - κ)
  have t1 : exp (z - κ) ≤ 1 := exp_le_one_iff.2 (by linarith)
  obtain ⟨p, -, -⟩ := inv_facts κ hk
  have R0 := R_left κ 0 (c := 1 / 6 * (1 / exp κ)) (Jt := fun _ => 1 / 4) (fun x hx => (J_left κ hk (hx.trans hz)).2) (fun _ _ => le_rfl) hz
  have R1 := R_left κ (1 / 2) (c := 121 / 960 * (1 / exp κ)) (Jt := fun x => 1 / 4 - exp (x - κ) / 12) (fun x hx => (J_left κ hk (hx.trans hz)).1)
    (fun x hx => by have := exp_le_exp.2 (by linarith : x - κ ≤ z - κ); linarith) hz
  obtain ⟨n1, n2⟩ := need_left κ hk hz
  have near := d_near κ hk hz
  have low := d_low κ z
  have P0 := P_nonneg κ z
  set N := exp κ * need κ z with hN
  have e : dn κ z * need κ z = 1 / exp κ * (dn κ z * N) := by rw [hN]; field_simp
  rw [e]
  set t := exp (z - κ) with ht
  -- `2 (1 - t)` times the chance is at most the density
  have low2 : 2 * (1 - t) * Pz κ z ≤ dn κ z := by
    refine le_trans (mul_le_mul_of_nonneg_right ?_ P0) low
    have : exp κ - exp z = exp κ * (1 - t) := by rw [e_shift κ z]; ring
    rw [this]; exact mul_le_mul_of_nonneg_right hk (by linarith)
  -- so it is enough to compare numbers
  have fin : ∀ c J X R : ℝ, 0 ≤ c → J * (1 / exp κ) * dn κ z - c * (1 / exp κ) * Pz κ z ≤ R → Pz κ z ≤ X * dn κ z → N ≤ J - c * X → 1 / exp κ * (dn κ z * N) ≤ R := fun c J X R hc hR hX hNJ => by
    refine le_trans ?_ hR
    have a1 := mul_le_mul_of_nonneg_left hNJ hd.le
    have a2 := mul_le_mul_of_nonneg_left hX hc
    have : 1 / exp κ * (dn κ z * N) ≤ 1 / exp κ * (J * dn κ z - c * Pz κ z) := mul_le_mul_of_nonneg_left (by linarith) p.le
    refine this.trans (le_of_eq ?_); ring
  have N1 : N ≤ 1 / (72 * t ^ 2) := by rw [le_div_iff₀ (by positivity)]; exact n1
  rcases le_total (1 / 2) t with h | h
  · -- near
    have sq : 1 / (72 * t ^ 2) ≤ 7 / 72 - t / 12 := by
      rw [div_le_iff₀ (by positivity)]
      have : 0 ≤ (1 - t) * (2 * t - 1) * (3 * t + 1) := mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith)
      nlinarith
    constructor
    · exact fin _ _ _ _ (by norm_num) R0 near (by linarith)
    · exact fin _ _ _ _ (by norm_num) R1 near (by linarith)
  · have pt : 0 < 1 - t := by linarith
    have low3 : Pz κ z ≤ 1 / (2 * (1 - t)) * dn κ z := by rw [one_div_mul_eq_div, le_div_iff₀ (by linarith)]; linarith
    rcases le_total 0.34 t with h' | h'
    · have key : 1 / (72 * t ^ 2) + 1 / 6 * (1 / (2 * (1 - t))) ≤ 1 / 4 := by
        rw [← sub_nonneg]
        have : 1 / 4 - (1 / (72 * t ^ 2) + 1 / 6 * (1 / (2 * (1 - t)))) = (12 * t ^ 2 - 18 * t ^ 3 - 1 + t) / (72 * t ^ 2 * (1 - t)) := by field_simp; ring
        rw [this]
        refine div_nonneg ?_ (by positivity)
        nlinarith [mul_nonneg (by linarith : 0 ≤ t - 0.34) (by linarith : 0 ≤ 1 / 2 - t)]
      have key2 : 1 / (72 * t ^ 2) + 121 / 960 * (1 / (2 * (1 - t))) ≤ 1 / 4 - t / 12 := by
        rw [← sub_nonneg]
        have : 1 / 4 - t / 12 - (1 / (72 * t ^ 2) + 121 / 960 * (1 / (2 * (1 - t)))) = (18 * t ^ 2 * (1 - t) - 6 * t ^ 3 * (1 - t) - (1 - t) - 363 / 80 * t ^ 2) / (72 * t ^ 2 * (1 - t)) := by field_simp; ring
        rw [this]
        refine div_nonneg ?_ (by positivity)
        nlinarith [mul_nonneg (by linarith : 0 ≤ t - 0.34) (by linarith : 0 ≤ 1 / 2 - t), mul_nonneg (mul_nonneg (by linarith : 0 ≤ t - 0.34) (by linarith : 0 ≤ 1 / 2 - t)) t0.le]
      constructor
      · exact fin _ _ _ _ (by norm_num) R0 low3 (by linarith)
      · exact fin _ _ _ _ (by norm_num) R1 low3 (by linarith)
    · have n2 := n2 h'
      set s := 1 - t with hs
      have s1 : 0.66 ≤ s := by linarith
      have N2 : N ≤ 1 / 4 - 1 / 6 * (1 / (2 * s)) := by
        have q : 0 < s * (4 * s - 1) := mul_pos pt (by linarith)
        refine le_trans ((le_div_iff₀ q).2 n2) ?_
        rw [← sub_nonneg]
        have : 1 / 4 - 1 / 6 * (1 / (2 * s)) - (0.92 * s - 19 / 75) ^ 2 / (s * (4 * s - 1)) = (s * (4 * s - 1) / 4 - (4 * s - 1) / 12 - (0.92 * s - 19 / 75) ^ 2) / (s * (4 * s - 1)) := by
          have : 4 * s - 1 ≠ 0 := by linarith
          field_simp; ring
        rw [this]
        refine div_nonneg ?_ q.le
        nlinarith [mul_nonneg (by linarith : 0 ≤ s - 0.66) (by linarith : 0 ≤ s - 0.66)]
      have N3 : N ≤ 1 / 4 - t / 12 - 121 / 960 * (1 / (2 * s)) := by
        have : t / 12 ≤ (1 / 6 - 121 / 960) * (1 / (2 * s)) := by
          rw [mul_one_div, le_div_iff₀ (by linarith), hs]; nlinarith
        linarith
      constructor
      · exact fin _ _ _ _ (by norm_num) R0 low3 N2
      · exact fin _ _ _ _ (by norm_num) R1 low3 N3

/-- `Rz` is at least `m r² / (2 m - 1)` times the density, for every age and `0 ≤ a ≤ 1/2`. -/
theorem R_enough (hk : 2 ≤ exp κ) (a0 : 0 ≤ a) (a1 : a ≤ 1 / 2) (z : ℝ) : dn κ z * need κ z ≤ Rz κ a z := by
  rcases le_total κ z with h | h
  · exact enough_right κ a hk a0 a1 h
  · obtain ⟨h1, h2⟩ := enough_left κ hk h
    have e : Rz κ a z = (1 - 2 * a) * Rz κ 0 z + 2 * a * Rz κ (1 / 2) z := by unfold Rz; ring
    rw [e]
    have x1 := mul_le_mul_of_nonneg_left h1 (by linarith : 0 ≤ 1 - 2 * a)
    have x2 := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 2 * a)
    linarith

end Surpyval.GammaRunningBound
