import SurpyvalProofs.LimitedShareGammaBeta

/-!
# The Beta: on every way out the log-likelihood falls without limit

Theorem 2 of `docs/proofs/gamma_beta_gompertz.rst` for the Beta, the ways out, and with it what Theorem 8 of `docs/proofs/limited_share.rst` supposes of a Beta.

* *Sharp*, `N = a + b → ∞`: the chance on the far side of `y` is at most `e^(1 - d² N)` if the mean is `2 d` or more from `y`, by the mean of a power of the age. The density at `x` is at most a number times `N` times the chance of `[x - 1/N, x + 1/N]`.
* *Flat*, `N` bounded and `a → 0` or `b → 0`: `1 / B(a, b)` is at most a number times the smaller of `a` and `b`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GammaBetaGompertzBetaWays

open LimitedShareOnePeak LimitedShareOwn LimitedShareFamilies LimitedShareFamiliesMore LimitedShareGather LimitedShareGammaBeta

variable {a b : ℝ}

/-- The chance of `U`. -/
noncomputable def ch (a b : ℝ) (U : Set ℝ) : ℝ := ∫ x in Ioo (0 : ℝ) 1 ∩ U, betaPDFReal a b x

lemma dens_nonneg (ha : 0 < a) (hb : 0 < b) (x : ℝ) : 0 ≤ betaPDFReal a b x := by
  by_cases hx : 0 < x ∧ x < 1
  · exact (betaPDFReal_pos hx.1 hx.2 ha hb).le
  · simp only [betaPDFReal, hx, ite_false]; exact le_rfl

lemma dens_int (ha : 0 < a) (hb : 0 < b) : IntegrableOn (betaPDFReal a b) (Ioo 0 1) := int_of (beta_total ha hb)

lemma ch_nonneg (ha : 0 < a) (hb : 0 < b) (U : Set ℝ) : 0 ≤ ch a b U := integral_nonneg fun x => dens_nonneg ha hb x

lemma ch_mono (ha : 0 < a) (hb : 0 < b) {U V : Set ℝ} (h : U ⊆ V) : ch a b U ≤ ch a b V :=
  setIntegral_mono_set ((dens_int ha hb).mono_set inter_subset_left) (Eventually.of_forall fun x => dens_nonneg ha hb x) (Eventually.of_forall fun _ hx => ⟨hx.1, h hx.2⟩)

lemma ch_le_one (ha : 0 < a) (hb : 0 < b) (U : Set ℝ) : ch a b U ≤ 1 := by
  refine (ch_mono ha hb (subset_univ U)).trans (le_of_eq ?_)
  unfold ch; rw [inter_univ]; exact beta_total ha hb

/-! ## The chance on the far side -/

/-- The mean of `x^k`. -/
lemma power_mean (hb : 0 < b) {ρ : ℝ} (k : ℕ) : ∀ a : ℝ, 0 < a → (a + k) / (a + b + k) ≤ ρ → IntegrableOn (fun x => x ^ k * betaPDFReal a b x) (Ioo 0 1) ∧ ∫ x in Ioo (0 : ℝ) 1, x ^ k * betaPDFReal a b x ≤ ρ ^ k := by
  induction k with
  | zero => intro a ha _; simp only [pow_zero, one_mul]; exact ⟨dens_int ha hb, (beta_total ha hb).le⟩
  | succ k ih =>
    intro a ha h
    have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    push_cast at h
    obtain ⟨i, e⟩ := ih (a + 1) (by linarith) (by rw [show a + 1 + k = a + (k + 1) by ring, show a + 1 + b + (k : ℝ) = a + b + (k + 1) by ring]; exact h)
    have E : ∀ x ∈ Ioo (0 : ℝ) 1, a / (a + b) * (x ^ k * betaPDFReal (a + 1) b x) = x ^ (k + 1) * betaPDFReal a b x := fun x hx => by linear_combination -(x ^ k) * beta_up ha hb hx
    have s : 0 < a + b := by positivity
    have m : a / (a + b) ≤ ρ := le_trans (by rw [div_le_div_iff₀ s (by positivity)]; nlinarith [mul_nonneg hb.le hk]) h
    have m0 : 0 ≤ a / (a + b) := by positivity
    refine ⟨IntegrableOn.congr_fun (i.const_mul (a / (a + b))) E measurableSet_Ioo, ?_⟩
    rw [← setIntegral_congr_fun measurableSet_Ioo E, integral_const_mul, pow_succ, mul_comm]
    exact mul_le_mul e m m0 (pow_nonneg (m0.trans m) _)

/-- The chance above `y`, if the mean is `2 d` or more below it. -/
lemma tail_up (ha : 0 < a) (hb : 0 < b) {d y : ℝ} (hd : 0 < d) (hy : y ≤ 1) (h : a / (a + b) + 2 * d ≤ y) : ch a b (Ici y) ≤ exp (1 - d ^ 2 * (a + b)) := by
  have s : 0 < a + b := by positivity
  have m0 : 0 < a / (a + b) := by positivity
  have y0 : 0 < y := by linarith
  have d1 : d ≤ 1 := by linarith
  set k := ⌊d * (a + b)⌋₊ with hk
  have k1 : (k : ℝ) ≤ d * (a + b) := Nat.floor_le (by positivity)
  have k2 : d * (a + b) < k + 1 := Nat.lt_floor_add_one _
  have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  obtain ⟨i, e⟩ := power_mean hb (ρ := y - d) k a ha (by
    have e1 : (a + d * (a + b)) / (a + b) = a / (a + b) + d := by field_simp
    calc (a + k) / (a + b + k) ≤ (a + d * (a + b)) / (a + b) := div_le_div₀ (by positivity) (by linarith) s (by linarith)
      _ = a / (a + b) + d := e1
      _ ≤ y - d := by linarith)
  -- `y^k` times the chance
  have low : y ^ k * ch a b (Ici y) ≤ (y - d) ^ k := by
    refine le_trans ?_ e
    unfold ch; rw [← integral_const_mul]
    refine (setIntegral_mono_on (((dens_int ha hb).mono_set inter_subset_left).const_mul _) (i.mono_set inter_subset_left) (measurableSet_Ioo.inter measurableSet_Ici) fun x hx => mul_le_mul_of_nonneg_right (pow_le_pow_left₀ y0.le hx.2 k) (dens_nonneg ha hb x)).trans ?_
    refine setIntegral_mono_set i ?_ (Eventually.of_forall fun _ hx => hx.1)
    exact (ae_restrict_iff' measurableSet_Ioo).mpr (Eventually.of_forall fun x hx => mul_nonneg (pow_nonneg hx.1.le _) (dens_nonneg ha hb x))
  have yk : 0 < y ^ k := by positivity
  have c1 : ch a b (Ici y) ≤ ((y - d) / y) ^ k := by rw [div_pow, le_div_iff₀ yk, mul_comm]; exact low
  have q0 : 0 ≤ (y - d) / y := div_nonneg (by linarith) y0.le
  have q1 : (y - d) / y ≤ exp (-d) := by
    refine le_trans ?_ (add_one_le_exp (-d))
    rw [div_le_iff₀ y0]; nlinarith
  refine c1.trans ((pow_le_pow_left₀ q0 q1 k).trans ?_)
  rw [← exp_natCast_mul]
  refine exp_le_exp.mpr ?_
  nlinarith

lemma dens_flip (a b x : ℝ) : betaPDFReal a b x = betaPDFReal b a (1 - x) := by
  have e : (0 < x ∧ x < 1) ↔ (0 < 1 - x ∧ 1 - x < 1) := by constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  unfold betaPDFReal
  simp only [e]
  split_ifs
  · unfold beta; rw [sub_sub_cancel, add_comm b a]; ring
  · rfl

lemma ch_flip (a b : ℝ) {U : Set ℝ} (hU : MeasurableSet U) : ch a b U = ch b a ((fun x => 1 - x) ⁻¹' U) := by
  have hV : MeasurableSet ((fun x : ℝ => 1 - x) ⁻¹' U) := (measurable_const.sub measurable_id) hU
  unfold ch
  rw [← integral_indicator (measurableSet_Ioo.inter hU), ← integral_indicator (measurableSet_Ioo.inter hV), ← integral_sub_left_eq_self _ volume (1 : ℝ)]
  congr 1; funext x
  have e : (1 - x ∈ Ioo (0 : ℝ) 1 ∩ U) ↔ x ∈ Ioo (0 : ℝ) 1 ∩ (fun x => 1 - x) ⁻¹' U := by
    simp only [mem_inter_iff, mem_Ioo, mem_preimage]; constructor <;> rintro ⟨⟨h1, h2⟩, h3⟩ <;> exact ⟨⟨by linarith, by linarith⟩, h3⟩
  by_cases h : 1 - x ∈ Ioo (0 : ℝ) 1 ∩ U
  · rw [indicator_of_mem h, indicator_of_mem (e.mp h), dens_flip, sub_sub_cancel]
  · rw [indicator_of_notMem h, indicator_of_notMem fun h' => h (e.mpr h')]

/-- The chance below `y`, if the mean is `2 d` or more above it. -/
lemma tail_down (ha : 0 < a) (hb : 0 < b) {d y : ℝ} (hd : 0 < d) (hy : 0 ≤ y) (h : y + 2 * d ≤ a / (a + b)) : ch a b (Iic y) ≤ exp (1 - d ^ 2 * (a + b)) := by
  have s : 0 < a + b := by positivity
  have e : (fun x : ℝ => 1 - x) ⁻¹' Iic y = Ici (1 - y) := by ext x; simp only [mem_preimage, mem_Iic, mem_Ici]; constructor <;> intro h <;> linarith
  have e2 : b / (b + a) = 1 - a / (a + b) := by rw [add_comm b a]; field_simp; ring
  rw [ch_flip a b measurableSet_Iic, e, add_comm a b]
  exact tail_up hb ha hd (by linarith) (by rw [e2]; linarith)

/-! ## The density at an age, by the chance around it -/

lemma dens_le_around {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) : ∃ C N0 : ℝ, 0 < C ∧ 0 < N0 ∧ ∀ a b : ℝ, 0 < a → 0 < b → N0 ≤ a + b → betaPDFReal a b x ≤ C * (a + b) * ch a b (Icc (x - 1 / (a + b)) (x + 1 / (a + b))) := by
  have x0 : 0 < x := hx.1
  have x1 : 0 < 1 - x := sub_pos.mpr hx.2
  set s := min x (1 - x) with hs
  have s0 : 0 < s := lt_min x0 x1
  have sx : s ≤ x := min_le_left _ _
  have sx' : s ≤ 1 - x := min_le_right _ _
  set c := x * (1 - x) * exp (-(2 / s)) with hc
  have c0 : 0 < c := by positivity
  refine ⟨1 / (2 * c), 2 / s, by positivity, by positivity, fun a b ha hb hN => ?_⟩
  have N0 : 0 < a + b := by positivity
  set h := 1 / (a + b) with hh
  have h0 : 0 < h := by positivity
  have hs2 : h ≤ s / 2 := by rw [hh, div_le_div_iff₀ N0 two_pos]; rw [div_le_iff₀ s0] at hN; linarith
  have hB : 0 < 1 / beta a b := one_div_pos.mpr (beta_pos ha hb)
  -- around `x` the density is not much lower
  have near : ∀ z ∈ Icc (x - h) (x + h), z ∈ Ioo (0 : ℝ) 1 ∧ c * betaPDFReal a b x ≤ betaPDFReal a b z := fun z hz => by
    have z0 : s / 2 ≤ z := by linarith [hz.1]
    have z1 : s / 2 ≤ 1 - z := by linarith [hz.2]
    have hz' : z ∈ Ioo (0 : ℝ) 1 := ⟨by linarith, by linarith⟩
    refine ⟨hz', ?_⟩
    have p0 : 0 < z := hz'.1
    have p1 : 0 < 1 - z := sub_pos.mpr hz'.2
    have lt : ∀ u v : ℝ, 0 < u → s / 2 ≤ v → u - v ≤ h → log u - log v ≤ 2 * h / s := fun u v hu hv huv => by
      have v0 : 0 < v := by linarith
      refine (log_tangent hu v0).trans ?_
      rw [div_le_div_iff₀ v0 s0]
      rcases le_total (u - v) 0 with h3 | h3 <;> nlinarith
    have l1 := lt x z x0 z0 (by linarith [hz.1])
    have l2 := lt (1 - x) (1 - z) x1 z1 (by linarith [hz.2])
    rw [beta_form hx, beta_form hz']
    have e : c * (1 / beta a b * ((x * (1 - x))⁻¹ * exp (a * log x + b * log (1 - x)))) = 1 / beta a b * (exp (a * log x + b * log (1 - x) - 2 / s)) := by
      rw [hc, exp_sub, exp_neg]; generalize exp (a * log x + b * log (1 - x)) = u; have := exp_pos (2 / s); field_simp
    rw [e]
    refine mul_le_mul_of_nonneg_left ?_ hB.le
    have q1 : 1 ≤ (z * (1 - z))⁻¹ := (one_le_inv₀ (by positivity)).mpr (by nlinarith)
    refine le_trans (exp_le_exp.mpr ?_) (le_mul_of_one_le_left (exp_pos _).le q1)
    have e3 : (a + b) * (2 * h / s) = 2 / s := by rw [hh]; field_simp
    nlinarith [mul_le_mul_of_nonneg_left l1 ha.le, mul_le_mul_of_nonneg_left l2 hb.le]
  have sub : Icc (x - h) (x + h) ⊆ Ioo 0 1 := fun z hz => (near z hz).1
  have big : 2 * h * (c * betaPDFReal a b x) ≤ ch a b (Icc (x - h) (x + h)) := by
    unfold ch; rw [inter_eq_right.mpr sub]
    have := setIntegral_mono_on (f := fun _ => c * betaPDFReal a b x) (integrableOn_const (by simp)) ((dens_int ha hb).mono_set sub) measurableSet_Icc fun z hz => (near z hz).2
    rw [setIntegral_const, smul_eq_mul, Real.volume_real_Icc_of_le (by linarith)] at this
    linarith
  have e : 1 / (2 * c) * (a + b) * (2 * h * (c * betaPDFReal a b x)) = betaPDFReal a b x := by rw [hh]; field_simp
  calc betaPDFReal a b x = 1 / (2 * c) * (a + b) * (2 * h * (c * betaPDFReal a b x)) := e.symm
    _ ≤ _ := mul_le_mul_of_nonneg_left big (by positivity)

/-! ## The flat way -/

lemma small_mass (R : ℝ) : ∃ C : ℝ, 0 < C ∧ ∀ a b : ℝ, 0 < a → 0 < b → a ≤ R → b ≤ R → 1 / beta a b ≤ C * min a b := by
  have c : ContinuousOn (fun p : ℝ × ℝ => Gamma (p.1 + p.2 + 1) / (Gamma (p.1 + 1) * Gamma (p.2 + 1))) (Icc 0 R ×ˢ Icc 0 R) := by
    have g : ∀ f : ℝ × ℝ → ℝ, Continuous f → (∀ p ∈ Icc (0 : ℝ) R ×ˢ Icc (0 : ℝ) R, 0 < f p) → ContinuousOn (fun p => Gamma (f p)) (Icc 0 R ×ˢ Icc 0 R) := fun f hf h p hp =>
      ((differentiableAt_Gamma fun m => by have := h p hp; have : (0 : ℝ) ≤ m := Nat.cast_nonneg m; linarith).continuousAt.comp hf.continuousAt).continuousWithinAt
    refine (g (fun p => p.1 + p.2 + 1) (by fun_prop) fun p hp => ?_).div ((g (fun p => p.1 + 1) (by fun_prop) fun p hp => ?_).mul (g (fun p => p.2 + 1) (by fun_prop) fun p hp => ?_)) fun p hp => ?_
    · have := hp.1.1; have := hp.2.1; linarith
    · have := hp.1.1; linarith
    · have := hp.2.1; linarith
    · have h1 := hp.1.1; have h2 := hp.2.1
      exact (mul_pos (Gamma_pos_of_pos (by linarith)) (Gamma_pos_of_pos (by linarith))).ne'
  obtain ⟨C, hC⟩ := (isCompact_Icc.prod isCompact_Icc).exists_bound_of_continuousOn c
  refine ⟨max C 1, by positivity, fun a b ha hb h1 h2 => ?_⟩
  have s : 0 < a + b := by positivity
  have e : 1 / beta a b = a * b / (a + b) * (Gamma (a + b + 1) / (Gamma (a + 1) * Gamma (b + 1))) := by
    have := Gamma_pos_of_pos ha; have := Gamma_pos_of_pos hb; have := Gamma_pos_of_pos s
    unfold beta; rw [Gamma_add_one ha.ne', Gamma_add_one hb.ne', Gamma_add_one s.ne']; field_simp
  have m : a * b / (a + b) ≤ min a b := by
    rw [div_le_iff₀ s]; rcases le_total a b with h | h
    · rw [min_eq_left h]; nlinarith
    · rw [min_eq_right h]; nlinarith
  have := (le_abs_self _).trans (hC (a, b) ⟨⟨ha.le, h1⟩, hb.le, h2⟩)
  simp only at this
  rw [e, mul_comm (max C 1)]
  exact mul_le_mul m (this.trans (le_max_left _ _)) (div_nonneg (Gamma_pos_of_pos (by linarith)).le (mul_pos (Gamma_pos_of_pos (by linarith)) (Gamma_pos_of_pos (by linarith))).le) (le_min ha.le hb.le)

lemma dens_flat (R : ℝ) : ∃ C : ℝ, 0 < C ∧ ∀ a b : ℝ, 0 < a → 0 < b → a ≤ R → b ≤ R → ∀ x ∈ Ioo (0 : ℝ) 1, betaPDFReal a b x ≤ C * min a b * (x * (1 - x))⁻¹ := by
  obtain ⟨C, C0, h⟩ := small_mass R
  refine ⟨C, C0, fun a b ha hb h1 h2 x hx => ?_⟩
  have x0 : 0 < x := hx.1
  have x1 : 0 < 1 - x := sub_pos.mpr hx.2
  have q : 0 < (x * (1 - x))⁻¹ := by positivity
  have e : exp (a * log x + b * log (1 - x)) ≤ 1 := exp_le_one_iff.mpr (by
    have := log_nonpos x0.le hx.2.le; have := log_nonpos x1.le (by linarith)
    nlinarith)
  rw [beta_form hx]
  exact mul_le_mul (h a b ha hb h1 h2) (mul_le_of_le_one_right q.le e) (by positivity) (mul_pos C0 (lt_min ha hb)).le

/-! ## What each row adds -/

/-- The log of the chance of a row. -/
noncomputable def ls (a b : ℝ) (r : Failed) : ℝ := log (chanceOf betaFam (fun m => betaPDFReal m.1 m.2) (a, b) r)

lemma range_eq (a b l r : ℝ) : chanceOf betaFam (fun m => betaPDFReal m.1 m.2) (a, b) (.within l r) = ch a b (Ioc l r) := rfl

lemma row_pos (ha : 0 < a) (hb : 0 < b) {r : Failed} (hr : r.Legal (Ioo 0 1)) : 0 < chanceOf betaFam (fun m => betaPDFReal m.1 m.2) (a, b) r := chance_pos limited_share_beta hr ⟨ha, hb⟩

lemma range_low (ha : 0 < a) (hb : 0 < b) {l r : ℝ} (hr : (Failed.within l r).Legal (Ioo 0 1)) : ls a b (.within l r) ≤ 0 :=
  log_nonpos (row_pos ha hb hr).le (by rw [range_eq]; exact ch_le_one ha hb _)

/-- When the law gets sharp a row adds at most a number and `log N`. -/
lemma row_sharp {r : Failed} (hr : r.Legal (Ioo 0 1)) : ∃ C N0 : ℝ, 0 ≤ C ∧ 1 ≤ N0 ∧ ∀ a b : ℝ, 0 < a → 0 < b → N0 ≤ a + b → ls a b r ≤ C + log (a + b) := by
  cases r with
  | «at» x =>
    obtain ⟨C, N0, C0, -, h⟩ := dens_le_around hr
    refine ⟨max (log C) 0, max N0 1, le_max_right _ _, le_max_right _ _, fun a b ha hb hN => ?_⟩
    have s : 0 < a + b := by positivity
    have h := h a b ha hb ((le_max_left _ _).trans hN)
    have := log_le_log (row_pos ha hb hr) (h.trans (mul_le_of_le_one_right (by positivity) (ch_le_one ha hb _)))
    rw [log_mul C0.ne' s.ne'] at this
    exact this.trans (add_le_add (le_max_left _ _) le_rfl)
  | within l r => exact ⟨0, 1, le_rfl, le_rfl, fun a b ha hb hN => by have := range_low ha hb hr; have := log_nonneg hN; linarith⟩

/-- A row that the limit `t` of the means does not explain falls with `N`. -/
lemma row_away {r : Failed} (hr : r.Legal (Ioo 0 1)) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (hn : ¬r.Explained t) :
    ∃ C N0 d : ℝ, 0 ≤ C ∧ 1 ≤ N0 ∧ 0 < d ∧ ∀ a b : ℝ, 0 < a → 0 < b → N0 ≤ a + b → |a / (a + b) - t| < d → ls a b r ≤ C + log (a + b) - d ^ 2 * (a + b) := by
  cases r with
  | «at» x =>
    have hn : x ≠ t := hn
    obtain ⟨C, N0, C0, -, h⟩ := dens_le_around hr
    set d := |x - t| / 4 with hd
    have d0 : 0 < d := by have := abs_pos.mpr (sub_ne_zero.mpr hn); positivity
    refine ⟨max (log C) 0 + 1, max (max N0 1) (1 / d), d, by positivity, (le_max_right _ _).trans (le_max_left _ _), d0, fun a b ha hb hN hm => ?_⟩
    have s : 0 < a + b := by positivity
    have h := h a b ha hb (((le_max_left _ _).trans (le_max_left _ _)).trans hN)
    have hh : 1 / (a + b) ≤ d := by have := (le_max_right _ _).trans hN; rw [div_le_iff₀ d0] at this; rw [div_le_iff₀ s]; linarith
    obtain ⟨m1, m2⟩ := abs_lt.mp hm
    have hx : x ∈ Ioo (0 : ℝ) 1 := hr
    have hh0 : 0 < 1 / (a + b) := by positivity
    have small : ch a b (Icc (x - 1 / (a + b)) (x + 1 / (a + b))) ≤ exp (1 - d ^ 2 * (a + b)) := by
      rcases lt_or_gt_of_ne hn with h1 | h1
      · have e : |x - t| = t - x := by rw [abs_of_neg (by linarith)]; ring
        exact (ch_mono ha hb (show Icc _ _ ⊆ Iic (x + 1 / (a + b)) from fun z hz => hz.2)).trans (tail_down ha hb d0 (by linarith [hx.1]) (by linarith))
      · have e : |x - t| = x - t := abs_of_pos (by linarith)
        exact (ch_mono ha hb (show Icc _ _ ⊆ Ici (x - 1 / (a + b)) from fun z hz => hz.1)).trans (tail_up ha hb d0 (by linarith [hx.2]) (by linarith))
    have := log_le_log (row_pos ha hb hr) (h.trans (mul_le_mul_of_nonneg_left small (by positivity)))
    rw [log_mul (by positivity) (exp_pos _).ne', log_mul C0.ne' s.ne', log_exp] at this
    refine this.trans ?_
    linarith [le_max_left (log C) 0]
  | within l r =>
    obtain ⟨u, v, huv, hsub⟩ := hr
    have hu := hsub ⟨le_rfl, huv.le⟩
    have hv := hsub ⟨huv.le, le_rfl⟩
    have hr : (Failed.within l r).Legal (Ioo 0 1) := ⟨u, v, huv, hsub⟩
    have hu0 : 0 < u := hu.1.1
    have hv1 : v < 1 := hv.1.2
    have hlu : l < u := hu.2.1
    have hvr : v ≤ r := hv.2.2
    have fin : ∀ d > 0, (∀ a b : ℝ, 0 < a → 0 < b → |a / (a + b) - t| < d → ch a b (Ioc l r) ≤ exp (1 - d ^ 2 * (a + b))) → ∃ C N0 d : ℝ, 0 ≤ C ∧ 1 ≤ N0 ∧ 0 < d ∧ ∀ a b : ℝ, 0 < a → 0 < b → N0 ≤ a + b → |a / (a + b) - t| < d → ls a b (.within l r) ≤ C + log (a + b) - d ^ 2 * (a + b) := fun d d0 h =>
      ⟨1, 1, d, zero_le_one, le_rfl, d0, fun a b ha hb hN hm => by
        have := log_le_log (row_pos ha hb hr) (h a b ha hb hm)
        rw [log_exp] at this
        have := log_nonneg hN
        unfold ls; linarith⟩
    have hn : ¬(l ≤ t ∧ t ≤ r) := hn
    rcases not_and_or.mp hn with h | h
    · push Not at h
      refine fin ((l - t) / 4) (by linarith) fun a b ha hb hm => ?_
      have m2 := (abs_lt.mp hm).2
      exact (ch_mono ha hb (show Ioc l r ⊆ Ici l from fun z hz => hz.1.le)).trans (tail_up ha hb (by linarith) (by linarith) (by linarith))
    · push Not at h
      refine fin ((t - r) / 4) (by linarith) fun a b ha hb hm => ?_
      have m1 := (abs_lt.mp hm).1
      exact (ch_mono ha hb (show Ioc l r ⊆ Iic r from fun z hz => hz.2)).trans (tail_down ha hb (by linarith) (by linarith) (by linarith))

/-- With `N` bounded a row adds at most a number; an exact failure, or a range with two ends, falls as `a → 0` or `b → 0`. -/
lemma row_flat (R : ℝ) {r : Failed} (hr : r.Legal (Ioo 0 1)) : ∃ C : ℝ, 0 ≤ C ∧ ∀ a b : ℝ, 0 < a → 0 < b → a ≤ R → b ≤ R → min a b ≤ 1 → ls a b r ≤ C ∧ (r.TwoEnded (Ioo 0 1) → ls a b r ≤ C + log (min a b)) := by
  obtain ⟨C, C0, h⟩ := dens_flat R
  -- where the chance is at most `D min(a, b)`
  have fin : ∀ D > 0, (∀ a b : ℝ, 0 < a → 0 < b → a ≤ R → b ≤ R → chanceOf betaFam (fun m => betaPDFReal m.1 m.2) (a, b) r ≤ D * min a b) → ∃ C : ℝ, 0 ≤ C ∧ ∀ a b : ℝ, 0 < a → 0 < b → a ≤ R → b ≤ R → min a b ≤ 1 → ls a b r ≤ C ∧ (r.TwoEnded (Ioo 0 1) → ls a b r ≤ C + log (min a b)) := fun D D0 H =>
    ⟨max (log D) 0, le_max_right _ _, fun a b ha hb h1 h2 hm => by
      have m0 : 0 < min a b := lt_min ha hb
      have := log_le_log (row_pos ha hb hr) (H a b ha hb h1 h2)
      rw [log_mul D0.ne' m0.ne'] at this
      have k : ls a b r ≤ max (log D) 0 + log (min a b) := this.trans (add_le_add (le_max_left _ _) le_rfl)
      exact ⟨k.trans (by linarith [log_nonpos m0.le hm]), fun _ => k⟩⟩
  cases r with
  | «at» x =>
    have hx : x ∈ Ioo (0 : ℝ) 1 := hr
    have x0 : 0 < x := hx.1
    have x1 : 0 < 1 - x := sub_pos.mpr hx.2
    exact fin (C * (x * (1 - x))⁻¹) (by positivity) fun a b ha hb h1 h2 => (h a b ha hb h1 h2 x hx).trans (le_of_eq (by ring))
  | within l r =>
    by_cases ht : (Failed.within l r).TwoEnded (Ioo 0 1)
    · obtain ⟨hl, hr1⟩ : l ∈ Ioo (0 : ℝ) 1 ∧ r ∈ Ioo (0 : ℝ) 1 := ht
      have l0 : 0 < l := hl.1
      have r1 : 0 < 1 - r := sub_pos.mpr hr1.2
      refine fin (C * (l * (1 - r))⁻¹) (by positivity) fun a b ha hb h1 h2 => ?_
      have m0 : 0 < min a b := lt_min ha hb
      obtain ⟨u, v, huv, hsub⟩ := hr
      have lr : l ≤ r := (hsub ⟨le_rfl, huv.le⟩).2.1.le.trans (hsub ⟨le_rfl, huv.le⟩).2.2
      have sub : Ioc l r ⊆ Ioo (0 : ℝ) 1 := fun z hz => ⟨l0.trans hz.1, hz.2.trans_lt hr1.2⟩
      rw [range_eq]; unfold ch; rw [inter_eq_right.mpr sub]
      have := setIntegral_mono_on (g := fun _ => C * min a b * (l * (1 - r))⁻¹) ((dens_int ha hb).mono_set sub) (integrableOn_const (by simp)) measurableSet_Ioc fun z hz => (h a b ha hb h1 h2 z (sub hz)).trans (by
        refine mul_le_mul_of_nonneg_left (inv_anti₀ (by positivity) ?_) (by positivity)
        exact mul_le_mul hz.1.le (by linarith [hz.2]) r1.le (l0.trans hz.1).le)
      rw [setIntegral_const, smul_eq_mul, Real.volume_real_Ioc_of_le lr] at this
      refine this.trans ((mul_le_of_le_one_left (by positivity) (by linarith [hr1.2])).trans (le_of_eq (by ring)))
    · exact ⟨0, le_rfl, fun a b ha hb _ _ _ => ⟨range_low ha hb hr, fun h => absurd h ht⟩⟩

/-! ## The sum -/

lemma sum_le {l : List (Failed × ℝ)} (hw : ∀ r ∈ l, 0 < r.2) {χ : Failed → ℝ} {U : ℝ} (h : ∀ r ∈ l, χ r.1 ≤ U) : (l.map fun r => r.2 * χ r.1).sum ≤ (l.map Prod.snd).sum * U := by
  induction l with
  | nil => simp
  | cons r l ih =>
    simp only [List.map_cons, List.sum_cons, add_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left (h r List.mem_cons_self) (hw r List.mem_cons_self).le) (ih (fun s hs => hw s (List.mem_cons_of_mem _ hs)) fun s hs => h s (List.mem_cons_of_mem _ hs))

/-- One row is lower by `D`. -/
lemma sum_le_less {l : List (Failed × ℝ)} (hw : ∀ r ∈ l, 0 < r.2) {χ : Failed → ℝ} {U D : ℝ} (h : ∀ r ∈ l, χ r.1 ≤ U) {r0 : Failed × ℝ} (m : r0 ∈ l) (h0 : χ r0.1 ≤ U - D) : (l.map fun r => r.2 * χ r.1).sum ≤ (l.map Prod.snd).sum * U - r0.2 * D := by
  induction l with
  | nil => simp at m
  | cons r l ih =>
    have hw' := fun s hs => hw s (List.mem_cons_of_mem r hs)
    have h' := fun s hs => h s (List.mem_cons_of_mem r hs)
    simp only [List.map_cons, List.sum_cons, add_mul]
    rcases List.mem_cons.mp m with rfl | m
    · have := mul_le_mul_of_nonneg_left h0 (hw r0 List.mem_cons_self).le
      linarith [sum_le hw' h']
    · have := mul_le_mul_of_nonneg_left (h r List.mem_cons_self) (hw r List.mem_cons_self).le
      linarith [ih hw' h' m]

/-- One bound for all rows. -/
lemma common {l : List (Failed × ℝ)} (hl : ∀ r ∈ l, r.1.Legal (Ioo 0 1)) : ∃ C N0 : ℝ, 0 ≤ C ∧ 1 ≤ N0 ∧ ∀ r ∈ l, ∀ a b : ℝ, 0 < a → 0 < b → N0 ≤ a + b → ls a b r.1 ≤ C + log (a + b) := by
  induction l with
  | nil => exact ⟨0, 1, le_rfl, le_rfl, fun r hr => by simp at hr⟩
  | cons r l ih =>
    obtain ⟨C, N0, C0, N1, h⟩ := ih fun s hs => hl s (List.mem_cons_of_mem _ hs)
    obtain ⟨C', N0', C0', N1', h'⟩ := row_sharp (hl r List.mem_cons_self)
    refine ⟨max C C', max N0 N0', C0.trans (le_max_left _ _), N1.trans (le_max_left _ _), fun s hs a b ha hb hN => ?_⟩
    rcases List.mem_cons.mp hs with rfl | hs
    · exact (h' a b ha hb ((le_max_right _ _).trans hN)).trans (add_le_add (le_max_right _ _) le_rfl)
    · exact (h s hs a b ha hb ((le_max_left _ _).trans hN)).trans (add_le_add (le_max_left _ _) le_rfl)

lemma common_flat (R : ℝ) {l : List (Failed × ℝ)} (hl : ∀ r ∈ l, r.1.Legal (Ioo 0 1)) : ∃ C : ℝ, 0 ≤ C ∧ ∀ r ∈ l, ∀ a b : ℝ, 0 < a → 0 < b → a ≤ R → b ≤ R → min a b ≤ 1 → ls a b r.1 ≤ C ∧ (r.1.TwoEnded (Ioo 0 1) → ls a b r.1 ≤ C + log (min a b)) := by
  induction l with
  | nil => exact ⟨0, le_rfl, fun r hr => by simp at hr⟩
  | cons r l ih =>
    obtain ⟨C, C0, h⟩ := ih fun s hs => hl s (List.mem_cons_of_mem _ hs)
    obtain ⟨C', C0', h'⟩ := row_flat R (hl r List.mem_cons_self)
    refine ⟨max C C', C0.trans (le_max_left _ _), fun s hs a b ha hb h1 h2 hm => ?_⟩
    rcases List.mem_cons.mp hs with rfl | hs
    · obtain ⟨k1, k2⟩ := h' a b ha hb h1 h2 hm
      exact ⟨k1.trans (le_max_right _ _), fun t => (k2 t).trans (add_le_add (le_max_right _ _) le_rfl)⟩
    · obtain ⟨k1, k2⟩ := h s hs a b ha hb h1 h2 hm
      exact ⟨k1.trans (le_max_left _ _), fun t => (k2 t).trans (add_le_add (le_max_left _ _) le_rfl)⟩

/-- `W log N` is in the end below `δ N`. -/
lemma end_low (W C : ℝ) {δ : ℝ} (hδ : 0 < δ) (c : ℝ) : ∃ N1 : ℝ, ∀ N ≥ N1, W * (C + log N) - δ * N < c := by
  have h : Tendsto (fun N : ℝ => δ * N - W * log N) atTop atTop := by
    have h1 : Tendsto (fun N : ℝ => N * (δ - W * (log N / N))) atTop atTop := by
      refine tendsto_id.atTop_mul_pos hδ ?_
      have : Tendsto (fun N : ℝ => log N / N) atTop (𝓝 0) := by simpa using tendsto_pow_log_div_mul_add_atTop 1 0 1 one_ne_zero
      simpa using (this.const_mul W).const_sub δ
    refine h1.congr' ((eventually_gt_atTop 0).mono fun N hN => ?_)
    field_simp
  obtain ⟨N1, h1⟩ := eventually_atTop.mp (h.eventually (eventually_gt_atTop (W * C - c)))
  exact ⟨N1, fun N hN => by have := h1 N hN; linarith⟩

/-- **Theorem 2** of gamma_beta_gompertz.rst for the Beta, the ways out. Let some row be an exact failure or a range with two ends inside the ages, and let no age explain every row. Then the log-likelihood goes to minus infinity on every way out of the parameters `(a, b)`. A unit still running at `x` is the range from `x` to 1. -/
theorem beta_ways_out : WaysOut betaFam quarter fun m => betaPDFReal m.1 m.2 := by
  intro D hD h2 hn c
  have hl : ∀ r ∈ D.failed, r.1.Legal (Ioo 0 1) := fun r hr => (hD.1 r hr).1
  have hw : ∀ r ∈ D.failed, 0 < r.2 := fun r hr => (hD.1 r hr).2
  set W := (D.failed.map Prod.snd).sum with hWd
  have val : ∀ a b : ℝ, failedLik betaFam (fun m => betaPDFReal m.1 m.2) D (a, b) = (D.failed.map fun r => r.2 * ls a b r.1).sum := fun a b => rfl
  -- a sharp law
  obtain ⟨C, N0, C0, N1, H⟩ := common hl
  have sharp : ∃ R : ℝ, ∀ a b : ℝ, 0 < a → 0 < b → a / (a + b) ∈ Icc (0 : ℝ) 1 → R ≤ a + b → failedLik betaFam (fun m => betaPDFReal m.1 m.2) D (a, b) < c := by
    refine isCompact_Icc.induction_on (p := fun s => ∃ R : ℝ, ∀ a b : ℝ, 0 < a → 0 < b → a / (a + b) ∈ s → R ≤ a + b → failedLik betaFam (fun m => betaPDFReal m.1 m.2) D (a, b) < c) ⟨0, fun a b _ _ h => absurd h (notMem_empty _)⟩ ?_ ?_ ?_
    · rintro s t hst ⟨R, h⟩; exact ⟨R, fun a b ha hb hm => h a b ha hb (hst hm)⟩
    · rintro s t ⟨R, h⟩ ⟨R', h'⟩
      exact ⟨max R R', fun a b ha hb hm hR => hm.elim (fun hm => h a b ha hb hm ((le_max_left _ _).trans hR)) fun hm => h' a b ha hb hm ((le_max_right _ _).trans hR)⟩
    · intro t ht
      push Not at hn
      obtain ⟨r0, m0, hr0⟩ := hn t
      obtain ⟨C', N0', d, C0', N1', d0, h'⟩ := row_away (hl r0 m0) ht hr0
      obtain ⟨R, hR⟩ := end_low W (max C C') (mul_pos (hw r0 m0) (pow_pos d0 2)) c
      refine ⟨_, mem_nhdsWithin_of_mem_nhds (Metric.ball_mem_nhds t d0), max R (max N0 N0'), fun a b ha hb hm hN => ?_⟩
      have hm : |a / (a + b) - t| < d := by rwa [Metric.mem_ball, Real.dist_eq] at hm
      have n1 := ((le_max_left _ _).trans (le_max_right _ _)).trans hN
      have n2 := ((le_max_right _ _).trans (le_max_right _ _)).trans hN
      rw [val]
      refine (sum_le_less hw (U := max C C' + log (a + b)) (D := d ^ 2 * (a + b)) (fun r hr => (H r hr a b ha hb n1).trans (add_le_add (le_max_left _ _) le_rfl)) m0 ((h' a b ha hb n2 hm).trans (by linarith [le_max_right C C']))).trans_lt ?_
      have := hR (a + b) ((le_max_left _ _).trans hN)
      rw [mul_assoc] at this; exact this
  obtain ⟨R, hR⟩ := sharp
  -- a flat one
  obtain ⟨Cf, Cf0, Hf⟩ := common_flat R hl
  obtain ⟨r1, m1, two⟩ := h2
  have w1 := hw r1 m1
  set η := min 1 (exp ((c - W * Cf) / r1.2 - 1)) with hη
  have η0 : 0 < η := lt_min one_pos (exp_pos _)
  refine ⟨Icc η R ×ˢ Icc η R, fun m hm => ⟨η0.trans_le hm.1.1, η0.trans_le hm.2.1⟩, isCompact_Icc.prod isCompact_Icc, ?_⟩
  rintro ⟨a, b⟩ ⟨ha, hb⟩ hK
  simp only at ha hb
  have s : 0 < a + b := by positivity
  rcases le_or_gt R (a + b) with hN | hN
  · exact hR a b ha hb ⟨by positivity, by rw [div_le_one s]; linarith⟩ hN
  · have h1 : a ≤ R := by linarith
    have h2 : b ≤ R := by linarith
    have hm : min a b < η := by
      by_contra h; push Not at h
      exact hK ⟨⟨h.trans (min_le_left _ _), h1⟩, h.trans (min_le_right _ _), h2⟩
    have m0 : 0 < min a b := lt_min ha hb
    have hm1 : min a b ≤ 1 := hm.le.trans (min_le_left _ _)
    rw [val]
    refine (sum_le_less hw (U := Cf) (D := -log (min a b)) (fun r hr => (Hf r hr a b ha hb h1 h2 hm1).1) m1 (by rw [sub_neg_eq_add]; exact (Hf r1 m1 a b ha hb h1 h2 hm1).2 two)).trans_lt ?_
    have lg : log (min a b) < (c - W * Cf) / r1.2 - 1 := by rw [log_lt_iff_lt_exp m0]; exact hm.trans_le (min_le_right _ _)
    have := mul_lt_mul_of_pos_left lg w1
    rw [mul_sub, mul_div_cancel₀ _ w1.ne'] at this
    linarith

end Surpyval.GammaBetaGompertzBetaWays

#print axioms Surpyval.GammaBetaGompertzBetaWays.beta_ways_out
