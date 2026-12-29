import SurpyvalProofs.GammaDirectThird

/-!
# How fast the second slopes change: unit by unit

Lemma 2 of `docs/proofs/gamma_direct.rst`. In a move from a point by `t ≤ 1 / (500 q)` in a direction of the length 1, `A a² + k b² = 1`, the third slope of the log-likelihood of one unit along the line is at most `1030 q³ R`:

* `third_failed`: for a failure, `R = Π`;
* `third_running_one`: for a unit still running at `c`, `R₁ = E[h] e^{E[Π] / 100}`, the means being those of the law cut off to the ages above `c`;
* `third_running_two`: for the same unit, `R₂ = e^{0.06 / S} / S³` times the integral of `h e^{-P} / N` over the ages up to `c`, `S` its chance to run on so long.

`h = Π³ e^{Π / 100}`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectUnit

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaDirectRunning GammaDirectThird GammaBetaGompertzExists

/-- `h = Π³ e^{Π / 100}`. -/
noncomputable def heavy (κ θ τ : ℝ) : ℝ := size κ θ τ ^ 3 * exp (size κ θ τ / 100)

/-- `R₁ = E[h] e^{E[Π] / 100}`, for a unit running at the log age `q`. -/
noncomputable def rOne (q κ θ : ℝ) : ℝ := mean q (heavy κ θ) κ θ * exp (mean q (size κ θ) κ θ / 100)

/-- `S`, the chance to run on beyond the log age `q`. -/
noncomputable def chance (q κ θ : ℝ) : ℝ := cut q (fun _ => 1) κ θ

/-- `R₂ = e^{0.06 / S} S⁻³ ∫ h e^{-P} / N` over the ages up to that of the unit. -/
noncomputable def rTwo (q κ θ : ℝ) : ℝ := exp (0.06 / chance q κ θ) / chance q κ θ ^ 3 * cutOn (Iic q) (heavy κ θ) κ θ

lemma continuous_size (κ θ : ℝ) : Continuous (size κ θ) := by have := continuous_pOf κ θ; unfold size; fun_prop

lemma continuous_heavy (κ θ : ℝ) : Continuous (heavy κ θ) := by have := continuous_size κ θ; unfold heavy; fun_prop

lemma heavy_pos (κ θ τ : ℝ) : 0 < heavy κ θ τ := by have := size_one κ θ τ; unfold heavy; positivity

/-! ## What has an integral -/

lemma good_cube (κ θ : ℝ) {W : ℝ → ℝ} (hW : Continuous W) {C : ℝ} (h : ∀ τ, |W τ| ≤ C * size κ θ τ ^ 3) : Integrable fun τ => W τ * exp (gOf κ θ τ) := integrable_cut hW h

/-- `h e^g` has an integral: with a share 0.99 of the shape it is at most a number times `(1 + P)³ e^g`. -/
lemma integrable_heavy (κ θ : ℝ) : Integrable fun τ => heavy κ θ τ * exp (gOf κ θ τ) := by
  set κ' := κ + log 0.99 with hκ'
  have e : exp κ' = 0.99 * exp κ := by rw [hκ', exp_add, exp_log (by norm_num)]; ring
  have p' : ∀ τ, pOf κ' θ τ = 0.99 * pOf κ θ τ := fun τ => by unfold pOf; rw [e]; ring
  have i := good_cube κ' θ (W := fun τ => size κ' θ τ ^ 3) (by have := continuous_size κ' θ; fun_prop) (C := 1) fun τ => by
    have := size_one κ' θ τ; rw [abs_of_nonneg (by positivity), one_mul]
  have cg := continuous_gOf κ θ
  have ch := continuous_heavy κ θ
  refine (i.const_mul (exp (0.01) * bigN (exp κ') / bigN (exp κ) / 0.99 ^ 3)).mono' (by fun_prop) (Eventually.of_forall fun τ => ?_)
  have hN := bigN_pos (exp_pos κ)
  have hN' := bigN_pos (exp_pos κ')
  have s1 := size_one κ θ τ
  have pp := pOf_nonneg κ θ τ
  rw [norm_of_nonneg (mul_pos (heavy_pos _ _ _) (exp_pos _)).le]
  have g1 : exp (gOf κ θ τ) = exp (-pOf κ θ τ) / bigN (exp κ) := by unfold gOf; rw [exp_sub, exp_neg (log _), exp_log hN, exp_neg]; field_simp
  have g2 : exp (gOf κ' θ τ) = exp (-(0.99 * pOf κ θ τ)) / bigN (exp κ') := by unfold gOf; rw [exp_sub, exp_neg (log _), exp_log hN', exp_neg, p']; field_simp
  have c : size κ θ τ ^ 3 ≤ size κ' θ τ ^ 3 / 0.99 ^ 3 := by
    rw [← div_pow]
    refine pow_le_pow_left₀ (by linarith) ?_ 3
    rw [le_div_iff₀ (by norm_num)]; unfold size; rw [p']; linarith
  have x : exp (size κ θ τ / 100) * exp (-pOf κ θ τ) = exp 0.01 * exp (-(0.99 * pOf κ θ τ)) := by rw [← exp_add, ← exp_add]; congr 1; unfold size; ring
  rw [g1, g2]; unfold heavy
  calc _ = size κ θ τ ^ 3 * (exp (size κ θ τ / 100) * exp (-pOf κ θ τ)) / bigN (exp κ) := by ring
    _ ≤ size κ' θ τ ^ 3 / 0.99 ^ 3 * (exp 0.01 * exp (-(0.99 * pOf κ θ τ))) / bigN (exp κ) := by rw [x]; gcongr
    _ = _ := by field_simp

lemma integrable_pow (κ θ : ℝ) {m : ℕ} (hm : m ≤ 3) : Integrable fun τ => size κ θ τ ^ m * exp (gOf κ θ τ) := by
  refine good_cube κ θ (by have := continuous_size κ θ; fun_prop) (C := 1) fun τ => ?_
  have := size_one κ θ τ
  rw [abs_of_nonneg (by positivity), one_mul]; exact pow_le_pow_right₀ this hm

lemma integrable_exp_g (κ θ : ℝ) : Integrable fun τ => (1 : ℝ) * exp (gOf κ θ τ) := by simpa using integrable_pow κ θ (m := 0) (by norm_num)

/-! ## Powers of the size -/

/-- Over any ages there is a number `c` with `∫ Π ≤ p c`, `∫ Π² ≤ p c²` and `∫ Π³ = p c³`, `p` being the integral of 1. -/
lemma power_means {s : Set ℝ} (hs : MeasurableSet s) (κ θ : ℝ) (hp : 0 < cutOn s (fun _ => 1) κ θ) : ∃ c, 1 ≤ c ∧ cutOn s (size κ θ) κ θ ≤ cutOn s (fun _ => 1) κ θ * c ∧
    cutOn s (fun τ => size κ θ τ ^ 2) κ θ ≤ cutOn s (fun _ => 1) κ θ * c ^ 2 ∧ cutOn s (fun τ => size κ θ τ ^ 3) κ θ = cutOn s (fun _ => 1) κ θ * c ^ 3 := by
  set p := cutOn s (fun _ => 1) κ θ with hpd
  set I3 := cutOn s (fun τ => size κ θ τ ^ 3) κ θ with hI3
  have i0 := (integrable_exp_g κ θ).integrableOn (s := s)
  have i1 := (integrable_pow κ θ (m := 1) (by norm_num)).integrableOn (s := s)
  have i2 := (integrable_pow κ θ (m := 2) (by norm_num)).integrableOn (s := s)
  have i3 := (integrable_pow κ θ (m := 3) le_rfl).integrableOn (s := s)
  have ge : p ≤ I3 := setIntegral_mono_on i0 i3 hs fun τ _ => mul_le_mul_of_nonneg_right (one_le_pow₀ (size_one κ θ τ)) (exp_pos _).le
  set c := (I3 / p) ^ ((1 : ℝ) / 3) with hc
  have r1 : 1 ≤ I3 / p := by rw [le_div_iff₀ hp]; linarith
  have c1 : 1 ≤ c := one_le_rpow r1 (by norm_num)
  have c3 : c ^ 3 = I3 / p := by
    rw [hc, ← rpow_natCast, ← rpow_mul (by linarith)]; norm_num
  have c0 : 0 < c := by linarith
  have e3 : I3 = p * c ^ 3 := by rw [c3]; field_simp
  refine ⟨c, c1, ?_, ?_, e3⟩
  · have m : cutOn s (size κ θ) κ θ ≤ ∫ τ in s, (1 / (3 * c ^ 2) * (size κ θ τ ^ 3 * exp (gOf κ θ τ)) + 2 * c / 3 * (1 * exp (gOf κ θ τ))) := by
      refine setIntegral_mono_on (by simpa using i1) ((i3.const_mul _).add (i0.const_mul _)) hs fun τ _ => ?_
      have x := size_one κ θ τ
      have key : size κ θ τ ≤ 1 / (3 * c ^ 2) * size κ θ τ ^ 3 + 2 * c / 3 := by
        rw [← sub_nonneg]
        have : 1 / (3 * c ^ 2) * size κ θ τ ^ 3 + 2 * c / 3 - size κ θ τ = (size κ θ τ - c) ^ 2 * (size κ θ τ + 2 * c) / (3 * c ^ 2) := by field_simp; ring
        rw [this]; positivity
      have := mul_le_mul_of_nonneg_right key (exp_pos (gOf κ θ τ)).le
      linarith
    rw [integral_add (i3.const_mul _) (i0.const_mul _), integral_const_mul, integral_const_mul] at m
    have : 1 / (3 * c ^ 2) * I3 + 2 * c / 3 * p = p * c := by rw [e3]; field_simp; ring
    exact m.trans_eq this
  · have m : cutOn s (fun τ => size κ θ τ ^ 2) κ θ ≤ ∫ τ in s, (2 / (3 * c) * (size κ θ τ ^ 3 * exp (gOf κ θ τ)) + c ^ 2 / 3 * (1 * exp (gOf κ θ τ))) := by
      refine setIntegral_mono_on i2 ((i3.const_mul _).add (i0.const_mul _)) hs fun τ _ => ?_
      have x := size_one κ θ τ
      have key : size κ θ τ ^ 2 ≤ 2 / (3 * c) * size κ θ τ ^ 3 + c ^ 2 / 3 := by
        rw [← sub_nonneg]
        have : 2 / (3 * c) * size κ θ τ ^ 3 + c ^ 2 / 3 - size κ θ τ ^ 2 = (size κ θ τ - c) ^ 2 * (2 * size κ θ τ + c) / (3 * c) := by field_simp; ring
        rw [this]; positivity
      have := mul_le_mul_of_nonneg_right key (exp_pos (gOf κ θ τ)).le
      linarith
    rw [integral_add (i3.const_mul _) (i0.const_mul _), integral_const_mul, integral_const_mul] at m
    have : 2 / (3 * c) * I3 + c ^ 2 / 3 * p = p * c ^ 2 := by rw [e3]; field_simp; ring
    exact m.trans_eq this

/-- An integral of a function that is at most `K Πᵐ` in size. -/
lemma cutOn_abs {s : Set ℝ} {κ θ K : ℝ} {W : ℝ → ℝ} {m : ℕ} (hm : m ≤ 3) (h : ∀ τ, |W τ| ≤ K * size κ θ τ ^ m) :
    |cutOn s W κ θ| ≤ K * cutOn s (fun τ => size κ θ τ ^ m) κ θ := by
  have i := ((integrable_pow κ θ hm).const_mul K).integrableOn (s := s)
  have n := norm_integral_le_of_norm_le (f := fun τ => W τ * exp (gOf κ θ τ)) (g := fun τ => K * (size κ θ τ ^ m * exp (gOf κ θ τ))) (μ := volume.restrict s) i
    (Eventually.of_forall fun τ => by
      rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (h τ) (exp_pos _).le)
  rw [integral_const_mul] at n
  exact n

/-! ## The law on the way -/

lemma logN_near (x y : ℝ) : |log (bigN (exp x)) - log (bigN (exp y))| ≤ |x - y| := by
  have := (convex_univ (𝕜 := ℝ) (E := ℝ)).norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun x => log (bigN (exp x))) (f' := fun x => -beta (exp x)) (C := 1) (fun x _ => (hasDerivAt_logN x).hasDerivWithinAt)
    (fun x _ => by obtain ⟨h1, h2⟩ := beta_bounds (exp_pos x); rw [norm_neg, norm_eq_abs, abs_of_pos (by linarith)]; exact h2.le) (mem_univ y) (mem_univ x)
  simpa using this

section Way

variable {κ θ a b t : ℝ}

/-- `e^g` changes by at most a factor `1.003 e^{Π / 100}`. -/
lemma law_moves (h : Way κ a b t) (θ τ : ℝ) : exp (gOf (κ + t * a) (θ + t * b) τ) ≤ 1.003 * (exp (size κ θ τ / 100) * exp (gOf κ θ τ)) ∧
    exp (-(size κ θ τ / 100)) * exp (gOf κ θ τ) ≤ 1.003 * exp (gOf (κ + t * a) (θ + t * b) τ) := by
  obtain ⟨-, -, m⟩ := size_moves h θ τ
  have m := abs_le.1 m
  have k := (way_k h).2.2
  have n := logN_near (κ + t * a) κ
  rw [add_sub_cancel_left] at n
  have n := abs_le.1 (n.trans k)
  have up : exp 0.0029 ≤ (1.003 : ℝ) := by
    have e1 := add_one_le_exp (-(0.0029 : ℝ))
    have e2 : exp (0.0029 : ℝ) * exp (-0.0029) = 1 := by rw [← exp_add]; simp
    have e3 := exp_pos (0.0029 : ℝ)
    nlinarith
  constructor
  · calc _ ≤ exp (0.0029 + (size κ θ τ / 100 + gOf κ θ τ)) := exp_le_exp.2 (by unfold gOf; linarith)
      _ = exp 0.0029 * (exp (size κ θ τ / 100) * exp (gOf κ θ τ)) := by rw [exp_add, exp_add]
      _ ≤ _ := by gcongr
  · calc _ = exp (-(size κ θ τ / 100) + gOf κ θ τ) := by rw [exp_add]
      _ ≤ exp (0.0029 + gOf (κ + t * a) (θ + t * b) τ) := exp_le_exp.2 (by unfold gOf; linarith)
      _ = exp 0.0029 * exp (gOf (κ + t * a) (θ + t * b) τ) := by rw [exp_add]
      _ ≤ _ := by gcongr

/-- `∫ Π³` on the way is at most `1.029 ∫ h`. -/
lemma cube_moves (h : Way κ a b t) (θ : ℝ) {s : Set ℝ} (hs : MeasurableSet s) :
    cutOn s (fun τ => size (κ + t * a) (θ + t * b) τ ^ 3) (κ + t * a) (θ + t * b) ≤ 1.029 * cutOn s (heavy κ θ) κ θ := by
  unfold cutOn
  rw [← integral_const_mul]
  refine setIntegral_mono_on (integrable_pow _ _ le_rfl).integrableOn ((integrable_heavy κ θ).const_mul _).integrableOn hs fun τ _ => ?_
  have s1 := (size_moves h θ τ).1
  have s0 := size_one (κ + t * a) (θ + t * b) τ
  have l := (law_moves h θ τ).1
  have p := size_one κ θ τ
  have c : size (κ + t * a) (θ + t * b) τ ^ 3 ≤ 1.0258 * size κ θ τ ^ 3 := by
    calc _ ≤ (1.0085 * size κ θ τ) ^ 3 := pow_le_pow_left₀ (by linarith) s1 3
      _ = 1.0085 ^ 3 * size κ θ τ ^ 3 := by ring
      _ ≤ _ := by gcongr; norm_num
  calc _ ≤ 1.0258 * size κ θ τ ^ 3 * (1.003 * (exp (size κ θ τ / 100) * exp (gOf κ θ τ))) := mul_le_mul c l (exp_pos _).le (by positivity)
    _ = 1.0258 * 1.003 * (heavy κ θ τ * exp (gOf κ θ τ)) := by unfold heavy; ring
    _ ≤ _ := by have := mul_pos (heavy_pos κ θ τ) (exp_pos (gOf κ θ τ)); nlinarith

/-- The chance to run on is on the way at least `S e^{-E[Π] / 100} / 1.003` (Jensen). -/
lemma chance_moves (h : Way κ a b t) (q θ : ℝ) : chance q κ θ * exp (-(mean q (size κ θ) κ θ / 100)) ≤ 1.003 * chance q (κ + t * a) (θ + t * b) := by
  set E := mean q (size κ θ) κ θ with hE
  have p := cut_pos q κ θ
  have i0 := (integrable_exp_g κ θ).integrableOn (s := Ioi q)
  have i1 := (integrable_pow κ θ (m := 1) (by norm_num)).integrableOn (s := Ioi q)
  have i1' : IntegrableOn (fun τ => size κ θ τ * exp (gOf κ θ τ)) (Ioi q) := by simpa using i1
  have m : (∫ τ in Ioi q, exp (-(E / 100)) * ((1 + E / 100) * (1 * exp (gOf κ θ τ)) - 1 / 100 * (size κ θ τ * exp (gOf κ θ τ)))) ≤ ∫ τ in Ioi q, 1.003 * (1 * exp (gOf (κ + t * a) (θ + t * b) τ)) := by
    refine setIntegral_mono_on (((i0.const_mul _).sub (i1'.const_mul _)).const_mul _) ((integrable_exp_g _ _).const_mul _).integrableOn measurableSet_Ioi fun τ _ => ?_
    have l := (law_moves h θ τ).2
    refine le_trans ?_ (l.trans_eq (by ring))
    have j : exp (-(E / 100)) * (1 + E / 100 - size κ θ τ / 100) ≤ exp (-(size κ θ τ / 100)) := by
      have e : exp (-(size κ θ τ / 100)) = exp (-(E / 100)) * exp (E / 100 - size κ θ τ / 100) := by rw [← exp_add]; congr 1; ring
      rw [e]; exact mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp (E / 100 - size κ θ τ / 100)]) (exp_pos _).le
    have := mul_le_mul_of_nonneg_right j (exp_pos (gOf κ θ τ)).le
    linarith
  rw [integral_const_mul (exp (-(E / 100))), integral_const_mul 1.003, integral_sub (i0.const_mul _) (i1'.const_mul _), integral_const_mul (1 + E / 100), integral_const_mul (1 / 100)] at m
  have eE : (∫ τ in Ioi q, size κ θ τ * exp (gOf κ θ τ)) = E * cut q (fun _ => 1) κ θ := by rw [hE]; unfold mean; rw [div_mul_cancel₀ _ p.ne']; rfl
  rw [eE] at m
  have c0 : (∫ τ in Ioi q, (1 : ℝ) * exp (gOf κ θ τ)) = chance q κ θ := rfl
  have c1 : (∫ τ in Ioi q, (1 : ℝ) * exp (gOf (κ + t * a) (θ + t * b) τ)) = chance q (κ + t * a) (θ + t * b) := rfl
  have c2 : cut q (fun _ => 1) κ θ = chance q κ θ := rfl
  rw [c0, c1, c2] at m
  linarith

/-- **Lemma 2** of gamma_direct.rst for a failure. -/
theorem third_failed (h : Way κ a b t) (θ τ : ℝ) : |gThree a b (κ + t * a) (θ + t * b) τ| ≤ 1030 * reach κ ^ 3 * size κ θ τ := by
  have s := (slopes_on_the_way h (θ + t * b) τ).2.2
  have m := (size_moves h θ τ).1
  have q := reach_one κ
  have p := size_one κ θ τ
  calc _ ≤ 40 * reach κ ^ 3 * size (κ + t * a) (θ + t * b) τ := s
    _ ≤ 40 * reach κ ^ 3 * (1.0085 * size κ θ τ) := by gcongr
    _ ≤ _ := by have : 0 < reach κ ^ 3 * size κ θ τ := by positivity
                nlinarith

/-! ## A running unit, with `R₁` -/

/-- **Lemma 2** of gamma_direct.rst for a unit still running, with `R₁`. -/
theorem third_running_one (h : Way κ a b t) (q θ : ℝ) : |runThree q a b (κ + t * a) (θ + t * b)| ≤ 1030 * reach κ ^ 3 * rOne q κ θ := by
  set κ' := κ + t * a with hκ'
  set θ' := θ + t * b with hθ'
  have r1 := reach_one κ
  set r := reach κ with hr
  have p := cut_pos q κ' θ'
  obtain ⟨c, c1, m1, m2, m3⟩ := power_means (s := Ioi q) measurableSet_Ioi κ' θ' p
  have pp : cutOn (Ioi q) (fun _ => 1) κ' θ' = cut q (fun _ => 1) κ' θ' := rfl
  rw [pp] at m1 m2 m3
  -- means of what is at most a power of the size
  have by3 : ∀ {W : ℝ → ℝ} {K : ℝ}, 0 ≤ K → Continuous W → (∀ τ, |W τ| ≤ K * size κ' θ' τ ^ 3) → |mean q W κ' θ'| ≤ K * c ^ 3 := fun {W K} hK hW hh => by
    have := cutOn_abs (s := Ioi q) le_rfl hh
    rw [m3] at this
    unfold mean; rw [abs_div, abs_of_pos p, div_le_iff₀ p]; exact this.trans_eq (by ring)
  have by2 : ∀ {W : ℝ → ℝ} {K : ℝ}, 0 ≤ K → Continuous W → (∀ τ, |W τ| ≤ K * size κ' θ' τ ^ 2) → |mean q W κ' θ'| ≤ K * c ^ 2 := fun {W K} hK hW hh => by
    have := (cutOn_abs (s := Ioi q) (by norm_num) hh).trans (mul_le_mul_of_nonneg_left m2 hK)
    unfold mean; rw [abs_div, abs_of_pos p, div_le_iff₀ p]; exact this.trans_eq (by ring)
  have by1 : ∀ {W : ℝ → ℝ} {K : ℝ}, 0 ≤ K → Continuous W → (∀ τ, |W τ| ≤ K * size κ' θ' τ) → |mean q W κ' θ'| ≤ K * c := fun {W K} hK hW hh => by
    have := cutOn_abs (s := Ioi q) (by norm_num : 1 ≤ 3) (by simpa using hh)
    simp only [pow_one] at this
    have := this.trans (mul_le_mul_of_nonneg_left m1 hK)
    unfold mean; rw [abs_div, abs_of_pos p, div_le_iff₀ p]; exact this.trans_eq (by ring)
  have s1 := size_one κ' θ'
  have sl := fun τ => slopes_on_the_way h θ' τ
  have cg1 := continuous_gOne a b κ' θ'
  have cg2 := continuous_gTwo a b κ' θ'
  have cg3 := continuous_gThree a b κ' θ'
  have r0 : 0 ≤ r := by linarith
  have cc2 : c ≤ c ^ 3 := le_self_pow₀ c1 (by norm_num)
  have cc3 : c ^ 2 ≤ c ^ 3 := pow_le_pow_right₀ c1 (by norm_num)
  have x1 : |mean q (gOne a b κ' θ') κ' θ'| ≤ 4.2 * r * c := by1 (by positivity) cg1 fun τ => (sl τ).1
  have x2 : |mean q (gTwo a b κ' θ') κ' θ'| ≤ 14 * r ^ 2 * c := by1 (by positivity) cg2 fun τ => (sl τ).2.1
  have x3 : |mean q (gThree a b κ' θ') κ' θ'| ≤ 40 * r ^ 3 * c := by1 (by positivity) cg3 fun τ => (sl τ).2.2
  have x4 : |mean q (fun τ => gOne a b κ' θ' τ * gTwo a b κ' θ' τ) κ' θ'| ≤ 58.8 * r ^ 3 * c ^ 2 := by2 (by positivity) (cg1.mul cg2) fun τ => by
    rw [abs_mul]
    refine (mul_le_mul (sl τ).1 (sl τ).2.1 (abs_nonneg _) (by have := s1 τ; positivity)).trans (le_of_eq ?_)
    ring
  have x5 : |mean q (fun τ => (gOne a b κ' θ' τ - mean q (gOne a b κ' θ') κ' θ') ^ 3) κ' θ'| ≤ 593 * r ^ 3 * c ^ 3 := by
    set m := mean q (gOne a b κ' θ') κ' θ' with hm
    -- `|x - m|³ ≤ (4.2 r)³ 4 (Π³ + c³)`
    have k : ∀ τ, |(gOne a b κ' θ' τ - m) ^ 3| ≤ 296.4 * r ^ 3 * size κ' θ' τ ^ 3 + 296.4 * r ^ 3 * c ^ 3 := fun τ => by
      have b1 : |gOne a b κ' θ' τ - m| ≤ 4.2 * r * (size κ' θ' τ + c) := (abs_sub _ _).trans (by linarith [(sl τ).1])
      rw [abs_pow]
      have b2 := pow_le_pow_left₀ (abs_nonneg _) b1 3
      have b3 : (size κ' θ' τ + c) ^ 3 ≤ 4 * (size κ' θ' τ ^ 3 + c ^ 3) := by
        have : 4 * (size κ' θ' τ ^ 3 + c ^ 3) - (size κ' θ' τ + c) ^ 3 = 3 * (size κ' θ' τ + c) * (size κ' θ' τ - c) ^ 2 := by ring
        have : 0 ≤ 3 * (size κ' θ' τ + c) * (size κ' θ' τ - c) ^ 2 := by have := s1 τ; positivity
        linarith
      calc _ ≤ (4.2 * r * (size κ' θ' τ + c)) ^ 3 := b2
        _ = 74.088 * r ^ 3 * (size κ' θ' τ + c) ^ 3 := by ring
        _ ≤ 74.088 * r ^ 3 * (4 * (size κ' θ' τ ^ 3 + c ^ 3)) := by gcongr
        _ ≤ _ := by have : 0 ≤ r ^ 3 * (size κ' θ' τ ^ 3 + c ^ 3) := by have := s1 τ; positivity
                    linarith
    have gd : Good κ' θ' fun τ => size κ' θ' τ ^ 3 := ⟨by have := continuous_size κ' θ'; fun_prop, 1, fun τ => by have := s1 τ; rw [abs_of_nonneg (by positivity), one_mul]; rfl⟩
    have mc : mean q (fun τ => size κ' θ' τ ^ 3) κ' θ' = c ^ 3 := by
      unfold mean; rw [div_eq_iff p.ne']; exact m3.trans (mul_comm _ _)
    have up : Good κ' θ' fun τ => 296.4 * r ^ 3 * size κ' θ' τ ^ 3 + 296.4 * r ^ 3 * c ^ 3 := (gd.smul _).add (good_const _)
    have cV : Continuous fun τ => (gOne a b κ' θ' τ - m) ^ 3 := (cg1.sub continuous_const).pow 3
    have gV : Good κ' θ' fun τ => (gOne a b κ' θ' τ - m) ^ 3 := ⟨cV, 296.4 * r ^ 3 + 296.4 * r ^ 3 * c ^ 3, fun τ => (k τ).trans (by
      have : 1 ≤ (1 + pOf κ' θ' τ) ^ 3 := one_le_pow₀ (s1 τ)
      have q1 : 0 ≤ 296.4 * r ^ 3 * c ^ 3 := by positivity
      have q2 := mul_le_mul_of_nonneg_left this q1
      unfold size; linarith)⟩
    have mu : mean q (fun τ => 296.4 * r ^ 3 * size κ' θ' τ ^ 3 + 296.4 * r ^ 3 * c ^ 3) κ' θ' = 592.8 * r ^ 3 * c ^ 3 := by rw [mean_add (gd.smul _) (good_const _), mean_smul, mean_const, mc]; ring
    have q0 : 0 ≤ r ^ 3 * c ^ 3 := by positivity
    rw [abs_le]
    constructor
    · have := mean_mono (q := q) (up.smul (-1)) gV fun τ _ => by have := (abs_le.1 (k τ)).1; linarith
      rw [mean_smul, mu] at this; linarith
    · have := mean_mono (q := q) gV up fun τ _ => (abs_le.1 (k τ)).2
      rw [mu] at this; linarith
  -- all together
  have total : |runThree q a b κ' θ'| ≤ 986 * r ^ 3 * c ^ 3 := by
    unfold runThree; rw [mean_cross]
    have y1 : |mean q (gOne a b κ' θ') κ' θ' * mean q (gTwo a b κ' θ') κ' θ'| ≤ 58.8 * r ^ 3 * c ^ 2 := by
      rw [abs_mul]; exact (mul_le_mul x1 x2 (abs_nonneg _) (by positivity)).trans (le_of_eq (by ring))
    have y2 : |3 * (mean q (fun τ => gOne a b κ' θ' τ * gTwo a b κ' θ' τ) κ' θ' - mean q (gOne a b κ' θ') κ' θ' * mean q (gTwo a b κ' θ') κ' θ')| ≤ 3 * (58.8 * r ^ 3 * c ^ 2 + 58.8 * r ^ 3 * c ^ 2) := by
      rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
      exact mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add x4 y1)) (by norm_num)
    refine (abs_add_le _ _).trans ?_
    have y3 := abs_add_le (mean q (gThree a b κ' θ') κ' θ') (3 * (mean q (fun τ => gOne a b κ' θ' τ * gTwo a b κ' θ' τ) κ' θ' - mean q (gOne a b κ' θ') κ' θ' * mean q (gTwo a b κ' θ') κ' θ'))
    have z1 := mul_le_mul_of_nonneg_left cc2 (by positivity : 0 ≤ r ^ 3)
    have z2 := mul_le_mul_of_nonneg_left cc3 (by positivity : 0 ≤ r ^ 3)
    have z3 : 0 ≤ r ^ 3 * c ^ 3 := by positivity
    linarith
  -- `c³ ≤ 1.0321 R₁`
  have cb : c ^ 3 ≤ 1.0321 * rOne q κ θ := by
    have n1 := cube_moves h θ (s := Ioi q) measurableSet_Ioi
    have n2 := chance_moves h q θ
    rw [← hκ', ← hθ'] at n1 n2
    have p0 := cut_pos q κ θ
    have m3' : cutOn (Ioi q) (fun τ => size κ' θ' τ ^ 3) κ' θ' = chance q κ' θ' * c ^ 3 := m3
    rw [m3'] at n1
    set E := mean q (size κ θ) κ θ with hE
    have eR : cutOn (Ioi q) (heavy κ θ) κ θ = mean q (heavy κ θ) κ θ * chance q κ θ := by unfold mean chance; rw [div_mul_cancel₀ _ p0.ne']; rfl
    rw [eR] at n1
    have hS : 0 < chance q κ θ := p0
    have hE' : exp (E / 100) * exp (-(E / 100)) = 1 := by rw [← exp_add]; simp
    have eE := exp_pos (E / 100)
    have c30 : 0 < c ^ 3 := by positivity
    -- multiply the second by `c³ e^{E/100}`
    have n3 := mul_le_mul_of_nonneg_right n2 (by positivity : 0 ≤ c ^ 3 * exp (E / 100))
    have n4 : chance q κ θ * c ^ 3 ≤ 1.003 * (1.029 * (mean q (heavy κ θ) κ θ * chance q κ θ)) * exp (E / 100) := by
      calc _ = chance q κ θ * exp (-(E / 100)) * (c ^ 3 * exp (E / 100)) := by linear_combination (-(chance q κ θ * c ^ 3)) * hE'
        _ ≤ 1.003 * (chance q κ' θ' * c ^ 3) * exp (E / 100) := n3.trans_eq (by ring)
        _ ≤ _ := by gcongr
    have n5 : chance q κ θ * c ^ 3 ≤ chance q κ θ * (1.0321 * rOne q κ θ) := by
      refine n4.trans ?_
      have : 0 ≤ mean q (heavy κ θ) κ θ := div_nonneg (integral_nonneg fun τ => (mul_pos (heavy_pos κ θ τ) (exp_pos _)).le) p0.le
      have : 0 ≤ mean q (heavy κ θ) κ θ * chance q κ θ * exp (E / 100) := by positivity
      unfold rOne; rw [← hE]; linarith
    exact le_of_mul_le_mul_left n5 hS
  have R0 : 0 ≤ rOne q κ θ := by
    have : 0 ≤ c ^ 3 := by positivity
    linarith
  calc _ ≤ 986 * r ^ 3 * c ^ 3 := total
    _ ≤ 986 * r ^ 3 * (1.0321 * rOne q κ θ) := by gcongr
    _ ≤ _ := by have : 0 ≤ r ^ 3 * rOne q κ θ := by positivity
                linarith

end Way

/-! ## A running unit, with `R₂` -/

/-- Over all ages `e^g` has the integral 1. -/
lemma whole_one (κ θ : ℝ) : cutOn univ (fun _ => 1) κ θ = 1 := by
  have hk := exp_pos κ
  have e : ∀ τ, (1 : ℝ) * exp (gOf κ θ τ) = core (exp κ) (τ - θ) / bigN (exp κ) := fun τ => by
    unfold gOf core pOf; rw [one_mul, exp_sub, exp_neg (log _), exp_log (bigN_pos hk), exp_neg]; field_simp
  unfold cutOn
  rw [setIntegral_univ]
  simp only [e]
  rw [integral_div, integral_sub_right_eq_self (core (exp κ)) θ, integral_core hk, div_self (bigN_pos hk).ne']

lemma split_whole (q κ θ : ℝ) {W : ℝ → ℝ} (h : Integrable fun τ => W τ * exp (gOf κ θ τ)) : cutOn (Iic q) W κ θ + cut q W κ θ = cutOn univ W κ θ := by
  have := integral_add_compl (s := Iic q) measurableSet_Iic h
  rw [compl_Iic] at this
  unfold cutOn cut; rw [this, setIntegral_univ]

/-- So the integrals of what its slopes bring down are 0. -/
lemma whole_zero (a b κ θ : ℝ) : cutOn univ (gOne a b κ θ) κ θ = 0 ∧ cutOn univ (fun τ => gTwo a b κ θ τ + gOne a b κ θ τ * gOne a b κ θ τ) κ θ = 0 ∧
    cutOn univ (fun τ => gThree a b κ θ τ + 3 * (gOne a b κ θ τ * gTwo a b κ θ τ) + gOne a b κ θ τ ^ 3) κ θ = 0 := by
  have flat : ∀ {f : ℝ → ℝ} {c y t : ℝ}, HasDerivAt f y t → (∀ t, f t = c) → y = 0 := fun {f c y t} d hc => d.unique ((hasDerivAt_const t c).congr_of_eventuallyEq (Eventually.of_forall hc))
  have z1 : ∀ t, cutOn univ (gOne a b (κ + t * a) (θ + t * b)) (κ + t * a) (θ + t * b) = 0 := fun t => flat (cutOn_one κ θ a b univ t) fun t => whole_one _ _
  have z2 : ∀ t, cutOn univ (fun τ => gTwo a b (κ + t * a) (θ + t * b) τ + gOne a b (κ + t * a) (θ + t * b) τ * gOne a b (κ + t * a) (θ + t * b) τ) (κ + t * a) (θ + t * b) = 0 := fun t =>
    flat (cutOn_two κ θ a b univ t) z1
  have z3 := flat (cutOn_three κ θ a b univ 0) z2
  have y1 := z1 0
  have y2 := z2 0
  simp only [zero_mul, add_zero] at y1 y2 z3
  exact ⟨y1, y2, z3⟩

/-- The mean of `Π` beyond the age is at most `2 / S`. -/
lemma mean_size_le (q κ θ : ℝ) : mean q (size κ θ) κ θ ≤ 2 / chance q κ θ := by
  have i1 : Integrable fun τ => size κ θ τ * exp (gOf κ θ τ) := by simpa using integrable_pow κ θ (m := 1) (by norm_num)
  have i0 := integrable_exp_g κ θ
  have sp := split_whole q κ θ i1
  have lo : 0 ≤ cutOn (Iic q) (size κ θ) κ θ := integral_nonneg fun τ => (mul_pos (by linarith [size_one κ θ τ]) (exp_pos _)).le
  -- `E[P] = β` over all ages
  have z := (whole_zero 1 0 κ θ).1
  have w : cutOn univ (size κ θ) κ θ = 1 + beta (exp κ) := by
    have e : cutOn univ (gOne 1 0 κ θ) κ θ = (1 + beta (exp κ)) * cutOn univ (fun _ => 1) κ θ - cutOn univ (size κ θ) κ θ := by
      unfold cutOn; rw [← integral_const_mul, ← integral_sub (i0.const_mul _).integrableOn i1.integrableOn]
      refine integral_congr_ae (Eventually.of_forall fun τ => ?_)
      simp only; unfold gOne size; ring
    rw [z, whole_one] at e; linarith
  have b := (beta_bounds (exp_pos κ)).2
  unfold mean chance
  exact div_le_div_of_nonneg_right (by have : cut q (size κ θ) κ θ ≤ 1 + beta (exp κ) := by linarith
                                       linarith) (cut_pos q κ θ).le

/-- The third slope of a running unit in the integrals beyond its age. -/
lemma runThree_cut (q a b κ θ : ℝ) : runThree q a b κ θ =
    cut q (fun τ => gThree a b κ θ τ + 3 * (gOne a b κ θ τ * gTwo a b κ θ τ) + gOne a b κ θ τ ^ 3) κ θ / chance q κ θ -
      3 * cut q (gOne a b κ θ) κ θ * cut q (fun τ => gTwo a b κ θ τ + gOne a b κ θ τ * gOne a b κ θ τ) κ θ / chance q κ θ ^ 2 + 2 * cut q (gOne a b κ θ) κ θ ^ 3 / chance q κ θ ^ 3 := by
  obtain ⟨h1, h2, h3, h11, h12, h111⟩ := good_slopes a b κ θ
  have e3 : mean q (fun τ => gThree a b κ θ τ + 3 * (gOne a b κ θ τ * gTwo a b κ θ τ) + gOne a b κ θ τ ^ 3) κ θ =
      mean q (gThree a b κ θ) κ θ + 3 * mean q (fun τ => gOne a b κ θ τ * gTwo a b κ θ τ) κ θ + mean q (fun τ => gOne a b κ θ τ ^ 3) κ θ := by
    rw [mean_add (h3.add (h12.smul _)) h111, mean_add h3 (h12.smul _), mean_smul]
  have e2 : mean q (fun τ => gTwo a b κ θ τ + gOne a b κ θ τ * gOne a b κ θ τ) κ θ = mean q (gTwo a b κ θ) κ θ + mean q (fun τ => gOne a b κ θ τ ^ 2) κ θ := by
    rw [← mean_add h2 h11]; congr 1; funext τ; ring
  have f3 : cut q (fun τ => gThree a b κ θ τ + 3 * (gOne a b κ θ τ * gTwo a b κ θ τ) + gOne a b κ θ τ ^ 3) κ θ / chance q κ θ = _ := e3
  have f2 : cut q (fun τ => gTwo a b κ θ τ + gOne a b κ θ τ * gOne a b κ θ τ) κ θ / chance q κ θ = _ := e2
  have f1 : cut q (gOne a b κ θ) κ θ / chance q κ θ = mean q (gOne a b κ θ) κ θ := rfl
  have g2 : ∀ x y z : ℝ, 3 * x * y / z ^ 2 = 3 * (x / z) * (y / z) := fun x y z => by ring
  have g3 : ∀ x z : ℝ, 2 * x ^ 3 / z ^ 3 = 2 * (x / z) ^ 3 := fun x z => by ring
  rw [g2, g3, f3, f2, f1]
  unfold runThree; rw [mean_cross, mean_cube]; ring

section Way

variable {κ θ a b t : ℝ}

/-- **Lemma 2** of gamma_direct.rst for a unit still running, with `R₂`. -/
theorem third_running_two (h : Way κ a b t) (q θ : ℝ) : |runThree q a b (κ + t * a) (θ + t * b)| ≤ 1030 * reach κ ^ 3 * rTwo q κ θ := by
  -- the chance, and the integral of `h` before the age
  have n1 := cube_moves h θ (s := Iic q) measurableSet_Iic
  have n2 := chance_moves h q θ
  have n3 := mean_size_le q κ θ
  have sl := fun τ => slopes_on_the_way h (θ + t * b) τ
  have r1 := reach_one κ
  set κ' := κ + t * a with hκ'
  set θ' := θ + t * b with hθ'
  set r := reach κ with hr
  have r0 : 0 ≤ r := by linarith
  have hS : 0 < chance q κ θ := cut_pos q κ θ
  have hS' : 0 < chance q κ' θ' := cut_pos q κ' θ'
  set B := cutOn (Iic q) (heavy κ θ) κ θ with hB
  have s1 := size_one κ' θ'
  have cg1 := continuous_gOne a b κ' θ'
  have cg2 := continuous_gTwo a b κ' θ'
  obtain ⟨h1, h2, h3, h11, h12, h111⟩ := good_slopes a b κ' θ'
  -- before the age
  have hp : 0 < cutOn (Iic q) (fun _ => 1) κ' θ' := by
    unfold cutOn
    rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => by positivity) (integrable_exp_g _ _).integrableOn]
    have : Function.support (fun τ => (1 : ℝ) * exp (gOf κ' θ' τ)) ∩ Iic q = Iic q := inter_eq_right.2 fun t _ => by simp
    rw [this]; simp
  have sp := split_whole q κ' θ' (W := fun _ => 1) (integrable_exp_g _ _)
  rw [whole_one] at sp
  have S1 : chance q κ' θ' ≤ 1 := by unfold chance; linarith
  have p1 : cutOn (Iic q) (fun _ => 1) κ' θ' ≤ 1 := by
    have : 0 < cut q (fun _ => 1) κ' θ' := hS'
    linarith
  obtain ⟨c, c1, m1, m2, m3⟩ := power_means (s := Iic q) measurableSet_Iic κ' θ' hp
  set p := cutOn (Iic q) (fun _ => 1) κ' θ' with hpd
  set I := cutOn (Iic q) (fun τ => size κ' θ' τ ^ 3) κ' θ' with hI
  have I0 : 0 ≤ I := by rw [m3]; positivity
  -- the three integrals beyond the age are minus those before it
  obtain ⟨z1, z2, z3⟩ := whole_zero a b κ' θ'
  have w1 := split_whole q κ' θ' h1.int
  have g2' : Good κ' θ' fun τ => gTwo a b κ' θ' τ + gOne a b κ' θ' τ * gOne a b κ' θ' τ := by
    have := h2.add h11
    simpa only [pow_two] using this
  have w2 := split_whole q κ' θ' g2'.int
  have w3 := split_whole q κ' θ' ((h3.add (h12.smul 3)).add h111).int
  rw [z1] at w1; rw [z2] at w2; rw [z3] at w3
  have b1 : |cut q (gOne a b κ' θ') κ' θ'| ≤ 4.2 * r * (p * c) := by
    have e : cut q (gOne a b κ' θ') κ' θ' = -cutOn (Iic q) (gOne a b κ' θ') κ' θ' := by linarith
    rw [e, abs_neg]
    have := cutOn_abs (s := Iic q) (m := 1) (by norm_num) (W := gOne a b κ' θ') (K := 4.2 * r) (κ := κ') (θ := θ') fun τ => by simpa using (sl τ).1
    simp only [pow_one] at this
    exact this.trans (mul_le_mul_of_nonneg_left m1 (by positivity))
  have b2 : |cut q (fun τ => gTwo a b κ' θ' τ + gOne a b κ' θ' τ * gOne a b κ' θ' τ) κ' θ'| ≤ 31.7 * r ^ 2 * (p * c ^ 2) := by
    have e : cut q (fun τ => gTwo a b κ' θ' τ + gOne a b κ' θ' τ * gOne a b κ' θ' τ) κ' θ' = -cutOn (Iic q) (fun τ => gTwo a b κ' θ' τ + gOne a b κ' θ' τ * gOne a b κ' θ' τ) κ' θ' := by linarith
    rw [e, abs_neg]
    refine (cutOn_abs (s := Iic q) (m := 2) (by norm_num) (K := 31.7 * r ^ 2) fun τ => ?_).trans (mul_le_mul_of_nonneg_left m2 (by positivity))
    have x := s1 τ
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have y1 := mul_le_mul (sl τ).1 (sl τ).1 (abs_nonneg _) (by positivity)
    have y2 : 14 * r ^ 2 * size κ' θ' τ ≤ 14 * r ^ 2 * size κ' θ' τ ^ 2 := mul_le_mul_of_nonneg_left (le_self_pow₀ x (by norm_num)) (by positivity)
    have y3 : 0 ≤ r ^ 2 * size κ' θ' τ ^ 2 := by positivity
    linarith [(sl τ).2.1]
  have b3 : |cut q (fun τ => gThree a b κ' θ' τ + 3 * (gOne a b κ' θ' τ * gTwo a b κ' θ' τ) + gOne a b κ' θ' τ ^ 3) κ' θ'| ≤ 291 * r ^ 3 * I := by
    have e : cut q (fun τ => gThree a b κ' θ' τ + 3 * (gOne a b κ' θ' τ * gTwo a b κ' θ' τ) + gOne a b κ' θ' τ ^ 3) κ' θ' =
        -cutOn (Iic q) (fun τ => gThree a b κ' θ' τ + 3 * (gOne a b κ' θ' τ * gTwo a b κ' θ' τ) + gOne a b κ' θ' τ ^ 3) κ' θ' := by linarith
    rw [e, abs_neg]
    refine cutOn_abs (s := Iic q) (m := 3) le_rfl (K := 291 * r ^ 3) fun τ => ?_
    have x := s1 τ
    refine (abs_add_le _ _).trans ((add_le_add_left (abs_add_le _ _) _).trans ?_)
    rw [abs_mul, abs_mul, abs_pow, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
    have y1 := mul_le_mul (sl τ).1 (sl τ).2.1 (abs_nonneg _) (by positivity)
    have y2 : r ^ 3 * size κ' θ' τ ^ 2 ≤ r ^ 3 * size κ' θ' τ ^ 3 := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ x (by norm_num)) (by positivity)
    have y3 : r ^ 3 * size κ' θ' τ ≤ r ^ 3 * size κ' θ' τ ^ 3 := mul_le_mul_of_nonneg_left (le_self_pow₀ x (by norm_num)) (by positivity)
    have y4 := pow_le_pow_left₀ (abs_nonneg _) (sl τ).1 3
    have y5 : 0 ≤ r ^ 3 * size κ' θ' τ ^ 3 := by positivity
    have e4 : (4.2 * r * size κ' θ' τ) ^ 3 = 74.088 * (r ^ 3 * size κ' θ' τ ^ 3) := by ring
    rw [e4] at y4
    linarith [(sl τ).2.2]
  -- together
  set S' := chance q κ' θ' with hS'd
  have inv1 : 1 / S' ≤ 1 / S' ^ 3 := one_div_le_one_div_of_le (by positivity) (pow_le_of_le_one hS'.le S1 (by norm_num))
  have inv2 : 1 / S' ^ 2 ≤ 1 / S' ^ 3 := one_div_le_one_div_of_le (by positivity) (pow_le_pow_of_le_one hS'.le S1 (by norm_num))
  have pc : p ^ 2 * c ^ 3 ≤ I ∧ p ^ 3 * c ^ 3 ≤ I := by
    rw [m3]
    have c3 : 0 ≤ c ^ 3 := by positivity
    exact ⟨mul_le_mul_of_nonneg_right (pow_le_of_le_one hp.le p1 (by norm_num)) c3, mul_le_mul_of_nonneg_right (pow_le_of_le_one hp.le p1 (by norm_num)) c3⟩
  have total : |runThree q a b κ' θ'| ≤ 840 * r ^ 3 * I * (1 / S' ^ 3) := by
    rw [runThree_cut]
    have x1 : |cut q (fun τ => gThree a b κ' θ' τ + 3 * (gOne a b κ' θ' τ * gTwo a b κ' θ' τ) + gOne a b κ' θ' τ ^ 3) κ' θ' / S'| ≤ 291 * r ^ 3 * I * (1 / S' ^ 3) := by
      rw [abs_div, abs_of_pos hS', div_eq_mul_one_div]; exact mul_le_mul b3 inv1 (by positivity) (by positivity)
    have x2 : |3 * cut q (gOne a b κ' θ') κ' θ' * cut q (fun τ => gTwo a b κ' θ' τ + gOne a b κ' θ' τ * gOne a b κ' θ' τ) κ' θ' / S' ^ 2| ≤ 399.5 * r ^ 3 * I * (1 / S' ^ 3) := by
      rw [abs_div, abs_of_pos (by positivity : 0 < S' ^ 2), div_eq_mul_one_div]
      refine mul_le_mul ?_ inv2 (by positivity) (by positivity)
      rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
      have y := mul_le_mul b1 b2 (abs_nonneg _) (by positivity)
      have y2 := mul_le_mul_of_nonneg_left pc.1 (by positivity : 0 ≤ r ^ 3)
      have y3 : 0 ≤ r ^ 3 * I := by positivity
      linarith
    have x3 : |2 * cut q (gOne a b κ' θ') κ' θ' ^ 3 / S' ^ 3| ≤ 148.2 * r ^ 3 * I * (1 / S' ^ 3) := by
      rw [abs_div, abs_of_pos (by positivity : 0 < S' ^ 3), div_eq_mul_one_div]
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      rw [abs_mul, abs_pow, abs_two]
      have y := pow_le_pow_left₀ (abs_nonneg _) b1 3
      have y2 := mul_le_mul_of_nonneg_left pc.2 (by positivity : 0 ≤ r ^ 3)
      have y3 : 0 ≤ r ^ 3 * I := by positivity
      have e4 : (4.2 * r * (p * c)) ^ 3 = 74.088 * (r ^ 3 * (p ^ 3 * c ^ 3)) := by ring
      rw [e4] at y; linarith
    have y := abs_add_le (cut q (fun τ => gThree a b κ' θ' τ + 3 * (gOne a b κ' θ' τ * gTwo a b κ' θ' τ) + gOne a b κ' θ' τ ^ 3) κ' θ' / S' -
      3 * cut q (gOne a b κ' θ') κ' θ' * cut q (fun τ => gTwo a b κ' θ' τ + gOne a b κ' θ' τ * gOne a b κ' θ' τ) κ' θ' / S' ^ 2) (2 * cut q (gOne a b κ' θ') κ' θ' ^ 3 / S' ^ 3)
    have y' := abs_sub (cut q (fun τ => gThree a b κ' θ' τ + 3 * (gOne a b κ' θ' τ * gTwo a b κ' θ' τ) + gOne a b κ' θ' τ ^ 3) κ' θ' / S')
      (3 * cut q (gOne a b κ' θ') κ' θ' * cut q (fun τ => gTwo a b κ' θ' τ + gOne a b κ' θ' τ * gOne a b κ' θ' τ) κ' θ' / S' ^ 2)
    have y3 : 0 ≤ r ^ 3 * I * (1 / S' ^ 3) := by positivity
    linarith
  -- back to the point looked from
  set S := chance q κ θ with hSd
  have hR : 1 / S' ^ 3 ≤ 1.0091 * (exp (0.06 / S) / S ^ 3) := by
    have e1 : S * exp (-(0.02 / S)) ≤ 1.003 * S' := by
      refine le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) hS.le) n2
      have : 0.02 / S = 2 / S / 100 := by ring
      rw [this]; linarith
    have e2 := pow_le_pow_left₀ (by positivity) e1 3
    have e3 : (S * exp (-(0.02 / S))) ^ 3 = S ^ 3 * exp (-(0.06 / S)) := by rw [mul_pow, ← exp_natCast_mul]; congr 2; push_cast; ring
    rw [e3] at e2
    have e4 : exp (-(0.06 / S)) * exp (0.06 / S) = 1 := by rw [← exp_add]; simp
    rw [div_le_iff₀ (by positivity)]
    have e5 := mul_le_mul_of_nonneg_right e2 (by positivity : 0 ≤ exp (0.06 / S) / S ^ 3)
    have e6 : S ^ 3 * exp (-(0.06 / S)) * (exp (0.06 / S) / S ^ 3) = 1 := by field_simp; linarith
    rw [e6] at e5
    have e7 : 0 ≤ S' ^ 3 * (exp (0.06 / S) / S ^ 3) := by positivity
    have e8 : (1.003 * S') ^ 3 * (exp (0.06 / S) / S ^ 3) = 1.003 ^ 3 * (S' ^ 3 * (exp (0.06 / S) / S ^ 3)) := by ring
    rw [e8] at e5; nlinarith
  have hB0 : 0 ≤ B := integral_nonneg fun τ => (mul_pos (heavy_pos κ θ τ) (exp_pos _)).le
  have x : 0 < exp (0.06 / S) / S ^ 3 := by positivity
  have eR : rTwo q κ θ = exp (0.06 / S) / S ^ 3 * B := rfl
  calc _ ≤ 840 * r ^ 3 * I * (1 / S' ^ 3) := total
    _ ≤ 840 * r ^ 3 * (1.029 * B) * (1.0091 * (exp (0.06 / S) / S ^ 3)) := by gcongr
    _ ≤ _ := by rw [eR]; have : 0 ≤ r ^ 3 * (exp (0.06 / S) / S ^ 3 * B) := by positivity
                linarith

end Way

end Surpyval.GammaDirectUnit

#print axioms Surpyval.GammaDirectUnit.third_failed
#print axioms Surpyval.GammaDirectUnit.third_running_one
#print axioms Surpyval.GammaDirectUnit.third_running_two
