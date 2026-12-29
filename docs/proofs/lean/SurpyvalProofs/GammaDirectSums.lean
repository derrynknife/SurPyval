import SurpyvalProofs.GammaDirectOff

/-!
# How far off the slopes of a running unit are, from the sums

Lemma 3 (ii) of `docs/proofs/gamma_direct.rst`. Let the sums for `σ^i ρ^j e^{-P} / N`, `i + j ≤ 2`, `ρ = √k e / q`, be off by at most `ε'` times the integral of `Π^{i+j} e^{-P} / N`, beyond the age (`Near (Ioi q)`), or up to it, and there by `10⁻²⁰ / 2` more (`Near (Iic q)`).
Where the unit's chance `S` is at most 0.5001 the sums beyond are used, and where it is at least 0.4999 those up to it. Then with `R` the smaller of `R₁` and `R₂`, or a larger number, the slope is off by at most `75 q (ε' R + 10⁻²⁰)` in the length of `γ`, and the second slopes by at most
`900 q² (ε' R + 10⁻²⁰)` as a matrix on the scale of `diag(A, k)`: `beyond_off`, `before_off`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectSums

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaDirectRunning GammaDirectThird GammaDirectUnit GammaDirectLik GammaDirectOff

/-- The integral of `Π^p e^g` over the logs of the ages in `s`. -/
noncomputable def power (s : Set ℝ) (p : ℕ) (κ θ : ℝ) : ℝ := cutOn s (fun τ => size κ θ τ ^ p) κ θ

/-- The numbers `J i j` are the integrals of `σ^i ρ^j e^g` over `s`, to `ε` times those of `Π^{i+j} e^g` and `η`. -/
def Near (s : Set ℝ) (ε η κ θ : ℝ) (J : ℕ → ℕ → ℝ) : Prop := ∀ i j, i + j ≤ 2 → |J i j - cutOn s (fac κ θ i j) κ θ| ≤ ε * power s (i + j) κ θ + η

variable {q κ θ ε η : ℝ} {J : ℕ → ℕ → ℝ} {s : Set ℝ}

lemma fac_abs (hs : MeasurableSet s) {i j : ℕ} (h : i + j ≤ 3) : |cutOn s (fac κ θ i j) κ θ| ≤ 2.71 ^ j * power s (i + j) κ θ := cutOn_abs h fun τ => fac_le κ θ i j τ

lemma power_nonneg (s : Set ℝ) (p : ℕ) (κ θ : ℝ) : 0 ≤ power s p κ θ :=
  integral_nonneg fun τ => mul_nonneg (pow_nonneg (by linarith [size_one κ θ τ]) _) (exp_pos _).le

lemma power_mono (s : Set ℝ) {p p' : ℕ} (hp : p ≤ p') (hp' : p' ≤ 3) (κ θ : ℝ) : power s p κ θ ≤ power s p' κ θ :=
  integral_mono (integrable_pow κ θ (hp.trans hp')).integrableOn (integrable_pow κ θ hp').integrableOn fun τ => mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (size_one κ θ τ) hp) (exp_pos _).le

lemma power_heavy (s : Set ℝ) {p : ℕ} (hp : p ≤ 3) (κ θ : ℝ) : power s p κ θ ≤ cutOn s (heavy κ θ) κ θ :=
  integral_mono (integrable_pow κ θ hp).integrableOn (integrable_heavy κ θ).integrableOn fun τ => mul_le_mul_of_nonneg_right (by
    have h := size_one κ θ τ
    unfold heavy
    exact (pow_le_pow_right₀ h hp).trans (le_mul_of_one_le_right (by positivity) (one_le_exp_iff.2 (by positivity)))) (exp_pos _).le

lemma power_zero (s : Set ℝ) (κ θ : ℝ) : power s 0 κ θ = cutOn s (fun _ => 1) κ θ := by unfold power; simp only [pow_zero]

lemma fac_zero (s : Set ℝ) (κ θ : ℝ) : cutOn s (fac κ θ 0 0) κ θ = power s 0 κ θ := by unfold power cutOn fac; simp only [pow_zero, mul_one]

lemma cutOn_plus {V W : ℝ → ℝ} (s : Set ℝ) (h : Good κ θ V) (g : Good κ θ W) : cutOn s (fun τ => V τ + W τ) κ θ = cutOn s V κ θ + cutOn s W κ θ := by
  unfold cutOn; rw [← integral_add h.int.integrableOn g.int.integrableOn]
  exact integral_congr_ae (Eventually.of_forall fun τ => by simp only; ring)

lemma cutOn_times (s : Set ℝ) (x : ℝ) (W : ℝ → ℝ) : cutOn s (fun τ => x * W τ) κ θ = x * cutOn s W κ θ := by
  unfold cutOn; rw [← integral_const_mul]
  exact integral_congr_ae (Eventually.of_forall fun τ => by simp only; ring)

lemma good_power (κ θ : ℝ) {p : ℕ} (hp : p ≤ 3) : Good κ θ fun τ => size κ θ τ ^ p := ⟨by have := continuous_size κ θ; fun_prop, 1, fun τ => by
  have h := size_one κ θ τ
  rw [abs_of_nonneg (by positivity), one_mul]; exact pow_le_pow_right₀ h hp⟩

/-- `(∫ Π)² ≤ ∫ 1 ∫ Π²`. -/
lemma power_square (s : Set ℝ) (κ θ : ℝ) : power s 1 κ θ ^ 2 ≤ power s 0 κ θ * power s 2 κ θ := by
  set p0 := power s 0 κ θ with h0
  set p1 := power s 1 κ θ with h1
  set p2 := power s 2 κ θ with h2
  have key : ∀ x : ℝ, 0 ≤ p2 - 2 * x * p1 + x ^ 2 * p0 := fun x => by
    have e : p2 - 2 * x * p1 + x ^ 2 * p0 = ∫ τ in s, (size κ θ τ - x) ^ 2 * exp (gOf κ θ τ) := by
      have g := fun {p : ℕ} (hp : p ≤ 3) (y : ℝ) => (good_power κ θ hp).smul y
      have c := cutOn_plus s ((g (p := 2) (by norm_num) 1).add (g (p := 1) (by norm_num) (-2 * x))) (g (p := 0) (by norm_num) (x ^ 2))
      rw [cutOn_plus s (g (by norm_num) _) (g (by norm_num) _), cutOn_times, cutOn_times, cutOn_times] at c
      have : p2 - 2 * x * p1 + x ^ 2 * p0 = 1 * p2 + -2 * x * p1 + x ^ 2 * p0 := by ring
      rw [this]; refine c.symm.trans ?_
      unfold cutOn
      exact integral_congr_ae (Eventually.of_forall fun τ => by simp only; ring)
    rw [e]; exact integral_nonneg fun τ => by positivity
  have p0n : 0 ≤ p0 := power_nonneg s 0 κ θ
  rcases p0n.eq_or_lt with z | z
  · -- a line that is never below 0 has no slope
    have a := key ((p2 + 1) / p1)
    rcases eq_or_ne p1 0 with y | y
    · rw [y, ← z]; simp
    · rw [← z] at a
      have : 2 * ((p2 + 1) / p1) * p1 = 2 * (p2 + 1) := by field_simp
      have p2n : 0 ≤ p2 := power_nonneg s 2 κ θ
      linarith
  · have a := key (p1 / p0)
    have : p2 - 2 * (p1 / p0) * p1 + (p1 / p0) ^ 2 * p0 = (p0 * p2 - p1 ^ 2) / p0 := by field_simp; ring
    rw [this] at a
    have := (div_nonneg_iff.1 a).resolve_right fun h => absurd h.2 (not_le.2 z)
    linarith [this.1]

/-! ## Over all ages -/

/-- Over all ages the means are `0`, `0`, `A`, `0`, `1 / q²`. -/
lemma whole_means (κ θ : ℝ) : cutOn univ (fac κ θ 1 0) κ θ = 0 ∧ cutOn univ (fac κ θ 0 1) κ θ = 0 ∧ cutOn univ (fac κ θ 2 0) κ θ = spread (exp κ) ∧ cutOn univ (fac κ θ 1 1) κ θ = 0 ∧ cutOn univ (fac κ θ 0 2) κ θ = 1 / reach κ ^ 2 := by
  have hk := exp_pos κ
  have y0 := rootq_pos κ
  have ysq := rootq_sq κ
  set y := √(exp κ) * reach κ with hy
  have hr : reach κ ≠ 0 := by linarith [reach_one κ]
  have int : ∀ {i j : ℕ}, i + j ≤ 3 → Integrable fun τ => fac κ θ i j τ * exp (gOf κ θ τ) := fun h => (good_fac κ θ h).int
  have lin : ∀ {f : ℝ → ℝ} {c₁ c₂ c₃ c₄ c₅ c₆ : ℝ}, (∀ τ, f τ = c₁ * fac κ θ 1 0 τ + c₂ * fac κ θ 0 1 τ + c₃ * fac κ θ 2 0 τ + c₄ * fac κ θ 1 1 τ + c₅ * fac κ θ 0 2 τ + c₆) →
      cutOn univ f κ θ = c₁ * cutOn univ (fac κ θ 1 0) κ θ + c₂ * cutOn univ (fac κ θ 0 1) κ θ + c₃ * cutOn univ (fac κ θ 2 0) κ θ + c₄ * cutOn univ (fac κ θ 1 1) κ θ + c₅ * cutOn univ (fac κ θ 0 2) κ θ + c₆ := by
    intro f c₁ c₂ c₃ c₄ c₅ c₆ h
    have g := fun {i j : ℕ} (h : i + j ≤ 3) (y : ℝ) => (good_fac κ θ h).smul y
    have g1 := g (i := 1) (j := 0) (by norm_num) c₁
    have g2 := g (i := 0) (j := 1) (by norm_num) c₂
    have g3 := g (i := 2) (j := 0) (by norm_num) c₃
    have g4 := g (i := 1) (j := 1) (by norm_num) c₄
    have g5 := g (i := 0) (j := 2) (by norm_num) c₅
    have w : cutOn univ (fun _ => c₆) κ θ = c₆ := by
      have := cutOn_times (κ := κ) (θ := θ) univ c₆ fun _ => 1
      rw [whole_one, mul_one] at this; simpa only [mul_one] using this
    rw [show f = fun τ => c₁ * fac κ θ 1 0 τ + c₂ * fac κ θ 0 1 τ + c₃ * fac κ θ 2 0 τ + c₄ * fac κ θ 1 1 τ + c₅ * fac κ θ 0 2 τ + c₆ from funext h,
      cutOn_plus univ ((((g1.add g2).add g3).add g4).add g5) (good_const _), cutOn_plus univ (((g1.add g2).add g3).add g4) g5, cutOn_plus univ ((g1.add g2).add g3) g4, cutOn_plus univ (g1.add g2) g3, cutOn_plus univ g1 g2,
      cutOn_times, cutOn_times, cutOn_times, cutOn_times, cutOn_times, w]
  have a1 := (whole_zero 1 0 κ θ).1
  have a2 := (whole_zero 0 1 κ θ).1
  have b1 := (whole_zero 1 0 κ θ).2.1
  have b2 := (whole_zero 0 1 κ θ).2.1
  have b3 := (whole_zero 1 1 κ θ).2.1
  rw [lin (c₁ := 1) (c₂ := 0) (c₃ := 0) (c₄ := 0) (c₅ := 0) (c₆ := 0) fun τ => by unfold gOne fac sig; ring] at a1
  rw [lin (c₁ := 0) (c₂ := y) (c₃ := 0) (c₄ := 0) (c₅ := 0) (c₆ := 0) fun τ => by unfold gOne fac; rw [ris_e, ← hy]; ring] at a2
  rw [lin (c₁ := 1) (c₂ := 0) (c₃ := 1) (c₄ := 0) (c₅ := 0) (c₆ := -spread (exp κ)) fun τ => by unfold gTwo gOne fac sig; ring] at b1
  rw [lin (c₁ := 0) (c₂ := -y) (c₃ := 0) (c₄ := 0) (c₅ := y ^ 2) (c₆ := -exp κ) fun τ => by unfold gTwo gOne fac; rw [ris_e, ← hy]; ring] at b2
  rw [lin (c₁ := 1) (c₂ := y) (c₃ := 1) (c₄ := 2 * y) (c₅ := y ^ 2) (c₆ := -spread (exp κ) - exp κ) fun τ => by unfold gTwo gOne fac sig; rw [ris_e, ← hy]; ring] at b3
  have r1 : cutOn univ (fac κ θ 1 0) κ θ = 0 := by linarith
  have r2 : cutOn univ (fac κ θ 0 1) κ θ = 0 := by
    have : y * cutOn univ (fac κ θ 0 1) κ θ = 0 := by linarith
    exact (mul_eq_zero.1 this).resolve_left y0.ne'
  have r3 : cutOn univ (fac κ θ 2 0) κ θ = spread (exp κ) := by linarith
  have r5 : y ^ 2 * cutOn univ (fac κ θ 0 2) κ θ = exp κ := by rw [r2] at b2; linarith
  refine ⟨r1, r2, r3, ?_, ?_⟩
  · rw [r1, r2, r3] at b3
    have : 2 * y * cutOn univ (fac κ θ 1 1) κ θ = 0 := by linarith
    exact (mul_eq_zero.1 this).resolve_left (by positivity)
  · rw [ysq] at r5
    field_simp
    have : exp κ * (reach κ ^ 2 * cutOn univ (fac κ θ 0 2) κ θ - 1) = 0 := by linarith
    have := (mul_eq_zero.1 this).resolve_left hk.ne'
    linarith

/-- Over all ages the mean of `Π²` is at most 5. -/
lemma whole_square (κ θ : ℝ) : power univ 2 κ θ ≤ 5 := by
  have hk := exp_pos κ
  obtain ⟨w1, -, w3, -, -⟩ := whole_means κ θ
  have b := (beta_bounds hk).2
  have b0 := (beta_bounds hk).1
  have a := (spread_bounds hk).2
  set β := beta (exp κ) with hβ
  have g1 := (good_fac κ θ (i := 1) (j := 0) (by norm_num)).smul (-2 * (1 + β))
  have g2 := good_fac κ θ (i := 2) (j := 0) (by norm_num)
  have e : power univ 2 κ θ = (1 + β) ^ 2 * cutOn univ (fun _ => 1) κ θ + (-2 * (1 + β)) * cutOn univ (fac κ θ 1 0) κ θ + cutOn univ (fac κ θ 2 0) κ θ := by
    have c := cutOn_plus univ (((good_const 1).smul ((1 + β) ^ 2)).add g1) g2
    rw [cutOn_plus univ ((good_const 1).smul ((1 + β) ^ 2)) g1, cutOn_times, cutOn_times] at c
    rw [← c]; unfold power; congr 1; funext τ
    unfold fac sig size; ring
  rw [e, whole_one, w1, w3]
  nlinarith

lemma power_split (q κ θ : ℝ) {p : ℕ} (hp : p ≤ 3) : power (Iic q) p κ θ + power (Ioi q) p κ θ = power univ p κ θ := split_whole q κ θ (integrable_pow κ θ hp)

lemma chance_power (q κ θ : ℝ) : power (Ioi q) 0 κ θ = chance q κ θ := power_zero _ κ θ

lemma chance_before (q κ θ : ℝ) : power (Iic q) 0 κ θ = 1 - chance q κ θ := by
  have := power_split q κ θ (p := 0) (by norm_num)
  rw [chance_power, power_zero univ, whole_one] at this; linarith

/-! ## `R` -/

lemma rOne_ge (q κ θ : ℝ) : power (Ioi q) 2 κ θ / chance q κ θ ≤ rOne q κ θ ∧ 1 ≤ rOne q κ θ := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have m0 : 0 ≤ mean q (size κ θ) κ θ := div_nonneg (integral_nonneg fun τ => (mul_pos (by linarith [size_one κ θ τ]) (exp_pos _)).le) S.le
  have e : 1 ≤ exp (mean q (size κ θ) κ θ / 100) := one_le_exp_iff.2 (by positivity)
  have g : ∀ {p}, p ≤ 3 → power (Ioi q) p κ θ / chance q κ θ ≤ rOne q κ θ := fun hp => by
    have : power (Ioi q) _ κ θ / chance q κ θ ≤ mean q (heavy κ θ) κ θ := div_le_div_of_nonneg_right (power_heavy _ hp κ θ) S.le
    exact this.trans (le_mul_of_one_le_right (this.trans' (div_nonneg (power_nonneg _ _ _ _) S.le)) e)
  refine ⟨g (by norm_num), ?_⟩
  have := g (p := 0) (by norm_num)
  rwa [chance_power, div_self S.ne'] at this

lemma rTwo_ge (q κ θ : ℝ) {p : ℕ} (hp : p ≤ 3) : power (Iic q) p κ θ / chance q κ θ ^ 3 ≤ rTwo q κ θ := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  unfold rTwo
  have e : 1 ≤ exp (0.06 / chance q κ θ) := one_le_exp_iff.2 (by positivity)
  rw [div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ((power_heavy _ hp κ θ).trans (le_mul_of_one_le_left ?_ e)) (by positivity)
  exact (power_nonneg _ 0 κ θ).trans (power_heavy _ (by norm_num) κ θ)

/-- Where the sums are those beyond the age. -/
lemma beyond_R (hS : chance q κ θ ≤ 0.5001) : power (Ioi q) 2 κ θ / chance q κ θ ≤ 2.6 * min (rOne q κ θ) (rTwo q κ θ) := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have r1 := rOne_ge q κ θ
  have r2 := rTwo_ge q κ θ (p := 0) (by norm_num)
  rw [mul_min_of_nonneg _ _ (by norm_num)]
  refine le_min (r1.1.trans (by linarith [r1.2])) ?_
  refine le_trans ?_ (mul_le_mul_of_nonneg_left r2 (by norm_num))
  rw [chance_before, mul_div_assoc', div_le_div_iff₀ S (by positivity)]
  have w := power_split q κ θ (p := 2) (by norm_num)
  have u := whole_square κ θ
  have l := power_nonneg (Iic q) 2 κ θ
  have p5 : power (Ioi q) 2 κ θ ≤ 5 := by linarith
  have s2 : chance q κ θ ^ 2 ≤ 0.5001 ^ 2 := pow_le_pow_left₀ S.le hS 2
  calc _ ≤ 5 * chance q κ θ ^ 3 := by gcongr
    _ = chance q κ θ * (5 * chance q κ θ ^ 2) := by ring
    _ ≤ chance q κ θ * (2.6 * (1 - chance q κ θ)) := by
        refine mul_le_mul_of_nonneg_left ?_ S.le
        linarith
    _ = _ := by ring

/-- Where they are those up to the age. -/
lemma before_R (hS : 0.4999 ≤ chance q κ θ) : power (Iic q) 2 κ θ / chance q κ θ ≤ 9.003 ∧ power (Iic q) 2 κ θ / chance q κ θ ≤ 9.003 * min (rOne q κ θ) (rTwo q κ θ) := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have r1 := rOne_ge q κ θ
  have r2 := rTwo_ge q κ θ (p := 2) (by norm_num)
  have w := power_split q κ θ (p := 2) (by norm_num)
  have u := whole_square κ θ
  have l := power_mono (Ioi q) (p := 0) (p' := 2) (by norm_num) (by norm_num) κ θ
  rw [chance_power] at l
  have a : power (Iic q) 2 κ θ / chance q κ θ ≤ 9.003 := by rw [div_le_iff₀ S]; linarith
  refine ⟨a, ?_⟩
  rw [mul_min_of_nonneg _ _ (by norm_num)]
  refine le_min (a.trans (by linarith [r1.2])) ?_
  have s1 : chance q κ θ ≤ 1 := by have := power_nonneg (Iic q) 0 κ θ; rw [chance_before] at this; linarith
  have p0 := power_nonneg (Iic q) 2 κ θ
  have : power (Iic q) 2 κ θ / chance q κ θ ≤ power (Iic q) 2 κ θ / chance q κ θ ^ 3 := by
    refine div_le_div_of_nonneg_left p0 (by positivity) ?_
    calc _ = chance q κ θ * chance q κ θ ^ 2 := by ring
      _ ≤ chance q κ θ * 1 := mul_le_mul_of_nonneg_left (pow_le_one₀ S.le s1) S.le
      _ = _ := mul_one _
  have : 0 ≤ rTwo q κ θ := le_trans (by positivity) r2
  linarith

/-! ## Lemma 3 (ii) -/

/-- From the errors of the means to those of the slopes, by `R`. -/
lemma by_R {m h : Means} {E V₁ V₂ : ℝ} (H : Errors m h E V₁ V₂ η) (hη : η ≤ 1 / 10 ^ 20 / 2) (hε : 0 ≤ ε) {R : ℝ} (hR : 0 ≤ R) (r1 : V₁ ≤ 9.02 * (ε * R)) (r2 : V₂ ≤ 9.02 * (ε * R)) (a b : ℝ) :
    |h.one κ a b - m.one κ a b| ≤ 75 * reach κ * (ε * R + 1 / 10 ^ 20) * √(spread (exp κ) * a ^ 2 + exp κ * b ^ 2) ∧
    |h.two κ a b - m.two κ a b| ≤ 900 * reach κ ^ 2 * (ε * R + 1 / 10 ^ 20) * (spread (exp κ) * a ^ 2 + exp κ * b ^ 2) := by
  have r := reach_one κ
  have L0 : 0 ≤ spread (exp κ) * a ^ 2 + exp κ * b ^ 2 := by have := (spread_bounds (exp_pos κ)).1; positivity
  have x0 : 0 ≤ ε * R := mul_nonneg hε hR
  constructor
  · refine H.one.trans (mul_le_mul_of_nonneg_right ?_ (sqrt_nonneg _))
    rw [mul_comm 75, mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (by linarith)
    linarith
  · refine H.two.trans (mul_le_mul_of_nonneg_right ?_ L0)
    rw [mul_comm 900, mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    linarith

/-- The errors of the means, where the sums are those beyond the age. -/
lemma beyond_errors (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hJ : Near (Ioi q) ε 0 κ θ J) :
    Errors (Means.true' q κ θ) (Means.beyond J) (power (Ioi q) 1 κ θ / chance q κ θ) (ε * (power (Ioi q) 1 κ θ / chance q κ θ)) (1.001 * (ε * (power (Ioi q) 2 κ θ / chance q κ θ))) 0 := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have p1 := power_nonneg (Ioi q) 1 κ θ
  have p2 := power_nonneg (Ioi q) 2 κ θ
  have p12 := power_mono (Ioi q) (p := 1) (p' := 2) (by norm_num) (by norm_num) κ θ
  have sq := power_square (Ioi q) κ θ
  have c0 : cutOn (Ioi q) (fac κ θ 0 0) κ θ = chance q κ θ := by rw [fac_zero, chance_power]
  have y : |J 0 0 - chance q κ θ| ≤ ε * chance q κ θ := by have := hJ 0 0 (by norm_num); simp only [add_zero] at this; rwa [c0, chance_power] at this
  rw [chance_power] at sq
  set T := chance q κ θ with hT
  set E1 := power (Ioi q) 1 κ θ / T with hE1
  set E2 := power (Ioi q) 2 κ θ / T with hE2
  have e1 : power (Ioi q) 1 κ θ = E1 * T := (div_mul_cancel₀ _ S.ne').symm
  have e2 : power (Ioi q) 2 κ θ = E2 * T := (div_mul_cancel₀ _ S.ne').symm
  have E10 : 0 ≤ E1 := by positivity
  have E20 : 0 ≤ E2 := by positivity
  have E12 : E1 ≤ E2 := div_le_div_of_nonneg_right p12 S.le
  have Esq : E1 ^ 2 ≤ E2 := by
    rw [e1, e2, mul_pow] at sq
    have : T ^ 2 * E1 ^ 2 ≤ T ^ 2 * E2 := by linarith
    exact le_of_mul_le_mul_left this (by positivity)
  have hy : ε ≤ 1 / 10000 := by linarith
  -- one mean
  have g : ∀ i j, i + j ≤ 2 → ∀ E, power (Ioi q) (i + j) κ θ = E * T → |J i j / J 0 0 - mean q (fac κ θ i j) κ θ| ≤ 1.0002 * (ε * E + 2.71 ^ j * E * ε) := fun i j h E hE => by
    have a := hJ i j h
    have b := fac_abs (κ := κ) (θ := θ) (s := Ioi q) measurableSet_Ioi (i := i) (j := j) (by omega)
    rw [hE] at a b
    exact quot_off (T := T) (X := cutOn (Ioi q) (fac κ θ i j) κ θ) S y (by linarith) (by linarith) hy
  have z1 : 0 ≤ ε * E1 := by positivity
  have z2 : 0 ≤ ε * E2 := by positivity
  have b : ∀ i j, i + j ≤ 2 → ∀ E, power (Ioi q) (i + j) κ θ = E * T → |mean q (fac κ θ i j) κ θ| ≤ 2.71 ^ j * E := fun i j h E hE => by
    have b := fac_abs (κ := κ) (θ := θ) (s := Ioi q) measurableSet_Ioi (i := i) (j := j) (by omega)
    have e : mean q (fac κ θ i j) κ θ = cutOn (Ioi q) (fac κ θ i j) κ θ / T := rfl
    rw [e, abs_div, abs_of_pos S, div_le_iff₀ S]
    rw [hE] at b; exact b.trans (by linarith)
  refine ⟨z1, le_rfl, by norm_num, E10, ?_, ?_, ?_, by simp, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have := mul_le_mul_of_nonneg_left E12 hε; linarith
  · have := mul_le_mul_of_nonneg_left Esq hε; linarith
  · have : (ε * E1) ^ 2 ≤ ε * (ε * E2) := by
      have := mul_le_mul_of_nonneg_left Esq (sq_nonneg ε); linarith
    have : ε * (ε * E2) ≤ 2 / 10 ^ 6 * (ε * E2) := mul_le_mul_of_nonneg_right hε1 z2
    linarith
  · have := b 1 0 (by norm_num) _ e1; simp only [pow_zero, one_mul] at this; exact this
  · have := b 0 1 (by norm_num) _ e1; simp only [pow_one] at this; exact this
  · have := g 1 0 (by norm_num) _ e1; simp only [pow_zero, one_mul] at this; exact this.trans (by linarith)
  · have := g 0 1 (by norm_num) _ e1; simp only [pow_one] at this; exact this.trans (by linarith)
  · have := g 2 0 (by norm_num) _ e2; simp only [pow_zero, one_mul] at this; exact this.trans (by linarith)
  · have := g 1 1 (by norm_num) _ e2; simp only [pow_one] at this; exact this.trans (by linarith)
  · have := g 0 2 (by norm_num) _ e2; exact this.trans (by linarith)

/-- **Lemma 3 (ii)** of gamma_direct.rst, where the sums are those beyond the age: the unit's chance is at most a half (0.5001), and its first and second slope along any direction are off by at most `75 q (ε' R + 10⁻²⁰)` and `900 q² (ε' R + 10⁻²⁰)`
on the scale of `diag(A, k)`. -/
theorem beyond_off (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hS : chance q κ θ ≤ 0.5001) (hJ : Near (Ioi q) ε 0 κ θ J) {R : ℝ} (hR : min (rOne q κ θ) (rTwo q κ θ) ≤ R) (a b : ℝ) :
    |(Means.beyond J).one κ a b - runOne q a b κ θ| ≤ 75 * reach κ * (ε * R + 1 / 10 ^ 20) * √(spread (exp κ) * a ^ 2 + exp κ * b ^ 2) ∧
    |(Means.beyond J).two κ a b - runTwo q a b κ θ| ≤ 900 * reach κ ^ 2 * (ε * R + 1 / 10 ^ 20) * (spread (exp κ) * a ^ 2 + exp κ * b ^ 2) := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have H := beyond_errors hε hε1 hJ
  have p12 := div_le_div_of_nonneg_right (power_mono (Ioi q) (p := 1) (p' := 2) (by norm_num) (by norm_num) κ θ) S.le
  have p2 := div_nonneg (power_nonneg (Ioi q) 2 κ θ) S.le
  have r := beyond_R hS
  rw [runOne_means, runTwo_means]
  refine by_R H (by norm_num) hε (by linarith) ?_ ?_ a b
  · have := mul_le_mul_of_nonneg_left (p12.trans (r.trans (mul_le_mul_of_nonneg_left hR (by norm_num)))) hε
    have := H.V0
    nlinarith [mul_nonneg hε (by linarith : 0 ≤ R)]
  · have := mul_le_mul_of_nonneg_left (r.trans (mul_le_mul_of_nonneg_left hR (by norm_num))) hε
    nlinarith [mul_nonneg hε (by linarith : 0 ≤ R)]

/-- The true means, from the integrals up to the age. -/
lemma true_before (q κ θ : ℝ) : Means.true' q κ θ = Means.before κ fun i j => cutOn (Iic q) (fac κ θ i j) κ θ := by
  obtain ⟨w1, w2, w3, w4, w5⟩ := whole_means κ θ
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have sp : ∀ {i j}, i + j ≤ 3 → cut q (fac κ θ i j) κ θ = cutOn univ (fac κ θ i j) κ θ - cutOn (Iic q) (fac κ θ i j) κ θ := fun h => by linarith [split_whole q κ θ (good_fac κ θ h).int]
  have t : 1 - cutOn (Iic q) (fac κ θ 0 0) κ θ = chance q κ θ := by rw [fac_zero, chance_before]; ring
  have m : ∀ {i j}, i + j ≤ 3 → mean q (fac κ θ i j) κ θ = (cutOn univ (fac κ θ i j) κ θ - cutOn (Iic q) (fac κ θ i j) κ θ) / chance q κ θ := fun h => by unfold mean; rw [sp h]; rfl
  have r : reach κ ≠ 0 := by linarith [reach_one κ]
  unfold Means.true' Means.before
  simp only
  rw [m (by norm_num), m (by norm_num), m (by norm_num), m (by norm_num), m (by norm_num), w1, w2, w3, w4, w5, t]
  have t' : cutOn (Iic q) (fac κ θ 0 0) κ θ = 1 - chance q κ θ := by linarith
  rw [t']
  have := S.ne'
  congr 1
  · ring
  · ring
  · field_simp; ring
  · ring
  · field_simp; ring

/-- The errors of the means, where the sums are those up to the age. -/
lemma before_errors (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hη : 0 ≤ η) (hη1 : η ≤ 1 / 10 ^ 6) (hS : 0.4999 ≤ chance q κ θ) (hJ : Near (Iic q) ε η κ θ J) :
    Errors (Means.true' q κ θ) (Means.before κ J) (power (Iic q) 1 κ θ / chance q κ θ) (ε * (power (Iic q) 1 κ θ / chance q κ θ)) (1.001 * (ε * (power (Iic q) 2 κ θ / chance q κ θ))) η := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have p0 := power_nonneg (Iic q) 0 κ θ
  have p1 := power_nonneg (Iic q) 1 κ θ
  have p2 := power_nonneg (Iic q) 2 κ θ
  have p12 := power_mono (Iic q) (p := 1) (p' := 2) (by norm_num) (by norm_num) κ θ
  have p02 := power_mono (Iic q) (p := 0) (p' := 2) (by norm_num) (by norm_num) κ θ
  have sq := power_square (Iic q) κ θ
  have u2 := (before_R (q := q) (κ := κ) (θ := θ) hS).1
  have b0 := chance_before q κ θ
  rw [true_before]
  set B : ℕ → ℕ → ℝ := fun i j => cutOn (Iic q) (fac κ θ i j) κ θ with hB
  have c0 : B 0 0 = power (Iic q) 0 κ θ := fac_zero _ κ θ
  have A := spread_bounds (exp_pos κ)
  set T := chance q κ θ with hT
  set U0 := power (Iic q) 0 κ θ / T with hU0
  set U1 := power (Iic q) 1 κ θ / T with hU1
  set U2 := power (Iic q) 2 κ θ / T with hU2
  have e0 : power (Iic q) 0 κ θ = U0 * T := (div_mul_cancel₀ _ S.ne').symm
  have e1 : power (Iic q) 1 κ θ = U1 * T := (div_mul_cancel₀ _ S.ne').symm
  have e2 : power (Iic q) 2 κ θ = U2 * T := (div_mul_cancel₀ _ S.ne').symm
  have U00 : 0 ≤ U0 := by positivity
  have U10 : 0 ≤ U1 := by positivity
  have U20 : 0 ≤ U2 := by positivity
  have U12 : U1 ≤ U2 := div_le_div_of_nonneg_right p12 S.le
  have U02 : U0 ≤ U2 := div_le_div_of_nonneg_right p02 S.le
  have U01 : U0 ≤ 1.0005 := by rw [hU0, div_le_iff₀ S, b0]; linarith
  have Usq : U1 ^ 2 ≤ U0 * U2 := by
    rw [e0, e1, e2, mul_pow] at sq
    have : T ^ 2 * U1 ^ 2 ≤ T ^ 2 * (U0 * U2) := by linarith
    exact le_of_mul_le_mul_left this (by positivity)
  have Usq' : U1 ^ 2 ≤ 1.0005 * U2 := Usq.trans (mul_le_mul_of_nonneg_right U01 U20)
  have U13 : U1 ≤ 3.005 := by
    have : U1 ^ 2 ≤ 3.005 ^ 2 := by linarith
    exact le_of_sq_le_sq this (by norm_num)
  have ηT : η ≤ 2.0005 * η * T := by have := mul_le_mul_of_nonneg_left hS hη; linarith
  have t : 1 - B 0 0 = T := by rw [c0, b0]; ring
  -- what is known of the first sum
  have y : |(1 - J 0 0) - (1 - B 0 0)| ≤ (1.0005 * ε + 2.0005 * η) * (1 - B 0 0) := by
    have h := hJ 0 0 (by norm_num)
    simp only [add_zero] at h
    have : (1 - J 0 0) - (1 - B 0 0) = -(J 0 0 - B 0 0) := by ring
    rw [this, abs_neg, t]
    refine h.trans ?_
    rw [e0]
    have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right U01 S.le) hε
    linarith
  have hy : 1.0005 * ε + 2.0005 * η ≤ 1 / 10000 := by linarith
  have S' : 0 < 1 - B 0 0 := by rw [t]; exact S
  have near : ∀ i j, i + j ≤ 2 → |J i j - B i j| ≤ ε * power (Iic q) (i + j) κ θ + η := hJ
  have size' : ∀ i j, i + j ≤ 2 → |B i j| ≤ 2.71 ^ j * power (Iic q) (i + j) κ θ := fun i j h => fac_abs measurableSet_Iic (by omega)
  have z0 : 0 ≤ ε * U0 := by positivity
  have z1 : 0 ≤ ε * U1 := by positivity
  have z2 : 0 ≤ ε * U2 := by positivity
  have w02 : ε * U0 ≤ ε * U2 := mul_le_mul_of_nonneg_left U02 hε
  have wη1 : U1 * η ≤ 3.005 * η := mul_le_mul_of_nonneg_right U13 hη
  have wη2 : U2 * η ≤ 9.003 * η := mul_le_mul_of_nonneg_right u2 hη
  have q1 : 1 ≤ reach κ ^ 2 := one_le_pow₀ (reach_one κ)
  have iq : 1 / reach κ ^ 2 ≤ 1 := by rw [div_le_one (by positivity)]; exact q1
  have iq0 : 0 ≤ 1 / reach κ ^ 2 := by positivity
  -- the three that are 0 over all ages
  have g : ∀ i j, i + j ≤ 2 → ∀ U, power (Iic q) (i + j) κ θ = U * T → |(-J i j) / (1 - J 0 0) - (-B i j) / (1 - B 0 0)| ≤ 1.0002 * ((ε * U + 2.0005 * η) + 2.71 ^ j * U * (1.0005 * ε + 2.0005 * η)) := fun i j h U hU => by
    have a := near i j h
    have b := size' i j h
    rw [hU] at a b
    refine quot_off S' y ?_ ?_ hy
    · rw [t, show -J i j - -B i j = -(J i j - B i j) by ring, abs_neg]; linarith
    · rw [t, abs_neg]; linarith
  -- the two that are not
  have g2 : ∀ c, 0 ≤ c → c ≤ 1 → ∀ i j, i + j = 2 → 0 ≤ B i j → |(c * J 0 0 - J i j) / (1 - J 0 0) - (c * B 0 0 - B i j) / (1 - B 0 0)| ≤ 1.0002 * ((ε * U0 + ε * U2 + 4.001 * η) + 2.71 ^ j * U2 * (1.0005 * ε + 2.0005 * η)) := fun c c0' c1 i j h hBij => by
    have a := near i j h.le
    have a0 := near 0 0 (by norm_num)
    have b := size' i j h.le
    rw [h, e2] at a b
    simp only [add_zero] at a0
    rw [e0] at a0
    have j1 : (1 : ℝ) ≤ 2.71 ^ j := one_le_pow₀ (by norm_num)
    have T0 := S.le
    refine quot_off S' y ?_ ?_ hy
    · rw [t, show c * J 0 0 - J i j - (c * B 0 0 - B i j) = c * (J 0 0 - B 0 0) - (J i j - B i j) by ring]
      refine (abs_sub _ _).trans ?_
      have : |c * (J 0 0 - B 0 0)| ≤ ε * (U0 * T) + η := by rw [abs_mul, abs_of_nonneg c0']; exact (mul_le_of_le_one_left (abs_nonneg _) c1).trans a0
      linarith
    · rw [t]
      have b1 : 0 ≤ c * B 0 0 := mul_nonneg c0' (by rw [c0]; exact p0)
      have b2 : c * B 0 0 ≤ 2.71 ^ j * (U2 * T) := by
        refine (mul_le_of_le_one_left (by rw [c0]; exact p0) c1).trans ?_
        rw [c0, e0]
        exact (mul_le_mul_of_nonneg_right U02 T0).trans (le_mul_of_one_le_left (by positivity) j1)
      have b3 := (abs_le.1 b).2
      rw [abs_le]; constructor <;> linarith
  refine ⟨z1, hη, hη1, U10, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · have := mul_le_mul_of_nonneg_left U12 hε; linarith
  · have := mul_le_mul_of_nonneg_left Usq' hε; linarith
  · have h1 : (ε * U1) ^ 2 ≤ ε * (1.0005 * (ε * U2)) := by have := mul_le_mul_of_nonneg_left Usq' (sq_nonneg ε); linarith
    have h2 : ε * (1.0005 * (ε * U2)) ≤ 2 / 10 ^ 6 * (1.0005 * (ε * U2)) := mul_le_mul_of_nonneg_right hε1 (by positivity)
    linarith
  · linarith
  · have b := size' 1 0 (by norm_num)
    simp only [pow_zero, one_mul, add_zero] at b; rw [e1] at b
    unfold Means.before; simp only
    rw [abs_div, abs_neg, abs_of_pos S', t, div_le_iff₀ S]; exact b
  · have b := size' 0 1 (by norm_num)
    simp only [pow_one, zero_add] at b; rw [e1] at b
    unfold Means.before; simp only
    rw [abs_div, abs_neg, abs_of_pos S', t, div_le_iff₀ S]; linarith
  · have := g 1 0 (by norm_num) _ e1; simp only [pow_zero, one_mul] at this
    exact this.trans (by linarith)
  · have := g 0 1 (by norm_num) _ e1; simp only [pow_one] at this
    exact this.trans (by linarith)
  · have h := g2 (spread (exp κ)) (by linarith [A.1]) A.2.le 2 0 rfl (integral_nonneg fun τ => by unfold fac; positivity)
    unfold Means.before; simp only
    rw [add_sub_add_left_eq_sub]; simp only [pow_zero, one_mul] at h
    exact h.trans (by linarith)
  · have := g 1 1 (by norm_num) _ e2; simp only [pow_one] at this
    exact this.trans (by linarith)
  · have h := g2 (1 / reach κ ^ 2) iq0 iq 0 2 rfl (integral_nonneg fun τ => by unfold fac; positivity)
    unfold Means.before; simp only
    rw [add_sub_add_left_eq_sub, div_eq_mul_one_div (J 0 0), div_eq_mul_one_div (B 0 0), mul_comm (J 0 0), mul_comm (B 0 0)]
    exact h.trans (by linarith)

/-- **Lemma 3 (ii)** of gamma_direct.rst, where the sums are those up to the age: the unit's chance is at least a half (0.4999), and the integrals up to the age, off by `10⁻²⁰ / 2` more, are taken from what is known over all ages. -/
theorem before_off (hε : 0 ≤ ε) (hε1 : ε ≤ 2 / 10 ^ 6) (hη : 0 ≤ η) (hη1 : η ≤ 1 / 10 ^ 20 / 2) (hS : 0.4999 ≤ chance q κ θ) (hJ : Near (Iic q) ε η κ θ J) {R : ℝ} (hR : min (rOne q κ θ) (rTwo q κ θ) ≤ R) (a b : ℝ) :
    |(Means.before κ J).one κ a b - runOne q a b κ θ| ≤ 75 * reach κ * (ε * R + 1 / 10 ^ 20) * √(spread (exp κ) * a ^ 2 + exp κ * b ^ 2) ∧
    |(Means.before κ J).two κ a b - runTwo q a b κ θ| ≤ 900 * reach κ ^ 2 * (ε * R + 1 / 10 ^ 20) * (spread (exp κ) * a ^ 2 + exp κ * b ^ 2) := by
  have S : 0 < chance q κ θ := cut_pos q κ θ
  have H := before_errors hε hε1 hη (by linarith) hS hJ
  have p12 := div_le_div_of_nonneg_right (power_mono (Iic q) (p := 1) (p' := 2) (by norm_num) (by norm_num) κ θ) S.le
  have p2 := div_nonneg (power_nonneg (Iic q) 2 κ θ) S.le
  have r := (before_R hS).2
  rw [runOne_means, runTwo_means]
  have R0 : 0 ≤ R := by linarith
  have x := mul_nonneg hε R0
  refine by_R H hη1 hε R0 ?_ ?_ a b
  · have := mul_le_mul_of_nonneg_left (p12.trans (r.trans (mul_le_mul_of_nonneg_left hR (by norm_num)))) hε
    linarith
  · have := mul_le_mul_of_nonneg_left (r.trans (mul_le_mul_of_nonneg_left hR (by norm_num))) hε
    linarith

end Surpyval.GammaDirectSums

#print axioms Surpyval.GammaDirectSums.beyond_off
#print axioms Surpyval.GammaDirectSums.before_off
