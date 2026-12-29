import SurpyvalProofs.GammaDirectRunning

/-!
# How fast the second slopes change: age by age

Steps (1) to (3) of Lemma 2 of `docs/proofs/gamma_direct.rst`. From a point `(κ, θ)` a move of the length `t ≤ 1 / (500 q)` in a direction `(a, b)` with `A a² + k b² ≤ 1`; `q = max(1, k^{-1/2})`, `Π = 1 + P`.

* `size_moves`: at any age `Π` changes by a factor of at most 1.0085, and `P` by at most `Π / 100`.
* `slopes_on_the_way`: the first three slopes of `g` are at most `4.2 q Π`, `14 q² Π` and `40 q³ Π`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectThird

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes

/-- `q = max(1, k^{-1/2})`. -/
noncomputable def reach (κ : ℝ) : ℝ := max 1 (1 / √(exp κ))

/-- `Π = 1 + P`. -/
noncomputable def size (κ θ τ : ℝ) : ℝ := 1 + pOf κ θ τ

lemma reach_one (κ : ℝ) : 1 ≤ reach κ := le_max_left _ _

lemma size_one (κ θ τ : ℝ) : 1 ≤ size κ θ τ := by unfold size; linarith [pOf_nonneg κ θ τ]

/-- What is asked of the direction and of the length. -/
structure Way (κ a b t : ℝ) : Prop where
  unit : spread (exp κ) * a ^ 2 + exp κ * b ^ 2 ≤ 1
  low : 0 ≤ t
  short : t ≤ 1 / (500 * reach κ)

section Way

variable {κ θ a b t : ℝ}

lemma Way.sub (h : Way κ a b t) {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ t) : Way κ a b s := ⟨h.unit, h0, h1.trans h.short⟩

lemma way_a (h : spread (exp κ) * a ^ 2 + exp κ * b ^ 2 ≤ 1) : a ^ 2 ≤ 2 ∧ |a| ≤ 1.4143 := by
  have s := (spread_bounds (exp_pos κ)).1
  have p := exp_pos κ
  have e : a ^ 2 ≤ 2 := by
    have : 0 ≤ exp κ * b ^ 2 := by positivity
    nlinarith [sq_nonneg a]
  refine ⟨e, abs_le_of_sq_le_sq (by norm_num; linarith) (by norm_num)⟩

lemma way_b (h : spread (exp κ) * a ^ 2 + exp κ * b ^ 2 ≤ 1) : √(exp κ) * |b| ≤ 1 ∧ |b| ≤ reach κ := by
  have s := (spread_bounds (exp_pos κ)).1
  have p := exp_pos κ
  have e : exp κ * b ^ 2 ≤ 1 := by
    have : 0 ≤ spread (exp κ) * a ^ 2 := by have : 0 < spread (exp κ) := by linarith
                                            positivity
    linarith
  have r : 0 < √(exp κ) := sqrt_pos.2 p
  have e1 : √(exp κ) * |b| ≤ 1 := by
    have : (√(exp κ) * |b|) ^ 2 ≤ 1 ^ 2 := by rw [mul_pow, sq_sqrt p.le, sq_abs, one_pow]; exact e
    exact (sq_le_sq₀ (by positivity) zero_le_one).1 this
  refine ⟨e1, le_trans ?_ (le_max_right _ _)⟩
  rw [le_div_iff₀ r]; linarith

lemma way_t (h : Way κ a b t) : t * reach κ ≤ 1 / 500 ∧ t ≤ 1 / 500 := by
  have q := reach_one κ
  have e : t * reach κ ≤ 1 / 500 := by
    have := mul_le_mul_of_nonneg_right h.short (by linarith : 0 ≤ reach κ)
    refine this.trans (le_of_eq ?_)
    field_simp
  exact ⟨e, (le_mul_of_one_le_right h.low q).trans e⟩

/-- The shape changes by at most 0.3%. -/
lemma way_k (h : Way κ a b t) : exp (κ + t * a) ≤ 1.003 * exp κ ∧ exp κ ≤ 1.003 * exp (κ + t * a) ∧ |t * a| ≤ 0.0029 := by
  have a1 := (way_a h.unit).2
  have t1 := (way_t h).2
  have m : |t * a| ≤ 0.0029 := by
    rw [abs_mul, abs_of_nonneg h.low]
    calc t * |a| ≤ 1 / 500 * 1.4143 := mul_le_mul t1 a1 (abs_nonneg _) (by norm_num)
      _ ≤ 0.0029 := by norm_num
  have c := abs_le.1 m
  have up : ∀ x : ℝ, x ≤ 0.0029 → exp x ≤ 1.003 := fun x hx => by
    have e1 := add_one_le_exp (-x)
    have e2 : exp x * exp (-x) = 1 := by rw [← exp_add]; simp
    have e3 := exp_pos x
    nlinarith
  refine ⟨?_, ?_, m⟩
  · rw [exp_add, mul_comm]; exact mul_le_mul_of_nonneg_right (up _ c.2) (exp_pos _).le
  · have : exp κ = exp (-(t * a)) * exp (κ + t * a) := by rw [← exp_add]; congr 1; ring
    rw [this]; exact mul_le_mul_of_nonneg_right (up _ (by linarith [c.1])) (exp_pos _).le

/-- `|b| k |e| ≤ (2 q + 0.709) Π` on the way. -/
lemma way_e (h : Way κ a b t) (τ : ℝ) (θ' : ℝ) : |b| * |eOf (κ + t * a) θ' τ| ≤ (2 * reach κ + 0.709) * size (κ + t * a) θ' τ := by
  obtain ⟨b1, b2⟩ := way_b h.unit
  have k1 := (way_k h).1
  have p := pOf_nonneg (κ + t * a) θ' τ
  have r := rise_le (κ + t * a) θ' τ
  set P := pOf (κ + t * a) θ' τ with hP
  have hk := exp_pos (κ + t * a)
  have s1 : √(2 * exp (κ + t * a) * P) = √(exp (κ + t * a)) * √(2 * P) := by rw [← sqrt_mul hk.le]; congr 1; ring
  have s2 : √(2 * P) ≤ 0.7072 * (1 + P) := by
    refine sqrt_le_iff.2 ⟨by positivity, ?_⟩
    nlinarith [sq_nonneg (1 - P)]
  have s3 : √(exp (κ + t * a)) ≤ 1.0015 * √(exp κ) := by
    refine sqrt_le_iff.2 ⟨by positivity, ?_⟩
    rw [mul_pow, sq_sqrt (exp_pos κ).le]
    refine k1.trans (mul_le_mul_of_nonneg_right (by norm_num) (exp_pos κ).le)
  have s4 : |b| * √(exp (κ + t * a)) ≤ 1.0015 := by
    have := mul_le_mul_of_nonneg_left s3 (abs_nonneg b)
    linarith
  have s5 : |b| * √(2 * exp (κ + t * a) * P) ≤ 0.709 * (1 + P) := by
    rw [s1, ← mul_assoc]
    calc _ ≤ 1.0015 * (0.7072 * (1 + P)) := mul_le_mul s4 s2 (sqrt_nonneg _) (by norm_num)
      _ ≤ 0.709 * (1 + P) := by nlinarith
  have s6 : |b| * (2 * P) ≤ reach κ * (2 * (1 + P)) := mul_le_mul b2 (by linarith) (by positivity) (by linarith [reach_one κ])
  have := mul_le_mul_of_nonneg_left r (abs_nonneg b)
  unfold size; linarith

/-- **Step (2)**: at a given age `Π` changes by a factor of at most 1.0085 on the way, and `P` by at most `Π / 100`. -/
lemma size_moves (h : Way κ a b t) (θ τ : ℝ) : size (κ + t * a) (θ + t * b) τ ≤ 1.0085 * size κ θ τ ∧ size κ θ τ ≤ 1.0085 * size (κ + t * a) (θ + t * b) τ ∧
    |pOf (κ + t * a) (θ + t * b) τ - pOf κ θ τ| ≤ size κ θ τ / 100 := by
  set c := 4.2 * reach κ with hc
  have q := reach_one κ
  have d : ∀ s, HasDerivAt (fun s => size (κ + s * a) (θ + s * b) τ) (a * pOf (κ + s * a) (θ + s * b) τ - b * eOf (κ + s * a) (θ + s * b) τ) s := fun s => (line_p κ θ a b τ s).const_add 1
  have sl : ∀ s, 0 ≤ s → s ≤ t → |a * pOf (κ + s * a) (θ + s * b) τ - b * eOf (κ + s * a) (θ + s * b) τ| ≤ c * size (κ + s * a) (θ + s * b) τ := fun s h0 h1 => by
    have w := h.sub h0 h1
    have e := way_e w τ (θ + s * b)
    have p := pOf_nonneg (κ + s * a) (θ + s * b) τ
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_nonneg p]
    have a1 := mul_le_mul_of_nonneg_right (way_a h.unit).2 p
    unfold size at e ⊢
    rw [hc]; nlinarith
  have hE : exp (c * t) ≤ 1.0085 := by
    have m : c * t ≤ 0.0084 := by have := (way_t h).1; rw [hc]; linarith
    have e1 := add_one_le_exp (-(c * t))
    have e2 : exp (c * t) * exp (-(c * t)) = 1 := by rw [← exp_add]; simp
    have e3 := exp_pos (c * t)
    nlinarith
  have hp : ∀ s, 0 < size (κ + s * a) (θ + s * b) τ := fun s => by linarith [size_one (κ + s * a) (θ + s * b) τ]
  have de : ∀ (x s : ℝ), HasDerivAt (fun s => exp (x * s)) (x * exp (x * s)) s := fun x s => by
    have := ((hasDerivAt_id s).const_mul x).exp
    refine this.congr_deriv (by simp; ring)
  have down : AntitoneOn (fun s => size (κ + s * a) (θ + s * b) τ * exp (-c * s)) (Icc 0 t) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc 0 t) (f' := fun s => (a * pOf (κ + s * a) (θ + s * b) τ - b * eOf (κ + s * a) (θ + s * b) τ) * exp (-c * s) + size (κ + s * a) (θ + s * b) τ * (-c * exp (-c * s)))
      (fun s _ => ((d s).mul (de (-c) s)).continuousAt.continuousWithinAt) (fun s _ => ((d s).mul (de (-c) s)).hasDerivWithinAt) fun s hs => ?_
    have hs := interior_subset hs
    have := (abs_le.1 (sl s hs.1 hs.2)).2
    have e := exp_pos (-c * s)
    nlinarith
  have up : MonotoneOn (fun s => size (κ + s * a) (θ + s * b) τ * exp (c * s)) (Icc 0 t) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 t) (f' := fun s => (a * pOf (κ + s * a) (θ + s * b) τ - b * eOf (κ + s * a) (θ + s * b) τ) * exp (c * s) + size (κ + s * a) (θ + s * b) τ * (c * exp (c * s)))
      (fun s _ => ((d s).mul (de c s)).continuousAt.continuousWithinAt) (fun s _ => ((d s).mul (de c s)).hasDerivWithinAt) fun s hs => ?_
    have hs := interior_subset hs
    have := (abs_le.1 (sl s hs.1 hs.2)).1
    have e := exp_pos (c * s)
    nlinarith
  have d1 := down (left_mem_Icc.2 h.low) (right_mem_Icc.2 h.low) h.low
  have u1 := up (left_mem_Icc.2 h.low) (right_mem_Icc.2 h.low) h.low
  simp only [zero_mul, add_zero, mul_zero, exp_zero, mul_one] at d1 u1
  have r1 : size (κ + t * a) (θ + t * b) τ ≤ 1.0085 * size κ θ τ := by
    have e2 : exp (-c * t) * exp (c * t) = 1 := by rw [← exp_add]; simp
    have := mul_le_mul_of_nonneg_right d1 (exp_pos (c * t)).le
    rw [mul_assoc, e2, mul_one] at this
    have p := size_one κ θ τ
    exact this.trans (by rw [mul_comm]; gcongr)
  have r2 : size κ θ τ ≤ 1.0085 * size (κ + t * a) (θ + t * b) τ := u1.trans (by rw [mul_comm]; have := hp t; gcongr)
  refine ⟨r1, r2, ?_⟩
  unfold size at r1 r2 ⊢
  have p := pOf_nonneg κ θ τ
  have p' := pOf_nonneg (κ + t * a) (θ + t * b) τ
  rw [abs_le]; constructor <;> linarith

/-- **Step (3)**: the slopes of `g` on the way. -/
lemma slopes_on_the_way (h : Way κ a b t) (θ' τ : ℝ) : |gOne a b (κ + t * a) θ' τ| ≤ 4.2 * reach κ * size (κ + t * a) θ' τ ∧ |gTwo a b (κ + t * a) θ' τ| ≤ 14 * reach κ ^ 2 * size (κ + t * a) θ' τ ∧
    |gThree a b (κ + t * a) θ' τ| ≤ 40 * reach κ ^ 3 * size (κ + t * a) θ' τ := by
  have hk := exp_pos (κ + t * a)
  have q := reach_one κ
  obtain ⟨a2, a1⟩ := way_a h.unit
  obtain ⟨b1, b2⟩ := way_b h.unit
  have e := way_e h τ θ'
  have p := pOf_nonneg (κ + t * a) θ' τ
  obtain ⟨m1, m2⟩ := beta_bounds hk
  obtain ⟨s1, s2⟩ := spread_bounds hk
  obtain ⟨t1, t2⟩ := spread_slope_bounds hk
  have t3 : 1 / √12 ≤ 1 / 2 := one_div_le_one_div_of_le two_pos (le_sqrt_of_sq_le (by norm_num))
  set Q := size (κ + t * a) θ' τ with hQ
  have hQe : Q = 1 + pOf (κ + t * a) θ' τ := rfl
  have hQ1 : 1 ≤ Q := by linarith
  set r := reach κ with hr
  have g1 : |beta (exp (κ + t * a)) - pOf (κ + t * a) θ' τ| ≤ Q := abs_le.2 ⟨by linarith, by linarith⟩
  have g2 : |beta (exp (κ + t * a)) - spread (exp (κ + t * a)) - pOf (κ + t * a) θ' τ| ≤ Q := abs_le.2 ⟨by linarith, by linarith⟩
  have g3 : |beta (exp (κ + t * a)) - spread (exp (κ + t * a)) - exp (κ + t * a) * spreadSlope (exp (κ + t * a)) - pOf (κ + t * a) θ' τ| ≤ Q := abs_le.2 ⟨by linarith, by linarith⟩
  have ha := abs_nonneg a
  have hb := abs_nonneg b
  have r2 : r ≤ r ^ 2 := le_self_pow₀ q (by norm_num)
  have r3 : r ^ 2 ≤ r ^ 3 := pow_le_pow_right₀ q (by norm_num)
  have e' : |b| * |eOf (κ + t * a) θ' τ| ≤ 2.709 * r * Q := e.trans (mul_le_mul_of_nonneg_right (by linarith) (by linarith))
  -- `b² (k + k e)`
  have f : b ^ 2 * |exp (κ + t * a) + eOf (κ + t * a) θ' τ| ≤ 3.72 * r ^ 2 * Q := by
    have f1 : b ^ 2 * exp (κ + t * a) ≤ 1.003 := by
      have k1 := (way_k h).1
      have : b ^ 2 * exp κ ≤ 1 := by
        have : (√(exp κ) * |b|) ^ 2 ≤ 1 := pow_le_one₀ (by positivity) b1
        rw [mul_pow, sq_sqrt (exp_pos κ).le, sq_abs] at this; linarith
      have := mul_le_mul_of_nonneg_left k1 (sq_nonneg b)
      linarith
    have f2 : b ^ 2 * |eOf (κ + t * a) θ' τ| ≤ r * (2.709 * r * Q) := by
      rw [← sq_abs b, pow_two, mul_assoc]; exact mul_le_mul b2 e' (by positivity) (by linarith)
    have f3 : |exp (κ + t * a) + eOf (κ + t * a) θ' τ| ≤ exp (κ + t * a) + |eOf (κ + t * a) θ' τ| := (abs_add_le _ _).trans (by rw [abs_of_pos hk])
    have f4 := mul_le_mul_of_nonneg_left f3 (sq_nonneg b)
    have f5 : 1 ≤ r ^ 2 * Q := one_le_mul_of_one_le_of_one_le (one_le_pow₀ q) hQ1
    nlinarith
  have rQ : 0 ≤ r * Q := by positivity
  have r2Q : r * Q ≤ r ^ 2 * Q := mul_le_mul_of_nonneg_right r2 (by linarith)
  have r3Q : r ^ 2 * Q ≤ r ^ 3 * Q := mul_le_mul_of_nonneg_right r3 (by linarith)
  have r1Q : Q ≤ r * Q := le_mul_of_one_le_left (by linarith) q
  refine ⟨?_, ?_, ?_⟩
  · unfold gOne
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    have := mul_le_mul a1 g1 (abs_nonneg _) (by norm_num)
    linarith
  · unfold gTwo
    refine (abs_sub _ _).trans ((add_le_add_left (abs_add_le _ _) _).trans ?_)
    have h1 : |a ^ 2 * (beta (exp (κ + t * a)) - spread (exp (κ + t * a)) - pOf (κ + t * a) θ' τ)| ≤ 2 * Q := by
      rw [abs_mul, abs_of_nonneg (sq_nonneg a)]; exact mul_le_mul a2 g2 (abs_nonneg _) (by norm_num)
    have h2 : |2 * a * b * eOf (κ + t * a) θ' τ| ≤ 2 * 1.4143 * (2.709 * r * Q) := by
      rw [show 2 * a * b * eOf (κ + t * a) θ' τ = 2 * a * (b * eOf (κ + t * a) θ' τ) by ring, abs_mul, abs_mul, abs_mul, abs_two]
      exact mul_le_mul (by linarith) e' (by positivity) (by norm_num)
    have h3 : |b ^ 2 * (exp (κ + t * a) + eOf (κ + t * a) θ' τ)| ≤ 3.72 * r ^ 2 * Q := by rw [abs_mul, abs_of_nonneg (sq_nonneg b)]; exact f
    linarith
  · unfold gThree
    have h1 : |a ^ 3 * (beta (exp (κ + t * a)) - spread (exp (κ + t * a)) - exp (κ + t * a) * spreadSlope (exp (κ + t * a)) - pOf (κ + t * a) θ' τ)| ≤ 2.83 * Q := by
      rw [abs_mul, abs_pow]
      refine mul_le_mul ?_ g3 (abs_nonneg _) (by norm_num)
      calc |a| ^ 3 ≤ 1.4143 ^ 3 := pow_le_pow_left₀ ha a1 3
        _ ≤ 2.83 := by norm_num
    have h2 : |3 * a ^ 2 * b * eOf (κ + t * a) θ' τ| ≤ 6 * (2.709 * r * Q) := by
      rw [show 3 * a ^ 2 * b * eOf (κ + t * a) θ' τ = 3 * a ^ 2 * (b * eOf (κ + t * a) θ' τ) by ring, abs_mul, abs_mul b, abs_of_nonneg (by positivity : 0 ≤ 3 * a ^ 2)]
      exact mul_le_mul (by linarith) e' (by positivity) (by norm_num)
    have h3 : |3 * a * b ^ 2 * (exp (κ + t * a) + eOf (κ + t * a) θ' τ)| ≤ 3 * 1.4143 * (3.72 * r ^ 2 * Q) := by
      rw [show 3 * a * b ^ 2 * (exp (κ + t * a) + eOf (κ + t * a) θ' τ) = 3 * a * (b ^ 2 * (exp (κ + t * a) + eOf (κ + t * a) θ' τ)) by ring, abs_mul, abs_mul, abs_mul (b ^ 2), abs_of_nonneg (sq_nonneg b),
        abs_of_pos (by norm_num : (0 : ℝ) < 3)]
      exact mul_le_mul (by linarith) f (by positivity) (by norm_num)
    have h4 : |b ^ 3 * (exp (κ + t * a) + eOf (κ + t * a) θ' τ)| ≤ r * (3.72 * r ^ 2 * Q) := by
      rw [show b ^ 3 * (exp (κ + t * a) + eOf (κ + t * a) θ' τ) = b * (b ^ 2 * (exp (κ + t * a) + eOf (κ + t * a) θ' τ)) by ring, abs_mul, abs_mul (b ^ 2), abs_of_nonneg (sq_nonneg b)]
      exact mul_le_mul b2 f (by positivity) (by linarith)
    refine (abs_add_le _ _).trans ((add_le_add_left ((abs_sub _ _).trans (add_le_add_left (abs_add_le _ _) _)) _).trans ?_)
    linarith

end Way

end Surpyval.GammaDirectThird

#print axioms Surpyval.GammaDirectThird.slopes_on_the_way
