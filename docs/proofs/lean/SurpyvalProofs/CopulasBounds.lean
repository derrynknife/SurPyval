import SurpyvalProofs.CopulasFrank

/-!
# Bounds on the densities

`docs/proofs/copulas.rst`, Lemma 1: a bound on the log density of the series seen, for each of the
four families, that is concave in `θ`. `u0` is the smallest probability seen, `l` the others; `k` is
`l.length + 1`.
-/

open Set Polynomial

namespace Surpyval.CopulasBounds

open CopulasRows

/-- The log density of the series seen at `u0` and at `l`. -/
noncomputable def logDen (G : Gen) (u0 : ℝ) (l : List ℝ) : ℝ := Real.log (G.like ⟨u0 :: l, []⟩)

lemma legal_seen {u0 : ℝ} {l : List ℝ} (h0 : u0 ∈ Ioo (0 : ℝ) 1) (hl : ∀ v ∈ l, u0 ≤ v ∧ v < 1) :
    (⟨u0 :: l, []⟩ : Says).Legal :=
  ⟨fun v hv => by
    rcases List.mem_cons.mp hv with rfl | hv
    · exact h0
    · exact ⟨h0.1.trans_le (hl v hv).1, (hl v hv).2⟩, fun _ h => by simp at h⟩

lemma like_seen (G : Gen) (u0 : ℝ) (l : List ℝ) : G.like ⟨u0 :: l, []⟩
    = G.g u0 * (l.map G.g).prod * G.D (l.length + 1) (G.tau u0 + (l.map G.tau).sum) := by
  simp [Gen.like, rng]

lemma log_prod {l : List ℝ} {f : ℝ → ℝ} (h : ∀ v ∈ l, 0 < f v) :
    Real.log (l.map f).prod = (l.map fun v => Real.log (f v)).sum := by
  induction l with
  | nil => simp
  | cons v l ih =>
    have hl := fun w hw => h w (List.mem_cons_of_mem _ hw)
    have p : 0 < (l.map f).prod := List.prod_pos fun x hx => by
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx; exact hl w hw
    simp only [List.map_cons, List.prod_cons, List.sum_cons]
    rw [Real.log_mul (h v List.mem_cons_self).ne' p.ne', ih hl]

lemma sum_affine (l : List ℝ) (f : ℝ → ℝ) (a b : ℝ) :
    (l.map fun v => a * f v + b).sum = a * (l.map f).sum + l.length * b := by
  induction l with
  | nil => simp
  | cons v l ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; push_cast; ring

/-! ## Clayton -/

/-- **Lemma 1** of copulas.rst, Clayton, `x = -log u`. -/
theorem clayton_density {θ u0 : ℝ} {l : List ℝ} (h : 0 < θ) (h0 : u0 ∈ Ioo (0 : ℝ) 1)
    (hl : ∀ v ∈ l, u0 ≤ v ∧ v < 1) :
    logDen (clayton θ) u0 l ≤ ∑ i ∈ Finset.range (l.length + 1), Real.log (1 + i * θ)
      - θ * (l.map fun v => -Real.log u0 - -Real.log v).sum + (l.map fun v => -Real.log v).sum := by
  have pos : ∀ v ∈ l, 0 < v := fun v hv => h0.1.trans_le (hl v hv).1
  have ge : 0 ≤ θ * (l.map (clayton θ).tau).sum := by
    refine mul_nonneg h.le (List.sum_nonneg fun x hx => ?_)
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hx
    exact ((clayton_good h).falls.pos ⟨pos v hv, (hl v hv).2⟩).le
  have E : u0 ^ (-θ) ≤ 1 + θ * ((clayton θ).tau u0 + (l.map (clayton θ).tau).sum) := by
    have : θ * (clayton θ).tau u0 = u0 ^ (-θ) - 1 := by
      simp only [clayton]; exact mul_div_cancel₀ _ h.ne'
    rw [mul_add, this]; linarith
  have pu := Real.rpow_pos_of_pos h0.1 (-θ)
  have gp : ∀ v ∈ l, 0 < (clayton θ).g v := fun v hv => Real.rpow_pos_of_pos (pos v hv) _
  have pp : 0 < (l.map (clayton θ).g).prod := List.prod_pos fun x hx => by
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx; exact gp w hw
  have cp : 0 < ∏ i ∈ Finset.range (l.length + 1), (1 + (i : ℝ) * θ) :=
    Finset.prod_pos fun i _ => by positivity
  have g0 := (clayton_good h).gpos u0 h0
  have ge' := (mul_nonneg_iff_of_pos_left h).mp ge
  rw [logDen, like_seen, Real.log_mul (mul_pos g0 pp).ne' ((clayton_good h).pos _ _
    (add_pos_of_pos_of_nonneg ((clayton_good h).falls.pos h0) ge')).ne',
    Real.log_mul g0.ne' pp.ne', log_prod gp]
  simp only [clayton] at E ⊢
  rw [Real.log_mul cp.ne' (Real.rpow_pos_of_pos (pu.trans_le E) _).ne', Real.log_prod
    (fun i _ => by positivity), Real.log_rpow (pu.trans_le E), Real.log_rpow h0.1]
  have lE := Real.log_le_log pu E
  rw [Real.log_rpow h0.1] at lE
  have e1 : (l.map fun v => Real.log (v ^ (-θ - 1))) = l.map fun v => (θ + 1) * -Real.log v + 0 :=
    List.map_congr_left fun v hv => by rw [Real.log_rpow (pos v hv)]; ring
  have e2 : (l.map fun v => -Real.log u0 - -Real.log v)
      = l.map fun v => (-1) * -Real.log v + -Real.log u0 :=
    List.map_congr_left fun v _ => by ring
  rw [e1, e2, sum_affine, sum_affine]
  have neg : -(1 / θ) - ((l.length + 1 : ℕ) : ℝ) ≤ 0 := by
    have : 0 < 1 / θ := by positivity
    have := Nat.cast_nonneg (α := ℝ) (l.length + 1)
    linarith
  have m := mul_le_mul_of_nonpos_left lE neg
  have e3 : (-(1 / θ) - ((l.length + 1 : ℕ) : ℝ)) * (-θ * Real.log u0)
      = Real.log u0 + ((l.length : ℝ) + 1) * θ * Real.log u0 := by
    have := h.ne'; push_cast; field_simp; ring
  rw [e3] at m
  linarith

/-! ## Gumbel -/

/-- For `k ≥ 1` there is no constant in `q_k`. -/
lemma gumbelPoly_zero (θ : ℝ) (k : ℕ) : (gumbelPoly θ (k + 1)).coeff 0 = 0 := by
  induction k with
  | zero => simp [gumbelPoly]
  | succ k ih =>
    have : (gumbelPoly θ (k + 1 + 1)).coeff 0
        = (k + 1 : ℕ) * θ * (gumbelPoly θ (k + 1)).coeff 0 := by
      rw [gumbelPoly]; simp [add_mul]
    rw [this, ih, mul_zero]

/-- `q ≤ A q'` for a polynomial without a constant whose coefficients are not negative. -/
lemma le_deriv {q : ℝ[X]} (h : ∀ j, 0 ≤ q.coeff j) (h0 : q.coeff 0 = 0) {a : ℝ} (ha : 0 ≤ a) :
    q.eval a ≤ a * (derivative q).eval a := by
  have e : a * (derivative q).eval a = ∑ j ∈ Finset.range (q.natDegree + 1), q.coeff j * a ^ j * j := by
    rw [derivative_eval, sum_over_range _ (fun n => by simp), Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    cases j with
    | zero => simp
    | succ j => simp only [Nat.add_one_sub_one, pow_succ]; ring
  rw [e, eval_eq_sum_range]
  refine Finset.sum_le_sum fun j _ => ?_
  cases j with
  | zero => simp [h0]
  | succ j =>
    have : (1 : ℝ) ≤ ((j + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le j)
    exact le_mul_of_one_le_right (mul_nonneg (h _) (pow_nonneg ha _)) this

lemma gumbelPoly_le {θ : ℝ} (h : 1 ≤ θ) (k : ℕ) {a : ℝ} (ha : 0 < a) :
    (gumbelPoly θ (k + 1)).eval a ≤ a * ∏ i ∈ Finset.range k, ((i + 1 : ℝ) * θ - 1 + a) := by
  induction k with
  | zero => simp [gumbelPoly]
  | succ k ih =>
    have d := le_deriv (gumbelPoly_coeff h (k + 1)).1 (gumbelPoly_zero θ k) ha.le
    have p : 0 ≤ (k + 1 : ℝ) * θ - 1 + a := by nlinarith [Nat.cast_nonneg (α := ℝ) k]
    rw [gumbelPoly, Finset.prod_range_succ]
    simp only [eval_sub, eval_mul, eval_add, eval_C, eval_X]
    push_cast
    calc ((k + 1 : ℝ) * θ + a) * (gumbelPoly θ (k + 1)).eval a
          - a * (derivative (gumbelPoly θ (k + 1))).eval a
        ≤ (gumbelPoly θ (k + 1)).eval a * ((k + 1 : ℝ) * θ - 1 + a) := by linarith
      _ ≤ _ := by
        rw [← mul_assoc]; exact mul_le_mul_of_nonneg_right ih p

/-- **Lemma 1** of copulas.rst, Gumbel, `x = -log u`, with at least two series seen. -/
theorem gumbel_density {θ u0 : ℝ} {l : List ℝ} (h : 1 ≤ θ) (h0 : u0 ∈ Ioo (0 : ℝ) 1)
    (hl : ∀ v ∈ l, u0 ≤ v ∧ v < 1) :
    logDen (gumbel θ) u0 l ≤ ∑ i ∈ Finset.range l.length,
        Real.log ((i + 1 : ℝ) * θ - 1 + (l.length + 1) * -Real.log u0)
      - (θ - 1) * (l.map fun v => Real.log (-Real.log u0) - Real.log (-Real.log v)).sum
      - l.length * Real.log (-Real.log u0) + (l.map fun v => -Real.log v).sum := by
  have hθ : 0 < θ := by linarith
  have g := gumbel_good h
  have pos : ∀ v ∈ l, 0 < v := fun v hv => h0.1.trans_le (hl v hv).1
  have x0 : 0 < -Real.log u0 := neg_pos.mpr (Real.log_neg h0.1 h0.2)
  have xv : ∀ v ∈ l, 0 < -Real.log v := fun v hv => neg_pos.mpr (Real.log_neg (pos v hv) (hl v hv).2)
  set x := -Real.log u0 with hx
  set T := (gumbel θ).tau u0 + (l.map (gumbel θ).tau).sum with hT
  have t0 : (gumbel θ).tau u0 = x ^ θ := rfl
  have sum0 : 0 ≤ (l.map (gumbel θ).tau).sum := List.sum_nonneg fun y hy => by
    obtain ⟨v, hv, rfl⟩ := List.mem_map.mp hy
    exact (g.falls.pos ⟨pos v hv, (hl v hv).2⟩).le
  have sum1 : (l.map (gumbel θ).tau).sum ≤ l.length * x ^ θ := by
    clear hT sum0
    induction l with
    | nil => simp
    | cons v l ih =>
      have a := ih (fun w hw => hl w (List.mem_cons_of_mem _ hw))
        (fun w hw => pos w (List.mem_cons_of_mem _ hw))
        (fun w hw => xv w (List.mem_cons_of_mem _ hw))
      have b : (gumbel θ).tau v ≤ x ^ θ := Real.rpow_le_rpow (xv v List.mem_cons_self).le
        (neg_le_neg (Real.log_le_log h0.1 (hl v List.mem_cons_self).1)) hθ.le
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      push_cast
      linarith
  have px := Real.rpow_pos_of_pos x0 θ
  have Tp : 0 < T := by rw [hT, t0]; linarith
  set A := T ^ (1 / θ) with hA
  have Ap : 0 < A := Real.rpow_pos_of_pos Tp _
  have root : ∀ y > (0 : ℝ), (y ^ θ) ^ (1 / θ) = y := fun y hy => by
    rw [← Real.rpow_mul hy.le, mul_one_div_cancel hθ.ne', Real.rpow_one]
  have A0 : x ≤ A := by
    rw [← root x x0]
    exact Real.rpow_le_rpow px.le (by rw [hT, t0]; linarith) (by positivity)
  have A1 : A ≤ (l.length + 1) * x := by
    have kp : (0 : ℝ) < l.length + 1 := by positivity
    rw [← root ((l.length + 1) * x) (by positivity)]
    refine Real.rpow_le_rpow Tp.le ?_ (by positivity)
    rw [Real.mul_rpow kp.le x0.le]
    have : (l.length + 1 : ℝ) ≤ (l.length + 1 : ℝ) ^ θ := by
      have one : (1 : ℝ) ≤ l.length + 1 := by linarith [Nat.cast_nonneg (α := ℝ) l.length]
      simpa using Real.rpow_le_rpow_of_exponent_le one h
    calc T ≤ (l.length + 1) * x ^ θ := by rw [hT, t0]; linarith
      _ ≤ _ := mul_le_mul_of_nonneg_right this px.le
  have logT : Real.log T = θ * Real.log A := by
    rw [hA, Real.log_rpow Tp]; field_simp
  have fac : ∀ i ∈ Finset.range l.length, 0 < (i + 1 : ℝ) * θ - 1 + A := fun i _ => by
    nlinarith [Nat.cast_nonneg (α := ℝ) i]
  have q := gumbelPoly_le h l.length Ap
  have qp := gumbelPoly_pos h (l.length + 1) Ap
  have lq := Real.log_le_log qp q
  rw [Real.log_mul Ap.ne' (Finset.prod_pos fac).ne', Real.log_prod fun i hi => (fac i hi).ne'] at lq
  have lq' : ∑ i ∈ Finset.range l.length, Real.log ((i + 1 : ℝ) * θ - 1 + A)
      ≤ ∑ i ∈ Finset.range l.length, Real.log ((i + 1 : ℝ) * θ - 1 + (l.length + 1) * x) :=
    Finset.sum_le_sum fun i hi => Real.log_le_log (fac i hi) (by linarith)
  have gp : ∀ v ∈ l, 0 < (gumbel θ).g v := fun v hv => g.gpos v ⟨pos v hv, (hl v hv).2⟩
  have pp : 0 < (l.map (gumbel θ).g).prod := List.prod_pos fun x hx => by
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx; exact gp w hw
  have lg : ∀ v : ℝ, 0 < v → 0 < -Real.log v →
      Real.log ((gumbel θ).g v) = Real.log θ + (θ - 1) * Real.log (-Real.log v) + -Real.log v := by
    intro v hv hv'
    simp only [gumbel]
    rw [Real.log_mul (by positivity) (by positivity), Real.log_mul hθ.ne' (by positivity),
      Real.log_rpow hv', Real.log_inv]
  rw [logDen, like_seen, Real.log_mul (mul_pos (g.gpos u0 h0) pp).ne' (g.pos _ _ Tp).ne',
    Real.log_mul (g.gpos u0 h0).ne' pp.ne', log_prod gp, lg u0 h0.1 x0]
  have lD : Real.log ((gumbel θ).D (l.length + 1) T) = -((l.length + 1 : ℕ) * (Real.log θ + Real.log T))
      + (-A + Real.log ((gumbelPoly θ (l.length + 1)).eval A)) := by
    simp only [gumbel]
    rw [Real.log_mul (by positivity) (mul_pos (Real.exp_pos _) qp).ne', Real.log_inv,
      Real.log_pow, Real.log_mul hθ.ne' Tp.ne', Real.log_mul (Real.exp_ne_zero _) qp.ne',
      Real.log_exp]
  rw [lD, logT]
  have e1 : (l.map fun v => Real.log ((gumbel θ).g v)).sum
      = l.length * Real.log θ + (θ - 1) * (l.map fun v => Real.log (-Real.log v)).sum
        + (l.map fun v => -Real.log v).sum := by
    clear lq lq' q qp lD logT A0 A1 fac hA hT sum0 sum1 Ap Tp pp gp
    induction l with
    | nil => simp
    | cons v l ih =>
      have := ih (fun w hw => hl w (List.mem_cons_of_mem _ hw))
        (fun w hw => pos w (List.mem_cons_of_mem _ hw))
        (fun w hw => xv w (List.mem_cons_of_mem _ hw))
      simp only [List.map_cons, List.sum_cons, List.length_cons, this,
        lg v (pos v List.mem_cons_self) (xv v List.mem_cons_self)]
      push_cast; ring
  have e2 : (l.map fun v => Real.log x - Real.log (-Real.log v)).sum
      = l.length * Real.log x - (l.map fun v => Real.log (-Real.log v)).sum := by
    have : (l.map fun v => Real.log x - Real.log (-Real.log v))
        = l.map fun v => (-1) * Real.log (-Real.log v) + Real.log x :=
      List.map_congr_left fun v _ => by ring
    rw [this, sum_affine]; ring
  rw [e1, e2]
  have lA := Real.log_le_log x0 A0
  have k1 : 0 ≤ ((l.length : ℝ) + 1) * θ - 1 := by nlinarith [Nat.cast_nonneg (α := ℝ) l.length]
  have m := mul_le_mul_of_nonneg_left lA k1
  push_cast
  nlinarith

/-! ## Joe and Frank -/

lemma joePoly_degree (s : ℝ) (k : ℕ) : (joePoly s k).natDegree ≤ k + 1 := by
  induction k with
  | zero => simp [joePoly]
  | succ k ih =>
    have d := (natDegree_derivative_le (joePoly s k)).trans (Nat.sub_le_sub_right ih 1)
    rw [joePoly]
    refine (natDegree_sub_le _ _).trans (max_le ?_ ?_)
    · refine natDegree_mul_le.trans ?_
      have : (X * (1 + X) : ℝ[X]).natDegree ≤ 2 := by compute_degree
      omega
    · refine natDegree_mul_le.trans ?_
      have : (C s * X : ℝ[X]).natDegree ≤ 1 := by compute_degree
      omega

/-- `z P' ≤ n P` for a polynomial of degree at most `n` whose coefficients are not negative. -/
lemma deriv_le {q : ℝ[X]} (h : ∀ j, 0 ≤ q.coeff j) {n : ℕ} (hn : q.natDegree ≤ n) {a : ℝ}
    (ha : 0 ≤ a) : a * (derivative q).eval a ≤ n * q.eval a := by
  have e : a * (derivative q).eval a = ∑ j ∈ Finset.range (q.natDegree + 1), q.coeff j * a ^ j * j := by
    rw [derivative_eval, sum_over_range _ (fun n => by simp), Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    cases j with
    | zero => simp
    | succ j => simp only [Nat.add_one_sub_one, pow_succ]; ring
  rw [e, eval_eq_sum_range, Finset.mul_sum]
  refine Finset.sum_le_sum fun j hj => ?_
  have : (j : ℝ) ≤ n := by
    exact_mod_cast (Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)).trans hn
  rw [mul_comm (n : ℝ)]
  exact mul_le_mul_of_nonneg_left this (mul_nonneg (h _) (pow_nonneg ha _))

/-- `P_{k+1} ≤ k! z (1 + z)^k`. -/
lemma joePoly_le {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) (k : ℕ) {z : ℝ} (hz : 0 < z) :
    (joePoly s k).eval z ≤ k.factorial * (z * (1 + z) ^ k) := by
  induction k with
  | zero => simp [joePoly]
  | succ k ih =>
    have d := deriv_le (joePoly_coeff h1 k).1 (joePoly_degree s k) hz.le
    have p := (joePoly_pos h1 k hz).le
    rw [joePoly]
    simp only [eval_sub, eval_mul, eval_add, eval_C, eval_X, eval_one]
    push_cast at d
    calc z * (1 + z) * (derivative (joePoly s k)).eval z - s * z * (joePoly s k).eval z
        ≤ (1 + z) * (z * (derivative (joePoly s k)).eval z) := by
          nlinarith [mul_nonneg (mul_nonneg h0 hz.le) p]
      _ ≤ (1 + z) * ((k + 1) * (joePoly s k).eval z) :=
          mul_le_mul_of_nonneg_left d (by linarith)
      _ ≤ (1 + z) * ((k + 1) * (k.factorial * (z * (1 + z) ^ k))) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ih (by positivity)) (by linarith)
      _ = _ := by rw [Nat.factorial_succ]; push_cast; ring

/-- In `p`, `z = p / (1 - p)`. -/
lemma odds_bound {s p : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1) (k : ℕ) (hp : 0 < p) (hp1 : p < 1) :
    (joePoly s k).eval (p / (1 - p)) ≤ k.factorial * (p / (1 - p) ^ (k + 1)) := by
  have q : 0 < 1 - p := by linarith
  refine (joePoly_le h0 h1 k (div_pos hp q)).trans (le_of_eq ?_)
  have : 1 + p / (1 - p) = 1 / (1 - p) := by field_simp; ring
  rw [this, one_div, inv_pow, pow_succ]
  field_simp

lemma exp_sum_logs {l : List ℝ} {f : ℝ → ℝ} (h : ∀ v ∈ l, 0 < f v) :
    Real.exp (-(l.map fun v => -Real.log (f v)).sum) = (l.map f).prod := by
  induction l with
  | nil => simp
  | cons v l ih =>
    simp only [List.map_cons, List.sum_cons, List.prod_cons, neg_add, neg_neg, Real.exp_add]
    rw [ih fun w hw => h w (List.mem_cons_of_mem _ hw), Real.exp_log (h v List.mem_cons_self)]

lemma prod_le_one' {l : List ℝ} {f : ℝ → ℝ} (h : ∀ v ∈ l, 0 < f v ∧ f v ≤ 1) :
    0 < (l.map f).prod ∧ (l.map f).prod ≤ 1 := by
  induction l with
  | nil => simp
  | cons v l ih =>
    obtain ⟨a, b⟩ := ih fun w hw => h w (List.mem_cons_of_mem _ hw)
    obtain ⟨c, d⟩ := h v List.mem_cons_self
    simp only [List.map_cons, List.prod_cons]
    exact ⟨mul_pos c a, (mul_le_mul d b a.le zero_le_one).trans_eq (one_mul 1)⟩

lemma prod_div {l : List ℝ} {f g : ℝ → ℝ} :
    (l.map fun v => f v / g v).prod = (l.map f).prod / (l.map g).prod := by
  induction l with
  | nil => simp
  | cons v l ih => simp only [List.map_cons, List.prod_cons, ih, mul_div_mul_comm]

/-- **Lemma 1** of copulas.rst, Joe, `x = -log (1 - u)`. -/
theorem joe_density {θ u0 : ℝ} {l : List ℝ} (h : 1 ≤ θ) (h0 : u0 ∈ Ioo (0 : ℝ) 1)
    (hl : ∀ v ∈ l, u0 ≤ v ∧ v < 1) :
    logDen (joe θ) u0 l ≤ Real.log l.length.factorial + l.length * Real.log θ
      - (θ - 1) * (l.map fun v => -Real.log (1 - v) - -Real.log (1 - u0)).sum
      + l.length * -Real.log (1 - u0) := by
  have hθ : 0 < θ := by linarith
  have g := joe_good h
  have pos : ∀ v ∈ l, 0 < v := fun v hv => h0.1.trans_le (hl v hv).1
  -- `w v = (1 - v)^θ`
  have wb : ∀ v : ℝ, 0 < v → v < 1 → 0 < (1 - v) ^ θ ∧ (1 - v) ^ θ < 1 := fun v a b =>
    ⟨Real.rpow_pos_of_pos (by linarith) _, Real.rpow_lt_one (by linarith) (by linarith) hθ⟩
  obtain ⟨w0, w1⟩ := wb u0 h0.1 h0.2
  have fb : ∀ v ∈ l, 0 < 1 - (1 - v) ^ θ ∧ 1 - (1 - v) ^ θ ≤ 1 := fun v hv => by
    obtain ⟨a, b⟩ := wb v (pos v hv) (hl v hv).2
    exact ⟨by linarith, by linarith⟩
  obtain ⟨q0, q1⟩ := prod_le_one' fb
  set Q := (l.map fun v => 1 - (1 - v) ^ θ).prod with hQ
  set p := (1 - (1 - u0) ^ θ) * Q with hp
  have p0 : 0 < p := mul_pos (by linarith) q0
  have p1 : p ≤ 1 - (1 - u0) ^ θ := mul_le_of_le_one_right (by linarith) q1
  have p2 : 0 < 1 - p := by linarith
  have ex : Real.exp (-((joe θ).tau u0 + (l.map (joe θ).tau).sum)) = p := by
    simp only [joe]
    rw [neg_add, Real.exp_add, neg_neg, Real.exp_log (by linarith),
      exp_sum_logs fun v hv => (fb v hv).1]
  -- the density, bounded
  have B : (joe θ).like ⟨u0 :: l, []⟩ ≤ l.length.factorial * θ ^ l.length
      * ((1 - u0) ^ (θ - 1) * (l.map fun v => (1 - v) ^ (θ - 1)).prod)
      * (1 - p) ^ (1 / θ - (l.length + 1 : ℕ)) := by
    rw [like_seen]
    have D : (joe θ).D (l.length + 1) ((joe θ).tau u0 + (l.map (joe θ).tau).sum)
        ≤ (1 - p) ^ (1 / θ) * (l.length.factorial * (p / (1 - p) ^ (l.length + 1))) / θ := by
      change (1 - Real.exp (-((joe θ).tau u0 + (l.map (joe θ).tau).sum))) ^ (1 / θ)
        * (joePoly (1 / θ) l.length).eval _ / θ ≤ _
      rw [ex]
      refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ?_
        (Real.rpow_nonneg p2.le _)) hθ.le
      exact odds_bound (by positivity) ((div_le_one hθ).mpr h) _ p0 (by linarith)
    have gg : (joe θ).g u0 * (l.map (joe θ).g).prod = θ ^ (l.length + 1)
        * ((1 - u0) ^ (θ - 1) * (l.map fun v => (1 - v) ^ (θ - 1)).prod) / p := by
      have : (l.map (joe θ).g).prod
          = θ ^ l.length * (l.map fun v => (1 - v) ^ (θ - 1)).prod / Q := by
        change (l.map fun v => θ * (1 - v) ^ (θ - 1) / (1 - (1 - v) ^ θ)).prod = _
        rw [prod_div]
        congr 1
        clear * -
        induction l with
        | nil => simp
        | cons v l ih => simp only [List.map_cons, List.prod_cons, ih, List.length_cons]; ring
      rw [this, hp]
      change θ * (1 - u0) ^ (θ - 1) / (1 - (1 - u0) ^ θ) * _ = _
      rw [div_mul_div_comm]
      congr 1; ring
    have np : 0 ≤ (joe θ).g u0 * (l.map (joe θ).g).prod := by
      have := g.prod_g_pos (legal_seen h0 hl).1
      simpa using this.le
    refine (mul_le_mul_of_nonneg_left D np).trans (le_of_eq ?_)
    rw [gg, Real.rpow_sub p2, Real.rpow_natCast, pow_succ θ]
    have := p0.ne'
    have := hθ.ne'
    have := (pow_pos p2 (l.length + 1)).ne'
    field_simp
  have lk := g.like_pos (legal_seen h0 hl)
  have s0 : ∀ v ∈ l, 0 < (1 - v) ^ (θ - 1) := fun v hv =>
    Real.rpow_pos_of_pos (by linarith [(hl v hv).2]) _
  have S0 : 0 < (l.map fun v => (1 - v) ^ (θ - 1)).prod := List.prod_pos fun x hx => by
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx; exact s0 w hw
  have y0 : 0 < 1 - u0 := by linarith [h0.2]
  have r0 := Real.rpow_pos_of_pos y0 (θ - 1)
  have fac : (0 : ℝ) < l.length.factorial := by exact_mod_cast l.length.factorial_pos
  have L := Real.log_le_log lk B
  rw [Real.log_mul (by positivity) (Real.rpow_pos_of_pos p2 _).ne', Real.log_mul (by positivity)
    (mul_pos r0 S0).ne', Real.log_mul fac.ne' (by positivity), Real.log_pow,
    Real.log_mul r0.ne' S0.ne', Real.log_rpow y0, log_prod s0, Real.log_rpow p2] at L
  have e1 : (l.map fun v => Real.log ((1 - v) ^ (θ - 1))).sum
      = -(θ - 1) * (l.map fun v => -Real.log (1 - v)).sum := by
    have : (l.map fun v => Real.log ((1 - v) ^ (θ - 1)))
        = l.map fun v => -(θ - 1) * -Real.log (1 - v) + 0 :=
      List.map_congr_left fun v hv => by
        rw [Real.log_rpow (by linarith [(hl v hv).2])]; ring
    rw [this, sum_affine]; ring
  have e2 : (l.map fun v => -Real.log (1 - v) - -Real.log (1 - u0)).sum
      = (l.map fun v => -Real.log (1 - v)).sum + l.length * Real.log (1 - u0) := by
    have : (l.map fun v => -Real.log (1 - v) - -Real.log (1 - u0))
        = l.map fun v => 1 * -Real.log (1 - v) + Real.log (1 - u0) :=
      List.map_congr_left fun v _ => by ring
    rw [this, sum_affine]; ring
  have lp : θ * Real.log (1 - u0) ≤ Real.log (1 - p) := by
    rw [← Real.log_rpow y0]; exact Real.log_le_log w0 (by linarith)
  have neg : 1 / θ - ((l.length + 1 : ℕ) : ℝ) ≤ 0 := by
    have a : 1 / θ ≤ 1 := (div_le_one hθ).mpr h
    have := Nat.cast_nonneg (α := ℝ) l.length
    push_cast; linarith
  have m := mul_le_mul_of_nonpos_left lp neg
  have e3 : (1 / θ - ((l.length + 1 : ℕ) : ℝ)) * (θ * Real.log (1 - u0))
      = Real.log (1 - u0) - ((l.length : ℝ) + 1) * θ * Real.log (1 - u0) := by
    have := hθ.ne'; push_cast; field_simp
  rw [e3] at m
  rw [e1] at L
  rw [logDen, e2]
  linarith

/-- **Lemma 1** of copulas.rst, Frank with `θ > 0`. -/
theorem frank_density {θ u0 : ℝ} {l : List ℝ} (h : 0 < θ) (h0 : u0 ∈ Ioo (0 : ℝ) 1)
    (hl : ∀ v ∈ l, u0 ≤ v ∧ v < 1) :
    logDen (frank θ) u0 l ≤ Real.log l.length.factorial
      + l.length * Real.log (θ / (1 - Real.exp (-θ))) - θ * (l.map fun v => v - u0).sum := by
  have g := frank_good h
  have pos : ∀ v ∈ l, 0 < v := fun v hv => h0.1.trans_le (hl v hv).1
  have G0 : 0 < 1 - Real.exp (-θ) := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  set G := 1 - Real.exp (-θ) with hG
  have gb : ∀ v : ℝ, 0 < v → v < 1 → 0 < 1 - Real.exp (-(θ * v)) ∧ 1 - Real.exp (-(θ * v)) ≤ G :=
    fun v a b => ⟨by linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h a))], by
      have := Real.exp_le_exp.mpr (show -θ ≤ -(θ * v) by nlinarith)
      rw [hG]; linarith⟩
  obtain ⟨a0, a1⟩ := gb u0 h0.1 h0.2
  have fb : ∀ v ∈ l, 0 < (1 - Real.exp (-(θ * v))) / G ∧ (1 - Real.exp (-(θ * v))) / G ≤ 1 :=
    fun v hv => by
      obtain ⟨a, b⟩ := gb v (pos v hv) (hl v hv).2
      exact ⟨div_pos a G0, (div_le_one G0).mpr b⟩
  obtain ⟨q0, q1⟩ := prod_le_one' fb
  set Q := (l.map fun v => (1 - Real.exp (-(θ * v))) / G).prod with hQ
  set p := (1 - Real.exp (-(θ * u0))) * Q with hp
  have p0 : 0 < p := mul_pos a0 q0
  have p1 : p ≤ 1 - Real.exp (-(θ * u0)) := mul_le_of_le_one_right a0.le q1
  have y0 := Real.exp_pos (-(θ * u0))
  have p2 : 0 < 1 - p := by linarith
  have ex : G * Real.exp (-((frank θ).tau u0 + (l.map (frank θ).tau).sum)) = p := by
    simp only [frank]
    rw [← hG, neg_add, Real.exp_add, neg_neg, Real.exp_log (div_pos a0 G0),
      exp_sum_logs fun v hv => (fb v hv).1, ← mul_assoc, mul_div_cancel₀ _ G0.ne']
  have B : (frank θ).like ⟨u0 :: l, []⟩ ≤ l.length.factorial * (θ / G) ^ l.length
      * (Real.exp (-(θ * u0)) * (l.map fun v => Real.exp (-(θ * v))).prod)
      * ((1 - p) ^ (l.length + 1))⁻¹ := by
    rw [like_seen]
    have D : (frank θ).D (l.length + 1) ((frank θ).tau u0 + (l.map (frank θ).tau).sum)
        ≤ l.length.factorial * (p / (1 - p) ^ (l.length + 1)) / θ := by
      change (joePoly 0 l.length).eval (G * Real.exp (-((frank θ).tau u0
        + (l.map (frank θ).tau).sum)) / (1 - G * Real.exp (-((frank θ).tau u0
        + (l.map (frank θ).tau).sum)))) / θ ≤ _
      rw [ex]
      exact div_le_div_of_nonneg_right (odds_bound le_rfl zero_le_one _ p0 (by linarith)) h.le
    have gg : (frank θ).g u0 * (l.map (frank θ).g).prod = θ ^ (l.length + 1)
        * (Real.exp (-(θ * u0)) * (l.map fun v => Real.exp (-(θ * v))).prod)
        / (p * G ^ l.length) := by
      have : (l.map (frank θ).g).prod
          = θ ^ l.length * (l.map fun v => Real.exp (-(θ * v))).prod / (Q * G ^ l.length) := by
        change (l.map fun v => θ * Real.exp (-(θ * v)) / (1 - Real.exp (-(θ * v)))).prod = _
        rw [prod_div, hQ]
        congr 1
        · clear * -
          induction l with
          | nil => simp
          | cons v l ih => simp only [List.map_cons, List.prod_cons, ih, List.length_cons]; ring
        · have := G0.ne'
          clear * - this
          induction l with
          | nil => simp
          | cons v l ih =>
            simp only [List.map_cons, List.prod_cons, ih, List.length_cons, pow_succ]
            field_simp
      rw [this, hp]
      change θ * Real.exp (-(θ * u0)) / (1 - Real.exp (-(θ * u0))) * _ = _
      rw [div_mul_div_comm]
      congr 1 <;> ring
    have np : 0 ≤ (frank θ).g u0 * (l.map (frank θ).g).prod := by
      have := g.prod_g_pos (legal_seen h0 hl).1
      simpa using this.le
    refine (mul_le_mul_of_nonneg_left D np).trans (le_of_eq ?_)
    rw [gg, div_pow, pow_succ θ]
    have := p0.ne'
    have := h.ne'
    have := (pow_pos p2 (l.length + 1)).ne'
    have := (pow_pos G0 l.length).ne'
    field_simp
  have lk := g.like_pos (legal_seen h0 hl)
  have S0 : 0 < (l.map fun v => Real.exp (-(θ * v))).prod := List.prod_pos fun x hx => by
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx; exact Real.exp_pos _
  have fac : (0 : ℝ) < l.length.factorial := by exact_mod_cast l.length.factorial_pos
  have L := Real.log_le_log lk B
  rw [Real.log_mul (by positivity) (by positivity), Real.log_mul (by positivity)
    (mul_pos y0 S0).ne', Real.log_mul fac.ne' (by positivity), Real.log_pow,
    Real.log_mul y0.ne' S0.ne', Real.log_exp, log_prod fun v _ => Real.exp_pos _, Real.log_inv,
    Real.log_pow] at L
  have e1 : (l.map fun v => Real.log (Real.exp (-(θ * v)))).sum = -θ * (l.map fun v => v).sum := by
    have : (l.map fun v => Real.log (Real.exp (-(θ * v)))) = l.map fun v => -θ * v + 0 :=
      List.map_congr_left fun v _ => by rw [Real.log_exp]; ring
    rw [this, sum_affine]; ring
  have e2 : (l.map fun v => v - u0).sum = (l.map fun v => v).sum - l.length * u0 := by
    have : (l.map fun v => v - u0) = l.map fun v => 1 * v + -u0 :=
      List.map_congr_left fun v _ => by ring
    rw [this, sum_affine]; ring
  have lp : -(θ * u0) ≤ Real.log (1 - p) := by
    rw [← Real.log_exp (-(θ * u0))]; exact Real.log_le_log y0 (by linarith)
  have m := mul_le_mul_of_nonneg_left lp (Nat.cast_nonneg (α := ℝ) (l.length + 1))
  rw [e1] at L
  rw [logDen, e2]
  push_cast at L m
  linarith

/-! ## Each right side is concave -/

/-- `log (θ / (1 - e^(-θ)))` is concave on `θ > 0`. -/
lemma frank_term_concave : ConcaveOn ℝ (Ioi 0) fun θ : ℝ => Real.log (θ / (1 - Real.exp (-θ))) := by
  have G0 : ∀ θ > (0 : ℝ), 0 < 1 - Real.exp (-θ) := fun θ h => by
    linarith [exp_below_one (neg_lt_zero.mpr h)]
  have E0 : ∀ θ > (0 : ℝ), 0 < Real.exp θ - 1 := fun θ h => by
    linarith [Real.add_one_lt_exp h.ne']
  have eq : ∀ θ > (0 : ℝ), Real.log (θ / (1 - Real.exp (-θ)))
      = Real.log θ - Real.log (1 - Real.exp (-θ)) := fun θ h =>
    Real.log_div (ne_of_gt h) (G0 θ h).ne'
  have d1 : ∀ θ > (0 : ℝ), HasDerivAt (fun θ : ℝ => Real.log (θ / (1 - Real.exp (-θ))))
      (θ⁻¹ - (Real.exp θ - 1)⁻¹) θ := by
    intro θ h
    have a : HasDerivAt (fun θ : ℝ => 1 - Real.exp (-θ)) (Real.exp (-θ)) θ := by
      simpa using ((hasDerivAt_id θ).fun_neg.exp).const_sub 1
    refine (((Real.hasDerivAt_log (ne_of_gt h)).fun_sub (a.log (G0 θ h).ne')).congr_of_eventuallyEq
      ?_).congr_deriv ?_
    · filter_upwards [Ioi_mem_nhds h] with s hs using eq s hs
    · congr 1
      rw [Real.exp_neg]
      have := (Real.exp_pos θ).ne'
      have := (E0 θ h).ne'
      have : 1 - (Real.exp θ)⁻¹ ≠ 0 := by rw [← Real.exp_neg]; exact (G0 θ h).ne'
      field_simp
  have d2 : ∀ θ > (0 : ℝ), HasDerivAt (fun θ : ℝ => θ⁻¹ - (Real.exp θ - 1)⁻¹)
      (-(θ ^ 2)⁻¹ + Real.exp θ / (Real.exp θ - 1) ^ 2) θ := by
    intro θ h
    refine ((hasDerivAt_inv (ne_of_gt h)).fun_sub
      (((Real.hasDerivAt_exp θ).sub_const 1).fun_inv (E0 θ h).ne')).congr_deriv ?_
    ring
  refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ioi 0)
    (f' := fun θ => θ⁻¹ - (Real.exp θ - 1)⁻¹)
    (f'' := fun θ => -(θ ^ 2)⁻¹ + Real.exp θ / (Real.exp θ - 1) ^ 2)
    (fun θ h => (d1 θ h).continuousAt.continuousWithinAt)
    (fun θ h => (d1 θ (interior_subset h)).hasDerivWithinAt)
    (fun θ h => (d2 θ (interior_subset h)).hasDerivWithinAt) fun θ h => ?_
  have h : 0 < θ := interior_subset h
  -- `θ e^(θ/2) ≤ e^θ - 1`
  have s := Real.self_le_sinh_iff.mpr (show 0 ≤ θ / 2 by linarith)
  rw [Real.sinh_eq] at s
  have p := Real.exp_pos (θ / 2)
  have e1 : Real.exp (θ / 2) * Real.exp (θ / 2) = Real.exp θ := by rw [← Real.exp_add]; ring_nf
  have e2 : Real.exp (θ / 2) * Real.exp (-(θ / 2)) = 1 := by rw [← Real.exp_add]; simp
  have k : θ * Real.exp (θ / 2) ≤ Real.exp θ - 1 := by nlinarith
  have k2 : θ ^ 2 * Real.exp θ ≤ (Real.exp θ - 1) ^ 2 := by
    have := mul_self_le_mul_self (by positivity) k
    nlinarith
  have : Real.exp θ / (Real.exp θ - 1) ^ 2 ≤ (θ ^ 2)⁻¹ := by
    rw [div_le_iff₀ (pow_pos (E0 θ h) 2), inv_mul_eq_div, le_div_iff₀ (by positivity)]
    linarith
  linarith

/-- The log of a line is concave where the line is above 0. -/
lemma log_line_concave {S : Set ℝ} (hS : Convex ℝ S) (a b : ℝ) (h : ∀ θ ∈ S, 0 < a * θ + b) :
    ConcaveOn ℝ S fun θ : ℝ => Real.log (a * θ + b) := by
  refine ⟨hS, fun x hx y hy s t hs ht hst => ?_⟩
  have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.mpr (h x hx)) (mem_Ioi.mpr (h y hy)) hs ht hst
  have e : s • (a * x + b) + t • (a * y + b) = a * (s • x + t • y) + b := by
    simp only [smul_eq_mul]; linear_combination b * hst
  rwa [e] at this

lemma line_concave {S : Set ℝ} (hS : Convex ℝ S) (a b : ℝ) :
    ConcaveOn ℝ S fun θ : ℝ => a * θ + b := by
  refine ⟨hS, fun x _ y _ s t _ _ hst => le_of_eq ?_⟩
  simp only [smul_eq_mul]
  linear_combination b * hst

lemma sum_concave {S : Set ℝ} (hS : Convex ℝ S) (n : ℕ) {f : ℕ → ℝ → ℝ}
    (h : ∀ i, ConcaveOn ℝ S (f i)) : ConcaveOn ℝ S fun θ => ∑ i ∈ Finset.range n, f i θ := by
  induction n with
  | zero => simpa using concaveOn_const (0 : ℝ) hS
  | succ n ih => simp only [Finset.sum_range_succ]; exact ih.add (h n)

/-- **Lemma 1** of copulas.rst: the right side for the Clayton is concave in `θ`. -/
theorem clayton_right_concave (k : ℕ) (d x : ℝ) : ConcaveOn ℝ (Ici 0) fun θ : ℝ =>
    ∑ i ∈ Finset.range k, Real.log (1 + i * θ) - θ * d + x := by
  have := (sum_concave (convex_Ici 0) k (f := fun i θ => Real.log ((i : ℝ) * θ + 1)) fun i =>
    log_line_concave (convex_Ici 0) i 1 fun θ hθ => by
      have := mul_nonneg (Nat.cast_nonneg (α := ℝ) i) (mem_Ici.mp hθ); linarith).add
    (line_concave (convex_Ici 0) (-d) x)
  refine this.congr fun θ _ => ?_
  simp only [Pi.add_apply]
  have e : ∀ i ∈ Finset.range k, Real.log ((i : ℝ) * θ + 1) = Real.log (1 + i * θ) :=
    fun i _ => by rw [add_comm]
  rw [Finset.sum_congr rfl e]; ring

/-- **Lemma 1** of copulas.rst: the right side for the Gumbel is concave in `θ`. -/
theorem gumbel_right_concave (k : ℕ) (d x y : ℝ) (hx : 0 < x) : ConcaveOn ℝ (Ici 1) fun θ : ℝ =>
    ∑ i ∈ Finset.range k, Real.log ((i + 1 : ℝ) * θ - 1 + x) - (θ - 1) * d - y := by
  have := (sum_concave (convex_Ici 1) k (f := fun i θ => Real.log ((i + 1 : ℝ) * θ + (x - 1)))
    fun i => log_line_concave (convex_Ici 1) (i + 1) (x - 1) fun θ hθ => by
      have h1 : 1 ≤ θ := hθ
      nlinarith [Nat.cast_nonneg (α := ℝ) i]).add (line_concave (convex_Ici 1) (-d) (d - y))
  refine this.congr fun θ _ => ?_
  simp only [Pi.add_apply]
  have e : ∀ i ∈ Finset.range k, Real.log ((i + 1 : ℝ) * θ + (x - 1))
      = Real.log ((i + 1 : ℝ) * θ - 1 + x) := fun i _ => by ring_nf
  rw [Finset.sum_congr rfl e]; ring

/-- **Lemma 1** of copulas.rst: the right side for the Joe is concave in `θ`. -/
theorem joe_right_concave (k : ℕ) (c d x : ℝ) : ConcaveOn ℝ (Ici 1) fun θ : ℝ =>
    c + k * Real.log θ - (θ - 1) * d + x := by
  have := ((log_line_concave (convex_Ici 1) 1 0 fun θ (hθ : (1 : ℝ) ≤ θ) => by linarith).smul
    (Nat.cast_nonneg (α := ℝ) k)).add (line_concave (convex_Ici 1) (-d) (c + d + x))
  refine this.congr fun θ _ => ?_
  simp only [Pi.add_apply, smul_eq_mul, one_mul, add_zero]; ring

/-- **Lemma 1** of copulas.rst: the right side for the Frank is concave in `θ`. -/
theorem frank_right_concave (k : ℕ) (c d : ℝ) : ConcaveOn ℝ (Ioi 0) fun θ : ℝ =>
    c + k * Real.log (θ / (1 - Real.exp (-θ))) - θ * d := by
  have := (frank_term_concave.smul (Nat.cast_nonneg (α := ℝ) k)).add
    (line_concave (convex_Ioi 0) (-d) c)
  refine this.congr fun θ _ => ?_
  simp only [Pi.add_apply, smul_eq_mul]; ring

/-- What Theorem 5 takes from it: a concave function that is no higher a little further out does
not rise after that. -/
theorem concave_falls_after {f : ℝ → ℝ} {S : Set ℝ} (h : ConcaveOn ℝ S f) {a b c : ℝ} (ha : a ∈ S)
    (hc : c ∈ S) (hab : a < b) (hbc : b ≤ c) (hf : f b ≤ f a) : f c ≤ f b := by
  rcases hbc.eq_or_lt with rfl | hbc
  · exact le_rfl
  have := h.slope_anti_adjacent ha hc hab hbc
  have p : (f b - f a) / (b - a) ≤ 0 := div_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
  have q := this.trans p
  rw [div_le_iff₀ (by linarith), zero_mul] at q
  linarith

end Surpyval.CopulasBounds

#print axioms Surpyval.CopulasBounds.clayton_density
#print axioms Surpyval.CopulasBounds.gumbel_density
#print axioms Surpyval.CopulasBounds.joe_density
#print axioms Surpyval.CopulasBounds.frank_density
#print axioms Surpyval.CopulasBounds.clayton_right_concave
#print axioms Surpyval.CopulasBounds.gumbel_right_concave
#print axioms Surpyval.CopulasBounds.joe_right_concave
#print axioms Surpyval.CopulasBounds.frank_right_concave
#print axioms Surpyval.CopulasBounds.concave_falls_after
