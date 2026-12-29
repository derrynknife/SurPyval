import SurpyvalProofs.MultistateWindows

/-!
# Healthy, ill and dead without recovery: a ceiling over any box

Theorem 16 of `docs/proofs/multistate.rst`. `lam` is the rate of leaving the first state, `p` the share of those who go to the
second, `mu` the rate of leaving that, and a unit is seen a time `t` after it was seen in the first state. The upper ends
of a box can be infinite (`⊤`), and the lower ones 0.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateIllness

/-- `g = ∫_0^t e^{-lam u - mu (t - u)} du`. -/
noncomputable def g (lam mu t : ℝ) : ℝ := ∫ u in (0 : ℝ)..t, exp (-(lam * u) - mu * (t - u))

/-- `F`, the chance to have left the first state. -/
noncomputable def F (lam t : ℝ) : ℝ := 1 - exp (-(lam * t))

/-- `E = lam g`: the chance to be in the second, of those who go there. -/
noncomputable def E (lam mu t : ℝ) : ℝ := lam * g lam mu t

/-- `G`, the chance that both times are over. -/
noncomputable def G (lam mu t : ℝ) : ℝ := F lam t - E lam mu t

/-- `A`, the chance of the last state. -/
noncomputable def A (lam mu p t : ℝ) : ℝ := 1 - exp (-(lam * t)) - p * E lam mu t

/-- The density of the sum of the two times. -/
noncomputable def both (lam mu t : ℝ) : ℝ := lam * mu * g lam mu t

/-- `f`, the density of entering the last state at just that time. -/
noncomputable def f (lam mu p t : ℝ) : ℝ := (1 - p) * (lam * exp (-(lam * t))) + p * both lam mu t

lemma cont (lam mu t : ℝ) : Continuous fun u : ℝ => exp (-(lam * u) - mu * (t - u)) := by fun_prop

lemma g_nonneg (lam mu : ℝ) {t : ℝ} (ht : 0 ≤ t) : 0 ≤ g lam mu t :=
  intervalIntegral.integral_nonneg ht fun _ _ => (exp_pos _).le

lemma g_pos (lam mu : ℝ) {t : ℝ} (ht : 0 < t) : 0 < g lam mu t :=
  intervalIntegral.intervalIntegral_pos_of_pos ((cont lam mu t).intervalIntegrable _ _) (fun _ => exp_pos _) ht

lemma g_comm (lam mu t : ℝ) : g lam mu t = g mu lam t := by
  have := intervalIntegral.integral_comp_sub_left (fun u : ℝ => exp (-(mu * u) - lam * (t - u))) t (a := 0) (b := t)
  simp only [sub_self, sub_zero] at this
  rw [g, g, ← this]
  congr 1; ext u; congr 1; ring

/-- `(lam - mu) g = e^{-mu t} - e^{-lam t}`. -/
lemma g_mul (lam mu t : ℝ) : (lam - mu) * g lam mu t = exp (-(mu * t)) - exp (-(lam * t)) := by
  have h : ∀ u ∈ uIcc 0 t, HasDerivAt (fun u : ℝ => -exp (-(lam * u) - mu * (t - u)))
      ((lam - mu) * exp (-(lam * u) - mu * (t - u))) u := fun u _ => by
    have h1 : HasDerivAt (fun u : ℝ => -(lam * u) - mu * (t - u)) (-lam - mu * -1) u := by
      have a := ((hasDerivAt_id u).const_mul lam).fun_neg
      have b := ((hasDerivAt_id u).const_sub t).const_mul mu
      exact (a.sub b).congr_deriv (by simp)
    exact h1.exp.neg.congr_deriv (by ring)
  rw [g, ← intervalIntegral.integral_const_mul,
    intervalIntegral.integral_eq_sub_of_hasDerivAt h (Continuous.intervalIntegrable (by fun_prop) _ _)]
  simp
  ring

/-- `g` falls in both rates. -/
lemma g_anti {lam lam' mu mu' t : ℝ} (ht : 0 ≤ t) (h1 : lam ≤ lam') (h2 : mu ≤ mu') : g lam' mu' t ≤ g lam mu t := by
  refine intervalIntegral.integral_mono_on ht ((cont _ _ _).intervalIntegrable _ _) ((cont _ _ _).intervalIntegrable _ _)
    fun u hu => exp_le_exp.mpr ?_
  nlinarith [mul_le_mul_of_nonneg_right h1 hu.1, mul_le_mul_of_nonneg_right h2 (sub_nonneg.mpr hu.2)]

/-- `G` is the chance that both times are over. -/
lemma G_eq_integral (lam mu t : ℝ) :
    G lam mu t = ∫ u in (0 : ℝ)..t, lam * exp (-(lam * u)) * (1 - exp (-(mu * (t - u)))) := by
  have h : ∀ u ∈ uIcc 0 t, HasDerivAt (fun u : ℝ => -exp (-(lam * u))) (lam * exp (-(lam * u))) u := fun u _ => by
    have h1 : HasDerivAt (fun u : ℝ => -(lam * u)) (-lam) u := by simpa using ((hasDerivAt_id u).const_mul lam).fun_neg
    exact h1.exp.neg.congr_deriv (by ring)
  have h1 : ∫ u in (0 : ℝ)..t, lam * exp (-(lam * u)) = F lam t := by
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h (Continuous.intervalIntegrable (by fun_prop) _ _)]
    simp [F]; ring
  have h2 : (fun u : ℝ => lam * exp (-(lam * u)) * (1 - exp (-(mu * (t - u)))))
      = fun u => lam * exp (-(lam * u)) - lam * exp (-(lam * u) - mu * (t - u)) := by
    ext u; rw [mul_sub, mul_one, mul_assoc, ← exp_add]; congr 3
  rw [h2, intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _)
    (Continuous.intervalIntegrable (by fun_prop) _ _), h1, intervalIntegral.integral_const_mul]
  rfl

lemma G_comm (lam mu t : ℝ) : G lam mu t = G mu lam t := by
  have := g_mul lam mu t
  unfold G F E
  rw [g_comm mu lam t]
  linarith

lemma G_mono_right {lam mu mu' t : ℝ} (hl : 0 ≤ lam) (ht : 0 ≤ t) (h : mu ≤ mu') : G lam mu t ≤ G lam mu' t := by
  unfold G E
  nlinarith [mul_le_mul_of_nonneg_left (g_anti (lam := lam) (lam' := lam) ht le_rfl h) hl]

/-- `G` rises with both rates. -/
lemma G_mono {lam lam' mu mu' t : ℝ} (hl : 0 ≤ lam) (hm : 0 ≤ mu) (ht : 0 ≤ t) (h1 : lam ≤ lam') (h2 : mu ≤ mu') :
    G lam mu t ≤ G lam' mu' t := by
  refine (G_mono_right hl ht h2).trans ?_
  rw [G_comm lam, G_comm lam']
  exact G_mono_right (hm.trans h2) ht h1

lemma F_mono {lam lam' t : ℝ} (ht : 0 ≤ t) (h : lam ≤ lam') : F lam t ≤ F lam' t := by
  have : exp (-(lam' * t)) ≤ exp (-(lam * t)) := exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_right h ht])
  unfold F; linarith

lemma G_le_F {lam mu t : ℝ} (hl : 0 ≤ lam) (ht : 0 ≤ t) : G lam mu t ≤ F lam t := by
  unfold G E; nlinarith [mul_nonneg hl (g_nonneg lam mu ht)]

lemma F_le_one (lam t : ℝ) : F lam t ≤ 1 := by unfold F; linarith [exp_pos (-(lam * t))]

/-- The page's other form of the chance of the last state. -/
lemma A_eq (lam mu p t : ℝ) : A lam mu p t = (1 - p) * F lam t + p * G lam mu t := by
  unfold A G F; ring

/-- `F` at an end that can be infinite. -/
noncomputable def Fe (l : WithTop ℝ) (t : ℝ) : ℝ := match l with
  | ⊤ => 1
  | (l : ℝ) => F l t

/-- `G` at ends that can be infinite: a time with an infinite rate is over at once. -/
noncomputable def Ge (l m : WithTop ℝ) (t : ℝ) : ℝ := match l, m with
  | ⊤, m => Fe m t
  | (l : ℝ), ⊤ => F l t
  | (l : ℝ), (m : ℝ) => G l m t

lemma le_Fe {lam t : ℝ} {l : WithTop ℝ} (ht : 0 ≤ t) (h : (lam : WithTop ℝ) ≤ l) : F lam t ≤ Fe l t := by
  cases l with
  | top => exact F_le_one _ _
  | coe l => exact F_mono ht (WithTop.coe_le_coe.mp h)

lemma le_Ge {lam mu t : ℝ} {l m : WithTop ℝ} (hl : 0 ≤ lam) (hm : 0 ≤ mu) (ht : 0 ≤ t) (h1 : (lam : WithTop ℝ) ≤ l)
    (h2 : (mu : WithTop ℝ) ≤ m) : G lam mu t ≤ Ge l m t := by
  cases l with
  | top => rw [G_comm]; exact (G_le_F hm ht).trans (le_Fe ht h2)
  | coe l =>
    cases m with
    | top => exact (G_le_F hl ht).trans (F_mono ht (WithTop.coe_le_coe.mp h1))
    | coe m => exact G_mono hl hm ht (WithTop.coe_le_coe.mp h1) (WithTop.coe_le_coe.mp h2)

/-- The point nearest to `x` of the range from `a` to an end `b` that can be infinite. -/
noncomputable def nearest (a : ℝ) (b : WithTop ℝ) (x : ℝ) : ℝ := match b with
  | ⊤ => max a x
  | (b : ℝ) => max a (min b x)

/-- `v e^{-v t}` rises up to `1 / t`. -/
lemma rate_exp_up {v v' t : ℝ} (ht : 0 < t) (h : v ≤ v') (h' : v' ≤ 1 / t) :
    v * exp (-(v * t)) ≤ v' * exp (-(v' * t)) := by
  rw [le_div_iff₀ ht] at h'
  -- `v ≤ v' e^{-(v' - v) t}`
  have e : exp (-(v' * t)) = exp (-(v * t)) * exp (-((v' - v) * t)) := by rw [← exp_add]; congr 1; ring
  have h1 := add_one_le_exp (-((v' - v) * t))
  rcases le_total 0 v' with h0 | h0
  · have h2 : v ≤ v' * exp (-((v' - v) * t)) := by
      nlinarith [mul_le_mul_of_nonneg_left h1 h0, mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr h')]
    rw [e]; nlinarith [mul_le_mul_of_nonneg_left h2 (exp_pos (-(v * t))).le]
  · have h2 : v ≤ v' * exp (-((v' - v) * t)) := by
      have : exp (-((v' - v) * t)) ≤ 1 := exp_le_one_iff.mpr (by nlinarith [mul_nonneg (sub_nonneg.mpr h) ht.le])
      nlinarith
    rw [e]; nlinarith [mul_le_mul_of_nonneg_left h2 (exp_pos (-(v * t))).le]

/-- `v e^{-v t}` falls after `1 / t`. -/
lemma rate_exp_down {v v' t : ℝ} (ht : 0 < t) (h : v ≤ v') (h' : 1 / t ≤ v) :
    v' * exp (-(v' * t)) ≤ v * exp (-(v * t)) := by
  rw [div_le_iff₀ ht] at h'
  have hv : 0 < v := by by_contra hc; push Not at hc; nlinarith [mul_nonpos_of_nonpos_of_nonneg hc ht.le]
  have e : exp (-(v * t)) = exp (-(v' * t)) * exp ((v' - v) * t) := by rw [← exp_add]; congr 1; ring
  have h1 := add_one_le_exp ((v' - v) * t)
  have h2 : v' ≤ v * exp ((v' - v) * t) := by
    nlinarith [mul_le_mul_of_nonneg_left h1 hv.le, mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr h')]
  rw [e]; nlinarith [mul_le_mul_of_nonneg_left h2 (exp_pos (-(v' * t))).le]

/-- **Theorem 16 (1)** of multistate.rst: the chances of one time. -/
theorem illness_box_one {lam mu l0 m0 t : ℝ} {m1 : WithTop ℝ} (ht : 0 ≤ t) (hl : l0 ≤ lam) (hm : m0 ≤ mu)
    (hm1 : (mu : WithTop ℝ) ≤ m1) :
    exp (-(lam * t)) ≤ exp (-(l0 * t)) ∧ exp (-(mu * t)) ≤ exp (-(m0 * t)) ∧ 1 - exp (-(mu * t)) ≤ Fe m1 t :=
  ⟨exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_right hl ht]),
    exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_right hm ht]), le_Fe ht hm1⟩

/-- **Theorem 16 (2)** of multistate.rst: in the second state after the first. -/
theorem illness_box_second {lam mu p l0 m0 p1 t : ℝ} {l1 : WithTop ℝ} (ht : 0 ≤ t) (h0 : 0 ≤ l0) (hm0 : 0 ≤ m0)
    (hl : l0 ≤ lam) (hl1 : (lam : WithTop ℝ) ≤ l1) (hm : m0 ≤ mu) (hp0 : 0 ≤ p) (hp : p ≤ p1) :
    p * E lam mu t ≤ p1 * (Fe l1 t - G l0 m0 t) ∧
      ∀ l : ℝ, l1 = l → p * E lam mu t ≤ p1 * (l * g l0 m0 t) := by
  have hlam : 0 ≤ lam := h0.trans hl
  have hE : 0 ≤ E lam mu t := mul_nonneg hlam (g_nonneg _ _ ht)
  have key : ∀ x, E lam mu t ≤ x → p * E lam mu t ≤ p1 * x := fun x hx =>
    mul_le_mul hp hx hE (hp0.trans hp)
  refine ⟨key _ ?_, fun l hl' => key _ ?_⟩
  · have e : E lam mu t = F lam t - G lam mu t := by unfold G; ring
    rw [e]
    exact sub_le_sub (le_Fe ht hl1) (G_mono h0 hm0 ht hl hm)
  · subst hl'
    exact mul_le_mul (WithTop.coe_le_coe.mp hl1) (g_anti ht hl hm) (g_nonneg _ _ ht)
      (hlam.trans (WithTop.coe_le_coe.mp hl1))

/-- **Theorem 16 (3)** of multistate.rst: in the last state after the first. -/
theorem illness_box_last {lam mu p p0 t : ℝ} {l1 m1 : WithTop ℝ} (ht : 0 ≤ t) (hl0 : 0 ≤ lam) (hm0 : 0 ≤ mu)
    (hl1 : (lam : WithTop ℝ) ≤ l1) (hm1 : (mu : WithTop ℝ) ≤ m1) (hp0 : 0 ≤ p0) (hp : p0 ≤ p) (hp1 : p ≤ 1) :
    A lam mu p t ≤ (1 - p0) * Fe l1 t + p0 * Ge l1 m1 t := by
  rw [A_eq]
  have h1 := G_le_F (mu := mu) hl0 ht
  have h2 := mul_le_mul_of_nonneg_left (le_Fe ht hl1) (by linarith : 0 ≤ 1 - p0)
  have h3 := mul_le_mul_of_nonneg_left (le_Ge hl0 hm0 ht hl1 hm1) hp0
  nlinarith [mul_nonneg (sub_nonneg.mpr hp) (sub_nonneg.mpr h1)]

/-- **Theorem 16 (4)** of multistate.rst: `v e^{-v t}` over a range is at most its value at the point of the range nearest to `1 / t`. -/
theorem illness_box_rate {v v0 t : ℝ} {v1 : WithTop ℝ} (ht : 0 < t) (h0 : v0 ≤ v) (h1 : (v : WithTop ℝ) ≤ v1) :
    v * exp (-(v * t)) ≤ nearest v0 v1 (1 / t) * exp (-(nearest v0 v1 (1 / t) * t)) := by
  have key : ∀ x, (v ≤ x ∧ x ≤ 1 / t) ∨ (x ≤ v ∧ 1 / t ≤ x) → v * exp (-(v * t)) ≤ x * exp (-(x * t)) := fun x hx =>
    hx.elim (fun h => rate_exp_up ht h.1 h.2) fun h => rate_exp_down ht h.1 h.2
  refine key _ ?_
  cases v1 with
  | top =>
    simp only [nearest]
    rcases le_total v0 (1 / t) with h | h
    · rw [max_eq_right h]; rcases le_total v (1 / t) with h' | h'
      · exact Or.inl ⟨h', le_rfl⟩
      · exact Or.inr ⟨h', le_rfl⟩
    · rw [max_eq_left h]; exact Or.inr ⟨h0, h⟩
  | coe v1 =>
    have h1 := WithTop.coe_le_coe.mp h1
    simp only [nearest]
    rcases le_total v1 (1 / t) with h | h
    · rw [min_eq_left h, max_eq_right (h0.trans h1)]; exact Or.inl ⟨h1, h⟩
    · rw [min_eq_right h]
      rcases le_total v0 (1 / t) with h' | h'
      · rw [max_eq_right h']; rcases le_total v (1 / t) with h'' | h''
        · exact Or.inl ⟨h'', le_rfl⟩
        · exact Or.inr ⟨h'', le_rfl⟩
      · rw [max_eq_left h']; exact Or.inr ⟨h0, h'⟩

/-! ## The density of the sum of the two times -/

lemma both_comm (lam mu t : ℝ) : both lam mu t = both mu lam t := by unfold both; rw [g_comm]; ring

/-- **Theorem 16 (5)** of multistate.rst, the first: at most `λ₁ μ₁ g(λ₀, μ₀)`. -/
theorem illness_box_density {lam mu l0 l1 m0 m1 t : ℝ} (ht : 0 ≤ t) (h0 : 0 ≤ l0) (hm0 : 0 ≤ m0) (hl : lam ∈ Icc l0 l1)
    (hm : mu ∈ Icc m0 m1) : both lam mu t ≤ l1 * m1 * g l0 m0 t := by
  have h1 : 0 ≤ lam := h0.trans hl.1
  have h2 : 0 ≤ mu := hm0.trans hm.1
  exact mul_le_mul (mul_le_mul hl.2 hm.2 h2 (h1.trans hl.2)) (g_anti ht hl.1 hm.1) (g_nonneg _ _ ht)
    (mul_nonneg (h1.trans hl.2) (h2.trans hm.2))

/-- The integral of the density of one time is at most 1. -/
lemma rate_integral_le (m a b : ℝ) (ha : 0 ≤ a) (hm : 0 ≤ m) : ∫ y in a..b, m * exp (-(m * y)) ≤ 1 := by
  have h : ∀ u ∈ uIcc a b, HasDerivAt (fun u : ℝ => -exp (-(m * u))) (m * exp (-(m * u))) u := fun u _ => by
    have h1 : HasDerivAt (fun u : ℝ => -(m * u)) (-m) u := by simpa using ((hasDerivAt_id u).const_mul m).fun_neg
    exact h1.exp.neg.congr_deriv (by ring)
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt h (Continuous.intervalIntegrable (by fun_prop) _ _)]
  have : exp (-(m * a)) ≤ 1 := exp_le_one_iff.mpr (by nlinarith [mul_nonneg hm ha])
  linarith [exp_pos (-(m * b))]

/-- **Theorem 16 (5)** of multistate.rst, the second: for any `0 < s < t` with `μ₀ s > 1`, at most `λ₁ e^{-λ₀ (t - s)} + μ₀ e^{-μ₀ s}`. (The same with
the rates exchanged is this with the names exchanged, by `both_comm`.) -/
theorem illness_box_density_split {lam mu l0 l1 m0 s t : ℝ} (h0 : 0 ≤ l0) (hl : lam ∈ Icc l0 l1) (hm : m0 ≤ mu)
    (hs : 0 < s) (hst : s < t) (hms : 1 < m0 * s) :
    both lam mu t ≤ l1 * exp (-(l0 * (t - s))) + m0 * exp (-(m0 * s)) := by
  have hlam : 0 ≤ lam := h0.trans hl.1
  have hm0 : 0 < m0 := by by_contra hc; push Not at hc; nlinarith [mul_nonpos_of_nonpos_of_nonneg hc hs.le]
  have hmu : 0 < mu := lt_of_lt_of_le hm0 hm
  have e : both lam mu t = ∫ y in (0 : ℝ)..t, (lam * exp (-(lam * (t - y)))) * (mu * exp (-(mu * y))) := by
    rw [both, g_comm, g, ← intervalIntegral.integral_const_mul]
    congr 1; ext y
    rw [show -(mu * y) - lam * (t - y) = -(lam * (t - y)) + -(mu * y) by ring, exp_add]; ring
  have i : ∀ a b : ℝ, IntervalIntegrable (fun y => (lam * exp (-(lam * (t - y)))) * (mu * exp (-(mu * y)))) volume a b :=
    fun a b => Continuous.intervalIntegrable (by fun_prop) _ _
  rw [e, ← intervalIntegral.integral_add_adjacent_intervals (i 0 s) (i s t)]
  refine add_le_add ?_ ?_
  · -- where the second time is below `s`
    have h1 : ∫ y in (0 : ℝ)..s, (lam * exp (-(lam * (t - y)))) * (mu * exp (-(mu * y)))
        ≤ ∫ y in (0 : ℝ)..s, l1 * exp (-(l0 * (t - s))) * (mu * exp (-(mu * y))) := by
      refine intervalIntegral.integral_mono_on hs.le (i 0 s) (Continuous.intervalIntegrable (by fun_prop) _ _) fun y hy => ?_
      refine mul_le_mul_of_nonneg_right (mul_le_mul hl.2 (exp_le_exp.mpr ?_) (exp_pos _).le (hlam.trans hl.2)) (by positivity)
      nlinarith [mul_le_mul hl.1 (by linarith [hy.2] : t - s ≤ t - y) (by linarith) hlam]
    refine h1.trans ?_
    rw [intervalIntegral.integral_const_mul]
    exact mul_le_of_le_one_right (mul_nonneg (hlam.trans hl.2) (exp_pos _).le) (rate_integral_le mu 0 s le_rfl hmu.le)
  · have h1 : ∫ y in s..t, (lam * exp (-(lam * (t - y)))) * (mu * exp (-(mu * y)))
        ≤ ∫ y in s..t, m0 * exp (-(m0 * s)) * (lam * exp (-(lam * (t - y)))) := by
      refine intervalIntegral.integral_mono_on hst.le (i s t) (Continuous.intervalIntegrable (by fun_prop) _ _) fun y hy => ?_
      rw [mul_comm]
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      have a1 : mu * exp (-(mu * y)) ≤ mu * exp (-(mu * s)) :=
        mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith [mul_le_mul_of_nonneg_left hy.1 hmu.le])) hmu.le
      exact a1.trans (rate_exp_down hs hm (by rw [div_le_iff₀ hs]; exact hms.le))
    refine h1.trans ?_
    rw [intervalIntegral.integral_const_mul]
    refine mul_le_of_le_one_right (by positivity) ?_
    have h2 := intervalIntegral.integral_comp_sub_left (fun u : ℝ => lam * exp (-(lam * u))) t (a := s) (b := t)
    rw [h2, sub_self]
    exact rate_integral_le lam 0 (t - s) le_rfl hlam

/-- `μ² e^{-μ t}` falls after `2 / t`. -/
lemma sq_exp_down {v v' t : ℝ} (ht : 0 < t) (h : v ≤ v') (h' : 2 < v * t) :
    v' ^ 2 * exp (-(v' * t)) ≤ v ^ 2 * exp (-(v * t)) := by
  have hv : 0 < v := by by_contra hc; push Not at hc; nlinarith [mul_nonpos_of_nonpos_of_nonneg hc ht.le]
  have k := rate_exp_down (t := t / 2) (by linarith) h (by rw [div_le_iff₀ (by linarith)]; linarith)
  have k2 := mul_le_mul k k (by have := hv.trans_le h; positivity) (by positivity)
  have e : ∀ v : ℝ, v * exp (-(v * (t / 2))) * (v * exp (-(v * (t / 2)))) = v ^ 2 * exp (-(v * t)) := fun v => by
    have : exp (-(v * t)) = exp (-(v * (t / 2))) * exp (-(v * (t / 2))) := by rw [← exp_add]; congr 1; ring
    rw [this]; ring
  rwa [e, e] at k2

/-- **Theorem 16 (5)** of multistate.rst, the third: with `m = min(λ₀, μ₀)` and `m t > 2`, at most `max(2 m, 4 m² t) e^{-m t}`. -/
theorem illness_box_density_far {lam mu l0 m0 t : ℝ} (ht : 0 < t) (hl : l0 ≤ lam) (hm : m0 ≤ mu)
    (h : 2 < min l0 m0 * t) :
    both lam mu t ≤ max (2 * min l0 m0) (4 * min l0 m0 ^ 2 * t) * exp (-(min l0 m0 * t)) := by
  set m := min l0 m0
  have hmpos : 0 < m := by by_contra hc; push Not at hc; nlinarith [mul_nonpos_of_nonpos_of_nonneg hc ht.le]
  -- with the larger rate named first
  have key : ∀ a b : ℝ, m ≤ b → b ≤ a → both a b t ≤ max (2 * m) (4 * m ^ 2 * t) * exp (-(m * t)) := fun a b hb hab => by
    have hb0 : 0 < b := lt_of_lt_of_le hmpos hb
    have ha0 : 0 < a := lt_of_lt_of_le hb0 hab
    have hE := exp_pos (-(m * t))
    rcases le_total (2 * b) a with h2 | h2
    · have h3 := g_mul a b t
      have h4 : both a b t ≤ 2 * (b * exp (-(b * t))) := by
        have h5 : (a - b) * both a b t ≤ (a - b) * (2 * (b * exp (-(b * t)))) := by
          have e1 : (a - b) * both a b t = a * b * (exp (-(b * t)) - exp (-(a * t))) := by rw [← h3]; unfold both; ring
          rw [e1]
          have := mul_pos (mul_pos ha0 hb0) (exp_pos (-(a * t)))
          nlinarith [mul_nonneg (mul_nonneg hb0.le (exp_pos (-(b * t))).le) (by linarith : 0 ≤ a - 2 * b)]
        exact le_of_mul_le_mul_left h5 (by linarith)
      have h6 := rate_exp_down ht hb (by rw [div_le_iff₀ ht]; linarith)
      calc both a b t ≤ 2 * (m * exp (-(m * t))) := by linarith
        _ = 2 * m * exp (-(m * t)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_right (le_max_left _ _) hE.le
    · have h3 : g a b t ≤ t * exp (-(b * t)) := by
        have : g a b t ≤ ∫ _ in (0 : ℝ)..t, exp (-(b * t)) := by
          refine intervalIntegral.integral_mono_on ht.le ((cont _ _ _).intervalIntegrable _ _)
            (Continuous.intervalIntegrable (by fun_prop) _ _) fun u hu => exp_le_exp.mpr ?_
          nlinarith [mul_le_mul_of_nonneg_right hab hu.1]
        simpa using this
      have h4 : both a b t ≤ 2 * t * (b ^ 2 * exp (-(b * t))) := by
        have h5 : a * b ≤ 2 * b ^ 2 := by nlinarith
        calc both a b t ≤ (2 * b ^ 2) * (t * exp (-(b * t))) := mul_le_mul h5 h3 (g_nonneg _ _ ht.le) (by positivity)
          _ = _ := by ring
      have h6 := mul_le_mul_of_nonneg_left (sq_exp_down ht hb h) (by linarith : 0 ≤ 2 * t)
      calc both a b t ≤ 2 * t * (m ^ 2 * exp (-(m * t))) := h4.trans h6
        _ ≤ 4 * m ^ 2 * t * exp (-(m * t)) := by nlinarith [mul_pos (mul_pos ht (pow_pos hmpos 2)) hE]
        _ ≤ _ := mul_le_mul_of_nonneg_right (le_max_right _ _) hE.le
  rcases le_total mu lam with h' | h'
  · exact key lam mu ((min_le_right _ _).trans hm) h'
  · rw [both_comm]; exact key mu lam ((min_le_left _ _).trans hl) h'

end Surpyval.MultistateIllness

#print axioms Surpyval.MultistateIllness.illness_box_one
#print axioms Surpyval.MultistateIllness.illness_box_second
#print axioms Surpyval.MultistateIllness.illness_box_last
#print axioms Surpyval.MultistateIllness.illness_box_rate
#print axioms Surpyval.MultistateIllness.illness_box_density
#print axioms Surpyval.MultistateIllness.illness_box_density_split
#print axioms Surpyval.MultistateIllness.illness_box_density_far
