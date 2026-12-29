import SurpyvalProofs.CopulasTheorem1
import SurpyvalProofs.CopulasFrank

/-!
# One series seen, the other in a range that does not hold it

`docs/proofs/copulas.rst`, Lemma 8: how fast the chance of such a row falls with `θ`, for each of
the four families.
-/

open Set

namespace Surpyval.CopulasGiven

open CopulasRows

/-- The chance that the second probability is at most `v`, given the first at `u`. -/
noncomputable def given (G : Gen) (u v : ℝ) : ℝ := G.g u * G.D 1 (G.tau u + G.tau v)

/-- It is the likelihood of a row seen at `u`, with the range `[0, v]` for the other series. -/
lemma like_low (G : Gen) (u v : ℝ) : G.like ⟨[u], [(0, v)]⟩ = given G u v := by
  simp [Gen.like, rng, given]

/-- `g u * D 1 (tau u) = 1`: the chance of anything at all. -/
lemma whole {G : Gen} (hG : G.Good) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : G.g u * G.D 1 (G.tau u) = 1 := by
  have t0 := hG.falls.pos hu
  have d1 := (hG.chain 0 (G.tau u) t0).comp u (hG.slope u hu)
  have d2 : HasDerivAt (G.D 0 ∘ G.tau) 1 u := by
    refine (hasDerivAt_id u).congr_of_eventuallyEq ?_
    filter_upwards [isOpen_Ioo.mem_nhds hu] with v hv using hG.inv v ⟨hv.1, hv.2.le⟩
  have e := d1.unique d2
  simp only [zero_add] at e
  linarith

/-- With the range `[v, 1]` it is the rest of 1. -/
lemma like_high {G : Gen} (hG : G.Good) {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : 0 < v) :
    G.like ⟨[u], [(v, 1)]⟩ = 1 - given G u v := by
  have w := whole hG hu
  simp [Gen.like, rng, given, hv.ne', hG.falls.one, mul_sub]
  linarith

/-- `1 - p w ≤ (1 + w)^(-p)`. -/
lemma power_below {w p : ℝ} (hw : 0 ≤ w) (hp : 0 ≤ p) : 1 - p * w ≤ (1 + w) ^ (-p) := by
  rw [Real.rpow_def_of_pos (by linarith)]
  have a := Real.add_one_le_exp (Real.log (1 + w) * -p)
  have b := Real.log_le_sub_one_of_pos (show 0 < 1 + w by linarith)
  have c := mul_le_mul_of_nonneg_left (show Real.log (1 + w) ≤ w by linarith) hp
  linarith

/-! ## Clayton -/

lemma clayton_given {θ u v : ℝ} (h : 0 < θ) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    given (clayton θ) u v = (1 + ((u / v) ^ θ - u ^ θ)) ^ (-(1 + 1 / θ)) := by
  have pu := Real.rpow_pos_of_pos hu.1 θ
  have pv := Real.rpow_pos_of_pos hv.1 θ
  have v1 := Real.rpow_lt_one hv.1.le hv.2 h
  have E : 1 + θ * ((clayton θ).tau u + (clayton θ).tau v)
      = u ^ (-θ) * (1 + ((u / v) ^ θ - u ^ θ)) := by
    simp only [clayton]
    rw [Real.rpow_neg hu.1.le, Real.rpow_neg hv.1.le, Real.div_rpow hu.1.le hv.1.le]
    have := h.ne'
    have := pu.ne'
    have := pv.ne'
    field_simp
    ring
  have p : 0 < 1 + ((u / v) ^ θ - u ^ θ) := by
    rw [Real.div_rpow hu.1.le hv.1.le]
    have : u ^ θ ≤ u ^ θ / v ^ θ := by rw [le_div_iff₀ pv]; nlinarith
    linarith
  change u ^ (-θ - 1) * ((∏ i ∈ Finset.range 1, (1 + (i : ℝ) * θ))
    * (1 + θ * ((clayton θ).tau u + (clayton θ).tau v)) ^ (-(1 / θ) - ((1 : ℕ) : ℝ))) = _
  rw [E, Real.mul_rpow (Real.rpow_pos_of_pos hu.1 _).le p.le, ← Real.rpow_mul hu.1.le]
  simp only [Finset.range_one, Finset.prod_singleton, Nat.cast_zero, zero_mul, add_zero, one_mul,
    Nat.cast_one]
  rw [← mul_assoc, ← Real.rpow_add hu.1]
  have e : -θ - 1 + -θ * (-(1 / θ) - 1) = 0 := by have := h.ne'; field_simp; ring
  rw [e, Real.rpow_zero, one_mul]
  congr 1; ring

/-- **Lemma 8** of copulas.rst, Clayton, `[0, v]` with `v < u`; `d = log (u / v)`. -/
theorem clayton_low {θ u v : ℝ} (h : 0 < θ) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : 0 < v) (hvu : v < u) :
    (clayton θ).like ⟨[u], [(0, v)]⟩ ≤ Real.exp (-((1 + θ) * Real.log (u / v))) := by
  have q : 0 < u / v := div_pos hu.1 hv
  have u1 := Real.rpow_le_one hu.1.le hu.2.le h.le
  have pq := Real.rpow_pos_of_pos q θ
  rw [like_low, clayton_given h hu ⟨hv, hvu.trans hu.2⟩]
  calc (1 + ((u / v) ^ θ - u ^ θ)) ^ (-(1 + 1 / θ)) ≤ ((u / v) ^ θ) ^ (-(1 + 1 / θ)) := by
        refine Real.rpow_le_rpow_of_nonpos pq (by linarith) ?_
        have : 0 < 1 / θ := by positivity
        linarith
    _ = _ := by
        rw [← Real.rpow_mul q.le, Real.rpow_def_of_pos q]
        congr 1
        have := h.ne'
        field_simp
        ring

/-- **Lemma 8** of copulas.rst, Clayton, `[v, 1]` with `v > u`; `d = log (v / u)`. -/
theorem clayton_high {θ u v : ℝ} (h : 0 < θ) (hu : 0 < u) (huv : u < v) (hv : v < 1) :
    (clayton θ).like ⟨[u], [(v, 1)]⟩ ≤ (1 + 1 / θ) * Real.exp (-(θ * Real.log (v / u))) := by
  have hv0 := hu.trans huv
  have hu' : u ∈ Ioo (0 : ℝ) 1 := ⟨hu, huv.trans hv⟩
  have q : 0 < u / v := div_pos hu hv0
  have pu := Real.rpow_pos_of_pos hu θ
  have pv := Real.rpow_pos_of_pos hv0 θ
  have v1 := Real.rpow_lt_one hv0.le hv h
  have w0 : 0 ≤ (u / v) ^ θ - u ^ θ := by
    rw [Real.div_rpow hu.le hv0.le, sub_nonneg, le_div_iff₀ pv]; nlinarith
  have p1 : 0 < 1 / θ := by positivity
  rw [like_high (clayton_good h) hu' hv0, clayton_given h hu' ⟨hv0, hv⟩]
  set w := (u / v) ^ θ - u ^ θ with hw
  have key := power_below w0 (show 0 ≤ 1 + 1 / θ by linarith)
  have e : Real.exp (-(θ * Real.log (v / u))) = (u / v) ^ θ := by
    rw [Real.rpow_def_of_pos q, ← inv_div v u, Real.log_inv]; ring_nf
  rw [e]
  have : w ≤ (u / v) ^ θ := by linarith
  nlinarith

/-! ## Gumbel -/

/-- With `x = -log u`, `A = (x^θ + y^θ)^(1/θ)`: the chance is `e^(x - A) (A / x)^(1 - θ)`. -/
lemma gumbel_given {θ u v : ℝ} (h : 1 ≤ θ) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    given (gumbel θ) u v = Real.exp (-Real.log u
        - ((-Real.log u) ^ θ + (-Real.log v) ^ θ) ^ (1 / θ)
        - (θ - 1) * (Real.log (((-Real.log u) ^ θ + (-Real.log v) ^ θ) ^ (1 / θ))
          - Real.log (-Real.log u))) := by
  have hθ : 0 < θ := by linarith
  have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu.1 hu.2)
  have y0 : 0 < -Real.log v := neg_pos.mpr (Real.log_neg hv.1 hv.2)
  set x := -Real.log u with hx
  set T := x ^ θ + (-Real.log v) ^ θ with hT
  have T0 : 0 < T := add_pos (Real.rpow_pos_of_pos x0 _) (Real.rpow_pos_of_pos y0 _)
  set A := T ^ (1 / θ) with hA
  have A0 : 0 < A := Real.rpow_pos_of_pos T0 _
  have TA : T = A ^ θ := by
    rw [hA, ← Real.rpow_mul T0.le, one_div_mul_cancel hθ.ne', Real.rpow_one]
  have e0 : given (gumbel θ) u v
      = θ * x ^ (θ - 1) * u⁻¹ * (((θ * T) ^ 1)⁻¹ * (Real.exp (-A) * A)) := by
    simp only [given, gumbel, gumbelPoly]
    simp [hA, hT, hx]
  have eu : u⁻¹ = Real.exp x := by rw [hx, Real.exp_neg, Real.exp_log hu.1]
  rw [e0, eu, pow_one, TA, sub_sub, Real.exp_sub, Real.exp_add, Real.exp_neg,
    show (θ - 1) * (Real.log A - Real.log x) = Real.log A * (θ - 1) - Real.log x * (θ - 1) by ring,
    Real.exp_sub, ← Real.rpow_def_of_pos A0, ← Real.rpow_def_of_pos x0, Real.rpow_sub_one A0.ne']
  have := hθ.ne'
  have := A0.ne'
  have := (Real.rpow_pos_of_pos A0 θ).ne'
  have := (Real.rpow_pos_of_pos x0 (θ - 1)).ne'
  have := (Real.exp_pos A).ne'
  field_simp
  rw [← Real.exp_add]; simp

/-- **Lemma 8** of copulas.rst, Gumbel, `[0, v]` with `v < u`; `d` is the difference of the
`log (-log)`. -/
theorem gumbel_low {θ u v : ℝ} (h : 1 ≤ θ) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : 0 < v) (hvu : v < u) :
    (gumbel θ).like ⟨[u], [(0, v)]⟩
      ≤ Real.exp (-((θ - 1) * (Real.log (-Real.log v) - Real.log (-Real.log u)))) := by
  have hθ : 0 < θ := by linarith
  have hv' : v ∈ Ioo (0 : ℝ) 1 := ⟨hv, hvu.trans hu.2⟩
  have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu.1 hu.2)
  have y0 : 0 < -Real.log v := neg_pos.mpr (Real.log_neg hv'.1 hv'.2)
  have xy : -Real.log u < -Real.log v := neg_lt_neg (Real.log_lt_log hv hvu)
  rw [like_low, gumbel_given h hu hv']
  refine Real.exp_le_exp.mpr ?_
  have px := Real.rpow_pos_of_pos x0 θ
  have py := Real.rpow_pos_of_pos y0 θ
  have A : -Real.log v ≤ ((-Real.log u) ^ θ + (-Real.log v) ^ θ) ^ (1 / θ) := by
    calc -Real.log v = ((-Real.log v) ^ θ) ^ (1 / θ) := by
          rw [← Real.rpow_mul y0.le, mul_one_div_cancel hθ.ne', Real.rpow_one]
      _ ≤ _ := Real.rpow_le_rpow py.le (by linarith) (by positivity)
  have L := Real.log_le_log y0 A
  have := mul_le_mul_of_nonneg_left (sub_le_sub_right L (Real.log (-Real.log u)))
    (show 0 ≤ θ - 1 by linarith)
  linarith

/-- **Lemma 8** of copulas.rst, Gumbel, `[v, 1]` with `v > u`. -/
theorem gumbel_high {θ u v : ℝ} (h : 1 ≤ θ) (hu : 0 < u) (huv : u < v) (hv : v < 1) :
    (gumbel θ).like ⟨[u], [(v, 1)]⟩ ≤ (1 - 2 * Real.log u / θ)
      * Real.exp (-(θ * (Real.log (-Real.log u) - Real.log (-Real.log v)))) := by
  have hθ : 0 < θ := by linarith
  have hu' : u ∈ Ioo (0 : ℝ) 1 := ⟨hu, huv.trans hv⟩
  have hv' : v ∈ Ioo (0 : ℝ) 1 := ⟨hu.trans huv, hv⟩
  have x0 : 0 < -Real.log u := neg_pos.mpr (Real.log_neg hu'.1 hu'.2)
  have y0 : 0 < -Real.log v := neg_pos.mpr (Real.log_neg hv'.1 hv'.2)
  have xy : -Real.log v < -Real.log u := neg_lt_neg (Real.log_lt_log hu huv)
  rw [like_high (gumbel_good h) hu' hv'.1, gumbel_given h hu' hv']
  set x := -Real.log u with hx
  set y := -Real.log v with hy
  have px := Real.rpow_pos_of_pos x0 θ
  have py := Real.rpow_pos_of_pos y0 θ
  -- `s = (y / x)^θ`, `W = log (A / x) = log (1 + s) / θ`
  set s := Real.exp (-(θ * (Real.log x - Real.log y))) with hs
  have s0 : 0 < s := Real.exp_pos _
  have es : y ^ θ = x ^ θ * s := by
    rw [Real.rpow_def_of_pos y0, Real.rpow_def_of_pos x0, hs, ← Real.exp_add]; ring_nf
  have s1 : s < 1 := by
    rw [hs, ← Real.exp_zero]
    refine Real.exp_lt_exp.mpr (neg_lt_zero.mpr (mul_pos hθ (sub_pos.mpr (Real.log_lt_log y0 xy))))
  have eA : (x ^ θ + y ^ θ) ^ (1 / θ) = x * Real.exp (Real.log (1 + s) / θ) := by
    rw [es, show x ^ θ + x ^ θ * s = x ^ θ * (1 + s) by ring, Real.mul_rpow px.le (by linarith),
      ← Real.rpow_mul x0.le, mul_one_div_cancel hθ.ne', Real.rpow_one,
      Real.rpow_def_of_pos (by linarith), mul_one_div]
  set W := Real.log (1 + s) / θ with hW
  have W0 : 0 ≤ W := div_nonneg (Real.log_nonneg (by linarith)) hθ.le
  have W1 : W ≤ s / θ := div_le_div_of_nonneg_right
    (by linarith [Real.log_le_sub_one_of_pos (show 0 < 1 + s by linarith)]) hθ.le
  have W2 : W ≤ 1 := W1.trans ((div_le_one hθ).mpr (by linarith))
  have eW : Real.exp W - 1 ≤ 2 * W := by
    have := Real.abs_exp_sub_one_le (x := W) (by rwa [abs_of_nonneg W0])
    rw [abs_of_nonneg W0] at this
    exact (le_abs_self _).trans this
  rw [eA, Real.log_mul x0.ne' (Real.exp_ne_zero _), Real.log_exp]
  have low := Real.add_one_le_exp (x - x * Real.exp W - (θ - 1) * (Real.log x + W - Real.log x))
  have m := mul_le_mul_of_nonneg_left eW x0.le
  have e1 : 1 - 2 * Real.log u / θ = 1 + 2 * x / θ := by rw [hx]; ring
  rw [e1]
  have k : (2 * x + θ) * W ≤ (1 + 2 * x / θ) * s := by
    calc (2 * x + θ) * W ≤ (2 * x + θ) * (s / θ) :=
          mul_le_mul_of_nonneg_left W1 (by linarith)
      _ = _ := by have := hθ.ne'; field_simp; ring
  nlinarith

/-! ## Joe -/

/-- With `a = 1 - u`, `b = 1 - v` and `S = a^θ + b^θ - (a b)^θ`. -/
lemma joe_given {θ u v : ℝ} (h : 1 ≤ θ) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    given (joe θ) u v = (1 - u) ^ (θ - 1) * (1 - (1 - v) ^ θ)
      * ((1 - u) ^ θ + (1 - v) ^ θ - (1 - u) ^ θ * (1 - v) ^ θ) ^ (1 / θ - 1) := by
  have hθ : 0 < θ := by linarith
  have a0 : 0 < 1 - u := by linarith [hu.2]
  have b0 : 0 < 1 - v := by linarith [hv.2]
  have a1 := Real.rpow_lt_one a0.le (by linarith [hu.1]) hθ
  have b1 := Real.rpow_lt_one b0.le (by linarith [hv.1]) hθ
  have pa := Real.rpow_pos_of_pos a0 θ
  have pb := Real.rpow_pos_of_pos b0 θ
  have ex : Real.exp (-((joe θ).tau u + (joe θ).tau v)) = (1 - (1 - u) ^ θ) * (1 - (1 - v) ^ θ) := by
    simp only [joe]
    rw [neg_add, neg_neg, neg_neg, Real.exp_add, Real.exp_log (by linarith),
      Real.exp_log (by linarith)]
  have S0 : 0 < (1 - u) ^ θ + (1 - v) ^ θ - (1 - u) ^ θ * (1 - v) ^ θ := by nlinarith
  have e : 1 - (1 - (1 - u) ^ θ) * (1 - (1 - v) ^ θ)
      = (1 - u) ^ θ + (1 - v) ^ θ - (1 - u) ^ θ * (1 - v) ^ θ := by ring
  change θ * (1 - u) ^ (θ - 1) / (1 - (1 - u) ^ θ)
    * ((1 - Real.exp (-((joe θ).tau u + (joe θ).tau v))) ^ (1 / θ)
    * (joePoly (1 / θ) 0).eval (Real.exp (-((joe θ).tau u + (joe θ).tau v))
      / (1 - Real.exp (-((joe θ).tau u + (joe θ).tau v)))) / θ) = _
  rw [ex, e, joePoly, Polynomial.eval_X, Real.rpow_sub_one S0.ne']
  have := S0.ne'
  have := hθ.ne'
  have : 1 - (1 - u) ^ θ ≠ 0 := by linarith
  field_simp

/-- **Lemma 8** of copulas.rst, Joe, `[0, v]` with `v < u`; `d = log ((1 - v) / (1 - u))`. -/
theorem joe_low {θ u v : ℝ} (h : 1 ≤ θ) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : 0 < v) (hvu : v < u) :
    (joe θ).like ⟨[u], [(0, v)]⟩
      ≤ Real.exp (-((θ - 1) * (Real.log (1 - v) - Real.log (1 - u)))) := by
  have hθ : 0 < θ := by linarith
  have hv' : v ∈ Ioo (0 : ℝ) 1 := ⟨hv, hvu.trans hu.2⟩
  have a0 : 0 < 1 - u := by linarith [hu.2]
  have b0 : 0 < 1 - v := by linarith [hv'.2]
  have b1 := Real.rpow_lt_one b0.le (by linarith) hθ
  have pa := Real.rpow_pos_of_pos a0 θ
  have pb := Real.rpow_pos_of_pos b0 θ
  rw [like_low, joe_given h hu hv']
  have neg : 1 / θ - 1 ≤ 0 := by linarith [(div_le_one hθ).mpr h]
  have S : (1 - v) ^ θ ≤ (1 - u) ^ θ + (1 - v) ^ θ - (1 - u) ^ θ * (1 - v) ^ θ := by nlinarith
  have k := Real.rpow_le_rpow_of_nonpos pb S neg
  have e : ((1 - v) ^ θ) ^ (1 / θ - 1) = (1 - v) ^ (-(θ - 1)) := by
    rw [← Real.rpow_mul b0.le]; congr 1; have := hθ.ne'; field_simp; ring
  rw [e] at k
  have pa1 := Real.rpow_pos_of_pos a0 (θ - 1)
  calc _ ≤ (1 - u) ^ (θ - 1) * 1 * (1 - v) ^ (-(θ - 1)) :=
        mul_le_mul (mul_le_mul_of_nonneg_left (by linarith) pa1.le) k
          (Real.rpow_nonneg (pb.le.trans S) _) (by positivity)
    _ = _ := by
        rw [mul_one, Real.rpow_def_of_pos a0, Real.rpow_def_of_pos b0, ← Real.exp_add]
        congr 1; ring

/-- **Lemma 8** of copulas.rst, Joe, `[v, 1]` with `v > u`. -/
theorem joe_high {θ u v : ℝ} (h : 1 ≤ θ) (hu : 0 < u) (huv : u < v) (hv : v < 1) :
    (joe θ).like ⟨[u], [(v, 1)]⟩
      ≤ 2 * Real.exp (-(θ * (Real.log (1 - u) - Real.log (1 - v)))) := by
  have hθ : 0 < θ := by linarith
  have hu' : u ∈ Ioo (0 : ℝ) 1 := ⟨hu, huv.trans hv⟩
  have hv' : v ∈ Ioo (0 : ℝ) 1 := ⟨hu.trans huv, hv⟩
  have a0 : 0 < 1 - u := by linarith [hu'.2]
  have b0 : 0 < 1 - v := by linarith
  have a1 := Real.rpow_lt_one a0.le (by linarith) hθ
  have b1 := Real.rpow_lt_one b0.le (by linarith [hv'.1]) hθ
  have pa := Real.rpow_pos_of_pos a0 θ
  have pb := Real.rpow_pos_of_pos b0 θ
  rw [like_high (joe_good h) hu' hv'.1, joe_given h hu' hv']
  -- `s = (b / a)^θ`
  set s := Real.exp (-(θ * (Real.log (1 - u) - Real.log (1 - v)))) with hs
  have s0 : 0 < s := Real.exp_pos _
  have es : (1 - v) ^ θ = (1 - u) ^ θ * s := by
    rw [Real.rpow_def_of_pos b0, Real.rpow_def_of_pos a0, hs, ← Real.exp_add]; ring_nf
  have bs : (1 - v) ^ θ ≤ s := by rw [es]; nlinarith
  have S : (1 - u) ^ θ + (1 - v) ^ θ - (1 - u) ^ θ * (1 - v) ^ θ
      = (1 - u) ^ θ * (1 + (s - (1 - v) ^ θ)) := by rw [es]; ring
  have t0 : 0 ≤ s - (1 - v) ^ θ := by linarith
  have q0 : 0 ≤ 1 - 1 / θ := by linarith [(div_le_one hθ).mpr h]
  have q1 : 1 - 1 / θ ≤ 1 := by have : 0 < 1 / θ := by positivity
                                linarith
  have k := power_below t0 q0
  rw [S, Real.mul_rpow pa.le (by linarith), ← Real.rpow_mul a0.le]
  have e1 : (1 - u) ^ (θ - 1) * (1 - (1 - v) ^ θ) * ((1 - u) ^ (θ * (1 / θ - 1))
      * (1 + (s - (1 - v) ^ θ)) ^ (1 / θ - 1))
      = (1 - (1 - v) ^ θ) * (1 + (s - (1 - v) ^ θ)) ^ (-(1 - 1 / θ)) := by
    have : (1 - u) ^ (θ - 1) * (1 - u) ^ (θ * (1 / θ - 1)) = 1 := by
      rw [← Real.rpow_add a0]
      have : θ - 1 + θ * (1 / θ - 1) = 0 := by have := hθ.ne'; field_simp; ring
      rw [this, Real.rpow_zero]
    rw [show -(1 - 1 / θ) = 1 / θ - 1 by ring]
    linear_combination (1 - (1 - v) ^ θ) * (1 + (s - (1 - v) ^ θ)) ^ (1 / θ - 1) * this
  rw [e1]
  have k' : 1 - (s - (1 - v) ^ θ) ≤ (1 + (s - (1 - v) ^ θ)) ^ (-(1 - 1 / θ)) := by nlinarith
  have := mul_le_mul_of_nonneg_left k' (show 0 ≤ 1 - (1 - v) ^ θ by linarith)
  nlinarith

/-! ## Frank -/

lemma frank_given {θ u v : ℝ} (h : 0 < θ) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    given (frank θ) u v = Real.exp (-(θ * u)) * (1 - Real.exp (-(θ * v)))
      / (Real.exp (-(θ * u)) + Real.exp (-(θ * v)) - Real.exp (-(θ * u)) * Real.exp (-(θ * v))
        - Real.exp (-θ)) := by
  have G0 : 0 < 1 - Real.exp (-θ) := by linarith [exp_below_one (neg_lt_zero.mpr h)]
  have gu : 0 < 1 - Real.exp (-(θ * u)) := by
    linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hu.1))]
  have gv : 0 < 1 - Real.exp (-(θ * v)) := by
    linarith [exp_below_one (neg_lt_zero.mpr (mul_pos h hv.1))]
  have ex : (1 - Real.exp (-θ)) * Real.exp (-((frank θ).tau u + (frank θ).tau v))
      = (1 - Real.exp (-(θ * u))) * (1 - Real.exp (-(θ * v))) / (1 - Real.exp (-θ)) := by
    simp only [frank]
    rw [neg_add, neg_neg, neg_neg, Real.exp_add, Real.exp_log (div_pos gu G0),
      Real.exp_log (div_pos gv G0)]
    field_simp
  have Ev := Real.exp_lt_exp.mpr (show -θ < -(θ * v) by nlinarith [hv.2])
  have D0 : 0 < Real.exp (-(θ * u)) + Real.exp (-(θ * v))
      - Real.exp (-(θ * u)) * Real.exp (-(θ * v)) - Real.exp (-θ) := by
    nlinarith [Real.exp_pos (-(θ * u))]
  change θ * Real.exp (-(θ * u)) / (1 - Real.exp (-(θ * u)))
    * ((joePoly 0 0).eval ((1 - Real.exp (-θ)) * Real.exp (-((frank θ).tau u + (frank θ).tau v))
      / (1 - (1 - Real.exp (-θ)) * Real.exp (-((frank θ).tau u + (frank θ).tau v)))) / θ) = _
  rw [ex, joePoly, Polynomial.eval_X]
  have e : 1 - (1 - Real.exp (-(θ * u))) * (1 - Real.exp (-(θ * v))) / (1 - Real.exp (-θ))
      = (Real.exp (-(θ * u)) + Real.exp (-(θ * v)) - Real.exp (-(θ * u)) * Real.exp (-(θ * v))
        - Real.exp (-θ)) / (1 - Real.exp (-θ)) := by
    have := G0.ne'; field_simp; ring
  rw [e, div_div_div_cancel_right₀ G0.ne']
  have := D0.ne'
  have := h.ne'
  have := gu.ne'
  field_simp

/-- **Lemma 8** of copulas.rst, Frank, `[0, v]` with `v < u`. -/
theorem frank_low {θ u v : ℝ} (h : 0 < θ) (hu : u ∈ Ioo (0 : ℝ) 1) (hv : 0 < v) (hvu : v < u) :
    (frank θ).like ⟨[u], [(0, v)]⟩ ≤ Real.exp (-(θ * (u - v))) := by
  have hv' : v ∈ Ioo (0 : ℝ) 1 := ⟨hv, hvu.trans hu.2⟩
  rw [like_low, frank_given h hu hv']
  have E1 := Real.exp_lt_exp.mpr (show -θ < -(θ * u) by nlinarith [hu.2])
  have E2 := Real.exp_lt_exp.mpr (show -(θ * u) < -(θ * v) by nlinarith)
  have v1 := exp_below_one (neg_lt_zero.mpr (mul_pos h hv))
  have pu := Real.exp_pos (-(θ * u))
  have pv := Real.exp_pos (-(θ * v))
  have e : Real.exp (-(θ * u)) = Real.exp (-(θ * (u - v))) * Real.exp (-(θ * v)) := by
    rw [← Real.exp_add]; ring_nf
  have D0 : Real.exp (-(θ * v)) * (1 - Real.exp (-(θ * v))) ≤ Real.exp (-(θ * u))
      + Real.exp (-(θ * v)) - Real.exp (-(θ * u)) * Real.exp (-(θ * v)) - Real.exp (-θ) := by
    nlinarith
  have q : 0 < Real.exp (-(θ * v)) * (1 - Real.exp (-(θ * v))) := mul_pos pv (by linarith)
  rw [div_le_iff₀ (q.trans_le D0)]
  calc Real.exp (-(θ * u)) * (1 - Real.exp (-(θ * v)))
      = Real.exp (-(θ * (u - v))) * (Real.exp (-(θ * v)) * (1 - Real.exp (-(θ * v)))) := by
        rw [e]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_left D0 (Real.exp_pos _).le

/-- **Lemma 8** of copulas.rst, Frank, `[v, 1]` with `v > u`. -/
theorem frank_high {θ u v : ℝ} (h : 0 < θ) (hu : 0 < u) (huv : u < v) (hv : v < 1) :
    (frank θ).like ⟨[u], [(v, 1)]⟩ ≤ Real.exp (-(θ * (v - u))) := by
  have hu' : u ∈ Ioo (0 : ℝ) 1 := ⟨hu, huv.trans hv⟩
  have hv' : v ∈ Ioo (0 : ℝ) 1 := ⟨hu.trans huv, hv⟩
  rw [like_high (frank_good h) hu' hv'.1, frank_given h hu' hv']
  have pu := Real.exp_pos (-(θ * u))
  have pv := Real.exp_pos (-(θ * v))
  have E0 := Real.exp_pos (-θ)
  have E1 := Real.exp_lt_exp.mpr (show -θ < -(θ * v) by nlinarith)
  have u1 := exp_below_one (neg_lt_zero.mpr (mul_pos h hu))
  have e : Real.exp (-(θ * v)) = Real.exp (-(θ * (v - u))) * Real.exp (-(θ * u)) := by
    rw [← Real.exp_add]; ring_nf
  have D0 : 0 < Real.exp (-(θ * u)) + Real.exp (-(θ * v))
      - Real.exp (-(θ * u)) * Real.exp (-(θ * v)) - Real.exp (-θ) := by
    nlinarith [mul_pos pu (sub_pos.mpr (exp_below_one (neg_lt_zero.mpr (mul_pos h hv'.1))))]
  have q := Real.exp_pos (-(θ * (v - u)))
  have q1 := exp_below_one (show -(θ * (v - u)) < 0 by nlinarith)
  rw [sub_le_comm, le_div_iff₀ D0]
  -- `(1 - q) Δ ≤ e^(-θu) (1 - e^(-θv))`, with `e^(-θv) = q e^(-θu)`
  set a := Real.exp (-(θ * u))
  set c := Real.exp (-(θ * (v - u)))
  set E := Real.exp (-θ)
  rw [e] at E1 ⊢
  -- the difference is `q (Δ - a) + E - ... = q a (q - q a) + E (1 - q) ≥ 0`
  nlinarith [mul_pos (mul_pos q pu) q, mul_pos E0 (sub_pos.mpr q1),
    mul_nonneg (mul_pos (mul_pos q pu) q).le (sub_pos.mpr u1).le]

end Surpyval.CopulasGiven

#print axioms Surpyval.CopulasGiven.clayton_low
#print axioms Surpyval.CopulasGiven.clayton_high
#print axioms Surpyval.CopulasGiven.gumbel_low
#print axioms Surpyval.CopulasGiven.gumbel_high
#print axioms Surpyval.CopulasGiven.joe_low
#print axioms Surpyval.CopulasGiven.joe_high
#print axioms Surpyval.CopulasGiven.frank_low
#print axioms Surpyval.CopulasGiven.frank_high
