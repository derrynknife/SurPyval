import SurpyvalProofs.IntervalJets
import SurpyvalProofs.CountsOdds

/-!
# Proportional odds of a DiscreteWeibull: two peaks

Theorem 31 of `docs/proofs/counts.rst`: for four units the log-likelihood in `(a, b, β)` has two local maxima. The kernel encloses the slope at a point next to each, and the second derivatives over a cube with sides of `2 · 10^-9` around it (`IntervalJets`); the log-likelihood bends down by at least `m = 1/1000` in every direction there, so the highest point of the ball in the cube is inside it.
-/

open Real Set Filter Topology

namespace Surpyval.CountsOddsTwo

open IntervalJets CountsOdds

/-- The four units, with `z` 2.9, 2.7, 2.1 and 2.3: found failed by 4, failed on 7, still running at 3, found failed by 7. -/
noncomputable def fourUnits : List (OddsRow 1) := [⟨0, 4, fun _ => 29 / 10, 1⟩, ⟨6, 7, fun _ => 27 / 10, 1⟩, ⟨3, ⊤, fun _ => 21 / 10, 1⟩, ⟨0, 7, fun _ => 23 / 10, 1⟩]

/-- Their log-likelihood in `(a, b, β)`. -/
noncomputable def fourLik (x : ℝ × ℝ × ℝ) : ℝ := oddsLik fourUnits x.1 x.2.1 fun _ => x.2.2

/-! ## The expression -/

/-- Guesses of the logs of 3, 4, 6 and 7, and of the eight in the log-likelihood. -/
structure Guess where
  l3 : ℤ
  l4 : ℤ
  l6 : ℤ
  l7 : ℤ
  a1 : ℤ
  a2 : ℤ
  b1 : ℤ
  b2 : ℤ
  b3 : ℤ
  c1 : ℤ
  d1 : ℤ
  d2 : ℤ

open Ex

/-- `e^(e^(a + b log k)) - 1`. -/
def baseEx (c k : ℤ) : Ex := add (exp (exp (add x0 (mul x1 (log c (frac k 1)))))) (frac (-1) 1)

/-- `e^(β z)`, `z = n / 10`. -/
def tilt (n : ℤ) : Ex := exp (mul x2 (frac n 10))

/-- `-log (1 + e^(β z) B)`. -/
def soft (c n : ℤ) (B : Ex) : Ex := mul (frac (-1) 1) (log c (add (frac 1 1) (mul (tilt n) B)))

/-- The log-likelihood. -/
def likEx (g : Guess) : Ex :=
  add (add (add (mul x2 (frac 29 10)) (log g.a1 (baseEx g.l4 4))) (soft g.a2 29 (baseEx g.l4 4)))
    (add (add (add (add (mul x2 (frac 27 10)) (log g.b1 (add (baseEx g.l7 7) (mul (frac (-1) 1) (baseEx g.l6 6))))) (soft g.b2 27 (baseEx g.l7 7))) (soft g.b3 27 (baseEx g.l6 6)))
      (add (soft g.c1 21 (baseEx g.l3 3)) (add (add (mul x2 (frac 23 10)) (log g.d1 (baseEx g.l7 7))) (soft g.d2 23 (baseEx g.l7 7)))))

lemma val_base (c : ℤ) {k : ℕ} (hk : 0 < k) (x : V) : (baseEx c k).val x = baseOdds x.1 x.2.1 k := by
  have k0 : (0 : ℝ) < k := by exact_mod_cast hk
  simp only [baseEx, Ex.val, baseOdds, rpow_def_of_pos k0, ← Real.exp_add]
  push_cast; rw [div_one, mul_comm (Real.log k), div_one, sub_eq_add_neg]

lemma lik_val (g : Guess) {x : V} (hb : 0 < x.2.1) : (likEx g).val x = fourLik x := by
  have b0 := base_zero (a := x.1) hb
  have t : ∀ (r : OddsRow 1), (r.k0 : ℕ∞) < r.k1 → log (oddsSurv x.1 x.2.1 (lin (fun _ => x.2.2) r.z) r.k0 - oddsSurv x.1 x.2.1 (lin (fun _ => x.2.2) r.z) r.k1) = _ := fun r h => oddsTerm_eq hb r h (lin (fun _ => x.2.2) r.z)
  unfold fourLik oddsLik fourUnits
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, one_mul]
  rw [t ⟨0, 4, fun _ => 29 / 10, 1⟩ (by norm_num), t ⟨6, 7, fun _ => 27 / 10, 1⟩ (by simp only; exact_mod_cast (by norm_num : (6 : ℕ) < 7)), t ⟨3, ⊤, fun _ => 21 / 10, 1⟩ (by simp only; exact ENat.natCast_lt_top 3), t ⟨0, 7, fun _ => 23 / 10, 1⟩ (by norm_num)]
  have t4 : (4 : ℕ∞).toNat = 4 := rfl
  have t7 : (7 : ℕ∞).toNat = 7 := rfl
  have n4 : (4 : ℕ∞) ≠ ⊤ := ENat.natCast_ne_top 4
  have n7 : (7 : ℕ∞) ≠ ⊤ := ENat.natCast_ne_top 7
  simp only [t4, t7, n4, n7, ite_true, ite_false, b0, mul_zero, add_zero, Real.log_one, sub_zero, lin, Finset.univ_unique, Finset.sum_const, Finset.card_singleton, one_smul]
  have v3 := val_base g.l3 (k := 3) (by norm_num) x
  have v4 := val_base g.l4 (k := 4) (by norm_num) x
  have v6 := val_base g.l6 (k := 6) (by norm_num) x
  have v7 := val_base g.l7 (k := 7) (by norm_num) x
  push_cast at v3 v4 v6 v7
  simp only [likEx, soft, tilt, Ex.val, v3, v4, v6, v7]
  push_cast
  ring_nf

/-! ## From a small slope and a bend to a local maximum -/

/-- The square of the length. -/
def sqn (d : V) : ℝ := d.1 * d.1 + d.2.1 * d.2.1 + d.2.2 * d.2.2

lemma sqn_nonneg (d : V) : 0 ≤ sqn d := by unfold sqn; nlinarith [mul_self_nonneg d.1, mul_self_nonneg d.2.1, mul_self_nonneg d.2.2]

lemma sum_abs_le (d : V) : |d.1| + |d.2.1| + |d.2.2| ≤ 2 * √(sqn d) := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, sq_sqrt (sqn_nonneg d)]; unfold sqn
  nlinarith [sq_abs d.1, sq_abs d.2.1, sq_abs d.2.2, sq_nonneg (|d.1| - |d.2.1|), sq_nonneg (|d.2.1| - |d.2.2|), sq_nonneg (|d.1| - |d.2.2|)]

/-- Along each line the function gains at most its slope at the middle, less half the bend times the square of the way. -/
lemma gain_le (e : Ex) (p d : V) {m : ℝ} (fine : ∀ t ∈ Icc (0 : ℝ) 1, e.Fine (p + t • d)) (bend : ∀ t ∈ Icc (0 : ℝ) 1, e.d2 (p + t • d) d ≤ -m * sqn d) : e.val (p + d) ≤ e.val p + e.d1 p d - m * sqn d / 2 := by
  have D := fun t ht => line_deriv e p d t (fine t ht)
  -- the slope falls
  have s1 : AntitoneOn (fun t : ℝ => e.d1 (p + t • d) d + m * sqn d * t) (Icc 0 1) := by
    have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => e.d1 (p + t • d) d + m * sqn d * t) (e.d2 (p + t • d) d + m * sqn d) t := fun t ht => by
      exact ((D t ht).2.add ((hasDerivAt_id t).const_mul (m * sqn d))).congr_deriv (by rw [mul_one])
    refine antitoneOn_of_deriv_nonpos (convex_Icc _ _) (fun t ht => (hd t ht).continuousAt.continuousWithinAt) (fun t ht => (hd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [(hd t (interior_subset ht)).deriv]; linarith [bend t (interior_subset ht)]
  have s2 : AntitoneOn (fun t : ℝ => e.val (p + t • d) - e.d1 p d * t + m * sqn d / 2 * t ^ 2) (Icc 0 1) := by
    have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => e.val (p + t • d) - e.d1 p d * t + m * sqn d / 2 * t ^ 2) (e.d1 (p + t • d) d - e.d1 p d + m * sqn d * t) t := fun t ht => by
      refine (((D t ht).1.sub ((hasDerivAt_id t).const_mul (e.d1 p d))).add ((hasDerivAt_pow 2 t).const_mul (m * sqn d / 2))).congr_deriv ?_
      simp; ring
    refine antitoneOn_of_deriv_nonpos (convex_Icc _ _) (fun t ht => (hd t ht).continuousAt.continuousWithinAt) (fun t ht => (hd t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    rw [(hd t ht).deriv]
    have := s1 (left_mem_Icc.mpr zero_le_one) ht ht.1
    simp only [zero_smul, add_zero, mul_zero] at this
    linarith
  have := s2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp only [zero_smul, add_zero, mul_zero, one_smul, mul_one, sub_zero, one_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at this
  linarith

/-- With a slope of at most `γ` in each variable at the middle of a ball, and a bend of at least `m` all over it, there is a local maximum inside. -/
lemma peak_inside (e : Ex) (p : V) {r γ m : ℝ} (hr : 0 < r) (hγ : 0 ≤ γ) (hm : 0 < m) (h : 4 * γ < m * r) (fine : ∀ d, sqn d ≤ r ^ 2 → e.Fine (p + d)) (bend : ∀ d, sqn d ≤ r ^ 2 → ∀ d', e.d2 (p + d) d' ≤ -m * sqn d')
    (slope : ∀ d, e.d1 p d ≤ γ * (|d.1| + |d.2.1| + |d.2.2|)) : ∃ v, sqn (v - p) < r ^ 2 ∧ IsLocalMax e.val v ∧ e.val p ≤ e.val v ∧ e.val v ≤ e.val p + 2 * γ * r := by
  have cs : Continuous fun v : V => sqn (v - p) := by unfold sqn; fun_prop
  set K : Set V := {v | sqn (v - p) ≤ r ^ 2} with hK
  have hKb : K ⊆ Icc (p.1 - r) (p.1 + r) ×ˢ Icc (p.2.1 - r) (p.2.1 + r) ×ˢ Icc (p.2.2 - r) (p.2.2 + r) := fun v hv => by
    have hv : (v.1 - p.1) * (v.1 - p.1) + (v.2.1 - p.2.1) * (v.2.1 - p.2.1) + (v.2.2 - p.2.2) * (v.2.2 - p.2.2) ≤ r ^ 2 := hv
    have a : ∀ z : ℝ, z * z ≤ r ^ 2 → -r ≤ z ∧ z ≤ r := fun z hz => abs_le.mp (abs_le_of_sq_le_sq (by nlinarith) hr.le)
    obtain ⟨a1, a2⟩ := a (v.1 - p.1) (by nlinarith [mul_self_nonneg (v.2.1 - p.2.1), mul_self_nonneg (v.2.2 - p.2.2)])
    obtain ⟨b1, b2⟩ := a (v.2.1 - p.2.1) (by nlinarith [mul_self_nonneg (v.1 - p.1), mul_self_nonneg (v.2.2 - p.2.2)])
    obtain ⟨c1, c2⟩ := a (v.2.2 - p.2.2) (by nlinarith [mul_self_nonneg (v.1 - p.1), mul_self_nonneg (v.2.1 - p.2.1)])
    exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, by linarith, by linarith⟩
  have hKc : IsCompact K := (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)).of_isClosed_subset (isClosed_le cs continuous_const) hKb
  have pK : p ∈ K := by simp only [hK, mem_ofPred_eq, sub_self]; unfold sqn; simp; positivity
  have fK : ∀ v ∈ K, e.Fine v := fun v hv => by have := fine (v - p) hv; rwa [add_sub_cancel] at this
  obtain ⟨v, hv, hmax⟩ := hKc.exists_isMaxOn ⟨p, pK⟩ (val_continuous e fK)
  have pv : e.val p ≤ e.val v := hmax pK
  -- how far the highest point can be
  have scale : ∀ t ∈ Icc (0 : ℝ) 1, sqn (t • (v - p)) ≤ r ^ 2 := fun t ht => by
    have e1 : sqn (t • (v - p)) = t ^ 2 * sqn (v - p) := by unfold sqn; simp only [Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
    rw [e1]
    exact (mul_le_of_le_one_left (sqn_nonneg _) (pow_le_one₀ ht.1 ht.2)).trans hv
  have g := gain_le e p (v - p) (m := m) (fun t ht => fine _ (scale t ht)) fun t ht => bend _ (scale t ht) _
  rw [add_sub_cancel] at g
  set ρ := √(sqn (v - p)) with hρ
  have ρ0 : 0 ≤ ρ := sqrt_nonneg _
  have ρ2 : sqn (v - p) = ρ ^ 2 := (sq_sqrt (sqn_nonneg _)).symm
  have ρr : ρ ≤ r := by rw [hρ, sqrt_le_left hr.le]; exact hv
  have sl := (slope (v - p)).trans (mul_le_mul_of_nonneg_left (sum_abs_le _) hγ)
  rw [← hρ] at sl
  rw [ρ2] at g
  have inside : ρ < r := by
    rcases ρr.lt_or_eq with h1 | h1
    · exact h1
    · rw [h1] at g sl; nlinarith
  have i2 : sqn (v - p) < r ^ 2 := by rw [ρ2]; exact pow_lt_pow_left₀ inside ρ0 two_ne_zero
  refine ⟨v, i2, ?_, pv, ?_⟩
  · filter_upwards [(isOpen_lt cs continuous_const).mem_nhds i2] with w hw using hmax (show w ∈ K from le_of_lt hw)
  · nlinarith [mul_nonneg hm.le (sq_nonneg ρ), mul_le_mul_of_nonneg_left ρr hγ]

/-! ## What the kernel checks -/

/-- Second derivatives in units of `10^-8`. -/
structure Bend where
  h00 : ℤ
  h01 : ℤ
  h02 : ℤ
  h11 : ℤ
  h12 : ℤ
  h22 : ℤ

/-- Half the side of the cube, `10^-9`, rounded up. -/
def half : ℤ := 1208925819614630

/-- `[c - half, c + half]`. -/
def around (c : ℤ) : I := ⟨c - half, c + half⟩

/-- Within `2200 · 10^-8` of `c · 10^-8`. -/
def closeTo (X : I) (c : ℤ) : Bool := decide ((c - 2200) * S ≤ X.lo * 100000000) && decide (X.hi * 100000000 ≤ (c + 2200) * S)

/-- Within `10^-14` of 0. -/
def tinyIn (X : I) : Bool := decide (-S ≤ X.lo * 100000000000000) && decide (X.hi * 100000000000000 ≤ S)

/-- The second derivatives over the cube are near `B`. -/
def bends (j : Jet) (B : Bend) : Bool := j.ok && (closeTo j.h00 B.h00 && (closeTo j.h01 B.h01 && (closeTo j.h02 B.h02 && (closeTo j.h11 B.h11 && (closeTo j.h12 B.h12 && closeTo j.h22 B.h22)))))

/-- The slopes at the middle are near 0, and the value is near `c · 10^-10`. -/
def level (j : Jet) (c : ℤ) : Bool := j.ok && (tinyIn j.g0 && (tinyIn j.g1 && (tinyIn j.g2 && (decide ((c - 4) * S ≤ j.f.lo * 10000000000) && decide (j.f.hi * 10000000000 ≤ (c + 4) * S)))))

lemma close_real {X : I} {c : ℤ} {x : ℝ} (h : closeTo X c = true) (hx : X.Has x) : |x - c / 100000000| ≤ 22 / 1000000 := by
  simp only [closeTo, Bool.and_eq_true, decide_eq_true_eq] at h
  have h1 : ((c : ℝ) - 2200) * S ≤ X.lo * 100000000 := by exact_mod_cast h.1
  have h2 : (X.hi : ℝ) * 100000000 ≤ (c + 2200) * S := by exact_mod_cast h.2
  have s := S_pos
  have a1 : (c : ℝ) - 2200 ≤ x * 100000000 := le_of_mul_le_mul_right (by nlinarith [hx.1]) s
  have a2 : x * 100000000 ≤ (c : ℝ) + 2200 := le_of_mul_le_mul_right (by nlinarith [hx.2]) s
  rw [abs_le]; constructor <;> linarith

lemma tiny_real {X : I} {x : ℝ} (h : tinyIn X = true) (hx : X.Has x) : |x| ≤ 1 / 100000000000000 := by
  simp only [tinyIn, Bool.and_eq_true, decide_eq_true_eq] at h
  have h1 : (-S : ℝ) ≤ X.lo * 100000000000000 := by exact_mod_cast h.1
  have h2 : (X.hi : ℝ) * 100000000000000 ≤ S := by exact_mod_cast h.2
  have s := S_pos
  have a1 : -1 ≤ x * 100000000000000 := le_of_mul_le_mul_right (by nlinarith [hx.1]) s
  have a2 : x * 100000000000000 ≤ 1 := le_of_mul_le_mul_right (by nlinarith [hx.2]) s
  rw [abs_le]; constructor <;> linarith

/-- The quadratic form of `B`. -/
noncomputable def Bend.form (B : Bend) (d : V) : ℝ := (B.h00 * (d.1 * d.1) + B.h11 * (d.2.1 * d.2.1) + B.h22 * (d.2.2 * d.2.2) + 2 * B.h01 * (d.1 * d.2.1) + 2 * B.h02 * (d.1 * d.2.2) + 2 * B.h12 * (d.2.1 * d.2.2)) / 100000000

lemma form_near {j : Jet} {B : Bend} (h : bends j B = true) {v : ℝ} {D1 D2 : V → ℝ} (hj : j.Has v D1 D2) (d : V) : D2 d ≤ B.form d + 66 / 1000000 * sqn d := by
  simp only [bends, Bool.and_eq_true] at h
  obtain ⟨-, c0, c1, c2, c3, c4, c5⟩ := h
  obtain ⟨-, g0, g1, g2, h00, h01, h02, h11, h12, h22, -, ⟨b0, b1, b2, b3, b4, b5⟩, -, e⟩ := hj
  have k : ∀ {h c x y : ℝ}, |h - c| ≤ 22 / 1000000 → h * (x * y) ≤ c * (x * y) + 22 / 1000000 * ((x * x + y * y) / 2) := fun {h c x y} hh => by
    have h1 : (h - c) * (x * y) ≤ |h - c| * |x * y| := by rw [← abs_mul]; exact le_abs_self _
    have h2 : |x * y| ≤ (x * x + y * y) / 2 := by rw [abs_le]; constructor <;> nlinarith [sq_nonneg (x - y), sq_nonneg (x + y)]
    nlinarith [mul_le_mul hh h2 (abs_nonneg _) (by norm_num)]
  rw [e]; unfold Bend.form sqn
  have k0 := k (x := d.1) (y := d.1) (close_real c0 b0)
  have k1 := k (x := d.1) (y := d.2.1) (close_real c1 b1)
  have k2 := k (x := d.1) (y := d.2.2) (close_real c2 b2)
  have k3 := k (x := d.2.1) (y := d.2.1) (close_real c3 b3)
  have k4 := k (x := d.2.1) (y := d.2.2) (close_real c4 b4)
  have k5 := k (x := d.2.2) (y := d.2.2) (close_real c5 b5)
  linarith

/-- The point with the middle `P / 2^80`. -/
noncomputable def pointOf (P : ℤ × ℤ × ℤ) : V := (P.1 / S, P.2.1 / S, P.2.2 / S)

/-- The checks give the local maximum. -/
lemma peak_of_checks {g : Guess} {P : ℤ × ℤ × ℤ} {B : Bend} {c : ℤ} (h1 : bends ((likEx g).jet (around P.1) (around P.2.1) (around P.2.2)) B = true) (h2 : level ((likEx g).jet ⟨P.1, P.1⟩ ⟨P.2.1, P.2.1⟩ ⟨P.2.2, P.2.2⟩) c = true)
    (hB : ∀ d, B.form d ≤ -(1066 / 1000000) * sqn d) (hP : (1 : ℝ) ≤ (pointOf P).2.1) :
    ∃ v, sqn (v - pointOf P) < (1 / 1000000000) ^ 2 ∧ IsLocalMax fourLik v ∧ |fourLik v - c / 10000000000| ≤ 5 / 10000000000 := by
  have s := S_pos
  have hc := h1; have hl := h2
  simp only [bends, Bool.and_eq_true] at hc
  simp only [level, Bool.and_eq_true, decide_eq_true_eq] at hl
  have sound := fun (d : V) (hd : sqn d ≤ (1 / 1000000000) ^ 2) => jet_sound (likEx g) (X := around P.1) (Y := around P.2.1) (Z := around P.2.2) (x := pointOf P + d) (by
      have a : |d.1| ≤ 1 / 1000000000 := abs_le_of_sq_le_sq (by unfold sqn at hd; nlinarith [mul_self_nonneg d.2.1, mul_self_nonneg d.2.2]) (by norm_num)
      exact inside a) (by
      have a : |d.2.1| ≤ 1 / 1000000000 := abs_le_of_sq_le_sq (by unfold sqn at hd; nlinarith [mul_self_nonneg d.1, mul_self_nonneg d.2.2]) (by norm_num)
      exact inside a) (by
      have a : |d.2.2| ≤ 1 / 1000000000 := abs_le_of_sq_le_sq (by unfold sqn at hd; nlinarith [mul_self_nonneg d.1, mul_self_nonneg d.2.1]) (by norm_num)
      exact inside a) hc.1
  have mid : ∀ z : ℤ, (⟨z, z⟩ : I).Has ((z : ℝ) / S) := fun z => by unfold I.Has; simp only; rw [div_mul_cancel₀ _ s.ne']; exact ⟨le_rfl, le_rfl⟩
  obtain ⟨-, val, g0, g1, g2, -, -, -, -, -, -, ⟨a0, a1, a2⟩, -, e1, -⟩ := jet_sound (likEx g) (x := pointOf P) (mid P.1) (mid P.2.1) (mid P.2.2) hl.1
  have t0 := tiny_real hl.2.1 a0
  have t1 := tiny_real hl.2.2.1 a1
  have t2 := tiny_real hl.2.2.2.1 a2
  obtain ⟨v, hv, loc, lo, hi⟩ := peak_inside (likEx g) (pointOf P) (r := 1 / 1000000000) (γ := 1 / 100000000000000) (m := 1 / 1000) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (fun d hd => (sound d hd).1)
    (fun d hd d' => by have := form_near h1 (sound d hd).2 d'; linarith [hB d']) fun d => by
      rw [e1]
      have k : ∀ {u x : ℝ}, |u| ≤ 1 / 100000000000000 → u * x ≤ 1 / 100000000000000 * |x| := fun {u x} h => (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_right h (abs_nonneg _))
      linarith [k (x := d.1) t0, k (x := d.2.1) t1, k (x := d.2.2) t2]
  have b0 : 0 < v.2.1 := by
    have a : |(v - pointOf P).2.1| ≤ 1 / 1000000000 := abs_le_of_sq_le_sq (by unfold sqn at hv; nlinarith [mul_self_nonneg (v - pointOf P).1, mul_self_nonneg (v - pointOf P).2.2]) (by norm_num)
    have := (abs_le.mp a).1
    simp only [Prod.snd_sub, Prod.fst_sub] at this; linarith
  refine ⟨v, hv, ?_, ?_⟩
  · have ev : ∀ᶠ w : V in 𝓝 v, 0 < w.2.1 := (isOpen_lt continuous_const (continuous_fst.comp continuous_snd)).mem_nhds b0
    refine loc.congr ?_
    filter_upwards [ev] with w hw using lik_val g hw
  · rw [← lik_val g b0]
    have f1 : ((c : ℝ) - 4) * S ≤ ((likEx g).jet ⟨P.1, P.1⟩ ⟨P.2.1, P.2.1⟩ ⟨P.2.2, P.2.2⟩).f.lo * 10000000000 := by exact_mod_cast hl.2.2.2.2.1
    have f2 : (((likEx g).jet ⟨P.1, P.1⟩ ⟨P.2.1, P.2.1⟩ ⟨P.2.2, P.2.2⟩).f.hi : ℝ) * 10000000000 ≤ (c + 4) * S := by exact_mod_cast hl.2.2.2.2.2
    have a1 : (c : ℝ) - 4 ≤ (likEx g).val (pointOf P) * 10000000000 := le_of_mul_le_mul_right (by nlinarith [val.1]) s
    have a2 : (likEx g).val (pointOf P) * 10000000000 ≤ (c : ℝ) + 4 := le_of_mul_le_mul_right (by nlinarith [val.2]) s
    rw [abs_le]; constructor <;> linarith
where
  inside {z : ℤ} {y : ℝ} (h : |y| ≤ 1 / 1000000000) : (around z).Has ((z : ℝ) / S + y) := by
    have s := S_pos
    have hh : (1 / 1000000000 : ℝ) * S ≤ half := by unfold S half; norm_num
    obtain ⟨l, u⟩ := abs_le.mp h
    unfold I.Has around; simp only; push_cast
    rw [add_mul, div_mul_cancel₀ _ s.ne']
    constructor <;> nlinarith

/-! ## The two points -/

/-- The middle of the ball around the lower peak, in units of `2^-80`, and guesses of the twelve logs there. -/
def lowMid : ℤ × ℤ × ℤ := (-19822179394020026284774658, 6212867229351642745977055, 3896261428542264986469158)

def lowLogs : Guess := ⟨1328140761516798092157978, 1675927046744002482639815, 2166104284888799333477885, 2352461021843119862642325, -11209259762714360095563746, 883748151070051539688084, -8460043310637563927152084, 2903207036772158648801933, 2070600635614537885166619, 22326857608315281924560, -7731489656228257236801463, 1603013534574579345746699⟩

/-- The second derivatives there. -/
def lowBend : Bend := ⟨-69307296, -117092957, -183261225, -206321976, -306740139, -488877969⟩

/-- The same for the higher peak. -/
def highMid : ℤ × ℤ × ℤ := (-7804490998512452371120547, 4502283015458960014352252, 171927621964822525701894)

def highLogs : Guess := ⟨1328140761516798092157978, 1675927046744002482639815, 2166104284888799333477885, 2352461021843119862642325, -1393297179640691831505576, 471557090729064775829020, 2086165685537714987725971, 3088031265669931141502209, 1849604445896594655973940, 150838863074815180909560, 2525987992281842260917525, 3024749129172752601151205⟩

def highBend : Bend := ⟨-204301029, -365266430, -266183589, -670622150, -445752832, -445290593⟩

lemma low_bends : bends ((likEx lowLogs).jet (around lowMid.1) (around lowMid.2.1) (around lowMid.2.2)) lowBend = true := by decide +kernel

lemma low_level : level ((likEx lowLogs).jet ⟨lowMid.1, lowMid.1⟩ ⟨lowMid.2.1, lowMid.2.1⟩ ⟨lowMid.2.2, lowMid.2.2⟩) (-33941070603) = true := by decide +kernel

lemma high_bends : bends ((likEx highLogs).jet (around highMid.1) (around highMid.2.1) (around highMid.2.2)) highBend = true := by decide +kernel

lemma high_level : level ((likEx highLogs).jet ⟨highMid.1, highMid.1⟩ ⟨highMid.2.1, highMid.2.1⟩ ⟨highMid.2.2, highMid.2.2⟩) (-33150885007) = true := by decide +kernel

lemma low_form (d : V) : lowBend.form d ≤ -(1066 / 1000000) * sqn d := by
  unfold Bend.form lowBend sqn; push_cast
  nlinarith [sq_nonneg (d.1 + (117092957 / 69200296) * d.2.1 + (183261225 / 69200296) * d.2.2), sq_nonneg (d.2.1 + (-25787813867909 / 62152977758783) * d.2.2), sq_nonneg d.2.2, sq_nonneg d.1, sq_nonneg d.2.1]

lemma high_form (d : V) : highBend.form d ≤ -(1066 / 1000000) * sqn d := by
  unfold Bend.form highBend sqn; push_cast
  nlinarith [sq_nonneg (d.1 + (365266430 / 204194029) * d.2.1 + (266183589 / 204194029) * d.2.2), sq_nonneg (d.2.1 + (-443418755312653 / 249687507078175) * d.2.2), sq_nonneg d.2.2, sq_nonneg d.1, sq_nonneg d.2.1]

/-- **Theorem 31** of counts.rst. For the four units the log-likelihood in `(a, b, β)` has a local maximum within `10^-7` of each of `(-6.455723645, 3.724201223, 0.1422151957)`, with a log-likelihood of -3.315089 to six places, and `(-16.39652249, 5.13916332, 3.222911915)`, with -3.394107. -/
theorem odds_two_peaks :
    (∃ v : ℝ × ℝ × ℝ, IsLocalMax fourLik v ∧ (|v.1 + 6.455723645| ≤ 1 / 10 ^ 7 ∧ |v.2.1 - 3.724201223| ≤ 1 / 10 ^ 7 ∧ |v.2.2 - 0.1422151957| ≤ 1 / 10 ^ 7) ∧ |fourLik v + 3.315089| ≤ 1 / 2 / 10 ^ 6) ∧
      ∃ v : ℝ × ℝ × ℝ, IsLocalMax fourLik v ∧ (|v.1 + 16.39652249| ≤ 1 / 10 ^ 7 ∧ |v.2.1 - 5.13916332| ≤ 1 / 10 ^ 7 ∧ |v.2.2 - 3.222911915| ≤ 1 / 10 ^ 7) ∧ |fourLik v + 3.394107| ≤ 1 / 2 / 10 ^ 6 := by
  have near : ∀ {v q : V}, sqn (v - q) < (1 / 1000000000) ^ 2 → |v.1 - q.1| ≤ 1 / 1000000000 ∧ |v.2.1 - q.2.1| ≤ 1 / 1000000000 ∧ |v.2.2 - q.2.2| ≤ 1 / 1000000000 := fun {v q} h => by
    have h : (v.1 - q.1) * (v.1 - q.1) + (v.2.1 - q.2.1) * (v.2.1 - q.2.1) + (v.2.2 - q.2.2) * (v.2.2 - q.2.2) < (1 / 1000000000) ^ 2 := h
    refine ⟨abs_le_of_sq_le_sq ?_ (by norm_num), abs_le_of_sq_le_sq ?_ (by norm_num), abs_le_of_sq_le_sq ?_ (by norm_num)⟩ <;>
      nlinarith [mul_self_nonneg (v.1 - q.1), mul_self_nonneg (v.2.1 - q.2.1), mul_self_nonneg (v.2.2 - q.2.2)]
  obtain ⟨v, hv, lv, fv⟩ := peak_of_checks high_bends high_level high_form (by unfold pointOf highMid S; norm_num)
  obtain ⟨w, hw, lw, fw⟩ := peak_of_checks low_bends low_level low_form (by unfold pointOf lowMid S; norm_num)
  obtain ⟨a1, a2, a3⟩ := near hv
  obtain ⟨b1, b2, b3⟩ := near hw
  unfold pointOf highMid S at a1 a2 a3
  unfold pointOf lowMid S at b1 b2 b3
  simp only at a1 a2 a3 b1 b2 b3
  push_cast at a1 a2 a3 b1 b2 b3 fv fw
  rw [abs_le] at a1 a2 a3 b1 b2 b3 fv fw
  refine ⟨⟨v, lv, ⟨?_, ?_, ?_⟩, ?_⟩, w, lw, ⟨?_, ?_, ?_⟩, ?_⟩ <;> rw [abs_le] <;> constructor <;> norm_num at * <;> linarith

end Surpyval.CountsOddsTwo

#print axioms Surpyval.CountsOddsTwo.odds_two_peaks
