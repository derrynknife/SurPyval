import SurpyvalProofs.OneLook
import SurpyvalProofs.LateHalleyNumbers

/-!
# The last steps to the shape, by any means

"Good proposals" of `docs/proofs/weibull_direct_late.rst`, for a function `F` whose curvature changes slowly (`SlowBend`, `OneLook.lean`), and `q = k |F b| / F' b`.

* `any_step`: what `q` is at any place near `b`, by how close the tangent of `F` comes to 0 there.
* `halley_step`: Halley's step for `F` in `b` makes `q` at most `1.72 q²`, if `k` is a constant (all units late; a Gompertz).
* `halley_log_step`: Halley's step for `log (1 + b F)` in the log of `b` makes `q` at most `0.94 q`, if `|b F| ≤ 1/2`.
* `newton_last_step`: Newton's makes it at most `0.73 q²`, which is `SlowBend.step`.
* `last_steps`: so steps of these kinds, in any order, go to the root, and after `n` of them `q ≤ 0.94 ^ n / 4`; `last_steps_fast`: after `12 + n` of them `q ≤ 0.6 ^ n / 8`.
-/

open Real Set Filter Topology

namespace Surpyval.LateLast

variable {F F1 F2 k : ℝ → ℝ} {I : Set ℝ} (h : SlowBend F F1 F2 k I) {b : ℝ} (hb : b ∈ I)

include h hb

/-- How far `F` is from its tangent. -/
lemma tangent {c : ℝ} (hc : |c - b| ≤ log 2 / k b) :
    |F c - F b - F1 b * (c - b)| ≤ F1 b / k b * (exp (k b * |c - b|) - 1 - k b * |c - b|) := by
  have p0 := h.pos b hb
  have hk := h.kpos b hb
  set Q := |c - b| with hQd
  have hQ : 0 ≤ Q := abs_nonneg _
  obtain ⟨e, he', ec⟩ : ∃ e : ℝ, (e = 1 ∨ e = -1) ∧ c = b + e * Q := by
    rcases le_total 0 (c - b) with h0 | h0
    · exact ⟨1, Or.inl rfl, by rw [hQd, abs_of_nonneg h0]; ring⟩
    · exact ⟨-1, Or.inr rfl, by rw [hQd, abs_of_nonpos h0]; ring⟩
  have he2 : e * e = 1 := by rcases he' with h | h <;> rw [h] <;> norm_num
  have habs : ∀ s, 0 ≤ s → |b + e * s - b| = s := fun s hs => by
    rw [add_sub_cancel_left, abs_mul, abs_of_nonneg hs]; rcases he' with h | h <;> rw [h] <;> simp
  have hs2 : ∀ s ∈ Set.Icc 0 Q, |b + e * s - b| ≤ log 2 / k b := fun s hs => by rw [habs s hs.1]; exact hs.2.trans hc
  have both : ∀ g : ℝ, (g = 1 ∨ g = -1) → g * (F c - F b - F1 b * (c - b)) ≤ F1 b / k b * (exp (k b * Q) - 1 - k b * Q) := by
    intro g hg
    set φ : ℝ → ℝ := fun s => F1 b * (exp (k b * s) / k b - s) - g * (F (b + e * s) - F1 b * (e * s)) with hφ
    have dφ : ∀ s ∈ Set.Icc 0 Q, HasDerivAt φ (F1 b * (exp (k b * s) - 1) - g * (e * (F1 (b + e * s) - F1 b))) s := fun s hs => by
      have hsI := (h.near b hb (b + e * s) (hs2 s hs)).1
      have d1 : HasDerivAt (fun s => b + e * s) e s := by simpa using ((hasDerivAt_id s).const_mul e).const_add b
      have d2 : HasDerivAt (fun s => exp (k b * s)) (exp (k b * s) * k b) s := by simpa using ((hasDerivAt_id s).const_mul (k b)).exp
      have d3 : HasDerivAt (fun s => F (b + e * s)) (F1 (b + e * s) * e) s := HasDerivAt.comp s (h.d0 _ hsI) d1
      have d4 : HasDerivAt (fun s => F1 b * (e * s)) (F1 b * e) s := by simpa using ((hasDerivAt_id s).const_mul e).const_mul (F1 b)
      refine ((((d2.div_const (k b)).sub (hasDerivAt_id s)).const_mul (F1 b)).sub ((d3.sub d4).const_mul g)).congr_deriv ?_
      field_simp
    have mono : MonotoneOn φ (Set.Icc 0 Q) := monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun s hs => (dφ s hs).continuousAt.continuousWithinAt)
      (fun s hs => (dφ s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => by
        have hs := interior_subset hs
        rw [(dφ s hs).deriv]
        obtain ⟨r1, r2⟩ := h.slope_ratio hb (x := b + e * s) (hs2 s hs)
        rw [habs s hs.1] at r1 r2
        have r3 : 2 ≤ exp (k b * s) + exp (-(k b * s)) := by linarith [add_one_le_exp (k b * s), add_one_le_exp (-(k b * s))]
        have r4 := mul_le_mul_of_nonneg_left r3 p0.le
        rcases hg with rfl | rfl <;> rcases he' with h' | h' <;> rw [h'] at r1 r2 ⊢ <;> linarith
    have m := mono (left_mem_Icc.mpr hQ) (right_mem_Icc.mpr hQ) hQ
    simp only [hφ, mul_zero, add_zero, exp_zero, sub_zero] at m
    rw [← ec] at m
    have e6 : F1 b * (exp (k b * Q) / k b - Q) - F1 b * (1 / k b) = F1 b / k b * (exp (k b * Q) - 1 - k b * Q) := by field_simp; ring
    have e7 : c - b = e * Q := by rw [ec]; ring
    rw [e7]
    linarith
  have b1 := both 1 (Or.inl rfl)
  have b2 := both (-1) (Or.inr rfl)
  rw [abs_le]; constructor <;> linarith

/-- `q` at any place near `b`: by the way there, `p = k |c - b|`, and by how far from 0 the tangent of `F` is at its end. -/
theorem any_step {c : ℝ} (hc : |c - b| ≤ log 2 / k b) :
    c ∈ I ∧ lookSize F F1 k c * (1 - k b * |c - b| / 6) ≤
      exp (k b * |c - b|) * (k b * |F b + F1 b * (c - b)| / F1 b + (exp (k b * |c - b|) - 1 - k b * |c - b|)) := by
  have p0 := h.pos b hb
  have hk := h.kpos b hb
  obtain ⟨hcI, -, hkc⟩ := h.near b hb c hc
  refine ⟨hcI, ?_⟩
  have s1 := (h.slope_ratio hb hc).1
  have tan := tangent h hb hc
  set p := k b * |c - b| with hp
  have p1 := h.pos c hcI
  have kc := h.kpos c hcI
  have hF : |F c| ≤ |F b + F1 b * (c - b)| + F1 b / k b * (exp p - 1 - p) := by
    have := abs_add_le (F b + F1 b * (c - b)) (F c - F b - F1 b * (c - b))
    rw [show F b + F1 b * (c - b) + (F c - F b - F1 b * (c - b)) = F c by ring] at this
    linarith
  unfold lookSize
  rw [div_mul_eq_mul_div, div_le_iff₀ p1]
  have e0 : 0 ≤ exp p - 1 - p := by linarith [add_one_le_exp p]
  have R0 : 0 ≤ k b * |F b + F1 b * (c - b)| / F1 b + (exp p - 1 - p) := by positivity
  have eE : exp (-p) * exp p = 1 := by rw [← exp_add]; simp
  calc k c * |F c| * (1 - p / 6) = k c * (1 - p / 6) * |F c| := by ring
    _ ≤ k b * (|F b + F1 b * (c - b)| + F1 b / k b * (exp p - 1 - p)) := mul_le_mul hkc hF (abs_nonneg _) hk.le
    _ = F1 b * (k b * |F b + F1 b * (c - b)| / F1 b + (exp p - 1 - p)) := by field_simp
    _ = F1 b * exp (-p) * (exp p * (k b * |F b + F1 b * (c - b)| / F1 b + (exp p - 1 - p))) := by
        linear_combination -(F1 b * (k b * |F b + F1 b * (c - b)| / F1 b + (exp p - 1 - p))) * eE
    _ ≤ F1 c * (exp p * (k b * |F b + F1 b * (c - b)| / F1 b + (exp p - 1 - p))) := mul_le_mul_of_nonneg_right s1 (mul_nonneg (exp_pos p).le R0)
    _ = _ := by ring

omit h hb in
/-- the exponential over a short way -/
lemma exp_short {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 0.3411) : exp p ≤ 1.4066 ∧ exp p - 1 - p ≤ p ^ 2 * (1 / 2 + p / 6 + p ^ 2 / 24 + p ^ 3 / 100) := by
  constructor
  · exact (exp_le_exp.mpr h1).trans (by dyadic_interval [prec := 60])
  · have := Real.exp_bound' h0 (by linarith) (n := 5) (by norm_num)
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial] at this
    norm_num at this
    have : 0 ≤ p ^ 5 := by positivity
    linarith

/-- Halley's place for `F` in `b` itself: `now - _step(at)` of `fitters/direct_shape.py`. -/
noncomputable def halleyPlace (F F1 F2 : ℝ → ℝ) (b : ℝ) : ℝ := b - 2 * F b * F1 b / (2 * F1 b ^ 2 - F b * F2 b)

omit h hb in
lemma halley_number {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1 / 4) {p : ℝ} (hp0 : 0 ≤ p) (hp : p ≤ q / (1 - q / 2)) :
    exp p * (q ^ 2 / 2 / (1 - q / 2) + (exp p - 1 - p)) ≤ 1.72 * q ^ 2 := by
  have w : 0 < 1 - q / 2 := by linarith
  have s1 : (1 - q / 2)⁻¹ ≤ 8 / 7 := by rw [inv_le_comm₀ w (by norm_num)]; linarith
  have p1 : p ≤ 8 / 7 * q := hp.trans (by rw [div_eq_mul_inv]; nlinarith)
  have p2 : p ≤ 2 / 7 := by linarith
  have e1 : exp p ≤ 1.33072 := (exp_le_exp.mpr p2).trans (by dyadic_interval [prec := 60])
  have e2 := (exp_short hp0 (by linarith)).2
  have q2 := sq_nonneg q
  have pp : p ^ 2 ≤ 64 / 49 * q ^ 2 := by nlinarith
  have small : 1 / 2 + p / 6 + p ^ 2 / 24 + p ^ 3 / 100 ≤ 0.55126 := by
    have a : p ^ 2 ≤ (2 / 7) ^ 2 := pow_le_pow_left₀ hp0 p2 2
    have a' : p ^ 3 ≤ (2 / 7) ^ 3 := pow_le_pow_left₀ hp0 p2 3
    norm_num at a a'; linarith
  have e3 : exp p - 1 - p ≤ 0.720014 * q ^ 2 := by
    refine e2.trans ?_
    have := mul_le_mul pp small (by positivity) (by positivity)
    linarith
  have e4 : q ^ 2 / 2 / (1 - q / 2) ≤ 4 / 7 * q ^ 2 := by rw [div_eq_mul_inv]; nlinarith
  have e5 : 0 ≤ exp p - 1 - p := by linarith [add_one_le_exp p]
  have e6 : 0 ≤ q ^ 2 / 2 / (1 - q / 2) := by positivity
  have := mul_le_mul e1 (add_le_add e4 e3) (by linarith) (by norm_num)
  linarith

/-- **Halley's step if all entered late**, and for any `F` with a constant `k`: from `q ≤ 1/4` the next `q` is at most `1.72 q²`. -/
theorem halley_step (hconst : ∀ x ∈ I, k x = k b) (hq : lookSize F F1 k b ≤ 1 / 4) :
    0 < 2 * F1 b ^ 2 - F b * F2 b ∧ halleyPlace F F1 F2 b ∈ I ∧ lookSize F F1 k (halleyPlace F F1 F2 b) ≤ 1.72 * lookSize F F1 k b ^ 2 := by
  have p0 := h.pos b hb
  have hk := h.kpos b hb
  have h2 := (h.near b hb b (by simp only [sub_self, abs_zero]; positivity)).2.1
  set q := lookSize F F1 k b with hqd
  have hq0 : 0 ≤ q := div_nonneg (mul_nonneg hk.le (abs_nonneg _)) p0.le
  have eF : k b * |F b| = q * F1 b := by rw [hqd]; unfold lookSize; field_simp
  -- the third part of the step
  set a := F b * F2 b / (2 * F1 b ^ 2) with ha
  have ha1 : |a| ≤ q / 2 := by
    rw [ha, abs_div, abs_mul, abs_of_pos (show 0 < 2 * F1 b ^ 2 by positivity), div_le_iff₀ (by positivity)]
    have := mul_le_mul_of_nonneg_left h2 (abs_nonneg (F b))
    have e : |F b| * (k b * F1 b) = q * F1 b * F1 b := by rw [← eF]; ring
    rw [e] at this; linarith
  obtain ⟨a1, a2⟩ := abs_le.mp ha1
  have a3 : 0 < 1 - a := by linarith
  have eD : 2 * F1 b ^ 2 - F b * F2 b = 2 * F1 b ^ 2 * (1 - a) := by rw [ha]; field_simp
  have pD : 0 < 2 * F1 b ^ 2 - F b * F2 b := by rw [eD]; positivity
  refine ⟨pD, ?_⟩
  set c := halleyPlace F F1 F2 b with hc
  have ec : c - b = -(F b / F1 b / (1 - a)) := by rw [hc]; unfold halleyPlace; rw [eD]; field_simp; ring
  have ep : k b * |c - b| = q / (1 - a) := by
    rw [ec, abs_neg, abs_div, abs_div, abs_of_pos p0, abs_of_pos a3]
    have : k b * (|F b| / F1 b / (1 - a)) = k b * |F b| / F1 b / (1 - a) := by ring
    rw [this, eF]; field_simp
  have hp : k b * |c - b| ≤ q / (1 - q / 2) := by rw [ep]; exact div_le_div_of_nonneg_left hq0 (by linarith) (by linarith)
  have hp2 : q / (1 - q / 2) ≤ log 2 := by rw [div_le_iff₀ (by linarith)]; nlinarith [log_two_gt_d9]
  have hcn : |c - b| ≤ log 2 / k b := by rw [le_div_iff₀ hk]; linarith
  obtain ⟨hcI, -⟩ := any_step h hb hcn
  refine ⟨hcI, ?_⟩
  -- with a constant `k` nothing is lost by its change
  have tan := tangent h hb hcn
  have s1 := (h.slope_ratio hb hcn).1
  have pc := h.pos c hcI
  have num := halley_number hq0 hq (mul_nonneg hk.le (abs_nonneg _)) hp
  set p := k b * |c - b| with hpd
  have eE : exp (-p) * exp p = 1 := by rw [← exp_add]; simp
  have left : F b + F1 b * (c - b) = -(F b * a / (1 - a)) := by rw [ec]; field_simp; ring
  have l2 : k b * |F b + F1 b * (c - b)| ≤ F1 b * (q ^ 2 / 2 / (1 - q / 2)) := by
    rw [left, abs_neg, abs_div, abs_mul, abs_of_pos a3]
    have e : k b * (|F b| * |a| / (1 - a)) = F1 b * (q * |a| / (1 - a)) := by
      rw [show k b * (|F b| * |a| / (1 - a)) = k b * |F b| * |a| / (1 - a) by ring, eF]; ring
    rw [e]
    refine mul_le_mul_of_nonneg_left (div_le_div₀ (by positivity) ?_ (by linarith) (by linarith)) p0.le
    nlinarith
  have l3 : k b * |F c| ≤ F1 b * (q ^ 2 / 2 / (1 - q / 2) + (exp p - 1 - p)) := by
    have := abs_add_le (F b + F1 b * (c - b)) (F c - F b - F1 b * (c - b))
    rw [show F b + F1 b * (c - b) + (F c - F b - F1 b * (c - b)) = F c by ring] at this
    have t2 := mul_le_mul_of_nonneg_left (this.trans (add_le_add le_rfl tan)) hk.le
    have e : k b * (F1 b / k b * (exp p - 1 - p)) = F1 b * (exp p - 1 - p) := by field_simp
    rw [mul_add, e] at t2; linarith
  unfold lookSize
  rw [hconst c hcI, div_le_iff₀ pc]
  have e0 : 0 ≤ exp p - 1 - p := by linarith [add_one_le_exp p]
  have R0 : 0 ≤ q ^ 2 / 2 / (1 - q / 2) + (exp p - 1 - p) := add_nonneg (div_nonneg (by positivity) (by linarith)) e0
  have k1 : F1 b * (q ^ 2 / 2 / (1 - q / 2) + (exp p - 1 - p)) = F1 b * exp (-p) * (exp p * (q ^ 2 / 2 / (1 - q / 2) + (exp p - 1 - p))) := by
    linear_combination -(F1 b * (q ^ 2 / 2 / (1 - q / 2) + (exp p - 1 - p))) * eE
  rw [k1] at l3
  have k2 := mul_le_mul s1 num (mul_nonneg (exp_pos p).le R0) pc.le
  linarith

omit h hb in
lemma halley_log_number {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1 / 4) {p : ℝ} (hp0 : 0 ≤ p) (hp : p ≤ 1.364 * q) :
    exp p * (0.364 * q + (exp p - 1 - p)) ≤ 0.94 * q * (1 - p / 6) := by
  have p2 : p ≤ 0.341 := by linarith
  obtain ⟨e1, e2⟩ := exp_short hp0 (by linarith)
  have small : 1 / 2 + p / 6 + p ^ 2 / 24 + p ^ 3 / 100 ≤ 0.5622 := by
    have a : p ^ 2 ≤ 0.341 ^ 2 := pow_le_pow_left₀ hp0 p2 2
    have a' : p ^ 3 ≤ 0.341 ^ 3 := pow_le_pow_left₀ hp0 p2 3
    norm_num at a a'; linarith
  have pp : p ^ 2 ≤ 0.46513 * q := by nlinarith
  have e3 : exp p - 1 - p ≤ 0.2616 * q := by
    refine e2.trans ?_
    have := mul_le_mul pp small (by positivity) (by positivity)
    linarith
  have := mul_le_mul e1 (add_le_add (le_refl (0.364 * q)) e3) (by linarith [add_one_le_exp p]) (by norm_num)
  nlinarith

/-- What Halley's step for `log (1 + b F)` in the log of `b` leaves of `q`, by how far it goes. -/
lemma halley_log_any (b0 : 0 < b) (h3 : |F2 b| ≤ (k b - 3 / b) * F1 b) (h6 : 6 ≤ b * k b) (hq : lookSize F F1 k b ≤ 1 / 4) (hx : |b * F b| ≤ 1 / 2) :
    b * exp (LateHalley.halleyLog (b * F b) (b ^ 2 * F1 b) (b ^ 3 * F2 b)) ∈ I ∧
      ∃ p, 0 ≤ p ∧ p ≤ 1.364 * lookSize F F1 k b ∧ lookSize F F1 k (b * exp (LateHalley.halleyLog (b * F b) (b ^ 2 * F1 b) (b ^ 3 * F2 b))) * (1 - p / 6) ≤
        exp p * (0.364 * lookSize F F1 k b + (exp p - 1 - p)) := by
  have p0 := h.pos b hb
  have hk := h.kpos b hb
  set q := lookSize F F1 k b with hqd
  have hq0 : 0 ≤ q := div_nonneg (mul_nonneg hk.le (abs_nonneg _)) p0.le
  have eF : k b * |F b| = q * F1 b := by rw [hqd]; unfold lookSize; field_simp
  have y0 : 0 < b ^ 2 * F1 b := by positivity
  have ax : |b * F b| = b * |F b| := by rw [abs_mul, abs_of_pos b0]
  have close := LateHalley.halley_log_close h6 hx y0 (z := b ^ 3 * F2 b) (by
    have : b * k b * |b * F b| = q * (b ^ 2 * F1 b) := by rw [ax]; linear_combination b ^ 2 * eF
    rw [this]; nlinarith) (by
    rw [abs_mul, abs_of_pos (pow_pos b0 3)]
    have := mul_le_mul_of_nonneg_left h3 (pow_pos b0 3).le
    refine this.trans (le_of_eq ?_)
    field_simp)
  set E := exp (LateHalley.halleyLog (b * F b) (b ^ 2 * F1 b) (b ^ 3 * F2 b))
  set c := b * E with hc
  have r1 : |F b + F1 b * (c - b)| ≤ 0.364 * |F b| := by
    have e : b * F b + b ^ 2 * F1 b * (E - 1) = b * (F b + F1 b * (c - b)) := by rw [hc]; ring
    rw [e, abs_mul, abs_of_pos b0, ax] at close
    exact le_of_mul_le_mul_left (by linarith) b0
  have r2 : F1 b * |c - b| ≤ 1.364 * |F b| := by
    have := abs_sub_le_iff.mp (show |F b + F1 b * (c - b) - F b| ≤ |F b + F1 b * (c - b)| + |F b| from abs_sub _ _)
    have e : |F1 b * (c - b)| ≤ |F b + F1 b * (c - b)| + |F b| := by rw [abs_le]; constructor <;> linarith [this.1, this.2]
    rw [abs_mul, abs_of_pos p0] at e; linarith
  have hp : k b * |c - b| ≤ 1.364 * q := by
    have := mul_le_mul_of_nonneg_left r2 hk.le
    have e : k b * (1.364 * |F b|) = 1.364 * q * F1 b := by linear_combination 1.364 * eF
    rw [e] at this
    exact le_of_mul_le_mul_left (by linarith) p0
  have hp0 : 0 ≤ k b * |c - b| := mul_nonneg hk.le (abs_nonneg _)
  have hcn : |c - b| ≤ log 2 / k b := by rw [le_div_iff₀ hk]; linarith [log_two_gt_d9]
  obtain ⟨hcI, st⟩ := any_step h hb hcn
  refine ⟨hcI, k b * |c - b|, hp0, hp, st.trans (mul_le_mul_of_nonneg_left (add_le_add ?_ le_rfl) (exp_pos _).le)⟩
  rw [div_le_iff₀ p0]
  have := mul_le_mul_of_nonneg_left r1 hk.le
  linarith [eF]

/-- **Halley's step with units watched from the start**: for `log (1 + b F)` in the log of `b`, as `_factor` of `fitters/direct_shape.py` takes it. From `q ≤ 1/4` and `|b F| ≤ 1/2` the next `q` is at most `0.94 q`. -/
theorem halley_log_step (b0 : 0 < b) (h3 : |F2 b| ≤ (k b - 3 / b) * F1 b) (h6 : 6 ≤ b * k b) (hq : lookSize F F1 k b ≤ 1 / 4) (hx : |b * F b| ≤ 1 / 2) :
    b * exp (LateHalley.halleyLog (b * F b) (b ^ 2 * F1 b) (b ^ 3 * F2 b)) ∈ I ∧
      lookSize F F1 k (b * exp (LateHalley.halleyLog (b * F b) (b ^ 2 * F1 b) (b ^ 3 * F2 b))) ≤ 0.94 * lookSize F F1 k b := by
  obtain ⟨hc, p, p0, hp, st⟩ := halley_log_any h hb b0 h3 h6 hq hx
  have hq0 : 0 ≤ lookSize F F1 k b := div_nonneg (mul_nonneg (h.kpos b hb).le (abs_nonneg _)) (h.pos b hb).le
  exact ⟨hc, le_of_mul_le_mul_right (st.trans (halley_log_number hq0 hq p0 hp)) (by linarith)⟩

omit h hb in
lemma halley_log_number_near {q : ℝ} (h0 : 0 ≤ q) (h1 : q ≤ 1 / 8) {p : ℝ} (hp0 : 0 ≤ p) (hp : p ≤ 1.364 * q) :
    exp p * (0.364 * q + (exp p - 1 - p)) ≤ 0.6 * q * (1 - p / 6) := by
  have p2 : p ≤ 0.1705 := by linarith
  have e1 : exp p ≤ 1.1859 := (exp_le_exp.mpr p2).trans (by dyadic_interval [prec := 60])
  have e2 := (exp_short hp0 (by linarith)).2
  have small : 1 / 2 + p / 6 + p ^ 2 / 24 + p ^ 3 / 100 ≤ 0.52976 := by
    have a : p ^ 2 ≤ 0.1705 ^ 2 := pow_le_pow_left₀ hp0 p2 2
    have a' : p ^ 3 ≤ 0.1705 ^ 3 := pow_le_pow_left₀ hp0 p2 3
    norm_num at a a'; linarith
  have pp : p ^ 2 ≤ 0.232563 * q := by nlinarith
  have e3 : exp p - 1 - p ≤ 0.1233 * q := by
    refine e2.trans ?_
    have := mul_le_mul pp small (by positivity) (by positivity)
    linarith
  have := mul_le_mul e1 (add_le_add (le_refl (0.364 * q)) e3) (by linarith [add_one_le_exp p]) (by norm_num)
  nlinarith

/-- Nearer, from `q ≤ 1/8`, the same step leaves at most `0.6 q`. -/
theorem halley_log_step_near (b0 : 0 < b) (h3 : |F2 b| ≤ (k b - 3 / b) * F1 b) (h6 : 6 ≤ b * k b) (hq : lookSize F F1 k b ≤ 1 / 8) (hx : |b * F b| ≤ 1 / 2) :
    lookSize F F1 k (b * exp (LateHalley.halleyLog (b * F b) (b ^ 2 * F1 b) (b ^ 3 * F2 b))) ≤ 0.6 * lookSize F F1 k b := by
  obtain ⟨-, p, p0, hp, st⟩ := halley_log_any h hb b0 h3 h6 (by linarith) hx
  have hq0 : 0 ≤ lookSize F F1 k b := div_nonneg (mul_nonneg (h.kpos b hb).le (abs_nonneg _)) (h.pos b hb).le
  exact le_of_mul_le_mul_right (st.trans (halley_log_number_near hq0 hq p0 hp)) (by linarith)

omit h hb in
/-- One of the last steps: `q` falls to 0.94 of itself at least, from `q ≤ 1/8` on to 0.6 of itself, and all stays in `I`. -/
def Good (F F1 k : ℝ → ℝ) (I : Set ℝ) (T : ℕ → ℝ) (i : ℕ) : Prop :=
  T i ∈ I → lookSize F F1 k (T i) ≤ 1 / 4 → T (i + 1) ∈ I ∧ lookSize F F1 k (T (i + 1)) ≤ 0.94 * lookSize F F1 k (T i) ∧
    (lookSize F F1 k (T i) ≤ 1 / 8 → lookSize F F1 k (T (i + 1)) ≤ 0.6 * lookSize F F1 k (T i))

omit hb in
/-- Newton's step is one of them. -/
theorem newton_last_step (hb : b ∈ I) (hq : lookSize F F1 k b ≤ 1 / 4) :
    b - F b / F1 b ∈ I ∧ lookSize F F1 k (b - F b / F1 b) ≤ 0.94 * lookSize F F1 k b ∧
      (lookSize F F1 k b ≤ 1 / 8 → lookSize F F1 k (b - F b / F1 b) ≤ 0.6 * lookSize F F1 k b) := by
  obtain ⟨h1, h2⟩ := h.step hb hq
  have : 0 ≤ lookSize F F1 k b := div_nonneg (mul_nonneg (h.kpos b hb).le (abs_nonneg _)) (h.pos b hb).le
  exact ⟨h1, h2.trans (by nlinarith), fun _ => h2.trans (by nlinarith)⟩

omit hb in
/-- **The last steps**, of any of these kinds and in any order: `q ≤ 0.94 ^ n / 4` after `n` of them, each place says how far the root is, and they go to it. -/
theorem last_steps {T : ℕ → ℝ} (h0 : T 0 ∈ I) (hq : lookSize F F1 k (T 0) ≤ 1 / 4) (hT : ∀ i, Good F F1 k I T i) (hk0 : ∃ K, 0 < K ∧ ∀ x ∈ I, K ≤ k x)
    (hroot : ∀ r ∈ I, ∀ r' ∈ I, F r = 0 → F r' = 0 → r = r') :
    ∃ r ∈ I, F r = 0 ∧ (∀ n, T n ∈ I ∧ lookSize F F1 k (T n) ≤ 0.94 ^ n / 4 ∧
      |r - T n| ≤ -log (1 - lookSize F F1 k (T n)) / k (T n)) ∧ Tendsto T atTop (𝓝 r) := by
  have all : ∀ n, T n ∈ I ∧ lookSize F F1 k (T n) ≤ 0.94 ^ n / 4 := fun n => by
    induction n with
    | zero => exact ⟨h0, by simpa using hq⟩
    | succ n ih =>
      have p1 : (0.94 : ℝ) ^ n ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
      obtain ⟨k1, k2, -⟩ := hT n ih.1 (ih.2.trans (by linarith))
      refine ⟨k1, k2.trans ?_⟩
      rw [pow_succ]; linarith [ih.2]
  have small : ∀ n, lookSize F F1 k (T n) ≤ 1 / 2 := fun n => by
    have p1 : (0.94 : ℝ) ^ n ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    linarith [(all n).2]
  obtain ⟨r, hrI, hr0, -⟩ := h.look h0 (small 0)
  have far : ∀ n, |r - T n| ≤ -log (1 - lookSize F F1 k (T n)) / k (T n) := fun n => by
    obtain ⟨r', hr', hr0', hd⟩ := h.look (all n).1 (small n)
    rwa [hroot r hrI r' hr' hr0 hr0']
  refine ⟨r, hrI, hr0, fun n => ⟨(all n).1, (all n).2, far n⟩, ?_⟩
  obtain ⟨K, hK, hKk⟩ := hk0
  rw [tendsto_iff_dist_tendsto_zero]
  refine squeeze_zero (fun _ => dist_nonneg) (fun n => ?_) (show Tendsto (fun n : ℕ => 1.39 * ((0.94 : ℝ) ^ n / 4) / K) atTop (𝓝 0) by
    have := (((tendsto_pow_atTop_nhds_zero_of_lt_one (show (0:ℝ) ≤ 0.94 by norm_num) (by norm_num)).div_const 4).const_mul 1.39).div_const K
    simpa using this)
  have n0 : 0 ≤ lookSize F F1 k (T n) := div_nonneg (mul_nonneg (h.kpos _ (all n).1).le (abs_nonneg _)) (h.pos _ (all n).1).le
  rw [Real.dist_eq, abs_sub_comm]
  refine (far n).trans (div_le_div₀ (by positivity) ((neg_log_bound n0 (small n)).trans ?_) hK (hKk _ (all n).1))
  exact mul_le_mul_of_nonneg_left (all n).2 (by norm_num)

omit hb in
/-- After 12 of them `q ≤ 1/8`, and from there each leaves at most 0.6 of it: `q ≤ 0.6 ^ n / 8` after `12 + n`. -/
theorem last_steps_fast {T : ℕ → ℝ} (h0 : T 0 ∈ I) (hq : lookSize F F1 k (T 0) ≤ 1 / 4) (hT : ∀ i, Good F F1 k I T i) (hk0 : ∃ K, 0 < K ∧ ∀ x ∈ I, K ≤ k x)
    (hroot : ∀ r ∈ I, ∀ r' ∈ I, F r = 0 → F r' = 0 → r = r') (n : ℕ) : lookSize F F1 k (T (12 + n)) ≤ 0.6 ^ n / 8 := by
  obtain ⟨_, -, -, all, -⟩ := last_steps h h0 hq hT hk0 hroot
  induction n with
  | zero => exact (all 12).2.1.trans (by norm_num)
  | succ n ih =>
    have p1 : (0.6 : ℝ) ^ n ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    have := (hT (12 + n) (all _).1 (by linarith)).2.2 (by linarith)
    rw [← add_assoc, pow_succ]; linarith

end Surpyval.LateLast

#print axioms Surpyval.LateLast.any_step
#print axioms Surpyval.LateLast.halley_step
#print axioms Surpyval.LateLast.halley_log_step
#print axioms Surpyval.LateLast.halley_log_step_near
#print axioms Surpyval.LateLast.last_steps
#print axioms Surpyval.LateLast.last_steps_fast
