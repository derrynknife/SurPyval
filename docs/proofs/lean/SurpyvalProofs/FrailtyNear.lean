import SurpyvalProofs.FrailtyLevels

/-!
# Shared frailty: a ceiling from one point near the best

Lemma 3 of `docs/proofs/frailty.rst`, and the number `R` that the page gives for the gamma.
-/

open Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyLevels

namespace Surpyval.FrailtyNear

/-- A function that starts at 0 and has a slope of at least 0 stays at least 0. -/
lemma nonneg_of_deriv {f f' : ℝ → ℝ} {T : ℝ} (h0 : 0 ≤ f 0) (hd : ∀ t ∈ Icc 0 T, HasDerivWithinAt f (f' t) (Icc 0 T) t)
    (hp : ∀ t ∈ Icc 0 T, 0 ≤ f' t) {t : ℝ} (ht : t ∈ Icc 0 T) : 0 ≤ f t := by
  have hm : MonotoneOn f (Icc 0 T) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 T) (fun x hx => (hd x hx).continuousWithinAt)
      (fun x hx => (hd x (interior_subset hx)).mono interior_subset) fun x hx => hp x (interior_subset hx)
  exact h0.trans (hm ⟨le_rfl, ht.1.trans ht.2⟩ ht ht.1)

/-- **Lemma 3** of `frailty.rst`, along one direction, with its two claims. `g` is `f` along the
direction, `g'` and `g''` its slopes; `lam` bounds the slope at 0, and minus the second is at least
`exp (-R t)`. -/
theorem near_line {g g' g'' : ℝ → ℝ} {T R lam : ℝ} (hR : 0 < R)
    (d1 : ∀ t ∈ Icc 0 T, HasDerivWithinAt g (g' t) (Icc 0 T) t)
    (d2 : ∀ t ∈ Icc 0 T, HasDerivWithinAt g' (g'' t) (Icc 0 T) t) (h0 : g' 0 ≤ lam)
    (hf : ∀ t ∈ Icc 0 T, exp (-(R * t)) ≤ -g'' t) {t : ℝ} (ht : t ∈ Icc 0 T) :
    g t ≤ g 0 + lam * t - (exp (-(R * t)) + R * t - 1) / R ^ 2 ∧
      (lam * R < 1 → g t ≤ g 0 + (lam * R + (1 - lam * R) * log (1 - lam * R)) / R ^ 2) := by
  have hT : 0 ≤ T := ht.1.trans ht.2
  have de (s : ℝ) : HasDerivAt (fun s => exp (-(R * s))) (-(R * exp (-(R * s)))) s := by
    refine ((hasDerivAt_id' s).const_mul R).fun_neg.exp.congr_deriv ?_
    ring
  -- once
  have a1 : ∀ s ∈ Icc 0 T, 0 ≤ lam - (1 - exp (-(R * s))) / R - g' s := by
    intro s hs
    refine nonneg_of_deriv (f := fun s => lam - (1 - exp (-(R * s))) / R - g' s)
      (f' := fun s => -exp (-(R * s)) - g'' s) (by simpa using h0) (fun x hx => ?_) (fun x hx => ?_) hs
    · refine ((((de x).const_sub 1).div_const R).const_sub lam).hasDerivWithinAt.sub (d2 x hx) |>.congr_deriv ?_
      field_simp
    · linarith [hf x hx]
  -- twice
  have a2 : 0 ≤ lam * t - (exp (-(R * t)) + R * t - 1) / R ^ 2 - (g t - g 0) := by
    refine nonneg_of_deriv (f := fun s => lam * s - (exp (-(R * s)) + R * s - 1) / R ^ 2 - (g s - g 0))
      (f' := fun s => lam - (1 - exp (-(R * s))) / R - g' s) (by simp) (fun x hx => ?_) a1 ht
    refine (((hasDerivAt_id' x).const_mul lam).sub (((de x).add ((hasDerivAt_id' x).const_mul R)).sub_const 1
      |>.div_const (R ^ 2))).hasDerivWithinAt.sub ((d1 x hx).sub_const (g 0)) |>.congr_deriv ?_
    field_simp; ring
  refine ⟨by linarith, fun hy => ?_⟩
  -- the highest value of the bound, by `log x ≤ x - 1` at `x = exp (-R t) / (1 - y)`
  set y := lam * R with hydef
  have h1 : 0 < 1 - y := by linarith
  have l := log_le_sub_one_of_pos (div_pos (exp_pos (-(R * t))) h1)
  rw [log_div (exp_pos _).ne' h1.ne', log_exp, div_sub_one h1.ne', le_div_iff₀ h1] at l
  have e : lam * t = y * (R * t) / R ^ 2 := by rw [hydef]; field_simp
  have : y * (R * t) - (exp (-(R * t)) + R * t - 1) ≤ y + (1 - y) * log (1 - y) := by nlinarith
  have := div_le_div_of_nonneg_right this (sq_nonneg R)
  rw [sub_div] at this
  linarith

/-- The remark in brackets of Lemma 3: a function that is 1 at 0 and falls at a rate of at most `R`
times itself is at least `exp (-R t)`. -/
theorem near_falloff {h h' : ℝ → ℝ} {T R : ℝ} (d1 : ∀ t ∈ Icc 0 T, HasDerivWithinAt h (h' t) (Icc 0 T) t)
    (hr : ∀ t ∈ Icc 0 T, -(R * h t) ≤ h' t) {t : ℝ} (ht : t ∈ Icc 0 T) : h 0 * exp (-(R * t)) ≤ h t := by
  have de (s : ℝ) : HasDerivAt (fun s => exp (R * s)) (R * exp (R * s)) s := by
    refine ((hasDerivAt_id' s).const_mul R).exp.congr_deriv ?_
    ring
  have := nonneg_of_deriv (f := fun s => h s * exp (R * s) - h 0)
    (f' := fun s => (h' s + R * h s) * exp (R * s)) (by simp) (fun x hx => ?_) (fun x hx => ?_) ht
  · have e : exp (-(R * t)) * exp (R * t) = 1 := by rw [← exp_add]; simp
    have h2 : h 0 * exp (-(R * t)) ≤ h t * exp (R * t) * exp (-(R * t)) :=
      mul_le_mul_of_nonneg_right (by linarith) (exp_pos _).le
    calc _ ≤ _ := h2
      _ = h t * (exp (-(R * t)) * exp (R * t)) := by ring
      _ = h t := by rw [e, mul_one]
  · refine (((d1 x hx).mul (de x).hasDerivWithinAt).sub_const (h 0)).congr_deriv ?_
    ring
  · have := hr x hx
    exact mul_nonneg (by linarith) (exp_pos _).le

/-- **Lemma 3** of `frailty.rst`. `f` is a function on a set `S` with `φ₀` in it, `len` the length of
the page: in every direction `v` of length 1 the function `t ↦ f (φ₀ + t v)` has the slopes `s v` and
`s' v`, up to the edge of `S`. -/
theorem frailty_near {E : Type*} [AddCommGroup E] [Module ℝ E] {f : E → ℝ} {S : Set E}
    {φ₀ : E} (h₀ : φ₀ ∈ S) {len : E → ℝ} (hl : ∀ v ≠ 0, 0 < len v)
    (hh : ∀ (c : ℝ) v, 0 ≤ c → len (c • v) = c * len v) {s s' : E → ℝ → ℝ} {R lam : ℝ} (hR : 0 < R)
    (d1 : ∀ v, len v = 1 → ∀ T, φ₀ + T • v ∈ S → ∀ t ∈ Icc 0 T,
      HasDerivWithinAt (fun t => f (φ₀ + t • v)) (s v t) (Icc 0 T) t)
    (d2 : ∀ v, len v = 1 → ∀ T, φ₀ + T • v ∈ S → ∀ t ∈ Icc 0 T, HasDerivWithinAt (s v) (s' v t) (Icc 0 T) t)
    (hs : ∀ v, len v = 1 → s v 0 ≤ lam)
    (hf : ∀ v, len v = 1 → ∀ T, φ₀ + T • v ∈ S → ∀ t ∈ Icc 0 T, exp (-(R * t)) ≤ -s' v t) {φ : E}
    (hφ : φ ∈ S) :
    f φ ≤ f φ₀ + lam * len (φ - φ₀) - (exp (-(R * len (φ - φ₀))) + R * len (φ - φ₀) - 1) / R ^ 2 ∧
      (lam * R < 1 → f φ ≤ f φ₀ + (lam * R + (1 - lam * R) * log (1 - lam * R)) / R ^ 2) := by
  by_cases hne : φ = φ₀
  · subst hne
    have h0 : len (φ - φ) = 0 := by simpa using hh 0 (0 : E) le_rfl
    rw [h0]
    refine ⟨by simp, fun hy => ?_⟩
    have h1 : 0 < 1 - lam * R := by linarith
    have l := one_sub_inv_le_log_of_pos h1
    have : 0 ≤ lam * R + (1 - lam * R) * log (1 - lam * R) := by
      have := mul_le_mul_of_nonneg_left l h1.le
      rw [mul_sub, mul_inv_cancel₀ h1.ne'] at this
      linarith
    have : 0 ≤ (lam * R + (1 - lam * R) * log (1 - lam * R)) / R ^ 2 := by positivity
    linarith
  · have hv := hl (φ - φ₀) (sub_ne_zero.mpr hne)
    set t := len (φ - φ₀)
    have l1 : len (t⁻¹ • (φ - φ₀)) = 1 := by rw [hh _ _ (inv_nonneg.mpr hv.le)]; exact inv_mul_cancel₀ hv.ne'
    have e : φ₀ + t • t⁻¹ • (φ - φ₀) = φ := by rw [smul_smul, mul_inv_cancel₀ hv.ne', one_smul]; abel
    have hT : φ₀ + t • t⁻¹ • (φ - φ₀) ∈ S := by rw [e]; exact hφ
    have := near_line hR (d1 _ l1 t hT) (d2 _ l1 t hT) (hs _ l1) (hf _ l1 t hT) (t := t) ⟨hv.le, le_rfl⟩
    simpa only [e, zero_smul, add_zero] using this

/-! ## The number `R` for the gamma -/

section share
variable {β : Type*} (s : Finset β) (p a : β → ℝ)

/-- The sum of `p a^k exp (a t)`. -/
noncomputable def pow_sum (k : ℕ) (t : ℝ) : ℝ := ∑ i ∈ s, p i * a i ^ k * exp (a i * t)

lemma pow_sum_deriv (k : ℕ) (t : ℝ) : HasDerivAt (pow_sum s p a k) (pow_sum s p a (k + 1) t) t := by
  refine HasDerivAt.fun_sum (u := s) fun i _ => ?_
  refine (((hasDerivAt_id' t).const_mul (a i)).exp.const_mul (p i * a i ^ k)).congr_deriv ?_
  ring

/-- The second slope of `log (∑ p exp (a t))`: a variance. -/
noncomputable def spread (t : ℝ) : ℝ :=
  pow_sum s p a 2 t / pow_sum s p a 0 t - (pow_sum s p a 1 t / pow_sum s p a 0 t) ^ 2

variable {s p a}

lemma pow_sum_pos (hp : ∀ i ∈ s, 0 < p i) (hs : s.Nonempty) (t : ℝ) : 0 < pow_sum s p a 0 t :=
  Finset.sum_pos (fun i hi => by have := hp i hi; positivity) hs

lemma log_sum_deriv (hp : ∀ i ∈ s, 0 < p i) (hs : s.Nonempty) (t : ℝ) :
    HasDerivAt (fun t => log (pow_sum s p a 0 t)) (pow_sum s p a 1 t / pow_sum s p a 0 t) t ∧
      HasDerivAt (fun t => pow_sum s p a 1 t / pow_sum s p a 0 t) (spread s p a t) t := by
  have h := pow_sum_pos (a := a) hp hs t
  refine ⟨(pow_sum_deriv s p a 0 t).log h.ne', ?_⟩
  refine ((pow_sum_deriv s p a 1 t).div (pow_sum_deriv s p a 0 t) h.ne').congr_deriv ?_
  unfold spread; field_simp

/-- The variance falls off no faster than `exp (-R t)`, `R` twice the largest size of the values: the
third central moment is at most the range of the values times the variance. -/
lemma spread_falloff (hp : ∀ i ∈ s, 0 < p i) (hs : s.Nonempty) {ρ : ℝ} (hρ : ∀ i ∈ s, |a i| ≤ ρ) {t : ℝ}
    (ht : 0 ≤ t) : spread s p a 0 * exp (-(2 * ρ * t)) ≤ spread s p a t := by
  have central (t : ℝ) : ∃ w : β → ℝ, (∀ i ∈ s, 0 ≤ w i) ∧ (∑ i ∈ s, w i = 1) ∧
      ∀ k, pow_sum s p a k t / pow_sum s p a 0 t = ∑ i ∈ s, w i * a i ^ k := by
    have h := pow_sum_pos (a := a) hp hs t
    refine ⟨fun i => p i * exp (a i * t) / pow_sum s p a 0 t, fun i hi => by have := hp i hi; positivity, ?_, fun k => ?_⟩
    · rw [← Finset.sum_div, div_eq_one_iff_eq h.ne']; simp [pow_sum]
    · rw [pow_sum, Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
  have third (t : ℝ) : HasDerivAt (spread s p a) (pow_sum s p a 3 t / pow_sum s p a 0 t -
      3 * (pow_sum s p a 2 t / pow_sum s p a 0 t) * (pow_sum s p a 1 t / pow_sum s p a 0 t) +
      2 * (pow_sum s p a 1 t / pow_sum s p a 0 t) ^ 3) t := by
    have h := pow_sum_pos (a := a) hp hs t
    have h1 := ((pow_sum_deriv s p a 2 t).div (pow_sum_deriv s p a 0 t) h.ne')
    have h2 := (log_sum_deriv (a := a) hp hs t).2.fun_pow 2
    refine (h1.sub h2).congr_deriv ?_
    unfold spread; simp only [Nat.add_one_sub_one, pow_one]; field_simp; push_cast; ring
  refine (near_falloff (T := t) (R := 2 * ρ) (fun x _ => (third x).hasDerivWithinAt) (fun x _ => ?_)
    ⟨ht, le_rfl⟩).trans_eq rfl
  obtain ⟨w, hw, hw1, hk⟩ := central x
  unfold spread
  rw [hk, hk, hk]
  set μ := ∑ i ∈ s, w i * a i ^ 1 with hμ
  have hμρ : |μ| ≤ ρ := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc _ ≤ ∑ i ∈ s, w i * ρ := Finset.sum_le_sum fun i hi => by
          rw [abs_mul, abs_of_nonneg (hw i hi), pow_one]
          exact mul_le_mul_of_nonneg_left (hρ i hi) (hw i hi)
      _ = ρ := by rw [← Finset.sum_mul, hw1, one_mul]
  have e2 : ∑ i ∈ s, w i * (a i - μ) ^ 2 = ∑ i ∈ s, w i * a i ^ 2 - μ ^ 2 := by
    have : ∀ i ∈ s, w i * (a i - μ) ^ 2 = w i * a i ^ 2 - 2 * μ * (w i * a i ^ 1) + μ ^ 2 * w i := fun i _ => by ring
    rw [Finset.sum_congr rfl this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.mul_sum, hw1, ← hμ]; ring
  have e3 : ∑ i ∈ s, w i * (a i - μ) ^ 3 =
      ∑ i ∈ s, w i * a i ^ 3 - 3 * (∑ i ∈ s, w i * a i ^ 2) * μ + 2 * μ ^ 3 := by
    have : ∀ i ∈ s, w i * (a i - μ) ^ 3 =
        w i * a i ^ 3 - 3 * μ * (w i * a i ^ 2) + 3 * μ ^ 2 * (w i * a i ^ 1) - μ ^ 3 * w i := fun i _ => by ring
    rw [Finset.sum_congr rfl this, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, hw1, ← hμ]; ring
  rw [← e2, ← e3, ← sub_nonneg, sub_neg_eq_add, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_nonneg fun i hi => ?_
  have h1 := abs_le.mp (hρ i hi)
  have h2 := abs_le.mp hμρ
  have : w i * (a i - μ) ^ 3 + 2 * ρ * (w i * (a i - μ) ^ 2) = w i * ((a i - μ) ^ 2 * (a i - μ + 2 * ρ)) := by ring
  rw [this]
  exact mul_nonneg (hw i hi) (mul_nonneg (sq_nonneg _) (by linarith [h1.1, h2.2]))

end share

/-- Minus the second slope of the log of a shape falls off no faster than that of its size. -/
lemma shape_falloff {b v t : ℝ} (hb : 0 < b) (ht : 0 ≤ t) (hbt : 0 < b + t * v) :
    (v / b) ^ 2 * exp (-(2 * (|v| / b) * t)) ≤ (v / (b + t * v)) ^ 2 := by
  have h1 : 0 < 1 + t * |v| / b := by positivity
  have h2 : b + t * v ≤ b * (1 + t * |v| / b) := by
    have := mul_le_mul_of_nonneg_left (le_abs_self v) ht
    field_simp; linarith
  have h3 : exp (-(2 * (|v| / b) * t)) ≤ (1 / (1 + t * |v| / b)) ^ 2 := by
    have := add_one_le_exp (t * |v| / b)
    rw [show -(2 * (|v| / b) * t) = -(t * |v| / b) + -(t * |v| / b) by ring, exp_add, ← sq]
    refine pow_le_pow_left₀ (exp_pos _).le ?_ 2
    rw [exp_neg, ← one_div]
    exact one_div_le_one_div_of_le h1 (by linarith)
  calc _ ≤ (v / b) ^ 2 * (1 / (1 + t * |v| / b)) ^ 2 := by gcongr
    _ = v ^ 2 / (b * (1 + t * |v| / b)) ^ 2 := by field_simp
    _ ≤ v ^ 2 / (b + t * v) ^ 2 := by gcongr
    _ = _ := by rw [div_pow]

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- Minus the second slope of the braces of the gamma's `P(ν)` along `v`, at `t`. -/
noncomputable def bendAlong (φ₀ v : κ → ℝ) (ν t : ℝ) : ℝ :=
  ∑ f, (d.shape f).elim 0 (fun k => (v k / (φ₀ k + t * v k)) ^ 2) +
    ∑ g, (d.count g + ν) * spread (Finset.insertNone (Finset.univ.filter fun m => d.group m = g))
      (fun m => m.elim 1 (d.atom φ₀)) (fun m => m.elim 0 fun m => d.y m ⬝ᵥ v) t

/-- **The number `R`** of the page for the braces of the gamma's `P(ν)`: with
`R = 2 max (max |v · y_m|, |v_b| / b)` minus the second slope along `v` is at every `t ≥ 0`, up to the
edge of the range, at least `exp (-R t)` times what it is at 0. The first two claims say that
`bendAlong` is that slope. -/
theorem gamma_falloff {φ₀ v : κ → ℝ} (h₀ : φ₀ ∈ d.range) {ν : ℝ} (hν : 0 ≤ ν) {ρ : ℝ}
    (hm : ∀ m, |d.y m ⬝ᵥ v| ≤ ρ) (hk : ∀ k, d.IsShape k → |v k| / φ₀ k ≤ ρ) :
    ∃ s : ℝ → ℝ, ∀ t, 0 ≤ t → φ₀ + t • v ∈ d.range →
      HasDerivAt (fun t => gammaP d (φ₀ + t • v) ν) (s t) t ∧ HasDerivAt s (-bendAlong d φ₀ v ν t) t ∧
        bendAlong d φ₀ v ν 0 * exp (-(2 * ρ * t)) ≤ bendAlong d φ₀ v ν t := by
  classical
  set S : γ → Finset (Option ι) := fun g => Finset.insertNone (Finset.univ.filter fun m => d.group m = g)
  set p : Option ι → ℝ := fun m => m.elim 1 (d.atom φ₀)
  set a : Option ι → ℝ := fun m => m.elim 0 fun m => d.y m ⬝ᵥ v
  have hp (g) : ∀ i ∈ S g, 0 < p i := fun i _ => by
    cases i with
    | none => exact one_pos
    | some m => exact atom_pos d φ₀ m
  have hS (g) : (S g).Nonempty := ⟨none, Finset.none_mem_insertNone⟩
  have ha (g) : ∀ i ∈ S g, |a i| ≤ 0 ⊔ ρ := fun i _ => by
    cases i with
    | none => simp [a]
    | some m => exact (hm m).trans le_sup_right
  have hz (g) (t : ℝ) : 1 + d.hazard (φ₀ + t • v) g = pow_sum (S g) p a 0 t := by
    unfold pow_sum Data.hazard
    rw [Finset.sum_insertNone]
    simp only [p, a, Option.elim_none, Option.elim_some, pow_zero, mul_one, zero_mul, exp_zero]
    congr 1
    refine Finset.sum_congr rfl fun m _ => ?_
    unfold Data.atom
    rw [← exp_add, dotProduct_add, dotProduct_smul, smul_eq_mul]; ring_nf
  refine ⟨fun t => ∑ f, (d.y (d.at f) ⬝ᵥ v + (d.shape f).elim 0 fun k => v k / (φ₀ k + t * v k)) -
    ∑ g, (d.count g + ν) * (pow_sum (S g) p a 1 t / pow_sum (S g) p a 0 t), fun t ht hφ => ?_⟩
  have sh (k) (hk : d.IsShape k) : 0 < φ₀ k + t * v k := by simpa using hφ k hk
  refine ⟨?_, ?_, ?_⟩
  · have e : (fun t => gammaP d (φ₀ + t • v) ν) = fun t =>
        ∑ f, (d.y (d.at f) ⬝ᵥ φ₀ + t * d.y (d.at f) ⬝ᵥ v + (d.shape f).elim 0 fun k => log (φ₀ k + t * v k)) -
          ∑ g, (d.count g + ν) * log (pow_sum (S g) p a 0 t) := by
      ext t
      unfold gammaP Data.failures Data.logShape
      simp only [hz, dotProduct_add, dotProduct_smul, smul_eq_mul, Pi.add_apply, Pi.smul_apply]
    rw [e]
    refine HasDerivAt.sub (HasDerivAt.fun_sum fun f _ => HasDerivAt.add ?_ ?_)
      (HasDerivAt.fun_sum fun g _ => (log_sum_deriv (hp g) (hS g) t).1.const_mul _)
    · exact (((hasDerivAt_id' t).mul_const _).const_add _).congr_deriv (one_mul _)
    · cases h : d.shape f with
      | none => exact hasDerivAt_const _ _
      | some k =>
        have := (((hasDerivAt_id' t).mul_const (v k)).const_add (φ₀ k)).log (sh k ⟨f, h⟩).ne'
        simpa using this
  · refine (HasDerivAt.sub (HasDerivAt.fun_sum (A' := fun f => (d.shape f).elim 0
        fun k => -(v k / (φ₀ k + t * v k)) ^ 2) fun f _ => ?_)
      (HasDerivAt.fun_sum fun g _ => (log_sum_deriv (hp g) (hS g) t).2.const_mul _)).congr_deriv ?_
    · refine HasDerivAt.const_add _ ?_
      cases h : d.shape f with
      | none => exact hasDerivAt_const _ _
      | some k =>
        have h1 := sh k ⟨f, h⟩
        have := (((hasDerivAt_id' t).mul_const (v k)).const_add (φ₀ k)).fun_inv h1.ne' |>.const_mul (v k)
        refine this.congr_deriv ?_
        simp only [Option.elim_some]; field_simp
    · unfold bendAlong
      rw [neg_add, ← Finset.sum_neg_distrib, sub_eq_add_neg]
      congr 1
      refine Finset.sum_congr rfl fun f _ => ?_
      cases d.shape f <;> simp
  · unfold bendAlong
    rw [add_mul, Finset.sum_mul, Finset.sum_mul]
    refine add_le_add (Finset.sum_le_sum fun f _ => ?_) (Finset.sum_le_sum fun g _ => ?_)
    · cases h : d.shape f with
      | none => simp
      | some k =>
        have h1 := h₀ k ⟨f, h⟩
        simp only [Option.elim_some, zero_mul, add_zero]
        refine le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (sq_nonneg _))
          (shape_falloff h1 ht (sh k ⟨f, h⟩))
        have := hk k ⟨f, h⟩
        nlinarith
    · rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      have hρ : 0 ≤ ρ ∨ ρ < 0 := le_or_gt 0 ρ
      rcases hρ with h | h
      · have := spread_falloff (hp g) (hS g) (ha g) ht
        rwa [sup_eq_right.mpr h] at this
      · -- then there is no atom at all
        have emp : IsEmpty ι := ⟨fun m => absurd ((abs_nonneg _).trans (hm m)) (not_le.mpr h)⟩
        have e : S g = {none} := by ext i; cases i with
          | none => simp [S]
          | some m => exact emp.elim m
        have z (t : ℝ) : spread (S g) p a t = 0 := by simp [spread, pow_sum, e, a]
        rw [z, z, zero_mul]

#print axioms near_line
#print axioms frailty_near
#print axioms gamma_falloff

end Surpyval.FrailtyNear
