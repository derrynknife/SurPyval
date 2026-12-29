import SurpyvalProofs.DegradationGammaCover

/-!
# The gamma process with stress: a linear floor of the relative entropy

Theorem 5 of `degradation_joint.rst`, first part: over a simplex the relative entropy `D` of the shares lies above its
tangent plane at the centre, less a number that the length of the simplex gives.
-/

open Filter Topology Set Matrix Real

namespace Surpyval.DegradationGammaFloor

open Surpyval.DegradationWiener Surpyval.DegradationGamma Surpyval.DegradationGammaCover
open Surpyval.DegradationWienerExists Surpyval.DegradationGammaShape

variable {ι : Type*} [Fintype ι] {q : ℕ} {y t : ι → ℝ} {z : ι → Fin q → ℝ}

/-- A function with a second slope of at least `-M` on `[0, 1]` lies above its tangent at 0 less `M / 2`. -/
lemma above_tangent {f f' f'' : ℝ → ℝ} {M : ℝ} (h1 : ∀ x, HasDerivAt f (f' x) x) (h2 : ∀ x, HasDerivAt f' (f'' x) x)
    (h3 : ∀ x ∈ Icc (0 : ℝ) 1, -M ≤ f'' x) : f 0 + f' 0 - M / 2 ≤ f 1 := by
  have a1 : MonotoneOn (fun x => f' x + M * x) (Icc 0 1) := by
    have hd : ∀ x, HasDerivAt (fun x => f' x + M * x) (f'' x + M) x := fun x => by
      simpa using (h2 x).fun_add ((hasDerivAt_id' x).const_mul M)
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun x _ => (hd x).continuousAt.continuousWithinAt)
      (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(hd x).deriv]
    linarith [h3 x (interior_subset hx)]
  have a2 : MonotoneOn (fun x => f x + M * x ^ 2 / 2 - f' 0 * x) (Icc 0 1) := by
    have hd : ∀ x, HasDerivAt (fun x => f x + M * x ^ 2 / 2 - f' 0 * x) (f' x + M * x - f' 0) x := fun x => by
      have := ((h1 x).fun_add ((((hasDerivAt_id' x).fun_pow 2).const_mul M).div_const 2)).fun_sub
        ((hasDerivAt_id' x).const_mul (f' 0))
      refine this.congr_deriv ?_
      push_cast; ring
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun x _ => (hd x).continuousAt.continuousWithinAt)
      (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(hd x).deriv]
    have hx' := interior_subset hx
    have := a1 (left_mem_Icc.2 zero_le_one) hx' hx'.1
    simp only [mul_zero, add_zero] at this
    linarith
  have := a2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
  simp only [mul_zero, sub_zero, mul_one, one_pow] at this
  norm_num at this
  linarith

omit [Fintype ι] in
/-- The variance of numbers no more than `w` apart is at most `w ^ 2 / 4`. -/
lemma variance_le {F : Finset ι} (hF : F.Nonempty) {p σ : ι → ℝ} (hp : ∀ j ∈ F, 0 ≤ p j) (h1 : ∑ j ∈ F, p j = 1) {w : ℝ}
    (hw : ∀ i ∈ F, ∀ j ∈ F, σ i - σ j ≤ w) : ∑ j ∈ F, p j * (σ j - ∑ i ∈ F, p i * σ i) ^ 2 ≤ w ^ 2 / 4 := by
  set μ := ∑ i ∈ F, p i * σ i with hμ
  obtain ⟨i, hi, hmin⟩ := F.exists_min_image σ hF
  obtain ⟨k, hk, hmax⟩ := F.exists_max_image σ hF
  have h2 : 0 ≤ ∑ j ∈ F, p j * ((σ k - σ j) * (σ j - σ i)) := Finset.sum_nonneg fun j hj =>
    mul_nonneg (hp j hj) (mul_nonneg (sub_nonneg.2 (hmax j hj)) (sub_nonneg.2 (hmin j hj)))
  have e1 : ∑ j ∈ F, p j * (σ j - μ) ^ 2 = (∑ j ∈ F, p j * σ j ^ 2) - μ ^ 2 := by
    have : ∀ j ∈ F, p j * (σ j - μ) ^ 2 = p j * σ j ^ 2 - 2 * μ * (p j * σ j) + μ ^ 2 * p j := fun j _ => by ring
    rw [Finset.sum_congr rfl this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, h1,
      ← hμ]
    ring
  have e2 : ∑ j ∈ F, p j * ((σ k - σ j) * (σ j - σ i)) = (σ k + σ i) * μ - (∑ j ∈ F, p j * σ j ^ 2) - σ k * σ i := by
    have : ∀ j ∈ F, p j * ((σ k - σ j) * (σ j - σ i)) = (σ k + σ i) * (p j * σ j) - p j * σ j ^ 2 - σ k * σ i * p j :=
      fun j _ => by ring
    rw [Finset.sum_congr rfl this, Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, h1,
      ← hμ]
    ring
  rw [e1]
  rw [e2] at h2
  have h3 := hw k hk i hi
  have h4 : 0 ≤ σ k - σ i := sub_nonneg.2 (hmax i hi)
  nlinarith [sq_nonneg (σ k + σ i - 2 * μ), mul_self_le_mul_self h4 h3]

/-- The mean of `σ` under the shares. -/
noncomputable def meanAt (t : ι → ℝ) (z : ι → Fin q → ℝ) (g e : Fin q → ℝ) : ℝ := ∑ j, share t z g j * (e ⬝ᵥ z j)

section Line

variable [Nonempty ι] (ht : ∀ j, 0 < t j) (c e : Fin q → ℝ)

include ht in
/-- The slope of a share along a line, -/
lemma share_slope (j : ι) (x : ℝ) : HasDerivAt (fun x : ℝ => share t z (c + x • e) j)
    (share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e)) x := by
  have h1 : ∀ j, HasDerivAt (fun x : ℝ => onClock t z (c + x • e) j) (onClock t z (c + x • e) j * (e ⬝ᵥ z j)) x := by
    intro j
    have h : HasDerivAt (fun x : ℝ => (c + x • e) ⬝ᵥ z j) (e ⬝ᵥ z j) x := by
      have : (fun x : ℝ => (c + x • e) ⬝ᵥ z j) = fun x => c ⬝ᵥ z j + x * (e ⬝ᵥ z j) := by
        funext x; simp [add_dotProduct]
      rw [this]
      simpa using ((hasDerivAt_id' x).mul_const (e ⬝ᵥ z j)).const_add (c ⬝ᵥ z j)
    have := h.exp.const_mul (t j)
    unfold onClock
    exact this.congr_deriv (by ring)
  have hT := allTime_pos (s := z) ht (c + x • e)
  have h2 : HasDerivAt (fun x : ℝ => allTime t z (c + x • e)) (∑ j, onClock t z (c + x • e) j * (e ⬝ᵥ z j)) x := by
    unfold allTime; exact HasDerivAt.fun_sum fun j _ => h1 j
  have h3 := (h1 j).fun_div h2 hT.ne'
  refine h3.congr_deriv ?_
  have h4 : ∑ j, onClock t z (c + x • e) j * (e ⬝ᵥ z j) = allTime t z (c + x • e) * meanAt t z (c + x • e) e := by
    unfold meanAt share
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by field_simp
  rw [h4]
  unfold share
  field_simp

include ht in
/-- of the log of its ratio, -/
lemma ratio_slope {r : ι → ℝ} (hr : ∀ j, 0 < r j) (j : ι) (x : ℝ) :
    HasDerivAt (fun x : ℝ => log (share t z (c + x • e) j / r j)) (e ⬝ᵥ z j - meanAt t z (c + x • e) e) x := by
  have hp := share_pos (z := z) ht (c + x • e) j
  have := ((share_slope (z := z) ht c e j x).div_const (r j)).log (div_pos hp (hr j)).ne'
  refine this.congr_deriv ?_
  have := (hr j).ne'
  field_simp

/-- the variance of `σ` under the shares, -/
noncomputable def varAt (t : ι → ℝ) (z : ι → Fin q → ℝ) (g e : Fin q → ℝ) : ℝ :=
  ∑ j, share t z g j * (e ⬝ᵥ z j - meanAt t z g e) ^ 2

include ht in
lemma centred_zero (g : Fin q → ℝ) : ∑ j, share t z g j * (e ⬝ᵥ z j - meanAt t z g e) = 0 := by
  have : ∀ j ∈ Finset.univ, share t z g j * (e ⬝ᵥ z j - meanAt t z g e)
      = share t z g j * (e ⬝ᵥ z j) - meanAt t z g e * share t z g j := fun j _ => by ring
  rw [Finset.sum_congr rfl this, Finset.sum_sub_distrib, ← Finset.mul_sum, share_sum ht, mul_one]
  exact sub_self _

include ht in
/-- which is the slope of the mean. -/
lemma mean_slope (x : ℝ) : HasDerivAt (fun x : ℝ => meanAt t z (c + x • e) e) (varAt t z (c + x • e) e) x := by
  have h : HasDerivAt (fun x : ℝ => meanAt t z (c + x • e) e) (∑ j, share t z (c + x • e) j
      * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) * (e ⬝ᵥ z j)) x := by
    unfold meanAt; exact HasDerivAt.fun_sum fun j _ => (share_slope ht c e j x).mul_const _
  refine h.congr_deriv ?_
  have h0 := centred_zero (z := z) ht e (c + x • e)
  have : ∀ j ∈ Finset.univ, share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) * (e ⬝ᵥ z j)
      = share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) ^ 2
        + meanAt t z (c + x • e) e * (share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e)) := fun j _ => by ring
  rw [Finset.sum_congr rfl this, Finset.sum_add_distrib, ← Finset.mul_sum, h0, mul_zero, add_zero]
  rfl

/-- `log (p j / q j)`. -/
noncomputable def ratio (y t : ι → ℝ) (z : ι → Fin q → ℝ) (g : Fin q → ℝ) (j : ι) : ℝ :=
  log (share t z g j / (y j / total y))

/-- The slope of `D` along the line, -/
noncomputable def gammaD1 (y t : ι → ℝ) (z : ι → Fin q → ℝ) (g e : Fin q → ℝ) : ℝ :=
  ∑ j, share t z g j * (e ⬝ᵥ z j - meanAt t z g e) * ratio y t z g j

/-- and the second one. -/
noncomputable def gammaD2 (y t : ι → ℝ) (z : ι → Fin q → ℝ) (g e : Fin q → ℝ) : ℝ :=
  (∑ j, share t z g j * (e ⬝ᵥ z j - meanAt t z g e) ^ 2 * (ratio y t z g j - gammaD y t z g)) + varAt t z g e

include ht in
lemma gammaD_slope (hy : ∀ j, 0 < y j) (x : ℝ) :
    HasDerivAt (fun x : ℝ => gammaD y t z (c + x • e)) (gammaD1 y t z (c + x • e) e) x := by
  have hY : 0 < total y := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  have h : HasDerivAt (fun x : ℝ => gammaD y t z (c + x • e)) (∑ j, (share t z (c + x • e) j
      * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) * ratio y t z (c + x • e) j
      + share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e))) x := by
    unfold gammaD entropy
    exact HasDerivAt.fun_sum fun j _ => (share_slope ht c e j x).fun_mul (ratio_slope ht c e (fun j => div_pos (hy j) hY) j x)
  refine h.congr_deriv ?_
  rw [Finset.sum_add_distrib, centred_zero ht, add_zero]
  rfl

include ht in
lemma gammaD1_slope (hy : ∀ j, 0 < y j) (x : ℝ) :
    HasDerivAt (fun x : ℝ => gammaD1 y t z (c + x • e) e) (gammaD2 y t z (c + x • e) e) x := by
  have hY : 0 < total y := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  have h : HasDerivAt (fun x : ℝ => gammaD1 y t z (c + x • e) e) (∑ j, ((share t z (c + x • e) j
      * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) * (e ⬝ᵥ z j - meanAt t z (c + x • e) e)
      + share t z (c + x • e) j * -varAt t z (c + x • e) e) * ratio y t z (c + x • e) j
      + share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) * (e ⬝ᵥ z j - meanAt t z (c + x • e) e))) x := by
    unfold gammaD1
    exact HasDerivAt.fun_sum fun j _ => ((share_slope ht c e j x).fun_mul ((mean_slope ht c e x).const_sub _)).fun_mul
      (ratio_slope ht c e (fun j => div_pos (hy j) hY) j x)
  refine h.congr_deriv ?_
  have h1 : gammaD y t z (c + x • e) = ∑ j, share t z (c + x • e) j * ratio y t z (c + x • e) j := rfl
  unfold gammaD2
  have h2 : ∑ j, share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) ^ 2
      * (ratio y t z (c + x • e) j - gammaD y t z (c + x • e))
      = (∑ j, share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) ^ 2 * ratio y t z (c + x • e) j)
        - varAt t z (c + x • e) e * ∑ j, share t z (c + x • e) j * ratio y t z (c + x • e) j := by
    rw [← h1]
    unfold varAt
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have h5 : ∑ j, share t z (c + x • e) j * (e ⬝ᵥ z j - meanAt t z (c + x • e) e) ^ 2 = varAt t z (c + x • e) e := rfl
  rw [h2]
  nth_rewrite 3 [← h5]
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

end Line

/-- Cauchy and Schwarz for `⬝ᵥ`. -/
lemma dot_le {a b : Fin q → ℝ} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (ha : a ⬝ᵥ a ≤ A ^ 2) (hb : b ⬝ᵥ b ≤ B ^ 2) :
    a ⬝ᵥ b ≤ A * B := by
  have h1 : (a ⬝ᵥ b) ^ 2 ≤ (a ⬝ᵥ a) * (b ⬝ᵥ b) := by
    have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a b
    simpa [dotProduct, sq] using this
  have h2 : 0 ≤ b ⬝ᵥ b := by
    have := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => mul_self_nonneg (b i); simpa [dotProduct] using this
  refine (le_abs_self _).trans (abs_le_of_sq_le_sq ?_ (mul_nonneg hA hB))
  calc (a ⬝ᵥ b) ^ 2 ≤ A ^ 2 * B ^ 2 := h1.trans (mul_le_mul ha hb h2 (sq_nonneg _))
    _ = (A * B) ^ 2 := by ring

/-- The points of a simplex are no further from its centre than its corners. -/
lemma hull_near {κ : Type*} {v : κ → Fin q → ℝ} {c : Fin q → ℝ} {R : ℝ} (h : ∀ i, (v i - c) ⬝ᵥ (v i - c) ≤ R)
    {g : Fin q → ℝ} (hg : g ∈ convexHull ℝ (range v)) : (g - c) ⬝ᵥ (g - c) ≤ R := by
  have hC : Convex ℝ {g : Fin q → ℝ | (g - c) ⬝ᵥ (g - c) ≤ R} := by
    intro x hx w hw α β hα hβ hαβ
    have hx : (x - c) ⬝ᵥ (x - c) ≤ R := hx
    have hw : (w - c) ⬝ᵥ (w - c) ≤ R := hw
    show (α • x + β • w - c) ⬝ᵥ (α • x + β • w - c) ≤ R
    have h1 : (α • x + β • w - c) ⬝ᵥ (α • x + β • w - c) ≤ α * ((x - c) ⬝ᵥ (x - c)) + β * ((w - c) ⬝ᵥ (w - c)) := by
      simp only [dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun i _ => ?_
      simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      have hβ' : β = 1 - α := by linarith
      subst hβ'
      nlinarith [mul_nonneg (mul_nonneg hα hβ) (sq_nonneg (x i - w i))]
    have := mul_le_mul_of_nonneg_left hx hα
    have := mul_le_mul_of_nonneg_left hw hβ
    have : α * R + β * R = R := by rw [← add_mul, hαβ, one_mul]
    linarith
  exact convexHull_min (by rintro _ ⟨i, rfl⟩; exact h i) hC hg

/-- **Theorem 5, first part** of degradation_joint.rst. `rad` is at least the greatest distance of a corner from `c`,
`wid` at least that of two stresses and `om` at least `max f - min f + rad * wid`, `f j = log (p j / q j)` at `c`. Then
on the simplex `D g ≥ D c + D'(c) (g - c) - wid ^ 2 * rad ^ 2 / 8 * max 0 (om - 1)`. -/
theorem gamma_entropy_floor [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) {κ : Type*} {v : κ → Fin q → ℝ}
    {c : Fin q → ℝ} {rad wid om : ℝ} (hrad : 0 ≤ rad) (hwid : 0 ≤ wid)
    (h1 : ∀ i, (v i - c) ⬝ᵥ (v i - c) ≤ rad ^ 2) (h2 : ∀ i j, (z i - z j) ⬝ᵥ (z i - z j) ≤ wid ^ 2)
    (h3 : ∀ i j, ratio y t z c i - ratio y t z c j + rad * wid ≤ om)
    {D' : (Fin q → ℝ) →L[ℝ] ℝ} (hD : HasFDerivAt (gammaD y t z) D' c) {g : Fin q → ℝ} (hg : g ∈ convexHull ℝ (range v)) :
    gammaD y t z c + D' (g - c) - wid ^ 2 * rad ^ 2 / 8 * max 0 (om - 1) ≤ gammaD y t z g := by
  set e := g - c with he
  have hee : e ⬝ᵥ e ≤ rad ^ 2 := hull_near h1 hg
  have hs : ∀ i j, e ⬝ᵥ z i - e ⬝ᵥ z j ≤ rad * wid := fun i j => by
    rw [← dotProduct_sub]; exact dot_le hrad hwid hee (h2 i j)
  have hY : 0 < total y := Finset.sum_pos (fun j _ => hy j) Finset.univ_nonempty
  -- the slope at the centre
  have h0 : gammaD1 y t z (c + (0 : ℝ) • e) e = D' e := by
    have a := gammaD_slope (z := z) ht c e hy 0
    have b : HasDerivAt (fun x : ℝ => c + x • e) e 0 := by
      simpa using ((hasDerivAt_id' (0 : ℝ)).smul_const e).const_add c
    have hD' : HasFDerivAt (gammaD y t z) D' (c + (0 : ℝ) • e) := by simpa using hD
    have b' : HasDerivAt (fun x : ℝ => gammaD y t z (c + x • e)) (D' e) 0 := by
      have hD'' : HasFDerivAt (gammaD y t z) D' ((fun x : ℝ => c + x • e) 0) := hD'
      exact hD''.comp_hasDerivAt (0 : ℝ) b
    exact a.unique b'
  have key := above_tangent (M := wid ^ 2 * rad ^ 2 / 4 * max 0 (om - 1)) (gammaD_slope (z := z) ht c e hy)
    (gammaD1_slope (z := z) ht c e hy) fun x hx => ?_
  · simp only [zero_smul, add_zero, one_smul] at key h0
    rw [h0, he, add_sub_cancel] at key
    linarith
  · set w := c + x • e with hw
    have hp := share_pos (z := z) ht w
    have hsum := share_sum (z := z) ht w
    have hV0 : 0 ≤ varAt t z w e := Finset.sum_nonneg fun j _ => mul_nonneg (hp j).le (sq_nonneg _)
    have hV : varAt t z w e ≤ wid ^ 2 * rad ^ 2 / 4 := by
      have := variance_le (σ := fun j => e ⬝ᵥ z j) Finset.univ_nonempty (fun j _ => (hp j).le) hsum
        fun i _ j _ => hs i j
      calc varAt t z w e ≤ (rad * wid) ^ 2 / 4 := this
        _ = _ := by ring
    -- the ratios stay within `om` of each other
    have hr : ∀ i j, ratio y t z w i - ratio y t z w j ≤ om := by
      intro i j
      have form : ∀ g k, ratio y t z g k = log (t k) + g ⬝ᵥ z k - log (allTime t z g) - log (y k / total y) := fun g k => by
        unfold ratio
        rw [log_div (share_pos ht g k).ne' (div_pos (hy k) hY).ne', log_share ht]
      have a := h3 i j
      rw [form, form] at a ⊢
      have b : ∀ k, w ⬝ᵥ z k = c ⬝ᵥ z k + x * (e ⬝ᵥ z k) := fun k => by rw [hw]; simp [add_dotProduct]
      rw [b, b]
      have : x * (e ⬝ᵥ z i) - x * (e ⬝ᵥ z j) ≤ rad * wid := by
        rw [← mul_sub]
        calc x * (e ⬝ᵥ z i - e ⬝ᵥ z j) ≤ x * (rad * wid) := mul_le_mul_of_nonneg_left (hs i j) hx.1
          _ ≤ 1 * (rad * wid) := mul_le_mul_of_nonneg_right hx.2 (mul_nonneg hrad hwid)
          _ = _ := one_mul _
      linarith
    have hfall : ∀ j, -om ≤ ratio y t z w j - gammaD y t z w := by
      intro j
      have : gammaD y t z w ≤ ratio y t z w j + om := by
        calc gammaD y t z w = ∑ i, share t z w i * ratio y t z w i := rfl
          _ ≤ ∑ i, share t z w i * (ratio y t z w j + om) :=
            Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by linarith [hr i j]) (hp i).le
          _ = _ := by rw [← Finset.sum_mul, hsum, one_mul]
      linarith
    have h4 : -om * varAt t z w e ≤ ∑ j, share t z w j * (e ⬝ᵥ z j - meanAt t z w e) ^ 2
        * (ratio y t z w j - gammaD y t z w) := by
      unfold varAt
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [mul_comm]
      exact mul_le_mul_of_nonneg_left (hfall j) (mul_nonneg (hp j).le (sq_nonneg _))
    have h5 : (om - 1) * varAt t z w e ≤ max 0 (om - 1) * (wid ^ 2 * rad ^ 2 / 4) :=
      (mul_le_mul_of_nonneg_right (le_max_right _ _) hV0).trans (mul_le_mul_of_nonneg_left hV (le_max_left _ _))
    unfold gammaD2
    linarith

end Surpyval.DegradationGammaFloor

#print axioms Surpyval.DegradationGammaFloor.gamma_entropy_floor
