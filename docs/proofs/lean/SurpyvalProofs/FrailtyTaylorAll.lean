import SurpyvalProofs.FrailtyTaylor

/-!
# The numbers `M` of Theorem 19

The text after Theorem 19 of `docs/proofs/frailty.rst`: bounds of the fourth derivative of a group's likelihood over all
frailties, by Leibniz's rule.
-/

open Real Set Filter Topology Polynomial
open Surpyval.FrailtyInspected Surpyval.FrailtyTaylor

namespace Surpyval.FrailtyTaylorAll

set_option linter.unusedSectionVars false

/-- The size of the derivatives of `f` up to the fourth is at most `c j` on `S`. -/
def Sized (S : Set ℝ) (f : ℝ → ℝ) (c : ℕ → ℝ) : Prop :=
  ContDiff ℝ 4 f ∧ ∀ j ≤ 4, ∀ u ∈ S, |iteratedDeriv j f u| ≤ c j

/-- `∑ c_j t^j / j!`, up to the fourth order. -/
noncomputable def series (c : ℕ → ℝ) : ℝ[X] := ∑ j ∈ Finset.range 5, C (c j / j.factorial) * X ^ j

lemma series_coeff (c : ℕ → ℝ) {j : ℕ} (hj : j ≤ 4) : (series c).coeff j = c j / j.factorial := by
  unfold series
  rw [finsetSum_coeff, Finset.sum_eq_single j]
  · simp
  · intro i _ h; simp [coeff_C_mul, coeff_X_pow, h.symm]
  · intro h; exact absurd (Finset.mem_range.mpr (by omega)) h

/-- **The numbers `M`**: the derivatives of a product are at most `j!` times the coefficient of `t^j` in the product of the
series. For `j = 4` that is 24 times the coefficient of `t^4`. -/
theorem product_sized {ι : Type*} [DecidableEq ι] {S : Set ℝ} {f : ι → ℝ → ℝ} {c : ι → ℕ → ℝ} (s : Finset ι)
    (h : ∀ i ∈ s, Sized S (f i) (c i)) (h0 : ∀ i ∈ s, ∀ j, 0 ≤ c i j) :
    Sized S (fun u => ∏ i ∈ s, f i u) (fun j => j.factorial * (∏ i ∈ s, series (c i)).coeff j) ∧
      ∀ j ≤ 4, 0 ≤ (∏ i ∈ s, series (c i)).coeff j := by
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.prod_empty]
    refine ⟨⟨contDiff_const, fun j _ u _ => ?_⟩, fun j _ => ?_⟩
    · beta_reduce
      rw [iteratedDeriv_const, Polynomial.coeff_one]
      rcases Nat.eq_zero_or_pos j with rfl | hj
      · simp
      · simp [hj.ne']
    · rw [Polynomial.coeff_one]; split_ifs <;> norm_num
  | insert a s ha ih =>
    obtain ⟨⟨ic, ib⟩, ip⟩ := ih (fun i hi => h i (Finset.mem_insert_of_mem hi)) fun i hi => h0 i (Finset.mem_insert_of_mem hi)
    obtain ⟨ac, ab⟩ := h a (Finset.mem_insert_self a s)
    have a0 := h0 a (Finset.mem_insert_self a s)
    obtain ⟨Q, hQ⟩ : ∃ Q, Q = ∏ i ∈ s, series (c i) := ⟨_, rfl⟩
    rw [← hQ] at ib ip
    have e : (fun u => ∏ i ∈ insert a s, f i u) = f a * fun u => ∏ i ∈ s, f i u := by
      ext u; rw [Finset.prod_insert ha]; rfl
    rw [e, Finset.prod_insert ha, ← hQ]
    refine ⟨⟨ac.mul ic, fun j hj u hu => ?_⟩, fun j hj => ?_⟩
    · beta_reduce
      rw [iteratedDeriv_mul (ac.contDiffAt.of_le (by exact_mod_cast hj)) (ic.contDiffAt.of_le (by exact_mod_cast hj)),
        coeff_mul, Finset.Nat.sum_antidiagonal_eq_sum_range_succ_mk, Finset.mul_sum]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
      have hi : i ≤ j := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
      have b1 := ab i (hi.trans hj) u hu
      have b2 := ib (j - i) (by omega) u hu
      have ch : ((j.choose i : ℕ) : ℝ) * i.factorial * (j - i).factorial = j.factorial := by
        exact_mod_cast Nat.choose_mul_factorial_mul_factorial hi
      rw [series_coeff _ (hi.trans hj), abs_mul, abs_mul, Nat.abs_cast]
      calc _ ≤ (j.choose i : ℝ) * c a i * ((j - i).factorial * Q.coeff (j - i)) :=
            mul_le_mul (mul_le_mul_of_nonneg_left b1 (Nat.cast_nonneg _)) b2 (abs_nonneg _)
              (mul_nonneg (Nat.cast_nonneg _) (a0 i))
        _ = (j.choose i : ℝ) * i.factorial * (j - i).factorial * (c a i / i.factorial * Q.coeff (j - i)) := by
            have : (i.factorial : ℝ) ≠ 0 := by positivity
            field_simp
        _ = _ := by rw [ch]
    · rw [coeff_mul]
      refine Finset.sum_nonneg fun p hp => ?_
      have := Finset.HasAntidiagonal.mem_antidiagonal.mp hp
      rw [series_coeff _ (by omega)]
      exact mul_nonneg (div_nonneg (a0 _) (by positivity)) (ip _ (by omega))

/-! ## In the frailty -/

lemma exp_derivs (H : ℝ) (j : ℕ) : iteratedDeriv j (fun u : ℝ => exp (-(u * H))) = fun u => (-H) ^ j * exp (-(u * H)) := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [iteratedDeriv_succ, ih]
    ext u
    have := (((hasDerivAt_id' u).mul_const H).fun_neg.exp).const_mul ((-H) ^ j)
    rw [this.deriv]; ring

lemma failure_derivs (H : ℝ) (j : ℕ) : iteratedDeriv j (fun u : ℝ => u * H * exp (-(u * H))) =
    fun u => (-1) ^ j * H ^ j * ((u * H - j) * exp (-(u * H))) := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [iteratedDeriv_succ, ih]
    ext u
    have d1 := ((hasDerivAt_id' u).mul_const H).sub_const (j : ℝ)
    have := ((d1.fun_mul ((hasDerivAt_id' u).mul_const H).fun_neg.exp)).const_mul ((-1) ^ j * H ^ j)
    rw [this.deriv]; push_cast; ring

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq ι] [DecidableEq γ]

/-- The numbers `c_j` of a unit in `u`: `H^j` for a running unit, `H^j (exp (-1) + j)` for a failure, and `H_R^j` for a unit
inspected. -/
noncomputable def sizeU (φ : κ → ℝ) : Unit κ → ℕ → ℝ
  | .failed y o, j => exp (level φ y o) ^ j * (exp (-1) + j)
  | .running y o, j => exp (level φ y o) ^ j
  | .between _ _ yR oR, j => exp (level φ yR oR) ^ j
  | .foundFailed yR oR, j => exp (level φ yR oR) ^ j

lemma sizeU_nonneg (φ : κ → ℝ) (x : Unit κ) (j : ℕ) : 0 ≤ sizeU φ x j := by
  cases x <;> simp only [sizeU] <;> positivity

lemma unit_smooth (φ : κ → ℝ) (x : Unit κ) : ContDiff ℝ 4 fun u => x.lik φ u := by
  cases x <;> unfold Unit.lik <;> fun_prop

lemma mul_exp_le (z : ℝ) : z * exp (-z) ≤ exp (-1) := by
  have := add_one_le_exp (z - 1)
  have e : exp (z - 1) * exp (-z) = exp (-1) := by rw [← exp_add]; congr 1; ring
  rw [← e]; exact mul_le_mul_of_nonneg_right (by linarith) (exp_pos _).le

/-- The derivatives of a unit's factor in the frailty `u ≥ 0`. -/
theorem unit_sized_u {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S) :
    Sized (Ici 0) (fun u => x.lik φ u) (sizeU φ x) := by
  refine ⟨unit_smooth φ x, fun j _ u hu => ?_⟩
  have hu : 0 ≤ u := hu
  have one (H : ℝ) (hH : 0 ≤ H) : exp (-(u * H)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_nonneg hu hH; linarith)
  -- the difference of two running units
  have diff (A B : ℝ) (hA : 0 ≤ A) (hAB : A ≤ B) :
      |iteratedDeriv j (fun u : ℝ => exp (-(u * A)) - exp (-(u * B))) u| ≤ B ^ j := by
    have e : iteratedDeriv j (fun u : ℝ => exp (-(u * A)) - exp (-(u * B))) u =
        (-1) ^ j * (A ^ j * exp (-(u * A)) - B ^ j * exp (-(u * B))) := by
      have := iteratedDeriv_fun_sub (n := j) (x := u) (f := fun u : ℝ => exp (-(u * A))) (g := fun u : ℝ => exp (-(u * B)))
        (by fun_prop) (by fun_prop)
      rw [this, exp_derivs, exp_derivs, neg_pow A, neg_pow B]; ring
    have hB := hA.trans hAB
    have a1 : A ^ j ≤ B ^ j := pow_le_pow_left₀ hA hAB j
    have a2 : A ^ j * exp (-(u * A)) ≤ A ^ j := mul_le_of_le_one_right (by positivity) (one A hA)
    have a3 : B ^ j * exp (-(u * B)) ≤ B ^ j := mul_le_of_le_one_right (by positivity) (one B hB)
    have a4 : 0 ≤ A ^ j * exp (-(u * A)) := by positivity
    have a5 : 0 ≤ B ^ j * exp (-(u * B)) := by positivity
    rw [e, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_le]
    constructor <;> linarith
  cases x with
  | running y o =>
    simp only [Unit.lik, sizeU]
    rw [exp_derivs, abs_mul, abs_pow, abs_neg, abs_of_pos (exp_pos _), abs_of_pos (exp_pos _)]
    exact mul_le_of_le_one_right (by positivity) (one _ (exp_pos _).le)
  | failed y o =>
    simp only [Unit.lik, sizeU]
    obtain ⟨H, hH⟩ : ∃ H, H = exp (level φ y o) := ⟨_, rfl⟩
    have H0 : 0 < H := by rw [hH]; exact exp_pos _
    rw [← hH, failure_derivs, abs_mul, abs_mul, abs_pow, abs_neg, abs_one, one_pow, one_mul, abs_pow, abs_of_pos H0]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    have z1 := mul_exp_le (u * H)
    have z2 : (j : ℝ) * exp (-(u * H)) ≤ j := mul_le_of_le_one_right (Nat.cast_nonneg _) (one H H0.le)
    have z3 : 0 ≤ u * H * exp (-(u * H)) := by positivity
    have z4 : 0 ≤ (j : ℝ) * exp (-(u * H)) := by positivity
    have z5 := exp_pos (-1 : ℝ)
    have z6 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
    rw [sub_mul, abs_le]
    constructor <;> linarith
  | between yL oL yR oR => exact diff _ _ (exp_pos _).le (exp_le_exp.mpr (hx φ hφ).le)
  | foundFailed yR oR =>
    have := diff 0 (exp (level φ yR oR)) le_rfl (exp_pos _).le
    simpa [Unit.lik, sizeU] using this

/-! ## In the log of the frailty -/

/-- `z^k exp (-z)` at `z = H exp w`. -/
noncomputable def term (H : ℝ) (k : ℕ) (w : ℝ) : ℝ := (exp w * H) ^ k * exp (-(exp w * H))

/-- The bounds: `(k / e)^k`, and by `d/dw (z^k exp (-z)) = (k z^k - z^(k+1)) exp (-z)`. -/
noncomputable def sizeT : ℕ → ℕ → ℝ
  | k, 0 => (k / exp 1) ^ k
  | k, j + 1 => k * sizeT k j + sizeT (k + 1) j

lemma sizeT_nonneg (j : ℕ) : ∀ k, 0 ≤ sizeT k j := by
  induction j with
  | zero => intro k; unfold sizeT; positivity
  | succ j ih => intro k; unfold sizeT; have := ih k; have := ih (k + 1); positivity

lemma term_smooth (H : ℝ) (k : ℕ) (n : WithTop ℕ∞) : ContDiff ℝ n (term H k) := by unfold term; fun_prop

lemma term_deriv (H : ℝ) (k : ℕ) : deriv (term H k) = fun w => k * term H k w - term H (k + 1) w := by
  ext w
  have d1 : HasDerivAt (fun w => exp w * H) (exp w * H) w := (hasDerivAt_exp w).mul_const H
  have d : HasDerivAt (term H k) (k * term H k w - term H (k + 1) w) w := by
    unfold term
    refine ((d1.fun_pow k).fun_mul d1.fun_neg.exp).congr_deriv ?_
    rcases k with _ | k
    · simp; ring
    · simp only [Nat.add_sub_cancel]; ring
  exact d.deriv

/-- `z^k exp (-z) ≤ (k / e)^k`. -/
lemma term_le {H : ℝ} (hH : 0 < H) (k : ℕ) (w : ℝ) : 0 ≤ term H k w ∧ term H k w ≤ (k / exp 1) ^ k := by
  have z0 : 0 < exp w * H := by positivity
  refine ⟨by unfold term; positivity, ?_⟩
  unfold term
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp; positivity
  have k0 : (0 : ℝ) < k := by exact_mod_cast hk
  obtain ⟨z, hz⟩ : ∃ z, z = exp w * H := ⟨_, rfl⟩
  rw [← hz] at z0 ⊢
  have m := mul_exp_le (z / k)
  have e : z ^ k * exp (-z) = (k * (z / k * exp (-(z / k)))) ^ k := by
    rw [← mul_assoc, mul_div_cancel₀ _ k0.ne', mul_pow, ← exp_natCast_mul]
    congr 2; field_simp
  rw [e]
  refine pow_le_pow_left₀ (by positivity) ?_ k
  calc _ ≤ k * exp (-1) := mul_le_mul_of_nonneg_left m k0.le
    _ = _ := by rw [exp_neg]; ring

lemma term_sized {H : ℝ} (hH : 0 < H) (j : ℕ) : ∀ k w, |iteratedDeriv j (term H k) w| ≤ sizeT k j := by
  induction j with
  | zero =>
    intro k w
    obtain ⟨a, b⟩ := term_le hH k w
    rw [iteratedDeriv_zero, abs_of_nonneg a]; exact b
  | succ j ih =>
    intro k w
    rw [iteratedDeriv_succ', term_deriv]
    have e : iteratedDeriv j (fun w => k * term H k w - term H (k + 1) w) w =
        k * iteratedDeriv j (term H k) w - iteratedDeriv j (term H (k + 1)) w := by
      rw [iteratedDeriv_fun_sub ((contDiff_const.mul (term_smooth H k _)).contDiffAt) (term_smooth H (k + 1) _).contDiffAt,
        iteratedDeriv_const_mul_field]
    rw [e]
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, Nat.abs_cast]
    unfold sizeT
    exact add_le_add (mul_le_mul_of_nonneg_left (ih k w) (Nat.cast_nonneg _)) (ih (k + 1) w)

/-- The numbers `c_j` of a unit in `w`, which do not depend on the parameters. -/
noncomputable def sizeW : Unit κ → ℕ → ℝ
  | .failed _ _, j => sizeT 1 j
  | .running _ _, j => sizeT 0 j
  | .between _ _ _ _, j => if j = 0 then 1 else 2 * sizeT 0 j
  | .foundFailed _ _, j => if j = 0 then 1 else sizeT 0 j

lemma sizeW_nonneg (x : Unit κ) (j : ℕ) : 0 ≤ sizeW x j := by
  have h0 := sizeT_nonneg j 0
  have h1 := sizeT_nonneg j 1
  cases x <;> simp only [sizeW] <;> try split_ifs
  all_goals first | assumption | positivity

/-- The derivatives of a unit's factor in the log of the frailty, for all parameters. (For a unit found failed at the
first look once those of a running unit will do.) -/
theorem unit_sized_w {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S) :
    Sized univ (fun w => x.lik φ (exp w)) (sizeW x) := by
  refine ⟨(unit_smooth φ x).comp contDiff_exp, fun j _ w _ => ?_⟩
  cases x with
  | failed y o =>
    have e : (fun w => (Unit.failed y o).lik φ (exp w)) = term (exp (level φ y o)) 1 := by
      ext w; simp [Unit.lik, term]
    rw [e]; exact term_sized (exp_pos _) j 1 w
  | running y o =>
    have e : (fun w => (Unit.running y o).lik φ (exp w)) = term (exp (level φ y o)) 0 := by
      ext w; simp [Unit.lik, term]
    rw [e]; exact term_sized (exp_pos _) j 0 w
  | between yL oL yR oR =>
    have e : (fun w => (Unit.between yL oL yR oR).lik φ (exp w)) =
        fun w => term (exp (level φ yL oL)) 0 w - term (exp (level φ yR oR)) 0 w := by
      ext w; simp [Unit.lik, term]
    simp only [sizeW]
    split_ifs with hj
    · subst hj
      rw [iteratedDeriv_zero, abs_of_pos (Unit.lik_pos hx hφ (exp_pos w))]
      exact Unit.lik_le_one _ (exp_pos w)
    · rw [e, iteratedDeriv_fun_sub (term_smooth _ 0 _).contDiffAt (term_smooth _ 0 _).contDiffAt]
      refine (abs_sub _ _).trans ?_
      linarith [term_sized (exp_pos (level φ yL oL)) j 0 w, term_sized (exp_pos (level φ yR oR)) j 0 w]
  | foundFailed yR oR =>
    have e : (fun w => (Unit.foundFailed yR oR).lik φ (exp w)) = fun w => 1 - term (exp (level φ yR oR)) 0 w := by
      ext w; simp [Unit.lik, term]
    simp only [sizeW]
    split_ifs with hj
    · subst hj
      rw [iteratedDeriv_zero, abs_of_pos (Unit.lik_pos hx hφ (exp_pos w))]
      exact Unit.lik_le_one _ (exp_pos w)
    · rw [e, iteratedDeriv_fun_sub contDiffAt_const (term_smooth _ 0 _).contDiffAt, iteratedDeriv_const, ite_eq_right hj,
        zero_sub, abs_neg]
      exact term_sized (exp_pos _) j 0 w

/-- **The numbers `M`** after Theorem 19 of `frailty.rst`: 24 times the coefficient of `t^4` in the product of the units'
series is at least the size of the fourth derivative of the likelihood of a group, in the frailty `u ≥ 0` and in its log. -/
theorem fourth_everywhere {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) :
    (∀ u, 0 ≤ u → |iteratedDeriv 4 (d.lik φ g) u| ≤
      24 * (∏ i with d.group i = g, series (sizeU φ (d.unit i))).coeff 4) ∧
    ∀ w, |iteratedDeriv 4 (fun w => d.lik φ g (exp w)) w| ≤
      24 * (∏ i with d.group i = g, series (sizeW (d.unit i))).coeff 4 := by
  constructor
  · intro u hu
    have := (product_sized (Finset.univ.filter fun i => d.group i = g) (fun i _ => unit_sized_u (hd i) hφ)
      fun i _ => sizeU_nonneg φ (d.unit i)).1.2 4 le_rfl u hu
    norm_num [Nat.factorial] at this
    exact this
  · intro w
    have := (product_sized (Finset.univ.filter fun i => d.group i = g) (fun i _ => unit_sized_w (hd i) hφ)
      fun i _ => sizeW_nonneg (d.unit i)).1.2 4 le_rfl w (mem_univ w)
    norm_num [Nat.factorial] at this
    exact this

#print axioms product_sized
#print axioms fourth_everywhere

end Surpyval.FrailtyTaylorAll
