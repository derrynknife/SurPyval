import Mathlib

/-!
# Finite expressions, and the inverse of an analytic function near a segment

Two things for Theorem 5 of `docs/proofs/weibull_direct_looks.rst` that have nothing to do with the Weibull. `Expr` is a finite expression: fractions, letters, `+`, `*` and `1 / x`. `Expr.slope` is its
slope when the letters move, again such an expression (`expr_slope`). And `inverse_near`: an analytic function that takes no value twice on a compact set, with a slope that is not 0 there, has an analytic
inverse near the values on it.
-/

open Set Filter Topology

namespace Surpyval.DirectLooksExpressions

/-- The letters of the theorem: the number `a`, `e^(-a)`, `h(0)`, the shape `b`, the place `t`, and the sums `∑ n u ^ p e^(b u)`. -/
inductive Letter
  | a | ea | h0 | b | t | sum (p : ℕ)

/-- A finite expression in the letters. -/
inductive Expr
  | rat (q : ℚ)
  | letter (v : Letter)
  | add (x y : Expr)
  | mul (x y : Expr)
  | inv (x : Expr)

namespace Expr

/-- Its value. -/
noncomputable def val {𝕜 : Type*} [Field 𝕜] (env : Letter → 𝕜) : Expr → 𝕜
  | rat q => q
  | letter v => env v
  | add x y => x.val env + y.val env
  | mul x y => x.val env * y.val env
  | inv x => (x.val env)⁻¹

/-- No division by 0. -/
def Good {𝕜 : Type*} [Field 𝕜] (env : Letter → 𝕜) : Expr → Prop
  | rat _ => True
  | letter _ => True
  | add x y => x.Good env ∧ y.Good env
  | mul x y => x.Good env ∧ y.Good env
  | inv x => x.Good env ∧ x.val env ≠ 0

/-- Of the sums, only those up to the power `P` are in it. -/
def UpTo (P : ℕ) : Expr → Prop
  | rat _ => True
  | letter (.sum p) => p ≤ P
  | letter _ => True
  | add x y => x.UpTo P ∧ y.UpTo P
  | mul x y => x.UpTo P ∧ y.UpTo P
  | inv x => x.UpTo P

/-- The place `t` is not in it. -/
def NoPlace : Expr → Prop
  | rat _ => True
  | letter .t => False
  | letter _ => True
  | add x y => x.NoPlace ∧ y.NoPlace
  | mul x y => x.NoPlace ∧ y.NoPlace
  | inv x => x.NoPlace

/-- The slopes of the letters in `t`, where the log of the shape has the slope `r`: `1` for `t`, `b r` for `b`, and `b r` times the next sum for a sum. The others stand still. -/
def letterSlope (r : Expr) : Letter → Expr
  | .t => rat 1
  | .b => mul (letter .b) r
  | .sum p => mul (letter (.sum (p + 1))) (mul (letter .b) r)
  | _ => rat 0

/-- The slope of an expression. -/
def slope (r : Expr) : Expr → Expr
  | rat _ => rat 0
  | letter v => letterSlope r v
  | add x y => add (slope r x) (slope r y)
  | mul x y => add (mul (slope r x) y) (mul x (slope r y))
  | inv x => mul (mul (rat (-1)) (slope r x)) (mul (inv x) (inv x))

/-- With 0 for `t`. -/
def atZero : Expr → Expr
  | rat q => rat q
  | letter .t => rat 0
  | letter v => letter v
  | add x y => add x.atZero y.atZero
  | mul x y => mul x.atZero y.atZero
  | inv x => inv x.atZero

lemma atZero_val {𝕜 : Type*} [Field 𝕜] {env : Letter → 𝕜} (h : env .t = 0) (x : Expr) : x.atZero.val env = x.val env := by
  induction x with
  | rat q => rfl
  | letter v => cases v <;> simp [atZero, val, h]
  | add x y hx hy => simp only [atZero, val, hx, hy]
  | mul x y hx hy => simp only [atZero, val, hx, hy]
  | inv x hx => simp only [atZero, val, hx]

lemma atZero_noPlace (x : Expr) : x.atZero.NoPlace := by
  induction x with
  | rat q => trivial
  | letter v => cases v <;> trivial
  | add x y hx hy => exact ⟨hx, hy⟩
  | mul x y hx hy => exact ⟨hx, hy⟩
  | inv x hx => exact hx

lemma atZero_upTo {P : ℕ} {x : Expr} (h : x.UpTo P) : x.atZero.UpTo P := by
  induction x with
  | rat q => trivial
  | letter v => cases v <;> trivial
  | add x y hx hy => exact ⟨hx h.1, hy h.2⟩
  | mul x y hx hy => exact ⟨hx h.1, hy h.2⟩
  | inv x hx => exact hx h

lemma upTo_mono {P P' : ℕ} (hP : P ≤ P') {x : Expr} (h : x.UpTo P) : x.UpTo P' := by
  induction x with
  | rat q => trivial
  | letter v => cases v <;> first | trivial | exact le_trans h hP
  | add x y hx hy => exact ⟨hx h.1, hy h.2⟩
  | mul x y hx hy => exact ⟨hx h.1, hy h.2⟩
  | inv x hx => exact hx h

lemma slope_upTo {P : ℕ} {r x : Expr} (hr : r.UpTo (P + 1)) (h : x.UpTo P) : (slope r x).UpTo (P + 1) := by
  induction x with
  | rat q => trivial
  | letter v =>
    cases v with
    | sum p => exact ⟨Nat.succ_le_succ h, trivial, hr⟩
    | b => exact ⟨trivial, hr⟩
    | _ => trivial
  | add x y hx hy => exact ⟨hx h.1, hy h.2⟩
  | mul x y hx hy => exact ⟨⟨hx h.1, upTo_mono (Nat.le_succ P) h.2⟩, upTo_mono (Nat.le_succ P) h.1, hy h.2⟩
  | inv x hx => exact ⟨⟨trivial, hx h⟩, upTo_mono (Nat.le_succ P) h, upTo_mono (Nat.le_succ P) h⟩

lemma val_map {𝕜 𝕜' : Type*} [Field 𝕜] [Field 𝕜'] [CharZero 𝕜] [CharZero 𝕜'] (f : 𝕜 →+* 𝕜') (env : Letter → 𝕜) (x : Expr) : x.val (fun v => f (env v)) = f (x.val env) := by
  induction x with
  | rat q => simp [val]
  | letter v => rfl
  | add x y hx hy => simp only [val, hx, hy, map_add]
  | mul x y hx hy => simp only [val, hx, hy, map_mul]
  | inv x hx => simp only [val, hx, map_inv₀]

lemma slope_good {𝕜 : Type*} [Field 𝕜] {env : Letter → 𝕜} {r x : Expr} (hr : r.Good env) (h : x.Good env) : (slope r x).Good env := by
  induction x with
  | rat q => trivial
  | letter v =>
    cases v with
    | sum p => exact ⟨trivial, trivial, hr⟩
    | b => exact ⟨trivial, hr⟩
    | _ => trivial
  | add x y hx hy => exact ⟨hx h.1, hy h.2⟩
  | mul x y hx hy => exact ⟨⟨hx h.1, h.2⟩, h.1, hy h.2⟩
  | inv x hx => exact ⟨⟨trivial, hx h.1⟩, h, h⟩

/-- The slope of the value is the value of the slope. -/
theorem expr_slope {env : ℂ → Letter → ℂ} {r x : Expr} {t : ℂ} (hv : ∀ v, HasDerivAt (fun t => env t v) ((letterSlope r v).val (env t)) t) (hg : x.Good (env t)) :
    HasDerivAt (fun t => x.val (env t)) ((slope r x).val (env t)) t := by
  induction x with
  | rat q => simpa [val, slope] using hasDerivAt_const t (q : ℂ)
  | letter v => exact hv v
  | add x y hx hy => exact (hx hg.1).add (hy hg.2)
  | mul x y hx hy => exact (hx hg.1).mul (hy hg.2)
  | inv x hx =>
    refine ((hx hg.1).inv hg.2).congr_deriv ?_
    have := hg.2
    simp only [slope, val]; push_cast; field_simp

end Expr

/-- **The inverse near a compact set.** -/
theorem inverse_near {H H' : ℂ → ℂ} {P J : Set ℂ} (hP : IsOpen P) (hd : ∀ s ∈ P, HasDerivAt H (H' s) s) (hc : ∀ s ∈ P, ContinuousAt H' s) (hne : ∀ s ∈ P, H' s ≠ 0)
    (hJ : IsCompact J) (hJP : J ⊆ P) (inj : InjOn H J) :
    ∃ Ω, IsOpen Ω ∧ J ⊆ Ω ∧ Ω ⊆ P ∧ InjOn H Ω ∧ IsOpen (H '' Ω) ∧ ∀ y ∈ H '' Ω, HasDerivAt (Function.invFunOn H Ω) (H' (Function.invFunOn H Ω y))⁻¹ y := by
  have strict : ∀ s ∈ P, HasStrictDerivAt H (H' s) s := fun s hs =>
    hasStrictDerivAt_of_hasDerivAt_of_continuousAt (eventually_of_mem (hP.mem_nhds hs) hd) (hc s hs)
  have loc : ∀ s ∈ J, ∃ u ∈ 𝓝 s, InjOn H u := fun s hs => by
    have h := (strict s (hJP hs)).eventually_left_inverse (hne s (hJP hs))
    exact ⟨_, h, fun x hx y hy e => by
      have hx' : _ = x := hx
      have hy' : _ = y := hy
      rw [← hx', ← hy', e]⟩
  obtain ⟨T, hT, injT⟩ := inj.exists_mem_nhdsSet hJ (fun s hs => (hd s (hJP hs)).continuousAt) loc
  refine ⟨interior T ∩ P, isOpen_interior.inter hP, subset_inter (subset_interior_iff_mem_nhdsSet.mpr hT) hJP, inter_subset_right,
    injT.mono (inter_subset_left.trans interior_subset), ?_, ?_⟩
  · rw [isOpen_iff_mem_nhds]
    rintro _ ⟨s, hs, rfl⟩
    rw [← (strict s hs.2).map_nhds_eq (hne s hs.2)]
    exact image_mem_map ((isOpen_interior.inter hP).mem_nhds hs)
  · rintro _ ⟨s, hs, rfl⟩
    have injΩ : InjOn H (interior T ∩ P) := injT.mono (inter_subset_left.trans interior_subset)
    have e : Function.invFunOn H (interior T ∩ P) (H s) = s := injΩ (Function.invFunOn_mem ⟨s, hs, rfl⟩) hs (Function.invFunOn_eq ⟨s, hs, rfl⟩)
    rw [e]
    have st := strict s hs.2
    have g := st.to_localInverse (hne s hs.2)
    refine g.hasDerivAt.congr_of_eventuallyEq ?_
    have c1 := g.hasDerivAt.continuousAt
    have g0 : st.localInverse H (H' s) s (hne s hs.2) (H s) = s := (st.eventually_left_inverse (hne s hs.2)).self_of_nhds
    have m : ∀ᶠ y in 𝓝 (H s), st.localInverse H (H' s) s (hne s hs.2) y ∈ interior T ∩ P :=
      c1.eventually_mem (by rw [g0]; exact (isOpen_interior.inter hP).mem_nhds hs)
    filter_upwards [m, st.eventually_right_inverse (hne s hs.2)] with y hy1 hy2
    have ex : ∃ x ∈ interior T ∩ P, H x = y := ⟨_, hy1, hy2⟩
    exact injΩ (Function.invFunOn_mem ex) hy1 ((Function.invFunOn_eq ex).trans hy2.symm)

end Surpyval.DirectLooksExpressions

#print axioms Surpyval.DirectLooksExpressions.Expr.expr_slope
#print axioms Surpyval.DirectLooksExpressions.inverse_near
