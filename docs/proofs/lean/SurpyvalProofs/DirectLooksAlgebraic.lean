import Mathlib

/-!
# Algebraic functions on an interval, and sums of their exponentials

Lemma 2 of `docs/proofs/weibull_direct_looks.rst`. A function is algebraic on `I` (`AlgFn`) if it is analytic there and a polynomial in `t` and its value, not 0, is 0 on `I`. Such functions can be added,
multiplied, divided and differentiated (`AlgFn.add`, `AlgFn.mul`, `AlgFn.quot`, `AlgFn.deriv`).

* `exp_algebraic_constant`: if `g` and `e^g` are both algebraic, `g` is constant. The page carries `g` on in the complex plane. Here `e^x` would be algebraic in `x`, which its growth forbids.
* `exp_sums_vanish`: **Lemma 2**. `exp_sum_alone` is what Theorem 2 takes from it: a term whose exponent differs from every other one by more than a constant is 0 by itself.
-/

open Set Filter Topology Polynomial

namespace Surpyval.DirectLooksAlgebraic

/-- `f` is an algebraic function on `I`, analytic there. (The coefficients of the outer polynomial are polynomials in `t`.) -/
def AlgFn (I : Set ℝ) (f : ℝ → ℝ) : Prop := AnalyticOnNhd ℝ f I ∧ ∃ P : ℝ[X][X], P ≠ 0 ∧ ∀ t ∈ I, P.evalEval t (f t) = 0

/-! ## The ring of the analytic functions on `I` -/

/-- The functions on `I` that are analytic. -/
def Smooth (I : Set ℝ) : Subalgebra ℝ (I → ℝ) where
  carrier := {f | ∃ F : ℝ → ℝ, AnalyticOnNhd ℝ F I ∧ ∀ t : I, F t = f t}
  mul_mem' := by rintro f g ⟨F, hF, h1⟩ ⟨G, hG, h2⟩; exact ⟨F * G, hF.mul hG, fun t => by simp [h1, h2]⟩
  add_mem' := by rintro f g ⟨F, hF, h1⟩ ⟨G, hG, h2⟩; exact ⟨F + G, hF.add hG, fun t => by simp [h1, h2]⟩
  algebraMap_mem' c := ⟨fun _ => c, analyticOnNhd_const, fun _ => rfl⟩

variable {I : Set ℝ}

/-- The element of the ring. -/
def el {f : ℝ → ℝ} (hf : AnalyticOnNhd ℝ f I) : Smooth I := ⟨fun t => f t, f, hf, fun _ => rfl⟩

/-- `t`. -/
def tt (I : Set ℝ) : Smooth I := el (f := fun t => t) analyticOnNhd_id

lemma el_ext {f g : ℝ → ℝ} (hf : AnalyticOnNhd ℝ f I) (hg : AnalyticOnNhd ℝ g I) : el hf = el hg ↔ ∀ t ∈ I, f t = g t := by
  constructor
  · intro h t ht; exact congrFun (congrArg Subtype.val h) ⟨t, ht⟩
  · intro h; exact Subtype.ext (funext fun t => h t t.2)

lemma smooth_domain (hI : IsPreconnected I) (hne : I.Nonempty) : IsDomain (Smooth I) := by
  have : NoZeroDivisors (Smooth I) := ⟨by
    rintro ⟨f, F, hF, h1⟩ ⟨g, G, hG, h2⟩ h
    have h' : ∀ t ∈ I, F t * G t = 0 := fun t ht => by
      have := congrFun (congrArg Subtype.val h) ⟨t, ht⟩
      rw [h1 ⟨t, ht⟩, h2 ⟨t, ht⟩]; exact this
    rcases hF.eq_zero_or_eq_zero_of_mul_eq_zero hG h' hI with h | h
    · left; exact Subtype.ext (funext fun t => (h1 t).symm.trans (h t t.2))
    · right; exact Subtype.ext (funext fun t => (h2 t).symm.trans (h t t.2))⟩
  have : Nontrivial (Smooth I) := ⟨0, 1, fun h => by
    obtain ⟨t, ht⟩ := hne
    exact zero_ne_one (congrFun (congrArg Subtype.val h) ⟨t, ht⟩ : (0:ℝ) = 1)⟩
  exact NoZeroDivisors.to_isDomain _

/-- The ring as an algebra over the polynomials in `t`. -/
noncomputable local instance polyAlg (I : Set ℝ) : Algebra ℝ[X] (Smooth I) := (Polynomial.aeval (tt I)).toRingHom.toAlgebra

lemma poly_val (p : ℝ[X]) (t : I) : (algebraMap ℝ[X] (Smooth I) p).1 t = p.eval (t : ℝ) := by
  change (Polynomial.aeval (tt I) p).1 t = _
  induction p using Polynomial.induction_on' with
  | add p q hp hq => rw [map_add, eval_add, ← hp, ← hq]; rfl
  | monomial n a =>
    rw [aeval_monomial, eval_monomial]; rfl

lemma aeval_val {f : ℝ → ℝ} (hf : AnalyticOnNhd ℝ f I) (P : ℝ[X][X]) (t : I) : (Polynomial.aeval (el hf) P).1 t = P.evalEval (t : ℝ) (f t) := by
  induction P using Polynomial.induction_on' with
  | add p q hp hq => rw [map_add, evalEval_add, ← hp, ← hq]; rfl
  | monomial n a =>
    rw [aeval_monomial, evalEval, eval_monomial, eval_mul, ← poly_val]
    simp [el]

lemma alg_iff {f : ℝ → ℝ} (hf : AnalyticOnNhd ℝ f I) : AlgFn I f ↔ IsAlgebraic ℝ[X] (el hf) := by
  constructor
  · rintro ⟨-, P, hP, h⟩
    exact ⟨P, hP, Subtype.ext (funext fun t => by rw [aeval_val]; exact h t t.2)⟩
  · rintro ⟨P, hP, h⟩
    exact ⟨hf, P, hP, fun t ht => by rw [← aeval_val hf P ⟨t, ht⟩, h]; rfl⟩

section Closed

variable (hI : IsPreconnected I) (hne : I.Nonempty)

lemma AlgFn.congr {f g : ℝ → ℝ} (hI' : IsOpen I) (hf : AlgFn I f) (h : ∀ t ∈ I, f t = g t) : AlgFn I g := by
  obtain ⟨h1, P, hP, h2⟩ := hf
  exact ⟨h1.congr hI' h, P, hP, fun t ht => by rw [← h t ht]; exact h2 t ht⟩

/-- A polynomial in `t`, and so a constant and `t`. -/
lemma AlgFn.poly (p : ℝ[X]) : AlgFn I fun t => p.eval t := by
  refine ⟨fun t _ => ?_, X - C p, X_sub_C_ne_zero p, fun t _ => by simp [evalEval]⟩
  exact (AnalyticOnNhd.eval_polynomial p) t (mem_univ t)

lemma AlgFn.const (c : ℝ) : AlgFn I fun _ => c := by simpa using AlgFn.poly (I := I) (C c)

include hI hne

lemma AlgFn.add {f g : ℝ → ℝ} (hf : AlgFn I f) (hg : AlgFn I g) : AlgFn I fun t => f t + g t := by
  have := smooth_domain hI hne
  have h : AnalyticOnNhd ℝ (fun t => f t + g t) I := hf.1.add hg.1
  have e : el h = el hf.1 + el hg.1 := rfl
  have a1 := (alg_iff hf.1).mp hf
  have a2 := (alg_iff hg.1).mp hg
  refine (alg_iff h).mpr ?_
  rw [e]
  exact a1.add a2

lemma AlgFn.mul {f g : ℝ → ℝ} (hf : AlgFn I f) (hg : AlgFn I g) : AlgFn I fun t => f t * g t := by
  have := smooth_domain hI hne
  have h : AnalyticOnNhd ℝ (fun t => f t * g t) I := hf.1.mul hg.1
  have e : el h = el hf.1 * el hg.1 := rfl
  have a1 := (alg_iff hf.1).mp hf
  have a2 := (alg_iff hg.1).mp hg
  refine (alg_iff h).mpr ?_
  rw [e]
  exact a1.mul a2

lemma AlgFn.sub {f g : ℝ → ℝ} (hf : AlgFn I f) (hg : AlgFn I g) : AlgFn I fun t => f t - g t := by
  have := smooth_domain hI hne
  have h : AnalyticOnNhd ℝ (fun t => f t - g t) I := hf.1.sub hg.1
  have e : el h = el hf.1 - el hg.1 := rfl
  have a1 := (alg_iff hf.1).mp hf
  have a2 := (alg_iff hg.1).mp hg
  refine (alg_iff h).mpr ?_
  rw [e]
  exact a1.sub a2

lemma AlgFn.sum {κ : Type*} (J : Finset κ) {f : κ → ℝ → ℝ} (h : ∀ i ∈ J, AlgFn I (f i)) : AlgFn I fun t => ∑ i ∈ J, f i t := by
  classical
  induction J using Finset.induction_on with
  | empty => simpa using AlgFn.const (I := I) 0
  | insert i J hi ih =>
    simp only [Finset.sum_insert hi]
    exact (h i (Finset.mem_insert_self _ _)).add hI hne (ih fun j hj => h j (Finset.mem_insert_of_mem hj))

/-- A quotient, wherever it is analytic. -/
lemma AlgFn.quot {f g : ℝ → ℝ} (hf : AlgFn I f) (hg : AnalyticOnNhd ℝ g I) (hfg : AlgFn I fun t => f t * g t) (h0 : ∃ t ∈ I, f t ≠ 0) : AlgFn I g := by
  have := smooth_domain hI hne
  refine (alg_iff hg).mpr (IsAlgebraic.of_mul (y := el hf.1) ?_ ((alg_iff hf.1).mp hf) ((alg_iff hfg.1).mp hfg))
  refine mem_nonZeroDivisors_of_ne_zero fun h => ?_
  obtain ⟨t, ht, h1⟩ := h0
  exact h1 (congrFun (congrArg Subtype.val h) ⟨t, ht⟩)

end Closed

/-! ## The slope of an algebraic function -/

lemma slope_of_poly {f : ℝ → ℝ} (P : ℝ[X][X]) : ∃ Q : ℝ[X][X], ∀ t f', HasDerivAt f f' t →
    HasDerivAt (fun t => P.evalEval t (f t)) (Q.evalEval t (f t) + f' * (derivative P).evalEval t (f t)) t := by
  induction P using Polynomial.induction_on' with
  | add p q hp hq =>
    obtain ⟨Q1, h1⟩ := hp
    obtain ⟨Q2, h2⟩ := hq
    refine ⟨Q1 + Q2, fun t f' hf => ?_⟩
    simp only [evalEval_add, derivative_add]
    exact ((h1 t f' hf).add (h2 t f' hf)).congr_deriv (by ring)
  | monomial n a =>
    refine ⟨monomial n (derivative a), fun t f' hf => ?_⟩
    have e : ∀ (m : ℕ) (b : ℝ[X]) (s y : ℝ), (monomial m b).evalEval s y = b.eval s * y ^ m := fun m b s y => by
      simp [evalEval, eval_monomial]
    simp only [derivative_monomial, e]
    refine ((a.hasDerivAt t).mul (hf.pow n)).congr_deriv ?_
    rw [eval_mul, eval_natCast]; simp only [Pi.pow_apply]; ring

/-- The slope of an algebraic function is one. -/
lemma AlgFn.deriv {f : ℝ → ℝ} (hI : IsPreconnected I) (hne : I.Nonempty) (hI' : IsOpen I) (hf : AlgFn I f) : AlgFn I (deriv f) := by
  classical
  have dom := smooth_domain hI hne
  have inf : I.Infinite := by
    obtain ⟨t, ht⟩ := hne
    exact infinite_of_mem_nhds t (hI'.mem_nhds ht)
  -- a polynomial of the least degree
  have ex : ∃ n, ∃ P : ℝ[X][X], P ≠ 0 ∧ P.natDegree = n ∧ ∀ t ∈ I, P.evalEval t (f t) = 0 := by
    obtain ⟨-, P, h1, h2⟩ := hf; exact ⟨_, P, h1, rfl, h2⟩
  obtain ⟨P, hP, hn, hz⟩ := Nat.find_spec ex
  have hdeg : P.natDegree ≠ 0 := fun h => by
    obtain ⟨p, rfl⟩ := natDegree_eq_zero.mp h
    have : p = 0 := by
      refine Polynomial.eq_zero_of_infinite_isRoot p (inf.mono fun t ht => ?_)
      have := hz t ht
      simpa [evalEval] using this
    exact hP (by rw [this, C_0])
  obtain ⟨Q, hQ⟩ := slope_of_poly (f := f) P
  have dne : ∃ t ∈ I, (derivative P).evalEval t (f t) ≠ 0 := by
    by_contra hc
    push Not at hc
    have h0 : derivative P ≠ 0 := fun h => hdeg (derivative_eq_zero.mp h)
    exact Nat.find_min ex (by rw [← hn]; exact natDegree_derivative_lt hdeg) ⟨_, h0, rfl, hc⟩
  have inalg : ∀ R : ℝ[X][X], AlgFn I fun t => R.evalEval t (f t) := fun R => by
    have h1 : IsAlgebraic ℝ[X] (Polynomial.aeval (el hf.1) R) := by
      induction R using Polynomial.induction_on' with
      | add p q hp hq => rw [map_add]; exact hp.add hq
      | monomial n a => rw [aeval_monomial]; exact (isAlgebraic_algebraMap a).mul (((alg_iff hf.1).mp hf).pow n)
    have han : AnalyticOnNhd ℝ (fun t => R.evalEval t (f t)) I := by
      obtain ⟨G, hG, e⟩ := (Polynomial.aeval (el hf.1) R).2
      refine hG.congr hI' fun t ht => ?_
      rw [e ⟨t, ht⟩]; exact aeval_val hf.1 R ⟨t, ht⟩
    refine (alg_iff han).mpr ?_
    have : el han = Polynomial.aeval (el hf.1) R := Subtype.ext (funext fun t => (aeval_val hf.1 R t).symm)
    rwa [this]
  refine (inalg (derivative P)).quot hI hne hf.1.deriv ?_ dne
  refine ((AlgFn.const 0).sub hI hne (inalg Q)).congr hI' fun t ht => ?_
  have d := hQ t _ (hf.1 t ht).differentiableAt.hasDerivAt
  have z : HasDerivAt (fun t => P.evalEval t (f t)) 0 t :=
    (hasDerivAt_const t (0:ℝ)).congr_of_eventuallyEq (eventually_of_mem (hI'.mem_nhds ht) fun s hs => hz s hs)
  have := d.unique z
  linarith

/-! ## The exponential is not algebraic -/

/-- No polynomial in `x` and `e^x` is 0 everywhere. -/
lemma exp_not_algebraic {Q : ℝ[X][X]} (h : ∀ x : ℝ, Q.evalEval x (Real.exp x) = 0) : Q = 0 := by
  by_contra hQ
  have e : ∀ x : ℝ, Q.leadingCoeff.eval x = -∑ n ∈ Finset.range Q.natDegree, (Q.coeff n).eval x / Real.exp (((Q.natDegree - n : ℕ) : ℝ) * x) := fun x => by
    have h1 := h x
    rw [evalEval, eval_eq_sum_range (p := Q), eval_finsetSum, Finset.sum_range_succ] at h1
    simp only [eval_mul, eval_pow, eval_C] at h1
    have hp := Real.exp_pos x
    have h2 : Q.leadingCoeff.eval x * Real.exp x ^ Q.natDegree = -∑ n ∈ Finset.range Q.natDegree, (Q.coeff n).eval x * Real.exp x ^ n := by
      rw [leadingCoeff]; linarith
    rw [← mul_right_cancel_iff_of_pos (pow_pos hp Q.natDegree), h2, neg_mul, Finset.sum_mul]
    congr 1
    refine Finset.sum_congr rfl fun n hn => ?_
    have hn' := Finset.mem_range.mp hn
    rw [Real.exp_natCast_mul, div_mul_eq_mul_div, eq_div_iff (pow_pos hp _).ne', mul_assoc, ← pow_add]
    congr 2; omega
  have lim : Tendsto (fun x => Q.leadingCoeff.eval x) atTop (𝓝 0) := by
    have : Tendsto (fun x => -∑ n ∈ Finset.range Q.natDegree, (Q.coeff n).eval x / Real.exp (((Q.natDegree - n : ℕ) : ℝ) * x)) atTop (𝓝 (-∑ n ∈ Finset.range Q.natDegree, 0)) := by
      refine (tendsto_finsetSum _ fun n hn => ?_).neg
      have hn' := Finset.mem_range.mp hn
      refine squeeze_zero_norm' ?_ (by simpa using (Polynomial.tendsto_div_exp_atTop (Q.coeff n)).norm)
      filter_upwards [eventually_ge_atTop 0] with x hx
      rw [Real.norm_eq_abs, abs_div, abs_of_pos (Real.exp_pos _)]
      refine div_le_div_of_nonneg_left (abs_nonneg _) (Real.exp_pos _) (Real.exp_le_exp.mpr ?_)
      have : (1:ℝ) ≤ ((Q.natDegree - n : ℕ) : ℝ) := by exact_mod_cast (by omega : 1 ≤ Q.natDegree - n)
      nlinarith
    simp only [Finset.sum_const_zero, neg_zero] at this
    exact this.congr fun x => (e x).symm
  have := Polynomial.tendsto_atTop_nhds_iff.mp lim
  rw [C_0, leadingCoeff_eq_zero] at this
  exact hQ this

lemma trans_sub {A : Type*} [CommRing A] [IsDomain A] [Algebra ℝ A] {A₀ B : Subalgebra ℝ A} (h : ∀ x ∈ B, IsAlgebraic A₀ x) {E : A} (hE : IsAlgebraic B E) : IsAlgebraic A₀ E := by
  obtain ⟨P, hP, hz⟩ := hE
  let φ : B →+* Subalgebra.algebraicClosure A₀ A :=
    { toFun := fun x => ⟨x.1, h x.1 x.2⟩, map_one' := rfl, map_mul' := fun _ _ => rfl, map_zero' := rfl, map_add' := fun _ _ => rfl }
  have inj : Function.Injective φ := fun x y e => Subtype.ext (congrArg (fun z : Subalgebra.algebraicClosure A₀ A => z.1) e)
  have E2 : IsAlgebraic (Subalgebra.algebraicClosure A₀ A) E := by
    refine ⟨P.map φ, (Polynomial.map_ne_zero_iff inj).mpr hP, ?_⟩
    rw [aeval_def, eval₂_map]; exact hz
  exact IsAlgebraic.restrictScalars A₀ E2

/-- Of three elements of a domain two that are algebraic over the third: the one over the other, if that is not algebraic over the field. -/
lemma exchange {A : Type*} [CommRing A] [IsDomain A] [Algebra ℝ A] {t g E : A} (hg : IsAlgebraic (Algebra.adjoin ℝ {t}) g) (hE : IsAlgebraic (Algebra.adjoin ℝ {t}) E)
    (h : Transcendental ℝ g) : IsAlgebraic (Algebra.adjoin ℝ {g}) E := by
  -- `t` over `g`
  have ht : IsAlgebraic (Algebra.adjoin ℝ {g}) t := by
    by_contra hc
    have i1 : AlgebraicIndependent ℝ (fun _ : Unit => g) := (algebraicIndependent_unique_type_iff).mpr h
    have i2 := (i1.option_iff_transcendental t).mpr (by rw [range_const]; exact hc)
    have i3 := i2.comp (fun o : Option Unit => o.elim (some ()) fun _ => none) (by rintro (_ | _) (_ | _) h <;> simp_all)
    have i4 : AlgebraicIndependent ℝ (fun o : Option Unit => o.elim g fun _ : Unit => t) := by
      convert i3 using 1; funext o; cases o <;> rfl
    have := (AlgebraicIndependent.option_iff.mp i4).2
    rw [range_const] at this
    exact this hg
  refine trans_sub (B := Algebra.adjoin ℝ {t}) (fun x hx => ?_) hE
  refine Algebra.adjoin_induction (p := fun x _ => IsAlgebraic (Algebra.adjoin ℝ {g}) x) ?_ ?_ ?_ ?_ hx
  · rintro x rfl; exact ht
  · intro r; exact isAlgebraic_algebraMap (algebraMap ℝ (Algebra.adjoin ℝ {g}) r)
  · intro x y _ _ h1 h2; exact h1.add h2
  · intro x y _ _ h1 h2; exact h1.mul h2

lemma over_adjoin {A : Type*} [CommRing A] [Algebra ℝ A] {t x : A} (inj : ∀ p : ℝ[X], Polynomial.aeval t p = 0 → p = 0) {P : ℝ[X][X]} (hP : P ≠ 0)
    (h : P.eval₂ (Polynomial.aeval (R := ℝ) t).toRingHom x = 0) : IsAlgebraic (Algebra.adjoin ℝ {t}) x := by
  let φ : ℝ[X] →+* Algebra.adjoin ℝ {t} := (((Polynomial.aeval t).codRestrict _ fun p => aeval_mem_adjoin_singleton ℝ t)).toRingHom
  have inj' : Function.Injective φ := by
    rw [injective_iff_map_eq_zero]
    intro p hp
    exact inj p (congrArg (fun z : Algebra.adjoin ℝ {t} => z.1) hp)
  refine ⟨P.map φ, (Polynomial.map_ne_zero_iff inj').mpr hP, ?_⟩
  rw [aeval_def, eval₂_map]; exact h

lemma from_adjoin {A : Type*} [CommRing A] [Algebra ℝ A] {g E : A} (h : IsAlgebraic (Algebra.adjoin ℝ {g}) E) :
    ∃ Q : ℝ[X][X], Q ≠ 0 ∧ Q.eval₂ (Polynomial.aeval (R := ℝ) g).toRingHom E = 0 := by
  obtain ⟨P, hP, hz⟩ := h
  let ψ : ℝ[X] →+* Algebra.adjoin ℝ {g} := (((Polynomial.aeval g).codRestrict _ fun p => aeval_mem_adjoin_singleton ℝ g)).toRingHom
  have sur : Function.Surjective ψ := by
    rintro ⟨x, hx⟩
    have hx' := hx
    rw [Algebra.adjoin_singleton_eq_range_aeval] at hx'
    obtain ⟨p, hp⟩ := hx'
    exact ⟨p, Subtype.ext hp⟩
  obtain ⟨Q, rfl⟩ := Polynomial.map_surjective ψ sur P
  refine ⟨Q, fun h => hP (by rw [h, Polynomial.map_zero]), ?_⟩
  rw [aeval_def, eval₂_map] at hz; exact hz

lemma eval₂_val {g E : Smooth I} (Q : ℝ[X][X]) (t : I) : (Q.eval₂ (Polynomial.aeval g).toRingHom E).1 t = Q.evalEval (g.1 t) (E.1 t) := by
  have inner : ∀ p : ℝ[X], (Polynomial.aeval g p).1 t = p.eval (g.1 t) := fun p => by
    induction p using Polynomial.induction_on' with
    | add p q hp hq => rw [map_add, eval_add, ← hp, ← hq]; rfl
    | monomial n a => rw [aeval_monomial, eval_monomial]; rfl
  induction Q using Polynomial.induction_on' with
  | add p q hp hq => rw [eval₂_add, evalEval_add, ← hp, ← hq]; rfl
  | monomial n a =>
    rw [eval₂_monomial, evalEval, eval_monomial, eval_mul, eval_pow, eval_C, ← inner]; rfl

/-- **If `g` and `e^g` are both algebraic functions on an interval, `g` is constant.** -/
theorem exp_algebraic_constant {g : ℝ → ℝ} (hI : IsPreconnected I) (hne : I.Nonempty) (hI' : IsOpen I) (hg : AlgFn I g) (hE : AlgFn I fun t => Real.exp (g t)) :
    ∃ c, ∀ t ∈ I, g t = c := by
  by_contra hc
  -- `g` takes all values of an interval
  obtain ⟨a, b, hab, hsub⟩ : ∃ a b, a < b ∧ Icc a b ⊆ g '' I := by
    obtain ⟨t0, h0⟩ := hne
    push Not at hc
    obtain ⟨t1, h1, hd⟩ := hc (g t0)
    have im := hI.image g hg.1.continuousOn
    rcases lt_or_gt_of_ne hd with h | h
    · exact ⟨_, _, h, im.Icc_subset (mem_image_of_mem g h1) (mem_image_of_mem g h0)⟩
    · exact ⟨_, _, h, im.Icc_subset (mem_image_of_mem g h0) (mem_image_of_mem g h1)⟩
  have inf : (Icc a b).Infinite := Icc_infinite hab
  have dom := smooth_domain hI hne
  have infI : I.Infinite := by
    obtain ⟨t, ht⟩ := hne
    exact infinite_of_mem_nhds t (hI'.mem_nhds ht)
  have tr : Transcendental ℝ (el hg.1) := by
    rintro ⟨p, hp, h⟩
    refine hp (Polynomial.eq_zero_of_infinite_isRoot p (inf.mono fun x hx => ?_))
    obtain ⟨t, ht, rfl⟩ := hsub hx
    have h1 := congrFun (congrArg Subtype.val h) ⟨t, ht⟩
    have h2 := eval₂_val (g := el hg.1) (E := 0) (C p) ⟨t, ht⟩
    rw [eval₂_C] at h2
    have h3 : (C p).evalEval (g t) ((0 : Smooth I).1 ⟨t, ht⟩) = p.eval (g t) := by simp [evalEval]
    exact h3.symm.trans (h2.symm.trans h1)
  -- over the polynomials in `t`
  have up : ∀ {x : Smooth I}, IsAlgebraic ℝ[X] x → IsAlgebraic (Algebra.adjoin ℝ {tt I}) x := by
    rintro x ⟨P, hP, h⟩
    refine over_adjoin (fun p hp => Polynomial.eq_zero_of_infinite_isRoot p (infI.mono fun t ht => ?_)) hP h
    exact (poly_val p ⟨t, ht⟩).symm.trans (congrFun (congrArg Subtype.val hp) ⟨t, ht⟩)
  obtain ⟨Q, hQ, hz⟩ := from_adjoin (exchange (up ((alg_iff hg.1).mp hg)) (up ((alg_iff hE.1).mp hE)) tr)
  have hz' : ∀ t ∈ I, Q.evalEval (g t) (Real.exp (g t)) = 0 := fun t ht => by
    have := eval₂_val (g := el hg.1) (E := el hE.1) Q ⟨t, ht⟩
    exact this.symm.trans (congrFun (congrArg Subtype.val hz) ⟨t, ht⟩)
  refine hQ (exp_not_algebraic fun x => ?_)
  have an : AnalyticOnNhd ℝ (fun x => Q.evalEval x (Real.exp x)) univ := by
    have : (fun x => Q.evalEval x (Real.exp x)) = fun x => ∑ n ∈ Finset.range (Q.natDegree + 1), (Q.coeff n).eval x * Real.exp x ^ n := by
      funext x
      rw [evalEval, eval_eq_sum_range (p := Q), eval_finsetSum]
      simp only [eval_mul, eval_pow, eval_C]
    rw [this]
    refine Finset.analyticOnNhd_fun_sum _ fun n _ => ?_
    exact (AnalyticOnNhd.eval_polynomial (Q.coeff n)).mul (analyticOnNhd_rexp.pow n)
  have mid : (a + b) / 2 ∈ Ioo a b := ⟨by linarith, by linarith⟩
  refine an.eqOn_zero_of_preconnected_of_eventuallyEq_zero isPreconnected_univ (mem_univ ((a + b) / 2)) ?_ (mem_univ x)
  refine eventually_of_mem (Icc_mem_nhds mid.1 mid.2) fun y hy => ?_
  obtain ⟨t, ht, rfl⟩ := hsub hy
  exact hz' t ht

/-! ## Lemma 2 -/

/-- **Lemma 2** of weibull_direct_looks.rst. Algebraic functions `f_i` on an interval, no two of which differ by a constant, and algebraic functions `a_i`: if `∑ a_i e^(f_i)` is 0 on the interval, so is every `a_i`. -/
theorem exp_sums_vanish {κ : Type*} (hI : IsPreconnected I) (hne : I.Nonempty) (hI' : IsOpen I) {f : κ → ℝ → ℝ} (J : Finset κ) (hf : ∀ i ∈ J, AlgFn I (f i))
    (hd : ∀ i ∈ J, ∀ l ∈ J, i ≠ l → ¬∃ c, ∀ t ∈ I, f i t - f l t = c) : ∀ a : κ → ℝ → ℝ, (∀ i ∈ J, AlgFn I (a i)) →
    (∀ t ∈ I, ∑ i ∈ J, a i t * Real.exp (f i t) = 0) → ∀ i ∈ J, ∀ t ∈ I, a i t = 0 := by
  classical
  induction J using Finset.induction_on with
  | empty => intro a _ _ i hi; exact absurd hi (Finset.notMem_empty i)
  | insert o J ho ih =>
    intro a ha h0
    have ih' := ih (fun i hi => hf i (Finset.mem_insert_of_mem hi)) fun i hi l hl => hd i (Finset.mem_insert_of_mem hi) l (Finset.mem_insert_of_mem hl)
    have oJ := Finset.mem_insert_self o J
    by_cases h : ∀ t ∈ I, a o t = 0
    · have rest := ih' a (fun i hi => ha i (Finset.mem_insert_of_mem hi)) fun t ht => by
        have := h0 t ht
        rwa [Finset.sum_insert ho, h t ht, zero_mul, zero_add] at this
      intro i hi
      rcases Finset.mem_insert.mp hi with rfl | hi
      · exact h
      · exact rest i hi
    · exfalso
      push Not at h
      obtain ⟨s0, hs0, hs0'⟩ := h
      -- the slopes
      have da : ∀ i ∈ insert o J, ∀ t ∈ I, HasDerivAt (a i) (_root_.deriv (a i) t) t := fun i hi t ht => ((ha i hi).1 t ht).differentiableAt.hasDerivAt
      have df : ∀ i ∈ insert o J, ∀ t ∈ I, HasDerivAt (f i) (_root_.deriv (f i) t) t := fun i hi t ht => ((hf i hi).1 t ht).differentiableAt.hasDerivAt
      have h1 : ∀ t ∈ I, ∑ i ∈ insert o J, (_root_.deriv (a i) t + a i t * _root_.deriv (f i) t) * Real.exp (f i t) = 0 := fun t ht => by
        have d : HasDerivAt (fun t => ∑ i ∈ insert o J, a i t * Real.exp (f i t)) (∑ i ∈ insert o J, (_root_.deriv (a i) t + a i t * _root_.deriv (f i) t) * Real.exp (f i t)) t :=
          HasDerivAt.fun_sum fun i hi => ((da i hi t ht).mul (df i hi t ht).exp).congr_deriv (by ring)
        exact d.unique ((hasDerivAt_const t (0:ℝ)).congr_of_eventuallyEq (eventually_of_mem (hI'.mem_nhds ht) fun s hs => h0 s hs))
      obtain ⟨B, hB⟩ : ∃ B : κ → ℝ → ℝ, B = fun i t => a o t * (_root_.deriv (a i) t + a i t * _root_.deriv (f i) t) - (_root_.deriv (a o) t + a o t * _root_.deriv (f o) t) * a i t := ⟨_, rfl⟩
      have algS : ∀ i ∈ insert o J, AlgFn I fun t => _root_.deriv (a i) t + a i t * _root_.deriv (f i) t := fun i hi =>
        ((ha i hi).deriv hI hne hI').add hI hne ((ha i hi).mul hI hne ((hf i hi).deriv hI hne hI'))
      have algB : ∀ i ∈ J, AlgFn I (B i) := fun i hi => by
        have hi' := Finset.mem_insert_of_mem (a := i) (b := o) hi
        rw [hB]
        exact ((ha o oJ).mul hI hne (algS i hi')).sub hI hne ((algS o oJ).mul hI hne (ha i hi'))
      have zB := ih' B algB fun t ht => by
        have e1 := h0 t ht
        have e2 := h1 t ht
        rw [Finset.sum_insert ho] at e1 e2
        have : ∑ i ∈ J, B i t * Real.exp (f i t) = a o t * (∑ i ∈ J, (_root_.deriv (a i) t + a i t * _root_.deriv (f i) t) * Real.exp (f i t)) -
            (_root_.deriv (a o) t + a o t * _root_.deriv (f o) t) * ∑ i ∈ J, a i t * Real.exp (f i t) := by
          rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl fun i _ => by rw [hB]; ring
        rw [this]
        linear_combination a o t * e2 - (_root_.deriv (a o) t + a o t * _root_.deriv (f o) t) * e1
      -- so all others are 0
      have others : ∀ i ∈ J, ∀ t ∈ I, a i t = 0 := by
        intro i hi
        by_contra hc
        push Not at hc
        obtain ⟨s1, hs1, hs1'⟩ := hc
        have hi' := Finset.mem_insert_of_mem (a := i) (b := o) hi
        -- a ball on which `a o` is not 0
        have near : ∀ᶠ t in 𝓝 s0, t ∈ I ∧ a o t ≠ 0 := (hI'.eventually_mem hs0).and (((ha o oJ).1 s0 hs0).continuousAt.eventually_ne hs0')
        obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff_ball.mp near
        have dq : ∀ t ∈ Metric.ball s0 ε, HasDerivAt (fun t => a i t * Real.exp (f i t - f o t) / a o t) 0 t := fun t ht => by
          obtain ⟨tI, t0⟩ := hball t ht
          refine (((da i hi' t tI).mul ((df i hi' t tI).sub (df o oJ t tI)).exp).div (da o oJ t tI) t0).congr_deriv ?_
          have z := zB i hi t tI
          rw [hB] at z; simp only at z
          rw [div_eq_zero_iff]; left
          simp only [Pi.mul_apply, Pi.sub_apply]
          linear_combination Real.exp (f i t - f o t) * z
        have cq : ∀ t ∈ Metric.ball s0 ε, a i t * Real.exp (f i t - f o t) / a o t = a i s0 * Real.exp (f i s0 - f o s0) / a o s0 := fun t ht => (convex_ball s0 ε).is_const_of_fderivWithin_eq_zero (𝕜 := ℝ) (f := fun t => a i t * Real.exp (f i t - f o t) / a o t)
          (fun t ht => (dq t ht).differentiableAt.differentiableWithinAt) (fun t ht => by
            rw [fderivWithin_of_isOpen Metric.isOpen_ball ht]
            exact (dq t ht).hasFDerivAt.fderiv.trans (by ext; simp)) ht (Metric.mem_ball_self hε)
        obtain ⟨c, hc⟩ : ∃ c, c = a i s0 * Real.exp (f i s0 - f o s0) / a o s0 := ⟨_, rfl⟩
        have eqn : ∀ t ∈ Metric.ball s0 ε, a i t * Real.exp (f i t - f o t) = c * a o t := fun t ht => by
          have := cq t ht
          rw [← hc, div_eq_iff (hball t ht).2] at this
          exact this
        have algd := (hf i hi').sub hI hne (hf o oJ)
        have anE : AnalyticOnNhd ℝ (fun t => Real.exp (f i t - f o t)) I := algd.1.rexp
        have algR : AlgFn I fun t => c * a o t := (AlgFn.const c).mul hI hne (ha o oJ)
        have everywhere : ∀ t ∈ I, c * a o t = a i t * Real.exp (f i t - f o t) := algR.1.eqOn_of_preconnected_of_eventuallyEq ((ha i hi').1.mul anE) hI hs0
          (eventually_of_mem (Metric.ball_mem_nhds s0 hε) fun t ht => (eqn t ht).symm)
        have algE := (ha i hi').quot hI hne anE (algR.congr hI' everywhere) ⟨s1, hs1, hs1'⟩
        exact hd i hi' o oJ (fun h => ho (h ▸ hi)) (exp_algebraic_constant hI hne hI' algd algE)
      have := h0 s0 hs0
      rw [Finset.sum_insert ho, Finset.sum_eq_zero fun i hi => by rw [others i hi s0 hs0, zero_mul], add_zero] at this
      exact hs0' ((mul_eq_zero.mp this).resolve_right (Real.exp_pos _).ne')

/-- What Theorem 2 takes from it: put the terms together whose exponents differ by a constant. A term whose exponent differs from each other one by more than a constant is 0 by itself. -/
theorem exp_sum_alone {κ : Type*} (hI : IsPreconnected I) (hne : I.Nonempty) (hI' : IsOpen I) {f a : κ → ℝ → ℝ} (J : Finset κ) (hf : ∀ i ∈ J, AlgFn I (f i)) (ha : ∀ i ∈ J, AlgFn I (a i))
    (h0 : ∀ t ∈ I, ∑ i ∈ J, a i t * Real.exp (f i t) = 0) {o : κ} (ho : o ∈ J) (alone : ∀ l ∈ J, l ≠ o → ¬∃ c, ∀ t ∈ I, f o t - f l t = c) : ∀ t ∈ I, a o t = 0 := by
  classical
  obtain ⟨s, hs⟩ := id hne
  -- the group of `i`, and one of it
  let st : Setoid κ :=
    { r := fun i l => ∃ c, ∀ t ∈ I, f i t - f l t = c
      iseqv := ⟨fun i => ⟨0, fun t _ => sub_self _⟩, fun ⟨c, h⟩ => ⟨-c, fun t ht => by rw [← h t ht]; ring⟩,
        fun ⟨c, h⟩ ⟨d, k⟩ => ⟨c + d, fun t ht => by rw [← h t ht, ← k t ht]; ring⟩⟩ }
  -- one of each group that is in `J`
  let good : Quotient st → Prop := fun q => ∃ l ∈ J, Quotient.mk st l = q
  let pick : Quotient st → κ := fun q => if h : good q then h.choose else o
  let ρ : κ → κ := fun i => pick (Quotient.mk st i)
  have hρ : ∀ i ∈ J, ρ i ∈ J ∧ Quotient.mk st (ρ i) = Quotient.mk st i := fun i hi => by
    have h : good (Quotient.mk st i) := ⟨i, hi, rfl⟩
    have e : ρ i = h.choose := dite_eq_left h
    rw [e]; exact h.choose_spec
  have same : ∀ i ∈ J, ∀ l ∈ J, Quotient.mk st i = Quotient.mk st l → ρ i = ρ l := fun i _ l _ h => congrArg pick h
  have far : ∀ i ∈ J, ∃ c, ∀ t ∈ I, f i t - f (ρ i) t = c := fun i hi => Quotient.exact (s := st) (hρ i hi).2.symm
  have cst : ∀ i ∈ J, ∀ t ∈ I, f i t = f (ρ i) t + (f i s - f (ρ i) s) := fun i hi t ht => by
    obtain ⟨c, hc⟩ := far i hi
    linarith [hc t ht, hc s hs]
  let G : κ → ℝ → ℝ := fun q t => ∑ i ∈ J with ρ i = q, a i t * Real.exp (f i s - f q s)
  have hG := exp_sums_vanish hI hne hI' (J.image ρ) (f := f)
    (fun q hq => by obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hq; exact hf _ (hρ i hi).1)
    (fun q hq q' hq' hne' hcon => by
      obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hq
      obtain ⟨l, hl, rfl⟩ := Finset.mem_image.mp hq'
      have : Quotient.mk st (ρ i) = Quotient.mk st (ρ l) := Quotient.sound (s := st) hcon
      rw [(hρ i hi).2, (hρ l hl).2] at this
      exact hne' (same i hi l hl this)) G
    (fun q _ => AlgFn.sum hI hne _ fun i hi => (ha i (Finset.mem_filter.mp hi).1).mul hI hne (AlgFn.const _))
    (fun t ht => by
      rw [← h0 t ht, ← Finset.sum_fiberwise_of_maps_to (g := ρ) (t := J.image ρ) fun i hi => Finset.mem_image_of_mem ρ hi]
      refine Finset.sum_congr rfl fun q _ => ?_
      simp only [G, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i hi => ?_
      obtain ⟨hiJ, hiq⟩ := Finset.mem_filter.mp hi
      rw [cst i hiJ t ht, hiq, Real.exp_add]; ring)
  -- the group of `o` is `o`
  have lone : ∀ i ∈ J, Quotient.mk st i = Quotient.mk st o → i = o := fun i hi h => by
    by_contra hio
    exact alone i hi hio (Quotient.exact (s := st) h.symm)
  have ρo : ρ o = o := lone _ (hρ o ho).1 (hρ o ho).2
  intro t ht
  have z := hG o (Finset.mem_image.mpr ⟨o, ho, ρo⟩) t ht
  have fil : {i ∈ J | ρ i = o} = {o} := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_singleton]
    constructor
    · rintro ⟨hi, h⟩; exact lone i hi (by rw [← (hρ i hi).2, h])
    · rintro rfl; exact ⟨ho, ρo⟩
  simp only [G, fil, Finset.sum_singleton, sub_self, Real.exp_zero, mul_one] at z
  exact z

end Surpyval.DirectLooksAlgebraic

#print axioms Surpyval.DirectLooksAlgebraic.exp_algebraic_constant
#print axioms Surpyval.DirectLooksAlgebraic.exp_sums_vanish
#print axioms Surpyval.DirectLooksAlgebraic.exp_sum_alone
