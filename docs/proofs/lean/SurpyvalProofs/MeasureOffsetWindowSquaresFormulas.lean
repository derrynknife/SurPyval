import SurpyvalProofs.MeasureOffsetWindowSquaresFloor
import SurpyvalProofs.MeasureOffsetSquaresFar

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: the second derivatives of the sum

Theorem 46, parts 1, 3 and 4, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows"), put together.

* `logSlope` and `logBend`: the slopes and the second derivatives of `log ρ` (and of `log σ`) by `λ` and `s` (part 1). `Kind.step` and `Kind.bend`: those of `λ` by `c` and `s`. `slopeBy` and `bendBy`: those of
  `log ρ` by `c` and `s` (part 4).
* `pointSlope` and `pointBend`: those of half the square of a point by `h`, `c` and `s` (part 3).
* `rest_by_start_bends`: the same of `S̃°` by `h`, `c`, `s` and `η`, where `η < 1` and `η < e` at each age and each end whose window has that start (parts 3 and 5); that there are second derivatives is what is
  stated, and the rules of parts 3 and 5 are what it is proven by.
* `rest_bends`: inside a cell, at a `λ > 0`, `S°`, the sum of the squares of the points that the offset does not reach within the cell, has these second derivatives. So what Theorem 47 asks of `S°` can be met, and
  its numbers `q`, `M` and `D` are got from these formulas.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N1 N2)
open MeasureWindowSquares (gone)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- The slopes of `log ρ` by `λ` and `s` (`log_ratio_bends`). -/
noncomputable def logSlope (v : ℝ) (A a : WithTop ℝ) (y l s : ℝ) (d : ℝ × ℝ) : ℝ :=
  -N v y s * d.1 + -(l * N1 v y s) * d.2 + startSlope y l s a d - startSlope v l s A d

/-- And its second derivatives. -/
noncomputable def logBend (v : ℝ) (A a : WithTop ℝ) (y l s : ℝ) (d d' : ℝ × ℝ) : ℝ :=
  -N1 v y s * (d.1 * d'.2 + d.2 * d'.1) + -(l * N2 v y s) * (d.2 * d'.2) + startBend y l s a d d' - startBend v l s A d d'

/-- The slopes of `λ` by `c` and `s`. -/
def Kind.step : Kind → ℝ → ℝ → ℝ × ℝ → ℝ
  | .fast, _, _, d => d.1 + d.2
  | .slow, c, s, d => -s * d.1 + (1 - c) * d.2
  | .passed, _, _, d => d.1

/-- Its second derivatives: `-1` by `c` and `s` in a slow cell, and else 0. -/
def Kind.bend : Kind → ℝ × ℝ → ℝ × ℝ → ℝ
  | .slow, d, d' => -(d.1 * d'.2 + d.2 * d'.1)
  | _, _, _ => 0

lemma kind_bends (κ : Kind) (c s : ℝ) : Bends (fun q : ℝ × ℝ => κ.rate q.1 q.2) (c, s) (κ.step c s) κ.bend := by
  have a : Bends (fun q : ℝ × ℝ => q.1) (c, s) (fun u => u.1) fun _ _ => 0 := lam_bends
  have b : Bends (fun q : ℝ × ℝ => q.2) (c, s) (fun u => u.2) fun _ _ => 0 := bends_linear (ContinuousLinearMap.snd ℝ ℝ ℝ)
  cases κ with
  | fast => exact (a.add b).congr (fun u => rfl) fun u w => by simp [Kind.bend]
  | slow => exact (((bends_const 1).sub a).mul b).congr (fun u => by simp only [Kind.step]; ring) fun u w => by simp only [Kind.bend]; ring
  | passed => exact a.congr (fun u => rfl) fun u w => by simp [Kind.bend]

/-- The slopes of `log ρ` by `c` and `s`. -/
noncomputable def slopeBy (κ : Kind) (v : ℝ) (A a : WithTop ℝ) (y c s : ℝ) (d : ℝ × ℝ) : ℝ := logSlope v A a y (κ.rate c s) s (κ.step c s d, d.2)

/-- And its second derivatives. -/
noncomputable def bendBy (κ : Kind) (v : ℝ) (A a : WithTop ℝ) (y c s : ℝ) (d d' : ℝ × ℝ) : ℝ :=
  logBend v A a y (κ.rate c s) s (κ.step c s d, d.2) (κ.step c s d', d'.2) + logSlope v A a y (κ.rate c s) s (κ.bend d d', 0)

/-- **Theorem 46, parts 1 and 4, for `log ρ`.** -/
theorem log_ratio_by (κ : Kind) {v y c s : ℝ} {A a : WithTop ℝ} (hl : 0 < κ.rate c s) (hv : s * v < 1) (hy : s * y < 1) (hA : (v : WithTop ℝ) < A) (ha : (y : WithTop ℝ) < a) (cA : Clear s A)
    (ca : Clear s a) : Bends (fun q : ℝ × ℝ => log (ratioTo v A a y (κ.rate q.1 q.2) q.2)) (c, s) (slopeBy κ v A a y c s) (bendBy κ v A a y c s) := by
  have b : Bends (fun q : ℝ × ℝ => q.2) (c, s) (fun u => u.2) fun _ _ => 0 := bends_linear (ContinuousLinearMap.snd ℝ ℝ ℝ)
  exact Bends.pair (f := fun q : ℝ × ℝ => κ.rate q.1 q.2) (f' := fun q : ℝ × ℝ => q.2) (x := (c, s)) (log_ratio_bends hl hv hy hA ha cA ca) (kind_bends κ c s) b

/-- **The slopes of half the square of a point by `h`, `c` and `s`** (Theorem 46, part 3): 0 if the age is reached. `r` and `t` are `log ρ` and `log σ`. -/
noncomputable def pointSlope (κ : Kind) (v : ℝ) (A : WithTop ℝ) (u : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) (p h c s : ℝ) (d : ℝ × ℝ × ℝ) : ℝ :=
  if 1 ≤ s * u then 0 else
    let F := seenChance v A u a b h (κ.rate c s) s
    let ρ := ratioTo v A a u (κ.rate c s) s
    match b with
    | ⊥ => (F - p) * ρ * exp (-(h * ρ)) * d.1 + (F - p) * (h * ρ) * exp (-(h * ρ)) * slopeBy κ v A a u c s d.2
    | (e : ℝ) =>
      let σ := ratioTo v A a e (κ.rate c s) s
      F * (F - p) * ((ρ * kappa1 (h * ρ) - σ * kappa1 (h * σ)) * d.1 + (psi (h * ρ) * slopeBy κ v A a u c s d.2 - psi (h * σ) * slopeBy κ v A a e c s d.2))

/-- **And its second derivatives.** -/
noncomputable def pointBend (κ : Kind) (v : ℝ) (A : WithTop ℝ) (u : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) (p h c s : ℝ) (d d' : ℝ × ℝ × ℝ) : ℝ :=
  if 1 ≤ s * u then 0 else
    let F := seenChance v A u a b h (κ.rate c s) s
    let ρ := ratioTo v A a u (κ.rate c s) s
    let D := h * ρ
    let L := slopeBy κ v A a u c s
    let LL := bendBy κ v A a u c s
    match b with
    | ⊥ =>
      let V := D * exp (-D) + (F - p) * (1 - D)
      ρ ^ 2 * exp (-D) * (p - 1 + 2 * exp (-D)) * (d.1 * d'.1) + ρ * exp (-D) * V * (d.1 * L d'.2 + d'.1 * L d.2) + D * exp (-D) * (V * L d.2 * L d'.2 + (F - p) * LL d.2 d'.2)
    | (e : ℝ) =>
      let σ := ratioTo v A a e (κ.rate c s) s
      let C := h * σ
      let K := slopeBy κ v A a e c s
      let KK := bendBy κ v A a e c s
      let Y1 := fun d : ℝ × ℝ × ℝ => (ρ * kappa1 D - σ * kappa1 C) * d.1 + (psi D * L d.2 - psi C * K d.2)
      let Y2 := (ρ ^ 2 * kappa2 D - σ ^ 2 * kappa2 C) * (d.1 * d'.1) + (d.1 * (ρ * psi1 D * L d'.2 - σ * psi1 C * K d'.2) + d'.1 * (ρ * psi1 D * L d.2 - σ * psi1 C * K d.2)) +
        (D * psi1 D * L d.2 * L d'.2 - C * psi1 C * K d.2 * K d'.2 + psi D * LL d.2 d'.2 - psi C * KK d.2 d'.2)
      F * (2 * F - p) * (Y1 d * Y1 d') + F * (F - p) * Y2

/-- **Theorem 46, parts 1, 3 and 4, for a point**, at a `λ > 0` where the age is not reached and no start is just reached. -/
theorem point_bends (κ : Kind) {v u p h c s : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ} (hl : 0 < κ.rate c s) (s0 : 0 < s) (hv : s * v < 1) (hu : s * u < 1) (hA : (v : WithTop ℝ) < A)
    (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ)) (cA : Clear s A) (ca : Clear s a) :
    Bends (fun q : ℝ × ℝ × ℝ => (seenChance v A u a b q.1 (κ.rate q.2.1 q.2.2) q.2.2 - p) ^ 2 / 2) (h, c, s) (pointSlope κ v A u a b p h c s) (pointBend κ v A u a b p h c s) := by
  have hr := log_ratio_by κ hl hv hu hA ha cA ca
  have near : ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (h, c, s), 0 < κ.rate q.2.1 q.2.2 ∧ q.2.2 * v < 1 ∧ q.2.2 * u < 1 ∧ 0 < q.2.2 := by
    have c2 : Continuous fun q : ℝ × ℝ × ℝ => q.2.2 := by fun_prop
    have c1 : Continuous fun q : ℝ × ℝ × ℝ => κ.rate q.2.1 q.2.2 := by cases κ <;> (simp only [Kind.rate]; fun_prop)
    have at_ : ∀ {f : ℝ × ℝ × ℝ → ℝ} {r : ℝ}, Continuous f → f (h, c, s) < r → ∀ᶠ q in 𝓝 (h, c, s), f q < r := fun hf h => hf.continuousAt.eventually (gt_mem_nhds h)
    filter_upwards [c1.continuousAt.eventually (lt_mem_nhds (show 0 < κ.rate c s from hl)), at_ (c2.mul continuous_const) hv, at_ (c2.mul continuous_const) hu,
      c2.continuousAt.eventually (lt_mem_nhds (show 0 < s from s0))] with q h1 h2 h3 h4 using ⟨h1, h2, h3, h4⟩
  have pr : 0 < ratioTo v A a u (κ.rate c s) s := ratio_above hl.le hv hu hA ha fun e => absurd e hl.ne'
  have L := fun (q : ℝ × ℝ × ℝ) (hq : 0 < κ.rate q.2.1 q.2.2 ∧ q.2.2 * v < 1 ∧ q.2.2 * u < 1 ∧ 0 < q.2.2) =>
    chance_by_logs (v := v) (u := u) (A := A) (a := a) (fun e => absurd e hq.1.ne') hq.1.le hq.2.1 hq.2.2.1 hA ha q.1
  have nu : ¬1 ≤ s * u := not_le.mpr hu
  cases b with
  | bot =>
    have B := half_square_bends (h := h) (p := p) hr
    have e0 := (L (h, c, s) ⟨hl, hv, hu, s0⟩).1
    simp only at e0
    refine (B.near ?_).congr (fun d => ?_) fun d d' => ?_
    · filter_upwards [near] with q hq
      rw [(L q hq).1]
    · simp only [pointSlope, nu, ite_false, e0, exp_log pr]; rfl
    · simp only [pointBend, nu, ite_false, e0, exp_log pr]; rfl
  | coe e =>
    have eu := WithBot.coe_lt_coe.mp hb
    have he := proper_before s0.le eu.le hu
    have ae := (WithTop.coe_lt_coe.mpr eu).trans ha
    have pe : 0 < ratioTo v A a e (κ.rate c s) s := ratio_above hl.le hv he hA ae fun e => absurd e hl.ne'
    have ht := log_ratio_by κ hl hv he hA ae cA ca
    have B := half_square_bends_end (p := p) (chanceLog_bends (h := h) hr ht)
    have e0 := (L (h, c, s) ⟨hl, hv, hu, s0⟩).2 e s0.le eu
    simp only at e0
    have e1 : exp (chanceLog (fun q : ℝ × ℝ => log (ratioTo v A a u (κ.rate q.1 q.2) q.2)) (fun q => log (ratioTo v A a e (κ.rate q.1 q.2) q.2)) (h, c, s)) =
        seenChance v A u a (e : ℝ) h (κ.rate c s) s := by rw [e0]; rfl
    refine (B.near ?_).congr (fun d => ?_) fun d d' => ?_
    · filter_upwards [near] with q hq
      rw [(L q hq).2 e hq.2.2.2.le eu]; rfl
    · simp only [e1, exp_log pr, exp_log pe]
      simp only [pointSlope, nu, ite_false]
    · simp only [e1, exp_log pr, exp_log pe]
      simp only [pointBend, nu, ite_false]

section Cells

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ}

/-- `(h, c, s)` as three numbers. -/
noncomputable def triple : (Fin 3 → ℝ) →L[ℝ] ℝ × ℝ × ℝ :=
  (ContinuousLinearMap.proj 0).prod ((ContinuousLinearMap.proj 1).prod (ContinuousLinearMap.proj 2))

lemma triple_apply (y : Fin 3 → ℝ) : triple y = (y 0, y 1, y 2) := rfl

/-- A firm point that is reached at a point of the cell is reached all over it. -/
lemma firm_out (hp : Placed u w p a b k) (V : K.Valid u a k) (hy : K.Has y) {i : ι} (hi : i ∈ firm u K) (hu : 1 ≤ y 2 * u i) : 1 ≤ K.lo 2 * u i := by
  by_contra n
  have f := (Finset.mem_filter.mp hi).2
  refine f ⟨not_le.mp n, hu.trans (mul_le_mul_of_nonneg_right ?_ (hp.nonneg i))⟩
  have := (hy 2).2
  have t : K.hi 2 ≠ ⊤ := ne_top_of_le_ne_top WithTop.coe_ne_top V.high
  rw [Cell.s1]; generalize K.hi 2 = r at this t
  cases r with
  | top => exact absurd rfl t
  | coe r => exact WithTop.coe_le_coe.mp this

/-- **Theorem 46, for the sum `S°`**: strictly inside a cell, at a `λ > 0`, it has the slopes `Σ 2 w i (pointSlope i)` and the second derivatives `Σ 2 w i (pointBend i)`. -/
theorem rest_bends (hp : Placed u w p a b k) (V : K.Valid u a k) (hy : K.Has y) (low : K.lo 2 < y 2) (high : (y 2 : WithTop ℝ) < K.hi 2) (hl : 0 < (K.point y).2.1) :
    Bends (fun y => restAt u w p a b k K (K.point y)) y
      (fun d => ∑ i ∈ firm u K, 2 * w i * pointSlope K.piece.kind (u k) (a k) (u i) (a i) (b i) (p i) (y 0) (y 1) (y 2) (triple d))
      fun d d' => ∑ i ∈ firm u K, 2 * w i * pointBend K.piece.kind (u k) (a k) (u i) (a i) (b i) (p i) (y 0) (y 1) (y 2) (triple d) (triple d') := by
  have s0 : 0 < y 2 := (V.fits.low.trans V.low).trans_lt low
  have top : y 2 < K.piece.high := WithTop.coe_lt_coe.mp (high.trans_le V.high)
  obtain ⟨-, ca⟩ := V.fits.clear hp (V.low.trans_lt low) top
  refine Bends.sum _ fun i hi => ?_
  rcases lt_or_ge (y 2 * u i) 1 with hu | hu
  · have B := ((point_bends K.piece.kind (h := y 0) (p := p i) hl s0 (hp.within (top.le.trans V.fits.high)) hu (hp.start k) (hp.start i) (hp.finish i) (ca k) (ca i)).linear_in triple (y := y)).const_mul (2 * w i)
    exact B.near (Eventually.of_forall fun y => by simp only [triple_apply, Cell.point]; ring)
  · -- the age is reached all over the cell
    have out : 1 ≤ K.lo 2 * u i := firm_out hp V hy hi hu
    have e1 : ∀ d, pointSlope K.piece.kind (u k) (a k) (u i) (a i) (b i) (p i) (y 0) (y 1) (y 2) d = 0 := fun d => by unfold pointSlope; rw [ite_eq_left hu]
    have e2 : ∀ d d', pointBend K.piece.kind (u k) (a k) (u i) (a i) (b i) (p i) (y 0) (y 1) (y 2) d d' = 0 := fun d d' => by unfold pointBend; rw [ite_eq_left hu]
    refine ((bends_const (w i * (0 - p i) ^ 2)).congr (fun d => by rw [e1, mul_zero]) fun d d' => by rw [e2, mul_zero]).near ?_
    have c2 : Continuous fun y : Fin 3 → ℝ => y 2 := continuous_apply 2
    filter_upwards [c2.continuousAt.eventually (lt_mem_nhds low)] with z hz
    have : 1 ≤ (K.point z).2.2 * u i := out.trans (mul_le_mul_of_nonneg_right (le_of_lt hz) (hp.nonneg i))
    rw [chance_reached this]

/-! ## With a number in the place of `e` at a start -/

/-- `f` has slopes and second derivatives at `x`. -/
def Twice {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (f : E → ℝ) (x : E) : Prop := ∃ g H, Bends f x g H

/-- **Theorem 46, part 5, in numbers of a cell**: `log (e(y) - e(a))`, with `η` in the place of `e(a)` if the start is at `z`, has second derivatives by `c`, `s` and `η`. -/
lemma over_start_twice (κ : Kind) {v y z c s η : ℝ} {a : WithTop ℝ} (hl : 0 < κ.rate c s) (hv : s * v < 1) (hy : s * y < 1) (ha : (y : WithTop ℝ) < a) (ca : a ≠ z → Clear s a)
    (hη : a = z → η < hazardAt v y (κ.rate c s) s) :
    Twice (fun q : (ℝ × ℝ) × ℝ => log (hazardAt v y (κ.rate q.1.1 q.1.2) q.1.2 - hazardBy z q.2 v (κ.rate q.1.1 q.1.2) q.1.2 a)) ((c, s), η) := by
  have b : Bends (fun q : ℝ × ℝ => q.2) (c, s) (fun u => u.2) fun _ _ => 0 := bends_linear (ContinuousLinearMap.snd ℝ ℝ ℝ)
  have c2 : Continuous fun q : (ℝ × ℝ) × ℝ => q.1.2 := by fun_prop
  have c1 : Continuous fun q : (ℝ × ℝ) × ℝ => κ.rate q.1.1 q.1.2 := by cases κ <;> (simp only [Kind.rate]; fun_prop)
  have near : ∀ᶠ q : (ℝ × ℝ) × ℝ in 𝓝 ((c, s), η), 0 < κ.rate q.1.1 q.1.2 ∧ q.1.2 * v < 1 ∧ q.1.2 * y < 1 := by
    filter_upwards [c1.continuousAt.eventually (lt_mem_nhds (show 0 < κ.rate c s from hl)), (c2.mul continuous_const).continuousAt.eventually (gt_mem_nhds (show s * v < 1 from hv)),
      (c2.mul continuous_const).continuousAt.eventually (gt_mem_nhds (show s * y < 1 from hy))] with q h1 h2 h3 using ⟨h1, h2, h3⟩
  by_cases e : a = z
  · have L := Bends.pair (f := fun q : ℝ × ℝ => κ.rate q.1 q.2) (f' := fun q : ℝ × ℝ => q.2) (x := (c, s)) (way_line_bends (l := κ.rate c s) hv hy) (kind_bends κ c s) b
    have h := hη e
    rw [hazardAt_in hy] at h
    refine ⟨_, _, (age_over_start_bends L h).near ?_⟩
    filter_upwards [near] with q hq
    rw [hazardAt_in hq.2.2, hazardBy, ite_eq_left e]
  · have L := Bends.pair (f := fun q : ℝ × ℝ => κ.rate q.1 q.2) (f' := fun q : ℝ × ℝ => q.2) (x := (c, s)) ((way_line_bends (l := κ.rate c s) hv hy).add (startLog_bends hl hy ha (ca e))) (kind_bends κ c s) b
    refine ⟨_, _, (L.first (F := ℝ) (y := η)).near ?_⟩
    filter_upwards [near] with q hq
    rw [hazardBy, ite_eq_right e]; exact startLog_is hq.1 hq.2.2 ha hq.2.1

/-- `e` is no higher at a place that is further. -/
lemma hazard_down_to {v l s y x : ℝ} (hl : 0 ≤ l) (s0 : 0 ≤ s) (hv : s * v < 1) (y0 : 0 ≤ y) (h : y ≤ x) (hx : s * x < 1) : hazardAt v x l s ≤ hazardAt v y l s := by
  have hy := proper_before s0 h hx
  rw [hazardAt_in hx, hazardAt_in hy]
  have := MeasureOffsetSquares.log_hazard_rises (b := 0) hv y0 h s0 hx hl hl
  exact exp_le_exp.mpr (by have := mul_nonneg hl (sub_nonneg.mpr h); linarith)

lemma gone_share (h : ℝ) {r t : ℝ} (ht : t ≠ 0) : (if h = 0 then r / t else gone (h * r) / gone (h * t)) = r / t * exp (kappa (h * r) - kappa (h * t)) := by
  split_ifs with e
  · rw [e, zero_mul, zero_mul, sub_self, exp_zero, mul_one]
  · rw [gone_by_kappa, gone_by_kappa, exp_sub]; field_simp

/-- And so has the square of a point, by `h`, `c`, `s` and `η`. -/
lemma square_by_start_twice (κ : Kind) {v u z c s h η p : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ} (hl : 0 < κ.rate c s) (s0 : 0 < s) (hv : s * v < 1) (hu : s * u < 1) (hA : (v : WithTop ℝ) < A)
    (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ)) (hb0 : ∀ e : ℝ, b = e → 0 ≤ e) (cA : A ≠ z → Clear s A) (ca : a ≠ z → Clear s a) (hη1 : A = z → η < 1)
    (hη : a = z → η < hazardAt v u (κ.rate c s) s) :
    Twice (fun q : ℝ × (ℝ × ℝ) × ℝ => (chanceBy z q.2.2 v A u a b q.1 (κ.rate q.2.1.1 q.2.1.2) q.2.1.2 - p) ^ 2) (h, (c, s), η) := by
  have logs : ∀ {y : ℝ}, s * y < 1 → (y : WithTop ℝ) < a → (a = z → η < hazardAt v y (κ.rate c s) s) →
      Twice (fun q : (ℝ × ℝ) × ℝ => log (ratioBy z q.2 v A a y (κ.rate q.1.1 q.1.2) q.1.2)) ((c, s), η) ∧
        ∀ᶠ q : (ℝ × ℝ) × ℝ in 𝓝 ((c, s), η), 0 < ratioBy z q.2 v A a y (κ.rate q.1.1 q.1.2) q.1.2 := fun {y} hy hay hηy => by
    obtain ⟨g1, H1, B1⟩ := over_start_twice κ hl hv hy hay ca hηy
    obtain ⟨g2, H2, B2⟩ := over_start_twice κ (y := v) (η := η) hl hv hv hA cA fun e => by rw [hazardAt_pivot hv]; exact hη1 e
    have c2 : Continuous fun q : (ℝ × ℝ) × ℝ => q.1.2 := by fun_prop
    have c1 : Continuous fun q : (ℝ × ℝ) × ℝ => κ.rate q.1.1 q.1.2 := by cases κ <;> (simp only [Kind.rate]; fun_prop)
    -- each of the two differences is above 0 near the point
    have pos : ∀ {y : ℝ} {a : WithTop ℝ}, s * y < 1 → (y : WithTop ℝ) < a → (a = z → η < hazardAt v y (κ.rate c s) s) → ∀ᶠ q : (ℝ × ℝ) × ℝ in 𝓝 ((c, s), η),
        q.1.2 * y < 1 ∧ 0 < hazardAt v y (κ.rate q.1.1 q.1.2) q.1.2 - hazardBy z q.2 v (κ.rate q.1.1 q.1.2) q.1.2 a := fun {y a} hy hay h => by
      have n1 := (c1.continuousAt (x := ((c, s), η))).eventually (lt_mem_nhds (show 0 < κ.rate c s from hl))
      have n2 := ((c2.mul continuous_const).continuousAt (x := ((c, s), η))).eventually (gt_mem_nhds (show s * v < 1 from hv))
      have n3 := ((c2.mul continuous_const).continuousAt (x := ((c, s), η))).eventually (gt_mem_nhds (show s * y < 1 from hy))
      by_cases e : a = z
      · have co : ContinuousAt (fun q : (ℝ × ℝ) × ℝ => hazardAt v y (κ.rate q.1.1 q.1.2) q.1.2 - q.2) ((c, s), η) := by
          refine ContinuousAt.sub ?_ (by fun_prop)
          exact ContinuousAt.comp (f := fun q : (ℝ × ℝ) × ℝ => (κ.rate q.1.1 q.1.2, q.1.2)) (g := fun q : ℝ × ℝ => hazardAt v y q.1 q.2) (hazard_smooth hv hy.ne).continuousAt (c1.prodMk c2).continuousAt
        filter_upwards [n3, co.eventually (lt_mem_nhds (show 0 < hazardAt v y (κ.rate c s) s - η from sub_pos.mpr (h e)))] with q h3 h4
        exact ⟨h3, by rw [hazardBy, ite_eq_left e]; exact h4⟩
      · filter_upwards [n1, n2, n3] with q h1 h2 h3
        exact ⟨h3, by rw [hazardBy, ite_eq_right e]; exact sub_pos.mpr (hazard_falls h1 h2 h3 hay)⟩
    have p1 := pos hy hay hηy
    have p2 := pos hv hA fun e => by rw [hazardAt_pivot hv]; exact hη1 e
    have one : ∀ᶠ q : (ℝ × ℝ) × ℝ in 𝓝 ((c, s), η), 0 < ratioBy z q.2 v A a y (κ.rate q.1.1 q.1.2) q.1.2 ∧ log (ratioBy z q.2 v A a y (κ.rate q.1.1 q.1.2) q.1.2) =
        log (hazardAt v y (κ.rate q.1.1 q.1.2) q.1.2 - hazardBy z q.2 v (κ.rate q.1.1 q.1.2) q.1.2 a) -
          log (hazardAt v v (κ.rate q.1.1 q.1.2) q.1.2 - hazardBy z q.2 v (κ.rate q.1.1 q.1.2) q.1.2 A) := by
      filter_upwards [p1, p2] with q h1 h2
      have h3 := h2.2
      rw [hazardAt_pivot h2.1] at h3 ⊢
      exact ⟨div_pos h1.2 h3, log_div h1.2.ne' h3.ne'⟩
    exact ⟨⟨_, _, (B1.sub B2).near (one.mono fun q hq => hq.2)⟩, one.mono fun q hq => hq.1⟩
  obtain ⟨⟨gr, Hr, Br⟩, pr⟩ := logs hu ha hη
  have snd : Tendsto (fun q : ℝ × (ℝ × ℝ) × ℝ => q.2) (𝓝 (h, (c, s), η)) (𝓝 ((c, s), η)) := continuous_snd.continuousAt
  have nu : ∀ᶠ q : ℝ × (ℝ × ℝ) × ℝ in 𝓝 (h, (c, s), η), ¬1 ≤ q.2.1.2 * u := by
    have : Continuous fun q : ℝ × (ℝ × ℝ) × ℝ => q.2.1.2 * u := by fun_prop
    filter_upwards [this.continuousAt.eventually (gt_mem_nhds (show s * u < 1 from hu))] with q hq using not_le.mpr hq
  cases b with
  | bot =>
    refine ⟨_, _, ((half_square_bends (h := h) (p := p) Br).const_mul 2).near ?_⟩
    filter_upwards [snd.eventually pr, nu] with q h1 h2
    unfold chanceBy
    rw [ite_eq_right h2, exp_log h1]; ring
  | coe e =>
    have eu := WithBot.coe_lt_coe.mp hb
    have he := proper_before s0.le eu.le hu
    obtain ⟨⟨gt, Ht, Bt⟩, pt⟩ := logs he ((WithTop.coe_lt_coe.mpr eu).trans ha) fun q => (hη q).trans_le (hazard_down_to hl.le s0.le hv (hb0 e rfl) eu.le hu)
    refine ⟨_, _, ((half_square_bends_end (p := p) (chanceLog_bends (h := h) Br Bt)).const_mul 2).near ?_⟩
    filter_upwards [snd.eventually pr, snd.eventually pt, nu] with q h1 h2 h3
    unfold chanceBy
    rw [ite_eq_right h3]
    simp only
    rw [gone_share q.1 h2.ne', chanceLog, exp_add, exp_sub (log _), exp_log h1, exp_log h2]; ring

/-- `(h, c, s, η)` as four numbers. -/
noncomputable def quadruple : (Fin 4 → ℝ) →L[ℝ] ℝ × (ℝ × ℝ) × ℝ :=
  (ContinuousLinearMap.proj 0).prod (((ContinuousLinearMap.proj 1).prod (ContinuousLinearMap.proj 2)).prod (ContinuousLinearMap.proj 3))

/-- **Theorem 46, part 5, for the sum**: strictly inside a cell, at a `λ > 0` and an `η` below 1 and below `e` at each age whose window starts at `z`, `S̃°` has second derivatives by `h`, `c`, `s` and `η`. -/
theorem rest_by_start_bends (hp : Placed u w p a b k) (V : K.Valid u a k) {z : ℝ} {q : Fin 4 → ℝ} (hy : K.Has (Fin.init q)) (low : K.lo 2 < q 2) (high : (q 2 : WithTop ℝ) < K.hi 2)
    (hl : 0 < K.piece.kind.rate (q 1) (q 2)) (h1 : a k = z → q 3 < 1) (hη : ∀ i, a i = z → q 2 * u i < 1 → q 3 < hazardAt (u k) (u i) (K.piece.kind.rate (q 1) (q 2)) (q 2)) :
    Twice (fun q : Fin 4 → ℝ => restBy z u w p a b k K (K.point (Fin.init q)) (q 3)) q := by
  have s0 : 0 < q 2 := (V.fits.low.trans V.low).trans_lt low
  have top : q 2 < K.piece.high := WithTop.coe_lt_coe.mp (high.trans_le V.high)
  obtain ⟨-, ca⟩ := V.fits.clear hp (V.low.trans_lt low) top
  have each : ∀ i ∈ firm u K, Twice (fun q : Fin 4 → ℝ => w i * (chanceBy z (q 3) (u k) (a k) (u i) (a i) (b i) (K.point (Fin.init q)).1 (K.point (Fin.init q)).2.1 (K.point (Fin.init q)).2.2 - p i) ^ 2) q :=
    fun i hi => by
    rcases lt_or_ge (q 2 * u i) 1 with hu | hu
    · obtain ⟨g, H, B⟩ := square_by_start_twice K.piece.kind (z := z) (h := q 0) (η := q 3) (p := p i) hl s0 (hp.within (top.le.trans V.fits.high)) hu (hp.start k) (hp.start i) (hp.finish i) (hp.last i)
        (fun _ => ca k) (fun _ => ca i) h1 fun e => hη i e hu
      exact ⟨_, _, (Bends.linear_in quadruple (y := q) B).const_mul (w i)⟩
    · have out : 1 ≤ K.lo 2 * u i := firm_out hp V hy hi hu
      refine ⟨_, _, (bends_const (w i * (0 - p i) ^ 2)).near ?_⟩
      have c2 : Continuous fun y : Fin 4 → ℝ => y 2 := continuous_apply 2
      filter_upwards [c2.continuousAt.eventually (lt_mem_nhds low)] with r hr
      have : 1 ≤ (K.point (Fin.init r)).2.2 * u i := out.trans (mul_le_mul_of_nonneg_right (le_of_lt hr) (hp.nonneg i))
      unfold chanceBy; rw [ite_eq_left this]
  choose! g H B using each
  exact ⟨_, _, Bends.sum _ B⟩

end Cells

end Surpyval.MeasureOffsetWindowSquares
