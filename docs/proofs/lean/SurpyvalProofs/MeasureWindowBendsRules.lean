import SurpyvalProofs.MeasureWindowBends

/-!
# Units seen through windows: numbers known to lie between two others

For Theorem 36b, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows"): the rules by which the package works out a range from others
(`windowed_squares_proof.py`), and the ranges of the factors of the formulas of `MeasureWindowBends.lean` over a rectangle of `(h, β)`.

* `Bounds` are two ends, which can be infinite, and `Bounds.Has` says that a number lies between them. The rules are `times`, `plus`, `less` and `square`, and `both` takes the
  narrower of two ranges at each end; `sumOf` is the sum over the points. Each holds: `Has.times`, `Has.plus`, `Has.less`, `Has.square`, `Has.both`, `Has.sumOf`.
* **The factors** are taken at the two ends of a side: `slopeBounds` and `bendBounds` are the ranges of the two slopes of `log ρ` (`_slopes` in the package), and `powBounds` that
  of a slope of `ρ` itself. They hold by the ups and downs of `κ'` and `κ''`: `slopeBounds_holds`, `bendBounds_holds`, `powBounds_holds`.
* **The three forms**: `withoutEnd` (`_without_an_end`), `endPart` with `expForm` (`_with_an_end`), and `withoutEndByRho` and `endPartByRho` (`_by_rho_itself`). Each holds, from
  any two numbers between which `ρ` lies: `withoutEnd_holds`, `endPart_holds`, `expForm_holds`, `withoutEndByRho_holds`, `endPartByRho_holds`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowBendsRules

open MeasureWindowSquares MeasureWindowCorners MeasureWindowCells MeasureWindowKappa MeasureWindowEdges MeasureWindowBends

set_option linter.unusedSectionVars false

/-! ## Numbers known to lie between two others -/

/-- Two ends between which a number lies. An end can be infinite: no bound. (`EReal` is the real numbers with `-∞` and `∞`; there `0 · ∞ = 0`, as in the package's rule
for a product.) -/
structure Bounds where
  lo : EReal
  hi : EReal

namespace Bounds

/-- The number `t` lies between the two ends. -/
def Has (r : Bounds) (t : ℝ) : Prop := r.lo ≤ t ∧ (t : EReal) ≤ r.hi

/-- Between two numbers. -/
def of (a b : ℝ) : Bounds := ⟨a, b⟩

/-- The rule for a product: the least and the greatest of the four products of the ends. -/
noncomputable def times (r s : Bounds) : Bounds :=
  ⟨min (min (r.lo * s.lo) (r.lo * s.hi)) (min (r.hi * s.lo) (r.hi * s.hi)), max (max (r.lo * s.lo) (r.lo * s.hi)) (max (r.hi * s.lo) (r.hi * s.hi))⟩

/-- The rule for a sum. -/
noncomputable def plus (r s : Bounds) : Bounds := ⟨r.lo + s.lo, r.hi + s.hi⟩

/-- The rule for a difference. -/
noncomputable def less (r s : Bounds) : Bounds := ⟨r.lo - s.hi, r.hi - s.lo⟩

/-- The rule for a square: 0 is the least if it lies between the ends. -/
noncomputable def square (r : Bounds) : Bounds := ⟨if r.lo < 0 ∧ 0 < r.hi then 0 else min (r.lo * r.lo) (r.hi * r.hi), max (r.lo * r.lo) (r.hi * r.hi)⟩

/-- Where both hold: whichever is the narrower, at each end. -/
noncomputable def both (r s : Bounds) : Bounds := ⟨max r.lo s.lo, min r.hi s.hi⟩

/-- For `2 Σ w i t i`, from ends for each `t i`. -/
noncomputable def sumOf {ι : Type*} [Fintype ι] (w : ι → ℝ) (r : ι → Bounds) : Bounds := ⟨2 * ∑ i, (w i : EReal) * (r i).lo, 2 * ∑ i, (w i : EReal) * (r i).hi⟩

variable {r s : Bounds} {t u a b : ℝ}

lemma has_iff : (of a b).Has t ↔ t ∈ Icc a b := by simp only [Has, of, EReal.coe_le_coe_iff, mem_Icc]

lemma Has.of_eq (h : r.Has t) (e : u = t) : r.Has u := e ▸ h

lemma mul_between {a b : EReal} (h1 : a ≤ t) (h2 : t ≤ b) (e : EReal) : min (a * e) (b * e) ≤ t * e ∧ t * e ≤ max (a * e) (b * e) := by
  rcases le_total 0 e with h | h
  · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_right h1 h), (mul_le_mul_of_nonneg_right h2 h).trans (le_max_right _ _)⟩
  · have n : ∀ {x y : EReal}, x ≤ y → y * e ≤ x * e := fun {x y} k => by
      have := mul_le_mul_of_nonneg_right k (EReal.neg_nonneg.mpr h)
      rwa [mul_comm x, mul_comm y, EReal.neg_mul, EReal.neg_mul, EReal.neg_le_neg_iff, mul_comm e, mul_comm e] at this
    exact ⟨(min_le_right _ _).trans (n h2), (n h1).trans (le_max_left _ _)⟩

/-- **The rule for a product holds.** -/
theorem Has.times (h : r.Has t) (k : s.Has u) : (r.times s).Has (t * u) := by
  obtain ⟨l1, l2⟩ := mul_between h.1 h.2 (u : EReal)
  have c : ∀ e : EReal, min (e * s.lo) (e * s.hi) ≤ e * u ∧ e * u ≤ max (e * s.lo) (e * s.hi) := fun e => by
    have := mul_between k.1 k.2 e
    rwa [mul_comm s.lo, mul_comm s.hi, mul_comm (u : EReal)] at this
  rw [Has, EReal.coe_mul]
  exact ⟨(min_le_min (c r.lo).1 (c r.hi).1).trans l1, l2.trans (max_le_max (c r.lo).2 (c r.hi).2)⟩

/-- **The rule for a sum holds.** -/
theorem Has.plus (h : r.Has t) (k : s.Has u) : (r.plus s).Has (t + u) := by
  rw [Has, EReal.coe_add]; exact ⟨add_le_add h.1 k.1, add_le_add h.2 k.2⟩

/-- **The rule for a difference holds.** -/
theorem Has.less (h : r.Has t) (k : s.Has u) : (r.less s).Has (t - u) := by
  rw [Has, EReal.coe_sub]; exact ⟨EReal.sub_le_sub h.1 k.2, EReal.sub_le_sub h.2 k.1⟩

/-- **The rule for a square holds.** -/
theorem Has.square (h : r.Has t) : r.square.Has (t ^ 2) := by
  have up : ((t * t : ℝ) : EReal) ≤ max (r.lo * r.lo) (r.hi * r.hi) ∧ (¬(r.lo < 0 ∧ 0 < r.hi) → min (r.lo * r.lo) (r.hi * r.hi) ≤ ((t * t : ℝ) : EReal)) := by
    rw [EReal.coe_mul]
    have pos : ∀ {x y : EReal}, 0 ≤ x → x ≤ y → x * x ≤ y * y := fun {x y} h0 k => mul_le_mul k k h0 (h0.trans k)
    have neg : ∀ {x y : EReal}, y ≤ 0 → x ≤ y → y * y ≤ x * x := fun {x y} h0 k => by
      have := pos (EReal.neg_nonneg.mpr h0) (EReal.neg_le_neg_iff.mpr k)
      rwa [EReal.neg_mul, EReal.neg_mul, mul_comm y, mul_comm x, EReal.neg_mul, EReal.neg_mul, neg_neg, neg_neg] at this
    constructor
    · rcases le_total 0 (t : EReal) with h0 | h0
      · exact (pos h0 h.2).trans (le_max_right _ _)
      · exact (neg h0 h.1).trans (le_max_left _ _)
    · intro hn
      rcases not_and_or.mp hn with k | k
      · exact (min_le_left _ _).trans (pos (not_lt.mp k) h.1)
      · exact (min_le_right _ _).trans (neg (not_lt.mp k) h.2)
  rw [pow_two]
  refine ⟨?_, up.1⟩
  change (if _ then _ else _) ≤ _
  split_ifs with c
  · exact EReal.coe_nonneg.mpr (mul_self_nonneg t)
  · exact up.2 c

lemma Has.both (h : r.Has t) (k : s.Has t) : (r.both s).Has t := ⟨max_le h.1 k.1, le_min h.2 k.2⟩

/-- **The rule for the sum over the points holds.** -/
theorem Has.sumOf {ι : Type*} [Fintype ι] {w : ι → ℝ} (hw : ∀ i, 0 ≤ w i) {r : ι → Bounds} {t : ι → ℝ} (h : ∀ i, (r i).Has (t i)) :
    (Bounds.sumOf w r).Has (2 * ∑ i, w i * t i) := by
  have c : ((∑ i, w i * t i : ℝ) : EReal) = ∑ i, (w i : EReal) * (t i : EReal) := by
    have e : ∀ S : Finset ι, ((∑ i ∈ S, w i * t i : ℝ) : EReal) = ∑ i ∈ S, (w i : EReal) * (t i : EReal) := fun S => by
      induction S using Finset.cons_induction with
      | empty => simp
      | cons i S hi ih => rw [Finset.sum_cons, Finset.sum_cons, EReal.coe_add, ih, EReal.coe_mul]
    exact e _
  have w0 : ∀ i, (0 : EReal) ≤ (w i : EReal) := fun i => EReal.coe_nonneg.mpr (hw i)
  have two : (0 : EReal) ≤ 2 := by norm_num
  rw [Has, EReal.coe_mul, c]
  exact ⟨mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i).1 (w0 i)) two,
    mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i).2 (w0 i)) two⟩

lemma has_closed (r : Bounds) : IsClosed {t : ℝ | r.Has t} :=
  (isClosed_Ici.preimage continuous_coe_real_ereal).inter (isClosed_Iic.preimage continuous_coe_real_ereal)

end Bounds

open Bounds

/-! ## The ranges of the factors over a rectangle -/

/-- The ranges of the five slopes of a function of `(h, β)`: by `h`, by `β`, and the second ones by `h` twice, by both and by `β` twice. -/
structure Five where
  h : Bounds
  b : Bounds
  hh : Bounds
  hb : Bounds
  bb : Bounds

/-- Five numbers lie in the five ranges. -/
def Five.Holds (f : Five) (t₁ t₂ t₃ t₄ t₅ : ℝ) : Prop := f.h.Has t₁ ∧ f.b.Has t₂ ∧ f.hh.Has t₃ ∧ f.hb.Has t₄ ∧ f.bb.Has t₅

/-- The five slopes of `F` at `(h, β)` lie in the five ranges. -/
def Five.Has (f : Five) (F : ℝ → ℝ → ℝ) (h β : ℝ) : Prop := f.Holds (slopeH F h β) (slopeB F h β) (bendHH F h β) (bendHB F h β) (bendBB F h β)

/-- Where both hold: whichever is the narrower. -/
noncomputable def Five.both (f g : Five) : Five := ⟨f.h.both g.h, f.b.both g.b, f.hh.both g.hh, f.hb.both g.hb, f.bb.both g.bb⟩

/-- The rule for a difference, for all five. -/
noncomputable def Five.less (f g : Five) : Five := ⟨f.h.less g.h, f.b.less g.b, f.hh.less g.hh, f.hb.less g.hb, f.bb.less g.bb⟩

section Factors

variable (A P u₀ u₁ v₀ v₁ : ℝ)

/-- `s κ' (β s)` rises with `β`: between its values at the two ends of the side from `v₀` to `v₁`. -/
noncomputable def sizeSlope (s : ℝ) : Bounds := .of (s * kappa1 (v₀ * s)) (s * kappa1 (v₁ * s))

/-- `s ^ 2 κ'' (β s)` falls as `β` rises. -/
noncomputable def sizeBend (s : ℝ) : Bounds := .of (s ^ 2 * kappa2 (v₁ * s)) (s ^ 2 * kappa2 (v₀ * s))

/-- `1 / β ^ k`, which has no upper bound on a side that reaches 0. -/
noncomputable def oneOver (k : ℕ) : Bounds := ⟨(1 / v₁ ^ k : ℝ), if v₀ = 0 then ⊤ else (1 / v₀ ^ k : ℝ)⟩

/-- The range of the slope of `log ρ` over the side of `β` (`logSlope`), for the ages `u` and `v`. For the whole window from the first start to the last age `ρ` is 1. -/
noncomputable def slopeBounds (u v : ℝ) : Bounds :=
  if A = 0 then
    if u = 0 then .of (log (v / P)) (log (v / P)) else ((Bounds.of (log (v / P)) (log (v / P))).plus (sizeSlope v₀ v₁ (log (v / u)))).plus (oneOver v₀ v₁ 1)
  else if u = A ∧ v = P then .of 0 0
  else (Bounds.of (log (v / P)) (log (v / P))).plus ((sizeSlope v₀ v₁ (log (v / u))).less (sizeSlope v₀ v₁ (log (P / A))))

/-- The range of the second derivative of `log ρ` (`logBend`). -/
noncomputable def bendBounds (u v : ℝ) : Bounds :=
  if A = 0 then if u = 0 then .of 0 0 else (sizeBend v₀ v₁ (log (v / u))).less (oneOver v₀ v₁ 2)
  else if u = A ∧ v = P then .of 0 0
  else (sizeBend v₀ v₁ (log (v / u))).less (sizeBend v₀ v₁ (log (P / A)))

/-- The range of `log (v / P) ^ k exp (β log (v / P)) - log (u / P) ^ k exp (β log (u / P))`, the `k`-th slope of `ρ` itself (`rhoBy`): each term lies between its values at
the two ends. -/
noncomputable def powBounds (k : ℕ) (u v : ℝ) : Bounds :=
  (Bounds.of (min (log (v / P) ^ k * exp (v₀ * log (v / P))) (log (v / P) ^ k * exp (v₁ * log (v / P))))
    (max (log (v / P) ^ k * exp (v₀ * log (v / P))) (log (v / P) ^ k * exp (v₁ * log (v / P))))).less
  (Bounds.of (min (log (u / P) ^ k * exp (v₀ * log (u / P))) (log (u / P) ^ k * exp (v₁ * log (u / P))))
    (max (log (u / P) ^ k * exp (v₀ * log (u / P))) (log (u / P) ^ k * exp (v₁ * log (u / P)))))

/-- **Without an end**: the ranges of the five slopes of `1 - exp (-h ρ)`, from `ρ` between `r₀` and `r₁` and the ranges `one` and `two` of the slopes of its log. With
`D = h ρ`, `D exp (-D)` is at most `exp (-1)`. -/
noncomputable def withoutEnd (r₀ r₁ : ℝ) (one two : Bounds) : Five :=
  let D := Bounds.of (u₀ * r₀) (u₁ * r₁)
  let out := Bounds.of (exp (-(u₁ * r₁))) (exp (-(u₀ * r₀)))
  let rest := Bounds.of (1 - u₁ * r₁) (1 - u₀ * r₀)
  let byRho := (Bounds.of r₀ r₁).times out
  let byD : Bounds := ⟨(D.times out).lo, min (D.times out).hi (exp (-1) : ℝ)⟩
  { h := byRho
    b := byD.times one
    hh := (Bounds.of (-r₁) (-r₀)).times byRho
    hb := (byRho.times one).times rest
    bb := byD.times (two.plus (one.square.times rest)) }

/-- **With an end**: the ranges of the five slopes of `κ (h ρ) + log ρ`. -/
noncomputable def endPart (r₀ r₁ : ℝ) (one two : Bounds) : Five :=
  let Dk := Bounds.of (u₁ * r₁ * kappa1 (u₁ * r₁)) (u₀ * r₀ * kappa1 (u₀ * r₀))
  let DDk := Bounds.of ((u₀ * r₀) ^ 2 * kappa2 (u₀ * r₀)) ((u₁ * r₁) ^ 2 * kappa2 (u₁ * r₁))
  let byH := Bounds.of (r₁ * kappa1 (u₀ * r₁)) (r₀ * kappa1 (u₁ * r₀))
  let byHH := Bounds.of (r₀ ^ 2 * kappa2 (u₁ * r₀)) (r₁ ^ 2 * kappa2 (u₀ * r₁))
  { h := byH
    b := (Dk.times one).plus one
    hh := byHH
    hb := one.times (byH.plus ((Bounds.of u₀ u₁).times byHH))
    bb := ((Dk.times (one.square.plus two)).plus (DDk.times one.square)).plus two }

/-- **By `ρ` itself, without an end**: `one` and `two` are the ranges of its slopes, not of those of its log. -/
noncomputable def withoutEndByRho (r₀ r₁ : ℝ) (one two : Bounds) : Five :=
  let D1 := (Bounds.of u₀ u₁).times one
  let D2 := (Bounds.of u₀ u₁).times two
  let out := Bounds.of (exp (-(u₁ * r₁))) (exp (-(u₀ * r₀)))
  let rest := Bounds.of (1 - u₁ * r₁) (1 - u₀ * r₀)
  { h := (Bounds.of r₀ r₁).times out
    b := D1.times out
    hh := (Bounds.of (-(r₁ ^ 2)) (-(r₀ ^ 2))).times out
    hb := (one.times out).times rest
    bb := (D2.less D1.square).times out }

/-- **By `ρ` itself, with an end**: the ranges of the five slopes of `κ (h ρ)` and a function of `β` alone, whose slopes have the ranges `l₁` and `l₂`. -/
noncomputable def endPartByRho (r₀ r₁ : ℝ) (one two l₁ l₂ : Bounds) : Five :=
  let D := Bounds.of (u₀ * r₀) (u₁ * r₁)
  let D1 := (Bounds.of u₀ u₁).times one
  let D2 := (Bounds.of u₀ u₁).times two
  let k1 := Bounds.of (kappa1 (u₀ * r₀)) (kappa1 (u₁ * r₁))
  let k2 := Bounds.of (kappa2 (u₁ * r₁)) (kappa2 (u₀ * r₀))
  { h := (Bounds.of r₀ r₁).times k1
    b := (k1.times D1).plus l₁
    hh := (Bounds.of r₀ r₁).square.times k2
    hb := one.times (k1.plus (D.times k2))
    bb := ((k2.times D1.square).plus (k1.times D2)).plus l₂ }

end Factors

/-- **Of `exp L`**, from the range of its value and those of the five slopes of `L`. -/
noncomputable def expForm (F : Bounds) (L : Five) : Five :=
  { h := F.times L.h
    b := F.times L.b
    hh := F.times (L.hh.plus L.h.square)
    hb := F.times (L.hb.plus (L.h.times L.b))
    bb := F.times (L.bb.plus L.b.square) }

section Hold

variable {A P u₀ u₁ v₀ v₁ u v r₀ r₁ h β ρ q₁ q₂ t₁ t₂ t₃ t₄ t₅ s₁ s₂ s₃ s₄ s₅ m₁ m₂ : ℝ} {one two l₁ l₂ : Bounds} {f g : Five}

lemma Five.Holds.both (hf : f.Holds t₁ t₂ t₃ t₄ t₅) (hg : g.Holds t₁ t₂ t₃ t₄ t₅) : (f.both g).Holds t₁ t₂ t₃ t₄ t₅ :=
  ⟨hf.1.both hg.1, hf.2.1.both hg.2.1, hf.2.2.1.both hg.2.2.1, hf.2.2.2.1.both hg.2.2.2.1, hf.2.2.2.2.both hg.2.2.2.2⟩

lemma Five.Holds.less (hf : f.Holds t₁ t₂ t₃ t₄ t₅) (hg : g.Holds s₁ s₂ s₃ s₄ s₅) : (f.less g).Holds (t₁ - s₁) (t₂ - s₂) (t₃ - s₃) (t₄ - s₄) (t₅ - s₅) :=
  ⟨hf.1.less hg.1, hf.2.1.less hg.2.1, hf.2.2.1.less hg.2.2.1, hf.2.2.2.1.less hg.2.2.2.1, hf.2.2.2.2.less hg.2.2.2.2⟩

lemma sizeSlope_holds (h0 : 0 ≤ v₀) (hβ : β ∈ Icc v₀ v₁) {s : ℝ} (hs : 0 ≤ s) : (sizeSlope v₀ v₁ s).Has (s * kappa1 (β * s)) :=
  have up : ∀ {y z : ℝ}, 0 ≤ y → y ≤ z → s * kappa1 (y * s) ≤ s * kappa1 (z * s) := fun hy h => mul_le_mul_of_nonneg_left
    (kappa1_rises.monotoneOn (mem_Ici.mpr (mul_nonneg hy hs)) (mem_Ici.mpr (mul_nonneg (hy.trans h) hs)) (mul_le_mul_of_nonneg_right h hs)) hs
  has_iff.mpr ⟨up h0 hβ.1, up (h0.trans hβ.1) hβ.2⟩

lemma sizeBend_holds (h0 : 0 ≤ v₀) (hβ : β ∈ Icc v₀ v₁) {s : ℝ} (hs : 0 ≤ s) : (sizeBend v₀ v₁ s).Has (s ^ 2 * kappa2 (β * s)) :=
  have up : ∀ {y z : ℝ}, 0 ≤ y → y ≤ z → s ^ 2 * kappa2 (z * s) ≤ s ^ 2 * kappa2 (y * s) := fun hy h => mul_le_mul_of_nonneg_left
    (kappa2_falls.antitoneOn (mem_Ici.mpr (mul_nonneg hy hs)) (mem_Ici.mpr (mul_nonneg (hy.trans h) hs)) (mul_le_mul_of_nonneg_right h hs)) (sq_nonneg s)
  has_iff.mpr ⟨up (h0.trans hβ.1) hβ.2, up h0 hβ.1⟩

lemma oneOver_holds (k : ℕ) (h0 : 0 ≤ v₀) (b0 : 0 < β) (hβ : β ∈ Icc v₀ v₁) : (oneOver v₀ v₁ k).Has (1 / β ^ k) := by
  refine ⟨EReal.coe_le_coe_iff.mpr (one_div_le_one_div_of_le (pow_pos b0 k) (pow_le_pow_left₀ b0.le hβ.2 k)), ?_⟩
  change _ ≤ (if _ then _ else _)
  split_ifs with c
  · exact le_top
  · have v0 := lt_of_le_of_ne h0 (Ne.symm c)
    exact EReal.coe_le_coe_iff.mpr (one_div_le_one_div_of_le (pow_pos v0 k) (pow_le_pow_left₀ h0 hβ.1 k))

lemma of_self (t : ℝ) : (Bounds.of t t).Has t := has_iff.mpr ⟨le_rfl, le_rfl⟩

/-- **The slope of `log ρ` lies in its range**, worked out at the two ends of the side. -/
theorem slopeBounds_holds (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (huv : u < v) (h0 : 0 ≤ v₀) (b0 : 0 < β) (hβ : β ∈ Icc v₀ v₁) :
    (slopeBounds A P v₀ v₁ u v).Has (logSlope A P u v β) := by
  rw [slopeBounds, logSlope]
  have s0 : 0 ≤ log (v / u) := by
    rcases (hA.trans hu).eq_or_lt with rfl | u0
    · simp
    · exact (log_pos ((one_lt_div u0).mpr huv)).le
  split_ifs with h1 h2 h3
  · exact of_self _
  · exact (((of_self _).plus (sizeSlope_holds h0 hβ s0)).plus (oneOver_holds 1 h0 b0 hβ)).of_eq (by rw [pow_one])
  · obtain ⟨rfl, rfl⟩ := h3
    rw [div_self (hA.trans_lt hP).ne', log_one, sub_self, add_zero]; exact of_self 0
  · exact (of_self _).plus ((sizeSlope_holds h0 hβ s0).less (sizeSlope_holds h0 hβ (log_pos ((one_lt_div (lt_of_le_of_ne hA (Ne.symm h1))).mpr hP)).le))

/-- **The second derivative of `log ρ` lies in its range.** -/
theorem bendBounds_holds (hA : 0 ≤ A) (hP : A < P) (hu : A ≤ u) (huv : u < v) (h0 : 0 ≤ v₀) (b0 : 0 < β) (hβ : β ∈ Icc v₀ v₁) :
    (bendBounds A P v₀ v₁ u v).Has (logBend A P u v β) := by
  rw [bendBounds, logBend]
  have s0 : 0 ≤ log (v / u) := by
    rcases (hA.trans hu).eq_or_lt with rfl | u0
    · simp
    · exact (log_pos ((one_lt_div u0).mpr huv)).le
  split_ifs with h1 h2 h3
  · exact of_self _
  · exact (sizeBend_holds h0 hβ s0).less (oneOver_holds 2 h0 b0 hβ)
  · obtain ⟨rfl, rfl⟩ := h3
    rw [sub_self]; exact of_self 0
  · exact (sizeBend_holds h0 hβ s0).less (sizeBend_holds h0 hβ (log_pos ((one_lt_div (lt_of_le_of_ne hA (Ne.symm h1))).mpr hP)).le)

/-- **The slopes of `ρ` itself lie in their ranges.** -/
theorem powBounds_holds (k : ℕ) (hβ : β ∈ Icc v₀ v₁) : (powBounds P v₀ v₁ k u v).Has (rhoBy k P u v β) := by
  have e : ∀ c : ℝ, (Bounds.of (min (c ^ k * exp (v₀ * c)) (c ^ k * exp (v₁ * c))) (max (c ^ k * exp (v₀ * c)) (c ^ k * exp (v₁ * c)))).Has (c ^ k * exp (β * c)) :=
    fun c => by
      have b : min (exp (v₀ * c)) (exp (v₁ * c)) ≤ exp (β * c) ∧ exp (β * c) ≤ max (exp (v₀ * c)) (exp (v₁ * c)) := by
        rcases le_total 0 c with h | h
        · exact ⟨(min_le_left _ _).trans (exp_le_exp.mpr (mul_le_mul_of_nonneg_right hβ.1 h)), (exp_le_exp.mpr (mul_le_mul_of_nonneg_right hβ.2 h)).trans (le_max_right _ _)⟩
        · exact ⟨(min_le_right _ _).trans (exp_le_exp.mpr (mul_le_mul_of_nonpos_right hβ.2 h)), (exp_le_exp.mpr (mul_le_mul_of_nonpos_right hβ.1 h)).trans (le_max_left _ _)⟩
      rw [has_iff]
      rcases le_total 0 (c ^ k) with h | h
      · rw [← mul_min_of_nonneg _ _ h, ← mul_max_of_nonneg _ _ h]
        exact ⟨mul_le_mul_of_nonneg_left b.1 h, mul_le_mul_of_nonneg_left b.2 h⟩
      · constructor
        · rcases le_max_iff.mp b.2 with l | l
          · exact (min_le_left _ _).trans (mul_le_mul_of_nonpos_left l h)
          · exact (min_le_right _ _).trans (mul_le_mul_of_nonpos_left l h)
        · rcases min_le_iff.mp b.1 with l | l
          · exact (mul_le_mul_of_nonpos_left l h).trans (le_max_left _ _)
          · exact (mul_le_mul_of_nonpos_left l h).trans (le_max_right _ _)
  exact (e _).less (e _)

variable (h0 : 0 ≤ u₀) (hh : h ∈ Icc u₀ u₁) (r0 : 0 ≤ r₀) (hr : ρ ∈ Icc r₀ r₁)
include h0 hh r0 hr

lemma hazard_mem : 0 ≤ u₀ * r₀ ∧ u₀ * r₀ ≤ h * ρ ∧ h * ρ ≤ u₁ * r₁ :=
  ⟨mul_nonneg h0 r0, mul_le_mul hh.1 hr.1 r0 (h0.trans hh.1), mul_le_mul hh.2 hr.2 (r0.trans hr.1) (h0.trans (hh.1.trans hh.2))⟩

lemma out_holds : (Bounds.of (exp (-(u₁ * r₁))) (exp (-(u₀ * r₀)))).Has (exp (-(h * ρ))) := by
  obtain ⟨_, l, m⟩ := hazard_mem h0 hh r0 hr
  exact has_iff.mpr ⟨exp_le_exp.mpr (neg_le_neg m), exp_le_exp.mpr (neg_le_neg l)⟩

lemma rest_holds : (Bounds.of (1 - u₁ * r₁) (1 - u₀ * r₀)).Has (1 - h * ρ) := by
  obtain ⟨_, l, m⟩ := hazard_mem h0 hh r0 hr
  exact has_iff.mpr ⟨by linarith, by linarith⟩

/-- **The ranges without an end hold.** -/
theorem withoutEnd_holds (h1 : one.Has q₁) (h2 : two.Has q₂) : (withoutEnd u₀ u₁ r₀ r₁ one two).Holds (ρ * exp (-(h * ρ))) (h * ρ * exp (-(h * ρ)) * q₁)
    (-ρ * (ρ * exp (-(h * ρ)))) (ρ * exp (-(h * ρ)) * q₁ * (1 - h * ρ)) (h * ρ * exp (-(h * ρ)) * (q₂ + q₁ ^ 2 * (1 - h * ρ))) := by
  have out := out_holds h0 hh r0 hr
  have rest := rest_holds h0 hh r0 hr
  obtain ⟨_, l, m⟩ := hazard_mem h0 hh r0 hr
  have byRho := (has_iff.mpr hr).times out
  have top : h * ρ * exp (-(h * ρ)) ≤ exp (-1) := by
    have k := add_one_le_exp (h * ρ - 1)
    have e : exp (h * ρ - 1) * exp (-(h * ρ)) = exp (-1) := by rw [← exp_add]; congr 1; ring
    rw [← e]; exact mul_le_mul_of_nonneg_right (by linarith) (exp_pos _).le
  have D := (has_iff.mpr ⟨l, m⟩).times out
  have byD : Bounds.Has ⟨((Bounds.of (u₀ * r₀) (u₁ * r₁)).times (Bounds.of (exp (-(u₁ * r₁))) (exp (-(u₀ * r₀))))).lo,
      min ((Bounds.of (u₀ * r₀) (u₁ * r₁)).times (Bounds.of (exp (-(u₁ * r₁))) (exp (-(u₀ * r₀))))).hi (exp (-1) : ℝ)⟩ (h * ρ * exp (-(h * ρ))) :=
    ⟨D.1, le_min D.2 (EReal.coe_le_coe_iff.mpr top)⟩
  exact ⟨byRho, byD.times h1, (has_iff.mpr ⟨neg_le_neg hr.2, neg_le_neg hr.1⟩).times byRho, (byRho.times h1).times rest, byD.times (h2.plus (h1.square.times rest))⟩

/-- **The ranges of the slopes of `κ (h ρ) + log ρ` hold.** -/
theorem endPart_holds (h1 : one.Has q₁) (h2 : two.Has q₂) : (endPart u₀ u₁ r₀ r₁ one two).Holds (ρ * kappa1 (h * ρ)) (h * ρ * kappa1 (h * ρ) * q₁ + q₁)
    (ρ ^ 2 * kappa2 (h * ρ)) (q₁ * (ρ * kappa1 (h * ρ) + h * (ρ ^ 2 * kappa2 (h * ρ))))
    (h * ρ * kappa1 (h * ρ) * (q₁ ^ 2 + q₂) + (h * ρ) ^ 2 * kappa2 (h * ρ) * q₁ ^ 2 + q₂) := by
  obtain ⟨z, l, m⟩ := hazard_mem h0 hh r0 hr
  have ρ0 := r0.trans hr.1
  have hh0 := h0.trans hh.1
  have Dk : (Bounds.of (u₁ * r₁ * kappa1 (u₁ * r₁)) (u₀ * r₀ * kappa1 (u₀ * r₀))).Has (h * ρ * kappa1 (h * ρ)) :=
    has_iff.mpr ⟨by_kappa1_falls.antitoneOn (mem_Ici.mpr (z.trans l)) (mem_Ici.mpr ((z.trans l).trans m)) m, by_kappa1_falls.antitoneOn (mem_Ici.mpr z) (mem_Ici.mpr (z.trans l)) l⟩
  have DDk : (Bounds.of ((u₀ * r₀) ^ 2 * kappa2 (u₀ * r₀)) ((u₁ * r₁) ^ 2 * kappa2 (u₁ * r₁))).Has ((h * ρ) ^ 2 * kappa2 (h * ρ)) :=
    has_iff.mpr ⟨by_kappa2_rises.monotoneOn (mem_Ici.mpr z) (mem_Ici.mpr (z.trans l)) l, by_kappa2_rises.monotoneOn (mem_Ici.mpr (z.trans l)) (mem_Ici.mpr ((z.trans l).trans m)) m⟩
  -- `ρ κ' (h ρ)` falls with `ρ` and rises with `h`
  have f1 : ∀ {h y y' : ℝ}, 0 ≤ h → 0 ≤ y → y ≤ y' → y' * kappa1 (h * y') ≤ y * kappa1 (h * y) := fun {h y y'} h0 y0 hy => by
    rcases h0.eq_or_lt with rfl | h0
    · rw [zero_mul, zero_mul, kappa1_zero]; linarith
    · have k := by_kappa1_falls.antitoneOn (mem_Ici.mpr (mul_nonneg h0.le y0)) (mem_Ici.mpr (mul_nonneg h0.le (y0.trans hy))) (mul_le_mul_of_nonneg_left hy h0.le)
      simp only [mul_assoc] at k
      exact le_of_mul_le_mul_left k h0
  have f2 : ∀ {h h' y : ℝ}, 0 ≤ h → h ≤ h' → 0 ≤ y → y * kappa1 (h * y) ≤ y * kappa1 (h' * y) := fun {h h' y} h0 hh y0 => mul_le_mul_of_nonneg_left
    (kappa1_rises.monotoneOn (mem_Ici.mpr (mul_nonneg h0 y0)) (mem_Ici.mpr (mul_nonneg (h0.trans hh) y0)) (mul_le_mul_of_nonneg_right hh y0)) y0
  -- and `ρ ^ 2 κ'' (h ρ)` the other way round
  have g1 : ∀ {h y y' : ℝ}, 0 ≤ h → 0 ≤ y → y ≤ y' → y ^ 2 * kappa2 (h * y) ≤ y' ^ 2 * kappa2 (h * y') := fun {h y y'} h0 y0 hy => by
    rcases h0.eq_or_lt with rfl | h0
    · rw [zero_mul, zero_mul, kappa2_zero]; exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ y0 hy 2) (by norm_num)
    · have k := by_kappa2_rises.monotoneOn (mem_Ici.mpr (mul_nonneg h0.le y0)) (mem_Ici.mpr (mul_nonneg h0.le (y0.trans hy))) (mul_le_mul_of_nonneg_left hy h0.le)
      simp only [mul_pow, mul_assoc] at k
      exact le_of_mul_le_mul_left k (pow_pos h0 2)
  have g2 : ∀ {h h' y : ℝ}, 0 ≤ h → h ≤ h' → 0 ≤ y → y ^ 2 * kappa2 (h' * y) ≤ y ^ 2 * kappa2 (h * y) := fun {h h' y} h0 hh y0 => mul_le_mul_of_nonneg_left
    (kappa2_falls.antitoneOn (mem_Ici.mpr (mul_nonneg h0 y0)) (mem_Ici.mpr (mul_nonneg (h0.trans hh) y0)) (mul_le_mul_of_nonneg_right hh y0)) (sq_nonneg y)
  have byH : (Bounds.of (r₁ * kappa1 (u₀ * r₁)) (r₀ * kappa1 (u₁ * r₀))).Has (ρ * kappa1 (h * ρ)) :=
    has_iff.mpr ⟨(f1 h0 ρ0 hr.2).trans (f2 h0 hh.1 ρ0), (f2 hh0 hh.2 ρ0).trans (f1 (hh0.trans hh.2) r0 hr.1)⟩
  have byHH : (Bounds.of (r₀ ^ 2 * kappa2 (u₁ * r₀)) (r₁ ^ 2 * kappa2 (u₀ * r₁))).Has (ρ ^ 2 * kappa2 (h * ρ)) :=
    has_iff.mpr ⟨(g1 (hh0.trans hh.2) r0 hr.1).trans (g2 hh0 hh.2 ρ0), (g2 h0 hh.1 ρ0).trans (g1 h0 ρ0 hr.2)⟩
  exact ⟨byH, (Dk.times h1).plus h1, byHH, h1.times (byH.plus ((has_iff.mpr hh).times byHH)), ((Dk.times (h1.square.plus h2)).plus (DDk.times h1.square)).plus h2⟩

/-- **The ranges by `ρ` itself hold, without an end.** -/
theorem withoutEndByRho_holds (h1 : one.Has q₁) (h2 : two.Has q₂) : (withoutEndByRho u₀ u₁ r₀ r₁ one two).Holds (ρ * exp (-(h * ρ))) (h * q₁ * exp (-(h * ρ)))
    (-(ρ ^ 2) * exp (-(h * ρ))) (q₁ * exp (-(h * ρ)) * (1 - h * ρ)) ((h * q₂ - (h * q₁) ^ 2) * exp (-(h * ρ))) := by
  have out := out_holds h0 hh r0 hr
  have H := has_iff.mpr hh
  exact ⟨(has_iff.mpr hr).times out, (H.times h1).times out,
    (has_iff.mpr ⟨neg_le_neg (pow_le_pow_left₀ (r0.trans hr.1) hr.2 2), neg_le_neg (pow_le_pow_left₀ r0 hr.1 2)⟩).times out, (h1.times out).times (rest_holds h0 hh r0 hr),
    ((H.times h2).less (H.times h1).square).times out⟩

/-- **The ranges by `ρ` itself hold, with an end.** -/
theorem endPartByRho_holds (h1 : one.Has q₁) (h2 : two.Has q₂) (h3 : l₁.Has m₁) (h4 : l₂.Has m₂) : (endPartByRho u₀ u₁ r₀ r₁ one two l₁ l₂).Holds (ρ * kappa1 (h * ρ))
    (kappa1 (h * ρ) * (h * q₁) + m₁) (ρ ^ 2 * kappa2 (h * ρ)) (q₁ * (kappa1 (h * ρ) + h * ρ * kappa2 (h * ρ)))
    (kappa2 (h * ρ) * (h * q₁) ^ 2 + kappa1 (h * ρ) * (h * q₂) + m₂) := by
  obtain ⟨z, l, m⟩ := hazard_mem h0 hh r0 hr
  have H := has_iff.mpr hh
  have k1 : (Bounds.of (kappa1 (u₀ * r₀)) (kappa1 (u₁ * r₁))).Has (kappa1 (h * ρ)) :=
    has_iff.mpr ⟨kappa1_rises.monotoneOn (mem_Ici.mpr z) (mem_Ici.mpr (z.trans l)) l, kappa1_rises.monotoneOn (mem_Ici.mpr (z.trans l)) (mem_Ici.mpr ((z.trans l).trans m)) m⟩
  have k2 : (Bounds.of (kappa2 (u₁ * r₁)) (kappa2 (u₀ * r₀))).Has (kappa2 (h * ρ)) :=
    has_iff.mpr ⟨kappa2_falls.antitoneOn (mem_Ici.mpr (z.trans l)) (mem_Ici.mpr ((z.trans l).trans m)) m, kappa2_falls.antitoneOn (mem_Ici.mpr z) (mem_Ici.mpr (z.trans l)) l⟩
  exact ⟨(has_iff.mpr hr).times k1, (k1.times (H.times h1)).plus h3, (has_iff.mpr hr).square.times k2, h1.times (k1.plus ((has_iff.mpr ⟨l, m⟩).times k2)),
    ((k2.times (H.times h1).square).plus (k1.times (H.times h2))).plus h4⟩

end Hold

/-- **The ranges of the slopes of `exp L` hold.** -/
theorem expForm_holds {F : Bounds} {L : Five} {f t₁ t₂ t₃ t₄ t₅ : ℝ} (hf : F.Has f) (hL : L.Holds t₁ t₂ t₃ t₄ t₅) :
    (expForm F L).Holds (f * t₁) (f * t₂) (f * (t₃ + t₁ ^ 2)) (f * (t₄ + t₁ * t₂)) (f * (t₅ + t₂ ^ 2)) := by
  obtain ⟨l1, l2, l3, l4, l5⟩ := hL
  exact ⟨hf.times l1, hf.times l2, hf.times (l3.plus l1.square), hf.times (l4.plus (l1.times l2)), hf.times (l5.plus l2.square)⟩

end Surpyval.MeasureWindowBendsRules

#print axioms Surpyval.MeasureWindowBendsRules.Bounds.Has.times
#print axioms Surpyval.MeasureWindowBendsRules.Bounds.Has.plus
#print axioms Surpyval.MeasureWindowBendsRules.Bounds.Has.less
#print axioms Surpyval.MeasureWindowBendsRules.Bounds.Has.square
#print axioms Surpyval.MeasureWindowBendsRules.Bounds.Has.sumOf
#print axioms Surpyval.MeasureWindowBendsRules.slopeBounds_holds
#print axioms Surpyval.MeasureWindowBendsRules.bendBounds_holds
#print axioms Surpyval.MeasureWindowBendsRules.powBounds_holds
#print axioms Surpyval.MeasureWindowBendsRules.withoutEnd_holds
#print axioms Surpyval.MeasureWindowBendsRules.endPart_holds
#print axioms Surpyval.MeasureWindowBendsRules.withoutEndByRho_holds
#print axioms Surpyval.MeasureWindowBendsRules.endPartByRho_holds
#print axioms Surpyval.MeasureWindowBendsRules.expForm_holds
