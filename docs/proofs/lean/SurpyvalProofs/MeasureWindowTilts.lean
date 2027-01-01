import SurpyvalProofs.MeasureWindowCorners

/-!
# The tilts, and the best answer by least squares among laws whose limits are known

What the laws of Theorem 35, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MSE"`) share. A plotted point `i` has an age `x i`, a
weight `w i` above 0, a plotted chance `p i` from 0 to 1, and a window `(a i, b i]` with `a i < x i < b i`. Here `a i` can be minus infinity (`⊥`) and `b i` infinity (`⊤`),
but not both for one point (`Points`). The points are numbered by any finite set. The chance at `i` of a law `F` is given the window,
`(F (x i) - F (a i)) / (F (b i) - F (a i))` with `F ⊥ = 0` and `F ⊤ = 1` (`given`), and the measure is `Σ w i (given i - p i) ^ 2` (`squares`), to be made small.

* `tilt` is the tilt of the page, for the three kinds of window, and `IsLimitLaw` lists the limit laws: the steps, with 0 everywhere and 1 everywhere, and the tilts.
* `window_tilt_falls`: the tilt's chance at a point falls as `k` rises, strictly if the window has two ends (`tilt_falls_strictly`). It tends to 1 as `k` goes to minus infinity and
  to 0 as `k` goes to infinity (`tilt_to_one`, `tilt_to_zero`). `tilt_between`: over a range of `k`, which can go to one of the infinities or both, it lies between its values
  at the two ends.
* `least_iff_of_closure`, `lowest_of_closure`, `none_of_closure`: for any family with chances from 0 to 1 whose limits are its members and the laws of some list, there is a
  best answer if and only if some member is no worse than every law of the list; of the members and the list one is always the lowest; and a law of the list that is better than every member leaves no
  best answer. That the steps and the tilts are such a list for the four families of part 3 is in `MeasureWindowNormal.lean` and `MeasureWindowLogistic.lean`.
* `steps_by_means`: of all steps one is the lowest that is at the age of a point and has the mean of the plotted chances there.
* `least_of_ranges` (the paragraph "For the laws of part 3" after Theorem 36): if ranges cover the line of all `k`, over each of which the sum of the squares of the distances
  from the plotted chances to the ranges of the tilt's chances is no less than the sum of squares of some member, and that member is no worse than the best step at each age,
  there is a best answer.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowTilts

open MeasureWindowSquares (off step off_continuous)
open MeasureWindowCorners (rangeBound range_bound)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The tilts -/

/-- The tilt `k`: the chance of failure by the age `x` given the window `(a, b]`, of a density that goes as `e ^ (k x)` inside the window. With two ends it is
`(e ^ (k (x - a)) - 1) / (e ^ (k (b - a)) - 1)`, and `(x - a) / (b - a)` for `k = 0`; without an end `1 - e ^ (k (x - a))` for `k < 0` and else 0, as the density then has
no bound on what lies further on; without a start `e ^ (k (x - b))` for `k > 0` and else 1. (The last line is for windows that no point has.) -/
noncomputable def tilt (k : ℝ) : EReal → ℝ → EReal → ℝ
  | (a : ℝ), x, (b : ℝ) => if k = 0 then (x - a) / (b - a) else (exp (k * (x - a)) - 1) / (exp (k * (b - a)) - 1)
  | (a : ℝ), x, ⊤ => if k < 0 then 1 - exp (k * (x - a)) else 0
  | ⊥, x, (b : ℝ) => if 0 < k then exp (k * (x - b)) else 1
  | _, _, _ => 0

section One

variable {k k' a b x : ℝ}

lemma tilt_coe (k a x b : ℝ) : tilt k a x b = if k = 0 then (x - a) / (b - a) else (exp (k * (x - a)) - 1) / (exp (k * (b - a)) - 1) := rfl
lemma tilt_top (k a x : ℝ) : tilt k a x ⊤ = if k < 0 then 1 - exp (k * (x - a)) else 0 := rfl
lemma tilt_bot (k x b : ℝ) : tilt k ⊥ x b = if 0 < k then exp (k * (x - b)) else 1 := rfl

/-- The integral of `e ^ (k y)` from 0 to `v`. -/
noncomputable def grown (k v : ℝ) : ℝ := ∫ y in (0 : ℝ)..v, exp (k * y)

lemma grown_pos {v : ℝ} (hv : 0 < v) : 0 < grown k v :=
  intervalIntegral.intervalIntegral_pos_of_pos_on ((by fun_prop : Continuous fun y => exp (k * y)).intervalIntegrable _ _) (fun y _ => exp_pos _) hv

lemma grown_zero (v : ℝ) : grown 0 v = v := by simp [grown]

lemma grown_eq (hk : k ≠ 0) (v : ℝ) : grown k v = (exp (k * v) - 1) / k := by
  have d : ∀ y ∈ uIcc 0 v, HasDerivAt (fun y => exp (k * y) / k) (exp (k * y)) y := fun y _ => by
    refine (((hasDerivAt_id' y).const_mul k).exp.div_const k).congr_deriv ?_
    field_simp
  rw [grown, intervalIntegral.integral_eq_sub_of_hasDerivAt d ((by fun_prop : Continuous fun y => exp (k * y)).intervalIntegrable _ _)]
  simp; ring

lemma grown_strictMono {v : ℝ} (hv : 0 < v) : StrictMono fun k => grown k v := fun k k' h => by
  have c : ∀ k : ℝ, Continuous fun y => exp (k * y) := fun k => by fun_prop
  refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt hv (c k).continuousOn (c k').continuousOn
    (fun y hy => exp_le_exp.mpr (mul_le_mul_of_nonneg_right h.le hy.1.le)) ⟨v, right_mem_Icc.mpr hv.le, exp_lt_exp.mpr (mul_lt_mul_of_pos_right h hv)⟩

/-- A tilt with two ends by the part before the age and the part after it. -/
lemma tilt_parts (ha : a < x) (hb : x < b) : tilt k a x b = grown (-k) (x - a) / (grown (-k) (x - a) + grown k (b - x)) := by
  rw [tilt_coe]
  split_ifs with h
  · subst h; rw [neg_zero, grown_zero, grown_zero]; congr 1; ring
  · rw [grown_eq (neg_ne_zero.mpr h), grown_eq h]
    have e1 : exp (-k * (x - a)) = (exp (k * (x - a)))⁻¹ := by rw [← exp_neg]; congr 1; ring
    have e2 : exp (k * (b - a)) = exp (k * (x - a)) * exp (k * (b - x)) := by rw [← exp_add]; congr 1; ring
    have n1 : exp (k * (x - a)) * exp (k * (b - x)) - 1 ≠ 0 := by
      rw [← e2, sub_ne_zero, Ne, exp_eq_one_iff]; exact mul_ne_zero h (by linarith)
    rw [e1, e2]
    have h0 := (exp_pos (k * (x - a))).ne'
    have e3 : ((exp (k * (x - a)))⁻¹ - 1) / -k + (exp (k * (b - x)) - 1) / k = (exp (k * (x - a)) * exp (k * (b - x)) - 1) / (k * exp (k * (x - a))) := by
      field_simp; ring
    rw [e3]
    field_simp
    ring

/-- The tilt of the ages turned round. -/
lemma tilt_turned (k : ℝ) {a b : EReal} {x : ℝ} (ha : a < x) (hb : (x : EReal) < b) (he : a ≠ ⊥ ∨ b ≠ ⊤) : tilt k a x b = 1 - tilt (-k) (-b) (-x) (-a) := by
  induction a with
  | top => simp at ha
  | bot =>
    induction b with
    | bot => simp at hb
    | top => simp at he
    | coe b =>
      rw [EReal.neg_bot, ← EReal.coe_neg, tilt_bot, tilt_top]
      simp only [neg_lt_zero]
      split_ifs
      · rw [sub_sub_cancel]; congr 1; ring
      · simp
  | coe a =>
    induction b with
    | bot => simp at hb
    | top =>
      rw [EReal.neg_top, ← EReal.coe_neg, tilt_bot, tilt_top]
      simp only [Left.neg_pos_iff]
      split_ifs
      · congr 2; ring
      · simp
    | coe b =>
      have ha := EReal.coe_lt_coe_iff.mp ha
      have hb := EReal.coe_lt_coe_iff.mp hb
      rw [← EReal.coe_neg, ← EReal.coe_neg, tilt_parts ha hb, tilt_parts (neg_lt_neg hb) (neg_lt_neg ha), neg_neg, show -x - -b = b - x by ring, show -a - -x = x - a by ring]
      have h1 := grown_pos (k := -k) (sub_pos.mpr ha)
      have h2 := grown_pos (k := k) (sub_pos.mpr hb)
      field_simp
      ring

/-- With two ends the chance falls strictly as `k` rises. -/
theorem tilt_falls_strictly (ha : a < x) (hb : x < b) : StrictAnti fun k => tilt k a x b := fun k k' h => by
  simp only [tilt_parts ha hb]
  have h1 := grown_pos (k := -k') (sub_pos.mpr ha)
  have h2 := grown_pos (k := k) (sub_pos.mpr hb)
  have h3 : grown (-k') (x - a) < grown (-k) (x - a) := grown_strictMono (sub_pos.mpr ha) (neg_lt_neg h)
  have h4 : grown k (b - x) < grown k' (b - x) := grown_strictMono (sub_pos.mpr hb) h
  rw [div_lt_div_iff₀ (by linarith) (by linarith)]
  nlinarith

end One

section Any

variable {a b : EReal} {x : ℝ} (ha : a < x) (hb : (x : EReal) < b) (he : a ≠ ⊥ ∨ b ≠ ⊤)
include ha hb he

/-- **The tilt's chance falls as `k` rises**, for a window of any of the three kinds. (Without an end it is 0 from `k = 0` on, and without a start 1 up to `k = 0`.) -/
theorem window_tilt_falls : Antitone fun k => tilt k a x b := by
  have top : ∀ a x : ℝ, a < x → Antitone fun k => tilt k a x ⊤ := fun a x ha k k' h => by
    simp only [tilt_top]
    split_ifs with h1 h2 h2
    · have := exp_le_exp.mpr (mul_le_mul_of_nonneg_right h (sub_pos.mpr ha).le); linarith
    · exact absurd (h.trans_lt h1) h2
    · have : exp (k * (x - a)) ≤ 1 := exp_le_one_iff.mpr (mul_nonpos_of_nonpos_of_nonneg h2.le (sub_pos.mpr ha).le); linarith
    · exact le_rfl
  induction a with
  | top => simp at ha
  | bot =>
    induction b with
    | bot => simp at hb
    | top => simp at he
    | coe b =>
      intro k k' h
      have := top (-b) (-x) (neg_lt_neg (EReal.coe_lt_coe_iff.mp hb)) (neg_le_neg h)
      simp only [tilt_turned _ ha hb he, EReal.neg_bot, EReal.coe_neg] at this ⊢
      linarith
  | coe a =>
    induction b with
    | bot => simp at hb
    | top => exact top a x (EReal.coe_lt_coe_iff.mp ha)
    | coe b => exact (tilt_falls_strictly (EReal.coe_lt_coe_iff.mp ha) (EReal.coe_lt_coe_iff.mp hb)).antitone

lemma tilt_mem (k : ℝ) : tilt k a x b ∈ Icc (0 : ℝ) 1 := by
  have top : ∀ (k a x : ℝ), a < x → tilt k a x ⊤ ∈ Icc (0 : ℝ) 1 := fun k a x ha => by
    rw [tilt_top]
    split_ifs with h
    · have h1 : exp (k * (x - a)) ≤ 1 := exp_le_one_iff.mpr (mul_nonpos_of_nonpos_of_nonneg h.le (sub_pos.mpr ha).le)
      exact ⟨by linarith, by linarith [exp_pos (k * (x - a))]⟩
    · norm_num
  induction a with
  | top => simp at ha
  | bot =>
    induction b with
    | bot => simp at hb
    | top => simp at he
    | coe b =>
      have := top (-k) (-b) (-x) (neg_lt_neg (EReal.coe_lt_coe_iff.mp hb))
      rw [tilt_turned _ ha hb he, EReal.neg_bot, ← EReal.coe_neg]
      exact ⟨by linarith [this.2], by linarith [this.1]⟩
  | coe a =>
    induction b with
    | bot => simp at hb
    | top => exact top k a x (EReal.coe_lt_coe_iff.mp ha)
    | coe b =>
      have h1 := grown_pos (k := -k) (sub_pos.mpr (EReal.coe_lt_coe_iff.mp ha))
      have h2 := grown_pos (k := k) (sub_pos.mpr (EReal.coe_lt_coe_iff.mp hb))
      rw [tilt_parts (EReal.coe_lt_coe_iff.mp ha) (EReal.coe_lt_coe_iff.mp hb)]
      exact ⟨by positivity, (div_le_one (by linarith)).mpr (by linarith)⟩

/-- It goes to 0 as `k` goes to infinity. -/
theorem tilt_to_zero : Tendsto (fun k => tilt k a x b) atTop (𝓝 0) := by
  have up : ∀ c : ℝ, c < 0 → Tendsto (fun k : ℝ => exp (k * c)) atTop (𝓝 0) := fun c hc => tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg hc)
  induction b with
  | bot => simp at hb
  | top =>
    have ha' := he.resolve_right (by simp)
    lift a to ℝ using ⟨ne_top_of_lt ha, ha'⟩
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_ge_atTop 0] with k hk
    rw [tilt_top, ite_eq_right (not_lt.mpr hk)]
  | coe b =>
    have hb' := EReal.coe_lt_coe_iff.mp hb
    refine squeeze_zero' (Eventually.of_forall fun k => (tilt_mem ha hb he k).1) ?_ (up (x - b) (by linarith))
    filter_upwards [eventually_gt_atTop 0] with k hk
    induction a with
    | top => simp at ha
    | bot => rw [tilt_bot, ite_eq_left hk]
    | coe a =>
      have ha' := EReal.coe_lt_coe_iff.mp ha
      have h1 : 1 < exp (k * (b - a)) := one_lt_exp_iff.mpr (mul_pos hk (by linarith))
      rw [tilt_coe, ite_eq_right hk.ne', div_le_iff₀ (by linarith), mul_sub (exp _), ← exp_add, mul_one, show k * (x - b) + k * (b - a) = k * (x - a) by ring]
      have : exp (k * (x - b)) ≤ 1 := exp_le_one_iff.mpr (mul_nonpos_of_nonneg_of_nonpos hk.le (by linarith))
      linarith

/-- And to 1 as `k` goes to minus infinity. -/
theorem tilt_to_one : Tendsto (fun k => tilt k a x b) atBot (𝓝 1) := by
  have t := ((tilt_to_zero (a := -b) (b := -a) (x := -x) (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr hb)
    (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr ha) (by rcases he with h | h <;> simp [h])).comp tendsto_neg_atBot_atTop).const_sub 1
  rw [sub_zero] at t
  exact t.congr fun k => (tilt_turned k ha hb he).symm

end Any

/-- The tilt with `k` from minus infinity to infinity: 1 and 0 at the two ends, to which it tends there. -/
noncomputable def tiltTo (k : EReal) (a : EReal) (x : ℝ) (b : EReal) : ℝ :=
  match k with
  | ⊥ => 1
  | ⊤ => 0
  | (k : ℝ) => tilt k a x b

/-- **Over a range of `k` the chance lies between its values at the two ends.** The range can go to minus infinity or to infinity. -/
theorem tilt_between {a b : EReal} {x : ℝ} (ha : a < x) (hb : (x : EReal) < b) (he : a ≠ ⊥ ∨ b ≠ ⊤) {k : ℝ} {k0 k1 : EReal} (h0 : k0 ≤ k) (h1 : k ≤ k1) :
    tiltTo k1 a x b ≤ tilt k a x b ∧ tilt k a x b ≤ tiltTo k0 a x b := by
  have m := tilt_mem ha hb he k
  constructor
  · induction k1 with
    | bot => simp at h1
    | top => exact m.1
    | coe k1 => exact window_tilt_falls ha hb he (EReal.coe_le_coe_iff.mp h1)
  · induction k0 with
    | bot => exact m.2
    | top => simp at h0
    | coe k0 => exact window_tilt_falls ha hb he (EReal.coe_le_coe_iff.mp h0)

/-! ## The points, and the limit laws -/

variable {ι : Type*} [Fintype ι]

/-- What the plotted points are: the weight `w i`, the plotted chance `p i`, and the age `x i`, inside its window `(a i, b i]` and before the end of it. A point without a
start has `a i = ⊥`, minus infinity, and one without an end `b i = ⊤`, infinity. Each point has the one or the other. Nothing is asked of their order, and points can
share an age. -/
structure Points (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : Prop where
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1
  after : ∀ i, a i < x i
  before : ∀ i, (x i : EReal) < b i
  ends : ∀ i, a i ≠ ⊥ ∨ b i ≠ ⊤

/-- **The limit laws of Theorem 35, part 3**, by their chances at the points.

* `zero` and `one`: 0 at every age, and 1 at every age (the step at an age after all of them, or before);
* `step`: 0 before an age `t`, one number `q` from 0 to 1 at it, and 1 after it;
* `tilt`: the tilt `k`, `-∞ < k < ∞`, one `k` for all points. -/
inductive IsLimitLaw (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : (ι → ℝ) → Prop
  | zero : IsLimitLaw a x b fun _ => 0
  | one : IsLimitLaw a x b fun _ => 1
  | step (t : ℝ) {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1) : IsLimitLaw a x b fun i => step t q (x i)
  | tilt (k : ℝ) : IsLimitLaw a x b fun i => tilt k (a i) (x i) (b i)

/-! ## A family of laws, and its best answer -/

/-- A chance of failure by an age, and by an end of a window: 0 by minus infinity, 1 by infinity. -/
noncomputable def upTo (F : ℝ → ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (y : ℝ) => F y

/-- The chance of failure by the age `x` given the window `(a, b]`: `(F x - F a) / (F b - F a)`. -/
noncomputable def given (F : ℝ → ℝ) (a : EReal) (x : ℝ) (b : EReal) : ℝ := (F x - upTo F a) / (upTo F b - upTo F a)

/-- The chances at the points, each given its window, of the member `θ` of the family `G`. -/
noncomputable def chances (G : ℝ × ℝ → ℝ → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) (θ : ℝ × ℝ) : ι → ℝ := fun i => given (G θ) (a i) (x i) (b i)

/-- The measure `S (θ)`, to be made small: the sum of the squares of the distances of the chances from the plotted ones. -/
noncomputable def squares (G : ℝ × ℝ → ℝ → ℝ) (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) (θ : ℝ × ℝ) : ℝ :=
  ∑ i, w i * (given (G θ) (a i) (x i) (b i) - p i) ^ 2

/-- A best answer: no member has a smaller sum of squares. The parameters range over `D`. -/
def IsLeast (D : Set (ℝ × ℝ)) (G : ℝ × ℝ → ℝ → ℝ) (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) (θ : ℝ × ℝ) : Prop :=
  θ ∈ D ∧ ∀ θ' ∈ D, squares G w p a x b θ ≤ squares G w p a x b θ'

/-- The members of the family, by their chances at the points. -/
def members (D : Set (ℝ × ℝ)) (G : ℝ × ℝ → ℝ → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : Set (ι → ℝ) := {F | ∃ θ ∈ D, F = chances G a x b θ}

section Abstract

variable {D : Set (ℝ × ℝ)} {G : ℝ × ℝ → ℝ → ℝ} {w p x : ι → ℝ} {a b : ι → EReal} {Λ : Set (ι → ℝ)}

/-- Of the members and the limit laws together one is always the lowest. -/
theorem lowest_of_closure (hc : closure (members D G a x b) = members D G a x b ∪ Λ) (h01 : members D G a x b ⊆ Icc 0 1) (hD : D.Nonempty) :
    ∃ L ∈ members D G a x b ∪ Λ, ∀ L' ∈ members D G a x b ∪ Λ, off w p L ≤ off w p L' := by
  have cpt : IsCompact (closure (members D G a x b)) := isCompact_Icc.of_isClosed_subset isClosed_closure (closure_minimal h01 isClosed_Icc)
  obtain ⟨θ, hθ⟩ := hD
  obtain ⟨v, hv, hmin⟩ := cpt.exists_isMinOn ⟨_, subset_closure ⟨θ, hθ, rfl⟩⟩ (off_continuous (w := w) (p := p)).continuousOn
  rw [hc] at hv hmin
  exact ⟨v, hv, fun L' h => hmin h⟩

/-- There is a best answer if and only if some member is no worse than every limit law. -/
theorem least_iff_of_closure (hc : closure (members D G a x b) = members D G a x b ∪ Λ) (h01 : members D G a x b ⊆ Icc 0 1) :
    (∃ θ, IsLeast D G w p a x b θ) ↔ ∃ θ ∈ D, ∀ L ∈ Λ, squares G w p a x b θ ≤ off w p L := by
  constructor
  · rintro ⟨θ, hθ, h⟩
    refine ⟨θ, hθ, fun L hL => ?_⟩
    have cl : IsClosed {F | squares G w p a x b θ ≤ off w p F} := isClosed_le continuous_const off_continuous
    exact closure_minimal (s := members D G a x b) (by rintro _ ⟨θ', h', rfl⟩; exact h θ' h') cl (hc ▸ Or.inr hL)
  · rintro ⟨θ, hθ, h⟩
    obtain ⟨L, hL, low⟩ := lowest_of_closure (w := w) (p := p) hc h01 ⟨θ, hθ⟩
    have low' : ∀ θ' ∈ D, off w p L ≤ squares G w p a x b θ' := fun θ' h' => low _ (Or.inl ⟨θ', h', rfl⟩)
    rcases hL with ⟨θ₀, h₀, rfl⟩ | hL
    · exact ⟨θ₀, h₀, low'⟩
    · exact ⟨θ, hθ, fun θ' h' => (h L hL).trans (low' θ' h')⟩

/-- One limit law that is better than every member leaves no best answer. -/
theorem none_of_closure (hc : closure (members D G a x b) = members D G a x b ∪ Λ) (h01 : members D G a x b ⊆ Icc 0 1) {L : ι → ℝ} (hL : L ∈ Λ)
    (h : ∀ θ ∈ D, off w p L < squares G w p a x b θ) : ¬∃ θ, IsLeast D G w p a x b θ := by
  rw [least_iff_of_closure hc h01]
  rintro ⟨θ, hθ, k⟩
  exact absurd (k L hL) (not_le.mpr (h θ hθ))

end Abstract

/-! ## The best step -/

section Steps

variable {w p x : ι → ℝ}

open Classical in
/-- The mean of the plotted chances at the age `t`, by the weights. -/
noncomputable def meanAt (w p x : ι → ℝ) (t : ℝ) : ℝ := (∑ i with x i = t, w i * p i) / ∑ i with x i = t, w i

lemma meanAt_mem (hw : ∀ i, 0 < w i) (hp : ∀ i, p i ∈ Icc (0 : ℝ) 1) (t : ℝ) : meanAt w p x t ∈ Icc (0 : ℝ) 1 := by
  classical
  have h1 : 0 ≤ ∑ i with x i = t, w i := Finset.sum_nonneg fun i _ => (hw i).le
  refine ⟨div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (hw i).le (hp i).1) h1, div_le_one_of_le₀ (Finset.sum_le_sum fun i _ => ?_) h1⟩
  exact mul_le_of_le_one_right (hw i).le (hp i).2

/-- Of the steps at an age the one with the mean of the plotted chances there is the lowest. -/
theorem mean_lowest (hw : ∀ i, 0 < w i) (j : ι) (q : ℝ) :
    off w p (fun i => step (x j) (meanAt w p x (x j)) (x i)) ≤ off w p fun i => step (x j) q (x i) := by
  classical
  set t := x j
  set μ := meanAt w p x t with hμ
  have hW : 0 < ∑ i with x i = t, w i := Finset.sum_pos (fun i _ => hw i) ⟨j, by simp [t]⟩
  have e : ∑ i with x i = t, w i * p i = μ * ∑ i with x i = t, w i := by rw [hμ, meanAt]; field_simp
  have d : off w p (fun i => step t q (x i)) - off w p (fun i => step t μ (x i)) = ∑ i with x i = t, w i * ((q - p i) ^ 2 - (μ - p i) ^ 2) := by
    rw [off, off, ← Finset.sum_sub_distrib, Finset.sum_filter]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h : x i = t
    · simp only [step, h, lt_irrefl, ite_true, ite_false]; ring
    · simp only [step, h, ite_false]; ring
  have s : ∑ i with x i = t, w i * ((q - p i) ^ 2 - (μ - p i) ^ 2) = (q - μ) ^ 2 * ∑ i with x i = t, w i := by
    have : ∀ i, w i * ((q - p i) ^ 2 - (μ - p i) ^ 2) = (q ^ 2 - μ ^ 2) * w i - 2 * (q - μ) * (w i * p i) := fun i => by ring
    simp only [this]
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, e]; ring
  have := mul_nonneg (sq_nonneg (q - μ)) hW.le
  linarith

/-- **Of all steps, with 0 everywhere and 1 everywhere, one is the lowest that is at an age of a point and has the mean of the plotted chances there.** So finitely many have
to be looked at. -/
theorem steps_by_means [Nonempty ι] (hw : ∀ i, 0 < w i) {s : ℝ} (h : ∀ j, s ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) :
    s ≤ off w p (fun _ => 0) ∧ s ≤ off w p (fun _ => 1) ∧ ∀ t q, s ≤ off w p fun i => step t q (x i) := by
  classical
  have at_age : ∀ j q, s ≤ off w p fun i => step (x j) q (x i) := fun j q => (h j).trans (mean_lowest hw j q)
  have zero : s ≤ off w p (fun _ => 0) := by
    obtain ⟨j, hj⟩ := Finite.exists_max x
    convert at_age j 0 using 2; ext i
    rcases (hj i).lt_or_eq with h1 | h1 <;> simp [step, h1]
  have one : s ≤ off w p (fun _ => 1) := by
    obtain ⟨j, hj⟩ := Finite.exists_min x
    convert at_age j 1 using 2; ext i
    simp [step, (hj i).not_gt]
  refine ⟨zero, one, fun t q => ?_⟩
  by_cases h0 : ∃ j, x j = t
  · obtain ⟨j, rfl⟩ := h0; exact at_age j q
  push Not at h0
  by_cases h1 : ∃ j, t < x j
  · obtain ⟨j, hj, hmin⟩ := (Finset.univ.filter fun j => t < x j).exists_min_image x (h1.imp fun j hj => by simpa using hj)
    have hj : t < x j := by simpa using hj
    convert at_age j 1 using 2; ext i
    rcases lt_or_gt_of_ne (h0 i) with h2 | h2
    · simp [step, h2, h2.trans hj]
    · have h3 : x j ≤ x i := hmin i (by simpa using h2)
      simp [step, h2.not_gt, h2.ne', h3.not_gt]
  · push Not at h1
    convert zero using 2; ext i
    simp [step, lt_of_le_of_ne (h1 i) (h0 i)]

end Steps

/-! ## That there is a best answer, by ranges of the tilts -/

section Ranges

variable {D : Set (ℝ × ℝ)} {G : ℝ × ℝ → ℝ → ℝ} {w p x : ι → ℝ} {a b : ι → EReal}

/-- The sum of the squares of the distances from the plotted chances to the ranges of the tilt's chances over `k0 ≤ k ≤ k1`. -/
noncomputable def tiltBound (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) (k0 k1 : EReal) : ℝ :=
  rangeBound w p (fun i => tiltTo k1 (a i) (x i) (b i)) fun i => tiltTo k0 (a i) (x i) (b i)

/-- No tilt with a `k` in the range has a smaller sum of squares. -/
theorem tilt_bound (hs : Points w p a x b) {k : ℝ} {k0 k1 : EReal} (h0 : k0 ≤ k) (h1 : k ≤ k1) :
    tiltBound w p a x b k0 k1 ≤ off w p fun i => tilt k (a i) (x i) (b i) :=
  range_bound hs.weight fun i => tilt_between (hs.after i) (hs.before i) (hs.ends i) h0 h1

/-- **There is a best answer** if some member is no worse than the step at each age with the mean of the plotted chances there, and the line of all `k` is covered by ranges
over each of which the sum of squares is, by the ends of the range, no less than that of the member. (The windows `a'`, `b'` and the ages `x'` of the limit laws are those of the
members, or for a law of the log of the age their logs.) -/
theorem least_of_ranges {a' b' : ι → EReal} {x' : ι → ℝ} (hc : closure (members D G a' x' b') = members D G a' x' b' ∪ {L | IsLimitLaw a x b L})
    (h01 : members D G a' x' b' ⊆ Icc 0 1) (hs : Points w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ D) {κ : Type*} {k0 k1 : κ → EReal}
    (cover : ∀ k : ℝ, ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j) (far : ∀ j, squares G w p a' x' b' θ ≤ tiltBound w p a x b (k0 j) (k1 j))
    (steps : ∀ j, squares G w p a' x' b' θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast D G w p a' x' b' θ := by
  rcases isEmpty_or_nonempty ι with h | h
  · exact ⟨θ, hθ, fun θ' _ => by simp [squares]⟩
  rw [least_iff_of_closure hc h01]
  obtain ⟨h0, h1, h2⟩ := steps_by_means hs.weight steps
  refine ⟨θ, hθ, fun L hL => ?_⟩
  cases hL with
  | zero => exact h0
  | one => exact h1
  | step t hq => exact h2 t _
  | tilt k =>
    obtain ⟨j, h3, h4⟩ := cover k
    exact (far j).trans (tilt_bound hs h3 h4)

end Ranges

end Surpyval.MeasureWindowTilts

#print axioms Surpyval.MeasureWindowTilts.window_tilt_falls
#print axioms Surpyval.MeasureWindowTilts.tilt_falls_strictly
#print axioms Surpyval.MeasureWindowTilts.tilt_to_zero
#print axioms Surpyval.MeasureWindowTilts.tilt_to_one
#print axioms Surpyval.MeasureWindowTilts.tilt_between
#print axioms Surpyval.MeasureWindowTilts.lowest_of_closure
#print axioms Surpyval.MeasureWindowTilts.least_iff_of_closure
#print axioms Surpyval.MeasureWindowTilts.none_of_closure
#print axioms Surpyval.MeasureWindowTilts.steps_by_means
#print axioms Surpyval.MeasureWindowTilts.least_of_ranges
