import SurpyvalProofs.MeasureOffsetWindowSquares

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: which law a point of the box is

Theorem 43, parts 1, 3 and 4, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows"). The definitions of the places and the chances are in
`MeasureOffsetWindowSquares.lean`.

A law is given by its cumulative hazard `H`: `givenBy H a x b` is the chance of failure by the age `x`, given the window from `a` to `b`, `(1 - exp (-(H x - H a))) / (1 - exp (-(H b - H a)))`
(`⊥` for `a`: no start, `H = 0` there; `⊤` for `b`: no end). That of a Weibull with the offset `γ` is `cumulative γ α β`, and `given_the_window` says that this is the chance given the window
in the usual sense, by its distribution function.

* **Part 1**, `members_are_points`: the Weibulls with an offset below `E` are the points inside the box, each once (`toPoint`), with the same chances, and a start is passed if and only
  if it is not after the offset. `squares_over_the_points`: so is the sum of squares (`windowSquares`).
* **Part 3**, `side_gumbel` (`s = 0`), `side_offset_E` (`s = 1`), `side_log` (`λ = 0`), `side_no_height` and `side_no_height_flat` (`h = 0`): the laws of the sides.
* **Part 4**, `level_line`: where no start is passed the chances at `(h, s, s)` are those at `(h, 0, 0)`, and `level_hazard`: these are those of a hazard that is the same at every age.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N_closed N_zero share members offsetWeibull exp_z restOf weightOf meanOf sum_together)
open MeasureWindowSquares (gone gone_pos gone_zero)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- A cumulative hazard at the start of a window, 0 if it has none. -/
noncomputable def fromStart (H : ℝ → ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (y : ℝ) => H y

/-- The chance of failure by the age `x` given the window from `a` to `b`, by the cumulative hazard `H`. -/
noncomputable def givenBy (H : ℝ → ℝ) (a : WithBot ℝ) (x : ℝ) : WithTop ℝ → ℝ
  | ⊤ => gone (H x - fromStart H a)
  | (b : ℝ) => gone (H x - fromStart H a) / gone (H b - fromStart H a)

/-- The cumulative hazard of a Weibull with the offset `γ`: `((x - γ) ^+ / α) ^ β`. -/
noncomputable def cumulative (γ α β x : ℝ) : ℝ := (max (x - γ) 0 / α) ^ β

/-- The place of the start of a window, and of its end. -/
noncomputable def placeFrom (E m : ℝ) : WithBot ℝ → WithTop ℝ
  | ⊥ => ⊤
  | (y : ℝ) => share E m y

noncomputable def placeTo (E m : ℝ) : WithTop ℝ → WithBot ℝ
  | ⊤ => ⊥
  | (y : ℝ) => share E m y

lemma placeFrom_coe (E m y : ℝ) : placeFrom E m (y : ℝ) = (share E m y : ℝ) := rfl
lemma placeTo_coe (E m y : ℝ) : placeTo E m (y : ℝ) = (share E m y : ℝ) := rfl
lemma placeTo_top (E m : ℝ) : placeTo E m ⊤ = ⊥ := rfl
lemma fromStart_coe (H : ℝ → ℝ) (y : ℝ) : fromStart H (y : ℝ) = H y := rfl
lemma givenBy_top (H : ℝ → ℝ) (a : WithBot ℝ) (x : ℝ) : givenBy H a x ⊤ = gone (H x - fromStart H a) := rfl
lemma givenBy_coe (H : ℝ → ℝ) (a : WithBot ℝ) (x b : ℝ) : givenBy H a x (b : ℝ) = gone (H x - fromStart H a) / gone (H b - fromStart H a) := rfl

section Laws

variable {E m c x y γ α β h l s K : ℝ} {A a : WithBot ℝ} {b : WithTop ℝ} {H : ℝ → ℝ}

lemma cumulative_before (hβ : 0 < β) (hx : x ≤ γ) : cumulative γ α β x = 0 := by
  rw [cumulative, max_eq_right (by linarith), zero_div, zero_rpow hβ.ne']

lemma cumulative_after (hx : γ ≤ x) : cumulative γ α β x = ((x - γ) / α) ^ β := by rw [cumulative, max_eq_left (by linarith)]

lemma offset_by_hazard (hβ : 0 < β) : offsetWeibull γ α β x = gone (cumulative γ α β x) := by
  rw [offsetWeibull, gone]
  split_ifs with q
  · rw [cumulative_before hβ q]; simp
  · rw [cumulative_after (not_le.mp q).le]

/-- **The chance given the window**: for a distribution function `W = 1 - exp (-H)`, 0 before every age and 1 after, it is `(W x - W a) / (W b - W a)`. -/
theorem given_the_window (hβ : 0 < β) : givenBy (cumulative γ α β) a x b =
    (offsetWeibull γ α β x - (match a with | ⊥ => 0 | (y : ℝ) => offsetWeibull γ α β y)) /
      ((match b with | ⊤ => 1 | (y : ℝ) => offsetWeibull γ α β y) - (match a with | ⊥ => 0 | (y : ℝ) => offsetWeibull γ α β y)) := by
  have k : ∀ D C : ℝ, gone D - gone C = exp (-C) * gone (D - C) := fun D C => by
    rw [gone, gone, gone, mul_sub, mul_one, ← exp_add]; ring_nf
  have k1 : ∀ C : ℝ, 1 - gone C = exp (-C) := fun C => by rw [gone]; ring
  have z := fun C : ℝ => (exp_pos (-C)).ne'
  cases a with
  | bot =>
    cases b with
    | top => simp [givenBy, fromStart, offset_by_hazard hβ]
    | coe b => simp [givenBy, fromStart, offset_by_hazard hβ]
  | coe a =>
    cases b with
    | top => simp only [givenBy, fromStart, offset_by_hazard hβ]; rw [k, k1, mul_div_cancel_left₀ _ (z _)]
    | coe b => simp only [givenBy, fromStart, offset_by_hazard hβ]; rw [k, k, mul_div_mul_left _ _ (z _)]

lemma share_lt (hm : E < m) : share E m y < share E m x ↔ x < y := by
  rw [share, share, div_lt_div_iff_of_pos_right (sub_pos.mpr hm)]; exact sub_lt_sub_iff_left m

lemma place_is_after (hm : E < m) : (share E m x : WithTop ℝ) < placeFrom E m a ↔ a < (x : WithBot ℝ) := by
  cases a with
  | bot => simp [placeFrom, WithBot.bot_lt_coe]
  | coe a => rw [placeFrom_coe, WithTop.coe_lt_coe, WithBot.coe_lt_coe, share_lt hm]

lemma place_before (hm : E < m) : placeTo E m b < (share E m x : WithBot ℝ) ↔ (x : WithTop ℝ) < b := by
  cases b with
  | top => simp [placeTo, WithBot.bot_lt_coe]
  | coe b => rw [placeTo_coe, WithTop.coe_lt_coe, WithBot.coe_lt_coe, share_lt hm]

/-- Where the hazard is `K` times `e` its differences are `h` times `ρ` and `σ`. -/
lemma hazards_by_ratio (hl : l ≠ 0) (hH : ∀ y, H y = K * hazardAt (share E m c) (share E m y) l s) (hh : H c - fromStart H A = h) (h0 : h ≠ 0) (hv : s * share E m c < 1) :
    H y - fromStart H a = h * ratioTo (share E m c) (placeFrom E m A) (placeFrom E m a) (share E m y) l s := by
  have f : ∀ a, fromStart H a = K * hazardFrom (share E m c) l s (placeFrom E m a) := fun a => by
    cases a with
    | bot => simp [fromStart, placeFrom, hazardFrom_top]
    | coe a => exact hH a
  have e : h = K * (1 - hazardFrom (share E m c) l s (placeFrom E m A)) := by rw [← hh, f, hH, hazardAt_pivot hv]; ring
  have n : 1 - hazardFrom (share E m c) l s (placeFrom E m A) ≠ 0 := fun q => h0 (by rw [e, q, mul_zero])
  rw [ratio_of_ne hl, f, hH, e]; field_simp

/-- **Which law a point with `λ` above 0 is.** -/
lemma chance_of_hazard (hl : 0 < l) (s0 : 0 ≤ s) (hm : E < m) (hH : ∀ y, H y = K * hazardAt (share E m c) (share E m y) l s) (hh : H c - fromStart H A = h) (h0 : 0 < h)
    (hv : s * share E m c < 1) (ha : a < (x : WithBot ℝ)) :
    seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) h l s = givenBy H a x b := by
  have k := fun y => hazards_by_ratio (y := y) (a := a) hl.ne' hH hh h0.ne' hv
  rcases lt_or_ge (s * share E m x) 1 with q | q
  · cases b with
    | top => rw [placeTo_top, chance_no_end q, givenBy_top, k]
    | coe b =>
      unfold seenChance
      rw [ite_eq_right (not_le.mpr q)]
      simp only [placeTo, givenBy]
      rw [ite_eq_right h0.ne', k, k]
  · have z : H x - fromStart H a = 0 := by rw [k, ratio_reached hl.ne' s0 q ((place_is_after hm).mpr ha), mul_zero]
    rw [chance_reached q]
    cases b with
    | top => rw [givenBy_top, z, gone_zero]
    | coe b => rw [givenBy_coe, z, gone_zero, zero_div]

lemma from_E (hm : E < m) : 1 - (m - E) / (m - γ) * share E m y = (y - γ) / (m - γ) ∨ m = γ := by
  rcases eq_or_ne m γ with q | q
  · exact Or.inr q
  · left; have h1 := sub_ne_zero.mpr q; have h2 := (sub_pos.mpr hm).ne'; rw [share]; field_simp; ring

/-- The hazard of a Weibull with an offset of no more than `E`, by the numbers of its point. -/
lemma cumulative_by_place (hm : E < m) (hc : E < c) (hγ : γ ≤ E) (hα : 0 < α) (hβ : 0 < β) (y : ℝ) :
    cumulative γ α β y = ((c - γ) / α) ^ β * hazardAt (share E m c) (share E m y) (β * ((m - E) / (m - γ))) ((m - E) / (m - γ)) := by
  have mg : 0 < m - γ := by linarith
  have cg : 0 < c - γ := by linarith
  have s0 : 0 < (m - E) / (m - γ) := div_pos (sub_pos.mpr hm) mg
  have e : ∀ y, 1 - (m - E) / (m - γ) * share E m y = (y - γ) / (m - γ) := fun y => (from_E hm).resolve_right (by linarith)
  have hv : (m - E) / (m - γ) * share E m c < 1 := by have := e c; have := div_pos cg mg; linarith
  rcases le_or_gt y γ with q | q
  · rw [cumulative_before hβ q, hazardAt_out, mul_zero]
    have := e y; have := div_nonpos_of_nonpos_of_nonneg (show y - γ ≤ 0 by linarith) mg.le; linarith
  · have hy : (m - E) / (m - γ) * share E m y < 1 := by have := e y; have := div_pos (show 0 < y - γ by linarith) mg; linarith
    have z := exp_z (b := 0) (l := β * ((m - E) / (m - γ))) s0 hv hy
    rw [exp_zero, one_mul, zero_sub, e, e, mul_div_cancel_right₀ _ s0.ne', div_div_div_cancel_right₀ mg.ne'] at z
    rw [cumulative_after q.le, hazardAt_in hy, z, ← mul_rpow (by positivity) (by have := sub_pos.mpr q; positivity)]
    congr 1; field_simp

end Laws

/-! ## Part 1 -/

/-- The point of the box of a Weibull with an offset: `h = H(x_k) - H(a_k)`, `λ = β s` and `s = (m - E) / (m - γ)`. -/
noncomputable def toPoint (E m c : ℝ) (A : WithBot ℝ) (θ : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (cumulative θ.1 θ.2.1 θ.2.2 c - fromStart (cumulative θ.1 θ.2.1 θ.2.2) A, θ.2.2 * ((m - E) / (m - θ.1)), (m - E) / (m - θ.1))

section Members

variable {E m c : ℝ} {A : WithBot ℝ}

lemma pivot_place (hm : E < m) (hc : E < c) (hcm : c ≤ m) : 0 ≤ share E m c ∧ share E m c < 1 :=
  ⟨div_nonneg (by linarith) (by linarith), by rw [share, div_lt_one (by linarith)]; linarith⟩

/-- The height of a Weibull over its hazard at the pivot. -/
lemma height_by_place (hm : E < m) (hc : E < c) {θ : ℝ × ℝ × ℝ} (hθ : θ ∈ members E) :
    (toPoint E m c A θ).1 = ((c - θ.1) / θ.2.1) ^ θ.2.2 * (1 - hazardFrom (share E m c) (toPoint E m c A θ).2.1 (toPoint E m c A θ).2.2 (placeFrom E m A)) := by
  obtain ⟨hγ, hα, hβ⟩ := hθ
  have k := cumulative_by_place hm hc hγ.le hα hβ
  simp only [toPoint]
  rw [cumulative_after (by linarith), mul_one_sub]
  congr 1
  cases A with
  | bot => simp [fromStart, placeFrom, hazardFrom_top]
  | coe A => exact k A

/-- **Theorem 43, part 1.** The Weibulls with an offset below `E` are the points inside the box, each once; `F` is the chance of failure by the age given the window, for every
window and every age in it; and a start is passed if and only if it is not after the offset. -/
theorem members_are_points (hm : E < m) (hc : E < c) (hcm : c ≤ m) (hA : A < (c : WithBot ℝ)) :
    BijOn (toPoint E m c A) (members E) inside ∧ ∀ θ ∈ members E,
      (∀ (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ), a < (x : WithBot ℝ) → seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b)
        (toPoint E m c A θ).1 (toPoint E m c A θ).2.1 (toPoint E m c A θ).2.2 = givenBy (cumulative θ.1 θ.2.1 θ.2.2) a x b) ∧
      ∀ a : WithBot ℝ, Passed (toPoint E m c A θ).2.2 (placeFrom E m a) ↔ a ≤ (θ.1 : WithBot ℝ) := by
  have hv := pivot_place hm hc hcm
  have hA' := (place_is_after hm).mpr hA
  have sv : ∀ {s : ℝ}, 0 < s → s < 1 → s * share E m c < 1 := fun h0 h1 => by nlinarith [hv.1, hv.2]
  have ins : ∀ θ ∈ members E, toPoint E m c A θ ∈ inside := fun θ hθ => by
    have e := height_by_place (A := A) hm hc hθ
    obtain ⟨hγ, hα, hβ⟩ := hθ
    have mg : 0 < m - θ.1 := by linarith
    have s0 : 0 < (m - E) / (m - θ.1) := div_pos (sub_pos.mpr hm) mg
    have s1 : (m - E) / (m - θ.1) < 1 := by rw [div_lt_one mg]; linarith
    refine ⟨?_, mul_pos hβ s0, s0, s1⟩
    rw [e]
    exact mul_pos (rpow_pos_of_pos (div_pos (by linarith) hα) _) (pivot_pos (mul_pos hβ s0) (sv s0 s1) hA')
  refine ⟨⟨fun θ hθ => ins θ hθ, ?_, ?_⟩, fun θ hθ => ⟨fun a x b ha => ?_, fun a => ?_⟩⟩
  · rintro ⟨γ, α, β⟩ hθ ⟨γ', α', β'⟩ hθ' he
    have e := height_by_place (A := A) hm hc hθ
    have e' := height_by_place (A := A) hm hc hθ'
    have i := ins _ hθ
    obtain ⟨hγ, hα, hβ⟩ := hθ
    obtain ⟨hγ', hα', hβ'⟩ := hθ'
    simp only at hγ hα hβ hγ' hα' hβ'
    have q2 := congrArg (fun q : ℝ × ℝ × ℝ => q.2.2) he
    have q1 := congrArg (fun q : ℝ × ℝ × ℝ => q.2.1) he
    simp only [toPoint] at q1 q2
    have g : γ = γ' := by
      rw [div_eq_div_iff (by linarith) (by linarith)] at q2
      have := mul_left_cancel₀ (sub_pos.mpr hm).ne' q2; linarith
    subst g
    have b' : β = β' := mul_right_cancel₀ i.2.2.1.ne' q1
    subst b'
    rw [he, e'] at e
    have n := (pivot_pos i.2.1 (sv i.2.2.1 i.2.2.2) hA').ne'
    rw [he] at n
    have w := mul_right_cancel₀ n e
    have c0 : 0 < c - γ := by linarith
    have w := rpow_left_injOn hβ.ne' (div_nonneg c0.le hα'.le) (div_nonneg c0.le hα.le) w
    rw [div_eq_div_iff hα'.ne' hα.ne'] at w
    have := mul_left_cancel₀ c0.ne' w
    rw [this]
  · rintro ⟨h, l, s⟩ ⟨h0, l0, s0, s1⟩
    simp only at h0 l0 s0 s1
    have mE := sub_pos.mpr hm
    have g : m - (m - E) / s < E := by
      have : m - E < (m - E) / s := by rw [lt_div_iff₀ s0]; nlinarith
      linarith
    have es : (m - E) / (m - (m - (m - E) / s)) = s := by rw [sub_sub_cancel]; field_simp
    have n := pivot_pos l0 (sv s0 s1) hA'
    set K := h / (1 - hazardFrom (share E m c) l s (placeFrom E m A)) with hK
    have K0 : 0 < K := div_pos h0 n
    have cg : 0 < c - (m - (m - E) / s) := by linarith
    have β0 : 0 < l / s := div_pos l0 s0
    have mem : ((m - (m - E) / s, (c - (m - (m - E) / s)) / K ^ (1 / (l / s)), l / s) : ℝ × ℝ × ℝ) ∈ members E := ⟨g, div_pos cg (rpow_pos_of_pos K0 _), β0⟩
    refine ⟨_, mem, ?_⟩
    have e := height_by_place (A := A) hm hc mem
    have t2 : (toPoint E m c A (m - (m - E) / s, (c - (m - (m - E) / s)) / K ^ (1 / (l / s)), l / s)).2.2 = s := es
    have t1 : (toPoint E m c A (m - (m - E) / s, (c - (m - (m - E) / s)) / K ^ (1 / (l / s)), l / s)).2.1 = l := by
      simp only [toPoint]; rw [es]; field_simp
    rw [t1, t2] at e
    simp only at e
    rw [div_div_cancel₀ cg.ne', ← rpow_mul K0.le, one_div_mul_cancel β0.ne', rpow_one, hK, div_mul_cancel₀ _ n.ne'] at e
    exact Prod.ext e (Prod.ext t1 t2)
  · have i := ins θ hθ
    have h1 : (toPoint E m c A θ).1 = cumulative θ.1 θ.2.1 θ.2.2 c - fromStart (cumulative θ.1 θ.2.1 θ.2.2) A := rfl
    exact chance_of_hazard i.2.1 i.2.2.1.le hm (fun y => cumulative_by_place hm hc hθ.1.le hθ.2.1 hθ.2.2 y) h1.symm i.1 (sv i.2.2.1 i.2.2.2) ha
  · have hγ := hθ.1
    have mg : 0 < m - θ.1 := by linarith
    cases a with
    | bot => simp [placeFrom, passed_top]
    | coe a =>
      rw [placeFrom_coe, passed_coe, WithBot.coe_le_coe]
      have e : 1 - (toPoint E m c A θ).2.2 * share E m a = (a - θ.1) / (m - θ.1) := (from_E hm).resolve_right (by linarith)
      rw [← sub_nonpos, e, div_le_iff₀ mg, zero_mul, sub_nonpos]

end Members

/-- The points: their ages, windows, chances and weights. `E` is an age that no end of a window is before, `m` one that no age and no end is after, and the pivot `k` is after `E`. -/
structure Seen {ι : Type*} (E m : ℝ) (x w p : ι → ℝ) (a : ι → WithBot ℝ) (b : ι → WithTop ℝ) (k : ι) : Prop where
  last : ∀ i, x i ≤ m
  finish : ∀ i, ∀ c : ℝ, b i = c → c ≤ m
  known : ∀ i, ∀ c : ℝ, b i = c → E ≤ c
  after : ∀ i, a i < (x i : WithBot ℝ)
  before : ∀ i, (x i : WithTop ℝ) < b i
  pivot : E < x k
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1

section Data

variable {ι : Type*} [Fintype ι] {E m : ℝ} {x w p : ι → ℝ} {a : ι → WithBot ℝ} {b : ι → WithTop ℝ} {k : ι}

/-- The sum of squares of the Weibull with the offset `γ`, the scale `α` and the shape `β`. -/
noncomputable def windowSquares (x w p : ι → ℝ) (a : ι → WithBot ℝ) (b : ι → WithTop ℝ) (γ α β : ℝ) : ℝ := ∑ i, w i * (givenBy (cumulative γ α β) (a i) (x i) (b i) - p i) ^ 2

/-- **Points at one age with one window can be taken together**: with the sum of their weights and the mean of their chances, and a fixed sum. -/
theorem windows_together {δ : Type*} [Fintype δ] {y w p : δ → ℝ} {c : δ → WithBot ℝ} {d : δ → WithTop ℝ} {of : δ → ι} [DecidableEq ι] {x : ι → ℝ} {a : ι → WithBot ℝ} {b : ι → WithTop ℝ} (hw : ∀ j, 0 < w j)
    (hy : ∀ j, y j = x (of j)) (hc : ∀ j, c j = a (of j)) (hd : ∀ j, d j = b (of j)) (γ α β : ℝ) :
    windowSquares y w p c d γ α β = restOf of w p + windowSquares x (weightOf of w) (meanOf of w p) a b γ α β := by
  rw [windowSquares, windowSquares, ← sum_together of hw p fun i => givenBy (cumulative γ α β) (a i) (x i) (b i)]
  exact Finset.sum_congr rfl fun j _ => by rw [hy, hc, hd]

lemma Seen.start (h : Seen E m x w p a b k) : E < m := h.pivot.trans_le (h.last k)

lemma Seen.placed (h : Seen E m x w p a b k) : Placed (fun i => share E m (x i)) w p (fun i => placeFrom E m (a i)) (fun i => placeTo E m (b i)) k := by
  have mE := sub_pos.mpr h.start
  have e : ∀ {b : WithTop ℝ} {c : ℝ}, placeTo E m b = c → ∃ y : ℝ, b = y ∧ c = share E m y := fun {b c} q => by
    cases b with
    | top => exact absurd q (by simp [placeTo])
    | coe y => exact ⟨y, rfl, (WithBot.coe_injective q).symm⟩
  exact {
    nonneg := fun i => div_nonneg (sub_nonneg.mpr (h.last i)) mE.le
    start := fun i => (place_is_after h.start).mpr (h.after i)
    finish := fun i => (place_before h.start).mpr (h.before i)
    last := fun i c q => by obtain ⟨y, h1, rfl⟩ := e q; exact div_nonneg (sub_nonneg.mpr (h.finish i y h1)) mE.le
    known := fun i c q => by obtain ⟨y, h1, rfl⟩ := e q; rw [share, div_le_one mE]; linarith [h.known i y h1]
    pivot := (pivot_place h.start h.pivot (h.last k)).2
    weight := h.weight
    chance := h.chance }

/-- **Theorem 43, part 1, for the sum**: `S` at the point of a Weibull is its sum of squares. -/
theorem squares_over_the_points (h : Seen E m x w p a b k) {θ : ℝ × ℝ × ℝ} (hθ : θ ∈ members E) :
    seenSquares (fun i => share E m (x i)) w p (fun i => placeFrom E m (a i)) (fun i => placeTo E m (b i)) k
      (toPoint E m (x k) (a k) θ).1 (toPoint E m (x k) (a k) θ).2.1 (toPoint E m (x k) (a k) θ).2.2 = windowSquares x w p a b θ.1 θ.2.1 θ.2.2 := by
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [((members_are_points h.start h.pivot (h.last k) (h.after k)).2 θ hθ).1 (a i) (x i) (b i) (h.after i)]

/-- What holds for the sum of every Weibull holds at every point inside the box, and the other way round. -/
lemma over_members (h : Seen E m x w p a b k) (P : ℝ → Prop) : (∀ θ ∈ members E, P (windowSquares x w p a b θ.1 θ.2.1 θ.2.2)) ↔
    ∀ q ∈ inside, P (seenSquares (fun i => share E m (x i)) w p (fun i => placeFrom E m (a i)) (fun i => placeTo E m (b i)) k q.1 q.2.1 q.2.2) := by
  have B := (members_are_points h.start h.pivot (h.last k) (h.after k)).1
  constructor
  · intro H q hq
    obtain ⟨θ, hθ, rfl⟩ := B.surjOn hq
    rw [squares_over_the_points h hθ]; exact H θ hθ
  · intro H θ hθ
    rw [← squares_over_the_points h hθ]; exact H _ (B.mapsTo hθ)

end Data

/-! ## Part 3 -/

section Sides

variable {E m c h l s : ℝ} {A : WithBot ℝ}

lemma place_way (y z : ℝ) : N (share E m y) (share E m z) 0 = (y - z) / (m - E) := by rw [N_zero, share, share]; ring

/-- **Theorem 43, part 3, `s = 0`.** The points with `s = 0`, `λ > 0` and `h > 0` are the laws whose hazard rises as an exponential of the age, `H x = exp ((x - μ) / σ)`: every such
law is one, and every such point is one. -/
theorem side_gumbel (hm : E < m) :
    (∀ μ σ : ℝ, 0 < σ → ∀ (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ), A < (c : WithBot ℝ) → a < (x : WithBot ℝ) →
      seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) (exp ((c - μ) / σ) - fromStart (fun y => exp ((y - μ) / σ)) A) ((m - E) / σ) 0 =
        givenBy (fun y => exp ((y - μ) / σ)) a x b) ∧
    (A < (c : WithBot ℝ) → 0 < h → 0 < l → ∃ μ σ : ℝ, 0 < σ ∧ h = exp ((c - μ) / σ) - fromStart (fun y => exp ((y - μ) / σ)) A ∧ l = (m - E) / σ) := by
  have mE := sub_pos.mpr hm
  constructor
  · intro μ σ hσ a x b hA ha
    refine chance_of_hazard (K := exp ((c - μ) / σ)) (H := fun y => exp ((y - μ) / σ)) (div_pos mE hσ) le_rfl hm (fun y => ?_) rfl ?_ (by simp) ha
    · rw [hazardAt_in (by simp), place_way, ← exp_add]
      congr 1; field_simp; ring
    · cases A with
      | bot => simpa [fromStart] using exp_pos _
      | coe A =>
        rw [fromStart_coe, sub_pos, exp_lt_exp]
        exact div_lt_div_of_pos_right (by linarith [WithBot.coe_lt_coe.mp hA]) hσ
  · intro hA h0 l0
    have σ0 : 0 < (m - E) / l := div_pos mE l0
    -- `h` over the hazard of the pivot
    have n : 0 < 1 - fromStart (fun y => exp ((y - c) / ((m - E) / l))) A := by
      cases A with
      | bot => simp [fromStart]
      | coe A => rw [fromStart_coe, sub_pos, exp_lt_one_iff]; exact div_neg_of_neg_of_pos (by linarith [WithBot.coe_lt_coe.mp hA]) σ0
    set t := h / (1 - fromStart (fun y => exp ((y - c) / ((m - E) / l))) A) with ht
    have t0 : 0 < t := div_pos h0 n
    have e : ∀ y, exp ((y - (c - (m - E) / l * log t)) / ((m - E) / l)) = t * exp ((y - c) / ((m - E) / l)) := fun y => by
      rw [show (y - (c - (m - E) / l * log t)) / ((m - E) / l) = log t + (y - c) / ((m - E) / l) by field_simp; ring, exp_add, exp_log t0]
    refine ⟨c - (m - E) / l * log t, (m - E) / l, σ0, ?_, by field_simp⟩
    have f : fromStart (fun y => exp ((y - (c - (m - E) / l * log t)) / ((m - E) / l))) A = t * fromStart (fun y => exp ((y - c) / ((m - E) / l))) A := by
      cases A with
      | bot => simp [fromStart]
      | coe A => exact e A
    rw [f, e, sub_self, zero_div, exp_zero, ← mul_sub, ht, div_mul_cancel₀ _ n.ne']

/-- **Theorem 43, part 3, `s = 1`.** The points with `s = 1`, `λ > 0` and `h > 0` are the Weibulls with the offset `E`, with the shape `λ`: every such Weibull is one, and every such
point is one. -/
theorem side_offset_E (hm : E < m) (hc : E < c) (hcm : c ≤ m) (hA : A < (c : WithBot ℝ)) :
    (∀ α β : ℝ, 0 < α → 0 < β → ∀ (a : WithBot ℝ) (x : ℝ) (b : WithTop ℝ), a < (x : WithBot ℝ) →
      seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) (cumulative E α β c - fromStart (cumulative E α β) A) β 1 =
        givenBy (cumulative E α β) a x b) ∧
    (0 < h → 0 < l → ∃ α : ℝ, 0 < α ∧ h = cumulative E α l c - fromStart (cumulative E α l) A) := by
  have mE := sub_pos.mpr hm
  have hv := pivot_place hm hc hcm
  have hA' := (place_is_after hm).mpr hA
  have one : (m - E) / (m - E) = 1 := div_self mE.ne'
  have k : ∀ {α β : ℝ}, 0 < α → 0 < β → ∀ y, cumulative E α β y = ((c - E) / α) ^ β * hazardAt (share E m c) (share E m y) β 1 := fun hα hβ y => by
    have := cumulative_by_place hm hc le_rfl hα hβ y
    rwa [one, mul_one] at this
  have f : ∀ {α β : ℝ}, 0 < α → 0 < β → cumulative E α β c - fromStart (cumulative E α β) A = ((c - E) / α) ^ β * (1 - hazardFrom (share E m c) β 1 (placeFrom E m A)) := fun hα hβ => by
    rw [mul_one_sub, k hα hβ c, hazardAt_pivot (by linarith [hv.2]), mul_one]
    congr 1
    cases A with
    | bot => simp [fromStart, placeFrom, hazardFrom_top]
    | coe A => exact k hα hβ A
  have c0 : 0 < c - E := by linarith
  constructor
  · intro α β hα hβ a x b ha
    refine chance_of_hazard hβ zero_le_one hm (k hα hβ) rfl ?_ (by linarith [hv.2]) ha
    rw [f hα hβ]
    exact mul_pos (rpow_pos_of_pos (div_pos c0 hα) _) (pivot_pos hβ (by linarith [hv.2]) hA')
  · intro h0 l0
    have n := pivot_pos (s := 1) l0 (by linarith [hv.2]) hA'
    set K := h / (1 - hazardFrom (share E m c) l 1 (placeFrom E m A)) with hK
    have K0 : 0 < K := div_pos h0 n
    refine ⟨(c - E) / K ^ (1 / l), div_pos c0 (rpow_pos_of_pos K0 _), ?_⟩
    rw [f (div_pos c0 (rpow_pos_of_pos K0 _)) l0, div_div_cancel₀ c0.ne', ← rpow_mul K0.le, one_div_mul_cancel l0.ne', rpow_one, hK, div_mul_cancel₀ _ n.ne']

/-- Where no start is passed the chance at `λ = 0` is that of the hazard whose differences are `K` times the ways. -/
lemma chance_of_way {H : ℝ → ℝ} {K : ℝ} (hm : E < m) (s0 : 0 ≤ s) {A a x : ℝ} {b : WithTop ℝ} (hA : A < c) (ha : a < x) (pA : s * share E m A < 1) (pa : s * share E m a < 1)
    (hb : (x : WithTop ℝ) < b) (hH : ∀ y z, s * share E m y < 1 → s * share E m z < 1 → H y - H z = K * N (share E m y) (share E m z) s) (h0 : 0 < h) (hh : H c - H A = h) :
    seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) h 0 s = givenBy H a x b := by
  have before : ∀ {y z : ℝ}, y < z → s * share E m y < 1 → s * share E m z < 1 := fun h q => proper_before s0 ((share_lt hm).mpr h).le q
  have hx := before ha pa
  have n : N (share E m c) (share E m A) s ≠ 0 := fun q => h0.ne' (by rw [← hh, hH c A (before hA pA) pA, q, mul_zero])
  have k : ∀ y, a < y → H y - H a = h * ratioTo (share E m c) (placeFrom E m A) (placeFrom E m a) (share E m y) 0 s := fun y hy => by
    rw [hH y a (before hy pa) pa, ← hh, hH c A (before hA pA) pA, ratioTo, ite_eq_left rfl]
    simp only [placeFrom, wayFrom_coe]; field_simp
  cases b with
  | top => rw [placeTo_top, chance_no_end hx, givenBy_top, fromStart_coe, k x ha]
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    unfold seenChance
    rw [ite_eq_right (not_le.mpr hx)]
    simp only [placeTo, givenBy, fromStart]
    rw [ite_eq_right h0.ne', k x ha, k b (ha.trans hb)]

/-- The way between two ages after the offset `γ = m - (m - E) / s`, by the logs of what they are above it. -/
lemma log_way {y z : ℝ} (hm : E < m) (s0 : 0 < s) (hy : s * share E m y < 1) (hz : s * share E m z < 1) :
    log (y - (m - (m - E) / s)) - log (z - (m - (m - E) / s)) = s * N (share E m y) (share E m z) s := by
  have mE := sub_pos.mpr hm
  have e : ∀ y, y - (m - (m - E) / s) = (m - E) / s * (1 - s * share E m y) := fun y => by rw [share]; field_simp; ring
  have h1 := sub_pos.mpr hy; have h2 := sub_pos.mpr hz; have h3 := div_pos mE s0
  rw [N_closed s0.ne' hy hz, e, e, log_mul h3.ne' h1.ne', log_mul h3.ne' h2.ne', log_div h1.ne' h2.ne']; field_simp; ring

/-- **Theorem 43, part 3, `λ = 0`.** At `λ = 0` and `0 < s < 1` (and at `s = 1`), where no start is passed, the law is one whose hazard falls as `1 / (x - γ)` with `γ = m - (m - E) / s`:
its cumulative hazard is a number `K > 0` times `log (x - γ)`. -/
theorem side_log (hm : E < m) (s0 : 0 < s) {A : ℝ} (hA : A < c) (pA : s * share E m A < 1) (h0 : 0 < h) :
    ∃ K, 0 < K ∧ K * log (c - (m - (m - E) / s)) - K * log (A - (m - (m - E) / s)) = h ∧ ∀ (a x : ℝ) (b : WithTop ℝ), a < x → (x : WithTop ℝ) < b → s * share E m a < 1 →
      seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) h 0 s = givenBy (fun y => K * log (y - (m - (m - E) / s))) a x b := by
  have way := fun y z => log_way (y := y) (z := z) hm s0
  have cA : s * share E m c < 1 := proper_before s0.le ((share_lt hm).mpr hA).le pA
  have n : 0 < s * N (share E m c) (share E m A) s := mul_pos s0 (way_above ((share_lt hm).mpr hA) cA pA)
  have hh : h / (s * N (share E m c) (share E m A) s) * log (c - (m - (m - E) / s)) - h / (s * N (share E m c) (share E m A) s) * log (A - (m - (m - E) / s)) = h := by
    rw [← mul_sub, way c A cA pA, div_mul_cancel₀ _ n.ne']
  refine ⟨h / (s * N (share E m c) (share E m A) s), div_pos h0 n, hh, fun a x b ha hb pa => ?_⟩
  refine chance_of_way (K := h / (s * N (share E m c) (share E m A) s) * s) hm s0.le hA ha pA pa hb (fun y z hy hz => ?_) h0 hh
  rw [← mul_sub, way y z hy hz, mul_assoc]

/-- **Theorem 43, part 3, `h = 0`.** The chance is 0 without an end; with one it rises over the window as the cumulative hazard does, `(H x - H a) / (H b - H a)`. The hazard is that
of any law with this `λ` and `s`: one that is a number above 0 times `e`. -/
theorem side_no_height {H : ℝ → ℝ} {K : ℝ} {a : WithBot ℝ} {x : ℝ} (hm : E < m) (s0 : 0 ≤ s) (hl : 0 < l) (hA : A < (c : WithBot ℝ)) (hv : s * share E m c < 1) (hK : 0 < K)
    (hH : ∀ y, H y = K * hazardAt (share E m c) (share E m y) l s) (ha : a < (x : WithBot ℝ)) :
    seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m ⊤) 0 l s = 0 ∧
      ∀ b : ℝ, seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) 0 l s = (H x - fromStart H a) / (H b - fromStart H a) := by
  have n := pivot_pos hl hv ((place_is_after hm).mpr hA)
  have h1 : 0 < H c - fromStart H A := by
    have : fromStart H A = K * hazardFrom (share E m c) l s (placeFrom E m A) := by
      cases A with
      | bot => simp [fromStart, placeFrom, hazardFrom_top]
      | coe A => exact hH A
    rw [this, hH, hazardAt_pivot hv, ← mul_sub]; exact mul_pos hK n
  have k := fun y => hazards_by_ratio (y := y) (a := a) hl.ne' hH rfl h1.ne' hv
  constructor
  · rcases lt_or_ge (s * share E m x) 1 with q | q
    · rw [placeTo_top, chance_no_end q, zero_mul, gone_zero]
    · exact chance_reached q
  · intro b
    rcases lt_or_ge (s * share E m x) 1 with q | q
    · unfold seenChance
      rw [ite_eq_right (not_le.mpr q)]
      simp only [placeTo, ite_true]
      rw [k, k, mul_div_mul_left _ _ h1.ne']
    · rw [chance_reached q, k, ratio_reached hl.ne' s0 q ((place_is_after hm).mpr ha), mul_zero, zero_div]

/-- **Theorem 43, part 3, `h = 0` and `λ = 0`**: the same with the hazard `1 / (x - γ)` for `s > 0`, and one that is the same at every age for `s = 0`. -/
theorem side_no_height_flat {A a x : ℝ} (hm : E < m) (s0 : 0 ≤ s) (hA : A < c) (pA : s * share E m A < 1) (ha : a < x) (pa : s * share E m a < 1) :
    seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m ⊤) 0 0 s = 0 ∧
      ∀ b : ℝ, x < b → seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) 0 0 s =
        if s = 0 then (x - a) / (b - a) else (log (x - (m - (m - E) / s)) - log (a - (m - (m - E) / s))) / (log (b - (m - (m - E) / s)) - log (a - (m - (m - E) / s))) := by
  have mE := (sub_pos.mpr hm).ne'
  have before : ∀ {y z : ℝ}, y < z → s * share E m y < 1 → s * share E m z < 1 := fun h q => proper_before s0 ((share_lt hm).mpr h).le q
  have hx := before ha pa
  have n : N (share E m c) (share E m A) s ≠ 0 := (way_above ((share_lt hm).mpr hA) (before hA pA) pA).ne'
  refine ⟨by rw [placeTo_top, chance_no_end hx, zero_mul, gone_zero], fun b hb => ?_⟩
  have form : seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) 0 0 s = N (share E m x) (share E m a) s / N (share E m b) (share E m a) s := by
    unfold seenChance
    rw [ite_eq_right (not_le.mpr hx)]
    simp only [placeTo, ite_true]
    rw [ratioTo, ratioTo, ite_eq_left rfl, ite_eq_left rfl]
    simp only [placeFrom, wayFrom_coe]
    rw [div_div_div_cancel_right₀ n]
  rw [form]
  rcases s0.eq_or_lt with rfl | hs
  · rw [ite_eq_left rfl, N_zero, N_zero, share, share, share, div_sub_div_same, div_sub_div_same, div_div_div_cancel_right₀ mE]; ring_nf
  · rw [ite_eq_right hs.ne', log_way hm hs hx pa, log_way hm hs (before (ha.trans hb) pa) pa, mul_div_mul_left _ _ hs.ne']

/-! ## Part 4 -/

lemma level_ratio {v y A a : ℝ} (hv : s * v < 1) (hy : s * y < 1) (hA : s * A < 1) (ha : s * a < 1) : ratioTo v A a y s s = (a - y) / (A - v) := by
  rcases eq_or_ne s 0 with rfl | hs
  · rw [ratioTo, ite_eq_left rfl, wayFrom_coe, wayFrom_coe, N_zero, N_zero]
  have e : ∀ {y : ℝ}, s * y < 1 → hazardAt v y s s = (1 - s * y) / (1 - s * v) := fun {y} hy => by
    have h1 := sub_pos.mpr hv; have h2 := sub_pos.mpr hy
    rw [hazardAt_in hy, N_closed hs hv hy, show -(s * (1 / s * log ((1 - s * v) / (1 - s * y)))) = log ((1 - s * y) / (1 - s * v)) by
      rw [log_div h1.ne' h2.ne', log_div h2.ne' h1.ne']; field_simp; ring, exp_log (div_pos h2 h1)]
  have h1 := (sub_pos.mpr hv).ne'
  rw [ratio_of_ne hs, hazardFrom_coe, hazardFrom_coe, e hy, e ha, e hA,
    show (1 - s * y) / (1 - s * v) - (1 - s * a) / (1 - s * v) = s / (1 - s * v) * (a - y) by field_simp; ring,
    show 1 - (1 - s * A) / (1 - s * v) = s / (1 - s * v) * (A - v) by field_simp; ring, mul_div_mul_left _ _ (div_ne_zero hs h1)]

/-- **Theorem 43, part 4.** Where no start is passed at `s`, the chance at `(h, s, s)` is the one at `(h, 0, 0)`. -/
theorem level_line {v u : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ} (s0 : 0 ≤ s) (hA : (v : WithTop ℝ) < A) (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ)) (pA : ¬Passed s A)
    (pa : ¬Passed s a) : seenChance v A u a b h s s = seenChance v A u a b h 0 0 := by
  obtain ⟨A, rfl, h1⟩ := not_passed pA
  obtain ⟨a, rfl, h2⟩ := not_passed pa
  have hv := proper_before s0 (WithTop.coe_lt_coe.mp hA).le h1
  have hu := proper_before s0 (WithTop.coe_lt_coe.mp ha).le h2
  have z : ∀ y : ℝ, (0 : ℝ) * y < 1 := fun y => by simp
  have r : ∀ y, s * y < 1 → ratioTo v A a y s s = ratioTo v A a y 0 0 := fun y hy => by rw [level_ratio hv hy h1 h2, level_ratio (z v) (z y) (z A) (z a)]
  cases b with
  | bot => rw [chance_no_end hu, chance_no_end (z u), r u hu]
  | coe b =>
    have hb := proper_before s0 (WithBot.coe_lt_coe.mp hb).le hu
    rw [seen_by_kappa hu, seen_by_kappa (z u), r u hu, r b hb]

/-- There the hazard is the same at every age: that law is the one with the cumulative hazard `h / (x_k - a_k)` times the age, as of a Weibull with a shape of 1. -/
theorem level_hazard {A a x : ℝ} {b : WithTop ℝ} (hm : E < m) (hA : A < c) (ha : a < x) (hb : (x : WithTop ℝ) < b) (h0 : 0 < h) :
    seenChance (share E m c) (placeFrom E m A) (share E m x) (placeFrom E m a) (placeTo E m b) h 0 0 = givenBy (fun y => h / (c - A) * y) a x b := by
  have mE := (sub_pos.mpr hm).ne'
  have cA := (sub_pos.mpr hA).ne'
  refine chance_of_way (K := h / (c - A) * (m - E)) hm le_rfl hA ha (by simp) (by simp) hb (fun y z _ _ => ?_) h0 (by field_simp)
  rw [place_way]; field_simp

end Sides

end Surpyval.MeasureOffsetWindowSquares
