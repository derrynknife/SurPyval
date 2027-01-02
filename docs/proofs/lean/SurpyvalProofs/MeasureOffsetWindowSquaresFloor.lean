import SurpyvalProofs.MeasureOffsetWindowSquaresParabola
import SurpyvalProofs.MeasureOffsetWindowSquaresBends
import SurpyvalProofs.MeasureOffsetWindowSquaresChances
import SurpyvalProofs.MeasureOffsetWindowSquaresCover

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: a parabola below over a cell

Theorem 46, part 5, and Theorem 47, parts 1 and 2, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows").

* `loose`: the points with `s₀ u < 1 ≤ s₁ u`; `looseLow` the part `R` that they have in the sum of Theorem 44, part 4, and `restAt` the sum `S°` of the squares of the others.
* `hazardBy`, `ratioBy`, `chanceBy`, `restBy`: the same with a number `η` in the place of `e` at the start `z`. `chance_by_start` and `sum_by_start`: at `η = e(z)` it is the chance, and the sum is `S`, if `λ > 0`. `age_over_start_bends` and
  `pivot_over_start_bends`: the slopes and the second derivatives of `log (e(x) - η)` and of `log (1 - η)`; `tau_goes`: how `τ` goes.
* `parabola_over_cell` (by `h`, `c`, `s`) and `parabola_by_start` (by `h`, `c`, `s`, `η`): **Theorem 47, part 1**. What they ask of `S°` is that it has second derivatives, within `D` of `M`, inside the ranges
  of the three or four numbers (`Inner`, `InFour`). Nothing is asked for at the ends of these: `S` is continuous.
* `slope_of_rest` and `slope_of_rest_by_start`: **Theorem 47, part 2**, how far a slope can be from that in the middle; `slopes_by_start`: the chain rule.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N)
open MeasureWindowSquares (gone)
open MeasureWindowCorners (rangeBound)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Theorem 46, part 5: a number in the place of `e` at a start -/

section Start

/-- `e` at a start, with the number `η` if the start is at `z`. -/
noncomputable def hazardBy (z η v l s : ℝ) (a : WithTop ℝ) : ℝ := if a = z then η else hazardFrom v l s a

/-- `ρ` and `σ` with the number `η`. -/
noncomputable def ratioBy (z η v : ℝ) (A a : WithTop ℝ) (y l s : ℝ) : ℝ := (hazardAt v y l s - hazardBy z η v l s a) / (1 - hazardBy z η v l s A)

/-- And the chance. -/
noncomputable def chanceBy (z η v : ℝ) (A : WithTop ℝ) (u : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) (h l s : ℝ) : ℝ :=
  if 1 ≤ s * u then 0 else match b with
    | ⊥ => gone (h * ratioBy z η v A a u l s)
    | (c : ℝ) => if h = 0 then ratioBy z η v A a u l s / ratioBy z η v A a c l s else gone (h * ratioBy z η v A a u l s) / gone (h * ratioBy z η v A a c l s)

variable {v y z l s η : ℝ} {A a : WithTop ℝ} {u h : ℝ} {b : WithBot ℝ}

lemma hazardBy_is : hazardBy z (hazardAt v z l s) v l s a = hazardFrom v l s a := by
  rw [hazardBy]; split_ifs with e
  · rw [e]; rfl
  · rfl

/-- **Theorem 46, part 5, its second sentence**: at `η = e(a)` `S̃` is `S`, for `λ > 0`. (For `λ = 0` `ρ` with the start `a` at a pivot that has it too is 0 / 0.) -/
theorem chance_by_start (hl : l ≠ 0) : chanceBy z (hazardAt v z l s) v A u a b h l s = seenChance v A u a b h l s := by
  have r : ∀ y, ratioBy z (hazardAt v z l s) v A a y l s = ratioTo v A a y l s := fun y => by rw [ratioBy, hazardBy_is, hazardBy_is, ratio_of_ne hl]
  unfold chanceBy seenChance; simp only [r]; rfl

/-- **And at `λ = 0` there is no such number**: where the start of the pivot is ahead, `e(a)` is 1 at a start that is ahead and so is the `e` of every other, so that the lower number of the quotient that `ρ` and `σ`
are is 0. (Where it is passed the law is in `Z`.) -/
theorem no_number_at_zero (hA : ¬Passed s A) : 1 - hazardBy z (hazardAt v z 0 s) v 0 s A = 0 := by
  obtain ⟨t, rfl, ht⟩ := not_passed hA
  rw [hazardBy_is, hazardFrom_coe, hazardAt_in ht]; simp

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {x : E} {Z : E → ℝ} {Z1 : E → ℝ} {Z2 : E → E → ℝ}

/-- **Theorem 46, part 5**: with `log e(x) = Z` and `τ = e / (e - η)` the slopes of `log (e - η)` are `τ z j` and `-τ / e`, and its second derivatives `-τ (τ - 1) z j z l + τ z j l`,
`τ² / e z j` and `-τ² / e²`. -/
theorem age_over_start_bends (hZ : Bends Z x Z1 Z2) (hη : η < exp (Z x)) :
    let e := exp (Z x)
    let τ := e / (e - η)
    Bends (fun q : E × ℝ => log (exp (Z q.1) - q.2)) (x, η) (fun d => τ * Z1 d.1 + -(τ / e) * d.2)
      fun d d' => -(τ * (τ - 1)) * (Z1 d.1 * Z1 d'.1) + τ * Z2 d.1 d'.1 + τ ^ 2 / e * (Z1 d.1 * d'.2 + Z1 d'.1 * d.2) + -(τ ^ 2 / e ^ 2) * (d.2 * d'.2) := by
  intro e τ
  have e0 : e ≠ 0 := (exp_pos _).ne'
  have g0 : e - η ≠ 0 := (sub_pos.mpr hη).ne'
  have a := (hZ.first (F := ℝ) (y := η)).by (φ := exp) (φ1 := exp) (φ2 := exp (Z x)) (Eventually.of_forall hasDerivAt_exp) (hasDerivAt_exp _)
  have b : Bends (fun q : E × ℝ => q.2) (x, η) (fun d => d.2) fun _ _ => 0 := bends_linear (ContinuousLinearMap.snd ℝ E ℝ)
  have c := (a.sub b).by (φ := log) (φ1 := fun r => r⁻¹) (log_second (sub_pos.mpr hη)).1 (log_second (sub_pos.mpr hη)).2
  refine c.congr (fun d => ?_) fun d d' => ?_
  · change (e - η)⁻¹ * (e * Z1 d.1 - d.2) = _
    simp only [τ]; field_simp; ring
  · change -((e - η) ^ 2)⁻¹ * (e * Z1 d.1 - d.2) * (e * Z1 d'.1 - d'.2) + (e - η)⁻¹ * (e * Z1 d.1 * Z1 d'.1 + e * Z2 d.1 d'.1 - 0) = _
    simp only [τ]; field_simp; ring

/-- **Theorem 46, part 5, the pivot**: `log (1 - η)` has the slope `-1 / (1 - η)` and the second derivative `-1 / (1 - η)²`. -/
theorem pivot_over_start_bends (hη : η < 1) : Bends (fun q : ℝ => log (1 - q)) η (fun d => -(1 / (1 - η)) * d) fun d d' => -(1 / (1 - η) ^ 2) * (d * d') := by
  have c := ((bends_const (x := η) (1 : ℝ)).sub (bends_linear (x := η) (ContinuousLinearMap.id ℝ ℝ))).by (φ := log) (φ1 := fun r => r⁻¹) (log_second (sub_pos.mpr hη)).1 (log_second (sub_pos.mpr hη)).2
  exact c.congr (fun d => by simp) fun d d' => by simp; ring

/-- **`τ` rises with `η`, and falls as `e` rises.** -/
theorem tau_goes {e e' η η' : ℝ} (h0 : 0 ≤ η) (h1 : η ≤ η') (h2 : η' < e) (h3 : e ≤ e') : e / (e - η) ≤ e / (e - η') ∧ e' / (e' - η) ≤ e / (e - η) := by
  have p : 0 < e - η' := sub_pos.mpr h2
  have e0 : 0 < e := (h0.trans h1).trans_lt h2
  refine ⟨div_le_div_of_nonneg_left e0.le p (by linarith), ?_⟩
  rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith

/-- `S̃` goes on without a jump in `η` at `η = e(a)`. -/
lemma chanceBy_continuous (hl : 0 < l) (s0 : 0 ≤ s) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ)) :
    ContinuousAt (fun η => chanceBy z η v A u a b h l s) (hazardAt v z l s) := by
  unfold chanceBy
  by_cases hu : 1 ≤ s * u
  · simp only [hu, ite_true]; exact continuousAt_const
  simp only [hu, ite_false]
  have hu := not_le.mp hu
  have one : ∀ t : WithTop ℝ, Continuous fun η => hazardBy z η v l s t := fun t => by unfold hazardBy; split_ifs <;> fun_prop
  have ratio : ∀ y, ContinuousAt (fun η => ratioBy z η v A a y l s) (hazardAt v z l s) := fun y =>
    (continuousAt_const.sub (one a).continuousAt).div (continuousAt_const.sub (one A).continuousAt) (by rw [hazardBy_is]; exact (pivot_pos hl hv hA).ne')
  have g : Continuous gone := by unfold gone; fun_prop
  cases b with
  | bot => exact g.continuousAt.comp (continuousAt_const.mul (ratio u))
  | coe c =>
    have cu := WithBot.coe_lt_coe.mp hb
    have hc := proper_before s0 cu.le hu
    have pos : 0 < ratioBy z (hazardAt v z l s) v A a c l s := by
      rw [ratioBy, hazardBy_is, hazardBy_is, ← ratio_of_ne hl.ne']
      exact ratio_above hl.le hv hc hA ((WithTop.coe_lt_coe.mpr cu).trans ha) fun e => absurd e hl.ne'
    simp only
    split_ifs with h0
    · exact (ratio u).div (ratio c) pos.ne'
    · refine (g.continuousAt.comp (continuousAt_const.mul (ratio u))).div (g.continuousAt.comp (continuousAt_const.mul (ratio c))) ?_
      have : h * ratioBy z (hazardAt v z l s) v A a c l s ≠ 0 := mul_ne_zero h0 pos.ne'
      intro e
      refine this (neg_eq_zero.mp (exp_eq_one_iff _ |>.mp ?_))
      have e : 1 - exp (-(h * ratioBy z (hazardAt v z l s) v A a c l s)) = 0 := e
      linarith

end Start

/-! ## The parts of the sum -/

section Cells

variable {ι : Type*} [Fintype ι]

open Classical in
/-- The points that the offset reaches within the cell: `s₀ u < 1 ≤ s₁ u`. -/
noncomputable def loose (u : ι → ℝ) (K : Cell) : Finset ι := Finset.univ.filter fun i => K.lo 2 * u i < 1 ∧ 1 ≤ K.s1 * u i

open Classical in
/-- The others. -/
noncomputable def firm (u : ι → ℝ) (K : Cell) : Finset ι := Finset.univ.filter fun i => ¬(K.lo 2 * u i < 1 ∧ 1 ≤ K.s1 * u i)

/-- **`R`**: the part that the loose points have in the sum of Theorem 44, part 4. -/
noncomputable def looseLow (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (K : Cell) : ℝ :=
  ∑ i ∈ loose u K, w i * max 0 (max (K.lowAt (u k) (a k) (u i) (a i) (b i) - p i) (p i - K.highAt (u k) (a k) (u i) (a i) (b i))) ^ 2

/-- **`S°`**: the sum of the squares of the others. -/
noncomputable def restAt (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (K : Cell) (q : ℝ × ℝ × ℝ) : ℝ :=
  ∑ i ∈ firm u K, w i * (seenChance (u k) (a k) (u i) (a i) (b i) q.1 q.2.1 q.2.2 - p i) ^ 2

/-- **`S̃°`**: the same with `η` in the place of `e` at the start `z`. -/
noncomputable def restBy (z : ℝ) (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (K : Cell) (q : ℝ × ℝ × ℝ) (η : ℝ) : ℝ :=
  ∑ i ∈ firm u K, w i * (chanceBy z η (u k) (a k) (u i) (a i) (b i) q.1 q.2.1 q.2.2 - p i) ^ 2

/-- The upper ends of the sides, if they are finite. -/
noncomputable def Cell.top (K : Cell) : Fin 3 → ℝ := fun j => (K.hi j).untopD 0

variable {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ}

/-- **Theorem 46, part 5**: `S = S̃` at `η = e(a)`. -/
theorem rest_by_start (z : ℝ) {q : ℝ × ℝ × ℝ} (hl : q.2.1 ≠ 0) : restBy z u w p a b k K q (hazardAt (u k) z q.2.1 q.2.2) = restAt u w p a b k K q := by
  unfold restBy restAt; simp only [chance_by_start hl]

/-- **Theorem 46, part 5, its second sentence, for the whole sum**: at each law with `λ > 0` `S` is the sum with the number `η = e(a)`. -/
theorem sum_by_start (z : ℝ) {h l s : ℝ} (hl : 0 < l) :
    ∑ i, w i * (chanceBy z (hazardAt (u k) z l s) (u k) (a k) (u i) (a i) (b i) h l s - p i) ^ 2 = sumAt u w p a b k (h, l, s) := by
  simp only [chance_by_start hl.ne']; rfl

lemma split_loose (q : ℝ × ℝ × ℝ) : sumAt u w p a b k q =
    ∑ i ∈ loose u K, w i * (seenChance (u k) (a k) (u i) (a i) (b i) q.1 q.2.1 q.2.2 - p i) ^ 2 + restAt u w p a b k K q := (Finset.sum_filter_add_sum_filter_not _ _ _).symm

lemma Cell.Valid.top_is (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (j : Fin 3) : K.hi j = (K.top j : WithTop ℝ) := by
  have h2 : K.hi 2 ≠ ⊤ := ne_top_of_le_ne_top WithTop.coe_ne_top V.high
  have : K.hi j ≠ ⊤ := by fin_cases j; exacts [hK, V.rate_end, h2]
  rw [Cell.top]; generalize K.hi j = t at this; cases t with
  | top => exact absurd rfl this
  | coe r => rfl

lemma Cell.Valid.has_iff (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) : K.Has y ↔ Within K.lo K.top y :=
  forall_congr' fun j => by rw [V.top_is hK j, WithTop.coe_le_coe]; rfl

variable (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤)

/-- **`R` is no more than the squares of the loose points.** -/
theorem loose_low (hp : Placed u w p a b k) (V : K.Valid u a k) (hy : K.Has y) (hq : Good a (K.point y)) :
    looseLow u w p a b k K ≤ ∑ i ∈ loose u K, w i * (seenChance (u k) (a k) (u i) (a i) (b i) (K.point y).1 (K.point y).2.1 (K.point y).2.2 - p i) ^ 2 := by
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hp.weight i).le
  obtain ⟨h1, h2⟩ := chance_in_cell hp V hy hq i
  generalize seenChance (u k) (a k) (u i) (a i) (b i) (K.point y).1 (K.point y).2.1 (K.point y).2.2 = F at h1 h2 ⊢
  rw [← sq_abs (F - p i)]
  refine pow_le_pow_left₀ (le_max_left _ _) (max_le (abs_nonneg _) (max_le ?_ ?_)) 2
  · exact (sub_le_sub_right h1 _).trans (le_abs_self _)
  · rw [abs_sub_comm]; exact (sub_le_sub_left h2 _).trans (le_abs_self _)

/-- A point inside the cell is not in `Z` if some point of the cell is not. -/
lemma inner_good (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hy : K.Has y) (hq : Good a (K.point y)) {x : Fin 3 → ℝ} (hx : Inner K.lo K.top x) : Good a (K.point x) := by
  have hx' : K.Has x := (V.has_iff hK).mpr hx.within
  have hy' := (V.has_iff hK).mp hy
  refine ⟨V.in_box hx', fun hz => ?_⟩
  obtain ⟨l0, i, hi⟩ := hz
  have l0 : K.piece.kind.rate (x 1) (x 2) = 0 := l0
  have flat : ∀ j, x j = K.lo j → y j = x j := fun j e => by
    rcases hx j with ⟨q, -⟩ | ⟨q, -⟩
    · have := hy' j; rw [← q, Icc_self, mem_singleton_iff] at this; rw [this, e]
    · exact absurd e q.ne'
  have flat' : ∀ j, x j = K.top j → y j = x j := fun j e => by
    rcases hx j with ⟨q, q'⟩ | ⟨-, q⟩
    · exact flat j q'
    · exact absurd e q.ne
  obtain ⟨⟨-, c0⟩, lo2, hi2, s0, -⟩ := V.within hx'
  -- the offset has passed the start at `y` too
  have pass : Passed (y 2) (a i) := by
    have hi : Passed (x 2) (a i) := hi
    rcases V.fits.starts i with q | ⟨r, e, q⟩
    · exact q.mono (fun r e => (hp.start_pos i r e).le) (V.low.trans (hy 2).1)
    · have r0 := hp.start_pos i r e
      rw [e, passed_coe] at hi
      have : x 2 = K.piece.high := le_antisymm hi2 (by by_contra n; have := mul_lt_mul_of_pos_right (not_le.mp n) r0; linarith)
      have t : x 2 = K.top 2 := le_antisymm (hx.within 2).2 (by rw [this]; have := V.high; rw [V.top_is hK 2] at this; exact WithTop.coe_le_coe.mp this)
      rw [flat' 2 t, e, passed_coe]; exact hi
  refine hq.2 ⟨?_, i, pass⟩
  change K.piece.kind.rate (y 1) (y 2) = 0
  have at0 : ∀ j, 0 ≤ K.lo j → x j = 0 → y j = 0 := fun j h0 e => by
    rw [flat j (le_antisymm (e.le.trans h0) (hx.within j).1), e]
  have lo2 : 0 ≤ K.lo 2 := V.fits.low.trans V.low
  cases c : K.piece.kind with
  | fast =>
    rw [c] at l0
    have l0 : x 1 + x 2 = 0 := l0
    have e1 : x 1 = 0 := by linarith
    have e2 : x 2 = 0 := by linarith
    change y 1 + y 2 = 0
    rw [at0 1 V.rate e1, at0 2 lo2 e2, add_zero]
  | slow =>
    rw [c] at l0
    change (1 - y 1) * y 2 = 0
    rcases mul_eq_zero.mp l0 with q | q
    · have h1 := V.slow_le hx' c
      have t : x 1 = K.top 1 := le_antisymm (hx.within 1).2 (by have := V.slow c; rw [V.top_is hK 1] at this; have := WithTop.coe_le_coe.mp this; linarith)
      rw [flat' 1 t, q, zero_mul]
    · rw [at0 2 lo2 q, mul_zero]
  | passed =>
    rw [c] at l0
    exact at0 1 V.rate l0

/-- **Inside a cell `λ` is above 0, but where it is 0 all over the cell**: that is, where `λ₁ > 0`. -/
theorem rate_inside (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hl : 0 < K.l1) (hy : Inner K.lo K.top y) : 0 < (K.point y).2.1 := by
  obtain ⟨⟨c0, c1, c2⟩, ⟨s0, s1, s2, -, -⟩, c3⟩ := V.sides ((V.has_iff hK).mpr hy.within)
  have top1 : K.top 1 = K.c1 := rfl
  have top2 : K.top 2 = K.s1 := rfl
  have i1 := hy 1
  have i2 := hy 2
  rw [top1] at i1; rw [top2] at i2
  have p1 : 0 < K.c1 → 0 < y 1 := fun h => by rcases i1 with ⟨e, q⟩ | ⟨q, -⟩ <;> [rw [q, e]; exact c0.trans_lt q]; exact h
  have p2 : 0 < K.s1 → 0 < y 2 := fun h => by rcases i2 with ⟨e, q⟩ | ⟨q, -⟩ <;> [rw [q, e]; exact s0.trans_lt q]; exact h
  have s1' := s0.trans (s1.trans s2)
  unfold Cell.l1 at hl
  simp only [Cell.point]
  cases e : K.piece.kind with
  | fast =>
    rw [e] at hl
    have hl : 0 < K.c1 + K.s1 := hl
    change 0 < y 1 + y 2
    rcases s1'.eq_or_lt with q | q
    · have := p1 (by linarith); linarith
    · have := p2 q; linarith
  | slow =>
    rw [e] at hl
    have hl : 0 < (1 - K.lo 1) * K.s1 := hl
    change 0 < (1 - y 1) * y 2
    have n1 : 0 < 1 - K.lo 1 := pos_of_mul_pos_left hl s1'
    have n2 : 0 < K.s1 := pos_of_mul_pos_right hl n1.le
    refine mul_pos ?_ (p2 n2)
    have := c3 e
    rcases i1 with ⟨-, q⟩ | ⟨-, q⟩ <;> [rw [q]; skip] <;> linarith
  | passed =>
    rw [e] at hl
    exact p1 hl

/-- From the middle on to a point of the cell, from within. -/
lemma toward_point (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hy : K.Has y) :
    Tendsto (fun t : ℝ => K.point (middle K.lo K.top + t • (y - middle K.lo K.top))) (𝓝[<] 1) (𝓝[box] (K.point y)) ∧
      ∀ᶠ t : ℝ in 𝓝[<] 1, 0 ≤ t ∧ t < 1 ∧ Inner K.lo K.top (middle K.lo K.top + t • (y - middle K.lo K.top)) := by
  have hy' := (V.has_iff hK).mp hy
  set o := middle K.lo K.top with ho
  have mid : Inner K.lo K.top o := middle_inner hy'
  have cont : Continuous fun t : ℝ => K.point (o + t • (y - o)) := by
    unfold Cell.point
    cases K.piece.kind <;> (simp only [Kind.rate, Pi.add_apply, Pi.smul_apply]; fun_prop)
  have at1 : K.point (o + (1 : ℝ) • (y - o)) = K.point y := by rw [one_smul, add_sub_cancel]
  have near : ∀ᶠ t : ℝ in 𝓝[<] 1, 0 ≤ t ∧ t < 1 ∧ Inner K.lo K.top (o + t • (y - o)) := by
    filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (lt_mem_nhds (zero_lt_one (α := ℝ)))] with t h1 h2 using ⟨le_of_lt h2, h1, mid.toward hy' (le_of_lt h2) h1⟩
  refine ⟨tendsto_nhdsWithin_iff.mpr ⟨at1 ▸ cont.continuousAt.tendsto.mono_left nhdsWithin_le_nhds, ?_⟩, near⟩
  filter_upwards [near] with t ht using V.in_box ((V.has_iff hK).mpr ht.2.2.within)

/-- **From the inside of a cell to its sides**: a number that `S` is not below inside the cell it is not below at any of its points that are not in `Z`. -/
theorem floor_to_sides (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) {B : ℝ} (hB : ∀ x, Inner K.lo K.top x → B ≤ sumAt u w p a b k (K.point x)) (hy : K.Has y)
    (hq : Good a (K.point y)) : B ≤ sumAt u w p a b k (K.point y) := by
  obtain ⟨tends, near⟩ := toward_point V hK hy
  refine ge_of_tendsto ((seenSquares_continuous hp hq).tendsto.comp tends) ?_
  filter_upwards [near] with t ht using hB _ ht.2.2

/-! ## Theorem 47, parts 1 and 2 -/

section Three

variable {g : (Fin 3 → ℝ) → (Fin 3 → ℝ) → ℝ} {H : (Fin 3 → ℝ) → (Fin 3 → ℝ) → (Fin 3 → ℝ) → ℝ}

/-- **Theorem 47, part 1, by `h`, `c` and `s`.** Inside a cell with finite sides let `S°` have the slopes `g y` and the second derivatives `H y`, and let those, in halves of the sides, be within `D` of `M`.
Let `T_μ = M - diag (Σ D j l) + μ I` have no eigenvalue below 0. Then at each point of the cell that is not in `Z`, with `o` the middle and `q` the slopes there in halves of the sides,
`S ≥ R + S°(o) + q · ε + ε · T_μ ε / 2 - Σ (|r j| + r j ε j) - 3 μ / 2`, for each `ε`. (A side of no length is held: nothing is asked of `S°` across it.) -/
theorem parabola_over_cell (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hf : ∀ y, Inner K.lo K.top y → Bends (fun y => restAt u w p a b k K (K.point (hold K.lo K.top y))) y (g y) (H y))
    {M D : Matrix (Fin 3) (Fin 3) ℝ} {μ : ℝ} (hμ : 0 ≤ μ) (hM : ∀ y, Inner K.lo K.top y → ∀ j l, |halves K.lo K.top j * halves K.lo K.top l * H y (unit j) (unit l) - M j l| ≤ D j l)
    (hT : (loweredBy M D μ).PosSemidef) (ε : Fin 3 → ℝ) (hy : K.Has y) (hq : Good a (K.point y)) :
    looseLow u w p a b k K + floorOf (restAt u w p a b k K (K.point (middle K.lo K.top))) (fun j => halves K.lo K.top j * g (middle K.lo K.top) (unit j)) (loweredBy M D μ) μ ε ≤
      sumAt u w p a b k (K.point y) := by
  have mid := middle_inner ((V.has_iff hK).mp hy)
  refine floor_to_sides hp V hK (fun x hx => ?_) hy hq
  rw [split_loose (K := K)]
  refine add_le_add (loose_low hp V ((V.has_iff hK).mpr hx.within) (inner_good hp V hK hy hq hx)) ?_
  have := parabola_below_any (I := {y | Inner K.lo K.top y}) inner_convex mid (fun _ hy => Inner.within hy) hf hμ hM hT ε hx
  simpa only [hx.held, mid.held] using this

/-- **Theorem 47, part 2, by `h`, `c` and `s`**: inside the cell each slope of `S°` is within `Σ B l δ l` of that in the middle. -/
theorem slope_of_rest (hf : ∀ y, Inner K.lo K.top y → Bends (fun y => restAt u w p a b k K (K.point (hold K.lo K.top y))) y (g y) (H y)) (j : Fin 3) {B : Fin 3 → ℝ}
    (hB : ∀ y, Inner K.lo K.top y → ∀ l, |H y (unit j) (unit l)| ≤ B l) (hy : Inner K.lo K.top y) : |g y (unit j) - g (middle K.lo K.top) (unit j)| ≤ ∑ l, B l * halves K.lo K.top l :=
  slope_over_box (I := {y | Inner K.lo K.top y}) inner_convex (middle_inner hy.within) (fun _ hy => Inner.within hy) hf j hB hy

end Three

section Four

variable {z η0 η1 : ℝ} {g : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ} {H : (Fin 4 → ℝ) → (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ}

/-- The ranges of `(h, c, s, η)`. -/
noncomputable def lowFour (K : Cell) (η0 : ℝ) : Fin 4 → ℝ := Fin.snoc (α := fun _ => ℝ) K.lo η0
noncomputable def topFour (K : Cell) (η1 : ℝ) : Fin 4 → ℝ := Fin.snoc (α := fun _ => ℝ) K.top η1

/-- `S̃°` by the four numbers. -/
noncomputable def restFour (z : ℝ) (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (K : Cell) (q : Fin 4 → ℝ) : ℝ :=
  restBy z u w p a b k K (K.point (hold K.lo K.top (Fin.init q))) (q (Fin.last 3))

/-- **Inside the ranges of the four numbers.** -/
def InFour (K : Cell) (η0 η1 : ℝ) : Set (Fin 4 → ℝ) := {q | Inner (lowFour K η0) (topFour K η1) q}

/-- That is, inside the cell, and `η` strictly between its two ends, or the one number that they are. -/
lemma in_four {q : Fin 4 → ℝ} : q ∈ InFour K η0 η1 ↔ Inner K.lo K.top (Fin.init q) ∧ (η0 = η1 ∧ q (Fin.last 3) = η0 ∨ η0 < q (Fin.last 3) ∧ q (Fin.last 3) < η1) := by
  have c : ∀ j : Fin 3, lowFour K η0 j.castSucc = K.lo j ∧ topFour K η1 j.castSucc = K.top j := fun j => by simp only [lowFour, topFour, Fin.snoc_castSucc, and_self]
  have l : lowFour K η0 (Fin.last 3) = η0 ∧ topFour K η1 (Fin.last 3) = η1 := by simp only [lowFour, topFour, Fin.snoc_last, and_self]
  constructor
  · intro h
    have h : Inner (lowFour K η0) (topFour K η1) q := h
    refine ⟨fun j => ?_, ?_⟩
    · have := h j.castSucc; rwa [(c j).1, (c j).2] at this
    · have := h (Fin.last 3); rwa [l.1, l.2] at this
  · rintro ⟨h1, h2⟩
    change Inner (lowFour K η0) (topFour K η1) q
    refine Fin.lastCases ?_ fun j => ?_
    · rw [l.1, l.2]; exact h2
    · rw [(c j).1, (c j).2]; exact h1 j

lemma middle_init : Fin.init (middle (lowFour K η0) (topFour K η1)) = middle K.lo K.top := by
  ext j; simp only [Fin.init, middle, lowFour, topFour, Fin.snoc_castSucc]
lemma middle_last : middle (lowFour K η0) (topFour K η1) (Fin.last 3) = (η0 + η1) / 2 := by simp only [middle, lowFour, topFour, Fin.snoc_last]

lemma middle_in_four (hy : Inner K.lo K.top y) (hη : η0 ≤ η1) : middle (lowFour K η0) (topFour K η1) ∈ InFour K η0 η1 := by
  rw [in_four, middle_init, middle_last]
  refine ⟨middle_inner hy.within, ?_⟩
  rcases hη.eq_or_lt with e | e
  · left; exact ⟨e, by rw [← e]; ring⟩
  · right; constructor <;> linarith

/-- **Theorem 47, part 1, by `h`, `c`, `s` and `η`**: the same with `S̃°`, for a start at `z` whose `e` is between `η₀` and `η₁` inside the cell; then the last term is `4 μ / 2`. `λ₁ > 0` is asked for, that is that
`λ` is not 0 all over the cell: at `λ = 0` there is no `S̃` (`no_number_at_zero`). Nothing is asked at the ends of any of the four ranges. -/
theorem parabola_by_start (hp : Placed u w p a b k) (V : K.Valid u a k) (hK : K.hi 0 ≠ ⊤) (hl : 0 < K.l1)
    (hη : ∀ y, Inner K.lo K.top y → hazardAt (u k) z (K.point y).2.1 (K.point y).2.2 ∈ Icc η0 η1) (hf : ∀ q ∈ InFour K η0 η1, Bends (restFour z u w p a b k K) q (g q) (H q))
    {M D : Matrix (Fin 4) (Fin 4) ℝ} {μ : ℝ} (hμ : 0 ≤ μ)
    (hM : ∀ q ∈ InFour K η0 η1, ∀ j l, |halves (lowFour K η0) (topFour K η1) j * halves (lowFour K η0) (topFour K η1) l * H q (unit j) (unit l) - M j l| ≤ D j l)
    (hT : (loweredBy M D μ).PosSemidef) (ε : Fin 4 → ℝ) (hy : K.Has y) (hq : Good a (K.point y)) :
    looseLow u w p a b k K + floorOf (restBy z u w p a b k K (K.point (middle K.lo K.top)) ((η0 + η1) / 2))
      (fun j => halves (lowFour K η0) (topFour K η1) j * g (middle (lowFour K η0) (topFour K η1)) (unit j)) (loweredBy M D μ) μ ε ≤ sumAt u w p a b k (K.point y) := by
  have mid := middle_inner ((V.has_iff hK).mp hy)
  refine floor_to_sides hp V hK (fun x hx => ?_) hy hq
  rw [split_loose (K := K)]
  refine add_le_add (loose_low hp V ((V.has_iff hK).mpr hx.within) (inner_good hp V hK hy hq hx)) ?_
  have ex := hη x hx
  have pos := rate_inside V hK hl hx
  have vx := (V.has_iff hK).mpr hx.within
  have gx : Good a (K.point x) := inner_good hp V hK hy hq hx
  have e2 : restFour z u w p a b k K (middle (lowFour K η0) (topFour K η1)) = restBy z u w p a b k K (K.point (middle K.lo K.top)) ((η0 + η1) / 2) := by
    rw [restFour, middle_init, middle_last, mid.held]
  -- for an `η` inside its range
  have inside : ∀ η, (η0 = η1 ∧ η = η0 ∨ η0 < η ∧ η < η1) → floorOf (restBy z u w p a b k K (K.point (middle K.lo K.top)) ((η0 + η1) / 2))
      (fun j => halves (lowFour K η0) (topFour K η1) j * g (middle (lowFour K η0) (topFour K η1)) (unit j)) (loweredBy M D μ) μ ε ≤ restBy z u w p a b k K (K.point x) η := fun η h => by
    have inq : (Fin.snoc (α := fun _ => ℝ) x η : Fin 4 → ℝ) ∈ InFour K η0 η1 := in_four.mpr ⟨by rw [Fin.init_snoc]; exact hx, by rw [Fin.snoc_last]; exact h⟩
    have := parabola_below_any (I := InFour K η0 η1) inner_convex (middle_in_four hx (ex.1.trans ex.2)) (fun _ hq => Inner.within hq) hf hμ hM hT ε inq
    have e1 : restFour z u w p a b k K (Fin.snoc (α := fun _ => ℝ) x η) = restBy z u w p a b k K (K.point x) η := by rw [restFour, Fin.init_snoc, Fin.snoc_last, hx.held]
    rwa [e1, e2] at this
  rw [← rest_by_start z pos.ne']
  rcases (ex.1.trans ex.2).eq_or_lt with e | e
  · exact inside _ (Or.inl ⟨e, le_antisymm (ex.2.trans e.ge) ex.1⟩)
  · -- `e(a)` can be at an end of the range
    have co : ContinuousAt (fun η => restBy z u w p a b k K (K.point x) η) (hazardAt (u k) z (K.point x).2.1 (K.point x).2.2) := by
      unfold restBy
      refine tendsto_finsetSum _ fun i _ => ContinuousAt.mul continuousAt_const (ContinuousAt.pow (ContinuousAt.sub ?_ continuousAt_const) 2)
      exact chanceBy_continuous pos gx.1.2.2.1 (hp.within gx.1.2.2.2) (hp.start k) (hp.start i) (hp.finish i)
    have cl : hazardAt (u k) z (K.point x).2.1 (K.point x).2.2 ∈ closure (Ioo η0 η1) := by rw [closure_Ioo e.ne]; exact ex
    have : (𝓝[Ioo η0 η1] hazardAt (u k) z (K.point x).2.1 (K.point x).2.2).NeBot := mem_closure_iff_nhdsWithin_neBot.mp cl
    exact ge_of_tendsto (co.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioo η0 η1))) (by filter_upwards [self_mem_nhdsWithin] with η hη using inside η (Or.inr hη))

/-- **Theorem 47, part 2, by the four numbers**, inside their ranges. -/
theorem slope_of_rest_by_start (hf : ∀ q ∈ InFour K η0 η1, Bends (restFour z u w p a b k K) q (g q) (H q)) (j : Fin 4) {B : Fin 4 → ℝ}
    (hB : ∀ q ∈ InFour K η0 η1, ∀ l, |H q (unit j) (unit l)| ≤ B l) {q : Fin 4 → ℝ} (hq : q ∈ InFour K η0 η1) :
    |g q (unit j) - g (middle (lowFour K η0) (topFour K η1)) (unit j)| ≤ ∑ l, B l * halves (lowFour K η0) (topFour K η1) l :=
  slope_over_box (I := InFour K η0 η1) inner_convex (middle_inner (Inner.within hq)) (fun _ hq => Inner.within hq) hf j hB hq

/-- **Theorem 47, part 2, the chain rule.** At a point inside the cell, where `S̃°` has the slopes `g`, and `e` at the start has the slope `d` by the `j` th of `h`, `c` and `s` (a side of some length), the slope of
the sum of the squares of these points by that number is `S̃ j + S̃ η d`. -/
theorem slopes_by_start {G : (Fin 4 → ℝ) → ℝ} {H' : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ} (hy : Inner K.lo K.top y) {j : Fin 3} (hj : K.lo j ≠ K.top j) (hl : 0 < (K.point y).2.1)
    (hf : Bends (restFour z u w p a b k K) (Fin.snoc (α := fun _ => ℝ) y (hazardAt (u k) z (K.point y).2.1 (K.point y).2.2)) G H') {d : ℝ}
    (hd : HasDerivAt (fun t => hazardAt (u k) z (K.point (Function.update y j t)).2.1 (K.point (Function.update y j t)).2.2) d (y j)) :
    HasDerivAt (fun t => restAt u w p a b k K (K.point (Function.update y j t))) (G (unit j.castSucc) + G (unit (Fin.last 3)) * d) (y j) := by
  obtain ⟨Q, h1, h2⟩ := hf.slope
  have self : Function.update y j (y j) = y := Function.update_eq_self j y
  set c : ℝ → Fin 4 → ℝ := fun t => Fin.snoc (α := fun _ => ℝ) (Function.update y j t) (hazardAt (u k) z (K.point (Function.update y j t)).2.1 (K.point (Function.update y j t)).2.2) with hc
  have c0 : c (y j) = Fin.snoc (α := fun _ => ℝ) y (hazardAt (u k) z (K.point y).2.1 (K.point y).2.2) := by simp only [hc, self]
  have dc : HasDerivAt c (unit j.castSucc + d • unit (Fin.last 3)) (y j) := by
    rw [hasDerivAt_pi]
    refine Fin.lastCases ?_ fun l => ?_
    · simp only [hc, Fin.snoc_last]
      refine hd.congr_deriv ?_
      rw [Pi.add_apply, Pi.smul_apply, unit_ne (Fin.castSucc_ne_last j).symm, unit_self, zero_add, smul_eq_mul, mul_one]
    · simp only [hc, Fin.snoc_castSucc]
      rcases eq_or_ne l j with rfl | n
      · simp only [Function.update_self]
        refine (hasDerivAt_id _).congr_deriv ?_
        rw [Pi.add_apply, Pi.smul_apply, unit_self, unit_ne (Fin.castSucc_ne_last l), smul_zero, add_zero]
      · simp only [Function.update_of_ne n]
        refine (hasDerivAt_const _ _).congr_deriv ?_
        rw [Pi.add_apply, Pi.smul_apply, unit_ne fun e => n (Fin.castSucc_injective 3 e), unit_ne (Fin.castSucc_ne_last l), smul_zero, add_zero]
  rw [← c0] at h1
  have D := h1.comp_hasDerivAt (y j) dc
  have value : Q (unit j.castSucc + d • unit (Fin.last 3)) = G (unit j.castSucc) + G (unit (Fin.last 3)) * d := by
    rw [map_add, map_smul, h2, h2, smul_eq_mul, mul_comm d]
  rw [value] at D
  refine D.congr_of_eventuallyEq ?_
  have rate : Continuous fun t => (K.point (Function.update y j t)).2.1 := by
    have e : Continuous fun t => Function.update y j t := continuous_const.update j continuous_id
    have e1 := (continuous_apply 1).comp e
    have e2 := (continuous_apply 2).comp e
    unfold Cell.point
    cases K.piece.kind
    · exact e1.add e2
    · exact (continuous_const.sub e1).mul e2
    · exact e1
  have pos : ∀ᶠ t in 𝓝 (y j), 0 < (K.point (Function.update y j t)).2.1 := rate.continuousAt.eventually (lt_mem_nhds (by simp only [self]; exact hl))
  filter_upwards [pos] with t ht
  have held : hold K.lo K.top (Function.update y j t) = Function.update y j t := by
    have := hy.held
    ext l; rw [hold]; split_ifs with e
    · have n : l ≠ j := fun q => hj (q ▸ e)
      rw [Function.update_of_ne n]; have := congrFun this l; rwa [hold, ite_eq_left e] at this
    · rfl
  simp only [Function.comp_apply, restFour, hc, Fin.init_snoc, Fin.snoc_last, held]
  exact (rest_by_start z ht.ne').symm

/-- **And by `h`** it is `S̃ h`: `e` at the start is no function of `h`. -/
theorem slope_by_start_height {G : (Fin 4 → ℝ) → ℝ} {H' : (Fin 4 → ℝ) → (Fin 4 → ℝ) → ℝ} (hy : Inner K.lo K.top y) (hj : K.lo 0 ≠ K.top 0) (hl : 0 < (K.point y).2.1)
    (hf : Bends (restFour z u w p a b k K) (Fin.snoc (α := fun _ => ℝ) y (hazardAt (u k) z (K.point y).2.1 (K.point y).2.2)) G H') :
    HasDerivAt (fun t => restAt u w p a b k K (K.point (Function.update y 0 t))) (G (unit 0)) (y 0) := by
  have := slopes_by_start hy hj hl hf (d := 0) (by simp only [point_height]; exact hasDerivAt_const _ _)
  simpa using this

end Four

end Cells

end Surpyval.MeasureOffsetWindowSquares
