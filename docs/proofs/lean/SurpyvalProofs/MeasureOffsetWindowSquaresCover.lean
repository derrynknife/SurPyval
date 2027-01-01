import SurpyvalProofs.MeasureOffsetWindowSquaresCells
import SurpyvalProofs.MeasureOffsetSquaresBest

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: following the best through a cover

What the proof of Theorem 48 of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows") rests on.

`Finished S u a k Put K` says that the cell `K` was dealt with in finitely many steps of the page, and that every cell that was put by in the end has the property `Put`. Its five ways are the
five steps: put by; cut in two across a side (`below`, `above`); along a side by which `S` rises strictly, with a slope above 0 at the lower face unless that is at `h = 0` or `s = low`
(`LowEnd`), to that face if it is at one of these, and to nothing if not; the same where `S` falls (`HighEnd`: `s = high`, or `c = 1` in a slow cell); and in its place a cell of another piece
that has all its laws. (The page asks for the last one that the cell is at the end `s = high` of its piece, which is not needed.)

* `corner_lower`: at `λ = s = 0`, the corner where a fast and a slow piece meet, a slope in `λ` above 0 gives a lower law beside it, by Theorem 43, part 4.
* `rise_step` and `fall_step`: a point of a cell at which `S` is no more than at any other point of the box is on the face that is put in the place of the cell.
* `follow_point` and `follow_near`: such a point, or laws with an `S` as near to the lowest as one likes, are in a cell that is put by in the end.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (lower_after lower_before)

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {ι : Type*} [Fintype ι]

/-! ## The steps -/

/-- The cell has no point of `Z`. -/
def Cell.NoZed (K : Cell) (a : ι → WithTop ℝ) : Prop := ∀ y, K.Has y → K.point y ∉ Zed a

/-- The two halves of a cell that is cut across a side, and its two faces by a number. -/
noncomputable def Cell.below (K : Cell) (j : Fin 3) (t : ℝ) : Cell := ⟨K.piece, K.lo, Function.update K.hi j t⟩
noncomputable def Cell.above (K : Cell) (j : Fin 3) (t : ℝ) : Cell := ⟨K.piece, Function.update K.lo j t, K.hi⟩
noncomputable def Cell.lowFace (K : Cell) (j : Fin 3) : Cell := K.below j (K.lo j)
noncomputable def Cell.highFace (K : Cell) (j : Fin 3) : Cell := K.above j ((K.hi j).untopD 0)

/-- `S` rises strictly with the `j` th number all over the cell, or falls. -/
def Cell.Rises (K : Cell) (S : ℝ × ℝ × ℝ → ℝ) (j : Fin 3) : Prop :=
  ∀ y, K.Has y → ∀ t : ℝ, y j < t → (t : WithTop ℝ) ≤ K.hi j → S (K.point y) < S (K.point (Function.update y j t))
def Cell.Falls (K : Cell) (S : ℝ × ℝ × ℝ → ℝ) (j : Fin 3) : Prop :=
  ∀ y, K.Has y → ∀ t : ℝ, y j < t → (t : WithTop ℝ) ≤ K.hi j → S (K.point (Function.update y j t)) < S (K.point y)

/-- The slope of `S` by the `j` th number, from within the side, is above 0 at the lower face; and it is below 0 at the upper one. -/
def Cell.SlopeUp (K : Cell) (S : ℝ × ℝ × ℝ → ℝ) (j : Fin 3) : Prop :=
  ∀ y, K.Has y → y j = K.lo j → ∃ d, 0 < d ∧ HasDerivWithinAt (fun t => S (K.point (Function.update y j t))) d (Ici (y j)) (y j)
def Cell.SlopeDown (K : Cell) (S : ℝ × ℝ × ℝ → ℝ) (j : Fin 3) : Prop :=
  ∀ y, K.Has y → (y j : WithTop ℝ) = K.hi j → ∃ d, d < 0 ∧ HasDerivWithinAt (fun t => S (K.point (Function.update y j t))) d (Iic (y j)) (y j)

/-- The lower face by `j` is at `h = 0` or at the start of the piece; the upper face is at the end of the piece, or at `c = 1` of a slow one. -/
def Cell.LowEnd (K : Cell) (j : Fin 3) : Prop := (j = 0 ∧ K.lo 0 = 0) ∨ (j = 2 ∧ K.lo 2 = K.piece.low)
def Cell.HighEnd (K : Cell) (j : Fin 3) : Prop := (j = 2 ∧ K.hi 2 = K.piece.high) ∨ (j = 1 ∧ K.piece.kind = .slow ∧ K.hi 1 = 1)

/-- The cell is dealt with by finitely many of the steps of the page, and every cell that is put by in the end has the property `Put`. -/
inductive Finished (S : ℝ × ℝ × ℝ → ℝ) (u : ι → ℝ) (a : ι → WithTop ℝ) (k : ι) (Put : Cell → Prop) : Cell → Prop
  | putBy (K : Cell) : Put K → Finished S u a k Put K
  | cut (K : Cell) (j : Fin 3) (t : ℝ) : K.lo j ≤ t → (t : WithTop ℝ) ≤ K.hi j → Finished S u a k Put (K.below j t) → Finished S u a k Put (K.above j t) → Finished S u a k Put K
  | rises (K : Cell) (j : Fin 3) : K.hi 0 ≠ ⊤ → K.NoZed a → (K.lo j : WithTop ℝ) < K.hi j → K.Rises S j → (¬K.LowEnd j → K.SlopeUp S j) →
      (K.LowEnd j → Finished S u a k Put (K.lowFace j)) → Finished S u a k Put K
  | falls (K : Cell) (j : Fin 3) : K.hi 0 ≠ ⊤ → K.NoZed a → (K.lo j : WithTop ℝ) < K.hi j → K.Falls S j → (¬K.HighEnd j → K.SlopeDown S j) →
      (K.HighEnd j → Finished S u a k Put (K.highFace j)) → Finished S u a k Put K
  | other (K K' : Cell) : K'.Valid u a k → (∀ y, K.Has y → ∃ y', K'.Has y' ∧ K'.point y' = K.point y) → Finished S u a k Put K' → Finished S u a k Put K

section Steps

variable {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ} {T : ℝ}

/-- `S` at a point of the box. -/
noncomputable def sumAt (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (q : ℝ × ℝ × ℝ) : ℝ := seenSquares u w p a b k q.1 q.2.1 q.2.2

lemma sumAt_nonneg (hp : Placed u w p a b k) (q : ℝ × ℝ × ℝ) : 0 ≤ sumAt u w p a b k q := Finset.sum_nonneg fun i _ => mul_nonneg (hp.weight i).le (sq_nonneg _)

lemma Cell.Valid.part (V : K.Valid u a k) {lo : Fin 3 → ℝ} {hi : Fin 3 → WithTop ℝ} (h1 : ∀ j, K.lo j ≤ lo j) (h2 : ∀ j, hi j ≤ K.hi j) :
    (⟨K.piece, lo, hi⟩ : Cell).Valid u a k :=
  { fits := V.fits, height := V.height.trans (h1 0), rate := V.rate.trans (h1 1), rate_end := ne_top_of_le_ne_top V.rate_end (h2 1)
    slow := fun h => (h2 1).trans (V.slow h), low := V.low.trans (h1 2), high := (h2 2).trans V.high }

lemma Cell.Valid.below (V : K.Valid u a k) {j : Fin 3} {t : ℝ} (ht : (t : WithTop ℝ) ≤ K.hi j) : (K.below j t).Valid u a k :=
  V.part (fun _ => le_rfl) fun i => by
    rcases eq_or_ne i j with rfl | h
    · rwa [Function.update_self]
    · rw [Function.update_of_ne h]

lemma Cell.Valid.above (V : K.Valid u a k) {j : Fin 3} {t : ℝ} (ht : K.lo j ≤ t) : (K.above j t).Valid u a k :=
  V.part (fun i => by
    rcases eq_or_ne i j with rfl | h
    · rwa [Function.update_self]
    · rw [Function.update_of_ne h]) fun _ => le_rfl

lemma Cell.has_below {j : Fin 3} {t : ℝ} (hy : K.Has y) (h : y j ≤ t) : (K.below j t).Has y := fun i => by
  refine ⟨(hy i).1, ?_⟩
  simp only [Cell.below]
  rcases eq_or_ne i j with rfl | q
  · rw [Function.update_self]; exact WithTop.coe_le_coe.mpr h
  · rw [Function.update_of_ne q]; exact (hy i).2

lemma Cell.has_above {j : Fin 3} {t : ℝ} (hy : K.Has y) (h : t ≤ y j) : (K.above j t).Has y := fun i => by
  refine ⟨?_, (hy i).2⟩
  simp only [Cell.above]
  rcases eq_or_ne i j with rfl | q
  · rwa [Function.update_self]
  · rw [Function.update_of_ne q]; exact (hy i).1

lemma Cell.has_update {j : Fin 3} {t : ℝ} (hy : K.Has y) (h1 : K.lo j ≤ t) (h2 : (t : WithTop ℝ) ≤ K.hi j) : K.Has (Function.update y j t) := fun i => by
  rcases eq_or_ne i j with rfl | q
  · rw [Function.update_self]; exact ⟨h1, h2⟩
  · rw [Function.update_of_ne q]; exact hy i

lemma point_height (t : ℝ) : K.point (Function.update y 0 t) = (t, K.piece.kind.rate (y 1) (y 2), y 2) := by simp [Cell.point]
lemma point_rate (t : ℝ) : K.point (Function.update y 1 t) = (y 0, K.piece.kind.rate t (y 2), y 2) := by simp [Cell.point]
lemma point_place (t : ℝ) : K.point (Function.update y 2 t) = (y 0, K.piece.kind.rate (y 1) t, t) := by simp [Cell.point]

lemma good_of_pos {h l s : ℝ} (h0 : 0 ≤ h) (l0 : 0 < l) (s0 : 0 ≤ s) (s1 : s ≤ 1) : Good a (h, l, s) := ⟨⟨h0, l0.le, s0, s1⟩, fun q => l0.ne' q.1⟩

lemma slope_left {F : ℝ → ℝ} {d x : ℝ} (hF : DifferentiableAt ℝ F x) (h : HasDerivWithinAt F d (Ici x) x) (hd : 0 < d) : ∀ᶠ r in 𝓝[<] x, F r < F x := by
  have e : d = deriv F x := (uniqueDiffWithinAt_Ici x).eq_deriv _ h hF.hasDerivAt.hasDerivWithinAt
  exact lower_before hF.hasDerivAt (e ▸ hd)

lemma slope_right {F : ℝ → ℝ} {d x : ℝ} (hF : DifferentiableAt ℝ F x) (h : HasDerivWithinAt F d (Iic x) x) (hd : d < 0) : ∀ᶠ r in 𝓝[>] x, F r < F x := by
  have e : d = deriv F x := (uniqueDiffWithinAt_Iic x).eq_deriv _ h hF.hasDerivAt.hasDerivWithinAt
  exact lower_after hF.hasDerivAt (e ▸ hd)

lemma rate_smooth_place (κ : Kind) (c s : ℝ) : ContDiffAt ℝ 1 (fun t => (κ.rate c t, t)) s := by
  cases κ <;> (simp only [Kind.rate]; fun_prop)

lemma rate_is_smooth (κ : Kind) (c s : ℝ) : ContDiffAt ℝ 1 (fun t => κ.rate t s) c := by
  cases κ <;> (simp only [Kind.rate]; fun_prop)

/-- `S` along `s`, with `h` and `c` held, strictly inside the piece. -/
lemma smooth_by_place (hp : Placed u w p a b k) (V : K.Valid u a k) (hq : Good a (K.point y)) (h0 : K.piece.low < y 2) (h1 : y 2 < K.piece.high) :
    DifferentiableAt ℝ (fun t => sumAt u w p a b k (K.point (Function.update y 2 t))) (y 2) := by
  obtain ⟨cu, ca⟩ := V.fits.clear hp h0 h1
  simp only [point_place, sumAt]
  exact (ContDiffAt.comp (g := fun q : ℝ × ℝ => seenSquares u w p a b k (y 0) q.1 q.2) (f := fun t => (K.piece.kind.rate (y 1) t, t)) (y 2)
    (squares_smooth_in_law hp hq cu ca) (rate_smooth_place _ _ _)).differentiableAt one_ne_zero

/-- `S` along `c`, with `h` and `s` held, where `λ > 0`. -/
lemma smooth_by_rate (hp : Placed u w p a b k) (s0 : 0 ≤ y 2) (s1 : y 2 ≤ 1) (hl : 0 < K.piece.kind.rate (y 1) (y 2)) :
    DifferentiableAt ℝ (fun t => sumAt u w p a b k (K.point (Function.update y 1 t))) (y 1) := by
  simp only [point_rate, sumAt]
  exact (ContDiffAt.comp (g := fun l : ℝ => seenSquares u w p a b k (y 0) l (y 2)) (f := fun t => K.piece.kind.rate t (y 2)) (y 1)
    (squares_smooth_in_rate hp s0 s1 hl (y 0)) (rate_is_smooth _ _ _)).differentiableAt one_ne_zero

lemma smooth_by_height : DifferentiableAt ℝ (fun t => sumAt u w p a b k (K.point (Function.update y 0 t))) (y 0) := by
  simp only [point_height, sumAt]
  exact (squares_smooth_in_height).contDiffAt.differentiableAt one_ne_zero

/-- Beside a point that is not in `Z`, with the same `h` and `c`, there are others. -/
lemma good_beside (hp : Placed u w p a b k) (V : K.Valid u a k) (hy : K.Has y) (hq : Good a (K.point y)) {t : ℝ} (t0 : K.piece.low < t) (t1 : t < K.piece.high) :
    Good a (K.point (Function.update y 2 t)) := by
  obtain ⟨⟨h0, h1⟩, l1, -, s0, s1⟩ := V.within hy
  have tp : 0 < t := V.fits.low.trans_lt t0
  rw [point_place]
  refine ⟨⟨h0, Kind.rate_nonneg h1 tp.le (V.slow_le hy), tp.le, t1.le.trans V.fits.high⟩, fun ⟨z, i, hi⟩ => hq.2 ?_⟩
  simp only at z hi
  have back : Passed (y 2) (a i) := by
    by_contra c
    exact V.fits.ahead hp t1 i (fun q => c (q.mono (fun r hr => (hp.start_pos i r hr).le) l1)) hi
  cases hk : K.piece.kind with
  | fast => rw [hk] at z; simp only [Kind.rate] at z; linarith
  | slow =>
    rw [hk] at z; simp only [Kind.rate] at z
    have e : 1 - y 1 = 0 := (mul_eq_zero.mp z).resolve_right tp.ne'
    exact ⟨by simp [Cell.point, hk, Kind.rate, e], i, back⟩
  | passed =>
    rw [hk] at z
    exact ⟨by simp only [Cell.point, hk, Kind.rate] at z ⊢; exact z, i, back⟩

/-- **The corner `λ = s = 0`.** If `S` rises with `λ` from `(h, 0, 0)`, with a slope above 0, there is a lower law beside it: at `(h, s, s)` `S` is the same, and there its slope in `λ` is
near that one. -/
lemma corner_lower (hp : Placed u w p a b k) {h d : ℝ} (hq : Good a (h, 0, 0)) (hd : 0 < d) (D : HasDerivWithinAt (fun t => sumAt u w p a b k (h, t, 0)) d (Ici 0) 0) :
    ∃ q, Good a q ∧ sumAt u w p a b k q < sumAt u w p a b k (h, 0, 0) := by
  have np : ∀ i, ¬Passed 0 (a i) := hq.ahead rfl
  have ca : ∀ i, Clear 0 (a i) := fun i => by obtain ⟨y, e, _⟩ := not_passed (np i); rw [e]; simp [Clear]
  have C0 := squares_smooth_in_law hp hq (by simp) ca
  have C := C0.hasStrictFDerivAt (C0.differentiableAt one_ne_zero).hasFDerivAt one_ne_zero
  set Ψ : ℝ × ℝ → ℝ := fun q => seenSquares u w p a b k h q.1 q.2 with hΨ
  set L := fderiv ℝ Ψ (0, 0) with hL
  -- the slope in `λ`
  have e : L (1, 0) = d := by
    have l : HasDerivAt (fun t : ℝ => ((t, 0) : ℝ × ℝ)) (1, 0) 0 := (hasDerivAt_id 0).prodMk (hasDerivAt_const 0 0)
    have D' : HasDerivAt (fun t : ℝ => Ψ (t, 0)) (L (1, 0)) 0 := HasFDerivAt.comp_hasDerivAt (x := (0 : ℝ)) (f := fun t : ℝ => ((t, 0) : ℝ × ℝ)) C.hasFDerivAt l
    exact ((uniqueDiffWithinAt_Ici (0 : ℝ)).eq_deriv _ D'.hasDerivWithinAt D)
  have near := C.isLittleO.def (show 0 < d / 4 by linarith)
  have path : Tendsto (fun s : ℝ => (((s / 2, s), (s, s)) : (ℝ × ℝ) × ℝ × ℝ)) (𝓝[>] 0) (𝓝 (((0, 0), (0, 0)) : (ℝ × ℝ) × ℝ × ℝ)) := by
    have c : Continuous fun s : ℝ => (((s / 2, s), (s, s)) : (ℝ × ℝ) × ℝ × ℝ) := by fun_prop
    have t := c.tendsto 0
    simp only [zero_div] at t
    exact t.mono_left nhdsWithin_le_nhds
  have ahead : ∀ᶠ s in 𝓝[>] (0 : ℝ), ∀ i, ¬Passed s (a i) := by
    refine eventually_all.mpr fun i => ?_
    obtain ⟨y, e, _⟩ := not_passed (np i)
    rw [e]
    refine nhdsWithin_le_nhds ?_
    filter_upwards [(isOpen_lt (by fun_prop) continuous_const : IsOpen {s : ℝ | s * y < 1}).mem_nhds (by simp)] with s hs using not_le.mpr hs
  obtain ⟨s, hs, pa, s0, s1⟩ := ((path.eventually near).and (ahead.and (Ioo_mem_nhdsGT zero_lt_one))).exists
  refine ⟨(h, s / 2, s), good_of_pos hq.1.1 (by linarith) s0.le s1.le, ?_⟩
  have same : Ψ (s, s) = Ψ (0, 0) := Finset.sum_congr rfl fun i _ => by
    simp only; rw [level_line s0.le (hp.start k) (hp.start i) (hp.finish i) (pa k) (pa i)]
  have dif : ((s / 2, s) : ℝ × ℝ) - (s, s) = (-(s / 2)) • (1, 0) := by ext <;> simp; ring
  simp only at hs
  rw [dif, map_smul, e, norm_smul, same, Real.norm_eq_abs, Real.norm_eq_abs, abs_neg, abs_of_pos (by linarith : 0 < s / 2), smul_eq_mul] at hs
  have n1 : ‖((1 : ℝ), (0 : ℝ))‖ = 1 := by simp [Prod.norm_def]
  rw [n1, mul_one] at hs
  have := (abs_le.mp hs).2
  have : Ψ (s / 2, s) < Ψ (0, 0) := by nlinarith
  exact this

variable (hp : Placed u w p a b k) (low : ∀ q, Good a q → T ≤ sumAt u w p a b k q)

include hp low in
/-- **Where `S` rises.** A point of the cell with the lowest `S` is on the lower face, and that is at `h = 0` or at the start of the piece. -/
theorem rise_step (V : K.Valid u a k) (hz : K.NoZed a) {j : Fin 3} (side : (K.lo j : WithTop ℝ) < K.hi j) (R : K.Rises (sumAt u w p a b k) j)
    (slope : ¬K.LowEnd j → K.SlopeUp (sumAt u w p a b k) j) (hy : K.Has y) (hT : sumAt u w p a b k (K.point y) = T) : K.LowEnd j ∧ (K.lowFace j).Has y := by
  have good : ∀ y, K.Has y → Good a (K.point y) := fun y hy => ⟨V.in_box hy, hz y hy⟩
  have at_low : y j = K.lo j := by
    by_contra c
    have lt : K.lo j < y j := lt_of_le_of_ne (hy j).1 (Ne.symm c)
    have hy' := Cell.has_update (j := j) (t := K.lo j) hy le_rfl side.le
    have r := R _ hy' (y j) (by rwa [Function.update_self]) (hy j).2
    rw [Function.update_idem, Function.update_eq_self, hT] at r
    exact absurd (low _ (good _ hy')) (not_le.mpr r)
  refine ⟨?_, Cell.has_below hy at_low.le⟩
  by_contra ends
  obtain ⟨d, hd, D⟩ := slope ends y hy at_low
  obtain ⟨⟨h0, c0⟩, l1, l2, s0, s1⟩ := V.within hy
  have gq := good y hy
  -- a lower point beside it cannot be
  have no : ∀ q, Good a q → ¬sumAt u w p a b k q < T := fun q hq => not_lt.mpr (low q hq)
  have self : ∀ j, sumAt u w p a b k (K.point (Function.update y j (y j))) = T := fun j => by rw [Function.update_eq_self, hT]
  fin_cases j
  · -- `h`
    simp only [Fin.zero_eta] at *
    have pos : 0 < y 0 := by
      refine lt_of_le_of_ne h0 fun e => ends (Or.inl ⟨rfl, by rw [← at_low, ← e]⟩)
    obtain ⟨t, lt, t0, t1⟩ := ((slope_left smooth_by_height D hd).and (Ioo_mem_nhdsLT pos)).exists
    rw [self] at lt
    refine no _ ?_ lt
    rw [point_height]
    exact ⟨⟨t0.le, gq.1.2⟩, gq.2⟩
  · -- `c`
    simp only [Fin.mk_one] at *
    have lowers : 0 < K.piece.kind.rate (y 1) (y 2) → (∀ᶠ t in 𝓝[<] (y 1), 0 < K.piece.kind.rate t (y 2)) → False := fun hl ev => by
      obtain ⟨t, lt, tp⟩ := ((slope_left (smooth_by_rate hp s0 s1 hl) D hd).and ev).exists
      rw [self] at lt
      refine no _ ?_ lt
      rw [point_rate]; exact good_of_pos h0 tp s0 s1
    cases hk : K.piece.kind with
    | fast =>
      rw [hk] at lowers
      simp only [Kind.rate] at lowers
      rcases (add_nonneg c0 s0).eq_or_lt with z | z
      · have z1 : y 1 = 0 := by linarith
        have z2 : y 2 = 0 := by linarith
        have f : (fun t => sumAt u w p a b k (K.point (Function.update y 1 t))) = fun t => sumAt u w p a b k (y 0, t, 0) := funext fun t => by
          rw [point_rate, hk, z2]; simp [Kind.rate]
        rw [f, z1] at D
        have e : K.point y = (y 0, 0, 0) := by simp [Cell.point, hk, Kind.rate, z1, z2]
        obtain ⟨q, g1, g2⟩ := corner_lower hp (e ▸ gq) hd D
        rw [← e, hT] at g2
        exact no q g1 g2
      · exact lowers z (nhdsWithin_le_nhds ((by fun_prop : Continuous fun t : ℝ => t + y 2).continuousAt.eventually (lt_mem_nhds z)))
    | slow =>
      rw [hk] at lowers
      simp only [Kind.rate] at lowers
      rcases s0.eq_or_lt with z | z
      · have f : (fun t => sumAt u w p a b k (K.point (Function.update y 1 t))) = fun _ => sumAt u w p a b k (y 0, 0, 0) := funext fun t => by
          rw [point_rate, hk, ← z]; simp [Kind.rate]
        rw [f] at D
        exact hd.ne' ((uniqueDiffWithinAt_Ici (y 1)).eq_deriv _ D (hasDerivWithinAt_const _ _ _))
      · have c1 : y 1 < 1 := by
          have := side.trans_le (V.slow hk); rw [← at_low] at this; exact WithTop.coe_lt_coe.mp this
        have z : 0 < (1 - y 1) * y 2 := mul_pos (by linarith) z
        exact lowers z (nhdsWithin_le_nhds ((by fun_prop : Continuous fun t : ℝ => (1 - t) * y 2).continuousAt.eventually (lt_mem_nhds z)))
    | passed =>
      rw [hk] at lowers
      simp only [Kind.rate] at lowers
      have z : 0 < y 1 := by
        refine lt_of_le_of_ne c0 fun e => gq.2 ⟨by simp [Cell.point, hk, Kind.rate, ← e], k, ?_⟩
        exact (V.fits.kind.mp hk).mono (fun r hr => (hp.start_pos k r hr).le) l1
      exact lowers z (nhdsWithin_le_nhds (lt_mem_nhds z))
  · -- `s`
    simp only [Fin.reduceFinMk] at *
    have b0 : K.piece.low < y 2 := lt_of_le_of_ne l1 fun e => ends (Or.inr ⟨rfl, by rw [← at_low, ← e]⟩)
    have b1 : y 2 < K.piece.high := by have := side.trans_le V.high; rw [← at_low] at this; exact WithTop.coe_lt_coe.mp this
    obtain ⟨t, lt, t0, t1⟩ := ((slope_left (smooth_by_place hp V gq b0 b1) D hd).and (Ioo_mem_nhdsLT b0)).exists
    rw [self] at lt
    exact no _ (good_beside hp V hy gq t0 (t1.trans b1)) lt

include hp low in
/-- **Where `S` falls.** A point of the cell with the lowest `S` is on the upper face, and that is at the end of the piece, or at `c = 1` of a slow one. -/
theorem fall_step (V : K.Valid u a k) (hfin : K.hi 0 ≠ ⊤) (hz : K.NoZed a) {j : Fin 3} (side : (K.lo j : WithTop ℝ) < K.hi j) (R : K.Falls (sumAt u w p a b k) j)
    (slope : ¬K.HighEnd j → K.SlopeDown (sumAt u w p a b k) j) (hy : K.Has y) (hT : sumAt u w p a b k (K.point y) = T) :
    K.HighEnd j ∧ (K.highFace j).Has y ∧ K.lo j ≤ (K.hi j).untopD 0 := by
  have good : ∀ y, K.Has y → Good a (K.point y) := fun y hy => ⟨V.in_box hy, hz y hy⟩
  have fin : ∀ j, K.hi j ≠ ⊤ := fun j => by
    fin_cases j
    exacts [hfin, V.rate_end, ne_top_of_le_ne_top WithTop.coe_ne_top V.high]
  obtain ⟨t, ht⟩ := WithTop.ne_top_iff_exists.mp (fin j)
  have t0 : K.lo j < t := by rw [← ht] at side; exact WithTop.coe_lt_coe.mp side
  have at_high : y j = t := by
    by_contra c
    have yt : y j ≤ t := by have := (hy j).2; rw [← ht] at this; exact WithTop.coe_le_coe.mp this
    have r := R _ hy t (lt_of_le_of_ne yt c) ht.le
    rw [hT] at r
    exact absurd (low _ (good _ (Cell.has_update hy t0.le ht.le))) (not_le.mpr r)
  have un : (K.hi j).untopD 0 = t := by rw [← ht]; rfl
  refine ⟨?_, Cell.has_above hy (by rw [un, at_high]), by rw [un]; exact t0.le⟩
  by_contra ends
  obtain ⟨d, hd, D⟩ := slope ends y hy (by rw [at_high, ht])
  obtain ⟨⟨h0, c0⟩, l1, l2, s0, s1⟩ := V.within hy
  have gq := good y hy
  have no : ∀ q, Good a q → ¬sumAt u w p a b k q < T := fun q hq => not_lt.mpr (low q hq)
  have self : ∀ j, sumAt u w p a b k (K.point (Function.update y j (y j))) = T := fun j => by rw [Function.update_eq_self, hT]
  fin_cases j
  · simp only [Fin.zero_eta] at *
    obtain ⟨r, lt, r0⟩ := ((slope_right smooth_by_height D hd).and self_mem_nhdsWithin).exists
    rw [self] at lt
    refine no _ ?_ lt
    rw [point_height]
    exact ⟨⟨h0.trans (le_of_lt r0), gq.1.2⟩, gq.2⟩
  · simp only [Fin.mk_one] at *
    have cp : 0 < y 1 := by rw [at_high]; exact V.rate.trans_lt t0
    have lowers : 0 < K.piece.kind.rate (y 1) (y 2) → (∀ᶠ t in 𝓝[>] (y 1), 0 < K.piece.kind.rate t (y 2)) → False := fun hl ev => by
      obtain ⟨t, lt, tp⟩ := ((slope_right (smooth_by_rate hp s0 s1 hl) D hd).and ev).exists
      rw [self] at lt
      refine no _ ?_ lt
      rw [point_rate]; exact good_of_pos h0 tp s0 s1
    cases hk : K.piece.kind with
    | fast =>
      rw [hk] at lowers
      simp only [Kind.rate] at lowers
      have z : 0 < y 1 + y 2 := by linarith
      exact lowers z (nhdsWithin_le_nhds ((by fun_prop : Continuous fun t : ℝ => t + y 2).continuousAt.eventually (lt_mem_nhds z)))
    | slow =>
      rw [hk] at lowers
      simp only [Kind.rate] at lowers
      rcases s0.eq_or_lt with z | z
      · have f : (fun t => sumAt u w p a b k (K.point (Function.update y 1 t))) = fun _ => sumAt u w p a b k (y 0, 0, 0) := funext fun t => by
          rw [point_rate, hk, ← z]; simp [Kind.rate]
        rw [f] at D
        exact hd.ne ((uniqueDiffWithinAt_Iic (y 1)).eq_deriv _ D (hasDerivWithinAt_const _ _ _))
      · have c1 : y 1 < 1 := by
          refine lt_of_le_of_ne (V.slow_le hy hk) fun e => ends (Or.inr ⟨rfl, hk, ?_⟩)
          rw [← ht, ← at_high, e]; rfl
        have z : 0 < (1 - y 1) * y 2 := mul_pos (by linarith) z
        exact lowers z (nhdsWithin_le_nhds ((by fun_prop : Continuous fun t : ℝ => (1 - t) * y 2).continuousAt.eventually (lt_mem_nhds z)))
    | passed =>
      rw [hk] at lowers
      simp only [Kind.rate] at lowers
      exact lowers cp (nhdsWithin_le_nhds (lt_mem_nhds cp))
  · simp only [Fin.reduceFinMk] at *
    have b0 : K.piece.low < y 2 := by rw [at_high]; exact V.low.trans_lt t0
    have b1 : y 2 < K.piece.high := lt_of_le_of_ne l2 fun e => ends (Or.inl ⟨rfl, by rw [← ht, ← at_high, e]⟩)
    obtain ⟨t, lt, t0, t1⟩ := ((slope_right (smooth_by_place hp V gq b0 b1) D hd).and (Ioo_mem_nhdsGT b1)).exists
    rw [self] at lt
    exact no _ (good_beside hp V hy gq (b0.trans t0) t1) lt

/-! ## Following -/

/-- The cell has members with an `S` as near to `T` as one likes. -/
def Near (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (T : ℝ) (K : Cell) : Prop :=
  ∀ ε > 0, ∃ y, K.Has y ∧ K.point y ∈ inside ∧ sumAt u w p a b k (K.point y) < T + ε

include hp low in
/-- A point with the lowest `S` is in a cell that is put by in the end. -/
theorem follow_point {Put : Cell → Prop} (F : Finished (sumAt u w p a b k) u a k Put K) (V : K.Valid u a k) (hy : K.Has y) (hT : sumAt u w p a b k (K.point y) = T) :
    ∃ K', Put K' ∧ K'.Valid u a k ∧ ∃ y', K'.Has y' ∧ K'.point y' = K.point y := by
  induction F generalizing y with
  | putBy K h => exact ⟨K, h, V, y, hy, rfl⟩
  | cut K j t h1 h2 _ _ i1 i2 =>
    rcases le_total (y j) t with q | q
    · exact i1 (V.below h2) (Cell.has_below hy q) hT
    · exact i2 (V.above h1) (Cell.has_above hy q) hT
  | rises K j _ hz side R slope _ i =>
    obtain ⟨e, f⟩ := rise_step hp low V hz side R slope hy hT
    exact i e (V.below side.le) f hT
  | falls K j hfin hz side R slope _ i =>
    obtain ⟨e, f, n⟩ := fall_step hp low V hfin hz side R slope hy hT
    exact i e (V.above n) f hT
  | other K K' V' h _ i =>
    obtain ⟨y', h1, h2⟩ := h y hy
    obtain ⟨K'', g1, g2, y'', g3, g4⟩ := i V' h1 (by rw [h2, hT])
    exact ⟨K'', g1, g2, y'', g3, g4.trans h2⟩

lemma point_continuous : Continuous K.point := by
  unfold Cell.point
  cases K.piece.kind <;> (simp only [Kind.rate]; fun_prop)

include hp low in
/-- A bounded cell without a point of `Z` that has members with an `S` near the lowest has a point with the lowest. -/
theorem lowest_within (V : K.Valid u a k) (hfin : K.hi 0 ≠ ⊤) (hz : K.NoZed a) (hn : Near u w p a b k T K) : ∃ y, K.Has y ∧ sumAt u w p a b k (K.point y) = T := by
  have fin : ∀ j, K.hi j ≠ ⊤ := fun j => by
    fin_cases j
    exacts [hfin, V.rate_end, ne_top_of_le_ne_top WithTop.coe_ne_top V.high]
  have e : {y | K.Has y} = Set.pi univ fun j => Icc (K.lo j) ((K.hi j).untopD 0) := by
    ext y
    simp only [Set.mem_ofPred_eq, Set.mem_pi, mem_univ, true_implies, Cell.Has, mem_Icc]
    refine forall_congr' fun j => and_congr_right fun _ => ?_
    obtain ⟨t, ht⟩ := WithTop.ne_top_iff_exists.mp (fin j)
    rw [← ht]; exact WithTop.coe_le_coe
  have cpt : IsCompact {y | K.Has y} := by rw [e]; exact isCompact_univ_pi fun j => isCompact_Icc
  have cont : ContinuousOn (fun y => sumAt u w p a b k (K.point y)) {y | K.Has y} := fun y hy =>
    (seenSquares_continuous hp ⟨V.in_box hy, hz y hy⟩).comp point_continuous.continuousWithinAt fun z hz => V.in_box hz
  obtain ⟨y0, hy0, -⟩ := hn 1 one_pos
  obtain ⟨y, hy, m⟩ := cpt.exists_isMinOn ⟨y0, hy0⟩ cont
  refine ⟨y, hy, le_antisymm (le_of_forall_pos_lt_add fun ε hε => ?_) (low _ ⟨V.in_box hy, hz y hy⟩)⟩
  obtain ⟨z, h1, -, h2⟩ := hn ε hε
  exact (isMinOn_iff.mp m z h1).trans_lt h2

include hp low in
/-- **What follows the best.** If a cell has members with an `S` as near to the lowest as one likes, so has one of the cells that are put by in the end, or one of these has a point
that is not in `Z` with the lowest `S`. -/
theorem follow_near {Put : Cell → Prop} (F : Finished (sumAt u w p a b k) u a k Put K) (V : K.Valid u a k) (hn : Near u w p a b k T K) :
    ∃ K', Put K' ∧ K'.Valid u a k ∧ (Near u w p a b k T K' ∨ ∃ y, K'.Has y ∧ Good a (K'.point y) ∧ sumAt u w p a b k (K'.point y) = T) := by
  -- at a third or a fourth step there is a point with the lowest `S`, which is followed from there
  have stop : ∀ {K : Cell}, Finished (sumAt u w p a b k) u a k Put K → K.Valid u a k → K.hi 0 ≠ ⊤ → K.NoZed a → Near u w p a b k T K →
      ∃ K', Put K' ∧ K'.Valid u a k ∧ (Near u w p a b k T K' ∨ ∃ y, K'.Has y ∧ Good a (K'.point y) ∧ sumAt u w p a b k (K'.point y) = T) := fun {K} F V hfin hz hn => by
    obtain ⟨y, hy, hT⟩ := lowest_within hp low V hfin hz hn
    obtain ⟨K', h1, h2, y', h3, h4⟩ := follow_point hp low F V hy hT
    exact ⟨K', h1, h2, Or.inr ⟨y', h3, h4 ▸ ⟨V.in_box hy, hz y hy⟩, h4 ▸ hT⟩⟩
  induction F with
  | putBy K h => exact ⟨K, h, V, Or.inl hn⟩
  | cut K j t h1 h2 _ _ i1 i2 =>
    by_cases q : Near u w p a b k T (K.below j t)
    · exact i1 (V.below h2) q
    refine i2 (V.above h1) fun ε hε => ?_
    simp only [Near, not_forall, not_exists, not_and, not_lt] at q
    obtain ⟨ε', h', q⟩ := q
    obtain ⟨y, hy, g1, g2⟩ := hn (min ε ε') (lt_min hε h')
    rcases le_total (y j) t with r | r
    · exact absurd (q y (Cell.has_below hy r) g1) (not_le.mpr (g2.trans_le (add_le_add_right (min_le_right _ _) T)))
    · exact ⟨y, Cell.has_above hy r, g1, g2.trans_le (add_le_add_right (min_le_left _ _) T)⟩
  | rises K j hfin hz side R slope f _ => exact stop (.rises K j hfin hz side R slope f) V hfin hz hn
  | falls K j hfin hz side R slope f _ => exact stop (.falls K j hfin hz side R slope f) V hfin hz hn
  | other K K' V' h _ i =>
    refine i V' fun ε hε => ?_
    obtain ⟨y, hy, g1, g2⟩ := hn ε hε
    obtain ⟨y', h1, h2⟩ := h y hy
    exact ⟨y', h1, h2 ▸ g1, h2 ▸ g2⟩

end Steps

end Surpyval.MeasureOffsetWindowSquares
