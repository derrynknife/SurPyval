import SurpyvalProofs.MeasureOffsetWindowSquaresLaws

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: pieces, cells, and where the sum is smooth

For the section "An offset, and units seen through windows" of `docs/proofs/other_measures.rst`, what stands between its Theorems 43 and 44.

* `Kind`, `Piece`, `Piece.Fits`: a piece is a stretch `low ≤ s ≤ high` in which no start is passed and no age reached that was not from `low` on, but for those that are at `high` itself. It
  is fast (`λ = c + s`), slow (`λ = (1 - c) s`) or passed (`λ = c`), and it is passed exactly if the start of the pivot is passed at `low`. `pieces_cover`: the pieces between the cuts of
  the page cover the box.
* `Cell`: a part of a piece, with the sides `lo j ≤ y j ≤ hi j` of `y = (h, c, s)`; `hi` can be infinite for `h`. `Cell.point` is the point `(h, λ, s)`, `Cell.Valid` says that the
  cell is in its piece.
* `squares_smooth_in_law`, `squares_smooth_in_rate`, `squares_smooth_in_height`: `S` is continuously differentiable in `(λ, s)` where no start and no age is just reached (at `λ = 0` where no start
  is passed), in `λ` alone at every `λ > 0`, and in `h` alone everywhere.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N share)
open MeasureWindowSquares (gone)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {ι : Type*} [Fintype ι]

/-! ## Smooth -/

lemma gone_is_smooth : ContDiff ℝ 1 gone := by unfold gone; fun_prop

section One

variable {v u l s h : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ}

lemma clear_end (s0 : 0 ≤ s) (hu : s * u < 1) {c : ℝ} (hc : (c : WithBot ℝ) < (u : WithBot ℝ)) : s * c < 1 := proper_before s0 (WithBot.coe_lt_coe.mp hc).le hu

lemma start_end (ha : (u : WithTop ℝ) < a) {c : ℝ} (hc : (c : WithBot ℝ) < (u : WithBot ℝ)) : (c : WithTop ℝ) < a := (WithTop.coe_lt_coe.mpr (WithBot.coe_lt_coe.mp hc)).trans ha

/-- A chance is smooth in `λ` and `s` where no place is just reached. -/
lemma chance_smooth_in_law (s0 : 0 ≤ s) (l0 : 0 ≤ l) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ)) (cu : s * u ≠ 1)
    (cA : Clear s A) (ca : Clear s a) (z : l = 0 → ¬Passed s A ∧ ¬Passed s a) (h : ℝ) : ContDiffAt ℝ 1 (fun q : ℝ × ℝ => seenChance v A u a b h q.1 q.2) (l, s) := by
  rcases lt_or_gt_of_ne cu with hu | hu
  · have near : ∀ᶠ r : ℝ × ℝ in 𝓝 (l, s), r.2 * u < 1 := (isOpen_lt (by fun_prop) continuous_const : IsOpen {r : ℝ × ℝ | r.2 * u < 1}).mem_nhds hu
    have R := ratio_smooth s0 l0 hv cu hA ha cA ca z
    cases b with
    | bot =>
      refine (gone_is_smooth.contDiffAt.comp (l, s) ((contDiffAt_const (c := h)).mul R)).congr_of_eventuallyEq ?_
      filter_upwards [near] with r hr using chance_no_end hr
    | coe c =>
      have hc := clear_end s0 hu hb
      have ca' := start_end ha hb
      have C := ratio_smooth s0 l0 hv hc.ne hA ca' cA ca z
      have k : ∀ {g : ℝ × ℝ → ℝ}, ContDiffAt ℝ 1 g (l, s) → ContDiffAt ℝ 1 (fun r => kappa (h * g r)) (l, s) := fun hg =>
        kappa_smooth.contDiffAt.comp (l, s) ((contDiffAt_const (c := h)).mul hg)
      refine ((R.div C (ratio_above l0 hv hc hA ca' z).ne').mul ((k R).sub (k C)).exp).congr_of_eventuallyEq ?_
      filter_upwards [near] with r hr using seen_by_kappa hr
  · refine (contDiffAt_const (c := (0 : ℝ))).congr_of_eventuallyEq ?_
    filter_upwards [(isOpen_lt continuous_const (by fun_prop) : IsOpen {r : ℝ × ℝ | 1 < r.2 * u}).mem_nhds hu] with r hr using chance_reached (le_of_lt hr)

lemma hazard_smooth_in_rate (y : ℝ) : ContDiff ℝ 1 fun l => hazardAt v y l s := by
  rcases lt_or_ge (s * y) 1 with q | q
  · simp only [hazardAt_in q]; fun_prop
  · simp only [hazardAt_out q]; exact contDiff_const

lemma hazardFrom_smooth_in_rate : ContDiff ℝ 1 fun l => hazardFrom v l s a := by
  cases a with
  | top => exact contDiff_const
  | coe y => exact hazard_smooth_in_rate y

lemma ratio_smooth_in_rate (hl : 0 < l) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) (y : ℝ) : ContDiffAt ℝ 1 (fun l => ratioTo v A a y l s) l := by
  refine (((hazard_smooth_in_rate (v := v) (s := s) y).contDiffAt.sub (hazardFrom_smooth_in_rate (v := v) (s := s) (a := a)).contDiffAt).div
    (contDiffAt_const.sub hazardFrom_smooth_in_rate.contDiffAt)
    (pivot_pos hl hv hA).ne').congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds hl] with r hr using ratio_of_ne (ne_of_gt hr)

/-- A chance is smooth in `λ` alone at each `λ > 0`, for every `s`. -/
lemma chance_smooth_in_rate (s0 : 0 ≤ s) (hl : 0 < l) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ)) (h : ℝ) :
    ContDiffAt ℝ 1 (fun l => seenChance v A u a b h l s) l := by
  rcases lt_or_ge (s * u) 1 with hu | hu
  · have R := ratio_smooth_in_rate (a := a) hl hv hA u
    cases b with
    | bot =>
      refine (gone_is_smooth.contDiffAt.comp l ((contDiffAt_const (c := h)).mul R)).congr_of_eventuallyEq (Eventually.of_forall fun r => ?_)
      exact chance_no_end hu
    | coe c =>
      have hc := clear_end s0 hu hb
      have C := ratio_smooth_in_rate (a := a) hl hv hA c
      have k : ∀ {g : ℝ → ℝ}, ContDiffAt ℝ 1 g l → ContDiffAt ℝ 1 (fun r => kappa (h * g r)) l := fun hg => kappa_smooth.contDiffAt.comp l ((contDiffAt_const (c := h)).mul hg)
      refine ((R.div C (ratio_above hl.le hv hc hA (start_end ha hb) fun q => absurd q hl.ne').ne').mul ((k R).sub (k C)).exp).congr_of_eventuallyEq (Eventually.of_forall fun r => ?_)
      exact seen_by_kappa hu
  · simp only [chance_reached hu]; exact contDiffAt_const

/-- A chance is smooth in `h` alone. -/
lemma chance_smooth_in_height : ContDiff ℝ 1 fun h => seenChance v A u a b h l s := by
  rcases lt_or_ge (s * u) 1 with hu | hu
  · cases b with
    | bot => simp only [chance_no_end hu]; exact gone_is_smooth.comp (contDiff_id.mul contDiff_const)
    | coe c =>
      simp only [seen_by_kappa hu]
      exact contDiff_const.mul (((kappa_smooth.comp (contDiff_id.mul contDiff_const)).sub (kappa_smooth.comp (contDiff_id.mul contDiff_const))).exp)
  · simp only [chance_reached hu]; exact contDiff_const

end One

section Sum

variable {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {h l s : ℝ}

lemma Placed.within (hp : Placed u w p a b k) (s1 : s ≤ 1) : s * u k < 1 := (mul_le_of_le_one_left (hp.nonneg k) s1).trans_lt hp.pivot

/-- **`S` is smooth in `(λ, s)`** at a point that is not in `Z` at which no start and no age is just reached. -/
theorem squares_smooth_in_law (hp : Placed u w p a b k) (hq : Good a (h, l, s)) (cu : ∀ i, s * u i ≠ 1) (ca : ∀ i, Clear s (a i)) :
    ContDiffAt ℝ 1 (fun q : ℝ × ℝ => seenSquares u w p a b k h q.1 q.2) (l, s) := by
  obtain ⟨-, l0, s0, s1⟩ := hq.1
  refine ContDiffAt.sum fun i _ => contDiffAt_const.mul (((chance_smooth_in_law s0 l0 (hp.within s1) (hp.start k) (hp.start i) (hp.finish i) (cu i) (ca k) (ca i) (fun e => ?_) h).sub
    contDiffAt_const).pow 2)
  exact ⟨hq.ahead e k, hq.ahead e i⟩

/-- **`S` is smooth in `λ`** at each `λ > 0`. -/
theorem squares_smooth_in_rate (hp : Placed u w p a b k) (s0 : 0 ≤ s) (s1 : s ≤ 1) (hl : 0 < l) (h : ℝ) : ContDiffAt ℝ 1 (fun l => seenSquares u w p a b k h l s) l :=
  ContDiffAt.sum fun i _ => contDiffAt_const.mul (((chance_smooth_in_rate s0 hl (hp.within s1) (hp.start k) (hp.start i) (hp.finish i) h).sub contDiffAt_const).pow 2)

/-- **`S` is smooth in `h`**. -/
theorem squares_smooth_in_height : ContDiff ℝ 1 fun h => seenSquares u w p a b k h l s :=
  ContDiff.sum fun _ _ => contDiff_const.mul ((chance_smooth_in_height.sub contDiff_const).pow 2)

end Sum

/-! ## Pieces and cells -/

/-- The three kinds of pieces. -/
inductive Kind
  | fast
  | slow
  | passed
  deriving DecidableEq, Fintype

/-- `λ` by `c` and `s`: `c + s` in a fast piece, `(1 - c) s` in a slow one, and `c` in a passed one. -/
def Kind.rate : Kind → ℝ → ℝ → ℝ
  | .fast, c, s => c + s
  | .slow, c, s => (1 - c) * s
  | .passed, c, _ => c

/-- A stretch of `s`, and its kind. -/
structure Piece where
  kind : Kind
  low : ℝ
  high : ℝ

/-- What makes it a piece for the points: of every start and of every age, either the offset has passed it at `low`, or it does not before `high`; and it is passed if the start of the
pivot is. -/
structure Piece.Fits (P : Piece) (u : ι → ℝ) (a : ι → WithTop ℝ) (k : ι) : Prop where
  low : 0 ≤ P.low
  order : P.low ≤ P.high
  high : P.high ≤ 1
  starts : ∀ i, Passed P.low (a i) ∨ ∃ y : ℝ, a i = y ∧ P.high * y ≤ 1
  ages : ∀ i, 1 ≤ P.low * u i ∨ P.high * u i ≤ 1
  kind : P.kind = .passed ↔ Passed P.low (a k)

/-- A part `lo j ≤ y j ≤ hi j` of a piece, for `y = (h, c, s)`. -/
structure Cell where
  piece : Piece
  lo : Fin 3 → ℝ
  hi : Fin 3 → WithTop ℝ

/-- `(h, c, s)` is in the cell. -/
def Cell.Has (K : Cell) (y : Fin 3 → ℝ) : Prop := ∀ j, K.lo j ≤ y j ∧ (y j : WithTop ℝ) ≤ K.hi j

/-- The point `(h, λ, s)` of the box that `(h, c, s)` is. -/
def Cell.point (K : Cell) (y : Fin 3 → ℝ) : ℝ × ℝ × ℝ := (y 0, K.piece.kind.rate (y 1) (y 2), y 2)

/-- The cell is a part of its piece. `h` can go to infinity; `c` is at least 0, and no more than 1 in a slow piece. -/
structure Cell.Valid (K : Cell) (u : ι → ℝ) (a : ι → WithTop ℝ) (k : ι) : Prop where
  fits : K.piece.Fits u a k
  height : 0 ≤ K.lo 0
  rate : 0 ≤ K.lo 1
  rate_end : K.hi 1 ≠ ⊤
  slow : K.piece.kind = .slow → K.hi 1 ≤ 1
  low : K.piece.low ≤ K.lo 2
  high : K.hi 2 ≤ K.piece.high

section Cells

variable {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {h l s : ℝ} {K : Cell} {y : Fin 3 → ℝ}

lemma Passed.mono {r : ℝ} {t : WithTop ℝ} (ht : ∀ y : ℝ, t = y → 0 ≤ y) (hr : s ≤ r) (h : Passed s t) : Passed r t := by
  cases t with
  | top => trivial
  | coe y => exact le_trans h (mul_le_mul_of_nonneg_right hr (ht y rfl))

lemma Placed.start_pos (hp : Placed u w p a b k) (i : ι) (y : ℝ) (h : a i = y) : 0 < y := by
  have := hp.start i; rw [h] at this; exact (hp.nonneg i).trans_lt (WithTop.coe_lt_coe.mp this)

lemma Cell.Valid.within (V : K.Valid u a k) (hy : K.Has y) : (0 ≤ y 0 ∧ 0 ≤ y 1) ∧ K.piece.low ≤ y 2 ∧ y 2 ≤ K.piece.high ∧ 0 ≤ y 2 ∧ y 2 ≤ 1 := by
  have h2 := WithTop.coe_le_coe.mp ((hy 2).2.trans V.high)
  exact ⟨⟨V.height.trans (hy 0).1, V.rate.trans (hy 1).1⟩, V.low.trans (hy 2).1, h2, (V.fits.low.trans V.low).trans (hy 2).1, h2.trans V.fits.high⟩

lemma Cell.Valid.slow_le (V : K.Valid u a k) (hy : K.Has y) (h : K.piece.kind = .slow) : y 1 ≤ 1 := WithTop.coe_le_coe.mp ((hy 1).2.trans (V.slow h))

lemma Kind.rate_nonneg {κ : Kind} {c s : ℝ} (hc : 0 ≤ c) (hs : 0 ≤ s) (h1 : κ = .slow → c ≤ 1) : 0 ≤ κ.rate c s := by
  cases κ with
  | fast => exact add_nonneg hc hs
  | slow => exact mul_nonneg (sub_nonneg.mpr (h1 rfl)) hs
  | passed => exact hc

lemma Cell.Valid.in_box (V : K.Valid u a k) (hy : K.Has y) : K.point y ∈ box := by
  obtain ⟨⟨h0, h1⟩, -, -, s0, s1⟩ := V.within hy
  exact ⟨h0, Kind.rate_nonneg h1 s0 (V.slow_le hy), s0, s1⟩

/-- Strictly inside a piece no start and no age is just reached. -/
lemma Piece.Fits.clear {P : Piece} (F : P.Fits u a k) (hp : Placed u w p a b k) (h0 : P.low < s) (h1 : s < P.high) : (∀ i, s * u i ≠ 1) ∧ ∀ i, Clear s (a i) := by
  have s0 : 0 < s := F.low.trans_lt h0
  constructor
  · intro i e
    have u0 : 0 < u i := by rcases (hp.nonneg i).eq_or_lt with q | q; · rw [← q, mul_zero] at e; exact absurd e zero_ne_one
                            · exact q
    rcases F.ages i with q | q
    · have := mul_lt_mul_of_pos_right h0 u0; linarith
    · have := mul_lt_mul_of_pos_right h1 u0; linarith
  · intro i
    rcases F.starts i with q | ⟨y, e, q⟩
    · cases c : a i with
      | top => trivial
      | coe y =>
        rw [c] at q
        have := mul_lt_mul_of_pos_right h0 (hp.start_pos i y c)
        have q : 1 ≤ P.low * y := q
        exact (show s * y ≠ 1 by linarith)
    · rw [e]; have := mul_lt_mul_of_pos_right h1 (hp.start_pos i y e); exact (show s * y ≠ 1 by linarith)

/-- At `s` and before `high` the offset has passed no start that it had not at `low`. -/
lemma Piece.Fits.ahead {P : Piece} (F : P.Fits u a k) (hp : Placed u w p a b k) (h1 : s < P.high) (i : ι) (h : ¬Passed P.low (a i)) : ¬Passed s (a i) := by
  obtain ⟨y, e, q⟩ := (F.starts i).resolve_left h
  rw [e, passed_coe, not_le]; exact (mul_lt_mul_of_pos_right h1 (hp.start_pos i y e)).trans_le q

/-- The cuts of the page: each `1 / y` for a place `y > 1` of a start or an age, and 0 and 1. -/
noncomputable def cuts (u : ι → ℝ) (a : ι → WithTop ℝ) : Finset ℝ := by
  classical
  exact {0, 1} ∪ ((Finset.univ.image fun i => 1 / u i) ∪ Finset.univ.image fun i => 1 / (a i).untopD 1).filter fun r => 0 < r ∧ r < 1

/-- **The pieces cover the box**: each point is in a piece between two cuts next to each other, by a `c` of at least 0, and of no more than 1 if the piece is slow. -/
theorem pieces_cover (hp : Placed u w p a b k) (hq : (h, l, s) ∈ box) :
    ∃ P : Piece, P.Fits u a k ∧ P.low ∈ cuts u a ∧ P.high ∈ cuts u a ∧ (∀ r ∈ cuts u a, r ≤ P.low ∨ P.high ≤ r) ∧ P.low ≤ s ∧ s ≤ P.high ∧
      ∃ c, 0 ≤ c ∧ (P.kind = .slow → c ≤ 1) ∧ P.kind.rate c s = l := by
  classical
  obtain ⟨-, l0, s0, s1⟩ := hq
  simp only at l0 s0 s1
  have c0 : (0 : ℝ) ∈ cuts u a := by simp [cuts]
  have c1 : (1 : ℝ) ∈ cuts u a := by simp [cuts]
  have range : ∀ r ∈ cuts u a, 0 ≤ r ∧ r ≤ 1 := fun r hr => by
    simp only [cuts, Finset.mem_union, Finset.mem_insert, Finset.mem_singleton, Finset.mem_filter] at hr
    rcases hr with (rfl | rfl) | ⟨-, h1, h2⟩
    exacts [⟨le_rfl, zero_le_one⟩, ⟨zero_le_one, le_rfl⟩, ⟨h1.le, h2.le⟩]
  -- the last cut before `s`, or before 1, and the first one after it
  have low : ∃ lo ∈ cuts u a, lo ≤ s ∧ lo < 1 ∧ ∃ hi ∈ cuts u a, s ≤ hi ∧ lo < hi ∧ ∀ r ∈ cuts u a, r ≤ lo ∨ hi ≤ r := by
    set L := (cuts u a).filter fun r => r ≤ s ∧ r < 1 with hL
    have Ln : L.Nonempty := ⟨0, by rw [hL, Finset.mem_filter]; exact ⟨c0, s0, zero_lt_one⟩⟩
    have m := Finset.mem_filter.mp (L.max'_mem Ln)
    set R := (cuts u a).filter fun r => L.max' Ln < r with hR
    have Rn : R.Nonempty := ⟨1, by rw [hR, Finset.mem_filter]; exact ⟨c1, m.2.2⟩⟩
    have n := Finset.mem_filter.mp (R.min'_mem Rn)
    refine ⟨_, m.1, m.2.1, m.2.2, _, n.1, ?_, n.2, fun r hr => ?_⟩
    · by_contra q
      have q := not_le.mp q
      have := L.le_max' _ (Finset.mem_filter.mpr ⟨n.1, q.le, q.trans_le s1⟩)
      exact absurd n.2 (not_lt.mpr this)
    · rcases le_or_gt r (L.max' Ln) with q | q
      · exact Or.inl q
      · exact Or.inr (R.min'_le _ (Finset.mem_filter.mpr ⟨hr, q⟩))
  obtain ⟨lo, hlo, h1, h2, hi, hhi, h3, h4, sep⟩ := low
  have hi1 := (range hi hhi).2
  have lo0 := (range lo hlo).1
  -- each place is passed at `lo`, or not before `hi`
  have each : ∀ y : ℝ, 0 ≤ y → (1 < y → 1 / y ∈ cuts u a) → 1 ≤ lo * y ∨ hi * y ≤ 1 := fun y y0 hy => by
    rcases le_or_gt y 1 with q | q
    · right; nlinarith
    · have yp : 0 < y := by linarith
      rcases sep _ (hy q) with t | t
      · left; rwa [div_le_iff₀ yp] at t
      · right; rwa [le_div_iff₀ yp] at t
  have inv : ∀ y : ℝ, 1 < y → 0 < 1 / y ∧ 1 / y < 1 := fun y hy => ⟨by positivity, by rw [div_lt_one (by linarith)]; exact hy⟩
  have ages : ∀ i, 1 ≤ lo * u i ∨ hi * u i ≤ 1 := fun i => each _ (hp.nonneg i) fun hy => by
    simp only [cuts, Finset.mem_union, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    exact Or.inr ⟨Or.inl ⟨i, rfl⟩, inv _ hy⟩
  have starts : ∀ i, Passed lo (a i) ∨ ∃ y : ℝ, a i = y ∧ hi * y ≤ 1 := fun i => by
    cases c : a i with
    | top => exact Or.inl trivial
    | coe y =>
      refine (each y (hp.start_pos i y c).le fun hy => ?_).imp id fun q => ⟨y, rfl, q⟩
      simp only [cuts, Finset.mem_union, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
      exact Or.inr ⟨Or.inr ⟨i, by rw [c]; rfl⟩, inv _ hy⟩
  by_cases hk : Passed lo (a k)
  · exact ⟨⟨.passed, lo, hi⟩, ⟨lo0, h4.le, hi1, starts, ages, by simp [hk]⟩, hlo, hhi, sep, h1, h3, l, l0, by simp, rfl⟩
  rcases le_total s l with q | q
  · exact ⟨⟨.fast, lo, hi⟩, ⟨lo0, h4.le, hi1, starts, ages, by simp [hk]⟩, hlo, hhi, sep, h1, h3, l - s, sub_nonneg.mpr q, by simp, by simp [Kind.rate]⟩
  · refine ⟨⟨.slow, lo, hi⟩, ⟨lo0, h4.le, hi1, starts, ages, by simp [hk]⟩, hlo, hhi, sep, h1, h3, ?_⟩
    rcases s0.eq_or_lt with rfl | s0
    · exact ⟨0, le_rfl, by simp, by simp [Kind.rate]; linarith⟩
    · exact ⟨1 - l / s, by rw [sub_nonneg, div_le_one s0]; exact q, fun _ => by have := div_nonneg l0 s0.le; linarith, by simp only [Kind.rate]; field_simp; ring⟩

end Cells

end Surpyval.MeasureOffsetWindowSquares
