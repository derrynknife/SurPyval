import SurpyvalProofs.MeasureOffsetPieces

/-!
# The product of spacings of a Weibull with an offset: that there is no best answer

Theorems 14 and 15 of `docs/proofs/other_measures.rst`, for a fit of a Weibull with an offset by `how="MPS"`, on rows of every kind without windows.

The best limit law is at `(a0, b0, 0)` on the first piece of offsets, `[0, h]`. There the two linear functions of each row meet. A row whose value rises with its place moves with the upper one as
`t` rises from 0, and one whose value falls with the lower one (`Rightly`). With each row on the one that holds it the sum `heldSum` is concave, for `t` below 0 as well, and smooth.

* `ceiling_plane`: the ceiling of the piece is nowhere above the plane that touches `heldSum` at the best limit law; `ceiling_slope`: its slope in `t` there is that of `heldSum`.
* `offset_first_piece_falls` (Theorem 14): if that slope is below 0, every member with its `s` in the piece is worse than the best limit law; `offset_spacings_none_by_pieces`: with every other piece's
  number below the measure of the best limit law too there is no best answer.
* `slope_at_most` (Theorem 15, from `in_the_triangle`, `slope_from_near` and `corner_highest`): a bound on that slope from the slopes at points near by, which can be worked out, as the best limit law
  cannot. `rightly_from_corners`: the corners of the triangle that holds that law say on which of its two linear functions a row is held.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffset

open GeneralBest GeneralLogConcave

variable {m l h a b a0 b0 t0 : ℝ}

/-! ## Each row on one of its two linear functions -/

/-- The upper linear function of an age, or the lower one. -/
noncomputable def sideLine (m l h : ℝ) (on : Bool) (x : ℝ) : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ := if on then highLine m l h x else lowLine m l h x

/-- The bound of a row, with a failure and the earlier end of a range put on one of the two linear functions. -/
noncomputable def heldTop (m l h : ℝ) (row : OffsetRow) (w : Way) (on : Bool) (v : ℝ × ℝ × ℝ) : ℝ :=
  match row.seen, w with
  | .failedAt x, _ => row.n * failLog (sideLine m l h on x v) (steep m l h x v)
  | .failedBetween p q, .whole => row.n * rangeLog (sideLine m l h on p v) (width m l h p q v)
  | _, _ => rowTop m l h row w v

/-- **`V` of the page**: the sum of the rows so held. -/
noncomputable def heldSum (m l h : ℝ) (rows : List ((OffsetRow × Way) × Bool)) (v : ℝ × ℝ × ℝ) : ℝ := (rows.map fun k => heldTop m l h k.1.1 k.1.2 k.2 v).sum

/-- The place of a range of the width `w` at which its chance is highest: that of its earlier end. -/
noncomputable def bestPlace (w : ℝ) : ℝ := log (w / (exp w - 1))

/-- The row is on the linear function that holds it as `t` rises from 0 at `(a0, b0)`: on the upper one if its place is at or below its best one, and on the lower one if it is at or above it. -/
def Rightly (m l h a0 b0 : ℝ) (row : OffsetRow) (w : Way) (on : Bool) : Prop :=
  match row.seen, w with
  | .failedAt x, _ => if on then highLine m l h x (a0, b0, 0) ≤ 0 else 0 ≤ highLine m l h x (a0, b0, 0)
  | .failedBetween p q, .whole =>
      if on then highLine m l h p (a0, b0, 0) ≤ bestPlace (width m l h p q (a0, b0, 0)) else bestPlace (width m l h p q (a0, b0, 0)) ≤ highLine m l h p (a0, b0, 0)
  | _, _ => True

lemma line_differentiable (L : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ) : Differentiable ℝ L := (LinearMap.toContinuousLinearMap L).differentiable

lemma form_deriv (L : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ) (v : ℝ × ℝ × ℝ) : HasFDerivAt L (LinearMap.toContinuousLinearMap L) v := (LinearMap.toContinuousLinearMap L).hasFDerivAt

lemma failLog_differentiable {q : ℝ × ℝ} (hq : 0 < q.2) : DifferentiableAt ℝ (fun q : ℝ × ℝ => failLog q.1 q.2) q := by
  unfold failLog
  exact (by fun_prop : DifferentiableAt ℝ (fun q : ℝ × ℝ => q.1 - exp q.1) q).add (differentiableAt_snd.log hq.ne')

lemma rangeLog_differentiable {q : ℝ × ℝ} (hq : 0 < q.2) : DifferentiableAt ℝ (fun q : ℝ × ℝ => rangeLog q.1 q.2) q := by
  unfold rangeLog
  refine DifferentiableAt.log (by fun_prop) ?_
  have : exp (-exp (q.1 + q.2)) < exp (-exp q.1) := exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr (by linarith)))
  exact (sub_pos.mpr this).ne'

/-- The slope of a failure's row in its place. -/
lemma failLog_slope (z w : ℝ) : HasDerivAt (fun z => failLog z w) (1 - exp z) z := by
  unfold failLog; exact ((hasDerivAt_id z).sub (hasDerivAt_exp z)).add_const _

/-- The slope of a range's row in its place is not below 0 up to the best place, and not above 0 from there on. -/
lemma rangeLog_slope {z w : ℝ} (hw : 0 < w) : ∃ d, HasDerivAt (fun z => rangeLog z w) d z ∧ (z ≤ bestPlace w → 0 ≤ d) ∧ (bestPlace w ≤ z → d ≤ 0) := by
  have pos : 0 < exp (-exp z) - exp (-exp (z + w)) := sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr (by linarith))))
  have d1 : HasDerivAt (fun z => exp (-exp z) - exp (-exp (z + w))) (exp (-exp z) * -exp z - exp (-exp (z + w)) * -exp (z + w)) z :=
    (hasDerivAt_exp z).neg.exp.sub (((hasDerivAt_exp (z + w)).comp_add_const z w).neg.exp)
  refine ⟨_, d1.log pos.ne', ?_⟩
  have e1 : 0 < exp w - 1 := by linarith [add_one_lt_exp hw.ne']
  have e2 : exp (-exp z) * -exp z - exp (-exp (z + w)) * -exp (z + w) = exp z * exp (-exp (z + w)) * (exp w - exp (exp z * (exp w - 1))) := by
    have : exp (-exp z) = exp (-exp (z + w)) * exp (exp z * (exp w - 1)) := by rw [← exp_add, exp_add z w]; congr 1; ring
    rw [this, exp_add z w]; ring
  have e3 : exp (bestPlace w) = w / (exp w - 1) := exp_log (div_pos hw e1)
  have c : 0 < exp z * exp (-exp (z + w)) := by positivity
  rw [e2]
  constructor
  · intro k
    have k1 := exp_le_exp.mpr k
    rw [e3, le_div_iff₀ e1] at k1
    exact div_nonneg (mul_nonneg c.le (sub_nonneg.mpr (exp_le_exp.mpr k1))) pos.le
  · intro k
    have k1 := exp_le_exp.mpr k
    rw [e3, div_le_iff₀ e1] at k1
    exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos c.le (sub_nonpos.mpr (exp_le_exp.mpr k1))) pos.le

/-- The highest value over the place is not above the plane at a point where the two linear functions meet, taken along the one that holds the row. -/
lemma topOver_plane {f : ℝ → ℝ → ℝ} (hf : ConcaveOn ℝ {q : ℝ × ℝ | 0 < q.2} fun q => f q.1 q.2) (c : ∀ w, 0 < w → Continuous fun z => f z w) {z0 w0 lo up w d : ℝ} (h0 : 0 < w0) (hw : 0 < w)
    (hle : lo ≤ up) {D : (ℝ × ℝ) →L[ℝ] ℝ} (hD : HasFDerivAt (fun q : ℝ × ℝ => f q.1 q.2) D (z0, w0)) (hd : HasDerivAt (fun z => f z w0) d z0) {on : Bool} (r : if on then 0 ≤ d else d ≤ 0) :
    topOver f lo up w ≤ f z0 w0 + D ((if on then up else lo) - z0, w - w0) := by
  obtain ⟨z, hz, e⟩ := topOver_met (c w hw) hle
  rw [e]
  have k := below_plane_in hf (x := (z0, w0)) (y := (z, w)) h0 hw hD.hasFDerivWithinAt
  have e1 : D (1, 0) = d := by
    have line : HasDerivAt (fun z : ℝ => (z, w0)) ((1 : ℝ), (0 : ℝ)) z0 := (hasDerivAt_id z0).prodMk (hasDerivAt_const z0 w0)
    have k : HasDerivAt ((fun q : ℝ × ℝ => f q.1 q.2) ∘ fun z : ℝ => (z, w0)) (D (1, 0)) z0 := HasFDerivAt.comp_hasDerivAt z0 hD line
    exact HasDerivAt.unique k hd
  have e2 : ∀ u v : ℝ, D (u, v) = u * d + v * D (0, 1) := fun u v => by
    have : ((u, v) : ℝ × ℝ) = u • (1, 0) + v • (0, 1) := by simp
    rw [this, map_add, map_smul, map_smul, e1]; simp
  rw [Prod.mk_sub_mk, e2] at k
  rw [e2]
  have : (z - z0) * d ≤ ((if on then up else lo) - z0) * d := by
    cases on
    · exact mul_le_mul_of_nonpos_right (by simpa using hz.1) (by simpa using r)
    · exact mul_le_mul_of_nonneg_right (by simpa using hz.2) (by simpa using r)
  exact k.trans (by linarith)

/-! ## The rows held -/

section Row

variable {row : OffsetRow} {w : Way} {on : Bool}

/-- A row so held is smooth where its slope and width are above 0. -/
lemma heldTop_differentiable {v : ℝ × ℝ × ℝ} (hv : Sound m l h row w v) : DifferentiableAt ℝ (heldTop m l h row w on) v := by
  obtain ⟨seen, l', r, n⟩ := row
  have two : ∀ {f : ℝ → ℝ → ℝ} {L1 L2 : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ}, DifferentiableAt ℝ (fun q : ℝ × ℝ => f q.1 q.2) (L1 v, L2 v) → DifferentiableAt ℝ (fun v => f (L1 v) (L2 v)) v := fun {f L1 L2} k => by
    have : DifferentiableAt ℝ ((fun q : ℝ × ℝ => f q.1 q.2) ∘ fun v => (L1 v, L2 v)) v := k.comp v ((line_differentiable L1 v).prodMk (line_differentiable L2 v))
    exact this
  have failed : ∀ x, DifferentiableAt ℝ (fun v => log (1 - exp (-exp (highLine m l h x v)))) v := fun x => by
    refine DifferentiableAt.log (((line_differentiable _ v).exp.neg.exp).const_sub 1) ?_
    have : exp (-exp (highLine m l h x v)) < 1 := (exp_lt_exp.mpr (neg_neg_of_pos (exp_pos _))).trans_eq exp_zero
    exact (sub_pos.mpr this).ne'
  unfold Sound at hv
  unfold heldTop rowTop
  cases seen with
  | failedAt x => exact (two (failLog_differentiable hv)).const_mul n
  | running x =>
    cases w with
    | start => exact (differentiableAt_const _).const_mul n
    | _ => exact ((line_differentiable _ v).exp.neg).const_mul n
  | failedBy x => exact (failed x).const_mul n
  | failedBetween p q =>
    cases w with
    | start => exact (failed q).const_mul n
    | whole => exact (two (rangeLog_differentiable hv)).const_mul n
    | apart =>
      refine DifferentiableAt.const_mul (DifferentiableAt.log (((line_differentiable _ v).exp.neg.exp).sub ((line_differentiable _ v).exp.neg.exp)) ?_) n
      exact (sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr hv)))).ne'

/-- And concave, for `t` below 0 as well. -/
lemma heldTop_concave (hn : 0 ≤ row.n) : ConcaveOn ℝ {v | Sound m l h row w v} (heldTop m l h row w on) := by
  have hK := sound_convex (m := m) (l := l) (h := h) row w
  obtain ⟨seen, l', r, n⟩ := row
  have failed : ∀ x, ConcaveOn ℝ {v | Sound m l h ⟨seen, l', r, n⟩ w v} fun v => log (1 - exp (-exp (highLine m l h x v))) := fun x =>
    (strictConcave_logF.concaveOn.comp_linearMap (highLine m l h x)).subset (subset_univ _) hK
  unfold heldTop rowTop
  cases seen with
  | failedAt x => exact ((failLog_concave.comp_linearMap ((sideLine m l h on x).prod (steep m l h x))).subset (fun v hv => hv) hK).smul (c := n) hn
  | running x =>
    cases w with
    | start => exact (concaveOn_const 0 hK).smul (c := n) hn
    | _ => exact ((strictConcave_logS.concaveOn.comp_linearMap (lowLine m l h x)).subset (subset_univ _) hK).smul (c := n) hn
  | failedBy x => exact (failed x).smul (c := n) hn
  | failedBetween p q =>
    cases w with
    | start => exact (failed q).smul (c := n) hn
    | whole => exact ((rangeLog_concave.comp_linearMap ((sideLine m l h on p).prod (width m l h p q))).subset (fun v hv => hv) hK).smul (c := n) hn
    | apart =>
      have k := sev_law.log_range_concave.comp_linearMap ((lowLine m l h p).prod (highLine m l h q))
      refine ((k.subset (fun v hv => hv) hK).congr fun v _ => ?_).smul (c := n) hn
      simp only [Function.comp_apply, LinearMap.prod_apply, Function.prod]
      congr 1; ring

lemma side_meets (x : ℝ) : sideLine m l h on x (a, b, 0) = highLine m l h x (a, b, 0) := by
  unfold sideLine; split_ifs
  · rfl
  · rw [(lines_meet x).1, (lines_meet x).2]

/-- At `t = 0` the row so held is the row's bound. -/
lemma heldTop_start : heldTop m l h row w on (a, b, 0) = rowTop m l h row w (a, b, 0) := by
  obtain ⟨seen, l', r, n⟩ := row
  unfold heldTop rowTop
  cases seen with
  | failedAt x => simp only [side_meets, (lines_meet x).1, (lines_meet x).2, topOver_one]
  | failedBetween p q => cases w <;> simp only [side_meets, (lines_meet p).1, (lines_meet p).2, topOver_one]
  | _ => rfl

/-- For `t` not below 0 the row so held is not above the row's bound. -/
lemma heldTop_le (hn : 0 ≤ row.n) (hl : 0 ≤ l) (hlh : l ≤ h) (F : Fits m h row w) {v : ℝ × ℝ × ℝ} (ht : 0 ≤ v.2.2) (hv : Sound m l h row w v) : heldTop m l h row w on v ≤ rowTop m l h row w v := by
  obtain ⟨seen, l', r, n⟩ := row
  have mem : ∀ x, 0 < 1 + h * (x - m) → sideLine m l h on x v ∈ Icc (lowLine m l h x v) (highLine m l h x v) := fun x k => by
    have := under_le_over hlh (earlier_ahead hl hlh k) k ht
    unfold sideLine; split_ifs
    · exact right_mem_Icc.mpr this
    · exact left_mem_Icc.mpr this
  unfold Fits at F
  unfold Sound at hv
  unfold heldTop rowTop
  cases seen with
  | failedAt x => exact mul_le_mul_of_nonneg_left (le_topOver (failLog_continuous _) (mem x F)) hn
  | failedBetween p q =>
    cases w with
    | whole => exact mul_le_mul_of_nonneg_left (le_topOver (rangeLog_continuous hv) (mem p F)) hn
    | _ => exact le_rfl
  | _ => exact le_rfl

/-- **A row's bound is not above the plane that touches the held row at a limit law**, if the row is held rightly. -/
lemma rowTop_plane (hn : 0 ≤ row.n) (hl : 0 ≤ l) (hlh : l ≤ h) (F : Fits m h row w) (R : Rightly m l h a0 b0 row w on) (h0 : Sound m l h row w (a0, b0, 0)) {v : ℝ × ℝ × ℝ} (ht : 0 ≤ v.2.2)
    (hv : Sound m l h row w v) : rowTop m l h row w v ≤ rowTop m l h row w (a0, b0, 0) + fderiv ℝ (heldTop m l h row w on) (a0, b0, 0) (v - (a0, b0, 0)) := by
  have smooth : HasFDerivAt (heldTop m l h row w on) (fderiv ℝ (heldTop m l h row w on) (a0, b0, 0)) (a0, b0, 0) := (heldTop_differentiable h0).hasFDerivAt
  have plain : (∀ v, heldTop m l h row w on v = rowTop m l h row w v) → rowTop m l h row w v ≤ rowTop m l h row w (a0, b0, 0) + fderiv ℝ (heldTop m l h row w on) (a0, b0, 0) (v - (a0, b0, 0)) := fun e => by
    rw [← e, ← e]; exact below_plane_in (heldTop_concave hn) h0 hv smooth.hasFDerivWithinAt
  obtain ⟨seen, l', r, n⟩ := row
  -- a row whose highest value over the place is taken
  have placed : ∀ {f : ℝ → ℝ → ℝ} (_ : ConcaveOn ℝ {q : ℝ × ℝ | 0 < q.2} fun q => f q.1 q.2) (_ : ∀ w, 0 < w → Continuous fun z => f z w) {x d : ℝ} {L : (ℝ × ℝ × ℝ) →ₗ[ℝ] ℝ}
      (_ : 0 < 1 + h * (x - m)) (_ : 0 < L (a0, b0, 0)) (_ : 0 < L v) (_ : DifferentiableAt ℝ (fun q : ℝ × ℝ => f q.1 q.2) (highLine m l h x (a0, b0, 0), L (a0, b0, 0)))
      (_ : HasDerivAt (fun z => f z (L (a0, b0, 0))) d (highLine m l h x (a0, b0, 0))) (_ : if on then 0 ≤ d else d ≤ 0)
      (_ : ∀ v, heldTop m l h ⟨seen, l', r, n⟩ w on v = n * f (sideLine m l h on x v) (L v)),
      n * topOver f (lowLine m l h x v) (highLine m l h x v) (L v) ≤ n * f (highLine m l h x (a0, b0, 0)) (L (a0, b0, 0)) +
        fderiv ℝ (heldTop m l h ⟨seen, l', r, n⟩ w on) (a0, b0, 0) (v - (a0, b0, 0)) := by
    intro f hf c x d L k hL0 hL hD hd r e
    have t := topOver_plane hf c hL0 hL (under_le_over hlh (earlier_ahead hl hlh k) k ht) hD.hasFDerivAt hd r
    have t2 := mul_le_mul_of_nonneg_left t hn
    refine t2.trans (le_of_eq ?_)
    rw [mul_add]
    congr 1
    have inner : HasFDerivAt (fun v => (sideLine m l h on x v, L v)) ((LinearMap.toContinuousLinearMap (sideLine m l h on x)).prod (LinearMap.toContinuousLinearMap L)) (a0, b0, 0) :=
      (form_deriv _ _).prodMk (form_deriv _ _)
    have hD' : HasFDerivAt (fun q : ℝ × ℝ => f q.1 q.2) (fderiv ℝ (fun q : ℝ × ℝ => f q.1 q.2) (highLine m l h x (a0, b0, 0), L (a0, b0, 0))) (sideLine m l h on x (a0, b0, 0), L (a0, b0, 0)) := by
      rw [side_meets]; exact hD.hasFDerivAt
    have whole := ((hD'.comp (a0, b0, 0) inner).const_mul n).congr_of_eventuallyEq (Eventually.of_forall e)
    rw [whole.fderiv]
    show _ = n * fderiv ℝ (fun q : ℝ × ℝ => f q.1 q.2) (highLine m l h x (a0, b0, 0), L (a0, b0, 0)) (sideLine m l h on x (v - (a0, b0, 0)), L (v - (a0, b0, 0)))
    rw [map_sub, map_sub, side_meets]
    unfold sideLine; split_ifs <;> rfl
  unfold Fits at F
  unfold Sound at hv h0
  unfold Rightly at R
  cases seen with
  | failedAt x =>
    have k := placed failLog_concave (fun w _ => failLog_continuous w) F h0 hv (failLog_differentiable h0) (failLog_slope _ _) (by
      cases on
      · simpa using R
      · simpa using R) (fun v => rfl)
    refine k.trans (le_of_eq ?_)
    congr 1
    simp only [rowTop, (lines_meet x).1, (lines_meet x).2, topOver_one]
  | failedBetween p q =>
    cases w with
    | whole =>
      obtain ⟨d, hd, d1, d2⟩ := rangeLog_slope (z := highLine m l h p (a0, b0, 0)) h0
      have k := placed rangeLog_concave (fun w hw => rangeLog_continuous hw) F h0 hv (rangeLog_differentiable h0) hd (by
        cases on
        · simpa using d2 (by simpa using R)
        · simpa using d1 (by simpa using R)) (fun v => rfl)
      refine k.trans (le_of_eq ?_)
      congr 1
      simp only [rowTop, (lines_meet p).1, (lines_meet p).2, topOver_one]
    | _ => exact plain fun v => rfl
  | _ => exact plain fun v => rfl

end Row

/-! ## Their sum -/

/-- The points at which each slope and width is above 0, for `t` of either sign. -/
def HeldRegion (m l h : ℝ) (rows : List ((OffsetRow × Way) × Bool)) : Set (ℝ × ℝ × ℝ) := {v | ∀ k ∈ rows, Sound m l h k.1.1 k.1.2 v}

/-- The rows with their ways. -/
def waysOf (rows : List ((OffsetRow × Way) × Bool)) : List (OffsetRow × Way) := rows.map Prod.fst

variable {rows : List ((OffsetRow × Way) × Bool)}

lemma heldRegion_convex : Convex ℝ (HeldRegion m l h rows) := by
  have : HeldRegion m l h rows = ⋂ k ∈ rows, {v | Sound m l h k.1.1 k.1.2 v} := by ext v; simp [HeldRegion]
  rw [this]; exact convex_iInter₂ fun k _ => sound_convex k.1.1 k.1.2

lemma region_held {v : ℝ × ℝ × ℝ} : v ∈ Region m l h (waysOf rows) ↔ (0 < v.2.1 ∧ 0 ≤ v.2.2) ∧ v ∈ HeldRegion m l h rows := by
  unfold Region HeldRegion waysOf
  simp only [Set.mem_ofPred_eq, List.mem_map]
  exact and_congr_right fun _ => ⟨fun h k hk => h k.1 ⟨k, hk, rfl⟩, fun h k ⟨j, hj, e⟩ => e ▸ h j hj⟩

lemma sound_open (row : OffsetRow) (w : Way) : IsOpen {v | Sound m l h row w v} := by
  obtain ⟨seen, l', r, n⟩ := row
  unfold Sound
  cases seen with
  | failedAt x => exact isOpen_lt continuous_const (line_differentiable _).continuous
  | failedBetween p q =>
    cases w with
    | whole => exact isOpen_lt continuous_const (line_differentiable _).continuous
    | apart => exact isOpen_lt (line_differentiable _).continuous (line_differentiable _).continuous
    | start => exact isOpen_univ
  | _ => cases w <;> exact isOpen_univ

lemma heldRegion_near {v : ℝ × ℝ × ℝ} (hv : v ∈ HeldRegion m l h rows) : ∀ᶠ u in 𝓝 v, u ∈ HeldRegion m l h rows := by
  unfold HeldRegion at *
  simp only [Set.mem_ofPred_eq] at hv ⊢
  induction rows with
  | nil => simp
  | cons k l ih =>
    filter_upwards [(sound_open k.1.1 k.1.2).mem_nhds (hv k List.mem_cons_self), ih fun j hj => hv j (List.mem_cons_of_mem _ hj)] with u h1 h2 j hj
    rcases List.mem_cons.mp hj with rfl | hj
    · exact h1
    · exact h2 j hj

lemma ceiling_is (v : ℝ × ℝ × ℝ) : ceiling m l h (waysOf rows) v = (rows.map fun k => rowTop m l h k.1.1 k.1.2 v).sum := by
  unfold ceiling waysOf; rw [List.map_map]; rfl

/-- **`V` is concave**, for `t` below 0 as well. -/
theorem heldSum_concave (hn : ∀ k ∈ rows, 0 ≤ k.1.1.n) : ConcaveOn ℝ (HeldRegion m l h rows) (heldSum m l h rows) :=
  list_concave heldRegion_convex fun k hk => (heldTop_concave (hn k hk)).subset (fun _ hv => hv k hk) heldRegion_convex

lemma heldSum_slope {v : ℝ × ℝ × ℝ} (hv : v ∈ HeldRegion m l h rows) : HasFDerivAt (heldSum m l h rows) ((rows.map fun k => fderiv ℝ (heldTop m l h k.1.1 k.1.2 k.2) v).sum) v := by
  unfold HeldRegion at hv
  simp only [Set.mem_ofPred_eq] at hv
  unfold heldSum
  induction rows with
  | nil => simpa using hasFDerivAt_const (0:ℝ) v
  | cons k l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (heldTop_differentiable (hv k List.mem_cons_self)).hasFDerivAt.add (ih fun j hj => hv j (List.mem_cons_of_mem _ hj))

/-- **`V` is smooth.** -/
theorem heldSum_smooth {v : ℝ × ℝ × ℝ} (hv : v ∈ HeldRegion m l h rows) : HasFDerivAt (heldSum m l h rows) (fderiv ℝ (heldSum m l h rows) v) v := (heldSum_slope hv).differentiableAt.hasFDerivAt

lemma heldSum_start : heldSum m l h rows (a, b, 0) = ceiling m l h (waysOf rows) (a, b, 0) := by
  rw [ceiling_is]; exact congrArg List.sum (List.map_congr_left fun k _ => heldTop_start)

lemma heldSum_le (hn : ∀ k ∈ rows, 0 ≤ k.1.1.n) (hl : 0 ≤ l) (hlh : l ≤ h) (F : ∀ k ∈ rows, Fits m h k.1.1 k.1.2) {v : ℝ × ℝ × ℝ} (ht : 0 ≤ v.2.2) (hv : v ∈ HeldRegion m l h rows) :
    heldSum m l h rows v ≤ ceiling m l h (waysOf rows) v := by
  rw [ceiling_is]; exact List.sum_le_sum fun k hk => heldTop_le (hn k hk) hl hlh (F k hk) ht (hv k hk)

/-- **The plane above the ceiling.** With each row held rightly at the limit law `(a0, b0)`, the ceiling is nowhere above the plane that touches `V` there. -/
theorem ceiling_plane (hn : ∀ k ∈ rows, 0 ≤ k.1.1.n) (hl : 0 ≤ l) (hlh : l ≤ h) (F : ∀ k ∈ rows, Fits m h k.1.1 k.1.2) (R : ∀ k ∈ rows, Rightly m l h a0 b0 k.1.1 k.1.2 k.2)
    (h0 : (a0, b0, 0) ∈ HeldRegion m l h rows) {v : ℝ × ℝ × ℝ} (ht : 0 ≤ v.2.2) (hv : v ∈ HeldRegion m l h rows) :
    ceiling m l h (waysOf rows) v ≤ ceiling m l h (waysOf rows) (a0, b0, 0) + fderiv ℝ (heldSum m l h rows) (a0, b0, 0) (v - (a0, b0, 0)) := by
  rw [ceiling_is, ceiling_is, (heldSum_slope h0).fderiv]
  have e : ∀ (l' : List ((OffsetRow × Way) × Bool)) (D : (OffsetRow × Way) × Bool → (ℝ × ℝ × ℝ) →L[ℝ] ℝ) u, (l'.map D).sum u = (l'.map fun k => D k u).sum := fun l' D u => by
    induction l' with
    | nil => simp
    | cons k l ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; rfl
  rw [e, ← List.sum_map_add]
  exact List.sum_le_sum fun k hk => rowTop_plane (hn k hk) hl hlh (F k hk) (R k hk) (h0 k hk) ht (hv k hk)

/-- The slope of the ceiling in `t`, into the piece, at the limit law is that of `V`. -/
theorem ceiling_slope (hn : ∀ k ∈ rows, 0 ≤ k.1.1.n) (hl : 0 ≤ l) (hlh : l ≤ h) (F : ∀ k ∈ rows, Fits m h k.1.1 k.1.2) (R : ∀ k ∈ rows, Rightly m l h a0 b0 k.1.1 k.1.2 k.2)
    (h0 : (a0, b0, 0) ∈ HeldRegion m l h rows) :
    HasDerivWithinAt (fun t => ceiling m l h (waysOf rows) (a0, b0, t)) (fderiv ℝ (heldSum m l h rows) (a0, b0, 0) (0, 0, 1)) (Ici 0) 0 := by
  set g := fderiv ℝ (heldSum m l h rows) (a0, b0, 0) (0, 0, 1) with hg
  have line : HasDerivAt (fun t : ℝ => (a0, b0, t)) ((0 : ℝ), (0 : ℝ), (1 : ℝ)) 0 := (hasDerivAt_const (0:ℝ) a0).prodMk ((hasDerivAt_const (0:ℝ) b0).prodMk (hasDerivAt_id (0:ℝ)))
  have d : HasDerivAt (heldSum m l h rows ∘ fun t : ℝ => (a0, b0, t)) g 0 := HasFDerivAt.comp_hasDerivAt (0:ℝ) (heldSum_smooth h0) line
  have near : ∀ᶠ t in 𝓝[Ici (0:ℝ)] 0, (a0, b0, t) ∈ HeldRegion m l h rows := (line.continuousAt.eventually (heldRegion_near h0)).filter_mono nhdsWithin_le_nhds
  have small := (hasDerivWithinAt_iff_isLittleO.mp (d.hasDerivWithinAt (s := Ici 0)))
  refine hasDerivWithinAt_iff_isLittleO.mpr (Asymptotics.IsBigO.trans_isLittleO (Asymptotics.IsBigO.of_bound 1 ?_) small)
  filter_upwards [near, self_mem_nhdsWithin] with t ht ht0
  have ht0 : 0 ≤ t := ht0
  have low := heldSum_le hn hl hlh F (v := (a0, b0, t)) ht0 ht
  have high := ceiling_plane hn hl hlh F R h0 (v := (a0, b0, t)) ht0 ht
  have e : fderiv ℝ (heldSum m l h rows) (a0, b0, 0) ((a0, b0, t) - (a0, b0, 0)) = t * g := by
    have : ((a0, b0, t) : ℝ × ℝ × ℝ) - (a0, b0, 0) = t • (0, 0, 1) := by simp
    rw [this, map_smul, smul_eq_mul, hg]
  rw [e] at high
  have s0 := heldSum_start (m := m) (l := l) (h := h) (rows := rows) (a := a0) (b := b0)
  simp only [Function.comp_apply, sub_zero, smul_eq_mul, one_mul, norm_eq_abs]
  rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]
  linarith

/-- At the best limit law `V` has the slope 0 in `(a, b)`. -/
lemma flat_at_best (hb : 0 < b0) (h0 : (a0, b0, 0) ∈ HeldRegion m l h rows) (best : ∀ a b, 0 < b → ceiling m l h (waysOf rows) (a, b, 0) ≤ ceiling m l h (waysOf rows) (a0, b0, 0)) (x y : ℝ) :
    fderiv ℝ (heldSum m l h rows) (a0, b0, 0) (x, y, 0) = 0 := by
  have line : HasDerivAt (fun r : ℝ => (a0 + r * x, b0 + r * y, (0:ℝ))) (x, y, (0:ℝ)) 0 := by
    have k : ∀ c x : ℝ, HasDerivAt (fun r : ℝ => c + r * x) x 0 := fun c x => by simpa using ((hasDerivAt_id (0:ℝ)).mul_const x).const_add c
    exact (k a0 x).prodMk ((k b0 y).prodMk (hasDerivAt_const (0:ℝ) (0:ℝ)))
  have h0' : (a0 + 0 * x, b0 + 0 * y, (0:ℝ)) ∈ HeldRegion m l h rows := by simpa using h0
  have d : HasDerivAt (heldSum m l h rows ∘ fun r : ℝ => (a0 + r * x, b0 + r * y, (0:ℝ))) (fderiv ℝ (heldSum m l h rows) (a0 + 0 * x, b0 + 0 * y, 0) (x, y, 0)) 0 :=
    HasFDerivAt.comp_hasDerivAt (0:ℝ) (heldSum_smooth h0') line
  simp only [zero_mul, add_zero] at d
  refine IsLocalMax.hasDerivAt_eq_zero ?_ d
  have c : ContinuousAt (fun r : ℝ => b0 + r * y) 0 := by fun_prop
  filter_upwards [c.eventually (lt_mem_nhds (show 0 < b0 + 0 * y by simpa using hb))] with r hr
  simp only [Function.comp_apply, zero_mul, add_zero, heldSum_start]
  exact best _ _ hr

/-! ## Theorem 14 -/

/-- **Theorem 14, the first piece.** Let no offset of the piece `[0, h]` be at or past the age of a unit still running or the earlier end of a range (`Fits`, with no row counted from the start,
`Exact`), and let `(a0, b0)` be the best limit law. If the slope of the ceiling in `t` there is below 0, every member with its `s` in the piece is worse than the best limit law. -/
theorem offset_first_piece_falls {data : List OffsetRow} (H : Held data t0) (e : (waysOf rows).map Prod.fst = data) (hh : 0 ≤ h) (F : ∀ k ∈ rows, Fits m h k.1.1 k.1.2)
    (X : ∀ k ∈ rows, Exact m 0 k.1.1 k.1.2) (hb0 : 0 < b0) (best : ∀ a b, 0 < b → farLogLik data m 0 a b ≤ farLogLik data m 0 a0 b0)
    (R : ∀ k ∈ rows, Rightly m 0 h a0 b0 k.1.1 k.1.2 k.2) {g : ℝ} (slope : HasDerivWithinAt (fun t => ceiling m 0 h (waysOf rows) (a0, b0, t)) g (Ici 0) 0) (neg : g < 0) {s : ℝ} (hs : s ∈ Ioc 0 h)
    (hst : 0 < 1 + s * (t0 - m)) {a b : ℝ} (hb : 0 < b) : farLogLik data m s a b < farLogLik data m 0 a0 b0 := by
  have mem : ∀ k ∈ waysOf rows, k.1 ∈ data := fun k hk => e ▸ List.mem_map_of_mem hk
  have up : ∀ k ∈ rows, k.1 ∈ waysOf rows := fun k hk => List.mem_map_of_mem hk
  have down : ∀ {P : OffsetRow × Way → Prop}, (∀ k ∈ rows, P k.1) → ∀ k ∈ waysOf rows, P k := fun h k hk => by obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hk; exact h j hj
  have legal : ∀ k ∈ waysOf rows, k.1.Legal ∧ k.1.l = ⊥ := fun k hk => ⟨H.data.legal _ (mem k hk), H.start _ (mem k hk)⟩
  have first : ∀ k ∈ waysOf rows, (t0 : WithTop ℝ) ≤ k.1.knownBy := fun k hk => H.data.first _ (mem k hk)
  have hn : ∀ k ∈ rows, 0 ≤ k.1.1.n := fun k hk => (legal _ (up k hk)).1.1.le
  have one : 0 < 1 + 0 * (t0 - m) := by simp
  have start : ∀ a b, 0 < b → ceiling m 0 h (waysOf rows) (a, b, 0) = farLogLik data m 0 a b := fun a b hb => by
    rw [ceiling_exact legal le_rfl hh hb (down F) (down X) first one, e]
  have in0 : (a0, b0, 0) ∈ HeldRegion m 0 h rows := by
    have k := (ceiling_above (a := a0) (s := 0) legal le_rfl ⟨le_rfl, hh⟩ hb0 (down F) first one).1
    have z : along 0 h 0 b0 = 0 := by simp [along]
    rw [z] at k
    exact (region_held.mp k).2
  obtain ⟨inside, below⟩ := ceiling_above (a := a) legal le_rfl ⟨hs.1.le, hs.2⟩ hb (down F) first hst
  rw [e] at below
  have plane := ceiling_plane hn le_rfl hh F R in0 inside.1.2 (region_held.mp inside).2
  have same : fderiv ℝ (heldSum m 0 h rows) (a0, b0, 0) (0, 0, 1) = g :=
    (uniqueDiffWithinAt_Ici (0:ℝ)).eq_deriv _ (ceiling_slope hn le_rfl hh F R in0) slope
  have split : ((a, b, along 0 h s b) : ℝ × ℝ × ℝ) - (a0, b0, 0) = (a - a0, b - b0, 0) + along 0 h s b • (0, 0, 1) := by simp
  rw [split, map_add, map_smul, same, flat_at_best hb0 in0 (fun a b hb => by rw [start a b hb, start a0 b0 hb0]; exact best a b hb), start a0 b0 hb0, zero_add, smul_eq_mul] at plane
  have t0' : 0 < along 0 h s b := by
    have := hs.1; have := this.trans_le hs.2
    unfold along; rw [sub_zero, sub_zero]; positivity
  have := mul_neg_of_pos_of_neg t0' neg
  linarith

/-- **Theorem 14.** With the slope below 0 at the best limit law on the first piece, and the number of every other piece below that law's measure, there is no best Weibull with an offset by the product
of spacings. -/
theorem offset_spacings_none_by_pieces {data : List OffsetRow} (hd : PlainRows data) (K : FirstKnown data t0) (T : ¬TiedFirst data t0) (B : BetweenLater data t0) (hm : t0 ≤ m) {mu sigma : ℝ}
    (M : IsBestLimit data mu sigma) (e : (waysOf rows).map Prod.fst = madeRows data) (hh : 0 ≤ h) (F : ∀ k ∈ rows, Fits m h k.1.1 k.1.2) (X : ∀ k ∈ rows, Exact m 0 k.1.1 k.1.2)
    (R : ∀ k ∈ rows, Rightly m 0 h ((m - mu) / sigma) (1 / sigma) k.1.1 k.1.2 k.2) {g : ℝ}
    (slope : HasDerivWithinAt (fun t => ceiling m 0 h (waysOf rows) ((m - mu) / sigma, 1 / sigma, t)) g (Ici 0) 0) (neg : g < 0) {pieces : List (ℝ × ℝ × ℝ)} (C : Covers t0 m ((0, h, 0) :: pieces))
    (S : ∀ k ∈ pieces, Settles (madeRows data) t0 m k.1 k.2.1 k.2.2) (low : ∀ k ∈ pieces, k.2.2 < lawSpacings data (gumbel mu sigma)) :
    ¬∃ gamma alpha beta, IsBestOffsetSpacings data t0 gamma alpha beta := by
  have H := madeRows_held hd K T B
  rw [offset_spacings_best_iff hd K T B M]
  rintro ⟨g', α, β, ⟨hg, ha, hb⟩, above⟩
  obtain ⟨s, a, b, hs, hst, hb', e1⟩ := is_member H.data hm hg ha hb
  have best : ∀ a b, 0 < b → farLogLik (madeRows data) m 0 a b ≤ farLogLik (madeRows data) m 0 ((m - mu) / sigma) (1 / sigma) := fun a b hb => by
    rw [← is_limit_law H.data M.1, limit_law_is H.data hb, ← spacings_is_law_likelihood hd, ← spacings_is_law_likelihood hd]
    exact M.2 _ _ (one_div_pos.mpr hb)
  rw [offsetSpacings_is hd, e1] at above
  obtain ⟨k, hk, hsk⟩ := C s hs hst
  rcases List.mem_cons.mp hk with rfl | hk
  · have k := offset_first_piece_falls (a := a) H e hh F X (one_div_pos.mpr M.1) best R slope neg ⟨hs, hsk.2⟩ hst hb'
    rw [← is_limit_law H.data M.1, ← spacings_is_law_likelihood hd] at k
    linarith
  · linarith [S k hk s hsk hs hst a b hb', low k hk]

/-! ## Theorem 15 -/

/-- **Theorem 15, 1.** The best limit law is on the side of each point `p` that the slope of the limit laws' measure at `p` points to. -/
theorem in_the_triangle (hn : ∀ k ∈ rows, 0 ≤ k.1.1.n) (h0 : (a0, b0, 0) ∈ HeldRegion m l h rows) {p : ℝ × ℝ} (hp : 0 < p.2) (hp' : (p.1, p.2, 0) ∈ HeldRegion m l h rows)
    (best : ∀ a b, 0 < b → ceiling m l h (waysOf rows) (a, b, 0) ≤ ceiling m l h (waysOf rows) (a0, b0, 0)) :
    0 ≤ fderiv ℝ (heldSum m l h rows) (p.1, p.2, 0) (a0 - p.1, b0 - p.2, 0) := by
  have k := below_plane_in (heldSum_concave hn) hp' h0 (heldSum_smooth hp').hasFDerivWithinAt
  have e : ((a0, b0, 0) : ℝ × ℝ × ℝ) - (p.1, p.2, 0) = (a0 - p.1, b0 - p.2, 0) := by simp
  rw [e, heldSum_start, heldSum_start] at k
  linarith [best p.1 p.2 hp]

/-- **Theorem 15, 2.** The slope of `V` in `t` at the best limit law, from the slopes at any point `(q, -τ)` with `τ > 0`. -/
theorem slope_from_near (hn : ∀ k ∈ rows, 0 ≤ k.1.1.n) (hb : 0 < b0) (h0 : (a0, b0, 0) ∈ HeldRegion m l h rows)
    (best : ∀ a b, 0 < b → ceiling m l h (waysOf rows) (a, b, 0) ≤ ceiling m l h (waysOf rows) (a0, b0, 0)) {q : ℝ × ℝ} {τ : ℝ} (hτ : 0 < τ) (hq : (q.1, q.2, -τ) ∈ HeldRegion m l h rows) :
    fderiv ℝ (heldSum m l h rows) (a0, b0, 0) (0, 0, 1) ≤
      fderiv ℝ (heldSum m l h rows) (q.1, q.2, -τ) (0, 0, 1) + 1 / τ * fderiv ℝ (heldSum m l h rows) (q.1, q.2, -τ) (a0 - q.1, b0 - q.2, 0) := by
  have k1 := below_plane_in (heldSum_concave hn) hq h0 (heldSum_smooth hq).hasFDerivWithinAt
  have k2 := below_plane_in (heldSum_concave hn) h0 hq (heldSum_smooth h0).hasFDerivWithinAt
  have e1 : ((a0, b0, 0) : ℝ × ℝ × ℝ) - (q.1, q.2, -τ) = (a0 - q.1, b0 - q.2, 0) + τ • (0, 0, 1) := by simp
  have e2 : ((q.1, q.2, -τ) : ℝ × ℝ × ℝ) - (a0, b0, 0) = (q.1 - a0, q.2 - b0, 0) + (-τ) • (0, 0, 1) := by simp
  rw [e1, map_add, map_smul, smul_eq_mul] at k1
  rw [e2, map_add, map_smul, smul_eq_mul, flat_at_best hb h0 best] at k2
  set g := fderiv ℝ (heldSum m l h rows) (a0, b0, 0) (0, 0, 1)
  set A := fderiv ℝ (heldSum m l h rows) (q.1, q.2, -τ) (0, 0, 1)
  set D := fderiv ℝ (heldSum m l h rows) (q.1, q.2, -τ) (a0 - q.1, b0 - q.2, 0)
  have k3 : (g - A) * τ ≤ D := by nlinarith
  have k4 : g - A ≤ D / τ := (le_div_iff₀ hτ).mpr k3
  have : 1 / τ * D = D / τ := by ring
  linarith

/-- **Theorem 15, the corners.** The points `θ` with `g_j (θ - p_j) ≥ 0` for each `j`, where the `g_j` have a mix that is 0 with all its weights above 0 and leave no direction out, are a triangle with the
corners `C k`: a linear function is on it nowhere above its highest value at them. -/
theorem corner_highest {ι E : Type*} [Fintype ι] [Nonempty ι] [AddCommGroup E] [Module ℝ E] {g : ι → E →ₗ[ℝ] ℝ} {p : ι → E} {c : ι → ℝ} (hc : ∀ j, 0 < c j) (h0 : ∑ j, c j • g j = 0)
    (all : ∀ θ, (∀ j, g j θ = 0) → θ = 0) {C : ι → E} (hC : ∀ k j, j ≠ k → g j (C k - p j) = 0) {θ : E} (hθ : ∀ j, 0 ≤ g j (θ - p j)) (L : E →ₗ[ℝ] ℝ) : ∃ k, L θ ≤ L (C k) := by
  classical
  have mix : ∀ x, ∑ j, c j * g j x = 0 := fun x => by simpa using congrArg (fun f : E →ₗ[ℝ] ℝ => f x) h0
  set T := ∑ j, c j * g j (θ - p j) with hT
  have T0 : 0 ≤ T := Finset.sum_nonneg fun j _ => mul_nonneg (hc j).le (hθ j)
  have eT : ∀ x, ∑ j, c j * g j (x - p j) = T := fun x => by
    have : ∀ x, ∑ j, c j * g j (x - p j) = -∑ j, c j * g j (p j) := fun x => by
      simp only [map_sub, mul_sub, Finset.sum_sub_distrib, mix, zero_sub]
    rw [hT, this, this]
  have at_corner : ∀ k, c k * g k (C k - p k) = T := fun k => by
    rw [← eT (C k), Finset.sum_eq_single k (fun j _ hj => by rw [hC k j hj, mul_zero]) fun h => absurd (Finset.mem_univ k) h]
  rcases T0.eq_or_lt with h | h
  · -- all the points are one
    obtain ⟨k⟩ := (inferInstance : Nonempty ι)
    refine ⟨k, le_of_eq ?_⟩
    have z1 : ∀ j, g j (θ - p j) = 0 := fun j => by
      have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => mul_nonneg (hc j).le (hθ j)).mp h.symm j (Finset.mem_univ j)
      exact (mul_eq_zero.mp this).resolve_left (hc j).ne'
    have z2 : ∀ j, g j (C k - p j) = 0 := fun j => by
      rcases eq_or_ne j k with rfl | hj
      · have := at_corner j; rw [← h] at this; exact (mul_eq_zero.mp this).resolve_left (hc j).ne'
      · exact hC k j hj
    have : θ - C k = 0 := all _ fun j => by
      have : θ - C k = (θ - p j) - (C k - p j) := by abel
      rw [this, map_sub, z1, z2, sub_zero]
    rw [sub_eq_zero.mp this]
  · set lam : ι → ℝ := fun k => c k * g k (θ - p k) / T with hlam
    have l0 : ∀ k, 0 ≤ lam k := fun k => div_nonneg (mul_nonneg (hc k).le (hθ k)) h.le
    have l1 : ∑ k, lam k = 1 := by rw [← Finset.sum_div]; exact div_self h.ne'
    have e : θ = ∑ k, lam k • C k := by
      rw [← sub_eq_zero]
      refine all _ fun j => ?_
      have s1 : ∑ k, lam k * g j (C k - p j) = lam j * g j (C j - p j) :=
        Finset.sum_eq_single j (fun k _ hk => by rw [hC k j hk.symm, mul_zero]) fun h => absurd (Finset.mem_univ j) h
      have s2 : ∑ k, lam k * g j (C k - p j) = ∑ k, lam k * g j (C k) - g j (p j) := by
        simp only [map_sub, mul_sub, Finset.sum_sub_distrib]; rw [← Finset.sum_mul, l1, one_mul]
      have s3 : lam j * g j (C j - p j) = g j (θ - p j) := by
        have k1 := at_corner j
        have k2 : g j (C j - p j) = T / c j := by rw [eq_div_iff (hc j).ne']; linarith
        rw [k2, hlam]
        have := (hc j).ne'; have := h.ne'
        field_simp
      rw [map_sub, map_sum]
      simp only [map_smul, smul_eq_mul]
      have s4 := map_sub (g j) θ (p j)
      linarith
    by_contra no
    push Not at no
    have big : ∑ k, lam k * L (C k) < ∑ k, lam k * L θ := by
      obtain ⟨k, hk⟩ : ∃ k, 0 < lam k := by
        by_contra none
        push Not at none
        have : ∑ k, lam k ≤ 0 := Finset.sum_nonpos fun k _ => none k
        linarith
      exact Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (no j).le (l0 j)) ⟨k, Finset.mem_univ k, mul_lt_mul_of_pos_left (no k) hk⟩
    rw [← Finset.sum_mul, l1, one_mul] at big
    have : L θ = ∑ k, lam k * L (C k) := by conv_lhs => rw [e, map_sum]
                                            simp only [map_smul, smul_eq_mul]
    linarith

/-- A point `(a, b)` at `t = 0`. -/
noncomputable def atStart : (ℝ × ℝ) →ₗ[ℝ] ℝ × ℝ × ℝ := (LinearMap.fst ℝ ℝ ℝ).prod ((LinearMap.snd ℝ ℝ ℝ).prod 0)

/-- The slope of `V` in `(a, b)` at a point. -/
noncomputable def flatSlope (m l h : ℝ) (rows : List ((OffsetRow × Way) × Bool)) (v : ℝ × ℝ × ℝ) : (ℝ × ℝ) →ₗ[ℝ] ℝ := (fderiv ℝ (heldSum m l h rows) v).toLinearMap ∘ₗ atStart

lemma flatSlope_apply (v : ℝ × ℝ × ℝ) (θ : ℝ × ℝ) : flatSlope m l h rows v θ = fderiv ℝ (heldSum m l h rows) v (θ.1, θ.2, 0) := rfl

/-- **Theorem 15, both parts.** Three points `p` near the best limit law, whose slopes have a mix that is 0 with weights above 0 and leave no direction out; the corners `C` of the triangle that they
make; and any point `(q, -τ)`, `τ > 0`. Then the slope of the ceiling in `t` at the best limit law is at most `N`, if the page's bound is at each corner. -/
theorem slope_at_most (hn : ∀ k ∈ rows, 0 ≤ k.1.1.n) (hb : 0 < b0) (h0 : (a0, b0, 0) ∈ HeldRegion m l h rows)
    (best : ∀ a b, 0 < b → ceiling m l h (waysOf rows) (a, b, 0) ≤ ceiling m l h (waysOf rows) (a0, b0, 0)) {p : Fin 3 → ℝ × ℝ} (hp : ∀ j, 0 < (p j).2)
    (hp' : ∀ j, ((p j).1, (p j).2, 0) ∈ HeldRegion m l h rows) {c : Fin 3 → ℝ} (hc : ∀ j, 0 < c j) (mix : ∑ j, c j • flatSlope m l h rows ((p j).1, (p j).2, 0) = 0)
    (all : ∀ θ, (∀ j, flatSlope m l h rows ((p j).1, (p j).2, 0) θ = 0) → θ = 0) {C : Fin 3 → ℝ × ℝ}
    (hC : ∀ k j, j ≠ k → flatSlope m l h rows ((p j).1, (p j).2, 0) (C k - p j) = 0) {q : ℝ × ℝ} {τ : ℝ} (hτ : 0 < τ) (hq : (q.1, q.2, -τ) ∈ HeldRegion m l h rows) {N : ℝ}
    (hN : ∀ k, fderiv ℝ (heldSum m l h rows) (q.1, q.2, -τ) (0, 0, 1) + 1 / τ * flatSlope m l h rows (q.1, q.2, -τ) (C k - q) ≤ N) :
    fderiv ℝ (heldSum m l h rows) (a0, b0, 0) (0, 0, 1) ≤ N := by
  have near := slope_from_near hn hb h0 best hτ hq
  have inside : ∀ j, 0 ≤ flatSlope m l h rows ((p j).1, (p j).2, 0) ((a0, b0) - p j) := fun j => in_the_triangle hn h0 (hp j) (hp' j) best
  obtain ⟨k, hk⟩ := corner_highest hc mix all hC inside (flatSlope m l h rows (q.1, q.2, -τ))
  have e : fderiv ℝ (heldSum m l h rows) (q.1, q.2, -τ) (a0 - q.1, b0 - q.2, 0) = flatSlope m l h rows (q.1, q.2, -τ) ((a0, b0) - q) := rfl
  rw [e, map_sub] at near
  have k1 := hN k
  rw [map_sub] at k1
  have : 1 / τ * (flatSlope m l h rows (q.1, q.2, -τ) (a0, b0) - flatSlope m l h rows (q.1, q.2, -τ) q) ≤
      1 / τ * (flatSlope m l h rows (q.1, q.2, -τ) (C k) - flatSlope m l h rows (q.1, q.2, -τ) q) := mul_le_mul_of_nonneg_left (by linarith) (one_div_pos.mpr hτ).le
  linarith

/-! ### Which linear function holds a row -/

/-- One of the two always does. -/
lemma rightly_one (row : OffsetRow) (w : Way) : ∃ on, Rightly m l h a0 b0 row w on := by
  obtain ⟨seen, l', r, n⟩ := row
  unfold Rightly
  cases seen with
  | failedAt x => rcases le_total (highLine m l h x (a0, b0, 0)) 0 with k | k; exacts [⟨true, by simpa using k⟩, ⟨false, by simpa using k⟩]
  | failedBetween p q =>
    cases w with
    | whole => rcases le_total (highLine m l h p (a0, b0, 0)) (bestPlace (width m l h p q (a0, b0, 0))) with k | k; exacts [⟨true, by simpa using k⟩, ⟨false, by simpa using k⟩]
    | _ => exact ⟨true, trivial⟩
  | _ => exact ⟨true, by cases w <;> trivial⟩

/-- The best place of a range falls as the range gets wider. -/
lemma bestPlace_falls {w w' : ℝ} (hw : 0 < w) (h : w ≤ w') : bestPlace w' ≤ bestPlace w := by
  have hw' := hw.trans_le h
  have e1 : 0 < exp w - 1 := by linarith [add_one_lt_exp hw.ne']
  have e2 : 0 < exp w' - 1 := by linarith [add_one_lt_exp hw'.ne']
  refine log_le_log (div_pos hw' e2) ?_
  rw [div_le_div_iff₀ e2 e1]
  have k := convexOn_exp.2 (mem_univ 0) (mem_univ w') (show 0 ≤ 1 - w / w' from sub_nonneg.mpr ((div_le_one hw').mpr h)) (div_nonneg hw.le hw'.le) (by ring)
  have e : (1 - w / w') • (0:ℝ) + (w / w') • w' = w := by simp only [smul_eq_mul]; field_simp; ring
  rw [e, exp_zero] at k
  simp only [smul_eq_mul, mul_one] at k
  have k2 := mul_le_mul_of_nonneg_left k hw'.le
  have e3 : w' * (1 - w / w' + w / w' * exp w') = w' - w + w * exp w' := by field_simp
  rw [e3] at k2
  linarith

/-- The row is held rightly by this side, by its values at the corners `C` of the triangle that holds the best limit law. -/
def RightlyByCorners (m l h : ℝ) (C : Fin 3 → ℝ × ℝ) (row : OffsetRow) (w : Way) (on : Bool) : Prop :=
  match row.seen, w with
  | .failedAt x, _ => if on then ∀ j, highLine m l h x (atStart (C j)) ≤ 0 else ∀ j, 0 ≤ highLine m l h x (atStart (C j))
  | .failedBetween p q, .whole => (∀ k, 0 < width m l h p q (atStart (C k))) ∧
      if on then ∀ j k, highLine m l h p (atStart (C j)) ≤ bestPlace (width m l h p q (atStart (C k)))
      else ∀ j k, bestPlace (width m l h p q (atStart (C k))) ≤ highLine m l h p (atStart (C j))
  | _, _ => True

/-- The triangle's corners say on which linear function a row is held at the best limit law, wherever they agree. (`low` and `high`: a linear function at a point of the triangle is between its values
at two corners, by `corner_highest`.) -/
theorem rightly_from_corners {C : Fin 3 → ℝ × ℝ} (high : ∀ L : (ℝ × ℝ) →ₗ[ℝ] ℝ, ∃ k, L (a0, b0) ≤ L (C k)) {row : OffsetRow} {w : Way} {on : Bool} (h0 : Sound m l h row w (a0, b0, 0))
    (R : RightlyByCorners m l h C row w on) : Rightly m l h a0 b0 row w on := by
  have low : ∀ L : (ℝ × ℝ) →ₗ[ℝ] ℝ, ∃ k, L (C k) ≤ L (a0, b0) := fun L => by
    obtain ⟨k, hk⟩ := high (-L)
    exact ⟨k, by simpa using hk⟩
  have e : ((a0, b0, 0) : ℝ × ℝ × ℝ) = atStart (a0, b0) := rfl
  obtain ⟨seen, l', r, n⟩ := row
  unfold Rightly
  unfold RightlyByCorners at R
  unfold Sound at h0
  rw [e] at *
  cases seen with
  | failedAt x =>
    cases on
    · obtain ⟨k, hk⟩ := low (highLine m l h x ∘ₗ atStart)
      have := (by simpa using R : ∀ j, 0 ≤ highLine m l h x (atStart (C j))) k
      simpa using this.trans hk
    · obtain ⟨k, hk⟩ := high (highLine m l h x ∘ₗ atStart)
      have := (by simpa using R : ∀ j, highLine m l h x (atStart (C j)) ≤ 0) k
      simpa using hk.trans this
  | failedBetween p q =>
    cases w with
    | whole =>
      obtain ⟨pos, R⟩ := R
      cases on
      · obtain ⟨k, hk⟩ := low (highLine m l h p ∘ₗ atStart)
        obtain ⟨j, hj⟩ := low (width m l h p q ∘ₗ atStart)
        have k1 := (by simpa using R : ∀ j k, bestPlace (width m l h p q (atStart (C k))) ≤ highLine m l h p (atStart (C j))) k j
        simpa using (bestPlace_falls (pos j) hj).trans (k1.trans hk)
      · obtain ⟨k, hk⟩ := high (highLine m l h p ∘ₗ atStart)
        obtain ⟨j, hj⟩ := high (width m l h p q ∘ₗ atStart)
        have k1 := (by simpa using R : ∀ j k, highLine m l h p (atStart (C j)) ≤ bestPlace (width m l h p q (atStart (C k)))) k j
        simpa using hk.trans (k1.trans (bestPlace_falls h0 hj))
    | _ => trivial
  | _ => cases w <;> trivial

end Surpyval.MeasureOffset

#print axioms Surpyval.MeasureOffset.heldSum_concave
#print axioms Surpyval.MeasureOffset.ceiling_plane
#print axioms Surpyval.MeasureOffset.ceiling_slope
#print axioms Surpyval.MeasureOffset.offset_first_piece_falls
#print axioms Surpyval.MeasureOffset.offset_spacings_none_by_pieces
#print axioms Surpyval.MeasureOffset.in_the_triangle
#print axioms Surpyval.MeasureOffset.slope_from_near
#print axioms Surpyval.MeasureOffset.corner_highest
#print axioms Surpyval.MeasureOffset.slope_at_most
#print axioms Surpyval.MeasureOffset.rightly_from_corners
