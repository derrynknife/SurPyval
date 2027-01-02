import SurpyvalProofs.OffsetEnds
import SurpyvalProofs.OffsetRowBounds

/-!
# The corner: the last offsets before an exact first failure (Theorem 10)

The data are those of `OffsetEnds.lean`: units with counts, watched from the start, with no end of a window; failures at a known age, running units, units found failed by an age,
and ranges. `x1` is the first age at which, or by which, a unit is known to have failed, and here some units failed at `x1` itself. The model is a Weibull with an offset before
`x1`. The package uses the theorem where there are no ranges.

The offset is `e^(-1 / e)` before `x1`, with `e` from 0 on, and a Weibull there has the shape `B e` and the scale `e^(-a / (B e))`: `z = a + B y` with
`y = e log (d + e^(-1 / e))` at an age `d` after `x1` (`cornerAge`). `cornerLogLik` is the log-likelihood without what depends on `e` alone, which has no limit at `e = 0`:
`log e` for each failure at a known age, and `- log` of its time from the offset (`near_is_corner`, `corner_is_offset`). `cornerSlope` is its slope in `e` with `a` and `B` held
(`corner_slope`).

* **Theorem 10**, `rises_in_corner`: let `n1` be the count of the failures at `x1`, `R` that of all failures at a known age, and let `A ≥ 0` be at least `cornerSlope` at the best
  `(a, B)` for every `e` from 0 to `e1`. If `e1 R - n1 + e1² A < 0`, and the offset `e^(-1 / e1)` before `x1` is past every earlier age, the likelihood with the best scale and
  shape at each offset rises all the way from there to `x1`.
* **Theorem 10 with the `A` that is worked out**, `rises_in_checked_corner`: on rows without ranges `A` comes from Theorem 8 on one cell, `e` from 0 to `e1 ≤ 1/4`. The numbers of
  the corner's chart are in the ranges `cornerRange` all over the cell (`corner_in_range`), and what is asked of the cell is a list of inequalities between numbers, as for a cell
  of the other two charts (`OffsetRowBounds.lean`, `OffsetCellBound.lean`). The end `e = 0` is not on any cell that Theorem 8 is used for here: it is used from each `u > 0` to
  `e1`, with the same numbers.

That given data have such numbers is a computation, and not shown here.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The chart -/

/-- `y` in the corner. -/
noncomputable def cornerAge (e d : ℝ) : ℝ := e * log (d + exp (-(1 / e)))

/-- Its slope in `e`, for `e > 0`. -/
noncomputable def cornerAge1 (e d : ℝ) : ℝ := log (d + exp (-(1 / e))) + exp (-(1 / e)) / (e * (d + exp (-(1 / e))))

/-- The hazard summed up to the age `t`. -/
noncomputable def cornerCum (x1 e a B t : ℝ) : ℝ := if 0 < t - x1 + exp (-(1 / e)) then exp (a + B * cornerAge e (t - x1)) else 0

/-- The log hazard at the age `t`, without `log e` and `- log` of the time from the offset. -/
noncomputable def cornerHaz (x1 e a B t : ℝ) : ℝ := a + log B + B * cornerAge e (t - x1)

/-- The log-likelihood in the corner, without what depends on `e` alone. -/
noncomputable def cornerLogLik (rows : List OffsetRow) (x1 e a B : ℝ) : ℝ :=
  (rows.map fun row => row.value (cornerHaz x1 e a B) (since (cornerCum x1 e a B) row.l)).sum

/-- Its slope in `e`, with `a` and `B` held. -/
noncomputable def cornerSlope (rows : List OffsetRow) (x1 e a B : ℝ) : ℝ :=
  (rows.map (OffsetRow.slope (fun t => B * cornerAge1 e (t - x1)) (fun t => B * cornerAge1 e (t - x1)) (cornerCum x1 e a B))).sum

/-- What is left out of a row: only a failure at a known age has something. -/
noncomputable def OffsetRow.cornerRest (x1 e : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => row.n * (log e - log (x - x1 + exp (-(1 / e))))
  | _ => 0

/-- The corner is the near chart, with `q = 1 / e` and the shape `B e`. -/
theorem near_is_corner (rows : List OffsetRow) {x1 e a B : ℝ} (he : 0 < e) (hB : 0 < B) :
    nearLogLik rows x1 (1 / e) a (B * e) = cornerLogLik rows x1 e a B + (rows.map (OffsetRow.cornerRest x1 e)).sum := by
  have cum : nearCum x1 (1 / e) a (B * e) = cornerCum x1 e a B := by
    funext t; unfold nearCum cornerCum nearAge cornerAge; rw [mul_assoc]
  unfold nearLogLik cornerLogLik
  rw [cum, ← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun row _ => ?_
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp only [OffsetRow.value, OffsetRow.cornerRest, nearHaz, cornerHaz, nearAge, cornerAge, log_mul hB.ne' he.ne'] <;> ring

/-- So it is the log-likelihood of the Weibull with the offset `x1 - e^(-1 / e)`, the shape `B e` and the scale `e^(-a / (B e))`, but for what depends on `e` alone. -/
theorem corner_is_offset {rows : List OffsetRow} {x1 e a B : ℝ} (H : OffsetData rows x1) (he : 0 < e) (hB : 0 < B) :
    offsetLogLik rows (x1 - exp (-(1 / e))) (exp (-(a / (B * e)))) (B * e) = cornerLogLik rows x1 e a B + (rows.map (OffsetRow.cornerRest x1 e)).sum := by
  rw [← near_is_corner rows he hB, near_is_offset H (by positivity)]

/-! ## The slope in `e` -/

lemma corner_time {e : ℝ} (he : 0 < e) : HasDerivAt (fun e : ℝ => exp (-(1 / e))) (exp (-(1 / e)) / e ^ 2) e := by
  have k : HasDerivAt (fun e : ℝ => -(1 / e)) (1 / e ^ 2) e := by
    simp only [one_div]
    exact (hasDerivAt_inv he.ne').neg.congr_deriv (neg_neg _)
  exact k.exp.congr_deriv (by ring)

lemma corner_log {e d : ℝ} (he : 0 < e) (h : 0 < d + exp (-(1 / e))) :
    HasDerivAt (fun e : ℝ => log (d + exp (-(1 / e)))) (exp (-(1 / e)) / e ^ 2 / (d + exp (-(1 / e)))) e :=
  ((corner_time he).const_add d).log h.ne'

lemma cornerAge_slope {e d : ℝ} (he : 0 < e) (h : 0 < d + exp (-(1 / e))) : HasDerivAt (fun e => cornerAge e d) (cornerAge1 e d) e := by
  refine ((hasDerivAt_id e).mul (corner_log he h)).congr_deriv ?_
  have := h.ne'
  simp only [id_eq, cornerAge1]
  field_simp

section Slope

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥)
include H hl

/-- `cornerSlope` is the slope, where the offset is not at an age. -/
theorem corner_slope {e a B : ℝ} (he : 0 < e) (hB : 0 < B) (off : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t - x1 + exp (-(1 / e)) ≠ 0) :
    HasDerivAt (fun e => cornerLogLik rows x1 e a B) (cornerSlope rows x1 e a B) e := by
  refine slopes_add fun row hrow => ?_
  have v0 := exp_pos (-(1 / e))
  have pos : ∀ t, x1 ≤ t → 0 < cornerCum x1 e a B t := fun t ht => by
    unfold cornerCum; rw [ite_eq_left (by linarith)]; exact exp_pos _
  have h1 := H.first row hrow
  have h2 := (H.legal row hrow).2
  refine row_slope (hl row hrow) (g := fun e => cornerHaz x1 e a B) (D := fun e => cornerCum x1 e a B) (fun x eq => ?_) (fun t ht => ?_) (fun x eq => ?_) fun u v eq => ?_
  · unfold OffsetRow.knownBy at h1; rw [eq] at h1
    have h1 : x1 ≤ x := WithTop.coe_le_coe.mp h1
    exact ((cornerAge_slope he (by linarith)).const_mul B).const_add (a + log B)
  · have c : ContinuousAt (fun e => t - x1 + exp (-(1 / e))) e := ((corner_time he).const_add _).continuousAt
    rcases (off row hrow t ht).lt_or_gt with h | h
    · have ev : (fun e => cornerCum x1 e a B t) =ᶠ[𝓝 e] fun _ => 0 := by
        filter_upwards [c.eventually_lt_const h] with r hr
        unfold cornerCum; rw [ite_eq_right (by linarith)]
      have e0 : cornerCum x1 e a B t = 0 := by unfold cornerCum; rw [ite_eq_right (by linarith)]
      simp only [e0, zero_mul]
      exact (hasDerivAt_const e (0:ℝ)).congr_of_eventuallyEq ev
    · have ev : (fun e => cornerCum x1 e a B t) =ᶠ[𝓝 e] fun e => exp (a + B * cornerAge e (t - x1)) := by
        filter_upwards [c.eventually_const_lt h] with r hr
        unfold cornerCum; rw [ite_eq_left hr]
      have e0 : cornerCum x1 e a B t = exp (a + B * cornerAge e (t - x1)) := by unfold cornerCum; rw [ite_eq_left h]
      refine HasDerivAt.congr_of_eventuallyEq ?_ ev
      simp only [e0]
      exact (((cornerAge_slope he h).const_mul B).const_add a).exp
  · unfold OffsetRow.knownBy at h1; rw [eq] at h1
    exact pos x (WithTop.coe_le_coe.mp h1)
  · unfold OffsetRow.knownBy at h1; rw [eq] at h1 h2
    have h1 : x1 ≤ v := WithTop.coe_le_coe.mp h1
    have huv : u < v := h2.2.1
    show cornerCum _ _ _ _ _ < cornerCum _ _ _ _ _
    unfold cornerCum
    rw [ite_eq_left (by linarith : 0 < v - x1 + exp (-(1 / e)))]
    split_ifs with c
    · refine exp_lt_exp.mpr (add_lt_add_right (mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_left (log_lt_log c (by linarith)) he) hB) a)
    · exact exp_pos _

end Slope

/-- What is left out rises with `1 / e`: its slope in `e` is at most `R / e - n1 / e²`. -/
lemma rest_slope {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) {e : ℝ} (he : 0 < e) :
    ∃ D, HasDerivAt (fun e => (rows.map (OffsetRow.cornerRest x1 e)).sum) D e ∧
      D ≤ (rows.map OffsetRow.failed).sum / e - (rows.map (OffsetRow.exactFirst x1)).sum / e ^ 2 := by
  have v0 := exp_pos (-(1 / e))
  set f' : OffsetRow → ℝ := fun row => match row.seen with
    | .failedAt x => row.n * (1 / e - exp (-(1 / e)) / e ^ 2 / (x - x1 + exp (-(1 / e))))
    | _ => 0 with hf
  refine ⟨(rows.map f').sum, slopes_add fun row hrow => ?_, ?_⟩
  · have h1 := H.first row hrow
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x =>
      have h1 : x1 ≤ x := WithTop.coe_le_coe.mp h1
      simp only [OffsetRow.cornerRest, hf]
      refine HasDerivAt.const_mul n ?_
      have k := hasDerivAt_log he.ne'
      rw [← one_div] at k
      exact k.sub (corner_log he (by linarith))
    | running x => exact hasDerivAt_const e 0
    | failedBy x => exact hasDerivAt_const e 0
    | failedBetween u v => exact hasDerivAt_const e 0
  · rw [div_eq_mul_one_div, div_eq_mul_one_div _ (e ^ 2), ← List.sum_map_mul_right, ← List.sum_map_mul_right, ← sum_minus]
    refine List.sum_le_sum fun row hrow => ?_
    have h1 := H.first row hrow
    have hn := (H.legal row hrow).1.le
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x =>
      have h1 : x1 ≤ x := WithTop.coe_le_coe.mp h1
      simp only [OffsetRow.failed, OffsetRow.exactFirst, hf]
      split_ifs with c
      · rw [c, sub_self, zero_add, div_right_comm, div_self v0.ne']
        exact le_of_eq (by ring)
      · have k : 0 ≤ exp (-(1 / e)) / e ^ 2 / (x - x1 + exp (-(1 / e))) := by
          have : 0 < x - x1 + exp (-(1 / e)) := by linarith
          positivity
        have := mul_nonneg hn k
        linarith
    | running x => simp [OffsetRow.failed, OffsetRow.exactFirst, hf]
    | failedBy x => simp [OffsetRow.failed, OffsetRow.exactFirst, hf]
    | failedBetween u v => simp [OffsetRow.failed, OffsetRow.exactFirst, hf]

/-- A continuous function that is higher a little after each point from `Q` on rises from `Q` on. -/
lemma rises_of_higher_after {P : ℝ → ℝ} (cont : Continuous P) {Q : ℝ} (h : ∀ q, Q ≤ q → ∃ᶠ r in 𝓝[>] q, P q < P r) : StrictMonoOn P (Ici Q) := by
  intro q1 h1 q2 h2 h12
  have h1 : Q ≤ q1 := h1
  -- a highest point can only be the last
  have key : ∀ m ∈ Icc q1 q2, IsMaxOn P (Icc q1 q2) m → m = q2 := fun m hm top => by
    by_contra hne
    have lt : m < q2 := lt_of_le_of_ne hm.2 hne
    obtain ⟨r, hr, hr1, hr2⟩ := ((h m (h1.trans hm.1)).and_eventually (Ioo_mem_nhdsGT lt)).exists
    exact absurd (top (show r ∈ Icc q1 q2 from ⟨hm.1.trans hr1.le, hr2.le⟩)) (not_le.mpr hr)
  obtain ⟨m, hm, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr h12.le) (cont.continuousOn (s := Icc q1 q2))
  obtain rfl := key m hm top
  refine lt_of_le_of_ne (top ⟨le_rfl, h12.le⟩) fun e => h12.ne (key q1 ⟨le_rfl, h12.le⟩ fun r hr => ?_)
  show P r ≤ P q1
  rw [e]; exact top hr

/-! ## The theorem -/

/-- `(a, B)` is a best point of the corner at `e`. -/
def IsBestInCorner (rows : List OffsetRow) (x1 e a B : ℝ) : Prop := 0 < B ∧ ∀ a' B', 0 < B' → cornerLogLik rows x1 e a' B' ≤ cornerLogLik rows x1 e a B

/-- **The corner (Theorem 10).** Let `A ≥ 0` be at least the slope in `e` of the highest value over `(a, B)` of `cornerLogLik`, for every `e` from 0 to `e1`. If
`e1 R - n1 + e1² A < 0`, the likelihood with the best scale and shape at each offset rises all the way from the offset `x1 - e^(-1 / e1)` to the first failure. -/
theorem rises_in_corner {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
    {e1 A : ℝ} (he1 : 0 < e1) (past : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t < x1 → t < x1 - exp (-(1 / e1))) (hA : 0 ≤ A)
    (slope : ∀ e, 0 < e → e ≤ e1 → ∀ a B, IsBestInCorner rows x1 e a B → cornerSlope rows x1 e a B ≤ A)
    (enough : e1 * (rows.map OffsetRow.failed).sum - (rows.map (OffsetRow.exactFirst x1)).sum + e1 ^ 2 * A < 0) :
    StrictMonoOn (offsetProfile rows x1) (Ici (exp (1 / e1))) := by
  set R := (rows.map OffsetRow.failed).sum with hR
  set n1 := (rows.map (OffsetRow.exactFirst x1)).sum with hn1
  have R0 : 0 ≤ R := List.sum_nonneg fun y hy => by
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
    have := (H.legal row hrow).1.le
    unfold OffsetRow.failed; split <;> simp [this]
  have hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b := by
    by_contra c
    push Not at c
    have : n1 = 0 := List.sum_eq_zero fun y hy => by
      obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
      unfold OffsetRow.exactFirst; split
      · next x e => exact absurd e ((c row hrow).1 x)
      · rfl
    have : 0 ≤ e1 * R := by positivity
    have : 0 ≤ e1 ^ 2 * A := by positivity
    linarith
  have main : StrictMonoOn (fun q => offsetProfile rows x1 (exp q)) (Ici (1 / e1)) := by
    refine rises_of_higher_after (profile_moves H hl hd best) fun q hq => ?_
    have q0 : 0 < q := (one_div_pos.mpr he1).trans_le hq
    set e := 1 / q with he
    have e0 : 0 < e := one_div_pos.mpr q0
    have ee : e ≤ e1 := (one_div_le q0 he1).mpr hq
    have qe : q = 1 / e := by rw [he, one_div_one_div]
    obtain ⟨⟨a, b⟩, hb, top, eq, -⟩ := near_best H best q
    simp only at hb top eq
    set B := b / e with hB
    have B0 : 0 < B := div_pos hb e0
    have bB : b = B * e := by rw [hB, div_mul_cancel₀ _ e0.ne']
    rw [qe] at top
    have isBest : IsBestInCorner rows x1 e a B := ⟨B0, fun a' B' hB' => by
      have := top a' (B' * e) (by positivity)
      rw [bB, near_is_corner rows e0 hB', near_is_corner rows e0 B0] at this
      linarith⟩
    have off : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t - x1 + exp (-(1 / e)) ≠ 0 := fun row hrow t ht => by
      have v0 := exp_pos (-(1 / e))
      rcases lt_or_ge t x1 with c | c
      · have k := past row hrow t ht c
        have : exp (-(1 / e)) ≤ exp (-(1 / e1)) := exp_le_exp.mpr (neg_le_neg (one_div_le_one_div_of_le e0 ee))
        exact (by linarith : t - x1 + exp (-(1 / e)) < 0).ne
      · exact (by linarith : 0 < t - x1 + exp (-(1 / e))).ne'
    -- with `(a, B)` held the likelihood falls as `e` grows
    obtain ⟨D, dD, hD⟩ := rest_slope H e0
    have d := (corner_slope H hl (a := a) e0 B0 off).add dD
    have neg : cornerSlope rows x1 e a B + D < 0 := by
      have k := slope e e0 ee a B isBest
      have k2 : e * R - n1 + e ^ 2 * A < 0 := by
        have : e * R ≤ e1 * R := by gcongr
        have : e ^ 2 * A ≤ e1 ^ 2 * A := by gcongr
        linarith
      have k3 : A + (R / e - n1 / e ^ 2) = (e * R - n1 + e ^ 2 * A) / e ^ 2 := by field_simp; ring
      have k4 := div_neg_of_neg_of_pos k2 (by positivity : 0 < e ^ 2)
      linarith
    -- so a little nearer to `x1` it is higher
    have ev := ((hasDerivAt_iff_tendsto_slope.mp d).eventually_lt_const neg).filter_mono (nhdsWithin_mono _ (fun x (hx : x < e) => ne_of_lt hx) : 𝓝[<] e ≤ _)
    have t : Tendsto (fun r : ℝ => 1 / r) (𝓝[>] q) (𝓝[<] e) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
      · rw [he]; exact ((continuousAt_const.div continuousAt_id q0.ne').tendsto).mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with r hr using one_div_lt_one_div_of_lt q0 hr
    refine (((t.eventually ev).and self_mem_nhdsWithin).mono fun r hr => ?_).frequently
    have hr2 : q < r := hr.2
    have r0 : 0 < r := q0.trans hr2
    have hr1 := hr.1
    have lt : 1 / r < e := one_div_lt_one_div_of_lt q0 hr2
    rw [slope_def_field, div_lt_iff_of_neg (by linarith), zero_mul] at hr1
    have hr1 := sub_pos.mp hr1
    simp only [Pi.add_apply] at hr1
    have f0 := one_div_pos.mpr r0
    rw [← near_is_corner rows e0 B0, ← near_is_corner rows f0 B0, one_div_one_div r, ← qe, ← bB] at hr1
    obtain ⟨p, -, top', eq', -⟩ := near_best H best r
    have k := top' a (B * (1 / r)) (mul_pos B0 f0)
    show offsetProfile rows x1 (exp q) < offsetProfile rows x1 (exp r)
    rw [eq, eq']
    exact hr1.trans_le k
  intro s hs s' hs' hss
  have hs : exp (1 / e1) ≤ s := hs
  have s0 : 0 < s := (exp_pos _).trans_le hs
  have k := main (show log s ∈ Ici (1 / e1) from (le_log_iff_exp_le s0).mpr hs) (show log s' ∈ Ici (1 / e1) from (le_log_iff_exp_le (s0.trans hss)).mpr (hs.trans hss.le))
    (log_lt_log s0 hss)
  simpa only [exp_log s0, exp_log (s0.trans hss)] using k

/-! ## The bound on the slope from one cell (Theorem 8) -/

/-- `v / (d + v)` for `v = e^(-1 / e)`. -/
noncomputable def cornerShare (e d : ℝ) : ℝ := exp (-(1 / e)) / (d + exp (-(1 / e)))

/-- The second derivative of `y` in the corner, for `e > 0`. -/
noncomputable def cornerAge2 (e d : ℝ) : ℝ := cornerShare e d * (1 - cornerShare e d) / e ^ 3

lemma cornerAge1_slope {e d : ℝ} (he : 0 < e) (h : 0 < d + exp (-(1 / e))) : HasDerivAt (fun e => cornerAge1 e d) (cornerAge2 e d) e := by
  have k1 := corner_log he h
  have k2 := (corner_time he).div ((hasDerivAt_id e).mul ((corner_time he).const_add d)) (mul_pos he h).ne'
  refine (k1.add k2).congr_deriv ?_
  have := h.ne'
  unfold cornerAge2 cornerShare
  simp only [id_eq, Pi.mul_apply]
  field_simp
  ring

/-- The corner as a chart, for `e > 0`. -/
noncomputable def cornerAges : ChartAges where
  ahead e d := 0 < e ∧ 0 < d + exp (-(1 / e))
  y := cornerAge
  y1 := cornerAge1
  y2 := cornerAge2
  own _ _ := 0
  own1 _ _ := 0
  own2 _ _ := 0
  dy h := cornerAge_slope h.1 h.2
  dy1 h := cornerAge1_slope h.1 h.2
  down _ := hasDerivAt_const _ _
  down1 _ := hasDerivAt_const _ _
  later h hde := ⟨⟨h.1, by linarith [h.2]⟩, mul_lt_mul_of_pos_left (log_lt_log h.2 (by linarith)) h.1⟩
  between {lo hi s d} h1 h2 hs := by
    have h0 : 0 < s := h1.1.trans_le hs.1
    have : exp (-(1 / lo)) ≤ exp (-(1 / s)) := exp_le_exp.mpr (neg_le_neg (one_div_le_one_div_of_le h1.1 hs.1))
    exact ⟨h0, by linarith [h1.2]⟩

/-! ### The ranges of its numbers -/

lemma cornerAge_zero {e : ℝ} (he : 0 < e) : cornerAge e 0 = -1 ∧ cornerAge1 e 0 = 0 ∧ cornerAge2 e 0 = 0 := by
  have v0 := (exp_pos (-(1 / e))).ne'
  refine ⟨?_, ?_, ?_⟩
  · unfold cornerAge; rw [zero_add, log_exp]; field_simp
  · unfold cornerAge1; rw [zero_add, log_exp]; field_simp; ring
  · unfold cornerAge2 cornerShare; rw [zero_add, div_self v0]; simp

/-- **The ranges of the corner's numbers for `e` from 0 to `hi`**, as they are worked out. At `x1`, `y` is `-1`. At a later age `y` is between the lesser of 0 and `hi log d` and
the larger of 0 and its value at `hi`; its slope is between `log d` and its value at `hi`; and its second derivative is between 0 and `v / (hi³ (d + v))`, `v = e^(-1 / hi)`. -/
noncomputable def cornerRange (hi : ℝ) : RowPart → PartRange
  | .failedAt d | .running d | .failedBy d =>
    if d = 0 then ⟨{-1}, {0}, {0}, ∅, ∅, ∅, ∅, ∅, ∅, {0}⟩
    else ⟨Icc (min 0 (hi * log d)) (max 0 (cornerAge hi d)), Icc (log d) (cornerAge1 hi d), Icc 0 (cornerShare hi d / hi ^ 3), ∅, ∅, ∅, ∅, ∅, ∅, {0}⟩
  | .failedBetween _ _ => ⟨∅, ∅, ∅, ∅, ∅, ∅, ∅, ∅, ∅, ∅⟩

section Ranges

variable {e hi d : ℝ} (he : 0 < e) (hle : e ≤ hi)
include he

omit he in
lemma cornerShare_mem (hd : 0 ≤ d) : 0 < cornerShare e d ∧ cornerShare e d ≤ 1 := by
  have v0 := exp_pos (-(1 / e))
  unfold cornerShare
  exact ⟨by positivity, (div_le_one (by linarith)).mpr (by linarith)⟩

include hle

/-- The slope of `y` rises. -/
lemma cornerAge1_mono (hd : 0 ≤ d) : cornerAge1 e d ≤ cornerAge1 hi d := by
  have pos : ∀ x : ℝ, 0 < d + exp (-(1 / x)) := fun x => add_pos_of_nonneg_of_pos hd (exp_pos _)
  have m : MonotoneOn (fun e => cornerAge1 e d) (Icc e hi) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc e hi) (f' := fun x => cornerAge2 x d) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
    · exact (cornerAge1_slope (he.trans_le hx.1) (pos x)).continuousAt.continuousWithinAt
    · rw [interior_Icc] at hx ⊢; exact (cornerAge1_slope (he.trans hx.1) (pos x)).hasDerivWithinAt
    · rw [interior_Icc] at hx
      obtain ⟨s1, s2⟩ := cornerShare_mem (e := x) hd
      have : 0 < x := he.trans hx.1
      exact div_nonneg (mul_nonneg s1.le (sub_nonneg.mpr s2)) (by positivity)
  exact m ⟨le_rfl, hle⟩ ⟨hle, le_rfl⟩ hle

/-- `v / (e³ (d + v))` rises with `e` up to a quarter, where `d` is 3 times the time from the offset to `x1` or more. -/
lemma cornerShare_mono (h4 : hi ≤ 1 / 4) (hd : 3 * exp (-(1 / hi)) ≤ d) : cornerShare e d / e ^ 3 ≤ cornerShare hi d / hi ^ 3 := by
  have h0 : 0 < hi := he.trans_le hle
  have V0 := exp_pos (-(1 / hi))
  have v0 := exp_pos (-(1 / e))
  have d0 : 0 < d := by linarith
  set t := 1 / e - 1 / hi with ht
  have t0 : 0 ≤ t := sub_nonneg.mpr (one_div_le_one_div_of_le he hle)
  -- `v = V z⁻⁴`, `z = e^(t / 4)`
  set z := exp (t / 4) with hz
  have z1 : 1 ≤ z := one_le_exp (by positivity)
  have hv : exp (-(1 / hi)) = exp (-(1 / e)) * z ^ 4 := by
    rw [hz, ← exp_natCast_mul, ← exp_add]; congr 1; rw [ht]; push_cast; ring
  -- `hi / e ≤ z`
  have hr : hi ≤ e * z := by
    have k : 1 + t / 4 ≤ z := by linarith [add_one_le_exp (t / 4)]
    have k2 : hi / e ≤ 1 + t / 4 := by
      have : hi / e = 1 + hi * t := by rw [ht]; field_simp; ring
      rw [this]; nlinarith
    have := (div_le_iff₀ he).mp (k2.trans k)
    linarith
  unfold cornerShare
  rw [div_div, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
  have r3 : hi ^ 3 ≤ (e * z) ^ 3 := by gcongr
  rw [hv] at hd ⊢
  set v := exp (-(1 / e)) with hv'
  -- what is left is `z³ (d + V) ≤ z⁴ (d + v)`
  have z0 : 0 < z := by linarith
  have key : z ^ 3 * (d + v * z ^ 4) ≤ z ^ 4 * (d + v) := by
    have p1 : v * z * (z ^ 2 + z + 1) ≤ d := by
      have q1 : z ^ 2 + z + 1 ≤ 3 * z ^ 2 := by nlinarith
      have q2 : v * z * (z ^ 2 + z + 1) ≤ v * z * (3 * z ^ 2) := by gcongr
      have q3 : z ^ 3 ≤ z ^ 4 := pow_le_pow_right₀ z1 (by norm_num)
      have q4 := mul_le_mul_of_nonneg_left q3 v0.le
      linarith [q2, q4, hd, (by ring : v * z * (3 * z ^ 2) = 3 * (v * z ^ 3))]
    have p2 := mul_le_mul_of_nonneg_right p1 (sub_nonneg.mpr z1)
    have p3 : d + v * z ^ 4 ≤ z * (d + v) := by linarith [p2, (by ring : v * z * (z ^ 2 + z + 1) * (z - 1) = v * z ^ 4 - v * z)]
    have := mul_le_mul_of_nonneg_left p3 (by positivity : 0 ≤ z ^ 3)
    linarith [this, (by ring : z ^ 3 * (z * (d + v)) = z ^ 4 * (d + v))]
  calc v * ((d + v * z ^ 4) * hi ^ 3) ≤ v * ((d + v * z ^ 4) * (e * z) ^ 3) := by gcongr
    _ = v * e ^ 3 * (z ^ 3 * (d + v * z ^ 4)) := by ring
    _ ≤ v * e ^ 3 * (z ^ 4 * (d + v)) := by gcongr
    _ = _ := by ring

/-- **The corner's numbers are in these ranges** for every `e` from 0 to `hi`, at the ages from `x1` on, where `hi` is a quarter at most and each later age is 3 times as far from
`x1` as the offset is at `hi`, or further. -/
theorem corner_in_range (h4 : hi ≤ 1 / 4) {k : RowPart} (ages : ∀ d, k = .failedAt d ∨ k = .running d ∨ k = .failedBy d → d = 0 ∨ 3 * exp (-(1 / hi)) ≤ d) (one : ∀ d d', k ≠ .failedBetween d d') :
    k.InRange cornerAges e (cornerRange hi k) := by
  have three : ∀ d : ℝ, d = 0 ∨ 3 * exp (-(1 / hi)) ≤ d → ∀ R : PartRange,
      R = (if d = 0 then ⟨{-1}, {0}, {0}, ∅, ∅, ∅, ∅, ∅, ∅, {0}⟩
        else ⟨Icc (min 0 (hi * log d)) (max 0 (cornerAge hi d)), Icc (log d) (cornerAge1 hi d), Icc 0 (cornerShare hi d / hi ^ 3), ∅, ∅, ∅, ∅, ∅, ∅, {0}⟩ : PartRange) →
      cornerAge e d ∈ R.Y ∧ cornerAge1 e d ∈ R.Y1 ∧ cornerAge2 e d ∈ R.Y2 ∧ (0:ℝ) ∈ R.O := by
    rintro d hd R rfl
    split_ifs with c
    · rw [c]; exact ⟨(cornerAge_zero he).1, (cornerAge_zero he).2.1, (cornerAge_zero he).2.2, rfl⟩
    have hd := hd.resolve_left c
    have h0 : 0 < hi := he.trans_le hle
    have V0 := exp_pos (-(1 / hi))
    have v0 := exp_pos (-(1 / e))
    have vV : exp (-(1 / e)) ≤ exp (-(1 / hi)) := exp_le_exp.mpr (neg_le_neg (one_div_le_one_div_of_le he hle))
    have d0 : 0 < d := by linarith
    obtain ⟨s1, s2⟩ := cornerShare_mem (e := e) d0.le
    have low : log d ≤ log (d + exp (-(1 / e))) := log_le_log d0 (by linarith)
    refine ⟨⟨?_, ?_⟩, ⟨?_, cornerAge1_mono he hle d0.le⟩, ⟨?_, ?_⟩, rfl⟩
    · have k1 := mul_le_mul_of_nonneg_left low he.le
      refine le_trans ?_ k1
      rcases le_or_gt 0 (log d) with h | h
      · exact min_le_of_left_le (mul_nonneg he.le h)
      · exact min_le_of_right_le (mul_le_mul_of_nonpos_right hle h.le)
    · have k1 : log (d + exp (-(1 / e))) ≤ log (d + exp (-(1 / hi))) := log_le_log (by linarith) (by linarith)
      have k2 := mul_le_mul_of_nonneg_left k1 he.le
      refine k2.trans ?_
      rcases le_or_gt 0 (log (d + exp (-(1 / hi)))) with h | h
      · exact le_max_of_le_right (mul_le_mul_of_nonneg_right hle h)
      · exact le_max_of_le_left (mul_nonpos_of_nonneg_of_nonpos he.le h.le)
    · refine low.trans ?_
      unfold cornerAge1
      have : 0 ≤ exp (-(1 / e)) / (e * (d + exp (-(1 / e)))) := by positivity
      linarith
    · exact div_nonneg (mul_nonneg s1.le (sub_nonneg.mpr s2)) (by positivity)
    · refine le_trans ?_ (cornerShare_mono he hle h4 hd)
      unfold cornerAge2
      have : cornerShare e d * (1 - cornerShare e d) ≤ cornerShare e d := by nlinarith
      gcongr
  cases k with
  | failedAt d => exact three d (ages d (Or.inl rfl)) _ rfl
  | running d => have := three d (ages d (Or.inr (Or.inl rfl))) _ rfl; exact ⟨this.1, this.2.1, this.2.2.1⟩
  | failedBy d => have := three d (ages d (Or.inr (Or.inr rfl))) _ rfl; exact ⟨this.1, this.2.1, this.2.2.1⟩
  | failedBetween d d' => exact absurd rfl (one d d')

end Ranges

/-! ### The theorem with the numbers of the cell -/

section OneCell

variable {rows : List OffsetRow} {x1 : ℝ}

/-- The corner is the sum over the parts of the rows at the ages from `x1` on, where the offset is past every earlier age. -/
theorem corner_is_parts (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) {e a B : ℝ} (he : 0 < e) (hB : 0 < B)
    (past : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t < x1 → t < x1 - exp (-(1 / e))) :
    cornerLogLik rows x1 e a B = partsLogLik cornerAges (allParts rows x1 fun d => 0 ≤ d) (e, a, B) := by
  have v0 := exp_pos (-(1 / e))
  unfold cornerLogLik partsLogLik allParts
  rw [sum_flat]; congr 1
  refine List.map_congr_left fun row hrow => ?_
  have same : ∀ t, row.HasAge t → ((0 ≤ t - x1) ↔ 0 < t - x1 + exp (-(1 / e))) := fun t ht => by
    have ht : row.KnowsAge t := by
      rcases ht with h | h
      · rw [hl row hrow] at h; exact absurd h (WithBot.bot_ne_coe)
      · exact h
    refine ⟨fun h => by linarith, fun h => ?_⟩
    by_contra c
    have := past row hrow t ht (by linarith)
    linarith
  rw [OffsetRow.parts_congr (on' := fun d => 0 < d + exp (-(1 / e))) same]
  have k := (cornerAges.row_parts (a := a) (on := fun d => 0 < d + exp (-(1 / e))) hB (H.legal row hrow) (fun d => ⟨fun h => ⟨he, h⟩, fun h => h.2⟩)
    (known_ahead (C := cornerAges) H (fun d hd => ⟨he, add_pos_of_nonneg_of_pos hd v0⟩) row hrow))
  rw [← k]
  refine value_congr (fun x _ => ?_) fun t => rfl
  simp only [cornerHaz, ChartAges.haz, cornerAges, add_zero]

/-- In the corner the log-likelihood is concave in `(a, B)`. -/
theorem corner_concave (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) {e : ℝ} (he : 0 < e) :
    ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => cornerLogLik rows x1 e p.1 p.2 := by
  have k := near_concave H hl (1 / e)
  refine ⟨k.1, fun p hp r hr s t hs ht hst => ?_⟩
  have hp : 0 < p.2 := hp
  have hr : 0 < r.2 := hr
  have pos : 0 < s * p.2 + t * r.2 := by
    rcases hs.eq_or_lt with h | h
    · have : t = 1 := by linarith
      rw [← h, this]; linarith
    · have := mul_nonneg ht hr.le; have := mul_pos h hp; linarith
  have := k.2 (x := (p.1, p.2 * e)) (mul_pos hp he) (y := (r.1, r.2 * e)) (mul_pos hr he) hs ht hst
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, Prod.snd_add, Prod.fst_add, Prod.smul_fst, Prod.smul_snd] at this ⊢
  rw [show s * (p.2 * e) + t * (r.2 * e) = (s * p.2 + t * r.2) * e by ring, near_is_corner rows he hp, near_is_corner rows he hr, near_is_corner rows he pos] at this
  have k2 : (s + t) * (rows.map (OffsetRow.cornerRest x1 e)).sum = (rows.map (OffsetRow.cornerRest x1 e)).sum := by rw [hst, one_mul]
  linarith

/-- The parts of rows without ranges have one age each, an age of the row from `x1` on. -/
lemma part_ages (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (noRange : ∀ row ∈ rows, ∀ u v, row.seen ≠ .failedBetween u v) {k : RowPart × ℝ} (hk : k ∈ allParts rows x1 fun d => 0 ≤ d) :
    ∃ row ∈ rows, ∃ t, row.KnowsAge t ∧ x1 ≤ t ∧ (k.1 = .failedAt (t - x1) ∨ k.1 = .running (t - x1) ∨ k.1 = .failedBy (t - x1)) := by
  obtain ⟨row, hrow, hk⟩ := List.mem_flatMap.mp hk
  have h1 := H.first row hrow
  have hl := hl row hrow
  have no := noRange row hrow
  refine ⟨row, hrow, ?_⟩
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  simp only [OffsetRow.parts, OffsetRow.entryPart, List.append_nil] at hk
  cases seen with
  | failedAt x =>
    rw [List.mem_singleton.mp hk]
    exact ⟨x, rfl, WithTop.coe_le_coe.mp h1, Or.inl rfl⟩
  | running x =>
    simp only [OffsetRow.seenPart] at hk
    split_ifs at hk with c
    · rw [List.mem_singleton.mp hk]
      exact ⟨x, rfl, sub_nonneg.mp c, Or.inr (Or.inl rfl)⟩
    · exact absurd hk List.not_mem_nil
  | failedBy x =>
    rw [List.mem_singleton.mp hk]
    exact ⟨x, rfl, WithTop.coe_le_coe.mp h1, Or.inr (Or.inr rfl)⟩
  | failedBetween u v => exact absurd rfl (no u v)

/-- **Theorem 10, as it is used.** The rows have no ranges. The bound `A` on the slope comes from one cell of the corner, `e` from 0 to `e1`, with the numbers of Theorem 8
(`OffsetCellBound.lean`): a line through a point `(a0, b0)` at a middle `s0`, no `e` of the cell further than `h` from it; `m`, `k`, `B1` and `B2` worked out from the rows'
numbers in the ranges `cornerRange` over the cell; the slope across the line at the middle `f` at most, and `(f + k h) / m < r`. If `A ≥ 0` is at least the slope along the line
at the middle and `k f / m + h max(|B1|, |B2 + k² / m|)`, and `e1 R - n1 + e1² A < 0`, the likelihood with the best scale and shape at each offset rises all the way from the
offset `x1 - e^(-1 / e1)` to the first failure. -/
theorem rises_in_checked_corner (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
    (noRange : ∀ row ∈ rows, ∀ u v, row.seen ≠ .failedBetween u v) {w : Frame} {J : RowPart × ℝ → HazardRange} {e1 h r g bl bh m k B1 B2 f A : ℝ} (he1 : 0 < e1) (h4 : e1 ≤ 1 / 4)
    (far : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t ≠ x1 → 3 * exp (-(1 / e1)) ≤ |t - x1|) (hs0 : 0 < w.s0) (hs1 : w.s0 ≤ e1) (hh : ∀ e, 0 < e → e ≤ e1 → |e - w.s0| ≤ h)
    (hr : 0 ≤ r) (hg : 0 ≤ g) (hS : w.b1 ^ 2 + w.b2 ^ 2 ≤ g ^ 2) (h1 : bl ≤ w.b0 - (|w.tb| * h + r * g)) (h2 : w.b0 + (|w.tb| * h + r * g) ≤ bh)
    (ends : ∀ k ∈ allParts rows x1 fun d => 0 ≤ d, k.1.Ends cornerAges w h r bl bh (cornerRange e1 k.1) (J k))
    (hw : WorkedOut w (allParts rows x1 fun d => 0 ≤ d) (fun k => cornerRange e1 k.1) J bl bh m k B1 B2)
    (start : partsFirst cornerAges (allParts rows x1 fun d => 0 ≤ d) (w.s0, w.a0, w.b0) w.out1 ^ 2 + partsFirst cornerAges (allParts rows x1 fun d => 0 ≤ d) (w.s0, w.a0, w.b0) w.out2 ^ 2 ≤ f ^ 2)
    (hm : 0 < m) (hk : 0 ≤ k) (hf : 0 ≤ f) (need : (f + k * h) / m < r) (hA : 0 ≤ A)
    (slope : partsFirst cornerAges (allParts rows x1 fun d => 0 ≤ d) (w.s0, w.a0, w.b0) w.line + (k * f / m + h * max |B1| |B2 + k ^ 2 / m|) ≤ A)
    (enough : e1 * (rows.map OffsetRow.failed).sum - (rows.map (OffsetRow.exactFirst x1)).sum + e1 ^ 2 * A < 0) :
    StrictMonoOn (offsetProfile rows x1) (Ici (exp (1 / e1))) := by
  have V0 := exp_pos (-(1 / e1))
  have past : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t < x1 → t < x1 - exp (-(1 / e1)) := fun row hrow t ht c => by
    have := far row hrow t ht c.ne
    rw [abs_of_neg (sub_neg.mpr c)] at this; linarith
  have pastAt : ∀ e, 0 < e → e ≤ e1 → ∀ row ∈ rows, ∀ t, row.KnowsAge t → t < x1 → t < x1 - exp (-(1 / e)) := fun e he hle row hrow t ht c => by
    have := past row hrow t ht c
    have : exp (-(1 / e)) ≤ exp (-(1 / e1)) := exp_le_exp.mpr (neg_le_neg (one_div_le_one_div_of_le he hle))
    linarith
  refine rises_in_corner H hl best he1 past hA (fun e he hle a B hbest => ?_) enough
  set parts := allParts rows x1 fun d => 0 ≤ d with hparts
  set L : ℝ → ℝ → ℝ → ℝ := fun s a b => partsLogLik cornerAges parts (s, a, b) with hL
  have ahead : ∀ s, 0 < s → ∀ q ∈ parts, q.1.Ahead cornerAges s := fun s hs =>
    allParts_ahead (C := cornerAges) H (fun d hd => ⟨hs, add_pos_of_nonneg_of_pos hd (exp_pos _)⟩) fun d hd => ⟨hs, add_pos_of_nonneg_of_pos hd (exp_pos _)⟩
  have ranges : ∀ s, 0 < s → s ≤ e1 → ∀ q ∈ parts, q.1.InRange cornerAges s (cornerRange e1 q.1) := fun s hs hle q hq => by
    obtain ⟨row, hrow, t, ht, h1, hq⟩ := part_ages H hl noRange hq
    refine corner_in_range hs hle h4 (fun d hd => ?_) fun d d' c => ?_
    · have e : d = t - x1 := by
        rcases hq with h | h | h <;> rw [h] at hd <;> simpa [eq_comm] using hd
      rcases h1.eq_or_lt with c | c
      · left; rw [e, ← c, sub_self]
      · right
        have := far row hrow t ht c.ne'
        rwa [abs_of_pos (sub_pos.mpr c), ← e] at this
    · rcases hq with h | h | h <;> rw [h] at c <;> cases c
  -- the cell, from an `u > 0` that is before both `e` and the middle
  set u := min e w.s0 with hu
  have u0 : 0 < u := lt_min he hs0
  have me : e ∈ Icc u e1 := ⟨min_le_left _ _, hle⟩
  have ms : w.s0 ∈ Icc u e1 := ⟨min_le_right _ _, hs1⟩
  have hhu : ∀ s ∈ Icc u e1, |s - w.s0| ≤ h := fun s hs => hh s (u0.trans_le hs.1) hs.2
  have inside := all_inside hr ms hhu hg hS h1 h2 (fun s hs => ahead s (u0.trans_le hs.1)) (fun s hs => ranges s (u0.trans_le hs.1) hs.2) ends
  have off : ∀ q ∈ w.region u e1 r, q.1 ∈ Icc u e1 := by rintro q ⟨s, hs, x, y, hxy, rfl⟩; exact hs
  have hd : (partsPartials cornerAges parts).Of L (w.region u e1 r) := parts_partials _ (fun q hq => hw.up.trans_le (inside q hq).1.1) fun q hq => ahead _ (u0.trans_le (off q hq).1)
  obtain ⟨s1, s2, s3⟩ := slopes_are cornerAges parts w w.s0 w.a0 w.b0
  have c : Checked w (partsPartials cornerAges parts) u e1 h r m k B1 B2 f 0 :=
    ⟨ms, hhu, cell_bounds inside hw, by rw [s1, s2]; exact start, hm, hk, hf, le_rfl, by rwa [add_zero]⟩
  have same : ∀ s, 0 < s → s ≤ e1 → ∀ a b, 0 < b → cornerLogLik rows x1 s a b = L s a b := fun s hs hle a b hb => corner_is_parts H hl hs hb (pastAt s hs hle)
  have tops : ∀ s ∈ Icc u e1, OneTop L (fun s => sSup {y | ∃ a b, 0 < b ∧ y = L s a b}) s := fun s hs => by
    have hs0 := u0.trans_le hs.1
    refine OneTop.of_concave ((corner_concave H hl hs0).congr fun p hp => same s hs0 hs.2 p.1 p.2 hp) fun a b hb top => ?_
    exact IsGreatest.csSup_eq ⟨⟨a, b, hb, rfl⟩, by rintro y ⟨a', b', hb', rfl⟩; exact top a' b' hb'⟩
  obtain ⟨p, -, hp, -, -, near⟩ := cell_slope c hd tops
  obtain ⟨x, y, -, isBest, -⟩ := cell_best c hd tops e me
  obtain ⟨ea, eB⟩ := isBest.same hbest.1 fun a' b' hb' => by rw [← same e he hle _ _ hb', ← same e he hle _ _ hbest.1]; exact hbest.2 a' b' hb'
  rw [← ea, ← eB] at isBest
  have val := hp e me a B isBest
  -- the slope of the profile is that of the corner
  have eq : cornerSlope rows x1 e a B = (partsPartials cornerAges parts).s e a B := by
    have d1 := corner_slope H hl (a := a) he hbest.1 fun row hrow t ht => by
      have v0 := exp_pos (-(1 / e))
      rcases lt_or_ge t x1 with c | c
      · exact (by linarith [pastAt e he hle row hrow t ht c] : t - x1 + exp (-(1 / e)) < 0).ne
      · exact (by linarith : 0 < t - x1 + exp (-(1 / e))).ne'
    obtain ⟨D, hD, d2⟩ := parts_first (C := cornerAges) (parts := parts) (q := (e, a, B)) hbest.1 (ahead e he)
    have line : HasDerivAt (fun s : ℝ => (s, a, B)) ((1, 0, 0) : ℝ × ℝ × ℝ) e := (hasDerivAt_id e).prodMk ((hasDerivAt_const e a).prodMk (hasDerivAt_const e B))
    have d3 := d2.comp_hasDerivAt e line
    rw [hD] at d3
    have d1' := d1.hasDerivWithinAt (s := Iic e)
    have d3' := d3.hasDerivWithinAt (s := Iic e)
    have ev : (fun s => cornerLogLik rows x1 s a B) =ᶠ[𝓝[≤] e] (partsLogLik cornerAges parts ∘ fun s => (s, a, B)) := by
      filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Ioi_mem_nhds he)] with s hs hs' using same s hs' (le_trans hs hle) a B hbest.1
    exact (uniqueDiffWithinAt_Iic e).eq_deriv _ d1' (d3'.congr_of_eventuallyEq ev (same e he hle a B hbest.1))
  rw [eq, ← val]
  have := (abs_le.mp (near e me)).2
  rw [s3] at this
  linarith

end OneCell

end Surpyval

#print axioms Surpyval.near_is_corner
#print axioms Surpyval.corner_is_offset
#print axioms Surpyval.corner_slope
#print axioms Surpyval.rises_in_corner
#print axioms Surpyval.rises_in_checked_corner
