import SurpyvalProofs.TruncatedGompertz

/-!
# The Gompertz with exact failures and units still running, in windows without an end

**Theorem 16 (d)** of `docs/proofs/truncated.rst`: `gompertz_open_windows`. The rows are those of `GompertzRows.lean`, whose results it uses.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedGompKnown

open TruncatedDefinitions TruncatedMembers TruncatedGomp TruncatedGompRows TruncatedGompLimits TruncatedGompertz TruncatedLimitsCeiling TruncatedLimitsRight TruncatedLimitsWhole TruncatedTouch TruncatedEnough

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

omit [Fintype ι] in
/-- Every row is an exact failure or a unit still running, and no window has an upper limit. -/
def OpenKnown (D : ι → LineRow) : Prop := ∀ i, (D i).r = ⊤ ∧ ((∃ y, (D i).seen = .at y) ∨ (D i).stops = ⊤)

/-- The slope of the log-likelihood is 0, in the shape and in the rate. -/
def GompFlat (D : ι → LineRow) (shape rate : ℝ) : Prop := HasDerivAt (fun a => gompLine D a rate) 0 shape ∧ HasDerivAt (fun h => gompLine D shape h) 0 rate

/-- The row as `Definitions.lean` writes it. -/
noncomputable def toRow (row : LineRow) : Row where
  seen := match row.seen with
    | .at y => .failedAt y
    | .within p _ => .running p.toReal
  l := row.l.toReal
  r := ⊤
  n := row.n

lemma toRow_facts {row : LineRow} (hL : row.Legal) (hS : row.Says) (hl : 0 ≤ row.l) (h : row.r = ⊤ ∧ ((∃ y, row.seen = .at y) ∨ row.stops = ⊤)) :
    (toRow row).Legal ∧ (toRow row).Followed ∧ (toRow row).Says ∧ row.l = (toRow row).l ∧ row.starts = (toRow row).last ∧ row.l < row.starts ∧ (∀ shape rate, 0 < rate → gompAdd shape rate row = gompRow shape rate (toRow row)) ∧
      ((∃ x, (toRow row).seen = .failedAt x) ↔ ∃ y, row.seen = .at y) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨rfl, h⟩ : r = ⊤ ∧ _ := h
  have hl : 0 ≤ l := hl
  have hlt : l < ⊤ := by
    cases seen with
    | «at» y => exact hL.2.1.trans (EReal.coe_lt_top y)
    | within p q => exact (hL.2.1.trans_lt hL.2.2.1).trans_le le_top
  lift l to ℝ using ⟨hlt.ne, ((EReal.bot_lt_zero).trans_le hl).ne'⟩
  have l0 := EReal.coe_nonneg.mp hl
  cases seen with
  | «at» y =>
    have hy := EReal.coe_lt_coe_iff.mp hL.2.1
    refine ⟨⟨hL.1, l0, hy, le_top⟩, ⟨rfl, y, .inl rfl⟩, trivial, rfl, rfl, hL.2.1, fun a b hb => ?_, ⟨fun _ => ⟨y, rfl⟩, fun _ => ⟨y, rfl⟩⟩⟩
    simp only [gompAdd, gompSeen, gompRow, toRow, gompUpTo_top, gompUpTo_coe, EReal.toReal_coe, sub_sub_cancel]
  | within p q =>
    obtain rfl : q = ⊤ := by
      rcases h with ⟨y, e⟩ | h
      · simp at e
      · exact h
    have hlp : (l : EReal) < p := by
      rcases hS with h | h
      · exact h
      · exact absurd h (lt_irrefl _)
    lift p to ℝ using ⟨hL.2.2.1.ne, ((EReal.bot_lt_coe l).trans hlp).ne'⟩
    have hy := EReal.coe_lt_coe_iff.mp hlp
    refine ⟨⟨hL.1, l0, hy.le, WithTop.coe_lt_top _⟩, ⟨rfl, p, .inr rfl⟩, hy, rfl, rfl, hlp, fun a b hb => ?_, ⟨fun ⟨x, e⟩ => ?_, fun ⟨x, e⟩ => ?_⟩⟩
    · simp only [gompAdd, gompSeen, gompRow, toRow, gompUpTo_top, gompUpTo_coe, EReal.toReal_coe, sub_sub_cancel]
    · simp [toRow] at e
    · simp at e

noncomputable def toRows (D : ι → LineRow) : List Row := Finset.univ.toList.map fun i => toRow (D i)

lemma mem_toRows {row : Row} : row ∈ toRows D ↔ ∃ i, toRow (D i) = row := by simp [toRows]

/-- What the slopes are 0 at. -/
lemma flat_equations {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) {shape rate : ℝ} (hr : 0 < rate)
    (h1 : HasDerivAt (fun a => gompLik rows a rate) 0 shape) (h2 : HasDerivAt (fun r => gompLik rows shape r) 0 rate) : IsGompBest rows shape rate := by
  obtain ⟨al, M, hw, -⟩ := ages_tight h hf hd
  obtain ⟨b1, b2⟩ := age_between hw
  have hb := bounded_all (X := fun x : ℝ => x) aemeasurable_id' b1 b2 shape
  have p := tiltInt_pos hb (measure_ne_zero (age_not_const h hf hd))
  have hW := failedWeight_pos h hf hd
  have d1 : HasDerivAt (fun a => gompLik rows a rate) (failedWeight rows * meanAge rows - rate * tiltInt (ageMeasure rows) (fun x => x) 1 shape) shape := by
    have e : (fun a => gompLik rows a rate) = fun a => failedWeight rows * log rate + failedWeight rows * (a * meanAge rows) - rate * tiltInt (ageMeasure rows) (fun x => x) 0 a := funext fun a => gompLik_eq h hf hd a hr
    rw [e]
    exact ((((hasDerivAt_id shape).mul_const (meanAge rows)).const_mul (failedWeight rows)).const_add (failedWeight rows * log rate) |>.sub ((hasDeriv_tiltInt hb 0).const_mul rate)).congr_deriv (by ring)
  have d2 : HasDerivAt (fun r => gompLik rows shape r) (failedWeight rows * rate⁻¹ - tiltInt (ageMeasure rows) (fun x => x) 0 shape) rate := by
    have : HasDerivAt (fun r => failedWeight rows * log r + failedWeight rows * (shape * meanAge rows) - r * tiltInt (ageMeasure rows) (fun x => x) 0 shape) (failedWeight rows * rate⁻¹ - 1 * tiltInt (ageMeasure rows) (fun x => x) 0 shape) rate :=
      (((hasDerivAt_log hr.ne').const_mul (failedWeight rows)).add_const _).sub ((hasDerivAt_id rate).mul_const _)
    rw [one_mul] at this
    refine this.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds hr] with r hr'
    exact gompLik_eq h hf hd shape hr'
  have e1 := d1.unique h1
  have e2 := d2.unique h2
  have e3 : rate = failedWeight rows / tiltInt (ageMeasure rows) (fun x => x) 0 shape := by
    rw [eq_div_iff p.ne']; have := hr.ne'; field_simp at e2; linarith
  refine (gompertz_best_iff h hf hd shape rate).mpr ⟨?_, e3⟩
  unfold tiltMean
  rw [div_eq_iff p.ne']
  have : rate * tiltInt (ageMeasure rows) (fun x => x) 0 shape = failedWeight rows := by rw [e3]; field_simp
  have k : rate * (meanAge rows * tiltInt (ageMeasure rows) (fun x => x) 0 shape) = rate * tiltInt (ageMeasure rows) (fun x => x) 1 shape := by
    rw [show rate * (meanAge rows * tiltInt (ageMeasure rows) (fun x => x) 0 shape) = (rate * tiltInt (ageMeasure rows) (fun x => x) 0 shape) * meanAge rows by ring, this]; linarith
  exact (mul_left_cancel₀ hr.ne' k).symm

/-- **Theorem 16 (d)** of truncated.rst: with exact failures and units still running only, and no window with an upper limit, the Gompertz's log-likelihood has at most one point with a slope of 0, and there is a highest point exactly if some unit failed and no
single time explains every row. -/
theorem gompertz_open_windows (hD : Data D) (hA : Aged D) (hO : OpenKnown D) :
    (∀ θ θ' : Gomp, GompFlat D θ.1.1 θ.1.2 → GompFlat D θ'.1.1 θ'.1.2 → θ = θ') ∧ (GompHasBest D ↔ SomeKnown D ∧ ¬ ∃ t : ℝ, Explains D t) := by
  have facts := fun i => toRow_facts (hD.legal i) (hD.speaks i) (hA i) (hO i)
  have h : ∀ row ∈ toRows D, row.Legal := fun row hr => by obtain ⟨i, rfl⟩ := mem_toRows.mp hr; exact (facts i).1
  have hf : ∀ row ∈ toRows D, row.Followed := fun row hr => by obtain ⟨i, rfl⟩ := mem_toRows.mp hr; exact (facts i).2.1
  have lik : ∀ shape rate, 0 < rate → gompLine D shape rate = gompLik (toRows D) shape rate := fun a b hb => by
    unfold gompLine gompLik toRows
    rw [List.map_map, ← Finset.sum_map_toList]
    congr 1
    refine List.map_congr_left fun i _ => ?_
    exact (facts i).2.2.2.2.2.2.1 a b hb
  have inside : ∀ i, insideStart (D i) = (toRow (D i)).last := fun i => by
    obtain ⟨-, -, -, -, e, l, -⟩ := facts i
    rw [insideStart, if_pos l, e]
  by_cases hk : SomeKnown D
  · have hd : ∃ row ∈ toRows D, ∃ x, row.seen = .failedAt x := by
      obtain ⟨i, hi⟩ := hk
      exact ⟨_, mem_toRows.mpr ⟨i, rfl⟩, (facts i).2.2.2.2.2.2.2.mpr hi⟩
    have flat : ∀ θ : Gomp, GompFlat D θ.1.1 θ.1.2 → IsGompBest (toRows D) θ.1.1 θ.1.2 := fun θ hθ => by
      refine flat_equations h hf hd θ.2 (hθ.1.congr_of_eventuallyEq (.of_forall fun a => (lik a _ θ.2).symm)) (hθ.2.congr_of_eventuallyEq ?_)
      filter_upwards [lt_mem_nhds θ.2] with r hr
      exact (lik _ r hr).symm
    refine ⟨fun θ θ' h1 h2 => ?_, ?_⟩
    · obtain ⟨e1, e2⟩ := gompertz_one_best h hf hd (flat θ h1) (flat θ' h2)
      exact Subtype.ext (Prod.ext e1 e2)
    · have conv : GompHasBest D ↔ ∃ shape rate, IsGompBest (toRows D) shape rate := by
        constructor
        · rintro ⟨θ, hb⟩
          exact ⟨_, _, θ.2, fun a b hb' => by rw [← lik _ _ hb', ← lik _ _ θ.2]; exact hb ⟨(a, b), hb'⟩⟩
        · rintro ⟨a, b, hb, h⟩
          exact ⟨⟨(a, b), hb⟩, fun θ' => by rw [lik _ _ θ'.2, lik _ _ hb]; exact h _ _ θ'.2⟩
      rw [conv, gompertz_best_exists_iff h hf hd]
      refine ⟨?_, ?_⟩
      · rintro ⟨row, hr, hx, row', hr', -, hlt⟩
        obtain ⟨i, rfl⟩ := mem_toRows.mp hr
        obtain ⟨j, rfl⟩ := mem_toRows.mp hr'
        refine ⟨hk, fun ⟨t, h1, h2⟩ => ?_⟩
        obtain ⟨y, hy⟩ := (facts i).2.2.2.2.2.2.2.mp hx
        have a : ((toRow (D j)).last : EReal) ≤ t := (inside j).symm.le.trans ((le_iSup (fun i => insideStart (D i)) j).trans h1)
        have b : (t : EReal) ≤ (toRow (D i)).last := by
          refine h2.trans ((iInf_le (fun i => insideEnd (D i)) i).trans (le_of_eq ?_))
          have e := (facts i).2.2.2.2.1
          have s : (D i).stops = (D i).starts := by simp [LineRow.stops, LineRow.starts, hy]
          rw [insideEnd, s, if_pos (by rw [(hO i).1, e]; exact EReal.coe_lt_top _), e]
        exact absurd hlt (not_lt.mpr (EReal.coe_le_coe_iff.mp (a.trans b)))
      · rintro ⟨-, hN⟩
        classical
        have := hD.nonempty
        obtain ⟨j, hj⟩ := exists_eq_ciSup_of_finite (f := fun i => insideStart (D i))
        have hs : lastStart D = ((toRow (D j)).last : ℝ) := hj.symm.trans (inside j)
        have hn : ¬ (((toRow (D j)).last : ℝ) : EReal) ≤ firstEnd D := fun hc => hN ⟨_, hs.le, hc⟩
        obtain ⟨i, hi⟩ := exists_eq_ciInf_of_finite (f := fun i => insideEnd (D i))
        have he : firstEnd D = insideEnd (D i) := hi.symm
        have hlt : (D i).stops < (D i).r := by
          by_contra hc
          exact hn (by rw [he, insideEnd, if_neg hc]; exact le_top)
        have hy : ∃ y, (D i).seen = .at y := (hO i).2.resolve_right fun e => by rw [e, (hO i).1] at hlt; exact lt_irrefl _ hlt
        obtain ⟨y, hy'⟩ := id hy
        have s : (D i).stops = (D i).starts := by simp [LineRow.stops, LineRow.starts, hy']
        refine ⟨_, mem_toRows.mpr ⟨i, rfl⟩, (facts i).2.2.2.2.2.2.2.mpr hy, _, mem_toRows.mpr ⟨j, rfl⟩, (facts j).2.2.1, ?_⟩
        rw [he, insideEnd, if_pos hlt, s, (facts i).2.2.2.2.1] at hn
        exact EReal.coe_lt_coe_iff.mp (not_le.mp hn)
  · -- with no failure the log-likelihood falls in the rate
    have run : ∀ i shape rate, 0 < rate → gompAdd shape rate (D i) = rate * gompAdd shape 1 (D i) := fun i a b hb => by
      obtain ⟨hL, -, -, el, es, hlt, -, -⟩ := facts i
      have hq : (D i).stops = ⊤ := (hO i).2.resolve_left fun h => hk ⟨i, h⟩
      have add : ∀ b, 0 < b → gompAdd a b (D i) = (D i).n * -(b * grow a (toRow (D i)).l (toRow (D i)).last) := fun b hb => by
        rw [gompAdd_eq hb (hD.legal i) el]
        cases e : (D i).seen with
        | «at» y => exact absurd ⟨i, y, e⟩ hk
        | within p q =>
          have ep : p = ((toRow (D i)).last : ℝ) := by rw [LineRow.starts, e] at es; exact es
          have eq : q = ⊤ := by rw [LineRow.stops, e] at hq; exact hq
          simp only [ep, eq, (hO i).1, live_top, live_coe, sub_zero, log_one, log_exp]
      rw [add b hb, add 1 one_pos]; ring
    have lin : ∀ shape rate, 0 < rate → gompLine D shape rate = rate * gompLine D shape 1 := fun a b hb => by
      unfold gompLine; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => run i a b hb
    have neg : ∀ shape, gompLine D shape 1 < 0 := fun a => by rw [← gomp_member_lik hD.legal hA a one_pos]; exact member_neg hD hk _
    refine ⟨fun θ θ' h1 _ => ?_, iff_of_false ?_ fun h => hk h.1⟩
    · have d : HasDerivAt (fun h => gompLine D θ.1.1 h) (1 * gompLine D θ.1.1 1) θ.1.2 := by
        refine ((hasDerivAt_id θ.1.2).mul_const (gompLine D θ.1.1 1)).congr_of_eventuallyEq ?_
        filter_upwards [lt_mem_nhds θ.2] with r hr
        exact lin _ r hr
      have := d.unique h1.2
      have := neg θ.1.1; linarith
    · rintro ⟨θ, hb⟩
      have h1 := hb ⟨(θ.1.1, θ.1.2 / 2), half_pos θ.2⟩
      simp only at h1
      rw [lin _ _ θ.2, lin _ _ (half_pos θ.2)] at h1
      have := mul_neg_of_pos_of_neg θ.2 (neg θ.1.1); linarith

end Surpyval.TruncatedGompKnown

#print axioms Surpyval.TruncatedGompKnown.gompertz_open_windows
