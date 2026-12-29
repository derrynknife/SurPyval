import SurpyvalProofs.OffsetsMixturesCell
import SurpyvalProofs.OffsetsMixturesCover

/-!
# Every peak of the likelihood

Theorem 11 of `docs/proofs/offsets_mixtures.rst` for the likelihood itself, and the text after Theorem 9.

- `passed_cell`: Theorem 8 on a cell with running units that the offset passes: they are left out of the sums, their slopes are added to the errors.
- `best_slope_off`: at every offset but the age of a running unit the best log-likelihood has the slope that the page says, for any law; it is
  continuous everywhere. So where that slope has one sign off the passing the best value rises, or falls, all over (`rises_past`, `falls_past`).
- `cover` joins the far chart, `s` from 0 to 1, to the near one and the corner, `q = τ - 1` from 0 on; `every_peak_of_the_likelihood`.
-/

open Set Filter Topology Real
open scoped InnerProductSpace

namespace Surpyval.OffsetsMixturesPeaks

open FirstPageRows OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesProfile OffsetsMixturesCover OffsetsMixturesLogNormal

/-! ## A stretch on which the offset passes running units -/

/-- A continuous function with a slope above 0 at every place of a stretch but finitely many rises all over it. -/
lemma rises_but_at {P p : ℝ → ℝ} (E : Finset ℝ) {a b : ℝ} (hc : ContinuousOn P (Icc a b)) (hd : ∀ s ∈ Ioo a b, s ∉ E → HasDerivAt P (p s) s ∧ 0 < p s) :
    StrictMonoOn P (Icc a b) := by
  classical
  induction E using Finset.induction_on generalizing a b with
  | empty =>
    refine strictMonoOn_of_deriv_pos (convex_Icc a b) hc fun s hs => ?_
    rw [interior_Icc] at hs
    obtain ⟨h1, h2⟩ := hd s hs (by simp)
    rw [h1.deriv]; exact h2
  | insert c E hcE ih =>
    by_cases hin : c ∈ Ioo a b
    · have h1 := ih (a := a) (b := c) (hc.mono (Icc_subset_Icc_right hin.2.le)) fun s hs hE => hd s ⟨hs.1, hs.2.trans hin.2⟩ (by simp [hs.2.ne, hE])
      have h2 := ih (a := c) (b := b) (hc.mono (Icc_subset_Icc_left hin.1.le)) fun s hs hE => hd s ⟨hin.1.trans hs.1, hs.2⟩ (by simp [hs.1.ne', hE])
      intro s hs t ht hst
      rcases le_or_gt t c with h | h
      · exact h1 ⟨hs.1, hst.le.trans h⟩ ⟨ht.1, h⟩ hst
      · rcases le_or_gt c s with h' | h'
        · exact h2 ⟨h', hs.2⟩ ⟨h.le, ht.2⟩ hst
        · exact (h1 ⟨hs.1, h'.le⟩ (right_mem_Icc.mpr hin.1.le) h').trans (h2 (left_mem_Icc.mpr hin.2.le) ⟨h.le, ht.2⟩ h)
    · exact ih hc fun s hs hE => hd s hs (by
        rw [Finset.mem_insert, not_or]; exact ⟨fun h => hin (h ▸ hs), hE⟩)

variable {L : FirstPageLaw.Law} {rows : List OffRow} {x₁ : ℝ}

/-- The offset is at no age at which a unit was last seen running, or an interval starts. -/
def Off (rows : List OffRow) (γ : ℝ) : Prop := ∀ r ∈ rows, match r.seen with
  | .running x => x ≠ γ
  | .failedBetween u _ => u ≠ γ
  | _ => True

lemma byAge_slope_off {w : ℝ} (hw : w ≠ 0) (p : ℝ × ℝ) : HasDerivAt (fun w => byAge L w p) (atAge L w p) w := by
  rcases lt_or_gt_of_ne hw with h | h
  · rw [show atAge L w p = 0 from ite_eq_left h.le]
    refine (hasDerivAt_const w (0 : ℝ)).congr_of_eventuallyEq ?_
    filter_upwards [Iio_mem_nhds h] with v hv using ite_eq_left (le_of_lt hv)
  · have e : atAge L w p = L.φ (p.2 * log w - p.1) * (p.2 * w⁻¹) := by rw [atAge, ite_eq_right (not_le.mpr h)]; ring
    rw [e]
    refine ((L.hasDeriv_F _).comp w (((hasDerivAt_log h.ne').const_mul p.2).sub_const p.1)).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds h] with v hv using byAge_of_pos L hv p

lemma atAge_continuous_off {w : ℝ} (hw : w ≠ 0) (p : ℝ × ℝ) : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => atAge L q.1 q.2) (w, p) := by
  rcases lt_or_gt_of_ne hw with h | h
  · refine (continuousAt_const (y := (0 : ℝ))).congr ?_
    filter_upwards [(continuous_fst.tendsto (w, p)).eventually (gt_mem_nhds h)] with q hq
    exact (ite_eq_left (le_of_lt hq)).symm
  · have c : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => L.φ (q.2.2 * log q.1 - q.2.1) * q.2.2 / q.1) (w, p) := by
      have hl : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => log q.1) (w, p) := continuousAt_fst.log h.ne'
      have h1 : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => q.2.2) (w, p) := by fun_prop
      have h2 : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => q.2.1) (w, p) := by fun_prop
      exact ((L.continuous_φ.continuousAt.comp ((h1.mul hl).sub h2)).mul h1).div continuousAt_fst h.ne'
    refine c.congr ?_
    filter_upwards [(continuous_fst.tendsto (w, p)).eventually (lt_mem_nhds h)] with q hq
    exact (ite_eq_right (not_le.mpr hq)).symm

lemma row_slope_off {r : OffRow} (hr : r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) (ho : Off [r] γ) {p : ℝ × ℝ} (hp : p ∈ half) :
    HasDerivAt (fun γ => rowVal L r γ p) (rowSlope L r γ p) γ := by
  have ho := ho r (by simp)
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, hr⟩ := hr
  have back {x : ℝ} (hx : x - γ ≠ 0) : HasDerivAt (fun γ => byAge L (x - γ) p) (-atAge L (x - γ) p) γ :=
    ((byAge_slope_off hx p).comp γ ((hasDerivAt_id γ).const_sub x)).congr_deriv (by ring)
  refine HasDerivAt.const_mul n ?_
  cases seen with
  | failedAt x =>
    have hx : x₁ ≤ x := hr
    have h0 : x - γ ≠ 0 := by linarith
    have h1 : HasDerivAt (fun γ => log (x - γ)) (-(1 / (x - γ))) γ :=
      (((hasDerivAt_id γ).const_sub x).log h0).congr_deriv (by simp only [id]; ring)
    refine ((((L.slope _).comp γ ((h1.const_mul p.2).sub_const p.1)).const_add (log p.2)).sub h1).congr_deriv ?_
    ring
  | running x =>
    have ho : x ≠ γ := ho
    exact (((back (sub_ne_zero.mpr ho)).const_sub 1).log (sub_pos.mpr (byAge_lt_one L _ _)).ne').congr_deriv (by simp)
  | failedBy x =>
    have hx : x₁ < x := hr
    exact (back (by linarith)).log (byAge_pos L (by linarith) _).ne'
  | failedBetween u v =>
    have ho : u ≠ γ := ho
    have hv : v - γ ≠ 0 := by linarith [hr.2]
    exact (((back hv).sub (back (sub_ne_zero.mpr ho))).log (sub_pos.mpr (byAge_lt L (by linarith [hr.1, hr.2]) (by linarith [hr.1, hr.2]) hp)).ne').congr_deriv
      (by simp only [Pi.sub_apply]; ring)

lemma row_slope_continuous_off (hh : Continuous L.h') {r : OffRow} (hr : r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) (ho : Off [r] γ) {p : ℝ × ℝ} (hp : p ∈ half) :
    ContinuousAt (fun q : ℝ × (ℝ × ℝ) => rowSlope L r q.1 q.2) (γ, p) := by
  have ho := ho r (by simp)
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, hr⟩ := hr
  have open_region : region x₁ ∈ 𝓝 ((γ, p) : ℝ × (ℝ × ℝ)) := (isOpen_Iio.prod isOpen_half).mem_nhds ⟨hγ, hp⟩
  have cF (x : ℝ) : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => byAge L (x - q.1) q.2) (γ, p) := (age_continuous L x (x₁ := x₁)).continuousAt open_region
  have cf {x : ℝ} (hx : x - γ ≠ 0) : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => atAge L (x - q.1) q.2) (γ, p) :=
    ContinuousAt.comp (g := fun q : ℝ × (ℝ × ℝ) => atAge L q.1 q.2) (f := fun q : ℝ × (ℝ × ℝ) => (x - q.1, q.2)) (atAge_continuous_off hx p) (by fun_prop)
  refine continuousAt_const.mul ?_
  cases seen with
  | failedAt x =>
    have hx : x₁ ≤ x := hr
    have h0 : x - γ ≠ 0 := by linarith
    have cp := (place_continuous (x₁ := x₁) hx).continuousAt open_region
    have cw : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => x - q.1) (γ, p) := by fun_prop
    exact (continuousAt_const.div cw h0).sub (((hh.continuousAt.comp cp).mul (by fun_prop)).div cw h0)
  | running x =>
    have ho : x ≠ γ := ho
    exact (cf (sub_ne_zero.mpr ho)).div (continuousAt_const.sub (cF x)) (sub_pos.mpr (byAge_lt_one L _ _)).ne'
  | failedBy x =>
    have hx : x₁ < x := hr
    exact (cf (by linarith)).neg.div (cF x) (byAge_pos L (by linarith) _).ne'
  | failedBetween u v =>
    have ho : u ≠ γ := ho
    have hv : v - γ ≠ 0 := by linarith [hr.2]
    exact ((cf (sub_ne_zero.mpr ho)).sub (cf hv)).div ((cF v).sub (cF u)) (sub_pos.mpr (byAge_lt L (by linarith [hr.1, hr.2]) (by linarith [hr.1, hr.2]) hp)).ne'

lemma Off.tail {r : OffRow} {rs : List OffRow} {γ : ℝ} (h : Off (r :: rs) γ) : Off [r] γ ∧ Off rs γ :=
  ⟨fun r' h' => h r' (by simp at h'; simp [h']), fun r' h' => h r' (by simp [h'])⟩

lemma total_slope_off (hh : Continuous L.h') (hr : ∀ r ∈ rows, r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) (ho : Off rows γ) {p : ℝ × ℝ} (hp : p ∈ half) :
    HasDerivAt (fun γ => OffsetsMixturesOffsetRows.total L rows γ p) (totalSlope L rows γ p) γ ∧
      ContinuousAt (fun q : ℝ × (ℝ × ℝ) => totalSlope L rows q.1 q.2) (γ, p) := by
  unfold OffsetsMixturesOffsetRows.total totalSlope
  induction rows with
  | nil => simp only [List.map_nil, List.sum_nil]; exact ⟨hasDerivAt_const γ (0 : ℝ), continuousAt_const⟩
  | cons r rs ih =>
    obtain ⟨o1, o2⟩ := ho.tail
    obtain ⟨i1, i2⟩ := ih (fun r h => hr r (by simp [h])) o2
    simp only [List.map_cons, List.sum_cons]
    exact ⟨(row_slope_off (hr r (by simp)) hγ o1 hp).add i1, (row_slope_continuous_off hh (hr r (by simp)) hγ o1 hp).add i2⟩

lemma off_open (rows : List OffRow) : IsOpen {γ | Off rows γ} := by
  induction rows with
  | nil => simp [Off]
  | cons r rs ih =>
    have e : {γ | Off (r :: rs) γ} = {γ | Off [r] γ} ∩ {γ | Off rs γ} := by
      ext γ
      exact ⟨fun h => h.tail, fun ⟨h1, h2⟩ r' h' => by
        rcases List.mem_cons.mp h' with rfl | h'
        · exact h1 _ (by simp)
        · exact h2 _ h'⟩
    rw [e]
    refine IsOpen.inter ?_ ih
    have one : {γ | Off [r] γ} = {γ | match r.seen with | .running x => x ≠ γ | .failedBetween u _ => u ≠ γ | _ => True} := by
      ext γ; simp [Off]
    rw [one]
    cases r.seen with
    | failedAt x => simp
    | running x => exact isOpen_ne_fun continuous_const continuous_id
    | failedBy x => simp
    | failedBetween u v => exact isOpen_ne_fun continuous_const continuous_id

/-- After Theorem 9: for any law, at every offset but an age at which a unit was last seen running the best log-likelihood has the slope that the likelihood has in the offset
with the best parameters held; and it is continuous at every offset. -/
theorem best_slope_off (hh : Continuous L.h') (hr : ∀ r ∈ rows, r.Fits x₁) {p : ℝ → ℝ × ℝ} (hp : OneBest (OffsetsMixturesOffsetRows.total L rows) (Iio x₁) half p) :
    ContinuousOn (fun γ => OffsetsMixturesOffsetRows.total L rows γ (p γ)) (Iio x₁) ∧
      ∀ γ < x₁, Off rows γ → HasDerivAt (fun γ => OffsetsMixturesOffsetRows.total L rows γ (p γ)) (totalSlope L rows γ (p γ)) γ := by
  have ct := total_continuous L hr
  have cc : ∀ γ ∈ Iio x₁, ConcaveOn ℝ half (OffsetsMixturesOffsetRows.total L rows γ) := fun γ hγ => total_concave L hr hγ
  have mv := best_moves isOpen_Iio isOpen_half ct cc hp
  refine ⟨profile_continuous isOpen_Iio isOpen_half ct cc hp, fun γ hγ ho => ?_⟩
  refine offset_profile_value_slope (V := Iio x₁ ∩ {γ | Off rows γ}) (isOpen_Iio.inter (off_open rows)) isOpen_half (fun γ' h' q hq => (total_slope_off hh hr h'.1 h'.2 hq).1)
    (fun q hq => (total_slope_off hh hr hq.1.1 hq.1.2 hq.2).2.continuousWithinAt) (fun γ' h' => hp γ' h'.1) (mv.mono fun _ h => h.1) ⟨hγ, ho⟩

lemma off_all_but (rows : List OffRow) : ∃ E : Finset ℝ, ∀ γ ∉ E, Off rows γ := by
  classical
  induction rows with
  | nil => exact ⟨∅, fun γ _ r h => by simp at h⟩
  | cons r rs ih =>
    obtain ⟨E, hE⟩ := ih
    refine ⟨insert (match r.seen with | .running x => x | .failedBetween u _ => u | _ => 0) E, fun γ hγ r' h' => ?_⟩
    rw [Finset.mem_insert, not_or] at hγ
    rcases List.mem_cons.mp h' with rfl | h'
    · have h := hγ.1
      cases hs : r'.seen with
      | failedAt x => trivial
      | running x => simp only [hs] at h; exact Ne.symm h
      | failedBy x => trivial
      | failedBetween u v => simp only [hs] at h; exact Ne.symm h
    · exact hE γ hγ.2 r' h'

/-- After Theorem 9: "it holds at every offset but the passing itself, where `P` is continuous, so `P` still rises or falls all over the cell". -/
theorem rises_past (hh : Continuous L.h') (hr : ∀ r ∈ rows, r.Fits x₁) {p : ℝ → ℝ × ℝ} (hp : OneBest (OffsetsMixturesOffsetRows.total L rows) (Iio x₁) half p)
    {a b : ℝ} (hb : b < x₁) :
    ((∀ γ ∈ Ioo a b, Off rows γ → 0 < totalSlope L rows γ (p γ)) → StrictMonoOn (fun γ => OffsetsMixturesOffsetRows.total L rows γ (p γ)) (Icc a b)) ∧
      ((∀ γ ∈ Ioo a b, Off rows γ → totalSlope L rows γ (p γ) < 0) → StrictAntiOn (fun γ => OffsetsMixturesOffsetRows.total L rows γ (p γ)) (Icc a b)) := by
  obtain ⟨c, d⟩ := best_slope_off hh hr hp
  obtain ⟨E, hE⟩ := off_all_but rows
  have hc := c.mono fun γ (h : γ ∈ Icc a b) => (h.2.trans_lt hb : γ < x₁)
  constructor
  · intro h
    exact rises_but_at E hc fun γ hγ hn => ⟨d γ (hγ.2.trans hb) (hE γ hn), h γ hγ (hE γ hn)⟩
  · intro h
    have := rises_but_at (P := fun γ => -OffsetsMixturesOffsetRows.total L rows γ (p γ)) E hc.neg fun γ hγ hn =>
      ⟨(d γ (hγ.2.trans hb) (hE γ hn)).neg, neg_pos.mpr (h γ hγ (hE γ hn))⟩
    intro s hs t ht hst
    exact neg_lt_neg_iff.mp (this hs ht hst)

/-! ## A cell with units that are passed -/

section cell
open OffsetsMixturesCell

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
variable {M : E → ℝ → ℝ} {G v : E → ℝ → E} {D w : E → ℝ → ℝ} {A : E → ℝ → E →L[ℝ] E} {s₀ h r m k B₁ B₂ f : ℝ}

/-- After Theorem 9: running units that the offset passes "are left out of the sums of Theorem 8, and their slopes in `t` and `s` are added to the errors". `M` is the sum of the other
rows, with the numbers of Theorem 8 on the cell; `u e` is what the passed units add at `s`, with the slope `g e` in `e` and `us` in `s`, of sizes at most `c` and `c'` for `|e| ≤ r`. If
`(f + k h + c) / m < r` the highest place of `M + u` in the ball is within `(f + k h + c) / m` of its middle and flat, and the slope of the whole in `s` there differs from
`M_s(0, s₀)` by at most `k (f + k h + c) / m + h max |B| + c'`. -/
theorem passed_cell (H : Cell M G v D w A s₀ h r m k B₁ B₂ f) {s : ℝ} (hs : |s - s₀| ≤ h) {u : E → ℝ} {g : E → E} {us : E → ℝ} {c c' : ℝ}
    (hu : ContinuousOn u (Metric.closedBall 0 r)) (hg : ∀ e, ‖e‖ ≤ r → ∀ b, HasDerivAt (fun t : ℝ => u (e + t • b)) ⟪g e, b⟫_ℝ 0) (hc : ∀ e, ‖e‖ ≤ r → ‖g e‖ ≤ c)
    (hc' : ∀ e, ‖e‖ ≤ r → |us e| ≤ c') (hin : (f + k * h + c) / m < r) :
    ∃ e, ‖e‖ ≤ (f + k * h + c) / m ∧ G e s + g e = 0 ∧ (∀ e', ‖e'‖ ≤ r → M e' s + u e' ≤ M e s + u e) ∧
      |D e s + us e - D 0 s₀| ≤ k * ((f + k * h + c) / m) + h * max |B₁| |B₂| + c' := by
  have hm := H.m_pos
  have hr := H.r_pos
  have hz : ‖(0 : E)‖ ≤ r := by rw [norm_zero]; exact hr.le
  have hcont : ContinuousOn (fun e => M e s + u e) (Metric.closedBall 0 r) := by
    refine ContinuousOn.add (fun e he => ?_) hu
    have he := mem_closedBall_zero_iff.mp he
    have h1 : ContinuousAt (fun z : E × ℝ => M z.1 z.2) (e, s) := (H.slope e s he hs).continuousAt
    have h2 : ContinuousAt (fun e : E => ((e, s) : E × ℝ)) e := by fun_prop
    exact (ContinuousAt.comp (g := fun z : E × ℝ => M z.1 z.2) (f := fun e : E => ((e, s) : E × ℝ)) h1 h2).continuousWithinAt
  obtain ⟨e, he, htop⟩ := (isCompact_closedBall (0 : E) r).exists_isMaxOn ⟨0, Metric.mem_closedBall_self hr.le⟩ hcont
  have he := mem_closedBall_zero_iff.mp he
  have side (b : E) (hb : ‖b‖ ≤ r) : ⟪G e s + g e, b - e⟫_ℝ ≤ 0 := by
    have hd1 := (H.along_e (a := e) (b := b - e) (t := 0) (by simpa using he) hs).1
    rw [zero_smul, add_zero] at hd1
    have hd := hd1.add (hg e he (b - e))
    rw [← inner_add_left] at hd
    by_contra hn
    push Not at hn
    have h1 := (hasDerivAt_iff_tendsto_slope.mp hd).eventually (lt_mem_nhds hn)
    obtain ⟨t, ht, ht0, ht1⟩ := ((h1.filter_mono (nhdsGT_le_nhdsNE 0)).and (Ioo_mem_nhdsGT (zero_lt_one' ℝ))).exists
    have h2 := htop (mem_closedBall_zero_iff.mpr (Cell.way_in he hb ⟨ht0.le, ht1.le⟩))
    simp only [mem_ofPred_eq] at h2
    rw [slope_def_field, sub_zero, lt_div_iff₀ ht0] at ht
    simp only [Pi.add_apply, zero_smul, add_zero] at ht
    linarith
  -- the size of the slope at the middle, and the way that it falls
  have size (x : ℝ) (hx : ‖e‖ * (f + k * h + c) - m * ‖e‖ ^ 2 = x) : ⟪e, G e s + g e⟫_ℝ ≤ x := by
    have h2 := H.falls hz he hs
    rw [sub_zero, inner_sub_right] at h2
    have h3 := (real_inner_le_norm e (G 0 s)).trans (mul_le_mul_of_nonneg_left (H.at_zero hs) (norm_nonneg e))
    have h4 := (real_inner_le_norm e (g e)).trans (mul_le_mul_of_nonneg_left (hc e he) (norm_nonneg e))
    rw [inner_add_right]; linarith
  have hin' := hin
  rw [div_lt_iff₀ hm] at hin'
  have hlt : ‖e‖ < r := by
    refine lt_of_le_of_ne he fun hr' => ?_
    have h1 := side 0 hz
    rw [zero_sub, inner_neg_right, neg_nonpos, real_inner_comm] at h1
    have h2 := size _ rfl
    rw [hr'] at h2
    nlinarith
  have h0 : G e s + g e = 0 := by
    by_contra hne
    have hn : 0 < ‖G e s + g e‖ := norm_pos_iff.mpr hne
    set a := (r - ‖e‖) / ‖G e s + g e‖ with ha
    have ha0 : 0 < a := div_pos (sub_pos.mpr hlt) hn
    have h1 : ‖e + a • (G e s + g e)‖ ≤ r := by
      refine (norm_add_le _ _).trans ?_
      rw [norm_smul, norm_of_nonneg ha0.le, ha, div_mul_cancel₀ _ hn.ne']; linarith
    have h2 := side _ h1
    rw [add_sub_cancel_left, inner_smul_right, real_inner_self_eq_norm_sq] at h2
    have := mul_pos ha0 (pow_pos hn 2)
    linarith
  have hsize : ‖e‖ ≤ (f + k * h + c) / m := by
    have h2 := size _ rfl
    rw [h0, inner_zero_right] at h2
    rw [le_div_iff₀ hm]
    rcases (norm_nonneg e).eq_or_lt with h3 | h3
    · rw [← h3, zero_mul]
      have := H.at_zero hs
      have := (norm_nonneg _).trans this
      have := (norm_nonneg _).trans (hc e he)
      linarith
    · refine le_of_mul_le_mul_left ?_ h3
      nlinarith
  refine ⟨e, hsize, h0, fun e' he' => htop (mem_closedBall_zero_iff.mpr he'), ?_⟩
  have a1 := H.moves_s he hs
  have a2 := slope_on_cell (P₁ := fun s => D 0 s) (C₁ := B₁) (C₂ := B₂) (s₀ := s₀) (h := h) (fun s hs => by
    have hl : HasDerivAt (fun s : ℝ => (((0 : E), s) : E × ℝ)) (0, 1) s := (hasDerivAt_const s (0 : E)).prodMk (hasDerivAt_id s)
    refine ⟨w 0 s, (((H.slope_s _ _ hz hs).comp_hasDerivAt s hl).congr_deriv (by simp)).hasDerivWithinAt, H.low _ _ hz hs, H.high _ _ hz hs⟩) hs
  have a3 := hc' e he
  have a4 := mul_le_mul_of_nonneg_left hsize H.k_nonneg
  have e1 : D e s + us e - D 0 s₀ = (D e s - D 0 s) + (D 0 s - D 0 s₀) + us e := by ring
  rw [e1]
  refine (abs_add_three _ _ _).trans ?_
  linarith

end cell

/-! ## The three charts together -/

/-- The offset at the coordinate `τ > 0`: the far chart `s = τ` up to 1, then `q = τ - 1`, the near chart and, with `e = 1 / q`, the corner. -/
noncomputable def cover (x₁ τ : ℝ) : ℝ := if τ ≤ 1 then x₁ - 1 / τ else x₁ - exp (-(τ - 1))

/-- And back. -/
noncomputable def coverInv (x₁ γ : ℝ) : ℝ := if 1 ≤ x₁ - γ then 1 / (x₁ - γ) else 1 - log (x₁ - γ)

lemma cover_lt {τ : ℝ} (h : 0 < τ) : cover x₁ τ < x₁ := by
  unfold cover
  split_ifs
  · linarith [one_div_pos.mpr h]
  · linarith [exp_pos (-(τ - 1))]

lemma cover_inv {γ : ℝ} (h : γ < x₁) : 0 < coverInv x₁ γ ∧ cover x₁ (coverInv x₁ γ) = γ := by
  have hv : 0 < x₁ - γ := sub_pos.mpr h
  unfold coverInv
  split_ifs with h1
  · refine ⟨one_div_pos.mpr hv, ?_⟩
    rw [cover, ite_eq_left ((div_le_one hv).mpr h1), one_div_one_div]; ring
  · push Not at h1
    have := log_neg hv h1
    refine ⟨by linarith, ?_⟩
    rw [cover, ite_eq_right (by linarith), show -(1 - log (x₁ - γ) - 1) = log (x₁ - γ) by ring, exp_log hv]; ring

lemma inv_cover {τ : ℝ} (h : 0 < τ) : coverInv x₁ (cover x₁ τ) = τ := by
  unfold cover
  split_ifs with h1
  · have e : x₁ - (x₁ - 1 / τ) = 1 / τ := by ring
    rw [coverInv, e, ite_eq_left ((one_le_div h).mpr h1), one_div_one_div]
  · push Not at h1
    have e : x₁ - (x₁ - exp (-(τ - 1))) = exp (-(τ - 1)) := by ring
    rw [coverInv, e, ite_eq_right (not_le.mpr (exp_lt_one_iff.mpr (by linarith))), log_exp]; ring

lemma cover_continuous {τ : ℝ} (h : 0 < τ) : ContinuousAt (cover x₁) τ := by
  have c : ContinuousOn (cover x₁) (Ioi 0) := by
    refine ContinuousOn.if (fun a ha => ?_) ?_ ?_
    · have : a = 1 := by have := ha.2; rwa [show {a : ℝ | a ≤ 1} = Iic 1 from rfl, frontier_Iic, mem_singleton_iff] at this
      subst this; simp
    · exact continuousOn_const.sub (continuousOn_const.div continuousOn_id fun a ha => ne_of_gt ha.1)
    · exact Continuous.continuousOn (by fun_prop)
  exact c.continuousAt (Ioi_mem_nhds h)

lemma coverInv_continuous {γ : ℝ} (h : γ < x₁) : ContinuousAt (coverInv x₁) γ := by
  have c : ContinuousOn (coverInv x₁) (Iio x₁) := by
    refine ContinuousOn.if (fun a ha => ?_) ?_ ?_
    · have hf := frontier_le_subset_eq (f := fun _ : ℝ => (1 : ℝ)) (g := fun γ => x₁ - γ) continuous_const (by fun_prop) ha.2
      have : (1 : ℝ) = x₁ - a := hf
      rw [← this]; simp
    · exact continuousOn_const.div (continuous_const.sub continuous_id).continuousOn fun a ha => (sub_pos.mpr ha.1).ne'
    · exact continuousOn_const.sub (ContinuousOn.log (by fun_prop) fun a ha => (sub_pos.mpr ha.1).ne')
  exact c.continuousAt (Iio_mem_nhds h)

/-- A stretch in the near chart, moved along by 1. -/
lemma settled_shift {P : ℝ → ℝ} {a b σ σ' : ℝ} (h : Settled P a b σ σ') : Settled (fun τ => P (τ - 1)) (a + 1) (b + 1) σ σ' := by
  have hin {s : ℝ} (hs : s ∈ Icc (a + 1) (b + 1)) : s - 1 ∈ Icc a b := ⟨by linarith [hs.1], by linarith [hs.2]⟩
  cases h with
  | rises h1 h2 hm => exact .rises h1 h2 fun s hs t ht hst => hm (hin hs) (hin ht) (by linarith)
  | falls h1 h2 hm => exact .falls h1 h2 fun s hs t ht hst => hm (hin hs) (hin ht) (by linarith)
  | bends p hd ea eb hp =>
    refine .bends (fun τ => p (τ - 1)) (fun s hs => ?_) (by simpa using ea) (by simpa using eb) ?_
    · have := HasDerivWithinAt.scomp (t' := Icc a b) (s := Icc (a + 1) (b + 1)) s (hd _ (hin hs)) ((hasDerivAt_id' s).sub_const 1).hasDerivWithinAt fun t ht => hin ht
      rw [one_smul] at this; exact this
    · rcases hp with hp | hp
      · exact Or.inl fun s hs t ht hst => hp (hin hs) (hin ht) (by linarith)
      · exact Or.inr fun s hs t ht hst => hp (hin hs) (hin ht) (by linarith)

/-- **Theorem 11** of offsets_mixtures.rst for the likelihood. `P τ` is the best log-likelihood at the offset `cover x₁ τ`, `τ > 0`, with what the far chart has at `τ = 0`. The range from
`a 0 = 0` to `a n` is cut into settled stretches, and from `a n` on `P` rises to the first failure (Theorem 10). Then every peak of the likelihood, in the offset and `(a, b)` together,
is at the best `(a, b)` of its offset, on a stretch with `σ i > 0 > σ (i + 1)`; and on each such stretch there is exactly one. -/
theorem every_peak_of_the_likelihood (hr : ∀ r ∈ rows, r.Fits x₁) {p : ℝ → ℝ × ℝ} (hp : OneBest (OffsetsMixturesOffsetRows.total L rows) (Iio x₁) half p) {P : ℝ → ℝ}
    (hP : ∀ τ, 0 < τ → P τ = OffsetsMixturesOffsetRows.total L rows (cover x₁ τ) (p (cover x₁ τ))) {n : ℕ} {a σ : ℕ → ℝ} (h0 : a 0 = 0) (ha : ∀ i < n, a i < a (i + 1))
    (hσ : ∀ i ≤ n, σ i ≠ 0) (hcell : ∀ i < n, Settled P (a i) (a (i + 1)) (σ i) (σ (i + 1))) (hend : StrictMonoOn P (Ici (a n))) :
    (∀ z : ℝ × (ℝ × ℝ), z.1 < x₁ → z.2 ∈ half → IsLocalMax (fun z : ℝ × (ℝ × ℝ) => OffsetsMixturesOffsetRows.total L rows z.1 z.2) z →
      z.2 = p z.1 ∧ ∃ i < n, 0 < σ i ∧ σ (i + 1) < 0 ∧ ∃ τ ∈ Ioo (a i) (a (i + 1)), z.1 = cover x₁ τ) ∧
    ∀ i < n, 0 < σ i → σ (i + 1) < 0 → ∃! z : ℝ × (ℝ × ℝ), (∃ τ ∈ Ioo (a i) (a (i + 1)), z.1 = cover x₁ τ) ∧ z.2 ∈ half ∧
      IsLocalMax (fun z : ℝ × (ℝ × ℝ) => OffsetsMixturesOffsetRows.total L rows z.1 z.2) z := by
  have ct := total_continuous L hr
  have cc : ∀ γ ∈ Iio x₁, ConcaveOn ℝ half (OffsetsMixturesOffsetRows.total L rows γ) := fun γ hγ => total_concave L hr hγ
  have mv := best_moves isOpen_Iio isOpen_half ct cc hp
  obtain ⟨k1, k2⟩ := every_peak_known ha hσ hcell
  have an : ∀ i ≤ n, 0 ≤ a i := by
    intro i
    induction i with
    | zero => intro _; rw [h0]
    | succ i ih => intro hi; exact (ih (by omega)).trans (ha i (by omega)).le
  -- from the likelihood to `P`
  have down {z : ℝ × (ℝ × ℝ)} (h1 : z.1 < x₁) (h2 : z.2 ∈ half) (hm : IsLocalMax (fun z : ℝ × (ℝ × ℝ) => OffsetsMixturesOffsetRows.total L rows z.1 z.2) z) :
      z.2 = p z.1 ∧ IsLocalMax P (coverInv x₁ z.1) := by
    obtain ⟨e, h3⟩ := profile_of_peak isOpen_Iio isOpen_half cc hp mv (γ := z.1) (q := z.2) h1 h2 hm
    obtain ⟨i1, i2⟩ := cover_inv h1
    refine ⟨e, ?_⟩
    have t : Tendsto (cover x₁) (𝓝 (coverInv x₁ z.1)) (𝓝 z.1) := by have := (cover_continuous (x₁ := x₁) i1).tendsto; rwa [i2] at this
    filter_upwards [t.eventually h3, Ioi_mem_nhds i1] with τ h4 h5
    rw [hP τ h5, hP _ i1, i2]; exact h4
  -- and back
  have up {τ : ℝ} (hτ : 0 < τ) (hm : IsLocalMax P τ) :
      IsLocalMax (fun z : ℝ × (ℝ × ℝ) => OffsetsMixturesOffsetRows.total L rows z.1 z.2) (cover x₁ τ, p (cover x₁ τ)) := by
    have hγ := cover_lt (x₁ := x₁) hτ
    have t : Tendsto (coverInv x₁) (𝓝 (cover x₁ τ)) (𝓝 τ) := by have := (coverInv_continuous (x₁ := x₁) hγ).tendsto; rwa [inv_cover hτ] at this
    have h1 : ∀ᶠ γ in 𝓝 (cover x₁ τ), OffsetsMixturesOffsetRows.total L rows γ (p γ) ≤ OffsetsMixturesOffsetRows.total L rows (cover x₁ τ) (p (cover x₁ τ)) := by
      filter_upwards [t.eventually hm, Iio_mem_nhds hγ] with γ h2 h3
      obtain ⟨i1, i2⟩ := cover_inv (x₁ := x₁) h3
      rwa [hP _ i1, hP _ hτ, i2] at h2
    have tf : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.1) (𝓝 (cover x₁ τ, p (cover x₁ τ))) (𝓝 (cover x₁ τ)) := continuous_fst.tendsto _
    filter_upwards [tf.eventually h1, (isOpen_Iio.prod isOpen_half).mem_nhds (show (cover x₁ τ, p (cover x₁ τ)) ∈ Iio x₁ ×ˢ half from ⟨hγ, (hp _ hγ).1⟩)] with z h2 h3
    exact (hp.le h3.1 h3.2).trans h2
  constructor
  · intro z h1 h2 hm
    obtain ⟨e, h3⟩ := down h1 h2 hm
    obtain ⟨i1, i2⟩ := cover_inv h1
    refine ⟨e, ?_⟩
    -- it is not where `P` rises to the first failure
    have hlt : coverInv x₁ z.1 < a n := by
      by_contra hge
      push Not at hge
      obtain ⟨x, h4, h5⟩ := ((h3.filter_mono (nhdsWithin_le_nhds (s := Ioi (coverInv x₁ z.1)))).and self_mem_nhdsWithin).exists
      exact absurd h4 (not_le.mpr (hend hge (hge.trans (le_of_lt h5)) h5))
    obtain ⟨i, hi, g1, g2, g3⟩ := k1 _ ⟨by rw [h0]; exact i1, hlt⟩ h3
    exact ⟨i, hi, g1, g2, _, g3, i2.symm⟩
  · intro i hi g1 g2
    obtain ⟨c, ⟨hc, hm⟩, uni⟩ := k2 i hi g1 g2
    have c0 : 0 < c := (an i hi.le).trans_lt hc.1
    refine ⟨(cover x₁ c, p (cover x₁ c)), ⟨⟨c, hc, rfl⟩, (hp _ (cover_lt c0)).1, up c0 hm⟩, ?_⟩
    rintro ⟨γ, q⟩ ⟨⟨τ, hτ, eτ⟩, h2, hm'⟩
    have eτ : γ = cover x₁ τ := eτ
    have τ0 : 0 < τ := (an i hi.le).trans_lt hτ.1
    subst eτ
    obtain ⟨e, h3⟩ := down (cover_lt τ0) h2 hm'
    simp only [inv_cover τ0] at h3
    have := uni τ ⟨hτ, h3⟩
    have e : q = p (cover x₁ τ) := e
    rw [e, this]

/-- Theorem 10 gives the last stretch: with its condition `P` rises from `τ = 1 + 1 / e₁` on. -/
theorem corner_end {p : ℝ → ℝ × ℝ} {P : ℝ → ℝ} (hP : ∀ τ, 0 < τ → P τ = OffsetsMixturesOffsetRows.total L rows (cover x₁ τ) (p (cover x₁ τ))) {e₁ : ℝ} (he : 0 < e₁)
    (h : ∀ e e', 0 < e → e < e' → e' ≤ e₁ → OffsetsMixturesOffsetRows.total L rows (x₁ - OffsetsMixturesCover.dist e') (p (x₁ - OffsetsMixturesCover.dist e')) < OffsetsMixturesOffsetRows.total L rows (x₁ - OffsetsMixturesCover.dist e) (p (x₁ - OffsetsMixturesCover.dist e))) :
    StrictMonoOn P (Ici (1 + 1 / e₁)) := by
  intro s hs t ht hst
  have hs : 1 + 1 / e₁ ≤ s := hs
  have ht : 1 + 1 / e₁ ≤ t := ht
  have p1 : 0 < 1 / e₁ := one_div_pos.mpr he
  have at' {τ : ℝ} (h : 1 + 1 / e₁ ≤ τ) : cover x₁ τ = x₁ - OffsetsMixturesCover.dist (1 / (τ - 1)) := by
    rw [cover, ite_eq_right (by linarith), OffsetsMixturesCover.dist, one_div_one_div]
  rw [hP s (by linarith), hP t (by linarith), at' hs, at' ht]
  refine h _ _ (one_div_pos.mpr (by linarith)) (one_div_lt_one_div_of_lt (by linarith) (by linarith)) ?_
  rw [one_div_le (show 0 < s - 1 by linarith) he]; linarith

end Surpyval.OffsetsMixturesPeaks

#print axioms Surpyval.OffsetsMixturesPeaks.best_slope_off
#print axioms Surpyval.OffsetsMixturesPeaks.rises_past
#print axioms Surpyval.OffsetsMixturesPeaks.passed_cell
#print axioms Surpyval.OffsetsMixturesPeaks.every_peak_of_the_likelihood
#print axioms Surpyval.OffsetsMixturesPeaks.corner_end
