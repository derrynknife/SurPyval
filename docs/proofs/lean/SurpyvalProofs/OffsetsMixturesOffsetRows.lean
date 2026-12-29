import SurpyvalProofs.OffsetsMixturesHeld
import SurpyvalProofs.OffsetsMixturesProfile

/-!
# The likelihood of a family of the log age with an offset, as a function of the offset too

For the section "A LogNormal's peak without a search" of `docs/proofs/offsets_mixtures.rst`, for any law `L` of the first
page on the log of the time since the offset. `z = b log (x - γ) - a`, `a = μ / σ`, `b = 1 / σ`. The rows are those of
Theorem 5: failures, units still running at any age, units found failed and intervals that end after the first failure `x₁`.

`total` is the log-likelihood at `(γ, (a, b))`. It is continuous in all three (`total_continuous`), also where the offset
passes the age of a running unit or the first age of an interval, and at each offset there is one best `(a, b)`
(`offset_one_best`). For a law that is quick enough far down (`Quick`; the normal law is) it has a continuous slope in `γ`, also
where the offset passes such an age (`total_slope`).
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesOffsetRows

open OffsetsMixturesNoBest FirstPageRows OffsetsMixturesProfile

variable (L : FirstPageLaw.Law)

/-- The chance to have failed at the time `w` since the offset. -/
noncomputable def byAge (w : ℝ) (p : ℝ × ℝ) : ℝ := if w ≤ 0 then 0 else L.F (p.2 * log w - p.1)

/-- Its slope in `w`, the density. -/
noncomputable def atAge (w : ℝ) (p : ℝ × ℝ) : ℝ := if w ≤ 0 then 0 else L.φ (p.2 * log w - p.1) * p.2 / w

/-- What a row adds to the log-likelihood. -/
noncomputable def rowVal (r : OffRow) (γ : ℝ) (p : ℝ × ℝ) : ℝ :=
  r.n * match r.seen with
    | .failedAt x => log p.2 + L.h (p.2 * log (x - γ) - p.1) - log (x - γ)
    | .running x => log (1 - byAge L (x - γ) p)
    | .failedBy x => log (byAge L (x - γ) p)
    | .failedBetween u v => log (byAge L (v - γ) p - byAge L (u - γ) p)

/-- The slope of that in the offset, `S(γ)` of the page row by row. -/
noncomputable def rowSlope (r : OffRow) (γ : ℝ) (p : ℝ × ℝ) : ℝ :=
  r.n * match r.seen with
    | .failedAt x => 1 / (x - γ) - L.h' (p.2 * log (x - γ) - p.1) * p.2 / (x - γ)
    | .running x => atAge L (x - γ) p / (1 - byAge L (x - γ) p)
    | .failedBy x => -atAge L (x - γ) p / byAge L (x - γ) p
    | .failedBetween u v => (atAge L (u - γ) p - atAge L (v - γ) p) / (byAge L (v - γ) p - byAge L (u - γ) p)

noncomputable def total (rows : List OffRow) (γ : ℝ) (p : ℝ × ℝ) : ℝ := (rows.map fun r => rowVal L r γ p).sum

noncomputable def totalSlope (rows : List OffRow) (γ : ℝ) (p : ℝ × ℝ) : ℝ := (rows.map fun r => rowSlope L r γ p).sum

/-! ## The chance to have failed, near the offset -/

lemma byAge_of_pos {w : ℝ} (hw : 0 < w) (p : ℝ × ℝ) : byAge L w p = L.F (p.2 * log w - p.1) := ite_eq_right (not_le.mpr hw)

lemma byAge_lt_one (w : ℝ) (p : ℝ × ℝ) : byAge L w p < 1 := by
  unfold byAge; split_ifs
  · exact one_pos
  · exact L.F_lt_one _

lemma byAge_pos {w : ℝ} (hw : 0 < w) (p : ℝ × ℝ) : 0 < byAge L w p := by rw [byAge_of_pos L hw]; exact L.F_pos _

lemma byAge_lt {u v : ℝ} (huv : u < v) (hv : 0 < v) {p : ℝ × ℝ} (hp : 0 < p.2) : byAge L u p < byAge L v p := by
  rcases le_or_gt u 0 with hu | hu
  · rw [byAge, ite_eq_left hu]; exact byAge_pos L hv p
  · rw [byAge_of_pos L hu, byAge_of_pos L hv]
    refine L.F_mono ?_
    have := mul_lt_mul_of_pos_left (log_lt_log hu huv) hp
    linarith

/-- The place of a small age is as far down as one likes, near any parameters. -/
lemma far_down {p₀ : ℝ × ℝ} (hp : 0 < p₀.2) (M : ℝ) : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (0, p₀), 0 < q.1 → q.2.2 * log q.1 - q.2.1 ≤ M := by
  have h1 : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (0, p₀), p₀.2 / 2 < q.2.2 :=
    (continuous_snd.snd.tendsto (0, p₀)).eventually (lt_mem_nhds (by simpa using half_lt_self hp))
  have h2 : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (0, p₀), p₀.1 - 1 < q.2.1 :=
    (continuous_snd.fst.tendsto (0, p₀)).eventually (lt_mem_nhds (by simp))
  set K := (|M| + |p₀.1| + 1) / (p₀.2 / 2) with hK
  have h3 : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (0, p₀), q.1 < exp (-K) :=
    (continuous_fst.tendsto (0, p₀)).eventually (gt_mem_nhds (by simpa using exp_pos (-K)))
  filter_upwards [h1, h2, h3] with q a1 a2 a3 hq
  have hK0 : 0 ≤ K := by positivity
  have h4 : log q.1 ≤ -K := by rw [← log_exp (-K)]; exact log_le_log hq a3.le
  have h5 : q.2.2 * log q.1 ≤ p₀.2 / 2 * -K := by nlinarith
  have h6 : p₀.2 / 2 * -K = -(|M| + |p₀.1| + 1) := by rw [hK]; field_simp
  have := neg_abs_le M; have := neg_abs_le p₀.1
  linarith

/-- The chance to have failed is continuous in the age and the parameters. -/
lemma byAge_continuous : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => byAge L q.1 q.2) (univ ×ˢ half) := by
  rintro ⟨w, p⟩ ⟨-, hp⟩
  refine ContinuousAt.continuousWithinAt ?_
  rcases lt_trichotomy w 0 with hw | rfl | hw
  · refine (continuousAt_const (y := (0 : ℝ))).congr ?_
    filter_upwards [(continuous_fst.tendsto (w, p)).eventually (gt_mem_nhds hw)] with q hq
    exact (ite_eq_left (show q.1 ≤ 0 from le_of_lt hq)).symm
  · have e0 : byAge L 0 p = 0 := ite_eq_left le_rfl
    rw [Metric.continuousAt_iff']
    intro ε hε
    obtain ⟨M, hM⟩ := eventually_atBot.mp (L.bot.eventually (gt_mem_nhds hε))
    filter_upwards [far_down hp M] with q hq
    rw [e0, dist_zero_right]
    unfold byAge
    split_ifs with h
    · simpa using hε
    · rw [norm_of_nonneg (L.F_pos _).le]; exact hM _ (hq (not_le.mp h))
  · have h1 : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => L.F (q.2.2 * log q.1 - q.2.1)) (w, p) := by
      refine L.continuous_F.continuousAt.comp ?_
      exact ((by fun_prop : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => q.2.2) (w, p)).mul
        (continuousAt_fst.log hw.ne')).sub (by fun_prop)
    refine h1.congr ?_
    filter_upwards [(continuous_fst.tendsto (w, p)).eventually (lt_mem_nhds hw)] with q hq
    exact (byAge_of_pos L hq _).symm

/-- The density of the family falls to 0 at the offset at least as fast as the age, near any parameters. So it is for the
normal law; for a Weibull it is so where the shape is above 2 only. -/
def Quick : Prop := ∀ p₀ : ℝ × ℝ, 0 < p₀.2 → ∃ C, ∀ᶠ p : ℝ × ℝ in 𝓝 p₀, ∀ w, 0 < w → L.φ (p.2 * log w - p.1) * p.2 / w ≤ C * w

variable {L}

lemma atAge_continuous (hq : Quick L) : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => atAge L q.1 q.2) (univ ×ˢ half) := by
  rintro ⟨w, p⟩ ⟨-, hp⟩
  refine ContinuousAt.continuousWithinAt ?_
  rcases lt_trichotomy w 0 with hw | rfl | hw
  · refine (continuousAt_const (y := (0 : ℝ))).congr ?_
    filter_upwards [(continuous_fst.tendsto (w, p)).eventually (gt_mem_nhds hw)] with q hq
    exact (ite_eq_left (show q.1 ≤ 0 from le_of_lt hq)).symm
  · obtain ⟨C, hC⟩ := hq p hp
    have e0 : atAge L 0 p = 0 := ite_eq_left le_rfl
    have hC' : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (0, p), ∀ w, 0 < w → L.φ (q.2.2 * log w - q.2.1) * q.2.2 / w ≤ C * w :=
      (continuous_snd.tendsto (0, p)).eventually hC
    have hb : ∀ᶠ q : ℝ × (ℝ × ℝ) in 𝓝 (0, p), 0 < q.2.2 := (continuous_snd.snd.tendsto (0, p)).eventually (lt_mem_nhds hp)
    change Tendsto (fun q : ℝ × (ℝ × ℝ) => atAge L q.1 q.2) (𝓝 (0, p)) (𝓝 (atAge L 0 p))
    rw [e0]
    have hlim : Tendsto (fun q : ℝ × (ℝ × ℝ) => |C| * |q.1|) (𝓝 (0, p)) (𝓝 0) := by
      have : Continuous fun q : ℝ × (ℝ × ℝ) => |C| * |q.1| := by fun_prop
      simpa using this.tendsto (0, p)
    refine squeeze_zero_norm' ?_ hlim
    filter_upwards [hC', hb] with q h1 h2
    unfold atAge
    split_ifs with h
    · simp only [norm_zero]; positivity
    · have hw := not_le.mp h
      rw [norm_of_nonneg (div_nonneg (mul_nonneg (L.φ_pos _).le h2.le) hw.le), abs_of_pos hw]
      exact (h1 _ hw).trans (mul_le_mul_of_nonneg_right (le_abs_self C) hw.le)
  · have h0 : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => q.2.2 * log q.1 - q.2.1) (w, p) :=
      ((by fun_prop : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => q.2.2) (w, p)).mul (continuousAt_fst.log hw.ne')).sub (by fun_prop)
    have h1 : ContinuousAt (fun q : ℝ × (ℝ × ℝ) => L.φ (q.2.2 * log q.1 - q.2.1) * q.2.2 / q.1) (w, p) :=
      ((L.continuous_φ.continuousAt.comp h0).mul (by fun_prop)).div continuousAt_fst hw.ne'
    refine h1.congr ?_
    filter_upwards [(continuous_fst.tendsto (w, p)).eventually (lt_mem_nhds hw)] with q hq
    exact (ite_eq_right (not_le.mpr (show 0 < q.1 from hq))).symm

lemma byAge_slope (hq : Quick L) {p : ℝ × ℝ} (hp : p ∈ half) (w : ℝ) :
    HasDerivAt (fun w => byAge L w p) (atAge L w p) w := by
  have away (y : ℝ) (hy : y ≠ 0) : HasDerivAt (fun w => byAge L w p) (atAge L y p) y := by
    rcases lt_or_gt_of_ne hy with h | h
    · have e : atAge L y p = 0 := ite_eq_left h.le
      rw [e]
      refine (hasDerivAt_const y (0 : ℝ)).congr_of_eventuallyEq ?_
      filter_upwards [gt_mem_nhds h] with u hu
      exact ite_eq_left hu.le
    · have h1 := (L.hasDeriv_F (p.2 * log y - p.1)).comp y (((hasDerivAt_log h.ne').const_mul p.2).sub_const p.1)
      have h2 : HasDerivAt (fun w => L.F (p.2 * log w - p.1)) (atAge L y p) y := by
        refine h1.congr_deriv ?_
        rw [atAge, ite_eq_right (not_le.mpr h)]; ring
      refine h2.congr_of_eventuallyEq ?_
      filter_upwards [lt_mem_nhds h] with u hu
      exact byAge_of_pos L hu p
  rcases eq_or_ne w 0 with rfl | hw
  · have hU : IsOpen (univ ×ˢ half : Set (ℝ × (ℝ × ℝ))) := isOpen_univ.prod isOpen_half
    have hm : (univ ×ˢ half : Set (ℝ × (ℝ × ℝ))) ∈ 𝓝 ((0 : ℝ), p) := hU.mem_nhds ⟨mem_univ _, hp⟩
    have hs : ContinuousAt (fun w : ℝ => (w, p)) 0 := by fun_prop
    exact hasDerivAt_of_hasDerivAt_of_ne away
      (ContinuousAt.comp (f := fun w : ℝ => (w, p)) ((byAge_continuous L).continuousAt hm) hs)
      (ContinuousAt.comp (f := fun w : ℝ => (w, p)) ((atAge_continuous hq).continuousAt hm) hs)
  · exact away w hw

/-! ## The rows -/

variable {rows : List OffRow} {x₁ : ℝ}

/-- The part of the plane of the offset and the parameters. -/
def region (x₁ : ℝ) : Set (ℝ × (ℝ × ℝ)) := Iio x₁ ×ˢ half

variable (L) in
lemma age_continuous (x : ℝ) : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => byAge L (x - q.1) q.2) (region x₁) :=
  (byAge_continuous L).comp (f := fun q : ℝ × (ℝ × ℝ) => (x - q.1, q.2)) (by fun_prop) fun _ hq => ⟨mem_univ _, hq.2⟩

lemma density_continuous (hq : Quick L) (x : ℝ) : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => atAge L (x - q.1) q.2) (region x₁) :=
  (atAge_continuous hq).comp (f := fun q : ℝ × (ℝ × ℝ) => (x - q.1, q.2)) (by fun_prop) fun _ hq => ⟨mem_univ _, hq.2⟩

lemma place_continuous {x : ℝ} (hx : x₁ ≤ x) :
    ContinuousOn (fun q : ℝ × (ℝ × ℝ) => q.2.2 * log (x - q.1) - q.2.1) (region x₁) := by
  refine ((by fun_prop : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => q.2.2) _).mul
    (ContinuousOn.log (by fun_prop) fun q hq => ?_)).sub (by fun_prop)
  have : q.1 < x₁ := hq.1
  linarith

variable (L) in
lemma rowVal_continuous {r : OffRow} (hr : r.Fits x₁) : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => rowVal L r q.1 q.2) (region x₁) := by
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, hr⟩ := hr
  refine continuousOn_const.mul ?_
  cases seen with
  | failedAt x =>
    have hx : x₁ ≤ x := hr
    refine ((ContinuousOn.log (by fun_prop) fun q (hq : q ∈ region x₁) => (show 0 < q.2.2 from hq.2).ne').add
      (L.continuous_h.comp_continuousOn (place_continuous hx))).sub (ContinuousOn.log (by fun_prop) fun q hq => ?_)
    have : q.1 < x₁ := hq.1
    linarith
  | running x => exact (continuousOn_const.sub (age_continuous L x)).log fun q _ => (sub_pos.mpr (byAge_lt_one L _ _)).ne'
  | failedBy x =>
    refine (age_continuous L x).log fun q hq => (byAge_pos L ?_ _).ne'
    have : q.1 < x₁ := hq.1
    have : x₁ < x := hr
    linarith
  | failedBetween u v =>
    refine ((age_continuous L v).sub (age_continuous L u)).log fun q hq => (sub_pos.mpr (byAge_lt L ?_ ?_ hq.2)).ne'
    · have := hr.2; linarith [hr.1]
    · have : q.1 < x₁ := hq.1
      linarith [hr.1, hr.2]

lemma rowSlope_continuous (hq : Quick L) (hh : Continuous L.h') {r : OffRow} (hr : r.Fits x₁) :
    ContinuousOn (fun q : ℝ × (ℝ × ℝ) => rowSlope L r q.1 q.2) (region x₁) := by
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, hr⟩ := hr
  refine continuousOn_const.mul ?_
  cases seen with
  | failedAt x =>
    have hx : x₁ ≤ x := hr
    have h0 : ∀ q ∈ region x₁, x - q.1 ≠ 0 := fun q hq => by
      have : q.1 < x₁ := hq.1
      linarith
    exact (continuousOn_const.div (by fun_prop) h0).sub
      (((hh.comp_continuousOn (place_continuous hx)).mul (by fun_prop)).div (by fun_prop) h0)
  | running x =>
    exact (density_continuous hq x).div (continuousOn_const.sub (age_continuous L x)) fun q _ =>
      (sub_pos.mpr (byAge_lt_one L _ _)).ne'
  | failedBy x =>
    refine (density_continuous hq x).neg.div (age_continuous L x) fun q hq => (byAge_pos L ?_ _).ne'
    have : q.1 < x₁ := hq.1
    have : x₁ < x := hr
    linarith
  | failedBetween u v =>
    refine ((density_continuous hq u).sub (density_continuous hq v)).div ((age_continuous L v).sub (age_continuous L u))
      fun q hq => (sub_pos.mpr (byAge_lt L ?_ ?_ hq.2)).ne'
    · have := hr.2; linarith [hr.1]
    · have : q.1 < x₁ := hq.1
      linarith [hr.1, hr.2]

lemma rowVal_slope (hq : Quick L) {r : OffRow} (hr : r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) {p : ℝ × ℝ} (hp : p ∈ half) :
    HasDerivAt (fun γ => rowVal L r γ p) (rowSlope L r γ p) γ := by
  obtain ⟨seen, n⟩ := r
  obtain ⟨-, hr⟩ := hr
  have back (x : ℝ) : HasDerivAt (fun γ => byAge L (x - γ) p) (-atAge L (x - γ) p) γ :=
    ((byAge_slope hq hp (x - γ)).comp γ ((hasDerivAt_id γ).const_sub x)).congr_deriv (by ring)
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
    exact (((back x).const_sub 1).log (sub_pos.mpr (byAge_lt_one L _ _)).ne').congr_deriv (by simp)
  | failedBy x =>
    have hx : x₁ < x := hr
    exact (back x).log (byAge_pos L (by linarith) _).ne'
  | failedBetween u v =>
    exact (((back v).sub (back u)).log (sub_pos.mpr (byAge_lt L (by linarith [hr.1, hr.2]) (by linarith [hr.1, hr.2]) hp)).ne').congr_deriv
      (by simp only [Pi.sub_apply]; ring)

variable (L) in
/-- The log-likelihood is continuous in the offset and the parameters together. -/
lemma total_continuous (hr : ∀ r ∈ rows, r.Fits x₁) : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => total L rows q.1 q.2) (Iio x₁ ×ˢ half) := by
  unfold total
  exact continuousOn_list_sum rows fun r h => rowVal_continuous L (hr r h)

lemma totalSlope_continuous (hq : Quick L) (hh : Continuous L.h') (hr : ∀ r ∈ rows, r.Fits x₁) :
    ContinuousOn (fun q : ℝ × (ℝ × ℝ) => totalSlope L rows q.1 q.2) (Iio x₁ ×ˢ half) := by
  unfold totalSlope
  exact continuousOn_list_sum rows fun r h => rowSlope_continuous hq hh (hr r h)

/-- `totalSlope` is the slope of the log-likelihood in the offset with the parameters held. -/
lemma total_slope (hq : Quick L) (hr : ∀ r ∈ rows, r.Fits x₁) {γ : ℝ} (hγ : γ < x₁) {p : ℝ × ℝ} (hp : p ∈ half) :
    HasDerivAt (fun γ => total L rows γ p) (totalSlope L rows γ p) γ := by
  unfold total totalSlope
  induction rows with
  | nil => simpa using hasDerivAt_const γ (0 : ℝ)
  | cons r rs ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (rowVal_slope hq (hr r (by simp)) hγ hp).add (ih fun r h => hr r (by simp [h]))

end Surpyval.OffsetsMixturesOffsetRows
