import SurpyvalProofs.MultistateWindows

/-!
# Competing risks with constant hazards, the same for every unit

Theorems 1 and 2 of `docs/proofs/multistate.rst`. A unit leaves by one of the ways (causes) `k`, with the constant hazards
`hazard k > 0`, `∑ hazard` in all. Row `i` knows its unit to have stayed for a time `T`, counted from its entry, and then
says one of four things (`Known`); `n` is its weight. `logLik` is the sum of the rows' weights times the logs of their
chances, which is what SurPyval maximises for causes that are all Exponential (for a Rayleigh the squares of the ages stand
for the ages).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory
open Surpyval.MultistateWindows

namespace Surpyval.MultistateCauses

variable {ι ρ : Type*} [Fintype ι] [Fintype ρ]

/-- What a row says after the time that its unit is known to have stayed. -/
inductive Known (ι : Type*) where
  /-- still there -/
  | still
  /-- left by `k` at that time -/
  | left (k : ι)
  /-- left by `k` in the `w` after it -/
  | leftWithin (k : ι) (w : ℝ)
  /-- left in the `w` after it by a way not known -/
  | leftUnknown (w : ℝ)

/-- A row: the time `T` stayed, what is known then, and the weight `n`. -/
structure CauseRow (ι : Type*) where
  T : ℝ
  known : Known ι
  n : ℝ

/-- Times are not below 0, weights and windows above 0. -/
def CauseRow.Legal (r : CauseRow ι) : Prop :=
  0 ≤ r.T ∧ 0 < r.n ∧
    match r.known with
    | .still => True
    | .left _ => True
    | .leftWithin _ w => 0 < w
    | .leftUnknown w => 0 < w

/-- The chance of what a row says (a density, where a time is known). -/
noncomputable def CauseRow.chance (r : CauseRow ι) (hazard : ι → ℝ) : ℝ :=
  match r.known with
  | .still => exp (-((∑ j, hazard j) * r.T))
  | .left k => hazard k * exp (-((∑ j, hazard j) * r.T))
  | .leftWithin k w => ∫ u in (0 : ℝ)..w, hazard k * exp (-((∑ j, hazard j) * (r.T + u)))
  | .leftUnknown w => exp (-((∑ j, hazard j) * r.T)) * (1 - exp (-((∑ j, hazard j) * w)))

/-- The log-likelihood. -/
noncomputable def logLik (row : ρ → CauseRow ι) (hazard : ι → ℝ) : ℝ := ∑ i, (row i).n * log ((row i).chance hazard)

/-- The cause that a row knows. -/
def CauseRow.cause (r : CauseRow ι) : Option ι :=
  match r.known with
  | .left j => some j
  | .leftWithin j _ => some j
  | _ => none

/-- The best hazards: no others are more likely. -/
def IsBest (row : ρ → CauseRow ι) (hazard : ι → ℝ) : Prop :=
  (∀ k, 0 < hazard k) ∧ ∀ other : ι → ℝ, (∀ k, 0 < other k) → logLik row other ≤ logLik row hazard

open Classical in
/-- `D_k`: the weight of the rows that are known to have left by `k`. -/
noncomputable def leftWeight (row : ρ → CauseRow ι) (k : ι) : ℝ := ∑ i, if (row i).cause = some k then (row i).n else 0

/-- What a row adds that depends on the total hazard alone. -/
noncomputable def CauseRow.part (r : CauseRow ι) (L : ℝ) : ℝ :=
  match r.known with
  | .still => -(L * r.T)
  | .left _ => log L - L * r.T
  | .leftWithin _ w => log (1 - exp (-(L * w))) - L * r.T
  | .leftUnknown w => log (1 - exp (-(L * w))) - L * r.T

/-- The page's `g(Λ)`: a sum over known times, one over windows, and `-Λ ∑ n T`. -/
noncomputable def ofTotal (row : ρ → CauseRow ι) (L : ℝ) : ℝ := ∑ i, (row i).n * (row i).part L

/-! ## The two parts of the log-likelihood -/

lemma one_sub_exp_pos {L w : ℝ} (hL : 0 < L) (hw : 0 < w) : 0 < 1 - exp (-(L * w)) := by
  have : exp (-(L * w)) < 1 := by rw [exp_lt_one_iff]; nlinarith [mul_pos hL hw]
  linarith

lemma within_eq {L : ℝ} (hL : 0 < L) (T w h : ℝ) :
    (∫ u in (0 : ℝ)..w, h * exp (-(L * (T + u)))) = h / L * (exp (-(L * T)) * (1 - exp (-(L * w)))) := by
  have : (fun u : ℝ => h * exp (-(L * (T + u)))) = fun u => (h * exp (-(L * T))) * exp (-(L * u)) := by
    ext u; rw [mul_assoc, ← exp_add]; ring_nf
  rw [this, intervalIntegral.integral_const_mul, ← total, total_eq hL.ne']
  field_simp

lemma total_hazard_pos [Nonempty ι] {hazard : ι → ℝ} (h : ∀ k, 0 < hazard k) : 0 < ∑ j, hazard j :=
  Finset.sum_pos (fun k _ => h k) Finset.univ_nonempty

open Classical in
lemma sum_cause (c : Option ι) (f : ι → ℝ) : (∑ k, if c = some k then f k else 0) = c.elim 0 f := by
  cases c <;> simp

open Classical in
lemma CauseRow.log_chance [Nonempty ι] {r : CauseRow ι} (hr : r.Legal) {hazard : ι → ℝ} (h : ∀ k, 0 < hazard k) :
    log (r.chance hazard)
      = (∑ k, if r.cause = some k then log (hazard k / ∑ j, hazard j) else 0) + r.part (∑ j, hazard j) := by
  have hL := total_hazard_pos h
  rw [sum_cause]
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, hn, hk⟩ := hr
  cases known with
  | still => simp [CauseRow.chance, CauseRow.cause, CauseRow.part]
  | left k =>
    simp only [CauseRow.chance, CauseRow.cause, CauseRow.part, Option.elim]
    rw [log_mul (h k).ne' (exp_pos _).ne', log_exp, log_div (h k).ne' hL.ne']
    ring
  | leftWithin k w =>
    have hw : 0 < w := hk
    simp only [CauseRow.chance, CauseRow.cause, CauseRow.part, Option.elim]
    rw [within_eq hL, log_mul (div_pos (h k) hL).ne' (mul_pos (exp_pos _) (one_sub_exp_pos hL hw)).ne',
      log_mul (exp_pos _).ne' (one_sub_exp_pos hL hw).ne', log_exp]
    ring
  | leftUnknown w =>
    have hw : 0 < w := hk
    simp only [CauseRow.chance, CauseRow.cause, CauseRow.part, Option.elim]
    rw [log_mul (exp_pos _).ne' (one_sub_exp_pos hL hw).ne', log_exp]
    ring

/-- The log-likelihood is a function of the shares and one of the total. -/
lemma logLik_eq [Nonempty ι] {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) {hazard : ι → ℝ} (h : ∀ k, 0 < hazard k) :
    logLik row hazard
      = ∑ k, leftWeight row k * log (hazard k / ∑ j, hazard j) + ofTotal row (∑ j, hazard j) := by
  classical
  simp only [logLik, ofTotal, leftWeight]
  rw [Finset.sum_congr rfl fun i _ => by rw [CauseRow.log_chance (hr i) h, mul_add], Finset.sum_add_distrib]
  congr 1
  simp_rw [Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => ?_
  split_ifs <;> simp

/-! ## The function of the total -/

lemma concave_log_window {w : ℝ} (hw : 0 < w) :
    StrictConcaveOn ℝ (Ioi 0) fun L : ℝ => log (1 - exp (-(L * w))) := by
  refine ⟨convex_Ioi 0, fun x hx y hy hxy a b ha hb hab => ?_⟩
  have hx' := one_sub_exp_pos hx hw
  have hy' := one_sub_exp_pos hy hw
  have hne : -(x * w) ≠ -(y * w) := fun h => hxy (mul_right_cancel₀ hw.ne' (neg_injective h))
  have h1 := strictConvexOn_exp.2 (mem_univ (-(x * w))) (mem_univ (-(y * w))) hne ha hb hab
  have h2 : a * log (1 - exp (-(x * w))) + b * log (1 - exp (-(y * w)))
      ≤ log (a * (1 - exp (-(x * w))) + b * (1 - exp (-(y * w)))) :=
    strictConcaveOn_log_Ioi.concaveOn.2 hx' hy' ha.le hb.le hab
  have e : -((a * x + b * y) * w) = a * -(x * w) + b * -(y * w) := by ring
  simp only [smul_eq_mul] at h1 ⊢
  rw [e]
  refine lt_of_le_of_lt h2 (log_lt_log (add_pos (mul_pos ha hx') (mul_pos hb hy')) ?_)
  linear_combination h1 + hab

lemma CauseRow.part_concave (r : CauseRow ι) (hr : r.Legal) : ConcaveOn ℝ (Ioi 0) r.part := by
  have hl : ConcaveOn ℝ (Ioi (0 : ℝ)) fun L => -(L * r.T) :=
    ⟨convex_Ioi 0, fun x _ y _ a b _ _ _ => by simp only [smul_eq_mul]; apply le_of_eq; ring⟩
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, hn, hk⟩ := hr
  cases known with
  | still => exact hl
  | left k =>
    refine (strictConcaveOn_log_Ioi.concaveOn.add hl).congr fun L _ => ?_
    simp [CauseRow.part, sub_eq_add_neg]
  | leftWithin k w =>
    refine ((concave_log_window hk).concaveOn.add hl).congr fun L _ => ?_
    simp [CauseRow.part, sub_eq_add_neg]
  | leftUnknown w =>
    refine ((concave_log_window hk).concaveOn.add hl).congr fun L _ => ?_
    simp [CauseRow.part, sub_eq_add_neg]

lemma CauseRow.part_strict (r : CauseRow ι) (hr : r.Legal) (h : r.known ≠ .still) : StrictConcaveOn ℝ (Ioi 0) r.part := by
  have hl : ConcaveOn ℝ (Ioi (0 : ℝ)) fun L => -(L * r.T) :=
    ⟨convex_Ioi 0, fun x _ y _ a b _ _ _ => by simp only [smul_eq_mul]; apply le_of_eq; ring⟩
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, hn, hk⟩ := hr
  cases known with
  | still => exact absurd rfl h
  | left k =>
    refine (strictConcaveOn_log_Ioi.add_concaveOn hl).congr fun L _ => ?_
    simp [CauseRow.part, sub_eq_add_neg]
  | leftWithin k w =>
    refine ((concave_log_window hk).add_concaveOn hl).congr fun L _ => ?_
    simp [CauseRow.part, sub_eq_add_neg]
  | leftUnknown w =>
    refine ((concave_log_window hk).add_concaveOn hl).congr fun L _ => ?_
    simp [CauseRow.part, sub_eq_add_neg]

/-- `g` is strictly concave where some unit left. -/
lemma ofTotal_strict {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) (h : ∃ i, (row i).known ≠ .still) :
    StrictConcaveOn ℝ (Ioi 0) (ofTotal row) := by
  obtain ⟨i₀, hi₀⟩ := h
  refine ⟨convex_Ioi 0, fun x hx y hy hxy a b ha hb hab => ?_⟩
  simp only [ofTotal, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_lt_sum (fun i _ => ?_) ⟨i₀, Finset.mem_univ _, ?_⟩
  · have := ((row i).part_concave (hr i)).2 hx hy ha.le hb.le hab
    simp only [smul_eq_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left this (hr i).2.1.le]
  · have := ((row i₀).part_strict (hr i₀) hi₀).2 hx hy hxy ha hb hab
    simp only [smul_eq_mul] at this
    nlinarith [mul_lt_mul_of_pos_left this (hr i₀).2.1]

lemma CauseRow.part_diff (r : CauseRow ι) (hr : r.Legal) {L : ℝ} (hL : 0 < L) : DifferentiableAt ℝ r.part L := by
  have hw : ∀ w : ℝ, 0 < w → DifferentiableAt ℝ (fun L : ℝ => log (1 - exp (-(L * w)))) L := fun w hw =>
    DifferentiableAt.log (by fun_prop) (one_sub_exp_pos hL hw).ne'
  have hl : DifferentiableAt ℝ (fun L : ℝ => L * r.T) L := by fun_prop
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, hn, hk⟩ := hr
  cases known with
  | still => exact hl.neg
  | left k => exact (differentiableAt_log hL.ne').sub hl
  | leftWithin k w => exact (hw w hk).sub hl
  | leftUnknown w => exact (hw w hk).sub hl

lemma ofTotal_diff {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) {L : ℝ} (hL : 0 < L) :
    DifferentiableAt ℝ (ofTotal row) L :=
  DifferentiableAt.fun_sum fun i _ => ((row i).part_diff (hr i) hL).const_mul _

/-- Up to a total of 1 no row's part is above 0. -/
lemma CauseRow.part_nonpos (r : CauseRow ι) (hr : r.Legal) {L : ℝ} (hL : 0 < L) (h1 : L ≤ 1) : r.part L ≤ 0 := by
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, hn, hk⟩ := hr
  have hLT : 0 ≤ L * T := mul_nonneg hL.le hT
  have hw : ∀ w : ℝ, 0 < w → log (1 - exp (-(L * w))) ≤ 0 := fun w hw =>
    log_nonpos (one_sub_exp_pos hL hw).le (by linarith [exp_pos (-(L * w))])
  cases known with
  | still => simpa [CauseRow.part] using hLT
  | left k => simp only [CauseRow.part]; linarith [log_nonpos hL.le h1]
  | leftWithin k w => simp only [CauseRow.part]; linarith [hw w hk]
  | leftUnknown w => simp only [CauseRow.part]; linarith [hw w hk]

/-- From a total of 1 on each part is at most `log L - L T`. -/
lemma CauseRow.part_le (r : CauseRow ι) (hr : r.Legal) {L : ℝ} (h1 : 1 ≤ L) : r.part L ≤ log L - L * r.T := by
  have hL : 0 < L := by linarith
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, hn, hk⟩ := hr
  have h0 := log_nonneg h1
  have hw : ∀ w : ℝ, 0 < w → log (1 - exp (-(L * w))) ≤ 0 := fun w hw =>
    log_nonpos (one_sub_exp_pos hL hw).le (by linarith [exp_pos (-(L * w))])
  cases known with
  | still => simp only [CauseRow.part]; linarith
  | left k => exact le_rfl
  | leftWithin k w => simp only [CauseRow.part]; linarith [hw w hk]
  | leftUnknown w => simp only [CauseRow.part]; linarith [hw w hk]

/-- The part of a unit that left goes to `-∞` with the total. -/
lemma CauseRow.part_atBot (r : CauseRow ι) (hr : r.Legal) (h : r.known ≠ .still) : Tendsto r.part (𝓝[>] 0) atBot := by
  have hl : Tendsto (fun L : ℝ => -(L * r.T)) (𝓝[>] 0) (𝓝 0) := by
    have : Continuous fun L : ℝ => -(L * r.T) := by fun_prop
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  have hw : ∀ w : ℝ, 0 < w → Tendsto (fun L : ℝ => log (1 - exp (-(L * w)))) (𝓝[>] 0) atBot := fun w hw => by
    refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩)
    · have : Continuous fun L : ℝ => 1 - exp (-(L * w)) := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with L hL using one_sub_exp_pos hL hw
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, hn, hk⟩ := hr
  cases known with
  | still => exact absurd rfl h
  | left k =>
    refine (tendsto_log_nhdsGT_zero.atBot_add hl).congr fun L => ?_
    simp [CauseRow.part, sub_eq_add_neg]
  | leftWithin k w =>
    refine ((hw w hk).atBot_add hl).congr fun L => ?_
    simp [CauseRow.part, sub_eq_add_neg]
  | leftUnknown w =>
    refine ((hw w hk).atBot_add hl).congr fun L => ?_
    simp [CauseRow.part, sub_eq_add_neg]

lemma ofTotal_zero {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) (h : ∃ i, (row i).known ≠ .still) :
    Tendsto (ofTotal row) (𝓝[>] 0) atBot := by
  obtain ⟨i₀, hi₀⟩ := h
  refine tendsto_atBot_mono' _ ?_ (((row i₀).part_atBot (hr i₀) hi₀).const_mul_atBot (hr i₀).2.1)
  have h1 : ∀ᶠ L : ℝ in 𝓝[>] 0, L < 1 := nhdsWithin_le_nhds (Iio_mem_nhds one_pos)
  filter_upwards [self_mem_nhdsWithin, h1] with L hL h1
  classical
  rw [ofTotal, ← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
  have := Finset.sum_nonpos (s := Finset.univ.erase i₀) (f := fun i => (row i).n * (row i).part L) fun i _ =>
    mul_nonpos_of_nonneg_of_nonpos (hr i).2.1.le ((row i).part_nonpos (hr i) hL h1.le)
  linarith

lemma ofTotal_top {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) (h : 0 < ∑ i, (row i).n * (row i).T) :
    Tendsto (ofTotal row) atTop atBot := by
  set S := ∑ i, (row i).n * (row i).T
  set N := ∑ i, (row i).n
  have h1 : ∀ L : ℝ, 1 ≤ L → ofTotal row L ≤ N * log L - L * S := fun L hL => by
    have : N * log L - L * S = ∑ i, (row i).n * (log L - L * (row i).T) := by
      simp only [N, S, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ((row i).part_le (hr i) hL) (hr i).2.1.le
  have h2 : Tendsto (fun L : ℝ => N * log L - L * S) atTop atBot := by
    have hlog : Tendsto (fun L : ℝ => N * (log L / L) - S) atTop (𝓝 (N * 0 - S)) := by
      have := (isLittleO_log_id_atTop.tendsto_div_nhds_zero : Tendsto (fun x => log x / id x) atTop (𝓝 0))
      exact (this.const_mul N).sub_const S
    have := tendsto_id.atTop_mul_neg (by linarith : N * 0 - S < 0) hlog
    refine this.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with L hL
    simp only [id]
    field_simp
  exact tendsto_atBot_mono' _ (by filter_upwards [eventually_ge_atTop 1] with L hL using h1 L hL) h2

/-- A continuous function on `(0, ∞)` that goes to `-∞` at both ends has a highest point. -/
lemma exists_highest {f : ℝ → ℝ} (hc : ContinuousOn f (Ioi 0)) (h0 : Tendsto f (𝓝[>] 0) atBot)
    (h1 : Tendsto f atTop atBot) : ∃ x, 0 < x ∧ ∀ y, 0 < y → f y ≤ f x := by
  obtain ⟨a, ha, ha'⟩ : ∃ a : ℝ, 0 < a ∧ ∀ y, 0 < y → y < a → f y ≤ f 1 := by
    have := h0.eventually (eventually_le_atBot (f 1))
    rw [eventually_nhdsWithin_iff, Metric.eventually_nhds_iff] at this
    obtain ⟨a, ha, h⟩ := this
    exact ⟨a, ha, fun y hy hya => h (by rw [Real.dist_eq, sub_zero, abs_of_pos hy]; exact hya) hy⟩
  obtain ⟨b, hb⟩ := eventually_atTop.mp (h1.eventually (eventually_le_atBot (f 1)))
  have hne : (1 : ℝ) ∈ Icc (min a 1) (max b 1) := ⟨min_le_right _ _, le_max_right _ _⟩
  have hm : 0 < min a 1 := lt_min ha one_pos
  obtain ⟨x, hx, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨1, hne⟩
    (hc.mono fun y (hy : y ∈ Icc (min a 1) (max b 1)) => lt_of_lt_of_le hm hy.1)
  refine ⟨x, lt_of_lt_of_le hm hx.1, fun y hy => ?_⟩
  by_cases h : y ∈ Icc (min a 1) (max b 1)
  · exact hmax h
  · refine le_trans ?_ (hmax hne)
    rw [mem_Icc, not_and_or, not_le, not_le] at h
    rcases h with h | h
    · exact ha' y hy (lt_of_lt_of_le h (min_le_left _ _))
    · exact hb y (le_trans (le_max_left _ _) h.le)

/-- A function that lies above its chord from 0 to 1, with the slope 0 at 0, is not higher at 1. -/
lemma le_of_zero_slope {f : ℝ → ℝ} (hz : HasDerivAt f 0 0)
    (h : ∀ t ∈ Ioo (0 : ℝ) 1, (1 - t) * f 0 + t * f 1 ≤ f t) : f 1 ≤ f 0 := by
  have h1 := hz.tendsto_slope_zero_right
  have h2 : Tendsto (fun t : ℝ => t⁻¹ • (f (0 + t) - f 0) + f 0) (𝓝[>] 0) (𝓝 (f 0)) := by
    simpa using h1.add_const (f 0)
  refine ge_of_tendsto h2 ?_
  · have : ∀ᶠ t : ℝ in 𝓝[>] 0, t < 1 := nhdsWithin_le_nhds (Iio_mem_nhds one_pos)
    filter_upwards [self_mem_nhdsWithin, this] with t ht ht1
    have ht : 0 < t := ht
    have := h t ⟨ht, ht1⟩
    rw [zero_add, smul_eq_mul, ← sub_le_iff_le_add, inv_mul_eq_div, le_div_iff₀ ht]
    linarith

/-! ## Theorem 1 -/

lemma shares_sum [Nonempty ι] {hazard : ι → ℝ} (h : ∀ k, 0 < hazard k) :
    ∑ k, hazard k / ∑ j, hazard j = 1 := by
  rw [← Finset.sum_div, div_self (total_hazard_pos h).ne']

lemma leftWeight_pos {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) (hD : ∀ k, ∃ i, (row i).cause = some k) (k : ι) :
    0 < leftWeight row k := by
  classical
  obtain ⟨i, hi⟩ := hD k
  refine Finset.sum_pos' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
  · split_ifs
    · exact (hr j).2.1.le
    · exact le_rfl
  · rw [ite_eq_left hi]; exact (hr i).2.1

/-- No hazards are more likely than those with the shares `D_k / D` and a highest total. -/
lemma logLik_le [Nonempty ι] {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) (hD : ∀ k, ∃ i, (row i).cause = some k)
    {M : ℝ} (hM : ∀ L, 0 < L → ofTotal row L ≤ M) {hazard : ι → ℝ} (h : ∀ k, 0 < hazard k) :
    logLik row hazard ≤ ∑ k, leftWeight row k * log (leftWeight row k / ∑ j, leftWeight row j) + M := by
  rw [logLik_eq hr h]
  exact add_le_add (multistate_shares_best (leftWeight_pos hr hD) (fun k => div_pos (h k) (total_hazard_pos h))
    (shares_sum h)).1 (hM _ (total_hazard_pos h))

/-- The hazards with a given total and the shares `D_k / D` have those. -/
lemma logLik_at [Nonempty ι] {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) (hD : ∀ k, ∃ i, (row i).cause = some k)
    {L : ℝ} (hL : 0 < L) :
    logLik row (fun k => L * (leftWeight row k / ∑ j, leftWeight row j))
      = ∑ k, leftWeight row k * log (leftWeight row k / ∑ j, leftWeight row j) + ofTotal row L := by
  have hw := leftWeight_pos hr hD
  have hS := total_hazard_pos hw
  have h1 : ∑ k, L * (leftWeight row k / ∑ j, leftWeight row j) = L := by
    rw [← Finset.mul_sum, shares_sum hw, mul_one]
  rw [logLik_eq hr fun k => mul_pos hL (div_pos (hw k) hS), h1]
  congr 1
  exact Finset.sum_congr rfl fun k _ => by rw [mul_div_cancel_left₀ _ hL.ne']

/-- **Theorem 1** of multistate.rst, when there is a best answer: every cause has a unit known to have left by it. There are best
hazards exactly if some unit is known to have stayed for some time, `∑ n T > 0`. -/
theorem causes_constant_best_iff [Nonempty ι] {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal)
    (hD : ∀ k, ∃ i, (row i).cause = some k) :
    (∃ hazard, IsBest row hazard) ↔ 0 < ∑ i, (row i).n * (row i).T := by
  have hw := leftWeight_pos hr hD
  have hsome : ∃ i, (row i).known ≠ .still := by
    obtain ⟨i, hi⟩ := hD (Classical.arbitrary ι)
    exact ⟨i, fun h => by simp [CauseRow.cause, h] at hi⟩
  constructor
  · rintro ⟨hazard, h, hbest⟩
    by_contra hS
    have hz : ∀ i, (row i).T = 0 := fun i => by
      have hn : ∀ i ∈ Finset.univ, 0 ≤ (row i).n * (row i).T := fun i _ => mul_nonneg (hr i).2.1.le (hr i).1
      have := (Finset.sum_eq_zero_iff_of_nonneg hn).mp (le_antisymm (not_lt.mp hS) (Finset.sum_nonneg hn)) i
        (Finset.mem_univ i)
      exact (mul_eq_zero.mp this).resolve_left (hr i).2.1.ne'
    set L := ∑ j, hazard j
    have hL : 0 < L := total_hazard_pos h
    have h2 := hbest (fun k => 2 * hazard k) fun k => by have := h k; positivity
    have e1 : ∑ k, 2 * hazard k = 2 * L := by rw [← Finset.mul_sum]
    rw [logLik_eq hr h, logLik_eq hr fun k => by have := h k; positivity, e1] at h2
    have e2 : ∀ k, 2 * hazard k / (2 * L) = hazard k / L := fun k => mul_div_mul_left _ _ two_ne_zero
    simp only [e2] at h2
    have h3 : ofTotal row L < ofTotal row (2 * L) := by
      have hp : ∀ i, (row i).part L ≤ (row i).part (2 * L) ∧
          ((row i).known ≠ .still → (row i).part L < (row i).part (2 * L)) := fun i => by
        have hTi := hz i
        have hk := (hr i).2.2
        have hwin : ∀ w : ℝ, 0 < w → log (1 - exp (-(L * w))) < log (1 - exp (-(2 * L * w))) := fun w hw => by
          refine log_lt_log (one_sub_exp_pos hL hw) ?_
          have : exp (-(2 * L * w)) < exp (-(L * w)) := exp_lt_exp.mpr (by nlinarith [mul_pos hL hw])
          linarith
        have hlog : log L < log (2 * L) := log_lt_log hL (by linarith)
        generalize row i = r at hTi hk
        obtain ⟨T, known, n⟩ := r
        cases known <;> simp only [CauseRow.part] at * <;> subst hTi <;> simp
        · exact ⟨hlog.le, hlog⟩
        · exact ⟨(hwin _ hk).le, hwin _ hk⟩
        · exact ⟨(hwin _ hk).le, hwin _ hk⟩
      obtain ⟨i₀, hi₀⟩ := hsome
      exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (hp i).1 (hr i).2.1.le)
        ⟨i₀, Finset.mem_univ _, mul_lt_mul_of_pos_left ((hp i₀).2 hi₀) (hr i₀).2.1⟩
    linarith
  · intro hS
    obtain ⟨L, hL, hmax⟩ := exists_highest
      (fun L hL => (ofTotal_diff hr hL).continuousAt.continuousWithinAt) (ofTotal_zero hr hsome) (ofTotal_top hr hS)
    refine ⟨fun k => L * (leftWeight row k / ∑ j, leftWeight row j),
      fun k => mul_pos hL (div_pos (hw k) (total_hazard_pos hw)), fun other ho => ?_⟩
    rw [logLik_at hr hD hL]
    exact logLik_le hr hD hmax ho

/-- The log-likelihood has a slope in every direction. -/
lemma logLik_diff [Nonempty ι] {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) {hazard : ι → ℝ} (h : ∀ k, 0 < hazard k) :
    DifferentiableAt ℝ (logLik row) hazard := by
  have hL := total_hazard_pos h
  have hnear : ∀ᶠ g : ι → ℝ in 𝓝 hazard, ∀ k, 0 < g k :=
    eventually_all.mpr fun k => (continuous_apply k).continuousAt.eventually (lt_mem_nhds (h k))
  have he : logLik row =ᶠ[𝓝 hazard] fun g => ∑ k, leftWeight row k * log (g k / ∑ j, g j) + ofTotal row (∑ j, g j) := by
    filter_upwards [hnear] with g hg using logLik_eq hr hg
  rw [he.differentiableAt_iff]
  have hs : DifferentiableAt ℝ (fun g : ι → ℝ => ∑ j, g j) hazard := by fun_prop
  refine DifferentiableAt.add (DifferentiableAt.fun_sum fun k _ => DifferentiableAt.const_mul ?_ _) ?_
  · refine DifferentiableAt.log ?_ (div_pos (h k) hL).ne'
    simp only [div_eq_mul_inv]
    exact (differentiableAt_apply k hazard).mul ((differentiableAt_inv hL.ne').comp hazard hs)
  · exact (ofTotal_diff hr hL).comp hazard hs

/-- **Theorem 1** of multistate.rst, one point of zero slope. Where some unit is known to have stayed for some time there is one point,
the best answer, at which the slope of the log-likelihood is zero in every hazard. -/
theorem causes_one_zero_slope [Nonempty ι] {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal)
    (hD : ∀ k, ∃ i, (row i).cause = some k) (hS : 0 < ∑ i, (row i).n * (row i).T) :
    ∃ best, IsBest row best ∧ HasFDerivAt (logLik row) (0 : (ι → ℝ) →L[ℝ] ℝ) best ∧
      ∀ hazard, (∀ k, 0 < hazard k) → HasFDerivAt (logLik row) (0 : (ι → ℝ) →L[ℝ] ℝ) hazard → hazard = best := by
  obtain ⟨best, hb⟩ := (causes_constant_best_iff hr hD).mpr hS
  have hsome : ∃ i, (row i).known ≠ .still := by
    obtain ⟨i, hi⟩ := hD (Classical.arbitrary ι)
    exact ⟨i, fun h => by simp [CauseRow.cause, h] at hi⟩
  have hslope : HasFDerivAt (logLik row) (0 : (ι → ℝ) →L[ℝ] ℝ) best := by
    have hd := (logLik_diff hr hb.1).hasFDerivAt
    have hmax : IsLocalMax (logLik row) best := by
      have : ∀ᶠ g : ι → ℝ in 𝓝 best, ∀ k, 0 < g k :=
        eventually_all.mpr fun k => (continuous_apply k).continuousAt.eventually (lt_mem_nhds (hb.1 k))
      filter_upwards [this] with g hg using hb.2 g hg
    rwa [hmax.fderiv_eq_zero] at hd
  refine ⟨best, hb, hslope, fun hazard h hz => ?_⟩
  by_contra hne
  -- the way from `hazard` to `best` along which the shares and the total are linear
  set A := ∑ j, hazard j
  set B := ∑ j, best j
  have hA : 0 < A := total_hazard_pos h
  have hB : 0 < B := total_hazard_pos hb.1
  set c : ℝ → ι → ℝ := fun t k => ((1 - t) * A + t * B) * ((1 - t) * (hazard k / A) + t * (best k / B))
  set f : ℝ → ℝ := fun t => logLik row (c t)
  have hsum : ∀ t, ∑ k, c t k = (1 - t) * A + t * B := fun t => by
    simp only [c]
    rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, shares_sum h, shares_sum hb.1]
    ring
  have hT : ∀ t ∈ Icc (0 : ℝ) 1, 0 < (1 - t) * A + t * B := fun t ht => by
    rcases eq_or_lt_of_le ht.1 with h0 | h0
    · rw [← h0]; simpa using hA
    · nlinarith [mul_nonneg (sub_nonneg.mpr ht.2) hA.le, mul_pos h0 hB]
  have hP : ∀ t ∈ Icc (0 : ℝ) 1, ∀ k, 0 < (1 - t) * (hazard k / A) + t * (best k / B) := fun t ht k => by
    have h1 := div_pos (h k) hA
    have h2 := div_pos (hb.1 k) hB
    rcases eq_or_lt_of_le ht.1 with h0 | h0
    · rw [← h0]; simpa using h1
    · nlinarith [mul_nonneg (sub_nonneg.mpr ht.2) h1.le, mul_pos h0 h2]
  have hc : ∀ t ∈ Icc (0 : ℝ) 1, ∀ k, 0 < c t k := fun t ht k => mul_pos (hT t ht) (hP t ht k)
  have hf : ∀ t ∈ Icc (0 : ℝ) 1, f t = ∑ k, leftWeight row k * log ((1 - t) * (hazard k / A) + t * (best k / B))
      + ofTotal row ((1 - t) * A + t * B) := fun t ht => by
    simp only [f]
    rw [logLik_eq hr (hc t ht), hsum]
    congr 1
    exact Finset.sum_congr rfl fun k _ => by simp only [c]; rw [mul_div_cancel_left₀ _ (hT t ht).ne']
  have c0 : c 0 = hazard := by ext k; simp only [c]; field_simp; ring
  have c1 : c 1 = best := by ext k; simp only [c]; field_simp; ring
  have m0 : (0 : ℝ) ∈ Icc (0 : ℝ) 1 := left_mem_Icc.mpr zero_le_one
  have m1 : (1 : ℝ) ∈ Icc (0 : ℝ) 1 := right_mem_Icc.mpr zero_le_one
  -- `f` is concave, and strictly above its chord at a point between
  have hconc : ∀ t ∈ Ioo (0 : ℝ) 1, (1 - t) * f 0 + t * f 1 < f t := fun t ht => by
    have ht' : t ∈ Icc (0 : ℝ) 1 := Ioo_subset_Icc_self ht
    have hw := leftWeight_pos hr hD
    rw [hf t ht', hf 0 m0, hf 1 m1]
    simp only [sub_zero, one_mul, zero_mul, add_zero, sub_self, zero_add]
    have hg := (ofTotal_strict hr hsome).concaveOn.2 (mem_Ioi.mpr hA) (mem_Ioi.mpr hB) (sub_nonneg.mpr ht'.2) ht'.1
      (by ring : 1 - t + t = 1)
    have hl : ∀ k, (1 - t) * log (hazard k / A) + t * log (best k / B)
        ≤ log ((1 - t) * (hazard k / A) + t * (best k / B)) := fun k =>
      strictConcaveOn_log_Ioi.concaveOn.2 (div_pos (h k) hA) (div_pos (hb.1 k) hB) (sub_nonneg.mpr ht'.2) ht'.1
        (by ring : 1 - t + t = 1)
    simp only [smul_eq_mul] at hg
    have hs : (1 - t) * ∑ k, leftWeight row k * log (hazard k / A) + t * ∑ k, leftWeight row k * log (best k / B)
        ≤ ∑ k, leftWeight row k * log ((1 - t) * (hazard k / A) + t * (best k / B)) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun k _ => by nlinarith [mul_le_mul_of_nonneg_left (hl k) (hw k).le]
    by_cases hAB : A = B
    · have : ∃ k, hazard k / A ≠ best k / B := by
        by_contra hall
        push Not at hall
        exact hne (funext fun k => by
          have := hall k
          rw [hAB] at this
          exact (div_left_inj₀ hB.ne').mp this)
      obtain ⟨k₀, hk₀⟩ := this
      have hl' : (1 - t) * log (hazard k₀ / A) + t * log (best k₀ / B)
          < log ((1 - t) * (hazard k₀ / A) + t * (best k₀ / B)) :=
        strictConcaveOn_log_Ioi.2 (div_pos (h k₀) hA) (div_pos (hb.1 k₀) hB) hk₀ (sub_pos.mpr ht.2) ht.1
          (by ring : 1 - t + t = 1)
      have hs' : (1 - t) * ∑ k, leftWeight row k * log (hazard k / A) + t * ∑ k, leftWeight row k * log (best k / B)
          < ∑ k, leftWeight row k * log ((1 - t) * (hazard k / A) + t * (best k / B)) := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        exact Finset.sum_lt_sum (fun k _ => by nlinarith [mul_le_mul_of_nonneg_left (hl k) (hw k).le])
          ⟨k₀, Finset.mem_univ _, by nlinarith [mul_lt_mul_of_pos_left hl' (hw k₀)]⟩
      linarith
    · have hg' := (ofTotal_strict hr hsome).2 (mem_Ioi.mpr hA) (mem_Ioi.mpr hB) hAB (sub_pos.mpr ht.2) ht.1
        (by ring : 1 - t + t = 1)
      simp only [smul_eq_mul] at hg'
      linarith
  -- its slope at 0 is 0, and it is not lower at 1
  have hc' : DifferentiableAt ℝ c 0 := by
    refine differentiableAt_pi.mpr fun k => ?_
    simp only [c]
    fun_prop
  have hz' : HasDerivAt f 0 0 := by
    have hz0 : HasFDerivAt (logLik row) (0 : (ι → ℝ) →L[ℝ] ℝ) (c 0) := by rw [c0]; exact hz
    exact (hz0.comp_hasDerivAt (0 : ℝ) hc'.hasDerivAt).congr_deriv (by simp)
  have h01 : f 0 ≤ f 1 := by simp only [f, c0, c1]; exact hb.2 hazard h
  rcases eq_or_lt_of_le h01 with h01 | h01
  · -- both would be best, and a point between them is higher
    have hhalf := hconc (1 / 2) ⟨by norm_num, by norm_num⟩
    have := hb.2 (c (1 / 2)) (hc _ ⟨by norm_num, by norm_num⟩)
    simp only [f, c1] at hhalf h01 this
    linarith
  · exact absurd h01 (not_lt.mpr (le_of_zero_slope hz' fun t ht => (hconc t ht).le))

/-- **Theorem 2** of multistate.rst. At the hazards `hazard` of a fit let `r_k = π_k D / D_k - 1`. With `M` at least the highest value of `g`,
the log-likelihood is nowhere higher than at the fit by more than `∑ D_k (r_k - log (1 + r_k)) + M - g(Λ)`. -/
theorem causes_ceiling [Nonempty ι] {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) (hD : ∀ k, ∃ i, (row i).cause = some k)
    {M : ℝ} (hM : ∀ L, 0 < L → ofTotal row L ≤ M) {hazard : ι → ℝ} (h : ∀ k, 0 < hazard k)
    {other : ι → ℝ} (ho : ∀ k, 0 < other k) :
    logLik row other ≤ logLik row hazard
      + ∑ k, leftWeight row k * (((hazard k / ∑ j, hazard j) / (leftWeight row k / ∑ j, leftWeight row j) - 1)
          - log (1 + ((hazard k / ∑ j, hazard j) / (leftWeight row k / ∑ j, leftWeight row j) - 1)))
      + (M - ofTotal row (∑ j, hazard j)) := by
  have h1 := logLik_le hr hD hM ho
  have h2 := multistate_shares_difference (leftWeight_pos hr hD) (fun k => div_pos (h k) (total_hazard_pos h))
    (shares_sum h)
  rw [← h2, logLik_eq hr h]
  linarith

end Surpyval.MultistateCauses

#print axioms Surpyval.MultistateCauses.causes_constant_best_iff
#print axioms Surpyval.MultistateCauses.causes_one_zero_slope
#print axioms Surpyval.MultistateCauses.causes_ceiling
