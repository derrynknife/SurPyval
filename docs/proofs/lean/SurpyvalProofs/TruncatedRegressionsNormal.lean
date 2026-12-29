import SurpyvalProofs.TruncatedRegressionsRows

/-!
# The normal law: what a row is made of, and Lemma 10

Of `docs/proofs/truncated_regressions.rst`. The coordinates are `q = b²` and `μ = b x'k`, in which the density of `v` is in proportion to `e^(-(q v²/2 + μ v))`. `whole A B (μ, q)` is the integral of that over the ages between `A` and `B`, either of
which may be infinite, and `logWhole` its log, `I_AB` of the page. It is there where the integral is (`There A B`): at every `q > 0`, and at `q = 0` on a stretch with two finite ends, or where the density falls towards the open end.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

/-! ## The integral -/

/-- The ages between two ends. -/
def ages (A B : EReal) : Set ℝ := {v | A < v ∧ (v : EReal) < B}

/-- `-(q v²/2 + μ v)`, linear in `θ = (μ, q)`. -/
noncomputable def expo (θ : ℝ × ℝ) (v : ℝ) : ℝ := -(θ.2 * v ^ 2 / 2 + θ.1 * v)

/-- The integral of `e^(-(q v²/2 + μ v))` over the ages. -/
noncomputable def whole (A B : EReal) (θ : ℝ × ℝ) : ℝ := ∫ v in ages A B, exp (expo θ v)

/-- `I_AB` of the page. -/
noncomputable def logWhole (A B : EReal) (θ : ℝ × ℝ) : ℝ := log (whole A B θ)

/-- Where the integral is finite. -/
def There (A B : EReal) : Set (ℝ × ℝ) := {θ | IntegrableOn (fun v => exp (expo θ v)) (ages A B)}

variable {A B : EReal}

lemma isOpen_ages (A B : EReal) : IsOpen (ages A B) :=
  (isOpen_lt continuous_const continuous_coe_real_ereal).inter (isOpen_lt continuous_coe_real_ereal continuous_const)

lemma measurable_ages (A B : EReal) : MeasurableSet (ages A B) := (isOpen_ages A B).measurableSet

lemma ages_nonempty (hAB : A < B) : (ages A B).Nonempty := by
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 hAB
  exact ⟨x, h1, h2⟩

lemma expo_continuous (θ : ℝ × ℝ) : Continuous (expo θ) := by unfold expo; fun_prop

lemma expo_line (θ d : ℝ × ℝ) (t v : ℝ) : expo (θ + t • d) v = expo θ v + t * expo d v := by
  simp only [expo, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

lemma expo_mix (θ θ' : ℝ × ℝ) (a b v : ℝ) : expo (a • θ + b • θ') v = a * expo θ v + b * expo θ' v := by
  simp only [expo, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

/-- A part of the ages that is open and not empty has an integral above 0. -/
lemma part_pos {S : Set ℝ} (hS : IsOpen S) (hne : S.Nonempty) {f : ℝ → ℝ} (hf : ∀ v, 0 < f v) (hi : IntegrableOn f S) : 0 < ∫ v in S, f v := by
  refine (setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun v => (hf v).le) hi).2 ?_
  have : Function.support f ∩ S = S := by
    rw [inter_eq_right]; intro v _; exact (hf v).ne'
  rw [this]; exact hS.measure_pos volume hne

lemma whole_there (hAB : A < B) {θ : ℝ × ℝ} (h : θ ∈ There A B) : 0 < whole A B θ :=
  part_pos (isOpen_ages A B) (ages_nonempty hAB) (fun _ => exp_pos _) h

/-! ### Convex -/

lemma there_mix {θ θ' : ℝ × ℝ} (h : θ ∈ There A B) (h' : θ' ∈ There A B) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) : a • θ + b • θ' ∈ There A B := by
  have int : IntegrableOn (fun v => a * exp (expo θ v) + b * exp (expo θ' v)) (ages A B) := (h.const_mul a).add (h'.const_mul b)
  refine Integrable.mono' int (by exact (continuous_exp.comp (expo_continuous _)).aestronglyMeasurable) (Eventually.of_forall fun v => ?_)
  rw [Real.norm_of_nonneg (exp_pos _).le, expo_mix]
  have := convexOn_exp.2 (mem_univ (expo θ v)) (mem_univ (expo θ' v)) ha hb hab
  simpa only [smul_eq_mul] using this

/-- **Lemma 10**, convex: the log of an integral of exponentials of linear functions. -/
theorem logWhole_convex (hAB : A < B) : ConvexOn ℝ (There A B) (logWhole A B) := by
  refine ⟨fun θ h θ' h' a b ha hb hab => there_mix h h' ha hb hab, fun θ h θ' h' a b ha hb hab => ?_⟩
  have X := whole_there hAB h
  have Y := whole_there hAB h'
  have M := whole_there hAB (there_mix h h' ha hb hab)
  set c := a * logWhole A B θ + b * logWhole A B θ' with hc
  -- `e^(a x + b y) ≤ e^c (a e^x / X + b e^y / Y)`
  have pt : ∀ v, exp (expo (a • θ + b • θ') v) ≤ exp c * (a / whole A B θ * exp (expo θ v) + b / whole A B θ' * exp (expo θ' v)) := fun v => by
    have := convexOn_exp.2 (mem_univ (expo θ v - logWhole A B θ)) (mem_univ (expo θ' v - logWhole A B θ')) ha hb hab
    simp only [smul_eq_mul] at this
    rw [exp_sub, exp_sub, logWhole, logWhole, exp_log X, exp_log Y] at this
    have e : expo (a • θ + b • θ') v = c + (a * (expo θ v - log (whole A B θ)) + b * (expo θ' v - log (whole A B θ'))) := by
      rw [expo_mix, hc, logWhole, logWhole]; ring
    rw [e, exp_add]
    refine mul_le_mul_of_nonneg_left (this.trans (le_of_eq ?_)) (exp_pos c).le
    ring
  have int : IntegrableOn (fun v => a / whole A B θ * exp (expo θ v) + b / whole A B θ' * exp (expo θ' v)) (ages A B) := (h.const_mul _).add (h'.const_mul _)
  have le : whole A B (a • θ + b • θ') ≤ exp c := by
    have k := setIntegral_mono_on (there_mix h h' ha hb hab) (int.const_mul (exp c)) (measurable_ages A B) fun v _ => pt v
    refine k.trans (le_of_eq ?_)
    rw [integral_const_mul, integral_add (h.const_mul _) (h'.const_mul _), integral_const_mul, integral_const_mul]
    show exp c * (a / whole A B θ * whole A B θ + b / whole A B θ' * whole A B θ') = exp c
    rw [div_mul_cancel₀ _ X.ne', div_mul_cancel₀ _ Y.ne', hab, mul_one]
  show log _ ≤ a • logWhole A B θ + b • logWhole A B θ'
  rw [smul_eq_mul, smul_eq_mul, ← hc, log_le_iff_le_exp M]; exact le

/-! ### Closed -/

/-- **Lemma 10**, closed: the value at a point is no higher than the limit of the values along points that tend to it, also at `q = 0`. -/
theorem logWhole_closed (hAB : A < B) : LowerSemicontinuousOn (logWhole A B) (There A B) := by
  intro θ hθ y hy
  -- parts of the ages with two finite ends
  let S : ℕ → Set ℝ := fun n => ages A B ∩ Ioo (-(n : ℝ)) n
  have sub : ∀ n, S n ⊆ ages A B := fun n => inter_subset_left
  have hS : ∀ n, MeasurableSet (S n) := fun n => (measurable_ages A B).inter measurableSet_Ioo
  have mono : Monotone S := fun m n hmn v hv => ⟨hv.1, ⟨by have := hv.2.1; have : (m : ℝ) ≤ n := Nat.cast_le.2 hmn; linarith, by have := hv.2.2; have : (m : ℝ) ≤ n := Nat.cast_le.2 hmn; linarith⟩⟩
  have un : ⋃ n, S n = ages A B := by
    refine subset_antisymm (iUnion_subset sub) fun v hv => ?_
    obtain ⟨n, hn⟩ := exists_nat_gt |v|
    exact mem_iUnion.2 ⟨n, hv, by linarith [neg_abs_le v], by linarith [le_abs_self v]⟩
  have lim : Tendsto (fun n => ∫ v in S n, exp (expo θ v)) atTop (𝓝 (whole A B θ)) := by
    have := tendsto_setIntegral_of_monotone hS mono (f := fun v => exp (expo θ v)) (μ := volume) (by rw [un]; exact hθ)
    rw [un] at this; exact this
  have W := whole_there hAB hθ
  have hy' : exp y < whole A B θ := by rwa [← lt_log_iff_exp_lt W]
  obtain ⟨n, hn⟩ := (lim.eventually (lt_mem_nhds hy')).exists
  -- on one of them the integral is continuous in the parameters
  have fin : ∀ x : ℝ × ℝ, IntegrableOn (fun v => exp (expo x v)) (Ioo (-(n : ℝ)) n) := fun x =>
    ((continuous_exp.comp (expo_continuous x)).continuousOn.integrableOn_compact (isCompact_Icc (a := -(n : ℝ)) (b := n))).mono_set Ioo_subset_Icc_self
  have ct : ContinuousAt (fun x : ℝ × ℝ => ∫ v in S n, exp (expo x v)) θ := by
    -- a bound near `θ`
    let C := exp ((‖θ‖ + 1) * ((n : ℝ) ^ 2 + n))
    refine continuousAt_of_dominated (bound := fun _ => C) (Eventually.of_forall fun x => (continuous_exp.comp (expo_continuous x)).aestronglyMeasurable) ?_ ?_ ?_
    · filter_upwards [Metric.ball_mem_nhds θ one_pos] with x hx
      refine (ae_restrict_mem (hS n)).mono fun v hv => ?_
      rw [Real.norm_of_nonneg (exp_pos _).le]
      refine exp_le_exp.2 ?_
      have nx : ‖x‖ ≤ ‖θ‖ + 1 := by
        have := norm_le_norm_add_norm_sub' x θ
        have h2 : ‖x - θ‖ < 1 := by rwa [← dist_eq_norm]
        linarith
      have h1 : |x.1| ≤ ‖θ‖ + 1 := (norm_fst_le x).trans nx
      have h2 : |x.2| ≤ ‖θ‖ + 1 := (norm_snd_le x).trans nx
      have hv1 : |v| ≤ n := abs_le.2 ⟨hv.2.1.le, hv.2.2.le⟩
      have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      have a1 : |x.1 * v| ≤ (‖θ‖ + 1) * n := by rw [abs_mul]; exact mul_le_mul h1 hv1 (abs_nonneg _) (by positivity)
      have a2 : |x.2 * v ^ 2| ≤ (‖θ‖ + 1) * (n : ℝ) ^ 2 := by
        rw [abs_mul, abs_pow]; exact mul_le_mul h2 (pow_le_pow_left₀ (abs_nonneg _) hv1 2) (by positivity) (by positivity)
      have b1 := neg_abs_le (x.1 * v)
      have b2 := neg_abs_le (x.2 * v ^ 2)
      have : 0 ≤ (‖θ‖ + 1) * (n : ℝ) ^ 2 := by positivity
      simp only [expo]; linarith
    · have : IsFiniteMeasure (volume.restrict (S n)) := ⟨by
        rw [Measure.restrict_apply_univ]
        exact (measure_mono inter_subset_right).trans_lt (by rw [Real.volume_Ioo]; exact ENNReal.ofReal_lt_top)⟩
      exact integrable_const C
    · refine Eventually.of_forall fun v => ?_
      have : Continuous fun x : ℝ × ℝ => exp (expo x v) := by unfold expo; fun_prop
      exact this.continuousAt
  have ev := (ct.eventually (lt_mem_nhds hn)).filter_mono (nhdsWithin_le_nhds (s := There A B))
  filter_upwards [ev, self_mem_nhdsWithin] with x h1 h2
  have W' := whole_there hAB h2
  show y < log (whole A B x)
  rw [lt_log_iff_exp_lt W']
  exact h1.trans_le (setIntegral_mono_set h2 (Eventually.of_forall fun v => (exp_pos _).le) (Eventually.of_forall fun _ hv => sub n hv))

/-! ### The steepest slope -/

/-- Along a direction on which the exponent is bounded on the ages one stays where the integral is. -/
lemma there_move {θ d : ℝ × ℝ} (h : θ ∈ There A B) {S : ℝ} (hS : ∀ v ∈ ages A B, expo d v ≤ S) {t : ℝ} (ht : 0 ≤ t) :
    θ + t • d ∈ There A B ∧ whole A B (θ + t • d) ≤ exp (t * S) * whole A B θ := by
  have pt : ∀ v ∈ ages A B, exp (expo (θ + t • d) v) ≤ exp (t * S) * exp (expo θ v) := fun v hv => by
    rw [expo_line, ← exp_add]; exact exp_le_exp.2 (by have := mul_le_mul_of_nonneg_left (hS v hv) ht; linarith)
  have mem : θ + t • d ∈ There A B := by
    refine Integrable.mono' (h.const_mul (exp (t * S))) (continuous_exp.comp (expo_continuous _)).aestronglyMeasurable ((ae_restrict_mem (measurable_ages A B)).mono fun v hv => ?_)
    rw [Real.norm_of_nonneg (exp_pos _).le]; exact pt v hv
  refine ⟨mem, ?_⟩
  have := setIntegral_mono_on mem (h.const_mul (exp (t * S))) (measurable_ages A B) pt
  rwa [integral_const_mul] at this

/-- **Lemma 10**, the steepest slope: along `(μ, q)` it is the largest value (the least upper bound) of `-(q v²/2 + μ v)` on the ages. -/
theorem logWhole_steepest (hAB : A < B) {θ d : ℝ × ℝ} (h : θ ∈ There A B) {S : ℝ} (hS : IsLUB (expo d '' ages A B) S) :
    Tendsto (fun t : ℝ => logWhole A B (θ + t • d) / t) atTop (𝓝 S) := by
  have up : ∀ v ∈ ages A B, expo d v ≤ S := fun v hv => hS.1 ⟨v, hv, rfl⟩
  have W := whole_there hAB h
  have line : ∀ k s : ℝ, Tendsto (fun t : ℝ => (t * s + k) / t) atTop (𝓝 s) := fun k s => by
    have a : Tendsto (fun t : ℝ => k / t + s) atTop (𝓝 (0 + s)) := (tendsto_const_nhds.div_atTop tendsto_id).add_const s
    rw [zero_add] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht; field_simp; ring
  refine tendsto_order.2 ⟨fun y hy => ?_, fun y hy => ?_⟩
  · -- a part of the ages where the exponent is above some `y' > y`
    obtain ⟨y', h1, h2⟩ := exists_between hy
    obtain ⟨_, ⟨v0, hv0, rfl⟩, hv1⟩ := (lt_isLUB_iff hS).1 h2
    let P := ages A B ∩ {v | y' < expo d v}
    have oP : IsOpen P := (isOpen_ages A B).inter (isOpen_lt continuous_const (expo_continuous d))
    have iP : IntegrableOn (fun v => exp (expo θ v)) P := h.mono_set inter_subset_left
    have pP := part_pos oP ⟨v0, hv0, hv1⟩ (fun v => exp_pos (expo θ v)) iP
    set p := ∫ v in P, exp (expo θ v)
    filter_upwards [eventually_gt_atTop 0, (line (log p) y').eventually (lt_mem_nhds h1)] with t ht h3
    refine h3.trans_le (div_le_div_of_nonneg_right ?_ ht.le)
    obtain ⟨mem, -⟩ := there_move h up ht.le
    have low : exp (t * y') * p ≤ whole A B (θ + t • d) := by
      rw [← integral_const_mul]
      refine (setIntegral_mono_on (iP.const_mul _) (mem.mono_set inter_subset_left) oP.measurableSet fun v hv => ?_).trans
        (setIntegral_mono_set mem (Eventually.of_forall fun v => (exp_pos _).le) (Eventually.of_forall fun _ hv => inter_subset_left hv))
      rw [expo_line, ← exp_add]; exact exp_le_exp.2 (by have := mul_le_mul_of_nonneg_left (show y' ≤ expo d v from le_of_lt hv.2) ht.le; linarith)
    have := log_le_log (by positivity) low
    rwa [log_mul (exp_pos _).ne' pP.ne', log_exp] at this
  · filter_upwards [eventually_gt_atTop 0, (line (logWhole A B θ) S).eventually (gt_mem_nhds hy)] with t ht h3
    refine (div_le_div_of_nonneg_right ?_ ht.le).trans_lt h3
    obtain ⟨mem, le⟩ := there_move h up ht.le
    have := log_le_log (whole_there hAB mem) le
    rwa [log_mul (exp_pos _).ne' W.ne', log_exp] at this

/-! ### The gradient -/

/-- What bounds the integrand and its slopes near a place with `q0 > 0`. -/
lemma expo_bound {θ0 : ℝ × ℝ} (h0 : 0 < θ0.2) {x : ℝ × ℝ} (hx : x ∈ Metric.ball θ0 (min 1 (θ0.2 / 2))) (v : ℝ) :
    exp (expo x v) ≤ exp (2 * (|θ0.1| + 1) ^ 2 / θ0.2) * exp (-(θ0.2 / 8) * v ^ 2) := by
  rw [Metric.mem_ball, dist_eq_norm] at hx
  have h1 : |x.1 - θ0.1| < 1 := ((norm_fst_le (x - θ0)).trans_lt hx).trans_le (min_le_left _ _)
  have h2 : |x.2 - θ0.2| < θ0.2 / 2 := ((norm_snd_le (x - θ0)).trans_lt hx).trans_le (min_le_right _ _)
  have q1 : θ0.2 / 2 < x.2 := by have := (abs_lt.1 h2).1; linarith
  set C := |θ0.1| + 1
  have m1 : |x.1| ≤ C := by have := abs_sub_abs_le_abs_sub x.1 θ0.1; linarith
  have C0 : 0 ≤ C := by positivity
  rw [← exp_add]
  refine exp_le_exp.2 ?_
  have a : -(x.1 * v) ≤ C * |v| := (neg_le_abs _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_right m1 (abs_nonneg _))
  have b : θ0.2 / 2 * v ^ 2 ≤ x.2 * v ^ 2 := mul_le_mul_of_nonneg_right q1.le (sq_nonneg v)
  -- `C |v| ≤ q v²/8 + 2 C²/q`
  have k : C * |v| ≤ θ0.2 / 8 * v ^ 2 + 2 * C ^ 2 / θ0.2 := by
    have s := sq_nonneg (θ0.2 * |v| - 4 * C)
    have e : θ0.2 / 8 * v ^ 2 + 2 * C ^ 2 / θ0.2 - C * |v| = (θ0.2 * |v| - 4 * C) ^ 2 / (8 * θ0.2) := by
      field_simp; rw [← sq_abs v]; ring
    have := div_nonneg s (by positivity : 0 ≤ 8 * θ0.2)
    linarith
  unfold expo; linarith

lemma sq_gauss_integrable {c : ℝ} (hc : 0 < c) : Integrable fun v : ℝ => (1 + v ^ 2) * exp (-c * v ^ 2) := by
  have a := integrable_exp_neg_mul_sq hc
  have b := integrable_rpow_mul_exp_neg_mul_sq hc (s := 2) (by norm_num)
  refine (a.add b).congr (Eventually.of_forall fun v => ?_)
  simp only [Pi.add_apply]
  rw [show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, rpow_natCast]; ring

/-- At every `q > 0` the integral is there. -/
lemma there_of_pos {θ : ℝ × ℝ} (h : 0 < θ.2) : θ ∈ There A B := by
  have g := ((integrable_exp_neg_mul_sq (show 0 < θ.2 / 8 by positivity)).const_mul (exp (2 * (|θ.1| + 1) ^ 2 / θ.2))).integrableOn (s := ages A B)
  refine Integrable.mono' g (continuous_exp.comp (expo_continuous _)).aestronglyMeasurable (Eventually.of_forall fun v => ?_)
  rw [Real.norm_of_nonneg (exp_pos _).le]
  exact expo_bound h (Metric.mem_ball_self (lt_min one_pos (by positivity))) v

/-- The means of `v` and of `v²/2` on the ages under the density at `θ`. -/
noncomputable def meanV (A B : EReal) (θ : ℝ × ℝ) : ℝ := (∫ v in ages A B, v * exp (expo θ v)) / whole A B θ
noncomputable def meanSq (A B : EReal) (θ : ℝ × ℝ) : ℝ := (∫ v in ages A B, v ^ 2 / 2 * exp (expo θ v)) / whole A B θ

/-- `h ↦ a h₁ + b h₂`. -/
noncomputable def pair (a b : ℝ) : ℝ × ℝ →L[ℝ] ℝ := a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ

lemma pair_apply (a b : ℝ) (h : ℝ × ℝ) : pair a b h = a * h.1 + b * h.2 := by simp [pair]

/-- **Lemma 10**, the gradient, at any `q > 0`: minus the means of `(v, v²/2)`. -/
theorem logWhole_gradient (hAB : A < B) {θ : ℝ × ℝ} (h : 0 < θ.2) : HasFDerivAt (logWhole A B) (pair (-meanV A B θ) (-meanSq A B θ)) θ := by
  have W := whole_there hAB (there_of_pos (A := A) (B := B) h)
  set K := exp (2 * (|θ.1| + 1) ^ 2 / θ.2)
  have c0 : 0 < θ.2 / 8 := by positivity
  have gi : IntegrableOn (fun v : ℝ => K * ((1 + v ^ 2) * exp (-(θ.2 / 8) * v ^ 2))) (ages A B) := ((sq_gauss_integrable c0).const_mul K).integrableOn
  let F' : ℝ × ℝ → ℝ → ℝ × ℝ →L[ℝ] ℝ := fun x v => exp (expo x v) • pair (-v) (-(v ^ 2 / 2))
  have size : ∀ v : ℝ, ‖pair (-v) (-(v ^ 2 / 2))‖ ≤ 1 + v ^ 2 := fun v => by
    refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun u => ?_
    rw [pair_apply, Real.norm_eq_abs]
    have h1 := norm_fst_le u; have h2 := norm_snd_le u
    rw [Real.norm_eq_abs] at h1 h2
    have a1 : |-v * u.1| ≤ |v| * ‖u‖ := by rw [abs_mul, abs_neg]; exact mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
    have a2 : |-(v ^ 2 / 2) * u.2| ≤ v ^ 2 / 2 * ‖u‖ := by rw [abs_mul, abs_neg, abs_of_nonneg (by positivity : (0 : ℝ) ≤ v ^ 2 / 2)]; exact mul_le_mul_of_nonneg_left h2 (by positivity)
    have a3 : |v| ≤ 1 + v ^ 2 / 2 := by rw [← sq_abs v]; nlinarith [sq_nonneg (|v| - 1)]
    calc _ ≤ |v| * ‖u‖ + v ^ 2 / 2 * ‖u‖ := (abs_add_le _ _).trans (add_le_add a1 a2)
      _ ≤ _ := by have := mul_le_mul_of_nonneg_right a3 (norm_nonneg u); linarith
  have cp : Continuous fun v : ℝ => pair (-v) (-(v ^ 2 / 2)) := by unfold pair; fun_prop
  have d := hasFDerivAt_integral_of_dominated_of_fderiv_le (μ := volume.restrict (ages A B)) (F := fun x v => exp (expo x v)) (F' := F') (x₀ := θ)
    (bound := fun v => K * ((1 + v ^ 2) * exp (-(θ.2 / 8) * v ^ 2))) (Metric.ball_mem_nhds θ (lt_min one_pos (show 0 < θ.2 / 2 by positivity)))
    (Eventually.of_forall fun x => (continuous_exp.comp (expo_continuous x)).aestronglyMeasurable) (there_of_pos h)
    (((continuous_exp.comp (expo_continuous θ)).smul cp).aestronglyMeasurable)
    (Eventually.of_forall fun v x hx => by
      rw [norm_smul, Real.norm_of_nonneg (exp_pos _).le]
      calc _ ≤ (K * exp (-(θ.2 / 8) * v ^ 2)) * (1 + v ^ 2) := mul_le_mul (expo_bound h hx v) (size v) (norm_nonneg _) (by positivity)
        _ = _ := by ring) gi
    (Eventually.of_forall fun v x _ => by
      have a : HasFDerivAt (fun x : ℝ × ℝ => expo x v) (pair (-v) (-(v ^ 2 / 2))) x := by
        have e : (fun x : ℝ × ℝ => expo x v) = pair (-v) (-(v ^ 2 / 2)) := by funext x; rw [pair_apply, expo]; ring
        rw [e]; exact (pair (-v) (-(v ^ 2 / 2))).hasFDerivAt
      exact a.exp)
  -- the slope of the integral, then of its log
  have fi : Integrable (F' θ) (volume.restrict (ages A B)) := Integrable.mono' gi ((continuous_exp.comp (expo_continuous θ)).smul cp).aestronglyMeasurable (Eventually.of_forall fun v => by
    rw [norm_smul, Real.norm_of_nonneg (exp_pos _).le]
    calc _ ≤ (K * exp (-(θ.2 / 8) * v ^ 2)) * (1 + v ^ 2) :=
          mul_le_mul (expo_bound h (Metric.mem_ball_self (lt_min one_pos (by positivity))) v) (size v) (norm_nonneg _) (by positivity)
      _ = _ := by ring)
  have l := HasFDerivAt.log (f := whole A B) d W.ne'
  refine l.congr_fderiv (ContinuousLinearMap.ext fun u => ?_)
  rw [_root_.smul_apply, ContinuousLinearMap.integral_apply fi, pair_apply, meanV, meanSq]
  -- the two integrals
  have i1 : IntegrableOn (fun v => v * exp (expo θ v)) (ages A B) := by
    have := fi.apply_continuousLinearMap (1, 0)
    refine this.neg.congr (Eventually.of_forall fun v => ?_)
    simp only [Pi.neg_apply, F', _root_.smul_apply, pair_apply, smul_eq_mul]; ring
  have i2 : IntegrableOn (fun v => v ^ 2 / 2 * exp (expo θ v)) (ages A B) := by
    have := fi.apply_continuousLinearMap (0, 1)
    refine this.neg.congr (Eventually.of_forall fun v => ?_)
    simp only [Pi.neg_apply, F', _root_.smul_apply, pair_apply, smul_eq_mul]; ring
  have e : ∫ v in ages A B, F' θ v u = -u.1 * (∫ v in ages A B, v * exp (expo θ v)) + -u.2 * ∫ v in ages A B, v ^ 2 / 2 * exp (expo θ v) := by
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add (i1.const_mul _) (i2.const_mul _)]
    refine integral_congr_ae (Eventually.of_forall fun v => ?_)
    simp only [F', _root_.smul_apply, pair_apply, smul_eq_mul]; ring
  rw [e, smul_eq_mul]; field_simp

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.logWhole_convex
#print axioms Surpyval.TruncatedRegressions.logWhole_closed
#print axioms Surpyval.TruncatedRegressions.logWhole_steepest
#print axioms Surpyval.TruncatedRegressions.logWhole_gradient
