import SurpyvalProofs.CountsTwoStages
import SurpyvalProofs.GeneralLogConcave

/-!
# Two stages: one peak at each share of the rates

**Theorem 11** of `docs/proofs/counts.rst`: `two_stages_concave`, `two_stages_one_best`. The rates are `u (1 + c)` and `u (1 - c)`, with `c` held. The log of a life has a log-concave density (`stage_law`), whose log bends down strictly; so the log of the chance of any range does, by `GeneralLogConcave.lean`, in `log u`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountsTwoStagesPeak

open CountsStages CountsStagesExist CountsTwoStages GeneralLogConcave

variable {rows : List LifeRow} {c : ℝ}

/-- `z cosh (c z) / swell c z`, which is `c z` over the hyperbolic tangent of `c z`. -/
noncomputable def turn (c z : ℝ) : ℝ := z * cosh (c * z) / swell c z

/-- `swell c z` grows no faster than `z exp (|c| z)`. -/
lemma swell_le (c : ℝ) {z : ℝ} (hz : 0 < z) : swell c z * exp (-(|c| * z)) ≤ z := by
  have m := mul_swell c z
  rcases eq_or_ne c 0 with rfl | hne
  · simp [swell]
  · have hc0 : 0 < |c| := abs_pos.2 hne
    have e : |c| * (swell c z * exp (-(|c| * z))) = (1 - exp (-(2 * (|c| * z)))) / 2 := by
      have e' : |c| * swell c z = (exp (|c| * z) - exp (-(|c| * z))) / 2 := by
        rw [← sinh_eq]
        rcases abs_cases c with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
        · exact m
        · rw [neg_mul, neg_mul, sinh_neg, m]
      rw [← mul_assoc, e']
      have g1 : exp (|c| * z) * exp (-(|c| * z)) = 1 := by rw [← exp_add]; simp
      have g2 : exp (-(2 * (|c| * z))) = exp (-(|c| * z)) * exp (-(|c| * z)) := by rw [← exp_add]; congr 1; ring
      rw [g2]; linear_combination (1 / 2 : ℝ) * g1
    have h5 := add_one_le_exp (-(2 * (|c| * z)))
    refine le_of_mul_le_mul_left ?_ hc0
    rw [e]; linarith

/-- `turn c z - z` falls strictly. -/
lemma turn_falls (h0 : -1 < c) (h1 : c < 1) : StrictAntiOn (fun z => turn c z - z) (Ioi 0) := by
  have hd : ∀ z ∈ Ioi (0:ℝ), HasDerivAt (fun z => turn c z - z) (((cosh (c * z) + z * (c * sinh (c * z))) * swell c z - z * cosh (c * z) * cosh (c * z)) / swell c z ^ 2 - 1) z := by
    intro z hz
    have a1 := ((hasDerivAt_id z).mul (((hasDerivAt_id z).const_mul c).cosh)).div (swell_deriv c z) (swell_pos c hz).ne'
    refine (a1.sub (hasDerivAt_id z)).congr_deriv ?_
    simp only [id, Pi.mul_apply]; ring
  refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun z hz => (hd z hz).continuousAt.continuousWithinAt) fun z hz => ?_
  rw [interior_Ioi] at hz
  have hz' : 0 < z := hz
  have p := swell_pos c hz
  rw [(hd z hz).deriv, sub_neg, div_lt_one (by positivity)]
  have m := mul_swell c z
  have sq := cosh_sq (c * z)
  -- `cosh w * s - z < s ^ 2`, with `s = sinh w / c`
  have key : cosh (c * z) * swell c z - z < swell c z ^ 2 := by
    -- `cosh w ≤ |sinh w| + exp (- |w|)`, and `|sinh w| ≤ |c| s`
    have h3 : cosh (c * z) = |c| * swell c z + exp (-(|c| * z)) := by
      have e : cosh (c * z) = cosh (|c| * z) := by
        rcases abs_cases c with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
        rw [neg_mul, cosh_neg]
      have e' : |c| * swell c z = sinh (|c| * z) := by
        rcases abs_cases c with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
        · exact m
        · rw [neg_mul, neg_mul, sinh_neg, m]
      rw [e, e', cosh_eq, sinh_eq]; ring
    have hc : |c| < 1 := abs_lt.2 ⟨h0, h1⟩
    have h4 := swell_le c hz'
    rw [h3]
    have h6 : |c| * swell c z ^ 2 < swell c z ^ 2 := by nlinarith [pow_pos p 2]
    nlinarith
  have e : (cosh (c * z) + z * (c * sinh (c * z))) * swell c z - z * cosh (c * z) * cosh (c * z) = cosh (c * z) * swell c z - z := by linear_combination (z * sinh (c * z)) * m - z * sq
  rw [e]; exact key

/-- In the long run nobody outlives. -/
lemma outlive_far (h0 : -1 < c) (h1 : c < 1) : Tendsto (outlive c) atTop (𝓝 0) := by
  have hc : 0 < 1 - |c| := sub_pos.2 (abs_lt.2 ⟨h0, h1⟩)
  have g : Tendsto (fun z : ℝ => (1 - |c|) * z) atTop atTop := tendsto_id.const_mul_atTop hc
  have l1 := (tendsto_pow_mul_exp_neg_atTop_nhds_zero 0).comp g
  have l2 := ((tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp g).const_mul (1 / (1 - |c|))
  have l := l1.add l2
  rw [mul_zero, add_zero] at l
  refine squeeze_zero' ((eventually_gt_atTop 0).mono fun z hz => ?_) ((eventually_gt_atTop 0).mono fun z hz => ?_) l
  · have := swell_pos c hz; have := cosh_pos (c * z); unfold outlive; positivity
  · have a := swell_le c hz
    have b : cosh (c * z) * exp (-(|c| * z)) ≤ 1 := by
      have h2 : cosh (c * z) ≤ exp (|c| * z) := by
        have e : cosh (c * z) = cosh (|c| * z) := by
          rcases abs_cases c with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
          rw [neg_mul, cosh_neg]
        rw [e, cosh_eq]
        have := exp_le_exp.2 (show -(|c| * z) ≤ |c| * z by have := mul_nonneg (abs_nonneg c) hz.le; linarith)
        linarith
      have h3 : exp (|c| * z) * exp (-(|c| * z)) = 1 := by rw [← exp_add]; simp
      rw [← h3]; exact mul_le_mul_of_nonneg_right h2 (exp_pos _).le
    have e : exp (-z) = exp (-((1 - |c|) * z)) * exp (-(|c| * z)) := by rw [← exp_add]; congr 1; ring
    simp only [Function.comp, outlive, pow_zero, one_mul, pow_one]
    rw [e]
    have p := exp_pos (-((1 - |c|) * z))
    have e2 : 1 / (1 - |c|) * ((1 - |c|) * z * exp (-((1 - |c|) * z))) = z * exp (-((1 - |c|) * z)) := by field_simp
    rw [e2]
    nlinarith

/-- The law of the log of a life of two stages. -/
theorem stage_law (h0 : -1 < c) (h1 : c < 1) : LogConcaveLaw (fun v => 1 - outlive c (exp v)) (fun v => (1 - c ^ 2) * exp (-exp v) * swell c (exp v) * exp v) (fun v => 1 + (turn c (exp v) - exp v)) where
  density v := by
    refine (((outlive_deriv c (exp v)).comp v (hasDerivAt_exp v)).const_sub 1).congr_deriv ?_
    ring
  slope v := by
    have p := (swell_pos c (exp_pos v)).ne'
    have d := ((((hasDerivAt_exp v).neg.exp).const_mul (1 - c ^ 2)).mul ((swell_deriv c (exp v)).comp v (hasDerivAt_exp v))).mul (hasDerivAt_exp v)
    refine d.congr_deriv ?_
    simp only [Function.comp, turn, Pi.mul_apply, Pi.neg_apply]; field_simp; ring
  pos v := by
    have p := swell_pos c (exp_pos v)
    have : 0 < 1 - c ^ 2 := by nlinarith
    positivity
  falls := by
    intro v w h
    have : turn c (exp w) - exp w ≤ turn c (exp v) - exp v := (turn_falls h0 h1).antitoneOn (exp_pos v) (exp_pos w) (exp_le_exp.2 h)
    exact add_le_add_right this 1
  low := by
    have h2 : Continuous (outlive c) := continuous_iff_continuousAt.2 fun z => (outlive_deriv c z).continuousAt
    have h3 : outlive c 0 = 1 := by simp [outlive, swell]
    have := ((h2.tendsto 0).comp tendsto_exp_atBot).const_sub 1
    rw [h3, sub_self] at this; exact this
  high := by
    have := ((outlive_far h0 h1).comp tendsto_exp_atTop).const_sub 1
    rw [sub_zero] at this; exact this

/-- The slope of the log density falls strictly. -/
lemma stage_strict (h0 : -1 < c) (h1 : c < 1) : StrictAnti fun v => 1 + (turn c (exp v) - exp v) := by
  intro v w h
  have : turn c (exp w) - exp w < turn c (exp v) - exp v := turn_falls h0 h1 (exp_pos v) (exp_pos w) (exp_lt_exp.2 h)
  exact (add_lt_add_iff_left 1).2 this

/-! ## The rows -/

/-- The likelihood of two stages, by `log u`. -/
noncomputable def logTwo (rows : List LifeRow) (c t : ℝ) : ℝ := (rows.map fun r => r.weight * log (r.chance (failBy fun i => (pair (exp t) c i)⁻¹) (density fun i => (pair (exp t) c i)⁻¹))).sum

lemma shift_strict {f : ℝ → ℝ} (h : StrictConcaveOn ℝ univ f) (a : ℝ) : StrictConcaveOn ℝ univ fun t => f (a + t) := by
  refine ⟨convex_univ, fun x _ y _ hne s t hs ht hst => ?_⟩
  have := h.2 (mem_univ (a + x)) (mem_univ (a + y)) (fun e => hne (add_left_cancel e)) hs ht hst
  simp only [smul_eq_mul] at this ⊢
  rwa [show a + (s * x + t * y) = s * (a + x) + t * (a + y) by linear_combination (-a) * hst]

lemma exp_shift {x : ℝ} (hx : 0 < x) (t : ℝ) : exp (log x + t) = exp t * x := by rw [exp_add, exp_log hx]; ring

/-- Every row bends down strictly in `log u`, and is possible. -/
lemma row_strict (h0 : -1 < c) (h1 : c < 1) {r : LifeRow} (hr : r.Legal) :
    StrictConcaveOn ℝ univ (fun t => log (r.chance (failBy fun i => (pair (exp t) c i)⁻¹) (density fun i => (pair (exp t) c i)⁻¹))) ∧ ∀ t, 0 < r.chance (failBy fun i => (pair (exp t) c i)⁻¹) (density fun i => (pair (exp t) c i)⁻¹) := by
  have L := stage_law h0 h1
  have H := stage_strict h0 h1
  have F : ∀ t x : ℝ, 0 < x → failBy (fun i => (pair (exp t) c i)⁻¹) x = 1 - outlive c (exp (log x + t)) := fun t x hx => by rw [two_failBy (exp_pos t) h0 h1 hx, exp_shift hx]
  cases r with
  | seen x n =>
    have hx : 0 < x := hr.1
    have e : ∀ t, density (fun i => (pair (exp t) c i)⁻¹) x = (1 - c ^ 2) * exp (-exp (log x + t)) * swell c (exp (log x + t)) * exp (log x + t) / x := fun t => by
      rw [two_density (exp_pos t) h0 h1 hx, exp_shift hx]; field_simp
    have p := fun t => L.pos (log x + t)
    simp only [LifeRow.chance, e]
    refine ⟨?_, fun t => div_pos (p t) hx⟩
    have := (shift_strict (L.log_density_strictConcave H) (log x)).add_const (-log x)
    refine this.congr fun t _ => ?_
    simp only [Pi.add_apply]
    rw [log_div (p t).ne' hx.ne']; ring
  | between l r n =>
    obtain ⟨hl, hlr, -⟩ := hr
    have hr : 0 < r := hl.trans_lt hlr
    simp only [LifeRow.chance]
    rcases hl.eq_or_lt with rfl | hl
    · have z : ∀ t, failBy (fun i => (pair (exp t) c i)⁻¹) 0 = 0 := fun t => by simp [failBy]
      simp only [z, sub_zero, F _ _ hr]
      exact ⟨shift_strict (L.log_below_strictConcave H) (log r), fun t => L.F_pos _⟩
    · simp only [F _ _ hr, F _ _ hl]
      have hlog : log l < log r := log_lt_log hl hlr
      refine ⟨⟨convex_univ, fun x _ y _ hne s t hs ht hst => ?_⟩, fun t => sub_pos.2 (L.strictMono (by linarith))⟩
      have := (L.log_range_strictConcave H).2 (show ((log l + x, log r + x) : ℝ × ℝ) ∈ _ from (by simpa using hlog)) (show ((log l + y, log r + y) : ℝ × ℝ) ∈ _ from (by simpa using hlog)) (fun e => hne (add_left_cancel (Prod.ext_iff.1 e).1)) hs ht hst
      simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul] at this ⊢
      rwa [show s * (log l + x) + t * (log l + y) = log l + (s * x + t * y) by linear_combination (log l) * hst, show s * (log r + x) + t * (log r + y) = log r + (s * x + t * y) by linear_combination (log r) * hst] at this
  | after l n =>
    simp only [LifeRow.chance, F _ _ hr.1]
    exact ⟨shift_strict (L.log_above_strictConcave H) (log l), fun t => sub_pos.2 (L.F_lt_one _)⟩

lemma two_lik (h0 : -1 < c) (h1 : c < 1) (hr : ∀ r ∈ rows, r.Legal) (t : ℝ) : 0 < stageLik rows (pair (exp t) c) ∧ log (stageLik rows (pair (exp t) c)) = logTwo rows c t := by
  unfold stageLik meanLik lifeLik logTwo
  induction rows with
  | nil => simp
  | cons r k ih =>
    obtain ⟨a, b⟩ := ih fun q hq => hr q (by simp [hq])
    have p := (row_strict h0 h1 (hr r (by simp))).2 t
    simp only [List.map_cons, List.prod_cons, List.sum_cons]
    exact ⟨mul_pos (rpow_pos_of_pos p _) a, by rw [log_mul (rpow_pos_of_pos p _).ne' a.ne', b, log_rpow p]⟩

/-- **Theorem 11** of counts.rst, concave. At a given `c` the log-likelihood is strictly concave in `log u`, for rows of any censoring. -/
theorem two_stages_concave (h0 : -1 < c) (h1 : c < 1) (hr : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) : StrictConcaveOn ℝ univ fun t => log (stageLik rows (pair (exp t) c)) := by
  simp only [fun t => (two_lik h0 h1 hr t).2]
  unfold logTwo
  have scale : ∀ r : LifeRow, r.Legal → StrictConcaveOn ℝ univ fun t => r.weight * log (r.chance (failBy fun i => (pair (exp t) c i)⁻¹) (density fun i => (pair (exp t) c i)⁻¹)) := fun r h => by
    refine ⟨convex_univ, fun x hx y hy hne s t hs ht hst => ?_⟩
    have := mul_lt_mul_of_pos_left ((row_strict h0 h1 h).1.2 hx hy hne hs ht hst) (Legal.weight_pos h)
    simp only [smul_eq_mul] at this ⊢; linarith
  induction rows with
  | nil => exact absurd rfl hne
  | cons r k ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases eq_or_ne k [] with rfl | hk
    · simpa using scale r (hr r (by simp))
    · exact (scale r (hr r (by simp))).add (ih (fun q hq => hr q (by simp [hq])) hk)

/-- The row does not allow a failure right after age 0. -/
def NotAtOnce : LifeRow → Prop
  | .seen _ _ => True
  | .between l _ _ => 0 < l
  | .after _ _ => True

/-- With stages that take no time, such a row is impossible. -/
lemma chance_at_once {k : ℕ} {r : LifeRow} (hr : r.Legal) (h : NotAtOnce r) : r.chance (failBy (0 : Fin k → ℝ)) (density (0 : Fin k → ℝ)) = 0 := by
  have F : ∀ x, 0 < x → failBy (0 : Fin k → ℝ) x = 1 := fun x hx => by
    rw [failBy, ite_eq_left hx]
    have : {e : Fin k → ℝ | life 0 e ≤ x} = univ := by ext e; simp [life, hx.le]
    rw [this, Measure.restrict_univ, standard_one]
  cases r with
  | seen x n =>
    have d := failBy_deriv (0 : Fin k → ℝ) hr.1
    refine d.unique ((hasDerivAt_const x (1:ℝ)).congr_of_eventuallyEq ?_)
    filter_upwards [lt_mem_nhds hr.1] with y hy
    exact F y hy
  | between l r n => simp only [LifeRow.chance]; rw [F l h, F r (lt_trans h hr.2.1), sub_self]
  | after l n => simp only [LifeRow.chance]; rw [F l hr.1, sub_self]

/-- **Theorem 11** of counts.rst. If some unit has failed and some row does not allow a failure right after age 0, exactly one `u` is best at a given `c`, and there is no other top. -/
theorem two_stages_one_best (h0 : -1 < c) (h1 : c < 1) (hr : ∀ r ∈ rows, r.Legal) (hf : ∃ r ∈ rows, r.Failed) (hn : ∃ r ∈ rows, NotAtOnce r) :
    ∃ u, 0 < u ∧ (∀ v, 0 < v → v ≠ u → stageLik rows (pair v c) < stageLik rows (pair u c)) ∧ ∀ v, IsTopOf (fun v => stageLik rows (pair v c)) (Ioi 0) v → v = u := by
  have hne : rows ≠ [] := by obtain ⟨r, m, -⟩ := hf; exact List.ne_nil_of_mem m
  have hc := two_stages_concave h0 h1 hr hne
  -- the means are `exp (- t)` times those at `t = 0`
  set w : Fin 2 → ℝ := fun i => (pair 1 c i)⁻¹ with hw
  have w0 : ∀ i, 0 < w i := fun i => inv_pos.2 (pair_mem one_pos h0 h1 i)
  have means : ∀ t, stageLik rows (pair (exp t) c) = meanLik rows (exp (-t) • w) := fun t => by
    unfold stageLik; congr 1; ext i
    have : pair (exp t) c i = exp t * pair 1 c i := by fin_cases i <;> simp [pair]
    rw [this, Pi.smul_apply, smul_eq_mul, hw, mul_inv, exp_neg]
  have cont : Continuous fun t : ℝ => stageLik rows (pair (exp t) c) := by
    simp only [means]
    exact (meanLik_continuous hr).comp (by fun_prop)
  have pos := fun t => (two_lik h0 h1 hr t).1
  have toBot : ∀ {l : Filter ℝ}, Tendsto (fun t => stageLik rows (pair (exp t) c)) l (𝓝 0) → Tendsto (fun t => log (stageLik rows (pair (exp t) c))) l atBot := fun h =>
    tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨h, Eventually.of_forall pos⟩)
  have low : Tendsto (fun t => stageLik rows (pair (exp t) c)) atBot (𝓝 0) := by
    simp only [means]
    refine (meanLik_far 2 hr hf).comp (tendsto_inf.2 ⟨?_, tendsto_principal.2 (Eventually.of_forall fun t i => mul_nonneg (exp_pos _).le (w0 i).le)⟩)
    rw [← Metric.cobounded_eq_cocompact, ← tendsto_norm_atTop_iff_cobounded]
    simp only [norm_smul, norm_of_nonneg (exp_pos _).le]
    have : 0 < ‖w‖ := norm_pos_iff.2 fun h => by have := w0 0; rw [h] at this; exact lt_irrefl _ this
    exact (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop).atTop_mul_const this
  have high : Tendsto (fun t => stageLik rows (pair (exp t) c)) atTop (𝓝 0) := by
    simp only [means]
    have z : meanLik rows (0 : Fin 2 → ℝ) = 0 := by
      obtain ⟨r, m, h⟩ := hn
      exact List.prod_eq_zero (List.mem_map.2 ⟨r, m, by rw [chance_at_once (hr r m) h, zero_rpow (Legal.weight_pos (hr r m)).ne']⟩)
    have h2 : Tendsto (fun t : ℝ => exp (-t) • w) atTop (𝓝 0) := by simpa using (tendsto_exp_neg_atTop_nhds_zero).smul_const w
    have := ((meanLik_continuous (k := 2) hr).tendsto 0).comp h2
    rw [z] at this; exact this
  obtain ⟨t₀, ht⟩ := GeneralBest.exists_highest_line (cont.log fun t => (pos t).ne') (toBot low) (toBot high)
  refine ⟨exp t₀, exp_pos _, fun v hv hne => ?_, fun v hv => ?_⟩
  · rw [← exp_log hv] at hne ⊢
    have := GeneralBest.highest_lt (f := fun t => log (stageLik rows (pair (exp t) c))) hc ht (mem_univ (log v)) fun e => hne (by rw [e])
    exact (log_lt_log_iff (pos _) (pos _)).1 this
  · obtain ⟨hv, hev⟩ := hv
    have hv : 0 < v := hv
    have top : IsTopOf (fun t => log (stageLik rows (pair (exp t) c))) univ (log v) := by
      refine ⟨mem_univ _, ?_⟩
      have hc : Tendsto exp (𝓝 (log v)) (𝓝 v) := by simpa [exp_log hv] using continuous_exp.tendsto (log v)
      filter_upwards [hc.eventually hev] with t h _
      refine log_le_log (pos t) ?_
      rw [exp_log hv]; exact h (exp_pos t)
    rw [← GeneralBest.highest_unique hc (GeneralBest.highest_of_top hc.concaveOn top) ht, exp_log hv]

end Surpyval.CountsTwoStagesPeak

#print axioms Surpyval.CountsTwoStagesPeak.stage_law
#print axioms Surpyval.CountsTwoStagesPeak.two_stages_concave
#print axioms Surpyval.CountsTwoStagesPeak.two_stages_one_best
