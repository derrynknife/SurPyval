import SurpyvalProofs.LateEntryPH

/-!
# When a Weibull regression has a best answer on units each looked at once

`WeibullPH` without truncation, any number of covariates, on units of which each was only found failed at some age or was still running at
some age. There is a single best answer exactly if (`ph_best_iff_only_censored`)

* no rule explains every row (`RuleExplains`);
* the covariates do not separate the rows (`NotSeparated`);
* the likelihood rises from the best *flat law* (`RisesFromFlat`).

In a flat law the age does not matter: a unit with the covariates `z` had failed when it was looked at with the chance
`1 - exp (-exp (c + kappa ⬝ᵥ z))`, whatever its age. `flatLik` is the log-likelihood of such a law, the limit of that of the
regressions as the shape goes to 0 (`flat_is_limit`), and `flatSlope` the slope in the shape there (`flatSlope_is_slope`). This is Theorem 3 of
`docs/proofs/regressions.rst` for the Weibull. Nothing is asked of the rank of the covariates: if some mix of them, with the 1, is 0
for every row that says something, there is no single best answer, and they are separated.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-! ## The flat laws -/

/-- The log-likelihood of the law in which a unit had failed when it was looked at with the chance
`1 - exp (-exp (c + kappa ⬝ᵥ z))`. -/
noncomputable def flatLik (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) : ℝ :=
  (rows.map fun r => r.row.found * log (1 - exp (-exp (c + kappa ⬝ᵥ r.z))) -
    r.row.alive * exp (c + kappa ⬝ᵥ r.z)).sum

/-- The slope with which the log-likelihood changes as the shape leaves 0: each unit pulls by the log of the age at which it was
looked at, one found failed up and one still running down. -/
noncomputable def flatSlope (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) : ℝ :=
  (rows.map fun r => r.row.found * (exp (c + kappa ⬝ᵥ r.z) / (exp (exp (c + kappa ⬝ᵥ r.z)) - 1)) * log r.row.last -
    r.row.alive * exp (c + kappa ⬝ᵥ r.z) * log r.row.last).sum

/-- The best flat law. -/
def IsFlatBest (rows : List (PHRow p)) (c : ℝ) (kappa : Fin p → ℝ) : Prop :=
  ∀ c' kappa', flatLik rows c' kappa' ≤ flatLik rows c kappa

/-- From the best flat law the log-likelihood rises. -/
def RisesFromFlat (rows : List (PHRow p)) : Prop :=
  ∃ c kappa, IsFlatBest rows c kappa ∧ 0 < flatSlope rows c kappa

section
variable {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow)
  (ho : ∀ r ∈ rows, r.row.OnlyCensored)
include h ho

lemma pvals_zero (c : ℝ) (kappa : Fin p → ℝ) : pvals rows (0, c, kappa) = flatLik rows c kappa := by
  unfold pvals flatLik
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  rw [val_censored (h r hr) (ho r hr)]
  simp only [place, zero_mul, zero_add, logF]; ring

lemma pvals_continuous : Continuous (pvals rows) := by
  have e : pvals rows = fun e => (rows.map fun r =>
      r.row.found * logF (e.1 * log r.row.last + place r e) +
        r.row.alive * -exp (e.1 * log r.row.last + place r e)).sum := by
    funext e
    unfold pvals
    exact congrArg List.sum (List.map_congr_left fun r hr => val_censored (h r hr) (ho r hr) _ _)
  rw [e]
  apply continuous_list_sum
  intro r _
  have hz : Continuous fun e : ℝ × ℝ × (Fin p → ℝ) => e.1 * log r.row.last + place r e := by
    have := place_continuous r
    fun_prop
  exact (continuous_const.mul (continuous_logF.comp hz)).add (continuous_const.mul hz.rexp.neg)

lemma pvals_deriv (c : ℝ) (kappa : Fin p → ℝ) :
    HasDerivAt (fun b => pvals rows (b, c, kappa)) (flatSlope rows c kappa) 0 := by
  unfold pvals flatSlope
  induction rows with
  | nil => simpa using hasDerivAt_const (0:ℝ) (0:ℝ)
  | cons r rows ih =>
    have k1 := val_deriv (h r List.mem_cons_self) (ho r List.mem_cons_self) (c + kappa ⬝ᵥ r.z)
    have k2 := ih (fun r hr => h r (List.mem_cons_of_mem _ hr))
      fun r hr => ho r (List.mem_cons_of_mem _ hr)
    simp only [List.map_cons, List.sum_cons]
    refine (HasDerivAt.congr_deriv k1 ?_).add k2
    unfold push slopeF; ring

omit h ho in
lemma flat_row (f a w0 d : ℝ) :
    HasDerivAt (fun t : ℝ => f * logF (w0 + t * d) - a * exp (w0 + t * d))
      ((f * slopeF w0 - a * exp w0) * d) 0 := by
  have h1 : HasDerivAt (fun t : ℝ => w0 + t * d) d 0 := by
    simpa using ((hasDerivAt_id (0:ℝ)).mul_const d).const_add w0
  have e0 : w0 + 0 * d = w0 := by ring
  have k : HasDerivAt logF (slopeF w0) ((fun t : ℝ => w0 + t * d) 0) := by
    simp only [e0]; exact hasDeriv_logF w0
  have h2 := k.comp (0:ℝ) h1
  have h3 := h1.exp
  rw [e0] at h3
  exact ((h2.const_mul f).sub (h3.const_mul a)).congr_deriv (by ring)

omit h ho in
/-- At the best flat law the slopes along the flat laws are 0. -/
lemma flat_level {c : ℝ} {kappa : Fin p → ℝ} (hbest : IsFlatBest rows c kappa) (dc : ℝ)
    (dk : Fin p → ℝ) : (rows.map fun r => (r.row.found * slopeF (c + kappa ⬝ᵥ r.z) -
      r.row.alive * exp (c + kappa ⬝ᵥ r.z)) * (dc + dk ⬝ᵥ r.z)).sum = 0 := by
  have form : (fun t : ℝ => flatLik rows (c + t * dc) (kappa + t • dk)) = fun t =>
      (rows.map fun r => r.row.found * logF (c + kappa ⬝ᵥ r.z + t * (dc + dk ⬝ᵥ r.z)) -
        r.row.alive * exp (c + kappa ⬝ᵥ r.z + t * (dc + dk ⬝ᵥ r.z))).sum := by
    funext t
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have e : c + t * dc + (kappa + t • dk) ⬝ᵥ r.z = c + kappa ⬝ᵥ r.z + t * (dc + dk ⬝ᵥ r.z) := by
      rw [add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
    rw [e, logF]
  have der : HasDerivAt (fun t : ℝ => flatLik rows (c + t * dc) (kappa + t • dk))
      (rows.map fun r => (r.row.found * slopeF (c + kappa ⬝ᵥ r.z) -
        r.row.alive * exp (c + kappa ⬝ᵥ r.z)) * (dc + dk ⬝ᵥ r.z)).sum 0 := by
    rw [form]
    clear hbest form
    induction rows with
    | nil => simpa using hasDerivAt_const (0:ℝ) (0:ℝ)
    | cons r rows ih =>
      simp only [List.map_cons, List.sum_cons]
      exact (flat_row _ _ _ _).add ih
  have hmax : IsLocalMax (fun t : ℝ => flatLik rows (c + t * dc) (kappa + t • dk)) 0 := by
    refine Filter.Eventually.of_forall fun t => ?_
    simpa using hbest (c + t * dc) (kappa + t • dk)
  exact hmax.hasDerivAt_eq_zero der

include hw

/-- **A check of `flatLik`.** It is the limit of the log-likelihood of `WeibullPH` as the shape goes to 0 while
`alpha ^ (-beta) = exp c`. -/
theorem flat_is_limit (c : ℝ) (kappa : Fin p → ℝ) :
    Tendsto (fun b => phLogLik rows (exp (-c / b)) b kappa) (𝓝[>] 0) (𝓝 (flatLik rows c kappa)) := by
  have k := (pvals_deriv h ho c kappa).continuousAt.tendsto.mono_left
    (nhdsWithin_le_nhds (s := Ioi (0:ℝ)))
  simp only [pvals_zero h ho] at k
  refine k.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with b hb
  exact (phLogLik_eq_pvals h hw (e := (b, c, kappa)) hb).symm

/-- **A check of `flatSlope`.** It is the slope of the log-likelihood of `WeibullPH` in the shape at the flat law. -/
theorem flatSlope_is_slope (c : ℝ) (kappa : Fin p → ℝ) :
    Tendsto (fun b => (phLogLik rows (exp (-c / b)) b kappa - flatLik rows c kappa) / b) (𝓝[>] 0)
      (𝓝 (flatSlope rows c kappa)) := by
  have hsub : Ioi (0:ℝ) ⊆ {0}ᶜ := fun t ht => ne_of_gt ht
  have k := (hasDerivAt_iff_tendsto_slope_zero.mp (pvals_deriv h ho c kappa)).mono_left
    (nhdsWithin_mono (0:ℝ) hsub)
  refine k.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with b hb
  rw [zero_add, pvals_zero h ho, smul_eq_mul, inv_mul_eq_div,
    phLogLik_eq_pvals h hw (e := (b, c, kappa)) hb]

omit ho in
/-- From a best answer one gets to another along a rule that explains every row, or along covariates that are separated. -/
lemma single_conditions (hone : ∃! q : ℝ × ℝ × (Fin p → ℝ), IsPHBest rows q.1 q.2.1 q.2.2) :
    ¬RuleExplains rows ∧ NotSeparated rows := by
  obtain ⟨⟨a, b, g⟩, hbest, honly⟩ := hone
  have hbest : IsPHBest rows a b g := hbest
  have hb := hbest.2.1
  have hmax := fun e he => pvals_of_phBest h hw hbest (e := e) he
  constructor
  · rintro ⟨c, kappa, hr⟩
    have k : pvals rows (b, -(b * log a), g) ≤ pvals rows (b + 1, -(b * log a) - c, g - kappa) := by
      refine List.sum_le_sum fun r hrow => ?_
      have move : place r (b + 1, -(b * log a) - c, g - kappa) =
          place r (b, -(b * log a), g) - 1 * log (exp (c + kappa ⬝ᵥ r.z)) := by
        simp only [place, sub_dotProduct, log_exp]; ring
      rw [move]
      exact (gather (h r hrow) (hw r hrow) (exp_pos _) (hr r hrow) hb one_pos).1
    have hb1 : 0 < b + 1 := by linarith
    have other := phBest_of_pvals h hw (e := (b + 1, -(b * log a) - c, g - kappa)) hb1
      fun e he => (hmax e he).trans k
    have e1 : b + 1 = b := congrArg (fun q => q.2.1) (honly (_, _, _) other)
    linarith
  · intro c kappa hk
    have k : pvals rows (b, -(b * log a), g) ≤ pvals rows (b, -(b * log a) + c, g + kappa) := by
      refine List.sum_le_sum fun r hrow => ?_
      have move : place r (b, -(b * log a) + c, g + kappa) =
          place r (b, -(b * log a), g) + (c + kappa ⬝ᵥ r.z) := by
        simp only [place, add_dotProduct]; ring
      rw [move]
      exact (push_away (h r hrow) (hw r hrow) _ _ (hk r hrow).1 (hk r hrow).2).1
    have other := phBest_of_pvals h hw (e := (b, -(b * log a) + c, g + kappa)) hb
      fun e he => (hmax e he).trans k
    have e1 := honly (_, _, _) other
    have e2 : exp (-(-(b * log a) + c) / b) = a := congrArg Prod.fst e1
    have e3 : g + kappa = g := congrArg (fun q => q.2.2) e1
    refine ⟨?_, by simpa using e3⟩
    have e4 := congrArg log e2
    rw [log_exp, div_eq_iff hb.ne'] at e4
    linarith

/-- If the log-likelihood does not rise from the best flat law, it is below it everywhere. -/
lemma below_flat (hr : ¬RuleExplains rows) (hs : NotSeparated rows) {c0 : ℝ} {k0 : Fin p → ℝ}
    (hbest : IsFlatBest rows c0 k0) (hsl : flatSlope rows c0 k0 ≤ 0) {e : ℝ × ℝ × (Fin p → ℝ)}
    (hb : 0 < e.1) : pvals rows e < flatLik rows c0 k0 := by
  have flat := flat_level hbest (e.2.1 - c0) (e.2.2 - k0)
  have ew : ∀ r : PHRow p, e.2.1 - c0 + (e.2.2 - k0) ⬝ᵥ r.z = place r e - (c0 + k0 ⬝ᵥ r.z) := by
    intro r; rw [sub_dotProduct, place]; ring
  have split : (rows.map fun r => val r.row 0 (c0 + k0 ⬝ᵥ r.z) +
      push r.row (c0 + k0 ⬝ᵥ r.z) e.1 (place r e)).sum =
      flatLik rows c0 k0 + e.1 * flatSlope rows c0 k0 := by
    have e1 : (rows.map fun r => val r.row 0 (c0 + k0 ⬝ᵥ r.z)).sum = flatLik rows c0 k0 :=
      pvals_zero h ho c0 k0
    have e2 : (rows.map fun r => push r.row (c0 + k0 ⬝ᵥ r.z) e.1 (place r e)).sum =
        (rows.map fun r => (r.row.found * slopeF (c0 + k0 ⬝ᵥ r.z) -
          r.row.alive * exp (c0 + k0 ⬝ᵥ r.z)) * (e.2.1 - c0 + (e.2.2 - k0) ⬝ᵥ r.z)).sum +
        e.1 * flatSlope rows c0 k0 := by
      unfold flatSlope
      rw [← List.sum_map_mul_left, ← List.sum_map_add]
      refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
      rw [ew r]
      unfold push slopeF; ring
    rw [List.sum_map_add, e1, e2, flat, zero_add]
  -- some row is not where the flat law has it
  have hstrict : ∃ r ∈ rows, 0 < r.row.found + r.row.alive ∧
      e.1 * log r.row.last + place r e ≠ c0 + k0 ⬝ᵥ r.z := by
    by_contra hc
    push Not at hc
    have z : (e.1, e.2.1 - c0, e.2.2 - k0) = (0 : ℝ × ℝ × (Fin p → ℝ)) := by
      refine direction_off h hw hs.fullRank hr ((notSeparated_iff hs.fullRank).mp hs) hb.le
        fun r hrow => ?_
      have hz := hc r hrow
      have hp : place r (e.1, e.2.1 - c0, e.2.2 - k0) = place r e - (c0 + k0 ⬝ᵥ r.z) := ew r
      rw [hp]
      have hl := h r hrow
      have ho' := ho r hrow
      generalize place r e = w at hz ⊢
      generalize c0 + k0 ⬝ᵥ r.z = w0 at hz ⊢
      generalize r.row = row at hz hl ho' ⊢
      obtain ⟨seen, l, r', n⟩ := row
      have hn : 0 < n := hl.1
      unfold off
      cases seen with
      | failedAt x => exact absurd ho' id
      | running x =>
        simp only
        split_ifs with hx
        · have := hz (by simp only [Row.found, Row.alive, ite_eq_left hx]; linarith)
          simp only [Row.last] at this
          rw [show e.1 * log x + (w - w0) = 0 by linarith]; simp
        · rfl
      | failedBy x =>
        have := hz (by simp only [Row.found, Row.alive]; linarith)
        simp only [Row.last] at this
        simp only
        rw [show e.1 * log x + (w - w0) = 0 by linarith]; simp
      | failedBetween u v =>
        have hu : u = 0 := ho'
        have := hz (by simp only [Row.found, Row.alive]; linarith)
        simp only [Row.last] at this
        simp only
        rw [hu, ite_eq_right (lt_irrefl _), show e.1 * log v + (w - w0) = 0 by linarith]; simp
    exact hb.ne' (congrArg Prod.fst z)
  have k : pvals rows e < flatLik rows c0 k0 + e.1 * flatSlope rows c0 k0 := by
    rw [← split]
    obtain ⟨r, hrow, h1, h2⟩ := hstrict
    exact List.sum_lt_sum _ _
      (fun r hrow => (val_tangent (h r hrow) (ho r hrow) (c0 + k0 ⬝ᵥ r.z) e.1 (place r e)).1)
      ⟨r, hrow, (val_tangent (h r hrow) (ho r hrow) (c0 + k0 ⬝ᵥ r.z) e.1 (place r e)).2 h1 h2⟩
  have := mul_nonpos_of_nonneg_of_nonpos hb.le hsl
  linarith

/-- **When there is a single best answer.** Every unit was only found failed or still running, and no unit has a window: exactly if no
rule explains every row, the covariates do not separate the rows, and the log-likelihood rises from the best flat law. -/
theorem ph_best_iff_only_censored :
    (∃! q : ℝ × ℝ × (Fin p → ℝ), IsPHBest rows q.1 q.2.1 q.2.2) ↔
      ¬RuleExplains rows ∧ NotSeparated rows ∧ RisesFromFlat rows := by
  have fine : ∀ {b : ℝ}, 0 ≤ b → ∀ r ∈ rows, Fine r.row b := by
    intro b hb r hrow
    rcases hb.eq_or_lt with h' | h'
    · exact Or.inr ⟨h'.symm, ho r hrow⟩
    · exact Or.inl h'
  constructor
  · intro hone
    obtain ⟨hr, hs⟩ := single_conditions h hw hone
    refine ⟨hr, hs, ?_⟩
    obtain ⟨-, C, d, hd, fall⟩ := pvals_falls h hw hs.fullRank hr ((notSeparated_iff hs.fullRank).mp hs)
    -- there is a best flat law
    have hcont : Continuous fun q : ℝ × (Fin p → ℝ) => flatLik rows q.1 q.2 := by
      have e : (fun q : ℝ × (Fin p → ℝ) => flatLik rows q.1 q.2) = fun q => pvals rows (0, q) :=
        funext fun q => (pvals_zero h ho q.1 q.2).symm
      rw [e]
      exact (pvals_continuous h ho).comp (continuous_const.prodMk continuous_id)
    obtain ⟨q, hq⟩ := highest_of_fall hcont hd (C := C) fun q => by
      have k := fall (0, q.1, q.2) le_rfl (fine le_rfl)
      have e1 : ‖((0:ℝ), q.1, q.2)‖ = ‖q‖ := by
        rw [Prod.norm_def, norm_zero]; exact max_eq_right (norm_nonneg _)
      rwa [e1, pvals_zero h ho] at k
    refine ⟨q.1, q.2, fun c' k' => hq (c', k'), ?_⟩
    by_contra hsl
    obtain ⟨⟨a, b, g⟩, hbest, -⟩ := hone
    have hbest : IsPHBest rows a b g := hbest
    have k1 := below_flat h hw ho hr hs (fun c' k' => hq (c', k')) (not_lt.mp hsl)
      (e := (b, -(b * log a), g)) hbest.2.1
    have lim := (pvals_deriv h ho q.1 q.2).continuousAt.tendsto.mono_left
      (nhdsWithin_le_nhds (s := Ioi (0:ℝ)))
    simp only [pvals_zero h ho] at lim
    obtain ⟨b', h2, hb'⟩ := ((lim.eventually_const_lt k1).and
      (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
    exact absurd (pvals_of_phBest h hw hbest (e := (b', q.1, q.2)) hb') (not_le.mpr h2)
  · rintro ⟨hr, hs, c0, k0, he, hsl⟩
    have hone' := (notSeparated_iff hs.fullRank).mp hs
    obtain ⟨-, C, d, hd, fall⟩ := pvals_falls h hw hs.fullRank hr hone'
    -- the highest point over all shapes from 0 on
    set K := pvals rows (0, c0, k0) with hK
    set S := Metric.closedBall (0 : ℝ × ℝ × (Fin p → ℝ)) ((C - K) / d) ∩ {e | 0 ≤ e.1} with hS
    have hcomp : IsCompact S :=
      (isCompact_closedBall _ _).inter_right (isClosed_le continuous_const continuous_fst)
    have hin : ∀ e : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e.1 → K ≤ pvals rows e → e ∈ S := fun e he hge =>
      ⟨mem_closedBall_zero_iff.mpr (by
        rw [le_div_iff₀ hd]; linarith [fall e he (fine he)]), he⟩
    have hne : S.Nonempty := ⟨(0, c0, k0), hin (0, c0, k0) le_rfl le_rfl⟩
    obtain ⟨e, heS, hmax⟩ := hcomp.exists_isMaxOn hne (pvals_continuous h ho).continuousOn
    have hK1 : K ≤ pvals rows e := hmax (hin (0, c0, k0) le_rfl le_rfl)
    have hall : ∀ e' : ℝ × ℝ × (Fin p → ℝ), 0 ≤ e'.1 → pvals rows e' ≤ pvals rows e := by
      intro e' he'
      by_cases hlt : K ≤ pvals rows e'
      · exact hmax (hin e' he' hlt)
      · exact (not_le.mp hlt).le.trans hK1
    have hb : 0 < e.1 := by
      refine lt_of_le_of_ne heS.2 fun h0 => ?_
      have k1 : pvals rows e ≤ K := by
        have e1 : e = (0, e.2.1, e.2.2) := Prod.ext h0.symm rfl
        rw [e1, hK, pvals_zero h ho, pvals_zero h ho]
        exact he _ _
      have k2 := (flatSlope_is_slope h hw ho c0 k0).eventually_const_lt hsl
      obtain ⟨t, h4, ht⟩ := (k2.and (self_mem_nhdsWithin (s := Ioi (0:ℝ)))).exists
      have ht : 0 < t := ht
      rw [phLogLik_eq_pvals h hw (e := (t, c0, k0)) ht, ← pvals_zero h ho] at h4
      have h5 := (div_pos_iff_of_pos_right ht).mp h4
      have h6 := hall (t, c0, k0) ht.le
      linarith
    have hbest := phBest_of_pvals h hw hb fun e' he' => hall e' he'.le
    refine ⟨(_, _, _), hbest, ?_⟩
    rintro ⟨a', b', g'⟩ h'
    exact ph_one_top_no_windows h hw (Or.inr (rankOfEnds_of h hw hs.fullRank hr hone'))
      (IsPHBest.isPHTop h') hbest.isPHTop

end

end Surpyval

#print axioms Surpyval.flat_is_limit
#print axioms Surpyval.flatSlope_is_slope
#print axioms Surpyval.ph_best_iff_only_censored
