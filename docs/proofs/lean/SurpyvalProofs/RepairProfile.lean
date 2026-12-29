import SurpyvalProofs.RepairRows
import SurpyvalProofs.GeneralBest
import SurpyvalProofs.TiltedMean

/-!
# Imperfect repair: the scale at its best (`docs/proofs/repair.rst`, Lemmas 2 and 3)

The rows are in groups, `G` names the group of a row, and each group has a scale of its own. `scaled` is the likelihood with the logs of
these scales `η`, and `profile` is `P` of the page: the sum over the groups of what they add at the best of them. Without covariates there is
one group; with the items as groups it is the ceiling that the proofs of existence use.
-/

open Finset Real MeasureTheory

namespace Surpyval.RepairProfile

open RepairAges RepairRows Rows GeneralBest

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

/-- The failures of a group. -/
def groupFails (S : Rows ι p) (G : ι → γ) (g : γ) : Finset ι := {r | G r = g ∧ S.fail r = true}

/-- The sum of the integrals `J` over the rows of a group. -/
noncomputable def groupJ (S : Rows ι p) (G : ι → γ) (g : γ) (q b : ℝ) : ℝ := ∑ r with G r = g, S.J r q b

/-- The log-likelihood with a scale for each group. -/
noncomputable def scaled (S : Rows ι p) (G : ι → γ) (q b : ℝ) (η : γ → ℝ) : ℝ :=
  (∑ r, if S.fail r then η (G r) + (b - 1) * log (S.u r q) else 0) - ∑ r, exp (η (G r)) * S.J r q b

/-- What a group adds at its best scale. -/
noncomputable def groupTerm (S : Rows ι p) (G : ι → γ) (g : γ) (q b : ℝ) : ℝ :=
  (b - 1) * ∑ r ∈ groupFails S G g, log (S.u r q) - #(groupFails S G g) * log (groupJ S G g q b) +
    #(groupFails S G g) * log #(groupFails S G g) - #(groupFails S G g)

/-- `P` of the page. -/
noncomputable def profile (S : Rows ι p) (G : ι → γ) (q b : ℝ) : ℝ := ∑ g, groupTerm S G g q b

lemma scaled_eq_sum (q b : ℝ) (η : γ → ℝ) : scaled S G q b η =
    ∑ g, ((b - 1) * ∑ r ∈ groupFails S G g, log (S.u r q) + #(groupFails S G g) * η g - exp (η g) * groupJ S G g q b) := by
  rw [scaled, sum_sub_distrib]
  congr 1
  · rw [← sum_fiberwise (s := univ) (g := G)]
    refine sum_congr rfl fun g _ => ?_
    rw [← sum_filter, filter_filter, mul_sum, ← nsmul_eq_mul, ← sum_const, ← sum_add_distrib]
    refine sum_congr rfl fun r hr => ?_
    rw [(mem_filter.1 hr).2.1]; ring
  · rw [← sum_fiberwise (s := univ) (g := G)]
    refine sum_congr rfl fun g _ => ?_
    rw [groupJ, mul_sum]
    exact sum_congr rfl fun r hr => by rw [(mem_filter.1 hr).2]

/-- The likelihood of the rows is one with a scale for each group, where the items of a group share their covariates. -/
lemma logLik_eq_scaled (q b : ℝ) (θ : ℝ × (Fin p → ℝ)) {η : γ → ℝ} (h : ∀ r, eta S θ r = η (G r)) :
    S.logLik q b θ = scaled S G q b η := by
  simp only [Rows.logLik, scaled, h]

lemma groupJ_nonneg (h : S.Legal) (g : γ) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) : 0 ≤ groupJ S G g q b :=
  sum_nonneg fun r _ => h.J_nonneg r hq hb

/-- **Lemma 2** of repair.rst: what a group's rows add is at most 0 if none of them ends in a failure, ... -/
theorem group_le_zero (h : S.Legal) {g : γ} (h0 : #(groupFails S G g) = 0) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) (s : ℝ) :
    (b - 1) * ∑ r ∈ groupFails S G g, log (S.u r q) + #(groupFails S G g) * s - exp s * groupJ S G g q b ≤ 0 := by
  have := mul_nonneg (exp_pos s).le (groupJ_nonneg (G := G) h g hq hb)
  rw [card_eq_zero] at h0
  simp only [h0, sum_empty, card_empty, Nat.cast_zero, mul_zero, zero_mul, zero_add]
  linarith

/-- **Lemma 2** of repair.rst: ... and otherwise at most `P_i`, ... -/
theorem group_le_term {g : γ} (h0 : 0 < #(groupFails S G g)) {q b : ℝ} (hJ : 0 < groupJ S G g q b) (s : ℝ) :
    (b - 1) * ∑ r ∈ groupFails S G g, log (S.u r q) + #(groupFails S G g) * s - exp s * groupJ S G g q b ≤ groupTerm S G g q b := by
  have hN : (0 : ℝ) < #(groupFails S G g) := by exact_mod_cast h0
  have h1 := add_one_le_exp (s + log (groupJ S G g q b) - log #(groupFails S G g))
  rw [exp_sub, exp_add, exp_log hJ, exp_log hN, le_div_iff₀ hN] at h1
  rw [groupTerm]
  linarith

/-- **Lemma 2** of repair.rst: ... with equality at `η = log (N / J)`. -/
theorem group_eq_term {g : γ} (h0 : 0 < #(groupFails S G g)) {q b : ℝ} (hJ : 0 < groupJ S G g q b) :
    (b - 1) * ∑ r ∈ groupFails S G g, log (S.u r q) + #(groupFails S G g) * log (#(groupFails S G g) / groupJ S G g q b) -
      exp (log (#(groupFails S G g) / groupJ S G g q b)) * groupJ S G g q b = groupTerm S G g q b := by
  have hN : (0 : ℝ) < #(groupFails S G g) := by exact_mod_cast h0
  rw [exp_log (div_pos hN hJ), log_div hN.ne' hJ.ne', div_mul_cancel₀ _ hJ.ne', groupTerm]
  ring

/-- In every group a row has a gap above 0, and some row ends in a failure. -/
structure GoodGroups (S : Rows ι p) (G : ι → γ) : Prop where
  fails : ∀ g, 0 < #(groupFails S G g)
  gap : ∀ g, ∃ r, G r = g ∧ 0 < S.x r

lemma GoodGroups.groupJ_pos (hG : GoodGroups S G) (h : S.Legal) (g : γ) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) :
    0 < groupJ S G g q b := by
  obtain ⟨r, hr, hx⟩ := hG.gap g
  exact sum_pos' (fun r _ => h.J_nonneg r hq hb) ⟨r, by simp [hr], h.J_pos hx hq hb⟩

/-- **Lemma 2** of repair.rst, of all rows: the likelihood is at most `P`, whatever the scales, ... -/
theorem scaled_le_profile (h : S.Legal) (hG : GoodGroups S G) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) (η : γ → ℝ) :
    scaled S G q b η ≤ profile S G q b := by
  rw [scaled_eq_sum]
  exact sum_le_sum fun g _ => group_le_term (hG.fails g) (hG.groupJ_pos h g hq hb) _

/-- **Lemma 2** of repair.rst, of all rows: ... and is `P` at the best scales. -/
theorem scaled_best (h : S.Legal) (hG : GoodGroups S G) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) :
    scaled S G q b (fun g => log (#(groupFails S G g) / groupJ S G g q b)) = profile S G q b := by
  rw [scaled_eq_sum]
  exact sum_congr rfl fun g _ => group_eq_term (hG.fails g) (hG.groupJ_pos h g hq hb)

/-! ## Lemma 3 -/

/-- The length of time that the rows of a group spend at each age. -/
noncomputable def spent (S : Rows ι p) (G : ι → γ) (g : γ) (q : ℝ) : Measure ℝ :=
  ∑ r with G r = g, volume.restrict (Set.Ioc (S.v r q) (S.u r q))

lemma integrableOn_log_exp {v u s : ℝ} (hv : 0 ≤ v) (hs : -1 < s) : IntegrableOn (fun t => exp (s * log t)) (Set.Ioc v u) := by
  rcases le_total u v with h | h
  · rw [Set.Ioc_eq_empty (not_lt.2 h)]; exact integrableOn_empty
  · have h1 : IntervalIntegrable (fun t : ℝ => t ^ s) volume v u := intervalIntegral.intervalIntegrable_rpow' hs
    refine ((intervalIntegrable_iff_integrableOn_Ioc_of_le h).1 h1).congr_fun (fun t ht => ?_) measurableSet_Ioc
    show t ^ s = _
    rw [rpow_def_of_pos (hv.trans_lt ht.1), mul_comm]

lemma spent_inside (h : S.Legal) (g : γ) {q s : ℝ} (hq : 0 ≤ q) (hs : -1 < s) :
    s ∈ interior (ProbabilityTheory.integrableExpSet log (spent S G g q)) := by
  refine mem_interior.2 ⟨Set.Ioi (-1), fun s (hs : -1 < s) => ?_, isOpen_Ioi, hs⟩
  exact integrable_finsetSum_measure.2 fun r _ => integrableOn_log_exp (h.v_nonneg r hq) hs

/-- `J` of a group is the integral of `t ^ (b - 1)` over the time spent at each age. -/
lemma groupJ_eq (h : S.Legal) (g : γ) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) :
    groupJ S G g q b = tiltInt (spent S G g q) log 0 (b - 1) := by
  rw [tiltInt, spent, integral_finsetSum_measure fun r _ => by
    simp only [pow_zero, one_mul]
    exact integrableOn_log_exp (h.v_nonneg r hq) (show -1 < b - 1 by linarith)]
  refine sum_congr rfl fun r _ => ?_
  rw [Rows.Legal.J_eq_integral r q hb, intervalIntegral.integral_of_le (h.v_le_u r q)]
  refine setIntegral_congr_fun measurableSet_Ioc fun t ht => ?_
  simp only [pow_zero, one_mul]
  rw [rpow_def_of_pos ((h.v_nonneg r hq).trans_lt ht.1), mul_comm]

/-- `E [log t]` of the page, for one group: the mean of the log of the age with the density `t ^ (b - 1)` over the ages that the rows
run through. -/
noncomputable def meanLog (S : Rows ι p) (G : ι → γ) (g : γ) (q b : ℝ) : ℝ := tiltMean (spent S G g q) log (b - 1)

lemma spent_not_const (hG : GoodGroups S G) (g : γ) {q : ℝ} (h : S.Legal) (hq : 0 ≤ q) (c : ℝ) : ¬log =ᵐ[spent S G g q] fun _ => c := by
  intro hc
  obtain ⟨r, hr, hx⟩ := hG.gap g
  have h1 : log =ᵐ[volume.restrict (Set.Ioc (S.v r q) (S.u r q))] fun _ => c := by
    have h0 : spent S G g q {t | ¬log t = c} = 0 := hc
    rw [spent, Measure.finsetSum_apply, sum_eq_zero_iff] at h0
    exact h0 r (mem_filter.2 ⟨mem_univ r, hr⟩)
  have h2 : ∀ᵐ t ∂volume.restrict (Set.Ioc (S.v r q) (S.u r q)), t = exp c := by
    filter_upwards [h1, ae_restrict_mem measurableSet_Ioc] with t h3 h4
    rw [← h3, exp_log ((h.v_nonneg r hq).trans_lt h4.1)]
  have h3 : volume.restrict (Set.Ioc (S.v r q) (S.u r q)) {t | ¬t = exp c} = 0 := h2
  rw [Measure.restrict_apply (show MeasurableSet {t : ℝ | ¬t = exp c} from (measurableSet_singleton _).compl)] at h3
  have h4 : volume (Set.Ioc (S.v r q) (S.u r q)) = 0 := by
    refine le_antisymm ((measure_mono (t := ({t | ¬t = exp c} ∩ Set.Ioc (S.v r q) (S.u r q)) ∪ {exp c}) fun t ht => ?_).trans
      ((measure_union_le _ _).trans (by simp [h3]))) zero_le'
    by_cases e : t = exp c
    · exact Or.inr e
    · exact Or.inl ⟨e, ht⟩
  rw [Real.volume_Ioc, ENNReal.ofReal_eq_zero, Rows.u] at h4
  linarith

/-- **Lemma 3** of repair.rst: the slope of `P` in the shape is `∑ log u - N E [log t]`, summed over the groups, and its own slope is
below 0. -/
theorem profile_slope (h : S.Legal) (hG : GoodGroups S G) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) :
    HasDerivAt (fun b => profile S G q b)
      (∑ g, (∑ r ∈ groupFails S G g, log (S.u r q) - #(groupFails S G g) * meanLog S G g q b)) b ∧
    HasDerivAt (fun b => ∑ g, (∑ r ∈ groupFails S G g, log (S.u r q) - #(groupFails S G g) * meanLog S G g q b))
      (∑ g, -(#(groupFails S G g) * tiltVar (spent S G g q) log (b - 1))) b ∧
    ∀ g, 0 < tiltVar (spent S G g q) log (b - 1) := by
  have hs : -1 < b - 1 := by linarith
  have inside : ∀ g, b - 1 ∈ interior (ProbabilityTheory.integrableExpSet log (spent S G g q)) := fun g => spent_inside h g hq hs
  have hpos : ∀ g, 0 < tiltInt (spent S G g q) log 0 (b - 1) := fun g => by
    rw [← groupJ_eq h g hq hb]; exact hG.groupJ_pos h g hq hb
  have shift : HasDerivAt (fun b : ℝ => b - 1) 1 b := (hasDerivAt_id b).sub_const 1
  refine ⟨?_, ?_, fun g => tiltVar_pos (inside g) (hpos g) (spent_not_const hG g h hq)⟩
  · refine HasDerivAt.fun_sum fun g _ => ?_
    have h1 : HasDerivAt (fun b => groupJ S G g q b) (tiltInt (spent S G g q) log 1 (b - 1)) b := by
      have h2 := (hasDeriv_tiltInt (inside g) 0).comp b shift
      rw [mul_one] at h2
      refine h2.congr_of_eventuallyEq ?_
      filter_upwards [Ioi_mem_nhds hb] with b' hb'
      exact groupJ_eq h g hq hb'
    have h3 := (((shift.mul_const (∑ r ∈ groupFails S G g, log (S.u r q))).sub
      ((h1.log (hG.groupJ_pos h g hq hb).ne').const_mul (#(groupFails S G g) : ℝ))).add_const
        (#(groupFails S G g) * log #(groupFails S G g) : ℝ)).sub_const (#(groupFails S G g) : ℝ)
    refine h3.congr_deriv ?_
    rw [one_mul, meanLog, tiltMean, groupJ_eq h g hq hb]
  · refine HasDerivAt.fun_sum fun g _ => ?_
    have h2 := (hasDeriv_tiltMean (inside g) (hpos g)).comp b shift
    rw [mul_one] at h2
    exact ((h2.const_mul (#(groupFails S G g) : ℝ)).const_sub _)

/-- **Lemma 3** of repair.rst: at each repair `P` is strictly concave in the shape. -/
theorem profile_strictConcave [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) {q : ℝ} (hq : 0 ≤ q) :
    StrictConcaveOn ℝ (Set.Ioi 0) (profile S G q) := by
  refine strictConcaveOn_of_derivs (convex_Ioi 0) fun b hb => ⟨(profile_slope h hG hq hb).1, (profile_slope h hG hq hb).2.1, ?_⟩
  refine sum_neg (fun g _ => neg_neg_of_pos (mul_pos (by exact_mod_cast hG.fails g) ((profile_slope h hG hq hb).2.2 g))) univ_nonempty

#print axioms group_le_zero
#print axioms group_le_term
#print axioms group_eq_term
#print axioms scaled_le_profile
#print axioms scaled_best
#print axioms profile_slope
#print axioms profile_strictConcave

end Surpyval.RepairProfile
