import SurpyvalProofs.GeneralMass
import SurpyvalProofs.GeneralBest
import SurpyvalProofs.GammaDirectDigamma
import SurpyvalProofs.GammaBetaGompertzSharper

/-!
# The Beta: its law, its rows, and what is convex

`docs/proofs/gamma_beta_gompertz.rst`: what Theorem 7 (case 2) and Theorem 15 use. A row of a Beta is a failure at a known age, or a range of ages between 0 and 1 in which the unit failed. The log of the chance of a range is `log ∫ x^(a-1) (1-x)^(b-1) dx - log B(a, b)`, and both logs are convex in
`(a, b)`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzBetaLaw

open GammaDirectLaw GammaDirectDigamma GammaBetaGompertzSharper GeneralMass

/-- The density of a Beta (`Beta.df`). -/
noncomputable def betaDens (a b x : ℝ) : ℝ := ProbabilityTheory.betaPDFReal a b x

/-- The chance to live longer than the age `x` (`Beta.sf`). -/
noncomputable def betaSurv (a b x : ℝ) : ℝ := ∫ y in Ioi x, betaDens a b y

/-- The log-likelihood of the rows under a Beta (`Beta.log_likelihood_at([a, b])`). -/
noncomputable def betaLogLik (rows : List Row) (a b : ℝ) : ℝ := lawLogLik (betaDens a b) (betaSurv a b) rows

/-- `log B(a, b)`. -/
noncomputable def logB (v : ℝ × ℝ) : ℝ := log (Gamma v.1) + log (Gamma v.2) - log (Gamma (v.1 + v.2))

/-- The parameters of a Beta. -/
def Both : Set (ℝ × ℝ) := {v | 0 < v.1 ∧ 0 < v.2}

lemma both_convex : Convex ℝ Both := ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)).inter ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ))

lemma both_open : IsOpen Both := IsOpen.inter (s := {v : ℝ × ℝ | (0 : ℝ) < v.1}) (t := {v : ℝ × ℝ | (0 : ℝ) < v.2}) (isOpen_lt continuous_const continuous_fst) (isOpen_lt continuous_const continuous_snd)

/-- The exponent of `x^(a-1) (1-x)^(b-1)`. -/
noncomputable def ages (v : ℝ × ℝ) (x : ℝ) : ℝ := (v.1 - 1) * log x + (v.2 - 1) * log (1 - x)

variable {v : ℝ × ℝ}

lemma beta_eq (hv : v ∈ Both) : 0 < ProbabilityTheory.beta v.1 v.2 ∧ log (ProbabilityTheory.beta v.1 v.2) = logB v := by
  refine ⟨ProbabilityTheory.beta_pos hv.1 hv.2, ?_⟩
  have h1 := Gamma_pos_of_pos hv.1
  have h2 := Gamma_pos_of_pos hv.2
  have h3 := Gamma_pos_of_pos (add_pos hv.1 hv.2)
  unfold ProbabilityTheory.beta logB
  rw [log_div (by positivity) h3.ne', log_mul h1.ne' h2.ne']

lemma dens_inside (hv : v ∈ Both) {x : ℝ} (hx : x ∈ Ioo (0 : ℝ) 1) : betaDens v.1 v.2 x = exp (ages v x) / ProbabilityTheory.beta v.1 v.2 := by
  have h1 : 0 < 1 - x := by linarith [hx.2]
  unfold betaDens ProbabilityTheory.betaPDFReal ages
  rw [ite_eq_left ⟨hx.1, hx.2⟩, exp_add, mul_comm (v.1 - 1), mul_comm (v.2 - 1), exp_mul, exp_mul, exp_log hx.1, exp_log h1]; ring

lemma dens_outside {a b x : ℝ} (hx : x ∉ Ioo (0 : ℝ) 1) : betaDens a b x = 0 := by
  unfold betaDens ProbabilityTheory.betaPDFReal; exact ite_eq_right hx

lemma beta_integrable (hv : v ∈ Both) : Integrable (betaDens v.1 v.2) ∧ ∫ x, betaDens v.1 v.2 x = 1 := by
  have nn : ∀ x, 0 ≤ betaDens v.1 v.2 x := fun x => by
    by_cases hx : x ∈ Ioo (0 : ℝ) 1
    · exact (ProbabilityTheory.betaPDFReal_pos hx.1 hx.2 hv.1 hv.2).le
    · rw [dens_outside hx]
  have h := ProbabilityTheory.lintegral_betaPDF_eq_one hv.1 hv.2
  have m : AEStronglyMeasurable (betaDens v.1 v.2) volume := (ProbabilityTheory.stronglyMeasurable_betaPDFReal v.1 v.2).aestronglyMeasurable
  have i : Integrable (betaDens v.1 v.2) := by
    refine ⟨m, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (Eventually.of_forall nn)]
    exact lt_of_eq_of_lt h ENNReal.one_lt_top
  refine ⟨i, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae (Eventually.of_forall nn) m]
  have : (∫⁻ x, ENNReal.ofReal (betaDens v.1 v.2 x)) = 1 := h
  rw [this]; rfl

lemma ages_integrable (hv : v ∈ Both) : IntegrableOn (fun x => exp (ages v x)) (Ioo 0 1) := by
  have h : IntegrableOn (fun x => betaDens v.1 v.2 x * ProbabilityTheory.beta v.1 v.2) (Ioo 0 1) := ((beta_integrable hv).1.integrableOn (s := Ioo 0 1)).mul_const (ProbabilityTheory.beta v.1 v.2)
  refine IntegrableOn.congr_fun h (fun x hx => ?_) measurableSet_Ioo
  have := (beta_eq hv).1.ne'
  simp only [dens_inside hv hx]; field_simp

/-- What the mass of a set of ages between 0 and 1 is. -/
lemma dens_mass (hv : v ∈ Both) {A : Set ℝ} (mA : MeasurableSet A) (hA : A ⊆ Ioo 0 1) : ∫ x in A, betaDens v.1 v.2 x = (∫ x in A, exp (ages v x)) / ProbabilityTheory.beta v.1 v.2 := by
  rw [← integral_div]
  exact setIntegral_congr_fun mA fun x hx => dens_inside hv (hA hx)

lemma whole_mass (hv : v ∈ Both) : log (∫ x in Ioo (0 : ℝ) 1, exp (ages v x)) = logB v := by
  have h1 := dens_mass hv measurableSet_Ioo (subset_refl (Ioo (0 : ℝ) 1))
  have h2 : ∫ x in Ioo (0 : ℝ) 1, betaDens v.1 v.2 x = 1 := by
    rw [setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => dens_outside hx]; exact (beta_integrable hv).2
  rw [h2] at h1
  have hp := (beta_eq hv).1
  rw [← (beta_eq hv).2]; congr 1
  field_simp at h1; linarith

/-- The Beta is a law on the ages between 0 and 1. -/
lemma beta_isLaw (hv : v ∈ Both) : IsLaw (Ioo 0 1) (betaDens v.1 v.2) (betaSurv v.1 v.2) := by
  refine ⟨(beta_integrable hv).1.integrableOn, ?_, fun x _ => ?_⟩
  · rw [setIntegral_eq_integral_of_forall_compl_eq_zero fun x hx => dens_outside hx]; exact (beta_integrable hv).2
  · unfold betaSurv
    rw [inter_comm]
    refine setIntegral_eq_of_subset_of_forall_sdiff_eq_zero measurableSet_Ioi inter_subset_left fun y hy => dens_outside fun h => hy.2 ⟨hy.1, h⟩

lemma surv_from (hv : v ∈ Both) {x : ℝ} (hx : 0 ≤ x) : betaSurv v.1 v.2 x = ∫ y in Ioo x 1, betaDens v.1 v.2 y := by
  rw [(beta_isLaw hv).2.2 x hx]; congr 2
  ext y; simp only [mem_inter_iff, mem_Ioo, mem_Ioi]; constructor
  · rintro ⟨⟨_, h1⟩, h2⟩; exact ⟨h2, h1⟩
  · rintro ⟨h1, h2⟩; exact ⟨⟨hx.trans_lt h1, h2⟩, h1⟩

lemma surv_diff (hv : v ∈ Both) {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) : betaSurv v.1 v.2 x - betaSurv v.1 v.2 y = ∫ z in Ioo x (min y 1), betaDens v.1 v.2 z := by
  have i := (beta_integrable hv).1
  unfold betaSurv
  rw [← Ioc_union_Ioi_eq_Ioi hxy, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn, add_sub_cancel_right, integral_Ioc_eq_integral_Ioo]
  refine setIntegral_eq_of_subset_of_forall_sdiff_eq_zero measurableSet_Ioo (Ioo_subset_Ioo_right (min_le_left _ _)) fun z hz => dens_outside fun h => hz.2 ⟨hz.1.1, lt_min hz.1.2 h.2⟩

/-! ## The rows -/

/-- A row of a Beta: nothing truncated, and what is known can happen at an age below 1. -/
def InUnit (row : Row) : Prop := row.Plain ∧ match row.seen with
  | .failedAt x => x < 1
  | .running x => x < 1
  | .failedBy _ => True
  | .failedBetween c _ => c < 1

/-- An exact failure. -/
def isExact (row : Row) : Bool := match row.seen with
  | .failedAt _ => true
  | _ => false

/-- The ages between which a row that is a range failed. -/
noncomputable def ends (row : Row) : ℝ × ℝ := match row.seen with
  | .failedAt x => (x, x)
  | .running x => (x, 1)
  | .failedBy x => (0, min x 1)
  | .failedBetween c d => (c, min d 1)

/-- What a row adds but for `-log B(a, b)`: a linear function for an exact failure, the log of a mass for a range. -/
noncomputable def rowMass (row : Row) (v : ℝ × ℝ) : ℝ := match row.seen with
  | .failedAt x => ages v x
  | _ => log (∫ x in Ioo (ends row).1 (ends row).2, exp (ages v x))

lemma ends_inside {row : Row} (h : InUnit row) (hx : isExact row = false) : 0 ≤ (ends row).1 ∧ (ends row).1 < (ends row).2 ∧ (ends row).2 ≤ 1 := by
  obtain ⟨⟨⟨-, -, hl⟩, ⟨h0, -⟩, hs⟩, h1⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h0; subst h0
  cases seen with
  | failedAt x => simp [isExact] at hx
  | running x => exact ⟨hl.1, h1, le_rfl⟩
  | failedBy x => exact ⟨le_rfl, lt_min hl.1 one_pos, min_le_right _ _⟩
  | failedBetween c d => exact ⟨hl.1, lt_min hl.2.1 h1, min_le_right _ _⟩

/-- A row's term. -/
lemma log_seen {row : Row} (h : InUnit row) (hv : v ∈ Both) : log (lawSeen (betaDens v.1 v.2) (betaSurv v.1 v.2) row) = rowMass row v - logB v ∧ (isExact row = false → rowMass row v - logB v ≤ 0) := by
  obtain ⟨Bp, eB⟩ := beta_eq hv
  have mass : isExact row = false → log ((∫ x in Ioo (ends row).1 (ends row).2, betaDens v.1 v.2 x)) = log (∫ x in Ioo (ends row).1 (ends row).2, exp (ages v x)) - logB v ∧ log (∫ x in Ioo (ends row).1 (ends row).2, exp (ages v x)) - logB v ≤ 0 := fun hx => by
    obtain ⟨a1, a2, a3⟩ := ends_inside h hx
    have sub : Ioo (ends row).1 (ends row).2 ⊆ Ioo 0 1 := Ioo_subset_Ioo a1 a3
    have i := (ages_integrable hv).mono_set sub
    have p : 0 < ∫ x in Ioo (ends row).1 (ends row).2, exp (ages v x) := by
      rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (exp_pos _).le) i]
      have : Function.support (fun x => exp (ages v x)) ∩ Ioo (ends row).1 (ends row).2 = Ioo (ends row).1 (ends row).2 := inter_eq_right.2 fun t _ => (exp_pos _).ne'
      rw [this]; simp [a2]
    refine ⟨by rw [dens_mass hv measurableSet_Ioo sub, log_div p.ne' Bp.ne', eB], ?_⟩
    rw [sub_nonpos, ← whole_mass hv]
    exact log_le_log p (setIntegral_mono_set (ages_integrable hv) (Eventually.of_forall fun t => (exp_pos _).le) (Eventually.of_forall fun _ hx => sub hx))
  obtain ⟨⟨⟨hn, hl0, hl⟩, ⟨h0, h1⟩, hs⟩, h2⟩ := id h
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h0 h1; subst h0 h1
  cases seen with
  | failedAt x =>
    refine ⟨?_, fun hx => by simp [isExact] at hx⟩
    change log (betaDens v.1 v.2 x) = ages v x - logB v
    rw [dens_inside hv ⟨hl.1, h2⟩, log_div (exp_pos _).ne' Bp.ne', log_exp, eB]
  | running x =>
    obtain ⟨m1, m2⟩ := mass rfl
    refine ⟨?_, fun _ => m2⟩
    change log (betaSurv v.1 v.2 x) = _
    rw [surv_from hv hl.1]; exact m1
  | failedBy x =>
    obtain ⟨m1, m2⟩ := mass rfl
    refine ⟨?_, fun _ => m2⟩
    change log (betaSurv v.1 v.2 0 - betaSurv v.1 v.2 x) = _
    rw [surv_diff hv le_rfl hl.1.le]; exact m1
  | failedBetween c d =>
    obtain ⟨m1, m2⟩ := mass rfl
    refine ⟨?_, fun _ => m2⟩
    change log (betaSurv v.1 v.2 c - betaSurv v.1 v.2 d) = _
    rw [surv_diff hv hl.1 hl.2.1.le]; exact m1

lemma beta_lik {rows : List Row} (h : ∀ row ∈ rows, InUnit row) (hv : v ∈ Both) : betaLogLik rows v.1 v.2 = (rows.map fun row => row.n * (rowMass row v - logB v)).sum := by
  have s0 : betaSurv v.1 v.2 0 = 1 := by rw [surv_from hv le_rfl]; exact (beta_isLaw hv).2.1
  unfold betaLogLik
  rw [lawLogLik_whole (fun row hr => (h row hr).1) s0]
  exact congrArg List.sum (List.map_congr_left fun row hr => by rw [(log_seen (h row hr) hv).1])

/-! ## What is convex -/

lemma ages_mean (v w : ℝ × ℝ) {a b : ℝ} (hab : a + b = 1) (x : ℝ) : ages (a • v + b • w) x = a * ages v x + b * ages w x := by
  simp only [ages, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  linear_combination (log x + log (1 - x)) * hab

lemma ages_cont (v : ℝ × ℝ) : ContinuousOn (ages v) (Ioo 0 1) := by
  unfold ages
  refine ContinuousOn.add (continuousOn_const.mul (ContinuousOn.log continuousOn_id fun x (hx : x ∈ Ioo (0 : ℝ) 1) => hx.1.ne')) (continuousOn_const.mul (ContinuousOn.log (continuousOn_const.sub continuousOn_id) fun x (hx : x ∈ Ioo (0 : ℝ) 1) => ?_))
  have := hx.2
  change 1 - x ≠ 0; linarith

/-- Two Betas differ by more than a factor on the ages. -/
lemma ages_differ {v w : ℝ × ℝ} (h : v ≠ w) : ¬∃ c, ∀ x ∈ Ioo (0 : ℝ) 1, ages v x - ages w x = c := by
  rintro ⟨c, hc⟩
  set d := v.1 - w.1 with hd
  set e := v.2 - w.2 with he
  have l2 : 0 < log 2 := log_pos one_lt_two
  have f : ∀ x ∈ Ioo (0 : ℝ) 1, d * log x + e * log (1 - x) = c := fun x hx => by have := hc x hx; unfold ages at this; rw [← this]; ring
  have a1 := f (1 / 2) ⟨by norm_num, by norm_num⟩
  have a2 := f (1 / 4) ⟨by norm_num, by norm_num⟩
  have a3 := f (3 / 4) ⟨by norm_num, by norm_num⟩
  norm_num only at a1 a2 a3
  have h2 : log (1 / 2 : ℝ) = -log 2 := by rw [one_div, log_inv]
  have h4 : log (1 / 4 : ℝ) = -(2 * log 2) := by rw [one_div, log_inv, show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow]; push_cast; ring
  have h34 : -(2 * log 2) < log (3 / 4 : ℝ) := by rw [← h4]; exact log_lt_log (by norm_num) (by norm_num)
  have h342 : 2 * log (3 / 4 : ℝ) > -(2 * log 2) := by
    have : log ((3 / 4 : ℝ) ^ 2) > log (1 / 4) := log_lt_log (by norm_num) (by norm_num)
    rw [log_pow, h4] at this; push_cast at this; exact this
  rw [h2] at a1
  rw [h4] at a2 a3
  -- `d = e` from the first two against the third, and then both are 0
  have s1 : (d - e) * (-(2 * log 2) - log (3 / 4)) = 0 := by linear_combination a2 - a3
  have s2 : d = e := by
    rcases mul_eq_zero.1 s1 with h | h
    · linarith
    · linarith
  have s3 : d * (log (3 / 4) - 0) = 0 := by rw [← s2] at a1 a2; linear_combination a2 - a1
  have s4 : log (3 / 4 : ℝ) ≠ 0 := by have : log (3 / 4 : ℝ) < 0 := log_neg (by norm_num) (by norm_num)
                                      exact this.ne
  have s5 : d = 0 := by rcases mul_eq_zero.1 s3 with h | h
                        · exact h
                        · exact absurd (by linarith) s4
  refine h (Prod.ext ?_ ?_)
  · linarith
  · linarith

/-- `log B` is strictly convex, by Hoelder's inequality. -/
lemma logB_convex : StrictConvexOn ℝ Both logB := by
  refine ⟨both_convex, fun v hv w hw hvw a b ha hb hab => ?_⟩
  have h := (log_mass_le isOpen_Ioo (nonempty_Ioo.2 one_pos) (ages_cont v) (ages_cont w) (ages_integrable hv) (ages_integrable hw) ha hb hab).2.2 (ages_differ hvw)
  rw [whole_mass hv, whole_mass hw] at h
  simp only [← ages_mean v w hab] at h
  rwa [whole_mass (both_convex hv hw ha.le hb.le hab)] at h

/-- A row's term but for `-log B` is convex: a line for an exact failure, the log of a mass for a range. -/
lemma rowMass_convex {row : Row} (h : InUnit row) : ConvexOn ℝ Both (rowMass row) := by
  by_cases hx : isExact row = false
  · obtain ⟨a1, a2, a3⟩ := ends_inside h hx
    have sub : Ioo (ends row).1 (ends row).2 ⊆ Ioo 0 1 := Ioo_subset_Ioo a1 a3
    have e : rowMass row = fun v => log (∫ x in Ioo (ends row).1 (ends row).2, exp (ages v x)) := by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt x => simp [isExact] at hx
      | _ => rfl
    rw [e]
    refine ⟨both_convex, fun v hv w hw a b ha hb hab => ?_⟩
    rcases eq_or_lt_of_le ha with rfl | ha
    · obtain rfl : b = 1 := by linarith
      simp
    rcases eq_or_lt_of_le hb with rfl | hb
    · obtain rfl : a = 1 := by linarith
      simp
    have h := (log_mass_le isOpen_Ioo (nonempty_Ioo.2 a2) ((ages_cont v).mono sub) ((ages_cont w).mono sub) ((ages_integrable hv).mono_set sub) ((ages_integrable hw).mono_set sub) ha hb hab).2.1
    simp only [← ages_mean v w hab] at h
    exact h
  · obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => exact ⟨both_convex, fun v _ w _ a b _ _ hab => (ages_mean v w hab x).le⟩
    | _ => simp [isExact] at hx

/-- The slope of `log B`. -/
lemma logB_slope (hv : v ∈ Both) (d : ℝ × ℝ) : HasDerivAt (fun t : ℝ => logB (v + t • d)) (d.1 * (psi v.1 - psi (v.1 + v.2)) + d.2 * (psi v.2 - psi (v.1 + v.2))) 0 := by
  have l : ∀ c e : ℝ, HasDerivAt (fun t : ℝ => c + t * e) e 0 := fun c e => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const e).const_add c
  have g : ∀ {c : ℝ} (e : ℝ), 0 < c → HasDerivAt (fun t : ℝ => log (Gamma (c + t * e))) (psi c * e) 0 := fun {c} e hc => by
    have h1 : c + 0 * e = c := by ring
    exact HasDerivAt.comp (0 : ℝ) (h₂ := fun x => log (Gamma x)) (by rw [h1]; exact hasDerivAt_logGamma hc) (l c e)
  have := ((g d.1 hv.1).add (g d.2 hv.2)).sub (g (d.1 + d.2) (add_pos hv.1 hv.2))
  refine (this.congr_deriv (by ring)).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
  simp only [logB, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  congr 3; ring

lemma logB_cont : ContinuousOn logB Both := by
  have g : ∀ {c : ℝ}, 0 < c → ContinuousAt (fun x => log (Gamma x)) c := fun hc => (hasDerivAt_logGamma hc).continuousAt
  intro v hv
  refine ContinuousAt.continuousWithinAt ?_
  exact (((g hv.1).comp (f := Prod.fst) continuousAt_fst).add ((g hv.2).comp (f := Prod.snd) continuousAt_snd)).sub ((g (add_pos hv.1 hv.2)).comp (f := fun v : ℝ × ℝ => v.1 + v.2) (by fun_prop))

end Surpyval.GammaBetaGompertzBetaLaw

#print axioms Surpyval.GammaBetaGompertzBetaLaw.log_seen
#print axioms Surpyval.GammaBetaGompertzBetaLaw.logB_convex
