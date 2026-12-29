import SurpyvalProofs.CoxFits

/-!
# Case-cohort samples, and the equations of `CoxAalen`

`docs/proofs/cox.rst`, Theorem 4: the case-cohort samples by `prentice`, `lin-ying`, `barlow` and `borgan-ii`, each as rows
with weights above 0, and the equations of `CoxAalen` where the additive covariates only make groups, which are the slope of
the log partial likelihood stratified by the groups.
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExact Surpyval.CoxRows

namespace Surpyval.CoxSamples

variable {ι σ : Type*} [DecidableEq ι] {p : ℕ}

/-! ## Case-cohort samples -/

section caseCohort

/-- A case-cohort sample: the subcohort, and every case from outside it. -/
structure Sample (ι : Type*) (p : ℕ) where
  /-- the covariates -/
  z : ι → Fin p → ℝ
  /-- watched after this age -/
  start : ι → ℝ
  /-- and up to this one -/
  age : ι → ℝ
  /-- it failed there -/
  case : ι → Prop
  /-- it was drawn into the subcohort -/
  sub : ι → Prop
  legal : ∀ i, start i < age i
  /-- a unit from outside the subcohort is a case -/
  outside : ∀ i, ¬sub i → case i
  /-- an age just before that of the unit -/
  before : ι → ℝ
  start_before : ∀ i, start i ≤ before i
  before_age : ∀ i, before i < age i
  /-- between the two nothing fails -/
  nothing : ∀ i j, case j → ¬(before i < age j ∧ age j < age i)

variable (s : Sample ι p)

open Classical in
/-- The rows of `prentice`: a case from outside the subcohort enters just before its age. -/
noncomputable def prentice : Rows ι Unit p where
  z := s.z
  stratum _ := ()
  start i := if s.sub i then s.start i else s.before i
  age := s.age
  failed := s.case
  legal i := by split_ifs; exacts [s.legal i, s.before_age i]

/-- The rows of `lin-ying` and of `borgan-ii`, which differ from each other in the weights. -/
def linYing : Rows ι Unit p where
  z := s.z
  stratum _ := ()
  start := s.start
  age := s.age
  failed := s.case
  legal := s.legal

open Classical in
/-- up to which age `barlow` keeps a unit of the subcohort at its weight: a case only to just before its age -/
noncomputable def stop (i : ι) : ℝ := if s.case i then s.before i else s.age i

/-- The rows of `barlow`: the stretches of the subcohort, and each case from just before its age. -/
def Stretch : Type _ := {i // s.sub i ∧ s.start i < stop s i} ⊕ {i // s.case i}

/-- The rows of `barlow`. -/
noncomputable def barlow : Rows (Stretch s) Unit p where
  z := Sum.elim (fun i => s.z i) fun i => s.z i
  stratum _ := ()
  start := Sum.elim (fun i => s.start i) fun i => s.before i
  age := Sum.elim (fun i => stop s i) fun i => s.age i
  failed := Sum.elim (fun _ => False) fun _ => True
  legal := by rintro (i | i); exacts [i.2.2, s.before_age i]

/-- the weights of `barlow`: `wt` for a stretch of the subcohort (its size in the cohort over its size), 1 for a case at its age -/
def barlowWeight (wt : ι → ℝ) : Stretch s → ℝ := Sum.elim (fun i => wt i) fun _ => 1

open Classical in
/-- the weights of `lin-ying` and `borgan-ii`: 1 for a case, and for the others those in the cohort (or its sampling stratum)
that are not cases, `N - D`, over those in the subcohort that are not, `n - d` -/
noncomputable def nonCaseWeight (N D n d : ι → ℝ) (i : ι) : ℝ := if s.case i then 1 else (N i - D i) / (n i - d i)

/-- **Theorem 4** of cox.rst for a case-cohort sample by `prentice`, `lin-ying`, `barlow` and `borgan-ii`: Theorem 2 holds for the
rows named, with Breslow's and with Efron's ties. `N`, `D`, `n` and `d` are the units and the cases of the cohort and of the
subcohort, for each unit those of its own sampling stratum. -/
theorem samples_case_cohort [Fintype ι] [Fintype (Stretch s)] [DecidableEq (Stretch s)] (ties : Ties) {N D n d wt : ι → ℝ} (hD : ∀ i, D i < N i)
    (hd : ∀ i, d i < n i) (hwt : ∀ i, 0 < wt i) :
    Answers ((prentice s).logLik ties fun _ => 1) (Level ties (prentice s).event s.z) (NeverFalls ties (prentice s).event s.z) ∧
    Answers ((linYing s).logLik ties (nonCaseWeight s N D n d)) (Level ties (linYing s).event s.z)
      (NeverFalls ties (linYing s).event s.z) ∧
    Answers ((barlow s).logLik ties (barlowWeight s wt)) (Level ties (barlow s).event (barlow s).z)
      (NeverFalls ties (barlow s).event (barlow s).z) := by
  refine ⟨Rows.cox_best_answers (r := prentice s) ties fun _ => one_pos,
    Rows.cox_best_answers (r := linYing s) ties fun i => ?_, Rows.cox_best_answers (r := barlow s) ties fun i => ?_⟩
  · unfold nonCaseWeight; split_ifs
    · exact one_pos
    · exact div_pos (sub_pos.mpr (hD i)) (sub_pos.mpr (hd i))
  · rcases i with i | i
    · exact hwt i
    · exact one_pos

/-- "For `prentice` a case from outside the subcohort is at risk at its own event alone." -/
theorem samples_outside_alone [Fintype ι] {i : ι} (hi : ¬s.sub i) (g : (prentice s).events) :
    i ∈ ((prentice s).event g).R ↔ g.1.2 = s.age i := by
  have h0 : (prentice s).start i = s.before i := ite_eq_right hi
  obtain ⟨g, hg⟩ := g
  obtain ⟨j, hj, rfl⟩ := (Rows.mem_events _).mp hg
  rw [Rows.mem_R, h0]
  constructor
  · rintro ⟨-, h1, h2⟩
    by_contra hne
    exact s.nothing i j hj ⟨h1, lt_of_le_of_ne h2 hne⟩
  · intro h
    exact ⟨rfl, by rw [h]; exact s.before_age i, le_of_eq h⟩

end caseCohort

/-! ## `CoxAalen` -/

section aalen
variable [Fintype ι] {r : Rows ι σ p} {w : ι → ℝ}

/-- The equations of `CoxAalen` where the additive covariates only divide the units into groups, the strata of `r`: over the
failures, the covariate less its mean over the units of the group at risk, with the weights `w e^η`. (That they are this is
Theorem 22 of the page on the fits by other measures.) -/
noncomputable def equation (r : Rows ι σ p) (w : ι → ℝ) (b : Fin p → ℝ) (j : Fin p) : ℝ :=
  ∑ g : r.events, ∑ i ∈ (r.event g).D, w i * (r.z i j -
    (∑ k ∈ (r.event g).R, w k * exp (r.z k ⬝ᵥ b) * r.z k j) / ∑ k ∈ (r.event g).R, w k * exp (r.z k ⬝ᵥ b))

/-- They are the slopes of the log partial likelihood with Breslow's ties. -/
lemma slope_eq (hw : ∀ i, 0 < w i) (b d : Fin p → ℝ) :
    HasDerivAt (fun t : ℝ => r.logLik .breslow w (b + t • d)) (∑ j, d j * equation r w b j) 0 := by
  have h1 : ∀ g : r.events, HasDerivAt (fun t : ℝ => tieTerm .breslow r.z w (r.event g) (b + t • d))
      (∑ i ∈ (r.event g).D, w i * (r.z i ⬝ᵥ d - (∑ k ∈ (r.event g).R, w k * exp (r.z k ⬝ᵥ b) * (r.z k ⬝ᵥ d)) /
        ∑ k ∈ (r.event g).R, w k * exp (r.z k ⬝ᵥ b))) 0 := fun g => by
    have h := logSum_deriv (r.event g).R_some (fun i _ => hw i) (fun i => r.z i ⬝ᵥ b) (fun i => r.z i ⬝ᵥ d) 0
    have h2 : HasDerivAt (fun t : ℝ => ∑ i ∈ (r.event g).D, w i * (r.z i ⬝ᵥ b + t * (r.z i ⬝ᵥ d)))
        (∑ i ∈ (r.event g).D, w i * (r.z i ⬝ᵥ d)) 0 := by
      refine HasDerivAt.fun_sum fun i _ => ?_
      have := (((hasDerivAt_id (0 : ℝ)).mul_const (r.z i ⬝ᵥ d)).const_add (r.z i ⬝ᵥ b)).const_mul (w i)
      simpa using this
    have h3 := h2.sub (h.const_mul (∑ i ∈ (r.event g).D, w i))
    refine (h3.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    · simp only [mean, total, zero_mul, add_zero, mul_one, mul_sub, Finset.sum_sub_distrib, Finset.sum_mul]
    · simp [tieTerm, breslow, logSum, lp_apply, dotProduct_add, dotProduct_smul]
  refine (HasDerivAt.fun_sum (u := Finset.univ) fun g _ => h1 g).congr_deriv ?_
  simp only [equation, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h4 : ∀ v : Fin p → ℝ, v ⬝ᵥ d = ∑ j, d j * v j := fun v => by
    rw [dotProduct]; exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  have h5 : (∑ k ∈ (r.event g).R, w k * exp (r.z k ⬝ᵥ b) * (r.z k ⬝ᵥ d)) =
      ∑ j, d j * ∑ k ∈ (r.event g).R, w k * exp (r.z k ⬝ᵥ b) * r.z k j := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [h4, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [h5, h4, Finset.sum_div, ← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **Theorem 4** of cox.rst for `CoxAalen`: "a concave function with a continuous slope is highest exactly where the slope is
0". -/
theorem samples_aalen_root (hw : ∀ i, 0 < w i) (b : Fin p → ℝ) :
    Best (r.logLik .breslow w) b ↔ ∀ j, equation r w b j = 0 := by
  constructor
  · intro h j
    have h1 := slope_eq (r := r) hw b (Pi.single j 1)
    have h2 : IsLocalMax (fun t : ℝ => r.logLik .breslow w (b + t • Pi.single j 1)) 0 :=
      Eventually.of_forall fun t => by simpa using h (b + t • Pi.single j 1)
    have h3 := h2.hasDerivAt_eq_zero h1
    simpa [Pi.single_apply] using h3
  · intro h y
    obtain ⟨f1, f2, hf⟩ := (Rows.is_term (r := r) .breslow hw).bends_all (y - b) b
    have h1 : f1 0 = 0 := by
      rw [(hf 0).1.unique (slope_eq hw b (y - b))]; simp [h]
    have h2 : Antitone f1 := antitone_of_hasDerivAt_nonpos (fun t => (hf t).2.1) fun t => (hf t).2.2
    have h3 : AntitoneOn (fun t : ℝ => r.logLik .breslow w (b + t • (y - b))) (Ici 0) := by
      refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun t _ => (hf t).1.continuousAt.continuousWithinAt)
        (fun t _ => (hf t).1.differentiableAt.differentiableWithinAt) fun t ht => ?_
      rw [(hf t).1.deriv, ← h1]
      rw [interior_Ici] at ht
      exact h2 (le_of_lt ht)
    have h4 := h3 (mem_Ici.mpr le_rfl) (mem_Ici.mpr zero_le_one) zero_le_one
    simpa using h4

/-- **Theorem 4** of cox.rst for `CoxAalen`: the equations have a root exactly if `N = L`, and one root exactly if `L = {0}` as
well. -/
theorem samples_aalen (hw : ∀ i, 0 < w i) :
    ((∃ b, ∀ j, equation r w b j = 0) ↔ ∀ d, NeverFalls .breslow r.event r.z d → Level .breslow r.event r.z d) ∧
    ((∃! b, ∀ j, equation r w b j = 0) ↔ (∀ d, NeverFalls .breslow r.event r.z d → Level .breslow r.event r.z d) ∧
      ∀ d, Level .breslow r.event r.z d → d = 0) := by
  have h := Rows.cox_best_answers (r := r) .breslow hw
  simp only [← samples_aalen_root hw]
  refine ⟨h.some_iff, fun hu => ⟨h.some_iff.mp hu.exists, (h.one hu.exists).mp hu⟩, fun ⟨h1, h2⟩ => ?_⟩
  exact (h.one (h.some_iff.mpr h1)).mpr h2

end aalen

end Surpyval.CoxSamples

#print axioms Surpyval.CoxSamples.samples_case_cohort
#print axioms Surpyval.CoxSamples.samples_outside_alone
#print axioms Surpyval.CoxSamples.samples_aalen_root
#print axioms Surpyval.CoxSamples.samples_aalen
