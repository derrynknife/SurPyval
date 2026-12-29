import Mathlib

/-!
# General lemmas: the log of a mass of exponentials is convex

Nothing here is a statement of a page. Hoelder's inequality in the form that the pages use: over a fixed set of ages, the log of the integral of `e^f` is convex in `f`, and strictly so where two `f` differ by more than a constant.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GeneralMass

/-- **Hoelder's inequality** for the logs of masses, over an open set. -/
theorem log_mass_le {A : Set ℝ} (oA : IsOpen A) (nA : A.Nonempty) {f g : ℝ → ℝ} (cf : ContinuousOn f A) (cg : ContinuousOn g A) (hf : IntegrableOn (fun x => exp (f x)) A) (hg : IntegrableOn (fun x => exp (g x)) A) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    IntegrableOn (fun x => exp (a * f x + b * g x)) A ∧ log (∫ x in A, exp (a * f x + b * g x)) ≤ a * log (∫ x in A, exp (f x)) + b * log (∫ x in A, exp (g x)) ∧
      ((¬∃ c, ∀ x ∈ A, f x - g x = c) → log (∫ x in A, exp (a * f x + b * g x)) < a * log (∫ x in A, exp (f x)) + b * log (∫ x in A, exp (g x))) := by
  have mA := oA.measurableSet
  have pos : ∀ {h : ℝ → ℝ}, IntegrableOn (fun x => exp (h x)) A → 0 < ∫ x in A, exp (h x) := fun {h} hh => by
    rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (exp_pos _).le) hh]
    have : Function.support (fun x => exp (h x)) ∩ A = A := inter_eq_right.2 fun t _ => (exp_pos _).ne'
    rw [this]; exact oA.measure_pos _ nA
  set I := ∫ x in A, exp (f x) with hI
  set J := ∫ x in A, exp (g x) with hJ
  have Ip : 0 < I := pos hf
  have Jp : 0 < J := pos hg
  have cont : ContinuousOn (fun x => a * f x + b * g x) A := (continuousOn_const.mul cf).add (continuousOn_const.mul cg)
  -- each point, with the masses taken off
  set m : ℝ → ℝ := fun x => a * (exp (f x) / I) + b * (exp (g x) / J) - exp (a * f x + b * g x) / (I ^ a * J ^ b) with hm
  have e : ∀ x, exp (a * f x + b * g x) / (I ^ a * J ^ b) = exp (a * (f x - log I) + b * (g x - log J)) := fun x => by
    rw [rpow_def_of_pos Ip, rpow_def_of_pos Jp, ← exp_add, ← exp_sub]; congr 1; ring
  have ef : ∀ x, exp (f x) / I = exp (f x - log I) := fun x => by rw [exp_sub, exp_log Ip]
  have eg : ∀ x, exp (g x) / J = exp (g x - log J) := fun x => by rw [exp_sub, exp_log Jp]
  have m0 : ∀ x, 0 ≤ m x := fun x => by
    simp only [hm, e, ef, eg]
    have := convexOn_exp.2 (mem_univ (f x - log I)) (mem_univ (g x - log J)) ha.le hb.le hab
    simp only [smul_eq_mul] at this; linarith
  have m1 : ∀ x, f x - log I ≠ g x - log J → 0 < m x := fun x hx => by
    simp only [hm, e, ef, eg]
    have := strictConvexOn_exp.2 (mem_univ (f x - log I)) (mem_univ (g x - log J)) hx ha hb hab
    simp only [smul_eq_mul] at this; linarith
  have iD : IntegrableOn (fun x => a * (exp (f x) / I) + b * (exp (g x) / J)) A := ((hf.div_const I).const_mul a).add ((hg.div_const J).const_mul b)
  have cE : ContinuousOn (fun x => exp (a * f x + b * g x) / (I ^ a * J ^ b)) A := (cont.rexp).div_const _
  have iE : IntegrableOn (fun x => exp (a * f x + b * g x) / (I ^ a * J ^ b)) A := by
    refine Integrable.mono' iD (cE.aestronglyMeasurable mA) (Eventually.of_forall fun x => ?_)
    rw [Real.norm_of_nonneg (by positivity)]
    have := m0 x; simp only [hm] at this; linarith
  have P : 0 < I ^ a * J ^ b := by positivity
  have iF : IntegrableOn (fun x => exp (a * f x + b * g x)) A := by
    refine (iE.mul_const (I ^ a * J ^ b)).congr (Eventually.of_forall fun x => ?_)
    simp only; field_simp
  have im : IntegrableOn m A := iD.sub iE
  have em : ∫ x in A, m x = 1 - (∫ x in A, exp (a * f x + b * g x)) / (I ^ a * J ^ b) := by
    simp only [hm]
    rw [integral_sub iD iE, integral_add ((hf.div_const I).const_mul a) ((hg.div_const J).const_mul b), integral_const_mul, integral_const_mul, integral_div, integral_div, integral_div, ← hI, ← hJ, div_self Ip.ne', div_self Jp.ne']
    linarith
  have el : log (I ^ a * J ^ b) = a * log I + b * log J := by rw [log_mul (by positivity) (by positivity), log_rpow Ip, log_rpow Jp]
  refine ⟨iF, ?_, fun hne => ?_⟩
  · have h1 : 0 ≤ ∫ x in A, m x := integral_nonneg m0
    rw [em, sub_nonneg, div_le_one P] at h1
    rw [← el]; exact log_le_log (pos iF) h1
  · have h1 : 0 < ∫ x in A, m x := by
      rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall m0) im]
      have cm : ContinuousOn m A := (((continuousOn_const.mul (cf.rexp.div_const I))).add (continuousOn_const.mul (cg.rexp.div_const J))).sub cE
      have o : IsOpen (A ∩ m ⁻¹' {0}ᶜ) := cm.isOpen_inter_preimage oA isOpen_compl_singleton
      have ne : (A ∩ m ⁻¹' {0}ᶜ).Nonempty := by
        by_contra hc
        refine hne ⟨log I - log J, fun x hx => ?_⟩
        by_contra h
        exact hc ⟨x, hx, (m1 x fun h' => h (by linarith)).ne'⟩
      rw [inter_comm]; exact o.measure_pos _ ne
    rw [em, sub_pos, div_lt_one P] at h1
    rw [← el]; exact log_lt_log (pos iF) h1

end Surpyval.GeneralMass

#print axioms Surpyval.GeneralMass.log_mass_le
