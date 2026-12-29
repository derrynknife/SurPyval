import SurpyvalProofs.FrailtyCentral
import SurpyvalProofs.FrailtyInspected

/-!
# Next to a variance of 0, units inspected

Theorems 19 and 19a of `docs/proofs/frailty.rst`: what a group adds, from the derivatives of its likelihood at
a frailty of 1 and the central moments of the law.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyCentral Surpyval.FrailtyInspected

namespace Surpyval.FrailtyTaylor

/-- Taylor's polynomial of the third order of `L` about `a`, at `a + t`. -/
noncomputable def cubic (L : ℝ → ℝ) (a t : ℝ) : ℝ :=
  L a + iteratedDeriv 1 L a * t + iteratedDeriv 2 L a / 2 * t ^ 2 + iteratedDeriv 3 L a / 6 * t ^ 3

/-- Taylor's formula with the remainder of the fourth order, on either side. -/
lemma taylor_four {L : ℝ → ℝ} (hL : ContDiff ℝ 4 L) (a u : ℝ) :
    ∃ ξ ∈ uIcc a u, L u - cubic L a (u - a) = iteratedDeriv 4 L ξ * (u - a) ^ 4 / 24 := by
  rcases eq_or_ne a u with rfl | h
  · exact ⟨a, left_mem_uIcc, by simp [cubic]⟩
  obtain ⟨ξ, h1, h2⟩ := taylor_mean_remainder_lagrange_iteratedDeriv (n := 3) h
    ((show ContDiff ℝ ((3 : ℕ) + 1) L by exact_mod_cast hL).contDiffOn)
  refine ⟨ξ, uIoo_subset_uIcc_self h1, ?_⟩
  have e (k : ℕ) (hk : (k : WithTop ℕ∞) ≤ 4) : iteratedDerivWithin k L (uIcc a u) a = iteratedDeriv k L a :=
    iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_uIcc h) ((hL.of_le hk).contDiffAt) left_mem_uIcc
  rw [taylorWithinEval_succ, taylorWithinEval_succ, taylorWithinEval_succ, taylor_within_zero_eval,
    e 1 (by norm_num), e 2 (by norm_num), e 3 (by norm_num)] at h2
  norm_num [Nat.factorial] at h2 ⊢
  rw [← h2, cubic, iteratedDeriv_one]; ring

lemma cubic_integral {μ : Measure ℝ} {a θ m₃ m₄ : ℝ} (h : Around μ a θ m₃ m₄) (L : ℝ → ℝ) :
    Integrable (fun u => cubic L a (u - a)) μ ∧ ∫ u, cubic L a (u - a) ∂μ =
      L a + θ / 2 * iteratedDeriv 2 L a + m₃ / 6 * iteratedDeriv 3 L a := by
  have := h.prob
  have i1 := h.int 1
  have i2 := h.int 2
  have i3 := h.int 3
  have e : (fun u => cubic L a (u - a)) = fun u => ((L a + iteratedDeriv 1 L a * (u - a) ^ 1) +
      iteratedDeriv 2 L a / 2 * (u - a) ^ 2) + iteratedDeriv 3 L a / 6 * (u - a) ^ 3 := by
    ext u; rw [cubic, pow_one]
  have j1 : Integrable (fun u => L a + iteratedDeriv 1 L a * (u - a) ^ 1) μ := (integrable_const _).add (i1.const_mul _)
  have j2 : Integrable (fun u => (L a + iteratedDeriv 1 L a * (u - a) ^ 1) + iteratedDeriv 2 L a / 2 * (u - a) ^ 2) μ :=
    j1.add (i2.const_mul _)
  rw [e]
  refine ⟨j2.add (i3.const_mul _), ?_⟩
  rw [integral_add j2 (i3.const_mul _), integral_add j1 (i2.const_mul _), integral_add (integrable_const _)
    (i1.const_mul _), integral_const_mul, integral_const_mul, integral_const_mul, h.one, h.two, h.three]
  simp; ring

/-- Theorem 19 for any law with these moments that lies in an interval `S`. -/
theorem taylor_mean {μ : Measure ℝ} {a θ m₃ m₄ M : ℝ} (h : Around μ a θ m₃ m₄) {S : Set ℝ} (hS : S.OrdConnected)
    (hμ : ∀ᵐ u ∂μ, u ∈ S) (ha : a ∈ S) {L : ℝ → ℝ} (hL : ContDiff ℝ 4 L)
    (hM : ∀ u ∈ S, |iteratedDeriv 4 L u| ≤ M) :
    Integrable L μ ∧
    |∫ u, L u ∂μ - (L a + θ / 2 * iteratedDeriv 2 L a + m₃ / 6 * iteratedDeriv 3 L a)| ≤ m₄ / 24 * M := by
  have := h.prob
  obtain ⟨ic, ec⟩ := cubic_integral h L
  have b : ∀ᵐ u ∂μ, ‖L u - cubic L a (u - a)‖ ≤ M / 24 * (u - a) ^ 4 := by
    filter_upwards [hμ] with u hu
    obtain ⟨ξ, h1, h2⟩ := taylor_four hL a u
    have h3 := hM ξ (hS.uIcc_subset ha hu h1)
    have h4 : 0 ≤ (u - a) ^ 4 := by positivity
    rw [h2, Real.norm_eq_abs, abs_div, abs_mul, abs_of_nonneg h4]
    norm_num
    calc _ ≤ M * (u - a) ^ 4 / 24 := by gcongr
      _ = _ := by ring
  have ib := (h.int 4).const_mul (M / 24)
  have cc : Continuous fun u => cubic L a (u - a) := by unfold cubic; fun_prop
  have idiff : Integrable (fun u => L u - cubic L a (u - a)) μ :=
    ib.mono' (hL.continuous.sub cc).aestronglyMeasurable b
  have iL : Integrable L μ := (idiff.add ic).congr (ae_of_all _ fun u => by simp)
  refine ⟨iL, ?_⟩
  rw [← ec, ← integral_sub iL ic]
  refine (norm_integral_le_of_norm_le ib b).trans_eq ?_
  rw [integral_const_mul, h.four]; ring

/-! ## Theorem 19 -/

/-- **Theorem 19** of `frailty.rst`, the gamma. *(Next to a variance of 0, units inspected.)* `L` is a
group's likelihood given its frailty (`lik_smooth` below), or any smooth function, and `M` at least the size of
its fourth derivative on `u ≥ 0`. -/
theorem gamma_taylor {θ M : ℝ} (hθ : 0 ≤ θ) {L : ℝ → ℝ} (hL : ContDiff ℝ 4 L)
    (hM : ∀ u, 0 ≤ u → |iteratedDeriv 4 L u| ≤ M) :
    |∫ u, L u ∂(gammaLaw θ) - (L 1 + θ / 2 * iteratedDeriv 2 L 1 + 2 * θ ^ 2 / 6 * iteratedDeriv 3 L 1)| ≤
      (3 * θ ^ 2 + 6 * θ ^ 3) / 24 * M :=
  (taylor_mean (gamma_around hθ) ordConnected_Ici (S := Ici 0)
    ((gammaLaw_isFrailty hθ).pos.mono fun _ h => le_of_lt h) (by simp) hL hM).2

/-- **Theorem 19**, the inverse Gaussian. -/
theorem invGauss_taylor {θ M : ℝ} (hθ : 0 ≤ θ) {L : ℝ → ℝ} (hL : ContDiff ℝ 4 L)
    (hM : ∀ u, 0 ≤ u → |iteratedDeriv 4 L u| ≤ M) :
    |∫ u, L u ∂(invGaussLaw θ) - (L 1 + θ / 2 * iteratedDeriv 2 L 1 + 3 * θ ^ 2 / 6 * iteratedDeriv 3 L 1)| ≤
      (3 * θ ^ 2 + 15 * θ ^ 3) / 24 * M :=
  (taylor_mean (invGauss_around hθ) ordConnected_Ici (S := Ici 0)
    ((FrailtyInvGauss.invGaussLaw_isFrailty hθ).pos.mono fun _ h => le_of_lt h) (by simp) hL hM).2

lemma lognormal_mean (θ : ℝ) {L : ℝ → ℝ} (hL : Continuous L) :
    ∫ u, L u ∂(lognormalLaw θ) = ∫ w, L (exp w) ∂(gaussianReal 0 θ.toNNReal) := by
  rw [lognormalLaw, integral_map (by fun_prop) hL.aestronglyMeasurable]

/-- **Theorem 19**, the lognormal: the derivatives are those of `w ↦ L (exp w)`, at 0. -/
theorem lognormal_taylor {θ M : ℝ} (hθ : 0 ≤ θ) {L : ℝ → ℝ} (hL : ContDiff ℝ 4 L)
    (hM : ∀ w, |iteratedDeriv 4 (fun w => L (exp w)) w| ≤ M) :
    |∫ u, L u ∂(lognormalLaw θ) - (L 1 + θ / 2 * iteratedDeriv 2 (fun w => L (exp w)) 0)| ≤ 3 * θ ^ 2 / 24 * M := by
  have h := (taylor_mean (normal_around hθ) ordConnected_univ (ae_of_all _ fun _ => mem_univ _) (mem_univ _)
    (hL.comp (contDiff_exp.of_le le_top)) fun w _ => hM w).2
  rw [lognormal_mean θ hL.continuous]
  simpa [Function.comp_def] using h

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

/-- A group's likelihood given its frailty is smooth, as Theorems 19 and 19a ask. -/
lemma lik_smooth (d : Inspected κ ι γ) (φ : κ → ℝ) (g : γ) : ContDiff ℝ 4 (d.lik φ g) := by
  unfold Inspected.lik
  refine contDiff_prod fun i _ => ?_
  cases d.unit i <;> simp only [Unit.lik] <;> fun_prop

/-! ## Theorem 19a -/

/-- The mean of `t ^ 4` where `|t| > r`, by the eighth moment and the chance of it. -/
lemma far_fourth {μ : Measure ℝ} [IsProbabilityMeasure μ] {a : ℝ} (hi : ∀ k : ℕ, Integrable (fun u => (u - a) ^ k) μ)
    {r P m₈ : ℝ} (hP : 0 < P) (hm : 0 < m₈) (h8 : ∫ u, (u - a) ^ 8 ∂μ = m₈) (hp : μ.real {u | r < |u - a|} ≤ P) :
    ∫ u, {u | r < |u - a|}.indicator (fun u => (u - a) ^ 4) u ∂μ ≤ √(m₈ * P) := by
  have ms : MeasurableSet {u : ℝ | r < |u - a|} := measurableSet_lt measurable_const (by fun_prop)
  set s := √(m₈ / P) with hs
  have s0 : 0 < s := sqrt_pos.mpr (by positivity)
  have b (u : ℝ) : {u | r < |u - a|}.indicator (fun u => (u - a) ^ 4) u ≤
      1 / (2 * s) * (u - a) ^ 8 + s / 2 * {u | r < |u - a|}.indicator (fun _ => (1 : ℝ)) u := by
    by_cases hu : u ∈ {u | r < |u - a|}
    · rw [indicator_of_mem hu, indicator_of_mem hu]
      have e : 1 / (2 * s) * (u - a) ^ 8 + s / 2 * 1 - (u - a) ^ 4 = ((u - a) ^ 4 - s) ^ 2 / (2 * s) := by
        field_simp; ring
      have : 0 ≤ ((u - a) ^ 4 - s) ^ 2 / (2 * s) := by positivity
      linarith
    · rw [indicator_of_notMem hu, indicator_of_notMem hu]; positivity
  have i1 := (hi 8).const_mul (1 / (2 * s))
  have i2 : Integrable (fun u => s / 2 * {u | r < |u - a|}.indicator (fun _ => (1 : ℝ)) u) μ :=
    ((integrable_const 1).indicator ms).const_mul _
  refine (integral_mono ((hi 4).indicator ms) (i1.add i2) b).trans ?_
  simp only [Pi.add_apply]
  rw [integral_add i1 i2, integral_const_mul, integral_const_mul, h8, integral_indicator_const _ ms, smul_eq_mul, mul_one]
  have e1 : m₈ = s ^ 2 * P := by rw [hs, sq_sqrt (by positivity)]; field_simp
  have e2 : √(m₈ * P) = s * P := by
    rw [e1, show s ^ 2 * P * P = (s * P) ^ 2 by ring, sqrt_sq (by positivity)]
  rw [e2]
  calc _ ≤ 1 / (2 * s) * m₈ + s / 2 * P := by gcongr
    _ = _ := by rw [e1]; field_simp; ring

/-- The numbers of Theorem 19a beside `√(μ₈ P)`. -/
noncomputable def sizes (L : ℝ → ℝ) (a r : ℝ) : ℝ := |L a| / r ^ 4 + |iteratedDeriv 1 L a| / r ^ 3 +
  |iteratedDeriv 2 L a| / (2 * r ^ 2) + |iteratedDeriv 3 L a| / (6 * r)

lemma cubic_far (L : ℝ → ℝ) (a : ℝ) {r s : ℝ} (hr : 0 < r) (hs : r < |s|) : |cubic L a s| ≤ sizes L a r * s ^ 4 := by
  have e4 : s ^ 4 = |s| ^ 4 := by rw [← abs_pow, abs_of_nonneg (by positivity : 0 ≤ s ^ 4)]
  rw [e4]
  have t1 := abs_nonneg s
  have k (j : ℕ) (hj : j ≤ 4) : |s| ^ j ≤ |s| ^ 4 / r ^ (4 - j) := by
    rw [le_div_iff₀ (by positivity)]
    calc |s| ^ j * r ^ (4 - j) ≤ |s| ^ j * |s| ^ (4 - j) := by gcongr
      _ = |s| ^ 4 := by rw [← pow_add]; congr 1; omega
  have k0 := k 0 (by norm_num)
  have k1 := k 1 (by norm_num)
  have k2 := k 2 (by norm_num)
  have k3 := k 3 (by norm_num)
  norm_num at k0 k1 k2 k3
  rw [← sq_abs] at k2
  unfold cubic
  refine (abs_add_le _ _).trans ((add_le_add ((abs_add_le _ _).trans (add_le_add (abs_add_le _ _) le_rfl)) le_rfl).trans ?_)
  rw [abs_mul, abs_mul, abs_mul, abs_div, abs_div, abs_pow, abs_pow, abs_two, abs_of_pos (by norm_num : (0 : ℝ) < 6)]
  have k0' := mul_le_mul_of_nonneg_left k0 (abs_nonneg (L a))
  rw [mul_one] at k0'
  calc _ ≤ |L a| * (|s| ^ 4 / r ^ 4) + |iteratedDeriv 1 L a| * (|s| ^ 4 / r ^ 3) +
        |iteratedDeriv 2 L a| / 2 * (|s| ^ 4 / r ^ 2) + |iteratedDeriv 3 L a| / 6 * (|s| ^ 4 / r) := by gcongr
    _ = _ := by unfold sizes; field_simp

lemma cubic_near {L : ℝ → ℝ} (hL : ContDiff ℝ 4 L) {a r M : ℝ} (hM : ∀ u, |u - a| ≤ r → |iteratedDeriv 4 L u| ≤ M)
    {u : ℝ} (hu : |u - a| ≤ r) : |L u - cubic L a (u - a)| ≤ M / 24 * (u - a) ^ 4 := by
  obtain ⟨ξ, h1, h2⟩ := taylor_four hL a u
  have h3 := hM ξ ((abs_sub_left_of_mem_uIcc h1).trans hu)
  have h4 : 0 ≤ (u - a) ^ 4 := by positivity
  rw [h2, abs_div, abs_mul, abs_of_nonneg h4, abs_of_pos (by norm_num : (0 : ℝ) < 24)]
  calc _ ≤ M * (u - a) ^ 4 / 24 := by gcongr
    _ = _ := by ring

/-- Theorem 19a for any law with these moments that strays with a chance of at most `P`. `B` is at least `L`
everywhere. -/
theorem taylor_near {μ : Measure ℝ} {a θ m₃ m₄ m₈ r P M B : ℝ} (h : Around μ a θ m₃ m₄) (hr : 0 < r)
    (hP : 0 < P) (hm : 0 < m₈) (h8 : ∫ u, (u - a) ^ 8 ∂μ = m₈) (hp : μ.real {u | r < |u - a|} ≤ P)
    {L : ℝ → ℝ} (hL : ContDiff ℝ 4 L) (hM : ∀ u, |u - a| ≤ r → |iteratedDeriv 4 L u| ≤ M)
    (hB : ∀ᵐ u ∂μ, 0 ≤ L u ∧ L u ≤ B) :
    |∫ u, L u ∂μ - (L a + θ / 2 * iteratedDeriv 2 L a + m₃ / 6 * iteratedDeriv 3 L a)| ≤
      m₄ / 24 * M + P * B + √(m₈ * P) * sizes L a r := by
  have := h.prob
  obtain ⟨ic, ec⟩ := cubic_integral h L
  have ms : MeasurableSet {u : ℝ | r < |u - a|} := measurableSet_lt measurable_const (by fun_prop)
  have f := far_fourth h.int hP hm h8 hp
  have mem : ∀ u, u ∈ {u : ℝ | r < |u - a|} ↔ r < |u - a| := fun u => Iff.rfl
  have M0 : 0 ≤ M := (abs_nonneg _).trans (hM a (by simpa using hr.le))
  have B0 : 0 ≤ B := by obtain ⟨u, hu⟩ := hB.exists; exact hu.1.trans hu.2
  have A0 : 0 ≤ sizes L a r := by unfold sizes; positivity
  have far := fun s => cubic_far L a (r := r) (s := s) hr
  have near := fun u => cubic_near hL hM (u := u)
  generalize {u : ℝ | r < |u - a|} = E at ms f mem hp
  generalize sizes L a r = A at A0 far ⊢
  have h4 := h.four
  have iL : Integrable L μ := Integrable.of_bound hL.continuous.aestronglyMeasurable B
    (hB.mono fun u hu => by rw [Real.norm_of_nonneg hu.1]; exact hu.2)
  rw [← ec, ← integral_sub iL ic]
  have j1 : Integrable (fun u => M / 24 * (u - a) ^ 4) μ := (h.int 4).const_mul _
  have j2 : Integrable (fun u => B * E.indicator (fun _ => (1 : ℝ)) u) μ :=
    ((integrable_const 1).indicator ms).const_mul _
  have i1 : Integrable (fun u => M / 24 * (u - a) ^ 4 + B * E.indicator (fun _ => (1 : ℝ)) u) μ := j1.add j2
  have i2 : Integrable (fun u => A * E.indicator (fun u => (u - a) ^ 4) u) μ :=
    ((h.int 4).indicator ms).const_mul _
  have b : ∀ᵐ u ∂μ, ‖L u - cubic L a (u - a)‖ ≤ (M / 24 * (u - a) ^ 4 +
      B * E.indicator (fun _ => (1 : ℝ)) u) + A * E.indicator (fun u => (u - a) ^ 4) u := by
    filter_upwards [hB] with u hu
    rw [Real.norm_eq_abs]
    by_cases hr' : u ∈ E
    · rw [indicator_of_mem hr', indicator_of_mem hr']
      have c1 := far (u - a) ((mem u).mp hr')
      have c2 : |L u| ≤ B := by rw [abs_of_nonneg hu.1]; exact hu.2
      have : 0 ≤ M / 24 * (u - a) ^ 4 := by positivity
      have := abs_sub (L u) (cubic L a (u - a))
      linarith
    · rw [indicator_of_notMem hr', indicator_of_notMem hr', mul_zero, mul_zero, add_zero, add_zero]
      exact near u (not_lt.mp fun h => hr' ((mem u).mpr h))
  refine (norm_integral_le_of_norm_le (i1.add i2) b).trans ?_
  have e : ∫ u, ((M / 24 * (u - a) ^ 4 + B * E.indicator (fun _ => (1 : ℝ)) u) +
      A * E.indicator (fun u => (u - a) ^ 4) u) ∂μ =
      M / 24 * m₄ + B * μ.real E + A * ∫ u, E.indicator (fun u => (u - a) ^ 4) u ∂μ := by
    rw [integral_add i1 i2, integral_add j1 j2, integral_const_mul, integral_const_mul, integral_const_mul, h4,
      integral_indicator_const _ ms, smul_eq_mul, mul_one]
  refine (le_of_eq e).trans ?_
  have g1 := mul_le_mul_of_nonneg_left f A0
  have g2 := mul_le_mul_of_nonneg_left hp B0
  linarith

/-- The failures at a known age of a group. -/
def deaths (d : Inspected κ ι γ) (g : γ) : ℕ := ∑ i with d.group i = g, (d.unit i).known

/-- A group's likelihood is at most `exp (-D)`, `D` its failures. -/
lemma lik_le_deaths {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {u : ℝ}
    (hu : 0 < u) : 0 ≤ d.lik φ g u ∧ d.lik φ g u ≤ exp (-(deaths d g : ℝ)) := by
  refine ⟨((d.likely hd hφ g).pos u hu).le, ?_⟩
  have e : exp (-(deaths d g : ℝ)) = ∏ i with d.group i = g, exp (-((d.unit i).known : ℝ)) := by
    rw [← exp_sum, Finset.sum_neg_distrib, deaths]; push_cast; rfl
  rw [e]
  unfold Inspected.lik
  refine Finset.prod_le_prod₀ (fun i _ => (Unit.lik_pos (hd i) hφ hu).le) fun i _ => ?_
  have one := (d.unit i).lik_le_one (φ := φ) hu
  cases hi : d.unit i with
  | failed y o =>
    simp only [Unit.lik, Unit.known, Nat.cast_one]
    have := add_one_le_exp (u * exp (level φ y o) - 1)
    have h2 : exp (u * exp (level φ y o) - 1) * exp (-(u * exp (level φ y o))) = exp (-1) := by
      rw [← exp_add]; ring_nf
    rw [← h2]; gcongr; linarith
  | running y o => rw [hi] at one; simpa [Unit.known] using one
  | between yL oL yR oR => rw [hi] at one; simpa [Unit.known] using one
  | foundFailed yR oR => rw [hi] at one; simpa [Unit.known] using one

/-- **Theorem 19a** of `frailty.rst`, the gamma. *(The same, with the fourth derivative near 1 only.)* `L` is
the likelihood of a group with `D` failures, and `M` at least the size of its fourth derivative where
`|u - 1| ≤ r`. -/
theorem gamma_taylor_near {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {θ r M : ℝ}
    (hθ : 0 < θ) (hr : 0 < r) (hr1 : r < 1) (hM : ∀ u, |u - 1| ≤ r → |iteratedDeriv 4 (d.lik φ g) u| ≤ M) :
    let L := d.lik φ g
    let P := 2 * exp (-(r ^ 2 / (2 * θ * (1 + r))))
    let m₈ := θ ^ 4 * (105 + 2380 * θ + 7308 * θ ^ 2 + 5040 * θ ^ 3)
    |∫ u, L u ∂(gammaLaw θ) - (L 1 + θ / 2 * iteratedDeriv 2 L 1 + 2 * θ ^ 2 / 6 * iteratedDeriv 3 L 1)| ≤
      (3 * θ ^ 2 + 6 * θ ^ 3) / 24 * M + P * exp (-(deaths d g : ℝ)) + √(m₈ * P) * (L 1 / r ^ 4 +
        |iteratedDeriv 1 L 1| / r ^ 3 + |iteratedDeriv 2 L 1| / (2 * r ^ 2) + |iteratedDeriv 3 L 1| / (6 * r)) := by
  intro L P m₈
  have := taylor_near (gamma_around hθ.le) hr (P := P) (by positivity) (m₈ := m₈) (by positivity) (gamma_eighth hθ.le)
    (gamma_strays hθ hr hr1) (lik_smooth d φ g) hM
    ((gammaLaw_isFrailty hθ.le).pos.mono fun u hu => lik_le_deaths hd hφ g hu)
  rwa [sizes, abs_of_pos ((d.likely hd hφ g).pos 1 one_pos)] at this

/-- **Theorem 19a**, the lognormal: `L` is `w ↦` the likelihood at `exp w`, and `|w| ≤ r`. -/
theorem lognormal_taylor_near {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {θ r M : ℝ}
    (hθ : 0 < θ) (hr : 0 < r) (hM : ∀ w, |w| ≤ r → |iteratedDeriv 4 (fun w => d.lik φ g (exp w)) w| ≤ M) :
    let L := fun w => d.lik φ g (exp w)
    let P := 2 * exp (-(r ^ 2 / (2 * θ)))
    |∫ u, d.lik φ g u ∂(lognormalLaw θ) - (L 0 + θ / 2 * iteratedDeriv 2 L 0)| ≤
      3 * θ ^ 2 / 24 * M + P * exp (-(deaths d g : ℝ)) + √(105 * θ ^ 4 * P) * (L 0 / r ^ 4 +
        |iteratedDeriv 1 L 0| / r ^ 3 + |iteratedDeriv 2 L 0| / (2 * r ^ 2) + |iteratedDeriv 3 L 0| / (6 * r)) := by
  intro L P
  have := taylor_near (normal_around hθ.le) hr (P := P) (by positivity) (m₈ := 105 * θ ^ 4) (by positivity)
    (normal_eighth hθ.le) (normal_strays hθ hr) ((lik_smooth d φ g).comp (contDiff_exp.of_le le_top))
    (fun w hw => hM w (by simpa using hw)) (ae_of_all _ fun w => lik_le_deaths hd hφ g (exp_pos w))
  rw [sizes, abs_of_pos (show 0 < (d.lik φ g ∘ exp) 0 from (d.likely hd hφ g).pos _ (exp_pos 0))] at this
  rw [lognormal_mean θ (lik_smooth d φ g).continuous]
  simpa [Function.comp_def, L] using this

#print axioms gamma_taylor
#print axioms invGauss_taylor
#print axioms lognormal_taylor
#print axioms gamma_taylor_near
#print axioms lognormal_taylor_near

end Surpyval.FrailtyTaylor
