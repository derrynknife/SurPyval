import SurpyvalProofs.DegradationGamma
import SurpyvalProofs.DegradationInequalities
import SurpyvalProofs.GeneralBest

/-!
# The gamma process: when there is a best answer

Theorem 1 of `degradation_joint.rst`: there is one if and only if the data are not noise-free and have no standstill.
The page takes a sequence and goes to a part of it on which finitely many numbers tend to a limit; here an ultrafilter
does that.
-/

open Filter Topology Set Matrix Real ProbabilityTheory

namespace Surpyval.DegradationGammaExists

open Surpyval.DegradationGammaShape Surpyval.DegradationGammaChance Surpyval.DegradationWiener Surpyval.DegradationGamma
open Surpyval.DegradationWienerExists Surpyval.DegradationInequalities

variable {ι : Type*} [Fintype ι] {q : ℕ}

/-- The data are *noise-free*: some clock `w = (w₀, g)` expects each increment above 0 just as it is, and at most `d` for
each of the others. -/
def NoiseFree (y t : ι → ℝ) (z : ι → Fin q → ℝ) (d : ℝ) : Prop :=
  ∃ (w₀ : ℝ) (g : Fin q → ℝ), (∀ j, 0 < y j → t j * exp (w₀ + g ⬝ᵥ z j) = y j) ∧
    ∀ j, ¬0 < y j → t j * exp (w₀ + g ⬝ᵥ z j) ≤ d

/-- The data have a *standstill*: a direction along which the clock of the increments above 0 stays, no other's rises, and
one falls. -/
def Standstill (y : ι → ℝ) (z : ι → Fin q → ℝ) : Prop :=
  ∃ (c : ℝ) (e : Fin q → ℝ), (∀ j, 0 < y j → c + e ⬝ᵥ z j = 0) ∧ (∀ j, ¬0 < y j → c + e ⬝ᵥ z j ≤ 0) ∧
    ∃ j, ¬0 < y j ∧ c + e ⬝ᵥ z j < 0

variable {y t : ι → ℝ} {z : ι → Fin q → ℝ} {d : ℝ}

/-! ## None -/

/-- **Theorem 1 (none, noise-free)** of degradation_joint.rst. The likelihood has no upper limit. -/
theorem gamma_no_limit_if_noise_free (ht : ∀ j, 0 < t j) (hA : ∃ j, 0 < y j) (hd : 0 < d) (h : NoiseFree y t z d) :
    ∃ (w₀ : ℝ) (g : Fin q → ℝ), Tendsto (fun β => gammaLogLik y t z d (β * exp w₀) β g) atTop atTop := by
  obtain ⟨w₀, g, h1, h2⟩ := h
  refine ⟨w₀, g, ?_⟩
  have hk : ∀ β j, shape t z (β * exp w₀) g j = β * (t j * exp (w₀ + g ⬝ᵥ z j)) := by
    intro β j; unfold shape onClock; rw [exp_add]; ring
  have hY := allRise_pos hA
  -- the part of the shapes goes to infinity, and the others are bounded
  have low : Tendsto (fun β => -(∑ j ∈ above y, log (y j)) - (∑ j ∈ above y, rho (log (β * y j)))
      - (zeros y).card * log 2) atTop atTop := by
    have each : ∀ j ∈ above y, Tendsto (fun β => rho (log (β * y j))) atTop atBot := fun j hj =>
      gamma_rho_right.comp (tendsto_log_atTop.comp (tendsto_id.atTop_mul_const (mem_above.1 hj)))
    have hs : Tendsto (fun β => ∑ j ∈ above y, rho (log (β * y j))) atTop atBot := by
      obtain ⟨j, hj⟩ := hA
      refine Surpyval.GeneralBest.sum_tendsto_atBot _ (C := fun _ => 0) (fun i hi => ?_) (mem_above.2 hj)
        (each j (mem_above.2 hj))
      exact (each i hi).eventually (eventually_le_atBot 0)
    have := (tendsto_neg_atBot_atTop.comp hs)
    refine (tendsto_atTop_add_const_left _ (-(∑ j ∈ above y, log (y j)) - (zeros y).card * log 2) this).congr
      fun β => ?_
    simp only [Function.comp]; ring
  refine tendsto_atTop_mono' _ ?_ low
  filter_upwards [eventually_gt_atTop 0] with β hβ
  have hα : 0 < β * exp w₀ := by positivity
  have hp := gamma_in_parts (z := z) ht hA hd hα hβ g
  have hK : allShape y t z (β * exp w₀) g = β * allRise y := by
    unfold allShape allRise
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j hj => by rw [hk, h1 j (mem_above.1 hj)]
  have hD : entropy (above y) (fun j => shape t z (β * exp w₀) g j / allShape y t z (β * exp w₀) g)
      (fun j => y j / allRise y) = 0 := by
    refine Finset.sum_eq_zero fun j hj => ?_
    show shape t z (β * exp w₀) g j / allShape y t z (β * exp w₀) g * _ = 0
    beta_reduce
    rw [hK, hk, h1 j (mem_above.1 hj), mul_div_mul_left _ _ hβ.ne', div_self (div_pos (mem_above.1 hj) hY).ne', log_one,
      mul_zero]
  have hr : bend (β * allRise y / allShape y t z (β * exp w₀) g) = 0 := by
    rw [hK, div_self (by positivity)]; simp [bend]
  have hR : ∑ j ∈ above y, rho (log (shape t z (β * exp w₀) g j)) = ∑ j ∈ above y, rho (log (β * y j)) :=
    Finset.sum_congr rfl fun j hj => by rw [hk, h1 j (mem_above.1 hj)]
  have hZ : -((zeros y).card * log 2) ≤ ∑ j ∈ zeros y, log (chance (shape t z (β * exp w₀) g j) (β * d)) := by
    have : ∑ _j ∈ zeros y, -log 2 = -((zeros y).card * log 2) := by simp
    rw [← this]
    refine Finset.sum_le_sum fun j hj => ?_
    have hs := shape_pos (z := z) ht hα g j
    have h3 : shape t z (β * exp w₀) g j ≤ β * d := by
      rw [hk]; exact mul_le_mul_of_nonneg_left (h2 j (mem_zeros.1 hj)) hβ.le
    have h4 : (2 : ℝ)⁻¹ ≤ chance (shape t z (β * exp w₀) g j) (β * d) := by
      have := (gamma_chance_mean hs).trans (chance_mono hs h3)
      linarith
    rw [← log_inv]
    exact log_le_log (by norm_num) h4
  rw [hD, hr, hR] at hp
  linarith

/-- **Theorem 1 (none, standstill)** of degradation_joint.rst. From any point the likelihood rises along the direction, so
no point is the best. -/
theorem gamma_none_if_standstill (ht : ∀ j, 0 < t j) (hd : 0 < d) (h : Standstill y z) :
    ¬∃ α β g, IsGammaBest y t z d α β g := by
  rintro ⟨α, β, g, hα, hβ, hb⟩
  obtain ⟨c, e, h1, h2, j₀, hj₀, h3⟩ := h
  have hα' : 0 < α * exp c := by positivity
  refine absurd (hb (α * exp c) β (g + e) hα' hβ) (not_le.2 ?_)
  have hk : ∀ j, shape t z (α * exp c) (g + e) j = shape t z α g j * exp (c + e ⬝ᵥ z j) := by
    intro j; unfold shape onClock; rw [add_dotProduct, exp_add, exp_add]; ring
  unfold gammaLogLik
  have hs1 : ∑ j ∈ above y, log (gammaPDFReal (shape t z (α * exp c) (g + e) j) β (y j))
      = ∑ j ∈ above y, log (gammaPDFReal (shape t z α g j) β (y j)) :=
    Finset.sum_congr rfl fun j hj => by rw [hk, h1 j (mem_above.1 hj), exp_zero, mul_one]
  rw [hs1]
  have pos := fun j => shape_pos (z := z) ht hα g j
  have pos' := fun j => shape_pos (z := z) ht hα' (g + e) j
  have hx := mul_pos hβ hd
  refine (add_lt_add_iff_left _).2 (Finset.sum_lt_sum (fun j hj => ?_) ⟨j₀, mem_zeros.2 hj₀, ?_⟩)
  · rw [gamma_cdf_eq_chance (pos j) hβ hd.le, gamma_cdf_eq_chance (pos' j) hβ hd.le]
    refine log_le_log (chance_pos (pos j) hx) (chance_anti (pos' j) ?_ hx)
    rw [hk]
    exact mul_le_of_le_one_right (pos j).le (exp_le_one_iff.2 (h2 j (mem_zeros.1 hj)))
  · rw [gamma_cdf_eq_chance (pos j₀) hβ hd.le, gamma_cdf_eq_chance (pos' j₀) hβ hd.le]
    refine log_lt_log (chance_pos (pos j₀) hx) (gamma_chance_falls (pos' j₀) ?_ hx)
    rw [hk]
    exact mul_lt_of_lt_one_right (pos j₀) (exp_lt_one_iff.2 h3)

/-! ## One -/

/-- The negative log-likelihood in `log alpha`, `log beta` and `g`. -/
noncomputable def gammaCost (y t : ι → ℝ) (z : ι → Fin q → ℝ) (d : ℝ) (p : ℝ × ℝ × (Fin q → ℝ)) : ℝ :=
  -gammaLogLik y t z d (exp p.1) (exp p.2.1) p.2.2

lemma part_above_continuous {X : Type*} [TopologicalSpace X] {k b : X → ℝ} (hk : Continuous k) (hp : ∀ x, 0 < k x)
    (hb : Continuous b) {y : ℝ} (hy : 0 < y) : Continuous fun x => log (gammaPDFReal (k x) (exp (b x)) y) := by
  have e : (fun x => log (gammaPDFReal (k x) (exp (b x)) y)) = fun x =>
      -(rho (log (k x)) + k x * log (k x) - k x) + k x * b x + (k x - 1) * log y - exp (b x) * y := by
    funext x; rw [log_gammaPDF (hp x) (exp_pos _) hy, log_exp]
  rw [e]
  have hl : Continuous fun x => log (k x) := hk.log fun x => (hp x).ne'
  have hr : Continuous fun x => rho (log (k x)) := rho_continuous.comp hl
  exact ((((hr.add (hk.mul hl)).sub hk).neg.add (hk.mul hb)).add ((hk.sub continuous_const).mul continuous_const)).sub
    (hb.rexp.mul continuous_const)

lemma part_zero_continuous {X : Type*} [TopologicalSpace X] {k b : X → ℝ} (hk : Continuous k) (hp : ∀ x, 0 < k x)
    (hb : Continuous b) (hd : 0 < d) : Continuous fun x => log (cdf (gammaMeasure (k x) (exp (b x))) d) := by
  have e : (fun x => log (cdf (gammaMeasure (k x) (exp (b x))) d)) = fun x => log (chance (k x) (exp (b x) * d)) := by
    funext x; rw [gamma_cdf_eq_chance (hp x) (exp_pos _) hd.le]
  rw [e]
  refine Continuous.log ?_ fun x => (chance_pos (hp x) (by positivity)).ne'
  refine continuous_iff_continuousAt.2 fun x => ?_
  have h2 : ContinuousAt (fun x => (k x, exp (b x) * d)) x := (hk.prodMk (hb.rexp.mul continuous_const)).continuousAt
  have h3 := gamma_chance_continuous (hp x) (mul_pos (exp_pos (b x)) hd)
  have h4 := Filter.Tendsto.comp (f := fun x => (k x, exp (b x) * d)) (g := fun p : ℝ × ℝ => chance p.1 p.2)
    h3.tendsto h2.tendsto
  exact h4

lemma gammaCost_continuous (ht : ∀ j, 0 < t j) (hd : 0 < d) : Continuous (gammaCost y t z d) := by
  have hk : ∀ j, Continuous fun p : ℝ × ℝ × (Fin q → ℝ) => shape t z (exp p.1) p.2.2 j := fun j => by
    unfold shape onClock dotProduct; fun_prop
  have hp : ∀ j (p : ℝ × ℝ × (Fin q → ℝ)), 0 < shape t z (exp p.1) p.2.2 j := fun j p => shape_pos ht (exp_pos _) _ j
  have hb : Continuous fun p : ℝ × ℝ × (Fin q → ℝ) => p.2.1 := continuous_snd.fst
  unfold gammaCost gammaLogLik
  exact ((continuous_finsetSum _ fun j hj => part_above_continuous (hk j) (hp j) hb (mem_above.1 hj)).add
    (continuous_finsetSum _ fun j _ => part_zero_continuous (hk j) (hp j) hb hd)).neg

/-- `bend` is at least its value at the ends outside an interval around 1. -/
lemma bend_far {a b : ℝ} (ha : 0 < a) (ha1 : a < 1) (hb1 : 1 < b) {r : ℝ} (hr : 0 < r) (h : r ≤ a ∨ b ≤ r) :
    min (bend a) (bend b) ≤ bend r := by
  have hd : ∀ x, 0 < x → HasDerivAt bend (1 - 1 / x) x := fun x hx => by
    have := ((hasDerivAt_id' x).sub_const 1).fun_sub (hasDerivAt_log hx.ne')
    rwa [← one_div] at this
  have hc : ContinuousOn bend (Ioi 0) := fun x hx => (hd x hx).continuousAt.continuousWithinAt
  rcases h with h | h
  · refine (min_le_left _ _).trans ?_
    have : AntitoneOn bend (Ioc 0 1) := by
      refine antitoneOn_of_deriv_nonpos (convex_Ioc 0 1) (hc.mono Ioc_subset_Ioi_self) ?_ ?_ <;> intro x hx <;>
        rw [interior_Ioc] at hx
      · exact (hd x hx.1).differentiableAt.differentiableWithinAt
      · rw [(hd x hx.1).deriv]; linarith [(one_le_div hx.1).2 hx.2.le]
    exact this ⟨hr, h.trans ha1.le⟩ ⟨ha, ha1.le⟩ h
  · refine (min_le_right _ _).trans ?_
    have : MonotoneOn bend (Ici 1) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 1) (hc.mono fun x hx => mem_Ioi.2 (lt_of_lt_of_le one_pos (mem_Ici.1 hx))) ?_ ?_ <;>
        intro x hx <;> rw [interior_Ici] at hx <;> have hx : 1 < x := hx
      · exact (hd x (by linarith)).differentiableAt.differentiableWithinAt
      · rw [(hd x (by linarith)).deriv]; linarith [(div_le_one (by linarith : 0 < x)).2 hx.le]
    exact this hb1.le (hb1.le.trans h) h

/-- Where the chance of an increment of 0 is not too small, its shape is bounded. -/
lemma shape_bounded_of_chance (x : ℝ) (hx : 0 < x) (M : ℝ) : ∃ C, 0 < C ∧ ∀ k, C ≤ k → M < -log (chance k x) := by
  have h1 : Tendsto (fun k : ℝ => x - k + k * log (k / x)) atTop atTop := by
    have a : Tendsto (fun k : ℝ => log (k / x) - 1) atTop atTop :=
      tendsto_atTop_add_const_right _ (-1) (tendsto_log_atTop.comp (tendsto_id.atTop_div_const hx))
    refine (tendsto_atTop_add_const_left _ x (tendsto_id.atTop_mul_atTop₀ a)).congr fun k => ?_
    simp only [id]; ring
  obtain ⟨C, hC⟩ := eventually_atTop.1 ((h1.eventually (eventually_gt_atTop M)).and (eventually_gt_atTop x))
  refine ⟨C, hx.trans (hC C le_rfl).2, fun k hk => lt_of_lt_of_le (hC k hk).1 ?_⟩
  have h2 := gamma_chance_small hx (hC k hk).2
  have hk0 : 0 < k := hx.trans (hC k hk).2
  refine le_trans (le_of_eq ?_) h2
  rw [show log (x / k) = -log (k / x) by rw [← log_inv, inv_div]]
  field_simp
  ring

/-- What `bend r ≤ B` says of `log r`. -/
lemma log_bounded_of_bend {r B : ℝ} (hr : 0 < r) (h : bend r ≤ B) : -(B + 1) ≤ log r ∧ log r ≤ log (2 * (B + 1)) := by
  unfold bend at h
  have h1 := log_le_sub_one_of_pos (half_pos hr)
  rw [log_div hr.ne' two_ne_zero] at h1
  have h2 : log 2 < 1 := by linarith [log_two_lt_d9]
  exact ⟨by linarith, log_le_log hr (by linarith)⟩

/-- `c + e ⬝ᵥ z j`, as a linear function of `(c, e)`. -/
noncomputable def lineAt (z : ι → Fin q → ℝ) (j : ι) : ℝ × (Fin q → ℝ) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun v => v.1 + v.2 ⬝ᵥ z j
      map_add' := fun v w => by simp only [Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
      map_smul' := fun r v => by simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul, RingHom.id_apply]; ring }

omit [Fintype ι] in
lemma lineAt_apply (z : ι → Fin q → ℝ) (j : ι) (v : ℝ × (Fin q → ℝ)) : lineAt z j v = v.1 + v.2 ⬝ᵥ z j := rfl

/-- Without a standstill the clocks that leave every bounded set are seen by some increment. -/
lemma clocks_seen (hz : Spans z) (hs : ¬Standstill y z) : ∃ m > 0, ∀ v : ℝ × (Fin q → ℝ),
    m * ‖v‖ ≤ (∑ j ∈ above y, |lineAt z j v|) + ∑ j ∈ zeros y, max (lineAt z j v) 0 := by
  refine least_multiple_of_norm (by fun_prop) (fun r v hr => ?_) fun v hv => ?_
  · rw [mul_add, Finset.mul_sum, Finset.mul_sum]
    congr 1 <;> refine Finset.sum_congr rfl fun j _ => ?_
    · rw [map_smul, smul_eq_mul, abs_mul, abs_of_nonneg hr]
    · rw [map_smul, smul_eq_mul, mul_max_of_nonneg _ _ hr, mul_zero]
  · have n1 : 0 ≤ ∑ j ∈ above y, |lineAt z j v| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have n2 : 0 ≤ ∑ j ∈ zeros y, max (lineAt z j v) 0 := Finset.sum_nonneg fun _ _ => le_max_right _ _
    refine lt_of_le_of_ne (add_nonneg n1 n2) fun he => hv ?_
    have e1 : ∑ j ∈ above y, |lineAt z j v| = 0 := by linarith
    have e2 : ∑ j ∈ zeros y, max (lineAt z j v) 0 = 0 := by linarith
    have h1 : ∀ j, 0 < y j → v.1 + v.2 ⬝ᵥ z j = 0 := fun j hj =>
      abs_eq_zero.1 ((Finset.sum_eq_zero_iff_of_nonneg fun _ _ => abs_nonneg _).1 e1 j (mem_above.2 hj))
    have h2 : ∀ j, ¬0 < y j → v.1 + v.2 ⬝ᵥ z j ≤ 0 := fun j hj =>
      max_eq_right_iff.1 ((Finset.sum_eq_zero_iff_of_nonneg fun _ _ => le_max_right _ _).1 e2 j (mem_zeros.2 hj))
    have h3 : ∀ j, v.1 + v.2 ⬝ᵥ z j = 0 := fun j => by
      by_cases hj : 0 < y j
      · exact h1 j hj
      · by_contra hne
        exact hs ⟨v.1, v.2, h1, h2, j, hj, lt_of_le_of_ne (h2 j hj) hne⟩
    obtain ⟨a, b⟩ := hz v.1 v.2 h3
    exact Prod.ext a b

/-- Clocks that come as near as one likes to a noise-free one: then one is noise-free. -/
lemma noiseFree_of_nearly (ht : ∀ j, 0 < t j) (hd : 0 < d)
    (h : ∀ ε > 0, ∃ v : ℝ × (Fin q → ℝ), (∀ j, 0 < y j → |log (t j) + lineAt z j v - log (y j)| ≤ ε) ∧
      ∀ j, ¬0 < y j → log (t j) + lineAt z j v ≤ log d + ε) : NoiseFree y t z d := by
  classical
  obtain ⟨v, hv⟩ := solved_of_nearly_solved ((Finset.univ : Finset ι).disjSum (above y))
    (Sum.elim (lineAt z) fun j => -lineAt z j)
    (Sum.elim (fun j => (if 0 < y j then log (y j) else log d) - log (t j)) fun j => -(log (y j) - log (t j)))
    fun ε hε => by
      obtain ⟨v, h1, h2⟩ := h ε hε
      refine ⟨v, fun i hi => ?_⟩
      rcases Finset.mem_disjSum.1 hi with ⟨j, _, rfl⟩ | ⟨j, hj, rfl⟩
      · by_cases hj : 0 < y j
        · simp only [Sum.elim_inl, ite_eq_left hj]; linarith [(abs_le.1 (h1 j hj)).2]
        · simp only [Sum.elim_inl, ite_eq_right hj]; linarith [h2 j hj]
      · show -(lineAt z j v) ≤ -(log (y j) - log (t j)) + ε
        linarith [(abs_le.1 (h1 j (mem_above.1 hj))).1]
  have a : ∀ j, lineAt z j v ≤ (if 0 < y j then log (y j) else log d) - log (t j) := fun j =>
    hv (Sum.inl j) (Finset.mem_disjSum.2 (Or.inl ⟨j, Finset.mem_univ _, rfl⟩))
  have b : ∀ j, 0 < y j → -lineAt z j v ≤ -(log (y j) - log (t j)) := fun j hj =>
    hv (Sum.inr j) (Finset.mem_disjSum.2 (Or.inr ⟨j, mem_above.2 hj, rfl⟩))
  refine ⟨v.1, v.2, fun j hj => ?_, fun j hj => ?_⟩
  · have a := a j
    rw [ite_eq_left hj] at a
    have e : v.1 + v.2 ⬝ᵥ z j = log (y j) - log (t j) := le_antisymm a (by have := b j hj; rw [lineAt_apply] at this; linarith)
    rw [e, exp_sub, exp_log hj, exp_log (ht j)]
    field_simp [(ht j).ne']
  · have a := a j
    rw [ite_eq_right hj] at a
    calc t j * exp (v.1 + v.2 ⬝ᵥ z j) ≤ t j * exp (log d - log (t j)) :=
          mul_le_mul_of_nonneg_left (exp_le_exp.2 a) (ht j).le
      _ = d := by rw [exp_sub, exp_log hd, exp_log (ht j)]; field_simp [(ht j).ne']

end Surpyval.DegradationGammaExists

#print axioms Surpyval.DegradationGammaExists.gamma_no_limit_if_noise_free
#print axioms Surpyval.DegradationGammaExists.gamma_none_if_standstill
