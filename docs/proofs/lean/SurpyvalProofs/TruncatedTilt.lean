import SurpyvalProofs.TruncatedDefinitions

/-!
# The Gamma, the Beta and the InverseGaussian of truncated.rst

On the log of the age, or for the Beta the log odds of it, the density of a member is `exp (ψ y)` but for a constant, with `ψ` linear in the two
parameters: `ψ = u A y - v C y + w y` (`Tilt`).

* Gamma: `u y - v exp y`, `u` the shape and `v` the rate;
* Beta: `u y - (u + v) log (1 + exp y)`, `u` and `v` the two shapes;
* InverseGaussian: `-u exp (-y) - v exp y - y / 2`.

A row adds the log of the integral over what is known (or of the density) less that of the integral over its window. The log of an integral of `exp ψ` over
any set is convex in the parameters (`logMass_convex`), strictly if `ψ` changes by more than a constant (`logMass_strict`).
-/

open Real Set MeasureTheory

namespace Surpyval.TruncatedTilt

open TruncatedDefinitions

/-- What the parameters multiply, and the rest. -/
structure Tilt where
  A : ℝ → ℝ
  C : ℝ → ℝ
  w : ℝ → ℝ
  contA : Continuous A
  contC : Continuous C
  contw : Continuous w

/-- The log of the density, but for a constant. -/
def Tilt.psi (T : Tilt) (θ : ℝ × ℝ) (y : ℝ) : ℝ := θ.1 * T.A y - θ.2 * T.C y + T.w y

lemma Tilt.cont_psi (T : Tilt) (θ : ℝ × ℝ) : Continuous (T.psi θ) := ((continuous_const.mul T.contA).sub (continuous_const.mul T.contC)).add T.contw

/-- The times from `p` to `q`. -/
def stretch (p q : EReal) : Set ℝ := {y | p < y ∧ (y : EReal) < q}

lemma isOpen_stretch (p q : EReal) : IsOpen (stretch p q) :=
  (isOpen_Ioi.preimage continuous_coe_real_ereal).inter (isOpen_Iio.preimage continuous_coe_real_ereal)

lemma stretch_nonempty {p q : EReal} (h : p < q) : (stretch p q).Nonempty := by
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp h; exact ⟨x, h1, h2⟩

/-- The integral of `exp ψ` over a stretch. -/
noncomputable def Tilt.mass (T : Tilt) (θ : ℝ × ℝ) (p q : EReal) : ℝ := ∫ y in stretch p q, exp (T.psi θ y)

/-- The parameters at which that integral is finite. -/
def Tilt.Finite (T : Tilt) (p q : EReal) : Set (ℝ × ℝ) := {θ | IntegrableOn (fun y => exp (T.psi θ y)) (stretch p q)}

noncomputable def Tilt.seen (T : Tilt) (θ : ℝ × ℝ) : LineSeen → ℝ
  | .at y => exp (T.psi θ y)
  | .within p q => T.mass θ p q

/-- What a row adds. -/
noncomputable def Tilt.add (T : Tilt) (θ : ℝ × ℝ) (row : LineRow) : ℝ := row.n * (log (T.seen θ row.seen) - log (T.mass θ row.l row.r))

noncomputable def Tilt.lik {ι : Type*} [Fintype ι] (T : Tilt) (D : ι → LineRow) (θ : ℝ × ℝ) : ℝ := ∑ i, T.add θ (D i)

noncomputable def gamma : Tilt := ⟨fun y => y, fun y => exp y, fun _ => 0, by fun_prop, by fun_prop, by fun_prop⟩

noncomputable def beta : Tilt := ⟨fun y => y - log (1 + exp y), fun y => log (1 + exp y), fun _ => 0,
  continuous_id.sub ((by fun_prop : Continuous fun y : ℝ => 1 + exp y).log fun y => by positivity), (by fun_prop : Continuous fun y : ℝ => 1 + exp y).log fun y => by positivity, by fun_prop⟩

noncomputable def inverseGaussian : Tilt := ⟨fun y => -exp (-y), fun y => exp y, fun y => -(y / 2), by fun_prop, by fun_prop, by fun_prop⟩

/-! ## The log of an integral is convex -/

variable {T : Tilt} {p q : EReal} {θ θ' : ℝ × ℝ}

lemma mass_pos (h : p < q) (hi : θ ∈ T.Finite p q) : 0 < T.mass θ p q := by
  have := (isOpen_stretch p q).measure_pos volume (stretch_nonempty h)
  refine (setIntegral_pos_iff_support_of_nonneg_ae (.of_forall fun y => (exp_pos _).le) hi).mpr ?_
  have e : Function.support (fun y => exp (T.psi θ y)) = univ := eq_univ_of_forall fun y => (exp_pos _).ne'
  rwa [e, univ_inter]

lemma psi_line (s t : ℝ) (y : ℝ) (h : s + t = 1) : T.psi (s • θ + t • θ') y = s * T.psi θ y + t * T.psi θ' y := by
  obtain rfl : t = 1 - s := by linarith
  simp only [Tilt.psi, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

lemma exp_line (s t x y : ℝ) (hs : 0 ≤ s) (ht : 0 ≤ t) (h : s + t = 1) : exp (s * x + t * y) ≤ s * exp x + t * exp y := by
  simpa using convexOn_exp.2 (mem_univ x) (mem_univ y) hs ht h

lemma finite_convex (T : Tilt) (p q : EReal) : Convex ℝ (T.Finite p q) := fun x hx y hy s t hs ht hst => by
  have hm : AEStronglyMeasurable (fun z => exp (T.psi (s • x + t • y) z)) (volume.restrict (stretch p q)) := (continuous_exp.comp (T.cont_psi _)).aestronglyMeasurable
  refine Integrable.mono' ((Integrable.const_mul hx s).add (Integrable.const_mul hy t)) hm (.of_forall fun z => ?_)
  rw [norm_eq_abs, abs_exp, psi_line s t z hst]
  exact exp_line s t _ _ hs ht hst

/-- The step that both statements take: at the member between two others the density over the weighted product is at most the weighted sum. -/
lemma mass_line (h : p < q) (hx : θ ∈ T.Finite p q) (hy : θ' ∈ T.Finite p q) {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) (hst : s + t = 1) (y : ℝ) :
    exp (T.psi (s • θ + t • θ') y) ≤ exp (s * log (T.mass θ p q) + t * log (T.mass θ' p q)) * (s * (exp (T.psi θ y) / T.mass θ p q) + t * (exp (T.psi θ' y) / T.mass θ' p q)) := by
  have X := mass_pos h hx
  have Y := mass_pos h hy
  have := exp_line s t (T.psi θ y - log (T.mass θ p q)) (T.psi θ' y - log (T.mass θ' p q)) hs ht hst
  rw [exp_sub, exp_sub, exp_log X, exp_log Y] at this
  refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left this (exp_pos _).le)
  rw [psi_line s t y hst, ← exp_add]; congr 1; ring

lemma integral_line (h : p < q) (hx : θ ∈ T.Finite p q) (hy : θ' ∈ T.Finite p q) {s t : ℝ} (hst : s + t = 1) :
    IntegrableOn (fun y => s * (exp (T.psi θ y) / T.mass θ p q) + t * (exp (T.psi θ' y) / T.mass θ' p q)) (stretch p q) ∧
      ∫ y in stretch p q, (s * (exp (T.psi θ y) / T.mass θ p q) + t * (exp (T.psi θ' y) / T.mass θ' p q)) = 1 := by
  have X := mass_pos h hx
  have Y := mass_pos h hy
  have i1 : IntegrableOn (fun y => s * (exp (T.psi θ y) / T.mass θ p q)) (stretch p q) := (Integrable.div_const hx _).const_mul s
  have i2 : IntegrableOn (fun y => t * (exp (T.psi θ' y) / T.mass θ' p q)) (stretch p q) := (Integrable.div_const hy _).const_mul t
  refine ⟨i1.add i2, ?_⟩
  rw [integral_add i1 i2, integral_const_mul, integral_const_mul, integral_div, integral_div]
  change s * (T.mass θ p q / T.mass θ p q) + t * (T.mass θ' p q / T.mass θ' p q) = 1
  rw [div_self X.ne', div_self Y.ne', mul_one, mul_one, hst]

/-- **The log of the integral of `exp ψ` over a stretch is convex in the parameters** (Hölder's inequality). -/
theorem logMass_convex (T : Tilt) (h : p < q) : ConvexOn ℝ (T.Finite p q) fun θ => log (T.mass θ p q) := by
  refine ⟨finite_convex T p q, fun x hx y hy s t hs ht hst => ?_⟩
  obtain ⟨i, e⟩ := integral_line h hx hy hst
  have hz := finite_convex T p q hx hy hs ht hst
  have : T.mass (s • x + t • y) p q ≤ exp (s * log (T.mass x p q) + t * log (T.mass y p q)) := by
    have := integral_mono hz (i.const_mul (exp (s * log (T.mass x p q) + t * log (T.mass y p q)))) fun z => mass_line h hx hy hs ht hst z
    rwa [integral_const_mul, e, mul_one] at this
  simpa using (log_le_iff_le_exp (mass_pos h hz)).mpr this

/-- **Strictly**, between two members whose `ψ` differ by more than a constant on the stretch. -/
theorem logMass_strict (T : Tilt) (h : p < q) (hx : θ ∈ T.Finite p q) (hy : θ' ∈ T.Finite p q)
    (hne : ∃ y ∈ stretch p q, ∃ z ∈ stretch p q, T.psi θ y - T.psi θ' y ≠ T.psi θ z - T.psi θ' z) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    log (T.mass (s • θ + t • θ') p q) < s * log (T.mass θ p q) + t * log (T.mass θ' p q) := by
  obtain ⟨i, e⟩ := integral_line h hx hy hst
  have hz := finite_convex T p q hx hy hs.le ht.le hst
  have X := mass_pos h hx
  have Y := mass_pos h hy
  set K := exp (s * log (T.mass θ p q) + t * log (T.mass θ' p q)) with hK
  let g : ℝ → ℝ := fun y => K * (s * (exp (T.psi θ y) / T.mass θ p q) + t * (exp (T.psi θ' y) / T.mass θ' p q)) - exp (T.psi (s • θ + t • θ') y)
  have g0 : ∀ y, 0 ≤ g y := fun y => sub_nonneg.mpr (mass_line h hx hy hs.le ht.le hst y)
  have gi : IntegrableOn g (stretch p q) := (i.const_mul K).sub hz
  have gc : Continuous g := by
    have c1 := continuous_exp.comp (T.cont_psi θ)
    have c2 := continuous_exp.comp (T.cont_psi θ')
    have c3 := continuous_exp.comp (T.cont_psi (s • θ + t • θ'))
    exact (continuous_const.mul ((continuous_const.mul (c1.div_const _)).add (continuous_const.mul (c2.div_const _)))).sub c3
  -- somewhere the step is strict
  obtain ⟨y, hy', hg⟩ : ∃ y ∈ stretch p q, 0 < g y := by
    by_contra hc
    push Not at hc
    have eq : ∀ y ∈ stretch p q, T.psi θ y - log (T.mass θ p q) = T.psi θ' y - log (T.mass θ' p q) := fun y hy' => by
      by_contra hne'
      have := strictConvexOn_exp.2 (mem_univ (T.psi θ y - log (T.mass θ p q))) (mem_univ (T.psi θ' y - log (T.mass θ' p q))) hne' hs ht hst
      simp only [smul_eq_mul] at this
      rw [exp_sub, exp_sub, exp_log X, exp_log Y] at this
      have k := mul_lt_mul_of_pos_left this (exp_pos (s * log (T.mass θ p q) + t * log (T.mass θ' p q)))
      rw [← exp_add, show s * log (T.mass θ p q) + t * log (T.mass θ' p q) + (s * (T.psi θ y - log (T.mass θ p q)) + t * (T.psi θ' y - log (T.mass θ' p q))) =
        s * T.psi θ y + t * T.psi θ' y by ring, ← psi_line s t y hst] at k
      exact absurd (hc y hy') (not_le.mpr (sub_pos.mpr k))
    obtain ⟨y, h1, z, h2, hne⟩ := hne
    exact hne (by linarith [eq y h1, eq z h2])
  have pos : 0 < ∫ y in stretch p q, g y := by
    refine (setIntegral_pos_iff_support_of_nonneg_ae (.of_forall g0) gi).mpr ?_
    have o : IsOpen (Function.support g ∩ stretch p q) := (isOpen_ne_fun gc continuous_const).inter (isOpen_stretch p q)
    exact o.measure_pos volume ⟨y, hg.ne', hy'⟩
  rw [integral_sub (i.const_mul K) hz, integral_const_mul, e, mul_one] at pos
  exact (log_lt_iff_lt_exp (mass_pos h hz)).mpr (sub_pos.mp pos)

end Surpyval.TruncatedTilt
