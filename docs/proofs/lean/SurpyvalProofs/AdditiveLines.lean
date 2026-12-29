import SurpyvalProofs.AdditiveHighest

/-!
# Additive hazards with an Exponential or a Rayleigh baseline: exactly when there is a best answer

Theorem A12 of `docs/proofs/additive_distributional.rst`, with Lemma A2. The hazard of a unit is `λ g(t) + β ⬝ᵥ z`, with `g = 1` for the Exponential and
`g(t) = t` for the Rayleigh. Rows are failures at known ages, units found failed between two ages, and units still running, each under watch from an age of its
own (`EveryRow`). No window has an end. Any parameters can be held at values: the parameters are then a point `v0` and what a space `W` of directions adds to it;
with nothing held `W` is everything.

`λ = 0` is allowed here, as on the page. There the model is no member of the family.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveLines

/-! ## The data -/

/-- What is known of a unit after the age until which it was seen alive. -/
inductive Known where
  /-- it failed at that age -/
  | failed
  /-- it was found failed at the age `b` -/
  | foundBy (b : ℝ)
  /-- nothing more: it was still running -/
  | running

/-- A row: `n` units under watch from the age `e` (0 if from the start), seen alive until `a`, with the covariates `z`. A unit found failed at its first look has
`a = e`. -/
structure EveryRow (p : ℕ) where
  n : ℝ
  e : ℝ
  a : ℝ
  known : Known
  z : Fin p → ℝ

/-- A row makes sense: a weight above 0, and ages in order. -/
def EveryRow.Legal {p : ℕ} (r : EveryRow p) : Prop :=
  0 < r.n ∧ 0 ≤ r.e ∧ r.e ≤ r.a ∧ match r.known with
    | .failed => r.e < r.a
    | .foundBy b => r.a < b
    | .running => True

/-! ## The model -/

/-- The two baselines whose hazard is a line. -/
inductive Line where
  /-- `Exponential`: the hazard is `λ` -/
  | exponential
  /-- `Rayleigh`: the hazard is `λ t`, `λ = 1 / σ ^ 2` -/
  | rayleigh

/-- The hazard of the baseline at `λ = 1`. -/
def Line.g : Line → ℝ → ℝ
  | exponential, _ => 1
  | rayleigh, t => t

/-- Its cumulative hazard. -/
noncomputable def Line.G : Line → ℝ → ℝ
  | exponential, t => t
  | rayleigh, t => t ^ 2 / 2

/-- The parameters: `λ` and the coefficients `β`. -/
abbrev Par (p : ℕ) := ℝ × (Fin p → ℝ)

variable {p : ℕ}

/-- The line `v ↦ λ k + t β ⬝ᵥ z` in the parameters. -/
def lin (k t : ℝ) (z : Fin p → ℝ) : Par p →ₗ[ℝ] ℝ where
  toFun v := v.1 * k + t * (v.2 ⬝ᵥ z)
  map_add' u v := by simp only [Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
  map_smul' c v := by simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul, RingHom.id_apply]; ring

/-- The hazard at the age `t` of a unit with the covariates `z`, `h_i(t)`. It is linear in the parameters. -/
def hazAt (L : Line) (z : Fin p → ℝ) (t : ℝ) : Par p →ₗ[ℝ] ℝ := lin (L.g t) 1 z

/-- The cumulative hazard at the age `t`, `H_i(t)`. -/
noncomputable def cumAt (L : Line) (z : Fin p → ℝ) (t : ℝ) : Par p →ₗ[ℝ] ℝ := lin (L.G t) t z

lemma hazAt_apply (L : Line) (z : Fin p → ℝ) (t : ℝ) (v : Par p) : hazAt L z t v = v.1 * L.g t + v.2 ⬝ᵥ z := by
  change v.1 * L.g t + 1 * (v.2 ⬝ᵥ z) = _; rw [one_mul]

lemma cumAt_apply (L : Line) (z : Fin p → ℝ) (t : ℝ) (v : Par p) : cumAt L z t v = v.1 * L.G t + t * (v.2 ⬝ᵥ z) := rfl

/-- The hazard summed over the time that the unit was seen alive, `Λ_i`. -/
noncomputable def EveryRow.alive (L : Line) (r : EveryRow p) : Par p →ₗ[ℝ] ℝ := cumAt L r.z r.a - cumAt L r.z r.e

/-- What tells of the failure: `h_i(a_i)` of a unit that failed at a known age, `u_i = H_i(b_i) - H_i(a_i)` of one found failed. -/
noncomputable def EveryRow.dead (L : Line) (r : EveryRow p) : Par p →ₗ[ℝ] ℝ :=
  match r.known with
  | .failed => hazAt L r.z r.a
  | .foundBy b => cumAt L r.z b - cumAt L r.z r.a
  | .running => 0

/-- What that adds to the log-likelihood: the log of the hazard, or the log of the chance to fail in the range, `log (1 - e ^ (-u))`. -/
noncomputable def EveryRow.gain (r : EveryRow p) (y : ℝ) : ℝ :=
  match r.known with
  | .failed => log y
  | .foundBy _ => log (1 - exp (-y))
  | .running => 0

/-- The log-likelihood. -/
noncomputable def logLik {ι : Type*} [Fintype ι] (L : Line) (D : ι → EveryRow p) (v : Par p) : ℝ :=
  ∑ i, (D i).n * (D i).gain ((D i).dead L v) - ∑ i, (D i).n * (D i).alive L v

/-- The limits that the package sets for a row: no cumulative hazard below 0 at the ages `e`, `a` and `b`, and no hazard below 0 at `a` and `b`; but at an `a`
that is the age of entry of a unit found failed nothing is asked of the hazard. -/
def EveryRow.Allows (L : Line) (r : EveryRow p) (v : Par p) : Prop :=
  0 ≤ cumAt L r.z r.e v ∧ 0 ≤ cumAt L r.z r.a v ∧
    match r.known with
    | .foundBy b => (r.e < r.a → 0 ≤ hazAt L r.z r.a v) ∧ 0 ≤ hazAt L r.z b v ∧ 0 ≤ cumAt L r.z b v
    | _ => 0 ≤ hazAt L r.z r.a v

variable {ι : Type*}

/-- The support `S`: `λ` is not below 0, and each row's limits hold. -/
def InSupport (L : Line) (D : ι → EveryRow p) (v : Par p) : Prop := 0 ≤ v.1 ∧ ∀ i, (D i).Allows L v

/-- The log-likelihood is a number: in the support, with a hazard above 0 for each failure and a chance above 0 for each unit found failed. -/
def Finite (L : Line) (D : ι → EveryRow p) (v : Par p) : Prop :=
  InSupport L D v ∧ ∀ i, (D i).known ≠ .running → 0 < (D i).dead L v

/-- A best answer among the parameters `v0 + W`, with `λ = 0` allowed. -/
def IsLineBest [Fintype ι] (L : Line) (D : ι → EveryRow p) (v0 : Par p) (W : Submodule ℝ (Par p)) (v : Par p) : Prop :=
  (v - v0 ∈ W ∧ Finite L D v) ∧ ∀ w, w - v0 ∈ W → Finite L D w → logLik L D w ≤ logLik L D v

/-- A change of the parameters that can be made for ever, that costs no unit anything while it was known to be alive, and that makes some failure likelier. It
moves only what is not held. -/
def IsFreeRise (L : Line) (D : ι → EveryRow p) (W : Submodule ℝ (Par p)) (d : Par p) : Prop :=
  d ∈ W ∧ InSupport L D d ∧ (∀ i, (D i).alive L d = 0) ∧ ∃ i, 0 < (D i).dead L d

/-! ## Lemma A2: the limits, and what they give -/

/-- From a cumulative hazard that is not below 0 at an age, it did not fall up to there. -/
lemma cum_rises (L : Line) {z : Fin p → ℝ} {e a : ℝ} (he : 0 ≤ e) (ha : e ≤ a) {v : Par p} (hl : 0 ≤ v.1) (h : 0 ≤ cumAt L z a v) :
    0 ≤ cumAt L z a v - cumAt L z e v := by
  rcases (he.trans ha).eq_or_lt with h0 | h0
  · have : e = a := le_antisymm ha (h0 ▸ he)
    rw [this, sub_self]
  simp only [cumAt_apply] at h ⊢
  cases L with
  | exponential =>
    simp only [Line.G] at h ⊢
    have h1 : 0 ≤ v.1 + v.2 ⬝ᵥ z := by
      by_contra hn; nlinarith [mul_neg_of_pos_of_neg h0 (not_le.1 hn)]
    nlinarith
  | rayleigh =>
    simp only [Line.G] at h ⊢
    have h1 : 0 ≤ v.1 * a / 2 + v.2 ⬝ᵥ z := by
      by_contra hn; nlinarith [mul_neg_of_pos_of_neg h0 (not_le.1 hn)]
    have h2 : 0 ≤ (a - e) * (v.1 * (a + e) / 2 + v.2 ⬝ᵥ z) := by
      refine mul_nonneg (sub_nonneg.2 ha) ?_
      nlinarith [mul_nonneg hl he]
    linarith

/-- **Lemma A2** of additive_distributional.rst, its first part. In the support no unit's hazard over the time that it was seen alive, and no failure's number, is below 0. -/
theorem lines_not_below (L : Line) {r : EveryRow p} (h : r.Legal) {v : Par p} (hl : 0 ≤ v.1) (hv : r.Allows L v) :
    0 ≤ r.alive L v ∧ 0 ≤ r.dead L v := by
  obtain ⟨n, e, a, known, z⟩ := r
  obtain ⟨-, he, ha, hk⟩ := h
  obtain ⟨-, h2, h3⟩ := hv
  refine ⟨cum_rises L he ha hl h2, ?_⟩
  cases known with
  | failed => exact h3
  | foundBy b => exact cum_rises L (he.trans ha) (le_of_lt hk) hl h3.2.2
  | running => exact le_rfl

/-! ## The log of a hazard and the log of a chance -/

lemma gain_nonneg_arg {r : EveryRow p} {y : ℝ} (hr : r.known ≠ .running) (hy : 0 < y) : r.gain y ≤ log y := by
  unfold EveryRow.gain
  cases hk : r.known with
  | failed => exact le_rfl
  | foundBy b =>
    have : 0 < 1 - exp (-y) := by rw [sub_pos, exp_lt_one_iff]; linarith
    exact log_le_log this (by linarith [add_one_le_exp (-y)])
  | running => exact absurd hk hr

lemma gain_strictMono {r : EveryRow p} (hr : r.known ≠ .running) : StrictMonoOn r.gain (Ioi 0) := by
  intro x hx y hy hxy
  unfold EveryRow.gain
  cases hk : r.known with
  | failed => exact log_lt_log hx hxy
  | foundBy b =>
    have h1 : 0 < 1 - exp (-x) := by rw [sub_pos, exp_lt_one_iff]; linarith [mem_Ioi.1 hx]
    exact log_lt_log h1 (by have := exp_lt_exp.2 (neg_lt_neg hxy); linarith)
  | running => exact absurd hk hr

lemma gain_continuousAt (r : EveryRow p) {y : ℝ} (hy : 0 < y) : ContinuousAt r.gain y := by
  unfold EveryRow.gain
  cases hk : r.known with
  | failed => exact continuousAt_log hy.ne'
  | foundBy b =>
    refine ContinuousAt.log (by fun_prop) ?_
    have : 0 < 1 - exp (-y) := by rw [sub_pos, exp_lt_one_iff]; linarith
    exact this.ne'
  | running => exact continuousAt_const

/-- `log (1 - e ^ (-y))` is strictly concave. -/
lemma chance_strictConcave : StrictConcaveOn ℝ (Ioi 0) fun y : ℝ => log (1 - exp (-y)) := by
  have hpos : ∀ y : ℝ, 0 < y → 0 < 1 - exp (-y) := fun y hy => by rw [sub_pos, exp_lt_one_iff]; linarith
  have hin : StrictConcaveOn ℝ (Ioi 0) fun y : ℝ => 1 - exp (-y) := by
    refine ⟨convex_Ioi 0, fun x _ y _ hxy a b ha hb hab => ?_⟩
    have := strictConvexOn_exp.2 (mem_univ (-x)) (mem_univ (-y)) (by simpa using hxy) ha hb hab
    simp only [smul_eq_mul] at this ⊢
    rw [show -(a * x + b * y) = a * -x + b * -y by ring]
    linarith
  refine ⟨convex_Ioi 0, fun x hx y hy hxy a b ha hb hab => ?_⟩
  have h1 := hin.2 hx hy hxy ha hb hab
  have hc := strictConcaveOn_log_Ioi.concaveOn.2 (hpos x hx) (hpos y hy) ha.le hb.le hab
  simp only [smul_eq_mul] at h1 hc ⊢
  exact hc.trans_lt (log_lt_log (add_pos (mul_pos ha (hpos x hx)) (mul_pos hb (hpos y hy))) h1)

lemma gain_strictConcave {r : EveryRow p} (hr : r.known ≠ .running) : StrictConcaveOn ℝ (Ioi 0) r.gain := by
  unfold EveryRow.gain
  cases hk : r.known with
  | failed => exact strictConcaveOn_log_Ioi
  | foundBy b => exact chance_strictConcave
  | running => exact absurd hk hr

end Surpyval.AdditiveLines

#print axioms Surpyval.AdditiveLines.lines_not_below
