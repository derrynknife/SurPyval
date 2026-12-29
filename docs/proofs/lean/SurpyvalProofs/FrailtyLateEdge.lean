import SurpyvalProofs.FrailtyLateBest

/-!
# Shared frailty: every group entered late

Theorem 22 of `docs/proofs/frailty.rst`, and when a direction escapes for an Exponential without covariates.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyGamma Surpyval.FrailtyLate Surpyval.FrailtyLateBest

namespace Surpyval.FrailtyLateEdge

set_option linter.unusedSectionVars false

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Late κ ι γ F)

/-- The direction `e` moves the level alone: 1 at every atom, and not the shape. -/
def IsLevel (e : κ → ℝ) : Prop := (∀ i, d.y i ⬝ᵥ e = 1) ∧ ∀ k, d.scale = some k → e k = 0

variable {d} {e : κ → ℝ}

lemma level_rate (he : IsLevel d e) (φ : κ → ℝ) (t : ℝ) : d.rate (φ + t • e) = d.rate φ := by
  unfold Late.rate
  cases h : d.scale with
  | none => rfl
  | some k => simp [he.2 k h]

lemma level_atom (he : IsLevel d e) (φ : κ → ℝ) (t : ℝ) (i : ι) : d.atom (φ + t • e) i = exp t * d.atom φ i := by
  unfold Data.atom; rw [dotProduct_add, dotProduct_smul, he.1 i, ← exp_add]; congr 1; simp; ring

lemma level_hazard (he : IsLevel d e) (φ : κ → ℝ) (t : ℝ) (g : γ) : d.hazard (φ + t • e) g = exp t * d.hazard φ g := by
  unfold Data.hazard; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => level_atom he φ t i

lemma level_entries (he : IsLevel d e) (φ : κ → ℝ) (t : ℝ) (g : γ) :
    d.entries (φ + t • e) g = exp t * d.entries φ g := by
  unfold Late.entries; rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold Late.enter
  cases d.lag i with
  | none => simp
  | some l => simp only [Option.elim_some]; rw [level_atom he, level_rate he]; ring

/-- A group's part for the gamma: `ν log (ν + A) - (D + ν) log (ν + H)`, but for what depends on `ν` alone. -/
lemma gamma_part {θ : ℝ} (hθ : 0 < θ) (D : ℕ) {A H : ℝ} (hA : 0 ≤ A) (hH : 0 ≤ H) :
    psi (gammaLaw θ) D H - psi (gammaLaw θ) 0 A = log (∏ k ∈ Finset.range D, (1 + k * θ)) + D * log (1 / θ) +
      (1 / θ * log (1 / θ + A) - (D + 1 / θ) * log (1 / θ + H)) := by
  have p : 0 < ∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ) := Finset.prod_pos fun k _ => by positivity
  have k (x : ℝ) : x * logRatio (θ * x) = log (1 + θ * x) / θ := by rw [← logRatio_mul]; field_simp
  have q (x : ℝ) (hx : 0 ≤ x) : log (1 / θ + x) = log (1 / θ) + log (1 + θ * x) := by
    rw [← log_mul (by positivity) (by positivity)]; congr 1; field_simp
  unfold psi
  rw [mass_gamma_form hθ.le D hH, mass_gamma_form hθ.le 0 hA, log_mul (by positivity) (exp_pos _).ne',
    log_mul p.ne' (by positivity), log_inv, log_pow, log_exp, k, q A hA, q H hH]
  simp only [Finset.range_zero, Finset.prod_empty, pow_zero, inv_one, one_mul, log_exp]
  rw [k]; ring

/-- The number that the log-likelihood tends to as the level goes up, with the late entries of every group. -/
noncomputable def edge (d : Late κ ι γ F) (φ : κ → ℝ) (θ : ℝ) : ℝ :=
  d.failures φ + ∑ g, (log (∏ k ∈ Finset.range (d.count g), (1 + k * θ)) + d.count g * log (1 / θ) +
    (1 / θ * log (d.entries φ g) - (d.count g + 1 / θ) * log (d.hazard φ g)))

/-- **Theorem 22** of `frailty.rst`. *(Every group entered late.)* Take the gamma, and let every group have a unit
that entered late. Moving the level alone, `t = exp (-a)`, the log-likelihood at `t > 0` is a function that is
smooth at `t = 0`: there it has the finite value `edge d φ θ`, which it tends to as the level goes up without
end, and the slope `ν ∑ g, (ν / A g - (D g + ν) / H g)`, `ν = 1 / θ`. Where that is below 0 the log-likelihood
rises to that number and stays below it, for all levels from some one on. -/
theorem gamma_every_late (he : IsLevel d e) (hlate : ∀ g, ∃ i, d.group i = g ∧ d.lag i ≠ none) (φ : κ → ℝ)
    {θ : ℝ} (hθ : 0 < θ) :
    let s := 1 / θ * ∑ g, (1 / θ / d.entries φ g - (d.count g + 1 / θ) / d.hazard φ g)
    ∃ L : ℝ → ℝ, (∀ a : ℝ, d.lateLik (φ + a • e) (gammaLaw θ) = L (exp (-a))) ∧ L 0 = edge d φ θ ∧ HasDerivAt L s 0 ∧
      Tendsto (fun a : ℝ => d.lateLik (φ + a • e) (gammaLaw θ)) atTop (𝓝 (edge d φ θ)) ∧
      (s < 0 → ∃ a₀ : ℝ, (∀ a : ℝ, a₀ ≤ a → d.lateLik (φ + a • e) (gammaLaw θ) < edge d φ θ) ∧
        StrictMonoOn (fun a : ℝ => d.lateLik (φ + a • e) (gammaLaw θ)) (Ici a₀)) := by
  intro s
  have A0 (g : γ) : 0 < d.entries φ g := by
    obtain ⟨i, rfl, hi⟩ := hlate g
    obtain ⟨l, hl⟩ := Option.ne_none_iff_exists'.mp hi
    have nn (i : ι) : 0 ≤ d.enter φ i := by
      have := atom_pos d φ i
      unfold Late.enter; cases d.lag i with
      | none => simp
      | some l => simp only [Option.elim_some]; positivity
    refine Finset.sum_pos' (fun i _ => nn i) ⟨i, by simp, ?_⟩
    have := atom_pos d φ i
    unfold Late.enter; rw [hl]; simp only [Option.elim_some]; positivity
  have H0 (g : γ) : 0 < d.hazard φ g := by
    obtain ⟨i, rfl, -⟩ := hlate g
    exact Finset.sum_pos (fun i _ => atom_pos d φ i) ⟨i, by simp⟩
  have ν0 : 0 < 1 / θ := by positivity
  let L : ℝ → ℝ := fun t => d.failures φ + ∑ g, (log (∏ k ∈ Finset.range (d.count g), (1 + k * θ)) +
    d.count g * log (1 / θ) + (1 / θ * log (1 / θ * t + d.entries φ g) -
      (d.count g + 1 / θ) * log (1 / θ * t + d.hazard φ g)))
  -- the slope at every `t` near 0
  let L' : ℝ → ℝ := fun t => ∑ g, (1 / θ * (1 / θ / (1 / θ * t + d.entries φ g)) -
    (d.count g + 1 / θ) * (1 / θ / (1 / θ * t + d.hazard φ g)))
  have dL (t : ℝ) (ht : 0 ≤ t) : HasDerivAt L (L' t) t := by
    refine (HasDerivAt.fun_sum fun g _ => ?_).const_add _
    have a := A0 g
    have h := H0 g
    have d1 : HasDerivAt (fun t => 1 / θ * t + d.entries φ g) (1 / θ) t := by
      simpa using ((hasDerivAt_id' t).const_mul (1 / θ)).add_const (d.entries φ g)
    have d2 : HasDerivAt (fun t => 1 / θ * t + d.hazard φ g) (1 / θ) t := by
      simpa using ((hasDerivAt_id' t).const_mul (1 / θ)).add_const (d.hazard φ g)
    exact (((d1.log (by positivity)).const_mul _).fun_sub ((d2.log (by positivity)).const_mul _)).const_add _
  have s0 : L' 0 = s := by
    simp only [L', s, Finset.mul_sum, mul_zero, zero_add]
    refine Finset.sum_congr rfl fun g _ => ?_
    ring
  have value (a : ℝ) : d.lateLik (φ + a • e) (gammaLaw θ) = L (exp (-a)) := by
    have ea := exp_pos a
    unfold Late.lateLik
    have ef : d.failures (φ + a • e) = d.failures φ + ∑ g, (d.count g : ℝ) * a := by
      have : ∑ g, (d.count g : ℝ) * a = ∑ _f : F, a := by
        rw [← Finset.sum_fiberwise Finset.univ (fun f => d.group (d.at f))]
        exact Finset.sum_congr rfl fun g _ => by rw [Finset.sum_const, nsmul_eq_mul]; rfl
      rw [this]
      unfold Data.failures
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun f _ => ?_
      rw [logShape_eq, logShape_eq, level_rate he, dotProduct_add, dotProduct_smul, he.1]; simp; ring
    rw [ef]
    simp only [L]
    rw [add_assoc, ← Finset.sum_add_distrib]
    refine congrArg (d.failures φ + ·) (Finset.sum_congr rfl fun g _ => ?_)
    have pA := A0 g
    have pH := H0 g
    rw [level_hazard he, level_entries he, gamma_part hθ _ (by positivity) (by positivity)]
    have k (x : ℝ) (hx : 0 < x) : log (1 / θ + exp a * x) = a + log (1 / θ * exp (-a) + x) := by
      have : 1 / θ + exp a * x = exp a * (1 / θ * exp (-a) + x) := by
        rw [mul_add, mul_left_comm, ← exp_add]; simp
      rw [this, log_mul ea.ne' (by positivity), log_exp]
    rw [k _ pA, k _ pH]; ring
  have L0 : L 0 = edge d φ θ := by simp only [L, edge, mul_zero, zero_add]
  have down : Tendsto (fun a : ℝ => exp (-a)) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero
  refine ⟨L, value, L0, by rw [← s0]; exact dL 0 le_rfl, ?_, fun hs => ?_⟩
  · simp only [value]
    rw [← L0]
    exact (dL 0 le_rfl).continuousAt.tendsto.comp down
  · -- the slope stays below 0 next to 0
    have cL' : ContinuousAt L' 0 := by
      refine tendsto_finsetSum _ fun g _ => ?_
      have a := A0 g
      have h := H0 g
      have c1 : ContinuousAt (fun t => 1 / θ * t + d.entries φ g) 0 := by fun_prop
      have c2 : ContinuousAt (fun t => 1 / θ * t + d.hazard φ g) 0 := by fun_prop
      exact ((continuousAt_const.mul (continuousAt_const.div c1 (by simp [a.ne']))).sub
        (continuousAt_const.mul (continuousAt_const.div c2 (by simp [h.ne'])))).tendsto
    have ev : ∀ᶠ t in 𝓝 (0 : ℝ), L' t < 0 := cL'.eventually (gt_mem_nhds (by rw [s0]; exact hs))
    obtain ⟨ε, ε0, hε⟩ := Metric.eventually_nhds_iff.mp ev
    have anti : StrictAntiOn L (Icc 0 (ε / 2)) := by
      refine strictAntiOn_of_deriv_neg (convex_Icc _ _)
        (fun t ht => (dL t ht.1).continuousAt.continuousWithinAt) fun t ht => ?_
      rw [interior_Icc] at ht
      rw [(dL t ht.1.le).deriv]
      refine hε ?_
      rw [Real.dist_eq, sub_zero, abs_of_pos ht.1]; linarith [ht.2]
    have mem (a : ℝ) (ha : -log (ε / 2) ≤ a) : exp (-a) ∈ Icc 0 (ε / 2) := by
      refine ⟨(exp_pos _).le, ?_⟩
      rw [← exp_log (show 0 < ε / 2 by positivity)]
      exact exp_le_exp.mpr (by linarith)
    refine ⟨-log (ε / 2), fun a ha => ?_, fun a ha b hb hab => ?_⟩
    · rw [value, ← L0]
      exact anti ⟨le_rfl, by positivity⟩ (mem a ha) (exp_pos _)
    · simp only [value]
      exact anti (mem b hb) (mem a ha) (exp_lt_exp.mpr (by linarith))

/-- The remark after Theorem 20: for an Exponential without covariates (one parameter, the level), with a failure,
a direction escapes if and only if every group with a unit has one that entered late. So one group watched from the
start is enough. -/
theorem exponential_escapes [Unique κ] (he : ∀ i k, d.y i k = 1) (hx : d.scale = none) [Nonempty F] :
    (∃ v, d.Escapes v) ↔ ∀ i, ∃ j, d.group j = d.group i ∧ d.lag j ≠ none := by
  have dot (v : κ → ℝ) (i : ι) : d.y i ⬝ᵥ v = v default := by simp [dotProduct, he]
  have turn (v : κ → ℝ) : d.turn v = 0 := by simp [Late.turn, hx]
  constructor
  · rintro ⟨v, hv, -, h1, h2⟩ i
    obtain ⟨f⟩ := ‹Nonempty F›
    have v0 : 0 < v default := by
      have h3 := (h2 f).1
      rw [dot] at h3
      refine lt_of_le_of_ne h3 fun h => hv (funext fun k => ?_)
      rw [Unique.eq_default k, ← h]; rfl
    by_contra hn
    push Not at hn
    have h3 := h1 i
    rw [dot] at h3
    have : d.alpha (d.group i) v ≤ 0 := by
      refine Finset.sup'_le _ _ fun m _ => ?_
      cases m with
      | none => simp
      | some j =>
        simp only [Option.elim_some, Late.entryAtom]
        split_ifs with h
        · rw [hn j h]; simp
        · exact le_rfl
    linarith
  · intro h
    refine ⟨fun _ => 1, fun h => ?_, (turn _).ge, fun i => ?_, fun f => ?_⟩
    · have := congrFun h default; simp at this
    · obtain ⟨j, hj, hl⟩ := h i
      obtain ⟨l, hl⟩ := Option.ne_none_iff_exists'.mp hl
      have := le_alpha d (fun _ => 1) j
      rw [hj] at this
      refine le_trans (le_of_eq ?_) this
      rw [dot]; simp [Late.entryAtom, hj, hl, dot, turn]
    · simp [dot]

/-- A direction that escapes with a rising shape separates the units as if none had entered late, and gathers: what
`maximum_exists()` uses, so that beside gathering directions only those with the shape held are left to look at. -/
theorem escapes_rising [Nonempty F] {v : κ → ℝ} (hv : d.Escapes v) (ht : 0 < d.turn v) :
    (∀ i, d.y i ⬝ᵥ v ≤ 0) ∧ (∀ f, d.y (d.at f) ⬝ᵥ v = 0) ∧ d.Gathers v := by
  obtain ⟨-, -, h1, h2⟩ := hv
  have low : ∀ i, d.y i ⬝ᵥ v ≤ 0 := by
    -- the largest exit atom above 0 of a group would be at most an entry atom, which is lower than its own exit
    by_contra hn
    push Not at hn
    obtain ⟨i₀, hi₀⟩ := hn
    obtain ⟨i, hi, hmax⟩ := Finset.exists_max_image (Finset.univ.filter fun i => d.group i = d.group i₀)
      (fun i => d.y i ⬝ᵥ v) ⟨i₀, by simp⟩
    have gi : d.group i = d.group i₀ := by simpa using hi
    have p : 0 < d.y i ⬝ᵥ v := hi₀.trans_le (hmax i₀ (by simp))
    have h3 := h1 i
    refine absurd h3 (not_le.mpr ?_)
    refine (Finset.sup'_lt_iff _).mpr fun m _ => ?_
    cases m with
    | none => simpa using p
    | some j =>
      simp only [Option.elim_some, Late.entryAtom]
      split_ifs with hj
      · cases hl : d.lag j with
        | none => simpa using p
        | some l =>
          simp only [Option.elim_some]
          have l0 := d.lag_pos j l hl
          have := hmax j (by simp [hj, gi])
          have : 0 < l * d.turn v := by positivity
          linarith
      · exact p
  have zero : ∀ f, d.y (d.at f) ⬝ᵥ v = 0 := fun f => le_antisymm (low _) (h2 f).1
  refine ⟨low, zero, fun k ⟨f, hf⟩ => ?_, ?_, fun f i hi => (h2 f).2 i hi⟩
  · rw [d.same f] at hf
    unfold Late.turn at ht; rw [hf] at ht; exact ht.le
  · obtain ⟨f⟩ := ‹Nonempty F›
    unfold Late.turn at ht
    cases hk : d.scale with
    | none => rw [hk] at ht; simp at ht
    | some k => rw [hk] at ht; exact ⟨k, ⟨f, by rw [d.same f, hk]⟩, ht⟩

#print axioms gamma_every_late
#print axioms escapes_rising
#print axioms exponential_escapes

end Surpyval.FrailtyLateEdge
