import SurpyvalProofs.RepairLine
import SurpyvalProofs.RepairRows

/-!
# Imperfect repair: G1 (`docs/proofs/repair.rst`, Theorems 1 and 2)

The `j`-th gap of an item is a life times `(1 + q) ^ j`. The log of the life has a location and a scale: its chance to be over by `t` is
`F (a + b log t)`, with a law `F` that has a strictly log-concave density. `sev_law` is the Weibull (`a = -β log α`, `b = β`; the Exponential has
`b = 1` and the Rayleigh `b = 2`), `normal_law` the LogNormal and `logistic_law` the LogLogistic. Covariates add `γ ⬝ z`.

`place` is `w` of the page, `gapDens` the density of a gap (`gapDens_is`), `g1Lik` the log-likelihood in `(a, b, q, γ)`.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairG1

open RepairRows GeneralBest GeneralLogConcave RepairLine

variable {κ : Type*} [Fintype κ] {p : ℕ} {F g ψ : ℝ → ℝ}

/-- `w` of the page, for the gap `x` after `j` failures: the place of `x / (1 + q) ^ j` on the scale of the law. -/
noncomputable def place (a b q : ℝ) (γ : Fin p → ℝ) (j : ℕ) (z : Fin p → ℝ) (x : ℝ) : ℝ := a + b * log (x / (1 + q) ^ j) + z ⬝ᵥ γ

/-- The density of the gap. -/
noncomputable def gapDens (g : ℝ → ℝ) (a b q : ℝ) (γ : Fin p → ℝ) (j : ℕ) (z : Fin p → ℝ) (x : ℝ) : ℝ := g (place a b q γ j z x) * (b / x)

/-- It is the slope of the chance that the gap is over. -/
theorem gapDens_is (h : LogConcaveLaw F g ψ) {a b q x : ℝ} (hq : -1 < q) (hx : 0 < x) (γ : Fin p → ℝ) (j : ℕ) (z : Fin p → ℝ) :
    HasDerivAt (fun x => F (place a b q γ j z x)) (gapDens g a b q γ j z x) x := by
  have hs : 0 < (1 + q) ^ j := pow_pos (by linarith) j
  have d : HasDerivAt (place a b q γ j z) (b / x) x := by
    have := ((((hasDerivAt_id x).div_const ((1 + q) ^ j)).log (div_pos hx hs).ne').const_mul b).const_add a |>.add_const (z ⬝ᵥ γ)
    refine this.congr_deriv ?_
    simp only [id]
    field_simp
  exact (h.density _).comp x d

/-- A row ends without a failure if it is its item's last and the item still runs. -/
def rowFails (I : κ → Item p) (r : Σ i, Fin (I i).gaps.length) : Bool := !((I r.1).running && r.2.1 + 1 == (I r.1).gaps.length)

/-- The G1 log-likelihood, in the parameters of the model: `(a, b, q, γ)`. -/
noncomputable def g1Lik (F g : ℝ → ℝ) (I : κ → Item p) (P : ℝ × ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  ∑ r : Σ i, Fin (I i).gaps.length, if rowFails I r then log (gapDens g P.1 P.2.1 P.2.2.1 P.2.2.2 r.2 (I r.1).z (I r.1).gaps[r.2])
    else log (1 - F (place P.1 P.2.1 P.2.2.1 P.2.2.2 r.2 (I r.1).z (I r.1).gaps[r.2]))

/-- The parameters: `b > 0` and `q > -1`. -/
def G1Dom (p : ℕ) : Set (ℝ × ℝ × ℝ × (Fin p → ℝ)) := {P | 0 < P.2.1 ∧ -1 < P.2.2.1}

/-! ## On a line of the parameters -/

/-- A row's `X`: `t = (a, b, g, γ)` goes to `a + b log x + g j + γ ⬝ z`. -/
noncomputable def rowLine (I : κ → Item p) (r : Σ i, Fin (I i).gaps.length) : (ℝ × ℝ × ℝ × (Fin p → ℝ)) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun t => t.1 + t.2.1 * log ((I r.1).gaps[r.2]) + t.2.2.1 * (r.2 : ℕ) + (I r.1).z ⬝ᵥ t.2.2.2
      map_add' := fun s t => by simp only [Prod.fst_add, Prod.snd_add, dotProduct_add]; ring
      map_smul' := fun c t => by simp only [Prod.smul_fst, Prod.smul_snd, dotProduct_smul, smul_eq_mul, RingHom.id_apply]; ring }

omit [Fintype κ] in
lemma rowLine_apply (I : κ → Item p) (r : Σ i, Fin (I i).gaps.length) (t : ℝ × ℝ × ℝ × (Fin p → ℝ)) :
    rowLine I r t = t.1 + t.2.1 * log ((I r.1).gaps[r.2]) + t.2.2.1 * (r.2 : ℕ) + (I r.1).z ⬝ᵥ t.2.2.2 := rfl

/-- The rows with `b` to be found. -/
noncomputable def free (I : κ → Item p) : RepairLine.Rows (Σ i, Fin (I i).gaps.length) (ℝ × ℝ × ℝ × (Fin p → ℝ)) where
  fail := rowFails I
  ℓ := rowLine I
  o _ := 0
  β := (ContinuousLinearMap.fst ℝ ℝ (ℝ × (Fin p → ℝ))).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ × (Fin p → ℝ)))
  known := false

/-- From `t = (a, b, g, γ)` to the model's parameters: `g = -b log (1 + q)`. -/
noncomputable def toModel (t : ℝ × ℝ × ℝ × (Fin p → ℝ)) : ℝ × ℝ × ℝ × (Fin p → ℝ) := (t.1, t.2.1, exp (-(t.2.2.1 / t.2.1)) - 1, t.2.2.2)

/-- And back. -/
noncomputable def toLine (P : ℝ × ℝ × ℝ × (Fin p → ℝ)) : ℝ × ℝ × ℝ × (Fin p → ℝ) := (P.1, P.2.1, -(P.2.1 * log (1 + P.2.2.1)), P.2.2.2)

lemma toModel_mem {t : ℝ × ℝ × ℝ × (Fin p → ℝ)} (ht : 0 < t.2.1) : toModel t ∈ G1Dom p :=
  ⟨ht, by simp only [toModel]; linarith [exp_pos (-(t.2.2.1 / t.2.1))]⟩

lemma toLine_toModel {t : ℝ × ℝ × ℝ × (Fin p → ℝ)} (ht : 0 < t.2.1) : toLine (toModel t) = t := by
  obtain ⟨a, b, c, γ⟩ := t
  simp only at ht
  simp only [toLine, toModel, add_sub_cancel, log_exp]
  congr 3
  field_simp

lemma toModel_toLine {P : ℝ × ℝ × ℝ × (Fin p → ℝ)} (hP : P ∈ G1Dom p) : toModel (toLine P) = P := by
  obtain ⟨a, b, q, γ⟩ := P
  obtain ⟨hb, hq⟩ := hP
  simp only at hb hq
  have : -(-(b * log (1 + q)) / b) = log (1 + q) := by field_simp
  simp only [toLine, toModel, this, exp_log (show 0 < 1 + q by linarith)]
  congr 3
  ring

/-- What a legal sample is here: items with all gaps above 0 (a gap of 0 that ends in a failure has no log and is refused), some failure,
some row that is not its item's first, and covariates that are no mix of a constant and the others. -/
structure Good (I : κ → Item p) : Prop where
  nonempty : ∀ i, (I i).gaps ≠ []
  pos : ∀ i, ∀ x ∈ (I i).gaps, 0 < x
  some_fail : ∃ r, rowFails I r = true
  later : ∃ i, 1 < (I i).gaps.length
  rank : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0

omit [Fintype κ] in
lemma gap_pos {I : κ → Item p} (hI : Good I) (r : Σ i, Fin (I i).gaps.length) : 0 < (I r.1).gaps[r.2] :=
  hI.pos r.1 _ (List.getElem_mem _)

omit [Fintype κ] in
/-- "The `X` span their space": without `b`, no direction leaves every row where it is. -/
lemma span_rows {I : κ → Item p} (hI : Good I) {a c : ℝ} {γ : Fin p → ℝ}
    (h : ∀ r : Σ i, Fin (I i).gaps.length, a + c * (r.2 : ℕ) + (I r.1).z ⬝ᵥ γ = 0) : a = 0 ∧ c = 0 ∧ γ = 0 := by
  have h0 := hI.rank (a, γ) fun i => by
    have := h ⟨i, 0, List.length_pos_iff.2 (hI.nonempty i)⟩
    simpa using this
  rw [Prod.mk_eq_zero] at h0
  obtain ⟨i, hi⟩ := hI.later
  have := h ⟨i, 1, hi⟩
  rw [h0.1, h0.2] at this
  exact ⟨h0.1, by simpa using this, h0.2⟩

omit [Fintype κ] in
lemma free_legal {I : κ → Item p} (hI : Good I) : (free I).Legal where
  known_zero h := by simp [free] at h
  some_fail := hI.some_fail
  span e hb h := by
    obtain ⟨a, b, c, γ⟩ := e
    have hb : b = 0 := hb
    subst hb
    obtain ⟨h1, h2, h3⟩ := span_rows hI (a := a) (c := c) (γ := γ) fun r => by
      have := h r
      simp only [free, rowLine_apply, zero_mul, add_zero] at this
      exact this
    rw [h1, h2, h3]; rfl

lemma place_eq {I : κ → Item p} (hI : Good I) (r : Σ i, Fin (I i).gaps.length) {P : ℝ × ℝ × ℝ × (Fin p → ℝ)} (hP : P ∈ G1Dom p) :
    place P.1 P.2.1 P.2.2.1 P.2.2.2 r.2 (I r.1).z (I r.1).gaps[r.2] = rowLine I r (toLine P) + 0 := by
  have hs : 0 < 1 + P.2.2.1 := by linarith [hP.2]
  rw [place, rowLine_apply, log_div (gap_pos hI r).ne' (pow_pos hs _).ne', log_pow]
  simp only [toLine]
  ring

/-- The log-likelihood is that of rows on a line, but for a constant. -/
theorem g1Lik_eq (h : LogConcaveLaw F g ψ) {I : κ → Item p} (hI : Good I) {P : ℝ × ℝ × ℝ × (Fin p → ℝ)} (hP : P ∈ G1Dom p) :
    g1Lik F g I P = lik F g (free I) (toLine P) - ∑ r, if rowFails I r then log ((I r.1).gaps[r.2]) else 0 := by
  rw [g1Lik, lik, ← sum_sub_distrib]
  refine sum_congr rfl fun r _ => ?_
  have hx := gap_pos hI r
  cases hf : rowFails I r
  · simp only [free, hf, Bool.false_eq_true, ite_false, sub_zero]
    rw [place_eq hI r hP]
  · simp only [free, hf, ite_true, Bool.false_eq_true, ite_false]
    rw [gapDens, place_eq hI r hP, log_mul (h.pos _).ne' (div_pos hP.1 hx).ne', log_div hP.1.ne' hx.ne']
    show _ = log P.2.1 + _ - _
    ring

/-- The page's direction `e = (e_a, e_b, e_g, e_γ)`. -/
def RunsOff (I : κ → Item p) : Prop :=
  ∃ (a b c : ℝ) (γ : Fin p → ℝ), 0 ≤ b ∧
    (∀ r, rowFails I r = true → a + b * log ((I r.1).gaps[r.2]) + c * (r.2 : ℕ) + (I r.1).z ⬝ᵥ γ = 0) ∧
    (∀ r, rowFails I r = false → a + b * log ((I r.1).gaps[r.2]) + c * (r.2 : ℕ) + (I r.1).z ⬝ᵥ γ ≤ 0) ∧
    (0 < b ∨ ∃ r, rowFails I r = false ∧ a + b * log ((I r.1).gaps[r.2]) + c * (r.2 : ℕ) + (I r.1).z ⬝ᵥ γ < 0)

omit [Fintype κ] in
lemma runsOff_iff (I : κ → Item p) : HasDirection (free I) ↔ RunsOff I :=
  ⟨fun ⟨e, h⟩ => ⟨e.1, e.2.1, e.2.2.1, e.2.2.2, h⟩, fun ⟨a, b, c, γ, h⟩ => ⟨(a, b, c, γ), h⟩⟩

lemma highest_iff (h : LogConcaveLaw F g ψ) {I : κ → Item p} (hI : Good I) {P : ℝ × ℝ × ℝ × (Fin p → ℝ)} (hP : P ∈ G1Dom p) :
    Highest (g1Lik F g I) (G1Dom p) P ↔ Highest (lik F g (free I)) (free I).Dom (toLine P) := by
  constructor
  · rintro ⟨-, hb⟩
    refine ⟨Or.inr hP.1, fun t ht => ?_⟩
    have ht0 : 0 < t.2.1 := ht.resolve_left (by simp [free])
    have := hb _ (toModel_mem ht0)
    rw [g1Lik_eq h hI hP, g1Lik_eq h hI (toModel_mem ht0), toLine_toModel ht0] at this
    linarith
  · rintro ⟨-, hb⟩
    refine ⟨hP, fun P' hP' => ?_⟩
    rw [g1Lik_eq h hI hP, g1Lik_eq h hI hP']
    linarith [hb _ (Or.inr hP'.1 : toLine P' ∈ (free I).Dom)]

/-- **Theorem 1** of repair.rst, a life with `b` to be found (Weibull, LogNormal, LogLogistic): a highest point exactly when there is no direction
as on the page. -/
theorem repair_g1_best (h : LogConcaveLaw F g ψ) {I : κ → Item p} (hI : Good I) :
    (∃ P, Highest (g1Lik F g I) (G1Dom p) P) ↔ ¬RunsOff I := by
  rw [← runsOff_iff, ← g1_line_best_iff h (free_legal hI) ⟨(0, 1, 0, 0), Or.inr one_pos⟩]
  constructor
  · rintro ⟨P, hP⟩; exact ⟨_, (highest_iff h hI hP.1).1 hP⟩
  · rintro ⟨t, ht⟩
    have ht0 : 0 < t.2.1 := ht.1.resolve_left (by simp [free])
    exact ⟨toModel t, (highest_iff h hI (toModel_mem ht0)).2 (by rw [toLine_toModel ht0]; exact ht)⟩

/-- **Theorem 1** of repair.rst: it is then the only one, ... -/
theorem repair_g1_unique (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {I : κ → Item p} (hI : Good I) {P P' : ℝ × ℝ × ℝ × (Fin p → ℝ)}
    (hP : Highest (g1Lik F g I) (G1Dom p) P) (hP' : Highest (g1Lik F g I) (G1Dom p) P') : P = P' := by
  have := line_unique h hs (free_legal hI) ((highest_iff h hI hP.1).1 hP) ((highest_iff h hI hP'.1).1 hP')
  rw [← toModel_toLine hP.1, this, toModel_toLine hP'.1]

lemma toModel_smooth {t : ℝ × ℝ × ℝ × (Fin p → ℝ)} (ht : 0 < t.2.1) : DifferentiableAt ℝ (toModel (p := p)) t := by
  unfold toModel
  have h1 : DifferentiableAt ℝ (fun t : ℝ × ℝ × ℝ × (Fin p → ℝ) => t.2.1) t := by fun_prop
  have h2 : DifferentiableAt ℝ (fun t : ℝ × ℝ × ℝ × (Fin p → ℝ) => t.2.2.1) t := by fun_prop
  have h3 : DifferentiableAt ℝ (fun t : ℝ × ℝ × ℝ × (Fin p → ℝ) => t.2.2.1 / t.2.1) t := by
    fun_prop (disch := exact ht.ne')
  exact DifferentiableAt.prodMk (by fun_prop) (h1.prodMk (((h3.fun_neg.exp).sub_const 1).prodMk (by fun_prop)))

omit [Fintype κ] in
lemma near_dom {t : ℝ × ℝ × ℝ × (Fin p → ℝ)} (ht : 0 < t.2.1) : ∀ᶠ s : ℝ × ℝ × ℝ × (Fin p → ℝ) in 𝓝 t, 0 < s.2.1 :=
  (isOpen_lt continuous_const (by fun_prop : Continuous fun s : ℝ × ℝ × ℝ × (Fin p → ℝ) => s.2.1)).mem_nhds ht

/-- **Theorem 1** of repair.rst: ... there is no other peak, ... -/
theorem repair_g1_no_other_peak (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {I : κ → Item p} (hI : Good I)
    {P : ℝ × ℝ × ℝ × (Fin p → ℝ)} (hP : P ∈ G1Dom p) (hpeak : ∀ᶠ P' in 𝓝 P, P' ∈ G1Dom p → g1Lik F g I P' ≤ g1Lik F g I P) :
    Highest (g1Lik F g I) (G1Dom p) P := by
  rw [highest_iff h hI hP]
  have ht0 : 0 < (toLine P).2.1 := hP.1
  have c := (toModel_smooth ht0).continuousAt
  rw [ContinuousAt, toModel_toLine hP] at c
  refine highest_of_top (lik_strictConcave h hs (free_legal hI)).concaveOn ⟨Or.inr hP.1, ?_⟩
  filter_upwards [c.eventually hpeak, near_dom ht0] with t h1 h2 _
  have := h1 (toModel_mem h2)
  rw [g1Lik_eq h hI hP, g1Lik_eq h hI (toModel_mem h2), toLine_toModel h2] at this
  linarith

/-- **Theorem 1** of repair.rst: ... and no other point with a slope of zero. -/
theorem repair_g1_no_other_flat (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {I : κ → Item p} (hI : Good I)
    {P : ℝ × ℝ × ℝ × (Fin p → ℝ)} (hP : P ∈ G1Dom p) (hflat : HasFDerivAt (g1Lik F g I) (0 : (ℝ × ℝ × ℝ × (Fin p → ℝ)) →L[ℝ] ℝ) P) :
    Highest (g1Lik F g I) (G1Dom p) P := by
  rw [highest_iff h hI hP]
  have ht0 : 0 < (toLine P).2.1 := hP.1
  have d := (toModel_smooth ht0).hasFDerivAt
  rw [← toModel_toLine hP] at hflat
  have h1 := hflat.comp (toLine P) d
  rw [ContinuousLinearMap.zero_comp] at h1
  have h2 := h1.add_const (∑ r, if rowFails I r then log ((I r.1).gaps[r.2]) else 0)
  refine line_no_other_flat h hs (free_legal hI) (Or.inr hP.1) (h2.congr_of_eventuallyEq ?_)
  filter_upwards [near_dom ht0] with t ht
  rw [Function.comp_apply, g1Lik_eq h hI (toModel_mem ht), toLine_toModel ht, sub_add_cancel]

/-- **Theorem 2** of repair.rst: with tangents at `t i` in `b > 0` and weights that add up to 1, whose slopes add up to 0, nowhere is `L` above
`∑ ω [L(t i) - ∇L(t i) ⬝ t i]`. (`L` in `t = (a, b, g, γ)`; `m i` is the slope at `t i`.) -/
theorem repair_g1_ceiling (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {I : κ → Item p} (hI : Good I) {ν : Type*} (s : Finset ν) {ω : ν → ℝ}
    {t : ν → ℝ × ℝ × ℝ × (Fin p → ℝ)} {m : ν → (ℝ × ℝ × ℝ × (Fin p → ℝ)) →L[ℝ] ℝ} (hω : ∀ i ∈ s, 0 < ω i) (h1 : ∑ i ∈ s, ω i = 1)
    (ht : ∀ i ∈ s, 0 < (t i).2.1) (hm : ∀ i ∈ s, HasFDerivAt (fun t => g1Lik F g I (toModel t)) (m i) (t i))
    (h0 : ∑ i ∈ s, ω i • m i = 0) {P : ℝ × ℝ × ℝ × (Fin p → ℝ)} (hP : P ∈ G1Dom p) :
    g1Lik F g I P ≤ ∑ i ∈ s, ω i * (g1Lik F g I (toModel (t i)) - m i (t i)) := by
  set C := ∑ r, if rowFails I r then log ((I r.1).gaps[r.2]) else 0
  have e : ∀ t : ℝ × ℝ × ℝ × (Fin p → ℝ), 0 < t.2.1 → g1Lik F g I (toModel t) = lik F g (free I) t - C := fun t ht => by
    rw [g1Lik_eq h hI (toModel_mem ht), toLine_toModel ht]
  have key := g1_line_ceiling h hs (free_legal hI) s (fun i hi => (hω i hi).le) h1 (fun i hi => Or.inr (ht i hi)) (m := m) (fun i hi => by
    refine ((hm i hi).add_const C).congr_of_eventuallyEq ?_
    filter_upwards [near_dom (ht i hi)] with t ht
    rw [e t ht, sub_add_cancel]) h0 (Or.inr hP.1 : toLine P ∈ (free I).Dom)
  rw [g1Lik_eq h hI hP]
  have e2 : ∑ i ∈ s, ω i * (g1Lik F g I (toModel (t i)) - m i (t i)) = ∑ i ∈ s, ω i * (lik F g (free I) (t i) - m i (t i)) - C := by
    rw [sum_congr rfl fun i hi => by rw [e _ (ht i hi)]]
    have : ∀ i ∈ s, ω i * (lik F g (free I) (t i) - C - m i (t i)) = ω i * (lik F g (free I) (t i) - m i (t i)) - ω i * C := fun i _ => by ring
    rw [sum_congr rfl this, sum_sub_distrib, ← sum_mul, h1, one_mul]
  rw [e2]
  linarith

/-! ## A known shape -/

/-- The rows with a known `b`: the Exponential (1) and the Rayleigh (2). The parameters are `(a, g, γ)`. -/
noncomputable def held (I : κ → Item p) (b : ℝ) : RepairLine.Rows (Σ i, Fin (I i).gaps.length) (ℝ × ℝ × (Fin p → ℝ)) where
  fail := rowFails I
  ℓ r := LinearMap.toContinuousLinearMap
    { toFun := fun t => t.1 + t.2.1 * (r.2 : ℕ) + (I r.1).z ⬝ᵥ t.2.2
      map_add' := fun s t => by simp only [Prod.fst_add, Prod.snd_add, dotProduct_add]; ring
      map_smul' := fun c t => by simp only [Prod.smul_fst, Prod.smul_snd, dotProduct_smul, smul_eq_mul, RingHom.id_apply]; ring }
  o r := b * log ((I r.1).gaps[r.2])
  β := 0
  known := true

omit [Fintype κ] in
lemma held_apply (I : κ → Item p) (b : ℝ) (r : Σ i, Fin (I i).gaps.length) (t : ℝ × ℝ × (Fin p → ℝ)) :
    (held I b).ℓ r t = t.1 + t.2.1 * (r.2 : ℕ) + (I r.1).z ⬝ᵥ t.2.2 := rfl

omit [Fintype κ] in
lemma held_legal {I : κ → Item p} (hI : Good I) (b : ℝ) : (held I b).Legal where
  known_zero _ := rfl
  some_fail := hI.some_fail
  span e _ h := by
    obtain ⟨a, c, γ⟩ := e
    obtain ⟨h1, h2, h3⟩ := span_rows hI (a := a) (c := c) (γ := γ) fun r => by simpa only [held_apply] using h r
    rw [h1, h2, h3]; rfl

/-- The page's direction, "less that coordinate". -/
def RunsOffHeld (I : κ → Item p) : Prop :=
  ∃ (a c : ℝ) (γ : Fin p → ℝ), (∀ r, rowFails I r = true → a + c * (r.2 : ℕ) + (I r.1).z ⬝ᵥ γ = 0) ∧
    (∀ r, rowFails I r = false → a + c * (r.2 : ℕ) + (I r.1).z ⬝ᵥ γ ≤ 0) ∧
    ∃ r, rowFails I r = false ∧ a + c * (r.2 : ℕ) + (I r.1).z ⬝ᵥ γ < 0

omit [Fintype κ] in
lemma runsOffHeld_iff (I : κ → Item p) (b : ℝ) : HasDirection (held I b) ↔ RunsOffHeld I := by
  constructor
  · rintro ⟨e, -, h1, h2, h3⟩
    exact ⟨e.1, e.2.1, e.2.2, h1, h2, h3.resolve_left (lt_irrefl 0)⟩
  · rintro ⟨a, c, γ, h1, h2, h3⟩
    exact ⟨(a, c, γ), le_rfl, h1, h2, Or.inr h3⟩

/-- From `(a, g, γ)` at the shape `b` to the model's `(a, q, γ)`, `g = -b log (1 + q)`. -/
noncomputable def heldModel (b : ℝ) (t : ℝ × ℝ × (Fin p → ℝ)) : ℝ × ℝ × (Fin p → ℝ) := (t.1, exp (-(t.2.1 / b)) - 1, t.2.2)

/-- The log-likelihood of the model with the shape known, in `(a, q, γ)`. -/
noncomputable def g1LikHeld (F g : ℝ → ℝ) (I : κ → Item p) (b : ℝ) (P : ℝ × ℝ × (Fin p → ℝ)) : ℝ := g1Lik F g I (P.1, b, P.2)

lemma g1LikHeld_eq (h : LogConcaveLaw F g ψ) {I : κ → Item p} (hI : Good I) {b : ℝ} (hb : 0 < b) (t : ℝ × ℝ × (Fin p → ℝ)) :
    g1LikHeld F g I b (heldModel b t) = lik F g (held I b) t + ∑ r, if rowFails I r then log b - log ((I r.1).gaps[r.2]) else 0 := by
  have hP : ((heldModel b t).1, b, (heldModel b t).2) ∈ G1Dom p := ⟨hb, by simp only [heldModel]; linarith [exp_pos (-(t.2.1 / b))]⟩
  have hw : ∀ r, rowLine I r (toLine ((heldModel b t).1, b, (heldModel b t).2)) + 0 = (held I b).ℓ r t + (held I b).o r := fun r => by
    rw [rowLine_apply, held_apply]
    simp only [toLine, heldModel, held, add_sub_cancel, log_exp]
    field_simp
    ring
  rw [g1LikHeld, g1Lik_eq h hI hP, lik, lik, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun r _ => ?_
  have hw := hw r
  simp only [free] at hw ⊢
  rw [hw]
  have e1 : (held I b).fail r = rowFails I r := rfl
  have e2 : (held I b).known = true := rfl
  by_cases hf : rowFails I r = true
  · simp only [e1, e2, hf, ite_true, Bool.false_eq_true, ite_false, zero_add]
    show log b + _ - _ = _
    ring
  · simp [e1, hf]

lemma heldModel_surj {b : ℝ} (hb : 0 < b) {P : ℝ × ℝ × (Fin p → ℝ)} (hP : -1 < P.2.1) : ∃ t, heldModel b t = P := by
  refine ⟨(P.1, -(b * log (1 + P.2.1)), P.2.2), ?_⟩
  have : -(-(b * log (1 + P.2.1)) / b) = log (1 + P.2.1) := by field_simp
  simp only [heldModel, this, exp_log (show 0 < 1 + P.2.1 by linarith)]
  rw [add_sub_cancel_left]

/-- **Theorem 1** of repair.rst, a life with a known shape (Exponential, Rayleigh): a highest point exactly when there is no direction, and only
one. -/
theorem repair_g1_held (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {I : κ → Item p} (hI : Good I) {b : ℝ} (hb : 0 < b) :
    ((∃ P, Highest (g1LikHeld F g I b) {P | -1 < P.2.1} P) ↔ ¬RunsOffHeld I) ∧
      ∀ P P', Highest (g1LikHeld F g I b) {P | -1 < P.2.1} P → Highest (g1LikHeld F g I b) {P | -1 < P.2.1} P' → P = P' := by
  have mem : ∀ t : ℝ × ℝ × (Fin p → ℝ), heldModel b t ∈ {P : ℝ × ℝ × (Fin p → ℝ) | -1 < P.2.1} := fun t => by
    show -1 < exp (-(t.2.1 / b)) - 1
    linarith [exp_pos (-(t.2.1 / b))]
  have iff : ∀ t, Highest (g1LikHeld F g I b) {P | -1 < P.2.1} (heldModel b t) ↔ Highest (lik F g (held I b)) (held I b).Dom t := fun t => by
    constructor
    · rintro ⟨-, h1⟩
      refine ⟨Or.inl rfl, fun t' _ => ?_⟩
      have := h1 _ (mem t')
      rw [g1LikHeld_eq h hI hb, g1LikHeld_eq h hI hb] at this
      linarith
    · rintro ⟨-, h1⟩
      refine ⟨mem t, fun P hP => ?_⟩
      obtain ⟨t', rfl⟩ := heldModel_surj hb hP
      rw [g1LikHeld_eq h hI hb, g1LikHeld_eq h hI hb]
      linarith [h1 t' (Or.inl rfl)]
  refine ⟨?_, fun P P' hP hP' => ?_⟩
  · rw [← runsOffHeld_iff I b, ← g1_line_best_iff h (held_legal hI b) ⟨0, Or.inl rfl⟩]
    constructor
    · rintro ⟨P, hP⟩
      obtain ⟨t, rfl⟩ := heldModel_surj hb hP.1
      exact ⟨t, (iff t).1 hP⟩
    · rintro ⟨t, ht⟩; exact ⟨_, (iff t).2 ht⟩
  · obtain ⟨t, rfl⟩ := heldModel_surj hb hP.1
    obtain ⟨t', rfl⟩ := heldModel_surj hb hP'.1
    rw [line_unique h hs (held_legal hI b) ((iff t).1 hP) ((iff t').1 hP')]

/-- The five lives of the page meet what the theorems ask of a law: the Weibull, Exponential and Rayleigh, the LogNormal, the LogLogistic. -/
theorem repair_g1_lives : (∃ F g ψ, LogConcaveLaw F g ψ ∧ StrictAnti ψ ∧ ∀ z, 1 - F z = exp (-exp z)) ∧
    (∃ F g ψ, LogConcaveLaw F g ψ ∧ StrictAnti ψ ∧ ∀ z, g z = exp (-z ^ 2 / 2) / √(2 * π)) ∧
    ∃ F g ψ, LogConcaveLaw F g ψ ∧ StrictAnti ψ ∧ ∀ z, F z = (1 + exp (-z))⁻¹ := by
  refine ⟨⟨_, _, _, sev_law, sev_slope_falls, fun z => by simp⟩, ⟨_, _, _, normal_law, fun _ _ h => neg_lt_neg h, fun _ => rfl⟩,
    ⟨_, _, _, logistic_law, fun x y hxy => ?_, fun _ => rfl⟩⟩
  have : (1 + exp (-x))⁻¹ < (1 + exp (-y))⁻¹ := inv_strictAnti₀ (by positivity) (by linarith [exp_lt_exp.2 (neg_lt_neg hxy)])
  dsimp only; linarith

#print axioms gapDens_is
#print axioms repair_g1_best
#print axioms repair_g1_unique
#print axioms repair_g1_no_other_peak
#print axioms repair_g1_no_other_flat
#print axioms repair_g1_ceiling
#print axioms repair_g1_held
#print axioms repair_g1_lives

end Surpyval.RepairG1
