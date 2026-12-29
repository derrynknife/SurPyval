import SurpyvalProofs.MultistateTwoWay

/-!
# Any states, seen at visits: the chances, and the ceiling of the shares seen

Theorem 6 of `docs/proofs/multistate.rst`, and what the other theorems on visits need of the matrix `e^{Q t}`. `q a b ≥ 0` is the rate of the
move from `a` to `b`, `gen q` the page's matrix `Q` of the rates, and `chance q t a b` the entry of `e^{Q t}`: the chance to be in
`b` a time `t` after `a`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.MultistateVisits

variable {S : Type*} [Fintype S] [DecidableEq S]

attribute [local instance] Matrix.linftyOpNormedAddCommGroup Matrix.linftyOpNormedSpace Matrix.linftyOpNormedRing
  Matrix.linftyOpNormedAlgebra

/-- The total rate of leaving a state. -/
noncomputable def leave (q : S → S → ℝ) (a : S) : ℝ := ∑ c, if c = a then 0 else q a c

/-- The matrix of the rates: minus the total rate of leaving on the diagonal. -/
noncomputable def gen (q : S → S → ℝ) : Matrix S S ℝ := fun a b => if a = b then -leave q a else q a b

/-- The chance to be in `b` a time `t` after `a`. -/
noncomputable def chance (q : S → S → ℝ) (t : ℝ) (a b : S) : ℝ := NormedSpace.exp (t • gen q) a b

def Rates (q : S → S → ℝ) : Prop := ∀ a b, 0 ≤ q a b

lemma gen_row_sum (q : S → S → ℝ) (a : S) : ∑ b, gen q a b = 0 := by
  have : ∀ b, gen q a b = (if b = a then 0 else q a b) + if b = a then -leave q a else 0 := fun b => by
    unfold gen
    by_cases h : b = a
    · simp [h]
    · simp [h, Ne.symm h]
  simp_rw [this, Finset.sum_add_distrib]
  simp [leave]

lemma chance_zero (q : S → S → ℝ) (a b : S) : chance q 0 a b = if a = b then 1 else 0 := by
  simp [chance, Matrix.one_apply]

lemma entry_hasDerivAt {F : ℝ → Matrix S S ℝ} {F' : Matrix S S ℝ} {t : ℝ} (h : HasDerivAt F F' t) (a b : S) :
    HasDerivAt (fun t => F t a b) (F' a b) t :=
  hasDerivAt_pi.mp (hasDerivAt_pi.mp h a) b

/-- The forward equations: `P' = P Q`. -/
lemma chance_forward (q : S → S → ℝ) (t : ℝ) (a b : S) :
    HasDerivAt (fun t => chance q t a b) (∑ c, chance q t a c * gen q c b) t := by
  have h := hasDerivAt_exp_smul_const (𝕂 := ℝ) (gen q) t
  exact entry_hasDerivAt h a b

/-- The backward equations: `P' = Q P`. -/
lemma chance_backward (q : S → S → ℝ) (t : ℝ) (a b : S) :
    HasDerivAt (fun t => chance q t a b) (∑ c, gen q a c * chance q t c b) t := by
  have h := hasDerivAt_exp_smul_const' (𝕂 := ℝ) (gen q) t
  exact entry_hasDerivAt h a b

/-- The chances from a state add to 1. -/
lemma chance_sum (q : S → S → ℝ) (t : ℝ) (a : S) : ∑ b, chance q t a b = 1 := by
  have h : ∀ t, HasDerivAt (fun t => ∑ b, chance q t a b) 0 t := fun t => by
    refine (HasDerivAt.fun_sum fun b _ => chance_forward q t a b).congr_deriv ?_
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun c _ => by rw [← Finset.mul_sum, gen_row_sum, mul_zero]
  have := is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) t 0
  rw [this]; simp [chance_zero]

/-- The exponential of a matrix without an entry below 0 has none. -/
lemma exp_nonneg {N : Matrix S S ℝ} (hN : ∀ a b, 0 ≤ N a b) (a b : S) : 0 ≤ NormedSpace.exp N a b := by
  have hpow : ∀ k : ℕ, ∀ a b, 0 ≤ (N ^ k) a b := fun k => by
    induction k with
    | zero => intro a b; rw [pow_zero, Matrix.one_apply]; split_ifs <;> norm_num
    | succ k ih => intro a b; rw [pow_succ, Matrix.mul_apply]; exact Finset.sum_nonneg fun c _ => mul_nonneg (ih a c) (hN c b)
  have hs := NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) N
  have hs' : HasSum (fun k : ℕ => ((k.factorial : ℝ)⁻¹ • N ^ k) a b) (NormedSpace.exp N a b) :=
    (Pi.hasSum.mp (Pi.hasSum.mp hs a) b)
  exact hs'.nonneg fun k => by
    rw [Matrix.smul_apply, smul_eq_mul]; exact mul_nonneg (by positivity) (hpow k a b)

/-- No chance is below 0. -/
lemma chance_nonneg {q : S → S → ℝ} (hq : Rates q) {t : ℝ} (ht : 0 ≤ t) (a b : S) : 0 ≤ chance q t a b := by
  set c := ∑ a, leave q a
  have hl : ∀ a, 0 ≤ leave q a := fun a => Finset.sum_nonneg fun b _ => by split_ifs; exacts [le_rfl, hq a b]
  have hN : ∀ a b, 0 ≤ (t • (gen q + c • (1 : Matrix S S ℝ))) a b := fun a b => by
    rw [Matrix.smul_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, smul_eq_mul, Matrix.one_apply, gen]
    refine mul_nonneg ht ?_
    split_ifs with h
    · have := Finset.single_le_sum (fun a _ => hl a) (Finset.mem_univ a)
      linarith
    · simpa using hq a b
  have e : t • gen q = t • (gen q + c • (1 : Matrix S S ℝ)) + (-(t * c)) • (1 : Matrix S S ℝ) := by
    rw [smul_add, smul_smul, add_assoc, ← add_smul]; simp
  have hcomm : Commute (t • (gen q + c • (1 : Matrix S S ℝ))) ((-(t * c)) • (1 : Matrix S S ℝ)) :=
    (Commute.one_right _).smul_right _
  rw [chance, e, Matrix.exp_add_of_commute _ _ hcomm]
  have e2 : NormedSpace.exp ((-(t * c)) • (1 : Matrix S S ℝ)) = exp (-(t * c)) • (1 : Matrix S S ℝ) := by
    have h1 := (NormedSpace.algebraMap_exp_comm (𝕂 := ℝ) (𝔸 := Matrix S S ℝ) (-(t * c))).symm
    rw [Algebra.algebraMap_eq_smul_one, Algebra.algebraMap_eq_smul_one, ← Real.exp_eq_exp_ℝ] at h1
    exact h1
  rw [e2, mul_smul_comm, mul_one, Matrix.smul_apply, smul_eq_mul]
  exact mul_nonneg (exp_pos _).le (exp_nonneg hN a b)

lemma chance_le_one {q : S → S → ℝ} (hq : Rates q) {t : ℝ} (ht : 0 ≤ t) (a b : S) : chance q t a b ≤ 1 := by
  rw [← chance_sum q t a]
  exact Finset.single_le_sum (fun c _ => chance_nonneg hq ht a c) (Finset.mem_univ b)

/-- A product is lower if one factor is, and none is higher. -/
lemma prod_lt {ι : Type*} [Fintype ι] {f g : ι → ℝ} (h0 : ∀ i, 0 ≤ f i) (h1 : ∀ i, f i ≤ g i) (h2 : ∀ i, 0 < g i) {i : ι}
    (hi : f i < g i) : ∏ i, f i < ∏ i, g i := by
  classical
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i), ← Finset.mul_prod_erase _ g (Finset.mem_univ i)]
  exact mul_lt_mul_of_lt_of_le_of_nonneg_of_pos hi (Finset.prod_le_prod₀ (fun i _ => h0 i) fun i _ => h1 i) (h0 i)
    (Finset.prod_pos fun i _ => h2 i)

/-! ## Theorem 6 -/

variable {γ : Type*} [Fintype γ]

/-- **Theorem 6** of multistate.rst. The gaps are in groups `g`, each of one length `t g` and with the rates `q g`; `n g a b` counts those from `a` to
`b`. Whatever the rates, the likelihood is at most the product of the shares seen, each to the power of its count: `ℓ ≤ ∑ n_gab log (n_gab / n_ga)`. It
is that only where every chance from a state that some gap of the group starts in is the share seen. -/
theorem visits_shares_ceiling {t : γ → ℝ} (ht : ∀ g, 0 ≤ t g) {q : γ → S → S → ℝ} (hq : ∀ g, Rates (q g)) {n : γ → S → S → ℝ}
    (hn : ∀ g a b, 0 ≤ n g a b) :
    ∏ g, ∏ a, ∏ b, chance (q g) (t g) a b ^ n g a b ≤ ∏ g, ∏ a, ∏ b, (n g a b / ∑ c, n g a c) ^ n g a b ∧
      (∏ g, ∏ a, ∏ b, chance (q g) (t g) a b ^ n g a b = ∏ g, ∏ a, ∏ b, (n g a b / ∑ c, n g a c) ^ n g a b →
        ∀ g a, 0 < ∑ c, n g a c → ∀ b, chance (q g) (t g) a b = n g a b / ∑ c, n g a c) := by
  have hpos : ∀ g a, 0 < ∏ b, (n g a b / ∑ c, n g a c) ^ n g a b := fun g a => Finset.prod_pos fun b _ => by
    rcases eq_or_lt_of_le (hn g a b) with h | h
    · simp [← h]
    · exact rpow_pos_of_pos (div_pos h (lt_of_lt_of_le h (Finset.single_le_sum (fun c _ => hn g a c) (Finset.mem_univ b)))) _
  have hnn : ∀ g a, 0 ≤ ∏ b, chance (q g) (t g) a b ^ n g a b := fun g a =>
    Finset.prod_nonneg fun b _ => rpow_nonneg (chance_nonneg (hq g) (ht g) a b) _
  have key : ∀ g a, ∏ b, chance (q g) (t g) a b ^ n g a b ≤ ∏ b, (n g a b / ∑ c, n g a c) ^ n g a b ∧
      (0 < ∑ c, n g a c → (chance (q g) (t g) a ≠ fun b => n g a b / ∑ c, n g a c) →
        ∏ b, chance (q g) (t g) a b ^ n g a b < ∏ b, (n g a b / ∑ c, n g a c) ^ n g a b) := fun g a => by
    rcases eq_or_lt_of_le (Finset.sum_nonneg fun c (_ : c ∈ Finset.univ) => hn g a c) with h | h
    · have hz : ∀ b, n g a b = 0 := fun b =>
        (Finset.sum_eq_zero_iff_of_nonneg fun c _ => hn g a c).mp h.symm b (Finset.mem_univ b)
      exact ⟨by simp [hz], fun h' => absurd h' (by rw [← h]; exact lt_irrefl _)⟩
    · have := MultistateTwoWay.multistate_shares_product (hn g a) h (chance_nonneg (hq g) (ht g) a) (chance_sum _ _ a).le
      exact ⟨this.1, fun _ => this.2⟩
  refine ⟨Finset.prod_le_prod₀ (fun g _ => Finset.prod_nonneg fun a _ => hnn g a) fun g _ =>
    Finset.prod_le_prod₀ (fun a _ => hnn g a) fun a _ => (key g a).1, fun he g a hga b => ?_⟩
  by_contra hne
  have h1 := (key g a).2 hga fun h => hne (congrFun h b)
  refine absurd he (ne_of_lt ?_)
  exact prod_lt (fun g => Finset.prod_nonneg fun a _ => hnn g a)
    (fun g => Finset.prod_le_prod₀ (fun a _ => hnn g a) fun a _ => (key g a).1) (fun g => Finset.prod_pos fun a _ => hpos g a)
    (prod_lt (hnn g) (fun a => (key g a).1) (hpos g) h1)

/-! ## Theorem 24 -/

/-- The rates, records and first chances with the names of the true states changed by `σ` (an exchange of two of them, for one). The names of what is
recorded are not changed. -/
structure Model (S R : Type*) where
  /-- the rates, for each kind of gap (its covariates and period) -/
  q : ℕ → S → S → ℝ
  /-- the chance that a unit in `a` is recorded as `x` -/
  e : S → R → ℝ
  /-- the chances of the first states -/
  first : S → ℝ

variable {R : Type*}

def Model.renamed (θ : Model S R) (σ : Equiv.Perm S) : Model S R where
  q k a b := θ.q k (σ a) (σ b)
  e a x := θ.e (σ a) x
  first a := θ.first (σ a)

/-- One look at a unit: the time since the last (0 at the first), the kind of the gap, and what was recorded; and whether a move into the state
was at just that time. -/
structure Look (R : Type*) where
  t : ℝ
  kind : ℕ
  timed : Bool
  x : R

/-- The chance (or density) of the step from the true state `a` to `b`: `e^{Q t}`, and then, at a known time, a move into `b`. -/
noncomputable def step (θ : Model S R) (l : Look R) (a b : S) : ℝ :=
  if l.timed then ∑ c, chance (θ.q l.kind) l.t a c * (if c = b then 0 else θ.q l.kind c b) else chance (θ.q l.kind) l.t a b

/-- The chance of all that was recorded of a unit, looks `0` to `m`: a sum over all true histories. -/
noncomputable def recorded (θ : Model S R) {m : ℕ} (look : Fin (m + 1) → Look R) : ℝ :=
  ∑ path : Fin (m + 1) → S, θ.first (path 0) * θ.e (path 0) (look 0).x
    * ∏ j : Fin m, step θ (look j.succ) (path j.castSucc) (path j.succ) * θ.e (path j.succ) (look j.succ).x

lemma leave_renamed (q : S → S → ℝ) (σ : Equiv.Perm S) (a : S) : leave (fun a b => q (σ a) (σ b)) a = leave q (σ a) := by
  unfold leave
  rw [← Equiv.sum_comp σ fun c => if c = σ a then 0 else q (σ a) c]
  exact Finset.sum_congr rfl fun c _ => by simp

lemma chance_renamed (q : S → S → ℝ) (σ : Equiv.Perm S) (t : ℝ) (a b : S) :
    chance (fun a b => q (σ a) (σ b)) t a b = chance q t (σ a) (σ b) := by
  have h : t • gen (fun a b => q (σ a) (σ b)) = (Matrix.reindexAlgEquiv ℝ ℝ σ.symm) (t • gen q) := by
    ext a b
    simp [gen, leave_renamed]
  have hc : Continuous (Matrix.reindexAlgEquiv ℝ ℝ σ.symm : Matrix S S ℝ → Matrix S S ℝ) := by
    refine continuous_matrix fun a b => ?_
    simp only [Matrix.coe_reindexAlgEquiv, Matrix.reindex_apply, Matrix.submatrix_apply]
    exact (continuous_apply _).comp (continuous_apply _)
  have h2 := NormedSpace.map_exp (Matrix.reindexAlgEquiv ℝ ℝ σ.symm).toAlgHom hc (t • gen q)
  have h3 := congrFun (congrFun h2 a) b
  rw [chance, h]
  refine h3.symm.trans ?_
  simp [chance]
  rfl

lemma step_renamed (θ : Model S R) (σ : Equiv.Perm S) (l : Look R) (a b : S) :
    step (θ.renamed σ) l a b = step θ l (σ a) (σ b) := by
  unfold step Model.renamed
  simp only [chance_renamed]
  split_ifs
  · rw [← Equiv.sum_comp σ fun c => chance (θ.q l.kind) l.t (σ a) c * if c = σ b then 0 else θ.q l.kind c (σ b)]
    exact Finset.sum_congr rfl fun c _ => by simp
  · rfl

/-- **Theorem 24** of multistate.rst, the likelihood: with the rates into and out of the hidden states, their rows of records and their first chances
renamed, every unit's record has the chance that it had. -/
theorem hidden_states_renamed (θ : Model S R) (σ : Equiv.Perm S) {m : ℕ} (look : Fin (m + 1) → Look R) :
    recorded (θ.renamed σ) look = recorded θ look := by
  unfold recorded
  rw [← Equiv.sum_comp (Equiv.arrowCongr (Equiv.refl (Fin (m + 1))) σ) fun path : Fin (m + 1) → S =>
    θ.first (path 0) * θ.e (path 0) (look 0).x
      * ∏ j : Fin m, step θ (look j.succ) (path j.castSucc) (path j.succ) * θ.e (path j.succ) (look j.succ).x]
  refine Finset.sum_congr rfl fun path _ => ?_
  simp only [step_renamed, Equiv.arrowCongr_apply, Equiv.refl_symm, Equiv.coe_refl, Function.comp_apply, id]
  rfl

/-- The parameters as numbers, in which "near" has a meaning. -/
abbrev Numbers (S R : Type*) : Type _ := (ℕ → S → S → ℝ) × (S → R → ℝ) × (S → ℝ)

def Numbers.model (v : Numbers S R) : Model S R := ⟨v.1, v.2.1, v.2.2⟩

def Numbers.renamed (v : Numbers S R) (σ : Equiv.Perm S) : Numbers S R :=
  (fun k a b => v.1 k (σ a) (σ b), fun a x => v.2.1 (σ a) x, fun a => v.2.2 (σ a))

/-- The likelihood of all units, with their weights. -/
noncomputable def lik {ρ : Type*} [Fintype ρ] {m : ρ → ℕ} (look : ∀ i, Fin (m i + 1) → Look R) (n : ρ → ℝ) (v : Numbers S R) : ℝ :=
  ∏ i, recorded v.model (look i) ^ n i

/-- A top of the likelihood among the parameters `V` of the model. -/
def IsTopIn {X : Type*} [TopologicalSpace X] (f : X → ℝ) (V : Set X) (v : X) : Prop := v ∈ V ∧ ∀ᶠ w in 𝓝 v, w ∈ V → f w ≤ f v

/-- **Theorem 24** of multistate.rst. Let `r` and `o` be two states such that the parameters `V` of the model are the same with their names
exchanged. Then a top of the likelihood is another top, as high, with the names exchanged, unless the two states are alike in everything. -/
theorem hidden_states_every_peak_twice {ρ : Type*} [Fintype ρ] {m : ρ → ℕ} (look : ∀ i, Fin (m i + 1) → Look R) (n : ρ → ℝ)
    (r o : S) {V : Set (Numbers S R)} (hV : ∀ v ∈ V, v.renamed (Equiv.swap r o) ∈ V) {v : Numbers S R}
    (h : IsTopIn (lik look n) V v) :
    IsTopIn (lik look n) V (v.renamed (Equiv.swap r o)) ∧ lik look n (v.renamed (Equiv.swap r o)) = lik look n v := by
  have hl : ∀ v : Numbers S R, lik look n (v.renamed (Equiv.swap r o)) = lik look n v := fun v =>
    Finset.prod_congr rfl fun i _ => by
      have := hidden_states_renamed v.model (Equiv.swap r o) (look i)
      exact congrArg (· ^ n i) this
  have hinv : ∀ v : Numbers S R, (v.renamed (Equiv.swap r o)).renamed (Equiv.swap r o) = v := fun v => by
    simp [Numbers.renamed]
  have hc : Continuous fun v : Numbers S R => v.renamed (Equiv.swap r o) := by unfold Numbers.renamed; fun_prop
  refine ⟨⟨hV v h.1, ?_⟩, hl v⟩
  have h1 : Tendsto (fun w : Numbers S R => w.renamed (Equiv.swap r o)) (𝓝 (v.renamed (Equiv.swap r o))) (𝓝 v) := by
    have := hc.tendsto (v.renamed (Equiv.swap r o))
    rwa [hinv] at this
  filter_upwards [h1.eventually h.2] with w hw hwV
  rw [hl v, ← hl w]
  exact hw (hV w hwV)

/-- **Theorem 24** of multistate.rst for a strict peak: every other place near it is lower. It has a twin of the same kind. -/
theorem hidden_states_every_strict_peak_twice {ρ : Type*} [Fintype ρ] {m : ρ → ℕ} (look : ∀ i, Fin (m i + 1) → Look R) (n : ρ → ℝ)
    (r o : S) {V : Set (Numbers S R)} (hV : ∀ v ∈ V, v.renamed (Equiv.swap r o) ∈ V) {v : Numbers S R}
    (h : v ∈ V ∧ ∀ᶠ w in 𝓝 v, w ∈ V → w ≠ v → lik look n w < lik look n v) :
    v.renamed (Equiv.swap r o) ∈ V ∧ ∀ᶠ w in 𝓝 (v.renamed (Equiv.swap r o)), w ∈ V → w ≠ v.renamed (Equiv.swap r o) →
      lik look n w < lik look n (v.renamed (Equiv.swap r o)) := by
  have hl : ∀ v : Numbers S R, lik look n (v.renamed (Equiv.swap r o)) = lik look n v := fun v =>
    Finset.prod_congr rfl fun i _ => congrArg (· ^ n i) (hidden_states_renamed v.model (Equiv.swap r o) (look i))
  have hinv : ∀ v : Numbers S R, (v.renamed (Equiv.swap r o)).renamed (Equiv.swap r o) = v := fun v => by simp [Numbers.renamed]
  have hc : Continuous fun v : Numbers S R => v.renamed (Equiv.swap r o) := by unfold Numbers.renamed; fun_prop
  have h1 : Tendsto (fun w : Numbers S R => w.renamed (Equiv.swap r o)) (𝓝 (v.renamed (Equiv.swap r o))) (𝓝 v) := by
    have := hc.tendsto (v.renamed (Equiv.swap r o))
    rwa [hinv] at this
  refine ⟨hV v h.1, ?_⟩
  filter_upwards [h1.eventually h.2] with w hw hwV hne
  rw [hl v, ← hl w]
  exact hw (hV w hwV) fun he => hne (by rw [← he, hinv])

end Surpyval.MultistateVisits

#print axioms Surpyval.MultistateVisits.visits_shares_ceiling
#print axioms Surpyval.MultistateVisits.hidden_states_renamed
#print axioms Surpyval.MultistateVisits.hidden_states_every_peak_twice
#print axioms Surpyval.MultistateVisits.hidden_states_every_strict_peak_twice
