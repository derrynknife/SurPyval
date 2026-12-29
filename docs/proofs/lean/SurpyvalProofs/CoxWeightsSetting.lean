import SurpyvalProofs.CoxLogSum

/-!
# A weighted Cox model and its curve

The setting of `docs/proofs/cox_weights.rst`. Breslow's and Efron's ties are written at once, as *shares*: with Breslow's ties an
event time is one share, with Efron's as many as there are failures, the `k`-th of which counts a failure `1 - k / m` in the
sums over the risk set and has the part `1 / m` of the failures. `CoxWeightsTies.lean` has the two written out.
-/

open Real Set Filter Topology Matrix Surpyval.CoxLogSum

namespace Surpyval.CoxWeightsSetting

/-- A share of an event time: its failures, the units at risk, the part `u` of the failures that it has, and how much of each unit
at risk counts in its sums. -/
structure Share (ι : Type*) where
  /-- the failures -/
  D : Finset ι
  /-- the units at risk -/
  R : Finset ι
  /-- the event time -/
  age : ℝ
  /-- the part of the failures -/
  u : ℝ
  /-- how much of a unit counts -/
  f : ι → ℝ
  sub : D ⊆ R
  some : D.Nonempty
  u_pos : 0 < u
  f_pos : ∀ i ∈ R, 0 < f i

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] {p : ℕ}

section defs
variable (s : κ → Share ι) (Z : ι → Fin p → ℝ) (w : ι → ℝ) (b : Fin p → ℝ)

/-- `S_0`, the sum of `e_i = w_i e^(β' Z_i)` over the units at risk, as they count -/
noncomputable def S0 (k : κ) : ℝ := ∑ i ∈ (s k).R, (s k).f i * w i * exp (Z i ⬝ᵥ b)

/-- `E = S_1 / S_0` -/
noncomputable def E (k : κ) (j : Fin p) : ℝ := (∑ i ∈ (s k).R, (s k).f i * w i * exp (Z i ⬝ᵥ b) * Z i j) / S0 s Z w b k

/-- `dΛ`: the weight of the failures over `S_0` -/
noncomputable def dL (k : κ) : ℝ := (s k).u * (∑ i ∈ (s k).D, w i) / S0 s Z w b k

/-- `dM̂_i = dN_i - Y_i e^(β' Z_i) dΛ` -/
noncomputable def dM (k : κ) (i : ι) : ℝ :=
  (if i ∈ (s k).D then (s k).u else 0) - if i ∈ (s k).R then (s k).f i * exp (Z i ⬝ᵥ b) * dL s Z w b k else 0

/-- `U_i = ∫ (Z_i - E) dM̂_i` -/
noncomputable def U (i : ι) (j : Fin p) : ℝ := ∑ k, (Z i j - E s Z w b k j) * dM s Z w b k i

/-- `U(β) = ∑ w_i U_i` -/
noncomputable def score (j : Fin p) : ℝ := ∑ i, w i * U s Z w b i j

/-- The information: at each event the weight of the failures times the variance of the covariates over the units at risk, with
the weights `e_i`. That it is minus the derivative of the score is `score_line`. -/
noncomputable def info : Matrix (Fin p) (Fin p) ℝ := fun j j' => ∑ k, (s k).u * (∑ i ∈ (s k).D, w i) *
  ((∑ i ∈ (s k).R, (s k).f i * w i * exp (Z i ⬝ᵥ b) * (Z i j * Z i j')) / S0 s Z w b k - E s Z w b k j * E s Z w b k j')

/-- `Λ(t)` -/
noncomputable def Lam (t : ℝ) : ℝ := ∑ k with (s k).age ≤ t, dL s Z w b k

/-- `Ĥ(t | z) = e^(β' z) Λ(t)` -/
noncomputable def curve (t : ℝ) (z : Fin p → ℝ) : ℝ := exp (z ⬝ᵥ b) * Lam s Z w b t

/-- `q(t) = ∫ (z - E) dΛ` -/
noncomputable def q (t : ℝ) (z : Fin p → ℝ) (j : Fin p) : ℝ := ∑ k with (s k).age ≤ t, (z j - E s Z w b k j) * dL s Z w b k

/-- `D_i = w_i I⁻¹ U_i`, the weighted dfbeta -/
noncomputable def dfbeta (i : ι) : Fin p → ℝ := w i • ((info s Z w b)⁻¹ *ᵥ U s Z w b i)

/-- `a_i(t) = ∫ (w_i / S_0) dM̂_i` -/
noncomputable def a (i : ι) (t : ℝ) : ℝ := ∑ k with (s k).age ≤ t, w i / S0 s Z w b k * dM s Z w b k i

/-- The variance of the page, where the rows `i` with one `cl i` are one cluster, whose terms are added before they are squared. -/
noncomputable def variance {C : Type*} [Fintype C] [DecidableEq C] (cl : ι → C) (t : ℝ) (z : Fin p → ℝ) : ℝ :=
  exp (z ⬝ᵥ b) ^ 2 * ∑ c, (∑ i with cl i = c, (a s Z w b i t + q s Z w b t z ⬝ᵥ dfbeta s Z w b i)) ^ 2

end defs

variable {s : κ → Share ι} {Z : ι → Fin p → ℝ} {w : ι → ℝ} {b : Fin p → ℝ}

/-- the weights in the sums -/
def part (s : κ → Share ι) (w : ι → ℝ) (k : κ) (i : ι) : ℝ := (s k).f i * w i

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma part_pos (hw : ∀ i, 0 < w i) (k : κ) : ∀ i ∈ (s k).R, 0 < part s w k i := fun i hi => mul_pos ((s k).f_pos i hi) (hw i)

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma R_some (k : κ) : (s k).R.Nonempty := (s k).some.mono (s k).sub

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma S0_pos (hw : ∀ i, 0 < w i) (k : κ) : 0 < S0 s Z w b k :=
  Finset.sum_pos (fun i hi => mul_pos (part_pos hw k i hi) (exp_pos _)) (R_some k)

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma S0_total (k : κ) : S0 s Z w b k = total (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun _ => 1 := by
  simp [S0, total, part]

omit [Fintype ι] [DecidableEq ι] [Fintype κ] in
lemma E_mean (k : κ) (j : Fin p) : E s Z w b k j = mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i j := by
  rw [E, mean, S0_total]; rfl

omit [Fintype ι] [DecidableEq ι] in
lemma info_mean (j j' : Fin p) : info s Z w b j j' = ∑ k, (s k).u * (∑ i ∈ (s k).D, w i) *
    (mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i j * Z i j') -
      mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i j) * mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i j') := by
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [E_mean, E_mean, S0_total]; rfl

omit [Fintype ι] [DecidableEq ι] in
/-- a mean is linear -/
lemma mean_lin {a : ι → ℝ} {R : Finset ι} {x : ι → ℝ} (c : Fin p → ℝ) (g : Fin p → ι → ℝ) :
    mean a R x (fun i => ∑ j, c j * g j i) = ∑ j, c j * mean a R x (g j) := by
  unfold mean total
  simp only [Finset.mul_sum, mul_div_assoc', Finset.sum_div]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring

lemma pull_out (W c : ℝ) (A B d : Fin p → ℝ) :
    ∑ j, W * (A j - c * B j) * d j = W * (∑ j, d j * A j - c * ∑ j, d j * B j) := by
  rw [Finset.mul_sum (a := c), ← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

omit [Fintype ι] [DecidableEq ι] in
/-- the information times a direction -/
lemma info_mul (d : Fin p → ℝ) (j : Fin p) : (info s Z w b *ᵥ d) j = ∑ k, (s k).u * (∑ i ∈ (s k).D, w i) *
    (mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i j * (Z i ⬝ᵥ d)) -
      mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i j) *
        mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i ⬝ᵥ d) := by
  have h1 : ∀ k, mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i ⬝ᵥ d) =
      ∑ j', d j' * mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i j' := fun k => by
    rw [← mean_lin]; congr 1; funext i; exact Finset.sum_congr rfl fun j' _ => mul_comm _ _
  have h2 : ∀ k, mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i j * (Z i ⬝ᵥ d)) =
      ∑ j', d j' * mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i j * Z i j' := fun k => by
    rw [← mean_lin]; congr 1; funext i
    rw [dotProduct, Finset.mul_sum]; exact Finset.sum_congr rfl fun j' _ => by ring
  change ∑ j', info s Z w b j j' * d j' = _
  rw [Finset.sum_congr rfl fun j' _ => by rw [info_mean, Finset.sum_mul], Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [h1, h2]; exact pull_out _ _ _ _ _

omit [Fintype ι] [DecidableEq ι] in
/-- `d' I d` is a sum of variances -/
lemma info_var (hw : ∀ i, 0 < w i) (d : Fin p → ℝ) : d ⬝ᵥ info s Z w b *ᵥ d = ∑ k, (s k).u * (∑ i ∈ (s k).D, w i) *
    var (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i ⬝ᵥ d := by
  change ∑ j, d j * (info s Z w b *ᵥ d) j = _
  rw [Finset.sum_congr rfl fun j _ => by rw [info_mul, Finset.mul_sum], Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [var_eq (R_some k) (part_pos hw k)]
  have h1 : mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => (Z i ⬝ᵥ d) * (Z i ⬝ᵥ d)) =
      ∑ j, d j * mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i j * (Z i ⬝ᵥ d) := by
    rw [← mean_lin]; congr 1; funext i
    nth_rewrite 1 [dotProduct]
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by ring
  have h2 : mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i ⬝ᵥ d) =
      ∑ j, d j * mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i j := by
    rw [← mean_lin]; congr 1; funext i; exact Finset.sum_congr rfl fun j _ => mul_comm _ _
  rw [h1]
  generalize hm : mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i ⬝ᵥ d) = c at h2 ⊢
  have h3 := pull_out ((s k).u * ∑ i ∈ (s k).D, w i) c
    (fun j => mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i j * (Z i ⬝ᵥ d))
    (fun j => mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i j) d
  rw [← h2] at h3
  rw [← h3]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- `∑ w_i ∫ (Z_i - E) dM̂_i = ∑ w_i ∫ (Z_i - E) dN_i` -/
lemma score_eq (hw : ∀ i, 0 < w i) (j : Fin p) : score s Z w b j =
    ∑ k, (s k).u * ((∑ i ∈ (s k).D, w i * Z i j) - (∑ i ∈ (s k).D, w i) * E s Z w b k j) := by
  simp only [score, U, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  have h0 := (S0_pos (s := s) (Z := Z) (b := b) hw k).ne'
  have h1 : ∑ i, w i * ((Z i j - E s Z w b k j) * dM s Z w b k i) =
      ∑ i ∈ (s k).D, w i * ((Z i j - E s Z w b k j) * (s k).u) -
        ∑ i ∈ (s k).R, w i * ((Z i j - E s Z w b k j) * ((s k).f i * exp (Z i ⬝ᵥ b) * dL s Z w b k)) := by
    simp only [dM, mul_sub, mul_ite, mul_zero, Finset.sum_sub_distrib, Finset.sum_ite_mem, Finset.univ_inter]
  have h2 : ∑ i ∈ (s k).R, w i * ((Z i j - E s Z w b k j) * ((s k).f i * exp (Z i ⬝ᵥ b) * dL s Z w b k)) = 0 := by
    have h3 : ∑ i ∈ (s k).R, w i * ((Z i j - E s Z w b k j) * ((s k).f i * exp (Z i ⬝ᵥ b) * dL s Z w b k)) =
        dL s Z w b k * ((∑ i ∈ (s k).R, (s k).f i * w i * exp (Z i ⬝ᵥ b) * Z i j) - S0 s Z w b k * E s Z w b k j) := by
      rw [S0, Finset.sum_mul, ← Finset.sum_sub_distrib, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [h3, E, mul_div_cancel₀ _ h0, sub_self, mul_zero]
  rw [h1, h2, sub_zero, Finset.sum_mul, ← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

end Surpyval.CoxWeightsSetting
