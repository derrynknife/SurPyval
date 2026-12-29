import Mathlib

/-!
# Regression with a free baseline: a cover of the coefficients

Proportional hazards, one cause, no right truncation: Theorem 9 of `docs/proofs/semiparametric.rst`, with what the page says after it of a box of coefficients, of what is outside every box, and of the
halving.

The baseline is a step function: its rises `d j ≥ 0` at `m` steps. A unit (`StepRow`) ran through some steps after it entered, and then either was still running or failed in some step of its interval.
`stepLik` is the log-likelihood.

* `cover_baseline`: a ceiling over all baselines at one `β`, from any numbers `k i ≥ 0`; `cover_baseline_reached`: at a best baseline it is reached;
* `cover_box`: a ceiling over a box of coefficients, and all baselines;
* `cover_outside`, `cover_outside_steps`, `cover_outside_box`: outside one box nothing is as good as a value met;
* `cover_halving`: when the halving ends, nothing is higher than the ceiling.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricCover

variable {p m : ℕ} {ι : Type*} [Fintype ι]

/-! ## The data and the likelihood -/

/-- `n` units of which the same is known: the steps that they ran through after they entered, and, if they failed, the steps in which they may have. -/
structure StepRow (p m : ℕ) where
  ran : Finset (Fin m)
  fails : Option (Finset (Fin m))
  z : Fin p → ℝ
  n : ℝ

/-- The hazard ratio. -/
noncomputable def StepRow.ratio (r : StepRow p m) (β : Fin p → ℝ) : ℝ := exp (β ⬝ᵥ r.z)

/-- The chance of what is known, given that the unit had not failed when it entered. -/
noncomputable def StepRow.chance (r : StepRow p m) (β : Fin p → ℝ) (d : Fin m → ℝ) : ℝ :=
  exp (-(r.ratio β * ∑ j ∈ r.ran, d j)) * match r.fails with
    | none => 1
    | some I => 1 - exp (-(r.ratio β * ∑ j ∈ I, d j))

/-- The log-likelihood. -/
noncomputable def stepLik (D : ι → StepRow p m) (β : Fin p → ℝ) (d : Fin m → ℝ) : ℝ := ∑ i, (D i).n * log ((D i).chance β d)

/-- The hazard of a failure over its interval; `0` for a unit still running. -/
noncomputable def StepRow.over (r : StepRow p m) (β : Fin p → ℝ) (d : Fin m → ℝ) : ℝ := r.ratio β * ∑ j ∈ r.fails.getD ∅, d j

/-- The baselines at which no row has the chance 0: the rises are not below 0, and every failure has some in its interval. -/
def Possible (D : ι → StepRow p m) (d : Fin m → ℝ) : Prop := (∀ j, 0 ≤ d j) ∧ ∀ i I, (D i).fails = some I → 0 < ∑ j ∈ I, d j

/-- The failures. -/
def failures (D : ι → StepRow p m) : Finset ι := univ.filter fun i => (D i).fails.isSome

/-- `ψ`. In Lean `log 0 = 0`, so `ψ 0 = 0`. -/
noncomputable def psi (k : ℝ) : ℝ := k * log k - (1 + k) * log (1 + k)

@[simp] lemma psi_zero : psi 0 = 0 := by simp [psi]

/-- `P j`. -/
noncomputable def pull (D : ι → StepRow p m) (β : Fin p → ℝ) (k : ι → ℝ) (j : Fin m) : ℝ :=
  ∑ i ∈ failures D with j ∈ (D i).fails.getD ∅, (D i).n * k i * (D i).ratio β

/-- `Q j`. -/
noncomputable def load (D : ι → StepRow p m) (β : Fin p → ℝ) (j : Fin m) : ℝ := ∑ i with j ∈ (D i).ran, (D i).n * (D i).ratio β

lemma exp_lt_one' {x : ℝ} (h : x < 0) : exp x < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 h

lemma ratio_pos (r : StepRow p m) (β : Fin p → ℝ) : 0 < r.ratio β := exp_pos _

lemma over_pos {D : ι → StepRow p m} {d : Fin m → ℝ} (hd : Possible D d) (β : Fin p → ℝ) {i : ι} (hi : i ∈ failures D) : 0 < (D i).over β d := by
  obtain ⟨I, hI⟩ := Option.isSome_iff_exists.1 (mem_filter.1 hi).2
  rw [StepRow.over, hI]; exact mul_pos (ratio_pos _ _) (hd.2 i I hI)

/-- The log-likelihood in its two parts. -/
lemma stepLik_eq {D : ι → StepRow p m} {d : Fin m → ℝ} (hd : Possible D d) (β : Fin p → ℝ) :
    stepLik D β d = ∑ i ∈ failures D, (D i).n * log (1 - exp (-(D i).over β d)) - ∑ j, d j * load D β j := by
  have h1 : ∀ i, (D i).n * log ((D i).chance β d) = (if (D i).fails.isSome then (D i).n * log (1 - exp (-(D i).over β d)) else 0) - (D i).n * ((D i).ratio β * ∑ j ∈ (D i).ran, d j) := fun i => by
    rcases h : (D i).fails with _ | I
    · simp only [StepRow.chance, h, Option.isSome_none, Bool.false_eq_true, ite_false, mul_one, log_exp]; ring
    · have hp : 0 < 1 - exp (-((D i).ratio β * ∑ j ∈ I, d j)) := sub_pos.2 (exp_lt_one' (neg_lt_zero.2 (mul_pos (ratio_pos _ _) (hd.2 i I h))))
      simp only [StepRow.chance, StepRow.over, h, Option.isSome_some, ite_true, Option.getD_some]
      rw [log_mul (exp_pos _).ne' hp.ne', log_exp]; ring
  have h2 : ∑ i, (D i).n * ((D i).ratio β * ∑ j ∈ (D i).ran, d j) = ∑ j, d j * load D β j := by
    simp only [load, mul_sum, sum_filter]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [← sum_filter_add_sum_filter_not univ (fun j => j ∈ (D i).ran)]
    rw [show (univ.filter fun j => j ∈ (D i).ran) = (D i).ran by ext; simp]
    have h0 : ∑ x with x ∉ (D i).ran, (if x ∈ (D i).ran then d x * ((D i).n * (D i).ratio β) else 0) = 0 := sum_eq_zero fun x hx => ite_eq_right (mem_filter.1 hx).2
    have h3 : ∑ x ∈ (D i).ran, (if x ∈ (D i).ran then d x * ((D i).n * (D i).ratio β) else 0) = ∑ x ∈ (D i).ran, d x * ((D i).n * (D i).ratio β) := sum_congr rfl fun x hx => ite_eq_left hx
    simp only [mul_ite, mul_zero] at h0 h3 ⊢
    rw [h0, h3, add_zero]; exact sum_congr rfl fun x _ => by ring
  simp only [stepLik, h1, sum_sub_distrib, h2, failures, sum_filter]

/-! ## One value of the coefficients -/

/-- The tangent of `log (1 - exp (-y))` where its slope is `k`. -/
lemma tangent {y k : ℝ} (hy : 0 < y) (hk : 0 ≤ k) : log (1 - exp (-y)) ≤ k * y + psi k := by
  have h0 : 0 < 1 - exp (-y) := sub_pos.2 (exp_lt_one' (neg_lt_zero.2 hy))
  rcases hk.eq_or_lt with rfl | hk
  · simp only [zero_mul, psi_zero, add_zero]; exact log_nonpos h0.le (by linarith [exp_pos (-y)])
  · have h1 := log_le_sub_one_of_pos (show 0 < (1 + k) * (1 - exp (-y)) by positivity)
    have h2 := log_le_sub_one_of_pos (show 0 < (1 + k) / k * exp (-y) by positivity)
    rw [log_mul (by positivity) h0.ne'] at h1
    rw [log_mul (by positivity) (exp_pos _).ne', log_exp, log_div (by positivity) hk.ne'] at h2
    have h3 : k * (log (1 + k) - log k + -y) ≤ k * ((1 + k) / k * exp (-y) - 1) := mul_le_mul_of_nonneg_left h2 hk.le
    have h4 : k * ((1 + k) / k * exp (-y) - 1) = (1 + k) * exp (-y) - k := by field_simp
    unfold psi; nlinarith

/-- It touches there. -/
lemma tangent_touches {y : ℝ} (hy : 0 < y) : log (1 - exp (-y)) = 1 / (exp y - 1) * y + psi (1 / (exp y - 1)) := by
  have h1 : 0 < exp y - 1 := sub_pos.2 (one_lt_exp_iff.2 hy)
  have h2 : 1 + 1 / (exp y - 1) = exp y / (exp y - 1) := by field_simp; ring
  have h3 : 1 - exp (-y) = (exp y - 1) / exp y := by rw [exp_neg]; have := exp_pos y; field_simp
  rw [psi, h2, h3, log_div h1.ne' (exp_pos _).ne', log_div (exp_pos _).ne' h1.ne', log_div one_ne_zero h1.ne', log_exp, log_one]
  field_simp; ring

/-- The hazards of the failures, step by step. -/
lemma pull_sum (D : ι → StepRow p m) (β : Fin p → ℝ) (k : ι → ℝ) (d : Fin m → ℝ) :
    ∑ i ∈ failures D, (D i).n * (k i * (D i).over β d) = ∑ j, d j * pull D β k j := by
  simp only [pull, StepRow.over, mul_sum, sum_filter]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [← sum_filter_add_sum_filter_not univ (fun j => j ∈ (D i).fails.getD ∅)]
  rw [show (univ.filter fun j => j ∈ (D i).fails.getD ∅) = (D i).fails.getD ∅ by ext; simp]
  have h0 : ∑ x with x ∉ (D i).fails.getD ∅, d x * (if x ∈ (D i).fails.getD ∅ then (D i).n * k i * (D i).ratio β else 0) = 0 :=
    sum_eq_zero fun x hx => by rw [ite_eq_right (mem_filter.1 hx).2, mul_zero]
  rw [h0, add_zero]
  exact sum_congr rfl fun x hx => by rw [ite_eq_left hx]; ring

/-- **Theorem 9** of semiparametric.rst, for one value of the coefficients: any numbers `k i ≥ 0` with `P j ≤ Q j` at every step give a ceiling over all baselines. -/
theorem cover_baseline {D : ι → StepRow p m} (hn : ∀ i, 0 ≤ (D i).n) (β : Fin p → ℝ) {k : ι → ℝ} (hk : ∀ i, 0 ≤ k i) (h : ∀ j, pull D β k j ≤ load D β j) {d : Fin m → ℝ} (hd : Possible D d) :
    stepLik D β d ≤ ∑ i ∈ failures D, (D i).n * psi (k i) := by
  rw [stepLik_eq hd]
  have h1 : ∑ i ∈ failures D, (D i).n * log (1 - exp (-(D i).over β d)) ≤ ∑ i ∈ failures D, ((D i).n * (k i * (D i).over β d) + (D i).n * psi (k i)) := sum_le_sum fun i hi => by
    rw [← mul_add]; exact mul_le_mul_of_nonneg_left (tangent (over_pos hd β hi) (hk i)) (hn i)
  rw [sum_add_distrib, pull_sum] at h1
  have h2 : ∑ j, d j * pull D β k j ≤ ∑ j, d j * load D β j := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (h j) (hd.1 j)
  linarith

/-- The baseline with `t` more at step `j`. -/
def raise (d : Fin m → ℝ) (j : Fin m) (t : ℝ) : Fin m → ℝ := fun i => d i + if i = j then t else 0

lemma raise_zero (d : Fin m → ℝ) (j : Fin m) : raise d j 0 = d := by ext; simp [raise]

/-- The slope of the log-likelihood in the rise at step `j`. -/
lemma deriv_step {D : ι → StepRow p m} (β : Fin p → ℝ) {d : Fin m → ℝ} (hd : Possible D d) (j : Fin m) :
    HasDerivAt (fun t : ℝ => ∑ i ∈ failures D, (D i).n * log (1 - exp (-(D i).over β (raise d j t))) - ∑ i, raise d j t i * load D β i)
      (pull D β (fun i => 1 / (exp ((D i).over β d) - 1)) j - load D β j) 0 := by
  have e1 : ∀ i, ∀ t : ℝ, (D i).over β (raise d j t) = (D i).over β d + (if j ∈ (D i).fails.getD ∅ then (D i).ratio β else 0) * t := fun i t => by
    simp only [StepRow.over, raise, sum_add_distrib, mul_add, sum_ite_eq']
    split_ifs <;> simp
  have e2 : ∀ t : ℝ, ∑ i, raise d j t i * load D β i = ∑ i, d i * load D β i + t * load D β j := fun t => by
    simp only [raise, add_mul, sum_add_distrib, ite_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]
  simp only [e1, e2]
  have h1 : ∀ i ∈ failures D, HasDerivAt (fun t : ℝ => (D i).n * log (1 - exp (-((D i).over β d + (if j ∈ (D i).fails.getD ∅ then (D i).ratio β else 0) * t))))
      ((D i).n * ((if j ∈ (D i).fails.getD ∅ then (D i).ratio β else 0) * (1 / (exp ((D i).over β d) - 1)))) 0 := fun i hi => by
    have hy := over_pos hd β hi
    set y := (D i).over β d
    set a := (if j ∈ (D i).fails.getD ∅ then (D i).ratio β else 0)
    have hp : 1 - exp (-(y + a * 0)) ≠ 0 := by rw [mul_zero, add_zero]; exact (sub_pos.2 (exp_lt_one' (neg_lt_zero.2 hy))).ne'
    have h2 := ((((((hasDerivAt_id (0:ℝ)).const_mul a).const_add y).neg).exp).const_sub 1 |>.log hp).const_mul (D i).n
    refine h2.congr_deriv ?_
    have h3 : 0 < exp y - 1 := sub_pos.2 (one_lt_exp_iff.2 hy)
    simp only [id, Pi.neg_apply, mul_zero, add_zero, mul_one]
    rw [exp_neg]
    have h4 := exp_pos y
    have h5 : 1 - (exp y)⁻¹ ≠ 0 := by rw [← exp_neg]; simpa using hp
    field_simp
  have h2 := (HasDerivAt.fun_sum h1).sub (((hasDerivAt_id (0:ℝ)).mul_const (load D β j)).const_add (∑ i, d i * load D β i))
  refine h2.congr_deriv ?_
  simp only [pull, sum_filter, one_mul]
  congr 1
  exact sum_congr rfl fun i _ => by split_ifs <;> ring

/-- **Theorem 9** of semiparametric.rst, the last sentence: at a best baseline, `k i = 1 / (exp (y i) - 1)` meets the condition and its ceiling is the log-likelihood. -/
theorem cover_baseline_reached {D : ι → StepRow p m} (β : Fin p → ℝ) {d : Fin m → ℝ} (hd : Possible D d) (best : ∀ e, Possible D e → stepLik D β e ≤ stepLik D β d) :
    (∀ j, pull D β (fun i => 1 / (exp ((D i).over β d) - 1)) j ≤ load D β j) ∧ stepLik D β d = ∑ i ∈ failures D, (D i).n * psi (1 / (exp ((D i).over β d) - 1)) := by
  have up : ∀ j, ∀ t : ℝ, 0 ≤ t → Possible D (raise d j t) := fun j t ht => by
    have h1 : ∀ i, d i ≤ raise d j t i := fun i => by unfold raise; split_ifs <;> linarith
    exact ⟨fun i => (hd.1 i).trans (h1 i), fun i I hI => (hd.2 i I hI).trans_le (sum_le_sum fun x _ => h1 x)⟩
  have first : ∀ j, pull D β (fun i => 1 / (exp ((D i).over β d) - 1)) j ≤ load D β j := fun j => by
    by_contra hc
    push Not at hc
    have h1 := (hasDerivAt_iff_tendsto_slope.1 (deriv_step β hd j)).mono_left (nhdsWithin_mono (0:ℝ) (fun t (ht : t ∈ Set.Ioi (0:ℝ)) => (ne_of_gt ht : t ≠ 0)))
    obtain ⟨t, h2, h3⟩ := ((h1.eventually_const_lt (sub_pos.2 hc)).and self_mem_nhdsWithin).exists
    have h3 : 0 < t := h3
    rw [slope_def_field, sub_zero] at h2
    have h4 := (div_pos_iff_of_pos_right h3).1 h2
    have h5 := best _ (up j t h3.le)
    rw [stepLik_eq (up j t h3.le), stepLik_eq hd] at h5
    simp only [raise_zero] at h4
    linarith
  have zero : ∀ j, d j * pull D β (fun i => 1 / (exp ((D i).over β d) - 1)) j = d j * load D β j := fun j => by
    rcases (hd.1 j).eq_or_lt with h0 | h0
    · rw [← h0, zero_mul, zero_mul]
    · congr 1
      refine le_antisymm (first j) ?_
      by_contra hc
      push Not at hc
      have near : ∀ᶠ t in nhds (0:ℝ), Possible D (raise d j t) := by
        have h1 : ∀ᶠ t in nhds (0:ℝ), 0 ≤ d j + t := by
          have : Filter.Tendsto (fun t : ℝ => d j + t) (nhds 0) (nhds (d j + 0)) := (continuous_const.add continuous_id).tendsto 0
          exact (this.eventually_const_lt (by simpa using h0)).mono fun _ h => h.le
        have h2 : ∀ᶠ t in nhds (0:ℝ), ∀ i, ∀ I, (D i).fails = some I → 0 < ∑ x ∈ I, raise d j t x := by
          refine Filter.eventually_all.2 fun i => ?_
          rcases hf : (D i).fails with _ | I
          · exact .of_forall fun t I hI => by simp at hI
          · have : Filter.Tendsto (fun t : ℝ => ∑ x ∈ I, raise d j t x) (nhds 0) (nhds (∑ x ∈ I, raise d j 0 x)) := by
              refine Continuous.tendsto (f := fun t : ℝ => ∑ x ∈ I, raise d j t x) ?_ 0
              simp only [raise, sum_add_distrib, sum_ite_eq']
              split_ifs <;> fun_prop
            refine (this.eventually_const_lt (by rw [raise_zero]; exact hd.2 i I hf)).mono fun t ht J hJ => ?_
            obtain rfl := Option.some.inj hJ; exact ht
        filter_upwards [h1, h2] with t a b
        refine ⟨fun i => ?_, b⟩
        unfold raise
        split_ifs with h
        · subst h; exact a
        · simpa using hd.1 i
      have hmax : IsLocalMax (fun t : ℝ => ∑ i ∈ failures D, (D i).n * log (1 - exp (-(D i).over β (raise d j t))) - ∑ i, raise d j t i * load D β i) 0 := by
        filter_upwards [near] with t ht
        have h5 := best _ ht
        rw [stepLik_eq ht, stepLik_eq hd] at h5
        simp only [raise_zero]; exact h5
      have := hmax.hasDerivAt_eq_zero (deriv_step β hd j)
      linarith
  refine ⟨first, ?_⟩
  have h1 : ∑ i ∈ failures D, (D i).n * log (1 - exp (-(D i).over β d)) = ∑ i ∈ failures D, ((D i).n * (1 / (exp ((D i).over β d) - 1) * (D i).over β d) + (D i).n * psi (1 / (exp ((D i).over β d) - 1))) :=
    sum_congr rfl fun i hi => by rw [← mul_add, ← tangent_touches (over_pos hd β hi)]
  rw [stepLik_eq hd, h1, sum_add_distrib, pull_sum D β (fun i => 1 / (exp ((D i).over β d) - 1)), sum_congr rfl fun j _ => zero j]; ring

/-! ## A box of coefficients -/

/-- The box about `β` with the half widths `h`. -/
def InBox (h δ : Fin p → ℝ) : Prop := ∀ c, |δ c| ≤ h c

/-- The corners of the box. -/
def corner (h : Fin p → ℝ) (s : Fin p → Bool) : Fin p → ℝ := fun c => if s c then h c else -h c

/-- A convex function on the box is at most what it is at the corners. -/
lemma le_corners {f : (Fin p → ℝ) → ℝ} (hf : ConvexOn ℝ Set.univ f) {h : Fin p → ℝ} {M : ℝ} (hM : ∀ s, f (corner h s) ≤ M) {δ : Fin p → ℝ} (hδ : InBox h δ) : f δ ≤ M := by
  have h1 : δ ∈ convexHull ℝ (Set.range (corner h)) := by
    have e : Set.range (corner h) = Set.univ.pi fun c => ({-h c, h c} : Set ℝ) := by
      ext v; simp only [Set.mem_range, Set.mem_univ_pi, Set.mem_insert_iff, Set.mem_singleton_iff]
      constructor
      · rintro ⟨s, rfl⟩ c; unfold corner; split_ifs <;> simp
      · intro hv
        refine ⟨fun c => decide (v c = h c), funext fun c => ?_⟩
        unfold corner
        by_cases hc : v c = h c
        · simp [hc]
        · rw [(hv c).resolve_right hc]
          simp only [decide_eq_true_eq]
          by_cases e : -h c = h c <;> simp [e]
          exact fun q => absurd q hc
    rw [e, convexHull_pi]
    refine Set.mem_univ_pi.2 fun c => ?_
    have h0 : -h c ≤ h c := by have := (abs_nonneg _).trans (hδ c); linarith
    rw [convexHull_pair, segment_eq_Icc h0]
    exact abs_le.1 (hδ c)
  obtain ⟨y, ⟨s, rfl⟩, hy⟩ := hf.exists_ge_of_mem_convexHull (Set.subset_univ _) h1
  exact hy.trans (hM s)

lemma convex_sum {α : Type*} (t : Finset α) {f : α → (Fin p → ℝ) → ℝ} (h : ∀ i, ConvexOn ℝ Set.univ (f i)) : ConvexOn ℝ Set.univ fun x => ∑ i ∈ t, f i x := by
  classical
  induction t using Finset.induction_on with
  | empty => simpa using convexOn_const (0:ℝ) convex_univ
  | insert i t hi ih => simp only [sum_insert hi]; exact (h i).add ih

lemma ratio_move (r : StepRow p m) (β δ : Fin p → ℝ) : r.ratio (β + δ) = r.ratio β * exp (δ ⬝ᵥ r.z) := by
  simp only [StepRow.ratio, add_dotProduct, exp_add]

/-- `T j`: the plane that `Q j` is above. -/
noncomputable def loadPlane (D : ι → StepRow p m) (β δ : Fin p → ℝ) (j : Fin m) : ℝ := ∑ i with j ∈ (D i).ran, (D i).n * (D i).ratio β * (1 + δ ⬝ᵥ (D i).z)

/-- The least that `Q j` can be on the box. -/
noncomputable def loadLeast (D : ι → StepRow p m) (β h : Fin p → ℝ) (j : Fin m) : ℝ := ∑ i with j ∈ (D i).ran, (D i).n * (D i).ratio β * exp (-∑ c, |(D i).z c| * h c)

lemma dot_le_box {h δ : Fin p → ℝ} (hδ : InBox h δ) (a : Fin p → ℝ) : |δ ⬝ᵥ a| ≤ ∑ c, |a c| * h c :=
  (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun c _ => by rw [abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_left (hδ c) (abs_nonneg _))

lemma plane_le_load {D : ι → StepRow p m} (hn : ∀ i, 0 ≤ (D i).n) (β δ : Fin p → ℝ) (j : Fin m) : loadPlane D β δ j ≤ load D (β + δ) j := by
  refine sum_le_sum fun i _ => ?_
  rw [ratio_move, ← mul_assoc]
  exact mul_le_mul_of_nonneg_left (by linarith [add_one_le_exp (δ ⬝ᵥ (D i).z)]) (mul_nonneg (hn i) (ratio_pos _ _).le)

lemma least_le_load {D : ι → StepRow p m} (hn : ∀ i, 0 ≤ (D i).n) (β : Fin p → ℝ) {h δ : Fin p → ℝ} (hδ : InBox h δ) (j : Fin m) : loadLeast D β h j ≤ load D (β + δ) j := by
  refine sum_le_sum fun i _ => ?_
  rw [ratio_move, ← mul_assoc]
  exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (abs_le.1 (dot_le_box hδ _)).1) (mul_nonneg (hn i) (ratio_pos _ _).le)

/-- `log k`, in place of `k`, in `ψ`: below its tangent. -/
lemma psi_exp_le (u v : ℝ) : psi (exp v) ≤ psi (exp u) + exp u * (u - log (1 + exp u)) * (v - u) := by
  set f : ℝ → ℝ := fun u => exp u * u - (1 + exp u) * log (1 + exp u) with hf
  have e : ∀ u, psi (exp u) = f u := fun u => by simp only [psi, hf, log_exp]
  have d1 : ∀ u, HasDerivAt f (exp u * (u - log (1 + exp u))) u := fun u => by
    have hp : (1 + exp u) ≠ 0 := by positivity
    have h1 := ((hasDerivAt_exp u).mul (hasDerivAt_id u)).sub (((hasDerivAt_exp u).const_add 1).mul (((hasDerivAt_exp u).const_add 1).log hp))
    refine h1.congr_deriv ?_
    simp only [id]; field_simp; ring
  have d2 : ∀ u, HasDerivAt (fun u => exp u * (u - log (1 + exp u))) (exp u * (u - log (1 + exp u)) + exp u * (1 - exp u / (1 + exp u))) u := fun u => by
    have hp : (1 + exp u) ≠ 0 := by positivity
    exact (hasDerivAt_exp u).mul ((hasDerivAt_id u).sub (((hasDerivAt_exp u).const_add 1).log hp))
  have neg : ∀ u, exp u * (u - log (1 + exp u)) + exp u * (1 - exp u / (1 + exp u)) ≤ 0 := fun u => by
    have hp : 0 < 1 + exp u := by positivity
    have h1 := log_le_sub_one_of_pos (show 0 < exp u / (1 + exp u) by positivity)
    rw [log_div (exp_pos _).ne' hp.ne', log_exp] at h1
    have := exp_pos u; nlinarith
  have hc : ConcaveOn ℝ Set.univ f := concaveOn_of_hasDerivWithinAt2_nonpos convex_univ (fun u _ => (d1 u).continuousAt.continuousWithinAt)
    (fun u _ => (d1 u).hasDerivWithinAt) (fun u _ => (d2 u).hasDerivWithinAt) fun u _ => neg u
  rw [e, e]
  rcases lt_trichotomy u v with h | rfl | h
  · have := hc.slope_le_of_hasDerivAt (Set.mem_univ u) (Set.mem_univ v) h (d1 u)
    rw [slope_def_field, div_le_iff₀ (by linarith)] at this; linarith
  · simp
  · have := hc.le_slope_of_hasDerivAt (Set.mem_univ v) (Set.mem_univ u) h (d1 u)
    rw [slope_def_field, le_div_iff₀ (by linarith)] at this; linarith

lemma exp_line_convex {c : ℝ} (hc : 0 ≤ c) (b : ℝ) (v : Fin p → ℝ) : ConvexOn ℝ Set.univ fun δ : Fin p → ℝ => c * exp (b + δ ⬝ᵥ v) := by
  refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
  have h1 := convexOn_exp.2 (Set.mem_univ (b + x ⬝ᵥ v)) (Set.mem_univ (b + y ⬝ᵥ v)) hs ht hst
  have e : b + (s • x + t • y) ⬝ᵥ v = s • (b + x ⬝ᵥ v) + t • (b + y ⬝ᵥ v) := by
    simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]; linear_combination (-b) * hst
  simp only [e]
  have h2 := mul_le_mul_of_nonneg_left h1 hc
  simp only [smul_eq_mul] at h2 ⊢
  linarith

/-- `P j - T j` is convex. -/
lemma excess_convex {D : ι → StepRow p m} (hn : ∀ i, 0 ≤ (D i).n) (β : Fin p → ℝ) (l : ι → ℝ) (a : ι → Fin p → ℝ) (j : Fin m) :
    ConvexOn ℝ Set.univ fun δ : Fin p → ℝ => pull D (β + δ) (fun i => exp (l i + δ ⬝ᵥ a i)) j - loadPlane D β δ j := by
  have h1 : ConvexOn ℝ Set.univ fun δ : Fin p → ℝ => pull D (β + δ) (fun i => exp (l i + δ ⬝ᵥ a i)) j := by
    have e : (fun δ : Fin p → ℝ => pull D (β + δ) (fun i => exp (l i + δ ⬝ᵥ a i)) j) =
        fun δ => ∑ i ∈ failures D with j ∈ (D i).fails.getD ∅, (D i).n * (D i).ratio β * exp (l i + δ ⬝ᵥ (a i + (D i).z)) := by
      funext δ
      exact sum_congr rfl fun i _ => by rw [ratio_move, dotProduct_add, ← add_assoc, exp_add (l i + δ ⬝ᵥ a i)]; ring
    rw [e]
    exact convex_sum _ fun i => exp_line_convex (mul_nonneg (hn i) (ratio_pos _ _).le) _ _
  refine h1.sub ⟨convex_univ, fun x _ y _ s t _ _ hst => le_of_eq ?_⟩
  simp only [loadPlane, smul_eq_mul, mul_sum]
  rw [← sum_add_distrib]
  exact sum_congr rfl fun i _ => by simp only [add_dotProduct, smul_dotProduct, smul_eq_mul]; linear_combination ((D i).n * (D i).ratio β) * hst

/-- **Theorem 9** of semiparametric.rst, on a box. `l`, `a` are any numbers and `σ ≥ 0`; `ω j` is at least `P j - T j`, without the `σ`, at every corner, and `σ` is large enough for it. Then
at every value of the coefficients in the box, and with any baseline, the log-likelihood is at most the value at the middle and `h c` times the size of the slope there in each coefficient. -/
theorem cover_box {D : ι → StepRow p m} (hn : ∀ i, 0 ≤ (D i).n) (β h : Fin p → ℝ) (l : ι → ℝ) (a : ι → Fin p → ℝ) {σ : ℝ} (hσ : 0 ≤ σ) {ω : Fin m → ℝ}
    (hω : ∀ j s, pull D (β + corner h s) (fun i => exp (l i + corner h s ⬝ᵥ a i)) j - loadPlane D β (corner h s) j ≤ ω j)
    (hs : ∀ j, max (ω j) 0 ≤ (exp σ - 1) * loadLeast D β h j) {δ : Fin p → ℝ} (hδ : InBox h δ) {d : Fin m → ℝ} (hd : Possible D d) :
    stepLik D (β + δ) d ≤ ∑ i ∈ failures D, (D i).n * psi (exp (l i - σ)) +
      ∑ c, h c * |∑ i ∈ failures D, (D i).n * (exp (l i - σ) * (l i - σ - log (1 + exp (l i - σ)))) * a i c| := by
  -- the condition holds all over the box
  have h1 : ∀ j, pull D (β + δ) (fun i => exp (l i + δ ⬝ᵥ a i - σ)) j ≤ load D (β + δ) j := fun j => by
    have conv := excess_convex hn β l a j
    have h2 := le_corners conv (hω j) hδ
    have h3 := plane_le_load hn β δ j
    have h4 := least_le_load hn β hδ j
    have h5 : 0 ≤ exp σ - 1 := by linarith [add_one_le_exp σ]
    have h6 : pull D (β + δ) (fun i => exp (l i + δ ⬝ᵥ a i)) j ≤ exp σ * load D (β + δ) j := by
      have := (le_max_left (ω j) 0).trans ((hs j).trans (mul_le_mul_of_nonneg_left h4 h5)); linarith
    have h7 : pull D (β + δ) (fun i => exp (l i + δ ⬝ᵥ a i - σ)) j = exp (-σ) * pull D (β + δ) (fun i => exp (l i + δ ⬝ᵥ a i)) j := by
      simp only [pull, mul_sum, sub_eq_add_neg, exp_add _ (-σ)]; exact sum_congr rfl fun i _ => by ring
    rw [h7]
    calc exp (-σ) * pull D (β + δ) (fun i => exp (l i + δ ⬝ᵥ a i)) j ≤ exp (-σ) * (exp σ * load D (β + δ) j) := mul_le_mul_of_nonneg_left h6 (exp_pos _).le
      _ = load D (β + δ) j := by rw [← mul_assoc, ← exp_add]; simp
  refine (cover_baseline hn (β + δ) (fun i => (exp_pos _).le) h1 hd).trans ?_
  -- the ceiling is below its tangent
  have h2 : ∑ i ∈ failures D, (D i).n * psi (exp (l i + δ ⬝ᵥ a i - σ)) ≤
      ∑ i ∈ failures D, ((D i).n * psi (exp (l i - σ)) + (D i).n * (exp (l i - σ) * (l i - σ - log (1 + exp (l i - σ)))) * (δ ⬝ᵥ a i)) := sum_le_sum fun i _ => by
    have := mul_le_mul_of_nonneg_left (psi_exp_le (l i - σ) (l i + δ ⬝ᵥ a i - σ)) (hn i)
    refine this.trans_eq ?_
    ring
  rw [sum_add_distrib] at h2
  refine h2.trans (add_le_add le_rfl ?_)
  have h3 : ∑ i ∈ failures D, (D i).n * (exp (l i - σ) * (l i - σ - log (1 + exp (l i - σ)))) * (δ ⬝ᵥ a i) =
      ∑ c, δ c * ∑ i ∈ failures D, (D i).n * (exp (l i - σ) * (l i - σ - log (1 + exp (l i - σ)))) * a i c := by
    simp only [dotProduct, mul_sum]; rw [sum_comm]
    exact sum_congr rfl fun c _ => sum_congr rfl fun i _ => by ring
  rw [h3]
  refine sum_le_sum fun c _ => (le_abs_self _).trans ?_
  rw [abs_mul]; exact mul_le_mul_of_nonneg_right (hδ c) (abs_nonneg _)

/-! ## Outside every box -/

/-- `log (e ^ (-x) U) - U` at its highest. -/
lemma race {y U x : ℝ} (hy : 0 < y) (h : y ≤ exp (-x) * U) : log (1 - exp (-y)) - U ≤ -x - 1 := by
  have hU : 0 < U := pos_of_mul_pos_right (hy.trans_le h) (exp_pos _).le
  have h0 : 0 < 1 - exp (-y) := sub_pos.2 (exp_lt_one' (neg_lt_zero.2 hy))
  have h1 : log (1 - exp (-y)) ≤ log (exp (-x) * U) := log_le_log h0 (by linarith [add_one_le_exp (-y)])
  rw [log_mul (exp_pos _).ne' hU.ne', log_exp] at h1
  linarith [log_le_sub_one_of_pos hU]

/-- Of a failure and the units that ran through its steps, one for each step, or one for more: the log-likelihood is at most the part of these. -/
lemma lik_le_part {D : ι → StepRow p m} (hn : ∀ i, 1 ≤ (D i).n) {d : Fin m → ℝ} (hd : Possible D d) (β : Fin p → ℝ) {i : ι} {I : Finset (Fin m)} (hI : (D i).fails = some I)
    {w : Fin m → ι} (hw : ∀ j ∈ I, j ∈ (D (w j)).ran) :
    stepLik D β d ≤ log (1 - exp (-(D i).over β d)) - ∑ j ∈ I, (D (w j)).ratio β * d j := by
  classical
  have hi : i ∈ failures D := mem_filter.2 ⟨mem_univ _, by rw [hI]; rfl⟩
  have neg : ∀ x ∈ failures D, log (1 - exp (-(D x).over β d)) ≤ 0 := fun x hx =>
    log_nonpos (sub_pos.2 (exp_lt_one' (neg_lt_zero.2 (over_pos hd β hx)))).le (by linarith [exp_pos (-(D x).over β d)])
  have h1 : ∑ x ∈ failures D, (D x).n * log (1 - exp (-(D x).over β d)) ≤ log (1 - exp (-(D i).over β d)) := by
    rw [← add_sum_erase _ _ hi]
    have a : ∑ x ∈ (failures D).erase i, (D x).n * log (1 - exp (-(D x).over β d)) ≤ 0 := sum_nonpos fun x hx =>
      mul_nonpos_of_nonneg_of_nonpos (by linarith [hn x]) (neg x (mem_of_mem_erase hx))
    nlinarith [neg i hi, hn i]
  have h2 : ∑ j ∈ I, (D (w j)).ratio β * d j ≤ ∑ j, d j * load D β j := by
    refine (sum_le_sum fun j hj => ?_).trans (sum_le_univ_sum_of_nonneg fun j => mul_nonneg (hd.1 j) (sum_nonneg fun x _ => mul_nonneg (by linarith [hn x]) (ratio_pos _ _).le))
    rw [mul_comm]
    refine mul_le_mul_of_nonneg_left ?_ (hd.1 j)
    have b := single_le_sum (f := fun x => (D x).n * (D x).ratio β) (s := univ.filter fun x => j ∈ (D x).ran) (fun x _ => mul_nonneg (by linarith [hn x]) (ratio_pos _ _).le)
      (mem_filter.2 ⟨mem_univ (w j), hw j hj⟩)
    refine le_trans ?_ b
    nlinarith [hn (w j), ratio_pos (D (w j)) β]
  rw [stepLik_eq hd]; linarith

/-- **Theorem 9** of semiparametric.rst, outside every box: if unit `w` ran through every step that failure `i` may lie in, the log-likelihood is at most `-β ⬝ (z w - z i) - 1`, with any baseline. -/
theorem cover_outside {D : ι → StepRow p m} (hn : ∀ i, 1 ≤ (D i).n) {d : Fin m → ℝ} (hd : Possible D d) (β : Fin p → ℝ) {i w : ι} {I : Finset (Fin m)} (hI : (D i).fails = some I)
    (hw : I ⊆ (D w).ran) : stepLik D β d ≤ -(β ⬝ᵥ ((D w).z - (D i).z)) - 1 := by
  refine (lik_le_part hn hd β hI (w := fun _ => w) fun j hj => hw hj).trans ?_
  have hi : i ∈ failures D := mem_filter.2 ⟨mem_univ _, by rw [hI]; rfl⟩
  refine race (over_pos hd β hi) (le_of_eq ?_)
  rw [StepRow.over, hI, Option.getD_some, ← mul_sum, ← mul_assoc]; congr 1
  rw [StepRow.ratio, StepRow.ratio, ← exp_add, dotProduct_sub]; congr 1; ring

/-- The same with a unit of its own at each step, and one covariate: `q` is the least of the differences, and `β q ≥ 0`. (With `q > 0` it is for `β ≥ 0`, with `q < 0` and the differences below it for `β ≤ 0`.) -/
theorem cover_outside_steps {D : ι → StepRow 1 m} (hn : ∀ i, 1 ≤ (D i).n) {d : Fin m → ℝ} (hd : Possible D d) (β : Fin 1 → ℝ) {i : ι} {I : Finset (Fin m)} (hI : (D i).fails = some I)
    {w : Fin m → ι} (hw : ∀ j ∈ I, j ∈ (D (w j)).ran) {q : ℝ} (hq : ∀ j ∈ I, β 0 * q ≤ β 0 * ((D (w j)).z 0 - (D i).z 0)) : stepLik D β d ≤ -(β 0 * q) - 1 := by
  refine (lik_le_part hn hd β hI hw).trans ?_
  have hi : i ∈ failures D := mem_filter.2 ⟨mem_univ _, by rw [hI]; rfl⟩
  refine race (over_pos hd β hi) ?_
  rw [StepRow.over, hI, Option.getD_some, mul_sum, mul_sum]
  refine sum_le_sum fun j hj => ?_
  rw [← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (hd.1 j)
  rw [StepRow.ratio, StepRow.ratio, ← exp_add]
  refine exp_le_exp.2 ?_
  have := hq j hj
  simp only [dotProduct, Fin.sum_univ_one]; linarith

/-- **Theorem 9** of semiparametric.rst, the one box: where a sum of the differences `q`, with weights `μ ≥ 0`, is the coordinate `c` with the sign `s`, a log-likelihood of `t` or more needs `s β c ≤ (-1 - t) ∑ μ`. For both signs it is `|β c|`. -/
theorem cover_outside_box {D : ι → StepRow p m} (hn : ∀ i, 1 ≤ (D i).n) {d : Fin m → ℝ} (hd : Possible D d) (β : Fin p → ℝ) {κ : Type*} [Fintype κ] {f w : κ → ι} {I : κ → Finset (Fin m)}
    (hI : ∀ k, (D (f k)).fails = some (I k)) (hw : ∀ k, I k ⊆ (D (w k)).ran) {t : ℝ} (ht : t ≤ stepLik D β d) {μ : κ → ℝ} (hμ : ∀ k, 0 ≤ μ k) {c : Fin p} {s : ℝ}
    (e : ∑ k, μ k • ((D (w k)).z - (D (f k)).z) = Pi.single c s) : s * β c ≤ (-1 - t) * ∑ k, μ k := by
  have h1 : ∀ k, β ⬝ᵥ ((D (w k)).z - (D (f k)).z) ≤ -1 - t := fun k => by linarith [cover_outside hn hd β (hI k) (hw k)]
  have h2 : ∑ k, μ k * (β ⬝ᵥ ((D (w k)).z - (D (f k)).z)) = s * β c := by
    have := congrArg (fun v => β ⬝ᵥ v) e
    simp only [dotProduct_sum, dotProduct_smul, smul_eq_mul, dotProduct_single] at this
    rw [this, mul_comm]
  rw [← h2, mul_sum]
  exact sum_le_sum fun k _ => by rw [mul_comm (-1 - t)]; exact mul_le_mul_of_nonneg_left (h1 k) (hμ k)

/-! ## The halving -/

/-- A box from `a` to `b`. -/
def Box (a b : Fin p → ℝ) : Set (Fin p → ℝ) := Set.Icc a b

/-- What has been shown of a box when the halving of it ends: it has a ceiling of its own, or it was cut in one coordinate, anywhere, and both parts are shown. -/
inductive Shown (low : (Fin p → ℝ) → (Fin p → ℝ) → Prop) : (Fin p → ℝ) → (Fin p → ℝ) → Prop where
  | itself {a b} : low a b → Shown low a b
  | cut {a b} (c : Fin p) (x : ℝ) : Shown low a (Function.update b c x) → Shown low (Function.update a c x) b → Shown low a b

/-- **Theorem 9** of semiparametric.rst, the cover: what holds on every part that is not cut any more holds on the whole box. -/
theorem cover_halving {low : (Fin p → ℝ) → (Fin p → ℝ) → Prop} {good : (Fin p → ℝ) → Prop} (h : ∀ a b, low a b → ∀ β ∈ Box a b, good β) {a b : Fin p → ℝ} (hs : Shown low a b) : ∀ β ∈ Box a b, good β := by
  induction hs with
  | itself hl => exact h _ _ hl
  | cut c x _ _ h1 h2 =>
    intro β hβ
    rcases le_total (β c) x with hx | hx
    · refine h1 β ⟨hβ.1, fun i => ?_⟩
      by_cases hi : i = c
      · subst hi; simpa using hx
      · simpa [Function.update_of_ne hi] using hβ.2 i
    · refine h2 β ⟨fun i => ?_, hβ.2⟩
      by_cases hi : i = c
      · subst hi; simpa using hx
      · simpa [Function.update_of_ne hi] using hβ.1 i

/-- The whole of it: a value `t` met, one box that holds everything as good as it, and a ceiling `t + ε` on every part of that box. Then nothing is above `t + ε`. -/
theorem cover_all {D : ι → StepRow p m} {t ε : ℝ} (hε : 0 ≤ ε) {a b : Fin p → ℝ} (out : ∀ β d, Possible D d → t ≤ stepLik D β d → β ∈ Box a b)
    (hs : Shown (fun a b => ∀ β ∈ Box a b, ∀ d, Possible D d → stepLik D β d ≤ t + ε) a b) (β : Fin p → ℝ) {d : Fin m → ℝ} (hd : Possible D d) : stepLik D β d ≤ t + ε := by
  by_contra h
  exact h (cover_halving (good := fun β => ∀ d, Possible D d → stepLik D β d ≤ t + ε) (fun a b h => h) hs β (out β d hd (by linarith [not_le.1 h])) d hd)

#print axioms cover_outside
#print axioms cover_outside_steps
#print axioms cover_outside_box
#print axioms cover_halving
#print axioms cover_all
#print axioms cover_box
#print axioms cover_baseline
#print axioms cover_baseline_reached

end Surpyval.SemiparametricCover
