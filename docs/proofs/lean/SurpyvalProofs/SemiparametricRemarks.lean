import SurpyvalProofs.SemiparametricMixed
import SurpyvalProofs.SemiparametricMeans

/-!
# Regression with a free baseline: what the page says beside its theorems

Three claims of `docs/proofs/semiparametric.rst` that stand in the text.

* `aliased_any`: after the corollary, *the same holds with late entry, several causes and right truncation*: a covariate with one value in all the units whose chance depends on the hazard in a step has a coefficient that drops out;
* `plane_without_first_rises`: after Theorem 7, *a run's first increments at 0 … loses nothing*: the tangent plane in the other parameters bounds the log-likelihood at every point where those increments are above 0;
* `certain_step`, `certain_step_limit`: *Steps that no unit ran through*; `step_never_helps`: *Steps that never help*.
-/

open Real Finset Filter Topology
open scoped Matrix

namespace Surpyval.SemiparametricRemarks

/-! ## A covariate that drops out -/

section Alias

open SemiparametricMixed

variable {p m C : ℕ} {ι : Type*} [Fintype ι]

/-- What is known of the unit, or that it is in the data, depends on the hazard in step `j`. -/
def Uses (r : MixRow p m C) (j : Fin m) : Prop :=
  r.start ≤ j ∧ ((match r.what with
    | .running stop => (j : ℕ) < stop
    | .failed A => ∃ q ∈ A, j ≤ q.1) ∨ ∃ t, r.tau = some t ∧ (j : ℕ) < t)

/-- Add `s` to the coefficient of the covariate `k` for every cause, and multiply the hazard in step `j` by `exp (-s * ζ j)`. -/
noncomputable def shifted (k : Fin p) (ζ : Fin m → ℝ) (s : ℝ) (x : Par p m C) : Par p m C := (fun c => x.1 c + Pi.single k s, fun j => x.2.1 j ^ rexp (-(s * ζ j)), x.2.2)

/-- *The same holds with late entry, several causes and right truncation* where the covariate `k` has, for each step `j`, one value `ζ j` in all the units whose chance depends on the hazard in that step: any `s` can be added to its coefficient, and there are baselines that give the same log-likelihood. -/
theorem aliased_any {D : ι → MixRow p m C} {may : Fin m → Fin C → Prop} {k : Fin p} {ζ : Fin m → ℝ} (hD : ∀ i, (D i).Legal) (h : ∀ i j, Uses (D i) j → (D i).z k = ζ j) {x : Par p m C} (hx : Base D may x) (s : ℝ) :
    Base D may (shifted k ζ s x) ∧ mixLik D (shifted k ζ s x) = mixLik D x := by
  have dot : ∀ (c : Fin C) (z : Fin p → ℝ), rexp ((shifted k ζ s x).1 c ⬝ᵥ z) = rexp (x.1 c ⬝ᵥ z) * rexp (s * z k) := fun c z => by
    simp only [shifted, add_dotProduct, single_dotProduct]; rw [exp_add]
  have rat : ∀ (z : Fin p → ℝ) j, ratio (shifted k ζ s x) z j = ratio x z j * rexp (s * z k) := fun z j => by
    unfold ratio; rw [sum_mul]; refine sum_congr rfl fun c _ => ?_
    rw [dot, ← mul_assoc]; rfl
  have pst : ∀ i j, Uses (D i) j → past (shifted k ζ s x) (D i).z j = past x (D i).z j := fun i j hu => by
    unfold past; rw [rat, h i j hu]
    change (x.2.1 j ^ rexp (-(s * ζ j))) ^ (ratio x (D i).z j * rexp (s * ζ j)) = _
    rw [← rpow_mul (hx.1 j).1]; congr 1
    rw [mul_left_comm, ← exp_add, neg_add_cancel, exp_zero, mul_one]
  have fl : ∀ i j c, Uses (D i) j → fail (shifted k ζ s x) (D i).z j c = fail x (D i).z j c := fun i j c hu => by
    unfold fail; rw [pst i j hu, rat, dot, ← mul_assoc]
    change x.2.2 j c * rexp (x.1 c ⬝ᵥ (D i).z) * rexp (s * (D i).z k) / _ * _ = _
    rw [mul_div_mul_right _ _ (exp_pos _).ne']
  have up : ∀ i n, (∀ j : Fin m, (D i).start ≤ j → (j : ℕ) < n → Uses (D i) j) → (D i).upTo (shifted k ζ s x) n = (D i).upTo x n := fun i n hn => by
    refine prod_congr rfl fun j hj => pst i j ?_
    have := (mem_filter.1 hj).2; exact hn j this.1 this.2
  have sn : ∀ i, (D i).seen (shifted k ζ s x) = (D i).seen x := fun i => by
    unfold MixRow.seen
    rcases hw : (D i).what with stop | A
    · exact up i stop fun j h1 h2 => ⟨h1, .inl (by rw [hw]; exact h2)⟩
    · refine sum_congr rfl fun q hq => ?_
      rw [up i q.1 fun j h1 h2 => ⟨h1, .inl (by rw [hw]; exact ⟨q, hq, Fin.le_def.2 h2.le⟩)⟩]
      have hs : (D i).start ≤ q.1 := by have := (hD i).2; rw [hw] at this; exact (this.2 q hq).1
      rw [fl i q.1 q.2 ⟨hs, .inl (by rw [hw]; exact ⟨q, hq, le_rfl⟩)⟩]
  have wd : ∀ i, (D i).window (shifted k ζ s x) = (D i).window x := fun i => by
    unfold MixRow.window
    rcases ht : (D i).tau with _ | t
    · rfl
    · simp only; rw [up i t fun j h1 h2 => ⟨h1, .inr ⟨t, ht, h2⟩⟩]
  refine ⟨⟨fun j => ⟨rpow_nonneg (hx.1 j).1 _, rpow_le_one (hx.1 j).1 (hx.1 j).2 (exp_pos _).le⟩, hx.2.1, hx.2.2.1, hx.2.2.2.1, fun j hj => hx.2.2.2.2 j ?_⟩, ?_⟩
  · exact ((rpow_eq_zero_iff_of_nonneg (hx.1 j).1).1 hj).1
  · unfold mixLik; exact sum_congr rfl fun i _ => by rw [sn, wd]

end Alias

/-! ## First increments at 0 -/

section Plane

open SemiparametricMeans

variable {V κ : Type*} [AddCommGroup V] [Module ℝ V]

/-- *A run's first increments at 0 have* `θ = -∞`*, and are left out of `y` and `w`. This loses nothing.* The log-likelihood `ell v l` has the other parameters `v`, and the increments `l ≥ 0`; on the convex set `S` of `v` it is concave in `v` and `θ = log l`. At `v₀` with the increments 0 its slope in `v` alone, towards `v`, is `a`. Then at every `l > 0` it is at most the value of the plane there, `ell v₀ 0 + a`. (Of `ell` near `l = 0` only that it is continuous there is asked for.) -/
theorem plane_without_first_rises {S : Set V} {ell : V → (κ → ℝ) → ℝ} (hc : ConcaveOn ℝ (S ×ˢ Set.univ) fun q : V × (κ → ℝ) => ell q.1 fun k => rexp (q.2 k)) {v₀ v : V} (h0 : v₀ ∈ S) (hv : v ∈ S)
    (cont : ∀ t ∈ Set.Ico (0:ℝ) 1, ContinuousWithinAt (ell ((1 - t) • v₀ + t • v)) {l | ∀ k, 0 ≤ l k} 0)
    {a : ℝ} (slope : HasDerivWithinAt (fun t : ℝ => ell ((1 - t) • v₀ + t • v) 0) a (Set.Ici 0) 0) {l : κ → ℝ} (hl : ∀ k, 0 < l k) : ell v l ≤ ell v₀ 0 + a := by
  -- on the way from `v₀`, with the increments 0, to `(v, l)` the log-likelihood is at least the mean
  have way : ∀ t ∈ Set.Ioo (0:ℝ) 1, (1 - t) * ell v₀ 0 + t * ell v l ≤ ell ((1 - t) • v₀ + t • v) 0 := fun t ht => by
    have small : Tendsto (fun K : ℝ => fun _ : κ => rexp (-K)) atTop (𝓝[{l | ∀ k, 0 ≤ l k}] 0) :=
      tendsto_nhdsWithin_iff.2 ⟨tendsto_pi_nhds.2 fun k => tendsto_exp_neg_atTop_nhds_zero, .of_forall fun K k => (exp_pos _).le⟩
    have mean : Tendsto (fun K : ℝ => fun k : κ => rexp ((1 - t) * -K + t * log (l k))) atTop (𝓝[{l | ∀ k, 0 ≤ l k}] 0) := by
      refine tendsto_nhdsWithin_iff.2 ⟨tendsto_pi_nhds.2 fun k => tendsto_exp_atBot.comp ?_, .of_forall fun K k => (exp_pos _).le⟩
      exact tendsto_atBot_add_const_right _ _ (tendsto_neg_atTop_atBot.const_mul_atBot (by linarith [ht.2]))
    have c0 := cont 0 ⟨le_rfl, one_pos⟩
    rw [sub_zero, one_smul, zero_smul, add_zero] at c0
    have l1 := (c0.tendsto.comp small).const_mul (1 - t)
    have l2 := (cont t ⟨ht.1.le, ht.2⟩).tendsto.comp mean
    refine le_of_tendsto_of_tendsto (l1.add_const (t * ell v l)) l2 (.of_forall fun K => ?_)
    have := hc.2 (x := (v₀, fun _ => -K)) ⟨h0, Set.mem_univ _⟩ (y := (v, fun k => log (l k))) ⟨hv, Set.mem_univ _⟩ (sub_nonneg.2 ht.2.le) ht.1.le (by ring)
    simp only [smul_eq_mul, Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, Pi.add_apply, Pi.smul_apply, exp_log (hl _)] at this
    exact this
  have h1 := (hasDerivWithinAt_iff_tendsto_slope' (show (0:ℝ) ∉ Set.Ioi (0:ℝ) by simp)).1 (slope.mono Set.Ioi_subset_Ici_self)
  have h2 : ∀ᶠ t in 𝓝[>] (0:ℝ), ell v l - ell v₀ 0 ≤ _root_.slope (fun t : ℝ => ell ((1 - t) • v₀ + t • v) 0) 0 t := by
    filter_upwards [Ioo_mem_nhdsGT one_pos] with t ht
    have := way t ht
    simp only [slope_def_field, sub_zero, one_smul, zero_smul, add_zero]
    rw [le_div_iff₀ ht.1]; linarith
  linarith [ge_of_tendsto h1 h2]

end Plane

/-! ## One cause: steps that no unit ran through, and steps that never help -/

section Steps

variable {κ : Type*} [DecidableEq κ]

/-- The chance of a unit with the hazard ratio `e`, for one cause with the hazards `h` in the steps: it ran through the steps in `R`, and then failed in one of those in `A`, or (`none`) no more is known. -/
noncomputable def oneChance (R : Finset κ) (A : Option (Finset κ)) (e : ℝ) (h : κ → ℝ) : ℝ :=
  rexp (-(e * ∑ j ∈ R, h j)) * match A with
    | none => 1
    | some A => 1 - rexp (-(e * ∑ j ∈ A, h j))

omit [DecidableEq κ] in
/-- More hazard in the interval and less in the steps that were run through make a row more likely. -/
lemma oneChance_mono {R : Finset κ} {A : Option (Finset κ)} {e : ℝ} (he : 0 < e) {h h' : κ → ℝ} (h0 : ∀ j, 0 ≤ h j) (hR : ∑ j ∈ R, h' j ≤ ∑ j ∈ R, h j) (hA : ∀ B, A = some B → ∑ j ∈ B, h j ≤ ∑ j ∈ B, h' j) :
    oneChance R A e h ≤ oneChance R A e h' := by
  have r : rexp (-(e * ∑ j ∈ R, h j)) ≤ rexp (-(e * ∑ j ∈ R, h' j)) := exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left hR he.le))
  unfold oneChance
  rcases A with _ | B
  · simpa using r
  · refine mul_le_mul r (sub_le_sub_left (exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left (hA B rfl) he.le))) _) ?_ (exp_pos _).le
    exact sub_nonneg.2 (exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg he.le (sum_nonneg fun j _ => h0 j))))

/-- *Steps that no unit ran through*: more hazard in such a step makes no row less likely. -/
theorem certain_step {R : Finset κ} {A : Option (Finset κ)} {e : ℝ} (he : 0 < e) {h : κ → ℝ} (h0 : ∀ j, 0 ≤ h j) {j : κ} (hj : j ∉ R) {u : ℝ} (hu : h j ≤ u) : oneChance R A e h ≤ oneChance R A e (Function.update h j u) := by
  refine oneChance_mono he h0 (le_of_eq (sum_congr rfl fun i hi => Function.update_of_ne (ne_of_mem_of_not_mem hi hj) _ _)) fun B _ => sum_le_sum fun i _ => ?_
  rcases eq_or_ne i j with hij | hij
  · rw [hij, Function.update_self]; exact hu
  · rw [Function.update_of_ne hij]

/-- *An infinite hazard there is the best at any coefficients, and each failure that may lie in it is then certain once it is reached.* -/
theorem certain_step_limit {R A : Finset κ} {e : ℝ} (he : 0 < e) {h : κ → ℝ} {j : κ} (hj : j ∉ R) (hA : j ∈ A) : Tendsto (fun u => oneChance R (some A) e (Function.update h j u)) atTop (𝓝 (rexp (-(e * ∑ i ∈ R, h i)))) := by
  have hR : ∀ u, ∑ i ∈ R, Function.update h j u i = ∑ i ∈ R, h i := fun u => sum_congr rfl fun i hi => Function.update_of_ne (ne_of_mem_of_not_mem hi hj) _ _
  have hs : ∀ u, ∑ i ∈ A, Function.update h j u i = u + ∑ i ∈ A.erase j, h i := fun u => by
    rw [← add_sum_erase _ _ hA, Function.update_self]; congr 1
    exact sum_congr rfl fun i hi => Function.update_of_ne (ne_of_mem_erase hi) _ _
  simp only [oneChance, hR, hs]
  have : Tendsto (fun u => rexp (-(e * (u + ∑ i ∈ A.erase j, h i)))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_atTop_add_const_right _ _ tendsto_id).const_mul_atTop he)
  simpa using (this.const_sub 1).const_mul (rexp (-(e * ∑ i ∈ R, h i)))

/-- *Steps that never help.* Let step `i` be in the interval of every failure that step `j` is in, and be run through by no unit that did not run through `j`. Then moving the hazard of `j` to `i` makes no row less likely. -/
theorem step_never_helps {R : Finset κ} {A : Option (Finset κ)} {e : ℝ} (he : 0 < e) {h : κ → ℝ} (h0 : ∀ j, 0 ≤ h j) {i j : κ} (hij : i ≠ j) (hA : ∀ B, A = some B → j ∈ B → i ∈ B) (hR : i ∈ R → j ∈ R) :
    oneChance R A e h ≤ oneChance R A e (Function.update (Function.update h j 0) i (h i + h j)) := by
  set h' := Function.update (Function.update h j 0) i (h i + h j)
  have sums : ∀ B : Finset κ, ∑ k ∈ B, h' k = ∑ k ∈ B, h k + (if i ∈ B then h j else 0) - if j ∈ B then h j else 0 := fun B => by
    have e : ∀ k, h' k = h k + (if k = i then h j else 0) - if k = j then h j else 0 := fun k => by
      rcases eq_or_ne k i with h1 | h1
      · subst h1; simp only [h', Function.update_self, ite_eq_left, hij, ite_false, sub_zero]
      rcases eq_or_ne k j with h2 | h2
      · subst h2; simp [h', h1]
      · simp [h', h1, h2]
    simp only [e, sum_sub_distrib, sum_add_distrib, sum_ite_eq']
  have j0 := h0 j
  refine oneChance_mono he h0 ?_ fun B hB => ?_
  · rw [sums]
    by_cases h1 : i ∈ R
    · simp [h1, hR h1]
    · by_cases h2 : j ∈ R <;> simp [h1, h2, j0]
  · rw [sums]
    by_cases h2 : j ∈ B
    · simp [h2, hA B hB h2]
    · by_cases h1 : i ∈ B <;> simp [h1, h2, j0]

end Steps

end Surpyval.SemiparametricRemarks

#print axioms Surpyval.SemiparametricRemarks.aliased_any
#print axioms Surpyval.SemiparametricRemarks.plane_without_first_rises
#print axioms Surpyval.SemiparametricRemarks.certain_step
#print axioms Surpyval.SemiparametricRemarks.certain_step_limit
#print axioms Surpyval.SemiparametricRemarks.step_never_helps
