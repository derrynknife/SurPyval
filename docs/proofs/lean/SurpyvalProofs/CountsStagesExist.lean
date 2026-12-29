import SurpyvalProofs.CountsStages
import SurpyvalProofs.GeneralBest

/-!
# Is there a best Hypoexponential?

**Theorem 9** of `docs/proofs/counts.rst`: `stages_best_iff`. A row (`LifeRow`) is a failure at a known age, a failure in a range of ages `(l, r]` (`l = 0`: found failed by `r`), or a unit still running at an age. `stageLik` is the likelihood, a product of powers, for the rates of the stages.

The page follows the rates to 0 and to infinity. Here the likelihood, by the means of the stages, is continuous on all means that are not below 0 (`meanLik_continuous`) and tends to 0 where one of them tends to infinity (`meanLik_far`), if some unit has failed. So it has a highest point there; and a stage with the mean 0 is one stage less.
The page's second hypothesis, that some row does not allow a failure right after age 0, is not needed: without it neither side holds.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountsStagesExist

open CountsStages

/-- What is known of a unit, and its weight. -/
inductive LifeRow where
  /-- failed at the age `x` -/
  | seen (x n : ℝ)
  /-- failed after the age `l`, and by the age `r` -/
  | between (l r n : ℝ)
  /-- still running at the age `l` -/
  | after (l n : ℝ)

/-- Its weight. -/
def LifeRow.weight : LifeRow → ℝ
  | seen _ n => n
  | between _ _ n => n
  | after _ n => n

/-- The rows that make sense and say something. -/
def LifeRow.Legal : LifeRow → Prop
  | seen x n => 0 < x ∧ 0 < n
  | between l r n => 0 ≤ l ∧ l < r ∧ 0 < n
  | after l n => 0 < l ∧ 0 < n

/-- The unit has failed. -/
def LifeRow.Failed : LifeRow → Prop
  | seen _ _ => True
  | between _ _ _ => True
  | after _ _ => False

/-- The density, or the chance, of what is known, under a law with the distribution function `F` and the density `f`. -/
def LifeRow.chance (F f : ℝ → ℝ) : LifeRow → ℝ
  | seen x _ => f x
  | between l r _ => F r - F l
  | after l _ => 1 - F l

/-- The likelihood. -/
noncomputable def lifeLik (rows : List LifeRow) (F f : ℝ → ℝ) : ℝ := (rows.map fun r => r.chance F f ^ r.weight).prod

variable {k : ℕ} {rows : List LifeRow}

/-- The likelihood of stages with the means `m`. -/
noncomputable def meanLik (rows : List LifeRow) (m : Fin k → ℝ) : ℝ := lifeLik rows (failBy m) (density m)

/-- The likelihood of stages with the rates `r`. -/
noncomputable def stageLik (rows : List LifeRow) (r : Fin k → ℝ) : ℝ := meanLik rows fun i => (r i)⁻¹

/-- The rates of `k` stages. -/
def Rates (k : ℕ) : Set (Fin k → ℝ) := {r | ∀ i, 0 < r i}

/-! ## The chances -/

lemma Legal.weight_pos {r : LifeRow} (h : r.Legal) : 0 < r.weight := by
  cases r with
  | seen x n => exact h.2
  | between l r n => exact h.2.2
  | after l n => exact h.2

lemma failBy_eq {x : ℝ} (hx : 0 < x) : (fun m : Fin k → ℝ => failBy m x) = below (fun e => exp (-total e)) x := by
  ext m; rw [failBy, ite_eq_left hx]; rfl

lemma failBy_continuous (x : ℝ) : Continuous fun m : Fin k → ℝ => failBy m x := by
  rcases le_or_gt x 0 with h | h
  · have : (fun m : Fin k → ℝ => failBy m x) = fun _ => 0 := by ext m; rw [failBy, ite_eq_right (not_lt.2 h)]
    rw [this]; exact continuous_const
  · rw [failBy_eq h]; exact below_continuous plain_integrable h

lemma density_continuous {x : ℝ} (hx : 0 < x) : Continuous fun m : Fin k → ℝ => density m x := (below_continuous weight_integrable hx).div_const x

lemma failBy_far (x : ℝ) : Tendsto (fun m : Fin k → ℝ => failBy m x) (cocompact (Fin k → ℝ) ⊓ 𝓟 (Means k)) (𝓝 0) := by
  rcases le_or_gt x 0 with h | h
  · have : (fun m : Fin k → ℝ => failBy m x) = fun _ => 0 := by ext m; rw [failBy, ite_eq_right (not_lt.2 h)]
    rw [this]; exact tendsto_const_nhds
  · rw [failBy_eq h]; exact below_far plain_integrable

lemma density_far (x : ℝ) : Tendsto (fun m : Fin k → ℝ => density m x) (cocompact (Fin k → ℝ) ⊓ 𝓟 (Means k)) (𝓝 0) := by
  have := (below_far (k := k) (x := x) weight_integrable).div_const x
  rw [zero_div] at this; exact this

lemma failBy_mem (m : Fin k → ℝ) (x : ℝ) : 0 ≤ failBy m x ∧ failBy m x ≤ 1 := by
  unfold failBy
  split_ifs
  · refine ⟨integral_nonneg fun e => (exp_pos _).le, ?_⟩
    rw [← standard_one (k := k)]
    exact setIntegral_le_integral plain_integrable (ae_of_all _ fun e => (exp_pos _).le)
  · simp

lemma failBy_mono (m : Fin k → ℝ) : Monotone (failBy m) := by
  intro x y hxy
  rcases le_or_gt x 0 with h | h
  · rw [failBy, ite_eq_right (not_lt.2 h)]; exact (failBy_mem m y).1
  · rw [failBy, failBy, ite_eq_left h, ite_eq_left (h.trans_le hxy)]
    exact setIntegral_mono_set plain_integrable.integrableOn (ae_of_all _ fun e => (exp_pos _).le) (ae_of_all _ fun e (he : life m e ≤ x) => he.trans hxy)

lemma density_nonneg (m : Fin k → ℝ) {x : ℝ} (hx : 0 < x) : 0 ≤ density m x := by
  have h := failBy_deriv m hx
  rw [← h.deriv]; exact (failBy_mono m).deriv_nonneg

lemma chance_continuous {r : LifeRow} (h : r.Legal) : Continuous fun m : Fin k → ℝ => r.chance (failBy m) (density m) := by
  cases r with
  | seen x n => exact density_continuous h.1
  | between l r n => exact (failBy_continuous r).sub (failBy_continuous l)
  | after l n => exact continuous_const.sub (failBy_continuous l)

lemma chance_nonneg (m : Fin k → ℝ) {r : LifeRow} (h : r.Legal) : 0 ≤ r.chance (failBy m) (density m) := by
  cases r with
  | seen x n => exact density_nonneg m h.1
  | between l r n => exact sub_nonneg.2 (failBy_mono m h.2.1.le)
  | after l n => exact sub_nonneg.2 (failBy_mem m l).2

/-- No chance is above a bound that does not depend on the means. -/
lemma chance_bounded (k : ℕ) {r : LifeRow} (h : r.Legal) : ∃ B, ∀ m : Fin k → ℝ, r.chance (failBy m) (density m) ≤ B := by
  cases r with
  | seen x n =>
    refine ⟨(∫ e : Fin k → ℝ, ‖(k - total e) * exp (-total e)‖ ∂standard k) / x, fun m => div_le_div_of_nonneg_right ?_ h.1.le⟩
    refine (le_abs_self _).trans ?_
    rw [← Real.norm_eq_abs]
    refine (norm_integral_le_integral_norm _).trans ?_
    exact setIntegral_le_integral weight_integrable.norm (ae_of_all _ fun e => norm_nonneg _)
  | between l r n => exact ⟨1, fun m => by have := (failBy_mem m r).2; have := (failBy_mem m l).1; simp only [LifeRow.chance]; linarith⟩
  | after l n => exact ⟨1, fun m => by have := (failBy_mem m l).1; simp only [LifeRow.chance]; linarith⟩

lemma chance_far (k : ℕ) {r : LifeRow} (h : r.Failed) : Tendsto (fun m : Fin k → ℝ => r.chance (failBy m) (density m)) (cocompact (Fin k → ℝ) ⊓ 𝓟 (Means k)) (𝓝 0) := by
  cases r with
  | seen x n => exact density_far x
  | between l r n => have := (failBy_far (k := k) r).sub (failBy_far l); rw [sub_zero] at this; exact this
  | after l n => exact h.elim

/-! ## The likelihood -/

/-- By the means, 0 among them, the likelihood is continuous. -/
theorem meanLik_continuous (hr : ∀ r ∈ rows, r.Legal) : Continuous fun m : Fin k → ℝ => meanLik rows m := by
  unfold meanLik lifeLik
  induction rows with
  | nil => simpa using continuous_const
  | cons r t ih =>
    simp only [List.map_cons, List.prod_cons]
    exact ((chance_continuous (hr r (by simp))).rpow_const fun _ => Or.inr (Legal.weight_pos (hr r (by simp))).le).mul (ih fun q hq => hr q (by simp [hq]))

lemma meanLik_nonneg (hr : ∀ r ∈ rows, r.Legal) (m : Fin k → ℝ) : 0 ≤ meanLik rows m :=
  List.prod_nonneg (by simpa using fun r h => rpow_nonneg (chance_nonneg m (hr r h)) _)

lemma meanLik_bounded (k : ℕ) (hr : ∀ r ∈ rows, r.Legal) : ∃ B, ∀ m : Fin k → ℝ, meanLik rows m ≤ B := by
  unfold meanLik lifeLik
  induction rows with
  | nil => exact ⟨1, fun m => by simp⟩
  | cons r t ih =>
    obtain ⟨B, hB⟩ := ih fun q hq => hr q (by simp [hq])
    obtain ⟨A, hA⟩ := chance_bounded k (hr r (by simp))
    have hw := (Legal.weight_pos (hr r (by simp))).le
    refine ⟨(max A 0) ^ r.weight * B, fun m => ?_⟩
    simp only [List.map_cons, List.prod_cons]
    exact mul_le_mul (rpow_le_rpow (chance_nonneg m (hr r (by simp))) ((hA m).trans (le_max_left _ _)) hw) (hB m)
      (meanLik_nonneg (fun q hq => hr q (by simp [hq])) m) (rpow_nonneg (le_max_right _ _) _)

/-- If some unit has failed, the likelihood tends to 0 where some stage takes for ever. -/
theorem meanLik_far (k : ℕ) (hr : ∀ r ∈ rows, r.Legal) (hf : ∃ r ∈ rows, r.Failed) : Tendsto (fun m : Fin k → ℝ => meanLik rows m) (cocompact (Fin k → ℝ) ⊓ 𝓟 (Means k)) (𝓝 0) := by
  induction rows with
  | nil => simp at hf
  | cons r t ih =>
    have e : ∀ m : Fin k → ℝ, meanLik (r :: t) m = r.chance (failBy m) (density m) ^ r.weight * meanLik t m := fun m => by simp [meanLik, lifeLik]
    have hr1 := hr r (by simp)
    have hr2 : ∀ q ∈ t, q.Legal := fun q hq => hr q (by simp [hq])
    have hw := Legal.weight_pos hr1
    have n1 := fun m : Fin k → ℝ => rpow_nonneg (chance_nonneg m hr1) r.weight
    simp only [e]
    obtain ⟨q, hq, hqf⟩ := hf
    rcases List.mem_cons.1 hq with rfl | hq
    · obtain ⟨B, hB⟩ := meanLik_bounded k hr2
      have h1 := ((chance_far k hqf).rpow_const (p := q.weight) (Or.inr hw.le)).mul_const B
      rw [zero_rpow hw.ne', zero_mul] at h1
      exact squeeze_zero (fun m => mul_nonneg (n1 m) (meanLik_nonneg hr2 m)) (fun m => mul_le_mul_of_nonneg_left (hB m) (n1 m)) h1
    · obtain ⟨A, hA⟩ := chance_bounded k hr1
      have h1 := (ih hr2 ⟨q, hq, hqf⟩).const_mul ((max A 0) ^ r.weight)
      rw [mul_zero] at h1
      exact squeeze_zero (fun m => mul_nonneg (n1 m) (meanLik_nonneg hr2 m)) (fun m => mul_le_mul_of_nonneg_right (rpow_le_rpow (chance_nonneg m hr1) ((hA m).trans (le_max_left _ _)) hw.le) (meanLik_nonneg hr2 m)) h1

/-- A stage with the mean 0 can be left out. -/
lemma meanLik_drop (hr : ∀ r ∈ rows, r.Legal) (i : Fin (k + 1)) (m : Fin k → ℝ) : meanLik rows (i.insertNth 0 m : Fin (k + 1) → ℝ) = meanLik rows m := by
  unfold meanLik lifeLik; congr 1
  refine List.map_congr_left fun r h => ?_
  have h := hr r h
  cases r with
  | seen x n => simp only [LifeRow.chance, density_drop i m h.1]
  | between l r n => simp only [LifeRow.chance, failBy_drop i m]
  | after l n => simp only [LifeRow.chance, failBy_drop i m]

/-- What holds of all means above 0 holds of those that are 0 too. -/
lemma le_of_inside (hr : ∀ r ∈ rows, r.Legal) {c : ℝ} (h : ∀ r ∈ Rates k, stageLik rows r ≤ c) {m : Fin k → ℝ} (hm : m ∈ Means k) : meanLik rows m ≤ c := by
  have h1 : Tendsto (fun s : ℝ => meanLik rows fun i => m i + s) (𝓝[>] 0) (𝓝 (meanLik rows m)) := by
    have hc : Continuous fun s : ℝ => (fun i => m i + s : Fin k → ℝ) := by fun_prop
    have := (((meanLik_continuous (k := k) hr).comp hc).tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa [Function.comp_def] using this
  refine le_of_tendsto h1 (eventually_mem_nhdsWithin.mono fun s hs => ?_)
  have hs : 0 < s := hs
  have h2 := h (fun i => (m i + s)⁻¹) fun i => inv_pos.2 (add_pos_of_nonneg_of_pos (hm i) hs)
  simpa [stageLik] using h2

/-- **Theorem 9** of counts.rst. Let some unit have failed. There is a best law with `k + 1` stages exactly if some such law is at least as likely as every law with `k` stages. -/
theorem stages_best_iff (hr : ∀ r ∈ rows, r.Legal) (hf : ∃ r ∈ rows, r.Failed) :
    (∃ r, Highest (stageLik (k := k + 1) rows) (Rates (k + 1)) r) ↔ ∃ r ∈ Rates (k + 1), ∀ r' ∈ Rates k, stageLik rows r' ≤ stageLik rows r := by
  constructor
  · rintro ⟨r, hr1, hm⟩
    refine ⟨r, hr1, fun r' h' => ?_⟩
    have h1 := le_of_inside hr hm (m := (0 : Fin (k + 1)).insertNth 0 fun i => (r' i)⁻¹) fun i => by
      refine Fin.succAboveCases 0 ?_ (fun j => ?_) i
      · simp
      · simpa using (h' j).le
    rwa [meanLik_drop hr] at h1
  · rintro ⟨x, hx, hE⟩
    -- the highest point by the means, 0 among them
    have closed : IsClosed (Means (k + 1)) := by
      simp only [Means, ofPred_forall]; exact isClosed_iInter fun i => isClosed_le continuous_const (continuous_apply i)
    by_cases hall : ∀ y ∈ Rates (k + 1), stageLik rows y ≤ stageLik rows x
    · exact ⟨x, hx, hall⟩
    push Not at hall
    obtain ⟨y, hy, hlt⟩ := hall
    have hy' : (fun i => (y i)⁻¹) ∈ Means (k + 1) := fun i => (inv_pos.2 (hy i)).le
    have py : 0 < meanLik rows fun i => (y i)⁻¹ := lt_of_le_of_lt (meanLik_nonneg hr fun i => (x i)⁻¹) hlt
    obtain ⟨z, hz, hmax⟩ := ContinuousOn.exists_isMaxOn' (meanLik_continuous (k := k + 1) hr).continuousOn closed hy' (((meanLik_far (k + 1) hr hf).eventually (gt_mem_nhds py)).mono fun _ h => h.le)
    by_cases hin : ∀ i, 0 < z i
    · refine ⟨fun i => (z i)⁻¹, fun i => inv_pos.2 (hin i), fun w hw => ?_⟩
      have := hmax (show (fun i => (w i)⁻¹) ∈ Means (k + 1) from fun i => (inv_pos.2 (hw i)).le)
      simpa [stageLik] using this
    · push Not at hin
      obtain ⟨i, hi⟩ := hin
      have hi : z i = 0 := le_antisymm hi (hz i)
      have e : z = i.insertNth 0 (i.removeNth z) := by rw [← hi, Fin.insertNth_self_removeNth]
      have h2 := le_of_inside hr hE (m := i.removeNth z) fun j => hz _
      rw [← meanLik_drop hr i, ← e] at h2
      have h3 : meanLik rows (fun i => (y i)⁻¹) ≤ meanLik rows z := hmax hy'
      exact absurd (h3.trans h2) (not_le.2 hlt)

end Surpyval.CountsStagesExist

#print axioms Surpyval.CountsStagesExist.stages_best_iff
