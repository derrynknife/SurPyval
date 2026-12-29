import SurpyvalProofs.GrowthMusaCover

/-!
# `MusaOkumoto`: enough for a best curve

The remarks after Theorem 5 of `docs/proofs/growth.rst`: a mean time below that of a constant rate is enough (`musa_exists_enough`), and it is not needed (`musa_later_mean`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthMusaEnough

open GrowthRates GrowthEnds GrowthNear GrowthMusa GrowthMusaCover

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-- With a limit of minus infinity far out, a curve that is better than a constant rate is enough. -/
lemma exists_of_better (h : D.Legal) (hx : ∀ i, 0 < D.x i) (ha : ∃ j, D.a j = 0) (hn : NotFrom0 D) {s : ℝ} (hs : 0 < s) (hb : profile D (fun _ => 1) ≤ profile D (musa s)) : ∃ A s, BestMusa D A s := by
  have t : Tendsto (fun s => (profile D (musa s) : EReal)) atTop (𝓝 ⊥) := EReal.tendsto_coe_nhds_bot_iff.2 (musa_far_from0 h hx ha hn)
  exact (musa_best_iff_limits h hx t).2 ⟨s, hs, hb, bot_le⟩

/-- The remark after Theorem 5 of growth.rst for `MusaOkumoto`: some system is watched from the time 0, some event is not counted from it, and the events' mean time, each count put at the middle of its interval, is below the mean time watched. Then there is a best curve. -/
theorem musa_exists_enough (h : D.Legal) (hx : ∀ i, 0 < D.x i) (ha : ∃ j, D.a j = 0) (hn : NotFrom0 D) (hc : ∑ i, D.w i * D.x i + ∑ k, D.n k * ((D.l k + D.r k) / 2) < D.N * meanTW D 1) : ∃ A s, BestMusa D A s := by
  have p : 0 < musaC1 D 0 - musaD1 D 0 := by rw [musa_slope_zero h]; linarith
  have d := (musa_slopes h le_rfl).1.sub (musa_slopes h le_rfl).2
  have sl := (hasDerivAt_iff_tendsto_slope.1 d).eventually (lt_mem_nhds p)
  have sl := sl.filter_mono (nhdsWithin_mono (0:ℝ) (s := Ioi 0) (t := {0}ᶜ) fun x hx => (show 0 < x from hx).ne')
  obtain ⟨s, h3, h4⟩ := (sl.and self_mem_nhdsWithin).exists
  have h4 : 0 < s := h4
  rw [slope_def_field, sub_zero] at h3
  have := (div_pos_iff_of_pos_right h4).1 h3
  refine exists_of_better h hx ha hn h4 ?_
  have e0 : musa 0 = fun _ => 1 := by funext t; simp [musa]
  rw [← e0, musa_parts, musa_parts]
  simp only [Pi.sub_apply] at this; linarith

/-- One system watched from 0 to 1, with a failure at 1 / 100 and one at 1. -/
noncomputable def example2 : History (Fin 2) Empty Unit where
  x := ![1 / 100, 1]
  w _ := 1
  l := Empty.elim
  r := Empty.elim
  n := Empty.elim
  a _ := 0
  e _ := 1

/-- That is not needed: here the mean time of the failures is later than the middle of the time watched, and there is a best curve. -/
theorem musa_later_mean : example2.Legal ∧ (∑ i, example2.w i * example2.x i) / ∑ i, example2.w i > 1 / 2 ∧ ∃ A s, BestMusa example2 A s := by
  have x0 : ∀ i, 0 < example2.x i := fun i => by fin_cases i <;> norm_num [example2]
  have h : example2.Legal := {
    w_pos := fun _ => one_pos
    n_pos := fun k => k.elim
    l_nonneg := fun k => k.elim
    l_lt := fun k => k.elim
    a_nonneg := fun _ => le_rfl
    a_lt := fun _ => one_pos
    x_in := fun i => ⟨(), (x0 i).le, by fin_cases i <;> norm_num [example2]⟩
    k_in := fun k => k.elim
    some_event := ⟨Sum.inl 0⟩ }
  refine ⟨h, by norm_num [example2, Fin.sum_univ_two], exists_of_better h x0 ⟨(), rfl⟩ (Or.inl ⟨0⟩) one_pos ?_⟩
  have l2 := log_two_lt_d9
  have l0 := log_two_gt_d9
  have G : example2.G (musa 1) = log 2 := by
    unfold History.G
    rw [Fintype.sum_unique]
    show ∫ t in (0:ℝ)..1, musa 1 t = _
    rw [int_musa one_pos le_rfl zero_le_one]; norm_num
  have G0 : example2.G (fun _ => 1) = 1 := by
    unfold History.G; rw [Fintype.sum_unique]
    show ∫ _ in (0:ℝ)..1, (1:ℝ) = 1
    simp
  have N : example2.N = 2 := by unfold History.N; simp [example2]
  unfold profile
  rw [G, G0, N, log_one]
  simp only [Fin.sum_univ_two, Finset.univ_eq_empty, Finset.sum_empty]
  have e1 : musa 1 (example2.x 0) = 100 / 101 := by norm_num [musa, example2]
  have e2 : musa 1 (example2.x 1) = 1 / 2 := by norm_num [musa, example2]
  rw [e1, e2]
  -- `(log 2)² < 50 / 101`
  have k : log (log 2 ^ 2) ≤ log (100 / 101 * (1 / 2)) := log_le_log (by positivity) (by norm_num; nlinarith)
  rw [log_pow, log_mul (by norm_num) (by norm_num)] at k
  push_cast at k
  show (1 * log 1 + 1 * log 1 + 0 - 2 * 0 : ℝ) ≤ 1 * log (100 / 101) + 1 * log (1 / 2) + 0 - 2 * log (log 2)
  rw [log_one]; linarith

end Surpyval.GrowthMusaEnough

#print axioms Surpyval.GrowthMusaEnough.musa_exists_enough
#print axioms Surpyval.GrowthMusaEnough.musa_later_mean
