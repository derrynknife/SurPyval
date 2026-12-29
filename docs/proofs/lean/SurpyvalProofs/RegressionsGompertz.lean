import SurpyvalProofs.RegressionsConcave
import SurpyvalProofs.RegressionsModels

/-!
# The Gompertz's proportional hazards, with late entry

Part 2 of `docs/proofs/regressions.rst`. A row (`EntryRow`) has `n` units with the covariates `z`, watched from the age `e` to the age `t > e`, at which they failed or were still running. The hazard at the age `u` is `exp w(u)`, `w(u) = s u + a + c'z` (`LS.odds θ u z` with `θ = (s, a, c)`), with a shape `s` of either sign.

`gompertz_best_iff` and `gompertz_climb` are Theorem 7, for `GompertzPH` in its own parameters, and `clock_best_iff` and `clock_climb` are the same without a shape, for a hazard `q'(u) exp (a + c'z)`: an Exponential (`q = u`) and a Rayleigh (`q = u²`) with late entry.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsGompertz

open Surpyval.LS Surpyval.RegressionsLine Surpyval.RegressionsClimb Surpyval.RegressionsConcave Surpyval.RegressionsModels

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- `n` units watched from the age `e` to the age `t`, at which they failed or not. -/
structure EntryRow (p : ℕ) where
  failed : Bool
  e : ℝ
  t : ℝ
  n : ℝ
  z : Fin p → ℝ

def EntryRow.Legal (r : EntryRow p) : Prop := 0 < r.n ∧ 0 ≤ r.e ∧ r.e < r.t

/-- **(R)**. -/
def EntryRanked (D : ι → EntryRow p) : Prop := ∀ (c : Fin p → ℝ) (α : ℝ), (∀ i, c ⬝ᵥ (D i).z = α) → c = 0

/-- The log-likelihood from the log hazard `w`: the sum of `n w(t)` over the failures, less that of `n ∫ exp w` from `e` to `t` over all. -/
noncomputable def entryLik (D : ι → EntryRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  ∑ i, (D i).n * ((if (D i).failed then odds θ (D i).t (D i).z else 0) - ∫ u in (D i).e..(D i).t, exp (odds θ u (D i).z))

/-- The direction of Theorem 7: not 0, the shape does not fall, 0 at the age of each failure and at most 0 at the end of each unit still running. -/
def EntryWayOut (D : ι → EntryRow p) (h : Fin (p + 2) → ℝ) : Prop :=
  h ≠ 0 ∧ 0 ≤ h 0 ∧ ∀ i, if (D i).failed then odds h (D i).t (D i).z = 0 else odds h (D i).t (D i).z ≤ 0

variable {D : ι → EntryRow p}

lemma cont_w (θ : Fin (p + 2) → ℝ) (z : Fin p → ℝ) : Continuous fun u : ℝ => odds θ u z := by unfold odds; fun_prop

lemma smooth_uncurry (z : Fin p → ℝ) : ContDiff ℝ 1 (Function.uncurry fun (θ : Fin (p + 2) → ℝ) (u : ℝ) => exp (odds θ u z)) := by
  unfold odds dotProduct Function.uncurry; fun_prop

lemma entryLik_smooth : ContDiff ℝ 1 (entryLik D) := by
  unfold entryLik
  refine ContDiff.sum fun i _ => contDiff_const.mul (ContDiff.sub ?_ ?_)
  · split
    · unfold odds dotProduct; fun_prop
    · exact contDiff_const
  · have := ContDiffOn.parametric_intervalIntegral (μ := MeasureTheory.volume) (n := 1) (isOpen_univ : IsOpen (univ : Set (Fin (p + 2) → ℝ))) (a := (D i).e) (b := (D i).t) (f := fun θ u => exp (odds θ u (D i).z)) (smooth_uncurry (D i).z).contDiffOn
    exact contDiffOn_univ.1 this

omit [Fintype ι] in
/-- A direction that changes no hazard is 0. -/
lemma entry_zero [Nonempty ι] (hR : EntryRanked D) (hD : ∀ i, (D i).Legal) {h : Fin (p + 2) → ℝ} (hz : ∀ i, ∀ u ∈ Icc (D i).e (D i).t, odds h u (D i).z = 0) : h = 0 := by
  have h0 : h 0 = 0 := by
    obtain ⟨i⟩ := ‹Nonempty ι›
    have lt := (hD i).2.2
    have := odds_gap h (D i).e (D i).t (D i).z
    rw [hz i _ (right_mem_Icc.2 lt.le), hz i _ (left_mem_Icc.2 lt.le), sub_zero] at this
    exact (mul_eq_zero.1 this.symm).resolve_right (sub_pos.2 lt).ne'
  have key : ∀ i, (fun j : Fin p => h j.succ.succ) ⬝ᵥ (D i).z = -h 1 := fun i => by
    have := hz i _ (right_mem_Icc.2 (hD i).2.2.le)
    rw [odds, h0, zero_mul, zero_add] at this; linarith
  have c0 := hR _ _ key
  have h1 : h 1 = 0 := by
    obtain ⟨i⟩ := ‹Nonempty ι›
    have := key i; rw [c0, zero_dotProduct] at this; linarith
  funext j
  exact Fin.cases h0 (fun j => Fin.cases h1 (fun j => congrFun c0 j) j) j

/-- **Theorem 7** of regressions.rst, first sentence: the log-likelihood is strictly concave. -/
theorem entry_strictConcave [Nonempty ι] (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) : StrictConcaveOn ℝ univ (entryLik D) := by
  refine ⟨convex_univ, fun θ _ θ' _ hne a b ha hb hab => ?_⟩
  have o : ∀ u z, odds (a • θ + b • θ') u z = a * odds θ u z + b * odds θ' u z := fun u z => by rw [odds_add, odds_smul, odds_smul]
  -- one row whose hazard differs somewhere
  obtain ⟨j, v, hv, hj⟩ : ∃ i, ∃ u ∈ Icc (D i).e (D i).t, odds θ u (D i).z ≠ odds θ' u (D i).z := by
    by_contra hc; push Not at hc
    refine hne (sub_eq_zero.1 (entry_zero hR hD fun i u hu => ?_))
    rw [odds_sub, hc i u hu, sub_self]
  have ex : ∀ x y : ℝ, exp (a * x + b * y) ≤ a * exp x + b * exp y := fun x y => by simpa using convexOn_exp.2 (mem_univ x) (mem_univ y) ha.le hb.le hab
  have exs : ∀ x y : ℝ, x ≠ y → exp (a * x + b * y) < a * exp x + b * exp y := fun x y h => by simpa using strictConvexOn_exp.2 (mem_univ x) (mem_univ y) h ha hb hab
  have ci : ∀ θ z, Continuous fun u => exp (odds θ u z) := fun θ z => (cont_w (p := p) θ z).rexp
  have split : ∀ i, a * (∫ u in (D i).e..(D i).t, exp (odds θ u (D i).z)) + b * ∫ u in (D i).e..(D i).t, exp (odds θ' u (D i).z) = ∫ u in (D i).e..(D i).t, (a * exp (odds θ u (D i).z) + b * exp (odds θ' u (D i).z)) := fun i => by
    rw [intervalIntegral.integral_add (((ci θ _).const_mul a).intervalIntegrable _ _) (((ci θ' _).const_mul b).intervalIntegrable _ _), intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
  have le : ∀ i, ∫ u in (D i).e..(D i).t, exp (odds (a • θ + b • θ') u (D i).z) ≤ a * (∫ u in (D i).e..(D i).t, exp (odds θ u (D i).z)) + b * ∫ u in (D i).e..(D i).t, exp (odds θ' u (D i).z) := fun i => by
    have := split i
    refine (intervalIntegral.integral_mono_on (hD i).2.2.le ((ci _ _).intervalIntegrable _ _) ((show Continuous fun u => a * exp (odds θ u (D i).z) + b * exp (odds θ' u (D i).z) from ((ci θ _).const_mul a).add ((ci θ' _).const_mul b)).intervalIntegrable _ _) fun u _ => ?_).trans_eq this.symm
    rw [o]; exact ex _ _
  have lt : ∫ u in (D j).e..(D j).t, exp (odds (a • θ + b • θ') u (D j).z) < a * (∫ u in (D j).e..(D j).t, exp (odds θ u (D j).z)) + b * ∫ u in (D j).e..(D j).t, exp (odds θ' u (D j).z) := by
    have := split j
    refine (intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt (hD j).2.2 (ci _ _).continuousOn (show Continuous fun u => a * exp (odds θ u (D j).z) + b * exp (odds θ' u (D j).z) from ((ci θ _).const_mul a).add ((ci θ' _).const_mul b)).continuousOn (fun u _ => ?_) ⟨v, hv, ?_⟩).trans_eq this.symm
    · rw [o]; exact ex _ _
    · rw [o]; exact exs _ _ hj
  have lin : ∀ i, (if (D i).failed then odds (a • θ + b • θ') (D i).t (D i).z else 0) = a * (if (D i).failed then odds θ (D i).t (D i).z else 0) + b * (if (D i).failed then odds θ' (D i).t (D i).z else 0) := fun i => by
    split
    · exact o _ _
    · ring
  simp only [smul_eq_mul]
  have e : a * entryLik D θ + b * entryLik D θ' = ∑ i, (D i).n * (a * ((if (D i).failed then odds θ (D i).t (D i).z else 0) - ∫ u in (D i).e..(D i).t, exp (odds θ u (D i).z)) + b * ((if (D i).failed then odds θ' (D i).t (D i).z else 0) - ∫ u in (D i).e..(D i).t, exp (odds θ' u (D i).z))) := by
    rw [entryLik, entryLik, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ?_ (hD j).1⟩
  · rw [lin]; linarith [le i]
  · rw [lin]; linarith [lt]

/-- Along a way out the likelihood rises, from any place. -/
lemma entry_way_up [Nonempty ι] (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) {h : Fin (p + 2) → ℝ} (hw : EntryWayOut D h) (θ : Fin (p + 2) → ℝ) : entryLik D θ < entryLik D (θ + h) := by
  obtain ⟨hne, h0, hs⟩ := hw
  have end0 : ∀ i, odds h (D i).t (D i).z ≤ 0 := fun i => by have := hs i; split at this; exacts [this.le, this]
  have neg : ∀ i, ∀ u ∈ Icc (D i).e (D i).t, odds h u (D i).z ≤ 0 := fun i u hu => by
    have := odds_gap h u (D i).t (D i).z
    have := mul_nonneg h0 (sub_nonneg.2 hu.2)
    linarith [end0 i]
  obtain ⟨j, v, hv, hj⟩ : ∃ i, ∃ u ∈ Icc (D i).e (D i).t, odds h u (D i).z ≠ 0 := by
    by_contra hc; push Not at hc; exact hne (entry_zero hR hD hc)
  have ci : ∀ θ z, Continuous fun u => exp (odds θ u z) := fun θ z => (cont_w (p := p) θ z).rexp
  have lin : ∀ i, (if (D i).failed then odds (θ + h) (D i).t (D i).z else 0) = if (D i).failed then odds θ (D i).t (D i).z else 0 := fun i => by
    have := hs i
    split
    · rename_i hf; rw [ite_eq_left hf] at this; rw [odds_add, this, add_zero]
    · rfl
  refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ?_ (hD j).1⟩
  · rw [lin]
    have := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) (hD i).2.2.le ((ci (θ + h) (D i).z).intervalIntegrable _ _) ((ci θ (D i).z).intervalIntegrable _ _) fun u hu => exp_le_exp.2 (by rw [odds_add]; linarith [neg i u hu] : odds (θ + h) u (D i).z ≤ odds θ u (D i).z)
    linarith
  · rw [lin]
    have := intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt (hD j).2.2 (ci (θ + h) (D j).z).continuousOn (ci θ (D j).z).continuousOn
      (fun u hu => exp_le_exp.2 (by rw [odds_add]; linarith [neg j u (Ioc_subset_Icc_self hu)] : odds (θ + h) u (D j).z ≤ odds θ u (D j).z)) ⟨v, hv, exp_lt_exp.2 (by rw [odds_add]; linarith [lt_of_le_of_ne (neg j v hv) hj])⟩
    linarith

/-- An exponential beats a line. -/
lemma line_less_exp {A B C η : ℝ} (hB : 0 < B) (hη : 0 < η) : Tendsto (fun t : ℝ => A * t + C - B * exp (η * t)) atTop atBot := by
  have h1 : Tendsto (fun t : ℝ => t * (A - B * η ^ 2 / 2 * t) + C) atTop atBot := by
    refine tendsto_atBot_add_const_right _ C (tendsto_id.atTop_mul_atBot₀ ?_)
    have : Tendsto (fun t : ℝ => B * η ^ 2 / 2 * t) atTop atTop := tendsto_id.const_mul_atTop (by positivity)
    simpa [sub_eq_add_neg] using tendsto_atBot_add_const_left _ A (tendsto_neg_atTop_atBot.comp this)
  refine tendsto_atBot_mono' _ ?_ h1
  filter_upwards [eventually_ge_atTop 0] with t ht
  have := quadratic_le_exp_of_nonneg (mul_nonneg hη.le ht)
  have h2 : (η * t) ^ 2 / 2 ≤ exp (η * t) := by linarith [mul_nonneg hη.le ht]
  have := mul_le_mul_of_nonneg_left h2 hB.le
  nlinarith

/-- Without a way out the likelihood falls without end along every line. -/
lemma entry_lines (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, EntryWayOut D h) {d : Fin (p + 2) → ℝ} (hd : d ≠ 0) : Tendsto (fun t : ℝ => entryLik D (t • d)) atTop atBot := by
  set A := ∑ i, (D i).n * (if (D i).failed then odds d (D i).t (D i).z else 0) with hA
  have ci : ∀ θ z, Continuous fun u => exp (odds θ u z) := fun θ z => (cont_w (p := p) θ z).rexp
  have pos : ∀ (θ : Fin (p + 2) → ℝ) i, 0 ≤ ∫ u in (D i).e..(D i).t, exp (odds θ u (D i).z) := fun θ i => intervalIntegral.integral_nonneg (hD i).2.2.le fun u _ => (exp_pos _).le
  have form : ∀ t : ℝ, entryLik D (t • d) = A * t - ∑ i, (D i).n * ∫ u in (D i).e..(D i).t, exp (odds (t • d) u (D i).z) := fun t => by
    rw [entryLik, hA, Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : (if (D i).failed then odds (t • d) (D i).t (D i).z else 0) = t * (if (D i).failed then odds d (D i).t (D i).z else 0) := by split; exacts [odds_smul _ _ _ _, by ring]
    rw [this]; ring
  by_cases h1 : ∃ i, ∃ u ∈ Icc (D i).e (D i).t, 0 < odds d u (D i).z
  · -- some hazard grows on a stretch
    obtain ⟨j, v, hv, hj⟩ := h1
    obtain ⟨a, b, hab, ha, hb, η, hη, hge⟩ : ∃ a b : ℝ, a < b ∧ (D j).e ≤ a ∧ b ≤ (D j).t ∧ ∃ η, 0 < η ∧ ∀ u ∈ Icc a b, η ≤ odds d u (D j).z := by
      have lt := (hD j).2.2
      have op : IsOpen {u : ℝ | odds d v (D j).z / 2 < odds d u (D j).z} := isOpen_lt continuous_const (cont_w d _)
      obtain ⟨r, r0, hr⟩ := Metric.isOpen_iff.1 op v (by simp only [mem_ofPred_eq]; linarith)
      rcases lt_or_ge v (D j).t with h | h
      · refine ⟨v, min (v + r / 2) (D j).t, lt_min (by linarith) h, hv.1, min_le_right _ _, _, half_pos hj, fun u hu => (hr ?_ : _ < _).le⟩
        rw [Metric.mem_ball, dist_eq, abs_lt]; have := hu.2.trans (min_le_left _ _); constructor <;> linarith [hu.1]
      · refine ⟨max (v - r / 2) (D j).e, v, max_lt (by linarith) (by linarith), le_max_right _ _, hv.2, _, half_pos hj, fun u hu => (hr ?_ : _ < _).le⟩
        rw [Metric.mem_ball, dist_eq, abs_lt]; have := (le_max_left _ _).trans hu.1; constructor <;> linarith [hu.2]
    have nj := (hD j).1
    refine tendsto_atBot_mono' _ ?_ (line_less_exp (A := A) (C := 0) (show 0 < (D j).n * (b - a) by have := sub_pos.2 hab; positivity) hη)
    filter_upwards [eventually_ge_atTop 0] with t ht
    rw [form]
    have big : (b - a) * exp (η * t) ≤ ∫ u in (D j).e..(D j).t, exp (odds (t • d) u (D j).z) := by
      have e1 : (b - a) * exp (η * t) = ∫ _ in a..b, exp (η * t) := by rw [intervalIntegral.integral_const, smul_eq_mul]
      rw [e1]
      refine (intervalIntegral.integral_mono_on hab.le (continuous_const.intervalIntegrable _ _) ((ci (t • d) (D j).z).intervalIntegrable _ _) fun u hu => exp_le_exp.2 ?_).trans ?_
      · rw [odds_smul]; nlinarith [hge u hu]
      · refine intervalIntegral.integral_mono_interval ha hab.le hb (Eventually.of_forall fun u => (exp_pos _).le) ((ci (t • d) (D j).z).intervalIntegrable _ _)
    have := Finset.single_le_sum (f := fun i => (D i).n * ∫ u in (D i).e..(D i).t, exp (odds (t • d) u (D i).z)) (fun i _ => mul_nonneg (hD i).1.le (pos (t • d) i)) (Finset.mem_univ j)
    have := mul_le_mul_of_nonneg_left big nj.le
    linarith
  · push Not at h1
    have endle : ∀ i, odds d (D i).t (D i).z ≤ 0 := fun i => h1 i _ (right_mem_Icc.2 (hD i).2.2.le)
    -- if all failures stay, `d` is a way out
    have Aneg : A < 0 := by
      by_contra hc
      have each : ∀ i, (D i).n * (if (D i).failed then odds d (D i).t (D i).z else 0) ≤ 0 := fun i => mul_nonpos_of_nonneg_of_nonpos (hD i).1.le (by split; exacts [endle i, le_rfl])
      have zero : ∀ i, (D i).n * (if (D i).failed then odds d (D i).t (D i).z else 0) = 0 := fun i =>
        (Finset.sum_eq_zero_iff_of_nonpos fun i _ => each i).1 (le_antisymm (Finset.sum_nonpos fun i _ => each i) (not_lt.1 hc)) i (Finset.mem_univ i)
      by_cases hf : ∃ i, (D i).failed
      · obtain ⟨j, hj⟩ := hf
        have z : ∀ i, (D i).failed → odds d (D i).t (D i).z = 0 := fun i hi => by have := (mul_eq_zero.1 (zero i)).resolve_left (hD i).1.ne'; rwa [ite_eq_left hi] at this
        refine hno ⟨d, hd, ?_, fun i => ?_⟩
        · have g := odds_gap d (D j).e (D j).t (D j).z
          rw [z j hj] at g
          have := h1 j _ (left_mem_Icc.2 (hD j).2.2.le)
          exact nonneg_of_mul_nonneg_left (by linarith : 0 ≤ d 0 * ((D j).t - (D j).e)) (sub_pos.2 (hD j).2.2)
        · split
          · rename_i hi; exact z i hi
          · exact endle i
      · push Not at hf
        have o1 : ∀ u z, odds (Pi.single 1 (-1) : Fin (p + 2) → ℝ) u z = -1 := fun u z => by
          have h2 : (fun i : Fin p => (Pi.single 1 (-1) : Fin (p + 2) → ℝ) i.succ.succ) = 0 := by
            funext i; exact Pi.single_eq_of_ne (by simp [Fin.ext_iff]) _
          rw [odds, h2]; simp
        refine hno ⟨Pi.single 1 (-1), fun h => ?_, by simp, fun i => ?_⟩
        · have := congrFun h 1; simp at this
        · rw [ite_eq_right (hf i), o1]; norm_num
    refine tendsto_atBot_mono (fun t => ?_) (tendsto_id.const_mul_atTop_of_neg Aneg)
    rw [form]
    have : 0 ≤ ∑ i, (D i).n * ∫ u in (D i).e..(D i).t, exp (odds (t • d) u (D i).z) := Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (pos _ i)
    simp only [id]; linarith

/-- The places as good as a level are a closed and bounded set. -/
theorem entry_compact [Nonempty ι] (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) (hno : ¬ ∃ h, EntryWayOut D h) (K : ℝ) : IsCompact {θ | K ≤ entryLik D θ} :=
  compact_of_lines (entry_strictConcave hD hR).concaveOn entryLik_smooth.continuous (fun _ hd => entry_lines hD hno hd) K

/-- **Theorem 7** of regressions.rst: with (R) there is a highest point, the only one, exactly if there is no such direction. -/
theorem entry_best_iff [Nonempty ι] (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) :
    ((∃ θ, IsSummit (entryLik D) univ θ) ↔ ¬ ∃ h, EntryWayOut D h) ∧ ∀ θ θ', IsSummit (entryLik D) univ θ → IsSummit (entryLik D) univ θ' → θ = θ' := by
  refine ⟨⟨?_, fun hno => ?_⟩, fun θ θ' h h' => top_unique (entry_strictConcave hD hR) h h'⟩
  · rintro ⟨θ, -, hb⟩ ⟨h, hw⟩
    exact absurd (hb (θ + h) (mem_univ _)) (not_le.2 (entry_way_up hD hR hw θ))
  · exact top_of_compact entryLik_smooth.continuous.continuousOn (mem_univ 0) (by simpa using entry_compact hD hR hno _)

/-! ## `GompertzPH` -/

/-- The integral of the Gompertz's hazard `rate exp (shape u)` from 0 to `x`. -/
noncomputable def gomHaz (shape rate x : ℝ) : ℝ := if shape = 0 then rate * x else rate * (exp (shape * x) - 1) / shape

/-- The log-likelihood of `GompertzPH` with late entry: a unit with the covariates `z` has `exp (g'z)` times the hazard, and is there only as it lived to the age `e`. -/
noncomputable def gompertzPhLik (D : ι → EntryRow p) (shape rate : ℝ) (g : Fin p → ℝ) : ℝ :=
  ∑ i, (D i).n * ((if (D i).failed then log (exp (g ⬝ᵥ (D i).z) * (rate * exp (shape * (D i).t))) else 0) - exp (g ⬝ᵥ (D i).z) * (gomHaz shape rate (D i).t - gomHaz shape rate (D i).e))

/-- In `(s, a, c) = (shape, log rate, g)` it is the sum above. -/
theorem gompertzPH_lik_eq {shape rate : ℝ} (hr : 0 < rate) (g : Fin p → ℝ) : gompertzPhLik D shape rate g = entryLik D (parts shape (log rate) g) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 2
  · split
    · rw [log_mul (exp_ne_zero _) (by positivity), log_mul hr.ne' (exp_ne_zero _), log_exp, log_exp, odds_parts]; ring
    · rfl
  · have e : ∀ u, exp (odds (parts shape (log rate) g) u (D i).z) = exp (g ⬝ᵥ (D i).z) * rate * exp (shape * u) := fun u => by
      rw [odds_parts, exp_add, exp_add, exp_log hr]; ring
    simp only [e]
    rw [intervalIntegral.integral_const_mul]
    unfold gomHaz
    split
    · rename_i h0; simp [h0]; ring
    · rename_i h0
      rw [intervalIntegral.integral_comp_mul_left (fun x => exp x) h0, integral_exp, smul_eq_mul]
      field_simp; ring

/-- The parameters `(shape, rate, g)`, `rate > 0`, and `(s, a, c)`. -/
noncomputable def gompertzChange : Change {η : Fin (p + 2) → ℝ | 0 < η 1} univ where
  ψ η := parts (η 0) (log (η 1)) (coefs η)
  χ θ := parts (θ 0) (exp (θ 1)) (coefs θ)
  openV := isOpen_lt continuous_const (continuous_apply 1)
  openU := isOpen_univ
  into _ hη := ⟨mem_univ _, parts_ext rfl (exp_log hη) fun _ => rfl⟩
  back _ _ := ⟨exp_pos _, parts_ext rfl (log_exp _) fun _ => rfl⟩
  smooth := parts_contDiffOn (coord 0 _) ((coord 1 _).log fun η (hη : 0 < η 1) => hη.ne') fun _ => coord _ _
  smooth' := parts_contDiffOn (coord 0 _) (coord 1 _).exp fun _ => coord _ _

/-- The log-likelihood of `GompertzPH` as a function of the list `(shape, rate, g)`. -/
noncomputable def gompertzList (D : ι → EntryRow p) (η : Fin (p + 2) → ℝ) : ℝ := gompertzPhLik D (η 0) (η 1) (coefs η)

lemma gompertzList_eq : ∀ η ∈ {η : Fin (p + 2) → ℝ | 0 < η 1}, gompertzList D η = entryLik D (gompertzChange.ψ η) - 0 := fun η hη => by rw [sub_zero]; exact gompertzPH_lik_eq hη _

/-- **Theorem 7** for `GompertzPH` in its own parameters. -/
theorem gompertzPH_best_iff [Nonempty ι] (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) :
    ((∃ η, IsSummit (gompertzList D) {η | 0 < η 1} η) ↔ ¬ ∃ h, EntryWayOut D h) ∧ ∀ η η', IsSummit (gompertzList D) {η | 0 < η 1} η → IsSummit (gompertzList D) {η | 0 < η 1} η' → η = η' :=
  ⟨(exists_top_iff gompertzChange gompertzList_eq).trans (entry_best_iff hD hR).1, fun _ _ h h' => one_top gompertzChange (entry_strictConcave hD hR) gompertzList_eq h h'⟩

/-- **Theorem 7**, last sentence: a climb gets to it from any start. -/
theorem gompertzPH_climb [Nonempty ι] (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) {ηs : Fin (p + 2) → ℝ} (htop : IsSummit (gompertzList D) {η | 0 < η 1} ηs) {G : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ}
    (hG : ∀ η ∈ {η : Fin (p + 2) → ℝ | 0 < η 1}, HasFDerivAt (gompertzList D) (dotMap (G η)) η) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin (p + 2) → ℝ} (h0 : 0 < x 0 1) (hc : IsClimb (gompertzList D) G {η | 0 < η 1} lo hi x) : Tendsto x atTop (𝓝 ηs) :=
  concave_climb gompertzChange (entry_strictConcave hD hR) entryLik_smooth.contDiffOn gompertzList_eq hG hlo h0 (by simpa using entry_compact hD hR ((gompertzPH_best_iff hD hR).1.1 ⟨_, htop⟩) _) htop hc

/-! ## Without a shape: an Exponential and a Rayleigh with late entry -/

/-- `a + c'z`. -/
def flatOdds (κ : Fin (p + 1) → ℝ) (z : Fin p → ℝ) : ℝ := κ 0 + (fun j : Fin p => κ j.succ) ⬝ᵥ z

/-- The log-likelihood with the hazard `q'(u) exp (a + c'z)`, less the logs of `q'` at the failures. -/
noncomputable def clockLik (q : ℝ → ℝ) (D : ι → EntryRow p) (κ : Fin (p + 1) → ℝ) : ℝ :=
  ∑ i, (D i).n * ((if (D i).failed then flatOdds κ (D i).z else 0) - (q (D i).t - q (D i).e) * exp (flatOdds κ (D i).z))

/-- The direction: not 0, 0 at every failure and at most 0 at every unit still running. -/
def ClockWayOut (D : ι → EntryRow p) (h : Fin (p + 1) → ℝ) : Prop := h ≠ 0 ∧ ∀ i, if (D i).failed then flatOdds h (D i).z = 0 else flatOdds h (D i).z ≤ 0

variable {q : ℝ → ℝ}

lemma flat_add (κ h : Fin (p + 1) → ℝ) (z : Fin p → ℝ) : flatOdds (κ + h) z = flatOdds κ z + flatOdds h z := by
  simp only [flatOdds, dotProduct, Pi.add_apply, add_mul, Finset.sum_add_distrib]; ring

lemma flat_smul (t : ℝ) (κ : Fin (p + 1) → ℝ) (z : Fin p → ℝ) : flatOdds (t • κ) z = t * flatOdds κ z := by
  simp only [flatOdds, dotProduct, Pi.smul_apply, smul_eq_mul, mul_add, Finset.mul_sum, mul_assoc]

lemma clockLik_smooth : ContDiff ℝ 1 (clockLik q D) := by
  unfold clockLik flatOdds dotProduct
  refine ContDiff.sum fun i _ => contDiff_const.mul (ContDiff.sub ?_ (by fun_prop))
  split <;> fun_prop

omit [Fintype ι] in
lemma clock_zero [Nonempty ι] (hR : EntryRanked D) {h : Fin (p + 1) → ℝ} (hz : ∀ i, flatOdds h (D i).z = 0) : h = 0 := by
  have c0 := hR (fun j => h j.succ) (-h 0) fun i => by have := hz i; unfold flatOdds at this; linarith
  have h0 : h 0 = 0 := by
    obtain ⟨i⟩ := ‹Nonempty ι›
    have := hz i; rw [flatOdds, c0, zero_dotProduct, add_zero] at this; exact this
  funext j; exact Fin.cases h0 (fun j => congrFun c0 j) j

theorem clock_strictConcave [Nonempty ι] (hq : StrictMonoOn q (Ici 0)) (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) : StrictConcaveOn ℝ univ (clockLik q D) := by
  refine ⟨convex_univ, fun θ _ θ' _ hne a b ha hb hab => ?_⟩
  have o : ∀ z, flatOdds (a • θ + b • θ') z = a * flatOdds θ z + b * flatOdds θ' z := fun z => by rw [flat_add, flat_smul, flat_smul]
  obtain ⟨j, hj⟩ : ∃ i, flatOdds θ (D i).z ≠ flatOdds θ' (D i).z := by
    by_contra hc; push Not at hc
    refine hne (sub_eq_zero.1 (clock_zero hR fun i => ?_))
    rw [sub_eq_add_neg, flat_add, ← neg_one_smul ℝ θ', flat_smul, hc i]; ring
  have Q : ∀ i, 0 < q (D i).t - q (D i).e := fun i => sub_pos.2 (hq (hD i).2.1 ((hD i).2.1.trans (hD i).2.2.le) (hD i).2.2)
  have ex : ∀ x y : ℝ, exp (a * x + b * y) ≤ a * exp x + b * exp y := fun x y => by simpa using convexOn_exp.2 (mem_univ x) (mem_univ y) ha.le hb.le hab
  have exs : ∀ x y : ℝ, x ≠ y → exp (a * x + b * y) < a * exp x + b * exp y := fun x y h => by simpa using strictConvexOn_exp.2 (mem_univ x) (mem_univ y) h ha hb hab
  have lin : ∀ i, (if (D i).failed then flatOdds (a • θ + b • θ') (D i).z else 0) = a * (if (D i).failed then flatOdds θ (D i).z else 0) + b * (if (D i).failed then flatOdds θ' (D i).z else 0) := fun i => by
    split
    · exact o _
    · ring
  simp only [smul_eq_mul]
  have e : a * clockLik q D θ + b * clockLik q D θ' = ∑ i, (D i).n * (a * ((if (D i).failed then flatOdds θ (D i).z else 0) - (q (D i).t - q (D i).e) * exp (flatOdds θ (D i).z)) + b * ((if (D i).failed then flatOdds θ' (D i).z else 0) - (q (D i).t - q (D i).e) * exp (flatOdds θ' (D i).z))) := by
    rw [clockLik, clockLik, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [e]
  refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ?_ (hD j).1⟩
  · rw [lin, o]; have := mul_le_mul_of_nonneg_left (ex (flatOdds θ (D i).z) (flatOdds θ' (D i).z)) (Q i).le; linarith
  · rw [lin, o]; have := mul_lt_mul_of_pos_left (exs _ _ hj) (Q j); linarith

lemma clock_lines (hq : StrictMonoOn q (Ici 0)) (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, ClockWayOut D h) {d : Fin (p + 1) → ℝ} (hd : d ≠ 0) : Tendsto (fun t : ℝ => clockLik q D (t • d)) atTop atBot := by
  have Q : ∀ i, 0 < q (D i).t - q (D i).e := fun i => sub_pos.2 (hq (hD i).2.1 ((hD i).2.1.trans (hD i).2.2.le) (hD i).2.2)
  set A := ∑ i, (D i).n * (if (D i).failed then flatOdds d (D i).z else 0) with hA
  have form : ∀ t : ℝ, clockLik q D (t • d) = A * t - ∑ i, (D i).n * ((q (D i).t - q (D i).e) * exp (flatOdds (t • d) (D i).z)) := fun t => by
    rw [clockLik, hA, Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : (if (D i).failed then flatOdds (t • d) (D i).z else 0) = t * (if (D i).failed then flatOdds d (D i).z else 0) := by split; exacts [flat_smul _ _ _, by ring]
    rw [this]; ring
  have pos : ∀ (θ : Fin (p + 1) → ℝ) i, 0 ≤ (D i).n * ((q (D i).t - q (D i).e) * exp (flatOdds θ (D i).z)) := fun θ i => mul_nonneg (hD i).1.le (mul_nonneg (Q i).le (exp_pos _).le)
  by_cases h1 : ∃ i, 0 < flatOdds d (D i).z
  · obtain ⟨j, hj⟩ := h1
    refine tendsto_atBot_mono (fun t => ?_) (line_less_exp (A := A) (C := 0) (mul_pos (hD j).1 (Q j)) hj)
    rw [form]
    have := Finset.single_le_sum (f := fun i => (D i).n * ((q (D i).t - q (D i).e) * exp (flatOdds (t • d) (D i).z))) (fun i _ => pos (t • d) i) (Finset.mem_univ j)
    simp only [flat_smul] at *
    rw [mul_comm t (flatOdds d (D j).z)] at this; linarith
  · push Not at h1
    have Aneg : A < 0 := by
      by_contra hc
      have each : ∀ i, (D i).n * (if (D i).failed then flatOdds d (D i).z else 0) ≤ 0 := fun i => mul_nonpos_of_nonneg_of_nonpos (hD i).1.le (by split; exacts [h1 i, le_rfl])
      have zero : ∀ i, (D i).n * (if (D i).failed then flatOdds d (D i).z else 0) = 0 := fun i =>
        (Finset.sum_eq_zero_iff_of_nonpos fun i _ => each i).1 (le_antisymm (Finset.sum_nonpos fun i _ => each i) (not_lt.1 hc)) i (Finset.mem_univ i)
      refine hno ⟨d, hd, fun i => ?_⟩
      split
      · rename_i hi; have := (mul_eq_zero.1 (zero i)).resolve_left (hD i).1.ne'; rwa [ite_eq_left hi] at this
      · exact h1 i
    refine tendsto_atBot_mono (fun t => ?_) (tendsto_id.const_mul_atTop_of_neg Aneg)
    rw [form]
    have := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => pos (t • d) i
    simp only [id]; linarith

theorem clock_compact [Nonempty ι] (hq : StrictMonoOn q (Ici 0)) (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) (hno : ¬ ∃ h, ClockWayOut D h) (K : ℝ) : IsCompact {κ | K ≤ clockLik q D κ} :=
  compact_of_lines (clock_strictConcave hq hD hR).concaveOn clockLik_smooth.continuous (fun _ hd => clock_lines hq hD hno hd) K

/-- **The remark after Theorem 7**: the same without a shape, for the hazard `q'(u) exp (a + c'z)` with a rising `q`. -/
theorem clock_best_iff [Nonempty ι] (hq : StrictMonoOn q (Ici 0)) (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) :
    ((∃ κ, IsSummit (clockLik q D) univ κ) ↔ ¬ ∃ h, ClockWayOut D h) ∧ ∀ κ κ', IsSummit (clockLik q D) univ κ → IsSummit (clockLik q D) univ κ' → κ = κ' := by
  refine ⟨⟨?_, fun hno => ?_⟩, fun θ θ' h h' => top_unique (clock_strictConcave hq hD hR) h h'⟩
  · rintro ⟨θ, -, hb⟩ ⟨h, hne, hs⟩
    refine absurd (hb (θ + h) (mem_univ _)) (not_le.2 ?_)
    have Q : ∀ i, 0 < q (D i).t - q (D i).e := fun i => sub_pos.2 (hq (hD i).2.1 ((hD i).2.1.trans (hD i).2.2.le) (hD i).2.2)
    have le0 : ∀ i, flatOdds h (D i).z ≤ 0 := fun i => by have := hs i; split at this; exacts [this.le, this]
    obtain ⟨j, hj⟩ : ∃ i, flatOdds h (D i).z ≠ 0 := by by_contra hc; push Not at hc; exact hne (clock_zero hR hc)
    have lin : ∀ i, (if (D i).failed then flatOdds (θ + h) (D i).z else 0) = if (D i).failed then flatOdds θ (D i).z else 0 := fun i => by
      have := hs i
      split
      · rename_i hf; rw [ite_eq_left hf] at this; rw [flat_add, this, add_zero]
      · rfl
    refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left ?_ (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ?_ (hD j).1⟩
    · rw [lin, flat_add]
      have := mul_le_mul_of_nonneg_left (exp_le_exp.2 (show flatOdds θ (D i).z + flatOdds h (D i).z ≤ flatOdds θ (D i).z by linarith [le0 i])) (Q i).le
      linarith
    · rw [lin, flat_add]
      have := mul_lt_mul_of_pos_left (exp_lt_exp.2 (show flatOdds θ (D j).z + flatOdds h (D j).z < flatOdds θ (D j).z by linarith [lt_of_le_of_ne (le0 j) hj])) (Q j)
      linarith
  · exact top_of_compact clockLik_smooth.continuous.continuousOn (mem_univ 0) (by simpa using clock_compact hq hD hR hno _)

/-- And a climb gets to it from any start, in any parameters that are one-to-one with `(a, c)` and smooth both ways. -/
theorem clock_climb [Nonempty ι] (hq : StrictMonoOn q (Ici 0)) (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) {V : Set (Fin (p + 1) → ℝ)} (T : Change V univ) {M : (Fin (p + 1) → ℝ) → ℝ} {c : ℝ} (hM : ∀ η ∈ V, M η = clockLik q D (T.ψ η) - c)
    {ηs : Fin (p + 1) → ℝ} (htop : IsSummit M V ηs) {G : (Fin (p + 1) → ℝ) → Fin (p + 1) → ℝ} (hG : ∀ η ∈ V, HasFDerivAt M (dotMap (G η)) η) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin (p + 1) → ℝ} (h0 : x 0 ∈ V) (hc : IsClimb M G V lo hi x) : Tendsto x atTop (𝓝 ηs) :=
  concave_climb T (clock_strictConcave hq hD hR) clockLik_smooth.contDiffOn hM hG hlo h0 (by simpa using clock_compact hq hD hR ((clock_best_iff hq hD hR).1.1 ((exists_top_iff T hM).1 ⟨_, htop⟩)) _) htop hc

/-- The log-likelihood of `ExponentialPH` or `ExponentialAFT` with late entry, `lam` the rate. -/
noncomputable def exponentialEntryLik (D : ι → EntryRow p) (lam : ℝ) (g : Fin p → ℝ) : ℝ :=
  ∑ i, (D i).n * ((if (D i).failed then log (exp (g ⬝ᵥ (D i).z) * lam) else 0) - exp (g ⬝ᵥ (D i).z) * (lam * (D i).t - lam * (D i).e))

/-- The log-likelihood of `PH(Rayleigh)` with late entry: the hazard is `x / sigma²` and its integral `(x / sigma)² / 2`. -/
noncomputable def rayleighEntryLik (D : ι → EntryRow p) (sigma : ℝ) (g : Fin p → ℝ) : ℝ :=
  ∑ i, (D i).n * ((if (D i).failed then log (exp (g ⬝ᵥ (D i).z) * ((D i).t / sigma ^ 2)) else 0) - exp (g ⬝ᵥ (D i).z) * (((D i).t / sigma) ^ 2 / 2 - ((D i).e / sigma) ^ 2 / 2))

/-- The clocks `u` and `u²` rise. -/
lemma clocks_rise : StrictMonoOn (fun u : ℝ => u) (Ici 0) ∧ StrictMonoOn (fun u : ℝ => u ^ 2) (Ici 0) :=
  ⟨strictMono_id.strictMonoOn _, fun _ hx _ _ h => pow_lt_pow_left₀ h hx two_ne_zero⟩

/-- The Exponential is the clock `u`, with `a = log lam`. -/
theorem exponential_clock {lam : ℝ} (hl : 0 < lam) (g : Fin p → ℝ) : exponentialEntryLik D lam g = clockLik (fun u => u) D (vecCons (log lam) g) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  have e : flatOdds (vecCons (log lam) g) (D i).z = log lam + g ⬝ᵥ (D i).z := rfl
  rw [e, exp_add, exp_log hl, log_mul (exp_ne_zero _) hl.ne', log_exp, add_comm (g ⬝ᵥ (D i).z)]; ring

/-- The Rayleigh is the clock `u²`, with `a = -log (2 sigma²)`, less what does not hang on the parameters. -/
theorem rayleigh_clock (hD : ∀ i, (D i).Legal) {sigma : ℝ} (hs : 0 < sigma) (g : Fin p → ℝ) :
    rayleighEntryLik D sigma g = clockLik (fun u => u ^ 2) D (vecCons (-log (2 * sigma ^ 2)) g) - ∑ i, (D i).n * (if (D i).failed then -log (2 * (D i).t) else 0) := by
  rw [clockLik, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have e : flatOdds (vecCons (-log (2 * sigma ^ 2)) g) (D i).z = -log (2 * sigma ^ 2) + g ⬝ᵥ (D i).z := rfl
  have t0 : 0 < (D i).t := (hD i).2.1.trans_lt (hD i).2.2
  rw [e, exp_add, exp_neg, exp_log (by positivity)]
  have l : log (exp (g ⬝ᵥ (D i).z) * ((D i).t / sigma ^ 2)) = -log (2 * sigma ^ 2) + g ⬝ᵥ (D i).z + log (2 * (D i).t) := by
    rw [log_mul (exp_ne_zero _) (by positivity), log_exp, log_div t0.ne' (by positivity), log_mul two_ne_zero (by positivity), log_mul two_ne_zero t0.ne']; ring
  rw [l]
  split <;> field_simp <;> ring

/-- `(lam, g)`, `lam > 0`, and `(a, c)`; and `(sigma, g)`. -/
noncomputable def rateChange : Change {η : Fin (p + 1) → ℝ | 0 < η 0} univ where
  ψ η := vecCons (log (η 0)) (vecTail η)
  χ θ := vecCons (exp (θ 0)) (vecTail θ)
  openV := isOpen_lt continuous_const (continuous_apply 0)
  openU := isOpen_univ
  into η hη := ⟨mem_univ _, funext fun j => Fin.cases (exp_log hη) (fun _ => rfl) j⟩
  back θ _ := ⟨exp_pos _, funext fun j => Fin.cases (log_exp _) (fun _ => rfl) j⟩
  smooth := contDiffOn_pi.2 fun j => Fin.cases ((by fun_prop : ContDiffOn ℝ 1 (fun η : Fin (p + 1) → ℝ => η 0) _).log fun η (hη : 0 < η 0) => hη.ne') (fun j => (by fun_prop : ContDiffOn ℝ 1 (fun η : Fin (p + 1) → ℝ => η j.succ) _)) j
  smooth' := contDiffOn_pi.2 fun j => Fin.cases (by fun_prop : ContDiffOn ℝ 1 (fun η : Fin (p + 1) → ℝ => exp (η 0)) _) (fun j => (by fun_prop : ContDiffOn ℝ 1 (fun η : Fin (p + 1) → ℝ => η j.succ) _)) j

noncomputable def sigmaChange : Change {η : Fin (p + 1) → ℝ | 0 < η 0} univ where
  ψ η := vecCons (-log (2 * η 0 ^ 2)) (vecTail η)
  χ θ := vecCons (exp ((-θ 0 - log 2) / 2)) (vecTail θ)
  openV := isOpen_lt continuous_const (continuous_apply 0)
  openU := isOpen_univ
  into η hη := ⟨mem_univ _, funext fun j => Fin.cases (by
    have h : 0 < η 0 := hη
    show exp ((-(-log (2 * η 0 ^ 2)) - log 2) / 2) = η 0
    rw [log_mul two_ne_zero (by positivity), log_pow]
    rw [show (-(-(log 2 + ((2 : ℕ) : ℝ) * log (η 0))) - log 2) / 2 = log (η 0) by push_cast; ring, exp_log h]) (fun _ => rfl) j⟩
  back θ _ := ⟨exp_pos _, funext fun j => Fin.cases (by
    show -log (2 * exp ((-θ 0 - log 2) / 2) ^ 2) = θ 0
    rw [log_mul two_ne_zero (by positivity), log_pow, log_exp]; push_cast; ring) (fun _ => rfl) j⟩
  smooth := contDiffOn_pi.2 fun j => Fin.cases ((by fun_prop : ContDiffOn ℝ 1 (fun η : Fin (p + 1) → ℝ => 2 * η 0 ^ 2) _).log fun η hη => by have h : 0 < η 0 := hη; exact (mul_pos two_pos (pow_pos h 2)).ne').neg (fun j => (by fun_prop : ContDiffOn ℝ 1 (fun η : Fin (p + 1) → ℝ => η j.succ) _)) j
  smooth' := contDiffOn_pi.2 fun j => Fin.cases (by fun_prop : ContDiffOn ℝ 1 (fun η : Fin (p + 1) → ℝ => exp ((-η 0 - log 2) / 2)) _) (fun j => (by fun_prop : ContDiffOn ℝ 1 (fun η : Fin (p + 1) → ℝ => η j.succ) _)) j

/-- **`ExponentialPH` and `ExponentialAFT` with late entry**, in their own parameters. -/
theorem exponential_entry_best_iff [Nonempty ι] (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) :
    ((∃ η, IsSummit (fun η : Fin (p + 1) → ℝ => exponentialEntryLik D (η 0) (vecTail η)) {η | 0 < η 0} η) ↔ ¬ ∃ h, ClockWayOut D h) ∧
      ∀ η η', IsSummit (fun η : Fin (p + 1) → ℝ => exponentialEntryLik D (η 0) (vecTail η)) {η | 0 < η 0} η → IsSummit (fun η : Fin (p + 1) → ℝ => exponentialEntryLik D (η 0) (vecTail η)) {η | 0 < η 0} η' → η = η' := by
  have e : ∀ η ∈ {η : Fin (p + 1) → ℝ | 0 < η 0}, exponentialEntryLik D (η 0) (vecTail η) = clockLik (fun u => u) D (rateChange.ψ η) - 0 := fun η hη => by rw [sub_zero]; exact exponential_clock hη _
  exact ⟨(exists_top_iff rateChange e).trans (clock_best_iff clocks_rise.1 hD hR).1, fun _ _ h h' => one_top rateChange (clock_strictConcave clocks_rise.1 hD hR) e h h'⟩

/-- **`PH(Rayleigh)` with late entry**, in its own parameters. -/
theorem rayleigh_entry_best_iff [Nonempty ι] (hD : ∀ i, (D i).Legal) (hR : EntryRanked D) :
    ((∃ η, IsSummit (fun η : Fin (p + 1) → ℝ => rayleighEntryLik D (η 0) (vecTail η)) {η | 0 < η 0} η) ↔ ¬ ∃ h, ClockWayOut D h) ∧
      ∀ η η', IsSummit (fun η : Fin (p + 1) → ℝ => rayleighEntryLik D (η 0) (vecTail η)) {η | 0 < η 0} η → IsSummit (fun η : Fin (p + 1) → ℝ => rayleighEntryLik D (η 0) (vecTail η)) {η | 0 < η 0} η' → η = η' := by
  have e : ∀ η ∈ {η : Fin (p + 1) → ℝ | 0 < η 0}, rayleighEntryLik D (η 0) (vecTail η) = clockLik (fun u => u ^ 2) D (sigmaChange.ψ η) - ∑ i, (D i).n * (if (D i).failed then -log (2 * (D i).t) else 0) := fun η hη => rayleigh_clock hD hη _
  exact ⟨(exists_top_iff sigmaChange e).trans (clock_best_iff clocks_rise.2 hD hR).1, fun _ _ h h' => one_top sigmaChange (clock_strictConcave clocks_rise.2 hD hR) e h h'⟩

end Surpyval.RegressionsGompertz

#print axioms Surpyval.RegressionsGompertz.entry_strictConcave
#print axioms Surpyval.RegressionsGompertz.entry_best_iff
#print axioms Surpyval.RegressionsGompertz.gompertzPH_lik_eq
#print axioms Surpyval.RegressionsGompertz.gompertzPH_best_iff
#print axioms Surpyval.RegressionsGompertz.gompertzPH_climb
#print axioms Surpyval.RegressionsGompertz.clock_best_iff
#print axioms Surpyval.RegressionsGompertz.clock_climb
#print axioms Surpyval.RegressionsGompertz.exponential_entry_best_iff
#print axioms Surpyval.RegressionsGompertz.rayleigh_entry_best_iff
