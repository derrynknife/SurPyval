import SurpyvalProofs.MeasureSquares
import SurpyvalProofs.KaplanMeier

/-!
# Least squares, from the points as they are plotted, and from the data

`MeasureSquares.lean` is about points at different ages above 0. This file brings the points that the package plots to that form, for Theorem 16 of
`docs/proofs/other_measures.rst`, for the two-parameter Weibull.

* Points at one age share one chance of a Weibull, and at the age 0 it is 0. `squares_combined`: the sum of squares over the points as they are is that over the points taken together (at
  their mean, with their number for the weight) and a number that is the same for every Weibull. `combined_points`: those are points of `MeasureSquares.lean`. So the two have the same best
  answers, `least_combined`.
* Failures at known ages and units still running, each watched from the start or from an entry of its own: the points are the different ages in the data, each with `1 - R`, where `R` is
  Fleming and Harrington's curve. `watched_least_iff` says of all such data when there is a best answer, and `watched_least_of_first` gives the plain case: the first age in the data is that
  of a failure, and there is a failure at another age.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureSquares

/-! ## Points as they are -/

section Raw

variable {κ : Type*} [Fintype κ]

/-- Points as the package has them: ages of 0 or more, some perhaps the same, with chances from 0 to below 1 that do not fall from one age to a later one. -/
structure RawPoints (t q : κ → ℝ) : Prop where
  age : ∀ i, 0 ≤ t i
  nonneg : ∀ i, 0 ≤ q i
  below : ∀ i, q i < 1
  rises : ∀ i j, t i < t j → q i ≤ q j

/-- The sum of squares of a Weibull over them. -/
noncomputable def rawSquares (t q : κ → ℝ) (alpha beta : ℝ) : ℝ := ∑ i, ((1 - surv alpha beta (t i)) - q i) ^ 2

/-- The different ages above 0. -/
noncomputable def agesOf (t : κ → ℝ) : Finset ℝ := (Finset.univ.image t).filter (0 < ·)

/-- How many points are at the age `a`. -/
noncomputable def countAt (t : κ → ℝ) (a : ℝ) : ℝ := ((Finset.univ.filter fun i => t i = a).card : ℝ)

/-- Their mean. -/
noncomputable def meanAt (t q : κ → ℝ) (a : ℝ) : ℝ := (∑ i with t i = a, q i) / countAt t a

variable {t q : κ → ℝ}

lemma mem_agesOf {a : ℝ} : a ∈ agesOf t ↔ (∃ i, t i = a) ∧ 0 < a := by simp [agesOf]

lemma countAt_pos (i : κ) : 0 < countAt t (t i) := Nat.cast_pos.mpr (Finset.card_pos.mpr ⟨i, by simp⟩)

lemma meanAt_between {a lo hi : ℝ} (ha : ∃ i, t i = a) (h : ∀ i, t i = a → lo ≤ q i ∧ q i ≤ hi) : lo ≤ meanAt t q a ∧ meanAt t q a ≤ hi := by
  obtain ⟨i, rfl⟩ := ha
  have hc := countAt_pos (t := t) i
  have k1 := Finset.card_nsmul_le_sum (Finset.univ.filter fun j => t j = t i) q lo fun j hj => (h j (Finset.mem_filter.mp hj).2).1
  have k2 := Finset.sum_le_card_nsmul (Finset.univ.filter fun j => t j = t i) q hi fun j hj => (h j (Finset.mem_filter.mp hj).2).2
  rw [nsmul_eq_mul] at k1 k2
  exact ⟨by rw [meanAt, le_div_iff₀ hc, mul_comm]; exact k1, by rw [meanAt, div_le_iff₀ hc, mul_comm hi]; exact k2⟩

/-- The points taken together are points of the page. -/
theorem combined_points (h : RawPoints t q) : Points (fun a : agesOf t => (a : ℝ)) (fun a => countAt t a) fun a => meanAt t q a := by
  have ex : ∀ a : agesOf t, ∃ i, t i = a := fun a => (mem_agesOf.mp a.2).1
  refine ⟨fun a b hab => hab, fun a => ?_, fun a b hab => ?_, fun a => (meanAt_between (hi := 1) (ex a) fun i _ => ⟨h.nonneg i, (h.below i).le⟩).1, fun a => ?_⟩
  · obtain ⟨i, hi⟩ := ex a
    show 0 < countAt t a
    rw [← hi]; exact countAt_pos i
  · rcases hab.eq_or_lt with rfl | hab
    · exact le_rfl
    -- each chance at the first age is at most each at the second
    obtain ⟨j, hj⟩ := ex b
    refine (meanAt_between (lo := 0) (ex a) fun i hi => ⟨h.nonneg i, ?_⟩).2
    exact (meanAt_between (hi := 1) (ex b) fun j hj => ⟨h.rises i j (by rw [hi, hj]; exact hab), (h.below j).le⟩).1
  · obtain ⟨i, hi⟩ := ex a
    have ne : (Finset.univ.filter fun j => t j = (a : ℝ)).Nonempty := ⟨i, by simp [hi]⟩
    obtain ⟨m, -, hm⟩ := Finset.exists_max_image _ q ne
    exact (meanAt_between (lo := 0) (ex a) fun j hj => ⟨h.nonneg j, hm j (by simp [hj])⟩).2.trans_lt (h.below m)

/-- What no Weibull changes: the squares at the age 0, and the spread at each age. -/
noncomputable def restOf (t q : κ → ℝ) : ℝ := ∑ i with t i = 0, q i ^ 2 + ∑ a ∈ agesOf t, ∑ i with t i = a, (q i - meanAt t q a) ^ 2

/-- The two sums of squares differ by a number that is the same for every Weibull. -/
theorem squares_combined (h : RawPoints t q) {a b : ℝ} (hb : 0 < b) :
    rawSquares t q a b = squares (fun c : agesOf t => (c : ℝ)) (fun c => countAt t c) (fun c => meanAt t q c) a b + restOf t q := by
  have e0 : ∑ i with t i = 0, ((1 - surv a b (t i)) - q i) ^ 2 = ∑ i with t i = 0, q i ^ 2 := Finset.sum_congr rfl fun i hi => by
    rw [(Finset.mem_filter.mp hi).2, surv_zero hb]; ring
  have e1 : ∑ i with ¬t i = 0, ((1 - surv a b (t i)) - q i) ^ 2 = ∑ c ∈ agesOf t, ∑ i with t i = c, ((1 - surv a b (t i)) - q i) ^ 2 := by
    rw [← Finset.sum_fiberwise_of_maps_to (s := Finset.univ.filter fun i => ¬t i = 0) (t := agesOf t) (g := t)
      fun i hi => mem_agesOf.mpr ⟨⟨i, rfl⟩, lt_of_le_of_ne (h.age i) (Ne.symm (Finset.mem_filter.mp hi).2)⟩]
    refine Finset.sum_congr rfl fun c hc => ?_
    rw [Finset.filter_filter]
    refine Finset.sum_congr (Finset.filter_congr fun i _ => ⟨fun k => k.2, fun k => ⟨by rw [k]; exact (mem_agesOf.mp hc).2.ne', k⟩⟩) fun _ _ => rfl
  have e2 : ∀ c ∈ agesOf t, ∑ i with t i = c, ((1 - surv a b (t i)) - q i) ^ 2 =
      countAt t c * ((1 - surv a b c) - meanAt t q c) ^ 2 + ∑ i with t i = c, (q i - meanAt t q c) ^ 2 := by
    intro c hc
    obtain ⟨⟨i0, hi0⟩, -⟩ := mem_agesOf.mp hc
    have hn : 0 < countAt t c := hi0 ▸ countAt_pos i0
    set m := meanAt t q c with hm
    set F := 1 - surv a b c with hF
    have em : ∑ i with t i = c, (q i - m) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, ← countAt, hm, meanAt]; field_simp; ring
    have : ∀ i ∈ Finset.univ.filter fun i => t i = c, ((1 - surv a b (t i)) - q i) ^ 2 = (F - m) ^ 2 - 2 * (F - m) * (q i - m) + (q i - m) ^ 2 := fun i hi => by
      rw [(Finset.mem_filter.mp hi).2]; ring
    rw [Finset.sum_congr rfl this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, em, Finset.sum_const, nsmul_eq_mul, ← countAt]; ring
  rw [rawSquares, ← Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => t i = 0), e0, e1, Finset.sum_congr rfl e2, Finset.sum_add_distrib, restOf, squares,
    Finset.sum_coe_sort (agesOf t) fun c => countAt t c * ((1 - surv a b c) - meanAt t q c) ^ 2]
  ring

/-- `(alpha, beta)` has the least sum of squares over the points as they are. -/
def IsLeastRaw (t q : κ → ℝ) (alpha beta : ℝ) : Prop := 0 < alpha ∧ 0 < beta ∧ ∀ a b, 0 < a → 0 < b → rawSquares t q alpha beta ≤ rawSquares t q a b

/-- The best answers are the same. So `weibull_least_iff` and what follows it hold for the points as they are, with the different ages above 0 for the ages, the mean at each for the
chance and the number there for the weight. -/
theorem least_combined (h : RawPoints t q) (a b : ℝ) :
    IsLeastRaw t q a b ↔ IsLeast (fun c : agesOf t => (c : ℝ)) (fun c => countAt t c) (fun c => meanAt t q c) a b := by
  refine and_congr_right fun ha => and_congr_right fun hb => forall_congr' fun a' => forall_congr' fun b' => forall_congr' fun _ => forall_congr' fun hb' => ?_
  rw [squares_combined h hb, squares_combined h hb', add_le_add_iff_right]

end Raw

/-! ## Failures and units still running, from their data -/

section Watched

open NP

variable {κ : Type*} [Fintype κ]

/-- The chance plotted at the age `t`: 1 less Fleming and Harrington's curve. (`d` has the numbers of failures, as `flemingHarrington` has them.) -/
noncomputable def plotted (D : κ → Watched) (d : ℝ → ℕ) (t : ℝ) : ℝ := 1 - flemingHarrington D d t

/-- The different ages in the data. -/
noncomputable def seenAges (D : κ → Watched) : Finset ℝ := Finset.univ.image fun i => (D i).age

/-- The sum of squares over them. -/
noncomputable def watchedSquares (D : κ → Watched) (d : ℝ → ℕ) (alpha beta : ℝ) : ℝ := ∑ t ∈ seenAges D, ((1 - surv alpha beta t) - plotted D d t) ^ 2

variable {D : κ → Watched} {d : ℝ → ℕ}

/-- The step of the hazard at an age of failure is above 0. -/
lemma jump_pos (hD : ∀ i, (D i).Legal) (hd : ∀ t ∈ failTimes D, deaths D t = d t) {s : ℝ} (hs : s ∈ failTimes D) :
    0 < ∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l) := by
  have k1 := deaths_pos hD hs
  have k2 := deaths_le_atRisk hD s
  rw [hd s hs] at k1 k2
  refine Finset.sum_pos (fun l hl => one_div_pos.mpr (sub_pos.mpr (lt_of_lt_of_le ?_ k2))) (Finset.nonempty_range_iff.mpr (Nat.cast_pos.mp k1).ne')
  exact_mod_cast Finset.mem_range.mp hl

lemma plotted_mono (hD : ∀ i, (D i).Legal) (hd : ∀ t ∈ failTimes D, deaths D t = d t) : Monotone (plotted D d) := fun t t' htt => by
  refine sub_le_sub_left (exp_le_exp.mpr (neg_le_neg (Finset.sum_le_sum_of_subset_of_nonneg (fun s hs => ?_) fun s hs _ => ?_))) 1
  · exact Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hs).1, (Finset.mem_filter.mp hs).2.trans htt⟩
  · exact (jump_pos hD hd (Finset.mem_filter.mp hs).1).le

/-- The plotted chance rises where there is a failure. -/
lemma plotted_lt (hD : ∀ i, (D i).Legal) (hd : ∀ t ∈ failTimes D, deaths D t = d t) {t s t' : ℝ} (hs : s ∈ failTimes D) (h1 : t < s) (h2 : s ≤ t') :
    plotted D d t < plotted D d t' := by
  refine sub_lt_sub_left (exp_lt_exp.mpr (neg_lt_neg (Finset.sum_lt_sum_of_subset (i := s) (fun u hu => ?_) ?_ ?_ (jump_pos hD hd hs) fun u hu _ => ?_))) 1
  · exact Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hu).1, (Finset.mem_filter.mp hu).2.trans (h1.le.trans h2)⟩
  · exact Finset.mem_filter.mpr ⟨hs, h2⟩
  · exact fun k => absurd (Finset.mem_filter.mp k).2 (not_le.mpr h1)
  · exact (jump_pos hD hd (Finset.mem_filter.mp hu).1).le

/-- With no failure after `t` and up to `t'` it stays. -/
lemma plotted_same {t t' : ℝ} (htt : t ≤ t') (h : ∀ s ∈ failTimes D, t < s → t' < s) : plotted D d t = plotted D d t' := by
  have : (failTimes D).filter (· ≤ t) = (failTimes D).filter (· ≤ t') := Finset.filter_congr fun s hs =>
    ⟨fun k => k.trans htt, fun k => by by_contra hn; exact absurd k (not_le.mpr (h s hs (not_le.mp hn)))⟩
  rw [plotted, plotted, flemingHarrington, flemingHarrington, this]

/-- Before the first failure it is 0. -/
lemma plotted_zero {t : ℝ} (h : ∀ s ∈ failTimes D, t < s) : plotted D d t = 0 := by
  rw [plotted, flemingHarrington, Finset.filter_false_of_mem fun s hs => not_le.mpr (h s hs)]; simp

/-- From the first failure on it is above 0. -/
lemma plotted_pos (hD : ∀ i, (D i).Legal) (hd : ∀ t ∈ failTimes D, deaths D t = d t) {s t : ℝ} (hs : s ∈ failTimes D) (h : s ≤ t) : 0 < plotted D d t := by
  rw [plotted, flemingHarrington, sub_pos, exp_lt_one_iff, neg_lt_zero]
  exact Finset.sum_pos (fun u hu => jump_pos hD hd (Finset.mem_filter.mp hu).1) ⟨s, Finset.mem_filter.mpr ⟨hs, h⟩⟩

/-- Data that a Weibull can be fitted to: legal rows, no age below 0, and no failure at 0. -/
structure ForWeibull (D : κ → Watched) (d : ℝ → ℕ) : Prop where
  legal : ∀ i, (D i).Legal
  counts : ∀ t ∈ failTimes D, deaths D t = d t
  age : ∀ i, 0 ≤ (D i).age
  failure : ∀ t ∈ failTimes D, 0 < t

/-- The different ages above 0. -/
noncomputable def laterAges (D : κ → Watched) : Finset ℝ := (seenAges D).filter (0 < ·)

lemma failTimes_sub (h : ForWeibull D d) {s : ℝ} (hs : s ∈ failTimes D) : s ∈ laterAges D := by
  obtain ⟨i, -, rfl⟩ := Finset.mem_image.mp hs
  exact Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem _ (Finset.mem_univ i), h.failure _ hs⟩

/-- The points are points of the page, but for the age 0. -/
theorem watched_points (h : ForWeibull D d) : Points (fun a : laterAges D => (a : ℝ)) (fun _ => 1) fun a => plotted D d a := by
  refine ⟨fun a b hab => hab, fun _ => one_pos, fun a b hab => plotted_mono h.legal h.counts hab, fun a => ?_, fun a => sub_lt_self _ (exp_pos _)⟩
  refine sub_nonneg.mpr (exp_le_one_iff.mpr (neg_nonpos.mpr (Finset.sum_nonneg fun s hs => (jump_pos h.legal h.counts (Finset.mem_filter.mp hs).1).le)))

/-- And at the age 0 every Weibull goes through the point. -/
theorem watched_squares (h : ForWeibull D d) {a b : ℝ} (hb : 0 < b) :
    watchedSquares D d a b = squares (fun a : laterAges D => (a : ℝ)) (fun _ => 1) (fun a => plotted D d a) a b := by
  have e : ∀ t ∈ (seenAges D).filter fun t => ¬0 < t, ((1 - surv a b t) - plotted D d t) ^ 2 = 0 := by
    intro t ht
    obtain ⟨h1, h2⟩ := Finset.mem_filter.mp ht
    obtain ⟨i, -, hi⟩ := Finset.mem_image.mp h1
    have t0 : t = 0 := le_antisymm (not_lt.mp h2) (hi ▸ h.age i)
    rw [t0, surv_zero hb, plotted_zero fun s hs => h.failure s hs]; ring
  rw [watchedSquares, ← Finset.sum_filter_add_sum_filter_not (seenAges D) (0 < ·), Finset.sum_eq_zero e, add_zero, squares]
  simp only [one_mul]
  exact (Finset.sum_coe_sort (laterAges D) fun t => ((1 - surv a b t) - plotted D d t) ^ 2).symm

/-- `(alpha, beta)` has the least sum of squares over the plotted points of the data. -/
def IsLeastWatched (D : κ → Watched) (d : ℝ → ℕ) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ a b, 0 < a → 0 < b → watchedSquares D d alpha beta ≤ watchedSquares D d a b

lemma least_watched (h : ForWeibull D d) : (∃ a b, IsLeastWatched D d a b) ↔ ∃ a b, IsLeast (fun a : laterAges D => (a : ℝ)) (fun _ => 1) (fun a => plotted D d a) a b := by
  refine exists_congr fun a => exists_congr fun b => and_congr_right fun ha => and_congr_right fun hb => forall_congr' fun a' => forall_congr' fun b' => forall_congr' fun _ =>
    forall_congr' fun hb' => ?_
  rw [watched_squares h hb, watched_squares h hb']

/-- The sum of squares of the step at an age `s` above 0, over either set of ages. -/
lemma step_squares {s : ℝ} (hs : 0 < s) (g : ℝ → ℝ) : ∑ a ∈ (Finset.univ : Finset (laterAges D)).filter (fun a : laterAges D => s < (a : ℝ)), g a = ∑ t ∈ seenAges D with s < t, g t := by
  have e : (seenAges D).filter (s < ·) = (laterAges D).filter (s < ·) := by
    ext t
    simp only [laterAges, Finset.mem_filter]
    exact ⟨fun k => ⟨⟨k.1, hs.trans k.2⟩, k.2⟩, fun k => ⟨k.1.1, k.2⟩⟩
  rw [e, Finset.sum_filter, Finset.sum_filter]
  exact Finset.sum_coe_sort (laterAges D) fun t => if s < t then g t else 0

/-- **Theorem 16, of the data.** Failures at known ages and units still running, each watched from the start or from an entry of its own, with two different ages above 0. There is a best
Weibull by least squares exactly if some unit failed at an age that is not the first one above 0, and, where units still running have ages before the first failure, at `s`, some Weibull has a
sum of squares of at most that of the law with every failure at `s`. -/
theorem watched_least_iff (h : ForWeibull D d) (h2 : ∃ i j, 0 < (D i).age ∧ (D i).age < (D j).age) :
    (∃ a b, IsLeastWatched D d a b) ↔ (∃ s ∈ failTimes D, ∃ i, 0 < (D i).age ∧ (D i).age < s) ∧
      ∀ s ∈ failTimes D, (∀ s' ∈ failTimes D, s ≤ s') → (∃ i, 0 < (D i).age ∧ (D i).age < s) →
        ∃ a b, 0 < a ∧ 0 < b ∧ watchedSquares D d a b ≤ ∑ t ∈ seenAges D with s < t, (1 - plotted D d t) ^ 2 := by
  have mem : ∀ i, 0 < (D i).age → (D i).age ∈ laterAges D := fun i hi => Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem _ (Finset.mem_univ i), hi⟩
  have back : ∀ t : laterAges D, ∃ i, (D i).age = t ∧ 0 < (D i).age := fun t => by
    obtain ⟨h1, h2⟩ := Finset.mem_filter.mp t.2
    obtain ⟨i, -, hi⟩ := Finset.mem_image.mp h1
    exact ⟨i, hi, hi ▸ h2⟩
  obtain ⟨i, j, hi, hij⟩ := h2
  have : Nontrivial (laterAges D) := ⟨⟨_, mem i hi⟩, ⟨_, mem j (hi.trans hij)⟩, fun k => hij.ne (Subtype.ext_iff.mp k)⟩
  rw [least_watched h, weibull_least_iff (fun a => (Finset.mem_filter.mp a.2).2) (watched_points h)]
  refine and_congr ⟨?_, ?_⟩ ⟨fun hs s hs1 hs2 hs3 => ?_, fun hs t ht1 ht2 ht3 => ?_⟩
  · -- chances that differ have a failure between them
    rintro ⟨t, t', hne⟩
    have key : ∀ t t' : laterAges D, t ≤ t' → plotted D d t ≠ plotted D d t' → ∃ s ∈ failTimes D, ∃ i, 0 < (D i).age ∧ (D i).age < s := by
      intro t t' htt hne
      by_contra hn
      push Not at hn
      obtain ⟨i, hi, i0⟩ := back t
      exact hne (plotted_same htt fun s hs k => absurd (hn s hs i i0) (not_le.mpr (hi ▸ k)))
    rcases le_total t t' with k | k
    · exact key t t' k hne
    · exact key t' t k hne.symm
  · rintro ⟨s, hs, i, hi, his⟩
    exact ⟨⟨_, mem i hi⟩, ⟨s, failTimes_sub h hs⟩, (plotted_lt h.legal h.counts hs his le_rfl).ne⟩
  · obtain ⟨i, hi, his⟩ := hs3
    obtain ⟨a, b, ha, hb, hle⟩ := hs ⟨s, failTimes_sub h hs1⟩ (plotted_pos h.legal h.counts hs1 le_rfl)
      (fun t ht => plotted_zero fun s' hs' => lt_of_lt_of_le ht (hs2 s' hs')) ⟨⟨_, mem i hi⟩, his⟩
    refine ⟨a, b, ha, hb, (watched_squares h hb).trans_le (hle.trans (le_of_eq ?_))⟩
    simp only [one_mul]
    exact step_squares (h.failure s hs1) fun t => (1 - plotted D d t) ^ 2
  · -- the first age with a chance above 0 is that of the first failure
    have ex : ∃ s ∈ failTimes D, s ≤ t := by
      by_contra hn
      push Not at hn
      exact ht1.ne' (plotted_zero hn)
    obtain ⟨s, hs1, hst⟩ := ex
    have es : s = t := by
      refine le_antisymm hst (not_lt.mp fun k => ?_)
      exact (plotted_pos h.legal h.counts hs1 le_rfl).ne' (ht2 ⟨s, failTimes_sub h hs1⟩ k)
    obtain ⟨t', ht'⟩ := ht3
    obtain ⟨i, hi, i0⟩ := back t'
    have first : ∀ s' ∈ failTimes D, s ≤ s' := fun s' hs' => by
      by_contra k
      exact (plotted_pos h.legal h.counts hs' le_rfl).ne' (ht2 ⟨s', failTimes_sub h hs'⟩ (show s' < (t : ℝ) from lt_of_lt_of_le (not_le.mp k) hst))
    obtain ⟨a, b, ha, hb, hle⟩ := hs s hs1 first ⟨i, i0, by rw [hi, es]; exact ht'⟩
    refine ⟨a, b, ha, hb, (watched_squares h hb).symm.trans_le (hle.trans (le_of_eq ?_))⟩
    simp only [one_mul]
    rw [← step_squares (h.failure s hs1) fun t => (1 - plotted D d t) ^ 2, es]
    rfl

/-- **The plain case.** The first age above 0 in the data is that of a failure, and there is a failure at another age: some Weibull is a best answer by least squares. -/
theorem watched_least_of_first (h : ForWeibull D d) {s s' : ℝ} (hs : s ∈ failTimes D) (hs' : s' ∈ failTimes D) (hne : s ≠ s') (first : ∀ i, 0 < (D i).age → s ≤ (D i).age) :
    ∃ a b, IsLeastWatched D d a b := by
  obtain ⟨i, hi, ei⟩ := Finset.mem_image.mp hs
  obtain ⟨j, hj, ej⟩ := Finset.mem_image.mp hs'
  have lt : s < s' := lt_of_le_of_ne (ej ▸ first j (ej ▸ h.failure s' hs')) hne
  have i0 : 0 < (D i).age := ei ▸ h.failure s hs
  refine (watched_least_iff h ⟨i, j, i0, by rw [ei, ej]; exact lt⟩).mpr ⟨⟨s', hs', i, i0, by rw [ei]; exact lt⟩, fun u _ hu2 ⟨k, k0, hk⟩ => ?_⟩
  exact absurd (hk.trans_le (hu2 s hs)) (not_lt.mpr (first k k0))

/-- **None.** With no failure, or failures at one age alone that is the first or the last of the ages above 0, of two or more, no Weibull is a best answer. -/
theorem watched_none (h : ForWeibull D d) (h2 : ∃ i j, 0 < (D i).age ∧ (D i).age < (D j).age) {s : ℝ} (one : ∀ s' ∈ failTimes D, s' = s)
    (side : (∀ i, 0 < (D i).age → s ≤ (D i).age) ∨ ∀ i, (D i).age ≤ s) : ¬∃ a b, IsLeastWatched D d a b := by
  rw [watched_least_iff h h2]
  rintro ⟨⟨s', hs', i, i0, hi⟩, hs⟩
  have e := one s' hs'
  subst e
  rcases side with side | side
  · exact absurd hi (not_lt.mpr (side i i0))
  · obtain ⟨a, b, ha, hb, hle⟩ := hs s' hs' (fun u hu => (one u hu).ge) ⟨i, i0, hi⟩
    have none : (seenAges D).filter (s' < ·) = ∅ := Finset.filter_false_of_mem fun t ht => by
      obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp ht
      exact not_lt.mpr (side j)
    rw [none, Finset.sum_empty] at hle
    have mi : (D i).age ∈ seenAges D := Finset.mem_image_of_mem _ (Finset.mem_univ i)
    have k0 := Finset.single_le_sum (f := fun t => ((1 - surv a b t) - plotted D d t) ^ 2) (fun _ _ => sq_nonneg _) mi
    have k1 : ((1 - surv a b (D i).age) - plotted D d (D i).age) ^ 2 ≤ 0 := k0.trans hle
    rw [plotted_zero fun u hu => by rw [one u hu]; exact hi, sub_zero] at k1
    have k2 := surv_lt (alpha := a) (beta := b) ha hb le_rfl i0
    rw [surv_zero hb] at k2
    have := pow_pos (sub_pos.mpr k2) 2
    linarith

end Watched

end Surpyval.MeasureSquares

#print axioms Surpyval.MeasureSquares.combined_points
#print axioms Surpyval.MeasureSquares.squares_combined
#print axioms Surpyval.MeasureSquares.least_combined
#print axioms Surpyval.MeasureSquares.watched_points
#print axioms Surpyval.MeasureSquares.watched_least_iff
#print axioms Surpyval.MeasureSquares.watched_least_of_first
#print axioms Surpyval.MeasureSquares.watched_none
