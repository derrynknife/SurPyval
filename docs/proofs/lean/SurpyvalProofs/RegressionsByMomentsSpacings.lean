import SurpyvalProofs.Existence
import SurpyvalProofs.RegressionsByMomentsShape

/-!
# The baseline of a Weibull regression by spacings

Theorem 5 of `docs/proofs/regressions_by_moments.rst`. The ages are brought to the covariates 0 with the
coefficients by moments, and the baseline is the Weibull with the highest product of their spacings.

The page takes from others that this product is the likelihood of made-up rows (Theorem 6 of
`other_measures.rst`) and that the best one is there (Theorem 7 of that page): both are proven here for the
Weibull and failures alone, the second by `best_iff_no_windows`. That Newton's steps reach it is Theorem 5 of
`direct_moments_and_spacings.rst`, and a hypothesis here.
-/

open Real Set Filter Topology Surpyval
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsShape

namespace Surpyval.RegressionsByMomentsSpacings

variable {ι : Type*} [Fintype ι]

/-! ## The product of the spacings -/

/-- The different ages. -/
noncomputable def ages (y : ι → ℝ) : Finset ℝ := Finset.univ.image y

/-- How many units have the age `t`. -/
noncomputable def countAt (n y : ι → ℝ) (t : ℝ) : ℝ := ∑ i with y i = t, n i

/-- The pairs of neighbours: two different ages with none between them. -/
noncomputable def neighbours (y : ι → ℝ) : Finset (ℝ × ℝ) :=
  (ages y ×ˢ ages y).filter fun q => q.1 < q.2 ∧ ∀ c ∈ ages y, ¬(q.1 < c ∧ c < q.2)

lemma ages_nonempty [Nonempty ι] (y : ι → ℝ) : (ages y).Nonempty := Finset.univ_nonempty.image y

/-- The share failed by the age `x`. -/
noncomputable def failed (alpha beta x : ℝ) : ℝ := 1 - surv alpha beta x

/-- The log of the product of the spacings (`MPS`): the first spacing, those between two neighbours, the
last one, and the density once for each further unit at an age that several have. -/
noncomputable def logSpacings [Nonempty ι] (n y : ι → ℝ) (alpha beta : ℝ) : ℝ :=
  log (failed alpha beta ((ages y).min' (ages_nonempty y))) +
    ∑ q ∈ neighbours y, log (failed alpha beta q.2 - failed alpha beta q.1) +
    log (1 - failed alpha beta ((ages y).max' (ages_nonempty y))) +
    ∑ t ∈ ages y, (countAt n y t - 1) * log (dens alpha beta t)

/-! ## The made-up rows -/

/-- The made-up rows: one unit found failed at the first age, one still running at the last, one that failed
between each two neighbours, and the further failures at each age. -/
noncomputable def madeUp [Nonempty ι] (n y : ι → ℝ) : List Row :=
  ⟨.failedBy ((ages y).min' (ages_nonempty y)), 0, ⊤, 1⟩ ::
    ⟨.running ((ages y).max' (ages_nonempty y)), 0, ⊤, 1⟩ ::
      ((neighbours y).toList.map (fun q => ⟨.failedBetween q.1 q.2, 0, ⊤, 1⟩) ++
        ((ages y).filter fun t => 1 < countAt n y t).toList.map
          fun t => ⟨.failedAt t, 0, ⊤, countAt n y t - 1⟩)

lemma one_le_countAt {n y : ι → ℝ} (hn : ∀ i, 1 ≤ n i) {t : ℝ} (ht : t ∈ ages y) :
    1 ≤ countAt n y t := by
  obtain ⟨i, -, rfl⟩ := Finset.mem_image.mp ht
  refine (hn i).trans (Finset.single_le_sum (f := n) (fun j _ => zero_le_one.trans (hn j)) ?_)
  simp

lemma ages_pos {y : ι → ℝ} (hy : ∀ i, 0 < y i) {t : ℝ} (ht : t ∈ ages y) : 0 < t := by
  obtain ⟨i, -, rfl⟩ := Finset.mem_image.mp ht; exact hy i

/-- The product of the spacings is the likelihood of the made-up rows (Theorem 6 of other_measures.rst). -/
theorem moments_spacings_rows [Nonempty ι] {n y : ι → ℝ} (hn : ∀ i, 1 ≤ n i) {alpha beta : ℝ}
    (hb : 0 < beta) : logLik (madeUp n y) alpha beta = logSpacings n y alpha beta := by
  have h1 : ∀ (seen : Seen) (m : ℝ), Row.logLik alpha beta ⟨seen, 0, ⊤, m⟩ =
      m * log (Row.seenChance alpha beta ⟨seen, 0, ⊤, m⟩) := by
    intro seen m
    simp [Row.logLik, Row.windowChance, window_from_zero hb]
  have h2 : ∑ t ∈ (ages y).filter (fun t => 1 < countAt n y t),
      (countAt n y t - 1) * log (dens alpha beta t) =
      ∑ t ∈ ages y, (countAt n y t - 1) * log (dens alpha beta t) := by
    refine Finset.sum_subset (Finset.filter_subset _ _) fun t ht hnot => ?_
    have h3 := one_le_countAt hn ht
    have h4 : ¬ 1 < countAt n y t := fun h => hnot (Finset.mem_filter.mpr ⟨ht, h⟩)
    rw [le_antisymm (not_lt.mp h4) h3]; ring
  simp only [logLik, madeUp, List.map_cons, List.map_append, List.map_map, List.sum_cons,
    List.sum_append, Function.comp_def, h1, Finset.sum_map_toList, logSpacings]
  simp only [Row.seenChance, between, failed, surv_zero hb, one_mul]
  rw [h2]
  have h5 : ∀ q : ℝ × ℝ, 1 - surv alpha beta q.2 - (1 - surv alpha beta q.1) =
      surv alpha beta q.1 - surv alpha beta q.2 := fun q => by ring
  simp only [h5, sub_sub_cancel]
  ring

section rows
variable [Nonempty ι] {n y : ι → ℝ}

lemma min_mem (y : ι → ℝ) : (ages y).min' (ages_nonempty y) ∈ ages y := Finset.min'_mem _ _
lemma max_mem (y : ι → ℝ) : (ages y).max' (ages_nonempty y) ∈ ages y := Finset.max'_mem _ _

lemma madeUp_ok (hy : ∀ i, 0 < y i) : ∀ row ∈ madeUp n y, row.Legal ∧ row.NoWindow := by
  intro row hrow
  simp only [madeUp, List.mem_cons, List.mem_append, List.mem_map, Finset.mem_toList] at hrow
  rcases hrow with rfl | rfl | ⟨q, hq, rfl⟩ | ⟨t, ht, rfl⟩
  · exact ⟨⟨one_pos, le_rfl, ages_pos hy (min_mem y), le_top⟩, rfl, rfl⟩
  · exact ⟨⟨one_pos, le_rfl, (ages_pos hy (max_mem y)).le, WithTop.coe_lt_top _⟩, rfl, rfl⟩
  · obtain ⟨h1, h2, -⟩ := Finset.mem_filter.mp hq
    exact ⟨⟨one_pos, le_rfl, (ages_pos hy (Finset.mem_product.mp h1).1).le, h2, le_top⟩, rfl, rfl⟩
  · obtain ⟨h1, h2⟩ := Finset.mem_filter.mp ht
    exact ⟨⟨by simpa using h2, le_rfl, ages_pos hy h1, le_top⟩, rfl, rfl⟩

lemma first_mem (n y : ι → ℝ) : (⟨.failedBy ((ages y).min' (ages_nonempty y)), 0, ⊤, 1⟩ : Row) ∈
    madeUp n y := by simp [madeUp]

lemma last_mem (n y : ι → ℝ) : (⟨.running ((ages y).max' (ages_nonempty y)), 0, ⊤, 1⟩ : Row) ∈
    madeUp n y := by simp [madeUp]

lemma min_lt_max {i j : ι} (h : y i ≠ y j) :
    (ages y).min' (ages_nonempty y) < (ages y).max' (ages_nonempty y) :=
  Finset.min'_lt_max' _ (Finset.mem_image_of_mem y (Finset.mem_univ i))
    (Finset.mem_image_of_mem y (Finset.mem_univ j)) h

lemma madeUp_two_ages (hy : ∀ i, 0 < y i) {i j : ι} (h : y i ≠ y j) :
    ∃ e e' : ℝ, e ≠ e' ∧ (∃ row ∈ madeUp n y, row.HasEnd e) ∧ ∃ row ∈ madeUp n y, row.HasEnd e' :=
  ⟨_, _, (min_lt_max h).ne, ⟨_, first_mem n y, ages_pos hy (min_mem y), rfl⟩,
    ⟨_, last_mem n y, ages_pos hy (max_mem y), rfl⟩⟩

lemma madeUp_two_ends (hy : ∀ i, 0 < y i) {i j : ι} (h : y i ≠ y j) :
    ∃ row ∈ madeUp n y, row.TwoEnds := by
  classical
  set a := (ages y).min' (ages_nonempty y) with ha
  have hne : ((ages y).filter fun t => a < t).Nonempty :=
    ⟨_, Finset.mem_filter.mpr ⟨max_mem y, min_lt_max h⟩⟩
  set b := ((ages y).filter fun t => a < t).min' hne with hbdef
  obtain ⟨hb1, hb2⟩ := Finset.mem_filter.mp (Finset.min'_mem _ hne)
  have hq : (a, b) ∈ neighbours y := by
    refine Finset.mem_filter.mpr ⟨Finset.mem_product.mpr ⟨min_mem y, hb1⟩, hb2, ?_⟩
    rintro c hc ⟨h1, h2⟩
    exact absurd h2 (not_lt.mpr (Finset.min'_le _ _ (Finset.mem_filter.mpr ⟨hc, h1⟩)))
  refine ⟨⟨.failedBetween a b, 0, ⊤, 1⟩, ?_, Or.inr ⟨a, b, rfl, ages_pos hy (min_mem y)⟩⟩
  simp only [madeUp, List.mem_cons, List.mem_append, List.mem_map, Finset.mem_toList]
  exact Or.inr (Or.inr (Or.inl ⟨(a, b), hq, rfl⟩))

lemma madeUp_not_explained (hy : ∀ i, 0 < y i) {i j : ι} (h : y i ≠ y j) : ¬OneAgeExplains (madeUp n y) := by
  rintro ⟨t, -, ht⟩
  have h1 : t ≤ (ages y).min' (ages_nonempty y) := ht _ (first_mem n y) (WithTop.coe_lt_top _)
  have h2 : (0 : ℝ) < (ages y).max' (ages_nonempty y) → (ages y).max' (ages_nonempty y) ≤ t :=
    ht _ (last_mem n y)
  linarith [min_lt_max h, h2 (ages_pos hy (max_mem y))]

/-- `(alpha, beta)` has the highest product of spacings. -/
def IsBestSpacings (n y : ι → ℝ) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧
    ∀ a b : ℝ, 0 < a → 0 < b → logSpacings n y a b ≤ logSpacings n y alpha beta

/-- Near `(alpha, beta)` no point has a higher product of spacings. -/
def IsTopSpacings (n y : ι → ℝ) (alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧
    ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), logSpacings n y p.1 p.2 ≤ logSpacings n y alpha beta

lemma best_rows (hn : ∀ i, 1 ≤ n i) (a b : ℝ) :
    IsBestSpacings n y a b ↔ IsBest (madeUp n y) a b := by
  unfold IsBestSpacings IsBest
  refine and_congr_right fun ha => and_congr_right fun hb => ?_
  refine forall_congr' fun c => forall_congr' fun d => forall_congr' fun hc => forall_congr' fun hd => ?_
  rw [moments_spacings_rows hn hd, moments_spacings_rows hn hb]

lemma top_rows (hn : ∀ i, 1 ≤ n i) {a b : ℝ} (h : IsTopSpacings n y a b) :
    IsTop (madeUp n y) a b := by
  obtain ⟨ha, hb, h⟩ := h
  refine ⟨ha, hb, ?_⟩
  have h1 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), 0 < p.2 := continuousAt_snd.eventually (lt_mem_nhds hb)
  filter_upwards [h, h1] with p h2 h3
  rwa [moments_spacings_rows hn h3, moments_spacings_rows hn hb]

lemma best_top {a b : ℝ} (h : IsBestSpacings n y a b) : IsTopSpacings n y a b := by
  refine ⟨h.1, h.2.1, ?_⟩
  have h1 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), 0 < p.1 := continuousAt_fst.eventually (lt_mem_nhds h.1)
  have h2 : ∀ᶠ p : ℝ × ℝ in 𝓝 (a, b), 0 < p.2 := continuousAt_snd.eventually (lt_mem_nhds h.2.1)
  filter_upwards [h1, h2] with p h1 h2 using h.2.2 _ _ h1 h2

/-- With two different ages one Weibull has the highest product of spacings. -/
lemma one_best (hn : ∀ i, 1 ≤ n i) (hy : ∀ i, 0 < y i) {i j : ι} (h : y i ≠ y j) :
    ∃! q : ℝ × ℝ, IsBestSpacings n y q.1 q.2 := by
  have h1 := madeUp_ok (n := n) hy
  obtain ⟨a, b, hab⟩ := (best_iff_no_windows (fun r hr => (h1 r hr).1) (fun r hr => (h1 r hr).2)
    (madeUp_two_ends hy h)).mpr (madeUp_not_explained hy h)
  refine ⟨(a, b), (best_rows hn a b).mpr hab, ?_⟩
  rintro ⟨c, d⟩ hcd
  have h2 := one_top_no_windows (fun r hr => (h1 r hr).1) (fun r hr => (h1 r hr).2)
    (Or.inr (madeUp_two_ages hy h)) (top_rows hn (best_top hcd))
    (top_rows hn (best_top ((best_rows hn a b).mpr hab)))
  exact Prod.ext h2.1 h2.2

/-- With two different ages every top is the best one, and every other Weibull is lower. -/
lemma top_best (hn : ∀ i, 1 ≤ n i) (hy : ∀ i, 0 < y i) {i j : ι} (h : y i ≠ y j) {a b : ℝ}
    (ht : IsTopSpacings n y a b) : ∀ c d : ℝ, 0 < c → 0 < d → (c, d) ≠ (a, b) →
      logSpacings n y c d < logSpacings n y a b := by
  intro c d hc hd hne
  have h1 := madeUp_ok (n := n) hy
  have h2 := top_is_best_no_windows (fun r hr => (h1 r hr).1) (fun r hr => (h1 r hr).2)
    (Or.inr (madeUp_two_ages hy h)) (top_rows hn ht) c d hc hd hne
  rwa [moments_spacings_rows hn hd, moments_spacings_rows hn ht.2.1] at h2

/-! ### All at one age -/

variable {t : ℝ}

lemma ages_same (h : ∀ i, y i = t) : ages y = {t} := by
  ext c; simp [ages, h, eq_comm]

lemma count_same (h : ∀ i, y i = t) : countAt n y t = ∑ i, n i := by simp [countAt, h]

lemma none_best (hn : ∀ i, 1 ≤ n i) (hy : ∀ i, 0 < y i) (h : ∀ i, y i = t) (hN : 1 < ∑ i, n i) :
    ¬∃ a b, IsBestSpacings n y a b := by
  have ht : 0 < t := by obtain ⟨i⟩ := ‹Nonempty ι›; rw [← h i]; exact hy i
  rintro ⟨a, b, hab⟩
  have h1 := madeUp_ok (n := n) hy
  have h2 : ∃ row ∈ madeUp n y, row.TwoEnds := by
    refine ⟨⟨.failedAt t, 0, ⊤, countAt n y t - 1⟩, ?_, Or.inl ⟨t, rfl⟩⟩
    simp only [madeUp, List.mem_cons, List.mem_append, List.mem_map, Finset.mem_toList]
    refine Or.inr (Or.inr (Or.inr ⟨t, Finset.mem_filter.mpr ⟨by simp [ages_same h], ?_⟩, rfl⟩))
    rwa [count_same h]
  refine (best_iff_no_windows (fun r hr => (h1 r hr).1) (fun r hr => (h1 r hr).2) h2).mp
    ⟨a, b, (best_rows hn a b).mp hab⟩ ⟨t, ht, ?_⟩
  have hmem : ∀ c ∈ ages y, c = t := by simp [ages_same h]
  intro row hrow
  simp only [madeUp, List.mem_cons, List.mem_append, List.mem_map, Finset.mem_toList] at hrow
  rcases hrow with rfl | rfl | ⟨q, hq, rfl⟩ | ⟨c, hc, rfl⟩
  · exact fun _ => (hmem _ (min_mem y)).ge
  · exact fun _ => (hmem _ (max_mem y)).le
  · obtain ⟨h3, h4, -⟩ := Finset.mem_filter.mp hq
    have h5 := Finset.mem_product.mp h3
    rw [hmem _ h5.1, hmem _ h5.2] at h4
    exact absurd h4 (lt_irrefl t)
  · have := hmem c (Finset.mem_filter.mp hc).1
    exact ⟨this.le, fun _ => this.ge⟩

lemma one_unit (hy : ∀ i, 0 < y i) (h : ∀ i, y i = t) (hN : ∑ i, n i = 1) {a b : ℝ}
    (ha : 0 < a) (hb : 0 < b) : IsBestSpacings n y a b ↔ surv a b t = 1 / 2 := by
  have ht : 0 < t := by obtain ⟨i⟩ := ‹Nonempty ι›; rw [← h i]; exact hy i
  have hmem : ∀ c ∈ ages y, c = t := by simp [ages_same h]
  have hnb : neighbours y = ∅ := by
    refine Finset.eq_empty_of_forall_notMem fun q hq => ?_
    obtain ⟨h3, h4, -⟩ := Finset.mem_filter.mp hq
    have h5 := Finset.mem_product.mp h3
    rw [hmem _ h5.1, hmem _ h5.2] at h4
    exact absurd h4 (lt_irrefl t)
  have hval : ∀ c d : ℝ, logSpacings n y c d = log (1 - surv c d t) + log (surv c d t) := by
    intro c d
    rw [logSpacings, hmem _ (min_mem y), hmem _ (max_mem y), hnb, Finset.sum_empty,
      Finset.sum_congr (ages_same h) fun _ _ => rfl, Finset.sum_singleton, count_same h, hN, failed]
    ring_nf
  have hS : ∀ c d : ℝ, 0 < c → 0 < d → 0 < surv c d t ∧ surv c d t < 1 := fun c d hc hd =>
    ⟨exp_pos _, by have := surv_lt hc hd le_rfl ht; rwa [surv_zero hd] at this⟩
  have hprod : ∀ c d : ℝ, 0 < c → 0 < d → logSpacings n y c d = log (1 / 4 - (surv c d t - 1 / 2) ^ 2) := by
    intro c d hc hd
    obtain ⟨h1, h2⟩ := hS c d hc hd
    rw [hval, ← log_mul (by linarith) h1.ne']; congr 1; ring
  have hhalf : ∃ c : ℝ, 0 < c ∧ surv c b t = 1 / 2 := by
    refine ⟨t / log 2 ^ (1 / b), by have := log_pos one_lt_two; positivity, ?_⟩
    have h2 := log_pos one_lt_two
    have h3 : t / (t / log 2 ^ (1 / b)) = log 2 ^ (1 / b) := by field_simp
    rw [surv, h3, ← rpow_mul h2.le, one_div_mul_cancel hb.ne', rpow_one, exp_neg,
      exp_log two_pos]; norm_num
  constructor
  · intro hbest
    obtain ⟨c, hc, hc2⟩ := hhalf
    have h1 := hbest.2.2 c b hc hb
    obtain ⟨h3, h4⟩ := hS a b ha hb
    rw [hprod c b hc hb, hprod a b ha hb, hc2] at h1
    have h2 := (log_le_log_iff (by norm_num) (by nlinarith)).mp h1
    have h5 : (surv a b t - 1 / 2) ^ 2 = 0 := le_antisymm (by linarith) (sq_nonneg _)
    linarith [pow_eq_zero_iff (two_ne_zero) |>.mp h5]
  · intro hs
    refine ⟨ha, hb, fun c d hc hd => ?_⟩
    obtain ⟨h3, h4⟩ := hS c d hc hd
    rw [hprod c d hc hd, hprod a b ha hb, hs]
    refine log_le_log (by nlinarith) ?_
    linarith [sq_nonneg (surv c d t - 1 / 2)]
end rows

/-! ## Theorem 5 -/

section regression
variable {p : ℕ} {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- The age of the row `i` brought to the covariates 0: the page's `y i`. -/
noncomputable def broughtAge (x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) (i : ι) : ℝ :=
  x i * exp (-∑ j, z i j * theta j.succ)

lemma broughtAge_eq (theta : Fin (p + 1) → ℝ) (i : ι) :
    broughtAge x z theta i = exp (theta 0) * ratio x z theta i := by
  have h : eta z theta i = theta 0 + ∑ j, z i j * theta j.succ := by
    simp [eta, withOne, dotProduct, Fin.sum_univ_succ]
  rw [broughtAge, ratio, h, neg_add, exp_add, exp_neg (theta 0)]
  field_simp

lemma broughtAge_pos (hx : ∀ i, 0 < x i) (theta : Fin (p + 1) → ℝ) (i : ι) :
    0 < broughtAge x z theta i := mul_pos (hx i) (exp_pos _)

/-- The ages brought to the covariates 0 are all the same exactly if the covariates explain every age. -/
lemma same_iff (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) :
    (∀ i j, broughtAge x z best i = broughtAge x z best j) ↔ Explained x z := by
  have hN := RegressionsByMomentsShape.total_pos hn hR
  rw [← moments_no_variance_iff hn hx hR hb]
  constructor
  · intro h
    have h1 : ∀ i j, ratio x z best i = ratio x z best j := fun i j => by
      have := h i j
      rw [broughtAge_eq, broughtAge_eq] at this
      exact mul_left_cancel₀ (exp_pos _).ne' this
    have h2 : ∀ i, ratio x z best i = 1 := by
      intro i
      have h3 := moments_ratio_mean hn hR hb
      rw [Finset.sum_congr rfl fun j _ => by rw [h1 j i], ← Finset.sum_mul,
        mul_div_assoc, mul_comm, div_mul_cancel₀ _ hN.ne'] at h3
      exact h3
    simp [ratioVariance, h2]
  · intro h i j
    obtain ⟨theta, htheta⟩ := (moments_no_variance_iff hn hx hR hb).mp h
    have h1 : ∀ i, ratio x z theta i = 1 := fun i => (ratio_eq_one_iff hx theta i).mpr (htheta i)
    have h2 : SolvesMoments n x z theta := by simp [SolvesMoments, h1]
    have h3 : best = theta := (moments_one_answer hn hx hR).unique hb h2
    rw [broughtAge_eq, broughtAge_eq, h3, h1, h1]

lemma two_brought (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (h : ¬Explained x z) :
    ∃ i j, broughtAge x z best i ≠ broughtAge x z best j := by
  rw [← same_iff hn hx hR hb] at h; push Not at h; exact h

/-- **Theorem 5** of regressions_by_moments.rst: if the covariates do not explain every age, every top of
the product of the spacings is higher than every other Weibull: there is one peak, the highest point. -/
theorem moments_spacings_one_peak [Nonempty ι] (hn : ∀ i, 1 ≤ n i) (hx : ∀ i, 0 < x i)
    (hR : FullRank z) {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (h : ¬Explained x z)
    {a b : ℝ} (ht : IsTopSpacings n (broughtAge x z best) a b) :
    ∀ c d : ℝ, 0 < c → 0 < d → (c, d) ≠ (a, b) →
      logSpacings n (broughtAge x z best) c d < logSpacings n (broughtAge x z best) a b := by
  obtain ⟨i, j, hij⟩ := two_brought (fun i => one_pos.trans_le (hn i)) hx hR hb h
  exact top_best hn (broughtAge_pos hx best) hij ht

/-- **Theorem 5** of regressions_by_moments.rst: there is exactly one Weibull with the highest product of
spacings exactly if the covariates do not explain every age. -/
theorem moments_spacings_iff [Nonempty ι] (hn : ∀ i, 1 ≤ n i) (hx : ∀ i, 0 < x i)
    (hR : FullRank z) {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) :
    (∃! q : ℝ × ℝ, IsBestSpacings n (broughtAge x z best) q.1 q.2) ↔ ¬Explained x z := by
  have hn' : ∀ i, 0 < n i := fun i => one_pos.trans_le (hn i)
  constructor
  · rintro ⟨⟨a, b⟩, hab, honly⟩ hexp
    have hab : IsBestSpacings n (broughtAge x z best) a b := hab
    obtain ⟨i⟩ := ‹Nonempty ι›
    have hsame := fun j => (same_iff hn' hx hR hb).mpr hexp j i
    have hy := broughtAge_pos (z := z) hx best
    have hN1 : 1 ≤ ∑ j, n j := (hn i).trans
      (Finset.single_le_sum (fun j _ => (hn' j).le) (Finset.mem_univ i))
    rcases hN1.eq_or_lt with hN | hN
    · -- one unit: another shape does as well
      have h1 := (one_unit hy hsame hN.symm hab.1 hab.2.1).mp hab
      set t := broughtAge x z best i
      have ht : 0 < t := hy i
      have h2 := log_pos one_lt_two
      have h3 : surv (t / log 2 ^ (1 / (b + 1))) (b + 1) t = 1 / 2 := by
        have h4 : t / (t / log 2 ^ (1 / (b + 1))) = log 2 ^ (1 / (b + 1)) := by field_simp
        have h5 : b + 1 ≠ 0 := by linarith [hab.2.1]
        rw [surv, h4, ← rpow_mul h2.le, one_div_mul_cancel h5, rpow_one, exp_neg, exp_log two_pos]
        norm_num
      have h6 := honly (t / log 2 ^ (1 / (b + 1)), b + 1)
        ((one_unit hy hsame hN.symm (by positivity) (by linarith [hab.2.1])).mpr h3)
      have := congrArg Prod.snd h6
      simp at this
    · exact none_best hn hy hsame hN ⟨a, b, hab⟩
  · intro h
    obtain ⟨i, j, hij⟩ := two_brought hn' hx hR hb h
    exact one_best hn (broughtAge_pos hx best) hij

/-- **Theorem 5** of regressions_by_moments.rst: if the covariates explain every age and there is more than
one unit, no Weibull has the highest product of spacings. -/
theorem moments_spacings_none [Nonempty ι] (hn : ∀ i, 1 ≤ n i) (hx : ∀ i, 0 < x i)
    (hR : FullRank z) {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (h : Explained x z)
    (hN : 1 < ∑ i, n i) : ¬∃ a b, IsBestSpacings n (broughtAge x z best) a b := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  exact none_best hn (broughtAge_pos hx best)
    (fun j => (same_iff (fun i => one_pos.trans_le (hn i)) hx hR hb).mpr h j i) hN

/-- **Theorem 5** of regressions_by_moments.rst: for one unit alone the best Weibulls are those with their
median at its age, a line with one scale at each shape. Condition (R) then allows no covariate. -/
theorem moments_spacings_line [Nonempty ι] (hn : ∀ i, 1 ≤ n i) (hx : ∀ i, 0 < x i)
    (hR : FullRank z) (hN : ∑ i, n i = 1) (best : Fin (p + 1) → ℝ) :
    p = 0 ∧ ∃ i : ι, (∀ j, j = i) ∧
      (∀ a b : ℝ, 0 < a → 0 < b →
        (IsBestSpacings n (broughtAge x z best) a b ↔ surv a b (x i) = 1 / 2)) ∧
      ∀ b : ℝ, 0 < b → ∃! a : ℝ, 0 < a ∧ surv a b (x i) = 1 / 2 := by
  classical
  obtain ⟨i⟩ := ‹Nonempty ι›
  have hone : ∀ j, j = i := by
    intro j
    by_contra hji
    have h1 : ∑ k ∈ {j, i}, n k ≤ ∑ k, n k :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun k _ _ =>
        zero_le_one.trans (hn k)
    rw [Finset.sum_pair hji, hN] at h1
    linarith [hn j, hn i]
  have hp : p = 0 := by
    by_contra hp
    obtain ⟨q, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hp
    have h1 := hR (Fin.cons (-z i 0) (Pi.single 0 1)) fun j => by
      rw [hone j]; simp [withOne, dotProduct, Fin.sum_univ_succ, Pi.single_apply]
    have h2 := congrFun h1 (Fin.succ 0)
    simp at h2
  subst hp
  have hy : ∀ j, broughtAge x z best j = x i := fun j => by rw [hone j]; simp [broughtAge]
  refine ⟨rfl, i, hone, fun a b ha hb => one_unit (broughtAge_pos hx best) hy hN ha hb, fun b hb => ?_⟩
  have h2 := log_pos one_lt_two
  have hxi := hx i
  refine ⟨x i / log 2 ^ (1 / b), ⟨by positivity, ?_⟩, ?_⟩
  · have h4 : x i / (x i / log 2 ^ (1 / b)) = log 2 ^ (1 / b) := by field_simp
    rw [surv, h4, ← rpow_mul h2.le, one_div_mul_cancel hb.ne', rpow_one, exp_neg, exp_log two_pos]
    norm_num
  · rintro a ⟨ha, hs⟩
    have h3 : (x i / a) ^ b = log 2 := by
      have := congrArg log hs
      rw [surv, log_exp, one_div, log_inv] at this
      linarith
    rw [← h3, ← rpow_mul (by positivity), mul_one_div_cancel hb.ne', rpow_one]
    field_simp

/-- What Theorem 5 of direct_moments_and_spacings.rst says of Newton's steps on the likelihood of made-up
rows: with two different ends in the data they reach the best answer from any start. `steps rows start k` is the
place after `k` steps. -/
def StepsReach (steps : List Row → ℝ × ℝ → ℕ → ℝ × ℝ) : Prop :=
  ∀ rows : List Row, (∀ row ∈ rows, row.Legal ∧ row.NoWindow) →
    (∃ e e' : ℝ, e ≠ e' ∧ (∃ row ∈ rows, row.HasEnd e) ∧ ∃ row ∈ rows, row.HasEnd e') →
    (∃ row ∈ rows, row.TwoEnds) →
    ∀ a b, IsBest rows a b → ∀ start : ℝ × ℝ, 0 < start.1 → 0 < start.2 →
      Tendsto (steps rows start) atTop (𝓝 (a, b))

/-- **Theorem 5** of regressions_by_moments.rst: Newton's steps of the page on moments and spacings reach
the best answer from any start, by Theorem 5 of that page. -/
theorem moments_spacings_steps [Nonempty ι] {steps : List Row → ℝ × ℝ → ℕ → ℝ × ℝ}
    (hsteps : StepsReach steps) (hn : ∀ i, 1 ≤ n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (h : ¬Explained x z) {a b : ℝ}
    (hab : IsBestSpacings n (broughtAge x z best) a b) {start : ℝ × ℝ} (h1 : 0 < start.1)
    (h2 : 0 < start.2) :
    Tendsto (steps (madeUp n (broughtAge x z best)) start) atTop (𝓝 (a, b)) := by
  obtain ⟨i, j, hij⟩ := two_brought (fun i => one_pos.trans_le (hn i)) hx hR hb h
  have hy := broughtAge_pos (z := z) hx best
  exact hsteps _ (madeUp_ok hy) (madeUp_two_ages hy hij) (madeUp_two_ends hy hij) a b
    ((best_rows hn a b).mp hab) start h1 h2

end regression

end Surpyval.RegressionsByMomentsSpacings

#print axioms Surpyval.RegressionsByMomentsSpacings.moments_spacings_rows
#print axioms Surpyval.RegressionsByMomentsSpacings.moments_spacings_one_peak
#print axioms Surpyval.RegressionsByMomentsSpacings.moments_spacings_iff
#print axioms Surpyval.RegressionsByMomentsSpacings.moments_spacings_none
#print axioms Surpyval.RegressionsByMomentsSpacings.moments_spacings_line
#print axioms Surpyval.RegressionsByMomentsSpacings.moments_spacings_steps
