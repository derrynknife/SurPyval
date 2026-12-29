import SurpyvalProofs.LargerFamiliesOneSided
import SurpyvalProofs.LargerFamiliesDensity

/-!
The first half of the proof of Theorem 1 of larger_families.rst: where no age explains every row, and some row is a failure at a known age
or an interval, the members that are at least as likely as a given number have a highest density that is bounded, above and away
from 0, at a place that is bounded.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesDensity Surpyval.GeneralLogConcave

namespace Surpyval.LargerFamiliesBounded

/-- A strictly log-concave density has a highest value. -/
lemma exists_peak {F g ψ : ℝ → ℝ} (law : LogConcaveLaw F g ψ) (hi : Integrable g) (h1 : ∫ y, g y = 1) :
    ∃ t, Peaked g t := by
  have hd : Differentiable ℝ g := fun z => (law.slope z).differentiableAt
  have hc : Continuous g := hd.continuous
  -- the slope is not above 0 everywhere, nor below 0
  have part : ∀ a b : ℝ, ∫ y in Icc a b, g y ≤ 1 := fun a b => by
    rw [← h1]; exact setIntegral_le_integral hi (.of_forall fun z => (law.pos z).le)
  have base : ∀ a b : ℝ, a ≤ b → ∀ c, (∀ y ∈ Icc a b, c ≤ g y) → (b - a) * c ≤ 1 := by
    intro a b hab c hcg
    have := setIntegral_mono_on (f := fun _ => c) (g := g) (integrableOn_const (by simp)) hi.integrableOn measurableSet_Icc hcg
    rw [setIntegral_const, Real.volume_real_Icc_of_le hab, smul_eq_mul] at this
    exact this.trans (part a b)
  obtain ⟨b, hb⟩ : ∃ b, ψ b ≤ 0 := by
    by_contra! hall
    have hm : Monotone g := monotone_of_deriv_nonneg hd fun z => by
      rw [(law.slope z).deriv]; exact mul_nonneg (law.pos z).le (hall z).le
    have h := base 0 (2 / g 0) (by have := law.pos 0; positivity) (g 0) fun y hy => hm hy.1
    rw [sub_zero, div_mul_cancel₀ _ (law.pos 0).ne'] at h
    norm_num at h
  obtain ⟨a, ha⟩ : ∃ a, 0 ≤ ψ a := by
    by_contra! hall
    have hm : Antitone g := antitone_of_deriv_nonpos hd fun z => by
      rw [(law.slope z).deriv]; exact mul_nonpos_of_nonneg_of_nonpos (law.pos z).le (hall z).le
    have h := base (-(2 / g 0)) 0 (by have := law.pos 0; simp; positivity) (g 0) fun y hy => hm hy.2
    rw [sub_neg_eq_add, zero_add, div_mul_cancel₀ _ (law.pos 0).ne'] at h
    norm_num at h
  have up : MonotoneOn g (Iic a) := monotoneOn_of_deriv_nonneg (convex_Iic a) hc.continuousOn hd.differentiableOn fun z hz => by
    rw [interior_Iic] at hz
    rw [(law.slope z).deriv]
    exact mul_nonneg (law.pos z).le (ha.trans (law.falls (le_of_lt hz)))
  have down : AntitoneOn g (Ici b) := antitoneOn_of_deriv_nonpos (convex_Ici b) hc.continuousOn hd.differentiableOn fun z hz => by
    rw [interior_Ici] at hz
    rw [(law.slope z).deriv]
    exact mul_nonpos_of_nonneg_of_nonpos (law.pos z).le ((law.falls (le_of_lt hz)).trans hb)
  obtain ⟨t, -, ht⟩ := (isCompact_Icc (a := min a b) (b := max a b)).exists_isMaxOn
    ⟨a, min_le_left _ _, le_max_left _ _⟩ hc.continuousOn
  refine ⟨t, law.pos, law.log_density_concave, hi, h1, fun y => ?_⟩
  rcases le_or_gt y (min a b) with h | h
  · refine (up (mem_Iic.2 (h.trans (min_le_left _ _))) (mem_Iic.2 (min_le_left _ _)) h).trans (ht ⟨le_rfl, min_le_max⟩)
  rcases le_or_gt y (max a b) with h' | h'
  · exact ht ⟨h.le, h'⟩
  · exact (down (mem_Ici.2 (le_max_right _ _)) (mem_Ici.2 ((le_max_right _ _).trans h'.le)) h'.le).trans (ht ⟨min_le_max, le_rfl⟩)

/-! ## Two rows apart -/

/-- Where a range begins and ends. -/
noncomputable def lo : Known → EReal
  | .failedAt y => y | .running y => y | .failedBy _ => ⊥ | .failedBetween l _ => l
noncomputable def hi : Known → EReal
  | .failedAt y => y | .running _ => ⊤ | .failedBy y => y | .failedBetween _ r => r

lemma mem_range_iff (k : Known) (t : ℝ) : t ∈ k.range ↔ lo k ≤ t ∧ (t : EReal) ≤ hi k := by
  cases k <;> simp [Known.range, lo, hi, le_antisymm_iff, and_comm]

/-- If no age explains every row, one begins after another ends. -/
lemma two_apart {rows : List Row} (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) :
    ∃ i ∈ rows, ∃ j ∈ rows, ∃ l r : ℝ, r < l ∧ i.known.range ⊆ Ici l ∧ j.known.range ⊆ Iic r := by
  classical
  have hne : rows.toFinset.Nonempty := by
    by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    exact hno ⟨0, fun row hr => absurd (List.mem_toFinset.2 hr) (by rw [h]; simp)⟩
  obtain ⟨i, hi1, hi2⟩ := rows.toFinset.exists_max_image (fun r => lo r.known) hne
  obtain ⟨j, hj1, hj2⟩ := rows.toFinset.exists_min_image (fun r => hi r.known) hne
  have hlt : hi j.known < lo i.known := by
    by_contra! hle
    have : ∃ t : ℝ, lo i.known ≤ t ∧ (t : EReal) ≤ hi j.known := by
      have h1 : lo i.known ≠ ⊤ := by cases i.known <;> simp [lo]
      have h2 : hi j.known ≠ ⊥ := by cases j.known <;> simp [hi]
      rcases eq_or_ne (lo i.known) ⊥ with h3 | h3
      · rcases eq_or_ne (hi j.known) ⊤ with h4 | h4
        · exact ⟨0, by rw [h3]; exact bot_le, by rw [h4]; exact le_top⟩
        · exact ⟨(hi j.known).toReal, by rw [h3]; exact bot_le, by rw [EReal.coe_toReal h4 h2]⟩
      · exact ⟨(lo i.known).toReal, by rw [EReal.coe_toReal h1 h3], by rw [EReal.coe_toReal h1 h3]; exact hle⟩
    obtain ⟨t, h1, h2⟩ := this
    exact hno ⟨t, fun row hr => (mem_range_iff _ _).2
      ⟨(hi2 row (List.mem_toFinset.2 hr)).trans h1, h2.trans (hj2 row (List.mem_toFinset.2 hr))⟩⟩
  have h1 : lo i.known ≠ ⊥ := (bot_le.trans_lt hlt).ne'
  have h2 : lo i.known ≠ ⊤ := by cases i.known <;> simp [lo]
  have h3 : hi j.known ≠ ⊤ := (hlt.trans_le le_top).ne
  have h4 : hi j.known ≠ ⊥ := by cases j.known <;> simp [hi]
  refine ⟨i, List.mem_toFinset.1 hi1, j, List.mem_toFinset.1 hj1, (lo i.known).toReal, (hi j.known).toReal, ?_, ?_, ?_⟩
  · rw [← EReal.coe_lt_coe_iff, EReal.coe_toReal h3 h4, EReal.coe_toReal h2 h1]; exact hlt
  · intro t ht
    show (lo i.known).toReal ≤ t
    rw [← EReal.coe_le_coe_iff, EReal.coe_toReal h2 h1]; exact ((mem_range_iff _ _).1 ht).1
  · intro t ht
    show t ≤ (hi j.known).toReal
    rw [← EReal.coe_le_coe_iff, EReal.coe_toReal h3 h4]; exact ((mem_range_iff _ _).1 ht).2

/-! ## What a row can add -/

variable {g : ℝ → ℝ} {t : ℝ}

lemma chance_le_one (h : Peaked g t) (S : Set ℝ) : ∫ y in S, g y ≤ 1 := by
  rw [← h.one]; exact setIntegral_le_integral h.integrable (.of_forall fun z => (h.pos z).le)

/-- No row's likelihood is above the highest density and 1. -/
lemma lik_le (h : Peaked g t) (k : Known) : k.lik g ≤ max (g t) 1 := by
  cases k with
  | failedAt y => exact (h.top y).trans (le_max_left _ _)
  | running y => exact (chance_le_one h _).trans (le_max_right _ _)
  | failedBy y => exact (chance_le_one h _).trans (le_max_right _ _)
  | failedBetween l r => exact (chance_le_one h _).trans (le_max_right _ _)

/-- A row whose range is further than `D` from the place of the highest density. -/
lemma lik_far (h : Peaked g t) {k : Known} {D : ℝ} (hD : 2 / g t < D) (hk : k.range ⊆ Ici (t + D) ∨ k.range ⊆ Iic (t - D)) :
    k.lik g ≤ max (g t) 2 * exp (-(D * g t / 2)) := by
  have hM := h.pos t
  have he := exp_pos (-(D * g t / 2))
  rcases hk with hk | hk
  · have key := families_fall_right h (y := t + D) (by simpa using hD)
    simp only [add_sub_cancel_left] at key
    have chance : ∀ S ⊆ Ici (t + D), ∫ y in S, g y ≤ max (g t) 2 * exp (-(D * g t / 2)) := by
      intro S hS
      calc ∫ y in S, g y ≤ ∫ y in Ici (t + D), g y := chance_le h.pos h.integrable hS
        _ = ∫ y in Ioi (t + D), g y := integral_Ici_eq_integral_Ioi
        _ ≤ 2 * exp (-(D * g t / 2)) := key.2
        _ ≤ _ := mul_le_mul_of_nonneg_right (le_max_right _ _) he.le
    cases k with
    | failedAt y =>
      have hy : t + D ≤ y := hk rfl
      have hD0 : 0 < D := lt_trans (by positivity) hD
      refine ((families_fall_right h (y := y) (by linarith)).1).trans ?_
      refine mul_le_mul (le_max_left _ _) (exp_le_exp.2 ?_) (exp_pos _).le (le_max_of_le_left hM.le)
      nlinarith
    | running y => exact chance _ hk
    | failedBy y => exact chance _ hk
    | failedBetween l r => exact chance _ hk
  · have key := families_fall_left h (y := t - D) (by simpa using hD)
    simp only [sub_sub_cancel] at key
    have chance : ∀ S ⊆ Iic (t - D), ∫ y in S, g y ≤ max (g t) 2 * exp (-(D * g t / 2)) := by
      intro S hS
      calc ∫ y in S, g y ≤ ∫ y in Iic (t - D), g y := chance_le h.pos h.integrable hS
        _ = ∫ y in Iio (t - D), g y := integral_Iic_eq_integral_Iio
        _ ≤ 2 * exp (-(D * g t / 2)) := key.2
        _ ≤ _ := mul_le_mul_of_nonneg_right (le_max_right _ _) he.le
    cases k with
    | failedAt y =>
      have hy : y ≤ t - D := hk rfl
      refine ((families_fall_left h (y := y) (by linarith)).1).trans ?_
      refine mul_le_mul (le_max_left _ _) (exp_le_exp.2 ?_) (exp_pos _).le (le_max_of_le_left hM.le)
      nlinarith
    | running y => exact chance _ hk
    | failedBy y => exact chance _ hk
    | failedBetween l r => exact chance _ hk

/-- A row that is a failure at a known age, or an interval. -/
def Near : Known → Prop
  | .failedAt _ => True | .failedBetween _ _ => True | _ => False

/-- One row's likelihood and a bound on the others bound the sum. -/
lemma logLik_le_of_row (hg : ∀ y, 0 < g y) (hi : Integrable g) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {K : ℝ} (hK : 1 ≤ K)
    (hall : ∀ row ∈ rows, row.known.lik g ≤ K) {row : Row} (hr : row ∈ rows) :
    logLik rows g ≤ total rows * log K + row.n * log (row.known.lik g) := by
  have hK0 := log_nonneg hK
  have each : ∀ r ∈ rows, r.n * log (r.known.lik g) ≤ r.n * log K := fun r hr' =>
    mul_le_mul_of_nonneg_left (log_le_log (lik_pos hg hi (h r hr')) (hall r hr')) (h r hr').1.le
  have tot : ∀ l : List Row, (∀ r ∈ l, r.Legal) → 0 ≤ total l := fun l hl =>
    List.sum_nonneg fun x hx => by obtain ⟨r, hr', rfl⟩ := List.mem_map.1 hx; exact (hl r hr').1.le
  obtain ⟨l1, l2, rfl⟩ := List.append_of_mem hr
  have sum : ∀ l : List Row, (∀ r ∈ l, r ∈ l1 ++ row :: l2) → logLik l g ≤ total l * log K := by
    intro l hl
    have := List.sum_le_sum (l := l) (f := fun r => r.n * log (r.known.lik g)) (g := fun r => r.n * log K) fun r hr' => each r (hl r hr')
    rwa [List.sum_map_mul_right] at this
  have a := sum l1 fun r hr' => List.mem_append_left _ hr'
  have b := sum l2 fun r hr' => List.mem_append_right _ (List.mem_cons_of_mem _ hr')
  have hn := (h row hr).1
  simp only [logLik, total, List.map_append, List.map_cons, List.sum_append, List.sum_cons] at a b ⊢
  nlinarith [mul_nonneg hn.le hK0]

variable {M : Set (ℝ → ℝ)}

/-- What `bounded` finds: a highest density between two positive numbers, at a bounded place, for the members at least as likely as `L`. -/
def Bounds (M : Set (ℝ → ℝ)) (rows : List Row) (L : ℝ) : Prop :=
  ∃ m K T : ℝ, 0 < m ∧ 2 ≤ K ∧ ∀ g ∈ M, L ≤ logLik rows g → ∃ t, Peaked g t ∧ m ≤ g t ∧ g t ≤ K ∧ |t| ≤ T

lemma total_nonneg {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : 0 ≤ total rows :=
  List.sum_nonneg fun x hx => by obtain ⟨r, hr', rfl⟩ := List.mem_map.1 hx; exact (h r hr').1.le

/-- The highest density of the members at least as likely as `L` is bounded. -/
lemma high_bound (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) (L : ℝ) :
    ∃ K, 2 ≤ K ∧ ∀ g ∈ M, L ≤ logLik rows g → ∀ t, Peaked g t → g t ≤ K := by
  obtain ⟨i, hi, j, hj, l, r, hrl, hli, hrj⟩ := two_apart hno
  have hN := total_nonneg h
  set N := total rows
  set d := l - r with hd
  have hd0 : 0 < d := by linarith
  have hni := (h i hi).1
  have hnj := (h j hj).1
  set ν := min i.n j.n with hν
  have hν0 : 0 < ν := lt_min hni hnj
  -- a high peak is too far from one of the two rows
  have grows : Tendsto (fun x : ℝ => (N + i.n + j.n) * log x - ν * (d / 4) * x) atTop atBot := by
    have h1 : Tendsto (fun x : ℝ => x * ((N + i.n + j.n) * (log x / x) - ν * (d / 4))) atTop atBot := by
      refine tendsto_id.atTop_mul_neg (show (N + i.n + j.n) * 0 - ν * (d / 4) < 0 by rw [mul_zero, zero_sub]; simp; positivity) ?_
      refine Tendsto.sub_const (Tendsto.const_mul _ ?_) _
      simpa using Real.tendsto_pow_log_div_mul_add_atTop 1 0 1 one_ne_zero
    refine h1.congr' ((eventually_gt_atTop 0).mono fun x hx => ?_)
    field_simp
  obtain ⟨K0, hK0⟩ := ((grows.eventually_lt_atBot L).and (eventually_ge_atTop (max 2 (8 / d)))).exists_forall_of_atTop
  set K := max K0 (max 2 (8 / d) + 1)
  have hK2 : 2 ≤ K := (le_max_left 2 (8 / d)).trans ((by linarith : max 2 (8 / d) ≤ max 2 (8 / d) + 1).trans (le_max_right _ _))
  have high : ∀ g ∈ M, L ≤ logLik rows g → ∀ t, Peaked g t → g t ≤ K := by
    intro g hg hL t ht
    by_contra! hlt
    set x := g t with hx
    obtain ⟨h1, h2⟩ := hK0 x ((le_max_left _ _).trans hlt.le)
    have hx2 : 2 ≤ x := (le_max_left _ _).trans h2
    have hx8 : 8 / d < x := lt_of_le_of_lt (le_max_right 2 (8 / d)) (lt_of_lt_of_le (by linarith) ((le_max_right K0 _).trans hlt.le))
    have hDx : 2 / x < d / 2 := by
      rw [div_lt_iff₀ (by linarith)]
      rw [div_lt_iff₀ hd0] at hx8; nlinarith
    have hmax : max x 2 = x := max_eq_left hx2
    have all : ∀ row ∈ rows, row.known.lik g ≤ x := fun row _ => (lik_le ht _).trans (max_le le_rfl (by linarith))
    -- the row that is far
    have far : ∃ q ∈ rows, ν ≤ q.n ∧ q.n ≤ i.n + j.n ∧ q.known.lik g ≤ x * exp (-(d / 2 * x / 2)) := by
      rcases le_total t ((l + r) / 2) with h' | h'
      · refine ⟨i, hi, min_le_left _ _, by linarith, ?_⟩
        have := lik_far ht (k := i.known) hDx (Or.inl fun y hy => by have : l ≤ y := hli hy; show t + d / 2 ≤ y; linarith)
        rwa [← hx, hmax] at this
      · refine ⟨j, hj, min_le_right _ _, by linarith, ?_⟩
        have := lik_far ht (k := j.known) hDx (Or.inr fun y hy => by have : y ≤ r := hrj hy; show y ≤ t - d / 2; linarith)
        rwa [← hx, hmax] at this
    obtain ⟨q, hq, hq1, hq2, hq3⟩ := far
    have e1 := logLik_le_of_row (hM.pos g hg) (hM.integrable g hg) h (by linarith : 1 ≤ x) all hq
    have e2 : log (q.known.lik g) ≤ log x - d / 4 * x := by
      refine (log_le_log (lik_pos (hM.pos g hg) (hM.integrable g hg) (h q hq)) hq3).trans (le_of_eq ?_)
      rw [log_mul (by linarith) (exp_pos _).ne', log_exp]; ring
    have hlx : 0 ≤ log x := log_nonneg (by linarith)
    have hqn : 0 < q.n := lt_of_lt_of_le hν0 hq1
    have e3 : q.n * log (q.known.lik g) ≤ (i.n + j.n) * log x - ν * (d / 4) * x := by
      have a := mul_le_mul_of_nonneg_left e2 hqn.le
      have b := mul_le_mul_of_nonneg_right hq2 hlx
      have c := mul_le_mul_of_nonneg_right hq1 (show 0 ≤ d / 4 * x by positivity)
      nlinarith
    nlinarith
  exact ⟨K, hK2, high⟩

/-- Where a row's chance is that of a range that ends somewhere, and another's that of one that begins somewhere, the place is bounded
too. -/
lemma bounds_of_low (hc : LogConcaveLaws M) (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) {L : ℝ} {m : ℝ} (hm0 : 0 < m)
    (low : ∀ g ∈ M, L ≤ logLik rows g → ∀ t, Peaked g t → m ≤ g t)
    (hbegin : ∃ q ∈ rows, ∃ y, q.known.range ⊆ Ici y) (hend : ∃ q ∈ rows, ∃ y, q.known.range ⊆ Iic y) : Bounds M rows L := by
  obtain ⟨K, hK2, high⟩ := high_bound hM h hno L
  have hN := total_nonneg h
  set N := total rows
  have peak : ∀ g ∈ M, ∃ t, Peaked g t := fun g hg => by
    obtain ⟨ψ, law, -⟩ := hc g hg; exact exists_peak law (hM.integrable g hg) (hM.one g hg)
  have hlogK : 0 ≤ log K := log_nonneg (by linarith)
  -- one row that is `D` away is too much
  have far : ∀ q ∈ rows, ∃ D, 0 < D ∧ ∀ g ∈ M, L ≤ logLik rows g → ∀ t, Peaked g t →
      (q.known.range ⊆ Ici (t + D) ∨ q.known.range ⊆ Iic (t - D)) → False := by
    intro q hq
    have hqw := (h q hq).1
    set D := max (2 / m + 1) (2 / m * ((N * log K + q.n * log K - L) / q.n + 1)) with hDdef
    have hDp : 0 < D := lt_of_lt_of_le (by positivity) (le_max_left _ _)
    refine ⟨D, hDp, fun g hg hL t ht hside => ?_⟩
    have hKt := high g hg hL t ht
    have hmt := low g hg hL t ht
    have hD1 : 2 / g t < D := by
      have : 2 / g t ≤ 2 / m := div_le_div_of_nonneg_left (by norm_num) hm0 hmt
      exact lt_of_le_of_lt this (lt_of_lt_of_le (by linarith) (le_max_left _ _))
    have hD0 : 0 < D := lt_trans (div_pos two_pos (ht.pos t)) hD1
    have e0 := lik_far ht hD1 hside
    have hp := lik_pos (hM.pos g hg) (hM.integrable g hg) (h q hq)
    have hmax : max (g t) 2 ≤ K := max_le hKt hK2
    have e1 : log (q.known.lik g) ≤ log K - D * g t / 2 := by
      have : q.known.lik g ≤ K * exp (-(D * g t / 2)) := e0.trans (mul_le_mul_of_nonneg_right hmax (exp_pos _).le)
      refine (log_le_log hp this).trans (le_of_eq ?_)
      rw [log_mul (by linarith) (exp_pos _).ne', log_exp]; ring
    have all : ∀ row ∈ rows, row.known.lik g ≤ K := fun row _ => (lik_le ht _).trans (max_le hKt (by linarith))
    have e2 := logLik_le_of_row (hM.pos g hg) (hM.integrable g hg) h (by linarith : 1 ≤ K) all hq
    have e3 : (N * log K + q.n * log K - L) / q.n + 1 ≤ D * g t / 2 := by
      have a : 2 / m * ((N * log K + q.n * log K - L) / q.n + 1) ≤ D := le_max_right _ _
      have b : (N * log K + q.n * log K - L) / q.n + 1 ≤ D * m / 2 := by
        have := mul_le_mul_of_nonneg_right a (show 0 ≤ m / 2 by positivity)
        calc _ = 2 / m * ((N * log K + q.n * log K - L) / q.n + 1) * (m / 2) := by field_simp
          _ ≤ D * (m / 2) := this
          _ = _ := by ring
      have c := mul_le_mul_of_nonneg_left hmt hD0.le
      linarith
    have e4 : q.n * log (q.known.lik g) ≤ q.n * (log K - ((N * log K + q.n * log K - L) / q.n + 1)) :=
      mul_le_mul_of_nonneg_left (by linarith) hqw.le
    have e5 : q.n * (log K - ((N * log K + q.n * log K - L) / q.n + 1)) = L - N * log K - q.n := by field_simp; ring
    linarith
  obtain ⟨q1, hq1, y0, hy0⟩ := hbegin
  obtain ⟨q2, hq2, y1, hy1⟩ := hend
  obtain ⟨D1, hD1, no1⟩ := far q1 hq1
  obtain ⟨D2, hD2, no2⟩ := far q2 hq2
  refine ⟨m, K, |y0| + |y1| + D1 + D2, hm0, hK2, fun g hg hL => ?_⟩
  obtain ⟨t, ht⟩ := peak g hg
  refine ⟨t, ht, low g hg hL t ht, high g hg hL t ht, ?_⟩
  by_contra! hT
  have a0 := neg_abs_le y0; have a1 := le_abs_self y1
  have b0 := abs_nonneg y0; have b1 := abs_nonneg y1
  rcases lt_or_ge t 0 with h' | h'
  · rw [abs_of_neg h'] at hT
    exact no1 g hg hL t ht (Or.inl fun y hy' => by have : y0 ≤ y := hy0 hy'; show t + D1 ≤ y; linarith)
  · rw [abs_of_nonneg h'] at hT
    exact no2 g hg hL t ht (Or.inr fun y hy' => by have : y ≤ y1 := hy1 hy'; show y ≤ t - D2; linarith)

/-- With a failure at a known age or an interval the members at least as likely as `L` have a highest density between two positive numbers, at
a bounded place. -/
theorem bounded (hc : LogConcaveLaws M) (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) (hnear : ∃ row ∈ rows, Near row.known) (L : ℝ) : Bounds M rows L := by
  obtain ⟨K, hK2, high⟩ := high_bound hM h hno L
  have hN := total_nonneg h
  set N := total rows
  -- a low peak gives next to nothing to the failure or the interval
  obtain ⟨q, hq, hqn⟩ := hnear
  have hqw := (h q hq).1
  obtain ⟨w, hw0, hw⟩ : ∃ w : ℝ, 0 < w ∧ ∀ g t, Peaked g t → q.known.lik g ≤ g t * w := by
    have hleg := (h q hq).2
    obtain ⟨known, n⟩ := q
    match known with
    | .failedAt y => exact ⟨1, one_pos, fun g t ht => by rw [mul_one]; exact ht.top y⟩
    | .running y => exact hqn.elim
    | .failedBy y => exact hqn.elim
    | .failedBetween a b =>
      have hab : a < b := hleg
      refine ⟨b - a, by linarith, fun g t ht => ?_⟩
      have := setIntegral_mono_on (f := g) (g := fun _ => g t) (s := Icc a b) ht.integrable.integrableOn (integrableOn_const (by simp)) measurableSet_Icc
        fun y _ => ht.top y
      rw [setIntegral_const, Real.volume_real_Icc_of_le hab.le, smul_eq_mul, mul_comm] at this
      exact this
  have hlogK : 0 ≤ log K := log_nonneg (by linarith)
  set m := exp ((L - N * log K) / q.n) / w with hm
  have hm0 : 0 < m := by positivity
  have low : ∀ g ∈ M, L ≤ logLik rows g → ∀ t, Peaked g t → m ≤ g t := by
    intro g hg hL t ht
    have all : ∀ row ∈ rows, row.known.lik g ≤ K := fun row _ => (lik_le ht _).trans (max_le (high g hg hL t ht) (by linarith))
    have e1 := logLik_le_of_row (hM.pos g hg) (hM.integrable g hg) h (by linarith : 1 ≤ K) all hq
    have e2 : (L - N * log K) / q.n ≤ log (q.known.lik g) := by rw [div_le_iff₀ hqw]; linarith
    have hp := lik_pos (hM.pos g hg) (hM.integrable g hg) (h q hq)
    have e3 := (exp_le_exp.2 e2).trans_eq (exp_log hp)
    rw [hm, div_le_iff₀ hw0]
    exact e3.trans (hw g t ht)
  obtain ⟨y0, y1, hy⟩ : ∃ y0 y1 : ℝ, q.known.range ⊆ Icc y0 y1 := by
    obtain ⟨known, n⟩ := q
    match known with
    | .failedAt y => exact ⟨y, y, by rintro _ rfl; exact ⟨le_rfl, le_rfl⟩⟩
    | .running y => exact hqn.elim
    | .failedBy y => exact hqn.elim
    | .failedBetween a b => exact ⟨a, b, subset_rfl⟩
  exact bounds_of_low hc hM h hno hm0 low ⟨q, hq, y0, fun z hz => (hy hz).1⟩ ⟨q, hq, y1, fun z hz => (hy hz).2⟩

end Surpyval.LargerFamiliesBounded

#print axioms Surpyval.LargerFamiliesBounded.bounded
