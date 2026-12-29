import SurpyvalProofs.RegressionsLaw
import SurpyvalProofs.Existence

/-!
# Regressions whose law sits on a line: the likelihood and its rows

Part 1 of `docs/proofs/regressions.rst`, for any law of `RegressionsLaw.lean`. A row (`LS.SeenRow`) has what is known of `n` units and their covariates `z`; an age here is the page's `y`, the log of the age or the age itself.
In `θ = (b, a, γ)` a unit has `W = b y + a + γ'z` (`LS.odds θ y z`): the page writes `- a` for the constant.

`lik` is the page's `ℓ`. This file has what one row adds, along a line (`row_mean`) and along a way out (`row_along`), and how the likelihood falls far out (`lik_bounded`) and near `b = 0` (`lik_flat`). The theorems are in `RegressionsBest.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsLine

open Surpyval.LS Surpyval.RegressionsLaw

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## The likelihood -/

/-- What one unit of a row adds: the log of the density of `y`, or of the chance of what is known. -/
noncomputable def rowVal (L : Law) (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => log (θ 0) + L.h (odds θ x row.z)
  | .running x => log (1 - L.F (odds θ x row.z))
  | .failedBy x => log (L.F (odds θ x row.z))
  | .failedBetween x y => log (L.F (odds θ y row.z) - L.F (odds θ x row.z))

/-- The log-likelihood `ℓ` of the page. -/
noncomputable def lik (L : Law) (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ := ∑ i, (D i).n * rowVal L (D i) θ

/-- A **way out**: a direction, not 0, in which `b` does not fall and that agrees with every row. (With the page's `(s, α, c)` it is `(s, -α, c)`.) -/
def WayOut (D : ι → SeenRow p) (h : Fin (p + 2) → ℝ) : Prop := h ≠ 0 ∧ 0 ≤ h 0 ∧ ∀ i, (D i).AgreesWith h

/-- **(R)**: no mix of the covariates is the same number at every row, but the mix with every factor 0. -/
def Ranked (D : ι → SeenRow p) : Prop := ∀ (c : Fin p → ℝ) (α : ℝ), (∀ i, c ⬝ᵥ (D i).z = α) → c = 0

/-- The direction changes nothing in the row. -/
def Still (h : Fin (p + 2) → ℝ) (row : SeenRow p) : Prop :=
  match row.seen with
  | .failedAt x => odds h x row.z = 0 ∧ h 0 = 0
  | .running x => odds h x row.z = 0
  | .failedBy x => odds h x row.z = 0
  | .failedBetween x y => odds h x row.z = 0 ∧ odds h y row.z = 0

/-! ## The numbers of the line -/

lemma odds_add (θ h : Fin (p + 2) → ℝ) (x : ℝ) (z : Fin p → ℝ) : odds (θ + h) x z = odds θ x z + odds h x z := by
  simp only [← oddsVec_dot, dotProduct_add]

lemma odds_smul (t : ℝ) (h : Fin (p + 2) → ℝ) (x : ℝ) (z : Fin p → ℝ) : odds (t • h) x z = t * odds h x z := by
  simp only [← oddsVec_dot, dotProduct_smul, smul_eq_mul]

lemma odds_neg (h : Fin (p + 2) → ℝ) (x : ℝ) (z : Fin p → ℝ) : odds (-h) x z = -odds h x z := by
  simp only [← oddsVec_dot, dotProduct_neg]

lemma odds_sub (θ h : Fin (p + 2) → ℝ) (x : ℝ) (z : Fin p → ℝ) : odds (θ - h) x z = odds θ x z - odds h x z := by
  simp only [← oddsVec_dot, dotProduct_sub]

lemma odds_gap (θ : Fin (p + 2) → ℝ) (x y : ℝ) (z : Fin p → ℝ) : odds θ y z - odds θ x z = θ 0 * (y - x) := by simp only [odds]; ring

@[fun_prop] lemma continuous_odds (x : ℝ) (z : Fin p → ℝ) : Continuous fun θ : Fin (p + 2) → ℝ => odds θ x z := by
  unfold odds dotProduct; fun_prop

/-! ## One row between two places -/

/-- A concave function of one number, between two. -/
lemma mean_le {f : ℝ → ℝ} (hf : StrictConcaveOn ℝ univ f) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (x y : ℝ) :
    a * f x + b * f y ≤ f (a * x + b * y) ∧ (x ≠ y → a * f x + b * f y < f (a * x + b * y)) :=
  ⟨by simpa using hf.concaveOn.2 (mem_univ x) (mem_univ y) ha.le hb.le hab, fun h => by simpa using hf.2 (mem_univ x) (mem_univ y) h ha hb hab⟩

/-- **Each row is concave**, and strictly so unless the two places are the same to it. -/
lemma row_mean (L : Law) {row : SeenRow p} (hr : row.Legal) {θ θ' : Fin (p + 2) → ℝ} (h0 : row.Ended → 0 < θ 0) (h1 : row.Ended → 0 < θ' 0) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * rowVal L row θ + b * rowVal L row θ' ≤ rowVal L row (a • θ + b • θ') ∧
      (¬ Still (θ' - θ) row → a * rowVal L row θ + b * rowVal L row θ' < rowVal L row (a • θ + b • θ')) := by
  obtain ⟨seen, n, z⟩ := row
  have o : ∀ x, odds (a • θ + b • θ') x z = a * odds θ x z + b * odds θ' x z := fun x => by rw [odds_add, odds_smul, odds_smul]
  have o0 : (a • θ + b • θ') 0 = a * θ 0 + b * θ' 0 := by simp
  have d : ∀ x, odds (θ' - θ) x z = odds θ' x z - odds θ x z := fun x => odds_sub _ _ _ _
  cases seen with
  | failedAt x =>
    have p0 : 0 < θ 0 := h0 trivial
    have p1 : 0 < θ' 0 := h1 trivial
    simp only [rowVal, Still, o, o0, d, Pi.sub_apply]
    obtain ⟨m1, m2⟩ := mean_le L.strictConcave_h ha hb hab (odds θ x z) (odds θ' x z)
    have l1 : a * log (θ 0) + b * log (θ' 0) ≤ log (a * θ 0 + b * θ' 0) := by
      simpa using strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 p0) (mem_Ioi.2 p1) ha.le hb.le hab
    refine ⟨by linarith, fun hne => ?_⟩
    by_cases e : odds θ x z = odds θ' x z
    · have : θ 0 ≠ θ' 0 := fun e' => hne ⟨by rw [e]; ring, by rw [e']; ring⟩
      have l2 : a * log (θ 0) + b * log (θ' 0) < log (a * θ 0 + b * θ' 0) := by
        simpa using strictConcaveOn_log_Ioi.2 (mem_Ioi.2 p0) (mem_Ioi.2 p1) this ha hb hab
      linarith
    · have := m2 e; linarith
  | running x =>
    simp only [rowVal, Still, o, d]
    obtain ⟨m1, m2⟩ := mean_le L.strictConcave_logS ha hb hab (odds θ x z) (odds θ' x z)
    exact ⟨m1, fun hne => m2 fun e => hne (by rw [e]; ring)⟩
  | failedBy x =>
    simp only [rowVal, Still, o, d]
    obtain ⟨m1, m2⟩ := mean_le L.strictConcave_logF ha hb hab (odds θ x z) (odds θ' x z)
    exact ⟨m1, fun hne => m2 fun e => hne (by rw [e]; ring)⟩
  | failedBetween x y =>
    have hxy : 0 < y - x := sub_pos.2 hr.2
    have p0 := mul_pos (h0 trivial) hxy
    have p1 := mul_pos (h1 trivial) hxy
    rw [← odds_gap θ x y z] at p0
    rw [← odds_gap θ' x y z] at p1
    simp only [rowVal, Still, o, d]
    have key := fun hne => L.logRange_strict (sub_pos.1 p0) (sub_pos.1 p1) ha hb hab hne
    have st : ¬ (odds θ' x z - odds θ x z = 0 ∧ odds θ' y z - odds θ y z = 0) → odds θ x z ≠ odds θ' x z ∨ odds θ y z ≠ odds θ' y z := fun hne => by
      by_contra hc; push Not at hc; exact hne ⟨by rw [hc.1]; ring, by rw [hc.2]; ring⟩
    refine ⟨?_, fun hne => key (st hne)⟩
    by_cases hne : odds θ x z ≠ odds θ' x z ∨ odds θ y z ≠ odds θ' y z
    · exact (key hne).le
    · push Not at hne
      rw [hne.1, hne.2, ← add_mul, ← add_mul, ← add_mul, hab, one_mul, one_mul, one_mul]

/-! ## One row along a way out -/

/-- **Along a direction that agrees with it no row falls**, and it rises unless the direction changes nothing in it. -/
lemma row_along (L : Law) {row : SeenRow p} (hr : row.Legal) {θ h : Fin (p + 2) → ℝ} (h0 : row.Ended → 0 < θ 0) (hh0 : row.Ended → 0 ≤ h 0) (ha : row.AgreesWith h) :
    rowVal L row θ ≤ rowVal L row (θ + h) ∧ (¬ Still h row → rowVal L row θ < rowVal L row (θ + h)) := by
  obtain ⟨seen, n, z⟩ := row
  have mono := L.F_strictMono
  cases seen with
  | failedAt x =>
    have p0 : 0 < θ 0 := h0 trivial
    have q0 : 0 ≤ h 0 := hh0 trivial
    have ha' : odds h x z = 0 := ha
    simp only [rowVal, Still, odds_add, ha', add_zero, Pi.add_apply, true_and]
    refine ⟨by have := log_le_log p0 (show θ 0 ≤ θ 0 + h 0 by linarith); linarith, fun hne => ?_⟩
    have := log_lt_log p0 (show θ 0 < θ 0 + h 0 by linarith [lt_of_le_of_ne q0 (Ne.symm hne)]); linarith
  | running x =>
    have ha' : odds h x z ≤ 0 := ha
    simp only [rowVal, Still, odds_add]
    have p1 := L.F_lt_one (odds θ x z)
    refine ⟨log_le_log (by linarith) (by linarith [mono.monotone (show odds θ x z + odds h x z ≤ odds θ x z by linarith)]), fun hne => ?_⟩
    exact log_lt_log (by linarith) (by linarith [mono (show odds θ x z + odds h x z < odds θ x z by linarith [lt_of_le_of_ne ha' hne])])
  | failedBy x =>
    have ha' : 0 ≤ odds h x z := ha
    simp only [rowVal, Still, odds_add]
    refine ⟨log_le_log (L.F_pos _) (mono.monotone (by linarith)), fun hne => ?_⟩
    exact log_lt_log (L.F_pos _) (mono (by linarith [lt_of_le_of_ne ha' (Ne.symm hne)]))
  | failedBetween x y =>
    have hxy : 0 < y - x := sub_pos.2 hr.2
    have p0 := mul_pos (h0 trivial) hxy
    rw [← odds_gap θ x y z] at p0
    have ha' : odds h x z ≤ 0 ∧ 0 ≤ odds h y z := ha
    simp only [rowVal, Still, odds_add]
    have g := mono (sub_pos.1 p0)
    have m1 := mono.monotone (show odds θ x z + odds h x z ≤ odds θ x z by linarith)
    have m2 := mono.monotone (show odds θ y z ≤ odds θ y z + odds h y z by linarith)
    refine ⟨log_le_log (by linarith) (by linarith), fun hne => log_lt_log (by linarith) ?_⟩
    by_cases e : odds h x z = 0
    · have : odds h y z ≠ 0 := fun e' => hne ⟨e, e'⟩
      have := mono (show odds θ y z < odds θ y z + odds h y z by linarith [lt_of_le_of_ne ha'.2 (Ne.symm this)])
      linarith
    · have := mono (show odds θ x z + odds h x z < odds θ x z by linarith [lt_of_le_of_ne ha'.1 e])
      linarith

/-! ## How far the row is out of its law -/

/-- How far the law has moved off the row: the distance of 0 from the range of its `W`. -/
noncomputable def off (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => |odds θ x row.z|
  | .running x => max (odds θ x row.z) 0
  | .failedBy x => max (-odds θ x row.z) 0
  | .failedBetween x y => max (odds θ x row.z) 0 + max (-odds θ y row.z) 0

lemma off_nonneg (row : SeenRow p) (θ : Fin (p + 2) → ℝ) : 0 ≤ off row θ := by
  unfold off; cases row.seen <;> simp only <;> positivity

lemma off_continuous (row : SeenRow p) : Continuous (off row) := by
  unfold off; cases row.seen <;> simp only <;> fun_prop

lemma off_smul (row : SeenRow p) {t : ℝ} (ht : 0 ≤ t) (θ : Fin (p + 2) → ℝ) : off row (t • θ) = t * off row θ := by
  have m : ∀ x : ℝ, max (t * x) 0 = t * max x 0 := fun x => by rw [mul_max_of_nonneg _ _ ht, mul_zero]
  have m' : ∀ x : ℝ, max (-(t * x)) 0 = t * max (-x) 0 := fun x => by rw [← mul_neg, m]
  unfold off
  cases row.seen <;> simp only [odds_smul, abs_mul, abs_of_nonneg ht, m, m']
  ring

lemma off_add (row : SeenRow p) (θ h : Fin (p + 2) → ℝ) : off row (θ + h) ≤ off row θ + off row h := by
  have m : ∀ x y : ℝ, max (x + y) 0 ≤ max x 0 + max y 0 := fun x y => max_le (add_le_add (le_max_left _ _) (le_max_left _ _)) (by positivity)
  have m' : ∀ x y : ℝ, max (-(x + y)) 0 ≤ max (-x) 0 + max (-y) 0 := fun x y => by rw [neg_add]; exact m _ _
  unfold off
  cases row.seen <;> simp only [odds_add]
  · exact abs_add_le _ _
  · exact m _ _
  · exact m' _ _
  · rename_i x y; linarith [m (odds θ x row.z) (odds h x row.z), m' (odds θ y row.z) (odds h y row.z)]

lemma agrees_of_off {row : SeenRow p} {θ : Fin (p + 2) → ℝ} (h : off row θ = 0) : row.AgreesWith θ := by
  have m : ∀ x : ℝ, max x 0 = 0 → x ≤ 0 := fun x hx => hx ▸ le_max_left x 0
  unfold off at h; unfold SeenRow.AgreesWith
  cases hs : row.seen <;> simp only [hs] at h ⊢
  · exact abs_eq_zero.1 h
  · exact m _ h
  · linarith [m _ h]
  · rename_i x y
    have a := le_max_right (odds θ x row.z) 0; have b := le_max_right (-odds θ y row.z) 0
    exact ⟨m _ (by linarith), by linarith [m _ (show max (-odds θ y row.z) 0 = 0 by linarith)]⟩

/-- One row is below a constant and the log of `b`, less a multiple of `off`. -/
lemma row_far (L : Law) : ∃ A B : ℝ, 0 ≤ A ∧ 0 < B ∧ ∀ (row : SeenRow p) (θ : Fin (p + 2) → ℝ), row.Legal → (row.Ended → 0 < θ 0) →
    rowVal L row θ ≤ (match row.seen with | .failedAt _ => log (θ 0) | _ => 0) + A - B * off row θ := by
  obtain ⟨A, B, B0, h1, h2, h3⟩ := L.F_far
  refine ⟨max A 0, B, le_max_right _ _, B0, fun row θ hr h0 => ?_⟩
  have hA := le_max_left A 0
  obtain ⟨seen, n, z⟩ := row
  cases seen with
  | failedAt x => simp only [rowVal, off]; linarith [h1 (odds θ x z)]
  | running x => simp only [rowVal, off]; linarith [h3 (odds θ x z)]
  | failedBy x => simp only [rowVal, off]; linarith [h2 (odds θ x z)]
  | failedBetween x y =>
    have p0 := mul_pos (h0 trivial) (sub_pos.2 hr.2 : 0 < y - x)
    rw [← odds_gap θ x y z] at p0
    have g := L.F_strictMono (sub_pos.1 p0)
    simp only [rowVal, off]
    have a1 := log_le_log (sub_pos.2 g) (show _ ≤ L.F (odds θ y z) by linarith [L.F_pos (odds θ x z)])
    have a2 := log_le_log (sub_pos.2 g) (show _ ≤ 1 - L.F (odds θ x z) by linarith [L.F_lt_one (odds θ y z)])
    rcases le_total (odds θ x z) 0 with hx | hx
    · rw [max_eq_right hx]; linarith [h2 (odds θ y z)]
    · rw [max_eq_right (show -odds θ y z ≤ 0 by linarith)]; linarith [h3 (odds θ x z)]

/-! ## All rows -/

variable {D : ι → SeenRow p}

/-- **How the rows fall far out.** Let `C` be a closed set of directions that holds the multiples of its members, and let none in it, but 0, agree with every row. Then the rows are out by at least a multiple of the length. -/
lemma off_least (hD : ∀ i, (D i).Legal) {C : Set (Fin (p + 2) → ℝ)} (hC : IsClosed C) (hcone : ∀ θ ∈ C, ∀ t : ℝ, 0 ≤ t → t • θ ∈ C) (hno : ∀ θ ∈ C, θ ≠ 0 → ¬ ∀ i, (D i).AgreesWith θ) :
    ∃ c, 0 < c ∧ ∀ θ ∈ C, c * ‖θ‖ ≤ ∑ i, (D i).n * off (D i) θ := by
  set O := fun θ => ∑ i, (D i).n * off (D i) θ with hO
  have cont : Continuous O := continuous_finsetSum _ fun i _ => (off_continuous _).const_mul _
  have comp : IsCompact (Metric.sphere (0 : Fin (p + 2) → ℝ) 1 ∩ C) := (isCompact_sphere _ _).inter_right hC
  rcases (Metric.sphere (0 : Fin (p + 2) → ℝ) 1 ∩ C).eq_empty_or_nonempty with he | hne
  · refine ⟨1, one_pos, fun θ hθ => ?_⟩
    have : θ = 0 := by
      by_contra h
      have hn : 0 < ‖θ‖ := norm_pos_iff.2 h
      have : ‖θ‖⁻¹ • θ ∈ Metric.sphere (0 : Fin (p + 2) → ℝ) 1 ∩ C := ⟨by simp [norm_smul, hn.ne'], hcone θ hθ _ (by positivity)⟩
      rw [he] at this; exact this
    rw [this, norm_zero, mul_zero]; exact Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (off_nonneg _ _)
  · obtain ⟨u, hu, hmin⟩ := comp.exists_isMinOn hne cont.continuousOn
    have pos : 0 < O u := by
      refine lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (off_nonneg _ _)) fun h0 => ?_
      have hz := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (hD i).1.le (off_nonneg (D i) u)).1 h0.symm
      refine hno u hu.2 (fun h => ?_) fun i => agrees_of_off ((mul_eq_zero.1 (hz i (Finset.mem_univ i))).resolve_left (hD i).1.ne')
      have := hu.1; rw [h] at this; simp at this
    refine ⟨O u, pos, fun θ hθ => ?_⟩
    rcases eq_or_ne θ 0 with rfl | h
    · rw [norm_zero, mul_zero]; exact Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (off_nonneg _ _)
    · have hn : 0 < ‖θ‖ := norm_pos_iff.2 h
      have mem : ‖θ‖⁻¹ • θ ∈ Metric.sphere (0 : Fin (p + 2) → ℝ) 1 ∩ C := ⟨by simp [norm_smul, hn.ne'], hcone θ hθ _ (by positivity)⟩
      have h1 : O u ≤ O (‖θ‖⁻¹ • θ) := hmin mem
      have h2 : O (‖θ‖⁻¹ • θ) = ‖θ‖⁻¹ * O θ := by
        simp only [hO, off_smul _ (inv_nonneg.2 hn.le), Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
      rw [h2, inv_mul_eq_div, le_div_iff₀ hn] at h1; exact h1

/-- The weight of the failures at known ages. -/
noncomputable def exactWeight (D : ι → SeenRow p) : ℝ := ∑ i, match (D i).seen with | .failedAt _ => (D i).n | _ => 0

lemma exactWeight_nonneg (hD : ∀ i, (D i).Legal) : 0 ≤ exactWeight D := Finset.sum_nonneg fun i _ => by
  have := (hD i).1.le; split <;> simp [this]

/-- The likelihood is below a constant and `N log b`, less a multiple of how far the rows are out. -/
lemma lik_far (L : Law) (hD : ∀ i, (D i).Legal) : ∃ A B : ℝ, 0 < B ∧ ∀ θ : Fin (p + 2) → ℝ, ((∃ i, (D i).Ended) → 0 < θ 0) →
    lik L D θ ≤ exactWeight D * log (θ 0) + A - B * ∑ i, (D i).n * off (D i) θ := by
  obtain ⟨A, B, _, B0, h⟩ := row_far (p := p) L
  refine ⟨(∑ i, (D i).n) * A, B, B0, fun θ h0 => ?_⟩
  have e : exactWeight D * log (θ 0) + (∑ i, (D i).n) * A - B * ∑ i, (D i).n * off (D i) θ =
      ∑ i, (D i).n * ((match (D i).seen with | .failedAt _ => log (θ 0) | _ => 0) + A - B * off (D i) θ) := by
    rw [exactWeight, Finset.sum_mul, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    cases (D i).seen <;> simp only <;> ring
  rw [e]
  exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h (D i) θ (hD i) fun hi => h0 ⟨i, hi⟩) (hD i).1.le

/-- **Far out.** Without a way out the likelihood is below a constant less a multiple of the length of `θ`, for all `b ≥ 0` for which it makes sense. -/
lemma lik_bounded (L : Law) (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) :
    ∃ C c : ℝ, 0 < c ∧ ∀ θ : Fin (p + 2) → ℝ, 0 ≤ θ 0 → ((∃ i, (D i).Ended) → 0 < θ 0) → lik L D θ ≤ C - c * ‖θ‖ := by
  obtain ⟨A, B, B0, h1⟩ := lik_far L hD
  obtain ⟨c, c0, h2⟩ := off_least hD (C := {θ | 0 ≤ θ 0}) (isClosed_le continuous_const (continuous_apply 0))
    (fun θ hθ t ht => mul_nonneg ht hθ) fun θ hθ hne ha => hno ⟨θ, hne, hθ, ha⟩
  obtain ⟨C, _, h3⟩ := log_le_line (exactWeight_nonneg hD) (show 0 < B * c / 2 by positivity)
  refine ⟨C + A, B * c / 2, by positivity, fun θ hθ h0 => ?_⟩
  have a1 := h1 θ h0
  have a2 := mul_le_mul_of_nonneg_left (h2 θ hθ) B0.le
  have a3 := h3 (θ 0) hθ
  have a4 : θ 0 ≤ ‖θ‖ := (le_abs_self _).trans (norm_le_pi_norm θ 0)
  have a5 := mul_le_mul_of_nonneg_left a4 (show 0 ≤ B * c / 2 by positivity)
  nlinarith

/-- **Near `b = 0`.** With a failure at a known age or between two the likelihood is as low as one likes for a small `b`. -/
lemma lik_flat (L : Law) (hD : ∀ i, (D i).Legal) (hE : ∃ i, (D i).Ended) (K : ℝ) : ∃ δ, 0 < δ ∧ ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → θ 0 < δ → lik L D θ < K := by
  classical
  obtain ⟨j, hj⟩ := hE
  obtain ⟨M, M0, hM⟩ := L.f_bounded
  -- what one row can add for `b ≤ 1`, and what the row `j` adds at most
  have hMh : ∀ w, L.h w ≤ log M := fun w => (le_log_iff_exp_le M0).2 (hM w)
  have one : ∀ i, ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → θ 0 < 1 → rowVal L (D i) θ ≤ max (log M) 0 := fun i θ h0 h1 => by
    have hr := hD i
    generalize D i = row at hr
    obtain ⟨seen, n, z⟩ := row
    have l0 : log (θ 0) ≤ 0 := log_nonpos h0.le h1.le
    cases seen with
    | failedAt x => simp only [rowVal]; linarith [hMh (odds θ x z), le_max_left (log M) 0]
    | running x => exact (log_nonpos (by linarith [L.F_lt_one (odds θ x z)]) (by linarith [L.F_pos (odds θ x z)])).trans (le_max_right _ _)
    | failedBy x => exact (log_nonpos (L.F_pos _).le (L.F_lt_one _).le).trans (le_max_right _ _)
    | failedBetween x y =>
      have p0 := mul_pos h0 (sub_pos.2 hr.2 : 0 < y - x)
      rw [← odds_gap θ x y z] at p0
      have g := L.F_strictMono (sub_pos.1 p0)
      exact (log_nonpos (by linarith) (by linarith [L.F_pos (odds θ x z), L.F_lt_one (odds θ y z)])).trans (le_max_right _ _)
  obtain ⟨C, hC⟩ : ∃ C, ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → rowVal L (D j) θ ≤ log (θ 0) + C := by
    have hr := hD j
    generalize D j = row at hr hj
    obtain ⟨seen, n, z⟩ := row
    cases seen with
    | failedAt x => exact ⟨log M, fun θ _ => by simp only [rowVal]; linarith [hMh (odds θ x z)]⟩
    | running x => exact absurd hj id
    | failedBy x => exact absurd hj id
    | failedBetween x y =>
      have hxy : 0 < y - x := sub_pos.2 hr.2
      refine ⟨log (M * (y - x)), fun θ h0 => ?_⟩
      have p0 := mul_pos h0 hxy
      rw [← odds_gap θ x y z] at p0
      have g := L.F_strictMono (sub_pos.1 p0)
      obtain ⟨c, -, e⟩ := exists_hasDerivAt_eq_slope L.F (fun w => exp (L.h w)) (sub_pos.1 p0) L.continuous_F.continuousOn fun x _ => L.slope_F x
      have h1 : exp (L.h c) ≤ M := hM c
      rw [e, div_le_iff₀ p0, odds_gap] at h1
      simp only [rowVal]
      rw [← log_mul h0.ne' (by positivity)]
      exact log_le_log (sub_pos.2 g) (by linarith)
  set T := ∑ i, (D i).n * max (log M) 0 with hT
  have nj := (hD j).1
  refine ⟨min 1 (exp ((K - T - (D j).n * |C| - 1) / (D j).n)), lt_min one_pos (exp_pos _), fun θ h0 h1 => ?_⟩
  have h2 : θ 0 < 1 := h1.trans_le (min_le_left _ _)
  have h3 : log (θ 0) < (K - T - (D j).n * |C| - 1) / (D j).n := (log_lt_iff_lt_exp h0).2 (h1.trans_le (min_le_right _ _))
  rw [lt_div_iff₀ nj] at h3
  have h4 : lik L D θ ≤ (D j).n * (log (θ 0) + C) + T := by
    rw [lik, ← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
    refine add_le_add (mul_le_mul_of_nonneg_left (hC θ h0) nj.le) ?_
    refine (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (one i θ h0 h2) (hD i).1.le).trans ?_
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun i _ _ => mul_nonneg (hD i).1.le (le_max_right _ _)
  have h5 := mul_le_mul_of_nonneg_left (le_abs_self C) nj.le
  nlinarith

/-! ## It is continuous -/

lemma row_continuousAt (L : Law) {row : SeenRow p} (hr : row.Legal) {θ : Fin (p + 2) → ℝ} (h0 : row.Ended → 0 < θ 0) : ContinuousAt (rowVal L row) θ := by
  obtain ⟨seen, n, z⟩ := row
  have cF : ∀ x, ContinuousAt (fun θ : Fin (p + 2) → ℝ => L.F (odds θ x z)) θ := fun x => (L.continuous_F.comp (continuous_odds x z)).continuousAt
  have ch : ∀ x, ContinuousAt (fun θ : Fin (p + 2) → ℝ => L.h (odds θ x z)) θ := fun x => (L.continuous_h.comp (continuous_odds x z)).continuousAt
  cases seen with
  | failedAt x =>
    have p0 : 0 < θ 0 := h0 trivial
    have c0 : ContinuousAt (fun θ : Fin (p + 2) → ℝ => log (θ 0)) θ := (continuous_apply (0 : Fin (p + 2))).continuousAt.log p0.ne'
    exact c0.add (ch x)
  | running x =>
    have q : 1 - L.F (odds θ x z) ≠ 0 := by have := L.F_lt_one (odds θ x z); linarith
    have c0 : ContinuousAt (fun θ : Fin (p + 2) → ℝ => 1 - L.F (odds θ x z)) θ := continuousAt_const.sub (cF x)
    exact c0.log q
  | failedBy x => exact (cF x).log (L.F_pos _).ne'
  | failedBetween x y =>
    have p0 := mul_pos (h0 trivial) (sub_pos.2 hr.2 : 0 < y - x)
    rw [← odds_gap θ x y z] at p0
    have q := (sub_pos.2 (L.F_strictMono (sub_pos.1 p0))).ne'
    exact ((cF y).sub (cF x)).log q

lemma lik_continuousAt (L : Law) (hD : ∀ i, (D i).Legal) {θ : Fin (p + 2) → ℝ} (h0 : (∃ i, (D i).Ended) → 0 < θ 0) : ContinuousAt (lik L D) θ := by
  unfold lik
  exact tendsto_finsetSum _ fun i _ => (row_continuousAt L (hD i) fun h => h0 ⟨i, h⟩).const_mul _

end Surpyval.RegressionsLine
