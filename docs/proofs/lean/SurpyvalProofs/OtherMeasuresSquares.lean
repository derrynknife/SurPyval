import Mathlib

/-!
# Least squares: when there is a best answer

`docs/proofs/other_measures.rst`, Lemma C and what Theorems 16 and 17 have in common. A member of a family enters the sum of squares by its chances of
failure at the plotted ages alone, `v i` at the age `i`. So a family is a set `M` of rows of chances. `Spans M` says what the proofs use of it: a member's
chances rise with the age and are between 0 and 1; what is a limit of members and no member is a flat law or a step; and members come near every step, and leave
every flat law with chances that turn up with the age.
-/

open Set Filter Topology
open Finset (sum_pos sum_pos' sum_congr mul_sum sum_mul sum_add_distrib sum_sub_distrib sum_neg_distrib sum_le_sum sum_nonneg single_le_sum sum_lt_sum_of_nonempty)

namespace Surpyval.OtherMeasuresSquares

variable {n : ℕ}

/-- The sum of squares `∑ w (F - p) ^ 2`, for the chances `v` of failure at the plotted ages. -/
def squares (w p v : Fin n → ℝ) : ℝ := ∑ i, w i * (v i - p i) ^ 2

/-- A step at the age `j`: the chance 0 before it, `q` at it and 1 after it. -/
noncomputable def step (j : Fin n) (q : ℝ) (i : Fin n) : ℝ := if i < j then 0 else if i = j then q else 1

/-- The plotted points: the weights are above 0, and the chances do not fall and are from 0 to below 1. -/
structure Plotted (w p : Fin n → ℝ) : Prop where
  heavy : ∀ i, 0 < w i
  rises : Monotone p
  low : ∀ i, 0 ≤ p i
  high : ∀ i, p i < 1

/-- What is used of a family of laws. -/
structure Spans (M : Set (Fin n → ℝ)) : Prop where
  up : ∀ v ∈ M, StrictMono v
  inside : ∀ v ∈ M, ∀ i, v i ∈ Ioo (0:ℝ) 1
  ends : ∀ v ∈ closure M, v ∈ M ∨ (∃ c ∈ Icc (0:ℝ) 1, v = fun _ => c) ∨ ∃ j, ∃ q ∈ Icc (0:ℝ) 1, v = step j q
  near_step : ∀ j, ∀ q ∈ Ioo (0:ℝ) 1, ∀ ε > 0, ∃ v ∈ M, v j = q ∧ ∀ i ≠ j, |v i - step j q i| < ε
  near_flat : ∀ c ∈ Ioo (0:ℝ) 1, ∃ (path : ℝ → Fin n → ℝ) (d : Fin n → ℝ), StrictMono d ∧ (∀ᶠ b in 𝓝[>] (0:ℝ), path b ∈ M) ∧ (path 0 = fun _ => c) ∧ ∀ i, HasDerivWithinAt (fun b => path b i) (d i) (Ioi 0) 0

/-- A best answer: a member whose sum of squares no member is below. -/
def HasBest (M : Set (Fin n → ℝ)) (w p : Fin n → ℝ) : Prop := ∃ v ∈ M, ∀ v' ∈ M, squares w p v ≤ squares w p v'

variable {M : Set (Fin n → ℝ)} {w p : Fin n → ℝ}

lemma squares_continuous (w p : Fin n → ℝ) : Continuous (squares w p) := by unfold squares; fun_prop

lemma step_at (j : Fin n) (q : ℝ) : step j q j = q := by simp [step]
lemma step_before {i j : Fin n} (h : i < j) (q : ℝ) : step j q i = 0 := by simp [step, h]
lemma step_after {i j : Fin n} (h : j < i) (q : ℝ) : step j q i = 1 := by simp [step, h.not_gt, h.ne']

/-- Chances that do not fall, of which no two are strictly between 0 and 1, are those of a flat law or a step. -/
lemma flat_or_step {v : Fin n → ℝ} (in01 : ∀ i, v i ∈ Icc (0:ℝ) 1) (mono : Monotone v) (two : ¬∃ i j, i < j ∧ v i ∈ Ioo (0:ℝ) 1 ∧ v j ∈ Ioo (0:ℝ) 1) :
    (∃ c ∈ Icc (0:ℝ) 1, v = fun _ => c) ∨ ∃ j, ∃ q ∈ Icc (0:ℝ) 1, v = step j q := by
  have edge : ∀ i, v i ∉ Ioo (0:ℝ) 1 → v i = 0 ∨ v i = 1 := fun i h => by
    rcases (in01 i).1.eq_or_lt with a | a
    · exact Or.inl a.symm
    · rcases (in01 i).2.eq_or_lt with b | b
      · exact Or.inr b
      · exact absurd ⟨a, b⟩ h
  by_cases one : ∃ j, v j ∈ Ioo (0:ℝ) 1
  · obtain ⟨j, hj⟩ := one
    right
    refine ⟨j, v j, in01 j, funext fun i => ?_⟩
    rcases lt_trichotomy i j with h | h | h
    · rw [step_before h]
      rcases edge i fun hi => two ⟨i, j, h, hi, hj⟩ with a | a
      · exact a
      · have := mono h.le; linarith [hj.2]
    · subst h; rw [step_at]
    · rw [step_after h]
      rcases edge i fun hi => two ⟨j, i, h, hj, hi⟩ with a | a
      · have := mono h.le; linarith [hj.1]
      · exact a
  · push Not at one
    by_cases z : ∃ j, v j = 0
    · right
      have fin : (Finset.univ.filter fun j => v j = 0).Nonempty := by obtain ⟨j, hj⟩ := z; exact ⟨j, by simp [hj]⟩
      set j := (Finset.univ.filter fun j => v j = 0).max' fin with hj
      have j0 : v j = 0 := (Finset.mem_filter.1 (Finset.max'_mem _ fin)).2
      refine ⟨j, 0, ⟨le_rfl, zero_le_one⟩, funext fun i => ?_⟩
      rcases lt_trichotomy i j with h | h | h
      · rw [step_before h]; exact le_antisymm (j0 ▸ mono h.le) (in01 i).1
      · rw [h, step_at, j0]
      · rw [step_after h]
        refine (edge i (one i)).resolve_left fun a => ?_
        exact absurd (Finset.le_max' _ i (by simp [a])) h.not_ge
    · left
      push Not at z
      exact ⟨1, ⟨zero_le_one, le_rfl⟩, funext fun i => (edge i (one i)).resolve_left (z i)⟩

lemma flat_in (hM : Spans M) {c : ℝ} (hc : c ∈ Icc (0:ℝ) 1) : (fun _ => c) ∈ closure M := by
  have inner : ∀ c ∈ Ioo (0:ℝ) 1, (fun _ : Fin n => c) ∈ closure M := fun c hc => by
    obtain ⟨path, d, -, hp, p0, hd⟩ := hM.near_flat c hc
    refine mem_closure_of_tendsto (b := 𝓝[>] (0:ℝ)) (f := path) ?_ hp
    rw [← p0]
    exact tendsto_pi_nhds.2 fun i => (hd i).continuousWithinAt.tendsto
  have g : Continuous fun c : ℝ => fun _ : Fin n => c := by fun_prop
  have k : closure (Ioo (0:ℝ) 1) ⊆ (fun c : ℝ => fun _ : Fin n => c) ⁻¹' closure M := closure_minimal inner (isClosed_closure.preimage g)
  rw [closure_Ioo (by norm_num)] at k
  exact k hc

lemma step_in (hM : Spans M) (j : Fin n) {q : ℝ} (hq : q ∈ Icc (0:ℝ) 1) : step j q ∈ closure M := by
  have inner : ∀ q ∈ Ioo (0:ℝ) 1, step j q ∈ closure M := fun q hq => by
    refine Metric.mem_closure_iff.2 fun ε hε => ?_
    obtain ⟨v, hv, e, h⟩ := hM.near_step j q hq ε hε
    refine ⟨v, hv, (dist_pi_lt_iff hε).2 fun i => ?_⟩
    rcases eq_or_ne i j with rfl | hi
    · rw [e, step_at, dist_self]; exact hε
    · rw [dist_comm]; exact h i hi
  have g : Continuous fun q : ℝ => step j q := by
    refine continuous_pi fun i => ?_
    unfold step; split_ifs <;> fun_prop
  have k : closure (Ioo (0:ℝ) 1) ⊆ (fun q : ℝ => step j q) ⁻¹' closure M := closure_minimal inner (isClosed_closure.preimage g)
  rw [closure_Ioo (by norm_num)] at k
  exact k hq

/-- The lowest sum of squares over the members and their limits. -/
lemma lowest (hM : Spans M) (hne : M.Nonempty) : ∃ v ∈ closure M, ∀ v' ∈ closure M, squares w p v ≤ squares w p v' := by
  have b : Bornology.IsBounded M := (Metric.isBounded_Icc (0 : Fin n → ℝ) 1).subset fun v hv => ⟨fun i => (hM.inside v hv i).1.le, fun i => (hM.inside v hv i).2.le⟩
  exact b.isCompact_closure.exists_isMinOn hne.closure (squares_continuous w p).continuousOn

/-- **Lemma C** of other_measures.rst. There is a best answer if and only if some member is no worse than every flat law and every step. -/
theorem squares_best_iff (hM : Spans M) :
    HasBest M w p ↔ ∃ v ∈ M, (∀ c ∈ Icc (0:ℝ) 1, squares w p v ≤ squares w p fun _ => c) ∧ ∀ j, ∀ q ∈ Icc (0:ℝ) 1, squares w p v ≤ squares w p (step j q) := by
  constructor
  · rintro ⟨v, hv, h⟩
    have k : closure M ⊆ {v' | squares w p v ≤ squares w p v'} := closure_minimal h (isClosed_le continuous_const (squares_continuous w p))
    exact ⟨v, hv, fun c hc => k (flat_in hM hc), fun j q hq => k (step_in hM j hq)⟩
  · rintro ⟨v, hv, h1, h2⟩
    obtain ⟨m, hm, low⟩ := lowest (w := w) (p := p) hM ⟨v, hv⟩
    have all := fun v' h' => low v' (subset_closure h')
    rcases hM.ends m hm with h | ⟨c, hc, rfl⟩ | ⟨j, q, hq, rfl⟩
    · exact ⟨m, h, all⟩
    · exact ⟨v, hv, fun v' h' => (h1 c hc).trans (all v' h')⟩
    · exact ⟨v, hv, fun v' h' => (h2 j q hq).trans (all v' h')⟩

/-! ## The flat laws -/

/-- The weighted mean of the plotted chances. -/
noncomputable def mean (w p : Fin n → ℝ) : ℝ := (∑ i, w i * p i) / ∑ i, w i

lemma heavy_sum (hw : ∀ i, 0 < w i) (i : Fin n) : 0 < ∑ i, w i := sum_pos (fun i _ => hw i) ⟨i, Finset.mem_univ i⟩

lemma about_mean (hw : ∀ i, 0 < w i) (i : Fin n) : ∑ i, w i * (p i - mean w p) = 0 := by
  have := heavy_sum hw i
  simp only [mul_sub, sum_sub_distrib, ← sum_mul]
  unfold mean; field_simp; ring

/-- The weighted Lemma A. -/
lemma turn_pos (hP : Plotted w p) {i₀ i₁ : Fin n} (hne : p i₀ ≠ p i₁) {d : Fin n → ℝ} (hd : StrictMono d) : 0 < ∑ i, w i * (p i - mean w p) * d i := by
  have W := heavy_sum hP.heavy i₀
  have e : ∑ i, ∑ j, w i * w j * ((d i - d j) * (p i - p j)) = 2 * (∑ i, w i) * ∑ i, w i * (p i - mean w p) * d i := by
    have a : ∀ i j, w i * w j * ((d i - d j) * (p i - p j)) = w i * p i * d i * w j - w i * p i * (w j * d j) - w i * d i * (w j * p j) + w i * (w j * p j * d j) := fun i j => by ring
    simp only [a, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul]
    have b : ∑ i, w i * (p i - mean w p) * d i = ∑ i, w i * p i * d i - mean w p * ∑ i, w i * d i := by
      rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
    rw [b]; unfold mean; field_simp; ring
  have nn : ∀ i j, 0 ≤ w i * w j * ((d i - d j) * (p i - p j)) := fun i j => by
    refine mul_nonneg (mul_pos (hP.heavy i) (hP.heavy j)).le ?_
    rcases le_total i j with h | h
    · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.2 (hd.monotone h)) (sub_nonpos.2 (hP.rises h))
    · exact mul_nonneg (sub_nonneg.2 (hd.monotone h)) (sub_nonneg.2 (hP.rises h))
  have one : 0 < w i₀ * w i₁ * ((d i₀ - d i₁) * (p i₀ - p i₁)) := by
    refine (nn i₀ i₁).lt_of_ne' (mul_ne_zero (mul_pos (hP.heavy _) (hP.heavy _)).ne' (mul_ne_zero (sub_ne_zero.2 (hd.injective.ne ?_)) (sub_ne_zero.2 hne)))
    rintro rfl; exact hne rfl
  have tot : 0 < ∑ i, ∑ j, w i * w j * ((d i - d j) * (p i - p j)) :=
    one.trans_le ((single_le_sum (f := fun j => w i₀ * w j * ((d i₀ - d j) * (p i₀ - p j))) (fun j _ => nn i₀ j) (Finset.mem_univ i₁)).trans
      (single_le_sum (f := fun i => ∑ j, w i * w j * ((d i - d j) * (p i - p j))) (fun i _ => sum_nonneg fun j _ => nn i j) (Finset.mem_univ i₀)))
  rw [e] at tot
  exact pos_of_mul_pos_right tot (by positivity)

/-- No flat law is better than the one with the mean chance. -/
lemma flat_best (hP : Plotted w p) (i : Fin n) (c : ℝ) : (squares w p fun _ => mean w p) ≤ squares w p fun _ => c := by
  have a := about_mean (p := p) hP.heavy i
  have e : (squares w p fun _ => c) = (squares w p fun _ => mean w p) + (∑ i, w i) * (c - mean w p) ^ 2 - 2 * (c - mean w p) * ∑ i, w i * (p i - mean w p) := by
    unfold squares
    rw [sum_mul, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [e, a]
  have := mul_nonneg (heavy_sum hP.heavy i).le (sq_nonneg (c - mean w p))
  linarith

/-- If the plotted chances are not all the same, some member is better than every flat law. -/
lemma beats_flat (hM : Spans M) (hP : Plotted w p) {i₀ i₁ : Fin n} (hne : p i₀ ≠ p i₁) : ∃ v ∈ M, ∀ c, squares w p v < squares w p fun _ => c := by
  have W := heavy_sum hP.heavy i₀
  have some : ∃ i, 0 < p i := by
    by_contra h
    push Not at h
    exact hne ((le_antisymm (h _) (hP.low _)).trans (le_antisymm (h _) (hP.low _)).symm)
  obtain ⟨i, hi⟩ := some
  have hc : mean w p ∈ Ioo (0:ℝ) 1 := by
    refine ⟨div_pos (sum_pos' (fun i _ => mul_nonneg (hP.heavy i).le (hP.low i)) ⟨i, Finset.mem_univ i, mul_pos (hP.heavy i) hi⟩) W, ?_⟩
    rw [mean, div_lt_one W]
    exact sum_lt_sum_of_nonempty ⟨i, Finset.mem_univ i⟩ fun i _ => mul_lt_of_lt_one_right (hP.heavy i) (hP.high i)
  obtain ⟨path, d, hd, inM, p0, der⟩ := hM.near_flat _ hc
  have D : HasDerivWithinAt (fun b => squares w p (path b)) (-(2 * ∑ i, w i * (p i - mean w p) * d i)) (Ioi 0) 0 := by
    have k : HasDerivWithinAt (fun b => ∑ i, w i * (path b i - p i) ^ 2) (∑ i, w i * (2 * (path 0 i - p i) * d i)) (Ioi 0) 0 :=
      HasDerivWithinAt.fun_sum fun i _ => ((((der i).sub_const (p i)).pow 2).const_mul (w i)).congr_deriv (by push_cast; ring)
    refine k.congr_deriv ?_
    rw [p0, mul_sum, ← sum_neg_distrib]
    exact sum_congr rfl fun i _ => by ring
  have neg := turn_pos hP hne hd
  have ev := (hasDerivWithinAt_iff_tendsto_slope' (by simp : (0:ℝ) ∉ Ioi 0)).1 D |>.eventually_lt_const (show -(2 * ∑ i, w i * (p i - mean w p) * d i) < 0 by linarith)
  obtain ⟨b, hb, hs, b0⟩ := (inM.and (ev.and self_mem_nhdsWithin)).exists
  refine ⟨path b, hb, fun c => lt_of_lt_of_le ?_ (flat_best hP i c)⟩
  rw [slope_def_field, sub_zero, div_neg_iff] at hs
  have b0' : 0 < b := b0
  rcases hs with h | h
  · linarith [h.2]
  · rw [p0] at h; linarith [h.1]

/-! ## The steps -/

/-- What the age `i` adds, for a member with the plotted chance at `j`, over the step there. -/
noncomputable def gain (w p v : Fin n → ℝ) (j i : Fin n) : ℝ := if i < j then w i * (v i * (v i - 2 * p i)) else if i = j then 0 else w i * ((1 - v i) * ((1 - v i) - 2 * (1 - p i)))

lemma over_step (hP : Plotted w p) {j : Fin n} {v : Fin n → ℝ} (hv : v j = p j) (q : ℝ) : squares w p v ≤ squares w p (step j q) + ∑ i, gain w p v j i := by
  unfold squares
  rw [← sum_add_distrib]
  refine sum_le_sum fun i _ => ?_
  unfold step gain
  split_ifs with h1 h2
  · exact le_of_eq (by ring)
  · subst h2
    rw [hv, sub_self]
    have := mul_nonneg (hP.heavy i).le (sq_nonneg (q - p i))
    linarith
  · exact le_of_eq (by ring)

/-- A number above 0 and no more than each of these. -/
lemma small {f : Fin n → ℝ} (hf : ∀ i, 0 < f i) : ∃ ε > 0, ∀ i, ε ≤ f i := by
  rcases isEmpty_or_nonempty (Fin n) with h | h
  · exact ⟨1, one_pos, fun i => h.elim i⟩
  · obtain ⟨i, hi⟩ := Finite.exists_min f
    exact ⟨f i, hf i, hi⟩

lemma gain_after (hM : Spans M) (hP : Plotted w p) {v : Fin n → ℝ} (hv : v ∈ M) {i j : Fin n} (h : j < i) (hs : 1 - v i ≤ 1 - p i) : gain w p v j i < 0 := by
  have a := (hM.inside v hv i).2
  unfold gain
  rw [ite_eq_right h.not_gt, ite_eq_right h.ne']
  exact mul_neg_of_pos_of_neg (hP.heavy i) (mul_neg_of_pos_of_neg (by linarith) (by linarith))

/-- A step at an age whose plotted chance is above 0 is beaten, if that is so of an age before it too, or if it is the first age and not the only one. -/
lemma beats_step (hM : Spans M) (hP : Plotted w p) {j : Fin n} (hj : 0 < p j) (h : (∃ i < j, 0 < p i) ∨ (∀ i, j ≤ i) ∧ ∃ i, j < i) (q : ℝ) :
    ∃ v ∈ M, squares w p v < squares w p (step j q) := by
  have hj' : p j ∈ Ioo (0:ℝ) 1 := ⟨hj, hP.high j⟩
  obtain ⟨ε, e0, he⟩ := small (f := fun i => 1 - p i) fun i => sub_pos.2 (hP.high i)
  rcases h with ⟨k, hk, pk⟩ | ⟨first, k, hk⟩
  · have W := heavy_sum hP.heavy k
    have wk : w k ≤ ∑ i, w i := single_le_sum (f := w) (fun i _ => (hP.heavy i).le) (Finset.mem_univ k)
    have r0 : 0 < w k * p k / ∑ i, w i := div_pos (mul_pos (hP.heavy k) pk) W
    have r1 : w k * p k / ∑ i, w i ≤ p k := by rw [div_le_iff₀ W, mul_comm]; exact mul_le_mul_of_nonneg_left wk pk.le
    obtain ⟨v, hv, vj, near⟩ := hM.near_step j (p j) hj' _ (lt_min e0 r0)
    refine ⟨v, hv, (over_step hP vj q).trans_lt ?_⟩
    have ins := hM.inside v hv
    have vk := near k hk.ne
    rw [step_before hk, sub_zero, abs_of_pos (ins k).1, lt_min_iff] at vk
    have each : ∀ i, gain w p v j i ≤ w i * v k ^ 2 - if i = k then 2 * (w k * p k * v k) else 0 := fun i => by
      rcases lt_trichotomy i j with hi | hi | hi
      · have vi := near i hi.ne
        rw [step_before hi, sub_zero, abs_of_pos (ins i).1, lt_min_iff] at vi
        unfold gain
        rw [ite_eq_left hi]
        rcases lt_trichotomy i k with l | l | l
        · rw [ite_eq_right l.ne, sub_zero]
          refine mul_le_mul_of_nonneg_left ?_ (hP.heavy i).le
          have := hM.up v hv l
          nlinarith [(ins i).1, (ins k).1, mul_nonneg (ins i).1.le (hP.low i)]
        · subst l; rw [ite_eq_left rfl]; exact le_of_eq (by ring)
        · rw [ite_eq_right l.ne', sub_zero]
          have := hP.rises l.le
          refine (mul_nonpos_of_nonneg_of_nonpos (hP.heavy i).le (mul_nonpos_of_nonneg_of_nonpos (ins i).1.le (by linarith [vi.2]))).trans ?_
          exact mul_nonneg (hP.heavy i).le (sq_nonneg _)
      · subst hi
        rw [ite_eq_right hk.ne']
        simp only [gain, lt_self_iff_false, ite_false, ite_true, sub_zero]
        exact mul_nonneg (hP.heavy i).le (sq_nonneg _)
      · have vi := near i hi.ne'
        rw [step_after hi, abs_sub_comm, abs_of_pos (sub_pos.2 (ins i).2), lt_min_iff] at vi
        rw [ite_eq_right (hk.trans hi).ne', sub_zero]
        exact (gain_after hM hP hv hi (vi.1.le.trans (he i))).le.trans (mul_nonneg (hP.heavy i).le (sq_nonneg _))
    have tot := sum_le_sum fun i (_ : i ∈ Finset.univ) => each i
    rw [sum_sub_distrib, ← sum_mul, Finset.sum_ite_eq' Finset.univ k, ite_eq_left (Finset.mem_univ k)] at tot
    have l := (lt_div_iff₀ W).1 vk.2
    nlinarith [(ins k).1, mul_pos (ins k).1 (mul_pos (hP.heavy k) pk), mul_lt_mul_of_pos_left l (ins k).1]
  · obtain ⟨v, hv, vj, near⟩ := hM.near_step j (p j) hj' _ e0
    refine ⟨v, hv, (over_step hP vj q).trans_lt ?_⟩
    have ins := hM.inside v hv
    have each : ∀ i, j < i → gain w p v j i < 0 := fun i hi => by
      have vi := near i hi.ne'
      rw [step_after hi, abs_sub_comm, abs_of_pos (sub_pos.2 (ins i).2)] at vi
      exact gain_after hM hP hv hi (vi.le.trans (he i))
    have : ∑ i, gain w p v j i < 0 := by
      refine Finset.sum_neg' (fun i _ => ?_) ⟨k, Finset.mem_univ k, each k hk⟩
      rcases (first i).eq_or_lt with rfl | hi
      · simp [gain]
      · exact (each i hi).le
    linarith

/-! ## Theorem 16, for any such family -/

/-- If a member is no worse than each flat law, and one no worse than each step, there is a best answer. -/
lemma best_of (hM : Spans M) (hne : M.Nonempty) (h1 : ∀ c, ∃ v ∈ M, squares w p v ≤ squares w p fun _ => c) (h2 : ∀ j, ∀ q ∈ Icc (0:ℝ) 1, ∃ v ∈ M, squares w p v ≤ squares w p (step j q)) : HasBest M w p := by
  obtain ⟨m, hm, low⟩ := lowest (w := w) (p := p) hM hne
  have all := fun v' h' => low v' (subset_closure h')
  rcases hM.ends m hm with h | ⟨c, hc, rfl⟩ | ⟨j, q, hq, rfl⟩
  · exact ⟨m, h, all⟩
  · obtain ⟨v, hv, h⟩ := h1 c
    exact ⟨v, hv, fun v' h' => h.trans (all v' h')⟩
  · obtain ⟨v, hv, h⟩ := h2 j q hq
    exact ⟨v, hv, fun v' h' => h.trans (all v' h')⟩

lemma squares_nonneg (hP : Plotted w p) (v : Fin n → ℝ) : 0 ≤ squares w p v := sum_nonneg fun i _ => mul_nonneg (hP.heavy i).le (sq_nonneg _)

lemma squares_pos (hP : Plotted w p) {v : Fin n → ℝ} {i : Fin n} (h : v i ≠ p i) : 0 < squares w p v :=
  sum_pos' (fun i _ => mul_nonneg (hP.heavy i).le (sq_nonneg _)) ⟨i, Finset.mem_univ i, mul_pos (hP.heavy i) (by have := sub_ne_zero.2 h; positivity)⟩

/-- **Theorem 16, 1**: if all the plotted chances are the same there is no best answer. -/
theorem squares_all_same (hM : Spans M) (hP : Plotted w p) {i j : Fin n} (hij : i < j) (same : ∀ k, p k = p i) : ¬HasBest M w p := fun h => by
  obtain ⟨v, hv, h1, -⟩ := (squares_best_iff hM).1 h
  have z := h1 (p i) ⟨hP.low i, (hP.high i).le⟩
  have e : (squares w p fun _ => p i) = 0 := Finset.sum_eq_zero fun k _ => by rw [same k]; ring
  rw [e] at z
  have up := hM.up v hv hij
  rcases eq_or_ne (v i) (p i) with a | a
  · have b : v j ≠ p j := by rw [same j, ← a]; exact up.ne'
    exact absurd z (squares_pos hP b).not_ge
  · exact absurd z (squares_pos hP a).not_ge

/-- **Theorem 16, 2**: if they are not all the same, and the first is above 0, there is one. -/
theorem squares_first_above (hM : Spans M) (hP : Plotted w p) {i j : Fin n} (hij : p i ≠ p j) (pos : ∀ k, 0 < p k) : HasBest M w p := by
  obtain ⟨v, hv, hf⟩ := beats_flat hM hP hij
  refine best_of hM ⟨v, hv⟩ (fun c => ⟨v, hv, (hf c).le⟩) fun k q _ => ?_
  have h : (∃ i < k, 0 < p i) ∨ (∀ i, k ≤ i) ∧ ∃ i, k < i := by
    by_cases a : ∃ i, i < k
    · obtain ⟨i, hi⟩ := a; exact Or.inl ⟨i, hi, pos i⟩
    · push Not at a
      refine Or.inr ⟨a, ?_⟩
      by_contra b
      push Not at b
      have : ∀ i, i = k := fun i => le_antisymm (b i) (a i)
      exact hij (by rw [this i, this j])
  obtain ⟨u, hu, l⟩ := beats_step hM hP (pos k) h q
  exact ⟨u, hu, l.le⟩

/-- **Theorem 16, 3**: if only the last is above 0 there is none. -/
theorem squares_last_only (hM : Spans M) (hP : Plotted w p) {i l : Fin n} (hil : i < l) (last : ∀ k, k ≤ l) (zero : ∀ k < l, p k = 0) : ¬HasBest M w p := fun h => by
  obtain ⟨v, hv, -, h2⟩ := (squares_best_iff hM).1 h
  have z := h2 l (p l) ⟨hP.low l, (hP.high l).le⟩
  have e : squares w p (step l (p l)) = 0 := Finset.sum_eq_zero fun k _ => by
    rcases (last k).eq_or_lt with rfl | hk
    · rw [step_at]; ring
    · rw [step_before hk, zero k hk]; ring
  rw [e] at z
  exact absurd z (squares_pos hP (i := i) (by rw [zero i hil]; exact (hM.inside v hv i).1.ne')).not_ge

/-- The page's `S_j`: the sum of squares of the step at `j` with the plotted chance there. -/
noncomputable def stepSquares (w p : Fin n → ℝ) (j : Fin n) : ℝ := ∑ i, if j < i then w i * (1 - p i) ^ 2 else 0

lemma step_squares {j : Fin n} (zero : ∀ k < j, p k = 0) (q : ℝ) : squares w p (step j q) = stepSquares w p j + w j * (q - p j) ^ 2 := by
  have e : ∀ i, w i * (step j q i - p i) ^ 2 = (if j < i then w i * (1 - p i) ^ 2 else 0) + if i = j then w j * (q - p j) ^ 2 else 0 := fun i => by
    rcases lt_trichotomy i j with h | h | h
    · rw [step_before h, zero i h, ite_eq_right h.not_gt, ite_eq_right h.ne]; ring
    · subst h; simp [step_at]
    · rw [step_after h, ite_eq_left h, ite_eq_right h.ne', add_zero]
  unfold squares stepSquares
  simp only [e, sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- **Theorem 16, 4**, the rule: if the chances are 0 before the age `j` and not at it, and there are ages before it and after it, there is a best answer if and only if some member has a sum of squares of at
most `S_j`. -/
theorem squares_after_zeros (hM : Spans M) (hP : Plotted w p) {i j k : Fin n} (hij : i < j) (hjk : j < k) (zero : ∀ k < j, p k = 0) (pj : 0 < p j) :
    HasBest M w p ↔ ∃ v ∈ M, squares w p v ≤ stepSquares w p j := by
  constructor
  · intro h
    obtain ⟨v, hv, -, h2⟩ := (squares_best_iff hM).1 h
    refine ⟨v, hv, (h2 j (p j) ⟨hP.low j, (hP.high j).le⟩).trans (le_of_eq ?_)⟩
    rw [step_squares zero]; ring
  · rintro ⟨v, hv, h⟩
    obtain ⟨u, hu, hf⟩ := beats_flat hM hP (i₀ := i) (i₁ := j) (by rw [zero i hij]; exact pj.ne)
    refine best_of hM ⟨v, hv⟩ (fun c => ⟨u, hu, (hf c).le⟩) fun m q _ => ?_
    rcases lt_trichotomy m j with a | a | a
    · refine ⟨v, hv, h.trans (sum_le_sum fun i _ => ?_)⟩
      split_ifs with b
      · rw [step_after (a.trans b)]
      · exact mul_nonneg (hP.heavy i).le (sq_nonneg _)
    · subst a
      refine ⟨v, hv, h.trans ?_⟩
      rw [step_squares zero]
      exact le_add_of_nonneg_right (mul_nonneg (hP.heavy m).le (sq_nonneg _))
    · obtain ⟨u, hu, l⟩ := beats_step hM hP (pj.trans_le (hP.rises a.le)) (Or.inl ⟨j, a, pj⟩) q
      exact ⟨u, hu, l.le⟩

/-- What shows case 4: a member with the plotted chance at `j` that is so near 0 at the age `a` before it, and at the age `b` after it not so near 1, that the square of the first is small beside the second. -/
lemma beats_after_zeros (hM : Spans M) (hP : Plotted w p) {a j b : Fin n} (haj : a < j) (hjb : j < b) (next : ∀ i < j, i ≤ a) (zero : ∀ k < j, p k = 0) {v : Fin n → ℝ} (hv : v ∈ M) (vj : v j = p j)
    (hs : ∀ i, j < i → 1 - v i ≤ 1 - p i) (h : (∑ i, w i) * v a ^ 2 ≤ w b * (1 - p b) * (1 - v b)) : squares w p v ≤ stepSquares w p j := by
  have ins := hM.inside v hv
  have o := over_step hP vj (p j)
  rw [step_squares zero, sub_self] at o
  have each : ∀ i, gain w p v j i ≤ w i * v a ^ 2 - if i = b then w b * (1 - p b) * (1 - v b) else 0 := fun i => by
    have sq := mul_nonneg (hP.heavy i).le (sq_nonneg (v a))
    rcases lt_trichotomy i j with hi | hi | hi
    · rw [ite_eq_right (hi.trans hjb).ne, sub_zero]
      unfold gain
      rw [ite_eq_left hi, zero i hi]
      refine mul_le_mul_of_nonneg_left ?_ (hP.heavy i).le
      have := (hM.up v hv).monotone (next i hi)
      nlinarith [(ins i).1]
    · subst hi; rw [ite_eq_right hjb.ne]; simpa [gain] using sq
    · rcases eq_or_ne i b with e | e
      · subst e
        have s := hs i hi
        have v1 := sub_pos.2 (ins i).2
        unfold gain
        rw [ite_eq_left rfl, ite_eq_right hi.not_gt, ite_eq_right hi.ne']
        have := mul_nonneg (mul_nonneg (hP.heavy i).le v1.le) (sub_nonneg.2 s)
        nlinarith
      · rw [ite_eq_right e, sub_zero]
        exact (gain_after hM hP hv hi (hs i hi)).le.trans sq
  have tot := sum_le_sum fun i (_ : i ∈ Finset.univ) => each i
  rw [sum_sub_distrib, ← sum_mul, Finset.sum_ite_eq' Finset.univ b, ite_eq_left (Finset.mem_univ b)] at tot
  nlinarith

end Surpyval.OtherMeasuresSquares

#print axioms Surpyval.OtherMeasuresSquares.squares_best_iff
#print axioms Surpyval.OtherMeasuresSquares.squares_all_same
#print axioms Surpyval.OtherMeasuresSquares.squares_first_above
#print axioms Surpyval.OtherMeasuresSquares.squares_last_only
#print axioms Surpyval.OtherMeasuresSquares.squares_after_zeros
