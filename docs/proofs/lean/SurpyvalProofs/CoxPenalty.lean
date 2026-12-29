import SurpyvalProofs.CoxRows

/-!
# The penalised fits

`docs/proofs/cox.rst`, Theorem 6: when `ℓ - P` has a highest point, and when only one, for a penalty that is part lasso and
part ridge, by columns or by groups of columns; and an example of more than one with the lasso alone.
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExact Surpyval.CoxRows

namespace Surpyval.CoxPenalty

variable {p : ℕ} {G : Type*} [Fintype G] [DecidableEq G]

/-- the length of the coefficients of a group -/
noncomputable def len (grp : Fin p → G) (g : G) (b : Fin p → ℝ) : ℝ := √(∑ j with grp j = g, b j ^ 2)

/-- The penalty by groups: `∑_g κ_g (α m_g |b_g| + (1 - α) |b_g|² / 2)`, `|b_g|` the length, `m_g > 0` (the fit's is the root of
the number of columns). With each column its own group and `m = 1` it is the penalty by columns, `penalty_columns`. -/
noncomputable def penalty (grp : Fin p → G) (kap m : G → ℝ) (al : ℝ) (b : Fin p → ℝ) : ℝ :=
  ∑ g, kap g * (al * (m g * len grp g b) + (1 - al) * (∑ j with grp j = g, b j ^ 2) / 2)

omit [Fintype G] [DecidableEq G] in
/-- The penalty by columns, `∑_j κ_j (α |b_j| + (1 - α) b_j² / 2)`. -/
theorem penalty_columns (kap : Fin p → ℝ) (al : ℝ) (b : Fin p → ℝ) :
    penalty id kap (fun _ => 1) al b = ∑ j, kap j * (al * |b j| + (1 - al) * b j ^ 2 / 2) := by
  refine Finset.sum_congr rfl fun j _ => ?_
  have h : (Finset.univ.filter fun i : Fin p => id i = j) = {j} := by ext; simp
  rw [len, h, Finset.sum_singleton, sqrt_sq_eq_abs, one_mul]

/-- The free directions, that move free columns only: those of a group without a penalty. -/
def Free (grp : Fin p → G) (kap : G → ℝ) (d : Fin p → ℝ) : Prop := ∀ j, kap (grp j) ≠ 0 → d j = 0

section facts
variable {grp : Fin p → G} {kap m : G → ℝ} {al : ℝ}

omit [Fintype G] in
lemma len_eq (g : G) (b : Fin p → ℝ) : len grp g b = ‖WithLp.toLp 2 fun j => if grp j = g then b j else 0‖ := by
  rw [EuclideanSpace.norm_eq, len, Finset.sum_filter]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs with h <;> simp [h]

omit [Fintype G] in
lemma len_nonneg (g : G) (b : Fin p → ℝ) : 0 ≤ len grp g b := sqrt_nonneg _

omit [Fintype G] in
lemma len_sq (g : G) (b : Fin p → ℝ) : len grp g b ^ 2 = ∑ j with grp j = g, b j ^ 2 :=
  sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)

omit [Fintype G] in
lemma len_mid (g : G) (x y : Fin p → ℝ) : len grp g ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) ≤ (len grp g x + len grp g y) / 2 := by
  have h : (WithLp.toLp 2 fun j => if grp j = g then ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) j else 0) =
      (1 / 2 : ℝ) • (WithLp.toLp 2 fun j => if grp j = g then x j else 0) +
        (1 / 2 : ℝ) • (WithLp.toLp 2 fun j => if grp j = g then y j else 0 : EuclideanSpace ℝ (Fin p)) := by
    ext j; simp only [PiLp.add_apply, PiLp.smul_apply]; split_ifs <;> simp
  rw [len_eq, len_eq, len_eq, h]
  refine (norm_add_le _ _).trans (le_of_eq ?_)
  rw [norm_smul, norm_smul, norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2)]; ring

omit [Fintype G] in
lemma len_smul (g : G) (t : ℝ) (b : Fin p → ℝ) : len grp g (t • b) = |t| * len grp g b := by
  rw [len, len, ← sqrt_sq_eq_abs, ← sqrt_mul (sq_nonneg t), Finset.mul_sum]
  congr 1; exact Finset.sum_congr rfl fun j _ => by simp [mul_pow]

omit [Fintype G] in
/-- a convex combination of the lengths is at least the length there -/
lemma len_convex (g : G) (x y : Fin p → ℝ) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) :
    len grp g (a • x + b • y) ≤ a * len grp g x + b * len grp g y := by
  have h : (WithLp.toLp 2 fun j => if grp j = g then (a • x + b • y) j else 0) =
      a • (WithLp.toLp 2 fun j => if grp j = g then x j else 0) +
        b • (WithLp.toLp 2 fun j => if grp j = g then y j else 0 : EuclideanSpace ℝ (Fin p)) := by
    ext j; simp only [PiLp.add_apply, PiLp.smul_apply]; split_ifs <;> simp
  rw [len_eq, len_eq, len_eq, h]
  refine (norm_add_le _ _).trans (le_of_eq ?_)
  rw [norm_smul, norm_smul, norm_of_nonneg ha, norm_of_nonneg hb]

lemma penalty_cont : Continuous (penalty grp kap m al) := by
  unfold penalty len; fun_prop

variable (hk : ∀ g, 0 ≤ kap g) (hm : ∀ g, 0 < m g) (h0 : 0 ≤ al) (h1 : al ≤ 1)
include hk hm h0 h1

lemma penalty_convex : ConvexOn ℝ univ (penalty grp kap m al) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  rw [penalty, penalty, penalty, smul_eq_mul, smul_eq_mul, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun g _ => ?_
  have h2 := mul_le_mul_of_nonneg_left (len_convex (grp := grp) g x y ha hb) (mul_nonneg h0 (hm g).le)
  have h3 : ∑ j with grp j = g, (a • x + b • y) j ^ 2 ≤
      a * ∑ j with grp j = g, x j ^ 2 + b * ∑ j with grp j = g, y j ^ 2 := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    have : a * x j ^ 2 + b * y j ^ 2 - (a * x j + b * y j) ^ 2 = a * b * (x j - y j) ^ 2 := by
      obtain rfl : b = 1 - a := by linarith
      ring
    have h4 : 0 ≤ a * b * (x j - y j) ^ 2 := by positivity
    linarith
  have h5 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ (1 - al) / 2)
  have h6 := mul_le_mul_of_nonneg_left (add_le_add h2 h5) (hk g)
  calc _ = _ := by ring
    _ ≤ _ := h6
    _ = _ := by ring

omit h0 h1 hk hm in
/-- along a free direction the penalty does not move -/
lemma penalty_free {d : Fin p → ℝ} (hd : Free grp kap d) (y : Fin p → ℝ) :
    penalty grp kap m al (y + d) = penalty grp kap m al y := by
  refine Finset.sum_congr rfl fun g _ => ?_
  by_cases hg : kap g = 0
  · rw [hg, zero_mul, zero_mul]
  · have h2 : ∑ j with grp j = g, (y + d) j ^ 2 = ∑ j with grp j = g, y j ^ 2 :=
      Finset.sum_congr rfl fun j hj => by
        have h3 : d j = 0 := hd j (by rw [(Finset.mem_filter.mp hj).2]; exact hg)
        rw [Pi.add_apply, h3, add_zero]
    rw [len, len, h2]

omit h0 h1 in
/-- the group that a direction that is not free moves -/
lemma moved_group {d : Fin p → ℝ} (hd : ¬Free grp kap d) : ∃ g, 0 < kap g ∧ 0 < ∑ j with grp j = g, d j ^ 2 := by
  unfold Free at hd
  push Not at hd
  obtain ⟨j, hj, hne⟩ := hd
  refine ⟨grp j, lt_of_le_of_ne (hk _) (Ne.symm hj), ?_⟩
  exact Finset.sum_pos' (fun _ _ => sq_nonneg _) ⟨j, by simp, by positivity⟩

lemma penalty_nonneg (b : Fin p → ℝ) : 0 ≤ penalty grp kap m al b := Finset.sum_nonneg fun g _ => by
  have h2 := hk g; have h3 := (hm g).le; have h4 := len_nonneg (grp := grp) g b
  have h5 : 0 ≤ ∑ j with grp j = g, b j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have h6 : 0 ≤ 1 - al := by linarith
  positivity

/-- "Along a direction not in `F`, `P` grows at least as fast as a multiple of the distance." -/
lemma penalty_grows {d : Fin p → ℝ} (hd : ¬Free grp kap d) :
    ∃ c > 0, ∀ t : ℝ, 1 ≤ t → c * t ≤ penalty grp kap m al (t • d) := by
  obtain ⟨g, hg, hs⟩ := moved_group hk hm hd
  have hl : 0 < len grp g d := sqrt_pos.mpr hs
  have hmg := hm g
  refine ⟨kap g * (al * (m g * len grp g d) + (1 - al) * (∑ j with grp j = g, d j ^ 2) / 2), ?_, fun t ht => ?_⟩
  · refine mul_pos hg ?_
    rcases h0.eq_or_lt with rfl | ha
    · simpa using hs
    · have : 0 ≤ 1 - al := by linarith
      positivity
  · have hsq : ∑ j with grp j = g, (t • d) j ^ 2 = t ^ 2 * ∑ j with grp j = g, d j ^ 2 := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by simp [mul_pow]
    have h2 : kap g * (al * (m g * len grp g (t • d)) + (1 - al) * (∑ j with grp j = g, (t • d) j ^ 2) / 2) ≤
        penalty grp kap m al (t • d) := by
      refine Finset.single_le_sum (f := fun g => kap g * (al * (m g * len grp g (t • d)) +
        (1 - al) * (∑ j with grp j = g, (t • d) j ^ 2) / 2)) (fun g _ => ?_) (Finset.mem_univ g)
      have h2 := hk g; have h3 := (hm g).le; have h4 := len_nonneg (grp := grp) g (t • d)
      have h5 : 0 ≤ ∑ j with grp j = g, (t • d) j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
      have h6 : 0 ≤ 1 - al := by linarith
      positivity
    refine le_trans ?_ h2
    rw [hsq, len_smul, abs_of_nonneg (by linarith)]
    have h3 : t ≤ t ^ 2 := by nlinarith
    have h4 := mul_le_mul_of_nonneg_left h3 (mul_nonneg (by linarith : 0 ≤ (1 - al) / 2) hs.le)
    have h5 := mul_le_mul_of_nonneg_left (add_le_add_left h4 (al * (m g * (t * len grp g d)))) hg.le
    calc _ = _ := by ring
      _ ≤ _ := h5
      _ = _ := by ring

/-- with some ridge the penalty at the middle of two points is below its mean there, unless they differ by a free direction -/
lemma penalty_middle (h2 : al < 1) {x y : Fin p → ℝ} (hd : ¬Free grp kap (y - x)) :
    penalty grp kap m al ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) < (penalty grp kap m al x + penalty grp kap m al y) / 2 := by
  obtain ⟨g0, hg0, hs⟩ := moved_group hk hm hd
  have key : ∀ g, kap g * (al * (m g * len grp g ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y)) +
      (1 - al) * (∑ j with grp j = g, ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) j ^ 2) / 2) +
      kap g * (1 - al) / 8 * ∑ j with grp j = g, (y - x) j ^ 2 ≤
      (kap g * (al * (m g * len grp g x) + (1 - al) * (∑ j with grp j = g, x j ^ 2) / 2) +
        kap g * (al * (m g * len grp g y) + (1 - al) * (∑ j with grp j = g, y j ^ 2) / 2)) / 2 := fun g => by
    have h3 := mul_le_mul_of_nonneg_left (len_mid (grp := grp) g x y) (mul_nonneg (hk g) (mul_nonneg h0 (hm g).le))
    have h4 : ∑ j with grp j = g, ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) j ^ 2 =
        (∑ j with grp j = g, x j ^ 2 + ∑ j with grp j = g, y j ^ 2) / 2 - (∑ j with grp j = g, (y - x) j ^ 2) / 4 := by
      rw [← Finset.sum_add_distrib, Finset.sum_div, Finset.sum_div, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]; ring
    rw [h4]
    calc _ = kap g * (al * m g) * len grp g ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) +
          kap g * (1 - al) * (∑ j with grp j = g, x j ^ 2 + ∑ j with grp j = g, y j ^ 2) / 4 := by ring
      _ ≤ kap g * (al * m g) * ((len grp g x + len grp g y) / 2) +
          kap g * (1 - al) * (∑ j with grp j = g, x j ^ 2 + ∑ j with grp j = g, y j ^ 2) / 4 := by linarith
      _ = _ := by ring
  have hex : 0 < ∑ g, kap g * (1 - al) / 8 * ∑ j with grp j = g, (y - x) j ^ 2 := by
    refine Finset.sum_pos' (fun g _ => ?_) ⟨g0, Finset.mem_univ _, ?_⟩
    · have := hk g; have h6 : 0 ≤ 1 - al := by linarith
      have h5 : 0 ≤ ∑ j with grp j = g, (y - x) j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
      positivity
    · have h6 : 0 < 1 - al := by linarith
      positivity
  have h5 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => key g
  rw [Finset.sum_add_distrib, ← Finset.sum_div, Finset.sum_add_distrib] at h5
  unfold penalty; linarith

/-! ## Theorem 6 -/

variable {F : (Fin p → ℝ) → ℝ} {L : Submodule ℝ (Fin p → ℝ)} {N : Set (Fin p → ℝ)}

/-- for any term of events -/
lemma penalised_iff (h : Term F L N) : (∃ b, Best (fun y => F y - penalty grp kap m al y) b) ↔
    ∀ d, Free grp kap d → d ∈ N → d ∈ L := by
  constructor
  · rintro ⟨b, hb⟩ d hf hN
    by_contra hL
    have h2 := h.climbs hN hL b (zero_lt_one' ℝ)
    simp only [zero_smul, add_zero, one_smul] at h2
    have h3 := hb (b + d)
    simp only [penalty_free hf] at h3
    linarith
  · intro hall
    let W : Submodule ℝ (Fin p → ℝ) := {
      carrier := {d | d ∈ L ∧ Free grp kap d}
      add_mem' := fun ha hb => ⟨L.add_mem ha.1 hb.1, fun j hj => by rw [Pi.add_apply, ha.2 j hj, hb.2 j hj, add_zero]⟩
      zero_mem' := ⟨L.zero_mem, fun _ _ => rfl⟩
      smul_mem' := fun c d hd => ⟨L.smul_mem c hd.1, fun j hj => by rw [Pi.smul_apply, hd.2 j hj, smul_zero]⟩ }
    refine exists_highest (h.concave.sub (penalty_convex hk hm h0 h1)) (h.cont.sub penalty_cont) W
      (fun d hd x => by show _ - _ = _ - _; rw [h.stays d hd.1, penalty_free hd.2]) fun d hd => ?_
    by_cases hf : Free grp kap d
    · have hN : d ∉ N := fun hN => hd ⟨hall d hf hN, hf⟩
      have h2 : ∀ t : ℝ, penalty grp kap m al (0 + t • d) = penalty grp kap m al 0 := fun t =>
        penalty_free (fun j hj => by rw [Pi.smul_apply, hf j hj, smul_zero]) 0
      simp only [h2]
      exact tendsto_atBot_add_const_right _ _ (h.falls d hN 0)
    · obtain ⟨c, hc, hgrow⟩ := penalty_grows hk hm h0 h1 hf
      obtain ⟨C, hC⟩ := h.above
      refine tendsto_atBot_mono' atTop ?_ (tendsto_atBot_add_const_left atTop C
        (tendsto_id.atTop_mul_const_of_neg (neg_neg_of_pos hc)))
      filter_upwards [eventually_ge_atTop 1] with t ht
      have h2 := hgrow t ht
      have h3 := hC (0 + t • d)
      rw [zero_add] at h3 ⊢
      simp only [id]; linarith

lemma penalised_one (h : Term F L N) (hu : ∀ d ∈ L, d ≠ 0 → ¬Free grp kap d ∧ al < 1)
    {x y : Fin p → ℝ} (hx : Best (fun y => F y - penalty grp kap m al y) x)
    (hy : Best (fun y => F y - penalty grp kap m al y) y) : x = y := by
  by_contra hne
  have hd : y - x ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
  have he := le_antisymm (hx y) (hy x)
  have h2 := hx ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y)
  simp only at he h2
  have h3 : F ((1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y) ≥ (F x + F y) / 2 := by
    have := h.concave.2 (mem_univ x) (mem_univ y) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    simp only [smul_eq_mul] at this; linarith
  by_cases hL : y - x ∈ L
  · have h4 := penalty_middle hk hm h0 h1 (hu _ hL hd).2 (hu _ hL hd).1
    linarith
  · have h4 := (h.strict hL x).2 (mem_univ 0) (mem_univ 1) zero_ne_one (by norm_num : (0 : ℝ) < 1 / 2)
      (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
    have h5 : x + (1 / 2 * 0 + 1 / 2 * 1 : ℝ) • (y - x) = (1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y := by
      ext j; simp only [Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]; ring
    simp only [zero_smul, add_zero, one_smul, add_sub_cancel, smul_eq_mul, h5] at h4
    have h6 := (penalty_convex (grp := grp) hk hm h0 h1).2 (mem_univ x) (mem_univ y) (by norm_num : (0 : ℝ) ≤ 1 / 2)
      (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    simp only [smul_eq_mul] at h6
    linarith

end facts

section rows
variable {ι σ : Type*} [DecidableEq ι] [Fintype ι] {r : Rows ι σ p} {w : ι → ℝ} (ties : Ties)
  {grp : Fin p → G} {kap m : G → ℝ} {al : ℝ}

/-- `ℓ - P` -/
noncomputable def penalised (r : Rows ι σ p) (ties : Ties) (w : ι → ℝ) (grp : Fin p → G) (kap m : G → ℝ) (al : ℝ)
    (b : Fin p → ℝ) : ℝ := r.logLik ties w b - penalty grp kap m al b

/-- **Theorem 6** of cox.rst, existence: `ℓ - P` has a best answer exactly if every free direction that never falls is level. -/
theorem penalised_some (hw : ∀ i, 0 < w i) (hk : ∀ g, 0 ≤ kap g) (hm : ∀ g, 0 < m g) (h0 : 0 ≤ al) (h1 : al ≤ 1) :
    (∃ b, Best (penalised r ties w grp kap m al) b) ↔
      ∀ d, Free grp kap d → NeverFalls ties r.event r.z d → Level ties r.event r.z d := by
  have h := penalised_iff (grp := grp) hk hm h0 h1 (Rows.is_term (r := r) ties hw)
  simp only [level_iff] at h
  exact h

/-- **Theorem 6** of cox.rst: "So there always is one where every column is penalised." -/
theorem penalised_every_column (hw : ∀ i, 0 < w i) (hk : ∀ g, 0 < kap g) (hm : ∀ g, 0 < m g) (h0 : 0 ≤ al) (h1 : al ≤ 1) :
    ∃ b, Best (penalised r ties w grp kap m al) b := by
  refine (penalised_some ties hw (fun g => (hk g).le) hm h0 h1).mpr fun d hd _ => ?_
  have : d = 0 := funext fun j => hd j (hk _).ne'
  subst this
  rw [← level_iff]; exact Submodule.zero_mem _

/-- **Theorem 6** of cox.rst, one best answer: with some ridge there is at most one if only 0 is free and level, and with any
`α`, the lasso alone (`α = 1`) with it, if only 0 is level. -/
theorem penalised_unique (hw : ∀ i, 0 < w i) (hk : ∀ g, 0 ≤ kap g) (hm : ∀ g, 0 < m g) (h0 : 0 ≤ al) (h1 : al ≤ 1)
    (h : (al < 1 ∧ ∀ d, Free grp kap d → Level ties r.event r.z d → d = 0) ∨ ∀ d, Level ties r.event r.z d → d = 0)
    (hex : ∃ b, Best (penalised r ties w grp kap m al) b) : ∃! b, Best (penalised r ties w grp kap m al) b := by
  obtain ⟨b, hb⟩ := hex
  refine ⟨b, hb, fun y hy => ?_⟩
  refine penalised_one hk hm h0 h1 (Rows.is_term (r := r) ties hw) (fun d hd hne => ?_) hy hb
  rw [level_iff] at hd
  rcases h with ⟨ha, h⟩ | h
  · exact ⟨fun hf => hne (h d hf hd), ha⟩
  · exact absurd (h d hd) hne

end rows

/-! ## An example of more than one -/

section twice
variable {ι σ : Type*} [DecidableEq ι] [Fintype ι] {r : Rows ι σ 2} {w : ι → ℝ} (ties : Ties) {kap : ℝ}

/-- the likelihood sees the sum of the two coefficients only -/
lemma twice_sum (hw : ∀ i, 0 < w i) (hz : ∀ i, r.z i 0 = r.z i 1) {b b' : Fin 2 → ℝ} (h : b 0 + b 1 = b' 0 + b' 1) :
    r.logLik ties w b = r.logLik ties w b' := by
  have h1 : Level ties r.event r.z (b - b') := fun g => by
    have h2 : ∀ i, r.z i ⬝ᵥ (b - b') = 0 := fun i => by
      simp only [dotProduct, Fin.sum_univ_two, Pi.sub_apply, hz]
      have : r.z i 1 * (b 0 - b' 0) + r.z i 1 * (b 1 - b' 1) = r.z i 1 * (b 0 + b 1 - (b' 0 + b' 1)) := by ring
      rw [this, h]; ring
    cases ties <;> simp [LevelAt, h2]
  have h2 := (Rows.is_term (r := r) ties hw).stays (b - b') (level_iff.mpr h1) b'
  rwa [add_sub_cancel] at h2

/-- "An example of more than one" of cox.rst: a covariate given twice, with the lasso alone. Where the sum of the two
coefficients of a best answer is `s > 0`, every `(b1, s - b1)` with `0 ≤ b1 ≤ s` is best. -/
theorem penalised_twice (hw : ∀ i, 0 < w i) (hz : ∀ i, r.z i 0 = r.z i 1) (hk : 0 ≤ kap) {b : Fin 2 → ℝ}
    (hb : Best (penalised r ties w id (fun _ : Fin 2 => kap) (fun _ => 1) 1) b) {b1 : ℝ} (h0 : 0 ≤ b1) (h1 : b1 ≤ b 0 + b 1) :
    Best (penalised r ties w id (fun _ : Fin 2 => kap) (fun _ => 1) 1) ![b1, b 0 + b 1 - b1] := by
  have h2 : r.logLik ties w ![b1, b 0 + b 1 - b1] = r.logLik ties w b := twice_sum ties hw hz (by simp)
  intro y
  refine (hb y).trans ?_
  simp only [penalised, penalty_columns, Fin.sum_univ_two, h2, cons_val_zero, cons_val_one]
  rw [abs_of_nonneg h0, abs_of_nonneg (sub_nonneg.mpr h1)]
  have h3 := mul_le_mul_of_nonneg_left (add_le_add (le_abs_self (b 0)) (le_abs_self (b 1))) hk
  linarith

/-- "With any ridge the two are equal." -/
theorem penalised_twice_ridge (hw : ∀ i, 0 < w i) (hz : ∀ i, r.z i 0 = r.z i 1) (hk : 0 < kap) {al : ℝ} (h0 : 0 ≤ al)
    (h1 : al < 1) {b : Fin 2 → ℝ} (hb : Best (penalised r ties w id (fun _ : Fin 2 => kap) (fun _ => 1) al) b) : b 0 = b 1 := by
  have h2 : Best (penalised r ties w id (fun _ : Fin 2 => kap) (fun _ => 1) al) ![b 1, b 0] := fun y => by
    refine (hb y).trans (le_of_eq ?_)
    simp only [penalised, penalty_columns, Fin.sum_univ_two, cons_val_zero, cons_val_one]
    rw [twice_sum ties hw hz (b := b) (b' := ![b 1, b 0]) (by simp [add_comm])]; ring
  have h3 := penalised_unique ties hw (fun _ => hk.le) (fun _ => one_pos) h0 h1.le
    (Or.inl ⟨h1, fun d hd _ => funext fun j => hd j hk.ne'⟩) ⟨b, hb⟩
  have h4 := congrFun (h3.unique hb h2) 0
  simpa using h4

/-- Two units with the covariate 1 and 0, given twice; the first fails at 1, the second at 2. -/
def twoUnitsTwice : Rows (Fin 2) Unit 2 where
  z i := ![![1, 1], ![0, 0]] i
  stratum _ := ()
  start _ := 0
  age := ![1, 2]
  failed _ := True
  legal i := by fin_cases i <;> norm_num

/-- the ages at which something fails -/
lemma twice_loglik (b : Fin 2 → ℝ) :
    twoUnitsTwice.logLik .breslow (fun _ => 1) b = (b 0 + b 1) - log (exp (b 0 + b 1) + 1) := by
  classical
  have he : twoUnitsTwice.events = {((), 1), ((), 2)} := by
    ext ⟨u, t⟩
    rw [Rows.mem_events]
    simp [twoUnitsTwice, Fin.exists_fin_two, eq_comm]
  have g1 : ((), (1 : ℝ)) ∈ twoUnitsTwice.events := by rw [he]; simp
  have g2 : ((), (2 : ℝ)) ∈ twoUnitsTwice.events := by rw [he]; simp
  have hne : (⟨_, g1⟩ : twoUnitsTwice.events) ≠ ⟨_, g2⟩ := fun h => by
    have := congrArg (fun g : twoUnitsTwice.events => g.1.2) h
    norm_num at this
  have hall : (Finset.univ : Finset twoUnitsTwice.events) = {⟨_, g1⟩, ⟨_, g2⟩} := by
    ext ⟨g, hg⟩
    have h2 := hg
    rw [he] at h2
    simpa [Subtype.ext_iff] using h2
  have D1 : (twoUnitsTwice.event ⟨_, g1⟩).D = {0} := by
    ext i; rw [Rows.mem_D]; fin_cases i <;> simp [twoUnitsTwice]
  have R1 : (twoUnitsTwice.event ⟨_, g1⟩).R = {0, 1} := by
    ext i; rw [Rows.mem_R]; fin_cases i <;> simp [twoUnitsTwice]
  have D2 : (twoUnitsTwice.event ⟨_, g2⟩).D = {1} := by
    ext i; rw [Rows.mem_D]; fin_cases i <;> simp [twoUnitsTwice]
  have R2 : (twoUnitsTwice.event ⟨_, g2⟩).R = {1} := by
    ext i; rw [Rows.mem_R]; fin_cases i <;> simp [twoUnitsTwice]
  rw [Rows.logLik, hall, Finset.sum_pair hne]
  simp only [tieTerm, breslow, D1, D2, R1, R2, lp_apply]
  simp [twoUnitsTwice, dotProduct, Fin.sum_univ_two]

/-- **Theorem 6** of cox.rst, "there can be more if not": for these two units and the lasso alone with `κ = 1/4` the best answers
are not one: `(log 3, 0)` and `(0, log 3)` are two of them. -/
theorem penalised_more_than_one :
    Best (penalised twoUnitsTwice .breslow (fun _ => 1) id (fun _ : Fin 2 => 1 / 4) (fun _ => 1) 1) ![log 3, 0] ∧
    Best (penalised twoUnitsTwice .breslow (fun _ => 1) id (fun _ : Fin 2 => 1 / 4) (fun _ => 1) 1) ![0, log 3] := by
  have hl : 0 ≤ log 3 := log_nonneg (by norm_num)
  have hval : ∀ b : Fin 2 → ℝ, penalised twoUnitsTwice .breslow (fun _ => 1) id (fun _ : Fin 2 => 1 / 4) (fun _ => 1) 1 b =
      (b 0 + b 1) - log (exp (b 0 + b 1) + 1) - (|b 0| + |b 1|) / 4 := fun b => by
    rw [penalised, twice_loglik, penalty_columns, Fin.sum_univ_two]; ring
  have key : ∀ b : Fin 2 → ℝ, (b 0 + b 1) - log (exp (b 0 + b 1) + 1) - (|b 0| + |b 1|) / 4 ≤ log 3 - log 4 - log 3 / 4 := by
    intro b
    set s := b 0 + b 1 with hs
    have h1 : log (exp s + 1) = s + log (1 + exp (-s)) := by
      rw [show exp s + 1 = exp s * (1 + exp (-s)) by rw [mul_add, ← exp_add]; simp, log_mul (exp_pos _).ne' (by positivity), log_exp]
    have h2 := strictConcaveOn_log_Ioi.concaveOn.2 (show (4 / 3 : ℝ) ∈ Ioi 0 by norm_num)
      (show 4 * exp (-s) ∈ Ioi 0 by have := exp_pos (-s); simp only [mem_Ioi]; positivity)
      (by norm_num : (0 : ℝ) ≤ 3 / 4) (by norm_num : (0 : ℝ) ≤ 1 / 4) (by norm_num)
    simp only [smul_eq_mul] at h2
    rw [show 3 / 4 * (4 / 3) + 1 / 4 * (4 * exp (-s)) = 1 + exp (-s) by ring, log_mul (by norm_num) (exp_pos _).ne', log_exp,
      log_div (by norm_num) (by norm_num)] at h2
    have h3 := add_le_add (le_abs_self (b 0)) (le_abs_self (b 1))
    rw [h1]; linarith
  have h4 : log (exp (log 3) + 1) = log 4 := by rw [exp_log (by norm_num)]; norm_num
  constructor
  · intro y
    rw [hval, hval]
    simp only [cons_val_zero, cons_val_one, add_zero, abs_zero, abs_of_nonneg hl, h4]
    exact key y
  · intro y
    rw [hval, hval]
    simp only [cons_val_zero, cons_val_one, zero_add, abs_zero, abs_of_nonneg hl, h4]
    exact key y

end twice

end Surpyval.CoxPenalty

#print axioms Surpyval.CoxPenalty.penalty_columns
#print axioms Surpyval.CoxPenalty.penalised_some
#print axioms Surpyval.CoxPenalty.penalised_every_column
#print axioms Surpyval.CoxPenalty.penalised_unique
#print axioms Surpyval.CoxPenalty.penalised_twice
#print axioms Surpyval.CoxPenalty.penalised_twice_ridge
#print axioms Surpyval.CoxPenalty.penalised_more_than_one
