import SurpyvalProofs.TruncatedRegressionsEveryLogistic
import SurpyvalProofs.TruncatedRegressionsEveryNormal
import SurpyvalProofs.TruncatedRegressionsCorners

/-!
# The corners are enough: the logistic and the normal law

Lemma 21 of `docs/proofs/truncated_regressions.rst` for the tail ways of the logistic law and the steep ways of the logistic and the normal law (`TruncatedRegressionsCornersPH.lean` has the ways of the smallest value's law).

* `tail_corners_enough`, `rule_corners_enough` (any law `F`), `logistic_rule_corners_enough`, `normal_rule_corners_enough`: a bound on the limits of the corners is a bound on those of all ways of the kind.
* `tail_corner_vectors`, `rule_corner_vectors`: how many independent equalities a corner has, and that it is given by them.
-/

open Real Set Filter Topology MeasureTheory Module

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- The rows' numbers, as linear maps of the coefficients. -/
noncomputable def lineDual (x : ι → Fin p → ℝ) (i : ι) : Dual ℝ (Fin p → ℝ) := dotProductBilin ℝ ℝ (x i)

omit [Fintype ι] in
lemma lineDual_apply (i : ι) (k : Fin p → ℝ) : lineDual x i k = x i ⬝ᵥ k := rfl

/-! ## Tail ways -/

/-- A corner of the tail ways. -/
def IsTailCorner (rows : ι → LineRow) (x : ι → Fin p → ℝ) (κ : Fin p → ℝ) : Prop := IsCorner (lineDual x) 0 {κ | IsTailWay rows x κ} κ

omit [Fintype ι] in
lemma tail_near {u u1 : Fin p → ℝ} (near : Nearer (lineDual x) 0 u u1) (i : ι) : x i ⬝ᵥ u1 = 0 ∨ 0 < (x i ⬝ᵥ u) * (x i ⬝ᵥ u1) := by simpa [lineDual_apply] using near i

omit [Fintype ι] in
lemma tail_closed : ∀ u ∈ {κ | IsTailWay rows x κ}, ∀ u1, Nearer (lineDual x) 0 u u1 → (∃ j, lineDual x j u1 ≠ 0) → u1 ∈ {κ | IsTailWay rows x κ} := by
  rintro u ⟨h1, -⟩ u1 near ⟨i0, h3⟩
  refine ⟨fun i => ⟨fun hl hs => ?_, fun ht he => ?_⟩, i0, h3⟩
  · rcases tail_near near i with h | h
    · exact h.le
    · by_contra hn; have := mul_nonpos_of_nonpos_of_nonneg ((h1 i).1 hl hs) (not_le.1 hn).le; linarith
  · rcases tail_near near i with h | h
    · exact h.ge
    · by_contra hn; have := mul_nonpos_of_nonneg_of_nonpos ((h1 i).2 ht he) (not_le.1 hn).le; linarith

/-- **Lemma 21** of truncated_regressions.rst, the tail ways of the logistic law: a bound on the limits of the corners, at one shape, is one on the limits of all tail ways. -/
theorem tail_corners_enough (hr : ∀ i, (rows i).Legal) {b c : ℝ} (hb : 0 < b) (hc : ∀ κ, IsTailCorner rows x κ → ∀ k, tailLimit rows x κ k b ≤ c) {κ : Fin p → ℝ} (hw : IsTailWay rows x κ) (k : Fin p → ℝ) :
    tailLimit rows x κ k b ≤ c := by
  refine corners_enough (a := lineDual x) (t := 0) (W := {κ | IsTailWay rows x κ}) (N := fun u1 => ∃ j, lineDual x j u1 ≠ 0) tail_closed (fun u hu v hv hm s _ s1 => cone_between hv.2 hm s1)
    (fun κ k => tailLimit rows x κ k b) (fun u hu u1 hu1 near c hc k => ?_) hc hw k
  have lim : Tendsto (fun T : ℝ => tailLimit rows x u1 (k + T • u) b) atTop (𝓝 (tailLimit rows x u k b)) := by
    unfold tailLimit
    refine tendsto_sum_fin fun i => ?_
    have e : ∀ T : ℝ, x i ⬝ᵥ (k + T • u) = x i ⬝ᵥ k + T * (x i ⬝ᵥ u) := fun T => by rw [dotProduct_add, dotProduct_smul, smul_eq_mul]
    simp only [e]
    rcases tail_near near i with h0 | h0
    · have e0 : ∀ m, tailTerm (rows i) m b (x i ⬝ᵥ u1) = rowTerm logisF logisDens (rows i) m b := fun m => by unfold tailTerm; rw [ite_eq_left h0]
      simp only [e0]
      obtain ⟨down, up⟩ := tail_both (U := (atTop : Filter ℝ)) (μ := fun T : ℝ => x i ⬝ᵥ k + T * (x i ⬝ᵥ u)) (b := fun _ => b) hb tendsto_const_nhds (hr i)
      rcases lt_trichotomy (x i ⬝ᵥ u) 0 with h | h | h
      · exact (down _ h (tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg h))).2 (fun ⟨a, c⟩ => absurd ((hu.1 i).2 a c) (not_le.2 h)) _
      · unfold tailTerm; rw [ite_eq_left h, h]; simp only [mul_zero, add_zero]; exact tendsto_const_nhds
      · exact (up _ h (tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const h))).2 (fun ⟨a, c⟩ => absurd ((hu.1 i).1 a c) (not_le.2 h)) _
    · have e0 : ∀ m m', tailTerm (rows i) m b (x i ⬝ᵥ u1) = tailTerm (rows i) m' b (x i ⬝ᵥ u) := fun m m' => by
        unfold tailTerm
        rcases mul_pos_iff.1 h0 with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · rw [ite_eq_right h2.ne', ite_eq_right h1.ne', ite_eq_right (not_lt.2 h2.le), ite_eq_right (not_lt.2 h1.le)]
        · rw [ite_eq_right h2.ne, ite_eq_right h1.ne, ite_eq_left h2, ite_eq_left h1]
      simp only [e0 _ (x i ⬝ᵥ k)]; exact tendsto_const_nhds
  exact le_of_tendsto' lim fun T => hc _

lemma line_dim : finrank ℝ (Fin p → ℝ) = p := finrank_fin_fun ℝ

/-- **Lemma 21** of truncated_regressions.rst: a corner of the tail ways has one independent covariate vector among its equalities less than there are coefficients, and is given by them but for its length and sign. -/
theorem tail_corner_vectors (hk : LawFullRank x) {κ : Fin p → ℝ} (hu : IsTailCorner rows x κ) :
    (∀ v, (∀ i, x i ⬝ᵥ κ = 0 → x i ⬝ᵥ v = 0) → ∃ c : ℝ, v = c • κ) ∧ finrank ℝ (Submodule.span ℝ (lineDual x '' {i | x i ⬝ᵥ κ = 0})) + 1 = p := by
  obtain ⟨h1, h2⟩ := corner_vectors_cone (a := lineDual x) tail_closed (fun u hu => hu.2) (fun d hd => hk d hd) hu
  rw [line_dim] at h2
  exact ⟨h1, h2⟩

/-! ## Steep ways -/

/-- The ends that a rule has to respect: `false` for the start of what is known, `true` for its end. (No row is an exact failure where this is used.) -/
def LineEnd (rows : ι → LineRow) : Type _ := {q : ι × Bool // if q.2 then (rows q.1).EndsInside else (rows q.1).StartsInside}

noncomputable def lineEndDual (rows : ι → LineRow) (x : ι → Fin p → ℝ) (q : LineEnd rows) : Dual ℝ (Fin p → ℝ) := lineDual x q.1.1
noncomputable def lineEndMark (rows : ι → LineRow) (q : LineEnd rows) : ℝ := if q.1.2 then endOf (rows q.1.1) else startOf (rows q.1.1)

/-- A corner of the rules. -/
def IsRuleCorner (rows : ι → LineRow) (x : ι → Fin p → ℝ) (γ : Fin p → ℝ) : Prop := IsCorner (lineEndDual rows x) (lineEndMark rows) {γ | RuleExplains rows x γ} γ

omit [Fintype ι] in
/-- A range that agrees with a time, by its ends as numbers. -/
lemma agrees_ends {row : LineRow} (hr : row.Legal) (hx : ¬Exact row) (t : ℝ) : Agrees row t ↔ (row.StartsInside → startOf row ≤ t) ∧ (row.EndsInside → t ≤ endOf row) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd ⟨y, rfl⟩ hx
  | within A B =>
    obtain ⟨-, h1, h2, h3⟩ := hr
    simp only at h1 h2 h3
    refine and_congr (imp_congr_right fun h => ?_) (imp_congr_right fun h => ?_)
    · have h : l < A := h
      show A ≤ (t : EReal) ↔ A.toReal ≤ t
      induction A with
      | bot => exact absurd h (not_lt.2 bot_le)
      | top => exact absurd h2 (not_lt.2 le_top)
      | coe a => simp
    · have h : B < r := h
      show (t : EReal) ≤ B ↔ t ≤ B.toReal
      induction B with
      | bot => exact absurd h2 (not_lt.2 bot_le)
      | top => exact absurd h (not_lt.2 le_top)
      | coe a => simp

lemma side_kept {x y t : ℝ} (h : y = t ∨ 0 < (x - t) * (y - t)) : (x ≤ t → y ≤ t) ∧ (t ≤ x → t ≤ y) := by
  rcases h with h | h
  · exact ⟨fun _ => h.le, fun _ => h.ge⟩
  · rcases mul_pos_iff.1 h with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact ⟨fun h => by linarith, fun _ => by linarith⟩
    · exact ⟨fun _ => by linarith, fun h => by linarith⟩

omit [Fintype ι] in
lemma line_end_near {u u1 : Fin p → ℝ} (near : Nearer (lineEndDual rows x) (lineEndMark rows) u u1) (i : ι) :
    ((rows i).StartsInside → x i ⬝ᵥ u1 = startOf (rows i) ∨ 0 < (x i ⬝ᵥ u - startOf (rows i)) * (x i ⬝ᵥ u1 - startOf (rows i))) ∧
      ((rows i).EndsInside → x i ⬝ᵥ u1 = endOf (rows i) ∨ 0 < (x i ⬝ᵥ u - endOf (rows i)) * (x i ⬝ᵥ u1 - endOf (rows i))) :=
  ⟨fun hs => near ⟨(i, false), hs⟩, fun hs => near ⟨(i, true), hs⟩⟩

omit [Fintype ι] in
lemma rule_closed (hr : ∀ i, (rows i).Legal) (hx : ∀ i, ¬Exact (rows i)) : ∀ u ∈ {γ | RuleExplains rows x γ}, ∀ u1, Nearer (lineEndDual rows x) (lineEndMark rows) u u1 → u1 ∈ {γ | RuleExplains rows x γ} := by
  intro u hu u1 near i
  obtain ⟨w1, w2⟩ := (agrees_ends (hr i) (hx i) _).1 (hu i)
  obtain ⟨n1, n2⟩ := line_end_near near i
  exact (agrees_ends (hr i) (hx i) _).2 ⟨fun hs => (side_kept (n1 hs)).2 (w1 hs), fun hs => (side_kept (n2 hs)).1 (w2 hs)⟩

open Classical in
omit [Fintype ι] in
/-- What a range adds to the limit of a rule, by its ends as numbers. -/
lemma steepTerm_ends (F : ℝ → ℝ) {row : LineRow} (hr : row.Legal) (hx : ¬Exact row) (t m : ℝ) :
    steepTerm F row t m = (if row.StartsInside ∧ startOf row = t then log (1 - F m) else 0) + if row.EndsInside ∧ endOf row = t then log (F m) else 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd ⟨y, rfl⟩ hx
  | within A B =>
    obtain ⟨-, h1, h2, h3⟩ := hr
    simp only at h1 h2 h3
    unfold steepTerm
    refine congrArg₂ (· + ·) (if_congr (and_congr_right fun h => ?_) rfl rfl) (if_congr (and_congr_right fun h => ?_) rfl rfl)
    · have h : l < A := h
      show A = (t : EReal) ↔ A.toReal = t
      induction A with
      | bot => exact absurd h (not_lt.2 bot_le)
      | top => exact absurd h2 (not_lt.2 le_top)
      | coe a => simp
    · have h : B < r := h
      show B = (t : EReal) ↔ B.toReal = t
      induction B with
      | bot => exact absurd h2 (not_lt.2 bot_le)
      | top => exact absurd h (not_lt.2 le_top)
      | coe a => simp

/-- **Lemma 21** of truncated_regressions.rst, the steep ways, for any law `F` that goes to 0 and to 1: a bound on the limits of the corners is one on the limits of all rules. -/
theorem rule_corners_enough {F : ℝ → ℝ} (h0 : Tendsto F atBot (𝓝 0)) (h1 : Tendsto F atTop (𝓝 1)) (hr : ∀ i, (rows i).Legal) (hx : ∀ i, ¬Exact (rows i)) {c : ℝ} (hc : ∀ γ, IsRuleCorner rows x γ → ∀ k, steepLimit F rows x γ k ≤ c)
    {γ : Fin p → ℝ} (hw : RuleExplains rows x γ) (k : Fin p → ℝ) : steepLimit F rows x γ k ≤ c := by
  classical
  have : Finite (LineEnd rows) := Subtype.finite
  refine corners_enough (a := lineEndDual rows x) (t := lineEndMark rows) (W := {γ | RuleExplains rows x γ}) (N := fun _ => True) (fun u hu u1 near _ => rule_closed hr hx u hu u1 near) (fun _ _ _ _ _ _ _ _ => trivial)
    (fun γ k => steepLimit F rows x γ k) (fun u hu u1 hu1 near c hc k => ?_) hc hw k
  have lim : Tendsto (fun T : ℝ => steepLimit F rows x u1 (k + T • (u1 - u))) atTop (𝓝 (steepLimit F rows x u k)) := by
    unfold steepLimit
    refine tendsto_sum_fin fun i => ?_
    obtain ⟨w1, w2⟩ := (agrees_ends (hr i) (hx i) _).1 (hu i)
    obtain ⟨n1, n2⟩ := line_end_near near i
    have e : ∀ T : ℝ, x i ⬝ᵥ (k + T • (u1 - u)) = x i ⬝ᵥ k + T * (x i ⬝ᵥ u1 - x i ⬝ᵥ u) := fun T => by rw [dotProduct_add, dotProduct_smul, dotProduct_sub, smul_eq_mul]
    simp only [e, steepTerm_ends F (hr i) (hx i)]
    refine Tendsto.add ?_ ?_
    · by_cases hs : (rows i).StartsInside
      swap
      · simp only [hs, false_and, ite_false]; exact tendsto_const_nhds
      simp only [hs, true_and]
      rcases n1 hs with q | q
      · simp only [ite_eq_left q.symm]
        by_cases g : startOf (rows i) = x i ⬝ᵥ u
        · rw [ite_eq_left g, q, g]; simp only [sub_self, mul_zero, add_zero]; exact tendsto_const_nhds
        · rw [ite_eq_right g, q]
          have hd : startOf (rows i) - x i ⬝ᵥ u < 0 := sub_neg.2 (lt_of_le_of_ne (w1 hs) g)
          have k1 := ((h0.comp (tendsto_atBot_add_const_left atTop (x i ⬝ᵥ k) (tendsto_id.atTop_mul_const_of_neg hd))).const_sub 1).log (by norm_num)
          rw [sub_zero, log_one] at k1
          exact k1
      · have m1 : startOf (rows i) ≠ x i ⬝ᵥ u1 := fun h => by rw [h, sub_self, mul_zero] at q; exact lt_irrefl _ q
        have m0 : startOf (rows i) ≠ x i ⬝ᵥ u := fun h => by rw [h, sub_self, zero_mul] at q; exact lt_irrefl _ q
        simp only [ite_eq_right m1, ite_eq_right m0]; exact tendsto_const_nhds
    · by_cases hs : (rows i).EndsInside
      swap
      · simp only [hs, false_and, ite_false]; exact tendsto_const_nhds
      simp only [hs, true_and]
      rcases n2 hs with q | q
      · simp only [ite_eq_left q.symm]
        by_cases g : endOf (rows i) = x i ⬝ᵥ u
        · rw [ite_eq_left g, q, g]; simp only [sub_self, mul_zero, add_zero]; exact tendsto_const_nhds
        · rw [ite_eq_right g, q]
          have hd : 0 < endOf (rows i) - x i ⬝ᵥ u := sub_pos.2 (lt_of_le_of_ne (w2 hs) (Ne.symm g))
          have k1 := (h1.comp (tendsto_atTop_add_const_left atTop (x i ⬝ᵥ k) (tendsto_id.atTop_mul_const hd))).log one_ne_zero
          rw [log_one] at k1
          exact k1
      · have m1 : endOf (rows i) ≠ x i ⬝ᵥ u1 := fun h => by rw [h, sub_self, mul_zero] at q; exact lt_irrefl _ q
        have m0 : endOf (rows i) ≠ x i ⬝ᵥ u := fun h => by rw [h, sub_self, zero_mul] at q; exact lt_irrefl _ q
        simp only [ite_eq_right m1, ite_eq_right m0]; exact tendsto_const_nhds
  exact le_of_tendsto' lim fun T => hc _

/-- For the logistic law. -/
theorem logistic_rule_corners_enough (hr : ∀ i, (rows i).Legal) (hx : ∀ i, ¬Exact (rows i)) {c : ℝ} (hc : ∀ γ, IsRuleCorner rows x γ → ∀ k, steepLimit logisF rows x γ k ≤ c) {γ : Fin p → ℝ} (hw : RuleExplains rows x γ) (k : Fin p → ℝ) :
    steepLimit logisF rows x γ k ≤ c := rule_corners_enough logis_tame.low logis_tame.high hr hx hc hw k

/-- For the normal law. -/
theorem normal_rule_corners_enough (hr : ∀ i, (rows i).Legal) (hx : ∀ i, ¬Exact (rows i)) {c : ℝ} (hc : ∀ γ, IsRuleCorner rows x γ → ∀ k, steepLimit normF rows x γ k ≤ c) {γ : Fin p → ℝ} (hw : RuleExplains rows x γ) (k : Fin p → ℝ) :
    steepLimit normF rows x γ k ≤ c := rule_corners_enough norm_tame.low norm_tame.high hr hx hc hw k

omit [Fintype ι] in
/-- **Lemma 21** of truncated_regressions.rst: a corner of the steep ways has as many independent covariate vectors among its equalities as there are coefficients, and is given by them. (Every row says something: a range that is its whole
window is left out.) -/
theorem rule_corner_vectors [Finite ι] (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hx : ∀ i, ¬Exact (rows i)) (hk : LawFullRank x) {γ : Fin p → ℝ} (hu : IsRuleCorner rows x γ) :
    (∀ v, (∀ q : LineEnd rows, x q.1.1 ⬝ᵥ γ = lineEndMark rows q → x q.1.1 ⬝ᵥ v = lineEndMark rows q) → v = γ) ∧
      finrank ℝ (Submodule.span ℝ (lineEndDual rows x '' {q | x q.1.1 ⬝ᵥ γ = lineEndMark rows q})) = p := by
  have : Finite (LineEnd rows) := Subtype.finite
  obtain ⟨h1, h2⟩ := corner_vectors (a := lineEndDual rows x) (rule_closed hr hx) (fun d hd => hk d fun i => by
    have : (rows i).StartsInside ∨ (rows i).EndsInside := by
      have hs := hsay i
      have hn := hx i
      generalize rows i = row at hs hn
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | «at» y => exact absurd ⟨y, rfl⟩ hn
      | within A B => exact hs
    rcases this with h | h
    · exact hd ⟨(i, false), h⟩
    · exact hd ⟨(i, true), h⟩) hu
  rw [line_dim] at h2
  exact ⟨h1, h2⟩

#print axioms tail_corners_enough
#print axioms tail_corner_vectors
#print axioms logistic_rule_corners_enough
#print axioms normal_rule_corners_enough
#print axioms rule_corner_vectors

end Surpyval.TruncatedRegressions
