import SurpyvalProofs.TruncatedRegressionsWayRows
import SurpyvalProofs.EveryLimit

/-!
# Steep ways, for any of the laws

For Theorems 19 and 20 of `docs/proofs/truncated_regressions.rst`, case C: the shape grows without limit. If a rule explains every row the log-likelihood falls to minus infinity or tends to the limit
of a steep way (`steep_run`); if none does, some row falls at a rate (`no_rule_row`).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {X : Type*} {F g ψ : ℝ → ℝ}

lemma tendsto_sum_fin {ι : Type*} [Fintype ι] {U : Filter X} {f : ι → X → ℝ} {v : ι → ℝ} {n : ι → ℝ} (h : ∀ i, Tendsto (f i) U (𝓝 (v i))) :
    Tendsto (fun t => ∑ i, n i * f i t) U (𝓝 (∑ i, n i * v i)) := tendsto_finsetSum _ fun i _ => (h i).const_mul _

/-- If one part of a sum falls to minus infinity and the others stay below numbers, the sum falls. -/
lemma sum_falls {ι : Type*} [Fintype ι] {U : Filter X} {f : ι → X → ℝ} {n : ι → ℝ} (hn : ∀ i, 0 < n i) (h : ∀ i, ∃ C : ℝ, ∀ᶠ t in U, f i t ≤ C) {j : ι} (hj : Tendsto (f j) U atBot) :
    Tendsto (fun t => ∑ i, n i * f i t) U atBot := by
  classical
  choose C hC using h
  refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_right _ (∑ i ∈ Finset.univ.erase j, n i * C i) (hj.const_mul_atBot (hn j)))
  filter_upwards [eventually_all.2 hC] with t ht
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
  exact add_le_add le_rfl (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (ht i) (hn i).le)

lemma below_of_limit {U : Filter X} {f : X → ℝ} (h : (∃ v, Tendsto f U (𝓝 v)) ∨ Tendsto f U atBot) : ∃ C : ℝ, ∀ᶠ t in U, f t ≤ C := by
  rcases h with ⟨v, h⟩ | h
  · exact ⟨v + 1, h.eventually (ge_mem_nhds (lt_add_one v))⟩
  · exact ⟨0, h.eventually_le_atBot 0⟩

/-! ## The ways -/

open Classical in
/-- What a row adds to the limit of a steep way: `t` is the time that the rule gives it, `m` its predictor in the limit. -/
noncomputable def steepTerm (F : ℝ → ℝ) (row : LineRow) (t m : ℝ) : ℝ := match row.seen with
  | .at _ => 0
  | .within A B => (if row.l < A ∧ A = t then log (1 - F m) else 0) + (if B < row.r ∧ B = t then log (F m) else 0)

/-- The finite number of an end, 0 for none. -/
noncomputable def startOf (row : LineRow) : ℝ := match row.seen with | .at s => s | .within A _ => A.toReal
noncomputable def endOf (row : LineRow) : ℝ := match row.seen with | .at s => s | .within _ B => B.toReal

lemma start_real {row : LineRow} (hr : row.Legal) (h : row.StartsInside) : StartsAt row (startOf row) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => rfl
  | within A B =>
    have h1 : l < A := h
    have h2 : A < B := hr.2.2.1
    induction A with
    | bot => exact absurd h1 (not_lt.2 bot_le)
    | top => exact absurd h2 (not_lt.2 le_top)
    | coe a => simp [StartsAt, startOf]

lemma end_real {row : LineRow} (hr : row.Legal) (h : row.EndsInside) : EndsAt row (endOf row) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => rfl
  | within A B =>
    have h1 : B < r := h
    have h2 : A < B := hr.2.2.1
    induction B with
    | bot => exact absurd h2 (not_lt.2 bot_le)
    | top => exact absurd h1 (not_lt.2 le_top)
    | coe a => simp [EndsAt, endOf]

lemma agrees_iff {row : LineRow} (hr : row.Legal) (t : ℝ) : Agrees row t ↔ (row.StartsInside → startOf row ≤ t) ∧ (row.EndsInside → t ≤ endOf row) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => simp [Agrees, LineRow.StartsInside, LineRow.EndsInside, startOf, endOf]
  | within A B =>
    have h2 : A < B := hr.2.2.1
    refine and_congr (imp_congr_right fun h => ?_) (imp_congr_right fun h => ?_)
    · have := start_real hr h
      simp only [StartsAt] at this
      rw [← EReal.coe_le_coe_iff, ← this]
    · have := end_real hr h
      simp only [EndsAt] at this
      rw [← EReal.coe_le_coe_iff, ← this]

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- The limit of a steep way, the rule `γ`, at `k`. -/
noncomputable def steepLimit (F : ℝ → ℝ) (rows : ι → LineRow) (x : ι → Fin p → ℝ) (γ k : Fin p → ℝ) : ℝ := ∑ i, (rows i).n * steepTerm F (rows i) (x i ⬝ᵥ γ) (x i ⬝ᵥ k)

/-- **The limit of a steep way is reached** along `(k - b γ, b)`, `b → ∞`. -/
lemma steep_reached (h : Peaked F g ψ) (hr : ∀ i, (rows i).Legal) (hno : ∀ i, ¬Exact (rows i)) {γ : Fin p → ℝ} (hγ : RuleExplains rows x γ) (k : Fin p → ℝ) :
    Tendsto (fun b : ℝ => lawLik F g rows x (k - b • γ, b)) atTop (𝓝 (steepLimit F rows x γ k)) := by
  classical
  refine tendsto_sum_fin fun i => ?_
  have hri := hr i
  have hγi := hγ i
  have hni := hno i
  generalize rows i = row at hri hγi hni
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd ⟨y, rfl⟩ hni
  | within A B =>
    set t := x i ⬝ᵥ γ
    have line : ∀ (v b : ℝ), x i ⬝ᵥ (k - b • γ) + b * v = x i ⬝ᵥ k + b * (v - t) := fun v b => by rw [dotProduct_sub, dotProduct_smul, smul_eq_mul]; ring
    have lim : ∀ v : ℝ, Tendsto (fun b : ℝ => ((x i ⬝ᵥ (k - b • γ) + b * v : ℝ) : EReal)) atTop (𝓝 (if v = t then ((x i ⬝ᵥ k : ℝ) : EReal) else if v < t then ⊥ else ⊤)) := fun v => by
      simp only [line]
      split_ifs with h1 h2
      · rw [h1, sub_self]; simp only [mul_zero, add_zero]; exact tendsto_const_nhds
      · exact EReal.tendsto_coe_nhds_bot_iff.2 (tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg (sub_neg.2 h2)))
      · exact EReal.tendsto_coe_nhds_top_iff.2 (tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const (sub_pos.2 (lt_of_le_of_ne (not_lt.1 h2) (Ne.symm h1)))))
    obtain ⟨g1, g2⟩ := hγi
    simp only at g1 g2
    have key := (steep_row (U := atTop) (b := fun b => b) (μ := fun b => x i ⬝ᵥ (k - b • γ)) tendsto_id h hri
      (Zs := if A = t then ((x i ⬝ᵥ k : ℝ) : EReal) else if A < t then ⊥ else ⊤) (Ze := if B = t then ((x i ⬝ᵥ k : ℝ) : EReal) else if B < t then ⊥ else ⊤)
      (fun a ha _ => by have := lim a; rw [ha]; simpa only [EReal.coe_eq_coe_iff, EReal.coe_lt_coe_iff] using this)
      (fun a ha _ => by have := lim a; rw [ha]; simpa only [EReal.coe_eq_coe_iff, EReal.coe_lt_coe_iff] using this)).2 (by
        rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
        · rcases (g1 h1).eq_or_lt with e | e
          · rw [ite_eq_left e] at h2; exact EReal.coe_ne_top _ h2
          · rw [ite_eq_right e.ne, ite_eq_left e] at h2; exact bot_ne_top h2
        · rcases (g2 h1).eq_or_lt with e | e
          · rw [ite_eq_left e.symm] at h2; exact EReal.coe_ne_bot _ h2
          · rw [ite_eq_right e.ne', ite_eq_right (not_lt.2 e.le)] at h2; exact top_ne_bot h2)
    have e1 : (if l < A ∧ (if A = t then ((x i ⬝ᵥ k : ℝ) : EReal) else if A < t then ⊥ else ⊤) ≠ ⊥ then log (1 - F (if A = t then ((x i ⬝ᵥ k : ℝ) : EReal) else if A < t then ⊥ else ⊤).toReal) else 0) =
        if l < A ∧ A = t then log (1 - F (x i ⬝ᵥ k)) else 0 := by
      by_cases h1 : l < A
      · rcases (g1 h1).eq_or_lt with e | e
        · simp [e]
        · simp [h1, e.ne, e]
      · simp [h1]
    have e2 : (if B < r ∧ (if B = t then ((x i ⬝ᵥ k : ℝ) : EReal) else if B < t then ⊥ else ⊤) ≠ ⊤ then log (F (if B = t then ((x i ⬝ᵥ k : ℝ) : EReal) else if B < t then ⊥ else ⊤).toReal) else 0) =
        if B < r ∧ B = t then log (F (x i ⬝ᵥ k)) else 0 := by
      by_cases h1 : B < r
      · rcases (g2 h1).eq_or_lt with e | e
        · simp [e.symm]
        · simp [h1, e.ne', not_lt.2 e.le]
      · simp [h1]
    rw [e1, e2] at key
    exact key

/-! ## Case C -/

/-- The numbers `z` at a finite age, as linear functions of `(k, b)`. -/
noncomputable def zL (x : Fin p → ℝ) (v : ℝ) : (Fin p → ℝ) × ℝ →ₗ[ℝ] ℝ := (zAt x v).toLinearMap

@[simp] lemma zL_apply (x : Fin p → ℝ) (v : ℝ) (θ : (Fin p → ℝ) × ℝ) : zL x v θ = x ⬝ᵥ θ.1 + θ.2 * v := zAt_apply x v θ

/-- **Case C, a rule explains every row** and no row is an exact failure: along parameters with `b → ∞` the log-likelihood falls to minus infinity or tends to the limit of a steep way. -/
lemma steep_run (h : Peaked F g ψ) (hr : ∀ i, (rows i).Legal) (hno : ∀ i, ¬Exact (rows i)) {U : Ultrafilter X} {e : X → (Fin p → ℝ) × ℝ} (hb : Tendsto (fun t => (e t).2) U atTop) :
    Tendsto (fun t => lawLik F g rows x (e t)) U atBot ∨ ∃ γ k, RuleExplains rows x γ ∧ Tendsto (fun t => lawLik F g rows x (e t)) U (𝓝 (steepLimit F rows x γ k)) := by
  classical
  -- the numbers and their limits
  let a : ι ⊕ ι ⊕ Unit → ((Fin p → ℝ) × ℝ →ₗ[ℝ] ℝ) := fun j => match j with
    | .inl i => zL (x i) (startOf (rows i))
    | .inr (.inl i) => zL (x i) (endOf (rows i))
    | .inr (.inr _) => LinearMap.snd ℝ (Fin p → ℝ) ℝ
  choose L hL using fun j => limit_exists U fun t => a j (e t)
  have Lb : L (.inr (.inr ())) = ⊤ := tendsto_nhds_unique (hL (.inr (.inr ()))) (EReal.tendsto_coe_nhds_top_iff.2 hb)
  -- each row
  have each : ∀ i, (((rows i).StartsInside ∧ L (.inl i) = ⊤ ∨ (rows i).EndsInside ∧ L (.inr (.inl i)) = ⊥) → Tendsto (fun t => rowTerm F g (rows i) (x i ⬝ᵥ (e t).1) (e t).2) U atBot) ∧
      (¬((rows i).StartsInside ∧ L (.inl i) = ⊤ ∨ (rows i).EndsInside ∧ L (.inr (.inl i)) = ⊥) → Tendsto (fun t => rowTerm F g (rows i) (x i ⬝ᵥ (e t).1) (e t).2) U
        (𝓝 ((if (rows i).StartsInside ∧ L (.inl i) ≠ ⊥ then log (1 - F (L (.inl i)).toReal) else 0) + (if (rows i).EndsInside ∧ L (.inr (.inl i)) ≠ ⊤ then log (F (L (.inr (.inl i))).toReal) else 0)))) := fun i => by
    have h1 := hL (.inl i)
    have h2 := hL (.inr (.inl i))
    simp only [a, zL_apply] at h1 h2
    have hri := hr i
    have hni := hno i
    generalize rows i = row at hri hni h1 h2 ⊢
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact absurd ⟨y, rfl⟩ hni
    | within A B =>
      have k := steep_row (U := U) (μ := fun t => x i ⬝ᵥ (e t).1) hb h hri (Zs := L (.inl i)) (Ze := L (.inr (.inl i)))
        (fun a ha _ => by
          have q : startOf ⟨.within A B, l, r, n⟩ = a := by show A.toReal = a; rw [ha, EReal.toReal_coe]
          rw [← q]; exact h1)
        (fun a ha _ => by
          have q : endOf ⟨.within A B, l, r, n⟩ = a := by show B.toReal = a; rw [ha, EReal.toReal_coe]
          rw [← q]; exact h2)
      exact ⟨k.1, fun hh => by have := k.2 hh; convert this using 3 <;> exact if_congr Iff.rfl rfl rfl⟩
  by_cases hbad : ∃ i, (rows i).StartsInside ∧ L (.inl i) = ⊤ ∨ (rows i).EndsInside ∧ L (.inr (.inl i)) = ⊥
  · obtain ⟨j, hj⟩ := hbad
    left
    refine sum_falls (fun i => (hr i).1) (fun i => below_of_limit ?_) ((each j).1 hj)
    by_cases hh : (rows i).StartsInside ∧ L (.inl i) = ⊤ ∨ (rows i).EndsInside ∧ L (.inr (.inl i)) = ⊥
    · exact Or.inr ((each i).1 hh)
    · exact Or.inl ⟨_, (each i).2 hh⟩
  · push Not at hbad
    right
    obtain ⟨⟨w, hw⟩, w', hw'⟩ := way_behind hL
    have wb : 0 < w.2 := (hw (.inr (.inr ()))).1 Lb
    set γ : Fin p → ℝ := -(w.2⁻¹ • w.1) with hγ
    set k : Fin p → ℝ := w'.1 + w'.2 • γ with hk
    have tm : ∀ i, x i ⬝ᵥ γ = -(x i ⬝ᵥ w.1) / w.2 := fun i => by rw [hγ, dotProduct_neg, dotProduct_smul, smul_eq_mul]; ring
    have zt : ∀ i v, x i ⬝ᵥ w.1 + w.2 * v = w.2 * (v - x i ⬝ᵥ γ) := fun i v => by rw [tm]; field_simp; ring
    -- the start: at the time if its number has a limit, and before it if not
    have S : ∀ i, (rows i).StartsInside → (startOf (rows i) ≤ x i ⬝ᵥ γ ∧ (startOf (rows i) = x i ⬝ᵥ γ ↔ L (.inl i) ≠ ⊥) ∧ (L (.inl i) ≠ ⊥ → (L (.inl i)).toReal = x i ⬝ᵥ k)) := fun i hs => by
      have nt := (hbad i).1 hs
      obtain ⟨-, w2, w3⟩ := hw (.inl i)
      simp only [a, zL_apply, zt] at w2 w3
      by_cases hl : L (.inl i) = ⊥
      · have := w2 hl
        have lt : startOf (rows i) < x i ⬝ᵥ γ := by by_contra hn; exact absurd this (not_lt.2 (mul_nonneg wb.le (sub_nonneg.2 (not_lt.1 hn))))
        exact ⟨lt.le, ⟨fun e => absurd e lt.ne, fun e => absurd hl e⟩, fun e => absurd hl e⟩
      · have eq : startOf (rows i) = x i ⬝ᵥ γ := by have := (mul_eq_zero.1 (w3 hl nt)).resolve_left wb.ne'; linarith
        refine ⟨eq.le, ⟨fun _ => hl, fun _ => eq⟩, fun _ => ?_⟩
        have := hw' (.inl i) hl nt
        simp only [a, zL_apply] at this
        rw [← this, hk, dotProduct_add, dotProduct_smul, smul_eq_mul, eq]
    have E : ∀ i, (rows i).EndsInside → (x i ⬝ᵥ γ ≤ endOf (rows i) ∧ (endOf (rows i) = x i ⬝ᵥ γ ↔ L (.inr (.inl i)) ≠ ⊤) ∧ (L (.inr (.inl i)) ≠ ⊤ → (L (.inr (.inl i))).toReal = x i ⬝ᵥ k)) := fun i hs => by
      have nt := (hbad i).2 hs
      obtain ⟨w1, -, w3⟩ := hw (.inr (.inl i))
      simp only [a, zL_apply, zt] at w1 w3
      by_cases hl : L (.inr (.inl i)) = ⊤
      · have := w1 hl
        have lt : x i ⬝ᵥ γ < endOf (rows i) := by by_contra hn; exact absurd this (not_lt.2 (mul_nonpos_of_nonneg_of_nonpos wb.le (sub_nonpos.2 (not_lt.1 hn))))
        exact ⟨lt.le, ⟨fun e => absurd e lt.ne', fun e => absurd hl e⟩, fun e => absurd hl e⟩
      · have eq : endOf (rows i) = x i ⬝ᵥ γ := by have := (mul_eq_zero.1 (w3 nt hl)).resolve_left wb.ne'; linarith
        refine ⟨eq.ge, ⟨fun _ => hl, fun _ => eq⟩, fun _ => ?_⟩
        have := hw' (.inr (.inl i)) nt hl
        simp only [a, zL_apply] at this
        rw [← this, hk, dotProduct_add, dotProduct_smul, smul_eq_mul, eq]
    refine ⟨γ, k, fun i => (agrees_iff (hr i) _).2 ⟨fun hs => (S i hs).1, fun hs => (E i hs).1⟩, tendsto_sum_fin fun i => ?_⟩
    have lim := (each i).2 (by rintro (⟨a1, a2⟩ | ⟨a1, a2⟩); exacts [(hbad i).1 a1 a2, (hbad i).2 a1 a2])
    convert lim using 2
    -- the same term
    have s1 := S i; have e1 := E i
    have r1 := fun hh => start_real (hr i) hh
    have r2 := fun hh => end_real (hr i) hh
    have hni := hno i
    generalize rows i = row at s1 e1 r1 r2 hni
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact absurd ⟨y, rfl⟩ hni
    | within A B =>
      simp only [steepTerm]
      congr 1
      · by_cases hs : l < A
        · obtain ⟨-, i1, i2⟩ := s1 hs
          have ea : A = ((startOf ⟨.within A B, l, r, n⟩ : ℝ) : EReal) := r1 hs
          by_cases hl : L (.inl i) = ⊥
          · rw [ite_eq_right (fun hh => (i1.1 (by have := hh.2; rw [ea, EReal.coe_eq_coe_iff] at this; exact this)) hl), ite_eq_right fun hh => hh.2 hl]
          · rw [ite_eq_left ⟨hs, by rw [ea, EReal.coe_eq_coe_iff]; exact i1.2 hl⟩, ite_eq_left ⟨hs, hl⟩, i2 hl]
        · rw [ite_eq_right fun hh => hs hh.1, ite_eq_right fun hh => hs hh.1]
      · by_cases hs : B < r
        · obtain ⟨-, i1, i2⟩ := e1 hs
          have ea : B = ((endOf ⟨.within A B, l, r, n⟩ : ℝ) : EReal) := r2 hs
          by_cases hl : L (.inr (.inl i)) = ⊤
          · rw [ite_eq_right (fun hh => (i1.1 (by have := hh.2; rw [ea, EReal.coe_eq_coe_iff] at this; exact this)) hl), ite_eq_right fun hh => hh.2 hl]
          · rw [ite_eq_left ⟨hs, by rw [ea, EReal.coe_eq_coe_iff]; exact i1.2 hl⟩, ite_eq_left ⟨hs, hl⟩, i2 hl]
        · rw [ite_eq_right fun hh => hs hh.1, ite_eq_right fun hh => hs hh.1]

/-- **Case C, no rule explains every row**: along any times `x'γ(t)` some row starts inside its window at an age that stays after an age `c` of the window, which stays after the time; or the mirror
image. -/
lemma no_rule_row (hr : ∀ i, (rows i).Legal) (hrule : ¬∃ γ, RuleExplains rows x γ) {U : Ultrafilter X} (γ : X → Fin p → ℝ) :
    ∃ i, (∃ s c : ℝ, StartsAt (rows i) s ∧ (rows i).l ≤ c ∧ c < s ∧ ∀ᶠ t in U, x i ⬝ᵥ γ t < c) ∨
      (TurnsWell (rows i) ∧ ∃ e c : ℝ, EndsAt (rows i) e ∧ (c : EReal) ≤ (rows i).r ∧ e < c ∧ ∀ᶠ t in U, c < x i ⬝ᵥ γ t) := by
  by_contra hn
  push Not at hn
  choose T hT using fun i => limit_exists U fun t => dotProductBilin ℝ ℝ (x i) (γ t)
  -- the limits agree with every row
  have ok : ∀ i, ((rows i).StartsInside → ((startOf (rows i) : ℝ) : EReal) ≤ T i) ∧ ((rows i).EndsInside → T i ≤ endOf (rows i)) := fun i => by
    constructor
    · intro hs
      by_contra hlt
      have at' := start_real (hr i) hs
      have hls : (rows i).l < startOf (rows i) := by
        have a := hr i; revert hs at'
        cases h : (rows i).seen with
        | «at» y => intro _ _; have := a.2; rw [h] at this; simpa [startOf, h] using this.1
        | within A B => intro hs at'; simp only [LineRow.StartsInside, StartsAt, h] at hs at'; rwa [at'] at hs
      obtain ⟨c, c1, c2⟩ := EReal.lt_iff_exists_real_btwn.1 (max_lt hls (not_le.1 hlt))
      have ev : ∀ᶠ t in U, x i ⬝ᵥ γ t < c := by
        have := (hT i).eventually (gt_mem_nhds ((le_max_right _ _).trans_lt c1))
        exact this.mono fun t ht => EReal.coe_lt_coe_iff.1 ht
      obtain ⟨t, a1, a2⟩ := (((hn i).1 _ c at' ((le_max_left _ _).trans_lt c1).le (EReal.coe_lt_coe_iff.1 c2)).and ev).exists
      exact absurd a2 (not_lt.2 a1)
    · intro hs
      by_contra hlt
      have at' := end_real (hr i) hs
      have tw : TurnsWell (rows i) := fun y hy => by simpa [LineRow.EndsInside, hy] using hs
      have hls : ((endOf (rows i) : ℝ) : EReal) < (rows i).r := by
        revert hs at'
        cases h : (rows i).seen with
        | «at» y => intro hs _; simpa [endOf, LineRow.EndsInside, h] using hs
        | within A B => intro hs at'; simp only [LineRow.EndsInside, EndsAt, h] at hs at'; rwa [at'] at hs
      obtain ⟨c, c1, c2⟩ := EReal.lt_iff_exists_real_btwn.1 (lt_min hls (not_le.1 hlt))
      have ev : ∀ᶠ t in U, c < x i ⬝ᵥ γ t := by
        have := (hT i).eventually (lt_mem_nhds (c2.trans_le (min_le_right _ _)))
        exact this.mono fun t ht => EReal.coe_lt_coe_iff.1 ht
      obtain ⟨t, a1, a2⟩ := (((hn i).2 tw _ c at' (c2.trans_le (min_le_left _ _)).le (EReal.coe_lt_coe_iff.1 c1)).and ev).exists
      exact absurd a2 (not_lt.2 a1)
  -- a rule behind them
  obtain ⟨⟨w, hw⟩, w', hw'⟩ := way_behind hT
  have pick : ∀ i, ∀ᶠ lam : ℝ in atTop, Agrees (rows i) (x i ⬝ᵥ (w' + lam • w)) := fun i => by
    have e : ∀ lam : ℝ, x i ⬝ᵥ (w' + lam • w) = x i ⬝ᵥ w' + lam * (x i ⬝ᵥ w) := fun lam => by rw [dotProduct_add, dotProduct_smul, smul_eq_mul]
    simp only [agrees_iff (hr i), e]
    obtain ⟨h1, h2, h3⟩ := hw i
    have h4 := hw' i
    simp only [dotProductBilin_apply_apply] at h1 h2 h3 h4
    by_cases ht : T i = ⊤
    · filter_upwards [(tendsto_atTop_add_const_left _ (x i ⬝ᵥ w') (tendsto_id.atTop_mul_const (h1 ht))).eventually_ge_atTop (startOf (rows i))] with lam hlam
      exact ⟨fun _ => hlam, fun hs => absurd ((ok i).2 hs) (by rw [ht]; exact not_le.2 (EReal.coe_lt_top _))⟩
    · by_cases hb : T i = ⊥
      · filter_upwards [(tendsto_atBot_add_const_left _ (x i ⬝ᵥ w') (tendsto_id.atTop_mul_const_of_neg (h2 hb))).eventually_le_atBot (endOf (rows i))] with lam hlam
        exact ⟨fun hs => absurd ((ok i).1 hs) (by rw [hb]; exact not_le.2 (EReal.bot_lt_coe _)), fun _ => hlam⟩
      · refine Eventually.of_forall fun lam => ?_
        rw [h3 hb ht, mul_zero, add_zero, h4 hb ht]
        have eT := EReal.coe_toReal ht hb
        exact ⟨fun hs => by have := (ok i).1 hs; rw [← eT, EReal.coe_le_coe_iff] at this; exact this, fun hs => by have := (ok i).2 hs; rw [← eT, EReal.coe_le_coe_iff] at this; exact this⟩
  obtain ⟨lam, hlam⟩ := (eventually_all.2 pick).exists
  exact hrule ⟨_, hlam⟩

end rows

#print axioms steep_reached
#print axioms steep_run
#print axioms no_rule_row

end Surpyval.TruncatedRegressions
