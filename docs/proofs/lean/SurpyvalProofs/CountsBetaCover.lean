import SurpyvalProofs.CountsBetaCeiling
import SurpyvalProofs.CountsWindowCover

/-!
# The BetaGeometric in windows: the corner and the cover

Theorem 29 (c) and (d) of `docs/proofs/counts.rst`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsBetaCover

open CountsDefinitions CountsLaws CountsWindowBeta CountsWindowBetaIff CountsBetaParts CountsBetaSplit CountsOneNumber

variable {rows : List Row}

/-! ## Theorem 29 (c) -/

/-- Seen from the start in a window without an end. -/
def Good (r : Row) : Prop := r.e = 0 ∧ r.d = ⊤

instance (r : Row) : Decidable (Good r) := by unfold Good; infer_instance

/-- The other rows, and those of `Good` that passed the first trial, entered at 1 in place of 0. (One with `s = 1` and no end is then all of its window, says nothing and is left out.) -/
def later (rows : List Row) : List Row := rows.filterMap fun r => if Good r then (if r.s = 0 ∨ r.s = 1 ∧ r.b = ⊤ then none else some { r with e := 1 }) else some r

/-- `E`: the weight of the rows of `Good` that may have failed on the first trial. -/
noncomputable def earlyWeight (rows : List Row) : ℝ := (rows.map fun r => if Good r ∧ r.s = 0 then r.n else 0).sum

/-- `L`: that of those which passed it. -/
noncomputable def lateWeight (rows : List Row) : ℝ := (rows.map fun r => if Good r ∧ 1 ≤ r.s then r.n else 0).sum

/-- `δ`, for the largest end `b` of the rows of `E` and the far side `a₁` of the box. -/
noncomputable def slack (a1 : ℝ) (b : ℕ) : ℝ := 1 - ∏ j ∈ Finset.Icc 1 b, (j : ℝ) / (a1 + j)

lemma later_legal (hr : ∀ r ∈ rows, r.Legal) : ∀ r ∈ later rows, r.Legal := fun r m => by
  obtain ⟨s, hs, h⟩ := List.mem_filterMap.mp m
  have l := hr s hs
  split_ifs at h with h1 h2
  · push Not at h2
    obtain rfl := (Option.some.inj h).symm
    have s1 : 1 ≤ s.s := Nat.one_le_iff_ne_zero.mpr h2.1
    refine ⟨l.weight, s1, l.order, l.stop, ?_⟩
    simp only
    rcases s1.eq_or_lt with e | e
    · exact Or.inr (by rw [h1.2]; exact lt_top_iff_ne_top.mpr (h2.2 e.symm))
    · exact Or.inl e
  · obtain rfl := (Option.some.inj h).symm; exact l

/-- **Theorem 29 (c)** of counts.rst, near `A = B = 0`, where the largest of the three numbers is 1: for a member with `α ≤ a₁` let `w` be the chance to pass the first trial. The log-likelihood is at most `E log (1 + δ - w) + L log w` and that of the later rows, over which (a) or (b) gives a ceiling. The best `w` has the closed form of `corner_best_share`. -/
theorem betaGeo_ceiling_corner (hr : ∀ r ∈ rows, r.Legal) {α β a1 : ℝ} (ha : 0 < α) (hb : 0 < β) (h1 : α ≤ a1) {b : ℕ} (hbm : ∀ r ∈ rows, Good r → r.s = 0 → r.b ≤ b) :
    ∃ w, 0 < w ∧ w < 1 ∧ logLik rows (betaLaw α β) ≤ earlyWeight rows * log (1 + slack a1 b - w) + lateWeight rows * log w + logLik (later rows) (betaLaw α β) := by
  have w0 := rho_mem ha hb 0
  refine ⟨rho α β 0, w0.1, w0.2, ?_⟩
  set w := rho α β 0
  have a0 : 0 < a1 := ha.trans_le h1
  have sl : slack a1 b = 1 - ∏ j ∈ Finset.Icc 1 b, (j : ℝ) / (a1 + j) := rfl
  -- one row
  have one : ∀ r ∈ rows, r.n * log (r.share (betaLaw α β)) ≤ (if Good r ∧ r.s = 0 then r.n else 0) * log (1 + slack a1 b - w) + (if Good r ∧ 1 ≤ r.s then r.n else 0) * log w +
      logLik (later [r]) (betaLaw α β) := fun r m => by
    have l := hr r m
    by_cases hg : Good r
    · have hd : ¬(r.d ≠ ⊤) := not_not.mpr hg.2
      have rl := row_log ha hb l
      rw [ite_eq_right hd, sub_zero] at rl
      rcases Nat.eq_zero_or_pos r.s with hs | hs
      · -- it may have failed on the first trial
        have e : later [r] = [] := by simp [later, hg, hs]
        have hrb : r.b ≠ ⊤ := by
          rcases l.tells with h | h
          · rw [hg.1, hs] at h; exact absurd h (lt_irrefl _)
          · exact ne_top_of_lt h
        have hbb : r.b.toNat ≤ b := ENat.toNat_le_of_le_natCast (hbm r m hg hs)
        rw [e]
        simp only [hg, hs, true_and, ite_true, logLik, List.map_nil, List.sum_nil, add_zero, show ¬(1 ≤ 0) by omega, ite_false, zero_mul]
        refine mul_le_mul_of_nonneg_left ?_ l.weight.le
        rw [rl, hg.1, hs, Finset.Ico_self, Finset.sum_empty, zero_add, ite_eq_left hrb]
        have e0 : Finset.Icc 0 r.b.toNat = insert 0 (Finset.Icc 1 r.b.toNat) := by ext z; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
        have R0 : 0 < ∏ j ∈ Finset.Icc 1 r.b.toNat, rho α β j := Finset.prod_pos fun j _ => (rho_mem ha hb j).1
        have R1 : ∏ j ∈ Finset.Icc 1 r.b.toNat, rho α β j ≤ 1 := Finset.prod_le_one₀ (fun j _ => (rho_mem ha hb j).1.le) fun j _ => (rho_mem ha hb j).2.le
        -- `R(1, b) ≥ 1 - δ`
        have low : ∏ j ∈ Finset.Icc 1 b, (j : ℝ) / (a1 + j) ≤ ∏ j ∈ Finset.Icc 1 r.b.toNat, rho α β j := by
          have sub : Finset.Icc 1 r.b.toNat ⊆ Finset.Icc 1 b := Finset.Icc_subset_Icc le_rfl hbb
          rw [← Finset.prod_sdiff sub]
          have p : ∀ j : ℕ, 0 ≤ (j : ℝ) / (a1 + j) ∧ (j : ℝ) / (a1 + j) ≤ 1 := fun j => ⟨by positivity, by rw [div_le_one (by positivity)]; linarith⟩
          refine (mul_le_of_le_one_left (Finset.prod_nonneg fun j _ => (p j).1) (Finset.prod_le_one₀ (fun j _ => (p j).1) fun j _ => (p j).2)).trans (Finset.prod_le_prod₀ (fun j _ => (p j).1) fun j _ => ?_)
          unfold rho
          rw [add_assoc]
          have := Nat.cast_nonneg (α := ℝ) j
          rw [div_le_div_iff₀ (by positivity) (by positivity)]
          nlinarith [mul_nonneg this hb.le, mul_nonneg this (sub_nonneg.mpr h1)]
        rw [e0, Finset.prod_insert (by simp)]
        have hw : w * ∏ j ∈ Finset.Icc 1 r.b.toNat, rho α β j < 1 := (mul_le_of_le_one_right w0.1.le R1).trans_lt w0.2
        refine log_le_log (by linarith) ?_
        rw [sl]
        nlinarith [w0.2, w0.1]
      · -- it passed the first trial
        have hs0 : r.s ≠ 0 := hs.ne'
        have c : Finset.Ico 0 r.s = insert 0 (Finset.Ico 1 r.s) := by ext z; simp only [Finset.mem_Ico, Finset.mem_insert]; omega
        have hs1 : 1 ≤ r.s := hs
        have base : r.n * log (r.share (betaLaw α β)) = r.n * log w + r.n * (∑ j ∈ Finset.Ico 1 r.s, log (rho α β j) + if r.b ≠ ⊤ then log (1 - ∏ j ∈ Finset.Icc r.s r.b.toNat, rho α β j) else 0) := by
          rw [rl, hg.1, c, Finset.sum_insert (by simp)]; ring
        rw [base]
        simp only [hg, hs0, hs1, true_and, ite_false, ite_true, zero_mul, zero_add]
        refine add_le_add le_rfl ?_
        by_cases h2 : r.s = 1 ∧ r.b = ⊤
        · have e : later [r] = [] := by simp [later, hg, h2]
          rw [e]; simp [logLik, h2.1, h2.2]
        · have e : later [r] = [{ r with e := 1 }] := by simp only [later, List.filterMap_cons, List.filterMap_nil, hg, hs0, h2, or_self, ite_true, ite_false]
          have l2 : ({ r with e := 1 } : Row).Legal := later_legal (rows := [r]) (by simpa using l) _ (by rw [e]; simp)
          have rl2 := row_log ha hb l2
          simp only [hd, ite_false, sub_zero] at rl2
          rw [e]
          simp only [logLik, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
          rw [rl2]
    · have e : later [r] = [r] := by simp [later, hg]
      rw [e]; simp [hg, logLik]
  have go : ∀ l : List Row, (∀ r ∈ l, r ∈ rows) → logLik l (betaLaw α β) ≤ earlyWeight l * log (1 + slack a1 b - w) + lateWeight l * log w + logLik (later l) (betaLaw α β) := fun l => by
    induction l with
    | nil => intro _; simp [logLik, earlyWeight, lateWeight, later]
    | cons r l ih =>
      intro h
      have ih := ih fun s hs => h s (List.mem_cons_of_mem _ hs)
      have o := one r (h r List.mem_cons_self)
      have e1 : logLik (r :: l) (betaLaw α β) = r.n * log (r.share (betaLaw α β)) + logLik l (betaLaw α β) := by simp [logLik]
      have e2 : earlyWeight (r :: l) = (if Good r ∧ r.s = 0 then r.n else 0) + earlyWeight l := by simp [earlyWeight]
      have e3 : lateWeight (r :: l) = (if Good r ∧ 1 ≤ r.s then r.n else 0) + lateWeight l := by simp [lateWeight]
      have e4 : logLik (later (r :: l)) (betaLaw α β) = logLik (later [r]) (betaLaw α β) + logLik (later l) (betaLaw α β) := by
        have : later (r :: l) = later [r] ++ later l := by unfold later; rw [← List.filterMap_append]; rfl
        rw [this]; simp [logLik]
      rw [e1, e2, e3, e4]; nlinarith
  exact go rows fun _ h => h

/-! ## Theorem 29 (d) -/

/-- A box of a square. -/
structure Tile where
  q : Square
  x0 : ℝ × ℝ
  x1 : ℝ × ℝ

/-- Every point of the three squares off their edges is in a box. -/
def Covers (tiles : Set Tile) : Prop := ∀ (q : Square) (x : ℝ × ℝ), Off x → x.1 ≤ 1 → x.2 ≤ 1 → ∃ t ∈ tiles, t.q = q ∧ x ∈ Icc t.x0 t.x1

/-- Every member is at a point of a square. -/
lemma member_place {y : ℝ × ℝ} (hy : y ∈ Above) : ∃ (q : Square) (x : ℝ × ℝ), Off x ∧ x.1 ≤ 1 ∧ x.2 ≤ 1 ∧ memberAt q x = y := by
  obtain ⟨a, b⟩ := y
  obtain ⟨ha, hb⟩ : 0 < a ∧ 0 < b := hy
  rcases le_total a 1 with h1 | h1
  · rcases le_total b 1 with h2 | h2
    · exact ⟨.one, (a, b), ⟨ha, hb⟩, h1, h2, by simp [memberAt, Square.A, Square.B, Square.T]⟩
    · refine ⟨.beta, (a / b, 1 / b), ⟨by simp only; positivity, by simp only; positivity⟩, by simp only; rw [div_le_one hb]; linarith, by simp only; rw [div_le_one hb]; exact h2, ?_⟩
      simp only [memberAt, Square.A, Square.B, Square.T]
      exact Prod.ext (by simp only; field_simp) (by simp only; field_simp)
  · rcases le_total a b with h2 | h2
    · refine ⟨.beta, (a / b, 1 / b), ⟨by simp only; positivity, by simp only; positivity⟩, by simp only; rw [div_le_one hb]; linarith, by simp only; rw [div_le_one hb]; linarith, ?_⟩
      simp only [memberAt, Square.A, Square.B, Square.T]
      exact Prod.ext (by simp only; field_simp) (by simp only; field_simp)
    · refine ⟨.alpha, (b / a, 1 / a), ⟨by simp only; positivity, by simp only; positivity⟩, by simp only; rw [div_le_one ha]; linarith, by simp only; rw [div_le_one ha]; linarith, ?_⟩
      simp only [memberAt, Square.A, Square.B, Square.T]
      exact Prod.ext (by simp only; field_simp) (by simp only; field_simp)

/-- **Theorem 29 (d)** of counts.rst. Let finitely many boxes cover the three squares, each with a ceiling `c`, such as those of (a), (b) and (c). Let a member have the log-likelihood `ℓ₀`. If the ceiling is at most `ℓ₀` on each box that touches an edge, and at most `ℓ₀ + δ'` on each other one, there is a best BetaGeometric, and none is above `ℓ₀ + δ'`. -/
theorem betaGeo_window_cover (hr : ∀ r ∈ rows, r.Legal) {tiles : Set Tile} (hB : tiles.Finite) (cover : Covers tiles) {c : Tile → ℝ} (hc : ∀ t ∈ tiles, ∀ x ∈ Icc t.x0 t.x1, Off x → logLik rows (betaLaw (memberAt t.q x).1 (memberAt t.q x).2) ≤ c t)
    {y0 : ℝ × ℝ} (h0 : y0 ∈ Above) {δ : ℝ} (hδ : 0 ≤ δ) (edge : ∀ t ∈ tiles, ¬Off t.x0 → c t ≤ logLik rows (betaLaw y0.1 y0.2)) (inner : ∀ t ∈ tiles, Off t.x0 → c t ≤ logLik rows (betaLaw y0.1 y0.2) + δ) :
    (∃ y, Highest (fun y : ℝ × ℝ => lik rows (betaLaw y.1 y.2)) Above y) ∧ ∀ y ∈ Above, logLik rows (betaLaw y.1 y.2) ≤ logLik rows (betaLaw y0.1 y0.2) + δ := by
  have L := fun z (hz : z ∈ Above) => betaLaw_law hz.1 hz.2
  constructor
  · set K : Set (ℝ × ℝ) := ⋃ t ∈ {t ∈ tiles | Off t.x0}, memberAt t.q '' Icc t.x0 t.x1 with hK
    have off : ∀ {t : Tile}, Off t.x0 → ∀ x ∈ Icc t.x0 t.x1, Off x := fun h x hx => ⟨h.1.trans_le hx.1.1, h.2.trans_le hx.1.2⟩
    have hKc : IsCompact K := by
      refine (hB.subset (sep_subset _ _)).isCompact_biUnion fun t ht => isCompact_Icc.image_of_continuousOn ?_
      have cA : Continuous t.q.A ∧ Continuous t.q.B ∧ Continuous t.q.T := by
        cases t.q <;> refine ⟨?_, ?_, ?_⟩ <;> first | exact continuous_const | exact continuous_fst | exact continuous_snd
      have n : ∀ x ∈ Icc t.x0 t.x1, t.q.T x ≠ 0 := fun x hx => (abt_off (off ht.2 x hx)).2.2.ne'
      exact (cA.1.continuousOn.div cA.2.2.continuousOn n).prodMk (cA.2.1.continuousOn.div cA.2.2.continuousOn n)
    have hKU : K ⊆ Above := fun y hy => by
      obtain ⟨t, ht, x, hx, rfl⟩ := mem_iUnion₂.mp hy
      exact memberAt_mem (off ht.2 x hx)
    refine CountsWindowCover.best_of_cover (beta_lik_continuous hr) hKc hKU h0 fun y hy hyK => ?_
    obtain ⟨q, x, ho, x1, x2, rfl⟩ := member_place hy
    obtain ⟨t, ht, rfl, hx⟩ := cover q x ho x1 x2
    have h := (hc t ht x hx ho).trans (edge t ht fun hi => hyK (mem_iUnion₂.mpr ⟨t, ⟨ht, hi⟩, x, hx, rfl⟩))
    rwa [← (L _ hy).log_lik hr, ← (L _ h0).log_lik hr, log_le_log_iff ((L _ hy).lik_pos hr) ((L _ h0).lik_pos hr)] at h
  · intro y hy
    obtain ⟨q, x, ho, x1, x2, rfl⟩ := member_place hy
    obtain ⟨t, ht, rfl, hx⟩ := cover q x ho x1 x2
    refine (hc t ht x hx ho).trans ?_
    by_cases hi : Off t.x0
    · exact inner t ht hi
    · linarith [edge t ht hi]

end Surpyval.CountsBetaCover

#print axioms Surpyval.CountsBetaCover.betaGeo_ceiling_corner
#print axioms Surpyval.CountsBetaCover.betaGeo_window_cover
