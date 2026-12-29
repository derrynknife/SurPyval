import SurpyvalProofs.MultistateLawsMove
import SurpyvalProofs.MultistateLawsFlat

/-!
# Causes with a law each, and windows: every unit looked at at one age

Theorem 25, parts 2 and 3, of `docs/proofs/multistate.rst`. Where every unit was found failed in one window, or still running at its end, the data say no
more than the chance of each cause there.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- The chance of what is known of a unit, where `p k` is the chance of a failure from `k` in the window, and a unit that did not fail there is running at
its end. -/
noncomputable def share (p : K → ℝ) : Seen K → ℝ
  | .at _ _ => 0
  | .running _ => 1 - ∑ k, p k
  | .within _ _ k => p k
  | .unknown _ _ => ∑ k, p k

/-- The likelihood of such chances. -/
noncomputable def shareLik {m : ℕ} (rows : Fin m → Row K) (p : K → ℝ) : ℝ := ∏ i, share p (rows i).seen ^ (rows i).n

/-- The unit was still running. -/
def Runs (row : Row K) : Prop := ∃ y, row.seen = .running y

/-- The unit is known to have failed from `k`. -/
def From (k : K) (row : Row K) : Prop := ∃ l r, row.seen = .within l r k

section
open Classical

/-- The weight of the units still running, that of those known to have failed from `k`, and that of all. -/
noncomputable def runN {m : ℕ} (rows : Fin m → Row K) : ℝ := ∑ i, if Runs (rows i) then (rows i).n else 0
noncomputable def fromN {m : ℕ} (rows : Fin m → Row K) (k : K) : ℝ := ∑ i, if From k (rows i) then (rows i).n else 0
noncomputable def allN {m : ℕ} (rows : Fin m → Row K) : ℝ := ∑ i, (rows i).n

/-- The page's best chances: `1 - m / n` in all, and in proportion to the known failures. -/
noncomputable def bestShare {m : ℕ} (rows : Fin m → Row K) (k : K) : ℝ :=
  (1 - runN rows / allN rows) * (fromN rows k / ∑ j, fromN rows j)

end

section
variable {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) (hat : ∀ i y k, (rows i).seen ≠ .at y k)
  (hown : ∀ k, ∃ i, From k (rows i))
include hn

lemma runN_nonneg : 0 ≤ runN rows := Finset.sum_nonneg fun i _ => by split_ifs; exacts [(hn i).le, le_rfl]

lemma runN_pos (h : ∃ i, Runs (rows i)) : 0 < runN rows := by
  obtain ⟨i, hi⟩ := h
  refine Finset.sum_pos' (fun i _ => by split_ifs; exacts [(hn i).le, le_rfl]) ⟨i, Finset.mem_univ i, by rw [ite_eq_left hi]; exact hn i⟩

include hown in
lemma fromN_pos (k : K) : 0 < fromN rows k := by
  obtain ⟨i, hi⟩ := hown k
  refine Finset.sum_pos' (fun i _ => by split_ifs; exacts [(hn i).le, le_rfl]) ⟨i, Finset.mem_univ i, by rw [ite_eq_left hi]; exact hn i⟩

variable [Nonempty K]

include hown in
lemma runN_lt : runN rows < allN rows := by
  obtain ⟨k⟩ := ‹Nonempty K›
  obtain ⟨i, l, r, e⟩ := hown k
  refine Finset.sum_lt_sum (fun i _ => by split_ifs; exacts [le_rfl, (hn i).le]) ⟨i, Finset.mem_univ i, ?_⟩
  rw [ite_eq_right fun ⟨y, h⟩ => by rw [e] at h; simp at h]; exact hn i

include hown in
lemma bestShare_facts : (∀ k, 0 < bestShare rows k) ∧ (∑ k, bestShare rows k = 1 - runN rows / allN rows) ∧
    0 < 1 - runN rows / allN rows ∧ 0 < ∑ j, fromN rows j := by
  have hA : 0 < allN rows := (runN_nonneg hn).trans_lt (runN_lt hn hown)
  have h1 : 0 < 1 - runN rows / allN rows := sub_pos.mpr ((div_lt_one hA).mpr (runN_lt hn hown))
  have h2 : 0 < ∑ j, fromN rows j := Finset.sum_pos (fun j _ => fromN_pos hn hown j) Finset.univ_nonempty
  refine ⟨fun k => mul_pos h1 (div_pos (fromN_pos hn hown k) h2), ?_, h1, h2⟩
  simp only [bestShare]
  rw [← Finset.mul_sum, ← Finset.sum_div, div_self h2.ne', mul_one]

include hat hown in
/-- The best chances are the best, and the only ones: any other that are above 0, with a sum of at most 1, are less likely. -/
lemma shareLik_lt {p : K → ℝ} (hp : ∀ k, 0 < p k) (hs : ∑ k, p k ≤ 1) (hne : p ≠ bestShare rows) :
    shareLik rows p < shareLik rows (bestShare rows) := by
  classical
  obtain ⟨b1, b2, b3, b4⟩ := bestShare_facts hn hown
  set q := bestShare rows
  have hA : 0 < allN rows := (runN_nonneg hn).trans_lt (runN_lt hn hown)
  have hP : 0 < ∑ k, p k := Finset.sum_pos (fun k _ => hp k) Finset.univ_nonempty
  have hq : ∀ i, 0 < share q (rows i).seen := fun i => by
    cases e : (rows i).seen with
    | «at» y k => exact absurd e (hat i y k)
    | running y =>
      have := runN_pos hn ⟨i, y, e⟩
      simp only [share, b2]; rw [sub_sub_cancel]; exact div_pos this hA
    | within l r k => exact b1 k
    | unknown l r => simp only [share, b2]; exact b3
  -- if a running unit has the chance 0 the likelihood is 0
  by_cases hrun : (∃ i, Runs (rows i)) ∧ ∑ k, p k = 1
  · obtain ⟨⟨i, y, e⟩, h1⟩ := hrun
    have : shareLik rows p = 0 := Finset.prod_eq_zero (Finset.mem_univ i) (by rw [e, share, h1, sub_self, zero_rpow (hn i).ne'])
    rw [this]; exact Finset.prod_pos fun i _ => rpow_pos_of_pos (hq i) _
  have hpos : ∀ i, 0 < share p (rows i).seen := fun i => by
    cases e : (rows i).seen with
    | «at» y k => exact absurd e (hat i y k)
    | running y => exact sub_pos.mpr (lt_of_le_of_ne hs fun h => hrun ⟨⟨i, y, e⟩, h⟩)
    | within l r k => exact hp k
    | unknown l r => exact hP
  -- some row has another chance
  have hdiff : ∃ i, share p (rows i).seen ≠ share q (rows i).seen := by
    by_contra! hc
    refine hne (funext fun k => ?_)
    obtain ⟨i, l, r, e⟩ := hown k
    have := hc i; rw [e] at this; exact this
  -- the sum of the ratios
  have hsum : ∑ i, (rows i).n * (share p (rows i).seen / share q (rows i).seen) ≤ allN rows := by
    have hrow : ∀ i, (rows i).n * (share p (rows i).seen / share q (rows i).seen)
        = (∑ k, (if From k (rows i) then (rows i).n else 0) * (p k / q k)) + (if Runs (rows i) then (rows i).n else 0) * ((1 - ∑ k, p k) / (1 - ∑ k, q k))
          + ((rows i).n - (∑ k, if From k (rows i) then (rows i).n else 0) - if Runs (rows i) then (rows i).n else 0) * ((∑ k, p k) / ∑ k, q k) := by
      intro i
      have hf : ∀ k k', From k (rows i) → From k' (rows i) → k = k' := fun k k' ⟨l, r, e⟩ ⟨l', r', e'⟩ => by
        rw [e] at e'; simp only [Seen.within.injEq] at e'; exact e'.2.2
      cases e : (rows i).seen with
      | «at» y k => exact absurd e (hat i y k)
      | running y =>
        have h1 : Runs (rows i) := ⟨y, e⟩
        have h2 : ∀ k, ¬From k (rows i) := fun k ⟨l, r, h⟩ => by rw [e] at h; simp at h
        simp [h1, h2, share]
      | within l r k =>
        have h1 : ¬Runs (rows i) := fun ⟨y, h⟩ => by rw [e] at h; simp at h
        have h2 : ∀ j, From j (rows i) ↔ j = k := fun j => ⟨fun h => hf j k h ⟨l, r, e⟩, fun h => h ▸ ⟨l, r, e⟩⟩
        simp [h1, h2, share]
      | unknown l r =>
        have h1 : ¬Runs (rows i) := fun ⟨y, h⟩ => by rw [e] at h; simp at h
        have h2 : ∀ k, ¬From k (rows i) := fun k ⟨l, r, h⟩ => by rw [e] at h; simp at h
        simp [h1, h2, share]
    simp only [hrow, Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib]
    rw [Finset.sum_comm]
    simp only [← Finset.sum_mul]
    rw [Finset.sum_comm (f := fun i k => if From k (rows i) then (rows i).n else 0)]
    have e1 : ∀ k, (∑ i, if From k (rows i) then (rows i).n else 0) = fromN rows k := fun k => by unfold fromN; congr!
    have e2 : (∑ i, if Runs (rows i) then (rows i).n else 0) = runN rows := by unfold runN; congr!
    simp only [e1, e2]
    change (∑ k, fromN rows k * (p k / q k)) + runN rows * ((1 - ∑ k, p k) / (1 - ∑ k, q k))
      + (allN rows - (∑ k, fromN rows k) - runN rows) * ((∑ k, p k) / ∑ k, q k) ≤ allN rows
    have hA' := hA.ne'
    have e3 : ∀ k, fromN rows k * (p k / q k) = p k * ((∑ j, fromN rows j) / (1 - runN rows / allN rows)) := fun k => by
      have := (fromN_pos hn hown k).ne'
      have := b4.ne'
      have := b3.ne'
      simp only [q, bestShare]; field_simp
    simp only [e3, ← Finset.sum_mul]
    rw [b2]
    have e4 : (1 - runN rows / allN rows) = (allN rows - runN rows) / allN rows := by field_simp
    have e5 : (0 : ℝ) < allN rows - runN rows := sub_pos.mpr (runN_lt hn hown)
    have e6 : runN rows * ((1 - ∑ k, p k) / (1 - (1 - runN rows / allN rows))) = (1 - ∑ k, p k) * allN rows ∨ runN rows = 0 := by
      by_cases h0 : runN rows = 0
      · exact Or.inr h0
      · left; rw [sub_sub_cancel]; field_simp
    rcases e6 with e6 | e6
    · rw [e6, e4]
      have := e5.ne'
      refine le_of_eq ?_
      field_simp; ring
    · -- no unit is running
      rw [e6]
      have e7 : (∑ k, p k) * ((∑ j, fromN rows j) / (1 - 0 / allN rows)) + 0 * ((1 - ∑ k, p k) / (1 - (1 - 0 / allN rows)))
          + (allN rows - (∑ k, fromN rows k) - 0) * ((∑ k, p k) / (1 - 0 / allN rows)) = (∑ k, p k) * allN rows := by
        simp only [zero_div, sub_zero, div_one, zero_mul, add_zero]; ring
      rw [e7]
      exact mul_le_of_le_one_left hA.le hs
  -- `log x ≤ x - 1`
  have hlog : ∑ i, (rows i).n * log (share p (rows i).seen / share q (rows i).seen) < 0 := by
    calc ∑ i, (rows i).n * log (share p (rows i).seen / share q (rows i).seen)
        < ∑ i, (rows i).n * (share p (rows i).seen / share q (rows i).seen - 1) := by
          refine Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (hpos i) (hq i))) (hn i).le) ?_
          obtain ⟨i, hi⟩ := hdiff
          exact ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos (hpos i) (hq i))
            fun h => hi ((div_eq_one_iff_eq (hq i).ne').mp h)) (hn i)⟩
      _ ≤ 0 := by simp only [mul_sub, mul_one, Finset.sum_sub_distrib]; exact sub_nonpos.mpr hsum
  have hexp : ∀ p : K → ℝ, (∀ i, 0 < share p (rows i).seen) → shareLik rows p = exp (∑ i, (rows i).n * log (share p (rows i).seen)) := fun p hp => by
    rw [shareLik, exp_sum]
    exact Finset.prod_congr rfl fun i _ => by rw [rpow_def_of_pos (hp i), mul_comm]
  rw [hexp p hpos, hexp q hq, exp_lt_exp, ← sub_neg, ← Finset.sum_sub_distrib]
  refine lt_of_eq_of_lt (Finset.sum_congr rfl fun i _ => ?_) hlog
  rw [log_div (hpos i).ne' (hq i).ne']; ring

end

lemma shareLik_continuous {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) : Continuous (shareLik (K := K) rows) := by
  refine continuous_finsetProd _ fun i _ => Continuous.rpow_const ?_ fun _ => Or.inr (hn i).le
  cases (rows i).seen <;> simp only [share] <;> fun_prop

/-! ## Part 2 -/

/-- What part 2 of Theorem 25 asks of a row: a window from the start of all supports to `τ`, or a unit still running at `τ`; no late entry. -/
def OneLook (st : K → EReal) (τ : ℝ) (row : Row K) : Prop :=
  row.entry = ⊥ ∧ match row.seen with
    | .at _ _ => False
    | .running y => y = τ
    | .within l r _ => (∀ j, l ≤ st j) ∧ r = τ
    | .unknown l r => (∀ j, l ≤ st j) ∧ r = τ

/-- The family of a cause has with a law all those to which it can be moved, by a factor or by a shift. -/
def Movable (M : Move) (G : Set (ℝ → ℝ)) : Prop := ∀ f ∈ G, Life M.start f ∧ ∀ μ, M.law μ f ∈ G

section
variable {m : ℕ} {rows : Fin m → Row K} {M : K → Move} {𝒢 : K → Set (ℝ → ℝ)} {τ : ℝ}

/-- With one look the likelihood is that of the chances of the causes by then. -/
lemma lik_oneLook {st : K → EReal} {F : K → ℝ → ℝ} (h : ∀ k, Life (st k) (F k)) (hτ : ∀ k, st k < τ) (hrow : ∀ i, OneLook st τ (rows i)) :
    lik rows F = shareLik rows (byAge F τ) := by
  refine Finset.prod_congr rfl fun i _ => ?_
  have hR := (hrow i).2
  rw [value, (hrow i).1, free_bot h, div_one]
  congr 1
  have hsum := byAge_sum h τ
  have hfree : ∀ {l : EReal}, (∀ j, l ≤ st j) → free F l = 1 := fun hl => Finset.prod_eq_one fun j _ => (h j).surv_start (hl j)
  cases e : (rows i).seen with
  | «at» y k => rw [e] at hR; exact hR.elim
  | running y => rw [e] at hR; obtain rfl : y = τ := hR; simp only [chance, share]; linarith
  | within l r k =>
    rw [e] at hR
    obtain ⟨hl, rfl⟩ := hR
    have hlr : l < (τ : EReal) := lt_of_le_of_lt (hl k) (hτ k)
    simp only [share, byAge]
    rw [open_late h hlr (hτ k), open_late h ((EReal.bot_lt_coe τ)) (hτ k), max_eq_right (hl k), max_eq_right bot_le]
  | unknown l r =>
    rw [e] at hR
    obtain ⟨hl, rfl⟩ := hR
    simp only [chance, share]; rw [hfree hl]; linarith

lemma byAge_pos {st : K → EReal} {F : K → ℝ → ℝ} (h : ∀ k, Life (st k) (F k)) (hτ : ∀ k, st k < τ) (k : K) : 0 < byAge F τ k :=
  lt_of_lt_of_le (mul_pos (sub_pos.mpr ((h k).surv_lt (EReal.bot_lt_coe τ) (hτ k))) (others_pos h k (EReal.coe_lt_top τ)))
    (within_ge h k (bot_le : (⊥ : EReal) ≤ τ))

/-- The rows of part 2, and that every cause has failures of its own. -/
structure Look (rows : Fin m → Row K) (M : K → Move) (𝒢 : K → Set (ℝ → ℝ)) (τ : ℝ) : Prop where
  weight : ∀ i, 0 < (rows i).n
  family : ∀ k, Movable (M k) (𝒢 k)
  after : ∀ k, (M k).start < τ
  row : ∀ i, OneLook (fun k => (M k).start) τ (rows i)
  own : ∀ k, ∃ i, From k (rows i)

namespace Look
variable (H : Look rows M 𝒢 τ)
include H

lemma no_at (i : Fin m) (y : ℝ) (k : K) : (rows i).seen ≠ .at y k := fun e => by
  have := (H.row i).2; rw [e] at this; exact this

lemma life {F : K → ℝ → ℝ} (hF : F ∈ lawsOf 𝒢) (k : K) : Life (M k).start (F k) := (H.family k _ (hF k)).1

lemma moved {F : K → ℝ → ℝ} (hF : F ∈ lawsOf 𝒢) (μ : K → ℝ) : moveAll M μ F ∈ lawsOf 𝒢 := fun k => (H.family k _ (hF k)).2 _

lemma lik_eq {F : K → ℝ → ℝ} (hF : F ∈ lawsOf 𝒢) : lik rows F = shareLik rows (byAge F τ) := lik_oneLook (H.life hF) H.after H.row

lemma sum_lt {F : K → ℝ → ℝ} (hF : F ∈ lawsOf 𝒢) : ∑ k, byAge F τ k < 1 := by
  have := byAge_sum (H.life hF) τ
  linarith [free_pos (H.life hF) (EReal.coe_lt_top τ)]

end Look

/-- **Theorem 25, part 2** of multistate.rst, without units still running. Every law can be moved along the ages, by a factor or by a shift; no failure is at a
known age, no unit entered late, and every cause has failures of its own. Every window goes from the start to the one age `τ`, inside the supports. If no
unit is still running there is no best answer. -/
theorem looked_once_none [Nonempty K] (H : Look rows M 𝒢 τ) (hrun : ∀ i, ¬Runs (rows i)) : ¬∃ f, Best rows (lawsOf 𝒢) f := by
  rintro ⟨F, hF, -, hbest⟩
  obtain ⟨b1, b2, b3, -⟩ := bestShare_facts H.weight H.own
  have h0 : runN rows = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right (hrun i)
  rw [h0, zero_div, sub_zero] at b2
  have hlt := H.sum_lt hF
  have h1 := shareLik_lt H.weight H.no_at H.own (byAge_pos (H.life hF) H.after) hlt.le fun e => by rw [e, b2] at hlt; exact lt_irrefl _ hlt
  -- chances with a sum just below 1
  have hc : Tendsto (fun η : ℝ => shareLik rows fun k => (1 - η) * bestShare rows k) (𝓝 0) (𝓝 (shareLik rows (bestShare rows))) := by
    have : Continuous fun η : ℝ => shareLik rows fun k => (1 - η) * bestShare rows k := (shareLik_continuous H.weight).comp (by fun_prop)
    simpa using this.tendsto 0
  obtain ⟨η, ⟨h2, h3⟩, h4⟩ := (((hc.eventually (lt_mem_nhds h1)).and (gt_mem_nhds one_pos)).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin : Ioi (0 : ℝ) ∈ 𝓝[>] 0)).exists
  have h4 : 0 < η := h4
  obtain ⟨μ, hμ⟩ := moves_reach (H.life hF) H.after (p := fun k => (1 - η) * bestShare rows k) (fun k => mul_pos (by linarith) (b1 k))
    (by rw [← Finset.mul_sum, b2]; linarith)
  have h5 := hbest _ (H.moved hF μ)
  rw [H.lik_eq (H.moved hF μ), H.lik_eq hF, funext hμ] at h5
  exact absurd h5 (not_le.mpr h2)

/-- **Theorem 25, part 2** of multistate.rst, with units still running at `τ`: the best answers are the laws by which the chances of the causes by `τ` are the
shares seen, and there are some with any shapes of the laws. -/
theorem looked_once_best [Nonempty K] (H : Look rows M 𝒢 τ) (hrun : ∃ i, Runs (rows i)) :
    (∀ F ∈ lawsOf 𝒢, Best rows (lawsOf 𝒢) F ↔ byAge F τ = bestShare rows) ∧
      ∀ F ∈ lawsOf 𝒢, ∃ μ : K → ℝ, Best rows (lawsOf 𝒢) (moveAll M μ F) := by
  obtain ⟨b1, b2, b3, -⟩ := bestShare_facts H.weight H.own
  have hA : 0 < allN rows := (runN_nonneg H.weight).trans_lt (runN_lt H.weight H.own)
  have hs : ∑ k, bestShare rows k < 1 := by rw [b2]; linarith [div_pos (runN_pos H.weight hrun) hA]
  have reach : ∀ F ∈ lawsOf 𝒢, ∃ μ : K → ℝ, byAge (moveAll M μ F) τ = bestShare rows := fun F hF =>
    (moves_reach (H.life hF) H.after b1 hs).imp fun μ hμ => funext hμ
  have hpos : 0 < shareLik rows (bestShare rows) := by
    refine Finset.prod_pos fun i _ => rpow_pos_of_pos ?_ _
    cases e : (rows i).seen with
    | «at» y k => exact absurd e (H.no_at i y k)
    | running y => exact sub_pos.mpr hs
    | within l r k => exact b1 k
    | unknown l r => simp only [share, b2]; exact b3
  have top : ∀ F ∈ lawsOf 𝒢, byAge F τ = bestShare rows → Best rows (lawsOf 𝒢) F := fun F hF e => by
    refine ⟨hF, ?_, fun G hG => ?_⟩
    · rw [H.lik_eq hF, e]; exact hpos
    · rw [H.lik_eq hF, H.lik_eq hG, e]
      by_cases h : byAge G τ = bestShare rows
      · rw [h]
      · exact (shareLik_lt H.weight H.no_at H.own (byAge_pos (H.life hG) H.after) (H.sum_lt hG).le h).le
  refine ⟨fun F hF => ⟨fun hB => ?_, top F hF⟩, fun F hF => ?_⟩
  · by_contra h
    obtain ⟨μ, hμ⟩ := reach F hF
    have h1 := hB.2.2 _ (H.moved hF μ)
    rw [H.lik_eq hF, H.lik_eq (H.moved hF μ), hμ] at h1
    exact absurd h1 (not_le.mpr (shareLik_lt H.weight H.no_at H.own (byAge_pos (H.life hF) H.after) (H.sum_lt hF).le h))
  · obtain ⟨μ, hμ⟩ := reach F hF
    exact ⟨μ, top _ (H.moved hF μ) hμ⟩

/-- **Theorem 25, part 2** of multistate.rst, the last sentence: if some family has two laws of which one cannot be moved to the other (it has a parameter
besides the one that moves it), there is more than one best answer. -/
theorem looked_once_many [Nonempty K] (H : Look rows M 𝒢 τ) (hrun : ∃ i, Runs (rows i)) (hne : (lawsOf 𝒢).Nonempty) {k : K} {f f' : ℝ → ℝ}
    (hf : f ∈ 𝒢 k) (hf' : f' ∈ 𝒢 k) (hshape : ∀ μ, (M k).law μ f ≠ f') :
    ∃ F F', Best rows (lawsOf 𝒢) F ∧ Best rows (lawsOf 𝒢) F' ∧ F ≠ F' := by
  obtain ⟨F, hF⟩ := hne
  have up : ∀ g ∈ 𝒢 k, Function.update F k g ∈ lawsOf 𝒢 := fun g hg j => by
    by_cases hj : j = k
    · subst hj; simpa using hg
    · simpa [Function.update_of_ne hj] using hF j
  obtain ⟨μ, h1⟩ := (looked_once_best H hrun).2 _ (up f hf)
  obtain ⟨ν, h2⟩ := (looked_once_best H hrun).2 _ (up f' hf')
  refine ⟨_, _, h1, h2, fun e => hshape (μ k + -ν k) ?_⟩
  have := congrFun e k
  simp only [moveAll, Function.update_self] at this
  rw [← Move.law_law, this, Move.law_law, add_neg_cancel, Move.law_zero]

end

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.looked_once_none
#print axioms Surpyval.MultistateLaws.looked_once_best
#print axioms Surpyval.MultistateLaws.looked_once_many
