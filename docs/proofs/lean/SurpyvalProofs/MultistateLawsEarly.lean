import SurpyvalProofs.MultistateLawsShares

/-!
# Causes with a law each, and windows: one window for all, and laws that give a chance to the ages before it

Theorem 25, part 3, of `docs/proofs/multistate.rst`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- The move of the laws of a location and a slope: a shift on the age, and a factor where `y` is the log of the age. -/
def moveOf : Clock → Move
  | .age => .shift
  | .log => .factor

lemma moveOf_start (c : Clock) : (moveOf c).start = start c := by cases c <;> rfl

lemma move_scale (c : Clock) (L : Law) (a b μ : ℝ) : (moveOf c).law μ (scaleDens c L a b) = scaleDens c L (a + b * μ) b := by
  funext y
  cases c with
  | age =>
    simp only [moveOf, Move.law, Move.close, Move.from, one_mul]
    have hs : ∀ x : ℝ, start .age < (x : EReal) := EReal.bot_lt_coe
    rw [scaleDens_eq (hs _), scaleDens_eq (hs _)]
    simp only [Clock.at, pace]; ring_nf
  | log =>
    simp only [moveOf, Move.law, Move.close, Move.from]
    by_cases hy : 0 < y
    · have h1 : start .log < (y : EReal) := EReal.coe_lt_coe_iff.mpr hy
      have h2 : start .log < ((exp μ * y : ℝ) : EReal) := EReal.coe_lt_coe_iff.mpr (mul_pos (exp_pos μ) hy)
      rw [scaleDens_eq h1, scaleDens_eq h2]
      simp only [Clock.at, pace]
      rw [log_mul (exp_pos μ).ne' hy.ne', log_exp, mul_inv]
      have := (exp_pos μ).ne'
      field_simp
      congr 2; ring
    · have h1 : ¬ start .log < (y : EReal) := fun h => hy (EReal.coe_lt_coe_iff.mp h)
      have h2 : ¬ start .log < ((exp μ * y : ℝ) : EReal) := fun h =>
        hy ((mul_pos_iff_of_pos_left (exp_pos μ)).mp (EReal.coe_lt_coe_iff.mp h))
      rw [scaleDens, scaleDens, ite_eq_right h1, ite_eq_right h2, mul_zero]

/-- The families of a location and a slope can be moved. -/
lemma scale_movable (c : Clock) (L : Law) : Movable (moveOf c) (scaleFamily c L) := by
  rintro f ⟨a, b, hb, rfl⟩
  exact ⟨by rw [moveOf_start]; exact scale_life hb, fun μ => ⟨_, _, hb, move_scale c L a b μ⟩⟩

/-- What part 3 of Theorem 25 asks of a row: a window from `σ` to `τ`, or a unit still running at `τ`; no late entry. -/
def OneWindow (σ τ : ℝ) (row : Row K) : Prop :=
  row.entry = ⊥ ∧ match row.seen with
    | .at _ _ => False
    | .running y => y = τ
    | .within l r _ => l = σ ∧ r = τ
    | .unknown l r => l = σ ∧ r = τ

/-- A steep enough law that leaves something at `τ` has next to nothing before `σ`. -/
lemma steep {c : Clock} (L : Law) {σ τ : ℝ} (hσ : start c < (σ : EReal)) (hστ : σ < τ) {δ ε : ℝ} (hδ : 0 < δ) (hε : 0 < ε) :
    ∃ f ∈ scaleFamily c L, ∀ μ, δ ≤ surv ((moveOf c).law μ f) τ → 1 - ε ≤ surv ((moveOf c).law μ f) σ := by
  obtain ⟨Z, hZ⟩ := (L.top.eventually (lt_mem_nhds (show 1 - δ < 1 by linarith))).exists
  obtain ⟨z, hz⟩ := (L.bot.eventually (gt_mem_nhds hε)).exists
  have hd : 0 < c.at τ - c.at σ := sub_pos.mpr (at_strict hσ hστ)
  set b := max 1 ((Z - z) / (c.at τ - c.at σ))
  have hb : 0 < b := lt_of_lt_of_le one_pos (le_max_left _ _)
  refine ⟨scaleDens c L 0 b, ⟨0, b, hb, rfl⟩, fun μ hμ => ?_⟩
  rw [move_scale] at hμ ⊢
  rw [scale_surv hb (hσ.trans (EReal.coe_lt_coe_iff.mpr hστ))] at hμ
  rw [scale_surv hb hσ]
  have h1 : b * c.at τ + (0 + b * μ) < Z := by
    by_contra hc
    have := L.F_mono.monotone (not_lt.mp hc)
    linarith
  have h2 : Z - z ≤ b * (c.at τ - c.at σ) := (div_le_iff₀ hd).mp (le_max_right _ _)
  have h3 := L.F_mono.monotone (show b * c.at σ + (0 + b * μ) ≤ z by linarith)
  linarith

variable {m : ℕ} {rows : Fin m → Row K} {M : K → Move} {𝒢 : K → Set (ℝ → ℝ)} {σ τ : ℝ}

/-- **Theorem 25, part 3** of multistate.rst. No failure is at a known age, no unit entered late, and every cause has failures of its own. Every window is from
the one age `σ` to the one age `τ`, inside the supports, and every unit still running was last known to be so at `τ`. The laws of every cause are those of a
location and a slope, on the age or its log, which give a chance to the ages before `σ`, one cause at least being of this kind (`c k`, `L k`); or they can be
moved, by a factor or by a shift, and start at `σ` or later. Then there is no best answer. -/
theorem one_window_none [Nonempty K] (hn : ∀ i, 0 < (rows i).n) (hστ : σ < τ) (hτ : ∀ k, (M k).start < τ)
    (hfam : ∀ k, (∃ c L, M k = moveOf c ∧ 𝒢 k = scaleFamily c L ∧ start c < σ) ∨ (Movable (M k) (𝒢 k) ∧ σ ≤ (M k).start))
    (hearly : ∃ k c L, M k = moveOf c ∧ 𝒢 k = scaleFamily c L ∧ start c < σ) (hrow : ∀ i, OneWindow σ τ (rows i))
    (hown : ∀ k, ∃ i, From k (rows i)) : ¬∃ f, Best rows (lawsOf 𝒢) f := by
  rintro ⟨F, hF, hpos, hbest⟩
  have hmov : ∀ k, Movable (M k) (𝒢 k) := fun k => (hfam k).elim (fun ⟨c, L, h1, h2, _⟩ => by rw [h1, h2]; exact scale_movable c L) And.left
  have hlife : ∀ {F : K → ℝ → ℝ}, F ∈ lawsOf 𝒢 → ∀ k, Life (M k).start (F k) := fun hF k => (hmov k _ (hF k)).1
  have hat : ∀ i y k, (rows i).seen ≠ .at y k := fun i y k e => by have := (hrow i).2; rw [e] at this; exact this
  have hστ' : (σ : EReal) ≤ τ := EReal.coe_le_coe_iff.mpr hστ.le
  -- the chance of a failure from `k` in the window
  let q : (K → ℝ → ℝ) → K → ℝ := fun F k => chance F (.within σ τ k)
  have hq : ∀ {F : K → ℝ → ℝ}, (∀ k, Life (M k).start (F k)) → (∀ k, 0 < q F k) ∧ free F σ = (∑ k, q F k) + free F τ := fun h =>
    ⟨fun k => lt_of_lt_of_le (mul_pos (sub_pos.mpr ((h k).surv_lt (EReal.coe_lt_coe_iff.mpr hστ) (hτ k))) (others_pos h k (EReal.coe_lt_top τ)))
      (within_ge h k hστ'), free_split h hστ'⟩
  have hval : ∀ {F : K → ℝ → ℝ}, (∀ k, Life (M k).start (F k)) → ∀ i, value F (rows i) = chance F (rows i).seen := fun h i => by
    rw [value, (hrow i).1, free_bot h, div_one]
  have h := hlife hF
  obtain ⟨hq0, hqs⟩ := hq h
  -- some units fail before the window
  have hP0 : free F σ < 1 := by
    obtain ⟨k, c, L, h1, h2, h3⟩ := hearly
    rw [free_eq F k]
    refine lt_of_le_of_lt (mul_le_of_le_one_right ((h k).surv_nonneg _) (others_le_one h k _)) ((h k).surv_lt_one ?_)
    rw [h1, moveOf_start]; exact h3
  have hfτ := free_pos h (EReal.coe_lt_top τ)
  have hun : ∀ i l r, (rows i).seen = .unknown l r → l ≤ r := fun i l r e => by
    have := (hrow i).2; rw [e] at this; rw [this.1, this.2]; exact hστ'
  have hv : ∀ i, 0 < value F (rows i) := value_pos hn (fun i => value_nonneg h (hun i)) hpos
  obtain ⟨b1, b2, b3, -⟩ := bestShare_facts hn hown
  have hA : 0 < allN rows := (runN_nonneg hn).trans_lt (runN_lt hn hown)
  -- so the likelihood is below its highest number
  have hlt : lik rows F < shareLik rows (bestShare rows) := by
    have hle : ∀ i, value F (rows i) ≤ share (q F) (rows i).seen ∧ (Runs (rows i) → value F (rows i) < share (q F) (rows i).seen) := fun i => by
      have hR := (hrow i).2
      rw [hval h i]
      cases e : (rows i).seen with
      | «at» y k => exact absurd e (hat i y k)
      | running y =>
        rw [e] at hR; obtain rfl : y = τ := hR
        have : free F y < 1 - ∑ k, q F k := by linarith
        exact ⟨this.le, fun _ => this⟩
      | within l r k =>
        rw [e] at hR; obtain ⟨rfl, rfl⟩ := hR
        exact ⟨le_rfl, fun ⟨y, hy⟩ => by rw [e] at hy; simp at hy⟩
      | unknown l r =>
        rw [e] at hR; obtain ⟨rfl, rfl⟩ := hR
        refine ⟨?_, fun ⟨y, hy⟩ => by rw [e] at hy; simp at hy⟩
        simp only [chance, share]; linarith
    by_cases hc : q F = bestShare rows
    · -- then some units are running
      have : ∃ i, Runs (rows i) := by
        by_contra! hno
        have h0 : runN rows = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right (hno i)
        rw [h0, zero_div, sub_zero, ← hc] at b2
        linarith
      obtain ⟨i, hi⟩ := this
      rw [← hc]
      exact Finset.prod_lt_prod₀ (fun i _ => rpow_pos_of_pos (hv i) _) (fun i _ => rpow_le_rpow (hv i).le (hle i).1 (hn i).le)
        ⟨i, Finset.mem_univ i, rpow_lt_rpow (hv i).le ((hle i).2 hi) (hn i)⟩
    · exact lt_of_le_of_lt (Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (hv i).le _) fun i _ => rpow_le_rpow (hv i).le (hle i).1 (hn i).le)
        (shareLik_lt hn hat hown hq0 (by linarith) hc)
  -- chances near the best, with a sum below 1
  obtain ⟨p, hp0, hps, hplt⟩ : ∃ p : K → ℝ, (∀ k, 0 < p k) ∧ ∑ k, p k < 1 ∧ lik rows F < shareLik rows p := by
    have hc : Tendsto (fun η : ℝ => shareLik rows fun k => (1 - η) * bestShare rows k) (𝓝 0) (𝓝 (shareLik rows (bestShare rows))) := by
      have : Continuous fun η : ℝ => shareLik rows fun k => (1 - η) * bestShare rows k := (shareLik_continuous hn).comp (by fun_prop)
      simpa using this.tendsto 0
    obtain ⟨η, ⟨h2, h3⟩, h4⟩ := (((hc.eventually (lt_mem_nhds hlt)).and (gt_mem_nhds one_pos)).filter_mono nhdsWithin_le_nhds |>.and
      (self_mem_nhdsWithin : Ioi (0 : ℝ) ∈ 𝓝[>] 0)).exists
    have h4 : 0 < η := h4
    refine ⟨_, fun k => mul_pos (by linarith) (b1 k), ?_, h2⟩
    have h5 : 0 ≤ runN rows / allN rows := div_nonneg (runN_nonneg hn) hA.le
    rw [← Finset.mul_sum, b2]; nlinarith
  -- what a little lost before the window costs
  let low : ℝ → Fin m → ℝ := fun ε i => match (rows i).seen with
    | .at _ _ => 0
    | .running _ => 1 - ∑ k, p k
    | .within _ _ k => p k - ε
    | .unknown _ _ => ∑ k, (p k - ε)
  have hlow : Tendsto (fun ε => ∏ i, low ε i ^ (rows i).n) (𝓝 0) (𝓝 (shareLik rows p)) := by
    have hc : Continuous fun ε => ∏ i, low ε i ^ (rows i).n := by
      refine continuous_finsetProd _ fun i _ => Continuous.rpow_const ?_ fun _ => Or.inr (hn i).le
      simp only [low]
      cases (rows i).seen <;> simp only [] <;> fun_prop
    have h0 : ∏ i, low 0 i ^ (rows i).n = shareLik rows p := Finset.prod_congr rfl fun i _ => by
      congr 1; simp only [low]; cases (rows i).seen <;> simp [share]
    exact h0 ▸ hc.tendsto 0
  have hsmall : ∀ᶠ ε : ℝ in 𝓝 0, ∀ k, ε < p k := eventually_all.mpr fun k => gt_mem_nhds (hp0 k)
  obtain ⟨ε, ⟨h2, h3⟩, h4⟩ := (((hlow.eventually (lt_mem_nhds hplt)).and hsmall).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin : Ioi (0 : ℝ) ∈ 𝓝[>] 0)).exists
  have h4 : 0 < ε := h4
  -- steep laws, moved to those chances
  have hshape : ∀ k, ∃ f ∈ 𝒢 k, ∀ μ, 1 - ∑ k, p k ≤ surv ((M k).law μ f) τ → 1 - ε ≤ surv ((M k).law μ f) σ := fun k => by
    rcases hfam k with ⟨c, L, e1, e2, e3⟩ | ⟨e1, e2⟩
    · rw [e1, e2]; exact steep L e3 hστ (by linarith) h4
    · refine ⟨F k, hF k, fun μ _ => ?_⟩
      rw [((M k).life (e1 _ (hF k)).1).surv_start e2]; linarith
  choose f hf hsteep using hshape
  have hfl := hlife (F := f) hf
  obtain ⟨μ, hμ⟩ := moves_reach hfl hτ hp0 hps
  set G := moveAll M μ f
  have hG : G ∈ lawsOf 𝒢 := fun k => (hmov k _ (hf k)).2 _
  have hGl := hlife hG
  have hsum := byAge_sum hGl τ
  have hfree : free G τ = 1 - ∑ k, p k := by
    rw [Finset.sum_congr rfl fun k _ => hμ k] at hsum; linarith
  have hqG : ∀ k, p k - ε ≤ q G k := fun k => by
    have e1 := within_split hGl k (bot_le : (⊥ : EReal) ≤ σ) hστ'
    have e2 : chance G (.within ⊥ τ k) = p k := hμ k
    have e3 := within_le hGl k (bot_le : (⊥ : EReal) ≤ σ)
    rw [(hGl k).surv_bot, others_bot hGl, mul_one] at e3
    have e4 : free G τ ≤ surv (G k) τ := by
      rw [free_eq G k]; exact mul_le_of_le_one_right ((hGl k).surv_nonneg _) (others_le_one hGl k _)
    have e5 := hsteep k (μ k) (by rw [← hfree]; exact e4)
    have e6 : 1 - ε ≤ surv (G k) σ := e5
    show p k - ε ≤ chance G (.within σ τ k)
    linarith
  refine absurd (hbest G hG) (not_le.mpr (h2.trans_le ?_))
  refine Finset.prod_le_prod₀ (fun i _ => rpow_nonneg ?_ _) fun i _ => rpow_le_rpow ?_ ?_ (hn i).le
  · simp only [low]
    split
    exacts [le_rfl, by linarith, by linarith [h3 ‹K›], Finset.sum_nonneg fun k _ => by linarith [h3 k]]
  · simp only [low]
    split
    exacts [le_rfl, by linarith, by linarith [h3 ‹K›], Finset.sum_nonneg fun k _ => by linarith [h3 k]]
  · have hR := (hrow i).2
    rw [hval hGl i]
    simp only [low]
    cases e : (rows i).seen with
    | «at» y k => exact absurd e (hat i y k)
    | running y => rw [e] at hR; obtain rfl : y = τ := hR; exact hfree.ge
    | within l r k => rw [e] at hR; obtain ⟨rfl, rfl⟩ := hR; exact hqG k
    | unknown l r =>
      rw [e] at hR; obtain ⟨rfl, rfl⟩ := hR
      simp only [chance]
      rw [(hq hGl).2, add_sub_cancel_right]
      exact Finset.sum_le_sum fun k _ => hqG k

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.one_window_none
