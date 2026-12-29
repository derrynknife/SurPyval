import SurpyvalProofs.FirstPageExists

/-!
# Units found failed and units still running only: Theorem 3

The page "Proofs That a Fit Has a Solution", Theorem 3: where every row is a unit found failed or a unit still running, there is
a single highest point exactly if no single time explains every row and the units found failed have the later mean time.
-/

open Real Set Filter Topology

namespace Surpyval.FirstPageLooked

open FirstPageLaw FirstPageRows FirstPageExists

variable (L : Law)

/-! ## The rows -/

/-- A unit found failed by the time `r`, or one still running at the time `l`. -/
def Looked (row : TimeRow) : Prop :=
  match row.seen with
  | .at _ => False
  | .within l r => l = ⊥ ∨ r = ⊤

/-- The weight of a row of units found failed, and 0 for any other. -/
noncomputable def foundW (row : TimeRow) : ℝ :=
  match row.seen with
  | .within ⊥ _ => row.n
  | _ => 0

/-- The weight of a row of units still running, and 0 for any other. -/
noncomputable def runW (row : TimeRow) : ℝ :=
  match row.seen with
  | .within _ ⊤ => row.n
  | _ => 0

/-- The time at which the units were looked at. -/
noncomputable def lookTime (row : TimeRow) : ℝ :=
  match row.seen with
  | .at y => y
  | .within ⊥ r => r.toReal
  | .within l _ => l.toReal

/-- `ū`, the mean time of the units found failed, by weight. -/
noncomputable def meanFound (rows : List TimeRow) : ℝ :=
  (rows.map fun r => foundW r * lookTime r).sum / (rows.map foundW).sum

/-- `v̄`, the mean time of the units still running, by weight. -/
noncomputable def meanRunning (rows : List TimeRow) : ℝ :=
  (rows.map fun r => runW r * lookTime r).sum / (rows.map runW).sum

/-- The two kinds of row. -/
lemma kinds {row : TimeRow} (h : row.Legal) (hl : Looked row) :
    (row.seen = .within ⊥ (lookTime row : ℝ) ∧ foundW row = row.n ∧ runW row = 0) ∨
    (row.seen = .within (lookTime row : ℝ) ⊤ ∧ foundW row = 0 ∧ runW row = row.n) := by
  obtain ⟨seen, n⟩ := row
  obtain ⟨-, h⟩ := h
  cases seen with
  | «at» y => exact absurd hl id
  | within l r =>
    obtain ⟨hlr, hall⟩ := h
    rcases hl with rfl | rfl
    · left
      induction r with
      | bot => exact absurd hlr (lt_irrefl _)
      | top => exact absurd ⟨rfl, rfl⟩ hall
      | coe r => exact ⟨rfl, rfl, rfl⟩
    · right
      induction l with
      | bot => exact absurd ⟨rfl, rfl⟩ hall
      | top => exact absurd hlr (lt_irrefl _)
      | coe l => exact ⟨rfl, rfl, rfl⟩

/-- What such a row adds, at every `a` and every `b`. -/
lemma value_looked {row : TimeRow} (h : row.Legal) (hl : Looked row) (a b : ℝ) :
    row.value L a b = foundW row * log (L.F (b * lookTime row - a)) + runW row * log (1 - L.F (b * lookTime row - a)) := by
  rcases kinds h hl with ⟨e, e1, e2⟩ | ⟨e, e1, e2⟩ <;>
  · rw [e1, e2, TimeRow.value, e]
    simp only [place_bot, place_top, place_coe, Law.chance, Law.Fe_coe, Law.Fe_bot, Law.Fe_top]; ring_nf

lemma foundW_nonneg {row : TimeRow} (h : row.Legal) (hl : Looked row) : 0 ≤ foundW row := by
  rcases kinds h hl with ⟨-, e, -⟩ | ⟨-, e, -⟩ <;> rw [e]
  exact h.1.le

lemma runW_nonneg {row : TimeRow} (h : row.Legal) (hl : Looked row) : 0 ≤ runW row := by
  rcases kinds h hl with ⟨-, -, e⟩ | ⟨-, -, e⟩ <;> rw [e]
  exact h.1.le

/-! ## The two tangents -/

/-- A function whose slope falls strictly lies strictly below its tangents. -/
lemma below_tangent {G G' : ℝ → ℝ} (hd : ∀ w, HasDerivAt G (G' w) w) (ha : StrictAnti G') {p w : ℝ} (hne : w ≠ p) :
    G w < G p + G' p * (w - p) := by
  have hc : Continuous G := continuous_iff_continuousAt.mpr fun x => (hd x).continuousAt
  rcases lt_or_gt_of_ne hne with hw | hw
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope G G' hw hc.continuousOn fun x _ => hd x
    have := ha hc.2
    rw [eq_div_iff (by linarith)] at e
    nlinarith
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope G G' hw hc.continuousOn fun x _ => hd x
    have := ha hc.1
    rw [eq_div_iff (by linarith)] at e
    nlinarith

lemma hasDeriv_logF (w : ℝ) : HasDerivAt (fun w => log (L.F w)) (L.φ w / L.F w) w := (L.hasDeriv_F w).log (L.F_pos w).ne'

lemma hasDeriv_logS (w : ℝ) : HasDerivAt (fun w => log (1 - L.F w)) (-(L.φ w / (1 - L.F w))) w := by
  have := ((L.hasDeriv_F w).const_sub 1).log (sub_pos.mpr (L.F_lt_one w)).ne'
  exact this.congr_deriv (by ring)

lemma falls_logF : StrictAnti fun w => L.φ w / L.F w := by
  refine strictAnti_of_hasDerivAt_neg (fun w => (L.hasDeriv_φ w).div (L.hasDeriv_F w) (L.F_pos w).ne') fun w => ?_
  refine div_neg_of_neg_of_pos ?_ (pow_pos (L.F_pos w) 2)
  have := mul_pos (L.φ_pos w) (sub_pos.mpr (L.rise_bot w))
  nlinarith

lemma falls_logS : StrictAnti fun w => -(L.φ w / (1 - L.F w)) := by
  have hs : ∀ w, 0 < 1 - L.F w := fun w => sub_pos.mpr (L.F_lt_one w)
  refine strictAnti_of_hasDerivAt_neg
    (fun w => ((L.hasDeriv_φ w).div ((L.hasDeriv_F w).const_sub 1) (hs w).ne').neg) fun w => ?_
  refine neg_neg_of_pos (div_pos ?_ (pow_pos (hs w) 2))
  have := mul_pos (L.φ_pos w) (show 0 < L.φ w + L.h' w * (1 - L.F w) by linarith [L.rise_top w])
  nlinarith

/-! ## The flat laws -/

section
variable {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) (hl : ∀ row ∈ rows, Looked row)
include h hl

lemma ell_looked (p : ℝ × ℝ) : ell L rows p = ∑ i : Fin rows.length,
    (foundW rows[i] * log (L.F (p.2 * lookTime rows[i] - p.1)) + runW rows[i] * log (1 - L.F (p.2 * lookTime rows[i] - p.1))) := by
  rw [ell_eq]
  exact Finset.sum_congr rfl fun i _ => value_looked L (h _ (List.getElem_mem _)) (hl _ (List.getElem_mem _)) _ _

lemma continuous_ell : Continuous (ell L rows) := by
  rw [show ell L rows = _ from funext (ell_looked L h hl)]
  refine continuous_finsetSum _ fun i _ => ?_
  have c : Continuous fun p : ℝ × ℝ => L.F (p.2 * lookTime rows[i] - p.1) := L.continuous_F.comp (by fun_prop)
  exact (continuous_const.mul (c.log fun p => (L.F_pos _).ne')).add
    (continuous_const.mul ((continuous_const.sub c).log fun p => (sub_pos.mpr (L.F_lt_one _)).ne'))

/-- If no time explains every row there are rows of both kinds. -/
lemma both_kinds (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) :
    (∃ row ∈ rows, row.seen = .within ⊥ (lookTime row : ℝ)) ∧ ∃ row ∈ rows, row.seen = .within (lookTime row : ℝ) ⊤ := by
  constructor
  · by_contra! hc
    -- all are running: a late time explains them
    obtain ⟨M, hM⟩ := (rows.map lookTime).toFinset.bddAbove
    refine hn ⟨M, fun row hr => ?_⟩
    rcases kinds (h row hr) (hl row hr) with ⟨e, -⟩ | ⟨e, -⟩
    · exact absurd e (hc row hr)
    · have : lookTime row ≤ M := hM (by simpa using ⟨row, hr, rfl⟩)
      unfold TimeRow.Explained; rw [e]
      exact ⟨EReal.coe_le_coe_iff.mpr this, le_top⟩
  · by_contra! hc
    obtain ⟨M, hM⟩ := (rows.map lookTime).toFinset.bddBelow
    refine hn ⟨M, fun row hr => ?_⟩
    rcases kinds (h row hr) (hl row hr) with ⟨e, -⟩ | ⟨e, -⟩
    · have : M ≤ lookTime row := hM (by simpa using ⟨row, hr, rfl⟩)
      unfold TimeRow.Explained; rw [e]
      exact ⟨bot_le, EReal.coe_le_coe_iff.mpr this⟩
    · exact absurd e (hc row hr)

lemma weights_pos (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) :
    0 < ∑ i : Fin rows.length, foundW rows[i] ∧ 0 < ∑ i : Fin rows.length, runW rows[i] := by
  obtain ⟨⟨r₁, m₁, e₁⟩, r₂, m₂, e₂⟩ := both_kinds h hl hn
  constructor
  · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp m₁
    refine Finset.sum_pos' (fun j _ => foundW_nonneg (h _ (List.getElem_mem _)) (hl _ (List.getElem_mem _)))
      ⟨⟨i, hi⟩, Finset.mem_univ _, ?_⟩
    rcases kinds (h _ m₁) (hl _ m₁) with ⟨-, e, -⟩ | ⟨e, -, -⟩
    · exact e ▸ (h _ m₁).1
    · rw [e] at e₁; simp at e₁
  · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp m₂
    refine Finset.sum_pos' (fun j _ => runW_nonneg (h _ (List.getElem_mem _)) (hl _ (List.getElem_mem _)))
      ⟨⟨i, hi⟩, Finset.mem_univ _, ?_⟩
    rcases kinds (h _ m₂) (hl _ m₂) with ⟨e, -, -⟩ | ⟨-, -, e⟩
    · rw [e] at e₂; simp at e₂
    · exact e ▸ (h _ m₂).1

set_option maxHeartbeats 1000000 in
/-- The best flat law `(a₀, 0)`: its tangent plane, of which the slope in `a` is 0 and that in `b` is a number above 0 times
`ū - v̄`. -/
lemma best_flat (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) : ∃ a₀ s : ℝ, 0 < s ∧
    (∀ p : ℝ × ℝ, 0 ≤ p.2 → ell L rows p ≤ ell L rows (a₀, 0) + p.2 * (s * (meanFound rows - meanRunning rows))) ∧
    (∀ p ∈ half, ell L rows p < ell L rows (a₀, 0) + p.2 * (s * (meanFound rows - meanRunning rows))) ∧
    HasDerivAt (fun b => ell L rows (a₀, b)) (s * (meanFound rows - meanRunning rows)) 0 := by
  obtain ⟨hF, hR⟩ := weights_pos h hl hn
  set NF := ∑ i : Fin rows.length, foundW rows[i] with eNF
  set NR := ∑ i : Fin rows.length, runW rows[i] with eNR
  -- the place `w₀` at which the chance to have failed is the share that has
  obtain ⟨w₀, hw₀⟩ : ∃ w, L.F w = NF / (NF + NR) := by
    have h0 : 0 < NF / (NF + NR) := by positivity
    have h1 : NF / (NF + NR) < 1 := by rw [div_lt_one (by positivity)]; linarith
    obtain ⟨u, hu⟩ := (L.bot.eventually (gt_mem_nhds h0)).exists
    obtain ⟨v, hv⟩ := (L.top.eventually (lt_mem_nhds h1)).exists
    exact mem_range_of_exists_le_of_exists_ge L.continuous_F ⟨u, hu.le⟩ ⟨v, hv.le⟩
  have hS : 1 - L.F w₀ = NR / (NF + NR) := by rw [hw₀]; field_simp; ring
  have hφ := L.φ_pos w₀
  have eF : meanFound rows = (∑ i : Fin rows.length, foundW rows[i] * lookTime rows[i]) / NF := by
    rw [meanFound, eNF, ← Fin.sum_univ_fun_getElem rows foundW, ← Fin.sum_univ_fun_getElem rows fun r => foundW r * lookTime r]
    rfl
  have eR : meanRunning rows = (∑ i : Fin rows.length, runW rows[i] * lookTime rows[i]) / NR := by
    rw [meanRunning, eNR, ← Fin.sum_univ_fun_getElem rows runW, ← Fin.sum_univ_fun_getElem rows fun r => runW r * lookTime r]
    rfl
  -- the sum of the slopes
  have slopes : ∀ a b : ℝ, ∑ i : Fin rows.length, (foundW rows[i] * (L.φ w₀ / L.F w₀ * (b * lookTime rows[i] - a - w₀))
      + runW rows[i] * (-(L.φ w₀ / (1 - L.F w₀)) * (b * lookTime rows[i] - a - w₀)))
      = b * ((NF + NR) * L.φ w₀ * (meanFound rows - meanRunning rows)) := by
    intro a b
    have e : ∀ i : Fin rows.length, foundW rows[i] * (L.φ w₀ / L.F w₀ * (b * lookTime rows[i] - a - w₀))
        + runW rows[i] * (-(L.φ w₀ / (1 - L.F w₀)) * (b * lookTime rows[i] - a - w₀))
        = L.φ w₀ / L.F w₀ * b * (foundW rows[i] * lookTime rows[i]) - L.φ w₀ / L.F w₀ * (a + w₀) * foundW rows[i]
          - (L.φ w₀ / (1 - L.F w₀) * b * (runW rows[i] * lookTime rows[i]) - L.φ w₀ / (1 - L.F w₀) * (a + w₀) * runW rows[i]) :=
      fun i => by ring
    rw [Finset.sum_congr rfl fun i _ => e i, Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, ← eNF, ← eNR, eF, eR, hS, hw₀]
    field_simp
    ring
  have at0 : ∀ i : Fin rows.length, (0 : ℝ) * lookTime rows[i] - -w₀ = w₀ := fun i => by ring
  -- the tangent, row by row
  have tang : ∀ (p : ℝ × ℝ) (i : Fin rows.length),
      foundW rows[i] * log (L.F (p.2 * lookTime rows[i] - p.1)) + runW rows[i] * log (1 - L.F (p.2 * lookTime rows[i] - p.1))
      ≤ foundW rows[i] * log (L.F w₀) + runW rows[i] * log (1 - L.F w₀)
        + (foundW rows[i] * (L.φ w₀ / L.F w₀ * (p.2 * lookTime rows[i] - p.1 - w₀))
        + runW rows[i] * (-(L.φ w₀ / (1 - L.F w₀)) * (p.2 * lookTime rows[i] - p.1 - w₀))) ∧
      (p.2 * lookTime rows[i] - p.1 ≠ w₀ →
      foundW rows[i] * log (L.F (p.2 * lookTime rows[i] - p.1)) + runW rows[i] * log (1 - L.F (p.2 * lookTime rows[i] - p.1))
      < foundW rows[i] * log (L.F w₀) + runW rows[i] * log (1 - L.F w₀)
        + (foundW rows[i] * (L.φ w₀ / L.F w₀ * (p.2 * lookTime rows[i] - p.1 - w₀))
        + runW rows[i] * (-(L.φ w₀ / (1 - L.F w₀)) * (p.2 * lookTime rows[i] - p.1 - w₀)))) := by
    intro p i
    have hi : rows[i] ∈ rows := List.getElem_mem _
    have strict : p.2 * lookTime rows[i] - p.1 ≠ w₀ →
      foundW rows[i] * log (L.F (p.2 * lookTime rows[i] - p.1)) + runW rows[i] * log (1 - L.F (p.2 * lookTime rows[i] - p.1))
      < foundW rows[i] * log (L.F w₀) + runW rows[i] * log (1 - L.F w₀)
        + (foundW rows[i] * (L.φ w₀ / L.F w₀ * (p.2 * lookTime rows[i] - p.1 - w₀))
        + runW rows[i] * (-(L.φ w₀ / (1 - L.F w₀)) * (p.2 * lookTime rows[i] - p.1 - w₀))) := by
      intro hne
      have hw := (h _ hi).1
      have t1 := below_tangent (hasDeriv_logF L) (falls_logF L) hne
      have t2 := below_tangent (hasDeriv_logS L) (falls_logS L) hne
      rcases kinds (h _ hi) (hl _ hi) with ⟨-, e1, e2⟩ | ⟨-, e1, e2⟩ <;> rw [e1, e2]
      · have := mul_lt_mul_of_pos_left t1 hw; linarith
      · have := mul_lt_mul_of_pos_left t2 hw; linarith
    refine ⟨?_, strict⟩
    by_cases hne : p.2 * lookTime rows[i] - p.1 = w₀
    · rw [hne, sub_self]; simp
    · exact (strict hne).le
  have e0 : ell L rows (-w₀, 0) = ∑ i : Fin rows.length, (foundW rows[i] * log (L.F w₀) + runW rows[i] * log (1 - L.F w₀)) := by
    rw [ell_looked L h hl]; simp only [at0]
  refine ⟨-w₀, (NF + NR) * L.φ w₀, by positivity, fun p _ => ?_, fun p hp => ?_, ?_⟩
  · rw [e0, ← slopes p.1 p.2, ← Finset.sum_add_distrib, ell_looked L h hl]
    exact Finset.sum_le_sum fun i _ => (tang p i).1
  · rw [e0, ← slopes p.1 p.2, ← Finset.sum_add_distrib, ell_looked L h hl]
    -- some row is not at `w₀`: else one time explains all
    have : ∃ i : Fin rows.length, p.2 * lookTime rows[i] - p.1 ≠ w₀ := by
      by_contra! hc
      refine hn ⟨(w₀ + p.1) / p.2, fun row hr => ?_⟩
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hr
      have hp : 0 < p.2 := hp
      have : lookTime rows[i] = (w₀ + p.1) / p.2 := by
        rw [eq_div_iff hp.ne']; have := hc ⟨i, hi⟩; simp only [Fin.getElem_fin] at this; linarith
      unfold TimeRow.Explained
      rcases kinds (h _ hr) (hl _ hr) with ⟨e, -⟩ | ⟨e, -⟩ <;> rw [e, this]
      · exact ⟨bot_le, le_rfl⟩
      · exact ⟨le_rfl, le_top⟩
    obtain ⟨i, hi⟩ := this
    exact Finset.sum_lt_sum (fun i _ => (tang p i).1) ⟨i, Finset.mem_univ _, (tang p i).2 hi⟩
  · have hd : HasDerivAt (fun b => ∑ i : Fin rows.length, (foundW rows[i] * log (L.F (b * lookTime rows[i] - -w₀))
        + runW rows[i] * log (1 - L.F (b * lookTime rows[i] - -w₀))))
        (∑ i : Fin rows.length, (foundW rows[i] * (L.φ w₀ / L.F w₀ * lookTime rows[i])
        + runW rows[i] * (-(L.φ w₀ / (1 - L.F w₀)) * lookTime rows[i]))) 0 := by
      refine HasDerivAt.fun_sum fun i _ => ?_
      have l : HasDerivAt (fun b : ℝ => b * lookTime rows[i] - -w₀) (lookTime rows[i]) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (lookTime rows[i])).sub_const (-w₀)
      have d1 := hasDeriv_logF L (0 * lookTime rows[i] - -w₀)
      have d2 := hasDeriv_logS L (0 * lookTime rows[i] - -w₀)
      have c1 := (d1.comp (0 : ℝ) l).const_mul (foundW rows[i])
      have c2 := (d2.comp (0 : ℝ) l).const_mul (runW rows[i])
      rw [at0] at c1 c2
      exact c1.add c2
    have e : (fun b => ell L rows (-w₀, b)) = fun b => ∑ i : Fin rows.length,
        (foundW rows[i] * log (L.F (b * lookTime rows[i] - -w₀)) + runW rows[i] * log (1 - L.F (b * lookTime rows[i] - -w₀))) :=
      funext fun b => ell_looked L h hl (-w₀, b)
    rw [e]
    refine hd.congr_deriv ?_
    have := slopes (-w₀) 1
    rw [one_mul] at this
    rw [← this]
    exact Finset.sum_congr rfl fun i _ => by ring

/-! ## The level sets -/

/-- **Theorem 3** of "Proofs That a Fit Has a Solution", the step on which its second half rests: if no time explains every row,
the points with `b > 0` at which `ℓ` is at least `c` form a closed and bounded set, for every `c` above all flat laws. -/
theorem looked_level_compact (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) {c : ℝ} (hc : ∀ a, ell L rows (a, 0) < c) :
    IsCompact {p ∈ half | c ≤ ell L rows p} := by
  obtain ⟨A, B, C, T⟩ := exists_tails L
  obtain ⟨⟨r₁, m₁, e₁⟩, r₂, m₂, e₂⟩ := both_kinds h hl hn
  have hN : 0 ≤ (rows.map TimeRow.n).sum := List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    exact (h row hr).1.le
  refine IsSeqCompact.isCompact fun u hu => ?_
  obtain ⟨⟨β, α, m⟩, -, ψ, hψ, ht⟩ := isCompact_univ.tendsto_subseq (x := fun k =>
    ((((u k).2 : ℝ) : EReal), (((u k).1 : ℝ) : EReal), (((u k).1 / (u k).2 : ℝ) : EReal))) fun _ => mem_univ _
  rw [nhds_prod_eq, nhds_prod_eq] at ht
  have t1 : Tendsto (fun k => (((u (ψ k)).2 : ℝ) : EReal)) atTop (𝓝 β) := tendsto_fst.comp ht
  have t2 : Tendsto (fun k => (((u (ψ k)).1 : ℝ) : EReal)) atTop (𝓝 α) := tendsto_fst.comp (tendsto_snd.comp ht)
  have t3 : Tendsto (fun k => (((u (ψ k)).1 / (u (ψ k)).2 : ℝ) : EReal)) atTop (𝓝 m) :=
    tendsto_snd.comp (tendsto_snd.comp ht)
  have hw : ∀ k, u (ψ k) ∈ half := fun k => (hu _).1
  have hcu : ∀ k, c ≤ ell L rows (u (ψ k)) := fun k => (hu _).2
  have hβ : 0 ≤ β := ge_of_tendsto' t1 fun k => EReal.coe_nonneg.mpr (le_of_lt (hw k))
  induction β with
  | bot => exact absurd hβ (by simp)
  | top =>
    exfalso
    refine no_gather T h (m := m) ?_ hw hcu (EReal.tendsto_coe_nhds_top_iff.mp t1) t3
    induction m with
    | coe t =>
      by_contra! hall
      refine hn ⟨t, fun row' hr' => ?_⟩
      have := hall row' hr'
      have hl' := hl row' hr'
      obtain ⟨seen, n⟩ := row'
      cases seen with
      | «at» y => exact absurd hl' id
      | within l r => exact (not_or.mp this).imp not_lt.mp not_lt.mp
    | top => exact ⟨r₁, m₁, by rw [e₁]; exact Or.inr (EReal.coe_lt_top _)⟩
    | bot => exact ⟨r₂, m₂, by rw [e₂]; exact Or.inl (EReal.bot_lt_coe _)⟩
  | coe β =>
    have t1 : Tendsto (fun k => (u (ψ k)).2) atTop (𝓝 β) := EReal.tendsto_coe.mp t1
    have hβ : 0 ≤ β := EReal.coe_nonneg.mp hβ
    -- a row that is far off when `D → ∞`
    have fin : ∀ row ∈ rows, ∀ D : ℕ → ℝ, (∀ k, Far (D k) (u (ψ k)) row) → Tendsto D atTop atTop → False := by
      intro row hrow D hf hD
      have hn0 := (h row hrow).1
      -- `log⁺ b` stays below a number
      obtain ⟨M, hM⟩ : ∃ M : ℝ, ∀ᶠ k in atTop, max 0 (log (u (ψ k)).2) ≤ M := by
        refine ⟨max 0 (log (β + 1)), ?_⟩
        filter_upwards [t1.eventually (gt_mem_nhds (show β < β + 1 by linarith))] with k hk
        exact max_le_max le_rfl (log_le_log (hw k) hk.le)
      have hv : ∀ᶠ k in atTop, ell L rows (u (ψ k)) ≤ (row.n + (rows.map TimeRow.n).sum) * (C + M) - row.n * B * D k := by
        filter_upwards [hD.eventually (eventually_ge_atTop 0), hM] with k hk hk'
        have a1 := ell_le T h hrow (hw k)
        have a2 := value_far T (h row hrow) (hw k) hk (hf k)
        have a3 := mul_le_mul_of_nonneg_left hk' (add_nonneg hn0.le hN)
        nlinarith
      have lim : Tendsto (fun k => (row.n + (rows.map TimeRow.n).sum) * (C + M) - row.n * B * D k) atTop atBot :=
        tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (hD.const_mul_atTop (mul_pos hn0 T.B_pos)))
      obtain ⟨k, h1, h2⟩ := (hv.and (lim.eventually (eventually_lt_atBot c))).exists
      linarith [hcu k]
    induction α with
    | top =>
      refine (fin r₁ m₁ (fun k => (u (ψ k)).1 - (u (ψ k)).2 * lookTime r₁) (fun k => ?_) ?_).elim
      · unfold Far; rw [e₁]
        intro w _ hw2
        have := EReal.coe_lt_coe_iff.mp hw2
        have := neg_abs_le w; linarith
      · simpa [sub_eq_add_neg] using (EReal.tendsto_coe_nhds_top_iff.mp t2).atTop_add (t1.mul_const (lookTime r₁)).neg
    | bot =>
      refine (fin r₂ m₂ (fun k => -(u (ψ k)).1 + (u (ψ k)).2 * lookTime r₂) (fun k => ?_) ?_).elim
      · unfold Far; rw [e₂]
        intro w hw1 _
        have := EReal.coe_lt_coe_iff.mp hw1
        have := le_abs_self w; linarith
      · exact (tendsto_neg_atBot_atTop.comp (EReal.tendsto_coe_nhds_bot_iff.mp t2)).atTop_add (t1.mul_const (lookTime r₂))
    | coe α =>
      have t2 : Tendsto (fun k => (u (ψ k)).1) atTop (𝓝 α) := EReal.tendsto_coe.mp t2
      have t : Tendsto (u ∘ ψ) atTop (𝓝 (α, β)) := t2.prodMk_nhds t1
      have hle : c ≤ ell L rows (α, β) := ge_of_tendsto' (((continuous_ell L h hl).tendsto (α, β)).comp t) hcu
      rcases hβ.eq_or_lt with rfl | hβ
      · exact absurd hle (not_le.mpr (hc α))
      · exact ⟨(α, β), ⟨hβ, hle⟩, ψ, hψ, t⟩

/-- If no time explains every row the finite ends are not all the same time. -/
lemma spread_of_looked (hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) : Spread rows := by
  obtain ⟨⟨r₁, m₁, e₁⟩, -⟩ := both_kinds h hl hn
  right
  by_contra! hc
  have ends : ∀ row ∈ rows, row.EndAt (lookTime row) := fun row hr => by
    unfold TimeRow.EndAt
    rcases kinds (h row hr) (hl row hr) with ⟨e, -⟩ | ⟨e, -⟩ <;> rw [e]
    · exact Or.inr rfl
    · exact Or.inl rfl
  refine hn ⟨lookTime r₁, fun row hr => ?_⟩
  have := hc row hr r₁ m₁ _ _ (ends row hr) (ends r₁ m₁)
  unfold TimeRow.Explained
  rcases kinds (h row hr) (hl row hr) with ⟨e, -⟩ | ⟨e, -⟩ <;> rw [e, this]
  · exact ⟨bot_le, le_rfl⟩
  · exact ⟨le_rfl, le_top⟩

/-- **Theorem 3** of "Proofs That a Fit Has a Solution". Every row is a unit found failed or a unit still running.
Then `ℓ` has a single highest point exactly if no single time explains every row and the mean time of the units found
failed is later than that of the units still running. -/
theorem looked_best_iff :
    (∃! p, p ∈ half ∧ ∀ q ∈ half, ell L rows q ≤ ell L rows p) ↔
      (¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t) ∧ meanRunning rows < meanFound rows := by
  constructor
  · rintro ⟨p, ⟨hp, htop⟩, hone⟩
    have hp' : 0 < p.2 := hp
    -- no time explains every row
    have hn : ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t := by
      rintro ⟨t, ht⟩
      have hin : ((p.1 + 1 * t, p.2 + 1) : ℝ × ℝ) ∈ half := show 0 < p.2 + 1 by linarith
      by_cases hx : ∃ row ∈ rows, row.Exact ∨ ∃ e, row.EndAt e ∧ e ≠ t
      · exact absurd (htop _ hin) (not_le.mpr (none_if_explained L h ht hx hp one_pos))
      · -- every end is `t`: a whole line of points is as high
        push Not at hx
        have same : ∀ i : Fin rows.length, lookTime rows[i] = t := fun i => by
          have hm : rows[i] ∈ rows := List.getElem_mem _
          refine (hx _ hm).2 _ ?_
          unfold TimeRow.EndAt
          rcases kinds (h _ hm) (hl _ hm) with ⟨e, -⟩ | ⟨e, -⟩ <;> rw [e]
          · exact Or.inr rfl
          · exact Or.inl rfl
        have e : ell L rows (p.1 + 1 * t, p.2 + 1) = ell L rows p := by
          rw [ell_looked L h hl, ell_looked L h hl]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [same, show (p.2 + 1) * t - (p.1 + 1 * t) = p.2 * t - p.1 by ring]
        have := hone _ ⟨hin, fun q hq => (htop q hq).trans e.symm.le⟩
        have := congrArg Prod.snd this
        simp at this
    refine ⟨hn, ?_⟩
    by_contra! hle
    obtain ⟨a₀, s, hs, -, hlt, -⟩ := best_flat L h hl hn
    have h1 : ell L rows p < ell L rows (a₀, 0) := by
      have := hlt p hp
      have : p.2 * (s * (meanFound rows - meanRunning rows)) ≤ 0 :=
        mul_nonpos_of_nonneg_of_nonpos hp'.le (mul_nonpos_of_nonneg_of_nonpos hs.le (by linarith))
      linarith
    -- the flat law is approached
    have ct : Tendsto (fun b : ℝ => ell L rows (a₀, b)) (𝓝[>] 0) (𝓝 (ell L rows (a₀, 0))) :=
      ((continuous_ell L h hl).comp (by fun_prop : Continuous fun b : ℝ => (a₀, b))).continuousAt.tendsto.mono_left
        nhdsWithin_le_nhds
    obtain ⟨b, hb1, hb2⟩ := ((ct.eventually (lt_mem_nhds h1)).and self_mem_nhdsWithin).exists
    exact absurd (htop (a₀, b) hb2) (not_le.mpr hb1)
  · rintro ⟨hn, hm⟩
    obtain ⟨a₀, s, hs, hle, -, hd⟩ := best_flat L h hl hn
    -- a point above every flat law
    obtain ⟨b, hb1, hb2⟩ : ∃ b : ℝ, 0 < b ∧ ell L rows (a₀, 0) < ell L rows (a₀, b) := by
      have hpos : 0 < s * (meanFound rows - meanRunning rows) := mul_pos hs (sub_pos.mpr hm)
      have t := (hasDerivAt_iff_tendsto_slope.mp hd).mono_left
        (nhdsWithin_mono 0 (fun t (ht : t ∈ Ioi (0 : ℝ)) => (ne_of_gt ht)))
      obtain ⟨b, h1, h2⟩ := ((t.eventually (lt_mem_nhds hpos)).and self_mem_nhdsWithin).exists
      have h2 : 0 < b := h2
      refine ⟨b, h2, ?_⟩
      rw [slope_def_field, sub_zero] at h1
      have := (div_pos_iff_of_pos_right h2).mp h1
      linarith
    have flat : ∀ a, ell L rows (a, 0) < ell L rows (a₀, b) := fun a => by
      have := hle (a, 0) le_rfl
      simp only [zero_mul, add_zero] at this
      linarith
    obtain ⟨p, ⟨hp, hpc⟩, hmax⟩ := (looked_level_compact L h hl hn flat).exists_isMaxOn
      ⟨(a₀, b), hb1, le_rfl⟩ (continuous_ell L h hl).continuousOn
    have top : ∀ q ∈ half, ell L rows q ≤ ell L rows p := fun q hq => by
      rcases le_total (ell L rows (a₀, b)) (ell L rows q) with hq' | hq'
      · exact hmax ⟨hq, hq'⟩
      · exact hq'.trans hpc
    refine ⟨p, ⟨hp, top⟩, fun q ⟨hq, hq'⟩ => ?_⟩
    by_contra hne
    have loc : IsLocalMax (ell L rows) p := by
      filter_upwards [isOpen_half.mem_nhds hp] with r hr using top r hr
    exact absurd (hq' p hp) (not_le.mpr (first_only_peak L h (spread_of_looked h hl hn) hp (Or.inl loc) q hq hne))
end

end Surpyval.FirstPageLooked

#print axioms Surpyval.FirstPageLooked.looked_level_compact
#print axioms Surpyval.FirstPageLooked.looked_best_iff
