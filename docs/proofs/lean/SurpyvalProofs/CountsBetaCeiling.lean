import SurpyvalProofs.CountsBetaSplit

/-!
# The BetaGeometric in windows: ceilings over a box

Theorem 29 (a) and (b) of `docs/proofs/counts.rst`. A box of a square is given by its corners `x₀ ≤ x₁`; an edge is a coordinate 0 of `x₀`.
-/

open Real Set Filter Topology

namespace Surpyval.CountsBetaCeiling

open CountsDefinitions CountsBetaParts CountsBetaSplit CountsConvexLogs

variable {rows : List Row} {N : ℕ} {q : Square} {w : Way} {x x' x0 x1 : ℝ × ℝ}

/-- The ways fit the box from `x₀` to `x₁`: `A / h_j ≤ k_j ≤ 1`, and `R / (1 - R) ≤ K` for the sets written in the second way, of which there are none if the box has `A = 0` in it. -/
structure Fits (rows : List Row) (N : ℕ) (q : Square) (w : Way) (x0 x1 : ℝ × ℝ) : Prop where
  near : ∀ j < N, ∀ x ∈ Icc x0 x1, Near q w.k j x
  odds : ∀ p ∈ sets rows, w.first p = false → ∀ x ∈ Icc x0 x1, rOf q p.1 p.2 x / (1 - rOf q p.1 p.2 x) ≤ w.K p
  edge : q.A x0 = 0 → ∀ p ∈ sets rows, w.first p = true

/-- The page's condition for a finite `W`: the box has no point with `A = B = 0`, or no unit was seen from the start in an open window. -/
def Finite0 (rows : List Row) (q : Square) (x0 : ℝ × ℝ) : Prop := 0 < hOf q 0 x0 ∨ ∀ r ∈ rows, r.e = 0 → r.d ≠ ⊤

/-! ## The weights where every set is written in the first way -/

lemma ofA_nonneg (hr : ∀ r ∈ rows, r.Legal) (h : ∀ p ∈ sets rows, w.first p = true) : 0 ≤ ofA rows w := by
  have e : ofA rows w = ∑ p ∈ sets rows, setWeight rows p * 1 := Finset.sum_congr rfl fun p hp => by rw [h p hp, mul_one]; rfl
  rw [e, sum_sets rows Finset.Subset.rfl fun _ => 1]
  refine List.sum_nonneg fun y hy => ?_
  obtain ⟨r, m, rfl⟩ := List.mem_map.mp hy
  refine mul_nonneg (hr r m).weight.le ?_
  by_cases hd : r.d = ⊤
  · simp only [hd, ne_eq, not_true, ite_false, sub_zero]; split_ifs <;> norm_num
  · simp [hd, ne_top_of_le_ne_top hd (hr r m).stop]

/-- Without a unit seen from the start in an open window, `log h_0` and `Ψ_0` have no weight. -/
lemma weights_zero (hr : ∀ r ∈ rows, r.Legal) (h : ∀ p ∈ sets rows, w.first p = true) (h0 : ∀ r ∈ rows, r.e = 0 → r.d ≠ ⊤) : ofH rows w 0 = 0 ∧ ofPsi rows w 0 = 0 := by
  have e : cut rows w 0 = ∑ p ∈ sets rows, setWeight rows p * if p.1 = 0 then 1 else 0 := Finset.sum_congr rfl fun p hp => by
    rw [h p hp]; simp only [Finset.mem_Icc, true_and, Nat.zero_le, and_true, Nat.le_zero, mul_ite, mul_one, mul_zero]
  have e2 : passed rows 0 = (rows.map fun r => if r.e = 0 ∧ 0 < r.s then r.n else 0).sum := by unfold passed; simp only [Nat.le_zero]
  have z : cut rows w 0 + passed rows 0 = 0 := by
    rw [e, e2, sum_sets rows Finset.Subset.rfl fun p => if p.1 = 0 then 1 else 0]
    clear e e2 h
    induction rows with
    | nil => simp
    | cons r rows ih =>
      have ih := ih (fun s hs => hr s (List.mem_cons_of_mem _ hs)) fun s hs => h0 s (List.mem_cons_of_mem _ hs)
      simp only [List.map_cons, List.sum_cons]
      have : r.n * ((if r.b ≠ ⊤ then (if r.s = 0 then (1 : ℝ) else 0) else 0) - if r.d ≠ ⊤ then (if r.e = 0 then (1 : ℝ) else 0) else 0) + (if r.e = 0 ∧ 0 < r.s then r.n else 0) = 0 := by
        have hl := hr r List.mem_cons_self
        by_cases he : r.e = 0
        · have hd := h0 r List.mem_cons_self he
          have hb := ne_top_of_le_ne_top hd hl.stop
          rcases Nat.eq_zero_or_pos r.s with hs | hs
          · simp [he, hd, hb, hs]
          · simp [he, hd, hb, hs, hs.ne']
        · have hs : r.s ≠ 0 := by have := hl.start; omega
          simp [he, hs]
      linarith
  have b : bent rows w 0 = 0 := by unfold bent; rw [z, max_self]; exact min_eq_right (passed_nonneg hr 0)
  refine ⟨by unfold ofH; rw [b, z, sub_zero], ?_⟩
  unfold ofPsi; rw [b, sub_zero]
  exact Finset.sum_eq_zero fun p hp => by simp [h p hp]

lemma bent_mem (hr : ∀ r ∈ rows, r.Legal) (j : ℕ) : 0 ≤ bent rows w j ∧ bent rows w j ≤ passed rows j := ⟨le_min (passed_nonneg hr j) (le_max_right _ _), min_le_left _ _⟩

/-! ## Neither part falls -/

lemma sideW_mono (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (h0 : Low x0) (hf : Fits rows N q w x0 x1) (fin : Finite0 rows q x0) (hx : x ∈ Icc x0 x1) (hx' : x' ∈ Icc x0 x1) (hle : x ≤ x') (ho : Off x') : sideW rows N w q x ≤ sideW rows N w q x' := by
  have lx : Low x := ⟨h0.1.trans hx.1.1, h0.2.trans hx.1.2⟩
  have A0 := (abt_low (q := q) h0).1
  have Ax : q.A x0 ≤ q.A x := (abt_mono hx.1).1
  have hh : ∀ j < N, max (-ofH rows w j) 0 = 0 ∧ max (-ofPsi rows w j) 0 = 0 ∨ 0 < hOf q j x := fun j hj => by
    rcases Nat.eq_zero_or_pos j with rfl | hj1
    · rcases fin with h | h
      · exact Or.inr (h.trans_le (h_mono hx.1))
      · rcases A0.eq_or_lt with a | a
        · obtain ⟨z1, z2⟩ := weights_zero hr (hf.edge a.symm) h
          left; rw [z1, z2]; simp
        · right; rw [h_eq]; exact add_pos_of_pos_of_nonneg (a.trans_le Ax) (g_nonneg lx)
    · exact Or.inr (h_pos_later lx hj1)
  unfold sideW side
  refine add_le_add (add_le_add ?_ (Finset.sum_le_sum fun j hj => add_le_add (add_le_add ?_ ?_) ?_)) (Finset.sum_le_sum fun p hp => ?_)
  · rcases A0.eq_or_lt with a | a
    · beta_reduce; rw [max_eq_right (by linarith [ofA_nonneg hr (hf.edge a.symm)])]; simp
    · exact mul_le_mul_of_nonneg_left (log_le_log (a.trans_le Ax) (abt_mono hle).1) (le_max_right _ _)
  · -- `log g_j` is in `C`
    have hj := Finset.mem_range.mp hj
    obtain ⟨b0, b1⟩ := bent_mem (w := w) hr j
    have := hf.near j hj x' hx'
    have k0 := near_nonneg this ho
    have : 0 ≤ ofG rows w j := by unfold ofG; nlinarith [mul_nonneg b0 k0]
    beta_reduce; rw [max_eq_right (by linarith)]; simp
  · have hj := Finset.mem_range.mp hj
    rcases hh j hj with ⟨h, -⟩ | h
    · beta_reduce; rw [h]; simp
    · exact mul_le_mul_of_nonneg_left (log_le_log h (h_mono hle)) (le_max_right _ _)
  · have hj := Finset.mem_range.mp hj
    rcases hh j hj with ⟨-, h⟩ | h
    · beta_reduce; rw [h]; simp
    · exact mul_le_mul_of_nonneg_left (psi_mono lx hle h (hf.near j hj x hx)) (le_max_right _ _)
  · obtain ⟨s1, s2⟩ := sets_le hr hN hp
    split_ifs with h
    · exact mul_le_mul_of_nonneg_left (log_le_log (m_pos s1 lx) (m_mono lx hle)) (le_max_right _ _)
    · have h : w.first p = false := by simpa using h
      have a : 0 < q.A x0 := lt_of_le_of_ne A0 fun e => by have := hf.edge e.symm p hp; rw [h] at this; exact absurd this (by simp)
      exact mul_le_mul_of_nonneg_left (bigG_mono lx hle s1 ho (a.trans_le Ax) (fun j hj => hf.near j ((Finset.mem_Icc.mp hj).2.trans_lt s2) x hx) (hf.odds p hp h x hx)) (le_max_right _ _)

lemma sideC_mono (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (hf : Fits rows N q w x0 x1) (hx : x ∈ Icc x0 x1) (hle : x ≤ x') (ho : Off x) : sideC rows N w q x ≤ sideC rows N w q x' := by
  have ho' : Off x' := ⟨ho.1.trans_le hle.1, ho.2.trans_le hle.2⟩
  unfold sideC side
  refine add_le_add (add_le_add ?_ (Finset.sum_le_sum fun j hj => add_le_add (add_le_add ?_ ?_) ?_)) (Finset.sum_le_sum fun p hp => ?_)
  · exact mul_le_mul_of_nonneg_left (log_le_log (abt_off ho).1 (abt_mono hle).1) (le_max_right _ _)
  · exact mul_le_mul_of_nonneg_left (log_le_log (g_pos ho) (g_mono hle)) (le_max_right _ _)
  · exact mul_le_mul_of_nonneg_left (log_le_log (h_pos ho) (h_mono hle)) (le_max_right _ _)
  · exact mul_le_mul_of_nonneg_left (psi_mono ho.low hle (h_pos ho) (hf.near j (Finset.mem_range.mp hj) x hx)) (le_max_right _ _)
  · obtain ⟨s1, s2⟩ := sets_le hr hN hp
    split_ifs with h
    · exact mul_le_mul_of_nonneg_left (log_le_log (m_pos s1 ho.low) (m_mono ho.low hle)) (le_max_right _ _)
    · have h : w.first p = false := by simpa using h
      exact mul_le_mul_of_nonneg_left (bigG_mono ho.low hle s1 ho' (abt_off ho).1 (fun j hj => hf.near j ((Finset.mem_Icc.mp hj).2.trans_lt s2) x hx) (hf.odds p hp h x hx)) (le_max_right _ _)

/-! ## Both are convex -/

lemma side_convex {D : Set (ℝ × ℝ)} (hD : Convex ℝ D) (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (hf : Fits rows N q w x0 x1) (hs : ∀ z ∈ D, ex z ∈ Icc x0 x1) {σ : ℝ → ℝ} (hσ : ∀ c, 0 ≤ σ c) : ConvexOn ℝ D fun z => side σ rows N w q (ex z) := by
  have a := (betaGeo_logs_convex q)
  have sub : ∀ {f : ℝ × ℝ → ℝ}, ConvexOn ℝ univ f → ConvexOn ℝ D f := fun h => h.subset (subset_univ _) hD
  unfold side
  refine ((sub a.1.1).smul (hσ _)).add (sum_convex hD fun j hj => (((sub (a.2.1 j).1).smul (hσ _)).add ((sub (a.2.2.1 j).1).smul (hσ _))).add ((psi_convex hD fun z hz => hf.near j (Finset.mem_range.mp hj) _ (hs z hz)).smul (hσ _))) |>.add (sum_convex hD fun p hp => ?_)
  obtain ⟨s1, s2⟩ := sets_le hr hN hp
  by_cases h : w.first p = true
  · simp only [h, ite_true]; exact (sub (a.2.2.2 p.1 p.2 s1).1).smul (hσ _)
  · have h' : w.first p = false := by simpa using h
    simp only [h, ite_false]
    exact (bigG_convex hD s1 (fun z hz j hj => hf.near j ((Finset.mem_Icc.mp hj).2.trans_lt s2) _ (hs z hz)) fun z hz => hf.odds p hp h' _ (hs z hz)).smul (hσ _)

/-- **`C` and `W`** are convex in `(u, v)` on a box that touches no edge, or on the part of one that is on none, and fall in neither. -/
theorem betaGeo_sides_convex {D : Set (ℝ × ℝ)} (hD : Convex ℝ D) (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (h0 : Low x0) (hf : Fits rows N q w x0 x1) (fin : Finite0 rows q x0) (hs : ∀ z ∈ D, ex z ∈ Icc x0 x1) :
    (ConvexOn ℝ D (fun z => sideC rows N w q (ex z)) ∧ MonotoneOn (fun z => sideC rows N w q (ex z)) D) ∧ ConvexOn ℝ D (fun z => sideW rows N w q (ex z)) ∧ MonotoneOn (fun z => sideW rows N w q (ex z)) D :=
  ⟨⟨side_convex hD hr hN hf hs fun _ => le_max_right _ _, fun z hz _ _ h => sideC_mono hr hN hf (hs z hz) (ex_mono h) (ex_off z)⟩, side_convex hD hr hN hf hs fun _ => le_max_right _ _, fun z hz z' hz' h => sideW_mono hr hN h0 hf fin (hs z hz) (hs z' hz') (ex_mono h) (ex_off z')⟩

/-! ## The tangent planes -/

/-- A tangent plane of a convex function is nowhere above it. -/
lemma tangent_below {D : Set (ℝ × ℝ)} {f : ℝ × ℝ → ℝ} (hf : ConvexOn ℝ D f) {p z : ℝ × ℝ} (hp : p ∈ D) (hz : z ∈ D) {L : ℝ × ℝ →L[ℝ] ℝ} (hL : HasFDerivAt f L p) : f p + L (z - p) ≤ f z := by
  have d : HasDerivAt (fun t : ℝ => f (p + t • (z - p))) (L (z - p)) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => p + t • (z - p)) (z - p) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (z - p)).const_add p
    have h2 : HasFDerivAt f L (p + (0 : ℝ) • (z - p)) := by simpa using hL
    exact h2.comp_hasDerivAt 0 h1
  have s := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => (ne_of_gt ht : t ≠ 0)))
  have le : L (z - p) ≤ f z - f p := by
    refine le_of_tendsto s ?_
    filter_upwards [Ioo_mem_nhdsGT (zero_lt_one : (0 : ℝ) < 1)] with t ht
    have h := hf.2 hp hz (sub_nonneg.mpr ht.2.le) ht.1.le (by ring : 1 - t + t = 1)
    have e : (1 - t) • p + t • z = p + t • (z - p) := by module
    rw [e] at h
    simp only [smul_eq_mul] at h
    rw [slope_def_field, zero_smul, add_zero, sub_zero, div_le_iff₀ ht.1]
    linarith
  linarith

/-! ## Theorem 29 (a) and (b) -/

/-- **Theorem 29 (b)** of counts.rst: at most `C` at the far corner less `W` at the near one, which can be on one edge or on two. -/
theorem betaGeo_ceiling_ends (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (h0 : Low x0) (hf : Fits rows N q w x0 x1) (fin : Finite0 rows q x0) (hx : x ∈ Icc x0 x1) (ho : Off x) : ell rows N q x ≤ sideC rows N w q x1 - sideW rows N w q x0 := by
  rw [betaGeo_two_parts hr hN w ho]
  have h01 := hx.1.trans hx.2
  linarith [sideC_mono hr hN hf hx hx.2 ho, sideW_mono hr hN h0 hf fin ⟨le_rfl, h01⟩ hx hx.1 ho]

/-- `C` less a plane, on the box between two points off the edges. -/
lemma less_plane (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (hf : Fits rows N q w x0 x1) {a b : ℝ × ℝ} (ha : a ∈ Icc x0 x1) (hb : b ∈ Icc x0 x1) (oa : Off a) {c cu cv M : ℝ}
    (hM : ∀ s ∈ ({a.1, b.1} : Set ℝ), ∀ t ∈ ({a.2, b.2} : Set ℝ), sideC rows N w q (s, t) - (c + cu * log s + cv * log t) ≤ M) (hx : x ∈ Icc a b) : sideC rows N w q x - (c + cu * log x.1 + cv * log x.2) ≤ M := by
  have ob : Off b := ⟨oa.1.trans_le (hx.1.1.trans hx.2.1), oa.2.trans_le (hx.1.2.trans hx.2.2)⟩
  have o : Off x := ⟨oa.1.trans_le hx.1.1, oa.2.trans_le hx.1.2⟩
  have K : Convex ℝ (Icc (log a.1) (log b.1) ×ˢ Icc (log a.2) (log b.2)) := (convex_Icc _ _).prod (convex_Icc _ _)
  have ins : ∀ z ∈ Icc (log a.1) (log b.1) ×ˢ Icc (log a.2) (log b.2), ex z ∈ Icc x0 x1 := fun z hz => by
    have i1 := exp_le_exp.mpr hz.1.1
    have i2 := exp_le_exp.mpr hz.1.2
    have i3 := exp_le_exp.mpr hz.2.1
    have i4 := exp_le_exp.mpr hz.2.2
    rw [exp_log] at i1 i2 i3 i4
    · exact ⟨ha.1.trans ⟨i1, i3⟩, le_trans ⟨i2, i4⟩ hb.2⟩
    all_goals first | exact oa.1 | exact oa.2 | exact ob.1 | exact ob.2
  have cv1 : ConvexOn ℝ (Icc (log a.1) (log b.1) ×ˢ Icc (log a.2) (log b.2)) fun z => sideC rows N w q (ex z) - (c + cu * z.1 + cv * z.2) := by
    refine (side_convex K hr hN hf ins fun _ => le_max_right _ _).sub ⟨K, fun x _ y _ s t _ _ hst => le_of_eq ?_⟩
    simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
    linear_combination c * hst
  have := corner_highest cv1 (M := M) ?_ ?_ ?_ ?_ (x := (log x.1, log x.2)) ⟨⟨log_le_log oa.1 hx.1.1, log_le_log o.1 hx.2.1⟩, log_le_log oa.2 hx.1.2, log_le_log o.2 hx.2.2⟩
  · simpa only [ex, exp_log o.1, exp_log o.2] using this
  all_goals simp only [ex, exp_log oa.1, exp_log oa.2, exp_log ob.1, exp_log ob.2]
  · exact hM a.1 (by simp) a.2 (by simp)
  · exact hM a.1 (by simp) b.2 (by simp)
  · exact hM b.1 (by simp) a.2 (by simp)
  · exact hM b.1 (by simp) b.2 (by simp)

/-- **Theorem 29 (a)** of counts.rst on a box that touches no edge: at most the highest value of `C - Λ` at the four corners, for a plane `Λ` in `(u, v)` that is nowhere above `W`, such as a tangent plane (`tangent_below`). -/
theorem betaGeo_ceiling_plane (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (h0 : Off x0) (hf : Fits rows N q w x0 x1) {c cu cv M : ℝ} (hW : ∀ y ∈ Icc x0 x1, c + cu * log y.1 + cv * log y.2 ≤ sideW rows N w q y)
    (hM : ∀ s ∈ ({x0.1, x1.1} : Set ℝ), ∀ t ∈ ({x0.2, x1.2} : Set ℝ), sideC rows N w q (s, t) - (c + cu * log s + cv * log t) ≤ M) (hx : x ∈ Icc x0 x1) : ell rows N q x ≤ M := by
  have o : Off x := ⟨h0.1.trans_le hx.1.1, h0.2.trans_le hx.1.2⟩
  have h01 := hx.1.trans hx.2
  rw [betaGeo_two_parts hr hN w o]
  linarith [hW x hx, less_plane hr hN hf (a := x0) (b := x1) ⟨le_rfl, h01⟩ ⟨h01, le_rfl⟩ h0 hM hx]

/-- **Theorem 29 (a)** of counts.rst on a box with a side at `u = -∞`: the corners are those of the far side, and `Λ` is level across the edge and nowhere above `W` on it. -/
theorem betaGeo_ceiling_edge_u (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (h1 : x0.1 = 0) (h2 : 0 < x0.2) (hf : Fits rows N q w x0 x1) (fin : Finite0 rows q x0) {c cv M : ℝ} (hW : ∀ t ∈ Icc x0.2 x1.2, c + cv * log t ≤ sideW rows N w q (0, t))
    (hM : ∀ t ∈ ({x0.2, x1.2} : Set ℝ), sideC rows N w q (x1.1, t) - (c + cv * log t) ≤ M) (hx : x ∈ Icc x0 x1) (ho : Off x) : ell rows N q x ≤ M := by
  have h01 := hx.1.trans hx.2
  have far : (x1.1, x.2) ∈ Icc x0 x1 := ⟨⟨h01.1, hx.1.2⟩, ⟨le_rfl, hx.2.2⟩⟩
  have on : ((0 : ℝ), x.2) ∈ Icc x0 x1 := ⟨⟨h1.le, hx.1.2⟩, ⟨h1 ▸ h01.1, hx.2.2⟩⟩
  have near : (x1.1, x0.2) ∈ Icc x0 x1 := ⟨⟨h01.1, le_rfl⟩, ⟨le_rfl, h01.2⟩⟩
  rw [betaGeo_two_parts hr hN w ho]
  have i1 := sideC_mono hr hN hf hx (show x ≤ (x1.1, x.2) from ⟨hx.2.1, le_rfl⟩) ho
  have i2 := sideW_mono hr hN ⟨h1.ge, h2.le⟩ hf fin on hx ⟨ho.1.le, le_rfl⟩ ho
  have i3 := less_plane hr hN hf (cu := 0) near ⟨h01, le_rfl⟩ ⟨ho.1.trans_le hx.2.1, h2⟩ (c := c) (cv := cv) (M := M) (x := (x1.1, x.2)) (fun s hs t ht => by
    have : s = x1.1 := by simpa using hs
    subst this; rw [zero_mul, add_zero]; exact hM t ht) ⟨⟨le_rfl, hx.1.2⟩, ⟨le_rfl, hx.2.2⟩⟩
  simp only [zero_mul, add_zero] at i3
  linarith [hW x.2 ⟨hx.1.2, hx.2.2⟩]

/-- **Theorem 29 (a)** of counts.rst on a box with a side at `v = -∞`. -/
theorem betaGeo_ceiling_edge_v (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (h1 : 0 < x0.1) (h2 : x0.2 = 0) (hf : Fits rows N q w x0 x1) (fin : Finite0 rows q x0) {c cu M : ℝ} (hW : ∀ s ∈ Icc x0.1 x1.1, c + cu * log s ≤ sideW rows N w q (s, 0))
    (hM : ∀ s ∈ ({x0.1, x1.1} : Set ℝ), sideC rows N w q (s, x1.2) - (c + cu * log s) ≤ M) (hx : x ∈ Icc x0 x1) (ho : Off x) : ell rows N q x ≤ M := by
  have h01 := hx.1.trans hx.2
  have on : (x.1, (0 : ℝ)) ∈ Icc x0 x1 := ⟨⟨hx.1.1, h2.le⟩, ⟨hx.2.1, h2 ▸ h01.2⟩⟩
  have near : (x0.1, x1.2) ∈ Icc x0 x1 := ⟨⟨le_rfl, h01.2⟩, ⟨h01.1, le_rfl⟩⟩
  rw [betaGeo_two_parts hr hN w ho]
  have i1 := sideC_mono hr hN hf hx (show x ≤ (x.1, x1.2) from ⟨le_rfl, hx.2.2⟩) ho
  have i2 := sideW_mono hr hN ⟨h1.le, h2.ge⟩ hf fin on hx ⟨le_rfl, ho.2.le⟩ ho
  have i3 := less_plane hr hN hf (cv := 0) near ⟨h01, le_rfl⟩ ⟨h1, ho.2.trans_le hx.2.2⟩ (c := c) (cu := cu) (M := M) (x := (x.1, x1.2)) (fun s hs t ht => by
    have : t = x1.2 := by simpa using ht
    subst this; rw [zero_mul, add_zero]; exact hM s hs) ⟨⟨hx.1.1, le_rfl⟩, ⟨hx.2.1, le_rfl⟩⟩
  simp only [zero_mul, add_zero] at i3
  linarith [hW x.1 ⟨hx.1.1, hx.2.1⟩]

end Surpyval.CountsBetaCeiling

#print axioms Surpyval.CountsBetaCeiling.betaGeo_sides_convex
#print axioms Surpyval.CountsBetaCeiling.betaGeo_ceiling_ends
#print axioms Surpyval.CountsBetaCeiling.betaGeo_ceiling_plane
#print axioms Surpyval.CountsBetaCeiling.betaGeo_ceiling_edge_u
#print axioms Surpyval.CountsBetaCeiling.betaGeo_ceiling_edge_v
