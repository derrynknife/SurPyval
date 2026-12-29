import SurpyvalProofs.CountsBetaParts

/-!
# The BetaGeometric in windows: the log-likelihood as `C - W`

`docs/proofs/counts.rst`, after Theorem 28. The rows are added up by the trials passed and by the sets `(s, t)` of trials that a failure is known to be on, each `log (1 - R)` is written in the first way or in the second, and the terms go to `C` or to `W` by their signs.
-/

open Real Set Filter Topology

namespace Surpyval.CountsBetaSplit

open CountsDefinitions CountsLaws CountsTrials CountsWindowBeta CountsWindowBetaIff CountsBetaParts CountsConvexLogs

/-- `p_j`: the weight of the rows known to have passed the trial `j` in their windows. -/
noncomputable def passed (rows : List Row) (j : ℕ) : ℝ := (rows.map fun r => if r.e ≤ j ∧ j < r.s then r.n else 0).sum

/-- `m_{st}`: the weight of the rows with the set `(s, t)` that ends, less that of the windows with that set. -/
noncomputable def setWeight (rows : List Row) (p : ℕ × ℕ) : ℝ := (rows.map fun r => (if r.b ≠ ⊤ ∧ (r.s, r.b.toNat) = p then r.n else 0) - if r.d ≠ ⊤ ∧ (r.e, r.d.toNat) = p then r.n else 0).sum

/-- The sets `(s, t)` of the rows and of their windows. -/
def sets : List Row → Finset (ℕ × ℕ)
  | [] => ∅
  | r :: rows => (if r.b ≠ ⊤ then {(r.s, r.b.toNat)} else ∅) ∪ (if r.d ≠ ⊤ then {(r.e, r.d.toNat)} else ∅) ∪ sets rows

/-- All trials of the rows are among the first `N`. -/
def Within (N : ℕ) (rows : List Row) : Prop := ∀ r ∈ rows, r.s ≤ N ∧ (r.b ≠ ⊤ → r.b.toNat < N) ∧ (r.d ≠ ⊤ → r.d.toNat < N)

/-- The log-likelihood at a point of a square, added up by the trials and the sets. -/
noncomputable def ell (rows : List Row) (N : ℕ) (q : Square) (x : ℝ × ℝ) : ℝ := ∑ j ∈ Finset.range N, passed rows j * log (gOf q j x / hOf q j x) + ∑ p ∈ sets rows, setWeight rows p * log (1 - rOf q p.1 p.2 x)

variable {rows : List Row} {N : ℕ} {q : Square} {x x' : ℝ × ℝ}

lemma mem_sets {p : ℕ × ℕ} : p ∈ sets rows ↔ ∃ r ∈ rows, r.b ≠ ⊤ ∧ (r.s, r.b.toNat) = p ∨ r.d ≠ ⊤ ∧ (r.e, r.d.toNat) = p := by
  induction rows with
  | nil => simp [sets]
  | cons r rows ih =>
    have a : ∀ (c : Prop) [Decidable c] (y : ℕ × ℕ), p ∈ (if c then ({y} : Finset (ℕ × ℕ)) else ∅) ↔ c ∧ y = p := fun c _ y => by
      split_ifs with h
      · simp [h, eq_comm]
      · simp [h]
    simp only [sets, Finset.mem_union, a, ih, List.mem_cons, exists_eq_or_imp]

lemma sets_le (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) {p : ℕ × ℕ} (hp : p ∈ sets rows) : p.1 ≤ p.2 ∧ p.2 < N := by
  obtain ⟨r, m, ⟨h, rfl⟩ | ⟨h, rfl⟩⟩ := mem_sets.mp hp
  · refine ⟨?_, (hN r m).2.1 h⟩
    have := (hr r m).order; rw [← ENat.natCast_toNat h] at this; exact_mod_cast this
  · refine ⟨?_, (hN r m).2.2 h⟩
    have := ((Nat.cast_le (α := ℕ∞).mpr (hr r m).start).trans (hr r m).order).trans (hr r m).stop; rw [← ENat.natCast_toNat h] at this; exact_mod_cast this

/-- A sum over the sets, back in the rows. -/
lemma sum_sets (rows : List Row) {S : Finset (ℕ × ℕ)} (hS : sets rows ⊆ S) (φ : ℕ × ℕ → ℝ) : ∑ p ∈ S, setWeight rows p * φ p = (rows.map fun r => r.n * ((if r.b ≠ ⊤ then φ (r.s, r.b.toNat) else 0) - if r.d ≠ ⊤ then φ (r.e, r.d.toNat) else 0)).sum := by
  induction rows with
  | nil => simp [setWeight]
  | cons r rows ih =>
    have sub := fun p hp => hS (show p ∈ sets (r :: rows) by simp only [sets, Finset.mem_union]; exact Or.inr hp)
    have one : ∀ (c : Prop) [Decidable c] (y : ℕ × ℕ), (c → y ∈ S) → ∑ p ∈ S, (if c ∧ y = p then r.n else 0) * φ p = r.n * if c then φ y else 0 := fun c _ y h => by
      by_cases hc : c
      · simp only [hc, true_and, ite_true, ite_mul, zero_mul, Finset.sum_ite_eq, h hc]
      · simp [hc]
    have m1 : r.b ≠ ⊤ → (r.s, r.b.toNat) ∈ S := fun h => hS (mem_sets.mpr ⟨r, List.mem_cons_self, Or.inl ⟨h, rfl⟩⟩)
    have m2 : r.d ≠ ⊤ → (r.e, r.d.toNat) ∈ S := fun h => hS (mem_sets.mpr ⟨r, List.mem_cons_self, Or.inr ⟨h, rfl⟩⟩)
    have e : ∀ p, setWeight (r :: rows) p * φ p = (if r.b ≠ ⊤ ∧ (r.s, r.b.toNat) = p then r.n else 0) * φ p - (if r.d ≠ ⊤ ∧ (r.e, r.d.toNat) = p then r.n else 0) * φ p + setWeight rows p * φ p := fun p => by
      unfold setWeight; rw [List.map_cons, List.sum_cons]; ring
    simp only [e, Finset.sum_add_distrib, Finset.sum_sub_distrib, List.map_cons, List.sum_cons]
    rw [one _ _ m1, one _ _ m2, ih sub]; ring

lemma sum_passed (hN : ∀ r ∈ rows, r.s ≤ N) (φ : ℕ → ℝ) : ∑ j ∈ Finset.range N, passed rows j * φ j = (rows.map fun r => r.n * ∑ j ∈ Finset.Ico r.e r.s, φ j).sum := by
  induction rows with
  | nil => simp [passed]
  | cons r rows ih =>
    have e : ∀ j, passed (r :: rows) j * φ j = (if j ∈ Finset.Ico r.e r.s then r.n * φ j else 0) + passed rows j * φ j := fun j => by
      unfold passed; rw [List.map_cons, List.sum_cons, add_mul]; congr 1; simp only [Finset.mem_Ico, ite_mul, zero_mul]
    simp only [e, Finset.sum_add_distrib, List.map_cons, List.sum_cons]
    rw [ih fun s hs => hN s (List.mem_cons_of_mem _ hs), Finset.sum_ite_mem, Finset.mul_sum]
    congr 1
    refine Finset.sum_congr ?_ fun _ _ => rfl
    have := hN r List.mem_cons_self
    ext j; simp only [Finset.mem_inter, Finset.mem_range, Finset.mem_Ico]; omega

lemma passed_nonneg (hr : ∀ r ∈ rows, r.Legal) (j : ℕ) : 0 ≤ passed rows j := List.sum_nonneg fun y hy => by
  obtain ⟨r, m, rfl⟩ := List.mem_map.mp hy
  split_ifs <;> [exact (hr r m).weight.le; exact le_rfl]

/-! ## The log-likelihood of the member -/

/-- The member at a point of a square, as `(α, β)`. -/
noncomputable def memberAt (q : Square) (x : ℝ × ℝ) : ℝ × ℝ := (q.A x / q.T x, q.B x / q.T x)

lemma memberAt_mem (h : Off x) : memberAt q x ∈ Above := ⟨div_pos (abt_off h).1 (abt_off h).2.2, div_pos (abt_off h).2.1 (abt_off h).2.2⟩

lemma rho_at (h : Off x) (j : ℕ) : rho (memberAt q x).1 (memberAt q x).2 j = gOf q j x / hOf q j x := by
  have := (abt_off (q := q) h).2.2
  have h2 := h_pos (q := q) (j := j) h
  unfold rho memberAt
  have e1 : q.B x / q.T x + (j : ℝ) = gOf q j x / q.T x := by unfold gOf; field_simp
  have e2 : q.A x / q.T x + q.B x / q.T x + (j : ℝ) = hOf q j x / q.T x := by unfold hOf; field_simp
  simp only; rw [e1, e2, div_div_div_cancel_right₀ this.ne']

lemma row_log {α β : ℝ} (ha : 0 < α) (hb : 0 < β) {r : Row} (hr : r.Legal) : log (r.share (betaLaw α β)) = ∑ j ∈ Finset.Ico r.e r.s, log (rho α β j) + ((if r.b ≠ ⊤ then log (1 - ∏ j ∈ Finset.Icc r.s r.b.toNat, rho α β j) else 0) - if r.d ≠ ⊤ then log (1 - ∏ j ∈ Finset.Icc r.e r.d.toNat, rho α β j) else 0) := by
  have pos : ∀ A : Finset ℕ, 0 < ∏ j ∈ A, rho α β j := fun A => Finset.prod_pos fun j _ => (rho_mem ha hb j).1
  have hed : (r.e : ℕ∞) ≤ r.d := ((Nat.cast_le.mpr hr.start).trans hr.order).trans hr.stop
  have L := betaLaw_law ha hb
  have part : ∀ (s : ℕ) (b : ℕ∞), (s : ℕ∞) ≤ b → log (chance (betaLaw α β) s b) = log (∏ j ∈ Finset.range s, rho α β j) + if b ≠ ⊤ then log (1 - ∏ j ∈ Finset.Icc s b.toNat, rho α β j) else 0 := fun s b h => by
    have c := L.chance_pos h
    rw [betaLaw_eq ha hb, chance_byTrials _ h] at c ⊢
    by_cases hb : b = ⊤
    · simp [hb]
    · simp only [hb, ite_false, ne_eq, not_false_eq_true, ite_true] at c ⊢
      rw [log_mul (pos _).ne' (pos_of_mul_pos_right c (pos _).le).ne']
  unfold Row.share
  rw [log_div (L.chance_pos hr.order).ne' (L.chance_pos hed).ne', part _ _ hr.order, part _ _ hed, ← Finset.prod_range_mul_prod_Ico _ hr.start, log_mul (pos _).ne' (pos _).ne', log_prod fun j _ => (rho_mem ha hb j).1.ne' ]
  rw [log_prod (s := Finset.Ico r.e r.s) fun j _ => (rho_mem ha hb j).1.ne']; ring

/-- `ell` is the log-likelihood of the member. -/
lemma ell_eq (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (h : Off x) : logLik rows (betaLaw (memberAt q x).1 (memberAt q x).2) = ell rows N q x := by
  obtain ⟨ha, hb⟩ := memberAt_mem (q := q) h
  unfold ell logLik
  rw [sum_passed fun r m => (hN r m).1, sum_sets rows Finset.Subset.rfl fun p => log (1 - rOf q p.1 p.2 x)]
  have e : ∀ r ∈ rows, r.n * log (r.share (betaLaw (memberAt q x).1 (memberAt q x).2)) = r.n * ∑ j ∈ Finset.Ico r.e r.s, log (gOf q j x / hOf q j x) + r.n * ((if r.b ≠ ⊤ then log (1 - rOf q r.s r.b.toNat x) else 0) - if r.d ≠ ⊤ then log (1 - rOf q r.e r.d.toNat x) else 0) := fun r m => by
    rw [row_log ha hb (hr r m), mul_add]; simp only [rho_at h]; rfl
  rw [List.map_congr_left e]
  clear hr hN e
  induction rows with
  | nil => simp
  | cons r rows ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-! ## The ways and the two parts -/

/-- How a box is written: the sets that are written in the first way, and the numbers `K` and `k_j`. -/
structure Way where
  first : ℕ × ℕ → Bool
  K : ℕ × ℕ → ℝ
  k : ℕ → ℝ

/-- The weight that the first way puts on `-log h_j`. -/
noncomputable def cut (rows : List Row) (w : Way) (j : ℕ) : ℝ := ∑ p ∈ sets rows, if w.first p ∧ j ∈ Finset.Icc p.1 p.2 then setWeight rows p else 0

/-- The weight of the `log ρ_j` that are written as `-Ψ_j + k_j log g_j`: what the first way does not leave to cancel. -/
noncomputable def bent (rows : List Row) (w : Way) (j : ℕ) : ℝ := min (passed rows j) (max (cut rows w j + passed rows j) 0)

/-- The weight of `log A`. -/
noncomputable def ofA (rows : List Row) (w : Way) : ℝ := ∑ p ∈ sets rows, if w.first p then setWeight rows p else 0

/-- The weight of `log h_j`. -/
noncomputable def ofH (rows : List Row) (w : Way) (j : ℕ) : ℝ := bent rows w j - (cut rows w j + passed rows j)

/-- The weight of `Ψ_j`. -/
noncomputable def ofPsi (rows : List Row) (w : Way) (j : ℕ) : ℝ := (∑ p ∈ sets rows, if ¬w.first p ∧ j ∈ Finset.Icc p.1 p.2 then setWeight rows p * w.K p else 0) - bent rows w j

/-- The weight of `log g_j`. -/
noncomputable def ofG (rows : List Row) (w : Way) (j : ℕ) : ℝ := passed rows j - bent rows w j * (1 - w.k j)

/-- The sum of the terms, with `σ` of the weight of each. -/
noncomputable def side (σ : ℝ → ℝ) (rows : List Row) (N : ℕ) (w : Way) (q : Square) (x : ℝ × ℝ) : ℝ :=
  σ (ofA rows w) * log (q.A x) + ∑ j ∈ Finset.range N, (σ (ofG rows w j) * log (gOf q j x) + σ (ofH rows w j) * log (hOf q j x) + σ (ofPsi rows w j) * psi q w.k j x) +
    ∑ p ∈ sets rows, if w.first p then σ (setWeight rows p) * log (mOf q p.1 p.2 x) else σ (-setWeight rows p) * bigG q w.k (w.K p) p.1 p.2 x

/-- `C`: the terms whose weight is above 0. -/
noncomputable def sideC : List Row → ℕ → Way → Square → ℝ × ℝ → ℝ := side fun c => max c 0

/-- `W`: those whose weight is below 0, less their sign. -/
noncomputable def sideW : List Row → ℕ → Way → Square → ℝ × ℝ → ℝ := side fun c => max (-c) 0

lemma sum_cut {N : ℕ} (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (P : ℕ × ℕ → Prop) [DecidablePred P] (a : ℕ × ℕ → ℝ) (φ : ℕ → ℝ) : ∑ j ∈ Finset.range N, (∑ p ∈ sets rows, if P p ∧ j ∈ Finset.Icc p.1 p.2 then a p else 0) * φ j = ∑ p ∈ sets rows, if P p then a p * ∑ j ∈ Finset.Icc p.1 p.2, φ j else 0 := by
  simp only [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun p hp => ?_
  by_cases h : P p
  · simp only [h, true_and, ite_true, ite_mul, zero_mul]
    rw [Finset.sum_ite_mem, Finset.mul_sum]
    refine Finset.sum_congr ?_ fun _ _ => rfl
    have := (sets_le hr hN hp).2
    ext j; simp only [Finset.mem_inter, Finset.mem_range, Finset.mem_Icc]; omega
  · simp [h]

/-- **`ℓ = C - W`**, whatever the ways. -/
theorem betaGeo_two_parts (hr : ∀ r ∈ rows, r.Legal) (hN : Within N rows) (w : Way) (h : Off x) : ell rows N q x = sideC rows N w q x - sideW rows N w q x := by
  have two : sideC rows N w q x - sideW rows N w q x = side id rows N w q x := by
    have m : ∀ c y : ℝ, max c 0 * y - max (-c) 0 * y = c * y := fun c y => by
      rcases le_total c 0 with h | h
      · rw [max_eq_right h, max_eq_left (by linarith)]; ring
      · rw [max_eq_left h, max_eq_right (by linarith)]; ring
    unfold sideC sideW side
    rw [add_sub_add_comm, add_sub_add_comm, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, m]
    congr 1
    · congr 1; exact Finset.sum_congr rfl fun j _ => by rw [add_sub_add_comm, add_sub_add_comm, m, m, m]; rfl
    · refine Finset.sum_congr rfl fun p _ => ?_
      split_ifs <;> rw [m] <;> rfl
  rw [two]
  unfold ell side
  simp only [id]
  -- the terms of the trials
  have e1 : ∀ j, ofG rows w j * log (gOf q j x) + ofH rows w j * log (hOf q j x) + ofPsi rows w j * psi q w.k j x =
      passed rows j * log (gOf q j x / hOf q j x) - cut rows w j * log (hOf q j x) + (∑ p ∈ sets rows, if ¬w.first p ∧ j ∈ Finset.Icc p.1 p.2 then setWeight rows p * w.K p else 0) * psi q w.k j x := fun j => by
    rw [log_div (g_pos h).ne' (h_pos h).ne']; unfold ofG ofH ofPsi psi; ring
  simp only [e1, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have e2 : ∑ j ∈ Finset.range N, cut rows w j * log (hOf q j x) = _ := sum_cut hr hN (fun p => w.first p = true) (setWeight rows) fun j => log (hOf q j x)
  have e3 := sum_cut hr hN (fun p => ¬w.first p = true) (fun p => setWeight rows p * w.K p) fun j => psi q w.k j x
  rw [e2, e3]
  unfold ofA
  rw [Finset.sum_mul]
  have e4 : ∀ p ∈ sets rows, setWeight rows p * log (1 - rOf q p.1 p.2 x) = (if w.first p then setWeight rows p else 0) * log (q.A x) - (if w.first p = true then setWeight rows p * ∑ j ∈ Finset.Icc p.1 p.2, log (hOf q j x) else 0) +
      (if ¬w.first p = true then setWeight rows p * w.K p * ∑ j ∈ Finset.Icc p.1 p.2, psi q w.k j x else 0) + if w.first p then setWeight rows p * log (mOf q p.1 p.2 x) else -setWeight rows p * bigG q w.k (w.K p) p.1 p.2 x := fun p hp => by
    have hst := (sets_le hr hN hp).1
    by_cases hf : w.first p = true
    · simp only [hf, ite_true, not_true, ite_false]
      have : 0 < ∏ j ∈ Finset.Icc p.1 p.2, hOf q j x := Finset.prod_pos fun j _ => h_pos h
      rw [one_sub_r hst h, log_div (mul_pos (abt_off h).1 (m_pos hst h.low)).ne' this.ne', log_mul (abt_off h).1.ne' (m_pos hst h.low).ne', log_prod fun j _ => (h_pos h).ne']; ring
    · simp only [hf, ite_false, not_false_eq_true, ite_true, Bool.false_eq_true]
      unfold bigG; ring
  rw [Finset.sum_congr rfl e4]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib]; ring

end Surpyval.CountsBetaSplit

#print axioms Surpyval.CountsBetaSplit.betaGeo_two_parts
