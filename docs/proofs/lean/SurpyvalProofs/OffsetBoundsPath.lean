import SurpyvalProofs.OffsetBoundsFamily

/-!
# A path to the end

Theorem 3 of `docs/proofs/offset_bounds.rst`. The members are `(γ, p)` with `p = (b m, b)`; in the coordinates of the page, `q = -log (x₁ - γ)` and `z = A + b (log (x - γ) + q)`,
a place `(q, A, b)` is the member `placeAt`.
-/

open Set Filter Topology Real

namespace Surpyval.OffsetBoundsPath

open FirstPageRows OffsetsMixturesNoBest OffsetBoundsFamily

variable {L : FirstPageLaw.Law} {rows : List OffRow} {l x₁ : ℝ}

/-- The members of the family: the shape is above 0 and the offset before the times that it has to be before. -/
def Members (rows : List OffRow) : Set (ℝ × (ℝ × ℝ)) := {θ | θ.2 ∈ half ∧ ∀ r ∈ rows, Before θ.1 r}

/-- The region `R`. -/
def region (L : FirstPageLaw.Law) (rows : List OffRow) (l : ℝ) : Set (ℝ × (ℝ × ℝ)) := {θ ∈ Members rows | nll L rows θ.1 θ.2 ≤ l}

/-- The place `(q, A, b)`. -/
noncomputable def placeAt (x₁ q : ℝ) (c : ℝ × ℝ) : ℝ × (ℝ × ℝ) := (x₁ - exp (-q), (-(c.1 + c.2 * q), c.2))

/-- Its standard values are `A + b (log (x - γ) + q)`. -/
lemma placeAt_is (q : ℝ) (c : ℝ × ℝ) (x : ℝ) : (placeAt x₁ q c).2.2 * log (x - (placeAt x₁ q c).1) - (placeAt x₁ q c).2.1 =
    c.1 + c.2 * (log (x - (placeAt x₁ q c).1) + q) := by simp only [placeAt]; ring

lemma placeAt_continuous : Continuous fun u : ℝ × (ℝ × ℝ) => placeAt x₁ u.1 u.2 := by unfold placeAt; fun_prop

/-- Every member with an offset before `x₁` is such a place. -/
lemma placeAt_onto {θ : ℝ × (ℝ × ℝ)} (h : θ.1 < x₁) : placeAt x₁ (-log (x₁ - θ.1)) (-θ.2.1 + θ.2.2 * log (x₁ - θ.1), θ.2.2) = θ := by
  unfold placeAt
  rw [neg_neg, exp_log (sub_pos.mpr h)]
  ext
  · simp
  · simp only; ring
  · rfl

/-- Two members of the region at the same offset are joined by the straight line between them. -/
theorem slice_joined (hn : ∀ r ∈ rows, 0 < r.n) {γ : ℝ} {p p' : ℝ × ℝ} (h : (γ, p) ∈ region L rows l) (h' : (γ, p') ∈ region L rows l) :
    JoinedIn (region L rows l) (γ, p) (γ, p') := by
  have hc := (nll_convex (L := L) (γ := γ) hn h.1.2).1
  have conv : Convex ℝ {p ∈ half | nll L rows γ p ≤ l} := hc.convex_le l
  have c : Continuous fun t : ℝ => (AffineMap.lineMap p p' t : ℝ × ℝ) := AffineMap.lineMap_continuous
  refine JoinedIn.ofLine (f := fun t => (γ, AffineMap.lineMap p p' t)) (continuous_const.prodMk c).continuousOn (by rw [AffineMap.lineMap_apply_zero])
    (by rw [AffineMap.lineMap_apply_one]) ?_
  rintro _ ⟨t, ht, rfl⟩
  have := conv.segment_subset ⟨h.1.1, h.2⟩ ⟨h'.1.1, h'.2⟩ (by rw [segment_eq_image_lineMap]; exact mem_image_of_mem _ ht)
  exact ⟨⟨this.1, h.1.2⟩, this.2⟩

lemma stretch_ends {q q' : ℝ} {u w : ℝ × ℝ} (h : ∀ t ∈ Icc (0 : ℝ) 1, placeAt x₁ (AffineMap.lineMap q q' t) (AffineMap.lineMap u w t) ∈ region L rows l) :
    placeAt x₁ q u ∈ region L rows l ∧ placeAt x₁ q' w ∈ region L rows l := by
  have a := h 0 (left_mem_Icc.mpr zero_le_one)
  have b := h 1 (right_mem_Icc.mpr zero_le_one)
  rw [AffineMap.lineMap_apply_zero, AffineMap.lineMap_apply_zero] at a
  rw [AffineMap.lineMap_apply_one, AffineMap.lineMap_apply_one] at b
  exact ⟨a, b⟩

lemma stretch_joined {q q' : ℝ} {u w : ℝ × ℝ} (h : ∀ t ∈ Icc (0 : ℝ) 1, placeAt x₁ (AffineMap.lineMap q q' t) (AffineMap.lineMap u w t) ∈ region L rows l) :
    JoinedIn (region L rows l) (placeAt x₁ q u) (placeAt x₁ q' w) := by
  have c1 : Continuous fun t : ℝ => (AffineMap.lineMap q q' t : ℝ) := AffineMap.lineMap_continuous
  have c2 : Continuous fun t : ℝ => (AffineMap.lineMap u w t : ℝ × ℝ) := AffineMap.lineMap_continuous
  refine JoinedIn.ofLine (f := fun t => placeAt x₁ (AffineMap.lineMap q q' t) (AffineMap.lineMap u w t)) (placeAt_continuous.comp (c1.prodMk c2)).continuousOn ?_ ?_ ?_
  · rw [AffineMap.lineMap_apply_zero, AffineMap.lineMap_apply_zero]
  · rw [AffineMap.lineMap_apply_one, AffineMap.lineMap_apply_one]
  · rintro _ ⟨t, ht, rfl⟩; exact h t ht

lemma at_same_offset (hn : ∀ r ∈ rows, 0 < r.n) {q : ℝ} {w : ℝ × ℝ} {θ' : ℝ × (ℝ × ℝ)} (h : placeAt x₁ q w ∈ region L rows l) (hθ : θ' ∈ region L rows l)
    (hk : θ'.1 = x₁ - exp (-q)) : JoinedIn (region L rows l) (placeAt x₁ q w) θ' := by
  obtain ⟨γ', p'⟩ := θ'
  have hk : γ' = x₁ - exp (-q) := hk
  subst hk
  exact slice_joined hn h hθ

/-- **Theorem 3** of offset_bounds.rst. `Q 0, …, Q k` are values of `q` (in any order), and on the stretch `j` the place `(A, b)` goes in a straight line from `u j` to `w j` while `q` goes from
`Q j` to `Q (j + 1)`, all of it in the region. Then the estimate, a member of the region at the offset of `Q 0`, and any member `θ'` of it at that of `Q k` are joined by a
path in the region. -/
theorem path_to_the_end (hn : ∀ r ∈ rows, 0 < r.n) {k : ℕ} {Q : ℕ → ℝ} {u w : ℕ → ℝ × ℝ}
    (hR : ∀ j < k, ∀ t ∈ Icc (0 : ℝ) 1, placeAt x₁ (AffineMap.lineMap (Q j) (Q (j + 1)) t) (AffineMap.lineMap (u j) (w j) t) ∈ region L rows l)
    {est θ' : ℝ × (ℝ × ℝ)} (he : est ∈ region L rows l) (h0 : est.1 = x₁ - exp (-Q 0)) (hθ : θ' ∈ region L rows l) (hk : θ'.1 = x₁ - exp (-Q k)) :
    JoinedIn (region L rows l) est θ' := by
  induction k generalizing θ' with
  | zero =>
    obtain ⟨γ, p⟩ := est
    obtain ⟨γ', p'⟩ := θ'
    obtain rfl : γ = γ' := h0.trans hk.symm
    exact slice_joined hn he hθ
  | succ k ih =>
    exact ((ih (fun j hj => hR j (hj.trans (Nat.lt_succ_self k))) (stretch_ends (hR k (Nat.lt_succ_self k))).1 rfl).trans
      (stretch_joined (hR k (Nat.lt_succ_self k)))).trans (at_same_offset hn (stretch_ends (hR k (Nat.lt_succ_self k))).2 hθ hk)

/-- "A unit still running that the offset comes near or passes on the cell": its time is `x < x₁`. For `q ≥ q₀`, `A ≤ A₁` and `b ≥ b₀ ≥ 0` it adds at most
`-log S₀ (A₁ + b₀ (log (x - x₁ + e^(-q₀)) + q₀))`: the largest age, the largest `A` and the smallest `b`; and `log (x - γ) + q < 0`. -/
theorem running_at_most {x q q₀ A A₁ b b₀ : ℝ} (hx : x < x₁) (hq : q₀ ≤ q) (hA : A ≤ A₁) (hb0 : 0 ≤ b₀) (hb : b₀ ≤ b) (h0 : 0 < x - x₁ + exp (-q₀)) :
    let γ := x₁ - exp (-q)
    let most := -log (1 - L.F (A₁ + b₀ * (log (x - x₁ + exp (-q₀)) + q₀)))
    0 ≤ most ∧ log (x - x₁ + exp (-q₀)) + q₀ < 0 ∧ (γ < x → -log (1 - L.F (A + b * (log (x - γ) + q))) ≤ most) := by
  intro γ most
  have form {q : ℝ} (h : 0 < x - x₁ + exp (-q)) : log (x - x₁ + exp (-q)) + q = log (1 + (x - x₁) * exp q) := by
    have e : 1 + (x - x₁) * exp q = (x - x₁ + exp (-q)) * exp q := by rw [add_mul, ← exp_add]; simp; ring
    rw [e, log_mul h.ne' (exp_pos q).ne', log_exp]
  have hd : x - x₁ < 0 := sub_neg.mpr hx
  have in0 {q : ℝ} (h : 0 < x - x₁ + exp (-q)) : 0 < 1 + (x - x₁) * exp q := by
    have := mul_pos h (exp_pos q)
    rw [add_mul, ← exp_add] at this; simp at this; linarith
  have neg : log (x - x₁ + exp (-q₀)) + q₀ < 0 := by
    rw [form h0]; exact log_neg (in0 h0) (by have := mul_neg_of_neg_of_pos hd (exp_pos q₀); linarith)
  refine ⟨neg_nonneg.mpr (log_nonpos (sub_pos.mpr (L.F_lt_one _)).le (by linarith [L.F_pos (A₁ + b₀ * (log (x - x₁ + exp (-q₀)) + q₀))])), neg, fun hγ => ?_⟩
  have ew : x - γ = x - x₁ + exp (-q) := by simp only [γ]; ring
  have hw : 0 < x - x₁ + exp (-q) := by rw [← ew]; exact sub_pos.mpr hγ
  rw [ew]
  have le : log (x - x₁ + exp (-q)) + q ≤ log (x - x₁ + exp (-q₀)) + q₀ := by
    rw [form hw, form h0]
    refine log_le_log (in0 hw) ?_
    have := mul_le_mul_of_nonpos_left (exp_le_exp.mpr hq) hd.le
    linarith
  have z : A + b * (log (x - x₁ + exp (-q)) + q) ≤ A₁ + b₀ * (log (x - x₁ + exp (-q₀)) + q₀) := by
    have h1 := mul_le_mul_of_nonneg_left le (hb0.trans hb)
    have h2 := mul_le_mul_of_nonpos_right hb neg.le
    linarith
  exact functions_of_standard.2.2.monotone z

end Surpyval.OffsetBoundsPath

#print axioms Surpyval.OffsetBoundsPath.slice_joined
#print axioms Surpyval.OffsetBoundsPath.path_to_the_end
#print axioms Surpyval.OffsetBoundsPath.running_at_most
