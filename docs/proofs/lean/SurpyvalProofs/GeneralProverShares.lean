import SurpyvalProofs.GeneralProverSpans

/-!
# The log of a sum of exponentials

For `docs/proofs/general_prover.rst`, Lemma 3 and Lemma 5 (b). The slope of `log ∑ exp (z r)` is the mean of the rows' slopes, weighted by the shares `exp (z r) / ∑ exp`, which add up to 1: so it is `k + ∑ share (slope - k)` for any number `k`, and the code works it out in this way (`MeanSpan`).

`rises_rows`: between two points the log of the sum moves as this range allows. It lies above its tangent (it is convex), which gives the one end from the shares at the one point, and the other end from those at the other.
-/

open Set Filter Topology

namespace Surpyval.GeneralProver

variable {m : ℕ}

/-- `log ∑ exp (a r)`: minus infinity if every `a r` is, infinity if one is. -/
noncomputable def lseX (a : Fin m → EReal) : EReal := ENNReal.log (∑ r, EReal.exp (a r))

/-- The share of a row. -/
noncomputable def shareOf (a : Fin m → EReal) (r : Fin m) : ℝ := (EReal.exp (a r)).toReal / ∑ q, (EReal.exp (a q)).toReal

/-- What the code gives for a mean with shares in the ranges `R` of numbers in the ranges `d`: about some number `k`, each product in a range `S r`, and these added. -/
def MeanSpan (R d : Fin m → Span) (q : Span) : Prop := ∃ (k : ℝ) (S : Fin m → Span), (∀ r p s, (R r).has p → (d r).has s → (S r).has (p * (s + ((-k : ℝ) : EReal)))) ∧ q.lo ≤ (k : EReal) + ∑ r, (S r).lo ∧ -q.hi ≤ ((-k : ℝ) : EReal) + ∑ r, -(S r).hi

/-- The ranges `R` hold the shares, on the ranges `V` of the rows. -/
def SharesIn (V R : Fin m → Span) : Prop := (∀ a : Fin m → EReal, (∀ r, (V r).has (a r)) → (∀ r, a r ≠ ⊤) → (∃ r, a r ≠ ⊥) → ∀ r, (R r).has (shareOf a r)) ∧ ∀ r, (V r).has ⊤ → (R r).has 1

lemma lse_top {a : Fin m → EReal} : lseX a = ⊤ ↔ ∃ r, a r = ⊤ := by
  unfold lseX; rw [ENNReal.log_eq_top_iff, ENNReal.sum_eq_top]; simp

lemma lse_bot {a : Fin m → EReal} : lseX a = ⊥ ↔ ∀ r, a r = ⊥ := by
  unfold lseX; rw [ENNReal.log_eq_bot_iff, Finset.sum_eq_zero_iff]; simp

lemma lse_mono {a b : Fin m → EReal} (h : ∀ r, a r ≤ b r) : lseX a ≤ lseX b := ENNReal.log_monotone (Finset.sum_le_sum fun r _ => EReal.exp_monotone (h r))

/-- For rows that are not infinite. -/
lemma lse_real {a : Fin m → EReal} (h : ∀ r, a r ≠ ⊤) (h' : ∃ r, a r ≠ ⊥) : 0 < ∑ r, (EReal.exp (a r)).toReal ∧ lseX a = (Real.log (∑ r, (EReal.exp (a r)).toReal) : ℝ) := by
  have fin : ∀ r, EReal.exp (a r) ≠ ⊤ := fun r => by rw [Ne, EReal.exp_eq_top_iff]; exact h r
  have e : ∑ r, EReal.exp (a r) = ENNReal.ofReal (∑ r, (EReal.exp (a r)).toReal) := by
    rw [ENNReal.ofReal_sum_of_nonneg fun r _ => ENNReal.toReal_nonneg]; exact Finset.sum_congr rfl fun r _ => (ENNReal.ofReal_toReal (fin r)).symm
  obtain ⟨q, hq⟩ := h'
  have pos : 0 < ∑ r, (EReal.exp (a r)).toReal := Finset.sum_pos' (fun r _ => ENNReal.toReal_nonneg) ⟨q, Finset.mem_univ q, ENNReal.toReal_pos (by rw [Ne, EReal.exp_eq_zero_iff]; exact hq) (fin q)⟩
  exact ⟨pos, by unfold lseX; rw [e, ENNReal.log_ofReal_of_pos pos]⟩

lemma shares_add {a : Fin m → EReal} (h : ∀ r, a r ≠ ⊤) (h' : ∃ r, a r ≠ ⊥) : ∑ r, shareOf a r = 1 := by
  unfold shareOf; rw [← Finset.sum_div]; exact div_self (lse_real h h').1.ne'

lemma share_nonneg (a : Fin m → EReal) (r : Fin m) : 0 ≤ shareOf a r := div_nonneg ENNReal.toReal_nonneg (Finset.sum_nonneg fun _ _ => ENNReal.toReal_nonneg)

lemma share_zero {a : Fin m → EReal} {r : Fin m} (h : a r = ⊥) : shareOf a r = 0 := by unfold shareOf; rw [h]; simp

/-- **Above its tangent.** -/
lemma lse_tangent {a : Fin m → EReal} (h : ∀ r, a r ≠ ⊤) (h' : ∃ r, a r ≠ ⊥) (l : Fin m → ℝ) : lseX a + ((∑ r, shareOf a r * l r : ℝ) : EReal) ≤ lseX fun r => a r + (l r : EReal) := by
  obtain ⟨pos, e⟩ := lse_real h h'
  have h2 : ∀ r, a r + (l r : EReal) ≠ ⊤ := fun r => by
    have := h r
    induction hr : a r with
    | top => exact absurd hr this
    | bot => simp
    | coe x => rw [← EReal.coe_add]; exact EReal.coe_ne_top _
  have h3 : ∃ r, a r + (l r : EReal) ≠ ⊥ := by
    obtain ⟨r, hr⟩ := h'
    refine ⟨r, ?_⟩
    obtain ⟨x, hx⟩ : ∃ x : ℝ, a r = x := ⟨_, (EReal.coe_toReal (h r) hr).symm⟩
    rw [hx, ← EReal.coe_add]; exact EReal.coe_ne_bot _
  obtain ⟨pos2, e2⟩ := lse_real h2 h3
  rw [e, e2, ← EReal.coe_add, EReal.coe_le_coe_iff]
  set A := ∑ r, (EReal.exp (a r)).toReal with hA
  have each : ∀ r, (EReal.exp (a r + (l r : EReal))).toReal = (EReal.exp (a r)).toReal * Real.exp (l r) := fun r => by
    induction hr : a r with
    | top => exact absurd hr (h r)
    | bot => simp
    | coe x => rw [← EReal.coe_add, EReal.exp_coe, EReal.exp_coe, ENNReal.toReal_ofReal (Real.exp_pos _).le, ENNReal.toReal_ofReal (Real.exp_pos _).le, Real.exp_add]
  have jensen := convexOn_exp.map_sum_le (t := Finset.univ) (w := shareOf a) (p := l) (fun r _ => share_nonneg a r) (shares_add h h') fun _ _ => mem_univ _
  simp only [smul_eq_mul] at jensen
  have s : ∑ r, (EReal.exp (a r + (l r : EReal))).toReal = A * ∑ r, shareOf a r * Real.exp (l r) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [each]; unfold shareOf; rw [← hA]; field_simp
  rw [s, Real.log_mul pos.ne' (lt_of_lt_of_le (Real.exp_pos _) jensen).ne']
  have := Real.log_le_log (Real.exp_pos _) jensen
  rw [Real.log_exp] at this; linarith

/-- The way back. -/
lemma rises_back {S : Span} {w : ℝ} {a b : EReal} (h : Rises S w a b) : Rises S.neg w b a := fun δ => by
  have key : ∀ {x y : EReal}, x ≤ y + ((-δ * w : ℝ) : EReal) → x + ((δ * w : ℝ) : EReal) ≤ y := fun {x y} hxy => by
    have := add_le_add hxy (le_refl ((δ * w : ℝ) : EReal))
    rwa [add_assoc, ← EReal.coe_add, show -δ * w + δ * w = 0 by ring, EReal.coe_zero, add_zero] at this
  have key' : ∀ {x y : EReal}, y + ((-δ * w : ℝ) : EReal) ≤ x → y ≤ x + ((δ * w : ℝ) : EReal) := fun {x y} hxy => by
    have := add_le_add hxy (le_refl ((δ * w : ℝ) : EReal))
    rwa [add_assoc, ← EReal.coe_add, show -δ * w + δ * w = 0 by ring, EReal.coe_zero, add_zero] at this
  obtain ⟨h1, h2⟩ := h (-δ)
  constructor
  · intro hδ; exact key (h2 (by rw [EReal.coe_neg]; exact EReal.le_neg_of_le_neg hδ))
  · intro hδ; exact key' (h1 (by rw [EReal.coe_neg]; exact EReal.neg_le.mp hδ))

lemma mean_neg {R d : Fin m → Span} {q : Span} (h : MeanSpan R d q) : MeanSpan R (fun r => (d r).neg) q.neg := by
  obtain ⟨k, S, h1, h2, h3⟩ := h
  refine ⟨-k, fun r => (S r).neg, fun r p s hp hs => ?_, ?_, ?_⟩
  · have := h1 r p (-s) hp (Span.has_neg.mp hs)
    rw [Span.has_neg, ← mul_neg]
    convert this using 2
    rw [shift_neg]; simp
  · simpa only [Span.neg] using h3
  · simpa only [Span.neg, neg_neg] using h2

/-- A sum with a lower end that is not minus infinity has no such part. -/
lemma sum_bot {f : Fin m → EReal} (r : Fin m) (h : f r = ⊥) : ∑ q, f q = ⊥ := by
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ r), h, EReal.bot_add]

/-- The one end. -/
lemma rows_low {V R d : Fin m → Span} {q : Span} {w : ℝ} {a b : Fin m → EReal} (hw : 0 < w) (hR : SharesIn V R) (hd : ∀ r, ∃ s, (d r).has s) (ha : ∀ r, (V r).has (a r)) (hq : MeanSpan R d q) (h : ∀ r, Rises (d r) w (a r) (b r)) {δ : ℝ} (hδ : (δ : EReal) ≤ q.lo) :
    lseX a + ((δ * w : ℝ) : EReal) ≤ lseX b := by
  by_cases bt : lseX b = ⊤
  · rw [bt]; exact le_top
  by_cases ab : lseX a = ⊥
  · rw [ab, EReal.bot_add]; exact bot_le
  have nb : ∀ r, b r ≠ ⊤ := fun r e => bt (lse_top.mpr ⟨r, e⟩)
  have na' : ∃ r, a r ≠ ⊥ := by by_contra hc; push Not at hc; exact ab (lse_bot.mpr hc)
  obtain ⟨k, S, h1, h2, -⟩ := hq
  -- the lower end is not minus infinity, so no part of it is
  have part : ∀ r, (S r).lo ≠ ⊥ := fun r e => by
    rw [sum_bot r e, EReal.add_bot] at h2
    exact absurd (le_bot_iff.mp (hδ.trans h2)) (EReal.coe_ne_bot _)
  have low : ∀ r p, (R r).has p → 0 < p → (d r).lo ≠ ⊥ := fun r p hp p0 e => part r (by
    obtain ⟨s, hs⟩ := hd r
    have := (h1 r p ⊥ hp ⟨by rw [e], bot_le⟩).1
    rw [EReal.bot_add, EReal.mul_bot_of_pos p0] at this
    exact le_bot_iff.mp this)
  have na : ∀ r, a r ≠ ⊤ := fun r e => by
    have hV := ha r; rw [e] at hV
    refine low r 1 (hR.2 r hV) zero_lt_one ?_
    have k := rises_far (rises_neg.mpr (h r)) (EReal.neg_lt_neg_iff.mpr (by rw [e]; exact lt_top_iff_ne_top.mpr (nb r))) (Or.inl (by rw [e]; rfl))
    simpa [Span.neg] using k
  have sh := hR.1 a ha na na'
  -- a slope for each row
  have pick : ∀ r, ∃ l : ℝ, a r + ((l * w : ℝ) : EReal) ≤ b r ∧ (S r).lo ≤ ((shareOf a r * (l - k) : ℝ) : EReal) := fun r => by
    by_cases e : a r = ⊥
    · obtain ⟨s, hs⟩ := hd r
      refine ⟨0, by rw [e, EReal.bot_add]; exact bot_le, ?_⟩
      have := (h1 r _ s (sh r) hs).1
      rw [share_zero e, EReal.coe_zero, zero_mul] at this
      rw [share_zero e, zero_mul]; exact this
    · have p0 : 0 < shareOf a r := by
        have pos := (lse_real na na').1
        exact div_pos (ENNReal.toReal_pos (by rw [Ne, EReal.exp_eq_zero_iff]; exact e) (by rw [Ne, EReal.exp_eq_top_iff]; exact na r)) pos
      have l1 := low r _ (sh r) (by exact_mod_cast p0)
      have l2 : (d r).lo ≠ ⊤ := fun t => by
        -- then `b r` would be infinite
        obtain ⟨x, hx⟩ : ∃ x : ℝ, a r = x := ⟨_, (EReal.coe_toReal (na r) e).symm⟩
        have b0 : b r ≠ ⊥ := fun c => by
          have := (h r 0).1 (by rw [t]; exact le_top)
          rw [hx, c, ← EReal.coe_add] at this; exact absurd (le_bot_iff.mp this) (EReal.coe_ne_bot _)
        obtain ⟨y, hy⟩ : ∃ y : ℝ, b r = y := ⟨_, (EReal.coe_toReal (nb r) b0).symm⟩
        have := (h r ((y - x) / w + 1)).1 (by rw [t]; exact le_top)
        rw [hx, hy, ← EReal.coe_add, EReal.coe_le_coe_iff, add_mul, div_mul_cancel₀ _ hw.ne'] at this
        linarith
      obtain ⟨l, hl⟩ : ∃ l : ℝ, (d r).lo = l := ⟨_, (EReal.coe_toReal l2 l1).symm⟩
      obtain ⟨s, hs⟩ := hd r
      refine ⟨l, (h r l).1 hl.ge, ?_⟩
      have := (h1 r _ _ (sh r) (Span.has_lo hs)).1
      rw [hl, ← EReal.coe_add, ← EReal.coe_mul] at this
      simpa [sub_eq_add_neg] using this
  choose l hl hS using pick
  have one := shares_add na na'
  have mean : δ ≤ ∑ r, shareOf a r * l r := by
    have t := hδ.trans (h2.trans (add_le_add le_rfl (Finset.sum_le_sum fun r _ => hS r)))
    rw [← EReal.coe_finsetSum, ← EReal.coe_add, EReal.coe_le_coe_iff] at t
    have : k + ∑ r, shareOf a r * (l r - k) = ∑ r, shareOf a r * l r := by
      simp only [mul_sub, Finset.sum_sub_distrib]; rw [← Finset.sum_mul, one]; ring
    linarith
  calc lseX a + ((δ * w : ℝ) : EReal) ≤ lseX a + ((∑ r, shareOf a r * (l r * w) : ℝ) : EReal) := by
        refine add_le_add le_rfl (EReal.coe_le_coe_iff.mpr ?_)
        have : ∑ r, shareOf a r * (l r * w) = (∑ r, shareOf a r * l r) * w := by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun r _ => by ring
        rw [this]; exact mul_le_mul_of_nonneg_right mean hw.le
    _ ≤ lseX fun r => a r + ((l r * w : ℝ) : EReal) := lse_tangent na na' fun r => l r * w
    _ ≤ lseX b := lse_mono hl

/-- **The log of a sum of exponentials** moves as the range of the mean slope allows. -/
theorem rises_rows {V R d : Fin m → Span} {q : Span} {w : ℝ} {a b : Fin m → EReal} (hw : 0 < w) (hR : SharesIn V R) (hd : ∀ r, ∃ s, (d r).has s) (ha : ∀ r, (V r).has (a r)) (hb : ∀ r, (V r).has (b r)) (hq : MeanSpan R d q) (h : ∀ r, Rises (d r) w (a r) (b r)) : Rises q w (lseX a) (lseX b) := by
  have one := fun (δ : ℝ) (hδ : (δ : EReal) ≤ q.lo) => rows_low hw hR hd ha hq h hδ
  refine fun δ => ⟨one δ, fun hδ => ?_⟩
  -- the other end: from the other point back
  have back := rows_low (δ := -δ) hw hR (fun r => by obtain ⟨s, hs⟩ := hd r; exact ⟨-s, Span.has_neg.mpr (by rwa [neg_neg])⟩) hb (mean_neg hq) (fun r => rises_back (h r)) (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr hδ)
  have := add_le_add back (le_refl ((δ * w : ℝ) : EReal))
  rwa [add_assoc, ← EReal.coe_add, show -δ * w + δ * w = 0 by ring, EReal.coe_zero, add_zero] at this

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.rises_rows
