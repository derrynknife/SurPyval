import SurpyvalProofs.FirstPageLaw
import SurpyvalProofs.NormalRegression

/-!
# The rows, the log-likelihood, and Theorem 1

The page "Proofs That a Fit Has a Solution", its log-likelihood `ℓ(a, b)` and Theorem 1. A row says that its units are at the
time `y` (a failure at a known age), or in the range from `l` to `r`, either of which can be without an end: a unit found
failed has `l = ⊥`, one still running `r = ⊤`. Time is the log of the age for a Weibull, a LogNormal and a LogLogistic, and
the age itself for the others. No unit has a window here. `a = μ / σ` and `b = 1 / σ`.
-/

open Real Set Filter Topology

namespace Surpyval.FirstPageRows

open FirstPageLaw

/-- `n` units of which the same is known. -/
structure TimeRow where
  seen : LineSeen
  n : ℝ

/-- The rows of the page: a weight above 0, the ends of a range in order, and no range that allows every time (such a row says
nothing and is left out). -/
def TimeRow.Legal (row : TimeRow) : Prop :=
  0 < row.n ∧ match row.seen with
    | .at _ => True
    | .within l r => l < r ∧ ¬(l = ⊥ ∧ r = ⊤)

/-- The place `w = b y - a` of a time on the line of the law; an end that is infinite stays where it is. -/
noncomputable def place (a b : ℝ) : EReal → EReal
  | ⊥ => ⊥
  | ⊤ => ⊤
  | (y : ℝ) => ((b * y - a : ℝ) : EReal)

@[simp] lemma place_bot (a b : ℝ) : place a b ⊥ = ⊥ := rfl
@[simp] lemma place_top (a b : ℝ) : place a b ⊤ = ⊤ := rfl
@[simp] lemma place_coe (a b y : ℝ) : place a b (y : EReal) = ((b * y - a : ℝ) : EReal) := rfl

lemma place_mono {a b : ℝ} (hb : 0 < b) : StrictMono (place a b) := by
  intro p q h
  induction p <;> induction q <;>
    first
    | exact EReal.bot_lt_coe _
    | exact EReal.coe_lt_top _
    | exact bot_lt_top
    | exact EReal.coe_lt_coe_iff.mpr (by have := EReal.coe_lt_coe_iff.mp h; nlinarith)
    | exact absurd h not_lt_bot
    | exact absurd h not_top_lt

variable (L : Law)

/-- What a row adds to the log-likelihood `ℓ(a, b)` of the page. -/
noncomputable def TimeRow.value (a b : ℝ) (row : TimeRow) : ℝ :=
  row.n * match row.seen with
    | .at y => log b + L.h (b * y - a)
    | .within l r => log (L.chance (place a b l) (place a b r))

/-- The log-likelihood of the page, at `p = (a, b)`. -/
noncomputable def ell (rows : List TimeRow) (p : ℝ × ℝ) : ℝ := (rows.map (TimeRow.value L p.1 p.2)).sum

lemma ell_eq (rows : List TimeRow) (p : ℝ × ℝ) : ell L rows p = ∑ i : Fin rows.length, rows[i].value L p.1 p.2 := by
  exact (Fin.sum_univ_fun_getElem rows (TimeRow.value L p.1 p.2)).symm

/-- The open half of the plane with `b > 0`. -/
def half : Set (ℝ × ℝ) := {p | 0 < p.2}

lemma convex_half : Convex ℝ half := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ)

lemma isOpen_half : IsOpen half := isOpen_lt continuous_const continuous_snd

/-- A finite end of a range. -/
def TimeRow.EndAt (e : ℝ) (row : TimeRow) : Prop :=
  match row.seen with
  | .at _ => False
  | .within l r => l = e ∨ r = e

/-- A failure at a known age. -/
def TimeRow.Exact (row : TimeRow) : Prop := ∃ y, row.seen = .at y

/-- From `p` to `q` some end of the row, or its failure, moves on the line of the law. -/
def TimeRow.Moves (p q : ℝ × ℝ) (row : TimeRow) : Prop :=
  row.Exact ∨ ∃ e, row.EndAt e ∧ p.2 * e - p.1 ≠ q.2 * e - q.1

private lemma mix (a a' b b' s t y : ℝ) :
    (s * b + t * b') * y - (s * a + t * a') = s * (b * y - a) + t * (b' * y - a') := by ring

/-- Between two points a row adds at least the mean of what it adds at the two, and more if it moves. -/
lemma value_between {row : TimeRow} (h : row.Legal) {p q : ℝ × ℝ} (hp : 0 < p.2) (hq : 0 < q.2) (hpq : p ≠ q) {s t : ℝ}
    (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    s * row.value L p.1 p.2 + t * row.value L q.1 q.2 ≤ row.value L (s * p.1 + t * q.1) (s * p.2 + t * q.2) ∧
    (row.Moves p q →
      s * row.value L p.1 p.2 + t * row.value L q.1 q.2 < row.value L (s * p.1 + t * q.1) (s * p.2 + t * q.2)) := by
  obtain ⟨a, b⟩ := p
  obtain ⟨a', b'⟩ := q
  obtain ⟨seen, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  have hp : 0 < b := hp
  have hq : 0 < b' := hq
  -- it is enough to look at what is known, without the weight
  suffices H : ∀ u v w : ℝ, (s * u + t * v ≤ w) → s * (n * u) + t * (n * v) ≤ n * w ∧
      ((s * u + t * v < w) → s * (n * u) + t * (n * v) < n * w) by
    have same : ∀ x : ℝ, s * x + t * x = x := fun x => by rw [← add_mul, hst, one_mul]
    cases seen with
    | «at» y =>
      have strict : s * (log b + L.h (b * y - a)) + t * (log b' + L.h (b' * y - a'))
          < log (s * b + t * b') + L.h ((s * b + t * b') * y - (s * a + t * a')) := by
        rw [mix]
        have c1 : s * log b + t * log b' ≤ log (s * b + t * b') := by
          simpa using strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.mpr hp) (mem_Ioi.mpr hq) hs.le ht.le hst
        have c2 : s * L.h (b * y - a) + t * L.h (b' * y - a') ≤ L.h (s * (b * y - a) + t * (b' * y - a')) := by
          simpa using L.strictConcave_h.concaveOn.2 (mem_univ _) (mem_univ _) hs.le ht.le hst
        by_cases hbb : b = b'
        · have hne : b * y - a ≠ b' * y - a' := fun e => hpq (by subst hbb; simp at e; simp [e])
          have : s * L.h (b * y - a) + t * L.h (b' * y - a') < L.h (s * (b * y - a) + t * (b' * y - a')) := by
            simpa using L.strictConcave_h.2 (mem_univ _) (mem_univ _) hne hs ht hst
          nlinarith
        · have : s * log b + t * log b' < log (s * b + t * b') := by
            simpa using strictConcaveOn_log_Ioi.2 (mem_Ioi.mpr hp) (mem_Ioi.mpr hq) hbb hs ht hst
          nlinarith
      exact ⟨(H _ _ _ strict.le).1, fun _ => (H _ _ _ strict.le).2 strict⟩
    | within l r =>
      obtain ⟨hlr, hall⟩ := h
      have key : (s * log (L.chance (place a b l) (place a b r)) + t * log (L.chance (place a' b' l) (place a' b' r))
            ≤ log (L.chance (place (s * a + t * a') (s * b + t * b') l) (place (s * a + t * a') (s * b + t * b') r))) ∧
          ((∃ e : ℝ, (l = e ∨ r = e) ∧ b * e - a ≠ b' * e - a') →
            s * log (L.chance (place a b l) (place a b r)) + t * log (L.chance (place a' b' l) (place a' b' r))
            < log (L.chance (place (s * a + t * a') (s * b + t * b') l) (place (s * a + t * a') (s * b + t * b') r))) := by
        induction l with
        | top => exact absurd hlr not_top_lt
        | bot =>
          induction r with
          | top => exact absurd ⟨rfl, rfl⟩ hall
          | bot => exact absurd hlr (lt_irrefl _)
          | coe r =>
            simp only [place_bot, place_coe, mix]
            by_cases e : b * r - a = b' * r - a'
            · refine ⟨by rw [e, same, same], ?_⟩
              rintro ⟨e', h' | h', hne⟩
              · exact absurd h' (by simp)
              · rw [EReal.coe_eq_coe_iff] at h'; subst h'; exact absurd e hne
            · have := L.below_log_concave e hs ht hst
              exact ⟨this.le, fun _ => this⟩
        | coe l =>
          induction r with
          | bot => exact absurd hlr not_lt_bot
          | top =>
            simp only [place_top, place_coe, mix]
            by_cases e : b * l - a = b' * l - a'
            · refine ⟨by rw [e, same, same], ?_⟩
              rintro ⟨e', h' | h', hne⟩
              · rw [EReal.coe_eq_coe_iff] at h'; subst h'; exact absurd e hne
              · exact absurd h' (by simp)
            · have := L.above_log_concave e hs ht hst
              exact ⟨this.le, fun _ => this⟩
          | coe r =>
            have hlr : l < r := EReal.coe_lt_coe_iff.mp hlr
            simp only [place_coe, mix]
            by_cases e : b * l - a = b' * l - a' ∧ b * r - a = b' * r - a'
            · refine ⟨by rw [e.1, e.2, same, same, same], ?_⟩
              rintro ⟨e', h' | h', hne⟩
              · rw [EReal.coe_eq_coe_iff] at h'; subst h'; exact absurd e.1 hne
              · rw [EReal.coe_eq_coe_iff] at h'; subst h'; exact absurd e.2 hne
            · have := L.interval_log_concave (p₀ := b * l - a) (q₀ := b * r - a) (p₁ := b' * l - a') (q₁ := b' * r - a')
                (by nlinarith) (by nlinarith) (by tauto) hs ht hst
              exact ⟨this.le, fun _ => this⟩
      refine ⟨(H _ _ _ key.1).1, fun hm => (H _ _ _ key.1).2 (key.2 ?_)⟩
      rcases hm with ⟨y, hy⟩ | hm
      · exact absurd hy (by simp)
      · exact hm
  intro u v w huv
  refine ⟨?_, fun hlt => ?_⟩
  · nlinarith
  · nlinarith

/-! ## Times that explain rows -/

/-- The time `t` explains a row: `l ≤ t ≤ r`. -/
def TimeRow.Explained (t : ℝ) (row : TimeRow) : Prop :=
  match row.seen with
  | .at y => y = t
  | .within l r => l ≤ t ∧ t ≤ r

/-- A failure at a known age, or a range with two finite ends. -/
def TimeRow.Bounded (row : TimeRow) : Prop :=
  match row.seen with
  | .at _ => True
  | .within l r => l ≠ ⊥ ∧ r ≠ ⊤

/-- Some row is a failure at a known age, or the finite ends of the ranges are not all the same time. -/
def Spread (rows : List TimeRow) : Prop :=
  (∃ row ∈ rows, row.Exact) ∨ ∃ r₁ ∈ rows, ∃ r₂ ∈ rows, ∃ e₁ e₂ : ℝ, r₁.EndAt e₁ ∧ r₂.EndAt e₂ ∧ e₁ ≠ e₂

/-- **Theorem 1** of "Proofs That a Fit Has a Solution", its first sentence: `ℓ` is concave on `b > 0`. -/
theorem first_concave {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) : ConcaveOn ℝ half (ell L rows) := by
  refine ⟨convex_half, fun p hp q hq s t hs ht hst => ?_⟩
  rcases eq_or_ne p q with rfl | hpq
  · rw [← add_smul, ← add_smul, hst, one_smul, one_smul]
  rcases hs.eq_or_lt with rfl | hs
  · obtain rfl : t = 1 := by linarith
    simp
  rcases ht.eq_or_lt with rfl | ht
  · obtain rfl : s = 1 := by linarith
    simp
  simp only [ell_eq, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun i _ => (value_between L (h _ (List.getElem_mem _)) hp hq hpq hs ht hst).1

/-- **Theorem 1**, its second sentence: `ℓ` is strictly concave if some row is an exact failure, or if the finite ends of the
ranges are not all the same time. -/
theorem first_strict_concave {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) (hr : Spread rows) :
    StrictConcaveOn ℝ half (ell L rows) := by
  refine ⟨convex_half, fun p hp q hq hpq s t hs ht hst => ?_⟩
  simp only [ell_eq, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  -- some row moves
  have : ∃ row ∈ rows, row.Moves p q := by
    rcases hr with ⟨row, hm, hy⟩ | ⟨r₁, h₁, r₂, h₂, e₁, e₂, a₁, a₂, hne⟩
    · exact ⟨row, hm, Or.inl hy⟩
    · by_contra! hn
      have b₁ : p.2 * e₁ - p.1 = q.2 * e₁ - q.1 := by
        by_contra hc; exact hn r₁ h₁ (Or.inr ⟨e₁, a₁, hc⟩)
      have b₂ : p.2 * e₂ - p.1 = q.2 * e₂ - q.1 := by
        by_contra hc; exact hn r₂ h₂ (Or.inr ⟨e₂, a₂, hc⟩)
      have e : (p.2 - q.2) * (e₁ - e₂) = 0 := by linarith
      have e : p.2 = q.2 := by
        rcases mul_eq_zero.mp e with e | e
        · linarith
        · exact absurd (sub_eq_zero.mp e) hne
      exact hpq (Prod.ext (by rw [e] at b₁; linarith) e)
  obtain ⟨row, hm, hv⟩ := this
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hm
  exact Finset.sum_lt_sum
    (fun i _ => (value_between L (h _ (List.getElem_mem _)) hp hq hpq hs ht hst).1)
    ⟨⟨i, hi⟩, Finset.mem_univ _, (value_between L (h _ (List.getElem_mem _)) hp hq hpq hs ht hst).2 hv⟩

/-- **Theorem 1**, its last sentence: then a point that is as high as all near it, or at which the slope of `ℓ` is zero, is
higher than every other point. So there is at most one highest point, no other peak, and no other point with a slope of
zero. -/
theorem first_only_peak {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) (hr : Spread rows) {p : ℝ × ℝ} (hp : p ∈ half)
    (hd : IsLocalMax (ell L rows) p ∨ HasFDerivAt (ell L rows) (0 : ℝ × ℝ →L[ℝ] ℝ) p) :
    ∀ q ∈ half, q ≠ p → ell L rows q < ell L rows p := by
  have hs := first_strict_concave L h hr
  -- it is a highest point
  have top : ∀ q ∈ half, ell L rows q ≤ ell L rows p := by
    rcases hd with hd | hd
    · exact fun q hq => IsMaxOn.of_isLocalMaxOn_of_concaveOn hp (hd.filter_mono nhdsWithin_le_nhds) hs.concaveOn hq
    · intro q hq
      -- along the line to `q` the function of one number is concave and has the slope 0 at the start
      by_contra! hlt
      have hline : HasDerivAt (fun t : ℝ => ell L rows (p + t • (q - p))) 0 0 := by
        have h1 : HasDerivAt (fun t : ℝ => p + t • (q - p)) (q - p) 0 := by
          simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (q - p)).const_add p
        have h2 : HasFDerivAt (ell L rows) (0 : ℝ × ℝ →L[ℝ] ℝ) (p + (0 : ℝ) • (q - p)) := by simpa using hd
        have e := h2.comp_hasDerivAt (0 : ℝ) h1
        rwa [show (0 : ℝ × ℝ →L[ℝ] ℝ) (q - p) = 0 from rfl] at e
      have hlow : ∀ t ∈ Ioo (0 : ℝ) 1, ell L rows q - ell L rows p ≤ slope (fun t : ℝ => ell L rows (p + t • (q - p))) 0 t := by
        intro t ht
        have := hs.concaveOn.2 hp hq (show 0 ≤ 1 - t by linarith [ht.2]) ht.1.le (by ring)
        rw [show (1 - t) • p + t • q = p + t • (q - p) by module] at this
        simp only [smul_eq_mul] at this
        rw [slope_def_field, zero_smul, add_zero, sub_zero, le_div_iff₀ ht.1]
        linarith
      have := ge_of_tendsto (hasDerivAt_iff_tendsto_slope.mp hline |>.mono_left
        (nhdsWithin_mono 0 (fun t (ht : t ∈ Ioi (0 : ℝ)) => (ne_of_gt ht)))) (b := ell L rows q - ell L rows p) (by
          filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with t ht using hlow t ht)
      linarith
  intro q hq hne
  refine lt_of_le_of_ne (top q hq) fun e => ?_
  have := hs.2 hq hp hne (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  have k := top _ (convex_half hq hp (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num))
  simp only [smul_eq_mul] at this
  linarith

end Surpyval.FirstPageRows

#print axioms Surpyval.FirstPageRows.first_concave
#print axioms Surpyval.FirstPageRows.first_strict_concave
#print axioms Surpyval.FirstPageRows.first_only_peak
