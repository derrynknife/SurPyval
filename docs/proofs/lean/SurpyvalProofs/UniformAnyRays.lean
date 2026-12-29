import SurpyvalProofs.UniformAnyCeiling

/-!
# The Uniform for any data: the corners `(0, 0)` and `(0, 1)`

**Theorem 8** of `docs/proofs/uniform_any.rst`. The laws with one `a` lie on a ray from `(0, 0)`, those with one `b` on a ray from `(0, 1)`.

* (a) `ray_constant`: where `b` is beyond every end and known age, what a unit with an end of its window adds is the same all along a ray from `(0, 0)`. `corner_ceiling`: so over a triangle with that corner the ceiling of Theorem 7 holds for these units with the values at the
  two other corners alone.
* (b) `ray_constant'`, `corner_ceiling'`: the same for `(0, 1)`, `a` before every start and known age, and units with a start of their window. (By the mirror image, `mirror`.)
* (c) `both_constant`: where both hold, a unit with both ends of its window adds a constant.
* (d) `corner_ceiling_both`: the ceiling for units with an end of their window and units without one, together. `corner_ceiling_both'` is its mirror image.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyRays

open UniformAnyDefinitions UniformAnyLines UniformAnyNoWindows UniformAnyCeiling

variable {rows : List Row} {P Q P₁ P₂ : ℝ × ℝ} {B l : ℝ}

/-- No end of the row, and no known age, is after `B`. -/
def EndsBy (B : ℝ) (row : Row) : Prop := (∀ r : ℝ, row.r = (r : WithTop ℝ) → r ≤ B) ∧ ∀ s, ∀ e : ℝ, row.seen = .within s (e : WithTop ℝ) → e ≤ B

/-- No start of the row is before `A`. -/
def StartsFrom (A : ℝ) (row : Row) : Prop := (∀ t : ℝ, row.t = (t : WithBot ℝ) → A ≤ t) ∧ ∀ s : ℝ, ∀ e, row.seen = .within (s : WithBot ℝ) e → A ≤ s

/-! ## (a) -/

lemma height_smul (l : ℝ) (P : ℝ × ℝ) (x : ℝ) : height (l • P) x = l * height P x := by
  simp only [height, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

lemma low_smul (hl : 0 ≤ l) (P : ℝ × ℝ) (s : WithBot ℝ) : low (l • P) s = l * low P s := by
  induction s with
  | bot => simp [low]
  | coe x =>
    show max 0 (height (l • P) x) = l * max 0 (height P x)
    rw [height_smul, mul_max_of_nonneg _ _ hl, mul_zero]

lemma high_late {P : ℝ × ℝ} (hu : 0 ≤ P.1) (hB : height P B ≤ 1) {e : ℝ} (he : e ≤ B) : high P (e : WithTop ℝ) = height P e :=
  min_eq_right ((height_mono hu he).trans hB)

lemma mass_smul (hl : 0 ≤ l) (hu : 0 ≤ P.1) (hB : height P B ≤ 1) (hB' : height (l • P) B ≤ 1) {e : ℝ} (he : e ≤ B) (s : WithBot ℝ) :
    mass (l • P) s (e : WithTop ℝ) = l * mass P s (e : WithTop ℝ) := by
  have hu' : 0 ≤ (l • P).1 := mul_nonneg hl hu
  rw [mass, mass, high_late hu hB he, high_late hu' hB' he, low_smul hl, height_smul]; ring

/-- A range in a window that ends has an end. -/
lemma has_end {row : Row} (hs : Sound row) {r : ℝ} (hr : row.r = (r : WithTop ℝ)) {s : WithBot ℝ} {e : WithTop ℝ} (he : row.seen = .within s e) :
    ∃ x : ℝ, e = (x : WithTop ℝ) := by
  have := (hs.2 s e he).2
  rw [hr] at this
  induction e with
  | top => simp at this
  | coe x => exact ⟨x, rfl⟩

lemma values_smul {row : Row} (hs : Sound row) (hf : ∃ r : ℝ, row.r = (r : WithTop ℝ)) (hE : EndsBy B row) (hl : 0 ≤ l) (hu : 0 ≤ P.1) (hB : height P B ≤ 1)
    (hB' : height (l • P) B ≤ 1) : rowValue (l • P) row = l * rowValue P row ∧ windowValue (l • P) row = l * windowValue P row := by
  obtain ⟨r, hr⟩ := hf
  have h2 : windowValue (l • P) row = l * windowValue P row := by
    unfold windowValue; rw [hr]; exact mass_smul hl hu hB hB' (hE.1 r hr) _
  refine ⟨?_, h2⟩
  cases he : row.seen with
  | failedAt x => unfold rowValue; rw [he]; rfl
  | within s e =>
    obtain ⟨x, rfl⟩ := has_end hs hr he
    unfold rowValue; rw [he]; exact mass_smul hl hu hB hB' (hE.2 s x he) _

/-- **Theorem 8 (a)** of uniform_any.rst. Where `b ≥ B`, what a unit with an end of its window adds is the same on a ray from `(0, 0)`. (`height P B ≤ 1` says that the law with the line `P` has `b ≥ B`.) -/
theorem ray_constant {row : Row} (hs : Sound row) (hf : ∃ r : ℝ, row.r = (r : WithTop ℝ)) (hE : EndsBy B row) (hl : 0 < l) (hu : 0 ≤ P.1) (hB : height P B ≤ 1)
    (hB' : height (l • P) B ≤ 1) (hN : 0 < rowValue P row) (hD : 0 < windowValue P row) : rowTerm (l • P) row = rowTerm P row := by
  obtain ⟨h1, h2⟩ := values_smul hs hf hE hl.le hu hB hB'
  rw [rowTerm, rowTerm, h1, h2, log_mul hl.ne' hN.ne', log_mul hl.ne' hD.ne']; ring

/-! ## (d) -/

/-- A point of the triangle with the corner `(0, 0)` that has `u > 0` is on a ray that meets the other side. -/
lemma on_ray (hP : P ∈ convexHull ℝ ({0, P₁, P₂} : Set (ℝ × ℝ))) (h0 : 0 < P.1) : ∃ l : ℝ, ∃ Q ∈ segment ℝ P₁ P₂, 0 < l ∧ l ≤ 1 ∧ P = l • Q := by
  rw [convexHull_insert ⟨P₁, by simp⟩, convexHull_pair] at hP
  obtain ⟨z, hz, Q, hQ, hP⟩ := mem_convexJoin.1 hP
  obtain rfl : z = 0 := hz
  obtain ⟨p, q, hp, hq, hpq, rfl⟩ := hP
  rw [smul_zero, zero_add] at h0 ⊢
  refine ⟨q, Q, hQ, hq.lt_of_ne fun h1 => ?_, by linarith, rfl⟩
  rw [← h1, zero_smul] at h0
  exact lt_irrefl _ h0

lemma convexOn_segment_le {f : ℝ × ℝ → ℝ} (h : ConvexOn ℝ (segment ℝ P₁ P₂) f) (hQ : Q ∈ segment ℝ P₁ P₂) : f Q ≤ max (f P₁) (f P₂) :=
  h.le_on_segment (left_mem_segment ℝ _ _) (right_mem_segment ℝ _ _) hQ

/-- **Theorem 8 (d)** of uniform_any.rst, in `(u, v)`. In a triangle with the corners `(0, 0)`, `P₁`, `P₂` in `b ≥ B` let `G` pick units with an end of their window, and `H` others without. With `g` and `h` the sums of Theorem 7 of the two, the log-likelihood is at most
`max (g₁ + h₁) (g₂ + h₂)` or `max g₁ g₂ + h₀`. -/
theorem corner_lineSum (hs : ∀ row ∈ rows, Sound row) (hE : ∀ row ∈ rows, EndsBy B row) (G H : Row → Prop) (c ν : Row → ℝ × ℝ)
    (hG : ∀ row ∈ rows, G row → ∃ r : ℝ, row.r = (r : WithTop ℝ)) (hGH : ∀ row ∈ rows, G row → ¬H row)
    (hout : ∀ row ∈ rows, ¬G row → ¬H row → ∃ s e, row.seen = .within s e)
    (hc : ∀ row ∈ rows, G row ∨ H row → 0 < rowValue (c row) row ∧ Slope (c row) row (ν row))
    (hDG : ∀ row ∈ rows, G row → 0 < windowValue P₁ row ∧ 0 < windowValue P₂ row)
    (hDH : ∀ row ∈ rows, H row → 0 < windowValue 0 row ∧ 0 < windowValue P₁ row ∧ 0 < windowValue P₂ row)
    (h1 : 0 ≤ P₁.1 ∧ height P₁ B ≤ 1) (h2 : 0 ≤ P₂.1 ∧ height P₂ B ≤ 1)
    (hP : P ∈ convexHull ℝ ({0, P₁, P₂} : Set (ℝ × ℝ))) (h0 : 0 < P.1) (hlive : Live rows P) :
    lineSum rows P ≤ max (max (boundSum rows G c ν P₁ + boundSum rows H c ν P₁) (boundSum rows G c ν P₂ + boundSum rows H c ν P₂))
      (max (boundSum rows G c ν P₁) (boundSum rows G c ν P₂) + boundSum rows H c ν 0) := by
  classical
  obtain ⟨l, Q, hQ, hl0, hl1, rfl⟩ := on_ray hP h0
  -- the segment lies in `b ≥ B`
  have hQB : 0 ≤ Q.1 ∧ height Q B ≤ 1 := by
    obtain ⟨p, q, hp, hq, hpq, rfl⟩ := hQ
    refine ⟨add_nonneg (mul_nonneg hp h1.1) (mul_nonneg hq h2.1), ?_⟩
    rw [height_comb _ _ _ hpq]
    have := mul_le_mul_of_nonneg_left h1.2 hp
    have := mul_le_mul_of_nonneg_left h2.2 hq
    linarith
  have hQ0 : 0 < Q.1 := by
    have : 0 < l * Q.1 := h0
    exact (mul_pos_iff_of_pos_left hl0).1 this
  have hPB : height (l • Q) B ≤ 1 := by
    rw [height_smul]
    rcases le_total 0 (height Q B) with h3 | h3
    · exact (mul_le_mul_of_nonneg_right hl1 h3).trans (by linarith [hQB.2])
    · linarith [mul_nonpos_of_nonneg_of_nonpos hl0.le h3]
  set g := boundSum rows G c ν with hg
  set h := boundSum rows H c ν with hh
  -- each row
  have total : lineSum rows (l • Q) ≤ g Q + h (l • Q) := by
    have split : g Q + h (l • Q) = (rows.map fun row => (if G row then rowBound (c row) (ν row) Q row else 0) + if H row then rowBound (c row) (ν row) (l • Q) row else 0).sum := by
      rw [hg, hh]; unfold boundSum
      clear * -
      induction rows with
      | nil => simp
      | cons r l ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; ring
    rw [split]
    refine List.sum_le_sum fun row hrow => ?_
    obtain ⟨n1, n2⟩ := hlive row hrow
    have hsr := hs row hrow
    by_cases hGr : G row
    · have hHr := hGH row hrow hGr
      simp only [hGr, hHr, ite_true, ite_false, add_zero]
      obtain ⟨e1, e2⟩ := values_smul hsr (hG row hrow hGr) (hE row hrow) hl0.le hQB.1 hQB.2 hPB
      rw [e1] at n1
      rw [e2] at n2
      have m1 := (mul_pos_iff_of_pos_left hl0).1 n1
      have m2 := (mul_pos_iff_of_pos_left hl0).1 n2
      rw [ray_constant hsr (hG row hrow hGr) (hE row hrow) hl0 hQB.1 hQB.2 hPB m1 m2]
      obtain ⟨k1, k2⟩ := hc row hrow (Or.inl hGr)
      exact rowTerm_le_bound hsr.1 k2 k1 m1
    · by_cases hHr : H row
      · simp only [hGr, hHr, ite_true, ite_false, zero_add]
        obtain ⟨k1, k2⟩ := hc row hrow (Or.inr hHr)
        exact rowTerm_le_bound hsr.1 k2 k1 n1
      · simp only [hGr, hHr, ite_false, add_zero]
        exact range_adds_nothing h0.le hsr (hout row hrow hGr hHr) n1
  -- `g` on the side, `h` on the triangle
  have cg : ConvexOn ℝ (segment ℝ P₁ P₂) g := boundSum_convex (convex_segment _ _) (fun row hrow => (hs row hrow).1) fun row hrow hS R hR => by
    refine window_pos_hull (V := {P₁, P₂}) ?_ R (by rwa [convexHull_pair])
    rintro S (rfl | hS')
    · exact (hDG row hrow hS).1
    · rw [mem_singleton_iff.1 hS']; exact (hDG row hrow hS).2
  have ch : ConvexOn ℝ (convexHull ℝ ({0, P₁, P₂} : Set (ℝ × ℝ))) h := boundSum_convex (convex_convexHull _ _) (fun row hrow => (hs row hrow).1) fun row hrow hS R hR => by
    refine window_pos_hull (V := {0, P₁, P₂}) ?_ R hR
    obtain ⟨d0, d1, d2⟩ := hDH row hrow hS
    rintro S (rfl | rfl | hS')
    · exact d0
    · exact d1
    · rw [mem_singleton_iff.1 hS']; exact d2
  have hsub : segment ℝ P₁ P₂ ⊆ convexHull ℝ ({0, P₁, P₂} : Set (ℝ × ℝ)) := by
    rw [← convexHull_pair]; exact convexHull_mono (by intro x hx; simp only [mem_insert_iff, mem_singleton_iff] at hx ⊢; tauto)
  have ch' := ch.subset hsub (convex_segment _ _)
  have hle : h (l • Q) ≤ max (h Q) (h 0) := by
    have := ch.2 (hsub hQ) (subset_convexHull ℝ _ (by simp : (0 : ℝ × ℝ) ∈ ({0, P₁, P₂} : Set (ℝ × ℝ)))) hl0.le (sub_nonneg.2 hl1) (by ring)
    rw [smul_zero, add_zero, smul_eq_mul, smul_eq_mul] at this
    have m1 := mul_le_mul_of_nonneg_left (le_max_left (h Q) (h 0)) hl0.le
    have m2 := mul_le_mul_of_nonneg_left (le_max_right (h Q) (h 0)) (sub_nonneg.2 hl1)
    linarith
  refine total.trans ?_
  rcases le_total (h 0) (h Q) with h3 | h3
  · rw [max_eq_left h3] at hle
    have := convexOn_segment_le (cg.add ch') hQ
    exact (add_le_add_right hle _ : g Q + h (l • Q) ≤ (g + h) Q).trans (this.trans (le_max_left _ _))
  · rw [max_eq_right h3] at hle
    have := convexOn_segment_le cg hQ
    exact (by linarith : g Q + h (l • Q) ≤ max (g P₁) (g P₂) + h 0).trans (le_max_right _ _)

/-- **Theorem 8 (d)** of uniform_any.rst. -/
theorem corner_ceiling_both {a b : ℝ} (hleg : ∀ row ∈ rows, row.Legal) (hE : ∀ row ∈ rows, EndsBy B row) (G H : Row → Prop) (c ν : Row → ℝ × ℝ)
    (hG : ∀ row ∈ rows, G row → ∃ r : ℝ, row.r = (r : WithTop ℝ)) (hH : ∀ row ∈ rows, H row → row.r = ⊤)
    (hout : ∀ row ∈ rows, ¬G row → ¬H row → ∃ s e, row.seen = .within s e)
    (hc : ∀ row ∈ rows, G row ∨ H row → 0 < rowValue (c row) row ∧ Slope (c row) row (ν row))
    (hDG : ∀ row ∈ rows, G row → 0 < windowValue P₁ row ∧ 0 < windowValue P₂ row)
    (hDH : ∀ row ∈ rows, H row → 0 < windowValue P₁ row ∧ 0 < windowValue P₂ row)
    (h1 : 0 ≤ P₁.1 ∧ height P₁ B ≤ 1) (h2 : 0 ≤ P₂.1 ∧ height P₂ B ≤ 1) (hab : a < b)
    (hP : lineOf a b ∈ convexHull ℝ ({0, P₁, P₂} : Set (ℝ × ℝ))) (hpos : 0 < lik rows a b) :
    log (lik rows a b) ≤ max (max (boundSum rows G c ν P₁ + boundSum rows H c ν P₁) (boundSum rows G c ν P₂ + boundSum rows H c ν P₂))
      (max (boundSum rows G c ν P₁) (boundSum rows G c ν P₂) + boundSum rows H c ν 0) := by
  obtain ⟨hlive, e⟩ := log_lik_line hleg hab hpos
  rw [e]
  refine corner_lineSum (fun row hrow => sound_of_legal (hleg row hrow)) hE G H c ν hG (fun row hrow g h => ?_) hout hc hDG (fun row hrow h => ⟨?_, hDH row hrow h⟩) h1 h2 hP (lineOf_pos hab) hlive
  · obtain ⟨r, hr⟩ := hG row hrow g
    exact WithTop.coe_ne_top (hr.symm.trans (hH row hrow h))
  · unfold windowValue
    rw [hH row hrow h]
    have : low 0 row.t = 0 := by
      generalize row.t = t
      induction t with
      | bot => rfl
      | coe x => show max 0 (height 0 x) = 0; simp [height]
    rw [mass, this]; exact (by norm_num : (0:ℝ) < 1 - 0)

lemma boundSum_none (c ν : Row → ℝ × ℝ) (P : ℝ × ℝ) : boundSum rows (fun _ => False) c ν P = 0 := by
  unfold boundSum; simp

/-- **Theorem 8 (a)** of uniform_any.rst, the ceiling: over a triangle with the corners `(0, 0)`, `P₁`, `P₂` in `b ≥ B` that of Theorem 7 holds for units with an end of their window with the greater of the values at `P₁` and `P₂` alone. -/
theorem corner_ceiling {a b : ℝ} (hleg : ∀ row ∈ rows, row.Legal) (hE : ∀ row ∈ rows, EndsBy B row) (G : Row → Prop) (c ν : Row → ℝ × ℝ)
    (hG : ∀ row ∈ rows, G row → ∃ r : ℝ, row.r = (r : WithTop ℝ))
    (hout : ∀ row ∈ rows, ¬G row → ∃ s e, row.seen = .within s e)
    (hc : ∀ row ∈ rows, G row → 0 < rowValue (c row) row ∧ Slope (c row) row (ν row))
    (hDG : ∀ row ∈ rows, G row → 0 < windowValue P₁ row ∧ 0 < windowValue P₂ row)
    (h1 : 0 ≤ P₁.1 ∧ height P₁ B ≤ 1) (h2 : 0 ≤ P₂.1 ∧ height P₂ B ≤ 1) (hab : a < b)
    (hP : lineOf a b ∈ convexHull ℝ ({0, P₁, P₂} : Set (ℝ × ℝ))) (hpos : 0 < lik rows a b) :
    log (lik rows a b) ≤ max (boundSum rows G c ν P₁) (boundSum rows G c ν P₂) := by
  have := corner_ceiling_both hleg hE G (fun _ => False) c ν hG (fun _ _ h => h.elim) (fun row hrow h _ => hout row hrow h)
    (fun row hrow h => hc row hrow (h.resolve_right id)) hDG (fun _ _ h => h.elim) h1 h2 hab hP hpos
  simpa [boundSum_none] using this

/-! ## (b), the mirror image -/

/-- The mirror image of a start. -/
def flipStart : WithBot ℝ → WithTop ℝ
  | ⊥ => ⊤
  | (s : ℝ) => ((-s : ℝ) : WithTop ℝ)

/-- The mirror image of an end. -/
def flipEnd : WithTop ℝ → WithBot ℝ
  | ⊤ => ⊥
  | (e : ℝ) => ((-e : ℝ) : WithBot ℝ)

/-- The mirror image of a row: every age `x` becomes `-x`. -/
def mirror (row : Row) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (-x)
    | .within s e => .within (flipEnd e) (flipStart s)
  t := flipEnd row.r
  r := flipStart row.t
  w := row.w

/-- The mirror image of a line. -/
def flipLine (P : ℝ × ℝ) : ℝ × ℝ := (P.1, 1 - P.2)

lemma high_flip (P : ℝ × ℝ) (s : WithBot ℝ) : high (flipLine P) (flipStart s) = 1 - low P s := by
  induction s with
  | bot => simp [flipStart, high, low]
  | coe x =>
    show min 1 (height (flipLine P) (-x)) = 1 - max 0 (height P x)
    have : height (flipLine P) (-x) = 1 - height P x := by simp only [height, flipLine]; ring
    rw [this]
    rcases le_total 0 (height P x) with h | h
    · rw [max_eq_right h, min_eq_right (by linarith)]
    · rw [max_eq_left h, min_eq_left (by linarith), sub_zero]

lemma low_flip (P : ℝ × ℝ) (e : WithTop ℝ) : low (flipLine P) (flipEnd e) = 1 - high P e := by
  induction e with
  | top => simp [flipEnd, high, low]
  | coe x =>
    show max 0 (height (flipLine P) (-x)) = 1 - min 1 (height P x)
    have : height (flipLine P) (-x) = 1 - height P x := by simp only [height, flipLine]; ring
    rw [this]
    rcases le_total 1 (height P x) with h | h
    · rw [min_eq_left h, max_eq_left (by linarith), sub_self]
    · rw [min_eq_right h, max_eq_right (by linarith)]

lemma mass_flip (P : ℝ × ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : mass (flipLine P) (flipEnd e) (flipStart s) = mass P s e := by
  rw [mass, mass, high_flip, low_flip]; ring

lemma value_flip (P : ℝ × ℝ) (row : Row) : rowValue (flipLine P) (mirror row) = rowValue P row ∧ windowValue (flipLine P) (mirror row) = windowValue P row := by
  refine ⟨?_, mass_flip _ _ _⟩
  unfold rowValue mirror
  cases row.seen with
  | failedAt x => rfl
  | within s e => exact mass_flip _ _ _

lemma term_flip (P : ℝ × ℝ) (row : Row) : rowTerm (flipLine P) (mirror row) = rowTerm P row := by
  rw [rowTerm, rowTerm, (value_flip P row).1, (value_flip P row).2]; rfl

lemma flipLine_flipLine (P : ℝ × ℝ) : flipLine (flipLine P) = P := by ext <;> simp [flipLine]

lemma flipEnd_le {e r : WithTop ℝ} (h : e ≤ r) : flipEnd r ≤ flipEnd e := by
  induction r with
  | top => exact bot_le
  | coe r =>
    induction e with
    | top => simp at h
    | coe e => exact WithBot.coe_le_coe.2 (neg_le_neg (WithTop.coe_le_coe.1 h))

lemma flipStart_le {s t : WithBot ℝ} (h : t ≤ s) : flipStart s ≤ flipStart t := by
  induction t with
  | bot => exact le_top
  | coe t =>
    induction s with
    | bot => simp at h
    | coe s => exact WithTop.coe_le_coe.2 (neg_le_neg (WithBot.coe_le_coe.1 h))

lemma mirror_seen {row : Row} {s' : WithBot ℝ} {e' : WithTop ℝ} (h : (mirror row).seen = .within s' e') : ∃ s e, row.seen = .within s e ∧ s' = flipEnd e ∧ e' = flipStart s := by
  unfold mirror at h
  cases hs : row.seen with
  | failedAt x => rw [hs] at h; simp at h
  | within s e =>
    rw [hs] at h
    obtain ⟨h1, h2⟩ := Seen.within.inj h
    exact ⟨s, e, rfl, h1.symm, h2.symm⟩

lemma sound_mirror {row : Row} (h : Sound row) : Sound (mirror row) := by
  refine ⟨h.1, fun s' e' hs => ?_⟩
  obtain ⟨s, e, h1, rfl, rfl⟩ := mirror_seen hs
  obtain ⟨h2, h3⟩ := h.2 s e h1
  exact ⟨flipEnd_le h3, flipStart_le h2⟩

lemma flipStart_coe {s : WithBot ℝ} {x : ℝ} (h : flipStart s = (x : WithTop ℝ)) : s = ((-x : ℝ) : WithBot ℝ) := by
  induction s with
  | bot => simp [flipStart] at h
  | coe s =>
    have : -s = x := WithTop.coe_injective h
    rw [← this, neg_neg]

lemma endsBy_mirror {A : ℝ} {row : Row} (h : StartsFrom A row) : EndsBy (-A) (mirror row) := by
  constructor
  · intro r hr
    have := h.1 (-r) (flipStart_coe hr)
    linarith
  · intro s' e hs
    obtain ⟨s, e', h1, -, h2⟩ := mirror_seen hs
    have h3 := flipStart_coe h2.symm
    have := h.2 (-e) e' (by rw [h1, h3])
    linarith

lemma height_flip (P : ℝ × ℝ) (A : ℝ) : height (flipLine P) (-A) = 1 - height P A := by simp only [height, flipLine]; ring

/-- **Theorem 8 (b)** of uniform_any.rst. Where `a ≤ A`, what a unit with a start of its window adds is the same on a ray from `(0, 1)`. (`0 ≤ height P A` says that the law with the line `P` has `a ≤ A`.) -/
theorem ray_constant' {A : ℝ} {row : Row} (hs : Sound row) (hf : ∃ t : ℝ, row.t = (t : WithBot ℝ)) (hE : StartsFrom A row) (hl : 0 < l) (hu : 0 ≤ P.1) (hA : 0 ≤ height P A)
    (hA' : 0 ≤ height ((0, 1) + l • (P - (0, 1))) A) (hN : 0 < rowValue P row) (hD : 0 < windowValue P row) :
    rowTerm ((0, 1) + l • (P - (0, 1))) row = rowTerm P row := by
  have e : flipLine ((0, 1) + l • (P - (0, 1))) = l • flipLine P := by ext <;> simp [flipLine]; ring
  obtain ⟨t, ht⟩ := hf
  rw [← term_flip, ← term_flip P, e]
  refine ray_constant (B := -A) (sound_mirror hs) ⟨-t, by show flipStart row.t = _; rw [ht]; rfl⟩ (endsBy_mirror hE) hl hu (by rw [height_flip]; linarith) ?_
    (by rw [(value_flip P row).1]; exact hN) (by rw [(value_flip P row).2]; exact hD)
  rw [← e, height_flip]; linarith

lemma slope_mirror {c ν : ℝ × ℝ} {row : Row} (h : Slope c row ν) : Slope (flipLine c) (mirror row) (ν.1, -ν.2) := by
  unfold Slope mirror at *
  cases hs : row.seen with
  | failedAt x =>
    rw [hs] at h
    have h : ν = (1, 0) := h
    subst h
    show ((1:ℝ), -(0:ℝ)) = (1, 0)
    simp
  | within s e =>
    rw [hs] at h
    obtain ⟨ν₁, ν₂, h1, h2, rfl⟩ := h
    -- what was the start is now the end
    have k1 : HighSlope (flipLine c) (flipStart s) (-ν₂.1, ν₂.2) := by
      induction s with
      | bot => obtain rfl : ν₂ = 0 := h2; show ((-(0:ℝ)), (0:ℝ)) = 0; simp
      | coe x =>
        have e : height (flipLine c) (-x) = 1 - height c x := height_flip c x
        rcases h2 with ⟨h3, rfl⟩ | ⟨h3, rfl⟩
        · exact Or.inl ⟨by rw [e]; linarith, by simp⟩
        · exact Or.inr ⟨by rw [e]; linarith, rfl⟩
    have k2 : LowSlope (flipLine c) (flipEnd e) (-ν₁.1, ν₁.2) := by
      induction e with
      | top => obtain rfl : ν₁ = 0 := h1; show ((-(0:ℝ)), (0:ℝ)) = 0; simp
      | coe x =>
        have e : height (flipLine c) (-x) = 1 - height c x := height_flip c x
        rcases h1 with ⟨h3, rfl⟩ | ⟨h3, rfl⟩
        · exact Or.inl ⟨by rw [e]; linarith, by simp⟩
        · exact Or.inr ⟨by rw [e]; linarith, rfl⟩
    refine ⟨_, _, k1, k2, ?_⟩
    ext <;> simp <;> ring

lemma dot_mirror (ν P c : ℝ × ℝ) : dot (ν.1, -ν.2) (flipLine P) - dot (ν.1, -ν.2) (flipLine c) = dot ν P - dot ν c := by
  simp only [dot, flipLine]; ring

lemma flipLine_comb (P Q : ℝ × ℝ) {p q : ℝ} (h : p + q = 1) : flipLine (p • P + q • Q) = p • flipLine P + q • flipLine Q := by
  obtain rfl : q = 1 - p := by linarith
  ext <;> simp [flipLine]; ring

lemma hull_flip {P₁ P₂ : ℝ × ℝ} (hP : P ∈ convexHull ℝ ({(0, 1), P₁, P₂} : Set (ℝ × ℝ))) : flipLine P ∈ convexHull ℝ ({0, flipLine P₁, flipLine P₂} : Set (ℝ × ℝ)) := by
  have hc : Convex ℝ {P | flipLine P ∈ convexHull ℝ ({0, flipLine P₁, flipLine P₂} : Set (ℝ × ℝ))} := by
    intro P hP Q hQ p q hp hq hpq
    show flipLine (p • P + q • Q) ∈ convexHull ℝ ({0, flipLine P₁, flipLine P₂} : Set (ℝ × ℝ))
    rw [flipLine_comb _ _ hpq]
    exact convex_convexHull ℝ _ hP hQ hp hq hpq
  refine convexHull_min ?_ hc hP
  have e : flipLine (0, 1) = 0 := by ext <;> simp [flipLine]
  rintro R (rfl | rfl | hR)
  · exact subset_convexHull ℝ _ (by rw [e]; simp)
  · exact subset_convexHull ℝ _ (by simp)
  · rw [mem_singleton_iff.1 hR]; exact subset_convexHull ℝ _ (by simp)

lemma mirror_mirror (row : Row) : mirror (mirror row) = row := by
  obtain ⟨seen, t, r, w⟩ := row
  have h1 : ∀ s : WithBot ℝ, flipEnd (flipStart s) = s := by
    intro s; induction s with
    | bot => rfl
    | coe x => show ((-(-x) : ℝ) : WithBot ℝ) = x; rw [neg_neg]
  have h2 : ∀ e : WithTop ℝ, flipStart (flipEnd e) = e := by
    intro e; induction e with
    | top => rfl
    | coe x => show ((-(-x) : ℝ) : WithTop ℝ) = x; rw [neg_neg]
  cases seen with
  | failedAt x => simp [mirror, h1, h2]
  | within s e => simp [mirror, h1, h2]

/-- **Theorem 8 (d)** of uniform_any.rst, the mirror image: a triangle with the corner `(0, 1)` in `a ≤ A`, `G` of units with a start of their window and `H` of units without. -/
theorem corner_ceiling_both' {a b A : ℝ} (hleg : ∀ row ∈ rows, row.Legal) (hE : ∀ row ∈ rows, StartsFrom A row) (G H : Row → Prop) (c ν : Row → ℝ × ℝ)
    (hG : ∀ row ∈ rows, G row → ∃ t : ℝ, row.t = (t : WithBot ℝ)) (hH : ∀ row ∈ rows, H row → row.t = ⊥)
    (hout : ∀ row ∈ rows, ¬G row → ¬H row → ∃ s e, row.seen = .within s e)
    (hc : ∀ row ∈ rows, G row ∨ H row → 0 < rowValue (c row) row ∧ Slope (c row) row (ν row))
    (hDG : ∀ row ∈ rows, G row → 0 < windowValue P₁ row ∧ 0 < windowValue P₂ row)
    (hDH : ∀ row ∈ rows, H row → 0 < windowValue P₁ row ∧ 0 < windowValue P₂ row)
    (h1 : 0 ≤ P₁.1 ∧ 0 ≤ height P₁ A) (h2 : 0 ≤ P₂.1 ∧ 0 ≤ height P₂ A) (hab : a < b)
    (hP : lineOf a b ∈ convexHull ℝ ({(0, 1), P₁, P₂} : Set (ℝ × ℝ))) (hpos : 0 < lik rows a b) :
    log (lik rows a b) ≤ max (max (boundSum rows G c ν P₁ + boundSum rows H c ν P₁) (boundSum rows G c ν P₂ + boundSum rows H c ν P₂))
      (max (boundSum rows G c ν P₁) (boundSum rows G c ν P₂) + boundSum rows H c ν (0, 1)) := by
  obtain ⟨hlive, e⟩ := log_lik_line hleg hab hpos
  rw [e]
  set P := lineOf a b
  -- everything in the mirror
  set c' := fun row => flipLine (c (mirror row)) with hc'
  set ν' := fun row => ((ν (mirror row)).1, -(ν (mirror row)).2) with hν'
  have sums : ∀ (S : Row → Prop) (R : ℝ × ℝ), boundSum (rows.map mirror) (fun row => S (mirror row)) c' ν' (flipLine R) = boundSum rows S c ν R := by
    intro S R
    classical
    unfold boundSum
    rw [List.map_map]
    congr 1
    refine List.map_congr_left fun row _ => ?_
    simp only [Function.comp, mirror_mirror, hc', hν']
    by_cases hS : S row
    · simp only [hS, ite_true]
      unfold rowBound touch
      rw [(value_flip (c row) row).1, (value_flip R row).2, dot_mirror]; rfl
    · simp only [hS, ite_false]
  have eL : lineSum (rows.map mirror) (flipLine P) = lineSum rows P := by
    unfold lineSum; rw [List.map_map]; congr 1
    exact List.map_congr_left fun row _ => term_flip P row
  have e0 : flipLine (0, 1) = 0 := by ext <;> simp [flipLine]
  have win : ∀ row : Row, ∀ R, windowValue (flipLine R) (mirror row) = windowValue R row := fun row R => (value_flip R row).2
  have low0 : ∀ row ∈ rows, H row → 0 < windowValue (0, 1) row := by
    intro row hrow h
    unfold windowValue
    rw [hH row hrow h, mass]
    have : high (0, 1) row.r = 1 := by
      generalize row.r = r
      induction r with
      | top => rfl
      | coe x => show min 1 (height (0, 1) x) = 1; simp [height]
    rw [this]; exact (by norm_num : (0:ℝ) < 1 - 0)
  rw [← sums G, ← sums G, ← sums H, ← sums H, ← sums H (0, 1), e0, ← eL]
  refine corner_lineSum (B := -A) ?_ ?_ (fun row => G (mirror row)) (fun row => H (mirror row)) c' ν' ?_ ?_ ?_ ?_ ?_ ?_ ⟨h1.1, by rw [height_flip]; linarith [h1.2]⟩
    ⟨h2.1, by rw [height_flip]; linarith [h2.2]⟩ (hull_flip hP) (lineOf_pos hab) ?_
  all_goals
    intro row' hrow'
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.1 hrow'
    try simp only [mirror_mirror]
  · exact sound_mirror (sound_of_legal (hleg row hrow))
  · exact endsBy_mirror (hE row hrow)
  · intro h
    obtain ⟨t, ht⟩ := hG row hrow h
    exact ⟨-t, by show flipStart row.t = _; rw [ht]; rfl⟩
  · intro h h'
    obtain ⟨t, ht⟩ := hG row hrow h
    exact WithBot.coe_ne_bot (ht.symm.trans (hH row hrow h'))
  · intro h h'
    obtain ⟨s, e, hs⟩ := hout row hrow h h'
    exact ⟨flipEnd e, flipStart s, by unfold mirror; rw [hs]⟩
  · intro h
    obtain ⟨k1, k2⟩ := hc row hrow h
    simp only [hc', hν', mirror_mirror]
    exact ⟨by rw [(value_flip (c row) row).1]; exact k1, slope_mirror k2⟩
  · intro h; rw [win, win]; exact hDG row hrow h
  · intro h; rw [← e0, win, win, win]; exact ⟨low0 row hrow h, hDH row hrow h⟩
  · rw [(value_flip P row).1, (value_flip P row).2]; exact hlive row hrow

/-- **Theorem 8 (b)** of uniform_any.rst, the ceiling: over a triangle with the corners `(0, 1)`, `P₁`, `P₂` in `a ≤ A` that of Theorem 7 holds for units with a start of their window with the greater of the values at `P₁` and `P₂` alone. -/
theorem corner_ceiling' {a b A : ℝ} (hleg : ∀ row ∈ rows, row.Legal) (hE : ∀ row ∈ rows, StartsFrom A row) (G : Row → Prop) (c ν : Row → ℝ × ℝ)
    (hG : ∀ row ∈ rows, G row → ∃ t : ℝ, row.t = (t : WithBot ℝ))
    (hout : ∀ row ∈ rows, ¬G row → ∃ s e, row.seen = .within s e)
    (hc : ∀ row ∈ rows, G row → 0 < rowValue (c row) row ∧ Slope (c row) row (ν row))
    (hDG : ∀ row ∈ rows, G row → 0 < windowValue P₁ row ∧ 0 < windowValue P₂ row)
    (h1 : 0 ≤ P₁.1 ∧ 0 ≤ height P₁ A) (h2 : 0 ≤ P₂.1 ∧ 0 ≤ height P₂ A) (hab : a < b)
    (hP : lineOf a b ∈ convexHull ℝ ({(0, 1), P₁, P₂} : Set (ℝ × ℝ))) (hpos : 0 < lik rows a b) :
    log (lik rows a b) ≤ max (boundSum rows G c ν P₁) (boundSum rows G c ν P₂) := by
  have := corner_ceiling_both' hleg hE G (fun _ => False) c ν hG (fun _ _ h => h.elim) (fun row hrow h _ => hout row hrow h)
    (fun row hrow h => hc row hrow (h.resolve_right id)) hDG (fun _ _ h => h.elim) h1 h2 hab hP hpos
  simpa [boundSum_none] using this

/-! ## (c) -/

lemma low_early {A s : ℝ} (hu : 0 ≤ P.1) (hA : 0 ≤ height P A) (hs : A ≤ s) : low P (s : WithBot ℝ) = height P s :=
  max_eq_right (hA.trans (height_mono hu hs))

/-- **Theorem 8 (c)** of uniform_any.rst. Where `a ≤ A` and `b ≥ B`, a unit with both ends of its window adds a constant: the same for any two laws. -/
theorem both_constant {A : ℝ} {row : Row} (hs : Sound row) (ht : ∃ t : ℝ, row.t = (t : WithBot ℝ)) (hr : ∃ r : ℝ, row.r = (r : WithTop ℝ)) (hE : EndsBy B row) (hS : StartsFrom A row)
    (hP : 0 < P.1 ∧ 0 ≤ height P A ∧ height P B ≤ 1) (hQ : 0 < Q.1 ∧ 0 ≤ height Q A ∧ height Q B ≤ 1)
    (hN : 0 < rowValue P row) (hD : 0 < windowValue P row) : rowTerm P row = rowTerm Q row := by
  obtain ⟨t, ht⟩ := ht
  obtain ⟨r, hr⟩ := hr
  have mass_eq : ∀ R : ℝ × ℝ, 0 < R.1 ∧ 0 ≤ height R A ∧ height R B ≤ 1 → ∀ s e : ℝ, A ≤ s → e ≤ B → mass R (s : WithBot ℝ) (e : WithTop ℝ) = R.1 * (e - s) := by
    intro R hR s e h1 h2
    rw [mass, high_late hR.1.le hR.2.2 h2, low_early hR.1.le hR.2.1 h1]; unfold height; ring
  have win : ∀ R : ℝ × ℝ, 0 < R.1 ∧ 0 ≤ height R A ∧ height R B ≤ 1 → windowValue R row = R.1 * (r - t) := by
    intro R hR; unfold windowValue; rw [ht, hr]; exact mass_eq R hR t r (hS.1 t ht) (hE.1 r hr)
  obtain ⟨k, hk⟩ : ∃ k : ℝ, ∀ R : ℝ × ℝ, 0 < R.1 ∧ 0 ≤ height R A ∧ height R B ≤ 1 → rowValue R row = R.1 * k := by
    cases he : row.seen with
    | failedAt x => exact ⟨1, fun R _ => by unfold rowValue; rw [he, mul_one]⟩
    | within s e =>
      obtain ⟨x, rfl⟩ := has_end hs hr he
      have h1 := (hs.2 s _ he).1
      rw [ht] at h1
      induction s with
      | bot => simp at h1
      | coe s => exact ⟨x - s, fun R hR => by unfold rowValue; rw [he]; exact mass_eq R hR s x (hS.2 s _ he) (hE.2 _ x he)⟩
  rw [hk P hP] at hN
  rw [win P hP] at hD
  have kpos := (mul_pos_iff_of_pos_left hP.1).1 hN
  have wpos := (mul_pos_iff_of_pos_left hP.1).1 hD
  rw [rowTerm, rowTerm, hk P hP, hk Q hQ, win P hP, win Q hQ, log_mul hP.1.ne' kpos.ne', log_mul hP.1.ne' wpos.ne', log_mul hQ.1.ne' kpos.ne', log_mul hQ.1.ne' wpos.ne']
  ring

end Surpyval.UniformAnyRays

#print axioms Surpyval.UniformAnyRays.ray_constant
#print axioms Surpyval.UniformAnyRays.corner_ceiling
#print axioms Surpyval.UniformAnyRays.ray_constant'
#print axioms Surpyval.UniformAnyRays.corner_ceiling'
#print axioms Surpyval.UniformAnyRays.both_constant
#print axioms Surpyval.UniformAnyRays.corner_ceiling_both
#print axioms Surpyval.UniformAnyRays.corner_ceiling_both'
