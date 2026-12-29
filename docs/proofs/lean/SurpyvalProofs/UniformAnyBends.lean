import SurpyvalProofs.UniformAnyRays
import SurpyvalProofs.GeneralBest

/-!
# The Uniform for any data: where the likelihood is concave

**Theorem 9** of `docs/proofs/uniform_any.rst`. On a convex set `K` of `(u, v)` let every `D` be by one formula, with the slope `δ`, and `D ≥ Dlow > 0`; for the units that `I` picks let `N` be by one formula, with the slope `ν`, and `N ≤ Nhigh`. If the matrix
`Σ w δ δ' / Dlow² - Σ w ν ν' / Nhigh²` has no positive eigenvalue (`NoneRises`: its quadratic form is nowhere above 0), the log-likelihood is concave on `K` (`uniform_concave`) and below its tangent at any point of `K` (`uniform_below_tangent`).

`leave_out`: a range may be left out of the sum, which is then no lower. So the bound holds at a limit where a range has `N = D = 0`, by the others.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyBends

open UniformAnyDefinitions UniformAnyLines UniformAnyNoWindows UniformAnyCeiling

/-- `f` is by one formula on `K`, with the slope `ν`. -/
def OneFormula (K : Set (ℝ × ℝ)) (f : ℝ × ℝ → ℝ) (ν : ℝ × ℝ) : Prop := ∀ P ∈ K, ∀ Q ∈ K, f Q = f P + (dot ν Q - dot ν P)

/-- What Theorem 9 asks for on `K`. -/
structure OnSet (rows : List Row) (K : Set (ℝ × ℝ)) (I : Row → Prop) (ν δ : Row → ℝ × ℝ) (Nhigh Dlow : Row → ℝ) : Prop where
  convex : Convex ℝ K
  weight : ∀ row ∈ rows, 0 ≤ row.w
  window : ∀ row ∈ rows, OneFormula K (fun P => windowValue P row) (δ row)
  low : ∀ row ∈ rows, 0 < Dlow row ∧ ∀ P ∈ K, Dlow row ≤ windowValue P row
  known : ∀ row ∈ rows, I row → OneFormula K (fun P => rowValue P row) (ν row)
  high : ∀ row ∈ rows, I row → ∀ P ∈ K, rowValue P row ≤ Nhigh row

open Classical in
/-- The quadratic form of the matrix of Theorem 9 is nowhere above 0. -/
def NoneRises (rows : List Row) (I : Row → Prop) (ν δ : Row → ℝ × ℝ) (Nhigh Dlow : Row → ℝ) : Prop :=
  ∀ x : ℝ × ℝ, (rows.map fun row => row.w * (dot (δ row) x ^ 2 / Dlow row ^ 2) - if I row then row.w * (dot (ν row) x ^ 2 / Nhigh row ^ 2) else 0).sum ≤ 0

variable {rows : List Row} {K : Set (ℝ × ℝ)} {I : Row → Prop} {ν δ : Row → ℝ × ℝ} {Nhigh Dlow : Row → ℝ} {P Q R : ℝ × ℝ}

lemma dot_sub (ν P Q : ℝ × ℝ) : dot ν (P - Q) = dot ν P - dot ν Q := by simp only [dot, Prod.fst_sub, Prod.snd_sub]; ring

lemma dot_line (ν P Q : ℝ × ℝ) (t : ℝ) : dot ν (P + t • (Q - P)) = dot ν P + t * dot ν (Q - P) := by
  simp only [dot, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, Prod.fst_sub, Prod.snd_sub, smul_eq_mul]; ring

/-- The points of `K` at which every row is possible. -/
def Good (rows : List Row) (K : Set (ℝ × ℝ)) : Set (ℝ × ℝ) := {P | P ∈ K ∧ ∀ row ∈ rows, 0 < rowValue P row}

lemma good_convex (hK : Convex ℝ K) : Convex ℝ (Good rows K) := fun P hP Q hQ _ _ hp hq hpq =>
  ⟨hK hP.1 hQ.1 hp hq hpq, fun row hrow => (mix_pos (hP.2 row hrow) (hQ.2 row hrow) hp hq hpq).trans_le (rowValue_concave P Q row hp hq hpq)⟩

lemma line_mem {J : Set (ℝ × ℝ)} (hJ : Convex ℝ J) (hP : P ∈ J) (hQ : Q ∈ J) {t : ℝ} (ht : t ∈ Icc (0:ℝ) 1) : P + t • (Q - P) ∈ J := by
  have := hJ hP hQ (sub_nonneg.2 ht.2) ht.1 (by ring)
  have e : (1 - t) • P + t • Q = P + t • (Q - P) := by rw [smul_sub, sub_smul, one_smul]; abel
  rwa [e] at this

open Classical in
/-- The part of the log-likelihood that is by one formula, each formula carried on beyond `K` from `R`. -/
noncomputable def smooth (rows : List Row) (I : Row → Prop) (ν δ : Row → ℝ × ℝ) (R P : ℝ × ℝ) : ℝ :=
  (rows.map fun row => (if I row then row.w * log (rowValue R row + (dot (ν row) P - dot (ν row) R)) else 0)
    - row.w * log (windowValue R row + (dot (δ row) P - dot (δ row) R))).sum

lemma sum_hasDerivAt {f f' : Row → ℝ → ℝ} {t : ℝ} {l : List Row} (h : ∀ row ∈ l, HasDerivAt (f row) (f' row t) t) :
    HasDerivAt (fun s => (l.map fun row => f row s).sum) (l.map fun row => f' row t).sum t := by
  induction l with
  | nil => simpa using hasDerivAt_const t (0:ℝ)
  | cons r l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h r (by simp)).add (ih fun q hq => h q (by simp [hq]))

lemma ite_hasDerivAt {p : Prop} [Decidable p] {f : ℝ → ℝ} {f' t : ℝ} (h : p → HasDerivAt f f' t) :
    HasDerivAt (fun s => if p then f s else 0) (if p then f' else 0) t := by
  by_cases hp : p
  · rw [show (fun s => if p then f s else 0) = f from funext fun s => ite_eq_left hp, ite_eq_left hp]; exact h hp
  · rw [show (fun s => if p then f s else 0) = fun _ => 0 from funext fun s => ite_eq_right hp, ite_eq_right hp]; exact hasDerivAt_const _ _

/-- That part is concave on the points of `K` at which every row is possible. -/
lemma smooth_concave (h : OnSet rows K I ν δ Nhigh Dlow) (hn : NoneRises rows I ν δ Nhigh Dlow) (hR : R ∈ K) : ConcaveOn ℝ (Good rows K) (smooth rows I ν δ R) := by
  classical
  refine GeneralBest.concaveOn_of_lines (good_convex h.convex) fun P hP Q hQ => ?_
  set x := Q - P with hx
  -- along the line
  set N : Row → ℝ → ℝ := fun row t => rowValue R row + (dot (ν row) P + t * dot (ν row) x - dot (ν row) R) with hNdef
  set D : Row → ℝ → ℝ := fun row t => windowValue R row + (dot (δ row) P + t * dot (δ row) x - dot (δ row) R) with hDdef
  have eN : ∀ row ∈ rows, I row → ∀ t ∈ Icc (0:ℝ) 1, N row t = rowValue (P + t • x) row := by
    intro row hrow hI t ht
    have : rowValue (P + t • x) row = rowValue R row + (dot (ν row) (P + t • x) - dot (ν row) R) := h.known row hrow hI R hR (P + t • x) (line_mem h.convex hP.1 hQ.1 ht)
    simp only [hNdef]; rw [this, hx, dot_line]
  have eD : ∀ row ∈ rows, ∀ t ∈ Icc (0:ℝ) 1, D row t = windowValue (P + t • x) row := by
    intro row hrow t ht
    have : windowValue (P + t • x) row = windowValue R row + (dot (δ row) (P + t • x) - dot (δ row) R) := h.window row hrow R hR (P + t • x) (line_mem h.convex hP.1 hQ.1 ht)
    simp only [hDdef]; rw [this, hx, dot_line]
  refine ⟨fun t => (rows.map fun row => (if I row then row.w * (dot (ν row) x / N row t) else 0) - row.w * (dot (δ row) x / D row t)).sum,
    fun t => (rows.map fun row => (if I row then row.w * (-(dot (ν row) x ^ 2) / N row t ^ 2) else 0) - row.w * (-(dot (δ row) x ^ 2) / D row t ^ 2)).sum, fun t ht => ?_⟩
  have posN : ∀ row ∈ rows, I row → 0 < N row t := fun row hrow hI => by
    rw [eN row hrow hI t ht]; exact (line_mem (good_convex h.convex) hP hQ ht).2 row hrow
  have posD : ∀ row ∈ rows, 0 < D row t := fun row hrow => by
    rw [eD row hrow t ht]
    exact (h.low row hrow).1.trans_le ((h.low row hrow).2 _ (line_mem h.convex hP.1 hQ.1 ht))
  have dN : ∀ row, HasDerivAt (N row) (dot (ν row) x) t := by
    intro row
    have e : N row = fun t => (rowValue R row + dot (ν row) P - dot (ν row) R) + t * dot (ν row) x := by
      funext s; simp only [hNdef]; ring
    rw [e]; simpa using ((hasDerivAt_id t).mul_const (dot (ν row) x)).const_add (rowValue R row + dot (ν row) P - dot (ν row) R)
  have dD : ∀ row, HasDerivAt (D row) (dot (δ row) x) t := by
    intro row
    have e : D row = fun t => (windowValue R row + dot (δ row) P - dot (δ row) R) + t * dot (δ row) x := by
      funext s; simp only [hDdef]; ring
    rw [e]; simpa using ((hasDerivAt_id t).mul_const (dot (δ row) x)).const_add (windowValue R row + dot (δ row) P - dot (δ row) R)
  refine ⟨?_, ?_, ?_⟩
  · have e : (fun t => smooth rows I ν δ R (P + t • x)) = fun t => (rows.map fun row => (if I row then row.w * log (N row t) else 0) - row.w * log (D row t)).sum := by
      funext s; unfold smooth; congr 1
      refine List.map_congr_left fun row _ => ?_
      simp only [hNdef, hDdef]; rw [hx, dot_line, dot_line]
    rw [e]
    refine sum_hasDerivAt (f := fun row t => (if I row then row.w * log (N row t) else 0) - row.w * log (D row t))
      (f' := fun row t => (if I row then row.w * (dot (ν row) x / N row t) else 0) - row.w * (dot (δ row) x / D row t)) fun row hrow => ?_
    exact HasDerivAt.sub (ite_hasDerivAt fun hI => ((dN row).log (posN row hrow hI).ne').const_mul _) (((dD row).log (posD row hrow).ne').const_mul _)
  · refine sum_hasDerivAt (f := fun row t => (if I row then row.w * (dot (ν row) x / N row t) else 0) - row.w * (dot (δ row) x / D row t))
      (f' := fun row t => (if I row then row.w * (-(dot (ν row) x ^ 2) / N row t ^ 2) else 0) - row.w * (-(dot (δ row) x ^ 2) / D row t ^ 2)) fun row hrow => ?_
    refine HasDerivAt.sub ?_ ?_
    · refine ite_hasDerivAt fun hI => (((hasDerivAt_const t (dot (ν row) x)).div (dN row) (posN row hrow hI).ne').const_mul _).congr_deriv ?_
      congr 2; ring
    · refine (((hasDerivAt_const t (dot (δ row) x)).div (dD row) (posD row hrow).ne').const_mul _).congr_deriv ?_
      congr 2; ring
  · refine (List.sum_le_sum fun row hrow => ?_).trans (hn x)
    have hw := h.weight row hrow
    have k1 : dot (δ row) x ^ 2 / D row t ^ 2 ≤ dot (δ row) x ^ 2 / Dlow row ^ 2 := by
      obtain ⟨l0, l1⟩ := h.low row hrow
      have l2 := l1 _ (line_mem h.convex hP.1 hQ.1 ht)
      rw [← eD row hrow t ht] at l2
      exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (pow_le_pow_left₀ l0.le l2 2)
    have k1' := mul_le_mul_of_nonneg_left k1 hw
    have e1 : row.w * (-(dot (δ row) x ^ 2) / D row t ^ 2) = -(row.w * (dot (δ row) x ^ 2 / D row t ^ 2)) := by ring
    rw [e1]
    by_cases hI : I row
    · simp only [hI, ite_true]
      have l2 := h.high row hrow hI _ (line_mem h.convex hP.1 hQ.1 ht)
      rw [← eN row hrow hI t ht] at l2
      have n0 := posN row hrow hI
      have k2 : dot (ν row) x ^ 2 / Nhigh row ^ 2 ≤ dot (ν row) x ^ 2 / N row t ^ 2 :=
        div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (pow_le_pow_left₀ n0.le l2 2)
      have k2' := mul_le_mul_of_nonneg_left k2 hw
      have e2 : row.w * (-(dot (ν row) x ^ 2) / N row t ^ 2) = -(row.w * (dot (ν row) x ^ 2 / N row t ^ 2)) := by ring
      rw [e2]; linarith
    · simp only [hI, ite_false]; linarith

open Classical in
/-- The rows whose `N` is not by one formula. -/
noncomputable def others (rows : List Row) (I : Row → Prop) (P : ℝ × ℝ) : ℝ := (rows.map fun row => if I row then 0 else row.w * log (rowValue P row)).sum

lemma lineSum_split (h : OnSet rows K I ν δ Nhigh Dlow) (hR : R ∈ K) (hP : P ∈ K) : lineSum rows P = smooth rows I ν δ R P + others rows I P := by
  classical
  have e : lineSum rows P = (rows.map fun row => ((if I row then row.w * log (rowValue R row + (dot (ν row) P - dot (ν row) R)) else 0)
    - row.w * log (windowValue R row + (dot (δ row) P - dot (δ row) R))) + if I row then 0 else row.w * log (rowValue P row)).sum := by
    unfold lineSum; congr 1
    refine List.map_congr_left fun row hrow => ?_
    have h1 := h.window row hrow R hR P hP
    simp only at h1
    rw [← h1, rowTerm]
    by_cases hI : I row
    · have h2 := h.known row hrow hI R hR P hP
      simp only at h2
      simp only [hI, ite_true]; rw [← h2]; ring
    · simp only [hI, ite_false]; ring
  rw [e]; unfold smooth others
  clear * -
  induction rows with
  | nil => simp
  | cons r l ih => simp only [List.map_cons, List.sum_cons]; rw [ih]; ring

lemma others_concave (hw : ∀ row ∈ rows, 0 ≤ row.w) (hK : Convex ℝ K) : ConcaveOn ℝ (Good rows K) (others rows I) := by
  classical
  have gen : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → ConcaveOn ℝ (Good rows K) fun P => (l.map fun row => if I row then 0 else row.w * log (rowValue P row)).sum := by
    intro l
    induction l with
    | nil => intro _; simpa using concaveOn_const (0:ℝ) (good_convex hK)
    | cons row l ih =>
      intro hsub
      simp only [List.map_cons, List.sum_cons]
      refine ConcaveOn.add ?_ (ih fun q hq => hsub q (by simp [hq]))
      have hrow := hsub row (by simp)
      by_cases hI : I row
      · simp only [hI, ite_true]; exact concaveOn_const (0:ℝ) (good_convex hK)
      · simp only [hI, ite_false]
        refine ⟨good_convex hK, fun P hP Q hQ p q hp hq hpq => ?_⟩
        have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (hP.2 row hrow)) (mem_Ioi.2 (hQ.2 row hrow)) hp hq hpq
        have h2 := log_le_log (mix_pos (hP.2 row hrow) (hQ.2 row hrow) hp hq hpq) (rowValue_concave P Q row hp hq hpq)
        simp only [smul_eq_mul] at h1 ⊢
        have := mul_le_mul_of_nonneg_left (h1.trans h2) (hw row hrow)
        linarith
  exact gen rows fun _ h => h

/-- **Theorem 9** of uniform_any.rst, concave. If the matrix has no positive eigenvalue, the log-likelihood is concave on `K` (where the data are possible; elsewhere it is minus infinity). -/
theorem uniform_concave (h : OnSet rows K I ν δ Nhigh Dlow) (hn : NoneRises rows I ν δ Nhigh Dlow) : ConcaveOn ℝ (Good rows K) (lineSum rows) := by
  refine ⟨good_convex h.convex, fun P hP Q hQ p q hp hq hpq => ?_⟩
  have hc := (smooth_concave h hn hP.1).add (others_concave (I := I) h.weight h.convex)
  have := hc.2 hP hQ hp hq hpq
  rw [lineSum_split h hP.1 hP.1, lineSum_split h hP.1 hQ.1, lineSum_split h hP.1 (h.convex hP.1 hQ.1 hp hq hpq)]
  exact this

/-- The slope of the log-likelihood at `P`, with the slope `ν` of the formula of each `N` there. -/
noncomputable def slopeAt (rows : List Row) (ν δ : Row → ℝ × ℝ) (P x : ℝ × ℝ) : ℝ :=
  (rows.map fun row => row.w * (dot (ν row) x / rowValue P row - dot (δ row) x / windowValue P row)).sum

/-- **Theorem 9** of uniform_any.rst, the tangent. For any point `P` of `K` the log-likelihood on `K` is at most its value at `P` and its slope there times the way from `P`. -/
theorem uniform_below_tangent (h : OnSet rows K I ν δ Nhigh Dlow) (hn : NoneRises rows I ν δ Nhigh Dlow) (hs : ∀ row ∈ rows, ¬I row → Slope P row (ν row))
    (hP : P ∈ Good rows K) (hQ : Q ∈ Good rows K) : lineSum rows Q ≤ lineSum rows P + slopeAt rows ν δ P (Q - P) := by
  classical
  -- the part by one formula is below its tangent
  have hd : HasDerivAt (fun t : ℝ => smooth rows I ν δ P (P + t • (Q - P)))
      (rows.map fun row => (if I row then row.w * (dot (ν row) (Q - P) / rowValue P row) else 0) - row.w * (dot (δ row) (Q - P) / windowValue P row)).sum 0 := by
    have e : (fun t : ℝ => smooth rows I ν δ P (P + t • (Q - P))) = fun t => (rows.map fun row => (if I row then row.w * log (rowValue P row + t * dot (ν row) (Q - P)) else 0)
        - row.w * log (windowValue P row + t * dot (δ row) (Q - P))).sum := by
      funext s; unfold smooth; congr 1
      refine List.map_congr_left fun row _ => ?_
      rw [dot_line, dot_line, add_sub_cancel_left, add_sub_cancel_left]
    rw [e]
    refine sum_hasDerivAt (f := fun row t => (if I row then row.w * log (rowValue P row + t * dot (ν row) (Q - P)) else 0) - row.w * log (windowValue P row + t * dot (δ row) (Q - P)))
      (f' := fun row _ => (if I row then row.w * (dot (ν row) (Q - P) / rowValue P row) else 0) - row.w * (dot (δ row) (Q - P) / windowValue P row)) fun row hrow => ?_
    have line : ∀ n a : ℝ, 0 < n → HasDerivAt (fun t : ℝ => log (n + t * a)) (a / n) 0 := by
      intro n a hn0
      have h1 : HasDerivAt (fun t : ℝ => n + t * a) a 0 := by simpa using ((hasDerivAt_id (0:ℝ)).mul_const a).const_add n
      have := h1.log (by simpa using hn0.ne')
      simpa using this
    have posD := (h.low row hrow).1.trans_le ((h.low row hrow).2 P hP.1)
    exact HasDerivAt.sub (ite_hasDerivAt fun _ => (line _ _ (hP.2 row hrow)).const_mul _) ((line _ _ posD).const_mul _)
  have k1 := GeneralBest.le_tangent (smooth_concave h hn hP.1) hP hQ hd
  -- each other row is below its own
  have k2 : others rows I Q ≤ others rows I P + (rows.map fun row => if I row then 0 else row.w * (dot (ν row) (Q - P) / rowValue P row)).sum := by
    have e : others rows I P + (rows.map fun row => if I row then 0 else row.w * (dot (ν row) (Q - P) / rowValue P row)).sum
        = (rows.map fun row => (if I row then 0 else row.w * log (rowValue P row)) + if I row then 0 else row.w * (dot (ν row) (Q - P) / rowValue P row)).sum := by
      unfold others
      clear * -
      induction rows with
      | nil => simp
      | cons r l ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; ring
    rw [e]
    refine List.sum_le_sum fun row hrow => ?_
    by_cases hI : I row
    · simp [hI]
    · simp only [hI, ite_false]
      have := log_le_touch (hs row hrow hI) (hP.2 row hrow) (hQ.2 row hrow)
      unfold touch at this
      rw [dot_sub]
      have := mul_le_mul_of_nonneg_left this (h.weight row hrow)
      linarith
  have e3 : slopeAt rows ν δ P (Q - P) = (rows.map fun row => (if I row then row.w * (dot (ν row) (Q - P) / rowValue P row) else 0) - row.w * (dot (δ row) (Q - P) / windowValue P row)).sum
      + (rows.map fun row => if I row then 0 else row.w * (dot (ν row) (Q - P) / rowValue P row)).sum := by
    unfold slopeAt
    clear * -
    induction rows with
    | nil => simp
    | cons r l ih =>
      simp only [List.map_cons, List.sum_cons]
      rw [ih]
      by_cases hI : I r <;> simp only [hI, ite_true, ite_false] <;> ring
  rw [lineSum_split h hP.1 hQ.1, lineSum_split h hP.1 hP.1, e3]
  linarith

/-- A range may be left out: the log-likelihood of all the rows is at most that of the others. -/
theorem leave_out (keep : Row → Bool) (hs : ∀ row ∈ rows, Sound row) (hr : ∀ row ∈ rows, keep row = false → ∃ s e, row.seen = .within s e)
    (hP : 0 ≤ P.1) (hlive : ∀ row ∈ rows, 0 < rowValue P row) : lineSum rows P ≤ lineSum (rows.filter keep) P := by
  unfold lineSum
  induction rows with
  | nil => simp
  | cons row l ih =>
    have i := ih (fun q hq => hs q (by simp [hq])) (fun q hq => hr q (by simp [hq])) fun q hq => hlive q (by simp [hq])
    cases hk : keep row with
    | true => simp only [List.filter_cons, hk, ite_true, List.map_cons, List.sum_cons]; linarith
    | false =>
      have := range_adds_nothing hP (hs row (by simp)) (hr row (by simp) hk) (hlive row (by simp))
      simp only [List.filter_cons, hk, Bool.false_eq_true, ite_false, List.map_cons, List.sum_cons]; linarith

end Surpyval.UniformAnyBends

#print axioms Surpyval.UniformAnyBends.uniform_concave
#print axioms Surpyval.UniformAnyBends.uniform_below_tangent
#print axioms Surpyval.UniformAnyBends.leave_out
