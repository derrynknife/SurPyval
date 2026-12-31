import SurpyvalProofs.RingTurns
import SurpyvalProofs.Brackets

/-!
# The slopes of the log-likelihood at complex shapes

For `docs/proofs/turning_count.rst`: what the rows add to the two slopes, for a complex shape `b` with a real part above 0 and a complex rate `k`. At real numbers they are
`rateSum` and `lineSum` (`cRate_real`, `cLine_real`), and they are analytic wherever the hazard of no range that a unit failed in is a multiple of `2 π i` other than 0 (`cRate_analytic`).
-/

open Set Filter Topology Complex
open scoped Real ComplexConjugate

namespace Surpyval.RingTurns

/-- The hazard of `(p, q]` at the rate 1: `hazSize` for a complex shape. -/
noncomputable def cHaz (p q : ℝ) (b : ℂ) : ℂ := ((q : ℂ) ^ b - (p : ℂ) ^ b) / b

/-- `hazSize` times `ageMean`, the slope of the hazard in the shape. -/
noncomputable def cHazMean (p q : ℝ) (b : ℂ) : ℂ := ((q : ℂ) ^ b * Real.log q - (p : ℂ) ^ b * Real.log p) / b - cHaz p q b / b

/-- `m` of the page. -/
noncomputable def cMean (p q : ℝ) (b : ℂ) : ℂ := cHazMean p q b / cHaz p q b

/-- `η`, and `D η` and `D (D η)`, `D = z d / dz`. -/
noncomputable def cEta (z : ℂ) : ℂ := z / (exp z - 1)
noncomputable def cEta1 (z : ℂ) : ℂ := cEta z * (1 - z - cEta z)
noncomputable def cEta2 (z : ℂ) : ℂ := cEta1 z * (1 - z - cEta z) + cEta z * (-z - cEta1 z)

/-- `F` at the end of a stretch, and 0 if it has none. -/
noncomputable def cEnd (F : ℝ → ℂ) : WithTop ℝ → ℂ
  | ⊤ => 0
  | (q : ℝ) => F q

/-- What a row adds: `e` for an exact failure, minus the hazard of the stretch run through, and `F` of the hazards of the ranges failed in. -/
noncomputable def cRow (e : ℂ) (F : ℂ → ℂ) (b k : ℂ) (row : Row) : ℂ :=
  row.n * (e * row.exact - k * cHaz row.l row.aliveAt b + cEnd (fun q => F (k * cHaz row.aliveAt q b)) row.goneBy - cEnd (fun r => F (k * cHaz row.l r b)) row.r)

/-- Over the rows. -/
noncomputable def cSum (rows : List Row) (F : Row → ℂ) : ℂ := (rows.map F).sum

/-- `ℓ_c`, `ℓ_cc` and `ℓ_ccc`, `c = log k`. -/
noncomputable def cRate (rows : List Row) (b k : ℂ) : ℂ := cSum rows (cRow 1 cEta b k)
noncomputable def cTwice (rows : List Row) (b k : ℂ) : ℂ := cSum rows (cRow 0 cEta1 b k)
noncomputable def cThrice (rows : List Row) (b k : ℂ) : ℂ := cSum rows (cRow 0 cEta2 b k)

/-- The same with each range at the rate `x + y m`, at which the log of its hazard moves if `log k` moves at the rate `x` and the shape at the rate `y`; an exact failure adds `e (x + y log p)`. -/
noncomputable def cRowAlong (e : ℂ) (F : ℂ → ℂ) (x y b k : ℂ) (row : Row) : ℂ :=
  row.n * (e * row.exact * (x + y * Real.log row.aliveAt) - k * (x * cHaz row.l row.aliveAt b + y * cHazMean row.l row.aliveAt b) +
    cEnd (fun q => F (k * cHaz row.aliveAt q b) * (x + y * cMean row.aliveAt q b)) row.goneBy - cEnd (fun r => F (k * cHaz row.l r b) * (x + y * cMean row.l r b)) row.r)

/-- The slope of the log-likelihood where `log k` moves at the rate `x` and the shape at the rate `y`, and how that moves with `log k`. -/
noncomputable def cAlong (rows : List Row) (x y b k : ℂ) : ℂ := cSum rows (cRowAlong 1 cEta x y b k)
noncomputable def cAlongMoves (rows : List Row) (x y b k : ℂ) : ℂ := cSum rows (cRowAlong 0 cEta1 x y b k)

/-- `(p, q]` is a range that a unit of the row failed in: the one it was found in, or its window. -/
def FailedIn (row : Row) (p q : ℝ) : Prop := p = row.aliveAt ∧ row.goneBy = q ∨ p = row.l ∧ row.r = q

lemma FailedIn.order {row : Row} (h : row.Legal) {p q : ℝ} (f : FailedIn row p q) : 0 ≤ p ∧ p < q := by
  obtain ⟨-, hl, hls, h1, h2, -⟩ := Row.parts h
  rcases f with ⟨rfl, e⟩ | ⟨rfl, e⟩
  · rw [e] at h1; exact ⟨hl.trans hls, WithTop.coe_lt_coe.mp h1⟩
  · rw [e] at h2; exact ⟨hl, WithTop.coe_lt_coe.mp h2⟩

lemma cEnd_congr {F G : ℝ → ℂ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → F x = G x) : cEnd F q = cEnd G q := by
  induction q with
  | top => rfl
  | coe q => exact h q rfl

lemma cSum_congr {rows : List Row} {F G : Row → ℂ} (h : ∀ row ∈ rows, F row = G row) : cSum rows F = cSum rows G := by
  unfold cSum; rw [List.map_congr_left h]

/-! ## At real numbers -/

lemma pow_real {x : ℝ} (hx : 0 ≤ x) (b : ℝ) : ((x : ℂ) ^ (b : ℂ)) = ((x ^ b : ℝ) : ℂ) := (ofReal_cpow hx b).symm

lemma cHaz_real {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (b : ℝ) : cHaz p q b = (hazSize p q b : ℝ) := by
  unfold cHaz hazSize; rw [pow_real hp, pow_real hq]; push_cast; rfl

lemma cHazMean_real {p q : ℝ} (hp : 0 ≤ p) (hpq : p ≤ q) {b : ℝ} (hb : 0 < b) : cHazMean p q b = (hazSize p q b * ageMean p q b : ℝ) := by
  have hq := hp.trans hpq
  unfold cHazMean; rw [cHaz_real hp hq, pow_real hp, pow_real hq]
  have : (q ^ b * Real.log q - p ^ b * Real.log p) / b - hazSize p q b / b = hazSize p q b * ageMean p q b := by
    unfold hazSize ageMean
    rcases hpq.eq_or_lt with rfl | hpq
    · simp
    · have := (power_gap hp hpq hb).ne'
      field_simp
  rw [← this]; push_cast; rfl

lemma cMean_real {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) {b : ℝ} (hb : 0 < b) : cMean p q b = (ageMean p q b : ℝ) := by
  unfold cMean
  rw [cHazMean_real hp hpq.le hb, cHaz_real hp (hp.trans hpq.le)]
  have := (hazSize_pos hp hpq hb).ne'
  push_cast
  rw [mul_div_cancel_left₀]; exact_mod_cast this

lemma cEta_real (z : ℝ) : cEta z = (etaOf z : ℝ) := by unfold cEta etaOf; push_cast; rfl

lemma cEnd_real {F : ℝ → ℂ} {G : ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → F x = (G x : ℝ)) : cEnd F q = (onEnd G q : ℝ) := by
  induction q with
  | top => simp [cEnd, onEnd]
  | coe q => exact h q rfl

lemma cSum_real {rows : List Row} {F : Row → ℂ} {G : Row → ℝ} (h : ∀ row ∈ rows, F row = (G row : ℝ)) : cSum rows F = (sumRows rows G : ℝ) := by
  rw [cSum_congr h]; unfold cSum sumRows
  induction rows with
  | nil => simp
  | cons row rows ih => simp [ih fun r hr => h r (List.mem_cons_of_mem _ hr)]

section real

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b)
include h

/-- `ℓ_c` at real numbers. -/
lemma cRate_real : cRate rows b k = (rateSum rows b k : ℝ) := by
  refine cSum_real fun row hr => ?_
  obtain ⟨-, hl, hls, -⟩ := Row.parts (h row hr)
  unfold cRow Row.inRate
  rw [cHaz_real hl (hl.trans hls), cEnd_real (G := fun q => etaOf (k * hazSize row.aliveAt q b)) fun x e => ?_, cEnd_real (G := fun r => etaOf (k * hazSize row.l r b)) fun x e => ?_]
  · push_cast; ring
  · have o := FailedIn.order (h row hr) (Or.inr ⟨rfl, e⟩)
    rw [cHaz_real o.1 (o.1.trans o.2.le), ← ofReal_mul, cEta_real]
  · have o := FailedIn.order (h row hr) (Or.inl ⟨rfl, e⟩)
    rw [cHaz_real o.1 (o.1.trans o.2.le), ← ofReal_mul, cEta_real]

include hb in
/-- `ℓ_b`, along a line, at real numbers. -/
lemma cAlong_real (φ : ℝ) : cAlong rows φ 1 b k = (lineSum rows φ b k : ℝ) := by
  refine cSum_real fun row hr => ?_
  obtain ⟨-, hl, hls, -⟩ := Row.parts (h row hr)
  unfold cRowAlong Row.alongLine
  rw [cHaz_real hl (hl.trans hls), cHazMean_real hl hls hb, cEnd_real (G := fun q => etaOf (k * hazSize row.aliveAt q b) * (φ + ageMean row.aliveAt q b)) fun x e => ?_,
    cEnd_real (G := fun r => etaOf (k * hazSize row.l r b) * (φ + ageMean row.l r b)) fun x e => ?_]
  · push_cast; ring
  · have o := FailedIn.order (h row hr) (Or.inr ⟨rfl, e⟩)
    rw [cHaz_real o.1 (o.1.trans o.2.le), ← ofReal_mul, cEta_real, cMean_real o.1 o.2 hb]; push_cast; ring
  · have o := FailedIn.order (h row hr) (Or.inl ⟨rfl, e⟩)
    rw [cHaz_real o.1 (o.1.trans o.2.le), ← ofReal_mul, cEta_real, cMean_real o.1 o.2 hb]; push_cast; ring

end real

/-- The slope along two paths, together. -/
lemma cAlong_split (rows : List Row) (x y b k : ℂ) : cAlong rows x y b k = x * cRate rows b k + y * cAlong rows 0 1 b k := by
  unfold cAlong cRate cSum
  induction rows with
  | nil => simp
  | cons row rows ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    have e : cRowAlong 1 cEta x y b k row = x * cRow 1 cEta b k row + y * cRowAlong 1 cEta 0 1 b k row := by
      unfold cRowAlong cRow
      have : ∀ (p : ℝ) (q : WithTop ℝ), cEnd (fun q => cEta (k * cHaz p q b) * (x + y * cMean p q b)) q =
          x * cEnd (fun q => cEta (k * cHaz p q b)) q + y * cEnd (fun q => cEta (k * cHaz p q b) * (0 + 1 * cMean p q b)) q := fun p q => by
        induction q with
        | top => simp [cEnd]
        | coe q => simp only [cEnd]; ring
      rw [this, this]; ring
    rw [e]; ring

/-! ## The hazard of a range -/

lemma pow_analytic {x : ℝ} (hx : 0 ≤ x) {b : ℂ} (hb : b ≠ 0) : AnalyticAt ℂ (fun b : ℂ => (x : ℂ) ^ b) b := by
  rcases hx.eq_or_lt with rfl | hx
  · refine (analyticAt_const (v := (0 : ℂ))).congr ?_
    filter_upwards [isOpen_ne.mem_nhds hb] with c hc
    rw [ofReal_zero, zero_cpow hc]
  · have x0 : (x : ℂ) ≠ 0 := ofReal_ne_zero.mpr hx.ne'
    have : (fun b : ℂ => (x : ℂ) ^ b) = fun b => exp (log x * b) := by ext c; rw [cpow_def_of_ne_zero x0]
    rw [this]; exact (analyticAt_const.mul analyticAt_id).cexp

lemma cHaz_analytic {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) {b : ℂ} (hb : b ≠ 0) : AnalyticAt ℂ (cHaz p q) b :=
  ((pow_analytic hq hb).sub (pow_analytic hp hb)).div analyticAt_id hb

lemma cHazMean_analytic {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) {b : ℂ} (hb : b ≠ 0) : AnalyticAt ℂ (cHazMean p q) b :=
  ((((pow_analytic hq hb).mul analyticAt_const).sub ((pow_analytic hp hb).mul analyticAt_const)).div analyticAt_id hb).sub ((cHaz_analytic hp hq hb).div analyticAt_id hb)

lemma cHaz_ne {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) {b : ℂ} (hb : 0 < b.re) : cHaz p q b ≠ 0 := by
  have b0 : b ≠ 0 := by rintro rfl; simp at hb
  refine div_ne_zero (sub_ne_zero.mpr fun e => ?_) b0
  have := congrArg norm e
  rw [norm_cpow_eq_rpow_re_of_nonneg (hp.trans hpq.le) hb.ne', norm_cpow_eq_rpow_re_of_nonneg hp hb.ne'] at this
  exact (Real.rpow_lt_rpow hp hpq hb).ne' this

/-! ## Analytic in both, and the slopes in `log k` -/

/-- The rows can be worked out at `b` and `k`: `b` has a real part above 0, and the hazard of no range that a unit failed in is a multiple of `2 π i`. -/
def Safe (rows : List Row) (b k : ℂ) : Prop := 0 < b.re ∧ ∀ row ∈ rows, ∀ p q, FailedIn row p q → exp (k * cHaz p q b) ≠ 1

lemma cEta_analytic {z : ℂ} (hz : exp z ≠ 1) : AnalyticAt ℂ cEta z := by
  have a : AnalyticAt ℂ (fun z : ℂ => exp z - 1) z := analyticAt_cexp.sub analyticAt_const
  have i : AnalyticAt ℂ (fun z : ℂ => z) z := analyticAt_id
  have n : exp z - 1 ≠ 0 := sub_ne_zero.mpr hz
  have e : cEta = fun z : ℂ => z / (exp z - 1) := rfl
  rw [e]
  exact AnalyticAt.fun_div i a n

lemma cEta1_analytic {z : ℂ} (hz : exp z ≠ 1) : AnalyticAt ℂ cEta1 z :=
  (cEta_analytic hz).mul ((analyticAt_const.sub analyticAt_id).sub (cEta_analytic hz))

lemma cEta2_analytic {z : ℂ} (hz : exp z ≠ 1) : AnalyticAt ℂ cEta2 z :=
  ((cEta1_analytic hz).mul ((analyticAt_const.sub analyticAt_id).sub (cEta_analytic hz))).add ((cEta_analytic hz).mul (analyticAt_id.neg.sub (cEta1_analytic hz)))

lemma cEnd_analytic {F : ℂ × ℂ → ℝ → ℂ} {q : WithTop ℝ} {x : ℂ × ℂ} (h : ∀ r : ℝ, q = r → AnalyticAt ℂ (fun y => F y r) x) : AnalyticAt ℂ (fun y => cEnd (F y) q) x := by
  induction q with
  | top => exact analyticAt_const
  | coe q => exact h q rfl

lemma cSum_analytic {rows : List Row} {F : ℂ × ℂ → Row → ℂ} {x : ℂ × ℂ} (h : ∀ row ∈ rows, AnalyticAt ℂ (fun y => F y row) x) : AnalyticAt ℂ (fun y => cSum rows (F y)) x := by
  unfold cSum
  induction rows with
  | nil => simp only [List.map_nil, List.sum_nil]; exact analyticAt_const
  | cons row rows ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h row List.mem_cons_self).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

section both

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k : ℂ} (S : Safe rows b k)
include h S

omit h in
lemma Safe.ne : b ≠ 0 := by have := S.1; rintro rfl; simp at this

lemma row_analytic (e : ℂ) {F : ℂ → ℂ} (hF : ∀ z, exp z ≠ 1 → AnalyticAt ℂ F z) {row : Row} (hr : row ∈ rows) : AnalyticAt ℂ (fun x : ℂ × ℂ => cRow e F x.1 x.2 row) (b, k) := by
  have b0 : b ≠ 0 := Safe.ne S
  obtain ⟨-, hl, hls, -⟩ := Row.parts (h row hr)
  have H : ∀ p q : ℝ, 0 ≤ p → 0 ≤ q → AnalyticAt ℂ (fun x : ℂ × ℂ => x.2 * cHaz p q x.1) (b, k) := fun p q hp hq =>
    analyticAt_snd.mul ((cHaz_analytic hp hq b0).comp_of_eq analyticAt_fst rfl)
  have f : ∀ p q : ℝ, FailedIn row p q → AnalyticAt ℂ (fun x : ℂ × ℂ => F (x.2 * cHaz p q x.1)) (b, k) := fun p q hpq =>
    (hF _ (S.2 row hr p q hpq)).comp_of_eq (H p q (hpq.order (h row hr)).1 ((hpq.order (h row hr)).1.trans (hpq.order (h row hr)).2.le)) rfl
  exact analyticAt_const.mul (((analyticAt_const.sub (H _ _ hl (hl.trans hls))).add (cEnd_analytic fun q e => f _ q (Or.inl ⟨rfl, e⟩))).sub (cEnd_analytic fun q e => f _ q (Or.inr ⟨rfl, e⟩)))

lemma rowAlong_analytic (e : ℂ) {F : ℂ → ℂ} (hF : ∀ z, exp z ≠ 1 → AnalyticAt ℂ F z) (x y : ℂ) {row : Row} (hr : row ∈ rows) : AnalyticAt ℂ (fun w : ℂ × ℂ => cRowAlong e F x y w.1 w.2 row) (b, k) := by
  have b0 : b ≠ 0 := Safe.ne S
  obtain ⟨-, hl, hls, -⟩ := Row.parts (h row hr)
  have H : ∀ p q : ℝ, 0 ≤ p → 0 ≤ q → AnalyticAt ℂ (fun x : ℂ × ℂ => cHaz p q x.1) (b, k) := fun p q hp hq => (cHaz_analytic hp hq b0).comp_of_eq analyticAt_fst rfl
  have M : ∀ p q : ℝ, 0 ≤ p → 0 ≤ q → AnalyticAt ℂ (fun x : ℂ × ℂ => cHazMean p q x.1) (b, k) := fun p q hp hq => (cHazMean_analytic hp hq b0).comp_of_eq analyticAt_fst rfl
  have f : ∀ p q : ℝ, FailedIn row p q → AnalyticAt ℂ (fun w : ℂ × ℂ => F (w.2 * cHaz p q w.1) * (x + y * cMean p q w.1)) (b, k) := fun p q hpq => by
    have o := hpq.order (h row hr)
    have hq := o.1.trans o.2.le
    exact ((hF _ (S.2 row hr p q hpq)).comp_of_eq (analyticAt_snd.mul (H p q o.1 hq)) rfl).mul (analyticAt_const.add (analyticAt_const.mul ((M p q o.1 hq).div (H p q o.1 hq) (cHaz_ne o.1 o.2 S.1))))
  exact analyticAt_const.mul (((analyticAt_const.sub (analyticAt_snd.mul ((analyticAt_const.mul (H _ _ hl (hl.trans hls))).add (analyticAt_const.mul (M _ _ hl (hl.trans hls)))))).add
    (cEnd_analytic fun q e => f _ q (Or.inl ⟨rfl, e⟩))).sub (cEnd_analytic fun q e => f _ q (Or.inr ⟨rfl, e⟩)))

lemma cRate_analytic : AnalyticAt ℂ (fun x : ℂ × ℂ => cRate rows x.1 x.2) (b, k) := cSum_analytic fun _ hr => row_analytic h S 1 (fun _ => cEta_analytic) hr
lemma cTwice_analytic : AnalyticAt ℂ (fun x : ℂ × ℂ => cTwice rows x.1 x.2) (b, k) := cSum_analytic fun _ hr => row_analytic h S 0 (fun _ => cEta1_analytic) hr
lemma cThrice_analytic : AnalyticAt ℂ (fun x : ℂ × ℂ => cThrice rows x.1 x.2) (b, k) := cSum_analytic fun _ hr => row_analytic h S 0 (fun _ => cEta2_analytic) hr
lemma cAlong_analytic (x y : ℂ) : AnalyticAt ℂ (fun w : ℂ × ℂ => cAlong rows x y w.1 w.2) (b, k) := cSum_analytic fun _ hr => rowAlong_analytic h S 1 (fun _ => cEta_analytic) x y hr

end both

lemma cEta_moves {a c : ℂ} (hz : exp (exp c * a) ≠ 1) : HasDerivAt (fun c => cEta (exp c * a)) (cEta1 (exp c * a)) c := by
  have dz : HasDerivAt (fun c => exp c * a) (exp c * a) c := (hasDerivAt_exp c).mul_const a
  have n := sub_ne_zero.mpr hz
  have d := dz.div (dz.cexp.sub_const 1) n
  refine d.congr_deriv ?_
  unfold cEta1 cEta
  field_simp
  ring

lemma cEta1_moves {a c : ℂ} (hz : exp (exp c * a) ≠ 1) : HasDerivAt (fun c => cEta1 (exp c * a)) (cEta2 (exp c * a)) c := by
  have dz : HasDerivAt (fun c => exp c * a) (exp c * a) c := (hasDerivAt_exp c).mul_const a
  have d := (cEta_moves hz).mul ((dz.const_sub 1).sub (cEta_moves hz))
  exact d

lemma cEnd_moves {F F1 : ℂ → ℝ → ℂ} {q : WithTop ℝ} {c : ℂ} (h : ∀ r : ℝ, q = r → HasDerivAt (fun y => F y r) (F1 c r) c) : HasDerivAt (fun y => cEnd (F y) q) (cEnd (F1 c) q) c := by
  induction q with
  | top => exact hasDerivAt_const _ _
  | coe q => exact h q rfl

lemma cSum_moves {rows : List Row} {F F1 : ℂ → Row → ℂ} {c : ℂ} (h : ∀ row ∈ rows, HasDerivAt (fun y => F y row) (F1 c row) c) : HasDerivAt (fun y => cSum rows (F y)) (cSum rows (F1 c)) c := by
  unfold cSum
  induction rows with
  | nil => simp only [List.map_nil, List.sum_nil]; exact hasDerivAt_const _ _
  | cons row rows ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h row List.mem_cons_self).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

section moves

variable {rows : List Row} {b c : ℂ} (S : Safe rows b (exp c))
include S

lemma row_moves (e : ℂ) {F F1 : ℂ → ℂ} (hF : ∀ a, exp (exp c * a) ≠ 1 → HasDerivAt (fun c => F (exp c * a)) (F1 (exp c * a)) c) {row : Row} (hr : row ∈ rows) :
    HasDerivAt (fun c => cRow e F b (exp c) row) (cRow 0 F1 b (exp c) row) c := by
  have d := ((((hasDerivAt_exp c).mul_const (cHaz row.l row.aliveAt b)).const_sub (e * row.exact)).add
    (cEnd_moves (F := fun c q => F (exp c * cHaz row.aliveAt q b)) (F1 := fun c q => F1 (exp c * cHaz row.aliveAt q b)) fun q e => hF _ (S.2 row hr _ q (Or.inl ⟨rfl, e⟩)))).sub
    (cEnd_moves (F := fun c q => F (exp c * cHaz row.l q b)) (F1 := fun c q => F1 (exp c * cHaz row.l q b)) fun q e => hF _ (S.2 row hr _ q (Or.inr ⟨rfl, e⟩)))
  refine (d.const_mul (row.n : ℂ)).congr_deriv ?_
  unfold cRow; ring

/-- The slope of `ℓ_c` in `c`. -/
lemma cRate_moves : HasDerivAt (fun c => cRate rows b (exp c)) (cTwice rows b (exp c)) c :=
  cSum_moves (F := fun c row => cRow 1 cEta b (exp c) row) (F1 := fun c row => cRow 0 cEta1 b (exp c) row) fun _ hr => row_moves S 1 (fun _ => cEta_moves) hr

/-- The slope of `ℓ_cc` in `c`. -/
lemma cTwice_moves : HasDerivAt (fun c => cTwice rows b (exp c)) (cThrice rows b (exp c)) c :=
  cSum_moves (F := fun c row => cRow 0 cEta1 b (exp c) row) (F1 := fun c row => cRow 0 cEta2 b (exp c) row) fun _ hr => row_moves S 0 (fun _ => cEta1_moves) hr

/-- The slope of the slope along a path, in `c`. -/
lemma cAlong_moves (x y : ℂ) : HasDerivAt (fun c => cAlong rows x y b (exp c)) (cAlongMoves rows x y b (exp c)) c := by
  refine cSum_moves (F := fun c row => cRowAlong 1 cEta x y b (exp c) row) (F1 := fun c row => cRowAlong 0 cEta1 x y b (exp c) row) fun row hr => ?_
  have d := ((((hasDerivAt_exp c).mul_const (x * cHaz row.l row.aliveAt b + y * cHazMean row.l row.aliveAt b)).const_sub (1 * row.exact * (x + y * Real.log row.aliveAt))).add
    (cEnd_moves (F := fun c q => cEta (exp c * cHaz row.aliveAt q b) * (x + y * cMean row.aliveAt q b)) (F1 := fun c q => cEta1 (exp c * cHaz row.aliveAt q b) * (x + y * cMean row.aliveAt q b))
      fun q e => (cEta_moves (S.2 row hr _ q (Or.inl ⟨rfl, e⟩))).mul_const _)).sub
    (cEnd_moves (F := fun c q => cEta (exp c * cHaz row.l q b) * (x + y * cMean row.l q b)) (F1 := fun c q => cEta1 (exp c * cHaz row.l q b) * (x + y * cMean row.l q b))
      fun q e => (cEta_moves (S.2 row hr _ q (Or.inr ⟨rfl, e⟩))).mul_const _)
  refine (d.const_mul (row.n : ℂ)).congr_deriv ?_
  unfold cRowAlong; ring

end moves

/-! ## Their mirror images -/

lemma pow_conj {x : ℝ} (hx : 0 ≤ x) (b : ℂ) : (x : ℂ) ^ conj b = conj ((x : ℂ) ^ b) := by
  have := cpow_conj (x : ℂ) b (by rw [arg_ofReal_of_nonneg hx]; exact Real.pi_pos.ne)
  rw [conj_ofReal] at this; exact this

lemma cHaz_conj {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (b : ℂ) : cHaz p q (conj b) = conj (cHaz p q b) := by
  unfold cHaz; rw [pow_conj hp, pow_conj hq]; simp

lemma cHazMean_conj {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (b : ℂ) : cHazMean p q (conj b) = conj (cHazMean p q b) := by
  unfold cHazMean; rw [cHaz_conj hp hq, pow_conj hp, pow_conj hq]; simp

lemma cEta_conj (z : ℂ) : cEta (conj z) = conj (cEta z) := by unfold cEta; rw [exp_conj]; simp

lemma cEta1_conj (z : ℂ) : cEta1 (conj z) = conj (cEta1 z) := by unfold cEta1; rw [cEta_conj]; simp

lemma cEnd_conj {F G : ℝ → ℂ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → F x = conj (G x)) : cEnd F q = conj (cEnd G q) := by
  induction q with
  | top => simp [cEnd]
  | coe q => exact h q rfl

lemma cSum_conj {rows : List Row} {F G : Row → ℂ} (h : ∀ row ∈ rows, F row = conj (G row)) : cSum rows F = conj (cSum rows G) := by
  rw [cSum_congr h]; unfold cSum
  induction rows with
  | nil => simp
  | cons row rows ih => simp [ih fun r hr => h r (List.mem_cons_of_mem _ hr)]

section mirror

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
include h

lemma row_conj (e : ℝ) {F : ℂ → ℂ} (hF : ∀ z, F (conj z) = conj (F z)) (b k : ℂ) {row : Row} (hr : row ∈ rows) : cRow e F (conj b) (conj k) row = conj (cRow e F b k row) := by
  obtain ⟨-, hl, hls, -⟩ := Row.parts (h row hr)
  have f : ∀ p q : ℝ, FailedIn row p q → F (conj k * cHaz p q (conj b)) = conj (F (k * cHaz p q b)) := fun p q hpq => by
    have o := hpq.order (h row hr)
    rw [cHaz_conj o.1 (o.1.trans o.2.le), ← map_mul, hF]
  unfold cRow
  rw [cHaz_conj hl (hl.trans hls), cEnd_conj fun q e => f _ q (Or.inl ⟨rfl, e⟩), cEnd_conj fun q e => f _ q (Or.inr ⟨rfl, e⟩)]
  simp

lemma cRate_conj (b k : ℂ) : cRate rows (conj b) (conj k) = conj (cRate rows b k) :=
  cSum_conj fun _ hr => by have := row_conj h 1 cEta_conj b k hr; rwa [ofReal_one] at this

lemma cTwice_conj (b k : ℂ) : cTwice rows (conj b) (conj k) = conj (cTwice rows b k) :=
  cSum_conj fun _ hr => by have := row_conj h 0 cEta1_conj b k hr; rwa [ofReal_zero] at this

lemma cAlong_conj (x y b k : ℂ) : cAlong rows (conj x) (conj y) (conj b) (conj k) = conj (cAlong rows x y b k) := by
  refine cSum_conj fun row hr => ?_
  obtain ⟨-, hl, hls, -⟩ := Row.parts (h row hr)
  have f : ∀ p q : ℝ, FailedIn row p q → cEta (conj k * cHaz p q (conj b)) * (conj x + conj y * cMean p q (conj b)) = conj (cEta (k * cHaz p q b) * (x + y * cMean p q b)) := fun p q hpq => by
    have o := hpq.order (h row hr)
    have hq := o.1.trans o.2.le
    unfold cMean
    rw [cHaz_conj o.1 hq, cHazMean_conj o.1 hq, ← map_mul, cEta_conj]; simp
  unfold cRowAlong
  rw [cHaz_conj hl (hl.trans hls), cHazMean_conj hl (hl.trans hls), cEnd_conj fun q e => f _ q (Or.inl ⟨rfl, e⟩), cEnd_conj fun q e => f _ q (Or.inr ⟨rfl, e⟩)]
  simp

end mirror

end Surpyval.RingTurns
