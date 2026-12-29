import SurpyvalProofs.LargerFamiliesExpoLarge

/-!
**Theorem 10** of larger_families.rst: no ExpoWeibull with `μ ≥ e^L`, `L ≥ 15`, has a log-likelihood above the larger of two numbers, of which one is
the highest value of a function of the spread and the place that does not depend on `μ`, and is concave.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesExpoLimits Surpyval.LargerFamiliesExpoLarge Surpyval.LargerFamiliesPrekopa

namespace Surpyval.LargerFamiliesExpoBeyond

variable {L m : ℝ}

/-- `ḡ`, cut off below `-L log L`. -/
noncomputable def gCut (L w : ℝ) : ℝ := if w < -(L * log L) then 0 else exp (lgBar L w)

/-- What a row adds with the three functions in place of the member's, at the spread `r` and the place `a`; the failures' `log ρ` with it. -/
noncomputable def barRow (L r a : ℝ) : Known → ℝ
  | .failedAt y => log r + lgBar L (r * y - a)
  | .running y => log (SBar L (r * y - a))
  | .failedBy y => lFBar L (r * y - a)
  | .failedBetween y z => log (∫ w in Icc (r * y - a) (r * z - a), gCut L w)

/-- The log-likelihood with the three functions. -/
noncomputable def barLik (L : ℝ) (rows : List Row) (r a : ℝ) : ℝ := (rows.map fun row => row.n * barRow L r a row.known).sum

/-- The spreads and places at which every failure and every unit found failed is not below `-L log L`, and every interval has some of `ḡ`. -/
def Near (L : ℝ) (rows : List Row) (r a : ℝ) : Prop := 0 < r ∧ ∀ row ∈ rows, match row.known with
  | .failedAt y => -(L * log L) ≤ r * y - a
  | .failedBy y => -(L * log L) ≤ r * y - a
  | .failedBetween y z => 0 < ∫ w in Icc (r * y - a) (r * z - a), gCut L w
  | .running _ => True

/-! ## The integrals of `ḡ` -/

lemma sig_continuous (hL : 0 < L) : Continuous (sig L) := by
  refine Continuous.if_le continuous_id ?_ continuous_const continuous_id fun w hw => ?_
  · unfold ess; fun_prop
  · have : w = 0 := hw.symm
    subst this; simp [ess]

lemma lgBar_continuous (hL : 0 < L) : Continuous (lgBar L) := by
  have := sig_continuous hL
  unfold lgBar
  refine ((continuous_const.mul this.neg.rexp).sub this).add (continuous_const.mul (Continuous.log (by fun_prop) fun w => ?_))
  have := exp_pos w; positivity

lemma gCut_nonneg (L w : ℝ) : 0 ≤ gCut L w := by unfold gCut; split_ifs <;> positivity

lemma gCut_measurable (hL : 0 < L) : Measurable (gCut L) :=
  Measurable.ite measurableSet_Iio measurable_const (lgBar_continuous hL).rexp.measurable

lemma gCut_integrableOn (hL : 0 < L) (y z : ℝ) : IntegrableOn (gCut L) (Icc y z) := by
  refine Integrable.mono' ((lgBar_continuous hL).rexp.integrableOn_Icc) (gCut_measurable hL).aestronglyMeasurable (.of_forall fun w => ?_)
  rw [Real.norm_of_nonneg (gCut_nonneg L w)]
  unfold gCut; split_ifs
  · positivity
  · exact le_rfl

/-- The chance of an interval is at most the integral of the cut-off `ḡ` and `e^{-2 K}`. -/
lemma between_le (hL : 15 ≤ L) (hm : exp L ≤ m) (y z : ℝ) :
    ∫ w in Icc y z, largeD m w ≤ (∫ w in Icc y z, gCut L w) + exp (-(2 * cost L)) := by
  obtain ⟨h1, -⟩ := m_facts hL hm
  have hmem := largeD_mem h1
  have hi := ew_laws.integrable _ hmem
  have hpos := ew_laws.pos _ hmem
  set c := -(L * log L) with hc
  have split : ∫ w in Icc y z, largeD m w = (∫ w in Icc y z ∩ Iio c, largeD m w) + ∫ w in Icc y z \ Iio c, largeD m w :=
    (integral_inter_add_sdiff measurableSet_Iio hi.integrableOn).symm
  have a : ∫ w in Icc y z ∩ Iio c, largeD m w ≤ exp (-(2 * cost L)) := by
    have h2 : ∫ w in Icc y z ∩ Iio c, largeD m w ≤ ∫ w in Iic c, largeD m w := chance_le hpos hi fun w hw => mem_Iic.2 (le_of_lt (mem_Iio.1 hw.2))
    rw [largeF_eq h1] at h2
    refine h2.trans ?_
    have hF : 0 < largeF m c := rpow_pos_of_pos (base_pos h1 c) _
    rw [← exp_log hF]; exact exp_le_exp.2 (far_cost hL hm le_rfl).2
  have b : ∫ w in Icc y z \ Iio c, largeD m w ≤ ∫ w in Icc y z, gCut L w := by
    calc ∫ w in Icc y z \ Iio c, largeD m w ≤ ∫ w in Icc y z \ Iio c, gCut L w := by
          refine setIntegral_mono_on hi.integrableOn ((gCut_integrableOn (by linarith) y z).mono_set sdiff_subset)
            (measurableSet_Icc.diff measurableSet_Iio) fun w hw => ?_
          have : ¬w < c := hw.2
          rw [gCut, ite_eq_right this, ← exp_log (hpos w)]
          exact exp_le_exp.2 (dens_le_bar hL hm w)
      _ ≤ _ := setIntegral_mono_set (gCut_integrableOn (by linarith) y z) (.of_forall fun w => gCut_nonneg L w)
          (.of_forall fun w hw => hw.1)
  linarith

/-! ## One row of a member -/

/-- What a row adds under the member `(μ, r, a)` on the scale of `w`. -/
noncomputable def memRow (m r a : ℝ) (k : Known) : ℝ := log (k.lik (placed (largeD m) r a))

/-- The part of a failure that is `log ρ`. -/
noncomputable def spreadOf (r : ℝ) : Known → ℝ | .failedAt _ => log r | _ => 0

lemma mem_facts (hL : 15 ≤ L) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a : ℝ) :
    (∀ y, 0 < placed (largeD m) r a y) ∧ Integrable (placed (largeD m) r a) ∧ (∫ y, placed (largeD m) r a y = 1) := by
  obtain ⟨h1, -⟩ := m_facts hL hm
  have hmem := ew_laws.placed _ (largeD_mem h1) r a hr
  exact ⟨ew_laws.pos _ hmem, ew_laws.integrable _ hmem, ew_laws.one _ hmem⟩

lemma upto_mem (hL : 15 ≤ L) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a y : ℝ) :
    ∫ z in Iic y, placed (largeD m) r a z = largeF m (r * y - a) := by
  rw [upto_placed _ hr, largeF_eq (m_facts hL hm).1]

lemma after_mem (hL : 15 ≤ L) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a y : ℝ) :
    ∫ z in Ici y, placed (largeD m) r a z = 1 - largeF m (r * y - a) := by
  obtain ⟨-, hi, h1⟩ := mem_facts hL hm hr a
  rw [chance_after hi h1, upto_mem hL hm hr]

lemma between_mem {r : ℝ} (hr : 0 < r) (a y z : ℝ) :
    ∫ x in Icc y z, placed (largeD m) r a x = ∫ w in Icc (r * y - a) (r * z - a), largeD m w := by
  rw [integral_placed _ hr _ measurableSet_Icc, integral_indicator (measurable_allowed measurableSet_Icc _ _)]
  congr 2; ext u
  show (y ≤ (u + a) / r ∧ (u + a) / r ≤ z) ↔ (r * y - a ≤ u ∧ u ≤ r * z - a)
  rw [le_div_iff₀ hr, div_le_iff₀ hr]
  constructor <;> rintro ⟨p, q⟩ <;> constructor <;> linarith

/-- Every row adds at most 0 beside `log ρ`. -/
lemma row_nonpos (hL : 15 ≤ L) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a : ℝ) {row : Row} (h : row.Legal) :
    memRow m r a row.known ≤ spreadOf r row.known := by
  obtain ⟨h1, -⟩ := m_facts hL hm
  obtain ⟨hpos, hi, hone⟩ := mem_facts hL hm hr a
  have chance : ∀ S : Set ℝ, ∫ y in S, placed (largeD m) r a y ≤ 1 := fun S => by
    rw [← hone]; exact setIntegral_le_integral hi (.of_forall fun z => (hpos z).le)
  have hp := lik_pos hpos hi h
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    show log (r * largeD m (r * y - a)) ≤ log r
    rw [log_mul hr.ne' (ew_laws.pos _ (largeD_mem h1) _).ne']
    linarith [log_largeD_nonpos hL hm (r * y - a)]
  | .running y => exact log_nonpos hp.le (chance _)
  | .failedBy y => exact log_nonpos hp.le (chance _)
  | .failedBetween y z => exact log_nonpos hp.le (chance _)

/-- A row whose range begins at `l` or later, past the place, costs at least `14 / 15` of its distance. -/
lemma row_right (hL : 15 ≤ L) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a : ℝ) {row : Row} (h : row.Legal) {l : ℝ} (hl : row.known.range ⊆ Ici l)
    (hw : 0 ≤ r * l - a) : memRow m r a row.known ≤ spreadOf r row.known - 14 / 15 * (r * l - a) := by
  obtain ⟨h1, -⟩ := m_facts hL hm
  obtain ⟨hpos, hi, hone⟩ := mem_facts hL hm hr a
  have hp := lik_pos hpos hi h
  have chance : ∀ S ⊆ Ici l, 0 < ∫ y in S, placed (largeD m) r a y → log (∫ y in S, placed (largeD m) r a y) ≤ -(14 / 15 * (r * l - a)) := by
    intro S hS h0
    have a1 : ∫ y in S, placed (largeD m) r a y ≤ exp (-(r * l - a)) := by
      refine (chance_le hpos hi hS).trans ?_
      rw [after_mem hL hm hr]; exact (right_cost hL hm hw).2
    have := log_le_log h0 a1
    rw [log_exp] at this; linarith
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    have hy : l ≤ y := hl rfl
    have hyw : r * l ≤ r * y := mul_le_mul_of_nonneg_left hy hr.le
    show log (r * largeD m (r * y - a)) ≤ log r - 14 / 15 * (r * l - a)
    rw [log_mul hr.ne' (ew_laws.pos _ (largeD_mem h1) _).ne']
    linarith [(right_cost hL hm (show 0 ≤ r * y - a by linarith)).1]
  | .running y => have := chance _ hl hp; simp only [memRow, spreadOf, Known.lik] at this ⊢; linarith
  | .failedBy y => have := chance _ hl hp; simp only [memRow, spreadOf, Known.lik] at this ⊢; linarith
  | .failedBetween y z => have := chance _ hl hp; simp only [memRow, spreadOf, Known.lik] at this ⊢; linarith

/-- One whose range ends at `q` or earlier, before the place, adds at most `2` less its distance. -/
lemma row_left (hL : 15 ≤ L) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a : ℝ) {row : Row} (h : row.Legal) {q : ℝ} (hq : row.known.range ⊆ Iic q)
    (hw : r * q - a ≤ 0) : memRow m r a row.known ≤ spreadOf r row.known + (r * q - a) + 2 := by
  obtain ⟨h1, -⟩ := m_facts hL hm
  obtain ⟨hpos, hi, hone⟩ := mem_facts hL hm hr a
  have hp := lik_pos hpos hi h
  have chance : ∀ S ⊆ Iic q, 0 < ∫ y in S, placed (largeD m) r a y → log (∫ y in S, placed (largeD m) r a y) ≤ r * q - a - 1 := by
    intro S hS h0
    refine (log_le_log h0 (chance_le hpos hi hS)).trans ?_
    rw [upto_mem hL hm hr]; exact (left_cost hL hm hw).2
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    have hy : y ≤ q := hq rfl
    have hyw : r * y ≤ r * q := mul_le_mul_of_nonneg_left hy hr.le
    show log (r * largeD m (r * y - a)) ≤ log r + (r * q - a) + 2
    rw [log_mul hr.ne' (ew_laws.pos _ (largeD_mem h1) _).ne']
    linarith [(left_cost hL hm (show r * y - a ≤ 0 by linarith)).1]
  | .running y => have := chance _ hq hp; simp only [memRow, spreadOf, Known.lik] at this ⊢; linarith
  | .failedBy y => have := chance _ hq hp; simp only [memRow, spreadOf, Known.lik] at this ⊢; linarith
  | .failedBetween y z => have := chance _ hq hp; simp only [memRow, spreadOf, Known.lik] at this ⊢; linarith

/-- A costly row, as on the page: a failure or a unit found failed below `-L log L`, or an interval with less than `e^{-K}` of the cut-off `ḡ`. -/
def Costly (L r a : ℝ) : Known → Prop
  | .failedAt y => r * y - a < -(L * log L)
  | .failedBy y => r * y - a < -(L * log L)
  | .failedBetween y z => ∫ w in Icc (r * y - a) (r * z - a), gCut L w < exp (-cost L)
  | .running _ => False

lemma row_costly (hL : 15 ≤ L) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a : ℝ) {row : Row} (h : row.Legal) (hc : Costly L r a row.known) :
    memRow m r a row.known ≤ spreadOf r row.known - (cost L - 1) := by
  obtain ⟨h1, -⟩ := m_facts hL hm
  obtain ⟨hpos, hi, hone⟩ := mem_facts hL hm hr a
  have hp := lik_pos hpos hi h
  obtain ⟨c1, c2⟩ := cost_ge hL
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    show log (r * largeD m (r * y - a)) ≤ log r - (cost L - 1)
    rw [log_mul hr.ne' (ew_laws.pos _ (largeD_mem h1) _).ne']
    linarith [(far_cost hL hm (le_of_lt hc)).1]
  | .running y => exact hc.elim
  | .failedBy y =>
    show log (∫ z in Iic y, placed (largeD m) r a z) ≤ 0 - (cost L - 1)
    rw [upto_mem hL hm hr]; linarith [(far_cost hL hm (le_of_lt hc)).2]
  | .failedBetween y z =>
    show log (∫ x in Icc y z, placed (largeD m) r a x) ≤ 0 - (cost L - 1)
    have hp : 0 < ∫ x in Icc y z, placed (largeD m) r a x := hp
    have a1 : ∫ x in Icc y z, placed (largeD m) r a x ≤ exp (-(cost L - 1)) := by
      rw [between_mem hr]
      have b1 := between_le hL hm (r * y - a) (r * z - a)
      have b2 : ∫ w in Icc (r * y - a) (r * z - a), gCut L w < exp (-cost L) := hc
      have b3 : exp (-(2 * cost L)) ≤ exp (-cost L) := exp_le_exp.2 (by linarith)
      have b4 : 2 * exp (-cost L) ≤ exp (-(cost L - 1)) := by
        rw [show -(cost L - 1) = 1 + -cost L by ring, exp_add]
        exact mul_le_mul_of_nonneg_right (by linarith [add_one_le_exp (1 : ℝ)]) (exp_pos _).le
      linarith
    have := log_le_log hp a1
    rw [log_exp] at this; linarith

/-- And one that is not is below what it adds with the three functions, but for `e^{-K}`. -/
lemma row_cheap (hL : 15 ≤ L) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a : ℝ) {row : Row} (h : row.Legal) (hc : ¬Costly L r a row.known) :
    memRow m r a row.known ≤ barRow L r a row.known + exp (-cost L) := by
  obtain ⟨h1, -⟩ := m_facts hL hm
  obtain ⟨hpos, hi, hone⟩ := mem_facts hL hm hr a
  have hp := lik_pos hpos hi h
  have he := exp_pos (-cost L)
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    show log (r * largeD m (r * y - a)) ≤ log r + lgBar L (r * y - a) + exp (-cost L)
    rw [log_mul hr.ne' (ew_laws.pos _ (largeD_mem h1) _).ne']
    linarith [dens_le_bar hL hm (r * y - a)]
  | .running y =>
    show log (∫ z in Ici y, placed (largeD m) r a z) ≤ log (SBar L (r * y - a)) + exp (-cost L)
    have := log_le_log hp ((after_mem hL hm hr a y).le.trans (above_le_bar hL hm _))
    exact this.trans (by linarith)
  | .failedBy y =>
    show log (∫ z in Iic y, placed (largeD m) r a z) ≤ lFBar L (r * y - a) + exp (-cost L)
    rw [upto_mem hL hm hr]; linarith [below_le_bar hL hm (r * y - a)]
  | .failedBetween y z =>
    show log (∫ x in Icc y z, placed (largeD m) r a x) ≤ log (∫ w in Icc (r * y - a) (r * z - a), gCut L w) + exp (-cost L)
    set I := ∫ w in Icc (r * y - a) (r * z - a), gCut L w
    have hI : exp (-cost L) ≤ I := not_lt.1 hc
    have hI0 : 0 < I := he.trans_le hI
    have a1 : ∫ x in Icc y z, placed (largeD m) r a x ≤ I * exp (exp (-cost L)) := by
      rw [between_mem hr]
      refine (between_le hL hm _ _).trans ?_
      have e : exp (-(2 * cost L)) = exp (-cost L) * exp (-cost L) := by rw [← exp_add]; congr 1; ring
      have := add_one_le_exp (exp (-cost L))
      rw [e]; nlinarith [mul_le_mul_of_nonneg_right hI he.le, mul_le_mul_of_nonneg_left this hI0.le]
    have := log_le_log hp a1
    rwa [log_mul hI0.ne' (exp_pos _).ne', log_exp] at this

/-! ## All the rows -/

/-- `E`, the weight of the failures at known ages. -/
noncomputable def failures (rows : List Row) : ℝ := (rows.map fun row => match row.known with | .failedAt _ => row.n | _ => 0).sum

lemma spread_sum (rows : List Row) (r : ℝ) : (rows.map fun row => row.n * spreadOf r row.known).sum = failures rows * log r := by
  induction rows with
  | nil => simp [failures]
  | cons row rows ih =>
    simp only [failures, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    obtain ⟨known, n⟩ := row
    cases known <;> simp only [spreadOf] <;> ring

lemma sum_nonpos {f : Row → ℝ} {l : List Row} (hf : ∀ r ∈ l, f r ≤ 0) : (l.map f).sum ≤ 0 := by
  induction l with
  | nil => simp
  | cons q l ih =>
    rw [List.map_cons, List.sum_cons]
    linarith [hf q List.mem_cons_self, ih fun r hr => hf r (List.mem_cons_of_mem _ hr)]

lemma sum_le_one {f : Row → ℝ} {l : List Row} (hf : ∀ r ∈ l, f r ≤ 0) {i : Row} (hi : i ∈ l) : (l.map f).sum ≤ f i := by
  induction l with
  | nil => simp at hi
  | cons q l ih =>
    have h1 := sum_nonpos fun r hr => hf r (List.mem_cons_of_mem q hr)
    have h0 := hf q List.mem_cons_self
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 hi with rfl | hi
    · linarith
    · linarith [ih (fun r hr => hf r (List.mem_cons_of_mem _ hr)) hi]

lemma sum_le_two {f : Row → ℝ} {l : List Row} (hf : ∀ r ∈ l, f r ≤ 0) {i j : Row} (hi : i ∈ l) (hj : j ∈ l) (hij : i ≠ j) :
    (l.map f).sum ≤ f i + f j := by
  induction l with
  | nil => simp at hi
  | cons q l ih =>
    have hl := fun r hr => hf r (List.mem_cons_of_mem q hr)
    have h0 := hf q List.mem_cons_self
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 hi with ei | ei <;> rcases List.mem_cons.1 hj with ej | ej
    · exact absurd (ei.trans ej.symm) hij
    · subst ei; linarith [sum_le_one hl ej]
    · subst ej; linarith [sum_le_one hl ei]
    · linarith [ih hl ei ej]

/-- **Theorem 10** of larger_families.rst. Let `L ≥ 15` and `K = e^{L - 1} / 2`. Let one row's range begin at `l`, and another's end at `q`, with
`d = l - q > 0`; let no row weigh less than `ν`, and `E ≤ ν (K + 3)`. A member `(μ, r, a)` with `μ ≥ e^L` (on the scale of `w`: every
`ExpoWeibull` with that `μ` is one) is at most `N e^{-K}` above the log-likelihood with the three functions, at a spread and a place where
these are concave, or at most `E log ρ₀ - ν (K - 1)`, `ρ₀ = 15 (K + 3) / (14 d)`. -/
theorem expow_beyond (hL : 15 ≤ L) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {i j : Row} (hi : i ∈ rows) (hj : j ∈ rows) {l q : ℝ}
    (hql : q < l) (hli : i.known.range ⊆ Ici l) (hqj : j.known.range ⊆ Iic q) {ν : ℝ} (hν : 0 < ν) (hνn : ∀ row ∈ rows, ν ≤ row.n)
    (hE : failures rows ≤ ν * (cost L + 3)) (hm : exp L ≤ m) {r : ℝ} (hr : 0 < r) (a : ℝ) :
    (Near L rows r a ∧ logLik rows (placed (largeD m) r a) ≤ barLik L rows r a + total rows * exp (-cost L)) ∨
      logLik rows (placed (largeD m) r a) ≤ failures rows * log (15 * (cost L + 3) / (14 * (l - q))) - ν * (cost L - 1) := by
  obtain ⟨c1, c2⟩ := cost_ge hL
  have hE0 : 0 ≤ failures rows := List.sum_nonneg fun x hx => by
    obtain ⟨⟨known, n⟩, hr', rfl⟩ := List.mem_map.1 hx
    have := (h _ hr').1
    cases known <;> simp only <;> first | exact le_rfl | exact this.le
  by_cases hcost : ∃ row ∈ rows, Costly L r a row.known
  · right
    -- what each row adds beside `log ρ`
    set f : Row → ℝ := fun row => row.n * (memRow m r a row.known - spreadOf r row.known) with hf
    have f0 : ∀ row ∈ rows, f row ≤ 0 := fun row hr' =>
      mul_nonpos_of_nonneg_of_nonpos (h row hr').1.le (by linarith [row_nonpos hL hm hr a (h row hr')])
    have sum : logLik rows (placed (largeD m) r a) = failures rows * log r + (rows.map f).sum := by
      rw [← spread_sum rows r, ← List.sum_map_add]
      refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
      simp only [hf, memRow]; ring
    set d := l - q with hd
    have hd0 : 0 < d := by linarith
    set r0 := 15 * (cost L + 3) / (14 * d) with hr0
    have r00 : 0 < r0 := by positivity
    rcases le_total r r0 with hrr | hrr
    · obtain ⟨row, hrow, hc⟩ := hcost
      have a1 := sum_le_one f0 hrow
      have a2 : f row ≤ -(ν * (cost L - 1)) := by
        have b1 := row_costly hL hm hr a (h row hrow) hc
        have b2 := mul_le_mul_of_nonneg_left (show memRow m r a row.known - spreadOf r row.known ≤ -(cost L - 1) by linarith) (h row hrow).1.le
        have b3 := mul_le_mul_of_nonneg_right (hνn row hrow) (show 0 ≤ cost L - 1 by linarith)
        simp only [hf]; linarith
      have a3 := mul_le_mul_of_nonneg_left (log_le_log hr hrr) hE0
      rw [sum]; linarith
    · -- two rows that are far apart
      have hij : i ≠ j := by
        rintro rfl
        have hne : (i.known.range).Nonempty := by
          have := (h i hi).2
          obtain ⟨known, n⟩ := i
          match known with
          | .failedAt y => exact ⟨y, rfl⟩
          | .running y => exact ⟨y, mem_Ici.2 le_rfl⟩
          | .failedBy y => exact ⟨y, mem_Iic.2 le_rfl⟩
          | .failedBetween y z => exact ⟨y, mem_Icc.2 ⟨le_rfl, le_of_lt this⟩⟩
        obtain ⟨x, hx⟩ := hne
        have x1 : l ≤ x := hli hx
        have x2 : x ≤ q := hqj hx
        linarith
      have two := sum_le_two f0 hi hj hij
      have scale : ∀ row ∈ rows, ∀ c, 0 ≤ c → memRow m r a row.known - spreadOf r row.known ≤ -c → f row ≤ -(ν * c) := by
        intro row hrow c hc hle
        have b2 := mul_le_mul_of_nonneg_left hle (h row hrow).1.le
        have b3 := mul_le_mul_of_nonneg_right (hνn row hrow) hc
        simp only [hf]; linarith
      have fi : f i ≤ -(ν * (14 / 15 * max (r * l - a) 0)) := by
        refine scale i hi _ (by positivity) ?_
        rcases le_total 0 (r * l - a) with hw | hw
        · rw [max_eq_left hw]; linarith [row_right hL hm hr a (h i hi) hli hw]
        · rw [max_eq_right hw]; linarith [row_nonpos hL hm hr a (h i hi)]
      have fj : f j ≤ ν * (2 - 14 / 15 * max (-(r * q - a)) 0) := by
        rcases le_total (-(r * q - a)) 2 with hw | hw
        · refine (f0 j hj).trans (mul_nonneg hν.le ?_)
          have : max (-(r * q - a)) 0 ≤ 2 := max_le hw (by norm_num)
          linarith
        · have hw0 : r * q - a ≤ 0 := by linarith
          have := scale j hj (-(r * q - a) - 2) (by linarith) (by linarith [row_left hL hm hr a (h j hj) hqj hw0])
          refine this.trans ?_
          rw [max_eq_left (by linarith)]
          nlinarith
      have apart : r * d ≤ max (r * l - a) 0 + max (-(r * q - a)) 0 := by
        have e : r * d = (r * l - a) + -(r * q - a) := by rw [hd]; ring
        rw [e]; exact add_le_add (le_max_left _ _) (le_max_left _ _)
      have low : (rows.map f).sum ≤ ν * (2 - 14 / 15 * (r * d)) := by
        have := mul_le_mul_of_nonneg_left apart hν.le
        nlinarith
      -- the sum falls from `ρ₀` on
      have hlog : log r ≤ log r0 + (r / r0 - 1) := by
        have := log_le_sub_one_of_pos (div_pos hr r00)
        rw [log_div hr.ne' r00.ne'] at this; linarith
      have e0 : 14 / 15 * (r0 * d) = cost L + 3 := by rw [hr0]; field_simp
      have h1 := mul_le_mul_of_nonneg_left hlog hE0
      have hq1 : 0 ≤ r / r0 - 1 := by rw [sub_nonneg, one_le_div r00]; exact hrr
      have h2 := mul_le_mul_of_nonneg_right hE hq1
      have e1 : 14 / 15 * (r * d) = (cost L + 3) * (r / r0) := by rw [← e0]; field_simp
      rw [sum]
      rw [e1] at low
      nlinarith
  · left
    push Not at hcost
    refine ⟨⟨hr, fun row hrow => ?_⟩, ?_⟩
    · have := hcost row hrow
      obtain ⟨known, n⟩ := row
      match known with
      | .failedAt y => exact not_lt.1 this
      | .running y => exact trivial
      | .failedBy y => exact not_lt.1 this
      | .failedBetween y z => exact (exp_pos _).trans_le (not_lt.1 this)
    · have e : barLik L rows r a + total rows * exp (-cost L) = (rows.map fun row => row.n * (barRow L r a row.known + exp (-cost L))).sum := by
        rw [barLik, total, ← List.sum_map_mul_right, ← List.sum_map_add]
        exact congrArg List.sum (List.map_congr_left fun row _ => by ring)
      rw [e]
      exact List.sum_le_sum fun row hrow => mul_le_mul_of_nonneg_left (row_cheap hL hm hr a (h row hrow) (hcost row hrow)) (h row hrow).1.le

end Surpyval.LargerFamiliesExpoBeyond

#print axioms Surpyval.LargerFamiliesExpoBeyond.expow_beyond
