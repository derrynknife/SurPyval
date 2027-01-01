import SurpyvalProofs.MeasureOffsetSquares
import SurpyvalProofs.MeasureWindowCorners
import SurpyvalProofs.MeasureWindowKappa

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: the chances

The definitions of the section "An offset, and units seen through windows" of `docs/proofs/other_measures.rst` (`how="MSE"`).

A point has an age `x`, a start `a < x` of its window (`⊥` if it has none), an end `b > x` (`⊤` if it has none), a plotted chance `p` and a weight `w > 0`. `E` is the
first age by which a unit is known to have failed, `m` no less than any age and any end, and the place of an age `y` is `(m - y) / (m - E)` (`share`, of
`MeasureOffsetSquares.lean`). A start that is not there has the place `⊤` (`placeFrom`), an end that is not there the place `⊥` (`placeTo`). `N v u s` is the integral of
`1 / (1 - s t)` from `v` to `u`, minus that from `u` to `v` if `u < v`.

* `hazardAt v y l s` is `e(y)`, the cumulative hazard at the place `y` over that at the pivot's place `v`: `exp (-λ N)`, and 0 if `s y ≥ 1`. `hazardFrom` is that of a start.
* `ratioTo v A a y l s` is `ρ` for the place `y` of an age, and `σ` for that of an end: `(e(y) - e(a)) / (1 - e(A))`, and for `λ = 0` its limit `N(y, a) / N(v, A)`.
* `seenChance` is `F (h, λ, s)`, and `seenSquares` the sum `S` over the points. `Passed s a`: the offset has passed the start `a`, `s a ≥ 1` or none.
* `seen_by_kappa`: one formula for all `h` and `λ`, `F = ρ / σ * exp (κ (h ρ) - κ (h σ))`, with the `κ` of Theorem 36a; `ratio_by_kappa`: that of `ρ` where no start is passed.
* `chance_continuous_in` and `seenSquares_continuous` (**Theorem 43, part 2**): `S` is continuous on the box without `Z` (`box`, `Good`).
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N1 N_slope N1_slope share G chance chance_in chance_out chance_continuous proper_inside N_closed N_same power_rises N_turned)
open MeasureWindowSquares (gone gone_pos gone_zero gone_continuous gone_mono)
open MeasureWindowCorners (byShare)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The definitions -/

/-- `e(y)`: the cumulative hazard at the place `y` over that at the place `v` of the pivot. -/
noncomputable def hazardAt (v y l s : ℝ) : ℝ := if s * y < 1 then exp (-(l * N v y s)) else 0

/-- `e` at the start of a window, 0 if it has none. -/
noncomputable def hazardFrom (v l s : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (y : ℝ) => hazardAt v y l s

/-- `N (u, a)` to the start of a window (0 if it has none, which is never used). -/
noncomputable def wayFrom (u s : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (y : ℝ) => N u y s

/-- The offset has passed a start: `s a ≥ 1`, as of one that is not there. -/
def Passed (s : ℝ) : WithTop ℝ → Prop
  | ⊤ => True
  | (y : ℝ) => 1 ≤ s * y

/-- `ρ` (for the place `y` of an age) and `σ` (for that of an end): `(e(y) - e(a)) / (1 - e(A))`, and at `λ = 0` `N(y, a) / N(v, A)`. -/
noncomputable def ratioTo (v : ℝ) (A a : WithTop ℝ) (y l s : ℝ) : ℝ :=
  if l = 0 then wayFrom y s a / wayFrom v s A else (hazardAt v y l s - hazardFrom v l s a) / (1 - hazardFrom v l s A)

/-- `F (h, λ, s)` of a point with the age at the place `u` and the window from `a` to `b`: 0 if its age is reached, and else `(1 - exp (-h ρ)) / (1 - exp (-h σ))`, without an
end `1 - exp (-h ρ)`, and at `h = 0` with an end `ρ / σ`. -/
noncomputable def seenChance (v : ℝ) (A : WithTop ℝ) (u : ℝ) (a : WithTop ℝ) (b : WithBot ℝ) (h l s : ℝ) : ℝ :=
  if 1 ≤ s * u then 0 else match b with
    | ⊥ => gone (h * ratioTo v A a u l s)
    | (c : ℝ) => if h = 0 then ratioTo v A a u l s / ratioTo v A a c l s else gone (h * ratioTo v A a u l s) / gone (h * ratioTo v A a c l s)

variable {ι : Type*} [Fintype ι]

/-- `S (h, λ, s)`, the sum of squares. -/
noncomputable def seenSquares (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) (h l s : ℝ) : ℝ :=
  ∑ i, w i * (seenChance (u k) (a k) (u i) (a i) (b i) h l s - p i) ^ 2

/-- The places of the points and of their windows, with the pivot `k`. -/
structure Placed (u w p : ι → ℝ) (a : ι → WithTop ℝ) (b : ι → WithBot ℝ) (k : ι) : Prop where
  nonneg : ∀ i, 0 ≤ u i
  start : ∀ i, (u i : WithTop ℝ) < a i
  finish : ∀ i, b i < (u i : WithBot ℝ)
  last : ∀ i, ∀ c : ℝ, b i = c → 0 ≤ c
  known : ∀ i, ∀ c : ℝ, b i = c → c ≤ 1
  pivot : u k < 1
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1

/-- The box with its sides: `0 ≤ h`, `0 ≤ λ`, `0 ≤ s ≤ 1`. -/
def box : Set (ℝ × ℝ × ℝ) := {q | 0 ≤ q.1 ∧ 0 ≤ q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1}

/-- `Z`: the points with `λ = 0` at which some start is passed. -/
def Zed (a : ι → WithTop ℝ) : Set (ℝ × ℝ × ℝ) := {q | q.2.1 = 0 ∧ ∃ i, Passed q.2.2 (a i)}

/-- The points of the box that are not in `Z`. -/
def Good (a : ι → WithTop ℝ) (q : ℝ × ℝ × ℝ) : Prop := q ∈ box ∧ q ∉ Zed a

/-- The inside of the box, which are the members. -/
def inside : Set (ℝ × ℝ × ℝ) := {q | 0 < q.1 ∧ 0 < q.2.1 ∧ 0 < q.2.2 ∧ q.2.2 < 1}

/-! ## The way between two places -/

section One

variable {v y z l s h : ℝ} {A a : WithTop ℝ} {u : ℝ} {b : WithBot ℝ}

lemma hazardFrom_top : hazardFrom v l s ⊤ = 0 := rfl
lemma hazardFrom_coe : hazardFrom v l s (y : ℝ) = hazardAt v y l s := rfl
lemma wayFrom_coe : wayFrom z s (y : ℝ) = N z y s := rfl
lemma passed_coe : Passed s (y : ℝ) ↔ 1 ≤ s * y := Iff.rfl
lemma passed_top : Passed s ⊤ := trivial

lemma hazardAt_in (hy : s * y < 1) : hazardAt v y l s = exp (-(l * N v y s)) := ite_eq_left hy
lemma hazardAt_out (hy : 1 ≤ s * y) : hazardAt v y l s = 0 := ite_eq_right (not_lt.mpr hy)
lemma hazardAt_from_zero : 0 ≤ hazardAt v y l s := by rw [hazardAt]; split_ifs; exacts [(exp_pos _).le, le_rfl]

lemma hazardFrom_passed (ha : Passed s a) : hazardFrom v l s a = 0 := by
  cases a with
  | top => rfl
  | coe y => exact hazardAt_out ha

lemma hazardAt_pivot (hv : s * v < 1) : hazardAt v v l s = 1 := by rw [hazardAt_in hv, N_same]; simp

/-- The way to a place and on to another. -/
lemma N_add (hv : s * v < 1) (hy : s * y < 1) (hz : s * z < 1) : N v y s + N y z s = N v z s := by
  have i : ∀ {p q : ℝ}, s * p < 1 → s * q < 1 → IntervalIntegrable (fun t => 1 / (1 - s * t)) MeasureTheory.volume p q := fun hp hq =>
    (ContinuousOn.div (by fun_prop) (by fun_prop) fun t ht => (proper_inside hp hq ht).ne').intervalIntegrable
  exact intervalIntegral.integral_add_adjacent_intervals (i hv hy) (i hy hz)

lemma way_above (h : y < z) (hy : s * y < 1) (hz : s * z < 1) : 0 < N y z s := by
  refine intervalIntegral.intervalIntegral_pos_of_pos_on ?_ (fun t ht => ?_) h
  · exact (ContinuousOn.div (by fun_prop) (by fun_prop) fun t ht => (proper_inside hy hz ht).ne').intervalIntegrable
  · exact one_div_pos.mpr (proper_inside hy hz (by rw [uIcc_of_le h.le]; exact ⟨ht.1.le, ht.2.le⟩))

lemma proper_before (s0 : 0 ≤ s) (h : y ≤ z) (hz : s * z < 1) : s * y < 1 := (mul_le_mul_of_nonneg_left h s0).trans_lt hz

/-- `1 - exp (-λ M)` over `λ`, at `λ = 0` too. -/
noncomputable def begun (l m : ℝ) : ℝ := m * exp (kappa (l * m))

lemma begun_pos (hm : 0 < z) : 0 < begun l z := mul_pos hm (exp_pos _)
lemma begun_zero : begun 0 z = z := by simp [begun, kappa_zero]
lemma mul_begun : l * begun l z = 1 - exp (-(l * z)) := by rw [begun, ← mul_assoc, mul_exp_kappa]

lemma gone_by_kappa (t : ℝ) : gone t = t * exp (kappa t) := (mul_exp_kappa t).symm

/-- The hazard between two places ahead of the offset, over `λ`. -/
lemma hazard_between (hv : s * v < 1) (hy : s * y < 1) (hz : s * z < 1) :
    hazardAt v y l s - hazardAt v z l s = l * (hazardAt v y l s * begun l (N y z s)) := by
  rw [mul_left_comm, mul_begun, hazardAt_in hy, hazardAt_in hz, ← N_add hv hy hz, mul_one_sub, ← exp_add]; ring_nf

/-- **`ρ` and `σ` where neither start is passed**, for every `λ`. -/
lemma ratio_by_kappa (hv : s * v < 1) (hy : s * y < 1) {y' z' : ℝ} (ha : s * y' < 1) (hA : s * z' < 1) :
    ratioTo v z' y' y l s = hazardAt v y l s * begun l (N y y' s) / begun l (N v z' s) := by
  rcases eq_or_ne l 0 with rfl | hl
  · rw [ratioTo, ite_eq_left rfl, begun_zero, begun_zero, hazardAt_in hy]; simp [wayFrom_coe]
  · rw [ratioTo, ite_eq_right hl, hazardFrom_coe, hazardFrom_coe, hazard_between hv hy ha]
    have := hazard_between (v := v) (y := v) (l := l) hv hv hA
    rw [hazardAt_pivot hv, one_mul] at this
    rw [this, mul_div_mul_left _ _ hl]

lemma ratio_of_ne (hl : l ≠ 0) : ratioTo v A a y l s = (hazardAt v y l s - hazardFrom v l s a) / (1 - hazardFrom v l s A) := ite_eq_right hl

/-- The pivot's hazard from its start is above 0. -/
lemma pivot_pos (hl : 0 < l) (hv : s * v < 1) (hA : (v : WithTop ℝ) < A) : 0 < 1 - hazardFrom v l s A := by
  cases A with
  | top => simp [hazardFrom_top]
  | coe z =>
    have hz := WithTop.coe_lt_coe.mp hA
    rw [hazardFrom_coe]
    rcases lt_or_ge (s * z) 1 with q | q
    · rw [hazardAt_in q, sub_pos, exp_lt_one_iff]; have := mul_pos hl (way_above hz hv q); linarith
    · rw [hazardAt_out q]; norm_num

lemma hazard_falls (hl : 0 < l) (hv : s * v < 1) (hy : s * y < 1) (ha : (y : WithTop ℝ) < a) : hazardFrom v l s a < hazardAt v y l s := by
  cases a with
  | top => rw [hazardFrom_top, hazardAt_in hy]; exact exp_pos _
  | coe z =>
    have hz := WithTop.coe_lt_coe.mp ha
    rw [hazardFrom_coe]
    rcases lt_or_ge (s * z) 1 with q | q
    · rw [hazardAt_in q, hazardAt_in hy, exp_lt_exp, ← N_add hv hy q]; have := mul_pos hl (way_above hz hy q); linarith
    · rw [hazardAt_out q, hazardAt_in hy]; exact exp_pos _

lemma not_passed (h : ¬Passed s a) : ∃ z : ℝ, a = z ∧ s * z < 1 := by
  cases a with
  | top => exact absurd passed_top h
  | coe z => exact ⟨z, rfl, not_le.mp h⟩

/-- At a point of the box that is not in `Z` `ρ` is above 0 for an age that is not reached, and so is `σ`. -/
lemma ratio_above (l0 : 0 ≤ l) (hv : s * v < 1) (hy : s * y < 1) (hA : (v : WithTop ℝ) < A) (ha : (y : WithTop ℝ) < a)
    (z : l = 0 → ¬Passed s A ∧ ¬Passed s a) : 0 < ratioTo v A a y l s := by
  rcases l0.eq_or_lt with rfl | hl
  · obtain ⟨z1, z2⟩ := z rfl
    obtain ⟨A, rfl, h1⟩ := not_passed z1
    obtain ⟨a, rfl, h2⟩ := not_passed z2
    rw [ratio_by_kappa hv hy h2 h1, hazardAt_in hy]
    exact div_pos (mul_pos (exp_pos _) (begun_pos (way_above (WithTop.coe_lt_coe.mp ha) hy h2))) (begun_pos (way_above (WithTop.coe_lt_coe.mp hA) hv h1))
  · rw [ratio_of_ne hl.ne']
    exact div_pos (sub_pos.mpr (hazard_falls hl hv hy ha)) (pivot_pos hl hv hA)

lemma ratio_reached (hl : l ≠ 0) (s0 : 0 ≤ s) (hy : 1 ≤ s * y) (ha : (y : WithTop ℝ) < a) : ratioTo v A a y l s = 0 := by
  have : Passed s a := by
    cases a with
    | top => trivial
    | coe z => exact hy.trans (mul_le_mul_of_nonneg_left (WithTop.coe_lt_coe.mp ha).le s0)
  rw [ratio_of_ne hl, hazardAt_out hy, hazardFrom_passed this, sub_self, zero_div]

/-- **One formula for the chance with an end**, for all `h` and `λ`: `F = ρ / σ * exp (κ (h ρ) - κ (h σ))`. -/
lemma seen_by_kappa {c : ℝ} (hu : s * u < 1) :
    seenChance v A u a (c : ℝ) h l s = ratioTo v A a u l s / ratioTo v A a c l s * exp (kappa (h * ratioTo v A a u l s) - kappa (h * ratioTo v A a c l s)) := by
  unfold seenChance
  rw [ite_eq_right (not_le.mpr hu)]
  simp only
  rcases eq_or_ne h 0 with rfl | hh
  · simp [kappa_zero]
  · rw [ite_eq_right hh, gone_by_kappa, gone_by_kappa, exp_sub, mul_assoc, mul_assoc, mul_div_mul_left _ _ hh, mul_div_mul_comm]

lemma chance_no_end (hu : s * u < 1) : seenChance v A u a ⊥ h l s = gone (h * ratioTo v A a u l s) := by
  unfold seenChance; rw [ite_eq_right (not_le.mpr hu)]

lemma chance_reached (hu : 1 ≤ s * u) : seenChance v A u a b h l s = 0 := by unfold seenChance; rw [ite_eq_left hu]

/-! ## Continuity -/

lemma hazard_by_chance : hazardAt v y l s = -log (1 - chance v y 0 l s) := by
  rcases lt_or_ge (s * y) 1 with q | q
  · rw [hazardAt_in q, chance_in q, G]; simp
  · rw [hazardAt_out q, chance_out q]; simp

lemma hazard_continuous (hv : 0 ≤ v) (hv1 : v < 1) : ContinuousOn (fun q : ℝ × ℝ × ℝ => hazardAt v y q.2.1 q.2.2) {q | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1} := by
  have c : ContinuousOn (fun q : ℝ × ℝ × ℝ => chance v y 0 q.2.1 q.2.2) {q | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1} :=
    (chance_continuous (u := y) hv hv1).comp (f := fun q : ℝ × ℝ × ℝ => ((0 : ℝ), q.2.1, q.2.2)) (by fun_prop) fun q hq => hq
  refine (((continuousOn_const (c := (1 : ℝ))).sub c).log fun q _ => ?_).neg.congr fun q _ => hazard_by_chance
  have := MeasureOffsetSquares.chance_lt_one (v := v) (u := y) (b := 0) (l := q.2.1) (s := q.2.2)
  exact (sub_pos.mpr this).ne'

lemma hazardFrom_continuous (hv : 0 ≤ v) (hv1 : v < 1) : ContinuousOn (fun q : ℝ × ℝ × ℝ => hazardFrom v q.2.1 q.2.2 a) {q | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1} := by
  cases a with
  | top => exact continuousOn_const
  | coe z => exact hazard_continuous hv hv1

/-- `N` is continuously differentiable in `s`. -/
lemma N_smooth (hy : s * y < 1) (hz : s * z < 1) : ContDiffAt ℝ 1 (N y z) s := by
  have o : IsOpen ({r : ℝ | r * y < 1} ∩ {r : ℝ | r * z < 1}) := (isOpen_lt (by fun_prop) continuous_const).inter (isOpen_lt (by fun_prop) continuous_const)
  refine contDiffAt_one_iff.mpr ⟨fun r => N1 y z r • (1 : ℝ →L[ℝ] ℝ), _, o.mem_nhds ⟨hy, hz⟩, fun r hr => ?_, fun r hr => ?_⟩
  · have c : ContinuousAt (N1 y z) r := (N1_slope hr.1 hr.2).continuousAt
    exact (c.smul continuousAt_const).continuousWithinAt
  · exact (N_slope hr.1 hr.2).hasFDerivAt.congr_fderiv (by ext; simp)

lemma kappa_smooth : ContDiff ℝ 1 kappa := by
  refine contDiff_one_iff_deriv.mpr ⟨fun t => (hasDerivAt_kappa t).differentiableAt, ?_⟩
  rw [show deriv kappa = kappa1 from funext fun t => (hasDerivAt_kappa t).deriv]
  exact continuous_kappa1

lemma begun_smooth (hy : s * y < 1) (hz : s * z < 1) : ContDiffAt ℝ 1 (fun q : ℝ × ℝ => begun q.1 (N y z q.2)) (l, s) := by
  have n : ContDiffAt ℝ 1 (fun q : ℝ × ℝ => N y z q.2) (l, s) := ContDiffAt.comp (g := N y z) (f := Prod.snd) (l, s) (N_smooth hy hz) contDiffAt_snd
  exact n.mul ((kappa_smooth.contDiffAt.comp (l, s) (contDiffAt_fst.mul n)).exp)

lemma hazard_smooth (hv : s * v < 1) (hy : s * y ≠ 1) : ContDiffAt ℝ 1 (fun q : ℝ × ℝ => hazardAt v y q.1 q.2) (l, s) := by
  rcases lt_or_gt_of_ne hy with q | q
  · have n : ContDiffAt ℝ 1 (fun q : ℝ × ℝ => N v y q.2) (l, s) := ContDiffAt.comp (g := N v y) (f := Prod.snd) (l, s) (N_smooth hv q) contDiffAt_snd
    refine (contDiffAt_fst.mul n).neg.exp.congr_of_eventuallyEq ?_
    filter_upwards [(isOpen_lt (by fun_prop) continuous_const : IsOpen {r : ℝ × ℝ | r.2 * y < 1}).mem_nhds q] with r hr using hazardAt_in hr
  · refine (contDiffAt_const (c := (0 : ℝ))).congr_of_eventuallyEq ?_
    filter_upwards [(isOpen_lt continuous_const (by fun_prop) : IsOpen {r : ℝ × ℝ | 1 < r.2 * y}).mem_nhds q] with r hr using hazardAt_out (le_of_lt hr)

/-- No place is just reached: `s y ≠ 1`. -/
def Clear (s : ℝ) : WithTop ℝ → Prop
  | ⊤ => True
  | (y : ℝ) => s * y ≠ 1

lemma hazardFrom_smooth (hv : s * v < 1) (ha : Clear s a) : ContDiffAt ℝ 1 (fun q : ℝ × ℝ => hazardFrom v q.1 q.2 a) (l, s) := by
  cases a with
  | top => exact contDiffAt_const
  | coe z => exact hazard_smooth hv ha

/-- `ρ` and `σ` are smooth in `λ` and `s` where no start and no age is just reached, and at `λ = 0` where no start is passed: there also for a `λ` or an `s` below 0. -/
lemma ratio_smooth (s0 : 0 ≤ s) (l0 : 0 ≤ l) (hv : s * v < 1) (hy : s * y ≠ 1) (hA : (v : WithTop ℝ) < A) (ha : (y : WithTop ℝ) < a) (cA : Clear s A) (ca : Clear s a)
    (z : l = 0 → ¬Passed s A ∧ ¬Passed s a) : ContDiffAt ℝ 1 (fun q : ℝ × ℝ => ratioTo v A a y q.1 q.2) (l, s) := by
  rcases l0.eq_or_lt with rfl | hl
  · obtain ⟨z1, z2⟩ := z rfl
    obtain ⟨A, rfl, h1⟩ := not_passed z1
    obtain ⟨a, rfl, h2⟩ := not_passed z2
    have hy' : s * y < 1 := proper_before s0 (WithTop.coe_lt_coe.mp ha).le h2
    refine (((hazard_smooth hv hy).mul (begun_smooth hy' h2)).div (begun_smooth hv h1) (begun_pos (way_above (WithTop.coe_lt_coe.mp hA) hv h1)).ne').congr_of_eventuallyEq ?_
    have o : ∀ t : ℝ, IsOpen {r : ℝ × ℝ | r.2 * t < 1} := fun t => isOpen_lt (by fun_prop) continuous_const
    filter_upwards [(o v).mem_nhds hv, (o y).mem_nhds hy', (o a).mem_nhds h2, (o A).mem_nhds h1] with r r1 r2 r3 r4 using ratio_by_kappa r1 r2 r3 r4
  · refine (((hazard_smooth hv hy).sub (hazardFrom_smooth hv ca)).div (contDiffAt_const.sub (hazardFrom_smooth hv cA)) (pivot_pos hl hv hA).ne').congr_of_eventuallyEq ?_
    filter_upwards [(isOpen_lt continuous_const (by fun_prop) : IsOpen {r : ℝ × ℝ | 0 < r.1}).mem_nhds hl] with r hr using ratio_of_ne (ne_of_gt hr)

lemma ratio_continuous (hv : 0 ≤ v) (hv1 : v < 1) (hA : (v : WithTop ℝ) < A) (ha : (y : WithTop ℝ) < a) {q : ℝ × ℝ × ℝ} (hq : q ∈ box)
    (z : q.2.1 = 0 → ¬Passed q.2.2 A ∧ ¬Passed q.2.2 a) : ContinuousWithinAt (fun q : ℝ × ℝ × ℝ => ratioTo v A a y q.2.1 q.2.2) box q := by
  obtain ⟨-, l0, s0, s1⟩ := hq
  have sv : q.2.2 * v < 1 := (mul_le_of_le_one_left hv s1).trans_lt hv1
  rcases l0.eq_or_lt with l0 | hl
  · obtain ⟨z1, z2⟩ := z l0.symm
    have hy : q.2.2 * y ≠ 1 := by
      obtain ⟨t, rfl, h2⟩ := not_passed z2
      exact (proper_before s0 (WithTop.coe_lt_coe.mp ha).le h2).ne
    have c : ∀ t, ¬Passed q.2.2 t → Clear q.2.2 t := fun t ht => by
      obtain ⟨t, rfl, h2⟩ := not_passed ht; exact h2.ne
    have d := ratio_smooth s0 l0.le sv hy hA ha (c _ z1) (c _ z2) z
    exact (ContinuousAt.comp (g := fun q : ℝ × ℝ => ratioTo v A a y q.1 q.2) (f := fun q : ℝ × ℝ × ℝ => q.2) d.continuousAt (by fun_prop)).continuousWithinAt
  · have o : {r : ℝ × ℝ × ℝ | 0 < r.2.1} ∈ 𝓝 q := (isOpen_lt continuous_const (by fun_prop) : IsOpen {r : ℝ × ℝ × ℝ | 0 < r.2.1}).mem_nhds hl
    refine ContinuousWithinAt.mono_of_mem_nhdsWithin (t := {r : ℝ × ℝ × ℝ | 0 < r.2.1 ∧ 0 ≤ r.2.2 ∧ r.2.2 ≤ 1}) ?_ ?_
    · refine (((hazard_continuous hv hv1 q ⟨hl, s0, s1⟩).sub (hazardFrom_continuous hv hv1 q ⟨hl, s0, s1⟩)).div
        (continuousWithinAt_const.sub (hazardFrom_continuous hv hv1 q ⟨hl, s0, s1⟩)) (pivot_pos hl sv hA).ne').congr (fun r hr => ratio_of_ne (ne_of_gt hr.1)) (ratio_of_ne hl.ne')
    · filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds o] with r hr ho using ⟨ho, hr.2.2.1, hr.2.2.2⟩

/-- **The chance of a point is continuous** on the box without the points with `λ = 0` at which its start or that of the pivot is passed: also at `h = 0`, and where its age is just reached. -/
theorem chance_continuous_in (hv : 0 ≤ v) (hv1 : v < 1) (hA : (v : WithTop ℝ) < A) (ha : (u : WithTop ℝ) < a) (hb : b < (u : WithBot ℝ)) {q : ℝ × ℝ × ℝ} (hq : q ∈ box)
    (z : q.2.1 = 0 → ¬Passed q.2.2 A ∧ ¬Passed q.2.2 a) : ContinuousWithinAt (fun q : ℝ × ℝ × ℝ => seenChance v A u a b q.1 q.2.1 q.2.2) box q := by
  have hq' := hq
  obtain ⟨h0, l0, s0, s1⟩ := hq'
  have sv : q.2.2 * v < 1 := (mul_le_of_le_one_left hv s1).trans_lt hv1
  rcases lt_or_ge 1 (q.2.2 * u) with hu | hu
  · refine ((continuousAt_const (y := (0 : ℝ))).congr ?_).continuousWithinAt
    filter_upwards [(isOpen_lt continuous_const (by fun_prop) : IsOpen {r : ℝ × ℝ × ℝ | 1 < r.2.2 * u}).mem_nhds hu] with r hr using (chance_reached (le_of_lt hr)).symm
  have R := ratio_continuous (y := u) hv hv1 hA ha hq z
  -- where the age is reached and `λ` is above 0 the formulas give 0 too
  have reached : ∀ r : ℝ × ℝ × ℝ, r ∈ box → 1 ≤ r.2.2 * u → r.2.1 ≠ 0 → ratioTo v A a u r.2.1 r.2.2 = 0 := fun r hr hru hl => ratio_reached hl hr.2.2.1 hru ha
  -- near the point either the age is not reached, or `λ` is above 0
  have near : ∀ᶠ r in 𝓝[box] q, r.2.2 * u < 1 ∨ r.2.1 ≠ 0 := by
    rcases l0.eq_or_lt with l0 | hl
    · obtain ⟨t, rfl, h2⟩ := not_passed (z l0.symm).2
      have hy : q.2.2 * u < 1 := proper_before s0 (WithTop.coe_lt_coe.mp ha).le h2
      filter_upwards [mem_nhdsWithin_of_mem_nhds ((isOpen_lt (by fun_prop) continuous_const : IsOpen {r : ℝ × ℝ × ℝ | r.2.2 * u < 1}).mem_nhds hy)] with r hr using Or.inl hr
    · filter_upwards [mem_nhdsWithin_of_mem_nhds ((isOpen_lt continuous_const (by fun_prop) : IsOpen {r : ℝ × ℝ × ℝ | 0 < r.2.1}).mem_nhds hl)] with r hr using Or.inr (ne_of_gt hr)
  cases b with
  | bot =>
    have f : ∀ r ∈ box, (r.2.2 * u < 1 ∨ r.2.1 ≠ 0) → seenChance v A u a ⊥ r.1 r.2.1 r.2.2 = gone (r.1 * ratioTo v A a u r.2.1 r.2.2) := fun r hr h => by
      rcases lt_or_ge (r.2.2 * u) 1 with k | k
      · exact chance_no_end k
      · rw [chance_reached k, reached r hr k (h.resolve_left (not_lt.mpr k)), mul_zero, gone_zero]
    refine ((gone_continuous.continuousAt.comp_continuousWithinAt (continuousWithinAt_fst.mul R))).congr_of_eventuallyEq ?_ (f q hq (near.self_of_nhdsWithin hq))
    filter_upwards [near, self_mem_nhdsWithin] with r hr hb using f r hb hr
  | coe c =>
    have hc := WithBot.coe_lt_coe.mp hb
    have f : ∀ r ∈ box, (r.2.2 * u < 1 ∨ r.2.1 ≠ 0) → seenChance v A u a (c : ℝ) r.1 r.2.1 r.2.2 =
        ratioTo v A a u r.2.1 r.2.2 / ratioTo v A a c r.2.1 r.2.2 * exp (kappa (r.1 * ratioTo v A a u r.2.1 r.2.2) - kappa (r.1 * ratioTo v A a c r.2.1 r.2.2)) := fun r hr h => by
      rcases lt_or_ge (r.2.2 * u) 1 with k | k
      · exact seen_by_kappa k
      · rw [chance_reached k, reached r hr k (h.resolve_left (not_lt.mpr k))]; simp
    have sc : q.2.2 * c < 1 := by
      rcases s0.eq_or_lt with e | e
      · rw [← e]; norm_num
      · exact (mul_lt_mul_of_pos_left hc e).trans_le hu
    have ca : (c : WithTop ℝ) < a := (WithTop.coe_lt_coe.mpr hc).trans ha
    have C := ratio_continuous (y := c) hv hv1 hA ca hq z
    have C0 : ratioTo v A a c q.2.1 q.2.2 ≠ 0 := (ratio_above l0 sv sc hA ca z).ne'
    have k : ∀ {g : ℝ × ℝ × ℝ → ℝ}, ContinuousWithinAt g box q → ContinuousWithinAt (fun r => kappa (r.1 * g r)) box q := fun hg =>
      continuous_kappa.continuousAt.comp_continuousWithinAt (continuousWithinAt_fst.mul hg)
    refine ((R.div C C0).mul (continuous_exp.continuousAt.comp_continuousWithinAt ((k R).sub (k C)))).congr_of_eventuallyEq ?_ (f q hq (near.self_of_nhdsWithin hq))
    filter_upwards [near, self_mem_nhdsWithin] with r hr hb using f r hb hr

end One

section Sum

variable {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι}

lemma Good.ahead {q : ℝ × ℝ × ℝ} (hq : Good a q) (h : q.2.1 = 0) (i : ι) : ¬Passed q.2.2 (a i) := fun c => hq.2 ⟨h, i, c⟩

/-- **Theorem 43, part 2.** `S` is continuous on the box without `Z`: at each such point, seen from the whole box. -/
theorem seenSquares_continuous (hp : Placed u w p a b k) {q : ℝ × ℝ × ℝ} (hq : Good a q) :
    ContinuousWithinAt (fun q : ℝ × ℝ × ℝ => seenSquares u w p a b k q.1 q.2.1 q.2.2) box q := by
  refine tendsto_finsetSum _ fun i _ => ?_
  exact ((chance_continuous_in (hp.nonneg k) hp.pivot (hp.start k) (hp.start i) (hp.finish i) hq.1 fun h => ⟨hq.ahead h k, hq.ahead h i⟩).sub continuousWithinAt_const).pow 2
    |>.const_mul (w i)

lemma inside_good {q : ℝ × ℝ × ℝ} (hq : q ∈ inside) : Good a q := ⟨⟨hq.1.le, hq.2.1.le, hq.2.2.1.le, hq.2.2.2.le⟩, fun h => hq.2.1.ne' h.1⟩

/-- **Theorem 43, part 2, its end.** Each point of the box is a limit of points inside it. -/
theorem box_is_limits : box ⊆ closure inside := by
  rintro ⟨h, l, s⟩ ⟨h0, l0, s0, s1⟩
  refine mem_closure_of_tendsto (f := fun t : ℝ => (h + t, l + t, s + t * (1 / 2 - s))) (b := 𝓝[>] (0 : ℝ)) ?_ ?_
  · have c : Continuous fun t : ℝ => (h + t, l + t, s + t * (1 / 2 - s)) := by fun_prop
    have t := c.tendsto 0
    simp only [add_zero, zero_mul] at t
    exact t.mono_left nhdsWithin_le_nhds
  · filter_upwards [Ioo_mem_nhdsGT zero_lt_one] with t ht
    have ht1 := ht.1; have ht2 := ht.2
    simp only at h0 l0 s0 s1
    refine ⟨by simp only; linarith, by simp only; linarith, ?_, ?_⟩
    · have := mul_nonneg s0 (sub_nonneg.mpr ht2.le); simp only; nlinarith
    · have := mul_nonneg (sub_nonneg.mpr s1) (sub_nonneg.mpr ht2.le); simp only; nlinarith

/-- So what no member has an `S` below no point of the box that is not in `Z` has. -/
theorem good_above (hp : Placed u w p a b k) {f : ℝ} (hf : ∀ q ∈ inside, f ≤ seenSquares u w p a b k q.1 q.2.1 q.2.2) {q : ℝ × ℝ × ℝ} (hq : Good a q) :
    f ≤ seenSquares u w p a b k q.1 q.2.1 q.2.2 := by
  have c := (seenSquares_continuous hp hq).mono (fun r hr => (inside_good (a := a) hr).1 : inside ⊆ box)
  have n : (𝓝[inside] q).NeBot := mem_closure_iff_nhdsWithin_neBot.mp (box_is_limits hq.1)
  exact ge_of_tendsto c (by filter_upwards [self_mem_nhdsWithin] with r hr using hf r hr)

end Sum

end Surpyval.MeasureOffsetWindowSquares
