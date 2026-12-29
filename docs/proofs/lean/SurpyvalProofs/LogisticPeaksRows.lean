import SurpyvalProofs.Definitions

/-!
# The Logistic on truncated data: the rows, the likelihood, and the likelihood written out

The definitions of `docs/proofs/logistic_peaks.rst`. They are the part to compare with the package:

* a row (`AgeRow`) is one line of `Logistic.fit(x, c, n, tl, tr)`: what is known of `n` units (`Seen`, of `Definitions.lean`), and the window `l` to `r` in which they had to fail. An age is any number, `l` can be minus infinity (`⊥`) and `r` infinity (`⊤`);
* a member is `z = b y - a`, `b > 0`: the Logistic with `σ = 1 / b` and `μ = a / b`;
* `ageLik D b a` is `model.log_likelihood_at([μ, σ])`.

For a LogLogistic the ages are the logs of the ages: `LogisticPeaksLog.lean`.

`WholeForm` is the log-likelihood written out, equation (whole) of the page, with the names of the page, and `ageLik_eq` proves that it is the log-likelihood of the rows.
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksRows

/-! ## The data and the likelihood -/

/-- `n` units of which the same is known, each in the data only because it failed after the age `l` and by `r`. -/
structure AgeRow where
  seen : Seen
  l : WithBot ℝ
  r : WithTop ℝ
  n : ℝ

/-- The start is before the end. -/
def Before : WithBot ℝ → WithTop ℝ → Prop
  | (x : ℝ), (y : ℝ) => x < y
  | _, _ => True

/-- The start of the range. A unit found failed failed after the start of its window. -/
def AgeRow.p (row : AgeRow) : WithBot ℝ := match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy _ => row.l
  | .failedBetween x _ => x

/-- The end of the range. A unit still running fails by the end of its window. -/
def AgeRow.q (row : AgeRow) : WithTop ℝ := match row.seen with
  | .failedAt x => x
  | .running _ => row.r
  | .failedBy x => x
  | .failedBetween _ y => y

/-- The row is a failure at a known age. -/
def AgeRow.Exact (row : AgeRow) : Prop := match row.seen with
  | .failedAt _ => True
  | _ => False

/-- The rows that make sense: a weight above 0, `l ≤ p` and `q ≤ r`, a window with some length, and a range with some length but for a failure at a known age. -/
def AgeRow.Legal (row : AgeRow) : Prop :=
  0 < row.n ∧ row.l ≤ row.p ∧ row.q ≤ row.r ∧ Before row.l row.r ∧ (¬ row.Exact → Before row.p row.q)

/-- The chance of a failure by the age `y`. -/
noncomputable def share (b a y : ℝ) : ℝ := 1 / (1 + exp (-(b * y - a)))

/-- The density at the age `y`; `hasDeriv_share` shows that it is the slope of `share`. -/
noncomputable def shareDens (b a y : ℝ) : ℝ := b * (share b a y * (1 - share b a y))

/-- The chance of a failure by the start of a stretch. -/
noncomputable def shareStart (b a : ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (x : ℝ) => share b a x

/-- The chance of a failure by the end of a stretch. -/
noncomputable def shareEnd (b a : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (y : ℝ) => share b a y

/-- The chance of a failure in a stretch. -/
noncomputable def inStretch (b a : ℝ) (l : WithBot ℝ) (r : WithTop ℝ) : ℝ := shareEnd b a r - shareStart b a l

/-- The chance of what is known of a unit, the density for a failure at a known age. -/
noncomputable def AgeRow.chance (b a : ℝ) (row : AgeRow) : ℝ := match row.seen with
  | .failedAt x => shareDens b a x
  | .running x => inStretch b a x row.r
  | .failedBy x => inStretch b a row.l x
  | .failedBetween x y => inStretch b a x y

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood: every row adds the log of the chance of what is known, given its window. -/
noncomputable def ageLik (D : ι → AgeRow) (b a : ℝ) : ℝ :=
  ∑ i, (D i).n * (log ((D i).chance b a) - log (inStretch b a (D i).l (D i).r))

/-- The density is the slope of the chance to have failed. -/
lemma hasDeriv_share (b a y : ℝ) : HasDerivAt (share b a) (shareDens b a y) y := by
  have h1 : HasDerivAt (fun y : ℝ => 1 + exp (-(b * y - a))) (exp (-(b * y - a)) * (-b)) y := by
    have := ((((hasDerivAt_id y).const_mul b).sub_const a).neg.exp).const_add 1
    simpa using this
  have hp : 1 + exp (-(b * y - a)) ≠ 0 := by positivity
  have h2 := (hasDerivAt_const y (1 : ℝ)).div h1 hp
  refine h2.congr_deriv ?_
  unfold shareDens share
  field_simp
  ring

/-! ## The likelihood written out -/

/-- `s(t) = log(1 + e^t)`. -/
noncomputable def soft (t : ℝ) : ℝ := log (1 + exp t)

/-- `L(t) = log(1 - e^(-t))`. -/
noncomputable def logGap (t : ℝ) : ℝ := log (1 - exp (-t))

/-- `s(t) = t + s(-t)`. -/
lemma soft_neg (t : ℝ) : soft (-t) = soft t - t := by
  unfold soft
  have : 1 + exp t = exp t * (1 + exp (-t)) := by rw [mul_add, ← exp_add]; simp [add_comm]
  rw [this, log_mul (exp_pos t).ne' (by positivity), log_exp]; ring

lemma log_share (b a y : ℝ) : log (share b a y) = -soft (a - b * y) := by
  unfold share soft; rw [one_div, log_inv, neg_sub]

lemma one_sub_share (b a y : ℝ) : 1 - share b a y = 1 / (1 + exp (b * y - a)) := by
  unfold share
  have : exp (-(b * y - a)) * exp (b * y - a) = 1 := by rw [← exp_add]; simp
  field_simp; linarith

lemma log_one_sub_share (b a y : ℝ) : log (1 - share b a y) = -soft (b * y - a) := by
  rw [one_sub_share]; unfold soft; rw [one_div, log_inv]

/-- **The chance of a range** with two finite ends, equation (range): `F(q) - F(p) = F(q) (1 - F(p)) (1 - e^(-b (q - p)))`. -/
lemma share_sub (b a x y : ℝ) : share b a y - share b a x = share b a y * (1 - share b a x) * (1 - exp (-(b * (y - x)))) := by
  rw [one_sub_share]; unfold share
  have e1 : exp (-(b * (y - x))) = exp (-(b * y - a)) * exp (b * x - a) := by rw [← exp_add]; ring_nf
  have e2 : exp (-(b * x - a)) * exp (b * x - a) = 1 := by rw [← exp_add]; simp
  rw [e1]
  set u := exp (-(b * y - a)); set v := exp (b * x - a); set w := exp (-(b * x - a))
  have : 0 < u := exp_pos _
  have : 0 < v := exp_pos _
  have : 0 < w := exp_pos _
  field_simp
  linear_combination (u + 1) * e2

/-! ### The ends -/

/-- The value of `φ` at the start of a stretch, 0 without one. -/
def onStart (φ : ℝ → ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (x : ℝ) => φ x

/-- The value of `φ` at the end of a stretch, 0 without one. -/
def onEnd (φ : ℝ → ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (y : ℝ) => φ y

open Classical in
/-- 1 at the start of a stretch, 0 at every other age. -/
noncomputable def atStart (l : WithBot ℝ) (y : ℝ) : ℝ := if l = (y : WithBot ℝ) then 1 else 0

open Classical in
/-- 1 at the end of a stretch, 0 at every other age. -/
noncomputable def atEnd (r : WithTop ℝ) (y : ℝ) : ℝ := if r = (y : WithTop ℝ) then 1 else 0

/-- The start of a stretch as a set of ages, empty without one. -/
def startAge : WithBot ℝ → Finset ℝ
  | ⊥ => ∅
  | (x : ℝ) => {x}

/-- The end of a stretch as a set of ages. -/
def endAge : WithTop ℝ → Finset ℝ
  | ⊤ => ∅
  | (y : ℝ) => {y}

lemma sum_atStart (φ : ℝ → ℝ) {l : WithBot ℝ} {A : Finset ℝ} (h : startAge l ⊆ A) : ∑ y ∈ A, atStart l y * φ y = onStart φ l := by
  classical
  induction l using WithBot.recBotCoe with
  | bot => exact Finset.sum_eq_zero fun y _ => by simp [atStart]
  | coe x =>
    have hx : x ∈ A := h (by simp [startAge])
    rw [Finset.sum_eq_single x (fun y _ hy => by simp [atStart, Ne.symm hy]) (fun h => absurd hx h)]
    simp [atStart, onStart]

lemma sum_atEnd (φ : ℝ → ℝ) {r : WithTop ℝ} {A : Finset ℝ} (h : endAge r ⊆ A) : ∑ y ∈ A, atEnd r y * φ y = onEnd φ r := by
  classical
  induction r using WithTop.recTopCoe with
  | top => exact Finset.sum_eq_zero fun y _ => by simp [atEnd]
  | coe x =>
    have hx : x ∈ A := h (by simp [endAge])
    rw [Finset.sum_eq_single x (fun y _ hy => by simp [atEnd, Ne.symm hy]) (fun h => absurd hx h)]
    simp [atEnd, onEnd]

/-- 1 for a stretch with two finite ends, 0 for the others. -/
def twoEnds : WithBot ℝ → WithTop ℝ → ℝ
  | (_ : ℝ), (_ : ℝ) => 1
  | _, _ => 0

/-- The length of a stretch with two finite ends (and 1 for the others, where it is not used). -/
def lengthOf : WithBot ℝ → WithTop ℝ → ℝ
  | (x : ℝ), (y : ℝ) => y - x
  | _, _ => 1

/-- **Equation (range)**, for a stretch with any ends. -/
lemma log_inStretch {b : ℝ} (hb : 0 < b) (a : ℝ) {l : WithBot ℝ} {r : WithTop ℝ} (h : Before l r) :
    log (inStretch b a l r) = twoEnds l r * logGap (b * lengthOf l r) - onEnd (fun y => soft (a - b * y)) r - onStart (fun x => soft (b * x - a)) l := by
  induction l using WithBot.recBotCoe with
  | bot =>
    induction r using WithTop.recTopCoe with
    | top => simp [inStretch, shareEnd, shareStart, twoEnds, onEnd, onStart]
    | coe y => simp [inStretch, shareEnd, shareStart, twoEnds, onEnd, onStart, log_share]
  | coe x =>
    induction r using WithTop.recTopCoe with
    | top => simp [inStretch, shareEnd, shareStart, twoEnds, onEnd, onStart, log_one_sub_share]
    | coe y =>
      have hxy : x < y := h
      have h1 : share b a y ≠ 0 := by unfold share; positivity
      have h2 : 1 - share b a x ≠ 0 := by rw [one_sub_share]; positivity
      have h3 : 1 - exp (-(b * (y - x))) ≠ 0 := by
        have : exp (-(b * (y - x))) < 1 := by rw [exp_lt_one_iff]; nlinarith [sub_pos.mpr hxy]
        linarith
      simp only [inStretch, shareEnd, shareStart, twoEnds, onEnd, onStart, lengthOf, logGap]
      rw [share_sub, log_mul (mul_ne_zero h1 h2) h3, log_mul h1 h2, log_share, log_one_sub_share]; ring

/-- The chance of a failure in a stretch with some length is above 0. -/
lemma inStretch_pos {b : ℝ} (hb : 0 < b) (a : ℝ) {l : WithBot ℝ} {r : WithTop ℝ} (h : Before l r) : 0 < inStretch b a l r := by
  have hs : ∀ y, 0 < share b a y := fun y => by unfold share; positivity
  have hs' : ∀ y, 0 < 1 - share b a y := fun y => by rw [one_sub_share]; positivity
  induction l using WithBot.recBotCoe with
  | bot =>
    induction r using WithTop.recTopCoe with
    | top => simp [inStretch, shareEnd, shareStart]
    | coe y => simpa [inStretch, shareEnd, shareStart] using hs y
  | coe x =>
    induction r using WithTop.recTopCoe with
    | top => simpa [inStretch, shareEnd, shareStart] using hs' x
    | coe y =>
      have hxy : x < y := h
      simp only [inStretch, shareEnd, shareStart]
      rw [share_sub]
      have : exp (-(b * (y - x))) < 1 := by rw [exp_lt_one_iff]; nlinarith [sub_pos.mpr hxy]
      exact mul_pos (mul_pos (hs y) (hs' x)) (by linarith)

/-! ### The numbers of the page -/

/-- What one unit of the row counts for in `c` at the age `y`: the ends of its range there less those of its window. -/
noncomputable def AgeRow.cAt (row : AgeRow) (y : ℝ) : ℝ := atStart row.p y + atEnd row.q y - atStart row.l y - atEnd row.r y

/-- The same for the ends `p` and `l` alone. -/
noncomputable def AgeRow.vAt (row : AgeRow) (y : ℝ) : ℝ := atStart row.p y - atStart row.l y

open Classical in
/-- All finite ends of ranges and windows. -/
noncomputable def agesOf (D : ι → AgeRow) : Finset ℝ :=
  Finset.univ.biUnion fun i => startAge (D i).p ∪ endAge (D i).q ∪ startAge (D i).l ∪ endAge (D i).r

/-- `c_j`, for the age `y`. -/
noncomputable def cOf (D : ι → AgeRow) (y : ℝ) : ℝ := ∑ i, (D i).n * (D i).cAt y

/-- `v_j`, for the age `y`. -/
noncomputable def vOf (D : ι → AgeRow) (y : ℝ) : ℝ := ∑ i, (D i).n * (D i).vAt y

/-- A log-likelihood written out, with the names of the page. `m i` is 0 for a row whose range has not two finite ends or is a failure at a known age, and `w i` for one whose window has not two. -/
structure WholeForm (ι : Type*) where
  /-- the weight of the failures at known ages -/
  N : ℝ
  /-- the weights and the lengths of the ranges -/
  m : ι → ℝ
  d : ι → ℝ
  /-- the weights and the lengths of the windows -/
  w : ι → ℝ
  e : ι → ℝ
  V : ℝ
  V1 : ℝ
  /-- the ages, and the `c` at each -/
  A : Finset ℝ
  c : ℝ → ℝ

/-- `ℓ(b, a)` of equation (whole). -/
noncomputable def WholeForm.val (W : WholeForm ι) (b a : ℝ) : ℝ :=
  W.N * log b + ∑ i, W.m i * logGap (b * W.d i) - ∑ i, W.w i * logGap (b * W.e i) + W.V * a - b * W.V1 - ∑ y ∈ W.A, W.c y * soft (a - b * y)

open Classical in
/-- The numbers of the page for the data `D`. -/
noncomputable def wholeOf (D : ι → AgeRow) : WholeForm ι where
  N := ∑ i, if (D i).Exact then (D i).n else 0
  m i := if (D i).Exact then 0 else (D i).n * twoEnds (D i).p (D i).q
  d i := if (D i).Exact then 1 else lengthOf (D i).p (D i).q
  w i := (D i).n * twoEnds (D i).l (D i).r
  e i := lengthOf (D i).l (D i).r
  V := ∑ y ∈ agesOf D, vOf D y
  V1 := ∑ y ∈ agesOf D, vOf D y * y
  A := agesOf D
  c := cOf D

lemma ends_sub (D : ι → AgeRow) (i : ι) : startAge (D i).p ⊆ agesOf D ∧ endAge (D i).q ⊆ agesOf D ∧ startAge (D i).l ⊆ agesOf D ∧ endAge (D i).r ⊆ agesOf D := by
  classical
  have h : startAge (D i).p ∪ endAge (D i).q ∪ startAge (D i).l ∪ endAge (D i).r ⊆ agesOf D := by
    intro y hy
    exact Finset.mem_biUnion.mpr ⟨i, Finset.mem_univ i, by convert hy⟩
  refine ⟨fun y hy => h ?_, fun y hy => h ?_, fun y hy => h ?_, fun y hy => h ?_⟩ <;> simp [hy]

/-- A sum over the ages with the `c`, row by row. -/
lemma sum_c (D : ι → AgeRow) (φ : ℝ → ℝ) :
    ∑ y ∈ agesOf D, cOf D y * φ y = ∑ i, (D i).n * (onStart φ (D i).p + onEnd φ (D i).q - onStart φ (D i).l - onEnd φ (D i).r) := by
  simp only [cOf, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨h1, h2, h3, h4⟩ := ends_sub D i
  rw [← sum_atStart φ h1, ← sum_atEnd φ h2, ← sum_atStart φ h3, ← sum_atEnd φ h4, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun y _ => by unfold AgeRow.cAt; ring

/-- The same with the `v`. -/
lemma sum_v (D : ι → AgeRow) (φ : ℝ → ℝ) : ∑ y ∈ agesOf D, vOf D y * φ y = ∑ i, (D i).n * (onStart φ (D i).p - onStart φ (D i).l) := by
  simp only [vOf, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨h1, -, h3, -⟩ := ends_sub D i
  rw [← sum_atStart φ h1, ← sum_atStart φ h3, ← Finset.sum_sub_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun y _ => by unfold AgeRow.vAt; ring

lemma onStart_soft (b a : ℝ) (l : WithBot ℝ) : onStart (fun x => soft (b * x - a)) l = onStart (fun y => soft (a - b * y)) l - (a * onStart (fun _ => 1) l - b * onStart (fun y => y) l) := by
  induction l using WithBot.recBotCoe with
  | bot => simp [onStart]
  | coe x => simp only [onStart]; rw [show b * x - a = -(a - b * x) by ring, soft_neg]; ring

/-- The log of the chance of what is known of a unit. -/
lemma log_chance {row : AgeRow} (h : row.Legal) {b : ℝ} (hb : 0 < b) (a : ℝ) [Decidable row.Exact] :
    log (row.chance b a) = (if row.Exact then 1 else 0) * log b + (if row.Exact then 0 else twoEnds row.p row.q) * logGap (b * (if row.Exact then 1 else lengthOf row.p row.q))
      - onEnd (fun y => soft (a - b * y)) row.q - onStart (fun x => soft (b * x - a)) row.p := by
  obtain ⟨-, -, -, -, h⟩ := h
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x =>
    have e : AgeRow.Exact ⟨.failedAt x, l, r, n⟩ := trivial
    simp only [e, ite_true]
    have h1 : share b a x ≠ 0 := by unfold share; positivity
    have h2 : 1 - share b a x ≠ 0 := by rw [one_sub_share]; positivity
    simp only [AgeRow.chance, AgeRow.p, AgeRow.q, onEnd, onStart, shareDens]
    rw [log_mul hb.ne' (mul_ne_zero h1 h2), log_mul h1 h2, log_share, log_one_sub_share]; ring
  | running x =>
    have e : ¬ AgeRow.Exact ⟨.running x, l, r, n⟩ := fun h => h
    simp only [e, ite_false]
    refine (log_inStretch hb a (h e)).trans ?_
    ring
  | failedBy x =>
    have e : ¬ AgeRow.Exact ⟨.failedBy x, l, r, n⟩ := fun h => h
    simp only [e, ite_false]
    refine (log_inStretch hb a (h e)).trans ?_
    ring
  | failedBetween x y =>
    have e : ¬ AgeRow.Exact ⟨.failedBetween x y, l, r, n⟩ := fun h => h
    simp only [e, ite_false]
    refine (log_inStretch hb a (h e)).trans ?_
    ring

/-- **Equation (whole)** of logistic_peaks.rst: the log-likelihood of the rows is the one written out. For ages of a Logistic the constant is 0. -/
theorem ageLik_eq {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) (a : ℝ) : ageLik D b a = (wholeOf D).val b a := by
  classical
  have hv : ∑ y ∈ agesOf D, vOf D y = ∑ i, (D i).n * (onStart (fun _ => 1) (D i).p - onStart (fun _ => 1) (D i).l) := by simpa using sum_v D fun _ => 1
  simp only [WholeForm.val, wholeOf, hv, sum_v D fun y => y, sum_c D fun y => soft (a - b * y)]
  rw [Finset.sum_mul, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ageLik]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [log_chance (hD i) hb a, log_inStretch hb a (hD i).2.2.2.1, onStart_soft, onStart_soft]
  split_ifs <;> ring

/-- **The signs of the numbers of the page:** `V ≥ 0`, `C ≥ V` with `C` the sum of the `c`, `K = N + Σ m - Σ w ≥ 0`, weights that are not below 0, and lengths above 0. -/
structure WholeForm.Fair (W : WholeForm ι) : Prop where
  N : 0 ≤ W.N
  m : ∀ i, 0 ≤ W.m i
  d : ∀ i, 0 < W.d i
  w : ∀ i, 0 ≤ W.w i
  e : ∀ i, 0 < W.e i
  V : 0 ≤ W.V
  C : W.V ≤ ∑ y ∈ W.A, W.c y
  K : 0 ≤ W.N + ∑ i, W.m i - ∑ i, W.w i

lemma lengthOf_pos {l : WithBot ℝ} {r : WithTop ℝ} (h : Before l r) : 0 < lengthOf l r := by
  induction l using WithBot.recBotCoe with
  | bot => simp [lengthOf]
  | coe x =>
    induction r using WithTop.recTopCoe with
    | top => simp [lengthOf]
    | coe y => exact sub_pos.mpr h

lemma twoEnds_nonneg (l : WithBot ℝ) (r : WithTop ℝ) : 0 ≤ twoEnds l r := by
  induction l using WithBot.recBotCoe with
  | bot => simp [twoEnds]
  | coe x => induction r using WithTop.recTopCoe <;> simp [twoEnds]

/-- A stretch inside another one has at least its finite ends. -/
lemma onStart_one_le {l p : WithBot ℝ} (h : l ≤ p) : onStart (fun _ => 1) l ≤ onStart (fun _ => 1) p := by
  induction l using WithBot.recBotCoe with
  | bot => induction p using WithBot.recBotCoe <;> simp [onStart]
  | coe x =>
    induction p using WithBot.recBotCoe with
    | bot => simp at h
    | coe y => simp [onStart]

lemma onEnd_one_le {q r : WithTop ℝ} (h : q ≤ r) : onEnd (fun _ => 1) r ≤ onEnd (fun _ => 1) q := by
  induction r using WithTop.recTopCoe with
  | top => induction q using WithTop.recTopCoe <;> simp [onEnd]
  | coe x =>
    induction q using WithTop.recTopCoe with
    | top => simp at h
    | coe y => simp [onEnd]

lemma twoEnds_eq (l : WithBot ℝ) (r : WithTop ℝ) : twoEnds l r = onStart (fun _ => 1) l * onEnd (fun _ => 1) r := by
  induction l using WithBot.recBotCoe with
  | bot => simp [twoEnds, onStart]
  | coe x => induction r using WithTop.recTopCoe <;> simp [twoEnds, onStart, onEnd]

lemma onStart_one_nonneg (l : WithBot ℝ) : 0 ≤ onStart (fun _ => 1) l := by induction l using WithBot.recBotCoe <;> simp [onStart]

lemma onEnd_one_nonneg (r : WithTop ℝ) : 0 ≤ onEnd (fun _ => 1) r := by induction r using WithTop.recTopCoe <;> simp [onEnd]

/-- **So it is for legal rows**, as a row whose window has a finite start has a range with one, and the like for the ends. -/
theorem wholeOf_fair {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) : (wholeOf D).Fair := by
  classical
  have hn : ∀ i, 0 < (D i).n := fun i => (hD i).1
  have hv : (wholeOf D).V = ∑ i, (D i).n * (onStart (fun _ => 1) (D i).p - onStart (fun _ => 1) (D i).l) := by simpa [wholeOf] using sum_v D fun _ => 1
  have hc : ∑ y ∈ (wholeOf D).A, (wholeOf D).c y = ∑ i, (D i).n * (onStart (fun _ => 1) (D i).p + onEnd (fun _ => 1) (D i).q - onStart (fun _ => 1) (D i).l - onEnd (fun _ => 1) (D i).r) := by simpa [wholeOf] using sum_c D fun _ => 1
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact Finset.sum_nonneg fun i _ => by split_ifs; exacts [(hn i).le, le_rfl]
  · intro i; simp only [wholeOf]; split_ifs
    exacts [le_rfl, mul_nonneg (hn i).le (twoEnds_nonneg _ _)]
  · intro i; simp only [wholeOf]; split_ifs with h
    exacts [one_pos, lengthOf_pos ((hD i).2.2.2.2 h)]
  · intro i; exact mul_nonneg (hn i).le (twoEnds_nonneg _ _)
  · intro i; exact lengthOf_pos (hD i).2.2.2.1
  · rw [hv]
    exact Finset.sum_nonneg fun i _ => mul_nonneg (hn i).le (sub_nonneg.mpr (onStart_one_le (hD i).2.1))
  · rw [hv, hc]
    refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hn i).le
    linarith [onEnd_one_le (hD i).2.2.1]
  · simp only [wholeOf]
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_nonneg fun i _ => ?_
    have h1 := onStart_one_le (hD i).2.1
    have h2 := onEnd_one_le (hD i).2.2.1
    have h3 : twoEnds (D i).l (D i).r ≤ twoEnds (D i).p (D i).q := by
      rw [twoEnds_eq, twoEnds_eq]; exact mul_le_mul h1 h2 (onEnd_one_nonneg _) (onStart_one_nonneg _)
    have h4 : twoEnds (D i).l (D i).r ≤ 1 := by
      generalize (D i).l = l; generalize (D i).r = r
      induction l using WithBot.recBotCoe with
      | bot => simp [twoEnds]
      | coe x => induction r using WithTop.recTopCoe <;> simp [twoEnds]
    have := hn i
    split_ifs <;> nlinarith

/-! ### The place from which the ages are measured -/

/-- The row with its ages measured from `s`. -/
def AgeRow.from (s : ℝ) (row : AgeRow) : AgeRow where
  seen := match row.seen with
    | .failedAt x => .failedAt (x - s)
    | .running x => .running (x - s)
    | .failedBy x => .failedBy (x - s)
    | .failedBetween x y => .failedBetween (x - s) (y - s)
  l := row.l.map (· - s)
  r := row.r.map (· - s)
  n := row.n

/-- **With the ages measured from `s`**, and `a - b s` for `a`, the log-likelihood is the same. -/
theorem ageLik_from (D : ι → AgeRow) (s b a : ℝ) : ageLik (fun i => (D i).from s) b (a - b * s) = ageLik D b a := by
  have h : ∀ y, share b (a - b * s) (y - s) = share b a y := fun y => by unfold share; congr 4; ring
  have h1 : ∀ l : WithBot ℝ, shareStart b (a - b * s) (l.map (· - s)) = shareStart b a l := fun l => by
    induction l using WithBot.recBotCoe with
    | bot => rfl
    | coe x => exact h x
  have h2 : ∀ r : WithTop ℝ, shareEnd b (a - b * s) (r.map (· - s)) = shareEnd b a r := fun r => by
    induction r using WithTop.recTopCoe with
    | top => rfl
    | coe x => exact h x
  refine Finset.sum_congr rfl fun i _ => ?_
  have e1 : inStretch b (a - b * s) ((D i).from s).l ((D i).from s).r = inStretch b a (D i).l (D i).r := by
    simp only [inStretch, AgeRow.from, h1, h2]
  have e2 : ((D i).from s).chance b (a - b * s) = (D i).chance b a := by
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => simp only [AgeRow.chance, AgeRow.from, shareDens, h]
    | running x => exact congrArg₂ (· - ·) (h2 r) (h1 x)
    | failedBy x => exact congrArg₂ (· - ·) (h2 x) (h1 l)
    | failedBetween x y => exact congrArg₂ (· - ·) (h2 y) (h1 x)
  rw [e1, e2]; rfl

end Surpyval.LogisticPeaksRows

#print axioms Surpyval.LogisticPeaksRows.ageLik_eq
#print axioms Surpyval.LogisticPeaksRows.wholeOf_fair
#print axioms Surpyval.LogisticPeaksRows.ageLik_from
