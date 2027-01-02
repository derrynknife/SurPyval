import SurpyvalProofs.OffsetChartRows
import SurpyvalProofs.OffsetCellBound
import SurpyvalProofs.OffsetLateEntry

/-!
# The rows of a Weibull with an offset, on a cell of offsets

For **Theorem 8** of `docs/proofs/offsets_mixtures.rst` and the paragraph below **Theorem 9**, with the ranges of *How the cells are checked*. `OffsetCellBound.lean` shows, for
any likelihood, what follows of the profile from five numbers of a cell: `m`, `k`, `B1`, `B2` and `f`. Here it is shown that these numbers can be worked out from the data, in the
two charts of `OffsetCharts.lean`: the far one, whose coordinate is `s = 1 / (x1 - offset)`, and the near one, whose coordinate is `q = log s`.

**The data** (`OffsetData`): failures at known ages, units still running, units found failed by an age or between two ages; late entry or not; no window ends; `x1` is not after
any age at which a unit is known to have failed.

**What is shown:**

* An age has in each chart a coordinate `y`, with two derivatives in the chart's coordinate (`ChartAges`, `farAges`, `nearAges`), and `z = a + b y` is the log of the cumulative
  hazard up to it. The log-likelihood is a sum of parts of four kinds, each at one age or two that the offset is before (`far_is_parts`, `near_is_parts`). An entry is a running
  unit with the count `-n`.
* The first and second derivatives of each kind of part, in `(s, a, b)` at once, are formulas in `y` and its derivatives, `z`, and the slopes `p = D / (e^D - 1)`, `P = D / (1 -
  e^(-D))` and `k = 1 / (e^w - 1)` (`RowPart.has_first`, `RowPart.has_second`; for all the data `parts_partials`).
* On a cell each of these is between its values at the ends (`far_in_range`, `near_in_range`, `RowPart.in_box`), once the ends for `b` and each `z` are worked out from the middle
  of the cell (`RowPart.Ends`, `all_inside`).
* So bounds of the formulas over all numbers in these ranges (`WorkedOut`) are bounds of the second derivatives all over the cell: `far_cell`, `near_cell`. They are what the
  theorem on a cell asks; `f` and the slope at the middle are sums over the parts too (`slopes_are`).
* Where the offset passes an age on the cell, or comes near it, that age can be left out. The log-likelihood is then the sum over the others and what the ages left out add
  (`far_split`, `near_split`), which is bounded apart. Where it passes none the derivatives are those of the log-likelihood itself (`far_whole`, `near_whole`).
* The other thing that the theorem on a cell asks, one top in `(a, b)` at each offset, is so where no unit came late, for all four kinds (`far_one_top`, `near_one_top`), and with
  late entry for failures and units still running, of which one failed (`far_one_top_late`, `near_one_top_late`).
* The unit in which the ages are counted changes the log-likelihood by a constant (`far_units`, `near_units`).

**What is not shown**: that a computer worked out the ranges rightly for given data; the third chart, about the corner where the offset and the scale go to infinity; and other
laws than the Weibull.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-! ## The ages in the two charts -/

/-- Two means next to each other: by parts. -/
lemma rayMean_next {t : ℝ} (ht : -1 < t) (k : ℕ) : ((k + 1 : ℕ) : ℝ) * (rayMean k t - t * rayMean (k + 1) t) = 1 / (1 + t) ^ (k + 1) := by
  unfold rayMean
  rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_sub (rayMean_integrable ht k) ((rayMean_integrable ht (k + 1)).const_mul t),
    ← intervalIntegral.integral_const_mul]
  have e : ∀ r ∈ uIcc (0:ℝ) 1, HasDerivAt (fun r => r ^ (k + 1) / (1 + t * r) ^ (k + 1))
      (((k + 1 : ℕ) : ℝ) * (r ^ k / (1 + t * r) ^ (k + 1) - t * (r ^ (k + 1) / (1 + t * r) ^ (k + 1 + 1)))) r := fun r hr => by
    rw [uIcc_of_le zero_le_one] at hr
    have h1 := ahead_pos ht hr
    have h2 := h1.ne'
    have d1 : HasDerivAt (fun r : ℝ => 1 + t * r) t r := by simpa using ((hasDerivAt_id r).const_mul t).const_add 1
    refine ((hasDerivAt_pow (k + 1) r).div (d1.pow (k + 1)) (pow_pos h1 _).ne').congr_deriv ?_
    simp only [Nat.add_sub_cancel, Pi.pow_apply]
    field_simp
    ring
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt e]
  · simp
  · exact ((rayMean_integrable ht k).sub ((rayMean_integrable ht (k + 1)).const_mul t)).const_mul _

/-- The derivative of `y` in the far chart's `s`. -/
noncomputable def farAge1 (s d : ℝ) : ℝ := -(d ^ 2 * rayMean 1 (s * d))

/-- And the second. -/
noncomputable def farAge2 (s d : ℝ) : ℝ := 2 * d ^ 3 * rayMean 2 (s * d)

/-- `v / (d + v)`, `v = e^(-q)`: minus the derivative of `y` in the near chart. -/
noncomputable def nearShare (q d : ℝ) : ℝ := exp (-q) / (d + exp (-q))

/-- What the two charts have in common: `y` at an age `d` after `x1`, by the chart's coordinate `s`, with its first two derivatives in `s`, and what a failure at a known age adds
beside its term in `z` and `log b`, with its two. `ahead s d` says that the offset is before the age. -/
structure ChartAges where
  ahead : ℝ → ℝ → Prop
  (y y1 y2 own own1 own2 : ℝ → ℝ → ℝ)
  dy : ∀ {s d}, ahead s d → HasDerivAt (fun s => y s d) (y1 s d) s
  dy1 : ∀ {s d}, ahead s d → HasDerivAt (fun s => y1 s d) (y2 s d) s
  down : ∀ {s d}, ahead s d → HasDerivAt (fun s => own s d) (own1 s d) s
  down1 : ∀ {s d}, ahead s d → HasDerivAt (fun s => own1 s d) (own2 s d) s
  /-- a later age is ahead too, and its `y` is larger -/
  later : ∀ {s d e}, ahead s d → d < e → ahead s e ∧ y s d < y s e
  /-- an age that is ahead at both ends of a cell is so all over it -/
  between : ∀ {lo hi s d}, ahead lo d → ahead hi d → s ∈ Icc lo hi → ahead s d

lemma far_between {lo hi s d : ℝ} (h1 : 0 < 1 + lo * d) (h2 : 0 < 1 + hi * d) (hs : s ∈ Icc lo hi) : 0 < 1 + s * d := by
  rcases le_or_gt 0 d with h | h
  · have := mul_le_mul_of_nonneg_right hs.1 h; linarith
  · have := mul_le_mul_of_nonpos_right hs.2 h.le; linarith

lemma far_own_deriv {s d : ℝ} (h : 0 < 1 + s * d) : HasDerivAt (fun s => d / (1 + s * d)) (-(d / (1 + s * d)) ^ 2) s := by
  have d1 : HasDerivAt (fun s : ℝ => 1 + s * d) d s := by simpa using ((hasDerivAt_id s).mul_const d).const_add 1
  refine ((hasDerivAt_const s d).div d1 h.ne').congr_deriv ?_
  have := h.ne'
  field_simp; ring

/-- The far chart. -/
noncomputable def farAges : ChartAges where
  ahead s d := 0 ≤ s ∧ 0 < 1 + s * d
  y := farAge
  y1 := farAge1
  y2 := farAge2
  own s d := -log (1 + s * d)
  own1 s d := -(d / (1 + s * d))
  own2 s d := (d / (1 + s * d)) ^ 2
  dy h := farAge_deriv h.2
  dy1 h := farAge_deriv2 h.2
  down {s d} h := by
    have d1 : HasDerivAt (fun s : ℝ => 1 + s * d) d s := by simpa using ((hasDerivAt_id s).mul_const d).const_add 1
    exact (d1.log h.2.ne').neg
  down1 {s d} h := (far_own_deriv h.2).neg.congr_deriv (neg_neg _)
  later {s d e} h hde := by
    have := mul_le_mul_of_nonneg_left hde.le h.1
    exact ⟨⟨h.1, by linarith [h.2]⟩, farAge_lt h.1 h.2 hde⟩
  between h1 h2 hs := ⟨h1.1.trans hs.1, far_between h1.2 h2.2 hs⟩

lemma near_v (q : ℝ) : HasDerivAt (fun q : ℝ => exp (-q)) (-exp (-q)) q := by simpa using (hasDerivAt_id q).neg.exp

lemma nearAge_deriv {q d : ℝ} (h : 0 < d + exp (-q)) : HasDerivAt (fun q => nearAge q d) (-nearShare q d) q := by
  refine (((near_v q).const_add d).log h.ne').congr_deriv ?_
  unfold nearShare; ring

lemma nearShare_deriv {q d : ℝ} (h : 0 < d + exp (-q)) : HasDerivAt (fun q => nearShare q d) (-(nearShare q d * (1 - nearShare q d))) q := by
  refine ((near_v q).div ((near_v q).const_add d) h.ne').congr_deriv ?_
  have := h.ne'
  unfold nearShare; field_simp; ring

/-- The near chart, with `q` in the place of `s`. -/
noncomputable def nearAges : ChartAges where
  ahead q d := 0 < d + exp (-q)
  y := nearAge
  y1 q d := -nearShare q d
  y2 q d := nearShare q d * (1 - nearShare q d)
  own q d := -nearAge q d
  own1 q d := nearShare q d
  own2 q d := -(nearShare q d * (1 - nearShare q d))
  dy h := nearAge_deriv h
  dy1 h := (nearShare_deriv h).neg.congr_deriv (neg_neg _)
  down h := (nearAge_deriv h).neg.congr_deriv (neg_neg _)
  down1 h := nearShare_deriv h
  later h hde := ⟨by linarith, nearAge_lt h hde⟩
  between {lo hi s d} h1 h2 hs := by
    have : exp (-hi) ≤ exp (-s) := exp_le_exp.mpr (by linarith [hs.2])
    linarith

/-! ### Their ranges on a cell -/

lemma mem_ends_of_anti {f f' : ℝ → ℝ} {lo hi s : ℝ} (hs : s ∈ Icc lo hi) (d : ∀ s ∈ Icc lo hi, HasDerivAt f (f' s) s) (neg : ∀ s ∈ Icc lo hi, f' s ≤ 0) :
    f s ∈ Icc (f hi) (f lo) := by
  have hm : AntitoneOn f (Icc lo hi) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc lo hi) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => ?_) fun x hx => ?_
    · exact (d x (interior_subset hx)).differentiableAt.differentiableWithinAt
    · rw [(d x (interior_subset hx)).deriv]; exact neg x (interior_subset hx)
  have hl : lo ≤ hi := hs.1.trans hs.2
  exact ⟨hm hs (right_mem_Icc.mpr hl) hs.2, hm (left_mem_Icc.mpr hl) hs hs.1⟩

lemma mem_ends_of_mono {f f' : ℝ → ℝ} {lo hi s : ℝ} (hs : s ∈ Icc lo hi) (d : ∀ s ∈ Icc lo hi, HasDerivAt f (f' s) s) (pos : ∀ s ∈ Icc lo hi, 0 ≤ f' s) :
    f s ∈ Icc (f lo) (f hi) := by
  have := mem_ends_of_anti (f := fun s => -f s) (f' := fun s => -f' s) hs (fun s hs => (d s hs).neg) fun s hs => neg_nonpos.mpr (pos s hs)
  exact ⟨neg_le_neg_iff.mp this.2, neg_le_neg_iff.mp this.1⟩

section FarRange

variable {lo hi s d e : ℝ} (h1 : 0 < 1 + lo * d) (h2 : 0 < 1 + hi * d) (hs : s ∈ Icc lo hi)
include h1 h2 hs

/-- `y` falls in `s`. -/
lemma farAge_range : farAge s d ∈ Icc (farAge hi d) (farAge lo d) := by
  refine mem_ends_of_anti hs (fun s hs => farAge_deriv (far_between h1 h2 hs)) fun s hs => ?_
  have := rayMean_pos (t := s * d) (by linarith [far_between h1 h2 hs]) 1
  have := sq_nonneg d
  nlinarith

/-- Its derivative rises for the ages after `x1` and falls for those before. -/
lemma farAge1_range : farAge1 s d ∈ uIcc (farAge1 lo d) (farAge1 hi d) := by
  have k : ∀ s ∈ Icc lo hi, 0 < rayMean 2 (s * d) := fun s hs => rayMean_pos (by linarith [far_between h1 h2 hs]) 2
  rcases le_or_gt 0 d with h | h
  · refine Icc_subset_uIcc (mem_ends_of_mono (f := fun s => farAge1 s d) (f' := fun s => farAge2 s d) hs (fun s hs => farAge_deriv2 (far_between h1 h2 hs)) fun s hs => ?_)
    exact mul_nonneg (mul_nonneg zero_le_two (pow_nonneg h 3)) (k s hs).le
  · refine Icc_subset_uIcc' (mem_ends_of_anti (f := fun s => farAge1 s d) (f' := fun s => farAge2 s d) hs (fun s hs => farAge_deriv2 (far_between h1 h2 hs)) fun s hs => ?_)
    have h3 : d ^ 3 ≤ 0 := by have := mul_nonneg_of_nonpos_of_nonpos h.le h.le; nlinarith
    exact mul_nonpos_of_nonpos_of_nonneg (by linarith) (k s hs).le

/-- And its second derivative falls. -/
lemma farAge2_range : farAge2 s d ∈ Icc (farAge2 hi d) (farAge2 lo d) := by
  refine mem_ends_of_anti (f := fun s => farAge2 s d) (f' := fun s => -(6 * d ^ 4 * rayMean 3 (s * d))) hs (fun s hs => ?_) fun s hs => ?_
  · have d1 : HasDerivAt (fun s : ℝ => s * d) d s := by simpa using (hasDerivAt_id s).mul_const d
    have h := far_between h1 h2 hs
    refine (((rayMean_deriv (t := s * d) (by linarith) 2).comp s d1).const_mul (2 * d ^ 3)).congr_deriv ?_
    push_cast; ring
  · have := rayMean_pos (t := s * d) (by linarith [far_between h1 h2 hs]) 3
    have h4 : 0 ≤ d ^ 4 := by positivity
    exact neg_nonpos.mpr (mul_nonneg (mul_nonneg (by norm_num) h4) this.le)

/-- `d / (1 + s d)` falls in `s`. -/
lemma farOwn_range : d / (1 + s * d) ∈ Icc (d / (1 + hi * d)) (d / (1 + lo * d)) := by
  refine mem_ends_of_anti (f := fun s => d / (1 + s * d)) hs (fun s hs => far_own_deriv (far_between h1 h2 hs)) fun s _ => ?_
  have := sq_nonneg (d / (1 + s * d)); simp only [neg_nonpos]; exact this

end FarRange

section NearRange

variable {lo hi q d : ℝ} (h1 : 0 < d + exp (-lo)) (h2 : 0 < d + exp (-hi)) (hq : q ∈ Icc lo hi)

lemma nearShare_pos (h : 0 < d + exp (-q)) : 0 < nearShare q d := div_pos (exp_pos _) h

lemma nearShare_rest (h : 0 < d + exp (-q)) : 1 - nearShare q d = d / (d + exp (-q)) := by
  have := h.ne'
  unfold nearShare; field_simp; ring

include h1 h2 hq

lemma nearAge_range : nearAge q d ∈ Icc (nearAge hi d) (nearAge lo d) :=
  mem_ends_of_anti (f := fun q => nearAge q d) (f' := fun q => -nearShare q d) hq (fun _ hs => nearAge_deriv (nearAges.between h1 h2 hs)) fun _ hs => neg_nonpos.mpr
      (nearShare_pos (nearAges.between h1 h2 hs)).le

lemma nearShare_range : nearShare q d ∈ uIcc (nearShare lo d) (nearShare hi d) := by
  have ah : ∀ q ∈ Icc lo hi, 0 < d + exp (-q) := fun q hs => nearAges.between h1 h2 hs
  rcases le_or_gt 0 d with h | h
  · refine Icc_subset_uIcc' (mem_ends_of_anti (f := fun q => nearShare q d) (f' := fun q => -(nearShare q d * (1 - nearShare q d))) hq
      (fun q hs => nearShare_deriv (ah q hs)) fun q hs => ?_)
    rw [nearShare_rest (ah q hs)]
    exact neg_nonpos.mpr (mul_nonneg (nearShare_pos (ah q hs)).le (div_nonneg h (ah q hs).le))
  · refine Icc_subset_uIcc (mem_ends_of_mono (f := fun q => nearShare q d) (f' := fun q => -(nearShare q d * (1 - nearShare q d))) hq
      (fun q hs => nearShare_deriv (ah q hs)) fun q hs => ?_)
    rw [nearShare_rest (ah q hs)]
    exact neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos (nearShare_pos (ah q hs)).le (div_nonpos_of_nonpos_of_nonneg h.le (ah q hs).le))

end NearRange

/-- `r (1 - r)` is no lower than at the ends of the range of `r`, at most a quarter, and no higher than at the ends if a half is not between them. -/
lemma bow_range {r u v : ℝ} (h : r ∈ uIcc u v) :
    min (u * (1 - u)) (v * (1 - v)) ≤ r * (1 - r) ∧ r * (1 - r) ≤ 1 / 4 ∧ (max u v ≤ 1 / 2 ∨ 1 / 2 ≤ min u v → r * (1 - r) ≤ max (u * (1 - u)) (v * (1 - v))) := by
  wlog huv : u ≤ v generalizing u v
  · rw [min_comm, max_comm (u * _), max_comm u, min_comm u]
    exact this (by rwa [uIcc_comm]) (le_of_not_ge huv)
  rw [uIcc_of_le huv] at h
  obtain ⟨h1, h2⟩ := h
  rw [max_eq_right huv, min_eq_left huv]
  refine ⟨?_, by nlinarith [sq_nonneg (r - 1 / 2)], ?_⟩
  · rcases le_or_gt (u + r) 1 with h | h
    · exact (min_le_left _ _).trans (by nlinarith)
    · exact (min_le_right _ _).trans (by nlinarith)
  · rintro (h | h)
    · exact le_max_of_le_right (by nlinarith)
    · exact le_max_of_le_left (by nlinarith)

/-- `-r (1 - 2 r)` is at least `-1 / 8`. -/
lemma bent_least (r : ℝ) : -(1 / 8) ≤ -(r * (1 - 2 * r)) := by nlinarith [sq_nonneg (r - 1 / 4)]

/-! ### The way between two ages -/

/-- Two functions of an age whose derivatives are in the ratio `c`: so are their differences, for a `c` between. -/
lemma ratio_between {f g f' g' : ℝ → ℝ} {d e : ℝ} (hde : d < e) (hf : ∀ x ∈ Icc d e, HasDerivAt f (f' x) x) (hg : ∀ x ∈ Icc d e, HasDerivAt g (g' x) x)
    (pos : ∀ x ∈ Icc d e, 0 < g' x) : ∃ x ∈ Icc d e, f e - f d = (g e - g d) * (f' x / g' x) := by
  obtain ⟨x, hx, h⟩ := exists_ratio_hasDerivAt_eq_ratio_slope f f' hde (fun x hx => (hf x hx).continuousAt.continuousWithinAt) (fun x hx => hf x (Ioo_subset_Icc_self hx))
    g g' (fun x hx => (hg x hx).continuousAt.continuousWithinAt) (fun x hx => hg x (Ioo_subset_Icc_self hx))
  have hx' := Ioo_subset_Icc_self hx
  refine ⟨x, hx', ?_⟩
  have := (pos x hx').ne'
  field_simp; linarith

section FarWay

variable {s d e : ℝ} (hs : 0 ≤ s) (h : 0 < 1 + s * d) (hde : d < e)
include hs h hde

omit hde in
lemma far_after {x : ℝ} (hx : x ∈ Icc d e) : 0 < 1 + s * x := by have := mul_le_mul_of_nonneg_left hx.1 hs; linarith

omit hs h hde in
lemma farAge_age {x : ℝ} (h : 0 < 1 + s * x) : HasDerivAt (fun x => farAge s x) (1 / (1 + s * x)) x := by
  have c : ContinuousAt (fun x : ℝ => 1 + s * x) x := by fun_prop
  have ev : (fun x => farAge s x) =ᶠ[𝓝 x] fun x => x * rayMean 0 (s * x) := by
    filter_upwards [c.eventually (lt_mem_nhds h)] with x hx using farAge_mean hx
  have d1 : HasDerivAt (fun x : ℝ => s * x) s x := by simpa using (hasDerivAt_id x).const_mul s
  refine ((hasDerivAt_id x).mul ((rayMean_deriv (t := s * x) (by linarith) 0).comp x d1) |>.congr_of_eventuallyEq ev).congr_deriv ?_
  have k := rayMean_next (t := s * x) (by linarith) 0
  simp only [id, Function.comp_apply, zero_add, Nat.cast_one, one_mul, pow_one] at k ⊢
  rw [← k]; ring

omit hs h hde in
lemma farAge1_age {x : ℝ} (h : 0 < 1 + s * x) : HasDerivAt (fun x => farAge1 s x) (-(x / (1 + s * x) ^ 2)) x := by
  have d1 : HasDerivAt (fun x : ℝ => s * x) s x := by simpa using (hasDerivAt_id x).const_mul s
  refine (((hasDerivAt_pow 2 x).mul ((rayMean_deriv (t := s * x) (by linarith) 1).comp x d1)).neg).congr_deriv ?_
  have k := rayMean_next (t := s * x) (by linarith) 1
  simp only [Function.comp_apply, Nat.reduceAdd, Nat.cast_ofNat, Nat.add_one_sub_one, pow_one] at k ⊢
  rw [div_eq_mul_one_div x, ← k]; ring

omit hs h hde in
lemma farAge2_age {x : ℝ} (h : 0 < 1 + s * x) : HasDerivAt (fun x => farAge2 s x) (2 * x ^ 2 / (1 + s * x) ^ 3) x := by
  have d1 : HasDerivAt (fun x : ℝ => s * x) s x := by simpa using (hasDerivAt_id x).const_mul s
  refine (((hasDerivAt_pow 3 x).const_mul 2).mul ((rayMean_deriv (t := s * x) (by linarith) 2).comp x d1)).congr_deriv ?_
  have k := rayMean_next (t := s * x) (by linarith) 2
  simp only [Function.comp_apply, Nat.reduceAdd, Nat.cast_ofNat, Nat.add_one_sub_one] at k ⊢
  rw [div_eq_mul_one_div (2 * x ^ 2), ← k]; ring

/-- The way itself, from the earlier age. -/
lemma farWay_is : farAge s e - farAge s d = (e - d) / (1 + s * d) * rayMean 0 (s * ((e - d) / (1 + s * d))) := by
  have h' := far_after hs h (right_mem_Icc.mpr hde.le)
  have hw : 0 < 1 + s * ((e - d) / (1 + s * d)) := by
    have : 0 ≤ s * ((e - d) / (1 + s * d)) := mul_nonneg hs (div_nonneg (by linarith) h.le)
    linarith
  rw [← farAge_mean hw]
  unfold farAge
  split_ifs with h0
  · subst h0; simp
  · have e1 : 1 + s * ((e - d) / (1 + s * d)) = (1 + s * e) / (1 + s * d) := by have := h.ne'; field_simp; ring
    rw [e1, log_div h'.ne' h.ne']; ring

/-- The first derivative of the way is the way times `-c`, for `c = x / (1 + s x)` at an age `x` between the two. -/
lemma farWay1_is : ∃ x ∈ Icc d e, farAge1 s e - farAge1 s d = (farAge s e - farAge s d) * -(x / (1 + s * x)) := by
  obtain ⟨x, hx, k⟩ := ratio_between hde (fun x hx => farAge1_age (far_after hs h hx)) (fun x hx => farAge_age (far_after hs h hx))
    fun x hx => one_div_pos.mpr (far_after hs h hx)
  refine ⟨x, hx, k.trans ?_⟩
  have := (far_after hs h hx).ne'
  congr 1; field_simp

/-- And the second is the way times `2 c^2`. -/
lemma farWay2_is : ∃ x ∈ Icc d e, farAge2 s e - farAge2 s d = (farAge s e - farAge s d) * (2 * (x / (1 + s * x)) ^ 2) := by
  obtain ⟨x, hx, k⟩ := ratio_between hde (fun x hx => farAge2_age (far_after hs h hx)) (fun x hx => farAge_age (far_after hs h hx))
    fun x hx => one_div_pos.mpr (far_after hs h hx)
  refine ⟨x, hx, k.trans ?_⟩
  have := (far_after hs h hx).ne'
  congr 1; field_simp

end FarWay

/-- `c = x / (1 + s x)` over a cell and over the ages between two: it rises with the age and falls in `s`. -/
lemma farOwn_corner {lo hi s d e x : ℝ} (h0 : 0 ≤ lo) (h1 : 0 < 1 + hi * d) (hs : s ∈ Icc lo hi) (hx : x ∈ Icc d e) :
    x / (1 + s * x) ∈ Icc (d / (1 + hi * d)) (e / (1 + lo * e)) := by
  have hs0 : 0 ≤ s := h0.trans hs.1
  have a1 : ∀ {t : ℝ}, 0 ≤ t → t ≤ hi → 0 < 1 + t * d := fun {t} ht hth => by
    rcases le_or_gt 0 d with h | h
    · positivity
    · have := mul_le_mul_of_nonpos_right hth h.le; linarith
  have rise : ∀ {t u v : ℝ}, 0 ≤ t → 0 < 1 + t * u → u ≤ v → u / (1 + t * u) ≤ v / (1 + t * v) := fun {t u v} ht hu huv => by
    have hv : 0 < 1 + t * v := by have := mul_le_mul_of_nonneg_left huv ht; linarith
    rw [div_le_div_iff₀ hu hv]; nlinarith
  have hd := a1 h0 (hs.1.trans hs.2)
  have hx1 := far_between (d := d) hd h1 hs
  have e1 := rise hs0 hx1 hx.1
  have hde : d ≤ e := hx.1.trans hx.2
  have hxs : 0 < 1 + s * x := by have := mul_le_mul_of_nonneg_left hx.1 hs0; linarith
  have e2 := rise hs0 hxs hx.2
  have he : ∀ {t : ℝ}, 0 ≤ t → 0 < 1 + t * d → 0 < 1 + t * e := fun {t} ht h => by have := mul_le_mul_of_nonneg_left hde ht; linarith
  exact ⟨(farOwn_range hd h1 hs).1.trans e1, e2.trans (farOwn_range (he h0 hd) (he (h0.trans (hs.1.trans hs.2)) h1) hs).2⟩

/-- For two ages from `x1` on the way falls in `s`. -/
lemma farWay_range {lo hi s d e : ℝ} (h0 : 0 ≤ lo) (hd : 0 ≤ d) (hde : d < e) (hs : s ∈ Icc lo hi) :
    farAge s e - farAge s d ∈ Icc (farAge hi e - farAge hi d) (farAge lo e - farAge lo d) := by
  have pos : ∀ {s x : ℝ}, s ∈ Icc lo hi → 0 ≤ x → 0 < 1 + s * x := fun {s x} hs hx => by have := mul_nonneg (h0.trans hs.1) hx; linarith
  refine mem_ends_of_anti (f := fun s => farAge s e - farAge s d) hs (fun s hs => (farAge_deriv (pos hs (hd.trans hde.le))).sub (farAge_deriv (pos hs hd))) fun s hs => ?_
  obtain ⟨x, hx, k⟩ := farWay1_is (h0.trans hs.1) (pos hs hd) hde
  change farAge1 s e - farAge1 s d ≤ 0
  rw [k]
  have hw := farAge_lt (h0.trans hs.1) (pos hs hd) hde
  refine mul_nonpos_of_nonneg_of_nonpos (by linarith) (neg_nonpos.mpr (div_nonneg (hd.trans hx.1) (pos hs (hd.trans hx.1)).le))

section NearWay

variable {q d e : ℝ} (h : 0 < d + exp (-q)) (hde : d < e)

lemma nearAge_age {x : ℝ} (h : 0 < x + exp (-q)) : HasDerivAt (fun x => nearAge q x) (1 / (x + exp (-q))) x :=
  ((hasDerivAt_id x).add_const (exp (-q))).log h.ne'

lemma nearShare_age {x : ℝ} (h : 0 < x + exp (-q)) : HasDerivAt (fun x => nearShare q x) (-(nearShare q x / (x + exp (-q)))) x := by
  refine ((hasDerivAt_const x (exp (-q))).div ((hasDerivAt_id x).add_const (exp (-q))) h.ne').congr_deriv ?_
  have := h.ne'
  unfold nearShare; simp only [id]; field_simp; ring

include h hde

/-- The way itself, from the earlier age. -/
lemma nearWay_is : nearAge q e - nearAge q d = log (1 + (e - d) / (d + exp (-q))) := by
  have h' : 0 < e + exp (-q) := by linarith
  unfold nearAge
  rw [← log_div h'.ne' h.ne']; congr 1
  have := h.ne'
  field_simp; ring

/-- The first derivative of the way is the way times `r = v / (x + v)` at an age `x` between the two. -/
lemma nearWay1_is : ∃ x ∈ Icc d e, -nearShare q e - -nearShare q d = (nearAge q e - nearAge q d) * nearShare q x := by
  have ah : ∀ x ∈ Icc d e, 0 < x + exp (-q) := fun x hx => by linarith [hx.1]
  obtain ⟨x, hx, k⟩ := ratio_between hde (fun x hx => (nearShare_age (ah x hx)).neg) (fun x hx => nearAge_age (ah x hx)) fun x hx => one_div_pos.mpr (ah x hx)
  refine ⟨x, hx, k.trans ?_⟩
  have := (ah x hx).ne'
  congr 1; field_simp

/-- And the second is the way times `-r (1 - 2 r)`. -/
lemma nearWay2_is : ∃ x ∈ Icc d e, nearShare q e * (1 - nearShare q e) - nearShare q d * (1 - nearShare q d) =
    (nearAge q e - nearAge q d) * -(nearShare q x * (1 - 2 * nearShare q x)) := by
  have ah : ∀ x ∈ Icc d e, 0 < x + exp (-q) := fun x hx => by linarith [hx.1]
  obtain ⟨x, hx, k⟩ := ratio_between hde (fun x hx => (nearShare_age (ah x hx)).mul ((nearShare_age (ah x hx)).const_sub 1)) (fun x hx => nearAge_age (ah x hx))
    fun x hx => one_div_pos.mpr (ah x hx)
  refine ⟨x, hx, k.trans ?_⟩
  have := (ah x hx).ne'
  congr 1; field_simp; ring

end NearWay

/-- `r` over a cell and over the ages between two. -/
lemma nearShare_corner {lo hi q d e x : ℝ} (h1 : 0 < d + exp (-hi)) (hq : q ∈ Icc lo hi) (hx : x ∈ Icc d e) :
    nearShare q x ∈ Icc (min (nearShare lo e) (nearShare hi e)) (max (nearShare lo d) (nearShare hi d)) := by
  have hl : exp (-hi) ≤ exp (-lo) := exp_le_exp.mpr (by linarith [hq.1, hq.2])
  have hq' : exp (-hi) ≤ exp (-q) := exp_le_exp.mpr (by linarith [hq.2])
  have hde : d ≤ e := hx.1.trans hx.2
  have falls : ∀ {u v : ℝ}, 0 < u + exp (-q) → u ≤ v → nearShare q v ≤ nearShare q u := fun {u v} hu huv =>
    div_le_div_of_nonneg_left (exp_pos _).le hu (by linarith)
  have e1 := nearShare_range (d := e) (by linarith) (by linarith) hq
  have e2 := nearShare_range (d := d) (by linarith) h1 hq
  exact ⟨e1.1.trans (falls (by linarith [hx.1]) hx.2), (falls (by linarith) hx.1).trans e2.2⟩

/-- In the near chart the way rises. -/
lemma nearWay_range {lo hi q d e : ℝ} (h1 : 0 < d + exp (-hi)) (hde : d < e) (hq : q ∈ Icc lo hi) :
    nearAge q e - nearAge q d ∈ Icc (nearAge lo e - nearAge lo d) (nearAge hi e - nearAge hi d) := by
  have ah : ∀ {q x : ℝ}, q ∈ Icc lo hi → d ≤ x → 0 < x + exp (-q) := fun {q x} hq hx => by
    have : exp (-hi) ≤ exp (-q) := exp_le_exp.mpr (by linarith [hq.2])
    linarith
  refine mem_ends_of_mono (f := fun q => nearAge q e - nearAge q d) hq (fun q hq => (nearAge_deriv (ah hq hde.le)).sub (nearAge_deriv (ah hq le_rfl))) fun q hq => ?_
  obtain ⟨x, hx, k⟩ := nearWay1_is (ah hq le_rfl) hde
  rw [k]
  exact mul_nonneg (by linarith [nearAge_lt (ah hq le_rfl) hde]) (nearShare_pos (ah hq hx.1)).le

/-! ## The slopes of the logs of the chances -/

/-- `D / (e^D - 1)`: the slope of `log (1 - e^(-D))` in `log D`. -/
noncomputable def smallHazard (D : ℝ) : ℝ := D / (exp D - 1)

/-- `D / (1 - e^(-D))`, which is `D` more. -/
noncomputable def largeHazard (D : ℝ) : ℝ := D / (1 - exp (-D))

/-- `1 / (e^w - 1)`: the cumulative hazard up to the earlier of two ages, over that between them. -/
noncomputable def wayShare (w : ℝ) : ℝ := 1 / (exp w - 1)

lemma exp_more {D : ℝ} (h : 0 < D) : 0 < exp D - 1 := by linarith [add_one_lt_exp h.ne']

lemma exp_less {D : ℝ} (h : 0 < D) : 0 < 1 - exp (-D) := by have := exp_lt_one_iff.mpr (neg_lt_zero.mpr h); linarith

lemma large_is {D : ℝ} (h : 0 < D) : largeHazard D = smallHazard D + D := by
  have h1 := (exp_more h).ne'
  have h2 := (exp_less h).ne'
  have h3 : exp (-D) * exp D = 1 := by rw [← exp_add]; simp
  unfold largeHazard smallHazard
  field_simp
  linear_combination h3

lemma small_pos {D : ℝ} (h : 0 < D) : 0 < smallHazard D := div_pos h (exp_more h)

lemma small_lt {D : ℝ} (h : 0 < D) : smallHazard D < 1 := by
  unfold smallHazard; rw [div_lt_one (exp_more h)]; linarith [add_one_lt_exp h.ne']

lemma large_gt {D : ℝ} (h : 0 < D) : 1 < largeHazard D := by
  unfold largeHazard; rw [one_lt_div (exp_less h)]; linarith [add_one_lt_exp (neg_ne_zero.mpr h.ne')]

lemma exp_chord {c D E : ℝ} (h0 : 0 < E) (h1 : 0 ≤ D) (h : D ≤ E) : E * exp (c * D) ≤ E - D + D * exp (c * E) := by
  have k := convexOn_exp.2 (mem_univ 0) (mem_univ (c * E)) (sub_nonneg.mpr ((div_le_one h0).mpr h)) (by positivity : 0 ≤ D / E) (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one] at k
  rw [show D / E * (c * E) = c * D by field_simp] at k
  have k2 := mul_le_mul_of_nonneg_left k h0.le
  have e : E * (1 - D / E + D / E * exp (c * E)) = E - D + D * exp (c * E) := by field_simp
  linarith

/-- It falls as `D` rises. -/
lemma small_anti {D E : ℝ} (h : 0 < D) (hDE : D ≤ E) : smallHazard E ≤ smallHazard D := by
  have hE := h.trans_le hDE
  unfold smallHazard
  rw [div_le_div_iff₀ (exp_more hE) (exp_more h)]
  have := exp_chord (c := 1) hE h.le hDE
  simp only [one_mul] at this; linarith

/-- And this one rises. -/
lemma large_mono {D E : ℝ} (h : 0 < D) (hDE : D ≤ E) : largeHazard D ≤ largeHazard E := by
  have hE := h.trans_le hDE
  unfold largeHazard
  rw [div_le_div_iff₀ (exp_less h) (exp_less hE)]
  have := exp_chord (c := -1) hE h.le hDE
  simp only [neg_mul, one_mul] at this; linarith

lemma way_pos {w : ℝ} (h : 0 < w) : 0 < wayShare w := one_div_pos.mpr (exp_more h)

lemma way_anti {w w' : ℝ} (h : 0 < w) (hw : w ≤ w') : wayShare w' ≤ wayShare w :=
  one_div_le_one_div_of_le (exp_more h) (by linarith [exp_le_exp.mpr hw])

lemma log_chance_deriv {D : ℝ} (h : 0 < D) : HasDerivAt (fun D => log (1 - exp (-D))) (smallHazard D / D) D := by
  have d1 : HasDerivAt (fun D : ℝ => 1 - exp (-D)) (exp (-D)) D := by simpa using ((hasDerivAt_id D).neg.exp).const_sub 1
  refine (d1.log (exp_less h).ne').congr_deriv ?_
  have h1 := (exp_more h).ne'
  have h2 := (exp_less h).ne'
  have h3 : exp (-D) * exp D = 1 := by rw [← exp_add]; simp
  have h4 := h.ne'
  unfold smallHazard
  field_simp
  linear_combination h3

lemma small_deriv {D : ℝ} (h : 0 < D) : HasDerivAt smallHazard (-(smallHazard D * (largeHazard D - 1)) / D) D := by
  have d1 : HasDerivAt (fun D : ℝ => exp D - 1) (exp D) D := (hasDerivAt_exp D).sub_const 1
  refine ((hasDerivAt_id D).div d1 (exp_more h).ne').congr_deriv ?_
  rw [large_is h]
  have h1 := (exp_more h).ne'
  have h4 := h.ne'
  unfold smallHazard
  simp only [id]
  field_simp
  ring

lemma way_deriv {w : ℝ} (h : 0 < w) : HasDerivAt wayShare (-(wayShare w * (1 + wayShare w))) w := by
  have d1 : HasDerivAt (fun D : ℝ => exp D - 1) (exp w) w := (hasDerivAt_exp w).sub_const 1
  refine ((hasDerivAt_const w (1:ℝ)).div d1 (exp_more h).ne').congr_deriv ?_
  have h1 := (exp_more h).ne'
  unfold wayShare
  field_simp
  ring

/-- With `x` and `z` those of the two ages, `D` is what the cumulative hazard adds between them. -/
lemma way_split {x z : ℝ} (h : x < z) : wayShare (z - x) * (exp z - exp x) = exp x := by
  have h1 := (exp_more (sub_pos.mpr h)).ne'
  have h2 : exp (z - x) * exp x = exp z := by rw [← exp_add]; ring_nf
  unfold wayShare
  field_simp
  linear_combination -h2

/-! ## The derivatives of a row's term, in any coordinates -/

section Calculus

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {Z X mz mx mw : E → ℝ} {dZ dX dmz dmx dmw : E →L[ℝ] ℝ} {p : E}

/-- The term of a unit found failed by an age. -/
lemma found_deriv (hZ : HasFDerivAt Z dZ p) : HasFDerivAt (fun q => log (1 - exp (-exp (Z q)))) (smallHazard (exp (Z p)) • dZ) p := by
  refine ((log_chance_deriv (exp_pos (Z p))).comp_hasFDerivAt p hZ.exp).congr_fderiv ?_
  rw [smul_smul]; congr 1
  have := (exp_pos (Z p)).ne'
  field_simp

lemma found_deriv2 (hZ : HasFDerivAt Z dZ p) (hm : HasFDerivAt mz dmz p) :
    HasFDerivAt (fun q => smallHazard (exp (Z q)) * mz q) (smallHazard (exp (Z p)) • dmz - (smallHazard (exp (Z p)) * (largeHazard (exp (Z p)) - 1) * mz p) • dZ) p := by
  refine (((small_deriv (exp_pos (Z p))).comp_hasFDerivAt p hZ.exp).mul hm).congr_fderiv ?_
  have := (exp_pos (Z p)).ne'
  refine ContinuousLinearMap.ext fun ξ => ?_
  simp only [add_apply, sub_apply, smul_apply, smul_eq_mul, Function.comp_apply]
  field_simp; ring

/-- What the cumulative hazard adds between two ages. -/
lemma between_deriv (hZ : HasFDerivAt Z dZ p) (hX : HasFDerivAt X dX p) (h : X p < Z p) :
    HasFDerivAt (fun q => exp (Z q) - exp (X q)) ((exp (Z p) - exp (X p)) • (dZ + wayShare (Z p - X p) • (dZ - dX))) p := by
  refine (hZ.exp.sub hX.exp).congr_fderiv ?_
  have := way_split h
  refine ContinuousLinearMap.ext fun ξ => ?_
  simp only [add_apply, sub_apply, smul_apply, smul_eq_mul]
  linear_combination -(dZ ξ - dX ξ) * this

/-- The term of a unit found failed between two ages, `x` at the earlier and `z` at the later. -/
lemma pair_deriv (hZ : HasFDerivAt Z dZ p) (hX : HasFDerivAt X dX p) (h : X p < Z p) :
    HasFDerivAt (fun q => log (exp (-exp (X q)) - exp (-exp (Z q))))
      (smallHazard (exp (Z p) - exp (X p)) • (dZ + wayShare (Z p - X p) • (dZ - dX)) - exp (X p) • dX) p := by
  have hD : 0 < exp (Z p) - exp (X p) := sub_pos.mpr (exp_lt_exp.mpr h)
  have ev : (fun q => log (exp (-exp (X q)) - exp (-exp (Z q)))) =ᶠ[𝓝 p] fun q => -exp (X q) + log (1 - exp (-(exp (Z q) - exp (X q)))) := by
    filter_upwards [(hZ.continuousAt.sub hX.continuousAt).eventually (lt_mem_nhds (sub_pos.mpr h))] with q hq
    have hq : X q < Z q := sub_pos.mp hq
    have hD : 0 < exp (Z q) - exp (X q) := sub_pos.mpr (exp_lt_exp.mpr hq)
    have e : exp (-exp (X q)) - exp (-exp (Z q)) = exp (-exp (X q)) * (1 - exp (-(exp (Z q) - exp (X q)))) := by
      rw [mul_sub, ← exp_add]; ring_nf
    rw [e, log_mul (exp_ne_zero _) (exp_less hD).ne', log_exp]
  refine ((hX.exp.neg.add ((log_chance_deriv hD).comp_hasFDerivAt p (between_deriv hZ hX h))).congr_of_eventuallyEq ev).congr_fderiv ?_
  have := hD.ne'
  refine ContinuousLinearMap.ext fun ξ => ?_
  simp only [add_apply, sub_apply, smul_apply, neg_apply, smul_eq_mul]
  field_simp; ring

lemma pair_deriv2 (hZ : HasFDerivAt Z dZ p) (hX : HasFDerivAt X dX p) (h : X p < Z p) (hz : HasFDerivAt mz dmz p) (hw : HasFDerivAt mw dmw p) (hx : HasFDerivAt mx dmx p) :
    HasFDerivAt (fun q => smallHazard (exp (Z q) - exp (X q)) * (mz q + wayShare (Z q - X q) * mw q) - exp (X q) * mx q)
      (smallHazard (exp (Z p) - exp (X p)) • (dmz + wayShare (Z p - X p) • dmw) - exp (X p) • dmx -
        ((exp (X p) * mx p) • dX + (smallHazard (exp (Z p) - exp (X p)) * (largeHazard (exp (Z p) - exp (X p)) - 1) * (mz p + wayShare (Z p - X p) * mw p)) •
          (dZ + wayShare (Z p - X p) • (dZ - dX)) + (wayShare (Z p - X p) * (1 + wayShare (Z p - X p)) * smallHazard (exp (Z p) - exp (X p)) * mw p) • (dZ - dX))) p := by
  have hD : 0 < exp (Z p) - exp (X p) := sub_pos.mpr (exp_lt_exp.mpr h)
  have d1 := (small_deriv hD).comp_hasFDerivAt p (between_deriv hZ hX h)
  have d2 := (way_deriv (sub_pos.mpr h)).comp_hasFDerivAt p (hZ.sub hX)
  refine ((d1.mul (hz.add (d2.mul hw))).sub (hX.exp.mul hx)).congr_fderiv ?_
  have := hD.ne'
  refine ContinuousLinearMap.ext fun ξ => ?_
  simp only [add_apply, sub_apply, smul_apply, smul_eq_mul, Function.comp_apply, Pi.add_apply, Pi.sub_apply, Pi.mul_apply]
  field_simp; ring

end Calculus

/-! ## The parts of the log-likelihood in a chart -/

/-- What a row adds is a sum of parts of four kinds, each at one age or two after `x1`. An entry is a part `running` with the count below 0. -/
inductive RowPart where
  | failedAt (d : ℝ)
  | running (d : ℝ)
  | failedBy (d : ℝ)
  | failedBetween (d e : ℝ)

/-- The offset is before all its ages, and two ages are in order. -/
def RowPart.Ahead (C : ChartAges) (s : ℝ) : RowPart → Prop
  | .failedAt d | .running d | .failedBy d => C.ahead s d
  | .failedBetween d e => C.ahead s d ∧ d < e

/-- What it adds for one unit at `q = (s, a, b)`. -/
noncomputable def RowPart.value (C : ChartAges) (q : ℝ × ℝ × ℝ) : RowPart → ℝ
  | .failedAt d => q.2.1 + log q.2.2 + q.2.2 * C.y q.1 d + C.own q.1 d - exp (q.2.1 + q.2.2 * C.y q.1 d)
  | .running d => -exp (q.2.1 + q.2.2 * C.y q.1 d)
  | .failedBy d => log (1 - exp (-exp (q.2.1 + q.2.2 * C.y q.1 d)))
  | .failedBetween d e => log (exp (-exp (q.2.1 + q.2.2 * C.y q.1 d)) - exp (-exp (q.2.1 + q.2.2 * C.y q.1 e)))

/-- The numbers of a part of which its slopes are made: `y` at its age (the later one) with two derivatives in the chart's coordinate, the way to it from the earlier one, `w`,
and `y` at the earlier one, `x`, each with two; and `p`, `P`, `k`, `u` of the page. For the parts with one age `w`, `x`, `k`, `u` are 0, `p` is the slope of the term in `z` and
`p P` is not used: `A` is minus its second derivative. -/
structure RowNumbers where
  (y y1 y2 w w1 w2 x x1 x2 p k u A : ℝ)

/-- The slope of the term where `z`, `w` and the earlier `z` move by `z`, `w`, `x`. -/
def RowNumbers.slope (v : RowNumbers) (z w x : ℝ) : ℝ := v.p * (z + v.k * w) - v.u * x

/-- Minus its second derivative in two such directions. -/
def RowNumbers.bent (v : RowNumbers) (z w x z' w' x' : ℝ) : ℝ :=
  v.u * (x * x') + v.A * ((z + v.k * w) * (z' + v.k * w')) + v.k * (1 + v.k) * v.p * (w * w')

/-- How `c a + b y` moves in the direction `ξ` of `(s, a, b)`. -/
def goes (c b y y1 : ℝ) (ξ : ℝ × ℝ × ℝ) : ℝ := c * ξ.2.1 + ξ.2.2 * y + ξ.1 * (b * y1)

/-- And its second derivative in two directions. -/
def goes2 (b y1 y2 : ℝ) (ξ η : ℝ × ℝ × ℝ) : ℝ := (ξ.2.2 * η.1 + η.2.2 * ξ.1) * y1 + ξ.1 * η.1 * (b * y2)

/-- The slope of the term in the direction `ξ`, from the numbers. -/
def RowNumbers.first (v : RowNumbers) (b : ℝ) (ξ : ℝ × ℝ × ℝ) : ℝ := v.slope (goes 1 b v.y v.y1 ξ) (goes 0 b v.w v.w1 ξ) (goes 1 b v.x v.x1 ξ)

/-- Its second derivative in the directions `ξ` and `η`. -/
def RowNumbers.second (v : RowNumbers) (b : ℝ) (ξ η : ℝ × ℝ × ℝ) : ℝ :=
  v.slope (goes2 b v.y1 v.y2 ξ η) (goes2 b v.w1 v.w2 ξ η) (goes2 b v.x1 v.x2 ξ η) -
    v.bent (goes 1 b v.y v.y1 ξ) (goes 0 b v.w v.w1 ξ) (goes 1 b v.x v.x1 ξ) (goes 1 b v.y v.y1 η) (goes 0 b v.w v.w1 η) (goes 1 b v.x v.x1 η)

/-- The numbers of a part at `q = (s, a, b)`. -/
noncomputable def RowPart.numbers (C : ChartAges) (q : ℝ × ℝ × ℝ) : RowPart → RowNumbers
  | .failedAt d => ⟨C.y q.1 d, C.y1 q.1 d, C.y2 q.1 d, 0, 0, 0, 0, 0, 0, 1 - exp (q.2.1 + q.2.2 * C.y q.1 d), 0, 0, exp (q.2.1 + q.2.2 * C.y q.1 d)⟩
  | .running d => ⟨C.y q.1 d, C.y1 q.1 d, C.y2 q.1 d, 0, 0, 0, 0, 0, 0, -exp (q.2.1 + q.2.2 * C.y q.1 d), 0, 0, exp (q.2.1 + q.2.2 * C.y q.1 d)⟩
  | .failedBy d => ⟨C.y q.1 d, C.y1 q.1 d, C.y2 q.1 d, 0, 0, 0, 0, 0, 0, smallHazard (exp (q.2.1 + q.2.2 * C.y q.1 d)), 0, 0,
      smallHazard (exp (q.2.1 + q.2.2 * C.y q.1 d)) * (largeHazard (exp (q.2.1 + q.2.2 * C.y q.1 d)) - 1)⟩
  | .failedBetween d e =>
      let D := exp (q.2.1 + q.2.2 * C.y q.1 e) - exp (q.2.1 + q.2.2 * C.y q.1 d)
      ⟨C.y q.1 e, C.y1 q.1 e, C.y2 q.1 e, C.y q.1 e - C.y q.1 d, C.y1 q.1 e - C.y1 q.1 d, C.y2 q.1 e - C.y2 q.1 d, C.y q.1 d, C.y1 q.1 d, C.y2 q.1 d,
        smallHazard D, wayShare (q.2.2 * (C.y q.1 e - C.y q.1 d)), exp (q.2.1 + q.2.2 * C.y q.1 d), smallHazard D * (largeHazard D - 1)⟩

/-- What a failure at a known age has beside: the slope of `log b` and of what the chart adds. -/
noncomputable def RowPart.own1 (C : ChartAges) (q ξ : ℝ × ℝ × ℝ) : RowPart → ℝ
  | .failedAt d => ξ.2.2 / q.2.2 + ξ.1 * C.own1 q.1 d
  | _ => 0

noncomputable def RowPart.own2 (C : ChartAges) (q ξ η : ℝ × ℝ × ℝ) : RowPart → ℝ
  | .failedAt d => ξ.1 * η.1 * C.own2 q.1 d - ξ.2.2 * η.2.2 / q.2.2 ^ 2
  | _ => 0

/-- `f` has at `p` the slope `φ ξ` in each direction `ξ` (it is differentiable there, in all three numbers at once). -/
def SlopesAt (f φ : ℝ × ℝ × ℝ → ℝ) (p : ℝ × ℝ × ℝ) : Prop := ∃ D : ℝ × ℝ × ℝ →L[ℝ] ℝ, (∀ ξ, D ξ = φ ξ) ∧ HasFDerivAt f D p

/-- The three coordinates. -/
noncomputable def atS : ℝ × ℝ × ℝ →L[ℝ] ℝ := ContinuousLinearMap.fst ℝ ℝ (ℝ × ℝ)
noncomputable def atA : ℝ × ℝ × ℝ →L[ℝ] ℝ := (ContinuousLinearMap.fst ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ))
noncomputable def atB : ℝ × ℝ × ℝ →L[ℝ] ℝ := (ContinuousLinearMap.snd ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ))

lemma atS_apply (ξ : ℝ × ℝ × ℝ) : atS ξ = ξ.1 := rfl
lemma atA_apply (ξ : ℝ × ℝ × ℝ) : atA ξ = ξ.2.1 := rfl
lemma atB_apply (ξ : ℝ × ℝ × ℝ) : atB ξ = ξ.2.2 := rfl

section Line

variable {p : ℝ × ℝ × ℝ} {y y1 : ℝ → ℝ} {y2 : ℝ}

/-- `z` as a function of `(s, a, b)`. -/
lemma line_deriv (h : HasDerivAt y (y1 p.1) p.1) : HasFDerivAt (fun q : ℝ × ℝ × ℝ => q.2.1 + q.2.2 * y q.1) (atA + p.2.2 • y1 p.1 • atS + y p.1 • atB) p := by
  have e := (atA.hasFDerivAt (x := p)).add ((atB.hasFDerivAt (x := p)).mul (h.comp_hasFDerivAt p (atS.hasFDerivAt (x := p))))
  refine e.congr_fderiv ?_
  refine ContinuousLinearMap.ext fun ξ => ?_
  simp only [add_apply, smul_apply, smul_eq_mul, Function.comp_apply, atS_apply, atA_apply, atB_apply]; ring

/-- How `z` goes in a direction `ξ`, as a function of `(s, a, b)`. -/
lemma goes_deriv (h : HasDerivAt y (y1 p.1) p.1) (h1 : HasDerivAt y1 y2 p.1) (c : ℝ) (ξ : ℝ × ℝ × ℝ) :
    HasFDerivAt (fun q : ℝ × ℝ × ℝ => goes c q.2.2 (y q.1) (y1 q.1) ξ) (ξ.2.2 • y1 p.1 • atS + ξ.1 • (p.2.2 • y2 • atS + y1 p.1 • atB)) p := by
  have e := (((h.comp_hasFDerivAt p (atS.hasFDerivAt (x := p))).const_mul ξ.2.2).const_add (c * ξ.2.1)).add
    (((atB.hasFDerivAt (x := p)).mul (h1.comp_hasFDerivAt p (atS.hasFDerivAt (x := p)))).const_mul ξ.1)
  refine e.congr_fderiv ?_
  refine ContinuousLinearMap.ext fun η => ?_
  simp only [add_apply, smul_apply, smul_eq_mul, Function.comp_apply, atS_apply, atB_apply]

end Line

section Parts

variable {C : ChartAges} {q : ℝ × ℝ × ℝ}

/-- The slope of a part in the direction `ξ`. -/
noncomputable def RowPart.first (C : ChartAges) (q ξ : ℝ × ℝ × ℝ) (k : RowPart) : ℝ := (k.numbers C q).first q.2.2 ξ + k.own1 C q ξ

/-- Its second derivative in the directions `ξ`, `η`. -/
noncomputable def RowPart.second (C : ChartAges) (q ξ η : ℝ × ℝ × ℝ) (k : RowPart) : ℝ := (k.numbers C q).second q.2.2 ξ η + k.own2 C q ξ η

lemma below_later {d e : ℝ} (hb : 0 < q.2.2) (h : C.ahead q.1 d) (hde : d < e) : q.2.1 + q.2.2 * C.y q.1 d < q.2.1 + q.2.2 * C.y q.1 e := by
  have := mul_lt_mul_of_pos_left (C.later h hde).2 hb; linarith

lemma ChartAges.z_deriv {d : ℝ} (h : C.ahead q.1 d) :
    HasFDerivAt (fun q : ℝ × ℝ × ℝ => q.2.1 + q.2.2 * C.y q.1 d) (atA + q.2.2 • C.y1 q.1 d • atS + C.y q.1 d • atB) q :=
  line_deriv (y := fun s => C.y s d) (y1 := fun s => C.y1 s d) (C.dy h)

lemma ChartAges.goes_deriv {d : ℝ} (h : C.ahead q.1 d) (c : ℝ) (ξ : ℝ × ℝ × ℝ) : HasFDerivAt (fun q : ℝ × ℝ × ℝ => goes c q.2.2 (C.y q.1 d) (C.y1 q.1 d) ξ)
    (ξ.2.2 • C.y1 q.1 d • atS + ξ.1 • (q.2.2 • C.y2 q.1 d • atS + C.y1 q.1 d • atB)) q :=
  Surpyval.goes_deriv (y := fun s => C.y s d) (y1 := fun s => C.y1 s d) (C.dy h) (C.dy1 h) c ξ

/-- **The slope of each kind of row**, in every direction. -/
theorem RowPart.has_first {k : RowPart} (hb : 0 < q.2.2) (hk : k.Ahead C q.1) : SlopesAt (fun q => k.value C q) (fun ξ => k.first C q ξ) q := by
  cases k with
  | failedAt d =>
    have hz := C.z_deriv hk
    have hl := (Real.hasDerivAt_log hb.ne').comp_hasFDerivAt q (atB.hasFDerivAt (x := q))
    have ho := (C.down hk).comp_hasFDerivAt q (atS.hasFDerivAt (x := q))
    refine ⟨_, fun ξ => ?_, (((hz.sub hz.exp).add hl).add ho).congr_of_eventuallyEq (.of_forall fun q => ?_)⟩
    · simp only [add_apply, sub_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first, RowNumbers.slope, goes]
      ring
    · simp only [RowPart.value, Pi.add_apply, Pi.sub_apply, Function.comp_apply, atB_apply]; ring
  | running d =>
    refine ⟨_, fun ξ => ?_, (C.z_deriv hk).exp.neg⟩
    simp only [add_apply, neg_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first, RowNumbers.slope, goes]
    ring
  | failedBy d =>
    refine ⟨_, fun ξ => ?_, found_deriv (C.z_deriv hk)⟩
    simp only [add_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first, RowNumbers.slope, goes]
    ring
  | failedBetween d e =>
    refine ⟨_, fun ξ => ?_, pair_deriv (C.z_deriv (C.later hk.1 hk.2).1) (C.z_deriv hk.1) (below_later hb hk.1 hk.2)⟩
    have e1 : q.2.1 + q.2.2 * C.y q.1 e - (q.2.1 + q.2.2 * C.y q.1 d) = q.2.2 * (C.y q.1 e - C.y q.1 d) := by ring
    simp only [e1, add_apply, sub_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first,
        RowNumbers.slope, goes]
    ring

/-- **And its second derivatives**, in every two directions. -/
theorem RowPart.has_second {k : RowPart} (hb : 0 < q.2.2) (hk : k.Ahead C q.1) (ξ : ℝ × ℝ × ℝ) : SlopesAt (fun q => k.first C q ξ) (fun η => k.second C q ξ η) q := by
  cases k with
  | failedAt d =>
    have hz := C.z_deriv hk
    have hg := C.goes_deriv hk 1 ξ
    have hl := ((hasDerivAt_inv hb.ne').comp_hasFDerivAt q (atB.hasFDerivAt (x := q))).const_mul ξ.2.2
    have ho := ((C.down1 hk).comp_hasFDerivAt q (atS.hasFDerivAt (x := q))).const_mul ξ.1
    refine ⟨_, fun η => ?_, (((hg.sub (hz.exp.mul hg)).add hl).add ho).congr_of_eventuallyEq (.of_forall fun q => ?_)⟩
    · simp only [add_apply, sub_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent,
        RowNumbers.slope, goes, goes2]
      ring
    · simp only [RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first, RowNumbers.slope, Pi.add_apply, Pi.sub_apply, Pi.mul_apply, Function.comp_apply, atB_apply]; ring
  | running d =>
    have hz := C.z_deriv hk
    have hg := C.goes_deriv hk 1 ξ
    refine ⟨_, fun η => ?_, (hz.exp.mul hg).neg.congr_of_eventuallyEq (.of_forall fun q => ?_)⟩
    · simp only [add_apply, neg_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent,
        RowNumbers.slope, goes, goes2]
      ring
    · simp only [RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first, RowNumbers.slope, Pi.neg_apply, Pi.mul_apply]; ring
  | failedBy d =>
    have hz := C.z_deriv hk
    have hg := C.goes_deriv hk 1 ξ
    refine ⟨_, fun η => ?_, (found_deriv2 hz hg).congr_of_eventuallyEq (.of_forall fun q => ?_)⟩
    · simp only [add_apply, sub_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent,
        RowNumbers.slope, goes, goes2]
      ring
    · simp only [RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first, RowNumbers.slope]; ring
  | failedBetween d e =>
    have he := (C.later hk.1 hk.2).1
    have hz := C.z_deriv he
    have hx := C.z_deriv hk.1
    have gz := C.goes_deriv he 1 ξ
    have gx := C.goes_deriv hk.1 1 ξ
    have gw := Surpyval.goes_deriv (p := q) (y := fun s => C.y s e - C.y s d) (y1 := fun s => C.y1 s e - C.y1 s d) ((C.dy he).sub (C.dy hk.1)) ((C.dy1 he).sub (C.dy1 hk.1)) 0 ξ
    have e1 : ∀ q : ℝ × ℝ × ℝ, q.2.1 + q.2.2 * C.y q.1 e - (q.2.1 + q.2.2 * C.y q.1 d) = q.2.2 * (C.y q.1 e - C.y q.1 d) := fun q => by ring
    refine ⟨_, fun η => ?_, (pair_deriv2 hz hx (below_later hb hk.1 hk.2) gz gw gx).congr_of_eventuallyEq (.of_forall fun q => ?_)⟩
    · simp only [e1, add_apply, sub_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent,
        RowNumbers.slope, goes, goes2]
      ring
    · simp only [e1, RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first, RowNumbers.slope]; ring

/-! ## The whole log-likelihood -/

/-- The sum over parts with their counts. -/
noncomputable def partsLogLik (C : ChartAges) (parts : List (RowPart × ℝ)) (q : ℝ × ℝ × ℝ) : ℝ := (parts.map fun k => k.2 * k.1.value C q).sum

/-- Its slope in a direction, and its second derivative in two. -/
noncomputable def partsFirst (C : ChartAges) (parts : List (RowPart × ℝ)) (q ξ : ℝ × ℝ × ℝ) : ℝ := (parts.map fun k => k.2 * k.1.first C q ξ).sum
noncomputable def partsSecond (C : ChartAges) (parts : List (RowPart × ℝ)) (q ξ η : ℝ × ℝ × ℝ) : ℝ := (parts.map fun k => k.2 * k.1.second C q ξ η).sum

lemma SlopesAt.sum {ι : Type*} {l : List (ι × ℝ)} {f : ι → ℝ × ℝ × ℝ → ℝ} {φ : ι → ℝ × ℝ × ℝ → ℝ} (h : ∀ i ∈ l, SlopesAt (f i.1) (φ i.1) q) :
    SlopesAt (fun q => (l.map fun i => i.2 * f i.1 q).sum) (fun ξ => (l.map fun i => i.2 * φ i.1 ξ).sum) q := by
  induction l with
  | nil => exact ⟨0, fun ξ => by simp, by simpa using hasFDerivAt_const (0:ℝ) q⟩
  | cons i l ih =>
    obtain ⟨D, hD, d⟩ := h i List.mem_cons_self
    obtain ⟨D', hD', d'⟩ := ih fun j hj => h j (List.mem_cons_of_mem _ hj)
    refine ⟨i.2 • D + D', fun ξ => ?_, ?_⟩
    · simp only [add_apply, smul_apply, smul_eq_mul, List.map_cons, List.sum_cons, hD, hD']
    · simp only [List.map_cons, List.sum_cons]; exact (d.const_mul i.2).add d'

theorem parts_first {parts : List (RowPart × ℝ)} (hb : 0 < q.2.2) (h : ∀ k ∈ parts, k.1.Ahead C q.1) : SlopesAt (partsLogLik C parts) (partsFirst C parts q) q :=
  SlopesAt.sum (f := fun k q => RowPart.value C q k) (φ := fun k ξ => k.first C q ξ) fun k hk => k.1.has_first hb (h k hk)

theorem parts_second {parts : List (RowPart × ℝ)} (hb : 0 < q.2.2) (h : ∀ k ∈ parts, k.1.Ahead C q.1) (ξ : ℝ × ℝ × ℝ) :
    SlopesAt (fun q => partsFirst C parts q ξ) (partsSecond C parts q ξ) q :=
  SlopesAt.sum (f := fun k q => RowPart.first C q ξ k) (φ := fun k η => k.second C q ξ η) fun k hk => k.1.has_second hb (h k hk) ξ

/-- Along a line. -/
lemma SlopesAt.line {f φ : ℝ × ℝ × ℝ → ℝ} {P ξ : ℝ × ℝ × ℝ} {τ : ℝ} (h : SlopesAt f φ (P + τ • ξ)) : HasDerivAt (fun τ : ℝ => f (P + τ • ξ)) (φ ξ) τ := by
  obtain ⟨D, hD, d⟩ := h
  have e : HasDerivAt (fun τ : ℝ => P + τ • ξ) ξ τ := by simpa using ((hasDerivAt_id τ).smul_const ξ).const_add P
  exact (d.comp_hasDerivAt τ e).congr_deriv (hD ξ)

end Parts

/-! ## The rows are such parts -/

/-- The part of an entry after the offset: a running unit with the count `-n`. -/
noncomputable def OffsetRow.entryPart (x1 : ℝ) (on : ℝ → Prop) [DecidablePred on] (row : OffsetRow) : List (RowPart × ℝ) :=
  match row.l with
  | ⊥ => []
  | (p : ℝ) => if on (p - x1) then [(.running (p - x1), -row.n)] else []

/-- What is seen of the unit. An age that the offset has passed adds nothing, and a unit found failed between two ages of which it has passed the earlier is one found failed by
the later. A unit that entered late, after the offset, and was found failed by an age is one found failed between the two. -/
noncomputable def OffsetRow.seenPart (x1 : ℝ) (on : ℝ → Prop) [DecidablePred on] (row : OffsetRow) : List (RowPart × ℝ) :=
  match row.seen with
  | .failedAt x => [(.failedAt (x - x1), row.n)]
  | .running x => if on (x - x1) then [(.running (x - x1), row.n)] else []
  | .failedBy x =>
    match row.l with
    | ⊥ => [(.failedBy (x - x1), row.n)]
    | (p : ℝ) => if on (p - x1) then [(.failedBetween (p - x1) (x - x1), row.n)] else [(.failedBy (x - x1), row.n)]
  | .failedBetween u v => if on (u - x1) then [(.failedBetween (u - x1) (v - x1), row.n)] else [(.failedBy (v - x1), row.n)]

/-- The parts of a row, where `on` says which ages after `x1` the offset has not passed. -/
noncomputable def OffsetRow.parts (x1 : ℝ) (on : ℝ → Prop) [DecidablePred on] (row : OffsetRow) : List (RowPart × ℝ) := row.seenPart x1 on ++ row.entryPart x1 on

/-- The ages of a row. -/
def OffsetRow.HasAge (row : OffsetRow) (t : ℝ) : Prop :=
  row.l = t ∨ match row.seen with
    | .failedAt x => t = x
    | .running x => t = x
    | .failedBy x => t = x
    | .failedBetween u v => t = u ∨ t = v

/-- The parts are the same as long as the offset passes no age of the row. -/
lemma OffsetRow.parts_congr {x1 : ℝ} {on on' : ℝ → Prop} [DecidablePred on] [DecidablePred on'] {row : OffsetRow} (h : ∀ t, row.HasAge t → (on (t - x1) ↔ on' (t - x1))) :
    row.parts x1 on = row.parts x1 on' := by
  obtain ⟨seen, l, r, n⟩ := row
  have hl : ∀ p : ℝ, l = p → (on (p - x1) ↔ on' (p - x1)) := fun p e => h p (Or.inl e)
  have hs := fun t ht => h t (Or.inr ht)
  unfold OffsetRow.parts OffsetRow.seenPart OffsetRow.entryPart
  congr 1
  · cases seen with
    | failedAt x => rfl
    | running x => simp only [hs x rfl]
    | failedBy x =>
      induction l with
      | bot => rfl
      | coe p => simp only [hl p rfl]
    | failedBetween u v => simp only [hs u (Or.inl rfl)]
  · induction l with
    | bot => rfl
    | coe p => simp only [hl p rfl]

section Chart

variable (C : ChartAges) {s x1 a b : ℝ}

/-- The cumulative hazard and the log hazard in a chart. -/
noncomputable def ChartAges.cum (s x1 a b : ℝ) (on : ℝ → Prop) [DecidablePred on] (t : ℝ) : ℝ := if on (t - x1) then exp (a + b * C.y s (t - x1)) else 0

noncomputable def ChartAges.haz (s x1 a b t : ℝ) : ℝ := a + log b + b * C.y s (t - x1) + C.own s (t - x1)

variable {C} {on : ℝ → Prop} [DecidablePred on]

lemma log_from {P u v : ℝ} (h : u < v) : log (exp (-(u - P)) - exp (-(v - P))) = P + log (exp (-u) - exp (-v)) := by
  have hp : 0 < exp (-u) - exp (-v) := sub_pos.mpr (exp_lt_exp.mpr (by linarith))
  have e : exp (-(u - P)) - exp (-(v - P)) = exp P * (exp (-u) - exp (-v)) := by rw [mul_sub, ← exp_add, ← exp_add]; ring_nf
  rw [e, log_mul (exp_ne_zero _) hp.ne', log_exp]

/-- **What a row adds is the sum over its parts.** -/
lemma ChartAges.row_parts (hb : 0 < b) {row : OffsetRow} (hr : row.Legal) (hon : ∀ d, on d ↔ C.ahead s d) (known : ∀ x : ℝ, row.knownBy = x → C.ahead s (x - x1)) :
    row.value (C.haz s x1 a b) (since (C.cum s x1 a b on) row.l) = ((row.parts x1 on).map fun k => k.2 * k.1.value C (s, a, b)).sum := by
  have ent : ((row.entryPart x1 on).map fun k => k.2 * k.1.value C (s, a, b)).sum = row.n * entryHaz (C.cum s x1 a b on) row.l := by
    unfold OffsetRow.entryPart
    generalize row.l = l
    induction l with
    | bot => simp [entryHaz]
    | coe p =>
      by_cases h : on (p - x1)
      · simp only [ite_eq_left h, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value, entryHaz, ChartAges.cum]; ring
      · simp only [ite_eq_right h, List.map_nil, List.sum_nil, entryHaz, ChartAges.cum, mul_zero]
  have up : ∀ {u v : ℝ}, u < v → on (v - x1) → C.cum s x1 a b on u < C.cum s x1 a b on v := fun {u v} huv hv => by
    unfold ChartAges.cum
    rw [ite_eq_left hv]
    by_cases hu : on (u - x1)
    · rw [ite_eq_left hu]
      have := mul_lt_mul_of_pos_left (C.later ((hon _).mp hu) (by linarith : u - x1 < v - x1)).2 hb
      exact exp_lt_exp.mpr (by linarith)
    · rw [ite_eq_right hu]; exact exp_pos _
  have hs := hr.2
  unfold OffsetRow.knownBy at known
  unfold OffsetRow.parts
  rw [List.map_append, List.sum_append, ent]
  unfold OffsetRow.value OffsetRow.seenPart since
  cases e : row.seen with
  | failedAt x =>
    rw [e] at known
    have hx := (hon _).mpr (known x rfl)
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value, ChartAges.haz, ChartAges.cum, ite_eq_left hx]; ring
  | running x =>
    by_cases hx : on (x - x1)
    · simp only [ite_eq_left hx, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value, ChartAges.cum]; ring
    · simp only [ite_eq_right hx, List.map_nil, List.sum_nil, ChartAges.cum]; ring
  | failedBy x =>
    rw [e] at known hs
    have hx := (hon _).mpr (known x rfl)
    generalize row.l = l at hs
    induction l with
    | bot => simp only [ChartAges.cum, ite_eq_left hx, entryHaz, sub_zero, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value]; ring
    | coe p =>
      have hpx : p < x := WithBot.coe_lt_coe.mp hs.1
      by_cases hp : on (p - x1)
      · have k := log_from (P := C.cum s x1 a b on p) (up hpx hx)
        rw [sub_self, neg_zero, exp_zero] at k
        change row.n * log (1 - exp (-(C.cum s x1 a b on x - C.cum s x1 a b on p))) = _ + row.n * C.cum s x1 a b on p
        rw [k]
        simp only [ChartAges.cum, ite_eq_left hx, ite_eq_left hp, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value]; ring
      · change row.n * log (1 - exp (-(C.cum s x1 a b on x - C.cum s x1 a b on p))) = _ + row.n * C.cum s x1 a b on p
        simp only [ChartAges.cum, ite_eq_left hx, ite_eq_right hp, sub_zero, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value]; ring
  | failedBetween u v =>
    rw [e] at known hs
    have hv := (hon _).mpr (known v rfl)
    have k := log_from (P := entryHaz (C.cum s x1 a b on) row.l) (up hs.2.1 hv)
    simp only
    rw [k]
    by_cases hu : on (u - x1)
    · simp only [ChartAges.cum, ite_eq_left hv, ite_eq_left hu, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value]; ring
    · simp only [ChartAges.cum, ite_eq_left hv, ite_eq_right hu, neg_zero, exp_zero, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value]; ring

/-- And at an offset before `x1` each part is of the kind that is asked for. -/
lemma OffsetRow.parts_ahead {row : OffsetRow} (hr : row.Legal) (hon : ∀ d, on d → C.ahead s d) (known : ∀ x : ℝ, row.knownBy = x → C.ahead s (x - x1)) :
    ∀ k ∈ row.parts x1 on, k.1.Ahead C s := by
  have hs := hr.2
  unfold OffsetRow.knownBy at known
  intro k hk
  rcases List.mem_append.mp hk with hk | hk
  · unfold OffsetRow.seenPart at hk
    cases e : row.seen with
    | failedAt x =>
      rw [e] at hk known
      rw [List.mem_singleton.mp hk]; exact known x rfl
    | running x =>
      rw [e] at hk
      by_cases hx : on (x - x1)
      · simp only [ite_eq_left hx] at hk; rw [List.mem_singleton.mp hk]; exact hon _ hx
      · simp only [ite_eq_right hx] at hk; exact absurd hk List.not_mem_nil
    | failedBy x =>
      rw [e] at hk known hs
      generalize row.l = l at hs hk
      induction l with
      | bot => rw [List.mem_singleton.mp hk]; exact known x rfl
      | coe p =>
        have hpx : p < x := WithBot.coe_lt_coe.mp hs.1
        by_cases hp : on (p - x1)
        · simp only [ite_eq_left hp] at hk; rw [List.mem_singleton.mp hk]; exact ⟨hon _ hp, by linarith⟩
        · simp only [ite_eq_right hp] at hk; rw [List.mem_singleton.mp hk]; exact known x rfl
    | failedBetween u v =>
      rw [e] at hk known hs
      have huv : u < v := hs.2.1
      by_cases hu : on (u - x1)
      · simp only [ite_eq_left hu] at hk; rw [List.mem_singleton.mp hk]; exact ⟨hon _ hu, by linarith⟩
      · simp only [ite_eq_right hu] at hk; rw [List.mem_singleton.mp hk]; exact known v rfl
  · unfold OffsetRow.entryPart at hk
    generalize row.l = l at hk
    induction l with
    | bot => exact absurd hk List.not_mem_nil
    | coe p =>
      by_cases hp : on (p - x1)
      · simp only [ite_eq_left hp] at hk; rw [List.mem_singleton.mp hk]; exact hon _ hp
      · simp only [ite_eq_right hp] at hk; exact absurd hk List.not_mem_nil

/-- The parts of the data. -/
noncomputable def allParts (rows : List OffsetRow) (x1 : ℝ) (on : ℝ → Prop) [DecidablePred on] : List (RowPart × ℝ) := rows.flatMap (OffsetRow.parts x1 on)

lemma sum_flat {ι κ : Type*} (f : κ → ℝ) (g : ι → List κ) (l : List ι) : ((l.flatMap g).map f).sum = (l.map fun i => ((g i).map f).sum).sum := by
  induction l with
  | nil => simp
  | cons i l ih => simp only [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons, ih]

variable {rows : List OffsetRow}

lemma known_ahead (H : OffsetData rows x1) (h0 : ∀ d, 0 ≤ d → C.ahead s d) : ∀ row ∈ rows, ∀ x : ℝ, row.knownBy = x → C.ahead s (x - x1) := fun row hrow x e => by
  have h := H.first row hrow
  rw [e] at h
  exact h0 _ (sub_nonneg.mpr (WithTop.coe_le_coe.mp h))

/-- **The far chart is the sum over the parts**, where `on` says which ages the offset has not passed at `s`. -/
theorem far_is_parts (H : OffsetData rows x1) (hs : 0 ≤ s) (hb : 0 < b) (hon : ∀ row ∈ rows, ∀ t, row.HasAge t → (on (t - x1) ↔ 0 < 1 + s * (t - x1))) :
    farLogLik rows x1 s a b = partsLogLik farAges (allParts rows x1 on) (s, a, b) := by
  unfold farLogLik partsLogLik allParts
  rw [sum_flat]; congr 1
  refine List.map_congr_left fun row hrow => ?_
  rw [OffsetRow.parts_congr (on' := fun d => 0 < 1 + s * d) (hon row hrow)]
  have k := (farAges.row_parts (a := a) (on := fun d => 0 < 1 + s * d) hb (H.legal row hrow) (fun d => ⟨fun h => ⟨hs, h⟩, fun h => h.2⟩)
    (known_ahead (C := farAges) H (fun d hd => ⟨hs, by have := mul_nonneg hs hd; linarith⟩) row hrow))
  rw [← k]
  refine value_congr (fun x _ => ?_) fun t => rfl
  simp only [farHaz, ChartAges.haz, farAges]; ring

/-- **And so is the near chart.** -/
theorem near_is_parts (H : OffsetData rows x1) (hb : 0 < b) (hon : ∀ row ∈ rows, ∀ t, row.HasAge t → (on (t - x1) ↔ 0 < t - x1 + exp (-s))) :
    nearLogLik rows x1 s a b = partsLogLik nearAges (allParts rows x1 on) (s, a, b) := by
  unfold nearLogLik partsLogLik allParts
  rw [sum_flat]; congr 1
  refine List.map_congr_left fun row hrow => ?_
  rw [OffsetRow.parts_congr (on' := fun d => 0 < d + exp (-s)) (hon row hrow)]
  have k := (nearAges.row_parts (a := a) (on := fun d => 0 < d + exp (-s)) hb (H.legal row hrow) (fun d => Iff.rfl)
    (known_ahead (C := nearAges) H (fun d hd => by have := exp_pos (-s); exact add_pos_of_nonneg_of_pos hd this) row hrow))
  rw [← k]
  refine value_congr (fun x _ => ?_) fun t => rfl
  simp only [nearHaz, ChartAges.haz, nearAges]; ring

end Chart

/-! ## Its first and second partial derivatives -/

section Algebra

variable {C : ChartAges} {q : ℝ × ℝ × ℝ}

lemma RowPart.second_symm (k : RowPart) (ξ η : ℝ × ℝ × ℝ) : k.second C q ξ η = k.second C q η ξ := by
  cases k <;> simp only [RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent, RowNumbers.slope, goes, goes2] <;> ring

/-- The second derivative in two directions, by the six partial ones. -/
lemma RowPart.second_expand (k : RowPart) (ξ η : ℝ × ℝ × ℝ) : k.second C q ξ η =
    ξ.1 * η.1 * k.second C q (1, 0, 0) (1, 0, 0) + (ξ.1 * η.2.1 + ξ.2.1 * η.1) * k.second C q (1, 0, 0) (0, 1, 0) + (ξ.1 * η.2.2 + ξ.2.2 * η.1) * k.second C q (1, 0, 0) (0, 0, 1) +
      ξ.2.1 * η.2.1 * k.second C q (0, 1, 0) (0, 1, 0) + (ξ.2.1 * η.2.2 + ξ.2.2 * η.2.1) * k.second C q (0, 1, 0) (0, 0, 1) + ξ.2.2 * η.2.2 * k.second C q (0, 0, 1) (0, 0, 1) := by
  cases k <;> simp only [RowPart.second, RowPart.numbers, RowPart.own2, RowNumbers.second, RowNumbers.bent, RowNumbers.slope, goes, goes2] <;> ring

lemma RowPart.first_expand (k : RowPart) (ξ : ℝ × ℝ × ℝ) : k.first C q ξ = ξ.1 * k.first C q (1, 0, 0) + ξ.2.1 * k.first C q (0, 1, 0) + ξ.2.2 * k.first C q (0, 0, 1) := by
  cases k <;> simp only [RowPart.first, RowPart.numbers, RowPart.own1, RowNumbers.first, RowNumbers.slope, goes] <;> ring

variable (parts : List (RowPart × ℝ))

lemma parts_second_symm (ξ η : ℝ × ℝ × ℝ) : partsSecond C parts q ξ η = partsSecond C parts q η ξ := by
  unfold partsSecond; congr 1; exact List.map_congr_left fun k _ => by rw [k.1.second_symm]

lemma parts_second_expand (ξ η : ℝ × ℝ × ℝ) : partsSecond C parts q ξ η =
    ξ.1 * η.1 * partsSecond C parts q (1, 0, 0) (1, 0, 0) + (ξ.1 * η.2.1 + ξ.2.1 * η.1) * partsSecond C parts q (1, 0, 0) (0, 1, 0) +
      (ξ.1 * η.2.2 + ξ.2.2 * η.1) * partsSecond C parts q (1, 0, 0) (0, 0, 1) + ξ.2.1 * η.2.1 * partsSecond C parts q (0, 1, 0) (0, 1, 0) +
      (ξ.2.1 * η.2.2 + ξ.2.2 * η.2.1) * partsSecond C parts q (0, 1, 0) (0, 0, 1) + ξ.2.2 * η.2.2 * partsSecond C parts q (0, 0, 1) (0, 0, 1) := by
  unfold partsSecond
  induction parts with
  | nil => simp
  | cons k l ih => simp only [List.map_cons, List.sum_cons]; rw [ih, k.1.second_expand]; ring

lemma parts_first_expand (ξ : ℝ × ℝ × ℝ) :
    partsFirst C parts q ξ = ξ.1 * partsFirst C parts q (1, 0, 0) + ξ.2.1 * partsFirst C parts q (0, 1, 0) + ξ.2.2 * partsFirst C parts q (0, 0, 1) := by
  unfold partsFirst
  induction parts with
  | nil => simp
  | cons k l ih => simp only [List.map_cons, List.sum_cons]; rw [ih, k.1.first_expand]; ring

/-- The partial derivatives of the log-likelihood in a chart, as the general theorem names them. -/
noncomputable def partsPartials (C : ChartAges) (parts : List (RowPart × ℝ)) : Partials where
  s s a b := partsFirst C parts (s, a, b) (1, 0, 0)
  a s a b := partsFirst C parts (s, a, b) (0, 1, 0)
  b s a b := partsFirst C parts (s, a, b) (0, 0, 1)
  ss s a b := partsSecond C parts (s, a, b) (1, 0, 0) (1, 0, 0)
  sa s a b := partsSecond C parts (s, a, b) (1, 0, 0) (0, 1, 0)
  sb s a b := partsSecond C parts (s, a, b) (1, 0, 0) (0, 0, 1)
  aa s a b := partsSecond C parts (s, a, b) (0, 1, 0) (0, 1, 0)
  ab s a b := partsSecond C parts (s, a, b) (0, 1, 0) (0, 0, 1)
  bb s a b := partsSecond C parts (s, a, b) (0, 0, 1) (0, 0, 1)

lemma SlopesAt.within {F Fs Fa Fb : ℝ → ℝ → ℝ → ℝ} {K : Set (ℝ × ℝ × ℝ)} {φ : ℝ × ℝ × ℝ → ℝ} (h : SlopesAt (fun p => F p.1 p.2.1 p.2.2) φ q)
    (h1 : φ (1, 0, 0) = Fs q.1 q.2.1 q.2.2) (h2 : φ (0, 1, 0) = Fa q.1 q.2.1 q.2.2) (h3 : φ (0, 0, 1) = Fb q.1 q.2.1 q.2.2) :
    HasFDerivWithinAt (fun p : ℝ × ℝ × ℝ => F p.1 p.2.1 p.2.2) (slopeMap (Fs q.1 q.2.1 q.2.2) (Fa q.1 q.2.1 q.2.2) (Fb q.1 q.2.1 q.2.2)) K q := by
  obtain ⟨D, hD, d⟩ := h
  refine d.hasFDerivWithinAt.congr_fderiv ?_
  refine ContinuousLinearMap.ext fun ξ => ?_
  have e : ξ = ξ.1 • ((1, 0, 0) : ℝ × ℝ × ℝ) + ξ.2.1 • ((0, 1, 0) : ℝ × ℝ × ℝ) + ξ.2.2 • ((0, 0, 1) : ℝ × ℝ × ℝ) := by ext <;> simp
  rw [slopeMap_apply, ← h1, ← h2, ← h3, ← hD, ← hD, ← hD]
  conv_lhs => rw [e]
  simp only [map_add, map_smul, smul_eq_mul]; ring

/-- **These are its derivatives**, at every point with `b > 0` at which the offset is before the ages. -/
theorem parts_partials {K : Set (ℝ × ℝ × ℝ)} (up : ∀ p ∈ K, 0 < p.2.2) (ah : ∀ p ∈ K, ∀ k ∈ parts, k.1.Ahead C p.1) :
    (partsPartials C parts).Of (fun s a b => partsLogLik C parts (s, a, b)) K := by
  refine ⟨fun p hp => ?_, fun p hp => ?_, fun p hp => ?_, fun p hp => ?_⟩
  · exact (parts_first (up p hp) (ah p hp)).within (F := fun s a b => partsLogLik C parts (s, a, b)) rfl rfl rfl
  · exact (parts_second (up p hp) (ah p hp) (1, 0, 0)).within (F := fun s a b => partsFirst C parts (s, a, b) (1, 0, 0)) rfl rfl rfl
  · exact (parts_second (up p hp) (ah p hp) (0, 1, 0)).within (F := fun s a b => partsFirst C parts (s, a, b) (0, 1, 0)) (parts_second_symm _ _ _) rfl rfl
  · exact (parts_second (up p hp) (ah p hp) (0, 0, 1)).within (F := fun s a b => partsFirst C parts (s, a, b) (0, 0, 1)) (parts_second_symm _ _ _) (parts_second_symm _ _ _) rfl

end Algebra

/-! ## The ranges of the numbers on a cell -/

/-- The ranges, for one row over a cell, of the numbers of the chart alone: `y` at its age (the later one) with two derivatives, the way to it from the earlier one, and `y` at
the earlier one, each with two; and what a failure at a known age has beside in the second derivative. -/
structure PartRange where
  (Y Y1 Y2 W W1 W2 X X1 X2 O : Set ℝ)

/-- And the ends of the ranges of `z` at its age (the later one), of `b` times the way, and of `z` at the earlier one. -/
structure HazardRange where
  (zl zh vl vh xl xh : ℝ)

/-- The chart's numbers are in their ranges at `s`. -/
def RowPart.InRange (C : ChartAges) (s : ℝ) (R : PartRange) : RowPart → Prop
  | .failedAt d => C.y s d ∈ R.Y ∧ C.y1 s d ∈ R.Y1 ∧ C.y2 s d ∈ R.Y2 ∧ C.own2 s d ∈ R.O
  | .running d | .failedBy d => C.y s d ∈ R.Y ∧ C.y1 s d ∈ R.Y1 ∧ C.y2 s d ∈ R.Y2
  | .failedBetween d e => (C.y s e ∈ R.Y ∧ C.y1 s e ∈ R.Y1 ∧ C.y2 s e ∈ R.Y2) ∧ (C.y s e - C.y s d ∈ R.W ∧ C.y1 s e - C.y1 s d ∈ R.W1 ∧ C.y2 s e - C.y2 s d ∈ R.W2) ∧
      C.y s d ∈ R.X ∧ C.y1 s d ∈ R.X1 ∧ C.y2 s d ∈ R.X2

/-- And so are `z`, `b` times the way and the earlier `z`, at `(s, a, b)`. -/
def RowPart.InReach (C : ChartAges) (q : ℝ × ℝ × ℝ) (J : HazardRange) : RowPart → Prop
  | .failedAt d | .running d | .failedBy d => q.2.1 + q.2.2 * C.y q.1 d ∈ Icc J.zl J.zh
  | .failedBetween d e => q.2.1 + q.2.2 * C.y q.1 e ∈ Icc J.zl J.zh ∧ (0 < J.vl ∧ q.2.2 * (C.y q.1 e - C.y q.1 d) ∈ Icc J.vl J.vh) ∧ q.2.1 + q.2.2 * C.y q.1 d ∈ Icc J.xl J.xh

/-- What the cumulative hazard adds between two ages, from `z` at the later and `b` times the way. -/
noncomputable def addedHazard (z v : ℝ) : ℝ := exp z * (1 - exp (-v))

/-- **All that the numbers of a row can be on a cell.** Its slopes and second derivatives in `z` are each between their values at the ends of its range, or a product of two such
numbers. -/
def RowPart.box (R : PartRange) (J : HazardRange) : RowPart → Set RowNumbers
  | .failedAt _ => {v | ∃ y ∈ R.Y, ∃ y1 ∈ R.Y1, ∃ y2 ∈ R.Y2, ∃ p ∈ Icc (1 - exp J.zh) (1 - exp J.zl), ∃ A ∈ Icc (exp J.zl) (exp J.zh), v = ⟨y, y1, y2, 0, 0, 0, 0, 0, 0, p, 0, 0, A⟩}
  | .running _ => {v | ∃ y ∈ R.Y, ∃ y1 ∈ R.Y1, ∃ y2 ∈ R.Y2, ∃ p ∈ Icc (-exp J.zh) (-exp J.zl), ∃ A ∈ Icc (exp J.zl) (exp J.zh), v = ⟨y, y1, y2, 0, 0, 0, 0, 0, 0, p, 0, 0, A⟩}
  | .failedBy _ => {v | ∃ y ∈ R.Y, ∃ y1 ∈ R.Y1, ∃ y2 ∈ R.Y2, ∃ p ∈ Icc (smallHazard (exp J.zh)) (smallHazard (exp J.zl)), ∃ P ∈ Icc (largeHazard (exp J.zl)) (largeHazard (exp J.zh)),
      v = ⟨y, y1, y2, 0, 0, 0, 0, 0, 0, p, 0, 0, p * (P - 1)⟩}
  | .failedBetween _ _ => {v | ∃ y ∈ R.Y, ∃ y1 ∈ R.Y1, ∃ y2 ∈ R.Y2, ∃ w ∈ R.W, ∃ w1 ∈ R.W1, ∃ w2 ∈ R.W2, ∃ x ∈ R.X, ∃ x1 ∈ R.X1, ∃ x2 ∈ R.X2,
      ∃ p ∈ Icc (smallHazard (addedHazard J.zh J.vh)) (smallHazard (addedHazard J.zl J.vl)), ∃ P ∈ Icc (largeHazard (addedHazard J.zl J.vl)) (largeHazard (addedHazard J.zh J.vh)),
      ∃ k ∈ Icc (wayShare J.vh) (wayShare J.vl), ∃ u ∈ Icc (exp J.xl) (exp J.xh), v = ⟨y, y1, y2, w, w1, w2, x, x1, x2, p, k, u, p * (P - 1)⟩}

section Ranges

variable {C : ChartAges} {q : ℝ × ℝ × ℝ} {R : PartRange} {J : HazardRange}

/-- **The numbers of a row are in the box**, wherever the chart's numbers and its `z` are in their ranges. -/
theorem RowPart.in_box {k : RowPart} (h1 : k.InRange C q.1 R) (h2 : k.InReach C q J) : k.numbers C q ∈ k.box R J := by
  have e : ∀ {l z h : ℝ}, z ∈ Icc l h → exp z ∈ Icc (exp l) (exp h) := fun hz => ⟨exp_le_exp.mpr hz.1, exp_le_exp.mpr hz.2⟩
  cases k with
  | failedAt d =>
    have := e h2
    exact ⟨_, h1.1, _, h1.2.1, _, h1.2.2.1, _, ⟨sub_le_sub_left this.2 1, sub_le_sub_left this.1 1⟩, _, this, rfl⟩
  | running d =>
    have := e h2
    exact ⟨_, h1.1, _, h1.2.1, _, h1.2.2, _, ⟨neg_le_neg this.2, neg_le_neg this.1⟩, _, this, rfl⟩
  | failedBy d =>
    have := e h2
    exact ⟨_, h1.1, _, h1.2.1, _, h1.2.2, _, ⟨small_anti (exp_pos _) this.2, small_anti (exp_pos _) this.1⟩, _, ⟨large_mono (exp_pos _) this.1, large_mono (exp_pos _) this.2⟩, rfl⟩
  | failedBetween d e' =>
    obtain ⟨hz, ⟨h0, hv⟩, hx⟩ := h2
    have hD : exp (q.2.1 + q.2.2 * C.y q.1 e') - exp (q.2.1 + q.2.2 * C.y q.1 d) = addedHazard (q.2.1 + q.2.2 * C.y q.1 e') (q.2.2 * (C.y q.1 e' - C.y q.1 d)) := by
      unfold addedHazard; rw [mul_sub, mul_one, ← exp_add]; ring_nf
    have pos : ∀ {z v : ℝ}, 0 < v → 0 < addedHazard z v := fun hv => mul_pos (exp_pos _) (exp_less hv)
    have mono : ∀ {z z' v v' : ℝ}, 0 < v → z ≤ z' → v ≤ v' → addedHazard z v ≤ addedHazard z' v' := fun {z z' v v'} hv hz hvv =>
      mul_le_mul (exp_le_exp.mpr hz) (sub_le_sub_left (exp_le_exp.mpr (neg_le_neg hvv)) 1) (exp_less hv).le (exp_pos _).le
    have hv0 := h0.trans_le hv.1
    refine ⟨_, h1.1.1, _, h1.1.2.1, _, h1.1.2.2, _, h1.2.1.1, _, h1.2.1.2.1, _, h1.2.1.2.2, _, h1.2.2.1, _, h1.2.2.2.1, _, h1.2.2.2.2,
      smallHazard (addedHazard (q.2.1 + q.2.2 * C.y q.1 e') (q.2.2 * (C.y q.1 e' - C.y q.1 d))), ?_,
      largeHazard (addedHazard (q.2.1 + q.2.2 * C.y q.1 e') (q.2.2 * (C.y q.1 e' - C.y q.1 d))), ?_, _, ⟨way_anti hv0 hv.2, way_anti h0 hv.1⟩, _, e hx, ?_⟩
    · exact ⟨small_anti (pos hv0) (mono hv0 hz.2 hv.2), small_anti (pos h0) (mono h0 hz.1 hv.1)⟩
    · exact ⟨large_mono (pos h0) (mono h0 hz.1 hv.1), large_mono (pos hv0) (mono hv0 hz.2 hv.2)⟩
    · simp only [RowPart.numbers, hD]

end Ranges

/-! ## From the ranges to the numbers of a cell -/

/-- The second derivative of what a failure at a known age has beside, where that of the chart is `o`. -/
noncomputable def RowPart.ownSecond (o b : ℝ) (ξ η : ℝ × ℝ × ℝ) : RowPart → ℝ
  | .failedAt _ => ξ.1 * η.1 * o - ξ.2.2 * η.2.2 / b ^ 2
  | _ => 0

/-- The sum over the rows of their second derivatives in the directions `ξ`, `η`, as a formula in the numbers `V` of the rows, those `O` of the failures at known ages, and `b`:
what is worked out with ranges. -/
noncomputable def secondOf (parts : List (RowPart × ℝ)) (V : RowPart × ℝ → RowNumbers) (O : RowPart × ℝ → ℝ) (b : ℝ) (ξ η : ℝ × ℝ × ℝ) : ℝ :=
  (parts.map fun k => k.2 * ((V k).second b ξ η + k.1.ownSecond (O k) b ξ η)).sum

/-- The numbers are in the ranges of the cell. -/
def InBoxes (parts : List (RowPart × ℝ)) (R : RowPart × ℝ → PartRange) (J : RowPart × ℝ → HazardRange) (bl bh : ℝ) (V : RowPart × ℝ → RowNumbers) (O : RowPart × ℝ → ℝ)
    (b : ℝ) : Prop :=
  b ∈ Icc bl bh ∧ ∀ k ∈ parts, V k ∈ k.1.box (R k) (J k) ∧ ∀ d, k.1 = .failedAt d → O k ∈ (R k).O

namespace Frame
variable (w : Frame)

/-- The direction along the line, and the two across it. -/
def line : ℝ × ℝ × ℝ := (1, w.ta, w.tb)
def out1 : ℝ × ℝ × ℝ := (0, w.a1, w.b1)
def out2 : ℝ × ℝ × ℝ := (0, w.a2, w.b2)

end Frame

/-- **What is worked out for a cell with ranges**: the formulas for the second derivatives, over all that the numbers in them can be. Minus those across the line, each less the
size of the product, are at least `m`; the mixed ones have together a size of at most `k`; and that along the line is between `B1` and `B2`. -/
structure WorkedOut (w : Frame) (parts : List (RowPart × ℝ)) (R : RowPart × ℝ → PartRange) (J : RowPart × ℝ → HazardRange) (bl bh m k B1 B2 : ℝ) : Prop where
  up : 0 < bl
  across : ∃ c1 c2 c12 : ℝ, (∀ V O b, InBoxes parts R J bl bh V O b → c1 ≤ -secondOf parts V O b w.out1 w.out1 ∧ c2 ≤ -secondOf parts V O b w.out2 w.out2 ∧
      |secondOf parts V O b w.out1 w.out2| ≤ c12) ∧
    m ≤ c1 - c12 ∧ m ≤ c2 - c12
  mixed : ∃ k1 k2 : ℝ, (∀ V O b, InBoxes parts R J bl bh V O b → |secondOf parts V O b w.out1 w.line| ≤ k1 ∧ |secondOf parts V O b w.out2 w.line| ≤ k2) ∧ k1 ^ 2 + k2 ^ 2 ≤ k ^ 2
  bend : ∀ V O b, InBoxes parts R J bl bh V O b → B1 ≤ secondOf parts V O b w.line w.line ∧ secondOf parts V O b w.line w.line ≤ B2

section Cell

variable {C : ChartAges} {w : Frame} {parts : List (RowPart × ℝ)} {R : RowPart × ℝ → PartRange} {J : RowPart × ℝ → HazardRange} {bl bh m k B1 B2 u v r : ℝ}

/-- The rows' numbers are in the ranges all over the cell. -/
def AllInside (C : ChartAges) (w : Frame) (parts : List (RowPart × ℝ)) (R : RowPart × ℝ → PartRange) (J : RowPart × ℝ → HazardRange) (bl bh u v r : ℝ) : Prop :=
  ∀ q ∈ w.region u v r, q.2.2 ∈ Icc bl bh ∧ ∀ k ∈ parts, k.1.InRange C q.1 (R k) ∧ k.1.InReach C q (J k)

lemma second_is_formula (parts : List (RowPart × ℝ)) (q ξ η : ℝ × ℝ × ℝ) :
    partsSecond C parts q ξ η = secondOf parts (fun k => k.1.numbers C q) (fun k => match k.1 with | .failedAt d => C.own2 q.1 d | _ => 0) q.2.2 ξ η := by
  unfold partsSecond secondOf; congr 1
  refine List.map_congr_left fun k _ => ?_
  obtain ⟨k, n⟩ := k
  cases k <;> rfl

lemma exact_in_boxes (h : AllInside C w parts R J bl bh u v r) {q : ℝ × ℝ × ℝ} (hq : q ∈ w.region u v r) :
    InBoxes parts R J bl bh (fun k => k.1.numbers C q) (fun k => match k.1 with | .failedAt d => C.own2 q.1 d | _ => 0) q.2.2 := by
  refine ⟨(h q hq).1, fun k hk => ⟨RowPart.in_box ((h q hq).2 k hk).1 ((h q hq).2 k hk).2, fun d e => ?_⟩⟩
  have := ((h q hq).2 k hk).1
  obtain ⟨k, n⟩ := k
  subst e
  exact this.2.2.2

/-- **A second derivative in any two directions** is, all over the cell, among the values of its formula for the numbers in their ranges. With `(1, 0, 0)` it is that with `(a,
b)` held. -/
theorem second_in_range (h : AllInside C w parts R J bl bh u v r) {ξ η : ℝ × ℝ × ℝ} {S : Set ℝ} (hS : ∀ V O b, InBoxes parts R J bl bh V O b → secondOf parts V O b ξ η ∈ S) :
    ∀ q ∈ w.region u v r, partsSecond C parts q ξ η ∈ S := fun q hq => by
  rw [second_is_formula]; exact hS _ _ _ (exact_in_boxes h hq)

/-- **From the ranges to the numbers of the cell.** If over the cell the rows' numbers are in their ranges, and the formulas, worked out for all numbers in these, give `m`, `k`,
`B1` and `B2`, then these are bounds of the second derivatives of the log-likelihood all over the cell. -/
theorem cell_bounds (h : AllInside C w parts R J bl bh u v r) (hw : WorkedOut w parts R J bl bh m k B1 B2) : CellBounds w (partsPartials C parts) u v r m k B1 B2 := by
  have inside : ∀ {s x y : ℝ}, s ∈ Icc u v → x ^ 2 + y ^ 2 ≤ r ^ 2 → (s, w.A s x y, w.B s x y) ∈ w.region u v r := fun hs hxy => ⟨_, hs, _, _, hxy, rfl⟩
  refine ⟨fun s hs x y hxy => hw.up.trans_le (h _ (inside hs hxy)).1.1, fun s hs x y hxy i j => ?_, fun s hs x y hxy => ?_, fun s hs x y hxy => ?_⟩
  · obtain ⟨c1, c2, c12, hc, m1, m2⟩ := hw.across
    obtain ⟨g1, g2, g3⟩ := hc _ _ _ (exact_in_boxes h (inside hs hxy))
    rw [← second_is_formula, parts_second_expand] at g1 g2 g3
    refine curve_of_least ?_ ?_ i j
    · refine m1.trans (sub_le_sub (g1.trans (le_of_eq ?_)) (le_trans (le_of_eq ?_) g3))
      · simp only [Frame.out1, Frame.curve11, partsPartials]; ring
      · rw [← abs_neg]; congr 1
        simp only [Frame.out1, Frame.out2, Frame.curve12, partsPartials]; ring
    · refine m2.trans (sub_le_sub (g2.trans (le_of_eq ?_)) (le_trans (le_of_eq ?_) g3))
      · simp only [Frame.out2, Frame.curve22, partsPartials]; ring
      · rw [← abs_neg]; congr 1
        simp only [Frame.out1, Frame.out2, Frame.curve12, partsPartials]; ring
  · obtain ⟨k1, k2, hc, hk⟩ := hw.mixed
    obtain ⟨g1, g2⟩ := hc _ _ _ (exact_in_boxes h (inside hs hxy))
    rw [← second_is_formula, parts_second_expand] at g1 g2
    refine le_trans (add_le_add ?_ ?_) hk
    · refine (le_of_eq ?_).trans (sq_le_sq' (abs_le.mp g1).1 (abs_le.mp g1).2)
      simp only [Frame.out1, Frame.line, Frame.mixed1, partsPartials]; ring
    · refine (le_of_eq ?_).trans (sq_le_sq' (abs_le.mp g2).1 (abs_le.mp g2).2)
      simp only [Frame.out2, Frame.line, Frame.mixed2, partsPartials]; ring
  · obtain ⟨g1, g2⟩ := hw.bend _ _ _ (exact_in_boxes h (inside hs hxy))
    rw [← second_is_formula, parts_second_expand] at g1 g2
    constructor
    · refine g1.trans (le_of_eq ?_)
      simp only [Frame.line, Frame.bend, partsPartials]; ring
    · refine (le_of_eq ?_).trans g2
      simp only [Frame.line, Frame.bend, partsPartials]; ring

/-! ## How far `b` and `z` go on a cell -/

lemma two_abs {r g x y c c' : ℝ} (hr : 0 ≤ r) (hg : 0 ≤ g) (h : x ^ 2 + y ^ 2 ≤ r ^ 2) (h' : c ^ 2 + c' ^ 2 ≤ g ^ 2) : |c * x + c' * y| ≤ r * g := by
  refine abs_le_of_sq_le_sq ?_ (mul_nonneg hr hg)
  have h1 : (c * x + c' * y) ^ 2 ≤ (x ^ 2 + y ^ 2) * (c ^ 2 + c' ^ 2) := by nlinarith [sq_nonneg (c * y - c' * x)]
  refine h1.trans ?_
  rw [mul_pow]
  exact mul_le_mul h h' (by positivity) (by positivity)

/-- `b` on the cell: `T_b` times half its width, and `r` times the size of the second row of `S`, from the middle. -/
lemma b_reach {h g : ℝ} (hr : 0 ≤ r) (hh : ∀ s ∈ Icc u v, |s - w.s0| ≤ h) (hg : 0 ≤ g) (hS : w.b1 ^ 2 + w.b2 ^ 2 ≤ g ^ 2) :
    ∀ q ∈ w.region u v r, |q.2.2 - w.b0| ≤ |w.tb| * h + r * g := by
  rintro q ⟨s, hs, x, y, hxy, rfl⟩
  have e : w.B s x y - w.b0 = w.tb * (s - w.s0) + (w.b1 * x + w.b2 * y) := by unfold Frame.B; ring
  change |w.B s x y - w.b0| ≤ _
  rw [e]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hh s hs) (abs_nonneg _)
  · exact two_abs hr hg hxy hS

/-- `z` at an age on the cell. With `Z1` the most that its slope along the line can be, over all `y`, `y'` and `b` in their ranges, and `U` that of its slope across it, it is
within `h Z1 + r U` of its value at the middle. -/
lemma z_reach {h Z1 U d : ℝ} {Y Y1 : Set ℝ} (hr : 0 ≤ r) (hs0 : w.s0 ∈ Icc u v) (hh : ∀ s ∈ Icc u v, |s - w.s0| ≤ h) (hU : 0 ≤ U)
    (hb : ∀ q ∈ w.region u v r, q.2.2 ∈ Icc bl bh) (ah : ∀ s ∈ Icc u v, C.ahead s d) (hy : ∀ s ∈ Icc u v, C.y s d ∈ Y ∧ C.y1 s d ∈ Y1)
    (hZ : ∀ y ∈ Y, ∀ y1 ∈ Y1, ∀ b ∈ Icc bl bh, |w.ta + w.tb * y + b * y1| ≤ Z1) (hS : ∀ y ∈ Y, (w.a1 + w.b1 * y) ^ 2 + (w.a2 + w.b2 * y) ^ 2 ≤ U ^ 2) :
    ∀ q ∈ w.region u v r, |q.2.1 + q.2.2 * C.y q.1 d - (w.a0 + w.b0 * C.y w.s0 d)| ≤ h * Z1 + r * U := by
  rintro q ⟨s, hs, x, y, hxy, rfl⟩
  set ξ : ℝ × ℝ × ℝ := (s - w.s0, w.ta * (s - w.s0) + w.a1 * x + w.a2 * y, w.tb * (s - w.s0) + w.b1 * x + w.b2 * y) with hξ
  set P : ℝ × ℝ × ℝ := (w.s0, w.a0, w.b0) with hP
  have on : ∀ τ ∈ Icc (0:ℝ) 1, P + τ • ξ ∈ w.region u v r := fun τ hτ => by
    refine ⟨w.s0 + τ * (s - w.s0), by simpa using (convex_Icc u v).add_smul_sub_mem hs0 hs hτ, τ * x, τ * y, ?_, ?_⟩
    · have : τ ^ 2 ≤ 1 := by nlinarith [hτ.1, hτ.2]
      have h2 : 0 ≤ x ^ 2 + y ^ 2 := by positivity
      calc (τ * x) ^ 2 + (τ * y) ^ 2 = τ ^ 2 * (x ^ 2 + y ^ 2) := by ring
        _ ≤ 1 * (x ^ 2 + y ^ 2) := mul_le_mul_of_nonneg_right this h2
        _ ≤ r ^ 2 := by linarith
    · simp only [hP, hξ, Frame.A, Frame.B, Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]
      ext <;> simp only <;> ring
  have off : ∀ q ∈ w.region u v r, q.1 ∈ Icc u v := by rintro q ⟨s, hs, x, y, hxy, rfl⟩; exact hs
  have der : ∀ τ ∈ Icc (0:ℝ) 1, HasDerivAt (fun τ : ℝ => (P + τ • ξ).2.1 + (P + τ • ξ).2.2 * C.y (P + τ • ξ).1 d)
      (goes 1 (P + τ • ξ).2.2 (C.y (P + τ • ξ).1 d) (C.y1 (P + τ • ξ).1 d) ξ) τ := fun τ hτ => by
    refine SlopesAt.line (f := fun q => q.2.1 + q.2.2 * C.y q.1 d) (φ := fun ζ => goes 1 (P + τ • ξ).2.2 (C.y (P + τ • ξ).1 d) (C.y1 (P + τ • ξ).1 d) ζ)
      ⟨_, fun ζ => ?_, C.z_deriv (ah _ (off _ (on τ hτ)))⟩
    simp only [add_apply, smul_apply, smul_eq_mul, atS_apply, atA_apply, atB_apply, goes]; ring
  have k := norm_image_sub_le_of_norm_deriv_le_segment_01' (C := h * Z1 + r * U) (fun τ hτ => (der τ hτ).hasDerivWithinAt) fun τ hτ => ?_
  · have e1 : P + (1:ℝ) • ξ = (s, w.A s x y, w.B s x y) := by
      simp only [hP, hξ, Frame.A, Frame.B, one_smul, Prod.mk_add_mk]
      ext <;> simp only <;> ring
    simp only [zero_smul, add_zero, e1, Real.norm_eq_abs] at k
    exact k
  · have hm := on τ ⟨hτ.1, hτ.2.le⟩
    have hyy := hy _ (off _ hm)
    have e : goes 1 (P + τ • ξ).2.2 (C.y (P + τ • ξ).1 d) (C.y1 (P + τ • ξ).1 d) ξ =
        (s - w.s0) * (w.ta + w.tb * C.y (P + τ • ξ).1 d + (P + τ • ξ).2.2 * C.y1 (P + τ • ξ).1 d) +
          ((w.a1 + w.b1 * C.y (P + τ • ξ).1 d) * x + (w.a2 + w.b2 * C.y (P + τ • ξ).1 d) * y) := by
      simp only [goes, hξ]; ring
    rw [e, Real.norm_eq_abs]
    refine (abs_add_le _ _).trans (add_le_add ?_ (two_abs hr hU hxy (hS _ hyy.1)))
    rw [abs_mul]
    exact mul_le_mul (hh s hs) (hZ _ hyy.1 _ hyy.2 _ (hb _ hm)) (abs_nonneg _) ((abs_nonneg _).trans (hh s hs))

/-- **The ends of the range of `z` at an age, as they are worked out**: from the middle by half the cell's width times the most that its slope along the line can be, and `r`
times the most that that across it can be. -/
def ZEnds (C : ChartAges) (w : Frame) (h r bl bh d : ℝ) (Y Y1 : Set ℝ) (lo hi : ℝ) : Prop :=
  ∃ Z1 U : ℝ, 0 ≤ U ∧ (∀ y ∈ Y, ∀ y1 ∈ Y1, ∀ b ∈ Icc bl bh, |w.ta + w.tb * y + b * y1| ≤ Z1) ∧ (∀ y ∈ Y, (w.a1 + w.b1 * y) ^ 2 + (w.a2 + w.b2 * y) ^ 2 ≤ U ^ 2) ∧
    lo ≤ w.a0 + w.b0 * C.y w.s0 d - (h * Z1 + r * U) ∧ w.a0 + w.b0 * C.y w.s0 d + (h * Z1 + r * U) ≤ hi

/-- The same for all that a row has: `z` at its age or its two, and `b` times the way between these. -/
def RowPart.Ends (C : ChartAges) (w : Frame) (h r bl bh : ℝ) (R : PartRange) (J : HazardRange) : RowPart → Prop
  | .failedAt d | .running d | .failedBy d => ZEnds C w h r bl bh d R.Y R.Y1 J.zl J.zh
  | .failedBetween d e => ZEnds C w h r bl bh e R.Y R.Y1 J.zl J.zh ∧ (0 < J.vl ∧ ∀ b ∈ Icc bl bh, ∀ y ∈ R.W, b * y ∈ Icc J.vl J.vh) ∧ ZEnds C w h r bl bh d R.X R.X1 J.xl J.xh

/-- **The rows' numbers are in their ranges all over the cell**, if those of the chart are, and the ends for `b`, `z` and the ways are worked out from these. -/
theorem all_inside {h g : ℝ} (hr : 0 ≤ r) (hs0 : w.s0 ∈ Icc u v) (hh : ∀ s ∈ Icc u v, |s - w.s0| ≤ h) (hg : 0 ≤ g) (hS : w.b1 ^ 2 + w.b2 ^ 2 ≤ g ^ 2)
    (h1 : bl ≤ w.b0 - (|w.tb| * h + r * g)) (h2 : w.b0 + (|w.tb| * h + r * g) ≤ bh) (ah : ∀ s ∈ Icc u v, ∀ k ∈ parts, k.1.Ahead C s)
    (hR : ∀ s ∈ Icc u v, ∀ k ∈ parts, k.1.InRange C s (R k)) (hJ : ∀ k ∈ parts, k.1.Ends C w h r bl bh (R k) (J k)) : AllInside C w parts R J bl bh u v r := by
  have hb : ∀ q ∈ w.region u v r, q.2.2 ∈ Icc bl bh := fun q hq => by
    have := abs_le.mp (b_reach hr hh hg hS q hq)
    exact ⟨by linarith [this.1], by linarith [this.2]⟩
  have off : ∀ q ∈ w.region u v r, q.1 ∈ Icc u v := by rintro q ⟨s, hs, x, y, hxy, rfl⟩; exact hs
  have one : ∀ {d lo hi : ℝ} {Y Y1 : Set ℝ}, ZEnds C w h r bl bh d Y Y1 lo hi → (∀ s ∈ Icc u v, C.ahead s d) → (∀ s ∈ Icc u v, C.y s d ∈ Y ∧ C.y1 s d ∈ Y1) →
      ∀ q ∈ w.region u v r, q.2.1 + q.2.2 * C.y q.1 d ∈ Icc lo hi := by
    rintro d lo hi Y Y1 ⟨Z1, U, hU, hZ, hS, e1, e2⟩ ah hy q hq
    have := abs_le.mp (z_reach hr hs0 hh hU hb ah hy hZ hS q hq)
    exact ⟨by linarith [this.1], by linarith [this.2]⟩
  refine fun q hq => ⟨hb q hq, fun k hk => ⟨hR _ (off q hq) k hk, ?_⟩⟩
  have hJ := hJ k hk
  have ah := fun s hs => ah s hs k hk
  have hR := fun s hs => hR s hs k hk
  obtain ⟨k, n⟩ := k
  cases k with
  | failedAt d => exact one hJ ah (fun s hs => ⟨(hR s hs).1, (hR s hs).2.1⟩) q hq
  | running d => exact one hJ ah (fun s hs => ⟨(hR s hs).1, (hR s hs).2.1⟩) q hq
  | failedBy d => exact one hJ ah (fun s hs => ⟨(hR s hs).1, (hR s hs).2.1⟩) q hq
  | failedBetween d e =>
    refine ⟨one hJ.1 (fun s hs => (C.later (ah s hs).1 (ah s hs).2).1) (fun s hs => ⟨(hR s hs).1.1, (hR s hs).1.2.1⟩) q hq, ⟨hJ.2.1.1, hJ.2.1.2 _ (hb q hq) _ (hR _ (off q hq)).2.1.1⟩,
      one hJ.2.2 (fun s hs => (ah s hs).1) (fun s hs => ⟨(hR s hs).2.2.1, (hR s hs).2.2.2.1⟩) q hq⟩

end Cell

/-! ## The ranges of the charts' numbers, from the ends of a cell -/

/-- The ways between two numbers in ranges. -/
def gapsOf (S T : Set ℝ) : Set ℝ := {x | ∃ s ∈ S, ∃ t ∈ T, x = s - t}

/-- **The far chart**, on a cell from `lo` to `hi`: the ranges between the values at the two ends. For two ages the derivatives of the way are also the way times a mean of `-c`,
or of `2 c^2`, for `c = x / (1 + s x)`. -/
noncomputable def farRange (lo hi : ℝ) (k : RowPart) : PartRange :=
  let Y d := Icc (farAge hi d) (farAge lo d)
  let Y1 d := uIcc (farAge1 lo d) (farAge1 hi d)
  let Y2 d := Icc (farAge2 hi d) (farAge2 lo d)
  match k with
  | .failedAt d => ⟨Y d, Y1 d, Y2 d, ∅, ∅, ∅, ∅, ∅, ∅, {o | ∃ c ∈ Icc (d / (1 + hi * d)) (d / (1 + lo * d)), o = c ^ 2}⟩
  | .running d | .failedBy d => ⟨Y d, Y1 d, Y2 d, ∅, ∅, ∅, ∅, ∅, ∅, ∅⟩
  | .failedBetween d e =>
    let W := {w | 0 < w ∧ w ∈ gapsOf (Y e) (Y d) ∧ (0 ≤ d → w ∈ Icc (farAge hi e - farAge hi d) (farAge lo e - farAge lo d))}
    let cs := Icc (d / (1 + hi * d)) (e / (1 + lo * e))
    ⟨Y e, Y1 e, Y2 e, W, {w1 | w1 ∈ gapsOf (Y1 e) (Y1 d) ∧ ∃ w ∈ W, ∃ c ∈ cs, w1 = w * -c}, {w2 | w2 ∈ gapsOf (Y2 e) (Y2 d) ∧ ∃ w ∈ W, ∃ c ∈ cs, w2 = w * (2 * c ^ 2)},
        Y d, Y1 d, Y2 d, ∅⟩

/-- The values of `r (1 - r)` for `r` between `r0` and `r1`, as they are worked out. -/
def bowRange (r0 r1 : ℝ) : Set ℝ := {t | min (r0 * (1 - r0)) (r1 * (1 - r1)) ≤ t ∧ t ≤ 1 / 4 ∧ (max r0 r1 ≤ 1 / 2 ∨ 1 / 2 ≤ min r0 r1 → t ≤ max (r0 * (1 - r0)) (r1 * (1 - r1)))}

/-- **The near chart**: with `r = v / (d + v)`, `v = e^(-q)`, the range between its values at the two ends. For two ages the derivatives of the way are also the way times a mean
of `r`, or of `-r (1 - 2 r)`. -/
noncomputable def nearRange (lo hi : ℝ) (k : RowPart) : PartRange :=
  let Y d := Icc (nearAge hi d) (nearAge lo d)
  let Y1 d := {y | -y ∈ uIcc (nearShare lo d) (nearShare hi d)}
  let Y2 d := bowRange (nearShare lo d) (nearShare hi d)
  match k with
  | .failedAt d => ⟨Y d, Y1 d, Y2 d, ∅, ∅, ∅, ∅, ∅, ∅, {o | -o ∈ Y2 d}⟩
  | .running d | .failedBy d => ⟨Y d, Y1 d, Y2 d, ∅, ∅, ∅, ∅, ∅, ∅, ∅⟩
  | .failedBetween d e =>
    let W := {w | 0 < w ∧ w ∈ gapsOf (Y e) (Y d) ∧ w ∈ Icc (nearAge lo e - nearAge lo d) (nearAge hi e - nearAge hi d)}
    let cs := Icc (min (nearShare lo e) (nearShare hi e)) (max (nearShare lo d) (nearShare hi d))
    ⟨Y e, Y1 e, Y2 e, W, {w1 | w1 ∈ gapsOf (Y1 e) (Y1 d) ∧ ∃ w ∈ W, ∃ c ∈ cs, w1 = w * c}, {w2 | w2 ∈ gapsOf (Y2 e) (Y2 d) ∧ ∃ w ∈ W, ∃ c ∈ cs, w2 = w * -(c * (1 - 2 * c))},
        Y d, Y1 d, Y2 d, ∅⟩

section Charts

variable {lo hi s : ℝ}

/-- **On a cell the far chart's numbers are in these ranges.** -/
theorem far_in_range {k : RowPart} (h1 : k.Ahead farAges lo) (h2 : k.Ahead farAges hi) (hs : s ∈ Icc lo hi) : k.InRange farAges s (farRange lo hi k) := by
  have three : ∀ {d : ℝ}, farAges.ahead lo d → farAges.ahead hi d → farAge s d ∈ Icc (farAge hi d) (farAge lo d) ∧ farAge1 s d ∈ uIcc (farAge1 lo d) (farAge1 hi d) ∧
      farAge2 s d ∈ Icc (farAge2 hi d) (farAge2 lo d) := fun a b => ⟨farAge_range a.2 b.2 hs, farAge1_range a.2 b.2 hs, farAge2_range a.2 b.2 hs⟩
  cases k with
  | failedAt d => exact ⟨(three h1 h2).1, (three h1 h2).2.1, (three h1 h2).2.2, _, farOwn_range h1.2 h2.2 hs, rfl⟩
  | running d => exact three h1 h2
  | failedBy d => exact three h1 h2
  | failedBetween d e =>
    obtain ⟨h1, hde⟩ := h1
    have h2 := h2.1
    have a := farAges.between h1 h2 hs
    have t1 := three h1 h2
    have t2 := three (farAges.later h1 hde).1 (farAges.later h2 hde).1
    have W : farAge s e - farAge s d ∈ {w | 0 < w ∧ w ∈ gapsOf (Icc (farAge hi e) (farAge lo e)) (Icc (farAge hi d) (farAge lo d)) ∧
        (0 ≤ d → w ∈ Icc (farAge hi e - farAge hi d) (farAge lo e - farAge lo d))} :=
      ⟨sub_pos.mpr (farAge_lt a.1 a.2 hde), ⟨_, t2.1, _, t1.1, rfl⟩, fun hd => farWay_range h1.1 hd hde hs⟩
    obtain ⟨x, hx, e1⟩ := farWay1_is a.1 a.2 hde
    obtain ⟨x', hx', e2⟩ := farWay2_is a.1 a.2 hde
    exact ⟨t2, ⟨W, ⟨⟨_, t2.2.1, _, t1.2.1, rfl⟩, _, W, _, farOwn_corner h1.1 h2.2 hs hx, e1⟩, ⟨⟨_, t2.2.2, _, t1.2.2, rfl⟩, _, W, _, farOwn_corner h1.1 h2.2 hs hx', e2⟩⟩, t1⟩

/-- **And the near chart's in these.** -/
theorem near_in_range {k : RowPart} (h1 : k.Ahead nearAges lo) (h2 : k.Ahead nearAges hi) (hs : s ∈ Icc lo hi) : k.InRange nearAges s (nearRange lo hi k) := by
  have three : ∀ {d : ℝ}, nearAges.ahead lo d → nearAges.ahead hi d → nearAge s d ∈ Icc (nearAge hi d) (nearAge lo d) ∧
      -nearShare s d ∈ {y | -y ∈ uIcc (nearShare lo d) (nearShare hi d)} ∧
      nearShare s d * (1 - nearShare s d) ∈ bowRange (nearShare lo d) (nearShare hi d) := fun a b =>
    ⟨nearAge_range a b hs, by rw [mem_ofPred_eq, neg_neg]; exact nearShare_range a b hs, bow_range (nearShare_range a b hs)⟩
  cases k with
  | failedAt d => exact ⟨(three h1 h2).1, (three h1 h2).2.1, (three h1 h2).2.2, show - -(nearShare s d * (1 - nearShare s d)) ∈ _ by rw [neg_neg]; exact (three h1 h2).2.2⟩
  | running d => exact three h1 h2
  | failedBy d => exact three h1 h2
  | failedBetween d e =>
    obtain ⟨h1, hde⟩ := h1
    have h2 := h2.1
    have a := nearAges.between h1 h2 hs
    have t1 := three h1 h2
    have t2 := three (nearAges.later h1 hde).1 (nearAges.later h2 hde).1
    have W : nearAge s e - nearAge s d ∈ {w | 0 < w ∧ w ∈ gapsOf (Icc (nearAge hi e) (nearAge lo e)) (Icc (nearAge hi d) (nearAge lo d)) ∧
        w ∈ Icc (nearAge lo e - nearAge lo d) (nearAge hi e - nearAge hi d)} :=
      ⟨sub_pos.mpr (nearAge_lt a hde), ⟨_, t2.1, _, t1.1, rfl⟩, nearWay_range h2 hde hs⟩
    obtain ⟨x, hx, e1⟩ := nearWay1_is a hde
    obtain ⟨x', hx', e2⟩ := nearWay2_is a hde
    exact ⟨t2, ⟨W, ⟨⟨_, t2.2.1, _, t1.2.1, rfl⟩, _, W, _, nearShare_corner h2 hs hx, e1⟩, ⟨⟨_, t2.2.2, _, t1.2.2, rfl⟩, _, W, _, nearShare_corner h2 hs hx', e2⟩⟩, t1⟩

end Charts

/-! ## The data on a cell of either chart -/

section Data

variable {rows : List OffsetRow} {x1 : ℝ}

lemma allParts_ahead {C : ChartAges} {s : ℝ} {on : ℝ → Prop} [DecidablePred on] (H : OffsetData rows x1) (h0 : ∀ d, 0 ≤ d → C.ahead s d) (hon : ∀ d, on d → C.ahead s d) :
    ∀ k ∈ allParts rows x1 on, k.1.Ahead C s := fun k hk => by
  obtain ⟨row, hrow, hk⟩ := List.mem_flatMap.mp hk
  exact OffsetRow.parts_ahead (H.legal row hrow) hon (known_ahead H h0 row hrow) k hk

variable {on : ℝ → Prop} [DecidablePred on]

/-- **On a cell of the far chart the log-likelihood is the sum over the parts**, where each age that the offset is before at its start is one of those (`on`) that it is before
all over it. -/
theorem far_on_cell (H : OffsetData rows x1) {u v : ℝ} (hu : 0 ≤ u) (hon : ∀ d, on d → 0 < 1 + v * d) (none : ∀ row ∈ rows, ∀ t, row.HasAge t → 0 < 1 + u * (t - x1) → on (t - x1)) :
    ∀ s ∈ Icc u v, ∀ a b, 0 < b → farLogLik rows x1 s a b = partsLogLik farAges (allParts rows x1 on) (s, a, b) := fun s hs a b hb => by
  refine far_is_parts H (hu.trans hs.1) hb fun row hrow t ht => ⟨fun h => ?_, fun h => none row hrow t ht ?_⟩
  · have h := hon _ h
    rcases le_or_gt 0 (t - x1) with h0 | h0
    · have := mul_nonneg (hu.trans hs.1) h0; linarith
    · have := mul_le_mul_of_nonpos_right hs.2 h0.le; linarith
  · rcases le_or_gt 0 (t - x1) with h0 | h0
    · have := mul_nonneg hu h0; linarith
    · have := mul_le_mul_of_nonpos_right hs.1 h0.le; linarith

/-- The same on a cell of the near chart. -/
theorem near_on_cell (H : OffsetData rows x1) {u v : ℝ} (hon : ∀ d, on d → 0 < d + exp (-v)) (none : ∀ row ∈ rows, ∀ t, row.HasAge t → 0 < t - x1 + exp (-u) → on (t - x1)) :
    ∀ s ∈ Icc u v, ∀ a b, 0 < b → nearLogLik rows x1 s a b = partsLogLik nearAges (allParts rows x1 on) (s, a, b) := fun s hs a b hb => by
  have e1 : exp (-v) ≤ exp (-s) := exp_le_exp.mpr (by linarith [hs.2])
  have e2 : exp (-s) ≤ exp (-u) := exp_le_exp.mpr (by linarith [hs.1])
  exact near_is_parts H hb fun row hrow t ht => ⟨fun h => by linarith [hon _ h], fun h => none row hrow t ht (by linarith)⟩

variable {w : Frame} {J : RowPart × ℝ → HazardRange} {u v h r g bl bh m k B1 B2 : ℝ}

/-- **A cell of the far chart**, `0 ≤ u ≤ s ≤ v`, for data of all four kinds, with late entry or without. Let the ends for `b`, for each `z` and for each way be worked out from
the ranges of the chart's numbers (`farRange`), and `m`, `k`, `B1` and `B2` from the formulas for all numbers in these ranges. Then the partial derivatives are those of the sum
over the rows, and these are bounds of its second derivatives, as the general theorem on a cell asks.

`on` says which ages the offset is before all over the cell. An age that it passes, or comes near, can be left out: then the sum is over the others (a unit found failed between
two ages of which the earlier is left out is one found failed by the later), and what such rows add is bounded apart. -/
theorem far_cell (H : OffsetData rows x1) (hon : ∀ d, on d → 0 < 1 + v * d) (hu : 0 ≤ u) (hr : 0 ≤ r) (hs0 : w.s0 ∈ Icc u v) (hh : ∀ s ∈ Icc u v, |s - w.s0| ≤ h) (hg : 0 ≤ g)
    (hS : w.b1 ^ 2 + w.b2 ^ 2 ≤ g ^ 2)
    (h1 : bl ≤ w.b0 - (|w.tb| * h + r * g)) (h2 : w.b0 + (|w.tb| * h + r * g) ≤ bh)
    (ends : ∀ k ∈ allParts rows x1 on, k.1.Ends farAges w h r bl bh (farRange u v k.1) (J k))
    (hw : WorkedOut w (allParts rows x1 on) (fun k => farRange u v k.1) J bl bh m k B1 B2) :
    (partsPartials farAges (allParts rows x1 on)).Of (fun s a b => partsLogLik farAges (allParts rows x1 on) (s, a, b)) (w.region u v r) ∧
      CellBounds w (partsPartials farAges (allParts rows x1 on)) u v r m k B1 B2 := by
  have huv := hs0.1.trans hs0.2
  have ah : ∀ s ∈ Icc u v, ∀ k ∈ allParts rows x1 on, k.1.Ahead farAges s := fun s hs => by
    refine allParts_ahead (C := farAges) H (fun d hd => ⟨hu.trans hs.1, ?_⟩) fun d hd => ⟨hu.trans hs.1, ?_⟩
    · have := mul_nonneg (hu.trans hs.1) hd; linarith
    · have hd := hon d hd
      rcases le_or_gt 0 d with h0 | h0
      · have := mul_nonneg (hu.trans hs.1) h0; linarith
      · have := mul_le_mul_of_nonpos_right hs.2 h0.le; linarith
  have inside := all_inside hr hs0 hh hg hS h1 h2 ah (fun s hs k hk => far_in_range (ah u ⟨le_rfl, huv⟩ k hk) (ah v ⟨huv, le_rfl⟩ k hk) hs) ends
  have off : ∀ q ∈ w.region u v r, q.1 ∈ Icc u v := by rintro q ⟨s, hs, x, y, hxy, rfl⟩; exact hs
  exact ⟨parts_partials _ (fun q hq => hw.up.trans_le (inside q hq).1.1) fun q hq => ah _ (off q hq), cell_bounds inside hw⟩

/-- **And a cell of the near chart.** -/
theorem near_cell (H : OffsetData rows x1) (hon : ∀ d, on d → 0 < d + exp (-v)) (hr : 0 ≤ r) (hs0 : w.s0 ∈ Icc u v) (hh : ∀ s ∈ Icc u v, |s - w.s0| ≤ h) (hg : 0 ≤ g)
    (hS : w.b1 ^ 2 + w.b2 ^ 2 ≤ g ^ 2)
    (h1 : bl ≤ w.b0 - (|w.tb| * h + r * g)) (h2 : w.b0 + (|w.tb| * h + r * g) ≤ bh)
    (ends : ∀ k ∈ allParts rows x1 on, k.1.Ends nearAges w h r bl bh (nearRange u v k.1) (J k))
    (hw : WorkedOut w (allParts rows x1 on) (fun k => nearRange u v k.1) J bl bh m k B1 B2) :
    (partsPartials nearAges (allParts rows x1 on)).Of (fun s a b => partsLogLik nearAges (allParts rows x1 on) (s, a, b)) (w.region u v r) ∧
      CellBounds w (partsPartials nearAges (allParts rows x1 on)) u v r m k B1 B2 := by
  have huv := hs0.1.trans hs0.2
  have ah : ∀ s ∈ Icc u v, ∀ k ∈ allParts rows x1 on, k.1.Ahead nearAges s := fun s hs => by
    have e1 : exp (-v) ≤ exp (-s) := exp_le_exp.mpr (by linarith [hs.2])
    exact allParts_ahead (C := nearAges) H (fun d hd => add_pos_of_nonneg_of_pos hd (exp_pos _)) fun d hd => lt_of_lt_of_le (hon d hd) (by linarith)
  have inside := all_inside hr hs0 hh hg hS h1 h2 ah (fun s hs k hk => near_in_range (ah u ⟨le_rfl, huv⟩ k hk) (ah v ⟨huv, le_rfl⟩ k hk) hs) ends
  have off : ∀ q ∈ w.region u v r, q.1 ∈ Icc u v := by rintro q ⟨s, hs, x, y, hxy, rfl⟩; exact hs
  exact ⟨parts_partials _ (fun q hq => hw.up.trans_le (inside q hq).1.1) fun q hq => ah _ (off q hq), cell_bounds inside hw⟩

/-- The slopes at the middle, from which `f` and the slope of the profile there are worked out: those of the rows, in the directions across the line and along it. -/
lemma slopes_are (C : ChartAges) (parts : List (RowPart × ℝ)) (w : Frame) (s a b : ℝ) :
    w.across1 (partsPartials C parts) s a b = partsFirst C parts (s, a, b) w.out1 ∧ w.across2 (partsPartials C parts) s a b = partsFirst C parts (s, a, b) w.out2 ∧
      w.along (partsPartials C parts) s a b = partsFirst C parts (s, a, b) w.line := by
  refine ⟨?_, ?_, ?_⟩ <;> rw [parts_first_expand] <;> simp only [Frame.across1, Frame.across2, Frame.along, Frame.out1, Frame.out2, Frame.line, partsPartials] <;> ring

end Data

/-! ## The formulas, written out -/

section Formulas

variable (v : RowNumbers) (b : ℝ) (w : Frame)

/-- For a row with one age, minus the second derivative across the line is `A U²`, `U = S_a + S_b y`; the mixed one is `p S_b y' - A z' U`, `z' = T_a + T_b y + b y'`; and that
along the line is `p z'' - A z'²`, `z'' = 2 T_b y' + b y''`. -/
lemma one_age_formulas (y y1 y2 p A : ℝ) :
    -(RowNumbers.second ⟨y, y1, y2, 0, 0, 0, 0, 0, 0, p, 0, 0, A⟩ b w.out1 w.out1) = A * (w.a1 + w.b1 * y) ^ 2 ∧
    -(RowNumbers.second ⟨y, y1, y2, 0, 0, 0, 0, 0, 0, p, 0, 0, A⟩ b w.out1 w.out2) = A * ((w.a1 + w.b1 * y) * (w.a2 + w.b2 * y)) ∧
    RowNumbers.second ⟨y, y1, y2, 0, 0, 0, 0, 0, 0, p, 0, 0, A⟩ b w.out1 w.line = p * (w.b1 * y1) - A * ((w.ta + w.tb * y + b * y1) * (w.a1 + w.b1 * y)) ∧
    RowNumbers.second ⟨y, y1, y2, 0, 0, 0, 0, 0, 0, p, 0, 0, A⟩ b w.line w.line = p * (2 * w.tb * y1 + b * y2) - A * (w.ta + w.tb * y + b * y1) ^ 2 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> simp only [RowNumbers.second, RowNumbers.bent, RowNumbers.slope, goes, goes2, Frame.out1, Frame.out2, Frame.line] <;> ring

/-- For one with two ages minus the second derivative in a direction is a sum of squares, less the slope times how the ways themselves bend. -/
lemma two_ages_formula (ξ : ℝ × ℝ × ℝ) :
    -(v.second b ξ ξ) = v.u * goes 1 b v.x v.x1 ξ ^ 2 + v.A * (goes 1 b v.y v.y1 ξ + v.k * goes 0 b v.w v.w1 ξ) ^ 2 + v.k * (1 + v.k) * v.p * goes 0 b v.w v.w1 ξ ^ 2 -
      v.slope (goes2 b v.y1 v.y2 ξ ξ) (goes2 b v.w1 v.w2 ξ ξ) (goes2 b v.x1 v.x2 ξ ξ) := by
  simp only [RowNumbers.second, RowNumbers.bent]; ring

/-- What a failure at a known age has beside: `S_b² / b²` across, `-T_b S_b / b²` mixed, and along the line what the chart adds less `T_b² / b²`. -/
lemma own_formulas (o d : ℝ) : -(RowPart.failedAt d).ownSecond o b w.out1 w.out1 = w.b1 ^ 2 / b ^ 2 ∧ (RowPart.failedAt d).ownSecond o b w.out1 w.line = -(w.tb * w.b1 / b ^ 2) ∧
    (RowPart.failedAt d).ownSecond o b w.line w.line = o - w.tb ^ 2 / b ^ 2 := by
  refine ⟨?_, ?_, ?_⟩ <;> simp only [RowPart.ownSecond, Frame.out1, Frame.line] <;> ring

end Formulas

/-! ## What the ages that are left out add -/

/-- What an entry at an age that is left out adds, with `H` the cumulative hazard. -/
def leftOutEntry (H : ℝ → ℝ) (x1 : ℝ) (on : ℝ → Prop) [DecidablePred on] : WithBot ℝ → ℝ
  | ⊥ => 0
  | (p : ℝ) => if on (p - x1) then 0 else H p

/-- What a row adds beside its parts, where `on` leaves out an age of it, with `H` the cumulative hazard: `H` at an entry, `-H` at the age of a running unit, and for a unit found
failed between two ages, of which the earlier is left out, what its term is more than that of one found failed by the later. It is 0 once the offset has passed the age, as `H`
is. -/
noncomputable def OffsetRow.leftOut (H : ℝ → ℝ) (x1 : ℝ) (on : ℝ → Prop) [DecidablePred on] (row : OffsetRow) : ℝ :=
  row.n * leftOutEntry H x1 on row.l +
    match row.seen with
    | .failedAt _ => 0
    | .running x => if on (x - x1) then 0 else row.n * -H x
    | .failedBy x =>
      match row.l with
      | ⊥ => 0
      | (p : ℝ) => if on (p - x1) then 0 else row.n * (log (exp (-H p) - exp (-H x)) - log (1 - exp (-H x)))
    | .failedBetween u v => if on (u - x1) then 0 else row.n * (log (exp (-H u) - exp (-H v)) - log (1 - exp (-H v)))

section Left

variable {C : ChartAges} {s x1 a b : ℝ} {on ah : ℝ → Prop} [DecidablePred on] [DecidablePred ah]

lemma entry_sum (hah : ∀ d, on d → ah d) (row : OffsetRow) :
    ((row.entryPart x1 ah).map fun k => k.2 * k.1.value C (s, a, b)).sum = ((row.entryPart x1 on).map fun k => k.2 * k.1.value C (s, a, b)).sum +
      row.n * leftOutEntry (C.cum s x1 a b ah) x1 on row.l := by
  unfold OffsetRow.entryPart
  generalize row.l = l
  induction l with
  | bot => simp [leftOutEntry]
  | coe p =>
    by_cases h : on (p - x1)
    · simp only [ite_eq_left h, ite_eq_left (hah _ h), leftOutEntry, mul_zero, add_zero]
    · by_cases h' : ah (p - x1)
      · simp only [ite_eq_right h, ite_eq_left h', leftOutEntry, ChartAges.cum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value]; ring
      · simp only [ite_eq_right h, ite_eq_right h', leftOutEntry, ChartAges.cum, List.map_nil, List.sum_nil, mul_zero, add_zero]

/-- The parts at all the ages that the offset is before (`ah`) are those at the ages `on` and what the others add. -/
lemma OffsetRow.parts_split (hah : ∀ d, on d → ah d) {row : OffsetRow} (known : ∀ x : ℝ, row.knownBy = x → ah (x - x1)) :
    ((row.parts x1 ah).map fun k => k.2 * k.1.value C (s, a, b)).sum = ((row.parts x1 on).map fun k => k.2 * k.1.value C (s, a, b)).sum + row.leftOut (C.cum s x1 a b ah) x1 on := by
  unfold OffsetRow.knownBy at known
  unfold OffsetRow.parts OffsetRow.leftOut
  rw [List.map_append, List.sum_append, List.map_append, List.sum_append, entry_sum hah row]
  have pair : ∀ {u v : ℝ}, ah (v - x1) → ¬on (u - x1) → ((if ah (u - x1) then [(RowPart.failedBetween (u - x1) (v - x1), row.n)]
      else [(.failedBy (v - x1), row.n)] : List (RowPart × ℝ)).map fun k => k.2 * k.1.value C (s, a, b)).sum =
      ((if on (u - x1) then [(RowPart.failedBetween (u - x1) (v - x1), row.n)] else [(.failedBy (v - x1), row.n)] : List (RowPart × ℝ)).map fun k => k.2 * k.1.value C (s, a, b)).sum +
        row.n * (log (exp (-C.cum s x1 a b ah u) - exp (-C.cum s x1 a b ah v)) - log (1 - exp (-C.cum s x1 a b ah v))) := fun {u v} hv h => by
    by_cases h' : ah (u - x1)
    · simp only [ite_eq_right h, ite_eq_left h', ite_eq_left hv, ChartAges.cum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value]; ring
    · simp only [ite_eq_right h, ite_eq_right h', ite_eq_left hv, ChartAges.cum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value, neg_zero, exp_zero]; ring
  have same : ∀ {A E B X Y : ℝ}, A = B + X → A + (E + Y) = B + E + (Y + X) := fun h => by rw [h]; ring
  refine same ?_
  unfold OffsetRow.seenPart
  cases e : row.seen with
  | failedAt x => simp only [add_zero]
  | running x =>
    by_cases h : on (x - x1)
    · simp only [ite_eq_left h, ite_eq_left (hah _ h), add_zero]
    · by_cases h' : ah (x - x1)
      · simp only [ite_eq_right h, ite_eq_left h', ChartAges.cum, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, RowPart.value]; ring
      · simp only [ite_eq_right h, ite_eq_right h', ChartAges.cum, List.map_nil, List.sum_nil, neg_zero, mul_zero, add_zero]
  | failedBy x =>
    rw [e] at known
    generalize row.l = l
    induction l with
    | bot => simp only [add_zero]
    | coe p =>
      by_cases h : on (p - x1)
      · simp only [ite_eq_left h, ite_eq_left (hah _ h), add_zero]
      · simp only [ite_eq_right h]
        have := pair (known x rfl) h
        simp only [ite_eq_right h] at this
        exact this
  | failedBetween u v =>
    rw [e] at known
    by_cases h : on (u - x1)
    · simp only [ite_eq_left h, ite_eq_left (hah _ h), add_zero]
    · simp only [ite_eq_right h]
      have := pair (known v rfl) h
      simp only [ite_eq_right h] at this
      exact this

lemma split_sum {κ ι : Type*} {l : List ι} {f f' : κ → ℝ} {p p' : ι → List κ} {X : ι → ℝ} (h : ∀ i ∈ l, ((p i).map f).sum = ((p' i).map f').sum + X i) :
    ((l.flatMap p).map f).sum = ((l.flatMap p').map f').sum + (l.map X).sum := by
  induction l with
  | nil => simp
  | cons i l ih =>
    simp only [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons]
    rw [h i List.mem_cons_self, ih fun j hj => h j (List.mem_cons_of_mem _ hj)]; ring

/-- **The far chart is the sum over the parts and what the ages that are left out add**, at every `s ≥ 0` at which the offset is before the ages `on`: also where it passes one of
the others. -/
theorem far_split {rows : List OffsetRow} (H : OffsetData rows x1) (hs : 0 ≤ s) (hb : 0 < b) (hon : ∀ d, on d → 0 < 1 + s * d) :
    farLogLik rows x1 s a b = partsLogLik farAges (allParts rows x1 on) (s, a, b) + (rows.map (OffsetRow.leftOut (farCum x1 s a b) x1 on)).sum := by
  rw [far_is_parts (on := fun d => 0 < 1 + s * d) H hs hb fun _ _ _ _ => Iff.rfl]
  exact split_sum fun row hrow => OffsetRow.parts_split (C := farAges) (ah := fun d => 0 < 1 + s * d) hon fun x e =>
    (known_ahead (C := farAges) (s := s) H (fun d hd => ⟨hs, by have := mul_nonneg hs hd; linarith⟩) row hrow x e).2

/-- **So is the near chart.** -/
theorem near_split {rows : List OffsetRow} (H : OffsetData rows x1) (hb : 0 < b) (hon : ∀ d, on d → 0 < d + exp (-s)) :
    nearLogLik rows x1 s a b = partsLogLik nearAges (allParts rows x1 on) (s, a, b) + (rows.map (OffsetRow.leftOut (nearCum x1 s a b) x1 on)).sum := by
  rw [near_is_parts (on := fun d => 0 < d + exp (-s)) H hb fun _ _ _ _ => Iff.rfl]
  exact split_sum fun row hrow => OffsetRow.parts_split (C := nearAges) (ah := fun d => 0 < d + exp (-s)) hon fun x e =>
    known_ahead (C := nearAges) (s := s) H (fun d hd => add_pos_of_nonneg_of_pos hd (exp_pos _)) row hrow x e

end Left

/-! ## The unit of the ages -/

/-- What is seen, with the ages in units of `c`. -/
noncomputable def Seen.inUnits (c : ℝ) : Seen → Seen
  | .failedAt x => .failedAt (x / c)
  | .running x => .running (x / c)
  | .failedBy x => .failedBy (x / c)
  | .failedBetween u v => .failedBetween (u / c) (v / c)

/-- A row with its ages in units of `c`. -/
noncomputable def OffsetRow.inUnits (c : ℝ) (row : OffsetRow) : OffsetRow := ⟨row.seen.inUnits c, row.l.map (· / c), row.r.map (· / c), row.n⟩

/-- The count of a row if it is of failures at a known age. -/
def OffsetRow.knownFailures (row : OffsetRow) : ℝ := match row.seen with
  | .failedAt _ => row.n
  | _ => 0

lemma value_units {c g0 : ℝ} {g g' H H' : ℝ → ℝ} (hg : ∀ t, g' (t / c) = g t + g0) (hH : ∀ t, H' (t / c) = H t) (row : OffsetRow) :
    (row.inUnits c).value g' (since H' (row.inUnits c).l) = row.value g (since H row.l) + g0 * row.knownFailures := by
  obtain ⟨seen, l, r, n⟩ := row
  have hs : ∀ t, since H' (l.map (· / c)) (t / c) = since H l t := fun t => by
    unfold since
    rw [hH]; congr 1
    induction l with
    | bot => rfl
    | coe p => exact hH p
  cases seen <;> simp only [OffsetRow.inUnits, Seen.inUnits, OffsetRow.value, OffsetRow.knownFailures, hs, hg] <;> ring

/-- **The unit of the ages in the far chart**: with the ages in units of `c` the log-likelihood at `(s c, a, b c)` is that at `(s, a, b)` and a constant. -/
theorem far_units (rows : List OffsetRow) {c s b : ℝ} (hc : 0 < c) (hb : 0 < b) (x1 a : ℝ) :
    farLogLik (rows.map (OffsetRow.inUnits c)) (x1 / c) (s * c) a (b * c) = farLogLik rows x1 s a b + log c * (rows.map OffsetRow.knownFailures).sum := by
  have e1 : ∀ t, s * c * (t / c - x1 / c) = s * (t - x1) := fun t => by field_simp
  have e2 : ∀ t, farAge (s * c) (t / c - x1 / c) = farAge s (t - x1) / c := fun t => by
    unfold farAge
    rw [e1]
    by_cases h : s = 0
    · subst h; simp only [zero_mul, ite_true]; ring
    · rw [ite_eq_right h, ite_eq_right (mul_ne_zero h hc.ne')]; field_simp
  unfold farLogLik
  rw [List.map_map, ← List.sum_map_mul_left, ← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun row _ => value_units (fun t => ?_) (fun t => ?_) row
  · unfold farHaz
    rw [e1, e2, log_mul hb.ne' hc.ne']; field_simp; ring
  · unfold farCum
    rw [e1, e2, show b * c * (farAge s (t - x1) / c) = b * farAge s (t - x1) by field_simp]

/-- **And in the near one**, where `q` is more by `log c` and `a` by `b log c`. -/
theorem near_units (rows : List OffsetRow) {c : ℝ} (hc : 0 < c) (x1 q a b : ℝ) (H : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x) :
    nearLogLik (rows.map (OffsetRow.inUnits c)) (x1 / c) (q + log c) (a + b * log c) b = nearLogLik rows x1 q a b + log c * (rows.map OffsetRow.knownFailures).sum := by
  have e1 : ∀ t, t / c - x1 / c + exp (-(q + log c)) = (t - x1 + exp (-q)) / c := fun t => by
    rw [neg_add, exp_add, exp_neg (log c), exp_log hc]; field_simp
  have e2 : ∀ t, 0 < t - x1 + exp (-q) → nearAge (q + log c) (t / c - x1 / c) = nearAge q (t - x1) - log c := fun t ht => by
    unfold nearAge; rw [e1, log_div ht.ne' hc.ne']
  have cum : ∀ t, nearCum (x1 / c) (q + log c) (a + b * log c) b (t / c) = nearCum x1 q a b t := fun t => by
    unfold nearCum
    rw [e1]
    by_cases h : 0 < t - x1 + exp (-q)
    · rw [ite_eq_left h, ite_eq_left (div_pos h hc), e2 t h]; congr 1; ring
    · rw [ite_eq_right h, ite_eq_right (fun h' => h (by have := mul_pos h' hc; rwa [div_mul_cancel₀ _ hc.ne'] at this))]
  unfold nearLogLik
  rw [List.map_map, ← List.sum_map_mul_left, ← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun row hrow => ?_
  have k := value_units (c := c) (g0 := log c) (g := nearHaz x1 q a b) (g' := fun t => nearHaz x1 q a b (t * c) + log c) (H := nearCum x1 q a b)
      (H' := nearCum (x1 / c) (q + log c) (a + b * log c) b)
    (fun t => by rw [div_mul_cancel₀ _ hc.ne']) cum row
  rw [← k]
  refine value_congr (fun x e => ?_) fun t => rfl
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt t =>
    obtain rfl : t / c = x := by simpa [OffsetRow.inUnits, Seen.inUnits] using e
    have ht : 0 < t - x1 + exp (-q) := by have := H _ hrow t rfl; have := exp_pos (-q); linarith
    unfold nearHaz
    rw [e2 t ht, div_mul_cancel₀ _ hc.ne']; ring
  | running t => simp [OffsetRow.inUnits, Seen.inUnits] at e
  | failedBy t => simp [OffsetRow.inUnits, Seen.inUnits] at e
  | failedBetween u v => simp [OffsetRow.inUnits, Seen.inUnits] at e

/-! ## The log-likelihood itself on a cell -/

lemma Partials.Of.congr {d : Partials} {L L' : ℝ → ℝ → ℝ → ℝ} {K : Set (ℝ × ℝ × ℝ)} (h : d.Of L K) (e : ∀ p ∈ K, L' p.1 p.2.1 p.2.2 = L p.1 p.2.1 p.2.2) : d.Of L' K :=
  ⟨fun p hp => (h.once p hp).congr e (e p hp), h.ofS, h.ofA, h.ofB⟩

section Whole

variable {rows : List OffsetRow} {x1 : ℝ} {on : ℝ → Prop} [DecidablePred on] {w : Frame} {J : RowPart × ℝ → HazardRange} {u v r bl bh m k B1 B2 : ℝ}

/-- **Where the offset passes no age on the cell the partial derivatives of `far_cell` are those of the log-likelihood itself.** (That `b > 0` on it is one of the checks of the
cell.) -/
theorem far_whole (H : OffsetData rows x1) (hu : 0 ≤ u) (hon : ∀ d, on d → 0 < 1 + v * d) (none : ∀ row ∈ rows, ∀ t, row.HasAge t → 0 < 1 + u * (t - x1) → on (t - x1))
    (h : (partsPartials farAges (allParts rows x1 on)).Of (fun s a b => partsLogLik farAges (allParts rows x1 on) (s, a, b)) (w.region u v r) ∧
      CellBounds w (partsPartials farAges (allParts rows x1 on)) u v r m k B1 B2) :
    (partsPartials farAges (allParts rows x1 on)).Of (farLogLik rows x1) (w.region u v r) := by
  refine h.1.congr ?_
  rintro q ⟨s, hs, x, y, hxy, rfl⟩
  exact far_on_cell H hu hon none s hs _ _ (h.2.up s hs x y hxy)

/-- The same in the near chart. -/
theorem near_whole (H : OffsetData rows x1) (hon : ∀ d, on d → 0 < d + exp (-v)) (none : ∀ row ∈ rows, ∀ t, row.HasAge t → 0 < t - x1 + exp (-u) → on (t - x1))
    (h : (partsPartials nearAges (allParts rows x1 on)).Of (fun s a b => partsLogLik nearAges (allParts rows x1 on) (s, a, b)) (w.region u v r) ∧
      CellBounds w (partsPartials nearAges (allParts rows x1 on)) u v r m k B1 B2) :
    (partsPartials nearAges (allParts rows x1 on)).Of (nearLogLik rows x1) (w.region u v r) := by
  refine h.1.congr ?_
  rintro q ⟨s, hs, x, y, hxy, rfl⟩
  exact near_on_cell H hon none s hs _ _ (h.2.up s hs x y hxy)

end Whole

/-! ## One top at each offset -/

section Tops

variable {rows : List OffsetRow} {x1 : ℝ}

/-- **With all units watched from the start the log-likelihood in the far chart has what the theorem on a cell asks at each `s ≥ 0`**, with `offsetProfile` as the highest value.
Rows of all four kinds. -/
theorem far_one_top (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) {s : ℝ} (hs : 0 ≤ s) : OneTop (farLogLik rows x1) (offsetProfile rows x1) s :=
  .of_concave (far_concave H start hs) fun _ _ hb best => profile_at_best H hs hb best

/-- And in the near chart at each `q`. -/
theorem near_one_top (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) (q : ℝ) : OneTop (nearLogLik rows x1) (fun q => offsetProfile rows x1 (exp q)) q :=
  .of_concave (near_concave H start q) fun _ _ hb best => profile_at_best_near H hb best

variable (H : OffsetData rows x1) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
include H hf hd

/-- At a held offset before all known failures a top in the scale and the shape is higher than every other scale and shape, on failures and running units with late entry. -/
lemma late_top {gamma alpha beta : ℝ} (hg : gamma < x1) (ha : 0 < alpha) (hb : 0 < beta)
    (ht : ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), offsetLogLik rows gamma p.1 p.2 ≤ offsetLogLik rows gamma alpha beta) :
    ∀ a b : ℝ, 0 < a → 0 < b → (a, b) ≠ (alpha, beta) → offsetLogLik rows gamma a b < offsetLogLik rows gamma alpha beta := by
  have e := H.after hg
  have hg : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → gamma < x := fun row hrow x hx => by
    have := e row hrow
    unfold OffsetRow.After OffsetRow.knownBy at this
    rw [hx] at this
    exact WithTop.coe_lt_coe.mp this
  have top : IsTop (rows.map (OffsetRow.less gamma)) alpha beta := by
    refine ⟨ha, hb, ?_⟩
    have pos : ∀ᶠ p : ℝ × ℝ in 𝓝 (alpha, beta), 0 < p.2 := continuousAt_snd.eventually (lt_mem_nhds hb)
    filter_upwards [ht, pos] with p h1 h2
    rw [← offsetLogLik_less h2 e, ← offsetLogLik_less hb e]; exact h1
  intro a b ha' hb' hne
  rw [offsetLogLik_less hb' e, offsetLogLik_less hb e]
  exact top_is_best_followed (moved_legal H.legal hf hg).1 (moved_legal H.legal hf hg).2 (moved_failure hd gamma) top a b ha' hb' hne

/-- **With late entry the same is so on failures and units still running, of which one failed, at each `s > 0` of the far chart** (Theorem 8a). -/
theorem far_one_top_late {s : ℝ} (hs : 0 < s) : OneTop (farLogLik rows x1) (offsetProfile rows x1) s := by
  have hg : x1 - 1 / s < x1 := by have := one_div_pos.mpr hs; linarith
  have strict : ∀ a b, 0 < b → IsLocalMax (fun t : ℝ × ℝ => farLogLik rows x1 s t.1 t.2) (a, b) → ∀ a' b', 0 < b' →
      (a', b') ≠ (a, b) → farLogLik rows x1 s a' b' < farLogLik rows x1 s a b := by
    intro a b hb hm a' b' hb' hne
    have back : ∀ {a b : ℝ}, 0 < b → -(b / s * log (s * farScale s a b)) = a ∧ b / s * s = b := fun {a b} hb => by
      refine ⟨?_, by field_simp⟩
      rw [show s * farScale s a b = exp (-(s * a / b)) by unfold farScale; field_simp, log_exp]; field_simp
    have hA := farScale_pos hs a b
    have cont : ContinuousAt (fun p : ℝ × ℝ => (-(p.2 * log (s * p.1)), p.2 * s)) (farScale s a b, b / s) := by
      have : s * farScale s a b ≠ 0 := (mul_pos hs hA).ne'
      fun_prop (disch := assumption)
    have near : ∀ᶠ p : ℝ × ℝ in 𝓝 (farScale s a b, b / s), farLogLik rows x1 s (-(p.2 * log (s * p.1))) (p.2 * s) ≤ farLogLik rows x1 s a b := by
      have := cont.tendsto
      simp only [(back (a := a) hb).1, (back (a := a) hb).2] at this
      exact this.eventually hm
    have pos : ∀ᶠ p : ℝ × ℝ in 𝓝 (farScale s a b, b / s), 0 < p.1 ∧ 0 < p.2 :=
      (continuousAt_fst.eventually (lt_mem_nhds hA)).and (continuousAt_snd.eventually (lt_mem_nhds (div_pos hb hs)))
    rw [far_is_offset H hs hb', far_is_offset H hs hb]
    refine late_top H hf hd hg hA (div_pos hb hs) ?_ _ _ (farScale_pos hs a' b') (div_pos hb' hs) fun e => hne ?_
    · filter_upwards [near, pos] with p h1 h2
      rwa [offset_is_far H hs h2.1 h2.2, ← far_is_offset H hs hb]
    · obtain ⟨e1, e2⟩ := Prod.mk.inj e
      have k := back (a := a') hb'
      rw [e1, e2, (back (a := a) hb).1, (back (a := a) hb).2] at k
      rw [k.1, k.2]
  refine .of_one (fun a b hb hm a' b' hb' => ?_) (fun a b a' b' hb hb' hm hm' => ?_) fun a b hb best => profile_at_best H hs.le hb best
  · by_cases e : (a', b') = (a, b)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj e; exact le_rfl
    · exact (strict a b hb hm a' b' hb' e).le
  · by_contra e
    exact lt_asymm (strict a b hb hm a' b' hb' e) (strict a' b' hb' hm' a b hb (Ne.symm e))

/-- And at each `q` of the near chart. -/
theorem near_one_top_late (q : ℝ) : OneTop (nearLogLik rows x1) (fun q => offsetProfile rows x1 (exp q)) q := by
  have hg : x1 - exp (-q) < x1 := by have := exp_pos (-q); linarith
  have strict : ∀ a b, 0 < b → IsLocalMax (fun t : ℝ × ℝ => nearLogLik rows x1 q t.1 t.2) (a, b) → ∀ a' b', 0 < b' →
      (a', b') ≠ (a, b) → nearLogLik rows x1 q a' b' < nearLogLik rows x1 q a b := by
    intro a b hb hm a' b' hb' hne
    have back : ∀ {a b : ℝ}, 0 < b → -(b * log (exp (-(a / b)))) = a := fun {a b} hb => by rw [log_exp]; field_simp
    have hA := exp_pos (-(a / b))
    have cont : ContinuousAt (fun p : ℝ × ℝ => (-(p.2 * log p.1), p.2)) (exp (-(a / b)), b) := by
      have : exp (-(a / b)) ≠ 0 := hA.ne'
      fun_prop (disch := assumption)
    have near : ∀ᶠ p : ℝ × ℝ in 𝓝 (exp (-(a / b)), b), nearLogLik rows x1 q (-(p.2 * log p.1)) p.2 ≤ nearLogLik rows x1 q a b := by
      have := cont.tendsto
      simp only [back hb] at this
      exact this.eventually hm
    have pos : ∀ᶠ p : ℝ × ℝ in 𝓝 (exp (-(a / b)), b), 0 < p.1 ∧ 0 < p.2 :=
      (continuousAt_fst.eventually (lt_mem_nhds hA)).and (continuousAt_snd.eventually (lt_mem_nhds hb))
    rw [near_is_offset H hb', near_is_offset H hb]
    refine late_top H hf hd hg hA hb ?_ _ _ (exp_pos _) hb' fun e => hne ?_
    · filter_upwards [near, pos] with p h1 h2
      rwa [offset_is_near H h2.1 h2.2, ← near_is_offset H hb]
    · obtain ⟨e1, e2⟩ := Prod.mk.inj e
      have k := back (a := a') hb'
      rw [e1, e2, back hb] at k
      rw [k, e2]
  refine .of_one (fun a b hb hm a' b' hb' => ?_) (fun a b a' b' hb hb' hm hm' => ?_) fun a b hb best => profile_at_best_near H hb best
  · by_cases e : (a', b') = (a, b)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj e; exact le_rfl
    · exact (strict a b hb hm a' b' hb' e).le
  · by_contra e
    exact lt_asymm (strict a b hb hm a' b' hb' e) (strict a' b' hb' hm' a b hb (Ne.symm e))

end Tops

end Surpyval

#print axioms Surpyval.RowPart.has_first
#print axioms Surpyval.RowPart.has_second
#print axioms Surpyval.far_is_parts
#print axioms Surpyval.near_is_parts
#print axioms Surpyval.second_in_range
#print axioms Surpyval.far_cell
#print axioms Surpyval.near_cell
#print axioms Surpyval.slopes_are
#print axioms Surpyval.far_split
#print axioms Surpyval.near_split
#print axioms Surpyval.far_whole
#print axioms Surpyval.near_whole
#print axioms Surpyval.far_one_top
#print axioms Surpyval.near_one_top
#print axioms Surpyval.far_one_top_late
#print axioms Surpyval.near_one_top_late
#print axioms Surpyval.far_units
#print axioms Surpyval.near_units
