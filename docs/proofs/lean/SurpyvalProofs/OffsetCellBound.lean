import SurpyvalProofs.OffsetCells

/-!
# What the numbers of a cell of offsets say of the profile

**Theorem 8**, the paragraph below **Theorem 9**, and the heights of **Theorem 11**, of `docs/proofs/offsets_mixtures.rst`, for any likelihood `L s a b`: no law and no data are in
this file. `s` is a coordinate of the offset, in any chart, and `a` and `b > 0` are the other two numbers. `P s` is the highest value over all `(a, b)` with `b > 0`: the *profile*.

**What is known of a cell** from `u` to `v` (`Checked`) is a list of inequalities between numbers, that the package works out with ranges. It takes any middle `s0`, any point `(a0,
b0)` there, a line through it along which `(a, b)` is moved with `s`, and two ways across (`Frame`). At every offset of the cell and up to `r` from the line: `b > 0`; the
likelihood curves down across the line by `m > 0` or more; its mixed second derivative is `k` at most; and that along the line is from `B1` to `B2` (`CellBounds`). The slope across
the line at the middle is `f` at most, no offset of the cell is further than `h` from the middle, and `(f + k h) / m < r`.

**What is asked of the likelihood** (`OneTop`): at each offset of the cell a top in `(a, b)` is the best of all, and a strict one is the only one. That is so where it is concave in
`(a, b)`, and with late entry too, where it is concave near the line only, but has one stationary point at most. The first and second derivatives (`Partials.Of`) are asked for on
the cell alone, from inside it.

**What follows:**

* at each offset there is one best `(a, b)`, near the line (`cell_best`); the profile has a slope, which is that of the likelihood in `s` there and is known to within the page's
  numbers; and what the page says of its second derivative holds (`cell_slope`, `cell_bend`);
* so the profile rises, falls, has one peak or one valley on the cell (`cell_rises`, `cell_falls`, `cell_hill`, `cell_valley`), as `Run.Holds` of `OffsetCells.lean` says it, and
  cells that meet agree (`cell_ends`);
* where the offset passes ages on the cell, or comes near them, what these rows add need not have any derivative at the passing: it is enough how much it can change (`SmallAcross`,
  `FallsAtMost`, `RisesAtMost`). Then the profile still rises or falls all over the cell (`passing_rises`, `passing_falls`), with a best `(a, b)` at each offset of it
  (`passing_best`);
* no peak on a cell is higher than the page says (`middle_height`, `peak_height`, `peak_height_flat`, `cell_height`).

That given data have cells with such numbers is a computation, and not shown here. Nor are the derivatives of any law's rows worked out here.
-/

open Real Set Filter Topology Metric
open scoped InnerProductSpace

namespace Surpyval

/-! ## One number: what the first two slopes say -/

private lemma line_le {f f' : ℝ → ℝ} {c : ℝ} (h : ∀ x ∈ Icc (0:ℝ) 1, HasDerivWithinAt f (f' x) (Icc 0 1) x) (hc : ∀ x ∈ Icc (0:ℝ) 1, f' x ≤ c) :
    ∀ x ∈ Icc (0:ℝ) 1, f x ≤ f 0 + c * x := by
  intro x hx
  have k := (convex_Icc (0:ℝ) 1).image_sub_le_mul_sub_of_deriv_le (f := f) (C := c) (fun y hy => (h y hy).continuousWithinAt)
    (fun y hy => by
      rw [interior_Icc] at hy
      exact ((h y ⟨hy.1.le, hy.2.le⟩).hasDerivAt (Icc_mem_nhds hy.1 hy.2)).differentiableAt.differentiableWithinAt)
    (fun y hy => by
      rw [interior_Icc] at hy
      rw [((h y ⟨hy.1.le, hy.2.le⟩).hasDerivAt (Icc_mem_nhds hy.1 hy.2)).deriv]; exact hc y ⟨hy.1.le, hy.2.le⟩)
    0 ⟨le_rfl, zero_le_one⟩ x hx hx.1
  linarith

private lemma taylor_le {f f' f'' : ℝ → ℝ} {c : ℝ} (h : ∀ x ∈ Icc (0:ℝ) 1, HasDerivWithinAt f (f' x) (Icc 0 1) x)
    (h' : ∀ x ∈ Icc (0:ℝ) 1, HasDerivWithinAt f' (f'' x) (Icc 0 1) x) (hc : ∀ x ∈ Icc (0:ℝ) 1, f'' x ≤ c) : f 1 ≤ f 0 + f' 0 + c / 2 := by
  have k1 := line_le h' hc
  have k2 : ∀ x ∈ Icc (0:ℝ) 1, HasDerivWithinAt (fun x => f x - c / 2 * x ^ 2) (f' x - c * x) (Icc 0 1) x := fun x hx => by
    have := ((hasDerivWithinAt_id x (Icc 0 1)).pow 2).const_mul (c / 2)
    refine ((h x hx).sub this).congr_deriv ?_
    simp; ring
  have k3 := line_le (c := f' 0) k2 (fun x hx => by linarith [k1 x hx]) 1 ⟨zero_le_one, le_rfl⟩
  norm_num at k3
  linarith

private lemma taylor_ge {f f' f'' : ℝ → ℝ} {c : ℝ} (h : ∀ x ∈ Icc (0:ℝ) 1, HasDerivWithinAt f (f' x) (Icc 0 1) x)
    (h' : ∀ x ∈ Icc (0:ℝ) 1, HasDerivWithinAt f' (f'' x) (Icc 0 1) x) (hc : ∀ x ∈ Icc (0:ℝ) 1, c ≤ f'' x) : f 0 + f' 0 + c / 2 ≤ f 1 := by
  have := taylor_le (f := fun x => -f x) (c := -c) (fun x hx => (h x hx).neg) (fun x hx => (h' x hx).neg) (fun x hx => neg_le_neg (hc x hx))
  linarith

/-- `P` has the slope `p s` at each `s`, to within a square: between `B` and `C` times half the square of the way. -/
def TwoSided (P p : ℝ → ℝ) (I : Set ℝ) (B C : ℝ) : Prop :=
  ∀ s ∈ I, ∀ s' ∈ I, P s + p s * (s' - s) + B / 2 * (s' - s) ^ 2 ≤ P s' ∧ P s' ≤ P s + p s * (s' - s) + C / 2 * (s' - s) ^ 2

namespace TwoSided
variable {P p : ℝ → ℝ} {I : Set ℝ} {B C : ℝ} (h : TwoSided P p I B C)
include h

lemma isSlope {s : ℝ} (hs : s ∈ I) : HasDerivWithinAt P (p s) I s := by
  rw [hasDerivWithinAt_iff_isLittleO]
  have b : (fun x => P x - P s - (x - s) • p s) =O[𝓝[I] s] fun x => (x - s) ^ 2 := by
    refine Asymptotics.IsBigO.of_bound (|B| + |C|) ?_
    filter_upwards [self_mem_nhdsWithin] with x hx
    obtain ⟨h1, h2⟩ := h s hs x hx
    have sq := sq_nonneg (x - s)
    rw [Real.norm_eq_abs, Real.norm_of_nonneg sq, smul_eq_mul, abs_le]
    have b1 := mul_le_mul_of_nonneg_right (neg_abs_le B) sq
    have b2 := mul_le_mul_of_nonneg_right (le_abs_self C) sq
    have b3 := mul_nonneg (abs_nonneg B) sq
    have b4 := mul_nonneg (abs_nonneg C) sq
    constructor <;> nlinarith
  refine b.trans_isLittleO ?_
  have l : (fun x : ℝ => (x - s) ^ 2) =o[𝓝 s] fun x => x - s := by
    have := (Asymptotics.isLittleO_pow_id (𝕜 := ℝ) (n := 2) (by norm_num)).comp_tendsto (show Tendsto (fun x : ℝ => x - s) (𝓝 s) (𝓝 0) by
      simpa using (continuous_id.sub continuous_const).tendsto (f := fun x : ℝ => x - s) s)
    simpa [Function.comp_def] using this
  exact l.mono nhdsWithin_le_nhds

/-- The slope itself changes by between `B` and `C` times the way. -/
lemma pace {s s' : ℝ} (hs : s ∈ I) (hs' : s' ∈ I) (hss : s ≤ s') : B * (s' - s) ≤ p s' - p s ∧ p s' - p s ≤ C * (s' - s) := by
  rcases hss.eq_or_lt with rfl | hss
  · simp
  have d : 0 < s' - s := sub_pos.mpr hss
  obtain ⟨h1, h2⟩ := h s hs s' hs'
  obtain ⟨h3, h4⟩ := h s' hs' s hs
  constructor
  · refine le_of_mul_le_mul_right ?_ d; nlinarith
  · refine le_of_mul_le_mul_right ?_ d; nlinarith

lemma cont : ContinuousOn P I := fun _ hs => (h.isSlope hs).continuousWithinAt

lemma slopeCont : ContinuousOn p I := by
  have : LipschitzOnWith (Real.toNNReal (max |B| |C|)) p I := by
    refine LipschitzOnWith.of_dist_le_mul fun x hx y hy => ?_
    rw [Real.coe_toNNReal _ ((abs_nonneg B).trans (le_max_left _ _)), Real.dist_eq, Real.dist_eq]
    have key : ∀ x ∈ I, ∀ y ∈ I, x ≤ y → |p x - p y| ≤ max |B| |C| * |x - y| := fun x hx y hy hxy => by
      obtain ⟨h1, h2⟩ := h.pace hx hy hxy
      have d := sub_nonneg.mpr hxy
      rw [abs_sub_comm, abs_sub_comm x y, abs_of_nonneg d, abs_le]
      have b1 := mul_le_mul_of_nonneg_right ((neg_le_neg (le_max_left |B| |C|)).trans (neg_abs_le B)) d
      have b2 := mul_le_mul_of_nonneg_right ((le_abs_self C).trans (le_max_right |B| |C|)) d
      constructor <;> linarith
    rcases le_total x y with hxy | hxy
    · exact key x hx y hy hxy
    · rw [abs_sub_comm, abs_sub_comm x y]; exact key y hy x hx hxy
  exact this.continuousOn

/-- Where the slope is known at one place it is known all over, to within the way there times the larger of the two sizes. -/
lemma near {s s0 h0 : ℝ} (hs : s ∈ I) (hs0 : s0 ∈ I) (hh : |s - s0| ≤ h0) : |p s - p s0| ≤ h0 * max |B| |C| := by
  have m0 : 0 ≤ max |B| |C| := (abs_nonneg B).trans (le_max_left _ _)
  have key : ∀ x ∈ I, ∀ y ∈ I, x ≤ y → |p y - p x| ≤ |y - x| * max |B| |C| := fun x hx y hy hxy => by
    obtain ⟨h1, h2⟩ := h.pace hx hy hxy
    have d := sub_nonneg.mpr hxy
    rw [abs_of_nonneg d, abs_le]
    have b1 := mul_le_mul_of_nonneg_right ((neg_le_neg (le_max_left |B| |C|)).trans (neg_abs_le B)) d
    have b2 := mul_le_mul_of_nonneg_right ((le_abs_self C).trans (le_max_right |B| |C|)) d
    constructor <;> linarith
  refine le_trans ?_ (mul_le_mul_of_nonneg_right hh m0)
  rcases le_total s s0 with c | c
  · rw [abs_sub_comm, abs_sub_comm s s0]; exact key s hs s0 hs0 c
  · exact key s0 hs0 s hs c

end TwoSided

/-! ## What the function does on the cell -/

open Classical in
/-- What a function does on a cell on which its slope only rises or only falls, by the slopes `g` at the start and `g'` at the end. -/
noncomputable def Run.ofSlopes (g g' : ℝ) : Run :=
  if 0 < g then (if 0 < g' then .rises else .hill) else if 0 < g' then .valley else .falls

lemma Run.ofSlopes_ends {g g' : ℝ} : ((Run.ofSlopes g g').startsUp ↔ 0 < g) ∧ ((Run.ofSlopes g g').endsUp ↔ 0 < g') ∧ (Run.ofSlopes g g' = .hill ↔ 0 < g ∧ ¬0 < g') := by
  unfold Run.ofSlopes
  by_cases h1 : 0 < g <;> by_cases h2 : 0 < g' <;> simp [h1, h2, Run.startsUp, Run.endsUp, -not_lt]

section Turn
variable {P p : ℝ → ℝ} {u v B C : ℝ}

lemma TwoSided.neg (h : TwoSided P p (Icc u v) B C) : TwoSided (fun s => -P s) (fun s => -p s) (Icc u v) (-C) (-B) := fun s hs s' hs' => by
  obtain ⟨h1, h2⟩ := h s hs s' hs'
  constructor <;> nlinarith

lemma TwoSided.rises (h : TwoSided P p (Icc u v) B C) {q w : ℝ} (hq : u ≤ q) (hw : w ≤ v) (pos : ∀ s ∈ Ioo q w, 0 < p s) : StrictMonoOn P (Icc q w) :=
  rises_of_slope (h.cont.mono (Icc_subset_Icc hq hw)) (fun _ hr => (h.isSlope ⟨hq.trans hr.1.le, hr.2.le.trans hw⟩).hasDerivAt
    (Icc_mem_nhds (hq.trans_lt hr.1) (hr.2.trans_le hw))) pos

lemma TwoSided.falls (h : TwoSided P p (Icc u v) B C) {q w : ℝ} (hq : u ≤ q) (hw : w ≤ v) (neg : ∀ s ∈ Ioo q w, p s < 0) : StrictAntiOn P (Icc q w) :=
  falls_of_slope (h.cont.mono (Icc_subset_Icc hq hw)) (fun _ hr => (h.isSlope ⟨hq.trans hr.1.le, hr.2.le.trans hw⟩).hasDerivAt
    (Icc_mem_nhds (hq.trans_lt hr.1) (hr.2.trans_le hw))) neg

/-- On a cell on which the slope only falls (`C < 0`) or only rises (`0 < B`) the function is one of the four, by the slopes at the two ends. -/
lemma TwoSided.run (h : TwoSided P p (Icc u v) B C) (huv : u < v) (bend : 0 < B ∨ C < 0) (h1 : p u ≠ 0) (h2 : p v ≠ 0) :
    (Run.ofSlopes (p u) (p v)).Holds P u v := by
  have mu : u ∈ Icc u v := ⟨le_rfl, huv.le⟩
  have mv : v ∈ Icc u v := ⟨huv.le, le_rfl⟩
  have io : ∀ {s}, s ∈ Ioo u v → s ∈ Icc u v := fun hs => ⟨hs.1.le, hs.2.le⟩
  unfold Run.ofSlopes
  rcases bend with pos | neg
  · have mono : ∀ s ∈ Icc u v, ∀ s' ∈ Icc u v, s < s' → p s < p s' := fun s hs s' hs' hss => by
      have := (h.pace hs hs' hss.le).1
      have := mul_pos pos (sub_pos.mpr hss); linarith
    by_cases c1 : 0 < p u
    · have c2 := c1.trans (mono u mu v mv huv)
      simp only [c1, c2, ite_true]
      exact h.rises le_rfl le_rfl fun s hs => c1.trans (mono u mu s (io hs) hs.1)
    · have c1' : p u < 0 := lt_of_le_of_ne (not_lt.mp c1) h1
      by_cases c2 : 0 < p v
      · simp only [c1, c2, ite_true, ite_false]
        obtain ⟨m, hm, e0⟩ := intermediate_value_Ioo huv.le h.slopeCont ⟨c1', c2⟩
        refine ⟨m, hm, h.falls le_rfl hm.2.le fun s hs => ?_, h.rises hm.1.le le_rfl fun s hs => ?_⟩
        · rw [← e0]; exact mono s ⟨hs.1.le, (hs.2.trans hm.2).le⟩ m (io hm) hs.2
        · rw [← e0]; exact mono m (io hm) s ⟨(hm.1.trans hs.1).le, hs.2.le⟩ hs.1
      · have c2' : p v < 0 := lt_of_le_of_ne (not_lt.mp c2) h2
        simp only [c1, c2, ite_false]
        exact h.falls le_rfl le_rfl fun s hs => (mono s (io hs) v mv hs.2).trans c2'
  · have anti : ∀ s ∈ Icc u v, ∀ s' ∈ Icc u v, s < s' → p s' < p s := fun s hs s' hs' hss => by
      have := (h.pace hs hs' hss.le).2
      have := mul_neg_of_neg_of_pos neg (sub_pos.mpr hss); linarith
    by_cases c1 : 0 < p u
    · by_cases c2 : 0 < p v
      · simp only [c1, c2, ite_true]
        exact h.rises le_rfl le_rfl fun s hs => c2.trans (anti s (io hs) v mv hs.2)
      · have c2' : p v < 0 := lt_of_le_of_ne (not_lt.mp c2) h2
        simp only [c1, c2, ite_true, ite_false]
        obtain ⟨m, hm, e0⟩ := intermediate_value_Ioo' huv.le h.slopeCont ⟨c2', c1⟩
        refine ⟨m, hm, h.rises le_rfl hm.2.le fun s hs => ?_, h.falls hm.1.le le_rfl fun s hs => ?_⟩
        · rw [← e0]; exact anti s ⟨hs.1.le, (hs.2.trans hm.2).le⟩ m (io hm) hs.2
        · rw [← e0]; exact anti m (io hm) s ⟨(hm.1.trans hs.1).le, hs.2.le⟩ hs.1
    · have c1' : p u < 0 := lt_of_le_of_ne (not_lt.mp c1) h1
      have c2 : ¬0 < p v := not_lt.mpr ((anti u mu v mv huv).trans c1').le
      simp only [c1, c2, ite_false]
      exact h.falls le_rfl le_rfl fun s hs => (anti u mu s (io hs) hs.1).trans c1'

/-- Where the slope falls by `D` or more for each step of 1, the function is nowhere on the cell higher than at a point `s` by more than the square of the slope there over `2 D`. -/
lemma TwoSided.height (h : TwoSided P p (Icc u v) B C) {D g s : ℝ} (hD : 0 < D) (hC : C ≤ -D) (hs : s ∈ Icc u v) (hg : |p s| ≤ g) :
    ∀ x ∈ Icc u v, P x ≤ P s + g ^ 2 / (2 * D) := by
  intro x hx
  have h2 := (h s hs x hx).2
  set d := x - s with hd
  have g0 : 0 ≤ g := (abs_nonneg _).trans hg
  have a1 : p s * d ≤ g * |d| := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul]; exact mul_le_mul_of_nonneg_right hg (abs_nonneg d)
  have a2 : C / 2 * d ^ 2 ≤ -D / 2 * d ^ 2 := mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg d)
  have a3 : g * |d| - D / 2 * d ^ 2 ≤ g ^ 2 / (2 * D) := by
    rw [le_div_iff₀ (by positivity), ← sq_abs d]
    nlinarith [sq_nonneg (g - D * |d|)]
  have e : -D / 2 * d ^ 2 = -(D / 2 * d ^ 2) := by ring
  linarith

/-- And where it falls at all, by no more than the slope there times the width of the cell. -/
lemma TwoSided.height_flat (h : TwoSided P p (Icc u v) B C) {g s : ℝ} (hC : C ≤ 0) (hs : s ∈ Icc u v) (hg : |p s| ≤ g) :
    ∀ x ∈ Icc u v, P x ≤ P s + g * (v - u) := by
  intro x hx
  have h2 := (h s hs x hx).2
  have g0 : 0 ≤ g := (abs_nonneg _).trans hg
  have a0 : |x - s| ≤ v - u := by rw [abs_le]; constructor <;> linarith [hs.1, hs.2, hx.1, hx.2]
  have a1 : p s * (x - s) ≤ g * (v - u) := by
    refine (le_abs_self _).trans ?_
    rw [abs_mul]; exact mul_le_mul hg a0 (abs_nonneg _) g0
  have a2 : C / 2 * (x - s) ^ 2 ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (sq_nonneg _)
  linarith

end Turn

private lemma sign_of_rise {P : ℝ → ℝ} {u v g s : ℝ} (hm : StrictMonoOn P (Icc u v)) (huv : u < v) (hs : s ∈ Icc u v) (hd : HasDerivWithinAt P g (Icc u v) s) : 0 ≤ g := by
  rw [← hd.derivWithin (uniqueDiffOn_Icc huv s hs)]; exact hm.monotoneOn.derivWithin_nonneg

private lemma sign_of_fall {P : ℝ → ℝ} {u v g s : ℝ} (hm : StrictAntiOn P (Icc u v)) (huv : u < v) (hs : s ∈ Icc u v) (hd : HasDerivWithinAt P g (Icc u v) s) : g ≤ 0 := by
  rw [← hd.derivWithin (uniqueDiffOn_Icc huv s hs)]; exact hm.antitoneOn.derivWithin_nonpos

/-- **Where two cells meet.** If the slope of the function at the end of a cell, from inside it, is known and not 0, the function rises where the cell ends exactly if that slope is
above 0. -/
theorem Run.endsUp_iff {P : ℝ → ℝ} {u v g : ℝ} {k : Run} (h : k.Holds P u v) (huv : u < v) (hd : HasDerivWithinAt P g (Icc u v) v) (hg : g ≠ 0) : k.endsUp ↔ 0 < g := by
  constructor
  · intro hk
    obtain ⟨w, hw, hm⟩ := (Run.stop h huv).1 hk
    refine lt_of_le_of_ne ?_ hg.symm
    refine sign_of_rise (u := max u w) (hm.mono (Icc_subset_Icc_left (le_max_right _ _))) (max_lt huv hw) ⟨(max_lt huv hw).le, le_rfl⟩ (hd.mono (Icc_subset_Icc_left (le_max_left _ _)))
  · intro h0
    by_contra hk
    obtain ⟨w, hw, hm⟩ := (Run.stop h huv).2 hk
    have := sign_of_fall (u := max u w) (hm.mono (Icc_subset_Icc_left (le_max_right _ _))) (max_lt huv hw) ⟨(max_lt huv hw).le, le_rfl⟩ (hd.mono (Icc_subset_Icc_left (le_max_left _ _)))
    linarith

/-- And so for its start. -/
theorem Run.startsUp_iff {P : ℝ → ℝ} {u v g : ℝ} {k : Run} (h : k.Holds P u v) (huv : u < v) (hd : HasDerivWithinAt P g (Icc u v) u) (hg : g ≠ 0) : k.startsUp ↔ 0 < g := by
  constructor
  · intro hk
    obtain ⟨w, hw, hm⟩ := (Run.start h huv).1 hk
    refine lt_of_le_of_ne ?_ hg.symm
    refine sign_of_rise (v := min v w) (hm.mono (Icc_subset_Icc_right (min_le_right _ _))) (lt_min huv hw) ⟨le_rfl,
        (lt_min huv hw).le⟩ (hd.mono (Icc_subset_Icc_right (min_le_left _ _)))
  · intro h0
    by_contra hk
    obtain ⟨w, hw, hm⟩ := (Run.start h huv).2 hk
    have := sign_of_fall (v := min v w) (hm.mono (Icc_subset_Icc_right (min_le_right _ _))) (lt_min huv hw) ⟨le_rfl,
        (lt_min huv hw).le⟩ (hd.mono (Icc_subset_Icc_right (min_le_left _ _)))
    linarith

/-- From a start at 0, a function that is never above a line there has no larger slope. -/
private lemma slope_le_of_le {f : ℝ → ℝ} {c b w : ℝ} (hw : 0 < w) (hd : HasDerivWithinAt f c (Icc 0 w) 0) (h : ∀ x ∈ Icc (0:ℝ) w, f x ≤ f 0 + x * b) : c ≤ b := by
  have d2 := hd.sub (((hasDerivWithinAt_id (0:ℝ) (Icc 0 w)).mul_const b))
  have mx : IsLocalMaxOn (f - fun x : ℝ => id x * b) (Icc 0 w) 0 := (show IsMaxOn _ _ _ from fun x hx => by
    show f x - x * b ≤ f 0 - 0 * b
    linarith [h x hx]).isLocalMaxOn
  have := mx.hasFDerivWithinAt_nonpos d2.hasFDerivWithinAt (y := w) (by
    refine mem_posTangentConeAt_of_segment_subset ?_
    rw [zero_add, segment_eq_Icc hw.le])
  simp only [one_mul, ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at this
  nlinarith

/-! ## The best point near the middle, in any number of directions

`M s e` is a function of an offset's coordinate `s` and of a way `e` from the line of the page, in a space with a length. `G` is its slope in `e` and `N` that in `s`. -/

section Core

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- What the bounds on the second derivatives say of the function itself, for `s` in `I` and ways `e` of at most `r`. -/
structure CellCore (M : ℝ → E → ℝ) (G : ℝ → E → E) (N : ℝ → E → ℝ) (I : Set ℝ) (r m k B1 B2 : ℝ) : Prop where
  cont : ∀ s ∈ I, ContinuousOn (M s) (closedBall 0 r)
  pace : ∀ s ∈ I, ∀ e ∈ closedBall (0:E) r, HasDerivWithinAt (fun s => M s e) (N s e) I s
  inward : ∀ s ∈ I, ∀ e ∈ closedBall (0:E) r, ∀ e' ∈ closedBall (0:E) r, HasDerivWithinAt (fun x : ℝ => M s (e + x • (e' - e))) ⟪G s e, e' - e⟫_ℝ (Icc 0 1) 0
  above : ∀ s ∈ I, ∀ s' ∈ I, ∀ e ∈ closedBall (0:E) r, ∀ e' ∈ closedBall (0:E) r,
    M s' e' ≤ M s e + ⟪G s e, e' - e⟫_ℝ + N s e * (s' - s) - m / 2 * ‖e' - e‖ ^ 2 + k * ‖e' - e‖ * |s' - s| + B2 / 2 * (s' - s) ^ 2
  below : ∀ s ∈ I, ∀ s' ∈ I, ∀ e ∈ closedBall (0:E) r, M s e + N s e * (s' - s) + B1 / 2 * (s' - s) ^ 2 ≤ M s' e
  side : ∀ s ∈ I, ∀ s' ∈ I, ‖G s' 0 - G s 0‖ ≤ k * |s' - s|
  cross : ∀ s ∈ I, ∀ e ∈ closedBall (0:E) r, |N s e - N s 0| ≤ k * ‖e‖

namespace CellCore
variable {M : ℝ → E → ℝ} {G : ℝ → E → E} {N : ℝ → E → ℝ} {I : Set ℝ} {r m k B1 B2 : ℝ} (H : CellCore M G N I r m k B1 B2)
include H

/-- With an extra part `X` that changes by at most `eps` for each step of 1, there is a highest point on the ball, and it is near the middle. -/
lemma place [ProperSpace E] (hr : 0 ≤ r) (hm : 0 < m) {s F eps : ℝ} (hs : s ∈ I) (heps : 0 ≤ eps) (hF : ‖G s 0‖ ≤ F) {X : E → ℝ}
    (hX : ∀ e ∈ closedBall (0:E) r, ∀ e' ∈ closedBall (0:E) r, X e' - X e ≤ eps * ‖e' - e‖) :
    ∃ e ∈ closedBall (0:E) r, ‖e‖ ≤ (F + eps) / m ∧ ∀ e' ∈ closedBall (0:E) r, M s e' + X e' ≤ M s e + X e := by
  have m0 : (0:E) ∈ closedBall (0:E) r := mem_closedBall_self hr
  have cX : ContinuousOn X (closedBall 0 r) := by
    refine LipschitzOnWith.continuousOn (K := ⟨eps, heps⟩) (LipschitzOnWith.of_dist_le_mul fun e he e' he' => ?_)
    rw [Real.dist_eq, dist_eq_norm, abs_le]
    have h1 := hX e' he' e he
    have h2 := hX e he e' he'
    rw [norm_sub_rev] at h2
    constructor
    · show -(eps * ‖e - e'‖) ≤ _; linarith
    · exact h1
  obtain ⟨e, he, hmax⟩ := (isCompact_closedBall (0:E) r).exists_isMaxOn ⟨0, m0⟩ ((H.cont s hs).add cX)
  have hmax : ∀ e' ∈ closedBall (0:E) r, M s e' + X e' ≤ M s e + X e := fun e' he' => hmax he'
  refine ⟨e, he, ?_, hmax⟩
  -- on the way back to the middle it does not rise
  have d := H.inward s hs e he 0 m0
  have up : ⟪G s e, 0 - e⟫_ℝ ≤ eps * ‖e‖ := by
    refine slope_le_of_le one_pos d fun x hx => ?_
    have mx : e + x • (0 - e) ∈ closedBall (0:E) r := (convex_closedBall (0:E) r).add_smul_sub_mem he m0 hx
    have h1 := hmax _ mx
    have h2 := hX _ mx e he
    have e1 : e - (e + x • (0 - e)) = x • e := by module
    rw [e1, norm_smul, Real.norm_of_nonneg hx.1] at h2
    simp only [zero_smul, add_zero]
    nlinarith
  have a1 := H.above s hs s hs e he 0 m0
  have a2 := H.above s hs s hs 0 m0 e he
  simp only [sub_self, abs_zero, mul_zero, zero_pow (two_ne_zero), add_zero, zero_sub, norm_neg, sub_zero, inner_neg_right] at a1 a2 up
  have a3 : ⟪G s 0, e⟫_ℝ ≤ F * ‖e‖ := (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right hF (norm_nonneg e))
  have a4 : m * ‖e‖ ^ 2 ≤ (F + eps) * ‖e‖ := by linarith
  rcases (norm_nonneg e).eq_or_lt with h0 | h0
  · rw [← h0]; exact div_nonneg (add_nonneg ((norm_nonneg _).trans hF) heps) hm.le
  · rw [le_div_iff₀ hm]
    refine le_of_mul_le_mul_right ?_ h0; linarith

/-- Inside the ball a highest point has no slope. -/
lemma still {s : ℝ} (hs : s ∈ I) {e : E} (he : ‖e‖ < r) (hmax : ∀ e' ∈ closedBall (0:E) r, M s e' ≤ M s e) : G s e = 0 := by
  have me : e ∈ closedBall (0:E) r := mem_closedBall_zero_iff.mpr he.le
  obtain ⟨d, hd, hd'⟩ : ∃ d : ℝ, 0 < d ∧ ‖e‖ + d * ‖G s e‖ ≤ r := by
    refine ⟨(r - ‖e‖) / (‖G s e‖ + 1), div_pos (sub_pos.mpr he) (by positivity), ?_⟩
    have h1 : (r - ‖e‖) / (‖G s e‖ + 1) * ‖G s e‖ ≤ r - ‖e‖ := by
      rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
      nlinarith [norm_nonneg (G s e), sub_pos.mpr he]
    linarith
  have me' : e + d • G s e ∈ closedBall (0:E) r := by
    rw [mem_closedBall_zero_iff]
    refine (norm_add_le _ _).trans ?_
    rw [norm_smul, Real.norm_of_nonneg hd.le]; exact hd'
  have k := slope_le_of_le (b := 0) one_pos (H.inward s hs e me _ me') fun x hx => by
    simp only [zero_smul, add_zero, mul_zero]
    exact hmax _ ((convex_closedBall (0:E) r).add_smul_sub_mem me me' hx)
  rw [add_sub_cancel_left, inner_smul_right, real_inner_self_eq_norm_sq] at k
  have : ‖G s e‖ ^ 2 ≤ 0 := by
    refine le_of_mul_le_mul_left ?_ hd; linarith
  exact norm_eq_zero.mp (pow_eq_zero_iff (two_ne_zero) |>.mp (le_antisymm this (sq_nonneg _)))

/-- So it is the only one. -/
lemma alone {s : ℝ} (hs : s ∈ I) {e : E} (he : ‖e‖ < r) (hmax : ∀ e' ∈ closedBall (0:E) r, M s e' ≤ M s e) :
    ∀ e' ∈ closedBall (0:E) r, M s e' ≤ M s e - m / 2 * ‖e' - e‖ ^ 2 := by
  intro e' he'
  have := H.above s hs s hs e (mem_closedBall_zero_iff.mpr he.le) e' he'
  rw [H.still hs he hmax, inner_zero_left] at this
  simpa using this

/-- The highest values at two offsets, one from the other. -/
lemma two (hm : 0 < m) {s s' : ℝ} (hs : s ∈ I) (hs' : s' ∈ I) {e e' : E} (he : ‖e‖ < r) (hmax : ∀ x ∈ closedBall (0:E) r, M s x ≤ M s e)
    (he' : e' ∈ closedBall (0:E) r) (hmax' : ∀ x ∈ closedBall (0:E) r, M s' x ≤ M s' e') :
    M s e + N s e * (s' - s) + B1 / 2 * (s' - s) ^ 2 ≤ M s' e' ∧ M s' e' ≤ M s e + N s e * (s' - s) + (B2 + k ^ 2 / m) / 2 * (s' - s) ^ 2 := by
  have me : e ∈ closedBall (0:E) r := mem_closedBall_zero_iff.mpr he.le
  refine ⟨(H.below s hs s' hs' e me).trans (hmax' e me), ?_⟩
  have h1 := H.above s hs s' hs' e me e' he'
  rw [H.still hs he hmax, inner_zero_left, add_zero] at h1
  refine h1.trans ?_
  have h2 : k * ‖e' - e‖ * |s' - s| - m / 2 * ‖e' - e‖ ^ 2 ≤ k ^ 2 / m / 2 * (s' - s) ^ 2 := by
    have e1 : k ^ 2 / m / 2 * (s' - s) ^ 2 = (k ^ 2 * |s' - s| ^ 2) / (2 * m) := by rw [sq_abs]; field_simp
    rw [e1, le_div_iff₀ (by positivity)]
    nlinarith [sq_nonneg (k * |s' - s| - m * ‖e' - e‖)]
  linarith

/-- The slope in `s`, for ways of at most `rho` and offsets of at most `h` from the middle. -/
lemma slope_near {s s0 h rho : ℝ} (hs : s ∈ I) (hs0 : s0 ∈ I) (hr : 0 ≤ r) (hk : 0 ≤ k) (hh : |s - s0| ≤ h) {e : E} (he : e ∈ closedBall (0:E) r)
    (hrho : ‖e‖ ≤ rho) : |N s e - N s0 0| ≤ k * rho + h * max |B1| |B2| := by
  have m0 : (0:E) ∈ closedBall (0:E) r := mem_closedBall_self hr
  have c := (H.cross s hs e he).trans (mul_le_mul_of_nonneg_left hrho hk)
  have two : TwoSided (fun s => M s 0) (fun s => N s 0) I B1 B2 := fun s hs s' hs' => by
    refine ⟨H.below s hs s' hs' 0 m0, ?_⟩
    have := H.above s hs s' hs' 0 m0 0 m0
    simpa using this
  have n := two.near hs hs0 hh
  have := abs_sub_le (N s e) (N s 0) (N s0 0)
  linarith

/-- With `e` held the function rises by the least and the most of its slope. -/
lemma held {s s' c : ℝ} (hss : s ≤ s') (hI : Icc s s' ⊆ I) {e : E} (he : e ∈ closedBall (0:E) r) :
    ((∀ x ∈ Icc s s', c ≤ N x e) → c * (s' - s) ≤ M s' e - M s e) ∧ ((∀ x ∈ Icc s s', N x e ≤ c) → M s' e - M s e ≤ c * (s' - s)) := by
  have co : ContinuousOn (fun s => M s e) (Icc s s') := fun y hy => ((H.pace y (hI hy) e he).mono hI).continuousWithinAt
  have dd : ∀ y ∈ interior (Icc s s'), HasDerivAt (fun s => M s e) (N y e) y ∧ y ∈ Icc s s' := fun y hy => by
    rw [interior_Icc] at hy
    exact ⟨((H.pace y (hI ⟨hy.1.le, hy.2.le⟩) e he).mono hI).hasDerivAt (Icc_mem_nhds hy.1 hy.2), hy.1.le, hy.2.le⟩
  have di : DifferentiableOn ℝ (fun s => M s e) (interior (Icc s s')) := fun y hy => (dd y hy).1.differentiableAt.differentiableWithinAt
  constructor <;> intro hN
  · exact (convex_Icc s s').mul_sub_le_image_sub_of_le_deriv co di (fun y hy => by rw [(dd y hy).1.deriv]; exact hN y (dd y hy).2) s ⟨le_rfl, hss⟩ s' ⟨hss, le_rfl⟩ hss
  · exact (convex_Icc s s').image_sub_le_mul_sub_of_deriv_le co di (fun y hy => by rw [(dd y hy).1.deriv]; exact hN y (dd y hy).2) s ⟨le_rfl, hss⟩ s' ⟨hss, le_rfl⟩ hss

end CellCore
end Core

/-! ## A likelihood in a chart, and the numbers of a cell -/

/-- The derivative with the slopes `gs`, `ga` and `gb` in the three numbers. -/
noncomputable def slopeMap (gs ga gb : ℝ) : ℝ × ℝ × ℝ →L[ℝ] ℝ :=
  gs • ContinuousLinearMap.fst ℝ ℝ (ℝ × ℝ) + ga • (ContinuousLinearMap.fst ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ)) +
    gb • (ContinuousLinearMap.snd ℝ ℝ ℝ).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × ℝ))

@[simp] lemma slopeMap_apply (gs ga gb : ℝ) (p : ℝ × ℝ × ℝ) : slopeMap gs ga gb p = gs * p.1 + ga * p.2.1 + gb * p.2.2 := by
  simp [slopeMap]

/-- On the set `K` of points `(s, a, b)` the function `F s a b` has the slopes `Fs`, `Fa` and `Fb` in `s`, `a` and `b`, from inside `K`. -/
def HasSlopes (F Fs Fa Fb : ℝ → ℝ → ℝ → ℝ) (K : Set (ℝ × ℝ × ℝ)) : Prop :=
  ∀ p ∈ K, HasFDerivWithinAt (fun p : ℝ × ℝ × ℝ => F p.1 p.2.1 p.2.2) (slopeMap (Fs p.1 p.2.1 p.2.2) (Fa p.1 p.2.1 p.2.2) (Fb p.1 p.2.1 p.2.2)) K p

/-- Names for the first and second partial derivatives of a function of `s`, `a` and `b`. -/
structure Partials where
  s : ℝ → ℝ → ℝ → ℝ
  a : ℝ → ℝ → ℝ → ℝ
  b : ℝ → ℝ → ℝ → ℝ
  ss : ℝ → ℝ → ℝ → ℝ
  sa : ℝ → ℝ → ℝ → ℝ
  sb : ℝ → ℝ → ℝ → ℝ
  aa : ℝ → ℝ → ℝ → ℝ
  ab : ℝ → ℝ → ℝ → ℝ
  bb : ℝ → ℝ → ℝ → ℝ

/-- They are those of `L` on the set `K`. -/
structure Partials.Of (d : Partials) (L : ℝ → ℝ → ℝ → ℝ) (K : Set (ℝ × ℝ × ℝ)) : Prop where
  once : HasSlopes L d.s d.a d.b K
  ofS : HasSlopes d.s d.ss d.sa d.sb K
  ofA : HasSlopes d.a d.sa d.aa d.ab K
  ofB : HasSlopes d.b d.sb d.ab d.bb K

lemma HasSlopes.mono {F Fs Fa Fb : ℝ → ℝ → ℝ → ℝ} {K K' : Set (ℝ × ℝ × ℝ)} (h : HasSlopes F Fs Fa Fb K) (hK : K' ⊆ K) : HasSlopes F Fs Fa Fb K' :=
  fun p hp => (h p (hK hp)).mono hK

/-- They are so on any part of it. -/
lemma Partials.Of.mono {d : Partials} {L : ℝ → ℝ → ℝ → ℝ} {K K' : Set (ℝ × ℝ × ℝ)} (h : d.Of L K) (hK : K' ⊆ K) : d.Of L K' :=
  ⟨h.once.mono hK, h.ofS.mono hK, h.ofA.mono hK, h.ofB.mono hK⟩

/-- Where a cell is looked at from, which can be any numbers: the middle `s0`, the point `(a0, b0)` there (the page's `t0`), the way `(ta, tb)` along which it is moved with `s`
(`T`), and two ways across, `(a1, b1)` and `(a2, b2)`, the columns of the page's `S`. -/
structure Frame where
  s0 : ℝ
  a0 : ℝ
  b0 : ℝ
  ta : ℝ
  tb : ℝ
  a1 : ℝ
  b1 : ℝ
  a2 : ℝ
  b2 : ℝ

namespace Frame
variable (w : Frame) (d : Partials)

/-- `a` at the point `T (s - s0) + S (x, y)` from the middle. -/
def A (s x y : ℝ) : ℝ := w.a0 + w.ta * (s - w.s0) + w.a1 * x + w.a2 * y
/-- And `b`. -/
def B (s x y : ℝ) : ℝ := w.b0 + w.tb * (s - w.s0) + w.b1 * x + w.b2 * y

/-- The points within `r` of the line for `s` from `u` to `v`. -/
def region (u v r : ℝ) : Set (ℝ × ℝ × ℝ) := {p | ∃ s ∈ Icc u v, ∃ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 ∧ p = (s, w.A s x y, w.B s x y)}

/-- The slope along the line: the page's `M_s`. -/
def along (s a b : ℝ) : ℝ := d.s s a b + w.ta * d.a s a b + w.tb * d.b s a b
/-- The slopes the two ways across, the page's `M_e`. -/
def across1 (s a b : ℝ) : ℝ := w.a1 * d.a s a b + w.b1 * d.b s a b
def across2 (s a b : ℝ) : ℝ := w.a2 * d.a s a b + w.b2 * d.b s a b
/-- Minus the second derivative across, `-M_ee`: twice the first way, both, and twice the second. -/
def curve11 (s a b : ℝ) : ℝ := -(w.a1 ^ 2 * d.aa s a b + 2 * w.a1 * w.b1 * d.ab s a b + w.b1 ^ 2 * d.bb s a b)
def curve12 (s a b : ℝ) : ℝ := -(w.a1 * w.a2 * d.aa s a b + (w.a1 * w.b2 + w.a2 * w.b1) * d.ab s a b + w.b1 * w.b2 * d.bb s a b)
def curve22 (s a b : ℝ) : ℝ := -(w.a2 ^ 2 * d.aa s a b + 2 * w.a2 * w.b2 * d.ab s a b + w.b2 ^ 2 * d.bb s a b)
/-- The mixed one, `M_es`. -/
def mixed1 (s a b : ℝ) : ℝ := w.a1 * (d.sa s a b + w.ta * d.aa s a b + w.tb * d.ab s a b) + w.b1 * (d.sb s a b + w.ta * d.ab s a b + w.tb * d.bb s a b)
def mixed2 (s a b : ℝ) : ℝ := w.a2 * (d.sa s a b + w.ta * d.aa s a b + w.tb * d.ab s a b) + w.b2 * (d.sb s a b + w.ta * d.ab s a b + w.tb * d.bb s a b)
/-- And that along the line, `M_ss`. -/
def bend (s a b : ℝ) : ℝ := d.ss s a b + 2 * w.ta * d.sa s a b + 2 * w.tb * d.sb s a b + w.ta ^ 2 * d.aa s a b + 2 * w.ta * w.tb * d.ab s a b + w.tb ^ 2 * d.bb s a b

end Frame

/-- **The numbers of a cell**, from `u` to `v`: at every offset of it and every point within `r` of the line, `b > 0`, the likelihood curves down across the line by `m` or more,
its mixed second derivative is at most `k`, and that along the line is between `B1` and `B2`. -/
structure CellBounds (w : Frame) (d : Partials) (u v r m k B1 B2 : ℝ) : Prop where
  up : ∀ s ∈ Icc u v, ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → 0 < w.B s x y
  curve : ∀ s ∈ Icc u v, ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → ∀ i j : ℝ, m * (i ^ 2 + j ^ 2) ≤
    w.curve11 d s (w.A s x y) (w.B s x y) * i ^ 2 + 2 * w.curve12 d s (w.A s x y) (w.B s x y) * i * j + w.curve22 d s (w.A s x y) (w.B s x y) * j ^ 2
  mixed : ∀ s ∈ Icc u v, ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → w.mixed1 d s (w.A s x y) (w.B s x y) ^ 2 + w.mixed2 d s (w.A s x y) (w.B s x y) ^ 2 ≤ k ^ 2
  bend : ∀ s ∈ Icc u v, ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → B1 ≤ w.bend d s (w.A s x y) (w.B s x y) ∧ w.bend d s (w.A s x y) (w.B s x y) ≤ B2

/-- The package takes for `m` the least that either curve is with the size of the product taken from it. -/
lemma curve_of_least {c1 c12 c2 m : ℝ} (h1 : m ≤ c1 - |c12|) (h2 : m ≤ c2 - |c12|) (i j : ℝ) : m * (i ^ 2 + j ^ 2) ≤ c1 * i ^ 2 + 2 * c12 * i * j + c2 * j ^ 2 := by
  have k1 := mul_le_mul_of_nonneg_right h1 (sq_nonneg i)
  have k2 := mul_le_mul_of_nonneg_right h2 (sq_nonneg j)
  have k3 : -(|c12| * (i ^ 2 + j ^ 2)) ≤ 2 * c12 * i * j := by
    rcases abs_cases c12 with ⟨e, h⟩ | ⟨e, h⟩ <;> rw [e] <;> nlinarith [mul_nonneg (abs_nonneg c12) (sq_nonneg (i + j)), mul_nonneg (abs_nonneg c12) (sq_nonneg (i - j))]
  nlinarith

section Coordinates

variable {w : Frame} {d : Partials} {L : ℝ → ℝ → ℝ → ℝ} {u v r m k B1 B2 : ℝ}

private lemma in_ball (hr : 0 ≤ r) {e : ℂ} : e ∈ closedBall (0:ℂ) r ↔ e.re ^ 2 + e.im ^ 2 ≤ r ^ 2 := by
  rw [mem_closedBall_zero_iff, ← abs_of_nonneg hr, ← abs_of_nonneg (norm_nonneg e), ← sq_le_sq, Complex.sq_norm, Complex.normSq_apply, sq_abs]
  ring_nf

private lemma in_region (hr : 0 ≤ r) {s : ℝ} (hs : s ∈ Icc u v) {e : ℂ} (he : e ∈ closedBall (0:ℂ) r) : (s, w.A s e.re e.im, w.B s e.re e.im) ∈ w.region u v r :=
  ⟨s, hs, e.re, e.im, (in_ball hr).mp he, rfl⟩

/-- A function of the three numbers, on the way from one point of the region to another. -/
noncomputable def Frame.way (w : Frame) (s s' : ℝ) (e e' : ℂ) (F : ℝ → ℝ → ℝ → ℝ) (x : ℝ) : ℝ :=
  F (s + x * (s' - s)) (w.A (s + x * (s' - s)) (e + x • (e' - e)).re (e + x • (e' - e)).im) (w.B (s + x * (s' - s)) (e + x • (e' - e)).re (e + x • (e' - e)).im)

private lemma way_zero (s s' : ℝ) (e e' : ℂ) (F : ℝ → ℝ → ℝ → ℝ) : w.way s s' e e' F 0 = F s (w.A s e.re e.im) (w.B s e.re e.im) := by simp [Frame.way]
private lemma way_one (s s' : ℝ) (e e' : ℂ) (F : ℝ → ℝ → ℝ → ℝ) : w.way s s' e e' F 1 = F s' (w.A s' e'.re e'.im) (w.B s' e'.re e'.im) := by simp [Frame.way]

section Way
variable {s s' : ℝ} (hs : s ∈ Icc u v) (hs' : s' ∈ Icc u v) {e e' : ℂ} (he : e ∈ closedBall (0:ℂ) r) (he' : e' ∈ closedBall (0:ℂ) r) {x : ℝ} (hx : x ∈ Icc (0:ℝ) 1)
include hs hs' he he' hx

omit he he' in
private lemma way_offset : s + x * (s' - s) ∈ Icc u v := by simpa using (convex_Icc u v).add_smul_sub_mem hs hs' hx

omit hs hs' in
private lemma way_ball : e + x • (e' - e) ∈ closedBall (0:ℂ) r := (convex_closedBall (0:ℂ) r).add_smul_sub_mem he he' hx

lemma HasSlopes.on_way {F Fs Fa Fb : ℝ → ℝ → ℝ → ℝ} (h : HasSlopes F Fs Fa Fb (w.region u v r)) (hr : 0 ≤ r) :
    HasDerivWithinAt (w.way s s' e e' F) (w.way s s' e e' Fs x * (s' - s) + w.way s s' e e' Fa x * (w.ta * (s' - s) + w.a1 * (e' - e).re + w.a2 * (e' - e).im) +
      w.way s s' e e' Fb x * (w.tb * (s' - s) + w.b1 * (e' - e).re + w.b2 * (e' - e).im)) (Icc 0 1) x := by
  have maps : MapsTo (fun x : ℝ => (s + x * (s' - s), w.A (s + x * (s' - s)) (e + x • (e' - e)).re (e + x • (e' - e)).im,
      w.B (s + x * (s' - s)) (e + x • (e' - e)).re (e + x • (e' - e)).im))
      (Icc 0 1) (w.region u v r) := fun x hx => in_region hr (way_offset hs hs' hx) (way_ball he he' hx)
  have i := hasDerivWithinAt_id x (Icc (0:ℝ) 1)
  have d1 : HasDerivWithinAt (fun x : ℝ => s + x * (s' - s)) (s' - s) (Icc 0 1) x := by simpa using (i.mul_const (s' - s)).const_add s
  have dA : HasDerivWithinAt (fun x : ℝ => w.A (s + x * (s' - s)) (e + x • (e' - e)).re (e + x • (e' - e)).im) (w.ta * (s' - s) + w.a1 * (e' - e).re +
      w.a2 * (e' - e).im) (Icc 0 1) x := by
    refine ((i.const_mul (w.ta * (s' - s) + w.a1 * (e' - e).re + w.a2 * (e' - e).im)).const_add (w.A s e.re e.im)).congr_deriv (mul_one _) |>.congr (fun y _ => ?_) ?_ <;>
      simp [Frame.A] <;> ring
  have dB : HasDerivWithinAt (fun x : ℝ => w.B (s + x * (s' - s)) (e + x • (e' - e)).re (e + x • (e' - e)).im) (w.tb * (s' - s) + w.b1 * (e' - e).re +
      w.b2 * (e' - e).im) (Icc 0 1) x := by
    refine ((i.const_mul (w.tb * (s' - s) + w.b1 * (e' - e).re + w.b2 * (e' - e).im)).const_add (w.B s e.re e.im)).congr_deriv (mul_one _) |>.congr (fun y _ => ?_) ?_ <;>
      simp [Frame.B] <;> ring
  refine ((h _ (in_region hr (way_offset hs hs' hx) (way_ball he he' hx))).comp_hasDerivWithinAt x (d1.prodMk (dA.prodMk dB)) maps).congr_deriv ?_
  simp [Frame.way]

end Way

/-- The slopes across the line as one vector. -/
def Frame.across (w : Frame) (d : Partials) (s a b : ℝ) : ℂ := ⟨w.across1 d s a b, w.across2 d s a b⟩

private lemma plane_inner (z z' : ℂ) : ⟪z, z'⟫_ℝ = z.re * z'.re + z.im * z'.im := by
  rw [Complex.inner, Complex.mul_re, Complex.conj_re, Complex.conj_im]; ring

private lemma plane_cauchy {p q k : ℝ} (hk : 0 ≤ k) (h : p ^ 2 + q ^ 2 ≤ k ^ 2) (z : ℂ) : |p * z.re + q * z.im| ≤ k * ‖z‖ := by
  have e : p * z.re + q * z.im = ⟪(⟨p, q⟩ : ℂ), z⟫_ℝ := by rw [plane_inner]
  rw [e]
  refine (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg z))
  exact mem_closedBall_zero_iff.mp ((in_ball hk).mpr h)

/-- **The numbers of a cell say what `CellCore` asks.** -/
lemma CellBounds.core (hd : d.Of L (w.region u v r)) (hb : CellBounds w d u v r m k B1 B2) (hr : 0 ≤ r) (hk : 0 ≤ k) :
    CellCore (fun s (e : ℂ) => L s (w.A s e.re e.im) (w.B s e.re e.im)) (fun s e => w.across d s (w.A s e.re e.im) (w.B s e.re e.im)) (fun s e =>
        w.along d s (w.A s e.re e.im) (w.B s e.re e.im))
      (Icc u v) r m k B1 B2 := by
  have m0 : (0:ℂ) ∈ closedBall (0:ℂ) r := mem_closedBall_self hr
  -- the first derivative along a way, and the second
  have second : ∀ {s s' : ℝ}, s ∈ Icc u v → s' ∈ Icc u v → ∀ {e e' : ℂ}, e ∈ closedBall (0:ℂ) r → e' ∈ closedBall (0:ℂ) r → ∀ {x : ℝ}, x ∈ Icc (0:ℝ) 1 → ∀ ds da db : ℝ,
      HasDerivWithinAt (fun x => ds * w.way s s' e e' d.s x + da * w.way s s' e e' d.a x + db * w.way s s' e e' d.b x)
        (ds * (w.way s s' e e' d.ss x * (s' - s) + w.way s s' e e' d.sa x * (w.ta * (s' - s) + w.a1 * (e' - e).re + w.a2 * (e' - e).im) +
            w.way s s' e e' d.sb x * (w.tb * (s' - s) + w.b1 * (e' - e).re + w.b2 * (e' - e).im)) +
          da * (w.way s s' e e' d.sa x * (s' - s) + w.way s s' e e' d.aa x * (w.ta * (s' - s) + w.a1 * (e' - e).re + w.a2 * (e' - e).im) +
              w.way s s' e e' d.ab x * (w.tb * (s' - s) + w.b1 * (e' - e).re + w.b2 * (e' - e).im)) +
          db * (w.way s s' e e' d.sb x * (s' - s) + w.way s s' e e' d.ab x * (w.ta * (s' - s) + w.a1 * (e' - e).re + w.a2 * (e' - e).im) +
              w.way s s' e e' d.bb x * (w.tb * (s' - s) + w.b1 * (e' - e).re + w.b2 * (e' - e).im)))
        (Icc 0 1) x := fun hs hs' _ _ he he' _ hx ds da db =>
    (((hd.ofS.on_way hs hs' he he' hx hr).const_mul ds).add ((hd.ofA.on_way hs hs' he he' hx hr).const_mul da)).add ((hd.ofB.on_way hs hs' he he' hx hr).const_mul db)
  have size : ∀ {s s' : ℝ}, s ∈ Icc u v → s' ∈ Icc u v → ∀ {e e' : ℂ}, e ∈ closedBall (0:ℂ) r → e' ∈ closedBall (0:ℂ) r → ∀ {x : ℝ}, x ∈ Icc (0:ℝ) 1 →
      (s + x * (s' - s) ∈ Icc u v) ∧ (e + x • (e' - e)).re ^ 2 + (e + x • (e' - e)).im ^ 2 ≤ r ^ 2 := fun hs hs' _ _ he he' _ hx =>
    ⟨way_offset hs hs' hx, (in_ball hr).mp (way_ball he he' hx)⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- continuous
    intro s hs e he
    have c : ContinuousWithinAt (fun e : ℂ => (s, w.A s e.re e.im, w.B s e.re e.im)) (closedBall 0 r) e := by
      refine Continuous.continuousWithinAt ?_
      unfold Frame.A Frame.B; fun_prop
    exact ContinuousWithinAt.comp (g := fun p : ℝ × ℝ × ℝ => L p.1 p.2.1 p.2.2) (f := fun e : ℂ =>
        (s, w.A s e.re e.im, w.B s e.re e.im)) (t := w.region u v r) (hd.once _ (in_region hr hs he)).continuousWithinAt c fun e' he' => in_region hr hs he'
  · -- the slope along the line
    intro s hs e he
    have i := hasDerivWithinAt_id s (Icc u v)
    have dA : HasDerivWithinAt (fun s => w.A s e.re e.im) w.ta (Icc u v) s := by
      refine ((((i.sub_const w.s0).const_mul w.ta).const_add w.a0).add_const (w.a1 * e.re) |>.add_const (w.a2 * e.im)).congr_deriv (mul_one _)
    have dB : HasDerivWithinAt (fun s => w.B s e.re e.im) w.tb (Icc u v) s := by
      refine ((((i.sub_const w.s0).const_mul w.tb).const_add w.b0).add_const (w.b1 * e.re) |>.add_const (w.b2 * e.im)).congr_deriv (mul_one _)
    refine ((hd.once _ (in_region hr hs he)).comp_hasDerivWithinAt s (i.prodMk (dA.prodMk dB)) fun s' hs' => in_region hr hs' he).congr_deriv ?_
    simp [Frame.along]; ring
  · -- the slope across it
    intro s hs e he e' he'
    have := hd.once.on_way (x := 0) hs hs he he' ⟨le_rfl, zero_le_one⟩ hr
    simp only [way_zero, sub_self, mul_zero, zero_add] at this
    refine (this.congr (fun x _ => ?_) ?_).congr_deriv ?_
    · simp [Frame.way]
    · simp [Frame.way]
    · rw [plane_inner]; simp only [Frame.across, Frame.across1, Frame.across2]; ring
  · -- from above
    intro s hs s' hs' e he e' he'
    have T := taylor_le (c := -m * ‖e' - e‖ ^ 2 + 2 * (k * ‖e' - e‖ * |s' - s|) + B2 * (s' - s) ^ 2) (fun x hx => (hd.once.on_way hs hs' he he' hx hr).congr_deriv (by
        show _ = (s' - s) * _ + (w.ta * (s' - s) + w.a1 * (e' - e).re + w.a2 * (e' - e).im) * _ + (w.tb * (s' - s) + w.b1 * (e' - e).re + w.b2 * (e' - e).im) * _
        ring)) (fun x hx => second hs hs' he he' hx _ _ _) (fun x hx => ?_)
    · simp only [way_zero, way_one] at T
      rw [plane_inner]
      simp only [Frame.across, Frame.across1, Frame.across2, Frame.along]
      nlinarith [T]
    · obtain ⟨z1, z2⟩ := size hs hs' he he' hx
      have c1 := hb.curve _ z1 _ _ z2 (e' - e).re (e' - e).im
      have c2 := plane_cauchy hk (hb.mixed _ z1 _ _ z2) (e' - e)
      have c3 := mul_le_mul_of_nonneg_right (hb.bend _ z1 _ _ z2).2 (sq_nonneg (s' - s))
      have c4 : ‖e' - e‖ ^ 2 = (e' - e).re ^ 2 + (e' - e).im ^ 2 := by rw [Complex.sq_norm, Complex.normSq_apply]; ring
      have c5 := (le_abs_self _).trans ((abs_mul _ _).trans_le (mul_le_mul_of_nonneg_right c2 (abs_nonneg (s' - s))))
      rw [← c4] at c1
      refine le_trans (le_of_eq ?_) (add_le_add (add_le_add (neg_le_neg c1) (mul_le_mul_of_nonneg_left c5 zero_le_two)) c3) |>.trans (le_of_eq (by ring))
      simp only [Frame.way, Frame.curve11, Frame.curve12, Frame.curve22, Frame.mixed1, Frame.mixed2, Frame.bend]
      ring
  · -- from below
    intro s hs s' hs' e he
    have T := taylor_ge (c := B1 * (s' - s) ^ 2) (fun x hx => (hd.once.on_way hs hs' he he hx hr).congr_deriv (by
        show _ = (s' - s) * _ + (w.ta * (s' - s) + w.a1 * (e - e).re + w.a2 * (e - e).im) * _ + (w.tb * (s' - s) + w.b1 * (e - e).re + w.b2 * (e - e).im) * _
        ring)) (fun x hx => second hs hs' he he hx _ _ _) (fun x hx => ?_)
    · simp only [way_zero, way_one, sub_self, Complex.zero_re, Complex.zero_im] at T
      simp only [Frame.along]
      nlinarith [T]
    · obtain ⟨z1, z2⟩ := size hs hs' he he hx
      refine (mul_le_mul_of_nonneg_right (hb.bend _ z1 _ _ z2).1 (sq_nonneg (s' - s))).trans (le_of_eq ?_)
      simp only [Frame.way, Frame.bend, sub_self, Complex.zero_re, Complex.zero_im]
      ring
  · -- the slope across at the line
    intro s hs s' hs'
    set z := w.across d s' (w.A s' (0:ℂ).re (0:ℂ).im) (w.B s' (0:ℂ).re (0:ℂ).im) - w.across d s (w.A s (0:ℂ).re (0:ℂ).im) (w.B s (0:ℂ).re (0:ℂ).im) with hz
    have T := line_le (c := k * ‖z‖ * |s' - s|) (fun x hx => second hs hs' m0 m0 hx 0 (w.a1 * z.re + w.a2 * z.im) (w.b1 * z.re + w.b2 * z.im)) (fun x hx => ?_) 1 ⟨zero_le_one, le_rfl⟩
    · simp only [way_zero, way_one] at T
      have e1 : ‖z‖ ^ 2 ≤ k * ‖z‖ * |s' - s| := by
        have e2 : ‖z‖ ^ 2 = z.re * z.re + z.im * z.im := by rw [Complex.sq_norm, Complex.normSq_apply]
        rw [e2]
        nth_rw 1 [hz]
        nth_rw 2 [hz]
        simp only [Frame.across, Frame.across1, Frame.across2, Complex.sub_re, Complex.sub_im]
        nlinarith [T]
      rcases (norm_nonneg z).eq_or_lt with h | h
      · rw [← h]; positivity
      · refine le_of_mul_le_mul_right ?_ h; nlinarith
    · obtain ⟨z1, z2⟩ := size hs hs' m0 m0 hx
      have c2 := plane_cauchy hk (hb.mixed _ z1 _ _ z2) z
      have c5 := (le_abs_self _).trans ((abs_mul _ _).trans_le (mul_le_mul_of_nonneg_right c2 (abs_nonneg (s' - s))))
      refine le_trans (le_of_eq ?_) c5
      simp only [Frame.way, Frame.mixed1, Frame.mixed2, sub_self, Complex.zero_re, Complex.zero_im]
      ring
  · -- the slope along it, across
    intro s hs e he
    have T := fun (q : ℝ) (hq : |q| = 1) => line_le (c := k * ‖e‖) (fun x hx => second hs hs m0 he hx q (q * w.ta) (q * w.tb)) (fun x hx => ?_) 1 ⟨zero_le_one, le_rfl⟩
    · have T1 := T 1 (by simp)
      have T2 := T (-1) (by simp)
      simp only [way_zero, way_one] at T1 T2
      simp only [Frame.along, Complex.zero_re, Complex.zero_im] at T1 T2 ⊢
      rw [abs_le]; constructor <;> linarith
    · obtain ⟨z1, z2⟩ := size hs hs m0 he hx
      have c2 := plane_cauchy hk (hb.mixed _ z1 _ _ z2) e
      have c5 : ∀ t, |t| ≤ k * ‖e‖ → q * t ≤ k * ‖e‖ := fun t ht => (le_abs_self _).trans (by rw [abs_mul, hq, one_mul]; exact ht)
      refine le_trans (le_of_eq ?_) (c5 _ c2)
      simp only [Frame.way, Frame.mixed1, Frame.mixed2, sub_self, sub_zero]
      ring

/-- The two ways across are not on one line: the likelihood curves down along each of them. -/
lemma CellBounds.apart (hb : CellBounds w d u v r m k B1 B2) (hm : 0 < m) (huv : u ≤ v) : w.a1 * w.b2 - w.a2 * w.b1 ≠ 0 := by
  intro h0
  have q := fun i j => hb.curve u ⟨le_rfl, huv⟩ 0 0 (by nlinarith [sq_nonneg r]) i j
  have f : ∀ i j : ℝ, w.a1 * i + w.a2 * j = 0 → w.b1 * i + w.b2 * j = 0 → i ^ 2 + j ^ 2 = 0 := fun i j h1 h2 => by
    have k1 := q i j
    have k2 : ∀ a b, w.curve11 d u a b * i ^ 2 + 2 * w.curve12 d u a b * i * j + w.curve22 d u a b * j ^ 2 =
        -(d.aa u a b * (w.a1 * i + w.a2 * j) ^ 2 + 2 * d.ab u a b * (w.a1 * i + w.a2 * j) * (w.b1 * i + w.b2 * j) + d.bb u a b * (w.b1 * i + w.b2 * j) ^ 2) := fun a b => by
      simp only [Frame.curve11, Frame.curve12, Frame.curve22]; ring
    rw [k2, h1, h2] at k1
    have : i ^ 2 + j ^ 2 ≤ 0 := by refine le_of_mul_le_mul_left ?_ hm; linarith
    exact le_antisymm this (by positivity)
  have e1 := f w.a2 (-w.a1) (by ring) (by linarith)
  have e2 := f w.b2 (-w.b1) (by linarith) (by ring)
  have z1 : w.a1 = 0 := by nlinarith [sq_nonneg w.a1, sq_nonneg w.a2]
  have z2 : w.a2 = 0 := by nlinarith [sq_nonneg w.a1, sq_nonneg w.a2]
  have z3 : w.b1 = 0 := by nlinarith [sq_nonneg w.b1, sq_nonneg w.b2]
  have := f 1 0 (by rw [z1, z2]; ring) (by rw [z3]; ring)
  norm_num at this

end Coordinates

/-! ## The best `(a, b)` at an offset -/

/-- `(a, b)` is the best at `s`, and the only one: every other with `b > 0` has a lower value. -/
def BestAt (L : ℝ → ℝ → ℝ → ℝ) (s a b : ℝ) : Prop := 0 < b ∧ ∀ a' b', 0 < b' → (a', b') ≠ (a, b) → L s a' b' < L s a b

lemma BestAt.same {L : ℝ → ℝ → ℝ → ℝ} {s a b a' b' : ℝ} (h : BestAt L s a b) (hb' : 0 < b') (h' : ∀ a'' b'', 0 < b'' → L s a'' b'' ≤ L s a' b') : a' = a ∧ b' = b := by
  by_contra c
  have := h.2 a' b' hb' fun e => c (Prod.mk.inj e)
  exact absurd (h' a b h.1) (not_le.mpr this)

/-- **What is asked of the likelihood at an offset `s`**, beside the numbers of the cell: a top in `(a, b)`, however small the part around it, is the best of all with `b > 0`;
there is no other top beside a strict one; and `P s` is the highest value there. It is so where the likelihood is concave in `(a, b)` (`OneTop.of_concave`), and where it has one
stationary point at most, which is then the best (`OneTop.of_one`), as with late entry. -/
structure OneTop (L : ℝ → ℝ → ℝ → ℝ) (P : ℝ → ℝ) (s : ℝ) : Prop where
  best : ∀ a b, 0 < b → IsLocalMax (fun t : ℝ × ℝ => L s t.1 t.2) (a, b) → ∀ a' b', 0 < b' → L s a' b' ≤ L s a b
  only : ∀ a b, 0 < b → (∀ᶠ t in 𝓝[≠] (a, b), L s t.1 t.2 < L s a b) → ∀ a' b', 0 < b' → IsLocalMax (fun t : ℝ × ℝ => L s t.1 t.2) (a', b') → (a', b') = (a, b)
  value : ∀ a b, 0 < b → (∀ a' b', 0 < b' → L s a' b' ≤ L s a b) → P s = L s a b

private lemma up_open : IsOpen {p : ℝ × ℝ | 0 < p.2} := isOpen_lt continuous_const continuous_snd

/-- A likelihood that is concave in `(a, b)` has this. -/
theorem OneTop.of_concave {L : ℝ → ℝ → ℝ → ℝ} {P : ℝ → ℝ} {s : ℝ} (hc : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => L s p.1 p.2)
    (value : ∀ a b, 0 < b → (∀ a' b', 0 < b' → L s a' b' ≤ L s a b) → P s = L s a b) : OneTop L P s := by
  have best : ∀ a b, 0 < b → IsLocalMax (fun t : ℝ × ℝ => L s t.1 t.2) (a, b) → ∀ a' b', 0 < b' → L s a' b' ≤ L s a b := fun a b hb hm a' b' hb' =>
    IsMaxOn.of_isLocalMaxOn_of_concaveOn (s := {p : ℝ × ℝ | 0 < p.2}) (a := (a, b)) hb (hm.isLocalMaxOn _) hc (show (a', b') ∈ {p : ℝ × ℝ | 0 < p.2} from hb')
  refine ⟨best, fun a b hb strict a' b' hb' hm => ?_, value⟩
  by_contra hne
  have h1 := best a' b' hb' hm a b hb
  have c : Tendsto (fun x : ℝ => (a, b) + x • ((a', b') - (a, b))) (𝓝[>] 0) (𝓝[≠] (a, b)) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have : Continuous fun x : ℝ => (a, b) + x • ((a', b') - (a, b)) := by fun_prop
      have := this.tendsto 0
      simp only [zero_smul, add_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with x hx e
      have : x • ((a', b') - (a, b)) = 0 := by simpa using e
      rcases smul_eq_zero.mp this with h | h
      · exact (ne_of_gt hx) h
      · exact hne (sub_eq_zero.mp h)
  obtain ⟨x, hx, hx0, hx1⟩ := ((c.eventually strict).and (Ioo_mem_nhdsGT one_pos)).exists
  have h2 := hc.2 (show (a, b) ∈ {p : ℝ × ℝ | 0 < p.2} from hb) (show (a', b') ∈ {p : ℝ × ℝ | 0 < p.2} from hb') (sub_nonneg.mpr hx1.le) hx0.le (by ring : 1 - x + x = 1)
  have e : (1 - x) • (a, b) + x • (a', b') = (a, b) + x • ((a', b') - (a, b)) := by module
  rw [e] at h2
  simp only [smul_eq_mul] at h2
  have := mul_le_mul_of_nonneg_left h1 hx0.le
  linarith

/-- So has one with one top at most, which is the best if there is one. -/
theorem OneTop.of_one {L : ℝ → ℝ → ℝ → ℝ} {P : ℝ → ℝ} {s : ℝ}
    (best : ∀ a b, 0 < b → IsLocalMax (fun t : ℝ × ℝ => L s t.1 t.2) (a, b) → ∀ a' b', 0 < b' → L s a' b' ≤ L s a b)
    (one : ∀ a b a' b', 0 < b → 0 < b' → IsLocalMax (fun t : ℝ × ℝ => L s t.1 t.2) (a, b) → IsLocalMax (fun t : ℝ × ℝ => L s t.1 t.2) (a', b') → (a', b') = (a, b))
    (value : ∀ a b, 0 < b → (∀ a' b', 0 < b' → L s a' b' ≤ L s a b) → P s = L s a b) : OneTop L P s :=
  ⟨best, fun a b hb strict a' b' hb' hm => one a b a' b' hb hb' (by
    have := eventually_nhdsWithin_iff.mp strict
    filter_upwards [this] with t ht
    by_cases e : t = (a, b)
    · rw [e]
    · exact (ht e).le) hm, value⟩

/-! ## The checks of a cell, and the best `(a, b)` at each of its offsets -/

/-- **What the package checks of a cell** from `u` to `v`, no part of which is further than `h` from the middle: the bounds of `CellBounds`, `m > 0`; the slopes across the line at
the middle are at most `f`; and `(f + k h + eps) / m < r`. `eps` is for the rows whose ages the offset passes on the cell, and 0 where there are none. -/
structure Checked (w : Frame) (d : Partials) (u v h r m k B1 B2 f eps : ℝ) : Prop where
  middle : w.s0 ∈ Icc u v
  half : ∀ s ∈ Icc u v, |s - w.s0| ≤ h
  bounds : CellBounds w d u v r m k B1 B2
  start : w.across1 d w.s0 w.a0 w.b0 ^ 2 + w.across2 d w.s0 w.a0 w.b0 ^ 2 ≤ f ^ 2
  m_pos : 0 < m
  k_nonneg : 0 ≤ k
  f_nonneg : 0 ≤ f
  eps_nonneg : 0 ≤ eps
  need : (f + k * h + eps) / m < r

/-- The rows whose ages the offset passes add `X`, and that changes by at most `eps` for each step of 1 across the line, at every offset of the cell. -/
def SmallAcross (w : Frame) (X : ℝ → ℝ → ℝ → ℝ) (u v r eps : ℝ) : Prop :=
  ∀ s ∈ Icc u v, ∀ x y x' y', x ^ 2 + y ^ 2 ≤ r ^ 2 → x' ^ 2 + y' ^ 2 ≤ r ^ 2 →
    X s (w.A s x' y') (w.B s x' y') - X s (w.A s x y) (w.B s x y) ≤ eps * √((x' - x) ^ 2 + (y' - y) ^ 2)

section Cell

variable {w : Frame} {d : Partials} {L L0 X : ℝ → ℝ → ℝ → ℝ} {P : ℝ → ℝ} {u v h r m k B1 B2 f eps : ℝ}

private lemma solve_two {a1 a2 b1 b2 : ℝ} (D : a1 * b2 - a2 * b1 ≠ 0) (p q : ℝ) :
    a1 * ((b2 * p - a2 * q) / (a1 * b2 - a2 * b1)) + a2 * ((a1 * q - b1 * p) / (a1 * b2 - a2 * b1)) = p ∧
      b1 * ((b2 * p - a2 * q) / (a1 * b2 - a2 * b1)) + b2 * ((a1 * q - b1 * p) / (a1 * b2 - a2 * b1)) = q := by
  constructor <;> rw [← mul_div_assoc, ← mul_div_assoc, ← add_div, div_eq_iff D] <;> ring

namespace Checked
variable (c : Checked w d u v h r m k B1 B2 f eps)
include c

lemma h_nonneg : 0 ≤ h := (abs_nonneg _).trans (c.half _ c.middle)
lemma r_pos : 0 < r := lt_of_le_of_lt (div_nonneg (add_nonneg (add_nonneg c.f_nonneg (mul_nonneg c.k_nonneg c.h_nonneg)) c.eps_nonneg) c.m_pos.le) c.need
lemma huv : u ≤ v := c.middle.1.trans c.middle.2

/-- The slope across the line at an offset of the cell. -/
lemma side (hd : d.Of L0 (w.region u v r)) {s h' : ℝ} (hs : s ∈ Icc u v) (hh : |s - w.s0| ≤ h') : ‖w.across d s (w.A s 0 0) (w.B s 0 0)‖ ≤ f + k * h' := by
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  have h1 := C.side w.s0 c.middle s hs
  have h2 : ‖w.across d w.s0 (w.A w.s0 0 0) (w.B w.s0 0 0)‖ ≤ f := by
    rw [← mem_closedBall_zero_iff, in_ball c.f_nonneg]
    simpa [Frame.across, Frame.A, Frame.B] using c.start
  simp only [Complex.zero_re, Complex.zero_im] at h1
  have h3 := norm_le_norm_add_norm_sub' (w.across d s (w.A s 0 0) (w.B s 0 0)) (w.across d w.s0 (w.A w.s0 0 0) (w.B w.s0 0 0))
  have h4 := mul_le_mul_of_nonneg_left hh c.k_nonneg
  linarith

/-- **The best at an offset `s` of the cell** is within `(f + k h' + eps) / m` of the line, for `s` within `h'` of the middle. -/
lemma reach (hd : d.Of L0 (w.region u v r)) (small : SmallAcross w X u v r eps) (hL : ∀ s ∈ Icc u v, ∀ a b, 0 < b → L s a b = L0 s a b + X s a b) (tops : ∀ s ∈ Icc u v, OneTop L P s)
    {s h' : ℝ} (hs : s ∈ Icc u v) (hh : |s - w.s0| ≤ h') (hh' : h' ≤ h) :
    ∃ e ∈ closedBall (0:ℂ) r, ‖e‖ < r ∧ ‖e‖ ≤ (f + k * h' + eps) / m ∧ 0 < w.B s e.re e.im ∧
      (∀ᶠ t in 𝓝 (w.A s e.re e.im, w.B s e.re e.im), ∃ e' ∈ closedBall (0:ℂ) r, t = (w.A s e'.re e'.im, w.B s e'.re e'.im)) ∧
      (∀ e' ∈ closedBall (0:ℂ) r, L0 s (w.A s e'.re e'.im) (w.B s e'.re e'.im) + X s (w.A s e'.re e'.im) (w.B s e'.re e'.im) ≤
          L0 s (w.A s e.re e.im) (w.B s e.re e.im) + X s (w.A s e.re e.im) (w.B s e.re e.im)) ∧
      (∀ a' b', 0 < b' → L s a' b' ≤ L s (w.A s e.re e.im) (w.B s e.re e.im)) ∧ P s = L0 s (w.A s e.re e.im) (w.B s e.re e.im) + X s (w.A s e.re e.im) (w.B s e.re e.im) := by
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  obtain ⟨e, he, hn, hmax⟩ := C.place c.r_pos.le c.m_pos hs c.eps_nonneg (F := f + k * h') (by simpa using c.side hd hs hh) (X := fun e : ℂ =>
      X s (w.A s e.re e.im) (w.B s e.re e.im)) fun e he e' he' => by
    have := small s hs e.re e.im e'.re e'.im ((in_ball c.r_pos.le).mp he) ((in_ball c.r_pos.le).mp he')
    rwa [Complex.norm_eq_sqrt_sq_add_sq, Complex.sub_re, Complex.sub_im]
  have lt : ‖e‖ < r := by
    refine hn.trans_lt (lt_of_le_of_lt ?_ c.need)
    refine div_le_div_of_nonneg_right ?_ c.m_pos.le
    have := mul_le_mul_of_nonneg_left hh' c.k_nonneg
    linarith
  have up : ∀ e ∈ closedBall (0:ℂ) r, 0 < w.B s e.re e.im := fun e he => c.bounds.up s hs _ _ ((in_ball c.r_pos.le).mp he)
  have cover : ∀ᶠ t in 𝓝 (w.A s e.re e.im, w.B s e.re e.im), ∃ e' ∈ closedBall (0:ℂ) r, t = (w.A s e'.re e'.im, w.B s e'.re e'.im) := by
    have D := c.bounds.apart c.m_pos c.huv
    -- the way from the line, of a point `(a, b)`
    set g : ℝ × ℝ → ℂ := fun t => ⟨(w.b2 * (t.1 - w.A s 0 0) - w.a2 * (t.2 - w.B s 0 0)) / (w.a1 * w.b2 - w.a2 * w.b1),
      (w.a1 * (t.2 - w.B s 0 0) - w.b1 * (t.1 - w.A s 0 0)) / (w.a1 * w.b2 - w.a2 * w.b1)⟩ with hg
    have back : ∀ t : ℝ × ℝ, (w.A s (g t).re (g t).im, w.B s (g t).re (g t).im) = t := fun t => by
      have e1 : w.A s (g t).re (g t).im = t.1 := by
        have : w.A s (g t).re (g t).im = w.A s 0 0 + (w.a1 * (g t).re + w.a2 * (g t).im) := by simp only [Frame.A]; ring
        rw [this, (solve_two D (t.1 - w.A s 0 0) (t.2 - w.B s 0 0)).1]; ring
      have e2 : w.B s (g t).re (g t).im = t.2 := by
        have : w.B s (g t).re (g t).im = w.B s 0 0 + (w.b1 * (g t).re + w.b2 * (g t).im) := by simp only [Frame.B]; ring
        rw [this, (solve_two D (t.1 - w.A s 0 0) (t.2 - w.B s 0 0)).2]; ring
      exact Prod.ext e1 e2
    have ge : g (w.A s e.re e.im, w.B s e.re e.im) = e := by
      apply Complex.ext
      · simp only [hg, Frame.A, Frame.B]; rw [div_eq_iff D]; ring
      · simp only [hg, Frame.A, Frame.B]; rw [div_eq_iff D]; ring
    have cg : Continuous g := by
      have : g = fun t : ℝ × ℝ => (((w.b2 * (t.1 - w.A s 0 0) - w.a2 * (t.2 - w.B s 0 0)) / (w.a1 * w.b2 - w.a2 * w.b1) : ℝ) : ℂ) +
          (((w.a1 * (t.2 - w.B s 0 0) - w.b1 * (t.1 - w.A s 0 0)) / (w.a1 * w.b2 - w.a2 * w.b1) : ℝ) : ℂ) * Complex.I := by
        funext t; rw [← Complex.mk_eq_add_mul_I]
      rw [this]; fun_prop
    have near : ∀ᶠ t in 𝓝 (w.A s e.re e.im, w.B s e.re e.im), g t ∈ closedBall (0:ℂ) r := by
      have := cg.tendsto (w.A s e.re e.im, w.B s e.re e.im)
      rw [ge] at this
      exact this.eventually (closedBall_mem_nhds_of_mem (mem_ball_zero_iff.mpr lt))
    filter_upwards [near] with t ht using ⟨g t, ht, (back t).symm⟩
  have top : IsLocalMax (fun t : ℝ × ℝ => L s t.1 t.2) (w.A s e.re e.im, w.B s e.re e.im) := by
    filter_upwards [cover] with t ht
    obtain ⟨e', he', rfl⟩ := ht
    show L s (w.A s e'.re e'.im) (w.B s e'.re e'.im) ≤ L s (w.A s e.re e.im) (w.B s e.re e.im)
    rw [hL s hs _ _ (up _ he'), hL s hs _ _ (up _ he)]
    exact hmax _ he'
  have best := (tops s hs).best _ _ (up e he) top
  exact ⟨e, he, lt, hn, up e he, cover, hmax, best, by rw [(tops s hs).value _ _ (up e he) best, hL s hs _ _ (up e he)]⟩

/-- The slope along the line of the rows that are not passed, at the best `(a, b)`. -/
lemma near (hd : d.Of L0 (w.region u v r)) {e : ℂ} (he : e ∈ closedBall (0:ℂ) r) (hn : ‖e‖ ≤ (f + k * h + eps) / m) {s : ℝ} (hs : s ∈ Icc u v) :
    |w.along d s (w.A s e.re e.im) (w.B s e.re e.im) - w.along d w.s0 w.a0 w.b0| ≤ k * ((f + k * h + eps) / m) + h * max |B1| |B2| := by
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  have := C.slope_near hs c.middle c.r_pos.le c.k_nonneg (c.half s hs) he hn
  have a0 : w.A w.s0 (0:ℂ).re (0:ℂ).im = w.a0 := by simp [Frame.A]
  have b0 : w.B w.s0 (0:ℂ).re (0:ℂ).im = w.b0 := by simp [Frame.B]
  rwa [a0, b0] at this

/-- Without such rows it is the only best one, and there the likelihood has no slope in `a` or `b`. -/
lemma reach_one (hd : d.Of L (w.region u v r)) (he0 : eps = 0) (tops : ∀ s ∈ Icc u v, OneTop L P s) {s : ℝ} (hs : s ∈ Icc u v) :
    ∃ e : ℂ, ‖e‖ < r ∧ ‖e‖ ≤ (f + k * |s - w.s0|) / m ∧ (∀ e' ∈ closedBall (0:ℂ) r, L s (w.A s e'.re e'.im) (w.B s e'.re e'.im) ≤ L s (w.A s e.re e.im) (w.B s e.re e.im)) ∧
      BestAt L s (w.A s e.re e.im) (w.B s e.re e.im) ∧ P s = L s (w.A s e.re e.im) (w.B s e.re e.im) ∧
      w.along d s (w.A s e.re e.im) (w.B s e.re e.im) = d.s s (w.A s e.re e.im) (w.B s e.re e.im) := by
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  obtain ⟨e, he, lt, hn, hb, cover, hmax, best, val⟩ := c.reach (X := fun _ _ _ => 0) hd (fun s _ x y x' y' _ _ => by rw [he0]; simp) (fun s _ a b _ =>
      (add_zero _).symm) tops hs le_rfl (c.half s hs)
  simp only [add_zero] at hmax val
  rw [he0, add_zero] at hn
  have alone := C.alone hs lt hmax
  have strict : ∀ᶠ t in 𝓝[≠] (w.A s e.re e.im, w.B s e.re e.im), L s t.1 t.2 < L s (w.A s e.re e.im) (w.B s e.re e.im) := by
    filter_upwards [cover.filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with t ht hne
    obtain ⟨e', he', rfl⟩ := ht
    have ne : e' ≠ e := fun h => hne (by rw [h]; rfl)
    have h1 := alone e' he'
    have h2 : 0 < m / 2 * ‖e' - e‖ ^ 2 := mul_pos (half_pos c.m_pos) (pow_pos (norm_pos_iff.mpr (sub_ne_zero.mpr ne)) 2)
    show L s (w.A s e'.re e'.im) (w.B s e'.re e'.im) < _
    exact h1.trans_lt (sub_lt_self _ h2)
  refine ⟨e, lt, hn, hmax, ⟨hb, fun a' b' hb' hne => ?_⟩, val, ?_⟩
  · refine lt_of_le_of_ne (best a' b' hb') fun heq => hne ?_
    refine (tops s hs).only _ _ hb strict a' b' hb' ?_
    filter_upwards [up_open.mem_nhds (show (a', b') ∈ {p : ℝ × ℝ | 0 < p.2} from hb')] with t ht
    show L s t.1 t.2 ≤ L s a' b'
    rw [heq]; exact best _ _ ht
  · have z := C.still hs lt hmax
    have z1 : w.a1 * d.a s (w.A s e.re e.im) (w.B s e.re e.im) + w.b1 * d.b s (w.A s e.re e.im) (w.B s e.re e.im) = 0 := congrArg Complex.re z
    have z2 : w.a2 * d.a s (w.A s e.re e.im) (w.B s e.re e.im) + w.b2 * d.b s (w.A s e.re e.im) (w.B s e.re e.im) = 0 := congrArg Complex.im z
    have D := c.bounds.apart c.m_pos c.huv
    have da : d.a s (w.A s e.re e.im) (w.B s e.re e.im) = 0 := by
      refine (mul_eq_zero.mp ?_).resolve_left D
      linear_combination w.b2 * z1 - w.b1 * z2
    have db : d.b s (w.A s e.re e.im) (w.B s e.re e.im) = 0 := by
      refine (mul_eq_zero.mp ?_).resolve_left D
      linear_combination w.a1 * z2 - w.a2 * z1
    simp only [Frame.along, da, db, mul_zero, add_zero]

end Checked

/-! ## Theorem 8 -/

section Smooth
variable (c : Checked w d u v h r m k B1 B2 f 0) (hd : d.Of L (w.region u v r)) (tops : ∀ s ∈ Icc u v, OneTop L P s)
include c hd tops

/-- **Theorem 8, the first half.** At each offset `s` of the cell there is one best `(a, b)`, and it is within `(f + k h) / m` of the line. -/
theorem cell_best : ∀ s ∈ Icc u v, ∃ x y, x ^ 2 + y ^ 2 ≤ ((f + k * h) / m) ^ 2 ∧ BestAt L s (w.A s x y) (w.B s x y) ∧ P s = L s (w.A s x y) (w.B s x y) := by
  intro s hs
  obtain ⟨e, -, hn, -, hb, val, -⟩ := c.reach_one hd rfl tops hs
  refine ⟨e.re, e.im, ?_, hb, val⟩
  have h0 : 0 ≤ (f + k * h) / m := div_nonneg (add_nonneg c.f_nonneg (mul_nonneg c.k_nonneg c.h_nonneg)) c.m_pos.le
  rw [← in_ball h0, mem_closedBall_zero_iff]
  refine hn.trans (div_le_div_of_nonneg_right ?_ c.m_pos.le)
  have := mul_le_mul_of_nonneg_left (c.half s hs) c.k_nonneg
  linarith

/-- The profile and its slope from one offset of the cell to another. -/
lemma cell_two : ∃ p : ℝ → ℝ, TwoSided P p (Icc u v) B1 (B2 + k ^ 2 / m) ∧ (∀ s ∈ Icc u v, ∀ a b, BestAt L s a b → p s = d.s s a b) ∧
    |p w.s0 - w.along d w.s0 w.a0 w.b0| ≤ k * f / m := by
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  have ex := fun s (hs : s ∈ Icc u v) => c.reach_one hd rfl tops hs
  choose! e lt hn hmax hb val al using ex
  refine ⟨fun s => d.s s (w.A s (e s).re (e s).im) (w.B s (e s).re (e s).im), fun s hs s' hs' => ?_, fun s hs a b h => ?_, ?_⟩
  · have := C.two c.m_pos hs hs' (lt s hs) (hmax s hs) (mem_closedBall_zero_iff.mpr (lt s' hs').le) (hmax s' hs')
    rw [al s hs, ← val s hs, ← val s' hs'] at this
    exact this
  · obtain ⟨e1, e2⟩ := h.same (hb s hs).1 fun a' b' hb' => by
      by_cases q : (a', b') = (w.A s (e s).re (e s).im, w.B s (e s).re (e s).im)
      · obtain ⟨q1, q2⟩ := Prod.mk.inj q; rw [q1, q2]
      · exact ((hb s hs).2 a' b' hb' q).le
    simp only [e1, e2]
  · have x := C.cross w.s0 c.middle (e w.s0) (mem_closedBall_zero_iff.mpr (lt _ c.middle).le)
    rw [al _ c.middle] at x
    have y := hn _ c.middle
    rw [sub_self, abs_zero, mul_zero, add_zero] at y
    have a0 : w.A w.s0 (0:ℂ).re (0:ℂ).im = w.a0 := by simp [Frame.A]
    have b0 : w.B w.s0 (0:ℂ).re (0:ℂ).im = w.b0 := by simp [Frame.B]
    rw [a0, b0] at x
    refine x.trans ((mul_le_mul_of_nonneg_left y c.k_nonneg).trans (le_of_eq (by ring)))

/-- **Theorem 8, the second half.** The profile `P` has a slope `p s` at each offset of the cell (at its ends, from inside). It is the slope of the likelihood in `s` with `(a, b)`
held at the best. At the middle it is within `k f / m` of `M_s`, that of the line. From `s` to a later `s'` it changes by between `B1` and `B2 + k² / m` times the way: that is what
a second derivative between these two numbers says. So all over the cell it is within `k f / m + h max(|B1|, |B2 + k² / m|)` of the slope of the line at the middle. -/
theorem cell_slope : ∃ p : ℝ → ℝ, (∀ s ∈ Icc u v, HasDerivWithinAt P (p s) (Icc u v) s) ∧ (∀ s ∈ Icc u v, ∀ a b, BestAt L s a b → p s = d.s s a b) ∧
    |p w.s0 - w.along d w.s0 w.a0 w.b0| ≤ k * f / m ∧
    (∀ s ∈ Icc u v, ∀ s' ∈ Icc u v, s ≤ s' → B1 * (s' - s) ≤ p s' - p s ∧ p s' - p s ≤ (B2 + k ^ 2 / m) * (s' - s)) ∧
    ∀ s ∈ Icc u v, |p s - w.along d w.s0 w.a0 w.b0| ≤ k * f / m + h * max |B1| |B2 + k ^ 2 / m| := by
  obtain ⟨p, h1, h2, h3⟩ := cell_two c hd tops
  refine ⟨p, fun s hs => h1.isSlope hs, h2, h3, fun s hs s' hs' hss => h1.pace hs hs' hss, fun s hs => ?_⟩
  have h4 := h1.near hs c.middle (c.half s hs)
  have h5 := abs_sub_le (p s) (p w.s0) (w.along d w.s0 w.a0 w.b0)
  linarith

/-- Inside the cell the profile has that slope from both sides. -/
theorem cell_slope_inside {s a b : ℝ} (hs : s ∈ Ioo u v) (hb : BestAt L s a b) : HasDerivAt P (d.s s a b) s := by
  obtain ⟨p, h1, h2, -⟩ := cell_slope c hd tops
  have ms : s ∈ Icc u v := ⟨hs.1.le, hs.2.le⟩
  rw [← h2 s ms a b hb]
  exact (h1 s ms).hasDerivAt (Icc_mem_nhds hs.1 hs.2)

/-- So wherever the profile has a second derivative on the cell, it is between them. -/
theorem cell_bend (huv : u < v) {p : ℝ → ℝ} (hp : ∀ s ∈ Icc u v, HasDerivWithinAt P (p s) (Icc u v) s) {s q : ℝ} (hs : s ∈ Icc u v) (hq : HasDerivWithinAt p q (Icc u v) s) :
    B1 ≤ q ∧ q ≤ B2 + k ^ 2 / m := by
  obtain ⟨p', h1, -, -, h4, -⟩ := cell_slope c hd tops
  have same : ∀ x ∈ Icc u v, p x = p' x := fun x hx => (uniqueDiffOn_Icc huv x hx).eq_deriv _ (hp x hx) (h1 x hx)
  have i := hasDerivWithinAt_id s (Icc u v)
  have g1 : MonotoneOn (fun x => p x - B1 * id x) (Icc u v) := fun x hx y hy hxy => by
    have := (h4 x hx y hy hxy).1
    simp only [same x hx, same y hy, id]; linarith
  have g2 : AntitoneOn (fun x => p x - (B2 + k ^ 2 / m) * id x) (Icc u v) := fun x hx y hy hxy => by
    have := (h4 x hx y hy hxy).2
    simp only [same x hx, same y hy, id]; linarith
  have d1 := (hq.sub (i.const_mul B1)).derivWithin (uniqueDiffOn_Icc huv s hs)
  have d2 := (hq.sub (i.const_mul (B2 + k ^ 2 / m))).derivWithin (uniqueDiffOn_Icc huv s hs)
  have e1 : 0 ≤ derivWithin (fun x => p x - B1 * id x) (Icc u v) s := g1.derivWithin_nonneg
  have e2 : derivWithin (fun x => p x - (B2 + k ^ 2 / m) * id x) (Icc u v) s ≤ 0 := g2.derivWithin_nonpos
  change derivWithin (fun x => p x - B1 * id x) (Icc u v) s = _ at d1
  change derivWithin (fun x => p x - (B2 + k ^ 2 / m) * id x) (Icc u v) s = _ at d2
  rw [d1] at e1; rw [d2] at e2
  constructor <;> linarith

/-- **The slope at the middle**, as the package asks it at the ends of a cell, each as a cell of its own without a width: it is within `k f / m` of that of the line. -/
theorem middle_slope : ∃ a b, BestAt L w.s0 a b ∧ P w.s0 = L w.s0 a b ∧ |d.s w.s0 a b - w.along d w.s0 w.a0 w.b0| ≤ k * f / m := by
  obtain ⟨x, y, -, h1, h2⟩ := cell_best c hd tops _ c.middle
  obtain ⟨p, -, h3, h4, -⟩ := cell_slope c hd tops
  exact ⟨_, _, h1, h2, by rw [← h3 _ c.middle _ _ h1]; exact h4⟩

/-! ### What the profile does on the cell -/

/-- **A cell with a slope above 0 all over.** The slope at the middle is above 0 by more than `k f / m` and `h` times the most that the second derivative of the profile is. Then
the profile rises all over the cell, and its slope is above 0 everywhere on it. -/
theorem cell_rises (pos : 0 < w.along d w.s0 w.a0 w.b0 - (k * f / m + h * max |B1| |B2 + k ^ 2 / m|)) :
    Run.rises.Holds P u v ∧ ∀ s ∈ Icc u v, ∀ a b, BestAt L s a b → 0 < d.s s a b := by
  obtain ⟨p, h1, h2, h3⟩ := cell_two c hd tops
  have all : ∀ s ∈ Icc u v, 0 < p s := fun s hs => by
    have := h1.near hs c.middle (c.half s hs)
    linarith [(abs_le.mp this).1, (abs_le.mp h3).1]
  exact ⟨h1.rises le_rfl le_rfl fun s hs => all s ⟨hs.1.le, hs.2.le⟩, fun s hs a b h => by rw [← h2 s hs a b h]; exact all s hs⟩

/-- **And one with a slope below 0 all over.** -/
theorem cell_falls (neg : w.along d w.s0 w.a0 w.b0 + (k * f / m + h * max |B1| |B2 + k ^ 2 / m|) < 0) :
    Run.falls.Holds P u v ∧ ∀ s ∈ Icc u v, ∀ a b, BestAt L s a b → d.s s a b < 0 := by
  obtain ⟨p, h1, h2, h3⟩ := cell_two c hd tops
  have all : ∀ s ∈ Icc u v, p s < 0 := fun s hs => by
    have := h1.near hs c.middle (c.half s hs)
    linarith [(abs_le.mp this).2, (abs_le.mp h3).2]
  exact ⟨h1.falls le_rfl le_rfl fun s hs => all s ⟨hs.1.le, hs.2.le⟩, fun s hs a b h => by rw [← h2 s hs a b h]; exact all s hs⟩

/-- **A cell on which the slope only rises (`0 < B1`) or only falls (`B2 + k² / m < 0`)**, with a sign of it at both ends: the profile rises, falls, rises and then falls, or falls
and then rises, by the two signs. -/
theorem cell_turns (huv : u < v) (bend : 0 < B1 ∨ B2 + k ^ 2 / m < 0) {a b a' b' : ℝ} (hu : BestAt L u a b) (hv : BestAt L v a' b') (h1 : d.s u a b ≠ 0) (h2 : d.s v a' b' ≠ 0) :
    (Run.ofSlopes (d.s u a b) (d.s v a' b')).Holds P u v := by
  obtain ⟨p, q1, q2, -⟩ := cell_two c hd tops
  rw [← q2 u ⟨le_rfl, huv.le⟩ _ _ hu, ← q2 v ⟨huv.le, le_rfl⟩ _ _ hv] at *
  exact q1.run huv bend h1 h2

/-- **One peak**: the slope only falls, from above 0 to below. -/
theorem cell_hill (huv : u < v) (bend : B2 + k ^ 2 / m < 0) {a b a' b' : ℝ} (hu : BestAt L u a b) (hv : BestAt L v a' b') (h1 : 0 < d.s u a b) (h2 : d.s v a' b' < 0) : Run.hill.Holds P u v := by
  have := cell_turns c hd tops huv (Or.inr bend) hu hv h1.ne' h2.ne
  rwa [Run.ofSlopes_ends.2.2.mpr ⟨h1, h2.not_gt⟩] at this

/-- **One valley**: the slope only rises, from below 0 to above. -/
theorem cell_valley (huv : u < v) (bend : 0 < B1) {a b a' b' : ℝ} (hu : BestAt L u a b) (hv : BestAt L v a' b') (h1 : d.s u a b < 0) (h2 : 0 < d.s v a' b') : Run.valley.Holds P u v := by
  have := cell_turns c hd tops huv (Or.inl bend) hu hv h1.ne h2.ne'
  unfold Run.ofSlopes at this
  simpa [h1.not_gt, h2] using this

/-- **Where two cells meet.** Whatever the profile does on the cell, it rises where the cell starts, or ends, exactly if the slope of the likelihood in `s` at the best `(a, b)`
there is above 0. That number is the same for the two cells that meet there, so they agree. -/
theorem cell_ends (huv : u < v) {q : Run} (hq : q.Holds P u v) :
    (∀ a b, BestAt L u a b → d.s u a b ≠ 0 → (q.startsUp ↔ 0 < d.s u a b)) ∧ ∀ a b, BestAt L v a b → d.s v a b ≠ 0 → (q.endsUp ↔ 0 < d.s v a b) := by
  obtain ⟨p, h1, h2, -⟩ := cell_slope c hd tops
  have mu : u ∈ Icc u v := ⟨le_rfl, huv.le⟩
  have mv : v ∈ Icc u v := ⟨huv.le, le_rfl⟩
  constructor <;> intro a b h h0
  · exact Run.startsUp_iff hq huv (by rw [← h2 u mu a b h]; exact h1 u mu) h0
  · exact Run.endsUp_iff hq huv (by rw [← h2 v mv a b h]; exact h1 v mv) h0

end Smooth

/-! ## The paragraph below Theorem 9: ages that the offset passes on the cell -/

/-- With `(a, b)` held on the line, or at a held way from it, what the passing rows add falls by no more than `down` for each step of 1 in `s`. -/
def FallsAtMost (w : Frame) (X : ℝ → ℝ → ℝ → ℝ) (u v r down : ℝ) : Prop :=
  ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → ∀ s ∈ Icc u v, ∀ s' ∈ Icc u v, s ≤ s' → -down * (s' - s) ≤ X s' (w.A s' x y) (w.B s' x y) - X s (w.A s x y) (w.B s x y)

/-- And rises by no more than `up`. -/
def RisesAtMost (w : Frame) (X : ℝ → ℝ → ℝ → ℝ) (u v r up : ℝ) : Prop :=
  ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → ∀ s ∈ Icc u v, ∀ s' ∈ Icc u v, s ≤ s' → X s' (w.A s' x y) (w.B s' x y) - X s (w.A s x y) (w.B s x y) ≤ up * (s' - s)

section Passing
variable (c : Checked w d u v h r m k B1 B2 f eps) (hd : d.Of L0 (w.region u v r)) (small : SmallAcross w X u v r eps)
  (hL : ∀ s ∈ Icc u v, ∀ a b, 0 < b → L s a b = L0 s a b + X s a b) (tops : ∀ s ∈ Icc u v, OneTop L P s)
include c hd small hL tops

/-- **There is a best `(a, b)` at each offset of such a cell**, the passing included, and it is within `(f + k h + eps) / m` of the line. Nothing is asked of the second derivatives
of the rows that are passed. -/
theorem passing_best : ∀ s ∈ Icc u v, ∃ x y, x ^ 2 + y ^ 2 ≤ ((f + k * h + eps) / m) ^ 2 ∧ 0 < w.B s x y ∧ (∀ a' b', 0 < b' → L s a' b' ≤ L s (w.A s x y) (w.B s x y)) ∧
    P s = L s (w.A s x y) (w.B s x y) := by
  intro s hs
  obtain ⟨e, he, -, hn, hb, -, -, best, val⟩ := c.reach hd small hL tops hs (c.half s hs) le_rfl
  refine ⟨e.re, e.im, ?_, hb, best, by rw [hL s hs _ _ hb]; exact val⟩
  have h0 : 0 ≤ (f + k * h + eps) / m := div_nonneg (add_nonneg (add_nonneg c.f_nonneg (mul_nonneg c.k_nonneg c.h_nonneg)) c.eps_nonneg) c.m_pos.le
  rw [← in_ball h0, mem_closedBall_zero_iff]; exact hn

/-- **From below.** From one offset of the cell to a later one the profile rises by at least the way times the slope at the middle, less `k (f + k h + eps) / m + h max(|B1|, |B2|)`
and `down`. -/
theorem passing_gain {down : ℝ} (fall : FallsAtMost w X u v r down) : ∀ s ∈ Icc u v, ∀ s' ∈ Icc u v, s ≤ s' →
    (w.along d w.s0 w.a0 w.b0 - (k * ((f + k * h + eps) / m) + h * max |B1| |B2|) - down) * (s' - s) ≤ P s' - P s := by
  intro s hs s' hs' hss
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  obtain ⟨e, he, -, hn, -, -, -, -, val⟩ := c.reach hd small hL tops hs (c.half s hs) le_rfl
  obtain ⟨e', -, -, -, -, -, hmax', -, val'⟩ := c.reach hd small hL tops hs' (c.half s' hs') le_rfl
  have sub : Icc s s' ⊆ Icc u v := Icc_subset_Icc hs.1 hs'.2
  have h1 := (C.held (c := w.along d w.s0 w.a0 w.b0 - (k * ((f + k * h + eps) / m) + h * max |B1| |B2|)) hss sub he).1 fun x hx => by
    linarith [(abs_le.mp (c.near hd he hn (sub hx))).1]
  have h2 := hmax' e he
  have h3 := fall e.re e.im ((in_ball c.r_pos.le).mp he) s hs s' hs' hss
  rw [val, val']
  linarith

/-- **From above.** -/
theorem passing_loss {up : ℝ} (rise : RisesAtMost w X u v r up) : ∀ s ∈ Icc u v, ∀ s' ∈ Icc u v, s ≤ s' →
    P s' - P s ≤ (w.along d w.s0 w.a0 w.b0 + (k * ((f + k * h + eps) / m) + h * max |B1| |B2|) + up) * (s' - s) := by
  intro s hs s' hs' hss
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  obtain ⟨e, -, -, -, -, -, hmax, -, val⟩ := c.reach hd small hL tops hs (c.half s hs) le_rfl
  obtain ⟨e', he', -, hn', -, -, -, -, val'⟩ := c.reach hd small hL tops hs' (c.half s' hs') le_rfl
  have sub : Icc s s' ⊆ Icc u v := Icc_subset_Icc hs.1 hs'.2
  have h1 := (C.held (c := w.along d w.s0 w.a0 w.b0 + (k * ((f + k * h + eps) / m) + h * max |B1| |B2|)) hss sub he').2 fun x hx => by
    linarith [(abs_le.mp (c.near hd he' hn' (sub hx))).2]
  have h2 := hmax e' he'
  have h3 := rise e'.re e'.im ((in_ball c.r_pos.le).mp he') s hs s' hs' hss
  rw [val, val']
  linarith

/-- **A cell on which ages are passed, with a slope above 0 but for the passing.** The profile rises all over it. The numbers are those of the page; `down` is the most by which the
passing rows fall with `s`. -/
theorem passing_rises {down : ℝ} (fall : FallsAtMost w X u v r down) (pos : 0 < w.along d w.s0 w.a0 w.b0 - (k * ((f + k * h + eps) / m) + h * max |B1| |B2|) - down) :
    Run.rises.Holds P u v := fun s hs s' hs' hss => by
  have := passing_gain c hd small hL tops fall s hs s' hs' hss.le
  have := mul_pos pos (sub_pos.mpr hss)
  linarith

/-- **And one with a slope below 0.** -/
theorem passing_falls {up : ℝ} (rise : RisesAtMost w X u v r up) (neg : w.along d w.s0 w.a0 w.b0 + (k * ((f + k * h + eps) / m) + h * max |B1| |B2|) + up < 0) :
    Run.falls.Holds P u v := fun s hs s' hs' hss => by
  have := passing_loss c hd small hL tops rise s hs s' hs' hss.le
  have := mul_neg_of_neg_of_pos neg (sub_pos.mpr hss)
  linarith

/-- **The slope at every offset but the passing.** Wherever on the cell the likelihood has slopes in `s`, `a` and `b` at the best `(a, b)`, from inside the cell, that in `s` is
within the same bounds. So where such a cell meets another, at an offset at which no age is passed, the sign of the slope there is that of this cell. -/
theorem passing_slope (huv : u < v) {s a b gs ga gb : ℝ} (hs : s ∈ Icc u v) (hb : BestAt L s a b)
    (hg : HasFDerivWithinAt (fun p : ℝ × ℝ × ℝ => L p.1 p.2.1 p.2.2) (slopeMap gs ga gb) (Icc u v ×ˢ univ) (s, a, b)) :
    (∀ down, FallsAtMost w X u v r down → w.along d w.s0 w.a0 w.b0 - (k * ((f + k * h + eps) / m) + h * max |B1| |B2|) - down ≤ gs) ∧
      ∀ up, RisesAtMost w X u v r up → gs ≤ w.along d w.s0 w.a0 w.b0 + (k * ((f + k * h + eps) / m) + h * max |B1| |B2|) + up := by
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  obtain ⟨e, he, -, hn, pos, -, -, best, -⟩ := c.reach hd small hL tops hs (c.half s hs) le_rfl
  obtain ⟨ea, eb⟩ := hb.same pos best
  -- no slope in `a` and `b`
  have flat : ∀ q : ℝ × ℝ, ga * q.1 + gb * q.2 = 0 := by
    have i : HasFDerivAt (fun t : ℝ × ℝ => (s, t)) (ContinuousLinearMap.inr ℝ ℝ (ℝ × ℝ)) (a, b) := hasFDerivAt_prodMk_right s (a, b)
    have j := hg.comp (a, b) (i.hasFDerivWithinAt (s := univ)) fun t _ => ⟨hs, mem_univ _⟩
    rw [hasFDerivWithinAt_univ] at j
    have top : IsLocalMax (fun t : ℝ × ℝ => L s t.1 t.2) (a, b) := by
      filter_upwards [up_open.mem_nhds (show (a, b) ∈ {p : ℝ × ℝ | 0 < p.2} from hb.1)] with t ht
      by_cases q : t = (a, b)
      · rw [q]
      · exact (hb.2 t.1 t.2 ht q).le
    have z := top.hasFDerivAt_eq_zero j
    intro q
    have := congrArg (fun f : ℝ × ℝ →L[ℝ] ℝ => f q) z
    simpa using this
  -- the likelihood with the way from the line held
  have dd : HasDerivWithinAt (fun s => L s (w.A s e.re e.im) (w.B s e.re e.im)) gs (Icc u v) s := by
    have i := hasDerivWithinAt_id s (Icc u v)
    have dA : HasDerivWithinAt (fun s => w.A s e.re e.im) w.ta (Icc u v) s := by
      refine ((((i.sub_const w.s0).const_mul w.ta).const_add w.a0).add_const (w.a1 * e.re) |>.add_const (w.a2 * e.im)).congr_deriv (mul_one _)
    have dB : HasDerivWithinAt (fun s => w.B s e.re e.im) w.tb (Icc u v) s := by
      refine ((((i.sub_const w.s0).const_mul w.tb).const_add w.b0).add_const (w.b1 * e.re) |>.add_const (w.b2 * e.im)).congr_deriv (mul_one _)
    rw [← ea, ← eb] at hg
    have maps : MapsTo (fun s => (id s, w.A s e.re e.im, w.B s e.re e.im)) (Icc u v) (Icc u v ×ˢ univ) := fun s' hs' => mk_mem_prod hs' (mem_univ _)
    refine (hg.comp_hasDerivWithinAt s (i.prodMk (dA.prodMk dB)) maps).congr_deriv ?_
    have := flat (w.ta, w.tb)
    simp only [slopeMap_apply]
    linarith
  have ball := (in_ball c.r_pos.le).mp he
  have split : ∀ x ∈ Icc u v, L x (w.A x e.re e.im) (w.B x e.re e.im) = L0 x (w.A x e.re e.im) (w.B x e.re e.im) + X x (w.A x e.re e.im) (w.B x e.re e.im) := fun x hx =>
    hL x hx _ _ (c.bounds.up x hx _ _ ball)
  have i := hasDerivWithinAt_id s (Icc u v)
  constructor
  · intro down fall
    set q := w.along d w.s0 w.a0 w.b0 - (k * ((f + k * h + eps) / m) + h * max |B1| |B2|) with hq
    have mo : MonotoneOn (fun x => L x (w.A x e.re e.im) (w.B x e.re e.im) - (q - down) * id x) (Icc u v) := fun x hx y hy hxy => by
      have h1 := (C.held (c := q) hxy (Icc_subset_Icc hx.1 hy.2) he).1 fun z hz => by
        linarith [(abs_le.mp (c.near hd he hn (Icc_subset_Icc hx.1 hy.2 hz))).1]
      have h2 := fall e.re e.im ball x hx y hy hxy
      simp only [split x hx, split y hy, id]; linarith
    have d1 := (dd.sub (i.const_mul (q - down))).derivWithin (uniqueDiffOn_Icc huv s hs)
    have e1 : 0 ≤ derivWithin (fun x => L x (w.A x e.re e.im) (w.B x e.re e.im) - (q - down) * id x) (Icc u v) s := mo.derivWithin_nonneg
    change derivWithin (fun x => L x (w.A x e.re e.im) (w.B x e.re e.im) - (q - down) * id x) (Icc u v) s = _ at d1
    rw [d1] at e1; linarith
  · intro up rise
    set q := w.along d w.s0 w.a0 w.b0 + (k * ((f + k * h + eps) / m) + h * max |B1| |B2|) with hq
    have mo : AntitoneOn (fun x => L x (w.A x e.re e.im) (w.B x e.re e.im) - (q + up) * id x) (Icc u v) := fun x hx y hy hxy => by
      have h1 := (C.held (c := q) hxy (Icc_subset_Icc hx.1 hy.2) he).2 fun z hz => by
        linarith [(abs_le.mp (c.near hd he hn (Icc_subset_Icc hx.1 hy.2 hz))).2]
      have h2 := rise e.re e.im ball x hx y hy hxy
      simp only [split x hx, split y hy, id]; linarith
    have d1 := (dd.sub (i.const_mul (q + up))).derivWithin (uniqueDiffOn_Icc huv s hs)
    have e1 : derivWithin (fun x => L x (w.A x e.re e.im) (w.B x e.re e.im) - (q + up) * id x) (Icc u v) s ≤ 0 := mo.derivWithin_nonpos
    change derivWithin (fun x => L x (w.A x e.re e.im) (w.B x e.re e.im) - (q + up) * id x) (Icc u v) s = _ at d1
    rw [d1] at e1; linarith

/-- **How far a point `(a0, b0)` is below the best at its offset**: by `(f + eps)² / (2 m)` at most. -/
theorem passing_height : P w.s0 ≤ L w.s0 w.a0 w.b0 + (f + eps) ^ 2 / (2 * m) := by
  have C := c.bounds.core hd c.r_pos.le c.k_nonneg
  have m0 : (0:ℂ) ∈ closedBall (0:ℂ) r := mem_closedBall_self c.r_pos.le
  obtain ⟨e, he, -, -, pos, -, -, -, val⟩ := c.reach hd small hL tops c.middle (c.half _ c.middle) le_rfl
  have h1 := C.above _ c.middle _ c.middle 0 m0 e he
  have h2 := small _ c.middle 0 0 e.re e.im (by nlinarith [sq_nonneg r]) ((in_ball c.r_pos.le).mp he)
  have h3 := c.side hd c.middle (h' := 0) (by simp)
  have h4 := real_inner_le_norm (w.across d w.s0 (w.A w.s0 0 0) (w.B w.s0 0 0)) e
  have a0 : w.A w.s0 0 0 = w.a0 := by simp [Frame.A]
  have b0 : w.B w.s0 0 0 = w.b0 := by simp [Frame.B]
  have b0' : 0 < w.b0 := by have := c.bounds.up _ c.middle 0 0 (by nlinarith [sq_nonneg r]); rwa [b0] at this
  simp only [Complex.zero_re, Complex.zero_im, sub_self, abs_zero, mul_zero, sub_zero, add_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, a0, b0] at h1 h2 h3 h4
  rw [← Complex.norm_eq_sqrt_sq_add_sq] at h2
  rw [val, hL _ c.middle _ _ b0']
  have h5 := mul_le_mul_of_nonneg_right h3 (norm_nonneg e)
  have h6 : (f + eps) * ‖e‖ - m / 2 * ‖e‖ ^ 2 ≤ (f + eps) ^ 2 / (2 * m) := by
    have := c.m_pos
    rw [le_div_iff₀ (by positivity)]
    nlinarith [sq_nonneg (f + eps - m * ‖e‖)]
  linarith

end Passing

/-! ## The heights of Theorem 11 -/

/-- **How far a point `(a0, b0)` is below the best at its offset**, where no age is passed: by `f² / (2 m)` at most, for the slopes `f` across there. -/
theorem middle_height (c : Checked w d u v h r m k B1 B2 f 0) (hd : d.Of L (w.region u v r)) (tops : ∀ s ∈ Icc u v, OneTop L P s) : P w.s0 ≤ L w.s0 w.a0 w.b0 + f ^ 2 / (2 * m) := by
  have := passing_height c hd (X := fun _ _ _ => 0) (fun s _ x y x' y' _ _ => by simp) (fun s _ a b _ => (add_zero _).symm) tops
  rwa [add_zero] at this

/-- **The height of a peak.** The first numbers are those of a cell on which the slope of the profile falls, by `D > 0` or more for each step of 1 (`B2 + k² / m ≤ -D`). The second
are those of one offset `w'.s0` on it, as a cell without a width, with a point `(a0, b0)` there. Then the profile is nowhere on the first cell higher than the likelihood at that
point and `g² / (2 D) + f² / (2 m)`, where `g` is the most that the slope of the profile is there. So no peak on the cell is higher. -/
theorem peak_height (c : Checked w d u v h r m k B1 B2 f 0) (hd : d.Of L (w.region u v r)) (tops : ∀ s ∈ Icc u v, OneTop L P s) {D : ℝ} (hD : 0 < D) (bend : B2 + k ^ 2 / m ≤ -D)
    {w' : Frame} {h' r' m' k' B1' B2' f' : ℝ} (c' : Checked w' d w'.s0 w'.s0 h' r' m' k' B1' B2' f' 0) (hd' : d.Of L (w'.region w'.s0 w'.s0 r')) (on : w'.s0 ∈ Icc u v)
    {g : ℝ} (hg : |w'.along d w'.s0 w'.a0 w'.b0| + k' * f' / m' ≤ g) :
    ∀ s ∈ Icc u v, P s ≤ L w'.s0 w'.a0 w'.b0 + g ^ 2 / (2 * D) + f' ^ 2 / (2 * m') := by
  have tops' : ∀ s ∈ Icc w'.s0 w'.s0, OneTop L P s := fun s hs => by obtain rfl : s = w'.s0 := le_antisymm hs.2 hs.1; exact tops _ on
  obtain ⟨p, h1, h2, -⟩ := cell_two c hd tops
  obtain ⟨a, b, h3, -, h4⟩ := middle_slope c' hd' tops'
  have h5 : |p w'.s0| ≤ g := by
    rw [h2 _ on _ _ h3]
    have := abs_sub_abs_le_abs_sub (d.s w'.s0 a b) (w'.along d w'.s0 w'.a0 w'.b0)
    linarith
  intro s hs
  have h6 := h1.height hD bend on h5 s hs
  have h7 := middle_height c' hd' tops'
  linarith

/-- **The same where the slope is only known to fall** (`B2 + k² / m ≤ 0`): the slope at the point times the width of the cell takes the place of `g² / (2 D)`. -/
theorem peak_height_flat (c : Checked w d u v h r m k B1 B2 f 0) (hd : d.Of L (w.region u v r)) (tops : ∀ s ∈ Icc u v, OneTop L P s) (bend : B2 + k ^ 2 / m ≤ 0)
    {w' : Frame} {h' r' m' k' B1' B2' f' : ℝ} (c' : Checked w' d w'.s0 w'.s0 h' r' m' k' B1' B2' f' 0) (hd' : d.Of L (w'.region w'.s0 w'.s0 r')) (on : w'.s0 ∈ Icc u v)
    {g : ℝ} (hg : |w'.along d w'.s0 w'.a0 w'.b0| + k' * f' / m' ≤ g) :
    ∀ s ∈ Icc u v, P s ≤ L w'.s0 w'.a0 w'.b0 + g * (v - u) + f' ^ 2 / (2 * m') := by
  have tops' : ∀ s ∈ Icc w'.s0 w'.s0, OneTop L P s := fun s hs => by obtain rfl : s = w'.s0 := le_antisymm hs.2 hs.1; exact tops _ on
  obtain ⟨p, h1, h2, -⟩ := cell_two c hd tops
  obtain ⟨a, b, h3, -, h4⟩ := middle_slope c' hd' tops'
  have h5 : |p w'.s0| ≤ g := by
    rw [h2 _ on _ _ h3]
    have := abs_sub_abs_le_abs_sub (d.s w'.s0 a b) (w'.along d w'.s0 w'.a0 w'.b0)
    linarith
  intro s hs
  have h6 := h1.height_flat bend on h5 s hs
  have h7 := middle_height c' hd' tops'
  linarith

/-- **The same from the numbers of one cell alone**, with any `G` that the slope of the profile is nowhere on it larger than. (So for a peak that is at an age which the offset
passes: a cell about the age, for the rows as they are beyond it.) -/
theorem cell_height (c : Checked w d u v h r m k B1 B2 f 0) (hd : d.Of L (w.region u v r)) (tops : ∀ s ∈ Icc u v, OneTop L P s) {G : ℝ}
    (hG : |w.along d w.s0 w.a0 w.b0| + (k * f / m + h * max |B1| |B2 + k ^ 2 / m|) ≤ G) : ∀ s ∈ Icc u v, P s ≤ L w.s0 w.a0 w.b0 + G * (v - u) + f ^ 2 / (2 * m) := by
  intro s hs
  obtain ⟨p, h1, -, -, -, h2⟩ := cell_slope c hd tops
  have h3 := middle_height c hd tops
  have h4 : ‖P s - P w.s0‖ ≤ G * ‖s - w.s0‖ := (convex_Icc u v).norm_image_sub_le_of_norm_hasDerivWithin_le h1 (fun x hx => by
    have := h2 x hx
    have := abs_sub_abs_le_abs_sub (p x) (w.along d w.s0 w.a0 w.b0)
    rw [Real.norm_eq_abs]; linarith) c.middle hs
  have G0 : 0 ≤ G := by
    have := h2 _ c.middle
    linarith [abs_nonneg (w.along d w.s0 w.a0 w.b0), abs_nonneg (p w.s0 - w.along d w.s0 w.a0 w.b0)]
  have h5 : ‖s - w.s0‖ ≤ v - u := by
    rw [Real.norm_eq_abs, abs_le]
    constructor <;> linarith [hs.1, hs.2, c.middle.1, c.middle.2]
  rw [Real.norm_eq_abs] at h4
  have := (le_abs_self _).trans (h4.trans (mul_le_mul_of_nonneg_left h5 G0))
  linarith

/-! ## To supply what is asked of the rows that are passed -/

/-- The package adds `max(|B1|, |B2 + k² / m|) + k² / m` for each step from the middle on a cell with such rows, which is no less than what `passing_rises` and `passing_falls` ask. -/
lemma passing_numbers (hm : 0 < m) : max |B1| |B2| ≤ max |B1| |B2 + k ^ 2 / m| + k ^ 2 / m := by
  have q : 0 ≤ k ^ 2 / m := by positivity
  refine max_le ((le_max_left _ _).trans (le_add_of_nonneg_right q)) ?_
  have h1 := abs_sub_abs_le_abs_sub B2 (B2 + k ^ 2 / m)
  have h2 : |B2 - (B2 + k ^ 2 / m)| = k ^ 2 / m := by rw [sub_add_cancel_left, abs_neg, abs_of_nonneg q]
  linarith [le_max_right |B1| |B2 + k ^ 2 / m|]

/-- **The change across the line**, from slopes `Xa` and `Xb` in `a` and `b` at each offset of the cell, the passing included: those the two ways across have squares of a sum of
`eps²` at most. -/
theorem SmallAcross.of_slopes (hr : 0 ≤ r) (heps : 0 ≤ eps) {Xa Xb : ℝ → ℝ → ℝ → ℝ}
    (slopes : ∀ s ∈ Icc u v, ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → HasFDerivAt (fun t : ℝ × ℝ => X s t.1 t.2)
      (Xa s (w.A s x y) (w.B s x y) • ContinuousLinearMap.fst ℝ ℝ ℝ + Xb s (w.A s x y) (w.B s x y) • ContinuousLinearMap.snd ℝ ℝ ℝ) (w.A s x y, w.B s x y))
    (size : ∀ s ∈ Icc u v, ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → (w.a1 * Xa s (w.A s x y) (w.B s x y) + w.b1 * Xb s (w.A s x y) (w.B s x y)) ^ 2 +
      (w.a2 * Xa s (w.A s x y) (w.B s x y) + w.b2 * Xb s (w.A s x y) (w.B s x y)) ^ 2 ≤ eps ^ 2) : SmallAcross w X u v r eps := by
  intro s hs x y x' y' h1 h2
  set e : ℂ := ⟨x, y⟩ with he
  set e' : ℂ := ⟨x', y'⟩ with he'
  have me : e ∈ closedBall (0:ℂ) r := (in_ball hr).mpr h1
  have me' : e' ∈ closedBall (0:ℂ) r := (in_ball hr).mpr h2
  have ball : ∀ z ∈ Icc (0:ℝ) 1, (e + z • (e' - e)).re ^ 2 + (e + z • (e' - e)).im ^ 2 ≤ r ^ 2 := fun z hz => (in_ball hr).mp (way_ball me me' hz)
  have T := line_le (c := eps * ‖e' - e‖) (f := fun z : ℝ => X s (w.A s (e + z • (e' - e)).re (e + z • (e' - e)).im) (w.B s (e + z • (e' - e)).re (e + z • (e' - e)).im)) (fun z hz => by
    have i := hasDerivWithinAt_id z (Icc (0:ℝ) 1)
    have dA : HasDerivWithinAt (fun z : ℝ => w.A s (e + z • (e' - e)).re (e + z • (e' - e)).im) (w.a1 * (e' - e).re + w.a2 * (e' - e).im) (Icc 0 1) z := by
      refine ((i.const_mul (w.a1 * (e' - e).re + w.a2 * (e' - e).im)).const_add (w.A s e.re e.im)).congr_deriv (mul_one _) |>.congr (fun y _ => ?_) ?_ <;>
        simp [Frame.A] <;> ring
    have dB : HasDerivWithinAt (fun z : ℝ => w.B s (e + z • (e' - e)).re (e + z • (e' - e)).im) (w.b1 * (e' - e).re + w.b2 * (e' - e).im) (Icc 0 1) z := by
      refine ((i.const_mul (w.b1 * (e' - e).re + w.b2 * (e' - e).im)).const_add (w.B s e.re e.im)).congr_deriv (mul_one _) |>.congr (fun y _ => ?_) ?_ <;>
        simp [Frame.B] <;> ring
    exact (slopes s hs _ _ (ball z hz)).comp_hasDerivWithinAt z (dA.prodMk dB)) (fun z hz => by
    refine le_trans (le_of_eq ?_) ((le_abs_self _).trans (plane_cauchy heps (size s hs _ _ (ball z hz)) (e' - e)))
    simp; ring) 1 ⟨zero_le_one, le_rfl⟩
  simp only [zero_smul, add_zero, one_smul, add_sub_cancel, mul_one] at T
  rw [Complex.norm_eq_sqrt_sq_add_sq] at T
  simp only [he, he', Complex.sub_re, Complex.sub_im] at T
  linarith

/-- A continuous function whose slope is `q` or more at every number but some few rises by `q` or more for each step of 1. -/
lemma rise_but_at (F : Finset ℝ) {g : ℝ → ℝ} {q : ℝ} : ∀ {u v : ℝ}, ContinuousOn g (Icc u v) → (∀ s ∈ Ioo u v, s ∉ F → ∃ g' : ℝ, HasDerivAt g g' s ∧ q ≤ g') → u ≤ v →
    q * (v - u) ≤ g v - g u := by
  induction F using Finset.induction_on with
  | empty =>
    intro u v cont slope huv
    have dd : ∀ y ∈ interior (Icc u v), ∃ g' : ℝ, HasDerivAt g g' y ∧ q ≤ g' := fun y hy => by rw [interior_Icc] at hy; exact slope y hy (Finset.notMem_empty y)
    refine (convex_Icc u v).mul_sub_le_image_sub_of_le_deriv cont (fun y hy => ?_) (fun y hy => ?_) u ⟨le_rfl, huv⟩ v ⟨huv, le_rfl⟩ huv <;> obtain ⟨g', h1, h2⟩ := dd y hy
    · exact h1.differentiableAt.differentiableWithinAt
    · rw [h1.deriv]; exact h2
  | insert p F _ ih =>
    intro u v cont slope huv
    by_cases hp : p ∈ Ioo u v
    · have k1 := ih (cont.mono (Icc_subset_Icc_right hp.2.le)) (fun s hs hF => slope s ⟨hs.1, hs.2.trans hp.2⟩ (by
        rw [Finset.mem_insert, not_or]; exact ⟨hs.2.ne, hF⟩)) hp.1.le
      have k2 := ih (cont.mono (Icc_subset_Icc_left hp.1.le)) (fun s hs hF => slope s ⟨hp.1.trans hs.1, hs.2⟩ (by
        rw [Finset.mem_insert, not_or]; exact ⟨hs.1.ne', hF⟩)) hp.2.le
      linarith
    · exact ih cont (fun s hs hF => slope s hs (by
        rw [Finset.mem_insert, not_or]; exact ⟨fun e => hp (e ▸ hs), hF⟩)) huv

/-- **The change along the line**, from a slope at every offset of the cell but those (`F`) at which an age is passed, where it is enough that what the rows add is continuous. -/
theorem FallsAtMost.of_slope {down : ℝ} (F : Finset ℝ) (cont : ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → ContinuousOn (fun s => X s (w.A s x y) (w.B s x y)) (Icc u v))
    (slope : ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → ∀ s ∈ Ioo u v, s ∉ F → ∃ g : ℝ, HasDerivAt (fun s => X s (w.A s x y) (w.B s x y)) g s ∧ -down ≤ g) : FallsAtMost w X u v r down :=
  fun x y h _ hs _ hs' hss => rise_but_at F ((cont x y h).mono (Icc_subset_Icc hs.1 hs'.2)) (fun z hz => slope x y h z ⟨hs.1.trans_lt hz.1, hz.2.trans_le hs'.2⟩) hss

/-- And from above. -/
theorem RisesAtMost.of_slope {up : ℝ} (F : Finset ℝ) (cont : ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → ContinuousOn (fun s => X s (w.A s x y) (w.B s x y)) (Icc u v))
    (slope : ∀ x y, x ^ 2 + y ^ 2 ≤ r ^ 2 → ∀ s ∈ Ioo u v, s ∉ F → ∃ g : ℝ, HasDerivAt (fun s => X s (w.A s x y) (w.B s x y)) g s ∧ g ≤ up) : RisesAtMost w X u v r up :=
  fun x y h _ hs _ hs' hss => by
    have := rise_but_at (q := -up) F ((cont x y h).neg.mono (Icc_subset_Icc hs.1 hs'.2)) (fun z hz hF => by
      obtain ⟨g, h1, h2⟩ := slope x y h z ⟨hs.1.trans_lt hz.1, hz.2.trans_le hs'.2⟩ hF
      exact ⟨-g, h1.neg, neg_le_neg h2⟩) hss
    simp only [Pi.neg_apply] at this
    linarith

end Cell

end Surpyval

#print axioms Surpyval.cell_best
#print axioms Surpyval.cell_slope
#print axioms Surpyval.cell_slope_inside
#print axioms Surpyval.cell_bend
#print axioms Surpyval.middle_slope
#print axioms Surpyval.cell_rises
#print axioms Surpyval.cell_falls
#print axioms Surpyval.cell_turns
#print axioms Surpyval.cell_hill
#print axioms Surpyval.cell_valley
#print axioms Surpyval.cell_ends
#print axioms Surpyval.passing_best
#print axioms Surpyval.passing_gain
#print axioms Surpyval.passing_loss
#print axioms Surpyval.passing_rises
#print axioms Surpyval.passing_falls
#print axioms Surpyval.passing_slope
#print axioms Surpyval.passing_height
#print axioms Surpyval.middle_height
#print axioms Surpyval.peak_height
#print axioms Surpyval.peak_height_flat
#print axioms Surpyval.cell_height
#print axioms Surpyval.OneTop.of_concave
#print axioms Surpyval.OneTop.of_one
#print axioms Surpyval.SmallAcross.of_slopes
#print axioms Surpyval.FallsAtMost.of_slope
#print axioms Surpyval.RisesAtMost.of_slope
