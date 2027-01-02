import SurpyvalProofs.OffsetCharts
import SurpyvalProofs.OffsetRowBounds

/-!
# The likelihood where the offset passes an age

**Theorems 9 and 9a** of `docs/proofs/offsets_mixtures.rst`, for a Weibull with an offset, in both charts (`farLogLik`, `nearLogLik` of `OffsetCharts.lean`). `x1` is the first
age at which a unit is known to have failed. An age `p < x1` at which a unit was last seen running, at which one entered late, or at which an interval starts, can be passed by
the offset. There the likelihood has no derivatives to speak of: `y`, the coordinate of the age, runs off to minus infinity. But the hazard up to the age, `u = e^(a + b y)`, goes
to 0, and it does so fast enough.

**What is worked out for a cell** from `s0` to `s1` is: `W`, the most that the time from the offset to the age is, in units of which it is at most 1; the most `A` that `a` is,
and the range from `b0` to `b1` of `b`; and from these `H = e^(A + k log W)` (`passTop`), `k` the least that the shape is, and `Y` (`passAge`).

**What follows**, at every offset of the cell, also where the age is passed:

* *a unit still running* (Theorem 9: `far_running_passes`, `near_running_passes`): what it adds, `-u`, has a size of `H` at most; its slopes in `a` and `b` are at most `H` and `H
  Y`; and as the offset comes in it only rises, for shapes of 1 or more at a pace that is at most `H b1 |w'| / W`. It is 0 once the age is passed, and it is continuous there
  (`far_running_rises`, `near_running_rises`);
* *an entry* (Theorem 9a: `far_entry_passes`, `near_entry_passes`): the same with the other sign (`entry_adds`);
* *an interval whose start is passed* (Theorem 9a: `far_interval_passes`, `near_interval_passes`): it adds what a unit found failed by its later age adds, and `E`
  (`interval_adds`, `pairPart`). The slopes of `E` in the log hazards at the two ages are `-k_D u` and from 0 to `k_D u` (`interval_slopes`); it has bounds as those above, times
  `1 / (1 - e^(-(v - H)))`, where `v` is the least that the hazard up to the later age is; and it goes to 0 at the passing (`far_interval_ends`, `near_interval_ends`).

**All rows of a cell together** (`far_left_changes`, `near_left_changes`): the sums over the rows of those bounds are what the theorem on a cell (`passing_best`, `passing_rises`,
`passing_falls` of `OffsetCellBound.lean`) asks of the part of the likelihood that has the ages which are passed on the cell, or come near (`OffsetRow.leftOut` of
`OffsetRowBounds.lean`). For rows of all four kinds, with late entry or without.

That given data have cells with such numbers is a computation, and not shown here; nor is anything of the rounding in it.
-/

open Real Set Filter Topology

namespace Surpyval.Passing

/-! ## A power against a log -/

lemma power_log {k t : ℝ} (hk : 0 < k) : t * exp (-(k * t)) ≤ 1 / (exp 1 * k) := by
  have h := add_one_le_exp (k * t - 1)
  have e : exp (k * t - 1) = exp (k * t) / exp 1 := exp_sub _ _
  rw [e, sub_add_cancel] at h
  have h1 := exp_pos 1
  have h2 := exp_pos (k * t)
  rw [exp_neg, le_div_iff₀ (by positivity)]
  rw [le_div_iff₀ h1] at h
  have : t * (exp (k * t))⁻¹ * (exp 1 * k) = (k * t * exp 1) / exp (k * t) := by field_simp
  rw [this, div_le_one h2]; exact h

/-- With `w` the time to an age, at most `W ≤ 1`, the hazard up to it is at most that at `W`, and so it is times `|log w|` but for `1 / (e k)`: the first bound of Theorem 9. -/
lemma passing_size {w W a A g k p q : ℝ} (hw : 0 < w) (hW : w ≤ W) (hW1 : W ≤ 1) (ha : a ≤ A) (hk : 0 < k) (hg : k ≤ g) (hp : 0 ≤ p) (hq : 0 ≤ q) :
    exp (a + g * log w) * (p + q * |log w|) ≤ exp (A + k * log W) * (p + q * (|log W| + 1 / (exp 1 * k))) := by
  have hW0 : 0 < W := hw.trans_le hW
  have l1 : log w ≤ log W := log_le_log hw hW
  have l2 : log W ≤ 0 := log_nonpos hW0.le hW1
  set t := log W - log w with ht
  have ht0 : 0 ≤ t := by linarith
  have e1 : exp (a + g * log w) ≤ exp (A + k * log W) * exp (-(k * t)) := by
    rw [← exp_add]; apply exp_le_exp.mpr
    have := mul_le_mul_of_nonpos_right hg (l1.trans l2)
    rw [ht]; linarith
  have e2 : |log w| = |log W| + t := by rw [abs_of_nonpos l2, abs_of_nonpos (l1.trans l2), ht]; ring
  have e3 : exp (-(k * t)) ≤ 1 := exp_le_one_iff.mpr (by have := mul_nonneg hk.le ht0; linarith)
  have e4 := power_log (t := t) hk
  have hE := exp_pos (A + k * log W)
  have p1 := abs_nonneg (log W)
  calc exp (a + g * log w) * (p + q * |log w|) ≤ exp (A + k * log W) * exp (-(k * t)) * (p + q * |log w|) :=
        mul_le_mul_of_nonneg_right e1 (by positivity)
    _ = exp (A + k * log W) * ((p + q * |log W|) * exp (-(k * t)) + q * (t * exp (-(k * t)))) := by rw [e2]; ring
    _ ≤ exp (A + k * log W) * ((p + q * |log W|) * 1 + q * (1 / (exp 1 * k))) := by gcongr
    _ = _ := by ring

/-- The second bound of Theorem 9: over the time itself, for a power of 1 or more. -/
lemma passing_over {w W a A g k : ℝ} (hw : 0 < w) (hW : w ≤ W) (hW1 : W ≤ 1) (ha : a ≤ A) (hk : 1 ≤ k) (hg : k ≤ g) :
    exp (a + g * log w) / w ≤ exp (A + k * log W) / W := by
  have hW0 : 0 < W := hw.trans_le hW
  have l1 : log w ≤ log W := log_le_log hw hW
  have l2 : log W ≤ 0 := log_nonpos hW0.le hW1
  have e : ∀ {x y : ℝ}, 0 < y → exp x / y = exp (x - log y) := fun {x y} hy => by rw [exp_sub, exp_log hy]
  rw [e hw, e hW0]
  apply exp_le_exp.mpr
  have h1 := mul_le_mul_of_nonpos_right hg (l1.trans l2)
  have h2 := mul_le_mul_of_nonneg_left l1 (sub_nonneg.mpr hk)
  linarith

/-! ## The two ages of an interval

`u` is the hazard summed up to the earlier age, `V` that to the later one, and `V - u` that between them. -/

/-- `1 / (e^D - 1)` -/
noncomputable def gapRate (D : ℝ) : ℝ := 1 / (exp D - 1)

/-- What an interval's term is more than that of a unit found failed by its later age. -/
noncomputable def pairPart (u V : ℝ) : ℝ := log (exp (-u) - exp (-V)) - log (1 - exp (-V))

lemma gap_pos {D : ℝ} (h : 0 < D) : 0 < exp D - 1 := by have := add_one_lt_exp h.ne'; linarith

lemma gapRate_pos {D : ℝ} (h : 0 < D) : 0 < gapRate D := one_div_pos.mpr (gap_pos h)

lemma gapRate_anti {D E : ℝ} (h : 0 < D) (hE : D ≤ E) : gapRate E ≤ gapRate D :=
  one_div_le_one_div_of_le (gap_pos h) (by have := exp_le_exp.mpr hE; linarith)

/-- `1 + 1 / (e^D - 1)` is `1 / (1 - e^(-D))`, the page's `k_D`. -/
lemma gapRate_succ {D : ℝ} (h : 0 < D) : 1 + gapRate D = 1 / (1 - exp (-D)) := by
  have h1 := gap_pos h
  have h2 := exp_pos D
  have h3 : 1 - exp (-D) = (exp D - 1) / exp D := by rw [exp_neg]; field_simp
  unfold gapRate
  rw [h3]; field_simp; ring

lemma gapRate_deriv {D : ℝ} (h : 0 < D) : HasDerivAt gapRate (-(gapRate D * (1 + gapRate D))) D := by
  have h1 := gap_pos h
  have := ((hasDerivAt_exp D).sub_const 1).inv h1.ne'
  have e : gapRate = (fun y => exp y - 1)⁻¹ := by funext y; simp [gapRate]
  rw [e]
  refine this.congr_deriv ?_
  simp only [Pi.inv_apply]; field_simp; ring

/-- `D e^D / (e^D - 1)` does not fall. -/
lemma gapRate_grow {D V : ℝ} (h : 0 < D) (hV : D ≤ V) : D * gapRate D + D ≤ V * gapRate V + V := by
  have h1 := gap_pos h
  have h2 := gap_pos (h.trans_le hV)
  have e : ∀ {x : ℝ}, 0 < exp x - 1 → x * gapRate x + x = x * exp x / (exp x - 1) := fun {x} hx => by unfold gapRate; field_simp; ring
  rw [e h1, e h2, div_le_div_iff₀ h1 h2]
  have k2 : exp V = exp D * exp (V - D) := by rw [← exp_add]; ring_nf
  rw [k2]
  set P := exp (V - D)
  have p0 := exp_pos D
  have p1 : 0 ≤ V - D := by linarith
  -- D e^D (e^D P - 1) ≤ V e^D P (e^D - 1)
  have : D * (exp D * P - 1) ≤ V * P * (exp D - 1) := by
    have q1 : D * (P - 1) ≤ (V - D) * P * (exp D - 1) := by
      have q2 : P - 1 ≤ (V - D) * P := by
        have := one_sub_inv_le_log_of_pos (exp_pos (V - D))
        rw [log_exp] at this
        have := mul_le_mul_of_nonneg_right this (exp_pos (V - D)).le
        rwa [sub_mul, inv_mul_cancel₀ (exp_ne_zero _), one_mul] at this
      have q3 : D ≤ exp D - 1 := by have := add_one_le_exp D; linarith
      have q4 : 0 ≤ (V - D) * P := mul_nonneg p1 (exp_pos _).le
      calc D * (P - 1) ≤ D * ((V - D) * P) := mul_le_mul_of_nonneg_left q2 h.le
        _ ≤ (exp D - 1) * ((V - D) * P) := mul_le_mul_of_nonneg_right q3 q4
        _ = _ := by ring
    linarith
  calc D * exp D * (exp D * P - 1) = exp D * (D * (exp D * P - 1)) := by ring
    _ ≤ exp D * (V * P * (exp D - 1)) := mul_le_mul_of_nonneg_left this p0.le
    _ = _ := by ring

end Surpyval.Passing

namespace Surpyval.Passing

/-- The slope of `pairPart` in the log hazard at the later age. -/
noncomputable def laterSlope (u V : ℝ) : ℝ := V * gapRate (V - u) - V * gapRate V

/-- It is between 0 and `k_D u`. -/
lemma laterSlope_range {u V : ℝ} (hu : 0 < u) (hV : u < V) : 0 ≤ laterSlope u V ∧ laterSlope u V ≤ (1 + gapRate (V - u)) * u := by
  have hD : 0 < V - u := by linarith
  have h1 := gapRate_grow hD (by linarith : V - u ≤ V)
  have h2 := gapRate_anti hD (by linarith : V - u ≤ V)
  unfold laterSlope
  constructor
  · have := mul_le_mul_of_nonneg_left h2 (hu.trans hV).le; linarith
  · linarith

/-- The second derivatives of `pairPart` in the two log hazards. -/
noncomputable def bendXX (u V : ℝ) : ℝ := -((1 + gapRate (V - u)) * u * (1 + gapRate (V - u) * u))
noncomputable def bendXZ (u V : ℝ) : ℝ := (1 + gapRate (V - u)) * u * (gapRate (V - u) * V)
noncomputable def bendZZ (u V : ℝ) : ℝ :=
  V * gapRate (V - u) - V ^ 2 * (gapRate (V - u) * (1 + gapRate (V - u))) - (V * gapRate V - V ^ 2 * (gapRate V * (1 + gapRate V)))

/-- The third bound for an interval: `|E_zz| ≤ u j (1 + j) V (1 + V (1 + 2 j))`. -/
lemma bendZZ_size {u V : ℝ} (hu : 0 < u) (hV : u < V) :
    |bendZZ u V| ≤ u * (gapRate (V - u) * (1 + gapRate (V - u)) * V * (1 + V * (1 + 2 * gapRate (V - u)))) := by
  have hD : 0 < V - u := by linarith
  have hV0 : 0 < V := hu.trans hV
  set f : ℝ → ℝ := fun x => V * gapRate x - V ^ 2 * (gapRate x * (1 + gapRate x)) with hf
  set f' : ℝ → ℝ := fun x => V * (-(gapRate x * (1 + gapRate x))) -
    V ^ 2 * (-(gapRate x * (1 + gapRate x)) * (1 + gapRate x) + gapRate x * (-(gapRate x * (1 + gapRate x)))) with hf'
  have d : ∀ x ∈ Icc (V - u) V, HasDerivWithinAt f (f' x) (Icc (V - u) V) x := fun x hx => by
    have hx0 : 0 < x := hD.trans_le hx.1
    have g := gapRate_deriv hx0
    exact ((g.const_mul V).sub ((g.mul (g.const_add 1)).const_mul (V ^ 2))).hasDerivWithinAt
  have b : ∀ x ∈ Icc (V - u) V, ‖f' x‖ ≤ gapRate (V - u) * (1 + gapRate (V - u)) * V * (1 + V * (1 + 2 * gapRate (V - u))) := fun x hx => by
    have hx0 : 0 < x := hD.trans_le hx.1
    have g0 := gapRate_pos hx0
    have g1 := gapRate_anti hD hx.1
    have e : f' x = gapRate x * (1 + gapRate x) * V * (-1 + V * (1 + 2 * gapRate x)) := by simp only [hf']; ring
    have g2 : |(-1 : ℝ) + V * (1 + 2 * gapRate x)| ≤ 1 + V * (1 + 2 * gapRate x) := by
      have : 0 ≤ V * (1 + 2 * gapRate x) := by positivity
      rw [abs_le]; constructor <;> linarith
    rw [e, norm_eq_abs, abs_mul, abs_of_nonneg (by positivity : 0 ≤ gapRate x * (1 + gapRate x) * V)]
    calc _ ≤ gapRate x * (1 + gapRate x) * V * (1 + V * (1 + 2 * gapRate x)) := by gcongr
      _ ≤ _ := by have := g0.trans_le g1; gcongr
  have := (convex_Icc (V - u) V).norm_image_sub_le_of_norm_hasDerivWithin_le d b (left_mem_Icc.mpr (by linarith)) (right_mem_Icc.mpr (by linarith))
  rw [norm_sub_rev, norm_eq_abs, norm_eq_abs, show V - (V - u) = u by ring, abs_of_pos hu, mul_comm] at this
  exact this

lemma gap_twice {x : ℝ} (h : 0 < x) : 2 ≤ x * (1 + 2 * gapRate x) := by
  have h1 := gap_pos h
  have e : x * (1 + 2 * gapRate x) = x * (exp x + 1) / (exp x - 1) := by unfold gapRate; field_simp; ring
  rw [e, le_div_iff₀ h1]
  -- `x (e^x + 1) - 2 (e^x - 1)` is 0 at 0 and rises
  have d1 : ∀ y : ℝ, HasDerivAt (fun y => y * (exp y + 1) - 2 * (exp y - 1)) (1 * (exp y + 1) + y * exp y - 2 * exp y) y := fun y =>
    ((hasDerivAt_id y).mul ((hasDerivAt_exp y).add_const 1)).sub (((hasDerivAt_exp y).sub_const 1).const_mul 2)
  have m : MonotoneOn (fun y => y * (exp y + 1) - 2 * (exp y - 1)) (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun y _ => (d1 y).continuousAt.continuousWithinAt)
        (fun y _ => (d1 y).differentiableAt.differentiableWithinAt) fun y hy => ?_
    rw [(d1 y).deriv]
    have k := one_sub_inv_le_log_of_pos (exp_pos (-y))
    have k1 := add_one_le_exp (-y)
    have k2 := mul_le_mul_of_nonneg_right k1 (exp_pos y).le
    rw [← exp_add, neg_add_cancel, exp_zero] at k2
    linarith
  have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr h.le) h.le
  simp only [exp_zero] at this
  linarith

/-- `(D / 2)^2 / sinh^2 (D / 2)` does not rise. -/
lemma gap_square {D V : ℝ} (h : 0 < D) (hV : D ≤ V) : V ^ 2 * (gapRate V * (1 + gapRate V)) ≤ D ^ 2 * (gapRate D * (1 + gapRate D)) := by
  have d : ∀ x ∈ Icc D V, HasDerivAt (fun x => x ^ 2 * (gapRate x * (1 + gapRate x)))
      (2 * x * (gapRate x * (1 + gapRate x)) + x ^ 2 * (-(gapRate x * (1 + gapRate x)) * (1 + gapRate x) + gapRate x * (-(gapRate x * (1 + gapRate x))))) x := fun x hx => by
    have g := gapRate_deriv (h.trans_le hx.1)
    have := (hasDerivAt_pow 2 x).mul (g.mul (g.const_add 1))
    refine this.congr_deriv ?_; norm_num
  have m : AntitoneOn (fun x => x ^ 2 * (gapRate x * (1 + gapRate x))) (Icc D V) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc D V) (fun x hx => (d x hx).continuousAt.continuousWithinAt)
      (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    have hx := interior_subset hx
    have hx0 := h.trans_le hx.1
    rw [(d x hx).deriv]
    have g0 := gapRate_pos hx0
    have k := gap_twice hx0
    have e : 2 * x * (gapRate x * (1 + gapRate x)) + x ^ 2 * (-(gapRate x * (1 + gapRate x)) * (1 + gapRate x) + gapRate x * (-(gapRate x * (1 + gapRate x)))) =
      -(x * (gapRate x * (1 + gapRate x)) * (x * (1 + 2 * gapRate x) - 2)) := by ring
    rw [e, neg_nonpos]
    have : 0 ≤ x * (1 + 2 * gapRate x) - 2 := by linarith
    positivity
  exact m (left_mem_Icc.mpr hV) (right_mem_Icc.mpr hV) hV

/-- What `pairPart` takes from the curvature in `(a, b)`: at most `k_D u dz^2`. -/
lemma pair_level {u V X Z : ℝ} (hu : 0 < u) (hV : u < V) :
    bendXX u V * X ^ 2 + 2 * bendXZ u V * X * Z + bendZZ u V * Z ^ 2 ≤ (1 + gapRate (V - u)) * u * Z ^ 2 := by
  have hD : 0 < V - u := by linarith
  have hV0 : 0 < V := hu.trans hV
  have j0 := gapRate_pos hD
  have h1 := gapRate_grow hD (by linarith : V - u ≤ V)
  have h2 := gap_square hD (by linarith : V - u ≤ V)
  have h3 : (V - u) * gapRate (V - u) ≤ 1 := by
    have := add_one_le_exp (V - u)
    unfold gapRate; rw [mul_one_div, div_le_one (gap_pos hD)]; linarith
  set j := gapRate (V - u) with hj
  set i := gapRate V with hi
  set D := V - u with hDd
  have eV : V = D + u := by rw [hDd]; ring
  have q : 0 < 1 + j * u := by positivity
  -- the square in `X`
  have s : bendXX u V * X ^ 2 + 2 * bendXZ u V * X * Z ≤ (1 + j) * u * (j * V) ^ 2 / (1 + j * u) * Z ^ 2 := by
    unfold bendXX bendXZ
    rw [← hDd, ← hj, div_mul_eq_mul_div, le_div_iff₀ q]
    have : (1 + j) * u * (j * V) ^ 2 * Z ^ 2 - (-((1 + j) * u * (1 + j * u)) * X ^ 2 + 2 * ((1 + j) * u * (j * V)) * X * Z) * (1 + j * u) =
      (1 + j) * u * ((1 + j * u) * X - j * V * Z) ^ 2 := by ring
    have p : 0 ≤ (1 + j) * u * ((1 + j * u) * X - j * V * Z) ^ 2 := by positivity
    linarith
  have t : (1 + j) * u * (j * V) ^ 2 / (1 + j * u) + bendZZ u V ≤ (1 + j) * u := by
    unfold bendZZ
    rw [← hDd, ← hj, ← hi]
    have e : (1 + j) * u * (j * V) ^ 2 / (1 + j * u) - V ^ 2 * (j * (1 + j)) = -(j * (1 + j) * (V ^ 2 / (1 + j * u))) := by field_simp; ring
    have k : D ^ 2 ≤ V ^ 2 / (1 + j * u) := by
      rw [le_div_iff₀ q, eV]
      have : D * (D * j) ≤ D * 1 := mul_le_mul_of_nonneg_left h3 hD.le
      nlinarith [mul_pos hu hD, mul_pos hu hu, mul_le_mul_of_nonneg_right this hu.le]
    have k2 : j * (1 + j) * D ^ 2 ≤ j * (1 + j) * (V ^ 2 / (1 + j * u)) := mul_le_mul_of_nonneg_left k (by positivity)
    have k3 : V * j - V * i ≤ u + j * u := by rw [eV] at h1 ⊢; linarith
    linarith
  have := mul_le_mul_of_nonneg_right t (sq_nonneg Z)
  linarith

lemma pairPart_zero {V : ℝ} : pairPart 0 V = 0 := by simp [pairPart]

/-- It is below `-u`. -/
lemma pairPart_le {u V : ℝ} (hu : 0 ≤ u) (hV : u < V) : pairPart u V ≤ -u := by
  have h1 : 0 < exp (-u) - exp (-V) := by have := exp_lt_exp.mpr (neg_lt_neg hV); linarith
  have h2 : 0 < 1 - exp (-V) := by have : exp (-V) < 1 := exp_lt_one_iff.mpr (by linarith); linarith
  unfold pairPart
  rw [sub_le_iff_le_add, ← log_exp (-u), ← log_mul (exp_ne_zero _) h2.ne', log_exp]
  refine log_le_log h1 ?_
  have : exp (-u) * exp (-V) ≤ 1 * exp (-V) := mul_le_mul_of_nonneg_right (exp_le_one_iff.mpr (by linarith)) (exp_pos _).le
  linarith

/-- The page's `E`. -/
lemma pairPart_page {u V : ℝ} (hu : 0 ≤ u) (hV : u < V) : pairPart u V = log (1 - (1 - exp (-u)) / (1 - exp (-V))) := by
  have h1 : 0 < exp (-u) - exp (-V) := by have := exp_lt_exp.mpr (neg_lt_neg hV); linarith
  have h2 : 0 < 1 - exp (-V) := by have : exp (-V) < 1 := exp_lt_one_iff.mpr (by linarith); linarith
  unfold pairPart
  rw [← log_div h1.ne' h2.ne']; congr 1; field_simp; ring

/-! ## Two derivatives -/

/-- `f` has the slope `f1` close to `x`, and that has the slope `c` at `x`. -/
def Twice (f f1 : ℝ → ℝ) (c x : ℝ) : Prop := (∀ᶠ y in 𝓝 x, HasDerivAt f (f1 y) y) ∧ HasDerivAt f1 c x

namespace Twice

variable {f f1 g g1 : ℝ → ℝ} {c d x : ℝ}

lemma at_ (h : Twice f f1 c x) : HasDerivAt f (f1 x) x := h.1.self_of_nhds

lemma congr (h : Twice f f1 c x) (e : g =ᶠ[𝓝 x] f) : Twice g f1 c x :=
  ⟨by filter_upwards [h.1, e.eventually_nhds] with y h1 h2 using h1.congr_of_eventuallyEq h2, h.2⟩

lemma congr' (h : Twice f f1 c x) (e : c = d) : Twice f f1 d x := e ▸ h

lemma add (h : Twice f f1 c x) (k : Twice g g1 d x) : Twice (fun y => f y + g y) (fun y => f1 y + g1 y) (c + d) x :=
  ⟨by filter_upwards [h.1, k.1] with y h1 h2 using h1.add h2, h.2.add k.2⟩

lemma const_mul (h : Twice f f1 c x) (n : ℝ) : Twice (fun y => n * f y) (fun y => n * f1 y) (n * c) x :=
  ⟨by filter_upwards [h.1] with y h1 using h1.const_mul n, h.2.const_mul n⟩

lemma const (n : ℝ) : Twice (fun _ => n) (fun _ => 0) 0 x := ⟨Eventually.of_forall fun _ => hasDerivAt_const _ _, hasDerivAt_const _ _⟩

lemma second (h : Twice f f1 c x) : deriv (deriv f) x = c := by
  have e : deriv f =ᶠ[𝓝 x] f1 := by filter_upwards [h.1] with y h1 using h1.deriv
  exact (h.2.congr_of_eventuallyEq e).deriv

lemma of_smooth (h : ContDiffAt ℝ 2 f x) : Twice f (deriv f) (deriv (deriv f) x) x := by
  constructor
  · filter_upwards [h.eventually (by simp)] with y hy using (hy.differentiableAt (by norm_num)).hasDerivAt
  · have : ContDiffAt ℝ 1 (deriv f) x := by
      simpa using ((h.fderiv_right (m := 1) (by norm_num)).clm_apply contDiffAt_const : ContDiffAt ℝ 1 (fun y => fderiv ℝ f y 1) x)
    exact (this.differentiableAt (by norm_num)).hasDerivAt

end Twice

end Surpyval.Passing

namespace Surpyval.Passing

/-- A running unit's part along a path of its log hazard. -/
lemma Twice.run {x x1 : ℝ → ℝ} {x2 t : ℝ} (h : Twice x x1 x2 t) :
    Twice (fun r => -exp (x r)) (fun r => -(exp (x r) * x1 r)) (-(exp (x t) * (x1 t ^ 2 + x2))) t := by
  constructor
  · filter_upwards [h.1] with r hr using hr.exp.neg
  · refine (h.at_.exp.mul h.2).neg.congr_deriv ?_; ring

/-- The slope of an interval's part along a path of its two log hazards. -/
lemma pair_slope {x z : ℝ → ℝ} {x' z' r : ℝ} (hx : HasDerivAt x x' r) (hz : HasDerivAt z z' r) (h : x r < z r) :
    HasDerivAt (fun r => pairPart (exp (x r)) (exp (z r)))
      (-((1 + gapRate (exp (z r) - exp (x r))) * exp (x r)) * x' + laterSlope (exp (x r)) (exp (z r)) * z') r := by
  have hu := exp_pos (x r)
  have hV : exp (x r) < exp (z r) := exp_lt_exp.mpr h
  have h1 : 0 < exp (-exp (x r)) - exp (-exp (z r)) := by have := exp_lt_exp.mpr (neg_lt_neg hV); linarith
  have h2 : 0 < 1 - exp (-exp (z r)) := by have : exp (-exp (z r)) < 1 := exp_lt_one_iff.mpr (by linarith [exp_pos (z r)]); linarith
  have d := ((hx.exp.neg.exp.sub hz.exp.neg.exp).log h1.ne').sub ((hz.exp.neg.exp.const_sub 1).log h2.ne')
  refine d.congr_deriv ?_
  simp only [Pi.sub_apply, Pi.neg_apply]
  set u := exp (x r)
  set V := exp (z r)
  have g1 := gap_pos (show 0 < V - u by linarith)
  have g2 := gap_pos (hu.trans hV)
  have e1 : exp (-u) - exp (-V) = exp (-V) * (exp (V - u) - 1) := by rw [mul_sub, ← exp_add]; ring_nf
  have e2 : 1 - exp (-V) = exp (-V) * (exp V - 1) := by rw [mul_sub, ← exp_add, neg_add_cancel, exp_zero, mul_one]
  have e3 : exp (-u) = exp (-V) * exp (V - u) := by rw [← exp_add]; ring_nf
  have e0 := exp_pos (-V)
  unfold laterSlope gapRate
  rw [e1, e2, e3]
  field_simp
  ring

/-- An interval's part along a path of its two log hazards. -/
lemma Twice.pair {x x1 z z1 : ℝ → ℝ} {x2 z2 t : ℝ} (h : Twice x x1 x2 t) (k : Twice z z1 z2 t) (hxz : x t < z t) :
    Twice (fun r => pairPart (exp (x r)) (exp (z r)))
      (fun r => -((1 + gapRate (exp (z r) - exp (x r))) * exp (x r)) * x1 r + laterSlope (exp (x r)) (exp (z r)) * z1 r)
      (bendXX (exp (x t)) (exp (z t)) * x1 t ^ 2 + 2 * bendXZ (exp (x t)) (exp (z t)) * x1 t * z1 t + bendZZ (exp (x t)) (exp (z t)) * z1 t ^ 2 -
        (1 + gapRate (exp (z t) - exp (x t))) * exp (x t) * x2 + laterSlope (exp (x t)) (exp (z t)) * z2) t := by
  have near : ∀ᶠ r in 𝓝 t, x r < z r := h.at_.continuousAt.eventually_lt k.at_.continuousAt hxz
  constructor
  · filter_upwards [h.1, k.1, near] with r h1 h2 h3 using pair_slope h1 h2 h3
  · have hu := exp_pos (x t)
    have hV : exp (x t) < exp (z t) := exp_lt_exp.mpr hxz
    have dx := h.at_.exp
    have dz := k.at_.exp
    have j1 := (gapRate_deriv (show 0 < exp (z t) - exp (x t) by linarith)).comp t (dz.sub dx)
    have j2 := (gapRate_deriv (exp_pos (z t))).comp t dz
    have l := (dz.mul j1).sub (dz.mul j2)
    have := (((j1.const_add 1).mul dx).neg.mul h.2).add (l.mul k.2)
    refine this.congr_deriv ?_
    unfold bendXX bendXZ bendZZ laterSlope
    simp only [Function.comp_apply, Pi.sub_apply, Pi.mul_apply, Pi.neg_apply]
    ring

/-- The log hazard `a + b y` at an age along a straight line in the offset's coordinate and `(a, b)`. -/
lemma line_path {y y1 : ℝ → ℝ} {y2 s : ℝ} (h : Twice y y1 y2 s) (a b δ da db : ℝ) :
    Twice (fun r => a + r * da + (b + r * db) * y (s + r * δ)) (fun r => da + db * y (s + r * δ) + (b + r * db) * (y1 (s + r * δ) * δ))
      (2 * db * y1 s * δ + b * (y2 * δ ^ 2)) 0 := by
  have m : ∀ r, HasDerivAt (fun r : ℝ => s + r * δ) δ r := fun r => by simpa using ((hasDerivAt_id r).mul_const δ).const_add s
  have l : ∀ (c d r : ℝ), HasDerivAt (fun r : ℝ => c + r * d) d r := fun c d r => by simpa using ((hasDerivAt_id r).mul_const d).const_add c
  have e0 : s + 0 * δ = s := by ring
  have cm : ∀ {f : ℝ → ℝ} {f' r : ℝ}, HasDerivAt f f' (s + r * δ) → HasDerivAt (fun r => f (s + r * δ)) (f' * δ) r := fun {f f' r} hf =>
    HasDerivAt.comp r hf (m r)
  constructor
  · have c0 : Tendsto (fun r : ℝ => s + r * δ) (𝓝 0) (𝓝 s) := by have := (m 0).continuousAt.tendsto; rwa [e0] at this
    filter_upwards [c0.eventually h.1] with r hr
    refine ((l a da r).add ((l b db r).mul (cm hr))).congr_deriv ?_
    ring
  · have k1 : HasDerivAt (fun r => y (s + r * δ)) (y1 s * δ) 0 := cm (by rw [e0]; exact h.at_)
    have k2 : HasDerivAt (fun r => y1 (s + r * δ)) (y2 * δ) 0 := cm (by rw [e0]; exact h.2)
    refine (((k1.const_mul db).const_add da).add ((l b db 0).mul (k2.mul_const δ))).congr_deriv ?_
    simp only [zero_mul, add_zero]; ring

/-! ## The coordinate of an age that the offset comes to -/

/-- The first two derivatives of `y` of the far chart, for `s > 0`. -/
noncomputable def farY1 (d s : ℝ) : ℝ := d / (s * (1 + s * d)) - log (1 + s * d) / s ^ 2
noncomputable def farY2 (d s : ℝ) : ℝ := -(d ^ 2 / (s * (1 + s * d) ^ 2)) - 2 * d / (s ^ 2 * (1 + s * d)) + 2 * log (1 + s * d) / s ^ 3

lemma far_twice {d s : ℝ} (hs : 0 < s) (hw : 0 < 1 + s * d) : Twice (fun s => farAge s d) (farY1 d) (farY2 d s) s := by
  have m : ∀ r, HasDerivAt (fun r : ℝ => 1 + r * d) d r := fun r => by simpa using ((hasDerivAt_id r).mul_const d).const_add 1
  have near : ∀ᶠ r in 𝓝 s, 0 < r ∧ 0 < 1 + r * d := (lt_mem_nhds hs).and ((m s).continuousAt.eventually (lt_mem_nhds hw))
  constructor
  · filter_upwards [near.eventually_nhds] with r hr
    obtain ⟨h1, h2⟩ := hr.self_of_nhds
    have e : (fun s => farAge s d) =ᶠ[𝓝 r] fun s => log (1 + s * d) / s := by
      filter_upwards [hr] with q hq; unfold farAge; rw [ite_eq_right hq.1.ne']
    refine ((((m r).log h2.ne').div (hasDerivAt_id r) h1.ne').congr_of_eventuallyEq e).congr_deriv ?_
    unfold farY1; simp only [id]; field_simp
  · have d1 := (hasDerivAt_const s d).div ((hasDerivAt_id s).mul (m s)) (mul_pos hs hw).ne'
    have d2 := ((m s).log hw.ne').div (hasDerivAt_pow 2 s) (pow_pos hs 2).ne'
    refine (d1.sub d2).congr_deriv ?_
    unfold farY2; simp only [id, Pi.mul_apply]; push_cast; field_simp; ring

/-- The same of the near chart. -/
noncomputable def nearY1 (d q : ℝ) : ℝ := -(exp (-q) / (d + exp (-q)))
noncomputable def nearY2 (d q : ℝ) : ℝ := exp (-q) / (d + exp (-q)) - (exp (-q) / (d + exp (-q))) ^ 2

lemma near_twice {d q : ℝ} (hw : 0 < d + exp (-q)) : Twice (fun q => nearAge q d) (nearY1 d) (nearY2 d q) q := by
  have m0 : ∀ r, HasDerivAt (fun r : ℝ => exp (-r)) (-exp (-r)) r := fun r => by simpa using (hasDerivAt_neg r).exp
  have m : ∀ r, HasDerivAt (fun r : ℝ => d + exp (-r)) (-exp (-r)) r := fun r => (m0 r).const_add d
  constructor
  · filter_upwards [(m q).continuousAt.eventually (lt_mem_nhds hw)] with r hr
    refine ((m r).log hr.ne').congr_deriv ?_
    unfold nearY1; ring
  · refine ((m0 q).div (m q) hw.ne').neg.congr_deriv ?_
    unfold nearY2; field_simp; ring

end Surpyval.Passing

namespace Surpyval

/-- What the two charts have in common: at the coordinate `s` an age `t` has the time `w s t` left, in some unit, and the coordinate `y s t = c s log (w s t)`. The offset has
passed it where that time is `0` or below. -/
structure PassChart (x1 : ℝ) where
  /-- the coordinates `s` of the chart that are looked at -/
  dom : Set ℝ
  dom_open : IsOpen dom
  w : ℝ → ℝ → ℝ
  y : ℝ → ℝ → ℝ
  /-- what a failure adds beside its `a + log b + b y`, with a minus -/
  own : ℝ → ℝ → ℝ
  c : ℝ → ℝ
  c_pos : ∀ s ∈ dom, 0 < c s
  c_smooth : ∀ s ∈ dom, ContDiffAt ℝ 2 c s
  w_smooth : ∀ t, ∀ s ∈ dom, ContDiffAt ℝ 2 (fun s => w s t) s
  own_smooth : ∀ t, ∀ s ∈ dom, 0 < w s t → ContDiffAt ℝ 2 (fun s => own s t) s
  y_is : ∀ t, ∀ s ∈ dom, y s t = c s * log (w s t)
  w_lt : ∀ s ∈ dom, ∀ t t', t < t' → w s t < w s t'
  ahead : ∀ s ∈ dom, ∀ t, x1 ≤ t → 0 < w s t
  anti : ∀ t < x1, StrictAntiOn (fun s => w s t) dom

namespace PassChart

variable {x1 : ℝ} (C : PassChart x1)

/-- The hazard summed up to the age `t`. -/
noncomputable def cum (s a b t : ℝ) : ℝ := if 0 < C.w s t then exp (a + b * C.y s t) else 0

/-- The log hazard at the age `t`. -/
noncomputable def haz (s a b t : ℝ) : ℝ := a + log b + b * C.y s t - C.own s t

/-- The log-likelihood in the chart. -/
noncomputable def logLik (rows : List OffsetRow) (s a b : ℝ) : ℝ := (rows.map fun row => row.value (C.haz s a b) (since (C.cum s a b) row.l)).sum

end PassChart

/-- The far chart, for `s > 0`. -/
noncomputable def farPass (x1 : ℝ) : PassChart x1 where
  dom := Ioi 0
  dom_open := isOpen_Ioi
  w s t := 1 + s * (t - x1)
  y s t := farAge s (t - x1)
  own s t := log (1 + s * (t - x1))
  c s := 1 / s
  c_pos s hs := one_div_pos.mpr hs
  c_smooth s hs := contDiffAt_const.div contDiffAt_id (ne_of_gt hs)
  w_smooth t s _ := by fun_prop
  own_smooth t s _ hw := ContDiffAt.log (by fun_prop) hw.ne'
  y_is t s hs := by unfold farAge; rw [ite_eq_right (ne_of_gt hs)]; ring
  w_lt s hs t t' h := by have := mul_lt_mul_of_pos_left h (show 0 < s from hs); linarith
  ahead s hs t ht := by have := mul_nonneg (le_of_lt (show 0 < s from hs)) (sub_nonneg.mpr ht); linarith
  anti t ht s _ r _ h := by have := mul_lt_mul_of_neg_right h (sub_neg.mpr ht); show 1 + r * (t - x1) < 1 + s * (t - x1); linarith

/-- The near chart. -/
noncomputable def nearPass (x1 : ℝ) : PassChart x1 where
  dom := univ
  dom_open := isOpen_univ
  w q t := t - x1 + exp (-q)
  y q t := nearAge q (t - x1)
  own q t := nearAge q (t - x1)
  c _ := 1
  c_pos _ _ := one_pos
  c_smooth _ _ := contDiffAt_const
  w_smooth t s _ := contDiffAt_const.add contDiffAt_id.neg.exp
  own_smooth t s _ hw := ContDiffAt.log (contDiffAt_const.add contDiffAt_id.neg.exp) hw.ne'
  y_is t s _ := by unfold nearAge; ring
  w_lt s _ t t' h := by linarith
  ahead s _ t ht := by have := exp_pos (-s); linarith
  anti t _ s _ r _ h := by have := exp_lt_exp.mpr (neg_lt_neg h); show t - x1 + exp (-r) < t - x1 + exp (-s); linarith

lemma farPass_logLik (rows : List OffsetRow) (x1 s a b : ℝ) : (farPass x1).logLik rows s a b = farLogLik rows x1 s a b := rfl
lemma nearPass_logLik (rows : List OffsetRow) (x1 q a b : ℝ) : (nearPass x1).logLik rows q a b = nearLogLik rows x1 q a b := rfl

namespace PassChart

variable {x1 : ℝ} (C : PassChart x1)

lemma cum_ahead {s a b t : ℝ} (h : 0 < C.w s t) : C.cum s a b t = exp (a + b * C.y s t) := ite_eq_left h
lemma cum_passed {s a b t : ℝ} (h : C.w s t ≤ 0) : C.cum s a b t = 0 := ite_eq_right (not_lt.mpr h)
lemma cum_nonneg (s a b t : ℝ) : 0 ≤ C.cum s a b t := by unfold cum; split_ifs <;> positivity

lemma y_smooth {s t : ℝ} (hs : s ∈ C.dom) (hw : 0 < C.w s t) : ContDiffAt ℝ 2 (fun s => C.y s t) s := by
  refine ((C.c_smooth s hs).mul ((C.w_smooth t s hs).log hw.ne')).congr_of_eventuallyEq ?_
  filter_upwards [C.dom_open.mem_nhds hs] with r hr using C.y_is t r hr

lemma y_lt {s t t' : ℝ} (hs : s ∈ C.dom) (hw : 0 < C.w s t) (h : t < t') : C.y s t < C.y s t' := by
  rw [C.y_is t s hs, C.y_is t' s hs]
  exact mul_lt_mul_of_pos_left (log_lt_log hw (C.w_lt s hs t t' h)) (C.c_pos s hs)

lemma cum_lt {s a b t t' : ℝ} (hs : s ∈ C.dom) (hb : 0 < b) (h : t < t') (hw : 0 < C.w s t') : C.cum s a b t < C.cum s a b t' := by
  rw [C.cum_ahead hw]
  by_cases h0 : 0 < C.w s t
  · rw [C.cum_ahead h0]
    have := mul_lt_mul_of_pos_left (C.y_lt hs h0 h) hb
    exact exp_lt_exp.mpr (by linarith)
  · rw [C.cum_passed (not_lt.mp h0)]; exact exp_pos _

/-- The time to an age moves continuously. -/
lemma w_path {s t : ℝ} (hs : s ∈ C.dom) (δ : ℝ) : Tendsto (fun r : ℝ => C.w (s + r * δ) t) (𝓝 0) (𝓝 (C.w s t)) := by
  have c0 : Tendsto (fun r : ℝ => s + r * δ) (𝓝 0) (𝓝 s) := by
    have : ContinuousAt (fun r : ℝ => s + r * δ) 0 := by fun_prop
    simpa [ContinuousAt] using this
  exact (C.w_smooth t s hs).continuousAt.tendsto.comp c0

/-- The hazard summed up to an age is continuous in all three numbers, also where the offset passes the age. -/
lemma cum_continuous {s a b : ℝ} (hs : s ∈ C.dom) (hb : 0 < b) (t : ℝ) : ContinuousAt (fun q : ℝ × ℝ × ℝ => C.cum q.1 q.2.1 q.2.2 t) (s, a, b) := by
  have c1 : Tendsto (fun q : ℝ × ℝ × ℝ => q.1) (𝓝 (s, a, b)) (𝓝 s) := continuousAt_fst
  have c2 : Tendsto (fun q : ℝ × ℝ × ℝ => q.2.1) (𝓝 (s, a, b)) (𝓝 a) := (continuous_fst.comp continuous_snd).continuousAt
  have c3 : Tendsto (fun q : ℝ × ℝ × ℝ => q.2.2) (𝓝 (s, a, b)) (𝓝 b) := (continuous_snd.comp continuous_snd).continuousAt
  have cw : Tendsto (fun q : ℝ × ℝ × ℝ => C.w q.1 t) (𝓝 (s, a, b)) (𝓝 (C.w s t)) := (C.w_smooth t s hs).continuousAt.tendsto.comp c1
  have cc : Tendsto (fun q : ℝ × ℝ × ℝ => C.c q.1) (𝓝 (s, a, b)) (𝓝 (C.c s)) := (C.c_smooth s hs).continuousAt.tendsto.comp c1
  have evd : ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (s, a, b), q.1 ∈ C.dom := c1.eventually (C.dom_open.mem_nhds hs)
  have evb : ∀ᶠ q : ℝ × ℝ × ℝ in 𝓝 (s, a, b), 0 < q.2.2 := c3.eventually (lt_mem_nhds hb)
  -- `e^a w^(b c)` is the same thing at all times
  have key : ContinuousAt (fun q : ℝ × ℝ × ℝ => exp q.2.1 * (max (C.w q.1 t) 0) ^ (q.2.2 * C.c q.1)) (s, a, b) := by
    have hp : 0 < b * C.c s := mul_pos hb (C.c_pos s hs)
    exact c2.rexp.mul ((cw.max tendsto_const_nhds).rpow (c3.mul cc) (Or.inr hp))
  refine key.congr ?_
  filter_upwards [evd, evb] with q h1 h2
  have hp : 0 < q.2.2 * C.c q.1 := mul_pos h2 (C.c_pos q.1 h1)
  by_cases h : 0 < C.w q.1 t
  · rw [C.cum_ahead h, max_eq_left h.le, rpow_def_of_pos h, ← exp_add, C.y_is t q.1 h1]; ring_nf
  · rw [C.cum_passed (not_lt.mp h), max_eq_right (not_lt.mp h), zero_rpow hp.ne', mul_zero]

/-- As the offset comes in the hazard summed up to an age before `x1` only falls. -/
lemma cum_anti {t a b : ℝ} (ht : t < x1) (hb : 0 < b) (sub : ∀ s ∈ C.dom, ∀ r ∈ C.dom, s ≤ r → 0 < C.w r t → C.y r t ≤ C.y s t) :
    AntitoneOn (fun s => C.cum s a b t) C.dom := fun s hs r hr h => by
  show C.cum r a b t ≤ C.cum s a b t
  by_cases h0 : 0 < C.w r t
  · have h1 : 0 < C.w s t := h0.trans_le ((C.anti t ht).antitoneOn hs hr h)
    rw [C.cum_ahead h0, C.cum_ahead h1]
    have := mul_le_mul_of_nonneg_left (sub s hs r hr h h0) hb.le
    exact exp_le_exp.mpr (by linarith)
  · rw [C.cum_passed (not_lt.mp h0)]; exact C.cum_nonneg _ _ _ _

end PassChart

end Surpyval

namespace Surpyval

/-- `H(Z)` of Theorem 9: the most that the hazard up to the age is where `z` is at most `Z = A + k log W`. -/
noncomputable def passTop (A k W : ℝ) : ℝ := exp (A + k * log W)

/-- The most that `|y|` counts at the age, as a factor beside `passTop`: `c (|log W| + 1 / (e k))`. -/
noncomputable def passAge (c k W : ℝ) : ℝ := c * (|log W| + 1 / (exp 1 * k))

namespace PassChart

open Passing

variable {x1 : ℝ} (C : PassChart x1) {p s a b A b0 b1 c0 c1 W sp : ℝ}

/-- What is known at one point `(s, a, b)` of the age `p`, where the offset is not past it: the time to it is at most `W ≤ 1`, `c` is between `c0` and `c1`, the slope of `y` is
between `-sp / w` and 0, `a` is at most `A` and `b` between `b0` and `b1`. -/
structure Close (p s a b A b0 b1 c0 c1 W sp : ℝ) : Prop where
  dom : s ∈ C.dom
  ahead : 0 < C.w s p
  time : C.w s p ≤ W
  one : W ≤ 1
  c0_pos : 0 < c0
  c_low : c0 ≤ C.c s
  c_high : C.c s ≤ c1
  slope : deriv (fun s => C.y s p) s ≤ 0
  speed : -deriv (fun s => C.y s p) s ≤ sp / C.w s p
  a_high : a ≤ A
  b0_pos : 0 < b0
  b_low : b0 ≤ b
  b_high : b ≤ b1

variable {C}

namespace Close

variable (h : C.Close p s a b A b0 b1 c0 c1 W sp)
include h

lemma k_pos : 0 < b0 * c0 := mul_pos h.b0_pos h.c0_pos
lemma b_pos : 0 < b := h.b0_pos.trans_le h.b_low
lemma c_pos : 0 < C.c s := h.c0_pos.trans_le h.c_low
lemma k_le : b0 * c0 ≤ b * C.c s := mul_le_mul h.b_low h.c_low h.c0_pos.le h.b_pos.le
lemma W_pos : 0 < W := h.ahead.trans_le h.time
lemma sp_nonneg : 0 ≤ sp := by
  have h1 := h.slope
  have h2 := (neg_nonneg.mpr h1).trans h.speed
  rcases div_nonneg_iff.mp h2 with q | q
  · exact q.1
  · exact absurd q.2 (not_le.mpr h.ahead)

omit h in
lemma top_pos : 0 < passTop A (b0 * c0) W := exp_pos _
lemma age_nonneg : 0 ≤ passAge c1 (b0 * c0) W := by
  have := h.k_pos; have := h.c_pos.trans_le h.c_high
  unfold passAge; positivity

lemma cum_is : C.cum s a b p = exp (a + b * C.c s * log (C.w s p)) := by rw [C.cum_ahead h.ahead, C.y_is p s h.dom, mul_assoc]

/-- The first bound of Theorem 9. -/
lemma size {m n : ℝ} (hm : 0 ≤ m) (hn : 0 ≤ n) : C.cum s a b p * (m + n * |C.y s p|) ≤ passTop A (b0 * c0) W * (m + n * passAge c1 (b0 * c0) W) := by
  have hc1 := h.c_pos.trans_le h.c_high
  rw [h.cum_is, C.y_is p s h.dom, abs_mul, abs_of_pos h.c_pos]
  have k := passing_size h.ahead h.time h.one h.a_high h.k_pos h.k_le hm (mul_nonneg hn hc1.le)
  have e : n * c1 * (|log W| + 1 / (exp 1 * (b0 * c0))) = n * passAge c1 (b0 * c0) W := by unfold passAge; ring
  rw [e] at k
  refine le_trans ?_ k
  have : n * (C.c s * |log (C.w s p)|) ≤ n * c1 * |log (C.w s p)| := by
    rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h.c_high (abs_nonneg _)) hn
  have := exp_pos (a + b * C.c s * log (C.w s p))
  gcongr

lemma cum_le : C.cum s a b p ≤ passTop A (b0 * c0) W := by simpa using h.size (m := 1) (n := 0) zero_le_one le_rfl

/-- The second bound of Theorem 9. -/
lemma by_time (k1 : 1 ≤ b0 * c0) : C.cum s a b p / C.w s p ≤ passTop A (b0 * c0) W / W := by
  rw [h.cum_is]; exact passing_over h.ahead h.time h.one h.a_high k1 h.k_le

lemma y_smooth : Twice (fun s => C.y s p) (deriv fun s => C.y s p) (deriv (deriv fun s => C.y s p) s) s := Twice.of_smooth (C.y_smooth h.dom h.ahead)

lemma ahead_path (δ : ℝ) : ∀ᶠ r : ℝ in 𝓝 0, 0 < C.w (s + r * δ) p := (C.w_path h.dom δ).eventually (lt_mem_nhds h.ahead)

/-- **Theorem 9** along a straight line: `δ` for the offset's coordinate, `da` and `db` for `(a, b)`. -/
lemma running (da db δ : ℝ) : ∃ g r, HasDerivAt (fun r => -C.cum (s + r * δ) (a + r * da) (b + r * db) p) (g + δ * r) 0 ∧
    |g| ≤ passTop A (b0 * c0) W * (|da| + |db| * passAge c1 (b0 * c0) W) ∧ 0 ≤ r ∧ (1 ≤ b0 * c0 → r ≤ passTop A (b0 * c0) W * b1 * sp / W) := by
  have t := (line_path h.y_smooth a b δ da db).run
  have e : (fun r => -C.cum (s + r * δ) (a + r * da) (b + r * db) p) =ᶠ[𝓝 0] fun r => -exp (a + r * da + (b + r * db) * C.y (s + r * δ) p) := by
    filter_upwards [h.ahead_path δ] with r hr using by rw [C.cum_ahead hr]
  have d := (t.congr e).at_
  set u := C.cum s a b p with hu
  have eu : exp (a + b * C.y s p) = u := by rw [hu, C.cum_ahead h.ahead]
  have u0 : 0 < u := by rw [← eu]; exact exp_pos _
  set y1 := deriv (fun s => C.y s p) s with hy1
  refine ⟨-(u * (da + db * C.y s p)), -(u * (b * y1)), d.congr_deriv ?_, ?_, ?_, fun k1 => ?_⟩
  · simp only [zero_mul, add_zero, eu, ← hy1]; ring
  · rw [abs_neg, abs_mul, abs_of_pos u0]
    have : |da + db * C.y s p| ≤ |da| + |db| * |C.y s p| := (abs_add_le _ _).trans (by rw [abs_mul])
    exact (mul_le_mul_of_nonneg_left this u0.le).trans (h.size (abs_nonneg _) (abs_nonneg _))
  · have := mul_nonneg u0.le (mul_nonneg h.b_pos.le (neg_nonneg.mpr h.slope)); linarith
  · have q1 := h.by_time k1
    have q2 := h.speed
    have hs := h.sp_nonneg
    calc -(u * (b * y1)) = u * (b * -y1) := by ring
      _ ≤ u * (b1 * (sp / C.w s p)) := by
          have := h.slope
          have hb1 := h.b_pos.trans_le h.b_high
          refine mul_le_mul_of_nonneg_left (mul_le_mul h.b_high q2 (by linarith) hb1.le) u0.le
      _ = u / C.w s p * (b1 * sp) := by ring
      _ ≤ passTop A (b0 * c0) W / W * (b1 * sp) := mul_le_mul_of_nonneg_right q1 (mul_nonneg (h.b_pos.trans_le h.b_high).le hs)
      _ = _ := by ring

/-- **Theorem 9a, an interval**, along a straight line. `q` is the later age, `v` at most the hazard up to it, and `K = 1 / (1 - e^(-(v - H(Z))))`. -/
lemma pair {q v Y Y1 : ℝ} (hpq : p < q) (hv : v ≤ C.cum s a b q) (gap : passTop A (b0 * c0) W < v) (hY : |C.y s q| ≤ Y) (hY1 : |deriv (fun s => C.y s q) s| ≤ Y1) (da db δ : ℝ) :
    ∃ g r, HasDerivAt (fun r => pairPart (C.cum (s + r * δ) (a + r * da) (b + r * db) p) (C.cum (s + r * δ) (a + r * da) (b + r * db) q)) (g + δ * r) 0 ∧
    |g| ≤ (1 + gapRate (v - passTop A (b0 * c0) W)) * passTop A (b0 * c0) W * (|da| + |db| * (passAge c1 (b0 * c0) W + Y) + |δ| * (b1 * Y1)) ∧ 0 ≤ r ∧
    (1 ≤ b0 * c0 → r ≤ (1 + gapRate (v - passTop A (b0 * c0) W)) * passTop A (b0 * c0) W * b1 * sp / W) := by
  have hwq : 0 < C.w s q := h.ahead.trans (C.w_lt s h.dom p q hpq)
  have hq : Twice (fun s => C.y s q) (deriv fun s => C.y s q) (deriv (deriv fun s => C.y s q) s) s := Twice.of_smooth (C.y_smooth h.dom hwq)
  have lt : a + b * C.y s p < a + b * C.y s q := by have := mul_lt_mul_of_pos_left (C.y_lt h.dom h.ahead hpq) h.b_pos; linarith
  have t := (line_path h.y_smooth a b δ da db).pair (line_path hq a b δ da db) (by simpa using lt)
  have e : (fun r => pairPart (C.cum (s + r * δ) (a + r * da) (b + r * db) p) (C.cum (s + r * δ) (a + r * da) (b + r * db) q)) =ᶠ[𝓝 0]
      fun r => pairPart (exp (a + r * da + (b + r * db) * C.y (s + r * δ) p)) (exp (a + r * da + (b + r * db) * C.y (s + r * δ) q)) := by
    filter_upwards [h.ahead_path δ, (C.w_path (t := q) h.dom δ).eventually (lt_mem_nhds hwq)] with r hr hr' using by rw [C.cum_ahead hr, C.cum_ahead hr']
  have d := (t.congr e).at_
  set u := C.cum s a b p with hu
  set V := C.cum s a b q with hV
  have eu : exp (a + b * C.y s p) = u := by rw [hu, C.cum_ahead h.ahead]
  have eV : exp (a + b * C.y s q) = V := by rw [hV, C.cum_ahead hwq]
  have u0 : 0 < u := by rw [← eu]; exact exp_pos _
  have uV : u < V := by rw [← eu, ← eV]; exact exp_lt_exp.mpr lt
  set y1 := deriv (fun s => C.y s p) s with hy1
  set y1' := deriv (fun s => C.y s q) s with hy1'
  set H := passTop A (b0 * c0) W with hH
  set K := 1 + gapRate (v - H) with hK
  have uH : u ≤ H := h.cum_le
  have kK : 1 + gapRate (V - u) ≤ K := by have := gapRate_anti (show 0 < v - H by linarith) (show v - H ≤ V - u by linarith); linarith
  have k0 : 0 < 1 + gapRate (V - u) := by have := gapRate_pos (show 0 < V - u by linarith); linarith
  obtain ⟨l0, l1⟩ := laterSlope_range u0 uV
  set l := laterSlope u V with hl
  set k := 1 + gapRate (V - u) with hk
  have hb1 := h.b_pos.trans_le h.b_high
  have hYn := (abs_nonneg _).trans hY
  have hYn1 := (abs_nonneg _).trans hY1
  refine ⟨-(k * u) * (da + db * C.y s p) + l * (da + db * C.y s q) + δ * (l * (b * y1')), k * (-(u * (b * y1))), d.congr_deriv ?_, ?_, ?_, fun k1 => ?_⟩
  · simp only [zero_mul, add_zero, eu, eV, ← hy1, ← hy1', ← hl, ← hk]; ring
  · have ku0 : 0 ≤ k * u := by positivity
    have e1 : -(k * u) * (da + db * C.y s p) + l * (da + db * C.y s q) + δ * (l * (b * y1')) =
      -((k * u - l) * da) + (-(k * u * (db * C.y s p)) + l * (db * C.y s q)) + l * (δ * (b * y1')) := by ring
    have b1' : |-((k * u - l) * da)| ≤ k * u * |da| := by
      rw [abs_neg, abs_mul, abs_of_nonneg (by linarith : 0 ≤ k * u - l)]; exact mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg _)
    have b2 : |-(k * u * (db * C.y s p))| ≤ k * u * (|db| * |C.y s p|) := by rw [abs_neg, abs_mul, abs_mul db, abs_of_nonneg ku0]
    have b3 : |l * (db * C.y s q)| ≤ k * u * (|db| * Y) := by
      rw [abs_mul, abs_mul db, abs_of_nonneg l0]; gcongr
    have b4 : |l * (δ * (b * y1'))| ≤ k * u * (|δ| * (b1 * Y1)) := by
      rw [abs_mul, abs_mul δ, abs_mul b, abs_of_nonneg l0, abs_of_pos h.b_pos]
      exact mul_le_mul l1 (mul_le_mul_of_nonneg_left (mul_le_mul h.b_high hY1 (abs_nonneg _) hb1.le) (abs_nonneg _)) (by have := h.b_pos; positivity) ku0
    have s1 := h.size (m := |da| + |db| * Y + |δ| * (b1 * Y1)) (n := |db|) (by positivity) (abs_nonneg _)
    rw [e1]
    calc _ ≤ k * u * |da| + (k * u * (|db| * |C.y s p|) + k * u * (|db| * Y)) + k * u * (|δ| * (b1 * Y1)) :=
          (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add b1' ((abs_add_le _ _).trans (add_le_add b2 b3)))) b4)
      _ = k * (u * (|da| + |db| * Y + |δ| * (b1 * Y1) + |db| * |C.y s p|)) := by ring
      _ ≤ k * (H * (|da| + |db| * Y + |δ| * (b1 * Y1) + |db| * passAge c1 (b0 * c0) W)) := mul_le_mul_of_nonneg_left s1 k0.le
      _ ≤ K * (H * (|da| + |db| * Y + |δ| * (b1 * Y1) + |db| * passAge c1 (b0 * c0) W)) := by
          have := h.age_nonneg; have := top_pos (A := A) (b0 := b0) (c0 := c0) (W := W)
          exact mul_le_mul_of_nonneg_right kK (by positivity)
      _ = _ := by ring
  · have := mul_nonneg u0.le (mul_nonneg h.b_pos.le (neg_nonneg.mpr h.slope))
    exact mul_nonneg k0.le (by linarith)
  · have q1 := h.by_time k1
    have hs := h.sp_nonneg
    have r1 : -(u * (b * y1)) ≤ H / W * (b1 * sp) := by
      calc -(u * (b * y1)) = u * (b * -y1) := by ring
        _ ≤ u * (b1 * (sp / C.w s p)) := by
            have := h.slope
            refine mul_le_mul_of_nonneg_left (mul_le_mul h.b_high h.speed (by linarith) hb1.le) u0.le
        _ = u / C.w s p * (b1 * sp) := by ring
        _ ≤ H / W * (b1 * sp) := mul_le_mul_of_nonneg_right q1 (mul_nonneg hb1.le hs)
    have r2 : 0 ≤ H / W * (b1 * sp) := by have := top_pos (A := A) (b0 := b0) (c0 := c0) (W := W); have := h.W_pos; positivity
    calc k * (-(u * (b * y1))) ≤ k * (H / W * (b1 * sp)) := mul_le_mul_of_nonneg_left r1 k0.le
      _ ≤ K * (H / W * (b1 * sp)) := mul_le_mul_of_nonneg_right kK r2
      _ = _ := by ring

end Close

end PassChart

end Surpyval

namespace Surpyval

/-! ## The two charts -/

section Charts

open Passing

variable {x1 p s0 s1 A b0 b1 s a b : ℝ}

lemma far_age_slope (hp : p < x1) (hs : 0 < s) (hw : 0 < 1 + s * (p - x1)) :
    deriv (fun s => farAge s (p - x1)) s ≤ 0 ∧ -deriv (fun s => farAge s (p - x1)) s ≤ (x1 - p) / s / (1 + s * (p - x1)) := by
  rw [(far_twice hs hw).at_.deriv]
  set w := 1 + s * (p - x1) with hw'
  have hd : p - x1 = (w - 1) / s := by rw [hw']; field_simp; ring
  have w1 : w ≤ 1 := by have := mul_neg_of_pos_of_neg hs (sub_neg.mpr hp); linarith
  have e : farY1 (p - x1) s = ((1 - w⁻¹) - log w) / s ^ 2 := by unfold farY1; rw [← hw', hd]; field_simp
  constructor
  · rw [e]; exact div_nonpos_of_nonpos_of_nonneg (by linarith [one_sub_inv_le_log_of_pos hw]) (by positivity)
  · have : -farY1 (p - x1) s = (x1 - p) / s / w + log w / s ^ 2 := by unfold farY1; rw [← hw']; field_simp; ring
    rw [this]
    have := div_nonpos_of_nonpos_of_nonneg (log_nonpos hw.le w1) (sq_nonneg s)
    linarith

/-- What Theorem 9 asks at a point of a cell from `s0` to `s1` of the far chart. -/
lemma far_close (hs0 : 0 < s0) (hp : p < x1) (hs : s ∈ Icc s0 s1) (hw : 0 < 1 + s * (p - x1)) (ha : a ≤ A) (hb0 : 0 < b0) (hb : b ∈ Icc b0 b1) :
    (farPass x1).Close p s a b A b0 b1 (1 / s1) (1 / s0) (1 + s0 * (p - x1)) ((x1 - p) / s0) := by
  have h0 : 0 < s := hs0.trans_le hs.1
  have t : 1 + s * (p - x1) ≤ 1 + s0 * (p - x1) := by have := mul_le_mul_of_nonpos_right hs.1 (sub_neg.mpr hp).le; linarith
  have q := far_age_slope hp h0 hw
  refine ⟨h0, hw, t, ?_, one_div_pos.mpr (h0.trans_le hs.2), one_div_le_one_div_of_le h0 hs.2, one_div_le_one_div_of_le hs0 hs.1, q.1, q.2.trans ?_, ha, hb0, hb.1, hb.2⟩
  · have := mul_neg_of_pos_of_neg hs0 (sub_neg.mpr hp); linarith
  · exact div_le_div_of_nonneg_right (div_le_div_of_nonneg_left (sub_pos.mpr hp).le hs0 hs.1) hw.le

lemma near_age_slope (hw : 0 < p - x1 + exp (-s)) :
    deriv (fun s => nearAge s (p - x1)) s ≤ 0 ∧ -deriv (fun s => nearAge s (p - x1)) s = exp (-s) / (p - x1 + exp (-s)) := by
  rw [(near_twice hw).at_.deriv]
  have := div_pos (exp_pos (-s)) hw
  unfold nearY1; constructor <;> linarith

/-- The same in the near chart, from `s0 ≥ 0` on. -/
lemma near_close (hs0 : 0 ≤ s0) (hp : p < x1) (hs : s ∈ Icc s0 s1) (hw : 0 < p - x1 + exp (-s)) (ha : a ≤ A) (hb0 : 0 < b0) (hb : b ∈ Icc b0 b1) :
    (nearPass x1).Close p s a b A b0 b1 1 1 (p - x1 + exp (-s0)) (exp (-s0)) := by
  have t : exp (-s) ≤ exp (-s0) := exp_le_exp.mpr (by linarith [hs.1])
  have q := near_age_slope (s := s) hw
  refine ⟨mem_univ _, hw, by show p - x1 + exp (-s) ≤ _; linarith, ?_, one_pos, le_rfl, le_rfl, q.1, q.2.le.trans (div_le_div_of_nonneg_right t hw.le), ha, hb0, hb.1, hb.2⟩
  have := exp_le_one_iff.mpr (neg_nonpos.mpr hs0); linarith

end Charts

/-! ## Theorem 9: a running unit -/

namespace PassChart

open Passing

variable {x1 : ℝ} {C : PassChart x1} {p s a b A b0 b1 c0 c1 W sp : ℝ}

/-- Theorem 9 at any point of a cell: also where the offset is past the age, and there for the slopes in `(a, b)` just at the passing. -/
lemma running_any (hs : s ∈ C.dom) (hW : 0 < W) (hk : 0 < b0 * c0) (hc : 0 ≤ c1) (hb : 0 ≤ b1) (hsp : 0 ≤ sp) (close : 0 < C.w s p → C.Close p s a b A b0 b1 c0 c1 W sp) :
    (0 ≤ C.cum s a b p ∧ C.cum s a b p ≤ passTop A (b0 * c0) W) ∧
    ∀ da db δ : ℝ, δ = 0 ∨ C.w s p ≠ 0 → ∃ g r, HasDerivAt (fun r => -C.cum (s + r * δ) (a + r * da) (b + r * db) p) (g + δ * r) 0 ∧
      |g| ≤ passTop A (b0 * c0) W * (|da| + |db| * passAge c1 (b0 * c0) W) ∧ 0 ≤ r ∧ (1 ≤ b0 * c0 → r ≤ passTop A (b0 * c0) W * b1 * sp / W) := by
  have T : 0 < passTop A (b0 * c0) W := exp_pos _
  have Y : 0 ≤ passAge c1 (b0 * c0) W := by unfold passAge; positivity
  by_cases h : 0 < C.w s p
  · exact ⟨⟨C.cum_nonneg _ _ _ _, (close h).cum_le⟩, fun da db δ _ => (close h).running da db δ⟩
  · refine ⟨⟨C.cum_nonneg _ _ _ _, by rw [C.cum_passed (not_lt.mp h)]; exact T.le⟩, fun da db δ hδ => ⟨0, 0, ?_, by rw [abs_zero]; positivity, le_rfl, fun _ => by positivity⟩⟩
    have ev : ∀ᶠ r : ℝ in 𝓝 0, C.w (s + r * δ) p ≤ 0 := by
      rcases hδ with rfl | hδ
      · exact Eventually.of_forall fun r => by simpa using not_lt.mp h
      · exact ((C.w_path hs δ).eventually (gt_mem_nhds (lt_of_le_of_ne (not_lt.mp h) hδ))).mono fun r hr => le_of_lt hr
    have e : (fun r => -C.cum (s + r * δ) (a + r * da) (b + r * db) p) =ᶠ[𝓝 0] fun _ => (0:ℝ) := by
      filter_upwards [ev] with r hr using by rw [C.cum_passed hr, neg_zero]
    refine ((hasDerivAt_const (0:ℝ) (0:ℝ)).congr_of_eventuallyEq e).congr_deriv ?_
    ring

/-- Theorem 9a, an interval, at any point of a cell. -/
lemma pair_any {q v Y Y1 : ℝ} (hs : s ∈ C.dom) (hW : 0 < W) (hk : 0 < b0 * c0) (hc : 0 ≤ c1) (hb : 0 ≤ b1) (hsp : 0 ≤ sp) (close : 0 < C.w s p →
    C.Close p s a b A b0 b1 c0 c1 W sp)
    (hpq : p < q) (hv : v ≤ C.cum s a b q) (gap : passTop A (b0 * c0) W < v) (hY : |C.y s q| ≤ Y) (hY1 : |deriv (fun s => C.y s q) s| ≤ Y1) (da db δ : ℝ)
        (hδ : δ = 0 ∨ C.w s p ≠ 0) :
    ∃ g r, HasDerivAt (fun r => pairPart (C.cum (s + r * δ) (a + r * da) (b + r * db) p) (C.cum (s + r * δ) (a + r * da) (b + r * db) q)) (g + δ * r) 0 ∧
    |g| ≤ (1 + gapRate (v - passTop A (b0 * c0) W)) * passTop A (b0 * c0) W * (|da| + |db| * (passAge c1 (b0 * c0) W + Y) + |δ| * (b1 * Y1)) ∧ 0 ≤ r ∧
    (1 ≤ b0 * c0 → r ≤ (1 + gapRate (v - passTop A (b0 * c0) W)) * passTop A (b0 * c0) W * b1 * sp / W) := by
  have T : 0 < passTop A (b0 * c0) W := exp_pos _
  have Y0 : 0 ≤ passAge c1 (b0 * c0) W := by unfold passAge; positivity
  have hYn := (abs_nonneg _).trans hY
  have hYn1 := (abs_nonneg _).trans hY1
  have K := gapRate_pos (show 0 < v - passTop A (b0 * c0) W by linarith)
  by_cases h : 0 < C.w s p
  · exact (close h).pair hpq hv gap hY hY1 da db δ
  · refine ⟨0, 0, ?_, by rw [abs_zero]; positivity, le_rfl, fun _ => by positivity⟩
    have ev : ∀ᶠ r : ℝ in 𝓝 0, C.w (s + r * δ) p ≤ 0 := by
      rcases hδ with rfl | hδ
      · exact Eventually.of_forall fun r => by simpa using not_lt.mp h
      · exact ((C.w_path hs δ).eventually (gt_mem_nhds (lt_of_le_of_ne (not_lt.mp h) hδ))).mono fun r hr => le_of_lt hr
    have e : (fun r => pairPart (C.cum (s + r * δ) (a + r * da) (b + r * db) p) (C.cum (s + r * δ) (a + r * da) (b + r * db) q)) =ᶠ[𝓝 0] fun _ => (0:ℝ) := by
      filter_upwards [ev] with r hr using by rw [C.cum_passed hr, pairPart_zero]
    refine ((hasDerivAt_const (0:ℝ) (0:ℝ)).congr_of_eventuallyEq e).congr_deriv ?_
    ring

/-- As the offset comes in the part of an interval beyond that of a unit found failed tends to 0, and it is 0 once the earlier age is passed: it is continuous in all three
numbers. -/
lemma pair_continuous {q : ℝ} (hs : s ∈ C.dom) (hb : 0 < b) (hpq : p < q) (hq : x1 ≤ q) :
    ContinuousAt (fun z : ℝ × ℝ × ℝ => pairPart (C.cum z.1 z.2.1 z.2.2 p) (C.cum z.1 z.2.1 z.2.2 q)) (s, a, b) := by
  have h1 := C.cum_continuous (a := a) hs hb p
  have h2 := C.cum_continuous (a := a) hs hb q
  have lt := C.cum_lt (a := a) hs hb hpq (C.ahead s hs q hq)
  have v0 := (C.cum_nonneg s a b p).trans_lt lt
  have k1 : exp (-C.cum s a b p) - exp (-C.cum s a b q) ≠ 0 := by have := exp_lt_exp.mpr (neg_lt_neg lt); linarith
  have k2 : 1 - exp (-C.cum s a b q) ≠ 0 := by have : exp (-C.cum s a b q) < 1 := exp_lt_one_iff.mpr (by linarith); linarith
  exact ((h1.neg.rexp.sub h2.neg.rexp).log k1).sub ((continuousAt_const.sub h2.neg.rexp).log k2)

end PassChart

end Surpyval

namespace Surpyval

open Passing

/-! ## The rows

What a row adds is written as what another row adds, whose age the offset does not pass, and a part that has that age. -/

/-- A unit still running at `t` from the start adds minus the hazard up to `t`. -/
lemma running_adds (g H : ℝ → ℝ) (t : ℝ) (r : WithTop ℝ) (n : ℝ) : OffsetRow.value g (since H ⊥) ⟨.running t, ⊥, r, n⟩ = n * -H t := by
  simp [OffsetRow.value, since, entryHaz]

/-- **An entry's term** at the age `p` is minus that of a unit running then, on failures and units still running. -/
lemma entry_adds {row : OffsetRow} (hf : row.Followed) (g H : ℝ → ℝ) (p : ℝ) :
    row.value g (since H p) = row.value g (since H ⊥) - row.n * -H p := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, x, e | e⟩ := hf <;> obtain rfl := e <;> simp only [OffsetRow.value, since, entryHaz] <;> ring

/-- **An interval's term** is that of a unit found failed by its later age and `pairPart`, `E` of the page. -/
lemma interval_adds (g H : ℝ → ℝ) (p q : ℝ) (r : WithTop ℝ) (n : ℝ) :
    OffsetRow.value g (since H ⊥) ⟨.failedBetween p q, ⊥, r, n⟩ = OffsetRow.value g (since H ⊥) ⟨.failedBy q, ⊥, r, n⟩ + n * pairPart (H p) (H q) := by
  simp only [OffsetRow.value, since, entryHaz, pairPart, sub_zero]; ring

section Far

variable {x1 p s0 s1 A b0 b1 s a b : ℝ}

/-- **Theorem 9 in the far chart.** The age `p` is before the first known failure `x1`, and the offset can pass it on the cell from `s0 > 0` to `s1`; `W = 1 + s0 (p - x1)`, the
most that the time to it is, is above 0. For `a ≤ A` and `b`
between `b0 > 0` and `b1` write `k = b0 / s1`, `H = e^(A + k log W)` (`passTop`) and `Y = (|log W| + 1 / (e k)) / s0` (`passAge`). Then a running unit's part, minus `farCum`, has
at every offset of the cell

* a size of at most `H`;
* along each line, with the steps `da`, `db` in `(a, b)` and `δ` in `s`, the slope `g + δ r` with `|g| ≤ H (|da| + |db| Y)` and `0 ≤ r`, and `r ≤ H b1 ((x1 - p) / s0) / W` where
  `k ≥ 1`. Just at the passing this is of the slopes in `(a, b)` alone. -/
theorem far_running_passes (hs0 : 0 < s0) (hp : p < x1) (hW : 0 < 1 + s0 * (p - x1)) (hs : s ∈ Icc s0 s1) (ha : a ≤ A) (hb0 : 0 < b0) (hb : b ∈ Icc b0 b1) :
    (0 ≤ farCum x1 s a b p ∧ farCum x1 s a b p ≤ passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1))) ∧
    ∀ da db δ : ℝ, δ = 0 ∨ 1 + s * (p - x1) ≠ 0 → ∃ g r, HasDerivAt (fun r => -farCum x1 (s + r * δ) (a + r * da) (b + r * db) p) (g + δ * r) 0 ∧
      |g| ≤ passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1)) * (|da| + |db| * passAge (1 / s0) (b0 * (1 / s1)) (1 + s0 * (p - x1))) ∧ 0 ≤ r ∧
      (1 ≤ b0 * (1 / s1) → r ≤ passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1)) * b1 * ((x1 - p) / s0) / (1 + s0 * (p - x1))) := by
  have h0 : 0 < s := hs0.trans_le hs.1
  have h1 : 0 < s1 := h0.trans_le hs.2
  exact (farPass x1).running_any h0 hW (by positivity) (by positivity) (hb0.le.trans (hb.1.trans hb.2)) (div_nonneg (sub_pos.mpr hp).le hs0.le)
    fun hw => far_close hs0 hp hs hw ha hb0 hb

/-- **Theorem 9, the rest, in the far chart**: as the offset comes in the unit's part only rises, it is 0 from the passing on, and it is continuous in all three numbers, at the
passing too. -/
theorem far_running_rises (hp : p < x1) (hb : 0 < b) :
    MonotoneOn (fun s => -farCum x1 s a b p) (Ioi 0) ∧ (∀ s, 1 + s * (p - x1) ≤ 0 → -farCum x1 s a b p = 0) ∧
      ∀ s, 0 < s → ContinuousAt (fun z : ℝ × ℝ × ℝ => -farCum x1 z.1 z.2.1 z.2.2 p) (s, a, b) := by
  refine ⟨fun s hs r hr h => neg_le_neg ((farPass x1).cum_anti (a := a) hp hb ?_ hs hr h), fun s h => ?_, fun s h => ((farPass x1).cum_continuous h hb p).neg⟩
  · intro s hs r hr h hw
    have hs : 0 < s := hs
    have ahead : ∀ q ∈ Icc s r, 0 < 1 + q * (p - x1) := fun q hq => by
      have hw : 0 < 1 + r * (p - x1) := hw
      have := mul_le_mul_of_nonpos_right hq.2 (sub_neg.mpr hp).le; linarith
    have : AntitoneOn (fun s => farAge s (p - x1)) (Icc s r) := by
      refine antitoneOn_of_deriv_nonpos (convex_Icc s r) (fun q hq => ((far_twice (hs.trans_le hq.1) (ahead q hq)).at_).continuousAt.continuousWithinAt)
        (fun q hq => ((far_twice (hs.trans_le (interior_subset hq).1) (ahead q (interior_subset hq))).at_).differentiableAt.differentiableWithinAt)
        fun q hq => (far_age_slope hp (hs.trans_le (interior_subset hq).1) (ahead q (interior_subset hq))).1
    exact this (left_mem_Icc.mpr h) (right_mem_Icc.mpr h) h
  · rw [neg_eq_zero]; exact (farPass x1).cum_passed h

/-- **Theorem 9a in the far chart, an entry.** Its term is minus that of a running unit (`entry_adds`): so the bounds are those of `far_running_passes`, and it only falls as the
offset comes in. -/
theorem far_entry_passes (hs0 : 0 < s0) (hp : p < x1) (hW : 0 < 1 + s0 * (p - x1)) (hs : s ∈ Icc s0 s1) (ha : a ≤ A) (hb0 : 0 < b0) (hb : b ∈ Icc b0 b1) :
    (∀ da db δ : ℝ, δ = 0 ∨ 1 + s * (p - x1) ≠ 0 → ∃ g r, HasDerivAt (fun r => farCum x1 (s + r * δ) (a + r * da) (b + r * db) p) (g - δ * r) 0 ∧
      |g| ≤ passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1)) * (|da| + |db| * passAge (1 / s0) (b0 * (1 / s1)) (1 + s0 * (p - x1))) ∧ 0 ≤ r ∧
      (1 ≤ b0 * (1 / s1) → r ≤ passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1)) * b1 * ((x1 - p) / s0) / (1 + s0 * (p - x1)))) ∧
    AntitoneOn (fun s => farCum x1 s a b p) (Ioi 0) := by
  refine ⟨fun da db δ hδ => ?_, fun s hs r hr h => neg_le_neg_iff.mp ((far_running_rises hp (hb0.trans_le hb.1)).1 hs hr h)⟩
  obtain ⟨g, r, h1, h2, h3, h4⟩ := (far_running_passes hs0 hp hW hs ha hb0 hb).2 da db δ hδ
  refine ⟨-g, r, ?_, by rwa [abs_neg], h3, h4⟩
  have := h1.neg
  simp only [Pi.neg_def, neg_neg] at this
  exact this.congr_deriv (by ring)

/-- **Theorem 9a in the far chart, an interval** that starts at `p` and ends at `q`. `v` is at most the hazard up to `q`, and more than `H`; the coordinate of `q` and its slope
in `s` have a size of at most `Yq` and `Y1`; and `K = 1 / (1 - e^(-(v - H)))`, at
least `k_D` of the page. Then what the interval's term is more than that of a unit found failed by `q` (`interval_adds`) has along each line the slope `g + δ r` with `|g| ≤ K H
(|da| + |db| (Y + Yq) + |δ| b1 Y1)` and `0 ≤ r`,
and `r ≤ K H b1 ((x1 - p) / s0) / W` where `k ≥ 1`. -/
theorem far_interval_passes (hs0 : 0 < s0) (hp : p < x1) (hW : 0 < 1 + s0 * (p - x1)) (hs : s ∈ Icc s0 s1) (ha : a ≤ A) (hb0 : 0 < b0) (hb : b ∈ Icc b0 b1)
    {q v Yq Y1 : ℝ} (hpq : p < q) (hv : v ≤ farCum x1 s a b q) (gap : passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1)) < v) (hY : |farAge s (q - x1)| ≤ Yq)
    (hY1 : |deriv (fun s => farAge s (q - x1)) s| ≤ Y1) (da db δ : ℝ) (hδ : δ = 0 ∨ 1 + s * (p - x1) ≠ 0) :
    ∃ g r, HasDerivAt (fun r => pairPart (farCum x1 (s + r * δ) (a + r * da) (b + r * db) p) (farCum x1 (s + r * δ) (a + r * da) (b + r * db) q)) (g + δ * r) 0 ∧
      |g| ≤ 1 / (1 - exp (-(v - passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1))))) * passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1)) *
        (|da| + |db| * (passAge (1 / s0) (b0 * (1 / s1)) (1 + s0 * (p - x1)) + Yq) + |δ| * (b1 * Y1)) ∧ 0 ≤ r ∧
      (1 ≤ b0 * (1 / s1) → r ≤ 1 / (1 - exp (-(v - passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1))))) * passTop A (b0 * (1 / s1)) (1 + s0 * (p - x1)) *
        b1 * ((x1 - p) / s0) / (1 + s0 * (p - x1))) := by
  have h0 : 0 < s := hs0.trans_le hs.1
  have h1 : 0 < s1 := h0.trans_le hs.2
  rw [← gapRate_succ (sub_pos.mpr gap)]
  exact (farPass x1).pair_any h0 hW (by positivity) (by positivity) (hb0.le.trans (hb.1.trans hb.2)) (div_nonneg (sub_pos.mpr hp).le hs0.le)
    (fun hw => far_close hs0 hp hs hw ha hb0 hb) hpq hv gap hY hY1 da db δ hδ

/-- **Theorem 9a, the rest of an interval, in the far chart**: that part is 0 from the passing on, and continuous in all three numbers, so it tends to 0 as the offset comes to
`p`; before that it is below minus the hazard up to `p`. -/
theorem far_interval_ends (hb : 0 < b) {q : ℝ} (hpq : p < q) (hq : x1 ≤ q) :
    (∀ s, 1 + s * (p - x1) ≤ 0 → pairPart (farCum x1 s a b p) (farCum x1 s a b q) = 0) ∧
      ∀ s, 0 < s → pairPart (farCum x1 s a b p) (farCum x1 s a b q) ≤ -farCum x1 s a b p ∧
        ContinuousAt (fun z : ℝ × ℝ × ℝ => pairPart (farCum x1 z.1 z.2.1 z.2.2 p) (farCum x1 z.1 z.2.1 z.2.2 q)) (s, a, b) := by
  refine ⟨fun s h => ?_, fun s h => ⟨pairPart_le ((farPass x1).cum_nonneg s a b p) ((farPass x1).cum_lt h hb hpq ((farPass x1).ahead s h q hq)),
      (farPass x1).pair_continuous h hb hpq hq⟩⟩
  rw [show farCum x1 s a b p = 0 from (farPass x1).cum_passed h, pairPart_zero]

end Far

section Near

variable {x1 p s0 s1 A b0 b1 s a b : ℝ}

/-- **Theorem 9 in the near chart.** The age `p` is before the first known failure `x1`, and the offset can pass it on the cell from `s0 ≥ 0` to `s1`; `W = p - x1 + e^(-s0)`, the
most that the time to it is, is above 0. For `a ≤ A` and `b`
between `b0 > 0` and `b1` write `H = e^(A + b0 log W)` (`passTop`) and `Y = |log W| + 1 / (e b0)` (`passAge`). Then a running unit's part, minus `nearCum`, has at every offset of
the cell

* a size of at most `H`;
* along each line, with the steps `da`, `db` in `(a, b)` and `δ` in `s`, the slope `g + δ r` with `|g| ≤ H (|da| + |db| Y)` and `0 ≤ r`, and `r ≤ H b1 e^(-s0) / W` where `b0 ≥
  1`. Just at the passing this is of the slopes in `(a, b)` alone. -/
theorem near_running_passes (hs0 : 0 ≤ s0) (hp : p < x1) (hW : 0 < p - x1 + exp (-s0)) (hs : s ∈ Icc s0 s1) (ha : a ≤ A) (hb0 : 0 < b0) (hb : b ∈ Icc b0 b1) :
    (0 ≤ nearCum x1 s a b p ∧ nearCum x1 s a b p ≤ passTop A b0 (p - x1 + exp (-s0))) ∧
    ∀ da db δ : ℝ, δ = 0 ∨ p - x1 + exp (-s) ≠ 0 → ∃ g r, HasDerivAt (fun r => -nearCum x1 (s + r * δ) (a + r * da) (b + r * db) p) (g + δ * r) 0 ∧
      |g| ≤ passTop A b0 (p - x1 + exp (-s0)) * (|da| + |db| * passAge 1 b0 (p - x1 + exp (-s0))) ∧ 0 ≤ r ∧
      (1 ≤ b0 → r ≤ passTop A b0 (p - x1 + exp (-s0)) * b1 * exp (-s0) / (p - x1 + exp (-s0))) := by
  have := (nearPass x1).running_any (p := p) (s := s) (a := a) (b := b) (A := A) (b0 := b0) (b1 := b1) (c0 := 1) (c1 := 1) (W := p - x1 + exp (-s0)) (sp := exp (-s0))
    (mem_univ _) hW (by simpa using hb0) zero_le_one (hb0.le.trans (hb.1.trans hb.2)) (exp_pos _).le fun hw => near_close hs0 hp hs hw ha hb0 hb
  rw [mul_one] at this
  exact this

/-- **Theorem 9, the rest, in the near chart**: as the offset comes in the unit's part only rises, it is 0 from the passing on, and it is continuous in all three numbers, at the
passing too. -/
theorem near_running_rises (hp : p < x1) (hb : 0 < b) :
    Monotone (fun s => -nearCum x1 s a b p) ∧ (∀ s, p - x1 + exp (-s) ≤ 0 → -nearCum x1 s a b p = 0) ∧
      ∀ s, ContinuousAt (fun z : ℝ × ℝ × ℝ => -nearCum x1 z.1 z.2.1 z.2.2 p) (s, a, b) := by
  refine ⟨fun s r h => neg_le_neg ((nearPass x1).cum_anti (a := a) hp hb ?_ (mem_univ _) (mem_univ _) h), fun s h => ?_,
      fun s => ((nearPass x1).cum_continuous (mem_univ _) hb p).neg⟩
  · intro s _ r _ h hw
    exact log_le_log hw (by have := exp_le_exp.mpr (neg_le_neg h); linarith)
  · rw [neg_eq_zero]; exact (nearPass x1).cum_passed h

/-- **Theorem 9a in the near chart, an entry.** Its term is minus that of a running unit (`entry_adds`): so the bounds are those of `near_running_passes`, and it only falls as
the offset comes in. -/
theorem near_entry_passes (hs0 : 0 ≤ s0) (hp : p < x1) (hW : 0 < p - x1 + exp (-s0)) (hs : s ∈ Icc s0 s1) (ha : a ≤ A) (hb0 : 0 < b0) (hb : b ∈ Icc b0 b1) :
    (∀ da db δ : ℝ, δ = 0 ∨ p - x1 + exp (-s) ≠ 0 → ∃ g r, HasDerivAt (fun r => nearCum x1 (s + r * δ) (a + r * da) (b + r * db) p) (g - δ * r) 0 ∧
      |g| ≤ passTop A b0 (p - x1 + exp (-s0)) * (|da| + |db| * passAge 1 b0 (p - x1 + exp (-s0))) ∧ 0 ≤ r ∧
      (1 ≤ b0 → r ≤ passTop A b0 (p - x1 + exp (-s0)) * b1 * exp (-s0) / (p - x1 + exp (-s0)))) ∧
    Antitone (fun s => nearCum x1 s a b p) := by
  refine ⟨fun da db δ hδ => ?_, fun s r h => neg_le_neg_iff.mp ((near_running_rises hp (hb0.trans_le hb.1)).1 h)⟩
  obtain ⟨g, r, h1, h2, h3, h4⟩ := (near_running_passes hs0 hp hW hs ha hb0 hb).2 da db δ hδ
  refine ⟨-g, r, ?_, by rwa [abs_neg], h3, h4⟩
  have := h1.neg
  simp only [Pi.neg_def, neg_neg] at this
  exact this.congr_deriv (by ring)

/-- **Theorem 9a in the near chart, an interval** that starts at `p` and ends at `q`: as `far_interval_passes`, with `H`, `Y` and `W` of `near_running_passes`. -/
theorem near_interval_passes (hs0 : 0 ≤ s0) (hp : p < x1) (hW : 0 < p - x1 + exp (-s0)) (hs : s ∈ Icc s0 s1) (ha : a ≤ A) (hb0 : 0 < b0) (hb : b ∈ Icc b0 b1)
    {q v Yq Y1 : ℝ} (hpq : p < q) (hv : v ≤ nearCum x1 s a b q) (gap : passTop A b0 (p - x1 + exp (-s0)) < v) (hY : |nearAge s (q - x1)| ≤ Yq)
    (hY1 : |deriv (fun s => nearAge s (q - x1)) s| ≤ Y1) (da db δ : ℝ) (hδ : δ = 0 ∨ p - x1 + exp (-s) ≠ 0) :
    ∃ g r, HasDerivAt (fun r => pairPart (nearCum x1 (s + r * δ) (a + r * da) (b + r * db) p) (nearCum x1 (s + r * δ) (a + r * da) (b + r * db) q)) (g + δ * r) 0 ∧
      |g| ≤ 1 / (1 - exp (-(v - passTop A b0 (p - x1 + exp (-s0))))) * passTop A b0 (p - x1 + exp (-s0)) *
        (|da| + |db| * (passAge 1 b0 (p - x1 + exp (-s0)) + Yq) + |δ| * (b1 * Y1)) ∧ 0 ≤ r ∧
      (1 ≤ b0 → r ≤ 1 / (1 - exp (-(v - passTop A b0 (p - x1 + exp (-s0))))) * passTop A b0 (p - x1 + exp (-s0)) * b1 * exp (-s0) / (p - x1 + exp (-s0))) := by
  have := (nearPass x1).pair_any (p := p) (s := s) (a := a) (b := b) (A := A) (b0 := b0) (b1 := b1) (c0 := 1) (c1 := 1) (W := p - x1 + exp (-s0)) (sp := exp (-s0))
    (mem_univ _) hW (by simpa using hb0) zero_le_one (hb0.le.trans (hb.1.trans hb.2)) (exp_pos _).le (fun hw => near_close hs0 hp hs hw ha hb0 hb) hpq hv
    (by rw [mul_one]; exact gap) hY hY1 da db δ hδ
  rw [mul_one] at this
  rw [← gapRate_succ (sub_pos.mpr gap)]
  exact this

/-- **Theorem 9a, the rest of an interval, in the near chart**: as `far_interval_ends`. -/
theorem near_interval_ends (hb : 0 < b) {q : ℝ} (hpq : p < q) (hq : x1 ≤ q) :
    (∀ s, p - x1 + exp (-s) ≤ 0 → pairPart (nearCum x1 s a b p) (nearCum x1 s a b q) = 0) ∧
      ∀ s, pairPart (nearCum x1 s a b p) (nearCum x1 s a b q) ≤ -nearCum x1 s a b p ∧
        ContinuousAt (fun z : ℝ × ℝ × ℝ => pairPart (nearCum x1 z.1 z.2.1 z.2.2 p) (nearCum x1 z.1 z.2.1 z.2.2 q)) (s, a, b) := by
  refine ⟨fun s h => ?_, fun s => ⟨pairPart_le ((nearPass x1).cum_nonneg s a b p) ((nearPass x1).cum_lt (mem_univ _) hb hpq ((nearPass x1).ahead s (mem_univ _) q hq)),
      (nearPass x1).pair_continuous (mem_univ _) hb hpq hq⟩⟩
  rw [show nearCum x1 s a b p = 0 from (nearPass x1).cum_passed h, pairPart_zero]

end Near

/-- **Theorem 9a, the slopes of an interval's part** in the log hazards `x` and `z` at its two ages, with `u = e^x`, `D = e^z - e^x` and `k_D = 1 / (1 - e^(-D))`: `-k_D u` in the
first, with the second held, and between 0 and `k_D u` in the second, with the first held. -/
theorem interval_slopes {x z : ℝ} (h : x < z) :
    HasDerivAt (fun x => pairPart (exp x) (exp z)) (-(1 / (1 - exp (-(exp z - exp x))) * exp x)) x ∧
      ∃ g, HasDerivAt (fun z => pairPart (exp x) (exp z)) g z ∧ 0 ≤ g ∧ g ≤ 1 / (1 - exp (-(exp z - exp x))) * exp x := by
  have hV : exp x < exp z := exp_lt_exp.mpr h
  rw [← gapRate_succ (sub_pos.mpr hV)]
  refine ⟨?_, _, ?_, laterSlope_range (exp_pos x) hV⟩
  · exact (pair_slope (x := id) (z := fun _ => z) (hasDerivAt_id x) (hasDerivAt_const _ _) h).congr_deriv (by simp only [id]; ring)
  · exact (pair_slope (x := fun _ => x) (z := id) (hasDerivAt_const _ _) (hasDerivAt_id z) h).congr_deriv (by simp only [id]; ring)

end Surpyval

namespace Surpyval

open Passing

/-! ## What the passed rows can change on a cell -/

/-- What a part `X` can change at the points `K`: it is continuous there; along a step `(da, db)` in `(a, b)` it has a slope of a size of at most `al |da| + be |db|`; and, if
`P`, along one that moves in the chart, too, by 1, at every offset but finitely many, a slope of at least minus that and `dn`. -/
def Sloped (P : Prop) (X : ℝ → ℝ → ℝ → ℝ) (K : Set (ℝ × ℝ × ℝ)) (al be dn : ℝ) : Prop :=
  (∀ q ∈ K, ContinuousAt (fun q : ℝ × ℝ × ℝ => X q.1 q.2.1 q.2.2) q) ∧
  (∀ s a b, (s, a, b) ∈ K → ∀ da db, ∃ g, HasDerivAt (fun r => X s (a + r * da) (b + r * db)) g 0 ∧ |g| ≤ al * |da| + be * |db|) ∧
  (P → ∃ F : Finset ℝ, ∀ s a b, (s, a, b) ∈ K → s ∉ F → ∀ da db, ∃ g, HasDerivAt (fun r => X (s + r) (a + r * da) (b + r * db)) g 0 ∧ -(al * |da| + be * |db| + dn) ≤ g)

namespace Sloped

variable {P P' : Prop} {X X' : ℝ → ℝ → ℝ → ℝ} {K : Set (ℝ × ℝ × ℝ)} {al be dn al' be' dn' n : ℝ}

lemma zero : Sloped P (fun _ _ _ => 0) K 0 0 0 :=
  ⟨fun _ _ => continuousAt_const, fun _ _ _ _ _ _ => ⟨0, hasDerivAt_const _ _, by simp⟩, fun _ => ⟨∅, fun _ _ _ _ _ _ _ => ⟨0, hasDerivAt_const _ _, by simp⟩⟩⟩

lemma mono (h : Sloped P X K al be dn) (k : P' → P) : Sloped P' X K al be dn := ⟨h.1, h.2.1, fun q => h.2.2 (k q)⟩

lemma add (h : Sloped P X K al be dn) (h' : Sloped P X' K al' be' dn') : Sloped P (fun s a b => X s a b + X' s a b) K (al + al') (be + be') (dn + dn') := by
  classical
  refine ⟨fun q hq => (h.1 q hq).add (h'.1 q hq), fun s a b hq da db => ?_, fun p => ?_⟩
  · obtain ⟨g, d, k⟩ := h.2.1 s a b hq da db
    obtain ⟨g', d', k'⟩ := h'.2.1 s a b hq da db
    exact ⟨_, d.add d', (abs_add_le _ _).trans (by linarith)⟩
  · obtain ⟨F, h3⟩ := h.2.2 p
    obtain ⟨F', h3'⟩ := h'.2.2 p
    refine ⟨F ∪ F', fun s a b hq hF da db => ?_⟩
    rw [Finset.mem_union, not_or] at hF
    obtain ⟨g, d, k⟩ := h3 s a b hq hF.1 da db
    obtain ⟨g', d', k'⟩ := h3' s a b hq hF.2 da db
    exact ⟨_, d.add d', by linarith⟩

lemma mul (h : Sloped P X K al be dn) (hn : 0 ≤ n) : Sloped P (fun s a b => n * X s a b) K (n * al) (n * be) (n * dn) := by
  refine ⟨fun q hq => continuousAt_const.mul (h.1 q hq), fun s a b hq da db => ?_, fun p => ?_⟩
  · obtain ⟨g, d, k⟩ := h.2.1 s a b hq da db
    refine ⟨_, d.const_mul n, ?_⟩
    rw [abs_mul, abs_of_nonneg hn]
    have := mul_le_mul_of_nonneg_left k hn; linarith
  · obtain ⟨F, h3⟩ := h.2.2 p
    refine ⟨F, fun s a b hq hF da db => ?_⟩
    obtain ⟨g, d, k⟩ := h3 s a b hq hF da db
    have := mul_le_mul_of_nonneg_left k hn
    exact ⟨_, d.const_mul n, by linarith⟩

lemma sum {ι : Type*} {l : List ι} {Y : ι → ℝ → ℝ → ℝ → ℝ} {al be dn : ι → ℝ} (h : ∀ i ∈ l, Sloped P (Y i) K (al i) (be i) (dn i)) :
    Sloped P (fun s a b => (l.map fun i => Y i s a b).sum) K (l.map al).sum (l.map be).sum (l.map dn).sum := by
  induction l with
  | nil => simpa using zero
  | cons i l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h i List.mem_cons_self).add (ih fun j hj => h j (List.mem_cons_of_mem _ hj))

lemma congr (h : Sloped P X K al be dn) (e : ∀ s a b, X s a b = X' s a b) : Sloped P X' K al be dn := by
  have : X = X' := by funext s a b; exact e s a b
  rwa [← this]

variable {w : Frame} {u v r eps : ℝ}

/-- **Across the line.** `eps` is at least the root of the squares of the two ways' numbers. -/
lemma small (h : Sloped P X (w.region u v r) al be dn) (heps : 0 ≤ eps) (size : (|w.a1| * al + |w.b1| * be) ^ 2 + (|w.a2| * al + |w.b2| * be) ^ 2 ≤
    eps ^ 2) : SmallAcross w X u v r eps := by
  intro s hs x y x' y' h1 h2
  have at_ : (s, w.A s x y, w.B s x y) ∈ w.region u v r := ⟨s, hs, x, y, h1, rfl⟩
  have hal : 0 ≤ al := by obtain ⟨g, -, k⟩ := h.2.1 _ _ _ at_ 1 0; have := (abs_nonneg g).trans k; simpa using this
  have hbe : 0 ≤ be := by obtain ⟨g, -, k⟩ := h.2.1 _ _ _ at_ 0 1; have := (abs_nonneg g).trans k; simpa using this
  set c1 := |w.a1| * al + |w.b1| * be
  set c2 := |w.a2| * al + |w.b2| * be
  set da := w.a1 * (x' - x) + w.a2 * (y' - y) with hda
  set db := w.b1 * (x' - x) + w.b2 * (y' - y) with hdb
  set f : ℝ → ℝ := fun z => X s (w.A s x y + z * da) (w.B s x y + z * db) with hf
  have bound : al * |da| + be * |db| ≤ eps * √((x' - x) ^ 2 + (y' - y) ^ 2) := by
    have k1 : |da| ≤ |w.a1| * |x' - x| + |w.a2| * |y' - y| := by rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
    have k2 : |db| ≤ |w.b1| * |x' - x| + |w.b2| * |y' - y| := by rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
    have k3 : al * |da| + be * |db| ≤ c1 * |x' - x| + c2 * |y' - y| := by
      have := mul_le_mul_of_nonneg_left k1 hal
      have := mul_le_mul_of_nonneg_left k2 hbe
      simp only [c1, c2]; linarith
    refine k3.trans ?_
    rw [← sqrt_sq heps, ← sqrt_mul (sq_nonneg _)]
    refine le_sqrt_of_sq_le ?_
    have k4 : (c1 * |x' - x| + c2 * |y' - y|) ^ 2 ≤ (c1 ^ 2 + c2 ^ 2) * ((x' - x) ^ 2 + (y' - y) ^ 2) := by
      rw [← sq_abs (x' - x), ← sq_abs (y' - y)]; nlinarith [sq_nonneg (c1 * |y' - y| - c2 * |x' - x|)]
    exact k4.trans (mul_le_mul_of_nonneg_right size (by positivity))
  have on : ∀ z ∈ Icc (0:ℝ) 1, (s, w.A s x y + z * da, w.B s x y + z * db) ∈ w.region u v r := fun z hz => by
    refine ⟨s, hs, x + z * (x' - x), y + z * (y' - y), ?_, by simp only [Frame.A, Frame.B, hda, hdb, Prod.mk.injEq]; exact ⟨trivial, by ring, by ring⟩⟩
    have e : r ^ 2 - ((x + z * (x' - x)) ^ 2 + (y + z * (y' - y)) ^ 2) = (1 - z) * (r ^ 2 - (x ^ 2 + y ^ 2)) + z * (r ^ 2 - (x' ^ 2 + y' ^ 2)) + z * (1 - z) * ((x' - x) ^ 2 +
        (y' - y) ^ 2) := by ring
    have a1 := mul_nonneg (sub_nonneg.mpr hz.2) (sub_nonneg.mpr h1)
    have a2 := mul_nonneg hz.1 (sub_nonneg.mpr h2)
    have a3 : 0 ≤ z * (1 - z) * ((x' - x) ^ 2 + (y' - y) ^ 2) := mul_nonneg (mul_nonneg hz.1 (sub_nonneg.mpr hz.2)) (by positivity)
    linarith
  have d : ∀ z ∈ Icc (0:ℝ) 1, ∃ g, HasDerivAt f g z ∧ |g| ≤ al * |da| + be * |db| := fun z hz => by
    obtain ⟨g, d, k⟩ := h.2.1 _ _ _ (on z hz) da db
    refine ⟨g, ?_, k⟩
    have m : HasDerivAt (fun y : ℝ => y - z) 1 z := (hasDerivAt_id z).sub_const z
    have := HasDerivAt.comp_sub_const (f := fun r => X s (w.A s x y + z * da + r * da) (w.B s x y + z * db + r * db)) z z (by rw [sub_self]; exact d)
    refine this.congr_of_eventuallyEq (Eventually.of_forall fun y => ?_)
    rw [hf]; simp only; congr 1 <;> ring
  choose! g d k using d
  have T := (convex_Icc (0:ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (fun z hz => (d z hz).hasDerivWithinAt) k (left_mem_Icc.mpr zero_le_one)
      (right_mem_Icc.mpr zero_le_one)
  rw [Real.norm_eq_abs, sub_zero, norm_one, mul_one] at T
  have e0 : f 0 = X s (w.A s x y) (w.B s x y) := by rw [hf]; simp
  have e1 : f 1 = X s (w.A s x' y') (w.B s x' y') := by rw [hf]; simp only [Frame.A, Frame.B, hda, hdb]; congr 1 <;> ring
  rw [← e0, ← e1]
  exact ((le_abs_self _).trans T).trans bound

/-- **Along the line.** -/
lemma falls (h : Sloped P X (w.region u v r) al be dn) (hP : P) : FallsAtMost w X u v r (al * |w.ta| + be * |w.tb| + dn) := by
  obtain ⟨h1, -, h3⟩ := h
  obtain ⟨F, h3⟩ := h3 hP
  have on : ∀ {x y : ℝ}, x ^ 2 + y ^ 2 ≤ r ^ 2 → ∀ {s : ℝ}, s ∈ Icc u v → (s, w.A s x y, w.B s x y) ∈ w.region u v r := fun {x y} h {s} hs => ⟨s, hs, x, y, h, rfl⟩
  refine FallsAtMost.of_slope F (fun x y hxy s hs => ?_) fun x y hxy s hs hF => ?_
  · have k := h1 _ (on hxy hs)
    refine (ContinuousAt.comp (g := fun q : ℝ × ℝ × ℝ => X q.1 q.2.1 q.2.2) (f := fun s : ℝ => (s, w.A s x y, w.B s x y)) k ?_).continuousWithinAt
    unfold Frame.A Frame.B; fun_prop
  · obtain ⟨g, d, k⟩ := h3 _ _ _ (on hxy ⟨hs.1.le, hs.2.le⟩) hF w.ta w.tb
    refine ⟨g, ?_, k⟩
    have := HasDerivAt.comp_sub_const (f := fun r => X (s + r) (w.A s x y + r * w.ta) (w.B s x y + r * w.tb)) s s (by rw [sub_self]; exact d)
    refine this.congr_of_eventuallyEq (Eventually.of_forall fun y => ?_)
    simp only [Frame.A, Frame.B]; congr 1 <;> ring

/-- And from above, by what minus the part can fall. -/
lemma rises {up : ℝ} (h : Sloped P (fun s a b => -X s a b) (w.region u v r) al be up) (hP : P) : RisesAtMost w X u v r (al * |w.ta| + be * |w.tb| + up) :=
    fun x y hxy s hs s' hs' hss => by
  have := h.falls hP x y hxy s hs s' hs' hss
  linarith

end Sloped

/-! ## The numbers of the passed ages on a cell -/

/-- The numbers that are worked out for the ages that the offset passes on a cell: `A`, the most that `a` is; the range of `b`; that of `c` (`1 / s` in the far chart, 1 in the
near one). By the age `p` that is passed: the most `W p` that the time to it is, and `sp p`, at least `w` times the size of the
slope of its `y`. By the later age `q` of an interval: the least `V q` that the hazard up to it is, and the most `Yq q` and `Y1 q` that the sizes of its `y` and of the slope of
that are. -/
structure LeftNumbers where
  A : ℝ
  b0 : ℝ
  b1 : ℝ
  c0 : ℝ
  c1 : ℝ
  W : ℝ → ℝ
  sp : ℝ → ℝ
  V : ℝ → ℝ
  Yq : ℝ → ℝ
  Y1 : ℝ → ℝ

namespace LeftNumbers

variable (N : LeftNumbers)

/-- `p = b0 c0` of Theorem 9, the least that the shape is; `H(Z)`; and the most that `|y|` counts beside it. -/
def k : ℝ := N.b0 * N.c0
noncomputable def H (p : ℝ) : ℝ := passTop N.A N.k (N.W p)
noncomputable def Y (p : ℝ) : ℝ := passAge N.c1 N.k (N.W p)
/-- For an interval, `k_D H(Z)` at most. -/
noncomputable def HK (p q : ℝ) : ℝ := 1 / (1 - exp (-(N.V q - N.H p))) * N.H p

/-- The unit is known to have failed between the ages `p` and `q`: it was found so, or it entered at `p` and was found failed by `q`. -/
def _root_.Surpyval.OffsetRow.Pair (row : OffsetRow) (p q : ℝ) : Prop := row.seen = .failedBetween p q ∨ (row.seen = .failedBy q ∧ row.l = p)

open Classical in
/-- `x` where the age `p` is left out (not `on`) and the offset has not passed it at the start `s0` of the cell, and 0 else. -/
noncomputable def _root_.Surpyval.PassChart.left {x1 : ℝ} (C : PassChart x1) (s0 : ℝ) (on : ℝ → Prop) (p x : ℝ) : ℝ := if on (p - x1) ∨ C.w s0 p ≤ 0 then 0 else x

/-- `e` of a row's entry, where that is left out and not passed at the start of the cell. -/
noncomputable def _root_.Surpyval.OffsetRow.ofEntry {x1 : ℝ} (C : PassChart x1) (s0 : ℝ) (on : ℝ → Prop) (e : ℝ → ℝ) (row : OffsetRow) : ℝ :=
  match row.l with
  | ⊥ => 0
  | (p : ℝ) => C.left s0 on p (e p)

/-- The same of the rest of a row: `f` of the age of a running unit, `g` of the two ages of an interval. -/
noncomputable def _root_.Surpyval.OffsetRow.ofSeen {x1 : ℝ} (C : PassChart x1) (s0 : ℝ) (on : ℝ → Prop) (f : ℝ → ℝ) (g : ℝ → ℝ → ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt _ => 0
  | .running p => C.left s0 on p (f p)
  | .failedBy q =>
    match row.l with
    | ⊥ => 0
    | (p : ℝ) => C.left s0 on p (g p q)
  | .failedBetween p q => C.left s0 on p (g p q)

/-- The two, as often as the row counts. -/
noncomputable def _root_.Surpyval.OffsetRow.leftSum {x1 : ℝ} (C : PassChart x1) (s0 : ℝ) (on : ℝ → Prop) (e f : ℝ → ℝ) (g : ℝ → ℝ → ℝ) (row : OffsetRow) : ℝ :=
  row.n * row.ofEntry C s0 on e + row.n * row.ofSeen C s0 on f g

variable {x1 : ℝ} (C : PassChart x1) (s0 : ℝ) (on : ℝ → Prop) (rows : List OffsetRow)

/-- The most that the slope of all of them in `a` is; that in `b`; what the later ages of intervals add along the line; and what the offset's own coming adds, upwards by running
units and intervals and downwards by entries. -/
noncomputable def al : ℝ := (rows.map (OffsetRow.leftSum C s0 on N.H N.H N.HK)).sum
noncomputable def be : ℝ := (rows.map (OffsetRow.leftSum C s0 on (fun p => N.H p * N.Y p) (fun p => N.H p * N.Y p) fun p q => N.HK p q * (N.Y p + N.Yq q))).sum
noncomputable def more : ℝ := (rows.map (OffsetRow.leftSum C s0 on (fun _ => 0) (fun _ => 0) fun p q => N.HK p q * (N.b1 * N.Y1 q))).sum
noncomputable def rise : ℝ := (rows.map (OffsetRow.leftSum C s0 on (fun _ => 0) (fun p => N.H p * N.b1 * N.sp p / N.W p) fun p q => N.HK p q * N.b1 * N.sp p / N.W p)).sum
noncomputable def fall : ℝ := (rows.map (OffsetRow.leftSum C s0 on (fun p => N.H p * N.b1 * N.sp p / N.W p) (fun _ => 0) fun _ _ => 0)).sum

/-- What the numbers have to be at the points `K` of a cell that starts at `s0`. -/
structure Right (K : Set (ℝ × ℝ × ℝ)) : Prop where
  later_on : ∀ d, 0 ≤ d → on d
  start : s0 ∈ C.dom
  k_pos : 0 < N.b0 * N.c0
  c1_nonneg : 0 ≤ N.c1
  b1_nonneg : 0 ≤ N.b1
  inside : ∀ s a b, (s, a, b) ∈ K → s ∈ C.dom ∧ s0 ≤ s ∧ 0 < b
  W_pos : ∀ p, p < x1 → 0 < C.w s0 p → 0 < N.W p ∧ 0 ≤ N.sp p
  close : ∀ p, p < x1 → ∀ s a b, (s, a, b) ∈ K → 0 < C.w s p → C.Close p s a b N.A N.b0 N.b1 N.c0 N.c1 (N.W p) (N.sp p)
  later : ∀ row ∈ rows, ∀ p q, row.Pair p q → ¬on (p - x1) → 0 < C.w s0 p → N.H p < N.V q ∧
    ∀ s a b, (s, a, b) ∈ K → N.V q ≤ C.cum s a b q ∧ |C.y s q| ≤ N.Yq q ∧ |deriv (fun s => C.y s q) s| ≤ N.Y1 q

section Items

variable {N C s0 on rows} {K : Set (ℝ × ℝ × ℝ)} (R : N.Right C s0 on rows K) {p : ℝ} (hp : p < x1)
include R hp

omit R in
/-- The offset is at an age at one place of the chart at most. -/
lemma one_place : ∃ F : Finset ℝ, ∀ s ∈ C.dom, C.w s p = 0 → s ∈ F := by
  by_cases h : ∃ s ∈ C.dom, C.w s p = 0
  · obtain ⟨s, hs, e⟩ := h
    refine ⟨{s}, fun s' hs' e' => Finset.mem_singleton.mpr ?_⟩
    exact (C.anti p hp).injOn hs' hs (by show C.w s' p = C.w s p; rw [e, e'])
  · push Not at h
    exact ⟨∅, fun s hs e => absurd e (h s hs)⟩

/-- A running unit whose age is passed on the cell: Theorem 9. -/
lemma run_sloped (h0 : 0 < C.w s0 p) : Sloped True (fun s a b => -C.cum s a b p) K (N.H p) (N.H p * N.Y p) 0 ∧
    Sloped (1 ≤ N.k) (fun s a b => C.cum s a b p) K (N.H p) (N.H p * N.Y p) (N.H p * N.b1 * N.sp p / N.W p) := by
  obtain ⟨W0, sp0⟩ := R.W_pos p hp h0
  have key : ∀ s a b, (s, a, b) ∈ K → ∀ da db δ : ℝ, δ = 0 ∨ C.w s p ≠ 0 → ∃ g r, HasDerivAt (fun r => -C.cum (s + r * δ) (a + r * da) (b + r * db) p) (g + δ * r) 0 ∧
      |g| ≤ N.H p * (|da| + |db| * N.Y p) ∧ 0 ≤ r ∧ (1 ≤ N.k → r ≤ N.H p * N.b1 * N.sp p / N.W p) := fun s a b hq =>
    (C.running_any (R.inside s a b hq).1 W0 R.k_pos R.c1_nonneg R.b1_nonneg sp0 fun hw => R.close p hp s a b hq hw).2
  have cont : ∀ q ∈ K, ContinuousAt (fun q : ℝ × ℝ × ℝ => C.cum q.1 q.2.1 q.2.2 p) q := fun ⟨s, a, b⟩ hq => by
    obtain ⟨h1, -, h2⟩ := R.inside s a b hq; exact C.cum_continuous h1 h2 p
  obtain ⟨F, hF⟩ := one_place (C := C) hp
  refine ⟨⟨fun q hq => (cont q hq).neg, fun s a b hq da db => ?_, fun _ => ⟨F, fun s a b hq h da db => ?_⟩⟩, ⟨cont, fun s a b hq da db => ?_, fun k1 => ⟨F,
      fun s a b hq h da db => ?_⟩⟩⟩
  · obtain ⟨g, r, d, k, -, -⟩ := key s a b hq da db 0 (.inl rfl)
    simp only [mul_zero, add_zero, zero_mul] at d
    exact ⟨g, d, k.trans (le_of_eq (by ring))⟩
  · obtain ⟨g, r, d, k, r0, -⟩ := key s a b hq da db 1 (.inr fun e => h (hF s (R.inside s a b hq).1 e))
    simp only [mul_one, one_mul] at d
    exact ⟨_, d, by linarith [neg_le_of_abs_le k]⟩
  · obtain ⟨g, r, d, k, -, -⟩ := key s a b hq da db 0 (.inl rfl)
    simp only [mul_zero, add_zero, zero_mul] at d
    have d' := d.neg
    simp only [Pi.neg_def, neg_neg] at d'
    exact ⟨-g, d', by rw [abs_neg]; exact k.trans (le_of_eq (by ring))⟩
  · obtain ⟨g, r, d, k, r0, r1⟩ := key s a b hq da db 1 (.inr fun e => h (hF s (R.inside s a b hq).1 e))
    simp only [mul_one, one_mul] at d
    have d' := d.neg
    simp only [Pi.neg_def, neg_neg] at d'
    exact ⟨_, d', by linarith [le_of_abs_le k, r1 k1]⟩

/-- An interval whose start is passed on the cell: Theorem 9a. -/
lemma pair_sloped (H0 : OffsetData rows x1) (h0 : 0 < C.w s0 p) {row : OffsetRow} (hrow : row ∈ rows) {q : ℝ} (e : row.Pair p q) (hon : ¬on (p - x1)) :
    Sloped True (fun s a b => pairPart (C.cum s a b p) (C.cum s a b q)) K (N.HK p q) (N.HK p q * (N.Y p + N.Yq q)) (N.HK p q * (N.b1 * N.Y1 q)) ∧
    Sloped (1 ≤ N.k) (fun s a b => -pairPart (C.cum s a b p) (C.cum s a b q)) K (N.HK p q) (N.HK p q * (N.Y p + N.Yq q))
        (N.HK p q * (N.b1 * N.Y1 q) + N.HK p q * N.b1 * N.sp p / N.W p) := by
  obtain ⟨W0, sp0⟩ := R.W_pos p hp h0
  obtain ⟨gap, lat⟩ := R.later row hrow p q e hon h0
  have leg := (H0.legal row hrow).2
  have fst := H0.first row hrow
  unfold OffsetRow.knownBy at fst
  have hpq : p < q := by
    rcases e with e | ⟨e, e'⟩
    · rw [e] at leg; exact leg.2.1
    · rw [e, e'] at leg; exact WithBot.coe_lt_coe.mp leg.1
  have hq1 : x1 ≤ q := by rcases e with e | ⟨e, -⟩ <;> rw [e] at fst <;> exact WithTop.coe_le_coe.mp fst
  have key : ∀ s a b, (s, a, b) ∈ K → ∀ da db δ : ℝ, δ = 0 ∨ C.w s p ≠ 0 → ∃ g r,
      HasDerivAt (fun r => pairPart (C.cum (s + r * δ) (a + r * da) (b + r * db) p) (C.cum (s + r * δ) (a + r * da) (b + r * db) q)) (g + δ * r) 0 ∧
      |g| ≤ N.HK p q * (|da| + |db| * (N.Y p + N.Yq q) + |δ| * (N.b1 * N.Y1 q)) ∧ 0 ≤ r ∧ (1 ≤ N.k → r ≤ N.HK p q * N.b1 * N.sp p / N.W p) := fun s a b hq da db δ hδ => by
    obtain ⟨l1, l2, l3⟩ := lat s a b hq
    have := C.pair_any (R.inside s a b hq).1 W0 R.k_pos R.c1_nonneg R.b1_nonneg sp0 (fun hw => R.close p hp s a b hq hw) hpq l1 gap l2 l3 da db δ hδ
    have e1 : 1 + gapRate (N.V q - passTop N.A (N.b0 * N.c0) (N.W p)) = 1 / (1 - exp (-(N.V q - passTop N.A (N.b0 * N.c0) (N.W p)))) := gapRate_succ (sub_pos.mpr gap)
    rw [e1] at this
    exact this
  have cont : ∀ q' ∈ K, ContinuousAt (fun z : ℝ × ℝ × ℝ => pairPart (C.cum z.1 z.2.1 z.2.2 p) (C.cum z.1 z.2.1 z.2.2 q)) q' := fun ⟨s, a, b⟩ hq => by
    obtain ⟨h1, -, h2⟩ := R.inside s a b hq; exact C.pair_continuous h1 h2 hpq hq1
  obtain ⟨F, hF⟩ := one_place (C := C) hp
  refine ⟨⟨cont, fun s a b hq da db => ?_, fun _ => ⟨F, fun s a b hq h da db => ?_⟩⟩, ⟨fun q hq => (cont q hq).neg, fun s a b hq da db => ?_, fun k1 => ⟨F,
      fun s a b hq h da db => ?_⟩⟩⟩
  · obtain ⟨g, r, d, k, -, -⟩ := key s a b hq da db 0 (.inl rfl)
    simp only [mul_zero, add_zero, zero_mul, abs_zero] at d k
    exact ⟨g, d, k.trans (le_of_eq (by ring))⟩
  · obtain ⟨g, r, d, k, r0, -⟩ := key s a b hq da db 1 (.inr fun e => h (hF s (R.inside s a b hq).1 e))
    simp only [mul_one, one_mul, abs_one] at d k
    exact ⟨_, d, by linarith [neg_le_of_abs_le k]⟩
  · obtain ⟨g, r, d, k, -, -⟩ := key s a b hq da db 0 (.inl rfl)
    simp only [mul_zero, add_zero, zero_mul, abs_zero] at d k
    exact ⟨-g, d.neg, by rw [abs_neg]; exact k.trans (le_of_eq (by ring))⟩
  · obtain ⟨g, r, d, k, r0, r1⟩ := key s a b hq da db 1 (.inr fun e => h (hF s (R.inside s a b hq).1 e))
    simp only [mul_one, one_mul, abs_one] at d k
    exact ⟨_, d.neg, by linarith [le_of_abs_le k, r1 k1]⟩

omit R in
/-- What is 0 once an age is passed adds nothing on a cell at the start of which it is. -/
lemma gone_sloped {P : Prop} {X : ℝ → ℝ → ℝ → ℝ} (inside : ∀ s a b, (s, a, b) ∈ K → s ∈ C.dom ∧ s0 ≤ s ∧ 0 < b) (hs0 : s0 ∈ C.dom) (h0 : C.w s0 p ≤ 0) (X0 : ∀ s a b, C.w s p ≤
    0 → X s a b = 0)
    (cont : ∀ q ∈ K, ContinuousAt (fun q : ℝ × ℝ × ℝ => X q.1 q.2.1 q.2.2) q) : Sloped P X K 0 0 0 := by
  obtain ⟨F, hF⟩ := one_place (C := C) hp
  have low : ∀ s a b, (s, a, b) ∈ K → C.w s p ≤ 0 := fun s a b hq => ((C.anti p hp).antitoneOn hs0 (inside s a b hq).1 (inside s a b hq).2.1).trans h0
  refine ⟨cont, fun s a b hq da db => ⟨0, ?_, by simp⟩, fun _ => ⟨F, fun s a b hq h da db => ⟨0, ?_, by simp⟩⟩⟩
  · exact (hasDerivAt_const (0:ℝ) (0:ℝ)).congr_of_eventuallyEq (Eventually.of_forall fun r => X0 s _ _ (low s a b hq))
  · refine (hasDerivAt_const (0:ℝ) (0:ℝ)).congr_of_eventuallyEq ?_
    have hs := (inside s a b hq).1
    have lt : C.w s p < 0 := lt_of_le_of_ne (low s a b hq) fun e => h (hF s hs e)
    filter_upwards [(C.w_path (t := p) hs 1).eventually (gt_mem_nhds lt)] with r hr
    rw [mul_one] at hr
    exact X0 _ _ _ hr.le

end Items

section Rows

variable {N C s0 on rows} {K : Set (ℝ × ℝ × ℝ)} (R : N.Right C s0 on rows K)
include R

omit R in
lemma left_on {p : ℝ} (h : on (p - x1) ∨ C.w s0 p ≤ 0) (x : ℝ) : C.left s0 on p x = 0 := by unfold PassChart.left; exact ite_eq_left h
omit R in
lemma left_off {p : ℝ} (h1 : ¬on (p - x1)) (h2 : 0 < C.w s0 p) (x : ℝ) : C.left s0 on p x = x := by
  unfold PassChart.left; exact ite_eq_right fun h => h.elim h1 (not_le.mpr h2)

lemma early {p : ℝ} (h : ¬on (p - x1)) : p < x1 := lt_of_not_ge fun k => h (R.later_on _ (sub_nonneg.mpr k))

variable [DecidablePred on]

/-- One age of an entry (`cum`) or a running unit (minus it). -/
lemma age_left (p : ℝ) : Sloped True (fun s a b => if on (p - x1) then 0 else -C.cum s a b p) K (C.left s0 on p (N.H p)) (C.left s0 on p (N.H p * N.Y p)) 0 ∧
    Sloped (1 ≤ N.k ∨ on (p - x1) ∨ C.w s0 p ≤ 0) (fun s a b => if on (p - x1) then 0 else C.cum s a b p) K (C.left s0 on p (N.H p)) (C.left s0 on p (N.H p * N.Y p))
        (C.left s0 on p (N.H p * N.b1 * N.sp p / N.W p)) := by
  by_cases h : on (p - x1)
  · simp only [h, ite_true, left_on (.inl h : on (p - x1) ∨ C.w s0 p ≤ 0)]
    exact ⟨Sloped.zero, Sloped.zero⟩
  · simp only [h, ite_false, false_or]
    have hp := early R h
    rcases le_or_gt (C.w s0 p) 0 with h0 | h0
    · simp only [left_on (.inr h0 : on (p - x1) ∨ C.w s0 p ≤ 0)]
      have cont : ∀ q ∈ K, ContinuousAt (fun q : ℝ × ℝ × ℝ => C.cum q.1 q.2.1 q.2.2 p) q := fun ⟨s, a, b⟩ hq => by
        obtain ⟨h1, -, h2⟩ := R.inside s a b hq; exact C.cum_continuous h1 h2 p
      exact ⟨gone_sloped hp R.inside R.start h0 (fun s a b h => by rw [C.cum_passed h, neg_zero]) fun q hq => (cont q hq).neg, gone_sloped hp R.inside R.start h0 (fun s a b h => C.cum_passed h) cont⟩
    · simp only [left_off h h0]
      exact ⟨(run_sloped R hp h0).1, (run_sloped R hp h0).2.mono fun k => k.elim id fun k => absurd k (not_le.mpr h0)⟩

/-- The start of an interval. -/
lemma pair_left (H0 : OffsetData rows x1) {row : OffsetRow} (hrow : row ∈ rows) {p q : ℝ} (e : row.Pair p q) :
    Sloped True (fun s a b => if on (p - x1) then 0 else pairPart (C.cum s a b p) (C.cum s a b q)) K (C.left s0 on p (N.HK p q)) (C.left s0 on p (N.HK p q * (N.Y p + N.Yq q)))
        (C.left s0 on p (N.HK p q * (N.b1 * N.Y1 q))) ∧
    Sloped (1 ≤ N.k ∨ on (p - x1) ∨ C.w s0 p ≤ 0) (fun s a b => if on (p - x1) then 0 else -pairPart (C.cum s a b p) (C.cum s a b q)) K (C.left s0 on p (N.HK p q))
        (C.left s0 on p (N.HK p q * (N.Y p + N.Yq q)))
      (C.left s0 on p (N.HK p q * (N.b1 * N.Y1 q)) + C.left s0 on p (N.HK p q * N.b1 * N.sp p / N.W p)) := by
  by_cases h : on (p - x1)
  · simp only [h, ite_true, left_on (.inl h : on (p - x1) ∨ C.w s0 p ≤ 0), add_zero]
    exact ⟨Sloped.zero, Sloped.zero⟩
  · simp only [h, ite_false, false_or]
    have hp := early R h
    rcases le_or_gt (C.w s0 p) 0 with h0 | h0
    · simp only [left_on (.inr h0 : on (p - x1) ∨ C.w s0 p ≤ 0), add_zero]
      have leg := (H0.legal row hrow).2
      have fst := H0.first row hrow
      unfold OffsetRow.knownBy at fst
      have hpq : p < q := by
        rcases e with e | ⟨e, e'⟩
        · rw [e] at leg; exact leg.2.1
        · rw [e, e'] at leg; exact WithBot.coe_lt_coe.mp leg.1
      have hq1 : x1 ≤ q := by rcases e with e | ⟨e, -⟩ <;> rw [e] at fst <;> exact WithTop.coe_le_coe.mp fst
      have cont : ∀ q' ∈ K, ContinuousAt (fun z : ℝ × ℝ × ℝ => pairPart (C.cum z.1 z.2.1 z.2.2 p) (C.cum z.1 z.2.1 z.2.2 q)) q' := fun ⟨s, a, b⟩ hq => by
        obtain ⟨h1, -, h2⟩ := R.inside s a b hq; exact C.pair_continuous h1 h2 hpq hq1
      exact ⟨gone_sloped hp R.inside R.start h0 (fun s a b h => by rw [C.cum_passed h, pairPart_zero]) cont,
        gone_sloped hp R.inside R.start h0 (fun s a b h => by rw [C.cum_passed h, pairPart_zero, neg_zero]) fun q hq => (cont q hq).neg⟩
    · simp only [left_off h h0]
      exact ⟨(pair_sloped R hp H0 h0 hrow e h).1, (pair_sloped R hp H0 h0 hrow e h).2.mono fun k => k.elim id fun k => absurd k (not_le.mpr h0)⟩

/-- What a row adds beside its entry, where an age is left out, for each unit that it counts. -/
noncomputable def _root_.Surpyval.OffsetRow.leftSeen (H : ℝ → ℝ) (x1 : ℝ) (on : ℝ → Prop) [DecidablePred on] (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt _ => 0
  | .running p => if on (p - x1) then 0 else -H p
  | .failedBy q =>
    match row.l with
    | ⊥ => 0
    | (p : ℝ) => if on (p - x1) then 0 else pairPart (H p) (H q)
  | .failedBetween p q => if on (p - x1) then 0 else pairPart (H p) (H q)

omit R in
lemma _root_.Surpyval.OffsetRow.leftOut_is (H : ℝ → ℝ) (row : OffsetRow) : row.leftOut H x1 on = row.n * leftOutEntry H x1 on row.l + row.n * row.leftSeen H x1 on := by
  obtain ⟨seen, l, r, n⟩ := row
  unfold OffsetRow.leftOut OffsetRow.leftSeen pairPart
  congr 1
  rcases seen with x | x | x | ⟨u, v⟩ <;> rcases l with _ | p <;> simp only [mul_zero] <;> (split_ifs <;> simp)

/-- A row: its entry falls and the rest rises as the offset comes in. -/
lemma row_left (H0 : OffsetData rows x1) {row : OffsetRow} (hrow : row ∈ rows) :
    (Sloped (1 ≤ N.k ∨ ∀ p : ℝ, row.l = p → on (p - x1) ∨ C.w s0 p ≤ 0) (fun s a b => row.leftOut (C.cum s a b) x1 on) K (row.leftSum C s0 on N.H N.H N.HK)
        (row.leftSum C s0 on (fun p => N.H p * N.Y p) (fun p => N.H p * N.Y p) fun p q => N.HK p q * (N.Y p + N.Yq q))
        (row.leftSum C s0 on (fun _ => 0) (fun _ => 0) (fun p q => N.HK p q * (N.b1 * N.Y1 q)) + row.leftSum C s0 on (fun p => N.H p * N.b1 * N.sp p / N.W p)
            (fun _ => 0) fun _ _ => 0)) ∧
    (Sloped (1 ≤ N.k ∨ ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → on (p - x1) ∨ C.w s0 p ≤ 0)
        (fun s a b => -row.leftOut (C.cum s a b) x1 on) K (row.leftSum C s0 on N.H N.H N.HK) (row.leftSum C s0 on (fun p => N.H p * N.Y p)
        (fun p => N.H p * N.Y p) fun p q => N.HK p q * (N.Y p + N.Yq q))
        (row.leftSum C s0 on (fun _ => 0) (fun _ => 0) (fun p q => N.HK p q * (N.b1 * N.Y1 q)) + row.leftSum C s0 on (fun _ => 0)
            (fun p => N.H p * N.b1 * N.sp p / N.W p) fun p q => N.HK p q * N.b1 * N.sp p / N.W p)) := by
  have hn := (H0.legal row hrow).1.le
  have zero : ∀ p : ℝ, C.left s0 on p 0 = 0 := fun p => by unfold PassChart.left; split_ifs <;> rfl
  have nothing : ∀ {P : Prop} {c : ℝ}, c = 0 → Sloped P (fun _ _ _ => c) K 0 0 0 := fun h => by rw [h]; exact Sloped.zero
  have neg_if : ∀ (P : Prop) [Decidable P] (x : ℝ), (if P then 0 else -x) = -(if P then 0 else x) := fun P _ x => by split_ifs <;> simp
  have entry0 : row.ofEntry C s0 on (fun _ => 0) = 0 := by unfold OffsetRow.ofEntry; split <;> first | rfl | exact zero _
  have seen0 : row.ofSeen C s0 on (fun _ => 0) (fun _ _ => 0) = 0 := by unfold OffsetRow.ofSeen; split <;> first | rfl | exact zero _ | (split <;> first | rfl | exact zero _)
  -- the entry
  obtain ⟨E1, E2⟩ : (Sloped (1 ≤ N.k ∨ ∀ p : ℝ, row.l = p → on (p - x1) ∨ C.w s0 p ≤ 0) (fun s a b => leftOutEntry (C.cum s a b) x1 on row.l) K (row.ofEntry C s0 on N.H)
      (row.ofEntry C s0 on fun p => N.H p * N.Y p) (row.ofEntry C s0 on fun p => N.H p * N.b1 * N.sp p / N.W p)) ∧
      Sloped True (fun s a b => -leftOutEntry (C.cum s a b) x1 on row.l) K (row.ofEntry C s0 on N.H) (row.ofEntry C s0 on fun p => N.H p * N.Y p) 0 := by
    unfold OffsetRow.ofEntry
    rcases row.l with _ | p
    · exact ⟨Sloped.zero, nothing neg_zero⟩
    · obtain ⟨k1, k2⟩ := age_left R p
      exact ⟨k2.mono fun h => h.imp_right fun h => h p rfl, k1.congr fun s a b => neg_if _ _⟩
  -- the rest
  obtain ⟨S1, S2⟩ : Sloped True (fun s a b => row.leftSeen (C.cum s a b) x1 on) K (row.ofSeen C s0 on N.H N.HK)
      (row.ofSeen C s0 on (fun p => N.H p * N.Y p) fun p q => N.HK p q * (N.Y p + N.Yq q))
        (row.ofSeen C s0 on (fun _ => 0) fun p q => N.HK p q * (N.b1 * N.Y1 q)) ∧
      (Sloped (1 ≤ N.k ∨ ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → on (p - x1) ∨ C.w s0 p ≤ 0)
          (fun s a b => -row.leftSeen (C.cum s a b) x1 on) K (row.ofSeen C s0 on N.H N.HK) (row.ofSeen C s0 on (fun p => N.H p * N.Y p) fun p q => N.HK p q * (N.Y p + N.Yq q))
          (row.ofSeen C s0 on (fun _ => 0) (fun p q => N.HK p q * (N.b1 * N.Y1 q)) +
              row.ofSeen C s0 on (fun p => N.H p * N.b1 * N.sp p / N.W p) fun p q => N.HK p q * N.b1 * N.sp p / N.W p)) := by
    obtain ⟨seen, l, r, n⟩ := row
    unfold OffsetRow.leftSeen OffsetRow.ofSeen
    rcases seen with x | p | q | ⟨p, q⟩
    · exact ⟨nothing rfl, by simpa using Sloped.zero (K := K)⟩
    · obtain ⟨k1, k2⟩ := age_left R p
      refine ⟨by simpa only [zero] using k1, ?_⟩
      simp only [zero, zero_add]
      refine (k2.mono fun h => h.imp_right fun h => h p (.inl rfl)).congr fun s a b => ?_
      split_ifs <;> simp
    · rcases l with _ | p
      · exact ⟨nothing rfl, by simpa using Sloped.zero (K := K)⟩
      · have e : OffsetRow.Pair ⟨.failedBy q, some p, r, n⟩ p q := .inr ⟨rfl, rfl⟩
        obtain ⟨k1, k2⟩ := pair_left R H0 hrow e
        exact ⟨k1, (k2.mono fun h => h.imp_right fun h => h p (.inr ⟨q, e⟩)).congr fun s a b => neg_if _ _⟩
    · have e : OffsetRow.Pair ⟨.failedBetween p q, l, r, n⟩ p q := .inl rfl
      obtain ⟨k1, k2⟩ := pair_left R H0 hrow e
      exact ⟨k1, (k2.mono fun h => h.imp_right fun h => h p (.inr ⟨q, e⟩)).congr fun s a b => neg_if _ _⟩
  unfold OffsetRow.leftSum
  simp only [entry0, seen0, mul_zero, zero_add, add_zero]
  constructor
  · have k := (E1.mul hn).add ((S1.mul hn).mono fun _ => trivial)
    rw [add_comm (row.n * row.ofEntry C s0 on fun p => N.H p * N.b1 * N.sp p / N.W p)] at k
    exact k.congr fun s a b => (OffsetRow.leftOut_is _ _).symm
  · have k := ((E2.mul hn).mono fun _ => trivial).add (S2.mul hn)
    rw [mul_zero, zero_add, mul_add] at k
    exact k.congr fun s a b => by rw [OffsetRow.leftOut_is]; ring

/-- All rows together: what they change is at most `al |da| + be |db|` for a step in `(a, b)`, and as the offset comes in by 1 they fall by at most `more + fall` beside, and rise
by at most `more + rise`. -/
theorem all_left (H0 : OffsetData rows x1) :
    Sloped (1 ≤ N.k ∨ ∀ row ∈ rows, ∀ p : ℝ, row.l = p → on (p - x1) ∨ C.w s0 p ≤ 0)
      (fun s a b => (rows.map (OffsetRow.leftOut (C.cum s a b) x1 on)).sum) K (N.al C s0 on rows) (N.be C s0 on rows) (N.more C s0 on rows + N.fall C s0 on rows) ∧
    Sloped (1 ≤ N.k ∨ ∀ row ∈ rows, ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → on (p - x1) ∨ C.w s0 p ≤ 0)
      (fun s a b => -(rows.map (OffsetRow.leftOut (C.cum s a b) x1 on)).sum) K (N.al C s0 on rows) (N.be C s0 on rows) (N.more C s0 on rows + N.rise C s0 on rows) := by
  constructor
  · have k := Sloped.sum (P := 1 ≤ N.k ∨ ∀ row ∈ rows, ∀ p : ℝ, row.l = p → on (p - x1) ∨ C.w s0 p ≤ 0) (l := rows)
      fun row hrow => (row_left R H0 hrow).1.mono fun h => h.imp_right fun h => h row hrow
    rw [List.sum_map_add] at k
    exact k
  · have k := Sloped.sum (P := 1 ≤ N.k ∨ ∀ row ∈ rows, ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → on (p - x1) ∨ C.w s0 p ≤ 0) (l := rows)
      fun row hrow => (row_left R H0 hrow).2.mono fun h => h.imp_right fun h => h row hrow
    rw [List.sum_map_add] at k
    refine k.congr fun s a b => ?_
    have neg : ∀ l : List OffsetRow, (l.map fun row => -row.leftOut (C.cum s a b) x1 on).sum = -(l.map (OffsetRow.leftOut (C.cum s a b) x1 on)).sum := fun l => by
      induction l with
      | nil => simp
      | cons i l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
    exact neg rows

omit R in
/-- **The three hypotheses of the theorem on a cell** (`passing_best`, `passing_gain`) for the ages that are left out: what they change across the line, for each standard error,
and along it. The first asks for no more than the numbers. The two others ask for `b0 c0 ≥ 1` where an age is passed that
has the offset's own part in them: for the fall an entry, for the rise a running unit or the start of an interval. -/
theorem left_changes {w : Frame} {v r eps : ℝ} (R : N.Right C s0 on rows (w.region s0 v r)) (H0 : OffsetData rows x1) (heps : 0 ≤ eps)
    (size : (|w.a1| * N.al C s0 on rows + |w.b1| * N.be C s0 on rows) ^ 2 + (|w.a2| * N.al C s0 on rows + |w.b2| * N.be C s0 on rows) ^ 2 ≤ eps ^ 2) :
    SmallAcross w (fun s a b => (rows.map (OffsetRow.leftOut (C.cum s a b) x1 on)).sum) s0 v r eps ∧
    ((1 ≤ N.k ∨ ∀ row ∈ rows, ∀ p : ℝ, row.l = p → on (p - x1) ∨ C.w s0 p ≤ 0) →
      FallsAtMost w (fun s a b => (rows.map (OffsetRow.leftOut (C.cum s a b) x1 on)).sum) s0 v r
        (N.al C s0 on rows * |w.ta| + N.be C s0 on rows * |w.tb| + (N.more C s0 on rows + N.fall C s0 on rows))) ∧
    ((1 ≤ N.k ∨ ∀ row ∈ rows, ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → on (p - x1) ∨ C.w s0 p ≤ 0) →
      RisesAtMost w (fun s a b => (rows.map (OffsetRow.leftOut (C.cum s a b) x1 on)).sum) s0 v r
        (N.al C s0 on rows * |w.ta| + N.be C s0 on rows * |w.tb| + (N.more C s0 on rows + N.rise C s0 on rows))) := by
  obtain ⟨k1, k2⟩ := all_left R H0
  exact ⟨k1.small heps size, fun h => k1.falls h, fun h => k2.rises h⟩

end Rows

end LeftNumbers

section Final

variable {rows : List OffsetRow} {x1 A b0 b1 s0 v r eps : ℝ} {V Yq Y1 : ℝ → ℝ} {on : ℝ → Prop} [DecidablePred on] {w : Frame}

/-- The numbers on a cell from `s0` to `v` of the far chart. -/
noncomputable def farLeft (x1 A b0 b1 s0 v : ℝ) (V Yq Y1 : ℝ → ℝ) : LeftNumbers := ⟨A, b0, b1, 1 / v, 1 / s0, fun p => 1 + s0 * (p - x1), fun p => (x1 - p) / s0, V, Yq, Y1⟩

/-- The numbers on a cell from `s0` to `v` of the near chart. -/
noncomputable def nearLeft (x1 A b0 b1 s0 : ℝ) (V Yq Y1 : ℝ → ℝ) : LeftNumbers := ⟨A, b0, b1, 1, 1, fun p => p - x1 + exp (-s0), fun _ => exp (-s0), V, Yq, Y1⟩

/-- **The passed ages in the far chart, on a cell from `s0 > 0` to `v`**, for units still running, late entries, intervals whose start is passed, and units found failed by an age
after a late entry. `on` says which ages before the first failure are kept (each at or after it is), and `leftOut` is what
the others add (`far_split`). With `a ≤ A`, `0 < b0 ≤ b ≤ b1` on the tube of the cell, and for the later age `q` of each such interval `V q ≤` the hazard up to it, more than `H`,
and sizes of its `y` and the slope of that of at most `Yq q` and `Y1 q`. -/
theorem far_left_changes (H0 : OffsetData rows x1) (hs0 : 0 < s0) (hv : s0 ≤ v) (hon : ∀ d, 0 ≤ d → on d) (hb0 : 0 < b0) (hb : b0 ≤ b1) (tube : ∀ s a b, (s, a,
    b) ∈ w.region s0 v r → a ≤ A ∧ b ∈ Icc b0 b1)
    (later : ∀ row ∈ rows, ∀ p q, row.Pair p q → ¬on (p - x1) → 0 < 1 + s0 * (p - x1) → passTop A (b0 * (1 / v)) (1 + s0 * (p - x1)) < V q ∧
      ∀ s a b, (s, a, b) ∈ w.region s0 v r → V q ≤ farCum x1 s a b q ∧ |farAge s (q - x1)| ≤ Yq q ∧ |deriv (fun s => farAge s (q - x1)) s| ≤ Y1 q) (heps : 0 ≤ eps) :
    let N := farLeft x1 A b0 b1 s0 v V Yq Y1
    let C := farPass x1
    (|w.a1| * N.al C s0 on rows + |w.b1| * N.be C s0 on rows) ^ 2 + (|w.a2| * N.al C s0 on rows + |w.b2| * N.be C s0 on rows) ^ 2 ≤ eps ^ 2 →
    SmallAcross w (fun s a b => (rows.map (OffsetRow.leftOut (farCum x1 s a b) x1 on)).sum) s0 v r eps ∧
    ((1 ≤ b0 * (1 / v) ∨ ∀ row ∈ rows, ∀ p : ℝ, row.l = p → on (p - x1) ∨ 1 + s0 * (p - x1) ≤ 0) →
      FallsAtMost w (fun s a b => (rows.map (OffsetRow.leftOut (farCum x1 s a b) x1 on)).sum) s0 v r
        (N.al C s0 on rows * |w.ta| + N.be C s0 on rows * |w.tb| + (N.more C s0 on rows + N.fall C s0 on rows))) ∧
    ((1 ≤ b0 * (1 / v) ∨ ∀ row ∈ rows, ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → on (p - x1) ∨ 1 + s0 * (p - x1) ≤ 0) →
      RisesAtMost w (fun s a b => (rows.map (OffsetRow.leftOut (farCum x1 s a b) x1 on)).sum) s0 v r
        (N.al C s0 on rows * |w.ta| + N.be C s0 on rows * |w.tb| + (N.more C s0 on rows + N.rise C s0 on rows))) := by
  intro N C size
  have v0 := hs0.trans_le hv
  have cell : ∀ {s a b}, (s, a, b) ∈ w.region s0 v r → s ∈ Icc s0 v := by
    rintro s a b ⟨s', hs', x, y, -, e⟩; rw [Prod.mk.injEq] at e; rw [e.1]; exact hs'
  refine LeftNumbers.left_changes (N := N) (C := C) ⟨hon, hs0,
      by show 0 < b0 * (1 / v); positivity, by show 0 ≤ 1 / s0; positivity, hb0.le.trans hb, fun s a b h => ?_, fun p hp hw => ?_, fun p hp s a b h hw => ?_, later⟩ H0 heps size
  · exact ⟨hs0.trans_le (cell h).1, (cell h).1, hb0.trans_le (tube s a b h).2.1⟩
  · exact ⟨hw, div_nonneg (sub_pos.mpr hp).le hs0.le⟩
  · exact far_close hs0 hp (cell h) hw (tube s a b h).1 hb0 (tube s a b h).2

/-- **The passed ages in the near chart, on a cell from `s0 ≥ 0` to `v`**: as `far_left_changes`. -/
theorem near_left_changes (H0 : OffsetData rows x1) (hs0 : 0 ≤ s0) (hon : ∀ d, 0 ≤ d → on d) (hb0 : 0 < b0) (hb : b0 ≤ b1) (tube : ∀ s a b, (s, a, b) ∈ w.region s0 v r → a ≤ A ∧
    b ∈ Icc b0 b1)
    (later : ∀ row ∈ rows, ∀ p q, row.Pair p q → ¬on (p - x1) → 0 < p - x1 + exp (-s0) → passTop A (b0 * 1) (p - x1 + exp (-s0)) < V q ∧
      ∀ s a b, (s, a, b) ∈ w.region s0 v r → V q ≤ nearCum x1 s a b q ∧ |nearAge s (q - x1)| ≤ Yq q ∧ |deriv (fun s => nearAge s (q - x1)) s| ≤ Y1 q) (heps : 0 ≤ eps) :
    let N := nearLeft x1 A b0 b1 s0 V Yq Y1
    let C := nearPass x1
    (|w.a1| * N.al C s0 on rows + |w.b1| * N.be C s0 on rows) ^ 2 + (|w.a2| * N.al C s0 on rows + |w.b2| * N.be C s0 on rows) ^ 2 ≤ eps ^ 2 →
    SmallAcross w (fun s a b => (rows.map (OffsetRow.leftOut (nearCum x1 s a b) x1 on)).sum) s0 v r eps ∧
    ((1 ≤ b0 * 1 ∨ ∀ row ∈ rows, ∀ p : ℝ, row.l = p → on (p - x1) ∨ p - x1 + exp (-s0) ≤ 0) →
      FallsAtMost w (fun s a b => (rows.map (OffsetRow.leftOut (nearCum x1 s a b) x1 on)).sum) s0 v r
        (N.al C s0 on rows * |w.ta| + N.be C s0 on rows * |w.tb| + (N.more C s0 on rows + N.fall C s0 on rows))) ∧
    ((1 ≤ b0 * 1 ∨ ∀ row ∈ rows, ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → on (p - x1) ∨ p - x1 + exp (-s0) ≤ 0) →
      RisesAtMost w (fun s a b => (rows.map (OffsetRow.leftOut (nearCum x1 s a b) x1 on)).sum) s0 v r
        (N.al C s0 on rows * |w.ta| + N.be C s0 on rows * |w.tb| + (N.more C s0 on rows + N.rise C s0 on rows))) := by
  intro N C size
  have cell : ∀ {s a b}, (s, a, b) ∈ w.region s0 v r → s ∈ Icc s0 v := by
    rintro s a b ⟨s', hs', x, y, -, e⟩; rw [Prod.mk.injEq] at e; rw [e.1]; exact hs'
  refine LeftNumbers.left_changes (N := N) (C := C) ⟨hon, mem_univ _,
      by show 0 < b0 * 1; positivity, zero_le_one, hb0.le.trans hb, fun s a b h => ?_, fun p hp hw => ?_, fun p hp s a b h hw => ?_, later⟩ H0 heps size
  · exact ⟨mem_univ _, (cell h).1, hb0.trans_le (tube s a b h).2.1⟩
  · exact ⟨hw, (exp_pos _).le⟩
  · exact near_close hs0 hp (cell h) hw (tube s a b h).1 hb0 (tube s a b h).2

end Final

end Surpyval

#print axioms Surpyval.far_running_passes
#print axioms Surpyval.far_running_rises
#print axioms Surpyval.far_entry_passes
#print axioms Surpyval.far_interval_passes
#print axioms Surpyval.far_interval_ends
#print axioms Surpyval.near_running_passes
#print axioms Surpyval.near_running_rises
#print axioms Surpyval.near_entry_passes
#print axioms Surpyval.near_interval_passes
#print axioms Surpyval.near_interval_ends
#print axioms Surpyval.interval_slopes
#print axioms Surpyval.entry_adds
#print axioms Surpyval.interval_adds
#print axioms Surpyval.far_left_changes
#print axioms Surpyval.near_left_changes
