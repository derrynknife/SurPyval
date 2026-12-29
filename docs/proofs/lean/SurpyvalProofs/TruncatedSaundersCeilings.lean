import SurpyvalProofs.TruncatedGrowingCeilings
import SurpyvalProofs.TruncatedSaundersLimits

/-!
# Beyond the triangles: the BirnbaumSaunders

For **Theorem 18** of `docs/proofs/truncated.rst`. `z = place θ y`, `z' = placeSlope θ y`; the statements are for rows above the place `c = v / u` where `z = 0`, the rest being the mirror image.

* `saunders_far_range`, `saunders_far_known`: at the distance `D` in `z` from the later of `c` and the window's start; `ratio_at_ends`: `z' / D` is highest at an end of a stretch of `c`; `place_scale`: `z` and `z'` grow as `u`;
* `saunders_mode_known`, `saunders_end_known`: a failure that `c` may be at, and one at the end of its window;
* `saunders_corner_range`, `saunders_corner_known`: next to `u = v = 0`, in a shut window; `saunders_corner_open`: in one with an open side.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedSaundersCeilings

open TruncatedDefinitions TruncatedPlanes TruncatedSaunders TruncatedRates TruncatedLimitsRight TruncatedSteepCeilings TruncatedGrowingCeilings

/-! ## The normal law between two places -/

lemma live_steps {z D : ℝ} (hz : 0 ≤ z) (hD : 0 ≤ D) : max (hazN 0 * D) (D ^ 2 / 2) ≤ log (live normal z) - log (live normal (z + D)) := by
  have d : ∀ t, HasDerivAt (fun t => -log (live normal (z + t))) (hazN (z + t)) t := fun t => by
    have k : HasDerivAt (fun t : ℝ => z + t) 1 t := (hasDerivAt_id t).const_add z
    exact (HasDerivAt.comp (h₂ := fun x => -log (live normal x)) (h := fun t : ℝ => z + t) t (deriv_live _) k).congr_deriv (by rw [haz_normal, mul_one])
  have up : ∀ {G g : ℝ → ℝ}, (∀ t, HasDerivAt G (g t) t) → (∀ t, 0 ≤ t → g t ≤ hazN (z + t)) → G D - G 0 ≤ log (live normal z) - log (live normal (z + D)) := fun {G g} h1 h2 => by
    have m : MonotoneOn (fun t => -log (live normal (z + t)) - G t) (Ici 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => ((d x).sub (h1 x)).continuousAt.continuousWithinAt) (fun x _ => ((d x).sub (h1 x)).differentiableAt.differentiableWithinAt) fun x hx => ?_
      rw [((d x).fun_sub (h1 x)).deriv]; linarith [h2 x (interior_subset hx)]
    have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr hD) hD
    simp only [add_zero] at this; linarith
  refine max_le ?_ ?_
  · have := up (G := fun t => hazN 0 * t) (g := fun _ => hazN 0) (fun t => by simpa using (hasDerivAt_id t).const_mul (hazN 0)) fun t ht => hazN_mono.monotone (by linarith)
    simpa using this
  · have := up (G := fun t => t ^ 2 / 2) (g := fun t => t) (fun t => ((hasDerivAt_pow 2 t).div_const 2).congr_deriv (by simp)) fun t ht => (by linarith : t ≤ z + t).trans (lt_hazN _).le
    simpa using this

/-- The normal's chance between two places is at least the length times any density that is not above it there. -/
lemma chance_length {x y K : ℝ} (hxy : x < y) (h : ∀ t ∈ Ioo x y, K ≤ normal.f t) : (y - x) * K ≤ normal.F y - normal.F x := by
  obtain ⟨t, ht, e⟩ := exists_hasDerivAt_eq_slope normal.F normal.f hxy (fun x _ => (normal.deriv x).continuousAt.continuousWithinAt) fun x _ => normal.deriv x
  rw [eq_div_iff (by linarith)] at e
  have := mul_le_mul_of_nonneg_right (h t ht) (sub_nonneg.mpr hxy.le); linarith

lemma chance_length_le {x y K : ℝ} (hxy : x < y) (h : ∀ t ∈ Ioo x y, normal.f t ≤ K) : normal.F y - normal.F x ≤ (y - x) * K := by
  obtain ⟨t, ht, e⟩ := exists_hasDerivAt_eq_slope normal.F normal.f hxy (fun x _ => (normal.deriv x).continuousAt.continuousWithinAt) fun x _ => normal.deriv x
  rw [eq_div_iff (by linarith)] at e
  have := mul_le_mul_of_nonneg_right (h t ht) (sub_nonneg.mpr hxy.le); linarith

/-- The density falls with the square of the place. -/
lemma dens_below {x y K : ℝ} (h : x ^ 2 ≤ y ^ 2 + 2 * K) : normal.f y * exp (-K) ≤ normal.f x := by
  rw [normal_ratio x y]; exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by linarith)) (normal.pos y).le

/-! ## Rows far from `c` -/

variable {θ : ℝ × ℝ} {l r q : EReal} {p : ℝ}

lemma upTo_le (e : EReal) : saundersUpTo θ e ≤ 1 := by
  induction e with
  | bot => exact zero_le_one
  | top => exact le_rfl
  | coe y => exact (normal.F_lt_one _).le

/-- **A range that starts at the distance `D` in `z`** from `z₀ ≥ 0`, which its window has: at most `-max (α(0) D, D² / 2)`. -/
theorem saunders_far_range (hθ : θ ∈ Quadrant) {z₀ D : ℝ} (h0 : 0 ≤ z₀) (hD : 0 ≤ D) (hz : place θ p = z₀ + D) (hl : saundersUpTo θ l ≤ normal.F z₀) (hpq : (p : EReal) < q) (hqr : q ≤ r) (hlr : l < r) :
    log (saundersChance θ p q) - log (saundersChance θ l r) ≤ -max (hazN 0 * D) (D ^ 2 / 2) := by
  have s := saunders_chance_pos hθ hpq
  have w := saunders_chance_pos hθ hlr
  have l0 := live_pos (L := normal) z₀
  have l1 := live_pos (L := normal) (z₀ + D)
  have mono : saundersUpTo θ q ≤ saundersUpTo θ r := by
    rcases hqr.eq_or_lt with e | e
    · rw [e]
    · have := saunders_chance_pos hθ e; unfold saundersChance at this; linarith
  have k := live_steps h0 hD
  have key : saundersChance θ p q / saundersChance θ l r ≤ live normal (z₀ + D) / live normal z₀ := by
    have a := upTo_le (θ := θ) r
    have m := normal.mono.monotone (show z₀ ≤ z₀ + D by linarith)
    rw [div_le_div_iff₀ w l0]
    unfold saundersChance at s w ⊢
    rw [saundersUpTo_coe, hz] at s ⊢
    unfold live
    -- `(x - e) / (y - e) ≤ x / y`
    set R := saundersUpTo θ r
    set Q := saundersUpTo θ q
    set X := saundersUpTo θ l
    have h1 : (Q - normal.F (z₀ + D)) * (1 - normal.F z₀) ≤ (R - normal.F (z₀ + D)) * (1 - normal.F z₀) := mul_le_mul_of_nonneg_right (by linarith) l0.le
    have h2 : (1 - normal.F (z₀ + D)) * (R - normal.F z₀) ≤ (1 - normal.F (z₀ + D)) * (R - X) := mul_le_mul_of_nonneg_left (by linarith) l1.le
    nlinarith [mul_nonneg (sub_nonneg.mpr a) (sub_nonneg.mpr m)]
  have := log_le_log (div_pos s w) key
  rw [log_div s.ne' w.ne', log_div l1.ne' l0.ne'] at this
  linarith

/-- **An exact failure there**: at most `log (2 z' / D) - 3 D² / 8`. -/
theorem saunders_far_known (hθ : θ ∈ Quadrant) {z₀ D : ℝ} (h0 : 0 ≤ z₀) (hD : 0 < D) (hz : place θ p = z₀ + D) (hl : saundersUpTo θ l ≤ normal.F z₀) (hpr : (p : EReal) ≤ r) (hlr : l < r) :
    log (saundersSeen θ (.at p)) - log (saundersChance θ l r) ≤ log (2 * placeSlope θ p / D) - 3 * D ^ 2 / 8 := by
  have w := saunders_chance_pos hθ hlr
  have s := placeSlope_pos hθ p
  have f := normal.pos (place θ p)
  have up : normal.F (z₀ + D) ≤ saundersUpTo θ r := by
    rw [← hz]
    rcases hpr.eq_or_lt with e | e
    · rw [← e, saundersUpTo_coe]
    · have := saunders_chance_pos hθ e; unfold saundersChance at this; rw [saundersUpTo_coe] at this; linarith
  have half := chance_length (x := z₀) (y := z₀ + D / 2) (K := normal.f (place θ p) * exp (3 * D ^ 2 / 8)) (by linarith) fun t ht => by
    have := dens_below (x := t) (y := place θ p) (K := -(3 * D ^ 2 / 8)) (by rw [hz]; have := ht.1; have := ht.2; nlinarith)
    rwa [neg_neg] at this
  have m := normal.mono.monotone (show z₀ + D / 2 ≤ z₀ + D by linarith)
  have big : D / 2 * (normal.f (place θ p) * exp (3 * D ^ 2 / 8)) ≤ saundersChance θ l r := by
    unfold saundersChance; rw [add_sub_cancel_left] at half; linarith
  have a := log_le_log (by positivity) big
  rw [log_mul (by positivity) (by positivity), log_mul f.ne' (exp_pos _).ne', log_exp, log_div hD.ne' two_ne_zero] at a
  simp only [saundersSeen]
  rw [log_mul f.ne' s.ne', log_div (by positivity) hD.ne', log_mul two_ne_zero s.ne']; linarith

/-- **The ratio of two linear functions of `c`** is highest at an end of any stretch on which the second is above 0. -/
theorem ratio_at_ends {a b a' b' c₁ c₂ c : ℝ} (h1 : c₁ ≤ c) (h2 : c ≤ c₂) (p1 : 0 < a' + b' * c₁) (p2 : 0 < a' + b' * c₂) : (a + b * c) / (a' + b' * c) ≤ max ((a + b * c₁) / (a' + b' * c₁)) ((a + b * c₂) / (a' + b' * c₂)) := by
  have p : 0 < a' + b' * c := by
    rcases le_total 0 b' with h | h
    · have := mul_le_mul_of_nonneg_left h1 h; linarith
    · have := mul_le_mul_of_nonpos_left h2 h; linarith
  set M := max ((a + b * c₁) / (a' + b' * c₁)) ((a + b * c₂) / (a' + b' * c₂))
  have m1 : a + b * c₁ ≤ M * (a' + b' * c₁) := (div_le_iff₀ p1).mp (le_max_left _ _)
  have m2 : a + b * c₂ ≤ M * (a' + b' * c₂) := (div_le_iff₀ p2).mp (le_max_right _ _)
  rw [div_le_iff₀ p]
  -- `(a - M a') + (b - M b') c` is linear, and not above 0 at both ends
  rcases le_total 0 (b - M * b') with h | h
  · have := mul_le_mul_of_nonneg_left h2 h; linarith
  · have := mul_le_mul_of_nonpos_left h1 h; linarith

/-- At a given `c` the places, their distances and their slopes grow as `u`. -/
lemma place_scale (u c y : ℝ) : place (u, u * c) y = u * place (1, c) y ∧ placeSlope (u, u * c) y = u * placeSlope (1, c) y := by
  constructor <;> simp only [place, placeSlope] <;> ring

/-! ## Failures that `c` may be at, or at the end of the window -/

/-- **A failure that `c` may be at**, with `z ≥ 0` (else the mirror image) and `room` in `z` in its window on the side of `c`: at most `log z' + 1 / 2 + log⁺ (1 / room)`. -/
theorem saunders_mode_known (hθ : θ ∈ Quadrant) {room : ℝ} (hroom : 0 < room) (hz : 0 ≤ place θ p) (hl : saundersUpTo θ l ≤ normal.F (place θ p - room)) (hpr : (p : EReal) ≤ r) (hlr : l < r) :
    log (saundersSeen θ (.at p)) - log (saundersChance θ l r) ≤ log (placeSlope θ p) + 1 / 2 + max 0 (log (1 / room)) := by
  have w := saunders_chance_pos hθ hlr
  have s := placeSlope_pos hθ p
  set z := place θ p with hzd
  have f := normal.pos z
  set δ := min 1 room with hδ
  have δ0 : 0 < δ := lt_min one_pos hroom
  have δ1 : δ ≤ 1 := min_le_left _ _
  have up : normal.F z ≤ saundersUpTo θ r := by
    rcases hpr.eq_or_lt with e | e
    · rw [← e, saundersUpTo_coe]
    · have := saunders_chance_pos hθ e; unfold saundersChance at this; rw [saundersUpTo_coe] at this; linarith
  have c := chance_length (x := z - δ) (y := z) (K := normal.f z * exp (-(1 / 2))) (by linarith) fun t ht => dens_below (by have := ht.1; have := ht.2; nlinarith)
  have m := normal.mono.monotone (show z - room ≤ z - δ by linarith [min_le_right 1 room])
  have big : δ * (normal.f z * exp (-(1 / 2))) ≤ saundersChance θ l r := by unfold saundersChance; rw [sub_sub_cancel] at c; linarith
  have a := log_le_log (by positivity) big
  rw [log_mul δ0.ne' (by positivity), log_mul f.ne' (exp_pos _).ne', log_exp] at a
  have e : -log δ ≤ max 0 (log (1 / room)) := by
    rcases le_total 1 room with h | h
    · rw [hδ, min_eq_left h, log_one, neg_zero]; exact le_max_left _ _
    · rw [hδ, min_eq_right h, one_div, log_inv]; exact le_max_right _ _
  simp only [saundersSeen]
  rw [log_mul f.ne' s.ne']; linarith

/-- **A failure at the end of its window**, above `c` here with the window of the length `len` in `z` beyond it: at most `log z' + 1 + log max (1 + |z|, 1 / len)`. -/
theorem saunders_end_known (hθ : θ ∈ Quadrant) {len : ℝ} (hlen : 0 < len) (hz : 0 ≤ place θ p) (hr : normal.F (place θ p + len) ≤ saundersUpTo θ r) (hpr : (p : EReal) < r) :
    log (saundersSeen θ (.at p)) - log (saundersChance θ p r) ≤ log (placeSlope θ p) + 1 + log (max (1 + |place θ p|) (1 / len)) := by
  have w := saunders_chance_pos hθ hpr
  have s := placeSlope_pos hθ p
  set z := place θ p with hzd
  have f := normal.pos z
  -- it is (v) of the steep members, for the standard law
  have k := start_normal (a := 1) (m := 0) (m₁ := 0) (p := z) (n := 1) (ρ := len) (r := ((z + len : ℝ) : EReal)) zero_le_one one_pos hz le_rfl hlen le_rfl
  have c := normal.chance_pos one_pos (-(1 * 0)) (EReal.coe_lt_coe_iff.mpr (by linarith : z < z + len))
  have ec : normal.chance 1 (-(1 * 0)) z ((z + len : ℝ) : EReal) = normal.F (z + len) - normal.F z := by simp only [Law.chance, Law.upTo_coe]; ring_nf
  have ef : normal.dens 1 (-(1 * 0)) z = normal.f z := by simp only [Law.dens]; ring_nf
  simp only [Law.add, Law.seen] at k
  rw [ec] at k c
  rw [ef] at k
  have big : normal.F (z + len) - normal.F z ≤ saundersChance θ p r := by unfold saundersChance; rw [saundersUpTo_coe]; linarith
  have a := log_le_log c big
  have e : max (1 / len) (1 * (1 + 1 * (z - 0))) = max (1 + |z|) (1 / len) := by rw [max_comm, abs_of_nonneg hz]; congr 1; ring
  rw [e] at k
  simp only [saundersSeen]
  rw [log_mul f.ne' s.ne']; linarith

/-! ## Next to `u = v = 0` -/

/-- Where `|z| ≤ w` over a window with two limits the chances are lengths in `z`, but for a factor of `exp (-w² / 2)` at the least. -/
lemma corner_chance {x y w : ℝ} (hxy : x < y) (hx : |x| ≤ w) (hy : |y| ≤ w) : (y - x) * (normal.f 0 * exp (-(w ^ 2 / 2))) ≤ normal.F y - normal.F x ∧ normal.F y - normal.F x ≤ (y - x) * normal.f 0 := by
  constructor
  · refine chance_length hxy fun t ht => dens_below ?_
    have : |t| ≤ w := abs_le.mpr ⟨by linarith [(abs_le.mp hx).1, ht.1], by linarith [(abs_le.mp hy).2, ht.2]⟩
    have : t ^ 2 ≤ w ^ 2 := by rw [← sq_abs]; gcongr
    linarith
  · refine chance_length_le hxy fun t _ => ?_
    have := dens_below (x := 0) (y := t) (K := 0) (by nlinarith [sq_nonneg t])
    simpa using this

/-- **A range next to the corner**: at most the log of a ratio of lengths in `z`, and `w² / 2`. -/
theorem saunders_corner_range (hθ : θ ∈ Quadrant) {l p q r w : ℝ} (hpq : p < q) (hlr : l < r) (hw : ∀ y ∈ ({l, p, q, r} : Set ℝ), |place θ y| ≤ w) :
    log (saundersChance θ p q) - log (saundersChance θ l r) ≤ log ((place θ q - place θ p) / (place θ r - place θ l)) + w ^ 2 / 2 := by
  have s := saunders_chance_pos hθ (EReal.coe_lt_coe_iff.mpr hpq)
  have m := place_mono hθ
  have d1 := sub_pos.mpr (m hpq); have d2 := sub_pos.mpr (m hlr)
  have a := (corner_chance (m hpq) (hw p (by simp)) (hw q (by simp))).2
  have b := (corner_chance (m hlr) (hw l (by simp)) (hw r (by simp))).1
  have f := normal.pos 0
  have a' := log_le_log s a
  have b' := log_le_log (by positivity) b
  rw [log_mul d1.ne' f.ne'] at a'
  rw [log_mul d2.ne' (by positivity), log_mul f.ne' (exp_pos _).ne', log_exp] at b'
  rw [log_div d1.ne' d2.ne']
  simp only [saundersChance, saundersUpTo_coe] at a' b' ⊢
  linarith

/-- **An exact failure next to the corner.** -/
theorem saunders_corner_known (hθ : θ ∈ Quadrant) {l p r w : ℝ} (hlr : l < r) (hw : ∀ y ∈ ({l, r} : Set ℝ), |place θ y| ≤ w) :
    log (saundersSeen θ (.at p)) - log (saundersChance θ l r) ≤ log (placeSlope θ p / (place θ r - place θ l)) + w ^ 2 / 2 := by
  have d2 := sub_pos.mpr (place_mono hθ hlr)
  have b := (corner_chance (place_mono hθ hlr) (hw l (by simp)) (hw r (by simp))).1
  have f := normal.pos 0
  have s := placeSlope_pos hθ p
  have g : normal.f (place θ p) ≤ normal.f 0 := by have := dens_below (x := 0) (y := place θ p) (K := 0) (by nlinarith [sq_nonneg (place θ p)]); simpa using this
  have a' := log_le_log (mul_pos (normal.pos (place θ p)) s) (mul_le_mul_of_nonneg_right g s.le)
  have b' := log_le_log (by positivity) b
  rw [log_mul f.ne' s.ne'] at a'
  rw [log_mul d2.ne' (by positivity), log_mul f.ne' (exp_pos _).ne', log_exp] at b'
  rw [log_div s.ne' d2.ne']
  simp only [saundersSeen, saundersChance, saundersUpTo_coe] at a' b' ⊢
  linarith

/-- **Next to the corner, a window with an open side**: its chance is a half, to within what `w` allows, `Φ(-w)` at the least. So an exact failure has at most `log z' + log φ(0) - log Φ(-w)`, a range from `p` to `q` the same with its length in `z`; and where the window has
neither start nor end, a unit still running, or only found failed, at most `log Φ(w)`. (In a window with one open side those two have at most 0, as any range.) -/
theorem saunders_corner_open (hθ : θ ∈ Quadrant) {w : ℝ} {l r : EReal} (hlr : l < r) (hopen : l = ⊥ ∨ r = ⊤) (hl : ∀ y : ℝ, l = y → |place θ y| ≤ w) (hr : ∀ y : ℝ, r = y → |place θ y| ≤ w) :
    (∀ p : ℝ, log (saundersSeen θ (.at p)) - log (saundersChance θ l r) ≤ log (placeSlope θ p) + log (normal.f 0) - log (normal.F (-w))) ∧
      (∀ p q : ℝ, p < q → log (saundersChance θ p q) - log (saundersChance θ l r) ≤ log (place θ q - place θ p) + log (normal.f 0) - log (normal.F (-w))) ∧
        ∀ p : ℝ, |place θ p| ≤ w → log (saundersChance θ p ⊤) - log (saundersChance θ ⊥ ⊤) ≤ log (normal.F w) ∧ log (saundersChance θ ⊥ p) - log (saundersChance θ ⊥ ⊤) ≤ log (normal.F w) := by
  have f := normal.pos 0
  have flip : ∀ z : ℝ, 1 - normal.F z = normal.F (-z) := fun z => by have := (normal_neg z).1; linarith
  have big : normal.F (-w) ≤ saundersChance θ l r := by
    have w := normal.F_lt_one (-w)
    unfold saundersChance
    rcases hopen with rfl | rfl
    · induction r with
      | bot => exact absurd hlr (lt_irrefl _)
      | top => simp only [saundersUpTo_top, saundersUpTo_bot]; linarith
      | coe r => simp only [saundersUpTo_coe, saundersUpTo_bot, sub_zero]; exact normal.mono.monotone (abs_le.mp (hr r rfl)).1
    · induction l with
      | bot => simp only [saundersUpTo_top, saundersUpTo_bot]; linarith
      | top => exact absurd hlr (lt_irrefl _)
      | coe l => simp only [saundersUpTo_top, saundersUpTo_coe]; rw [flip]; exact normal.mono.monotone (neg_le_neg (abs_le.mp (hl l rfl)).2)
  have lb := log_le_log (normal.F_pos _) big
  have top : ∀ z : ℝ, normal.f z ≤ normal.f 0 := fun z => by have := dens_below (x := 0) (y := z) (K := 0) (by nlinarith [sq_nonneg z]); simpa using this
  refine ⟨fun p => ?_, fun p q hpq => ?_, fun p hp => ?_⟩
  · have s := placeSlope_pos hθ p
    have := log_le_log (mul_pos (normal.pos (place θ p)) s) (mul_le_mul_of_nonneg_right (top _) s.le)
    rw [log_mul f.ne' s.ne'] at this
    simp only [saundersSeen]; linarith
  · have d := place_mono hθ hpq
    have := log_le_log (saunders_chance_pos hθ (EReal.coe_lt_coe_iff.mpr hpq)) (chance_length_le d fun t _ => top t)
    rw [log_mul (sub_pos.mpr d).ne' f.ne'] at this; linarith
  · have one : saundersChance θ ⊥ ⊤ = 1 := by simp [saundersChance]
    rw [one, log_one, sub_zero, sub_zero]
    refine ⟨log_le_log (saunders_chance_pos hθ (EReal.coe_lt_top p)) ?_, log_le_log (saunders_chance_pos hθ (EReal.bot_lt_coe p)) ?_⟩ <;> unfold saundersChance
    · simp only [saundersUpTo_top, saundersUpTo_coe]; rw [flip]; exact normal.mono.monotone (by linarith [(abs_le.mp hp).1])
    · simp only [saundersUpTo_coe, saundersUpTo_bot, sub_zero]; exact normal.mono.monotone (abs_le.mp hp).2

end Surpyval.TruncatedSaundersCeilings

#print axioms Surpyval.TruncatedSaundersCeilings.saunders_far_range
#print axioms Surpyval.TruncatedSaundersCeilings.saunders_far_known
#print axioms Surpyval.TruncatedSaundersCeilings.ratio_at_ends
#print axioms Surpyval.TruncatedSaundersCeilings.saunders_mode_known
#print axioms Surpyval.TruncatedSaundersCeilings.saunders_end_known
#print axioms Surpyval.TruncatedSaundersCeilings.saunders_corner_range
#print axioms Surpyval.TruncatedSaundersCeilings.saunders_corner_known
#print axioms Surpyval.TruncatedSaundersCeilings.saunders_corner_open
