import SurpyvalProofs.RegressionsCover
import SurpyvalProofs.RegressionsConjugate

/-!
# The other baselines: the ways that the ceilings are worked out

What Part 5 of `docs/proofs/regressions.rst` says beside its theorems: the ceiling with ranges (`range_ceiling_odds`, `range_ceiling_haz`, `omega_below`, `range_bend`), the most of a function of degree two on a square (`square_most`, the package's `_top`), and the two ways in which Theorem 14's inequality is shown for all `r ≥ r_0` at once (by size: `powers_stay`, `exponentials_stay`, `line_paid`; by order: `by_order`, `line_by_exp`); a cell in which the numbers are held (`cell_held`), and a cell of the package's table (`table_cell`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsCeilingWays

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsConcave Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsCeiling Surpyval.RegressionsCover

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## Ranges -/

/-- `ω(d) = log (1 - e^(-d))`. -/
noncomputable def omega (d : ℝ) : ℝ := log (1 - exp (-d))

lemma omega_arg {d : ℝ} (h : 0 < d) : 0 < 1 - exp (-d) := by have : exp (-d) < 1 := exp_lt_one_iff.2 (by linarith); linarith

noncomputable def omegaSlope (d : ℝ) : ℝ := exp (-d) / (1 - exp (-d))

lemma omega_slope {d : ℝ} (h : 0 < d) : HasDerivAt omega (omegaSlope d) d ∧ 0 < omegaSlope d := by
  have q := omega_arg h
  have e : HasDerivAt (fun d : ℝ => 1 - exp (-d)) (exp (-d)) d := by simpa using ((hasDerivAt_id d).neg.exp).const_sub 1
  exact ⟨e.log q.ne', div_pos (exp_pos _) q⟩

lemma omega_bend {d : ℝ} (h : 0 < d) : HasDerivAt omegaSlope (-(omegaSlope d * (1 + omegaSlope d))) d ∧ 0 < omegaSlope d * (1 + omegaSlope d) := by
  have q := omega_arg h
  have s := (omega_slope h).2
  have a : HasDerivAt (fun d : ℝ => exp (-d)) (-exp (-d)) d := by simpa using (hasDerivAt_id d).neg.exp
  have e : HasDerivAt (fun d : ℝ => 1 - exp (-d)) (exp (-d)) d := by simpa using a.const_sub 1
  refine ⟨(a.div e q.ne').congr_deriv ?_, by positivity⟩
  unfold omegaSlope; field_simp; ring

/-- `ω` is concave and rises with `d`. -/
theorem omega_concave_rises : StrictConcaveOn ℝ (Ioi 0) omega ∧ StrictMonoOn omega (Ioi 0) := by
  constructor
  · refine strictConcaveOn_of_deriv2_neg (convex_Ioi 0) (fun d hd => (omega_slope hd).1.continuousAt.continuousWithinAt) fun d hd => ?_
    rw [interior_Ioi] at hd
    have : deriv omega =ᶠ[𝓝 d] omegaSlope := by filter_upwards [lt_mem_nhds (mem_Ioi.1 hd)] with e he using (omega_slope he).1.deriv
    show deriv (deriv omega) d < 0
    rw [this.deriv_eq, (omega_bend hd).1.deriv]; linarith [(omega_bend hd).2]
  · refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun d hd => (omega_slope hd).1.continuousAt.continuousWithinAt) fun d hd => ?_
    rw [interior_Ioi] at hd
    rw [(omega_slope hd).1.deriv]; exact (omega_slope hd).2

/-- The page's bound of `ω`: with `d - d0 = ξ + η`, `|η| ≤ e`, and `k` at most `-ω''` on the way, for any `0 < ε < 1`. -/
theorem omega_below {d0 ξ η e k ε : ℝ} (h0 : 0 < d0) (h1 : 0 < d0 + (ξ + η)) (he : |η| ≤ e) (hk0 : 0 ≤ k) (hk : ∀ t ∈ Icc (0 : ℝ) 1, k ≤ omegaSlope (d0 + t * (ξ + η)) * (1 + omegaSlope (d0 + t * (ξ + η)))) (e0 : 0 < ε) (e1 : ε < 1) :
    omega (d0 + (ξ + η)) ≤ omega d0 + omegaSlope d0 * (ξ + η) - k / 2 * ((1 - ε) * ξ ^ 2 - (1 / ε - 1) * e ^ 2) := by
  have way : ∀ t ∈ Icc (0 : ℝ) 1, 0 < d0 + t * (ξ + η) := fun t ht => by
    have e : d0 + t * (ξ + η) = (1 - t) * d0 + t * (d0 + (ξ + η)) := by ring
    rw [e]
    rcases ht.1.eq_or_lt with rfl | h
    · linarith
    · have := mul_pos h h1; have := mul_nonneg (sub_nonneg.2 ht.2) h0.le; linarith
  have t := taylor_le (f := omega) (f' := omegaSlope) (f'' := fun d => -(omegaSlope d * (1 + omegaSlope d))) (x := d0) (w := ξ + η) (c := -k) (fun t ht => (omega_slope (way t ht)).1) (fun t ht => (omega_bend (way t ht)).1) fun t ht => neg_le_neg (hk t ht)
  have sq : (1 - ε) * ξ ^ 2 - (1 / ε - 1) * e ^ 2 ≤ (ξ + η) ^ 2 := by
    have a : η ^ 2 ≤ e ^ 2 := sq_le_sq' (by linarith [(abs_le.1 he).1]) (abs_le.1 he).2
    have b : 0 ≤ 1 / ε - 1 := by rw [sub_nonneg, one_le_div e0]; exact e1.le
    have c : (ξ + η) ^ 2 - ((1 - ε) * ξ ^ 2 - (1 / ε - 1) * η ^ 2) = (ε * ξ + η) ^ 2 / ε := by field_simp; ring
    have d : 0 ≤ (ε * ξ + η) ^ 2 / ε := by positivity
    have := mul_le_mul_of_nonneg_left a b
    linarith
  have := mul_le_mul_of_nonneg_left sq (by linarith : (0 : ℝ) ≤ k / 2)
  linarith

/-- The second slope of `d = ψ(v_2) - ψ(v_1)` along a line, `v_1` and `v_2` moving by `V1` and `V1 + G`, and the bound of how far its two brackets move: by the most of `|ψ''''|` between the two ages times the range, and by `|ψ'''|` at the second. -/
theorem range_bend {C : Curve} {ψ2 ψ3 ψ4 : ℝ → ℝ} (h2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v) (h3 : ∀ v, HasDerivAt ψ2 (ψ3 v) v) (h4 : ∀ v, HasDerivAt ψ3 (ψ4 v) v) (v1 v2 V1 G t : ℝ) :
    HasDerivAt (fun t => C.ψ' (v2 + t * (V1 + G)) * (V1 + G) - C.ψ' (v1 + t * V1) * V1) ((ψ2 (v2 + t * (V1 + G)) - ψ2 (v1 + t * V1)) * V1 ^ 2 + ψ2 (v2 + t * (V1 + G)) * (2 * V1 * G + G ^ 2)) t ∧
    HasDerivAt (fun t => C.ψ (v2 + t * (V1 + G)) - C.ψ (v1 + t * V1)) (C.ψ' (v2 + t * (V1 + G)) * (V1 + G) - C.ψ' (v1 + t * V1) * V1) t ∧
    HasDerivAt (fun t => ψ2 (v2 + t * (V1 + G)) - ψ2 (v1 + t * V1)) ((ψ3 (v2 + t * (V1 + G)) - ψ3 (v1 + t * V1)) * V1 + ψ3 (v2 + t * (V1 + G)) * G) t ∧
    ∀ {M4 M3 : ℝ}, (∀ v ∈ uIcc (v1 + t * V1) (v2 + t * (V1 + G)), |ψ4 v| ≤ M4) → |ψ3 (v2 + t * (V1 + G))| ≤ M3 → |(ψ3 (v2 + t * (V1 + G)) - ψ3 (v1 + t * V1)) * V1 + ψ3 (v2 + t * (V1 + G)) * G| ≤ M4 * |v2 + t * (V1 + G) - (v1 + t * V1)| * |V1| + M3 * |G| := by
  have line : ∀ x w : ℝ, HasDerivAt (fun t : ℝ => x + t * w) w t := fun x w => by simpa using ((hasDerivAt_id t).mul_const w).const_add x
  have c : ∀ {f f' : ℝ → ℝ}, (∀ v, HasDerivAt f (f' v) v) → ∀ x w, HasDerivAt (fun t => f (x + t * w)) (f' (x + t * w) * w) t := fun h x w => by have := (h (x + t * w)).comp t (line x w); exact this
  refine ⟨?_, (c C.slope _ _).sub (c C.slope _ _), ((c h3 _ _).sub (c h3 _ _)).congr_deriv (by ring), fun {M4 M3} m4 m3 => ?_⟩
  · refine (((c h2 v2 (V1 + G)).mul_const (V1 + G)).sub ((c h2 v1 V1).mul_const V1)).congr_deriv ?_; ring
  · refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul]
      refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
      have := (convex_uIcc (v1 + t * V1) (v2 + t * (V1 + G))).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := ψ3) (f' := ψ4) (fun v _ => (h4 v).hasDerivWithinAt) m4 left_mem_uIcc right_mem_uIcc
      simpa only [norm_eq_abs] using this
    · rw [abs_mul]; exact mul_le_mul_of_nonneg_right m3 (abs_nonneg _)

/-- The numbers for the two parts of each row. -/
def twoOf (s1 s2 : ι → ℝ) : ι × Bool → ℝ := fun j => if j.2 then s2 j.1 else s1 j.1

/-- `d = ψ(v_2) - ψ(v_1)` of a range, and anything for another row. -/
noncomputable def widthOf (C : Curve) (r : SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ := match r.seen with | .failedBetween l r => C.ψ (vOf θ r) - C.ψ (vOf θ l) | _ => 1

/-- Lemma 5 with ranges, under the odds: each range adds `n ω(d)` to the ceiling of its parts. -/
theorem range_ceiling_odds {C : Curve} {D : ι → SeenRow p} (hD : ∀ i, (D i).Legal) {s : ι × Bool → ℝ} (hf : ∀ j, Finite logisticLaw (partsOf D j).part (s j)) (hs : Cancels (partsOf D) s) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) :
    bentLik logisticLaw C D θ ≤ ceil logisticLaw C (partsOf D) s θ + ∑ i, (D i).n * (match (D i).seen with | .failedBetween _ _ => omega (widthOf C (D i) θ) | _ => 0) := by
  have hn : ∀ j, 0 ≤ (partsOf D j).n := fun ⟨i, b⟩ => by
    have := (hD i).1.le
    unfold partsOf; cases (D i).seen <;> cases b <;> simp only [le_refl, this]
  have a := ceiling_above (C := C) hn hf hs θ
  have e : bentLik logisticLaw C D θ = partLik logisticLaw C (partsOf D) θ + ∑ i, (D i).n * (match (D i).seen with | .failedBetween _ _ => omega (widthOf C (D i) θ) | _ => 0) := by
    rw [partLik, Fintype.sum_prod_type, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hr := (hD i).2
    rw [Fintype.sum_bool]
    unfold partsOf bentVal widthOf
    cases hs : (D i).seen <;> simp only [hs, partVal, gOf, zero_mul, add_zero, zero_add, mul_zero] at hr ⊢
    rename_i l r
    have lt : C.ψ (vOf θ l) + gam θ ⬝ᵥ (D i).z < C.ψ (vOf θ r) + gam θ ⬝ᵥ (D i).z := by have := C.rises (vOf_mono hb hr); linarith
    rw [range_odds lt]
    simp only [gOf, omega]
    rw [add_sub_add_right_eq_sub]; ring
  rw [e]; linarith

/-- Lemma 5 with ranges, under the hazards: the unit found failed reads its curve at `ψ(v_2) + ω(d)`, so that each range adds `n s_2 ω(d)`, `s_2` the number of its second part. -/
theorem range_ceiling_haz {C : Curve} {D : ι → SeenRow p} (hD : ∀ i, (D i).Legal) {s : ι × Bool → ℝ} (hf : ∀ j, Finite minLaw (partsOf D j).part (s j)) (hs : Cancels (partsOf D) s) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) :
    bentLik minLaw C D θ ≤ ceil minLaw C (partsOf D) s θ + ∑ i, (D i).n * (match (D i).seen with | .failedBetween _ _ => s (i, true) * omega (widthOf C (D i) θ) | _ => 0) := by
  have c0 := cancels_dot hs (gam θ)
  have key : bentLik minLaw C D θ ≤ ceil minLaw C (partsOf D) s θ + ∑ i, (D i).n * (match (D i).seen with | .failedBetween _ _ => s (i, true) * omega (widthOf C (D i) θ) | _ => 0) + ∑ j, (partsOf D j).n * (s j * (gam θ ⬝ᵥ (partsOf D j).x)) := by
    rw [ceil, Fintype.sum_prod_type, Fintype.sum_prod_type, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    have hr := (hD i).2
    have n0 := (hD i).1.le
    have f1 := hf (i, false); have f2 := hf (i, true)
    rw [Fintype.sum_bool, Fintype.sum_bool]
    unfold partsOf at f1 f2 ⊢
    unfold bentVal widthOf
    cases hk : (D i).seen <;> simp only [hk, zero_mul, add_zero, zero_add, mul_zero] at hr f1 f2 ⊢
    · rename_i x
      have := mul_le_mul_of_nonneg_left (conj_ge f1 (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z)) n0
      simp only [gOf] at this; linarith
    · rename_i x
      have := mul_le_mul_of_nonneg_left (conj_ge f1 (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z)) n0
      simp only [gOf] at this; linarith
    · rename_i x
      have := mul_le_mul_of_nonneg_left (conj_ge f1 (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z)) n0
      simp only [gOf] at this; linarith
    · rename_i l r
      have lt : C.ψ (vOf θ l) + gam θ ⬝ᵥ (D i).z < C.ψ (vOf θ r) + gam θ ⬝ᵥ (D i).z := by have := C.rises (vOf_mono hb hr); linarith
      rw [range_haz lt, add_sub_add_right_eq_sub]
      have a := mul_le_mul_of_nonneg_left (conj_ge f1 (C.ψ (vOf θ l) + gam θ ⬝ᵥ (D i).z)) n0
      have b := mul_le_mul_of_nonneg_left (conj_ge f2 (C.ψ (vOf θ r) + gam θ ⬝ᵥ (D i).z + omega (C.ψ (vOf θ r) - C.ψ (vOf θ l)))) n0
      unfold omega at *
      linarith
  rwa [c0, add_zero] at key

/-! ## The most of a function of degree two on a square -/

/-- `g x + q x² / 2` on `[-1, 1]`: at an end, or at its own top. -/
noncomputable def lineTop (g q : ℝ) : ℝ := if |g| < -q then g ^ 2 / 2 / -q else |g| + q / 2

lemma line_most (g q : ℝ) {x : ℝ} (hx : |x| ≤ 1) : g * x + q * x ^ 2 / 2 ≤ lineTop g q := by
  have hx2 : x ^ 2 ≤ 1 := by rw [← sq_abs]; exact pow_le_one₀ (abs_nonneg _) hx
  have gx : g * x ≤ |g| * |x| := (le_abs_self _).trans (abs_mul g x).le
  have ax := abs_nonneg x
  unfold lineTop
  split_ifs with h
  · have q0 : 0 < -q := (abs_nonneg g).trans_lt h
    rw [le_div_iff₀ q0]; nlinarith [sq_nonneg (g + q * x)]
  · push Not at h
    have : x ^ 2 = |x| ^ 2 := (sq_abs x).symm
    rw [this]
    -- `(1 - |x|) (|g| + q (1 + |x|) / 2) ≥ 0`
    have a := abs_nonneg g
    nlinarith [mul_nonneg (sub_nonneg.2 hx) (show 0 ≤ |g| + q * (1 + |x|) / 2 by nlinarith)]

variable (g1 g2 m11 m12 m22 : ℝ)

/-- `G δ + δ'Mδ / 2`. -/
noncomputable def quad (x y : ℝ) : ℝ := g1 * x + g2 * y + (m11 * x ^ 2 + 2 * m12 * x * y + m22 * y ^ 2) / 2

/-- The four sides, as the package has them in `_top`. -/
noncomputable def sidesTop : ℝ := max (max (-g1 + m11 / 2 + lineTop (g2 - m12) m22) (g1 + m11 / 2 + lineTop (g2 + m12) m22)) (max (-g2 + m22 / 2 + lineTop (g1 - m12) m11) (g2 + m22 / 2 + lineTop (g1 + m12) m11))

variable {g1 g2 m11 m12 m22}

lemma sides_most {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) (h : |x| = 1 ∨ |y| = 1) : quad g1 g2 m11 m12 m22 x y ≤ sidesTop g1 g2 m11 m12 m22 := by
  unfold quad sidesTop
  rcases h with h | h
  · rcases (abs_eq zero_le_one).1 h with rfl | rfl
    · have := line_most (g2 + m12) m22 hy
      exact le_max_of_le_left (le_max_of_le_right (by linarith))
    · have := line_most (g2 - m12) m22 hy
      exact le_max_of_le_left (le_max_of_le_left (by linarith))
  · rcases (abs_eq zero_le_one).1 h with rfl | rfl
    · have := line_most (g1 + m12) m11 hx
      exact le_max_of_le_right (le_max_of_le_right (by linarith))
    · have := line_most (g1 - m12) m11 hx
      exact le_max_of_le_right (le_max_of_le_left (by linarith))

/-- From a place of the square, in any direction but 0, a side is met. -/
lemma to_side {x y u v : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) (hne : u ≠ 0 ∨ v ≠ 0) : ∃ t, 0 ≤ t ∧ |x + t * u| ≤ 1 ∧ |y + t * v| ≤ 1 ∧ (|x + t * u| = 1 ∨ |y + t * v| = 1) := by
  set S : Set ℝ := {t | 0 ≤ t ∧ |x + t * u| ≤ 1 ∧ |y + t * v| ≤ 1} with hS
  have cl : IsClosed S := (isClosed_le continuous_const continuous_id).inter ((isClosed_le (show Continuous fun t : ℝ => |x + t * u| by fun_prop) continuous_const).inter (isClosed_le (show Continuous fun t : ℝ => |y + t * v| by fun_prop) continuous_const))
  have h0 : (0 : ℝ) ∈ S := ⟨le_rfl, by simpa using hx, by simpa using hy⟩
  have lim : ∀ {z w t : ℝ}, |z| ≤ 1 → w ≠ 0 → 0 ≤ t → |z + t * w| ≤ 1 → t ≤ 2 / |w| := fun {z w t} hz hw ht h => by
    rw [le_div_iff₀ (abs_pos.2 hw), ← abs_of_nonneg ht, ← abs_mul]
    have := abs_sub_abs_le_abs_sub (t * w) (-z); rw [abs_neg, sub_neg_eq_add, add_comm (t * w)] at this; linarith
  have bd : BddAbove S := by
    rcases hne with h | h
    · exact ⟨2 / |u|, fun t ht => lim hx h ht.1 ht.2.1⟩
    · exact ⟨2 / |v|, fun t ht => lim hy h ht.1 ht.2.2⟩
  have top := cl.csSup_mem ⟨0, h0⟩ bd
  refine ⟨sSup S, top.1, top.2.1, top.2.2, ?_⟩
  by_contra hno
  push Not at hno
  have a := lt_of_le_of_ne top.2.1 hno.1; have b := lt_of_le_of_ne top.2.2 hno.2
  have near : ∀ᶠ t in 𝓝 (sSup S), |x + t * u| < 1 ∧ |y + t * v| < 1 :=
    ((show Continuous fun t : ℝ => |x + t * u| by fun_prop).continuousAt.eventually_lt continuousAt_const a).and ((show Continuous fun t : ℝ => |y + t * v| by fun_prop).continuousAt.eventually_lt continuousAt_const b)
  obtain ⟨t, ht, h1⟩ := ((near.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi (sSup S)))).exists
  exact absurd (le_csSup bd ⟨top.1.trans (le_of_lt h1), ht.1.le, ht.2.le⟩) (not_le.2 h1)

/-- **The most of a function of degree two on the square** is on a side, or at its own top where that is a top and is in the square; there the value is half of `G` at it. The formulas are those of the package's `_top`: with `P = -m11`, `Q = -m22`, `R = -m12` and `det = PQ - R²`, the top is at `((Q g1 - R g2) / det, (P g2 - R g1) / det)`. -/
theorem square_most {x y : ℝ} (hx : |x| ≤ 1) (hy : |y| ≤ 1) :
    let det := m11 * m22 - m12 ^ 2
    let X := (-m22 * g1 + m12 * g2) / det
    let Y := (-m11 * g2 + m12 * g1) / det
    quad g1 g2 m11 m12 m22 x y ≤ sidesTop g1 g2 m11 m12 m22 ∨ (0 < -m11 ∧ 0 < det ∧ |X| ≤ 1 ∧ |Y| ≤ 1 ∧ quad g1 g2 m11 m12 m22 x y ≤ (X * g1 + Y * g2) / 2) := by
  intro det X Y
  by_cases hd : 0 < -m11 ∧ 0 < det
  · obtain ⟨hp, hdet⟩ := hd
    -- the value from the top
    have e1 : g1 + m11 * X + m12 * Y = 0 := by simp only [X, Y]; field_simp; simp only [det]; ring
    have e2 : g2 + m12 * X + m22 * Y = 0 := by simp only [X, Y]; field_simp; simp only [det]; ring
    have form : ∀ a b, quad g1 g2 m11 m12 m22 a b = (X * g1 + Y * g2) / 2 + (m11 * (a - X) ^ 2 + 2 * m12 * (a - X) * (b - Y) + m22 * (b - Y) ^ 2) / 2 := fun a b => by
      have h1 : g1 = -(m11 * X + m12 * Y) := by linarith
      have h2 : g2 = -(m12 * X + m22 * Y) := by linarith
      unfold quad; rw [h1, h2]; ring
    have neg : ∀ a b, m11 * a ^ 2 + 2 * m12 * a * b + m22 * b ^ 2 ≤ 0 := fun a b => by
      have : -m11 * (m11 * a ^ 2 + 2 * m12 * a * b + m22 * b ^ 2) = -((m11 * a + m12 * b) ^ 2 + det * b ^ 2) := by simp only [det]; ring
      by_contra h; push Not at h
      have := mul_pos hp h; have := mul_nonneg hdet.le (sq_nonneg b); nlinarith [sq_nonneg (m11 * a + m12 * b)]
    by_cases hin : |X| ≤ 1 ∧ |Y| ≤ 1
    · exact Or.inr ⟨hp, hdet, hin.1, hin.2, by rw [form]; linarith [neg (x - X) (y - Y)]⟩
    · -- towards the top the value rises, and a side is on the way
      left
      have hne : X - x ≠ 0 ∨ Y - y ≠ 0 := by
        by_contra h; push Not at h
        rw [show X = x by linarith [h.1], show Y = y by linarith [h.2]] at hin; exact hin ⟨hx, hy⟩
      obtain ⟨t, t0, a, b, side⟩ := to_side hx hy hne
      have t1 : t ≤ 1 := by
        by_contra h; push Not at h
        apply hin
        have cx : ∀ z w : ℝ, |z| ≤ 1 → |z + t * (w - z)| ≤ 1 → |w| ≤ 1 := fun z w h1 h2 => by
          rw [abs_le] at *; constructor <;> nlinarith
        exact ⟨cx x X hx a, cx y Y hy b⟩
      refine le_trans ?_ (sides_most a b side)
      rw [form x y, form (x + t * (X - x)) (y + t * (Y - y))]
      have n := neg (x - X) (y - Y)
      have e : m11 * (x + t * (X - x) - X) ^ 2 + 2 * m12 * (x + t * (X - x) - X) * (y + t * (Y - y) - Y) + m22 * (y + t * (Y - y) - Y) ^ 2 = (1 - t) ^ 2 * (m11 * (x - X) ^ 2 + 2 * m12 * (x - X) * (y - Y) + m22 * (y - Y) ^ 2) := by ring
      rw [e]
      have : (1 - t) ^ 2 ≤ 1 := by nlinarith
      nlinarith
  · -- there is a direction in which it does not bend down
    left
    obtain ⟨u, v, hne, huv⟩ : ∃ u v : ℝ, (u ≠ 0 ∨ v ≠ 0) ∧ 0 ≤ m11 * u ^ 2 + 2 * m12 * u * v + m22 * v ^ 2 := by
      by_cases h : 0 ≤ m11
      · exact ⟨1, 0, Or.inl one_ne_zero, by simpa using h⟩
      · push Not at h
        have dn : det ≤ 0 := by by_contra h2; push Not at h2; exact hd ⟨by linarith, h2⟩
        refine ⟨-m12, m11, Or.inr h.ne, ?_⟩
        have : m11 * (-m12) ^ 2 + 2 * m12 * -m12 * m11 + m22 * m11 ^ 2 = m11 * det := by simp only [det]; ring
        rw [this]; exact mul_nonneg_of_nonpos_of_nonpos h.le dn
    -- up or level one way or the other
    obtain ⟨u, v, hne, huv, hup⟩ : ∃ u v : ℝ, (u ≠ 0 ∨ v ≠ 0) ∧ 0 ≤ m11 * u ^ 2 + 2 * m12 * u * v + m22 * v ^ 2 ∧ 0 ≤ (g1 + m11 * x + m12 * y) * u + (g2 + m12 * x + m22 * y) * v := by
      rcases le_total 0 ((g1 + m11 * x + m12 * y) * u + (g2 + m12 * x + m22 * y) * v) with h | h
      · exact ⟨u, v, hne, huv, h⟩
      · exact ⟨-u, -v, by simpa only [ne_eq, neg_eq_zero] using hne, by linarith [show m11 * (-u) ^ 2 + 2 * m12 * -u * -v + m22 * (-v) ^ 2 = m11 * u ^ 2 + 2 * m12 * u * v + m22 * v ^ 2 by ring], by linarith⟩
    obtain ⟨t, t0, a, b, side⟩ := to_side hx hy hne
    refine le_trans ?_ (sides_most a b side)
    have e : quad g1 g2 m11 m12 m22 (x + t * u) (y + t * v) = quad g1 g2 m11 m12 m22 x y + t * ((g1 + m11 * x + m12 * y) * u + (g2 + m12 * x + m22 * y) * v) + t ^ 2 * (m11 * u ^ 2 + 2 * m12 * u * v + m22 * v ^ 2) / 2 := by unfold quad; ring
    rw [e]
    have := mul_nonneg t0 hup; have := mul_nonneg (sq_nonneg t) huv; linarith

/-! ## Theorem 14, by size -/

/-- **By size**, the powers: `A r^p` with `A ≤ 0` that makes up for a constant at `r0` does so further out. -/
theorem powers_stay {A c r0 r q : ℝ} (hA : A ≤ 0) (h0 : 0 < r0) (hr : r0 ≤ r) (hq : 0 ≤ q) (h : A * r0 ^ q + c ≤ 0) : A * r ^ q + c ≤ 0 := by
  have := mul_le_mul_of_nonpos_left (rpow_le_rpow h0.le hr hq) hA; linarith

/-- **By size**, the exponentials: `P` are the rows with a positive term and `Q` those with a negative one that are counted, whose `c = |c_j|` is at least `m`, and `m` is at least that of every row of `P`; `c0` is the constants, and at least 0. The inequality at `r0` gives it for every `r ≥ r0`. (`F(v) = |v| e^|v|`.) -/
theorem exponentials_stay {α β : Type*} {P : Finset α} {Q : Finset β} {k c : α → ℝ} {l e : β → ℝ} {m c0 r0 r : ℝ} (hk : ∀ i ∈ P, 0 ≤ k i) (hc : ∀ i ∈ P, 0 ≤ c i ∧ c i ≤ m) (hl : ∀ j ∈ Q, 0 ≤ l j) (he : ∀ j ∈ Q, m ≤ e j) (hm : 0 ≤ m) (h0 : 0 < r0) (hr : r0 ≤ r) (hc0 : 0 ≤ c0)
    (h : ∑ i ∈ P, k i * (r0 * c i * exp (r0 * c i)) + c0 - ∑ j ∈ Q, l j * (r0 * e j * exp (r0 * e j)) ≤ 0) : ∑ i ∈ P, k i * (r * c i * exp (r * c i)) + c0 - ∑ j ∈ Q, l j * (r * e j * exp (r * e j)) ≤ 0 := by
  -- all is compared with the growth of the term at `m`
  set ρ := r / r0 * exp ((r - r0) * m) with hρ
  have r1 : 1 ≤ r / r0 := (one_le_div h0).2 hr
  have g : ∀ a, r * a * exp (r * a) = r / r0 * exp ((r - r0) * a) * (r0 * a * exp (r0 * a)) := fun a => by
    rw [show r / r0 * exp ((r - r0) * a) * (r0 * a * exp (r0 * a)) = r / r0 * r0 * a * (exp ((r - r0) * a) * exp (r0 * a)) by ring, ← exp_add, div_mul_cancel₀ _ h0.ne']
    congr 2; ring
  have ρ1 : 1 ≤ ρ := by have : 1 ≤ exp ((r - r0) * m) := one_le_exp (mul_nonneg (by linarith) hm); rw [hρ]; nlinarith
  have up : ∑ i ∈ P, k i * (r * c i * exp (r * c i)) ≤ ρ * ∑ i ∈ P, k i * (r0 * c i * exp (r0 * c i)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    rw [g, show ρ * (k i * (r0 * c i * exp (r0 * c i))) = k i * (ρ * (r0 * c i * exp (r0 * c i))) by ring]
    have c1 := (hc i hi).1
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right ?_ (by positivity)) (hk i hi)
    exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (mul_le_mul_of_nonneg_left (hc i hi).2 (by linarith))) (by linarith)
  have down : ρ * ∑ j ∈ Q, l j * (r0 * e j * exp (r0 * e j)) ≤ ∑ j ∈ Q, l j * (r * e j * exp (r * e j)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j hj => ?_
    rw [g, show ρ * (l j * (r0 * e j * exp (r0 * e j))) = l j * (ρ * (r0 * e j * exp (r0 * e j))) by ring]
    have e1 := hm.trans (he j hj)
    refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right ?_ (by positivity)) (hl j hj)
    exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (mul_le_mul_of_nonneg_left (he j hj) (by linarith))) (by linarith)
  have := mul_nonpos_of_nonneg_of_nonpos (by linarith : 0 ≤ ρ) h
  have : c0 ≤ ρ * c0 := by nlinarith
  linarith

/-- **By size**, what pays for a failure's `v λ' ≤ |v|`: half of its own term. -/
theorem line_paid {c v : ℝ} (hc : 0 < c) (hv : 0 ≤ v) : v * (1 - c * exp v) ≤ max (log (1 / c)) 0 := by
  rcases le_total v (log (1 / c)) with h | h
  · refine le_max_of_le_left (le_trans ?_ h)
    have := mul_nonneg hv (mul_pos hc (exp_pos v)).le; linarith
  · refine le_max_of_le_right (mul_nonpos_of_nonneg_of_nonpos hv ?_)
    rw [log_le_iff_le_exp (by positivity), div_le_iff₀ hc] at h; linarith

/-! ## Theorem 14, by order -/

/-- `T_k`, the sum of the `w` from `k` on, over `0, .., m - 1`. -/
noncomputable def tailSum (w : ℕ → ℝ) (m k : ℕ) : ℝ := ∑ i ∈ Finset.Ico k m, w i

/-- **By order**: with the ages numbered upwards, `f` (the page's `F⁺(v_k)`) not falling and at least 0, `Σ w_k f_k = Σ_k T_k (f_k - f_(k-1))`; and if `T_k ≤ T` for every age up to `j`, for a `T ≤ 0`, and `T_k ≤ 0` for every age with `f_k > 0`, it is at most `T f_j`. -/
theorem by_order {w f : ℕ → ℝ} {m : ℕ} :
    (∑ k ∈ Finset.range m, w k * f k = ∑ k ∈ Finset.range m, tailSum w m k * (f k - if k = 0 then 0 else f (k - 1))) ∧
    ((∀ a b, a ≤ b → f a ≤ f b) → (∀ k, 0 ≤ f k) → (∀ k < m, 0 < f k → tailSum w m k ≤ 0) → ∀ j < m, ∀ T ≤ 0, (∀ k ≤ j, 0 < f k → tailSum w m k ≤ T) → ∑ k ∈ Finset.range m, w k * f k ≤ T * f j) := by
  have abel : ∀ m, ∑ k ∈ Finset.range m, w k * f k = ∑ k ∈ Finset.range m, tailSum w m k * (f k - if k = 0 then 0 else f (k - 1)) := fun m => by
    induction m with
    | zero => simp
    | succ m ih =>
      rw [Finset.sum_range_succ, ih, Finset.sum_range_succ]
      have a : ∀ k ∈ Finset.range m, tailSum w (m + 1) k * (f k - if k = 0 then 0 else f (k - 1)) = tailSum w m k * (f k - if k = 0 then 0 else f (k - 1)) + w m * (f k - if k = 0 then 0 else f (k - 1)) := fun k hk => by
        rw [tailSum, Finset.sum_Ico_succ_top (Finset.mem_range.1 hk).le, ← tailSum]; ring
      rw [Finset.sum_congr rfl a, Finset.sum_add_distrib, ← Finset.mul_sum]
      have t : ∀ n, ∑ k ∈ Finset.range n, (f k - if k = 0 then 0 else f (k - 1)) = if n = 0 then 0 else f (n - 1) := fun n => by
        induction n with
        | zero => simp
        | succ n ih => rw [Finset.sum_range_succ, ih]; simp
      rw [t, tailSum, Finset.sum_Ico_succ_top le_rfl, Finset.Ico_self, Finset.sum_empty, zero_add]; ring
  refine ⟨abel m, fun mono pos neg j hj T hT hTk => ?_⟩
  rw [abel m]
  have step : ∀ k, 0 ≤ f k - if k = 0 then 0 else f (k - 1) := fun k => by
    split_ifs with h
    · rw [sub_zero]; exact pos k
    · linarith [mono (k - 1) k (Nat.sub_le _ _)]
  have zero : ∀ k, f k = 0 → f k - (if k = 0 then 0 else f (k - 1)) = 0 := fun k h => by
    split_ifs with h0
    · rw [h, sub_zero]
    · have := mono (k - 1) k (Nat.sub_le _ _); have := pos (k - 1); linarith
  -- the terms up to `j`, each at most `T` times its step; the others at most 0
  have each : ∀ k ∈ Finset.range m, tailSum w m k * (f k - if k = 0 then 0 else f (k - 1)) ≤ if k ∈ Finset.range (j + 1) then T * (f k - if k = 0 then 0 else f (k - 1)) else 0 := fun k hk => by
    rcases (pos k).eq_or_lt with h | h
    · rw [zero k h.symm]; simp
    · by_cases hkj : k ∈ Finset.range (j + 1)
      · rw [ite_eq_left hkj]
        have := Finset.mem_range.1 hkj
        exact mul_le_mul_of_nonneg_right (hTk k (by omega) h) (step k)
      · rw [ite_eq_right hkj]
        exact mul_nonpos_of_nonpos_of_nonneg (neg k (Finset.mem_range.1 hk) h) (step k)
  refine (Finset.sum_le_sum each).trans (le_of_eq ?_)
  rw [Finset.sum_ite_mem, Finset.inter_eq_right.2 (Finset.range_subset_range.2 hj), ← Finset.mul_sum]
  congr 1
  have t : ∀ n, ∑ k ∈ Finset.range n, (f k - if k = 0 then 0 else f (k - 1)) = if n = 0 then 0 else f (n - 1) := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, ih]; simp
  rw [t]; simp

/-- Where `F` has the exponential, `|v| ≤ 3 + e^(-3) |F|`, `F = |v| e^|v|` in size. -/
theorem line_by_exp (v : ℝ) : |v| ≤ 3 + exp (-3) * (|v| * exp |v|) := by
  have a := abs_nonneg v
  rcases le_total |v| 3 with h | h
  · have := mul_nonneg (exp_pos (-3)).le (mul_nonneg a (exp_pos |v|).le); linarith
  · have : 1 ≤ exp (-3) * exp |v| := by rw [← exp_add]; exact one_le_exp (by linarith)
    nlinarith

/-! ## A cell with the numbers held, and the package's table -/

/-- **A cell with one set of numbers held.** Any `s_i` that cancel the covariates and for which `g_i*` is finite, whether slopes or not, give the ceiling of Theorem 13 without the terms in `D_i`: what the package has for the numbers of `_tempered`, and beside each moving cell. `lead` is any number at least `log b`. -/
theorem cell_held {C : Curve} {K : Law} {D : ι → PartRow p} (hn : ∀ i, 0 ≤ (D i).n) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v) (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v)
    {s : ι → ℝ} (hf : ∀ i, Finite K (D i).part (s i)) (hs : Cancels D s) {θ0 θ : Fin (p + 2) → ℝ} {lb pb : ι → ℝ} (hlb : ∀ i, (D i).part = .exact → ∀ t ∈ Icc (0 : ℝ) 1, lam2 (vOf θ0 (D i).y + t * (vOf θ (D i).y - vOf θ0 (D i).y)) ≤ lb i)
    (hpb : ∀ i, ∀ t ∈ Icc (0 : ℝ) 1, s i * ψ2 (vOf θ0 (D i).y + t * (vOf θ (D i).y - vOf θ0 (D i).y)) ≤ pb i) {lead : ℝ} (hlead : log (θ 0) ≤ lead) :
    let V := fun i => vOf θ (D i).y - vOf θ0 (D i).y
    partLik K C D θ ≤ exactN D * lead + restCeil K C D s θ0 + (∑ i, (D i).n * ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i))
      + 1 / 2 * ∑ i, (D i).n * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2) := by
  intro V
  have N0 : 0 ≤ exactN D := Finset.sum_nonneg fun i _ => by cases (D i).part <;> simp only [le_refl, hn i]
  refine (ceiling_above (C := C) hn hf hs θ).trans ?_
  rw [ceil_eq]
  have lead' := mul_le_mul_of_nonneg_left hlead N0
  suffices restCeil K C D s θ ≤ restCeil K C D s θ0 + (∑ i, (D i).n * ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i))
      + 1 / 2 * ∑ i, (D i).n * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2) by linarith
  rw [restCeil, restCeil, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have ev : vOf θ0 (D i).y + V i = vOf θ (D i).y := by simp only [V]; ring
  have c2 := taylor_le (f := fun v => s i * C.ψ v) (f' := fun v => s i * C.ψ' v) (f'' := fun v => s i * ψ2 v) (x := vOf θ0 (D i).y) (w := V i) (c := pb i) (fun t _ => (C.slope _).const_mul _) (fun t _ => (hψ2 _).const_mul _) (hpb i)
  rw [ev] at c2
  have key : (match (D i).part with | .exact => log (C.ψ' (vOf θ (D i).y)) | _ => 0) + (conj K (D i).part (s i) + s i * C.ψ (vOf θ (D i).y)) ≤
      (match (D i).part with | .exact => log (C.ψ' (vOf θ0 (D i).y)) | _ => 0) + (conj K (D i).part (s i) + s i * C.ψ (vOf θ0 (D i).y)) + ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i)
        + 1 / 2 * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2) := by
    cases hp : (D i).part with
    | exact =>
      have c3 := taylor_le (f := fun v => log (C.ψ' v)) (f' := lam1) (f'' := lam2) (x := vOf θ0 (D i).y) (w := V i) (c := lb i) (fun t _ => hl1 _) (fun t _ => hl2 _) (hlb i hp)
      rw [ev] at c3
      simp only; linarith
    | running => simp only; linarith
    | found => simp only; linarith
  refine (mul_le_mul_of_nonneg_left key (hn i)).trans (le_of_eq ?_)
  cases (D i).part <;> simp only <;> ring

/-- **A cell of the table**: a function is at most the larger of its values at the ends, and 1/8 of the width squared times a bound of its second slope. -/
theorem table_cell {f f' f'' : ℝ → ℝ} {a b M : ℝ} (h1 : ∀ x ∈ Icc a b, HasDerivAt f (f' x) x) (h2 : ∀ x ∈ Icc a b, HasDerivAt f' (f'' x) x) (hM : ∀ x ∈ Icc a b, |f'' x| ≤ M) {x : ℝ} (hx : x ∈ Icc a b) : f x ≤ max (f a) (f b) + M * (b - a) ^ 2 / 8 := by
  have hab := hx.1.trans hx.2
  have M0 : 0 ≤ M := (abs_nonneg _).trans (hM x hx)
  have d1 : ∀ x ∈ Icc a b, HasDerivAt (fun x => f x - M / 2 * ((x - a) * (b - x))) (f' x - M / 2 * (a + b - 2 * x)) x := fun x hx =>
    ((h1 x hx).sub ((((hasDerivAt_id x).sub_const a).mul ((hasDerivAt_id x).const_sub b)).const_mul (M / 2))).congr_deriv (by simp only [id]; ring)
  have mono : MonotoneOn (fun x => f' x - M / 2 * (a + b - 2 * x)) (Icc a b) := by
    have d2 : ∀ x ∈ Icc a b, HasDerivAt (fun x => f' x - M / 2 * (a + b - 2 * x)) (f'' x + M) x := fun x hx =>
      ((h2 x hx).sub ((((hasDerivAt_id x).const_mul 2).const_sub (a + b)).const_mul (M / 2))).congr_deriv (by ring)
    refine monotoneOn_of_deriv_nonneg (convex_Icc a b) (fun x hx => (d2 x hx).continuousAt.continuousWithinAt) (fun x hx => (d2 x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(d2 x (interior_subset hx)).deriv]; linarith [(abs_le.1 (hM x (interior_subset hx))).1]
  have conv : ConvexOn ℝ (Icc a b) (fun x => f x - M / 2 * ((x - a) * (b - x))) := by
    refine MonotoneOn.convexOn_of_deriv (convex_Icc a b) (fun x hx => (d1 x hx).continuousAt.continuousWithinAt) (fun x hx => (d1 x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx y hy h => ?_
    rw [(d1 x (interior_subset hx)).deriv, (d1 y (interior_subset hy)).deriv]; exact mono (interior_subset hx) (interior_subset hy) h
  have := conv.le_max_of_mem_Icc (left_mem_Icc.2 hab) (right_mem_Icc.2 hab) hx
  simp only [sub_self, zero_mul, mul_zero, sub_zero] at this
  have sq : (x - a) * (b - x) ≤ (b - a) ^ 2 / 4 := by nlinarith [sq_nonneg (x - a - (b - x))]
  have := mul_le_mul_of_nonneg_left sq (by linarith : 0 ≤ M / 2)
  linarith

end Surpyval.RegressionsCeilingWays

#print axioms Surpyval.RegressionsCeilingWays.omega_concave_rises
#print axioms Surpyval.RegressionsCeilingWays.omega_below
#print axioms Surpyval.RegressionsCeilingWays.range_bend
#print axioms Surpyval.RegressionsCeilingWays.range_ceiling_odds
#print axioms Surpyval.RegressionsCeilingWays.range_ceiling_haz
#print axioms Surpyval.RegressionsCeilingWays.square_most
#print axioms Surpyval.RegressionsCeilingWays.powers_stay
#print axioms Surpyval.RegressionsCeilingWays.exponentials_stay
#print axioms Surpyval.RegressionsCeilingWays.line_paid
#print axioms Surpyval.RegressionsCeilingWays.by_order
#print axioms Surpyval.RegressionsCeilingWays.line_by_exp
#print axioms Surpyval.RegressionsCeilingWays.cell_held
#print axioms Surpyval.RegressionsCeilingWays.table_cell
