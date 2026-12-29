import SurpyvalProofs.MixtureHighestPeakTurn

/-!
# No peak in a box

Theorem 6 of `docs/proofs/mixture_highest_peak.rst` and "How they are worked out". `F` is the log-likelihood on any space `E`; `Ω` the places with every weight above 0 and every `b > 0`, where alone a peak can be.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakNoPeak

open MixtureHighestPeakTurn

variable {E : Type*} [TopologicalSpace E] {F : E → ℝ} {Ω B : Set E}

/-- A peak: a local maximum with every weight above 0. -/
def Peak (F : E → ℝ) (Ω : Set E) (x : E) : Prop := x ∈ Ω ∧ IsLocalMax F x

/-- "At a peak every first derivative is 0, and the second derivative along every smooth curve through the point is at most 0." -/
lemma peak_curve {x : E} {γ : ℝ → E} {G1 : ℝ → ℝ} {c : ℝ} (hm : IsLocalMax F x) (h0 : γ 0 = x) (hγ : ContinuousAt γ 0) (h1 : ∀ᶠ s in 𝓝 0, HasDerivAt (fun s => F (γ s)) (G1 s) s)
    (h2 : HasDerivAt G1 c 0) : G1 0 = 0 ∧ c ≤ 0 := by
  have m : IsLocalMax (fun s => F (γ s)) 0 := by
    have : Tendsto γ (𝓝 0) (𝓝 x) := by have := hγ.tendsto; rwa [h0] at this
    filter_upwards [this.eventually hm] with s hs
    simpa only [h0] using hs
  have z := m.hasDerivAt_eq_zero h1.self_of_nhds
  refine ⟨z, ?_⟩
  by_contra hc
  push Not at hc
  have t := ((hasDerivAt_iff_tendsto_slope.mp h2).eventually (lt_mem_nhds hc)).filter_mono (nhdsGT_le_nhdsNE 0)
  obtain ⟨e, he, hs⟩ := mem_nhdsGT_iff_exists_Ioo_subset.mp (t.and (h1.filter_mono nhdsWithin_le_nhds))
  have he : (0 : ℝ) < e := he
  have pos (s : ℝ) (h : s ∈ Ioo 0 e) : 0 < G1 s := by
    have := (hs h).1
    rw [slope_def_field, z, sub_zero, sub_zero] at this
    exact (div_pos_iff_of_pos_right h.1).mp this
  have up : StrictMonoOn (fun s => F (γ s)) (Icc 0 (e / 2)) := by
    refine strictMonoOn_of_hasDerivWithinAt_pos (convex_Icc _ _) (f' := G1) (fun s h => ?_) (fun s h => ?_) fun s h => ?_
    · rcases h.1.eq_or_lt with h' | h'
      · rw [← h']; exact h1.self_of_nhds.continuousAt.continuousWithinAt
      · exact (hs ⟨h', h.2.trans_lt (by linarith)⟩).2.continuousAt.continuousWithinAt
    · rw [interior_Icc] at h; exact (hs ⟨h.1, h.2.trans (by linarith)⟩).2.hasDerivWithinAt
    · rw [interior_Icc] at h; exact pos s ⟨h.1, h.2.trans (by linarith)⟩
  obtain ⟨s, h3, h4⟩ := ((m.filter_mono (nhdsWithin_le_nhds (s := Ioi 0))).and (Ioo_mem_nhdsGT (half_pos he))).exists
  exact absurd h3 (not_le.mpr (up (left_mem_Icc.mpr (half_pos he).le) (Ioo_subset_Icc_self h4) h4.1))

/-- **Theorem 6 (a)** of mixture_highest_peak.rst: what every peak has (the limits of Theorems 1, 2 or 4) no place of the box has, so there is no peak in it. -/
theorem no_peak_limits {P : E → Prop} (hP : ∀ x, Peak F Ω x → P x) (hB : ∀ x ∈ B, ¬P x) : ∀ x ∈ B, ¬Peak F Ω x := fun x hx h => hB x hx (hP x h)

/-- **Theorem 6 (b)** of mixture_highest_peak.rst, with its last sentence: the slope of `ℓ` along a direction (or a curve `γ x`) is `u q` with `u > 0`, and `q` is not 0 at any place of the box with every weight above 0. Then there is no peak in it. For the slope itself `u = 1`; where only
part `k` moves `u = w_k`. -/
theorem no_peak_slope {γ : E → ℝ → E} {u q : E → ℝ} (hu : ∀ x ∈ Ω, 0 < u x) (h0 : ∀ x, γ x 0 = x) (hγ : ∀ x, ContinuousAt (γ x) 0) (hd : ∀ x ∈ B ∩ Ω, HasDerivAt (fun s => F (γ x s)) (u x * q x) 0)
    (hq : ∀ x ∈ B ∩ Ω, q x ≠ 0) : ∀ x ∈ B, ¬Peak F Ω x := by
  rintro x hx ⟨hΩ, hm⟩
  have m : IsLocalMax (fun s => F (γ x s)) 0 := by
    have : Tendsto (γ x) (𝓝 0) (𝓝 x) := by have := (hγ x).tendsto; rwa [h0] at this
    filter_upwards [this.eventually hm] with s hs
    simpa only [h0] using hs
  exact hq x ⟨hx, hΩ⟩ ((mul_eq_zero.mp (m.hasDerivAt_eq_zero (hd x ⟨hx, hΩ⟩))).resolve_left (hu x hΩ).ne')

/-- **Theorem 6 (c)** of mixture_highest_peak.rst, with its last sentence: `ℓ` has the second slope `u q₂` along the curve `γ x`, and the first slopes `u p_j` along the curves `η j x`; with some numbers `lam j` `q₂ + ∑ lam_j p_j > 0` at all places of the box with every weight above 0. Then there is no peak in it. -/
theorem no_peak_curve {J : Type*} [Fintype J] {γ : E → ℝ → E} {η : J → E → ℝ → E} {u q₂ : E → ℝ} {p : J → E → ℝ} {G1 : E → ℝ → ℝ} (lam : J → ℝ) (hu : ∀ x ∈ Ω, 0 < u x) (h0 : ∀ x, γ x 0 = x) (hγ : ∀ x, ContinuousAt (γ x) 0)
    (h1 : ∀ x ∈ B ∩ Ω, ∀ᶠ s in 𝓝 0, HasDerivAt (fun s => F (γ x s)) (G1 x s) s) (h2 : ∀ x ∈ B ∩ Ω, HasDerivAt (G1 x) (u x * q₂ x) 0) (e0 : ∀ j x, η j x 0 = x) (hη : ∀ j x, ContinuousAt (η j x) 0)
    (hp : ∀ j, ∀ x ∈ B ∩ Ω, HasDerivAt (fun s => F (η j x s)) (u x * p j x) 0) (hq : ∀ x ∈ B ∩ Ω, 0 < q₂ x + ∑ j, lam j * p j x) : ∀ x ∈ B, ¬Peak F Ω x := by
  rintro x hx ⟨hΩ, hm⟩
  have z (j : J) : p j x = 0 := by
    by_contra h
    exact no_peak_slope (B := {x}) (u := u) (q := p j) hu (e0 j) (hη j) (fun y hy => by obtain ⟨rfl, _⟩ := hy; exact hp j y ⟨hx, hΩ⟩) (fun y hy => by obtain ⟨rfl, _⟩ := hy; exact h) x rfl ⟨hΩ, hm⟩
  have h := hq x ⟨hx, hΩ⟩
  simp only [z, mul_zero, Finset.sum_const_zero, add_zero] at h
  exact absurd (peak_curve hm (h0 x) (hγ x) (h1 x ⟨hx, hΩ⟩) (h2 x ⟨hx, hΩ⟩)).2 (not_le.mpr (mul_pos (hu x hΩ) h))

/-! ## How they are worked out -/

/-- "Let part `k` alone move": with `R = φ / f` a row adds `R h'` to `ℓ' / w` and `R (h'' + h'²) - w R² h'²` to `ℓ'' / w`. `v` is what the other parts give the row. -/
theorem one_part_moves {ι : Type*} [Fintype ι] {H H1 H2 : ι → ℝ → ℝ} {c v : ι → ℝ} {w : ℝ} (hw : 0 < w) (hv : ∀ i, 0 ≤ v i) (d1 : ∀ i s, HasDerivAt (H i) (H1 i s) s) (d2 : ∀ i s, HasDerivAt (H1 i) (H2 i s) s) (s : ℝ) :
    let R := fun i s => exp (H i s) / (w * exp (H i s) + v i)
    HasDerivAt (fun s => ∑ i, c i * log (w * exp (H i s) + v i)) (w * ∑ i, c i * (R i s * H1 i s)) s ∧
      HasDerivAt (fun s => w * ∑ i, c i * (R i s * H1 i s)) (w * ∑ i, c i * (R i s * (H2 i s + H1 i s ^ 2) - w * R i s ^ 2 * H1 i s ^ 2)) s := by
  intro R
  obtain ⟨a, b⟩ := sum_slopes (c := c) hw hv d1 d2 s
  have e (i : ι) (s : ℝ) : w * exp (H i s) / (w * exp (H i s) + v i) = w * R i s := by simp only [R]; ring
  simp only [e] at a b
  constructor
  · refine a.congr_deriv ?_
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  · have f : (fun s => ∑ i, c i * (w * R i s * H1 i s)) = fun s => w * ∑ i, c i * (R i s * H1 i s) := by
      ext s; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [f] at b
    refine b.congr_deriv ?_
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring

/-- `R = 1 / (w + (1 - w) q)`, `q` the ratio of the other density to this one: it falls with `q`, and at a given `q` it goes one way with `w`, up for `q ≥ 1` and down for `q ≤ 1`. -/
theorem ratio_ways {φ ψ w : ℝ} (hφ : 0 < φ) (hψ : 0 < ψ) (h0 : 0 ≤ w) (h1 : w ≤ 1) : φ / (w * φ + (1 - w) * ψ) = 1 / (w + (1 - w) * (ψ / φ)) ∧
    AntitoneOn (fun q : ℝ => 1 / (w + (1 - w) * q)) (Ioi 0) ∧ (∀ q, 1 ≤ q → MonotoneOn (fun w : ℝ => 1 / (w + (1 - w) * q)) (Icc 0 1)) ∧
      ∀ q, 0 < q → q ≤ 1 → AntitoneOn (fun w : ℝ => 1 / (w + (1 - w) * q)) (Icc 0 1) := by
  have pos {w q : ℝ} (hw : w ∈ Icc (0 : ℝ) 1) (hq : 0 < q) : 0 < w + (1 - w) * q := by
    rcases hw.1.eq_or_lt with h | h
    · rw [← h]; simpa using hq
    · exact add_pos_of_pos_of_nonneg h (mul_nonneg (by linarith [hw.2]) hq.le)
  refine ⟨?_, fun p hp q hq hpq => ?_, fun q hq u hu v hv huv => ?_, fun q hq0 hq u hu v hv huv => ?_⟩
  · have := pos ⟨h0, h1⟩ (div_pos hψ hφ)
    have h : w * φ + (1 - w) * ψ = φ * (w + (1 - w) * (ψ / φ)) := by field_simp
    rw [h, div_mul_eq_div_div, div_self hφ.ne']
  · exact one_div_le_one_div_of_le (pos ⟨h0, h1⟩ hp) (by have := mul_le_mul_of_nonneg_left hpq (sub_nonneg.mpr h1); linarith)
  · exact one_div_le_one_div_of_le (pos hv (by linarith)) (by have := mul_le_mul_of_nonneg_right huv (sub_nonneg.mpr hq); linarith)
  · exact one_div_le_one_div_of_le (pos hu hq0) (by have := mul_le_mul_of_nonneg_right huv (sub_nonneg.mpr hq); linarith)

/-- A term `A R - C R²`, `C ≥ 0`, is lowest at an end of the range of `R`. -/
lemma lowest_end {A C R R₀ R₁ : ℝ} (hC : 0 ≤ C) (h0 : R₀ ≤ R) (h1 : R ≤ R₁) : min (A * R₀ - C * R₀ ^ 2) (A * R₁ - C * R₁ ^ 2) ≤ A * R - C * R ^ 2 := by
  by_contra h
  push Not at h
  obtain ⟨a, b⟩ := lt_min_iff.mp h
  -- `(R - R₀) (A - C (R + R₀)) < 0` and `(R₁ - R) (A - C (R + R₁)) > 0`
  have a' : (R - R₀) * (A - C * (R + R₀)) < 0 := by linarith
  have b' : 0 < (R₁ - R) * (A - C * (R + R₁)) := by linarith
  have a2 : A - C * (R + R₀) < 0 := by
    by_contra hc; push Not at hc
    linarith [mul_nonneg (sub_nonneg.mpr h0) hc]
  have b2 : 0 < A - C * (R + R₁) := by
    by_contra hc; push Not at hc
    linarith [mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr h1) hc]
  linarith [mul_le_mul_of_nonneg_left (h0.trans h1) hC]

/-- "The second term, with bounds for its three coefficients, is lowest at an end of the range of `R`." -/
theorem second_term_floor {R R₀ R₁ h1 h2 w A C : ℝ} (hR : 0 ≤ R₀) (r0 : R₀ ≤ R) (r1 : R ≤ R₁) (hA : A ≤ h2 + h1 ^ 2) (hw : 0 ≤ w) (hC : w * h1 ^ 2 ≤ C) :
    min (A * R₀ - C * R₀ ^ 2) (A * R₁ - C * R₁ ^ 2) ≤ R * (h2 + h1 ^ 2) - w * R ^ 2 * h1 ^ 2 := by
  have C0 : 0 ≤ C := (mul_nonneg hw (sq_nonneg _)).trans hC
  have := lowest_end (A := A) C0 r0 r1
  have a := mul_le_mul_of_nonneg_left hA (hR.trans r0)
  have b := mul_le_mul_of_nonneg_left hC (sq_nonneg R)
  linarith

/-- Two numbers that move, `log (w e^A + (1 - w) e^B)`: with the share `r` the slope is `r A' + (1 - r) B'` and the second slope `r A'' + (1 - r) B'' + r (1 - r) (A' - B')²`. -/
lemma two_move {A B A1 B1 A2 B2 : ℝ → ℝ} {w : ℝ} (hw0 : 0 < w) (hw1 : w < 1) (a : ∀ s, HasDerivAt A (A1 s) s) (b : ∀ s, HasDerivAt B (B1 s) s) (a' : ∀ s, HasDerivAt A1 (A2 s) s) (b' : ∀ s, HasDerivAt B1 (B2 s) s) (s : ℝ) :
    let r := fun s => w * exp (A s) / (w * exp (A s) + (1 - w) * exp (B s))
    HasDerivAt (fun s => log (w * exp (A s) + (1 - w) * exp (B s))) (r s * A1 s + (1 - r s) * B1 s) s ∧
      HasDerivAt (fun s => r s * A1 s + (1 - r s) * B1 s) (r s * A2 s + (1 - r s) * B2 s + r s * (1 - r s) * (A1 s - B1 s) ^ 2) s := by
  intro r
  have w1 : 0 < 1 - w := by linarith
  have p (s : ℝ) : 0 < w * exp (A s) + (1 - w) * exp (B s) := by positivity
  have da (s : ℝ) := (a s).exp.const_mul w
  have dv (s : ℝ) : HasDerivAt (fun s => w * exp (A s) + (1 - w) * exp (B s)) (w * (exp (A s) * A1 s) + (1 - w) * (exp (B s) * B1 s)) s := (da s).add ((b s).exp.const_mul (1 - w))
  have dr : HasDerivAt r (r s * (1 - r s) * (A1 s - B1 s)) s := ((da s).div (dv s) (p s).ne').congr_deriv (by have := (p s).ne'; simp only [r]; field_simp; ring)
  refine ⟨((dv s).log (p s).ne').congr_deriv (by have := (p s).ne'; simp only [r]; field_simp; ring), ?_⟩
  exact ((dr.mul (a' s)).add ((dr.const_sub 1).mul (b' s))).congr_deriv (by ring)

/-- "If both parts and the logit of the weight move": the weight is `p = w e^(e s) / (w e^(e s) + 1 - w)`, so `p = w` at `s = 0`. A row adds `r h₁'' + (1 - r) h₂'' + r (1 - r) (e + h₁' - h₂')²` to the second slope, and the weights take off `N w (1 - w) e²`. -/
theorem all_moves {ι : Type*} [Fintype ι] {A B A1 B1 A2 B2 : ι → ℝ → ℝ} {n : ι → ℝ} {w : ℝ} (e : ℝ) (hw0 : 0 < w) (hw1 : w < 1) (a : ∀ i s, HasDerivAt (A i) (A1 i s) s) (b : ∀ i s, HasDerivAt (B i) (B1 i s) s) (a' : ∀ i s, HasDerivAt (A1 i) (A2 i s) s)
    (b' : ∀ i s, HasDerivAt (B1 i) (B2 i s) s) :
    let p := fun s : ℝ => w * exp (e * s) / (w * exp (e * s) + (1 - w))
    let r := fun i s => p s * exp (A i s) / (p s * exp (A i s) + (1 - p s) * exp (B i s))
    p 0 = w ∧ ∃ G1 : ℝ → ℝ, (∀ s, HasDerivAt (fun s => ∑ i, n i * log (p s * exp (A i s) + (1 - p s) * exp (B i s))) (G1 s) s) ∧
      HasDerivAt G1 (∑ i, n i * (r i 0 * A2 i 0 + (1 - r i 0) * B2 i 0 + r i 0 * (1 - r i 0) * (e + A1 i 0 - B1 i 0) ^ 2) - (∑ i, n i) * (w * (1 - w) * e ^ 2)) 0 := by
  intro p r
  have w1 : 0 < 1 - w := by linarith
  have q (s : ℝ) : 0 < w * exp (e * s) + (1 - w) := by positivity
  have p0 : p 0 = w := by simp [p]
  refine ⟨p0, ?_⟩
  have le (s : ℝ) : HasDerivAt (fun s => e * s) e s := by simpa using (hasDerivAt_id' s).const_mul e
  have z (s : ℝ) : HasDerivAt (fun _ : ℝ => (0 : ℝ)) 0 s := hasDerivAt_const s 0
  -- the weights' own term
  have W (s : ℝ) := two_move (A := fun s => e * s) (B := fun _ => 0) (A1 := fun _ => e) (B1 := fun _ => 0) (A2 := fun _ => 0) (B2 := fun _ => 0) hw0 hw1 le z (fun s => hasDerivAt_const s e) z s
  have M (i : ι) (s : ℝ) := two_move (A := fun s => e * s + A i s) (B := B i) (A1 := fun s => e + A1 i s) (B1 := B1 i) (A2 := A2 i) (B2 := B2 i) hw0 hw1 (fun s => (le s).add (a i s)) (b i) (fun s => (a' i s).const_add e) (b' i) s
  simp only [exp_zero, mul_one] at W
  have d1 (s : ℝ) := (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((M i s).1.sub (W s).1).const_mul (n i))
  have d2 := (HasDerivAt.fun_sum fun i (_ : i ∈ Finset.univ) => ((M i 0).2.sub (W 0).2).const_mul (n i))
  -- the same function
  have num (i : ι) (s : ℝ) : p s * exp (A i s) + (1 - p s) * exp (B i s) = (w * exp (e * s + A i s) + (1 - w) * exp (B i s)) / (w * exp (e * s) + (1 - w)) := by
    have := (q s).ne'; simp only [p, exp_add]; field_simp; ring
  have same (s : ℝ) : ∑ i, n i * log (p s * exp (A i s) + (1 - p s) * exp (B i s)) = ∑ i, n i * (log (w * exp (e * s + A i s) + (1 - w) * exp (B i s)) - log (w * exp (e * s) + (1 - w))) :=
    Finset.sum_congr rfl fun i _ => by rw [num, log_div (by positivity) (q s).ne']
  refine ⟨_, fun s => (d1 s).congr_of_eventuallyEq (Eventually.of_forall same), d2.congr_deriv ?_⟩
  rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [r, p0, mul_zero, exp_zero, zero_add, mul_one, add_sub_cancel, div_one]
  ring

/-- That term too is lowest at an end of the range of the share, with bounds for the three: `α ≤ h₁''`, `β ≤ h₂''` and `κ ≤ (e + h₁' - h₂')²`, `κ ≥ 0`. -/
theorem share_term_floor {r r₀ r₁ x y z α β κ : ℝ} (hr : 0 ≤ r₀) (h0 : r₀ ≤ r) (h1 : r ≤ r₁) (hr1 : r₁ ≤ 1) (hα : α ≤ x) (hβ : β ≤ y) (hκ : 0 ≤ κ) (hz : κ ≤ z ^ 2) :
    min (r₀ * α + (1 - r₀) * β + r₀ * (1 - r₀) * κ) (r₁ * α + (1 - r₁) * β + r₁ * (1 - r₁) * κ) ≤ r * x + (1 - r) * y + r * (1 - r) * z ^ 2 := by
  have e (r : ℝ) : r * α + (1 - r) * β + r * (1 - r) * κ = β + ((α - β + κ) * r - κ * r ^ 2) := by ring
  rw [e, e, min_add_add_left]
  have h := lowest_end (A := α - β + κ) hκ h0 h1
  have r0 : 0 ≤ r := hr.trans h0
  have r2 : 0 ≤ 1 - r := by linarith
  have a := mul_le_mul_of_nonneg_left hα r0
  have b := mul_le_mul_of_nonneg_left hβ r2
  have c := mul_le_mul_of_nonneg_left hz (mul_nonneg r0 r2)
  linarith [e r]

end Surpyval.MixtureHighestPeakNoPeak

#print axioms Surpyval.MixtureHighestPeakNoPeak.no_peak_limits
#print axioms Surpyval.MixtureHighestPeakNoPeak.no_peak_slope
#print axioms Surpyval.MixtureHighestPeakNoPeak.no_peak_curve
#print axioms Surpyval.MixtureHighestPeakNoPeak.one_part_moves
#print axioms Surpyval.MixtureHighestPeakNoPeak.ratio_ways
#print axioms Surpyval.MixtureHighestPeakNoPeak.second_term_floor
#print axioms Surpyval.MixtureHighestPeakNoPeak.all_moves
#print axioms Surpyval.MixtureHighestPeakNoPeak.share_term_floor
