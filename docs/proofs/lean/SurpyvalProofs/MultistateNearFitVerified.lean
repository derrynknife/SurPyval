import SurpyvalProofs.MultistateNearFitConcave
import SurpyvalProofs.MultistateLawsContinuous

/-!
# Causes with a law each, and windows: what follows from Theorem 23

Of `docs/proofs/multistate.rst`, the two paragraphs after the theorem. The bounds on the changes: for a concave function of `z`, and for its slope; and that minus the
second derivative of the laws that SurPyval uses here is over an interval least at one of its ends. Then: where the bounds of the rows add to something not below 0 in any direction,
`ℓ` is concave near the fit; what is as good as the fit is then near it, there is a best answer, and the fit is below it by no more than the ceiling there.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateRatio

open FirstPageLaw FirstPageFamilies FirstPageLooked MultistateLaws

/-! ## The laws -/

/-- The Weibull, the Gumbel, the Exponential and the Rayleigh. -/
lemma tame_smallest : Tame FirstPageMembers.smallest fun w => -exp w where
  piece := by
    refine ⟨FirstPageMembers.smallest.slope, fun w => ((hasDerivAt_exp w).const_sub 1), by fun_prop, fun Z => ⟨1 + exp Z, by positivity, fun w hw => ?_⟩⟩
    have h1 := exp_le_exp.mpr hw
    have h2 := exp_pos w
    have h3 := abs_nonneg w
    have h4 : 1 + exp Z ≤ (1 + exp Z) * (1 + |w|) := le_mul_of_one_le_right (by positivity) (by linarith)
    refine ⟨?_, ?_⟩
    · show |1 - exp w| ≤ _
      exact (abs_le.mpr ⟨by linarith [exp_pos Z], by linarith [exp_pos Z]⟩ : |1 - exp w| ≤ 1 + exp Z).trans h4
    · rw [abs_neg, abs_of_pos h2]; linarith

/-- The LogNormal and the Normal. -/
lemma tame_normal : Tame FirstPageMembers.normal fun _ => -1 where
  piece := by
    refine ⟨FirstPageMembers.normal.slope, fun w => hasDerivAt_neg w, continuous_const, fun Z => ⟨1, zero_le_one, fun w _ => ⟨?_, ?_⟩⟩⟩
    · show |-w| ≤ _; rw [abs_neg]; linarith [abs_nonneg w]
    · rw [abs_neg, abs_one]; linarith [abs_nonneg w]

/-- The LogLogistic and the Logistic. -/
lemma tame_logistic : Tame FirstPageMembers.logistic fun w => -2 * (exp w / (1 + exp w) ^ 2) where
  piece := by
    have p : ∀ w : ℝ, 0 < 1 + exp w := fun w => by positivity
    have q : ∀ w : ℝ, 0 < exp w / (1 + exp w) ∧ exp w / (1 + exp w) < 1 := fun w =>
      ⟨by positivity, by rw [div_lt_one (p w)]; linarith⟩
    refine ⟨FirstPageMembers.logistic.slope, fun w => ?_, ?_, fun Z => ⟨2, by norm_num, fun w _ => ⟨?_, ?_⟩⟩⟩
    · have := (((hasDerivAt_exp w).div ((hasDerivAt_exp w).const_add 1) (p w).ne').const_mul 2).const_sub 1
      refine this.congr_deriv ?_
      have := (p w).ne'
      field_simp; ring
    · exact continuous_const.mul (continuous_exp.div ((continuous_const.add continuous_exp).pow 2) fun w => (pow_pos (p w) 2).ne')
    · show |1 - 2 * (exp w / (1 + exp w))| ≤ _
      have : |1 - 2 * (exp w / (1 + exp w))| ≤ 1 := abs_le.mpr ⟨by linarith [(q w).2], by linarith [(q w).1]⟩
      linarith [abs_nonneg w]
    · have h1 : exp w / (1 + exp w) ^ 2 ≤ 1 := by
        rw [div_le_one (pow_pos (p w) 2)]; nlinarith [exp_pos w]
      have h2 : 0 < exp w / (1 + exp w) ^ 2 := by have := p w; positivity
      rw [abs_mul, abs_of_pos h2]; norm_num; linarith [abs_nonneg w]

/-! ## The changes -/

/-- A concave function of `z` changes over `z ± d` by at most the larger of `|h'(z)| d` and `h(z) - min h(z ± d)`. -/
theorem concave_change {h h' : ℝ → ℝ} (hd : ∀ w, HasDerivAt h (h' w) w) (ha : Antitone h') {z z' d : ℝ} (hz : |z' - z| ≤ d) :
    |h z' - h z| ≤ max (|h' z| * d) (h z - min (h (z - d)) (h (z + d))) := by
  have hc : ConcaveOn ℝ univ h := AntitoneOn.concaveOn_of_deriv convex_univ (fun w _ => (hd w).continuousAt.continuousWithinAt)
    (fun w _ => (hd w).differentiableAt.differentiableWithinAt) fun x _ y _ hxy => by rw [(hd x).deriv, (hd y).deriv]; exact ha hxy
  obtain ⟨h1, h2⟩ := abs_le.mp hz
  refine abs_le.mpr ⟨?_, ?_⟩
  · -- a concave function is least at an end
    have h3 : min (h (z - d)) (h (z + d)) ≤ h z' := by
      have hmem : z' ∈ segment ℝ (z - d) (z + d) := by rw [segment_eq_Icc (by linarith)]; exact ⟨by linarith, by linarith⟩
      exact hc.ge_on_segment (mem_univ _) (mem_univ _) hmem
    linarith [le_max_right (|h' z| * d) (h z - min (h (z - d)) (h (z + d)))]
  · have h3 := GeneralBest.le_tangent hc (mem_univ z) (mem_univ z') (m := h' z * (z' - z)) (by
      have h5 : HasDerivAt (fun t : ℝ => z + t • (z' - z)) (z' - z) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (z' - z)).const_add z
      have h6 : HasDerivAt h (h' z) (z + (0 : ℝ) • (z' - z)) := by simpa using hd z
      exact h6.comp (0 : ℝ) h5)
    have h4 : h' z * (z' - z) ≤ |h' z| * d := by
      refine (le_abs_self _).trans ?_
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left hz (abs_nonneg _)
    linarith [le_max_left (|h' z| * d) (h z - min (h (z - d)) (h (z + d)))]

/-- Its slope, which falls, changes by at most the larger of its changes at `z ± d`. -/
theorem slope_change {h' : ℝ → ℝ} (ha : Antitone h') {z z' d : ℝ} (hz : |z' - z| ≤ d) :
    |h' z' - h' z| ≤ max |h' (z - d) - h' z| |h' (z + d) - h' z| := by
  obtain ⟨h1, h2⟩ := abs_le.mp hz
  have h3 := ha (show z - d ≤ z' by linarith)
  have h4 := ha (show z' ≤ z + d by linarith)
  refine abs_le.mpr ⟨?_, ?_⟩
  · linarith [le_max_right |h' (z - d) - h' z| |h' (z + d) - h' z|, neg_abs_le (h' (z + d) - h' z)]
  · linarith [le_max_left |h' (z - d) - h' z| |h' (z + d) - h' z|, le_abs_self (h' (z - d) - h' z)]

/-- Over any interval the function is least at one of the ends. -/
def LeastAtEnds (f : ℝ → ℝ) : Prop := ∀ x y w, x ≤ w → w ≤ y → min (f x) (f y) ≤ f w

lemma Monotone.leastAtEnds {f : ℝ → ℝ} (h : Monotone f) : LeastAtEnds f := fun _ _ _ hx _ => (min_le_left _ _).trans (h hx)

lemma smallest_density_ends : LeastAtEnds fun w => -(-exp w) := Monotone.leastAtEnds fun _ _ h => by simpa using exp_le_exp.mpr h

lemma normal_density_ends : LeastAtEnds fun _ => -(-1 : ℝ) := Monotone.leastAtEnds fun _ _ _ => le_rfl

lemma smallest_survival_ends : LeastAtEnds fun w => -s₂ FirstPageMembers.smallest w := by
  refine Monotone.leastAtEnds ?_
  have : (fun w => -s₂ FirstPageMembers.smallest w) = exp := funext fun w => by
    have hF : 1 - FirstPageMembers.smallest.F w = exp (-exp w) := by simp [FirstPageMembers.smallest]
    have hφ : FirstPageMembers.smallest.φ w = exp w * exp (-exp w) := by
      show exp (w - exp w) = _; rw [sub_eq_add_neg, exp_add]
    have hh : FirstPageMembers.smallest.h' w = 1 - exp w := rfl
    unfold s₂
    rw [hF, hφ, hh, neg_neg]
    have := (exp_pos (-exp w)).ne'
    field_simp; ring
  rw [this]; exact exp_monotone

/-- `e^w / (1 + e^w)^2` rises to `w = 0` and falls after it. -/
lemma logistic_curve_ends {c : ℝ} (hc : 0 ≤ c) : LeastAtEnds fun w => c * (exp w / (1 + exp w) ^ 2) := by
  have up : ∀ x w : ℝ, x ≤ w → w ≤ 0 → exp x / (1 + exp x) ^ 2 ≤ exp w / (1 + exp w) ^ 2 := fun x w h1 h2 => by
    have h3 := exp_le_exp.mpr h1
    have h4 : exp w ≤ 1 := exp_le_one_iff.mpr h2
    have h5 := exp_pos x
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (sub_nonneg.mpr h3) (sub_nonneg.mpr (show exp x * exp w ≤ 1 by nlinarith))]
  have even : ∀ w : ℝ, exp (-w) / (1 + exp (-w)) ^ 2 = exp w / (1 + exp w) ^ 2 := fun w => by
    rw [exp_neg]; have := exp_pos w; field_simp; ring
  intro x y w hx hy
  rcases le_total w 0 with h | h
  · exact (min_le_left _ _).trans (mul_le_mul_of_nonneg_left (up x w hx h) hc)
  · refine (min_le_right _ _).trans (mul_le_mul_of_nonneg_left ?_ hc)
    rw [← even y, ← even w]
    exact up (-y) (-w) (by linarith) (by linarith)

lemma logistic_density_ends : LeastAtEnds fun w => -(-2 * (exp w / (1 + exp w) ^ 2)) := by
  have := logistic_curve_ends (c := 2) (by norm_num)
  simpa using this

lemma logistic_survival_ends : LeastAtEnds fun w => -s₂ FirstPageMembers.logistic w := by
  have e : (fun w => -s₂ FirstPageMembers.logistic w) = fun w => 1 * (exp w / (1 + exp w) ^ 2) := funext fun w => by
    have hw := exp_pos w
    have hF : 1 - FirstPageMembers.logistic.F w = 1 / (1 + exp w) := by
      have : FirstPageMembers.logistic.F w = LS.logisF 0 1 w := rfl
      rw [this, LS.logisF]
      simp only [sub_zero, div_one, exp_neg]
      field_simp; ring
    have hφ : FirstPageMembers.logistic.φ w = exp w / (1 + exp w) ^ 2 := by
      show exp (w - 2 * log (1 + exp w)) = _
      rw [exp_sub, two_mul, exp_add, exp_log (by positivity), sq]
    have hh : FirstPageMembers.logistic.h' w = 1 - 2 * (exp w / (1 + exp w)) := rfl
    unfold s₂
    rw [hF, hφ, hh, neg_neg]
    field_simp; ring
  rw [e]; exact logistic_curve_ends zero_le_one

/-- **For the survival of a Normal it rises** (Sampford's inequality): minus the second derivative of the log of the survival, `λ (λ - w)` with the hazard `λ`. -/
theorem normal_survival_rises : StrictMono fun w => -s₂ FirstPageMembers.normal w := by
  set N := FirstPageMembers.normal
  set S : ℝ → ℝ := fun w => 1 - N.F w
  have hS : ∀ w, 0 < S w := fun w => sub_pos.mpr (N.F_lt_one w)
  have hφ := N.φ_pos
  have hh : ∀ w, N.h' w = -w := fun _ => rfl
  have dS : ∀ w, HasDerivAt S (-N.φ w) w := fun w => (N.hasDeriv_F w).const_sub 1
  have dφ : ∀ w, HasDerivAt N.φ (-(w * N.φ w)) w := fun w => (N.hasDeriv_φ w).congr_deriv (by rw [hh]; ring)
  -- `φ - w S` is above 0
  set G : ℝ → ℝ := fun w => N.φ w - w * S w
  have hG : ∀ w, 0 < G w := fun w => by
    have := N.rise_top w
    rw [hh] at this
    simp only [G, S]; linarith
  have dG : ∀ w, HasDerivAt G (-S w) w := fun w => by
    refine ((dφ w).sub ((hasDerivAt_id w).mul (dS w))).congr_deriv ?_
    simp only [id]; ring
  -- `N₀ = (2 G² + w G S - S²) S e^{w²}` falls strictly, to 0
  set P : ℝ → ℝ := fun w => (2 * G w ^ 2 + w * G w * S w - S w ^ 2) * S w * exp (w ^ 2)
  have dP : ∀ w, HasDerivAt P (-(2 * G w ^ 3) * exp (w ^ 2)) w := fun w => by
    have h1 := ((dG w).pow 2).const_mul 2
    have h2 := ((hasDerivAt_id w).mul (dG w)).mul (dS w)
    have h3 := (dS w).pow 2
    have h4 : HasDerivAt (fun w : ℝ => exp (w ^ 2)) (exp (w ^ 2) * (2 * w)) w := by
      simpa using ((hasDerivAt_id w).pow 2).exp
    refine ((((h1.add h2).sub h3).mul (dS w)).mul h4).congr_deriv ?_
    have eφ : N.φ w = G w + w * S w := by simp only [G]; ring
    simp only [Pi.add_apply, Pi.sub_apply, Pi.mul_apply, Pi.pow_apply, id, eφ]
    push_cast
    ring
  have fall : StrictAnti P := strictAnti_of_hasDerivAt_neg dP fun w => by
    have := pow_pos (hG w) 3
    have := exp_pos (w ^ 2)
    nlinarith [mul_pos (pow_pos (hG w) 3) (exp_pos (w ^ 2))]
  have lim : Tendsto P atTop (𝓝 0) := by
    -- the density is `e^{-w²/2} / √(2π)`
    have eφ : ∀ w, N.φ w ^ 3 * exp (w ^ 2) = (√(2 * π))⁻¹ ^ 3 * exp (-(w ^ 2 / 2)) := fun w => by
      have h1 : N.φ w = (√(2 * π))⁻¹ * exp (-w ^ 2 / 2) := by
        show exp (-w ^ 2 / 2 - log √(2 * π)) = _
        rw [exp_sub, exp_log (sqrt_pos.mpr (by positivity))]; ring
      rw [h1, mul_pow, mul_assoc, ← exp_natCast_mul, ← exp_add]; congr 2; push_cast; ring
    have small : Tendsto (fun w : ℝ => (w + 3) * ((√(2 * π))⁻¹ ^ 3 * exp (-(w ^ 2 / 2)))) atTop (𝓝 0) := by
      have h1 : Tendsto (fun w : ℝ => (√(2 * π))⁻¹ ^ 3 * ((w + 3) ^ (1 : ℝ) * exp (-(1 / 2) * (w + 3)) * exp (3 / 2))) atTop (𝓝 0) := by
        have h2 := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 1 (1 / 2) (by norm_num)).comp (tendsto_atTop_add_const_right atTop (3 : ℝ) tendsto_id)
        have h3 := (h2.mul_const (exp (3 / 2))).const_mul ((√(2 * π))⁻¹ ^ 3)
        simpa using h3
      refine squeeze_zero' ?_ ?_ h1
      · filter_upwards [eventually_ge_atTop 1] with w hw
        have : (0 : ℝ) ≤ w + 3 := by linarith
        positivity
      · filter_upwards [eventually_ge_atTop 1] with w hw
        have h2 : exp (-(w ^ 2 / 2)) ≤ exp (-(1 / 2) * (w + 3)) * exp (3 / 2) := by
          rw [← exp_add]; exact exp_le_exp.mpr (by nlinarith)
        have h3 : (0 : ℝ) ≤ w + 3 := by linarith
        rw [rpow_one, mul_left_comm, mul_assoc (w + 3)]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h2 h3) (by positivity)
    refine squeeze_zero_norm' ?_ small
    filter_upwards [eventually_ge_atTop 1] with w hw
    have h1 : S w ≤ N.φ w := by
      have := hG w; simp only [G] at this; nlinarith [hS w]
    have h2 : G w ≤ N.φ w := by simp only [G]; nlinarith [hS w]
    have h3 := (hG w).le
    have h4 := (hS w).le
    have h5 := (hφ w).le
    rw [← eφ, ← mul_assoc, Real.norm_eq_abs, abs_mul, abs_of_pos (exp_pos _)]
    refine mul_le_mul_of_nonneg_right ?_ (exp_pos _).le
    have g1 : G w ^ 2 * S w ≤ N.φ w ^ 3 := by
      calc G w ^ 2 * S w ≤ N.φ w ^ 2 * N.φ w := mul_le_mul (pow_le_pow_left₀ h3 h2 2) h1 h4 (by positivity)
        _ = _ := by ring
    have g2 : G w * S w * S w ≤ N.φ w ^ 3 := by
      calc G w * S w * S w ≤ N.φ w * N.φ w * N.φ w := mul_le_mul (mul_le_mul h2 h1 h4 h5) h1 h4 (by positivity)
        _ = _ := by ring
    have g3 : S w ^ 3 ≤ N.φ w ^ 3 := pow_le_pow_left₀ h4 h1 3
    have p1 : 0 ≤ G w ^ 2 * S w := by positivity
    have p2 : 0 ≤ G w * S w * S w := by positivity
    have p3 : 0 ≤ S w ^ 3 := by positivity
    have e1 : (2 * G w ^ 2 + w * G w * S w - S w ^ 2) * S w = 2 * (G w ^ 2 * S w) + w * (G w * S w * S w) - S w ^ 3 := by ring
    rw [e1]
    have hw0 : (0 : ℝ) ≤ w := by linarith
    have q2 := mul_le_mul_of_nonneg_left g2 hw0
    have q2' := mul_nonneg hw0 p2
    have q0 : 0 ≤ N.φ w ^ 3 := by positivity
    exact abs_le.mpr ⟨by nlinarith, by nlinarith⟩
  have hP : ∀ w, 0 < P w := fun w => by
    have h1 := fall (lt_add_one w)
    have h2 : 0 ≤ P (w + 1) := le_of_tendsto lim (by filter_upwards [eventually_ge_atTop (w + 1)] with x hx using fall.antitone hx)
    linarith
  -- the function in question, and its slope
  have eT : (fun w => -s₂ N w) = fun w => N.φ w * G w / S w ^ 2 := funext fun w => by
    have := (hS w).ne'
    unfold s₂
    rw [hh, neg_neg]
    simp only [G, S] at this ⊢
    field_simp; ring
  rw [eT]
  refine strictMono_of_hasDerivAt_pos (f' := fun w => N.φ w * (2 * G w ^ 2 + w * G w * S w - S w ^ 2) / S w ^ 3) (fun w => ?_) fun w => ?_
  · have hs := (hS w).ne'
    refine (((dφ w).mul (dG w)).div ((dS w).pow 2) (pow_pos (hS w) 2).ne').congr_deriv ?_
    have eφ : N.φ w = G w + w * S w := by simp only [G]; ring
    simp only [Pi.mul_apply, Pi.pow_apply, eφ]
    field_simp
    push_cast
    ring
  · have h1 := hP w
    simp only [P] at h1
    have h2 := (mul_pos_iff_of_pos_right (hS w)).mp ((mul_pos_iff_of_pos_right (exp_pos _)).mp h1)
    exact div_pos (mul_pos (hφ w) h2) (pow_pos (hS w) 3)

lemma normal_survival_ends : LeastAtEnds fun w => -s₂ FirstPageMembers.normal w := Monotone.leastAtEnds normal_survival_rises.monotone

/-! ## The rows that are not windows, and the whole -/

section
variable {E : Type*} [AddCommGroup E] [Module ℝ E] {K : Type*} [Fintype K] [DecidableEq K] {m : ℕ}

lemma slopes_near (D : Setting E K m) {θ : E} (hθ : θ ∈ D.Slopes) (v : E) : ∀ᶠ t in 𝓝 (0 : ℝ), θ + t • v ∈ D.Slopes := by
  have : ∀ j, ∀ᶠ t in 𝓝 (0 : ℝ), 0 < D.b j (θ + t • v) := fun j => by
    simp only [affine_line]
    have h3 : Tendsto (fun t : ℝ => D.b j θ + t * (D.b j).linear v) (𝓝 0) (𝓝 (D.b j θ + 0 * (D.b j).linear v)) := (tendsto_id.mul_const _).const_add _
    rw [zero_mul, add_zero] at h3
    exact h3.eventually (lt_mem_nhds (hθ j))
  exact eventually_all.mpr this

/-- A failure at a known age `y`: minus its second derivative along `v` is that of the pieces at the place of `y`, and `(v_b / b_k) ^ 2`. -/
theorem near_fit_exact (D : Setting E K m) {h₂ : K → ℝ → ℝ} (hL : ∀ j, Tame (D.L j) (h₂ j)) (i : Fin m) (k : K) {y : ℝ} (hy : start D.c < (y : EReal)) {θ : E}
    (hθ : θ ∈ D.Slopes) (v : E) :
    Bends (fun θ => log (chance (D.laws i θ) (.at y k))) θ v (((D.b k).linear v / D.b k θ) ^ 2 + -D.g₂ h₂ i k v θ (D.c.at y)) := by
  have piece : ∀ j, Piece (qOf D.L k j) (q₁Of D.L k j) (q₂Of D.L h₂ k j) := fun j => by
    unfold qOf q₁Of q₂Of; split_ifs; exacts [(hL j).piece, survival_piece (hL j)]
  have hg : Bends (fun θ => D.g i k θ (D.c.at y)) θ v (-D.g₂ h₂ i k v θ (D.c.at y)) := by
    have h1 := Bends.sum (θ := θ) (v := v) Finset.univ fun j _ => (piece j).bends (zAt (D.a i j) (D.b j) (D.c.at y)) θ v
    have e : ∑ j, -q₂Of D.L h₂ k j (zAt (D.a i j) (D.b j) (D.c.at y) θ) * (zAt (D.a i j) (D.b j) (D.c.at y)).linear v ^ 2 = -D.g₂ h₂ i k v θ (D.c.at y) := by
      unfold Setting.g₂
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      have : (zAt (D.a i j) (D.b j) (D.c.at y)).linear v = (D.b j).linear v * D.c.at y + (D.a i j).linear v := by
        simp [zAt, mul_comm]
      rw [this, zAt_apply]; ring
    rw [e] at h1
    refine h1.congr (Eventually.of_forall fun t => ?_)
    unfold Setting.g; simp only [zAt_apply]
  have h3 := ((log_bends (D.b k) (hθ k) v).add hg).add (bends_const (log (pace D.c y)) θ v)
  rw [add_zero] at h3
  refine h3.congr ?_
  filter_upwards [slopes_near D hθ v] with t ht
  have hp := pace_pos hy
  have e1 : chance (D.laws i (θ + t • v)) (.at y k) = D.b k (θ + t • v) * exp (D.g i k (θ + t • v) (D.c.at y)) * pace D.c y := by
    simp only [chance]
    rw [exp_g, show D.laws i (θ + t • v) k y = _ from scaleDens_eq hy, others,
      Finset.prod_congr rfl fun j _ => show MultistateLaws.surv (D.laws i (θ + t • v) j) y = _ from scale_surv (ht j) hy]
    ring
  rw [e1, log_mul (mul_pos (ht k) (exp_pos _)).ne' hp.ne', log_mul (ht k).ne' (exp_pos _).ne', log_exp]

/-- A unit still running at `y`: that of the log survivals. -/
theorem near_fit_running (D : Setting E K m) {h₂ : K → ℝ → ℝ} (hL : ∀ j, Tame (D.L j) (h₂ j)) (i : Fin m) (y : ℝ) {θ : E} (hθ : θ ∈ D.Slopes) (v : E) :
    Bends (fun θ => log (chance (D.laws i θ) (.running y))) θ v
      (if start D.c < (y : EReal) then ∑ j, -s₂ (D.L j) (D.b j θ * D.c.at y + D.a i j θ) * ((D.b j).linear v * D.c.at y + (D.a i j).linear v) ^ 2 else 0) := by
  split_ifs with hy
  · have h1 := Bends.sum (θ := θ) (v := v) Finset.univ fun j _ => (survival_piece (hL j)).bends (zAt (D.a i j) (D.b j) (D.c.at y)) θ v
    have e : ∑ j, -s₂ (D.L j) (zAt (D.a i j) (D.b j) (D.c.at y) θ) * (zAt (D.a i j) (D.b j) (D.c.at y)).linear v ^ 2
        = ∑ j, -s₂ (D.L j) (D.b j θ * D.c.at y + D.a i j θ) * ((D.b j).linear v * D.c.at y + (D.a i j).linear v) ^ 2 :=
      Finset.sum_congr rfl fun j _ => by
        have : (zAt (D.a i j) (D.b j) (D.c.at y)).linear v = (D.b j).linear v * D.c.at y + (D.a i j).linear v := by simp [zAt, mul_comm]
        rw [this, zAt_apply]
    rw [e] at h1
    refine h1.congr ?_
    filter_upwards [slopes_near D hθ v] with t ht
    simp only [chance, free]
    rw [log_prod fun j _ => ((laws_life D ht i j).surv_pos (EReal.coe_lt_top y)).ne']
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [show MultistateLaws.surv (D.laws i (θ + t • v) j) y = _ from scale_surv (ht j) hy, zAt_apply]
  · refine (bends_const 0 θ v).congr ?_
    filter_upwards [slopes_near D hθ v] with t ht
    simp only [chance, free]
    rw [Finset.prod_eq_one fun j _ => (laws_life D ht i j).surv_start (not_lt.mp hy), log_one]

/-- **After Theorem 23** of multistate.rst: if in the box `Q` minus the second derivative of each row along each `v` is at least a number `W i v`, and these numbers, by weight, add to
something that is not below 0 for any `v` (as when a matrix with these sums is positive definite), `ℓ` is concave in `Q`. The numbers are those of `near_fit_window`,
`near_fit_exact` and `near_fit_running`, or below them. -/
theorem near_fit_concave (D : Setting E K m) (hD : D.Legal) {Q : Set E} (hQ : Q ⊆ D.Slopes) (hc : Convex ℝ Q) {W : Fin m → E → ℝ}
    (hW : ∀ i, ∀ θ ∈ Q, ∀ v, Bends (fun θ => log (chance (D.laws i θ) (D.rows i).seen)) θ v (W i v)) (hsum : ∀ v, 0 ≤ ∑ i, (D.rows i).n * W i v) :
    ConcaveOn ℝ Q D.ell := by
  refine concave_of_bends hc fun θ hθ v => ?_
  have h := (Bends.sum Finset.univ fun i _ => (hW i θ hθ v).smul (hD i).1.le).mono (hsum v)
  refine h.congr ?_
  filter_upwards [slopes_near D (hQ hθ) v] with t ht
  exact Finset.sum_congr rfl fun i _ => by rw [value_chance D hD ht i]

/-- `ℓ` is continuous, where the places and the slopes are continuous in the parameters. -/
lemma ell_continuous [TopologicalSpace E] (D : Setting E K m) (hD : D.Legal) (ha : ∀ i k, Continuous (D.a i k)) (hb : ∀ k, Continuous (D.b k)) :
    ContinuousOn D.ell D.Slopes := by
  refine continuousOn_finsetSum _ fun i _ => continuousOn_const.mul ?_
  have h1 : ContinuousOn (fun θ => chance (D.laws i θ) (D.rows i).seen) D.Slopes :=
    (chance_lawsAt_continuous (c := fun _ => D.c) (L := D.L) (D.rows i).seen).comp
      (f := fun θ k => (D.a i k θ, D.b k θ)) (continuous_pi fun k => (ha i k).prodMk (hb k)).continuousOn fun θ hθ => hθ
  refine (h1.log fun θ hθ => ?_).congr fun θ hθ => by
    show log (value (D.laws i θ) (D.rows i)) = log (chance (D.laws i θ) (D.rows i).seen)
    rw [value_chance D hD hθ i]
  have h := laws_life D hθ i
  have hR := (hD i).2.2
  refine ne_of_gt ?_
  cases e : (D.rows i).seen with
  | «at» y k => rw [e] at hR; exact mul_pos ((h k).pos y hR) (others_pos h k (EReal.coe_lt_top y))
  | running y => exact free_pos h (EReal.coe_lt_top y)
  | unknown l r => exact absurd hR (by rw [e]; exact id)
  | within l r k =>
    rw [e] at hR
    obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (max_lt hR.1 hR.2)
    have h3 := within_ge h k (le_of_lt (lt_of_le_of_lt (le_max_left _ _) h1))
    have h4 := (h k).surv_lt (lt_of_le_of_lt (le_max_left _ _) h1) (lt_of_le_of_lt (le_max_right _ _) h1)
    exact (mul_pos (sub_pos.mpr h4) (others_pos h k (EReal.coe_lt_top x))).trans_le (h3.trans (within_mono h k le_rfl h2.le))

/-- **After Theorem 23** of multistate.rst: what is proven of the fit `θ₀`. The box `Q` is closed and bounded and every slope is above 0 in it; outside of `Q` the
log-likelihood is below the fit's (as Theorem 22 shows, range by range, with a multiplier for each of the half spaces outside of the box), and in `Q` it is above it by `δ` at most
(the ceiling of the first page, as `ℓ` is concave there). Then there is a best answer, it is in `Q`, and the fit is below it by at most `δ`. -/
theorem near_fit_verified [TopologicalSpace E] (D : Setting E K m) (hD : D.Legal) (ha : ∀ i k, Continuous (D.a i k)) (hb : ∀ k, Continuous (D.b k)) {Q : Set E}
    (hQ : Q ⊆ D.Slopes) (hK : IsCompact Q) {θ₀ : E} (h₀ : θ₀ ∈ Q) (hout : ∀ θ ∈ D.Slopes, θ ∉ Q → D.ell θ < D.ell θ₀) {δ : ℝ}
    (hin : ∀ θ ∈ Q, D.ell θ ≤ D.ell θ₀ + δ) :
    (∃ θ ∈ Q, Highest D.ell D.Slopes θ) ∧ ∀ θ ∈ D.Slopes, D.ell θ ≤ D.ell θ₀ + δ := by
  constructor
  · obtain ⟨θ, hθ, hmax⟩ := hK.exists_isMaxOn ⟨θ₀, h₀⟩ ((ell_continuous D hD ha hb).mono hQ)
    refine ⟨θ, hθ, hQ hθ, fun θ' hθ' => ?_⟩
    by_cases h : θ' ∈ Q
    · exact hmax h
    · exact (hout θ' hθ' h).le.trans (hmax h₀)
  · intro θ hθ
    by_cases h : θ ∈ Q
    · exact hin θ h
    · exact (hout θ hθ h).le.trans (by linarith [hin θ₀ h₀])

end

end Surpyval.MultistateRatio

#print axioms Surpyval.MultistateRatio.concave_change
#print axioms Surpyval.MultistateRatio.slope_change
#print axioms Surpyval.MultistateRatio.normal_survival_rises
#print axioms Surpyval.MultistateRatio.logistic_survival_ends
#print axioms Surpyval.MultistateRatio.near_fit_exact
#print axioms Surpyval.MultistateRatio.near_fit_running
#print axioms Surpyval.MultistateRatio.near_fit_concave
#print axioms Surpyval.MultistateRatio.near_fit_verified
