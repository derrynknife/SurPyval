import SurpyvalProofs.TruncatedOther
import SurpyvalProofs.GeneralBest

/-!
# Failures at known times only: the Gamma, the Beta and the InverseGaussian

For **Theorem 13 (b) and Theorem 14 (c)** of `docs/proofs/truncated.rst`. With failures at known times only, in any windows, the log-likelihood is strictly concave in `(u, v)`, the points of the edges included at which the
integrals are finite (`known_strict`). So a place with the slope 0 is the highest, and there is no other. `slope_line`: its slope at such a point along any line, linear in the direction.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedTiltKnown

open TruncatedDefinitions TruncatedTilt TruncatedMembers TruncatedTiltMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedGoesOut
  TruncatedLimitsWhole TruncatedEnough TruncatedFour TruncatedTiltEdges TruncatedTiltCorner TruncatedTiltLimits TruncatedOther

variable {T : TruncatedTilt.Tilt} {ι : Type*} [Fintype ι] {D : ι → LineRow}

omit [Fintype ι] in
/-- Every row is a failure at a known time. -/
def AllKnown (D : ι → LineRow) : Prop := ∀ i, ∃ y, (D i).seen = .at y

/-- Where every row's integral is finite. -/
def Where (T : TruncatedTilt.Tilt) (D : ι → LineRow) : Set (ℝ × ℝ) := {θ | ∀ i, θ ∈ T.Finite (D i).l (D i).r}

omit [Fintype ι] in
lemma where_convex (T : TruncatedTilt.Tilt) (D : ι → LineRow) : Convex ℝ (Where T D) := fun _ hx _ hy _ _ hs ht hst i => finite_convex T _ _ (hx i) (hy i) hs ht hst

/-- Two different members do not have a level difference on any stretch. -/
lemma differ (h : Slopes T) {θ θ' : ℝ × ℝ} (hne : θ ≠ θ') {l r : EReal} (hlr : l < r) : ∃ y ∈ stretch l r, ∃ z ∈ stretch l r, T.psi θ y - T.psi θ' y ≠ T.psi θ z - T.psi θ' z := by
  obtain ⟨a, ha, ha'⟩ := EReal.lt_iff_exists_real_btwn.mp hlr
  obtain ⟨b, hb, hb'⟩ := EReal.lt_iff_exists_real_btwn.mp ha'
  have hab := EReal.coe_lt_coe_iff.mp hb
  by_contra hc
  push Not at hc
  have mem : ∀ y ∈ Icc a b, y ∈ stretch l r := fun y hy => ⟨ha.trans_le (EReal.coe_le_coe_iff.mpr hy.1), (EReal.coe_le_coe_iff.mpr hy.2).trans_lt hb'⟩
  -- so its slope is 0 in between
  have flat : ∀ y ∈ Ioo a b, (θ.1 - θ'.1) * h.A' y = (θ.2 - θ'.2) * h.C' y := fun y hy => by
    have d := (h.deriv_psi θ y).sub (h.deriv_psi θ' y)
    have : HasDerivAt (fun y => T.psi θ y - T.psi θ' y) 0 y := (hasDerivAt_const y (T.psi θ a - T.psi θ' a)).congr_of_eventuallyEq (by
      filter_upwards [Ioo_mem_nhds hy.1 hy.2] with x hx
      exact hc x (mem x ⟨hx.1.le, hx.2.le⟩) a (mem a ⟨le_rfl, hab.le⟩))
    have := d.unique this
    unfold Slopes.slope at this; linarith
  have f1 := flat ((2 * a + b) / 3) ⟨by linarith, by linarith⟩
  have f2 := flat ((a + 2 * b) / 3) ⟨by linarith, by linarith⟩
  set x := (2 * a + b) / 3
  set y := (a + 2 * b) / 3
  have hxy : x < y := by simp only [x, y]; linarith
  have a1 := h.posA x; have a2 := h.posA y; have c1 := h.posC x; have c2 := h.posC y
  have a3 := h.fallsA hxy.le; have c3 := h.risesC hxy.le
  have key : (θ.2 - θ'.2) * (h.C' y * h.A' x - h.C' x * h.A' y) = 0 := by linear_combination (-h.A' x) * f2 + h.A' y * f1
  have pos : 0 < h.C' y * h.A' x - h.C' x * h.A' y := by
    rcases h.strict with s | s
    · have := s hxy; nlinarith
    · have := s hxy; nlinarith
  have v0 : θ.2 - θ'.2 = 0 := (mul_eq_zero.mp key).resolve_right pos.ne'
  rw [v0, zero_mul] at f1
  have u0 : θ.1 - θ'.1 = 0 := (mul_eq_zero.mp f1).resolve_right a1.ne'
  exact hne (Prod.ext (by linarith) (by linarith))

/-- What the log-likelihood is with failures at known times only. -/
lemma known_lik (hk : AllKnown D) : ∃ y : ι → ℝ, (∀ i, (D i).seen = .at (y i)) ∧ ∀ θ, T.lik D θ = ∑ i, (D i).n * (T.psi θ (y i) - log (T.mass θ (D i).l (D i).r)) := by
  choose y hy using hk
  refine ⟨y, hy, fun θ => Finset.sum_congr rfl fun i _ => ?_⟩
  rw [Tilt.add, hy i]; simp only [Tilt.seen, log_exp]

/-- **Strictly concave**, at the points of the edges too at which the integrals are finite. -/
theorem known_strict (h : Slopes T) (hD : ∀ i, (D i).Legal) [Nonempty ι] (hk : AllKnown D) : StrictConcaveOn ℝ (Where T D) (T.lik D) := by
  refine ⟨where_convex T D, fun x hx y hy hne s t hs ht hst => ?_⟩
  obtain ⟨z, hz, e⟩ := known_lik (T := T) hk
  rw [e, e, e, smul_eq_mul, smul_eq_mul, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => ?_
  have hF := (hD i).fair
  have := logMass_strict T hF.window (hx i) (hy i) (differ h hne hF.window) hs ht hst
  rw [psi_line s t (z i) hst]
  have := mul_lt_mul_of_pos_left this hF.weight
  linarith

/-! ## The slope along a line -/

/-- The mean of `g` under the law `θ` cut to the window. -/
noncomputable def meanOf (T : TruncatedTilt.Tilt) (θ : ℝ × ℝ) (g : ℝ → ℝ) (l r : EReal) : ℝ := (∫ y in stretch l r, g y * exp (T.psi θ y)) / T.mass θ l r

/-- Along the line `θ + t δ` the log of an integral has the slope that is the mean of what the direction adds to `ψ`, where the integral is finite a little way in both directions. -/
lemma logMass_line {θ δ : ℝ × ℝ} {l r : EReal} (hlr : l < r) {e : ℝ} (he : 0 < e) (hf : ∀ t : ℝ, |t| ≤ e → θ + t • δ ∈ T.Finite l r) :
    IntegrableOn (fun y => (δ.1 * T.A y - δ.2 * T.C y) * exp (T.psi θ y)) (stretch l r) ∧ HasDerivAt (fun t : ℝ => log (T.mass (θ + t • δ) l r)) (meanOf T θ (fun y => δ.1 * T.A y - δ.2 * T.C y) l r) 0 := by
  set X : ℝ → ℝ := fun y => δ.1 * T.A y - δ.2 * T.C y with hX
  have line : ∀ t y, T.psi (θ + t • δ) y = T.psi θ y + t * X y := fun t y => by
    simp only [Tilt.psi, hX, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  have cX : Continuous X := (continuous_const.mul T.contA).sub (continuous_const.mul T.contC)
  have c : ∀ t : ℝ, Continuous fun y => exp (T.psi (θ + t • δ) y) := fun t => continuous_exp.comp (T.cont_psi (θ + t • δ))
  have i1 : IntegrableOn (fun y => exp (T.psi (θ + e • δ) y)) (stretch l r) := hf e (by rw [abs_of_pos he])
  have i2 : IntegrableOn (fun y => exp (T.psi (θ + (-e) • δ) y)) (stretch l r) := hf (-e) (by rw [abs_neg, abs_of_pos he])
  have key := (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.restrict (stretch l r)) (𝕜 := ℝ) (F := fun t y => exp (T.psi (θ + t • δ) y))
    (F' := fun t y => X y * exp (T.psi (θ + t • δ) y)) (x₀ := 0) (s := Metric.ball 0 (e / 2)) (bound := fun y => 2 / e * (exp (T.psi (θ + e • δ) y) + exp (T.psi (θ + (-e) • δ) y)))
    (Metric.ball_mem_nhds _ (half_pos he)) (.of_forall fun t => (c t).aestronglyMeasurable) (hf 0 (by simpa using he.le)) (cX.mul (c 0)).aestronglyMeasurable
    (.of_forall fun y t ht => ?_) ((i1.add i2).const_mul _) (.of_forall fun y t _ => ?_))
  · have m0 : T.mass (θ + (0 : ℝ) • δ) l r = T.mass θ l r := by rw [zero_smul, add_zero]
    have p := mass_pos hlr (hf 0 (by simpa using he.le))
    refine ⟨by have k1 := key.1; simp only [zero_smul, add_zero] at k1; exact k1, ?_⟩
    have := key.2.log p.ne'
    refine this.congr_deriv ?_
    unfold meanOf; simp only [zero_smul, add_zero]; rfl
  · -- `|x| exp (t x) ≤ (2 / e) (exp (e x) + exp (-e x))` for `|t| < e / 2`
    rw [Metric.mem_ball, dist_zero_right, norm_eq_abs] at ht
    rw [norm_eq_abs, abs_mul, abs_exp, line, line, line, exp_add, exp_add, exp_add]
    have pe := exp_pos (T.psi θ y)
    have k1 : |X y| * exp (t * X y) ≤ 2 / e * (exp (e * X y) + exp (-e * X y)) := by
      have a1 := add_one_le_exp (e / 2 * |X y|)
      have a2 : |X y| ≤ 2 / e * exp (e / 2 * |X y|) := by
        rw [div_mul_eq_mul_div, le_div_iff₀ he]; linarith
      have a3 : t * X y ≤ e / 2 * |X y| := by
        calc t * X y ≤ |t * X y| := le_abs_self _
          _ = |t| * |X y| := abs_mul _ _
          _ ≤ _ := by gcongr
      have a4 : exp (e * |X y|) ≤ exp (e * X y) + exp (-e * X y) := by
        have := exp_pos (e * X y); have := exp_pos (-e * X y)
        rcases abs_cases (X y) with h | h <;> rw [h.1]
        · linarith
        · rw [show e * -X y = -e * X y by ring]; linarith
      calc |X y| * exp (t * X y) ≤ 2 / e * exp (e / 2 * |X y|) * exp (e / 2 * |X y|) := by gcongr
        _ = 2 / e * exp (e * |X y|) := by rw [mul_assoc, ← exp_add]; congr 2; ring
        _ ≤ _ := by gcongr
    calc |X y| * (exp (T.psi θ y) * exp (t * X y)) = exp (T.psi θ y) * (|X y| * exp (t * X y)) := by ring
      _ ≤ exp (T.psi θ y) * (2 / e * (exp (e * X y) + exp (-e * X y))) := mul_le_mul_of_nonneg_left k1 pe.le
      _ = _ := by ring
  · have : HasDerivAt (fun t => T.psi (θ + t • δ) y) (X y) t := by
      have h1 : (fun t => T.psi (θ + t • δ) y) = fun t => T.psi θ y + t * X y := funext fun t => line t y
      rw [h1]; simpa using ((hasDerivAt_id t).mul_const (X y)).const_add (T.psi θ y)
    exact this.exp.congr_deriv (mul_comm _ _)

/-- Where a line stays among the parameters at which all integrals are finite. -/
def Room (T : TruncatedTilt.Tilt) (D : ι → LineRow) (θ : ℝ × ℝ) : Prop := ∃ e, 0 < e ∧ ∀ δ : ℝ × ℝ, |δ.1| ≤ e → |δ.2| ≤ e → θ + δ ∈ Where T D

/-- The slope in `u`, and that in `v`. -/
noncomputable def slopeU (T : TruncatedTilt.Tilt) (D : ι → LineRow) (θ : ℝ × ℝ) : ℝ := ∑ i, (D i).n * (T.A (D i).starts.toReal - meanOf T θ T.A (D i).l (D i).r)
noncomputable def slopeV (T : TruncatedTilt.Tilt) (D : ι → LineRow) (θ : ℝ × ℝ) : ℝ := ∑ i, (D i).n * (meanOf T θ T.C (D i).l (D i).r - T.C (D i).starts.toReal)

lemma line_slope (hD : ∀ i, (D i).Legal) (hk : AllKnown D) {θ : ℝ × ℝ} (hR : Room T D θ) (δ : ℝ × ℝ) :
    HasDerivAt (fun t : ℝ => T.lik D (θ + t • δ)) (δ.1 * slopeU T D θ + δ.2 * slopeV T D θ) 0 := by
  obtain ⟨y, hy, e⟩ := known_lik (T := T) hk
  obtain ⟨d, hd, hR⟩ := hR
  set B := 1 + |δ.1| + |δ.2| with hB
  have B0 : 0 < B := by positivity
  have near : ∀ i, ∀ t : ℝ, |t| ≤ d / B → θ + t • δ ∈ T.Finite (D i).l (D i).r := fun i t ht => by
    have b1 : ∀ x : ℝ, |x| ≤ B → |t * x| ≤ d := fun x hx => by
      rw [abs_mul]
      calc |t| * |x| ≤ d / B * B := by gcongr
        _ = d := div_mul_cancel₀ _ B0.ne'
    exact hR (t • δ) (b1 _ (by have := abs_nonneg δ.2; linarith)) (b1 _ (by have := abs_nonneg δ.1; linarith)) i
  have := HasDerivAt.fun_sum (u := Finset.univ) fun i (_ : i ∈ Finset.univ) =>
    (((show HasDerivAt (fun t : ℝ => T.psi (θ + t • δ) (y i)) (δ.1 * T.A (y i) - δ.2 * T.C (y i)) 0 from by
      have h1 : (fun t : ℝ => T.psi (θ + t • δ) (y i)) = fun t => T.psi θ (y i) + t * (δ.1 * T.A (y i) - δ.2 * T.C (y i)) := funext fun t => by
        simp only [Tilt.psi, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
      rw [h1]; simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (δ.1 * T.A (y i) - δ.2 * T.C (y i))).const_add (T.psi θ (y i))).sub (logMass_line (hD i).fair.window (div_pos hd B0) (near i)).2).const_mul (D i).n)
  have fe : (fun t : ℝ => T.lik D (θ + t • δ)) = fun t => ∑ i, (D i).n * (T.psi (θ + t • δ) (y i) - log (T.mass (θ + t • δ) (D i).l (D i).r)) := funext fun t => e _
  rw [fe]
  refine this.congr_deriv ?_
  rw [slopeU, slopeV, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have s : (D i).starts.toReal = y i := by simp [LineRow.starts, hy i]
  -- the mean is linear
  have ints : IntegrableOn (fun z => T.A z * exp (T.psi θ z)) (stretch (D i).l (D i).r) ∧ IntegrableOn (fun z => T.C z * exp (T.psi θ z)) (stretch (D i).l (D i).r) := by
    have far : ∀ δ' : ℝ × ℝ, |δ'.1| ≤ 1 → |δ'.2| ≤ 1 → ∀ t : ℝ, |t| ≤ d → θ + t • δ' ∈ T.Finite (D i).l (D i).r := fun δ' h1 h2 t ht =>
      hR (t • δ') (by rw [Prod.smul_fst, smul_eq_mul, abs_mul]; exact (mul_le_of_le_one_right (abs_nonneg t) h1).trans ht) (by rw [Prod.smul_snd, smul_eq_mul, abs_mul]; exact (mul_le_of_le_one_right (abs_nonneg t) h2).trans ht) i
    have j1 := (logMass_line (δ := (1, 0)) (hD i).fair.window hd (far (1, 0) (by simp) (by simp))).1
    have j2 := (logMass_line (δ := (0, -1)) (hD i).fair.window hd (far (0, -1) (by simp) (by simp))).1
    exact ⟨by simpa using j1, by simpa using j2⟩
  have lin : meanOf T θ (fun y => δ.1 * T.A y - δ.2 * T.C y) (D i).l (D i).r = δ.1 * meanOf T θ T.A (D i).l (D i).r - δ.2 * meanOf T θ T.C (D i).l (D i).r := by
    unfold meanOf
    rw [← mul_div_assoc, ← mul_div_assoc, ← sub_div, ← integral_const_mul, ← integral_const_mul, ← integral_sub (ints.1.const_mul _) (ints.2.const_mul _)]
    congr 2; funext z; ring
  rw [lin, s]; ring

/-! ## Room at the edges -/

/-- With `v > 0` the integral from a finite start is finite for any `u`, below 0 too. -/
lemma finite_any_u (h : Shape T) {θ : ℝ × ℝ} (hv : 0 < θ.2) (l : ℝ) : θ ∈ T.Finite l ⊤ := by
  rcases le_total 0 θ.1 with hu | hu
  · exact h.finiteR θ hu hv l
  · refine Integrable.mono' ((h.finiteR (0, θ.2) le_rfl hv l).const_mul (exp (θ.1 * T.A l))) (continuous_exp.comp (T.cont_psi θ)).aestronglyMeasurable ?_
    filter_upwards [ae_restrict_mem (isOpen_stretch _ _).measurableSet] with y hy
    have hA : T.A l ≤ T.A y := (monotone_of_hasDerivAt_nonneg h.derivA fun y => (h.posA y).le) (EReal.coe_lt_coe_iff.mp hy.1).le
    rw [norm_eq_abs, abs_exp, ← exp_add, exp_le_exp]
    have := mul_le_mul_of_nonpos_left hA hu
    simp only [Tilt.psi]; linarith

/-- With `u > 0` the one up to a finite end is finite for any `v`. -/
lemma finite_any_v (h : Shape T) {θ : ℝ × ℝ} (hu : 0 < θ.1) (r : ℝ) : θ ∈ T.Finite ⊥ r := by
  rcases le_total 0 θ.2 with hv | hv
  · exact h.finiteL θ hu hv r
  · refine Integrable.mono' ((h.finiteL (θ.1, 0) hu le_rfl r).const_mul (exp (-θ.2 * T.C r))) (continuous_exp.comp (T.cont_psi θ)).aestronglyMeasurable ?_
    filter_upwards [ae_restrict_mem (isOpen_stretch _ _).measurableSet] with y hy
    have hC : T.C y ≤ T.C r := (monotone_of_hasDerivAt_nonneg h.derivC fun y => (h.posC y).le) (EReal.coe_lt_coe_iff.mp hy.2).le
    rw [norm_eq_abs, abs_exp, ← exp_add, exp_le_exp]
    have := mul_le_mul_of_nonpos_left hC hv
    simp only [Tilt.psi]; linarith

lemma finite_open (h : Shape T) {θ : ℝ × ℝ} (hu : 0 < θ.1 ∨ ∀ i, (D i).l ≠ ⊥) (hv : 0 < θ.2 ∨ ∀ i, (D i).r ≠ ⊤) (hD : ∀ i, (D i).Legal) : θ ∈ Where T D := fun i => by
  have hw := (hD i).fair.window
  have left : ∀ x : ℝ, x < (D i).r → θ ∈ T.Finite (D i).l x := fun x hx => by
    rcases hu with hu | hl
    · exact finite_mono (finite_any_v h hu x) bot_le le_rfl
    · have := EReal.coe_toReal (hw.trans_le le_top).ne (hl i)
      rw [← this]; exact finite_real T θ _ _
  have right : ∀ x : ℝ, (D i).l < x → θ ∈ T.Finite x (D i).r := fun x hx => by
    rcases hv with hv | hr
    · exact finite_mono (finite_any_u h hv x) le_rfl le_top
    · have := EReal.coe_toReal (hr i) (bot_le.trans_lt hw).ne'
      rw [← this]; exact finite_real T θ _ _
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hw
  exact finite_join (left x h2) (right x h1)

lemma room_open (h : Shape T) {θ : ℝ × ℝ} (hu : 0 < θ.1 ∨ ∀ i, (D i).l ≠ ⊥) (hv : 0 < θ.2 ∨ ∀ i, (D i).r ≠ ⊤) (hD : ∀ i, (D i).Legal) : Room T D θ := by
  obtain ⟨a, ha, ha'⟩ : ∃ a : ℝ, 0 < a ∧ (0 < θ.1 → a < θ.1) := by
    by_cases c : 0 < θ.1
    · exact ⟨θ.1 / 2, by linarith, fun _ => by linarith⟩
    · exact ⟨1, one_pos, fun h => absurd h c⟩
  obtain ⟨b, hb, hb'⟩ : ∃ b : ℝ, 0 < b ∧ (0 < θ.2 → b < θ.2) := by
    by_cases c : 0 < θ.2
    · exact ⟨θ.2 / 2, by linarith, fun _ => by linarith⟩
    · exact ⟨1, one_pos, fun h => absurd h c⟩
  refine ⟨min a b, lt_min ha hb, fun δ h1 h2 => finite_open h (hu.imp_left fun c => ?_) (hv.imp_left fun c => ?_) hD⟩
  · have := (abs_le.mp (h1.trans (min_le_left _ _))).1; have := ha' c; simp only [Prod.fst_add]; linarith
  · have := (abs_le.mp (h2.trans (min_le_right _ _))).1; have := hb' c; simp only [Prod.snd_add]; linarith

/-- The slopes in `u` and in `v` alone. -/
lemma slope_u (hD : ∀ i, (D i).Legal) (hk : AllKnown D) {θ : ℝ × ℝ} (hR : Room T D θ) : HasDerivAt (fun x => T.lik D (x, θ.2)) (slopeU T D θ) θ.1 := by
  have h0 := line_slope hD hk hR (1, 0)
  simp only [one_mul, zero_mul, add_zero, zero_add] at h0
  have h1 : HasDerivAt (fun t : ℝ => T.lik D (θ + t • ((1, 0) : ℝ × ℝ))) (slopeU T D θ)
      (θ.1 - θ.1) := by rw [sub_self]; exact h0
  refine (HasDerivAt.comp_sub_const θ.1 θ.1 h1).congr_of_eventuallyEq (.of_forall fun x => ?_)
  have e : θ + (x - θ.1) • ((1, 0) : ℝ × ℝ) = (x, θ.2) := by ext <;> simp
  simp only [e]

lemma slope_v (hD : ∀ i, (D i).Legal) (hk : AllKnown D) {θ : ℝ × ℝ} (hR : Room T D θ) : HasDerivAt (fun x => T.lik D (θ.1, x)) (slopeV T D θ) θ.2 := by
  have h0 := line_slope hD hk hR (0, 1)
  simp only [one_mul, zero_mul, add_zero, zero_add] at h0
  have h1 : HasDerivAt (fun t : ℝ => T.lik D (θ + t • ((0, 1) : ℝ × ℝ))) (slopeV T D θ)
      (θ.2 - θ.2) := by rw [sub_self]; exact h0
  refine (HasDerivAt.comp_sub_const θ.2 θ.2 h1).congr_of_eventuallyEq (.of_forall fun x => ?_)
  have e : θ + (x - θ.2) • ((0, 1) : ℝ × ℝ) = (θ.1, x) := by ext <;> simp
  simp only [e]

end Surpyval.TruncatedTiltKnown
