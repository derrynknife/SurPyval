import SurpyvalProofs.TruncatedEveryFamily

/-!
# Two peaks for the Gamma, the Beta and the InverseGaussian, and the whole of Theorem 9a

**Theorem 9a** of `docs/proofs/truncated.rst`: `every_family_two_peaks`. A member of one of the three, `exp ψ`, that is steep at the time 0 is close to it a normal law (`tilt_scaled`): with `ψ' 0 = -ζ s` and `ψ'' 0 = -s²`, `ψ (z / s) - ψ 0` tends to
`-ζ z - z² / 2`, and as `ψ` is concave the tails fall fast enough for all of them at once.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedEveryFamilyTilts

open TruncatedDefinitions TruncatedTwoScales TruncatedTwoPeaks TruncatedEveryFamily TruncatedTilt TruncatedTiltMembers TruncatedTiltLaws TruncatedOther

variable {T : TruncatedTilt.Tilt}

/-- The density at `z / s` over that at 0. -/
noncomputable def near (T : TruncatedTilt.Tilt) (v : ℝ × ℝ → ℝ × ℝ) (p : ℝ × ℝ) (z : ℝ) : ℝ := T.psi (v p) (z / p.1) - T.psi (v p) 0

/-- What the page's parameters have to do: be a member, change with the steepness and the place, and be close to a normal law. -/
structure Local (h : Shape T) (v : ℝ × ℝ → ℝ × ℝ) : Prop where
  inside : ∀ R, ∃ S, 1 ≤ S ∧ ∀ p ∈ Steepness S R, v p ∈ Inside
  cont : ∀ S R, 1 ≤ S → ContinuousOn v (Steepness S R)
  slope : ∀ p : ℝ × ℝ, 0 < p.1 → h.slope (v p) 0 = -(p.2 * p.1)
  limit : ∀ z₀ z, Tendsto (fun p : ℝ × ℝ => near T v p z) (atTop ×ˢ 𝓝 z₀) (𝓝 (-(z₀ * z) - z ^ 2 / 2))

lemma psi_concave (h : Slopes T) {θ : ℝ × ℝ} (hθ : θ ∈ Corner) : ConcaveOn ℝ univ (T.psi θ) := by
  refine AntitoneOn.concaveOn_of_deriv convex_univ (fun x _ => (h.deriv_psi θ x).continuousAt.continuousWithinAt) (fun x _ => (h.deriv_psi θ x).differentiableAt.differentiableWithinAt) fun x _ y _ hxy => ?_
  rw [(h.deriv_psi θ x).deriv, (h.deriv_psi θ y).deriv]; exact h.slope_anti hθ hxy

lemma tail_integrable (B : ℝ) : Integrable fun z : ℝ => exp (B - |z|) := by
  have a : IntegrableOn (fun z : ℝ => exp (B - |z|)) (Iic 0) := by
    have i : IntegrableOn (fun z : ℝ => exp B * exp (1 * z)) (Iic 0) := (integrableOn_exp_mul_Iic (a := 1) one_pos 0).const_mul (exp B)
    refine i.congr_fun (fun z hz => ?_) measurableSet_Iic
    have hz : z ≤ 0 := hz
    simp only; rw [abs_of_nonpos hz, ← exp_add]; ring_nf
  have b : IntegrableOn (fun z : ℝ => exp (B - |z|)) (Ioi 0) := by
    have i : IntegrableOn (fun z : ℝ => exp B * exp (-1 * z)) (Ioi 0) := (integrableOn_exp_mul_Ioi (a := -1) (by norm_num) 0).const_mul (exp B)
    refine i.congr_fun (fun z hz => ?_) measurableSet_Ioi
    have hz : 0 < z := hz
    simp only; rw [abs_of_pos hz, ← exp_add]; ring_nf
  have := a.union b
  rwa [Iic_union_Ioi, integrableOn_univ] at this

section
variable {h : Shape T} {v : ℝ × ℝ → ℝ × ℝ} (hv : Local h v)
include hv

/-- In the end all of them are under one exponential on both sides. -/
lemma near_bound (z₀ : ℝ) : ∃ B, ∀ᶠ p : ℝ × ℝ in atTop ×ˢ 𝓝 z₀, ∀ z, near T v p z ≤ B - |z| := by
  obtain ⟨S, S1, hin⟩ := hv.inside (|z₀| + 1)
  set Z := 2 * (|z₀| + 3) with hZ
  have Z0 : 0 < Z := by positivity
  have low : ∀ z, |z| = Z → ∀ᶠ p : ℝ × ℝ in atTop ×ˢ 𝓝 z₀, near T v p z ≤ -Z := fun z hz => by
    refine ((hv.limit z₀ z).eventually (gt_mem_nhds ?_)).mono fun p hp => le_of_lt hp
    have a := neg_abs_le (z₀ * z)
    rw [abs_mul, hz] at a
    have b : z ^ 2 = Z ^ 2 := by rw [← sq_abs, hz]
    rw [b]; have := abs_nonneg z₀; nlinarith
  have e1 : ∀ᶠ p : ℝ × ℝ in atTop ×ˢ 𝓝 z₀, S ≤ p.1 := tendsto_fst.eventually (eventually_ge_atTop S)
  have e2 : ∀ᶠ p : ℝ × ℝ in atTop ×ˢ 𝓝 z₀, |p.2| ≤ |z₀| + 1 := by
    have : Tendsto (fun p : ℝ × ℝ => |p.2|) (atTop ×ˢ 𝓝 z₀) (𝓝 |z₀|) := tendsto_snd.abs
    exact this.eventually (ge_mem_nhds (by linarith))
  refine ⟨(|z₀| + 1) * Z + Z, ?_⟩
  filter_upwards [e1, e2, low Z (abs_of_pos Z0), low (-Z) (by rw [abs_neg, abs_of_pos Z0])] with p h1 h2 h3 h4 z
  have s0 : 0 < p.1 := by linarith
  have cc : ConcaveOn ℝ univ (near T v p) := by
    have c := psi_concave h.toSlopes (inner_corner (hin p ⟨h1, h2⟩))
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have := c.2 (mem_univ (x / p.1)) (mem_univ (y / p.1)) ha hb hab
    simp only [smul_eq_mul, near] at this ⊢
    have e : (a * x + b * y) / p.1 = a * (x / p.1) + b * (y / p.1) := by ring
    rw [e]
    have e' : a * (T.psi (v p) (x / p.1) - T.psi (v p) 0) + b * (T.psi (v p) (y / p.1) - T.psi (v p) 0) = a * T.psi (v p) (x / p.1) + b * T.psi (v p) (y / p.1) - (a + b) * T.psi (v p) 0 := by ring
    rw [e', hab, one_mul]; linarith
  have at0 : near T v p 0 = 0 := by simp [near]
  -- far out, by the chord
  have out : ∀ z, Z < |z| → near T v p z ≤ -|z| := fun z hz => by
    have az : 0 < |z| := Z0.trans hz
    set y := Z / |z| * z with hy
    have ay : near T v p y ≤ -Z := by
      rcases abs_cases z with ⟨e, -⟩ | ⟨e, -⟩
      · have : y = Z := by rw [hy, e]; have : z ≠ 0 := by rw [e] at az; exact az.ne'
                           field_simp
        rw [this]; exact h3
      · have : y = -Z := by rw [hy, e]; have : z ≠ 0 := by rw [e] at az; intro h; rw [h] at az; simp at az
                            field_simp
        rw [this]; exact h4
    have t1 : Z / |z| ≤ 1 := by rw [div_le_one az]; exact hz.le
    have c := cc.2 (mem_univ z) (mem_univ 0) (show 0 ≤ Z / |z| by positivity) (sub_nonneg.mpr t1) (by ring)
    simp only [smul_eq_mul, mul_zero, add_zero, at0] at c
    rw [← hy] at c
    have d := c.trans ay
    rw [div_mul_eq_mul_div, div_le_iff₀ az] at d
    nlinarith
  -- near by, by the tangent at 0
  have tan : near T v p z ≤ -(p.2 * z) := by
    have hd : HasDerivAt (fun t : ℝ => near T v p (0 + t • (z - 0))) (-(p.2 * z)) 0 := by
      have d := h.deriv_psi (v p) 0
      rw [hv.slope p s0] at d
      have l : HasDerivAt (fun t : ℝ => t * (z / p.1)) (z / p.1) 0 := by simpa using (hasDerivAt_id (0 : ℝ)).mul_const (z / p.1)
      have d' : HasDerivAt (T.psi (v p)) (-(p.2 * p.1)) ((fun t : ℝ => t * (z / p.1)) 0) := by simpa using d
      have := (HasDerivAt.comp (0 : ℝ) d' l).sub_const (T.psi (v p) 0)
      refine (this.congr_deriv (by field_simp)).congr_of_eventuallyEq (.of_forall fun t => ?_)
      simp only [near, zero_add, sub_zero, smul_eq_mul, Function.comp_apply]; congr 2; ring
    have := GeneralBest.le_tangent cc (mem_univ 0) (mem_univ z) hd
    rwa [at0, zero_add] at this
  rcases le_or_gt (|z|) Z with hz | hz
  · have a := neg_abs_le (p.2 * z)
    rw [abs_mul] at a
    have b : |p.2| * |z| ≤ (|z₀| + 1) * Z := mul_le_mul h2 hz (abs_nonneg _) (by positivity)
    linarith
  · have := out z hz; have : 0 ≤ (|z₀| + 1) * Z := by positivity
    linarith

lemma near_cont (p : ℝ × ℝ) : Continuous (near T v p) := ((T.cont_psi (v p)).comp (continuous_id.div_const _)).sub continuous_const

/-- The integral up to `y`, and the whole one, tend to those of the normal law. -/
lemma near_integrals (z₀ y : ℝ) : Tendsto (fun q : (ℝ × ℝ) × ℝ => ∫ z in Iio q.2, exp (near T v q.1 z)) ((atTop ×ˢ 𝓝 z₀) ×ˢ 𝓝 y) (𝓝 (∫ z in Iio y, exp (-(z₀ * z) - z ^ 2 / 2))) ∧
    Tendsto (fun p : ℝ × ℝ => ∫ z, exp (near T v p z)) (atTop ×ˢ 𝓝 z₀) (𝓝 (∫ z, exp (-(z₀ * z) - z ^ 2 / 2))) := by
  obtain ⟨B, hB⟩ := near_bound hv z₀
  have pt : ∀ z, Tendsto (fun p : ℝ × ℝ => exp (near T v p z)) (atTop ×ˢ 𝓝 z₀) (𝓝 (exp (-(z₀ * z) - z ^ 2 / 2))) := fun z => (continuous_exp.tendsto _).comp (hv.limit z₀ z)
  constructor
  · simp only [← integral_indicator measurableSet_Iio]
    refine tendsto_integral_filter_of_dominated_convergence (fun z => exp (B - |z|)) (.of_forall fun q => ?_) ?_ (tail_integrable B) ?_
    · exact ((continuous_exp.comp (near_cont hv q.1)).measurable.indicator measurableSet_Iio).aestronglyMeasurable
    · filter_upwards [tendsto_fst.eventually hB] with q hq
      refine .of_forall fun z => ?_
      by_cases hz : z ∈ Iio q.2
      · rw [indicator_of_mem hz, norm_eq_abs, abs_exp]; exact exp_le_exp.mpr (hq z)
      · rw [indicator_of_notMem hz, norm_zero]; exact (exp_pos _).le
    · filter_upwards [compl_mem_ae_iff.mpr (measure_singleton (μ := volume) y)] with z hz
      have hz : z ≠ y := hz
      have l := (pt z).comp (tendsto_fst (f := atTop ×ˢ 𝓝 z₀) (g := 𝓝 y))
      rcases lt_or_gt_of_ne hz with h | h
      · rw [indicator_of_mem (show z ∈ Iio y from h)]
        refine l.congr' ?_
        filter_upwards [tendsto_snd.eventually (lt_mem_nhds h)] with q hq
        rw [indicator_of_mem (show z ∈ Iio q.2 from hq)]; rfl
      · rw [indicator_of_notMem (show z ∉ Iio y from not_lt.mpr h.le)]
        refine tendsto_const_nhds.congr' ?_
        filter_upwards [tendsto_snd.eventually (gt_mem_nhds h)] with q hq
        rw [indicator_of_notMem (show z ∉ Iio q.2 from not_lt.mpr (le_of_lt hq))]
  · refine tendsto_integral_filter_of_dominated_convergence (fun z => exp (B - |z|)) (.of_forall fun q => ?_) ?_ (tail_integrable B) (.of_forall pt)
    · exact (continuous_exp.comp (near_cont hv q)).aestronglyMeasurable
    · filter_upwards [hB] with q hq
      exact .of_forall fun z => by rw [norm_eq_abs, abs_exp]; exact exp_le_exp.mpr (hq z)

omit hv in
/-- What those are. -/
lemma normal_integrals (z₀ y : ℝ) : ∫ z in Iio y, exp (-(z₀ * z) - z ^ 2 / 2) = exp (z₀ ^ 2 / 2) * area (z₀ + y) ∧ ∫ z, exp (-(z₀ * z) - z ^ 2 / 2) = exp (z₀ ^ 2 / 2) * allArea := by
  have e : ∀ z, exp (-(z₀ * z) - z ^ 2 / 2) = exp (z₀ ^ 2 / 2) * bell (z + z₀) := fun z => by unfold bell; rw [← exp_add]; congr 1; ring
  simp only [e, integral_const_mul]
  have pre : (fun z => z + z₀) ⁻¹' Iic (z₀ + y) = Iic y := by ext z; simp only [mem_Iic, mem_preimage]; constructor <;> intro h <;> linarith
  have one := (measurePreserving_add_right volume z₀).setIntegral_preimage_emb (measurableEmbedding_addRight z₀) bell (Iic (z₀ + y))
  rw [pre, integral_Iic_eq_integral_Iio] at one
  have two := integral_add_right_eq_self (μ := volume) bell z₀
  constructor
  · rw [one]; rfl
  · rw [two]; rfl

omit hv in
/-- The integrals of a member are these, but for a factor. -/
lemma mass_near {p : ℝ × ℝ} (hp : 0 < p.1) : (∀ x : ℝ, T.mass (v p) ⊥ ((x / p.1 : ℝ) : EReal) = exp (T.psi (v p) 0) / p.1 * ∫ z in Iio x, exp (near T v p z)) ∧ T.mass (v p) ⊥ ⊤ = exp (T.psi (v p) 0) / p.1 * ∫ z, exp (near T v p z) := by
  have e : ∀ z, exp (near T v p z) = exp (-T.psi (v p) 0) * exp (T.psi (v p) (z / p.1)) := fun z => by rw [← exp_add]; unfold near; congr 1; ring
  have c : exp (T.psi (v p) 0) * exp (-T.psi (v p) 0) = 1 := by rw [← exp_add]; simp
  refine ⟨fun x => ?_, ?_⟩
  · have s : stretch ⊥ ((x / p.1 : ℝ) : EReal) = Iio (x / p.1) := by ext y; exact ⟨fun h => EReal.coe_lt_coe_iff.mp h.2, fun h => ⟨EReal.bot_lt_coe y, EReal.coe_lt_coe_iff.mpr h⟩⟩
    unfold TruncatedTilt.Tilt.mass
    rw [s]
    simp only [e, integral_const_mul]
    have k := Measure.integral_comp_div (fun y => (Iio (x / p.1)).indicator (fun y => exp (T.psi (v p) y)) y) p.1
    have m : (fun z : ℝ => (Iio (x / p.1)).indicator (fun y => exp (T.psi (v p) y)) (z / p.1)) = (Iio x).indicator fun z => exp (T.psi (v p) (z / p.1)) := by
      funext z
      by_cases hz : z < x
      · rw [indicator_of_mem (show z / p.1 ∈ Iio (x / p.1) from div_lt_div_of_pos_right hz hp), indicator_of_mem (show z ∈ Iio x from hz)]
      · rw [indicator_of_notMem (show z / p.1 ∉ Iio (x / p.1) from fun h => hz ((div_lt_div_iff_of_pos_right hp).mp h)), indicator_of_notMem (show z ∉ Iio x from hz)]
    rw [m, integral_indicator measurableSet_Iio, integral_indicator measurableSet_Iio, abs_of_pos hp, smul_eq_mul] at k
    rw [k]
    have := hp.ne'
    field_simp
    linear_combination -(∫ y in Iio (x / p.1), exp (T.psi (v p) y)) * c
  · have s : stretch ⊥ ⊤ = univ := by ext y; exact ⟨fun _ => mem_univ _, fun _ => ⟨EReal.bot_lt_coe y, EReal.coe_lt_top y⟩⟩
    unfold TruncatedTilt.Tilt.mass
    rw [s, Measure.restrict_univ]
    simp only [e, integral_const_mul]
    have k := Measure.integral_comp_div (fun y => exp (T.psi (v p) y)) p.1
    rw [abs_of_pos hp, smul_eq_mul] at k
    rw [k]
    have := hp.ne'
    field_simp
    linear_combination -(∫ y, exp (T.psi (v p) y)) * c

lemma tilt_near (u : Ultrafilter ℕ) (s ζ x : ℕ → ℝ) (z y : ℝ) (hs : Tendsto s u atTop) (hζ : Tendsto ζ u (𝓝 z)) (hx : Tendsto x u (𝓝 y)) :
    Tendsto (fun k => T.mass (v (s k, ζ k)) ⊥ ((x k / s k : ℝ) : EReal) / T.mass (v (s k, ζ k)) ⊥ ⊤) u (𝓝 (normal.F (z + y))) := by
  obtain ⟨i1, i2⟩ := near_integrals hv z y
  obtain ⟨n1, n2⟩ := normal_integrals z y
  rw [n1] at i1; rw [n2] at i2
  have all := allArea_pos
  have l1 := i1.comp ((hs.prodMk hζ).prodMk hx)
  have l2 := i2.comp (hs.prodMk hζ)
  have := l1.div l2 (mul_pos (exp_pos _) all).ne'
  have e : exp (z ^ 2 / 2) * area (z + y) / (exp (z ^ 2 / 2) * allArea) = normal.F (z + y) := mul_div_mul_left _ _ (exp_pos _).ne'
  rw [e] at this
  refine this.congr' ?_
  filter_upwards [hs.eventually_gt_atTop 0] with k hk
  obtain ⟨m1, m2⟩ := mass_near (T := T) (v := v) (p := (s k, ζ k)) hk
  simp only [Pi.div_apply, Function.comp_apply]
  rw [m1, m2, mul_div_mul_left _ _ (div_pos (exp_pos _) hk).ne']

lemma tilt_dens (u : Ultrafilter ℕ) (s ζ : ℕ → ℝ) (z : ℝ) (hs : Tendsto s u atTop) (hζ : Tendsto ζ u (𝓝 z)) :
    Tendsto (fun k => exp (T.psi (v (s k, ζ k)) 0) / T.mass (v (s k, ζ k)) ⊥ ⊤ / s k) u (𝓝 (normal.f z)) := by
  obtain ⟨-, i2⟩ := near_integrals hv z 0
  rw [(normal_integrals z 0).2] at i2
  have all := allArea_pos
  have l2 := (i2.comp (hs.prodMk hζ)).inv₀ (mul_pos (exp_pos _) all).ne'
  have e : (exp (z ^ 2 / 2) * allArea)⁻¹ = normal.f z := by
    change _ = bell z / allArea
    unfold bell; rw [show -z ^ 2 / 2 = -(z ^ 2 / 2) by ring, exp_neg]; field_simp
  rw [e] at l2
  refine l2.congr' ?_
  filter_upwards [hs.eventually_gt_atTop 0] with k hk
  obtain ⟨-, m2⟩ := mass_near (T := T) (v := v) (p := (s k, ζ k)) hk
  simp only [Function.comp_apply]
  rw [m2]
  have := (exp_pos (T.psi (v (s k, ζ k)) 0)).ne'
  have hk : s k ≠ 0 := hk.ne'
  generalize ∫ z, exp (near T v (s k, ζ k) z) = J
  field_simp

omit hv in
lemma dens_cont (h : Shape T) : Continuous fun θ : Inside => exp (T.psi θ 0) / T.mass θ ⊥ ⊤ := by
  have c1 : Continuous fun θ : Inside => T.psi θ 0 := by unfold TruncatedTilt.Tilt.psi; fun_prop
  have c2 : Continuous fun θ : Inside => T.mass θ ⊥ ⊤ := by
    refine continuous_iff_continuousAt.mpr fun θ => ?_
    have in' : Tendsto (fun θ : Inside => (θ : ℝ × ℝ)) (𝓝 θ) (𝓝[Corner] (θ : ℝ × ℝ)) := tendsto_nhdsWithin_iff.mpr ⟨continuous_subtype_val.continuousAt, .of_forall fun θ => inner_corner θ.2⟩
    exact (cont_whole h (inner_corner θ.2) θ.2.1 (.inl θ.2.2)).tendsto.comp in'
  exact (continuous_exp.comp c1).div c2 fun θ => (TruncatedTiltLaws.total_pos h θ).ne'

lemma tilt_fair (R : ℝ) : ∃ S, 0 < S ∧ (∀ p : ℝ × ℝ, S ≤ p.1 → |p.2| ≤ R → StrictMono (fun e => T.mass (v p) ⊥ e / T.mass (v p) ⊥ ⊤) ∧ 0 ≤ T.mass (v p) ⊥ ⊥ / T.mass (v p) ⊥ ⊤ ∧ T.mass (v p) ⊥ ⊤ / T.mass (v p) ⊥ ⊤ = 1 ∧
      0 < exp (T.psi (v p) 0) / T.mass (v p) ⊥ ⊤) ∧ (∀ e, ContinuousOn (fun p => T.mass (v p) ⊥ e / T.mass (v p) ⊥ ⊤) {p | S ≤ p.1 ∧ |p.2| ≤ R}) ∧ ContinuousOn (fun p => exp (T.psi (v p) 0) / T.mass (v p) ⊥ ⊤) {p | S ≤ p.1 ∧ |p.2| ≤ R} := by
  classical
  obtain ⟨S, S1, hin⟩ := hv.inside R
  have co := hv.cont S R S1
  let b : ℝ × ℝ → Inside := fun p => if hp : v p ∈ Inside then ⟨v p, hp⟩ else ⟨(1, 1), one_pos, one_pos⟩
  have eb : ∀ p ∈ Steepness S R, (b p : ℝ × ℝ) = v p := fun p hp => by simp only [b, dif_pos (hin p hp)]
  have lift : ContinuousOn b (Steepness S R) := (Topology.IsInducing.subtypeVal.continuousOn_iff).mpr (co.congr fun p hp => eb p hp)
  have up : ∀ (θ : Inside) e, (h.member θ).upTo e = T.mass θ ⊥ e / T.mass θ ⊥ ⊤ := fun θ e => rfl
  refine ⟨S, by linarith, fun p h1 h2 => ?_, fun e => ?_, ?_⟩
  · have m := (h.member ⟨v p, hin p ⟨h1, h2⟩⟩).mono
    have m1 := (h.member ⟨v p, hin p ⟨h1, h2⟩⟩).bot
    have m2 := (h.member ⟨v p, hin p ⟨h1, h2⟩⟩).top
    have m3 := (h.member ⟨v p, hin p ⟨h1, h2⟩⟩).dens_pos 0
    rw [up] at m1 m2
    exact ⟨m, m1.ge, m2, m3⟩
  · induction e with
    | bot => simp only [mass_self, zero_div]; exact continuousOn_const
    | top =>
      refine (continuousOn_const (c := (1 : ℝ))).congr fun p hp => ?_
      have := (h.member (b p)).top; rwa [up, eb p hp] at this
    | coe x =>
      refine ((share_cont h x).comp_continuousOn lift).congr fun p hp => ?_
      simp only [Function.comp_apply]; rw [up, eb p hp]
  · refine ((dens_cont h).comp_continuousOn lift).congr fun p hp => ?_
    simp only [Function.comp_apply]; rw [eb p hp]

/-- **A steep member is close to 0 a normal law.** -/
theorem tilt_scaled : Scaled normal 0 ⊥ (fun p e => T.mass (v p) ⊥ e / T.mass (v p) ⊥ ⊤) (fun p => exp (T.psi (v p) 0) / T.mass (v p) ⊥ ⊤) where
  before := EReal.bot_lt_coe 0
  near u s ζ x z y hs hζ hx := by simpa only [zero_add] using tilt_near hv u s ζ x z y hs hζ hx
  dens u s ζ z hs hζ := tilt_dens hv u s ζ z hs hζ
  start _ _ _ _ _ _ := by simp only [mass_self, zero_div]; exact tendsto_const_nhds
  fair R := tilt_fair hv R

end

/-! ## The three -/

/-- `s² (exp (c / s) - 1 - c / s)` tends to `c² / 2`. -/
lemma quad (c : ℝ) : Tendsto (fun s : ℝ => s ^ 2 * (exp (c / s) - 1 - c / s)) atTop (𝓝 (c ^ 2 / 2)) := by
  have r : Tendsto (fun s : ℝ => |c| ^ 3 / s) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
  rw [← tendsto_sub_nhds_zero_iff]
  refine squeeze_zero_norm' ?_ r
  filter_upwards [eventually_ge_atTop (max 1 |c|)] with s hs
  have s0 : 0 < s := lt_of_lt_of_le one_pos ((le_max_left _ _).trans hs)
  have x1 : |c / s| ≤ 1 := by rw [abs_div, abs_of_pos s0, div_le_one s0]; exact (le_max_right _ _).trans hs
  have b := Real.exp_bound x1 (show 0 < 3 by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at b
  norm_num at b
  have e : s ^ 2 * (exp (c / s) - 1 - c / s) - c ^ 2 / 2 = s ^ 2 * (exp (c / s) - (1 + c / s + (c / s) ^ 2 / 2)) := by field_simp; ring
  rw [norm_eq_abs, e, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < s ^ 2)]
  have q : |c / s| ^ 3 = |c| ^ 3 / s ^ 3 := by rw [abs_div, abs_of_pos s0, div_pow]
  calc s ^ 2 * |exp (c / s) - (1 + c / s + (c / s) ^ 2 / 2)| ≤ s ^ 2 * |c / s| ^ 3 := by
        refine mul_le_mul_of_nonneg_left (b.trans ?_) (by positivity)
        have : 0 ≤ |c / s| ^ 3 := by positivity
        linarith
    _ = |c| ^ 3 / s := by rw [q]; field_simp

lemma place_way (z₀ z : ℝ) : Tendsto (fun p : ℝ × ℝ => p.2 * z) (atTop ×ˢ 𝓝 z₀) (𝓝 (z₀ * z)) := tendsto_snd.mul_const z

lemma steep_far {S R : ℝ} {p : ℝ × ℝ} (hS : S = |R| + 1) (hp : p ∈ Steepness S R) : 1 ≤ p.1 ∧ 1 ≤ p.1 - p.2 ∧ 1 ≤ p.1 + p.2 := by
  obtain ⟨h1, h2⟩ := hp
  have := le_abs_self R; have := abs_nonneg R; have := le_abs_self p.2; have := neg_abs_le p.2
  refine ⟨?_, ?_, ?_⟩ <;> linarith

lemma gamma_local : Local gammaShape fun p => (p.1 ^ 2 - p.2 * p.1, p.1 ^ 2) where
  inside R := ⟨|R| + 1, by linarith [abs_nonneg R], fun p hp => by
    obtain ⟨a, b, -⟩ := steep_far rfl hp
    exact ⟨by dsimp only; nlinarith, by dsimp only; positivity⟩⟩
  cont _ _ _ := Continuous.continuousOn (by fun_prop)
  slope p _ := by simp only [Slopes.slope, gammaShape, exp_zero]; ring
  limit z₀ z := by
    have q := (quad z).comp (tendsto_fst (f := atTop) (g := 𝓝 z₀))
    refine ((place_way z₀ z).neg.sub q).congr' ?_
    filter_upwards [tendsto_fst.eventually (eventually_gt_atTop 0)] with p hp
    simp only [near, TruncatedTilt.Tilt.psi, gamma, Function.comp_apply, exp_zero]; field_simp; ring

lemma beta_local : Local betaShape fun p => (2 * p.1 ^ 2 - p.2 * p.1, 2 * p.1 ^ 2 + p.2 * p.1) where
  inside R := ⟨|R| + 1, by linarith [abs_nonneg R], fun p hp => by
    obtain ⟨a, b, c⟩ := steep_far rfl hp
    exact ⟨by dsimp only; nlinarith, by dsimp only; nlinarith⟩⟩
  cont _ _ _ := Continuous.continuousOn (by fun_prop)
  slope p _ := by simp only [Slopes.slope, betaShape, exp_zero]; ring
  limit z₀ z := by
    -- `s² (cosh (z / (2 s)) - 1)` tends to `z² / 8`, and so does `s²` times its log
    have q : Tendsto (fun s : ℝ => s ^ 2 * (cosh (z / 2 / s) - 1)) atTop (𝓝 (z ^ 2 / 8)) := by
      have := ((quad (z / 2)).add (quad (-(z / 2)))).div_const 2
      refine (this.congr fun s => ?_).trans (le_of_eq (by congr 1; ring))
      rw [cosh_eq, neg_div]; ring
    have q0 : Tendsto (fun s : ℝ => cosh (z / 2 / s) - 1) atTop (𝓝 0) := by
      have := (continuous_cosh.tendsto 0).comp (tendsto_const_nhds.div_atTop tendsto_id : Tendsto (fun s : ℝ => z / 2 / s) atTop (𝓝 0))
      rw [cosh_zero] at this; simpa using this.sub_const 1
    have l : Tendsto (fun s : ℝ => s ^ 2 * log (cosh (z / 2 / s))) atTop (𝓝 (z ^ 2 / 8)) := by
      have low := q.mul (q0.const_sub 1)
      rw [sub_zero, mul_one] at low
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le low q (fun s => ?_) fun s => ?_
      · have c1 := one_le_cosh (z / 2 / s)
        have c0 : 0 < cosh (z / 2 / s) := by linarith
        have := one_sub_inv_le_log_of_pos c0
        have k : (cosh (z / 2 / s) - 1) * (1 - (cosh (z / 2 / s) - 1)) ≤ 1 - (cosh (z / 2 / s))⁻¹ := by
          rw [← sub_nonneg]
          have e : 1 - (cosh (z / 2 / s))⁻¹ - (cosh (z / 2 / s) - 1) * (1 - (cosh (z / 2 / s) - 1)) = (cosh (z / 2 / s) - 1) ^ 3 / cosh (z / 2 / s) := by field_simp; ring
          rw [e]; have : 0 ≤ cosh (z / 2 / s) - 1 := by linarith
          positivity
        have := mul_le_mul_of_nonneg_left (k.trans this) (sq_nonneg s)
        dsimp only; linarith
      · have := log_le_sub_one_of_pos (cosh_pos (z / 2 / s))
        exact mul_le_mul_of_nonneg_left this (sq_nonneg s)
    have l' := (l.comp (tendsto_fst (f := atTop) (g := 𝓝 z₀))).const_mul 4
    refine (((place_way z₀ z).neg.sub l').congr' ?_).trans (le_of_eq (by congr 1; ring))
    filter_upwards [tendsto_fst.eventually (eventually_gt_atTop 0)] with p hp
    have e : log (1 + exp (z / p.1)) = z / 2 / p.1 + log 2 + log (cosh (z / 2 / p.1)) := by
      rw [← log_exp (z / 2 / p.1), ← log_mul (exp_pos _).ne' two_ne_zero, ← log_mul (by positivity) (cosh_pos _).ne', cosh_eq, log_exp]
      congr 1
      have a : exp (z / p.1) = exp (z / 2 / p.1) * exp (z / 2 / p.1) := by rw [← exp_add]; congr 1; ring
      have b : exp (z / 2 / p.1) * exp (-(z / 2 / p.1)) = 1 := by rw [← exp_add]; simp
      rw [a]; linear_combination -b
    simp only [near, TruncatedTilt.Tilt.psi, TruncatedTilt.beta, Function.comp_apply, exp_zero, e]
    rw [show (1 : ℝ) + 1 = 2 by norm_num]; field_simp; ring

lemma inverse_local : Local inverseShape fun p => ((p.1 ^ 2 - p.2 * p.1 + 1 / 2) / 2, (p.1 ^ 2 + p.2 * p.1 - 1 / 2) / 2) where
  inside R := ⟨|R| + 1, by linarith [abs_nonneg R], fun p hp => by
    obtain ⟨a, b, c⟩ := steep_far rfl hp
    exact ⟨by dsimp only; nlinarith, by dsimp only; nlinarith⟩⟩
  cont _ _ _ := Continuous.continuousOn (by fun_prop)
  slope p _ := by simp only [Slopes.slope, inverseShape, neg_zero, exp_zero]; ring
  limit z₀ z := by
    have q1 := (quad z).comp (tendsto_fst (f := atTop) (g := 𝓝 z₀))
    have q2 := (quad (-z)).comp (tendsto_fst (f := atTop) (g := 𝓝 z₀))
    have inv : Tendsto (fun p : ℝ × ℝ => (p.1)⁻¹) (atTop ×ˢ 𝓝 z₀) (𝓝 0) := tendsto_inv_atTop_zero.comp tendsto_fst
    have c : Tendsto (fun p : ℝ × ℝ => p.2 * (p.1)⁻¹ - 1 / 2 * ((p.1)⁻¹ * (p.1)⁻¹)) (atTop ×ˢ 𝓝 z₀) (𝓝 0) := by
      have := (tendsto_snd.mul inv).sub ((inv.mul inv).const_mul (1 / 2)); simpa using this
    have a1 := (((c.const_sub 1).div_const 2).mul q2)
    have a2 := (((c.const_add 1).div_const 2).mul q1)
    refine ((((place_way z₀ z).neg.sub a1).sub a2).congr' ?_).trans (le_of_eq (by congr 1; ring))
    filter_upwards [tendsto_fst.eventually (eventually_gt_atTop 0)] with p hp
    simp only [near, TruncatedTilt.Tilt.psi, inverseGaussian, Function.comp_apply, neg_zero, exp_zero, neg_div]; field_simp; ring

lemma tilt_three (h : Shape T) (θ : Inside) (d e M w : ℝ) (hL : ∀ i, (threeRows 0 ⊥ d e M w i).Legal) :
    T.lik (threeRows 0 ⊥ d e M w) θ = threeLik 0 ⊥ d e M w (fun e => T.mass θ ⊥ e / T.mass θ ⊥ ⊤) (exp (T.psi θ 0) / T.mass θ ⊥ ⊤) := by
  rw [← member_lik h hL]
  have top := (h.member θ).top
  unfold TruncatedMembers.Member.lik; rw [Fin.sum_univ_three]
  simp only [threeRows, TruncatedMembers.Member.add, TruncatedMembers.Member.seen, TruncatedMembers.Member.chance, one_mul, top, threeLik]
  rfl

/-- **Theorem 9a for one of the three**, with the way from the parameters to the steepness and the place, `σ`. -/
lemma tilt_two_peaks {h : Shape T} {v : ℝ × ℝ → ℝ × ℝ} (hv : Local h v) {σ : ℝ × ℝ → ℝ × ℝ} (hσ : ContinuousOn σ Inside) (h1 : ∀ p : ℝ × ℝ, 0 < p.1 → σ (v p) = p) (h2 : ∀ θ ∈ Inside, v (σ θ) = θ) :
    ∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => T.lik D θ := by
  obtain ⟨R, -, hR⟩ := two_scales (tilt_scaled hv) TruncatedGather.normal_steep normal_bounded
  obtain ⟨S, S1, hin⟩ := hv.inside R
  obtain ⟨d, e, M, w, d0, -, e0, he, M0, w0, w1, hp⟩ := hR S 1 one_pos
  refine ⟨threeRows 0 ⊥ d e M w, threeRows_kinds d0 e0 he M0 w0 w1, ?_⟩
  refine two_peaks_in (σ := σ) (v := v) (O := Inside) (S := S) (R := R) isOpen_inner hσ (hv.cont S R S1) ⟨(1, 1), one_pos, one_pos⟩ (fun p hp => ⟨hin p hp, h1 p (by linarith [hp.1])⟩) (fun θ _ => ⟨θ.2, h2 θ θ.2, ?_⟩) hp
  rw [tilt_three h θ d e M w (threeRows_legal d0 e0 he M0 w0 w1), h2 θ θ.2]

/-- A root and a share of it are continuous where the root is above 0. -/
lemma way_cont {q n : ℝ × ℝ → ℝ} (hq : Continuous q) (hn : Continuous n) (h : ∀ θ ∈ Inside, 0 < q θ) : ContinuousOn (fun θ => (√(q θ), n θ / √(q θ))) Inside := by
  have c := (continuous_sqrt.comp hq).continuousOn (s := Inside)
  exact c.prodMk (hn.continuousOn.div c fun θ hθ => (sqrt_pos.mpr (h θ hθ)).ne')

lemma gamma_two_peaks : ∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => gamma.lik D θ := by
  refine tilt_two_peaks gamma_local (σ := fun θ => (√θ.2, (θ.2 - θ.1) / √θ.2)) ?_ (fun p hp => ?_) fun θ hθ => ?_
  · exact way_cont continuous_snd (continuous_snd.sub continuous_fst) fun θ hθ => hθ.2
  · ext
    · simp only [sqrt_sq hp.le]
    · simp only [sqrt_sq hp.le]; field_simp; ring
  · have s := sqrt_pos.mpr hθ.2
    have q := sq_sqrt hθ.2.le
    ext
    · simp only; rw [q]; field_simp; ring
    · simp only; exact q

lemma beta_two_peaks : ∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => TruncatedTilt.beta.lik D θ := by
  refine tilt_two_peaks beta_local (σ := fun θ => (√((θ.1 + θ.2) / 4), (θ.2 - θ.1) / 2 / √((θ.1 + θ.2) / 4))) ?_ (fun p hp => ?_) fun θ hθ => ?_
  · exact way_cont ((continuous_fst.add continuous_snd).div_const 4) ((continuous_snd.sub continuous_fst).div_const 2) fun θ hθ => div_pos (add_pos hθ.1 hθ.2) (by norm_num)
  · have e : (2 * p.1 ^ 2 - p.2 * p.1 + (2 * p.1 ^ 2 + p.2 * p.1)) / 4 = p.1 ^ 2 := by ring
    ext
    · simp only [e, sqrt_sq hp.le]
    · simp only [e, sqrt_sq hp.le]; field_simp; ring
  · have p4 : 0 < (θ.1 + θ.2) / 4 := by have := hθ.1; have := hθ.2; linarith
    have s := sqrt_pos.mpr p4
    have q := sq_sqrt p4.le
    have k : (θ.2 - θ.1) / 2 / √((θ.1 + θ.2) / 4) * √((θ.1 + θ.2) / 4) = (θ.2 - θ.1) / 2 := div_mul_cancel₀ _ s.ne'
    ext
    · simp only; rw [q, k]; ring
    · simp only; rw [q, k]; ring

lemma inverse_two_peaks : ∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => inverseGaussian.lik D θ := by
  refine tilt_two_peaks inverse_local (σ := fun θ => (√(θ.1 + θ.2), (θ.2 - θ.1 + 1 / 2) / √(θ.1 + θ.2))) ?_ (fun p hp => ?_) fun θ hθ => ?_
  · exact way_cont (continuous_fst.add continuous_snd) ((continuous_snd.sub continuous_fst).add continuous_const) fun θ hθ => add_pos hθ.1 hθ.2
  · have e : (p.1 ^ 2 - p.2 * p.1 + 1 / 2) / 2 + (p.1 ^ 2 + p.2 * p.1 - 1 / 2) / 2 = p.1 ^ 2 := by ring
    ext
    · simp only [e, sqrt_sq hp.le]
    · simp only [e, sqrt_sq hp.le]; field_simp; ring
  · have p4 : 0 < θ.1 + θ.2 := add_pos hθ.1 hθ.2
    have s := sqrt_pos.mpr p4
    have q := sq_sqrt p4.le
    have k : (θ.2 - θ.1 + 1 / 2) / √(θ.1 + θ.2) * √(θ.1 + θ.2) = θ.2 - θ.1 + 1 / 2 := div_mul_cancel₀ _ s.ne'
    ext
    · simp only; rw [q, k]; ring
    · simp only; rw [q, k]; ring

/-- **Theorem 9a** of truncated.rst. For every family on the page there are data on which the likelihood has two peaks: two closed and bounded sets that do not meet, each with a point inside that is the highest of it, all of its rim being lower. The data are an exact
failure seen from a late start, units found failed, and units still running: for the seven families, by the four laws; for the Gamma, the Beta and the InverseGaussian; for the BirnbaumSaunders; and for the Gompertz too. -/
theorem every_family_two_peaks :
    (∀ F : Family, ∃ D, ThreeKinds D ∧ TwoPeaks fun p : Members => F.law.lik D p.1.1 p.1.2) ∧ (∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => gamma.lik D θ) ∧ (∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => TruncatedTilt.beta.lik D θ) ∧
      (∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => inverseGaussian.lik D θ) ∧ (∃ D, ThreeKinds D ∧ TwoPeaks fun θ : Inside => TruncatedPlanes.saundersLik D θ) ∧
      ∃ D, ThreeKinds D ∧ TruncatedGomp.Aged D ∧ TwoPeaks fun θ : TruncatedGompLimits.Gomp => TruncatedGomp.gompLine D θ.1.1 θ.1.2 :=
  ⟨fun F => law_two_peaks F.steep (families_bounded F), gamma_two_peaks, beta_two_peaks, inverse_two_peaks, saunders_two_peaks, gompertz_two_peaks⟩

end Surpyval.TruncatedEveryFamilyTilts

#print axioms Surpyval.TruncatedEveryFamilyTilts.every_family_two_peaks
