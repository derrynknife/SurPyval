import Mathlib

/-!
# The chance of a range, to the second order

`docs/proofs/direct_moments_and_spacings.rst`, Lemma 5, for any law whose log density `h` has a second slope below 0: the second slope of the log of the
chance of a range, as its ends move, is minus the mean of something above 0. The range can have no end on one side.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.DirectSpacingsLaw

/-- A law on the line whose log density `h` is smooth, with a second slope below 0 everywhere. `h1` and `h2` are its slopes. -/
structure Law where
  h : ℝ → ℝ
  h1 : ℝ → ℝ
  h2 : ℝ → ℝ
  smooth : ContDiff ℝ 3 h
  d1 : ∀ w, HasDerivAt h (h1 w) w
  d2 : ∀ w, HasDerivAt h1 (h2 w) w
  bends : ∀ w, h2 w < 0
  whole : Integrable fun w => exp (h w)
  one : ∫ w, exp (h w) = 1

namespace Law

variable (K : Law)

/-- The density. -/
noncomputable def phi (w : ℝ) : ℝ := exp (K.h w)
/-- The share below `w`, and above it. -/
noncomputable def F (w : ℝ) : ℝ := ∫ x in Iic w, K.phi x
noncomputable def S (w : ℝ) : ℝ := ∫ x in Ioi w, K.phi x

/-- The law seen in a mirror. -/
noncomputable def mirror : Law where
  h w := K.h (-w)
  h1 w := -K.h1 (-w)
  h2 w := K.h2 (-w)
  smooth := K.smooth.comp contDiff_neg
  d1 w := ((K.d1 (-w)).comp w (hasDerivAt_neg w)).congr_deriv (by ring)
  d2 w := ((K.d2 (-w)).comp w (hasDerivAt_neg w)).neg.congr_deriv (by ring)
  bends w := K.bends (-w)
  whole := K.whole.comp_neg
  one := (integral_neg_eq_self (fun w => exp (K.h w)) volume).trans K.one

lemma phi_pos (w : ℝ) : 0 < K.phi w := exp_pos _
lemma hasDerivAt_phi (w : ℝ) : HasDerivAt K.phi (K.phi w * K.h1 w) w := (K.d1 w).exp
lemma cont_phi : Continuous K.phi := continuous_iff_continuousAt.2 fun w => (K.hasDerivAt_phi w).continuousAt
lemma integrable_phi : Integrable K.phi := K.whole

lemma mirror_phi (w : ℝ) : K.mirror.phi w = K.phi (-w) := rfl

lemma S_eq (w : ℝ) : K.S w = K.mirror.F (-w) := by
  rw [S, F]
  have := integral_comp_neg_Iic (-w) K.phi
  rw [neg_neg] at this
  exact this.symm

lemma F_eq (w : ℝ) : K.F w = K.mirror.S (-w) := by
  rw [S_eq, neg_neg]; simp only [F, mirror_phi, neg_neg]

lemma F_add_S (w : ℝ) : K.F w + K.S w = 1 := by
  have h := setIntegral_union (Iic_disjoint_Ioi (le_refl w)) measurableSet_Ioi
    K.integrable_phi.integrableOn K.integrable_phi.integrableOn (μ := volume)
  rw [Iic_union_Ioi, setIntegral_univ] at h
  rw [F, S, ← h]; exact K.one

lemma range_eq {p q : ℝ} (_ : p ≤ q) : ∫ w in p..q, K.phi w = K.F q - K.F p :=
  (intervalIntegral.integral_Iic_sub_Iic K.integrable_phi.integrableOn K.integrable_phi.integrableOn).symm

lemma hasDerivAt_F (w : ℝ) : HasDerivAt K.F (K.phi w) w := by
  have h := (intervalIntegral.integral_hasDerivAt_right (a := 0) (b := w) (K.cont_phi.intervalIntegrable _ _)
    (K.cont_phi.stronglyMeasurableAtFilter _ _) K.cont_phi.continuousAt).add_const (K.F 0)
  refine h.congr_of_eventuallyEq (Eventually.of_forall fun x => ?_)
  have := intervalIntegral.integral_Iic_sub_Iic (μ := volume) (a := 0) (b := x) K.integrable_phi.integrableOn
    K.integrable_phi.integrableOn
  change K.F x = (∫ x in (0 : ℝ)..x, K.phi x) + K.F 0
  rw [← this, F, F]; ring

lemma hasDerivAt_S (w : ℝ) : HasDerivAt K.S (-K.phi w) w := by
  have : K.S = fun w => 1 - K.F w := by funext w; linarith [K.F_add_S w]
  rw [this]; exact (K.hasDerivAt_F w).const_sub 1

lemma F_strictMono : StrictMono K.F := strictMono_of_deriv_pos fun w => by
  rw [(K.hasDerivAt_F w).deriv]; exact K.phi_pos w

lemma F_nonneg (w : ℝ) : 0 ≤ K.F w := setIntegral_nonneg measurableSet_Iic fun x _ => (K.phi_pos x).le
lemma F_pos (w : ℝ) : 0 < K.F w := (K.F_nonneg (w - 1)).trans_lt (K.F_strictMono (by linarith))
lemma S_pos (w : ℝ) : 0 < K.S w := by rw [S_eq]; exact K.mirror.F_pos _
lemma F_lt_one (w : ℝ) : K.F w < 1 := by linarith [K.F_add_S w, K.S_pos w]
lemma S_lt_one (w : ℝ) : K.S w < 1 := by linarith [K.F_add_S w, K.F_pos w]
lemma range_pos {p q : ℝ} (hpq : p < q) : 0 < K.F q - K.F p := sub_pos.2 (K.F_strictMono hpq)

/-! ## The tails -/

lemma h1_anti : StrictAnti K.h1 := strictAnti_of_deriv_neg fun w => by rw [(K.d2 w).deriv]; exact K.bends w

/-- `h` is nowhere above its tangents. -/
lemma tangent (w x : ℝ) : K.h x ≤ K.h w + K.h1 w * (x - w) := by
  have hc : ConcaveOn ℝ univ K.h := by
    refine AntitoneOn.concaveOn_of_deriv convex_univ (fun x _ => (K.d1 x).continuousAt.continuousWithinAt)
      (fun x _ => (K.d1 x).differentiableAt.differentiableWithinAt) ?_
    have : deriv K.h = K.h1 := funext fun w => (K.d1 w).deriv
    rw [this]; exact K.h1_anti.antitone.antitoneOn _
  rcases lt_trichotomy w x with hl | rfl | hl
  · have := ConcaveOn.slope_le_of_hasDerivAt hc (mem_univ w) (mem_univ x) hl (K.d1 w)
    rw [slope_def_field, div_le_iff₀ (by linarith)] at this; linarith
  · simp
  · have := ConcaveOn.le_slope_of_hasDerivAt hc (mem_univ x) (mem_univ w) hl (K.d1 w)
    rw [slope_def_field, le_div_iff₀ (by linarith)] at this; linarith

/-- Below some place the density rises. -/
lemma exists_rise : ∃ w, 0 < K.h1 w := by
  by_contra h
  push Not at h
  have ha : Antitone K.h := antitone_of_deriv_nonpos (fun w => (K.d1 w).differentiableAt) fun w => by
    rw [(K.d1 w).deriv]; exact h w
  -- then it is at least `phi 0` on all of the left half
  have hi : IntegrableOn (fun _ : ℝ => K.phi 0) (Iic 0) := by
    refine Integrable.mono' (K.integrable_phi.integrableOn (s := Iic 0)) aestronglyMeasurable_const ?_
    refine (ae_restrict_iff' measurableSet_Iic).2 (Eventually.of_forall fun x hx => ?_)
    rw [norm_of_nonneg (K.phi_pos 0).le]
    exact exp_le_exp.2 (ha hx)
  rw [integrableOn_const_iff] at hi
  rcases hi with h0 | h0
  · exact (K.phi_pos 0).ne' (by simpa using h0)
  · simp at h0

/-- The left tail falls at least as fast as an exponential. -/
lemma F_le {w : ℝ} (hw : 0 < K.h1 w) (z : ℝ) : K.F z ≤ K.phi w / K.h1 w * exp (K.h1 w * (z - w)) := by
  have hi := integrableOn_exp_mul_Iic hw z
  have hv := integral_exp_mul_Iic hw z
  have h1 : ∀ x, K.phi x ≤ K.phi w * exp (-(K.h1 w * w)) * exp (K.h1 w * x) := fun x => by
    rw [phi, phi, ← exp_add, ← exp_add]
    exact exp_le_exp.2 (by linarith [K.tangent w x])
  calc K.F z ≤ ∫ x in Iic z, K.phi w * exp (-(K.h1 w * w)) * exp (K.h1 w * x) :=
        setIntegral_mono K.integrable_phi.integrableOn (hi.const_mul _) h1
    _ = K.phi w * exp (-(K.h1 w * w)) * (exp (K.h1 w * z) / K.h1 w) := by rw [integral_const_mul, hv]
    _ = _ := by rw [mul_sub, sub_eq_add_neg, exp_add]; ring

lemma F_le_here {w : ℝ} (hw : 0 < K.h1 w) : K.F w ≤ K.phi w / K.h1 w := by simpa using K.F_le hw w

lemma tendsto_F : Tendsto K.F atBot (𝓝 0) := by
  obtain ⟨w, hw⟩ := K.exists_rise
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ?_ K.F_nonneg (K.F_le hw)
  have : Tendsto (fun z => K.h1 w * (z - w)) atBot atBot :=
    (tendsto_atBot_add_const_right _ _ tendsto_id).const_mul_atBot hw
  simpa using (tendsto_exp_atBot.comp this).const_mul (K.phi w / K.h1 w)

/-! ## The identity -/

section Identity

/-- With `A` and `B` for the speeds of the two ends times the density there, over the chance `I` of the range, and `r` the share of the range up to
`w`: the speed `θ` of the page, and its slope. -/
noncomputable def theta (I A B : ℝ) (r : ℝ → ℝ) (w : ℝ) : ℝ := ((1 - r w) * A + r w * B) / (K.phi w / I)

variable {K} {I A B : ℝ} {r : ℝ → ℝ}

lemma hasDerivAt_theta (hI : 0 < I) {w : ℝ} (hr : HasDerivAt r (K.phi w / I) w) :
    HasDerivAt (K.theta I A B r) ((B - A) - K.h1 w * K.theta I A B r w) w := by
  have hp := K.phi_pos w
  have h := (((hr.const_sub 1).mul_const A).add (hr.mul_const B)).div ((K.hasDerivAt_phi w).div_const I) (by positivity)
  refine h.congr_deriv ?_
  unfold theta
  simp only [Pi.add_apply]
  field_simp
  ring

/-- What is integrated: `θ'² - h'' θ²`. -/
noncomputable def inner (K : Law) (I A B : ℝ) (r : ℝ → ℝ) (w : ℝ) : ℝ :=
  deriv (K.theta I A B r) w ^ 2 - K.h2 w * K.theta I A B r w ^ 2

lemma inner_nonneg (w : ℝ) : 0 ≤ K.inner I A B r w := by
  have := mul_nonneg (neg_nonneg.2 (K.bends w).le) (sq_nonneg (K.theta I A B r w))
  unfold inner; nlinarith [sq_nonneg (deriv (K.theta I A B r) w)]

/-- It is a slope. -/
lemma hasDerivAt_whole (hI : 0 < I) {w : ℝ} (hr : HasDerivAt r (K.phi w / I) w) :
    HasDerivAt (fun w => (B - A) ^ 2 * r w - K.phi w / I * K.h1 w * K.theta I A B r w ^ 2)
      (K.phi w / I * K.inner I A B r w) w := by
  have ht := K.hasDerivAt_theta (A := A) (B := B) hI hr
  have h := (hr.const_mul ((B - A) ^ 2)).sub
    ((((K.hasDerivAt_phi w).div_const I).mul (K.d2 w)).mul (ht.pow 2))
  refine h.congr_deriv ?_
  rw [inner, ht.deriv]
  simp only [Pi.pow_apply, Pi.mul_apply]
  push_cast
  ring

end Identity

/-! ## Two finite ends -/

/-- The share of the range from `p` to `q` that is below `w`. -/
noncomputable def shareIn (p q w : ℝ) : ℝ := (K.F w - K.F p) / (K.F q - K.F p)

/-- The second slope of the log of the chance of a range whose ends move at the speeds `p'` and `q'`, by the density and its slope at the ends. -/
lemma second_slope {p q p' q' : ℝ} (hpq : p < q) :
    ∃ g' : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t => log (∫ w in (p + t * p')..(q + t * q'), K.phi w)) (g' t) t) ∧
      HasDerivAt g' ((K.phi q * K.h1 q * q' ^ 2 - K.phi p * K.h1 p * p' ^ 2) / (K.F q - K.F p) -
        ((K.phi q * q' - K.phi p * p') / (K.F q - K.F p)) ^ 2) 0 := by
  have hl : ∀ c c' t : ℝ, HasDerivAt (fun t => c + t * c') c' t := fun c c' t => by
    simpa using ((hasDerivAt_id t).mul_const c').const_add c
  have near : ∀ᶠ t : ℝ in 𝓝 0, p + t * p' < q + t * q' := by
    have h1 : ContinuousAt (fun t : ℝ => p + t * p') 0 := (hl p p' 0).continuousAt
    have h2 : ContinuousAt (fun t : ℝ => q + t * q') 0 := (hl q q' 0).continuousAt
    exact h1.eventually_lt h2 (by simpa using hpq)
  have dF : ∀ t, HasDerivAt (fun t => K.F (q + t * q') - K.F (p + t * p')) (K.phi (q + t * q') * q' - K.phi (p + t * p') * p') t :=
    fun t => ((K.hasDerivAt_F _).comp t (hl q q' t)).sub ((K.hasDerivAt_F _).comp t (hl p p' t))
  refine ⟨fun t => (K.phi (q + t * q') * q' - K.phi (p + t * p') * p') / (K.F (q + t * q') - K.F (p + t * p')), ?_, ?_⟩
  · filter_upwards [near.eventually_nhds] with t ht
    refine ((dF t).log (K.range_pos ht.self_of_nhds).ne').congr_of_eventuallyEq ?_
    filter_upwards [ht] with s hs
    rw [K.range_eq hs.le]
  · have hI := (K.range_pos hpq).ne'
    have e := ((((K.hasDerivAt_phi _).comp 0 (hl q q' 0)).mul_const q').sub
      (((K.hasDerivAt_phi _).comp 0 (hl p p' 0)).mul_const p')).div (dF 0) (by simpa using hI)
    refine e.congr_deriv ?_
    simp only [zero_mul, add_zero, Pi.sub_apply, Function.comp]
    field_simp

/-- **Lemma 5** of direct_moments_and_spacings.rst for a range with two finite ends: the second slope of the log of its chance, as its ends move at the speeds `p'` and `q'`,
is `-E[θ'(W)² - h''(W) θ(W)²]`, and is below 0 unless both speeds are 0. -/
theorem range_second_slope {p q p' q' : ℝ} (hpq : p < q) :
    let I := ∫ w in p..q, K.phi w
    let r := fun w => (∫ x in p..w, K.phi x) / I
    let θ := fun w => ((1 - r w) * K.phi p * p' + r w * K.phi q * q') / K.phi w
    let c := -∫ w in p..q, (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / I)
    (∃ g' : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t => log (∫ w in (p + t * p')..(q + t * q'), K.phi w)) (g' t) t) ∧
      HasDerivAt g' c 0) ∧ (¬(p' = 0 ∧ q' = 0) → c < 0) := by
  intro I r θ c
  have hI : 0 < I := by simp only [I]; rw [K.range_eq hpq.le]; exact K.range_pos hpq
  have hIe : I = K.F q - K.F p := K.range_eq hpq.le
  have hr : ∀ w, HasDerivAt r (K.phi w / I) w := fun w =>
    (intervalIntegral.integral_hasDerivAt_right (K.cont_phi.intervalIntegrable _ _)
      (K.cont_phi.stronglyMeasurableAtFilter _ _) K.cont_phi.continuousAt).div_const I
  have eθ : θ = K.theta I (K.phi p * p' / I) (K.phi q * q' / I) r := by
    funext w
    have := K.phi_pos w
    simp only [θ, theta]
    field_simp
  have r0 : r p = 0 := by simp [r]
  have r1 : r q = 1 := by simp only [r]; exact div_self hI.ne'
  have θ0 : θ p = p' := by have := (K.phi_pos p).ne'; simp only [θ, r0]; field_simp; ring
  have θ1 : θ q = q' := by have := (K.phi_pos q).ne'; simp only [θ, r1]; field_simp; ring
  have dθ : ∀ w, HasDerivAt θ ((K.phi q * q' / I - K.phi p * p' / I) - K.h1 w * θ w) w := fun w => by
    rw [eθ]; exact hasDerivAt_theta hI (hr w)
  have cont : Continuous fun w => (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / I) := by
    have c1 : Continuous θ := continuous_iff_continuousAt.2 fun w => (dθ w).continuousAt
    have c2 : Continuous K.h1 := continuous_iff_continuousAt.2 fun w => (K.d2 w).continuousAt
    have c3 : Continuous K.h2 := by
      have e1 : deriv K.h = K.h1 := funext fun w => (K.d1 w).deriv
      have e2 : deriv K.h1 = K.h2 := funext fun w => (K.d2 w).deriv
      have := K.smooth.continuous_iteratedDeriv 2 (by norm_num)
      rwa [iteratedDeriv_succ, iteratedDeriv_one, e1, e2] at this
    have c4 : deriv θ = fun w => (K.phi q * q' / I - K.phi p * p' / I) - K.h1 w * θ w := funext fun w => (dθ w).deriv
    rw [c4]
    exact (((continuous_const.sub (c2.mul c1)).pow 2).sub (c3.mul (c1.pow 2))).mul (K.cont_phi.div_const I)
  have hint : ∫ w in p..q, (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / I) =
      ((K.phi q * q' / I - K.phi p * p' / I) ^ 2 - K.phi q / I * K.h1 q * q' ^ 2) - -(K.phi p / I * K.h1 p * p' ^ 2) := by
    have := intervalIntegral.integral_eq_sub_of_hasDerivAt
      (f := fun w => (K.phi q * q' / I - K.phi p * p' / I) ^ 2 * r w - K.phi w / I * K.h1 w * θ w ^ 2)
      (fun w _ => by
        have h := hasDerivAt_whole (A := K.phi p * p' / I) (B := K.phi q * q' / I) hI (hr w)
        rw [inner, ← eθ] at h
        exact h.congr_deriv (mul_comm _ _))
      (cont.intervalIntegrable p q)
    rw [this]
    simp only [r0, r1, θ0, θ1]; ring
  constructor
  · obtain ⟨g', h1, h2⟩ := K.second_slope (p' := p') (q' := q') hpq
    refine ⟨g', h1, h2.congr_deriv ?_⟩
    simp only [c]
    rw [hint, ← hIe]
    field_simp
    ring
  · intro hne
    have hw0 : ∀ w, 0 ≤ (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / I) := fun w => by
      have := mul_nonneg (neg_nonneg.2 (K.bends w).le) (sq_nonneg (θ w))
      have h3 : 0 ≤ deriv θ w ^ 2 - K.h2 w * θ w ^ 2 := by nlinarith [sq_nonneg (deriv θ w)]
      have := K.phi_pos w
      positivity
    simp only [c]
    rw [neg_lt_zero]
    -- at an end with a speed it is above 0
    have pos_at : ∀ w, θ w ≠ 0 → 0 < (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / I) := fun w h0 => by
      have := mul_pos (neg_pos.2 (K.bends w)) (by positivity : 0 < θ w ^ 2)
      have h3 : 0 < deriv θ w ^ 2 - K.h2 w * θ w ^ 2 := by nlinarith [sq_nonneg (deriv θ w)]
      have := K.phi_pos w
      positivity
    obtain ⟨e, he, h0⟩ : ∃ e ∈ Icc p q, θ e ≠ 0 := by
      by_cases hp : p' = 0
      · exact ⟨q, ⟨hpq.le, le_rfl⟩, by rw [θ1]; exact fun h => hne ⟨hp, h⟩⟩
      · exact ⟨p, ⟨le_rfl, hpq.le⟩, by rw [θ0]; exact hp⟩
    exact intervalIntegral.integral_pos hpq cont.continuousOn (fun w _ => hw0 w) ⟨e, he, pos_at e h0⟩

/-! ## An end on one side only -/

/-- What is not below 0 and is the slope of a function with a limit to the left has a finite integral there. -/
lemma integrable_left {W w' : ℝ → ℝ} (hW : ∀ x, HasDerivAt W (w' x) x) (h0 : ∀ x, 0 ≤ w' x) {l : ℝ}
    (lim : Tendsto W atBot (𝓝 l)) (q : ℝ) : IntegrableOn w' (Iic q) := by
  have hloc : ∀ a, a ≤ q → IntervalIntegrable w' volume a q := fun a ha =>
    intervalIntegral.intervalIntegrable_deriv_of_nonneg (fun x _ => (hW x).continuousAt.continuousWithinAt)
      (fun x _ => hW x) (fun x _ => h0 x)
  refine integrableOn_Iic_of_intervalIntegral_norm_tendsto (W q - l) q (l := atTop) (a := fun n : ℕ => q - n) (fun n => ?_) ?_ ?_
  · exact (intervalIntegrable_iff_integrableOn_Ioc_of_le (by simp)).1 (hloc _ (by simp))
  · exact tendsto_const_nhds.add_atBot (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop)
  · have hb : Tendsto (fun n : ℕ => q - (n : ℝ)) atTop atBot :=
      tendsto_const_nhds.add_atBot (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop)
    refine ((lim.comp hb).const_sub (W q)).congr fun n => ?_
    simp only [norm_eq_abs, abs_of_nonneg (h0 _), Function.comp]
    exact (intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hW x) (hloc _ (by simp))).symm

/-- **Lemma 5** of direct_moments_and_spacings.rst for a range without an end to the left. -/
theorem left_second_slope {q q' : ℝ} :
    let r := fun w => K.F w / K.F q
    let θ := fun w => r w * K.phi q * q' / K.phi w
    let c := -∫ w in Iic q, (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / K.F q)
    (∃ g' : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t => log (K.F (q + t * q'))) (g' t) t) ∧ HasDerivAt g' c 0) ∧
      (q' ≠ 0 → c < 0) := by
  intro r θ c
  have hI := K.F_pos q
  have hr : ∀ w, HasDerivAt r (K.phi w / K.F q) w := fun w => (K.hasDerivAt_F w).div_const _
  have eθ : θ = K.theta (K.F q) 0 (K.phi q * q' / K.F q) r := by
    funext w
    have := K.phi_pos w
    simp only [θ, theta]
    field_simp
    ring
  set D := K.phi q * q' / K.F q with hD
  have r1 : r q = 1 := div_self hI.ne'
  have θ1 : θ q = q' := by have := (K.phi_pos q).ne'; simp only [θ, r1]; field_simp
  let W : ℝ → ℝ := fun w => D ^ 2 * r w - K.phi w / K.F q * K.h1 w * θ w ^ 2
  have dW : ∀ w, HasDerivAt W ((deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / K.F q)) w := fun w => by
    have := hasDerivAt_whole (A := 0) (B := D) hI (hr w)
    rw [← eθ, sub_zero] at this
    refine this.congr_deriv ?_
    rw [inner, ← eθ]; ring
  have hw0 : ∀ w, 0 ≤ (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / K.F q) := fun w => by
    have := mul_nonneg (neg_nonneg.2 (K.bends w).le) (sq_nonneg (θ w))
    have h3 : 0 ≤ deriv θ w ^ 2 - K.h2 w * θ w ^ 2 := by nlinarith [sq_nonneg (deriv θ w)]
    have := K.phi_pos w
    positivity
  -- the boundary term goes away
  have lim : Tendsto W atBot (𝓝 0) := by
    obtain ⟨w0, hw⟩ := K.exists_rise
    have hr0 : Tendsto r atBot (𝓝 0) := by simpa using K.tendsto_F.div_const (K.F q)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (by simpa using hr0.const_mul (D ^ 2)) ?_ ?_ <;>
      filter_upwards [eventually_le_atBot w0] with w hle
    all_goals
      have h1 : 0 < K.h1 w := hw.trans_le (K.h1_anti.antitone hle)
      have hp := K.phi_pos w
      have hF := K.F_pos w
      have e : K.phi w / K.F q * K.h1 w * θ w ^ 2 = D ^ 2 * r w * (K.F w * K.h1 w / K.phi w) := by
        simp only [θ, r, hD]; field_simp
      have h2 : K.F w * K.h1 w / K.phi w ≤ 1 := by
        rw [div_le_one hp, ← le_div_iff₀ h1]; exact K.F_le_here h1
      have h3 : 0 ≤ D ^ 2 * r w := by have : 0 < r w := div_pos hF hI
                                      positivity
      simp only [W]
      rw [e]
    · nlinarith
    · have : 0 ≤ K.F w * K.h1 w / K.phi w := by positivity
      nlinarith
  have hi : IntegrableOn (fun w => (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / K.F q)) (Iic q) :=
    integrable_left dW hw0 lim q
  have hint : ∫ w in Iic q, (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / K.F q) =
      D ^ 2 - K.phi q / K.F q * K.h1 q * q' ^ 2 := by
    rw [integral_Iic_of_hasDerivAt_of_tendsto' (fun w _ => dW w) hi lim]
    simp only [W, r1, θ1]; ring
  have hl : ∀ t : ℝ, HasDerivAt (fun t => q + t * q') q' t := fun t => by
    simpa using ((hasDerivAt_id t).mul_const q').const_add q
  constructor
  · refine ⟨fun t => K.phi (q + t * q') * q' / K.F (q + t * q'), Eventually.of_forall fun t =>
      ((K.hasDerivAt_F _).comp t (hl t)).log (K.F_pos _).ne', ?_⟩
    have e := (((K.hasDerivAt_phi _).comp 0 (hl 0)).mul_const q').div ((K.hasDerivAt_F _).comp 0 (hl 0)) (K.F_pos _).ne'
    refine e.congr_deriv ?_
    simp only [c]
    rw [hint, hD]
    simp only [zero_mul, add_zero, Function.comp]
    field_simp
    ring
  · intro hq
    simp only [c]
    rw [neg_lt_zero]
    refine lt_of_lt_of_le ?_ (setIntegral_mono_set hi (ae_of_all _ hw0) 
      (Eventually.of_forall fun x hx => (hx : x ∈ Ioc (q - 1) q).2))
    rw [← intervalIntegral.integral_of_le (by linarith)]
    -- `W` rises from `q - 1` to `q`, strictly at `q`
    by_contra hle
    have hz := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := q - 1) (b := q) (fun w _ => dW w)
      ((intervalIntegrable_iff_integrableOn_Ioc_of_le (by linarith)).2 (hi.mono_set Ioc_subset_Iic_self))
    rw [hz] at hle
    have mono : MonotoneOn W (Icc (q - 1) q) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun y _ => (dW y).continuousAt.continuousWithinAt)
        (fun y _ => (dW y).differentiableAt.differentiableWithinAt) fun y _ => ?_
      rw [(dW y).deriv]; exact hw0 y
    have flat : ∀ y ∈ Icc (q - 1) q, W y = W q := fun y hy => by
      have h1 := mono ⟨le_rfl, by linarith⟩ hy hy.1
      have h2 := mono hy ⟨by linarith, le_rfl⟩ hy.2
      linarith
    have h0 : (deriv θ q ^ 2 - K.h2 q * θ q ^ 2) * (K.phi q / K.F q) = 0 := by
      have h1 : HasDerivWithinAt W 0 (Icc (q - 1) q) q :=
        (hasDerivWithinAt_const q _ (W q)).congr flat rfl
      exact (uniqueDiffOn_Icc (by linarith : q - 1 < q) q ⟨by linarith, le_rfl⟩).eq_deriv _ (dW q).hasDerivWithinAt h1
    have := mul_pos (neg_pos.2 (K.bends q)) (by rw [θ1]; positivity : 0 < θ q ^ 2)
    have h3 : 0 < deriv θ q ^ 2 - K.h2 q * θ q ^ 2 := by nlinarith [sq_nonneg (deriv θ q)]
    have h4 := K.phi_pos q
    have : 0 < (deriv θ q ^ 2 - K.h2 q * θ q ^ 2) * (K.phi q / K.F q) := by positivity
    exact this.ne' h0

/-- **Lemma 5** of direct_moments_and_spacings.rst for a range without an end to the right. The share of the range below `w` is `1 - S w / S p`. -/
theorem right_second_slope {p p' : ℝ} :
    let r := fun w => 1 - K.S w / K.S p
    let θ := fun w => (1 - r w) * K.phi p * p' / K.phi w
    let c := -∫ w in Ioi p, (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / K.S p)
    (∃ g' : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t => log (K.S (p + t * p'))) (g' t) t) ∧ HasDerivAt g' c 0) ∧
      (p' ≠ 0 → c < 0) := by
  intro r θ c
  have h := K.mirror.left_second_slope (q := -p) (q' := -p')
  simp only at h
  have e1 : (fun t => log (K.mirror.F (-p + t * -p'))) = fun t => log (K.S (p + t * p')) := by
    funext t; rw [K.S_eq]; congr 2; ring
  have e2 : ∀ w, K.mirror.F w / K.mirror.F (-p) * K.mirror.phi (-p) * -p' / K.mirror.phi w = -θ (-w) := by
    intro w
    simp only [θ, r, mirror_phi, S_eq, neg_neg]
    ring
  have e3 : ∀ w, deriv (fun w => -θ (-w)) w = deriv θ (-w) := fun w => by
    have : deriv (fun w => -θ (-w)) w = -deriv (fun w => θ (-w)) w := deriv.fun_neg
    rw [this, deriv_comp_neg, neg_neg]
  have e4 : -∫ w in Iic (-p), (deriv (fun w => -θ (-w)) w ^ 2 - K.mirror.h2 w * (-θ (-w)) ^ 2) *
      (K.mirror.phi w / K.mirror.F (-p)) = c := by
    simp only [c, e3]
    congr 1
    have h5 := integral_comp_neg_Iic (-p) (fun w => (deriv θ w ^ 2 - K.h2 w * θ w ^ 2) * (K.phi w / K.S p))
    rw [neg_neg] at h5
    rw [← h5]
    refine setIntegral_congr_fun measurableSet_Iic fun w _ => ?_
    simp only [S_eq, neg_neg, mirror_phi, neg_sq]
    rfl
  simp only [e1, e2] at h
  rw [e4] at h
  exact ⟨h.1, fun hp => h.2 (neg_ne_zero.2 hp)⟩

end Law

end Surpyval.DirectSpacingsLaw

#print axioms Surpyval.DirectSpacingsLaw.Law.range_second_slope
#print axioms Surpyval.DirectSpacingsLaw.Law.left_second_slope
#print axioms Surpyval.DirectSpacingsLaw.Law.right_second_slope
