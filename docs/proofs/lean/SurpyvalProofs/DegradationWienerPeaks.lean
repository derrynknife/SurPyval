import SurpyvalProofs.DegradationWiener

/-!
# The Wiener process: how many peaks

Theorem 9 of `degradation_joint.rst`: without stress one peak at most; with one covariate at most half the number of
different values of `z i - z j + z l`; and two there can be. A *peak* is a point that is higher than every other point
near it, in the drift, the variance and the coefficients at once.
-/

open Filter Topology Set Matrix Real

namespace Surpyval.DegradationWienerPeaks

open Surpyval.DegradationDirections Surpyval.DegradationWiener Surpyval.DegradationLimits

variable {ι : Type*} [Fintype ι] {q : ℕ} {y t : ι → ℝ} {z s : ι → Fin q → ℝ}

/-- A *peak* of the likelihood of a Wiener process. -/
def IsWienerPeak (y t : ι → ℝ) (z : ι → Fin q → ℝ) (p : ℝ × ℝ × (Fin q → ℝ)) : Prop :=
  0 < p.2.1 ∧ ∀ᶠ p' in 𝓝 p, p' ≠ p → wienerLogLik y t z p'.1 p'.2.1 p'.2.2 < wienerLogLik y t z p.1 p.2.1 p.2.2

/-- What the mean of the stresses changes. -/
noncomputable def shift (z : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ := exp (g ⬝ᵥ ((Fintype.card ι : ℝ)⁻¹ • ∑ i, z i))

lemma shift_pos (g : Fin q → ℝ) : 0 < shift z g := exp_pos _

lemma shift_continuous : Continuous (shift z) := by unfold shift dotProduct; fun_prop

/-- The best drift and variance at a clock. -/
noncomputable def onCurve (y t : ι → ℝ) (z : ι → Fin q → ℝ) (g : Fin q → ℝ) : ℝ × ℝ × (Fin q → ℝ) :=
  (total y / allTime t (centred z) g / shift z g, left y t (centred z) g / Fintype.card ι / shift z g, g)

lemma left_continuous [Nonempty ι] (ht : ∀ j, 0 < t j) : Continuous (left y t s) := by
  have h1 : Continuous (allTime t s) := by unfold allTime onClock dotProduct; fun_prop
  exact (expSum_continuous _ _ _).sub (continuous_const.div h1 fun g => (allTime_pos ht g).ne')

lemma onCurve_continuous [Nonempty ι] (ht : ∀ j, 0 < t j) : Continuous (onCurve y t z) := by
  have h1 : Continuous (allTime t (centred z)) := by unfold allTime onClock dotProduct; fun_prop
  refine ((continuous_const.div h1 fun g => (allTime_pos ht g).ne').div shift_continuous fun g => (shift_pos g).ne').prodMk
    ((((left_continuous ht).div_const _).div shift_continuous fun g => (shift_pos g).ne').prodMk continuous_id)

/-- What `L` is at a point in the terms of the centred stresses. -/
lemma lik_shift (mu v : ℝ) (g : Fin q → ℝ) :
    wienerLogLik y t z mu v g = wienerLogLik y t (centred z) (mu * shift z g) (v * shift z g) g :=
  wienerLogLik_centred mu v g

lemma lik_onCurve (g : Fin q → ℝ) : wienerLogLik y t z (onCurve y t z g).1 (onCurve y t z g).2.1 g =
    wienerLogLik y t (centred z) (total y / allTime t (centred z) g) (left y t (centred z) g / Fintype.card ι) g := by
  rw [lik_shift]; simp only [onCurve]
  rw [div_mul_cancel₀ _ (shift_pos g).ne', div_mul_cancel₀ _ (shift_pos g).ne']

/-- At a clock with `S > 0` nothing is as good as the curve. -/
lemma below_curve [Nonempty ι] (ht : ∀ j, 0 < t j) {g : Fin q → ℝ} (hS : 0 < left y t (centred z) g) {mu v : ℝ}
    (hv : 0 < v) (hne : (mu, v, g) ≠ onCurve y t z g) :
    wienerLogLik y t z mu v g < wienerLogLik y t z (onCurve y t z g).1 (onCurve y t z g).2.1 g := by
  obtain ⟨h1, h2, -⟩ := wiener_best_at_clock ht (centred_sum z) g hS
  rw [lik_onCurve, lik_shift]
  refine lt_of_le_of_ne (h1 _ _ (mul_pos hv (shift_pos g))) fun he => hne ?_
  obtain ⟨h3, h4⟩ := h2 _ _ (mul_pos hv (shift_pos g)) he
  simp only [onCurve, ← h3, ← h4, mul_div_cancel_right₀ _ (shift_pos g).ne']

/-- Two points of the curve compare as `S` does. -/
lemma curve_lt [Nonempty ι] (ht : ∀ j, 0 < t j) {g g' : Fin q → ℝ} (hS : 0 < left y t (centred z) g)
    (hS' : 0 < left y t (centred z) g') :
    wienerLogLik y t z (onCurve y t z g).1 (onCurve y t z g).2.1 g <
      wienerLogLik y t z (onCurve y t z g').1 (onCurve y t z g').2.1 g' ↔
      left y t (centred z) g' < left y t (centred z) g := by
  have hn : (0:ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  rw [lik_onCurve, lik_onCurve]
  have h1 := (wiener_best_at_clock ht (centred_sum z) g hS).2.2
  have h2 := (wiener_best_at_clock ht (centred_sum z) g' hS').2.2
  rw [← log_lt_log_iff hS' hS]
  constructor <;> intro h
  · by_contra hcon
    have := mul_le_mul_of_nonneg_left (not_lt.mp hcon) hn.le
    linarith
  · have := mul_lt_mul_of_pos_left h hn
    linarith

/-- A peak lies on the curve, and `S > 0` there. -/
lemma peak_on_curve [Nonempty ι] (ht : ∀ j, 0 < t j) {p : ℝ × ℝ × (Fin q → ℝ)} (h : IsWienerPeak y t z p) :
    0 < left y t (centred z) p.2.2 ∧ p = onCurve y t z p.2.2 := by
  obtain ⟨mu, v, g⟩ := p
  obtain ⟨hv, h⟩ := h
  have hn : (0:ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hT := allTime_pos (s := centred z) ht g
  have he := shift_pos (z := z) g
  set S := left y t (centred z) g with hS
  set T := allTime t (centred z) g with hTd
  set Y := total y with hY
  set n : ℝ := (Fintype.card ι : ℝ) with hnd
  dsimp only at hv h ⊢
  -- along the drift
  have hf : ∀ m w : ℝ, 0 < w → wienerLogLik y t z m w g = -(n * log (2 * π) + (∑ j, log (t j)) + n * log (w * shift z g)
      + (S + (Y ^ 2 / T - 2 * (m * shift z g) * Y + (m * shift z g) ^ 2 * T)) / (w * shift z g)) / 2 := by
    intro m w hw
    rw [lik_shift, wienerLogLik_eq ht (centred_sum z) (mul_pos hw he)]
  have hmu : mu * shift z g = Y / T := by
    have hc : Tendsto (fun x : ℝ => ((x, v, g) : ℝ × ℝ × (Fin q → ℝ))) (𝓝 mu) (𝓝 (mu, v, g)) := by
      exact (continuous_id.prodMk continuous_const).tendsto mu
    have hm : IsLocalMax (fun x => wienerLogLik y t z x v g) mu := by
      filter_upwards [hc.eventually h] with x hx
      by_cases hxm : x = mu
      · rw [hxm]
      · exact (hx fun he => hxm (congrArg Prod.fst he)).le
    have hd : HasDerivAt (fun x => wienerLogLik y t z x v g)
        (-((-(2 * shift z g * Y) + 2 * (mu * shift z g) * shift z g * T) / (v * shift z g)) / 2) mu := by
      simp only [hf _ v hv]
      have h1 := (hasDerivAt_id' mu).mul_const (shift z g)
      have h2 := (((((h1.const_mul 2).mul_const Y).const_sub (Y ^ 2 / T)).fun_add ((h1.fun_pow 2).mul_const T)).const_add S).div_const
        (v * shift z g)
      convert (((h2.const_add (n * log (2 * π) + (∑ j, log (t j)) + n * log (v * shift z g))).fun_neg).div_const 2) using 1
      ring
    have h0 := hm.hasDerivAt_eq_zero hd
    field_simp at h0
    rw [eq_div_iff hT.ne']
    nlinarith [h0]
  -- along the variance
  have hv' : v * shift z g = S / n := by
    have hc : Tendsto (fun x : ℝ => ((mu, x, g) : ℝ × ℝ × (Fin q → ℝ))) (𝓝 v) (𝓝 (mu, v, g)) := by
      exact (continuous_const.prodMk (continuous_id.prodMk continuous_const)).tendsto v
    have hm : IsLocalMax (fun x => wienerLogLik y t z mu x g) v := by
      filter_upwards [hc.eventually h] with x hx
      by_cases hxm : x = v
      · rw [hxm]
      · exact (hx fun he => hxm (congrArg (fun p => p.2.1) he)).le
    have hd : HasDerivAt (fun x => wienerLogLik y t z mu x g)
        (-(n * (shift z g / (v * shift z g)) + -(S * shift z g) / (v * shift z g) ^ 2) / 2) v := by
      have hQ : S + (Y ^ 2 / T - 2 * (mu * shift z g) * Y + (mu * shift z g) ^ 2 * T) = S := by
        rw [hmu]; field_simp; ring
      have hev : (fun x => wienerLogLik y t z mu x g) =ᶠ[𝓝 v] fun x => -(n * log (2 * π) + (∑ j, log (t j))
          + n * log (x * shift z g) + S / (x * shift z g)) / 2 := by
        filter_upwards [lt_mem_nhds hv] with x hx
        rw [hf mu x hx, hQ]
      refine HasDerivAt.congr_of_eventuallyEq ?_ hev
      have h1 := (hasDerivAt_id' v).mul_const (shift z g)
      have hne : v * shift z g ≠ 0 := (mul_pos hv he).ne'
      have h2 := (((h1.log hne).const_mul n).const_add (n * log (2 * π) + (∑ j, log (t j)))).fun_add
        ((hasDerivAt_const v S).fun_div h1 hne)
      convert (h2.fun_neg).div_const 2 using 1
      ring
    have h0 := hm.hasDerivAt_eq_zero hd
    field_simp at h0 ⊢
    nlinarith [h0]
  have hSpos : 0 < S := by
    have : 0 < S / n := hv' ▸ mul_pos hv he
    exact (div_pos_iff_of_pos_right hn).mp this
  refine ⟨hSpos, ?_⟩
  simp only [onCurve, ← hTd, ← hS, ← hY, ← hnd, ← hmu, ← hv', mul_div_cancel_right₀ _ he.ne']

/-- The peaks are, one to one, the lowest places of `S`. -/
theorem peak_iff [Nonempty ι] (ht : ∀ j, 0 < t j) (p : ℝ × ℝ × (Fin q → ℝ)) :
    IsWienerPeak y t z p ↔ p = onCurve y t z p.2.2 ∧ 0 < left y t (centred z) p.2.2 ∧
      ∀ᶠ g in 𝓝 p.2.2, g ≠ p.2.2 → left y t (centred z) p.2.2 < left y t (centred z) g := by
  have hcS := left_continuous (y := y) (s := centred z) ht
  constructor
  · intro h
    obtain ⟨hS, hp⟩ := peak_on_curve ht h
    refine ⟨hp, hS, ?_⟩
    have h1 : Tendsto (onCurve y t z) (𝓝 p.2.2) (𝓝 p) := by
      conv_rhs => rw [hp]
      exact (onCurve_continuous ht).tendsto _
    filter_upwards [h1.eventually h.2, hcS.continuousAt.eventually_const_lt hS] with g hg hSg hne
    have h2 := hg fun he => hne (by rw [← he]; rfl)
    rw [hp] at h2
    exact (curve_lt ht hSg hS).mp h2
  · rintro ⟨hp, hS, h⟩
    have hv : 0 < p.2.1 := by
      rw [hp]
      exact div_pos (div_pos hS (by exact_mod_cast Fintype.card_pos)) (shift_pos _)
    refine ⟨hv, ?_⟩
    have h1 : Tendsto (fun p' : ℝ × ℝ × (Fin q → ℝ) => p'.2.2) (𝓝 p) (𝓝 p.2.2) := (continuous_snd.comp continuous_snd).tendsto p
    have h2 : Tendsto (fun p' : ℝ × ℝ × (Fin q → ℝ) => p'.2.1) (𝓝 p) (𝓝 p.2.1) := (continuous_fst.comp continuous_snd).tendsto p
    filter_upwards [h1.eventually h, h1.eventually (hcS.continuousAt.eventually_const_lt hS), h2.eventually_const_lt hv]
      with p' h3 h4 h5 hne
    obtain ⟨mu, v, g⟩ := p'
    dsimp only at h3 h4 h5 ⊢
    have e : wienerLogLik y t z p.1 p.2.1 p.2.2 =
        wienerLogLik y t z (onCurve y t z p.2.2).1 (onCurve y t z p.2.2).2.1 p.2.2 := by rw [← hp]
    rw [e]
    by_cases hg : g = p.2.2
    · subst hg
      exact below_curve ht hS h5 fun h => hne (h.trans hp.symm)
    · have h6 := (curve_lt ht h4 hS).mpr (h3 hg)
      by_cases hc : (mu, v, g) = onCurve y t z g
      · have e1 : mu = (onCurve y t z g).1 := congrArg Prod.fst hc
        have e2 : v = (onCurve y t z g).2.1 := congrArg (fun p => p.2.1) hc
        rw [e1, e2]; exact h6
      · exact (below_curve ht h4 h5 hc).trans h6

/-- **Theorem 9**, first sentence, of degradation_joint.rst: without stress there is one peak at most. -/
theorem wiener_one_peak [Nonempty ι] (ht : ∀ j, 0 < t j) {z : ι → Fin 0 → ℝ} {p p' : ℝ × ℝ × (Fin 0 → ℝ)}
    (h : IsWienerPeak y t z p) (h' : IsWienerPeak y t z p') : p = p' := by
  rw [(peak_on_curve ht h).2, (peak_on_curve ht h').2, Subsingleton.elim p.2.2 p'.2.2]

/-! ## One covariate -/

/-- The coefficient `x` of the one covariate. -/
def one (x : ℝ) : Fin 1 → ℝ := fun _ => x

lemma one_dot (x : ℝ) (v : Fin 1 → ℝ) : one x ⬝ᵥ v = x * v 0 := by simp [one, dotProduct]

lemma one_eta (g : Fin 1 → ℝ) : one (g 0) = g := by
  ext i; rw [Subsingleton.elim i 0]; rfl

lemma one_continuous : Continuous one := continuous_pi fun _ => continuous_id

open Classical in
/-- The numbers `z i - z j + z l`. -/
noncomputable def mixes (z : ι → Fin 1 → ℝ) : Finset ℝ :=
  Finset.univ.image fun p : ι × ι × ι => z p.1 0 - z p.2.1 0 + z p.2.2 0

lemma quotient_slope (a T b : ℝ) (hT : T ≠ 0) : (a * T ^ 2 + b) / T ^ 2 = a - (0 * T - b) / T ^ 2 := by
  field_simp; ring

/-- The slope of `S`, times `T ^ 2`, is a sum of exponentials, one for each number in `mixes`. -/
lemma left_slope [Nonempty ι] (ht : ∀ j, 0 < t j) (s : ι → Fin 1 → ℝ) : ∃ c : ℝ → ℝ, ∀ x,
    HasDerivAt (fun x => left y t s (one x))
      ((∑ k ∈ mixes s, c k * exp (k * x)) / allTime t s (one x) ^ 2) x := by
  classical
  let co : ι × ι × ι → ℝ := fun p => -(y p.2.1 ^ 2 / t p.2.1 * s p.2.1 0 * t p.1 * t p.2.2)
    + if p.1 = p.2.1 ∧ p.2.1 = p.2.2 then total y ^ 2 * (t p.2.2 * s p.2.2 0) else 0
  let ex : ι × ι × ι → ℝ := fun p => s p.1 0 - s p.2.1 0 + s p.2.2 0
  refine ⟨fun k => ∑ p ∈ Finset.univ.filter (fun p => ex p = k), co p, fun x => ?_⟩
  have hT := (allTime_pos (s := s) ht (one x)).ne'
  have h1 : HasDerivAt (fun x => squares Finset.univ y t s (one x))
      (∑ j, -(y j ^ 2 / t j * s j 0) * exp (-(s j 0 * x))) x := by
    simp only [squares, expSum, one_dot]
    refine HasDerivAt.fun_sum fun j _ => ?_
    have := ((((hasDerivAt_id' x).mul_const (s j 0)).fun_neg).exp).const_mul (y j ^ 2 / t j)
    convert this using 1
    rw [mul_comm x]; ring
  have h2 : HasDerivAt (fun x => allTime t s (one x)) (∑ j, t j * s j 0 * exp (s j 0 * x)) x := by
    simp only [allTime, onClock, one_dot]
    refine HasDerivAt.fun_sum fun j _ => ?_
    have := (((hasDerivAt_id' x).mul_const (s j 0)).exp).const_mul (t j)
    convert this using 1
    rw [mul_comm x]; ring
  have h3 := h1.fun_sub ((hasDerivAt_const x (total y ^ 2)).fun_div h2 hT)
  have hTe : allTime t s (one x) = ∑ j, t j * exp (s j 0 * x) := by
    simp only [allTime, onClock, one_dot]
    exact Finset.sum_congr rfl fun j _ => by rw [mul_comm x]
  have h4 : ∑ k ∈ mixes s, (∑ p ∈ Finset.univ.filter (fun p => ex p = k), co p) * exp (k * x)
      = ∑ p, co p * exp (ex p * x) := by
    rw [← Finset.sum_fiberwise_of_maps_to (s := Finset.univ) (t := mixes s) (g := ex)
      (fun p _ => Finset.mem_image_of_mem _ (Finset.mem_univ p))]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun p hp => by rw [(Finset.mem_filter.mp hp).2]
  have h5 : ∑ p, co p * exp (ex p * x) = (∑ j, -(y j ^ 2 / t j * s j 0) * exp (-(s j 0 * x))) * allTime t s (one x) ^ 2
      + total y ^ 2 * ∑ j, t j * s j 0 * exp (s j 0 * x) := by
    simp only [co, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul]
    congr 1
    · rw [hTe, sq, ← mul_assoc, Fintype.sum_prod_type]
      simp only [Fintype.sum_prod_type]
      rw [mul_comm (∑ j, -(y j ^ 2 / t j * s j 0) * exp (-(s j 0 * x))), Finset.sum_mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_mul_sum]
      refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => ?_
      have : exp (ex (i, j, l) * x) = exp (s i 0 * x) * exp (-(s j 0 * x)) * exp (s l 0 * x) := by
        rw [← exp_add, ← exp_add]; congr 1; simp only [ex]; ring
      rw [this]; ring
    · rw [Finset.mul_sum, Fintype.sum_prod_type]
      simp only [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Finset.sum_eq_single i, Finset.sum_eq_single i]
      · simp only [and_self, ite_true, ex]; ring_nf
      · intro l _ hl; simp [Ne.symm hl]
      · simp
      · intro j _ hj; exact Finset.sum_eq_zero fun l _ => by simp [Ne.symm hj]
      · simp
  have h6 : (∑ p, co p * exp (ex p * x)) / allTime t s (one x) ^ 2 = (∑ j, -(y j ^ 2 / t j * s j 0) * exp (-(s j 0 * x))) -
      (0 * allTime t s (one x) - total y ^ 2 * ∑ j, t j * s j 0 * exp (s j 0 * x)) / allTime t s (one x) ^ 2 := by
    rw [h5]; exact quotient_slope _ _ _ hT
  rw [h4, h6]
  exact h3

lemma mixes_centred_card [Nonempty ι] (z : ι → Fin 1 → ℝ) : (mixes (centred z)).card = (mixes z).card := by
  classical
  set c := ((Fintype.card ι : ℝ)⁻¹ • ∑ i, z i) 0 with hc
  have : mixes (centred z) = (mixes z).image fun x => x - c := by
    rw [mixes, mixes, Finset.image_image]
    refine Finset.image_congr fun p _ => ?_
    simp only [centred, Pi.sub_apply, Function.comp, ← hc]; ring
  rw [this, Finset.card_image_of_injective _ (sub_left_injective)]

/-- **Theorem 9**, second and third sentence, of degradation_joint.rst: with one covariate and `M` different numbers
`z i - z j + z l` there are at most `M / 2` peaks. -/
theorem wiener_peaks_le [Nonempty ι] (ht : ∀ j, 0 < t j) {z : ι → Fin 1 → ℝ} (P : Finset (ℝ × ℝ × (Fin 1 → ℝ)))
    (hP : ∀ p ∈ P, IsWienerPeak y t z p) : 2 * P.card ≤ (mixes z).card := by
  classical
  rcases P.eq_empty_or_nonempty with rfl | ⟨p₀, hp₀⟩
  · simp
  obtain ⟨c, hc⟩ := left_slope (y := y) ht (centred z)
  -- the peaks as coefficients
  let X := P.image fun p => p.2.2 0
  have hX : X.card = P.card := by
    refine Finset.card_image_of_injOn fun p hp p' hp' h => ?_
    have h : p.2.2 0 = p'.2.2 0 := h
    have : p.2.2 = p'.2.2 := by rw [← one_eta p.2.2, ← one_eta p'.2.2, h]
    rw [((peak_iff ht p).mp (hP p hp)).1, ((peak_iff ht p').mp (hP p' hp')).1, this]
  have hlow : ∀ x ∈ X, ∀ᶠ x' in 𝓝 x, x' ≠ x → left y t (centred z) (one x) < left y t (centred z) (one x') := by
    intro x hx
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp hx
    have h1 := ((peak_iff ht p).mp (hP p hp)).2.2
    rw [← one_eta p.2.2] at h1
    filter_upwards [one_continuous.continuousAt.eventually h1] with x' hx' hne
    exact hx' fun h => hne (congrFun h 0)
  -- the slope is not 0 throughout
  have hne : ∃ k ∈ mixes (centred z), c k ≠ 0 := by
    by_contra hcon
    push Not at hcon
    have hz : ∀ x, HasDerivAt (fun x => left y t (centred z) (one x)) 0 x := fun x => by
      have := hc x
      rwa [Finset.sum_eq_zero fun k hk => by rw [hcon k hk, zero_mul], zero_div] at this
    have hconst := is_const_of_deriv_eq_zero (fun x => (hz x).differentiableAt) fun x => (hz x).deriv
    have h1 := hlow (p₀.2.2 0) (Finset.mem_image_of_mem _ hp₀)
    obtain ⟨x', hx', hne⟩ := ((h1.filter_mono (nhdsWithin_le_nhds (s := {p₀.2.2 0}ᶜ))).and self_mem_nhdsWithin).exists
    exact absurd (hx' hne) (by rw [hconst x' (p₀.2.2 0)]; exact lt_irrefl _)
  have hcard : 0 < (mixes (centred z)).card := Finset.card_pos.mpr ⟨_, hne.choose_spec.1⟩
  have h2 := peaks_le (m := (mixes (centred z)).card - 1) (fun x => (hc x).fun_neg)
    (fun s hs => exponentials_zeros _ (fun k => k) c (Function.injective_id.injOn) hne s fun x hx => by
      have h := hs x hx
      rw [neg_eq_zero, div_eq_zero_iff] at h
      exact h.resolve_right (pow_ne_zero 2 (allTime_pos ht _).ne'))
    X fun x hx => by
      filter_upwards [hlow x hx] with x' h
      by_cases he : x' = x
      · rw [he]
      · exact neg_le_neg (h he).le
  rw [hX] at h2
  rw [← mixes_centred_card]
  omega

/-! ## Two peaks -/

/-- A function that is lower inside a stretch than at both its ends has a lowest place inside it. It is the only one
near it, if the slope has finitely many zeros. -/
lemma strict_low {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (hz : {x | f' x = 0}.Finite) {a b c : ℝ}
    (hc : c ∈ Ioo a b) (ha : f c < f a) (hb : f c < f b) :
    ∃ x ∈ Ioo a b, ∀ᶠ x' in 𝓝 x, x' ≠ x → f x < f x' := by
  obtain ⟨x, hx, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr (hc.1.trans hc.2).le)
    (fun z _ => (hf z).continuousAt.continuousWithinAt : ContinuousOn f (Icc a b))
  have h1 : f x ≤ f c := hmin (Ioo_subset_Icc_self hc)
  have hx1 : x ∈ Ioo a b := by
    refine ⟨lt_of_le_of_ne hx.1 ?_, lt_of_le_of_ne hx.2 ?_⟩
    · rintro rfl; exact absurd ha (not_lt.mpr h1)
    · rintro rfl; exact absurd hb (not_lt.mpr h1)
  refine ⟨x, hx1, ?_⟩
  have h2 : ∀ᶠ x' in 𝓝 x, x' ∉ {x | f' x = 0} \ {x} := (hz.subset sdiff_subset).isClosed.isOpen_compl.mem_nhds (by simp)
  obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff_ball.mp (h2.and (Ioo_mem_nhds hx1.1 hx1.2))
  filter_upwards [Metric.ball_mem_nhds x hε] with x' hx' hne
  refine lt_of_le_of_ne (hmin (Ioo_subset_Icc_self (hball x' hx').2)) fun he => ?_
  have near : ∀ w, |w - x| < |x' - x| → w ≠ x → f' w ≠ 0 := fun w hw hwx h0 =>
    (hball w (by rw [Metric.mem_ball, dist_eq]; exact hw.trans (by rwa [Metric.mem_ball, dist_eq] at hx'))).1 ⟨h0, hwx⟩
  have hcf : ∀ s, ContinuousOn f s := fun s z _ => (hf z).continuousAt.continuousWithinAt
  rcases lt_or_gt_of_ne hne with h | h
  · obtain ⟨w, hw, h0⟩ := exists_hasDerivAt_eq_zero h (hcf _) he.symm fun z _ => hf z
    exact near w (by rw [abs_sub_comm w, abs_sub_comm x', abs_of_pos (by linarith [hw.2]), abs_of_pos (by linarith)]; linarith [hw.1])
      hw.2.ne h0
  · obtain ⟨w, hw, h0⟩ := exists_hasDerivAt_eq_zero h (hcf _) he fun z _ => hf z
    exact near w (by rw [abs_of_pos (by linarith [hw.1]), abs_of_pos (by linarith)]; linarith [hw.2]) hw.1.ne' h0

/-- The increments, the times and the stresses of the example under Theorem 9. -/
def exampleY : Fin 5 → ℝ := ![0.4, 0.2, 0.3, 0.6, 363.4]
def exampleT : Fin 5 → ℝ := ![2, 1, 10, 2, 10]
def exampleZ : Fin 5 → Fin 1 → ℝ := ![one 5, one 0, one 0, one 1, one 2]

/-- `S` at `g = 5 log r`, a rational number for a rational `r`. -/
lemma example_left {r : ℝ} (hr : 0 < r) : left exampleY exampleT (centred exampleZ) (one (5 * log r)) =
    0.4 ^ 2 / 2 / r ^ 17 + (0.2 ^ 2 + 0.3 ^ 2 / 10) * r ^ 8 + 0.6 ^ 2 / 2 * r ^ 3 + 363.4 ^ 2 / 10 / r ^ 2
      - 364.9 ^ 2 / (2 * r ^ 17 + 11 / r ^ 8 + 2 / r ^ 3 + 10 * r ^ 2) := by
  have hp : ∀ n : ℕ, exp (n * log r) = r ^ n := fun n => by rw [mul_comm, exp_mul, exp_log hr, rpow_natCast]
  have hc : ∀ j, one (5 * log r) ⬝ᵥ centred exampleZ j = (5 * exampleZ j 0 - 8) * log r := by
    intro j
    have h : ∑ i, exampleZ i 0 = 8 := by
      simp [Fin.sum_univ_five, exampleZ, one]; norm_num
    rw [one_dot, centred, Pi.sub_apply, Pi.smul_apply, Finset.sum_apply, h, Fintype.card_fin, smul_eq_mul]
    push_cast; ring
  have h17 : exp (17 * log r) = r ^ 17 := by simpa using hp 17
  have h8 : exp (8 * log r) = r ^ 8 := by simpa using hp 8
  have h3 : exp (3 * log r) = r ^ 3 := by simpa using hp 3
  have h2 : exp (2 * log r) = r ^ 2 := by simpa using hp 2
  simp only [left, squares, expSum, allTime, onClock, hc, Fin.sum_univ_five, total]
  simp only [exampleY, exampleT, exampleZ, one, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  have n1 : (5 * (5:ℝ) - 8) = 17 := by norm_num
  have n2 : (5 * (0:ℝ) - 8) = -8 := by norm_num
  have n3 : (5 * (1:ℝ) - 8) = -3 := by norm_num
  have n4 : (5 * (2:ℝ) - 8) = 2 := by norm_num
  simp only [n1, n2, n3, n4, neg_mul, neg_neg, Real.exp_neg, h17, h8, h3, h2]
  congr 1
  · field_simp; ring
  · congr 1
    · norm_num
    · field_simp; ring

/-- **Theorem 9**, last sentence, of degradation_joint.rst: with one covariate there can be two peaks. These are the data of
the page. -/
theorem wiener_two_peaks : ∃ p p' : ℝ × ℝ × (Fin 1 → ℝ), p ≠ p' ∧
    IsWienerPeak exampleY exampleT exampleZ p ∧ IsWienerPeak exampleY exampleT exampleZ p' := by
  have ht : ∀ j, 0 < exampleT j := by intro j; fin_cases j <;> simp [exampleT]
  obtain ⟨c, hc⟩ := left_slope (y := exampleY) ht (centred exampleZ)
  have hv : ∀ r : ℝ, 0 < r → _ := fun r hr => example_left hr
  have h0 := hv 1 one_pos
  have h1 := hv (11 / 10) (by norm_num)
  have h2 := hv (5 / 4) (by norm_num)
  have h3 := hv 3 (by norm_num)
  have h4 := hv 10 (by norm_num)
  norm_num at h0 h1 h2 h3 h4
  -- `S` is not level, so its slope has finitely many zeros
  have hne : ∃ k ∈ mixes (centred exampleZ), c k ≠ 0 := by
    by_contra hcon
    push Not at hcon
    have hz : ∀ x, HasDerivAt (fun x => left exampleY exampleT (centred exampleZ) (one x)) 0 x := fun x => by
      have := hc x
      rwa [Finset.sum_eq_zero fun k hk => by rw [hcon k hk, zero_mul], zero_div] at this
    have := is_const_of_deriv_eq_zero (fun x => (hz x).differentiableAt) (fun x => (hz x).deriv) (5 * log 3) (5 * log 10)
    rw [h3, h4] at this
    norm_num at this
  have hfin : {x | (∑ k ∈ mixes (centred exampleZ), c k * exp (k * x)) / allTime exampleT (centred exampleZ) (one x) ^ 2 = 0}.Finite := by
    by_contra hinf
    obtain ⟨T, hT, hcard⟩ := (show Set.Infinite _ from hinf).exists_subset_card_eq ((mixes (centred exampleZ)).card + 1)
    have := exponentials_zeros _ (fun k => k) c (Function.injective_id.injOn) hne T fun x hx =>
      (div_eq_zero_iff.mp (hT hx)).resolve_right (pow_ne_zero 2 (allTime_pos ht _).ne')
    omega
  have hl : ∀ {a b : ℝ}, 0 < a → a < b → 5 * log a < 5 * log b := fun ha hab => by
    have := log_lt_log ha hab; linarith
  obtain ⟨x, hx, hxl⟩ := strict_low hc hfin (a := 5 * log 1) (b := 5 * log (5 / 4)) (c := 5 * log (11 / 10))
    ⟨hl one_pos (by norm_num), hl (by norm_num) (by norm_num)⟩ (by rw [log_one, mul_zero, h0, h1]; norm_num) (by rw [h1, h2]; norm_num)
  obtain ⟨x', hx', hxl'⟩ := strict_low hc hfin (a := 5 * log (5 / 4)) (b := 5 * log 10) (c := 5 * log 3)
    ⟨hl (by norm_num) (by norm_num), hl (by norm_num) (by norm_num)⟩ (by rw [h2, h3]; norm_num) (by rw [h3, h4]; norm_num)
  -- `S` is never 0: the increments are not in proportion to their times on any clock
  have hS : ∀ g, 0 < left exampleY exampleT (centred exampleZ) g := by
    intro g
    refine lt_of_le_of_ne (left_nonneg ht g) fun h => ?_
    rw [left_eq ht] at h
    have h5 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => div_nonneg (sq_nonneg _) (onClock_pos ht g j).le).mp h.symm
    have h6 : ∀ j, exampleY j = total exampleY / allTime exampleT (centred exampleZ) g * onClock exampleT (centred exampleZ) g j := by
      intro j
      have := (div_eq_zero_iff.mp (h5 j (Finset.mem_univ j))).resolve_right (onClock_pos ht g j).ne'
      exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
    have e1 := h6 1
    have e2 := h6 2
    have e3 : onClock exampleT (centred exampleZ) g 2 = 10 * onClock exampleT (centred exampleZ) g 1 := by
      simp [onClock, exampleT, centred, exampleZ]
    rw [e3] at e2
    simp only [exampleY, Matrix.cons_val_one, Matrix.cons_val] at e1 e2
    norm_num at e1 e2
    linarith
  have hpk : ∀ x, (∀ᶠ x' in 𝓝 x, x' ≠ x → left exampleY exampleT (centred exampleZ) (one x) < left exampleY exampleT (centred exampleZ) (one x')) →
      IsWienerPeak exampleY exampleT exampleZ (onCurve exampleY exampleT exampleZ (one x)) := by
    intro x h
    refine (peak_iff ht _).mpr ⟨rfl, hS _, ?_⟩
    have hc0 : Tendsto (fun g : Fin 1 → ℝ => g 0) (𝓝 (one x)) (𝓝 x) := (continuous_apply 0).tendsto (one x)
    change ∀ᶠ g in 𝓝 (one x), _
    filter_upwards [hc0.eventually h] with g hg hgne
    have := hg fun h => hgne (by rw [← one_eta g, h]; rfl)
    rwa [one_eta] at this
  refine ⟨_, _, fun h => ?_, hpk x hxl, hpk x' hxl'⟩
  have : x = x' := congrFun (congrArg (fun p => p.2.2) h) 0
  linarith [hx.2, hx'.1]

end Surpyval.DegradationWienerPeaks

#print axioms Surpyval.DegradationWienerPeaks.wiener_one_peak
#print axioms Surpyval.DegradationWienerPeaks.wiener_peaks_le
#print axioms Surpyval.DegradationWienerPeaks.wiener_two_peaks
