import SurpyvalProofs.DegradationAngles

/-!
# How fast the angle turns, for each path

Theorem 16 of `degradation_joint.rst`: `Λ` is half the greatest difference of two times for an exponential path (of two logs of
times for a power path), `(ϱ - 1) / (ϱ + 1) / 2` for a Michaelis-Menten path in `log b`, `ϱ` the root of the last time over the first, and
the greatest difference of two times for an offset exponential path, with the means taken out.
-/

open Filter Topology Set Real

namespace Surpyval.DegradationAngleRates

open Surpyval.DegradationAngles Surpyval.DegradationOffset Surpyval.DegradationCurvedPaths

variable {ι : Type*} [Fintype ι]

/-- Numbers at the readings, as a vector with its length. -/
noncomputable abbrev vec (f : ι → ℝ) : EuclideanSpace ℝ ι := WithLp.toLp 2 f

lemma vec_norm_sq (f : ι → ℝ) : ‖vec f‖ ^ 2 = ∑ i, f i ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq]; exact Finset.sum_congr rfl fun i _ => by simp

lemma vec_le {f g : ι → ℝ} {K : ℝ} (hK : 0 ≤ K) (h : ∀ i, |f i| ≤ K * |g i|) : ‖vec f‖ ≤ K * ‖vec g‖ := by
  refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
  rw [mul_pow, vec_norm_sq, vec_norm_sq, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← mul_pow, ← sq_abs (f i), ← sq_abs (K * g i), abs_mul, abs_of_nonneg hK]
  exact pow_le_pow_left₀ (abs_nonneg _) (h i) 2

lemma vec_slope {f : ℝ → ι → ℝ} {f' : ι → ℝ} {c : ℝ} (h : ∀ i, HasDerivAt (fun c => f c i) (f' i) c) :
    HasDerivAt (fun c => vec (f c)) (vec f') c := by
  have h1 : HasDerivAt f f' c := hasDerivAt_pi.2 h
  exact ((PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).symm.hasFDerivAt).comp_hasDerivAt c h1

omit [Fintype ι] in
lemma vec_ne {f : ι → ℝ} (h : ∃ i, f i ≠ 0) : vec f ≠ 0 := by
  rintro h0
  obtain ⟨i, hi⟩ := h
  exact hi (by simpa using congrArg (fun v : EuclideanSpace ℝ ι => v i) h0)

variable {x : ι → ℝ}

/-- **Theorem 16 (exponential path)** of degradation_joint.rst. `X` is at least the difference of any two times. -/
theorem angle_exp_path [Nonempty ι] (y : ι → ℝ) {X : ℝ} (hX : ∀ i j, x i - x j ≤ X) (c c' : ℝ) :
    |lineAngle (vec y) (vec fun i => exp (c * x i)) - lineAngle (vec y) (vec fun i => exp (c' * x i))| ≤ X / 2 * |c - c'| := by
  obtain ⟨m, hm⟩ := Finite.exists_min x
  obtain ⟨M, hM⟩ := Finite.exists_max x
  have hX0 : 0 ≤ X := by have := hX m m; linarith
  refine angle_lipschitz (v := fun c => vec fun i => exp (c * x i)) (v' := fun c => vec fun i => exp (c * x i) * x i) (I := univ)
    ordConnected_univ (by linarith) (fun c _ => vec_slope fun i => ?_) (fun c _ => vec_ne ⟨m, (exp_pos _).ne'⟩)
    (fun c _ => ⟨(x M + x m) / 2, ?_⟩) (vec y) (mem_univ c) (mem_univ c')
  · simpa using ((hasDerivAt_id' c).mul_const (x i)).exp
  · have e : (vec fun i => exp (c * x i) * x i) - ((x M + x m) / 2) • (vec fun i => exp (c * x i))
        = vec fun i => exp (c * x i) * (x i - (x M + x m) / 2) := by ext i; simp; ring
    rw [e]
    refine vec_le (by linarith) fun i => ?_
    rw [abs_mul, mul_comm]
    refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
    rw [abs_le]
    have := hX M m; have := hm i; have := hM i
    constructor <;> linarith

/-- **Theorem 16 (power path)** of degradation_joint.rst. With times above 0; `X` is at least the difference of any two of their logs. -/
theorem angle_power_path [Nonempty ι] (hx : ∀ i, 0 < x i) (y : ι → ℝ) {X : ℝ} (hX : ∀ i j, log (x i) - log (x j) ≤ X) (c c' : ℝ) :
    |lineAngle (vec y) (vec fun i => x i ^ c) - lineAngle (vec y) (vec fun i => x i ^ c')| ≤ X / 2 * |c - c'| := by
  have e : ∀ c, (fun i => x i ^ c) = fun i => exp (c * log (x i)) := fun c => funext fun i => by
    rw [rpow_def_of_pos (hx i), mul_comm]
  rw [e, e]
  exact angle_exp_path y hX c c'

/-- **Theorem 16 (Michaelis-Menten path)** of degradation_joint.rst. The times are between `m > 0` and `M`, `ϱ = sqrt (M / m)`, and
`c = log b`. -/
theorem angle_mm_path [Nonempty ι] (y : ι → ℝ) {m M : ℝ} (hm : 0 < m) (h1 : ∀ i, m ≤ x i) (h2 : ∀ i, x i ≤ M) (c c' : ℝ) :
    |lineAngle (vec y) (vec (mmV x (exp c))) - lineAngle (vec y) (vec (mmV x (exp c')))|
      ≤ 1 / 2 * ((√(M / m) - 1) / (√(M / m) + 1)) * |c - c'| := by
  obtain ⟨k⟩ := ‹Nonempty ι›
  have hx : ∀ i, 0 < x i := fun i => hm.trans_le (h1 i)
  have hmM : m ≤ M := (h1 k).trans (h2 k)
  have hM : 0 < M := hm.trans_le hmM
  set ρ := √(M / m) with hρ
  have hρ2 : ρ ^ 2 * m = M := by rw [hρ, sq_sqrt (by positivity)]; field_simp
  have hρ1 : 1 ≤ ρ := by rw [hρ]; exact one_le_sqrt.2 ((one_le_div hm).2 hmM)
  have hΛ : 0 ≤ 1 / 2 * ((ρ - 1) / (ρ + 1)) := by
    have : 0 ≤ (ρ - 1) / (ρ + 1) := div_nonneg (by linarith) (by linarith)
    linarith
  refine angle_lipschitz (v := fun c => vec (mmV x (exp c))) (v' := fun c => vec fun i => mmV x (exp c) i * -(exp c / (exp c + x i)))
    (I := univ) ordConnected_univ hΛ (fun c _ => vec_slope fun i => ?_) (fun c _ => vec_ne ⟨k, (mmV_pos hx (exp_pos c).le k).ne'⟩)
    (fun c _ => ⟨-(exp c / (exp c + m) + exp c / (exp c + M)) / 2, ?_⟩) (vec y) (mem_univ c) (mem_univ c')
  · have hd : exp c + x i ≠ 0 := (add_pos (exp_pos c) (hx i)).ne'
    have h3 := (hasDerivAt_const c (x i)).fun_div ((hasDerivAt_exp c).add_const (x i)) hd
    unfold mmV
    refine h3.congr_deriv ?_
    field_simp; ring
  · set b := exp c with hbd
    have hb : 0 < b := exp_pos c
    have e : (vec fun i => mmV x b i * -(b / (b + x i))) - (-(b / (b + m) + b / (b + M)) / 2) • vec (mmV x b)
        = vec fun i => mmV x b i * ((b / (b + m) + b / (b + M)) / 2 - b / (b + x i)) := by ext i; simp; ring
    rw [e]
    -- half the range over the times
    have hrange : (b / (b + m) - b / (b + M)) / 2 ≤ 1 / 2 * ((ρ - 1) / (ρ + 1)) := by
      have p1 : 0 < b + m := by linarith
      have p2 : 0 < b + M := by linarith
      have h3 : b / (b + m) - b / (b + M) ≤ (ρ - 1) / (ρ + 1) := by
        rw [div_sub_div _ _ p1.ne' p2.ne', div_le_div_iff₀ (mul_pos p1 p2) (by linarith), ← hρ2]
        have h4 : 0 ≤ (ρ - 1) * (b - ρ * m) ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
        nlinarith
      linarith
    refine vec_le hΛ fun i => ?_
    rw [abs_mul, mul_comm]
    refine mul_le_mul_of_nonneg_right (le_trans ?_ hrange) (abs_nonneg _)
    have h5 : b / (b + M) ≤ b / (b + x i) := div_le_div_of_nonneg_left hb.le (by linarith [hx i]) (by linarith [h2 i])
    have h6 : b / (b + x i) ≤ b / (b + m) := div_le_div_of_nonneg_left hb.le (by linarith) (by linarith [h1 i])
    rw [abs_le]
    constructor <;> linarith

/-! ## Offset exponential -/

lemma lineAngle_scaled {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (y v : E) {r : ℝ} (hr : r ≠ 0) :
    lineAngle y (r • v) = lineAngle y v := by
  unfold lineAngle
  rw [inner_smul_right, abs_mul, norm_smul, norm_eq_abs, mul_left_comm, mul_div_mul_left _ _ (abs_ne_zero.2 hr)]

lemma lineAngle_continuousAt {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {y v : E} (hy : y ≠ 0) (hv : v ≠ 0) :
    ContinuousAt (lineAngle y) v := by
  unfold lineAngle
  refine continuous_arccos.continuousAt.comp (ContinuousAt.div ?_ ?_ (mul_ne_zero (norm_ne_zero_iff.2 hy) (norm_ne_zero_iff.2 hv)))
  · exact (continuousAt_const.inner continuousAt_id).abs
  · exact continuousAt_const.mul continuousAt_id.norm

/-- To take the mean out makes no vector longer. -/
lemma about_le [Nonempty ι] (z : ι → ℝ) (s : ℝ) : ‖vec (aboutMean z)‖ ≤ ‖vec fun i => z i - s‖ := by
  refine abs_le_of_sq_le_sq' ?_ (norm_nonneg _) |>.2
  rw [vec_norm_sq, vec_norm_sq]
  have h : ∀ i, (z i - s) ^ 2 = aboutMean z i ^ 2 + 2 * (meanOf z - s) * aboutMean z i + (meanOf z - s) ^ 2 := fun i => by
    unfold aboutMean; ring
  rw [Finset.sum_congr rfl fun i _ => h i, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, about_sum,
    Finset.sum_const, nsmul_eq_mul]
  have : 0 ≤ ((Finset.univ : Finset ι).card : ℝ) * (meanOf z - s) ^ 2 := by positivity
  linarith

/-- The path about its mean, and at `c = 0` the line. -/
noncomputable def offV (x : ι → ℝ) (c : ℝ) : ι → ℝ := if c = 0 then aboutMean x else aboutMean fun i => exp (c * x i)

lemma offV_ne (hd : ∃ i j, x i ≠ x j) (c : ℝ) : vec (offV x c) ≠ 0 := by
  have : Nonempty ι := ⟨hd.choose⟩
  have key : ∀ v : ι → ℝ, (∃ i j, v i ≠ v j) → vec (aboutMean v) ≠ 0 := fun v hv h0 => by
    have h1 := about_pos hv
    rw [← vec_norm_sq, h0] at h1; simp at h1
  unfold offV
  split_ifs with hc
  · exact key _ hd
  · exact key _ (exp_differ hc hd)

/-- `0 ≤ r log r - r + 1 ≤ |r - 1| |log r|`. -/
lemma eta_le {r : ℝ} (hr : 0 < r) : |r * log r - r + 1| ≤ |r - 1| * |log r| := by
  have h1 := log_le_sub_one_of_pos hr
  have h2 := one_sub_inv_le_log_of_pos hr
  have h3 : r - 1 ≤ r * log r := by
    have := mul_le_mul_of_nonneg_left h2 hr.le
    rwa [mul_sub, mul_one, mul_inv_cancel₀ hr.ne'] at this
  rw [abs_of_nonneg (by linarith)]
  rcases le_total 1 r with h | h
  · have h4 := log_nonneg h
    rw [abs_of_nonneg (by linarith), abs_of_nonneg h4]; nlinarith
  · have h4 := log_nonpos hr.le h
    rw [abs_of_nonpos (by linarith), abs_of_nonpos h4]; nlinarith

/-- **Theorem 16 (offset exponential path)** of degradation_joint.rst. The means taken out of the readings and of the path, whose place at
`c = 0` the straight line takes; `X` is at least the difference of any two times. -/
theorem angle_offset_path (hd : ∃ i j, x i ≠ x j) (y : ι → ℝ) (hy : ∃ i j, y i ≠ y j) {X : ℝ} (hX : ∀ i j, x i - x j ≤ X) (c c' : ℝ) :
    |lineAngle (vec (aboutMean y)) (vec (offV x c)) - lineAngle (vec (aboutMean y)) (vec (offV x c'))| ≤ X * |c - c'| := by
  have hne : Nonempty ι := ⟨hd.choose⟩
  have hX0 : 0 ≤ X := by have := hX hne.some hne.some; linarith
  have hy0 : vec (aboutMean y) ≠ 0 := fun h0 => by
    have h1 := about_pos hy
    rw [← vec_norm_sq, h0] at h1; simp at h1
  set θ : ℝ → ℝ := fun c => lineAngle (vec (aboutMean y)) (vec (offV x c)) with hθ
  -- on each side of 0
  have side : ∀ I : Set ℝ, I.OrdConnected → (∀ c ∈ I, c ≠ 0) → ∀ c ∈ I, ∀ c' ∈ I, |θ c - θ c'| ≤ X * |c - c'| := by
    intro I hI h0 c hc c' hc'
    have hv : ∀ c ∈ I, offV x c = aboutMean fun i => exp (c * x i) := fun c hc => by unfold offV; rw [ite_eq_right (h0 c hc)]
    have := angle_lipschitz (v := fun c => vec (aboutMean fun i => exp (c * x i)))
      (v' := fun c => vec (aboutMean fun i => exp (c * x i) * x i)) hI hX0 (fun c _ => vec_slope fun i => ?_)
      (fun c hc => by rw [← hv c hc]; exact offV_ne hd c) (fun c hc => ?_) (vec (aboutMean y)) hc hc'
    · simp only [hθ, hv c hc, hv c' hc']; exact this
    · have h1 : ∀ i, HasDerivAt (fun c : ℝ => exp (c * x i)) (exp (c * x i) * x i) c := fun i => by
        simpa using ((hasDerivAt_id' c).mul_const (x i)).exp
      unfold aboutMean meanOf
      exact (h1 i).fun_sub ((HasDerivAt.fun_sum fun j _ => h1 j).div_const _)
    · have hc0 := h0 c hc
      -- the mean of the path is between its least and its greatest value
      let v : ι → ℝ := fun i => exp (c * x i)
      let μ := meanOf v
      have hN : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.2 Fintype.card_pos
      have hμ : 0 < μ := div_pos (Finset.sum_pos (fun i _ => exp_pos _) Finset.univ_nonempty) hN
      obtain ⟨p, hp⟩ := Finite.exists_min v
      obtain ⟨q, hq⟩ := Finite.exists_max v
      have hlow : v p ≤ μ := by
        show v p ≤ (∑ i, v i) / Fintype.card ι
        rw [le_div_iff₀ hN, mul_comm, ← nsmul_eq_mul, ← Finset.card_univ]; exact Finset.card_nsmul_le_sum _ _ _ fun i _ => hp i
      have hhigh : μ ≤ v q := by
        show (∑ i, v i) / Fintype.card ι ≤ v q
        rw [div_le_iff₀ hN, mul_comm, ← nsmul_eq_mul, ← Finset.card_univ]; exact Finset.sum_le_card_nsmul _ _ _ fun i _ => hq i
      have hlog : ∀ i, |log (v i / μ)| ≤ |c| * X := by
        intro i
        have hvi : 0 < v i := exp_pos _
        have hab : ∀ i j, c * x i - c * x j ≤ |c| * X := fun i j => by
          rw [← mul_sub]
          have h1 : |x i - x j| ≤ X := abs_le.2 ⟨by linarith [hX j i], hX i j⟩
          exact (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left h1 (abs_nonneg _))
        have e1 : log (v i) = c * x i := log_exp _
        have l1 := log_le_log (exp_pos _) hlow
        have l2 := log_le_log hμ hhigh
        have e2 : log (v p) = c * x p := log_exp _
        have e3 : log (v q) = c * x q := log_exp _
        rw [log_div hvi.ne' hμ.ne', abs_le]
        constructor
        · linarith [hab q i]
        · linarith [hab i p]
      refine ⟨(log μ + 1) / c, ?_⟩
      -- take away a multiple of the path, and a constant
      let z : ι → ℝ := fun i => v i * x i - (log μ + 1) / c * v i
      have e : vec (aboutMean fun i => exp (c * x i) * x i) - ((log μ + 1) / c) • vec (aboutMean v) = vec (aboutMean z) := by
        ext i
        have : meanOf z = meanOf (fun i => v i * x i) - (log μ + 1) / c * meanOf v := by
          simp only [meanOf, z]
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum]; ring
        simp only [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
        simp only [aboutMean, this, z]
        ring
      show ‖vec (aboutMean fun i => exp (c * x i) * x i) - ((log μ + 1) / c) • vec (aboutMean v)‖ ≤ _
      rw [e]
      refine (about_le z (-(μ / c))).trans (vec_le hX0 fun i => ?_)
      have hr : 0 < v i / μ := div_pos (exp_pos _) hμ
      have e4 : z i - -(μ / c) = μ / c * (v i / μ * log (v i / μ) - v i / μ + 1) := by
        have e5 : log (v i / μ) = c * x i - log μ := by
          rw [log_div (exp_pos _).ne' hμ.ne']; congr 1; exact log_exp _
        rw [e5]; simp only [z]; field_simp; ring
      rw [e4, abs_mul, abs_div, abs_of_pos hμ]
      have h1 := eta_le hr
      have h2 : |v i / μ - 1| = |v i - μ| / μ := by rw [div_sub_one hμ.ne', abs_div, abs_of_pos hμ]
      have hcp : 0 < |c| := abs_pos.2 hc0
      calc μ / |c| * |v i / μ * log (v i / μ) - v i / μ + 1| ≤ μ / |c| * (|v i - μ| / μ * (|c| * X)) := by
            refine mul_le_mul_of_nonneg_left (h1.trans ?_) (by positivity)
            rw [h2]; exact mul_le_mul_of_nonneg_left (hlog i) (by positivity)
        _ = X * |aboutMean v i| := by simp only [aboutMean]; change _ = X * |v i - μ|; field_simp
  -- at 0 the line along the path goes on in that of the times
  have hcont : Tendsto θ (𝓝[≠] 0) (𝓝 (θ 0)) := by
    have h1 : Tendsto (fun c : ℝ => vec fun i => c⁻¹ * aboutMean (fun i => exp (c * x i)) i) (𝓝[≠] 0) (𝓝 (vec (aboutMean x))) := by
      refine ((PiLp.continuous_toLp 2 _).tendsto _).comp (tendsto_pi_nhds.2 fun i => ?_)
      have h2 : HasDerivAt (fun c : ℝ => aboutMean (fun i => exp (c * x i)) i) (aboutMean x i) 0 := by
        have h1 : ∀ i, HasDerivAt (fun c : ℝ => exp (c * x i)) (x i) 0 := fun i => by
          simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (x i)).exp
        unfold aboutMean meanOf
        exact (h1 i).fun_sub ((HasDerivAt.fun_sum fun j _ => h1 j).div_const _)
      have h3 := hasDerivAt_iff_tendsto_slope_zero.1 h2
      have h0 : aboutMean (fun i => exp ((0 : ℝ) * x i)) i = 0 := by
        have hN : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
        simp [aboutMean, meanOf]
      simpa only [zero_add, h0, sub_zero, smul_eq_mul] using h3
    have hx0 : vec (aboutMean x) ≠ 0 := by have := offV_ne hd 0; simpa [offV] using this
    have h2 := ((lineAngle_continuousAt hy0 hx0).tendsto.comp h1)
    have e0 : θ 0 = lineAngle (vec (aboutMean y)) (vec (aboutMean x)) := by simp [hθ, offV]
    rw [e0]
    refine h2.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with c hc
    have hc : c ≠ 0 := hc
    have e1 : (vec fun i => c⁻¹ * aboutMean (fun i => exp (c * x i)) i) = c⁻¹ • vec (aboutMean fun i => exp (c * x i)) := by
      ext i; simp
    simp only [Function.comp, hθ, offV, hc, ite_false]
    rw [e1, lineAngle_scaled _ _ (inv_ne_zero hc)]
  -- up to 0
  have toZero : ∀ c, |θ c - θ 0| ≤ X * |c| := by
    intro c
    rcases lt_trichotomy c 0 with h | rfl | h
    · have h1 : Tendsto (fun s => |θ c - θ s|) (𝓝[<] 0) (𝓝 |θ c - θ 0|) :=
        (tendsto_const_nhds.sub (hcont.mono_left (nhdsWithin_mono _ fun s hs => ne_of_lt hs))).abs
      have h2 : Tendsto (fun s => X * |c - s|) (𝓝[<] 0) (𝓝 (X * |c|)) := by
        have : Continuous fun s : ℝ => X * |c - s| := by fun_prop
        simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Iio 0))
      refine le_of_tendsto_of_tendsto h1 h2 ?_
      filter_upwards [self_mem_nhdsWithin] with s hs
      exact side (Iio 0) ordConnected_Iio (fun c hc => ne_of_lt hc) c h s hs
    · simp
    · have h1 : Tendsto (fun s => |θ c - θ s|) (𝓝[>] 0) (𝓝 |θ c - θ 0|) :=
        (tendsto_const_nhds.sub (hcont.mono_left (nhdsWithin_mono _ fun s hs => ne_of_gt hs))).abs
      have h2 : Tendsto (fun s => X * |c - s|) (𝓝[>] 0) (𝓝 (X * |c|)) := by
        have : Continuous fun s : ℝ => X * |c - s| := by fun_prop
        simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      refine le_of_tendsto_of_tendsto h1 h2 ?_
      filter_upwards [self_mem_nhdsWithin] with s hs
      exact side (Ioi 0) ordConnected_Ioi (fun c hc => ne_of_gt hc) c h s hs
  -- through 0
  have through : ∀ a b, a ≤ 0 → 0 ≤ b → |θ a - θ b| ≤ X * |a - b| := by
    intro a b ha hb
    have h1 := toZero a
    have h2 := toZero b
    rw [abs_of_nonpos ha] at h1
    rw [abs_of_nonneg hb] at h2
    rw [abs_of_nonpos (by linarith : a - b ≤ 0)]
    have h3 := abs_sub_le (θ a) (θ 0) (θ b)
    rw [abs_sub_comm (θ 0)] at h3
    linarith
  rcases lt_or_ge c 0 with h | h <;> rcases lt_or_ge c' 0 with h' | h'
  · exact side (Iio 0) ordConnected_Iio (fun c hc => ne_of_lt hc) c h c' h'
  · exact through c c' h.le h'
  · rw [abs_sub_comm, abs_sub_comm c]; exact through c' c h'.le h
  · rcases h.eq_or_lt with rfl | hp
    · exact through 0 c' le_rfl h'
    · rcases h'.eq_or_lt with rfl | hp'
      · rw [abs_sub_comm, abs_sub_comm c]; exact through 0 c le_rfl h
      · exact side (Ioi 0) ordConnected_Ioi (fun c hc => ne_of_gt hc) c hp c' hp'

end Surpyval.DegradationAngleRates

#print axioms Surpyval.DegradationAngleRates.angle_exp_path
#print axioms Surpyval.DegradationAngleRates.angle_power_path
#print axioms Surpyval.DegradationAngleRates.angle_mm_path
#print axioms Surpyval.DegradationAngleRates.angle_offset_path
