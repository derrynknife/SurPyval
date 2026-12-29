import SurpyvalProofs.DegradationGammaPlain

/-!
# A climb arrives

The climb of Theorem 4 of "Proofs That a Fit Has a Solution" (P4 of `degradation_joint.rst`): each step goes along the
slope with some positive matrix in front, and is halved until the gain is a quarter of what the slope promises. Where the
places as good as the start are compact and one place only has a slope of 0, it arrives there, on any space. With it
Theorem 3 of `degradation_joint.rst`.
-/

open Filter Topology Set Real InnerProductSpace

namespace Surpyval.DegradationClimb

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

/-- The step from `x` along `v = P (G x)`, halved `k` times, lowers `f` by a quarter of what the slope promises. -/
def Falls (f : E → ℝ) (x g v : E) (k : ℕ) : Prop :=
  f (x - (1 / 2 : ℝ) ^ k • v) ≤ f x - 1 / 4 * (1 / 2 : ℝ) ^ k * ⟪g, v⟫_ℝ

/-- A *climb* of `-f`, whose slope is `-G`: each step has some matrix `P` with its values between `lam` and `Lam`, another one
at each step if need be, and is halved until it is good enough, and no further. -/
def IsClimb (f : E → ℝ) (G : E → E) (lam Lam : ℝ) (x : ℕ → E) : Prop :=
  ∀ i, ∃ (P : E →L[ℝ] E) (k : ℕ), (∀ v, lam * ‖v‖ ^ 2 ≤ ⟪v, P v⟫_ℝ) ∧ (∀ v, ‖P v‖ ≤ Lam * ‖v‖) ∧
    Falls f (x i) (G (x i)) (P (G (x i))) k ∧ (∀ m < k, ¬Falls f (x i) (G (x i)) (P (G (x i))) m) ∧
    x (i + 1) = x i - (1 / 2 : ℝ) ^ k • P (G (x i))

/-- A climb within an open set `D`: a step that leaves `D` is not good enough either. -/
def IsClimbIn (D : Set E) (f : E → ℝ) (G : E → E) (lam Lam : ℝ) (x : ℕ → E) : Prop :=
  x 0 ∈ D ∧ ∀ i, ∃ (P : E →L[ℝ] E) (k : ℕ), (∀ v, lam * ‖v‖ ^ 2 ≤ ⟪v, P v⟫_ℝ) ∧ (∀ v, ‖P v‖ ≤ Lam * ‖v‖) ∧
    (x (i + 1) ∈ D ∧ Falls f (x i) (G (x i)) (P (G (x i))) k) ∧
    (∀ m < k, ¬(x i - (1 / 2 : ℝ) ^ m • P (G (x i)) ∈ D ∧ Falls f (x i) (G (x i)) (P (G (x i))) m)) ∧
    x (i + 1) = x i - (1 / 2 : ℝ) ^ k • P (G (x i))

/-- Around a place with a slope every step gains some fixed amount at least. -/
lemma gains_around {D : Set E} (hD : IsOpen D) {f : E → ℝ} {G : E → E} (hf : ∀ x ∈ D, HasGradientAt f (G x) x)
    (hG : ContinuousOn G D) {lam Lam : ℝ} (hl : 0 < lam) (hL : 0 ≤ Lam) {y : E} (hyD : y ∈ D) (hy : G y ≠ 0) :
    ∃ δ > 0, ∀ᶠ x in 𝓝 y, ∀ (P : E →L[ℝ] E) (k : ℕ), (∀ v, lam * ‖v‖ ^ 2 ≤ ⟪v, P v⟫_ℝ) → (∀ v, ‖P v‖ ≤ Lam * ‖v‖) →
      Falls f x (G x) (P (G x)) k →
      (∀ m < k, ¬(x - (1 / 2 : ℝ) ^ m • P (G x) ∈ D ∧ Falls f x (G x) (P (G x)) m)) →
      f (x - (1 / 2 : ℝ) ^ k • P (G x)) ≤ f x - δ := by
  set a := ‖G y‖ with ha
  have ha0 : 0 < a := norm_pos_iff.2 hy
  have hL1 : 0 < Lam + 1 := by linarith
  let ε := min (a / 2) (lam * a / (8 * (Lam + 1)))
  have hε : 0 < ε := lt_min (by positivity) (by positivity)
  obtain ⟨ρ₁, hρ₁, hball₁⟩ := Metric.continuousAt_iff.1 (hG.continuousAt (hD.mem_nhds hyD)) ε hε
  obtain ⟨ρ₂, hρ₂, hin₂⟩ := Metric.isOpen_iff.1 hD y hyD
  let ρ := min ρ₁ ρ₂
  have hρ : 0 < ρ := lt_min hρ₁ hρ₂
  have hball : ∀ ⦃w : E⦄, dist w y < ρ → dist (G w) (G y) < ε := fun w hw => hball₁ (hw.trans_le (min_le_left _ _))
  have hinD : Metric.ball y ρ ⊆ D := (Metric.ball_subset_ball (min_le_right _ _)).trans hin₂
  let h₀ := ρ / (4 * (Lam + 1) * a)
  have hh₀ : 0 < h₀ := by positivity
  refine ⟨1 / 4 * min 1 (h₀ / 2) * (lam * (a / 2) ^ 2), by positivity, ?_⟩
  filter_upwards [Metric.ball_mem_nhds y (half_pos hρ)] with x hx P k hP1 hP2 hk hmin
  set g := G x with hg
  have hxb : dist x y < ρ := (Metric.mem_ball.1 hx).trans (by linarith)
  have hgy : ‖g - G y‖ < ε := by rw [← dist_eq_norm]; exact hball hxb
  have hg1 : a / 2 ≤ ‖g‖ := by
    have := norm_sub_norm_le (G y) g
    rw [norm_sub_rev] at this
    linarith [min_le_left (a / 2) (lam * a / (8 * (Lam + 1)))]
  have hg2 : ‖g‖ ≤ 2 * a := by
    have := norm_sub_norm_le g (G y)
    linarith [min_le_left (a / 2) (lam * a / (8 * (Lam + 1)))]
  have hin : lam * ‖g‖ ^ 2 ≤ ⟪g, P g⟫_ℝ := hP1 g
  have hPg : ‖P g‖ ≤ Lam * ‖g‖ := hP2 g
  -- a short step is good enough
  have short : ∀ h : ℝ, 0 < h → h ≤ h₀ →
      x - h • P g ∈ D ∧ f (x - h • P g) ≤ f x - 1 / 4 * h * ⟪g, P g⟫_ℝ := by
    intro h hh0 hh
    have hd : ∀ w ∈ Metric.ball y ρ, HasFDerivWithinAt f (toDual ℝ E (G w)) (Metric.ball y ρ) w := fun w hw =>
      (hf w (hinD hw)).hasFDerivAt.hasFDerivWithinAt
    have hb : ∀ w ∈ Metric.ball y ρ, ‖toDual ℝ E (G w) - toDual ℝ E g‖ ≤ 2 * ε := by
      intro w hw
      rw [← map_sub, LinearIsometryEquiv.norm_map]
      have h1 : ‖G w - G y‖ < ε := by rw [← dist_eq_norm]; exact hball hw
      calc ‖G w - g‖ = ‖(G w - G y) - (g - G y)‖ := by congr 1; abel
        _ ≤ ‖G w - G y‖ + ‖g - G y‖ := norm_sub_le _ _
        _ ≤ 2 * ε := by linarith
    have hstep : ‖h • P g‖ ≤ ρ / 2 := by
      rw [norm_smul, norm_of_nonneg hh0.le]
      calc h * ‖P g‖ ≤ h₀ * ((Lam + 1) * (2 * a)) := by
            refine mul_le_mul hh (hPg.trans ?_) (norm_nonneg _) hh₀.le
            exact mul_le_mul (by linarith) hg2 (norm_nonneg _) hL1.le
        _ = ρ / 2 := by simp only [h₀]; field_simp; norm_num
    have hz : x - h • P g ∈ Metric.ball y ρ := by
      rw [Metric.mem_ball, dist_eq_norm]
      calc ‖x - h • P g - y‖ = ‖(x - y) - h • P g‖ := by congr 1; abel
        _ ≤ ‖x - y‖ + ‖h • P g‖ := norm_sub_le _ _
        _ < ρ := by rw [← dist_eq_norm]; linarith [Metric.mem_ball.1 hx]
    have hm := (convex_ball y ρ).norm_image_sub_le_of_norm_hasFDerivWithin_le' hd hb (Metric.mem_ball.2 hxb) hz
    have e : x - h • P g - x = -(h • P g) := by abel
    rw [e, norm_neg, map_neg, map_smul, toDual_apply_apply, norm_smul, norm_of_nonneg hh0.le, smul_eq_mul] at hm
    have h2 := (le_abs_self _).trans hm
    have h3 : 2 * ε * ‖P g‖ ≤ 3 / 4 * ⟪g, P g⟫_ℝ := by
      have h4 : ε * (8 * (Lam + 1)) ≤ lam * a := (le_div_iff₀ (by positivity)).1 (min_le_right _ _)
      calc 2 * ε * ‖P g‖ ≤ 2 * ε * ((Lam + 1) * ‖g‖) := by
            refine mul_le_mul_of_nonneg_left (hPg.trans ?_) (by positivity)
            exact mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
        _ = ε * (8 * (Lam + 1)) * ‖g‖ / 4 := by ring
        _ ≤ lam * a * ‖g‖ / 4 := by gcongr
        _ ≤ 3 / 4 * (lam * ‖g‖ ^ 2) := by nlinarith [mul_le_mul_of_nonneg_left hg1 (mul_nonneg hl.le (norm_nonneg g))]
        _ ≤ _ := by linarith
    exact ⟨hinD hz, by nlinarith [mul_le_mul_of_nonneg_left h3 hh0.le]⟩
  have hlen : min 1 (h₀ / 2) ≤ (1 / 2 : ℝ) ^ k := by
    rcases Nat.eq_zero_or_pos k with rfl | hk0
    · simp
    · refine (min_le_right _ _).trans ?_
      by_contra hcon
      have h1 : (1 / 2 : ℝ) ^ (k - 1) ≤ h₀ := by
        have : (1 / 2 : ℝ) ^ k = (1 / 2) ^ (k - 1) * (1 / 2) := by rw [← pow_succ, Nat.sub_add_cancel hk0]
        rw [this] at hcon; linarith
      exact hmin (k - 1) (by omega) (short _ (by positivity) h1)
  have hq : lam * (a / 2) ^ 2 ≤ ⟪g, P g⟫_ℝ := by
    refine le_trans ?_ hin
    gcongr
  refine hk.trans ?_
  have := mul_le_mul hlen hq (by positivity) (by positivity)
  linarith

/-- **Theorem P4** on an open set `D`: where the places of `D` as good as the start are compact and one place of `D` only has
a slope of 0, a climb within `D` converges to it. -/
theorem climb_arrives_in {D : Set E} (hD : IsOpen D) {f : E → ℝ} {G : E → E} (hf : ∀ x ∈ D, HasGradientAt f (G x) x)
    (hG : ContinuousOn G D) {lam Lam : ℝ} (hl : 0 < lam) (hL : 0 ≤ Lam) {x : ℕ → E} (hx : IsClimbIn D f G lam Lam x)
    (hK : IsCompact {w | w ∈ D ∧ f w ≤ f (x 0)}) {s : E} (hs : ∀ w ∈ D, G w = 0 → w = s) : Tendsto x atTop (𝓝 s) := by
  obtain ⟨hx0, hx⟩ := hx
  have hfc : ContinuousOn f {w | w ∈ D ∧ f w ≤ f (x 0)} := fun w hw =>
    (hf w hw.1).hasFDerivAt.continuousAt.continuousWithinAt
  have hxD : ∀ i, x i ∈ D := fun i => by
    cases i with
    | zero => exact hx0
    | succ i => obtain ⟨P, k, -, -, h3, -, -⟩ := hx i; exact h3.1
  have down : ∀ i, f (x (i + 1)) ≤ f (x i) := by
    intro i
    obtain ⟨P, k, h1, -, ⟨-, h3⟩, -, h5⟩ := hx i
    rw [h5]
    refine h3.trans ?_
    have := (mul_nonneg hl.le (sq_nonneg ‖G (x i)‖)).trans (h1 (G (x i)))
    have : 0 ≤ 1 / 4 * (1 / 2 : ℝ) ^ k * ⟪G (x i), P (G (x i))⟫_ℝ := by positivity
    linarith
  have anti : Antitone fun i => f (x i) := antitone_nat_of_succ_le down
  obtain ⟨m, -, hm⟩ := hK.exists_isMinOn ⟨x 0, hx0, le_refl (f (x 0))⟩ hfc
  have mem : ∀ i, x i ∈ {w | w ∈ D ∧ f w ≤ f (x 0)} := fun i => ⟨hxD i, anti (Nat.zero_le i)⟩
  have hlim := tendsto_atTop_ciInf anti ⟨f m, by rintro _ ⟨i, rfl⟩; exact hm (mem i)⟩
  refine hK.tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall mem) fun y hyK hc => ?_
  by_contra hne
  obtain ⟨δ, hδ, hev⟩ := gains_around hD hf hG hl hL hyK.1 fun h => hne (hs y hyK.1 h)
  have often := (mapClusterPt_iff_frequently.1 hc) _ hev
  have small : ∀ᶠ i in atTop, f (x i) - f (x (i + 1)) < δ := by
    have := hlim.sub ((tendsto_add_atTop_iff_nat 1).2 hlim)
    rw [sub_self] at this
    exact this.eventually (gt_mem_nhds hδ)
  obtain ⟨i, h1, h2⟩ := (often.and_eventually small).exists
  obtain ⟨P, k, a1, a2, ⟨-, a3⟩, a4, a5⟩ := hx i
  have := h1 P k a1 a2 a3 a4
  rw [← a5] at this
  linarith

/-- **Theorem P4** as `degradation_joint.rst` uses it: where the places as good as the start are compact and one place only
has a slope of 0, a climb converges to it. -/
theorem climb_arrives {f : E → ℝ} {G : E → E} (hf : ∀ x, HasGradientAt f (G x) x) (hG : Continuous G) {lam Lam : ℝ}
    (hl : 0 < lam) (hL : 0 ≤ Lam) {x : ℕ → E} (hx : IsClimb f G lam Lam x) (hK : IsCompact {w | f w ≤ f (x 0)}) {s : E}
    (hs : ∀ w, G w = 0 → w = s) : Tendsto x atTop (𝓝 s) := by
  refine climb_arrives_in isOpen_univ (fun w _ => hf w) hG.continuousOn hl hL ⟨mem_univ _, fun i => ?_⟩ (by simpa using hK)
    fun w _ => hs w
  obtain ⟨P, k, h1, h2, h3, h4, h5⟩ := hx i
  exact ⟨P, k, h1, h2, ⟨mem_univ _, h3⟩, fun m hm h => h4 m hm h.2, h5⟩

/-! ## Theorem 3 -/

section Gamma

open Surpyval.DegradationGammaShape Surpyval.DegradationGamma Surpyval.DegradationGammaPlain
open Surpyval.DegradationGammaExists Surpyval.DegradationGammaBest Surpyval.DegradationWienerExists

variable {ι : Type*} [Fintype ι] {y t : ι → ℝ} {z : ι → Fin 0 → ℝ} {d : ℝ}

local notation "Plane" => EuclideanSpace ℝ (Fin 2)

/-- The negative log-likelihood at `(log alpha, log beta) = (v 0, v 1)`, -/
noncomputable def planeCost (y t : ι → ℝ) (z : ι → Fin 0 → ℝ) (d : ℝ) (v : Plane) : ℝ :=
  -gammaLogLik y t z d (exp (v 0)) (exp (v 1)) 0

/-- and its slope. -/
noncomputable def planeSlope (y t : ι → ℝ) (v : Plane) : Plane :=
  WithLp.toLp 2 ![slopeA y t (v 0, v 1), slopeB y t (v 0, v 1)]

lemma planeCost_slope (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) (v : Plane) :
    HasGradientAt (planeCost y t z d) (planeSlope y t v) v := by
  let L : Plane →L[ℝ] ℝ × ℝ := (EuclideanSpace.proj 0).prod (EuclideanSpace.proj 1)
  have h1 : HasFDerivAt (fun v : Plane => plainCost y t (L v)) _ v :=
    (plainCost_slope (y := y) ht (L v)).comp v L.hasFDerivAt
  have e : planeCost y t z d = fun v => plainCost y t (L v) := funext fun v => plainCost_eq ht hy _ _ _
  rw [hasGradientAt_iff_hasFDerivAt, e]
  refine h1.congr_fderiv ?_
  ext w
  simp [L, planeSlope, PiLp.inner_apply, Fin.sum_univ_two, mul_comm]

lemma planeSlope_continuous (ht : ∀ j, 0 < t j) : Continuous (planeSlope y t) := by
  have hpsi : ContinuousOn psi (Ioi 0) := fun x hx => (psi_differentiable hx).continuousAt.continuousWithinAt
  have hA : Continuous fun v : Plane => slopeA y t (v 0, v 1) := by
    unfold slopeA
    refine continuous_finsetSum _ fun j _ => ?_
    have h1 : Continuous fun v : Plane => exp (v 0) * t j := by fun_prop
    have h2 : Continuous fun v : Plane => psi (exp (v 0) * t j) :=
      hpsi.comp_continuous h1 fun v => mul_pos (exp_pos _) (ht j)
    exact h1.mul ((h2.sub (by fun_prop)).sub continuous_const)
  have hB : Continuous fun v : Plane => slopeB y t (v 0, v 1) := by unfold slopeB; fun_prop
  unfold planeSlope
  refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun i => ?_)
  fin_cases i
  · exact hA
  · exact hB

/-- **Theorem 3** of degradation_joint.rst. Without stress and without increments of 0, where the rates are not all the same,
a climb in `(log alpha, log beta)` converges to the best answer from any start. -/
theorem gamma_climb_arrives [Nonempty ι] (ht : ∀ j, 0 < t j) (hy : ∀ j, 0 < y j) (hd : 0 < d)
    (hr : ∃ i j, y i / t i ≠ y j / t j) :
    ∃ s : Plane, IsGammaBest y t z d (exp (s 0)) (exp (s 1)) 0 ∧ ∀ (lam Lam : ℝ) (x : ℕ → Plane), 0 < lam → 0 ≤ Lam →
      IsClimb (planeCost y t z d) (planeSlope y t) lam Lam x → Tendsto x atTop (𝓝 s) := by
  obtain ⟨α, β, g, hα, hβ, hb⟩ := (gamma_plain_best_iff (z := z) ht hy hd).2 hr
  rw [Subsingleton.elim g 0] at hb
  obtain ⟨j₀⟩ := ‹Nonempty ι›
  have hz : Spans z := fun c g h => ⟨by simpa [dotProduct] using h j₀, Subsingleton.elim _ _⟩
  have hcond := (gamma_best_iff ht ⟨j₀, hy j₀⟩ hd hz).1 ⟨α, β, 0, hα, hβ, hb⟩
  refine ⟨WithLp.toLp 2 ![log α, log β], ?_, fun lam Lam x hl hL hx => ?_⟩
  · have e0 : exp ((WithLp.toLp 2 ![log α, log β] : Plane) 0) = α := exp_log hα
    have e1 : exp ((WithLp.toLp 2 ![log α, log β] : Plane) 1) = β := exp_log hβ
    rw [e0, e1]
    exact ⟨hα, hβ, hb⟩
  · refine climb_arrives (planeCost_slope ht hy) (planeSlope_continuous ht) hl hL hx ?_ fun w hw => ?_
    · -- the places as good as the start
      have h1 : IsCompact {p | gammaCost y t z d p ≤ planeCost y t z d (x 0)} := by
        have hfar := gammaCost_far ht ⟨j₀, hy j₀⟩ hd hz hcond.1 hcond.2
        obtain ⟨K, hK, hK'⟩ := mem_cocompact.1 (hfar (Ioi_mem_atTop (planeCost y t z d (x 0))))
        refine hK.of_isClosed_subset (isClosed_le (gammaCost_continuous ht hd) continuous_const) fun p hp => ?_
        by_contra hn
        have h1 : planeCost y t z d (x 0) < gammaCost y t z d p := hK' hn
        exact absurd h1 (not_lt.2 hp)
      have h2 : Continuous fun p : ℝ × ℝ × (Fin 0 → ℝ) => (WithLp.toLp 2 ![p.1, p.2.1] : Plane) := by
        refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun i => ?_)
        fin_cases i
        · exact continuous_fst
        · exact continuous_snd.fst
      convert h1.image h2 using 1
      ext w
      constructor
      · intro hw
        refine ⟨(w 0, w 1, 0), hw, ?_⟩
        ext i; fin_cases i <;> rfl
      · rintro ⟨p, hp, rfl⟩
        have : gammaCost y t z d p ≤ planeCost y t z d (x 0) := hp
        unfold gammaCost at this
        rw [Subsingleton.elim p.2.2 0] at this
        exact this
    · -- one place only has a slope of 0
      have flat : ∀ w : Plane, planeSlope y t w = 0 → slopeA y t (w 0, w 1) = 0 ∧ slopeB y t (w 0, w 1) = 0 := fun w h =>
        ⟨by simpa [planeSlope] using congrArg (fun v : Plane => v 0) h, by simpa [planeSlope] using congrArg (fun v : Plane => v 1) h⟩
      have hmin : IsLocalMin (plainCost y t) (log α, log β) := by
        refine Eventually.of_forall fun p => ?_
        rw [← plainCost_eq (z := z) (d := d) ht hy _ _ 0, ← plainCost_eq (z := z) (d := d) ht hy p.1 p.2 0, exp_log hα,
          exp_log hβ]
        exact neg_le_neg (hb _ _ _ (exp_pos _) (exp_pos _))
      have := gamma_plain_one_flat ht hy (flat w hw) (flat_of_local ht hmin)
      ext i
      fin_cases i
      · exact congrArg Prod.fst this
      · exact congrArg Prod.snd this

end Gamma

end Surpyval.DegradationClimb

#print axioms Surpyval.DegradationClimb.climb_arrives
#print axioms Surpyval.DegradationClimb.gamma_climb_arrives
