import Mathlib

/-!
# A likelihood whose hazard is log-linear: general facts

For Theorems 21 to 23 of `docs/proofs/counts.rst` (`PromotionTime`). The hazard is `e^v`, `v(u) = t · T(u) + h(u)`, with the numbers `t` free, and the log-likelihood is `Σ d v(x) - ∫ W e^v`: the first sum over the failures, `W(u)` the weight of the units seen at the age `u`. The likelihood `Lik` is 0 where the integral is infinite.

* `lik_mean`: it is log-concave; `lik_closed`: it is upper semicontinuous (Fatou's lemma);
* `lik_ray`, `lik_exists`: it has a highest point on a closed convex set on which it goes to 0 along every ray;
* `lik_tangent`: it is below what its slopes at a point promise, and strictly but at the point;
* `lik_gain`: where a slope is above 0 it rises.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionHazard

/-- What the log of the hazard is made of. -/
structure Haz (κ : Type) [Fintype κ] where
  T : ℝ → κ → ℝ
  h : ℝ → ℝ
  cont_T : ContinuousOn T (Ioi 0)
  cont_h : ContinuousOn h (Ioi 0)

variable {κ : Type} [Fintype κ]

/-- `t · T(u)`. -/
def dot (H : Haz κ) (t : κ → ℝ) (u : ℝ) : ℝ := ∑ i, t i * H.T u i

/-- The log of the hazard. -/
def Haz.v (H : Haz κ) (t : κ → ℝ) (u : ℝ) : ℝ := dot H t u + H.h u

/-- What is seen: the weight of the units under watch at each age, and the age and the weight of each failure. -/
structure Watched where
  W : ℝ → ℝ
  fails : List (ℝ × ℝ)

/-- Weights are not below 0, and ages above 0. -/
structure Watched.Good (D : Watched) : Prop where
  meas : Measurable D.W
  nonneg : ∀ u, 0 ≤ D.W u
  fails : ∀ f ∈ D.fails, 0 < f.1 ∧ 0 < f.2

/-- `Σ d v(x)`. -/
noncomputable def gain (H : Haz κ) (D : Watched) (t : κ → ℝ) : ℝ := (D.fails.map fun f => f.2 * H.v t f.1).sum

/-- What the failures add of a change of `t` alone. -/
noncomputable def rise (H : Haz κ) (D : Watched) (δ : κ → ℝ) : ℝ := (D.fails.map fun f => f.2 * dot H δ f.1).sum

/-- `W e^v`. -/
noncomputable def load (H : Haz κ) (D : Watched) (t : κ → ℝ) (u : ℝ) : ℝ := D.W u * exp (H.v t u)

/-- The integral is finite. -/
def Finite' (H : Haz κ) (D : Watched) (t : κ → ℝ) : Prop := IntegrableOn (load H D t) (Ioi 0)

/-- The log-likelihood where it is finite. -/
noncomputable def logLik (H : Haz κ) (D : Watched) (t : κ → ℝ) : ℝ := gain H D t - ∫ u in Ioi (0 : ℝ), load H D t u

open Classical in
/-- The likelihood: 0 where the integral is infinite. -/
noncomputable def Lik (H : Haz κ) (D : Watched) (t : κ → ℝ) : ℝ := if Finite' H D t then exp (logLik H D t) else 0

variable {H : Haz κ} {D : Watched}

lemma lik_fin {t : κ → ℝ} (h : Finite' H D t) : Lik H D t = exp (logLik H D t) := by unfold Lik; rw [ite_eq_left h]
lemma lik_nonneg (t : κ → ℝ) : 0 ≤ Lik H D t := by unfold Lik; split_ifs <;> [exact (exp_pos _).le; exact le_rfl]
lemma fin_of_pos {t : κ → ℝ} (h : 0 < Lik H D t) : Finite' H D t := by
  by_contra hn; unfold Lik at h; rw [ite_eq_right hn] at h; exact lt_irrefl _ h

lemma dot_add (s t : κ → ℝ) (u : ℝ) : dot H (s + t) u = dot H s u + dot H t u := by simp only [dot, Pi.add_apply, add_mul, Finset.sum_add_distrib]
lemma dot_smul (c : ℝ) (t : κ → ℝ) (u : ℝ) : dot H (c • t) u = c * dot H t u := by simp only [dot, Pi.smul_apply, smul_eq_mul, mul_assoc, Finset.mul_sum]
lemma v_add (t δ : κ → ℝ) (u : ℝ) : H.v (t + δ) u = H.v t u + dot H δ u := by unfold Haz.v; rw [dot_add]; ring

lemma cont_dot (t : κ → ℝ) : ContinuousOn (dot H t) (Ioi 0) := continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (continuousOn_pi.mp H.cont_T i)
lemma cont_v (t : κ → ℝ) : ContinuousOn (H.v t) (Ioi 0) := (cont_dot t).add H.cont_h

lemma load_nonneg (hD : D.Good) (t : κ → ℝ) (u : ℝ) : 0 ≤ load H D t u := mul_nonneg (hD.nonneg u) (exp_pos _).le
lemma load_meas (hD : D.Good) (t : κ → ℝ) : AEStronglyMeasurable (load H D t) (volume.restrict (Ioi 0)) :=
  hD.meas.aestronglyMeasurable.mul ((cont_v t).rexp.aestronglyMeasurable measurableSet_Ioi)

lemma gain_add (t δ : κ → ℝ) : gain H D (t + δ) = gain H D t + rise H D δ := by
  unfold gain rise
  induction D.fails with
  | nil => simp
  | cons f l ih => simp only [List.map_cons, List.sum_cons]; rw [ih, v_add]; ring

lemma rise_smul (c : ℝ) (δ : κ → ℝ) : rise H D (c • δ) = c * rise H D δ := by
  unfold rise
  induction D.fails with
  | nil => simp
  | cons f l ih => simp only [List.map_cons, List.sum_cons]; rw [ih, dot_smul]; ring

lemma rise_add (s t : κ → ℝ) : rise H D (s + t) = rise H D s + rise H D t := by
  unfold rise
  induction D.fails with
  | nil => simp
  | cons f l ih => simp only [List.map_cons, List.sum_cons]; rw [ih, dot_add]; ring

lemma continuous_gain : Continuous (gain H D) := by
  unfold gain
  induction D.fails with
  | nil => simpa using continuous_const
  | cons f l ih =>
    simp only [List.map_cons, List.sum_cons]
    refine Continuous.add (continuous_const.mul ?_) ih
    exact (continuous_finsetSum _ fun i _ => (continuous_apply i).mul continuous_const).add continuous_const

/-! ## Log-concave -/

/-- **Log-concave**: between two points the likelihood is at least the weighted geometric mean. -/
lemma fin_between (hD : D.Good) {x y : κ → ℝ} (hx : Finite' H D x) (hy : Finite' H D y) {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) (hst : s + t = 1) :
    Finite' H D (s • x + t • y) ∧ ∫ u in Ioi (0 : ℝ), load H D (s • x + t • y) u ≤ s * (∫ u in Ioi (0 : ℝ), load H D x u) + t * ∫ u in Ioi (0 : ℝ), load H D y u := by
  have le : ∀ u, load H D (s • x + t • y) u ≤ s * load H D x u + t * load H D y u := fun u => by
    unfold load
    have hv : H.v (s • x + t • y) u = s • H.v x u + t • H.v y u := by
      unfold Haz.v; rw [dot_add, dot_smul, dot_smul]; simp only [smul_eq_mul]; linear_combination (-H.h u) * hst
    rw [hv]
    have := convexOn_exp.2 (mem_univ (H.v x u)) (mem_univ (H.v y u)) hs ht hst
    simp only [smul_eq_mul] at this
    have := mul_le_mul_of_nonneg_left this (hD.nonneg u)
    simp only [smul_eq_mul]
    linarith
  have hi : IntegrableOn (fun u => s * load H D x u + t * load H D y u) (Ioi 0) := (hx.const_mul s).add (hy.const_mul t)
  have hf : Finite' H D (s • x + t • y) := Integrable.mono' hi (load_meas hD _) (ae_of_all _ fun u => by rw [Real.norm_of_nonneg (load_nonneg hD _ u)]; exact le u)
  refine ⟨hf, ?_⟩
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add (hx.const_mul s) (hy.const_mul t)]
  exact integral_mono hf hi le

lemma gain_mean (x y : κ → ℝ) {s t : ℝ} (hst : s + t = 1) : gain H D (s • x + t • y) = s * gain H D x + t * gain H D y := by
  unfold gain
  induction D.fails with
  | nil => simp
  | cons f l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    have hv : H.v (s • x + t • y) f.1 = s * H.v x f.1 + t * H.v y f.1 := by unfold Haz.v; rw [dot_add, dot_smul, dot_smul]; linear_combination (-H.h f.1) * hst
    rw [hv]; ring

lemma logLik_concave (hD : D.Good) {x y : κ → ℝ} (hx : Finite' H D x) (hy : Finite' H D y) {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) (hst : s + t = 1) : s * logLik H D x + t * logLik H D y ≤ logLik H D (s • x + t • y) := by
  unfold logLik; rw [gain_mean x y hst]; linarith [(fin_between hD hx hy hs ht hst).2]

lemma lik_mean (hD : D.Good) {x y : κ → ℝ} {c : ℝ} (hc : 0 < c) (hx : c ≤ Lik H D x) (hy : c ≤ Lik H D y) {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) (hst : s + t = 1) : c ≤ Lik H D (s • x + t • y) := by
  have fx := fin_of_pos (hc.trans_le hx)
  have fy := fin_of_pos (hc.trans_le hy)
  rw [lik_fin fx, ← log_le_iff_le_exp hc] at hx
  rw [lik_fin fy, ← log_le_iff_le_exp hc] at hy
  rw [lik_fin (fin_between hD fx fy hs ht hst).1, ← log_le_iff_le_exp hc]
  have := logLik_concave hD fx fy hs ht hst
  have h1 := mul_le_mul_of_nonneg_left hx hs
  have h2 := mul_le_mul_of_nonneg_left hy ht
  have : s * log c + t * log c = log c := by rw [← add_mul, hst, one_mul]
  linarith

/-! ## Upper semicontinuous -/

/-- **The points at which it is at least `c > 0` are a closed set.** -/
lemma lik_closed (hD : D.Good) {c : ℝ} (hc : 0 < c) {x : ℕ → κ → ℝ} {y : κ → ℝ} (hx : Tendsto x atTop (𝓝 y)) (h : ∀ n, c ≤ Lik H D (x n)) : c ≤ Lik H D y := by
  have fx := fun n => fin_of_pos (hc.trans_le (h n))
  have low : ∀ n, ∫ u in Ioi (0 : ℝ), load H D (x n) u ≤ gain H D (x n) - log c := fun n => by
    have := h n
    rw [lik_fin (fx n), ← log_le_iff_le_exp hc] at this; unfold logLik at this; linarith
  have lg : Tendsto (fun n => gain H D (x n) - log c) atTop (𝓝 (gain H D y - log c)) := ((continuous_gain.tendsto y).comp hx).sub_const _
  -- Fatou's lemma
  have fatou : ∫⁻ u in Ioi (0 : ℝ), ENNReal.ofReal (load H D y u) ≤ ENNReal.ofReal (gain H D y - log c) := by
    have point : ∀ u, Tendsto (fun n => ENNReal.ofReal (load H D (x n) u)) atTop (𝓝 (ENNReal.ofReal (load H D y u))) := fun u => by
      refine ENNReal.tendsto_ofReal ?_
      have : Continuous fun t : κ → ℝ => load H D t u := continuous_const.mul ((continuous_finsetSum _ fun i _ => (continuous_apply i).mul continuous_const).add continuous_const).rexp
      exact (this.tendsto y).comp hx
    calc ∫⁻ u in Ioi (0 : ℝ), ENNReal.ofReal (load H D y u) = ∫⁻ u in Ioi (0 : ℝ), liminf (fun n => ENNReal.ofReal (load H D (x n) u)) atTop := lintegral_congr fun u => (point u).liminf_eq.symm
      _ ≤ liminf (fun n => ∫⁻ u in Ioi (0 : ℝ), ENNReal.ofReal (load H D (x n) u)) atTop := lintegral_liminf_le' fun n => (load_meas hD (x n)).aemeasurable.ennreal_ofReal
      _ = liminf (fun n => ENNReal.ofReal (∫ u in Ioi (0 : ℝ), load H D (x n) u)) atTop := by
        congr 1; funext n; exact (ofReal_integral_eq_lintegral_ofReal (fx n) (ae_of_all _ (load_nonneg hD _))).symm
      _ ≤ liminf (fun n => ENNReal.ofReal (gain H D (x n) - log c)) atTop := liminf_le_liminf (Eventually.of_forall fun n => ENNReal.ofReal_le_ofReal (low n))
      _ = _ := (ENNReal.tendsto_ofReal lg).liminf_eq
  have fy : Finite' H D y := by
    refine ⟨load_meas hD y, ?_⟩
    rw [hasFiniteIntegral_iff_ofReal (ae_of_all _ (load_nonneg hD y))]
    exact fatou.trans_lt ENNReal.ofReal_lt_top
  rw [lik_fin fy, ← log_le_iff_le_exp hc]
  rw [← ofReal_integral_eq_lintegral_ofReal fy (ae_of_all _ (load_nonneg hD _))] at fatou
  have nn : 0 ≤ gain H D y - log c := ge_of_tendsto lg (Eventually.of_forall fun n => (integral_nonneg fun u => load_nonneg hD _ u).trans (low n))
  have := (ENNReal.ofReal_le_ofReal_iff nn).mp fatou
  unfold logLik; linarith

/-! ## Rays -/

/-- Along a direction in which the hazard rises at some age at which units are under watch, or the failures lose, the likelihood goes to 0. -/
lemma lik_ray (hD : D.Good) {X : ℝ} (front : ∀ u ∈ Ioo 0 X, 0 < D.W u) (x δ : κ → ℝ) (hδ : (∃ u ∈ Ioo 0 X, 0 < dot H δ u) ∨ rise H D δ < 0) : Tendsto (fun lam : ℝ => Lik H D (x + lam • δ)) atTop (𝓝 0) := by
  -- it is enough that the log-likelihood goes to minus infinity where it is finite
  suffices h : ∃ B : ℝ → ℝ, Tendsto B atTop atBot ∧ ∀ᶠ lam in atTop, Finite' H D (x + lam • δ) → logLik H D (x + lam • δ) ≤ B lam by
    obtain ⟨B, hB, hle⟩ := h
    refine squeeze_zero' (Eventually.of_forall fun lam => lik_nonneg _) ?_ (tendsto_exp_atBot.comp hB)
    filter_upwards [hle] with lam h
    by_cases hf : Finite' H D (x + lam • δ)
    · rw [lik_fin hf]; exact exp_le_exp.mpr (h hf)
    · unfold Lik; rw [ite_eq_right hf]; exact (exp_pos _).le
  have g : ∀ lam : ℝ, gain H D (x + lam • δ) = gain H D x + lam * rise H D δ := fun lam => by rw [gain_add, rise_smul]
  rcases hδ with ⟨u0, hu0, pos⟩ | neg
  · -- on an interval about that age
    have hc : ContinuousAt (dot H δ) u0 := (cont_dot δ).continuousAt (Ioi_mem_nhds hu0.1)
    set η := dot H δ u0 / 2 with hη
    have η0 : 0 < η := half_pos pos
    obtain ⟨r, hr, hb⟩ := Metric.eventually_nhds_iff_ball.mp ((hc.eventually (lt_mem_nhds (half_lt_self pos))).and (Ioo_mem_nhds hu0.1 hu0.2))
    set c := u0 - r / 2
    set d := u0 + r / 2
    have hcd : c < d := by simp only [c, d]; linarith
    have inn : ∀ u ∈ Icc c d, η < dot H δ u ∧ u ∈ Ioo 0 X := fun u hu => hb u (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; simp only [c, d, mem_Icc] at hu; constructor <;> linarith [hu.1, hu.2])
    -- a lower bound of the hazard there
    obtain ⟨v0, hv0⟩ := (isCompact_Icc (a := c) (b := d)).bddBelow_image ((cont_v x).mono fun u hu => (inn u hu).2.1)
    set m := ∫ u in Icc c d, min (D.W u) 1 with hm
    have im : IntegrableOn (fun u => min (D.W u) 1) (Icc c d) := by
      refine Integrable.mono' (integrableOn_const (C := (1 : ℝ)) isCompact_Icc.measure_lt_top.ne) (hD.meas.min measurable_const).aestronglyMeasurable (ae_of_all _ fun u => ?_)
      rw [Real.norm_of_nonneg (le_min (hD.nonneg u) zero_le_one)]; exact min_le_right _ _
    have m0 : 0 < m := by
      rw [hm, setIntegral_pos_iff_support_of_nonneg_ae (ae_of_all _ fun u => le_min (hD.nonneg u) zero_le_one) im]
      have : Icc c d ⊆ (Function.support fun u => min (D.W u) 1) ∩ Icc c d := fun u hu => ⟨(lt_min (front u (inn u hu).2) one_pos).ne', hu⟩
      refine lt_of_lt_of_le ?_ (measure_mono this)
      rw [Real.volume_Icc]; exact ENNReal.ofReal_pos.mpr (by linarith)
    refine ⟨fun lam => gain H D x + lam * rise H D δ - exp v0 * m * exp (lam * η), ?_, ?_⟩
    · -- an exponential beats a line
      have k0 : 0 < exp v0 * m := by positivity
      have h1 : Tendsto (fun lam : ℝ => exp (lam * η) / lam) atTop atTop := by
        have := (tendsto_exp_div_pow_atTop 1).comp (tendsto_id.atTop_mul_const η0)
        have := this.atTop_mul_const η0
        refine this.congr' ?_
        filter_upwards [eventually_gt_atTop 0] with lam hl
        simp only [Function.comp, id, pow_one]; field_simp
      have h2 : Tendsto (fun lam : ℝ => gain H D x + lam * (rise H D δ - exp v0 * m * (exp (lam * η) / lam))) atTop atBot :=
        tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_atBot₀ (tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (h1.const_mul_atTop k0))))
      refine h2.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with lam hl
      field_simp; ring
    · filter_upwards [eventually_ge_atTop 0] with lam hl hf
      unfold logLik; rw [g]
      have : exp v0 * m * exp (lam * η) ≤ ∫ u in Ioi (0 : ℝ), load H D (x + lam • δ) u := by
        calc exp v0 * m * exp (lam * η) = ∫ u in Icc c d, exp v0 * exp (lam * η) * min (D.W u) 1 := by rw [integral_const_mul, hm]; ring
          _ ≤ ∫ u in Icc c d, load H D (x + lam • δ) u := by
            refine setIntegral_mono_on (im.const_mul _) (hf.mono_set fun u hu => (inn u hu).2.1) measurableSet_Icc fun u hu => ?_
            unfold load
            rw [v_add, dot_smul, exp_add]
            have h1 : exp v0 ≤ exp (H.v x u) := exp_le_exp.mpr (hv0 (mem_image_of_mem _ hu))
            have h2 : exp (lam * η) ≤ exp (lam * dot H δ u) := exp_le_exp.mpr (mul_le_mul_of_nonneg_left (inn u hu).1.le hl)
            have h3 := min_le_left (D.W u) 1
            have h4 : 0 ≤ min (D.W u) 1 := le_min (hD.nonneg u) zero_le_one
            calc exp v0 * exp (lam * η) * min (D.W u) 1 ≤ (exp (H.v x u) * exp (lam * dot H δ u)) * D.W u := mul_le_mul (mul_le_mul h1 h2 (exp_pos _).le (exp_pos _).le) h3 h4 (by positivity)
              _ = _ := by ring
          _ ≤ _ := setIntegral_mono_set hf (ae_of_all _ (load_nonneg hD _)) (ae_of_all _ fun u hu => (inn u hu).2.1)
      linarith
  · refine ⟨fun lam => gain H D x + lam * rise H D δ, tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg neg), Eventually.of_forall fun lam _ => ?_⟩
    unfold logLik; rw [g]
    have := integral_nonneg (μ := volume.restrict (Ioi 0)) fun u => load_nonneg hD (x + lam • δ) u (H := H)
    linarith

/-- **There is a highest point** on a closed convex set, if the likelihood goes to 0 along every ray in it. -/
lemma lik_exists (hD : D.Good) {K : Set (κ → ℝ)} (hK : IsClosed K) (hKc : Convex ℝ K) {x0 : κ → ℝ} (h0 : x0 ∈ K) (p0 : 0 < Lik H D x0)
    (ray : ∀ δ : κ → ℝ, δ ≠ 0 → (∀ lam : ℝ, 0 ≤ lam → x0 + lam • δ ∈ K) → Tendsto (fun lam : ℝ => Lik H D (x0 + lam • δ)) atTop (𝓝 0)) : ∃ x ∈ K, ∀ y ∈ K, Lik H D y ≤ Lik H D x := by
  set c := Lik H D x0 with hc
  set A : Set (κ → ℝ) := {x ∈ K | c ≤ Lik H D x} with hA
  have clos : ∀ c' : ℝ, 0 < c' → IsClosed {x ∈ K | c' ≤ Lik H D x} := fun c' h' => by
    refine IsSeqClosed.isClosed fun x y hx hy => ⟨hK.isSeqClosed (fun n => (hx n).1) hy, lik_closed hD h' hy fun n => (hx n).2⟩
  have bdd : Bornology.IsBounded A := by
    by_contra hn
    -- points of `A` further and further away
    have far : ∀ n : ℕ, ∃ x ∈ A, (n : ℝ) + 1 < ‖x - x0‖ := fun n => by
      by_contra h
      push Not at h
      refine hn ((Metric.isBounded_closedBall (x := x0) (r := (n : ℝ) + 1)).subset fun x hx => ?_)
      rw [Metric.mem_closedBall, dist_eq_norm]; exact h x hx
    choose x hx hfar using far
    have pos : ∀ n, 0 < ‖x n - x0‖ := fun n => lt_trans (by positivity) (hfar n)
    set w : ℕ → κ → ℝ := fun n => ‖x n - x0‖⁻¹ • (x n - x0) with hw
    have wn : ∀ n, w n ∈ Metric.sphere (0 : κ → ℝ) 1 := fun n => by
      rw [mem_sphere_zero_iff_norm, hw]; simp only; rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (pos n).ne']
    obtain ⟨δ, hδ, φ, hφ, lim⟩ := (isCompact_sphere (0 : κ → ℝ) 1).tendsto_subseq wn
    have δ0 : δ ≠ 0 := fun h => by rw [h, mem_sphere_zero_iff_norm, norm_zero] at hδ; exact zero_ne_one hδ
    have on : ∀ lam : ℝ, 0 ≤ lam → x0 + lam • δ ∈ {x ∈ K | c ≤ Lik H D x} := fun lam hl => by
      have hn : ∃ N : ℕ, lam ≤ N := exists_nat_ge lam
      obtain ⟨N, hN⟩ := hn
      have lim' : Tendsto (fun n => x0 + lam • w (φ (n + N))) atTop (𝓝 (x0 + lam • δ)) := (((lim.comp (tendsto_add_atTop_nat N)).const_smul lam).const_add x0)
      refine (clos c p0).isSeqClosed (fun n => ?_) lim'
      set k := φ (n + N)
      have hk : (N : ℝ) ≤ k := by exact_mod_cast (Nat.le_add_left N n).trans (hφ.id_le _)
      have hlt : lam ≤ ‖x k - x0‖ := by linarith [hfar k]
      -- it is between `x0` and `x k`
      have e : x0 + lam • w k = (1 - lam / ‖x k - x0‖) • x0 + (lam / ‖x k - x0‖) • x k := by
        rw [hw]; simp only; rw [smul_smul, ← div_eq_mul_inv, smul_sub, sub_smul, one_smul]; abel
      have h1 : 0 ≤ lam / ‖x k - x0‖ := div_nonneg hl (pos k).le
      have h2 : lam / ‖x k - x0‖ ≤ 1 := (div_le_one (pos k)).mpr hlt
      rw [e]
      exact ⟨hKc h0 (hx k).1 (by linarith) h1 (by ring), lik_mean hD p0 le_rfl (hx k).2 (by linarith) h1 (by ring)⟩
    obtain ⟨lam, h1, h2⟩ := (((ray δ δ0 fun lam hl => (on lam hl).1).eventually (gt_mem_nhds p0)).and (eventually_ge_atTop 0)).exists
    exact absurd (on lam h2).2 (not_le.mpr h1)
  have comp : IsCompact A := Metric.isCompact_of_isClosed_isBounded (clos c p0) bdd
  -- the highest value
  have hbdd : BddAbove (Lik H D '' A) := by
    by_contra hn
    have big : ∀ n : ℕ, ∃ x ∈ A, (n : ℝ) + 1 ≤ Lik H D x := fun n => by
      by_contra h
      push Not at h
      exact hn ⟨(n : ℝ) + 1, by rintro _ ⟨x, hx, rfl⟩; exact (h x hx).le⟩
    choose x hx hb using big
    obtain ⟨y, hy, φ, hφ, lim⟩ := comp.tendsto_subseq hx
    obtain ⟨N, hN⟩ := exists_nat_gt (Lik H D y)
    have := lik_closed hD (c := (N : ℝ) + 1) (by positivity) (lim.comp (tendsto_add_atTop_nat N)) fun n => by
      have : (N : ℝ) ≤ φ (n + N) := by exact_mod_cast (Nat.le_add_left N n).trans (hφ.id_le _)
      exact le_trans (by linarith) (hb (φ (n + N)))
    linarith
  have hx0A : x0 ∈ A := ⟨h0, le_rfl⟩
  set M := sSup (Lik H D '' A) with hM
  have cM : c ≤ M := le_csSup hbdd ⟨x0, hx0A, rfl⟩
  have near : ∀ n : ℕ, ∃ x ∈ A, M - c / 2 / (n + 1) < Lik H D x := fun n => by
    obtain ⟨_, ⟨x, hx, rfl⟩, h⟩ := exists_lt_of_lt_csSup (⟨_, x0, hx0A, rfl⟩ : (Lik H D '' A).Nonempty) (sub_lt_self M (by positivity : 0 < c / 2 / ((n : ℝ) + 1)))
    exact ⟨x, hx, h⟩
  choose x hx hb using near
  obtain ⟨y, hy, φ, hφ, lim⟩ := comp.tendsto_subseq hx
  have top : M ≤ Lik H D y := by
    refine le_of_forall_pos_lt_add fun ε hε => ?_
    obtain ⟨N, hN⟩ := exists_nat_gt (c / 2 / ε)
    have hN1 : c / 2 / ((N : ℝ) + 1) < ε := by rw [div_lt_iff₀ (by positivity)]; rw [div_lt_iff₀ hε] at hN; nlinarith
    have small : c / 2 / ((N : ℝ) + 1) ≤ c / 2 := div_le_self (by positivity) (by have : (0 : ℝ) ≤ N := Nat.cast_nonneg N; linarith)
    have := lik_closed hD (c := M - c / 2 / ((N : ℝ) + 1)) (by linarith) (lim.comp (tendsto_add_atTop_nat N)) fun n => by
      have h1 : (N : ℝ) ≤ φ (n + N) := by exact_mod_cast (Nat.le_add_left N n).trans (hφ.id_le _)
      refine le_trans ?_ (hb (φ (n + N))).le
      have : c / 2 / (((φ (n + N) : ℕ) : ℝ) + 1) ≤ c / 2 / ((N : ℝ) + 1) := by gcongr
      linarith
    linarith
  refine ⟨y, hy.1, fun z hz => ?_⟩
  by_cases h : c ≤ Lik H D z
  · exact (le_csSup hbdd ⟨z, ⟨hz, h⟩, rfl⟩).trans top
  · exact ((not_le.mp h).le.trans cM).trans top

/-! ## Slopes -/

/-- The slope at `t` in the direction `δ`. -/
noncomputable def slopeAt (H : Haz κ) (D : Watched) (t δ : κ → ℝ) : ℝ := rise H D δ - ∫ u in Ioi (0 : ℝ), load H D t u * dot H δ u

/-- **The likelihood is below what its slopes at `t` promise**, and strictly unless the hazard is the same. -/
lemma lik_tangent (hD : D.Good) {t δ : κ → ℝ} (ht : Finite' H D t) (hi : IntegrableOn (fun u => load H D t u * dot H δ u) (Ioi 0)) (hf : Finite' H D (t + δ))
    (ne : ∃ a b, a < b ∧ Ioo a b ⊆ Ioi 0 ∧ ∀ u ∈ Ioo a b, 0 < D.W u ∧ dot H δ u ≠ 0) : logLik H D (t + δ) < logLik H D t + slopeAt H D t δ := by
  have e : ∀ u, load H D (t + δ) u - load H D t u - load H D t u * dot H δ u = load H D t u * (exp (dot H δ u) - 1 - dot H δ u) := fun u => by
    unfold load; rw [v_add, exp_add]; ring
  have nn : ∀ u, 0 ≤ load H D (t + δ) u - load H D t u - load H D t u * dot H δ u := fun u => by
    rw [e]; exact mul_nonneg (load_nonneg hD t u) (by linarith [add_one_le_exp (dot H δ u)])
  have int : IntegrableOn (fun u => load H D (t + δ) u - load H D t u - load H D t u * dot H δ u) (Ioi 0) := (hf.sub ht).sub hi
  have pos : 0 < ∫ u in Ioi (0 : ℝ), (load H D (t + δ) u - load H D t u - load H D t u * dot H δ u) := by
    rw [setIntegral_pos_iff_support_of_nonneg_ae (ae_of_all _ nn) int]
    obtain ⟨a, b, hab, hsub, h⟩ := ne
    have : Ioo a b ⊆ (Function.support fun u => load H D (t + δ) u - load H D t u - load H D t u * dot H δ u) ∩ Ioi 0 := fun u hu => by
      refine ⟨?_, hsub hu⟩
      rw [Function.mem_support, e]
      have h1 : 0 < load H D t u := mul_pos (h u hu).1 (exp_pos _)
      have h2 := add_one_lt_exp (h u hu).2
      exact (mul_pos h1 (by linarith)).ne'
    refine lt_of_lt_of_le ?_ (measure_mono this)
    rw [Real.volume_Ioo]; exact ENNReal.ofReal_pos.mpr (by linarith)
  have s1 : ∫ u in Ioi (0 : ℝ), (load H D (t + δ) u - load H D t u - load H D t u * dot H δ u) = (∫ u in Ioi (0 : ℝ), (load H D (t + δ) u - load H D t u)) - ∫ u in Ioi (0 : ℝ), load H D t u * dot H δ u := integral_sub (hf.sub ht) hi
  rw [s1, integral_sub hf ht] at pos
  unfold logLik slopeAt; rw [gain_add]; linarith

lemma slopeAt_smul (t δ : κ → ℝ) (c : ℝ) : slopeAt H D t (c • δ) = c * slopeAt H D t δ := by
  unfold slopeAt; rw [rise_smul, mul_sub, ← integral_const_mul]; congr 2; funext u; rw [dot_smul]; ring

/-- **Strictly concave** between two points at which the hazard is not the same. -/
lemma logLik_strict (hD : D.Good) {x y : κ → ℝ} (hx : Finite' H D x) (hy : Finite' H D y) (ne : ∃ a b, a < b ∧ Ioo a b ⊆ Ioi 0 ∧ ∀ u ∈ Ioo a b, 0 < D.W u ∧ dot H (x - y) u ≠ 0) {s t : ℝ} (hs : 0 < s) (ht : 0 < t) (hst : s + t = 1) :
    s * logLik H D x + t * logLik H D y < logLik H D (s • x + t • y) := by
  set z := s • x + t • y with hz
  have fz := (fin_between hD hx hy hs.le ht.le hst).1
  have ex : x = z + t • (x - y) := by rw [hz, smul_sub]; nth_rewrite 1 [← one_smul ℝ x]; rw [← hst, add_smul]; abel
  have ey : y = z + (-s) • (x - y) := by rw [hz, smul_sub, neg_smul, neg_smul]; nth_rewrite 1 [← one_smul ℝ y]; rw [← hst, add_smul]; abel
  -- the slope at `z` is finite
  have hi : IntegrableOn (fun u => load H D z u * dot H (x - y) u) (Ioi 0) := by
    set c := min s t with hc
    have c0 : 0 < c := lt_min hs ht
    have f1 : Finite' H D (z + c • (x - y)) := by
      have e : z + c • (x - y) = (s + c) • x + (t - c) • y := by rw [hz, smul_sub, add_smul, sub_smul]; abel
      rw [e]; exact (fin_between hD hx hy (by linarith) (by linarith [min_le_right s t]) (by linarith)).1
    have f2 : Finite' H D (z + (-c) • (x - y)) := by
      have e : z + (-c) • (x - y) = (s - c) • x + (t + c) • y := by rw [hz, smul_sub, neg_smul, neg_smul, sub_smul, add_smul]; abel
      rw [e]; exact (fin_between hD hx hy (by linarith [min_le_left s t]) (by linarith) (by linarith)).1
    refine Integrable.mono' ((f1.add f2).const_mul c⁻¹) ((load_meas hD z).mul ((cont_dot _).aestronglyMeasurable measurableSet_Ioi)) (ae_of_all _ fun u => ?_)
    have e : ∀ c : ℝ, load H D (z + c • (x - y)) u = load H D z u * exp (c * dot H (x - y) u) := fun c => by unfold load; rw [v_add, dot_smul, exp_add]; ring
    rw [norm_mul, Real.norm_of_nonneg (load_nonneg hD z u), Real.norm_eq_abs]
    simp only [Pi.add_apply]
    rw [e, e, le_inv_mul_iff₀ c0]
    have hl := load_nonneg (H := H) hD z u
    have : c * |dot H (x - y) u| ≤ exp (c * dot H (x - y) u) + exp (-c * dot H (x - y) u) := by
      rcases abs_cases (dot H (x - y) u) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h]
      · linarith [add_one_le_exp (c * dot H (x - y) u), exp_pos (-c * dot H (x - y) u)]
      · linarith [add_one_le_exp (-c * dot H (x - y) u), exp_pos (c * dot H (x - y) u)]
    nlinarith
  have go : ∀ c : ℝ, c ≠ 0 → Finite' H D (z + c • (x - y)) → logLik H D (z + c • (x - y)) < logLik H D z + c * slopeAt H D z (x - y) := fun c hc hf => by
    rw [← slopeAt_smul]
    have hi' : IntegrableOn (fun u => load H D z u * dot H (c • (x - y)) u) (Ioi 0) := by
      have e : (fun u => load H D z u * dot H (c • (x - y)) u) = fun u => c * (load H D z u * dot H (x - y) u) := by funext u; rw [dot_smul]; ring
      rw [e]; exact hi.const_mul c
    refine lik_tangent hD fz hi' hf ?_
    obtain ⟨a, b, hab, hsub, h⟩ := ne
    exact ⟨a, b, hab, hsub, fun u hu => ⟨(h u hu).1, by rw [dot_smul]; exact mul_ne_zero hc (h u hu).2⟩⟩
  have h1 := go t ht.ne' (by rw [← ex]; exact hx)
  have h2 := go (-s) (neg_ne_zero.mpr hs.ne') (by rw [← ey]; exact hy)
  rw [← ex] at h1
  rw [← ey] at h2
  have h1 := mul_lt_mul_of_pos_left h1 hs
  have h2 := mul_lt_mul_of_pos_left h2 ht
  have e : s * logLik H D z + t * logLik H D z = logLik H D z := by rw [← add_mul, hst, one_mul]
  nlinarith

/-- **Where the slope is above 0 the likelihood rises.** -/
lemma lik_gain (hD : D.Good) {t δ : κ → ℝ} (ht : Finite' H D t) {ε₀ : ℝ} (hε₀ : 0 < ε₀) (hb : IntegrableOn (fun u => load H D t u * (|dot H δ u| * max 1 (exp (ε₀ * dot H δ u)))) (Ioi 0)) (hs : 0 < slopeAt H D t δ) :
    ∀ᶠ ε in 𝓝[>] (0 : ℝ), Finite' H D (t + ε • δ) ∧ logLik H D t < logLik H D (t + ε • δ) := by
  have small : ∀ᶠ ε in 𝓝[>] (0 : ℝ), 0 < ε ∧ ε ≤ ε₀ := by filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (Iic_mem_nhds hε₀)] with ε h1 h2 using ⟨h1, h2⟩
  have e : ∀ ε u, load H D (t + ε • δ) u = load H D t u * exp (ε * dot H δ u) := fun ε u => by unfold load; rw [v_add, dot_smul, exp_add]; ring
  -- the slope of a chord of the exponential
  have chord : ∀ y ε : ℝ, 0 < ε → ε ≤ ε₀ → |(exp (ε * y) - 1) / ε| ≤ |y| * max 1 (exp (ε₀ * y)) := fun y ε h1 h2 => by
    rw [abs_div, abs_of_pos h1, div_le_iff₀ h1]
    rcases le_total 0 y with hy | hy
    · have h3 : 0 ≤ ε * y := mul_nonneg h1.le hy
      have h4 : exp (ε * y) - 1 ≤ ε * y * exp (ε * y) := by
        have := add_one_le_exp (-(ε * y))
        have h5 := mul_le_mul_of_nonneg_right this (exp_pos (ε * y)).le
        rw [← exp_add, neg_add_cancel, exp_zero] at h5; linarith
      have h6 : exp (ε * y) ≤ max 1 (exp (ε₀ * y)) := le_max_of_le_right (exp_le_exp.mpr (mul_le_mul_of_nonneg_right h2 hy))
      rw [abs_of_nonneg (by linarith [one_le_exp h3]), abs_of_nonneg hy]
      calc exp (ε * y) - 1 ≤ ε * y * exp (ε * y) := h4
        _ ≤ ε * y * max 1 (exp (ε₀ * y)) := mul_le_mul_of_nonneg_left h6 h3
        _ = _ := by ring
    · have h3 : ε * y ≤ 0 := mul_nonpos_of_nonneg_of_nonpos h1.le hy
      rw [abs_of_nonpos (by linarith [exp_le_one_iff.mpr h3]), abs_of_nonpos hy]
      have := add_one_le_exp (ε * y)
      have h6 : 1 ≤ max 1 (exp (ε₀ * y)) := le_max_left _ _
      nlinarith [mul_nonneg (neg_nonneg.mpr h3) (sub_nonneg.mpr h6)]
  have hfin : ∀ ε, 0 < ε → ε ≤ ε₀ → Finite' H D (t + ε • δ) := fun ε h1 h2 => by
    refine Integrable.mono' (Integrable.add ht (hb.const_mul ε)) (load_meas hD _) (ae_of_all _ fun u => ?_)
    rw [Real.norm_of_nonneg (load_nonneg hD _ u), e]
    have := chord (dot H δ u) ε h1 h2
    rw [abs_div, abs_of_pos h1, div_le_iff₀ h1] at this
    have h3 : exp (ε * dot H δ u) - 1 ≤ |dot H δ u| * max 1 (exp (ε₀ * dot H δ u)) * ε := (le_abs_self _).trans this
    have := mul_le_mul_of_nonneg_left h3 (load_nonneg (H := H) hD t u)
    simp only [Pi.add_apply]; linarith
  have lim : Tendsto (fun ε => ∫ u in Ioi (0 : ℝ), load H D t u * ((exp (ε * dot H δ u) - 1) / ε)) (𝓝[>] 0) (𝓝 (∫ u in Ioi (0 : ℝ), load H D t u * dot H δ u)) := by
    refine tendsto_integral_filter_of_dominated_convergence _ ?_ ?_ hb (ae_of_all _ fun u => ?_)
    · refine Eventually.of_forall fun ε => (load_meas hD t).mul ?_
      exact (((continuousOn_const.mul (cont_dot δ)).rexp.sub continuousOn_const).div_const ε).aestronglyMeasurable measurableSet_Ioi
    · filter_upwards [small] with ε hε
      refine ae_of_all _ fun u => ?_
      rw [norm_mul, Real.norm_of_nonneg (load_nonneg hD t u), Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_left (chord _ ε hε.1 hε.2) (load_nonneg hD t u)
    · have h1 : HasDerivAt (fun ε : ℝ => exp (ε * dot H δ u)) (dot H δ u) 0 := by
        have := ((hasDerivAt_id (0 : ℝ)).mul_const (dot H δ u)).exp
        simpa using this
      have := (hasDerivAt_iff_tendsto_slope.mp h1).mono_left (nhdsWithin_mono 0 fun z (hz : z ∈ Ioi (0 : ℝ)) => (ne_of_gt hz : z ≠ 0))
      refine (this.congr fun ε => ?_).const_mul _
      rw [slope_def_field, zero_mul, exp_zero, sub_zero]
  have lim2 : Tendsto (fun ε => rise H D δ - ∫ u in Ioi (0 : ℝ), load H D t u * ((exp (ε * dot H δ u) - 1) / ε)) (𝓝[>] 0) (𝓝 (slopeAt H D t δ)) := lim.const_sub _
  filter_upwards [small, lim2.eventually (lt_mem_nhds hs)] with ε hε h
  have hf := hfin ε hε.1 hε.2
  refine ⟨hf, ?_⟩
  have e2 : ∫ u in Ioi (0 : ℝ), load H D t u * ((exp (ε * dot H δ u) - 1) / ε) = ((∫ u in Ioi (0 : ℝ), load H D (t + ε • δ) u) - ∫ u in Ioi (0 : ℝ), load H D t u) / ε := by
    rw [← integral_sub hf ht, ← integral_div]
    congr 1; funext u; rw [e]; ring
  rw [e2, sub_pos, div_lt_iff₀ hε.1] at h
  unfold logLik; rw [gain_add, rise_smul]; linarith

end Surpyval.PromotionHazard
