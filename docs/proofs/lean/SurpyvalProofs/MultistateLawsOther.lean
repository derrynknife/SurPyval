import SurpyvalProofs.MultistateLawsFamilies
import SurpyvalProofs.FirstPageMembers

/-!
# Causes with a law each, and windows: other families that gather at an age

Theorems 20 (parts 1 and 2) and 26 of `docs/proofs/multistate.rst` ask of the family of the cause that runs off only that it has laws that gather at any age
of the support, with a density there that grows without end (`Peaks`). The families of a location and a slope have (`scale_peaks`), and so have those that hold
one of them. Here: the Gamma, the Generalized Gamma, the Generalized F, the exponentiated Weibull and the Birnbaum-Saunders.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies FirstPageLooked

lemma Peaks.mono {s : EReal} {G G' : Set (ℝ → ℝ)} {τ : ℝ} (h : Peaks s G τ) (hG : G ⊆ G') : Peaks s G' τ := by
  obtain ⟨g, c, h1, h2, h3⟩ := h
  exact ⟨g, c, h1, fun i => ⟨hG (h2 i).1, (h2 i).2⟩, h3⟩

/-- A law of the line from a density that is log-concave. -/
noncomputable def lawOf {F g ψ : ℝ → ℝ} (h : GeneralLogConcave.LogConcaveLaw F g ψ) (hs : StrictAnti ψ) : Law where
  h z := log (g z)
  h' := ψ
  F := F
  slope z := ((h.slope z).log (h.pos z).ne').congr_deriv (mul_div_cancel_left₀ _ (h.pos z).ne')
  falls := hs
  dens z := by rw [exp_log (h.pos z)]; exact h.density z
  bot := h.low
  top := h.high

/-! ## Laws of slope 1 with ever higher densities -/

/-- At the median the density is at least half of what it is anywhere. -/
lemma median_dens (L : Law) {w : ℝ} (hw : L.F w = 1 / 2) (z : ℝ) : L.φ z ≤ 2 * L.φ w := by
  have hF := L.F_pos z
  have hS := sub_pos.mpr (L.F_lt_one z)
  have hφ := L.φ_pos z
  rcases le_total w z with h | h
  · have h1 := (falls_logF L).antitone h
    simp only [hw] at h1
    rw [div_le_iff₀ hF] at h1
    have h2 : L.φ w / (1 / 2) * L.F z ≤ L.φ w / (1 / 2) * 1 := mul_le_mul_of_nonneg_left (L.F_lt_one z).le (div_nonneg (L.φ_pos w).le (by norm_num))
    linarith
  · have h1 := (falls_logS L).antitone h
    simp only [hw] at h1
    rw [neg_le_neg_iff, div_le_iff₀ hS, show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num] at h1
    have h2 : L.φ w / (1 / 2) * (1 - L.F z) ≤ L.φ w / (1 / 2) * 1 :=
      mul_le_mul_of_nonneg_left (by linarith) (div_nonneg (L.φ_pos w).le (by norm_num))
    linarith

/-- If the densities of some laws of the family have no upper limit together, the family has laws that gather at any age of the support. -/
lemma peaks_of_laws {c : Clock} {G : Set (ℝ → ℝ)} (L : ℕ → Law) (hG : ∀ n a, scaleDens c (L n) a 1 ∈ G) {z : ℕ → ℝ}
    (hz : Tendsto (fun n => (L n).φ (z n)) atTop atTop) {τ : ℝ} (hτ : start c < (τ : EReal)) : Peaks (start c) G τ := by
  have hmed : ∀ n, ∃ w, (L n).F w = 1 / 2 := fun n => by
    obtain ⟨u, hu⟩ := ((L n).bot.eventually (gt_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))).exists
    obtain ⟨v, hv⟩ := ((L n).top.eventually (lt_mem_nhds (show (1 / 2 : ℝ) < 1 by norm_num))).exists
    exact mem_range_of_exists_le_of_exists_ge (L n).continuous_F ⟨u, hu.le⟩ ⟨v, hv.le⟩
  choose w hw using hmed
  have hinf : Tendsto (fun n => (L n).φ (w n)) atTop atTop :=
    tendsto_atTop_mono (fun n => (by linarith [median_dens (L n) (hw n) (z n)] : (L n).φ (z n) / 2 ≤ (L n).φ (w n))) (hz.atTop_div_const (by norm_num))
  have hl : ∀ n, Life (start c) (scaleDens c (L n) (w n - c.at τ) 1) := fun n => scale_life one_pos
  have hS : ∀ n (t : ℝ), start c < (t : EReal) → surv (scaleDens c (L n) (w n - c.at τ) 1) t = 1 - (L n).F (w n + (c.at t - c.at τ)) := fun n t ht => by
    rw [scale_surv one_pos ht]; congr 2; ring
  have small : ∀ d > 0, Tendsto (fun n => 1 / 2 * exp (-(2 * (L n).φ (w n) * d))) atTop (𝓝 0) := fun d hd => by
    have := (tendsto_exp_neg_atTop_nhds_zero.comp ((hinf.const_mul_atTop (show (0 : ℝ) < 2 by norm_num)).atTop_mul_const hd)).const_mul (1 / 2 : ℝ)
    simpa using this
  refine ⟨fun n => scaleDens c (L n) (w n - c.at τ) 1, 1 / 2, by norm_num, fun n => ⟨hG n _, hl n, ?_, ?_⟩, ?_, ?_, ?_⟩
  · rw [hS n τ hτ, sub_self, add_zero, hw n]; norm_num
  · rw [hS n τ hτ, sub_self, add_zero, hw n]
  · have e : ∀ n, scaleDens c (L n) (w n - c.at τ) 1 τ = (L n).φ (w n) * pace c τ := fun n => by
      rw [scaleDens_eq hτ, one_mul, one_mul]; congr 2; ring
    simp only [e]
    exact hinf.atTop_mul_const (pace_pos hτ)
  · intro t ht
    rcases le_or_gt t (start c) with h | h
    · simp only [fun n => (hl n).surv_start h]; exact tendsto_const_nhds
    · lift t to ℝ using ⟨ne_top_of_lt ht, ne_bot_of_gt h⟩
      have hd : 0 < c.at τ - c.at t := sub_pos.mpr (at_strict h (EReal.coe_lt_coe_iff.mp ht))
      have hF : Tendsto (fun n => (L n).F (w n + (c.at t - c.at τ))) atTop (𝓝 0) := by
        refine squeeze_zero (fun n => ((L n).F_pos _).le) (fun n => ?_) (small _ hd)
        have h1 := below_tangent (hasDeriv_logF (L n)) (falls_logF (L n)) (show w n + (c.at t - c.at τ) ≠ w n by intro h; linarith)
        rw [hw n] at h1
        have h2 := (log_lt_iff_lt_exp ((L n).F_pos _)).mp h1
        refine h2.le.trans (le_of_eq ?_)
        rw [exp_add, exp_log (by norm_num)]; congr 2; ring
      simp only [fun n => hS n t h]
      simpa using hF.const_sub 1
  · intro t ht
    induction t with
    | bot => exact absurd ht not_lt_bot
    | top => simp only [fun n => (hl n).surv_top]; exact tendsto_const_nhds
    | coe t =>
      have hd : 0 < c.at t - c.at τ := sub_pos.mpr (at_strict hτ (EReal.coe_lt_coe_iff.mp ht))
      simp only [fun n => hS n t (hτ.trans ht)]
      refine squeeze_zero (fun n => (sub_pos.mpr ((L n).F_lt_one _)).le) (fun n => ?_) (small _ hd)
      have h1 := below_tangent (hasDeriv_logS (L n)) (falls_logS (L n)) (show w n + (c.at t - c.at τ) ≠ w n by intro h; linarith)
      rw [hw n] at h1
      have h2 := (log_lt_iff_lt_exp (sub_pos.mpr ((L n).F_lt_one _))).mp h1
      refine h2.le.trans (le_of_eq ?_)
      rw [show (1 : ℝ) - 1 / 2 = 1 / 2 by norm_num, exp_add, exp_log (by norm_num)]; congr 2; ring

/-! ## The Gamma and the Generalized Gamma -/

lemma gamma_slope_falls (k : ℝ) : StrictAnti fun z : ℝ => k - exp z := fun _ _ h => sub_lt_sub_left (exp_lt_exp.mpr h) k

/-- The law of the log of a Gamma of the shape `k` and the rate 1. -/
noncomputable def logGamma {k : ℝ} (hk : 0 < k) : Law := lawOf (GeneralLogConcave.log_gamma_law hk) (gamma_slope_falls k)

/-- The Gamma: any shape `k`, and any rate `e ^ a`. -/
def gammaFamily : Set (ℝ → ℝ) := {f | ∃ (k : ℝ) (hk : 0 < k) (a : ℝ), f = scaleDens .log (logGamma hk) a 1}

/-- Its density as it is mostly written, with the rate `e ^ a`. -/
lemma gamma_dens {k : ℝ} (hk : 0 < k) (a : ℝ) {x : ℝ} (hx : 0 < x) :
    scaleDens .log (logGamma hk) a 1 x = exp a ^ k * x ^ (k - 1) * exp (-(exp a * x)) / Gamma k := by
  have hG := Gamma_pos_of_pos hk
  rw [scaleDens_eq (c := .log) (EReal.coe_lt_coe_iff.mpr hx)]
  have e : (logGamma hk).φ (1 * log x + a) = exp (k * (log x + a) - exp (log x + a)) / Gamma k := by
    show exp (log (exp (k * (1 * log x + a) - exp (1 * log x + a)) / Gamma k)) = _
    rw [exp_log (div_pos (exp_pos _) hG), one_mul]
  simp only [Clock.at, pace]
  rw [e, one_mul, rpow_sub_one hx.ne', ← exp_mul, rpow_def_of_pos hx, exp_sub, exp_neg, exp_add (log x) a, exp_log hx,
    show k * (log x + a) = a * k + log x * k by ring, exp_add, mul_comm x (exp a)]
  field_simp

/-- **The Gamma gathers**: for part 1 and 2 of Theorem 20 and for Theorem 26 of multistate.rst. -/
theorem gamma_peaks {τ : ℝ} (hτ : 0 < τ) : Peaks (start .log) gammaFamily τ := by
  have hk : ∀ n : ℕ, (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := fun n => Nat.cast_pos.mpr n.succ_pos
  refine peaks_of_laws (c := .log) (G := gammaFamily) (fun n => logGamma (hk n)) (fun n a => ⟨_, hk n, a, rfl⟩) (z := fun n => log ((n + 1 : ℕ) : ℝ)) ?_ (EReal.coe_lt_coe_iff.mpr hτ)
  -- the density at the log of the shape, by Stirling's formula
  have e : ∀ n : ℕ, (logGamma (hk n)).φ (log ((n + 1 : ℕ) : ℝ)) = √(2 * ((n + 1 : ℕ) : ℝ)) / 2 / Stirling.stirlingSeq (n + 1) := fun n => by
    set k : ℝ := ((n + 1 : ℕ) : ℝ) with hkn
    have hk0 : 0 < k := hk n
    have hG := Gamma_pos_of_pos hk0
    have e1 : (logGamma (hk n)).φ (log k) = exp (k * log k - k) / Gamma k := by
      show exp (log (exp (k * log k - exp (log k)) / Gamma k)) = _
      rw [exp_log (div_pos (exp_pos _) hG), exp_log hk0]
    have e2 : Gamma k = ((n + 1).factorial : ℝ) / k := by
      have h1 := Gamma_nat_eq_factorial n
      have h2 : ((n + 1).factorial : ℝ) = k * n.factorial := by rw [Nat.factorial_succ, Nat.cast_mul]
      rw [h2, mul_div_cancel_left₀ _ hk0.ne', ← h1, hkn]; push_cast; rfl
    have e3 : exp (k * log k - k) = (k / exp 1) ^ (n + 1) := by
      rw [exp_sub, div_pow, mul_comm, ← rpow_def_of_pos hk0, hkn, rpow_natCast, ← exp_natCast_mul, mul_one]
    have hf : (0 : ℝ) < ((n + 1).factorial : ℝ) := Nat.cast_pos.mpr (Nat.factorial_pos _)
    have hs : 0 < √(2 * k) := sqrt_pos.mpr (by positivity)
    have hp : 0 < (k / exp 1) ^ (n + 1) := by positivity
    rw [e1, e2, e3, Stirling.stirlingSeq, ← hkn]
    have hsq : √(2 * k) * √(2 * k) = 2 * k := mul_self_sqrt (by positivity)
    field_simp
    rw [sq_sqrt (by positivity)]
  simp only [e]
  have h1 : Tendsto (fun n : ℕ => √(2 * ((n + 1 : ℕ) : ℝ)) / 2) atTop atTop :=
    ((tendsto_sqrt_atTop.comp ((tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)).const_mul_atTop (show (0 : ℝ) < 2 by norm_num)))).atTop_div_const
      (by norm_num)
  have h2 := (Stirling.tendsto_stirlingSeq_sqrt_pi.comp (tendsto_add_atTop_nat 1)).inv₀ (sqrt_pos.mpr pi_pos).ne'
  exact (h1.atTop_mul_pos (inv_pos.mpr (sqrt_pos.mpr pi_pos)) h2).congr fun n => (div_eq_mul_inv _ _).symm

lemma gamma_life : ∀ f ∈ gammaFamily, Life (start .log) f := by rintro _ ⟨k, hk, a, rfl⟩; exact scale_life one_pos

/-- The Generalized Gamma: of which some power is a Gamma. -/
def genGammaFamily : Set (ℝ → ℝ) := {f | ∃ (k : ℝ) (hk : 0 < k) (a b : ℝ), 0 < b ∧ f = scaleDens .log (logGamma hk) a b}

lemma genGamma_life : ∀ f ∈ genGammaFamily, Life (start .log) f := by rintro _ ⟨k, hk, a, b, hb, rfl⟩; exact scale_life hb

/-- **The Generalized Gamma gathers**. -/
theorem genGamma_peaks {τ : ℝ} (hτ : 0 < τ) : Peaks (start .log) genGammaFamily τ :=
  (gamma_peaks hτ).mono fun _ ⟨k, hk, a, h⟩ => ⟨k, hk, a, 1, one_pos, h⟩

/-! ## The Generalized F -/

lemma exp_neg_abs_integrable {m : ℝ} (hm : 0 < m) : Integrable fun z : ℝ => exp (-(m * |z|)) := by
  have h1 : IntegrableOn (fun z : ℝ => exp (-(m * |z|))) (Ioi 0) := by
    refine (exp_neg_integrableOn_Ioi 0 hm).congr_fun (fun z hz => ?_) measurableSet_Ioi
    simp only; rw [abs_of_pos hz, neg_mul]
  have h4 : IntegrableOn (fun z : ℝ => exp (-(m * |z|))) (Iic 0) := by
    refine (integrableOn_exp_mul_Iic hm 0).congr_fun (fun z hz => ?_) measurableSet_Iic
    simp only; rw [abs_of_nonpos hz]; congr 1; ring
  rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]
  exact h4.union h1

/-- The density of the log of an F, but for a number that makes it add to 1. -/
noncomputable def rawF (p q z : ℝ) : ℝ := exp (p * z - (p + q) * log (1 + exp z))

lemma rawF_le {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (z : ℝ) : rawF p q z ≤ exp (-(min p q * |z|)) := by
  refine exp_le_exp.mpr ?_
  have h0 : 0 ≤ log (1 + exp z) := log_nonneg (by linarith [exp_pos z])
  have h1 : z ≤ log (1 + exp z) := by
    conv_lhs => rw [← log_exp z]
    exact log_le_log (exp_pos z) (by linarith)
  rcases abs_cases z with ⟨h, h'⟩ | ⟨h, h'⟩ <;> rw [h]
  · nlinarith [min_le_right p q, mul_le_mul_of_nonneg_left h1 (add_pos hp hq).le, mul_le_mul_of_nonneg_right (min_le_right p q) h']
  · nlinarith [mul_nonneg (add_pos hp hq).le h0, mul_le_mul_of_nonneg_right (min_le_left p q) (by linarith : (0 : ℝ) ≤ -z)]

lemma rawF_slope (p q z : ℝ) : HasDerivAt (rawF p q) (rawF p q z * (p - (p + q) * (exp z / (1 + exp z)))) z := by
  have h1 : HasDerivAt (fun z => log (1 + exp z)) (exp z / (1 + exp z)) z := ((hasDerivAt_exp z).const_add 1).log (by positivity)
  have h2 : HasDerivAt (fun z : ℝ => p * z) p z := by simpa using (hasDerivAt_id z).const_mul p
  exact (h2.sub (h1.const_mul (p + q))).exp

lemma rawF_integrable {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : Integrable (rawF p q) := by
  refine (exp_neg_abs_integrable (lt_min hp hq)).mono'
    (continuous_iff_continuousAt.mpr fun z => (rawF_slope p q z).continuousAt).aestronglyMeasurable (ae_of_all _ fun z => ?_)
  rw [Real.norm_eq_abs, abs_of_pos (show 0 < rawF p q z from exp_pos _)]; exact rawF_le hp hq z

lemma rawF_total {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : 0 < ∫ z, rawF p q z :=
  integral_pos_of_integrable_nonneg_ne_zero (continuous_iff_continuousAt.mpr fun z => (rawF_slope p q z).continuousAt) (rawF_integrable hp hq)
    (fun _ => (exp_pos _).le) (x := 0) (exp_pos _).ne'

lemma F_slope_falls {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : StrictAnti fun z : ℝ => p - (p + q) * (exp z / (1 + exp z)) := fun x y h => by
  have : exp x / (1 + exp x) < exp y / (1 + exp y) := by
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    nlinarith [exp_lt_exp.mpr h]
  exact sub_lt_sub_left (mul_lt_mul_of_pos_left this (add_pos hp hq)) p

/-- The law of the log of an F of the degrees `2 p` and `2 q`, but for a shift. -/
noncomputable def logF {p q : ℝ} (hp : 0 < p) (hq : 0 < q) : Law :=
  lawOf (g := fun z => rawF p q z / ∫ z, rawF p q z) (GeneralLogConcave.LogConcaveLaw.of_density
    (fun z => ((rawF_slope p q z).div_const _).congr_deriv (by ring)) (fun _ => div_pos (exp_pos _) (rawF_total hp hq)) (F_slope_falls hp hq).antitone
    ((rawF_integrable hp hq).div_const _) (by rw [integral_div]; exact div_self (rawF_total hp hq).ne')) (F_slope_falls hp hq)

/-- The Generalized F: of which some power, times a number, is an F. -/
def genFFamily : Set (ℝ → ℝ) := {f | ∃ (p q : ℝ) (hp : 0 < p) (hq : 0 < q) (a b : ℝ), 0 < b ∧ f = scaleDens .log (logF hp hq) a b}

lemma genF_life : ∀ f ∈ genFFamily, Life (start .log) f := by rintro _ ⟨p, q, hp, hq, a, b, hb, rfl⟩; exact scale_life hb

/-- **The Generalized F gathers**: it holds the family of a location and a slope of each pair of degrees. -/
theorem genF_peaks {τ : ℝ} (hτ : 0 < τ) : Peaks (start .log) genFFamily τ :=
  (scale_peaks (c := .log) (L := logF one_pos one_pos) (EReal.coe_lt_coe_iff.mpr hτ)).mono fun _ ⟨a, b, hb, h⟩ => ⟨1, 1, one_pos, one_pos, a, b, hb, h⟩

/-! ## Laws after age 0 by their distribution function -/

lemma life_of_cdf {F f : ℝ → ℝ} (h0 : Tendsto F (𝓝[>] 0) (𝓝 0)) (hd : ∀ x, 0 < x → HasDerivAt F (f x) x) (hp : ∀ x, 0 < x → 0 < f x)
    (hz : ∀ x ≤ 0, f x = 0) (h1 : Tendsto F atTop (𝓝 1)) : Life (start .log) f ∧ ∀ x : ℝ, 0 < x → surv f x = 1 - F x := by
  classical
  have hn : ∀ x, 0 ≤ f x := fun x => (le_or_gt x 0).elim (fun h => (hz x h).ge) fun h => (hp x h).le
  set g : ℝ → ℝ := fun x => if 0 < x then F x else 0
  have hg : ∀ x ∈ Ioi (0 : ℝ), HasDerivAt g (f x) x := fun x hx => by
    refine (hd x hx).congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds (show (0 : ℝ) < x from hx)] with y hy
    simp [g, hy]
  have hc : ContinuousWithinAt g (Ici 0) 0 := by
    have h2 : g 0 = 0 := by simp [g]
    rw [← insert_Ioi, continuousWithinAt_insert_self, ContinuousWithinAt, h2]
    refine h0.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with y hy
    simp [g, show 0 < y from hy]
  have ht : Tendsto g atTop (𝓝 1) := by
    refine h1.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with y hy
    simp [g, hy]
  have hz' : ∀ x ∉ Ioi (0 : ℝ), f x = 0 := fun x hx => hz x (not_lt.mp hx)
  have i := integrableOn_Ioi_deriv_of_nonneg hc hg (fun y _ => hn y) ht
  have e := integral_Ioi_of_hasDerivAt_of_nonneg hc hg (fun y _ => hn y) ht
  refine ⟨⟨(integrableOn_iff_integrable_of_support_subset fun x hx => by_contra fun h => hx (hz' x h)).mp i, ?_,
    fun x hx => hp x (EReal.coe_lt_coe_iff.mp hx), fun x hx => hz x (EReal.coe_le_coe_iff.mp hx), EReal.coe_lt_top 0⟩, fun x hx => ?_⟩
  · rw [← setIntegral_eq_integral_of_forall_compl_eq_zero hz', e]; simp [g]
  · simp only [surv, late_coe]
    exact integral_Ioi_of_hasDerivAt_of_nonneg' (fun y hy => hd y (lt_of_lt_of_le hx hy)) (fun y _ => hn y) h1

/-! ## The exponentiated Weibull -/

/-- The density of the distribution function `F(b y + a) ^ m`. -/
noncomputable def powDens (L : Law) (a b m : ℝ) (x : ℝ) : ℝ := m * L.F (b * log x + a) ^ (m - 1) * scaleDens .log L a b x

/-- The exponentiated Weibull: the distribution function of a Weibull to a power `m > 0`. -/
def expoWeibullFamily : Set (ℝ → ℝ) := {f | ∃ a b m : ℝ, 0 < b ∧ 0 < m ∧ f = powDens FirstPageMembers.smallest a b m}

lemma expoWeibull_life : ∀ f ∈ expoWeibullFamily, Life (start .log) f := by
  rintro _ ⟨a, b, m, hb, hm, rfl⟩
  set L := FirstPageMembers.smallest
  have hs : ∀ {x : ℝ}, 0 < x → start .log < (x : EReal) := fun h => EReal.coe_lt_coe_iff.mpr h
  refine (life_of_cdf (F := fun x => L.F (b * log x + a) ^ m) ?_ (fun x hx => ?_) (fun x hx => ?_) (fun x hx => ?_) ?_).1
  · have h1 : Tendsto (fun x => L.F (b * log x + a)) (𝓝[>] 0) (𝓝 0) :=
      L.bot.comp (tendsto_atBot_add_const_right _ _ (tendsto_log_nhdsGT_zero.const_mul_atBot hb))
    have := h1.rpow_const (p := m) (Or.inr hm.le)
    rwa [zero_rpow hm.ne'] at this
  · exact ((dist_hasDerivAt (c := .log) (L := L) (a := a) (b := b) (hs hx)).rpow_const (p := m) (Or.inl (L.F_pos _).ne')).congr_deriv (by
      unfold powDens; simp only [Clock.at]; ring)
  · exact mul_pos (mul_pos hm (rpow_pos_of_pos (L.F_pos _) _)) ((scale_life (c := .log) hb).pos x (hs hx))
  · unfold powDens; rw [(scale_life (c := .log) hb).zero x (EReal.coe_le_coe_iff.mpr hx), mul_zero]
  · have := (dist_atTop (c := .log) (L := L) (a := a) hb).rpow_const (p := m) (Or.inr hm.le)
    rwa [one_rpow] at this

/-- **The exponentiated Weibull gathers**: it holds the Weibulls. -/
theorem expoWeibull_peaks {τ : ℝ} (hτ : 0 < τ) : Peaks (start .log) expoWeibullFamily τ :=
  (scale_peaks (c := .log) (L := FirstPageMembers.smallest) (EReal.coe_lt_coe_iff.mpr hτ)).mono fun _ ⟨a, b, hb, h⟩ =>
    ⟨a, b, 1, hb, one_pos, by rw [h]; funext x; simp [powDens]⟩

/-! ## The Birnbaum-Saunders -/

/-- `√(x / β) - √(β / x)`, with `s = √β`. -/
noncomputable def bsAxis (s x : ℝ) : ℝ := √x / s - s / √x

noncomputable def bsPace (s x : ℝ) : ℝ := (1 / s + s / x) / (2 * √x)

lemma bsAxis_hasDerivAt {s x : ℝ} (hs : 0 < s) (hx : 0 < x) : HasDerivAt (bsAxis s) (bsPace s x) x := by
  have hr : 0 < √x := sqrt_pos.mpr hx
  have h1 := hasDerivAt_sqrt hx.ne'
  refine ((h1.div_const s).sub ((hasDerivAt_const x s).div h1 hr.ne')).congr_deriv ?_
  have h2 : √x ^ 2 = x := sq_sqrt hx.le
  unfold bsPace
  rw [h2]
  field_simp; ring

/-- The Birnbaum-Saunders of the shape `γ` and the scale `s ^ 2`: a Normal in `bsAxis s x / γ`. -/
noncomputable def bsDens (s γ : ℝ) (x : ℝ) : ℝ := by
  classical exact if 0 < x then FirstPageMembers.normal.φ (γ⁻¹ * bsAxis s x) * (γ⁻¹ * bsPace s x) else 0

def bsFamily : Set (ℝ → ℝ) := {f | ∃ s γ : ℝ, 0 < s ∧ 0 < γ ∧ f = bsDens s γ}

lemma bs_law {s γ : ℝ} (hs : 0 < s) (hγ : 0 < γ) :
    Life (start .log) (bsDens s γ) ∧ ∀ x : ℝ, 0 < x → surv (bsDens s γ) x = 1 - FirstPageMembers.normal.F (γ⁻¹ * bsAxis s x) := by
  have hg := inv_pos.mpr hγ
  have e : ∀ {x : ℝ}, 0 < x → bsDens s γ x = FirstPageMembers.normal.φ (γ⁻¹ * bsAxis s x) * (γ⁻¹ * bsPace s x) := fun hx => by simp [bsDens, hx]
  have hr0 : Tendsto (fun x : ℝ => √x) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have := (continuous_sqrt.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
      rwa [sqrt_zero] at this
    · filter_upwards [self_mem_nhdsWithin] with x hx using sqrt_pos.mpr hx
  refine life_of_cdf (F := fun x => FirstPageMembers.normal.F (γ⁻¹ * bsAxis s x)) ?_ (fun x hx => ?_) (fun x hx => ?_) (fun x hx => ?_) ?_
  · refine FirstPageMembers.normal.bot.comp (Tendsto.const_mul_atBot hg ?_)
    have h1 : Tendsto (fun x : ℝ => s / √x) (𝓝[>] 0) atTop := by
      simpa [div_eq_mul_inv] using (tendsto_inv_nhdsGT_zero.comp hr0).const_mul_atTop hs
    have h2 : Tendsto (fun x : ℝ => √x / s) (𝓝[>] 0) (𝓝 (0 / s)) := (hr0.mono_right nhdsWithin_le_nhds).div_const s
    exact h2.add_atBot (tendsto_neg_atTop_atBot.comp h1) |>.congr fun x => by simp [bsAxis, sub_eq_add_neg]
  · rw [e hx]
    exact (FirstPageMembers.normal.hasDeriv_F _).comp x ((bsAxis_hasDerivAt hs hx).const_mul _)
  · rw [e hx]
    have : 0 < bsPace s x := by unfold bsPace; have := sqrt_pos.mpr hx; positivity
    exact mul_pos (FirstPageMembers.normal.φ_pos _) (mul_pos hg this)
  · simp [bsDens, not_lt.mpr hx]
  · refine FirstPageMembers.normal.top.comp (Tendsto.const_mul_atTop hg ?_)
    have h1 : Tendsto (fun x : ℝ => s / √x) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_sqrt_atTop
    have h2 : Tendsto (fun x : ℝ => √x / s) atTop atTop := tendsto_sqrt_atTop.atTop_div_const hs
    exact (h2.atTop_add h1.neg).congr fun x => by simp [bsAxis, sub_eq_add_neg]

lemma bs_life : ∀ f ∈ bsFamily, Life (start .log) f := by rintro _ ⟨s, γ, hs, hγ, rfl⟩; exact (bs_law hs hγ).1

lemma bsAxis_strict {s x y : ℝ} (hs : 0 < s) (hx : 0 < x) (hxy : x < y) : bsAxis s x < bsAxis s y := by
  have h1 := sqrt_pos.mpr hx
  have h2 := sqrt_lt_sqrt hx.le hxy
  have h3 := div_lt_div_of_pos_right h2 hs
  have h4 := div_lt_div_of_pos_left hs h1 h2
  unfold bsAxis; linarith

/-- **The Birnbaum-Saunders gathers**: at its scale, as its shape goes to 0. -/
theorem bs_peaks {τ : ℝ} (hτ : 0 < τ) : Peaks (start .log) bsFamily τ := by
  set N := FirstPageMembers.normal
  have hs : 0 < √τ := sqrt_pos.mpr hτ
  have hγ : ∀ n : ℕ, (0 : ℝ) < ((n : ℝ) + 1)⁻¹ := fun n => by positivity
  have hF := N.F_pos 0
  have hF' := N.F_lt_one 0
  have hinf : Tendsto (fun i : ℕ => (i : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  have h0 : bsAxis (√τ) τ = 0 := by unfold bsAxis; exact sub_self _
  have hS : ∀ (n : ℕ) (x : ℝ), 0 < x → surv (bsDens (√τ) ((n : ℝ) + 1)⁻¹) x = 1 - N.F (((n : ℝ) + 1) * bsAxis (√τ) x) := fun n x hx => by
    rw [(bs_law hs (hγ n)).2 x hx, inv_inv]
  have hl := fun n => (bs_law hs (hγ n)).1
  refine ⟨fun n => bsDens (√τ) ((n : ℝ) + 1)⁻¹, min (N.F 0) (1 - N.F 0), lt_min hF (by linarith), fun n => ⟨⟨_, _, hs, hγ n, rfl⟩, hl n, ?_, ?_⟩, ?_, ?_, ?_⟩
  · rw [hS n τ hτ, h0, mul_zero]; exact min_le_right _ _
  · rw [hS n τ hτ, h0, mul_zero]; linarith [min_le_left (N.F 0) (1 - N.F 0)]
  · have e : ∀ n : ℕ, bsDens (√τ) ((n : ℝ) + 1)⁻¹ τ = ((n : ℝ) + 1) * (N.φ 0 * bsPace (√τ) τ) := fun n => by
      simp only [bsDens, hτ, ite_true, h0, mul_zero, inv_inv]; ring
    simp only [e]
    exact hinf.atTop_mul_const (mul_pos (N.φ_pos 0) (by unfold bsPace; positivity))
  · intro t ht
    rcases le_or_gt t (start .log) with h | h
    · simp only [fun n => (hl n).surv_start h]; exact tendsto_const_nhds
    · lift t to ℝ using ⟨ne_top_of_lt ht, ne_bot_of_gt h⟩
      have ht0 : 0 < t := EReal.coe_lt_coe_iff.mp h
      have h1 := bsAxis_strict hs ht0 (EReal.coe_lt_coe_iff.mp ht)
      rw [h0] at h1
      simp only [fun n => hS n t ht0]
      simpa using (N.bot.comp (hinf.atTop_mul_const_of_neg h1)).const_sub 1
  · intro t ht
    induction t with
    | bot => exact absurd ht not_lt_bot
    | top => simp only [fun n => (hl n).surv_top]; exact tendsto_const_nhds
    | coe t =>
      have ht' := EReal.coe_lt_coe_iff.mp ht
      have h1 := bsAxis_strict hs hτ ht'
      rw [h0] at h1
      simp only [fun n => hS n t (hτ.trans ht')]
      simpa using (N.top.comp (hinf.atTop_mul_const h1)).const_sub 1

/-! ## The theorems for any such family -/

section
variable {K : Type*} [Fintype K] [DecidableEq K] {st : K → EReal} {m : ℕ} {rows : Fin m → Row K} {𝒢 : K → Set (ℝ → ℝ)} {k : K}

/-- **Theorem 20, part 1** of multistate.rst for any family of `k` that gathers. -/
theorem gathering_none_one_age (hn : ∀ i, 0 < (rows i).n) (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) {τ : ℝ} (hG : Peaks (st k) (𝒢 k) τ) (hst : ∀ j, st j < τ)
    (hrow : ∀ i, AllowsAge k τ (rows i)) (hex : ∃ i, (rows i).seen = .at τ k) : ¬∃ f, Best rows (lawsOf 𝒢) f :=
  (laws_none_one_age hn (allows_of_family h𝒢 k) hG hst hrow hex).2

/-- **Theorem 20, part 2** of multistate.rst for any family of `k` that gathers at every age of its support. -/
theorem gathering_none_after_look [Nontrivial K] (hn : ∀ i, 0 < (rows i).n) (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f)
    (hG : ∀ τ : ℝ, st k < τ → Peaks (st k) (𝒢 k) τ) {τ₀ : EReal} {τ : ℝ} (hτ : τ₀ < τ) (hst : st k ≤ τ₀) (hrow : ∀ i, AfterLook k τ₀ τ (rows i))
    (hex : ∃ i l r, (rows i).seen = .within l r k) : ¬∃ f, Best rows (lawsOf 𝒢) f :=
  (laws_none_after_look hn (allows_of_family h𝒢 k) (gathers_of_peaks hG) hτ hst hrow hex).2

/-- **Theorem 26** of multistate.rst for any family of `k` that gathers at every age of its support. -/
theorem gathering_none_last_window (hn : ∀ i, 0 < (rows i).n) {j : K} (hjk : j ≠ k) (htwo : ∀ i, i = k ∨ i = j) (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f)
    (hG : ∀ τ : ℝ, st k < τ → Peaks (st k) (𝒢 k) τ) {l : EReal} {R : ℝ} (hlR : l < R) (hrow : ∀ i, LastWindow k l R (rows i))
    (hex : ∃ i l r, (rows i).seen = .within l r k) : ¬∃ f, Best rows (lawsOf 𝒢) f :=
  (laws_none_last_window hn hjk htwo (allows_of_family h𝒢 k) (gathers_of_peaks hG) hlR hrow hex).2

end

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.gamma_peaks
#print axioms Surpyval.MultistateLaws.genGamma_peaks
#print axioms Surpyval.MultistateLaws.genF_peaks
#print axioms Surpyval.MultistateLaws.expoWeibull_peaks
#print axioms Surpyval.MultistateLaws.bs_peaks
#print axioms Surpyval.MultistateLaws.gathering_none_one_age
#print axioms Surpyval.MultistateLaws.gathering_none_after_look
#print axioms Surpyval.MultistateLaws.gathering_none_last_window
