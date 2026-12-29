import SurpyvalProofs.PromotionWeibull
import SurpyvalProofs.LimitedShareGammaBeta

/-!
# PromotionTime: all failures at one age

Theorem 25 of `docs/proofs/counts.rst`: with `θ = 1` a running unit costs at most 1, and the density of `F₀` at the one age of the failures can be as large as one likes.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.PromotionOneAge

open PromotionRows PromotionWeibull LimitedShareFamilies LimitedShareFamiliesMore LimitedShareGather LimitedShareGammaBeta LimitedShareOwn

/-- A law on the ages above 0. -/
structure AgeLaw (f : ℝ → ℝ) : Prop where
  nonneg : ∀ u, 0 < u → 0 ≤ f u
  total : ∫ u in Ioi (0 : ℝ), f u = 1

lemma AgeLaw.chance {f : ℝ → ℝ} (h : AgeLaw f) (x : ℝ) : 0 ≤ chanceBy f x ∧ chanceBy f x ≤ 1 := by
  have hi : IntegrableOn f (Ioi 0) := by
    by_contra hn
    have := h.total
    rw [integral_undef hn] at this; exact zero_ne_one this
  have hsub : Ioc 0 x ⊆ Ioi 0 := fun u hu => hu.1
  unfold chanceBy
  refine ⟨setIntegral_nonneg measurableSet_Ioc fun u hu => h.nonneg u hu.1, ?_⟩
  rw [← h.total]
  exact setIntegral_mono_set hi ((ae_restrict_iff' measurableSet_Ioi).mpr (ae_of_all _ fun u hu => h.nonneg u hu)) (ae_of_all _ hsub)

variable {rows : List PRow}

/-- The rows: every failure is at the age `x₁`, some unit failed, and units are under watch from new or from later on. -/
def AtOneFailAge (rows : List PRow) (x1 : ℝ) : Prop := (∀ r ∈ rows, r.Legal) ∧ (∀ r ∈ rows, r.failed = true → r.x = x1) ∧ ∃ r ∈ rows, r.failed = true

lemma AtOneFailAge.pos {x1 : ℝ} (h : AtOneFailAge rows x1) : 0 < x1 := by
  obtain ⟨h1, h2, r, hr, hf⟩ := h
  rw [← h2 r hr hf]; have := h1 r hr; exact this.1.trans_lt this.2.1

/-- What Theorem 25 says: with the laws `F₀` of a family there is no upper limit. -/
def NoLimit {M : Type} (rows : List PRow) (S : Set M) (dens : M → ℝ → ℝ) : Prop := ∀ B : ℝ, ∃ θ m, 0 < θ ∧ m ∈ S ∧ B < promoLik rows θ (dens m)

/-- It is so if the density at the one age can be as large as one likes. -/
lemma no_limit_of_peaks {M : Type} {S : Set M} {dens : M → ℝ → ℝ} {x1 : ℝ} (h : AtOneFailAge rows x1) (high : ∀ B : ℝ, ∃ m ∈ S, AgeLaw (dens m) ∧ B ≤ dens m x1) : NoLimit rows S dens := by
  obtain ⟨h1, h2, h3⟩ := h
  intro B
  -- the weights
  set R := (rows.map fun r => if r.failed then r.n else 0).sum with hR
  set N := (rows.map fun r => r.n).sum with hN
  have R0 : 0 < R := by
    obtain ⟨r, hr, hf⟩ := h3
    have nn : ∀ y ∈ rows.map fun r => if r.failed then r.n else 0, 0 ≤ y := fun y hy => by
      obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hy
      split_ifs <;> [exact (h1 s hs).2.2.le; exact le_rfl]
    have := List.single_le_sum nn _ (List.mem_map_of_mem (f := fun r : PRow => if r.failed then r.n else 0) hr)
    simp only [hf, ite_true] at this
    exact (h1 r hr).2.2.trans_le this
  obtain ⟨m, hm, L, hd⟩ := high (exp ((B + N) / R + 1))
  have d0 : 0 < dens m x1 := (exp_pos _).trans_le hd
  have ld : (B + N) / R + 1 ≤ log (dens m x1) := (le_log_iff_exp_le d0).mpr hd
  refine ⟨1, m, one_pos, hm, ?_⟩
  have low : R * log (dens m x1) - N ≤ promoLik rows 1 (dens m) := by
    have e : R * log (dens m x1) - N = (rows.map fun r => r.n * ((if r.failed then log (dens m x1) else 0) - 1)).sum := by
      rw [hR, hN]; clear h1 h2 h3 hR hN R0 hd ld
      induction rows with
      | nil => simp
      | cons r rows ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; split_ifs <;> ring
    rw [e]; unfold promoLik
    refine List.sum_le_sum fun r hr => mul_le_mul_of_nonneg_left ?_ (h1 r hr).2.2.le
    obtain ⟨a1, a2⟩ := L.chance r.x
    obtain ⟨b1, b2⟩ := L.chance r.e
    simp only [one_mul]
    by_cases hf : r.failed = true
    · simp only [hf, ite_true]
      rw [h2 r hr hf] at a1 a2 ⊢
      rw [log_mul d0.ne' (exp_pos _).ne', log_exp, log_exp]; linarith
    · simp only [Bool.not_eq_true] at hf
      simp only [hf, Bool.false_eq_true, ite_false]
      rw [one_mul, log_exp, log_exp]; linarith
  have : B + N + R ≤ R * log (dens m x1) := by
    have := mul_le_mul_of_nonneg_left ld R0.le
    have e : R * ((B + N) / R + 1) = B + N + R := by field_simp
    linarith
  linarith

/-! ## The laws -/

lemma weib_law {alpha b : ℝ} (ha : 0 < alpha) (hb : 0 < b) : AgeLaw (weibDens alpha b) := by
  have nn : ∀ u, 0 < u → 0 ≤ weibDens alpha b u := fun u hu => by unfold weibDens; have := rpow_nonneg (div_pos hu ha).le (b - 1); positivity
  refine ⟨nn, total_of_chance (G := fun u => 1 - exp (-(u / alpha) ^ b)) (fun u hu => ?_) nn ?_ ?_⟩
  · have h1 : HasDerivAt (fun u : ℝ => u / alpha) (1 / alpha) u := (hasDerivAt_id u).div_const alpha
    have h2 := (((h1.rpow_const (p := b) (Or.inl (div_pos hu ha).ne')).fun_neg.exp).const_sub 1)
    refine h2.congr_deriv ?_; unfold weibDens; ring
  · have c : Continuous fun u : ℝ => 1 - exp (-(u / alpha) ^ b) := continuous_const.sub (((continuous_id.div_const alpha).rpow_const fun _ => Or.inr hb.le).neg.rexp)
    have := (c.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa [zero_rpow hb.ne'] using this
  · have t := tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_rpow_atTop hb).comp (tendsto_id.atTop_div_const ha))
    simpa using t.const_sub 1

/-- The Weibull at its own scale has the density `b / (e x₁)`. -/
lemma weib_peak {x1 : ℝ} (hx : 0 < x1) (B : ℝ) : ∃ b, 0 < b ∧ B ≤ weibDens x1 b x1 := by
  refine ⟨max 1 (B * x1 * exp 1), lt_max_of_lt_left one_pos, ?_⟩
  unfold weibDens
  rw [div_self hx.ne', one_rpow, one_rpow, mul_one, exp_neg, div_mul_eq_mul_div, le_div_iff₀ hx]
  have := le_max_right 1 (B * x1 * exp 1)
  rw [← div_eq_mul_inv, le_div_iff₀ (exp_pos _)]; linarith

/-- The parameters of a Weibull and the like: two numbers above 0. -/
def bothAbove : Set (ℝ × ℝ) := {m | 0 < m.1 ∧ 0 < m.2}

/-- The density of a LogLogistic. -/
noncomputable def logLogDens (alpha beta x : ℝ) : ℝ := beta / alpha * (x / alpha) ^ (beta - 1) / (1 + (x / alpha) ^ beta) ^ 2

lemma logLog_law {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) : AgeLaw (logLogDens alpha beta) := by
  have nn : ∀ u, 0 < u → 0 ≤ logLogDens alpha beta u := fun u hu => by unfold logLogDens; have := rpow_nonneg (div_pos hu ha).le (beta - 1); positivity
  refine ⟨nn, total_of_chance (G := fun u => 1 - 1 / (1 + (u / alpha) ^ beta)) (fun u hu => ?_) nn ?_ ?_⟩
  · have h1 : HasDerivAt (fun u : ℝ => u / alpha) (1 / alpha) u := (hasDerivAt_id u).div_const alpha
    have p : 0 < 1 + (u / alpha) ^ beta := by have := rpow_nonneg (div_pos hu ha).le beta; linarith
    have h2 := ((h1.rpow_const (p := beta) (Or.inl (div_pos hu ha).ne')).const_add 1).fun_inv p.ne'
    have h3 := h2.const_sub 1
    simp only [one_div]
    simp only [one_div] at h3
    refine h3.congr_deriv ?_; unfold logLogDens; field_simp
  · have c : ContinuousAt (fun u : ℝ => 1 - 1 / (1 + (u / alpha) ^ beta)) 0 := by
      have c1 : ContinuousAt (fun u : ℝ => (u / alpha) ^ beta) 0 := ((continuous_id.div_const alpha).rpow_const fun _ => Or.inr hb.le).continuousAt
      refine continuousAt_const.sub (continuousAt_const.div (continuousAt_const.add c1) ?_)
      change (1 : ℝ) + (0 / alpha) ^ beta ≠ 0
      rw [zero_div, zero_rpow hb.ne', add_zero]; exact one_ne_zero
    have := c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa [zero_rpow hb.ne'] using this
  · have t := (tendsto_atTop_add_const_left atTop 1 ((tendsto_rpow_atTop hb).comp (tendsto_id.atTop_div_const ha)))
    have := (tendsto_inv_atTop_zero.comp t).const_sub 1
    simpa [Function.comp_def, one_div] using this

/-- The density of a BirnbaumSaunders with the shape `alpha` and the scale `beta`. -/
noncomputable def bsDens (alpha beta x : ℝ) : ℝ := (x + beta) / (2 * alpha * √beta * x ^ (3 / 2 : ℝ)) * (bell ((x - beta) / (alpha * √(x * beta))) / allArea)

lemma bs_law {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) : AgeLaw (bsDens alpha beta) := by
  have hA := allArea_pos
  have sb := sqrt_pos.mpr hb
  have nn : ∀ u, 0 < u → 0 ≤ bsDens alpha beta u := fun u hu => by
    unfold bsDens; have := rpow_nonneg hu.le (3 / 2 : ℝ); have := bell_pos ((u - beta) / (alpha * √(u * beta))); positivity
  -- the place is `(√u / √β - √β / √u) / α`
  set z : ℝ → ℝ := fun u => (√u / √beta - √beta * (√u)⁻¹) / alpha with hz
  have ez : ∀ u, 0 < u → (u - beta) / (alpha * √(u * beta)) = z u := fun u hu => by
    have su := sqrt_pos.mpr hu
    have e1 := sq_sqrt hu.le
    have e2 := sq_sqrt hb.le
    rw [hz]; simp only; rw [sqrt_mul hu.le]
    field_simp
    rw [e1, e2]
  refine ⟨nn, total_of_chance (G := fun u => area (z u) / allArea) (fun u hu => ?_) nn ?_ ?_⟩
  · have su := sqrt_pos.mpr hu
    have ds := hasDerivAt_sqrt hu.ne'
    have dz : HasDerivAt z ((1 / (2 * √u) / √beta - √beta * (-(1 / (2 * √u)) / √u ^ 2)) / alpha) u := (((ds.div_const _).sub ((ds.fun_inv su.ne').const_mul _)).div_const alpha)
    refine (((hasDeriv_area (z u)).comp u dz).div_const allArea).congr_deriv ?_
    unfold bsDens; rw [ez u hu]
    have e1 := sq_sqrt hu.le
    have e2 := sq_sqrt hb.le
    have e3 : u ^ (3 / 2 : ℝ) = √u ^ 3 := by rw [sqrt_eq_rpow, ← rpow_natCast, ← rpow_mul hu.le]; norm_num
    have e4 : u + beta = √u ^ 2 + √beta ^ 2 := by rw [e1, e2]
    rw [e3, e4]
    field_simp
    ring
  · have low : Tendsto (fun x : ℝ => √x) (𝓝[>] 0) (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, eventually_nhdsWithin_of_forall fun x hx => sqrt_pos.mpr hx⟩
      have := (continuous_sqrt.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      rwa [sqrt_zero] at this
    have h1 := (low.mono_right nhdsWithin_le_nhds).div_const (√beta)
    have h2 := (tendsto_inv_nhdsGT_zero.comp low).const_mul_atTop sb
    have h3 := (h1.add_atBot (tendsto_neg_atTop_atBot.comp h2)).atBot_div_const ha
    have := (area_atBot.comp h3).div_const allArea
    rw [zero_div] at this
    exact this.congr fun u => by simp only [Function.comp, hz]; rfl
  · have h1 := tendsto_sqrt_atTop.atTop_div_const sb
    have h2 := (tendsto_inv_atTop_zero.comp tendsto_sqrt_atTop).const_mul (√beta)
    rw [mul_zero] at h2
    have h3 := (h1.atTop_add h2.neg).atTop_div_const ha
    have := (area_atTop.comp h3).div_const allArea
    rw [div_self hA.ne'] at this
    exact this.congr fun u => by simp only [Function.comp, hz]; rfl

/-- The density of a GeneralizedGamma `(mu, sigma, Q)`, `Q ≠ 0`. (At `Q = 0` it is a LogNormal.) -/
noncomputable def genGammaDens (mu sigma Q x : ℝ) : ℝ :=
  |Q| * (Q⁻¹ ^ 2) ^ (Q⁻¹ ^ 2) / (sigma * x * Gamma (Q⁻¹ ^ 2)) * exp (Q⁻¹ ^ 2 * (Q * ((log x - mu) / sigma) - exp (Q * ((log x - mu) / sigma))))

/-- The density of an ExpoWeibull `(alpha, beta, mu)`. -/
noncomputable def expoWeibDens (alpha beta mu x : ℝ) : ℝ := mu * (beta / alpha) * (x / alpha) ^ (beta - 1) * (1 - exp (-(x / alpha) ^ beta)) ^ (mu - 1) * exp (-(x / alpha) ^ beta)

lemma genGamma_weib {alpha b x : ℝ} (ha : 0 < alpha) (hb : 0 < b) (hx : 0 < x) : genGammaDens (log alpha) (1 / b) 1 x = weibDens alpha b x := by
  have e : exp ((log x - log alpha) / (1 / b)) = (x / alpha) ^ b := by rw [rpow_def_of_pos (div_pos hx ha), log_div hx.ne' ha.ne']; congr 1; field_simp
  unfold genGammaDens weibDens
  simp only [inv_one, one_pow, abs_one, one_rpow, one_mul, Gamma_one, mul_one]
  rw [sub_eq_add_neg, exp_add, e, rpow_sub_one (div_pos hx ha).ne']; field_simp

lemma expoWeib_weib (alpha b x : ℝ) : expoWeibDens alpha b 1 x = weibDens alpha b x := by
  unfold expoWeibDens weibDens; rw [sub_self, rpow_zero]; ring

/-! ## Theorem 25 -/

lemma ageLaw_congr {f g : ℝ → ℝ} (h : AgeLaw f) (e : ∀ u, 0 < u → g u = f u) : AgeLaw g :=
  ⟨fun u hu => by rw [e u hu]; exact h.nonneg u hu, by rw [← h.total]; exact setIntegral_congr_fun measurableSet_Ioi fun u hu => e u hu⟩

/-- **Theorem 25** of counts.rst. Let every failure be at the one age `x₁`, the units being watched from new or from later on. With `F₀` a Weibull, Gamma, LogNormal, InverseGaussian, LogLogistic, BirnbaumSaunders, GeneralizedGamma or ExpoWeibull, all its parameters free, the log-likelihood has no upper limit, so that there is no best answer. -/
theorem promotion_one_age {x1 : ℝ} (h : AtOneFailAge rows x1) :
    NoLimit rows bothAbove (fun m => weibDens m.1 m.2) ∧ NoLimit rows quarter (fun m : ℝ × ℝ => gammaPDFReal m.1 m.2) ∧ NoLimit rows LimitedShareFamilies.spread (fun m : ℝ × ℝ => logNormalDens m.1 m.2) ∧
      NoLimit rows quarter (fun m : ℝ × ℝ => invGaussDens m.1 m.2) ∧ NoLimit rows bothAbove (fun m => logLogDens m.1 m.2) ∧ NoLimit rows bothAbove (fun m => bsDens m.1 m.2) ∧
      NoLimit rows {m : ℝ × ℝ × ℝ | 0 < m.2.1 ∧ m.2.2 ≠ 0} (fun m => genGammaDens m.1 m.2.1 m.2.2) ∧ NoLimit rows {m : ℝ × ℝ × ℝ | 0 < m.1 ∧ 0 < m.2.1 ∧ 0 < m.2.2} (fun m => expoWeibDens m.1 m.2.1 m.2.2) := by
  have x0 := h.pos
  have hA := allArea_pos
  refine ⟨no_limit_of_peaks h fun B => ?_, no_limit_of_peaks h fun B => ?_, no_limit_of_peaks h fun B => ?_, no_limit_of_peaks h fun B => ?_, no_limit_of_peaks h fun B => ?_, no_limit_of_peaks h fun B => ?_, no_limit_of_peaks h fun B => ?_, no_limit_of_peaks h fun B => ?_⟩
  · obtain ⟨b, hb, hB⟩ := weib_peak x0 B
    exact ⟨(x1, b), ⟨x0, hb⟩, weib_law x0 hb, hB⟩
  · obtain ⟨m, hm, -, -, -, hB⟩ := gamma_gathers x1 x0 (1 / max 1 B) (by positivity)
    refine ⟨m, hm, ⟨fun u hu => (gammaPDFReal_pos hm.1 hm.2 hu).le, gamma_total hm.1 hm.2⟩, ?_⟩
    rw [one_div_one_div] at hB
    exact (le_max_right 1 B).trans hB
  · set s := 1 / (max 1 B * x1 * allArea) with hs
    have s0 : 0 < s := by positivity
    refine ⟨(log x1, s), s0, ⟨fun u hu => ?_, logNormal_total s0⟩, ?_⟩
    · unfold logNormalDens normalDens; have := bell_pos ((log u - log x1) / s); positivity
    · unfold logNormalDens normalDens
      have b0 : bell ((log x1 - log x1) / s) = 1 := by unfold bell; simp
      simp only; rw [b0]
      have : 1 / (s * allArea) / x1 = max 1 B := by rw [hs]; field_simp
      rw [this]; exact le_max_right 1 B
  · set l := 2 * π * x1 ^ 3 * (max 1 B) ^ 2 with hl
    have p := pi_pos
    have l0 : 0 < l := by positivity
    refine ⟨(x1, l), ⟨x0, l0⟩, ⟨fun u hu => by unfold invGaussDens; positivity, invGauss_total x0 l0⟩, ?_⟩
    unfold invGaussDens; simp only
    have e1 : l / (2 * π * x1 ^ 3) = (max 1 B) ^ 2 := by rw [hl]; field_simp
    rw [e1, sqrt_sq (by positivity), sub_self]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, zero_div, neg_zero, exp_zero, mul_one]
    exact le_max_right 1 B
  · set b := max 1 (4 * x1 * B) with hb
    have b0 : 0 < b := lt_max_of_lt_left one_pos
    refine ⟨(x1, b), ⟨x0, b0⟩, logLog_law x0 b0, ?_⟩
    unfold logLogDens; simp only
    rw [div_self x0.ne', one_rpow, one_rpow, mul_one, le_div_iff₀ (by norm_num), le_div_iff₀ x0]
    have := le_max_right 1 (4 * x1 * B)
    linarith
  · set s := 1 / (max 1 B * x1 * allArea) with hs
    have s0 : 0 < s := by positivity
    refine ⟨(s, x1), ⟨s0, x0⟩, bs_law s0 x0, ?_⟩
    unfold bsDens; simp only
    have b0 : bell ((x1 - x1) / (s * √(x1 * x1))) = 1 := by unfold bell; simp
    have e3 : √x1 * x1 ^ (3 / 2 : ℝ) = x1 ^ 2 := by rw [sqrt_eq_rpow, ← rpow_add x0, ← rpow_natCast]; norm_num
    rw [b0, show 2 * s * √x1 * x1 ^ (3 / 2 : ℝ) = 2 * s * (√x1 * x1 ^ (3 / 2 : ℝ)) by ring, e3]
    have : (x1 + x1) / (2 * s * x1 ^ 2) * (1 / allArea) = max 1 B := by rw [hs]; field_simp; ring
    rw [this]; exact le_max_right 1 B
  · obtain ⟨b, hb, hB⟩ := weib_peak x0 B
    refine ⟨(log x1, 1 / b, 1), ⟨by positivity, one_ne_zero⟩, ageLaw_congr (weib_law x0 hb) fun u hu => genGamma_weib x0 hb hu, ?_⟩
    simp only; rw [genGamma_weib x0 hb x0]; exact hB
  · obtain ⟨b, hb, hB⟩ := weib_peak x0 B
    refine ⟨(x1, b, 1), ⟨x0, hb, one_pos⟩, ageLaw_congr (weib_law x0 hb) fun u _ => expoWeib_weib _ _ u, ?_⟩
    simp only; rw [expoWeib_weib]; exact hB

end Surpyval.PromotionOneAge

#print axioms Surpyval.PromotionOneAge.promotion_one_age
