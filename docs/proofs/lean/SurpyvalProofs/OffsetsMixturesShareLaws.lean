import SurpyvalProofs.OffsetsMixturesCuredGamma
import SurpyvalProofs.OffsetsMixturesShare

/-!
# When the best share is 1: the Exponential, the Gamma and the LogNormal

Theorem 18 of `docs/proofs/offsets_mixtures.rst` in the likelihoods of Theorem 17 (`curedLik`, `curedGamma`). In (c) the covariates
only name groups: `x` of a row is 1 at its group and 0 elsewhere, so each group has a life of its own, and the shape is one for all.
-/

open Real Set Filter Topology Matrix MeasureTheory

namespace Surpyval.OffsetsMixturesShareLaws

set_option linter.unusedSectionVars false

open GeneralBest OffsetsMixturesCured OffsetsMixturesCuredGamma OffsetsMixturesShare FirstPageRows
open OffsetsMixturesHeld (stdLaw)
open OffsetsMixturesNoBest (allArea_pos)

/-! ## The three families in their natural numbers -/

/-- A distribution function `P` with the density `d`. -/
lemma of_cdf {P d : ℝ → ℝ} (hd : ∀ u, HasDerivAt P (d u) u) (h0 : ∀ u, 0 ≤ d u) (bot : Tendsto P atBot (𝓝 0)) (top : Tendsto P atTop (𝓝 1)) :
    Integrable d ∧ ∫ u, d u = 1 ∧ ∀ y, ∫ u in Iic y, d u = P y := by
  have h1 : IntegrableOn d (Ioi 0) := integrableOn_Ioi_deriv_of_nonneg' (fun u _ => hd u) (fun u _ => h0 u) top
  have h2 : IntegrableOn d (Iic 0) := by
    -- the mirror image
    have h3 : IntegrableOn (fun u => d (-u)) (Ioi 0) := by
      refine integrableOn_Ioi_deriv_of_nonneg' (g := fun u => -P (-u)) (fun u _ => ?_) (fun u _ => h0 _) (bot.comp tendsto_neg_atTop_atBot).neg
      exact ((hd (-u)).comp u (hasDerivAt_neg u)).neg.congr_deriv (by ring)
    have h4 := (Measure.measurePreserving_neg (volume : Measure ℝ)).integrableOn_comp_preimage (Homeomorph.neg ℝ).measurableEmbedding
      (f := fun u => d (-u)) (s := Ioi 0) |>.mpr h3
    rw [neg_preimage, neg_Ioi, neg_zero] at h4
    have h5 : IntegrableOn d (Iio 0) := h4.congr_fun (fun u _ => by simp) measurableSet_Iio
    exact h5.congr_set_ae Iio_ae_eq_Iic.symm
  have hi : Integrable d := by
    rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]; exact h2.union h1
  refine ⟨hi, by rw [integral_of_hasDerivAt_of_tendsto hd hi bot top, sub_zero], fun y => ?_⟩
  rw [integral_Iic_of_hasDerivAt_of_tendsto' (fun u _ => hd u) hi.integrableOn bot, sub_zero]

/-- `A` of the normal law in `η = (μ / σ², 1 / σ²)`. -/
noncomputable def normalA (η : ℝ × ℝ) : ℝ := η.1 ^ 2 / (2 * η.2) - 1 / 2 * log η.2 + log allArea

noncomputable def normalBy (η : ℝ × ℝ) (y : ℝ) : ℝ := (stdLaw .normal).F (√η.2 * y - η.1 / √η.2)

lemma normal_raw {η : ℝ × ℝ} (h : 0 < η.2) (u : ℝ) : raw (fun u => u ^ 2 / 2) (fun _ => 0) η u =
    √η.2 * (stdLaw .normal).φ (√η.2 * u - η.1 / √η.2) * exp (normalA η) := by
  have hs := sqrt_pos.mpr h
  have hsq := sq_sqrt h.le
  have hA := allArea_pos
  have e : (stdLaw .normal).φ (√η.2 * u - η.1 / √η.2) = bell (√η.2 * u - η.1 / √η.2) / allArea := OffsetsMixturesHeld.stdLaw_φ .normal _
  rw [e, bell, normalA, raw, exp_add _ (log allArea), exp_log hA]
  have e2 : √η.2 = exp (1 / 2 * log η.2) := by rw [mul_comm, exp_mul, exp_log h, ← sqrt_eq_rpow]
  have e3 : √η.2 * (exp (-(√η.2 * u - η.1 / √η.2) ^ 2 / 2) / allArea) * (exp (η.1 ^ 2 / (2 * η.2) - 1 / 2 * log η.2) * allArea) =
      exp (1 / 2 * log η.2) * exp (-(√η.2 * u - η.1 / √η.2) ^ 2 / 2) * exp (η.1 ^ 2 / (2 * η.2) - 1 / 2 * log η.2) := by rw [← e2]; field_simp
  rw [e3, ← exp_add, ← exp_add]; congr 1
  have e4 : (√η.2 * u - η.1 / √η.2) ^ 2 = η.2 * u ^ 2 - 2 * η.1 * u + η.1 ^ 2 / η.2 := by
    rw [sub_sq, mul_pow, div_pow, hsq]; field_simp
  rw [e4]; field_simp; ring

theorem normal_family : Family {η : ℝ × ℝ | 0 < η.2} (fun u => u ^ 2 / 2) (fun _ => 0) normalA normalBy := by
  have key : ∀ η : ℝ × ℝ, 0 < η.2 → Integrable (fun u => √η.2 * (stdLaw .normal).φ (√η.2 * u - η.1 / √η.2)) ∧
      ∫ u, √η.2 * (stdLaw .normal).φ (√η.2 * u - η.1 / √η.2) = 1 ∧
      ∀ y, ∫ u in Iic y, √η.2 * (stdLaw .normal).φ (√η.2 * u - η.1 / √η.2) = normalBy η y := by
    intro η h
    have hs := sqrt_pos.mpr h
    refine of_cdf (P := normalBy η) (fun u => ?_) (fun u => (mul_pos hs ((stdLaw .normal).φ_pos _)).le) ?_ ?_
    · have h1 : HasDerivAt (fun u : ℝ => √η.2 * u - η.1 / √η.2) √η.2 u := by simpa using ((hasDerivAt_id u).const_mul √η.2).sub_const (η.1 / √η.2)
      exact (((stdLaw .normal).hasDeriv_F _).comp u h1).congr_deriv (by ring)
    · exact (stdLaw .normal).bot.comp (tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atBot hs))
    · exact (stdLaw .normal).top.comp (tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop hs))
  refine ⟨isOpen_lt continuous_const continuous_snd, (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.snd ℝ ℝ ℝ), ?_, ?_, ?_, ?_⟩
  · intro η h
    exact ((key η h).1.mul_const (exp (normalA η))).congr (Eventually.of_forall fun u => (normal_raw h u).symm)
  · intro η h
    simp only [normal_raw h]
    rw [integral_mul_const, (key η h).2.1, one_mul]
  · intro η h y
    simp only [normal_raw h]
    rw [integral_mul_const, (key η h).2.2]
  · exact fun η _ y => ⟨(stdLaw .normal).F_pos _, (stdLaw .normal).F_lt_one _⟩

/-- `A` of the log of a Gamma in `η = (k, rate)`. -/
noncomputable def gammaA (η : ℝ × ℝ) : ℝ := log (Gamma η.1) - η.1 * log η.2

lemma gamma_raw {η : ℝ × ℝ} (h1 : 0 < η.1) (h2 : 0 < η.2) (u : ℝ) : raw exp (fun _ => 0) η u =
    exp (η.1 * (u + log η.2) - exp (u + log η.2)) / Gamma η.1 * exp (gammaA η) := by
  have hG := Gamma_pos_of_pos h1
  rw [gammaA, exp_sub (log _), exp_log hG, raw]
  have e : exp (u + log η.2) = η.2 * exp u := by rw [exp_add, exp_log h2]; ring
  have e2 : exp (η.1 * (u + log η.2) - exp (u + log η.2)) = exp (η.1 * u - η.2 * exp u) * exp (η.1 * log η.2) := by rw [e, ← exp_add]; congr 1; ring
  rw [e2, add_zero]; field_simp

theorem gamma_family : Family {η : ℝ × ℝ | 0 < η.1 ∧ 0 < η.2} exp (fun _ => 0) gammaA fun η y => gammaBy η.1 (y + log η.2) := by
  have key : ∀ η : ℝ × ℝ, 0 < η.1 → 0 < η.2 → Integrable (fun u => exp (η.1 * (u + log η.2) - exp (u + log η.2)) / Gamma η.1) ∧
      ∫ u, exp (η.1 * (u + log η.2) - exp (u + log η.2)) / Gamma η.1 = 1 ∧
      ∀ y, ∫ u in Iic y, exp (η.1 * (u + log η.2) - exp (u + log η.2)) / Gamma η.1 = gammaBy η.1 (y + log η.2) := by
    intro η h1 h2
    have hL := GeneralLogConcave.log_gamma_law h1
    refine of_cdf (P := fun y => gammaBy η.1 (y + log η.2)) (fun u => ?_) (fun u => (hL.pos _).le) ?_ ?_
    · have h3 : HasDerivAt (fun u : ℝ => u + log η.2) 1 u := (hasDerivAt_id u).add_const _
      refine ((hL.density (u + log η.2)).comp u h3).congr_deriv ?_
      rw [mul_one]
    · exact hL.low.comp (tendsto_atBot_add_const_right _ _ tendsto_id)
    · exact hL.high.comp (tendsto_atTop_add_const_right _ _ tendsto_id)
  have ho : IsOpen {η : ℝ × ℝ | 0 < η.1 ∧ 0 < η.2} := by
    have a : IsOpen {η : ℝ × ℝ | 0 < η.1} := isOpen_lt continuous_const continuous_fst
    have b : IsOpen {η : ℝ × ℝ | 0 < η.2} := isOpen_lt continuous_const continuous_snd
    exact a.inter b
  refine ⟨ho,
    ((convex_Ioi (0 : ℝ)).prod (convex_Ioi (0 : ℝ))), ?_, ?_, ?_, ?_⟩
  · intro η ⟨h1, h2⟩
    exact ((key η h1 h2).1.mul_const (exp (gammaA η))).congr (Eventually.of_forall fun u => (gamma_raw h1 h2 u).symm)
  · intro η ⟨h1, h2⟩
    simp only [gamma_raw h1 h2]
    rw [integral_mul_const, (key η h1 h2).2.1, one_mul]
  · intro η ⟨h1, h2⟩ y
    simp only [gamma_raw h1 h2]
    rw [integral_mul_const, (key η h1 h2).2.2]
  · exact fun η ⟨h1, _⟩ y => gammaBy_mem h1 _

/-! ## Rows whose covariates name a group -/

variable {d : ℕ} {ι : Type*} [Fintype ι] {rows : ι → CuredRow d}

/-- The covariates only name the group `g i` of each row. -/
def Groups (rows : ι → CuredRow d) (g : ι → Fin d) : Prop := ∀ i, (rows i).x = Pi.single (g i) 1

lemma group_dot {g : ι → Fin d} (hg : Groups rows g) (i : ι) (a : Fin d → ℝ) : (rows i).x ⬝ᵥ a = a (g i) := by
  rw [hg i, single_dotProduct, one_mul]

/-- The chance of row `i` to have failed, and its log density, at the life `(a, b)` of the first page. -/
noncomputable def lifeF (L : FirstPageLaw.Law) (rows : ι → CuredRow d) (i : ι) (θ : (Fin d → ℝ) × ℝ) : ℝ := L.F (θ.2 * (rows i).y - (rows i).x ⬝ᵥ θ.1)

noncomputable def lifeLog (L : FirstPageLaw.Law) (rows : ι → CuredRow d) (i : ι) (θ : (Fin d → ℝ) × ℝ) : ℝ :=
  log θ.2 + L.h (θ.2 * (rows i).y - (rows i).x ⬝ᵥ θ.1)

lemma cured_is (L : FirstPageLaw.Law) (p : ℝ) (θ : (Fin d → ℝ) × ℝ) : curedLik L rows (p, θ) =
    shareLik (fun i => (rows i).n) (fun i => (rows i).failed) (lifeLog L rows) (lifeF L rows) p θ := by
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [curedRow, lifeLog, lifeF, add_assoc]

/-- The same for the Gamma at `(α, k)`. -/
noncomputable def gammaF (rows : ι → CuredRow d) (i : ι) (θ : (Fin d → ℝ) × ℝ) : ℝ := gammaBy θ.2 ((rows i).y - (rows i).x ⬝ᵥ θ.1)

noncomputable def gammaLife (rows : ι → CuredRow d) (i : ι) (θ : (Fin d → ℝ) × ℝ) : ℝ := gammaLog θ.2 ((rows i).y - (rows i).x ⬝ᵥ θ.1)

lemma curedGamma_is (p : ℝ) (θ : (Fin d → ℝ) × ℝ) : curedGamma rows (p, θ) =
    shareLik (fun i => (rows i).n) (fun i => (rows i).failed) (gammaLife rows) (gammaF rows) p θ := rfl

/-- **Theorem 18 (a)** of offsets_mixtures.rst in the likelihoods of Theorem 17: if every unit failed the best share is 1. -/
theorem cured_all_failed (hn : ∀ i, 0 < (rows i).n) (hall : ∀ i, (rows i).failed = true) (h1 : Nonempty ι) {p : ℝ} (hp : 0 < p) (hp1 : p < 1)
    (θ : (Fin d → ℝ) × ℝ) : (∀ L, curedLik L rows (p, θ) < curedLik L rows (1, θ)) ∧ curedGamma rows (p, θ) < curedGamma rows (1, θ) := by
  simp only [cured_is, curedGamma_is]
  exact ⟨fun L => share_all_failed hn hall h1 hp hp1 θ, share_all_failed hn hall h1 hp hp1 θ⟩

/-- **Theorem 18 (b)** in the likelihoods of Theorem 17, for a LogNormal, a Weibull, a LogLogistic and an Exponential (`S` is `b > 0` or
`b = 1`): `t` is the highest point of the life's own likelihood; if the `n w` of the running units sum to more than the count of the
failures, no best point has the share 1. -/
theorem cured_share_below_one (L : FirstPageLaw.Law) {S : Set ((Fin d → ℝ) × ℝ)} (hS : ∀ θ ∈ S, 0 < θ.2) {t : (Fin d → ℝ) × ℝ}
    (ht : Highest (fun θ => curedLik L rows (1, θ)) S t)
    (hw : failed rows < ∑ i, if (rows i).failed then 0 else (rows i).n * odds (lifeF L rows) t i) :
    ∀ q, Highest (curedLik L rows) (shares d ∩ {q | q.2 ∈ S}) q → q.1 < 1 := by
  rintro ⟨p, θ⟩ ⟨⟨⟨_, hp1, _⟩, hθ⟩, htop⟩
  refine lt_of_le_of_ne hp1 fun hc => ?_
  simp only at hc
  subst hc
  simp only [cured_is] at ht htop
  obtain ⟨p, h1, h2, h3⟩ := mixture_share_below_one (F := lifeF L rows) (t := t) (fun i => ⟨L.F_pos _, L.F_lt_one _⟩) ht hw
  have h4 := htop (p, t) ⟨⟨h1, h2.le, hS t ht.1⟩, ht.1⟩
  exact absurd (h3 θ hθ) (not_lt.mpr (by simpa only [cured_is] using h4))

/-- **Theorem 18 (b)** for a Gamma. -/
theorem gamma_share_below_one {t : (Fin d → ℝ) × ℝ} (ht : Highest (fun θ => curedGamma rows (1, θ)) {θ | 0 < θ.2} t)
    (hw : failed rows < ∑ i, if (rows i).failed then 0 else (rows i).n * odds (gammaF rows) t i) :
    ∀ q, Highest (curedGamma rows) (shares d) q → q.1 < 1 := by
  rintro ⟨p, θ⟩ ⟨⟨_, hp1, hθ⟩, htop⟩
  refine lt_of_le_of_ne hp1 fun hc => ?_
  simp only at hc
  subst hc
  simp only [curedGamma_is] at ht htop
  obtain ⟨p, h1, h2, h3⟩ := mixture_share_below_one (F := gammaF rows) (t := t) (fun i => gammaBy_mem ht.1 _) ht hw
  have h4 := htop (p, t) ⟨h1, h2.le, ht.1⟩
  exact absurd (h3 θ hθ) (not_lt.mpr h4)

/-- In every group the `n w` of the running units, `w = F / (1 - F)` at the life `t`, sum to no more than the count of the failures. -/
def FewRunning (rows : ι → CuredRow d) (g : ι → Fin d) (F : ι → (Fin d → ℝ) × ℝ → ℝ) (t : (Fin d → ℝ) × ℝ) : Prop :=
  ∀ j, groupW (fun i => (rows i).n) (odds F t) (fun i => (rows i).failed) g j ≤ groupR (fun i => (rows i).n) (fun i => (rows i).failed) g j

/-- From the natural numbers to the parameters: the last step, once for all three. -/
lemma share_one_of {V : Type*} [AddCommGroup V] [Module ℝ V] {D : Set (ℝ × ℝ)} {ψ c : ℝ → ℝ} {A : ℝ × ℝ → ℝ} {By : ℝ × ℝ → ℝ → ℝ}
    (H : Family D ψ c A By) (hn : ∀ i, 0 < (rows i).n) {pr : Fin d → V →ₗ[ℝ] ℝ × ℝ} {g : ι → Fin d} {T : Set V} (hT : Convex ℝ T)
    (hTD : ∀ v ∈ T, ∀ j, pr j v ∈ D) {lf F : ι → (Fin d → ℝ) × ℝ → ℝ} {S : Set ((Fin d → ℝ) × ℝ)} (φ : (Fin d → ℝ) × ℝ → V)
    (hφ : ∀ θ ∈ S, φ θ ∈ T) (hon : ∀ v ∈ T, ∃ θ ∈ S, φ θ = v)
    (e1 : ∀ θ ∈ S, ∀ i, lf i θ = logDens ψ c A pr g (fun i => (rows i).y) i (φ θ))
    (e2 : ∀ θ ∈ S, ∀ i, F i θ = chance By pr g (fun i => (rows i).y) i (φ θ)) {t : (Fin d → ℝ) × ℝ} (hg : FewRunning rows g F t)
    (ht : Highest (shareLik (fun i => (rows i).n) (fun i => (rows i).failed) lf F 1) S t) {p : ℝ} (hp : 0 < p) (hp1 : p ≤ 1)
    {θ : (Fin d → ℝ) × ℝ} (hθ : θ ∈ S) :
    shareLik (fun i => (rows i).n) (fun i => (rows i).failed) lf F p θ ≤ shareLik (fun i => (rows i).n) (fun i => (rows i).failed) lf F 1 t := by
  have same : ∀ p, ∀ θ ∈ S, shareLik (fun i => (rows i).n) (fun i => (rows i).failed) lf F p θ =
      shareLik (fun i => (rows i).n) (fun i => (rows i).failed) (logDens ψ c A pr g fun i => (rows i).y) (chance By pr g fun i => (rows i).y) p (φ θ) := by
    intro p θ hθ
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [e1 θ hθ, e2 θ hθ]
  have hodds : odds (chance By pr g fun i => (rows i).y) (φ t) = odds F t := by
    funext i; simp only [odds, e2 t ht.1]
  rw [same p θ hθ, same 1 t ht.1]
  refine mixture_share_one_best H hn hT hTD (fun j => ?_) ⟨hφ t ht.1, fun v hv => ?_⟩ hp hp1 (hφ θ hθ)
  · rw [hodds]; exact hg j
  · obtain ⟨θ', h1, rfl⟩ := hon v hv
    rw [← same 1 θ' h1, ← same 1 t ht.1]; exact ht.2 θ' h1

/-- One number for all groups and one for each. -/
abbrev One (d : ℕ) := ℝ × (Fin d → ℝ)

/-- `(own, shared)`, for the LogNormal: `(μ_g / σ², 1 / σ²)`. -/
def ownFirst (j : Fin d) : One d →ₗ[ℝ] ℝ × ℝ := ((LinearMap.proj j).comp (LinearMap.snd ℝ ℝ (Fin d → ℝ))).prod (LinearMap.fst ℝ ℝ (Fin d → ℝ))

/-- `(shared, own)`, for the Gamma: `(k, rate_g)`. -/
def sharedFirst (j : Fin d) : One d →ₗ[ℝ] ℝ × ℝ := (LinearMap.fst ℝ ℝ (Fin d → ℝ)).prod ((LinearMap.proj j).comp (LinearMap.snd ℝ ℝ (Fin d → ℝ)))

/-- **Theorem 18 (c)** of offsets_mixtures.rst for a LogNormal: groups with a life of their own and one spread. If `t` is the highest
point of the life's own likelihood and in every group the `n w` sum to no more than the count of its failures, `(1, t)` is a highest
point: the best share is 1. -/
theorem lognormal_share_one (hn : ∀ i, 0 < (rows i).n) {g : ι → Fin d} (hgr : Groups rows g) {t : (Fin d → ℝ) × ℝ}
    (ht : Highest (fun θ => curedLik (stdLaw .normal) rows (1, θ)) {θ | 0 < θ.2} t) (hg : FewRunning rows g (lifeF (stdLaw .normal) rows) t) :
    Highest (curedLik (stdLaw .normal) rows) (shares d) (1, t) := by
  refine ⟨⟨one_pos, le_rfl, ht.1⟩, fun ⟨p, θ⟩ ⟨hp, hp1, hθ⟩ => ?_⟩
  simp only [cured_is] at ht ⊢
  refine share_one_of (V := One d) normal_family hn (pr := ownFirst) (g := g) (T := {v | 0 < v.1}) (S := {θ | 0 < θ.2})
    ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ (Fin d → ℝ))) (fun v hv j => hv) (fun θ => (θ.2 ^ 2, θ.2 • θ.1)) (fun θ (hθ : 0 < θ.2) => show 0 < θ.2 ^ 2 from pow_pos hθ 2)
    (fun v hv => ⟨((√v.1)⁻¹ • v.2, √v.1), sqrt_pos.mpr hv, ?_⟩) (fun θ hθ i => ?_) (fun θ hθ i => ?_) hg ht hp hp1 hθ
  · have h1 := (sqrt_pos.mpr (show 0 < v.1 from hv)).ne'
    refine Prod.ext (sq_sqrt (le_of_lt hv)) ?_
    simp only [smul_smul]; rw [mul_inv_cancel₀ h1, one_smul]
  · have hθ : 0 < θ.2 := hθ
    have hA := allArea_pos
    have e : ownFirst (g i) ((θ.2 ^ 2, θ.2 • θ.1) : One d) = (θ.2 * θ.1 (g i), θ.2 ^ 2) := rfl
    have e2 : (stdLaw .normal).h (θ.2 * (rows i).y - θ.1 (g i)) = -(θ.2 * (rows i).y - θ.1 (g i)) ^ 2 / 2 - log allArea := by
      change log (bell _ / allArea) = _
      rw [log_div (bell_pos _).ne' hA.ne', bell, log_exp]
    simp only [lifeLog, logDens, e, normalA, group_dot hgr i, e2, log_pow]
    push_cast; field_simp; ring
  · have hθ : 0 < θ.2 := hθ
    have e : ownFirst (g i) ((θ.2 ^ 2, θ.2 • θ.1) : One d) = (θ.2 * θ.1 (g i), θ.2 ^ 2) := rfl
    simp only [lifeF, chance, e, normalBy, group_dot hgr i, sqrt_sq hθ.le]
    congr 1; field_simp

/-- **Theorem 18 (c)** for a Gamma: groups with a rate of their own and one shape. -/
theorem gamma_share_one (hn : ∀ i, 0 < (rows i).n) {g : ι → Fin d} (hgr : Groups rows g) {t : (Fin d → ℝ) × ℝ}
    (ht : Highest (fun θ => curedGamma rows (1, θ)) {θ | 0 < θ.2} t) (hg : FewRunning rows g (gammaF rows) t) :
    Highest (curedGamma rows) (shares d) (1, t) := by
  refine ⟨⟨one_pos, le_rfl, ht.1⟩, fun ⟨p, θ⟩ ⟨hp, hp1, hθ⟩ => ?_⟩
  simp only [curedGamma_is] at ht ⊢
  have hT : Convex ℝ {v : One d | 0 < v.1 ∧ ∀ j, 0 < v.2 j} := by
    intro a ha b hb s t hs ht hst
    refine ⟨convex_Ioi (0 : ℝ) ha.1 hb.1 hs ht hst, fun j => convex_Ioi (0 : ℝ) (ha.2 j) (hb.2 j) hs ht hst⟩
  refine share_one_of (V := One d) gamma_family hn (pr := sharedFirst) (g := g) (T := {v | 0 < v.1 ∧ ∀ j, 0 < v.2 j}) (S := {θ | 0 < θ.2}) hT
    (fun v hv j => ⟨hv.1, hv.2 j⟩) (fun θ => (θ.2, fun j => exp (-θ.1 j))) (fun θ hθ => ⟨hθ, fun j => exp_pos _⟩)
    (fun v hv => ⟨(fun j => -log (v.2 j), v.1), hv.1, ?_⟩) (fun θ hθ i => ?_) (fun θ hθ i => ?_) hg ht hp hp1 hθ
  · refine Prod.ext rfl (funext fun j => ?_)
    simp only [neg_neg]; exact exp_log (hv.2 j)
  · have e : sharedFirst (g i) ((θ.2, fun j => exp (-θ.1 j)) : One d) = (θ.2, exp (-θ.1 (g i))) := rfl
    simp only [gammaLife, gammaLog, logDens, e, gammaA, group_dot hgr i, log_exp]
    rw [sub_eq_add_neg (rows i).y, exp_add]; ring
  · have e : sharedFirst (g i) ((θ.2, fun j => exp (-θ.1 j)) : One d) = (θ.2, exp (-θ.1 (g i))) := rfl
    simp only [gammaF, chance, e, group_dot hgr i, log_exp, sub_eq_add_neg]

/-- The log of an Exponential is the log of a Gamma of the shape 1. -/
lemma exponential_is (v : ℝ) : (stdLaw .smallest).F v = gammaBy 1 v ∧ (stdLaw .smallest).h v = gammaLog 1 v := by
  have hd : ∀ u, HasDerivAt (stdLaw .smallest).F (exp (1 * u - exp u) / Gamma 1) u := fun u => by
    refine ((stdLaw .smallest).hasDeriv_F u).congr_deriv ?_
    rw [Gamma_one, div_one, one_mul]; exact OffsetsMixturesHeld.stdLaw_φ .smallest u
  constructor
  · exact ((of_cdf hd (fun u => by rw [Gamma_one]; positivity) (stdLaw .smallest).bot (stdLaw .smallest).top).2.2 v).symm
  · rw [gammaLog, Gamma_one, log_one, sub_zero, one_mul]; exact log_exp _

/-- **Theorem 18 (c)** for an Exponential, a Weibull with `σ = 1`: groups with a rate of their own. -/
theorem exponential_share_one (hn : ∀ i, 0 < (rows i).n) {g : ι → Fin d} (hgr : Groups rows g) {t : (Fin d → ℝ) × ℝ}
    (ht : Highest (fun θ => curedLik (stdLaw .smallest) rows (1, θ)) {θ | θ.2 = 1} t) (hg : FewRunning rows g (lifeF (stdLaw .smallest) rows) t) :
    Highest (curedLik (stdLaw .smallest) rows) (shares d ∩ {q | q.2.2 = 1}) (1, t) := by
  have ht1 : t.2 = 1 := ht.1
  refine ⟨⟨⟨one_pos, le_rfl, by change 0 < t.2; rw [ht1]; exact one_pos⟩, ht1⟩, fun ⟨p, θ⟩ ⟨⟨hp, hp1, _⟩, hθ⟩ => ?_⟩
  simp only [cured_is] at ht ⊢
  have hT : Convex ℝ {v : One d | v.1 = 1 ∧ ∀ j, 0 < v.2 j} := by
    intro a ha b hb s t hs ht hst
    refine ⟨?_, fun j => convex_Ioi (0 : ℝ) (ha.2 j) (hb.2 j) hs ht hst⟩
    change s * a.1 + t * b.1 = 1
    rw [ha.1, hb.1]; linarith
  refine share_one_of (V := One d) gamma_family hn (pr := sharedFirst) (g := g) (T := {v | v.1 = 1 ∧ ∀ j, 0 < v.2 j}) (S := {θ | θ.2 = 1}) hT
    (fun v hv j => ⟨by change 0 < v.1; rw [hv.1]; exact one_pos, hv.2 j⟩) (fun θ => (θ.2, fun j => exp (-θ.1 j))) (fun θ hθ => ⟨hθ, fun j => exp_pos _⟩)
    (fun v hv => ⟨(fun j => -log (v.2 j), v.1), hv.1, ?_⟩) (fun θ hθ i => ?_) (fun θ hθ i => ?_) hg ht hp hp1 hθ
  · refine Prod.ext rfl (funext fun j => ?_)
    simp only [neg_neg]; exact exp_log (hv.2 j)
  · have hθ : θ.2 = 1 := hθ
    have e : sharedFirst (g i) ((1, fun j => exp (-θ.1 j)) : One d) = (1, exp (-θ.1 (g i))) := rfl
    simp only [lifeLog, logDens, e, gammaA, group_dot hgr i, log_exp, hθ, (exponential_is _).2, gammaLog, log_one, one_mul, zero_add]
    rw [sub_eq_add_neg (rows i).y, exp_add]; ring
  · have hθ : θ.2 = 1 := hθ
    have e : sharedFirst (g i) ((1, fun j => exp (-θ.1 j)) : One d) = (1, exp (-θ.1 (g i))) := rfl
    simp only [lifeF, chance, e, group_dot hgr i, log_exp, hθ, (exponential_is _).1, one_mul, sub_eq_add_neg]

end Surpyval.OffsetsMixturesShareLaws

#print axioms Surpyval.OffsetsMixturesShareLaws.lognormal_share_one
#print axioms Surpyval.OffsetsMixturesShareLaws.gamma_share_one
#print axioms Surpyval.OffsetsMixturesShareLaws.exponential_share_one
#print axioms Surpyval.OffsetsMixturesShareLaws.cured_all_failed
#print axioms Surpyval.OffsetsMixturesShareLaws.cured_share_below_one
#print axioms Surpyval.OffsetsMixturesShareLaws.gamma_share_below_one
