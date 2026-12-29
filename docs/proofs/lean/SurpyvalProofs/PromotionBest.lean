import SurpyvalProofs.PromotionFour

/-!
# PromotionTime: Theorems 21 and 22 for the four families

Theorems 21 and 22 of `docs/proofs/counts.rst` as they are for each family, in its own parameters. The law `t` of the edge has the hazard `e^{v(t, u)}`, and `turn` is the page's `s`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.PromotionBest

open PromotionHazard PromotionRows PromotionExists PromotionFour LimitedShareOnePeak LimitedShareOwn LimitedShareFamilies LimitedShareFamiliesMore

variable {rows : List PRow}

/-- Every unit is watched from new, and the failures are at two ages or more. -/
def TwoFailAges (rows : List PRow) : Prop := FromNew rows ∧ ∃ r ∈ rows, ∃ r' ∈ rows, r.failed = true ∧ r'.failed = true ∧ r.x < r'.x

lemma TwoFailAges.ages (h : TwoFailAges rows) : AtTwoAges (failAges rows) := by
  obtain ⟨-, r, hr, r', hr', h1, h2, h3⟩ := h
  exact ⟨r.x, ⟨r, hr, h1, rfl⟩, r'.x, ⟨r', hr', h2, rfl⟩, h3⟩

lemma TwoFailAges.one (h : TwoFailAges rows) : ∃ r ∈ rows, r.failed = true := by obtain ⟨-, r, hr, -, -, h1, -⟩ := h; exact ⟨r, hr, h1⟩

/-- What Theorem 22 says: of the laws with `q = 0` one, `t`, is above all others of them; there is a best answer exactly if `s > 0` there; and if `s ≤ 0` every member is less likely than `t`, and members come as near to it as one likes. -/
def EdgeDecides {κ M : Type} [Fintype κ] [TopologicalSpace M] (F : ExpFam κ) (hX : F.X = Ioi 0) (K : Set (Option κ → ℝ)) (j : κ) (Pos : (Option κ → ℝ) → Prop) (S : Set M) (dens : M → ℝ → ℝ) (rows : List PRow) : Prop :=
  ∃ t ∈ K, t (some j) = 0 ∧ Pos t ∧
    (∀ y ∈ K, y (some j) = 0 → Pos y → y ≠ t → PromotionHazard.logLik (hazOf F hX) (seenOf rows) y < PromotionHazard.logLik (hazOf F hX) (seenOf rows) t) ∧
    ((∃ q, Highest (fun q : ℝ × M => promoLik rows q.1 (dens q.2)) (Ioi 0 ×ˢ S) q) ↔ 0 < turn F hX j rows t) ∧
    (turn F hX j rows t ≤ 0 → (∀ q ∈ Ioi (0 : ℝ) ×ˢ S, promoLik rows q.1 (dens q.2) < PromotionHazard.logLik (hazOf F hX) (seenOf rows) t) ∧
      ∀ η : ℝ, 0 < η → ∃ q ∈ Ioi (0 : ℝ) ×ˢ S, PromotionHazard.logLik (hazOf F hX) (seenOf rows) t - η < promoLik rows q.1 (dens q.2))

lemma edge_decides {κ M : Type} [Fintype κ] [DecidableEq κ] [TopologicalSpace M] {F : ExpFam κ} {hX : F.X = Ioi 0} {K : Set (Option κ → ℝ)} {j : κ} {Pos : (Option κ → ℝ) → Prop} {Enough : Set ℝ → Prop} {S : Set M} {nat : M → κ → ℝ} {inv : (κ → ℝ) → M} {dens : M → ℝ → ℝ}
    (E : EdgeFam F hX K j Pos Enough) (ho : Own F S nat inv dens) (h : FromNew rows) (hA : Enough (failAges rows)) (hne : ∃ r ∈ rows, r.failed = true) : EdgeDecides F hX K j Pos S dens rows := promotion_exists E ho h hA hne

/-- **Theorem 22** of counts.rst for a Gamma `F₀`. The numbers are `(k, p, -q)`, `p` the shape and `q` the rate. -/
theorem promotion_gamma_exists (h : TwoFailAges rows) : EdgeDecides gammaFam gamma_X gammaK 1 (fun t => 0 < t (some 0)) quarter (fun m : ℝ × ℝ => gammaPDFReal m.1 m.2) rows :=
  edge_decides gamma_edge limited_share_gamma h.1 h.ages h.one

/-- **Theorem 22** of counts.rst for a LogNormal `F₀`. The numbers are `(k, p, -q)`, `p = μ / σ²` and `q = 1 / (2 σ²)`. -/
theorem promotion_lognormal_exists (h : TwoFailAges rows) : EdgeDecides logNormalFam logNormal_X logNormalK 1 (fun t => 0 < t (some 0)) LimitedShareFamilies.spread (fun m : ℝ × ℝ => logNormalDens m.1 m.2) rows :=
  edge_decides logNormal_edge limited_share_lognormal h.1 h.ages h.one

/-- **Theorem 22** of counts.rst for an InverseGaussian `F₀`. The numbers are `(k, -q, -p)`, `p = λ / 2` and `q = λ / (2 μ²)`. -/
theorem promotion_inverse_gaussian_exists (h : TwoFailAges rows) : EdgeDecides invGaussFam invGauss_X invGaussK 0 (fun t => t (some 1) < 0) quarter (fun m : ℝ × ℝ => invGaussDens m.1 m.2) rows :=
  edge_decides invGauss_edge limited_share_inverse_gaussian h.1 h.ages h.one

/-- **Theorem 22** of counts.rst for a Rayleigh `F₀`; one failure age is enough. The numbers are `(k, -q)`, `q = 1 / (2 σ²)`. -/
theorem promotion_rayleigh_exists (h : FromNew rows) (h1 : ∃ r ∈ rows, r.failed = true) : EdgeDecides rayleighFam rayleigh_X rayleighK 0 (fun _ => True) (Ioi 0) rayleighDens rows :=
  edge_decides rayleigh_edge limited_share_rayleigh h (by obtain ⟨r, hr, hf⟩ := h1; exact ⟨r.x, r, hr, hf, rfl⟩) h1

/-- What Theorem 21 says of the peaks: a top is above every other member. -/
def OnePeak {M : Type} [TopologicalSpace M] (S : Set M) (dens : M → ℝ → ℝ) (rows : List PRow) : Prop :=
  ∀ q, IsTopOf (fun q : ℝ × M => promoLik rows q.1 (dens q.2)) (Ioi 0 ×ˢ S) q → ∀ q' ∈ Ioi (0 : ℝ) ×ˢ S, q' ≠ q → promoLik rows q'.1 (dens q'.2) < promoLik rows q.1 (dens q.2)

/-- **Theorem 21** of counts.rst for the four families of the page, with late entry too: one peak at most, and it is the best answer. -/
theorem promotion_four_one_peak (h : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) :
    OnePeak (Ioi 0) rayleighDens rows ∧ OnePeak quarter (fun m : ℝ × ℝ => gammaPDFReal m.1 m.2) rows ∧ OnePeak LimitedShareFamilies.spread (fun m : ℝ × ℝ => logNormalDens m.1 m.2) rows ∧ OnePeak quarter (fun m : ℝ × ℝ => invGaussDens m.1 m.2) rows :=
  ⟨fun _ hq _ hq' hd => promotion_one_peak rayleigh_X limited_share_rayleigh h hne hq hq' hd, fun _ hq _ hq' hd => promotion_one_peak gamma_X limited_share_gamma h hne hq hq' hd,
    fun _ hq _ hq' hd => promotion_one_peak logNormal_X limited_share_lognormal h hne hq hq' hd, fun _ hq _ hq' hd => promotion_one_peak invGauss_X limited_share_inverse_gaussian h hne hq hq' hd⟩

end Surpyval.PromotionBest

#print axioms Surpyval.PromotionBest.promotion_gamma_exists
#print axioms Surpyval.PromotionBest.promotion_lognormal_exists
#print axioms Surpyval.PromotionBest.promotion_inverse_gaussian_exists
#print axioms Surpyval.PromotionBest.promotion_rayleigh_exists
#print axioms Surpyval.PromotionBest.promotion_four_one_peak
