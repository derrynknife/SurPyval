import SurpyvalProofs.RecurrentFrailtyTwoPeaks
import SurpyvalProofs.CountsEdges

/-!
# Recurrent events with a frailty: where a climb goes

Theorem 8 of `recurrent_frailty.rst`: at a held variance a climb converges to the best answer from any start,
and over the variance as well it can be held at a lower peak. (`Climb` is the climb of the page "Proofs That a
Fit Has a Solution".)
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.FrailtyTails
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyBounded
open Surpyval.RecurrentFrailtyFinite Surpyval.RecurrentFrailtyTwoPeaks Surpyval.CountsEdges

set_option linter.unusedSectionVars false
set_option maxRecDepth 8000

namespace Surpyval.RecurrentFrailtyClimb

/-! ## The log-likelihood is smooth -/

lemma mass_smooth {μ : Measure ℝ} (hμ : IsFrailty μ) (k : ℕ) : ∀ n, ContDiffOn ℝ k (mass μ n) (Ioi 0) := by
  induction k with
  | zero =>
    intro n
    exact contDiffOn_zero.2 fun H hH => (FrailtyDerivative.mass_hasDerivAt hμ n hH).continuousAt.continuousWithinAt
  | succ k ih =>
    intro n
    rw [Nat.cast_succ, contDiffOn_succ_iff_deriv_of_isOpen isOpen_Ioi]
    refine ⟨fun H hH => (FrailtyDerivative.mass_hasDerivAt hμ n hH).differentiableAt.differentiableWithinAt,
      fun h => absurd h (by simp), ?_⟩
    exact (ih (n + 1)).neg.congr fun H hH => (FrailtyDerivative.mass_hasDerivAt hμ n hH).deriv

section watch
variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

lemma linear_smooth (l : E →ₗ[ℝ] ℝ) : ContDiff ℝ 2 fun φ => l φ := (LinearMap.toContinuousLinearMap l).contDiff

lemma piece_smooth (i : ι) : ContDiffOn ℝ 2 (fun φ => d.piece φ i) d.range := by
  rcases h : d.lo i with _ | p
  · refine ContDiffOn.congr (f := fun φ => exp (d.level i φ + d.slope i φ * d.hi i) / d.slope i φ) ?_
      fun φ hφ => (piece_none d hφ h).2
    exact ((((linear_smooth _).add ((linear_smooth _).mul contDiff_const)).exp).contDiffOn).div
      (linear_smooth _).contDiffOn fun φ hφ => (piece_none d hφ h).1.ne'
  · have hp := (d.length i p h).le
    have e : (fun φ => d.piece φ i) = fun φ => ∫ v in p..d.hi i, exp (d.level i φ + d.slope i φ * v) := by
      ext φ; rw [intervalIntegral.integral_of_le hp, Watch.piece, stretch_some d h]; rfl
    rw [e]
    refine ContDiff.contDiffOn ?_
    have h1 : ContDiff ℝ 2 fun q : E × ℝ => exp (d.level i q.1 + d.slope i q.1 * q.2) :=
      (((linear_smooth _).comp contDiff_fst).add (((linear_smooth _).comp contDiff_fst).mul contDiff_snd)).exp
    exact ContDiff.parametric_intervalIntegral (n := 2) h1

lemma logLik_smooth {μ : Measure ℝ} (hμ : IsFrailty μ) : ContDiffOn ℝ 2 (fun φ => d.logLik φ μ) d.range := by
  unfold Watch.logLik Watch.events
  refine ContDiffOn.add (ContDiffOn.sum fun f _ => ?_) (ContDiffOn.sum fun g _ => ?_)
  · unfold Watch.lin
    exact ((linear_smooth _).add ((linear_smooth _).mul contDiff_const)).contDiffOn
  · rcases area_pos_or d g with hp | ⟨h0, hz⟩
    · have h1 : ContDiffOn ℝ 2 (fun φ => d.area φ g) d.range := ContDiffOn.sum fun i _ => piece_smooth d i
      have h2 : ContDiffOn ℝ 2 (fun φ => mass μ (d.count g) (d.area φ g)) d.range :=
        ContDiffOn.comp (g := mass μ (d.count g)) (f := fun φ => d.area φ g) (mass_smooth hμ 2 _) h1 fun φ hφ => hp φ hφ
      exact h2.log fun φ hφ => (hμ.mass_pos _ (hp φ hφ)).ne'
    · refine (contDiffOn_const (c := (0 : ℝ))).congr fun φ hφ => ?_
      simp only [h0, hz]
      exact RecurrentFrailtyUnbounded.psi_zero_zero hμ

end watch

/-! ## At a held variance -/

/-- **Theorem 8, first half**, of recurrent_frailty.rst. At a given variance, where there is no direction and for
a power law something is watched from age 0, a climb in the parameters converges to the best answer from any
start. (`E` has the inner product that the climb goes by; `Bent` holds for each of the three laws, and so do the
bounds `Tails` at one variance.) -/
theorem recurrent_climb_converges {E ι γ F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)
    {law : ℝ → Measure ℝ} (hl : Bent law) (hs : d.Spans) (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) {θ : ℝ}
    (hθ : 0 ≤ θ) {C c : ℝ} (hc : 0 < c) (ht : Tails (law θ) (Fintype.card F) C c) {lo hi : ℝ} {P : ℕ → E →L[ℝ] E}
    {x : ℕ → E} (hx : Climb (fun φ => d.logLik φ (law θ)) d.range lo hi P x) :
    ∃ φ ∈ d.range, (∀ φ' ∈ d.range, d.logLik φ' (law θ) ≤ d.logLik φ (law θ)) ∧ Tendsto x atTop (𝓝 φ) := by
  have hμ := hl.frailty θ hθ
  set L := fun φ => d.logLik φ (law θ) with hL
  have hr : (univ ∩ d.range).Nonempty := ⟨x 0, trivial, hx.start⟩
  have hO := range_isOpen d
  have hcont : ContinuousOn L d.range := (logLik_smooth d hμ).continuousOn
  obtain ⟨y, hy, -, -, hb⟩ := recurrent_best_bounded d (law := fun _ : Unit => law θ) (K := univ) hn hf isClosed_univ hr
    isCompact_univ ⟨(), trivial⟩ (fun _ _ => hμ) hc (fun _ _ => ht) fun _ _ _ => continuousOn_const
  have hy : y ∈ d.range := hy.2
  have hbest : ∀ φ' ∈ d.range, L φ' ≤ L y := fun φ' h => hb φ' ⟨trivial, h⟩ () trivial
  refine ⟨y, hy, hbest, ?_⟩
  rcases subsingleton_or_nontrivial E with hE | hE
  · rw [show x = fun _ => y from funext fun k => Subsingleton.elim _ _]; exact tendsto_const_nhds
  -- the points as good as a height are closed and bounded
  obtain ⟨-, hgood⟩ : True ∧ ∀ M, ∃ Q : Set E, IsCompact Q ∧ Q ⊆ d.range ∧ ∀ φ ∈ d.range, M ≤ L φ → φ ∈ Q := by
    refine ⟨trivial, fun M => ?_⟩
    obtain ⟨R, -, hR⟩ := recurrent_good_bounded d hn hc (-M)
    have := FiniteDimensional.proper_real E
    refine ⟨Metric.closedBall 0 R ∩ ⋂ i ∈ {i | d.lo i = none}, {φ | exp (-R) ≤ d.slope i φ},
      (isCompact_closedBall _ _).inter_right (isClosed_biInter fun i _ =>
        isClosed_le continuous_const (d.slope i).continuous_of_finiteDimensional), fun φ hφ i hi => ?_, fun φ hφ hM => ?_⟩
    · obtain ⟨i', h1, h2⟩ := hf i hi
      rw [← h2]
      have h3 : exp (-R) ≤ d.slope i' φ := by simpa using mem_iInter₂.1 hφ.2 i' h1
      exact (exp_pos _).trans_le h3
    · have h := hR φ hφ _ hμ ht (by rw [neg_neg]; exact hM)
      exact ⟨by simpa using h.1, by simpa using h.2⟩
  -- out of them the log-likelihood goes to `-∞`
  have hE : Edges (fun z => (L z : EReal)) d.range {⊥} := by
    constructor
    · intro u hu
      by_cases hh : ∃ M, ∃ᶠ k in atTop, M ≤ L (u k)
      · obtain ⟨M, hM⟩ := hh
        obtain ⟨Q, hQ, hQr, hQin⟩ := hgood M
        obtain ⟨z, hz, ψ, hψ, hlim⟩ := hQ.tendsto_subseq' (hM.mono fun k hk => hQin _ (hu k) hk)
        exact ⟨ψ, hψ, Or.inl ⟨z, hQr hz, hlim⟩⟩
      · push Not at hh
        refine ⟨id, strictMono_id, Or.inr ⟨⊥, rfl, ?_⟩⟩
        rw [EReal.tendsto_nhds_bot_iff_real]
        intro M
        filter_upwards [hh M] with k hk using EReal.coe_lt_coe_iff.2 hk
    · rintro _ rfl
      -- straight out from the best answer
      obtain ⟨v, hv, hv0⟩ : ∃ v, (∀ t : ℝ, 0 ≤ t → y + t • v ∈ d.range) ∧ v ≠ 0 := by
        by_cases hy0 : y = 0
        · obtain ⟨v, hv⟩ := exists_ne (0 : E)
          refine ⟨v, fun t _ i hi => ?_, hv⟩
          have := hy i hi
          rw [hy0, map_zero] at this
          exact absurd this (lt_irrefl _)
        · refine ⟨y, fun t ht i hi => ?_, hy0⟩
          have := hy i hi
          rw [map_add, map_smul, smul_eq_mul]
          have := mul_nonneg ht this.le
          linarith
      have hc1 := recurrent_strictly_concave d hl hs hθ
      have h1 : L (y + (1 : ℝ) • v) < L y := by
        refine recurrent_one_peak d hl hs hθ hy (Or.inr ?_) (hv 1 zero_le_one) (by simpa using hv0)
        filter_upwards [hO.mem_nhds hy] with φ hφ using hbest φ hφ
      set δ := L y - L (y + (1 : ℝ) • v) with hδ
      have hδ0 : 0 < δ := sub_pos.2 h1
      refine ⟨fun k : ℕ => y + ((k + 1 : ℕ) : ℝ) • v, fun k => hv _ (by positivity), ?_⟩
      have h2 : ∀ k : ℕ, L (y + ((k + 1 : ℕ) : ℝ) • v) ≤ L y - (k + 1 : ℕ) * δ := fun k => by
        have hk : (0 : ℝ) < (k + 1 : ℕ) := by positivity
        have hk1 : (1 : ℝ) ≤ (k + 1 : ℕ) := by push_cast; linarith [(Nat.cast_nonneg k : (0 : ℝ) ≤ k)]
        have g1 : 0 ≤ 1 - 1 / ((k + 1 : ℕ) : ℝ) := by rw [sub_nonneg, div_le_one hk]; exact hk1
        have h3 := hc1.concaveOn.2 hy (hv ((k + 1 : ℕ) : ℝ) hk.le) g1 (one_div_pos.2 hk).le (sub_add_cancel 1 _)
        have e : (1 - 1 / ((k + 1 : ℕ) : ℝ)) • y + (1 / ((k + 1 : ℕ) : ℝ)) • (y + ((k + 1 : ℕ) : ℝ) • v) = y + (1 : ℝ) • v := by
          rw [smul_add, smul_smul, one_div_mul_cancel hk.ne', ← add_assoc, ← add_smul, sub_add_cancel, one_smul]
        rw [e] at h3
        simp only [smul_eq_mul] at h3
        have h4 := mul_le_mul_of_nonneg_left h3 hk.le
        have h5 : ((k + 1 : ℕ) : ℝ) * ((1 - 1 / ((k + 1 : ℕ) : ℝ)) * d.logLik y (law θ) +
            1 / ((k + 1 : ℕ) : ℝ) * d.logLik (y + ((k + 1 : ℕ) : ℝ) • v) (law θ)) =
            ((k + 1 : ℕ) : ℝ) * d.logLik y (law θ) - d.logLik y (law θ) + d.logLik (y + ((k + 1 : ℕ) : ℝ) • v) (law θ) := by
          field_simp
        rw [h5] at h4
        simp only [hδ, hL]; linarith
      rw [EReal.tendsto_nhds_bot_iff_real]
      intro M
      have h6 : Tendsto (fun k : ℕ => ((k + 1 : ℕ) : ℝ) * δ) atTop atTop :=
        (tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)).atTop_mul_const hδ0
      filter_upwards [h6.eventually_gt_atTop (L y - M)] with k hk
      exact EReal.coe_lt_coe_iff.2 (by have := h2 k; linarith)
  refine climb_converges hO (logLik_smooth d hμ) hE hx (fun L' hL' => by rw [hL']; exact EReal.bot_lt_coe _)
    fun z hz _ hg => ?_
  by_contra hne
  have hdz : HasGradientAt L (gradient L z) z := ((logLik_smooth d hμ).contDiffAt (hO.mem_nhds hz)).differentiableAt
    (by norm_num) |>.hasGradientAt
  rw [hg] at hdz
  have h1 := recurrent_one_peak d hl hs hθ hz (Or.inl (by
    have := hdz.hasFDerivAt
    simpa using this)) hy (Ne.symm hne)
  exact absurd (hbest z hz) (not_le.2 h1)

/-! ## Over the variance as well -/

/-- **What Theorem 8 says of a climb that is held.** Around the lower peak `(x₀, 0)` there are a ball of radius
`r` and a level below the peak, such that a higher point is outside the ball, and no climb that is held at
`θ ≥ 0`, starts in the ball above the level, never falls, and takes steps shorter than half the radius leaves
the ball; nor does a continuous one. -/
def Held {X : Type*} [PseudoMetricSpace X] (S : Set X) (L : X → ℝ → ℝ) : Prop :=
  ∃ x₀ ∈ S, ∃ r > 0, ∃ level < L x₀ 0,
    (∃ x₁ ∈ S, ∃ θ₁, 0 < θ₁ ∧ L x₀ 0 < L x₁ θ₁ ∧ (∀ x ∈ S, ∀ θ, 0 ≤ θ → L x θ ≤ L x₁ θ₁) ∧ r < dist (x₁, θ₁) (x₀, (0 : ℝ))) ∧
    (∀ p : ℕ → X × ℝ, (∀ k, (p k).1 ∈ S ∧ 0 ≤ (p k).2) → dist (p 0) (x₀, 0) < r → level < L (p 0).1 (p 0).2 →
      (∀ k, L (p k).1 (p k).2 ≤ L (p (k + 1)).1 (p (k + 1)).2) → (∀ k, dist (p (k + 1)) (p k) < r / 2) →
        ∀ k, dist (p k) (x₀, 0) < r) ∧
    ∀ p : ℝ → X × ℝ, ContinuousOn p (Ici 0) → (∀ t, 0 ≤ t → (p t).1 ∈ S ∧ 0 ≤ (p t).2) → dist (p 0) (x₀, 0) < r →
      level < L (p 0).1 (p 0).2 → (∀ s t, 0 ≤ s → s ≤ t → L (p s).1 (p s).2 ≤ L (p t).1 (p t).2) →
        ∀ t, 0 ≤ t → dist (p t) (x₀, 0) < r

lemma held_of_two_peaks {X : Type*} [MetricSpace X] [ProperSpace X] {S : Set X} (hS : IsOpen S) {L : X → ℝ → ℝ}
    (hL : ContinuousOn (fun p : X × ℝ => L p.1 p.2) (S ×ˢ Ici 0)) (h : TwoPeaks S L) : Held S L := by
  obtain ⟨x₀, hx₀, hpeak, x₁, hx₁, θ₁, hθ₁, h1, h2⟩ := h
  set q : X × ℝ := (x₀, 0) with hq
  have hS' : ∀ᶠ p : X × ℝ in 𝓝 q, p.1 ∈ S := continuousAt_fst.eventually (hS.mem_nhds hx₀)
  obtain ⟨r₀, hr₀, hball⟩ := Metric.eventually_nhds_iff.1 (hpeak.and hS')
  set r := r₀ / 2 with hr
  have hr0 : 0 < r := by positivity
  have hin : ∀ p : X × ℝ, dist p q ≤ r → 0 ≤ p.2 → p.1 ∈ S ∧ (p ≠ q → L p.1 p.2 < L x₀ 0) := fun p hp hθ => by
    have := hball (show dist p q < r₀ by rw [hr] at hp; linarith)
    exact ⟨this.2, this.1 hθ⟩
  set A : Set (X × ℝ) := Metric.closedBall q r ∩ ({p | r / 2 ≤ dist p q} ∩ {p | 0 ≤ p.2}) with hA
  have hAc : IsCompact A := (isCompact_closedBall _ _).inter_right ((isClosed_le continuous_const (by fun_prop)).inter
    (isClosed_le continuous_const continuous_snd))
  have hAS : A ⊆ S ×ˢ Ici 0 := fun p hp => ⟨(hin p hp.1 hp.2.2).1, hp.2.2⟩
  obtain ⟨level, hlev, hlow⟩ : ∃ level < L x₀ 0, ∀ p ∈ A, L p.1 p.2 ≤ level := by
    by_cases hne : A.Nonempty
    · obtain ⟨p, hp, hmax⟩ := hAc.exists_isMaxOn hne (hL.mono hAS)
      refine ⟨L p.1 p.2, (hin p hp.1 hp.2.2).2 fun h => ?_, fun p' hp' => isMaxOn_iff.1 hmax p' hp'⟩
      have : r / 2 ≤ dist p q := hp.2.1
      rw [h, dist_self] at this; linarith
    · exact ⟨L x₀ 0 - 1, by linarith, fun p hp => absurd ⟨p, hp⟩ hne⟩
  -- above the level a point of the ball is in the smaller one
  have small : ∀ p : X × ℝ, 0 ≤ p.2 → dist p q ≤ r → level < L p.1 p.2 → dist p q < r / 2 := fun p h0 hp hl => by
    by_contra hcon
    exact absurd (hlow p ⟨hp, not_lt.1 hcon, h0⟩) (not_le.2 hl)
  refine ⟨x₀, hx₀, r, hr0, level, hlev, ⟨x₁, hx₁, θ₁, hθ₁, h1, h2, ?_⟩, ?_, ?_⟩
  · by_contra hcon
    have := (hin (x₁, θ₁) (not_lt.1 hcon) hθ₁.le).2 fun h => hθ₁.ne' (congrArg Prod.snd h)
    exact absurd h1 (not_lt.2 this.le)
  · intro p hp h0 hl hup hstep
    have hlk : ∀ k, level < L (p k).1 (p k).2 := fun k => by
      induction k with
      | zero => exact hl
      | succ k ih => exact ih.trans_le (hup k)
    have key : ∀ k, dist (p k) q < r / 2 := fun k => by
      induction k with
      | zero => exact small _ (hp 0).2 h0.le hl
      | succ k ih =>
        refine small _ (hp _).2 ?_ (hlk _)
        have := dist_triangle (p (k + 1)) (p k) q
        linarith [hstep k]
    exact fun k => (key k).trans (by linarith)
  · intro p hc hp h0 hl hup t ht
    have hlt : ∀ s, 0 ≤ s → level < L (p s).1 (p s).2 := fun s hs => hl.trans_le (hup 0 s le_rfl hs)
    by_contra hcon
    push Not at hcon
    have hs0 := small _ (hp 0 le_rfl).2 h0.le hl
    have hcd : ContinuousOn (fun s => dist (p s) q) (Icc 0 t) :=
      (continuous_id.dist continuous_const).comp_continuousOn (hc.mono Icc_subset_Ici_self)
    obtain ⟨s, hs, hse⟩ := intermediate_value_Icc ht hcd (show r / 2 ∈ Icc _ _ from ⟨hs0.le, by
      show r / 2 ≤ dist (p t) q; linarith⟩)
    have hse : dist (p s) q = r / 2 := hse
    have := small _ (hp s hs.1).2 (by rw [hse]; linarith) (hlt s hs.1)
    linarith

/-- The log-likelihood of clusters goes on with the parameters and the variance. -/
lemma total_continuousOn {X γ : Type*} [TopologicalSpace X] [Fintype γ] {S : Set X} {ev : X → ℝ} {A : X → γ → ℝ}
    {n : γ → ℕ} (he : ContinuousOn ev S) (hA : ∀ g, ContinuousOn (fun x => A x g) S) (hp : ∀ x ∈ S, ∀ g, 0 < A x g) :
    ContinuousOn (fun p : X × ℝ => total ev A n p.1 p.2) (S ×ˢ Ici 0) := by
  unfold total
  have c0 : ContinuousOn (Prod.fst : X × ℝ → X) (S ×ˢ Ici (0 : ℝ)) := continuousOn_fst
  have m0 : MapsTo (Prod.fst : X × ℝ → X) (S ×ˢ Ici (0 : ℝ)) S := fun p hp => hp.1
  refine (he.comp c0 m0).add (continuousOn_finsetSum _ fun g _ => ?_)
  have c1 : ContinuousOn (fun p : X × ℝ => (p.2, A p.1 g)) (S ×ˢ Ici (0 : ℝ)) :=
    continuousOn_snd.prodMk ((hA g).comp c0 m0)
  have m1 : MapsTo (fun p : X × ℝ => (p.2, A p.1 g)) (S ×ˢ Ici (0 : ℝ)) (Ici 0 ×ˢ Ioi 0) :=
    fun p h => ⟨h.2, hp _ h.1 g⟩
  have c2 := (FrailtyExists.mass_continuousOn (law := gammaLaw) (K := Ici 0) (fun θ hθ => gammaLaw_isFrailty hθ)
    (n g) fun H hH => FrailtyGamma.gamma_continuousOn (n g) hH).comp c1 m1
  exact c2.log fun p h => ((gammaLaw_isFrailty h.2).mass_pos _ (hp _ h.1 g)).ne'

/-- **Theorem 8, second half**, of recurrent_frailty.rst: with the data of Theorem 7 a climb over the variance as
well can be held at the lower peak. For the processes, a baseline of jumps, and `pooled_rate` for rates. -/
theorem recurrent_climb_held : (∀ (power : Prop) [Decidable power],
      Held (process power).range fun φ θ => (process power).logLik φ (gammaLaw θ)) ∧
    Held univ (fun φ θ => jumps.logLik φ (gammaLaw θ)) ∧ Held (Ioi 0) (rateLik cnt expd) := by
  refine ⟨fun power _ => held_of_two_peaks (range_isOpen _) ?_ (recurrent_two_peaks_process power),
    held_of_two_peaks isOpen_univ ?_ recurrent_two_peaks_cox, ?_⟩
  · exact logLik_continuousOn (process power) (fun θ hθ => gammaLaw_isFrailty hθ)
      fun D H hH => FrailtyGamma.gamma_continuousOn D hH
  · have hlin : ∀ (φ : Ev ⊕ Empty → ℝ) r k, jumps.lin φ r k = φ (.inl k) := fun φ r k => by
      simp [CoxData.lin, jumps, dotProduct]
    have harea : ∀ φ g, jumps.area φ g = (if g = .inl () then 1000 else 1) * ∑ k, exp (φ (.inl k)) := fun φ g => by
      rw [← it_count]
      refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun k _ => ?_
      rw [hlin]; simp [jumps]
    have h := total_continuousOn (S := (univ : Set (Ev ⊕ Empty → ℝ))) (n := jumps.count)
      (ev := fun φ => ∑ f, jumps.lin φ (jumps.row f) (jumps.jump f)) (A := jumps.area)
      (by simp only [hlin]; fun_prop) (fun g => by simp only [harea]; fun_prop) fun φ _ g => by
        rw [harea]
        exact mul_pos (by split_ifs <;> norm_num) (Finset.sum_pos (fun k _ => exp_pos _) ⟨.inl 0, Finset.mem_univ _⟩)
    exact h
  · have hT : ∀ g, 0 < expd g := by rintro (g | g | g) <;> simp [expd]
    have e : rateLik cnt expd = total (fun m => ∑ g, cnt g * log m) (fun m g => m * expd g) cnt := by
      ext m θ; unfold rateLik total; rw [Finset.sum_add_distrib]
    have h := recurrent_two_peaks_rates
    rw [e] at h ⊢
    refine held_of_two_peaks isOpen_Ioi (total_continuousOn ?_ (fun g => by fun_prop) fun m hm g => mul_pos hm (hT g)) h
    exact continuousOn_finsetSum _ fun g _ => continuousOn_const.mul (continuousOn_id.log fun m hm => ne_of_gt hm)

end Surpyval.RecurrentFrailtyClimb

#print axioms Surpyval.RecurrentFrailtyClimb.recurrent_climb_converges
#print axioms Surpyval.RecurrentFrailtyClimb.recurrent_climb_held
