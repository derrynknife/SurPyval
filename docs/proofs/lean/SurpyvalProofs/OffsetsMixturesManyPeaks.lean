import SurpyvalProofs.OffsetsMixturesZigzag

/-!
# How many peaks an offset can give

Theorems 6, 7 and 7a of `docs/proofs/offsets_mixtures.rst`: a Weibull, a LogLogistic and a LogNormal with an offset can have
any number of peaks on exact failures. This file shows that these laws have the properties that `OffsetsMixturesZigzag` asks
for; `OffsetsMixturesPeakCount` states the theorems in the package's own parameters.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesManyPeaks

open OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesProfile OffsetsMixturesStable OffsetsMixturesZigzag FirstPageRows
open OffsetsMixturesLogNormal (N lognormal_total rowsAt rowsAt_legal total_eq rowAt)
open OffsetsMixturesHeld (stdLaw)
open OffsetsMixturesLaws (Law)

variable {L : FirstPageLaw.Law} {β₀ x₁ : ℝ} {D : List (ℝ × ℝ)}

/-- The log-likelihood of exact failures is strictly concave at each offset. -/
lemma exact_strictConcave (h : Sample x₁ D) {γ : ℝ} (hγ : γ < x₁) : StrictConcaveOn ℝ half (exact L D γ) := by
  have hs : Spread (rowsAt γ (D.map failRow)) := by
    obtain ⟨p, hp, -⟩ := h.isAge
    refine Or.inl ⟨⟨.at (log (p.1 - γ)), p.2⟩, List.mem_flatMap.mpr ⟨failRow p, List.mem_map_of_mem hp, ?_⟩, _, rfl⟩
    simp [rowAt, failRow]
  have h1 := (first_strict_concave L (rowsAt_legal h.fits) hs).add_const
    (-((D.map failRow).map (OffsetsMixturesLogNormal.ages γ)).sum)
  exact h1.congr fun p _ => by rw [exact, total_eq L h.fits hγ, sub_eq_add_neg]; rfl

/-- What a few more failures `r` do at the offset `v T r` before them: in the limit the log-likelihood changes by `T k`, with
`k` below 0 where the shape is above `β₀`. -/
structure Shove (L : FirstPageLaw.Law) (β₀ : ℝ) (k : ℝ × ℝ → ℝ) (v : ℝ → ℝ → ℝ) : Prop where
  cont : ContinuousOn k half
  conc : ConcaveOn ℝ half k
  neg : ∀ q ∈ half, β₀ < q.2 → k q < 0
  pos : ∀ T > 0, ∀ r > 0, 0 < v T r
  small : ∀ T > 0, Tendsto (v T) (𝓝[>] 0) (𝓝 0)
  lim : ∀ T > 0, ∀ q ∈ half, Tendsto (fun z : ℝ × (ℝ × ℝ) =>
    z.1 * (log z.2.2 + L.h (z.2.2 * log (v T z.1) - z.2.1) - log (v T z.1))) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 (T * k q))

/-- So a few more failures make a dip just before them. -/
theorem push_of_shove {k : ℝ × ℝ → ℝ} {v : ℝ → ℝ → ℝ} (hv : Shove L β₀ k v) {x : ℝ} (h : Sample x₁ D) (hx : x < x₁)
    (hb : β₀ < (best L D x).2) : ∃ c < prof L D x, ∀ η : ℝ, 0 < η →
      ∀ᶠ r in 𝓝[>] (0 : ℝ), ∃ l ∈ Ioo (x - η) x, prof L ((x, r) :: D) l < c ∧ β₀ < (best L ((x, r) :: D) l).2 := by
  set q₀ := best L D x with hq₀
  obtain ⟨hq, htop⟩ := best_spec L h x hx
  have hO : {q : ℝ × ℝ | β₀ < q.2} ∈ 𝓝 q₀ := (continuous_snd.tendsto q₀).eventually (lt_mem_nhds hb)
  have at_x : ContinuousOn (exact L D x) half := fun q hq =>
    (ContinuousAt.comp (g := fun z : ℝ × (ℝ × ℝ) => exact L D z.1 z.2) (f := fun q => (x, q))
      ((h.continuous L).continuousAt ((isOpen_Iio.prod isOpen_half).mem_nhds ⟨hx, hq⟩)) (by fun_prop)).continuousWithinAt
  -- `G T`, the limit; for a small `T` it has a highest place, with a good shape
  set G : ℝ → ℝ × ℝ → ℝ := fun T q => exact L D x q + T * k q with hG
  have hGc (T : ℝ) : ContinuousOn (G T) half := at_x.add (continuousOn_const.mul hv.cont)
  have hGs (T : ℝ) (hT : 0 < T) : StrictConcaveOn ℝ half (G T) := (exact_strictConcave h hx).add_concaveOn (hv.conc.smul hT.le)
  have hlim : ∀ q ∈ half, Tendsto (fun z : ℝ × (ℝ × ℝ) => G z.1 z.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 (exact L D x q)) := by
    intro q hq
    have h1 := (at_x.continuousAt (isOpen_half.mem_nhds hq)).tendsto.comp (tendsto_snd (f := 𝓝[>] (0 : ℝ)))
    have h2 := (hv.cont.continuousAt (isOpen_half.mem_nhds hq)).tendsto.comp (tendsto_snd (f := 𝓝[>] (0 : ℝ)))
    have h3 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 0) := tendsto_fst.mono_right nhdsWithin_le_nhds
    have := h1.add (h3.mul h2)
    rw [zero_mul, add_zero] at this; exact this
  have hF : ∀ᶠ T in 𝓝[>] (0 : ℝ), ConcaveOn ℝ half (G T) := by
    filter_upwards [self_mem_nhdsWithin] with T hT using (hGs T hT).concaveOn
  obtain ⟨T, hT1, hT⟩ := ((best_stable isOpen_half hq htop hlim hF hO (lt_add_one _)).and self_mem_nhdsWithin).exists
  have hT : 0 < T := hT
  obtain ⟨q₁, hq₁⟩ := hT1.2 (hGc T)
  have hq₁b : β₀ < q₁.2 := (hT1.1 q₁ hq₁).1
  have hlow : G T q₁ < prof L D x := by
    have h1 := mul_neg_of_pos_of_neg hT (hv.neg q₁ hq₁.1 hq₁b)
    have h2 := (best_spec L h).le hx hq₁.1
    change exact L D x q₁ + T * k q₁ < exact L D x (best L D x); linarith
  obtain ⟨c, hc1, hc2⟩ := exists_between hlow
  refine ⟨c, hc2, fun η hη => ?_⟩
  have hO' : {q : ℝ × ℝ | β₀ < q.2} ∈ 𝓝 q₁ := (continuous_snd.tendsto q₁).eventually (lt_mem_nhds hq₁b)
  have hsmall : ∀ᶠ r in 𝓝[>] (0 : ℝ), v T r < η := (hv.small T hT).eventually (gt_mem_nhds hη)
  have hlim2 : ∀ q ∈ half, Tendsto (fun z : ℝ × (ℝ × ℝ) => exact L ((x, z.1) :: D) (x - v T z.1) z.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 (G T q)) := by
    intro q hq
    have h1 : ContinuousAt (fun z : ℝ × (ℝ × ℝ) => exact L D z.1 z.2) (x, q) :=
      (h.continuous L).continuousAt ((isOpen_Iio.prod isOpen_half).mem_nhds ⟨hx, hq⟩)
    have h2 : Tendsto (fun z : ℝ × (ℝ × ℝ) => (x - v T z.1, z.2)) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 (x, q)) := by
      have h3 := ((hv.small T hT).const_sub x).comp (tendsto_fst (g := 𝓝 q))
      rw [sub_zero] at h3
      exact h3.prodMk_nhds tendsto_snd
    have h4 := (h1.tendsto.comp h2).add (hv.lim T hT q hq)
    refine h4.congr fun z => ?_
    rw [exact_cons, one, sub_sub_cancel]; simp only [Function.comp]; ring
  have hF2 : ∀ᶠ r in 𝓝[>] (0 : ℝ), ConcaveOn ℝ half (exact L ((x, r) :: D) (x - v T r)) := by
    filter_upwards [self_mem_nhdsWithin] with r hr
    exact (h.cons hx hr).concave L (sub_lt_self x (hv.pos T hT r hr))
  have hone : ∀ q ∈ half, q ≠ q₁ → G T q < G T q₁ := fun q hq hne => GeneralBest.highest_lt (hGs T hT) hq₁ hq hne
  filter_upwards [best_stable isOpen_half hq₁.1 hone hlim2 hF2 hO' hc1, hsmall, self_mem_nhdsWithin] with r a1 a2 hr
  have hvr := hv.pos T hT r hr
  have := a1.1 _ (best_highest L (h.cons hx hr) (sub_lt_self x hvr))
  exact ⟨x - v T r, ⟨by linarith, by linarith⟩, this.2, this.1⟩

/-! ## The Weibull and the LogLogistic -/

/-- The log density goes like `z` far down and its slope is below 1: so for the smallest extreme value law and the logistic. -/
structure Tame (L : FirstPageLaw.Law) : Prop where
  smooth : Continuous L.h'
  below : ∀ z, L.h' z < 1
  far : Tendsto (fun z => L.h z - z) atBot (𝓝 0)

lemma far_place {q : ℝ × ℝ} (hq : q ∈ half) {T : ℝ} (hT : 0 < T) :
    Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.2 * -(T / z.1) - z.2.1) (𝓝[>] 0 ×ˢ 𝓝 q) atBot := by
  have h1 : Tendsto (fun z : ℝ × (ℝ × ℝ) => -(T / z.1)) (𝓝[>] 0 ×ˢ 𝓝 q) atBot := by
    have : Tendsto (fun r : ℝ => T / r) (𝓝[>] 0) atTop := by
      simpa only [div_eq_mul_inv] using tendsto_inv_nhdsGT_zero.const_mul_atTop hT
    exact (tendsto_neg_atTop_atBot.comp this).comp tendsto_fst
  have h2 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.2) := (continuous_snd.tendsto q).comp tendsto_snd
  have h3 : Tendsto (fun z : ℝ × (ℝ × ℝ) => -z.2.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 (-q.1)) := ((continuous_fst.tendsto q).comp tendsto_snd).neg
  exact (h2.pos_mul_atBot hq h1).atBot_add h3

lemma tame_shove (hL : Tame L) : Shove L 1 (fun q => 1 - q.2) fun T r => exp (-(T / r)) where
  cont := by fun_prop
  conc := by
    refine ⟨convex_half, fun p _ q _ s t _ _ hst => le_of_eq ?_⟩
    simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; linear_combination hst
  neg q _ hb := by change 1 - q.2 < 0; linarith
  pos _ _ _ _ := exp_pos _
  small T hT := by
    have : Tendsto (fun r : ℝ => T / r) (𝓝[>] 0) atTop := by
      simpa only [div_eq_mul_inv] using tendsto_inv_nhdsGT_zero.const_mul_atTop hT
    exact tendsto_exp_neg_atTop_nhds_zero.comp this
  lim T hT q hq := by
    have hz := hL.far.comp (far_place hq hT)
    have h0 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 0) := tendsto_fst.mono_right nhdsWithin_le_nhds
    have h2 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.2) := (continuous_snd.tendsto q).comp tendsto_snd
    have h1 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.1) := (continuous_fst.tendsto q).comp tendsto_snd
    have hlog := h2.log (ne_of_gt hq)
    have h3 := ((h0.mul ((hlog.add hz).sub h1)).add ((tendsto_const_nhds (x := (1 : ℝ))).sub h2 |>.const_mul T))
    rw [zero_mul, zero_add] at h3
    refine h3.congr' ?_
    have hr0 : ∀ᶠ r : ℝ in 𝓝[>] 0, r ≠ 0 := by
      filter_upwards [self_mem_nhdsWithin] with r hr using ne_of_gt (mem_Ioi.mp hr)
    have : ∀ᶠ z : ℝ × (ℝ × ℝ) in 𝓝[>] 0 ×ˢ 𝓝 q, z.1 ≠ 0 := tendsto_fst.eventually hr0
    filter_upwards [this] with z hz0
    simp only [Function.comp, log_exp]
    generalize L.h (z.2.2 * -(T / z.1) - z.2.1) = H
    field_simp; ring

lemma list_sum_atTop {l : Filter ℝ} (t : ℝ × ℝ → ℝ → ℝ) (h : ∀ p ∈ D, Tendsto (t p) l atTop ∨ ∃ c, Tendsto (t p) l (𝓝 c))
    (h1 : ∃ p ∈ D, Tendsto (t p) l atTop) : Tendsto (fun a => (D.map fun p => t p a).sum) l atTop := sum_atTop D t h h1

/-- With the shape held at a half the likelihood has no upper limit at the first failure (Theorem 5). -/
lemma tame_climb (hL : Tame L) (h : Sample x₁ D) : Tendsto (prof L D) (𝓝[<] x₁) atTop := by
  have hlow : Tendsto (fun γ => exact L D γ (0, 1 / 2)) (𝓝[<] x₁) atTop := by
    simp only [exact_sum]
    have hv (x : ℝ) : Tendsto (fun γ => x - γ) (𝓝[<] x₁) (𝓝 (x - x₁)) :=
      ((continuous_const.sub continuous_id).tendsto x₁).mono_left nhdsWithin_le_nhds
    have top (p : ℝ × ℝ) (hp : p ∈ D) (e : p.1 = x₁) : Tendsto (fun γ => p.2 * one L p.1 γ (0, 1 / 2)) (𝓝[<] x₁) atTop := by
      have h0 : Tendsto (fun γ => log (p.1 - γ)) (𝓝[<] x₁) atBot := by
        refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩)
        · have := hv p.1; rwa [show p.1 - x₁ = 0 by rw [e, sub_self]] at this
        · filter_upwards [self_mem_nhdsWithin] with γ hγ
          have : γ < x₁ := hγ
          exact show 0 < p.1 - γ by linarith
      have h1 : Tendsto (fun γ => (1 / 2 : ℝ) * log (p.1 - γ)) (𝓝[<] x₁) atBot := h0.const_mul_atBot (by norm_num)
      have h2 := (hL.far.comp h1).const_add (log (1 / 2))
      have h3 : Tendsto (fun γ => -(1 / 2 : ℝ) * log (p.1 - γ)) (𝓝[<] x₁) atTop := h0.const_mul_atBot_of_neg (by norm_num)
      refine Tendsto.const_mul_atTop (h.pos p hp) ((h2.add_atTop h3).congr fun γ => ?_)
      simp only [one, Function.comp, sub_zero]; ring
    refine list_sum_atTop (fun p γ => p.2 * one L p.1 γ (0, 1 / 2)) (fun p hp => ?_) ?_
    · rcases eq_or_ne p.1 x₁ with e | e
      · exact Or.inl (top p hp e)
      · have hx : 0 < p.1 - x₁ := sub_pos.mpr (lt_of_le_of_ne (h.first p hp) e.symm)
        have hl := (hv p.1).log hx.ne'
        exact Or.inr ⟨_, ((((L.continuous_h.tendsto _).comp ((hl.const_mul (1 / 2)).sub_const 0)).const_add (log (1 / 2))).sub hl).const_mul p.2⟩
    · obtain ⟨p, hp, e⟩ := h.isAge
      exact ⟨p, hp, top p hp e⟩
  refine tendsto_atTop_mono' _ ?_ hlow
  filter_upwards [self_mem_nhdsWithin] with γ hγ
  exact (best_highest L h hγ).2 _ (show (0 : ℝ) < 1 / 2 by norm_num)

lemma climb_of_tendsto (h : Tendsto (prof L D) (𝓝[<] x₁) atTop) {l : ℝ} (hl : l < x₁) (C : ℝ) : ∃ γ ∈ Ioo l x₁, C < prof L D γ := by
  obtain ⟨γ, h1, h2⟩ := ((h.eventually_gt_atTop C).and (Ioo_mem_nhdsLT hl)).exists
  exact ⟨γ, h2, h1⟩

lemma tame_bends (hL : Tame L) : Bends L 1 where
  smooth := hL.smooth
  dip q hq hb z := by
    have hq : 0 < q.2 := hq
    have hb := not_lt.mp hb
    have := hL.below z
    rcases le_or_gt (L.h' z) 0 with h | h <;> nlinarith
  push _ _ _ h hx hb := push_of_shove (tame_shove hL) h hx hb
  climb _ _ h _ hl C := climb_of_tendsto (tame_climb hL h) hl C

lemma weibull_tame : Tame (stdLaw .smallest) where
  smooth := by change Continuous fun z : ℝ => 1 - exp z; fun_prop
  below z := by change 1 - exp z < 1; linarith [exp_pos z]
  far := by
    have : (fun z : ℝ => (stdLaw .smallest).h z - z) = fun z => -exp z := by
      funext z; change log (exp (z - exp z)) - z = _; rw [log_exp]; ring
    rw [this]; simpa using tendsto_exp_atBot.neg

lemma loglogistic_tame : Tame (stdLaw .logistic) where
  smooth := by
    change Continuous fun z : ℝ => 1 - 2 * (1 + exp (-z))⁻¹
    exact continuous_const.sub (continuous_const.mul ((by fun_prop : Continuous fun z : ℝ => 1 + exp (-z)).inv₀ fun z => by positivity))
  below z := by change 1 - 2 * (1 + exp (-z))⁻¹ < 1; have : 0 < (1 + exp (-z))⁻¹ := by positivity
                linarith
  far := by
    have e : (fun z : ℝ => (stdLaw .logistic).h z - z) = fun z => -(2 * log (1 + exp z)) := by
      funext z
      change log ((1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹)) - z = _
      have h1 : 0 < 1 + exp z := by positivity
      have : (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹) = exp z / (1 + exp z) ^ 2 := by
        rw [exp_neg]; have := exp_pos z; field_simp; ring
      rw [this, log_div (exp_ne_zero _) (by positivity), log_exp, log_pow]; push_cast; ring
    rw [e]
    have h1 : Tendsto (fun z : ℝ => 1 + exp z) atBot (𝓝 1) := by simpa using tendsto_exp_atBot.const_add 1
    simpa using ((h1.log one_ne_zero).const_mul 2).neg

/-! ## The LogNormal -/

lemma normal_h (z : ℝ) : N.h z = -(z ^ 2 / 2) - log allArea := by
  change log (bell z / allArea) = _
  rw [log_div (bell_pos z).ne' allArea_pos.ne', bell, log_exp]; ring

lemma normal_shove : Shove N 0 (fun q => -(q.2 ^ 2 / 2)) fun T r => exp (-√(T / r)) where
  cont := by fun_prop
  conc := by
    refine ⟨convex_half, fun p _ q _ s t hs ht hst => ?_⟩
    simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    have : s * p.2 ^ 2 + t * q.2 ^ 2 - (s * p.2 + t * q.2) ^ 2 = s * t * (p.2 - q.2) ^ 2 := by
      obtain rfl : t = 1 - s := by linarith
      ring
    have := mul_nonneg (mul_nonneg hs ht) (sq_nonneg (p.2 - q.2)); linarith
  neg q hq _ := by have : 0 < q.2 := hq; change -(q.2 ^ 2 / 2) < 0; nlinarith
  pos _ _ _ _ := exp_pos _
  small T hT := by
    have : Tendsto (fun r : ℝ => T / r) (𝓝[>] 0) atTop := by
      simpa only [div_eq_mul_inv] using tendsto_inv_nhdsGT_zero.const_mul_atTop hT
    exact tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_sqrt_atTop.comp this)
  lim T hT q hq := by
    have h0 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 0) := tendsto_fst.mono_right nhdsWithin_le_nhds
    have h2 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.2) := (continuous_snd.tendsto q).comp tendsto_snd
    have h1 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.2.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 q.1) := (continuous_fst.tendsto q).comp tendsto_snd
    have hlog := h2.log (ne_of_gt hq)
    have hs : Tendsto (fun z : ℝ × (ℝ × ℝ) => √(T * z.1)) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 0) := by
      have := (h0.const_mul T).sqrt; rwa [mul_zero, sqrt_zero] at this
    have h3 := (((h0.mul ((hlog.sub_const (log allArea)).sub ((h1.pow 2).div_const 2))).add hs).sub ((h2.mul h1).mul hs)).add
      ((h2.pow 2).div_const 2 |>.neg.const_mul T)
    rw [zero_mul, zero_add, mul_zero, sub_zero, zero_add] at h3
    refine h3.congr' ?_
    have : ∀ᶠ z : ℝ × (ℝ × ℝ) in 𝓝[>] 0 ×ˢ 𝓝 q, 0 < z.1 :=
      tendsto_fst.eventually (by filter_upwards [self_mem_nhdsWithin] with r hr using hr)
    filter_upwards [this] with z hz0
    have e1 : z.1 * √(T / z.1) = √(T * z.1) := by
      rw [show T * z.1 = z.1 ^ 2 * (T / z.1) by field_simp, sqrt_mul (sq_nonneg _), sqrt_sq hz0.le]
    have e2 : z.1 * √(T / z.1) ^ 2 = T := by rw [sq_sqrt (div_pos hT hz0).le]; field_simp
    rw [normal_h, log_exp]
    linear_combination (z.2.2 * z.2.1 - 1) * e1 + z.2.2 ^ 2 / 2 * e2

lemma normal_climb (h : Sample x₁ D) {l : ℝ} (hl : l < x₁) (C : ℝ) : ∃ γ ∈ Ioo l x₁, C < prof N D γ := by
  have h1 := offset_lognormal_no_limit h.fits h.has
  have h2 : Tendsto (fun q : ℝ => x₁ - exp (-q)) atTop (𝓝 x₁) := by
    simpa using tendsto_exp_neg_atTop_nhds_zero.const_sub x₁
  obtain ⟨q, a1, a2, a3⟩ := ((h1.eventually_gt_atTop C).and ((h2.eventually (lt_mem_nhds hl)).and (eventually_gt_atTop 0))).exists
  have hγ : x₁ - exp (-q) < x₁ := by linarith [exp_pos (-q)]
  refine ⟨_, ⟨a2, hγ⟩, lt_of_lt_of_le a1 ?_⟩
  rw [lognormal_total h.fits hγ a3]
  exact (best_highest N h hγ).2 _ (one_div_pos.mpr a3)

lemma normal_bends : Bends N 0 where
  smooth := OffsetsMixturesLogNormal.normal_slope_continuous
  dip _ hq hb := absurd hq hb
  push _ _ _ h hx hb := push_of_shove normal_shove h hx hb
  climb _ _ h _ hl C := normal_climb h hl C

end Surpyval.OffsetsMixturesManyPeaks
