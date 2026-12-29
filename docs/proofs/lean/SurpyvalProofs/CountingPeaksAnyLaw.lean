import SurpyvalProofs.ManyPeaks
import SurpyvalProofs.TruncatedTouch

/-!
# As many strips with a highest point inside as one likes, for any law

**Theorem 8** of `docs/proofs/counting_peaks.rst`, its part for any law on the line with a continuous density above 0 (`Law`: the Normal, the Logistic, the Gumbel and the GumbelLEV, and with the logs of the ages the LogNormal, the LogLogistic and the Weibull). A member has the chance
`F (a y + b)` to have failed by `y`.

`strips_any_law`: for every `K` there are data, whole numbers of units looked at once, found failed or still running, some of them in windows shut at both ends, and `K` strips of the half-plane that do not meet, each with a point inside that is as high as any in the closed strip, and higher
than all on its two edges.

The data are those of `ManyPeaks.lean`, at the place 0 of the line: the page's `p₀ = 1 / 4`, `p = 1 / 3` and `c = d = 1`, so `q₀ = 1 / 2` whatever the law.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksAnyLaw

open TruncatedDefinitions

variable (L : Law)

/-- What `N` found failed and `3 N` running add, over `N`. -/
noncomputable def loose (b : ℝ) : ℝ := log (L.F b) + 3 * log (1 - L.F b)
/-- What the three units of a window from `-s` to `s` add, `x = a s`. -/
noncomputable def shut (x b : ℝ) : ℝ := log (L.F b - L.F (b - x)) + 2 * log (L.F (b + x) - L.F b) - 3 * log (L.F (b + x) - L.F (b - x))

/-- The rows: `none` for those without a window; `false` for found failed and `true` for running. -/
noncomputable def anyRows (N K : ℕ) (t : ℝ) : Option (Fin K) × Bool → LineRow
  | (none, false) => ⟨.within ⊥ (0 : ℝ), ⊥, ⊤, (N : ℝ)⟩
  | (none, true) => ⟨.within (0 : ℝ) ⊤, ⊥, ⊤, ((3 * N : ℕ) : ℝ)⟩
  | (some i, false) => ⟨.within ((-(t ^ (2 * (i : ℕ))) : ℝ) : EReal) (0 : ℝ), ((-(t ^ (2 * (i : ℕ))) : ℝ) : EReal), ((t ^ (2 * (i : ℕ)) : ℝ) : EReal), 1⟩
  | (some i, true) => ⟨.within (0 : ℝ) ((t ^ (2 * (i : ℕ)) : ℝ) : EReal), ((-(t ^ (2 * (i : ℕ))) : ℝ) : EReal), ((t ^ (2 * (i : ℕ)) : ℝ) : EReal), 2⟩

lemma anyRows_fine {N K : ℕ} {t : ℝ} (hN : 0 < N) (ht : 0 < t) (j : Option (Fin K) × Bool) : (anyRows N K t j).Legal ∧ (anyRows N K t j).Says ∧ (∃ n : ℕ, (anyRows N K t j).n = n) ∧
    ((anyRows N K t j).stops = (0 : ℝ) ∧ (anyRows N K t j).starts = (anyRows N K t j).l ∨ (anyRows N K t j).starts = (0 : ℝ) ∧ (anyRows N K t j).stops = (anyRows N K t j).r) := by
  have hN' : (0:ℝ) < N := Nat.cast_pos.mpr hN
  rcases j with ⟨_ | i, _ | _⟩
  · exact ⟨⟨hN', le_rfl, EReal.bot_lt_coe _, le_top⟩, Or.inr (EReal.coe_lt_top _), ⟨N, rfl⟩, Or.inl ⟨rfl, rfl⟩⟩
  · exact ⟨⟨by simp only [anyRows]; push_cast; positivity, bot_le, EReal.coe_lt_top _, le_rfl⟩, Or.inl (EReal.bot_lt_coe _), ⟨3 * N, rfl⟩, Or.inr ⟨rfl, rfl⟩⟩
  · have p : 0 < t ^ (2 * (i : ℕ)) := by positivity
    exact ⟨⟨one_pos, le_rfl, EReal.coe_lt_coe_iff.mpr (by linarith), EReal.coe_le_coe_iff.mpr p.le⟩, Or.inr (EReal.coe_lt_coe_iff.mpr p), ⟨1, by simp [anyRows]⟩, Or.inl ⟨rfl, rfl⟩⟩
  · have p : 0 < t ^ (2 * (i : ℕ)) := by positivity
    exact ⟨⟨two_pos, EReal.coe_le_coe_iff.mpr (by linarith), EReal.coe_lt_coe_iff.mpr p, le_rfl⟩, Or.inl (EReal.coe_lt_coe_iff.mpr (by linarith)), ⟨2, by simp [anyRows]⟩, Or.inr ⟨rfl, rfl⟩⟩

/-- The sum over the windows. -/
noncomputable def windows (K : ℕ) (t a b : ℝ) : ℝ := ∑ i ∈ Finset.range K, shut L (a * t ^ (2 * i)) b

lemma lik_rows (N K : ℕ) (t a b : ℝ) : L.lik (anyRows N K t) a b = N * loose L b + windows L K t a b := by
  unfold Law.lik windows
  rw [Fintype.sum_prod_type, Fintype.sum_option, Finset.sum_range]
  simp only [Fintype.sum_bool, anyRows, Law.add, Law.seen, Law.chance, Law.upTo_bot, Law.upTo_top, Law.upTo_coe, mul_zero, zero_add, sub_zero]
  congr 1
  · unfold loose; push_cast; simp; ring
  · refine Finset.sum_congr rfl fun i _ => ?_
    unfold shut
    rw [show a * -(t ^ (2 * (i : ℕ))) + b = b - a * t ^ (2 * (i : ℕ)) by ring, show a * t ^ (2 * (i : ℕ)) + b = b + a * t ^ (2 * (i : ℕ)) by ring]; ring

lemma gaps {x : ℝ} (hx : 0 < x) (b : ℝ) : 0 < L.F b - L.F (b - x) ∧ 0 < L.F (b + x) - L.F b ∧ 0 < L.F (b + x) - L.F (b - x) := by
  have h1 := L.mono (show b - x < b by linarith); have h2 := L.mono (show b < b + x by linarith)
  exact ⟨by linarith, by linarith, by linarith⟩

lemma shut_nonpos {x : ℝ} (hx : 0 < x) (b : ℝ) : shut L x b ≤ 0 := by
  obtain ⟨g1, g2, g3⟩ := gaps L hx b
  have h1 := log_le_log g1 (show L.F b - L.F (b - x) ≤ L.F (b + x) - L.F (b - x) by linarith)
  have h2 := log_le_log g2 (show L.F (b + x) - L.F b ≤ L.F (b + x) - L.F (b - x) by linarith)
  unfold shut; linarith

lemma shut_cont {x : ℝ} (hx : 0 < x) (b : ℝ) : ContinuousAt (fun q : ℝ × ℝ => shut L q.1 q.2) (x, b) := by
  obtain ⟨g1, g2, g3⟩ := gaps L hx b
  have c := L.cont_F
  have a1 : Continuous fun q : ℝ × ℝ => L.F q.2 - L.F (q.2 - q.1) := (c.comp continuous_snd).sub (c.comp (continuous_snd.sub continuous_fst))
  have a2 : Continuous fun q : ℝ × ℝ => L.F (q.2 + q.1) - L.F q.2 := (c.comp (continuous_snd.add continuous_fst)).sub (c.comp continuous_snd)
  have a3 : Continuous fun q : ℝ × ℝ => L.F (q.2 + q.1) - L.F (q.2 - q.1) := (c.comp (continuous_snd.add continuous_fst)).sub (c.comp (continuous_snd.sub continuous_fst))
  have b1 : ContinuousAt (fun q : ℝ × ℝ => log (L.F q.2 - L.F (q.2 - q.1))) (x, b) := a1.continuousAt.log g1.ne'
  have b2 : ContinuousAt (fun q : ℝ × ℝ => 2 * log (L.F (q.2 + q.1) - L.F q.2)) (x, b) := continuousAt_const.mul (a2.continuousAt.log g2.ne')
  have b3 : ContinuousAt (fun q : ℝ × ℝ => 3 * log (L.F (q.2 + q.1) - L.F (q.2 - q.1))) (x, b) := continuousAt_const.mul (a3.continuousAt.log g3.ne')
  exact (b1.add b2).sub b3

lemma loose_cont : Continuous (loose L) := by
  have c := L.cont_F
  exact (c.log fun b => (L.F_pos b).ne').add (continuous_const.mul ((continuous_const.sub c).log fun b => (sub_pos.mpr (L.F_lt_one b)).ne'))

/-- The place of the line: `F β = 1 / 4`. -/
lemma quarter : ∃ β, L.F β = 1 / 4 := by
  obtain ⟨x, hx⟩ := (L.low.eventually_lt_const (show (0:ℝ) < 1 / 4 by norm_num)).exists
  obtain ⟨y, hy⟩ := (L.high.eventually_const_lt (show (1 / 4 : ℝ) < 1 by norm_num)).exists
  have hxy : x ≤ y := by by_contra hc; have := L.mono (not_le.mp hc); linarith
  obtain ⟨z, -, hz⟩ := intermediate_value_Icc hxy L.cont_F.continuousOn ⟨hx.le, hy.le⟩
  exact ⟨z, hz⟩

variable {L}

lemma loose_top {β : ℝ} (hβ : L.F β = 1 / 4) : RisesFalls (loose L) univ β := by
  have d : ∀ b, HasDerivAt (loose L) (L.f b * (1 - 4 * L.F b) / (L.F b * (1 - L.F b))) b := fun b => by
    have p0 := (L.F_pos b).ne'; have p1 : 1 - L.F b ≠ 0 := (sub_pos.mpr (L.F_lt_one b)).ne'
    refine (((L.deriv b).log p0).add ((((L.deriv b).const_sub 1).log p1).const_mul 3)).congr_deriv ?_
    field_simp; ring
  have pos : ∀ b, 0 < L.F b * (1 - L.F b) := fun b => mul_pos (L.F_pos b) (sub_pos.mpr (L.F_lt_one b))
  refine ⟨mem_univ _, ?_, ?_⟩
  · rw [univ_inter]
    refine strictMonoOn_of_deriv_pos (convex_Iic β) (loose_cont L).continuousOn fun b hb => ?_
    rw [interior_Iic] at hb
    rw [(d b).deriv]
    have := L.mono (mem_Iio.mp hb)
    exact div_pos (mul_pos (L.pos b) (by linarith)) (pos b)
  · rw [univ_inter]
    refine strictAntiOn_of_deriv_neg (convex_Ici β) (loose_cont L).continuousOn fun b hb => ?_
    rw [interior_Ici] at hb
    rw [(d b).deriv]
    have := L.mono (mem_Ioi.mp hb)
    exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (L.pos b) (by linarith)) (pos b)

/-- The share of the window up to its middle. -/
noncomputable def shareOf (L : Law) (β x : ℝ) : ℝ := (L.F β - L.F (β - x)) / (L.F (β + x) - L.F (β - x))

lemma shut_share {β x : ℝ} (hx : 0 < x) : shut L x β = log (shareOf L β x) + 2 * log (1 - shareOf L β x) := by
  obtain ⟨g1, g2, g3⟩ := gaps L hx β
  have e : 1 - shareOf L β x = (L.F (β + x) - L.F β) / (L.F (β + x) - L.F (β - x)) := by unfold shareOf; field_simp; ring
  rw [e]; unfold shareOf shut
  rw [log_div g1.ne' g3.ne', log_div g2.ne' g3.ne']; ring

lemma share_far {β : ℝ} (hβ : L.F β = 1 / 4) : Tendsto (shareOf L β) atTop (𝓝 (1 / 4)) := by
  have h1 : Tendsto (fun x => L.F (β - x)) atTop (𝓝 0) := L.low.comp (tendsto_atBot_add_const_left _ β tendsto_neg_atTop_atBot)
  have h2 : Tendsto (fun x => L.F (β + x)) atTop (𝓝 1) := L.high.comp (tendsto_atTop_add_const_left _ β tendsto_id)
  have := (h1.const_sub (L.F β)).div (h2.sub h1) (by norm_num)
  rw [hβ] at this; norm_num at this
  refine this.congr fun x => ?_
  simp [shareOf, hβ]

lemma share_near (β : ℝ) : Tendsto (shareOf L β) (𝓝[>] 0) (𝓝 (1 / 2)) := by
  have hf := L.pos β
  have d1 : HasDerivAt (fun x => L.F (β - x)) (-L.f β) 0 := by
    have h := HasDerivAt.comp (h₂ := L.F) (0:ℝ) (by simpa using L.deriv β) ((hasDerivAt_id (0:ℝ)).const_sub β)
    exact h.congr_deriv (by ring)
  have d2 : HasDerivAt (fun x => L.F (β + x)) (L.f β) 0 := by
    have h := HasDerivAt.comp (h₂ := L.F) (0:ℝ) (by simpa using L.deriv β) ((hasDerivAt_id (0:ℝ)).const_add β)
    exact h.congr_deriv (by ring)
  have mono := nhdsWithin_mono (0:ℝ) (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => ne_of_gt hx)
  have t1 := (hasDerivAt_iff_tendsto_slope.mp d1).mono_left mono
  have t2 := (hasDerivAt_iff_tendsto_slope.mp d2).mono_left mono
  have h := t1.neg.div (t2.sub t1) (by linarith : L.f β - -L.f β ≠ 0)
  rw [show - -L.f β / (L.f β - -L.f β) = 1 / 2 by field_simp; ring] at h
  refine h.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with x hx
  have hx : 0 < x := hx
  simp only [Pi.div_apply, slope_def_field, sub_zero, add_zero, shareOf]
  rw [← sub_div, ← neg_div, div_div_div_cancel_right₀ hx.ne']
  congr 1 <;> ring

lemma share_cont (β : ℝ) : ContinuousOn (shareOf L β) (Ioi 0) := fun x hx => by
  have g := (gaps L hx β).2.2
  have c := L.cont_F
  have c1 : Continuous fun x => L.F β - L.F (β - x) := continuous_const.sub (c.comp (continuous_const.sub continuous_id))
  have c2 : Continuous fun x => L.F (β + x) - L.F (β - x) := (c.comp (continuous_const.add continuous_id)).sub (c.comp (continuous_const.sub continuous_id))
  exact (c1.continuousAt.div c2.continuousAt g.ne').continuousWithinAt

lemma third {β : ℝ} (hβ : L.F β = 1 / 4) : ∃ x, 0 < x ∧ shareOf L β x = 1 / 3 := by
  obtain ⟨x, hx, hx0⟩ := (((share_near (L := L) β).eventually_const_lt (show (1 / 3 : ℝ) < 1 / 2 by norm_num)).and self_mem_nhdsWithin).exists
  obtain ⟨y, hy, hy0⟩ := (((share_far hβ).eventually_lt_const (show (1 / 4 : ℝ) < 1 / 3 by norm_num)).and (eventually_gt_atTop 0)).exists
  obtain ⟨z, hz, h⟩ := isPreconnected_Ioi.intermediate_value hy0 hx0 (share_cont β) ⟨hy.le, hx.le⟩
  exact ⟨z, hz, h⟩

lemma shut_limit {β p : ℝ} {f : Filter ℝ} (hf : ∀ᶠ x in f, 0 < x) (h : Tendsto (shareOf L β) f (𝓝 p)) (h0 : p ≠ 0) (h1 : 1 - p ≠ 0) : Tendsto (fun x => shut L x β) f (𝓝 (log p + 2 * log (1 - p))) := by
  refine ((h.log h0).add ((((tendsto_const_nhds (x := (1:ℝ))).sub h).log h1).const_mul 2)).congr' ?_
  filter_upwards [hf] with x hx using (shut_share hx).symm

/-! ## The scales, far apart: any function with a limit at 0 and at infinity, both below its value at some place -/

lemma scales {ψ : ℝ → ℝ} {l r v τ : ℝ} (h0 : Tendsto ψ (𝓝[>] 0) (𝓝 l)) (h1 : Tendsto ψ atTop (𝓝 r)) (hτ : 0 < τ) (hv : ψ τ = v) (hl : l < v) (hr : r < v) (K : ℕ) {j : ℕ} (hj : j < K) :
    ∀ᶠ t : ℝ in 𝓝[>] 0, ∑ i ∈ Finset.range K, ψ (t ^ (1 - 2 * (j:ℤ)) * t ^ (2 * i)) < ∑ i ∈ Finset.range K, ψ (τ * t ^ (-2 * (j:ℤ)) * t ^ (2 * i)) ∧
      ∑ i ∈ Finset.range K, ψ (t ^ (-1 - 2 * (j:ℤ)) * t ^ (2 * i)) < ∑ i ∈ Finset.range K, ψ (τ * t ^ (-2 * (j:ℤ)) * t ^ (2 * i)) := by
  have e : ∀ (n : ℤ) (i : ℕ) (t : ℝ), 0 < t → t ^ n * t ^ (2 * i) = t ^ (n + 2 * (i:ℤ)) := fun n i t ht => by rw [zpow_add₀ ht.ne']; congr 1
  have small : ∀ (n : ℤ) (i : ℕ), 0 < n + 2 * (i:ℤ) → Tendsto (fun t : ℝ => ψ (t ^ n * t ^ (2 * i))) (𝓝[>] 0) (𝓝 l) := fun n i h => by
    refine (h0.comp (tendsto_zpow_pos h)).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    simp only [Function.comp]; rw [e n i t ht]
  have large : ∀ (n : ℤ) (i : ℕ), n + 2 * (i:ℤ) < 0 → Tendsto (fun t : ℝ => ψ (t ^ n * t ^ (2 * i))) (𝓝[>] 0) (𝓝 r) := fun n i h => by
    refine (h1.comp (tendsto_zpow_neg h)).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    simp only [Function.comp]; rw [e n i t ht]
  let L₀ : ℕ → ℝ := fun i => if i < j then r else l
  let L₁ : ℕ → ℝ := fun i => if i ≤ j then r else l
  let M : ℕ → ℝ := fun i => if i < j then r else if i = j then v else l
  have t₀ : Tendsto (fun t : ℝ => ∑ i ∈ Finset.range K, ψ (t ^ (1 - 2 * (j:ℤ)) * t ^ (2 * i))) (𝓝[>] 0) (𝓝 (∑ i ∈ Finset.range K, L₀ i)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    by_cases h : i < j
    · simpa only [L₀, ite_eq_left h] using large _ i (by omega)
    · simpa only [L₀, ite_eq_right h] using small _ i (by omega)
  have t₁ : Tendsto (fun t : ℝ => ∑ i ∈ Finset.range K, ψ (t ^ (-1 - 2 * (j:ℤ)) * t ^ (2 * i))) (𝓝[>] 0) (𝓝 (∑ i ∈ Finset.range K, L₁ i)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    by_cases h : i ≤ j
    · simpa only [L₁, ite_eq_left h] using large _ i (by omega)
    · simpa only [L₁, ite_eq_right h] using small _ i (by omega)
  have tM : Tendsto (fun t : ℝ => ∑ i ∈ Finset.range K, ψ (τ * t ^ (-2 * (j:ℤ)) * t ^ (2 * i))) (𝓝[>] 0) (𝓝 (∑ i ∈ Finset.range K, M i)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    rcases lt_trichotomy i j with h | h | h
    · have g : Tendsto (fun t : ℝ => τ * t ^ (-2 * (j:ℤ) + 2 * (i:ℤ))) (𝓝[>] 0) atTop := (tendsto_zpow_neg (by omega)).const_mul_atTop hτ
      simp only [M, ite_eq_left h]
      refine (h1.comp g).congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      simp only [Function.comp]; rw [mul_assoc, e _ i t ht]
    · subst h
      simp only [M, lt_irrefl, ite_true, ite_false]
      refine (tendsto_const_nhds (x := v)).congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      rw [mul_assoc, e _ i t ht, show -2 * (i:ℤ) + 2 * (i:ℤ) = 0 by ring, zpow_zero, mul_one, hv]
    · have g : Tendsto (fun t : ℝ => τ * t ^ (-2 * (j:ℤ) + 2 * (i:ℤ))) (𝓝[>] 0) (𝓝[>] 0) := by
        have h2 := tendsto_nhdsWithin_iff.mp (tendsto_zpow_pos (n := -2 * (j:ℤ) + 2 * (i:ℤ)) (by omega))
        refine tendsto_nhdsWithin_iff.mpr ⟨by simpa using h2.1.const_mul τ, ?_⟩
        filter_upwards [h2.2] with t ht using mul_pos hτ ht
      simp only [M, ite_eq_right (not_lt.mpr h.le), ite_eq_right h.ne']
      refine (h0.comp g).congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      simp only [Function.comp]; rw [mul_assoc, e _ i t ht]
  have s₀ : ∑ i ∈ Finset.range K, L₀ i < ∑ i ∈ Finset.range K, M i := by
    refine Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_range.mpr hj, ?_⟩
    · simp only [L₀, M]; split_ifs <;> first | exact le_rfl | exact hl.le
    · simp only [L₀, M, lt_irrefl, ite_true, ite_false]; exact hl
  have s₁ : ∑ i ∈ Finset.range K, L₁ i < ∑ i ∈ Finset.range K, M i := by
    refine Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_range.mpr hj, ?_⟩
    · simp only [L₁, M]; split_ifs <;> first | exact le_rfl | exact hr.le | omega
    · simp only [L₁, M, lt_irrefl, le_refl, ite_true, ite_false]; exact hr
  exact (t₀.eventually_lt tM s₀).and (t₁.eventually_lt tM s₁)

/-- With a large weight on `k`, which is highest at `x₀`, all of `N k + F` is below `N k(x₀) + v`, if `F ≤ 0` and `F(x₀) < v`. (`large_weight` on the whole line.) -/
lemma large_weight_line {k F : ℝ → ℝ} {x₀ v : ℝ} (hk : RisesFalls k univ x₀) (hF : ∀ x, F x ≤ 0) (hc : ContinuousAt F x₀) (hv : F x₀ < v) : ∀ᶠ N : ℕ in atTop, ∀ x, N * k x + F x < N * k x₀ + v := by
  obtain ⟨δ, hδ, hball⟩ := Metric.eventually_nhds_iff.mp (hc.eventually_lt_const hv)
  set m := max (k (x₀ - δ)) (k (x₀ + δ)) with hm
  have hmk : m < k x₀ := max_lt (hk.lt (mem_univ _) (by linarith)) (hk.lt (mem_univ _) (by linarith))
  have hN : ∀ᶠ N : ℕ in atTop, -v < N * (k x₀ - m) := (tendsto_natCast_atTop_atTop.atTop_mul_const (sub_pos.mpr hmk)).eventually_gt_atTop _
  filter_upwards [hN] with N hN x
  have hN0 : (0:ℝ) ≤ N := Nat.cast_nonneg N
  by_cases hxd : |x - x₀| < δ
  · have h1 : F x < v := hball (by rw [Real.dist_eq]; exact hxd)
    have h2 := mul_le_mul_of_nonneg_left (hk.le (a' := x) (mem_univ _)) hN0
    linarith
  · have h1 : k x ≤ m := by
      rcases le_abs.mp (not_lt.mp hxd) with h | h
      · exact le_trans (hk.2.2.antitoneOn ⟨mem_univ _, by simp only [mem_Ici]; linarith⟩ ⟨mem_univ _, by simp only [mem_Ici]; linarith⟩ (by linarith)) (le_max_right _ _)
      · exact le_trans (hk.2.1.monotoneOn ⟨mem_univ _, by simp only [mem_Iic]; linarith⟩ ⟨mem_univ _, by simp only [mem_Iic]; linarith⟩ (by linarith)) (le_max_left _ _)
    have h2 := mul_le_mul_of_nonneg_left h1 hN0
    have h3 := hF x
    linarith

/-- The first sum goes to minus infinity both ways. -/
lemma loose_ends (V : ℝ) : ∃ R, ∀ b, R < |b| → loose L b < V := by
  have le1 : ∀ b, loose L b ≤ log (L.F b) := fun b => by
    have := log_nonpos (sub_pos.mpr (L.F_lt_one b)).le (by linarith [L.F_pos b]); unfold loose; linarith
  have le2 : ∀ b, loose L b ≤ 3 * log (1 - L.F b) := fun b => by
    have := log_nonpos (L.F_pos b).le (L.F_lt_one b).le; unfold loose; linarith
  have a1 : Tendsto (fun b => log (L.F b)) atBot atBot := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨L.low, Eventually.of_forall fun b => L.F_pos b⟩)
  have a2 : Tendsto (fun b => 3 * log (1 - L.F b)) atTop atBot := by
    refine Tendsto.const_mul_atBot (by norm_num) (tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨by simpa using L.high.const_sub 1, Eventually.of_forall fun b => sub_pos.mpr (L.F_lt_one b)⟩))
  obtain ⟨x, hx⟩ := eventually_atBot.mp (a1.eventually_lt_atBot V)
  obtain ⟨y, hy⟩ := eventually_atTop.mp (a2.eventually_lt_atBot V)
  refine ⟨max (-x) y, fun b hb => ?_⟩
  rcases lt_abs.mp hb with h | h
  · exact (le2 b).trans_lt (hy b ((le_max_right _ _).trans h.le))
  · exact (le1 b).trans_lt (hx b (by linarith [le_max_left (-x) y]))

/-- The highest point of one closed strip, whose edges are lower than some point between them. -/
lemma one_strip {g : ℝ → ℝ → ℝ} {k : ℝ → ℝ} {N u v c β : ℝ} (hN : 0 < N) (u0 : 0 < u) (uc : u < c) (cv : c < v) (cont : ContinuousOn (fun q : ℝ × ℝ => g q.1 q.2) (Ioi 0 ×ˢ univ)) (hg : ∀ a, 0 < a → ∀ b, g a b ≤ N * k b) (ends : ∀ V, ∃ R, ∀ b, R < |b| → k b < V)
    (hu : ∀ b, g u b < g c β) (hv : ∀ b, g v b < g c β) : ∃ p : ℝ × ℝ, u < p.1 ∧ p.1 < v ∧ (∀ a ∈ Icc u v, ∀ b, g a b ≤ g p.1 p.2) ∧ ∀ b, g u b < g p.1 p.2 ∧ g v b < g p.1 p.2 := by
  obtain ⟨R, hR⟩ := ends (g c β / N)
  have out : ∀ a, 0 < a → ∀ b, R < |b| → g a b < g c β := fun a ha b hb => by
    have := mul_lt_mul_of_pos_left (hR b hb) hN
    rw [mul_div_cancel₀ _ hN.ne'] at this
    exact (hg a ha b).trans_lt this
  have inR : |β| ≤ R := by by_contra hc'; exact lt_irrefl _ (out c (u0.trans uc) β (not_le.mp hc'))
  have me : (c, β) ∈ Icc u v ×ˢ Icc (-R) R := ⟨⟨uc.le, cv.le⟩, abs_le.mp inR⟩
  obtain ⟨p, hp, top⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMaxOn ⟨_, me⟩ (cont.mono fun q (hq : q ∈ Icc u v ×ˢ Icc (-R) R) => ⟨u0.trans_le hq.1.1, mem_univ _⟩)
  have hVp : g c β ≤ g p.1 p.2 := top me
  refine ⟨p, lt_of_le_of_ne hp.1.1 fun h => ?_, lt_of_le_of_ne hp.1.2 fun h => ?_, fun a ha b => ?_, fun b => ⟨(hu b).trans_le hVp, (hv b).trans_le hVp⟩⟩
  · rw [← h] at hVp; exact absurd (hu p.2) (not_lt.mpr hVp)
  · rw [h] at hVp; exact absurd (hv p.2) (not_lt.mpr hVp)
  · by_cases hb : |b| ≤ R
    · exact top (show (a, b) ∈ Icc u v ×ˢ Icc (-R) R from ⟨ha, abs_le.mp hb⟩)
    · exact (out a (u0.trans_le ha.1) b (not_le.mp hb)).le.trans hVp

lemma windows_nonpos (K : ℕ) {t a : ℝ} (ht : 0 < t) (ha : 0 < a) (b : ℝ) : windows L K t a b ≤ 0 := Finset.sum_nonpos fun i _ => shut_nonpos L (by positivity) b

lemma windows_cont (K : ℕ) {t a : ℝ} (ht : 0 < t) (ha : 0 < a) (b : ℝ) : ContinuousAt (fun q : ℝ × ℝ => windows L K t q.1 q.2) (a, b) := by
  refine tendsto_finsetSum _ fun i _ => ?_
  exact ContinuousAt.comp (g := fun q : ℝ × ℝ => shut L q.1 q.2) (f := fun q : ℝ × ℝ => (q.1 * t ^ (2 * i), q.2)) (x := (a, b)) (shut_cont L (by positivity) b) (by fun_prop)

/-- A scale at which the sum over the windows, on the line `b = β`, is higher at `K` places than at the edges about each. -/
lemma good_scale (L : Law) (K : ℕ) : ∃ β τ t : ℝ, RisesFalls (loose L) univ β ∧ 0 < τ ∧ 0 < t ∧ t < τ ∧ τ < t⁻¹ ∧ t < 1 ∧ ∀ j < K,
    windows L K t (t ^ (1 - 2 * (j:ℤ))) β < windows L K t (τ * t ^ (-2 * (j:ℤ))) β ∧ windows L K t (t ^ (-1 - 2 * (j:ℤ))) β < windows L K t (τ * t ^ (-2 * (j:ℤ))) β := by
  obtain ⟨β, hβ⟩ := quarter L
  obtain ⟨τ, hτ, hs⟩ := third hβ
  have t0 := shut_limit (L := L) (β := β) self_mem_nhdsWithin (share_near β) (by norm_num) (by norm_num)
  have t1 := shut_limit (L := L) (β := β) (eventually_gt_atTop 0) (share_far hβ) (by norm_num) (by norm_num)
  have tv : shut L τ β = top3 := by rw [shut_share hτ, hs, top3]
  have hl : log (1 / 2) + 2 * log (1 - 1 / 2) < top3 := by have := low_lt; rwa [low] at this
  have hr : log (1 / 4) + 2 * log (1 - 1 / 4) < top3 := by have := far_lt; rwa [far] at this
  have hev : ∀ᶠ t : ℝ in 𝓝[>] 0, ∀ j ∈ Finset.range K, windows L K t (t ^ (1 - 2 * (j:ℤ))) β < windows L K t (τ * t ^ (-2 * (j:ℤ))) β ∧ windows L K t (t ^ (-1 - 2 * (j:ℤ))) β < windows L K t (τ * t ^ (-2 * (j:ℤ))) β :=
    (Finset.eventually_all _).mpr fun j hj => scales (ψ := fun x => shut L x β) t0 t1 hτ tv hl hr K (Finset.mem_range.mp hj)
  have hsmall : ∀ᶠ t : ℝ in 𝓝[>] 0, t < τ ∧ t < 1 / τ ∧ t < 1 := ((eventually_lt_nhds hτ).and ((eventually_lt_nhds (by positivity)).and (eventually_lt_nhds one_pos))).filter_mono nhdsWithin_le_nhds
  obtain ⟨t, ⟨hline, htτ, htτ', ht1⟩, ht⟩ := ((hev.and hsmall).and self_mem_nhdsWithin).exists
  have ht : 0 < t := ht
  exact ⟨β, τ, t, loose_top hβ, hτ, ht, htτ, by rw [lt_inv_comm₀ hτ ht]; simpa using htτ', ht1, fun j hj => hline j (Finset.mem_range.mpr hj)⟩

/-- **Theorem 8** of counting_peaks.rst, for any law with a continuous density above 0, so for the Logistic and the LogLogistic: `K` strips that do not meet, each with a point inside that is as high as any in the closed strip, and higher than all on its edges. -/
theorem strips_any_law (L : Law) (K : ℕ) : ∃ (N : ℕ) (t : ℝ), 0 < N ∧ 0 < t ∧ ∃ (e₀ e₁ : Fin K → ℝ) (p : Fin K → ℝ × ℝ), (∀ i j, i < j → e₁ i ≤ e₀ j) ∧
    ∀ j, 0 < e₀ j ∧ e₀ j < (p j).1 ∧ (p j).1 < e₁ j ∧ (∀ a ∈ Icc (e₀ j) (e₁ j), ∀ b, L.lik (anyRows N K t) a b ≤ L.lik (anyRows N K t) (p j).1 (p j).2) ∧
      ∀ b, L.lik (anyRows N K t) (e₀ j) b < L.lik (anyRows N K t) (p j).1 (p j).2 ∧ L.lik (anyRows N K t) (e₁ j) b < L.lik (anyRows N K t) (p j).1 (p j).2 := by
  obtain ⟨β, τ, t, top, hτ, ht, htτ, htτ', ht1, hline⟩ := good_scale L K
  have wcb : ∀ a, 0 < a → ContinuousAt (fun b => windows L K t a b) β := fun a ha =>
    ContinuousAt.comp (g := fun q : ℝ × ℝ => windows L K t q.1 q.2) (f := fun b : ℝ => (a, b)) (x := β) (windows_cont K ht ha β) (by fun_prop)
  have hN : ∀ᶠ N : ℕ in atTop, 0 < N ∧ ∀ j ∈ Finset.range K, (∀ b, N * loose L b + windows L K t (t ^ (1 - 2 * (j:ℤ))) b < N * loose L β + windows L K t (τ * t ^ (-2 * (j:ℤ))) β) ∧
      ∀ b, N * loose L b + windows L K t (t ^ (-1 - 2 * (j:ℤ))) b < N * loose L β + windows L K t (τ * t ^ (-2 * (j:ℤ))) β := by
    refine (eventually_gt_atTop 0).and ((Finset.eventually_all _).mpr fun j hj => ?_)
    have hj := hline j (Finset.mem_range.mp hj)
    have p1 : 0 < t ^ (1 - 2 * (j:ℤ)) := by positivity
    have p2 : 0 < t ^ (-1 - 2 * (j:ℤ)) := by positivity
    exact (large_weight_line top (windows_nonpos K ht p1) (wcb _ p1) hj.1).and (large_weight_line top (windows_nonpos K ht p2) (wcb _ p2) hj.2)
  obtain ⟨N, hN0, hN⟩ := hN.exists
  have hN' : (0:ℝ) < N := Nat.cast_pos.mpr hN0
  have cont : ContinuousOn (fun q : ℝ × ℝ => L.lik (anyRows N K t) q.1 q.2) (Ioi 0 ×ˢ univ) := by
    simp only [lik_rows]
    exact fun q hq => ((continuous_const.mul ((loose_cont L).comp continuous_snd)).continuousAt.add (windows_cont K ht hq.1 q.2)).continuousWithinAt
  have below : ∀ a, 0 < a → ∀ b, L.lik (anyRows N K t) a b ≤ N * loose L b := fun a ha b => by rw [lik_rows]; linarith [windows_nonpos (L := L) K ht ha b]
  have strip : ∀ j : Fin K, ∃ p : ℝ × ℝ, t ^ (1 - 2 * ((j:ℕ):ℤ)) < p.1 ∧ p.1 < t ^ (-1 - 2 * ((j:ℕ):ℤ)) ∧ (∀ a ∈ Icc (t ^ (1 - 2 * ((j:ℕ):ℤ))) (t ^ (-1 - 2 * ((j:ℕ):ℤ))), ∀ b, L.lik (anyRows N K t) a b ≤ L.lik (anyRows N K t) p.1 p.2) ∧
      ∀ b, L.lik (anyRows N K t) (t ^ (1 - 2 * ((j:ℕ):ℤ))) b < L.lik (anyRows N K t) p.1 p.2 ∧ L.lik (anyRows N K t) (t ^ (-1 - 2 * ((j:ℕ):ℤ))) b < L.lik (anyRows N K t) p.1 p.2 := by
    intro j
    have hj := hN j (Finset.mem_range.mpr j.2)
    have hz : 0 < t ^ (-2 * ((j:ℕ):ℤ)) := by positivity
    have uc : t ^ (1 - 2 * ((j:ℕ):ℤ)) < τ * t ^ (-2 * ((j:ℕ):ℤ)) := by
      rw [show 1 - 2 * ((j:ℕ):ℤ) = 1 + -2 * ((j:ℕ):ℤ) by ring, zpow_add₀ ht.ne', zpow_one]; exact mul_lt_mul_of_pos_right htτ hz
    have cv : τ * t ^ (-2 * ((j:ℕ):ℤ)) < t ^ (-1 - 2 * ((j:ℕ):ℤ)) := by
      rw [show -1 - 2 * ((j:ℕ):ℤ) = -1 + -2 * ((j:ℕ):ℤ) by ring, zpow_add₀ ht.ne', zpow_neg_one]; exact mul_lt_mul_of_pos_right htτ' hz
    exact one_strip (β := β) hN' (by positivity) uc cv cont below loose_ends (fun b => by rw [lik_rows, lik_rows]; exact hj.1 b) fun b => by rw [lik_rows, lik_rows]; exact hj.2 b
  choose p h0 h1 h2 h3 using strip
  refine ⟨N, t, hN0, ht, fun j => t ^ (1 - 2 * ((j:ℕ):ℤ)), fun j => t ^ (-1 - 2 * ((j:ℕ):ℤ)), p, fun i j hij => ?_, fun j => ⟨by positivity, h0 j, h1 j, h2 j, h3 j⟩⟩
  exact zpow_le_zpow_right_of_le_one₀ ht ht1.le (by have : (i:ℕ) < j := hij; omega)

end Surpyval.CountingPeaksAnyLaw

#print axioms Surpyval.CountingPeaksAnyLaw.strips_any_law
