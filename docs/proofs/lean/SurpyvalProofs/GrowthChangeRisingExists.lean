import SurpyvalProofs.GrowthChangeRisingCeiling
import SurpyvalProofs.GrowthChangeExists

/-!
# A change at a time in `YamadaDelayedS` and `RayleighDefects`: when there is a best fit

The last part of Theorem 15b of `docs/proofs/growth.rst`: `growth_rising_many` over many times of the change and `growth_rising_given` at a given one, in the parameters of the package; `growth_rising_enough` the condition that is enough, with the numbers of the page in `rising_expected`; and `growth_rising_none`, by which the package says that there is none.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthChangeRisingExists

open GrowthRates GrowthChangeModel GrowthChangeBest GrowthChangeRising GrowthChangeRisingBest GrowthChangeRisingCeiling GrowthChangeExists

variable {ι : Type*} [Fintype ι] {D : OneSystem ι}

/-- **Theorem 15b** of growth.rst, over many times, some failure being later than each end just before a failure: there is a best fit if and only if some `P(r, p)` with `r > 0` is at least as high as every `P(0, p)`. -/
theorem growth_rising_many {J : Type*} [Finite J] [Nonempty J] (h : D.Legal) (hx : ∀ i, 0 < D.x i) {K : ℕ} (hK : 1 ≤ K) {E : J → Finset ι} {y z : J → ℝ} (g : Gaps D E y z) (later : ∀ j, ∃ i, i ∉ E j ∧ z j < D.x i) :
    (∃ j, ∃ τ ∈ Icc (y j) (z j), ∃ r, 0 < r ∧ ∃ p ∈ Ioo (0:ℝ) 1, ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ r', 0 < r' → ∀ p' ∈ Ioo (0:ℝ) 1, riseQ K D (E j') τ' r' p' ≤ riseQ K D (E j) τ r p) ↔
    ∃ j, ∃ τ ∈ Icc (y j) (z j), ∃ r, 0 < r ∧ ∃ p ∈ Ioo (0:ℝ) 1, ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ p' ∈ Ioo (0:ℝ) 1, riseQ K D (E j') τ' 0 p' ≤ riseQ K D (E j) τ r p := by
  constructor
  · rintro ⟨j, τ, hτ, r, hr, p, hp, top⟩
    refine ⟨j, τ, hτ, r, hr, p, hp, fun j' τ' hτ' p' hp' => ?_⟩
    have pl := in_place h hx (g.le j') (g.first j') (g.last j') hτ'
    have c := (slopeR_right h hx pl 0 hp' (K := K)).continuousAt
    refine le_of_tendsto (c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))) ?_
    filter_upwards [self_mem_nhdsWithin] with r' hr' using top j' τ' hτ' r' hr' p' hp'
  · rintro ⟨j, τ, hτ, r, hr, p, hp, top⟩
    choose t ht s hs q hq best using fun j => growth_rising_best h hx (g.le j) (g.first j) (g.last j) hK (later j)
    obtain ⟨k, hk⟩ := Finite.exists_max fun j => riseQ K D (E j) (t j) (s j) (q j)
    have tk : t k ∈ Icc (y k) (z k) := by rcases ht k with e | e <;> rw [e]; exacts [left_mem_Icc.2 (g.le k), right_mem_Icc.2 (g.le k)]
    have all : ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ r', 0 < r' → ∀ p' ∈ Ioo (0:ℝ) 1, riseQ K D (E j') τ' r' p' ≤ riseQ K D (E k) (t k) (s k) (q k) := fun j' τ' hτ' r' hr' p' hp' => (best j' τ' hτ' r' hr'.le p' hp').trans (hk j')
    rcases (show 0 ≤ s k from hs k).eq_or_lt with e | e
    · refine ⟨j, τ, hτ, r, hr, p, hp, fun j' τ' hτ' r' hr' p' hp' => (all j' τ' hτ' r' hr' p' hp').trans ?_⟩
      rw [← e]; exact top k _ tk _ (hq k)
    · exact ⟨k, t k, tk, s k, e, q k, hq k, all⟩

/-! ## Enough, and none -/

section
variable {E : Finset ι} {τ : ℝ} (h : D.Legal) (hx : ∀ i, 0 < D.x i) (pl : Place D E τ) {K : ℕ}
include h hx pl

/-- **Theorem 15b** of growth.rst, enough: if at some `p`, as at the best one for `r = 0`, the failures' mean of `z ^ K` is below what that limit expects, some curve has a higher `P`. -/
theorem growth_rising_enough {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) (cond : powers K D E τ p / D.N < meanK K 0 ((1 - p) * D.s / τ)) : ∃ r, 0 < r ∧ riseQ K D E τ 0 p < riseQ K D E τ r p := by
  rw [div_lt_iff₀ (N_pos h)] at cond
  have s : 0 < slopeR K D E τ 0 p := by unfold slopeR; linarith
  have d := (hasDerivAt_iff_tendsto_slope.1 (slopeR_right h hx pl 0 hp (K := K))).mono_left (nhdsWithin_mono _ (show Ioi (0:ℝ) ⊆ {0}ᶜ from fun x hx => (ne_of_gt hx : x ≠ 0)))
  obtain ⟨r, g, hr⟩ := ((d.eventually (lt_mem_nhds s)).and self_mem_nhdsWithin).exists
  have hr : 0 < r := hr
  rw [slope_def_field, sub_zero, lt_div_iff₀ hr, zero_mul, sub_pos] at g
  exact ⟨r, hr, g⟩

/-- What the limit expects: `2 (1 - σ³) / (3 (1 - σ²))` for `YamadaDelayedS` and `(1 + σ²) / 2` for `RayleighDefects`. -/
theorem rising_expected {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) : meanK 1 0 ((1 - p) * D.s / τ) = 2 * (1 - ((1 - p) * D.s / τ) ^ 3) / (3 * (1 - ((1 - p) * D.s / τ) ^ 2)) ∧ meanK 2 0 ((1 - p) * D.s / τ) = (1 + ((1 - p) * D.s / τ) ^ 2) / 2 := by
  obtain ⟨s0, s1⟩ := sig_in h hx pl hp.1.le hp.2.le
  rw [mean_flat s0 s1, mean_flat s0 s1]
  set σ := (1 - p) * D.s / τ
  have q : 1 - σ ^ 2 ≠ 0 := by have : 0 < 1 - σ ^ 2 := by nlinarith
                               exact this.ne'
  constructor
  · norm_num
  · rw [div_eq_div_iff (by push_cast; exact mul_ne_zero (by norm_num) q) two_ne_zero]; push_cast; ring

/-- Where the slope of `P` in `r` at 0 is not above 0, every curve with that `p` is below the limit with it. -/
lemma below_limit (hK : 1 ≤ K) {p r : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) (hr : 0 < r) (s : slopeR K D E τ 0 p ≤ 0) : riseQ K D E τ r p < riseQ K D E τ 0 p := by
  have a := below_r h hx pl hK hp (r / 2) r
  have b := below_r h hx pl hK hp (r / 2) 0
  have c := slopeR_falls h hx pl hK hp (show (0:ℝ) < r / 2 by linarith)
  have c : slopeR K D E τ (r / 2) p < slopeR K D E τ 0 p := c
  have d := below_r h hx pl hK hp 0 (r / 2)
  have e := mul_neg_of_neg_of_pos (c.trans_le s) (show 0 < r - r / 2 by linarith)
  have f := mul_nonpos_of_nonpos_of_nonneg s (show 0 ≤ r / 2 - 0 by linarith)
  linarith
end

/-- How the package says that there is none: each curve is below some limit, or the slope in `r` at 0 with its `p` is not above 0. -/
theorem growth_rising_none {J : Type*} (h : D.Legal) (hx : ∀ i, 0 < D.x i) {K : ℕ} (hK : 1 ≤ K) {E : J → Finset ι} {y z : J → ℝ} (g : Gaps D E y z)
    (cover : ∀ j, ∀ τ ∈ Icc (y j) (z j), ∀ r, 0 < r → ∀ p ∈ Ioo (0:ℝ) 1, (∃ j', ∃ τ' ∈ Icc (y j') (z j'), ∃ p' ∈ Ioo (0:ℝ) 1, riseQ K D (E j) τ r p < riseQ K D (E j') τ' 0 p') ∨ slopeR K D (E j) τ 0 p ≤ 0) :
    ¬∃ j, ∃ τ ∈ Icc (y j) (z j), ∃ r, 0 < r ∧ ∃ p ∈ Ioo (0:ℝ) 1, ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ r', 0 < r' → ∀ p' ∈ Ioo (0:ℝ) 1, riseQ K D (E j') τ' r' p' ≤ riseQ K D (E j) τ r p := by
  rintro ⟨j, τ, hτ, r, hr, p, hp, top⟩
  have lim : ∀ j', ∀ τ' ∈ Icc (y j') (z j'), ∀ p' ∈ Ioo (0:ℝ) 1, riseQ K D (E j') τ' 0 p' ≤ riseQ K D (E j) τ r p := fun j' τ' hτ' p' hp' => by
    have pl := in_place h hx (g.le j') (g.first j') (g.last j') hτ'
    refine le_of_tendsto ((slopeR_right h hx pl 0 hp' (K := K)).continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))) ?_
    filter_upwards [self_mem_nhdsWithin] with r' hr' using top j' τ' hτ' r' hr' p' hp'
  rcases cover j τ hτ r hr p hp with ⟨j', τ', hτ', p', hp', l⟩ | s
  · exact absurd (lim j' τ' hτ' p' hp') (not_le.2 l)
  · exact absurd (lim j τ hτ p hp) (not_le.2 (below_limit h hx (in_place h hx (g.le j) (g.first j) (g.last j) hτ) hK hp hr s))

/-! ## In the parameters of the package, at a given time -/

/-- No change at `τ` is more likely: the paces are `b` and `c`, the scale `A`. -/
def IsRisingBest (K : ℕ) (D : OneSystem ι) (τ A b c : ℝ) : Prop := 0 < A ∧ 0 < b ∧ 0 < c ∧ ∀ A' b' c', 0 < A' → 0 < b' → 0 < c' → growthLik D.hist (pacedK K (1 / K) b' c' τ) A' ≤ growthLik D.hist (pacedK K (1 / K) b c τ) A

section
variable {τ : ℝ} (h : D.Legal) (hx : ∀ i, 0 < D.x i) (h1 : D.s < τ) (h2 : τ < D.T)
include h hx h1 h2

lemma rising_best_iff (K : ℕ) {A b c : ℝ} : IsRisingBest K D τ A b c ↔ 0 < b ∧ 0 < c ∧ A = D.hist.N / D.hist.G (pacedK K (1 / K) b c τ) ∧ ∀ b' c', 0 < b' → 0 < c' → riseL K D (upTo D τ) (1 / K) b' c' τ ≤ riseL K D (upTo D τ) (1 / K) b c τ := by
  have H := hist_legal h
  have fin : ∀ b c, 0 < b → 0 < c → D.hist.Finite (pacedK K (1 / K) b c τ) := fun b c hb hc => (rising_change_model h hx hb hc h1 h2 K _).1.1
  have val : ∀ b c, 0 < b → 0 < c → growthLik D.hist (pacedK K (1 / K) b c τ) (D.hist.N / D.hist.G (pacedK K (1 / K) b c τ)) = riseL K D (upTo D τ) (1 / K) b c τ + D.hist.N * log D.hist.N - D.hist.N := fun b c hb hc => by
    rw [(growth_best_scale H (fin b c hb hc)).1, (rising_change_model h hx hb hc h1 h2 K _).1.2]
  have sp : ∀ b c, 0 < b → 0 < c → 0 < D.hist.N / D.hist.G (pacedK K (1 / K) b c τ) := fun b c hb hc => div_pos H.N_pos (fin b c hb hc).over_all
  constructor
  · rintro ⟨hA, hb, hc, top⟩
    have ea : A = D.hist.N / D.hist.G (pacedK K (1 / K) b c τ) := by
      by_contra hne
      exact absurd (top _ _ _ (sp b c hb hc) hb hc) (not_le.2 ((growth_best_scale H (fin b c hb hc)).2 A hA hne))
    refine ⟨hb, hc, ea, fun b' c' hb' hc' => ?_⟩
    have := top _ _ _ (sp b' c' hb' hc') hb' hc'
    rw [ea, val b c hb hc, val b' c' hb' hc'] at this; linarith
  · rintro ⟨hb, hc, rfl, top⟩
    refine ⟨sp b c hb hc, hb, hc, fun A' b' c' hA' hb' hc' => ?_⟩
    have x : growthLik D.hist (pacedK K (1 / K) b' c' τ) A' ≤ growthLik D.hist (pacedK K (1 / K) b' c' τ) (D.hist.N / D.hist.G (pacedK K (1 / K) b' c' τ)) := by
      rcases eq_or_ne A' (D.hist.N / D.hist.G (pacedK K (1 / K) b' c' τ)) with e | e
      · rw [e]
      · exact ((growth_best_scale H (fin b' c' hb' hc')).2 A' hA' e).le
    refine x.trans ?_
    rw [val b c hb hc, val b' c' hb' hc']; linarith [top b' c' hb' hc']

/-- Every place with `r > 0` is a model of the package. -/
lemma places_back {K : ℕ} (hK : 1 ≤ K) {E : Finset ι} (hE : ∀ i ∉ E, τ ≤ D.x i) {r p : ℝ} (hr : 0 < r) (hp : p ∈ Ioo (0:ℝ) 1) : ∃ b c, 0 < b ∧ 0 < c ∧ riseL K D E (1 / K) b c τ = riseQ K D E τ r p := by
  have K0 : (0:ℝ) < K := by exact_mod_cast hK
  have t0 := h.s_nonneg.trans_lt h1
  set ρ := (K * r) ^ ((1:ℝ) / K) with eρ
  have r0 : 0 < ρ := rpow_pos_of_pos (mul_pos K0 hr) _
  have e : ρ ^ K = K * r := by rw [eρ, ← rpow_natCast, ← rpow_mul (mul_pos K0 hr).le, one_div_mul_cancel K0.ne', rpow_one]
  have b0 : 0 < (1 - p) / τ := div_pos (sub_pos.2 hp.2) t0
  have c0 : 0 < p / (D.T - τ) := div_pos hp.1 (sub_pos.2 h2)
  refine ⟨ρ * ((1 - p) / τ), ρ * (p / (D.T - τ)), mul_pos r0 b0, mul_pos r0 c0, ?_⟩
  rw [rise_rescale h hx b0 c0 h1 h2 K (1 / K) hE r0, e, ← mul_assoc, one_div_mul_cancel K0.ne', one_mul]; rfl

/-- **Theorem 15b** of growth.rst, at a given `τ`, with a failure up to it and one after it: a `YamadaDelayedS` (`K = 1`) or a `RayleighDefects` (`K = 2`) with a change there has a best fit if and only if some `P(r, p)` with `r > 0` is at least as high as every `P(0, p)`. -/
theorem growth_rising_given {K : ℕ} (hK : 1 ≤ K) (first : ∃ i, D.x i ≤ τ) (after : ∃ i, τ < D.x i) :
    (∃ A b c, IsRisingBest K D τ A b c) ↔ ∃ r, 0 < r ∧ ∃ p ∈ Ioo (0:ℝ) 1, ∀ p' ∈ Ioo (0:ℝ) 1, riseQ K D (upTo D τ) τ 0 p' ≤ riseQ K D (upTo D τ) τ r p := by
  have K0 : (0:ℝ) < K := by exact_mod_cast hK
  obtain ⟨pl, late⟩ := given_place h1 h2 first after
  have m := growth_rising_many (J := Unit) h hx hK (E := fun _ => upTo D τ) (y := fun _ => τ) (z := fun _ => τ) ⟨fun _ => le_rfl, fun _ => pl, fun _ => pl⟩ fun _ => late
  constructor
  · rintro ⟨A, b, c, hb⟩
    obtain ⟨b0, c0, -, top⟩ := (rising_best_iff h hx h1 h2 K).1 hb
    obtain ⟨a1, a2, a3⟩ := rise_places h hx h1 h2 K (1 / K) pl.late b0 c0
    obtain ⟨-, t, ht, r, hr, p, hp, top'⟩ := m.1 ⟨(), τ, ⟨le_rfl, le_rfl⟩, _, mul_pos (one_div_pos.2 K0) (pow_pos a2 K), _, a1, fun _ t ht r' hr' p' hp' => by
      have et : t = τ := le_antisymm ht.2 ht.1
      obtain ⟨b', c', hb', hc', e⟩ := places_back h hx h1 h2 hK pl.late hr' hp'
      rw [et, ← a3, ← e]; exact top b' c' hb' hc'⟩
    have et : t = τ := le_antisymm ht.2 ht.1
    subst et
    exact ⟨r, hr, p, hp, fun p' hp' => top' () _ ⟨le_rfl, le_rfl⟩ p' hp'⟩
  · rintro ⟨r, hr, p, hp, top⟩
    obtain ⟨-, t, ht, r', hr', p', hp', top'⟩ := m.2 ⟨(), τ, ⟨le_rfl, le_rfl⟩, r, hr, p, hp, fun _ t ht p' hp' => by
      have et : t = τ := le_antisymm ht.2 ht.1
      rw [et]; exact top p' hp'⟩
    have et : t = τ := le_antisymm ht.2 ht.1
    subst et
    obtain ⟨b, c, hb, hc, e⟩ := places_back h hx h1 h2 hK pl.late hr' hp'
    refine ⟨_, b, c, (rising_best_iff h hx h1 h2 K).2 ⟨hb, hc, rfl, fun b' c' hb' hc' => ?_⟩⟩
    obtain ⟨a1, a2, a3⟩ := rise_places h hx h1 h2 K (1 / K) pl.late hb' hc'
    rw [e, a3]; exact top' () _ ⟨le_rfl, le_rfl⟩ _ (mul_pos (one_div_pos.2 K0) (pow_pos a2 K)) _ a1
end

end Surpyval.GrowthChangeRisingExists

#print axioms Surpyval.GrowthChangeRisingExists.growth_rising_many
#print axioms Surpyval.GrowthChangeRisingExists.growth_rising_enough
#print axioms Surpyval.GrowthChangeRisingExists.rising_expected
#print axioms Surpyval.GrowthChangeRisingExists.growth_rising_none
#print axioms Surpyval.GrowthChangeRisingExists.growth_rising_given
