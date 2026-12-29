import SurpyvalProofs.AdditiveIntervalsLaws
import SurpyvalProofs.SpreadLaws

/-!
# Additive hazards: more baselines that gather at an age

Lemma A1 of `docs/proofs/additive_distributional.rst` (`rising_after`, `rising_logConcave`) and the baselines of its section "More baselines" whose hazard rises.
`evenly_of_rising`: a family of baselines with rising hazards gathers at `A` if before `A` the cumulative hazard goes to 0, after `A` to
infinity, and at `A` it stays put with a hazard that goes to infinity. So Theorems A1 and A11 (`additive_no_limit_path`, `additive_no_limit_looked`) hold for

* any law with a place, a spread and a log-concave density (`placed_gathers`), a GumbelLEV among them (`gumbelLEV_gathers`),
* a Gompertz (`gompertz_gathers`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveMoreLaws

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit Surpyval.AdditiveIntervals GeneralLogConcave

/-! ## Lemma A1 -/

/-- Where the hazard rises from `A` to `x`, what is gathered between is at most the time times the hazard at `x`. -/
lemma rising_bound {B : Base} {A x : ℝ} (hAx : A ≤ x) (hs : ∀ y ∈ Icc A x, HasDerivAt B.cum (B.haz y) y) (hr : ∀ y ∈ Icc A x, B.haz y ≤ B.haz x) : B.cum x - B.cum A ≤ (x - A) * B.haz x := by
  rcases hAx.eq_or_lt with rfl | h
  · simp
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope B.cum B.haz h (fun y hy => (hs y hy).continuousAt.continuousWithinAt) fun y hy => hs y (Ioo_subset_Icc_self hy)
    rw [eq_div_iff (by linarith)] at e
    nlinarith [hr c (Ioo_subset_Icc_self hc)]

variable {α : Type*} {l : Filter α} {B : α → Base} {A : ℝ}

/-- **Lemma A1** of additive_distributional.rst. If the cumulative hazard has a limit at `A` and goes to infinity at `r > A`, and the hazard rises from `A` to `r`, then `r h₀(r) / H₀(r)` is in the end above a number that is above 1: any one below `r / (r - A)`. -/
theorem additive_rising_after {r H : ℝ} (hA : 0 < A) (hr : A < r) (hH : Tendsto (fun k => (B k).cum A) l (𝓝 H)) (hinf : Tendsto (fun k => (B k).cum r) l atTop)
    (hs : ∀ᶠ k in l, ∀ y ∈ Icc A r, HasDerivAt (B k).cum ((B k).haz y) y) (hrise : ∀ᶠ k in l, ∀ y ∈ Icc A r, (B k).haz y ≤ (B k).haz r) :
    1 < r / (r - A) ∧ ∀ κ, κ < r / (r - A) → ∀ᶠ k in l, κ * (B k).cum r ≤ r * (B k).haz r := by
  have h0 : 0 < r - A := sub_pos.2 hr
  refine ⟨by rw [lt_div_iff₀ h0]; linarith, fun κ hκ => ?_⟩
  rw [lt_div_iff₀ h0] at hκ
  have h1 : Tendsto (fun k => (r - κ * (r - A)) * (B k).cum r - r * (B k).cum A) l atTop :=
    (tendsto_atTop_add_const_right l (-(r * (H + 1))) (hinf.const_mul_atTop (by linarith : 0 < r - κ * (r - A)))).congr' EventuallyEq.rfl |> fun h =>
      tendsto_atTop_mono' _ (by
        filter_upwards [hH.eventually_lt_const (lt_add_one H)] with k hk
        have := mul_le_mul_of_nonneg_left hk.le (hA.trans hr).le
        linarith) h
  filter_upwards [hs, hrise, h1.eventually_ge_atTop 0] with k k1 k2 k3
  have k4 := rising_bound hr.le k1 k2
  have k5 := mul_le_mul_of_nonneg_left k4 (hA.trans hr).le
  have : (r - A) * (κ * (B k).cum r) ≤ (r - A) * (r * (B k).haz r) := by linarith
  exact le_of_mul_le_mul_left this h0

/-- **Lemma A1** of additive_distributional.rst, its last sentence: the hazard of a law with a log-concave density rises. -/
theorem additive_rising_logConcave {F g ψ : ℝ → ℝ} (h : LogConcaveLaw F g ψ) : Monotone fun z => g z / (1 - F z) := by
  have h1 : Antitone fun z => (fun z => g (-z)) z / (fun z => 1 - F (-z)) z := by
    refine antitone_of_deriv_nonpos (fun z => (h.flip.hasDeriv_log_below z).2.differentiableAt) fun z => ?_
    rw [(h.flip.hasDeriv_log_below z).2.deriv]
    exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (h.flip.pos z).le (by linarith [(h.flip.below z).1])) (sq_nonneg _)
  intro x y hxy
  have := h1 (neg_le_neg hxy)
  simpa using this

/-! ## Baselines whose hazard rises -/

/-- A family whose hazards rise from `A` on, whose cumulative hazard goes to 0 before `A`, has a limit above 0 at `A` and goes to infinity after it, and whose hazard goes to infinity at `A`, gathers evenly, as far as any age. -/
lemma evenly_of_rising (hA : 0 < A) (hhaz : ∀ᶠ k in l, ∀ x > 0, 0 ≤ (B k).haz x) (hcum : ∀ᶠ k in l, ∀ x ≥ 0, 0 ≤ (B k).cum x) (hs : ∀ᶠ k in l, ∀ x > 0, HasDerivAt (B k).cum ((B k).haz x) x)
    (hrise : ∀ᶠ k in l, MonotoneOn (B k).haz (Ici A)) (hbefore : ∀ x > 0, x < A → Tendsto (fun k => (B k).cum x) l (𝓝 0)) (hat : ∃ H > 0, Tendsto (fun k => (B k).cum A) l (𝓝 H))
    (hinf : Tendsto (fun k => (B k).haz A) l atTop) (hafter : ∀ x > A, Tendsto (fun k => (B k).cum x) l atTop) : GathersEvenly l B A fun _ => True where
  haz_nonneg := hhaz
  cum_nonneg := hcum
  slope := hs
  before := hbefore
  cum_at := hat
  haz_at := hinf
  later x hx := ⟨hafter x hx, tendsto_atTop_mono' _ (hrise.mono fun k hk => hk (mem_Ici.2 le_rfl) (mem_Ici.2 (le_of_lt hx)) (le_of_lt hx)) hinf⟩
  even r b hr hrb _ := by
    obtain ⟨H, hH, hHt⟩ := hat
    have hb0 : 0 < b - A := by linarith
    have hr0 : 0 < r - A := by linarith
    -- half of the way to `b / (b - A)`
    refine ⟨1 + A / (2 * (b - A)), by linarith [div_pos hA (by linarith : 0 < 2 * (b - A))], ?_⟩
    have h1 : Tendsto (fun k => A / 2 * (B k).cum r - b * (H + 1)) l atTop := tendsto_atTop_add_const_right _ _ ((hafter r hr).const_mul_atTop (by linarith))
    filter_upwards [hs, hrise, hHt.eventually_lt_const (lt_add_one H), h1.eventually_ge_atTop 0, hhaz] with k k1 k2 k3 k4 k5 x hx
    have hxA : A < x := hr.trans_le hx.1
    have hx0 : 0 < x := hA.trans hxA
    have m1 := rising_bound (B := B k) hxA.le (fun y hy => k1 y (hA.trans_le hy.1)) fun y hy => k2 (mem_Ici.2 hy.1) (mem_Ici.2 hxA.le) hy.2
    have m2 : (B k).cum r ≤ (B k).cum x := by
      rcases hx.1.eq_or_lt with h | h
      · rw [h]
      · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (B k).cum (B k).haz h (fun y hy => (k1 y (hA.trans (hr.trans_le hy.1))).continuousAt.continuousWithinAt)
          fun y hy => k1 y (hA.trans (hr.trans hy.1))
        rw [eq_div_iff (by linarith)] at e
        have := mul_nonneg (k5 c (hA.trans (hr.trans hc.1))) (sub_pos.2 h).le
        linarith
    have hK : 0 ≤ (B k).cum x := by nlinarith
    have hxb : x - A ≤ b - A := by linarith [hx.2]
    -- `(1 + A / (2 (b - A))) (x - A) ≤ x - A / 2`
    have m3 : (1 + A / (2 * (b - A))) * (x - A) ≤ x - A / 2 := by
      have : A / (2 * (b - A)) * (x - A) ≤ A / 2 := by
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by linarith) two_pos]
        nlinarith [mul_le_mul_of_nonneg_left hxb hA.le]
      linarith
    have m4 := mul_le_mul_of_nonneg_right m3 hK
    have m5 : x * ((B k).cum x - (B k).cum A) ≤ (x - A) * (x * (B k).haz x) := by nlinarith [mul_le_mul_of_nonneg_left m1 hx0.le]
    have m6 : x * (B k).cum A ≤ A / 2 * (B k).cum x := by
      have : x * (B k).cum A ≤ b * (H + 1) := by
        rcases le_or_gt 0 ((B k).cum A) with h | h
        · exact mul_le_mul hx.2 k3.le h (by linarith)
        · have := mul_neg_of_pos_of_neg hx0 h; nlinarith
      have := mul_le_mul_of_nonneg_left m2 (by linarith : 0 ≤ A / 2)
      linarith
    have : (x - A) * ((1 + A / (2 * (b - A))) * (B k).cum x) ≤ (x - A) * (x * (B k).haz x) := by nlinarith
    exact le_of_mul_le_mul_left this (sub_pos.2 hxA)

/-! ### A place and a spread, with a log-concave density -/

/-- The law on the line with the place `A` and one over the spread `s`. -/
noncomputable def placed (F g : ℝ → ℝ) (A s : ℝ) : Base where
  haz x := s * (g (s * (x - A)) / (1 - F (s * (x - A))))
  cum x := -log (1 - F (s * (x - A)))

/-- Every law with a log-concave density on the line gathers evenly at its place as the spread goes to 0; and at the age 0 its cumulative hazard goes to 0. -/
lemma placed_gathers {F g ψ : ℝ → ℝ} (h : LogConcaveLaw F g ψ) (hA : 0 < A) : GathersEvenly atTop (placed F g A) A (fun _ => True) ∧ ZeroGone atTop (placed F g A) := by
  have hS : ∀ z, 0 < 1 - F z := fun z => sub_pos.2 (h.F_lt_one z)
  have hcum : ∀ z, 0 ≤ -log (1 - F z) := fun z => neg_nonneg.2 (log_nonpos (hS z).le (by linarith [h.F_pos z]))
  have hhaz : ∀ {s : ℝ}, 0 ≤ s → ∀ x, 0 ≤ (placed F g A s).haz x := fun hs x => mul_nonneg hs (div_nonneg (h.pos _).le (hS _).le)
  have hleft : ∀ x, x < A → Tendsto (fun s => (placed F g A s).cum x) atTop (𝓝 0) := fun x hx => by
    have h1 : Tendsto (fun s : ℝ => s * (x - A)) atTop atBot := tendsto_id.atTop_mul_const_of_neg (by linarith)
    have h2 := (((h.low.comp h1).const_sub 1).log (by norm_num)).neg
    simpa [placed] using h2
  refine ⟨evenly_of_rising hA ?_ ?_ ?_ ?_ (fun x _ hx => hleft x hx) ⟨-log (1 - F 0), ?_, ?_⟩ ?_ fun x hx => ?_, hleft 0 hA, ?_⟩
  · filter_upwards [eventually_ge_atTop 0] with s hs x _ using hhaz hs x
  · exact Eventually.of_forall fun s x _ => hcum _
  · refine Eventually.of_forall fun s x _ => ?_
    have h1 : HasDerivAt (fun x => s * (x - A)) s x := (((hasDerivAt_id x).sub_const A).const_mul s).congr_deriv (mul_one s)
    have h2 := ((((h.density (s * (x - A))).comp x h1).const_sub 1).log (hS _).ne').neg
    refine h2.congr_deriv ?_
    simp only [placed, Function.comp_apply]; ring
  · filter_upwards [eventually_ge_atTop 0] with s hs x _ y _ hxy
    exact mul_le_mul_of_nonneg_left (additive_rising_logConcave h (mul_le_mul_of_nonneg_left (sub_le_sub_right hxy A) hs)) hs
  · exact neg_pos.2 (log_neg (hS 0) (by linarith [h.F_pos 0]))
  · simp only [placed, sub_self, mul_zero]; exact tendsto_const_nhds
  · simp only [placed, sub_self, mul_zero]; exact tendsto_id.atTop_mul_const (div_pos (h.pos 0) (hS 0))
  · have h1 : Tendsto (fun s : ℝ => s * (x - A)) atTop atTop := tendsto_id.atTop_mul_const (sub_pos.2 hx)
    have h2 : Tendsto (fun s : ℝ => 1 - F (s * (x - A))) atTop (𝓝[>] 0) :=
      tendsto_nhdsWithin_iff.2 ⟨by simpa using (h.high.comp h1).const_sub 1, Eventually.of_forall fun s => hS _⟩
    exact tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp h2)
  · filter_upwards [eventually_ge_atTop 0] with s hs using hhaz hs 0

/-- A GumbelLEV: with `z = s (x - A)` its survival is `1 - exp (-e ^ (-z))`. -/
lemma gumbelLEV_gathers (hA : 0 < A) : GathersEvenly atTop (placed (SpreadLaws.SpreadLaw.F .gumbelLEV) (SpreadLaws.SpreadLaw.g .gumbelLEV) A) A (fun _ => True) ∧
    ZeroGone atTop (placed (SpreadLaws.SpreadLaw.F .gumbelLEV) (SpreadLaws.SpreadLaw.g .gumbelLEV) A) := placed_gathers (SpreadLaws.SpreadLaw.lc .gumbelLEV) hA

/-! ### A Gompertz -/

/-- `H₀(x) = (e ^ (s x) - 1) / (e ^ (s A) - 1)`: the Gompertz with the shape `s` and the cumulative hazard 1 at `A`. -/
noncomputable def gompertzAt (A s : ℝ) : Base where
  haz x := s * exp (s * x) / (exp (s * A) - 1)
  cum x := (exp (s * x) - 1) / (exp (s * A) - 1)

lemma gompertz_gathers (hA : 0 < A) : GathersEvenly atTop (gompertzAt A) A fun _ => True := by
  have hden : ∀ {s : ℝ}, 0 < s → 0 < exp (s * A) - 1 := fun hs => by have := add_one_lt_exp (mul_pos hs hA).ne'; nlinarith [mul_pos hs hA]
  have hneg : ∀ {c : ℝ}, c < 0 → Tendsto (fun s : ℝ => exp (s * c)) atTop (𝓝 0) := fun hc => tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg hc)
  -- over `e ^ (s A)`
  have hform : ∀ x, ∀ s : ℝ, 0 < s → (gompertzAt A s).cum x = (exp (s * (x - A)) - exp (s * -A)) / (1 - exp (s * -A)) := fun x s hs => by
    have e1 : exp (s * (x - A)) = exp (s * x) * exp (s * -A) := by rw [← exp_add]; congr 1; ring
    have e2 : exp (s * A) * exp (s * -A) = 1 := by rw [← exp_add]; simp
    have h1 := (hden hs).ne'
    have h2 : 1 - exp (s * -A) ≠ 0 := by
      have : exp (s * -A) < 1 := exp_lt_one_iff.2 (by nlinarith [mul_pos hs hA])
      linarith
    simp only [gompertzAt]
    rw [div_eq_div_iff h1 h2, e1]
    linear_combination -(exp (s * x) - 1) * e2
  have hdenlim : Tendsto (fun s : ℝ => 1 - exp (s * -A)) atTop (𝓝 (1 - 0)) := (hneg (by linarith)).const_sub 1
  refine evenly_of_rising hA ?_ ?_ ?_ ?_ (fun x _ hx => ?_) ⟨1, one_pos, ?_⟩ ?_ fun x hx => ?_
  · filter_upwards [eventually_gt_atTop 0] with s hs x _ using div_nonneg (mul_nonneg hs.le (exp_pos _).le) (hden hs).le
  · filter_upwards [eventually_gt_atTop 0] with s hs x hx
    exact div_nonneg (sub_nonneg.2 (one_le_exp (mul_nonneg hs.le hx))) (hden hs).le
  · refine Eventually.of_forall fun s x _ => ?_
    have h1 : HasDerivAt (fun x => exp (s * x)) (exp (s * x) * s) x := (((hasDerivAt_id x).const_mul s).exp).congr_deriv (by simp only [id, mul_one])
    exact ((h1.sub_const 1).div_const (exp (s * A) - 1)).congr_deriv (by simp only [gompertzAt]; ring)
  · filter_upwards [eventually_gt_atTop 0] with s hs x _ y _ hxy
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (exp_le_exp.2 (mul_le_mul_of_nonneg_left hxy hs.le)) hs.le) (hden hs).le
  · have h1 := ((hneg (sub_neg.2 hx)).sub (hneg (by linarith : -A < 0))).div hdenlim (by norm_num)
    rw [sub_zero, zero_div] at h1
    exact h1.congr' (by filter_upwards [eventually_gt_atTop 0] with s hs using (hform x s hs).symm)
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with s hs using (div_self (hden hs).ne').symm
  · refine tendsto_atTop_mono' _ ?_ tendsto_id
    filter_upwards [eventually_gt_atTop 0] with s hs
    simp only [gompertzAt, id]
    rw [le_div_iff₀ (hden hs)]; nlinarith
  · have h1 : Tendsto (fun s : ℝ => exp (s * (x - A)) - 1) atTop atTop := tendsto_atTop_add_const_right _ _ (tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const (sub_pos.2 hx)))
    refine tendsto_atTop_mono' _ ?_ h1
    filter_upwards [eventually_gt_atTop 0] with s hs
    rw [hform x s hs]
    have h2 : 0 < exp (s * -A) := exp_pos _
    have h3 : exp (s * -A) < 1 := exp_lt_one_iff.2 (by nlinarith [mul_pos hs hA])
    rw [le_div_iff₀ (by linarith)]
    have h4 : 1 ≤ exp (s * (x - A)) := one_le_exp (mul_nonneg hs.le (sub_pos.2 hx).le)
    nlinarith

end Surpyval.AdditiveMoreLaws

#print axioms Surpyval.AdditiveMoreLaws.additive_rising_after
#print axioms Surpyval.AdditiveMoreLaws.additive_rising_logConcave
#print axioms Surpyval.AdditiveMoreLaws.evenly_of_rising
#print axioms Surpyval.AdditiveMoreLaws.placed_gathers
#print axioms Surpyval.AdditiveMoreLaws.gompertz_gathers
