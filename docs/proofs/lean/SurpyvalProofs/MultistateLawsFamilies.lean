import SurpyvalProofs.MultistateLawsGather
import SurpyvalProofs.FirstPageFamilies

/-!
# Causes with a law each, and windows: the families of a location and a slope

The laws of `docs/proofs/multistate.rst`, "Causes with a shape each, and windows": with `y` the log of the age, or the age, a cause has
`z = b y + a`, the density `b φ(z)` in `y` and the survival `S(z)`. `scaleDens` is its density over the ages. The families have laws that gather at any age
of the support, and Theorems 20 (parts 1 and 2) and 26 are stated here for them.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies

/-- The start of the support. -/
noncomputable def start : Clock → EReal
  | .age => ⊥
  | .log => ((0 : ℝ) : EReal)

/-- The slope of `y` in the age. -/
noncomputable def pace : Clock → ℝ → ℝ
  | .age, _ => 1
  | .log, x => x⁻¹

open Classical in
/-- The density over the ages of the law with the place `a` and the slope `b`. -/
noncomputable def scaleDens (c : Clock) (L : Law) (a b : ℝ) (x : ℝ) : ℝ :=
  if start c < (x : EReal) then b * L.φ (b * c.at x + a) * pace c x else 0

/-- The family of all places and slopes. -/
def scaleFamily (c : Clock) (L : Law) : Set (ℝ → ℝ) := {f | ∃ a b : ℝ, 0 < b ∧ f = scaleDens c L a b}

variable {c : Clock} {L : Law} {a b : ℝ}

lemma pace_pos {x : ℝ} (hx : start c < (x : EReal)) : 0 < pace c x := by
  cases c with
  | age => exact one_pos
  | log => exact inv_pos.mpr (EReal.coe_lt_coe_iff.mp hx)

lemma at_hasDerivAt {x : ℝ} (hx : start c < (x : EReal)) : HasDerivAt c.at (pace c x) x := by
  cases c with
  | age => exact hasDerivAt_id x
  | log => exact hasDerivAt_log (EReal.coe_lt_coe_iff.mp hx).ne'

lemma at_strict {x y : ℝ} (hx : start c < (x : EReal)) (hxy : x < y) : c.at x < c.at y := by
  cases c with
  | age => exact hxy
  | log => exact log_lt_log (EReal.coe_lt_coe_iff.mp hx) hxy

lemma at_atTop : Tendsto c.at atTop atTop := by
  cases c with
  | age => exact tendsto_id
  | log => exact tendsto_log_atTop

lemma scaleDens_eq {x : ℝ} (hx : start c < (x : EReal)) : scaleDens c L a b x = b * L.φ (b * c.at x + a) * pace c x := by
  simp [scaleDens, hx]

lemma scaleDens_nonneg (hb : 0 < b) (x : ℝ) : 0 ≤ scaleDens c L a b x := by
  by_cases hx : start c < (x : EReal)
  · rw [scaleDens_eq hx]; exact (mul_pos (mul_pos hb (L.φ_pos _)) (pace_pos hx)).le
  · simp [scaleDens, hx]

lemma dist_hasDerivAt {x : ℝ} (hx : start c < (x : EReal)) :
    HasDerivAt (fun x => L.F (b * c.at x + a)) (scaleDens c L a b x) x := by
  rw [scaleDens_eq hx]
  exact ((L.hasDeriv_F _).comp x (((at_hasDerivAt hx).const_mul b).add_const a)).congr_deriv (by ring)

lemma dist_atTop (hb : 0 < b) : Tendsto (fun x => L.F (b * c.at x + a)) atTop (𝓝 1) :=
  L.top.comp (tendsto_atTop_add_const_right _ _ (at_atTop.const_mul_atTop hb))

lemma start_le_of {x y : ℝ} (hx : start c < (x : EReal)) (hxy : x ≤ y) : start c < (y : EReal) :=
  hx.trans_le (EReal.coe_le_coe_iff.mpr hxy)

/-- The survival at an age of the support is `S(b y + a)`. -/
lemma scale_surv (hb : 0 < b) {x : ℝ} (hx : start c < (x : EReal)) : surv (scaleDens c L a b) x = 1 - L.F (b * c.at x + a) := by
  simp only [surv, late_coe]
  exact integral_Ioi_of_hasDerivAt_of_nonneg' (fun y hy => dist_hasDerivAt (start_le_of hx hy)) (fun y _ => scaleDens_nonneg hb y)
    (dist_atTop hb)

/-- `scaleDens` is a law with a density above 0 on its support. -/
lemma scale_life (hb : 0 < b) : Life (start c) (scaleDens c L a b) := by
  have key : Integrable (scaleDens c L a b) ∧ ∫ x, scaleDens c L a b x = 1 := by
    cases c with
    | age =>
      have hs : ∀ x : ℝ, start .age < (x : EReal) := fun x => EReal.bot_lt_coe x
      have hbot : Tendsto (fun x => L.F (b * Clock.age.at x + a)) atBot (𝓝 0) :=
        L.bot.comp (tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atBot hb))
      have i1 : IntegrableOn (scaleDens .age L a b) (Ioi 0) := integrableOn_Ioi_deriv_of_nonneg' (fun y _ => dist_hasDerivAt (hs y))
        (fun y _ => scaleDens_nonneg hb y) (dist_atTop hb)
      have i2 : IntegrableOn (scaleDens .age L a b) (Iic 0) := by
        have hcont : Continuous (scaleDens .age L a b) := by
          have : scaleDens .age L a b = fun x => b * L.φ (b * x + a) * 1 := funext fun x => scaleDens_eq (hs x)
          rw [this]; exact (continuous_const.mul (L.continuous_φ.comp (by fun_prop))).mul continuous_const
        refine integrableOn_Iic_of_intervalIntegral_norm_bounded 1 0 (fun _ => (hcont.intervalIntegrable _ _).1) tendsto_id
          (Eventually.of_forall fun p => ?_)
        simp only [Real.norm_eq_abs, abs_of_nonneg (scaleDens_nonneg hb _), id]
        rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => dist_hasDerivAt (hs y)) (hcont.intervalIntegrable _ _)]
        linarith [L.F_lt_one (b * Clock.age.at 0 + a), L.F_pos (b * Clock.age.at p + a)]
      have i : Integrable (scaleDens .age L a b) := by
        rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]; exact i2.union i1
      exact ⟨i, by simpa using integral_of_hasDerivAt_of_tendsto (fun y => dist_hasDerivAt (hs y)) i hbot (dist_atTop hb)⟩
    | log =>
      classical
      set g : ℝ → ℝ := fun x => if 0 < x then L.F (b * log x + a) else 0
      have hd : ∀ x ∈ Ioi (0 : ℝ), HasDerivAt g (scaleDens .log L a b x) x := fun x hx => by
        refine (dist_hasDerivAt (c := .log) (EReal.coe_lt_coe_iff.mpr hx)).congr_of_eventuallyEq ?_
        filter_upwards [lt_mem_nhds (show (0 : ℝ) < x from hx)] with y hy
        simp [g, hy, Clock.at]
      have h0 : ContinuousWithinAt g (Ici 0) 0 := by
        have : Tendsto g (𝓝[>] 0) (𝓝 0) := by
          have h1 : Tendsto (fun x => L.F (b * log x + a)) (𝓝[>] 0) (𝓝 0) :=
            L.bot.comp (tendsto_atBot_add_const_right _ _ (tendsto_log_nhdsGT_zero.const_mul_atBot hb))
          refine h1.congr' ?_
          filter_upwards [self_mem_nhdsWithin] with y hy
          simp [g, show 0 < y from hy]
        have h2 : g 0 = 0 := by simp [g]
        rw [← insert_Ioi, continuousWithinAt_insert_self, ContinuousWithinAt, h2]
        exact this
      have ht : Tendsto g atTop (𝓝 1) := by
        refine (dist_atTop (c := .log) (a := a) (L := L) hb).congr' ?_
        filter_upwards [eventually_gt_atTop 0] with y hy
        simp [g, hy, Clock.at]
      have hz : ∀ x ∉ Ioi (0 : ℝ), scaleDens .log L a b x = 0 := fun x hx => by
        have : ¬ start .log < (x : EReal) := fun h => hx (EReal.coe_lt_coe_iff.mp h)
        simp [scaleDens, this]
      have i := integrableOn_Ioi_deriv_of_nonneg h0 hd (fun y _ => scaleDens_nonneg hb y) ht
      have e := integral_Ioi_of_hasDerivAt_of_nonneg h0 hd (fun y _ => scaleDens_nonneg hb y) ht
      refine ⟨integrableOn_iff_integrable_of_support_subset (fun x hx => by_contra fun h => hx (hz x h)) |>.mp i, ?_⟩
      rw [← setIntegral_eq_integral_of_forall_compl_eq_zero hz, e]
      simp [g]
  refine ⟨key.1, key.2, fun x hx => ?_, fun x hx => by simp [scaleDens, not_lt.mpr hx], ?_⟩
  · rw [scaleDens_eq hx]; exact mul_pos (mul_pos hb (L.φ_pos _)) (pace_pos hx)
  · cases c with
    | age => exact bot_lt_top
    | log => exact EReal.coe_lt_top 0

/-- They have laws that gather at any age of the support. -/
lemma scale_peaks {τ : ℝ} (hτ : start c < (τ : EReal)) : Peaks (start c) (scaleFamily c L) τ := by
  have hb : ∀ i : ℕ, (0 : ℝ) < i + 1 := fun i => by positivity
  have hF := L.F_pos 0
  have hF' := L.F_lt_one 0
  have hl : ∀ i : ℕ, Life (start c) (scaleDens c L (-((i + 1 : ℝ) * c.at τ)) (i + 1)) := fun i => scale_life (hb i)
  have hinf : Tendsto (fun i : ℕ => (i : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  refine ⟨fun i => scaleDens c L (-((i + 1 : ℝ) * c.at τ)) (i + 1), min (L.F 0) (1 - L.F 0), lt_min hF (by linarith), fun i => ?_, ?_, ?_, ?_⟩
  · have e : surv (scaleDens c L (-((i + 1 : ℝ) * c.at τ)) (i + 1)) τ = 1 - L.F 0 := by
      rw [scale_surv (hb i) hτ]; congr 2; ring
    refine ⟨⟨_, _, hb i, rfl⟩, hl i, ?_, ?_⟩ <;> rw [e]
    · exact min_le_right _ _
    · linarith [min_le_left (L.F 0) (1 - L.F 0)]
  · have e : ∀ i : ℕ, scaleDens c L (-((i + 1 : ℝ) * c.at τ)) (i + 1) τ = ((i : ℝ) + 1) * (L.φ 0 * pace c τ) := fun i => by
      rw [scaleDens_eq hτ, show ((i : ℝ) + 1) * c.at τ + -(((i : ℝ) + 1) * c.at τ) = 0 by ring]; ring
    simp only [e]
    exact hinf.atTop_mul_const (mul_pos (L.φ_pos 0) (pace_pos hτ))
  · intro t ht
    rcases le_or_gt t (start c) with h | h
    · simp only [fun i => (hl i).surv_start h]; exact tendsto_const_nhds
    · lift t to ℝ using ⟨ne_top_of_lt ht, ne_bot_of_gt h⟩
      have h1 := at_strict h (EReal.coe_lt_coe_iff.mp ht)
      have e : ∀ i : ℕ, surv (scaleDens c L (-((i + 1 : ℝ) * c.at τ)) (i + 1)) t = 1 - L.F (((i : ℝ) + 1) * (c.at t - c.at τ)) := fun i => by
        rw [scale_surv (hb i) h]; congr 2; ring
      simp only [e]
      simpa using (L.bot.comp (hinf.atTop_mul_const_of_neg (show c.at t - c.at τ < 0 by linarith))).const_sub 1
  · intro t ht
    induction t with
    | bot => exact absurd ht not_lt_bot
    | top => simp only [fun i => (hl i).surv_top]; exact tendsto_const_nhds
    | coe t =>
      have h1 := at_strict hτ (EReal.coe_lt_coe_iff.mp ht)
      have e : ∀ i : ℕ, surv (scaleDens c L (-((i + 1 : ℝ) * c.at τ)) (i + 1)) t = 1 - L.F (((i : ℝ) + 1) * (c.at t - c.at τ)) := fun i => by
        rw [scale_surv (hb i) (hτ.trans ht)]; congr 2; ring
      simp only [e]
      simpa using (L.top.comp (hinf.atTop_mul_const (show 0 < c.at t - c.at τ by linarith))).const_sub 1

lemma gathers_of_peaks {s : EReal} {G : Set (ℝ → ℝ)} (h : ∀ τ : ℝ, s < (τ : EReal) → Peaks s G τ) : Gathers s G := by
  intro t u ht htu ε hε
  obtain ⟨m, h1, h2⟩ := exists_between htu
  obtain ⟨g, c, -, hg, -, hlo, hhi⟩ := h m (ht.trans (EReal.coe_lt_coe_iff.mpr h1))
  obtain ⟨i, h3, h4⟩ := (((hlo t (EReal.coe_lt_coe_iff.mpr h1)).eventually (lt_mem_nhds (show 1 - ε < 1 by linarith))).and
    ((hhi u (EReal.coe_lt_coe_iff.mpr h2)).eventually (gt_mem_nhds hε))).exists
  exact ⟨g i, (hg i).1, (hg i).2.1, h3.le, h4.le⟩

lemma scale_gathers : Gathers (start c) (scaleFamily c L) := gathers_of_peaks fun _ h => scale_peaks h

variable {K : Type*} [Fintype K] [DecidableEq K] {st : K → EReal}

/-- The laws of all causes, each from a family of its own. -/
def lawsOf (𝒢 : K → Set (ℝ → ℝ)) : Set (K → ℝ → ℝ) := {f | ∀ k, f k ∈ 𝒢 k}

omit [Fintype K] in
lemma allows_of_family {𝒢 : K → Set (ℝ → ℝ)} (h : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) (k : K) : Allows (lawsOf 𝒢) st k (𝒢 k) where
  life f hf j := h j _ (hf j)
  change f hf g hg j := by
    by_cases hj : j = k
    · subst hj; simpa using hg
    · simpa [Function.update_of_ne hj] using hf j

omit [Fintype K] in
lemma allows_of_peaks {𝒢 : K → Set (ℝ → ℝ)} (h : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) {k : K} {G : Set (ℝ → ℝ)} (hG : G ⊆ 𝒢 k) : Allows (lawsOf 𝒢) st k G where
  life := (allows_of_family h k).life
  change f hf g hg := (allows_of_family h k).change f hf g (hG hg)

/-- **Theorem 20, part 1** of multistate.rst. The causes have any families of laws with a density above 0 on their supports, and that of `k` holds all the laws of
a location and a slope, on the age or its log. The failures from `k` at a known age, one at least, are all at the one age `τ` inside the supports; every
row alone allows `τ`, a window of a cause not known holds it, and no window of another cause opens at `τ` or later. Units may have entered late, at `τ` or
before. Then there is no best answer. -/
theorem causes_none_one_age {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {𝒢 : K → Set (ℝ → ℝ)}
    (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) {k : K} (hk : scaleFamily c L ⊆ 𝒢 k) (hsk : st k = start c) {τ : ℝ} (hst : ∀ j, st j < τ)
    (hrow : ∀ i, AllowsAge k τ (rows i)) (hex : ∃ i, (rows i).seen = .at τ k) : ¬∃ f, Best rows (lawsOf 𝒢) f := by
  have hG : Peaks (st k) (scaleFamily c L) τ := by rw [hsk]; exact scale_peaks (hsk ▸ hst k)
  exact (laws_none_one_age hn (allows_of_peaks h𝒢 hk) hG hst hrow hex).2

/-- **Theorem 20, part 2** of multistate.rst. The causes, two or more, have any families of laws with a density above 0 on their supports, and that of `k` holds
all the laws of a location and a slope, on the age or its log. The cause `k` has no failure at a known age; all its windows, one at least, open at the one age
`τ₀`; and there is an age `τ > τ₀` that they hold, and those of a cause not known, which open at `τ₀` or before, hold too, while every other unit was last
known to be running, or had its window end, at `τ₀` or before. Units may have entered late. Then there is no best answer. -/
theorem causes_none_after_look [Nontrivial K] {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {𝒢 : K → Set (ℝ → ℝ)}
    (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) {k : K} (hk : scaleFamily c L ⊆ 𝒢 k) (hsk : st k = start c) {τ₀ : EReal} {τ : ℝ} (hτ : τ₀ < τ)
    (hst : st k ≤ τ₀) (hrow : ∀ i, AfterLook k τ₀ τ (rows i)) (hex : ∃ i l r, (rows i).seen = .within l r k) :
    ¬∃ f, Best rows (lawsOf 𝒢) f := by
  have hG : Gathers (st k) (scaleFamily c L) := by rw [hsk]; exact scale_gathers
  exact (laws_none_after_look hn (allows_of_peaks h𝒢 hk) hG hτ hst hrow hex).2

/-- **Theorem 26** of multistate.rst. There are two causes, `k` and `j`, with any families of laws with a density above 0 on their supports, and that of `k`
holds all the laws of a location and a slope, on the age or its log. All the failures of `k`, one at least, are in one window from `L` to a finite `R`, and every
other unit failed from `j`, or from a cause not known, in the same window, or failed from `j` at `L` or before, or was last known to be running at `L` or
before. No unit entered after the start. Then there is no best answer. -/
theorem causes_none_last_window {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {k j : K} (hjk : j ≠ k) (htwo : ∀ i, i = k ∨ i = j)
    {𝒢 : K → Set (ℝ → ℝ)} (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) (hk : scaleFamily c L ⊆ 𝒢 k) (hsk : st k = start c) {l : EReal} {R : ℝ}
    (hlR : l < R) (hrow : ∀ i, LastWindow k l R (rows i)) (hex : ∃ i l r, (rows i).seen = .within l r k) : ¬∃ f, Best rows (lawsOf 𝒢) f := by
  have hG : Gathers (st k) (scaleFamily c L) := by rw [hsk]; exact scale_gathers
  exact (laws_none_last_window hn hjk htwo (allows_of_peaks h𝒢 hk) hG hlR hrow hex).2

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.causes_none_one_age
#print axioms Surpyval.MultistateLaws.causes_none_after_look
#print axioms Surpyval.MultistateLaws.causes_none_last_window
