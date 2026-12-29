import Mathlib

/-!
# Causes with a law each, and windows: the chances

The part "Causes with a shape each, and windows" of `docs/proofs/multistate.rst`: what its theorems need of the chance of a row. Here the causes
have any laws with a density over the ages, one that is above 0 at every age after the start of its support: `f k` is the density of cause `k`, and
`surv (f k) y` the chance that it has not come by the age `y`. An end of a window can be `⊥` (from the start) or `⊤` (without an end).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

/-- The ages after `l` and up to `r`. -/
def win (l r : EReal) : Set ℝ := {y | l < (y : EReal) ∧ (y : EReal) ≤ r}

/-- The ages after `l`. -/
def late (l : EReal) : Set ℝ := {y | l < (y : EReal)}

/-- The chance to be free of a cause at the age `l`, for a cause of the density `f`. -/
noncomputable def surv (f : ℝ → ℝ) (l : EReal) : ℝ := ∫ y in late l, f y

/-- A density over the ages, above 0 at every age after the start `s` of its support, and 0 before. -/
structure Life (s : EReal) (f : ℝ → ℝ) : Prop where
  int : Integrable f
  one : ∫ y, f y = 1
  pos : ∀ y : ℝ, s < (y : EReal) → 0 < f y
  zero : ∀ y : ℝ, (y : EReal) ≤ s → f y = 0
  start : s < ⊤

variable {K : Type*}

/-- What is known of a unit: that it failed from cause `k` at the age `y`; that it was still running at `y`; that it failed from cause `k` in the
window from `l` to `r`; or that it failed there, from a cause not known. -/
inductive Seen (K : Type*)
  | at (y : ℝ) (k : K)
  | running (y : ℝ)
  | within (l r : EReal) (k : K)
  | unknown (l r : EReal)

/-- A row: the age at which the unit entered (`⊥`: from the start), what is known of it, and how many such units there are. -/
structure Row (K : Type*) where
  entry : EReal
  seen : Seen K
  n : ℝ

variable [Fintype K] [DecidableEq K]

/-- The chance to be free of all causes. -/
noncomputable def free (f : K → ℝ → ℝ) (l : EReal) : ℝ := ∏ j, surv (f j) l

/-- The chance to be free of all causes but `k`. -/
noncomputable def others (f : K → ℝ → ℝ) (k : K) (l : EReal) : ℝ := ∏ j ∈ Finset.univ.erase k, surv (f j) l

/-- The chance (or density) of what is known of a unit from the start on. -/
noncomputable def chance (f : K → ℝ → ℝ) : Seen K → ℝ
  | .at y k => f k y * others f k y
  | .running y => free f y
  | .within l r k => ∫ y in win l r, f k y * others f k y
  | .unknown l r => free f l - free f r

/-- What a row gives: its chance, given that the unit was running at its entry. -/
noncomputable def value (f : K → ℝ → ℝ) (row : Row K) : ℝ := chance f row.seen / free f row.entry

/-- The likelihood of the laws `f`. (Not its log, as a chance can be 0.) -/
noncomputable def lik {m : ℕ} (rows : Fin m → Row K) (f : K → ℝ → ℝ) : ℝ := ∏ i, value f (rows i) ^ (rows i).n

/-! ## Sets of ages -/

lemma measurable_late (l : EReal) : MeasurableSet (late l) := measurable_coe_real_ereal measurableSet_Ioi

lemma measurable_win (l r : EReal) : MeasurableSet (win l r) :=
  measurable_coe_real_ereal (measurableSet_Ioc : MeasurableSet (Ioc l r))

@[simp] lemma late_coe (y : ℝ) : late (y : EReal) = Ioi y := by ext; simp [late]

@[simp] lemma late_bot : late ⊥ = univ := by ext; simp [late]

@[simp] lemma late_top : late ⊤ = ∅ := by ext; simp [late]

lemma late_anti {l r : EReal} (h : l ≤ r) : late r ⊆ late l := fun _ hy => lt_of_le_of_lt h hy

lemma late_split {l r : EReal} (h : l ≤ r) : late l = win l r ∪ late r := by
  ext y
  simp only [late, win, mem_union, mem_ofPred_eq]
  constructor
  · intro hy
    rcases le_or_gt (y : EReal) r with h' | h'
    · exact Or.inl ⟨hy, h'⟩
    · exact Or.inr h'
  · rintro (⟨hy, -⟩ | hy)
    · exact hy
    · exact lt_of_le_of_lt h hy

lemma disjoint_win (l r : EReal) : Disjoint (win l r) (late r) :=
  Set.disjoint_left.mpr fun _ h1 h2 => absurd h2 (not_lt.mpr h1.2)

lemma win_subset {l l' r r' : EReal} (h1 : l' ≤ l) (h2 : r ≤ r') : win l r ⊆ win l' r' :=
  fun _ hy => ⟨lt_of_le_of_lt h1 hy.1, hy.2.trans h2⟩

/-- There are ages, and not a null set of them, between two ends. -/
lemma win_measure_pos {l r : EReal} (h : l < r) : 0 < volume (win l r) := by
  obtain ⟨a, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp h
  obtain ⟨b, h3, h4⟩ := EReal.lt_iff_exists_real_btwn.mp h2
  have hab : a < b := EReal.coe_lt_coe_iff.mp h3
  refine lt_of_lt_of_le (b := volume (Ioc a b)) (by simpa using hab) (measure_mono fun y hy => ⟨?_, ?_⟩)
  · exact h1.trans (EReal.coe_lt_coe_iff.mpr hy.1)
  · exact (EReal.coe_le_coe_iff.mpr hy.2).trans h4.le

/-! ## One law -/

variable {s : EReal} {f : ℝ → ℝ}

namespace Life

lemma nonneg (h : Life s f) (y : ℝ) : 0 ≤ f y := by
  rcases le_or_gt (y : EReal) s with h' | h'
  · exact (h.zero y h').ge
  · exact (h.pos y h').le

lemma surv_split (h : Life s f) {l r : EReal} (hlr : l ≤ r) : surv f l = (∫ y in win l r, f y) + surv f r := by
  unfold surv
  rw [late_split hlr, setIntegral_union (disjoint_win l r) (measurable_late r) h.int.integrableOn h.int.integrableOn]

lemma surv_nonneg (h : Life s f) (l : EReal) : 0 ≤ surv f l := setIntegral_nonneg (measurable_late l) fun y _ => h.nonneg y

lemma surv_anti (h : Life s f) : Antitone (surv f) := fun l r hlr => by
  rw [h.surv_split hlr]
  linarith [setIntegral_nonneg (μ := volume) (measurable_win l r) fun y _ => h.nonneg y]

lemma surv_bot (h : Life s f) : surv f ⊥ = 1 := by simp [surv, h.one]

lemma surv_top (_ : Life s f) : surv f ⊤ = 0 := by simp [surv]

lemma surv_le_one (h : Life s f) (l : EReal) : surv f l ≤ 1 := h.surv_bot ▸ h.surv_anti bot_le

/-- Before the support starts nothing has come. -/
lemma surv_start (h : Life s f) {l : EReal} (hl : l ≤ s) : surv f l = 1 := by
  refine le_antisymm (h.surv_le_one l) ?_
  refine le_trans ?_ (h.surv_anti hl)
  conv_lhs => rw [← h.one]
  rw [surv, ← integral_indicator (measurable_late _)]
  refine (integral_congr_ae (ae_of_all _ fun x => ?_)).le
  by_cases hx : x ∈ late s
  · rw [indicator_of_mem hx]
  · rw [indicator_of_notMem hx, h.zero x (not_lt.mp hx)]

/-- A window that ends after the start of the support holds a share of the law. -/
lemma win_pos (h : Life s f) {l r : EReal} (hlr : l < r) (hr : s < r) : 0 < ∫ y in win l r, f y := by
  have hs : win (max l s) r ⊆ win l r := win_subset (le_max_left _ _) le_rfl
  refine lt_of_lt_of_le ?_ (setIntegral_mono_set h.int.integrableOn (ae_of_all _ h.nonneg) (ae_of_all _ hs))
  rw [setIntegral_pos_iff_support_of_nonneg_ae (ae_of_all _ h.nonneg) h.int.integrableOn]
  refine lt_of_lt_of_le (win_measure_pos (max_lt hlr hr)) (measure_mono fun y hy => ⟨?_, hy⟩)
  exact (h.pos y (lt_of_le_of_lt (le_max_right _ _) hy.1)).ne'

lemma surv_pos (h : Life s f) {l : EReal} (hl : l < ⊤) : 0 < surv f l := by
  have := h.win_pos hl h.start
  rw [h.surv_split le_top, h.surv_top]; linarith

lemma surv_lt (h : Life s f) {l r : EReal} (hlr : l < r) (hr : s < r) : surv f r < surv f l := by
  rw [h.surv_split hlr.le]; linarith [h.win_pos hlr hr]

lemma surv_lt_one (h : Life s f) {r : EReal} (hr : s < r) : surv f r < 1 := by
  rw [← h.surv_bot]
  exact h.surv_lt (lt_of_le_of_lt bot_le hr) hr

/-- The chance to be free of a cause does not jump at an age. -/
lemma surv_continuous (h : Life s f) : Continuous fun y : ℝ => surv f y := by
  have e : (fun y : ℝ => surv f y) = fun y : ℝ => surv f (0 : ℝ) - ∫ u in (0 : ℝ)..y, f u := funext fun y => by
    simp only [surv, late_coe]
    have := intervalIntegral.integral_interval_add_Ioi (a := (0 : ℝ)) (b := y) h.int.integrableOn h.int.integrableOn
    linarith
  rw [e]
  exact continuous_const.sub (intervalIntegral.continuous_primitive (fun a b => h.int.intervalIntegrable) 0)

lemma surv_atBot (h : Life s f) : Tendsto (fun y : ℝ => surv f y) atBot (𝓝 1) := by
  have := (aecover_Ioi (μ := volume) (a := fun y : ℝ => y) (l := atBot) tendsto_id).integral_tendsto_of_countably_generated h.int
  rw [h.one] at this
  exact this.congr fun y => by simp [surv]

lemma surv_atTop (h : Life s f) : Tendsto (fun y : ℝ => surv f y) atTop (𝓝 0) := by
  have h1 := (aecover_Iic (μ := volume) (b := fun y : ℝ => y) (l := atTop) tendsto_id).integral_tendsto_of_countably_generated h.int
  rw [h.one] at h1
  have h2 : ∀ y : ℝ, surv f y = 1 - ∫ u in Iic y, f u := fun y => by
    have := intervalIntegral.integral_Iic_add_Ioi (b := y) h.int.integrableOn h.int.integrableOn
    rw [h.one] at this
    simp only [surv, late_coe]; linarith
  simp only [h2]
  simpa using h1.const_sub 1

/-- Just after an end the law is as it is there. -/
lemma surv_near (h : Life s f) {l : EReal} (hl : l < ⊤) {c : ℝ} (hc : c < surv f l) :
    ∃ t : ℝ, l < (t : EReal) ∧ c < surv f t := by
  induction l with
  | bot =>
    rw [h.surv_bot] at hc
    obtain ⟨t, ht⟩ := (h.surv_atBot.eventually (lt_mem_nhds hc)).exists
    exact ⟨t, EReal.bot_lt_coe t, ht⟩
  | top => exact absurd hl (lt_irrefl _)
  | coe y =>
    have := (h.surv_continuous.tendsto y).eventually (lt_mem_nhds hc)
    obtain ⟨t, h1, h2⟩ := ((this.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin : Ioi y ∈ 𝓝[>] y)).exists
    exact ⟨t, EReal.coe_lt_coe_iff.mpr h2, h1⟩

end Life

/-! ## The first of several causes -/

lemma triangle_integrable {u v : ℝ → ℝ} (hu : Integrable u) (hv : Integrable v) :
    Integrable (fun p : ℝ × ℝ => {p : ℝ × ℝ | p.1 < p.2}.indicator (fun p => u p.1 * v p.2) p) (volume.prod volume) :=
  (hu.mul_prod hv).indicator (measurableSet_lt measurable_fst measurable_snd)

/-- Of two ages, one is the first. -/
lemma two_ages {u v : ℝ → ℝ} (hu : Integrable u) (hv : Integrable v) :
    Integrable (fun x => u x * ∫ y in Ioi x, v y) ∧ Integrable (fun y => v y * ∫ x in Ioi y, u x) ∧
      (∫ x, u x * ∫ y in Ioi x, v y) + (∫ y, v y * ∫ x in Ioi y, u x) = (∫ x, u x) * ∫ y, v y := by
  have one : ∀ {u v : ℝ → ℝ}, Integrable u → Integrable v → ∀ x,
      ∫ y, {p : ℝ × ℝ | p.1 < p.2}.indicator (fun p => u p.1 * v p.2) (x, y) = u x * ∫ y in Ioi x, v y := fun {u v} _ _ x => by
    rw [← integral_indicator measurableSet_Ioi, ← integral_const_mul]
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    by_cases h : x < y <;> simp [indicator, h]
  have h1 := triangle_integrable hu hv
  have h2 := triangle_integrable hv hu
  have i1 := h1.integral_prod_left
  have i2 := h2.integral_prod_left
  simp only [one hu hv] at i1
  simp only [one hv hu] at i2
  refine ⟨i1, i2, ?_⟩
  have e1 := integral_prod _ h1
  have e2 := integral_prod _ h2
  simp only [one hu hv] at e1
  simp only [one hv hu] at e2
  rw [← e1, ← e2, ← integral_prod_mul, ← integral_prod_swap (fun p : ℝ × ℝ => {p : ℝ × ℝ | p.1 < p.2}.indicator (fun p => v p.1 * u p.2) p)]
  refine (integral_add h1 h2.swap).symm.trans (integral_congr_ae ?_)
  have hd : ∀ᵐ p : ℝ × ℝ ∂(volume.prod volume), p.1 ≠ p.2 := by
    have hm : MeasurableSet {p : ℝ × ℝ | p.1 = p.2} := measurableSet_eq_fun measurable_fst measurable_snd
    rw [ae_iff]
    simp only [ne_eq, not_not]
    rw [Measure.prod_apply hm]
    have : ∀ x : ℝ, volume (Prod.mk x ⁻¹' {p : ℝ × ℝ | p.1 = p.2}) = 0 := fun x => by
      have : Prod.mk x ⁻¹' {p : ℝ × ℝ | p.1 = p.2} = {x} := by ext y; simp [eq_comm]
      rw [this]; simp
    simp
  filter_upwards [hd] with p hp
  rcases lt_or_gt_of_ne hp with h | h
  · simp [indicator, h, h.not_gt]
  · simp [indicator, h, h.not_gt, mul_comm]

/-- The rule for products: what a product of two chances to be free loses over a window. -/
lemma two_free {u v : ℝ → ℝ} (hu : Integrable u) (hv : Integrable v) {U V : EReal → ℝ}
    (hU : ∀ l r, l ≤ r → U l = (∫ y in win l r, u y) + U r) (hV : ∀ l r, l ≤ r → V l = (∫ y in win l r, v y) + V r)
    {l r : EReal} (hlr : l ≤ r) :
    IntegrableOn (fun y : ℝ => u y * V y) (win l r) ∧ IntegrableOn (fun y : ℝ => v y * U y) (win l r) ∧
      U l * V l = (∫ y in win l r, u y * V y) + (∫ y in win l r, v y * U y) + U r * V r := by
  have hm := measurable_win l r
  have tail : ∀ (v : ℝ → ℝ), ∀ x ∈ win l r, ∫ y in Ioi x, (win l r).indicator v y = ∫ y in win x r, v y := fun v x hx => by
    rw [setIntegral_indicator hm]
    congr 2
    ext y
    simp only [win, mem_inter_iff, mem_Ioi, mem_ofPred_eq, EReal.coe_lt_coe_iff]
    exact ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, hx.1.trans (EReal.coe_lt_coe_iff.mpr h.1), h.2⟩⟩
  have piece : ∀ (u v : ℝ → ℝ) (V : EReal → ℝ), (∀ l r, l ≤ r → V l = (∫ y in win l r, v y) + V r) →
      ∀ x, (win l r).indicator (fun x => u x * V x) x
        = (win l r).indicator u x * (∫ y in Ioi x, (win l r).indicator v y) + V r * (win l r).indicator u x := fun u v V hV x => by
    by_cases hx : x ∈ win l r
    · rw [indicator_of_mem hx, indicator_of_mem hx, tail v x hx, hV x r hx.2]; ring
    · simp [indicator_of_notMem hx]
  obtain ⟨i1, i2, e⟩ := two_ages (hu.indicator hm) (hv.indicator hm)
  have j1 := i1.add ((hu.indicator hm).const_mul (V r))
  have j2 := i2.add ((hv.indicator hm).const_mul (U r))
  have k1 := j1.congr (ae_of_all _ fun x => (piece u v V hV x).symm)
  have k2 := j2.congr (ae_of_all _ fun x => (piece v u U hU x).symm)
  refine ⟨(integrable_indicator_iff hm).mp k1, (integrable_indicator_iff hm).mp k2, ?_⟩
  rw [← integral_indicator hm, ← integral_indicator hm, integral_congr_ae (ae_of_all _ (piece u v V hV)),
    integral_congr_ae (ae_of_all _ (piece v u U hU)), integral_add i1 ((hu.indicator hm).const_mul (V r)),
    integral_add i2 ((hv.indicator hm).const_mul (U r)), integral_const_mul, integral_const_mul, hU l r hlr, hV l r hlr,
    ← integral_indicator hm, ← integral_indicator hm]
  linear_combination -e

variable {st : K → EReal} {F : K → ℝ → ℝ}

omit [Fintype K] in
/-- The chance to be free of the causes in a set falls over a window by the chances that each of them is the first there. -/
lemma free_split_on (h : ∀ k, Life (st k) (F k)) (A : Finset K) {l r : EReal} (hlr : l ≤ r) :
    (∀ k ∈ A, IntegrableOn (fun y : ℝ => F k y * ∏ j ∈ A.erase k, surv (F j) y) (win l r)) ∧
      ∏ j ∈ A, surv (F j) l = (∑ k ∈ A, ∫ y in win l r, F k y * ∏ j ∈ A.erase k, surv (F j) y) + ∏ j ∈ A, surv (F j) r := by
  -- the density of the first
  have key : ∀ A : Finset K, Integrable (fun y : ℝ => ∑ k ∈ A, F k y * ∏ j ∈ A.erase k, surv (F j) y) ∧
      (∀ k ∈ A, Integrable (fun y : ℝ => F k y * ∏ j ∈ A.erase k, surv (F j) y)) ∧
      ∀ l r : EReal, l ≤ r → ∏ j ∈ A, surv (F j) l
        = (∫ y in win l r, ∑ k ∈ A, F k y * ∏ j ∈ A.erase k, surv (F j) y) + ∏ j ∈ A, surv (F j) r := by
    intro A
    induction A using Finset.induction_on with
    | empty => simp
    | insert k A hk ih =>
      obtain ⟨i1, i2, i3⟩ := ih
      have hw : win ⊥ ⊤ = univ := by ext y; simp [win]
      have hfree : ∀ (l r : EReal), l ≤ r → surv (F k) l = (∫ y in win l r, F k y) + surv (F k) r := fun l r => (h k).surv_split
      have e : ∀ y : ℝ, (∑ i ∈ insert k A, F i y * ∏ j ∈ (insert k A).erase i, surv (F j) y)
          = F k y * (∏ j ∈ A, surv (F j) y) + (∑ i ∈ A, F i y * ∏ j ∈ A.erase i, surv (F j) y) * surv (F k) y := fun y => by
        rw [Finset.sum_insert hk, Finset.erase_insert hk, Finset.sum_mul]
        congr 1
        refine Finset.sum_congr rfl fun i hi => ?_
        have hne : i ≠ k := fun he => hk (he ▸ hi)
        rw [Finset.erase_insert_of_ne hne.symm, Finset.prod_insert (fun hm => hk (Finset.mem_of_mem_erase hm))]
        ring
      have p := fun {l r : EReal} (hlr : l ≤ r) => two_free (h k).int i1 (U := surv (F k)) (V := fun l => ∏ j ∈ A, surv (F j) l) hfree i3 hlr
      have p0 := p (bot_le : (⊥ : EReal) ≤ ⊤)
      rw [hw, integrableOn_univ, integrableOn_univ] at p0
      refine ⟨?_, ?_, fun l r hlr => ?_⟩
      · simp only [e]; exact p0.1.add p0.2.1
      · intro i hi
        rcases Finset.mem_insert.mp hi with rfl | hi
        · rw [Finset.erase_insert hk]; exact p0.1
        · have hne : i ≠ k := fun he => hk (he ▸ hi)
          have hb : Continuous fun y : ℝ => surv (F k) y := (h k).surv_continuous
          refine ((i2 i hi).mul_bdd (c := 1) hb.aestronglyMeasurable (ae_of_all _ fun y => ?_)).congr (ae_of_all _ fun y => ?_)
          · rw [Real.norm_eq_abs, abs_of_nonneg ((h k).surv_nonneg _)]; exact (h k).surv_le_one _
          · simp only
            rw [Finset.erase_insert_of_ne hne.symm, Finset.prod_insert (fun hm => hk (Finset.mem_of_mem_erase hm))]
            ring
      · obtain ⟨q1, q2, q3⟩ := p hlr
        simp only [e]
        rw [Finset.prod_insert hk, Finset.prod_insert hk, integral_add q1 q2]
        exact q3
  obtain ⟨-, k2, k3⟩ := key A
  refine ⟨fun k hk => (k2 k hk).integrableOn, ?_⟩
  rw [k3 l r hlr, integral_finsetSum _ fun k hk => (k2 k hk).integrableOn]

lemma first_integrable (h : ∀ k, Life (st k) (F k)) (k : K) : Integrable fun y : ℝ => F k y * others F k y := by
  have := (free_split_on h Finset.univ (bot_le : (⊥ : EReal) ≤ ⊤)).1 k (Finset.mem_univ k)
  rwa [show win ⊥ ⊤ = univ by ext y; simp [win], integrableOn_univ] at this

/-- The chance to be free of all causes falls over a window by the chances that each of them is the first there. -/
lemma free_split (h : ∀ k, Life (st k) (F k)) {l r : EReal} (hlr : l ≤ r) :
    free F l = (∑ k, chance F (.within l r k)) + free F r := (free_split_on h Finset.univ hlr).2

lemma free_eq (F : K → ℝ → ℝ) (k : K) (l : EReal) : free F l = surv (F k) l * others F k l :=
  (Finset.mul_prod_erase _ _ (Finset.mem_univ k)).symm

section Bounds
variable (h : ∀ k, Life (st k) (F k))
include h

lemma others_nonneg (k : K) (l : EReal) : 0 ≤ others F k l := Finset.prod_nonneg fun j _ => (h j).surv_nonneg l

lemma others_le_one (k : K) (l : EReal) : others F k l ≤ 1 :=
  Finset.prod_le_one₀ (fun j _ => (h j).surv_nonneg l) fun j _ => (h j).surv_le_one l

lemma others_anti (k : K) : Antitone (others F k) := fun _ _ hlr =>
  Finset.prod_le_prod₀ (fun j _ => (h j).surv_nonneg _) fun j _ => (h j).surv_anti hlr

lemma others_pos (k : K) {l : EReal} (hl : l < ⊤) : 0 < others F k l := Finset.prod_pos fun j _ => (h j).surv_pos hl

lemma others_bot (k : K) : others F k ⊥ = 1 := Finset.prod_eq_one fun j _ => (h j).surv_bot

lemma others_continuous (k : K) : Continuous fun y : ℝ => others F k y :=
  continuous_finsetProd _ fun j _ => (h j).surv_continuous

omit [DecidableEq K] in
lemma free_nonneg (l : EReal) : 0 ≤ free F l := Finset.prod_nonneg fun j _ => (h j).surv_nonneg l

omit [DecidableEq K] in
lemma free_le_one (l : EReal) : free F l ≤ 1 := Finset.prod_le_one₀ (fun j _ => (h j).surv_nonneg l) fun j _ => (h j).surv_le_one l

omit [DecidableEq K] in
lemma free_anti : Antitone (free F) := fun _ _ hlr =>
  Finset.prod_le_prod₀ (fun j _ => (h j).surv_nonneg _) fun j _ => (h j).surv_anti hlr

omit [DecidableEq K] in
lemma free_pos {l : EReal} (hl : l < ⊤) : 0 < free F l := Finset.prod_pos fun j _ => (h j).surv_pos hl

omit [DecidableEq K] in
lemma free_bot : free F ⊥ = 1 := Finset.prod_eq_one fun j _ => (h j).surv_bot

omit [DecidableEq K] in
lemma free_top [Nonempty K] : free F ⊤ = 0 :=
  Finset.prod_eq_zero (Finset.mem_univ (Classical.arbitrary K)) (h _).surv_top

lemma first_nonneg (k : K) (y : ℝ) : 0 ≤ F k y * others F k y := mul_nonneg ((h k).nonneg y) (others_nonneg h k y)

/-- Just after an end the others are as they are there. -/
lemma others_near (k : K) {l : EReal} (hl : l < ⊤) {c : ℝ} (hc : c < others F k l) :
    ∃ t : ℝ, l < (t : EReal) ∧ c < others F k t := by
  induction l with
  | bot =>
    have h1 : Tendsto (fun y : ℝ => others F k y) atBot (𝓝 1) := by
      have := tendsto_finsetProd (Finset.univ.erase k) fun j _ => (h j).surv_atBot
      simpa [others] using this
    rw [others_bot h] at hc
    obtain ⟨t, ht⟩ := (h1.eventually (lt_mem_nhds hc)).exists
    exact ⟨t, EReal.bot_lt_coe t, ht⟩
  | top => exact absurd hl (lt_irrefl _)
  | coe y =>
    have := ((others_continuous h k).tendsto y).eventually (lt_mem_nhds hc)
    obtain ⟨t, h1, h2⟩ := ((this.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin : Ioi y ∈ 𝓝[>] y)).exists
    exact ⟨t, EReal.coe_lt_coe_iff.mpr h2, h1⟩

/-- A failure from `k` in a window: at least the share of `k` there times what the others are at its end. -/
lemma within_ge (k : K) {l r : EReal} (hlr : l ≤ r) : (surv (F k) l - surv (F k) r) * others F k r ≤ chance F (.within l r k) := by
  have e : surv (F k) l - surv (F k) r = ∫ y in win l r, F k y := by linarith [(h k).surv_split hlr]
  rw [e, ← integral_mul_const]
  exact setIntegral_mono_on ((h k).int.mul_const _).integrableOn (first_integrable h k).integrableOn (measurable_win l r)
    fun y hy => mul_le_mul_of_nonneg_left (others_anti h k hy.2) ((h k).nonneg y)

/-- And at most the share of `k` there times what the others are at its start. -/
lemma within_le (k : K) {l r : EReal} (hlr : l ≤ r) : chance F (.within l r k) ≤ (surv (F k) l - surv (F k) r) * others F k l := by
  have e : surv (F k) l - surv (F k) r = ∫ y in win l r, F k y := by linarith [(h k).surv_split hlr]
  rw [e, ← integral_mul_const]
  exact setIntegral_mono_on (first_integrable h k).integrableOn ((h k).int.mul_const _).integrableOn (measurable_win l r)
    fun y hy => mul_le_mul_of_nonneg_left (others_anti h k hy.1.le) ((h k).nonneg y)

/-- A window cut in two. -/
lemma within_split (k : K) {l m r : EReal} (h1 : l ≤ m) (h2 : m ≤ r) :
    chance F (.within l r k) = chance F (.within l m k) + chance F (.within m r k) := by
  have e : win l r = win l m ∪ win m r := by
    ext u
    simp only [win, mem_union, mem_ofPred_eq]
    exact ⟨fun hu => (le_or_gt (u : EReal) m).imp (fun hx => ⟨hu.1, hx⟩) fun hx => ⟨hx, hu.2⟩,
      fun hu => hu.elim (fun a => ⟨a.1, a.2.trans h2⟩) fun a => ⟨lt_of_le_of_lt h1 a.1, a.2⟩⟩
  simp only [chance]
  have hd : Disjoint (win l m) (win m r) := Set.disjoint_left.mpr fun _ (a : _ ∈ win l m) (b : _ ∈ win m r) => absurd b.1 (not_lt.mpr a.2)
  rw [e, setIntegral_union hd (measurable_win _ _) (first_integrable h k).integrableOn (first_integrable h k).integrableOn]

/-- A longer window has at least the chance of one within it. -/
lemma within_mono (k : K) {l l' r r' : EReal} (h1 : l' ≤ l) (h2 : r ≤ r') : chance F (.within l r k) ≤ chance F (.within l' r' k) :=
  setIntegral_mono_set (first_integrable h k).integrableOn (ae_of_all _ (first_nonneg h k)) (ae_of_all _ (win_subset h1 h2))

lemma within_nonneg (k : K) (l r : EReal) : 0 ≤ chance F (.within l r k) :=
  setIntegral_nonneg (measurable_win l r) fun y _ => first_nonneg h k y

/-- A failure from a cause not known has at least the chance of one from `k`. -/
lemma within_le_unknown (k : K) {l r : EReal} (hlr : l ≤ r) : chance F (.within l r k) ≤ chance F (.unknown l r) := by
  have h1 := free_split h hlr
  have h2 := Finset.single_le_sum (f := fun k => chance F (.within l r k)) (fun j _ => within_nonneg h j l r) (Finset.mem_univ k)
  simp only [chance] at h1 h2 ⊢
  linarith

lemma chance_nonneg {x : Seen K} (hx : ∀ l r, x = .unknown l r → l ≤ r) : 0 ≤ chance F x := by
  cases x with
  | «at» y k => exact first_nonneg h k y
  | running y => exact free_nonneg h _
  | within l r k => exact within_nonneg h k l r
  | unknown l r => exact sub_nonneg.mpr (free_anti h (hx l r rfl))

end Bounds

/-! ## From rows to the likelihood -/

/-- If each of some numbers is as near as one likes to a limit that none of the present ones is above, and one is below, their product is higher. -/
lemma exists_margin {m : ℕ} {n x L : Fin m → ℝ} (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hL : ∀ i, x i ≤ L i)
    (hs : ∃ i, x i < L i) : ∃ δ > 0, ∀ v : Fin m → ℝ, (∀ i, L i - δ ≤ v i) → ∏ i, x i ^ n i < ∏ i, v i ^ n i := by
  have h0 : ∀ i, 0 < L i := fun i => (hx i).trans_le (hL i)
  have hlt : ∏ i, x i ^ n i < ∏ i, L i ^ n i :=
    Finset.prod_lt_prod₀ (fun i _ => rpow_pos_of_pos (hx i) _) (fun i _ => rpow_le_rpow (hx i).le (hL i) (hn i).le)
      (hs.imp fun i hi => ⟨Finset.mem_univ i, rpow_lt_rpow (hx i).le hi (hn i)⟩)
  have hc : Tendsto (fun δ : ℝ => ∏ i, (L i - δ) ^ n i) (𝓝 0) (𝓝 (∏ i, L i ^ n i)) := by
    refine tendsto_finsetProd _ fun i _ => ?_
    have h1 : Tendsto (fun δ : ℝ => L i - δ) (𝓝 0) (𝓝 (L i)) := by
      simpa using (tendsto_id (x := 𝓝 (0 : ℝ))).const_sub (L i)
    exact h1.rpow_const (Or.inl (h0 i).ne')
  have hp : ∀ᶠ δ : ℝ in 𝓝 0, ∀ i, 0 < L i - δ := by
    rw [eventually_all]
    intro i
    have h1 : Tendsto (fun δ : ℝ => L i - δ) (𝓝 0) (𝓝 (L i)) := by
      simpa using (tendsto_id (x := 𝓝 (0 : ℝ))).const_sub (L i)
    exact h1.eventually (lt_mem_nhds (h0 i))
  obtain ⟨δ, ⟨h1, h2⟩, h3⟩ := (((hc.eventually (lt_mem_nhds hlt)).and hp).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin : Ioi (0 : ℝ) ∈ 𝓝[>] 0)).exists
  refine ⟨δ, h3, fun v hv => h1.trans_le ?_⟩
  exact Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (h2 i).le _) fun i _ => rpow_le_rpow (h2 i).le (hv i) (hn i).le

/-- The laws `f` are a best answer among those allowed: the likelihood is above 0 there, and nowhere higher. -/
def Best {m : ℕ} (rows : Fin m → Row K) (J : Set (K → ℝ → ℝ)) (f : K → ℝ → ℝ) : Prop :=
  f ∈ J ∧ 0 < lik rows f ∧ ∀ g ∈ J, lik rows g ≤ lik rows f

/-- Every row has a chance above 0 where the likelihood has. -/
lemma value_pos {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) (hv : ∀ i, 0 ≤ value F (rows i)) (hp : 0 < lik rows F) (i : Fin m) :
    0 < value F (rows i) := by
  refine lt_of_le_of_ne (hv i) fun he => hp.ne' ?_
  exact Finset.prod_eq_zero (Finset.mem_univ i) (by rw [← he, zero_rpow (hn i).ne'])

end Surpyval.MultistateLaws
