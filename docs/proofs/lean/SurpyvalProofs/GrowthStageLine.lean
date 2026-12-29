import SurpyvalProofs.GrowthStageBinomial

/-!
# LloydLipow

Theorem 20 of `docs/proofs/growth.rst`. The reliability at the stage `s i` is `R - α / s i`, with `α ≥ 0` and `R ≤ 1`; a pair `(R, α)` is a model if every stage has a chance (`Pairs`). `growth_line_best`: there is one best fit, only one, and no other peak. `growth_line_concave`: the log-likelihood is strictly concave where it is
finite. `growth_line_gap`: no fit is better than the one in hand by more than the greatest of three numbers.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology

namespace Surpyval.GrowthStageLine

open GrowthStageBinomial

variable {ι : Type*} [Fintype ι] {F S s : ι → ℝ}

/-- The chance of failure at each stage. -/
noncomputable def lineQ (s : ι → ℝ) (v : ℝ × ℝ) (i : ι) : ℝ := 1 - (v.1 - v.2 / s i)

/-- The pairs that are models. -/
def Pairs (s : ι → ℝ) : Set (ℝ × ℝ) := {v | v.1 ≤ 1 ∧ 0 ≤ v.2 ∧ ∀ i, 0 ≤ v.1 - v.2 / s i}

/-- There is no more likely model. -/
def IsLineBest (F S s : ι → ℝ) (v : ℝ × ℝ) : Prop := v ∈ Pairs s ∧ ∀ w ∈ Pairs s, stageProb F S (lineQ s w) ≤ stageProb F S (lineQ s v)

/-- What is asked of the stages: they are above 0 and not all the same, `i0` is the first. -/
structure Stages (s : ι → ℝ) (i0 : ι) : Prop where
  pos : ∀ i, 0 < s i
  first : ∀ i, s i0 ≤ s i
  two : ∃ i, s i ≠ s i0

variable {i0 : ι}

lemma pairs_chances (hs : Stages s i0) {v : ℝ × ℝ} (hv : v ∈ Pairs s) : Chances (lineQ s v) := fun i => by
  have := hv.2.2 i
  have h2 := div_nonneg hv.2.1 (hs.pos i).le
  have := hv.1
  exact ⟨by unfold lineQ; linarith, by unfold lineQ; linarith⟩

lemma pairs_convex : Convex ℝ (Pairs s) := by
  rintro v ⟨h1, h2, h3⟩ w ⟨k1, k2, k3⟩ a b ha hb hab
  refine ⟨?_, ?_, fun i => ?_⟩
  · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; nlinarith
  · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; positivity
  · simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]
    have := add_nonneg (mul_nonneg ha (h3 i)) (mul_nonneg hb (k3 i))
    calc (0:ℝ) ≤ _ := this
      _ = _ := by ring

/-- The triangle of the page: with the corners `(0, 0)`, `(1, 0)` and `(1, s₁)`. -/
lemma pairs_corners (hs : Stages s i0) {v : ℝ × ℝ} (hv : v ∈ Pairs s) :
    0 ≤ 1 - v.1 ∧ 0 ≤ v.1 - v.2 / s i0 ∧ 0 ≤ v.2 / s i0 ∧ v = (1 - v.1) • ((0, 0) : ℝ × ℝ) + (v.1 - v.2 / s i0) • ((1, 0) : ℝ × ℝ) + (v.2 / s i0) • ((1, s i0) : ℝ × ℝ) := by
  refine ⟨by linarith [hv.1], hv.2.2 i0, div_nonneg hv.2.1 (hs.pos i0).le, ?_⟩
  have := (hs.pos i0).ne'
  ext
  · simp
  · simp; field_simp

lemma corners_in (hs : Stages s i0) : ((0, 0) : ℝ × ℝ) ∈ Pairs s ∧ ((1, 0) : ℝ × ℝ) ∈ Pairs s ∧ ((1, s i0) : ℝ × ℝ) ∈ Pairs s := by
  refine ⟨⟨by norm_num, le_rfl, fun i => by simp⟩, ⟨le_rfl, le_rfl, fun i => by simp⟩, ⟨le_rfl, (hs.pos i0).le, fun i => ?_⟩⟩
  simp only [sub_nonneg]; exact (div_le_one (hs.pos i)).2 (hs.first i)

lemma pairs_compact (hs : Stages s i0) : IsCompact (Pairs s) := by
  have hc : IsClosed (Pairs s) := by
    have e : Pairs s = {v : ℝ × ℝ | v.1 ≤ 1} ∩ ({v | 0 ≤ v.2} ∩ ⋂ i, {v | 0 ≤ v.1 - v.2 / s i}) := by ext v; simp [Pairs]
    rw [e]
    refine (isClosed_le continuous_fst continuous_const).inter ((isClosed_le continuous_const continuous_snd).inter (isClosed_iInter fun i => isClosed_le continuous_const ?_))
    exact continuous_fst.sub (continuous_snd.div_const _)
  refine (isCompact_Icc (a := ((0, 0) : ℝ × ℝ)) (b := (1, s i0))).of_isClosed_subset hc fun v hv => ?_
  obtain ⟨h1, h2, h3, -⟩ := pairs_corners hs hv
  refine ⟨⟨by simpa using by linarith, hv.2.1⟩, ⟨hv.1, ?_⟩⟩
  have := (div_le_iff₀ (hs.pos i0)).1 (show v.2 / s i0 ≤ 1 by linarith)
  simpa using this

/-! ## Strictly concave -/

lemma lineQ_line (v w : ℝ × ℝ) {a b : ℝ} (hab : a + b = 1) (i : ι) : lineQ s (a • v + b • w) i = a * lineQ s v i + b * lineQ s w i := by
  unfold lineQ
  simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]
  rw [show b = 1 - a by linarith]; ring

/-- Two pairs with the same chances are the same. -/
lemma lineQ_inj (hs : Stages s i0) {v w : ℝ × ℝ} (h : ∀ i, lineQ s v i = lineQ s w i) : v = w := by
  obtain ⟨i, hi⟩ := hs.two
  have h1 := h i; have h2 := h i0
  unfold lineQ at h1 h2
  have p1 := (hs.pos i).ne'; have p2 := (hs.pos i0).ne'
  have e : (v.2 - w.2) * (1 / s i - 1 / s i0) = 0 := by ring_nf at h1 h2 ⊢; linarith
  have n : 1 / s i - 1 / s i0 ≠ 0 := fun e => hi (by
    have := sub_eq_zero.1 e
    rw [div_eq_div_iff p1 p2] at this; linarith)
  have e2 := (mul_eq_zero.1 e).resolve_right n
  have e2 : v.2 = w.2 := by linarith
  rw [e2] at h2
  exact Prod.ext (by linarith) e2

/-- One stage, along a line. -/
lemma term_line {f g x y a b : ℝ} (hf : 0 ≤ f) (hg : 0 ≤ g) (hfg : 0 < f + g) (hx : (0 < f → 0 < x) ∧ (0 < g → x < 1)) (hy : (0 < f → 0 < y) ∧ (0 < g → y < 1)) (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * (f * log x + g * log (1 - x)) + b * (f * log y + g * log (1 - y)) ≤ f * log (a * x + b * y) + g * log (1 - (a * x + b * y)) ∧
    (x ≠ y → a * (f * log x + g * log (1 - x)) + b * (f * log y + g * log (1 - y)) < f * log (a * x + b * y) + g * log (1 - (a * x + b * y))) := by
  have L : ∀ {c u w : ℝ}, 0 ≤ c → (0 < c → 0 < u) → (0 < c → 0 < w) → c * (a * log u + b * log w) ≤ c * log (a * u + b * w) ∧ (0 < c → u ≠ w → c * (a * log u + b * log w) < c * log (a * u + b * w)) := by
    intro c u w hc hu hw
    rcases hc.eq_or_lt with e | l
    · subst e; simp
    · refine ⟨mul_le_mul_of_nonneg_left ?_ hc, fun _ hne => mul_lt_mul_of_pos_left ?_ l⟩
      · simpa using strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (hu l)) (mem_Ioi.2 (hw l)) ha.le hb.le hab
      · simpa using strictConcaveOn_log_Ioi.2 (mem_Ioi.2 (hu l)) (mem_Ioi.2 (hw l)) hne ha hb hab
  have h1 := L hf hx.1 hy.1
  have h2 := L (u := 1 - x) (w := 1 - y) hg (fun l => by linarith [hx.2 l]) (fun l => by linarith [hy.2 l])
  have e : a * (1 - x) + b * (1 - y) = 1 - (a * x + b * y) := by linear_combination hab
  rw [e] at h2
  refine ⟨by linarith [h1.1, h2.1], fun hne => ?_⟩
  rcases hf.eq_or_lt with ef | lf
  · have := h2.2 (by linarith) (by intro e; exact hne (by linarith))
    linarith [h1.1]
  · linarith [h1.2 lf hne, h2.1]

lemma fit_line {v w : ℝ × ℝ} (hv : Fit F S (lineQ s v)) (hw : Fit F S (lineQ s w)) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a + b = 1) : Fit F S (lineQ s (a • v + b • w)) := fun i => by
  rw [lineQ_line v w hab]
  obtain ⟨v1, v2, v3, v4⟩ := hv i
  obtain ⟨w1, w2, w3, w4⟩ := hw i
  have hb' : b = 1 - a := by linarith
  refine ⟨by positivity, by subst hb'; nlinarith, fun l => ?_, fun l => ?_⟩
  · have p1 := v3 l; have p2 := w3 l
    rcases ha.eq_or_lt with e | la
    · subst e; simp at hb'; subst hb'; simpa using p2
    · exact add_pos_of_pos_of_nonneg (mul_pos la p1) (by positivity)
  · have p1 := v4 l; have p2 := w4 l
    rcases ha.eq_or_lt with e | la
    · subst e; simp at hb'; subst hb'; simpa using p2
    · subst hb'; nlinarith [mul_pos la (show 0 < 1 - lineQ s v i by linarith)]

/-- **Theorem 20** of growth.rst: where the data are possible the log-likelihood is strictly concave in the two parameters. -/
theorem growth_line_concave (hc : Counts F S) (hs : Stages s i0) : StrictConcaveOn ℝ {v | v ∈ Pairs s ∧ Fit F S (lineQ s v)} fun v => stageLik F S (lineQ s v) := by
  refine ⟨fun v hv w hw a b ha hb hab => ⟨pairs_convex hv.1 hw.1 ha hb hab, fit_line hv.2 hw.2 ha hb hab⟩, fun v hv w hw hne a b ha hb hab => ?_⟩
  obtain ⟨i, hi⟩ : ∃ i, lineQ s v i ≠ lineQ s w i := by by_contra hn; push Not at hn; exact hne (lineQ_inj hs hn)
  have T := fun j => term_line (hc.f j) (hc.s j) (hc.some j) (hv.2 j).2.2 (hw.2 j).2.2 ha hb hab
  simp only [smul_eq_mul, stageLik, lineQ_line v w hab]
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_lt_sum (fun j _ => (T j).1) ⟨i, Finset.mem_univ _, (T i).2 hi⟩

/-! ## The best -/

/-- A pair inside, with every chance above 0 and below 1. -/
lemma inside : ∃ c ∈ Pairs s, ∀ i, 0 < lineQ s c i ∧ lineQ s c i < 1 := by
  refine ⟨(1 / 2, 0), ⟨by norm_num, le_rfl, fun i => by simp⟩, fun i => ?_⟩
  unfold lineQ; simp; norm_num

lemma lineQ_continuous : Continuous (lineQ s) := continuous_pi fun _ => continuous_const.sub (continuous_fst.sub (continuous_snd.div_const _))

/-- A highest point near by is one at which the data are possible. -/
lemma local_fit (hc : Counts F S) (hs : Stages s i0) {v : ℝ × ℝ} (hv : v ∈ Pairs s) (hm : IsLocalMaxOn (fun v => stageProb F S (lineQ s v)) (Pairs s) v) : Fit F S (lineQ s v) := by
  obtain ⟨c, hcP, hci⟩ := inside (s := s)
  rw [← prob_pos_iff hc (pairs_chances hs hv)]
  by_contra hn
  have z : stageProb F S (lineQ s v) = 0 := le_antisymm (not_lt.1 hn) (prob_nonneg (pairs_chances hs hv))
  -- along the line to `c`
  have t : Tendsto (fun r : ℝ => (1 - r) • v + r • c) (𝓝[>] 0) (𝓝[Pairs s] v) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · have : Continuous fun r : ℝ => (1 - r) • v + r • c := by fun_prop
      have := this.tendsto 0
      simp only [sub_zero, one_smul, zero_smul, add_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with r hr
      exact pairs_convex hv hcP (by linarith [hr.2]) hr.1.le (by ring)
  obtain ⟨r, h1, h2⟩ := ((t.eventually hm).and (Ioo_mem_nhdsGT (show (0:ℝ) < 1 by norm_num))).exists
  have p : 0 < stageProb F S (lineQ s ((1 - r) • v + r • c)) := by
    rw [prob_pos_iff hc (pairs_chances hs (pairs_convex hv hcP (by linarith [h2.2]) h2.1.le (by ring)))]
    refine fit_of_inside fun i => ?_
    rw [lineQ_line v c (by ring)]
    obtain ⟨q1, q2⟩ := pairs_chances hs hv i
    obtain ⟨c1, c2⟩ := hci i
    have r1 : 0 < 1 - r := by linarith [h2.2]
    exact ⟨add_pos_of_nonneg_of_pos (mul_nonneg r1.le q1) (mul_pos h2.1 c1), by nlinarith [mul_pos h2.1 (show 0 < 1 - lineQ s c i by linarith)]⟩
  have h1 : stageProb F S (lineQ s ((1 - r) • v + r • c)) ≤ stageProb F S (lineQ s v) := h1
  linarith

/-- Every highest point near by is the highest of all. -/
lemma local_best (hc : Counts F S) (hs : Stages s i0) {v : ℝ × ℝ} (hv : v ∈ Pairs s) (hm : IsLocalMaxOn (fun v => stageProb F S (lineQ s v)) (Pairs s) v) : IsLineBest F S s v := by
  have fv := local_fit hc hs hv hm
  have hm' : IsLocalMaxOn (fun v => stageLik F S (lineQ s v)) {v | v ∈ Pairs s ∧ Fit F S (lineQ s v)} v := by
    have : ∀ᶠ w in 𝓝[{v | v ∈ Pairs s ∧ Fit F S (lineQ s v)}] v, stageProb F S (lineQ s w) ≤ stageProb F S (lineQ s v) := hm.filter_mono (nhdsWithin_mono v fun w hw => hw.1)
    filter_upwards [this, self_mem_nhdsWithin] with w h1 h2
    rw [← log_prob hc h2.2, ← log_prob hc fv]
    exact log_le_log ((prob_pos_iff hc h2.2.chances).2 h2.2) h1
  have mem : v ∈ {v | v ∈ Pairs s ∧ Fit F S (lineQ s v)} := ⟨hv, fv⟩
  have M := IsMaxOn.of_isLocalMaxOn_of_concaveOn mem hm' (growth_line_concave hc hs).concaveOn
  refine ⟨hv, fun w hw => ?_⟩
  by_cases fw : Fit F S (lineQ s w)
  · have h1 : stageLik F S (lineQ s w) ≤ stageLik F S (lineQ s v) := M ⟨hw, fw⟩
    rw [← log_prob hc fw, ← log_prob hc fv] at h1
    exact (log_le_log_iff ((prob_pos_iff hc fw.chances).2 fw) ((prob_pos_iff hc fv.chances).2 fv)).1 h1
  · rw [← prob_pos_iff hc (pairs_chances hs hw)] at fw
    exact (not_lt.1 fw).trans (prob_nonneg (pairs_chances hs hv))

/-- **Theorem 20** of growth.rst. A LloydLipow with growth, `α ≥ 0` and `R ≤ 1`, has one best fit to any failures and trials of at least two stages, and only one; and it is the only peak: a place that is the highest near by is the best one. -/
theorem growth_line_best (hc : Counts F S) (hs : Stages s i0) :
    ∃ v, IsLineBest F S s v ∧ (∀ w, IsLineBest F S s w → w = v) ∧ ∀ w ∈ Pairs s, IsLocalMaxOn (fun v => stageProb F S (lineQ s v)) (Pairs s) w → w = v := by
  obtain ⟨v, hv, hm⟩ := (pairs_compact hs).exists_isMaxOn ⟨_, (corners_in hs).1⟩ ((prob_continuous hc).comp lineQ_continuous).continuousOn
  have one : ∀ w, IsLineBest F S s w → w = v := fun w hw => by
    have fv := local_fit hc hs hv hm.isLocalMaxOn
    have fw := local_fit hc hs hw.1 (show IsMaxOn _ _ _ from fun u hu => hw.2 u hu).isLocalMaxOn
    refine (growth_line_concave hc hs).eq_of_isMaxOn ?_ ?_ ⟨hw.1, fw⟩ ⟨hv, fv⟩
    · intro u hu
      show stageLik F S (lineQ s u) ≤ stageLik F S (lineQ s w)
      rw [← log_prob hc hu.2, ← log_prob hc fw]
      exact log_le_log ((prob_pos_iff hc hu.2.chances).2 hu.2) (hw.2 u hu.1)
    · intro u hu
      show stageLik F S (lineQ s u) ≤ stageLik F S (lineQ s v)
      rw [← log_prob hc hu.2, ← log_prob hc fv]
      exact log_le_log ((prob_pos_iff hc hu.2.chances).2 hu.2) (hm hu.1)
  exact ⟨v, ⟨hv, fun w hw => hm hw⟩, one, fun w hw hl => one w (local_best hc hs hw hl)⟩

/-! ## How much better another can be -/

/-- The slopes of the log-likelihood in `R` and in `α`. -/
noncomputable def slopeR (F S s : ι → ℝ) (v : ℝ × ℝ) : ℝ := ∑ i, (S i / (v.1 - v.2 / s i) - F i / (1 - (v.1 - v.2 / s i)))

noncomputable def slopeA (F S s : ι → ℝ) (v : ℝ × ℝ) : ℝ := -∑ i, (S i / (v.1 - v.2 / s i) - F i / (1 - (v.1 - v.2 / s i))) * (1 / s i)

lemma slopes_right (hc : Counts F S) {v : ℝ × ℝ} (hv : Fit F S (lineQ s v)) :
    HasDerivAt (fun r => stageLik F S (lineQ s (r, v.2))) (slopeR F S s v) v.1 ∧ HasDerivAt (fun a => stageLik F S (lineQ s (v.1, a))) (slopeA F S s v) v.2 := by
  have T : ∀ i {g : ℝ → ℝ} {g' x : ℝ}, HasDerivAt g g' x → g x = v.1 - v.2 / s i → HasDerivAt (fun x => F i * log (1 - g x) + S i * log (1 - (1 - g x))) ((S i / (v.1 - v.2 / s i) - F i / (1 - (v.1 - v.2 / s i))) * g') x := by
    intro i g g' x hg e
    have q := (hv i).2.2
    unfold lineQ at q
    have h1 : HasDerivAt (fun x => F i * log (1 - g x)) (F i * (-g' / (1 - g x))) x := by
      rcases (hc.f i).eq_or_lt with z | l
      · simp only [← z, zero_mul]; exact hasDerivAt_const _ _
      · exact ((hg.const_sub 1).log (by rw [e]; exact (q.1 l).ne')).const_mul _
    have h2 : HasDerivAt (fun x => S i * log (1 - (1 - g x))) (S i * (g' / g x)) x := by
      simp only [sub_sub_cancel]
      rcases (hc.s i).eq_or_lt with z | l
      · simp only [← z, zero_mul]; exact hasDerivAt_const _ _
      · exact (hg.log (by rw [e]; have := q.2 l; exact (show 0 < v.1 - v.2 / s i by linarith).ne')).const_mul _
    refine (h1.add h2).congr_deriv ?_
    rw [e]; ring
  constructor
  · have := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => T i (g := fun r => r - v.2 / s i) (g' := 1) (x := v.1) ((hasDerivAt_id _).sub_const _) rfl
    simp only [mul_one] at this
    exact this
  · have := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => T i (g := fun a => v.1 - a / s i) (g' := -(1 / s i)) (x := v.2) (((hasDerivAt_id _).div_const _).const_sub _) rfl
    refine this.congr_deriv ?_
    unfold slopeA; rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring

/-- What the tangent plane at `v` rises to the corner `k`. -/
noncomputable def cornerRise (F S s : ι → ℝ) (v k : ℝ × ℝ) : ℝ := slopeR F S s v * (k.1 - v.1) + slopeA F S s v * (k.2 - v.2)

/-- The log-likelihood is below its tangent plane. -/
lemma below_plane (hc : Counts F S) {v w : ℝ × ℝ} (hv : Fit F S (lineQ s v)) (hw : Fit F S (lineQ s w)) : stageLik F S (lineQ s w) ≤ stageLik F S (lineQ s v) + cornerRise F S s v w := by
  have L : ∀ {c x y : ℝ}, 0 ≤ c → (0 < c → 0 < x) → (0 < c → 0 < y) → c * log y ≤ c * log x + c / x * (y - x) := by
    intro c x y h hx hy
    rcases h.eq_or_lt with e | l
    · simp [← e]
    · have p := hx l; have := log_le_sub_one_of_pos (div_pos (hy l) p)
      rw [log_div (hy l).ne' p.ne'] at this
      have := mul_le_mul_of_nonneg_left this h
      calc c * log y ≤ c * log x + c * (y / x - 1) := by linarith
        _ = _ := by field_simp
  have e : cornerRise F S s v w = ∑ i, (F i / lineQ s v i * (lineQ s w i - lineQ s v i) + S i / (1 - lineQ s v i) * ((1 - lineQ s w i) - (1 - lineQ s v i))) := by
    unfold cornerRise slopeR slopeA lineQ
    rw [Finset.sum_mul, neg_mul, Finset.sum_mul, ← sub_eq_add_neg, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [sub_sub_cancel]; ring
  rw [e]; unfold stageLik; rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h1 := L (hc.f i) (hv i).2.2.1 (hw i).2.2.1
  have h2 := L (x := 1 - lineQ s v i) (y := 1 - lineQ s w i) (hc.s i) (fun l => by linarith [(hv i).2.2.2 l]) (fun l => by linarith [(hw i).2.2.2 l])
  linarith

/-- **Theorem 20** of growth.rst: no model is better than the one in hand by more than the greatest of what the tangent plane there rises to the corners `(0, 0)`, `(1, 0)` and `(1, s₁)`. -/
theorem growth_line_gap (hc : Counts F S) (hs : Stages s i0) {v : ℝ × ℝ} (fv : Fit F S (lineQ s v)) {w : ℝ × ℝ} (hw : w ∈ Pairs s) (fw : Fit F S (lineQ s w)) :
    stageLik F S (lineQ s w) ≤ stageLik F S (lineQ s v) + max (cornerRise F S s v (0, 0)) (max (cornerRise F S s v (1, 0)) (cornerRise F S s v (1, s i0))) := by
  refine (below_plane hc fv fw).trans (add_le_add_right ?_ _)
  obtain ⟨a, b, c, e⟩ := pairs_corners hs hw
  set m := max (cornerRise F S s v (0, 0)) (max (cornerRise F S s v (1, 0)) (cornerRise F S s v (1, s i0))) with hm
  have m1 : cornerRise F S s v (0, 0) ≤ m := le_max_left _ _
  have m2 : cornerRise F S s v (1, 0) ≤ m := (le_max_left _ _).trans (le_max_right _ _)
  have m3 : cornerRise F S s v (1, s i0) ≤ m := (le_max_right _ _).trans (le_max_right _ _)
  have split : cornerRise F S s v w = (1 - w.1) * cornerRise F S s v (0, 0) + (w.1 - w.2 / s i0) * cornerRise F S s v (1, 0) + w.2 / s i0 * cornerRise F S s v (1, s i0) := by
    have := (hs.pos i0).ne'
    unfold cornerRise; field_simp; ring
  rw [split]
  nlinarith [mul_le_mul_of_nonneg_left m1 a, mul_le_mul_of_nonneg_left m2 b, mul_le_mul_of_nonneg_left m3 c]

#print axioms growth_line_concave
#print axioms growth_line_best
#print axioms growth_line_gap
#print axioms slopes_right

end Surpyval.GrowthStageLine
