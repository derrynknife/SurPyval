import SurpyvalProofs.Ridge

/-!
# A point above two lines gives a peak between them

The step that Theorems 7 and 8 of `docs/proofs/counting_peaks.rst` have in common, for any analytic
function `ℓ b a` of two numbers above 0 that is strictly concave in the second and has a highest
value in it. Let some point be higher than all of the line at `b = e₀` and all of the line at
`b = e₁`, and lie between the two. Then a peak lies between the two.
-/

open Set Filter Topology ContDiff

namespace Surpyval

/-- A strictly concave function rises strictly up to its highest point and falls strictly from
there on. -/
lemma StrictConcaveOn.risesFalls {f : ℝ → ℝ} {J : Set ℝ} (hf : StrictConcaveOn ℝ J f) {m : ℝ}
    (hm : m ∈ J) (hmax : ∀ x ∈ J, f x ≤ f m) : RisesFalls f J m := by
  have key : ∀ x ∈ J, ∀ y ∈ J, x ≠ m → (x < y ∧ y ≤ m ∨ m ≤ y ∧ y < x) → f x < f y := by
    intro x hx y hy hne hxy
    have mix := hf.2
    have hd : m - x ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
    rcases eq_or_ne y m with rfl | hym
    · refine lt_of_le_of_ne (hmax x hx) fun he => ?_
      have h := mix hx hy hne (a := 1 / 2) (b := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
      have h' := hmax _ (hf.1 hx hy (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num)
        (by norm_num))
      simp only [smul_eq_mul] at h h'
      linarith
    · have ha : 0 < (m - y) / (m - x) := by
        rcases hxy with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · have := lt_of_le_of_ne h2 hym
          exact div_pos (by linarith) (by linarith)
        · have := lt_of_le_of_ne h1 (Ne.symm hym)
          exact div_pos_of_neg_of_neg (by linarith) (by linarith)
      have hb : 0 < (y - x) / (m - x) := by
        rcases hxy with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · exact div_pos (by linarith) (by linarith)
        · exact div_pos_of_neg_of_neg (by linarith) (by linarith)
      have hab : (m - y) / (m - x) + (y - x) / (m - x) = 1 := by
        rw [← add_div, div_eq_one_iff_eq hd]; ring
      have h := hf.2 hx hm hne ha hb hab
      simp only [smul_eq_mul] at h
      have e : (m - y) / (m - x) * x + (y - x) / (m - x) * m = y := by field_simp; ring
      rw [e] at h
      have h1 := mul_le_mul_of_nonneg_left (hmax x hx) hb.le
      have h2 : (m - y) / (m - x) * f x + (y - x) / (m - x) * f x = f x := by
        rw [← add_mul, hab, one_mul]
      linarith
  refine ⟨hm, ?_, ?_⟩
  · rintro x ⟨hx, hxm⟩ y ⟨hy, hym⟩ hxy
    exact key x hx y hy (ne_of_lt (lt_of_lt_of_le hxy hym)) (Or.inl ⟨hxy, hym⟩)
  · rintro x ⟨hx, hxm⟩ y ⟨hy, hym⟩ hxy
    exact key y hy x hx (ne_of_gt (lt_of_le_of_lt hxm hxy)) (Or.inr ⟨hxm, hxy⟩)

/-- What is asked of the function `ℓ b a`, for `b` and `a` above 0. -/
structure Concave2 (ℓ : ℝ → ℝ → ℝ) : Prop where
  /-- it is analytic in both numbers together -/
  analytic : ∀ b a : ℝ, 0 < b → 0 < a → AnalyticAt ℝ (fun q : ℝ × ℝ => ℓ q.1 q.2) (b, a)
  /-- its second derivative in `a` is below 0 -/
  bends : ∀ b a : ℝ, 0 < b → 0 < a → deriv (deriv (ℓ b)) a < 0
  /-- at every `b` there is a best `a` -/
  best : ∀ b : ℝ, 0 < b → ∃ a, 0 < a ∧ ∀ a', 0 < a' → ℓ b a' ≤ ℓ b a

namespace Concave2

variable {ℓ : ℝ → ℝ → ℝ}

lemma analytic_right (h : Concave2 ℓ) {b a : ℝ} (hb : 0 < b) (ha : 0 < a) :
    AnalyticAt ℝ (ℓ b) a := by
  have h1 : AnalyticAt ℝ (fun a : ℝ => (b, a)) a := by fun_prop
  exact AnalyticAt.comp (g := fun q : ℝ × ℝ => ℓ q.1 q.2) (h.analytic b a hb ha) h1

lemma risesFalls (h : Concave2 ℓ) {b : ℝ} (hb : 0 < b) : ∃ a, RisesFalls (ℓ b) (Ioi 0) a := by
  obtain ⟨a, ha, hmax⟩ := h.best b hb
  refine ⟨a, StrictConcaveOn.risesFalls ?_ ha fun x hx => hmax x hx⟩
  refine strictConcaveOn_of_deriv2_neg' (convex_Ioi 0) ?_ ?_
  · exact fun x hx => (h.analytic_right hb hx).continuousAt.continuousWithinAt
  · intro x hx
    simpa using h.bends b x hb hx

lemma hasRidge (h : Concave2 ℓ) : HasRidge ℓ (Ioi 0) (Ioi 0) :=
  fun _ hb => Or.inl (h.risesFalls hb)

lemma ridgeSet_eq (h : Concave2 ℓ) : ridgeSet ℓ (Ioi 0) (Ioi 0) = Ioi 0 := by
  ext b; exact ⟨fun hb => hb.1, fun hb => ⟨hb, h.risesFalls hb⟩⟩

lemma continuousOn (h : Concave2 ℓ) :
    ContinuousOn (fun q : ℝ × ℝ => ℓ q.1 q.2) (Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ)) :=
  fun q hq => (h.analytic q.1 q.2 hq.1 hq.2).continuousAt.continuousWithinAt

lemma ridge_pos (h : Concave2 ℓ) {b : ℝ} (hb : 0 < b) : 0 < bestAt ℓ (Ioi 0) b :=
  (ridge_spec (h.risesFalls hb)).1

lemma le_curve (h : Concave2 ℓ) {b a : ℝ} (hb : 0 < b) (ha : 0 < a) :
    ℓ b a ≤ curve ℓ (Ioi 0) b :=
  (ridge_spec (h.risesFalls hb)).le ha

/-- The slope in the second number. -/
noncomputable def slope (ℓ : ℝ → ℝ → ℝ) (q : ℝ × ℝ) : ℝ :=
  fderiv ℝ (fun q : ℝ × ℝ => ℓ q.1 q.2) q (0, 1)

lemma slope_eq (h : Concave2 ℓ) {b a : ℝ} (hb : 0 < b) (ha : 0 < a) :
    slope ℓ (b, a) = deriv (ℓ b) a := by
  have h1 := (h.analytic b a hb ha).differentiableAt.hasFDerivAt
  have h2 : HasDerivAt (fun a : ℝ => (b, a)) (0, 1) a :=
    (hasDerivAt_const a b).prodMk (hasDerivAt_id a)
  exact (HasFDerivAt.comp_hasDerivAt (l := fun q : ℝ × ℝ => ℓ q.1 q.2) a h1 h2).deriv.symm

lemma analyticAt_slope (h : Concave2 ℓ) {b a : ℝ} (hb : 0 < b) (ha : 0 < a) :
    AnalyticAt ℝ (slope ℓ) (b, a) :=
  AnalyticAt.comp (g := ContinuousLinearMap.apply ℝ ℝ ((0, 1) : ℝ × ℝ))
    (ContinuousLinearMap.analyticAt _ _) (h.analytic b a hb ha).fderiv

/-- The best second number is analytic in the first. -/
lemma analyticAt_ridge (h : Concave2 ℓ) {b : ℝ} (hb : 0 < b) :
    AnalyticAt ℝ (bestAt ℓ (Ioi 0)) b := by
  have ha := h.ridge_pos hb
  set u : ℝ × ℝ := (b, bestAt ℓ (Ioi 0) b) with hu
  have hs := h.analyticAt_slope hb ha
  have zero : ∀ b' : ℝ, 0 < b' → slope ℓ (b', bestAt ℓ (Ioi 0) b') = 0 := by
    intro b' hb'
    rw [h.slope_eq hb' (h.ridge_pos hb')]
    refine IsLocalMax.deriv_eq_zero ?_
    filter_upwards [Ioi_mem_nhds (h.ridge_pos hb')] with a' ha'
    exact h.le_curve hb' ha'
  have hc : ContDiffAt ℝ ω (slope ℓ) u := hs.contDiffAt
  have hval : (fderiv ℝ (slope ℓ) u ∘L .inr ℝ ℝ ℝ) 1 < 0 := by
    have h1 := hs.differentiableAt.hasFDerivAt
    have h2 : HasDerivAt (fun a : ℝ => (b, a)) (0, 1) (bestAt ℓ (Ioi 0) b) :=
      (hasDerivAt_const _ b).prodMk (hasDerivAt_id _)
    have h3 := HasFDerivAt.comp_hasDerivAt (l := slope ℓ) _ h1 h2
    have h4 : (slope ℓ ∘ fun a : ℝ => (b, a)) =ᶠ[𝓝 (bestAt ℓ (Ioi 0) b)] deriv (ℓ b) := by
      filter_upwards [Ioi_mem_nhds ha] with a' ha'
      exact h.slope_eq hb ha'
    have h5 := h4.deriv_eq
    rw [h3.deriv] at h5
    have h6 := h.bends b _ hb ha
    rw [← h5] at h6
    simpa using h6
  have hinv : (fderiv ℝ (slope ℓ) u ∘L .inr ℝ ℝ ℝ).IsInvertible := by
    set L := fderiv ℝ (slope ℓ) u ∘L .inr ℝ ℝ ℝ with hL
    refine ⟨ContinuousLinearEquiv.unitsEquivAut ℝ (Units.mk0 (L 1) hval.ne), ?_⟩
    ext; simp
  have hψ := hc.contDiffAt_implicitFunction (by simp) hinv
  have hev := hc.eventually_apply_eq_iff_implicitFunction (by simp) hinv
  have ht := tendsto_ridge isOpen_Ioi isOpen_Ioi h.continuousOn h.hasRidge
    (b := b) (by rw [h.ridgeSet_eq]; exact hb)
  refine hψ.analyticAt.congr ?_
  filter_upwards [ht.eventually hev, Ioi_mem_nhds hb] with b' h1 hb'
  exact h1.mp (by rw [zero b' hb', hu, zero b hb])

lemma analyticAt_curve (h : Concave2 ℓ) {b : ℝ} (hb : 0 < b) :
    AnalyticAt ℝ (curve ℓ (Ioi 0)) b := by
  have h1 : AnalyticAt ℝ (fun b' : ℝ => (b', bestAt ℓ (Ioi 0) b')) b :=
    analyticAt_id.prod (h.analyticAt_ridge hb)
  exact AnalyticAt.comp (g := fun q : ℝ × ℝ => ℓ q.1 q.2)
    (f := fun b' : ℝ => (b', bestAt ℓ (Ioi 0) b')) (x := b) (h.analytic b _ hb (h.ridge_pos hb)) h1

/-- **The step.** A point `(b, a)` is higher than all of the lines at `e₀` and `e₁`, and between
them. Then there is a peak between them, and nothing between them is higher. -/
theorem exists_highest_peak (h : Concave2 ℓ) {e₀ e₁ b a : ℝ} (h₀ : 0 < e₀) (hb₀ : e₀ < b) (hb₁ : b < e₁)
    (ha : 0 < a) (l₀ : ∀ a', 0 < a' → ℓ e₀ a' < ℓ b a) (l₁ : ∀ a', 0 < a' → ℓ e₁ a' < ℓ b a) :
    ∃ b' ∈ Ioo e₀ e₁, ∃ a', 0 < a' ∧
      IsPeakOf (fun q : ℝ × ℝ => ℓ q.1 q.2) (Ioi 0 ×ˢ Ioi 0) (b', a') ∧
      ∀ x ∈ Icc e₀ e₁, ∀ y, 0 < y → ℓ x y ≤ ℓ b' a' := by
  have hb : 0 < b := h₀.trans hb₀
  have h₁ : 0 < e₁ := hb.trans hb₁
  have hcont : ContinuousOn (curve ℓ (Ioi 0)) (Icc e₀ e₁) := fun x hx =>
    (h.analyticAt_curve (lt_of_lt_of_le h₀ hx.1)).continuousAt.continuousWithinAt
  obtain ⟨m, hm, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨b, hb₀.le, hb₁.le⟩ hcont
  have hbm : ℓ b a ≤ curve ℓ (Ioi 0) m := (h.le_curve hb ha).trans (hmax ⟨hb₀.le, hb₁.le⟩)
  have low₀ : curve ℓ (Ioi 0) e₀ < curve ℓ (Ioi 0) m := lt_of_lt_of_le (l₀ _ (h.ridge_pos h₀)) hbm
  have low₁ : curve ℓ (Ioi 0) e₁ < curve ℓ (Ioi 0) m := lt_of_lt_of_le (l₁ _ (h.ridge_pos h₁)) hbm
  have hm' : m ∈ Ioo e₀ e₁ := by
    refine ⟨lt_of_le_of_ne hm.1 ?_, lt_of_le_of_ne hm.2 ?_⟩
    · rintro rfl; exact lt_irrefl _ low₀
    · rintro rfl; exact lt_irrefl _ low₁
  have hmp : 0 < m := h₀.trans hm'.1
  refine ⟨m, hm', bestAt ℓ (Ioi 0) m, h.ridge_pos hmp, ?_,
    fun x hx y hy => (h.le_curve (lt_of_lt_of_le h₀ hx.1) hy).trans (hmax hx)⟩
  rw [isPeak_iff isOpen_Ioi isOpen_Ioi h.continuousOn h.hasRidge, h.ridgeSet_eq]
  refine ⟨hmp, rfl, hmp, ?_⟩
  rcases (h.analyticAt_curve hmp).eventually_eq_or_eventually_ne
      (analyticAt_const (v := curve ℓ (Ioi 0) m)) with hlevel | hne
  · exfalso
    have hall : EqOn (curve ℓ (Ioi 0)) (fun _ => curve ℓ (Ioi 0) m) (Ioi 0) :=
      AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq (fun x hx => h.analyticAt_curve hx)
        (fun x _ => analyticAt_const) isPreconnected_Ioi hmp hlevel
    exact absurd (hall h₀) low₀.ne
  · filter_upwards [eventually_nhdsWithin_iff.mp hne, Icc_mem_nhds hm'.1 hm'.2] with x hx hxI _ hxm
    exact lt_of_le_of_ne (hmax hxI) (hx hxm)

/-- **The step.** A point `(b, a)` is higher than all of the lines at `e₀` and `e₁`, and between
them. Then there is a peak between them. -/
theorem exists_peak (h : Concave2 ℓ) {e₀ e₁ b a : ℝ} (h₀ : 0 < e₀) (hb₀ : e₀ < b) (hb₁ : b < e₁)
    (ha : 0 < a) (l₀ : ∀ a', 0 < a' → ℓ e₀ a' < ℓ b a) (l₁ : ∀ a', 0 < a' → ℓ e₁ a' < ℓ b a) :
    ∃ b' ∈ Ioo e₀ e₁, ∃ a', 0 < a' ∧
      IsPeakOf (fun q : ℝ × ℝ => ℓ q.1 q.2) (Ioi 0 ×ˢ Ioi 0) (b', a') := by
  obtain ⟨b', hb', a', ha', hp, -⟩ := h.exists_highest_peak h₀ hb₀ hb₁ ha l₀ l₁
  exact ⟨b', hb', a', ha', hp⟩

end Concave2

end Surpyval

#print axioms Surpyval.Concave2.exists_highest_peak
#print axioms Surpyval.Concave2.exists_peak
