import SurpyvalProofs.SolvedManyPeaksBest
import SurpyvalProofs.SolvedManyPeaksLooks

/-!
# Lemma 1 of the page, for the rows of a Weibull

`docs/proofs/solved_many_peaks.rst`. `highest rows b` is `ℓ*(b)`, the least upper bound of the log-likelihood over all scales at
the shape `b`: the highest value, or the limit as the rate goes to 0 where that is higher than every member at this shape.

* `rate_between`: on a closed stretch of shapes it is had at a rate between two numbers.
* `highest_near_tangent`: Lemma 1, the parabola about the tangent. `ceiling_second_order`: Lemma 1, the ceiling.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksCeiling

open SolvedManyPeaksRows SolvedManyPeaksBend SolvedManyPeaksBest

/-- `ℓ*(b)`: the least upper bound of the log-likelihood over all scales, at the shape `b`. -/
noncomputable def highest (rows : List Row) (b : ℝ) : ℝ := sSup ((fun alpha => logLik rows alpha b) '' Ioi 0)

/-- The page's `N_F`: the weight of the units known to have failed, those still running in a window that ends among them. -/
noncomputable def allFound (rows : List Row) : ℝ := sumRows rows fun row => row.n * (row.exact + onEnd (fun _ => 1) row.goneBy)

/-- The hazards before what is known, over the rate `k`. -/
noncomputable def before (rows : List Row) (b : ℝ) : ℝ := sumRows rows fun row => row.n * hazSize row.l row.aliveAt b

variable {rows : List Row}

lemma onEnd_mono {F G : ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → F x ≤ G x) : onEnd F q ≤ onEnd G q := by
  induction q with
  | top => exact le_rfl
  | coe q => exact h q rfl

lemma onEnd_nonneg {F : ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → 0 ≤ F x) : 0 ≤ onEnd F q := by
  induction q with
  | top => exact le_rfl
  | coe q => exact h q rfl

/-- The slope in the rate, from the rows: `k` times it is the slope in `log k`. -/
lemma inRate_rows (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    inRate (inTwo rows) (b, k) * k = sumRows rows fun row => row.inRate b k := by
  have h₁ : HasDerivAt (fun x => sumRows rows fun row => row.valueAt b (x * k)) (sumRows rows fun row => row.inRate b (1 * k) / 1) 1 :=
    hasDeriv_sumRows (F := fun row x => row.valueAt b (x * k)) (F' := fun row x => row.inRate b (x * k) / x)
      fun row hr => (Row.hasDeriv_rate (h row hr) hb hk one_pos).1
  have h₂ : HasDerivAt (fun x => inTwo rows (b, x * k)) (inRate (inTwo rows) (b, k) * k) 1 := by
    have h₃ := (inTwo_deriv h (mem_domain hb hk)).1
    rw [← one_mul k] at h₃
    have := h₃.comp (1:ℝ) ((hasDerivAt_id (1:ℝ)).mul_const k)
    rw [one_mul] at this
    exact this.congr_deriv (by ring)
  have e : (fun x => sumRows rows fun row => row.valueAt b (x * k)) =ᶠ[𝓝 1] fun x => inTwo rows (b, x * k) := by
    filter_upwards [Ioi_mem_nhds one_pos] with x hx
    have hx' : 0 < x * k := mul_pos hx hk
    rw [← inTwo_eq h hb hx', ← logLik_sumRows h hb hx']
    rfl
  have := (h₂.congr_of_eventuallyEq e).unique h₁
  simpa using this

lemma sumRows_sub_mul (F G : Row → ℝ) (c : ℝ) : (sumRows rows fun row => F row - c * G row) = sumRows rows F - c * sumRows rows G := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rows ih =>
    simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]; ring

/-- The hazards before what is known hold the slope down: in `log k` it is at most `N_F` less all of them. -/
lemma slope_le (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    inRate (inTwo rows) (b, k) * k ≤ allFound rows - k * before rows b := by
  rw [inRate_rows h hb hk, allFound, before, ← sumRows_sub_mul]
  refine sumRows_le fun row hr => ?_
  obtain ⟨hn, hl, hla, hag, hlr, -⟩ := row.parts (h row hr)
  have h₁ : onEnd (fun q => etaOf (k * hazSize row.aliveAt q b)) row.goneBy ≤ onEnd (fun _ => 1) row.goneBy :=
    onEnd_mono fun x hx => (etaOf_lt_one (mul_pos hk (hazSize_pos (hl.trans hla) (WithTop.coe_lt_coe.mp (hx ▸ hag)) hb))).le
  have h₂ : 0 ≤ onEnd (fun r => etaOf (k * hazSize row.l r b)) row.r :=
    onEnd_nonneg fun x hx => (etaOf_pos (mul_pos hk (hazSize_pos hl (WithTop.coe_lt_coe.mp (hx ▸ hlr)) hb))).le
  have := mul_le_mul_of_nonneg_left (add_le_add (add_le_add (le_refl row.exact) h₁) (neg_nonpos.mpr h₂)) hn.le
  rw [Row.inRate]
  linarith

lemma sum_pos {F : Row → ℝ} (h : ∀ row ∈ rows, 0 ≤ F row) (hs : ∃ row ∈ rows, 0 < F row) : 0 < sumRows rows F := by
  have := sum_neg (rows := rows) (F := fun row => -F row) (fun row hr => by linarith [h row hr])
    (hs.imp fun row hr => ⟨hr.1, by linarith [hr.2]⟩)
  rw [sumRows_neg] at this
  linarith

lemma before_pos (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b : ℝ} (hb : 0 < b) : 0 < before rows b := by
  obtain ⟨s, -, ⟨row, hr, hs⟩, -⟩ := hD
  refine sum_pos (fun row hr => ?_) ⟨row, hr, ?_⟩
  · obtain ⟨hn, hl, hla, -⟩ := row.parts (h row hr)
    refine mul_nonneg hn.le (div_nonneg ?_ hb.le)
    linarith [rpow_le_rpow hl hla hb.le]
  · obtain ⟨hn, hl, -⟩ := row.parts (h row hr)
    exact mul_pos hn (hazSize_pos hl (by rw [← start_eq, hs.1]; exact hs.2) hb)

lemma before_continuous (h : ∀ row ∈ rows, row.Legal) : ContinuousOn (before rows) (Ioi 0) := by
  induction rows with
  | nil => exact continuousOn_const (c := (0:ℝ))
  | cons r rows ih =>
    have e : before (r :: rows) = fun b => r.n * hazSize r.l r.aliveAt b + before rows b := by funext b; simp [before, sumRows]
    rw [e]
    obtain ⟨-, hl, hla, -⟩ := r.parts (h r List.mem_cons_self)
    refine ContinuousOn.add (continuousOn_const.mul ?_) (ih fun row hr => h row (List.mem_cons_of_mem _ hr))
    have : ContinuousOn (fun b : ℝ => hazSize r.l r.aliveAt b) (Ioi 0) :=
      (hazSize_smooth hl (hl.trans hla)).continuousOn.comp (f := fun b : ℝ => (b, (0:ℝ)))
        (by fun_prop) fun b hb => ⟨hb, mem_univ _⟩
    exact this

/-- The function falls from `u` to `v` where its slope is not above 0, and the like. -/
lemma falls_to {g g' : ℝ → ℝ} {u v : ℝ} (huv : u ≤ v) (hc : ContinuousOn g (Icc u v)) (hg : ∀ x ∈ Ioo u v, HasDerivAt g (g' x) x)
    (hn : ∀ x ∈ Ioo u v, g' x ≤ 0) : g v ≤ g u := by
  have := antitoneOn_of_deriv_nonpos (convex_Icc u v) hc
    (fun x hx => (hg x (by simpa using hx)).differentiableAt.differentiableWithinAt)
    (fun x hx => by rw [(hg x (by simpa using hx)).deriv]; exact hn x (by simpa using hx))
  exact this (left_mem_Icc.mpr huv) (right_mem_Icc.mpr huv) huv

/-- **The best rates over a closed stretch of shapes** are between two numbers, the lower one above 0 if some unit is known to
have failed in a window without an end; and the highest value, or limit, at a shape is that of the best rate, 0 being
the rate of the limit. -/
theorem rate_between (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b₀ B : ℝ} (hb₀ : 0 < b₀) :
    ∃ lo hi, Icc b₀ B ×ˢ Icc lo hi ⊆ domain rows ∧ 0 ≤ lo ∧ ∀ b ∈ Icc b₀ B, ∃ t ∈ Icc lo hi,
      (∀ θ ∈ Icc lo hi, inTwo rows (b, θ) ≤ inTwo rows (b, t)) ∧ (∀ k, 0 < k → inTwo rows (b, k) ≤ inTwo rows (b, t)) ∧
      highest rows b = inTwo rows (b, t) := by
  have pos : ∀ b ∈ Icc b₀ B, 0 < b := fun b hb => hb₀.trans_le hb.1
  rcases (Icc b₀ B).eq_empty_or_nonempty with hE | hne
  · exact ⟨0, 0, by simp [hE], le_rfl, by simp [hE]⟩
  have hN := openFound_nonneg h
  -- the upper number
  obtain ⟨bA, hbA, least⟩ := isCompact_Icc.exists_isMinOn hne ((before_continuous h).mono fun b hb => pos b hb)
  have hA : 0 < before rows bA := before_pos h hD (pos _ hbA)
  have hF : 0 ≤ allFound rows := List.sum_nonneg fun x hx => by
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    have hn := (row.parts (h row hr)).1
    refine mul_nonneg hn.le (add_nonneg ?_ (onEnd_nonneg fun _ _ => zero_le_one))
    unfold Row.exact; split <;> norm_num
  set hi := (allFound rows + 1) / before rows bA with hhi
  have hhi0 : 0 < hi := by positivity
  have down : ∀ b ∈ Icc b₀ B, ∀ k, hi ≤ k → inRate (inTwo rows) (b, k) < 0 := by
    intro b hb k hk
    have hk0 := hhi0.trans_le hk
    have h₁ := slope_le h (pos b hb) hk0
    have h₂ : before rows bA ≤ before rows b := least hb
    have h₃ : allFound rows + 1 ≤ k * before rows b := by
      calc allFound rows + 1 = hi * before rows bA := by rw [hhi, div_mul_cancel₀ _ hA.ne']
        _ ≤ k * before rows b := by gcongr
    have : inRate (inTwo rows) (b, k) * k < 0 := by linarith
    exact neg_of_mul_neg_left this hk0.le
  -- the lower one
  obtain ⟨lo, hlo0, hlohi, hdom, up⟩ : ∃ lo, 0 ≤ lo ∧ lo ≤ hi ∧ Icc b₀ B ×ˢ Icc lo hi ⊆ domain rows ∧
      ∀ b ∈ Icc b₀ B, ∀ k, 0 < k → k < lo → 0 < inRate (inTwo rows) (b, k) := by
    rcases hN.eq_or_lt with h0 | h0
    · exact ⟨0, le_rfl, hhi0.le, fun z hz => ⟨pos _ hz.1, Or.inl h0.symm⟩, fun b _ k hk hk' => absurd hk hk'.not_gt⟩
    · have hs : ContDiffOn ℝ ((1:ℕ) + 1) (smoothPart rows) anyRate := by
        simpa [one_add_one_eq_two] using smooth_rows h
      have hc : ContinuousOn (inRate (smoothPart rows)) anyRate := (inRate_smooth isOpen_anyRate hs).continuousOn
      obtain ⟨M, hM⟩ := (isCompact_Icc.prod (isCompact_Icc (a := (0:ℝ)) (b := hi))).exists_bound_of_continuousOn
        (hc.mono (fun z hz => ⟨pos _ hz.1, mem_univ _⟩ : Icc b₀ B ×ˢ Icc 0 hi ⊆ anyRate))
      have hM0 : 0 ≤ M := (norm_nonneg _).trans (hM (bA, 0) ⟨hbA, le_rfl, hhi0.le⟩)
      set lo := min hi (SolvedManyPeaksRows.openFound rows / (M + 1))
      have hlo : 0 < lo := lt_min hhi0 (by positivity)
      refine ⟨lo, hlo.le, min_le_left _ _, fun z hz => ⟨pos _ hz.1, Or.inr (hlo.trans_le hz.2.1)⟩, fun b hb k hk hk' => ?_⟩
      have h₁ : HasDerivAt (fun k => inTwo rows (b, k)) (SolvedManyPeaksRows.openFound rows * k⁻¹ + inRate (smoothPart rows) (b, k)) k :=
        ((hasDerivAt_log hk.ne').const_mul _).add
          (hasDeriv_inRate isOpen_anyRate ((smooth_rows h).of_le one_le_two) ⟨pos b hb, mem_univ _⟩)
      rw [(inTwo_deriv h (mem_domain (pos b hb) hk)).1.unique h₁]
      have h₂ := (abs_le.mp (hM (b, k) ⟨hb, hk.le, hk'.le.trans (min_le_left _ _)⟩)).1
      have h₃ : M + 1 < SolvedManyPeaksRows.openFound rows * k⁻¹ := by
        rw [← div_eq_mul_inv, lt_div_iff₀ hk]
        have := hk'.trans_le (min_le_right _ _)
        rw [lt_div_iff₀ (by positivity)] at this
        linarith
      linarith
  refine ⟨lo, hi, hdom, hlo0, fun b hb => ?_⟩
  have hbp := pos b hb
  have cont : ContinuousOn (fun k => inTwo rows (b, k)) (Icc lo hi) :=
    (inTwo_smooth h).continuousOn.comp (by fun_prop) fun k hk => hdom ⟨hb, hk⟩
  obtain ⟨t, ht, top⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr hlohi) cont
  have all : ∀ k, 0 < k → inTwo rows (b, k) ≤ inTwo rows (b, t) := by
    intro k hk
    have der : ∀ x, 0 < x → HasDerivAt (fun k => inTwo rows (b, k)) (inRate (inTwo rows) (b, x)) x := fun x hx =>
      (inTwo_deriv h (mem_domain hbp hx)).1
    rcases lt_or_ge k lo with h₁ | h₁
    · have := falls_to (g := fun k => -inTwo rows (b, k)) h₁.le
        (fun x hx => (der x (hk.trans_le hx.1)).neg.continuousAt.continuousWithinAt)
        (fun x hx => (der x (hk.trans hx.1)).neg)
        (fun x hx => by linarith [up b hb x (hk.trans hx.1) hx.2])
      exact (neg_le_neg_iff.mp this).trans (top (left_mem_Icc.mpr hlohi))
    · rcases le_or_gt k hi with h₂ | h₂
      · exact top ⟨h₁, h₂⟩
      · have := falls_to h₂.le (fun x hx => (der x (hhi0.trans_le hx.1)).continuousAt.continuousWithinAt)
          (fun x hx => der x (hhi0.trans hx.1)) (fun x hx => (down b hb x hx.1.le).le)
        exact this.trans (top (right_mem_Icc.mpr hlohi))
  refine ⟨t, ht, fun θ hθ => top hθ, all, ?_⟩
  -- the least upper bound over the scales
  have scale : ∀ k, 0 < k → inTwo rows (b, k) ∈ (fun alpha => logLik rows alpha b) '' Ioi 0 := fun k hk =>
    ⟨scaleAt b (k / b), scaleAt_pos (div_pos hk hbp), inTwo_eq h hbp hk⟩
  refine IsLUB.sSup_eq ⟨?_, fun M hM => ?_⟩
  · rintro _ ⟨alpha, ha, rfl⟩
    have hk : 0 < b * alpha ^ (-b) := mul_pos hbp (rpow_pos_of_pos ha _)
    have e := inTwo_eq h hbp hk
    rw [mul_div_cancel_left₀ _ hbp.ne', scaleAt_rate ha hbp] at e
    change logLik rows alpha b ≤ _
    rw [e]
    exact all _ hk
  · rcases (hlo0.trans ht.1).eq_or_lt with h0 | h0
    · -- a rate of 0: the limit
      have hc : ContinuousAt (fun k => inTwo rows (b, k)) t := (inTwo_deriv h (hdom ⟨hb, ht⟩)).1.continuousAt
      refine le_of_tendsto (hc.continuousWithinAt (s := Ioi t)) ?_
      filter_upwards [self_mem_nhdsWithin] with k hk
      exact hM (scale k (h0 ▸ hk))
    · exact hM (scale t h0)

/-- **Lemma 1** of solved_many_peaks.rst, its last claim and what the ceiling rests on: on a closed stretch of shapes there is
one number `C`, and at each shape `m` a rate `t m`, at which the highest value of `m` is had, the rate 0 standing for the
limit, such that `ℓ*` is within `C (b - m) ^ 2 / 2` of the tangent with the slope of the likelihood in the shape
there, for all shapes of the stretch. -/
theorem highest_near_tangent (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b₀ B : ℝ} (hb₀ : 0 < b₀) :
    ∃ C, 0 ≤ C ∧ ∃ t : ℝ → ℝ, (∀ m ∈ Icc b₀ B, 0 ≤ t m ∧ (m, t m) ∈ domain rows ∧ highest rows m = inTwo rows (m, t m)) ∧
      ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B,
        |highest rows b - (highest rows m + inShape (inTwo rows) (m, t m) * (b - m))| ≤ C / 2 * (b - m) ^ 2 := by
  obtain ⟨lo, hi, hdom, hlo, hbest⟩ := rate_between h hD hb₀ (B := B)
  choose! t ht top _ hh using hbest
  obtain ⟨C, hC, hcurve⟩ := curve_near_tangent (isOpen_domain rows) (inTwo_smooth h) hdom
    (fun z hz => inRate_bends_down h hD (hb₀.trans_le hz.1.1) (hlo.trans hz.2.1) (hdom hz)) ht top
  refine ⟨C, hC, t, fun m hm => ⟨hlo.trans (ht m hm).1, hdom ⟨hm, ht m hm⟩, hh m hm⟩, fun m hm b hb => ?_⟩
  rw [hh m hm, hh b hb]
  exact hcurve m hm b hb

/-- The ceiling of the second order: the value in the middle, the slope there times the half length, and `C h ^ 2 / 2`. -/
noncomputable def ceiling (f d : ℝ → ℝ) (C x y : ℝ) : ℝ :=
  f ((x + y) / 2) + |d ((x + y) / 2)| * ((y - x) / 2) + C / 2 * ((y - x) / 2) ^ 2

/-- A parabola about the tangent at the middle gives a ceiling, and one that is above the highest value on the piece by at most
`C h ^ 2`. -/
lemma ceiling_at {f d : ℝ → ℝ} {C x y : ℝ}
    (hf : ∀ b ∈ Icc x y, |f b - (f ((x + y) / 2) + d ((x + y) / 2) * (b - (x + y) / 2))| ≤ C / 2 * (b - (x + y) / 2) ^ 2) (hC : 0 ≤ C)
    (hxy : x < y) :
    (∀ b ∈ Icc x y, f b ≤ ceiling f d C x y) ∧ ∀ M, (∀ b ∈ Icc x y, f b ≤ M) → ceiling f d C x y ≤ M + C * ((y - x) / 2) ^ 2 := by
  set m := (x + y) / 2 with hm'
  set w := (y - x) / 2 with hw'
  have hw : 0 < w := by linarith
  have hxm : x = m - w := by linarith
  have hym : y = m + w := by linarith
  constructor
  · intro b hb
    have h₁ := (abs_le.mp (hf b hb)).2
    have h₂ : |b - m| ≤ w := abs_le.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
    have h₃ : d m * (b - m) ≤ |d m| * w :=
      (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left h₂ (abs_nonneg _))
    have h₄ : C / 2 * (b - m) ^ 2 ≤ C / 2 * w ^ 2 := by
      rw [← sq_abs (b - m)]; gcongr
    simp only [ceiling, ← hm', ← hw']
    linarith
  · intro M hM
    simp only [ceiling, ← hm', ← hw']
    rcases le_total 0 (d m) with h | h
    · have h₁ := (abs_le.mp (hf y ⟨hxy.le, le_rfl⟩)).1
      have h₂ := hM y ⟨hxy.le, le_rfl⟩
      rw [show y - m = w by linarith] at h₁
      rw [abs_of_nonneg h]; linarith
    · have h₁ := (abs_le.mp (hf x ⟨le_rfl, hxy.le⟩)).1
      have h₂ := hM x ⟨le_rfl, hxy.le⟩
      rw [show x - m = -w by linarith, neg_sq] at h₁
      rw [abs_of_nonpos h]; linarith

/-- The same for the pieces of a stretch. -/
lemma ceiling_is {f d : ℝ → ℝ} {C b₀ B x y : ℝ}
    (hf : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |f b - (f m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2) (hC : 0 ≤ C) (hx : b₀ ≤ x) (hxy : x < y)
    (hy : y ≤ B) : (∀ b ∈ Icc x y, f b ≤ ceiling f d C x y) ∧ ∀ M, (∀ b ∈ Icc x y, f b ≤ M) → ceiling f d C x y ≤ M + C * ((y - x) / 2) ^ 2 :=
  ceiling_at (fun b hb => hf _ ⟨by linarith, by linarith⟩ b ⟨hx.trans hb.1, hb.2.trans hy⟩) hC hxy

/-- **Lemma 1** of solved_many_peaks.rst: a ceiling of the second order for every piece of a closed stretch of shapes, with one
number `C` for all of them, for any rows in any windows with (D). (No `h₀` is needed: the pieces may be as long as the
stretch.) -/
theorem ceiling_second_order (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows) {b₀ B : ℝ} (hb₀ : 0 < b₀) :
    ∃ C, 0 ≤ C ∧ ∃ t : ℝ → ℝ, (∀ m ∈ Icc b₀ B, 0 ≤ t m ∧ (m, t m) ∈ domain rows ∧ highest rows m = inTwo rows (m, t m)) ∧
      (∀ x y, b₀ ≤ x → x < y → y ≤ B →
        (∀ b ∈ Icc x y, highest rows b ≤ ceiling (highest rows) (fun m => inShape (inTwo rows) (m, t m)) C x y) ∧
        ∀ M, (∀ b ∈ Icc x y, highest rows b ≤ M) →
          ceiling (highest rows) (fun m => inShape (inTwo rows) (m, t m)) C x y ≤ M + C * ((y - x) / 2) ^ 2) ∧
      ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B,
        highest rows m + inShape (inTwo rows) (m, t m) * (b - m) - C / 2 * (b - m) ^ 2 ≤ highest rows b := by
  obtain ⟨C, hC, t, ht, hf⟩ := highest_near_tangent h hD hb₀ (B := B)
  refine ⟨C, hC, t, ht, fun x y hx hxy hy => ceiling_is (d := fun m => inShape (inTwo rows) (m, t m)) hf hC hx hxy hy, fun m hm b hb => ?_⟩
  linarith [(abs_le.mp (hf m hm b hb)).1]

end Surpyval.SolvedManyPeaksCeiling

#print axioms Surpyval.SolvedManyPeaksCeiling.rate_between
#print axioms Surpyval.SolvedManyPeaksCeiling.highest_near_tangent
#print axioms Surpyval.SolvedManyPeaksCeiling.ceiling_second_order
