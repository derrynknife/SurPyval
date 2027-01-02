import SurpyvalProofs.Rate
import SurpyvalProofs.Strip

/-!
# A peak of a Weibull between two shapes

`exists_peak_between`: let the rows be legal, one of them curved, and let every shape have a best
scale. If some Weibull is more likely than every Weibull with the shape `e₀` and every one with the
shape `e₁`, and its shape is between the two, there is a peak with a shape between the two.
-/

open Real Set Filter Topology ContDiff

namespace Surpyval

/-- The log-likelihood in the shape `b` and the rate `lam = alpha ^ (-b)`. -/
noncomputable def rateLik (rows : List Row) (b lam : ℝ) : ℝ := logLik rows (scaleAt b lam) b

/-! ## It is analytic in both numbers together -/

section Analytic

variable {q : ℝ × ℝ}

lemma eventually_pos (hb : 0 < q.1) (hl : 0 < q.2) : ∀ᶠ p : ℝ × ℝ in 𝓝 q, 0 < p.1 ∧ 0 < p.2 :=
  (continuous_fst.continuousAt.eventually_const_lt hb).and
    (continuous_snd.continuousAt.eventually_const_lt hl)

lemma analyticAt_log {f : ℝ × ℝ → ℝ} (h : AnalyticAt ℝ f q) (hp : 0 < f q) :
    AnalyticAt ℝ (fun p => log (f p)) q :=
  (h.contDiffAt (n := ω).log hp.ne').analyticAt

lemma analyticAt_power {x : ℝ} (hx : 0 ≤ x) (hb : 0 < q.1) :
    AnalyticAt ℝ (fun p : ℝ × ℝ => x ^ p.1) q := by
  rcases hx.eq_or_lt with rfl | hx
  · refine (analyticAt_const (v := (0:ℝ))).congr ?_
    filter_upwards [continuous_fst.continuousAt.eventually_const_lt hb] with p hp
    exact (zero_rpow hp.ne').symm
  · have h : AnalyticAt ℝ (fun p : ℝ × ℝ => exp (log x * p.1)) q :=
      (analyticAt_const.mul analyticAt_fst).rexp'
    refine h.congr (Eventually.of_forall fun p => ?_)
    exact (rpow_def_of_pos hx p.1).symm

lemma analyticAt_surv {x : ℝ} (hx : 0 ≤ x) (hb : 0 < q.1) (hl : 0 < q.2) :
    AnalyticAt ℝ (fun p : ℝ × ℝ => surv (scaleAt p.1 p.2) p.1 x) q := by
  refine (((analyticAt_power hx hb).mul analyticAt_snd).neg.rexp').congr ?_
  filter_upwards [eventually_pos hb hl] with p hp
  simpa using (surv_scaleAt hp.1 hp.2 hx).symm

lemma analyticAt_between {x : ℝ} {y : WithTop ℝ} (hx : 0 ≤ x) (hxy : (x : WithTop ℝ) < y)
    (hb : 0 < q.1) (hl : 0 < q.2) :
    AnalyticAt ℝ (fun p : ℝ × ℝ => between (scaleAt p.1 p.2) p.1 x y) q := by
  induction y with
  | top => exact analyticAt_surv hx hb hl
  | coe y =>
    exact (analyticAt_surv hx hb hl).sub
      (analyticAt_surv (hx.trans (WithTop.coe_lt_coe.mp hxy).le) hb hl)

lemma analyticAt_log_between {x : ℝ} {y : WithTop ℝ} (hx : 0 ≤ x) (hxy : (x : WithTop ℝ) < y)
    (hb : 0 < q.1) (hl : 0 < q.2) :
    AnalyticAt ℝ (fun p : ℝ × ℝ => log (between (scaleAt p.1 p.2) p.1 x y)) q :=
  analyticAt_log (analyticAt_between hx hxy hb hl) (between_pos (scaleAt_pos hl) hb hx hxy)

lemma analyticAt_log_dens {x : ℝ} (hx : 0 < x) (hb : 0 < q.1) (hl : 0 < q.2) :
    AnalyticAt ℝ (fun p : ℝ × ℝ => log (dens (scaleAt p.1 p.2) p.1 x)) q := by
  have hp := analyticAt_power (q := q) hx.le hb
  have h : AnalyticAt ℝ
      (fun p : ℝ × ℝ => log p.2 + log (p.1 * x ^ p.1 / x) - x ^ p.1 * p.2) q := by
    refine ((analyticAt_log analyticAt_snd hl).add (analyticAt_log ?_ ?_)).sub (hp.mul analyticAt_snd)
    · refine ((analyticAt_fst.mul hp).mul (analyticAt_const (v := x⁻¹))).congr
        (Eventually.of_forall fun p => ?_)
      simp [div_eq_mul_inv]
    · positivity
  refine h.congr ?_
  filter_upwards [eventually_pos hb hl] with p hp
  exact (log_dens_scaleAt hp.1 hp.2 hx).symm

lemma analyticAt_row {row : Row} (h : row.Legal) (hb : 0 < q.1) (hl : 0 < q.2) :
    AnalyticAt ℝ (fun p : ℝ × ℝ => row.logLik (scaleAt p.1 p.2) p.1) q := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl0, h⟩ := h
  refine analyticAt_const.mul (AnalyticAt.sub ?_ ?_)
  · cases seen with
    | failedAt x => exact analyticAt_log_dens (lt_of_le_of_lt hl0 h.1) hb hl
    | running x => exact analyticAt_log_between (hl0.trans h.1) h.2 hb hl
    | failedBy x => exact analyticAt_log_between hl0 (WithTop.coe_lt_coe.mpr h.1) hb hl
    | failedBetween a b =>
      exact analyticAt_log_between (hl0.trans h.1) (WithTop.coe_lt_coe.mpr h.2.1) hb hl
  · refine analyticAt_log_between hl0 ?_ hb hl
    cases seen with
    | failedAt x => exact lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.1) h.2
    | running x => exact lt_of_le_of_lt (WithTop.coe_le_coe.mpr h.1) h.2
    | failedBy x => exact lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h.1) h.2
    | failedBetween a b =>
      exact lt_of_lt_of_le (WithTop.coe_lt_coe.mpr (lt_of_le_of_lt h.1 h.2.1)) h.2.2

lemma analyticAt_rateLik {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hb : 0 < q.1)
    (hl : 0 < q.2) : AnalyticAt ℝ (fun p : ℝ × ℝ => rateLik rows p.1 p.2) q := by
  induction rows with
  | nil => simpa [rateLik, logLik] using (analyticAt_const (v := (0:ℝ)))
  | cons row rows ih =>
    have h1 := analyticAt_row (h row List.mem_cons_self) hb hl
    have h2 := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    refine (h1.add h2).congr (Eventually.of_forall fun p => ?_)
    simp [rateLik, logLik]

end Analytic

/-- With legal rows, a curved one and a best scale at each shape, all that `Strip.lean` asks for. -/
lemma concave2_rateLik {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hc : ∃ row ∈ rows, row.Curved)
    (best : ∀ b, 0 < b → ∃ alpha, 0 < alpha ∧ ∀ a, 0 < a → logLik rows a b ≤ logLik rows alpha b) :
    Concave2 (rateLik rows) where
  analytic := fun b lam hb hl => analyticAt_rateLik (q := (b, lam)) h hb hl
  bends := by
    intro b lam hb hl
    obtain ⟨f', f'', hf⟩ := falls_sample h hb
    have e : deriv (rateLik rows b) =ᶠ[𝓝 lam] f' := by
      filter_upwards [Ioi_mem_nhds hl] with r hr
      exact (hf r hr).1.deriv
    rw [e.deriv_eq, (hf lam hl).2.1.deriv]
    exact (hf lam hl).2.2.2 hc
  best := by
    intro b hb
    obtain ⟨alpha, ha, hmax⟩ := best b hb
    refine ⟨alpha ^ (-b), rpow_pos_of_pos ha _, fun lam hl => ?_⟩
    unfold rateLik
    rw [scaleAt_rate ha hb]
    exact hmax _ (scaleAt_pos hl)

/-- A peak in the shape and the rate is a peak in the scale and the shape. -/
lemma isPeak_of_rate {rows : List Row} {b lam : ℝ}
    (h : IsPeakOf (fun q : ℝ × ℝ => rateLik rows q.1 q.2) (Ioi 0 ×ˢ Ioi 0) (b, lam)) :
    IsPeak rows (scaleAt b lam) b := by
  obtain ⟨⟨hb, hl⟩, hev⟩ := h
  simp only [mem_Ioi] at hb hl
  have ha := scaleAt_pos (beta := b) hl
  refine ⟨ha, hb, ?_⟩
  have ht : Tendsto (fun p : ℝ × ℝ => (p.2, p.1 ^ (-p.2))) (𝓝 (scaleAt b lam, b)) (𝓝 (b, lam)) := by
    have h1 : ContinuousAt (fun p : ℝ × ℝ => (p.2, p.1 ^ (-p.2))) (scaleAt b lam, b) :=
      continuousAt_snd.prodMk (continuousAt_fst.rpow continuousAt_snd.neg (Or.inl ha.ne'))
    have h2 := h1.tendsto
    simp only [rate_scaleAt hb hl] at h2
    exact h2
  filter_upwards [ht.eventually hev, eventually_pos (q := (scaleAt b lam, b)) ha hb]
    with p hp hpos hne
  have hr : 0 < p.1 ^ (-p.2) := rpow_pos_of_pos hpos.1 _
  have h1 := hp ⟨hpos.2, hr⟩ (fun he => hne ?_)
  · simpa only [rateLik, scaleAt_rate hpos.1 hpos.2] using h1
  · have e2 : p.2 = b := congrArg Prod.fst he
    have e1 : p.1 ^ (-p.2) = lam := congrArg Prod.snd he
    refine Prod.ext ?_ e2
    rw [← e1, ← e2, scaleAt_rate hpos.1 hpos.2]

/-- **A peak between two shapes.** Some Weibull `(alpha, beta)` is more likely than every one with the
shape `e₀` and every one with the shape `e₁`, and `e₀ < beta < e₁`. Then there is a peak with a shape
between `e₀` and `e₁`. -/
theorem exists_peak_between {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hc : ∃ row ∈ rows, row.Curved)
    (best : ∀ b, 0 < b → ∃ alpha, 0 < alpha ∧ ∀ a, 0 < a → logLik rows a b ≤ logLik rows alpha b)
    {e₀ e₁ alpha beta : ℝ} (h₀ : 0 < e₀) (hb₀ : e₀ < beta) (hb₁ : beta < e₁) (ha : 0 < alpha)
    (l₀ : ∀ a, 0 < a → logLik rows a e₀ < logLik rows alpha beta)
    (l₁ : ∀ a, 0 < a → logLik rows a e₁ < logLik rows alpha beta) :
    ∃ a b, IsPeak rows a b ∧ e₀ < b ∧ b < e₁ := by
  have hb := h₀.trans hb₀
  have e : rateLik rows beta (alpha ^ (-beta)) = logLik rows alpha beta := by
    rw [rateLik, scaleAt_rate ha hb]
  obtain ⟨b, hbI, lam, -, hp⟩ := (concave2_rateLik h hc best).exists_peak h₀ hb₀ hb₁
    (rpow_pos_of_pos ha (-beta))
    (fun lam hl => by rw [e]; exact l₀ _ (scaleAt_pos hl))
    (fun lam hl => by rw [e]; exact l₁ _ (scaleAt_pos hl))
  exact ⟨scaleAt b lam, b, isPeak_of_rate hp, hbI.1, hbI.2⟩

end Surpyval

#print axioms Surpyval.exists_peak_between
