import SurpyvalProofs.MeasureWindowPowerLaws
import SurpyvalProofs.MeasureWindowSquares

/-!
# Fitting a Weibull by its moments to ages seen through windows: one answer at most

Theorems 37 and 39 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`). Unit `i` of finitely many has the age `x i`, a weight `n i` above 0, and a
window `(a i, b i]` with `0 ≤ a i < x i ≤ b i`, where `b i = ⊤` is a window without an end (`AgesInWindows`). The density is that of the two-parameter Weibull (`dens α β`, from
`Definitions.lean`), and `E[X ^ k | a < X ≤ b]` is the integral of `x ^ k` times the density over the window, over the integral of the density (`meanPower`, and `chance_eq` for the
latter). The two equations say that the weighted sums of the ages and of their squares are those of these means: `MeanHolds` is the first, `Solves` both.

* `one_scale`: for each shape at most one scale has the first equation. The windows can be any.
* `shape_held` (Theorem 39): for a given shape `β` there is exactly one if some window has no end, or if the sum of the means of the power law `x ^ (β - 1)` is above the sum of the
  ages; and else none. The windows can be any.
* `shapes_upward`: if there is one for a shape, there is one for each higher shape. `shapes_open`: and for some lower shape. Which shapes these are is in
  `MeasureWindowMomentsAnswer.lean` (`shapes_exactly`).
* `squares_fall`: if of any two windows one starts no later and ends no later than the other (`InOrder`), then of two Weibulls with the first equation the one with the higher shape
  has the lower sum of the mean squares.
* `one_answer` (Theorem 37): so at most one Weibull has both.
* `exponential_is_likelihood`: for the Exponential the sum of the means less that of the ages is the slope in the rate of the log-likelihood of the ages given their windows. So the
  equation of the mean is the likelihood equation.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMoments

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMomentsLimits MeasureWindowPowerLaws

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The data and the equations -/

/-- Ages seen through windows: unit `i` failed at the age `x i` and was in the data only because it failed in its window `(a i, b i]`, with
`0 ≤ a i < x i ≤ b i ≤ ⊤`; `n i` is how many such units there are, or any weight above 0. -/
structure AgesInWindows (ι : Type*) where
  x : ι → ℝ
  n : ι → ℝ
  a : ι → ℝ
  b : ι → WithTop ℝ
  start : ∀ i, 0 ≤ a i
  after : ∀ i, a i < x i
  before : ∀ i, (x i : WithTop ℝ) ≤ b i
  weight : ∀ i, 0 < n i

variable {ι : Type*} [Fintype ι]

/-- The sum of the `k`th powers of the ages. -/
noncomputable def AgesInWindows.total (D : AgesInWindows ι) (k : ℕ) : ℝ := ∑ i, D.n i * D.x i ^ k

/-- The sum of the means of the `k`th power under the density `h`, each given the window of its unit. -/
noncomputable def AgesInWindows.under (D : AgesInWindows ι) (h : ℝ → ℝ) (k : ℕ) : ℝ := ∑ i, D.n i * meanPower h k (D.a i) (D.b i)

/-- The equation of the mean: `Σ x_i = Σ E[X | a_i < X ≤ b_i]` for the Weibull with the scale `α` and the shape `β`. -/
def AgesInWindows.MeanHolds (D : AgesInWindows ι) (α β : ℝ) : Prop := D.total 1 = D.under (dens α β) 1

/-- Both equations of the moments. -/
def AgesInWindows.Solves (D : AgesInWindows ι) (α β : ℝ) : Prop := D.MeanHolds α β ∧ D.total 2 = D.under (dens α β) 2

/-- The windows have an order in which their starts and their ends both rise, or stay. -/
def AgesInWindows.InOrder (D : AgesInWindows ι) : Prop := ∀ i j, (D.a i ≤ D.a j ∧ D.b i ≤ D.b j) ∨ (D.a j ≤ D.a i ∧ D.b j ≤ D.b i)

lemma AgesInWindows.lt (D : AgesInWindows ι) (i : ι) : (D.a i : WithTop ℝ) < D.b i := (WithTop.coe_lt_coe.mpr (D.after i)).trans_le (D.before i)

/-! ## The scale and the rate -/

lemma dens_rate {α β x : ℝ} (hα : 0 < α) (hx : 0 < x) : dens α β x = rate (α ^ (-β)) β x := by
  have e1 : (x / α) ^ β = α ^ (-β) * x ^ β := by rw [div_rpow hx.le hα.le, rpow_neg hα.le]; ring
  have e2 : β / α * (x / α) ^ (β - 1) = α ^ (-β) * β * x ^ (β - 1) := by
    rw [div_rpow hx.le hα.le, rpow_neg hα.le, rpow_sub_one hα.ne' β]
    have := (rpow_pos_of_pos hα β).ne'
    field_simp
  rw [dens, e1, e2, rate]

lemma meanPower_dens {α β a : ℝ} {b : WithTop ℝ} (hα : 0 < α) (h0 : 0 ≤ a) (k : ℕ) : meanPower (dens α β) k a b = meanPower (rate (α ^ (-β)) β) k a b := by
  rw [meanPower, meanPower, setIntegral_congr_fun (window_meas a b) fun x hx => dens_rate hα (h0.trans_lt hx.1),
    setIntegral_congr_fun (g := fun x => x ^ k * rate (α ^ (-β)) β x) (window_meas a b) fun x hx => by simp only; rw [dens_rate hα (h0.trans_lt hx.1)]]

/-- The chance of a window is the chance to have failed by its end less that by its start. -/
theorem chance_eq {α β a : ℝ} {b : WithTop ℝ} (hα : 0 < α) (hβ : 0 < β) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) :
    ∫ x in window a b, dens α β x = MeasureWindowSquares.weibullBy α β b - MeasureWindowSquares.weibull α β a := by
  have hc := rpow_pos_of_pos hα (-β)
  have t := (fits hc hβ h0 hl 0).parts
  simp only [pow_zero, one_mul, Nat.cast_zero, zero_mul, integral_zero, add_zero] at t
  have e : ∀ x : ℝ, 0 ≤ x → fail (α ^ (-β)) β x = MeasureWindowSquares.weibull α β x := fun x hx => by
    rw [fail_coe, MeasureWindowSquares.weibull, div_rpow hx hα.le, rpow_neg hα.le]; congr 3; ring
  rw [setIntegral_congr_fun (window_meas a b) fun x hx => dens_rate hα (h0.trans_lt hx.1), t, e a h0]
  induction b using WithTop.recTopCoe with
  | top => rfl
  | coe b => rw [e b (h0.trans (WithTop.coe_lt_coe.mp hl).le)]; rfl

lemma under_dens (D : AgesInWindows ι) {α β : ℝ} (hα : 0 < α) (k : ℕ) : D.under (dens α β) k = D.under (rate (α ^ (-β)) β) k :=
  Finset.sum_congr rfl fun i _ => by rw [meanPower_dens hα (D.start i)]

/-- Each rate is that of a scale. -/
lemma scale_of_rate {c β : ℝ} (hc : 0 < c) (hβ : 0 < β) : ∃ α, 0 < α ∧ α ^ (-β) = c :=
  ⟨c ^ (-(1 / β)), rpow_pos_of_pos hc _, by rw [← rpow_mul hc.le, show -(1 / β) * -β = 1 by field_simp, rpow_one]⟩

lemma rate_lt {α α' β : ℝ} (hα : 0 < α) (h : α < α') (hβ : 0 < β) : α' ^ (-β) < α ^ (-β) := rpow_lt_rpow_of_neg hα h (neg_lt_zero.mpr hβ)

section Sums

variable [Nonempty ι] (D : AgesInWindows ι) {c c' β β' : ℝ}

lemma under_falls (hc : 0 < c) (hcc : c < c') (hβ : 0 < β) {k : ℕ} (hk : 1 ≤ k) : D.under (rate c' β) k < D.under (rate c β) k :=
  Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => mul_lt_mul_of_pos_left (mean_rate hc hcc hβ (D.start i) (D.lt i) hk) (D.weight i)

lemma under_cont {σ : Type*} {l : Filter σ} [l.IsCountablyGenerated] {C B : σ → ℝ} (hc : 0 < c) (hβ : 0 < β) {k : ℕ} (hk : 1 ≤ k) (hC : Tendsto C l (𝓝 c))
    (hB : Tendsto B l (𝓝 β)) : Tendsto (fun s => D.under (rate (C s) (B s)) k) l (𝓝 (D.under (rate c β) k)) :=
  tendsto_finsetSum _ fun i _ => (mean_cont hc hβ (D.start i) (D.lt i) hk hC hB).const_mul _

/-- At some rate the mean is below that of the ages. -/
lemma some_below (hβ : 0 < β) : ∃ c, 0 < c ∧ D.under (rate c β) 1 < D.total 1 := by
  have t : Tendsto (fun c => D.under (rate c β) 1) atTop (𝓝 (∑ i, D.n i * D.a i ^ 1)) :=
    tendsto_finsetSum _ fun i _ => (mean_fast hβ (D.start i) (D.lt i) le_rfl).const_mul _
  have l : ∑ i, D.n i * D.a i ^ 1 < D.total 1 :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => mul_lt_mul_of_pos_left (by simpa using D.after i) (D.weight i)
  obtain ⟨c, h1, h2⟩ := ((t.eventually (gt_mem_nhds l)).and (eventually_gt_atTop 0)).exists
  exact ⟨c, h2, h1⟩

/-- Between a rate with a mean that is too high and one with a mean that is too low lies one that fits. -/
lemma rate_between {cl ch : ℝ} (hl : 0 < cl) (hlh : cl ≤ ch) (hβ : 0 < β) (h1 : D.under (rate ch β) 1 ≤ D.total 1) (h2 : D.total 1 ≤ D.under (rate cl β) 1) :
    ∃ c, cl ≤ c ∧ c ≤ ch ∧ D.under (rate c β) 1 = D.total 1 := by
  have cont : ContinuousOn (fun c => D.under (rate c β) 1) (Icc cl ch) := fun c hc =>
    (under_cont D (hl.trans_le hc.1) hβ le_rfl tendsto_id tendsto_const_nhds).mono_left nhdsWithin_le_nhds
  obtain ⟨c, hc, e⟩ := intermediate_value_Icc' hlh cont ⟨h1, h2⟩
  exact ⟨c, hc.1, hc.2, e⟩

/-- A rate with a mean above that of the ages gives one that fits, and it is higher. -/
lemma rate_of_above (hc : 0 < c) (hβ : 0 < β) (h : D.total 1 < D.under (rate c β) 1) : ∃ c', c < c' ∧ D.under (rate c' β) 1 = D.total 1 := by
  obtain ⟨d, hd, hd'⟩ := some_below D hβ
  have hcd : c < d := by
    by_contra k
    rcases (not_lt.mp k).eq_or_lt with e | l
    · rw [e] at hd'; exact lt_asymm h hd'
    · exact lt_asymm h ((under_falls D hd l hβ le_rfl).trans hd')
  obtain ⟨c', h1, _, e⟩ := rate_between D hc hcd.le hβ hd'.le h.le
  refine ⟨c', lt_of_le_of_ne h1 fun q => ?_, e⟩
  rw [← q] at e; exact h.ne' e

/-- **The equation of the mean for a given shape**, by the rate. -/
theorem rate_iff (hβ : 0 < β) : (∃ c, 0 < c ∧ D.under (rate c β) 1 = D.total 1) ↔ (∃ i, D.b i = ⊤) ∨ D.total 1 < D.under (fun x => x ^ (β - 1)) 1 := by
  by_cases ht : ∃ i, D.b i = ⊤
  · refine ⟨fun _ => Or.inl ht, fun _ => ?_⟩
    obtain ⟨i, hi⟩ := ht
    obtain ⟨c, h1, h2⟩ := ((mean_slow_top hβ (D.start i) le_rfl (D.total 1 / D.n i)).and self_mem_nhdsWithin).exists
    have h2 : 0 < c := h2
    have pos : ∀ j, 0 ≤ D.n j * meanPower (rate c β) 1 (D.a j) (D.b j) := fun j => by
      refine mul_nonneg (D.weight j).le (div_nonneg ?_ ?_)
      · exact setIntegral_nonneg (window_meas _ _) fun x hx => mul_nonneg (pow_nonneg ((D.start j).trans hx.1.le) 1) (rate_pos h2 hβ ((D.start j).trans_lt hx.1)).le
      · exact setIntegral_nonneg (window_meas _ _) fun x hx => (rate_pos h2 hβ ((D.start j).trans_lt hx.1)).le
    obtain ⟨c', h3, h4⟩ := rate_of_above D h2 hβ (lt_of_lt_of_le (by rw [div_lt_iff₀' (D.weight i), ← hi] at h1; exact h1)
      (Finset.single_le_sum (fun j _ => pos j) (Finset.mem_univ i)))
    exact ⟨c', h2.trans h3, h4⟩
  · have t : Tendsto (fun c => D.under (rate c β) 1) (𝓝[>] 0) (𝓝 (D.under (fun x => x ^ (β - 1)) 1)) := by
      refine tendsto_finsetSum _ fun i _ => Tendsto.const_mul _ ?_
      have hl := D.lt i
      obtain ⟨b, hb⟩ := WithTop.ne_top_iff_exists.mp fun q => ht ⟨i, q⟩
      rw [← hb] at hl ⊢
      exact mean_slow hβ (D.start i) (WithTop.coe_lt_coe.mp hl) le_rfl
    constructor
    · rintro ⟨c, hc, e⟩
      right
      have h1 := under_falls D (half_pos hc) (half_lt_self hc) hβ le_rfl
      rw [e] at h1
      refine h1.trans_le (ge_of_tendsto t ?_)
      filter_upwards [Ioo_mem_nhdsGT (half_pos hc)] with d hd
      exact (under_falls D hd.1 hd.2 hβ le_rfl).le
    · intro h
      obtain ⟨c, h1, h2⟩ := ((t.eventually (lt_mem_nhds (h.resolve_left ht))).and self_mem_nhdsWithin).exists
      have h2 : 0 < c := h2
      obtain ⟨c', h3, h4⟩ := rate_of_above D h2 hβ h1
      exact ⟨c', h2.trans h3, h4⟩

end Sums

/-! ## Theorem 39: the shape is held -/

section Main

variable [Nonempty ι] (D : AgesInWindows ι) {α α' β β' : ℝ}

/-- **Theorem 37, the scale**: for each shape at most one scale has the equation of the mean. The windows can be any. -/
theorem one_scale (hα : 0 < α) (hα' : 0 < α') (hβ : 0 < β) (h : D.MeanHolds α β) (h' : D.MeanHolds α' β) : α = α' := by
  rw [AgesInWindows.MeanHolds, under_dens D hα] at h
  rw [AgesInWindows.MeanHolds, under_dens D hα'] at h'
  rcases lt_trichotomy α α' with l | l | l
  · exact absurd (h.symm.trans h') (under_falls D (rpow_pos_of_pos hα' _) (rate_lt hα l hβ) hβ le_rfl).ne
  · exact l
  · exact absurd (h'.symm.trans h) (under_falls D (rpow_pos_of_pos hα _) (rate_lt hα' l hβ) hβ le_rfl).ne

lemma holds_iff_rate (hβ : 0 < β) : (∃ α, 0 < α ∧ D.MeanHolds α β) ↔ ∃ c, 0 < c ∧ D.under (rate c β) 1 = D.total 1 := by
  constructor
  · rintro ⟨α, hα, h⟩
    exact ⟨α ^ (-β), rpow_pos_of_pos hα _, by rw [← under_dens D hα]; exact h.symm⟩
  · rintro ⟨c, hc, h⟩
    obtain ⟨α, hα, e⟩ := scale_of_rate hc hβ
    exact ⟨α, hα, by rw [AgesInWindows.MeanHolds, under_dens D hα, e, h]⟩

/-- **Theorem 39**: with the shape held at `β` (1 for the Exponential, 2 for the Rayleigh) the equation of the mean has exactly one solution if some window has no end, or if
the power law with the density `x ^ (β - 1)` in each window has a mean above that of the ages; and else it has none. -/
theorem shape_held (hβ : 0 < β) :
    ((∃! α, 0 < α ∧ D.MeanHolds α β) ↔ (∃ i, D.b i = ⊤) ∨ D.total 1 < D.under (fun x => x ^ (β - 1)) 1) ∧
      ((∃ α, 0 < α ∧ D.MeanHolds α β) ↔ (∃ i, D.b i = ⊤) ∨ D.total 1 < D.under (fun x => x ^ (β - 1)) 1) := by
  have h := (holds_iff_rate D hβ).trans (rate_iff D hβ)
  refine ⟨⟨fun ⟨α, hα, _⟩ => h.mp ⟨α, hα⟩, fun k => ?_⟩, h⟩
  obtain ⟨α, hα, e⟩ := h.mpr k
  exact ⟨α, ⟨hα, e⟩, fun α' ⟨h1, h2⟩ => one_scale D h1 hα hβ h2 e⟩

/-! ## Theorem 37 -/

/-- **Theorem 37, the shapes**: if some scale has the equation of the mean for the shape `β`, then so it is for every higher shape. The windows can be any. -/
theorem shapes_upward (hβ : 0 < β) (hββ : β ≤ β') (h : ∃ α, 0 < α ∧ D.MeanHolds α β) : ∃ α, 0 < α ∧ D.MeanHolds α β' := by
  rcases hββ.eq_or_lt with rfl | hββ
  · exact h
  rw [holds_iff_rate D hβ, rate_iff D hβ] at h
  rw [holds_iff_rate D (hβ.trans hββ), rate_iff D (hβ.trans hββ)]
  by_cases ht : ∃ i, D.b i = ⊤
  · exact Or.inl ht
  · refine Or.inr ((h.resolve_left ht).trans_le (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (D.weight i).le))
    exact (power_mean_rises le_rfl (D.start i) (D.lt i) (Or.inr hβ) hββ fun q => absurd ⟨i, q⟩ ht).le

/-- The shapes for which there is a scale have no lowest one. -/
theorem shapes_open (hβ : 0 < β) (h : ∃ α, 0 < α ∧ D.MeanHolds α β) : ∃ β', 0 < β' ∧ β' < β ∧ ∃ α, 0 < α ∧ D.MeanHolds α β' := by
  obtain ⟨c, hc, e⟩ := (holds_iff_rate D hβ).mp h
  have k := under_falls D (half_pos hc) (half_lt_self hc) hβ le_rfl
  rw [e] at k
  have t : Tendsto (fun β => D.under (rate (c / 2) β) 1) (𝓝[<] β) (𝓝 (D.under (rate (c / 2) β) 1)) :=
    under_cont D (half_pos hc) hβ le_rfl tendsto_const_nhds (tendsto_id.mono_left nhdsWithin_le_nhds)
  obtain ⟨β', h1, h2⟩ := ((t.eventually (lt_mem_nhds k)).and (Ioo_mem_nhdsLT hβ)).exists
  obtain ⟨c', h3, h4⟩ := rate_of_above D (half_pos hc) h2.1 h1
  exact ⟨β', h2.1, h2.2, (holds_iff_rate D h2.1).mpr ⟨c', (half_pos hc).trans h3, h4⟩⟩

lemma square_falls (ho : D.InOrder) {c c' : ℝ} (hc : 0 < c) (hc' : 0 < c') (hβ : 0 < β) (hββ : β < β') (h : D.under (rate c β) 1 = D.total 1)
    (h' : D.under (rate c' β') 1 = D.total 1) : D.under (rate c' β') 2 < D.under (rate c β) 2 := by
  obtain ⟨M, hM, H⟩ := turns_shape hc hc' hβ hββ
  have hβ' := hβ.trans hββ
  exact sum_square_lt hM.le H D.weight ho (fun i k _ => fits hc hβ (D.start i) (D.lt i) k) (fun i k _ => fits hc' hβ' (D.start i) (D.lt i) k)
    (fun i => fail_lt hc hβ (D.start i) (D.lt i)) (fun i => fail_lt hc' hβ' (D.start i) (D.lt i)) (h.trans h'.symm)

/-- **Theorem 37, the mean squares**: if the windows have an order, then of two Weibulls with the mean of the ages the one with the higher shape has the lower mean of the squares. -/
theorem squares_fall (ho : D.InOrder) (hα : 0 < α) (hα' : 0 < α') (hβ : 0 < β) (hββ : β < β') (h : D.MeanHolds α β) (h' : D.MeanHolds α' β') :
    D.under (dens α' β') 2 < D.under (dens α β) 2 := by
  rw [AgesInWindows.MeanHolds, under_dens D hα] at h
  rw [AgesInWindows.MeanHolds, under_dens D hα'] at h'
  rw [under_dens D hα, under_dens D hα']
  exact square_falls D ho (rpow_pos_of_pos hα _) (rpow_pos_of_pos hα' _) hβ hββ h.symm h'.symm

/-- **Theorem 37**: if the windows have an order, at most one Weibull solves both equations. -/
theorem one_answer (ho : D.InOrder) (hα : 0 < α) (hα' : 0 < α') (hβ : 0 < β) (hβ' : 0 < β') (h : D.Solves α β) (h' : D.Solves α' β') : α = α' ∧ β = β' := by
  rcases lt_trichotomy β β' with l | l | l
  · exact absurd (h'.2.symm.trans h.2) (squares_fall D ho hα hα' hβ l h.1 h'.1).ne
  · subst l; exact ⟨one_scale D hα hα' hβ h.1 h'.1, rfl⟩
  · exact absurd (h.2.symm.trans h'.2) (squares_fall D ho hα' hα hβ' l h'.1 h.1).ne

end Main

/-! ## The Exponential: the equation of the mean is that of the likelihood -/

/-- The log-likelihood of the ages given their windows, for the Exponential with the rate `r` (the Weibull with the scale `1 / r` and the shape 1). -/
noncomputable def AgesInWindows.logLik (D : AgesInWindows ι) (r : ℝ) : ℝ := ∑ i, D.n i * log (dens (1 / r) 1 (D.x i) / ∫ y in window (D.a i) (D.b i), dens (1 / r) 1 y)

lemma expo_rate {r x : ℝ} (hr : 0 < r) (hx : 0 < x) : dens (1 / r) 1 x = rate r 1 x := by
  rw [dens_rate (by positivity) hx, one_div, ← rpow_neg_one r, ← rpow_mul hr.le]; norm_num

lemma expo_mean {r a : ℝ} {b : WithTop ℝ} (hr : 0 < r) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) :
    ∫ x in window a b, dens (1 / r) 1 x = fail r 1 b - fail r 1 a ∧ meanPower (dens (1 / r) 1) 1 a b = meanPower (rate r 1) 1 a b := by
  have t := (fits hr one_pos h0 hl 0).parts
  simp only [pow_zero, one_mul, Nat.cast_zero, zero_mul, integral_zero, add_zero] at t
  have e := setIntegral_congr_fun (μ := volume) (window_meas a b) fun x (hx : x ∈ window a b) => expo_rate hr (h0.trans_lt hx.1)
  have e' := setIntegral_congr_fun (μ := volume) (f := fun x => x ^ 1 * dens (1 / r) 1 x) (g := fun x => x ^ 1 * rate r 1 x) (window_meas a b)
    fun x (hx : x ∈ window a b) => by simp only; rw [expo_rate hr (h0.trans_lt hx.1)]
  exact ⟨e.trans t, by rw [meanPower, meanPower, e, e']⟩

/-- One unit's part of the slope of the log-likelihood: the mean given the window less the age. -/
lemma expo_slope {r a x : ℝ} {b : WithTop ℝ} (hr : 0 < r) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (hx : 0 < x) :
    HasDerivAt (fun r => log (dens (1 / r) 1 x / ∫ y in window a b, dens (1 / r) 1 y)) (meanPower (dens (1 / r) 1) 1 a b - x) r := by
  have near : ∀ᶠ s in 𝓝 r, 0 < s := lt_mem_nhds hr
  have P : ∀ s, 0 < s → 0 < fail s 1 b - fail s 1 a := fun s hs => sub_pos.mpr (fail_lt hs one_pos h0 hl)
  have dr : ∀ y, HasDerivAt (fun s : ℝ => exp (-(s * y))) (-y * exp (-(r * y))) r := fun y => by
    exact (((hasDerivAt_id r).mul_const y).fun_neg.exp).congr_deriv (by simp; ring)
  have core : ∀ {g' : ℝ}, HasDerivAt (fun s => fail s 1 b - fail s 1 a) g' r →
      HasDerivAt (fun r => log (dens (1 / r) 1 x / ∫ y in window a b, dens (1 / r) 1 y)) (1 / r - x - g' / (fail r 1 b - fail r 1 a)) r := fun {g'} hg => by
    have d := (((hasDerivAt_log hr.ne').sub ((hasDerivAt_id r).mul_const x)).sub (hg.log (P r hr).ne')).congr_deriv (show _ = 1 / r - x - g' / (fail r 1 b - fail r 1 a) by
      simp)
    refine d.congr_of_eventuallyEq ?_
    filter_upwards [near] with s hs
    rw [(expo_mean hs h0 hl).1, expo_rate hs hx, log_div (rate_pos hs one_pos hx).ne' (P s hs).ne']
    simp only [rate, rpow_one, sub_self, rpow_zero, mul_one, Pi.sub_apply, id]
    rw [log_mul hs.ne' (exp_pos _).ne', log_exp]; ring
  have t := (fits hr one_pos h0 hl 0).parts
  have t1 := (fits hr one_pos h0 hl 1).parts
  simp only [pow_zero, one_mul, Nat.cast_zero, zero_mul, integral_zero, add_zero] at t
  simp only [pow_one, Nat.cast_one, Nat.sub_self, pow_zero, one_mul] at t1
  have i0 : IntegrableOn (rate r 1) (window a b) := by simpa using (fits hr one_pos h0 hl 0).dens
  have hp := (P r hr).ne'
  rw [(expo_mean hr h0 hl).2]
  induction b using WithTop.recTopCoe with
  | top =>
    have e : ∫ y in window a ⊤, (fail r 1 ⊤ - fail r 1 y) = 1 / r * (fail r 1 ⊤ - fail r 1 a) := by
      rw [← t, ← integral_const_mul]
      refine integral_congr_ae (Eventually.of_forall fun y => ?_)
      simp only [fail_top, fail_coe, rate, rpow_one, sub_self, rpow_zero, mul_one, sub_sub_cancel]; field_simp
    have g : HasDerivAt (fun s => fail s 1 ⊤ - fail s 1 a) (-a * exp (-(r * a))) r := by
      simp only [fail_top, fail_coe, rpow_one, sub_sub_cancel]; exact dr a
    refine (core g).congr_deriv ?_
    simp only [meanPower, pow_one]
    rw [t, t1, e]
    have e1 : fail r 1 ⊤ - fail r 1 a = exp (-(r * a)) := by rw [fail_top, fail_coe, rpow_one, sub_sub_cancel]
    rw [e1]
    have := (exp_pos (-(r * a))).ne'
    field_simp; ring
  | coe b =>
    have hl' := WithTop.coe_lt_coe.mp hl
    have e : ∫ y in window a (b : WithTop ℝ), (fail r 1 b - fail r 1 y) = 1 / r * (fail r 1 b - fail r 1 a) - exp (-(r * b)) * (b - a) := by
      rw [← t, ← integral_const_mul]
      have : ∫ y in window a (b : WithTop ℝ), exp (-(r * b)) = exp (-(r * b)) * (b - a) := by
        rw [window_coe, setIntegral_const, Measure.real, Real.volume_Ioc, ENNReal.toReal_ofReal (sub_pos.mpr hl').le, smul_eq_mul, mul_comm]
      rw [← this, ← integral_sub (i0.const_mul _) (by rw [window_coe]; exact integrableOn_const (by simp))]
      refine integral_congr_ae (Eventually.of_forall fun y => ?_)
      simp only [fail_coe, rate, rpow_one, sub_self, rpow_zero, mul_one]; field_simp; ring
    have g : HasDerivAt (fun s => fail s 1 b - fail s 1 a) (-a * exp (-(r * a)) - -b * exp (-(r * b))) r := by
      simp only [fail_coe, rpow_one, sub_sub_sub_cancel_left]; exact (dr a).sub (dr b)
    refine (core g).congr_deriv ?_
    simp only [meanPower, pow_one]
    rw [t, t1, e]
    have e1 : exp (-(r * a)) = (fail r 1 b - fail r 1 a) + exp (-(r * b)) := by simp only [fail_coe, rpow_one]; ring
    rw [e1]
    field_simp; ring

/-- **The Exponential**: the slope in the rate of the log-likelihood of the ages given their windows is the sum of the means less that of the ages. So it is 0 at a rate
exactly when the equation of the mean holds there. -/
theorem exponential_is_likelihood (D : AgesInWindows ι) {r : ℝ} (hr : 0 < r) :
    HasDerivAt D.logLik (D.under (dens (1 / r) 1) 1 - D.total 1) r ∧ (deriv D.logLik r = 0 ↔ D.MeanHolds (1 / r) 1) := by
  have d : HasDerivAt D.logLik (D.under (dens (1 / r) 1) 1 - D.total 1) r := by
    have := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (expo_slope hr (D.start i) (D.lt i) ((D.start i).trans_lt (D.after i))).const_mul (D.n i)
    refine this.congr_deriv ?_
    rw [AgesInWindows.under, AgesInWindows.total, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [pow_one]; ring
  refine ⟨d, ?_⟩
  rw [d.deriv, AgesInWindows.MeanHolds, sub_eq_zero, eq_comm]

end Surpyval.MeasureWindowMoments

#print axioms Surpyval.MeasureWindowMoments.one_scale
#print axioms Surpyval.MeasureWindowMoments.shape_held
#print axioms Surpyval.MeasureWindowMoments.shapes_upward
#print axioms Surpyval.MeasureWindowMoments.shapes_open
#print axioms Surpyval.MeasureWindowMoments.squares_fall
#print axioms Surpyval.MeasureWindowMoments.one_answer
#print axioms Surpyval.MeasureWindowMoments.exponential_is_likelihood
