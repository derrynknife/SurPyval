import SurpyvalProofs.GammaBetaGompertzInvGaussCeiling
import SurpyvalProofs.GeneralAnalytic

/-!
# The InverseGaussian with a parameter held

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 6, any rows without truncation, and the last case of Theorem 7a.

* `invgauss_scale_held_iff`: (i), `λ` held: a best `μ` exactly when some row has `l_i > 0` and `rise(√λ) > 0`. `invgauss_scale_held_one`: there is one at most.
* `invgauss_mean_held`, `invgauss_mean_held_none`: (ii), `μ` held.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzInvGaussHeld

open GammaDirectLaw GammaBetaGompertzPassage GammaBetaGompertzPassageRange GammaBetaGompertzInvGauss GammaBetaGompertzInvGaussEdge GammaBetaGompertzInvGaussExists GammaBetaGompertzInvGaussBest GammaBetaGompertzInvGaussCeiling DirectSpacingsLaw DirectSpacingsFit

variable {v h x : ℝ} {rows : List Row}

/-! ## In the drift the log-likelihood is analytic -/

lemma S_analytic : AnalyticOnNhd ℝ normal.S univ := by
  refine GeneralAnalytic.analytic_of_slope (g := fun z => -(Complex.exp (-(1 / 2) * z ^ 2) / (√(2 * π) : ℝ))) (by fun_prop) fun w => ?_
  refine (hasDerivAt_S w).congr_deriv ?_
  have : -(Complex.exp (-(1 / 2) * (w : ℂ) ^ 2) / ((√(2 * π) : ℝ) : ℂ)) = ((-(exp (-(1 / 2) * w ^ 2) / √(2 * π)) : ℝ) : ℂ) := by push_cast; rfl
  rw [this, Complex.ofReal_re, phi_form]

lemma cum_analytic (e : WithTop ℝ) (h : ℝ) : AnalyticOnNhd ℝ (fun v => cum e v h) univ := by
  induction e with
  | top => exact analyticOnNhd_const
  | coe x =>
    rcases le_or_gt x 0 with hx | hx
    · have : (fun v => cum (x : WithTop ℝ) v h) = fun _ => 0 := funext fun v => ite_eq_left hx
      rw [this]; exact analyticOnNhd_const
    · have : (fun v => cum (x : WithTop ℝ) v h) = fun v => normal.S ((h - v * x) / √x) + exp (2 * v * h) * normal.S ((h + v * x) / √x) := funext fun v => cum_age hx v h
      rw [this]
      intro v _
      have a1 : AnalyticAt ℝ (fun v => normal.S ((h - v * x) / √x)) v := (S_analytic _ (mem_univ _)).comp (f := fun v => (h - v * x) / √x) (by fun_prop)
      have a2 : AnalyticAt ℝ (fun v => normal.S ((h + v * x) / √x)) v := (S_analytic _ (mem_univ _)).comp (f := fun v => (h + v * x) / √x) (by fun_prop)
      exact a1.add ((by fun_prop : AnalyticAt ℝ (fun v => exp (2 * v * h)) v).mul a2)

lemma part_analytic {row : Row} (hr : row.Plain) (hh : 0 < h) : AnalyticOnNhd ℝ (fun v => part row v h) univ := by
  by_cases hx : ∃ x, row.seen = .failedAt x
  · obtain ⟨x, e⟩ := hx
    have x0 : 0 < x := by obtain ⟨⟨-, h0, hl⟩, -, -⟩ := hr; rw [e] at hl; exact h0.trans_lt hl.1
    have : (fun v => part row v h) = fun v => log h - (h - v * x) ^ 2 / (2 * x) - (log (x * √x) + log (√(2 * π))) := funext fun v => by
      unfold part; rw [e]; exact exact_form hh x0
    rw [this]; intro v _; fun_prop
  · push Not at hx
    obtain ⟨h1, h2, -, -⟩ := ends_of hr hx
    have : (fun v => part row v h) = fun v => log (cum (highEnd row) v h - cum (lowEnd row) v h) := funext fun v => part_range hx v h
    rw [this]
    intro v hv
    exact ((cum_analytic _ h v hv).sub (cum_analytic _ h v hv)).log (sub_pos.2 (cum_range hh h1 h2).2.1)

lemma lik_analytic (hr : ∀ row ∈ rows, row.Plain) (hh : 0 < h) : AnalyticOnNhd ℝ (fun v => pasLik rows v h) univ := by
  unfold pasLik
  induction rows with
  | nil => simpa using analyticOnNhd_const
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (analyticOnNhd_const.mul (part_analytic (hr row (by simp)) hh)).add (ih fun q hq => hr q (by simp [hq]))

/-- With a unit that outlived an age, a high drift makes the rows as unlikely as wanted. -/
lemma drift_falls (hr : ∀ row ∈ rows, row.Plain) {A : Row} (hA : A ∈ rows) (p0 : 0 < lowEnd A) (hh : 0 < h) : Tendsto (fun v => pasLik rows v h) atTop atBot := by
  obtain ⟨C, hC⟩ := part_off (hr A hA)
  obtain ⟨C', N, -, -, hb⟩ := sum_apart hr hA
  have nA := (hr A hA).1.1
  have T : Tendsto (fun v : ℝ => (v * lowEnd A - h) ^ 2) atTop atTop := (tendsto_pow_atTop two_ne_zero).comp (tendsto_atTop_add_const_right _ (-h) (tendsto_id.atTop_mul_const p0))
  have k : Tendsto (fun v : ℝ => A.n * (C + h - (h - v * lowEnd A) ^ 2 / (2 * lowEnd A)) + (C' + N * h)) atTop atBot := by
    refine tendsto_atBot_add_const_right _ _ (Tendsto.const_mul_atBot nA (tendsto_atBot_add_const_left _ (C + h) (tendsto_neg_atTop_atBot.comp ?_)))
    exact (T.congr fun v => by ring).atTop_div_const (by positivity)
  refine tendsto_atBot_mono' _ ?_ k
  filter_upwards [eventually_ge_atTop (h / lowEnd A), eventually_ge_atTop 0] with v h1 h2
  rw [div_le_iff₀ p0] at h1
  have := mul_le_mul_of_nonneg_left ((hC v h h2 hh).2 p0 h1) nA.le
  linarith [hb v h hh]

/-- With units found failed alone, a high drift makes them as sure as wanted. -/
lemma drift_sure (hr : ∀ row ∈ rows, row.Plain) (hz : ∀ row ∈ rows, ¬0 < lowEnd row) (hh : 0 < h) : Tendsto (fun v => pasLik rows v h) atTop (𝓝 0) := by
  unfold pasLik
  induction rows with
  | nil => simpa using tendsto_const_nhds
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons]
    have hp := hr row (by simp)
    have z := hz row (by simp)
    have one : Tendsto (fun v => part row v h) atTop (𝓝 0) := by
      have hx : ∀ x, row.seen ≠ .failedAt x := fun x e => z (by
        have : lowEnd row = x := by unfold lowEnd; rw [e]
        rw [this]; obtain ⟨⟨-, h0, hl⟩, -, -⟩ := hp; rw [e] at hl; exact h0.trans_lt hl.1)
      obtain ⟨h1, h2, -, h4⟩ := ends_of hp hx
      have e0 : lowEnd row = 0 := le_antisymm (not_lt.1 z) h1
      have form : ∀ v, part row v h = log (cum (highEnd row) v h) := fun v => by rw [part_range hx, e0, cum_zero, sub_zero]
      simp only [form]
      rw [e0] at h2
      generalize highEnd row = e at h2
      induction e with
      | top => simp only [cum_top, log_one]; exact tendsto_const_nhds
      | coe q =>
        have q0 : 0 < q := WithTop.coe_lt_coe.1 h2
        have T : Tendsto (fun v : ℝ => (v * q - h) ^ 2) atTop atTop := (tendsto_pow_atTop two_ne_zero).comp (tendsto_atTop_add_const_right _ (-h) (tendsto_id.atTop_mul_const q0))
        have k : Tendsto (fun v : ℝ => 1 - exp (-((h - v * q) ^ 2 / (2 * q)))) atTop (𝓝 1) := by
          have := (tendsto_exp_neg_atTop_nhds_zero.comp ((T.congr fun v => (by ring : (v * q - h) ^ 2 = (h - v * q) ^ 2)).atTop_div_const (by positivity : 0 < 2 * q))).const_sub 1
          rw [sub_zero] at this; exact this
        have : Tendsto (fun v => cum (q : WithTop ℝ) v h) atTop (𝓝 1) := by
          simp only [cum_age q0]
          refine tendsto_of_tendsto_of_tendsto_of_le_of_le' k tendsto_const_nhds ?_ (Eventually.of_forall fun v => (pas_below hh q0).le)
          filter_upwards [eventually_ge_atTop (h / q), eventually_ge_atTop 0] with v h1 h2
          rw [div_le_iff₀ q0] at h1
          linarith [(gathers h2 hh q0).2 h1]
        simpa using this.log one_ne_zero
    simpa using (one.const_mul row.n).add (ih (fun q hq => hr q (by simp [hq])) fun q hq => hz q (by simp [hq]))

/-- In terms of the drift: a best `μ` at the scale `λ = h²`. -/
lemma mean_drift (hr : ∀ row ∈ rows, row.Plain) {lam : ℝ} (hl : 0 < lam) : (∃ mu, 0 < mu ∧ ∀ mu', 0 < mu' → igLogLik rows mu' lam ≤ igLogLik rows mu lam) ↔ ∃ v, 0 < v ∧ ∀ v', 0 < v' → pasLik rows v' (√lam) ≤ pasLik rows v (√lam) := by
  have hh := sqrt_pos.2 hl
  have back : ∀ mu, 0 < mu → igLogLik rows mu lam = pasLik rows (√lam / mu) (√lam) := fun mu hm => by
    have := ig_lik hr (div_pos hh hm) hh
    rwa [div_div_cancel₀ hh.ne', sq_sqrt hl.le] at this
  constructor
  · rintro ⟨mu, hm, best⟩
    refine ⟨√lam / mu, div_pos hh hm, fun v' hv => ?_⟩
    have := best (√lam / v') (div_pos hh hv)
    rwa [back _ (div_pos hh hv), back mu hm, div_div_cancel₀ hh.ne'] at this
  · rintro ⟨v, hv, best⟩
    refine ⟨√lam / v, div_pos hh hv, fun mu' hm => ?_⟩
    rw [back _ (div_pos hh hv), back mu' hm, div_div_cancel₀ hh.ne']
    exact best _ (div_pos hh hm)

/-- **Theorem 6 (i)** of gamma_beta_gompertz.rst. An InverseGaussian with `λ` held, any rows without truncation, one at least. There is a best `μ` exactly when some row has `l_i > 0` and `rise(√λ) > 0`. -/
theorem invgauss_scale_held_iff (hr : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) {lam : ℝ} (hl : 0 < lam) :
    (∃ mu, 0 < mu ∧ ∀ mu', 0 < mu' → igLogLik rows mu' lam ≤ igLogLik rows mu lam) ↔ (∃ row ∈ rows, 0 < lowEnd row) ∧ 0 < rise rows (√lam) := by
  rw [mean_drift hr hl]
  have hh := sqrt_pos.2 hl
  set h := √lam
  have conc := lik_drift hr hh
  have an := lik_analytic hr hh
  have cont : Continuous fun v => pasLik rows v h := continuous_iff_continuousAt.2 fun v => (an v (mem_univ v)).continuousAt
  have slope : HasDerivAt (fun v => pasLik rows v h) (h * rise rows h) 0 := by
    obtain ⟨W, hW⟩ := lik_from_edge hr hh
    have := hW 1 0
    simpa using this
  constructor
  · rintro ⟨v, hv, best⟩
    have low : ∃ row ∈ rows, 0 < lowEnd row := by
      by_contra hz
      push Not at hz
      have b := (below_zero hr (fun row hq => not_lt.2 (hz row hq)) hh (v := v)).2 ne
      obtain ⟨w, hw, hw0⟩ := (((drift_sure hr (fun row hq => not_lt.2 (hz row hq)) hh).eventually (lt_mem_nhds b)).and (eventually_gt_atTop 0)).exists
      exact absurd (best w hw0) (not_le.2 hw)
    refine ⟨low, ?_⟩
    obtain ⟨A, hA, p0⟩ := low
    by_contra hn
    -- the log-likelihood does not rise from 0 on
    have m : h * rise rows h ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hh.le (not_lt.1 hn)
    have top0 : ∀ w, 0 ≤ w → pasLik rows w h ≤ pasLik rows 0 h := fun w hw => by
      have e : HasDerivAt (fun t : ℝ => pasLik rows (0 + t • (w - 0)) h) (h * rise rows h * w) 0 := by
        have l : HasDerivAt (fun t : ℝ => 0 + t • (w - 0)) w 0 := by simpa using (hasDerivAt_id (0 : ℝ)).smul_const w
        have s : HasDerivAt (fun v => pasLik rows v h) (h * rise rows h) ((fun t : ℝ => 0 + t • (w - 0)) 0) := by simpa using slope
        exact s.comp (0 : ℝ) l
      have := GeneralBest.le_tangent conc (mem_Ici.2 le_rfl) (mem_Ici.2 hw) e
      nlinarith
    have v0 : pasLik rows 0 h ≤ pasLik rows v h := by
      have t : Tendsto (fun w => pasLik rows w h) (𝓝[>] 0) (𝓝 (pasLik rows 0 h)) := (cont.tendsto 0).mono_left nhdsWithin_le_nhds
      exact le_of_tendsto t (by filter_upwards [self_mem_nhdsWithin] with w hw using best w hw)
    -- so it is level from 0 to `v`
    have half : ∀ z, 0 < z → pasLik rows z h ≤ pasLik rows (v / 2) h := fun z hz => by
      have := conc.min_le_of_mem_segment (mem_Ici.2 le_rfl) (mem_Ici.2 hv.le) (z := v / 2) (by rw [segment_eq_Icc hv.le]; constructor <;> linarith)
      have q := best z hz
      rcases min_le_iff.1 this with k | k <;> linarith [top0 v hv.le]
    have := GeneralAnalytic.one_top (an.mono (subset_univ _)) (conc.subset Ioi_subset_Ici_self (convex_Ioi 0)) (drift_falls hr hA p0 hh) hv (by positivity : 0 < v / 2) (fun z hz => best z hz) half
    linarith
  · rintro ⟨⟨A, hA, p0⟩, up⟩
    -- a point above the value at 0
    obtain ⟨w, hw, hw0⟩ : ∃ w, pasLik rows 0 h < pasLik rows w h ∧ 0 < w := by
      have s := (hasDerivAt_iff_tendsto_slope.1 slope).mono_left (nhdsGT_le_nhdsNE 0)
      obtain ⟨w, h1, h2⟩ := ((s.eventually (lt_mem_nhds (by positivity : 0 < h * rise rows h))).and self_mem_nhdsWithin).exists
      have h2 : 0 < w := h2
      rw [slope_def_field, sub_zero] at h1
      exact ⟨w, by have := (div_pos_iff_of_pos_right h2).1 h1; linarith, h2⟩
    obtain ⟨R, hR⟩ := eventually_atTop.1 ((drift_falls hr hA p0 hh).eventually (eventually_lt_atBot (pasLik rows w h)))
    obtain ⟨v, hv, top⟩ := isCompact_Icc.exists_isMaxOn (s := Icc 0 (max R w)) ⟨w, hw0.le, le_max_right _ _⟩ cont.continuousOn
    have a := top (⟨hw0.le, le_max_right _ _⟩ : w ∈ Icc 0 (max R w))
    simp only [mem_ofPred_eq] at a
    have v0 : 0 < v := lt_of_le_of_ne hv.1 fun e => by rw [← e] at a; linarith
    refine ⟨v, v0, fun v' hv' => ?_⟩
    rcases le_or_gt v' (max R w) with k | k
    · exact top (⟨hv'.le, k⟩ : v' ∈ Icc 0 (max R w))
    · exact (hR v' ((le_max_left _ _).trans k.le)).le.trans a

/-- **Theorem 7a** of gamma_beta_gompertz.rst for the InverseGaussian with `λ` held, any rows without truncation: where there is a best `μ`, a `μ` at which the slope of the log-likelihood is zero is the best, and the only one that is. -/
theorem invgauss_scale_held_one (hr : ∀ row ∈ rows, row.Plain) (low : ∃ row ∈ rows, 0 < lowEnd row) {lam : ℝ} (hl : 0 < lam) {mu : ℝ} (hm : 0 < mu) (flat : HasDerivAt (fun m => igLogLik rows m lam) 0 mu) :
    (∀ mu', 0 < mu' → igLogLik rows mu' lam ≤ igLogLik rows mu lam) ∧ ∀ mu', 0 < mu' → mu' ≠ mu → igLogLik rows mu' lam < igLogLik rows mu lam := by
  have hh := sqrt_pos.2 hl
  set h := √lam with hhd
  have back : ∀ m, 0 < m → igLogLik rows m lam = pasLik rows (h / m) h := fun m hm => by
    have := ig_lik hr (div_pos hh hm) hh
    rwa [div_div_cancel₀ hh.ne', sq_sqrt hl.le] at this
  have conc := (lik_drift hr hh).subset Ioi_subset_Ici_self (convex_Ioi 0)
  have an := lik_analytic hr hh
  set v := h / mu with hv
  have v0 : 0 < v := div_pos hh hm
  have slope : HasDerivAt (fun w => pasLik rows w h) 0 v := by
    have l : HasDerivAt (fun w : ℝ => h / w) (-h / v ^ 2) v := ((hasDerivAt_inv v0.ne').const_mul h).congr_deriv (by ring)
    have e : h / v = mu := by rw [hv]; field_simp
    have f : HasDerivAt (fun m => igLogLik rows m lam) 0 (h / v) := by rw [e]; exact flat
    have c := f.comp v l
    rw [zero_mul] at c
    refine c.congr_of_eventuallyEq ?_
    filter_upwards [lt_mem_nhds v0] with w hw
    simp only [Function.comp]
    rw [back _ (div_pos hh hw), div_div_cancel₀ hh.ne']
  have top : ∀ w, 0 < w → pasLik rows w h ≤ pasLik rows v h := fun w hw => by
    have l : HasDerivAt (fun t : ℝ => v + t • (w - v)) (w - v) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (w - v)).const_add v
    have s : HasDerivAt (fun w => pasLik rows w h) 0 ((fun t : ℝ => v + t • (w - v)) 0) := by simpa using slope
    have c : HasDerivAt (fun t : ℝ => pasLik rows (v + t • (w - v)) h) (0 * (w - v)) 0 := by
      have c0 := HasDerivAt.comp (0 : ℝ) s l
      exact c0
    have := GeneralBest.le_tangent conc (mem_Ioi.2 v0) (mem_Ioi.2 hw) c
    linarith
  have best : ∀ mu', 0 < mu' → igLogLik rows mu' lam ≤ igLogLik rows mu lam := fun m hm' => by rw [back m hm', back mu hm]; exact top _ (div_pos hh hm')
  refine ⟨best, fun m hm' hne => lt_of_le_of_ne (best m hm') fun e => hne ?_⟩
  obtain ⟨A, hA, p0⟩ := low
  rw [back m hm', back mu hm] at e
  have := GeneralAnalytic.one_top (an.mono (subset_univ _)) conc (drift_falls hr hA p0 hh) (div_pos hh hm') v0 (fun z hz => by rw [e]; exact top z hz) top
  rw [hv, div_eq_div_iff hm'.ne' hm.ne'] at this
  exact (mul_left_cancel₀ hh.ne' this).symm

/-! ## The mean held -/

/-- The page's: the row holds `μ`. -/
def Holds (mu : ℝ) (row : Row) : Prop := lowEnd row ≤ mu ∧ (mu : WithTop ℝ) ≤ highEnd row

lemma mean_scale (hr : ∀ row ∈ rows, row.Plain) {mu : ℝ} (hm : 0 < mu) {k : ℝ} (hk : 0 < k) : igLogLik rows mu (k ^ 2) = pasLik rows (k / mu) k := by
  have := ig_lik hr (div_pos hk hm) hk
  rwa [div_div_cancel₀ hk.ne'] at this

/-- If some row does not hold `μ`, a high `λ` makes it as unlikely as wanted. -/
lemma gather_falls (hr : ∀ row ∈ rows, row.Plain) {mu : ℝ} (hm : 0 < mu) {B : Row} (hB : B ∈ rows) (off : ¬Holds mu B) : Tendsto (fun k => pasLik rows (k / mu) k) atTop atBot := by
  obtain ⟨C, hC⟩ := part_off (hr B hB)
  obtain ⟨C', N, -, -, hb⟩ := sum_apart hr hB
  have nB := (hr B hB).1.1
  -- a square of `k` that the row loses
  obtain ⟨c, c0, hc⟩ : ∃ c, 0 < c ∧ ∀ k, 0 < k → part B (k / mu) k ≤ C + k - c * k ^ 2 := by
    by_cases lo : lowEnd B ≤ mu
    · have hi : highEnd B < mu := not_le.1 fun k => off ⟨lo, k⟩
      obtain ⟨q, e⟩ := WithTop.ne_top_iff_exists.1 (ne_top_of_lt hi)
      have hq : q < mu := by rw [← e] at hi; exact WithTop.coe_lt_coe.1 hi
      have q0 : 0 < q := by
        obtain ⟨⟨-, h0, hl⟩, ⟨e0, e1⟩, -⟩ := hr B hB
        obtain ⟨seen, l, r, n⟩ := B
        simp only at e0; subst e0
        cases seen with
        | failedAt x => have : q = x := WithTop.coe_inj.1 e
                        rw [this]; exact hl.1
        | running x => exact absurd e WithTop.coe_ne_top
        | failedBy x => have : q = x := WithTop.coe_inj.1 e
                        rw [this]; exact hl.1
        | failedBetween a b => have : q = b := WithTop.coe_inj.1 e
                               rw [this]; exact lt_of_le_of_lt hl.1 hl.2.1
      have p : 0 < 1 - q / mu := by rw [sub_pos, div_lt_one hm]; exact hq
      refine ⟨(1 - q / mu) ^ 2 / (2 * q), by positivity, fun k hk => ?_⟩
      have := (hC (k / mu) k (by positivity) hk).1 q e.symm (by rw [div_mul_eq_mul_div, div_le_iff₀ hm]; exact mul_le_mul_of_nonneg_left hq.le hk.le)
      refine this.trans (le_of_eq ?_)
      field_simp
    · have lo : mu < lowEnd B := not_le.1 lo
      have p0 := hm.trans lo
      have p : 0 < lowEnd B / mu - 1 := by rw [sub_pos, one_lt_div hm]; exact lo
      refine ⟨(lowEnd B / mu - 1) ^ 2 / (2 * lowEnd B), by positivity, fun k hk => ?_⟩
      have := (hC (k / mu) k (by positivity) hk).2 p0 (by rw [div_mul_eq_mul_div, le_div_iff₀ hm]; exact mul_le_mul_of_nonneg_left lo.le hk.le)
      refine this.trans (le_of_eq ?_)
      field_simp; ring
  have lim : Tendsto (fun k : ℝ => (B.n * C + C') + k * ((B.n + N) - B.n * c * k)) atTop atBot := by
    refine tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_atBot₀ ?_)
    have : Tendsto (fun k : ℝ => B.n * c * k) atTop atTop := tendsto_id.const_mul_atTop (mul_pos nB c0)
    exact (tendsto_atBot_add_const_left _ (B.n + N) (tendsto_neg_atTop_atBot.comp this)).congr fun k => by simp only [Function.comp]; ring
  refine tendsto_atBot_mono' _ ?_ lim
  filter_upwards [eventually_gt_atTop 0] with k hk
  have := mul_le_mul_of_nonneg_left (hc k hk) nB.le
  have := hb (k / mu) k hk
  nlinarith

/-- **Theorem 6 (ii)** of gamma_beta_gompertz.rst. An InverseGaussian with `μ` held, any rows without truncation. There is a best `λ` if some row has `l_i > 0` and some row does not hold `μ`. -/
theorem invgauss_mean_held (hr : ∀ row ∈ rows, row.Plain) {mu : ℝ} (hm : 0 < mu) (low : ∃ row ∈ rows, 0 < lowEnd row) (off : ∃ row ∈ rows, ¬Holds mu row) :
    ∃ lam, 0 < lam ∧ ∀ lam', 0 < lam' → igLogLik rows mu lam' ≤ igLogLik rows mu lam := by
  obtain ⟨A, hA, p0⟩ := low
  obtain ⟨B, hB, nB⟩ := off
  obtain ⟨K, hK⟩ := eventually_atTop.1 ((gather_falls hr hm hB nB).eventually (eventually_lt_atBot (pasLik rows (1 / mu) 1)))
  obtain ⟨z, hz, z0, top⟩ := best_in hr (T := {p : ℝ × ℝ | p.1 = p.2 / mu}) (isClosed_eq (by fun_prop) (by fun_prop)) hA p0 (fit := (1 / mu, 1)) ⟨rfl, by change (0 : ℝ) ≤ 1 / mu; positivity, one_pos⟩ (wJ := K / mu + K) (fun p hp hw => by
    obtain ⟨v, k⟩ := p
    have e : v = k / mu := hp.1
    subst e
    refine hK k ?_
    by_contra q
    have : k / mu ≤ K / mu := div_le_div_of_nonneg_right (not_le.1 q).le hm.le
    simp only at hw; linarith [not_le.1 q]) (fun p hp e => by
    have a : p.1 = p.2 / mu := hp.1
    have b : 0 < p.2 := hp.2.2
    rw [a] at e; exact absurd e (div_pos b hm).ne')
  obtain ⟨v, k⟩ := z
  have e : v = k / mu := hz.1
  have hk : 0 < k := hz.2.2
  subst e
  refine ⟨k ^ 2, by positivity, fun lam' hl => ?_⟩
  have h' := sqrt_pos.2 hl
  have := mean_scale hr hm h'
  rw [sq_sqrt hl.le] at this
  rw [this, mean_scale hr hm hk]
  exact top (√lam' / mu, √lam') ⟨rfl, (div_pos h' hm).le, h'⟩

/-- The page's: with `μ` held the chance to have failed by `μ` itself is a half and `e^{2 h² / μ} Φ(-2 h / √μ)`, which goes to 0. -/
lemma at_mean {mu : ℝ} (hm : 0 < mu) : (∀ k, 0 < k → 1 / 2 < pas (k / mu) k mu) ∧ Tendsto (fun k => pas (k / mu) k mu) atTop (𝓝 (1 / 2)) := by
  have s := sqrt_pos.2 hm
  have half : normal.S 0 = 1 / 2 := by
    have a := normal.F_add_S 0
    have b := normal.F_eq 0
    rw [neg_zero] at b
    have c : normal.mirror.S 0 = normal.S 0 := by
      have : normal.mirror.phi = normal.phi := by
        funext w; rw [normal.mirror_phi, phi_form, phi_form]; congr 2; ring
      unfold Law.S; rw [this]
    rw [b, c] at a; linarith
  have form : ∀ k, pas (k / mu) k mu = 1 / 2 + exp (2 * (k / mu) * k) * normal.S (2 * k / √mu) := fun k => by
    unfold pas direct turned lo hi
    rw [div_mul_cancel₀ _ hm.ne', sub_self, zero_div, half, two_mul k]
  have mills : ∀ z, 0 < z → normal.S z ≤ normal.phi z / z := fun z hz => by
    have := normal.mirror.F_le_here (w := -z) (by change 0 < -normal.h1 (- -z); rw [neg_neg]; change 0 < -(-z); linarith)
    rw [← normal.S_eq] at this
    refine this.trans (le_of_eq ?_)
    rw [normal.mirror_phi, neg_neg]
    congr 1
    change -normal.h1 (- -z) = z; rw [neg_neg]; change -(-z) = z; ring
  refine ⟨fun k _ => by rw [form]; have := mul_pos (exp_pos (2 * (k / mu) * k)) (normal.S_pos (2 * k / √mu)); linarith, ?_⟩
  simp only [form]
  have z : Tendsto (fun k => exp (2 * (k / mu) * k) * normal.S (2 * k / √mu)) atTop (𝓝 0) := by
    have l : Tendsto (fun k : ℝ => (√mu / (2 * √(2 * π))) * k⁻¹) atTop (𝓝 0) := by simpa using tendsto_inv_atTop_zero.const_mul (√mu / (2 * √(2 * π)))
    refine squeeze_zero' (Eventually.of_forall fun k => (mul_pos (exp_pos _) (normal.S_pos _)).le) ?_ l
    filter_upwards [eventually_gt_atTop 0] with k hk
    have z0 : 0 < 2 * k / √mu := by positivity
    refine (mul_le_mul_of_nonneg_left (mills _ z0) (exp_pos _).le).trans (le_of_eq ?_)
    rw [phi_form]
    have e : exp (2 * (k / mu) * k) * exp (-(1 / 2) * (2 * k / √mu) ^ 2) = 1 := by
      rw [← exp_add, div_pow, sq_sqrt hm.le, exp_eq_one_iff]; field_simp; ring
    have q : 0 < √(2 * π) := by positivity
    rw [show exp (2 * (k / mu) * k) * (exp (-(1 / 2) * (2 * k / √mu) ^ 2) / √(2 * π) / (2 * k / √mu)) = (exp (2 * (k / mu) * k) * exp (-(1 / 2) * (2 * k / √mu) ^ 2)) / √(2 * π) / (2 * k / √mu) by ring, e]
    field_simp
  have := z.const_add (1 / 2)
  rw [add_zero] at this; exact this

open Classical in
/-- The limit of the chance to have failed by `e`, as the law gathers at `μ`. -/
noncomputable def gathered (mu : ℝ) (e : WithTop ℝ) : ℝ := if e < mu then 0 else if e = mu then 1 / 2 else 1

lemma cum_gathers {mu : ℝ} (hm : 0 < mu) (e : WithTop ℝ) : Tendsto (fun k => cum e (k / mu) k) atTop (𝓝 (gathered mu e)) := by
  induction e with
  | top => simp only [cum_top, gathered, not_top_lt, ite_false, WithTop.top_ne_coe]; exact tendsto_const_nhds
  | coe x =>
    rcases le_or_gt x 0 with hx | hx
    · have : (fun k => cum (x : WithTop ℝ) (k / mu) k) = fun _ => 0 := funext fun v => ite_eq_left hx
      rw [this]
      have : (x : WithTop ℝ) < mu := WithTop.coe_lt_coe.2 (by linarith)
      simp only [gathered, this, ite_true]; exact tendsto_const_nhds
    · simp only [cum_age hx]
      have sq : ∀ c : ℝ, c ≠ 0 → Tendsto (fun k : ℝ => exp (-(k ^ 2 * c ^ 2 / (2 * x)))) atTop (𝓝 0) := fun c hc =>
        tendsto_exp_neg_atTop_nhds_zero.comp (((tendsto_pow_atTop two_ne_zero).atTop_mul_const (by positivity : 0 < c ^ 2)).atTop_div_const (by positivity : 0 < 2 * x))
      rcases lt_trichotomy x mu with h | h | h
      · have e : gathered mu x = 0 := by simp only [gathered, WithTop.coe_lt_coe.2 h, ite_true]
        rw [e]
        have c : 1 - x / mu ≠ 0 := by rw [sub_ne_zero]; exact ((div_lt_one hm).2 h).ne'
        refine squeeze_zero' (by filter_upwards [eventually_gt_atTop 0] with k hk using (pas_above hk hx).le) ?_ (sq _ c)
        filter_upwards [eventually_gt_atTop 0] with k hk
        refine ((gathers (by positivity) hk hx).1 (by rw [div_mul_eq_mul_div, div_le_iff₀ hm]; exact mul_le_mul_of_nonneg_left h.le hk.le)).trans (le_of_eq ?_)
        congr 2; field_simp
      · subst h
        have e : gathered x x = 1 / 2 := by simp [gathered]
        rw [e]; exact (at_mean hm).2
      · have e : gathered mu x = 1 := by
          have a1 : ¬(x : WithTop ℝ) < mu := not_lt.2 (WithTop.coe_le_coe.2 h.le)
          have a2 : (x : WithTop ℝ) ≠ mu := fun k => h.ne' (WithTop.coe_inj.1 k)
          simp only [gathered, a1, a2, ite_false]
        rw [e]
        have c : 1 - x / mu ≠ 0 := by rw [sub_ne_zero]; exact ((one_lt_div hm).2 h).ne
        refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (by simpa using (sq _ c).const_sub 1) tendsto_const_nhds ?_ (by filter_upwards [eventually_gt_atTop 0] with k hk using (pas_below hk hx).le)
        filter_upwards [eventually_gt_atTop 0] with k hk
        have := (gathers (v := k / mu) (by positivity) hk hx).2 (by rw [div_mul_eq_mul_div, le_div_iff₀ hm]; exact mul_le_mul_of_nonneg_left h.le hk.le)
        have e2 : exp (-((k - k / mu * x) ^ 2 / (2 * x))) = exp (-(k ^ 2 * (1 - x / mu) ^ 2 / (2 * x))) := by congr 2; field_simp
        rw [e2] at this; linarith

/-- The limit of the chance of a row that holds `μ`: above 0, and, if the row does not end at just `μ`, above the chance by every member. -/
lemma row_gathers {row : Row} (hr : row.Plain) (hx : ∀ x, row.seen ≠ .failedAt x) {mu : ℝ} (hm : 0 < mu) (ho : Holds mu row) :
    ∃ c, 0 < c ∧ Tendsto (fun k => cum (highEnd row) (k / mu) k - cum (lowEnd row) (k / mu) k) atTop (𝓝 c) ∧ (highEnd row ≠ mu → ∀ k, 0 < k → cum (highEnd row) (k / mu) k - cum (lowEnd row) (k / mu) k < c) := by
  obtain ⟨h1, h2, h3, h4⟩ := ends_of hr hx
  obtain ⟨lo, hi⟩ := ho
  refine ⟨_, ?_, (cum_gathers hm _).sub (cum_gathers hm _), fun ne k hk => ?_⟩
  · rcases eq_or_lt_of_le hi with e | e
    · have l : (lowEnd row : WithTop ℝ) < mu := by rw [e]; exact h2
      have e2 : ¬(highEnd row < (mu : WithTop ℝ)) := by rw [e]; exact lt_irrefl _
      simp only [gathered, l, e2, e.symm, ite_true, ite_false]; norm_num
    · have a1 : ¬highEnd row < (mu : WithTop ℝ) := not_lt.2 e.le
      have a2 : highEnd row ≠ (mu : WithTop ℝ) := e.ne'
      simp only [gathered, a1, a2, ite_false]
      split_ifs with u w
      · norm_num
      · norm_num
      · exact absurd (lt_of_le_of_ne (WithTop.coe_le_coe.2 lo) w) u
  · have e : (mu : WithTop ℝ) < highEnd row := lt_of_le_of_ne hi (Ne.symm ne)
    have a1 : ¬highEnd row < (mu : WithTop ℝ) := not_lt.2 e.le
    have b1 : gathered mu (highEnd row) = 1 := by simp only [gathered, a1, ne, ite_false]
    obtain ⟨c1, c2, c3⟩ := cum_range (v := k / mu) hk h1 h2
    rw [b1]
    rcases eq_or_lt_of_le lo with l | l
    · have b2 : gathered mu (lowEnd row) = 1 / 2 := by rw [l]; simp [gathered]
      rw [b2]
      have : cum (lowEnd row) (k / mu) k = pas (k / mu) k mu := by rw [l]; exact cum_age hm _ _
      linarith [(at_mean hm).1 k hk]
    · have b2 : gathered mu (lowEnd row) = 0 := by simp only [gathered, WithTop.coe_lt_coe.2 l, ite_true]
      rw [b2]
      -- the row does not allow every age
      rcases eq_or_lt_of_le h1 with z | z
      · have run : highEnd row < ⊤ := h3 fun k => absurd (h4 ⟨_, k⟩) (by rw [← z]; exact lt_irrefl _)
        obtain ⟨q, eq⟩ := WithTop.ne_top_iff_exists.1 run.ne
        have q0 : 0 < q := by rw [← eq] at e; exact hm.trans (WithTop.coe_lt_coe.1 e)
        rw [← eq, cum_age q0]; linarith [pas_below (v := k / mu) hk q0]
      · have : 0 < cum (lowEnd row) (k / mu) k := by rw [cum_age z]; exact pas_above hk z
        linarith

lemma sum_rises {l : Filter ℝ} {R : List Row} {f : Row → ℝ → ℝ} (n0 : ∀ row ∈ R, 0 < row.n) (all : ∀ row ∈ R, (∃ c, Tendsto (f row) l (𝓝 c)) ∨ Tendsto (f row) l atTop) (one : ∃ row ∈ R, Tendsto (f row) l atTop) :
    Tendsto (fun k => (R.map fun row => row.n * f row k).sum) l atTop := by
  have both : ∀ R : List Row, (∀ row ∈ R, 0 < row.n) → (∀ row ∈ R, (∃ c, Tendsto (f row) l (𝓝 c)) ∨ Tendsto (f row) l atTop) →
      ((∃ c, Tendsto (fun k => (R.map fun row => row.n * f row k).sum) l (𝓝 c)) ∧ ¬∃ row ∈ R, Tendsto (f row) l atTop) ∨ Tendsto (fun k => (R.map fun row => row.n * f row k).sum) l atTop := fun R => by
    induction R with
    | nil => exact fun _ _ => Or.inl ⟨⟨0, by simpa using tendsto_const_nhds⟩, by simp⟩
    | cons row R ih =>
      intro n0 all
      have n1 := n0 row (by simp)
      simp only [List.map_cons, List.sum_cons]
      have ih := ih (fun q hq => n0 q (by simp [hq])) fun q hq => all q (by simp [hq])
      by_cases t : Tendsto (f row) l atTop
      · refine Or.inr ?_
        rcases ih with ⟨⟨c, k⟩, -⟩ | k
        · exact (t.const_mul_atTop n1).atTop_add k
        · exact (t.const_mul_atTop n1).atTop_add_atTop k
      · obtain ⟨c, hc⟩ := (all row (by simp)).resolve_right t
        rcases ih with ⟨⟨c', k⟩, no⟩ | k
        · refine Or.inl ⟨⟨_, (hc.const_mul row.n).add k⟩, ?_⟩
          rintro ⟨q, hq, tq⟩
          rcases List.mem_cons.1 hq with e | e
          · rw [e] at tq; exact t tq
          · exact no ⟨q, e, tq⟩
        · exact Or.inr ((hc.const_mul row.n).add_atTop k)
  rcases both R n0 all with ⟨-, no⟩ | k
  · exact absurd one no
  · exact k

/-- **Theorem 6 (ii)** of gamma_beta_gompertz.rst. An InverseGaussian with `μ` held, any rows without truncation, one at least. There is no best `λ` if no row has `l_i > 0`; and none if every row holds `μ`, but in the case that is left over: no row is an exact failure, and some range ends at just `μ`. -/
theorem invgauss_mean_held_none (hr : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) {mu : ℝ} (hm : 0 < mu)
    (which : (∀ row ∈ rows, ¬0 < lowEnd row) ∨ ((∀ row ∈ rows, Holds mu row) ∧ ((∃ row ∈ rows, ∃ x, row.seen = .failedAt x) ∨ ∀ row ∈ rows, highEnd row ≠ mu))) :
    ¬∃ lam, 0 < lam ∧ ∀ lam', 0 < lam' → igLogLik rows mu lam' ≤ igLogLik rows mu lam := by
  rintro ⟨lam, hl, best⟩
  have hk := sqrt_pos.2 hl
  have here := mean_scale hr hm hk
  rw [sq_sqrt hl.le] at here
  have most : ∀ k, 0 < k → pasLik rows (k / mu) k ≤ pasLik rows (√lam / mu) (√lam) := fun k h => by
    rw [← here, ← mean_scale hr hm h]; exact best _ (by positivity)
  rcases which with hz | ⟨ho, which⟩
  · have b := (below_zero hr hz (v := √lam / mu) hk).2 ne
    obtain ⟨k, k0, -, q⟩ := near_zero hr hz (c := pasLik rows (√lam / mu) (√lam) / 2) (fun e => absurd e ne) (fun _ => by linarith) (s := 1 / mu) one_pos
    have := most k k0
    rw [show 1 / mu * k = k / mu by ring] at q
    linarith
  · by_cases ex : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x
    · -- the density at `μ` has no limit
      have t : Tendsto (fun k => (rows.map fun row => row.n * part row (k / mu) k).sum) atTop atTop := by
        have exact_row : ∀ row ∈ rows, (∃ x, row.seen = .failedAt x) → Tendsto (fun k => part row (k / mu) k) atTop atTop := fun row hq => by
          rintro ⟨x, e⟩
          have h1 := ho row hq
          have e1 : lowEnd row = x := by unfold lowEnd; rw [e]
          have e2 : highEnd row = x := by unfold highEnd; rw [e]
          have : x = mu := le_antisymm (e1 ▸ h1.1) (WithTop.coe_le_coe.1 (e2 ▸ h1.2))
          subst this
          have k : Tendsto (fun k => log k - (log (x * √x) + log (√(2 * π)))) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_log_atTop
          refine k.congr' ?_
          filter_upwards [eventually_gt_atTop 0] with k hk
          unfold part; rw [e]
          simp only
          rw [exact_form hk hm, div_mul_cancel₀ _ hm.ne']; simp
        refine sum_rises (f := fun row k => part row (k / mu) k) (fun row hq => (hr row hq).1.1) (fun row hq => ?_) (by obtain ⟨row, hq, h⟩ := ex; exact ⟨row, hq, exact_row row hq h⟩)
        by_cases h : ∃ x, row.seen = .failedAt x
        · exact Or.inr (exact_row row hq h)
        · push Not at h
          obtain ⟨c, c0, t, -⟩ := row_gathers (hr row hq) h hm (ho row hq)
          refine Or.inl ⟨log c, ?_⟩
          simp only [part_range h]; exact t.log c0.ne'
      obtain ⟨k, k1, k2⟩ := ((t.eventually (eventually_gt_atTop (pasLik rows (√lam / mu) (√lam)))).and (eventually_gt_atTop 0)).exists
      exact absurd (most k k2) (not_le.2 k1)
    · -- every chance is below its limit
      have away := which.resolve_left ex
      push Not at ex
      choose! c c0 t lt using fun row hq => row_gathers (hr row hq) (ex row hq) hm (ho row hq)
      have T : Tendsto (fun k => pasLik rows (k / mu) k) atTop (𝓝 (rows.map fun row => row.n * log (c row)).sum) := by
        unfold pasLik
        have : ∀ R : List Row, (∀ row ∈ R, row ∈ rows) → Tendsto (fun k => (R.map fun row => row.n * part row (k / mu) k).sum) atTop (𝓝 (R.map fun row => row.n * log (c row)).sum) := fun R => by
          induction R with
          | nil => intro _; simpa using tendsto_const_nhds
          | cons row R ih =>
            intro sub
            have hq := sub row (by simp)
            simp only [List.map_cons, List.sum_cons]
            refine (Tendsto.const_mul row.n ?_).add (ih fun q hq => sub q (by simp [hq]))
            simp only [part_range (ex row hq)]; exact (t row hq).log (c0 row hq).ne'
        exact this rows fun _ h => h
      have less : pasLik rows (√lam / mu) (√lam) < (rows.map fun row => row.n * log (c row)).sum := by
        obtain ⟨row, hq⟩ := List.exists_mem_of_ne_nil _ ne
        have each : ∀ row ∈ rows, part row (√lam / mu) (√lam) < log (c row) := fun row hq => by
          rw [part_range (ex row hq)]
          obtain ⟨h1, h2, -, -⟩ := ends_of (hr row hq) (ex row hq)
          exact log_lt_log (sub_pos.2 (cum_range hk h1 h2).2.1) (lt row hq (away row hq) _ hk)
        exact List.sum_lt_sum _ _ (fun row hq => mul_le_mul_of_nonneg_left (each row hq).le (hr row hq).1.1.le) ⟨row, hq, mul_lt_mul_of_pos_left (each row hq) (hr row hq).1.1⟩
      obtain ⟨k, k1, k2⟩ := ((T.eventually (lt_mem_nhds less)).and (eventually_gt_atTop 0)).exists
      exact absurd (most k k2) (not_le.2 k1)

end Surpyval.GammaBetaGompertzInvGaussHeld

#print axioms Surpyval.GammaBetaGompertzInvGaussHeld.invgauss_scale_held_iff
#print axioms Surpyval.GammaBetaGompertzInvGaussHeld.invgauss_scale_held_one
#print axioms Surpyval.GammaBetaGompertzInvGaussHeld.invgauss_mean_held
#print axioms Surpyval.GammaBetaGompertzInvGaussHeld.invgauss_mean_held_none
