import SurpyvalProofs.GammaBetaGompertzOneAge
import SurpyvalProofs.GammaBetaGompertzInvGaussEdge

/-!
# When one age explains every row: the InverseGaussian

Lemma 2 and Theorem 1 of `docs/proofs/gamma_beta_gompertz.rst` for the InverseGaussian, in `v = √λ / μ` and `h = √λ`. Its shape is `λ / μ = v h`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzInvGaussOneAge

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzPassage GammaBetaGompertzPassageRange GammaBetaGompertzInvGauss GammaBetaGompertzInvGaussEdge

variable {v h t x : ℝ}

lemma surv_age (hv : 0 < v) (hh : 0 < h) (hx : 0 < x) : igSurv (h / v) (h ^ 2) x = 1 - pas v h x := by rw [surv_eq hv hh hx.le, cum_age hx]

lemma surv_start (hv : 0 < v) (hh : 0 < h) : igSurv (h / v) (h ^ 2) 0 = 1 := by rw [surv_eq hv hh le_rfl, cum_zero, sub_zero]

lemma ig_isLaw (hv : 0 < v) (hh : 0 < h) : IsLaw (Ioi 0) (igDens (h / v) (h ^ 2)) (igSurv (h / v) (h ^ 2)) := by
  have t : ∫ y in Ioi 0, igDens (h / v) (h ^ 2) y = 1 := surv_start hv hh
  exact ⟨(by by_contra hn; rw [integral_undef hn] at t; exact zero_ne_one t), t, fun x hx => by rw [inter_eq_right.2 (Ioi_subset_Ioi hx)]; rfl⟩

lemma ig_pos (hv : 0 < v) (hh : 0 < h) (hx : 0 < x) : 0 < igDens (h / v) (h ^ 2) x := by rw [igDens_eq hv hh hx]; exact pasDens_pos hh hx

/-- The log of the ratio of two of the densities. -/
lemma log_ratio {v₁ h₁ : ℝ} (hv : 0 < v) (hh : 0 < h) (hv₁ : 0 < v₁) (hh₁ : 0 < h₁) (hx : 0 < x) :
    log (igDens (h₁ / v₁) (h₁ ^ 2) x) - log (igDens (h / v) (h ^ 2) x) = (log h₁ - log h + (h₁ * v₁ - h * v)) - (h₁ ^ 2 - h ^ 2) / 2 * x⁻¹ - (v₁ ^ 2 - v ^ 2) / 2 * x := by
  rw [igDens_eq hv hh hx, igDens_eq hv₁ hh₁ hx, exact_form hh hx, exact_form hh₁ hx]
  field_simp; ring

/-- The page's: with the same drift a higher level is passed later. -/
lemma level_later (hv : 0 < v) (hh : 0 < h) (ht : 0 < t) : igSurv (h / v) (h ^ 2) t < igSurv ((h + 1) / v) ((h + 1) ^ 2) t := by
  have h1 : 0 < h + 1 := by linarith
  refine later (s := Ioi 0) (ρ := fun x => exp ((log (h + 1) - log h + ((h + 1) * v - h * v)) - ((h + 1) ^ 2 - h ^ 2) / 2 * x⁻¹ - (v ^ 2 - v ^ 2) / 2 * x)) isOpen_Ioi ht ht.le (ig_isLaw hv hh) (ig_isLaw hv h1) (fun x hx => ig_pos hv hh hx) (fun x hx => ?_) fun x hx y _ hxy => ?_
  · rw [← log_ratio hv hh hv h1 hx, exp_sub, exp_log (ig_pos hv h1 hx), exp_log (ig_pos hv hh hx), div_mul_cancel₀ _ (ig_pos hv hh hx).ne']
  · have := inv_strictAnti₀ hx hxy
    refine exp_lt_exp.2 ?_
    nlinarith

lemma quick (hh : 0 < h) (ht : 0 < t) {p : ℝ} (hp : 0 < p) : ∀ᶠ v in atTop, igSurv (h / v) (h ^ 2) t < p := by
  have l : Tendsto (fun v : ℝ => exp (-((h - v * t) ^ 2 / (2 * t)))) atTop (𝓝 0) := by
    have a : Tendsto (fun v : ℝ => v * t - h) atTop atTop := tendsto_atTop_add_const_right _ _ (tendsto_id.atTop_mul_const ht)
    refine tendsto_exp_neg_atTop_nhds_zero.comp (Tendsto.atTop_div_const (by positivity) ?_)
    refine ((tendsto_pow_atTop two_ne_zero).comp a).congr fun v => ?_
    simp only [Function.comp]; ring
  filter_upwards [l.eventually (gt_mem_nhds hp), eventually_ge_atTop (h / t), eventually_gt_atTop 0] with v h1 h2 h3
  rw [surv_age h3 hh ht]
  exact ((gathers h3.le hh ht).2 ((div_le_iff₀ ht).1 h2)).trans_lt h1

lemma surv_continuous (ht : 0 < t) : ContinuousOn (fun p : ℝ × ℝ => igSurv (p.2 / p.1) (p.2 ^ 2) t) {p | 0 < p.1 ∧ 0 < p.2} :=
  (continuous_const.sub (cont_pas t)).continuousOn.congr fun p hp => surv_age hp.1 hp.2 ht

/-- **Lemma 2** of gamma_beta_gompertz.rst for the InverseGaussian, in `v` and `h`. -/
lemma ig_sharper_paths (hv : 0 < v) (hh : 0 < h) (ht : 0 < t) :
    ∃ v₁ h₁, 0 < v₁ ∧ 0 < h₁ ∧ Sharper (Ioi 0) t (igDens (h / v) (h ^ 2)) (igSurv (h / v) (h ^ 2)) (igDens (h₁ / v₁) (h₁ ^ 2)) (igSurv (h₁ / v₁) (h₁ ^ 2)) := by
  have h1 : 0 < h + 1 := by linarith
  have pos : 0 < igSurv (h / v) (h ^ 2) t := by rw [surv_age hv hh ht]; linarith [pas_below (v := v) hh ht]
  obtain ⟨w, q, hw⟩ := ((quick h1 ht pos).and (eventually_gt_atTop v)).exists
  have c : ContinuousOn (fun v => igSurv ((h + 1) / v) ((h + 1) ^ 2) t) (Icc v w) := (surv_continuous ht).comp (f := fun v : ℝ => (v, h + 1)) (by fun_prop) fun u hu => ⟨hv.trans_le hu.1, h1⟩
  obtain ⟨v₁, m, e⟩ := intermediate_value_Icc' hw.le c ⟨q.le, (level_later hv hh ht).le⟩
  have hv₁ := hv.trans_le m.1
  have ne : v < v₁ := lt_of_le_of_ne m.1 fun k => by rw [← k] at e; exact (level_later hv hh ht).ne' e
  refine ⟨v₁, h + 1, hv₁, h1, sharper_of_concave isOpen_Ioi ordConnected_Ioi ht (ig_isLaw hv hh) (ig_isLaw hv₁ h1) (fun x hx => ig_pos hv hh hx) (fun x hx => ig_pos hv₁ h1 hx) ?_ e (fun x hx => (mem_Ioi.1 hx).le) fun x hx h0 => Or.inl ?_⟩
  · have c1 : StrictConvexOn ℝ (Ioi (0 : ℝ)) fun x => x⁻¹ := by
      have := strictConvexOn_zpow (m := -1) (by norm_num) (by norm_num)
      simpa using this
    have c2 : StrictConcaveOn ℝ (Ioi (0 : ℝ)) fun x => ((h + 1) ^ 2 - h ^ 2) / 2 * -x⁻¹ := by
      have p : 0 < ((h + 1) ^ 2 - h ^ 2) / 2 := by nlinarith
      have := c1.neg
      exact ⟨convex_Ioi 0, fun x hx y hy hne a b ha hb hab => by
        have := mul_lt_mul_of_pos_left (this.2 hx hy hne ha hb hab) p
        simp only [Pi.neg_apply, smul_eq_mul] at this ⊢
        linarith⟩
    refine (c2.add_concaveOn (g := fun x => (log (h + 1) - log h + ((h + 1) * v₁ - h * v)) - (v₁ ^ 2 - v ^ 2) / 2 * x) ⟨convex_Ioi 0, fun x _ y _ a b _ _ hab => ?_⟩).congr fun x hx => ?_
    · simp only [smul_eq_mul]
      refine le_of_eq ?_
      linear_combination (log (h + 1) - log h + ((h + 1) * v₁ - h * v)) * hab
    · simp only [Pi.add_apply]; rw [log_ratio hv hh hv₁ h1 hx]; ring
  · have : x = 0 := le_antisymm (not_lt.1 hx) h0
    rw [this, inter_self]

/-- For each shape `φ = λ / μ` some scale gives any chance to outlive an age. -/
lemma scale_for {φ : ℝ} (hφ : 0 < φ) (ht : 0 < t) {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : ∃ h, 0 < h ∧ igSurv (h / (φ / h)) (h ^ 2) t = p := by
  have e1 : Tendsto (fun h : ℝ => (h - φ / h * t) / √t) (𝓝[>] 0) atBot := by
    refine Tendsto.atBot_div_const (sqrt_pos.2 ht) ?_
    have a : Tendsto (fun h : ℝ => h) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
    have b : Tendsto (fun h : ℝ => φ * t * h⁻¹) (𝓝[>] 0) atTop := tendsto_inv_nhdsGT_zero.const_mul_atTop (by positivity)
    refine (a.add_atBot (tendsto_neg_atTop_atBot.comp b)).congr fun h => ?_
    simp only [Function.comp]; ring
  have e2 : Tendsto (fun h : ℝ => (h - φ / h * t) ^ 2 / (2 * t)) (𝓝[>] 0) atTop := by
    refine Tendsto.atTop_div_const (by positivity) ?_
    have := (tendsto_pow_atTop two_ne_zero).comp (tendsto_neg_atBot_atTop.comp e1)
    refine (this.atTop_mul_const ht).congr fun h => ?_
    simp only [Function.comp]
    rw [neg_sq, div_pow, sq_sqrt ht.le, div_mul_cancel₀ _ ht.ne']
  have e3 : Tendsto (fun h : ℝ => (h - φ / h * t) ^ 2 / (2 * t)) atTop atTop := by
    refine Tendsto.atTop_div_const (by positivity) ((tendsto_pow_atTop two_ne_zero).comp ?_)
    have b : Tendsto (fun h : ℝ => -(φ * t * h⁻¹)) atTop (𝓝 0) := by simpa using (tendsto_inv_atTop_zero.const_mul (φ * t)).neg
    refine (tendsto_id.atTop_add b).congr fun h => ?_
    simp only [id]; ring
  have near : ∀ {q : ℝ}, 0 < q → ∀ {l : Filter ℝ}, Tendsto (fun h : ℝ => (h - φ / h * t) ^ 2 / (2 * t)) l atTop → ∀ᶠ h in l, exp (-((h - φ / h * t) ^ 2 / (2 * t))) < q := fun hq l k => (tendsto_exp_neg_atTop_nhds_zero.comp k).eventually (gt_mem_nhds hq)
  obtain ⟨α, ⟨a1, a2⟩, a3⟩ := (((near h0 e2).and (e1.eventually (eventually_lt_atBot 0))).and self_mem_nhdsWithin).exists
  have a3 : 0 < α := a3
  obtain ⟨β, ⟨⟨b1, b2⟩, b3⟩, b4⟩ := (((near (by linarith : 0 < 1 - p) e3).and (eventually_ge_atTop (φ * t))).and (eventually_ge_atTop 1)).and (eventually_gt_atTop α) |>.exists
  have b0 : 0 < β := by linarith
  have h2 : α ≤ φ / α * t := by
    by_contra q
    have : 0 ≤ (α - φ / α * t) / √t := div_nonneg (by linarith [not_le.1 q]) (sqrt_nonneg t)
    linarith
  have h3 : φ / β * t ≤ β := by
    rw [div_mul_eq_mul_div, div_le_iff₀ b0]; nlinarith
  have lowest : igSurv (α / (φ / α)) (α ^ 2) t ≤ p := by
    rw [surv_age (by positivity) a3 ht]; exact ((gathers (by positivity) a3 ht).2 h2).trans a1.le
  have highest : p ≤ igSurv (β / (φ / β)) (β ^ 2) t := by
    rw [surv_age (by positivity) b0 ht]; linarith [(gathers (v := φ / β) (by positivity) b0 ht).1 h3]
  have c : ContinuousOn (fun h => igSurv (h / (φ / h)) (h ^ 2) t) (Icc α β) :=
    (surv_continuous ht).comp (f := fun h : ℝ => (φ / h, h)) (fun h hh => by
      have : h ≠ 0 := (a3.trans_le hh.1).ne'
      exact ContinuousAt.continuousWithinAt (by fun_prop (disch := assumption))) fun h hh => ⟨div_pos hφ (a3.trans_le hh.1), a3.trans_le hh.1⟩
  obtain ⟨h, m, e⟩ := intermediate_value_Icc b4.le c ⟨lowest, highest⟩
  exact ⟨h, a3.trans_le m.1, e⟩

/-! ## In the package's parameters -/

variable {mu lam : ℝ} {rows : List Row}

lemma paths (hm : 0 < mu) (hl : 0 < lam) : 0 < √lam / mu ∧ 0 < √lam ∧ √lam / (√lam / mu) = mu ∧ √lam ^ 2 = lam := by
  have := sqrt_pos.2 hl
  exact ⟨by positivity, this, by field_simp, sq_sqrt hl.le⟩

/-- **Lemma 2** of gamma_beta_gompertz.rst for the InverseGaussian. For every InverseGaussian and every age `t` there is another with the same chance to fail by `t`, a lower one by every earlier age, a higher one by every later age, and a higher density at `t`. -/
theorem invgauss_sharper (hm : 0 < mu) (hl : 0 < lam) (ht : 0 < t) : ∃ mu₁ lam₁, 0 < mu₁ ∧ 0 < lam₁ ∧ Sharper (Ioi 0) t (igDens mu lam) (igSurv mu lam) (igDens mu₁ lam₁) (igSurv mu₁ lam₁) := by
  obtain ⟨a, b, c, d⟩ := paths hm hl
  obtain ⟨v₁, h₁, h1, h2, s⟩ := ig_sharper_paths a b ht
  rw [c, d] at s
  exact ⟨h₁ / v₁, h₁ ^ 2, by positivity, by positivity, s⟩

lemma shape_for (hφ : 0 < x) (ht : 0 < t) {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : ∃ mu lam, 0 < mu ∧ 0 < lam ∧ lam / mu = x ∧ igSurv mu lam t = p := by
  obtain ⟨h, hh, e⟩ := scale_for hφ ht h0 h1
  exact ⟨h / (x / h), h ^ 2, by positivity, by positivity, by field_simp, e⟩

/-- The InverseGaussian laws are a family of the kind. -/
lemma invgauss_family : Family (Ioi 0) (fun q : {q : ℝ × ℝ // 0 < q.1 ∧ 0 < q.2} => igDens q.1.1 q.1.2) (fun q => igSurv q.1.1 q.1.2) where
  ages := fun x hx => hx
  start := fun i => by obtain ⟨a, b, c, d⟩ := paths i.2.1 i.2.2; have := surv_start a b; rwa [c, d] at this
  fall := fun i x y hx h => by
    obtain ⟨a, b, c, d⟩ := paths i.2.1 i.2.2
    have hx0 : 0 ≤ x := hx.elim (fun e => e.ge) fun h => le_of_lt h
    have e1 := surv_eq a b hx0
    have e2 := surv_eq a b (hx0.trans h.le)
    rw [c, d] at e1 e2
    have := (cum_range (v := √i.1.2 / i.1.1) b hx0 (WithTop.coe_lt_coe.2 h)).2.1
    linarith
  live := fun i x hx => by
    obtain ⟨a, b, c, d⟩ := paths i.2.1 i.2.2
    have e1 := surv_age a b hx
    rw [c, d] at e1
    rw [e1]; linarith [pas_below (v := √i.1.2 / i.1.1) b hx]
  gone := fun i x hx h => absurd h hx
  dens := fun i x hx => by obtain ⟨a, b, c, d⟩ := paths i.2.1 i.2.2; have := ig_pos a b hx; rwa [c, d] at this
  sharp := fun i t ht => by
    obtain ⟨m, l, h1, h2, s⟩ := invgauss_sharper i.2.1 i.2.2 ht
    exact ⟨⟨(m, l), h1, h2⟩, s⟩
  every := fun t ht p h0 h1 => by
    obtain ⟨m, l, h1, h2, -, e⟩ := shape_for one_pos ht h0 h1
    exact ⟨⟨(m, l), h1, h2⟩, e⟩

/-- **Theorem 1** of gamma_beta_gompertz.rst for the InverseGaussian. If one age `t` explains every row, no InverseGaussian is the best: for each there is a higher one. (But for rows that are all one-sided at `t`: see the two theorems that follow.) -/
theorem invgauss_none_explained (h : ∀ row ∈ rows, row.Plain) (ht : 0 < t) (he : ∀ row ∈ rows, row.ExplainedBy t) (hn : ∃ row ∈ rows, ¬row.OneSidedAt (Ioi 0) t) (hm : 0 < mu) (hl : 0 < lam) :
    ∃ mu₁ lam₁, 0 < mu₁ ∧ 0 < lam₁ ∧ igLogLik rows mu lam < igLogLik rows mu₁ lam₁ := by
  obtain ⟨j, hj⟩ := none_explained invgauss_family (inAges_all h) ht he hn ⟨(mu, lam), hm, hl⟩
  exact ⟨j.1.1, j.1.2, j.2.1, j.2.2, hj⟩

/-- **Theorem 1** of gamma_beta_gompertz.rst for the InverseGaussian: rows that are all one-sided at the same age, and of one kind (no unit is known to have failed, or none is still running). Then no InverseGaussian is the best. -/
theorem invgauss_one_sided_one_kind (h : ∀ row ∈ rows, row.Plain) (ht : 0 < t) (ho : ∀ row ∈ rows, row.OneSidedAt (Ioi 0) t)
    (one : ((rows.map (failWeight (Ioi 0))).sum = 0 ∧ 0 < (rows.map (runWeight (Ioi 0))).sum) ∨ (0 < (rows.map (failWeight (Ioi 0))).sum ∧ (rows.map (runWeight (Ioi 0))).sum = 0)) (hm : 0 < mu) (hl : 0 < lam) :
    ∃ mu₁ lam₁, 0 < mu₁ ∧ 0 < lam₁ ∧ igLogLik rows mu lam < igLogLik rows mu₁ lam₁ := by
  obtain ⟨j, hj⟩ := one_kind invgauss_family (inAges_all h) ht ho one ⟨(mu, lam), hm, hl⟩
  exact ⟨j.1.1, j.1.2, j.2.1, j.2.2, hj⟩

/-- **Theorem 1** of gamma_beta_gompertz.rst for the InverseGaussian, its one exception: every row is one-sided at the same age `t`, and there are rows of both kinds. The best are those by which the share found failed fails by `t`, and there is one of every shape `λ / μ`: a whole curve. -/
theorem invgauss_one_sided_curve (h : ∀ row ∈ rows, row.Plain) (ht : 0 < t) (ho : ∀ row ∈ rows, row.OneSidedAt (Ioi 0) t)
    (hF : 0 < (rows.map (failWeight (Ioi 0))).sum) (hR : 0 < (rows.map (runWeight (Ioi 0))).sum) :
    (∀ φ, 0 < φ → ∃ mu lam, 0 < mu ∧ 0 < lam ∧ lam / mu = φ ∧ igSurv mu lam t = (rows.map (runWeight (Ioi 0))).sum / ((rows.map (failWeight (Ioi 0))).sum + (rows.map (runWeight (Ioi 0))).sum)) ∧
      ∀ mu lam, 0 < mu → 0 < lam → ((∀ mu' lam', 0 < mu' → 0 < lam' → igLogLik rows mu' lam' ≤ igLogLik rows mu lam) ↔
        igSurv mu lam t = (rows.map (runWeight (Ioi 0))).sum / ((rows.map (failWeight (Ioi 0))).sum + (rows.map (runWeight (Ioi 0))).sum)) := by
  refine ⟨fun φ hφ => shape_for hφ ht (by positivity) (by rw [div_lt_one (by linarith)]; linarith), fun mu lam hm hl => ?_⟩
  rw [← both_kinds invgauss_family (inAges_all h) ht ho hF hR ⟨(mu, lam), hm, hl⟩]
  exact ⟨fun k j => k j.1.1 j.1.2 j.2.1 j.2.2, fun k a' b' h1 h2 => k ⟨(a', b'), h1, h2⟩⟩

end Surpyval.GammaBetaGompertzInvGaussOneAge

#print axioms Surpyval.GammaBetaGompertzInvGaussOneAge.invgauss_sharper
#print axioms Surpyval.GammaBetaGompertzInvGaussOneAge.invgauss_none_explained
#print axioms Surpyval.GammaBetaGompertzInvGaussOneAge.invgauss_one_sided_one_kind
#print axioms Surpyval.GammaBetaGompertzInvGaussOneAge.invgauss_one_sided_curve
