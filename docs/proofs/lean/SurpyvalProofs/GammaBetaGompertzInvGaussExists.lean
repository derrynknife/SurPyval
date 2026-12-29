import SurpyvalProofs.GammaBetaGompertzInvGaussEdge

/-!
# When an InverseGaussian has a best answer

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 4, on any rows of which no age explains every one. `edgeLik` is the page's `V`, the log-likelihood at `v = 0`, an infinite mean, which no member has; `rise` is the page's `rise(h)`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzInvGaussExists

open DirectSpacingsLaw DirectSpacingsFit GeneralLogConcave GammaBetaGompertzPassage GammaBetaGompertzPassageLower GammaBetaGompertzPassageBends GammaBetaGompertzPassageRange GammaBetaGompertzInvGauss GammaBetaGompertzInvGaussEdge

variable {v h x : ℝ}

/-- The page's `V(h)`. -/
noncomputable def edgeLik (rows : List Row) (h : ℝ) : ℝ := pasLik rows 0 h

/-- What a row adds to the page's `rise(h)`: 1 where it ends, and `-F₀ / (1 - F₀)` for a unit still running. -/
noncomputable def riseOf (row : Row) (h : ℝ) : ℝ := match row.seen with
  | .running x => -(pas 0 h x / (1 - pas 0 h x))
  | _ => 1

/-- The page's `rise(h)`. -/
noncomputable def rise (rows : List Row) (h : ℝ) : ℝ := (rows.map fun row => row.n * riseOf row h).sum

/-! ## On the edge -/

/-- `F₀(x) = 2 Φ(-h / √x)`. -/
lemma edge_pas (h x : ℝ) : pas 0 h x = 2 * normal.S (h / √x) ∧ turned 0 h x = pas 0 h x / 2 := by
  have e1 : direct 0 h x = normal.S (h / √x) := by unfold direct lo; simp
  have e2 : turned 0 h x = normal.S (h / √x) := by unfold turned hi; simp
  unfold pas; rw [e1, e2]; constructor <;> ring

/-- The law of `log x - 2 log h` on the edge. -/
noncomputable def edgeF (w : ℝ) : ℝ := 2 * normal.S (exp (-(w / 2)))

lemma edge_law : LogConcaveLaw edgeF (fun w => normal.phi (exp (-(w / 2))) * exp (-(w / 2))) (fun w => exp (-w) / 2 - 1 / 2) := by
  have du : ∀ w : ℝ, HasDerivAt (fun w : ℝ => exp (-(w / 2))) (-(exp (-(w / 2)) / 2)) w := fun w => by
    have h1 : HasDerivAt (fun w : ℝ => -(w / 2)) (-(1 / 2)) w := ((hasDerivAt_id w).div_const 2).neg
    exact h1.exp.congr_deriv (by ring)
  have sq : ∀ w : ℝ, exp (-(w / 2)) * exp (-(w / 2)) = exp (-w) := fun w => by rw [← exp_add]; congr 1; ring
  refine ⟨fun w => ?_, fun w => ?_, fun w => mul_pos (normal.phi_pos _) (exp_pos _), fun a b hab => ?_, ?_, ?_⟩
  · refine (((hasDerivAt_S _).comp w (du w)).const_mul 2).congr_deriv ?_
    ring
  · refine (((normal.hasDerivAt_phi _).comp w (du w)).mul (du w)).congr_deriv ?_
    rw [← sq w]; simp only [Function.comp]
    change normal.phi (exp (-(w / 2))) * -exp (-(w / 2)) * -(exp (-(w / 2)) / 2) * exp (-(w / 2)) + normal.phi (exp (-(w / 2))) * -(exp (-(w / 2)) / 2) = _
    ring
  · have := exp_le_exp.2 (neg_le_neg hab); change exp (-b) / 2 - 1 / 2 ≤ exp (-a) / 2 - 1 / 2; linarith
  · have h1 : Tendsto (fun w : ℝ => exp (-(w / 2))) atBot atTop := tendsto_exp_atTop.comp (tendsto_neg_atBot_atTop.comp (tendsto_id.atBot_div_const two_pos))
    exact lim_to ((tendsto_S_top.comp h1).const_mul 2) (by ring)
  · have h1 : Tendsto (fun w : ℝ => exp (-(w / 2))) atTop (𝓝 0) := tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_div_const two_pos))
    have S0 : normal.S 0 = 1 / 2 := by
      have even : normal.mirror.phi = normal.phi := by funext w; rw [normal.mirror_phi, phi_form, phi_form]; congr 2; ring
      have h1 : normal.S 0 = normal.F 0 := by rw [normal.S_eq, neg_zero]; unfold Law.F; rw [even]
      have := normal.F_add_S 0; linarith
    exact lim_to (((cont_S.tendsto 0).comp h1).const_mul 2) (by rw [S0]; ring)

lemma edge_falls : StrictAnti fun w : ℝ => exp (-w) / 2 - 1 / 2 := fun a b hab => by have := exp_lt_exp.2 (neg_lt_neg hab); simp only; linarith

lemma edge_at (hx : 0 < x) (κ : ℝ) : pas 0 (exp κ) x = edgeF (log x - 2 * κ) := by
  rw [(edge_pas _ _).1]; unfold edgeF; congr 2
  rw [show -((log x - 2 * κ) / 2) = κ - log x / 2 by ring, exp_sub, sqrt_eq_rpow, rpow_def_of_pos hx]; congr 2; ring

/-- Every row is strictly concave in `log h` on the edge. -/
lemma edge_row {row : Row} (hr : row.Plain) : StrictConcaveOn ℝ univ fun κ => part row 0 (exp κ) := by
  have line : ∀ {G : ℝ → ℝ} (c : ℝ), StrictConcaveOn ℝ univ G → StrictConcaveOn ℝ univ fun κ => G (c - 2 * κ) := fun {G} c hG => ⟨convex_univ, fun s _ t _ hst a b ha hb hab => by
    have := hG.2 (mem_univ (c - 2 * s)) (mem_univ (c - 2 * t)) (fun h => hst (by linarith)) ha hb hab
    have e : a • (c - 2 * s) + b • (c - 2 * t) = c - 2 * (a • s + b • t) := by simp only [smul_eq_mul]; linear_combination c * hab
    rwa [e] at this⟩
  by_cases hx : ∃ x, row.seen = .failedAt x
  · obtain ⟨x, hx⟩ := hx
    obtain ⟨⟨-, hl0, hl⟩, -, -⟩ := hr
    obtain ⟨seen, l, r, n⟩ := row
    simp only at hx; subst hx
    have x0 : 0 < x := lt_of_le_of_lt hl0 hl.1
    refine ⟨convex_univ, fun s _ t _ hst a b ha hb hab => ?_⟩
    have form : ∀ κ, part ⟨.failedAt x, l, r, n⟩ 0 (exp κ) = κ - exp (2 * κ) / (2 * x) - (log (x * √x) + log (√(2 * π))) := fun κ => by
      change log (pasDens 0 (exp κ) x) = _
      rw [exact_form (exp_pos κ) x0, log_exp, zero_mul, sub_zero, ← exp_natCast_mul]; norm_num
    simp only [form, smul_eq_mul]
    have h1 := strictConvexOn_exp.2 (mem_univ (2 * s)) (mem_univ (2 * t)) (fun h => hst (by linarith)) ha hb hab
    simp only [smul_eq_mul] at h1
    have e : a * (2 * s) + b * (2 * t) = 2 * (a * s + b * t) := by ring
    rw [e] at h1
    have h2 := div_lt_div_of_pos_right h1 (by positivity : 0 < 2 * x)
    rw [add_div, mul_div_assoc, mul_div_assoc] at h2
    generalize log (x * √x) + log √(2 * π) = C
    have : C = a * C + b * C := by rw [← add_mul, hab, one_mul]
    linarith
  · push Not at hx
    obtain ⟨h1, h2, h3, h4⟩ := ends_of hr hx
    have open_end : highEnd row = ⊤ → 0 < lowEnd row := fun ht => h4 ⟨lowEnd row, by_contra fun hc => absurd (h3 hc) (by rw [ht]; exact lt_irrefl _)⟩
    clear h3 h4
    simp only [part_range hx]
    generalize lowEnd row = a at h1 h2 open_end ⊢
    generalize highEnd row = b at h2 open_end ⊢
    rcases eq_or_lt_of_le h1 with rfl | a0
    · induction b with
      | top => exact absurd (open_end rfl) (lt_irrefl _)
      | coe b =>
        have b0 : 0 < b := WithTop.coe_lt_coe.1 h2
        refine (line (log b) (edge_law.log_below_strictConcave edge_falls)).congr fun κ _ => ?_
        rw [cum_zero, cum_age b0, sub_zero, edge_at b0]
    · induction b with
      | top =>
        refine (line (log a) (edge_law.log_above_strictConcave edge_falls)).congr fun κ _ => ?_
        rw [cum_top, cum_age a0, edge_at a0]
      | coe b =>
        have ab : a < b := WithTop.coe_lt_coe.1 h2
        have b0 := a0.trans ab
        refine ⟨convex_univ, fun s _ t _ hst p q hp hq hpq => ?_⟩
        have hl := log_lt_log a0 ab
        have h3 := (edge_law.log_range_strictConcave edge_falls).2 (show (log a - 2 * s, log b - 2 * s) ∈ {q : ℝ × ℝ | q.1 < q.2} by change log a - 2 * s < log b - 2 * s; linarith) (show (log a - 2 * t, log b - 2 * t) ∈ {q : ℝ × ℝ | q.1 < q.2} by change log a - 2 * t < log b - 2 * t; linarith)
          (fun h => hst (by have := congrArg Prod.fst h; simp only at this; linarith)) hp hq hpq
        have e1 : p • (log a - 2 * s, log b - 2 * s) + q • (log a - 2 * t, log b - 2 * t) = (log a - 2 * (p • s + q • t), log b - 2 * (p • s + q • t)) := by
          ext1
          · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; linear_combination (log a) * hpq
          · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; linear_combination (log b) * hpq
        rw [e1] at h3
        simp only [cum_age a0, cum_age b0, edge_at a0, edge_at b0]
        exact h3

/-- **Theorem 4** of gamma_beta_gompertz.rst, its first claim: `V` is strictly concave in `log h`, and highest at one `h₀`. -/
theorem edge_top {rows : List Row} (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) : StrictConcaveOn ℝ univ (fun κ => edgeLik rows (exp κ)) ∧ ∃ h0, 0 < h0 ∧ ∀ k, 0 < k → k ≠ h0 → edgeLik rows k < edgeLik rows h0 := by
  obtain ⟨A, hA, -⟩ := crossed h hno
  have strict : StrictConcaveOn ℝ univ (fun κ => edgeLik rows (exp κ)) := by
    refine ⟨convex_univ, fun s _ t _ hst a b ha hb hab => ?_⟩
    have := List.sum_lt_sum (l := rows) (fun r => a * (r.n * part r 0 (exp s)) + b * (r.n * part r 0 (exp t))) (fun r => r.n * part r 0 (exp (a • s + b • t))) (fun r hr => ?_) ⟨A, hA, ?_⟩
    · rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left] at this
      exact this
    · have := mul_lt_mul_of_pos_left ((edge_row (h r hr)).2 (mem_univ s) (mem_univ t) hst ha hb hab) (h r hr).1.1
      simp only [smul_eq_mul] at this ⊢; linarith
    · have := mul_lt_mul_of_pos_left ((edge_row (h A hA)).2 (mem_univ s) (mem_univ t) hst ha hb hab) (h A hA).1.1
      simp only [smul_eq_mul] at this ⊢; linarith
  refine ⟨strict, ?_⟩
  have K := (half_compact h hno (edgeLik rows 1)).inter_right (isClosed_eq continuous_fst continuous_const : IsClosed {p : ℝ × ℝ | p.1 = 0})
  have cont : ContinuousOn (fun p : ℝ × ℝ => pasLik rows p.1 p.2) ({p : ℝ × ℝ | p ∈ Half ∧ edgeLik rows 1 ≤ pasLik rows p.1 p.2} ∩ {p | p.1 = 0}) := (pasLik_cont h).mono fun p hp => hp.1.1.2
  obtain ⟨z, hz, top⟩ := K.exists_isMaxOn ⟨(0, 1), ⟨⟨le_rfl, one_pos⟩, le_rfl⟩, rfl⟩ cont
  have z1 : z.1 = 0 := hz.2
  have z2 : 0 < z.2 := hz.1.1.2
  have best : ∀ k, 0 < k → edgeLik rows k ≤ edgeLik rows z.2 := fun k hk => by
    have e : pasLik rows z.1 z.2 = edgeLik rows z.2 := by rw [z1]; rfl
    by_cases hc : edgeLik rows 1 ≤ edgeLik rows k
    · have := top (show ((0, k) : ℝ × ℝ) ∈ _ from ⟨⟨⟨le_rfl, hk⟩, hc⟩, rfl⟩)
      rw [← e]; exact this
    · have := hz.1.2; rw [e] at this; linarith [not_le.1 hc]
  refine ⟨z.2, z2, fun k hk hne => ?_⟩
  have hi : Highest (fun κ => edgeLik rows (exp κ)) univ (log z.2) := ⟨mem_univ _, fun κ _ => by simp only [exp_log z2]; exact best _ (exp_pos κ)⟩
  have := GeneralBest.highest_lt strict hi (mem_univ (log k)) (fun hc => hne (log_injOn_pos (mem_Ioi.2 hk) (mem_Ioi.2 z2) hc))
  simpa only [exp_log hk, exp_log z2] using this

end Surpyval.GammaBetaGompertzInvGaussExists
