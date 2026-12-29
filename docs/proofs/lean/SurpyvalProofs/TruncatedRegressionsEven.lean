import SurpyvalProofs.TruncatedRegressionsCurve
import SurpyvalProofs.NoWindows

/-!
# The best law whose hazard is constant in the log of the age

The first sentence of Theorem 15 (a) of `docs/proofs/truncated_regressions.rst`, for the Weibull: no window has an upper end, every unit came late, the covariates have full rank and none of their mixes is as in Theorem 6 (b)
(`NotSeparated`). Then the log-likelihood at the shape 0 is strictly concave in the constant and the coefficients (`edge_strictly_concave`) and has one highest point (`edge_one_best`). The second sentence, that there is a best answer exactly if some
regression reaches it, is `ph_best_iff_reaches_edge`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ} {rows : List (PHRow p)}

/-- The log-likelihood of the edge in `LateEntryAny.lean` is the one at the shape 0 here. -/
lemma edgeAny_adds (ht : ∀ r ∈ rows, r.row.r = ⊤) (c : ℝ) (kappa : Fin p → ℝ) : edgeAny rows c kappa = allAdds rows (0, c, kappa) := by
  unfold edgeAny allAdds
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  have ht := ht r hr
  obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
  simp only at ht
  subst ht
  cases seen <;> simp only [Row.failed, Row.found, Row.last, Row.lived, Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, atRow, cum, ite_true, log_exp] <;> ring

/-- One row at the shape 0, along a segment. -/
lemma row_bends {row : Row} (h : row.Legal) (ht : row.r = ⊤) (hl : 0 < row.l) {x y a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * row.adds 0 (exp x) + b * row.adds 0 (exp y) ≤ row.adds 0 (exp (a * x + b * y)) ∧ (x ≠ y → row.Says → a * row.adds 0 (exp x) + b * row.adds 0 (exp y) < row.adds 0 (exp (a * x + b * y))) := by
  by_cases hxy : x = y
  · subst hxy
    have : a * x + b * x = x := by rw [← add_mul, hab, one_mul]
    rw [this, ← add_mul, hab, one_mul]
    exact ⟨le_rfl, fun h => absurd rfl h⟩
  have e1 : exp (a * x + b * y) < a * exp x + b * exp y := by
    have := strictConvexOn_exp.2 (mem_univ x) (mem_univ y) hxy ha hb hab; simpa [smul_eq_mul] using this
  -- the log of a chance to fail
  have e2 : ∀ c, 0 < c → a * log (1 - exp (-(exp x * c))) + b * log (1 - exp (-(exp y * c))) < log (1 - exp (-(exp (a * x + b * y) * c))) := fun c hc => by
    have k := strictConcave_logF.2 (mem_univ (x + log c)) (mem_univ (y + log c)) (fun h => hxy (by linarith)) ha hb hab
    simp only [smul_eq_mul] at k
    have e : a * (x + log c) + b * (y + log c) = a * x + b * y + log c := by linear_combination (log c) * hab
    rw [e] at k
    simpa only [exp_add _ (log c), exp_log hc] using k
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have form : ∀ u, row.adds 0 (exp u) = row.n * (row.exact * (u - log row.aliveAt) - exp u * cum row.l row.aliveAt 0 + onEnd (fun q => log (1 - exp (-(exp u * cum row.aliveAt q 0)))) row.goneBy) := fun u => by
    unfold Row.adds; rw [ht, log_exp]; simp only [onEnd]; ring
  have c1 : 0 ≤ cum row.l row.aliveAt 0 := by
    rcases eq_or_lt_of_le hls with e | e
    · rw [← e, cum_self]
    · exact (cum_pos_edge hl0 e le_rfl (Or.inl hl)).le
  have last : a * onEnd (fun q => log (1 - exp (-(exp x * cum row.aliveAt q 0)))) row.goneBy + b * onEnd (fun q => log (1 - exp (-(exp y * cum row.aliveAt q 0)))) row.goneBy ≤
      onEnd (fun q => log (1 - exp (-(exp (a * x + b * y) * cum row.aliveAt q 0)))) row.goneBy ∧ (row.goneBy ≠ ⊤ → a * onEnd (fun q => log (1 - exp (-(exp x * cum row.aliveAt q 0)))) row.goneBy +
      b * onEnd (fun q => log (1 - exp (-(exp y * cum row.aliveAt q 0)))) row.goneBy < onEnd (fun q => log (1 - exp (-(exp (a * x + b * y) * cum row.aliveAt q 0)))) row.goneBy) := by
    generalize hq : row.goneBy = q at hstop
    induction q with
    | top => exact ⟨by simp [onEnd], fun h => absurd rfl h⟩
    | coe q =>
      have := e2 _ (cum_pos_edge (hl0.trans hls) (WithTop.coe_lt_coe.1 hstop) le_rfl (Or.inl (hl.trans_le hls)))
      exact ⟨this.le, fun _ => this⟩
  have mid := mul_le_mul_of_nonneg_right e1.le c1
  rw [form, form, form]
  have split : row.n * (row.exact * (a * x + b * y - log row.aliveAt) - exp (a * x + b * y) * cum row.l row.aliveAt 0 + onEnd (fun q => log (1 - exp (-(exp (a * x + b * y) * cum row.aliveAt q 0)))) row.goneBy) -
      (a * (row.n * (row.exact * (x - log row.aliveAt) - exp x * cum row.l row.aliveAt 0 + onEnd (fun q => log (1 - exp (-(exp x * cum row.aliveAt q 0)))) row.goneBy)) +
        b * (row.n * (row.exact * (y - log row.aliveAt) - exp y * cum row.l row.aliveAt 0 + onEnd (fun q => log (1 - exp (-(exp y * cum row.aliveAt q 0)))) row.goneBy))) =
      row.n * (((a * exp x + b * exp y) * cum row.l row.aliveAt 0 - exp (a * x + b * y) * cum row.l row.aliveAt 0) + (onEnd (fun q => log (1 - exp (-(exp (a * x + b * y) * cum row.aliveAt q 0)))) row.goneBy -
        (a * onEnd (fun q => log (1 - exp (-(exp x * cum row.aliveAt q 0)))) row.goneBy + b * onEnd (fun q => log (1 - exp (-(exp y * cum row.aliveAt q 0)))) row.goneBy))) := by
    linear_combination (row.n * row.exact * log row.aliveAt) * hab
  constructor
  · refine sub_nonneg.1 ?_
    rw [split]; exact mul_nonneg hn.le (by linarith [last.1])
  · intro _ hsay
    refine sub_pos.1 ?_
    rw [split]
    refine mul_pos hn ?_
    by_cases hs : row.StartsInside
    · have := mul_lt_mul_of_pos_right e1 (cum_pos_edge hl0 (startsInside_lt hs) le_rfl (Or.inl hl))
      linarith [last.1]
    · have hg : row.goneBy ≠ ⊤ := by
        obtain ⟨seen, l, r', n⟩ := row
        cases seen with
        | failedAt q => exact absurd h.2.2.1 hs
        | running q => exact absurd hsay hs
        | failedBy q => exact WithTop.coe_ne_top
        | failedBetween q q' => exact WithTop.coe_ne_top
      linarith [last.2 hg]

/-- **Theorem 15 (a)** of truncated_regressions.rst: at the shape 0 the log-likelihood is strictly concave in the constant and the coefficients. -/
theorem edge_strictly_concave (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hl : ∀ r ∈ rows, 0 < r.row.l) (hk : FullRank rows) : StrictConcaveOn ℝ univ fun k : ℝ × (Fin p → ℝ) => edgeAny rows k.1 k.2 := by
  refine ⟨convex_univ, fun u _ v _ huv a b ha hb hab => ?_⟩
  simp only [edgeAny_adds ht, smul_eq_mul]
  have e : ∀ r : PHRow p, atRow r ((a • u + b • v).1, (a • u + b • v).2) = a * atRow r u + b * atRow r v := fun r => by
    have : ((a • u + b • v).1, (a • u + b • v).2) = a • u + b • v := rfl
    rw [this, atRow_add, atRow_smul, atRow_smul]
  have some_row : ∃ r ∈ rows, r.row.Says ∧ atRow r u ≠ atRow r v := by
    by_contra hn
    push Not at hn
    have := hk (u - v).1 (u - v).2 fun r hr hs => by
      have k : atRow r (u - v) = 0 := by rw [sub_eq_add_neg, atRow_add, ← neg_one_smul ℝ v, atRow_smul, hn r hr hs]; ring
      exact k
    exact huv (sub_eq_zero.1 (Prod.ext this.1 this.2))
  obtain ⟨r0, m0, s0, n0⟩ := some_row
  unfold allAdds
  rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
  refine List.sum_lt_sum _ _ (fun r hr => ?_) ⟨r0, m0, ?_⟩
  · rw [e]; exact (row_bends (h r hr) (ht r hr) (hl r hr) ha hb hab).1
  · rw [e]; exact (row_bends (h r0 m0) (ht r0 m0) (hl r0 m0) ha hb hab).2 n0 s0

/-- **Theorem 15 (a)** of truncated_regressions.rst: and it has one highest point. -/
theorem edge_one_best (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hl : ∀ r ∈ rows, 0 < r.row.l) (hs : NotSeparated rows) :
    ∃ k : ℝ × (Fin p → ℝ), ∀ k' : ℝ × (Fin p → ℝ), edgeAny rows k'.1 k'.2 ≤ edgeAny rows k.1 k.2 ∧ (k' ≠ k → edgeAny rows k'.1 k'.2 < edgeAny rows k.1 k.2) := by
  have hl' : ∀ r ∈ rows, 0 < r.row.l ∨ (0 : ℝ) < 0 := fun r hr => Or.inl (hl r hr)
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  -- points whose values tend to the least upper bound
  choose k hk using fun m : ℕ => exists_lt_of_lt_ciSup (show curveAt rows 0 - exp (-(m : ℝ)) < ⨆ k : ℝ × (Fin p → ℝ), allAdds rows (0, k) from sub_lt_self _ (exp_pos _))
  choose b hbp hbn hbv using fun m : ℕ => shape_near h le_rfl hl' (k m) (exp_pos (-(m : ℝ)))
  have z : Tendsto (fun m : ℕ => exp (-(m : ℝ))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp tendsto_natCast_atTop_atTop
  have hb0 : Tendsto b atTop (𝓝 0) := by
    have := squeeze_zero_norm (fun T => (Real.norm_eq_abs _).trans_le (hbn T).le) z
    simpa using this
  set U : Ultrafilter ℕ := Ultrafilter.of atTop
  have hU : (U : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
  choose L hL using fun r : PHRow p => limit_exists U fun m => atRow r (k m)
  have key := sum_cases (U := (U : Filter ℕ)) (l := rows) (F := fun r m => r.row.adds (b m) (exp (atRow r (k m))))
    (G := fun r => r.row.middleValue 0 (L r)) (good := fun r => (r.row.StartsInside → L r ≠ ⊤) ∧ (r.row.EndsOpen → L r ≠ ⊥)) (by
      intro r hr
      by_cases hg : (r.row.StartsInside → L r ≠ ⊤) ∧ (r.row.EndsOpen → L r ≠ ⊥)
      · exact Or.inl ⟨hg, Row.middle_limit (h r hr) (hb0.mono_left hU) (Eventually.of_forall hbp) le_rfl (hl' r hr) (hL r) hg.1 hg.2⟩
      · exact Or.inr (Row.middle_falls (h r hr) (hb0.mono_left hU) (Eventually.of_forall hbp) le_rfl (hl' r hr) (hL r) (by tauto)))
  rcases key with key | ⟨good, -⟩
  · exfalso
    obtain ⟨m, hm⟩ := (key.eventually_lt_atBot (curveAt rows 0 - 2)).exists
    have k1 := (abs_lt.1 (hbv m)).1
    have k2 := hk m
    have k3 : exp (-(m : ℝ)) ≤ 1 := exp_le_one_iff.2 (by have := Nat.cast_nonneg (α := ℝ) m; linarith)
    have hm : allAdds rows (b m, k m) < curveAt rows 0 - 2 := hm
    linarith
  -- the way behind them pushes no unit against its row, so it is 0
  obtain ⟨⟨v, hv⟩, -⟩ := way_behind (U := (U : Filter ℕ)) (a := fun r : {r // r ∈ rows} => atRowL r.1) (w := fun m => k m) (L := fun r => L r.1) fun r => hL r.1
  have hv' : ∀ r ∈ rows, (L r = ⊤ → 0 < atRow r v) ∧ (L r = ⊥ → atRow r v < 0) ∧ (L r ≠ ⊥ → L r ≠ ⊤ → atRow r v = 0) := fun r hr => hv ⟨r, hr⟩
  have v0 := hs v.1 v.2 fun r hr => by
    obtain ⟨h1, h2, h3⟩ := hv' r hr
    refine ⟨fun hi => ?_, fun hi => ?_⟩
    · show atRow r v ≤ 0
      by_cases hbot : L r = ⊥
      · exact (h2 hbot).le
      · exact (h3 hbot ((good r hr).1 hi)).le
    · show 0 ≤ atRow r v
      by_cases hT : L r = ⊤
      · exact (h1 hT).le
      · exact (h3 ((good r hr).2 ⟨hi, ht r hr⟩) hT).ge
  have zero : ∀ r, atRow r v = 0 := fun r => by show v.1 + v.2 ⬝ᵥ r.z = 0; rw [v0.1, v0.2, zero_dotProduct, add_zero]
  have fin : ∀ r ∈ rows, L r ≠ ⊥ ∧ L r ≠ ⊤ := fun r hr => ⟨fun hb => absurd (zero r) ((hv' r hr).2.1 hb).ne, fun hT => absurd (zero r) ((hv' r hr).1 hT).ne'⟩
  obtain ⟨k0, hk0⟩ := point_tendsto (U := (U : Filter ℕ)) (a := fun r : {r // r ∈ rows} => atRowL r.1) (w := fun m => k m)
    (fun r => ⟨_, (tendsto_real_of (hL r.1)).2.2 (fin r.1 r.2).1 (fin r.1 r.2).2⟩) (fun v hv => by
      have := hs.fullRank v.1 v.2 fun r hr _ => hv ⟨r, hr⟩
      exact Prod.ext this.1 this.2)
  have lim : Tendsto (fun m => allAdds rows (0, k m)) U (𝓝 (allAdds rows (0, k0))) := by
    unfold allAdds
    refine tendsto_list_sum rows fun r hr => Row.adds_continuous (h r hr) tendsto_const_nhds le_rfl (hl' r hr) ((continuous_exp.tendsto _).comp (((atRow_continuous r).tendsto k0).comp hk0)) (exp_pos _)
  have top : curveAt rows 0 ≤ allAdds rows (0, k0) := by
    have k1 := (z.mono_left hU).const_sub (curveAt rows 0)
    rw [sub_zero] at k1
    exact le_of_tendsto_of_tendsto' k1 lim fun m => (hk m).le
  have best : ∀ k' : ℝ × (Fin p → ℝ), edgeAny rows k'.1 k'.2 ≤ edgeAny rows k0.1 k0.2 := fun k' => by
    rw [edgeAny_adds ht, edgeAny_adds ht]; exact (le_curveAt h le_rfl hl' k').trans top
  refine ⟨k0, fun k' => ⟨best k', fun hne => lt_of_le_of_ne (best k') fun e => ?_⟩⟩
  have c := (edge_strictly_concave h ht hl hs.fullRank).2 (mem_univ k') (mem_univ k0) hne (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  have c2 := best ((1 / 2 : ℝ) • k' + (1 / 2 : ℝ) • k0)
  simp only [smul_eq_mul] at c
  linarith

#print axioms edge_strictly_concave
#print axioms edge_one_best

end Surpyval
