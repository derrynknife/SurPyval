import SurpyvalProofs.GammaBetaGompertzBetaOneAge

/-!
# When there is a best Beta

Theorem 2 (i) of `docs/proofs/gamma_beta_gompertz.rst` for the Beta: rows of every kind without truncation, one of them an exact failure or a range with two ends between 0 and 1. The ways out are those of `GammaBetaGompertzBetaWays.lean`, which writes a unit still running at `x` as the range from `x` to 1.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzBetaBest

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzBetaLaw GammaBetaGompertzBetaOneAge LimitedShareOwn LimitedShareFamilies LimitedShareFamiliesMore LimitedShareGather LimitedShareGammaBeta

variable {rows : List Row} {a b : ℝ}

/-- An exact failure, or a range with two ends between 0 and 1. -/
def TwoEndedIn (row : Row) : Prop := (∃ x, row.seen = .failedAt x) ∨ ∃ c d, row.seen = .failedBetween c d ∧ 0 < c ∧ d < 1

/-- One age between 0 and 1 explains every row. -/
def OneAgeIn (rows : List Row) : Prop := ∃ t ∈ Ioo (0 : ℝ) 1, ∀ row ∈ rows, row.ExplainedBy t

/-- The row as `LimitedShareGather.lean` writes it: a unit still running is a range that ends at 1. -/
noncomputable def asFailed (row : Row) : Failed := match row.seen with
  | .failedAt x => .at x
  | _ => .within (ends row).1 (ends row).2

noncomputable def asData (rows : List Row) : Data := ⟨rows.map fun row => (asFailed row, row.n), []⟩

lemma range_same (ha : 0 < a) (hb : 0 < b) {l r : ℝ} (hr : r ≤ 1) (hl : 0 ≤ l) : (∫ x in Ioo l r, betaDens a b x) = ∫ x in Ioo 0 1 ∩ Ioc l r, betaDens a b x := by
  rw [← integral_Ioc_eq_integral_Ioo]
  exact setIntegral_eq_of_subset_of_forall_sdiff_eq_zero measurableSet_Ioc inter_subset_right fun y hy => dens_outside fun h => hy.2 ⟨h, hy.1⟩

lemma chance_same {row : Row} (h : InUnit row) (ha : 0 < a) (hb : 0 < b) : lawSeen (betaDens a b) (betaSurv a b) row = chanceOf betaFam (fun m => ProbabilityTheory.betaPDFReal m.1 m.2) (a, b) (asFailed row) := by
  have hv : (a, b) ∈ Both := ⟨ha, hb⟩
  have hp := h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩, hu⟩ := h
  cases seen with
  | failedAt x => rfl
  | running x =>
    change betaSurv a b x = ∫ y in Ioo 0 1 ∩ Ioc x 1, betaDens a b y
    rw [← range_same ha hb le_rfl hl.1, ← surv_from hv hl.1]
  | failedBy x =>
    change betaSurv a b 0 - betaSurv a b x = ∫ y in Ioo 0 1 ∩ Ioc 0 (min x 1), betaDens a b y
    rw [← range_same ha hb (min_le_right _ _) le_rfl, ← surv_diff hv le_rfl hl.1.le]
  | failedBetween c d =>
    change betaSurv a b c - betaSurv a b d = ∫ y in Ioo 0 1 ∩ Ioc c (min d 1), betaDens a b y
    rw [← range_same ha hb (min_le_right _ _) hl.1, ← surv_diff hv hl.1 hl.2.1.le]

/-- The package's log-likelihood is the one of which the ways out are known. -/
lemma lik_same (h : ∀ row ∈ rows, InUnit row) (ha : 0 < a) (hb : 0 < b) : betaLogLik rows a b = failedLik betaFam (fun m => ProbabilityTheory.betaPDFReal m.1 m.2) (asData rows) (a, b) := by
  unfold betaLogLik failedLik asData
  rw [lawLogLik_whole (fun row hr => (h row hr).1) (surv_one ha hb), List.map_map]
  refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
  simp only [Function.comp]; rw [chance_same (h row hr) ha hb]

lemma legal_same {row : Row} (h : InUnit row) : (asFailed row).Legal (Ioo 0 1) := by
  by_cases hx : isExact row = true
  · obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩, hu⟩ := h
    cases seen with
    | failedAt x => exact ⟨hl.1, hu⟩
    | running x => cases hx
    | failedBy x => cases hx
    | failedBetween c d => cases hx
  · obtain ⟨h1, h2, h3⟩ := ends_inside h (by simpa using hx)
    have e : asFailed row = .within (ends row).1 (ends row).2 := by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt x => exact absurd rfl hx
      | running x => rfl
      | failedBy x => rfl
      | failedBetween c d => rfl
    rw [e]
    refine ⟨(2 * (ends row).1 + (ends row).2) / 3, ((ends row).1 + 2 * (ends row).2) / 3, by linarith, fun x hx => ?_⟩
    simp only [mem_Icc] at hx
    exact ⟨⟨by linarith [hx.1], by linarith [hx.2]⟩, by linarith [hx.1], by linarith [hx.2]⟩

/-- An age that explains the ranges, inside, explains the rows. -/
lemma explained_same {row : Row} (h : InUnit row) {t : ℝ} (ht : (asFailed row).Explained t) : row.ExplainedBy t := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩, hu⟩ := h
  cases seen with
  | failedAt x => have : x = t := ht
                  subst this; exact ⟨le_rfl, fun _ => le_rfl⟩
  | running x => exact fun _ => ht.1
  | failedBy x => exact fun _ => ht.2.trans (min_le_left _ _)
  | failedBetween c d => exact ⟨fun _ => ht.1, fun _ => ht.2.trans (min_le_left _ _)⟩

lemma two_same {row : Row} (h : InUnit row) (h2 : TwoEndedIn row) : (asFailed row).TwoEnded (Ioo 0 1) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨-, -, hl⟩, -, -⟩, -⟩ := h
  rcases h2 with ⟨x, e⟩ | ⟨c, d, e, hc, hd⟩
  · simp only at e; subst e; trivial
  · simp only at e; subst e
    have e1 : asFailed ⟨.failedBetween c d, l, r, n⟩ = .within c d := by
      change Failed.within c (min d 1) = _; rw [min_eq_left hd.le]
    rw [e1]
    have := hl.2.1
    exact ⟨⟨hc, by linarith⟩, by linarith, hd⟩

lemma lik_cont (h : ∀ row ∈ rows, InUnit row) : ContinuousOn (fun v : ℝ × ℝ => betaLogLik rows v.1 v.2) Both := by
  refine ContinuousOn.congr ?_ fun v hv => beta_lik h hv
  induction rows with
  | nil => simpa using continuousOn_const
  | cons row rest ih =>
    simp only [List.map_cons, List.sum_cons]
    exact ((((rowMass_convex (h row (by simp))).continuousOn both_open).sub logB_cont).const_smul row.n).add (ih fun q hq => h q (by simp [hq]))

/-- **Theorem 2 (i)** of gamma_beta_gompertz.rst for the Beta, the ways out: outside some closed and bounded set of `a, b > 0` the log-likelihood is below any number. -/
theorem beta_ways (h : ∀ row ∈ rows, InUnit row) (htwo : ∃ row ∈ rows, TwoEndedIn row) (hno : ¬OneAgeIn rows) (c : ℝ) : ∃ K ⊆ Both, IsCompact K ∧ ∀ v ∈ Both, v ∉ K → betaLogLik rows v.1 v.2 < c := by
  have hD : (asData rows).Legal betaFam.X := ⟨fun r hr => by
    obtain ⟨row, hm, rfl⟩ := List.mem_map.1 hr; exact ⟨legal_same (h row hm), (h row hm).1.1.1⟩, fun c hc => absurd hc List.not_mem_nil⟩
  obtain ⟨row, hrow, two⟩ := htwo
  have m0 : (asFailed row, row.n) ∈ (asData rows).failed := List.mem_map.2 ⟨row, hrow, rfl⟩
  have two' := two_same (h row hrow) two
  obtain ⟨K, hK, cK, low⟩ := GammaBetaGompertzBetaWays.beta_ways_out (asData rows) hD ⟨_, m0, two'⟩ (by
    rintro ⟨t, ht⟩
    refine hno ⟨t, ?_, fun q hq => explained_same (h q hq) (ht _ (List.mem_map.2 ⟨q, hq, rfl⟩))⟩
    have k := ht _ m0
    have leg := legal_same (h row hrow)
    simp only at k
    generalize asFailed row = f at k two' leg
    cases f with
    | «at» x => have : x = t := k
                subst this; exact leg
    | within l r => exact ⟨two'.1.1.trans_le k.1, k.2.trans_lt two'.2.2⟩) c
  exact ⟨K, hK, cK, fun v hv hn => by rw [lik_same h hv.1 hv.2]; exact low v hv hn⟩

/-- **Theorem 2 (i)** of gamma_beta_gompertz.rst for the Beta. Rows of every kind without truncation, one of them an exact failure or a range with two ends between 0 and 1: there is a best Beta exactly when no age explains every row. -/
theorem beta_best_iff (h : ∀ row ∈ rows, InUnit row) (htwo : ∃ row ∈ rows, TwoEndedIn row) :
    (∃ a b, 0 < a ∧ 0 < b ∧ ∀ a' b', 0 < a' → 0 < b' → betaLogLik rows a' b' ≤ betaLogLik rows a b) ↔ ¬OneAgeIn rows := by
  constructor
  · rintro ⟨a, b, ha, hb, best⟩ ⟨t, ht, he⟩
    obtain ⟨row, hrow, h2⟩ := htwo
    have hn : ¬row.OneSidedAt (Ioo 0 1) t := by
      have p := (h row hrow).1.1.2.2
      obtain ⟨seen, l, r, n⟩ := row
      rcases h2 with ⟨x, e⟩ | ⟨c, d, e, hc, hd⟩
      · simp only at e; subst e; exact id
      · simp only at e; subst e
        have hcd : c < d := p.2.1
        exact fun q => hcd.ne ((q.1 ⟨hc, by linarith⟩).trans (q.2 ⟨by linarith, hd⟩).symm)
    obtain ⟨a₁, b₁, h1, h2, lt⟩ := beta_none_explained h ht he ⟨row, hrow, hn⟩ ha hb
    exact absurd (best a₁ b₁ h1 h2) (not_le.2 lt)
  · intro hno
    obtain ⟨v, hv, top⟩ := top_of_ways (z := (1, 1)) (lik_cont h) ⟨one_pos, one_pos⟩ (beta_ways h htwo hno)
    exact ⟨v.1, v.2, hv.1, hv.2, fun a' b' h1 h2 => top (a', b') ⟨h1, h2⟩⟩

end Surpyval.GammaBetaGompertzBetaBest

#print axioms Surpyval.GammaBetaGompertzBetaBest.beta_ways
#print axioms Surpyval.GammaBetaGompertzBetaBest.beta_best_iff
