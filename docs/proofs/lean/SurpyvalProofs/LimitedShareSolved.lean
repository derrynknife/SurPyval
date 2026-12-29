import SurpyvalProofs.GammaBetaGompertzBetaWays
import SurpyvalProofs.GammaBetaGompertzGamma

/-!
# Theorem 8 of a limited share, with nothing supposed

`docs/proofs/limited_share.rst`, Theorem 8, for the Gamma and the Beta. `LimitedShareGammaBeta.lean` has it on the supposition that the log-likelihood without a limited share goes to minus infinity on every way out of the parameters. That is Theorem 2 of `docs/proofs/gamma_beta_gompertz.rst`: `gamma_ways_out` for the Gamma, whose rows are put into the words of this page here, and `beta_ways_out` for the Beta.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.LimitedShareSolved

open LimitedShareOnePeak LimitedShareOwn LimitedShareFamilies LimitedShareFamiliesMore LimitedShareGather LimitedShareGammaBeta GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzExists GammaBetaGompertzGamma GammaBetaGompertzBetaWays

/-- A failed row as a row of `Definitions.lean`. -/
noncomputable def rowOf (r : Failed × ℝ) : Row := match r.1 with
  | .at x => ⟨.failedAt x, 0, ⊤, r.2⟩
  | .within l u => if 0 < l then ⟨.failedBetween l u, 0, ⊤, r.2⟩ else ⟨.failedBy u, 0, ⊤, r.2⟩

lemma within_ends {l u : ℝ} (h : (Failed.within l u).Legal (Ioi 0)) : l < u ∧ 0 < u := by
  obtain ⟨a, b, hab, hs⟩ := h
  have h1 := hs ⟨le_rfl, hab.le⟩
  have h2 : (0 : ℝ) < a := h1.1
  exact ⟨h1.2.1.trans_le h1.2.2, h2.trans_le h1.2.2⟩

lemma rowOf_plain {r : Failed × ℝ} (h : r.1.Legal (Ioi 0)) (hw : 0 < r.2) : (rowOf r).Plain ∧ (rowOf r).n = r.2 := by
  obtain ⟨r, w⟩ := r
  cases r with
  | «at» x =>
    have hx : (0 : ℝ) < x := h
    exact ⟨⟨⟨hw, le_rfl, hx, le_top⟩, ⟨rfl, rfl⟩, fun _ h => by simp [rowOf] at h⟩, rfl⟩
  | within l u =>
    obtain ⟨h1, h2⟩ := within_ends h
    unfold rowOf; simp only
    split_ifs with hl
    · exact ⟨⟨⟨hw, le_rfl, hl.le, h1, le_top⟩, ⟨rfl, rfl⟩, fun _ h => by simp at h⟩, rfl⟩
    · exact ⟨⟨⟨hw, le_rfl, h2, le_top⟩, ⟨rfl, rfl⟩, fun _ h => by simp at h⟩, rfl⟩

lemma rowOf_chance {r : Failed × ℝ} (h : r.1.Legal (Ioi 0)) {k s : ℝ} (hk : 0 < k) (hs : 0 < s) : lawSeen (gammaDens k s) (gammaSurv k s) (rowOf r) = chanceOf gammaFam (fun m => gammaPDFReal m.1 m.2) (k, s) r.1 := by
  obtain ⟨r, w⟩ := r
  have part : ∀ l u : ℝ, 0 ≤ l → l ≤ u → gammaSurv k s l - gammaSurv k s u = ∫ x in Ioc l u, gammaPDFReal k s x := fun l u hl hlu => by
    have i := (integrable_gammaDens hk hs).mono_set (Ioi_subset_Ioi hl)
    unfold gammaSurv
    rw [← Ioc_union_Ioi_eq_Ioi hlu, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi (i.mono_set Ioc_subset_Ioi_self) (i.mono_set (Ioi_subset_Ioi hlu)), add_sub_cancel_right]
    exact setIntegral_congr_fun measurableSet_Ioc fun x hx => gammaDens_eq (hl.trans hx.1.le)
  cases r with
  | «at» x => exact gammaDens_eq (show (0 : ℝ) < x from h).le
  | within l u =>
    obtain ⟨h1, h2⟩ := within_ends h
    change _ = ∫ x in Ioi (0 : ℝ) ∩ Ioc l u, gammaPDFReal k s x
    unfold rowOf; simp only
    split_ifs with hl
    · change gammaSurv k s l - gammaSurv k s u = _
      rw [part l u hl.le h1.le]; congr 2
      exact (inter_eq_right.mpr (show Ioc l u ⊆ Ioi 0 from fun x hx => hl.trans hx.1)).symm
    · change gammaSurv k s 0 - gammaSurv k s u = _
      rw [part 0 u le_rfl h2.le]; congr 2
      ext x; simp only [mem_Ioc, mem_inter_iff, mem_Ioi]
      constructor
      · rintro ⟨a, b⟩; exact ⟨a, by linarith [not_lt.mp hl], b⟩
      · rintro ⟨a, -, b⟩; exact ⟨a, b⟩

/-- **Theorem 2** of gamma_beta_gompertz.rst for the Gamma, the ways out, in the words of limited_share.rst. -/
theorem gamma_all_ways_out : WaysOut gammaFam quarter fun m => gammaPDFReal m.1 m.2 := by
  intro D hD h2 hn c
  set rows := D.failed.map rowOf with hrows
  have plain : ∀ row ∈ rows, row.Plain := fun row hr => by
    obtain ⟨r, m, rfl⟩ := List.mem_map.mp hr
    exact (rowOf_plain (hD.1 r m).1 (hD.1 r m).2).1
  have two : ∃ row ∈ rows, row.TwoEnded := by
    obtain ⟨⟨r, w⟩, m, h⟩ := h2
    refine ⟨rowOf (r, w), List.mem_map_of_mem m, ?_⟩
    cases r with
    | «at» x => exact Or.inl ⟨x, rfl⟩
    | within l u =>
      have hl : (0 : ℝ) < l := h.1
      exact Or.inr ⟨l, u, by simp [rowOf, hl], hl⟩
  have none : ¬OneAgeExplains rows := by
    rintro ⟨t, ht, he⟩
    refine hn ⟨t, fun r m => ?_⟩
    have := he _ (List.mem_map_of_mem (f := rowOf) m)
    obtain ⟨r, w⟩ := r
    cases r with
    | «at» x => exact le_antisymm this.1 (this.2 (WithTop.coe_lt_top x))
    | within l u =>
      have l1 := (within_ends (hD.1 _ m).1).1
      by_cases hl : 0 < l
      · simp only [rowOf, hl, ite_true] at this
        exact ⟨this.1 hl, this.2 (WithTop.coe_lt_top u)⟩
      · simp only [rowOf, hl, ite_false] at this
        exact ⟨(not_lt.mp hl).trans ht.le, this (WithTop.coe_lt_top u)⟩
  -- the two log-likelihoods
  have same : ∀ m ∈ quarter, failedLik gammaFam (fun m => gammaPDFReal m.1 m.2) D m = gammaLogLik rows m.1 m.2 := fun m hm => by
    unfold gammaLogLik failedLik
    rw [lawLogLik_whole plain (gammaSurv_zero hm.1 hm.2), hrows, List.map_map]
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    simp only [Function.comp]
    rw [rowOf_chance (hD.1 r hr).1 hm.1 hm.2, (rowOf_plain (hD.1 r hr).1 (hD.1 r hr).2).2]
  have t := gamma_ways_out plain two none
  obtain ⟨K, hK, sub⟩ := mem_cocompact.mp (t.eventually (eventually_lt_atBot c))
  refine ⟨(fun p : ℝ × ℝ => (exp p.1, exp (p.1 - p.2))) '' K, ?_, hK.image (by fun_prop), fun m hm hmK => ?_⟩
  · rintro _ ⟨p, -, rfl⟩; exact ⟨exp_pos _, exp_pos _⟩
  · have back : (exp (log m.1), exp (log m.1 - (log m.1 - log m.2))) = m := by rw [sub_sub_cancel, exp_log hm.1, exp_log hm.2]
    have hp : (log m.1, log m.1 - log m.2) ∉ K := fun h => hmK ⟨_, h, back⟩
    have := sub hp
    have : gammaLogLik rows (exp (log m.1)) (exp (log m.1 - (log m.1 - log m.2))) < c := this
    rw [sub_sub_cancel, exp_log hm.1, exp_log hm.2] at this
    rwa [same m hm]

/-- **Theorem 8** of limited_share.rst for the Gamma. If some failed row is an exact failure there is a best answer `(p, k, r)` exactly when no one time explains every failed row; if some failed row is a range with both ends inside the ages, there is one when no one time does. -/
theorem limited_share_gamma_best {D : Data} (hD : D.Legal (Ioi 0)) :
    ((∃ r ∈ D.failed, r.1.Exact) → (HasBest gammaFam quarter (fun m => gammaPDFReal m.1 m.2) D ↔ ¬∃ t, ∀ r ∈ D.failed, r.1.Explained t)) ∧
      ((∃ r ∈ D.failed, r.1.TwoEnded (Ioi 0)) → (¬∃ t, ∀ r ∈ D.failed, r.1.Explained t) → HasBest gammaFam quarter (fun m => gammaPDFReal m.1 m.2) D) :=
  ⟨limited_share_gamma_iff gamma_all_ways_out hD, limited_share_gamma_exists gamma_all_ways_out hD⟩

/-- **Theorem 8** of limited_share.rst for the Beta, the same. -/
theorem limited_share_beta_best {D : Data} (hD : D.Legal (Ioo 0 1)) :
    ((∃ r ∈ D.failed, r.1.Exact) → (HasBest betaFam quarter (fun m => betaPDFReal m.1 m.2) D ↔ ¬∃ t, ∀ r ∈ D.failed, r.1.Explained t)) ∧
      ((∃ r ∈ D.failed, r.1.TwoEnded (Ioo 0 1)) → (¬∃ t, ∀ r ∈ D.failed, r.1.Explained t) → HasBest betaFam quarter (fun m => betaPDFReal m.1 m.2) D) :=
  ⟨limited_share_beta_iff beta_ways_out hD, limited_share_beta_exists beta_ways_out hD⟩

end Surpyval.LimitedShareSolved

#print axioms Surpyval.LimitedShareSolved.gamma_all_ways_out
#print axioms Surpyval.LimitedShareSolved.limited_share_gamma_best
#print axioms Surpyval.LimitedShareSolved.limited_share_beta_best
