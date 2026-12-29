import SurpyvalProofs.TruncatedRegressionsNormalRates

/-!
# Every limit, normal law

Theorem 20 of `docs/proofs/truncated_regressions.rst`: where the likelihood of a normal regression can run off to (`normal_runs_off`), that each of these limits is reached (`normal_limits_reached`), and
that there is a best answer exactly if some regression is at least as high as all of them (`normal_best_iff_reaches`).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {X : Type*}

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- An *exponential way*, `h = 0` included. -/
def IsExpWay (rows : ι → LineRow) (x : ι → Fin p → ℝ) (h : Fin p → ℝ) : Prop := ∀ i, RateFits (rows i) (x i ⬝ᵥ h)

/-- Its limit at `k`. -/
noncomputable def expWayLimit (rows : ι → LineRow) (x : ι → Fin p → ℝ) (h k : Fin p → ℝ) : ℝ := ∑ i, (rows i).n * rateTerm (rows i) (x i ⬝ᵥ h) (x i ⬝ᵥ k)

/-- `v` is a limit of an exponential way at some `k`, or of a steep way (a rule that explains every row). -/
def NormalLimit (rows : ι → LineRow) (x : ι → Fin p → ℝ) (v : ℝ) : Prop :=
  (∃ h k, IsExpWay rows x h ∧ v = expWayLimit rows x h k) ∨ ∃ γ k, RuleExplains rows x γ ∧ v = steepLimit normF rows x γ k

/-- The log-likelihood of the normal law. -/
noncomputable abbrev normLik (rows : ι → LineRow) (x : ι → Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : ℝ := lawLik normF normDens rows x θ

omit [Fintype ι] in
lemma rateTerm_same {row : LineRow} {H : ℝ} (h : ¬(row.l = ⊥ ∧ row.r = ⊤) ∨ H ≠ 0) (m m' : ℝ) : rateTerm row H m = rateTerm row H m' := by
  unfold rateTerm
  by_cases hw : row.l = ⊥ ∧ row.r = ⊤
  · have := h.resolve_left (not_not.2 hw)
    rw [ite_eq_left hw, ite_eq_left hw, ite_eq_right this, ite_eq_right this]
  · rw [ite_eq_right hw, ite_eq_right hw]

omit [Fintype ι] in
/-- A term is at most a number that `μ` has no part in. -/
lemma rateTerm_below (row : LineRow) (H : ℝ) : ∃ K : ℝ, ∀ m, rateTerm row H m ≤ K := by
  by_cases hw : row.l = ⊥ ∧ row.r = ⊤
  · refine ⟨0, fun m => ?_⟩
    have a := normal_is_law.F_pos m; have c := normal_is_law.F_lt_one m
    unfold rateTerm
    rw [ite_eq_left hw]
    split_ifs
    · exact log_nonpos a.le c.le
    · exact log_nonpos (by linarith) (by linarith)
    · exact le_rfl
  · exact ⟨rateTerm row H 0, fun m => (rateTerm_same (Or.inl hw) m 0).le⟩

omit [Fintype ι] in
/-- One row, `b → 0` and `b μ → H`. -/
lemma rate_row {U : Filter X} [U.NeBot] {μ b : X → ℝ} (hp : ∀ᶠ t in U, 0 < b t) (hb : Tendsto b U (𝓝 0)) {H : ℝ} (hH : Tendsto (fun t => b t * μ t) U (𝓝 H)) {row : LineRow} (hr : row.Legal)
    (hsay : row.Says) {M : EReal} (hM : Tendsto (fun t => ((μ t : ℝ) : EReal)) U (𝓝 M)) :
    (RateFits row H ∧ (H = 0 → Stays row M) → Tendsto (fun t => rowTerm normF normDens row (μ t) (b t) - rateTerm row H (μ t)) U (𝓝 0)) ∧
      (¬(RateFits row H ∧ (H = 0 → Stays row M)) → Tendsto (fun t => rowTerm normF normDens row (μ t) (b t)) U atBot) := by
  by_cases hw : row.l = ⊥ ∧ row.r = ⊤
  · exact rate_free hp hb hH hr hsay hw hM
  · obtain ⟨k1, k2⟩ := rate_window hp hb hH hr hw 0
    refine ⟨fun h => ?_, fun h => k2 fun h' => h ⟨h', fun _ => fun hh => absurd hh hw⟩⟩
    have := (k1 h.1).sub_const (rateTerm row H 0)
    rw [sub_self] at this
    exact this.congr fun t => by rw [rateTerm_same (Or.inl hw) (μ t) 0]

/-! ## Each limit is reached -/

lemma normal_limit_reached (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) {v : ℝ} (hv : NormalLimit rows x v) :
    ∃ e : ℕ → (Fin p → ℝ) × ℝ, (∀ m, 0 < (e m).2) ∧ Tendsto (fun m => normLik rows x (e m)) atTop (𝓝 v) := by
  rcases hv with ⟨h, k, hh, rfl⟩ | ⟨γ, k, hγ, rfl⟩
  · -- along `(h / b + k, b)`, `b → 0`
    set b : ℕ → ℝ := fun m => 1 / ((m : ℝ) + 1) with hb
    have b0 : ∀ m, 0 < b m := fun m => by simp only [hb]; positivity
    have bl : Tendsto b atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
    refine ⟨fun m => ((b m)⁻¹ • h + k, b m), b0, tendsto_sum_fin fun i => ?_⟩
    have e : ∀ m, x i ⬝ᵥ ((b m)⁻¹ • h + k) = (b m)⁻¹ * (x i ⬝ᵥ h) + x i ⬝ᵥ k := fun m => by rw [dotProduct_add, dotProduct_smul, smul_eq_mul]
    simp only [e]
    have inv : Tendsto (fun m => (b m)⁻¹) atTop atTop := tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨bl, Eventually.of_forall b0⟩)
    have hH : Tendsto (fun m => b m * ((b m)⁻¹ * (x i ⬝ᵥ h) + x i ⬝ᵥ k)) atTop (𝓝 (x i ⬝ᵥ h)) := by
      have := (bl.mul_const (x i ⬝ᵥ k)).const_add (x i ⬝ᵥ h)
      rw [zero_mul, add_zero] at this
      exact this.congr fun m => by rw [mul_add, mul_inv_cancel_left₀ (b0 m).ne']
    -- where the predictor goes
    obtain ⟨M, hM, stay⟩ : ∃ M : EReal, Tendsto (fun m => (((b m)⁻¹ * (x i ⬝ᵥ h) + x i ⬝ᵥ k : ℝ) : EReal)) atTop (𝓝 M) ∧ (x i ⬝ᵥ h = 0 → Stays (rows i) M) := by
      rcases lt_trichotomy (x i ⬝ᵥ h) 0 with c | c | c
      · exact ⟨⊥, EReal.tendsto_coe_nhds_bot_iff.2 (tendsto_atBot_add_const_right _ _ (inv.atTop_mul_const_of_neg c)), fun e => absurd e c.ne⟩
      · refine ⟨((x i ⬝ᵥ k : ℝ) : EReal), ?_, fun _ _ => ⟨fun _ => EReal.coe_ne_top _, fun _ => EReal.coe_ne_bot _⟩⟩
        rw [c]; simp only [mul_zero, zero_add]; exact tendsto_const_nhds
      · exact ⟨⊤, EReal.tendsto_coe_nhds_top_iff.2 (tendsto_atTop_add_const_right _ _ (inv.atTop_mul_const c)), fun e => absurd e c.ne'⟩
    have key := (rate_row (Eventually.of_forall b0) bl hH (hr i) (hsay i) hM).1 ⟨hh i, stay⟩
    have term : ∀ m, rateTerm (rows i) (x i ⬝ᵥ h) ((b m)⁻¹ * (x i ⬝ᵥ h) + x i ⬝ᵥ k) = rateTerm (rows i) (x i ⬝ᵥ h) (x i ⬝ᵥ k) := fun m => by
      by_cases c : x i ⬝ᵥ h = 0
      · rw [c, mul_zero, zero_add]
      · exact rateTerm_same (Or.inr c) _ _
    simp only [term] at key
    have := key.add_const (rateTerm (rows i) (x i ⬝ᵥ h) (x i ⬝ᵥ k))
    rw [zero_add] at this
    exact this.congr fun m => by ring
  · have := (steep_reached norm_tame.toPeaked hr (hx ⟨γ, hγ⟩) hγ k).comp (tendsto_atTop_add_const_right atTop (1 : ℝ) tendsto_natCast_atTop_atTop)
    exact ⟨fun m => (k - ((m : ℝ) + 1) • γ, (m : ℝ) + 1), fun m => by positivity, this⟩

/-- **Theorem 20 (a)** of truncated_regressions.rst: each limit of an exponential way or a steep way is the limit of the log-likelihood along regressions with a normal law. (If a rule explains every
row no row may be an exact failure.) -/
theorem normal_limits_reached (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) {v : ℝ} (hv : NormalLimit rows x v) :
    ∃ e : ℕ → (Fin p → ℝ) × ℝ, (∀ m, 0 < (e m).2) ∧ Tendsto (fun m => normLik rows x (e m)) atTop (𝓝 v) := normal_limit_reached hr hsay hx hv

/-! ## Where it runs off to -/

/-- Along an ultrafilter of parameters without a limit in the half-space the log-likelihood falls to minus infinity, or stays below a number and is in the end no higher than any number that is not below
a limit, but for as little as one likes. -/
lemma normal_run (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0)
    (hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) {U : Ultrafilter X} {e : X → (Fin p → ℝ) × ℝ} (hp : ∀ᶠ t in U, 0 < (e t).2)
    (hno : ∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → ¬Tendsto e U (𝓝 θ)) :
    Tendsto (fun t => normLik rows x (e t)) U atBot ∨ ((∃ K : ℝ, ∀ᶠ t in U, normLik rows x (e t) ≤ K) ∧ ∀ M, (∀ v, NormalLimit rows x v → v ≤ M) → ∀ ε > 0, ∀ᶠ t in U, normLik rows x (e t) ≤ M + ε) := by
  classical
  have bn : ∀ t, (e t).2 ≤ ‖e t‖ := fun t => (le_abs_self _).trans (norm_snd_le (e t))
  -- far out
  have away : Tendsto (fun t => ‖e t‖) U atTop → Tendsto (fun t => (e t).2 * ‖e t‖) U atTop → (∀ d : (Fin p → ℝ) × ℝ, Tendsto (fun t => ‖e t‖⁻¹ • e t) U (𝓝 d) → 0 ≤ d.2 → d ≠ 0 → AgainstSome rows x d) →
      Tendsto (fun t => normLik rows x (e t)) U atBot := fun a1 a2 a3 => by
    have unit : ∀ᶠ t in (U : Filter X), ‖e t‖⁻¹ • e t ∈ Metric.sphere (0 : (Fin p → ℝ) × ℝ) 1 := by
      filter_upwards [a1.eventually_gt_atTop 0] with t ht
      simp [norm_smul, ht.ne']
    obtain ⟨d, d1, d2⟩ := (isCompact_sphere (0 : (Fin p → ℝ) × ℝ) 1).ultrafilter_le_nhds (U.map fun t => ‖e t‖⁻¹ • e t) (le_principal_iff.2 unit)
    have d2 : Tendsto (fun t => ‖e t‖⁻¹ • e t) U (𝓝 d) := d2
    have dn : 0 ≤ d.2 := ge_of_tendsto ((continuous_snd.tendsto d).comp d2) (hp.mono fun t ht => mul_nonneg (inv_nonneg.2 (norm_nonneg _)) ht.le)
    exact normal_falls_far hr hp a1 a2 d2 (a3 d d2 dn fun h0 => by rw [h0] at d1; simp at d1)
  obtain ⟨B, hB⟩ := limit_exists U fun t => (e t).2
  obtain ⟨-, B2, B3⟩ := tendsto_real_of hB
  have B0 : 0 ≤ B := ge_of_tendsto hB (hp.mono fun t ht => EReal.coe_nonneg.2 ht.le)
  by_cases ht : B = ⊤
  · -- case C
    have hb := B2 ht
    by_cases hrule : ∃ γ, RuleExplains rows x γ
    · rcases steep_run (x := x) norm_tame.toPeaked hr (hx hrule) (U := U) (e := e) hb with h | ⟨γ, k, h1, h2⟩
      · exact Or.inl h
      · exact Or.inr ⟨below_of_limit (Or.inl ⟨_, h2⟩), fun M hM ε hε => h2.eventually (ge_mem_nhds (by linarith [hM _ (Or.inr ⟨γ, k, h1, rfl⟩)]))⟩
    · left
      have far := tendsto_atTop_mono bn hb
      refine away far (hb.atTop_mul_atTop₀ far) fun d _ dn d0 => ?_
      rcases dn.eq_or_lt with h | h
      · exact against_sideways hr hrank h1 h.symm d0
      · exact against_steep hr hrule h
  · have hb := B3 (fun h => by rw [h] at B0; exact absurd B0 (not_le.2 EReal.bot_lt_zero)) ht
    set b0 := B.toReal
    have b00 : 0 ≤ b0 := ge_of_tendsto hb (hp.mono fun t ht => ht.le)
    have near : ∀ᶠ t in U, (e t).2 < b0 + 1 := hb.eventually (gt_mem_nhds (lt_add_one b0))
    obtain ⟨R, hR⟩ := limit_exists U fun t => (e t).2 * ‖e t‖
    obtain ⟨-, R2, R3⟩ := tendsto_real_of hR
    by_cases hRt : R = ⊤
    · -- case A
      left
      have a2 := R2 hRt
      have a1 : Tendsto (fun t => ‖e t‖) U atTop := by
        refine tendsto_atTop_mono' _ ?_ (a2.atTop_div_const (show 0 < b0 + 1 by linarith))
        filter_upwards [near] with t h
        rw [div_le_iff₀ (by linarith), mul_comm]
        exact mul_le_mul_of_nonneg_left h.le (norm_nonneg _)
      refine away a1 a2 fun d d2 _ d0 => against_sideways hr hrank h1 ?_ d0
      have l1 : Tendsto (fun t => ‖e t‖⁻¹ * (e t).2) U (𝓝 (0 * b0)) := (tendsto_inv_atTop_zero.comp a1).mul hb
      rw [zero_mul] at l1
      exact tendsto_nhds_unique ((continuous_snd.tendsto d).comp d2) l1
    · -- `b k` has a limit `h`
      have R0 : 0 ≤ R := ge_of_tendsto hR (hp.mono fun t ht => EReal.coe_nonneg.2 (mul_nonneg ht.le (norm_nonneg _)))
      have hR' := R3 (fun h => by rw [h] at R0; exact absurd R0 (not_le.2 EReal.bot_lt_zero)) hRt
      have bdd : ∀ᶠ t in (U : Filter X), (e t).2 • (e t).1 ∈ Metric.closedBall (0 : Fin p → ℝ) (R.toReal + 1) := by
        filter_upwards [hp, hR'.eventually (gt_mem_nhds (lt_add_one _))] with t h1 h2
        rw [mem_closedBall_zero_iff, norm_smul, Real.norm_of_nonneg h1.le]
        exact (mul_le_mul_of_nonneg_left (norm_fst_le (e t)) h1.le).trans h2.le
      obtain ⟨h, -, hh⟩ := (isCompact_closedBall (0 : Fin p → ℝ) (R.toReal + 1)).ultrafilter_le_nhds (U.map fun t => (e t).2 • (e t).1) (le_principal_iff.2 bdd)
      have hh : Tendsto (fun t => (e t).2 • (e t).1) U (𝓝 h) := hh
      rcases b00.eq_or_lt with h0 | h0
      · -- case B
        rw [← h0] at hb
        choose Mu hMu using fun i => limit_exists U fun t => x i ⬝ᵥ (e t).1
        have hH : ∀ i, Tendsto (fun t => (e t).2 * (x i ⬝ᵥ (e t).1)) U (𝓝 (x i ⬝ᵥ h)) := fun i => by
          have := ((LinearMap.toContinuousLinearMap (dotProductBilin ℝ ℝ (x i))).continuous.tendsto h).comp hh
          exact this.congr fun t => by simp
        have key := fun i => rate_row hp hb (hH i) (hr i) (hsay i) (hMu i)
        have below : ∀ i, ∃ K : ℝ, ∀ᶠ t in U, rowTerm normF normDens (rows i) (x i ⬝ᵥ (e t).1) (e t).2 ≤ K := fun i => by
          by_cases c : RateFits (rows i) (x i ⬝ᵥ h) ∧ (x i ⬝ᵥ h = 0 → Stays (rows i) (Mu i))
          · obtain ⟨K, hK⟩ := rateTerm_below (rows i) (x i ⬝ᵥ h)
            refine ⟨K + 1, ?_⟩
            filter_upwards [((key i).1 c).eventually (gt_mem_nhds one_pos)] with t ht
            linarith [hK (x i ⬝ᵥ (e t).1)]
          · exact ⟨0, ((key i).2 c).eventually_le_atBot 0⟩
        by_cases hfit : ∀ i, RateFits (rows i) (x i ⬝ᵥ h) ∧ (x i ⬝ᵥ h = 0 → Stays (rows i) (Mu i))
        · right
          refine ⟨?_, fun M hM ε hε => ?_⟩
          · choose K hK using below
            refine ⟨∑ i, (rows i).n * K i, ?_⟩
            filter_upwards [eventually_all.2 hK] with t ht
            exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (ht i) (hr i).1.le
          have nearly : Tendsto (fun t => ∑ i, (rows i).n * (rowTerm normF normDens (rows i) (x i ⬝ᵥ (e t).1) (e t).2 - rateTerm (rows i) (x i ⬝ᵥ h) (x i ⬝ᵥ (e t).1))) U (𝓝 (∑ i, (rows i).n * 0)) :=
            tendsto_sum_fin fun i => (key i).1 (hfit i)
          simp only [mul_zero, Finset.sum_const_zero] at nearly
          filter_upwards [nearly.eventually (gt_mem_nhds hε)] with t h1
          have h2 := hM _ (Or.inl ⟨h, (e t).1, fun i => (hfit i).1, rfl⟩)
          have e1 : ∑ i, (rows i).n * (rowTerm normF normDens (rows i) (x i ⬝ᵥ (e t).1) (e t).2 - rateTerm (rows i) (x i ⬝ᵥ h) (x i ⬝ᵥ (e t).1)) = normLik rows x (e t) - expWayLimit rows x h (e t).1 := by
            simp only [mul_sub, Finset.sum_sub_distrib]; rfl
          rw [e1] at h1; linarith
        · push Not at hfit
          obtain ⟨j, hj⟩ := hfit
          exact Or.inl (sum_falls (fun i => (hr i).1) below ((key j).2 fun c => by obtain ⟨a1, a2⟩ := hj c.1; exact a2 (c.2 a1)))
      · -- a limit in the half-space
        exfalso
        have l1 : Tendsto (fun t => ((e t).2)⁻¹ • ((e t).2 • (e t).1)) U (𝓝 (b0⁻¹ • h)) := (hb.inv₀ h0.ne').smul hh
        have l2 : Tendsto (fun t => (e t).1) U (𝓝 (b0⁻¹ • h)) := l1.congr' (hp.mono fun t ht => inv_smul_smul₀ (ne_of_gt ht) _)
        exact hno (b0⁻¹ • h, b0) h0 (l2.prodMk_nhds hb)

/-- **Theorem 20 (b)** of truncated_regressions.rst. No mix of the covariates is as in Theorem 6 (b). Regressions with a normal law that leave every closed and bounded set of the half-space: on a part of
them the log-likelihood falls to minus infinity, or tends to a number that is not above any number `M` that no limit is above. -/
theorem normal_runs_off (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0)
    (hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) {e : ℕ → (Fin p → ℝ) × ℝ} (hp : ∀ m, 0 < (e m).2)
    (hleave : ∀ K : Set ((Fin p → ℝ) × ℝ), IsCompact K → (∀ θ ∈ K, 0 < θ.2) → ∀ᶠ m in atTop, e m ∉ K) :
    ∃ φ : ℕ → ℕ, StrictMono φ ∧ (Tendsto (fun m => normLik rows x (e (φ m))) atTop atBot ∨
      ∃ v, Tendsto (fun m => normLik rows x (e (φ m))) atTop (𝓝 v) ∧ ∀ M, (∀ v, NormalLimit rows x v → v ≤ M) → v ≤ M) := by
  set U : Ultrafilter ℕ := Ultrafilter.of atTop
  have hU : (U : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
  have hno : ∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → ¬Tendsto e U (𝓝 θ) := by
    intro θ h0 hlim
    obtain ⟨K, hK, hmem, hsub⟩ := exists_compact_subset (isOpen_halfSpace p) (x := θ) h0
    have hin : ∀ᶠ m in (U : Filter ℕ), e m ∈ K := hlim (mem_interior_iff_mem_nhds.mp hmem)
    obtain ⟨m, h1, h2⟩ := (hin.and (hU (hleave K hK hsub))).exists
    exact h2 h1
  have run := normal_run (x := x) hr hsay hrank h1 hx (U := U) (e := e) (Eventually.of_forall hp) hno
  obtain ⟨L, hL⟩ := limit_exists U fun m => normLik rows x (e m)
  obtain ⟨φ, h1, h2⟩ := subseq_tendsto_of_neBot (hL.mapClusterPt.mono hU)
  refine ⟨φ, h1, ?_⟩
  by_cases a : L = ⊥
  · rw [a] at h2; exact Or.inl (EReal.tendsto_coe_nhds_bot_iff.1 h2)
  have lim := tendsto_real_of hL
  obtain ⟨⟨K, hK⟩, run⟩ := run.resolve_left fun h => a (tendsto_nhds_unique hL (EReal.tendsto_coe_nhds_bot_iff.2 h))
  by_cases c : L = ⊤
  · exfalso
    obtain ⟨t, a1, a2⟩ := (hK.and ((lim.2.1 c).eventually_gt_atTop K)).exists
    linarith
  · refine Or.inr ⟨L.toReal, ?_, fun M hM => le_of_forall_pos_le_add fun ε hε => le_of_tendsto (lim.2.2 a c) (run M hM ε hε)⟩
    have : L = ((L.toReal : ℝ) : EReal) := (EReal.coe_toReal c a).symm
    rw [this] at h2; exact EReal.tendsto_coe.1 h2

/-- **Theorem 20 (c)** of truncated_regressions.rst, with Theorem 6 (b). The law is the normal, the covariates have full rank. There is a best answer exactly if no mix of the covariates is as in Theorem
6 (b) and some regression is at least as high as every limit of an exponential way and a steep way; if a rule explains every row, no row may be an exact failure. -/
theorem normal_best_iff_reaches (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hrank : LawFullRank x) :
    (∃ θ, IsBest normF normDens rows x θ) ↔ (¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) ∧ ((∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) ∧
      ∃ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 ∧ ∀ v, NormalLimit rows x v → v ≤ normLik rows x θ := by
  constructor
  · rintro ⟨θ, h0, best⟩
    have hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i) := fun ⟨γ, hγ⟩ i hi => (no_limit_if_rule norm_tame.toPeaked hr hγ ⟨i, hi⟩).2 ⟨θ, h0, best⟩
    refine ⟨fun ⟨κ, a, c⟩ => none_if_one_way normal_is_law norm_tame.strict hr hsay a c ⟨θ, h0, best⟩, hx, θ, h0, fun v hv => ?_⟩
    obtain ⟨e, h1, h2⟩ := normal_limit_reached hr hsay hx hv
    exact le_of_tendsto' h2 fun m => best _ (h1 m)
  · rintro ⟨h1', hx, θ, h0, hup⟩
    by_cases hbest : ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → normLik rows x θ' ≤ normLik rows x θ
    · exact ⟨θ, h0, hbest⟩
    push Not at hbest
    obtain ⟨θ1, h1, hgt⟩ := hbest
    have cont : ∀ {θ' : (Fin p → ℝ) × ℝ}, 0 < θ'.2 → ContinuousAt (normLik rows x) θ' := fun h => lawLik_continuousAt normal_is_law hr h
    have hcpt : IsCompact {θ' : (Fin p → ℝ) × ℝ | 0 < θ'.2 ∧ normLik rows x θ1 ≤ normLik rows x θ'} := by
      rw [isCompact_iff_ultrafilter_le_nhds]
      intro U hU
      have hmem : ∀ᶠ θ' in (U : Filter ((Fin p → ℝ) × ℝ)), 0 < θ'.2 ∧ normLik rows x θ1 ≤ normLik rows x θ' := le_principal_iff.1 hU
      by_cases hlim : ∃ θ0 : (Fin p → ℝ) × ℝ, 0 < θ0.2 ∧ Tendsto id (U : Filter _) (𝓝 θ0)
      · obtain ⟨θ0, a, hlim⟩ := hlim
        exact ⟨θ0, ⟨a, ge_of_tendsto ((cont a).tendsto.comp hlim) (hmem.mono fun _ h => h.2)⟩, hlim⟩
      · push Not at hlim
        exfalso
        rcases normal_run (x := x) hr hsay hrank h1' hx (U := U) (e := id) (hmem.mono fun _ h => h.1) hlim with h | h
        · obtain ⟨t, a1, a2⟩ := (hmem.and (h.eventually_lt_atBot (normLik rows x θ1))).exists
          exact absurd a1.2 (not_le.2 a2)
        · obtain ⟨t, a1, a2⟩ := (hmem.and (h.2 _ hup ((normLik rows x θ1 - normLik rows x θ) / 2) (by linarith))).exists
          have := a1.2; simp only [id] at a2; linarith
    obtain ⟨θm, ⟨a1, a2⟩, hmax⟩ := hcpt.exists_isMaxOn ⟨θ1, h1, le_rfl⟩ fun θ' h' => (cont h'.1).continuousWithinAt
    refine ⟨θm, a1, fun θ' h' => ?_⟩
    rcases le_total (normLik rows x θ1) (normLik rows x θ') with h | h
    · exact hmax ⟨h', h⟩
    · exact h.trans a2

end rows

#print axioms normal_limits_reached
#print axioms normal_runs_off
#print axioms normal_best_iff_reaches

end Surpyval.TruncatedRegressions
