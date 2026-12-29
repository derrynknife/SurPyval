import SurpyvalProofs.TruncatedRegressionsSteep
import SurpyvalProofs.TruncatedRegressionsFlatRows

/-!
# Every limit, logistic law

Theorem 19 of `docs/proofs/truncated_regressions.rst`: where the likelihood of a logistic regression can run off to (`logistic_runs_off`), that each of these limits is reached
(`logistic_limits_reached`), and that there is a best answer exactly if some regression is at least as high as all of them (`logistic_best_iff_reaches`).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {X : Type*} {F g ψ : ℝ → ℝ}

/-! ## An exact failure, where the log density rises by at most 1 a unit -/

/-- Lemma 19 without its last term, for a law whose log density rises no faster than 1: the logistic and the smallest value's. -/
lemma exact_adds_less (h : LogConcaveLaw F g ψ) (h1 : ∀ z, ψ z ≤ 1) {row : LineRow} (hr : row.Legal) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ μ b : ℝ, 0 < b → rowTerm F g row μ b ≤ C + log (1 + b) := by
  cases e : row.seen with
  | within A B =>
    refine ⟨0, le_rfl, fun μ b hb => (range_adds_at_most_zero h hr e hb μ).trans ?_⟩
    rw [zero_add]; exact log_nonneg (by linarith)
  | «at» s =>
    obtain ⟨seen, l, r, n⟩ := row
    subst e
    obtain ⟨-, hl, hsr⟩ := hr
    simp only at hl hsr
    obtain ⟨a, ha1, ha2⟩ := EReal.lt_iff_exists_real_btwn.1 hl
    have hw : 0 < s - a := sub_pos.2 (EReal.coe_lt_coe_iff.1 ha2)
    have k0 := inv_pos.2 hw
    refine ⟨1 + log (1 + (s - a)⁻¹), by have := log_nonneg (show (1 : ℝ) ≤ 1 + (s - a)⁻¹ by linarith); linarith, fun μ b hb => ?_⟩
    set z := μ + b * s with hz
    set τ := min 1 (b * (s - a)) with hτ
    have τ0 : 0 < τ := lt_min one_pos (mul_pos hb hw)
    have τ1 : τ ≤ 1 := min_le_left _ _
    have gz := h.pos z
    have dens : ∀ w ∈ Ioo (z - τ) z, g z * exp (-1) ≤ g w := by
      intro w hw'
      have a1 := density_after h hw'.2.le
      have a3 : ψ w * (z - w) ≤ 1 := (mul_le_mul_of_nonneg_right (h1 w) (by linarith [hw'.2])).trans (by linarith [hw'.1])
      calc g z * exp (-1) ≤ g w * exp (ψ w * (z - w)) * exp (-1) := mul_le_mul_of_nonneg_right a1 (exp_pos _).le
        _ = g w * exp (ψ w * (z - w) - 1) := by rw [mul_assoc, ← exp_add]; rfl
        _ ≤ g w * 1 := mul_le_mul_of_nonneg_left (exp_le_one_iff.2 (by linarith)) (h.pos w).le
        _ = g w := mul_one _
    have low : g z * exp (-1) * τ ≤ chanceIn F μ b l r := by
      have a1 := stretch_ge h (sub_lt_self z τ0) dens
      rw [sub_sub_cancel] at a1
      refine a1.trans (le_trans ?_ (chanceIn_mono h hb ha1.le hsr))
      have : F (μ + b * a) ≤ F (z - τ) := h.strictMono.monotone (by have := min_le_right 1 (b * (s - a)); rw [← hτ] at this; rw [hz]; linarith)
      simp only [chanceIn, failedBy_coe, ← hz]; linarith
    have p : 0 < g z * exp (-1) * τ := by positivity
    show log (b * g z) - log (chanceIn F μ b l r) ≤ _
    have l1 := log_le_log p low
    have e : log (g z * exp (-1) * τ) = log (g z) - 1 + log τ := by rw [log_mul (by positivity) τ0.ne', log_mul gz.ne' (exp_pos _).ne', log_exp]; ring
    have l2 : b / τ ≤ (1 + (s - a)⁻¹) * (1 + b) := by
      rw [div_le_iff₀ τ0]
      rcases le_total 1 (b * (s - a)) with c | c
      · rw [hτ, min_eq_left c]; nlinarith
      · rw [hτ, min_eq_right c]
        have e1 : (s - a)⁻¹ * (1 + b) * (b * (s - a)) = b * (1 + b) := by field_simp
        have e2 : 0 ≤ (1 + b) * (b * (s - a)) := by positivity
        nlinarith [mul_pos hb hb]
    have l3 := log_le_log (div_pos hb τ0) l2
    rw [log_mul (by positivity) (by positivity), log_div hb.ne' τ0.ne'] at l3
    rw [log_mul hb.ne' gz.ne']; linarith

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- `(k, b) ↦ b ≥ 0`, the log-likelihood of the logistic law. -/
noncomputable abbrev logisLik (rows : ι → LineRow) (x : ι → Fin p → ℝ) (θ : (Fin p → ℝ) × ℝ) : ℝ := lawLik logisF logisDens rows x θ

/-! ## The ways and their limits -/

/-- A *tail way*. -/
def IsTailWay (rows : ι → LineRow) (x : ι → Fin p → ℝ) (κ : Fin p → ℝ) : Prop :=
  (∀ i, ((rows i).l = ⊥ → (rows i).StartsInside → x i ⬝ᵥ κ ≤ 0) ∧ ((rows i).r = ⊤ → (rows i).EndsInside → 0 ≤ x i ⬝ᵥ κ)) ∧ ∃ i, x i ⬝ᵥ κ ≠ 0

open Classical in
/-- What a row adds to its limit; `s` is the row's `x'κ`: the usual term for 0; its share in the window under `e^(b v)` for `s < 0` and a window with an upper end; that under `e^(-b v)` for `s > 0`
and a unit that came late; 0 for the others. -/
noncomputable def tailTerm (row : LineRow) (m b s : ℝ) : ℝ :=
  if s = 0 then rowTerm logisF logisDens row m b
  else if s < 0 then (if row.r = ⊤ then 0 else expShare b row) else (if row.l = ⊥ then 0 else expShare b (turned row))

noncomputable def tailLimit (rows : ι → LineRow) (x : ι → Fin p → ℝ) (κ k : Fin p → ℝ) (b : ℝ) : ℝ := ∑ i, (rows i).n * tailTerm (rows i) (x i ⬝ᵥ k) b (x i ⬝ᵥ κ)

/-- The limit of the flat way at `k`. -/
noncomputable def flatWayLimit (rows : ι → LineRow) (x : ι → Fin p → ℝ) (k : Fin p → ℝ) : ℝ := ∑ i, (rows i).n * flatTerm (rows i) (x i ⬝ᵥ k)

/-- `v` is a limit of one of the ways: a tail way at some `k` and `b > 0`, the flat way if it is there, or a steep way (a rule that explains every row). -/
def LogisticLimit (rows : ι → LineRow) (x : ι → Fin p → ℝ) (v : ℝ) : Prop :=
  (∃ κ k b, 0 < b ∧ IsTailWay rows x κ ∧ v = tailLimit rows x κ k b) ∨ ((∀ i, FlatFits (rows i)) ∧ ∃ k, v = flatWayLimit rows x k) ∨
    ∃ γ k, RuleExplains rows x γ ∧ v = steepLimit logisF rows x γ k

/-! ## One row, its predictor running off -/

lemma logis_row_tendsto {row : LineRow} (hr : row.Legal) (m : ℝ) {b0 : ℝ} (h0 : 0 < b0) :
    Tendsto (fun q : ℝ × ℝ => rowTerm logisF logisDens row q.1 q.2) (𝓝 (m, b0)) (𝓝 (rowTerm logisF logisDens row m b0)) := by
  have k := rowTerm_continuousAt logis_tame.toLogConcaveLaw hr (q := (m, b0)) h0
  exact k

lemma logis_row_along {U : Filter X} {row : LineRow} (hr : row.Legal) {m b0 : ℝ} (h0 : 0 < b0) {μ b : X → ℝ} (h1 : Tendsto μ U (𝓝 m)) (h2 : Tendsto b U (𝓝 b0)) :
    Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U (𝓝 (rowTerm logisF logisDens row m b0)) := by
  have k := (logis_row_tendsto hr m h0).comp (h1.prodMk_nhds h2)
  exact k


lemma window_within {row : LineRow} (hr : row.Legal) : row.l < row.r ∧ ∀ A B, row.seen = .within A B → A < B ∧ B ≤ row.r :=
  ⟨legal_window hr, fun A B h => by have := hr.2; rw [h] at this; exact this.2⟩

/-- Where the predictor goes down, and where it goes up. -/
lemma tail_both {U : Filter X} [U.NeBot] {μ b : X → ℝ} {b0 : ℝ} (h0 : 0 < b0) (hb : Tendsto b U (𝓝 b0)) {row : LineRow} (hr : row.Legal) :
    (∀ s < 0, Tendsto μ U atBot → ((row.r = ⊤ ∧ row.EndsInside → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U atBot) ∧
      (¬(row.r = ⊤ ∧ row.EndsInside) → ∀ m, Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U (𝓝 (tailTerm row m b0 s))))) ∧
    (∀ s > 0, Tendsto μ U atTop → ((row.l = ⊥ ∧ row.StartsInside → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U atBot) ∧
      (¬(row.l = ⊥ ∧ row.StartsInside) → ∀ m, Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U (𝓝 (tailTerm row m b0 s))))) := by
  obtain ⟨w1, w2⟩ := window_within hr
  constructor
  · intro s hs hμ
    obtain ⟨k1, k2⟩ := tail_down h0 hb hμ w1 w2
    refine ⟨fun ⟨a, c⟩ => (k2 a).1 c, fun hn m => ?_⟩
    unfold tailTerm
    rw [ite_eq_right hs.ne, ite_eq_left hs]
    by_cases ht : row.r = ⊤
    · rw [ite_eq_left ht]; exact (k2 ht).2 fun c => hn ⟨ht, c⟩
    · rw [ite_eq_right ht]; exact k1 (lt_top_iff_ne_top.2 ht)
  · intro s hs hμ
    have hμ' : Tendsto (fun t => -μ t) U atBot := tendsto_neg_atTop_atBot.comp hμ
    obtain ⟨k1, k2⟩ := tail_down (row := turned row) h0 hb hμ' (EReal.neg_lt_neg_iff.2 w1) (fun A B h => by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | «at» y => simp [turned] at h
      | within A' B' =>
        simp only [turned, LineSeen.within.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact ⟨EReal.neg_lt_neg_iff.2 hr.2.2.1, EReal.neg_le_neg_iff.2 hr.2.1⟩)
    simp only [logis_turned] at k1 k2
    have ht : (turned row).r = ⊤ ↔ row.l = ⊥ := by simp [turned]
    have ends : row.l = ⊥ → ((turned row).EndsInside ↔ row.StartsInside) := fun h => by
      obtain ⟨seen, l, r, n⟩ := row
      simp only at h
      subst h
      cases seen with
      | «at» y => simp only [turned, LineRow.EndsInside, LineRow.StartsInside, iff_true]; rw [EReal.neg_bot]; exact EReal.coe_lt_top _
      | within A B => simp only [turned, LineRow.EndsInside, LineRow.StartsInside]; exact EReal.neg_lt_neg_iff
    refine ⟨fun ⟨a, c⟩ => (k2 (ht.2 a)).1 ((ends a).2 c), fun hn m => ?_⟩
    unfold tailTerm
    rw [ite_eq_right hs.ne', ite_eq_right (not_lt.2 hs.le)]
    by_cases hl : row.l = ⊥
    · rw [ite_eq_left hl]; exact (k2 (ht.2 hl)).2 fun c => hn ⟨hl, (ends hl).1 c⟩
    · rw [ite_eq_right hl]; exact k1 (lt_top_iff_ne_top.2 fun h => hl (ht.1 h))

/-! ## Each limit is reached -/

lemma logisLik_eq (θ : (Fin p → ℝ) × ℝ) : logisLik rows x θ = ∑ i, (rows i).n * rowTerm logisF logisDens (rows i) (x i ⬝ᵥ θ.1) θ.2 := rfl

lemma limit_reached (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) {v : ℝ} (hv : LogisticLimit rows x v) :
    ∃ e : ℕ → (Fin p → ℝ) × ℝ, (∀ m, 0 < (e m).2) ∧ Tendsto (fun m => logisLik rows x (e m)) atTop (𝓝 v) := by
  rcases hv with ⟨κ, k, b, hb, hκ, rfl⟩ | ⟨hfit, k, rfl⟩ | ⟨γ, k, hγ, rfl⟩
  · refine ⟨fun m => (k + (m : ℝ) • κ, b), fun _ => hb, tendsto_sum_fin fun i => ?_⟩
    have e : ∀ m : ℕ, x i ⬝ᵥ (k + (m : ℝ) • κ) = x i ⬝ᵥ k + m * (x i ⬝ᵥ κ) := fun m => by rw [dotProduct_add, dotProduct_smul, smul_eq_mul]
    simp only [e]
    obtain ⟨down, up⟩ := tail_both (U := (atTop : Filter ℕ)) (μ := fun m : ℕ => x i ⬝ᵥ k + m * (x i ⬝ᵥ κ)) (b := fun _ => b) hb tendsto_const_nhds (hr i)
    rcases lt_trichotomy (x i ⬝ᵥ κ) 0 with h | h | h
    · exact (down _ h (tendsto_atBot_add_const_left _ _ (tendsto_natCast_atTop_atTop.atTop_mul_const_of_neg h))).2 (fun ⟨a, c⟩ => absurd ((hκ.1 i).2 a c) (not_le.2 h)) _
    · unfold tailTerm; rw [ite_eq_left h, h]; simp only [mul_zero, add_zero]; exact tendsto_const_nhds
    · exact (up _ h (tendsto_atTop_add_const_left _ _ (tendsto_natCast_atTop_atTop.atTop_mul_const h))).2 (fun ⟨a, c⟩ => absurd ((hκ.1 i).1 a c) (not_le.2 h)) _
  · refine ⟨fun m => (k, 1 / ((m : ℝ) + 1)), fun m => by positivity, tendsto_sum_fin fun i => ?_⟩
    have := (flat_row (U := (atTop : Filter ℕ)) (μ := fun _ => x i ⬝ᵥ k) (Eventually.of_forall fun m : ℕ => (by positivity : (0 : ℝ) < 1 / ((m : ℝ) + 1))) tendsto_one_div_add_atTop_nhds_zero_nat (hr i) (hsay i)).1 (hfit i)
    have := this.add_const (flatTerm (rows i) (x i ⬝ᵥ k))
    rw [zero_add] at this
    exact this.congr fun m => by ring
  · have := (steep_reached logis_tame.toPeaked hr (hx ⟨γ, hγ⟩) hγ k).comp (tendsto_atTop_add_const_right atTop (1 : ℝ) tendsto_natCast_atTop_atTop)
    exact ⟨fun m => (k - ((m : ℝ) + 1) • γ, (m : ℝ) + 1), fun m => by positivity, this⟩

/-- **Theorem 19 (a)** of truncated_regressions.rst. Each limit of a tail way, the flat way or a steep way is the limit of the log-likelihood along regressions with a logistic law. (If a rule explains
every row no row may be an exact failure.) -/
theorem logistic_limits_reached (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) {v : ℝ} (hv : LogisticLimit rows x v) :
    ∃ e : ℕ → (Fin p → ℝ) × ℝ, (∀ m, 0 < (e m).2) ∧ Tendsto (fun m => logisLik rows x (e m)) atTop (𝓝 v) := limit_reached hr hsay hx hv

/-! ## Where it runs off to -/

/-- Along an ultrafilter of parameters without a limit in the half-space the log-likelihood falls to minus infinity, or is in the end no higher than any number that is not below a limit, but for as
little as one likes. -/
lemma logistic_run (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hrank : LawFullRank x) (hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) {U : Ultrafilter X}
    {e : X → (Fin p → ℝ) × ℝ} (hp : ∀ᶠ t in U, 0 < (e t).2) (hno : ∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → ¬Tendsto e U (𝓝 θ)) :
    Tendsto (fun t => logisLik rows x (e t)) U atBot ∨ ((∃ K : ℝ, ∀ᶠ t in U, logisLik rows x (e t) ≤ K) ∧ ∀ M, (∀ v, LogisticLimit rows x v → v ≤ M) → ∀ ε > 0, ∀ᶠ t in U, logisLik rows x (e t) ≤ M + ε) := by
  classical
  have hL := logis_tame.toLogConcaveLaw
  have hψ : ∀ z, 1 - 2 * logisF z ≤ 1 := fun z => by linarith [logis_tame.F_pos z]
  choose C C0 hC using fun i => exact_adds_less (F := logisF) (g := logisDens) hL hψ (hr i)
  -- a limit that is a way's is enough
  have done : ∀ {v : ℝ}, LogisticLimit rows x v → Tendsto (fun t => logisLik rows x (e t)) U (𝓝 v) → (∃ K : ℝ, ∀ᶠ t in U, logisLik rows x (e t) ≤ K) ∧
      ∀ M, (∀ v, LogisticLimit rows x v → v ≤ M) → ∀ ε > 0, ∀ᶠ t in U, logisLik rows x (e t) ≤ M + ε :=
    fun {v} hv hlim => ⟨below_of_limit (Or.inl ⟨v, hlim⟩), fun M hM ε hε => hlim.eventually (ge_mem_nhds (by linarith [hM v hv]))⟩
  obtain ⟨B, hB⟩ := limit_exists U fun t => (e t).2
  obtain ⟨-, B2, B3⟩ := tendsto_real_of hB
  have B0 : 0 ≤ B := ge_of_tendsto hB (hp.mono fun t ht => EReal.coe_nonneg.2 ht.le)
  by_cases ht : B = ⊤
  · -- case C
    have hb := B2 ht
    by_cases hrule : ∃ γ, RuleExplains rows x γ
    · rcases steep_run (x := x) logis_tame.toPeaked hr (hx hrule) (U := U) (e := e) hb with h | ⟨γ, k, h1, h2⟩
      · exact Or.inl h
      · exact Or.inr (done (Or.inr (Or.inr ⟨γ, k, h1, rfl⟩)) h2)
    · left
      obtain ⟨i, hi⟩ := no_rule_row (x := x) hr hrule (U := U) fun t => -((e t).2⁻¹ • (e t).1)
      -- one row falls as fast as `b`
      obtain ⟨D, c, c0, hD⟩ : ∃ D c : ℝ, 0 < c ∧ ∀ᶠ t in U, rowTerm logisF logisDens (rows i) (x i ⬝ᵥ (e t).1) (e t).2 ≤ D + log (1 + (e t).2) - c * (e t).2 := by
        have tm : ∀ t, x i ⬝ᵥ (-((e t).2⁻¹ • (e t).1)) = -(x i ⬝ᵥ (e t).1) / (e t).2 := fun t => by rw [dotProduct_neg, dotProduct_smul, smul_eq_mul]; ring
        rcases hi with ⟨s, c, a1, a2, a3, a4⟩ | ⟨tw, s, c, a1, a2, a3, a4⟩
        · obtain ⟨D, hD⟩ := falls_from_inside logis_tame.toPeaked (hr i) a1 a2
          refine ⟨D, _, mul_pos (slope_one logis_tame.toPeaked) (sub_pos.2 a3), ?_⟩
          filter_upwards [a4, hp, (hb.atTop_mul_const (sub_pos.2 a3)).eventually_ge_atTop 1] with t h1 h2 h3
          rw [tm, div_lt_iff₀ h2] at h1
          refine (hD _ _ h2 (by linarith) (by linarith)).trans (le_of_eq (by ring))
        · obtain ⟨D, hD⟩ := falls_to_inside logis_tame.toPeaked (hr i) tw a1 a2
          refine ⟨D, _, mul_pos (show (0 : ℝ) < 1 - 2 * logisF (-1) from logis_tame.mode ▸ logis_tame.strict (by norm_num : (-1 : ℝ) < 0)) (sub_pos.2 a3), ?_⟩
          filter_upwards [a4, hp, (hb.atTop_mul_const (sub_pos.2 a3)).eventually_ge_atTop 1] with t h1 h2 h3
          rw [tm, lt_div_iff₀ h2] at h1
          refine (hD _ _ h2 (by linarith) (by linarith)).trans (le_of_eq (by ring))
      have ni := (hr i).1
      set S := ∑ j ∈ Finset.univ.erase i, (rows j).n * C j
      set N := ∑ j ∈ Finset.univ.erase i, (rows j).n
      have N0 : 0 ≤ N := Finset.sum_nonneg fun j _ => (hr j).1.le
      have lim := (line_beats_log ((rows i).n * D + S) (add_nonneg ni.le N0) (mul_pos ni c0)).comp hb
      refine tendsto_atBot_mono' _ ?_ lim
      filter_upwards [hD, hp] with t h1 h2
      rw [logisLik_eq, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
      have k1 : ∑ j ∈ Finset.univ.erase i, (rows j).n * rowTerm logisF logisDens (rows j) (x j ⬝ᵥ (e t).1) (e t).2 ≤ ∑ j ∈ Finset.univ.erase i, ((rows j).n * C j + (rows j).n * log (1 + (e t).2)) :=
        Finset.sum_le_sum fun j _ => by rw [← mul_add]; exact mul_le_mul_of_nonneg_left (hC j _ _ h2) (hr j).1.le
      rw [Finset.sum_add_distrib, ← Finset.sum_mul] at k1
      have k2 := mul_le_mul_of_nonneg_left h1 ni.le
      simp only [Function.comp]
      linarith
  · have hb := B3 (fun h => by rw [h] at B0; exact absurd B0 (not_le.2 EReal.bot_lt_zero)) ht
    set b0 := B.toReal with hb0
    have b00 : 0 ≤ b0 := ge_of_tendsto hb (hp.mono fun t ht => ht.le)
    -- every row stays below a number
    have below : ∀ i, ∃ K : ℝ, ∀ᶠ t in U, rowTerm logisF logisDens (rows i) (x i ⬝ᵥ (e t).1) (e t).2 ≤ K := fun i => ⟨C i + log (1 + (b0 + 1)), by
      filter_upwards [hp, hb.eventually (gt_mem_nhds (lt_add_one b0))] with t h1 h2
      refine (hC i _ _ h1).trans (add_le_add le_rfl (log_le_log (by linarith) (by linarith)))⟩
    rcases b00.eq_or_lt with h0 | h0
    · -- case B
      rw [← h0] at hb
      by_cases hfit : ∀ i, FlatFits (rows i)
      · right
        refine ⟨?_, fun M hM ε hε => ?_⟩
        · choose K hK using below
          refine ⟨∑ i, (rows i).n * K i, ?_⟩
          filter_upwards [eventually_all.2 hK] with t ht
          exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (ht i) (hr i).1.le
        have near : Tendsto (fun t => ∑ i, (rows i).n * (rowTerm logisF logisDens (rows i) (x i ⬝ᵥ (e t).1) (e t).2 - flatTerm (rows i) (x i ⬝ᵥ (e t).1))) U (𝓝 (∑ i, (rows i).n * 0)) :=
          tendsto_sum_fin fun i => (flat_row hp hb (hr i) (hsay i)).1 (hfit i)
        simp only [mul_zero, Finset.sum_const_zero] at near
        filter_upwards [near.eventually (gt_mem_nhds hε)] with t h1
        have h2 := hM _ (Or.inr (Or.inl ⟨hfit, (e t).1, rfl⟩))
        have e1 : ∑ i, (rows i).n * (rowTerm logisF logisDens (rows i) (x i ⬝ᵥ (e t).1) (e t).2 - flatTerm (rows i) (x i ⬝ᵥ (e t).1)) = logisLik rows x (e t) - flatWayLimit rows x (e t).1 := by
          simp only [mul_sub, Finset.sum_sub_distrib]; rfl
        rw [e1] at h1; linarith
      · push Not at hfit
        obtain ⟨j, hj⟩ := hfit
        exact Or.inl (sum_falls (fun i => (hr i).1) below ((flat_row hp hb (hr j) (hsay j)).2 hj))
    · -- case A
      choose Mu hMu using fun i => limit_exists U fun t => dotProductBilin ℝ ℝ (x i) (e t).1
      have hMu' : ∀ i, Tendsto (fun t => ((x i ⬝ᵥ (e t).1 : ℝ) : EReal)) U (𝓝 (Mu i)) := hMu
      by_cases hbad : ∃ i, (Mu i = ⊥ ∧ (rows i).r = ⊤ ∧ (rows i).EndsInside) ∨ (Mu i = ⊤ ∧ (rows i).l = ⊥ ∧ (rows i).StartsInside)
      · obtain ⟨j, hj⟩ := hbad
        left
        refine sum_falls (fun i => (hr i).1) below (j := j) ?_
        obtain ⟨down, up⟩ := tail_both (U := (U : Filter X)) (μ := fun t => x j ⬝ᵥ (e t).1) h0 hb (hr j)
        rcases hj with ⟨a, c⟩ | ⟨a, c⟩
        · exact (down (-1) (by norm_num) ((tendsto_real_of (hMu' j)).1 a)).1 c
        · exact (up 1 one_pos ((tendsto_real_of (hMu' j)).2.1 a)).1 c
      · push Not at hbad
        right
        obtain ⟨⟨κ, hκ⟩, k, hk⟩ := way_behind hMu
        simp only [dotProductBilin_apply_apply] at hκ hk
        have way : IsTailWay rows x κ := by
          refine ⟨fun i => ⟨fun a c => ?_, fun a c => ?_⟩, ?_⟩
          · by_contra hn
            have hn := not_le.1 hn
            have : Mu i = ⊤ := by
              by_contra h1
              by_cases h2 : Mu i = ⊥
              · linarith [(hκ i).2.1 h2]
              · linarith [(hκ i).2.2 h2 h1]
            exact (hbad i).2 this a c
          · by_contra hn
            have hn := not_le.1 hn
            have : Mu i = ⊥ := by
              by_contra h1
              by_cases h2 : Mu i = ⊤
              · linarith [(hκ i).1 h2]
              · linarith [(hκ i).2.2 h1 h2]
            exact (hbad i).1 this a c
          · by_contra hall
            push Not at hall
            -- then `k` has a limit
            have fin : ∀ i, Mu i ≠ ⊥ ∧ Mu i ≠ ⊤ := fun i => ⟨fun h => by linarith [(hκ i).2.1 h, hall i], fun h => by linarith [(hκ i).1 h, hall i]⟩
            obtain ⟨k0, hk0⟩ := point_tendsto (a := fun i => dotProductBilin ℝ ℝ (x i)) (w := fun t => (e t).1) (U := (U : Filter X))
              (fun i => ⟨_, (tendsto_real_of (hMu i)).2.2 (fin i).1 (fin i).2⟩) fun v hv => hrank v fun i => hv i
            exact hno (k0, b0) h0 (hk0.prodMk_nhds hb)
        refine done (Or.inl ⟨κ, k, b0, h0, way, rfl⟩) (tendsto_sum_fin fun i => ?_)
        obtain ⟨down, up⟩ := tail_both (U := (U : Filter X)) (μ := fun t => x i ⬝ᵥ (e t).1) h0 hb (hr i)
        by_cases h1 : Mu i = ⊥
        · exact (down _ ((hκ i).2.1 h1) ((tendsto_real_of (hMu' i)).1 h1)).2 (fun ⟨a, c⟩ => (hbad i).1 h1 a c) _
        · by_cases h2 : Mu i = ⊤
          · exact (up _ ((hκ i).1 h2) ((tendsto_real_of (hMu' i)).2.1 h2)).2 (fun ⟨a, c⟩ => (hbad i).2 h2 a c) _
          · unfold tailTerm
            rw [ite_eq_left ((hκ i).2.2 h1 h2), hk i h1 h2]
            exact logis_row_along (hr i) h0 ((tendsto_real_of (hMu' i)).2.2 h1 h2) hb

/-- **Theorem 19 (b)** of truncated_regressions.rst. Regressions with a logistic law that leave every closed and bounded set of the half-space: on a part of them the log-likelihood falls to minus
infinity, or tends to a number that is not above any number `M` that no limit is above. -/
theorem logistic_runs_off (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hrank : LawFullRank x) (hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i))
    {e : ℕ → (Fin p → ℝ) × ℝ} (hp : ∀ m, 0 < (e m).2) (hleave : ∀ K : Set ((Fin p → ℝ) × ℝ), IsCompact K → (∀ θ ∈ K, 0 < θ.2) → ∀ᶠ m in atTop, e m ∉ K) :
    ∃ φ : ℕ → ℕ, StrictMono φ ∧ (Tendsto (fun m => logisLik rows x (e (φ m))) atTop atBot ∨
      ∃ v, Tendsto (fun m => logisLik rows x (e (φ m))) atTop (𝓝 v) ∧ ∀ M, (∀ v, LogisticLimit rows x v → v ≤ M) → v ≤ M) := by
  set U : Ultrafilter ℕ := Ultrafilter.of atTop
  have hU : (U : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
  have hno : ∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → ¬Tendsto e U (𝓝 θ) := by
    intro θ h0 hlim
    obtain ⟨K, hK, hmem, hsub⟩ := exists_compact_subset (isOpen_halfSpace p) (x := θ) h0
    have hin : ∀ᶠ m in (U : Filter ℕ), e m ∈ K := hlim (mem_interior_iff_mem_nhds.mp hmem)
    obtain ⟨m, h1, h2⟩ := (hin.and (hU (hleave K hK hsub))).exists
    exact h2 h1
  have run := logistic_run (x := x) hr hsay hrank hx (U := U) (e := e) (Eventually.of_forall hp) hno
  obtain ⟨L, hL⟩ := limit_exists U fun m => logisLik rows x (e m)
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

/-- **Theorem 19 (c)** of truncated_regressions.rst. The law is the logistic, the covariates have full rank. There is a best answer exactly if some regression is at least as high as every limit of a
tail way, the flat way and a steep way; if a rule explains every row, no row may be an exact failure. -/
theorem logistic_best_iff_reaches (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (hrank : LawFullRank x) :
    (∃ θ, IsBest logisF logisDens rows x θ) ↔ ((∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i)) ∧
      ∃ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 ∧ ∀ v, LogisticLimit rows x v → v ≤ logisLik rows x θ := by
  constructor
  · rintro ⟨θ, h0, best⟩
    have hx : (∃ γ, RuleExplains rows x γ) → ∀ i, ¬Exact (rows i) := fun ⟨γ, hγ⟩ i hi => (no_limit_if_rule logis_tame.toPeaked hr hγ ⟨i, hi⟩).2 ⟨θ, h0, best⟩
    refine ⟨hx, θ, h0, fun v hv => ?_⟩
    obtain ⟨e, h1, h2⟩ := limit_reached hr hsay hx hv
    exact le_of_tendsto' h2 fun m => best _ (h1 m)
  · rintro ⟨hx, θ, h0, hup⟩
    by_cases hbest : ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → logisLik rows x θ' ≤ logisLik rows x θ
    · exact ⟨θ, h0, hbest⟩
    push Not at hbest
    obtain ⟨θ1, h1, hgt⟩ := hbest
    have hcpt : IsCompact {θ' : (Fin p → ℝ) × ℝ | 0 < θ'.2 ∧ logisLik rows x θ1 ≤ logisLik rows x θ'} := by
      rw [isCompact_iff_ultrafilter_le_nhds]
      intro U hU
      have hmem : ∀ᶠ θ' in (U : Filter ((Fin p → ℝ) × ℝ)), 0 < θ'.2 ∧ logisLik rows x θ1 ≤ logisLik rows x θ' := le_principal_iff.1 hU
      by_cases hlim : ∃ θ0 : (Fin p → ℝ) × ℝ, 0 < θ0.2 ∧ Tendsto id (U : Filter _) (𝓝 θ0)
      · obtain ⟨θ0, a, hlim⟩ := hlim
        exact ⟨θ0, ⟨a, ge_of_tendsto ((lawLik_continuousAt (F := logisF) (g := logisDens) logis_tame.toLogConcaveLaw hr a).tendsto.comp hlim) (hmem.mono fun _ h => h.2)⟩, hlim⟩
      · push Not at hlim
        exfalso
        rcases logistic_run (x := x) hr hsay hrank hx (U := U) (e := id) (hmem.mono fun _ h => h.1) hlim with h | h
        · obtain ⟨t, a1, a2⟩ := (hmem.and (h.eventually_lt_atBot (logisLik rows x θ1))).exists
          exact absurd a1.2 (not_le.2 a2)
        · obtain ⟨t, a1, a2⟩ := (hmem.and (h.2 _ hup ((logisLik rows x θ1 - logisLik rows x θ) / 2) (by linarith))).exists
          have := a1.2; simp only [id] at a2; linarith
    obtain ⟨θm, ⟨a1, a2⟩, hmax⟩ := hcpt.exists_isMaxOn ⟨θ1, h1, le_rfl⟩ fun θ' h' => (lawLik_continuousAt (F := logisF) (g := logisDens) logis_tame.toLogConcaveLaw hr h'.1).continuousWithinAt
    refine ⟨θm, a1, fun θ' h' => ?_⟩
    rcases le_total (logisLik rows x θ1) (logisLik rows x θ') with h | h
    · exact hmax ⟨h', h⟩
    · exact h.trans a2

end rows

#print axioms logistic_limits_reached
#print axioms logistic_runs_off
#print axioms logistic_best_iff_reaches

end Surpyval.TruncatedRegressions
