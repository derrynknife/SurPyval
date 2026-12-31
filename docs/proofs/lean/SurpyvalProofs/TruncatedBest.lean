import SurpyvalProofs.TruncatedLimits

/-!
# Truncated data and a Weibull: when the rows alone say if there is a best answer

Any mix of failures at known ages, running units, units found failed and ranges, each with a window of its own (`TruncatedLaws.lean`).

* The highest log-likelihood that Weibulls can end at as they leave every closed and bounded set of scales and shapes is `numberToBeat` (`ends_at_most_number`,
  `ends_at_number`; Theorem 1 of the page).
* A fit that reaches that number proves that there is a best answer, and one below it is not the best (`best_of_reaches`, `below_is_not_best`).
* If one age explains every row there is no best answer (`none_at_one_age`; Theorem 3), and if the rows are all explained by a law spread ever wider there is none
  (`none_if_spread_out`; Theorem 4a).
* Four things that can be read off the rows are enough for a best answer (`best_of_four`; Theorem 5), and they hold exactly if the number to beat is minus infinity
  (`number_bot_iff`). For common kinds of data the condition is exact: no one age explains every row (`best_iff_one_free_failure`, `best_iff_late_any`,
  `best_iff_right_any`; Corollaries 1 to 3).

For `docs/proofs/truncated.rst`, for the Weibull. Theorem 4 is in `TruncatedTouch.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.Truncated

variable {rows : List Row}

/-! ## Weibulls that run off -/

/-- Weibulls (scale, shape) that leave every closed and bounded set of scales and shapes above 0. -/
def LeavesAll (u : ℕ → ℝ × ℝ) : Prop := ∀ K : Set (ℝ × ℝ), IsCompact K → (∀ q ∈ K, 0 < q.1 ∧ 0 < q.2) → ∀ᶠ m in atTop, u m ∉ K

/-- in a closed and bounded set the shapes have ends, and so have the logs of the rates -/
lemma compact_bounds {K : Set (ℝ × ℝ)} (hK : IsCompact K) (hp : ∀ q ∈ K, 0 < q.1 ∧ 0 < q.2) :
    ∃ lo hi W : ℝ, 0 < lo ∧ ∀ q ∈ K, lo ≤ q.2 ∧ q.2 ≤ hi ∧ |log (q.2 * q.1 ^ (-q.2))| ≤ W := by
  rcases K.eq_empty_or_nonempty with rfl | hne
  · exact ⟨1, 1, 1, one_pos, fun q hq => absurd hq (notMem_empty q)⟩
  obtain ⟨q0, hq0, h0⟩ := hK.exists_isMinOn hne (continuous_snd.continuousOn (s := K))
  obtain ⟨q1, hq1, h1⟩ := hK.exists_isMaxOn hne (continuous_snd.continuousOn (s := K))
  have hc : ContinuousOn (fun q : ℝ × ℝ => |log (q.2 * q.1 ^ (-q.2))|) K := by
    intro q hq
    obtain ⟨h1, h2⟩ := hp q hq
    refine ContinuousAt.continuousWithinAt (ContinuousAt.abs (ContinuousAt.log (continuousAt_snd.mul ?_) (mul_pos h2 (rpow_pos_of_pos h1 _)).ne'))
    exact ContinuousAt.rpow continuousAt_fst continuousAt_snd.neg (Or.inl h1.ne')
  obtain ⟨q2, hq2, h2⟩ := hK.exists_isMaxOn hne hc
  exact ⟨q0.2, q1.2, _, (hp q0 hq0).2, fun q hq => ⟨h0 hq, h1 hq, h2 hq⟩⟩

lemma rate_back {b w : ℝ} (hb : 0 < b) : log (b * (scaleOf (b, w)) ^ (-b)) = w := by
  have h1 : 0 < exp w / b := div_pos (exp_pos w) hb
  have : (scaleOf (b, w)) ^ (-b) = exp w / b := by
    show ((exp w / b) ^ (-1 / b)) ^ (-b) = _
    rw [← rpow_mul h1.le, show -1 / b * -b = 1 by field_simp, rpow_one]
  rw [this, mul_div_cancel₀ _ hb.ne', log_exp]

/-- A path that leaves: its shape goes to 0 or without limit, or the log of its rate does. -/
lemma path_leaves {b w : ℝ → ℝ} (hb : ∀ T, 0 < b T)
    (ho : Tendsto (fun T => |w T|) atTop atTop ∨ Tendsto b atTop (𝓝 0) ∨ Tendsto b atTop atTop)
    {K : Set (ℝ × ℝ)} (hK : IsCompact K) (hp : ∀ q ∈ K, 0 < q.1 ∧ 0 < q.2) : ∀ᶠ T in atTop, (scaleOf (b T, w T), b T) ∉ K := by
  obtain ⟨lo, hi, W, hlo, hq⟩ := compact_bounds hK hp
  rcases ho with ho | ho | ho
  · filter_upwards [ho.eventually_gt_atTop W] with T hT hin
    have := (hq _ hin).2.2
    simp only [rate_back (hb T)] at this
    linarith
  · filter_upwards [ho.eventually_lt_const hlo] with T hT hin
    exact absurd (hq _ hin).1 (not_le.mpr hT)
  · filter_upwards [ho.eventually_gt_atTop hi] with T hT hin
    exact absurd (hq _ hin).2.1 (not_le.mpr hT)

section Paths

variable (h : ∀ row ∈ rows, row.Legal)
include h

lemma logLik_adds {b w : ℝ} (hb : 0 < b) : logLik rows (scaleOf (b, w)) b = allAdds (plain rows) (b, w, 0) := by
  rw [← phLogLik_eq_adds (legal_plain h) (e := (b, w, 0)) hb, phLogLik_plain]

/-- Each limit is approached on a path that leaves. -/
lemma way_path (hx : NoExactThen rows) {v : ℝ} (hv : WayLimit (plain rows) v) :
    ∃ b w : ℝ → ℝ, (∀ T, 0 < b T) ∧ Tendsto (fun T => logLik rows (scaleOf (b T, w T)) (b T)) atTop (𝓝 v) ∧
      (Tendsto (fun T => |w T|) atTop atTop ∨ Tendsto b atTop (𝓝 0) ∨ Tendsto b atTop atTop) := by
  have h' := legal_plain h
  have e0 : ∀ g : Fin 0 → ℝ, g = 0 := fun g => Subsingleton.elim _ _
  rcases hv with ⟨kappa, k, b, hb, hw, rfl⟩ | ⟨theta, k, hw, rfl⟩ | ⟨gamma, k, hw, rfl⟩
  · refine ⟨fun _ => b, fun T => k.1 + T * kappa.1, fun _ => hb, ?_, Or.inl ?_⟩
    · refine (rareLimit_reached h' hw k hb).congr fun T => ?_
      rw [logLik_adds h hb]
      exact congrArg _ (Prod.ext rfl (Prod.ext rfl (e0 _)))
    · obtain ⟨-, -, r, -, hr⟩ := hw
      rw [atRow_plain] at hr
      have h1 : Tendsto (fun T : ℝ => T * |kappa.1| - |k.1|) atTop atTop :=
        tendsto_atTop_add_const_right _ _ (tendsto_id.atTop_mul_const (abs_pos.mpr hr))
      refine tendsto_atTop_mono' _ ?_ h1
      filter_upwards [eventually_ge_atTop 0] with T hT
      have h2 := abs_sub_abs_le_abs_sub (T * kappa.1) (-k.1)
      rw [abs_mul, abs_of_nonneg hT, abs_neg, sub_neg_eq_add, add_comm (T * kappa.1)] at h2
      exact h2
  · refine ⟨fun T => exp (-T), fun T => k.1 + (-T) * theta.1, fun _ => exp_pos _, ?_, Or.inr (Or.inl tendsto_exp_neg_atTop_nhds_zero)⟩
    refine (flatLimit_reached h' hw k).congr fun T => ?_
    rw [logLik_adds h (exp_pos _)]
    exact congrArg _ (Prod.ext rfl (Prod.ext rfl (e0 _)))
  · have hx0 : ∀ r ∈ plain rows, r.row.exact = 0 := by
      intro r hr
      obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
      refine exact_zero fun x e => hx ?_ ⟨row, hrow, x, e⟩
      exact (oneAge_iff_ages h).mp (ruleExplains_plain.mp ⟨gamma.1, gamma.2, hw⟩)
    refine ⟨fun T => exp T, fun T => k.1 + (-exp T) * gamma.1 + T, fun _ => exp_pos _, ?_, Or.inr (Or.inr tendsto_exp_atTop)⟩
    refine (steepLimit_reached h' hx0 hw k).congr fun T => ?_
    rw [logLik_adds h (exp_pos _)]
    exact congrArg _ (Prod.ext rfl (Prod.ext rfl (e0 _)))

/-- If one age explains every row, the log-likelihood stays above a number as the shape grows with that age as the scale; and with a failure at a known age it grows
like a multiple of the log of the shape. -/
lemma explained_grows {t : ℝ} (ht : 0 < t) (he : ∀ row ∈ rows, row.ExplainedBy t) :
    ∃ C N, 0 ≤ N ∧ ((∃ row ∈ rows, ∃ x, row.seen = .failedAt x) → 0 < N) ∧ ∀ b, 1 ≤ b → N * log b - C ≤ logLik rows t b := by
  induction rows with
  | nil => exact ⟨0, 0, le_rfl, by simp, fun b _ => by simp [logLik]⟩
  | cons r rs ih =>
    obtain ⟨C, N, hN, hN', h1⟩ := ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) fun r hr => he r (List.mem_cons_of_mem _ hr)
    obtain ⟨C', h2⟩ := Row.explained_low (h r List.mem_cons_self) ht (he r List.mem_cons_self)
    have hn := (h r List.mem_cons_self).1
    by_cases hr : ∃ x, r.seen = .failedAt x
    · have he : r.exact = 1 := by obtain ⟨x, e⟩ := hr; unfold Row.exact; rw [e]
      refine ⟨C + C', N + r.n, by positivity, fun _ => by positivity, fun b hb => ?_⟩
      have := (h2 b hb).2 he
      have := h1 b hb
      unfold logLik at this ⊢
      simp only [List.map_cons, List.sum_cons]; linarith
    · refine ⟨C + C', N, hN, ?_, fun b hb => ?_⟩
      · rintro ⟨r', hr', hx⟩
        rcases List.mem_cons.mp hr' with rfl | hr'
        · exact absurd hx hr
        · exact hN' ⟨r', hr', hx⟩
      · have := (h2 b hb).1
        have := h1 b hb
        unfold logLik at this ⊢
        simp only [List.map_cons, List.sum_cons]; linarith

/-- Outside any closed and bounded set some Weibull is above any number below the number to beat. -/
lemma outside (hne : ∃ row, row ∈ rows) {c : EReal} (hc : c < numberToBeat rows) {K : Set (ℝ × ℝ)} (hK : IsCompact K) (hp : ∀ q ∈ K, 0 < q.1 ∧ 0 < q.2) :
    ∃ q : ℝ × ℝ, 0 < q.1 ∧ 0 < q.2 ∧ q ∉ K ∧ c < (logLik rows q.1 q.2 : ℝ) := by
  by_cases hx : NoExactThen rows
  · obtain ⟨v, hv, hlt⟩ := number_le_ways h hne hx hc
    obtain ⟨b, w, hb, hlim, ho⟩ := way_path h hx hv
    have h1 := (continuous_coe_real_ereal.tendsto v).comp hlim
    obtain ⟨T, h2, h3⟩ := ((path_leaves hb ho hK hp).and (h1.eventually_const_lt hlt)).exists
    exact ⟨_, scaleOf_pos (p := (b T, w T)) (hb T), hb T, h2, h3⟩
  · unfold NoExactThen at hx
    push Not at hx
    obtain ⟨hle, hex⟩ := hx
    obtain ⟨t, ht, k⟩ := (oneAge_iff_ages h).mpr hle
    obtain ⟨C, N, -, hN, hlow⟩ := explained_grows h ht k
    obtain ⟨lo, hi, W, hlo, hq⟩ := compact_bounds hK hp
    have h1 : Tendsto (fun b => N * log b - C) atTop atTop := tendsto_atTop_add_const_right _ _ (tendsto_log_atTop.const_mul_atTop (hN hex))
    obtain ⟨c', hc', -⟩ := EReal.lt_iff_exists_real_btwn.mp (hc.trans_le le_top)
    obtain ⟨b, h2, h3, h4⟩ := ((h1.eventually_gt_atTop c').and ((eventually_ge_atTop 1).and (eventually_gt_atTop hi))).exists
    exact ⟨(t, b), ht, by show 0 < b; linarith, fun hin => absurd (hq _ hin).2.1 (not_le.mpr h4),
      hc'.trans (by exact_mod_cast h2.trans_le (hlow b h3))⟩

/-- **Nothing ends higher.** Weibulls that leave every closed and bounded set of scales and shapes: the log-likelihood ends no higher than the number to beat. The
first half of Theorem 1 of the page. -/
theorem ends_at_most_number (hs : ∃ row ∈ rows, row.Says) {u : ℕ → ℝ × ℝ} (hu : ∀ m, 0 < (u m).1 ∧ 0 < (u m).2) (ho : LeavesAll u) :
    limsup (fun m => ((logLik rows (u m).1 (u m).2 : ℝ) : EReal)) atTop ≤ numberToBeat rows := by
  by_cases hx : NoExactThen rows
  · by_contra hc
    obtain ⟨c, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (not_le.mp hc)
    have h3 := frequently_lt_of_lt_limsup (by isBoundedDefault) h2
    obtain ⟨φ, hφ, h4⟩ := extraction_of_frequently_atTop h3
    have hx' : RuleExplains (plain rows) → ∀ r ∈ plain rows, ∀ x, r.row.seen ≠ .failedAt x := by
      intro he r hr x e
      obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
      exact hx ((oneAge_iff_ages h).mp (ruleExplains_plain.mp he)) ⟨row, hrow, x, e⟩
    obtain ⟨ψ, hψ, h5⟩ := runs_off_to_a_way (legal_plain h) (fullRank_plain hs) hx' (u := fun m => ((u (φ m)).1, (u (φ m)).2, 0)) (fun m => hu (φ m)) (by
      intro K hK hp
      have hK' : IsCompact ((fun q : ℝ × ℝ × (Fin 0 → ℝ) => (q.1, q.2.1)) '' K) := hK.image (by fun_prop)
      have := ho _ hK' (by rintro _ ⟨q, hq, rfl⟩; exact hp q hq)
      filter_upwards [hφ.tendsto_atTop.eventually this] with m hm hin
      exact hm ⟨_, hin, rfl⟩)
    simp only [phLogLik_plain] at h5
    have low : ∀ m, c < logLik rows (u (φ (ψ m))).1 (u (φ (ψ m))).2 := fun m => by exact_mod_cast h4 (ψ m)
    rcases h5 with h5 | ⟨v, hv, h5⟩
    · obtain ⟨m, hm⟩ := (h5.eventually_lt_atBot c).exists
      exact absurd (low m) (not_lt.mpr hm.le)
    · have h6 : c ≤ v := ge_of_tendsto' h5 fun m => (low m).le
      exact absurd (way_le_number h hx hv) (not_le.mpr (h1.trans_le (by exact_mod_cast h6)))
  · rw [number_top hx]; exact le_top

/-- **And the number to beat is where some end.** The second half of Theorem 1 of the page. -/
theorem ends_at_number (hs : ∃ row ∈ rows, row.Says) : ∃ u : ℕ → ℝ × ℝ, (∀ m, 0 < (u m).1 ∧ 0 < (u m).2) ∧ LeavesAll u ∧
    Tendsto (fun m => ((logLik rows (u m).1 (u m).2 : ℝ) : EReal)) atTop (𝓝 (numberToBeat rows)) := by
  obtain ⟨r0, hr0, -⟩ := id hs
  -- squares that grow
  set Q : ℕ → Set (ℝ × ℝ) := fun m => Icc (1 / ((m : ℝ) + 1)) (m + 1) ×ˢ Icc (1 / ((m : ℝ) + 1)) (m + 1)
  have hQ : ∀ m, IsCompact (Q m) := fun m => isCompact_Icc.prod isCompact_Icc
  have hQp : ∀ m, ∀ q ∈ Q m, 0 < q.1 ∧ 0 < q.2 := fun m q hq =>
    ⟨lt_of_lt_of_le (by positivity) hq.1.1, lt_of_lt_of_le (by positivity) hq.2.1⟩
  have grow : ∀ u : ℕ → ℝ × ℝ, (∀ m, u m ∉ Q m) → LeavesAll u := by
    intro u hu K hK hp
    rcases K.eq_empty_or_nonempty with rfl | hne
    · exact Eventually.of_forall fun m => notMem_empty _
    obtain ⟨q0, hq0, a0⟩ := hK.exists_isMinOn hne (continuous_fst.continuousOn (s := K))
    obtain ⟨q1, hq1, a1⟩ := hK.exists_isMaxOn hne (continuous_fst.continuousOn (s := K))
    obtain ⟨q2, hq2, a2⟩ := hK.exists_isMinOn hne (continuous_snd.continuousOn (s := K))
    obtain ⟨q3, hq3, a3⟩ := hK.exists_isMaxOn hne (continuous_snd.continuousOn (s := K))
    have t0 : Tendsto (fun m : ℕ => 1 / ((m : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
    have t1 : Tendsto (fun m : ℕ => (m : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
    filter_upwards [t0.eventually_lt_const (hp q0 hq0).1, t0.eventually_lt_const (hp q2 hq2).2, t1.eventually_gt_atTop q1.1, t1.eventually_gt_atTop q3.2]
      with m m0 m1 m2 m3 hin
    exact hu m ⟨⟨m0.le.trans (a0 hin), (a1 hin : _ ≤ _).trans m2.le⟩, ⟨m1.le.trans (a2 hin), (a3 hin : _ ≤ _).trans m3.le⟩⟩
  rcases eq_bot_or_bot_lt (numberToBeat rows) with hb | hb
  · refine ⟨fun m => (1, m + 2), fun m => ⟨one_pos, by positivity⟩, grow _ fun m hin => ?_, ?_⟩
    · have : (m : ℝ) + 2 ≤ m + 1 := hin.2.2
      linarith
    · have ho : LeavesAll fun m : ℕ => ((1 : ℝ), (m : ℝ) + 2) := grow _ fun m hin => by
        have : (m : ℝ) + 2 ≤ m + 1 := hin.2.2
        linarith
      have := ends_at_most_number h hs (u := fun m : ℕ => ((1 : ℝ), (m : ℝ) + 2)) (fun m => ⟨one_pos, by positivity⟩) ho
      rw [hb] at this ⊢
      exact tendsto_of_le_liminf_of_limsup_le bot_le this
  · obtain ⟨c, -, hc, hlim⟩ := exists_seq_strictMono_tendsto' hb
    choose u h1 h2 h3 h4 using fun m => outside h ⟨r0, hr0⟩ (hc m).2 (hQ m) (hQp m)
    have ho := grow u h3
    refine ⟨u, fun m => ⟨h1 m, h2 m⟩, ho, tendsto_of_le_liminf_of_limsup_le ?_ (ends_at_most_number h hs (fun m => ⟨h1 m, h2 m⟩) ho)⟩
    rw [← hlim.liminf_eq]
    exact liminf_le_liminf (Eventually.of_forall fun m => (h4 m).le)

end Paths

/-! ## The number to beat and a fit in hand -/

section Hand

variable (h : ∀ row ∈ rows, row.Legal)
include h

/-- **A Weibull below the number to beat is not the best**, and there are others that are higher. -/
theorem below_is_not_best (hne : ∃ row, row ∈ rows) {a b : ℝ} (hlt : ((logLik rows a b : ℝ) : EReal) < numberToBeat rows) :
    ∃ a' b', 0 < a' ∧ 0 < b' ∧ logLik rows a b < logLik rows a' b' := by
  obtain ⟨q, h1, h2, -, h3⟩ := outside h hne hlt isCompact_empty (by simp)
  exact ⟨q.1, q.2, h1, h2, by exact_mod_cast h3⟩

/-- **A Weibull that reaches the number to beat proves that there is a best one**, at least as high. -/
theorem best_of_reaches {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hup : numberToBeat rows ≤ (logLik rows a b : ℝ)) :
    ∃ a' b', IsBest rows a' b' ∧ logLik rows a b ≤ logLik rows a' b' := by
  obtain ⟨a', b', hbest⟩ := (best_iff_reaches_number h).mpr ⟨a, b, ha, hb, hup⟩
  exact ⟨a', b', hbest, hbest.2.2 a b ha hb⟩

/-- A best answer reaches the number to beat. -/
lemma best_reaches (hne : ∃ row, row ∈ rows) {a b : ℝ} (hbest : IsBest rows a b) : numberToBeat rows ≤ (logLik rows a b : ℝ) := by
  by_contra hc
  obtain ⟨a', b', h1, h2, h3⟩ := below_is_not_best h hne (not_le.mp hc)
  exact absurd (hbest.2.2 a' b' h1 h2) (not_le.mpr h3)

/-- The number to beat is a number, or there is none (`⊥`), but where one age explains every row and a failure has a known age. -/
theorem number_ne_top (hs : ∃ row ∈ rows, row.Says) (hx : ¬(OneAgeExplains rows ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)) : numberToBeat rows ≠ ⊤ := by
  intro he
  have hx' : NoExactThen rows := fun k k' => hx ⟨(oneAge_iff_ages h).mpr k, k'⟩
  obtain ⟨u, hu, ho, hlim⟩ := ends_at_number h hs
  rw [he] at hlim
  obtain ⟨ψ, hψ, h5⟩ := runs_off_to_a_way (legal_plain h) (fullRank_plain hs) (fun he r hr x e => by
    obtain ⟨row, hrow, rfl⟩ := mem_plain_iff.mp hr
    exact hx ⟨ruleExplains_plain.mp he, row, hrow, x, e⟩) (u := fun m => ((u m).1, (u m).2, 0)) (fun m => hu m) (by
      intro K hK hp
      have hK' : IsCompact ((fun q : ℝ × ℝ × (Fin 0 → ℝ) => (q.1, q.2.1)) '' K) := hK.image (by fun_prop)
      have := ho _ hK' (by rintro _ ⟨q, hq, rfl⟩; exact hp q hq)
      filter_upwards [this] with m hm hin
      exact hm ⟨_, hin, rfl⟩)
  simp only [phLogLik_plain] at h5
  have h6 : Tendsto (fun m => logLik rows (u (ψ m)).1 (u (ψ m)).2) atTop atTop := EReal.tendsto_coe_nhds_top_iff.mp (hlim.comp hψ.tendsto_atTop)
  rcases h5 with h5 | ⟨v, -, h5⟩
  · obtain ⟨m, h7, h8⟩ := ((h5.eventually_lt_atBot 0).and (h6.eventually_gt_atTop 0)).exists
    linarith
  · exact not_tendsto_nhds_of_tendsto_atTop h6 v h5

end Hand

/-! ## One age explains every row -/

section OneAge

variable (h : ∀ row ∈ rows, row.Legal)
include h

/-- Without failures at known ages every row adds at most 0, and less if it says something. -/
lemma nonpos_rows (hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    ∀ row ∈ rows, row.logLik a b ≤ 0 ∧ (row.Says → row.logLik a b < 0) := by
  intro row hr
  have h0 : row.exact = 0 := exact_zero fun x e => hx ⟨row, hr, x, e⟩
  by_cases hs : row.Says
  · exact ⟨(Row.logLik_neg (h row hr) h0 hs ha hb).le, fun _ => Row.logLik_neg (h row hr) h0 hs ha hb⟩
  · rw [logLik_under, under_quiet (h row hr) hs]; exact ⟨le_rfl, fun k => absurd k hs⟩

omit h in
lemma sum_lt_of {f g : Row → ℝ} (hle : ∀ row ∈ rows, f row ≤ g row) (hlt : ∃ row ∈ rows, f row < g row) : (rows.map f).sum < (rows.map g).sum := by
  obtain ⟨r, hr, hlt⟩ := hlt
  exact List.sum_lt_sum _ _ hle ⟨r, hr, hlt⟩

lemma negative_all (hs : ∃ row ∈ rows, row.Says) (hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logLik rows a b < 0 := by
  obtain ⟨r, hr, hsay⟩ := hs
  have := sum_lt_of (rows := rows) (f := Row.logLik a b) (g := fun _ => 0) (fun row hr => (nonpos_rows h hx ha hb row hr).1) ⟨r, hr, (nonpos_rows h hx ha hb r hr).2 hsay⟩
  simpa [logLik] using this

/-- **Theorem 3, with a failure at a known age**: if one age explains every row the log-likelihood has no upper limit, as the failures gather there. -/
theorem no_limit_at_one_age (he : OneAgeExplains rows) (hx : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (M : ℝ) : ∃ a b, 0 < a ∧ 0 < b ∧ M < logLik rows a b := by
  obtain ⟨r, hr, -⟩ := id hx
  have : ((M : ℝ) : EReal) < numberToBeat rows := by
    rw [number_top fun k => k ((oneAge_iff_ages h).mp he) hx]; exact EReal.coe_lt_top _
  obtain ⟨q, h1, h2, -, h3⟩ := outside h ⟨r, hr⟩ this isCompact_empty (by simp)
  exact ⟨q.1, q.2, h1, h2, by exact_mod_cast h3⟩

/-- **Theorem 3, without one**: if there is room about that age the log-likelihood comes as near to 0 as one likes, and is below 0 for every Weibull. -/
theorem near_zero_at_one_age (hs : ∃ row ∈ rows, row.Says) (hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hlt : lastStart rows < firstEnd rows) :
    (∀ a b, 0 < a → 0 < b → logLik rows a b < 0) ∧ ∀ ε, 0 < ε → ∃ a b, 0 < a ∧ 0 < b ∧ -ε < logLik rows a b := by
  classical
  refine ⟨fun a b ha hb => negative_all h hs hx ha hb, fun ε hε => ?_⟩
  obtain ⟨r, hr, -⟩ := id hs
  have h0 : (0 : EReal) ≤ numberToBeat rows := by
    unfold numberToBeat
    rw [ite_eq_right (fun k => hx k.2), ite_eq_left hlt]
    exact le_sup_of_le_left (le_sup_of_le_left le_sup_left)
  have : (((-ε : ℝ)) : EReal) < numberToBeat rows := lt_of_lt_of_le (by exact_mod_cast neg_lt_zero.mpr hε) h0
  obtain ⟨q, h1, h2, -, h3⟩ := outside h ⟨r, hr⟩ this isCompact_empty (by simp)
  exact ⟨q.1, q.2, h1, h2, by exact_mod_cast h3⟩

/-- **Theorem 3**: if one age explains every row, and there is a failure at a known age or some room about that age, there is no best answer. -/
theorem none_at_one_age (hs : ∃ row ∈ rows, row.Says) (he : OneAgeExplains rows) (hor : (∃ row ∈ rows, ∃ x, row.seen = .failedAt x) ∨ lastStart rows < firstEnd rows) :
    ¬∃ a b, IsBest rows a b := by
  rintro ⟨a, b, ha, hb, hbest⟩
  by_cases hx : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x
  · obtain ⟨a', b', ha', hb', hlt⟩ := no_limit_at_one_age h he hx (logLik rows a b)
    exact absurd (hbest a' b' ha' hb') (not_le.mpr hlt)
  · obtain ⟨h1, h2⟩ := near_zero_at_one_age h hs hx (hor.resolve_left hx)
    obtain ⟨a', b', ha', hb', hlt⟩ := h2 (-logLik rows a b) (by linarith [h1 a b ha hb])
    rw [neg_neg] at hlt
    exact absurd (hbest a' b' ha' hb') (not_le.mpr hlt)

end OneAge

/-! ## Four things that are enough -/

/-- What the package asks of the rows (`settled`): some unit that was watched from the start was running at some age; some unit whose window has no end had failed by
some age; some unit was running at one age and had failed by another (or failed at a known age) in a window without a start or without an end; and no one age
explains every row. -/
def FourThings (rows : List Row) : Prop :=
  (∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt) ∧ (∃ row ∈ rows, row.r = ⊤ ∧ row.stop ≠ ⊤) ∧
    (∃ row ∈ rows, 0 < row.aliveAt ∧ row.stop ≠ ⊤ ∧ (row.l = 0 ∨ row.r = ⊤)) ∧ ¬OneAgeExplains rows

section Four

variable (h : ∀ row ∈ rows, row.Legal)
include h

/-- **Each of the four rules out one limit, and is needed for that**: the number to beat is `⊥` exactly if the four hold. -/
theorem number_bot_iff : numberToBeat rows = ⊥ ↔ FourThings rows := by
  classical
  have a1 : FallAllowed rows ↔ ¬∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt := by
    unfold FallAllowed
    push Not
    refine forall₂_congr fun row hr => ⟨fun k hl => ?_, fun k hp => ?_⟩
    · by_contra hc; exact (k (not_le.mp hc)).ne' hl
    · exact lt_of_le_of_ne (h row hr).2.1 fun e => absurd (k e.symm) (not_le.mpr hp)
  have a2 : RiseAllowed rows ↔ ¬∃ row ∈ rows, row.r = ⊤ ∧ row.stop ≠ ⊤ := by
    unfold RiseAllowed
    push Not
    exact forall₂_congr fun row hr => by tauto
  have a3 : FlatAllowed rows ↔ ¬∃ row ∈ rows, 0 < row.aliveAt ∧ row.stop ≠ ⊤ ∧ (row.l = 0 ∨ row.r = ⊤) := by
    unfold FlatAllowed
    push Not
    refine forall₂_congr fun row hr => ⟨fun k h1 h2 => ⟨(k h1 h2).1.ne', (k h1 h2).2⟩, fun k h1 h2 => ⟨?_, (k h1 h2).2⟩⟩
    exact lt_of_le_of_ne (h row hr).2.1 (Ne.symm (k h1 h2).1)
  have a4 := oneAge_iff_ages h
  unfold FourThings
  constructor
  · intro hb
    unfold numberToBeat at hb
    by_cases k1 : lastStart rows ≤ firstEnd rows ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x
    · rw [ite_eq_left k1] at hb; exact absurd hb top_ne_bot
    rw [ite_eq_right k1] at hb
    simp only [sup_eq_bot_iff] at hb
    refine ⟨?_, ?_, ?_, ?_⟩
    · by_contra hc
      have := hb.1.2
      rw [ite_eq_left (a1.mpr hc), iSup_eq_bot] at this
      exact EReal.coe_ne_bot _ (this ⟨1, one_pos⟩)
    · by_contra hc
      have := hb.2
      rw [ite_eq_left (a2.mpr hc), iSup_eq_bot] at this
      exact EReal.coe_ne_bot _ (this ⟨1, one_pos⟩)
    · by_contra hc
      have := hb.1.1.2
      rw [ite_eq_left (a3.mpr hc)] at this
      exact EReal.coe_ne_bot _ this
    · intro hc
      have := hb.1.1.1
      rcases (a4.mp hc).lt_or_eq with k | k
      · rw [ite_eq_left k] at this; exact EReal.coe_ne_bot 0 this
      · rw [ite_eq_right k.not_lt, ite_eq_left k] at this; exact EReal.coe_ne_bot _ this
  · rintro ⟨b1, b2, b3, b4⟩
    have hlt := not_le.mp fun k => b4 (a4.mpr k)
    unfold numberToBeat
    rw [ite_eq_right fun k => absurd k.1 (not_le.mpr hlt), ite_eq_right hlt.not_gt, ite_eq_right hlt.ne', ite_eq_right fun k => a3.mp k b3, ite_eq_right fun k => a1.mp k b1,
      ite_eq_right fun k => a2.mp k b2]
    simp

/-- **Theorem 5.** Where the four hold there is a best answer. -/
theorem best_of_four (h4 : FourThings rows) : ∃ a b, IsBest rows a b :=
  (best_iff_reaches_number h).mpr ⟨1, 1, one_pos, one_pos, by rw [(number_bot_iff h).mpr h4]; exact bot_le⟩

omit h in
lemma says_of_exact {row : Row} (hx : ∃ x, row.seen = .failedAt x) : row.Says := by
  obtain ⟨x, e⟩ := hx
  unfold Row.Says; rw [e]; trivial

omit h in
lemma exact_parts {row : Row} (h : row.Legal) (hx : ∃ x, row.seen = .failedAt x) : 0 < row.aliveAt ∧ row.stop ≠ ⊤ := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨x, e⟩ := hx
  simp only at e
  subst e
  exact ⟨lt_of_le_of_lt h.2.1 h.2.2.1, WithTop.coe_ne_top⟩

/-- a failure at a known age settles it once the first three things hold -/
lemma settles (hx : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (h1 : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt) (h2 : ∃ row ∈ rows, row.r = ⊤ ∧ row.stop ≠ ⊤)
    (h3 : ∃ row ∈ rows, 0 < row.aliveAt ∧ row.stop ≠ ⊤ ∧ (row.l = 0 ∨ row.r = ⊤)) : (∃ a b, IsBest rows a b) ↔ ¬OneAgeExplains rows := by
  refine ⟨fun hb he => ?_, fun he => best_of_four h ⟨h1, h2, h3, he⟩⟩
  obtain ⟨r, hr, hx'⟩ := id hx
  exact none_at_one_age h ⟨r, hr, says_of_exact hx'⟩ he (Or.inl hx) hb

/-- **Corollary 1.** Some unit without a window failed at a known age: there is a best answer exactly if no one age explains every row. -/
theorem best_iff_one_free_failure (hf : ∃ row ∈ rows, row.l = 0 ∧ row.r = ⊤ ∧ ∃ x, row.seen = .failedAt x) : (∃ a b, IsBest rows a b) ↔ ¬OneAgeExplains rows := by
  obtain ⟨r, hr, hl, ht, hx⟩ := hf
  obtain ⟨h1, h2⟩ := exact_parts (h r hr) hx
  exact settles h ⟨r, hr, hx⟩ ⟨r, hr, hl, h1⟩ ⟨r, hr, ht, h2⟩ ⟨r, hr, h1, h2, Or.inl hl⟩

/-- Corollary 1 for a unit without a window that is known to have failed between two ages: there is a best answer if no one age explains every row. -/
theorem best_of_one_free_range (hf : ∃ row ∈ rows, row.l = 0 ∧ row.r = ⊤ ∧ 0 < row.aliveAt ∧ row.stop ≠ ⊤) (he : ¬OneAgeExplains rows) : ∃ a b, IsBest rows a b := by
  obtain ⟨r, hr, hl, ht, h1, h2⟩ := hf
  exact best_of_four h ⟨⟨r, hr, hl, h1⟩, ⟨r, hr, ht, h2⟩, ⟨r, hr, h1, h2, Or.inl hl⟩, he⟩

/-- **Corollary 2.** No window has an end, some failure has a known age, and some unit that was watched from the start is more than found failed: there is a best
answer exactly if no one age explains every row. -/
theorem best_iff_late_any (hw : ∀ row ∈ rows, row.r = ⊤) (hx : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hs : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt) :
    (∃ a b, IsBest rows a b) ↔ ¬OneAgeExplains rows := by
  obtain ⟨r, hr, hx'⟩ := id hx
  obtain ⟨h1, h2⟩ := exact_parts (h r hr) hx'
  exact settles h hx hs ⟨r, hr, hw r hr, h2⟩ ⟨r, hr, h1, h2, Or.inr (hw r hr)⟩

/-- **Corollary 3.** Every unit was watched from the start, some failure has a known age, and some unit whose window has no end had failed by some age: the same. -/
theorem best_iff_right_any (hw : ∀ row ∈ rows, row.l = 0) (hx : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hs : ∃ row ∈ rows, row.r = ⊤ ∧ row.stop ≠ ⊤) :
    (∃ a b, IsBest rows a b) ↔ ¬OneAgeExplains rows := by
  obtain ⟨r, hr, hx'⟩ := id hx
  obtain ⟨h1, h2⟩ := exact_parts (h r hr) hx'
  exact settles h hx ⟨r, hr, hw r hr, h1⟩ hs ⟨r, hr, h1, h2, Or.inl (hw r hr)⟩

/-- **Theorem 4a.** Of the rows that say something no window has both a start and an end, none is known to have been alive at one age and failed by another, and the
units without a window all had failed or all were running. Then there is no best answer: the flat law explains every row, and no Weibull does. -/
theorem none_if_spread_out (hs : ∃ row ∈ rows, row.Says) (h1 : ∀ row ∈ rows, row.Says → ¬(0 < row.l ∧ row.r ≠ ⊤)) (h2 : ∀ row ∈ rows, row.Says → ¬(0 < row.aliveAt ∧ row.stop ≠ ⊤))
    (h3 : (∀ row ∈ rows, row.l = 0 → row.r = ⊤ → ¬row.EndsInside) ∨ ∀ row ∈ rows, row.l = 0 → row.r = ⊤ → ¬row.StartsInside) : ¬∃ a b, IsBest rows a b := by
  classical
  have hx : ¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x := by
    rintro ⟨r, hr, hx⟩
    exact h2 r hr (says_of_exact hx) (exact_parts (h r hr) hx)
  have hF : FlatAllowed rows := by
    intro row hr k1 k2
    by_cases hsay : row.Says
    · exact absurd ⟨k1, k2⟩ (h2 row hr hsay)
    · have s1 : ¬row.StartsInside := fun k => hsay (Row.says_of_inside (Or.inl k))
      have s2 : ¬row.EndsInside := fun k => hsay (Row.says_of_inside (Or.inr k))
      rw [starts_iff_lt (h row hr), not_lt] at s1
      rw [(ends_iff_lt (h row hr)).1, not_lt] at s2
      exact ⟨k1.trans_le s1, fun e => k2 (top_le_iff.mp (e ▸ s2))⟩
  have h0 : flatLawLik rows = 0 := by
    have e1 : twoShares (freeFailed rows) (freeRunning rows) = 0 := by
      rcases h3 with h3 | h3
      · have : freeFailed rows = 0 := by
          unfold freeFailed
          refine List.sum_eq_zero fun y hy => ?_
          obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
          exact ite_eq_right fun k => h3 row hr k.1 k.2.1 k.2.2
        rw [this, (twoShares_zero _).2]
      · have : freeRunning rows = 0 := by
          unfold freeRunning
          refine List.sum_eq_zero fun y hy => ?_
          obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
          exact ite_eq_right fun k => h3 row hr k.1 k.2.1 k.2.2
        rw [this, (twoShares_zero _).1]
    unfold flatLawLik
    rw [e1, add_zero]
    refine List.sum_eq_zero fun y hy => ?_
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    split_ifs with k
    · exact under_quiet (h row hr) (fun hsay => h1 row hr hsay k) _ _
    · rfl
  rintro ⟨a, b, hbest⟩
  obtain ⟨r, hr, -⟩ := id hs
  have k1 := best_reaches h ⟨r, hr⟩ hbest
  have k2 : (0 : EReal) ≤ numberToBeat rows := by
    unfold numberToBeat
    rw [ite_eq_right (fun k => hx k.2), ite_eq_left hF, h0]
    exact le_sup_of_le_left (le_sup_of_le_left le_sup_right)
  have k3 := negative_all h hs hx hbest.1 hbest.2.1
  exact absurd (k2.trans k1) (not_le.mpr (by exact_mod_cast k3))

end Four

end Surpyval.Truncated

#print axioms Surpyval.Truncated.ends_at_most_number
#print axioms Surpyval.Truncated.ends_at_number
#print axioms Surpyval.Truncated.best_of_reaches
#print axioms Surpyval.Truncated.below_is_not_best
#print axioms Surpyval.Truncated.number_ne_top
#print axioms Surpyval.Truncated.no_limit_at_one_age
#print axioms Surpyval.Truncated.near_zero_at_one_age
#print axioms Surpyval.Truncated.none_at_one_age
#print axioms Surpyval.Truncated.none_if_spread_out
#print axioms Surpyval.Truncated.number_bot_iff
#print axioms Surpyval.Truncated.best_of_four
#print axioms Surpyval.Truncated.best_iff_one_free_failure
#print axioms Surpyval.Truncated.best_of_one_free_range
#print axioms Surpyval.Truncated.best_iff_late_any
#print axioms Surpyval.Truncated.best_iff_right_any
