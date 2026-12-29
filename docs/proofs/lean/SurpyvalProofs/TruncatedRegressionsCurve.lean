import SurpyvalProofs.EveryLimit

/-!
# Units in groups: when there is no flat way, and the one curve to look at

Corollary 5 of `docs/proofs/truncated_regressions.rst`, and the second and third part of Corollary 9, for the Weibull (the smallest value's law of the log of the age). The first part of Corollary 9 is
`groups_best_iff_any`.

* `flat_way_of_groups`: in windows without an upper end there is no flat way exactly if one group has the two units that the page names.
* `curveAt` is the curve `p` of the page with its value at the shape 0. `curveAt_eq`: above 0 it is `shapeBest`. `curveAt_falls`: if no rule explains every row it falls to minus infinity as the shape grows.
  `curveAt_continuous`: it is continuous above 0, and at 0 too if every unit came late. `curveAt_highest`: so then it has a highest point on the shapes from 0 on.
  `late_groups_best_iff`: and there is a best answer exactly if there is such a point above 0 with the middles as Theorem 17 asks.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ} {rows : List (PHRow p)}

/-- **Corollary 5** of truncated_regressions.rst. No window has an upper end, and the covariates say only to which group a unit belongs. There is no flat way exactly if some group has a unit that was watched from
the start and was alive at some age, and a failure that is more than a unit watched from the start and found failed. -/
theorem flat_way_of_groups (hN : NamesGroups rows) (ht : ∀ r ∈ rows, r.row.r = ⊤) :
    (¬∃ theta, IsFlatWay rows theta) ↔ ∃ r1 ∈ rows, ∃ r2 ∈ rows, r1.z = r2.z ∧ (r1.row.l = 0 ∧ r1.row.StartsInside) ∧ r2.row.EndsOpen ∧ (0 < r2.row.l ∨ r2.row.StartsInside) := by
  constructor
  · intro h
    by_contra hn
    push Not at hn
    classical
    obtain ⟨c, kappa, hk⟩ := hN fun z => if ∃ r ∈ rows, r.z = z ∧ r.row.l = 0 ∧ r.row.StartsInside then 1 else 0
    refine h ⟨(c, kappa), fun r hr => ?_⟩
    have e : atRow r (c, kappa) = if ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.l = 0 ∧ r'.row.StartsInside then 1 else 0 := hk r hr
    rw [e]
    refine ⟨fun hs h0 => ⟨ht r hr, ?_⟩, fun _ _ => by split_ifs <;> norm_num, fun _ _ _ => by split_ifs <;> norm_num, fun ho hm => ?_⟩
    · rw [ite_eq_left ⟨r, hr, rfl, h0, hs⟩]
    · rw [ite_eq_right]
      rintro ⟨r', hr', hz, h0, hs⟩
      obtain ⟨h1, h2⟩ := hn r' hr' r hr hz ⟨h0, hs⟩ ho
      rcases hm with hm | hm
      · exact absurd hm (not_lt.2 h1)
      · exact h2 hm
  · rintro ⟨r1, h1, r2, h2, hz, ⟨h0, hs⟩, ho, hm⟩ ⟨theta, hw⟩
    have k1 := ((hw r1 h1).1 hs h0).2
    have k2 := (hw r2 h2).2.2.2 ho hm
    have : atRow r1 theta = atRow r2 theta := by unfold atRow; rw [hz]
    linarith

/-! ## The curve -/

/-- The highest log-likelihood (the least upper bound) at the shape `b`, over the constant and the coefficients. At 0 it is that of the laws whose hazard is constant in the log of the age. -/
noncomputable def curveAt (rows : List (PHRow p)) (b : ℝ) : ℝ := ⨆ k : ℝ × (Fin p → ℝ), allAdds rows (b, k)

lemma allAdds_at (h : ∀ r ∈ rows, r.row.Legal) {b0 : ℝ} (hb0 : 0 ≤ b0) (hl : ∀ r ∈ rows, 0 < r.row.l ∨ 0 < b0) (k : ℝ × (Fin p → ℝ)) :
    Tendsto (fun b => allAdds rows (b, k)) (𝓝 b0) (𝓝 (allAdds rows (b0, k))) := by
  unfold allAdds
  exact tendsto_list_sum rows fun r hr => Row.adds_continuous (h r hr) tendsto_id hb0 (hl r hr) tendsto_const_nhds (exp_pos _)

/-- A shape above 0, near `b0`, at which the log-likelihood is near. -/
lemma shape_near (h : ∀ r ∈ rows, r.row.Legal) {b0 : ℝ} (hb0 : 0 ≤ b0) (hl : ∀ r ∈ rows, 0 < r.row.l ∨ 0 < b0) (k : ℝ × (Fin p → ℝ)) {d : ℝ} (hd : 0 < d) :
    ∃ b, 0 < b ∧ |b - b0| < d ∧ |allAdds rows (b, k) - allAdds rows (b0, k)| < d := by
  have h1 := (Metric.tendsto_nhds.1 (allAdds_at h hb0 hl k) d hd).filter_mono (nhdsWithin_le_nhds (s := Ioi b0))
  have h2 := (Metric.tendsto_nhds.1 (tendsto_id (α := ℝ) (x := 𝓝 b0)) d hd).filter_mono (nhdsWithin_le_nhds (s := Ioi b0))
  obtain ⟨b, ⟨h1, h2⟩, h3⟩ := ((h1.and h2).and self_mem_nhdsWithin).exists
  exact ⟨b, hb0.trans_lt h3, h2, h1⟩

/-- Members whose shapes tend to `b0`: the log-likelihood falls to minus infinity, or it tends to a number that is no more than any bound of the shape `b0`. -/
lemma near_shape (h : ∀ r ∈ rows, r.row.Legal) {b0 : ℝ} (hb0 : 0 ≤ b0) (hl : ∀ r ∈ rows, 0 < r.row.l ∨ 0 < b0) {X : Type*} {U : Ultrafilter X} {e : X → ℝ × ℝ × (Fin p → ℝ)}
    (hp : ∀ᶠ t in U, 0 < (e t).1) (hb : Tendsto (fun t => (e t).1) U (𝓝 b0)) :
    Tendsto (fun t => allAdds rows (e t)) U atBot ∨ ∃ v, Tendsto (fun t => allAdds rows (e t)) U (𝓝 v) ∧ ∀ c, (∀ k, allAdds rows (b0, k) ≤ c) → v ≤ c := by
  have : Finite {r // r ∈ rows} := (List.finite_toSet rows).to_subtype
  choose L hL using fun r : PHRow p => limit_exists U fun t => atRow r (e t).2
  have key := sum_cases (U := (U : Filter X)) (l := rows) (F := fun r t => r.row.adds (e t).1 (exp (atRow r (e t).2)))
    (G := fun r => r.row.middleValue b0 (L r)) (good := fun r => (r.row.StartsInside → L r ≠ ⊤) ∧ (r.row.EndsOpen → L r ≠ ⊥)) (by
      intro r hr
      by_cases hg : (r.row.StartsInside → L r ≠ ⊤) ∧ (r.row.EndsOpen → L r ≠ ⊥)
      · exact Or.inl ⟨hg, Row.middle_limit (h r hr) hb hp hb0 (hl r hr) (hL r) hg.1 hg.2⟩
      · exact Or.inr (Row.middle_falls (h r hr) hb hp hb0 (hl r hr) (hL r) (by tauto)))
  rcases key with key | ⟨good, key⟩
  · exact Or.inl key
  refine Or.inr ⟨_, key, fun c hc => ?_⟩
  obtain ⟨⟨v, hv⟩, k, hkk⟩ := way_behind (U := (U : Filter X)) (a := fun r : {r // r ∈ rows} => atRowL r.1) (w := fun t => (e t).2) (L := fun r => L r.1) fun r => hL r.1
  have ray : ∀ r ∈ rows, rayEnd (atRow r k) (atRow r v) = L r := fun r hr => by
    obtain ⟨h1, h2, h3⟩ := hv ⟨r, hr⟩
    have h1 : L r = ⊤ → 0 < atRow r v := h1
    have h2 : L r = ⊥ → atRow r v < 0 := h2
    have h3 : L r ≠ ⊥ → L r ≠ ⊤ → atRow r v = 0 := h3
    have h4 : L r ≠ ⊥ → L r ≠ ⊤ → atRow r k = (L r).toReal := hkk ⟨r, hr⟩
    unfold rayEnd
    by_cases hbot : L r = ⊥
    · have := h2 hbot
      rw [ite_eq_right this.ne, ite_eq_right (not_lt.2 this.le), hbot]
    by_cases ht : L r = ⊤
    · have := h1 ht
      rw [ite_eq_right this.ne', ite_eq_left this, ht]
    · rw [ite_eq_left (h3 hbot ht), h4 hbot ht, EReal.coe_toReal ht hbot]
  -- members at shapes nearer and nearer to `b0`, along the way behind
  choose b hbp hbn hbv using fun T : ℝ => shape_near h hb0 hl (k + T • v) (exp_pos (-T))
  have z : Tendsto (fun T : ℝ => exp (-T)) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero
  have hbt : Tendsto b atTop (𝓝 b0) := by
    have := squeeze_zero_norm (fun T => (Real.norm_eq_abs _).trans_le (hbn T).le) z
    simpa using this.add_const b0
  have lim : Tendsto (fun T : ℝ => allAdds rows (b T, k + T • v)) atTop (𝓝 (rows.map fun r => r.row.middleValue b0 (L r)).sum) := by
    unfold allAdds
    refine tendsto_list_sum rows fun r hr => ?_
    have := Row.middle_limit (U := atTop) (b := b) (w := fun T => atRow r k + T * atRow r v) (h r hr) hbt (Eventually.of_forall hbp) hb0 (hl r hr) (ray_tendsto _ _)
      (by rw [ray r hr]; exact (good r hr).1) (by rw [ray r hr]; exact (good r hr).2)
    rw [ray r hr] at this
    refine this.congr fun T => ?_
    simp only [atRow_add, atRow_smul]
  have up := le_of_tendsto_of_tendsto' lim (z.const_add c) fun T => by
    have h1 := (abs_lt.1 (hbv T)).2
    have h2 := hc (k + T • v)
    linarith
  simpa using up

/-- The log-likelihood at one shape has an upper bound. -/
lemma shape_bounded (h : ∀ r ∈ rows, r.row.Legal) {b0 : ℝ} (hb0 : 0 ≤ b0) (hl : ∀ r ∈ rows, 0 < r.row.l ∨ 0 < b0) : BddAbove (range fun k : ℝ × (Fin p → ℝ) => allAdds rows (b0, k)) := by
  by_contra hn
  have far : ∀ m : ℕ, ∃ k, (m : ℝ) < allAdds rows (b0, k) := fun m => by
    by_contra hm
    push Not at hm
    exact hn ⟨m, by rintro _ ⟨k, rfl⟩; exact hm k⟩
  choose k hk using far
  choose b hbp hbn hbv using fun m : ℕ => shape_near h hb0 hl (k m) (exp_pos (-(m : ℝ)))
  have z : Tendsto (fun m : ℕ => exp (-(m : ℝ))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp tendsto_natCast_atTop_atTop
  have hbt : Tendsto b atTop (𝓝 b0) := by
    have := squeeze_zero_norm (fun T => (Real.norm_eq_abs _).trans_le (hbn T).le) z
    simpa using this.add_const b0
  have up : Tendsto (fun m => allAdds rows (b m, k m)) atTop atTop := by
    refine tendsto_atTop_mono (fun m => ?_) (tendsto_atTop_add_const_right _ (-1 : ℝ) tendsto_natCast_atTop_atTop)
    have h1 := (abs_lt.1 (hbv m)).1
    have h2 := hk m
    have h3 : exp (-(m : ℝ)) ≤ 1 := exp_le_one_iff.2 (by have := Nat.cast_nonneg (α := ℝ) m; linarith)
    linarith
  set U : Ultrafilter ℕ := Ultrafilter.of atTop
  have hU : (U : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
  rcases near_shape (U := U) (e := fun m => (b m, k m)) h hb0 hl (Eventually.of_forall hbp) (hbt.mono_left hU) with k1 | ⟨v, k1, -⟩
  · obtain ⟨m, h1, h2⟩ := (((up.mono_left hU).eventually_gt_atTop 0).and (k1.eventually_lt_atBot 0)).exists
    exact lt_asymm h1 h2
  · exact not_tendsto_nhds_of_tendsto_atTop (up.mono_left hU) v k1

lemma le_curveAt (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 ≤ b) (hl : ∀ r ∈ rows, 0 < r.row.l ∨ 0 < b) (k : ℝ × (Fin p → ℝ)) : allAdds rows (b, k) ≤ curveAt rows b :=
  le_ciSup (f := fun k => allAdds rows (b, k)) (shape_bounded h hb hl) k

/-- Above 0 the curve is the one of `Groups.lean`. -/
theorem curveAt_eq (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) : curveAt rows b = shapeBest rows b := by
  have hl : ∀ r ∈ rows, 0 < r.row.l ∨ 0 < b := fun _ _ => Or.inr hb
  have bdd : BddAbove (range fun q : {a : ℝ // 0 < a} × (Fin p → ℝ) => phLogLik rows q.1 b q.2) := ⟨curveAt rows b, by
    rintro _ ⟨q, rfl⟩
    simp only
    rw [phLogLik_eq_adds' h q.2 q.1.2 hb]
    exact le_curveAt h hb.le hl _⟩
  refine le_antisymm (ciSup_le fun k => ?_) (shapeBest_le fun a g ha => ?_)
  · rw [← phLogLik_eq_adds h (e := (b, k)) hb]
    exact le_shapeBest bdd (scaleOf_pos (p := (b, k.1)) hb) _
  · rw [phLogLik_eq_adds' h g ha hb]
    exact le_curveAt h hb.le hl _

/-- **Corollary 9** of truncated_regressions.rst, the second part: if no rule explains every row, the curve falls to minus infinity as the shape grows. (With any covariates.) -/
theorem curveAt_falls (h : ∀ r ∈ rows, r.row.Legal) (hr : ¬RuleExplains rows) : Tendsto (curveAt rows) atTop atBot := by
  have near : ∀ b, ∃ k, curveAt rows b - 1 < allAdds rows (b, k) := fun b => exists_lt_of_lt_ciSup (sub_one_lt _)
  choose k hk using near
  have lim : Tendsto (fun b => allAdds rows (b, k b)) atTop atBot := by
    refine tendsto_iff_ultrafilter _ _ _ |>.2 fun U hU => ?_
    exact run_off_no_rule (U := U) (e := fun b => (b, k b)) h hr hU
  refine tendsto_atBot_mono (fun b => ?_) (tendsto_atBot_add_const_right _ (1 : ℝ) lim)
  linarith [hk b]

/-- The curve is continuous at each shape above 0, and at 0 from above if every unit came late. -/
theorem curveAt_continuous (h : ∀ r ∈ rows, r.row.Legal) {b0 : ℝ} (hb0 : 0 ≤ b0) (hl : ∀ r ∈ rows, 0 < r.row.l ∨ 0 < b0) : Tendsto (curveAt rows) (𝓝[Ioi 0] b0) (𝓝 (curveAt rows b0)) := by
  refine tendsto_order.2 ⟨fun a ha => ?_, fun a ha => ?_⟩
  · obtain ⟨k, hk⟩ := exists_lt_of_lt_ciSup ha
    have h1 := ((allAdds_at h hb0 hl k).eventually_const_lt hk).filter_mono (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
    have h2 : ∀ᶠ b in 𝓝[Ioi 0] b0, 0 < b := self_mem_nhdsWithin
    filter_upwards [h1, h2] with b h1 h2
    exact h1.trans_le (le_curveAt h h2.le (fun _ _ => Or.inr h2) k)
  · by_contra hn
    have hf : ∃ᶠ b in 𝓝[Ioi 0] b0, a ≤ curveAt rows b := by
      refine (not_eventually.1 hn).mono fun b hb => not_lt.1 hb
    set c := (curveAt rows b0 + a) / 2 with hc
    have near : ∀ b, a ≤ curveAt rows b → ∃ k, c < allAdds rows (b, k) := fun b hb => exists_lt_of_lt_ciSup ((show c < a by rw [hc]; linarith).trans_le hb)
    classical
    choose! k hk using near
    have : ((𝓝[Ioi 0] b0) ⊓ 𝓟 {b | a ≤ curveAt rows b}).NeBot := frequently_mem_iff_neBot.1 hf
    set U : Ultrafilter ℝ := Ultrafilter.of ((𝓝[Ioi 0] b0) ⊓ 𝓟 {b | a ≤ curveAt rows b})
    have hU : (U : Filter ℝ) ≤ (𝓝[Ioi 0] b0) ⊓ 𝓟 {b | a ≤ curveAt rows b} := Ultrafilter.of_le _
    have u1 : ∀ᶠ b in (U : Filter ℝ), 0 < b := hU.trans inf_le_left self_mem_nhdsWithin
    have u2 : Tendsto (fun b : ℝ => b) U (𝓝 b0) := (hU.trans inf_le_left).trans nhdsWithin_le_nhds
    have u3 : ∀ᶠ b in (U : Filter ℝ), a ≤ curveAt rows b := hU.trans inf_le_right (mem_principal_self _)
    rcases near_shape (U := U) (e := fun b => (b, k b)) h hb0 hl u1 u2 with k1 | ⟨v, k1, k2⟩
    · obtain ⟨b, h1, h2⟩ := (u3.and (k1.eventually_lt_atBot c)).exists
      exact lt_asymm (hk b h1) h2
    · have h1 := ge_of_tendsto k1 (u3.mono fun b hb => (hk b hb).le)
      have h2 := k2 _ (le_curveAt h hb0 hl)
      rw [hc] at h1; linarith

/-- **Corollary 9** of truncated_regressions.rst, the third part: if every unit came late the curve tends to its value for the laws whose hazard is constant in the log of the age, as the shape falls to 0. -/
theorem shapeBest_to_zero (h : ∀ r ∈ rows, r.row.Legal) (hl : ∀ r ∈ rows, 0 < r.row.l) : Tendsto (shapeBest rows) (𝓝[>] 0) (𝓝 (curveAt rows 0)) := by
  have := curveAt_continuous h le_rfl fun r hr => Or.inl (hl r hr)
  refine this.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with b hb using curveAt_eq h hb

/-- If every unit came late and no rule explains every row, the curve has a highest point on the shapes from 0 on. -/
theorem curveAt_highest (h : ∀ r ∈ rows, r.row.Legal) (hl : ∀ r ∈ rows, 0 < r.row.l) (hr : ¬RuleExplains rows) : ∃ b, 0 ≤ b ∧ ∀ b', 0 ≤ b' → curveAt rows b' ≤ curveAt rows b := by
  have cont : ContinuousOn (curveAt rows) (Ici 0) := fun b hb => by
    have := curveAt_continuous h hb fun r hr => Or.inl (hl r hr)
    rcases eq_or_lt_of_le (mem_Ici.1 hb) with h0 | h0
    · subst h0
      exact continuousWithinAt_Ioi_iff_Ici.1 this
    · rw [(isOpen_Ioi (a := (0 : ℝ))).nhdsWithin_eq h0] at this
      exact ContinuousAt.continuousWithinAt this
  obtain ⟨B, hB⟩ := ((curveAt_falls h hr).eventually_le_atBot (curveAt rows 0)).exists_forall_of_atTop
  obtain ⟨b, hb, hmax⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := max B 0)).exists_isMaxOn ⟨0, le_rfl, le_max_right _ _⟩ (cont.mono fun x hx => hx.1)
  refine ⟨b, hb.1, fun b' hb' => ?_⟩
  by_cases hc : b' ≤ max B 0
  · exact hmax ⟨hb', hc⟩
  · exact (hB b' ((le_max_left _ _).trans (not_le.1 hc).le)).trans (hmax ⟨le_rfl, le_max_right _ _⟩)

/-- **Corollary 9** of truncated_regressions.rst, all of it where every unit came late and no rule explains every row: there is a best answer exactly if the curve on the shapes from 0 on is highest at some shape
above 0, with the middles as Theorem 17 asks there. -/
theorem late_groups_best_iff (h : ∀ r ∈ rows, r.row.Legal) (hl : ∀ r ∈ rows, 0 < r.row.l) (hN : NamesGroups rows) (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside) :
    (∃ a b g, IsPHBest rows a b g) ↔ ∃ b, 0 < b ∧ (∀ b', 0 ≤ b' → curveAt rows b' ≤ curveAt rows b) ∧
      ∀ r ∈ rows, (∃ r' ∈ rows, r'.z = r.z ∧ r'.row.EndsOpen) ∨ 0 < middles (groupRows rows r.z) b := by
  rw [groups_best_iff_any h hN hA]
  refine exists_congr fun b => and_congr_right fun hb => and_congr_left fun _ => ⟨fun hm b' hb' => ?_, fun hm b' hb' => ?_⟩
  · rw [curveAt_eq h hb]
    rcases eq_or_lt_of_le hb' with h0 | h0
    · subst h0
      refine le_of_tendsto (shapeBest_to_zero h hl) ?_
      filter_upwards [self_mem_nhdsWithin] with b' hb' using hm b' hb'
    · rw [curveAt_eq h h0]; exact hm b' h0
  · rw [← curveAt_eq h hb, ← curveAt_eq h hb']; exact hm b' hb'.le

#print axioms late_groups_best_iff
#print axioms flat_way_of_groups
#print axioms curveAt_falls
#print axioms shapeBest_to_zero
#print axioms curveAt_highest

end Surpyval
