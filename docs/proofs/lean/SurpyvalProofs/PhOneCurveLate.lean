import SurpyvalProofs.PhOneCurveEnds

/-!
# The end of the one curve where all units entered late

Theorem 2a (d) of `docs/proofs/ph_one_curve.rst` (`curve_at_zero`). With `μ = s + log β` the log-likelihood goes on to the shape 0 (`anyLik` of `LateEntryAny.lean`), and there it is that of the laws whose hazard is constant in the log of the age (`edgeAny`). At the shape 0 it is that of an Exponential on the logs of the ages (`logRows`), so that Theorem 2 holds there too.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveLate

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveEnds

variable {p : ℕ}

/-- What is known, by the logs of the ages from `m` on. -/
noncomputable def logSeen (m : ℝ) : Seen → Seen
  | .failedAt x => .failedAt (log x - m)
  | .running x => .running (log x - m)
  | .failedBy x => .failedBy (log x - m)
  | .failedBetween a x => .failedBetween (log a - m) (log x - m)

/-- The row with the logs of the ages, from `m` on. A row that is watched from the age 0 is left as it is. -/
noncomputable def logRow (m : ℝ) (row : Row) : Row := if row.l = 0 then row else ⟨logSeen m row.seen, log row.l - m, ⊤, row.n⟩

/-- What is needed of the logs. -/
lemma logRow_facts {r : PHRow p} (h : r.row.Legal) (hr : r.row.r = ⊤) (hlate : r.row.Says → 0 < r.row.l) {m : ℝ} (hm : 0 < r.row.l → m ≤ log r.row.l) :
    (logRow m r.row).Legal ∧ (logRow m r.row).r = ⊤ ∧ ((logRow m r.row).StartsInside ↔ r.row.StartsInside) ∧ ((logRow m r.row).EndsInside ↔ r.row.EndsInside) ∧
    ∀ (c : ℝ) (κ : Fin p → ℝ), anyRow ⟨logRow m r.row, r.z⟩ (1, c, κ) = anyRow r (0, c, κ) + r.row.failed * log r.row.last := by
  obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
  have hr : r' = ⊤ := hr
  subst hr
  obtain ⟨hn, hl, h⟩ := h
  have hl : 0 ≤ l := hl
  by_cases l0 : l = 0
  · -- it says nothing: a unit that ran up to the age it came in
    subst l0
    have hno : ¬Row.Says ⟨seen, 0, ⊤, n⟩ := fun hs => lt_irrefl _ (hlate hs)
    have e : logRow m ⟨seen, 0, ⊤, n⟩ = ⟨seen, 0, ⊤, n⟩ := by unfold logRow; exact ite_eq_left rfl
    rw [e]
    cases seen with
    | failedAt x => exact absurd trivial hno
    | failedBy x => exact absurd (WithTop.coe_lt_top x) hno
    | failedBetween a x => exact absurd (Or.inr (WithTop.coe_lt_top x)) hno
    | running x =>
      have x0 : x = 0 := le_antisymm (not_lt.1 hno) h.1
      subst x0
      refine ⟨⟨hn, le_rfl, h⟩, rfl, Iff.rfl, Iff.rfl, fun c κ => ?_⟩
      simp only [anyRow, Row.failed, Row.found, Row.last, Row.lived, cum_self]; ring
  · have lp : 0 < l := lt_of_le_of_ne hl (Ne.symm l0)
    have hm := hm lp
    have hm : m ≤ log l := hm
    have e : logRow m ⟨seen, l, ⊤, n⟩ = ⟨logSeen m seen, log l - m, ⊤, n⟩ := ite_eq_right l0
    have lt : ∀ x y : ℝ, 0 < x → x < y → log x - m < log y - m := fun x y hx hxy => by linarith [log_lt_log hx hxy]
    have le : ∀ x y : ℝ, 0 < x → x ≤ y → log x - m ≤ log y - m := fun x y hx hxy => by linarith [log_le_log hx hxy]
    have iff : ∀ x : ℝ, l ≤ x → (log l - m < log x - m ↔ l < x) := fun x hx => by
      rw [sub_lt_sub_iff_right]; exact log_lt_log_iff lp (lp.trans_le hx)
    have cm : ∀ x y : ℝ, cum (log x - m) (log y - m) 1 = cum x y 0 := fun x y => by simp [cum]
    rw [e]
    cases seen with
    | failedAt x =>
      refine ⟨⟨hn, by linarith, lt l x lp h.1, le_top⟩, rfl, iff x h.1.le, ⟨fun _ => WithTop.coe_lt_top _, fun _ => WithTop.coe_lt_top _⟩, fun c κ => ?_⟩
      simp only [anyRow, logSeen, Row.failed, Row.found, Row.last, Row.lived, cm, place]; ring
    | running x =>
      refine ⟨⟨hn, by linarith, le l x lp h.1, WithTop.coe_lt_top _⟩, rfl, iff x h.1, Iff.rfl, fun c κ => ?_⟩
      simp only [anyRow, logSeen, Row.failed, Row.found, Row.last, Row.lived, cm, place]; ring
    | failedBy x =>
      refine ⟨⟨hn, by linarith, lt l x lp h.1, le_top⟩, rfl, Iff.rfl, ⟨fun _ => WithTop.coe_lt_top _, fun _ => WithTop.coe_lt_top _⟩, fun c κ => ?_⟩
      simp only [anyRow, logSeen, Row.failed, Row.found, Row.last, Row.lived, cm, place]; ring
    | failedBetween a x =>
      refine ⟨⟨hn, by linarith, le l a lp h.1, lt a x (lp.trans_le h.1) h.2.1, le_top⟩, rfl, iff a h.1, ⟨fun _ => WithTop.coe_lt_top _, fun _ => WithTop.coe_lt_top _⟩, fun c κ => ?_⟩
      simp only [anyRow, logSeen, Row.failed, Row.found, Row.last, Row.lived, cm, place]; ring

variable {rows : List (PHRow p)}

/-- At a shape above 0 it is the log-likelihood with the log rate `c - log b`. -/
lemma anyLik_shift (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) {b : ℝ} (hb : 0 < b) (k : ℝ × (Fin p → ℝ)) : anyLik rows (b, k.1, k.2) = linLik rows b (k + (-log b, 0)) := by
  rw [← phLogLik_eq_any h ht (e := (b, k.1, k.2)) hb]
  have e : scaleOf (b, k.1) = scaleAt b (exp (k.1 + -log b)) := by unfold scaleOf; simp only; rw [exp_add, exp_neg, exp_log hb, div_eq_mul_inv]
  simp only
  rw [e, phLogLik_rate]
  congr 1
  exact Prod.ext rfl (add_zero _).symm

lemma strict_translate {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {f : E → ℝ} (hf : StrictConcaveOn ℝ univ f) (v : E) : StrictConcaveOn ℝ univ fun k => f (k + v) := by
  refine ⟨convex_univ, fun x _ y _ hne s t hs ht hst => ?_⟩
  have := hf.2 (mem_univ (x + v)) (mem_univ (y + v)) (fun he => hne (add_right_cancel he)) hs ht hst
  have e : s • (x + v) + t • (y + v) = s • x + t • y + v := by
    have : v = (s + t) • v := by rw [hst, one_smul]
    nth_rw 3 [this]; module
  rwa [e] at this

lemma highest_translate {E : Type*} [AddCommGroup E] {f : E → ℝ} {k : E} (h : Highest f univ k) (v : E) : Highest (fun k => f (k + v)) univ (k - v) :=
  ⟨trivial, fun k' _ => by simp only [sub_add_cancel]; exact h.2 _ trivial⟩

/-- At the shape 0 it is the log-likelihood of an Exponential on the logs of the ages, less a constant. -/
lemma zero_rows (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hlate : ∀ r ∈ rows, r.row.Says → 0 < r.row.l) (hs : NotSeparated rows) : ∃ (rows' : List (PHRow p)) (K : ℝ), (∀ r ∈ rows', r.row.Legal) ∧ (∀ r ∈ rows', r.row.r = ⊤) ∧ NotSeparated rows' ∧ ∀ k : ℝ × (Fin p → ℝ), anyLik rows (0, k.1, k.2) = linLik rows' 1 k - K := by
  -- the rows on the logs of the ages
  obtain ⟨m, hm⟩ : ∃ m, ∀ r ∈ rows, 0 < r.row.l → m ≤ log r.row.l := by
    have key : ∀ l : List (PHRow p), ∃ m, ∀ r ∈ l, m ≤ log r.row.l := by
      intro l
      induction l with
      | nil => exact ⟨0, fun r hr => absurd hr List.not_mem_nil⟩
      | cons r l ih =>
        obtain ⟨m, hm⟩ := ih
        refine ⟨min m (log r.row.l), fun r' hr' => ?_⟩
        rcases List.mem_cons.1 hr' with rfl | hr'
        · exact min_le_right _ _
        · exact (min_le_left _ _).trans (hm r' hr')
    obtain ⟨m, hm⟩ := key rows; exact ⟨m, fun r hr _ => hm r hr⟩
  have F := fun r (hr : r ∈ rows) => logRow_facts (h r hr) (ht r hr) (hlate r hr) (hm r hr)
  set rows' := rows.map fun r => (⟨logRow m r.row, r.z⟩ : PHRow p) with hrows
  have mem : ∀ r' ∈ rows', ∃ r ∈ rows, r' = ⟨logRow m r.row, r.z⟩ := fun r' hr' => by obtain ⟨r, hr, e⟩ := List.mem_map.1 hr'; exact ⟨r, hr, e.symm⟩
  have h' : ∀ r ∈ rows', r.row.Legal := fun r' hr' => by obtain ⟨r, hr, rfl⟩ := mem r' hr'; exact (F r hr).1
  have ht' : ∀ r ∈ rows', r.row.r = ⊤ := fun r' hr' => by obtain ⟨r, hr, rfl⟩ := mem r' hr'; exact (F r hr).2.1
  have hs' : NotSeparated rows' := fun c κ hc => hs c κ fun r hr => by
    have := hc ⟨logRow m r.row, r.z⟩ (List.mem_map.2 ⟨r, hr, rfl⟩)
    exact ⟨fun h1 => this.1 ((F r hr).2.2.1.2 h1), fun h2 => this.2 ((F r hr).2.2.2.1.2 h2)⟩
  set K := (rows.map fun r => r.row.failed * log r.row.last).sum with hK
  refine ⟨rows', K, h', ht', hs', ?_⟩
  have at0 : ∀ k : ℝ × (Fin p → ℝ), anyLik rows (0, k.1, k.2) = linLik rows' 1 k - K := fun k => by
    have e := anyLik_shift h' ht' one_pos k
    rw [log_one, neg_zero] at e
    have z : k + ((0 : ℝ), (0 : Fin p → ℝ)) = k := add_zero k
    rw [z] at e
    rw [← e, anyLik, anyLik, hrows, hK, List.map_map, eq_sub_iff_add_eq, ← List.sum_map_add]
    exact congrArg List.sum (List.map_congr_left fun r hr => ((F r hr).2.2.2.2 k.1 k.2).symm)
  exact at0

/-- The log-likelihood on the shapes from 0 on. -/
noncomputable def fromZero (rows : List (PHRow p)) (b : {b : ℝ // 0 ≤ b}) (k : ℝ × (Fin p → ℝ)) : ℝ := anyLik rows (b, k.1, k.2)

lemma fromZero_pos (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) {b : ℝ} (hb : 0 < b) (k : ℝ × (Fin p → ℝ)) : fromZero rows ⟨b, hb.le⟩ k = linLik rows b (k + (-log b, 0)) := anyLik_shift h ht hb k

lemma fromZero_concave (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hlate : ∀ r ∈ rows, r.row.Says → 0 < r.row.l) (hs : NotSeparated rows) : ∀ b ∈ (univ : Set {b : ℝ // 0 ≤ b}), StrictConcaveOn ℝ univ (fromZero rows b) := by
  obtain ⟨rows', K, h', ht', hs', at0⟩ := zero_rows h ht hlate hs
  rintro ⟨b, hb⟩ -
  rcases hb.eq_or_lt with h0 | hb'
  · subst h0
    have e : fromZero rows ⟨0, hb⟩ = fun k => linLik rows' 1 k + -K := funext fun k => (at0 k).trans (sub_eq_add_neg _ _)
    rw [e]
    exact (strictConcave_linLik h' ht' hs'.fullRank one_pos).add_const (-K)
  · have e : fromZero rows ⟨b, hb⟩ = fun k => linLik rows b (k + (-log b, 0)) := funext fun k => fromZero_pos h ht hb' k
    rw [e]
    exact strict_translate (strictConcave_linLik h ht hs.fullRank hb') (-log b, 0)

lemma fromZero_top (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hlate : ∀ r ∈ rows, r.row.Says → 0 < r.row.l) (hs : NotSeparated rows) : ∀ b : {b : ℝ // 0 ≤ b}, ∃ k, Highest (fromZero rows b) univ k := by
  obtain ⟨rows', K, h', ht', hs', at0⟩ := zero_rows h ht hlate hs
  rintro ⟨b, hb⟩
  rcases hb.eq_or_lt with h0 | hb'
  · subst h0
    have e : fromZero rows ⟨0, hb⟩ = fun k => linLik rows' 1 k - K := funext at0
    obtain ⟨k, -, hk⟩ := ((one_curve_without_ends h' ht' hs'.fullRank).2.1 1 one_pos).2 hs'
    rw [e]
    exact ⟨k, trivial, fun k' _ => sub_le_sub_right (hk k' trivial) K⟩
  · have e : fromZero rows ⟨b, hb⟩ = fun k => linLik rows b (k + (-log b, 0)) := funext fun k => fromZero_pos h ht hb' k
    obtain ⟨k, hk⟩ := ((one_curve_without_ends h ht hs.fullRank).2.1 b hb').2 hs
    rw [e]
    exact ⟨_, highest_translate hk (-log b, 0)⟩

lemma fromZero_continuous (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hlate : ∀ r ∈ rows, r.row.Says → 0 < r.row.l) : ContinuousOn (fun q : {b : ℝ // 0 ≤ b} × (ℝ × (Fin p → ℝ)) => fromZero rows q.1 q.2) (univ ×ˢ univ) := by
  have c := anyLik_continuous_late h ht hlate
  have g : Continuous fun q : {b : ℝ // 0 ≤ b} × (ℝ × (Fin p → ℝ)) => ((q.1 : ℝ), q.2.1, q.2.2) := (continuous_subtypeVal.comp continuous_fst).prodMk ((continuous_fst.comp continuous_snd).prodMk (continuous_snd.comp continuous_snd))
  have mp : MapsTo (fun q : {b : ℝ // 0 ≤ b} × (ℝ × (Fin p → ℝ)) => ((q.1 : ℝ), q.2.1, q.2.2)) (univ ×ˢ univ) {e | 0 ≤ e.1} := fun q _ => q.1.2
  exact ContinuousOn.comp (g := anyLik rows) c g.continuousOn mp

/-- **Theorem 2a (d)** of ph_one_curve.rst. Let there be a curve, and let all units have entered late. As the shape goes to 0 the curve goes to the highest log-likelihood of the laws whose hazard is constant in the log of the age, which is reached. If no rule explains every row, there is a best answer exactly if the curve is at least that at some shape. -/
theorem curve_at_zero (h : ∀ r ∈ rows, r.row.Legal) (ht : ∀ r ∈ rows, r.row.r = ⊤) (hlate : ∀ r ∈ rows, r.row.Says → 0 < r.row.l) (hs : NotSeparated rows) :
    ∃ (c : ℝ) (κ : Fin p → ℝ), (∀ c' κ', edgeAny rows c' κ' ≤ edgeAny rows c κ) ∧ Tendsto (bestPHLik rows) (𝓝[>] 0) (𝓝 (edgeAny rows c κ)) ∧
      (¬RuleExplains rows → ((∃ a b g, IsPHBest rows a b g) ↔ ∃ b, 0 < b ∧ edgeAny rows c κ ≤ bestPHLik rows b)) := by
  have conc := fromZero_concave h ht hlate hs
  have top := fromZero_top h ht hlate hs
  have cont := fromZero_continuous h ht hlate
  have R : curveSet (fromZero rows) univ univ = univ := eq_univ_of_forall fun b => ⟨trivial, top b⟩
  have cc := (highestAt_continuous isOpen_univ isOpen_univ cont conc).2.2
  rw [R] at cc
  -- the curve, from 0 on
  set f : ℝ → ℝ := fun b => highCurve (fromZero rows) univ ⟨max b 0, le_max_right _ _⟩ with hf
  have cf : Continuous f := by
    have g : Continuous fun b : ℝ => (⟨max b 0, le_max_right _ _⟩ : {b : ℝ // 0 ≤ b}) := (continuous_id.max continuous_const).subtype_mk _
    exact (continuousOn_univ.1 cc).comp g
  have fb : ∀ b, 0 < b → f b = bestPHLik rows b := fun b hb => by
    have e : (⟨max b 0, le_max_right _ _⟩ : {b : ℝ // 0 ≤ b}) = ⟨b, hb.le⟩ := Subtype.ext (max_eq_left hb.le)
    have hb' : b ∈ bestPHShapes rows := by rw [best_at_every_shape h ht hs]; exact hb
    rw [← highCurve_linLik rows hb']
    have hR : b ∈ curveSet (linLik rows) (Ioi 0) univ := by rw [curveSet_linLik]; exact hb'
    show highCurve (fromZero rows) univ ⟨max b 0, _⟩ = _
    rw [e]
    have a1 := highestAt_spec (top ⟨b, hb.le⟩); have a2 := highestAt_spec hR.2
    refine le_antisymm ?_ ?_
    · show anyLik rows (b, _, _) ≤ _
      rw [anyLik_shift h ht hb]; exact a2.2 _ trivial
    · have := a1.2 (highestAt (linLik rows) univ b - (-log b, 0)) trivial
      have e2 : fromZero rows ⟨b, hb.le⟩ (highestAt (linLik rows) univ b - (-log b, 0)) = linLik rows b (highestAt (linLik rows) univ b) := by
        show anyLik rows (b, _, _) = _
        rw [anyLik_shift h ht hb, sub_add_cancel]
      rw [e2] at this; exact this
  set k0 := highestAt (fromZero rows) univ ⟨0, le_rfl⟩ with hk0
  have top0 := highestAt_spec (top ⟨0, le_rfl⟩)
  have f0 : f 0 = edgeAny rows k0.1 k0.2 := by
    have e : (⟨max 0 0, le_max_right _ _⟩ : {b : ℝ // 0 ≤ b}) = ⟨0, le_rfl⟩ := Subtype.ext (max_self 0)
    show highCurve (fromZero rows) univ ⟨max 0 0, _⟩ = _
    rw [e]; exact edgeAny_eq rows k0.1 k0.2
  have lim : Tendsto (bestPHLik rows) (𝓝[>] 0) (𝓝 (edgeAny rows k0.1 k0.2)) := by
    rw [← f0]
    refine ((cf.tendsto 0).mono_left nhdsWithin_le_nhds).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with b hb using fb b hb
  refine ⟨k0.1, k0.2, fun c' κ' => ?_, lim, fun hr => ⟨?_, ?_⟩⟩
  · have := top0.2 (c', κ') trivial
    rw [← edgeAny_eq, ← edgeAny_eq]; exact this
  · rintro ⟨a, b, g, hbest⟩
    refine ⟨b, hbest.2.1, le_of_tendsto lim ?_⟩
    filter_upwards [self_mem_nhdsWithin] with b' hb'
    rw [bestPHLik_eq hbest.1 fun a' g' ha' => hbest.2.2 a' b g' ha' hbest.2.1]
    exact curve_le fun a' g' ha' => hbest.2.2 a' b' g' ha' hb'
  · rintro ⟨b1, hb1, h1⟩
    -- the highest value from 0 on
    obtain ⟨B, hB⟩ := eventually_atTop.1 ((curve_far h ht hs hr).eventually_le_atBot (bestPHLik rows b1))
    set hi := max B b1
    obtain ⟨b, hb, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨b1, show b1 ∈ Icc 0 hi from ⟨hb1.le, le_max_right _ _⟩⟩ cf.continuousOn
    have all : ∀ b', 0 < b' → bestPHLik rows b' ≤ f b := fun b' hb' => by
      rcases le_or_gt b' hi with hh | hh
      · rw [← fb b' hb']; exact hmax ⟨hb'.le, hh⟩
      · refine (hB b' ((le_max_left _ _).trans hh.le)).trans ?_
        rw [← fb b1 hb1]; exact hmax ⟨hb1.le, le_max_right _ _⟩
    rcases hb.1.eq_or_lt with h0 | hb0
    · refine best_of_curve h ht hs hb1 fun b' hb' => (all b' hb').trans ?_
      rw [← h0, f0]; exact h1
    · exact best_of_curve h ht hs hb0 fun b' hb' => (all b' hb').trans_eq (fb b hb0)

end Surpyval.PhOneCurveLate

#print axioms Surpyval.PhOneCurveLate.curve_at_zero
