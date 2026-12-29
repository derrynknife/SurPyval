import SurpyvalProofs.LogisticPeaksOneShape
import SurpyvalProofs.LogisticEntry

/-!
# Where nothing is looked for

What `docs/proofs/logistic_peaks.rst` says under "Where nothing is looked for": failures at known ages and units still running, all seen from one age, have one peak at most (Theorem 7a of `truncated.rst`, `logistic_top_best`), and, as the law is its own mirror image, so have failures at known ages and
units found failed, all of which are in the data because they failed by one age.
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksMirror

open LogisticPeaksRows LogisticPeaksOneShape

variable {ι : Type*} [Fintype ι]

/-- The end of a stretch seen in the mirror, a start. -/
noncomputable def endToStart : WithTop ℝ → WithBot ℝ
  | ⊤ => ⊥
  | (y : ℝ) => ((-y : ℝ) : WithBot ℝ)

/-- The start of a stretch seen in the mirror, an end. -/
noncomputable def startToEnd : WithBot ℝ → WithTop ℝ
  | ⊥ => ⊤
  | (x : ℝ) => ((-x : ℝ) : WithTop ℝ)

/-- A row with every age turned about 0. -/
noncomputable def mirror (row : AgeRow) : AgeRow where
  seen := match row.seen with
    | .failedAt x => .failedAt (-x)
    | .running x => .failedBy (-x)
    | .failedBy x => .running (-x)
    | .failedBetween x y => .failedBetween (-y) (-x)
  l := endToStart row.r
  r := startToEnd row.l
  n := row.n

lemma share_mirror (b a y : ℝ) : share b (-a) (-y) = 1 - share b a y := by
  rw [one_sub_share]; unfold share; congr 3; ring

/-- **The law is its own mirror image**: the log-likelihood of the rows in the mirror at `(b, -a)` is that of the rows at `(b, a)`. -/
theorem logisticPeaks_mirror (D : ι → AgeRow) (b a : ℝ) : ageLik (fun i => mirror (D i)) b (-a) = ageLik D b a := by
  have h1 : ∀ r, shareStart b (-a) (endToStart r) = 1 - shareEnd b a r := fun r => by
    induction r using WithTop.recTopCoe with
    | top => change (0 : ℝ) = 1 - 1; norm_num
    | coe y => exact share_mirror b a y
  have h2 : ∀ l, shareEnd b (-a) (startToEnd l) = 1 - shareStart b a l := fun l => by
    induction l using WithBot.recBotCoe with
    | bot => change (1 : ℝ) = 1 - 0; norm_num
    | coe x => exact share_mirror b a x
  have h3 : ∀ l r, inStretch b (-a) (endToStart r) (startToEnd l) = inStretch b a l r := fun l r => by unfold inStretch; rw [h1, h2]; ring
  refine Finset.sum_congr rfl fun i _ => ?_
  have e : (mirror (D i)).chance b (-a) = (D i).chance b a := by
    generalize D i = row
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => change shareDens b (-a) (-x) = shareDens b a x; unfold shareDens; rw [share_mirror]; ring
    | running x => exact h3 x r
    | failedBy x => exact h3 l x
    | failedBetween x y => exact h3 x y
  rw [e]
  change (D i).n * (_ - log (inStretch b (-a) (endToStart (D i).r) (startToEnd (D i).l))) = _
  rw [h3]

/-- Failures at known ages and units still running, all seen from the age `s`, to no end. -/
def SeenFrom (s : ℝ) (row : AgeRow) : Prop := 0 < row.n ∧ row.l = (s : WithBot ℝ) ∧ row.r = ⊤ ∧ ∃ x, s < x ∧ (row.seen = .failedAt x ∨ row.seen = .running x)

/-- Failures at known ages and units found failed, all in the data because they failed by the age `s`. -/
def SeenTo (s : ℝ) (row : AgeRow) : Prop := 0 < row.n ∧ row.l = ⊥ ∧ row.r = (s : WithTop ℝ) ∧ ∃ x, x < s ∧ (row.seen = .failedAt x ∨ row.seen = .failedBy x)

/-- These rows are the ones of `LogisticEntry.lean`, with `μ = a / b` and `σ = 1 / b`. -/
lemma seen_rows {D : ι → AgeRow} {s : ℝ} (hD : ∀ i, SeenFrom s (D i)) (hf : ∃ i x, (D i).seen = .failedAt x) : ∃ rows : List Row, OneEntry rows s ∧ ∀ b a, 0 < b → ageLik D b a = logisLik rows (a / b) (1 / b) := by
  classical
  set rows : List Row := (Finset.univ : Finset ι).toList.map fun i => ⟨(D i).seen, s, ⊤, (D i).n⟩ with hrows
  have mem : ∀ row ∈ rows, ∃ i, row = ⟨(D i).seen, s, ⊤, (D i).n⟩ := fun row hr => by
    obtain ⟨i, -, e⟩ := List.mem_map.mp hr
    exact ⟨i, e.symm⟩
  have one : OneEntry rows s := by
    refine ⟨fun row hr => ?_, fun row hr => ?_, fun row hr => ?_, fun row hr => ?_, ?_⟩
    · obtain ⟨i, rfl⟩ := mem row hr
      obtain ⟨-, -, -, x, -, hx⟩ := hD i
      exact ⟨rfl, x, hx⟩
    · obtain ⟨i, rfl⟩ := mem row hr; exact (hD i).1
    · obtain ⟨i, rfl⟩ := mem row hr; rfl
    · obtain ⟨i, rfl⟩ := mem row hr
      obtain ⟨-, -, -, x, hsx, hx⟩ := hD i
      rcases hx with hx | hx <;> simp only [Row.last, hx] <;> exact hsx
    · obtain ⟨i, x, hx⟩ := hf
      exact ⟨_, List.mem_map.mpr ⟨i, Finset.mem_toList.mpr (Finset.mem_univ i), rfl⟩, x, hx⟩
  -- the two log-likelihoods are the same
  have eq : ∀ b a, 0 < b → ageLik D b a = logisLik rows (a / b) (1 / b) := by
    intro b a hb
    unfold logisLik ageLik
    rw [hrows, List.map_map, Finset.sum_map_toList]
    refine Finset.sum_congr rfl fun i _ => ?_
    have ez : ∀ x, (x - a / b) / (1 / b) = b * x - a := fun x => by field_simp
    have eS : ∀ x, logisSurv (a / b) (1 / b) x = 1 - share b a x := fun x => by unfold logisSurv; rw [ez, one_sub_share]
    have eF : ∀ x, logisDens (a / b) (1 / b) x = shareDens b a x := fun x => by
      unfold logisDens shareDens; rw [ez, one_sub_share]; unfold share
      rw [exp_neg]; have := exp_pos (b * x - a); field_simp; ring
    obtain ⟨hn, hl, hr, x, hsx, hx⟩ := hD i
    simp only [Function.comp]
    generalize D i = row at hn hl hr hx ⊢
    obtain ⟨seen, l, r, n⟩ := row
    simp only at hl hr hx
    subst hl; subst hr
    rcases hx with rfl | rfl
    · change n * (log (shareDens b a x) - log (1 - share b a s)) = n * (log (logisDens (a / b) (1 / b) x) - log (logisSurv (a / b) (1 / b) s))
      rw [eS, eF]
    · change n * (log (1 - share b a x) - log (1 - share b a s)) = n * (log (logisSurv (a / b) (1 / b) x) - log (logisSurv (a / b) (1 / b) s))
      rw [eS, eS]
  exact ⟨rows, one, eq⟩

/-- **Where nothing is looked for**, seen from one age: a member at which the log-likelihood has the slope 0 is above every other member, so there is one at most. -/
theorem logisticPeaks_seen_from_flat {D : ι → AgeRow} {s : ℝ} (hD : ∀ i, SeenFrom s (D i)) (hf : ∃ i x, (D i).seen = .failedAt x) {b a : ℝ} (hb : 0 < b) (h : HasFDerivAt (fun q : ℝ × ℝ => ageLik D q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (b, a)) {b' a' : ℝ} (hb' : 0 < b') (hne : (b', a') ≠ (b, a)) :
    ageLik D b' a' < ageLik D b a := by
  obtain ⟨rows, one, eq⟩ := seen_rows hD hf
  have hs : 0 < 1 / b := one_div_pos.mpr hb
  have back : ∀ m σ : ℝ, 0 < σ → logisLik rows m σ = ageLik D (1 / σ) (m / σ) := fun m σ hσ => by
    rw [eq _ _ (one_div_pos.mpr hσ), one_div_one_div]; congr 1; field_simp
  have e1 : 1 / (1 / b) = b := one_div_one_div b
  have e2 : a / b / (1 / b) = a := by field_simp
  -- along any smooth way through the member the slope is 0
  have way : ∀ (u v : ℝ → ℝ) (t : ℝ) (u' v' : ℝ), HasDerivAt u u' t → HasDerivAt v v' t → u t = b → v t = a → HasDerivAt (fun t => ageLik D (u t) (v t)) 0 t := fun u v t u' v' hu hv eu ev => by
    have hc : HasDerivAt (fun t => (u t, v t)) (u', v') t := hu.prodMk hv
    have h' : HasFDerivAt (fun q : ℝ × ℝ => ageLik D q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (u t, v t) := by rw [eu, ev]; exact h
    exact HasFDerivAt.comp_hasDerivAt t h' hc
  have d1 : HasDerivAt (fun m => logisLik rows m (1 / b)) 0 (a / b) :=
    (way (fun _ => 1 / (1 / b)) (fun m => m / (1 / b)) (a / b) _ _ (hasDerivAt_const _ _) ((hasDerivAt_id _).div_const _) e1 e2).congr_of_eventuallyEq (Eventually.of_forall fun m => back m _ hs)
  have d2 : HasDerivAt (fun σ => logisLik rows (a / b) σ) 0 (1 / b) := by
    have hi : HasDerivAt (fun σ : ℝ => 1 / σ) (-((1 / b) ^ 2)⁻¹) (1 / b) := by simpa only [one_div] using hasDerivAt_inv hs.ne'
    have hv : HasDerivAt (fun σ : ℝ => a / b / σ) (a / b * -((1 / b) ^ 2)⁻¹) (1 / b) := by simpa only [mul_one_div] using hi.const_mul (a / b)
    exact (way _ _ _ _ _ hi hv e1 e2).congr_of_eventuallyEq (Filter.eventually_of_mem (Ioi_mem_nhds hs) fun σ hσ => back _ σ hσ)
  rw [eq _ _ hb', eq _ _ hb]
  refine logistic_flat_best one hs d1 d2 (one_div_pos.mpr hb') fun e => hne ?_
  have e2 : b' = b := by have := congrArg Prod.snd e; simpa using this
  have e1 : a' / b' = a / b := congrArg Prod.fst e
  rw [e2, div_left_inj₀ hb.ne'] at e1
  rw [e1, e2]

/-- **Where nothing is looked for**, seen from one age: a peak is above every other member, so there is one at most. -/
theorem logisticPeaks_seen_from {D : ι → AgeRow} {s : ℝ} (hD : ∀ i, SeenFrom s (D i)) (hf : ∃ i x, (D i).seen = .failedAt x) {b a : ℝ} (h : IsPeakOf (fun q : ℝ × ℝ => ageLik D q.1 q.2) (Ioi 0 ×ˢ univ) (b, a)) {b' a' : ℝ} (hb' : 0 < b') (hne : (b', a') ≠ (b, a)) :
    ageLik D b' a' < ageLik D b a := by
  obtain ⟨rows, one, eq⟩ := seen_rows hD hf
  have hb : 0 < b := h.1.1
  have ht : ∀ᶠ p : ℝ × ℝ in 𝓝 (a / b, 1 / b), logisLik rows p.1 p.2 ≤ logisLik rows (a / b) (1 / b) := by
    have hc : Tendsto (fun p : ℝ × ℝ => (1 / p.2, p.1 / p.2)) (𝓝 (a / b, 1 / b)) (𝓝 (b, a)) := by
      have h0 : (1 / b : ℝ) ≠ 0 := (one_div_pos.mpr hb).ne'
      have hc : ContinuousAt (fun p : ℝ × ℝ => (1 / p.2, p.1 / p.2)) (a / b, 1 / b) := (continuousAt_const.div continuousAt_snd h0).prodMk (continuousAt_fst.div continuousAt_snd h0)
      have := hc.tendsto
      have e1 : 1 / (1 / b) = b := one_div_one_div b
      have e2 : a / b / (1 / b) = a := by field_simp
      simp only [e1, e2] at this
      exact this
    filter_upwards [hc.eventually h.isTop.2, (continuous_snd.tendsto (a / b, 1 / b)).eventually (lt_mem_nhds (one_div_pos.mpr hb))] with p hp hp2
    have hp2 : 0 < p.2 := hp2
    have := hp ⟨one_div_pos.mpr hp2, trivial⟩
    change ageLik D (1 / p.2) (p.1 / p.2) ≤ ageLik D b a at this
    rw [eq _ _ (one_div_pos.mpr hp2), eq _ _ hb, one_div_one_div] at this
    have e : p.1 / p.2 / (1 / p.2) = p.1 := by field_simp
    rwa [e] at this
  rw [eq _ _ hb', eq _ _ hb]
  refine logistic_top_best one (one_div_pos.mpr hb) ht (one_div_pos.mpr hb') fun e => hne ?_
  have e2 : b' = b := by have := congrArg Prod.snd e; simpa using this
  have e1 : a' / b' = a / b := congrArg Prod.fst e
  rw [e2, div_left_inj₀ hb.ne'] at e1
  rw [e1, e2]

omit [Fintype ι] in
lemma seen_mirror {D : ι → AgeRow} {s : ℝ} (hD : ∀ i, SeenTo s (D i)) (i : ι) : SeenFrom (-s) (mirror (D i)) := by
  obtain ⟨hn, hl, hr, x, hx, hs⟩ := hD i
  refine ⟨hn, ?_, ?_, -x, neg_lt_neg hx, ?_⟩
  · change endToStart (D i).r = _; rw [hr]; rfl
  · change startToEnd (D i).l = _; rw [hl]; rfl
  · rcases hs with hs | hs
    · left; simp only [mirror, hs]
    · right; simp only [mirror, hs]

omit [Fintype ι] in
lemma failed_mirror {D : ι → AgeRow} (hf : ∃ i x, (D i).seen = .failedAt x) : ∃ i x, (mirror (D i)).seen = .failedAt x := by
  obtain ⟨i, x, hx⟩ := hf
  exact ⟨i, -x, by simp only [mirror, hx]⟩

/-- **Where nothing is looked for**, seen to one age: the same. -/
theorem logisticPeaks_seen_to {D : ι → AgeRow} {s : ℝ} (hD : ∀ i, SeenTo s (D i)) (hf : ∃ i x, (D i).seen = .failedAt x) {b a : ℝ} (h : IsPeakOf (fun q : ℝ × ℝ => ageLik D q.1 q.2) (Ioi 0 ×ˢ univ) (b, a)) {b' a' : ℝ} (hb' : 0 < b') (hne : (b', a') ≠ (b, a)) :
    ageLik D b' a' < ageLik D b a := by
  have key := logisticPeaks_seen_from (D := fun i => mirror (D i)) (s := -s) (seen_mirror hD) (failed_mirror hf) (b := b) (a := -a) ⟨⟨h.1.1, trivial⟩, ?_⟩ (b' := b') (a' := -a') hb' ?_
  · rwa [logisticPeaks_mirror, logisticPeaks_mirror] at key
  · have ht : Tendsto (fun q : ℝ × ℝ => (q.1, -q.2)) (𝓝 (b, -a)) (𝓝 (b, a)) := by
      have : Continuous fun q : ℝ × ℝ => (q.1, -q.2) := by fun_prop
      simpa using this.tendsto (b, -a)
    filter_upwards [ht.eventually h.2] with q hq hqS hq'
    have := hq ⟨hqS.1, trivial⟩ fun e => hq' (by
      have c1 : q.1 = b := congrArg Prod.fst e
      have c2 : -q.2 = a := congrArg Prod.snd e
      exact Prod.ext c1 (by rw [← c2, neg_neg]))
    change ageLik (fun i => mirror (D i)) q.1 q.2 < ageLik (fun i => mirror (D i)) b (-a)
    have e1 := logisticPeaks_mirror D q.1 (-q.2)
    rw [neg_neg] at e1
    rw [e1, logisticPeaks_mirror]; exact this
  · intro e
    refine hne ?_
    rw [Prod.mk.injEq, neg_inj] at e
    rw [e.1, e.2]

/-- **Where nothing is looked for**, seen to one age: a member with the slope 0 is above every other member. -/
theorem logisticPeaks_seen_to_flat {D : ι → AgeRow} {s : ℝ} (hD : ∀ i, SeenTo s (D i)) (hf : ∃ i x, (D i).seen = .failedAt x) {b a : ℝ} (hb : 0 < b) (h : HasFDerivAt (fun q : ℝ × ℝ => ageLik D q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (b, a)) {b' a' : ℝ} (hb' : 0 < b') (hne : (b', a') ≠ (b, a)) :
    ageLik D b' a' < ageLik D b a := by
  have key := logisticPeaks_seen_from_flat (D := fun i => mirror (D i)) (s := -s) (seen_mirror hD) (failed_mirror hf) (b := b) (a := -a) hb ?_ (b' := b') (a' := -a') hb' ?_
  · rwa [logisticPeaks_mirror, logisticPeaks_mirror] at key
  · have e : (fun q : ℝ × ℝ => ageLik (fun i => mirror (D i)) q.1 q.2) = fun q => ageLik D q.1 (-q.2) := by
      funext q; rw [← logisticPeaks_mirror D q.1 (-q.2), neg_neg]
    rw [e]
    have ht : HasFDerivAt (fun q : ℝ × ℝ => (q.1, -q.2)) ((ContinuousLinearMap.fst ℝ ℝ ℝ).prod (-ContinuousLinearMap.snd ℝ ℝ ℝ)) (b, -a) := hasFDerivAt_fst.prodMk hasFDerivAt_snd.neg
    have h' : HasFDerivAt (fun q : ℝ × ℝ => ageLik D q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ) ((fun q : ℝ × ℝ => (q.1, -q.2)) (b, -a)) := by simpa only [neg_neg] using h
    have := h'.comp (b, -a) ht
    rwa [ContinuousLinearMap.zero_comp] at this
  · intro e
    refine hne ?_
    rw [Prod.mk.injEq, neg_inj] at e
    rw [e.1, e.2]

end Surpyval.LogisticPeaksMirror

#print axioms Surpyval.LogisticPeaksMirror.logisticPeaks_mirror
#print axioms Surpyval.LogisticPeaksMirror.logisticPeaks_seen_from
#print axioms Surpyval.LogisticPeaksMirror.logisticPeaks_seen_to
#print axioms Surpyval.LogisticPeaksMirror.logisticPeaks_seen_from_flat
#print axioms Surpyval.LogisticPeaksMirror.logisticPeaks_seen_to_flat
