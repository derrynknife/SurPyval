import SurpyvalProofs.CoxRows

/-!
# The fits that maximise the same function

`docs/proofs/cox.rst`, Theorem 4: the fits by cause, `FineGray`, matched sets, the case-cohort samples and the equations of
`CoxAalen` where the additive covariates only make groups. Start-stop rows need nothing: `Rows` does not ask whose a row is.
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExact Surpyval.CoxRows

namespace Surpyval.CoxFits

variable {ι κ σ : Type*} [DecidableEq ι] [Fintype κ] {p : ℕ}

/-- **Theorem 4** of cox.rst, its proof: Theorem 2 holds for every sum over events of terms in the page's form of Breslow's and
Efron's, with any shares `c > 0` that add up to the weights of the deaths, and any `a > 0` on the risk set, of its own at
each event. -/
theorem fits_shared {share : κ → Type*} [∀ k, Fintype (share k)] [∀ k, Nonempty (share k)] {e : κ → Event ι}
    {z : ι → Fin p → ℝ} {w : ι → ℝ} {c : ∀ k, share k → ℝ} {a : ∀ k, share k → ι → ℝ}
    (hw : ∀ k, ∀ i ∈ (e k).D, 0 < w i) (hc : ∀ k s, 0 < c k s) (ha : ∀ k s, ∀ i ∈ (e k).R, 0 < a k s i)
    (hsum : ∀ k, ∑ s, c k s = ∑ i ∈ (e k).D, w i) :
    Answers (fun b => ∑ k, sharedTerm (fun i => lp (z i)) (e k) w (c k) (a k) b)
      (Level .breslow e z) (NeverFalls .breslow e z) := by
  refine answers_of_terms (ties := .breslow) fun k => ?_
  have h := shared_is_term (φ := fun i => lp (z i)) (hw k) (hc k) (ha k) (hsum k)
  have h1 : neverB (fun i => lp (z i)) (e k) = {d | NeverFallsAt .breslow (e k) fun i => z i ⬝ᵥ d} :=
    Set.ext fun d => never_iff (ties := .breslow)
  rw [← h1]; exact h

/-! ## By cause -/

section cause
variable {C : Type*} [Fintype C] [Fintype ι]

/-- The rows for one cause: a failure of another cause is a row still running at its age. -/
def forCause (r : Rows ι σ p) (cause : ι → Option C) (c : C) : Rows ι σ p := { r with failed := fun i => cause i = some c }

/-- The log of the likelihood of all causes, a function of the coefficients of each. -/
noncomputable def allCauses (ties : Ties) (r : Rows ι σ p) (cause : ι → Option C) (w : ι → ℝ) (b : C → Fin p → ℝ) : ℝ :=
  ∑ c, (forCause r cause c).logLik ties w (b c)

/-- **Theorem 4** of cox.rst, by cause: coefficients are best for all causes together exactly if those of each cause are best
for it, so there is a best answer exactly if each cause has one; and for each cause Theorem 2 holds. -/
theorem fits_by_cause {ties : Ties} {r : Rows ι σ p} {cause : ι → Option C} {w : ι → ℝ} (hw : ∀ i, 0 < w i) :
    (∀ b, (∀ b', allCauses ties r cause w b' ≤ allCauses ties r cause w b) ↔
      ∀ c, Best ((forCause r cause c).logLik ties w) (b c)) ∧
    ((∃ b, ∀ b', allCauses ties r cause w b' ≤ allCauses ties r cause w b) ↔
      ∀ c, ∃ b, Best ((forCause r cause c).logLik ties w) b) ∧
    ∀ c, Answers ((forCause r cause c).logLik ties w) (Level ties (forCause r cause c).event r.z)
      (NeverFalls ties (forCause r cause c).event r.z) := by
  classical
  have h1 : ∀ b, (∀ b', allCauses ties r cause w b' ≤ allCauses ties r cause w b) ↔
      ∀ c, Best ((forCause r cause c).logLik ties w) (b c) := fun b => by
    refine ⟨fun h c y => ?_, fun h b' => Finset.sum_le_sum fun c _ => h c (b' c)⟩
    have h2 := h (Function.update b c y)
    rw [allCauses, allCauses, ← Finset.add_sum_erase _ _ (Finset.mem_univ c), ← Finset.add_sum_erase _ _ (Finset.mem_univ c),
      Function.update_self] at h2
    have h3 : ∑ c' ∈ Finset.univ.erase c, (forCause r cause c').logLik ties w (Function.update b c y c') =
        ∑ c' ∈ Finset.univ.erase c, (forCause r cause c').logLik ties w (b c') :=
      Finset.sum_congr rfl fun c' hc' => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hc')]
    linarith
  refine ⟨h1, ⟨fun ⟨b, hb⟩ c => ⟨b c, (h1 b).mp hb c⟩, fun h => ?_⟩, fun c => Rows.cox_best_answers ties hw⟩
  choose b hb using h
  exact ⟨b, (h1 b).mpr hb⟩

end cause

/-! ## FineGray -/

section fineGray
variable [Fintype ι] (r : Rows ι σ p) (other : ι → Prop)

open Classical in
/-- the units of the stratum that failed of another cause before the age -/
noncomputable def gone (g : σ × ℝ) : Finset ι :=
  Finset.univ.filter fun i => other i ∧ ¬r.failed i ∧ r.stratum i = g.1 ∧ r.age i < g.2

lemma mem_gone {g : σ × ℝ} {i : ι} : i ∈ gone r other g ↔ other i ∧ ¬r.failed i ∧ r.stratum i = g.1 ∧ r.age i < g.2 := by
  simp [gone]

/-- The events of `FineGray`: the risk set also holds the units that failed of another cause before. -/
noncomputable def grayEvent (g : r.events) : Event ι where
  D := (r.event g).D
  S := (r.event g).S ∪ gone r other g
  some := (r.event g).some
  apart := by
    rw [Finset.disjoint_union_right]
    refine ⟨(r.event g).apart, Finset.disjoint_left.mpr fun i hi h => ?_⟩
    exact ((mem_gone r other).mp h).2.1 (Rows.mem_D.mp hi).2.1

open Classical in
/-- The weight in the sum at the event: the sampling weight, times `W i t` for a unit that is there only because it failed of
another cause. -/
noncomputable def grayWeight (w : ι → ℝ) (W : ι → ℝ → ℝ) (g : r.events) (i : ι) : ℝ :=
  if i ∈ gone r other g then w i * W i g.1.2 else w i

/-- The log pseudo-likelihood of `FineGray`: Breslow's term with these risk sets and weights. -/
noncomputable def fineGray (w : ι → ℝ) (W : ι → ℝ → ℝ) (b : Fin p → ℝ) : ℝ :=
  ∑ g : r.events, (∑ i ∈ (r.event g).D, w i * (r.z i ⬝ᵥ b) - (∑ i ∈ (r.event g).D, w i) *
    log (∑ i ∈ (grayEvent r other g).R, grayWeight r other w W g i * exp (r.z i ⬝ᵥ b)))

/-- **Theorem 4** of cox.rst for `FineGray`: Theorem 2 holds with these risk sets, if the weights at the ages where they are
needed are above 0. -/
theorem fits_fine_gray {w : ι → ℝ} {W : ι → ℝ → ℝ} (hw : ∀ i, 0 < w i)
    (hW : ∀ g : r.events, ∀ i ∈ gone r other g, 0 < W i g.1.2) :
    Answers (fineGray r other w W) (Level .breslow (grayEvent r other) r.z) (NeverFalls .breslow (grayEvent r other) r.z) := by
  have h := fits_shared (share := fun _ : r.events => Unit) (e := grayEvent r other) (z := r.z) (w := w)
    (c := fun g _ => ∑ i ∈ (r.event g).D, w i) (a := fun g _ => grayWeight r other w W g) (fun g i _ => hw i)
    (fun g _ => Finset.sum_pos (fun i _ => hw i) (r.event g).some) (fun g _ i _ => by
      unfold grayWeight; split_ifs with h
      · exact mul_pos (hw i) (hW g i h)
      · exact hw i) (fun g => by simp; rfl)
  refine (congrArg (fun F => Answers F _ _) (funext fun b => ?_)).mp h
  refine Finset.sum_congr rfl fun g _ => ?_
  simp [sharedTerm, lp_apply, grayEvent]

/-- each unit that failed of another cause is at risk at every later event of its stratum -/
theorem fits_gone_at_risk {g : r.events} {i : ι} (ho : other i) (hf : ¬r.failed i) (hs : r.stratum i = g.1.1) (ht : r.age i < g.1.2) :
    i ∈ (grayEvent r other g).R :=
  (grayEvent r other g).S_sub (Finset.mem_union_right _ ((mem_gone r other).mpr ⟨ho, hf, hs, ht⟩))

open Classical in
/-- `G(t-)`, the chance of still being watched just before `t`, from the units `A` with the counts `n`: at each age before `t` at
which some of them leave, 1 less those that leave over those watched up to there. -/
noncomputable def watched (n : ι → ℝ) (left : ι → Prop) (A : Finset ι) (t : ℝ) : ℝ :=
  ∏ s ∈ ((A.filter left).image r.age).filter (· < t),
    (1 - (∑ i ∈ A.filter fun i => left i ∧ r.age i = s, n i) / ∑ i ∈ A.filter fun i => s ≤ r.age i, n i)

/-- `G(t-) > 0` as long as somebody is watched up to `t`. -/
lemma watched_pos {n : ι → ℝ} (hn : ∀ i, 0 < n i) {left : ι → Prop} {A : Finset ι} {t : ℝ} {j : ι} (hj : j ∈ A) (ht : t ≤ r.age j) :
    0 < watched r n left A t := by
  classical
  refine Finset.prod_pos fun s hs => ?_
  have hst := (Finset.mem_filter.mp hs).2
  have h1 : j ∈ A.filter fun i => s ≤ r.age i := Finset.mem_filter.mpr ⟨hj, hst.le.trans ht⟩
  have h0 : 0 < ∑ i ∈ A.filter (fun i => s ≤ r.age i), n i := Finset.sum_pos (fun i _ => hn i) ⟨j, h1⟩
  rw [sub_pos, div_lt_one h0]
  refine Finset.sum_lt_sum_of_subset (i := j) (fun i hi => ?_) h1 (fun h => ?_) (hn j) fun i _ _ => (hn i).le
  · have := Finset.mem_filter.mp hi
    exact Finset.mem_filter.mpr ⟨this.1, this.2.2.ge⟩
  · exact absurd (Finset.mem_filter.mp h).2.2 (ne_of_gt (hst.trans_le ht))

/-- **Theorem 4** of cox.rst for `FineGray`, its weights: with `W = G(t-) / G(x-)`, `G` from the units of the stratum or from
more of them (`A`), the weights are above 0 without any condition, and Theorem 2 holds. -/
theorem fits_fine_gray_weights {w n : ι → ℝ} (hw : ∀ i, 0 < w i) (hn : ∀ i, 0 < n i) (left : ι → Prop) (A : σ → Finset ι)
    (hA : ∀ i, i ∈ A (r.stratum i)) :
    Answers (fineGray r other w fun i t => watched r n left (A (r.stratum i)) t / watched r n left (A (r.stratum i)) (r.age i))
      (Level .breslow (grayEvent r other) r.z) (NeverFalls .breslow (grayEvent r other) r.z) := by
  refine fits_fine_gray r other hw fun g i hi => ?_
  have h1 := (mem_gone r other).mp hi
  obtain ⟨j, hj⟩ := (r.event g).some
  have h2 := Rows.mem_D.mp hj
  refine div_pos (watched_pos r hn (j := j) ?_ h2.2.2.ge) (watched_pos r hn (hA i) le_rfl)
  rw [h1.2.2.1, ← h2.1]; exact hA j

end fineGray

/-! ## Matched sets -/

section sets
variable [Fintype ι] (set : ι → κ) (case : ι → Prop)

open Classical in
/-- The sets that are used: those with a case and with a control. -/
noncomputable def usedSets : Finset κ := Finset.univ.filter fun k => (∃ i, set i = k ∧ case i) ∧ ∃ i, set i = k ∧ ¬case i

open Classical in
/-- A set is one event: its cases against its controls. -/
noncomputable def setEvent (k : usedSets set case) : Event ι where
  D := Finset.univ.filter fun i => set i = k ∧ case i
  S := Finset.univ.filter fun i => set i = k ∧ ¬case i
  some := by
    obtain ⟨i, hi⟩ := (Finset.mem_filter.mp k.2).2.1
    exact ⟨i, by simpa using hi⟩
  apart := Finset.disjoint_filter.mpr fun i _ h h' => h'.2 h.2

/-- **Theorem 4** of cox.rst for matched sets: Theorem 2 holds, with each way of ties. The fit's `exact` is
`Ties.kalbfleischPrentice` here. -/
theorem fits_matched_sets (ties : Ties) (z : ι → Fin p → ℝ) {w : ι → ℝ} (hw : ∀ i, 0 < w i) :
    Answers (fun b => ∑ k, tieTerm ties z w (setEvent set case k) b) (Level ties (setEvent set case) z)
      (NeverFalls ties (setEvent set case) z) :=
  answers_of_terms fun _ => tie_term fun i _ => hw i

omit [Fintype κ] [Fintype ι] in
/-- "With `exact` its term is 0": a set without a control says nothing. -/
theorem fits_set_without_control {e : Event ι} (h : e.S = ∅) (z : ι → Fin p → ℝ) (w : ι → ℝ) (b : Fin p → ℝ) :
    tieTerm .kalbfleischPrentice z w e b = 0 := by
  have hR : e.R = e.D := by rw [Event.R, h, Finset.union_empty]
  simp [tieTerm, kalbfleischPrentice, groups, hR, Finset.powersetCard_self]

end sets

end Surpyval.CoxFits

#print axioms Surpyval.CoxFits.fits_shared
#print axioms Surpyval.CoxFits.fits_by_cause
#print axioms Surpyval.CoxFits.fits_fine_gray
#print axioms Surpyval.CoxFits.fits_fine_gray_weights
#print axioms Surpyval.CoxFits.fits_matched_sets
#print axioms Surpyval.CoxFits.fits_set_without_control
