import SurpyvalProofs.MultistateLawsFamilies

/-!
# Causes with a law each, and windows: supports that start at different ages

The remark after Theorem 26 of `docs/proofs/multistate.rst`. A cause whose support starts at an age `s` can stand beside one whose support starts before
(a Weibull beside a Normal). A window that opens before `s` is then the same, for the law of `k`, as one that opens at `s`: a failure from `k` has no chance
before `s`, and the chance of one from another cause, or from one not known, has a part before `s` that the law of `k` does not change. So Theorem 20,
part 2, and Theorem 26 hold with each window read from `s` on.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

variable {K : Type*} [Fintype K] [DecidableEq K] {st : K → EReal} {F : K → ℝ → ℝ}

/-- What is known of a unit, with a window that opens before `s` read from `s` on. (One that ends by `s` stays as it is.) -/
noncomputable def fromStart (s : EReal) : Seen K → Seen K
  | .within l r i => if s < r then .within (max l s) r i else .within l r i
  | .unknown l r => if s < r then .unknown (max l s) r else .unknown l r
  | x => x

/-- The part of the chance that is before the support of `k`: there `k` has not come. -/
noncomputable def beforeStart (F : K → ℝ → ℝ) (k : K) (s : EReal) : Seen K → ℝ
  | .within l r i => if s < r ∧ i ≠ k then ∫ y in win l (max l s), F i y * rest F k i y else 0
  | .unknown l r => if s < r then others F k l - others F k (max l s) else 0
  | _ => 0

/-- **After Theorem 26** of multistate.rst: with any law of `k`, the chance of a row is a part that is the same for all of them and the chance of the row
with its window read from the start of the support of `k`. -/
theorem chance_from_start (h : ∀ k, Life (st k) (F k)) {k : K} {g : ℝ → ℝ} (hg : Life (st k) g) {x : Seen K}
    (hx : ∀ l r i, x = .within l r i → l ≤ r) :
    chance (Function.update F k g) x = beforeStart F k (st k) x + chance (Function.update F k g) (fromStart (st k) x) := by
  have hu := life_update h hg
  -- between the two ends the law of `k` has not started
  have key : ∀ {l : EReal} {y : ℝ}, y ∈ win l (max l (st k)) → (y : EReal) ≤ st k := fun hy =>
    (le_max_iff.mp hy.2).resolve_left (not_le.mpr hy.1)
  cases x with
  | «at» y i => simp [beforeStart, fromStart]
  | running y => simp [beforeStart, fromStart]
  | within l r i =>
    by_cases hr : st k < r
    · simp only [beforeStart, fromStart, hr, true_and, ite_true]
      rw [within_split hu i (le_max_left l (st k)) (max_le (hx l r i rfl) hr.le)]
      congr 1
      split_ifs with hi
      · refine setIntegral_congr_fun (measurable_win _ _) fun y hy => ?_
        rw [others_update_ne F hi, Function.update_of_ne hi, hg.surv_start (key hy), one_mul]
      · obtain rfl := not_not.mp hi
        refine setIntegral_eq_zero_of_forall_eq_zero fun y hy => ?_
        rw [Function.update_self, hg.zero y (key hy), zero_mul]
    · simp [beforeStart, fromStart, hr]
  | unknown l r =>
    by_cases hr : st k < r
    · simp only [beforeStart, fromStart, hr, ite_true, chance, free_update]
      rcases le_total l (st k) with hl | hl
      · rw [max_eq_right hl, hg.surv_start hl, hg.surv_start le_rfl]; ring
      · rw [max_eq_left hl]; ring
    · simp [beforeStart, fromStart, hr]

/-- What Theorem 26 asks of a row where the support of `k` starts at `s`: the unit entered at `s` or before, and what is known of it, with a window that
opens before `s` read from `s` on, is as the theorem says. -/
def LastWindowFrom (k : K) (s L : EReal) (R : ℝ) (row : Row K) : Prop :=
  row.entry ≤ s ∧ (∀ l r i, row.seen = .within l r i → l ≤ r) ∧ LastSeen k L R (fromStart s row.seen)

/-- **Theorem 26** of multistate.rst, for any families whose supports can start at different ages: every window that opens before the support of `k` is read
from its start on, and a unit may have entered by then. -/
theorem laws_none_last_window_from {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {J : Set (K → ℝ → ℝ)} {k j : K} (hjk : j ≠ k)
    (htwo : ∀ i, i = k ∨ i = j) {G : Set (ℝ → ℝ)} (hJ : Allows J st k G) (hG : Gathers (st k) G) {L : EReal} {R : ℝ} (hLR : L < R)
    (hrow : ∀ i, LastWindowFrom k (st k) L R (rows i)) (hex : ∃ i l r, (rows i).seen = .within l r k) :
    (∀ f ∈ J, 0 < lik rows f → ∃ g ∈ G, lik rows f < lik rows (Function.update f k g)) ∧ ¬∃ f, Best rows J f := by
  have main : ∀ f ∈ J, 0 < lik rows f → ∃ g ∈ G, lik rows f < lik rows (Function.update f k g) := by
    intro F hF hpos
    have h := hJ.life F hF
    have hx : ∀ i l r, (rows i).seen = .unknown l r → l ≤ r := fun i l r e => by
      have := (hrow i).2.2
      rw [e] at this
      simp only [fromStart] at this
      split_ifs at this
      · obtain ⟨h1, rfl⟩ := this; exact (le_max_left l _).trans (h1.trans_le hLR.le)
      · obtain ⟨rfl, rfl⟩ := this; exact hLR.le
    have hv : ∀ i, 0 < value F (rows i) := value_pos hn (fun i => value_nonneg h (hx i)) hpos
    have hent : ∀ i, (rows i).entry < ⊤ := fun i => (hrow i).1.trans_lt (h k).start
    -- the value of a row: the part before the start, and the rest, over what the others leave at the entry
    have hval : ∀ {g : ℝ → ℝ}, Life (st k) g → ∀ i, value (Function.update F k g) (rows i) =
        (beforeStart F k (st k) (rows i).seen + chance (Function.update F k g) (fromStart (st k) (rows i).seen)) / others F k (rows i).entry :=
      fun hg i => by
        rw [value, chance_from_start h hg (hrow i).2.1, free_update, hg.surv_start (hrow i).1, one_mul]
    have hval' : ∀ i, value F (rows i) =
        (beforeStart F k (st k) (rows i).seen + chance F (fromStart (st k) (rows i).seen)) / others F k (rows i).entry := fun i => by
      have := hval (h k) i
      rwa [Function.update_eq_self] at this
    -- the window of a failure from `k`
    have hown : ∀ {l r}, LastSeen k L R (fromStart (st k) (.within l r k)) → fromStart (st k) (.within l r k) = .within L R k := fun {l r} H => by
      simp only [fromStart] at H ⊢
      split_ifs at H ⊢ <;> · obtain ⟨h1, h2⟩ := H.resolve_right fun h => h.1 rfl
                             rw [h1, h2]
    obtain ⟨i₀, l₀, r₀, e₀⟩ := hex
    have H₀ := (hrow i₀).2.2
    rw [e₀] at H₀
    have hkp : 0 < chance F (.within L R k) := by
      have h1 := hv i₀
      rw [hval' i₀, e₀, hown H₀] at h1
      have h2 : beforeStart F k (st k) (.within l₀ r₀ k) = 0 := by simp [beforeStart]
      rw [h2, zero_add] at h1
      by_contra hcon
      exact absurd h1 (not_lt.mpr (div_nonpos_of_nonpos_of_nonneg (not_lt.mp hcon) (others_nonneg h k _)))
    obtain ⟨W, up, near⟩ := last_window_near h hjk htwo hG hLR hkp
    refine better_of_near (C := fun i => (beforeStart F k (st k) (rows i).seen + W (fromStart (st k) (rows i).seen)) / others F k (rows i).entry)
      (D := fun i => (2 + W (fromStart (st k) (rows i).seen)) / others F k (rows i).entry) hn hv (fun i => ?_) ⟨i₀, ?_⟩ fun ε h0 _ => ?_
    · rw [hval' i]
      have := (up _ (hrow i).2.2).1
      exact div_le_div_of_nonneg_right (by linarith) (others_nonneg h k _)
    · rw [hval' i₀]
      have := (up _ (hrow i₀).2.2).2 ⟨L, R, by rw [e₀]; exact hown H₀⟩
      exact div_lt_div_of_pos_right (by linarith) (others_pos h k (hent i₀))
    · obtain ⟨g, hg, hl, hi⟩ := near ε h0
      refine ⟨g, hg, fun i => ?_⟩
      rw [hval hl i, div_mul_eq_mul_div, ← sub_div]
      have := hi _ (hrow i).2.2
      exact div_le_div_of_nonneg_right (by linarith) (others_nonneg h k _)
  refine ⟨main, fun ⟨f, hf, hp, hbest⟩ => ?_⟩
  obtain ⟨g, hg, hlt⟩ := main f hf hp
  exact absurd (hbest _ (hJ.change f hf g hg)) (not_le.mpr hlt)

/-- A failure from `k` in a window that opens before its support has the chance of one that opens at its start: the likelihood is the same. -/
theorem lik_own_from_start {k : K} (h : ∀ k, Life (st k) (F k)) (row : Row K) {l r : EReal} (hlr : l ≤ r) (e : row.seen = .within l r k) :
    value F ⟨row.entry, fromStart (st k) row.seen, row.n⟩ = value F row := by
  have := chance_from_start h (h k) (x := row.seen) (k := k) fun l' r' i e' => by
    rw [e] at e'; simp only [Seen.within.injEq] at e'; obtain ⟨rfl, rfl, -⟩ := e'; exact hlr
  rw [Function.update_eq_self] at this
  have h2 : beforeStart F k (st k) row.seen = 0 := by simp [e, beforeStart]
  rw [value, value, this, h2, zero_add]

open Classical in
/-- **Theorem 20, part 2** of multistate.rst, for any families whose supports can start at different ages: the windows of `k` that open before its support are
read from its start on. (Those of the other causes, and of a cause not known, are asked nothing more: they may open before.) -/
theorem laws_none_after_look_from [Nontrivial K] {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {J : Set (K → ℝ → ℝ)} {k : K}
    {G : Set (ℝ → ℝ)} (hJ : Allows J st k G) (hG : Gathers (st k) G) {τ₀ : EReal} {τ : ℝ} (hτ : τ₀ < τ) (hst : st k ≤ τ₀)
    (hlr : ∀ i l r, (rows i).seen = .within l r k → l ≤ r)
    (hrow : ∀ i, AfterLook k τ₀ τ (if ∃ l r, (rows i).seen = .within l r k then ⟨(rows i).entry, fromStart (st k) (rows i).seen, (rows i).n⟩ else rows i))
    (hex : ∃ i l r, (rows i).seen = .within l r k) : ¬∃ f, Best rows J f := by
  set rows' : Fin m → Row K := fun i =>
    if ∃ l r, (rows i).seen = .within l r k then ⟨(rows i).entry, fromStart (st k) (rows i).seen, (rows i).n⟩ else rows i with hr
  have hn' : ∀ i, (rows' i).n = (rows i).n := fun i => by simp only [hr]; split_ifs <;> rfl
  have e : ∀ f ∈ J, lik rows' f = lik rows f := fun f hf => Finset.prod_congr rfl fun i _ => by
    rw [hn' i]
    congr 1
    simp only [hr]
    split_ifs with hi
    · obtain ⟨l, r, hi⟩ := hi
      exact lik_own_from_start (hJ.life f hf) (rows i) (hlr i l r hi) hi
    · rfl
  have none := (laws_none_after_look (rows := rows') (fun i => hn' i ▸ hn i) hJ hG hτ hst hrow (by
    obtain ⟨i, l, r, hi⟩ := hex
    refine ⟨i, ?_⟩
    simp only [hr, ite_eq_left (⟨l, r, hi⟩ : ∃ l r, (rows i).seen = .within l r k), hi, fromStart]
    split_ifs
    exacts [⟨_, _, rfl⟩, ⟨_, _, rfl⟩])).2
  rintro ⟨f, hf, hp, hbest⟩
  exact none ⟨f, hf, e f hf ▸ hp, fun g hg => by rw [e f hf, e g hg]; exact hbest g hg⟩

open FirstPageLaw FirstPageFamilies

variable {c : Clock} {S : Law}

open Classical in
/-- **Theorem 20, part 2** of multistate.rst, as `causes_none_after_look`, where the supports can start at different ages: the windows of `k` that open before its
support are read from its start on. -/
theorem causes_none_after_look_from [Nontrivial K] {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {𝒢 : K → Set (ℝ → ℝ)}
    (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) {k : K} (hk : scaleFamily c S ⊆ 𝒢 k) (hsk : st k = start c) {τ₀ : EReal} {τ : ℝ} (hτ : τ₀ < τ)
    (hst : st k ≤ τ₀) (hlr : ∀ i l r, (rows i).seen = .within l r k → l ≤ r)
    (hrow : ∀ i, AfterLook k τ₀ τ (if ∃ l r, (rows i).seen = .within l r k then ⟨(rows i).entry, fromStart (st k) (rows i).seen, (rows i).n⟩ else rows i))
    (hex : ∃ i l r, (rows i).seen = .within l r k) : ¬∃ f, Best rows (lawsOf 𝒢) f := by
  have hG : Gathers (st k) (scaleFamily c S) := by rw [hsk]; exact scale_gathers
  exact laws_none_after_look_from hn (allows_of_peaks h𝒢 hk) hG hτ hst hlr hrow hex

/-- **Theorem 26** of multistate.rst, as `causes_none_last_window`, where the supports of the two causes can start at different ages: every window that opens
before the support of `k` is read from its start on, and a unit may have entered by then. -/
theorem causes_none_last_window_from {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {k j : K} (hjk : j ≠ k) (htwo : ∀ i, i = k ∨ i = j)
    {𝒢 : K → Set (ℝ → ℝ)} (h𝒢 : ∀ k, ∀ f ∈ 𝒢 k, Life (st k) f) (hk : scaleFamily c S ⊆ 𝒢 k) (hsk : st k = start c) {l : EReal} {R : ℝ}
    (hlR : l < R) (hrow : ∀ i, LastWindowFrom k (st k) l R (rows i)) (hex : ∃ i l r, (rows i).seen = .within l r k) :
    ¬∃ f, Best rows (lawsOf 𝒢) f := by
  have hG : Gathers (st k) (scaleFamily c S) := by rw [hsk]; exact scale_gathers
  exact (laws_none_last_window_from hn hjk htwo (allows_of_peaks h𝒢 hk) hG hlR hrow hex).2

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.chance_from_start
#print axioms Surpyval.MultistateLaws.causes_none_after_look_from
#print axioms Surpyval.MultistateLaws.causes_none_last_window_from
