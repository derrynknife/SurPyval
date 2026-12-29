import SurpyvalProofs.NonparametricSlopes

/-!
# Leaving out what decides nothing

Theorem 12 of `docs/proofs/nonparametric.rst`. The old rows are all rows `ι` on all pieces `κ`. After some steps the rows `I`
and the pieces `Q` are left: the row `i` then has the support `S i ∩ Q` in the window `W i ∩ Q`. Masses on the pieces `Q` are
masses that are 0 on all others, so supports and windows need not be cut.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricLeaveOut

open Surpyval.NP NonparametricSlopes

set_option linter.unusedSectionVars false

variable {ι κ : Type*} [Fintype ι] [Fintype κ] {S W : ι → Set κ} {n : ι → ℝ}

/-- The likelihood of the rows `I`. -/
noncomputable def likOf (S W : ι → Set κ) (n : ι → ℝ) (I : Finset ι) (p : κ → ℝ) : ℝ := ∏ i ∈ I, (massOf p (S i) / massOf p (W i)) ^ n i

/-- The allowed masses for the rows `I` on the pieces `Q`. -/
def AllowedOn (W : ι → Set κ) (I : Finset ι) (Q : Finset κ) (p : κ → ℝ) : Prop :=
  (∀ k, 0 ≤ p k) ∧ (∀ k ∉ Q, p k = 0) ∧ ∀ i ∈ I, 0 < massOf p (W i)

/-- A best answer for the rows `I` on the pieces `Q`. -/
def BestOn (S W : ι → Set κ) (n : ι → ℝ) (I : Finset ι) (Q : Finset κ) (p : κ → ℝ) : Prop :=
  AllowedOn W I Q p ∧ ∀ q, AllowedOn W I Q q → likOf S W n I q ≤ likOf S W n I p

/-- `c` is an upper bound of the likelihood of the rows `I` on the pieces `Q`. -/
def Above (S W : ι → Set κ) (n : ι → ℝ) (I : Finset ι) (Q : Finset κ) (c : ℝ) : Prop := ∀ p, AllowedOn W I Q p → likOf S W n I p ≤ c

/-- The page's steps, from the rows and pieces `(I, Q)` to `(I', Q')`. -/
inductive Step (S W : ι → Set κ) : Finset ι × Finset κ → Finset ι × Finset κ → Prop
  /-- (a) A row `r` whose support is its window is left out, and with it any pieces inside no support that is left (the page
  leaves out all of them). -/
  | row {I I' : Finset ι} {Q Q' : Finset κ} (r : ι) (hr : r ∈ I) (hI : ∀ i, i ∈ I' ↔ i ∈ I ∧ i ≠ r)
      (h : ∀ k ∈ Q, k ∈ S r ↔ k ∈ W r) (hQ : Q' ⊆ Q) (out : ∀ k ∈ Q, k ∉ Q' → ∀ i ∈ I', k ∉ S i) : Step S W (I, Q) (I', Q')
  /-- (b) A piece `a` is left out for another, `b`: every support that holds `a` holds `b`, every window that holds `b` holds `a`. -/
  | piece {I : Finset ι} {Q Q' : Finset κ} (a b : κ) (hb : b ∈ Q) (hab : b ≠ a) (hQ : ∀ k, k ∈ Q' ↔ k ∈ Q ∧ k ≠ a)
      (hS : ∀ i ∈ I, a ∈ S i → b ∈ S i) (hW : ∀ i ∈ I, b ∈ W i → a ∈ W i) : Step S W (I, Q) (I, Q')

/-- Any number of steps. -/
def Steps (S W : ι → Set κ) : Finset ι × Finset κ → Finset ι × Finset κ → Prop := Relation.ReflTransGen (Step S W)

/-- What every state has: supports in their windows, none empty, and weights above 0. -/
structure Rows (S W : ι → Set κ) (n : ι → ℝ) (I : Finset ι) (Q : Finset κ) : Prop where
  sub : ∀ i, S i ⊆ W i
  some : ∀ i ∈ I, ∃ k ∈ Q, k ∈ S i
  weight : ∀ i, 0 < n i

variable {I I' : Finset ι} {Q Q' : Finset κ} {p q : κ → ℝ}

lemma likOf_nonneg (hp : ∀ k, 0 ≤ p k) : 0 ≤ likOf S W n I p :=
  Finset.prod_nonneg fun _ _ => rpow_nonneg (div_nonneg (massOf_nonneg hp _) (massOf_nonneg hp _)) _

lemma likOf_pos (hS : ∀ i ∈ I, 0 < massOf p (S i)) (hW : ∀ i ∈ I, 0 < massOf p (W i)) : 0 < likOf S W n I p :=
  Finset.prod_pos fun i hi => rpow_pos_of_pos (div_pos (hS i hi) (hW i hi)) _

lemma support_of_pos (hn : ∀ i, 0 < n i) (hp : ∀ k, 0 ≤ p k) (h : 0 < likOf S W n I p) : ∀ i ∈ I, 0 < massOf p (S i) := fun i hi => by
  refine lt_of_le_of_ne (massOf_nonneg hp _) fun e => h.ne' (Finset.prod_eq_zero hi ?_)
  rw [← e, zero_div, zero_rpow (hn i).ne']

/-- No row less likely: the likelihood is not lower. -/
lemma likOf_mono (hn : ∀ i, 0 < n i) (hp : ∀ k, 0 ≤ p k) (h : ∀ i ∈ I, massOf p (S i) / massOf p (W i) ≤ massOf q (S i) / massOf q (W i)) :
    likOf S W n I p ≤ likOf S W n I q :=
  Finset.prod_le_prod₀ (fun _ _ => rpow_nonneg (div_nonneg (massOf_nonneg hp _) (massOf_nonneg hp _)) _)
    fun i hi => rpow_le_rpow (div_nonneg (massOf_nonneg hp _) (massOf_nonneg hp _)) (h i hi) (hn i).le

/-- Masses that are 0 off `Q` do not see what a set has off `Q`. -/
lemma massOf_congr {A B : Set κ} (h : ∀ k, p k ≠ 0 → (k ∈ A ↔ k ∈ B)) : massOf p A = massOf p B := by
  classical
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases hk : p k = 0
  · simp [hk]
  · simp [h k hk]

lemma Rows.step (h : Rows S W n I Q) (hs : Step S W (I, Q) (I', Q')) : Rows S W n I' Q' := by
  refine ⟨h.sub, ?_, h.weight⟩
  cases hs with
  | row r hr hI hrow hQ out =>
    intro i hi
    obtain ⟨k, hk, hkS⟩ := h.some i ((hI i).1 hi).1
    exact ⟨k, by by_contra hk'; exact out k hk hk' i hi hkS, hkS⟩
  | piece a b hb hab hQ hS hW =>
    intro i hi
    obtain ⟨k, hk, hkS⟩ := h.some i hi
    by_cases hka : k = a
    · subst hka; exact ⟨b, (hQ b).2 ⟨hb, hab⟩, hS i hi hkS⟩
    · exact ⟨k, (hQ k).2 ⟨hk, hka⟩, hkS⟩

open Classical in
/-- Masses on every piece of `Q`: always allowed, with a likelihood above 0. -/
lemma allowed_all (h : Rows S W n I Q) (hp : ∀ k, 0 ≤ p k) (h0 : ∀ k ∉ Q, p k = 0) {t : ℝ} (ht : 0 < t) :
    AllowedOn W I Q (p + t • fun k => if k ∈ Q then 1 else 0) ∧ ∀ i ∈ I, 0 < massOf (p + t • fun k => if k ∈ Q then (1 : ℝ) else 0) (S i) := by
  have nn : ∀ k, 0 ≤ (p + t • fun k => if k ∈ Q then (1 : ℝ) else 0) k := fun k =>
    add_nonneg (hp k) (mul_nonneg ht.le (by dsimp only; split_ifs; exacts [zero_le_one, le_rfl]))
  have hS : ∀ i ∈ I, 0 < massOf (p + t • fun k => if k ∈ Q then (1 : ℝ) else 0) (S i) := fun i hi => by
    obtain ⟨k, hk, hkS⟩ := h.some i hi
    refine lt_of_lt_of_le ?_ (le_massOf nn hkS)
    simp only [Pi.add_apply, Pi.smul_apply, hk, ite_true, smul_eq_mul, mul_one]; linarith [hp k]
  exact ⟨⟨nn, fun k hk => by simp [h0 k hk, hk], fun i hi => (hS i hi).trans_le (massOf_mono nn (h.sub i))⟩, hS⟩

/-- One step loses nothing: for allowed old masses with a likelihood above 0 there are allowed new ones that are no worse. -/
lemma step_no_worse (h : Rows S W n I Q) (hs : Step S W (I, Q) (I', Q')) (hp : AllowedOn W I Q p) (hpos : 0 < likOf S W n I p) :
    ∃ q, AllowedOn W I' Q' q ∧ likOf S W n I p ≤ likOf S W n I' q := by
  classical
  have hS := support_of_pos h.weight hp.1 hpos
  cases hs with
  | row r hr hI hrow hQ out =>
    let q : κ → ℝ := fun k => if k ∈ Q' then p k else 0
    have hq : ∀ k, 0 ≤ q k := fun k => by simp only [q]; split_ifs; exacts [hp.1 k, le_rfl]
    have hqp : ∀ k, q k ≤ p k := fun k => by simp only [q]; split_ifs; exacts [le_rfl, hp.1 k]
    have eS : ∀ i ∈ I', massOf q (S i) = massOf p (S i) := fun i hi => Finset.sum_congr rfl fun k _ => by
      split_ifs with hk
      · simp only [q]
        split_ifs with hk'
        · rfl
        · by_cases hkQ : k ∈ Q
          · exact absurd hk (out k hkQ hk' i hi)
          · rw [hp.2.1 k hkQ]
      · rfl
    have leW : ∀ i, massOf q (W i) ≤ massOf p (W i) := fun i => Finset.sum_le_sum fun k _ => by split_ifs; exacts [hqp k, le_rfl]
    have hqS : ∀ i ∈ I', 0 < massOf q (S i) := fun i hi => by rw [eS i hi]; exact hS i ((hI i).1 hi).1
    have hqW : ∀ i ∈ I', 0 < massOf q (W i) := fun i hi => (hqS i hi).trans_le (massOf_mono hq (h.sub i))
    refine ⟨q, ⟨hq, fun k hk => ite_eq_right hk, hqW⟩, ?_⟩
    have e : I = insert r I' := by ext i; rw [Finset.mem_insert, hI]; by_cases hir : i = r <;> simp [hir, hr]
    have hrI : r ∉ I' := fun h' => ((hI r).1 h').2 rfl
    have : likOf S W n I p = (massOf p (S r) / massOf p (W r)) ^ n r * likOf S W n I' p := by unfold likOf; rw [e, Finset.prod_insert hrI]
    rw [this]
    refine (mul_le_of_le_one_left (likOf_nonneg hp.1) (rpow_le_one (ratio_mem h.sub hp.1 r).1 (ratio_mem h.sub hp.1 r).2 (h.weight r).le)).trans ?_
    exact likOf_mono h.weight hp.1 fun i hi => by rw [eS i hi]; exact div_le_div_of_nonneg_left (massOf_nonneg hp.1 _) (hqW i hi) (leW i)
  | piece a b hb hab hQ' hSab hWab =>
    let q : κ → ℝ := fun k => if k = a then 0 else if k = b then p b + p a else p k
    have hq : ∀ k, 0 ≤ q k := fun k => by simp only [q]; split_ifs; exacts [le_rfl, add_nonneg (hp.1 b) (hp.1 a), hp.1 k]
    -- what a set has after the move
    have e : ∀ A : Set κ, massOf q A = massOf p A - (if a ∈ A then p a else 0) + if b ∈ A then p a else 0 := fun A => by
      have : q = p + Pi.single a (-p a) + Pi.single b (p a) := by
        funext k
        simp only [q, Pi.add_apply]
        rcases eq_or_ne k a with rfl | hka
        · simp [hab.symm]
        · rcases eq_or_ne k b with rfl | hkb
          · simp [hka]
          · simp [hka, hkb]
      rw [this, massOf_add, massOf_add, massOf_single, massOf_single]; split_ifs <;> ring
    have geS : ∀ i ∈ I, massOf p (S i) ≤ massOf q (S i) := fun i hi => by
      rw [e]; by_cases h1 : a ∈ S i
      · simp [h1, hSab i hi h1]
      · simp only [h1, ite_false]; split_ifs <;> linarith [hp.1 a]
    have leW : ∀ i ∈ I, massOf q (W i) ≤ massOf p (W i) := fun i hi => by
      rw [e]; by_cases h1 : b ∈ W i
      · simp [h1, hWab i hi h1]
      · simp only [h1, ite_false]; split_ifs <;> linarith [hp.1 a]
    have hqW : ∀ i ∈ I, 0 < massOf q (W i) := fun i hi => (hS i hi).trans_le ((geS i hi).trans (massOf_mono hq (h.sub i)))
    refine ⟨q, ⟨hq, fun k hk => ?_, hqW⟩, likOf_mono h.weight hp.1 fun i hi =>
      div_le_div₀ (massOf_nonneg hq _) (geS i hi) (hqW i hi) (leW i hi)⟩
    by_cases hka : k = a
    · simp [q, hka]
    · have hkQ : k ∉ Q := fun h' => hk ((hQ' k).2 ⟨h', hka⟩)
      have hkb : k ≠ b := fun h' => hkQ (h' ▸ hb)
      simp [q, hka, hkb, hp.2.1 k hkQ]

open Classical in
/-- With less and less mass on every piece besides, the likelihood of the rows that have some without it comes back. -/
lemma tendsto_likOf (hn : ∀ i, 0 < n i) (hW : ∀ i ∈ I, 0 < massOf p (W i)) (v : κ → ℝ) :
    Tendsto (fun t : ℝ => likOf S W n I (p + t • v)) (𝓝[>] 0) (𝓝 (likOf S W n I p)) := by
  have hc : ∀ A : Set κ, Tendsto (fun t : ℝ => massOf (p + t • v) A) (𝓝[>] 0) (𝓝 (massOf p A)) := fun A => by
    have : Continuous fun t : ℝ => massOf (p + t • v) A := (continuous_massOf A).comp (by fun_prop)
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  exact tendsto_finsetProd _ fun i hi => ((hc _).div (hc _) (hW i hi).ne').rpow_const (Or.inr (hn i).le)

/-- One step wins nothing: an upper bound of the old rows is one of the new. -/
lemma step_no_better (h : Rows S W n I Q) (hs : Step S W (I, Q) (I', Q')) {c : ℝ} (hc : Above S W n I Q c) : Above S W n I' Q' c := by
  classical
  intro q hq
  have h' := h.step hs
  cases hs with
  | row r hr hI hrow hQ out =>
    have h0 : ∀ k ∉ Q, q k = 0 := fun k hk => hq.2.1 k fun hk' => hk (hQ hk')
    refine le_of_tendsto (tendsto_likOf h.weight hq.2.2 fun k => if k ∈ Q then 1 else 0) ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    obtain ⟨ha, hS⟩ := allowed_all h hq.1 h0 ht
    refine (le_of_eq ?_).trans (hc _ ha)
    have e : I = insert r I' := by ext i; rw [Finset.mem_insert, hI]; by_cases hir : i = r <;> simp [hir, hr]
    have hrI : r ∉ I' := fun h' => ((hI r).1 h').2 rfl
    unfold likOf
    rw [e, Finset.prod_insert hrI, massOf_congr (A := S r) (B := W r) fun k hk => hrow k (by by_contra h'; exact hk (ha.2.1 k h')),
      div_self (ha.2.2 r hr).ne', one_rpow, one_mul]
  | piece a b hb hab hQ' hSab hWab =>
    exact hc q ⟨hq.1, fun k hk => hq.2.1 k fun hk' => hk ((hQ' k).1 hk').1, hq.2.2⟩

/-- An upper bound of the new rows is one of the old. -/
lemma step_bound (h : Rows S W n I Q) (hs : Step S W (I, Q) (I', Q')) {c : ℝ} (hc : Above S W n I' Q' c) : Above S W n I Q c := by
  classical
  intro p hp
  rcases (likOf_nonneg (S := S) (W := W) (n := n) (I := I) hp.1).eq_or_lt with h0 | h0
  · rw [← h0]
    have := (allowed_all (p := 0) (h.step hs) (fun _ => le_rfl) (fun _ _ => rfl) one_pos).1
    exact (likOf_nonneg this.1).trans (hc _ this)
  · obtain ⟨q, hq, hle⟩ := step_no_worse h hs hp h0
    exact hle.trans (hc q hq)

lemma Steps.rows (h : Rows S W n I Q) (hs : Steps S W (I, Q) (I', Q')) : Rows S W n I' Q' := by
  suffices ∀ x y : Finset ι × Finset κ, Steps S W x y → Rows S W n x.1 x.2 → Rows S W n y.1 y.2 from this _ _ hs h
  intro x y hs hx
  induction hs with
  | refl => exact hx
  | tail _ hstep ih => exact ih.step hstep

/-- **Theorem 12 (i)** of nonparametric.rst. After any number of steps the least upper bound of the likelihood is the same: the
upper bounds are. -/
theorem leave_out_bound (h : Rows S W n I Q) (hs : Steps S W (I, Q) (I', Q')) (c : ℝ) : Above S W n I Q c ↔ Above S W n I' Q' c := by
  suffices ∀ x y : Finset ι × Finset κ, Steps S W x y → Rows S W n x.1 x.2 → (Above S W n x.1 x.2 c ↔ Above S W n y.1 y.2 c) from this _ _ hs h
  intro x y hs hx
  induction hs with
  | refl => rfl
  | tail hbefore hstep ih => exact ih.trans ⟨step_no_better (Steps.rows hx hbefore) hstep, step_bound (Steps.rows hx hbefore) hstep⟩

lemma BestOn.pos (h : Rows S W n I Q) (hp : BestOn S W n I Q p) : 0 < likOf S W n I p := by
  classical
  obtain ⟨ha, hS⟩ := allowed_all (p := 0) h (fun _ => le_rfl) (fun _ _ => rfl) one_pos
  exact (likOf_pos hS ha.2.2).trans_le (hp.2 _ ha)

/-- **Theorem 12 (ii)**. If the new rows have no best answer, neither have the old. -/
theorem leave_out_none (h : Rows S W n I Q) (hs : Steps S W (I, Q) (I', Q')) (hno : ¬ ∃ q, BestOn S W n I' Q' q) : ¬ ∃ p, BestOn S W n I Q p := by
  suffices ∀ x y : Finset ι × Finset κ, Steps S W x y → Rows S W n x.1 x.2 → (∃ p, BestOn S W n x.1 x.2 p) → ∃ q, BestOn S W n y.1 y.2 q from
    fun hp => hno (this _ _ hs h hp)
  intro x y hs hx hp
  induction hs with
  | refl => exact hp
  | tail hbefore hstep ih =>
    obtain ⟨p, hp⟩ := ih
    have hr := Steps.rows hx hbefore
    obtain ⟨q, hq, hle⟩ := step_no_worse hr hstep hp.1 (hp.pos hr)
    exact ⟨q, hq, fun q' hq' => (step_no_better hr hstep (c := likOf S W n _ p) hp.2 q' hq').trans hle⟩

/-- Every row that was left out had its support equal to its window on the pieces that are left at the end; and nothing comes back. -/
lemma Steps.left_out {x y : Finset ι × Finset κ} (hs : Steps S W x y) :
    y.1 ⊆ x.1 ∧ y.2 ⊆ x.2 ∧ ∀ i ∈ x.1, i ∉ y.1 → ∀ k ∈ y.2, k ∈ S i ↔ k ∈ W i := by
  induction hs with
  | refl => exact ⟨subset_rfl, subset_rfl, fun i hi hi' => absurd hi hi'⟩
  | @tail y z _ hstep ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    cases hstep with
    | row r hr hI hrow hQ out =>
      refine ⟨fun i hi => h1 ((hI i).1 hi).1, hQ.trans h2, fun i hi hi' k hk => ?_⟩
      by_cases hir : i = r
      · subst hir; exact hrow k (hQ hk)
      · exact h3 i hi (fun h' => hi' ((hI i).2 ⟨h', hir⟩)) k (hQ hk)
    | piece a b hb hab hQ hS hW =>
      exact ⟨h1, fun k hk => h2 ((hQ k).1 hk).1, fun i hi hi' k hk => h3 i hi hi' k ((hQ k).1 hk).1⟩

/-- **Theorem 12 (iii)**. If the new rows have a best answer, so have the old, provided that each old row's support holds the
support of a new row, or a piece that lies in no window of an old row whose support is less than its window. -/
theorem leave_out_some [Nonempty ι] (h : Rows S W n Finset.univ Finset.univ) (hs : Steps S W (Finset.univ, Finset.univ) (I', Q'))
    (hhold : ∀ i, (∃ j ∈ I', ∀ k ∈ Q', k ∈ S j → k ∈ S i) ∨ ∃ k ∈ S i, ∀ j, S j ≠ W j → k ∉ W j)
    (hb : ∃ q, BestOn S W n I' Q' q) : ∃ p, PieceBest S W n p := by
  classical
  obtain ⟨q, hq⟩ := hb
  have hr' := Steps.rows h hs
  have hqS := support_of_pos hr'.weight hq.1.1 (hq.pos hr')
  let p : κ → ℝ := fun k => q k + if ∀ j, S j ≠ W j → k ∉ W j then 1 else 0
  have hpq : ∀ k, q k ≤ p k := fun k => by simp only [p]; split_ifs <;> linarith
  have hp : ∀ k, 0 ≤ p k := fun k => (hq.1.1 k).trans (hpq k)
  -- a row with something to say does not see the mass that was added
  have unseen : ∀ j, S j ≠ W j → ∀ A ⊆ W j, massOf p A = massOf q A := fun j hj A hA => Finset.sum_congr rfl fun k _ => by
    split_ifs with hk
    · simp only [p]; rw [ite_eq_right fun h' => h' j hj (hA hk), add_zero]
    · rfl
  have hold : ∀ i, 0 < massOf p (S i) := fun i => by
    rcases hhold i with ⟨j, hj, hk⟩ | ⟨k, hk, hk'⟩
    · obtain ⟨k, hkS, hk0⟩ := (massOf_pos hq.1.1).1 (hqS j hj)
      have hkQ : k ∈ Q' := by by_contra h'; exact hk0.ne' (hq.1.2.1 k h')
      exact (massOf_pos hp).2 ⟨k, hk k hkQ hkS, hk0.trans_le (hpq k)⟩
    · refine (massOf_pos hp).2 ⟨k, hk, ?_⟩
      simp only [p]; rw [ite_eq_left hk']; linarith [hq.1.1 k]
  have hW : ∀ i, 0 < massOf p (W i) := fun i => (hold i).trans_le (massOf_mono hp (h.sub i))
  obtain ⟨-, -, hout⟩ := Steps.left_out hs
  -- the likelihood is that of the new rows
  have e : pieceLik S W n p = likOf S W n I' q := by
    have e1 : pieceLik S W n p = likOf S W n I' p := by
      unfold pieceLik likOf
      refine (Finset.prod_subset (Finset.subset_univ I') fun i _ hi => ?_).symm
      suffices massOf p (S i) = massOf p (W i) by rw [this, div_self (hW i).ne', one_rpow]
      by_cases hSW : S i = W i
      · rw [hSW]
      · rw [unseen i hSW _ (h.sub i), unseen i hSW _ subset_rfl]
        exact massOf_congr fun k hk => hout i (Finset.mem_univ i) hi k (by by_contra h'; exact hk (hq.1.2.1 k h'))
    rw [e1]
    refine Finset.prod_congr rfl fun i hi => ?_
    by_cases hSW : S i = W i
    · rw [hSW, div_self (hW i).ne', div_self (hq.1.2.2 i hi).ne']
    · rw [unseen i hSW _ (h.sub i), unseen i hSW _ subset_rfl]
  refine ⟨p, hp, hW, fun r hr hrW => ?_⟩
  rw [e]
  exact (leave_out_bound h hs _).2 hq.2 r ⟨hr, fun k hk => absurd (Finset.mem_univ k) hk, fun i _ => hrW i⟩

/-- **Theorem 12 (iv)**. The old rows have no best answer if some row `r` with its support equal to its window has it on pieces of
which each lies in a window, and none in a support, of the rows whose support is less than their window. -/
theorem leave_out_never (h : Rows S W n Finset.univ Finset.univ) {r : ι} (hr : S r = W r)
    (hin : ∀ k ∈ S r, ∃ i, S i ≠ W i ∧ k ∈ W i) (hnot : ∀ k ∈ S r, ∀ i, S i ≠ W i → k ∉ S i) : ¬ ∃ p, PieceBest S W n p := by
  classical
  rintro ⟨p, hp, hW, hbest⟩
  have some : ∀ i, ∃ k ∈ (Finset.univ : Finset κ), k ∈ S i := fun i => h.some i (Finset.mem_univ i)
  have hpos : 0 < pieceLik S W n p := (pieceLik_one_pos h.sub fun i => let ⟨k, _, hk⟩ := some i; ⟨k, hk⟩).trans_le
    (hbest _ (fun _ => zero_le_one) fun i => (massOf_pos fun _ => zero_le_one).2 (let ⟨k, _, hk⟩ := some i; ⟨k, h.sub i hk, one_pos⟩))
  have hS := support_pos h.weight hp hpos
  let H : Finset ι := Finset.univ.filter fun i => S i ≠ W i
  -- the rows with something to say decide the likelihood
  have eH : ∀ q : κ → ℝ, (∀ i, 0 < massOf q (W i)) → pieceLik S W n q = likOf S W n H q := fun q hq => by
    refine (Finset.prod_subset (Finset.subset_univ H) fun i _ hi => ?_).symm
    have : S i = W i := by simpa [H] using hi
    rw [this, div_self (hq i).ne', one_rpow]
  let q : κ → ℝ := fun k => if k ∈ S r then 0 else p k
  have hq : ∀ k, 0 ≤ q k := fun k => by simp only [q]; split_ifs; exacts [le_rfl, hp k]
  have hqp : ∀ k, q k ≤ p k := fun k => by simp only [q]; split_ifs; exacts [hp k, le_rfl]
  have eS : ∀ i ∈ H, massOf q (S i) = massOf p (S i) := fun i hi => Finset.sum_congr rfl fun k _ => by
    split_ifs with hk
    · simp only [q]; rw [ite_eq_right fun h' => hnot k h' i (Finset.mem_filter.1 hi).2 hk]
    · rfl
  have hqW : ∀ i ∈ H, 0 < massOf q (W i) := fun i hi => by
    have := hS i
    rw [← eS i hi] at this; exact this.trans_le (massOf_mono hq (h.sub i))
  -- better than the best
  have better : likOf S W n H p < likOf S W n H q := by
    obtain ⟨k, hk, hk0⟩ := (massOf_pos hp).1 (hS r)
    obtain ⟨i, hi, hki⟩ := hin k hk
    have hiH : i ∈ H := Finset.mem_filter.2 ⟨Finset.mem_univ i, hi⟩
    have le : ∀ j ∈ H, massOf p (S j) / massOf p (W j) ≤ massOf q (S j) / massOf q (W j) := fun j hj => by
      rw [eS j hj]
      exact div_le_div_of_nonneg_left (massOf_nonneg hp _) (hqW j hj) (Finset.sum_le_sum fun k _ => by split_ifs; exacts [hqp k, le_rfl])
    refine Finset.prod_lt_prod₀ (fun j _ => rpow_pos_of_pos (div_pos (hS j) (hW j)) _)
      (fun j hj => rpow_le_rpow (ratio_mem h.sub hp j).1 (le j hj) (h.weight j).le) ⟨i, hiH, ?_⟩
    refine rpow_lt_rpow (ratio_mem h.sub hp i).1 ?_ (h.weight i)
    rw [eS i hiH]
    refine div_lt_div_of_pos_left (hS i) (hqW i hiH) (Finset.sum_lt_sum (fun k _ => by split_ifs; exacts [hqp k, le_rfl]) ⟨k, Finset.mem_univ k, ?_⟩)
    simp [hki, q, hk, hk0]
  -- a little mass everywhere makes it allowed for every row
  have hlim := tendsto_likOf (S := S) (W := W) (n := n) (I := H) (p := q) h.weight hqW fun k => if k ∈ (Finset.univ : Finset κ) then 1 else 0
  obtain ⟨t, ht, ht0⟩ := ((hlim.eventually (lt_mem_nhds better)).and self_mem_nhdsWithin).exists
  obtain ⟨ha, -⟩ := allowed_all (p := q) h hq (fun k hk => absurd (Finset.mem_univ k) hk) ht0
  have := hbest _ ha.1 fun i => ha.2.2 i (Finset.mem_univ i)
  rw [eH _ fun i => ha.2.2 i (Finset.mem_univ i), eH p hW] at this
  exact absurd ht (not_lt.2 this)

#print axioms leave_out_bound
#print axioms leave_out_none
#print axioms leave_out_some
#print axioms leave_out_never

end Surpyval.NonparametricLeaveOut
