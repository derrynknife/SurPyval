import SurpyvalProofs.SemiparametricBaselines

/-!
# Several causes: what the steps of the fit leave out, without truncation

**Theorem 3a** of `docs/proofs/semiparametric.rst`: if no failure of another cause, or of an unknown one, may lie in the interval of any failure whose age is not known, then without truncation no baselines at all have a higher likelihood than the best that rise, for each cause, at the innermost intervals of its failures and the running units. Baselines, positions and steps are those of `SemiparametricBaselines.lean`; the positions are the ends of the rows (`Ends`).

The proof takes the rises that Theorem 3b keeps, and moves each cause's gathered hazard to `moved`: at a position, the most that it had gathered by a right end that no left end stands before, from the position on. That is the page's one number for each block of right ends and then left ends.

* `innermost_enough`: **Theorem 3a**; `innermost_lik_le`: the same of the log-likelihood.
-/

open Real Finset
open scoped Matrix Classical

namespace Surpyval.SemiparametricCauses

variable {p m C : ℕ} {ι : Type*}

/-- A row's left end is at position `k`: a unit was running there, or was last known to be. -/
def Lft (D : ι → CauseRow p m C) (k : ℕ) : Prop := ∃ i, (D i).known = .running k ∨ ∃ a b Q, (D i).known = .failed a b Q ∧ (a : ℕ) = k

/-- The right end of a failure that is, or may be, of cause `c` is at position `k`. -/
def Rgt (D : ι → CauseRow p m C) (c : Fin C) (k : ℕ) : Prop := ∃ i a b Q, (D i).known = .failed a b Q ∧ c ∈ Q ∧ (b : ℕ) + 1 = k

/-- Step `j` is an innermost interval of cause `c`: it starts at the left end of one of its failures or of a running unit, and stops at the right end of one of its failures. -/
def Inner (D : ι → CauseRow p m C) (c : Fin C) (j : Fin m) : Prop :=
  (∃ i, (D i).known = .running j ∨ ∃ a b Q, (D i).known = .failed a b Q ∧ c ∈ Q ∧ a = j) ∧ Rgt D c (j + 1)

/-- Every position between the first and the last is an end of some row. -/
def Ends (D : ι → CauseRow p m C) : Prop := ∀ k, 0 < k → k < m → Lft D k ∨ ∃ i a b Q, (D i).known = .failed a b Q ∧ (b : ℕ) + 1 = k

/-! ## Gathered hazards -/

/-- What cause `c` has gathered by position `k`, if its rises are `d`. -/
noncomputable def sofar (d : Fin C → Fin m → ℝ) (c : Fin C) (k : ℕ) : ℝ := gath (every m C) d c 0 k

lemma sofar_succ (d : Fin C → Fin m → ℝ) (c : Fin C) (j : Fin m) : sofar d c (j + 1) = sofar d c j + d c j := by
  unfold sofar gath
  rw [steps_succ (Nat.zero_le _) j.2, sum_insert (by simp), add_comm]
  congr 1; simp [every, rise, Steps.bef, val]

lemma sofar_zero (d : Fin C → Fin m → ℝ) (c : Fin C) : sofar d c 0 = 0 := by simp [sofar, gath]

lemma sofar_eq (d : Fin C → Fin m → ℝ) (c : Fin C) (k : ℕ) : sofar d c k = ∑ j ∈ univ.filter fun j : Fin m => 0 ≤ (j : ℕ) ∧ (j : ℕ) < k, d c j := by
  unfold sofar gath; exact sum_congr rfl fun j _ => by simp [every, rise, Steps.bef, val]

lemma sofar_mono {d : Fin C → Fin m → ℝ} (h0 : ∀ c j, 0 ≤ d c j) (c : Fin C) {k l : ℕ} (h : k ≤ l) : sofar d c k ≤ sofar d c l := by
  rw [sofar_eq, sofar_eq]
  exact sum_le_sum_of_subset_of_nonneg (fun j hj => by simp only [mem_filter, mem_univ, true_and] at hj ⊢; omega) fun j _ _ => h0 c j

variable {D : ι → CauseRow p m C} {d : Fin C → Fin m → ℝ}

/-- The right ends of cause `c` that no left end stands before, from position `k` on, and the start. -/
noncomputable def reach (D : ι → CauseRow p m C) (c : Fin C) (k : ℕ) : Finset ℕ := (range (m + 1)).filter fun b => b = 0 ∨ (Rgt D c b ∧ ∀ l, k ≤ l → l < b → ¬Lft D l)

lemma reach_ne (D : ι → CauseRow p m C) (c : Fin C) (k : ℕ) : (reach D c k).Nonempty := ⟨0, mem_filter.2 ⟨mem_range.2 (Nat.succ_pos m), .inl rfl⟩⟩

/-- The hazard that cause `c` has gathered by position `k` once it is moved to the innermost intervals. -/
noncomputable def moved (D : ι → CauseRow p m C) (d : Fin C → Fin m → ℝ) (c : Fin C) (k : ℕ) : ℝ := (reach D c k).sup' (reach_ne D c k) (sofar d c)

/-- The rises of that. -/
noncomputable def shift (D : ι → CauseRow p m C) (d : Fin C → Fin m → ℝ) (c : Fin C) (j : Fin m) : ℝ := moved D d c (j + 1) - moved D d c j

lemma Rgt.le {c : Fin C} {k : ℕ} (h : Rgt D c k) : k ≤ m := by obtain ⟨i, a, b, Q, -, -, h⟩ := h; have := b.2; omega

lemma moved_mono (D : ι → CauseRow p m C) (d : Fin C → Fin m → ℝ) (c : Fin C) (k : ℕ) : moved D d c k ≤ moved D d c (k + 1) :=
  sup'_mono _ (fun b hb => by
    obtain ⟨h1, h2⟩ := mem_filter.1 hb
    exact mem_filter.2 ⟨h1, h2.imp_right fun h => ⟨h.1, fun l h3 => h.2 l (by omega)⟩⟩) _

lemma moved_nonneg (D : ι → CauseRow p m C) (d : Fin C → Fin m → ℝ) (c : Fin C) (k : ℕ) : 0 ≤ moved D d c k := by
  have := le_sup' (sofar d c) (mem_filter.2 ⟨mem_range.2 (Nat.succ_pos m), .inl rfl⟩ : 0 ∈ reach D c k)
  rwa [sofar_zero] at this

/-- *The left ends fall.* -/
lemma moved_left (h0 : ∀ c j, 0 ≤ d c j) (c : Fin C) {k : ℕ} (hk : Lft D k) : moved D d c k ≤ sofar d c k := by
  refine sup'_le _ _ fun b hb => sofar_mono h0 c ?_
  rcases (mem_filter.1 hb).2 with h | h
  · omega
  · by_contra hlt; exact h.2 k le_rfl (not_le.1 hlt) hk

lemma le_moved {c : Fin C} {k b : ℕ} (hb : Rgt D c b) (h : b ≤ k) : sofar d c b ≤ moved D d c k :=
  le_sup' (sofar d c) (mem_filter.2 ⟨mem_range.2 (Nat.lt_succ_of_le hb.le), .inr ⟨hb, fun l h1 h2 => by omega⟩⟩)

lemma sofar_shift (D : ι → CauseRow p m C) (d : Fin C → Fin m → ℝ) (c : Fin C) {k : ℕ} (hk : k ≤ m) : sofar (shift D d) c k = moved D d c k - moved D d c 0 := by
  induction k with
  | zero => rw [sofar_zero, sub_self]
  | succ k ih => rw [sofar_succ (shift D d) c ⟨k, hk⟩]; simp only [shift]; rw [ih (by omega)]; ring

/-! ## Where the moved hazards rise -/

variable {atom : ℕ → Prop}

/-- They rise in innermost intervals alone. -/
lemma shift_inner (hD : ∀ i, (D i).Ordered) (hA : Apart atom D) (hE : Ends D) {c : Fin C} {j : Fin m} (h : ¬Inner D c j) : shift D d c j = 0 := by
  by_contra hne
  refine h ?_
  -- a right end after `j` that a left end at `j` alone stood before
  obtain ⟨b, hb, hb'⟩ : ∃ b ∈ reach D c (j + 1), b ∉ reach D c j := by
    by_contra hno; push Not at hno
    exact hne (sub_eq_zero.2 (le_antisymm (sup'_mono _ hno _) (moved_mono D d c j)))
  obtain ⟨hr, h1⟩ := mem_filter.1 hb
  have b0 : b ≠ 0 := fun h => hb' (mem_filter.2 ⟨hr, .inl h⟩)
  obtain ⟨h2, h3⟩ := h1.resolve_left b0
  obtain ⟨l, l1, l2, l3⟩ : ∃ l, (j : ℕ) ≤ l ∧ l < b ∧ Lft D l := by
    by_contra hno; push Not at hno
    exact hb' (mem_filter.2 ⟨hr, .inr ⟨h2, fun l l1 l2 => hno l l1 l2⟩⟩)
  have lj : l = j := by by_contra hl; exact h3 l (by omega) l2 l3
  subst lj
  have ord : ∀ i a b Q, (D i).known = .failed a b Q → (a : ℕ) ≤ b := fun i a b Q hk => by have := hD i; unfold CauseRow.Ordered at this; rw [hk] at this; exact this.2
  have right : Rgt D c (j + 1) := by
    obtain ⟨i, a', b', Q', hk, hc, hbb⟩ := h2
    by_cases hbj : b = j + 1
    · exact ⟨i, a', b', Q', hk, hc, hbb.trans hbj⟩
    have ha : (a' : ℕ) ≤ j := by
      by_contra hlt
      have := ord i a' b' Q' hk
      exact h3 a' (by omega) (by omega) ⟨i, .inr ⟨a', b', Q', hk, rfl⟩⟩
    rcases hA i a' b' Q' hk with hs | ⟨c', rfl, only⟩
    · have := Fin.ext_iff.1 hs.1; omega
    · obtain rfl : c = c' := by simpa using hc
      have hb2 := b'.2
      rcases hE (j + 1) (Nat.succ_pos _) (by omega) with hl | ⟨k, a2, b2, Q2, hk2, he⟩
      · exact absurd hl (h3 (j + 1) le_rfl (by omega))
      · have := only k a2 b2 Q2 hk2 (Fin.le_def.2 (by have := ord k a2 b2 Q2 hk2; omega)) (Fin.le_def.2 (by omega))
        exact ⟨k, a2, b2, Q2, hk2, by rw [this]; simp, he⟩
  refine ⟨?_, right⟩
  obtain ⟨i, a', b', Q', hk, hc, hbb⟩ := right
  have ho := ord i a' b' Q' hk
  by_cases haj : a' = j
  · exact ⟨i, .inr ⟨a', b', Q', hk, hc, haj⟩⟩
  obtain ⟨k, hr' | ⟨a2, b2, Q2, hk2, he⟩⟩ := l3
  · exact ⟨k, .inl hr'⟩
  · refine ⟨k, .inr ⟨a2, b2, Q2, hk2, ?_, Fin.ext he⟩⟩
    rcases hA i a' b' Q' hk with hs | ⟨c', rfl, only⟩
    · exact absurd (Fin.ext (by have := Fin.ext_iff.1 hs.1; omega)) haj
    · obtain rfl : c = c' := by simpa using hc
      have := only k a2 b2 Q2 hk2 (Fin.le_def.2 (by omega)) (Fin.le_def.2 (by have := ord k a2 b2 Q2 hk2; omega))
      rw [this]; simp

/-- At a known age that no other interval holds, the rises stay as they were. -/
lemma shift_age (hD : ∀ i, (D i).Ordered) (h0 : ∀ c j, 0 ≤ d c j) (hs : ∀ c j, ¬Covered D c j → d c j = 0) {c : Fin C} {j : Fin m} (hj : Lft D j) (hc : Covered D c j)
    (alone : ∀ k a b Q, (D k).known = .failed a b Q → a ≤ j → j ≤ b → a = b) : shift D d c j = d c j := by
  have right : Rgt D c (j + 1) := by
    obtain ⟨i, a, b, Q, hk, hq, h1, h2⟩ := hc
    have := alone i a b Q hk h1 h2; subst this
    exact ⟨i, a, a, Q, hk, hq, by rw [le_antisymm h1 h2]⟩
  have e1 : moved D d c (j + 1) = sofar d c (j + 1) := by
    refine le_antisymm (sup'_le _ _ fun b hb => sofar_mono h0 c ?_) (le_moved right le_rfl)
    rcases (mem_filter.1 hb).2 with h | ⟨⟨i, a', b', Q', hk, hq, hbb⟩, hl⟩
    · omega
    · by_contra hlt
      have ha : a' ≤ j := by
        by_contra h; have h' := Fin.lt_def.1 (not_le.1 h)
        have := hD i; unfold CauseRow.Ordered at this; rw [hk] at this
        have := Fin.le_def.1 this.2
        exact hl a' h' (by omega) ⟨i, .inr ⟨a', b', Q', hk, rfl⟩⟩
      have := alone i a' b' Q' hk ha (Fin.le_def.2 (by omega))
      have h2 := Fin.le_def.1 ha
      have h3 := Fin.ext_iff.1 this; omega
  have e2 : moved D d c j = sofar d c j := by
    refine le_antisymm (moved_left h0 c hj) ?_
    have key : ∀ n ≤ (j : ℕ), sofar d c n ≤ moved D d c j := fun n => by
      induction n with
      | zero => intro _; rw [sofar_zero]; exact moved_nonneg D d c j
      | succ n ih =>
        intro hn
        by_cases hR : Rgt D c (n + 1)
        · exact le_moved hR hn
        have hnm : n < m := by have := j.2; omega
        by_cases hC : Covered D c ⟨n, hnm⟩
        · obtain ⟨i, a', b', Q', hk, hq, h1, h2⟩ := hC
          have h1' := Fin.le_def.1 h1
          have h2' := Fin.le_def.1 h2
          simp only at h1' h2'
          have hb : (b' : ℕ) + 1 ≤ j := by
            by_contra hlt
            have := alone i a' b' Q' hk (Fin.le_def.2 (by omega)) (Fin.le_def.2 (by omega))
            have := Fin.ext_iff.1 this; omega
          exact (sofar_mono h0 c (by omega)).trans (le_moved ⟨i, a', b', Q', hk, hq, rfl⟩ hb)
        · have := sofar_succ d c ⟨n, hnm⟩
          simp only at this
          rw [this, hs c _ hC, add_zero]; exact ih (by omega)
    exact key j le_rfl
  rw [shift, e1, e2, sofar_succ]; ring

/-! ## No row loses -/

variable {β : Fin C → Fin p → ℝ}

lemma upTo_sofar (β : Fin C → Fin p → ℝ) (d : Fin C → Fin m → ℝ) {r : CauseRow p m C} (hr : r.start = 0) (k : ℕ) : r.upTo (every m C) (β, d) k = exp (-∑ c, exp (β c ⬝ᵥ r.z) * sofar d c k) := by
  rw [upTo_eq r (β, d) (fun j _ _ (h : False) => h)]; unfold CauseRow.load; rw [hr]; rfl

/-- A failure in steps in which one cause alone rises. -/
lemma chance_alone (h0 : ∀ c j, 0 ≤ d c j) {r : CauseRow p m C} {a b : Fin m} {c : Fin C} (hk : r.known = .failed a b {c}) (ha : r.start ≤ a) (hab : a ≤ b) (ho : ∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → d c' j = 0) :
    r.chance (every m C) (β, d) = r.upTo (every m C) (β, d) a - r.upTo (every m C) (β, d) (b + 1) := by
  obtain ⟨y, h1, h2⟩ := rises_are_parameters ⟨fun c j => d c j ≠ 0, fun _ _ => True, fun _ => False⟩ (fun _ h => h) β h0 fun c j h => not_not.1 h
  have h3 : ∀ k, r.upTo _ (β, y) k = r.upTo (every m C) (β, d) k := fun k => h2 ⟨r.start, .running k, r.z, r.n⟩
  rw [← h2, only_cause h1 hk ha hab (mem_singleton_self c) fun c' hc j j1 j2 => not_not.2 (ho c' hc j j1 j2), h3, h3]

/-- *No row loses.* -/
lemma shift_enough (hD : ∀ i, (D i).Ordered) (h00 : ∀ i, (D i).start = 0) (hA : Apart atom D) (hE : Ends D) (h0 : ∀ c j, 0 ≤ d c j) (hs : ∀ c j, ¬Covered D c j → d c j = 0) (i : ι) :
    (D i).chance (every m C) (β, d) ≤ (D i).chance (every m C) (β, shift D d) := by
  set r := D i with hr
  have ord := hD i
  unfold CauseRow.Ordered at ord
  have w0 : ∀ c, 0 ≤ exp (β c ⬝ᵥ r.z) := fun c => (exp_pos _).le
  have s0 : ∀ c j, 0 ≤ shift D d c j := fun c j => sub_nonneg.2 (moved_mono D d c j)
  have inner_cov : ∀ c j, Inner D c j → Covered D c j := fun c j h => by
    obtain ⟨k, a, b, Q, hk, hq, hb⟩ := h.2
    have := hD k; unfold CauseRow.Ordered at this; rw [hk] at this
    have h3 := Fin.le_def.1 this.2
    exact ⟨k, a, b, Q, hk, hq, Fin.le_def.2 (by omega), Fin.le_def.2 (by omega)⟩
  have alive : ∀ k ≤ m, Lft D k → r.upTo (every m C) (β, d) k ≤ r.upTo (every m C) (β, shift D d) k := fun k hk hl => by
    rw [upTo_sofar β d (h00 i), upTo_sofar β _ (h00 i)]
    refine exp_le_exp.2 (neg_le_neg (sum_le_sum fun c _ => mul_le_mul_of_nonneg_left ?_ (w0 c)))
    rw [sofar_shift D d c hk]; linarith [moved_left h0 c hl, moved_nonneg D d c 0]
  rcases hk : r.known with stop | ⟨a, b, Q⟩
  · rw [hk] at ord
    unfold CauseRow.chance; rw [hk]
    exact alive stop ord.2 ⟨i, .inl hk⟩
  rw [hk] at ord
  have la : Lft D a := ⟨i, .inr ⟨a, b, Q, hk, rfl⟩⟩
  by_cases hon : ∃ c, Q = {c} ∧ ∀ k a' b' Q', (D k).known = .failed a' b' Q' → a' ≤ b → a ≤ b' → Q' = {c}
  · -- one cause alone in the interval
    obtain ⟨c, rfl, only⟩ := hon
    have cz : ∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → ¬Covered D c' j := fun c' hne j j1 j2 ⟨k, a', b', Q', hk', hq, h1, h2⟩ => by
      rw [only k a' b' Q' hk' (h1.trans j2) (j1.trans h2), mem_singleton] at hq; exact hne hq
    have dz : ∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → d c' j = 0 := fun c' hne j j1 j2 => hs c' j (cz c' hne j j1 j2)
    have sz : ∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → shift D d c' j = 0 := fun c' hne j j1 j2 => shift_inner hD hA hE fun h => cz c' hne j j1 j2 (inner_cov c' j h)
    have flat : ∀ d' : Fin C → Fin m → ℝ, (∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → d' c' j = 0) → ∀ c', c' ≠ c → sofar d' c' (b + 1) = sofar d' c' a := fun d' hz c' hne => by
      obtain ⟨n, hn⟩ := Nat.exists_eq_add_of_le (Fin.le_def.1 ord.2)
      have key : ∀ q ≤ n + 1, sofar d' c' (a + q) = sofar d' c' a := fun q => by
        induction q with
        | zero => intro _; rfl
        | succ q ih =>
          intro hq
          have hb := b.2
          have := sofar_succ d' c' ⟨a + q, by omega⟩
          simp only at this
          rw [← add_assoc, this, hz c' hne _ (Fin.le_def.2 (by simp)) (Fin.le_def.2 (by simp only; omega)), add_zero]; exact ih (by omega)
      rw [show (b : ℕ) + 1 = a + (n + 1) by omega]; exact key _ le_rfl
    set w := exp (β c ⬝ᵥ r.z)
    have form : ∀ d' : Fin C → Fin m → ℝ, (∀ c j, 0 ≤ d' c j) → (∀ c', c' ≠ c → ∀ j, a ≤ j → j ≤ b → d' c' j = 0) →
        r.chance (every m C) (β, d') = exp (-∑ c' ∈ univ.erase c, exp (β c' ⬝ᵥ r.z) * sofar d' c' a) * (exp (-(w * sofar d' c a)) - exp (-(w * sofar d' c (b + 1)))) := fun d' h0' hz => by
      have e : ∑ c' ∈ univ.erase c, exp (β c' ⬝ᵥ r.z) * sofar d' c' (b + 1) = ∑ c' ∈ univ.erase c, exp (β c' ⬝ᵥ r.z) * sofar d' c' a := sum_congr rfl fun c' hc' => by rw [flat d' hz c' (ne_of_mem_erase hc')]
      rw [chance_alone h0' hk ord.1 ord.2 hz, upTo_sofar β d' (h00 i), upTo_sofar β d' (h00 i), ← add_sum_erase _ _ (mem_univ c), ← add_sum_erase _ (fun c' => exp (β c' ⬝ᵥ r.z) * sofar d' c' (b + 1)) (mem_univ c), e, neg_add, neg_add, exp_add, exp_add]
      ring
    rw [form d h0 dz, form _ s0 sz]
    have bm : (b : ℕ) + 1 ≤ m := b.2
    have wp : 0 ≤ w := (exp_pos _).le
    have i1 : exp (-∑ c' ∈ univ.erase c, exp (β c' ⬝ᵥ r.z) * sofar d c' a) ≤ exp (-∑ c' ∈ univ.erase c, exp (β c' ⬝ᵥ r.z) * sofar (shift D d) c' a) := by
      refine exp_le_exp.2 (neg_le_neg (sum_le_sum fun c' _ => mul_le_mul_of_nonneg_left ?_ (w0 c')))
      rw [sofar_shift D d c' a.2.le]; linarith [moved_left h0 c' la, moved_nonneg D d c' 0]
    have gl := moved_left h0 c la
    have gr : sofar d c (b + 1) ≤ moved D d c (b + 1) := le_moved ⟨i, a, b, {c}, hk, mem_singleton_self c, rfl⟩ le_rfl
    have m0 := moved_nonneg D d c 0
    have ab := sofar_mono h0 c (show (a : ℕ) ≤ b + 1 from (Fin.le_def.1 ord.2).trans (Nat.le_succ _))
    have i2 : exp (-(w * sofar d c a)) - exp (-(w * sofar d c (b + 1))) ≤ exp (-(w * sofar (shift D d) c a)) - exp (-(w * sofar (shift D d) c (b + 1))) := by
      rw [sofar_shift D d c a.2.le, sofar_shift D d c bm]
      have e : ∀ x, exp (-(w * (x - moved D d c 0))) = exp (w * moved D d c 0) * exp (-(w * x)) := fun x => by rw [← exp_add]; congr 1; ring
      rw [e, e, ← mul_sub]
      have h1 : exp (-(w * sofar d c a)) ≤ exp (-(w * moved D d c a)) := exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left gl wp))
      have h2 : exp (-(w * moved D d c (b + 1))) ≤ exp (-(w * sofar d c (b + 1))) := exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left gr wp))
      have h3 : exp (-(w * sofar d c (b + 1))) ≤ exp (-(w * sofar d c a)) := exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left ab wp))
      have h4 : 1 ≤ exp (w * moved D d c 0) := one_le_exp (mul_nonneg wp m0)
      nlinarith
    exact mul_le_mul i1 i2 (sub_nonneg.2 (exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left ab wp)))) (exp_pos _).le
  · -- a known age that no other interval holds
    obtain ⟨hab, -⟩ := (hA i a b Q hk).resolve_right hon
    subst hab
    have alone : ∀ k a' b' Q', (D k).known = .failed a' b' Q' → a' ≤ a → a ≤ b' → a' = b' := fun k a' b' Q' hk' h1 h2 => by
      rcases hA k a' b' Q' hk' with h | ⟨c, rfl, only⟩
      · exact h.1
      · exact absurd ⟨c, only i a a Q hk h2 h1, fun k2 a2 b2 Q2 hk2 g1 g2 => only k2 a2 b2 Q2 hk2 (g1.trans h2) (h1.trans g2)⟩ hon
    have same : ∀ c, shift D d c a = d c a := fun c => by
      by_cases hc : Covered D c a
      · exact shift_age hD h0 hs la hc alone
      · rw [hs c a hc]; exact shift_inner hD hA hE fun h => hc (inner_cov c a h)
    have E : ∀ d' : Fin C → Fin m → ℝ, r.chance (every m C) (β, d') = r.upTo (every m C) (β, d') a * ∑ c ∈ Q, fail (every m C) (β, d') r.z a c := fun d' => by
      unfold CauseRow.chance; rw [hk]
      simp only
      rw [steps_succ le_rfl a.2, sum_insert (by simp), sum_eq_zero (s := univ.filter fun j : Fin m => (a : ℕ) ≤ j ∧ (j : ℕ) < a) fun j hj => by simp only [mem_filter, mem_univ, true_and] at hj; omega, add_zero, mul_sum]
    have hz : ∀ c, haz (every m C) (β, shift D d) r.z c a = haz (every m C) (β, d) r.z c a := fun c => by rw [haz_every, haz_every, same]
    have F : ∀ c, fail (every m C) (β, shift D d) r.z a c = fail (every m C) (β, d) r.z a c := fun c => by
      unfold fail; rw [past_every, past_every, hz]; unfold lam; rw [sum_congr rfl fun c _ => hz c]
    rw [E, E, sum_congr rfl fun c _ => F c]
    exact mul_le_mul_of_nonneg_right (alive a a.2.le la) (sum_nonneg fun c _ => fail_nonneg (allowed_every h0) _ _ _)

/-- **Theorem 3a** of semiparametric.rst. Let no failure of another cause, or of an unknown one, possibly lie in the interval of any failure whose age is not known (`Apart`), let no unit enter late, and let the fit give each cause the innermost intervals of its failures and the running units. Then for any baselines, and any coefficients, the fit has baselines under which every row is as likely, or more. -/
theorem innermost_enough (hD : ∀ i, (D i).Ordered) (h00 : ∀ i, (D i).start = 0) (hE : Ends D) (hA : Apart atom D) (K : Steps m C) (hi : ∀ j, ¬K.inf j) (hK : ∀ c j, Inner D c j → K.may c j)
    (B : Baselines C) (hB : B.Together atom) (β : Fin C → Fin p → ℝ) : ∃ y, Allowed K (β, y) ∧ ∀ i, B.chance β (D i) ≤ (D i).chance K (β, y) := by
  have k0 := kept_nonneg D B
  have ks : ∀ c j, ¬Covered D c j → kept D B c j = 0 := fun c j h => by unfold kept; rw [ite_eq_right h]
  obtain ⟨y, h1, h2⟩ := rises_are_parameters K hi β (d := shift D (kept D B)) (fun c j => sub_nonneg.2 (moved_mono D _ c j)) fun c j h => shift_inner hD hA hE fun hc => h (hK c j hc)
  exact ⟨y, h1, fun i => by rw [h2]; exact (kept_enough hD hB hA i).trans (shift_enough hD h00 hA hE k0 ks i)⟩

/-- **Theorem 3a** of semiparametric.rst: *without truncation no baselines have a higher likelihood than the best that rise at the steps of the fit.* -/
theorem innermost_lik_le [Fintype ι] (hD : ∀ i, (D i).Ordered) (hn : ∀ i, 0 ≤ (D i).n) (h00 : ∀ i, (D i).start = 0) (hE : Ends D) (hA : Apart atom D) (K : Steps m C) (hi : ∀ j, ¬K.inf j) (hK : ∀ c j, Inner D c j → K.may c j)
    {B : Baselines C} (hB : B.Together atom) {β : Fin C → Fin p → ℝ} (pos : ∀ i, 0 < B.chance β (D i)) : ∃ y, Fine K D (β, y) ∧ ∑ i, (D i).n * log (B.chance β (D i)) ≤ causeLik K D (β, y) := by
  obtain ⟨y, h1, h2⟩ := innermost_enough hD h00 hE hA K hi hK B hB β
  exact ⟨y, ⟨h1, fun i => (pos i).trans_le (h2 i)⟩, sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_log (pos i) (h2 i)) (hn i)⟩

end Surpyval.SemiparametricCauses

#print axioms Surpyval.SemiparametricCauses.innermost_enough
#print axioms Surpyval.SemiparametricCauses.innermost_lik_le
