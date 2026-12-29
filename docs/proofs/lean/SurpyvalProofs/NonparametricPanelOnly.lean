import SurpyvalProofs.PanelCounts

/-!
# Panel counts: where the best mean function is the only one

Theorem 20 of `docs/proofs/nonparametric.rst`, and the last words of Theorem 18 ("With no events it is 0"). The rows are those of
`PanelData.lean`; `Follows` says what both likelihoods have in common: at each time after 0 the rows that start there have together
no more weight than those that end there. `mleRows` and `pseudoRows` are the rows of units with their inspections.
-/

open Set

namespace Surpyval.NonparametricPanelOnly

open Surpyval.NP

set_option linter.unusedSectionVars false

variable {ρ : Type*} [Fintype ρ] {C : ρ → Count} {L L' M : ℝ → ℝ}

open Classical in
/-- What a mean function weighs at the time `t`: the weight of the rows that end there less that of those that start there. For the
rows of units (`mleRows`) it is, after time 0, the weight of the units whose last inspection is at `t`; for the pseudo-likelihood
the weight of all inspections at `t`. -/
noncomputable def lastWeight (C : ρ → Count) (t : ℝ) : ℝ := ∑ r, ((if (C r).upto = t then (C r).weight else 0) - if (C r).since = t then (C r).weight else 0)

/-- At each time after 0 no more weight starts than ends. -/
def Follows (C : ρ → Count) : Prop := ∀ t, 0 < t → 0 ≤ lastWeight C t

/-- The times of the rows, and 0. -/
noncomputable def allTimes (C : ρ → Count) : Finset ℝ := insert 0 (timesOf C)

lemma allTimes_nonneg (hC : ∀ r, (C r).Legal) {t : ℝ} (ht : t ∈ allTimes C) : 0 ≤ t := by
  rcases Finset.mem_insert.1 ht with rfl | h
  exacts [le_rfl, times_nonneg hC t h]

open Classical in
/-- The highest value of `f` at a time of `T` until `x`. -/
noncomputable def highest (T : Finset ℝ) (f : ℝ → ℝ) (x : ℝ) : ℝ := if h : (T.filter (· ≤ x)).Nonempty then (T.filter (· ≤ x)).sup' h f else 0

lemma highest_le {T : Finset ℝ} {f : ℝ → ℝ} {x a : ℝ} (hn : ∃ t ∈ T, t ≤ x) (h : ∀ t ∈ T, t ≤ x → f t ≤ a) : highest T f x ≤ a := by
  obtain ⟨t, ht, htx⟩ := hn
  rw [highest, dite_eq_left ⟨t, Finset.mem_filter.2 ⟨ht, htx⟩⟩]
  exact Finset.sup'_le _ _ fun s hs => h s (Finset.mem_filter.1 hs).1 (Finset.mem_filter.1 hs).2

lemma le_highest {T : Finset ℝ} {f : ℝ → ℝ} {x t : ℝ} (ht : t ∈ T) (htx : t ≤ x) : f t ≤ highest T f x := by
  rw [highest, dite_eq_left ⟨t, Finset.mem_filter.2 ⟨ht, htx⟩⟩]
  exact Finset.le_sup' f (Finset.mem_filter.2 ⟨ht, htx⟩)

/-- A function on finitely many times that does not fall and is 0 at 0 is part of a mean function. -/
lemma exists_mean {T : Finset ℝ} (h0 : (0 : ℝ) ∈ T) {f : ℝ → ℝ} (hf : MonotoneOn f T) (f0 : f 0 = 0) :
    ∃ L, IsMean L ∧ ∀ t ∈ T, L t = f t := by
  have at_ : ∀ t ∈ T, highest T f t = f t := fun t ht =>
    le_antisymm (highest_le ⟨t, ht, le_rfl⟩ fun s hs hst => hf hs ht hst) (le_highest ht le_rfl)
  exact ⟨highest T f, ⟨by rw [at_ 0 h0, f0], fun x hx y _ hxy => highest_le ⟨0, h0, hx⟩ fun t ht htx => le_highest ht (htx.trans hxy)⟩, at_⟩

/-- What the rows expect in all, by times. -/
lemma sum_weight_rise (C : ρ → Count) (L : ℝ → ℝ) : ∑ r, (C r).weight * (C r).rise L = ∑ t ∈ allTimes C, lastWeight C t * L t := by
  classical
  simp only [lastWeight, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun r _ => ?_
  have h1 : (C r).upto ∈ allTimes C := Finset.mem_insert_of_mem (upto_mem r)
  have h2 : (C r).since ∈ allTimes C := Finset.mem_insert_of_mem (since_mem r)
  simp only [sub_mul, Finset.sum_sub_distrib, ite_mul, zero_mul]
  rw [Finset.sum_ite_eq, Finset.sum_ite_eq, ite_eq_left h1, ite_eq_left h2, Count.rise]; ring

/-- The likelihood: what is expected in all, and the rises of the rows with events. -/
lemma panelLik_eq (C : ρ → Count) (L : ℝ → ℝ) :
    panelLik C L = Real.exp (-∑ r, (C r).weight * (C r).rise L) * ∏ r, ((C r).weight * (C r).rise L) ^ (C r).events / (C r).events.factorial := by
  rw [panelLik, ← Finset.sum_neg_distrib, Real.exp_sum, ← Finset.prod_mul_distrib]
  exact Finset.prod_congr rfl fun r _ => by rw [Count.chance]; ring

lemma best_pos (hC : ∀ r, (C r).Legal) (hL : PanelBest C L) : 0 < panelLik C L := by
  have m : IsMean fun x : ℝ => x := ⟨rfl, fun _ _ _ _ h => h⟩
  exact (Finset.prod_pos fun r _ => chance_pos' (hC r) (.inr (sub_pos.2 (hC r).since_lt))).trans_le (hL.2 _ m)

lemma best_rise (hC : ∀ r, (C r).Legal) (hL : PanelBest C L) {r : ρ} (hr : (C r).events ≠ 0) : 0 < (C r).rise L := by
  have h := best_pos hC hL
  have : 0 < (C r).chance L := lt_of_le_of_ne (chance_nonneg' (hC r) hL.1) fun h0 => h.ne' (Finset.prod_eq_zero (Finset.mem_univ r) h0.symm)
  exact (events_or_rise (hC r) hL.1 this).resolve_left hr

/-- Halfway between two best mean functions is another, and the rows with events rise as much under both. -/
lemma halfway (hC : ∀ r, (C r).Legal) (hL : PanelBest C L) (hL' : PanelBest C L') :
    PanelBest C (fun x => (L x + L' x) / 2) ∧ ∀ r, (C r).events ≠ 0 → (C r).rise L = (C r).rise L' := by
  set M : ℝ → ℝ := fun x => (L x + L' x) / 2
  have hM : IsMean M := ⟨by simp [M, hL.1.zero, hL'.1.zero], fun x hx y hy hxy => by
    have := hL.1.mono hx hy hxy; have := hL'.1.mono hx hy hxy; simp only [M]; linarith⟩
  have e : panelLik C L = panelLik C L' := le_antisymm (hL'.2 _ hL.1) (hL.2 _ hL'.1)
  have rs : ∀ r, (C r).rise M = ((C r).rise L + (C r).rise L') / 2 := fun r => by simp only [Count.rise, M]; ring
  -- row by row, the square is at least the product
  have row : ∀ r, (C r).chance L * (C r).chance L' ≤ (C r).chance M ^ 2 ∧
      ((C r).events ≠ 0 → (C r).rise L ≠ (C r).rise L' → (C r).chance L * (C r).chance L' < (C r).chance M ^ 2) := fun r => by
    have x0 := mul_nonneg (hC r).weight_pos.le (rise_nonneg (hC r) hL.1)
    have y0 := mul_nonneg (hC r).weight_pos.le (rise_nonneg (hC r) hL'.1)
    set x := (C r).weight * (C r).rise L with hx
    set y := (C r).weight * (C r).rise L' with hy
    have e1 : (C r).weight * (C r).rise M = (x + y) / 2 := by rw [rs, hx, hy]; ring
    have c1 : (C r).chance L * (C r).chance L' = Real.exp (-(x + y)) / (((C r).events.factorial : ℝ) ^ 2) * (x * y) ^ (C r).events := by
      rw [Count.chance, Count.chance, ← hx, ← hy, neg_add, Real.exp_add, mul_pow]; ring
    have c2 : (C r).chance M ^ 2 = Real.exp (-(x + y)) / (((C r).events.factorial : ℝ) ^ 2) * (((x + y) / 2) ^ 2) ^ (C r).events := by
      have : Real.exp (-(x + y)) = Real.exp (-((x + y) / 2)) ^ 2 := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
      rw [Count.chance, e1, this, div_pow, mul_pow, ← pow_mul, ← pow_mul, mul_comm (C r).events 2]; ring
    have f0 : 0 < Real.exp (-(x + y)) / (((C r).events.factorial : ℝ) ^ 2) := div_pos (Real.exp_pos _) (pow_pos (Nat.cast_pos.2 (Nat.factorial_pos _)) 2)
    have sq : x * y ≤ ((x + y) / 2) ^ 2 := by nlinarith [sq_nonneg (x - y)]
    rw [c1, c2]
    refine ⟨mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (mul_nonneg x0 y0) sq _) f0.le, fun hr hne => ?_⟩
    have hxy : x ≠ y := fun h => hne (mul_left_cancel₀ (hC r).weight_pos.ne' h)
    have sq' : x * y < ((x + y) / 2) ^ 2 := by nlinarith [sq_pos_of_ne_zero (sub_ne_zero.2 hxy)]
    exact mul_lt_mul_of_pos_left (pow_lt_pow_left₀ sq' (mul_nonneg x0 y0) hr) f0
  have pL := best_pos hC hL
  have pL' := best_pos hC hL'
  have posr : ∀ {N}, IsMean N → 0 < panelLik C N → ∀ r, 0 < (C r).chance N := fun hN h r =>
    lt_of_le_of_ne (chance_nonneg' (hC r) hN) fun h0 => h.ne' (Finset.prod_eq_zero (Finset.mem_univ r) h0.symm)
  have all : panelLik C L * panelLik C L' ≤ panelLik C M ^ 2 := by
    rw [panelLik, panelLik, panelLik, ← Finset.prod_mul_distrib, ← Finset.prod_pow]
    exact Finset.prod_le_prod₀ (fun r _ => (mul_pos (posr hL.1 pL r) (posr hL'.1 pL' r)).le) fun r _ => (row r).1
  have mn : 0 ≤ panelLik C M := Finset.prod_nonneg fun r _ => chance_nonneg' (hC r) hM
  have top : panelLik C M ≤ panelLik C L := hL.2 _ hM
  have low : panelLik C L ≤ panelLik C M := by
    rw [← e] at all; exact le_of_sq_le_sq (by nlinarith) mn
  refine ⟨⟨hM, fun N hN => (hL.2 N hN).trans low⟩, fun r hr => ?_⟩
  by_contra hne
  have : panelLik C L * panelLik C L' < panelLik C M ^ 2 := by
    rw [panelLik, panelLik, panelLik, ← Finset.prod_mul_distrib, ← Finset.prod_pow]
    exact Finset.prod_lt_prod₀ (fun r _ => mul_pos (posr hL.1 pL r) (posr hL'.1 pL' r)) (fun r _ => (row r).1) ⟨r, Finset.mem_univ r, (row r).2 hr hne⟩
  rw [← e] at this
  nlinarith

/-- The two relations of the page: the ends of a row with events, and times at which `M` is the same. -/
def Tied (C : ρ → Count) (M : ℝ → ℝ) (s t : ℝ) : Prop := (s ∈ allTimes C ∧ t ∈ allTimes C) ∧
  (M s = M t ∨ ∃ r, (C r).events ≠ 0 ∧ ((s = (C r).since ∧ t = (C r).upto) ∨ (s = (C r).upto ∧ t = (C r).since)))

/-- All times joined to `t` by the two relations. -/
def joined (C : ρ → Count) (M : ℝ → ℝ) (t : ℝ) : Set ℝ := {s | Relation.ReflTransGen (Tied C M) t s}

lemma joined_mem {t s : ℝ} (ht : t ∈ allTimes C) (hs : s ∈ joined C M t) : s ∈ allTimes C := by
  rcases Relation.ReflTransGen.cases_tail hs with h | ⟨u, -, h⟩
  · rw [h]; exact ht
  · exact h.1.2

/-- A change `h` of a best `M` on a set `A` of joined times that is small, and that keeps the order there. -/
lemma change (hC : ∀ r, (C r).Legal) (hM : PanelBest C M) {t : ℝ} (h0 : (0 : ℝ) ∉ joined C M t) (h : ℝ → ℝ) (hh : ∀ s ∉ joined C M t, h s = 0)
    (hm : ∀ s ∈ joined C M t, ∀ u ∈ joined C M t, M s ≤ M u → M s + h s ≤ M u + h u)
    (small : ∀ s ∈ joined C M t, ∀ u ∈ allTimes C, u ∉ joined C M t → |h s| < |M s - M u|) :
    ∃ N, IsMean N ∧ ∀ s ∈ allTimes C, N s = M s + h s := by
  have mono : ∀ s ∈ allTimes C, ∀ u ∈ allTimes C, s ≤ u → M s ≤ M u := fun s hs u hu hsu =>
    hM.1.mono (allTimes_nonneg hC hs) (allTimes_nonneg hC hu) hsu
  refine exists_mean (T := allTimes C) (f := fun s => M s + h s) (Finset.mem_insert_self _ _) (fun s hs u hu hsu => ?_) (by simp [hM.1.zero, hh 0 h0])
  have hle := mono s hs u hu hsu
  by_cases h1 : s ∈ joined C M t <;> by_cases h2 : u ∈ joined C M t
  · exact hm s h1 u h2 hle
  · have := small s h1 u hu h2
    rw [abs_of_nonpos (by linarith : M s - M u ≤ 0)] at this
    dsimp only; rw [hh u h2]; linarith [le_abs_self (h s)]
  · have := small u h2 s hs h1
    rw [abs_of_nonneg (by linarith : 0 ≤ M u - M s)] at this
    dsimp only; rw [hh s h1]; linarith [neg_abs_le (h u)]
  · dsimp only; rw [hh s h1, hh u h2]; linarith

/-- There is room about a joined set. -/
lemma room {t : ℝ} (ht : t ∈ allTimes C) : ∃ d > 0, ∀ s ∈ joined C M t, ∀ u ∈ allTimes C, u ∉ joined C M t → d ≤ |M s - M u| := by
  classical
  let P := ((allTimes C) ×ˢ (allTimes C)).filter fun q => q.1 ∈ joined C M t ∧ q.2 ∉ joined C M t
  have pos : ∀ q ∈ P, 0 < |M q.1 - M q.2| := fun q hq => by
    obtain ⟨h1, h2, h3⟩ := Finset.mem_filter.1 hq
    obtain ⟨h4, h5⟩ := Finset.mem_product.1 h1
    refine abs_pos.2 (sub_ne_zero.2 fun he => h3 ?_)
    exact Relation.ReflTransGen.tail h2 ⟨⟨h4, h5⟩, .inl he⟩
  rcases P.eq_empty_or_nonempty with h | h
  · refine ⟨1, one_pos, fun s hs u hu hn => ?_⟩
    have : (s, u) ∈ P := Finset.mem_filter.2 ⟨Finset.mem_product.2 ⟨joined_mem ht hs, hu⟩, hs, hn⟩
    rw [h] at this; exact absurd this (Finset.notMem_empty _)
  · obtain ⟨q, hq, hmin⟩ := P.exists_min_image (fun q => |M q.1 - M q.2|) h
    exact ⟨_, pos q hq, fun s hs u hu hn => hmin (s, u) (Finset.mem_filter.2 ⟨Finset.mem_product.2 ⟨joined_mem ht hs, hu⟩, hs, hn⟩)⟩

/-- The heart of the page's proof: if 0 is not joined to `t`, no weight ends its rows at a joined time, and no row with events has an
end there. -/
lemma nothing_there (hC : ∀ r, (C r).Legal) (hF : Follows C) (hM : PanelBest C M) {t : ℝ} (ht : t ∈ allTimes C) (h0 : (0 : ℝ) ∉ joined C M t) :
    (∀ s ∈ joined C M t, lastWeight C s = 0) ∧ ∀ r, (C r).events ≠ 0 → (C r).since ∉ joined C M t := by
  classical
  set A := joined C M t with hA
  obtain ⟨d, hd, hroom⟩ := room (M := M) ht
  have ends : ∀ r, (C r).events ≠ 0 → ((C r).since ∈ A ↔ (C r).upto ∈ A) := fun r hr => by
    have m1 : (C r).since ∈ allTimes C := Finset.mem_insert_of_mem (since_mem r)
    have m2 : (C r).upto ∈ allTimes C := Finset.mem_insert_of_mem (upto_mem r)
    exact ⟨fun h => h.tail ⟨⟨m1, m2⟩, .inr ⟨r, hr, .inl ⟨rfl, rfl⟩⟩⟩, fun h => h.tail ⟨⟨m2, m1⟩, .inr ⟨r, hr, .inr ⟨rfl, rfl⟩⟩⟩⟩
  have riseN : ∀ {N h : ℝ → ℝ}, (∀ s ∈ allTimes C, N s = M s + h s) → ∀ r, (C r).rise N = (C r).rise M + (h (C r).upto - h (C r).since) := fun hN r => by
    rw [Count.rise, Count.rise, hN _ (Finset.mem_insert_of_mem (upto_mem r)), hN _ (Finset.mem_insert_of_mem (since_mem r))]; ring
  have expected : ∀ {N h : ℝ → ℝ}, (∀ s ∈ allTimes C, N s = M s + h s) →
      ∑ r, (C r).weight * (C r).rise N = ∑ r, (C r).weight * (C r).rise M + ∑ s ∈ allTimes C, lastWeight C s * h s := fun hN => by
    rw [sum_weight_rise, sum_weight_rise, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun s hs => by rw [hN s hs]; ring
  have inA : ∀ s ∈ A, s ∈ allTimes C := fun s hs => joined_mem ht hs
  have posA : ∀ s ∈ A, 0 < s := fun s hs => lt_of_le_of_ne (allTimes_nonneg hC (inA s hs)) fun h => h0 (h ▸ hs)
  -- the whole set moved by `e`
  have moved : ∀ e : ℝ, |e| < d → 0 ≤ e * ∑ s ∈ allTimes C, (if s ∈ A then lastWeight C s else 0) := fun e he => by
    obtain ⟨N, hN, hNM⟩ := change hC hM h0 (fun s => if s ∈ A then e else 0) (fun s hs => ite_eq_right hs)
      (fun s hs u hu h => by rw [ite_eq_left hs, ite_eq_left hu]; linarith)
      fun s hs u hu hn => by rw [ite_eq_left hs]; exact he.trans_le (hroom s hs u hu hn)
    have hle := hM.2 N hN
    rw [panelLik_eq, panelLik_eq, expected hNM] at hle
    have same : ∏ r, ((C r).weight * (C r).rise N) ^ (C r).events / (C r).events.factorial = ∏ r, ((C r).weight * (C r).rise M) ^ (C r).events / (C r).events.factorial :=
      Finset.prod_congr rfl fun r _ => by
        by_cases hr : (C r).events = 0
        · rw [hr, pow_zero, pow_zero]
        · rw [riseN hNM]
          have := ends r hr
          by_cases h1 : (C r).since ∈ A
          · rw [ite_eq_left h1, ite_eq_left (this.1 h1), sub_self, add_zero]
          · rw [ite_eq_right h1, ite_eq_right fun h2 => h1 (this.2 h2), sub_self, add_zero]
    rw [same] at hle
    have pp : 0 < ∏ r, ((C r).weight * (C r).rise M) ^ (C r).events / (C r).events.factorial := by
      have := best_pos hC hM; rw [panelLik_eq] at this; exact pos_of_mul_pos_right this (Real.exp_pos _).le
    have := Real.exp_le_exp.1 (le_of_mul_le_mul_right hle pp)
    have e2 : ∑ s ∈ allTimes C, lastWeight C s * (if s ∈ A then e else 0) = e * ∑ s ∈ allTimes C, (if s ∈ A then lastWeight C s else 0) := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun s _ => by split_ifs <;> ring
    rw [e2] at this; linarith
  have zero : ∑ s ∈ allTimes C, (if s ∈ A then lastWeight C s else 0) = 0 := by
    have h1 := moved (d / 2) (by rw [abs_of_pos (half_pos hd)]; linarith)
    have h2 := moved (-(d / 2)) (by rw [abs_neg, abs_of_pos (half_pos hd)]; linarith)
    exact le_antisymm (by nlinarith) (by nlinarith)
  have none : ∀ s ∈ A, lastWeight C s = 0 := fun s hs => by
    have nn : ∀ s ∈ allTimes C, 0 ≤ if s ∈ A then lastWeight C s else 0 := fun s _ => by
      split_ifs with h; exacts [hF s (posA s h), le_rfl]
    have := (Finset.sum_eq_zero_iff_of_nonneg nn).1 zero s (inA s hs)
    rwa [ite_eq_left hs] at this
  refine ⟨none, fun r hr hrA => ?_⟩
  -- the values over the set stretched away from the lowest
  have hne : (Finset.univ.filter fun _ : ρ => True).Nonempty := ⟨r, by simp⟩
  obtain ⟨m, hmA, hmin⟩ := ((allTimes C).filter (· ∈ A)).exists_min_image M ⟨(C r).since, Finset.mem_filter.2 ⟨inA _ hrA, hrA⟩⟩
  obtain ⟨w, hwA, hmax⟩ := ((allTimes C).filter (· ∈ A)).exists_max_image M ⟨(C r).since, Finset.mem_filter.2 ⟨inA _ hrA, hrA⟩⟩
  have lo : ∀ s ∈ A, M m ≤ M s := fun s hs => hmin s (Finset.mem_filter.2 ⟨inA s hs, hs⟩)
  have hi : ∀ s ∈ A, M s ≤ M w := fun s hs => hmax s (Finset.mem_filter.2 ⟨inA s hs, hs⟩)
  set g := M w - M m with hg
  have g0 : 0 ≤ g := sub_nonneg.2 (lo w (Finset.mem_filter.1 hwA).2)
  set e := d / (2 * (g + 1)) with he
  have e0 : 0 < e := by positivity
  have eg : e * g < d := by
    have : e * (g + 1) = d / 2 := by rw [he]; field_simp
    nlinarith
  obtain ⟨N, hN, hNM⟩ := change hC hM h0 (fun s => if s ∈ A then e * (M s - M m) else 0) (fun s hs => ite_eq_right hs)
    (fun s hs u hu h => by rw [ite_eq_left hs, ite_eq_left hu]; nlinarith)
    fun s hs u hu hn => by
      rw [ite_eq_left hs, abs_of_nonneg (mul_nonneg e0.le (sub_nonneg.2 (lo s hs)))]
      exact ((mul_le_mul_of_nonneg_left (by linarith [hi s hs]) e0.le).trans_lt eg).trans_le (hroom s hs u hu hn)
  have hle := hM.2 N hN
  have zero2 : ∑ s ∈ allTimes C, lastWeight C s * (if s ∈ A then e * (M s - M m) else 0) = 0 := Finset.sum_eq_zero fun s _ => by
    split_ifs with h
    · rw [none s h, zero_mul]
    · rw [mul_zero]
  rw [panelLik_eq, panelLik_eq, expected hNM, zero2, add_zero] at hle
  refine absurd (le_of_mul_le_mul_left hle (Real.exp_pos _)) (not_le.2 ?_)
  -- every rise with events is as large, and that of `r` larger
  have fac : ∀ r, (0 : ℝ) < (C r).events.factorial := fun r => Nat.cast_pos.2 (Nat.factorial_pos _)
  have rises : ∀ q, (C q).events ≠ 0 → (C q).rise M ≤ (C q).rise N ∧ ((C q).since ∈ A → (C q).rise M < (C q).rise N) := fun q hq => by
    have hp := best_rise hC hM hq
    rw [riseN hNM]
    by_cases h1 : (C q).since ∈ A
    · rw [ite_eq_left h1, ite_eq_left ((ends q hq).1 h1)]
      have : 0 < e * (C q).rise M := mul_pos e0 hp
      have e3 : e * (M (C q).upto - M m) - e * (M (C q).since - M m) = e * (C q).rise M := by rw [Count.rise]; ring
      rw [e3]; exact ⟨by linarith, fun _ => by linarith⟩
    · rw [ite_eq_right h1, ite_eq_right fun h2 => h1 ((ends q hq).2 h2), sub_self, add_zero]
      exact ⟨le_rfl, fun h => absurd h h1⟩
  have nonneg : ∀ q, 0 ≤ (C q).weight * (C q).rise M := fun q => mul_nonneg (hC q).weight_pos.le (rise_nonneg (hC q) hM.1)
  refine Finset.prod_lt_prod₀ (fun q _ => div_pos ?_ (fac q)) (fun q _ => div_le_div_of_nonneg_right ?_ (fac q).le) ⟨r, Finset.mem_univ r, div_lt_div_of_pos_right ?_ (fac r)⟩
  · by_cases hq : (C q).events = 0
    · rw [hq, pow_zero]; exact one_pos
    · exact pow_pos (mul_pos (hC q).weight_pos (best_rise hC hM hq)) _
  · by_cases hq : (C q).events = 0
    · rw [hq, pow_zero, pow_zero]
    · exact pow_le_pow_left₀ (nonneg q) (mul_le_mul_of_nonneg_left (rises q hq).1 (hC q).weight_pos.le) _
  · exact pow_lt_pow_left₀ (mul_lt_mul_of_pos_left ((rises r hr).2 hrA) (hC r).weight_pos) (nonneg r) hr

/-- **Theorem 20** of nonparametric.rst, for any rows that follow each other. Two best mean functions are the same at both ends of each
row with events (the page's ends of the runs `C_r`, and the inspections just before them), and at every time after 0 at which more
weight ends than starts. -/
theorem panel_best_only (hC : ∀ r, (C r).Legal) (hF : Follows C) (hL : PanelBest C L) (hL' : PanelBest C L') :
    (∀ r, (C r).events ≠ 0 → L (C r).since = L' (C r).since ∧ L (C r).upto = L' (C r).upto) ∧
      ∀ t, 0 < t → 0 < lastWeight C t → L t = L' t := by
  classical
  obtain ⟨hM, hr⟩ := halfway hC hL hL'
  set M : ℝ → ℝ := fun x => (L x + L' x) / 2 with hMdef
  -- the difference is the same at joined times
  have mono : ∀ {N}, IsMean N → ∀ s ∈ allTimes C, ∀ u ∈ allTimes C, s ≤ u → N s ≤ N u := fun hN s hs u hu hsu =>
    hN.mono (allTimes_nonneg hC hs) (allTimes_nonneg hC hu) hsu
  have tied : ∀ s u, Tied C M s u → L s - L' s = L u - L' u := by
    rintro s u ⟨⟨hs, hu⟩, h | ⟨r, hr0, ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩⟩⟩
    · simp only [hMdef] at h
      rcases le_total s u with hsu | hsu
      · have := mono hL.1 s hs u hu hsu; have := mono hL'.1 s hs u hu hsu; linarith
      · have := mono hL.1 u hu s hs hsu; have := mono hL'.1 u hu s hs hsu; linarith
    · have := hr r hr0; simp only [Count.rise] at this; linarith
    · have := hr r hr0; simp only [Count.rise] at this; linarith
  have joinedSame : ∀ t s, s ∈ joined C M t → L t - L' t = L s - L' s := fun t s h => by
    induction h with
    | refl => rfl
    | tail _ h ih => exact ih.trans (tied _ _ h)
  -- where the two differ 0 is not joined
  have notZero : ∀ t, L t ≠ L' t → (0 : ℝ) ∉ joined C M t := fun t hne h => by
    have := joinedSame t 0 h
    rw [hL.1.zero, hL'.1.zero, sub_self] at this; exact hne (sub_eq_zero.1 this)
  have since : ∀ r, (C r).events ≠ 0 → L (C r).since = L' (C r).since := fun r hr0 => by
    by_contra hne
    exact (nothing_there hC hF hM (Finset.mem_insert_of_mem (since_mem r)) (notZero _ hne)).2 r hr0 Relation.ReflTransGen.refl
  refine ⟨fun r hr0 => ⟨since r hr0, ?_⟩, fun t ht hw => ?_⟩
  · have := hr r hr0; simp only [Count.rise] at this; linarith [since r hr0]
  · by_contra hne
    have hT : t ∈ allTimes C := by
      by_contra hno
      have : lastWeight C t = 0 := Finset.sum_eq_zero fun r _ => by
        have h1 : (C r).upto ≠ t := by rintro rfl; exact hno (Finset.mem_insert_of_mem (upto_mem r))
        have h2 : (C r).since ≠ t := by rintro rfl; exact hno (Finset.mem_insert_of_mem (since_mem r))
        rw [ite_eq_right h1, ite_eq_right h2, sub_zero]
      exact hw.ne' this
    exact hw.ne' ((nothing_there hC hF hM hT (notZero t hne)).1 t Relation.ReflTransGen.refl)

/-- The last words of **Theorem 18**: with no events a best mean function is 0 at every time after which more weight ends than starts,
and so at every time before it. -/
theorem panel_zero_only (hC : ∀ r, (C r).Legal) (hF : Follows C) (h : ∀ r, (C r).events = 0) (hL : PanelBest C L) {t : ℝ} (ht : 0 < t)
    (hw : 0 < lastWeight C t) {s : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) : L s = 0 := by
  have h1 := (panel_best_only hC hF hL (zero_panelBest hC h)).2 t ht hw
  have h2 := hL.1.mono (mem_Ici.2 hs) (mem_Ici.2 ht.le) hst
  have h3 := hL.1.mono (mem_Ici.2 le_rfl) (mem_Ici.2 hs) hs
  rw [hL.1.zero] at h3; exact le_antisymm (h2.trans h1.le) h3

/-! ## Units with their inspections -/

/-- Units, each with a weight, its own times of inspection after the start at 0, and the events counted between them. -/
structure Panel (υ : Type*) where
  many : υ → ℕ
  time : (i : υ) → Fin (many i + 1) → ℝ
  events : (i : υ) → Fin (many i) → ℕ
  weight : υ → ℝ

structure Panel.Legal {υ : Type*} (P : Panel υ) : Prop where
  start : ∀ i, P.time i 0 = 0
  later : ∀ i, StrictMono (P.time i)
  weight_pos : ∀ i, 0 < P.weight i

variable {υ : Type*} [Fintype υ] {P : Panel υ}

/-- The rows of the likelihood (`how="MLE"`): the events between each two inspections that follow one another. -/
def mleRows (P : Panel υ) : (Σ i, Fin (P.many i)) → Count := fun r => ⟨P.time r.1 r.2.castSucc, P.time r.1 r.2.succ, P.events r.1 r.2, P.weight r.1⟩

/-- The rows of the pseudo-likelihood (`how="pseudo"`): all events until each inspection. -/
def pseudoRows (P : Panel υ) : (Σ i, Fin (P.many i)) → Count := fun r => ⟨0, P.time r.1 r.2.succ, ∑ j with j ≤ r.2, P.events r.1 j, P.weight r.1⟩

lemma Panel.Legal.time_nonneg (h : P.Legal) (i : υ) (k : Fin (P.many i + 1)) : 0 ≤ P.time i k := by
  rw [← h.start i]; exact (h.later i).monotone (Fin.zero_le _)

lemma mleRows_legal (h : P.Legal) (r : Σ i, Fin (P.many i)) : (mleRows P r).Legal :=
  ⟨h.time_nonneg _ _, h.later _ Fin.castSucc_lt_succ, h.weight_pos _⟩

lemma pseudoRows_legal (h : P.Legal) (r : Σ i, Fin (P.many i)) : (pseudoRows P r).Legal :=
  ⟨le_rfl, by show 0 < P.time r.1 r.2.succ; rw [← h.start r.1]; exact h.later _ (Fin.succ_pos _), h.weight_pos _⟩

open Classical in
/-- After time 0 the weight that ends at `t` is that of the units whose last inspection is there. -/
lemma lastWeight_mle (h : P.Legal) {t : ℝ} (ht : 0 < t) : lastWeight (mleRows P) t = ∑ i, if P.time i (Fin.last _) = t then P.weight i else 0 := by
  rw [lastWeight, Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun i _ => ?_
  have tel : ∀ (m : ℕ) (f : Fin (m + 1) → ℝ), ∑ k : Fin m, (f k.succ - f k.castSucc) = f (Fin.last m) - f 0 := fun m f => by
    induction m with
    | zero => simp
    | succ m ih =>
      rw [Fin.sum_univ_castSucc]
      have := ih fun k => f k.castSucc
      simp only [Fin.succ_castSucc, Fin.succ_last] at this ⊢
      rw [this]; simp
  have := tel (P.many i) fun k => if P.time i k = t then P.weight i else 0
  have e : (if P.time i 0 = t then P.weight i else 0) = 0 := ite_eq_right (by rw [h.start]; exact ht.ne)
  rw [e, sub_zero] at this
  simp only [mleRows]; convert this <;> split_ifs with h1 <;> simp [h1]

open Classical in
lemma lastWeight_pseudo {t : ℝ} (ht : 0 < t) : lastWeight (pseudoRows P) t = ∑ r : Σ i, Fin (P.many i), if P.time r.1 r.2.succ = t then P.weight r.1 else 0 := by
  refine Finset.sum_congr rfl fun r _ => ?_
  have e : (if (pseudoRows P r).since = t then (pseudoRows P r).weight else 0) = 0 := ite_eq_right ht.ne
  rw [e, sub_zero]; simp only [pseudoRows]; congr!

lemma mleRows_follows (h : P.Legal) : Follows (mleRows P) := fun t ht => by
  classical
  rw [lastWeight_mle h ht]; exact Finset.sum_nonneg fun i _ => by split_ifs; exacts [(h.weight_pos i).le, le_rfl]

lemma pseudoRows_follows (h : P.Legal) : Follows (pseudoRows P) := fun t ht => by
  classical
  rw [lastWeight_pseudo ht]; exact Finset.sum_nonneg fun r _ => by split_ifs; exacts [(h.weight_pos r.1).le, le_rfl]

/-- **Theorem 20** of nonparametric.rst for the likelihood (`how="MLE"`): two best mean functions are the same at each unit's last
inspection, and at the two inspections about each count that is not 0. -/
theorem mle_best_only (h : P.Legal) (hL : PanelBest (mleRows P) L) (hL' : PanelBest (mleRows P) L') :
    (∀ i, L (P.time i (Fin.last _)) = L' (P.time i (Fin.last _))) ∧
      ∀ i k, P.events i k ≠ 0 → L (P.time i k.castSucc) = L' (P.time i k.castSucc) ∧ L (P.time i k.succ) = L' (P.time i k.succ) := by
  classical
  obtain ⟨h1, h2⟩ := panel_best_only (mleRows_legal h) (mleRows_follows h) hL hL'
  refine ⟨fun i => ?_, fun i k hk => h1 ⟨i, k⟩ hk⟩
  rcases (h.time_nonneg i (Fin.last _)).eq_or_lt with h0 | h0
  · rw [← h0, hL.1.zero, hL'.1.zero]
  · refine h2 _ h0 ?_
    rw [lastWeight_mle h h0]
    exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(h.weight_pos j).le, le_rfl]) ⟨i, Finset.mem_univ i, by rw [ite_eq_left rfl]; exact h.weight_pos i⟩

/-- **Theorem 20** for the pseudo-likelihood (`how="pseudo"`): two best mean functions are the same at every inspection. -/
theorem pseudo_best_only (h : P.Legal) (hL : PanelBest (pseudoRows P) L) (hL' : PanelBest (pseudoRows P) L') (i : υ) (k : Fin (P.many i + 1)) :
    L (P.time i k) = L' (P.time i k) := by
  classical
  refine Fin.cases ?_ (fun k => ?_) k
  · rw [h.start, hL.1.zero, hL'.1.zero]
  · have h0 : 0 < P.time i k.succ := by rw [← h.start i]; exact h.later _ (Fin.succ_pos _)
    refine (panel_best_only (pseudoRows_legal h) (pseudoRows_follows h) hL hL').2 _ h0 ?_
    rw [lastWeight_pseudo h0]
    exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(h.weight_pos j.1).le, le_rfl])
      ⟨⟨i, k⟩, Finset.mem_univ _, by rw [ite_eq_left rfl]; exact h.weight_pos i⟩

/-- **Theorem 18**, "With no events it is 0": then every best mean function, of either likelihood, is 0 until each unit's last
inspection. -/
theorem no_events_zero (h : P.Legal) (h0 : ∀ i k, P.events i k = 0) (hL : PanelBest (mleRows P) L ∨ PanelBest (pseudoRows P) L) (i : υ) {s : ℝ}
    (hs : 0 ≤ s) (hsi : s ≤ P.time i (Fin.last _)) : L s = 0 := by
  classical
  have zero : ∀ {M : ℝ → ℝ}, IsMean M → ¬ 0 < P.time i (Fin.last _) → M s = 0 := fun hM hn => by
    have : s = 0 := le_antisymm (hsi.trans (not_lt.1 hn)) hs
    rw [this, hM.zero]
  rcases hL with hL | hL
  · by_cases hp : 0 < P.time i (Fin.last _)
    · refine panel_zero_only (mleRows_legal h) (mleRows_follows h) (fun r => h0 _ _) hL hp ?_ hs hsi
      rw [lastWeight_mle h hp]
      exact Finset.sum_pos' (fun j _ => by split_ifs; exacts [(h.weight_pos j).le, le_rfl]) ⟨i, Finset.mem_univ i, by rw [ite_eq_left rfl]; exact h.weight_pos i⟩
    · exact zero hL.1 hp
  · by_cases hp : 0 < P.time i (Fin.last _)
    · have b0 := zero_panelBest (pseudoRows_legal h) fun r => by simp [pseudoRows, h0]
      have h1 := pseudo_best_only h hL b0 i (Fin.last _)
      have h2 := hL.1.mono (mem_Ici.2 hs) (mem_Ici.2 hp.le) hsi
      have h3 := hL.1.mono (mem_Ici.2 le_rfl) (mem_Ici.2 hs) hs
      rw [hL.1.zero] at h3; exact le_antisymm (h2.trans h1.le) h3
    · exact zero hL.1 hp

#print axioms panel_best_only
#print axioms mle_best_only
#print axioms pseudo_best_only
#print axioms no_events_zero

end Surpyval.NonparametricPanelOnly
