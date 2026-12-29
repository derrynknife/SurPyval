import SurpyvalProofs.CountsWindows

/-!
# When there is a best NegativeBinomial in windows

Theorems 16 and 17 of `docs/proofs/counts.rst`: rows with windows of any kind.
-/

open Real Set Filter Topology

namespace Surpyval.CountsWindowNegBin

open CountsDefinitions CountsLaws CountsMembers CountsEdges CountsNegBinExists CountsWindows CountsOneNumber CountsPoisson

/-! ## The likelihood, from the chances of the rows -/

/-- The likelihood when row `r` has the chance `σ r` in its window. -/
noncomputable def likOf (rows : List Row) (σ : Row → ℝ) : ℝ := (rows.map fun r => σ r ^ r.n).prod

lemma lik_eq_likOf (rows : List Row) (f : ℕ → ℝ) : lik rows f = likOf rows fun r => r.share f := rfl

variable {rows : List Row}

lemma likOf_congr {σ τ : Row → ℝ} (h : ∀ r ∈ rows, σ r = τ r) : likOf rows σ = likOf rows τ := by
  unfold likOf; rw [List.map_congr_left fun r hr => by rw [h r hr]]

lemma likOf_nonneg {σ : Row → ℝ} (h : ∀ r ∈ rows, 0 ≤ σ r) : 0 ≤ likOf rows σ := List.prod_nonneg fun x hx => by
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hx; exact rpow_nonneg (h r hr) _

lemma likOf_zero (hr : ∀ r ∈ rows, r.Legal) {σ : Row → ℝ} {r : Row} (m : r ∈ rows) (h : σ r = 0) : likOf rows σ = 0 :=
  prod_zero_of_mem m (by rw [h]; exact zero_rpow (hr r m).weight.ne')

lemma likOf_tendsto {X : Type*} {l : Filter X} (hr : ∀ r ∈ rows, r.Legal) {G : X → Row → ℝ} {σ : Row → ℝ} (h : ∀ r ∈ rows, Tendsto (fun x => G x r) l (𝓝 (σ r))) : Tendsto (fun x => likOf rows (G x)) l (𝓝 (likOf rows σ)) := by
  unfold likOf
  induction rows with
  | nil => simpa using tendsto_const_nhds
  | cons r rows ih =>
    simp only [List.map_cons, List.prod_cons]
    exact ((h r List.mem_cons_self).rpow_const (Or.inr (hr r List.mem_cons_self).weight.le)).mul (ih (fun s hs => hr s (List.mem_cons_of_mem _ hs)) fun s hs => h s (List.mem_cons_of_mem _ hs))

lemma prod_le_one_of {l : List ℝ} (h0 : ∀ x ∈ l, 0 ≤ x) (h1 : ∀ x ∈ l, x ≤ 1) : l.prod ≤ 1 := by
  induction l with
  | nil => simp
  | cons x l ih =>
    rw [List.prod_cons]
    exact (mul_le_of_le_one_right (h0 x List.mem_cons_self) (ih (fun y hy => h0 y (List.mem_cons_of_mem _ hy)) fun y hy => h1 y (List.mem_cons_of_mem _ hy))).trans (h1 x List.mem_cons_self)

/-- One row with a chance that goes to 0 is enough. -/
lemma likOf_to_zero {X : Type*} {l : Filter X} (hr : ∀ r ∈ rows, r.Legal) {G : X → Row → ℝ} (h01 : ∀ᶠ x in l, ∀ r ∈ rows, 0 ≤ G x r ∧ G x r ≤ 1) {r : Row} (m : r ∈ rows) (h : Tendsto (fun x => G x r) l (𝓝 0)) : Tendsto (fun x => likOf rows (G x)) l (𝓝 0) := by
  have up : Tendsto (fun x => G x r ^ r.n) l (𝓝 0) := by
    have := h.rpow_const (p := r.n) (Or.inr (hr r m).weight.le)
    rwa [zero_rpow (hr r m).weight.ne'] at this
  refine squeeze_zero' ?_ ?_ up
  · filter_upwards [h01] with x hx using likOf_nonneg fun r hr => (hx r hr).1
  · filter_upwards [h01] with x hx
    clear h01 up h
    unfold likOf
    induction rows with
    | nil => simp at m
    | cons s rows ih =>
      have h1 : 0 ≤ G x s ^ s.n ∧ G x s ^ s.n ≤ 1 := ⟨rpow_nonneg (hx s List.mem_cons_self).1 _, rpow_le_one (hx s List.mem_cons_self).1 (hx s List.mem_cons_self).2 (hr s List.mem_cons_self).weight.le⟩
      simp only [List.map_cons, List.prod_cons]
      rcases List.mem_cons.mp m with rfl | m
      · have : (rows.map fun r => G x r ^ r.n).prod ≤ 1 := prod_le_one_of (fun y hy => by
          obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hy; exact rpow_nonneg (hx q (List.mem_cons_of_mem _ hq)).1 _) fun y hy => by
          obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hy; exact rpow_le_one (hx q (List.mem_cons_of_mem _ hq)).1 (hx q (List.mem_cons_of_mem _ hq)).2 (hr q (List.mem_cons_of_mem _ hq)).weight.le
        exact mul_le_of_le_one_right h1.1 this
      · have i := ih (fun q hq => hr q (List.mem_cons_of_mem _ hq)) m (fun q hq => hx q (List.mem_cons_of_mem _ hq))
        have h0 : 0 ≤ (rows.map fun r => G x r ^ r.n).prod := likOf_nonneg fun r hr => (hx r (List.mem_cons_of_mem _ hr)).1
        exact (mul_le_of_le_one_left h0 h1.2).trans i

/-- Under a law each row has a chance from 0 to 1, less than 1 as it leaves a number of its window out. -/
lemma share_lt_one {f : ℕ → ℝ} (h : Law f) {r : Row} (hr : r.Legal) : r.share f < 1 := by
  have hd : (r.e : ℕ∞) ≤ r.d := ((Nat.cast_le.mpr hr.start).trans hr.order).trans hr.stop
  rw [Row.share, div_lt_one (h.chance_pos hd)]
  obtain ⟨s, b, e, d, n⟩ := r
  obtain ⟨-, h1, h2, h3, h4⟩ := hr
  simp only at h1 h2 h3 h4 hd ⊢
  have low : ∀ s, chance f s ⊤ = 1 - ∑ y ∈ Finset.range s, f y := fun s => rfl
  induction d using ENat.recTopCoe with
  | top =>
    induction b using ENat.recTopCoe with
    | top =>
      have hes : e < s := h4.resolve_right (lt_irrefl _)
      rw [low, low]
      have := Finset.sum_lt_sum_of_subset (Finset.range_subset_range.mpr hes.le) (Finset.mem_range.mpr hes) (by simp) (h.pos e) fun y _ _ => (h.pos y).le
      linarith
    | coe b =>
      rw [low, chance_coe]
      have hsb : s ≤ b := by exact_mod_cast h2
      have disj : Disjoint (Finset.Icc s b) (Finset.range e) := Finset.disjoint_left.mpr fun y hy hy' => by
        have := (Finset.mem_Icc.mp hy).1; have := Finset.mem_range.mp hy'; omega
      have := h.sum_lt (Finset.Icc s b ∪ Finset.range e)
      rw [Finset.sum_union disj] at this; linarith
  | coe d =>
    induction b using ENat.recTopCoe with
    | top => exact absurd h3 (by simp)
    | coe b =>
      have hsb : s ≤ b := by exact_mod_cast h2
      have hbd : b ≤ d := by exact_mod_cast h3
      rw [chance_coe, chance_coe]
      rcases h4 with h4 | h4
      · exact Finset.sum_lt_sum_of_subset (Finset.Icc_subset_Icc h1 hbd) (Finset.mem_Icc.mpr ⟨le_rfl, by omega⟩ : e ∈ _) (by simp; omega) (h.pos e) fun y _ _ => (h.pos y).le
      · have h4 : b < d := by exact_mod_cast h4
        exact Finset.sum_lt_sum_of_subset (Finset.Icc_subset_Icc h1 hbd) (Finset.mem_Icc.mpr ⟨by omega, le_rfl⟩ : d ∈ _) (by simp; omega) (h.pos d) fun y _ _ => (h.pos y).le

lemma lik_lt_one {f : ℕ → ℝ} (h : Law f) (hr : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) : lik rows f < 1 := by
  unfold lik
  cases rows with
  | nil => exact absurd rfl hne
  | cons r rows =>
    simp only [List.map_cons, List.prod_cons]
    have h1 := h.share_pos (hr r List.mem_cons_self)
    have h2 := rpow_lt_one h1.le (share_lt_one h (hr r List.mem_cons_self)) (hr r List.mem_cons_self).weight
    have h3 : (rows.map fun r => r.share f ^ r.n).prod ≤ 1 := prod_le_one_of (fun y hy => by
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hy; exact rpow_nonneg (h.share_pos (hr q (List.mem_cons_of_mem _ hq))).le _) fun y hy => by
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hy; exact rpow_le_one (h.share_pos (hr q (List.mem_cons_of_mem _ hq))).le (share_lt_one h (hr q (List.mem_cons_of_mem _ hq))).le (hr q (List.mem_cons_of_mem _ hq)).weight.le
    have h4 := rpow_nonneg h1.le r.n
    nlinarith

/-! ## Theorem 16 -/

/-- The member with the page's `a` and `q`. -/
noncomputable def memberOf (a q : ℝ) : ℝ × ℝ := (a / q, 1 - q)

lemma memberOf_mem {a q : ℝ} (ha : 0 < a) (hq : 0 < q) (hq1 : q < 1) : memberOf a q ∈ NegSet := ⟨div_pos ha hq, by simp only [memberOf]; linarith, by simp only [memberOf]; linarith⟩

lemma memberOf_share {a q : ℝ} (ha : 0 < a) (hq : 0 < q) (hq1 : q < 1) {r : Row} (hr : r.Legal) : r.share (negBin (memberOf a q).1 (memberOf a q).2) = winShare a q r := by
  obtain ⟨h1, h2, h3⟩ := memberOf_mem ha hq hq1
  rw [member_share (negBin_law h1 h2 h3) hr]
  simp only [memberOf]
  rw [sub_sub_cancel, div_mul_cancel₀ _ hq.ne']

lemma memberOf_lik {a q : ℝ} (ha : 0 < a) (hq : 0 < q) (hq1 : q < 1) (hr : ∀ r ∈ rows, r.Legal) : lik rows (negBin (memberOf a q).1 (memberOf a q).2) = likOf rows (winShare a q) :=
  likOf_congr fun r m => memberOf_share ha hq hq1 (hr r m)

/-- `1 / (n + 2)`. -/
noncomputable def tiny (n : ℕ) : ℝ := 1 / ((n : ℝ) + 2)

lemma tiny_mem (n : ℕ) : 0 < tiny n ∧ tiny n < 1 := ⟨by unfold tiny; positivity, by unfold tiny; rw [div_lt_one (by positivity)]; have : (0 : ℝ) ≤ n := Nat.cast_nonneg n; linarith⟩

lemma tiny_tendsto : Tendsto tiny atTop (𝓝 0) := by
  have : Tendsto (fun n : ℕ => (n : ℝ) + 2) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
  exact tendsto_const_nhds.div_atTop this

lemma wm_zero_zero {e y : ℕ} (h : e < y) : wm 0 0 e y = 0 := Finset.prod_eq_zero (Finset.left_mem_Ico.mpr h) (by simp)

lemma mass_zero_zero {e s : ℕ} (h : e < s) (b : ℕ∞) : mass 0 0 e s b = 0 := by
  induction b using ENat.recTopCoe with
  | top => rw [mass_top]; simp only [wm_zero_zero (h.trans_le (Nat.le_add_right s _)), tsum_zero]
  | coe b => exact Finset.sum_eq_zero fun y hy => wm_zero_zero (h.trans_le (Finset.mem_Icc.mp hy).1)

/-- All of the mass at the entry: a row that starts there is certain. -/
lemma winShare_zero {r : Row} (hr : r.Legal) (h : r.s = r.e) : winShare 0 0 r = 1 := by
  have one : ∀ b : ℕ∞, (r.e : ℕ∞) ≤ b → mass 0 0 r.e r.e b = 1 := fun b hb => by
    induction b using ENat.recTopCoe with
    | top =>
      have : (fun y => wm 0 0 r.e (r.e + y)) = fun y => if y = 0 then 1 else 0 := by
        funext y; split_ifs with hy
        · subst hy; exact wm_self _ _ _
        · exact wm_zero_zero (by omega)
      rw [mass_top, this, tsum_ite_eq]
    | coe b =>
      have hb : r.e ≤ b := by exact_mod_cast hb
      rw [mass_coe, Finset.sum_eq_single_of_mem r.e (Finset.left_mem_Icc.mpr hb) fun y hy hne => wm_zero_zero (lt_of_le_of_ne (Finset.mem_Icc.mp hy).1 (Ne.symm hne)), wm_self]
  unfold winShare
  have h1 := hr.order
  rw [h] at h1 ⊢
  rw [one _ h1, one _ (h1.trans hr.stop), div_one]

/-- **Theorem 16** of counts.rst. If every row starts at the first number of its window, or every row ends at the last one of its window (or neither has an end), there is no best NegativeBinomial. -/
theorem negBin_window_none (hr : ∀ r ∈ rows, r.Legal) (hne : rows ≠ []) (h : (∀ r ∈ rows, r.s = r.e) ∨ ∀ r ∈ rows, r.b = r.d) : ¬∃ x, Highest (fun x : ℝ × ℝ => lik rows (negBin x.1 x.2)) NegSet x := by
  have below : ∀ x ∈ NegSet, lik rows (negBin x.1 x.2) < 1 := fun x hx => lik_lt_one (negBin_law hx.1 hx.2.1 hx.2.2) hr hne
  rcases h with h | h
  · refine none_of_limit (k := atTop) (F := fun n : ℕ => memberOf (tiny n) (tiny n)) below (Eventually.of_forall fun n => memberOf_mem (tiny_mem n).1 (tiny_mem n).1 (tiny_mem n).2) ?_
    have t := likOf_tendsto hr (G := fun n => winShare (tiny n) (tiny n)) (σ := winShare 0 0) fun r m => winShare_tendsto tiny_tendsto tiny_tendsto (Eventually.of_forall fun n => (tiny_mem n).1.le) (Eventually.of_forall fun n => (tiny_mem n).1.le) le_rfl le_rfl zero_lt_one (hr r m)
    have e : likOf rows (winShare 0 0) = 1 := prod_ones fun r m => by rw [winShare_zero (hr r m) (h r m), one_rpow]
    rw [e] at t
    exact t.congr fun n => (memberOf_lik (tiny_mem n).1 (tiny_mem n).1 (tiny_mem n).2 hr).symm
  · -- the chance of the numbers before `s` goes to 0
    have hA : Tendsto (fun n : ℕ => (n : ℝ) + 1) atTop atTop := tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
    have hA0 : ∀ n : ℕ, 0 < (n : ℝ) + 1 := fun n => by positivity
    refine none_of_limit (k := atTop) (F := fun n : ℕ => memberOf ((n : ℝ) + 1) (1 / 2)) below (Eventually.of_forall fun n => memberOf_mem (hA0 n) (by norm_num) (by norm_num)) ?_
    have t := likOf_tendsto (l := atTop) hr (G := fun n : ℕ => winShare ((n : ℝ) + 1) (1 / 2)) (σ := fun _ => 1) fun r m => ?_
    · have e : likOf rows (fun _ => 1) = 1 := prod_ones fun r _ => one_rpow _
      rw [e] at t
      exact t.congr fun n => (memberOf_lik (hA0 n) (by norm_num) (by norm_num) hr).symm
    · have hl := hr r m
      have hes : r.e < r.s := hl.tells.resolve_right (by rw [h r m]; exact lt_irrefl _)
      -- the rest of the window as a row
      set rest : Row := ⟨r.e, ((r.s - 1 : ℕ) : ℕ∞), r.e, r.d, 1⟩ with hrest
      have hsd : (r.s : ℕ∞) ≤ r.d := hl.order.trans hl.stop
      have hlt : ((r.s - 1 : ℕ) : ℕ∞) < r.d := lt_of_lt_of_le (by exact_mod_cast (by omega : r.s - 1 < r.s)) hsd
      have legal : rest.Legal := ⟨one_pos, le_rfl, by simp only [hrest]; exact_mod_cast (by omega : r.e ≤ r.s - 1), hlt.le, Or.inr hlt⟩
      have far := winShare_far hA (Q := fun _ : ℕ => 1 / 2) (Eventually.of_forall fun _ => by norm_num) legal hlt
      have := far.const_sub 1
      rw [sub_zero] at this
      refine this.congr fun n => ?_
      -- the two add up to the window
      have hL := negBin_law (memberOf_mem (hA0 n) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)).1 (memberOf_mem (hA0 n) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)).2.1 (memberOf_mem (hA0 n) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)).2.2
      rw [← memberOf_share (hA0 n) (by norm_num) (by norm_num) legal, ← memberOf_share (hA0 n) (by norm_num) (by norm_num) hl]
      generalize negBin (memberOf ((n : ℝ) + 1) (1 / 2)).1 (memberOf ((n : ℝ) + 1) (1 / 2)).2 = f at hL
      have hd : (r.e : ℕ∞) ≤ r.d := (Nat.cast_le.mpr hl.start).trans hsd
      have pos := hL.chance_pos hd
      unfold Row.share
      simp only [hrest]
      rw [eq_div_iff pos.ne', sub_mul, one_mul, div_mul_cancel₀ _ pos.ne', h r m]
      have e1 : Finset.Icc r.e (r.s - 1) = Finset.Ico r.e r.s := by ext y; simp only [Finset.mem_Icc, Finset.mem_Ico]; omega
      rw [chance_coe, e1]
      clear hrest far legal hlt this
      generalize r.d = d at hsd
      induction d using ENat.recTopCoe with
      | top => rw [chance_top, chance_top, ← Finset.sum_range_add_sum_Ico f hes.le]; ring
      | coe d =>
        have hsd : r.s ≤ d := by exact_mod_cast hsd
        rw [chance_coe, chance_coe]
        have e2 : Finset.Icc r.e d = Finset.Ico r.e r.s ∪ Finset.Icc r.s d := by ext y; simp only [Finset.mem_Icc, Finset.mem_Ico, Finset.mem_union]; omega
        rw [e2, Finset.sum_union (Finset.disjoint_left.mpr fun y hy hy' => by have := (Finset.mem_Ico.mp hy).2; have := (Finset.mem_Icc.mp hy').1; omega)]; ring

end Surpyval.CountsWindowNegBin

#print axioms Surpyval.CountsWindowNegBin.negBin_window_none
