import SurpyvalProofs.LimitedShareBest

/-!
# Where no law of any kind is above the best step

"How the code knows that no choice is above `S`", of `docs/proofs/limited_share.rst`: SurPyval refuses data on it. A law of any kind gives the ends shares that rise (`AnyLaw`). Shares `G` are the best of all exactly if in every cell the *slope*, the sum of `n / P` over the rows that hold the cell, is no more
than the weight of all rows. A cell is what is after one end and up to the next, `cellSlope D G e` for the one up to the end `e`, and what is after the last end, with "never" in it, `lastSlope D G`.
-/

open Real Set Filter Topology

namespace Surpyval.LimitedShareAnyLaw

open FirstPageLaw FirstPageRows LimitedShareRows LimitedShareSteps LimitedShareBest

/-- The shares of a law of any kind at the ends: they rise from 0 at the least to 1 at the most. -/
def AnyLaw (D : ShareData) (G : ℝ → ℝ) : Prop := MonotoneOn G (endsOf D) ∧ ∀ e ∈ endsOf D, 0 ≤ G e ∧ G e ≤ 1

/-- The weight of all the rows. -/
noncomputable def allWeight (D : ShareData) : ℝ := (D.failed.map TimeRow.n).sum + (D.running.map Prod.snd).sum

/-- The failed row holds the cell up to `e`. -/
def Holds (e : ℝ) (row : TimeRow) : Prop := match row.seen with
  | .at _ => False
  | .within l r => l < e ∧ (e : EReal) ≤ r

open Classical in
/-- `s_k`, for the cell up to the end `e`. -/
noncomputable def cellSlope (D : ShareData) (G : ℝ → ℝ) (e : ℝ) : ℝ := (D.failed.map fun row => if Holds e row then row.n / rowChance G row else 0).sum + (D.running.map fun c => if c.1 < e then c.2 / (1 - G c.1) else 0).sum

/-- `s_k`, for the last cell. -/
noncomputable def lastSlope (D : ShareData) (G : ℝ → ℝ) : ℝ := (D.running.map fun c => c.2 / (1 - G c.1)).sum

/-! ## Masses -/

/-- Shares that rise are sums of masses. -/
lemma exists_masses (E : Finset ℝ) {G : ℝ → ℝ} (hm : MonotoneOn G E) (h0 : ∀ e ∈ E, 0 ≤ G e) : ∃ q : ℝ → ℝ, (∀ e ∈ E, 0 ≤ q e) ∧ ∀ y ∈ E, G y = ∑ e ∈ E with e ≤ y, q e := by
  classical
  induction E using Finset.induction_on_max with
  | empty => exact ⟨0, by simp, by simp⟩
  | insert a s ha ih =>
    obtain ⟨q, hq, hs⟩ := ih (hm.mono fun x hx => Finset.mem_insert_of_mem hx) fun e he => h0 e (Finset.mem_insert_of_mem he)
    have has : a ∉ s := fun h => lt_irrefl _ (ha a h)
    have hle : ∑ e ∈ s, q e ≤ G a := by
      rcases s.eq_empty_or_nonempty with rfl | hne
      · simpa using h0 a (Finset.mem_insert_self _ _)
      · have hmx := s.max'_mem hne
        have h1 := hs _ hmx
        rw [Finset.filter_true_of_mem fun e he => s.le_max' e he] at h1
        rw [← h1]
        exact hm (Finset.mem_insert_of_mem hmx) (Finset.mem_insert_self _ _) (ha _ hmx).le
    refine ⟨Function.update q a (G a - ∑ e ∈ s, q e), fun e he => ?_, fun y hy => ?_⟩
    · rcases Finset.mem_insert.mp he with rfl | he
      · simpa using hle
      · rw [Function.update_of_ne (ha e he).ne]; exact hq e he
    · have hu : ∀ t : Finset ℝ, t ⊆ s → ∑ e ∈ t, Function.update q a (G a - ∑ e ∈ s, q e) e = ∑ e ∈ t, q e := fun t ht => Finset.sum_congr rfl fun e he => Function.update_of_ne (ha e (ht he)).ne _ _
      rcases Finset.mem_insert.mp hy with rfl | hy
      · rw [Finset.filter_true_of_mem fun e he => by rcases Finset.mem_insert.mp he with rfl | he; exacts [le_rfl, (ha e he).le], Finset.sum_insert has, hu s Finset.Subset.rfl]
        simp
      · rw [Finset.filter_insert, ite_eq_right (not_le.mpr (ha y hy)), hu _ (Finset.filter_subset _ _)]
        exact hs y hy

lemma list_sum_comm {ι : Type*} (l : List ι) (E : Finset ℝ) (f : ι → ℝ → ℝ) : (l.map fun i => ∑ e ∈ E, f i e).sum = ∑ e ∈ E, (l.map fun i => f i e).sum := by
  induction l with
  | nil => simp
  | cons i l ih => simp only [List.map_cons, List.sum_cons, ih, Finset.sum_add_distrib]

lemma list_sum_mul {ι : Type*} (l : List ι) (f : ι → ℝ) (a : ℝ) : (l.map fun i => a * f i).sum = a * (l.map f).sum := by
  induction l with
  | nil => simp
  | cons i l ih => simp only [List.map_cons, List.sum_cons, ih]; ring

/-- `Σ n P' / P`, over all rows, for other shares `G'`. -/
noncomputable def ratioSum (D : ShareData) (G G' : ℝ → ℝ) : ℝ := (D.failed.map fun row => row.n / rowChance G row * rowChance G' row).sum + (D.running.map fun c => c.2 / (1 - G c.1) * (1 - G' c.1)).sum

/-- With masses it is `Σ q'_k s_k`. -/
lemma ratioSum_eq {D : ShareData} (hD : D.Legal) (hE : NoExact D) (G : ℝ → ℝ) {G' q : ℝ → ℝ} (hq : ∀ y ∈ endsOf D, G' y = ∑ e ∈ endsOf D with e ≤ y, q e) :
    ratioSum D G G' = ∑ e ∈ endsOf D, q e * cellSlope D G e + (1 - ∑ e ∈ endsOf D, q e) * lastSlope D G := by
  classical
  have f1 : (D.failed.map fun row => row.n / rowChance G row * rowChance G' row).sum = ∑ e ∈ endsOf D, q e * (D.failed.map fun row => if Holds e row then row.n / rowChance G row else 0).sum := by
    simp only [← list_sum_mul]
    rw [← list_sum_comm]
    refine congrArg List.sum (List.map_congr_left fun row hr => ?_)
    obtain ⟨hn, l, r, hs, hlr, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
    obtain ⟨h1, h2⟩ := rowEnds_eq hs
    have hr' := mem_endsOf.mpr (Or.inl ⟨row, hr, h1⟩)
    have e1 : rowChance G' row = ∑ e ∈ endsOf D, if Holds e row then q e else 0 := by
      have hh : ∀ e : ℝ, Holds e row ↔ l < e ∧ e ≤ r := fun e => by unfold Holds; rw [hs]; simp only [EReal.coe_le_coe_iff]
      simp only [hh]
      unfold rowChance; rw [hs]; simp only [shareAt_coe]
      rcases hl with rfl | ⟨y, rfl⟩
      · simp only [shareAt_bot, sub_zero, EReal.bot_lt_coe, true_and]
        rw [hq r hr', Finset.sum_filter]
      · have hy' := mem_endsOf.mpr (Or.inl ⟨row, hr, h2 y rfl⟩)
        simp only [shareAt_coe, EReal.coe_lt_coe_iff]
        rw [hq r hr', hq y hy', Finset.sum_filter, Finset.sum_filter, ← Finset.sum_sub_distrib]
        have hyr := EReal.coe_lt_coe_iff.mp hlr
        refine Finset.sum_congr rfl fun e _ => ?_
        by_cases c1 : e ≤ y
        · simp [c1, not_lt.mpr c1, c1.trans hyr.le]
        · simp [c1, not_le.mp c1]
    rw [e1, Finset.mul_sum]
    refine Finset.sum_congr rfl fun e _ => ?_
    split_ifs <;> ring
  have f2 : (D.running.map fun c => c.2 / (1 - G c.1) * (1 - G' c.1)).sum = ∑ e ∈ endsOf D, q e * (D.running.map fun c => if c.1 < e then c.2 / (1 - G c.1) else 0).sum + (1 - ∑ e ∈ endsOf D, q e) * lastSlope D G := by
    unfold lastSlope
    simp only [← list_sum_mul]
    rw [← list_sum_comm, ← List.sum_map_add]
    refine congrArg List.sum (List.map_congr_left fun c hc => ?_)
    have hc' := mem_endsOf.mpr (Or.inr ⟨c, hc, rfl⟩)
    have e1 : 1 - G' c.1 = (1 - ∑ e ∈ endsOf D, q e) + ∑ e ∈ endsOf D, if c.1 < e then q e else 0 := by
      rw [hq c.1 hc', Finset.sum_filter]
      have : ∑ e ∈ endsOf D, q e = ∑ e ∈ endsOf D, (if e ≤ c.1 then q e else 0) + ∑ e ∈ endsOf D, if c.1 < e then q e else 0 := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun e _ => ?_
        by_cases h : e ≤ c.1
        · simp [h, not_lt.mpr h]
        · simp [h, not_le.mp h]
      rw [this]; ring
    rw [e1, mul_add, Finset.mul_sum, add_comm]
    congr 1
    · exact Finset.sum_congr rfl fun e _ => by split_ifs <;> ring
    · ring
  unfold ratioSum cellSlope
  rw [f1, f2]
  simp only [mul_add, Finset.sum_add_distrib]
  ring

/-! ## The log of the likelihood -/

/-- Every row has a chance above 0. -/
def AllPos (D : ShareData) (G : ℝ → ℝ) : Prop := (∀ row ∈ D.failed, 0 < rowChance G row) ∧ ∀ c ∈ D.running, 0 < 1 - G c.1

lemma chances_nonneg {D : ShareData} (hD : D.Legal) (hE : NoExact D) {G : ℝ → ℝ} (hG : AnyLaw D G) : (∀ row ∈ D.failed, 0 ≤ rowChance G row) ∧ ∀ c ∈ D.running, 0 ≤ 1 - G c.1 := by
  constructor
  · intro row hr
    obtain ⟨hn, l, r, hs, hlr, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
    obtain ⟨h1, h2⟩ := rowEnds_eq hs
    have hr' := mem_endsOf.mpr (Or.inl ⟨row, hr, h1⟩)
    unfold rowChance; rw [hs]; simp only [shareAt_coe]
    rcases hl with rfl | ⟨y, rfl⟩
    · simpa using (hG.2 r hr').1
    · exact sub_nonneg.mpr (hG.1 (mem_endsOf.mpr (Or.inl ⟨row, hr, h2 y rfl⟩)) hr' (EReal.coe_lt_coe_iff.mp hlr).le)
  · intro c hc; linarith [(hG.2 c.1 (mem_endsOf.mpr (Or.inr ⟨c, hc, rfl⟩))).2]

/-- The likelihood is above 0 exactly if every chance is. -/
lemma allPos_iff {D : ShareData} (hD : D.Legal) (hE : NoExact D) {G : ℝ → ℝ} (hG : AnyLaw D G) : AllPos D G ↔ 0 < shareChance D G := by
  obtain ⟨h1, h2⟩ := chances_nonneg hD hE hG
  constructor
  · intro h
    refine mul_pos (List.prod_pos fun x hx => ?_) (List.prod_pos fun x hx => ?_)
    · obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx; exact rpow_pos_of_pos (h.1 row hr) _
    · obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hx; exact rpow_pos_of_pos (h.2 c hc) _
  · intro h
    refine ⟨fun row hr => lt_of_le_of_ne (h1 row hr) fun e => ?_, fun c hc => lt_of_le_of_ne (h2 c hc) fun e => ?_⟩
    · refine h.ne' ?_
      unfold shareChance; rw [prod_zero_of hr (by rw [← e, zero_rpow (hD.1 row hr).1.1.ne']), zero_mul]
    · refine h.ne' ?_
      unfold shareChance; rw [prod_zero_of hc (by rw [← e, zero_rpow (hD.2 c hc).ne']), mul_zero]

/-- Its log is `Σ n log P`. -/
noncomputable def logChance (D : ShareData) (G : ℝ → ℝ) : ℝ := (D.failed.map fun row => row.n * log (rowChance G row)).sum + (D.running.map fun c => c.2 * log (1 - G c.1)).sum

lemma exp_logChance {D : ShareData} {G : ℝ → ℝ} (h : AllPos D G) : exp (logChance D G) = shareChance D G := by
  have key : ∀ {ι : Type} (l : List ι) (n P : ι → ℝ), (∀ i ∈ l, 0 < P i) → exp (l.map fun i => n i * log (P i)).sum = (l.map fun i => P i ^ n i).prod := fun l n P hP => by
    induction l with
    | nil => simp
    | cons i l ih =>
      rw [List.map_cons, List.map_cons, List.sum_cons, List.prod_cons, exp_add, ih fun j hj => hP j (List.mem_cons_of_mem _ hj), rpow_def_of_pos (hP i List.mem_cons_self), mul_comm (n i)]
  unfold logChance shareChance
  rw [exp_add, key _ _ _ h.1, key _ _ _ h.2]

/-- **How the code knows that no choice is above `S`**, of limited_share.rst. Let the shares `G` give every row a chance above 0, and let no cell have a slope above the weight of all rows. Then no law of any kind has a higher likelihood. -/
theorem limited_share_no_law {D : ShareData} (hD : D.Legal) (hE : NoExact D) {G : ℝ → ℝ} (hp : AllPos D G) (h1 : ∀ e ∈ endsOf D, cellSlope D G e ≤ allWeight D) (h2 : lastSlope D G ≤ allWeight D) {G' : ℝ → ℝ} (hG' : AnyLaw D G') :
    shareChance D G' ≤ shareChance D G := by
  classical
  have h0 : 0 ≤ shareChance D G := by rw [← exp_logChance hp]; exact (exp_pos _).le
  by_cases hp' : AllPos D G'
  · rw [← exp_logChance hp, ← exp_logChance hp', exp_le_exp]
    -- the log is below its tangent
    have key : ∀ {ι : Type} (l : List ι) (n P P' : ι → ℝ), (∀ i ∈ l, 0 < n i ∧ 0 < P i ∧ 0 < P' i) → (l.map fun i => n i * log (P' i)).sum ≤ (l.map fun i => n i * log (P i)).sum + (l.map fun i => n i / P i * P' i).sum - (l.map n).sum := fun l n P P' h => by
      induction l with
      | nil => simp
      | cons i l ih =>
        have ih := ih fun j hj => h j (List.mem_cons_of_mem _ hj)
        obtain ⟨a1, a2, a3⟩ := h i List.mem_cons_self
        have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos a3 a2)) a1.le
        rw [log_div a3.ne' a2.ne'] at this
        have e : n i / P i * P' i = n i * (P' i / P i) := by ring
        simp only [List.map_cons, List.sum_cons]
        rw [e]; linarith
    have k1 := key D.failed TimeRow.n (rowChance G) (rowChance G') fun row hr => ⟨(hD.1 row hr).1.1, hp.1 row hr, hp'.1 row hr⟩
    have k2 := key D.running Prod.snd (fun c => 1 - G c.1) (fun c => 1 - G' c.1) fun c hc => ⟨hD.2 c hc, hp.2 c hc, hp'.2 c hc⟩
    -- and the masses add up to 1
    obtain ⟨q, hq0, hq⟩ := exists_masses (endsOf D) hG'.1 fun e he => (hG'.2 e he).1
    have hq1 : ∑ e ∈ endsOf D, q e ≤ 1 := by
      rcases (endsOf D).eq_empty_or_nonempty with he | hne
      · rw [he]; simp
      · have hmx := (endsOf D).max'_mem hne
        have h3 := hq _ hmx
        rw [Finset.filter_true_of_mem fun e he => (endsOf D).le_max' e he] at h3
        rw [← h3]; exact (hG'.2 _ hmx).2
    have hr : ratioSum D G G' ≤ allWeight D := by
      rw [ratioSum_eq hD hE G hq]
      have h3 : ∑ e ∈ endsOf D, q e * cellSlope D G e ≤ ∑ e ∈ endsOf D, q e * allWeight D := Finset.sum_le_sum fun e he => mul_le_mul_of_nonneg_left (h1 e he) (hq0 e he)
      have h4 := mul_le_mul_of_nonneg_left h2 (by linarith : 0 ≤ 1 - ∑ e ∈ endsOf D, q e)
      rw [← Finset.sum_mul] at h3
      linarith
    unfold logChance
    unfold ratioSum allWeight at hr
    linarith
  · have : shareChance D G' = 0 := by
      have h3 := (allPos_iff hD hE hG').not.mp hp'
      obtain ⟨n1, n2⟩ := chances_nonneg hD hE hG'
      refine le_antisymm (not_lt.mp h3) (mul_nonneg (prod_nonneg_of fun row hr => rpow_nonneg (n1 row hr) _) (prod_nonneg_of fun c hc => rpow_nonneg (n2 c hc) _))
    rw [this]; exact h0

/-- A mix of two laws is one. -/
lemma AnyLaw.mix {D : ShareData} {G H : ℝ → ℝ} (hG : AnyLaw D G) (hH : AnyLaw D H) {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1) : AnyLaw D fun y => G y + ε * (H y - G y) := by
  constructor
  · intro x hx y hy hxy
    have a := hG.1 hx hy hxy
    have b := hH.1 hx hy hxy
    simp only; nlinarith
  · intro e he
    have a := hG.2 e he
    have b := hH.2 e he
    constructor <;> nlinarith

/-- **"And only then"**: where one slope is above the weight of all rows, a little mass moved to that cell gains. -/
theorem limited_share_moved {D : ShareData} (hD : D.Legal) (hE : NoExact D) {G : ℝ → ℝ} (hG : AnyLaw D G) (hp : AllPos D G) (h : (∃ e ∈ endsOf D, allWeight D < cellSlope D G e) ∨ allWeight D < lastSlope D G) :
    ∃ G', AnyLaw D G' ∧ shareChance D G < shareChance D G' := by
  classical
  -- the law with all its mass in that cell
  obtain ⟨H, hH, hr⟩ : ∃ H, AnyLaw D H ∧ allWeight D < ratioSum D G H := by
    rcases h with ⟨e, he, h⟩ | h
    · refine ⟨fun y => if e ≤ y then 1 else 0, ⟨fun x _ y _ hxy => ?_, fun y _ => ?_⟩, ?_⟩
      · by_cases c1 : e ≤ x
        · simp [c1, c1.trans hxy]
        · simp only [c1, ite_false]; split_ifs <;> norm_num
      · simp only; split_ifs <;> norm_num
      · rw [ratioSum_eq hD hE G (q := fun x => if x = e then 1 else 0) fun y _ => ?_]
        · rw [Finset.sum_ite_eq' (endsOf D) e]
          simp only [he, ite_true, sub_self, zero_mul, add_zero, ite_mul, one_mul, zero_mul]
          rw [Finset.sum_ite_eq' (endsOf D) e]; simpa [he] using h
        · rw [Finset.sum_ite_eq' _ e]; simp [he]
    · refine ⟨fun _ => 0, ⟨fun x _ y _ _ => le_rfl, fun y _ => by norm_num⟩, ?_⟩
      rw [ratioSum_eq hD hE G (q := fun _ => 0) fun y _ => by simp]
      simpa using h
  set P : ℝ → ℝ → ℝ := fun ε y => G y + ε * (H y - G y) with hP
  -- every chance is linear in `ε`
  have l1 : ∀ ε, ∀ row ∈ D.failed, rowChance (P ε) row = rowChance G row + ε * (rowChance H row - rowChance G row) := fun ε row hr => by
    obtain ⟨-, l, r, hs, -, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
    unfold rowChance; rw [hs]
    rcases hl with rfl | ⟨y, rfl⟩ <;> simp only [shareAt_coe, shareAt_bot, hP] <;> ring
  -- the slope of the log-likelihood at `ε = 0`
  have hd : HasDerivAt (fun ε => logChance D (P ε)) (ratioSum D G H - allWeight D) 0 := by
    have key : ∀ {ι : Type} (l : List ι) (n A B : ι → ℝ), (∀ i ∈ l, 0 < A i) → HasDerivAt (fun ε : ℝ => (l.map fun i => n i * log (A i + ε * (B i - A i))).sum) ((l.map fun i => n i / A i * B i).sum - (l.map n).sum) 0 := fun l n A B hA => by
      induction l with
      | nil => simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)
      | cons i l ih =>
        have ha := hA i List.mem_cons_self
        have h1 : HasDerivAt (fun ε : ℝ => A i + ε * (B i - A i)) (B i - A i) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (B i - A i)).const_add (A i)
        have h2 := (h1.log (by simpa using ha.ne')).const_mul (n i)
        have h3 := h2.add (ih fun j hj => hA j (List.mem_cons_of_mem _ hj))
        simp only [List.map_cons, List.sum_cons]
        refine h3.congr_deriv ?_
        simp only [zero_mul, add_zero]; field_simp; ring
    have k1 := key D.failed TimeRow.n (rowChance G) (rowChance H) hp.1
    have k2 := key D.running Prod.snd (fun c => 1 - G c.1) (fun c => 1 - H c.1) hp.2
    have e : (fun ε => logChance D (P ε)) = fun ε => (D.failed.map fun row => row.n * log (rowChance G row + ε * (rowChance H row - rowChance G row))).sum + (D.running.map fun c => c.2 * log (1 - G c.1 + ε * (1 - H c.1 - (1 - G c.1)))).sum := by
      funext ε; unfold logChance; congr 1
      · exact congrArg List.sum (List.map_congr_left fun row hr => by rw [l1 ε row hr])
      · refine congrArg List.sum (List.map_congr_left fun c _ => ?_)
        congr 2; simp only [hP]; ring
    rw [e]
    refine (k1.add k2).congr_deriv ?_
    unfold ratioSum allWeight; ring
  -- so a small `ε` gains
  have up : ∀ᶠ ε in 𝓝[>] (0 : ℝ), logChance D (P 0) < logChance D (P ε) := by
    have h1 := (hasDerivAt_iff_tendsto_slope.mp hd).eventually (lt_mem_nhds (sub_pos.mpr hr))
    filter_upwards [h1.filter_mono (nhdsWithin_mono 0 fun z hz => ne_of_gt hz), self_mem_nhdsWithin] with z hz hx
    rw [slope_def_field] at hz
    have h2 : 0 < z - 0 := sub_pos.mpr hx
    linarith [(div_pos_iff_of_pos_right h2).mp hz]
  have c0 : ∀ᶠ ε in 𝓝 (0 : ℝ), 0 < shareChance D (P ε) := by
    have : Continuous fun ε => shareChance D (P ε) := (continuous_shareChance hD).comp (continuous_pi fun y => by simp only [hP]; fun_prop)
    refine this.continuousAt.eventually (lt_mem_nhds ?_)
    have e : P 0 = G := by funext y; simp [hP]
    change 0 < shareChance D (P 0)
    rw [e]; exact (allPos_iff hD hE hG).mp hp
  obtain ⟨ε, ⟨⟨h1, h2⟩, h3⟩, h4⟩ := (((up.and (c0.filter_mono nhdsWithin_le_nhds)).and (mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (zero_lt_one' ℝ)))).and self_mem_nhdsWithin).exists
  have hA : AnyLaw D (P ε) := hG.mix hH (le_of_lt h4) (le_of_lt h3)
  have e : P 0 = G := by funext y; simp [hP]
  rw [e] at h1
  refine ⟨P ε, hA, ?_⟩
  rw [← exp_logChance hp, ← exp_logChance ((allPos_iff hD hE hA).mpr h2)]
  exact exp_lt_exp.mpr h1

end Surpyval.LimitedShareAnyLaw

#print axioms Surpyval.LimitedShareAnyLaw.limited_share_no_law
#print axioms Surpyval.LimitedShareAnyLaw.limited_share_moved
