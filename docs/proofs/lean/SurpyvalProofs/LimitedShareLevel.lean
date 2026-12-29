import SurpyvalProofs.LimitedShareAnyLaw

/-!
# No member is level with the best step, but on one or two ages

Theorem 9 of `docs/proofs/limited_share.rst`. The best step is supposed to be the best of all laws of any kind (`Best`); what is shown is which data have a member as high.
-/

open Real Set Filter Topology

namespace Surpyval.LimitedShareLevel

open FirstPageLaw FirstPageRows LimitedShareRows LimitedShareSteps LimitedShareBest LimitedShareAnyLaw

/-- `S` is above `-∞`, and is the highest value over all masses. -/
def Best (D : ShareData) : Prop := 0 < bestStep D ∧ ∀ G, AnyLaw D G → shareChance D G ≤ bestStep D

variable {D : ShareData} (L : Law)

/-- The shares of a member are those of a law, rise strictly, and are between 0 and 1. -/
lemma memberShare_law {q : ℝ × (ℝ × ℝ)} (hq : q ∈ members) : AnyLaw D (memberShare L q) ∧ StrictMono (memberShare L q) ∧ ∀ y, 0 < memberShare L q y ∧ memberShare L q y < 1 :=
  ⟨⟨(memberShare_mono L hq).monotone.monotoneOn _, fun _ _ => ⟨(share_lt L hq.1 _).1.le, (share_lt L hq.1 _).2.le⟩⟩, memberShare_mono L hq, fun _ => share_lt L hq.1 _⟩

/-- **Two best choices give every row the same chance**: else the one halfway would be better. -/
lemma same_chances (hD : D.Legal) (hE : NoExact D) (hB : Best D) {G G' : ℝ → ℝ} (hG : AnyLaw D G) (hG' : AnyLaw D G') (h : shareChance D G = bestStep D) (h' : shareChance D G' = bestStep D) :
    (∀ row ∈ D.failed, rowChance G row = rowChance G' row) ∧ ∀ c ∈ D.running, G c.1 = G' c.1 := by
  have p := (allPos_iff hD hE hG).mpr (h ▸ hB.1)
  have p' := (allPos_iff hD hE hG').mpr (h' ▸ hB.1)
  have hM := hG.mix hG' (ε := 1 / 2) (by norm_num) (by norm_num)
  set M : ℝ → ℝ := fun y => G y + 1 / 2 * (G' y - G y) with hMdef
  have rm : ∀ row ∈ D.failed, rowChance M row = (rowChance G row + rowChance G' row) / 2 := fun row hr => by
    obtain ⟨-, l, r, hs, -, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
    unfold rowChance; rw [hs]
    rcases hl with rfl | ⟨y, rfl⟩ <;> simp only [shareAt_coe, shareAt_bot, hMdef] <;> ring
  have cm : ∀ c : ℝ × ℝ, 1 - M c.1 = ((1 - G c.1) + (1 - G' c.1)) / 2 := fun c => by simp only [hMdef]; ring
  have pM : AllPos D M := ⟨fun row hr => by rw [rm row hr]; linarith [p.1 row hr, p'.1 row hr], fun c hc => by rw [cm]; linarith [p.2 c hc, p'.2 c hc]⟩
  have hle := hB.2 M hM
  -- halfway the log of each chance is above the mean of the two
  have mid : ∀ x y : ℝ, 0 < x → 0 < y → (log x + log y) / 2 ≤ log ((x + y) / 2) ∧ (x ≠ y → (log x + log y) / 2 < log ((x + y) / 2)) := fun x y hx hy => by
    have e : (x + y) / 2 = (1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y := by simp only [smul_eq_mul]; ring
    have e' : (log x + log y) / 2 = (1 / 2 : ℝ) • log x + (1 / 2 : ℝ) • log y := by simp only [smul_eq_mul]; ring
    rw [e, e']
    exact ⟨strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.mpr hx) (mem_Ioi.mpr hy) (by norm_num) (by norm_num) (by norm_num), fun hne => strictConcaveOn_log_Ioi.2 (mem_Ioi.mpr hx) (mem_Ioi.mpr hy) hne (by norm_num) (by norm_num) (by norm_num)⟩
  have key : ∀ {ι : Type} (l : List ι) (n A B : ι → ℝ), (∀ i ∈ l, 0 < n i ∧ 0 < A i ∧ 0 < B i) →
      ((l.map fun i => n i * log (A i)).sum + (l.map fun i => n i * log (B i)).sum) / 2 ≤ (l.map fun i => n i * log ((A i + B i) / 2)).sum ∧
      ((∃ i ∈ l, A i ≠ B i) → ((l.map fun i => n i * log (A i)).sum + (l.map fun i => n i * log (B i)).sum) / 2 < (l.map fun i => n i * log ((A i + B i) / 2)).sum) := fun l n A B h => by
    induction l with
    | nil => simp
    | cons i l ih =>
      obtain ⟨i1, i2⟩ := ih fun j hj => h j (List.mem_cons_of_mem _ hj)
      obtain ⟨a1, a2, a3⟩ := h i List.mem_cons_self
      obtain ⟨m1, m2⟩ := mid _ _ a2 a3
      have m1' := mul_le_mul_of_nonneg_left m1 a1.le
      simp only [List.map_cons, List.sum_cons]
      refine ⟨by linarith, ?_⟩
      rintro ⟨j, hj, hne⟩
      rcases List.mem_cons.mp hj with rfl | hj
      · have := mul_lt_mul_of_pos_left (m2 hne) a1; linarith
      · have := i2 ⟨j, hj, hne⟩; linarith
  have k1 := key D.failed TimeRow.n (rowChance G) (rowChance G') fun row hr => ⟨(hD.1 row hr).1.1, p.1 row hr, p'.1 row hr⟩
  have k2 := key D.running Prod.snd (fun c => 1 - G c.1) (fun c => 1 - G' c.1) fun c hc => ⟨hD.2 c hc, p.2 c hc, p'.2 c hc⟩
  have eM : logChance D M = (D.failed.map fun row => row.n * log ((rowChance G row + rowChance G' row) / 2)).sum + (D.running.map fun c => c.2 * log ((1 - G c.1 + (1 - G' c.1)) / 2)).sum := by
    unfold logChance; congr 1
    · exact congrArg List.sum (List.map_congr_left fun row hr => by rw [rm row hr])
    · exact congrArg List.sum (List.map_congr_left fun c _ => by rw [cm])
  have l1 : logChance D G = log (bestStep D) := by rw [← h, ← exp_logChance p, log_exp]
  have l2 : logChance D G' = log (bestStep D) := by rw [← h', ← exp_logChance p', log_exp]
  have l3 : logChance D M ≤ log (bestStep D) := by
    rw [← exp_logChance pM] at hle; exact (le_log_iff_exp_le hB.1).mpr hle
  rw [eM] at l3
  unfold logChance at l1 l2
  constructor
  · intro row hr
    by_contra hne
    have := k1.2 ⟨row, hr, hne⟩
    linarith [k2.1]
  · intro c hc
    by_contra hne
    have := k2.2 ⟨c, hc, fun e => hne (by linarith)⟩
    linarith [k1.1]

open Classical in
/-- Shares with that of one end moved. -/
noncomputable def moved (G : ℝ → ℝ) (e δ : ℝ) (y : ℝ) : ℝ := if y = e then G e + δ else G y

/-- A little moved, the shares are still those of a law. -/
lemma moved_law {G : ℝ → ℝ} (hs : StrictMono G) (h01 : ∀ y, 0 < G y ∧ G y < 1) (e : ℝ) : ∀ᶠ δ in 𝓝 (0 : ℝ), AnyLaw D (moved G e δ) := by
  classical
  have h1 : ∀ x ∈ endsOf D, ∀ᶠ δ in 𝓝 (0 : ℝ), (x < e → G x < G e + δ) ∧ (e < x → G e + δ < G x) := fun x _ => by
    have c : ContinuousAt (fun δ : ℝ => G e + δ) 0 := by fun_prop
    refine Filter.Eventually.and ?_ ?_
    · by_cases h : x < e
      · filter_upwards [c.eventually (lt_mem_nhds (by simpa using hs h))] with δ hδ _ using hδ
      · exact Eventually.of_forall fun _ h' => absurd h' h
    · by_cases h : e < x
      · filter_upwards [c.eventually (gt_mem_nhds (by simpa using hs h))] with δ hδ _ using hδ
      · exact Eventually.of_forall fun _ h' => absurd h' h
  have h2 : ∀ᶠ δ in 𝓝 (0 : ℝ), 0 < G e + δ ∧ G e + δ < 1 := by
    have c : ContinuousAt (fun δ : ℝ => G e + δ) 0 := by fun_prop
    exact (c.eventually (lt_mem_nhds (by simpa using (h01 e).1))).and (c.eventually (gt_mem_nhds (by simpa using (h01 e).2)))
  filter_upwards [(endsOf D).eventually_all.mpr h1, h2] with δ hδ h2
  constructor
  · intro x hx y hy hxy
    unfold moved
    rcases eq_or_ne x e with rfl | hxe
    · rcases eq_or_ne y x with rfl | hye
      · exact le_rfl
      · simp only [ite_true, hye, ite_false]; exact ((hδ y hy).2 (lt_of_le_of_ne hxy (Ne.symm hye))).le
    · rcases eq_or_ne y e with rfl | hye
      · simp only [ite_true, hxe, ite_false]; exact ((hδ x hx).1 (lt_of_le_of_ne hxy hxe)).le
      · simp only [hxe, hye, ite_false]; exact hs.monotone hxy
  · intro y _
    unfold moved; split_ifs
    · exact ⟨h2.1.le, h2.2.le⟩
    · exact ⟨(h01 y).1.le, (h01 y).2.le⟩

/-- One chance higher and none lower: the likelihood is higher. -/
lemma chance_lt (hD : D.Legal) {G G' : ℝ → ℝ} (p : AllPos D G) (h1 : ∀ row ∈ D.failed, rowChance G row ≤ rowChance G' row) (h2 : ∀ c ∈ D.running, G' c.1 ≤ G c.1)
    (h3 : (∃ row ∈ D.failed, rowChance G row < rowChance G' row) ∨ ∃ c ∈ D.running, G' c.1 < G c.1) : shareChance D G < shareChance D G' := by
  have p' : AllPos D G' := ⟨fun row hr => (p.1 row hr).trans_le (h1 row hr), fun c hc => by linarith [p.2 c hc, h2 c hc]⟩
  rw [← exp_logChance p, ← exp_logChance p', exp_lt_exp]
  have a1 : ∀ row ∈ D.failed, row.n * log (rowChance G row) ≤ row.n * log (rowChance G' row) := fun row hr => mul_le_mul_of_nonneg_left (log_le_log (p.1 row hr) (h1 row hr)) (hD.1 row hr).1.1.le
  have a2 : ∀ c ∈ D.running, c.2 * log (1 - G c.1) ≤ c.2 * log (1 - G' c.1) := fun c hc => mul_le_mul_of_nonneg_left (log_le_log (p.2 c hc) (by linarith [h2 c hc])) (hD.2 c hc).le
  unfold logChance
  rcases h3 with ⟨row, hr, hlt⟩ | ⟨c, hc, hlt⟩
  · exact add_lt_add_of_lt_of_le (List.sum_lt_sum _ _ a1 ⟨row, hr, mul_lt_mul_of_pos_left (log_lt_log (p.1 row hr) hlt) (hD.1 row hr).1.1⟩) (List.sum_le_sum a2)
  · exact add_lt_add_of_le_of_lt (List.sum_le_sum a1) (List.sum_lt_sum _ _ a2 ⟨c, hc, mul_lt_mul_of_pos_left (log_lt_log (p.2 c hc) (by linarith)) (hD.2 c hc)⟩)

/-- **At every end some row starts, and some failed row ends**, if a law with shares that rise strictly between 0 and 1 is a best one: else moving the share of that end would gain. -/
lemma both_at (hD : D.Legal) (hE : NoExact D) (hB : Best D) {G : ℝ → ℝ} (hs : StrictMono G) (h01 : ∀ y, 0 < G y ∧ G y < 1) (h : shareChance D G = bestStep D) {e : ℝ} (he : e ∈ endsOf D) :
    (∃ row ∈ D.failed, ∃ l, row.seen = .within l (e : EReal)) ∧ ((∃ row ∈ D.failed, ∃ r, row.seen = .within (e : EReal) r) ∨ ∃ c ∈ D.running, c.1 = e) := by
  classical
  have hG : AnyLaw D G := ⟨hs.monotone.monotoneOn _, fun y _ => ⟨(h01 y).1.le, (h01 y).2.le⟩⟩
  have p := (allPos_iff hD hE hG).mpr (h ▸ hB.1)
  have ev := moved_law (D := D) hs h01 e
  -- how the chance of a failed row moves
  have rv : ∀ δ, ∀ row ∈ D.failed, ∀ (l : EReal) (r : ℝ), row.seen = .within l (r : EReal) → (l = ⊥ ∨ ∃ y : ℝ, l = y) → l < r →
      rowChance (moved G e δ) row = rowChance G row + (if r = e then δ else 0) - (if l = e then δ else 0) := fun δ row _ l r hs' hl hlr => by
    unfold rowChance; rw [hs']; simp only [shareAt_coe]
    have m : ∀ y, moved G e δ y = G y + if y = e then δ else 0 := fun y => by unfold moved; split_ifs with hy <;> [rw [hy]; simp]
    rcases hl with rfl | ⟨y, rfl⟩
    · rw [m]; simp
    · simp only [shareAt_coe, m, EReal.coe_eq_coe_iff]; ring
  have cv : ∀ δ (c : ℝ × ℝ), moved G e δ c.1 = G c.1 + if c.1 = e then δ else 0 := fun δ c => by unfold moved; split_ifs with hy <;> [rw [hy]; simp]
  constructor
  · by_contra hno
    push Not at hno
    -- no failed row ends there: a lower share gains
    obtain ⟨δ, hδ, hδ0⟩ := ((ev.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Iio (0 : ℝ)))).exists
    have hδ0 : δ < 0 := hδ0
    refine absurd (hB.2 _ hδ) (not_le.mpr (h ▸ chance_lt hD p (fun row hr => ?_) (fun c _ => ?_) ?_))
    · obtain ⟨-, l, r, hs', hlr, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
      rw [rv δ row hr l r hs' hl hlr]
      have : r ≠ e := fun e' => hno row hr l (e' ▸ hs')
      simp only [this, ite_false]; split_ifs <;> linarith
    · rw [cv]; split_ifs <;> linarith
    · rcases mem_endsOf.mp he with ⟨row, hr, hm⟩ | ⟨c, hc, hce⟩
      · left
        obtain ⟨-, l, r, hs', hlr, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
        refine ⟨row, hr, ?_⟩
        rw [rv δ row hr l r hs' hl hlr]
        have hre : r ≠ e := fun e' => hno row hr l (e' ▸ hs')
        have hle : l = (e : EReal) := by
          unfold rowEnds at hm; rw [hs'] at hm
          rcases hl with rfl | ⟨y, rfl⟩
          · simp at hm; exact absurd hm.symm hre
          · simp at hm; rcases hm with hm | hm
            · rw [hm]
            · exact absurd hm.symm hre
        simp only [hre, hle, ite_true, ite_false]; linarith
      · right; refine ⟨c, hc, ?_⟩; rw [cv]; simp only [hce, ite_true]; linarith
  · by_contra hno
    push Not at hno
    obtain ⟨hno1, hno2⟩ := hno
    -- no row starts there: a higher share gains
    obtain ⟨δ, hδ, hδ0⟩ := ((ev.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi (0 : ℝ)))).exists
    have hδ0 : 0 < δ := hδ0
    refine absurd (hB.2 _ hδ) (not_le.mpr (h ▸ chance_lt hD p (fun row hr => ?_) (fun c hc => ?_) ?_))
    · obtain ⟨-, l, r, hs', hlr, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
      rw [rv δ row hr l r hs' hl hlr]
      have : l ≠ e := fun e' => hno1 row hr r (e' ▸ hs')
      simp only [this, ite_false]; split_ifs <;> linarith
    · rw [cv]; simp [hno2 c hc]
    · rcases mem_endsOf.mp he with ⟨row, hr, hm⟩ | ⟨c, hc, hce⟩
      · left
        obtain ⟨-, l, r, hs', hlr, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
        refine ⟨row, hr, ?_⟩
        rw [rv δ row hr l r hs' hl hlr]
        have hle : l ≠ (e : EReal) := fun e' => hno1 row hr r (e' ▸ hs')
        have hre : r = e := by
          unfold rowEnds at hm; rw [hs'] at hm
          rcases hl with rfl | ⟨y, rfl⟩
          · simp at hm; exact hm.symm
          · simp at hm; rcases hm with hm | hm
            · exact absurd (by rw [hm]) hle
            · exact hm.symm
        simp only [hre, hle, ite_true, ite_false]; linarith
      · exact absurd hce (hno2 c hc)

/-! ## Theorem 9 -/

/-- What a member level with the best step says: `e_m` is the first of the ends, the member has the share `v` there and `w` at every later end, and `0 < v`. -/
lemma level_facts (hD : D.Legal) (hE : NoExact D) (hB : Best D) {em v w : ℝ} (hm : FirstEnd D em) (h0 : 0 ≤ v) (hvw : v ≤ w) (h1 : w ≤ 1) (hs : shareChance D (step em v w) = bestStep D) {q : ℝ × (ℝ × ℝ)} (hq : q ∈ members) (h : bestStep D ≤ exp (limLik L D q)) :
    (∀ e ∈ endsOf D, em ≤ e) ∧ memberShare L q em = v ∧ ∀ e ∈ endsOf D, em < e → memberShare L q e = w := by
  obtain ⟨hG, hmono, h01⟩ := memberShare_law (D := D) L hq
  rw [exp_limLik L hD hE hq] at h
  have heq := le_antisymm (hB.2 _ hG) h
  have hstep : AnyLaw D (step em v w) := ⟨fun x _ y _ hxy => step_mono h0 hvw hxy, fun y _ => ⟨(step_mem h0 hvw h1).1, (step_mem h0 hvw h1).2.trans h1⟩⟩
  obtain ⟨c1, c2⟩ := same_chances hD hE hB hG hstep heq hs
  -- at every end a failed row ends, so none is before `e_m`
  have first : ∀ e ∈ endsOf D, em ≤ e := fun e he => by
    obtain ⟨⟨row, hr, l, hs'⟩, -⟩ := both_at hD hE hB hmono h01 heq he
    exact hm.first row hr l e hs'
  refine ⟨first, ?_, fun e he hlt => ?_⟩
  · -- the failed row that ends at `e_m` starts at no end
    obtain ⟨row, hr, l, hs'⟩ := hm.there
    have := c1 row hr
    obtain ⟨-, l', r', hs'', hlr, hl⟩ := failed_shape (hD.1 row hr) (hE row hr)
    rw [hs'] at hs''
    injection hs'' with e1 e2
    subst e1
    have e2 : em = r' := EReal.coe_eq_coe_iff.mp e2
    subst e2
    have hl0 : l = ⊥ := by
      rcases hl with rfl | ⟨y, rfl⟩
      · rfl
      · have := first y (mem_endsOf.mpr (Or.inl ⟨row, hr, (rowEnds_eq hs').2 y rfl⟩))
        exact absurd (EReal.coe_lt_coe_iff.mp hlr) (not_lt.mpr this)
    subst hl0
    unfold rowChance at this; rw [hs'] at this
    simp only [shareAt_coe, shareAt_bot, sub_zero] at this
    rw [this]; unfold step; simp
  · -- a row that starts later is a unit still running
    obtain ⟨-, h3⟩ := both_at hD hE hB hmono h01 heq he
    have hno : ¬∃ row ∈ D.failed, ∃ l r : ℝ, row.seen = .within (l : EReal) (r : EReal) ∧ em < l := fun h4 => hB.1.ne' (limited_share_no_step hD hE hm h4)
    rcases h3 with ⟨row, hr, r, hs'⟩ | ⟨c, hc, hce⟩
    · exfalso
      obtain ⟨-, l', r', hs'', -, -⟩ := failed_shape (hD.1 row hr) (hE row hr)
      rw [hs'] at hs''
      injection hs'' with e1 e2
      exact hno ⟨row, hr, e, r', by rw [hs', e2], hlt⟩
    · have := c2 c hc
      rw [hce] at this
      rw [this]; unfold step; simp [not_lt.mpr hlt.le, hlt.ne']

/-- **Theorem 9** of limited_share.rst, three ends or more. No failed row is an exact failure, there is one, and `S > -∞` is the highest value over all masses. Then no member has `ℓ ≥ S`, and there is no highest point. -/
theorem limited_share_three (hD : D.Legal) (hE : NoExact D) (hB : Best D) {em : ℝ} (hm : FirstEnd D em) (hK : 3 ≤ (endsOf D).card) :
    (∀ q ∈ members, exp (limLik L D q) < bestStep D) ∧ ¬∃ q ∈ members, ∀ q' ∈ members, limLik L D q' ≤ limLik L D q := by
  have hl : ∀ row ∈ D.failed, ∀ l r : ℝ, row.seen = .within (l : EReal) (r : EReal) → l ≤ em := fun row hr l r hs => by
    by_contra h; exact hB.1.ne' (limited_share_no_step hD hE hm ⟨row, hr, l, r, hs, not_le.mp h⟩)
  obtain ⟨v, w, h0, hvw, h1, hs⟩ := limited_share_step_at hD hE hm hl
  have none : ∀ q ∈ members, exp (limLik L D q) < bestStep D := fun q hq => by
    by_contra h
    obtain ⟨f1, -, f3⟩ := level_facts L hD hE hB hm h0 hvw h1 hs.symm hq (not_lt.mp h)
    -- two later ends would have the same share
    have h2 : 1 < ((endsOf D).erase em).card := by rw [Finset.card_erase_of_mem hm.mem]; omega
    obtain ⟨x, hx, y, hy, hxy⟩ := Finset.one_lt_card.mp h2
    obtain ⟨hx1, hx2⟩ := Finset.mem_erase.mp hx
    obtain ⟨hy1, hy2⟩ := Finset.mem_erase.mp hy
    refine hxy ((memberShare_mono L hq).injective ?_)
    rw [f3 x hx2 (lt_of_le_of_ne (f1 x hx2) (Ne.symm hx1)), f3 y hy2 (lt_of_le_of_ne (f1 y hy2) (Ne.symm hy1))]
  refine ⟨none, fun h => ?_⟩
  obtain ⟨q, hq, hle⟩ := (limited_step_iff L hD hE ⟨em, hm.mem⟩).mp h
  exact absurd hle (not_le.mpr (none q hq))

/-- The place at which a law has a given share. -/
lemma place_of {t : ℝ} (h0 : 0 < t) (h1 : t < 1) : ∃ z, L.F z = t := by
  obtain ⟨y1, k1⟩ := (L.bot.eventually (gt_mem_nhds h0)).exists
  obtain ⟨y2, k2⟩ := (L.top.eventually (lt_mem_nhds h1)).exists
  exact mem_range_of_exists_le_of_exists_ge L.continuous_F ⟨y1, k1.le⟩ ⟨y2, k2.le⟩

/-- **Theorem 9** of limited_share.rst, two ends. Let `(v, w)` be the best step at `e_m`. Some member has `ℓ ≥ S` exactly if `e_m` is the first end and `0 < v < w < 1`; then there is one for every share `p` above `w`, a whole curve. -/
theorem limited_share_two (hD : D.Legal) (hE : NoExact D) (hB : Best D) {em v w : ℝ} (hm : FirstEnd D em) (hK : (endsOf D).card = 2) (h0 : 0 ≤ v) (hvw : v ≤ w) (h1 : w ≤ 1) (hs : shareChance D (step em v w) = bestStep D) :
    ((∃ q ∈ members, bestStep D ≤ exp (limLik L D q)) ↔ (∀ e ∈ endsOf D, em ≤ e) ∧ 0 < v ∧ v < w ∧ w < 1) ∧
      ((∀ e ∈ endsOf D, em ≤ e) ∧ 0 < v ∧ v < w ∧ w < 1 → ∀ p, w < p → p ≤ 1 → ∃ x : ℝ × ℝ, (p, x) ∈ members ∧ exp (limLik L D (p, x)) = bestStep D) := by
  -- the other end
  obtain ⟨e2, he2⟩ : ∃ e2, (endsOf D).erase em = {e2} := Finset.card_eq_one.mp (by rw [Finset.card_erase_of_mem hm.mem, hK])
  have h2 : e2 ∈ endsOf D ∧ e2 ≠ em := by
    have : e2 ∈ (endsOf D).erase em := by rw [he2]; simp
    exact ⟨(Finset.mem_erase.mp this).2, (Finset.mem_erase.mp this).1⟩
  have only : ∀ e ∈ endsOf D, e = em ∨ e = e2 := fun e he => by
    by_cases h : e = em
    · exact Or.inl h
    · right; have : e ∈ (endsOf D).erase em := Finset.mem_erase.mpr ⟨h, he⟩
      rw [he2] at this; simpa using this
  have curve : (∀ e ∈ endsOf D, em ≤ e) ∧ 0 < v ∧ v < w ∧ w < 1 → ∀ p, w < p → p ≤ 1 → ∃ x : ℝ × ℝ, (p, x) ∈ members ∧ exp (limLik L D (p, x)) = bestStep D := by
    rintro ⟨f1, v0, vw, w1⟩ p hp hp1
    have hlt : em < e2 := lt_of_le_of_ne (f1 e2 h2.1) (Ne.symm h2.2)
    have hp0 : 0 < p := by linarith
    obtain ⟨z1, hz1⟩ := place_of L (t := v / p) (by positivity) (by rw [div_lt_one hp0]; linarith)
    obtain ⟨z2, hz2⟩ := place_of L (t := w / p) (div_pos (v0.trans vw) hp0) (by rw [div_lt_one hp0]; exact hp)
    have hz : z1 < z2 := L.F_mono.lt_iff_lt.mp (by rw [hz1, hz2]; exact div_lt_div_of_pos_right vw hp0)
    have hd : 0 < e2 - em := sub_pos.mpr hlt
    set b := (z2 - z1) / (e2 - em) with hb
    have hb0 : 0 < b := div_pos (sub_pos.mpr hz) hd
    have hmem : (p, (b * em - z1, b)) ∈ members := ⟨⟨hp0, hp1⟩, hb0⟩
    refine ⟨_, hmem, ?_⟩
    rw [exp_limLik L hD hE hmem, ← hs]
    refine shareChance_congr hD hE fun e he => ?_
    unfold memberShare step
    rcases only e he with rfl | rfl
    · simp only [lt_irrefl, ite_false, ite_true]
      rw [show b * e - (b * e - z1) = z1 by ring, hz1]; field_simp
    · simp only [not_lt.mpr hlt.le, hlt.ne', ite_false]
      have : b * e - (b * em - z1) = z2 := by rw [hb]; field_simp; ring
      rw [this, hz2]; field_simp
  refine ⟨⟨?_, fun h => ?_⟩, curve⟩
  · rintro ⟨q, hq, h⟩
    obtain ⟨f1, f2, f3⟩ := level_facts L hD hE hB hm h0 hvw h1 hs hq h
    have hlt : em < e2 := lt_of_le_of_ne (f1 e2 h2.1) (Ne.symm h2.2)
    obtain ⟨-, hmono, h01⟩ := memberShare_law (D := D) L hq
    have := f3 e2 h2.1 hlt
    exact ⟨f1, f2 ▸ (h01 em).1, by rw [← f2, ← this]; exact hmono hlt, this ▸ (h01 e2).2⟩
  · obtain ⟨x, hx, e⟩ := curve h 1 h.2.2.2 le_rfl
    exact ⟨_, hx, e.ge⟩

/-- **Theorem 9** of limited_share.rst, one end. Some member has `ℓ ≥ S` exactly if `v < 1`; then there is one for every share `p` above `v` and every `b > 0`. -/
theorem limited_share_one (hD : D.Legal) (hE : NoExact D) (hB : Best D) {em v w : ℝ} (hm : FirstEnd D em) (hK : (endsOf D).card = 1) (h0 : 0 ≤ v) (hvw : v ≤ w) (h1 : w ≤ 1) (hs : shareChance D (step em v w) = bestStep D) :
    ((∃ q ∈ members, bestStep D ≤ exp (limLik L D q)) ↔ v < 1) ∧ (v < 1 → ∀ p b, v < p → p ≤ 1 → 0 < b → ∃ a : ℝ, exp (limLik L D (p, (a, b))) = bestStep D) := by
  obtain ⟨e1, he1⟩ := Finset.card_eq_one.mp hK
  have only : ∀ e ∈ endsOf D, e = em := fun e he => by
    have h2 := hm.mem
    rw [he1] at he h2; simp only [Finset.mem_singleton] at he h2; rw [he, h2]
  -- the row that ends there has a chance above 0
  have v0 : 0 < v := by
    have hstep : AnyLaw D (step em v w) := ⟨fun x _ y _ hxy => step_mono h0 hvw hxy, fun y _ => ⟨(step_mem h0 hvw h1).1, (step_mem h0 hvw h1).2.trans h1⟩⟩
    have p := (allPos_iff hD hE hstep).mpr (hs ▸ hB.1)
    obtain ⟨row, hr, l, hs'⟩ := hm.there
    have h2 := p.1 row hr
    rw [rowChance_step hs'] at h2
    have h3 : step em v w em = v := by unfold step; simp
    rw [h3] at h2
    linarith [shareAt_step_nonneg (s := em) h0 hvw h1 l]
  have curve : v < 1 → ∀ p b, v < p → p ≤ 1 → 0 < b → ∃ a : ℝ, exp (limLik L D (p, (a, b))) = bestStep D := by
    intro _ p b hp hp1 hb
    have hp0 : 0 < p := v0.trans hp
    obtain ⟨z, hz⟩ := place_of L (t := v / p) (by positivity) (by rw [div_lt_one hp0]; exact hp)
    refine ⟨b * em - z, ?_⟩
    rw [exp_limLik L hD hE (show (p, (b * em - z, b)) ∈ members from ⟨⟨hp0, hp1⟩, hb⟩), ← hs]
    refine shareChance_congr hD hE fun e he => ?_
    obtain rfl := only e he
    unfold memberShare step
    simp only [lt_irrefl, ite_false, ite_true]
    rw [show b * e - (b * e - z) = z by ring, hz]; field_simp
  refine ⟨⟨?_, fun h => ?_⟩, curve⟩
  · rintro ⟨q, hq, h⟩
    obtain ⟨-, f2, -⟩ := level_facts L hD hE hB hm h0 hvw h1 hs hq h
    exact f2 ▸ (share_lt L hq.1 _).2
  · obtain ⟨a, e⟩ := curve h 1 1 h le_rfl one_pos
    exact ⟨(1, (a, 1)), ⟨⟨one_pos, le_rfl⟩, show (0 : ℝ) < 1 from one_pos⟩, e.ge⟩

end Surpyval.LimitedShareLevel

#print axioms Surpyval.LimitedShareLevel.limited_share_three
#print axioms Surpyval.LimitedShareLevel.limited_share_two
#print axioms Surpyval.LimitedShareLevel.limited_share_one
