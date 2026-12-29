import SurpyvalProofs.GammaBetaGompertzLimitedGammaBeta

/-!
# A limited share: no member is level with the best step, on three ages or more

What `docs/proofs/gamma_beta_gompertz.rst` says after Theorem 18: on rows of three ages or more no member of a Gamma, a Beta or a Gompertz with a limited share is level with the best step where no law of any kind is above it, and then there is no best answer. The proof is not that of `limited_share.rst`: a member level with the best step has the same chance as it for every row (else the shares halfway would be better), and at every age some failed row ends (else a lower share there would be better). So the step is at the first age, and the member has one share at all later ages, which no member has.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzLimited

variable {E : Finset ℝ} {rows : List Row} {G G' : ℝ → ℝ}

/-- The ages of a row. -/
def HasAge (x : ℝ) (row : Row) : Prop := match row.seen with
  | .failedAt _ => False
  | .running y => x = y
  | .failedBy y => x = y
  | .failedBetween a b => (x = a ∧ a ≠ 0) ∨ x = b

/-- The unit is known to have failed by `x`, and by no earlier age. -/
def EndsAt (x : ℝ) (row : Row) : Prop := match row.seen with
  | .failedAt _ => False
  | .running _ => False
  | .failedBy y => x = y
  | .failedBetween _ b => x = b

lemma chances_pos (h : ∀ row ∈ rows, Known E row) (hG : Rises E G) (c : 0 < shareChance rows G) : ∀ row ∈ rows, 0 < rowShare G row := by
  intro row hr
  refine lt_of_le_of_ne (rowShare_in (h row hr) hG).1 fun e => ?_
  have : shareChance rows G = 0 := List.prod_eq_zero (List.mem_map.2 ⟨row, hr, by rw [← e, zero_rpow (h row hr).1.1.1.ne']⟩)
  exact c.ne' this

lemma chance_le (h : ∀ row ∈ rows, Known E row) (p : ∀ row ∈ rows, 0 < rowShare G row) (q : ∀ row ∈ rows, rowShare G row ≤ rowShare G' row) : 0 < shareChance rows G ∧ shareChance rows G ≤ shareChance rows G' ∧ ((∃ row ∈ rows, rowShare G row < rowShare G' row) → shareChance rows G < shareChance rows G') := by
  induction rows with
  | nil => simp [shareChance]
  | cons row R ih =>
    obtain ⟨i0, i1, i2⟩ := ih (fun q hq => h q (by simp [hq])) (fun r hr => p r (by simp [hr])) fun r hr => q r (by simp [hr])
    have n0 := (h row (by simp)).1.1.1
    have a := p row (by simp)
    have b := q row (by simp)
    have a' := rpow_pos_of_pos a row.n
    have b' := rpow_le_rpow a.le b n0.le
    change 0 < _ * shareChance R G ∧ _ * shareChance R G ≤ _ * shareChance R G' ∧ (_ → _ * shareChance R G < _ * shareChance R G')
    refine ⟨mul_pos a' i0, mul_le_mul b' i1 i0.le (a'.le.trans b'), ?_⟩
    rintro ⟨r, hr, lt⟩
    rcases List.mem_cons.1 hr with rfl | hr
    · exact mul_lt_mul (rpow_lt_rpow a.le lt n0) i1 i0 (a'.le.trans b')
    · exact mul_lt_mul' b' (i2 ⟨r, hr, lt⟩) i0.le (a'.trans_le b')

lemma log_chance (h : ∀ row ∈ rows, Known E row) (p : ∀ row ∈ rows, 0 < rowShare G row) : log (shareChance rows G) = (rows.map fun row => row.n * log (rowShare G row)).sum := by
  induction rows with
  | nil => simp [shareChance]
  | cons row R ih =>
    have q := (chance_le (G' := G) (fun q hq => h q (by simp [hq])) (fun r hr => p r (List.mem_cons_of_mem _ hr)) fun _ _ => le_rfl).1
    change log (_ * shareChance R G) = _
    rw [log_mul (rpow_pos_of_pos (p row (by simp)) _).ne' q.ne', log_rpow (p row (by simp)), ih (fun q hq => h q (by simp [hq])) fun r hr => p r (by simp [hr])]
    simp

/-- The shares halfway. -/
lemma half_rises (a : Rises E G) (b : Rises E G') : Rises E fun x => (G x + G' x) / 2 :=
  ⟨fun x hx => ⟨by have := (a.1 x hx).1; have := (b.1 x hx).1; positivity, by linarith [(a.1 x hx).2, (b.1 x hx).2]⟩, fun x hx y hy h => by linarith [a.2 x hx y hy h, b.2 x hx y hy h]⟩

lemma half_share (h : ∀ row ∈ rows, Known E row) : ∀ row ∈ rows, rowShare (fun x => (G x + G' x) / 2) row = (rowShare G row + rowShare G' row) / 2 := fun row hr => by
  have k := h row hr
  obtain ⟨seen, l, w, n⟩ := row
  cases seen with
  | failedAt x => exact absurd k.2 id
  | running x => unfold rowShare; ring
  | failedBy x => rfl
  | failedBetween a b => unfold rowShare; simp only; split_ifs <;> ring

/-- Two best choices give every row the same chance. -/
lemma same_share (h : ∀ row ∈ rows, Known E row) (a : Rises E G) (b : Rises E G') {c : ℝ} (c0 : 0 < c) (ea : shareChance rows G = c) (eb : shareChance rows G' = c) (best : ∀ G, Rises E G → shareChance rows G ≤ c) : ∀ row ∈ rows, rowShare G row = rowShare G' row := by
  have pa := chances_pos h a (ea ▸ c0)
  have pb := chances_pos h b (eb ▸ c0)
  have pm : ∀ row ∈ rows, 0 < rowShare (fun x => (G x + G' x) / 2) row := fun row hr => by rw [half_share h row hr]; linarith [pa row hr, pb row hr]
  have m := log_le_log (chance_le (G' := fun x => (G x + G' x) / 2) h pm fun _ _ => le_rfl).1 (best _ (half_rises a b))
  have ha := log_chance h pa
  have hb := log_chance h pb
  rw [log_chance h pm] at m
  rw [ea] at ha
  rw [eb] at hb
  have mid : ∀ row ∈ rows, row.n * log (rowShare G row) + row.n * log (rowShare G' row) ≤ 2 * (row.n * log (rowShare (fun x => (G x + G' x) / 2) row)) ∧ (rowShare G row ≠ rowShare G' row → row.n * log (rowShare G row) + row.n * log (rowShare G' row) < 2 * (row.n * log (rowShare (fun x => (G x + G' x) / 2) row))) := fun row hr => by
    rw [half_share h row hr]
    have n0 := (h row hr).1.1.1
    have x0 := pa row hr
    have y0 := pb row hr
    generalize rowShare G row = x at *
    generalize rowShare G' row = y at *
    have e : (x + y) / 2 = (1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y := by simp only [smul_eq_mul]; ring
    have le := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 x0) (mem_Ioi.2 y0) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
    rw [← e] at le
    simp only [smul_eq_mul] at le
    refine ⟨by nlinarith, fun ne => ?_⟩
    have lt := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 x0) (mem_Ioi.2 y0) ne (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
    rw [← e] at lt
    simp only [smul_eq_mul] at lt
    nlinarith
  intro row hr
  by_contra ne
  have s := List.sum_lt_sum (fun row : Row => row.n * log (rowShare G row) + row.n * log (rowShare G' row)) (fun row => 2 * (row.n * log (rowShare (fun x => (G x + G' x) / 2) row))) (fun r hr => (mid r hr).1) ⟨row, hr, (mid row hr).2 ne⟩
  rw [List.sum_map_add, ← ha, ← hb, List.sum_map_mul_left] at s
  linarith

/-- At every age of the rows some failed row ends, if shares that rise strictly from above 0 are a best choice: else a lower share there would be better. -/
lemma some_ends (h : ∀ row ∈ rows, Known E row) (up : ∀ x ∈ E, ∀ y ∈ E, x < y → G x < G y) (a : Rises E G) (g0 : ∀ x ∈ E, 0 < G x) {c : ℝ} (c0 : 0 < c) (ea : shareChance rows G = c) (best : ∀ G, Rises E G → shareChance rows G ≤ c) {e : ℝ} (he : e ∈ E) (some_age : ∃ row ∈ rows, HasAge e row) : ∃ row ∈ rows, EndsAt e row := by
  by_contra none
  push Not at none
  have pa := chances_pos h a (ea ▸ c0)
  obtain ⟨g, hg, g1, g2⟩ : ∃ g, (∀ x ∈ E, x < e → G x < g) ∧ 0 < g ∧ g < G e := by
    have ev : ∀ᶠ g in 𝓝[<] (G e), (∀ x ∈ E, x < e → G x < g) ∧ 0 < g := by
      refine Filter.Eventually.and ?_ (mem_nhdsWithin_of_mem_nhds (lt_mem_nhds (g0 e he)))
      rw [Finset.eventually_all]
      intro x hx
      by_cases k : x < e
      · filter_upwards [mem_nhdsWithin_of_mem_nhds (lt_mem_nhds (up x hx e he k))] with g hg _ using hg
      · exact Eventually.of_forall fun _ j => absurd j k
    obtain ⟨g, hg, k⟩ := (ev.and self_mem_nhdsWithin).exists
    exact ⟨g, hg.1, hg.2, k⟩
  classical
  let H : ℝ → ℝ := fun x => if x = e then g else G x
  have He : H e = g := ite_eq_left rfl
  have Hn : ∀ x, x ≠ e → H x = G x := fun x k => ite_eq_right k
  have Hle : ∀ x, H x ≤ G x := fun x => by
    by_cases k : x = e
    · rw [k, He]; exact g2.le
    · rw [Hn x k]
  have r : Rises E H := by
    constructor
    · intro x hx
      refine ⟨?_, (Hle x).trans (a.1 x hx).2⟩
      by_cases k : x = e
      · rw [k, He]; exact g1.le
      · rw [Hn x k]; exact (a.1 x hx).1
    · intro x hx y hy hxy
      by_cases k : y = e
      · rw [k, He]
        by_cases j : x = e
        · rw [j, He]
        · rw [Hn x j]; exact (hg x hx (lt_of_le_of_ne (k ▸ hxy) j)).le
      · rw [Hn y k]; exact (Hle x).trans (a.2 x hx y hy hxy)
  have each : ∀ row ∈ rows, rowShare G row ≤ rowShare H row ∧ (HasAge e row → rowShare G row < rowShare H row) := fun row hr => by
    have k := h row hr
    have no := none row hr
    obtain ⟨seen, l, w, n⟩ := row
    cases seen with
    | failedAt x => exact absurd k.2 id
    | running x =>
      change 1 - G x ≤ 1 - H x ∧ (e = x → 1 - G x < 1 - H x)
      exact ⟨by linarith [Hle x], fun j => by rw [← j, He]; linarith⟩
    | failedBy x =>
      change ¬e = x at no
      change G x ≤ H x ∧ (e = x → G x < H x)
      exact ⟨by rw [Hn x (Ne.symm no)], fun j => absurd j no⟩
    | failedBetween x y =>
      change ¬e = y at no
      change (G y - if x = 0 then 0 else G x) ≤ (H y - if x = 0 then 0 else H x) ∧ ((e = x ∧ x ≠ 0) ∨ e = y → (G y - if x = 0 then 0 else G x) < H y - if x = 0 then 0 else H x)
      rw [Hn y (Ne.symm no)]
      refine ⟨by split_ifs <;> linarith [Hle x], ?_⟩
      rintro (⟨j, z⟩ | j)
      · rw [ite_eq_right z, ite_eq_right z, ← j, He]; linarith
      · exact absurd j no
  obtain ⟨row, hr, ha⟩ := some_age
  have := (chance_le h pa fun row hr => (each row hr).1).2.2 ⟨row, hr, (each row hr).2 ha⟩
  linarith [best H r]

/-- The pairs of a step. -/
def Pairs : Set (ℝ × ℝ) := {z | 0 ≤ z.1 ∧ z.1 ≤ z.2 ∧ z.2 ≤ 1}

lemma pairs_compact : IsCompact Pairs := by
  refine (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc (0 : ℝ) 1 ×ˢ Icc (0 : ℝ) 1)).of_isClosed_subset ?_ fun z hz => ⟨⟨hz.1, hz.2.1.trans hz.2.2⟩, hz.1.trans hz.2.1, hz.2.2⟩
  exact (isClosed_le continuous_const continuous_fst).inter ((isClosed_le continuous_fst continuous_snd).inter (isClosed_le continuous_snd continuous_const))

lemma step_cont (h : ∀ row ∈ rows, Known E row) (t : ℝ) : ContinuousOn (fun z : ℝ × ℝ => shareChance rows (step t z.1 z.2)) Pairs := by
  refine Metric.continuousOn_iff.2 fun z hz δ hδ => ?_
  obtain ⟨ε, hε, close⟩ := share_close h hδ
  refine ⟨ε, hε, fun z' hz' hd => ?_⟩
  rw [Real.dist_eq]
  refine close _ _ (step_rises hz'.1 hz'.2.1 hz'.2.2) (step_rises hz.1 hz.2.1 hz.2.2) fun x _ => ?_
  rw [Prod.dist_eq, max_lt_iff, Real.dist_eq, Real.dist_eq] at hd
  unfold step; split_ifs
  · simpa using hε.le
  · exact hd.1.le
  · exact hd.2.le

lemma step_top (h : ∀ row ∈ rows, Known E row) (t : ℝ) : ∃ z ∈ Pairs, ∀ z' ∈ Pairs, shareChance rows (step t z'.1 z'.2) ≤ shareChance rows (step t z.1 z.2) := by
  have c := step_cont h t
  generalize hf : (fun z : ℝ × ℝ => shareChance rows (step t z.1 z.2)) = f at c
  obtain ⟨z, hz, top⟩ := pairs_compact.exists_isMaxOn ⟨(0, 0), le_rfl, le_rfl, zero_le_one⟩ c
  refine ⟨z, hz, fun z' hz' => ?_⟩
  have := top hz'
  rw [← hf] at this; exact this

/-- The best step is there. -/
lemma step_there (h : ∀ row ∈ rows, Known E row) (ne : E.Nonempty) : ∃ t ∈ E, ∃ v w : ℝ, 0 ≤ v ∧ v ≤ w ∧ w ≤ 1 ∧ shareChance rows (step t v w) = stepBest rows E := by
  have one : ∀ t, ∃ v w : ℝ, (0 ≤ v ∧ v ≤ w ∧ w ≤ 1) ∧ ∀ v' w' : ℝ, 0 ≤ v' → v' ≤ w' → w' ≤ 1 → shareChance rows (step t v' w') ≤ shareChance rows (step t v w) := fun t => by
    obtain ⟨z, hz, top⟩ := step_top h t
    exact ⟨z.1, z.2, hz, fun v' w' h1 h2 h3 => top (v', w') ⟨h1, h2, h3⟩⟩
  choose v w hvw top using one
  obtain ⟨t, ht, high⟩ := E.exists_max_image (fun t => shareChance rows (step t (v t) (w t))) ne
  refine ⟨t, ht, v t, w t, (hvw t).1, (hvw t).2.1, (hvw t).2.2, le_antisymm (step_le h ht (hvw t).1 (hvw t).2.1 (hvw t).2.2) (csSup_le ⟨_, t, ht, 0, 0, le_rfl, le_rfl, zero_le_one, rfl⟩ ?_)⟩
  rintro c ⟨t', ht', v', w', h1, h2, h3, rfl⟩
  exact (top t' v' w' h1 h2 h3).trans (high t' ht')

/-- **Three ages or more**: shares that rise strictly from above 0 are never level with the best step, if no shares are above it. -/
lemma three_below (h : ∀ row ∈ rows, Known E row) (ages : ∀ x ∈ E, ∃ row ∈ rows, HasAge x row) (three : 3 ≤ E.card) (S0 : 0 < stepBest rows E) (best : ∀ G, Rises E G → shareChance rows G ≤ stepBest rows E) (up : ∀ x ∈ E, ∀ y ∈ E, x < y → G x < G y) (a : Rises E G) (g0 : ∀ x ∈ E, 0 < G x) : shareChance rows G < stepBest rows E := by
  refine lt_of_le_of_ne (best G a) fun ea => ?_
  obtain ⟨t, ht, v, w, h0, hvw, h1, eb⟩ := step_there h (Finset.card_pos.1 (by omega))
  have b : Rises E (step t v w) := step_rises h0 hvw h1
  have same := same_share h a b S0 ea eb best
  have pb := chances_pos h b (eb ▸ S0)
  have ends : ∀ x ∈ E, ∃ row ∈ rows, EndsAt x row := fun x hx => some_ends h up a g0 S0 ea best hx (ages x hx)
  -- the step is at the first age
  have first : ∀ x ∈ E, t ≤ x := fun x hx => by
    by_contra k
    push Not at k
    obtain ⟨row, hr, e⟩ := ends x hx
    have p := pb row hr
    have q := h row hr
    have z : step t v w x = 0 := ite_eq_left k
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt y => exact e
    | running y => exact e
    | failedBy y =>
      change x = y at e
      subst e
      change 0 < step t v w x at p
      rw [z] at p; exact lt_irrefl _ p
    | failedBetween c d =>
      change x = d at e
      subst e
      change 0 < step t v w x - if c = 0 then 0 else step t v w c at p
      rw [z] at p
      obtain ⟨hc, -⟩ := q.2
      split_ifs at p with c0
      · linarith
      · linarith [(b.1 c (hc.resolve_left c0)).1]
  have start : ∀ (c d : ℝ) (l : ℝ) (r : WithTop ℝ) (n : ℝ), (⟨.failedBetween c d, l, r, n⟩ : Row) ∈ rows → (c = 0 ∨ c ∈ E) ∧ c < d := fun c d l r n hr => ⟨(h _ hr).2.1, (h _ hr).1.1.2.2.2.1⟩
  have Gt : G t = v := by
    obtain ⟨row, hr, e⟩ := ends t ht
    have q := same row hr
    have z : step t v w t = v := by unfold step; rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl]
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt y => exact absurd e id
    | running y => exact absurd e id
    | failedBy y =>
      change t = y at e
      subst e
      change G t = step t v w t at q
      rw [q, z]
    | failedBetween c d =>
      change t = d at e
      subst e
      obtain ⟨hc, lt⟩ := start _ _ _ _ _ hr
      have c0 : c = 0 := hc.resolve_right fun k => absurd (first c k) (not_le.2 lt)
      change (G t - if c = 0 then 0 else G c) = step t v w t - if c = 0 then 0 else step t v w c at q
      rw [ite_eq_left c0, ite_eq_left c0, z] at q; linarith
  have after : ∀ x, t < x → step t v w x = w := fun x k => by unfold step; rw [ite_eq_right (not_lt.2 k.le), ite_eq_right k.ne']
  have later : ∀ x ∈ E, t < x → G x = w := fun x hx k => by
    obtain ⟨row, hr, e⟩ := ends x hx
    have q := same row hr
    have p := pb row hr
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt y => exact absurd e id
    | running y => exact absurd e id
    | failedBy y =>
      change x = y at e
      subst e
      change G x = step t v w x at q
      rw [q, after x k]
    | failedBetween c d =>
      change x = d at e
      subst e
      obtain ⟨hc, lt⟩ := start _ _ _ _ _ hr
      change (G x - if c = 0 then 0 else G c) = step t v w x - if c = 0 then 0 else step t v w c at q
      change 0 < step t v w x - if c = 0 then 0 else step t v w c at p
      rw [after x k] at p q
      by_cases c0 : c = 0
      · rw [ite_eq_left c0, ite_eq_left c0] at q; linarith
      · rw [ite_eq_right c0] at p
        rw [ite_eq_right c0, ite_eq_right c0] at q
        have cE := hc.resolve_left c0
        rcases eq_or_lt_of_le (first c cE) with j | j
        · rw [← j, Gt, show step t v w t = v by unfold step; rw [ite_eq_right (lt_irrefl _), ite_eq_left rfl]] at q; linarith
        · rw [after c j] at p; linarith
  have two : 1 < (E.erase t).card := by rw [Finset.card_erase_of_mem ht]; omega
  obtain ⟨x, hx, y, hy, hxy⟩ := Finset.one_lt_card.1 two
  obtain ⟨x1, x2⟩ := Finset.mem_erase.1 hx
  obtain ⟨y1, y2⟩ := Finset.mem_erase.1 hy
  have ex := later x x2 (lt_of_le_of_ne (first x x2) (Ne.symm x1))
  have ey := later y y2 (lt_of_le_of_ne (first y y2) (Ne.symm y1))
  rcases lt_or_gt_of_ne hxy with k | k
  · linarith [up x x2 y y2 k]
  · linarith [up y y2 x x2 k]

variable {M : Type*} [TopologicalSpace M] {U : Set M} {S : M → ℝ → ℝ}

/-- Any family that gathers and leaves as `Limited` says: no member is level with the best step, and there is no best answer. -/
theorem limited_none_level (F : Limited E U S) (h : ∀ row ∈ rows, Known E row) (ages : ∀ x ∈ E, ∃ row ∈ rows, HasAge x row) (three : 3 ≤ E.card) (S0 : 0 < stepBest rows E) (best : ∀ G, Rises E G → shareChance rows G ≤ stepBest rows E) (d : M → ℝ → ℝ) :
    (∀ p ∈ Ioc (0 : ℝ) 1, ∀ m ∈ U, exp (limLik rows p (d m) (S m)) < stepBest rows E) ∧ ¬∃ p ∈ Ioc (0 : ℝ) 1, ∃ m ∈ U, ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ m' ∈ U, limLik rows p' (d m') (S m') ≤ limLik rows p (d m) (S m) := by
  have a : ∀ p ∈ Ioc (0 : ℝ) 1, ∀ m ∈ U, exp (limLik rows p (d m) (S m)) < stepBest rows E := fun p hp m hm => by
    rw [lik_share F h hp hm]
    refine three_below h ages three S0 best (fun x hx y hy k => mul_lt_mul_of_pos_left (by linarith [F.fall m hm x y (Or.inr hx) hy k]) hp.1) (share_rises F hp hm) fun x hx => mul_pos hp.1 ?_
    have := F.fall m hm 0 x (Or.inl rfl) hx (F.pos x hx)
    rw [F.start m hm] at this; linarith
  refine ⟨a, fun k => ?_⟩
  obtain ⟨p, hp, m, hm, l⟩ := (limited_iff F h d).1 k
  exact absurd l (not_le.2 (a p hp m hm))

open GammaDirectLaw GammaBetaGompertzBetaLaw GammaBetaGompertzBetaWays in
/-- **After Theorem 18** of gamma_beta_gompertz.rst, for the Gamma. A limited share, no failed row an exact failure, rows of three ages `E` or more. If a step has a likelihood above 0 and no law of any kind (no shares between 0 and 1 that do not fall) has one above that of the best step, every member is below it, and there is no best answer. -/
theorem gamma_limited_three_ages (h : ∀ row ∈ rows, Known E row) (ages : ∀ x ∈ E, ∃ row ∈ rows, HasAge x row) (three : 3 ≤ E.card) (S0 : 0 < stepBest rows E) (best : ∀ G, Rises E G → shareChance rows G ≤ stepBest rows E) (pos : ∀ x ∈ E, 0 < x) :
    (∀ p ∈ Ioc (0 : ℝ) 1, ∀ k r, 0 < k → 0 < r → exp (limLik rows p (gammaDens k r) (gammaSurv k r)) < stepBest rows E) ∧
      ¬∃ p ∈ Ioc (0 : ℝ) 1, ∃ k r, 0 < k ∧ 0 < r ∧ ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ k' r', 0 < k' → 0 < r' → limLik rows p' (gammaDens k' r') (gammaSurv k' r') ≤ limLik rows p (gammaDens k r) (gammaSurv k r) := by
  have ne : E.Nonempty := Finset.card_pos.1 (by omega)
  have a := (limited_none_level (gamma_limited ne pos) h ages three S0 best fun p => gammaDens (exp p.1) (exp (p.1 - p.2))).1
  have b : ∀ p ∈ Ioc (0 : ℝ) 1, ∀ k r, 0 < k → 0 < r → exp (limLik rows p (gammaDens k r) (gammaSurv k r)) < stepBest rows E := fun p hp k r hk hr => by
    have := a p hp (log k, log k - log r) (mem_univ _)
    simpa only [sub_sub_cancel, exp_log hk, exp_log hr] using this
  refine ⟨b, fun q => ?_⟩
  obtain ⟨p, hp, k, r, hk, hr, l⟩ := (gamma_limited_iff ne pos h).1 q
  exact absurd l (not_le.2 (b p hp k r hk hr))

/-- **After Theorem 18** of gamma_beta_gompertz.rst, for the Gompertz. -/
theorem gompertz_limited_three_ages (h : ∀ row ∈ rows, Known E row) (ages : ∀ x ∈ E, ∃ row ∈ rows, HasAge x row) (three : 3 ≤ E.card) (S0 : 0 < stepBest rows E) (best : ∀ G, Rises E G → shareChance rows G ≤ stepBest rows E) (pos : ∀ x ∈ E, 0 < x) :
    (∀ p ∈ Ioc (0 : ℝ) 1, ∀ b r, 0 < r → exp (limLik rows p (gompDens b r) (gompSurv b r)) < stepBest rows E) ∧
      ¬∃ p ∈ Ioc (0 : ℝ) 1, ∃ b r, 0 < r ∧ ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ b' r', 0 < r' → limLik rows p' (gompDens b' r') (gompSurv b' r') ≤ limLik rows p (gompDens b r) (gompSurv b r) := by
  have ne : E.Nonempty := Finset.card_pos.1 (by omega)
  have a := (limited_none_level (gompertz_limited ne pos) h ages three S0 best fun p => gompDens p.1 (exp p.2)).1
  have b : ∀ p ∈ Ioc (0 : ℝ) 1, ∀ b r, 0 < r → exp (limLik rows p (gompDens b r) (gompSurv b r)) < stepBest rows E := fun p hp b r hr => by
    have := a p hp (b, log r) (mem_univ _)
    simpa only [exp_log hr] using this
  refine ⟨b, fun q => ?_⟩
  obtain ⟨p, hp, k, r, hr, l⟩ := (gompertz_limited_iff ne pos h).1 q
  exact absurd l (not_le.2 (b p hp k r hr))

open GammaBetaGompertzBetaLaw in
/-- **After Theorem 18** of gamma_beta_gompertz.rst, for the Beta, on ages between 0 and 1. -/
theorem beta_limited_three_ages (h : ∀ row ∈ rows, Known E row) (ages : ∀ x ∈ E, ∃ row ∈ rows, HasAge x row) (three : 3 ≤ E.card) (S0 : 0 < stepBest rows E) (best : ∀ G, Rises E G → shareChance rows G ≤ stepBest rows E) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) :
    (∀ p ∈ Ioc (0 : ℝ) 1, ∀ v ∈ Both, exp (limLik rows p (betaDens v.1 v.2) (betaSurv v.1 v.2)) < stepBest rows E) ∧
      ¬∃ p ∈ Ioc (0 : ℝ) 1, ∃ v ∈ Both, ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ v' ∈ Both, limLik rows p' (betaDens v'.1 v'.2) (betaSurv v'.1 v'.2) ≤ limLik rows p (betaDens v.1 v.2) (betaSurv v.1 v.2) :=
  limited_none_level (beta_limited (Finset.card_pos.1 (by omega)) ins) h ages three S0 best fun v => betaDens v.1 v.2

end Surpyval.GammaBetaGompertzLimited

#print axioms Surpyval.GammaBetaGompertzLimited.gamma_limited_three_ages
#print axioms Surpyval.GammaBetaGompertzLimited.gompertz_limited_three_ages
#print axioms Surpyval.GammaBetaGompertzLimited.beta_limited_three_ages
