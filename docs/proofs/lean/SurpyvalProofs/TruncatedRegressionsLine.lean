import SurpyvalProofs.EveryLimit

/-!
# One covariate that is a number

Corollary 10 (a), (b) and (c) of `docs/proofs/truncated_regressions.rst`, for the Weibull (the smallest value's law of the log of the age). The covariate of a row is `zOf r`.

* `line_no_rare_way`: failures in windows without an upper end at two values of it, or at one inside the others, rule out a rare way. `line_best_iff_no_rule`: with a failure at a known age, watched from the
  start, there is then a best answer exactly if no rule explains every row.
* `lineLimit rows z b lam`: the units with the covariate `z` have the rate `lam`, the failures of all others are rare. `line_rare_limits`: where every window has an upper end, the limit of a rare way is this
  one for the largest or the smallest covariate, or that where every failure is rare. `line_best_iff`: there is a best answer exactly if some regression reaches both curves.
* `line_best_of_next`, `line_best_of_all_rare`: the two signs that are enough.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-- The covariate of a row. -/
def zOf (r : PHRow 1) : ℝ := r.z 0

variable {rows : List (PHRow 1)}

lemma atRow_line (r : PHRow 1) (k : ℝ × (Fin 1 → ℝ)) : atRow r k = k.1 + k.2 0 * zOf r := by
  simp [atRow, zOf, dotProduct]

/-! ## (a) -/

/-- **Corollary 10 (a)** of truncated_regressions.rst. Every unit was alive at some age. Units whose window has no upper end failed at two values of the covariate, or at one that is neither the smallest nor the
largest. Then there is no rare way. -/
theorem line_no_rare_way (hA : ∀ r ∈ rows, r.row.StartsInside)
    (hO : (∃ r1 ∈ rows, ∃ r2 ∈ rows, r1.row.EndsOpen ∧ r2.row.EndsOpen ∧ zOf r1 ≠ zOf r2) ∨ ∃ r0 ∈ rows, r0.row.EndsOpen ∧ (∃ r1 ∈ rows, zOf r1 < zOf r0) ∧ ∃ r2 ∈ rows, zOf r0 < zOf r2) :
    ¬∃ kappa, IsRareWay rows kappa := by
  rintro ⟨kappa, h1, h2, r, hr, h3⟩
  simp only [atRow_line] at h1 h2 h3
  have zero : kappa.2 0 = 0 ∧ kappa.1 = 0 := by
    rcases hO with ⟨r1, m1, r2, m2, o1, o2, hne⟩ | ⟨r0, m0, o0, ⟨r1, m1, l1⟩, r2, m2, l2⟩
    · have e1 := le_antisymm (h1 r1 m1 (hA r1 m1)) (h2 r1 m1 o1)
      have e2 := le_antisymm (h1 r2 m2 (hA r2 m2)) (h2 r2 m2 o2)
      have : kappa.2 0 * (zOf r1 - zOf r2) = 0 := by linarith
      rcases mul_eq_zero.1 this with h | h
      · exact ⟨h, by rw [h] at e1; linarith⟩
      · exact absurd (sub_eq_zero.1 h) hne
    · have e0 := le_antisymm (h1 r0 m0 (hA r0 m0)) (h2 r0 m0 o0)
      have k1 := h1 r1 m1 (hA r1 m1)
      have k2 := h1 r2 m2 (hA r2 m2)
      have : kappa.2 0 = 0 := by
        rcases lt_trichotomy (kappa.2 0) 0 with h | h | h
        · nlinarith
        · exact h
        · nlinarith
      exact ⟨this, by rw [this] at e0; linarith⟩
  exact h3 (by rw [zero.1, zero.2]; ring)

/-- A failure at a known age of a unit that was watched from the start rules out a flat way. -/
lemma no_flat_way_of_exact {p : ℕ} {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hs : ∃ r ∈ rows, r.row.l = 0 ∧ ∃ x, r.row.seen = .failedAt x) : ¬∃ theta, IsFlatWay rows theta := by
  obtain ⟨r, hr, hl, x, hx⟩ := hs
  rintro ⟨theta, hw⟩
  obtain ⟨-, -, hk⟩ := h r hr
  rw [hx] at hk
  have hin : r.row.StartsInside := by unfold Row.StartsInside; rw [hx]; exact hk.1
  obtain ⟨w1, -, -, w4⟩ := hw r hr
  obtain ⟨ht, h1⟩ := w1 hin hl
  have := w4 ⟨by unfold Row.EndsInside; rw [hx, ht]; exact WithTop.coe_lt_top x, ht⟩ (Or.inr hin)
  linarith

/-- Two values of the covariate, on units alive at some age: the covariates have full rank. -/
lemma line_rank (hA : ∀ r ∈ rows, r.row.StartsInside) (h2 : ∃ r1 ∈ rows, ∃ r2 ∈ rows, zOf r1 ≠ zOf r2) : FullRank rows := by
  obtain ⟨r1, m1, r2, m2, hne⟩ := h2
  intro c kappa hk
  have e1 := hk r1 m1 (Row.says_of_inside (Or.inl (hA r1 m1)))
  have e2 := hk r2 m2 (Row.says_of_inside (Or.inl (hA r2 m2)))
  simp only [dotProduct, Fin.sum_univ_one] at e1 e2
  have : kappa 0 * (zOf r1 - zOf r2) = 0 := by unfold zOf; linarith
  rcases mul_eq_zero.1 this with h | h
  · refine ⟨by rw [h] at e1; linarith, funext fun j => ?_⟩
    rw [Subsingleton.elim j 0]; exact h
  · exact absurd (sub_eq_zero.1 h) hne

/-- **Corollary 10 (a)**, the second half. -/
theorem line_best_iff_no_rule (h : ∀ r ∈ rows, r.row.Legal) (hA : ∀ r ∈ rows, r.row.StartsInside) (h2 : ∃ r1 ∈ rows, ∃ r2 ∈ rows, zOf r1 ≠ zOf r2)
    (hO : (∃ r1 ∈ rows, ∃ r2 ∈ rows, r1.row.EndsOpen ∧ r2.row.EndsOpen ∧ zOf r1 ≠ zOf r2) ∨ ∃ r0 ∈ rows, r0.row.EndsOpen ∧ (∃ r1 ∈ rows, zOf r1 < zOf r0) ∧ ∃ r2 ∈ rows, zOf r0 < zOf r2)
    (hs : ∃ r ∈ rows, r.row.l = 0 ∧ ∃ x, r.row.seen = .failedAt x) : (∃ a b g, IsPHBest rows a b g) ↔ ¬RuleExplains rows :=
  (ph_best_of_no_way h (line_rank hA h2) (line_no_rare_way hA hO) (no_flat_way_of_exact h hs)).2 (by obtain ⟨r, hr, -, x, hx⟩ := hs; exact ⟨r, hr, x, hx⟩)

/-! ## (b) -/

/-- `z` is the largest covariate of the data (`s = 1`), or the smallest (`s = -1`). -/
def IsEnd (rows : List (PHRow 1)) (s z : ℝ) : Prop := (s = 1 ∨ s = -1) ∧ (∃ r ∈ rows, zOf r = z) ∧ ∀ r ∈ rows, 0 ≤ s * (z - zOf r)

/-- The units with the covariate `z` have the rate `lam` (the hazard `lam * b * age ^ (b - 1)`), and the failures of all others are rare without limit. -/
noncomputable def lineLimit (rows : List (PHRow 1)) (z b lam : ℝ) : ℝ := (rows.map fun r => if zOf r = z then r.row.adds b (b * lam) else r.row.rare b).sum

/-- Every failure is rare without limit. -/
noncomputable def allRare (rows : List (PHRow 1)) (b : ℝ) : ℝ := (rows.map fun r => r.row.rare b).sum

lemma sum_map_congr {l : List (PHRow 1)} {F G : PHRow 1 → ℝ} (h : ∀ r ∈ l, F r = G r) : (l.map F).sum = (l.map G).sum := congrArg List.sum (List.map_congr_left h)

/-- **Corollary 10 (b)** of truncated_regressions.rst: the three limits. Every unit was alive at some age. -/
theorem line_rare_limits (hA : ∀ r ∈ rows, r.row.StartsInside) {kappa k : ℝ × (Fin 1 → ℝ)} {b : ℝ} (hb : 0 < b) (hw : IsRareWay rows kappa) :
    rareLimit rows kappa k b = allRare rows b ∨ ∃ s z lam, IsEnd rows s z ∧ 0 < lam ∧ rareLimit rows kappa k b = lineLimit rows z b lam := by
  obtain ⟨h1, -, r1, m1, h3⟩ := hw
  have h1 : ∀ r ∈ rows, kappa.1 + kappa.2 0 * zOf r ≤ 0 := fun r hr => by rw [← atRow_line]; exact h1 r hr (hA r hr)
  rw [atRow_line] at h3
  by_cases h0 : ∃ r0 ∈ rows, kappa.1 + kappa.2 0 * zOf r0 = 0
  · right
    obtain ⟨r0, m0, e0⟩ := h0
    have hk : kappa.2 0 ≠ 0 := fun h => h3 (by rw [h] at e0 ⊢; linarith)
    have iff : ∀ r, kappa.1 + kappa.2 0 * zOf r = 0 ↔ zOf r = zOf r0 := fun r => by
      constructor
      · intro e
        have : kappa.2 0 * (zOf r - zOf r0) = 0 := by linarith
        exact sub_eq_zero.1 ((mul_eq_zero.1 this).resolve_left hk)
      · intro e; rw [e]; exact e0
    have same : rareLimit rows kappa k b = lineLimit rows (zOf r0) b (exp (k.1 + k.2 0 * zOf r0) / b) := by
      unfold rareLimit lineLimit
      refine sum_map_congr fun r hr => ?_
      rw [atRow_line, atRow_line]
      by_cases e : zOf r = zOf r0
      · rw [ite_eq_left ((iff r).2 e), ite_eq_left e, e, mul_div_cancel₀ _ hb.ne']
      · rw [ite_eq_right fun h => e ((iff r).1 h), ite_eq_right e, ite_eq_left (lt_of_le_of_ne (h1 r hr) fun h => e ((iff r).1 h))]
    rcases lt_or_gt_of_ne hk with hk | hk
    · refine ⟨-1, zOf r0, _, ⟨Or.inr rfl, ⟨r0, m0, rfl⟩, fun r hr => ?_⟩, by positivity, same⟩
      have := h1 r hr
      nlinarith
    · refine ⟨1, zOf r0, _, ⟨Or.inl rfl, ⟨r0, m0, rfl⟩, fun r hr => ?_⟩, by positivity, same⟩
      have := h1 r hr
      nlinarith
  · left
    push Not at h0
    unfold rareLimit allRare
    refine sum_map_congr fun r hr => ?_
    rw [atRow_line, ite_eq_right (h0 r hr), ite_eq_left (lt_of_le_of_ne (h1 r hr) (h0 r hr))]

/-- The other way round: each of these is the limit of a rare way, where the covariate takes two values and no window is without an upper end. -/
lemma lineLimit_is_way (hO : ∀ r ∈ rows, ¬r.row.EndsOpen) (h2 : ∃ r1 ∈ rows, ∃ r2 ∈ rows, zOf r1 ≠ zOf r2) {s z b lam : ℝ} (he : IsEnd rows s z) (hb : 0 < b) (hlam : 0 < lam) :
    ∃ kappa k, IsRareWay rows kappa ∧ lineLimit rows z b lam = rareLimit rows kappa k b := by
  obtain ⟨hs, -, he⟩ := he
  have hs0 : s ≠ 0 := by rcases hs with h | h <;> rw [h] <;> norm_num
  have e : ∀ r, atRow r (-(s * z), fun _ => s) = -(s * (z - zOf r)) := fun r => by rw [atRow_line]; ring
  have iff : ∀ r, -(s * (z - zOf r)) = 0 ↔ zOf r = z := fun r => by
    rw [neg_eq_zero, mul_eq_zero, or_iff_right hs0, sub_eq_zero, eq_comm]
  refine ⟨(-(s * z), fun _ => s), (log (b * lam), 0), ⟨fun r hr _ => ?_, fun r hr ho => absurd ho (hO r hr), ?_⟩, ?_⟩
  · rw [e]; linarith [he r hr]
  · obtain ⟨r1, m1, r2, m2, hne⟩ := h2
    by_cases h1 : zOf r1 = z
    · exact ⟨r2, m2, by rw [e]; exact fun h => hne (h1.trans ((iff r2).1 h).symm)⟩
    · exact ⟨r1, m1, by rw [e]; exact fun h => h1 ((iff r1).1 h)⟩
  · unfold rareLimit lineLimit
    refine sum_map_congr fun r hr => ?_
    rw [e, atRow_line r (log (b * lam), 0)]
    by_cases h : zOf r = z
    · rw [ite_eq_left h, ite_eq_left ((iff r).2 h)]; simp [exp_log (mul_pos hb hlam)]
    · rw [ite_eq_right h, ite_eq_right fun h' => h ((iff r).1 h'), ite_eq_left (lt_of_le_of_ne (by linarith [he r hr]) fun h' => h ((iff r).1 h'))]

/-- A row whose unit did not fail in a window without an end: at a small rate it adds what it adds in the limit, and the rate times `middles`, and what is smaller. -/
lemma rare_slope {row : Row} (h : row.Legal) (ho : ¬row.EndsOpen) {b : ℝ} (hb : 0 < b) :
    Tendsto (fun lam => (row.adds b (b * lam) - row.rare b) / lam) (𝓝[>] 0) (𝓝 (row.middles b)) := by
  have same : ∀ lam, 0 < lam → row.adds b (b * lam) = row.logLik (scaleAt b lam) b := fun lam hl => by
    have := Row.adds_eq h (w := log (b * lam)) hb
    rw [exp_log (mul_pos hb hl)] at this
    rw [← this]
    show row.logLik (scaleAt b (exp (log (b * lam)) / b)) b = _
    rw [exp_log (mul_pos hb hl), mul_div_cancel_left₀ _ hb.ne']
  set f : ℝ → ℝ := fun lam => if lam = 0 then row.rare b else row.logLik (scaleAt b lam) b with hf
  have f0 : f 0 = row.rare b := ite_eq_left rfl
  have fp : ∀ lam, 0 < lam → f lam = row.logLik (scaleAt b lam) b := fun lam hl => ite_eq_right hl.ne'
  have pos : ∀ᶠ lam : ℝ in 𝓝[>] 0, 0 < lam := self_mem_nhdsWithin
  have cont : ContinuousWithinAt f (Ioi 0) 0 := by
    have k : Tendsto (fun lam : ℝ => ((log (b * lam) : ℝ) : EReal)) (𝓝[>] 0) (𝓝 ⊥) := by
      refine EReal.tendsto_coe_nhds_bot_iff.2 (tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, pos.mono fun lam hl => mul_pos hb hl⟩))
      have := (continuous_const_mul b).tendsto (0 : ℝ)
      rw [mul_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    have := Row.middle_limit (U := 𝓝[>] (0 : ℝ)) (b := fun _ => b) h tendsto_const_nhds (Eventually.of_forall fun _ => hb) hb.le (Or.inr hb) k (fun _ => bot_ne_top) (fun h => absurd h ho)
    unfold ContinuousWithinAt
    rw [f0]
    have e : row.middleValue b ⊥ = row.rare b := ite_eq_left rfl
    rw [e] at this
    refine this.congr' (pos.mono fun lam hl => ?_)
    rw [exp_log (mul_pos hb hl), same lam hl, fp lam hl]
  have der : ∀ lam, 0 < lam → HasDerivAt f (row.rateSlopeAt b lam) lam := fun lam hl =>
    (Row.hasDeriv_logLik h hb hl).congr_of_eventuallyEq ((lt_mem_nhds hl).mono fun x hx => fp x hx)
  obtain ⟨up, D, hD, low⟩ := Row.slope_near h ho hb
  have slope : Tendsto (fun lam => row.rateSlopeAt b lam) (𝓝[>] 0) (𝓝 (row.middles b)) := by
    have k1 : Tendsto (fun lam : ℝ => row.middles b - row.n * (D ^ 2 * lam)) (𝓝[>] 0) (𝓝 (row.middles b)) := by
      have : Continuous fun lam : ℝ => row.middles b - row.n * (D ^ 2 * lam) := by fun_prop
      have := this.tendsto 0
      simp only [mul_zero, sub_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    have k2 : ∀ᶠ lam : ℝ in 𝓝[>] 0, D * lam ≤ 1 := by
      have : Continuous fun lam : ℝ => D * lam := by fun_prop
      have := this.tendsto 0
      rw [mul_zero] at this
      exact ((this.eventually_le_const one_pos).filter_mono nhdsWithin_le_nhds)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' k1 tendsto_const_nhds ?_ (pos.mono fun lam hl => up lam hl)
    filter_upwards [pos, k2] with lam hl h2 using low lam hl h2
  have key := hasDerivWithinAt_Ici_of_tendsto_deriv (s := Ioi 0) (fun x hx => (der x hx).differentiableAt.differentiableWithinAt) cont self_mem_nhdsWithin
    (slope.congr' (pos.mono fun lam hl => (der lam hl).deriv.symm))
  have key := (hasDerivWithinAt_iff_tendsto_slope' (fun h => lt_irrefl (0 : ℝ) h)).1 (key.mono Ioi_subset_Ici_self)
  refine key.congr' (pos.mono fun lam hl => ?_)
  simp only
  rw [slope_def_field, sub_zero, f0, fp lam hl, same lam hl]

/-- The limit where every failure is rare is no more than a bound of the curve of one end. -/
lemma allRare_le (h : ∀ r ∈ rows, r.row.Legal) (hO : ∀ r ∈ rows, ¬r.row.EndsOpen) {z b c : ℝ} (hb : 0 < b) (hc : ∀ lam, 0 < lam → lineLimit rows z b lam ≤ c) : allRare rows b ≤ c := by
  have pos : ∀ᶠ lam : ℝ in 𝓝[>] 0, 0 < lam := self_mem_nhdsWithin
  have lim : Tendsto (fun lam => lineLimit rows z b lam) (𝓝[>] 0) (𝓝 (allRare rows b)) := by
    unfold lineLimit allRare
    refine tendsto_list_sum rows fun r hr => ?_
    by_cases hz : zOf r = z
    · simp only [ite_eq_left hz]
      have k := (rare_slope (h r hr) (hO r hr) hb).mul (tendsto_id.mono_left nhdsWithin_le_nhds : Tendsto (fun lam : ℝ => lam) (𝓝[>] 0) (𝓝 0))
      rw [mul_zero] at k
      have := k.add_const (r.row.rare b)
      rw [zero_add] at this
      refine this.congr' (pos.mono fun lam hl => ?_)
      simp only [id]
      rw [div_mul_cancel₀ _ (ne_of_gt hl)]; ring
    · simp only [ite_eq_right hz]; exact tendsto_const_nhds
  exact le_of_tendsto lim (pos.mono hc)

/-- **Corollary 10 (b)** of truncated_regressions.rst. Every unit was alive at some age and is seen through a window with an upper end, the covariate takes two values or more, there is no flat way, and no rule
explains every row. There is a best answer exactly if some regression is at least as high as the two curves, that of the largest and that of the smallest covariate, at every shape and rate. -/
theorem line_best_iff (h : ∀ r ∈ rows, r.row.Legal) (hA : ∀ r ∈ rows, r.row.StartsInside) (hO : ∀ r ∈ rows, r.row.r ≠ ⊤) (h2 : ∃ r1 ∈ rows, ∃ r2 ∈ rows, zOf r1 ≠ zOf r2)
    (hf : ¬∃ theta, IsFlatWay rows theta) (hr : ¬RuleExplains rows) :
    (∃ a b g, IsPHBest rows a b g) ↔ ∃ a b g, 0 < a ∧ 0 < b ∧ ∀ s z b' lam, IsEnd rows s z → 0 < b' → 0 < lam → lineLimit rows z b' lam ≤ phLogLik rows a b g := by
  have hO : ∀ r ∈ rows, ¬r.row.EndsOpen := fun r hr ho => hO r hr ho.2
  rw [ph_best_iff_reaches_every_limit h (line_rank hA h2)]
  constructor
  · rintro ⟨-, a, b, g, ha, hb, hup⟩
    refine ⟨a, b, g, ha, hb, fun s z b' lam he hb' hl => ?_⟩
    obtain ⟨kappa, k, hw, e⟩ := lineLimit_is_way hO h2 he hb' hl
    exact hup _ (Or.inl ⟨kappa, k, b', hb', hw, e⟩)
  · classical
    rintro ⟨a, b, g, ha, hb, hup⟩
    refine ⟨fun h => absurd h hr, a, b, g, ha, hb, ?_⟩
    rintro v (⟨kappa, k, b', hb', hw, rfl⟩ | ⟨theta, k, hw, -⟩ | ⟨gamma, k, hw, -⟩)
    · rcases line_rare_limits hA (k := k) hb' hw with e | ⟨s, z, lam, he, hl, e⟩
      · rw [e]
        -- the largest covariate
        have hne : rows ≠ [] := by obtain ⟨r1, m1, -⟩ := h2; exact List.ne_nil_of_mem m1
        obtain ⟨r0, m0, hm⟩ := rows.toFinset.exists_max_image zOf (by obtain ⟨r1, m1, -⟩ := h2; exact ⟨r1, List.mem_toFinset.2 m1⟩)
        refine allRare_le h hO (z := zOf r0) hb' fun lam hl => hup 1 _ b' lam ⟨Or.inl rfl, ⟨r0, List.mem_toFinset.1 m0, rfl⟩, fun r hr => ?_⟩ hb' hl
        have := hm r (List.mem_toFinset.2 hr)
        linarith
      · rw [e]; exact hup s z b' lam he hb' hl
    · exact absurd ⟨theta, hw⟩ hf
    · exact absurd ⟨gamma.1, gamma.2, hw⟩ hr

/-! ## (c) -/

/-- What the rows add at the shape `b` with the rate `exp (w z)` for the covariate `z`, on a line. -/
lemma line_member (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) (c d : ℝ) :
    ∃ a g, 0 < a ∧ phLogLik rows a b g = (rows.map fun r => r.row.adds b (b * exp (c + d * zOf r))).sum := by
  refine ⟨scaleOf (b, log b + c), fun _ => d, scaleOf_pos (p := (b, log b + c)) hb, ?_⟩
  have := phLogLik_eq_adds h (e := (b, log b + c, fun _ => d)) hb
  rw [this]
  unfold allAdds
  refine sum_map_congr fun r hr => ?_
  rw [atRow_line, show log b + c + d * zOf r = log b + (c + d * zOf r) by ring, exp_add, exp_log hb]

/-- **Corollary 10 (c)** of truncated_regressions.rst, the first sign. At the shape `b` and a rate `lam` above 0 the curve of one end is as high as both curves are anywhere, and the `middles` of the units with
the next covariate, `z'`, add up to more than 0. Then there is a best answer. -/
theorem line_best_of_next (h : ∀ r ∈ rows, r.row.Legal) (hA : ∀ r ∈ rows, r.row.StartsInside) (hO : ∀ r ∈ rows, r.row.r ≠ ⊤) (hf : ¬∃ theta, IsFlatWay rows theta) (hr : ¬RuleExplains rows)
    {s z z' b lam : ℝ} (he : IsEnd rows s z) (hb : 0 < b) (hlam : 0 < lam) (hmax : ∀ s1 z1 b1 lam1, IsEnd rows s1 z1 → 0 < b1 → 0 < lam1 → lineLimit rows z1 b1 lam1 ≤ lineLimit rows z b lam)
    (hz : z' ≠ z) (hz' : ∃ r ∈ rows, zOf r = z') (hnext : ∀ r ∈ rows, zOf r ≠ z → s * (z - z') ≤ s * (z - zOf r)) (hG : 0 < (rows.map fun r => if zOf r = z' then r.row.middles b else 0).sum) :
    ∃ a b g, IsPHBest rows a b g := by
  have hO' : ∀ r ∈ rows, ¬r.row.EndsOpen := fun r hr ho => hO r hr ho.2
  obtain ⟨hs, ⟨r0, m0, e0⟩, hs0⟩ := id he
  obtain ⟨r1, m1, e1⟩ := hz'
  have h2 : ∃ r1 ∈ rows, ∃ r2 ∈ rows, zOf r1 ≠ zOf r2 := ⟨r1, m1, r0, m0, by rw [e1, e0]; exact hz⟩
  rw [line_best_iff h hA hO h2 hf hr]
  have hsne : s ≠ 0 := by rcases hs with h | h <;> rw [h] <;> norm_num
  have far : ∀ r ∈ rows, zOf r ≠ z → 0 < s * (z - zOf r) := fun r hr hne => lt_of_le_of_ne (hs0 r hr) fun h => by
    rcases mul_eq_zero.1 h.symm with h | h
    · exact hsne h
    · exact hne (sub_eq_zero.1 h).symm
  set D := s * (z - z') with hD
  have hDpos : 0 < D := by have := far r1 m1 (by rw [e1]; exact hz); rwa [e1] at this
  -- the line that has the rate `lam` at the end and falls towards the others with the slope `T`
  have lim : Tendsto (fun T : ℝ => (rows.map fun r => (if zOf r = z then 0 else r.row.adds b (b * (lam * exp (-(T * (s * (z - zOf r)))))) - r.row.rare b) * exp (T * D)).sum) atTop
      (𝓝 (rows.map fun r => if zOf r = z' then r.row.middles b * lam else 0).sum) := by
    refine tendsto_list_sum rows fun r hr => ?_
    by_cases hrz : zOf r = z
    · simp only [ite_eq_left hrz, zero_mul]
      rw [ite_eq_right (by rw [hrz]; exact hz.symm)]; exact tendsto_const_nhds
    · simp only [ite_eq_right hrz]
      have hd := far r hr hrz
      have small : Tendsto (fun T : ℝ => lam * exp (-(T * (s * (z - zOf r))))) atTop (𝓝[>] 0) := by
        refine tendsto_nhdsWithin_iff.2 ⟨?_, Eventually.of_forall fun T => mul_pos hlam (exp_pos _)⟩
        have := (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hd)).const_mul lam
        rw [mul_zero] at this; exact this
      have k := (rare_slope (h r hr) (hO' r hr) hb).comp small
      by_cases hrz' : zOf r = z'
      · rw [ite_eq_left hrz']
        refine (k.mul_const lam).congr fun T => ?_
        have e : exp (-(T * (s * (z - zOf r)))) * exp (T * D) = 1 := by rw [hrz', ← hD, ← exp_add]; simp
        simp only [Function.comp]
        rw [div_mul_eq_mul_div, div_eq_iff (mul_pos hlam (exp_pos _)).ne']
        linear_combination (-(r.row.adds b (b * (lam * exp (-(T * (s * (z - zOf r)))))) - r.row.rare b) * lam) * e
      · rw [ite_eq_right hrz']
        have hd' : 0 < s * (z - zOf r) - D := by
          refine sub_pos.2 (lt_of_le_of_ne (hnext r hr hrz) fun h => hrz' ?_)
          have := mul_left_cancel₀ hsne h
          linarith
        have k2 := (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const hd')).const_mul lam
        rw [mul_zero] at k2
        have k3 := k.mul k2
        rw [mul_zero] at k3
        refine k3.congr fun T => ?_
        simp only [Function.comp, id]
        have e : lam * exp (-(T * (s * (z - zOf r) - D))) = lam * exp (-(T * (s * (z - zOf r)))) * exp (T * D) := by rw [mul_assoc, ← exp_add]; ring_nf
        rw [e, ← mul_assoc, div_mul_cancel₀ _ (mul_pos hlam (exp_pos _)).ne']
  have hpos : 0 < (rows.map fun r => if zOf r = z' then r.row.middles b * lam else 0).sum := by
    have : (rows.map fun r => if zOf r = z' then r.row.middles b * lam else 0).sum = (rows.map fun r => if zOf r = z' then r.row.middles b else 0).sum * lam := by
      rw [← List.sum_map_mul_right]
      refine sum_map_congr fun r _ => ?_
      split_ifs <;> ring
    rw [this]; exact mul_pos hG hlam
  obtain ⟨T, hT⟩ := (lim.eventually_const_lt hpos).exists
  obtain ⟨a, g, ha, e⟩ := line_member h hb (log lam - T * s * z) (T * s)
  refine ⟨a, b, g, ha, hb, fun s1 z1 b1 lam1 he1 hb1 hl1 => (hmax s1 z1 b1 lam1 he1 hb1 hl1).trans ?_⟩
  rw [List.sum_map_mul_right] at hT
  have hT := (mul_pos_iff_of_pos_right (exp_pos _)).1 hT
  have split : phLogLik rows a b g = lineLimit rows z b lam + (rows.map fun r => if zOf r = z then 0 else r.row.adds b (b * (lam * exp (-(T * (s * (z - zOf r)))))) - r.row.rare b).sum := by
    rw [e]; unfold lineLimit
    rw [← List.sum_map_add]
    refine sum_map_congr fun r _ => ?_
    have e2 : exp (log lam - T * s * z + T * s * zOf r) = lam * exp (-(T * (s * (z - zOf r)))) := by
      rw [show log lam - T * s * z + T * s * zOf r = log lam + -(T * (s * (z - zOf r))) by ring, exp_add, exp_log hlam]
    rw [e2]
    by_cases hrz : zOf r = z
    · rw [ite_eq_left hrz, ite_eq_left hrz, hrz]; simp
    · rw [ite_eq_right hrz, ite_eq_right hrz]; ring
  linarith

/-- **Corollary 10 (c)**, the second sign. The highest value of both curves is that where every failure is rare, at the shape `b`, and for some number `c` the `middles`, each times `exp (c z)`, add up to more than
0. Then there is a best answer. -/
theorem line_best_of_all_rare (h : ∀ r ∈ rows, r.row.Legal) (hA : ∀ r ∈ rows, r.row.StartsInside) (hO : ∀ r ∈ rows, r.row.r ≠ ⊤) (h2 : ∃ r1 ∈ rows, ∃ r2 ∈ rows, zOf r1 ≠ zOf r2)
    (hf : ¬∃ theta, IsFlatWay rows theta) (hr : ¬RuleExplains rows) {b c : ℝ} (hb : 0 < b)
    (hmax : ∀ s1 z1 b1 lam1, IsEnd rows s1 z1 → 0 < b1 → 0 < lam1 → lineLimit rows z1 b1 lam1 ≤ allRare rows b) (hG : 0 < (rows.map fun r => r.row.middles b * exp (c * zOf r)).sum) :
    ∃ a b g, IsPHBest rows a b g := by
  have hO' : ∀ r ∈ rows, ¬r.row.EndsOpen := fun r hr ho => hO r hr ho.2
  rw [line_best_iff h hA hO h2 hf hr]
  have lim : Tendsto (fun T : ℝ => (rows.map fun r => (r.row.adds b (b * exp (-T + c * zOf r)) - r.row.rare b) * exp T).sum) atTop (𝓝 (rows.map fun r => r.row.middles b * exp (c * zOf r)).sum) := by
    refine tendsto_list_sum rows fun r hr => ?_
    have small : Tendsto (fun T : ℝ => exp (-T + c * zOf r)) atTop (𝓝[>] 0) :=
      tendsto_nhdsWithin_iff.2 ⟨tendsto_exp_atBot.comp (tendsto_atBot_add_const_right _ _ tendsto_neg_atTop_atBot), Eventually.of_forall fun T => exp_pos _⟩
    refine (((rare_slope (h r hr) (hO' r hr) hb).comp small).mul_const (exp (c * zOf r))).congr fun T => ?_
    simp only [Function.comp]
    have e : exp (-T + c * zOf r) * exp T = exp (c * zOf r) := by rw [← exp_add]; ring_nf
    rw [div_mul_eq_mul_div, div_eq_iff (exp_pos _).ne', ← e]; ring
  obtain ⟨T, hT⟩ := (lim.eventually_const_lt hG).exists
  obtain ⟨a, g, ha, e⟩ := line_member h hb (-T) c
  refine ⟨a, b, g, ha, hb, fun s1 z1 b1 lam1 he1 hb1 hl1 => (hmax s1 z1 b1 lam1 he1 hb1 hl1).trans ?_⟩
  rw [List.sum_map_mul_right] at hT
  have hT := (mul_pos_iff_of_pos_right (exp_pos _)).1 hT
  have split : (rows.map fun r => r.row.adds b (b * exp (-T + c * zOf r)) - r.row.rare b).sum = phLogLik rows a b g - allRare rows b := by
    rw [e, allRare, eq_sub_iff_add_eq, ← List.sum_map_add]
    exact sum_map_congr fun r _ => by ring
  linarith

#print axioms line_best_iff_no_rule
#print axioms line_rare_limits
#print axioms line_best_iff
#print axioms line_best_of_next
#print axioms line_best_of_all_rare

end Surpyval
