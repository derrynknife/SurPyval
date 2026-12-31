import SurpyvalProofs.OffsetRows

/-!
# A Weibull with an offset has no best answer where the first failure has a known age

**Theorem 5** of `docs/proofs/offsets_mixtures.rst` for a Weibull, on rows of every kind: failures at known ages, units still running, units
found failed by an age or between two, with windows that start and end. A unit failed at the known age `x1`, and no unit is known to have
failed before it. (A unit still running in a window with an end is known to fail by that end.) Then the log-likelihood goes to infinity
as the offset comes to `x1`, with any scale and a small enough shape held (`offset_climbs`), so there is no upper limit
(`offset_no_limit`) and no best Weibull with an offset (`offset_no_best`).
-/

open Real Set Filter Topology

namespace Surpyval

/-- The weight of the row's failures at the known age `x1`. -/
noncomputable def OffsetRow.failedAtFirst (x1 : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => if x = x1 then row.n else 0
  | _ => 0

open Classical in
/-- The weight of the row's units that are known to have failed by `x1`, but not at which age. -/
noncomputable def OffsetRow.failedByFirst (x1 : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt _ => 0
  | _ => if row.knownBy = x1 then row.n else 0

lemma first_known {row : OffsetRow} {x1 : ℝ} (hs : ∀ x, row.seen ≠ .failedAt x) :
    row.failedAtFirst x1 = 0 ∧ (row.knownBy = x1 → row.failedByFirst x1 = row.n) ∧ (row.knownBy ≠ x1 → row.failedByFirst x1 = 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  unfold OffsetRow.failedAtFirst OffsetRow.failedByFirst
  cases seen with
  | failedAt x => exact absurd rfl (hs x)
  | running x => exact ⟨rfl, fun h => ite_eq_left h, fun h => ite_eq_right h⟩
  | failedBy x => exact ⟨rfl, fun h => ite_eq_left h, fun h => ite_eq_right h⟩
  | failedBetween a b => exact ⟨rfl, fun h => ite_eq_left h, fun h => ite_eq_right h⟩

section Row

variable {x1 alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta)
include ha hb

omit ha in
lemma surv_continuous (t : ℝ) (x1 : ℝ) :
    Tendsto (fun g => (offsetWeibull g alpha beta).sf t) (𝓝[<] x1) (𝓝 ((offsetWeibull x1 alpha beta).sf t)) := by
  simp only [sf_less hb]
  unfold surv
  have h1 : Tendsto (fun g : ℝ => max (t - g) 0 / alpha) (𝓝[<] x1) (𝓝 (max (t - x1) 0 / alpha)) :=
    (((tendsto_const_nhds.sub tendsto_id).max tendsto_const_nhds).div_const alpha).mono_left nhdsWithin_le_nhds
  exact (h1.rpow_const (Or.inr hb.le)).neg.rexp

omit ha hb in
lemma sf_low {x1 t : ℝ} (h : t ≤ x1) : (offsetWeibull x1 alpha beta).sf t = 1 := by simp [offsetWeibull, h]

lemma sf_falls {x1 s t : ℝ} (hst : s < t) (ht : x1 < t) :
    (offsetWeibull x1 alpha beta).sf t < (offsetWeibull x1 alpha beta).sf s := by
  rw [sf_less hb, sf_less hb]
  exact surv_lt ha hb (le_max_right _ _) (lt_max_of_lt_left (max_lt (by linarith) (by linarith)))

omit ha hb in
/-- A chance with a limit above 0 has a log that is bounded below in the end. -/
lemma log_from_below {F : Filter ℝ} {f : ℝ → ℝ} {y : ℝ} (h : Tendsto f F (𝓝 y)) (hy : 0 < y) : ∃ C, ∀ᶠ g in F, -C ≤ log (f g) :=
  ⟨-(log y - 1), ((h.log hy.ne').eventually_const_lt (sub_one_lt _)).mono fun g hg => by linarith⟩

/-- A range that ends at `x1`, once the offset is past its start. -/
lemma log_range_first : ∃ C, ∀ᶠ g in 𝓝[<] x1, -(beta * -log (x1 - g)) - C ≤ log (1 - (offsetWeibull g alpha beta).sf x1) := by
  refine ⟨beta * log alpha + log 2, ?_⟩
  have near : ∀ᶠ g in 𝓝[<] x1, x1 - alpha < g := nhdsWithin_le_nhds (lt_mem_nhds (by linarith))
  filter_upwards [near, self_mem_nhdsWithin] with g h1 h2
  have h2 : 0 < x1 - g := sub_pos.mpr h2
  have hq : 0 < (x1 - g) / alpha := by positivity
  set y := ((x1 - g) / alpha) ^ beta with hy
  have y0 : 0 < y := rpow_pos_of_pos hq _
  have y1 : y ≤ 1 := rpow_le_one hq.le ((div_le_one ha).mpr (by linarith)) hb.le
  have h3 : y / 2 ≤ 1 - exp (-y) := by
    have h4 : exp (-y) ≤ (1 + y)⁻¹ := by
      rw [exp_neg]; exact inv_anti₀ (by positivity) (by linarith [add_one_le_exp y])
    have h5 : (1 + y)⁻¹ ≤ 1 - y / 2 := by
      rw [inv_le_iff_one_le_mul₀ (by positivity)]; nlinarith
    linarith
  have e : (offsetWeibull g alpha beta).sf x1 = exp (-y) := by
    rw [sf_less hb, max_eq_left h2.le]; rfl
  rw [e]
  refine le_trans (le_of_eq ?_) (log_le_log (by positivity) h3)
  rw [log_div y0.ne' two_ne_zero, hy, log_rpow hq, log_div h2.ne' ha.ne']; ring

/-- What a row adds is in the end at least its share of the climb, less a constant. -/
lemma row_climbs {row : OffsetRow} (h : row.Legal) (h1 : (x1 : WithTop ℝ) ≤ row.knownBy) :
    ∃ C, ∀ᶠ g in 𝓝[<] x1, ((1 - beta) * row.failedAtFirst x1 - beta * row.failedByFirst x1) * -log (x1 - g) - C ≤
      row.logLik (offsetWeibull g alpha beta) := by
  classical
  -- the window only helps, and what is left is the log of the chance of what is known
  suffices key : ∃ C, ∀ᶠ g in 𝓝[<] x1, ((1 - beta) * row.failedAtFirst x1 - beta * row.failedByFirst x1) * -log (x1 - g) - C ≤
      row.n * log (row.seenChance (offsetWeibull g alpha beta)) by
    obtain ⟨C, hC⟩ := key
    refine ⟨C, ?_⟩
    filter_upwards [hC, self_mem_nhdsWithin] with g h2 h3
    have hg : row.After g := lt_of_lt_of_le (WithTop.coe_lt_coe.mpr h3) h1
    have h4 := OffsetRow.windowChance_pos h hg ha hb
    have h5 : row.windowChance (offsetWeibull g alpha beta) ≤ 1 := by
      have sf0 : ∀ t, 0 ≤ (offsetWeibull g alpha beta).sf t := fun t => by rw [sf_less hb]; exact (exp_pos _).le
      have sf1 : ∀ t, (offsetWeibull g alpha beta).sf t ≤ 1 := fun t => by
        rw [sf_less hb]; unfold surv; rw [exp_le_one_iff]
        have : 0 ≤ (max (t - g) 0 / alpha) ^ beta := rpow_nonneg (div_nonneg (le_max_right _ _) ha.le) _
        linarith
      unfold OffsetRow.windowChance
      have p1 : (offsetWeibull g alpha beta).past row.l ≤ 1 := by
        generalize row.l = l
        induction l with
        | bot => exact le_rfl
        | coe l => exact sf1 l
      have p2 : 0 ≤ (offsetWeibull g alpha beta).beyond row.r := by
        generalize row.r = r
        induction r with
        | top => exact le_rfl
        | coe r => exact sf0 r
      linarith
    have h6 := mul_nonneg h.1.le (neg_nonneg.mpr (log_nonpos h4.le h5))
    unfold OffsetRow.logLik
    linarith
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  -- a chance with a limit above 0
  have flat : ∀ f : ℝ → ℝ, (∃ y, 0 < y ∧ Tendsto f (𝓝[<] x1) (𝓝 y)) →
      ∃ C, ∀ᶠ g in 𝓝[<] x1, ((1 - beta) * 0 - beta * 0) * -log (x1 - g) - C ≤ n * log (f g) := fun f ⟨y, hy, hf⟩ => by
    obtain ⟨C, hC⟩ := log_from_below hf hy
    refine ⟨n * C, hC.mono fun g hg => ?_⟩
    have := mul_le_mul_of_nonneg_left hg hn.le
    linarith
  -- a range that ends at `x1`
  have edge : ∀ f : ℝ → ℝ, (∀ᶠ g in 𝓝[<] x1, f g = 1 - (offsetWeibull g alpha beta).sf x1) →
      ∃ C, ∀ᶠ g in 𝓝[<] x1, ((1 - beta) * 0 - beta * n) * -log (x1 - g) - C ≤ n * log (f g) := fun f hf => by
    obtain ⟨C, hC⟩ := log_range_first (x1 := x1) ha hb
    refine ⟨n * C, ?_⟩
    filter_upwards [hC, hf] with g h1 h2
    have := mul_le_mul_of_nonneg_left h1 hn.le
    rw [h2]; linarith
  have early : ∀ {a : WithBot ℝ}, a < x1 → ∀ᶠ g in 𝓝[<] x1, (offsetWeibull g alpha beta).past a = 1 := fun {a} hab => by
    induction a with
    | bot => exact Eventually.of_forall fun g => rfl
    | coe a =>
      have : ∀ᶠ g in 𝓝[<] x1, a < g := nhdsWithin_le_nhds (lt_mem_nhds (WithBot.coe_lt_coe.mp hab))
      exact this.mono fun g hg => sf_low hg.le
  have pastlim : ∀ a : WithBot ℝ, Tendsto (fun g => (offsetWeibull g alpha beta).past a) (𝓝[<] x1)
      (𝓝 ((offsetWeibull x1 alpha beta).past a)) := fun a => by
    induction a with
    | bot => exact tendsto_const_nhds
    | coe a => exact surv_continuous hb a x1
  have pastgt : ∀ {a : WithBot ℝ} {t : ℝ}, a < t → x1 < t →
      (offsetWeibull x1 alpha beta).sf t < (offsetWeibull x1 alpha beta).past a := fun {a t} hat ht => by
    induction a with
    | bot =>
      have := sf_falls ha hb ht ht
      rwa [sf_low le_rfl] at this
    | coe a => exact sf_falls ha hb (WithBot.coe_lt_coe.mp hat) ht
  cases seen with
  | failedAt x =>
    rcases (WithTop.coe_le_coe.mp h1 : x1 ≤ x).lt_or_eq with hx | rfl
    · simp only [OffsetRow.failedAtFirst, OffsetRow.failedByFirst, OffsetRow.seenChance, ite_eq_right hx.ne']
      refine flat _ ⟨dens alpha beta (x - x1), dens_pos ha hb (by linarith), ?_⟩
      have hq : 0 < (x - x1) / alpha := div_pos (by linarith) ha
      have h2 : Tendsto (fun g : ℝ => (x - g) / alpha) (𝓝[<] x1) (𝓝 ((x - x1) / alpha)) :=
        ((tendsto_const_nhds.sub tendsto_id).div_const alpha).mono_left nhdsWithin_le_nhds
      have h3 : Tendsto (fun g => dens alpha beta (x - g)) (𝓝[<] x1) (𝓝 (dens alpha beta (x - x1))) := by
        unfold dens
        exact ((h2.rpow_const (Or.inl hq.ne')).const_mul _).mul (h2.rpow_const (Or.inl hq.ne')).neg.rexp
      refine h3.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with g hg
      have hg : g < x1 := hg
      simp only [offsetWeibull, not_le.mpr (hg.trans hx), ite_false]
    · simp only [OffsetRow.failedAtFirst, OffsetRow.failedByFirst, OffsetRow.seenChance, ite_true]
      refine ⟨-(n * (log (beta / alpha) + (1 - beta) * log alpha - 1)), ?_⟩
      have near : ∀ᶠ g in 𝓝[<] x1, x1 - alpha < g := nhdsWithin_le_nhds (lt_mem_nhds (by linarith))
      filter_upwards [near, self_mem_nhdsWithin] with g h2 h3
      have h3 : g < x1 := h3
      have hv : 0 < x1 - g := sub_pos.mpr h3
      have hq : 0 < (x1 - g) / alpha := by positivity
      have h4 : ((x1 - g) / alpha) ^ beta ≤ 1 := rpow_le_one hq.le ((div_le_one ha).mpr (by linarith)) hb.le
      simp only [offsetWeibull, not_le.mpr h3, ite_false, dens]
      rw [log_mul (by positivity) (exp_ne_zero _), log_mul (by positivity) (by positivity), log_rpow hq,
        log_div hv.ne' ha.ne', log_exp]
      have := mul_le_mul_of_nonneg_left h4 hn.le
      linarith
  | running x =>
    obtain ⟨w0, w1, w2⟩ := first_known (row := ⟨.running x, l, r, n⟩) (x1 := x1) fun _ hx => nomatch hx
    rw [w0]
    induction r with
    | top =>
      rw [w2 WithTop.top_ne_coe]
      refine flat _ ⟨(offsetWeibull x1 alpha beta).sf x, ?_, ?_⟩
      · rw [sf_less hb]; exact exp_pos _
      · simpa [OffsetRow.seenChance, Lifetime.beyond] using surv_continuous hb x x1
    | coe r =>
      have hxr : x < r := WithTop.coe_lt_coe.mp h.2
      rcases (WithTop.coe_le_coe.mp h1 : x1 ≤ r).lt_or_eq with hr | rfl
      · rw [w2 fun e => hr.ne' (WithTop.coe_injective e)]
        exact flat _ ⟨_, sub_pos.mpr (sf_falls ha hb hxr hr), (surv_continuous hb x x1).sub (surv_continuous hb r x1)⟩
      · rw [w1 rfl]
        refine edge _ ((early (WithBot.coe_lt_coe.mpr hxr)).mono fun g hg => ?_)
        have hg : (offsetWeibull g alpha beta).sf x = 1 := hg
        simp only [OffsetRow.seenChance]
        rw [hg]; rfl
  | failedBy x =>
    obtain ⟨w0, w1, w2⟩ := first_known (row := ⟨.failedBy x, l, r, n⟩) (x1 := x1) fun _ hx => nomatch hx
    rw [w0]
    rcases (WithTop.coe_le_coe.mp h1 : x1 ≤ x).lt_or_eq with hx | rfl
    · rw [w2 fun e => hx.ne' (WithTop.coe_injective e)]
      exact flat _ ⟨_, sub_pos.mpr (pastgt h.1 hx), (pastlim l).sub (surv_continuous hb x x1)⟩
    · rw [w1 rfl]
      exact edge _ ((early h.1).mono fun g hg => by simp only [OffsetRow.seenChance]; rw [hg])
  | failedBetween a b =>
    obtain ⟨w0, w1, w2⟩ := first_known (row := ⟨.failedBetween a b, l, r, n⟩) (x1 := x1) fun _ hx => nomatch hx
    rw [w0]
    rcases (WithTop.coe_le_coe.mp h1 : x1 ≤ b).lt_or_eq with hx | rfl
    · rw [w2 fun e => hx.ne' (WithTop.coe_injective e)]
      exact flat _ ⟨_, sub_pos.mpr (sf_falls ha hb h.2.1 hx), (surv_continuous hb a x1).sub (surv_continuous hb b x1)⟩
    · rw [w1 rfl]
      refine edge _ ((early (WithBot.coe_lt_coe.mpr h.2.1)).mono fun g hg => ?_)
      have hg : (offsetWeibull g alpha beta).sf a = 1 := hg
      simp only [OffsetRow.seenChance]
      rw [hg]

end Row

/-- **The climb.** No unit is known to have failed before `x1`. With `n1` the weight of the failures at the known age `x1` and `m` that of
the units known to have failed by `x1` but not when, hold any scale and a shape `beta` with `beta (n1 + m) < n1`; without such units
that is any shape below 1. Then the log-likelihood goes to infinity as the offset comes to `x1`. The rows can be of any kind, with
windows that start and end. -/
theorem offset_climbs {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy)
    {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta)
    (hs : beta * ((rows.map (OffsetRow.failedAtFirst x1)).sum + (rows.map (OffsetRow.failedByFirst x1)).sum) <
      (rows.map (OffsetRow.failedAtFirst x1)).sum) :
    Tendsto (fun gamma => offsetLogLik rows gamma alpha beta) (𝓝[<] x1) atTop := by
  have all : ∀ l : List OffsetRow, (∀ row ∈ l, row ∈ rows) → ∃ C, ∀ᶠ g in 𝓝[<] x1,
      ((1 - beta) * (l.map (OffsetRow.failedAtFirst x1)).sum - beta * (l.map (OffsetRow.failedByFirst x1)).sum) * -log (x1 - g) - C ≤
        offsetLogLik l g alpha beta := by
    intro l
    induction l with
    | nil => intro _; exact ⟨0, Eventually.of_forall fun g => by simp [offsetLogLik, lawLogLik]⟩
    | cons r l ih =>
      intro hl
      obtain ⟨C, hC⟩ := ih fun row hrow => hl row (List.mem_cons_of_mem _ hrow)
      obtain ⟨C', hC'⟩ := row_climbs ha hb (h r (hl r List.mem_cons_self)) (h1 r (hl r List.mem_cons_self))
      refine ⟨C' + C, ?_⟩
      filter_upwards [hC, hC'] with g h2 h3
      simp only [offsetLogLik, lawLogLik, List.map_cons, List.sum_cons] at h2 ⊢
      linarith
  obtain ⟨C, hC⟩ := all rows fun _ h => h
  refine tendsto_atTop_mono' _ hC (tendsto_atTop_add_const_right _ (-C) ?_)
  refine Tendsto.const_mul_atTop (by linarith) (tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp ?_))
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · have : Tendsto (fun g : ℝ => x1 - g) (𝓝 x1) (𝓝 (x1 - x1)) := tendsto_const_nhds.sub tendsto_id
    rw [sub_self] at this
    exact this.mono_left nhdsWithin_le_nhds
  · filter_upwards [self_mem_nhdsWithin] with g hg
    have hg : g < x1 := hg
    exact sub_pos.mpr hg

/-- **Theorem 5 for a Weibull.** A unit failed at the known age `x1`, and no unit is known to have failed before it. Then the likelihood of
the Weibulls with an offset has no upper limit: whatever number is given, one with an offset below `x1` and a shape below 1 is above it.
The rows can be of any kind, with windows that start and end. -/
theorem offset_no_limit {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal)
    (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (c : ℝ) :
    ∃ gamma alpha beta, gamma < x1 ∧ 0 < alpha ∧ 0 < beta ∧ beta < 1 ∧ c < offsetLogLik rows gamma alpha beta := by
  classical
  set p := (rows.map (OffsetRow.failedAtFirst x1)).sum with hp
  set q := (rows.map (OffsetRow.failedByFirst x1)).sum with hq
  have hp0 : 0 < p := by
    obtain ⟨r1, hr1, e1⟩ := hx
    have := List.single_le_sum (l := rows.map (OffsetRow.failedAtFirst x1)) (by
      intro y hy
      obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
      unfold OffsetRow.failedAtFirst
      split
      · split_ifs
        · exact (h row hrow).1.le
        · exact le_rfl
      · exact le_rfl) (r1.failedAtFirst x1) (List.mem_map_of_mem hr1)
    have e : r1.failedAtFirst x1 = r1.n := by unfold OffsetRow.failedAtFirst; rw [e1]; simp
    have := (h r1 hr1).1
    linarith
  have hq0 : 0 ≤ q := by
    refine List.sum_nonneg fun y hy => ?_
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
    unfold OffsetRow.failedByFirst
    split
    · exact le_rfl
    · split_ifs
      · exact (h row hrow).1.le
      · exact le_rfl
  have hb : 0 < p / (2 * (p + q)) := by positivity
  have key : p / (2 * (p + q)) * (p + q) < p := by
    have : p / (2 * (p + q)) * (p + q) = p / 2 := by field_simp
    linarith
  have climb := offset_climbs h h1 one_pos hb key
  obtain ⟨g, h2, h3⟩ := ((climb.eventually_gt_atTop c).and self_mem_nhdsWithin).exists
  refine ⟨g, 1, _, h3, one_pos, hb, ?_, h2⟩
  rw [div_lt_one (by positivity)]; linarith

/-- So no Weibull with an offset is the best. -/
theorem offset_no_best {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal)
    (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) (hx : ∃ row ∈ rows, row.seen = .failedAt x1) :
    ¬∃ gamma alpha beta, ∀ g a b, g < x1 → 0 < a → 0 < b → offsetLogLik rows g a b ≤ offsetLogLik rows gamma alpha beta := by
  rintro ⟨gamma, alpha, beta, best⟩
  obtain ⟨g, a, b, hg, ha, hb, -, hc⟩ := offset_no_limit h h1 hx (offsetLogLik rows gamma alpha beta)
  exact absurd (best g a b hg ha hb) (not_le.mpr hc)

end Surpyval

#print axioms Surpyval.offset_climbs
#print axioms Surpyval.offset_no_limit
#print axioms Surpyval.offset_no_best
