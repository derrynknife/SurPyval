import SurpyvalProofs.TruncatedRegressionsNormalFar

/-!
# What a row tends to as the shape goes to 0, normal law

For Theorem 20 of `docs/proofs/truncated_regressions.rst`, case B: `b → 0` and `b μ → H`. In a window with an end, or two, the law tends to the one with the density `e^(-H v)`; without a window the row
is one of a unit still running or found failed at the predictor (`rate_row`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {X : Type*} {U : Filter X} {μ b : X → ℝ}

/-- Towards a law at the edge with a finite integral the integral of the page is continuous. -/
lemma whole_edge {A B : EReal} (hAB : A < B) {H : ℝ} (h : (H, 0) ∈ There A B) : Tendsto (whole A B) (𝓝[{θ : ℝ × ℝ | 0 ≤ θ.2}] (H, 0)) (𝓝 (whole A B (H, 0))) := by
  obtain ⟨ε, hε, hi⟩ := edge_room hAB h
  refine continuousWithinAt_of_dominated (F := fun θ v => exp (expo θ v)) (bound := fun v => exp (-(H * v) + ε * |v|)) (Eventually.of_forall fun θ => (continuous_exp.comp (expo_continuous θ)).aestronglyMeasurable)
    ?_ hi (Eventually.of_forall fun v => ?_)
  · have near : ∀ᶠ θ : ℝ × ℝ in 𝓝[{θ : ℝ × ℝ | 0 ≤ θ.2}] (H, 0), |θ.1 - H| < ε := by
      have : ContinuousAt (fun θ : ℝ × ℝ => |θ.1 - H|) (H, 0) := by fun_prop
      exact (this.eventually (gt_mem_nhds (by simpa using hε))).filter_mono nhdsWithin_le_nhds
    filter_upwards [near, self_mem_nhdsWithin] with θ h1 h2
    refine Eventually.of_forall fun v => ?_
    rw [Real.norm_of_nonneg (exp_pos _).le]
    refine exp_le_exp.2 ?_
    have k1 : -((θ.1 - H) * v) ≤ ε * |v| := (neg_le_abs _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_right h1.le (abs_nonneg v))
    have k2 : 0 ≤ θ.2 * v ^ 2 := mul_nonneg h2 (sq_nonneg v)
    simp only [expo]; linarith
  · have : Continuous fun θ : ℝ × ℝ => exp (expo θ v) := by unfold expo; fun_prop
    exact this.continuousWithinAt

/-- A stretch with two finite ends has every law at the edge. -/
lemma there_bounded {A B : EReal} (hA : A ≠ ⊥) (hB : B ≠ ⊤) (hAB : A < B) (θ : ℝ × ℝ) : θ ∈ There A B := by
  induction A with
  | bot => exact absurd rfl hA
  | top => exact absurd hAB (not_lt.2 le_top)
  | coe a => induction B with
    | bot => exact absurd hAB (not_lt.2 bot_le)
    | top => exact absurd rfl hB
    | coe c =>
      have e : ages a c ⊆ Icc a c := fun v hv => ⟨(EReal.coe_lt_coe_iff.1 hv.1).le, (EReal.coe_lt_coe_iff.1 hv.2).le⟩
      exact ((continuous_exp.comp (expo_continuous θ)).continuousOn.integrableOn_compact isCompact_Icc).mono_set e

lemma there_sub {A B l r : EReal} (hl : l ≤ A) (hr : B ≤ r) {θ : ℝ × ℝ} (h : θ ∈ There l r) : θ ∈ There A B :=
  IntegrableOn.mono_set h fun _ hv => ⟨hl.trans_lt hv.1, hv.2.trans_le hr⟩

/-- An integral over the ages from `A` to `C` is that to an age `B` between and that from it. -/
lemma whole_split {A B C : EReal} (h : A < B) (h2 : B < C) {θ : ℝ × ℝ} (th : θ ∈ There A C) : whole A C θ = whole A B θ + whole B C θ := by
  obtain ⟨β, rfl⟩ : ∃ β : ℝ, B = β := by
    induction B with
    | bot => exact absurd h (not_lt.2 bot_le)
    | top => exact absurd h2 (not_lt.2 le_top)
    | coe β => exact ⟨β, rfl⟩
  have un : ages A C =ᵐ[volume] (ages A β ∪ ages β C : Set ℝ) := by
    have : ages A C \ {β} = ages A β ∪ ages β C := by
      ext v
      simp only [ages, Set.mem_sdiff, mem_ofPred_eq, mem_singleton_iff, mem_union, EReal.coe_lt_coe_iff]
      constructor
      · rintro ⟨⟨a1, a2⟩, a3⟩
        rcases lt_or_gt_of_ne a3 with a | a
        · exact Or.inl ⟨a1, a⟩
        · exact Or.inr ⟨a, a2⟩
      · rintro (⟨a1, a2⟩ | ⟨a1, a2⟩)
        · exact ⟨⟨a1, (EReal.coe_lt_coe_iff.2 a2).trans h2⟩, a2.ne⟩
        · exact ⟨⟨h.trans (EReal.coe_lt_coe_iff.2 a1), a2⟩, a1.ne'⟩
    rw [← this]; exact (sdiff_null_ae_eq_self (by simp)).symm
  have dj : Disjoint (ages A β) (ages β C) := Set.disjoint_left.2 fun v a1 a2 => absurd (EReal.coe_lt_coe_iff.1 a1.2) (not_lt.2 (EReal.coe_lt_coe_iff.1 a2.1).le)
  unfold whole
  rw [setIntegral_congr_set un, setIntegral_union dj (measurable_ages _ _) (there_sub le_rfl h2.le th) (there_sub h.le le_rfl th)]

/-- What is known of a row, as an integral or the density at its age, but for a number that all share. -/
noncomputable def natSeen (row : LineRow) (θ : ℝ × ℝ) : ℝ := match row.seen with
  | .at s => exp (expo θ s)
  | .within A B => whole A B θ

lemma natSeen_log {row : LineRow} (hr : row.Legal) {θ : ℝ × ℝ} (h : θ ∈ There row.l row.r) : normalRow row θ = log (natSeen row θ) - log (whole row.l row.r θ) ∧ 0 < natSeen row θ ∧ 0 < whole row.l row.r θ := by
  refine ⟨?_, ?_, whole_there (legal_window hr) h⟩
  · unfold normalRow natSeen; cases row.seen with
    | «at» s => simp only [log_exp]; rfl
    | within A B => rfl
  · obtain ⟨seen, l, r, n⟩ := row
    unfold natSeen
    cases seen with
    | «at» s => exact exp_pos _
    | within A B => exact whole_there hr.2.2.1 (there_sub hr.2.1 hr.2.2.2 h)

/-- What the exponential way asks of a row, `H` its `x'h`. -/
def RateFits (row : LineRow) (H : ℝ) : Prop :=
  (row.l = ⊥ ∧ row.r = ⊤ → ¬(row.StartsInside ∧ row.EndsInside) ∧ (row.StartsInside → H ≤ 0) ∧ (row.EndsInside → 0 ≤ H)) ∧ (row.l ≠ ⊥ ∧ row.r = ⊤ → row.EndsInside → 0 < H) ∧
    (row.l = ⊥ ∧ row.r ≠ ⊤ → row.StartsInside → H < 0)

open Classical in
/-- What a row adds to the limit of an exponential way: without a window and with `H = 0`, `log Φ(m)` or `log S(m)`; in a window over which `e^(-H v)` has a finite integral, its row under that law
(`normalRow` at `q = 0`); 0 for the others. -/
noncomputable def rateTerm (row : LineRow) (H m : ℝ) : ℝ :=
  if row.l = ⊥ ∧ row.r = ⊤ then (if H = 0 then (if row.EndsInside then log (normF m) else log (1 - normF m)) else 0)
  else if (H, 0) ∈ There row.l row.r then normalRow row (H, 0) else 0

/-- What it asks for a unit without a window with `H = 0`: that its predictor does not run off to the side that its row excludes. -/
def Stays (row : LineRow) (M : EReal) : Prop := row.l = ⊥ ∧ row.r = ⊤ → (row.StartsInside → M ≠ ⊤) ∧ (row.EndsInside → M ≠ ⊥)

section
variable (hp : ∀ᶠ t in U, 0 < b t) (hb : Tendsto b U (𝓝 0)) {H : ℝ} (hH : Tendsto (fun t => b t * μ t) U (𝓝 H))
include hp hb hH

omit hp in
lemma to_edge : Tendsto (fun t => (b t * μ t, b t ^ 2)) U (𝓝[{θ : ℝ × ℝ | 0 ≤ θ.2}] (H, 0)) := by
  refine tendsto_nhdsWithin_iff.2 ⟨hH.prodMk_nhds (by simpa using hb.pow 2), Eventually.of_forall fun t => sq_nonneg (b t)⟩

/-- In a window: the row tends to its term, or to minus infinity where it does not fit. -/
lemma rate_window [U.NeBot] {row : LineRow} (hr : row.Legal) (hw : ¬(row.l = ⊥ ∧ row.r = ⊤)) (m : ℝ) :
    (RateFits row H → Tendsto (fun t => rowTerm normF normDens row (μ t) (b t)) U (𝓝 (rateTerm row H m))) ∧
      (¬RateFits row H → Tendsto (fun t => rowTerm normF normDens row (μ t) (b t)) U atBot) := by
  have edge := to_edge hb hH
  have lw := legal_window hr
  have term : ∀ m, rateTerm row H m = by classical exact if (H, 0) ∈ There row.l row.r then normalRow row (H, 0) else 0 := fun m => by unfold rateTerm; rw [ite_eq_right hw]
  -- the row in the natural numbers
  have eq : ∀ᶠ t in U, rowTerm normF normDens row (μ t) (b t) = log (natSeen row (b t * μ t, b t ^ 2)) - log (whole row.l row.r (b t * μ t, b t ^ 2)) := by
    filter_upwards [hp] with t ht
    rw [normal_row hr ht]
    exact (natSeen_log hr (there_of_pos (pow_pos ht 2))).1
  have pos : ∀ᶠ t in U, 0 < natSeen row (b t * μ t, b t ^ 2) ∧ 0 < whole row.l row.r (b t * μ t, b t ^ 2) := by
    filter_upwards [hp] with t ht using (natSeen_log hr (there_of_pos (pow_pos ht 2))).2
  -- what is seen is continuous where it is bounded
  have hseen : ((∃ s, row.seen = .at s) ∨ ∃ A B, row.seen = .within A B ∧ (H, 0) ∈ There A B) → Tendsto (fun t => natSeen row (b t * μ t, b t ^ 2)) U (𝓝 (natSeen row (H, 0))) := by
    rintro (⟨s, hs⟩ | ⟨A, B, hs, ht⟩)
    · have : Continuous fun θ : ℝ × ℝ => natSeen row θ := by simp only [natSeen, hs]; unfold expo; fun_prop
      exact (this.tendsto _).comp (edge.mono_right nhdsWithin_le_nhds)
    · have hAB : A < B := by have := hr.2; rw [hs] at this; exact this.2.1
      simp only [natSeen, hs]
      exact (whole_edge hAB ht).comp edge
  by_cases hthere : (H, 0) ∈ There row.l row.r
  · -- a law with a finite integral
    have fits : RateFits row H := by
      obtain ⟨ε, hε, hi⟩ := edge_room lw hthere
      refine ⟨fun h => absurd h hw, fun h _ => ?_, fun h _ => ?_⟩
      · -- the integral of `e^(-H v)` over a half-line
        by_contra hn
        have hn := not_lt.1 hn
        obtain ⟨a, ha⟩ : ∃ a : ℝ, row.l = a := by
          have h1 := h.1; have h2 := lw
          revert h1 h2; generalize row.l = l; intro h1 h2
          induction l with
          | bot => exact absurd rfl h1
          | top => exact absurd h2 (not_lt.2 le_top)
          | coe a => exact ⟨a, rfl⟩
        have c : IntegrableOn (fun _ : ℝ => (1 : ℝ)) (Ioi (max a 0)) := by
          have hs : Ioi (max a 0) ⊆ ages row.l row.r := fun v hv => by rw [ha, h.2]; exact ⟨EReal.coe_lt_coe_iff.2 ((le_max_left _ _).trans_lt hv), EReal.coe_lt_top v⟩
          refine Integrable.mono' (IntegrableOn.mono_set hthere hs) aestronglyMeasurable_const ((ae_restrict_mem measurableSet_Ioi).mono fun v hv => ?_)
          rw [norm_one]
          have : 0 ≤ v := (le_max_right a 0).trans (mem_Ioi.1 hv).le
          exact one_le_exp (by simp only [expo]; nlinarith)
        rw [integrableOn_const_iff (by simp)] at c
        simp at c
      · by_contra hn
        have hn := not_lt.1 hn
        obtain ⟨a, ha⟩ : ∃ a : ℝ, row.r = a := by
          have h1 := h.2; have h2 := lw
          revert h1 h2; generalize row.r = l; intro h1 h2
          induction l with
          | top => exact absurd rfl h1
          | bot => exact absurd h2 (not_lt.2 bot_le)
          | coe a => exact ⟨a, rfl⟩
        have c : IntegrableOn (fun _ : ℝ => (1 : ℝ)) (Iio (min a 0)) := by
          have hs : Iio (min a 0) ⊆ ages row.l row.r := fun v hv => by rw [ha, h.1]; exact ⟨EReal.bot_lt_coe v, EReal.coe_lt_coe_iff.2 ((mem_Iio.1 hv).trans_le (min_le_left _ _))⟩
          refine Integrable.mono' (IntegrableOn.mono_set hthere hs) aestronglyMeasurable_const ((ae_restrict_mem measurableSet_Iio).mono fun v hv => ?_)
          rw [norm_one]
          have : v ≤ 0 := (mem_Iio.1 hv).le.trans (min_le_right a 0)
          exact one_le_exp (by simp only [expo]; nlinarith)
        rw [integrableOn_const_iff (by simp)] at c
        simp at c
    refine ⟨fun _ => ?_, fun h => absurd fits h⟩
    rw [term, ite_eq_left hthere]
    obtain ⟨e1, p1, p2⟩ := natSeen_log hr hthere
    rw [e1]
    have s1 := hseen (by
      cases h : row.seen with
      | «at» s => exact Or.inl ⟨s, rfl⟩
      | within A B => refine Or.inr ⟨A, B, rfl, there_sub ?_ ?_ hthere⟩ <;> · have := hr.2; rw [h] at this; first | exact this.1 | exact this.2.2)
    exact ((s1.log p1.ne').sub (((whole_edge lw hthere).comp edge).log p2.ne')).congr' (eq.mono fun t h => h.symm)
  · -- the integral over the window grows without limit
    have big : Tendsto (fun t => whole row.l row.r (b t * μ t, b t ^ 2)) U atTop := by
      refine tendsto_atTop.2 fun Y => ?_
      filter_upwards [(edge.mono_right nhdsWithin_le_nhds).eventually (whole_low (θ0 := (H, 0)) (Y := Y) fun h => absurd h hthere), hp] with t h1 h2
      exact (h1 (there_of_pos (pow_pos h2 2))).le
    -- not a window with two finite ends
    have open1 : row.l = ⊥ ∨ row.r = ⊤ := by
      by_contra hn
      push Not at hn
      exact hthere (there_bounded hn.1 hn.2 lw _)
    have bounded : (row.StartsInside ∨ row.l ≠ ⊥) → (row.EndsInside ∨ row.r ≠ ⊤) → ((∃ s, row.seen = .at s) ∨ ∃ A B, row.seen = .within A B ∧ (H, 0) ∈ There A B) := fun h1 h2 => by
      cases h : row.seen with
      | «at» s => exact Or.inl ⟨s, rfl⟩
      | within A B =>
        have q := hr.2; rw [h] at q
        refine Or.inr ⟨A, B, rfl, there_bounded ?_ ?_ q.2.1 _⟩
        · rcases h1 with h1 | h1
          · simp only [LineRow.StartsInside, h] at h1; exact ((bot_le).trans_lt h1).ne'
          · exact fun e => h1 (le_bot_iff.1 (e ▸ q.1))
        · rcases h2 with h2 | h2
          · simp only [LineRow.EndsInside, h] at h2; exact (h2.trans_le le_top).ne
          · exact fun e => h2 (top_le_iff.1 (e ▸ q.2.2))
    -- then the row falls
    have falls : ((∃ s, row.seen = .at s) ∨ ∃ A B, row.seen = .within A B ∧ (H, 0) ∈ There A B) → Tendsto (fun t => rowTerm normF normDens row (μ t) (b t)) U atBot := fun h => by
      refine (log_share_falls (pos.mono fun _ h => h.1) (pos.mono fun _ h => h.2) ((hseen h).div_atTop big)).congr' (eq.mono fun t h => h.symm)
    -- a part whose rest is bounded has nearly all
    have rest : ∀ f : X → ℝ, (∃ v, Tendsto f U (𝓝 v)) → (∀ᶠ t in U, whole row.l row.r (b t * μ t, b t ^ 2) = f t + natSeen row (b t * μ t, b t ^ 2)) →
        Tendsto (fun t => rowTerm normF normDens row (μ t) (b t)) U (𝓝 0) := by
      rintro f ⟨v, hv⟩ hf
      have s1 : Tendsto (fun t => natSeen row (b t * μ t, b t ^ 2) / whole row.l row.r (b t * μ t, b t ^ 2)) U (𝓝 1) := by
        have r1 := (hv.div_atTop big).const_sub 1
        rw [sub_zero] at r1
        refine r1.congr' ?_
        filter_upwards [pos, hf] with t h4 h5
        have := h4.2.ne'
        rw [eq_div_iff this, sub_mul, one_mul, div_mul_cancel₀ _ this]; linarith
      have := log_share_tends one_pos (pos.mono fun _ h => h.1) (pos.mono fun _ h => h.2) s1
      rw [log_one] at this
      exact this.congr' (eq.mono fun t h => h.symm)
    have t0 : rateTerm row H m = 0 := by rw [term, ite_eq_right hthere]
    rw [t0]
    by_cases hl : row.l = ⊥
    · have hrt : row.r ≠ ⊤ := fun h => hw ⟨hl, h⟩
      have fits : RateFits row H ↔ (row.StartsInside → H < 0) := by simp [RateFits, hl, hrt]
      -- with an end and no start the integral is infinite only for `H ≥ 0`
      by_cases hs : row.StartsInside
      · have f := falls (bounded (Or.inl hs) (Or.inr hrt))
        have : ¬(H < 0) := fun hlt => hthere (by
          obtain ⟨a, ha⟩ : ∃ a : ℝ, row.r = a := by
            have h1 := hrt; have h2 := lw
            revert h1 h2; generalize row.r = l; intro h1 h2
            induction l with
            | top => exact absurd rfl h1
            | bot => exact absurd h2 (not_lt.2 bot_le)
            | coe a => exact ⟨a, rfl⟩
          rw [hl, ha]
          have e : ages ⊥ (a : EReal) = Iio a := by ext v; simp [ages]
          show IntegrableOn (fun v => exp (expo (H, 0) v)) _ volume
          rw [e]
          have := (integrableOn_exp_mul_Iic (show 0 < -H by linarith) a).mono_set Iio_subset_Iic_self
          refine this.congr (Eventually.of_forall fun v => ?_)
          simp only [expo]; ring_nf)
        rw [fits]
        exact ⟨fun h => absurd (h hs) this, fun _ => f⟩
      · rw [fits]
        refine ⟨fun _ => ?_, fun h => absurd (fun h' => absurd h' hs) h⟩
        -- a unit found failed: the rest is after its end
        obtain ⟨seen, l, r, n⟩ := row
        simp only at hl
        subst hl
        cases seen with
        | «at» y => exact absurd trivial hs
        | within A B =>
          have eA : A = ⊥ := by by_contra h; exact hs (bot_lt_iff_ne_bot.2 h)
          subst eA
          rcases hr.2.2.2.eq_or_lt with h | h
          · simp only at h
            refine rest (fun _ => 0) ⟨0, tendsto_const_nhds⟩ (Eventually.of_forall fun t => ?_)
            rw [zero_add]; simp only [natSeen]; rw [h]
          · refine rest _ ⟨_, (whole_edge h (there_bounded (hr.2.2.1.trans_le' bot_le).ne' hrt h (H, 0))).comp edge⟩ ?_
            filter_upwards [hp] with t h5
            simp only [natSeen, Function.comp]
            rw [whole_split hr.2.2.1 h (there_of_pos (pow_pos h5 2))]; ring
    · have hrt : row.r = ⊤ := open1.resolve_left hl
      have fits : RateFits row H ↔ (row.EndsInside → 0 < H) := by simp [RateFits, hl, hrt]
      by_cases hs : row.EndsInside
      · have f := falls (bounded (Or.inr hl) (Or.inl hs))
        have : ¬(0 < H) := fun hlt => hthere (by
          obtain ⟨a, ha⟩ : ∃ a : ℝ, row.l = a := by
            have h1 := hl; have h2 := lw
            revert h1 h2; generalize row.l = l; intro h1 h2
            induction l with
            | bot => exact absurd rfl h1
            | top => exact absurd h2 (not_lt.2 le_top)
            | coe a => exact ⟨a, rfl⟩
          rw [ha, hrt]
          have e : ages (a : EReal) ⊤ = Ioi a := by ext v; simp [ages]
          show IntegrableOn (fun v => exp (expo (H, 0) v)) _ volume
          rw [e]
          refine (integrableOn_exp_mul_Ioi (show -H < 0 by linarith) a).congr (Eventually.of_forall fun v => ?_)
          simp only [expo]; ring_nf)
        rw [fits]
        exact ⟨fun h => absurd (h hs) this, fun _ => f⟩
      · rw [fits]
        refine ⟨fun _ => ?_, fun h => absurd (fun h' => absurd h' hs) h⟩
        obtain ⟨seen, l, r, n⟩ := row
        simp only at hrt hl
        subst hrt
        cases seen with
        | «at» y => exact absurd (EReal.coe_lt_top y) hs
        | within A B =>
          have eB : B = ⊤ := top_le_iff.1 (not_lt.1 hs)
          subst eB
          rcases hr.2.1.eq_or_lt with h | h
          · simp only at h
            refine rest (fun _ => 0) ⟨0, tendsto_const_nhds⟩ (Eventually.of_forall fun t => ?_)
            rw [zero_add]; simp only [natSeen]; rw [h]
          · refine rest _ ⟨_, (whole_edge h (there_bounded hl hr.2.2.1.ne h (H, 0))).comp edge⟩ ?_
            filter_upwards [hp] with t h5
            simp only [natSeen, Function.comp]
            exact whole_split h hr.2.2.1 (there_of_pos (pow_pos h5 2))

/-- Where the predictor goes, from where `b μ` does. -/
lemma rate_sides [U.NeBot] {M : EReal} (hM : Tendsto (fun t => ((μ t : ℝ) : EReal)) U (𝓝 M)) : (0 < H → M = ⊤) ∧ (H < 0 → M = ⊥) := by
  have inv := tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨hb, hp⟩)
  refine ⟨fun h => tendsto_nhds_unique hM (EReal.tendsto_coe_nhds_top_iff.2 ?_), fun h => tendsto_nhds_unique hM (EReal.tendsto_coe_nhds_bot_iff.2 ?_)⟩
  · have : Tendsto (fun t => (b t)⁻¹ * (b t * μ t)) U atTop := inv.atTop_mul_pos h hH
    exact this.congr' (hp.mono fun t ht => by rw [inv_mul_cancel_left₀ (ne_of_gt ht)])
  · have : Tendsto (fun t => (b t)⁻¹ * (b t * μ t)) U atBot := inv.atTop_mul_neg h hH
    exact this.congr' (hp.mono fun t ht => by rw [inv_mul_cancel_left₀ (ne_of_gt ht)])

omit hp hH in
/-- A row that is `f(μ + b a)`, where `f` falls from 0 to minus infinity from one side `L0` to the other `L1`. -/
lemma free_side [U.NeBot] {M : EReal} (hM : Tendsto (fun t => ((μ t : ℝ) : EReal)) U (𝓝 M)) {T : X → ℝ} {f : ℝ → ℝ} {a : ℝ} {L0 L1 : EReal} (e1 : ∀ t, T t = f (μ t + b t * a)) (cf : Continuous f)
    (hLL : L0 = ⊥ ∧ L1 = ⊤ ∨ L0 = ⊤ ∧ L1 = ⊥) (g0 : ∀ g : X → ℝ, Tendsto (fun t => ((g t : ℝ) : EReal)) U (𝓝 L0) → Tendsto (fun t => f (g t)) U (𝓝 0))
    (g1 : ∀ g : X → ℝ, Tendsto (fun t => ((g t : ℝ) : EReal)) U (𝓝 L1) → Tendsto (fun t => f (g t)) U atBot) :
    (M ≠ L1 → Tendsto (fun t => T t - f (μ t)) U (𝓝 0) ∧ (M = L0 → Tendsto T U (𝓝 0))) ∧ (M = L1 → Tendsto T U atBot) := by
  have lims := tendsto_real_of hM
  have ba : Tendsto (fun t => b t * a) U (𝓝 0) := by simpa using hb.mul_const a
  have moved : ∀ L : EReal, M = L → (L = ⊥ ∨ L = ⊤) → Tendsto (fun t => ((μ t + b t * a : ℝ) : EReal)) U (𝓝 L) := by
    rintro L e (rfl | rfl)
    · exact EReal.tendsto_coe_nhds_bot_iff.2 ((lims.1 e).atBot_add ba)
    · exact EReal.tendsto_coe_nhds_top_iff.2 ((lims.2.1 e).atTop_add ba)
  have L0' : L0 = ⊥ ∨ L0 = ⊤ := by tauto
  have L1' : L1 = ⊥ ∨ L1 = ⊤ := by tauto
  refine ⟨fun h => ?_, fun h => ?_⟩
  · have z : M = L0 → Tendsto T U (𝓝 0) := fun h0 => (g0 _ (moved L0 h0 L0')).congr fun t => (e1 t).symm
    refine ⟨?_, z⟩
    by_cases h0 : M = L0
    · have := (z h0).sub (g0 μ (h0 ▸ hM)); rwa [sub_zero] at this
    · have fin : M ≠ ⊥ ∧ M ≠ ⊤ := by
        rcases hLL with ⟨a1, a2⟩ | ⟨a1, a2⟩ <;> rw [a1] at h0 <;> rw [a2] at h
        exacts [⟨h0, h⟩, ⟨h, h0⟩]
      have lm := lims.2.2 fin.1 fin.2
      have k1 : Tendsto (fun t => f (μ t + b t * a)) U (𝓝 (f M.toReal)) := by
        have := lm.add ba; rw [add_zero] at this; exact (cf.tendsto _).comp this
      have := k1.sub ((cf.tendsto _).comp lm)
      rw [sub_self] at this
      exact this.congr fun t => by rw [e1]; rfl
  · exact (g1 _ (moved L1 h L1')).congr fun t => (e1 t).symm

omit hp hb hH in
lemma log_to_bot {f : X → ℝ} (h1 : ∀ t, 0 < f t) (h2 : Tendsto f U (𝓝 0)) : Tendsto (fun t => log (f t)) U atBot :=
  tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨h2, Eventually.of_forall h1⟩)

omit hp hb hH in
lemma log_to_zero {f : X → ℝ} (h : Tendsto f U (𝓝 1)) : Tendsto (fun t => log (f t)) U (𝓝 0) := by
  have := h.log one_ne_zero; rwa [log_one] at this

omit hb hH hp in
lemma no_window_log (μ b : ℝ) : log (chanceIn normF μ b ⊥ ⊤) = 0 := by simp [chanceIn]

/-- A unit found failed by `e`, without a window. -/
lemma rate_found [U.NeBot] {e n : ℝ} {M : EReal} (hM : Tendsto (fun t => ((μ t : ℝ) : EReal)) U (𝓝 M)) :
    (0 ≤ H ∧ (H = 0 → M ≠ ⊥) → Tendsto (fun t => rowTerm normF normDens ⟨.within ⊥ e, ⊥, ⊤, n⟩ (μ t) (b t) - (by classical exact if H = 0 then log (normF (μ t)) else 0)) U (𝓝 0)) ∧
      (¬(0 ≤ H ∧ (H = 0 → M ≠ ⊥)) → Tendsto (fun t => rowTerm normF normDens ⟨.within ⊥ e, ⊥, ⊤, n⟩ (μ t) (b t)) U atBot) := by
  have hL := normal_is_law
  obtain ⟨hup, hdn⟩ := rate_sides hp hb hH hM
  have cF : Continuous normF := continuous_iff_continuousAt.2 fun z => (hL.density z).continuousAt
  have c1 : Continuous fun z => log (normF z) := cF.log fun z => (hL.F_pos z).ne'
  obtain ⟨k1, k2⟩ := free_side hb hM (T := fun t => rowTerm normF normDens ⟨.within ⊥ e, ⊥, ⊤, n⟩ (μ t) (b t)) (f := fun z => log (normF z)) (a := e) (L0 := ⊤) (L1 := ⊥)
    (fun t => by show log (chanceIn normF (μ t) (b t) ⊥ e) - log (chanceIn normF (μ t) (b t) ⊥ ⊤) = _; rw [no_window_log, sub_zero, chanceIn, failedBy_coe, failedBy_bot, sub_zero])
    c1 (Or.inr ⟨rfl, rfl⟩) (fun g h => log_to_zero (hL.high.comp (EReal.tendsto_coe_nhds_top_iff.1 h))) (fun g h => log_to_bot (fun t => hL.F_pos _) (hL.low.comp (EReal.tendsto_coe_nhds_bot_iff.1 h)))
  constructor
  · rintro ⟨a1, a2⟩
    rcases a1.eq_or_lt with h | h
    · simp only [ite_eq_left h.symm]; exact (k1 (a2 h.symm)).1
    · simp only [ite_eq_right h.ne', sub_zero]
      exact (k1 (by rw [hup h]; exact top_ne_bot)).2 (hup h)
  · intro hn
    refine k2 ?_
    rcases lt_trichotomy H 0 with h | h | h
    · exact hdn h
    · by_contra h'; exact hn ⟨h.ge, fun _ => h'⟩
    · exact absurd ⟨h.le, fun e => absurd e h.ne'⟩ hn

/-- A unit still running at `a`, without a window. -/
lemma rate_running [U.NeBot] {a n : ℝ} {M : EReal} (hM : Tendsto (fun t => ((μ t : ℝ) : EReal)) U (𝓝 M)) :
    (H ≤ 0 ∧ (H = 0 → M ≠ ⊤) → Tendsto (fun t => rowTerm normF normDens ⟨.within a ⊤, ⊥, ⊤, n⟩ (μ t) (b t) - (by classical exact if H = 0 then log (1 - normF (μ t)) else 0)) U (𝓝 0)) ∧
      (¬(H ≤ 0 ∧ (H = 0 → M ≠ ⊤)) → Tendsto (fun t => rowTerm normF normDens ⟨.within a ⊤, ⊥, ⊤, n⟩ (μ t) (b t)) U atBot) := by
  have hL := normal_is_law
  obtain ⟨hup, hdn⟩ := rate_sides hp hb hH hM
  have cF : Continuous normF := continuous_iff_continuousAt.2 fun z => (hL.density z).continuousAt
  have c2 : Continuous fun z => log (1 - normF z) := (continuous_const.sub cF).log fun z => (sub_pos.2 (hL.F_lt_one z)).ne'
  have h1F : Tendsto (fun z => 1 - normF z) atTop (𝓝 0) := by have := hL.high.const_sub 1; rwa [sub_self] at this
  have h0F : Tendsto (fun z => 1 - normF z) atBot (𝓝 1) := by have := hL.low.const_sub 1; rwa [sub_zero] at this
  obtain ⟨k1, k2⟩ := free_side hb hM (T := fun t => rowTerm normF normDens ⟨.within a ⊤, ⊥, ⊤, n⟩ (μ t) (b t)) (f := fun z => log (1 - normF z)) (a := a) (L0 := ⊥) (L1 := ⊤)
    (fun t => by show log (chanceIn normF (μ t) (b t) a ⊤) - log (chanceIn normF (μ t) (b t) ⊥ ⊤) = _; rw [no_window_log, sub_zero, chanceIn, failedBy_coe, failedBy_top])
    c2 (Or.inl ⟨rfl, rfl⟩) (fun g h => log_to_zero (h0F.comp (EReal.tendsto_coe_nhds_bot_iff.1 h))) (fun g h => log_to_bot (fun t => sub_pos.2 (hL.F_lt_one _)) (h1F.comp (EReal.tendsto_coe_nhds_top_iff.1 h)))
  constructor
  · rintro ⟨a1, a2⟩
    rcases a1.eq_or_lt with h | h
    · simp only [ite_eq_left h]; exact (k1 (a2 h)).1
    · simp only [ite_eq_right h.ne, sub_zero]
      exact (k1 (by rw [hdn h]; exact bot_ne_top)).2 (hdn h)
  · intro hn
    refine k2 ?_
    rcases lt_trichotomy H 0 with h | h | h
    · exact absurd ⟨h.le, fun e => absurd e h.ne⟩ hn
    · by_contra h'; exact hn ⟨h.le, fun _ => h'⟩
    · exact hup h

/-- Without a window: a unit still running or found failed is as near as one likes to its term in the limit of the exponential way at the same `μ`, if it fits and its predictor does not run off to the
side that its row excludes; in all other cases the row falls to minus infinity. -/
lemma rate_free [U.NeBot] {row : LineRow} (hr : row.Legal) (hsay : row.Says) (hw : row.l = ⊥ ∧ row.r = ⊤) {M : EReal} (hM : Tendsto (fun t => ((μ t : ℝ) : EReal)) U (𝓝 M)) :
    (RateFits row H ∧ (H = 0 → Stays row M) → Tendsto (fun t => rowTerm normF normDens row (μ t) (b t) - rateTerm row H (μ t)) U (𝓝 0)) ∧
      (¬(RateFits row H ∧ (H = 0 → Stays row M)) → Tendsto (fun t => rowTerm normF normDens row (μ t) (b t)) U atBot) := by
  classical
  have fits : RateFits row H ↔ ¬(row.StartsInside ∧ row.EndsInside) ∧ (row.StartsInside → H ≤ 0) ∧ (row.EndsInside → 0 ≤ H) := by simp [RateFits, hw.1, hw.2]
  have stays : Stays row M ↔ (row.StartsInside → M ≠ ⊤) ∧ (row.EndsInside → M ≠ ⊥) := by simp [Stays, hw.1, hw.2]
  have term : ∀ m, rateTerm row H m = if H = 0 then (if row.EndsInside then log (normF m) else log (1 - normF m)) else 0 := fun m => by unfold rateTerm; rw [ite_eq_left hw]
  simp only [term]
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hw
  obtain ⟨rfl, rfl⟩ := hw
  by_cases both : LineRow.StartsInside ⟨seen, ⊥, ⊤, n⟩ ∧ LineRow.EndsInside ⟨seen, ⊥, ⊤, n⟩
  · refine ⟨fun h => absurd both (fits.1 h.1).1, fun _ => ?_⟩
    obtain ⟨C, hC⟩ := falls_with_shape norm_tame.toPeaked hr (start_real hr both.1) (end_real hr both.2)
    have lb : Tendsto (fun t => log (b t)) U atBot := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨hb, hp⟩)
    refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ C lb)
    filter_upwards [hp] with t ht
    have := hC (μ t) (b t) ht
    rw [no_window_log, sub_zero] at this; exact this
  cases seen with
  | «at» y => exact absurd ⟨trivial, EReal.coe_lt_top y⟩ both
  | within A B =>
    have hAB : A < B := hr.2.2.1
    by_cases he : B < ⊤
    · have hA : A = ⊥ := by by_contra h; exact both ⟨bot_lt_iff_ne_bot.2 h, he⟩
      subst hA
      obtain ⟨e, rfl⟩ : ∃ e : ℝ, B = e := by
        induction B with
        | bot => exact absurd hAB (lt_irrefl _)
        | top => exact absurd he (lt_irrefl _)
        | coe a => exact ⟨a, rfl⟩
      have hS : ¬LineRow.StartsInside ⟨.within ⊥ (e : EReal), ⊥, ⊤, n⟩ := fun h => lt_irrefl _ (show (⊥ : EReal) < ⊥ from h)
      have hE : LineRow.EndsInside ⟨.within ⊥ (e : EReal), ⊥, ⊤, n⟩ := he
      obtain ⟨k1, k2⟩ := rate_found hp hb hH (e := e) (n := n) hM
      have iff : (RateFits ⟨.within ⊥ (e : EReal), ⊥, ⊤, n⟩ H ∧ (H = 0 → Stays ⟨.within ⊥ (e : EReal), ⊥, ⊤, n⟩ M)) ↔ (0 ≤ H ∧ (H = 0 → M ≠ ⊥)) :=
        ⟨fun ⟨a, c⟩ => ⟨(fits.1 a).2.2 hE, fun h => (stays.1 (c h)).2 hE⟩, fun ⟨a, c⟩ => ⟨fits.2 ⟨both, fun h => absurd h hS, fun _ => a⟩, fun h => stays.2 ⟨fun h' => absurd h' hS, fun _ => c h⟩⟩⟩
      rw [iff]
      simp only [ite_eq_left hE]
      exact ⟨k1, k2⟩
    · have eB : B = ⊤ := top_le_iff.1 (not_lt.1 he)
      subst eB
      have hA : A ≠ ⊥ := by rintro rfl; simp [LineRow.Says] at hsay
      obtain ⟨a, rfl⟩ : ∃ a : ℝ, A = a := by
        induction A with
        | bot => exact absurd rfl hA
        | top => exact absurd hAB (lt_irrefl _)
        | coe a => exact ⟨a, rfl⟩
      have hS : LineRow.StartsInside ⟨.within (a : EReal) ⊤, ⊥, ⊤, n⟩ := EReal.bot_lt_coe a
      have hE : ¬LineRow.EndsInside ⟨.within (a : EReal) ⊤, ⊥, ⊤, n⟩ := he
      obtain ⟨k1, k2⟩ := rate_running hp hb hH (a := a) (n := n) hM
      have iff : (RateFits ⟨.within (a : EReal) ⊤, ⊥, ⊤, n⟩ H ∧ (H = 0 → Stays ⟨.within (a : EReal) ⊤, ⊥, ⊤, n⟩ M)) ↔ (H ≤ 0 ∧ (H = 0 → M ≠ ⊤)) :=
        ⟨fun ⟨a, c⟩ => ⟨(fits.1 a).2.1 hS, fun h => (stays.1 (c h)).1 hS⟩, fun ⟨a, c⟩ => ⟨fits.2 ⟨both, fun _ => a, fun h => absurd h hE⟩, fun h => stays.2 ⟨fun _ => c h, fun h' => absurd h' hE⟩⟩⟩
      rw [iff]
      simp only [ite_eq_right hE]
      exact ⟨k1, k2⟩

end

#print axioms rate_free
#print axioms rate_window

end Surpyval.TruncatedRegressions
