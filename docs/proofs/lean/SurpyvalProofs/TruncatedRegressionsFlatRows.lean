import SurpyvalProofs.TruncatedRegressionsWayRows

/-!
# What a row tends to as the shape goes to 0, logistic law

For Theorem 19 of `docs/proofs/truncated_regressions.rst`, case B: whatever the predictor does, a row is as near as one likes to its term in the limit of the flat way, or it falls to minus infinity
(`flat_row`).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {X : Type*} {U : Filter X} {μ b : X → ℝ}

/-! ## The logistic law: the shape goes to 0 -/

lemma lip_of_slope {f f' : ℝ → ℝ} (d : ∀ z, HasDerivAt f (f' z) z) (h : ∀ z, |f' z| ≤ 1) (u v : ℝ) : |f v - f u| ≤ |v - u| := by
  have := Convex.norm_image_sub_le_of_norm_deriv_le (𝕜 := ℝ) (f := f) (s := univ) (C := 1) (fun z _ => (d z).differentiableAt) (fun z _ => by rw [(d z).deriv]; exact h z) convex_univ (mem_univ u) (mem_univ v)
  simpa using this

/-- The logs of the logistic law's chances and density move no faster than `z`. -/
lemma logis_lip (u v : ℝ) : |log (logisF v) - log (logisF u)| ≤ |v - u| ∧ |log (1 - logisF v) - log (1 - logisF u)| ≤ |v - u| ∧ |log (logisDens v) - log (logisDens u)| ≤ |v - u| := by
  have p : ∀ z, 0 < logisF z := logis_tame.F_pos
  have o : ∀ z, 0 < 1 - logisF z := fun z => sub_pos.2 (logis_tame.F_lt_one z)
  have dF : ∀ z, HasDerivAt logisF (logisF z * (1 - logisF z)) z := logis_tame.density
  have d1 : ∀ z, HasDerivAt (fun z => log (logisF z)) (1 - logisF z) z := fun z => ((dF z).log (p z).ne').congr_deriv (mul_div_cancel_left₀ _ (p z).ne')
  have d2 : ∀ z, HasDerivAt (fun z => log (1 - logisF z)) (-logisF z) z := fun z =>
    (((dF z).const_sub 1).log (o z).ne').congr_deriv (by rw [neg_div, mul_div_assoc, div_self (o z).ne', mul_one])
  have b1 : ∀ z, |1 - logisF z| ≤ 1 := fun z => by rw [abs_le]; constructor <;> linarith [p z, o z]
  have b2 : ∀ z, |-logisF z| ≤ 1 := fun z => by rw [abs_le]; constructor <;> linarith [p z, o z]
  refine ⟨lip_of_slope d1 b1 u v, lip_of_slope d2 b2 u v, ?_⟩
  have e : ∀ z, log (logisDens z) = log (logisF z) + log (1 - logisF z) := fun z => log_mul (p z).ne' (o z).ne'
  have b3 : ∀ z, |1 - logisF z + -logisF z| ≤ 1 := fun z => by rw [abs_le]; constructor <;> linarith [p z, o z]
  rw [e, e]
  exact lip_of_slope (f := fun z => log (logisF z) + log (1 - logisF z)) (fun z => (d1 z).add (d2 z)) b3 u v

/-- The length of what is known: 1 for an exact failure. -/
noncomputable def seenLength (row : LineRow) : ℝ := match row.seen with
  | .at _ => 1
  | .within A B => B.toReal - A.toReal

open Classical in
/-- What a row adds to the limit of the flat way: `log Φ(m)` or `log S(m)` for a unit without a window, found failed or still running; in a window with two finite ends the log of the share of its
length; 0 for the others. -/
noncomputable def flatTerm (row : LineRow) (m : ℝ) : ℝ :=
  if row.l = ⊥ ∧ row.r = ⊤ then (if row.EndsInside then log (logisF m) else log (1 - logisF m))
  else if row.l ≠ ⊥ ∧ row.r ≠ ⊤ then log (seenLength row / (row.r.toReal - row.l.toReal)) else 0

/-- What the flat way asks of a row. -/
def FlatFits (row : LineRow) : Prop :=
  (row.l = ⊥ ∧ row.r = ⊤ → ¬(row.StartsInside ∧ row.EndsInside)) ∧ (row.l ≠ ⊥ ∧ row.r = ⊤ → ¬row.EndsInside) ∧ (row.l = ⊥ ∧ row.r ≠ ⊤ → ¬row.StartsInside)

section flat
variable (hp : ∀ᶠ t in U, 0 < b t) (hb : Tendsto b U (𝓝 0))
include hp hb

omit hp in
lemma shrink {f : X → ℝ} {c : ℝ} (h : ∀ᶠ t in U, |f t| ≤ b t * c) : Tendsto f U (𝓝 0) := by
  have : Tendsto (fun t => b t * c) U (𝓝 0) := by simpa using hb.mul_const c
  exact squeeze_zero_norm' (by simpa [Real.norm_eq_abs] using h) this

/-- A unit that came late, in a window without an end. -/
lemma flat_late [U.NeBot] {row : LineRow} (hr : row.l < row.r) (hw : ∀ A B, row.seen = .within A B → row.l ≤ A ∧ A < B) (hs : ∀ s : ℝ, row.seen = .at s → row.l ≤ s) (h1 : row.l ≠ ⊥) (h2 : row.r = ⊤) :
    (¬row.EndsInside → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U (𝓝 0)) ∧
      (row.EndsInside → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U atBot) := by
  have hL := logis_tame.toLogConcaveLaw
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hr hw hs h1 h2
  subst h2
  obtain ⟨l, rfl⟩ : ∃ a : ℝ, l = a := by
    induction l with
    | bot => exact absurd rfl h1
    | top => exact absurd hr (lt_irrefl _)
    | coe a => exact ⟨a, rfl⟩
  have S : ∀ v μ b : ℝ, chanceIn logisF μ b v ⊤ = 1 - logisF (μ + b * v) := fun v μ b => by simp [chanceIn]
  have Sp : ∀ z, 0 < 1 - logisF z := fun z => sub_pos.2 (logis_tame.F_lt_one z)
  -- the chance to have gone on from `u` to `v`
  have on : ∀ {u v μ b : ℝ}, u ≤ v → 0 < b → (1 - logisF (μ + b * u)) * (1 - b * (v - u)) ≤ 1 - logisF (μ + b * v) := fun {u v μ b} huv hb => by
    have k := (logis_lip (μ + b * u) (μ + b * v)).2.1
    rw [show μ + b * v - (μ + b * u) = b * (v - u) by ring, abs_of_nonneg (mul_nonneg hb.le (sub_nonneg.2 huv))] at k
    have k2 := (abs_le.1 k).1
    have : (1 - logisF (μ + b * u)) * exp (-(b * (v - u))) ≤ 1 - logisF (μ + b * v) := by
      calc (1 - logisF (μ + b * u)) * exp (-(b * (v - u))) = exp (log (1 - logisF (μ + b * u)) + -(b * (v - u))) := by rw [exp_add, exp_log (Sp _)]
        _ ≤ exp (log (1 - logisF (μ + b * v))) := exp_le_exp.2 (by linarith)
        _ = _ := exp_log (Sp _)
    refine le_trans (mul_le_mul_of_nonneg_left ?_ (Sp _).le) this
    linarith [add_one_le_exp (-(b * (v - u)))]
  cases seen with
  | «at» s =>
    refine ⟨fun h => absurd (EReal.coe_lt_top s) h, fun _ => ?_⟩
    have hls : l ≤ s := EReal.coe_le_coe_iff.1 (hs s rfl)
    simp only [rowTerm_eq]
    refine log_share_falls (hp.mono fun t ht => mul_pos ht (logis_tame.pos _)) (hp.mono fun t ht => chanceIn_pos hL ht (EReal.coe_lt_top l)) (squeeze_zero' ?_ ?_ hb)
    · filter_upwards [hp] with t ht using (div_pos (mul_pos ht (logis_tame.pos _)) (chanceIn_pos hL ht (EReal.coe_lt_top l))).le
    · filter_upwards [hp] with t ht
      show b t * logisDens (μ t + b t * s) / chanceIn logisF (μ t) (b t) l ⊤ ≤ b t
      rw [S, div_le_iff₀ (Sp _)]
      refine mul_le_mul_of_nonneg_left ?_ ht.le
      have m := logis_tame.strictMono.monotone (show μ t + b t * l ≤ μ t + b t * s by have := mul_le_mul_of_nonneg_left hls ht.le; linarith)
      show logisF (μ t + b t * s) * (1 - logisF (μ t + b t * s)) ≤ _
      nlinarith [logis_tame.F_pos (μ t + b t * s), logis_tame.F_lt_one (μ t + b t * s)]
  | within A B =>
    obtain ⟨hlA, hAB⟩ := hw A B rfl
    obtain ⟨a, rfl⟩ : ∃ a : ℝ, A = a := by
      induction A with
      | bot => exact absurd hlA (not_le.2 (EReal.bot_lt_coe l))
      | top => exact absurd hAB (not_lt.2 le_top)
      | coe a => exact ⟨a, rfl⟩
    have hla : l ≤ a := EReal.coe_le_coe_iff.1 hlA
    constructor
    · intro h
      have eB : B = ⊤ := top_le_iff.1 (not_lt.1 h)
      subst eB
      refine shrink hb (c := a - l) ?_
      filter_upwards [hp] with t ht
      show |log (chanceIn logisF (μ t) (b t) a ⊤) - log (chanceIn logisF (μ t) (b t) l ⊤)| ≤ _
      rw [S, S]
      refine (logis_lip _ _).2.1.trans (le_of_eq ?_)
      rw [show μ t + b t * a - (μ t + b t * l) = b t * (a - l) by ring, abs_of_nonneg (mul_nonneg ht.le (sub_nonneg.2 hla))]
    · intro h
      obtain ⟨e, rfl⟩ : ∃ e : ℝ, B = e := by
        induction B with
        | bot => exact absurd hAB (not_lt.2 bot_le)
        | top => exact absurd h (lt_irrefl _)
        | coe a => exact ⟨a, rfl⟩
      have hae : a < e := EReal.coe_lt_coe_iff.1 hAB
      simp only [rowTerm_eq]
      have lim : Tendsto (fun t => b t * (e - a)) U (𝓝 0) := by simpa using hb.mul_const (e - a)
      refine log_share_falls (hp.mono fun t ht => chanceIn_pos hL ht hAB) (hp.mono fun t ht => chanceIn_pos hL ht (EReal.coe_lt_top l)) (squeeze_zero' ?_ ?_ lim)
      · filter_upwards [hp] with t ht using (div_pos (chanceIn_pos hL ht hAB) (chanceIn_pos hL ht (EReal.coe_lt_top l))).le
      · filter_upwards [hp] with t ht
        show chanceIn logisF (μ t) (b t) a e / chanceIn logisF (μ t) (b t) l ⊤ ≤ _
        rw [S, div_le_iff₀ (Sp _)]
        have k := on (μ := μ t) hae.le ht
        have m := logis_tame.strictMono.monotone (show μ t + b t * l ≤ μ t + b t * a by have := mul_le_mul_of_nonneg_left hla ht.le; linarith)
        have n0 : 0 ≤ b t * (e - a) := mul_nonneg ht.le (sub_pos.2 hae).le
        simp only [chanceIn, failedBy_coe]
        nlinarith

open Classical in
/-- **A row as the shape goes to 0**, wherever its predictor goes: it is as near as one likes to its term in the limit of the flat way at the same `μ`, if it fits, and falls to minus infinity if not. -/
lemma flat_row [U.NeBot] {row : LineRow} (hr : row.Legal) (hsay : row.Says) : (FlatFits row → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t) - flatTerm row (μ t)) U (𝓝 0)) ∧
    (¬FlatFits row → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U atBot) := by
  have hL := logis_tame.toLogConcaveLaw
  have hlr : row.l < row.r := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact hr.2.1.trans_le hr.2.2
    | within A B => exact hr.2.1.trans_lt (hr.2.2.1.trans_le hr.2.2.2)
  by_cases h1 : row.l = ⊥ <;> by_cases h2 : row.r = ⊤
  · -- no window
    have fits : FlatFits row ↔ ¬(row.StartsInside ∧ row.EndsInside) := by simp [FlatFits, h1, h2]
    have term : ∀ m, flatTerm row m = if row.EndsInside then log (logisF m) else log (1 - logisF m) := fun m => by unfold flatTerm; rw [ite_eq_left ⟨h1, h2⟩]
    rw [fits]
    simp only [term]
    obtain ⟨seen, l, r, n⟩ := row
    simp only at h1 h2
    subst h1 h2
    have one : ∀ μ b, log (chanceIn logisF μ b ⊥ ⊤) = 0 := fun μ b => by simp [chanceIn]
    constructor
    · intro hn
      cases seen with
      | «at» y => exact absurd ⟨trivial, EReal.coe_lt_top y⟩ hn
      | within A B =>
        have hAB : A < B := hr.2.2.1
        by_cases he : B < ⊤
        · have hA : A = ⊥ := by by_contra h; exact hn ⟨bot_lt_iff_ne_bot.2 h, he⟩
          subst hA
          obtain ⟨e, rfl⟩ : ∃ e : ℝ, B = e := by
            induction B with
            | bot => exact absurd hAB (lt_irrefl _)
            | top => exact absurd he (lt_irrefl _)
            | coe a => exact ⟨a, rfl⟩
          refine shrink hb (c := |e|) ?_
          filter_upwards [hp] with t ht
          rw [ite_eq_left (show LineRow.EndsInside ⟨.within ⊥ (e : EReal), ⊥, ⊤, n⟩ from he)]
          show |log (chanceIn logisF (μ t) (b t) ⊥ e) - log (chanceIn logisF (μ t) (b t) ⊥ ⊤) - log (logisF (μ t))| ≤ _
          rw [one, sub_zero, show chanceIn logisF (μ t) (b t) ⊥ e = logisF (μ t + b t * e) by simp [chanceIn]]
          refine (logis_lip _ _).1.trans (le_of_eq ?_)
          rw [add_sub_cancel_left, abs_mul, abs_of_pos ht]
        · have eB : B = ⊤ := top_le_iff.1 (not_lt.1 he)
          subst eB
          rcases eq_or_ne A ⊥ with rfl | hA
          · exact absurd hsay (by simp [LineRow.Says])
          · obtain ⟨a, rfl⟩ : ∃ a : ℝ, A = a := by
              induction A with
              | bot => exact absurd rfl hA
              | top => exact absurd hAB (lt_irrefl _)
              | coe a => exact ⟨a, rfl⟩
            refine shrink hb (c := |a|) ?_
            filter_upwards [hp] with t ht
            rw [ite_eq_right (show ¬LineRow.EndsInside ⟨.within (a : EReal) ⊤, ⊥, ⊤, n⟩ from he)]
            show |log (chanceIn logisF (μ t) (b t) a ⊤) - log (chanceIn logisF (μ t) (b t) ⊥ ⊤) - log (1 - logisF (μ t))| ≤ _
            rw [one, sub_zero, show chanceIn logisF (μ t) (b t) a ⊤ = 1 - logisF (μ t + b t * a) by simp [chanceIn]]
            refine (logis_lip _ _).2.1.trans (le_of_eq ?_)
            rw [add_sub_cancel_left, abs_mul, abs_of_pos ht]
    · intro hn
      obtain ⟨hs, he⟩ := not_not.1 hn
      obtain ⟨⟨s, hs'⟩, e, he'⟩ : (∃ s, StartsAt ⟨seen, ⊥, ⊤, n⟩ s) ∧ ∃ e, EndsAt ⟨seen, ⊥, ⊤, n⟩ e := by
        cases seen with
        | «at» y => exact ⟨⟨y, rfl⟩, y, rfl⟩
        | within A B =>
          have hAB : A < B := hr.2.2.1
          constructor
          · induction A with
            | bot => exact absurd hs (lt_irrefl _)
            | top => exact absurd hAB (not_lt.2 le_top)
            | coe a => exact ⟨a, rfl⟩
          · induction B with
            | bot => exact absurd hAB (not_lt.2 bot_le)
            | top => exact absurd he (lt_irrefl _)
            | coe a => exact ⟨a, rfl⟩
      obtain ⟨C, hC⟩ := falls_with_shape logis_tame.toPeaked hr hs' he'
      have lb : Tendsto (fun t => log (b t)) U atBot := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨hb, hp⟩)
      refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ C lb)
      filter_upwards [hp] with t ht
      have := hC (μ t) (b t) ht
      rw [one, sub_zero] at this; exact this
  · -- from the start, with an end: the mirror image
    have fits : FlatFits row ↔ ¬row.StartsInside := by simp [FlatFits, h1, h2]
    have term : ∀ m, flatTerm row m = 0 := fun m => by unfold flatTerm; rw [ite_eq_right (by simp [h2]), ite_eq_right (by simp [h1])]
    have ends : (turned row).EndsInside ↔ row.StartsInside := by
      obtain ⟨seen, l, r, n⟩ := row
      simp only at h1
      subst h1
      cases seen with
      | «at» y => simp only [turned, LineRow.EndsInside, LineRow.StartsInside, iff_true]; rw [EReal.neg_bot]; exact EReal.coe_lt_top _
      | within A B => simp only [turned, LineRow.EndsInside, LineRow.StartsInside]; exact EReal.neg_lt_neg_iff
    have k := flat_late (μ := fun t => -μ t) hp hb (row := turned row) (EReal.neg_lt_neg_iff.2 hlr) (fun A B h => by
        obtain ⟨seen, l, r, n⟩ := row
        cases seen with
        | «at» y => simp [turned] at h
        | within A' B' =>
          simp only [turned, LineSeen.within.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          exact ⟨EReal.neg_le_neg_iff.2 hr.2.2.2, EReal.neg_lt_neg_iff.2 hr.2.2.1⟩)
      (fun s h => by
        obtain ⟨seen, l, r, n⟩ := row
        cases seen with
        | within A B => simp [turned] at h
        | «at» y =>
          simp only [turned, LineSeen.at.injEq] at h
          subst h
          show -r ≤ ((-y : ℝ) : EReal)
          rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.2 hr.2.2)
      (fun h => h2 (by simpa [turned] using h)) (by simp [turned, h1])
    simp only [logis_turned] at k
    rw [fits, ← ends]
    refine ⟨fun h => by simpa [term] using k.1 h, fun h => k.2 (not_not.1 h)⟩
  · have fits : FlatFits row ↔ ¬row.EndsInside := by simp [FlatFits, h1, h2]
    have term : ∀ m, flatTerm row m = 0 := fun m => by unfold flatTerm; rw [ite_eq_right (by simp [h1]), ite_eq_right (by simp [h2])]
    have k := flat_late (μ := μ) hp hb (row := row) hlr (fun A B h => by have := hr.2; rw [h] at this; exact ⟨this.1, this.2.1⟩) (fun s h => by have := hr.2; rw [h] at this; exact this.1.le) h1 h2
    rw [fits]
    exact ⟨fun h => by simpa [term] using k.1 h, fun h => k.2 (not_not.1 h)⟩
  · -- a window with two finite ends
    have fits : FlatFits row := by simp [FlatFits, h1, h2]
    refine ⟨fun _ => ?_, fun h => absurd fits h⟩
    have term : ∀ m, flatTerm row m = log (seenLength row / (row.r.toReal - row.l.toReal)) := fun m => by
      unfold flatTerm; rw [ite_eq_right (by simp [h1]), ite_eq_left ⟨h1, h2⟩]
    simp only [term]
    obtain ⟨seen, l, r, n⟩ := row
    simp only at h1 h2 hlr
    obtain ⟨l, rfl⟩ : ∃ a : ℝ, l = a := by
      induction l with
      | bot => exact absurd rfl h1
      | top => exact absurd hlr (not_lt.2 le_top)
      | coe a => exact ⟨a, rfl⟩
    obtain ⟨r, rfl⟩ : ∃ a : ℝ, r = a := by
      induction r with
      | bot => exact absurd hlr (not_lt.2 bot_le)
      | top => exact absurd rfl h2
      | coe a => exact ⟨a, rfl⟩
    have hlr := EReal.coe_lt_coe_iff.1 hlr
    -- a chance is its length times the density somewhere
    have mean : ∀ {u v μ b : ℝ}, 0 < b → u < v → ∃ ξ ∈ Ioo u v, chanceIn logisF μ b u v = b * logisDens (μ + b * ξ) * (v - u) := fun {u v μ b} hb huv => by
      have d : ∀ w, HasDerivAt (fun w => logisF (μ + b * w)) (logisDens (μ + b * w) * b) w := fun w =>
        ((show HasDerivAt logisF (logisDens (μ + b * w)) (μ + b * w) from logis_tame.density _).comp (h := fun w => μ + b * w) w (((hasDerivAt_id w).const_mul b).const_add μ)).congr_deriv (by rw [mul_one])
      obtain ⟨ξ, hξ, e⟩ := exists_hasDerivAt_eq_slope (fun w => logisF (μ + b * w)) _ huv (fun w _ => (d w).continuousAt.continuousWithinAt) fun w _ => d w
      refine ⟨ξ, hξ, ?_⟩
      rw [eq_div_iff (sub_pos.2 huv).ne'] at e
      simp only [chanceIn, failedBy_coe]; linarith
    have gp : ∀ z, 0 < logisDens z := logis_tame.pos
    -- the log of the chance of the window, and of what is seen, next to `log b + log (density at l)`
    have near : ∀ {ξ μ b : ℝ}, 0 < b → ξ ∈ Icc l r → |log (logisDens (μ + b * ξ)) - log (logisDens (μ + b * l))| ≤ b * (r - l) := fun {ξ μ b} hb hξ => by
      refine (logis_lip _ _).2.2.trans ?_
      rw [show μ + b * ξ - (μ + b * l) = b * (ξ - l) by ring, abs_of_nonneg (mul_nonneg hb.le (sub_nonneg.2 hξ.1))]
      exact mul_le_mul_of_nonneg_left (by linarith [hξ.2]) hb.le
    have seenIt : ∀ {μ b : ℝ}, 0 < b → ∃ ξ ∈ Icc l r, 0 < seenLength ⟨seen, l, r, n⟩ ∧ seenChance logisF logisDens ⟨seen, l, r, n⟩ μ b = b * logisDens (μ + b * ξ) * seenLength ⟨seen, l, r, n⟩ := fun {μ b} hb => by
      cases seen with
      | «at» y => exact ⟨y, ⟨(EReal.coe_lt_coe_iff.1 hr.2.1).le, EReal.coe_le_coe_iff.1 hr.2.2⟩, one_pos, by simp [seenChance, seenLength]⟩
      | within A B =>
        obtain ⟨-, hlA, hAB, hBr⟩ := hr
        simp only at hlA hAB hBr
        obtain ⟨a, rfl⟩ : ∃ a : ℝ, A = a := by
          induction A with
          | bot => exact absurd hlA (not_le.2 (EReal.bot_lt_coe l))
          | top => exact absurd hAB (not_lt.2 le_top)
          | coe a => exact ⟨a, rfl⟩
        obtain ⟨e, rfl⟩ : ∃ a : ℝ, B = a := by
          induction B with
          | bot => exact absurd hAB (not_lt.2 bot_le)
          | top => exact absurd hBr (not_le.2 (EReal.coe_lt_top r))
          | coe a => exact ⟨a, rfl⟩
        have hAB := EReal.coe_lt_coe_iff.1 hAB
        obtain ⟨ξ, hξ, eq⟩ := mean (μ := μ) hb hAB
        refine ⟨ξ, ⟨(EReal.coe_le_coe_iff.1 hlA).trans hξ.1.le, hξ.2.le.trans (EReal.coe_le_coe_iff.1 hBr)⟩, by simpa [seenLength] using hAB, ?_⟩
        simpa [seenChance, seenLength] using eq
    refine shrink hb (c := 2 * (r - l)) ?_
    filter_upwards [hp] with t ht
    obtain ⟨ξ, hξ, sl, e1⟩ := seenIt (μ := μ t) ht
    obtain ⟨η, hη, e2⟩ := mean (μ := μ t) ht hlr
    rw [rowTerm_eq, e1, e2, log_mul (mul_pos ht (gp _)).ne' sl.ne', log_mul ht.ne' (gp _).ne', log_mul (mul_pos ht (gp _)).ne' (sub_pos.2 hlr).ne', log_mul ht.ne' (gp _).ne']
    simp only [EReal.toReal_coe]
    rw [log_div sl.ne' (sub_pos.2 hlr).ne']
    have n1 := near (μ := μ t) ht hξ
    have n2 := near (μ := μ t) ht ⟨hη.1.le, hη.2.le⟩
    rw [abs_le] at n1 n2 ⊢
    constructor <;> linarith [n1.1, n1.2, n2.1, n2.2]

end flat

#print axioms logis_lip
#print axioms flat_row

end Surpyval.TruncatedRegressions
