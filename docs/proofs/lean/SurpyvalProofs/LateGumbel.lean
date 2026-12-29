import SurpyvalProofs.LateUnits

/-!
# The Gumbel and the GumbelLEV

`docs/proofs/weibull_direct_late.rst` for the two families whose logs, or whose logs turned round, are a Weibull's. The rows are what the package solves: for a Gumbel failures at known ages and units still running, each watched from an age of its own or from the start (`tl`);
for a GumbelLEV failures at known ages and units found failed, each in a window that ends at an age of its own or never (`tr`). A failure at the very end of its window is allowed.

* `gumbel_is_score`: with `b = 1 / sigma` the log-likelihood is that of `LateMeasure.lean`. `lev_is_gumbel`: a GumbelLEV is a Gumbel of the ages with the other sign.
* `gumbel_best_iff`, `gumbel_top_is_best`: the best answer, by an equation; one peak at most, and it is the best answer.
* `gumbel_exists_start`, `gumbel_exists_late`: when there is one.
* `gumbel_look_start`, `gumbel_look_late`: one look says what any other Gumbel can have more.

The steps and the search are those of `LateMeasureSteps.lean` for `watch units`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LateGumbel

open LateMeasure LateUnits

/-! ## The laws, as in the package -/

/-- `Gumbel.sf` -/
noncomputable def gumbelSurv (mu sigma x : ℝ) : ℝ := exp (-exp ((x - mu) / sigma))

/-- `Gumbel.df` -/
noncomputable def gumbelDens (mu sigma x : ℝ) : ℝ := 1 / sigma * exp ((x - mu) / sigma - exp ((x - mu) / sigma))

/-- `GumbelLEV.ff` -/
noncomputable def levFail (mu sigma x : ℝ) : ℝ := exp (-exp (-(x - mu) / sigma))

/-- `GumbelLEV.df` -/
noncomputable def levDens (mu sigma x : ℝ) : ℝ := 1 / sigma * exp (-(x - mu) / sigma - exp (-(x - mu) / sigma))

/-- What a unit adds for a Gumbel, given that it lived to its entry. -/
noncomputable def gumbelRow (mu sigma : ℝ) (u : Watchee) : ℝ :=
  u.n * ((if u.failed then log (gumbelDens mu sigma u.t) else log (gumbelSurv mu sigma u.t)) - match u.a with
    | none => 0
    | some a => log (gumbelSurv mu sigma a))

noncomputable def gumbelLik (units : List Watchee) (mu sigma : ℝ) : ℝ := (units.map (gumbelRow mu sigma)).sum

/-- A row of a GumbelLEV: a failure at the known age `x` or a unit found failed at it, in the data because it failed by `r` (`none`: a window without an end). -/
structure LevRow where
  x : ℝ
  known : Bool
  r : Option ℝ
  n : ℝ

noncomputable def LevRow.lik (mu sigma : ℝ) (row : LevRow) : ℝ :=
  row.n * ((if row.known then log (levDens mu sigma row.x) else log (levFail mu sigma row.x)) - match row.r with
    | none => 0
    | some r => log (levFail mu sigma r))

noncomputable def levLik (rows : List LevRow) (mu sigma : ℝ) : ℝ := (rows.map (LevRow.lik mu sigma)).sum

/-- The same unit with the time turned round. -/
def LevRow.back (row : LevRow) : Watchee := ⟨-row.x, row.known, row.r.map fun r => -r, row.n⟩

/-- **A GumbelLEV is a Gumbel turned round.** -/
theorem lev_is_gumbel (rows : List LevRow) (mu sigma : ℝ) : levLik rows mu sigma = gumbelLik (rows.map LevRow.back) (-mu) sigma := by
  suffices key : ∀ row : LevRow, LevRow.lik mu sigma row = gumbelRow (-mu) sigma row.back by
    unfold levLik gumbelLik
    rw [List.map_map, show LevRow.lik mu sigma = gumbelRow (-mu) sigma ∘ LevRow.back from funext key]
  intro row
  have e : ∀ x, (-x - -mu) / sigma = -(x - mu) / sigma := fun x => by ring
  have e1 : ∀ x, gumbelSurv (-mu) sigma (-x) = levFail mu sigma x := fun x => by unfold gumbelSurv levFail; rw [e]
  have e2 : ∀ x, gumbelDens (-mu) sigma (-x) = levDens mu sigma x := fun x => by unfold gumbelDens levDens; rw [e]
  obtain ⟨x, known, r, n⟩ := row
  show LevRow.lik mu sigma ⟨x, known, r, n⟩ = gumbelRow (-mu) sigma ⟨-x, known, r.map fun r => -r, n⟩
  cases r with
  | none => simp only [LevRow.lik, gumbelRow, Option.map_none, e1, e2]
  | some r => simp only [LevRow.lik, gumbelRow, Option.map_some, e1, e2]

/-- The two rows are legal together: a failure may be at the end of its window. -/
lemma back_legal (row : LevRow) : row.back.Legal ↔ 0 < row.n ∧ ∀ r, row.r = some r → row.x ≤ r := by
  unfold Watchee.Legal LevRow.back
  refine and_congr_right fun _ => ⟨fun h r hr => ?_, fun h a ha => ?_⟩
  · have := h (-r) (by simp [hr]); linarith
  · obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp ha
    have := h r hr; linarith

/-! ## The likelihood -/

/-- The hazard at the time 0. -/
noncomputable def rateOf (mu sigma : ℝ) : ℝ := 1 / sigma * exp (-(mu / sigma))

lemma rate_pos (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) : 0 < rateOf mu sigma := by unfold rateOf; positivity

/-- The Gumbel of a shape and a rate. -/
noncomputable def placeOf (b m : ℝ) : ℝ := (log b - log m) / b

lemma place_rate (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) : placeOf (1 / sigma) (rateOf mu sigma) = mu := by
  unfold placeOf rateOf
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp]; field_simp; ring

lemma rate_place {b m : ℝ} (hb : 0 < b) (hm : 0 < m) : rateOf (placeOf b m) (1 / b) = m := by
  unfold placeOf rateOf
  have : -((log b - log m) / b / (1 / b)) = log m - log b := by field_simp; ring
  rw [this, exp_sub, exp_log hm, exp_log hb]; field_simp

variable {units : List Watchee} (h : ∀ u ∈ units, u.Legal)

include h in
/-- **The log-likelihood of a Gumbel**, in the terms of `LateMeasure.lean`. -/
theorem gumbel_is_score (hd : ∃ u ∈ units, u.failed = true) (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) :
    gumbelLik units mu sigma = score (watch units) (failures units) (meanFailed units) (1 / sigma) (rateOf mu sigma) := by
  have hb : 0 < 1 / sigma := by positivity
  have hr := failures_pos h hd
  set b := 1 / sigma with hbd
  set m := rateOf mu sigma with hm
  have m0 : 0 < m := rate_pos mu hs
  have E : ∀ x, exp ((x - mu) / sigma) = m * (exp (b * x) / b) := fun x => by
    rw [hm, hbd]; unfold rateOf
    rw [show (x - mu) / sigma = -(mu / sigma) + 1 / sigma * x by ring, exp_add]; field_simp
  have lS : ∀ x, log (gumbelSurv mu sigma x) = -(m * (exp (b * x) / b)) := fun x => by unfold gumbelSurv; rw [log_exp, E]
  have ld : ∀ x, log (gumbelDens mu sigma x) = log m + b * x - m * (exp (b * x) / b) := fun x => by
    unfold gumbelDens
    rw [log_mul (by positivity) (exp_pos _).ne', log_exp, E, hm]; unfold rateOf
    rw [log_mul (by positivity) (exp_pos _).ne', log_exp, hbd]; ring
  have row : ∀ u : Watchee, gumbelRow mu sigma u = (if u.failed then u.n else 0) * log m + b * (if u.failed then u.n * u.t else 0) - m * (u.n * u.grown b) := fun u => by
    unfold gumbelRow Watchee.grown
    cases ha : u.a <;> cases hf : u.failed <;> simp only [lS, ld, Bool.false_eq_true, ite_true, ite_false] <;> ring
  have total : ∀ l : List Watchee, (l.map (gumbelRow mu sigma)).sum = (l.map fun u => if u.failed then u.n else 0).sum * log m + b * (l.map fun u => if u.failed then u.n * u.t else 0).sum -
      m * (l.map fun u => u.n * u.grown b).sum := by
    intro l
    induction l with
    | nil => simp
    | cons u l ih => simp only [List.map_cons, List.sum_cons]; rw [ih, row]; ring
  unfold gumbelLik score
  rw [total, (whole_units h hb).2]
  have : failures units * (b * meanFailed units) = b * (units.map fun u => if u.failed then u.n * u.t else 0).sum := by unfold meanFailed; field_simp
  rw [this]; rfl

/-! ## The best answer -/

def IsGumbelBest (units : List Watchee) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ mu' sigma', 0 < sigma' → gumbelLik units mu' sigma' ≤ gumbelLik units mu sigma

/-- No other one near it is higher. -/
def IsGumbelTop (units : List Watchee) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (mu, sigma), gumbelLik units p.1 p.2 ≤ gumbelLik units mu sigma

/-- The equations of a best answer: the mean moment under watch, weighted by `exp (t / sigma)`, is the mean time of the failures, and the expected number of failures is their number. -/
def Balanced (units : List Watchee) (mu sigma : ℝ) : Prop :=
  0 < sigma ∧ off (watch units) (meanFailed units) (1 / sigma) = 0 ∧ rateOf mu sigma = failures units / whole (watch units) (1 / sigma)

def IsLevBest (rows : List LevRow) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ mu' sigma', 0 < sigma' → levLik rows mu' sigma' ≤ levLik rows mu sigma

def IsLevTop (rows : List LevRow) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (mu, sigma), levLik rows p.1 p.2 ≤ levLik rows mu sigma

/-- **The best GumbelLEV** is the best Gumbel of the ages turned round, with the other sign of the place. -/
theorem lev_best_iff (rows : List LevRow) (mu sigma : ℝ) : IsLevBest rows mu sigma ↔ IsGumbelBest (rows.map LevRow.back) (-mu) sigma := by
  refine and_congr_right fun _ => ⟨fun h mu' s' hs' => ?_, fun h mu' s' hs' => ?_⟩
  · have := h (-mu') s' hs'
    rwa [lev_is_gumbel, lev_is_gumbel, neg_neg] at this
  · rw [lev_is_gumbel, lev_is_gumbel]; exact h _ s' hs'

/-- And so are the tops. -/
theorem lev_top_iff (rows : List LevRow) (mu sigma : ℝ) : IsLevTop rows mu sigma ↔ IsGumbelTop (rows.map LevRow.back) (-mu) sigma := by
  refine and_congr_right fun _ => ⟨fun h => ?_, fun h => ?_⟩
  · have c : Tendsto (fun p : ℝ × ℝ => (-p.1, p.2)) (𝓝 (-mu, sigma)) (𝓝 (mu, sigma)) := by
      have := (show Continuous fun p : ℝ × ℝ => (-p.1, p.2) by fun_prop).tendsto (-mu, sigma)
      simpa using this
    filter_upwards [c.eventually h] with p hp
    rwa [lev_is_gumbel, lev_is_gumbel, neg_neg] at hp
  · have c : Tendsto (fun p : ℝ × ℝ => (-p.1, p.2)) (𝓝 (mu, sigma)) (𝓝 (-mu, sigma)) := (show Continuous fun p : ℝ × ℝ => (-p.1, p.2) by fun_prop).tendsto (mu, sigma)
    filter_upwards [c.eventually h] with p hp
    rw [lev_is_gumbel, lev_is_gumbel]; exact hp

lemma units_watched (h : ∀ u ∈ units, u.Legal) (hs : ∃ u ∈ units, u.Seen) : Watched (watch units) (Set.Ioi 0) := by
  obtain ⟨al, M, h1, hw⟩ := between_exists units
  by_cases hl : ∃ u ∈ units, u.a = none
  · exact (units_tail hw h h1.le hl).watched
  · exact (units_inside hw h (fun u hu e => hl ⟨u, hu, e⟩) hs).watched_pos

variable (hd : ∃ u ∈ units, u.failed = true) (hs : ∃ u ∈ units, u.Seen)

include h hd hs

/-- **The best Gumbel.** -/
theorem gumbel_best_iff (mu sigma : ℝ) : IsGumbelBest units mu sigma ↔ Balanced units mu sigma := by
  have H := units_watched h hs
  have hr := failures_pos h hd
  have k := score_best_iff H hr (meanFailed units) (1 / sigma) (rateOf mu sigma)
  constructor
  · rintro ⟨s0, hbest⟩
    obtain ⟨-, k1, k2⟩ := k.mp ⟨show 0 < 1 / sigma by positivity, rate_pos mu s0, fun b' hb' m' hm' => by
      have hb' : 0 < b' := hb'
      have := hbest (placeOf b' m') (1 / b') (by positivity)
      rwa [gumbel_is_score h hd _ (by positivity), gumbel_is_score h hd _ s0, rate_place hb' hm', one_div_one_div] at this⟩
    exact ⟨s0, k1, k2⟩
  · rintro ⟨s0, k1, k2⟩
    obtain ⟨-, -, hbest⟩ := k.mpr ⟨show 0 < 1 / sigma by positivity, k1, k2⟩
    refine ⟨s0, fun mu' sigma' hs' => ?_⟩
    rw [gumbel_is_score h hd _ hs', gumbel_is_score h hd _ s0]
    exact hbest _ (show 0 < 1 / sigma' by positivity) _ (rate_pos mu' hs')

/-- **One peak**: a top is the best answer, and every other Gumbel is lower. -/
theorem gumbel_top_is_best {mu sigma : ℝ} (top : IsGumbelTop units mu sigma) {mu' sigma' : ℝ} (hs' : 0 < sigma') (hne : (mu', sigma') ≠ (mu, sigma)) :
    gumbelLik units mu' sigma' < gumbelLik units mu sigma := by
  obtain ⟨s0, top⟩ := top
  have H := units_watched h hs
  have hr := failures_pos h hd
  have b0 : 0 < 1 / sigma := by positivity
  have m0 := rate_pos mu s0
  have c : ContinuousAt (fun p : ℝ × ℝ => (placeOf p.1 p.2, 1 / p.1)) (1 / sigma, rateOf mu sigma) := by
    unfold placeOf
    refine ContinuousAt.prodMk (((continuousAt_fst.log b0.ne').sub (continuousAt_snd.log m0.ne')).div continuousAt_fst b0.ne') (continuousAt_const.div continuousAt_fst b0.ne')
  have at0 : (placeOf (1 / sigma) (rateOf mu sigma), 1 / (1 / sigma)) = (mu, sigma) := by rw [place_rate mu s0, one_div_one_div]
  have t : Tendsto (fun p : ℝ × ℝ => (placeOf p.1 p.2, 1 / p.1)) (𝓝 (1 / sigma, rateOf mu sigma)) (𝓝 (mu, sigma)) := by rw [← at0]; exact c
  obtain ⟨-, k1, k2⟩ := (score_top_iff H hr (meanFailed units) (1 / sigma) (rateOf mu sigma)).mp ⟨b0, m0, by
    filter_upwards [t.eventually top, continuousAt_fst.eventually (lt_mem_nhds b0), continuousAt_snd.eventually (lt_mem_nhds m0)] with p h1 h2 h3
    have h2 : 0 < p.1 := h2
    rwa [gumbel_is_score h hd _ (by positivity), gumbel_is_score h hd _ s0, rate_place h2 h3, one_div_one_div] at h1⟩
  rw [gumbel_is_score h hd _ hs', gumbel_is_score h hd _ s0, k2]
  refine score_best_strict H hr _ b0 k1 (show 0 < 1 / sigma' by positivity) (rate_pos mu' hs') fun e => hne ?_
  have e1 : sigma' = sigma := by have e' : 1 / sigma' = 1 / sigma := e.1; rwa [one_div, one_div, inv_inj] at e'
  subst e1
  have e2 : rateOf mu' sigma' = rateOf mu sigma' := by rw [k2]; exact e.2
  rw [← place_rate mu' hs', e2, place_rate mu hs']

omit hd in
/-- For a root there is a Gumbel. -/
lemma balanced_iff_root (hd : ∃ u ∈ units, u.failed = true) : (∃ mu sigma, IsGumbelBest units mu sigma) ↔ ∃ b, 0 < b ∧ off (watch units) (meanFailed units) b = 0 := by
  have H := units_watched h hs
  have hr := failures_pos h hd
  constructor
  · rintro ⟨mu, sigma, hb⟩
    obtain ⟨s0, k1, -⟩ := (gumbel_best_iff h hd hs mu sigma).mp hb
    exact ⟨1 / sigma, by positivity, k1⟩
  · rintro ⟨b, hb, h0⟩
    have p := div_pos hr (whole_pos H (show b ∈ Set.Ioi 0 from hb))
    refine ⟨placeOf b (failures units / whole (watch units) b), 1 / b, (gumbel_best_iff h hd hs _ _).mpr ⟨by positivity, ?_, ?_⟩⟩
    · rw [one_div_one_div]; exact h0
    · rw [rate_place hb p, one_div_one_div]

omit hs in
/-- **When there is a best Gumbel, some unit watched from the start**: exactly if the failures' mean time is before `last`, the last moment at which anybody was watched. -/
theorem gumbel_exists_start (hstart : ∃ u ∈ units, u.a = none) {last : ℝ} (hl : ∀ u ∈ units, u.Seen → u.t ≤ last) (hl' : ∃ u ∈ units, u.Seen ∧ u.t = last) :
    (∃ mu sigma, IsGumbelBest units mu sigma) ↔ meanFailed units < last := by
  obtain ⟨u, hu, seen, e⟩ := hl'
  rw [balanced_iff_root h ⟨u, hu, seen⟩ hd]
  obtain ⟨al, M, h1, hw⟩ := between_exists units
  have hw' : Between units (min al last) last := fun v hv hs => ⟨hl v hv hs, (min_le_left _ _).trans (hw v hv hs).2.1, fun a ha => (min_le_left _ _).trans ((hw v hv hs).2.2 a ha)⟩
  exact root_tail (units_tail hw' h (min_le_right _ _) hstart) _ fun x hx => units_reach h hu seen (by rw [e]; exact hx)

omit hs in
/-- **All units entered late**: exactly if, besides, the plain mean moment under watch is before the failures' mean time. -/
theorem gumbel_exists_late (hlate : ∀ u ∈ units, u.a ≠ none) {last : ℝ} (hl : ∀ u ∈ units, u.Seen → u.t ≤ last) (hl' : ∃ u ∈ units, u.Seen ∧ u.t = last) :
    (∃ mu sigma, IsGumbelBest units mu sigma) ↔ tiltMean (watch units) (fun t => t) 0 < meanFailed units ∧ meanFailed units < last := by
  obtain ⟨u, hu, seen, e⟩ := hl'
  rw [balanced_iff_root h ⟨u, hu, seen⟩ hd]
  obtain ⟨al, M, h1, hw⟩ := between_exists units
  have hw' : Between units al last := fun v hv hs => ⟨hl v hv hs, (hw v hv hs).2.1, (hw v hv hs).2.2⟩
  have ins := units_inside hw' h hlate ⟨u, hu, seen⟩
  have := ins.fin
  have mono := ins.mono (meanFailed units)
  constructor
  · rintro ⟨b, hb, h0⟩
    have k0 := (root_within_pos ins _ h0).1.mp hb
    refine ⟨by unfold off at k0; linarith, ?_⟩
    have k1 := mono (lt_add_one b)
    have k2 := (tiltMean_mem aemeasurable_id ins.low ins.high (measure_ne_zero ins.var) (b + 1)).2
    change tiltMean (watch units) (fun t => t) (b + 1) ≤ last at k2
    unfold off at k1 h0; linarith
  · rintro ⟨k0, k1⟩
    obtain ⟨b, hb⟩ := tiltMean_far (μ := watch units) (X := fun x => x) aemeasurable_id ins.low ins.high (show meanFailed units < (meanFailed units + last) / 2 by linarith) (fun hae => by
      have := units_reach h hu seen (show (meanFailed units + last) / 2 < u.t by rw [e]; linarith)
      refine this (le_antisymm ((measure_mono fun x hx => ?_).trans (ae_iff.mp hae).le) (by simp))
      exact not_le.mpr hx)
    have cts : ContinuousOn (off (watch units) (meanFailed units)) Set.univ := fun b _ => (off_deriv ins.watched _ (mem_univ b)).continuousAt.continuousWithinAt
    have neg : off (watch units) (meanFailed units) 0 < 0 := by unfold off; linarith
    obtain ⟨c, -, hc⟩ := isPreconnected_univ.intermediate_value (mem_univ 0) (mem_univ b) cts ⟨neg.le, show 0 ≤ off (watch units) (meanFailed units) b by unfold off; linarith⟩
    exact ⟨c, (root_within_pos ins _ hc).1.mpr neg, hc⟩

omit hs in
/-- **One look, some unit watched from the start**: what any Gumbel can have more than that of the shape `b` with its best place. -/
theorem gumbel_look_start (hstart : ∃ u ∈ units, u.a = none) {al M : ℝ} (hw : Between units al M) (haM : al ≤ M) {b : ℝ} (hb : 0 < b)
    (hq : qTail (watch units) al M (meanFailed units) b ≤ 1 / 2) {mu' sigma' : ℝ} (hs' : 0 < sigma') :
    gumbelLik units mu' sigma' ≤ gumbelLik units (placeOf b (failures units / whole (watch units) b)) (1 / b) +
      failures units * |off (watch units) (meanFailed units) b| * (-log (1 - qTail (watch units) al M (meanFailed units) b) / (M - al + 6 / b)) := by
  have T := units_tail hw h haM hstart
  have hr := failures_pos h hd
  obtain ⟨c, -, -, -, k⟩ := look_tail T (meanFailed units) hr hb hq
  have p := div_pos hr (whole_pos T.watched (show b ∈ Set.Ioi 0 from hb))
  rw [gumbel_is_score h hd _ hs', gumbel_is_score h hd _ (by positivity), rate_place hb p, one_div_one_div]
  exact k _ _ (by positivity) (rate_pos mu' hs')

/-- **One look, all units late.** -/
theorem gumbel_look_late (hlate : ∀ u ∈ units, u.a ≠ none) {al M : ℝ} (hw : Between units al M) {b : ℝ} (hb : 0 < b)
    (hq : qInside (watch units) al M (meanFailed units) b ≤ 1 / 2) {mu' sigma' : ℝ} (hs' : 0 < sigma') :
    gumbelLik units mu' sigma' ≤ gumbelLik units (placeOf b (failures units / whole (watch units) b)) (1 / b) +
      failures units * |off (watch units) (meanFailed units) b| * (-log (1 - qInside (watch units) al M (meanFailed units) b) / (M - al)) := by
  have T := units_inside hw h hlate hs
  have hr := failures_pos h hd
  obtain ⟨c, -, -, k⟩ := look_within T (meanFailed units) hr hq
  have p := div_pos hr (whole_pos T.watched (mem_univ b))
  rw [gumbel_is_score h hd _ hs', gumbel_is_score h hd _ (by positivity), rate_place hb p, one_div_one_div]
  exact k _ _ (rate_pos mu' hs')

end Surpyval.LateGumbel

#print axioms Surpyval.LateGumbel.lev_is_gumbel
#print axioms Surpyval.LateGumbel.back_legal
#print axioms Surpyval.LateGumbel.lev_best_iff
#print axioms Surpyval.LateGumbel.lev_top_iff
#print axioms Surpyval.LateGumbel.gumbel_is_score
#print axioms Surpyval.LateGumbel.gumbel_best_iff
#print axioms Surpyval.LateGumbel.gumbel_top_is_best
#print axioms Surpyval.LateGumbel.gumbel_exists_start
#print axioms Surpyval.LateGumbel.gumbel_exists_late
#print axioms Surpyval.LateGumbel.gumbel_look_start
#print axioms Surpyval.LateGumbel.gumbel_look_late
