import SurpyvalProofs.Definitions

/-!
# A Gumbel and a GumbelLEV are a Weibull, on rows of every kind

The likelihood of a Gumbel on ages `x` is that of a Weibull on the ages `exp x`, but for a number that no parameter is in: with `alpha = exp mu` and `beta = 1 / sigma` (`gumbel_lik`). And that of a GumbelLEV is that of a Gumbel on the ages with the other sign (`lev_lik`). The rows can be of every kind: failures at known ages,
units still running, found failed, or failed between two ages, each in a window that begins and ends where it likes, or not at all.

So the best answers, the tops and the peaks are the same (`gumbel_best`, `gumbel_top`, `gumbel_peak`, `lev_best`, `lev_top`, `lev_peak`), one rise of the log-likelihood is another (`gumbel_more`), and every theorem of this folder on a Weibull with legal rows holds for these two. A row of a GumbelLEV
with a known age at the very end of its window becomes one with a known age at the start, which `Row.Legal` does not let in. For failures and units found failed that case is in `LateGumbel.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.GumbelRows

/-- One row on the line of ages: what is known, the start of the window (`none`: watched from the start), its end (`none`: no end), and the number of units. -/
structure LineRow where
  seen : Seen
  l : Option ℝ
  r : Option ℝ
  n : ℝ

/-- `Gumbel.sf` -/
noncomputable def gSurv (mu sigma x : ℝ) : ℝ := exp (-exp ((x - mu) / sigma))

/-- `Gumbel.df` -/
noncomputable def gDens (mu sigma x : ℝ) : ℝ := 1 / sigma * exp ((x - mu) / sigma - exp ((x - mu) / sigma))

/-- `GumbelLEV.ff` -/
noncomputable def vFail (mu sigma x : ℝ) : ℝ := exp (-exp (-(x - mu) / sigma))

/-- `GumbelLEV.df` -/
noncomputable def vDens (mu sigma x : ℝ) : ℝ := 1 / sigma * exp (-(x - mu) / sigma - exp (-(x - mu) / sigma))

/-- The chance to live longer than `x`, 1 for the start. -/
noncomputable def gFrom (mu sigma : ℝ) : Option ℝ → ℝ
  | none => 1
  | some x => gSurv mu sigma x

/-- The same, 0 for no end. -/
noncomputable def gTo (mu sigma : ℝ) : Option ℝ → ℝ
  | none => 0
  | some x => gSurv mu sigma x

/-- The chance to have failed by `x`, 0 for the start. -/
noncomputable def vFrom (mu sigma : ℝ) : Option ℝ → ℝ
  | none => 0
  | some x => vFail mu sigma x

/-- The same, 1 for no end. -/
noncomputable def vTo (mu sigma : ℝ) : Option ℝ → ℝ
  | none => 1
  | some x => vFail mu sigma x

/-- What a row adds for a Gumbel: the log of the chance (or density) of what is known, less that of the window. -/
noncomputable def LineRow.gumbel (mu sigma : ℝ) (row : LineRow) : ℝ :=
  row.n * (log (match row.seen with
    | .failedAt x => gDens mu sigma x
    | .running x => gSurv mu sigma x - gTo mu sigma row.r
    | .failedBy x => gFrom mu sigma row.l - gSurv mu sigma x
    | .failedBetween a b => gSurv mu sigma a - gSurv mu sigma b) - log (gFrom mu sigma row.l - gTo mu sigma row.r))

/-- The same for a GumbelLEV. -/
noncomputable def LineRow.lev (mu sigma : ℝ) (row : LineRow) : ℝ :=
  row.n * (log (match row.seen with
    | .failedAt x => vDens mu sigma x
    | .running x => vTo mu sigma row.r - vFail mu sigma x
    | .failedBy x => vFail mu sigma x - vFrom mu sigma row.l
    | .failedBetween a b => vFail mu sigma b - vFail mu sigma a) - log (vTo mu sigma row.r - vFrom mu sigma row.l))

noncomputable def gumbelLik (rows : List LineRow) (mu sigma : ℝ) : ℝ := (rows.map (LineRow.gumbel mu sigma)).sum

noncomputable def levLik (rows : List LineRow) (mu sigma : ℝ) : ℝ := (rows.map (LineRow.lev mu sigma)).sum

/-- The same row for a Weibull. -/
noncomputable def LineRow.exp (row : LineRow) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (rexp x)
    | .running x => .running (rexp x)
    | .failedBy x => .failedBy (rexp x)
    | .failedBetween a b => .failedBetween (rexp a) (rexp b)
  l := match row.l with
    | none => 0
    | some a => rexp a
  r := match row.r with
    | none => ⊤
    | some b => (rexp b : ℝ)
  n := row.n

/-- The same row with the ages turned round. -/
def LineRow.turned (row : LineRow) : LineRow where
  seen := match row.seen with
    | .failedAt x => .failedAt (-x)
    | .running x => .failedBy (-x)
    | .failedBy x => .running (-x)
    | .failedBetween a b => .failedBetween (-b) (-a)
  l := row.r.map fun x => -x
  r := row.l.map fun x => -x
  n := row.n

/-- The number that no parameter is in: the sum of the known ages. -/
noncomputable def ages (rows : List LineRow) : ℝ := (rows.map fun row => match row.seen with
  | .failedAt x => row.n * x
  | _ => 0).sum

/-- The rows that make sense, as `Row.Legal`. -/
def LineRow.Legal (row : LineRow) : Prop := 0 < row.n ∧ match row.seen with
  | .failedAt x => (∀ a, row.l = some a → a < x) ∧ ∀ b, row.r = some b → x ≤ b
  | .running x => (∀ a, row.l = some a → a ≤ x) ∧ ∀ b, row.r = some b → x < b
  | .failedBy x => (∀ a, row.l = some a → a < x) ∧ ∀ b, row.r = some b → x ≤ b
  | .failedBetween x y => (∀ a, row.l = some a → a ≤ x) ∧ x < y ∧ ∀ b, row.r = some b → y ≤ b

theorem exp_legal {row : LineRow} (h : row.Legal) : row.exp.Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  refine ⟨hn, ?_, ?_⟩
  · cases l
    exacts [le_rfl, (exp_pos _).le]
  · cases seen <;> cases l <;> cases r <;> simp only [LineRow.exp, Option.some.injEq, forall_eq', WithTop.coe_le_coe, WithTop.coe_lt_coe, exp_le_exp, exp_lt_exp, exp_pos, (exp_pos _).le, le_top, WithTop.coe_lt_top, true_and, and_true, reduceCtorEq, false_implies, implies_true] at h ⊢ <;> exact h

/-! ## A Gumbel -/

section

variable (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma)

include hs

omit hs in
lemma surv_exp (x : ℝ) : surv (rexp mu) (1 / sigma) (rexp x) = gSurv mu sigma x := by
  unfold surv gSurv
  rw [← exp_sub, ← exp_mul]; congr 3; ring

lemma surv_at_zero : surv (rexp mu) (1 / sigma) 0 = 1 := by unfold surv; rw [zero_div, zero_rpow (by positivity), neg_zero, exp_zero]

lemma dens_exp (x : ℝ) : dens (rexp mu) (1 / sigma) (rexp x) = gDens mu sigma x * rexp (-x) := by
  unfold dens gDens
  rw [← exp_sub, ← exp_mul, ← exp_mul, exp_sub ((x - mu) / sigma)]
  have e1 : rexp ((x - mu) * (1 / sigma - 1)) = rexp ((x - mu) / sigma) * rexp mu * rexp (-x) := by rw [← exp_add, ← exp_add]; congr 1; field_simp; ring
  have e2 : (x - mu) * (1 / sigma) = (x - mu) / sigma := by ring
  rw [e1, e2, exp_neg (rexp _)]
  have := (exp_pos mu).ne'
  field_simp

/-- One row. -/
lemma row_exp (row : LineRow) : row.gumbel mu sigma = row.exp.logLik (rexp mu) (1 / sigma) + match row.seen with
    | .failedAt x => row.n * x
    | _ => 0 := by
  have b : ∀ (l : Option ℝ) (r : Option ℝ), between (rexp mu) (1 / sigma) (match l with | none => 0 | some a => rexp a) (match r with | none => ⊤ | some b => ((rexp b : ℝ) : WithTop ℝ)) =
      gFrom mu sigma l - gTo mu sigma r := fun l r => by
    cases l <;> cases r <;> simp only [between, gFrom, gTo, surv_exp mu, surv_at_zero mu hs, sub_zero]
  obtain ⟨seen, l, r, n⟩ := row
  unfold LineRow.gumbel Row.logLik Row.windowChance
  have w := b l r
  cases seen with
  | failedAt x =>
    simp only [LineRow.exp, Row.seenChance]
    rw [w, dens_exp mu hs, log_mul (by unfold gDens; positivity) (exp_pos _).ne', log_exp]; ring
  | running x =>
    have := b (some x) r
    simp only [LineRow.exp, Row.seenChance]
    simp only [gFrom] at this
    rw [w, this, add_zero]
  | failedBy x =>
    have := b l (some x)
    simp only [LineRow.exp, Row.seenChance]
    simp only [gTo] at this
    rw [w, this, add_zero]
  | failedBetween x y =>
    have := b (some x) (some y)
    simp only [LineRow.exp, Row.seenChance]
    simp only [gFrom, gTo] at this
    rw [w, this, add_zero]

/-- **A Gumbel's log-likelihood is a Weibull's**, but for the sum of the known ages. -/
theorem gumbel_lik (rows : List LineRow) : gumbelLik rows mu sigma = logLik (rows.map LineRow.exp) (rexp mu) (1 / sigma) + ages rows := by
  unfold gumbelLik logLik ages
  rw [List.map_map]
  induction rows with
  | nil => simp
  | cons row rows ih => simp only [List.map_cons, List.sum_cons, Function.comp]; rw [ih, row_exp mu hs row]; simp only [Function.comp_def]; ring

end

/-- **What one has more than another is the same.** -/
theorem gumbel_more (rows : List LineRow) {mu sigma mu' sigma' : ℝ} (hs : 0 < sigma) (hs' : 0 < sigma') : gumbelLik rows mu' sigma' - gumbelLik rows mu sigma =
    logLik (rows.map LineRow.exp) (rexp mu') (1 / sigma') - logLik (rows.map LineRow.exp) (rexp mu) (1 / sigma) := by
  rw [gumbel_lik mu hs, gumbel_lik mu' hs']; ring

/-! ## Best answers, tops and peaks of a likelihood of a place and a scale -/

def IsBestLine (lik : ℝ → ℝ → ℝ) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ mu' sigma', 0 < sigma' → lik mu' sigma' ≤ lik mu sigma

def IsTopLine (lik : ℝ → ℝ → ℝ) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (mu, sigma), lik p.1 p.2 ≤ lik mu sigma

def IsPeakLine (lik : ℝ → ℝ → ℝ) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (mu, sigma), p ≠ (mu, sigma) → lik p.1 p.2 < lik mu sigma

/-- The parameters of the Weibull. -/
noncomputable def toWeibull (p : ℝ × ℝ) : ℝ × ℝ := (rexp p.1, 1 / p.2)

/-- And back. -/
noncomputable def toGumbel (p : ℝ × ℝ) : ℝ × ℝ := (log p.1, 1 / p.2)

lemma to_there (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) : Tendsto toWeibull (𝓝 (mu, sigma)) (𝓝 (rexp mu, 1 / sigma)) :=
  (continuousAt_fst.rexp.prodMk (continuousAt_const.div continuousAt_snd hs.ne') : ContinuousAt toWeibull (mu, sigma))

lemma to_back (mu : ℝ) {sigma : ℝ} (hs : 0 < sigma) : Tendsto toGumbel (𝓝 (rexp mu, 1 / sigma)) (𝓝 (mu, sigma)) := by
  have c : ContinuousAt toGumbel (rexp mu, 1 / sigma) := (continuousAt_fst.log (exp_pos mu).ne').prodMk (continuousAt_const.div continuousAt_snd (one_div_pos.mpr hs).ne')
  have e : toGumbel (rexp mu, 1 / sigma) = (mu, sigma) := by simp [toGumbel]
  rw [← e]; exact c

variable (rows : List LineRow) (mu : ℝ) {sigma : ℝ}

theorem gumbel_best (hs : 0 < sigma) : IsBestLine (gumbelLik rows) mu sigma ↔ IsBest (rows.map LineRow.exp) (rexp mu) (1 / sigma) := by
  constructor
  · rintro ⟨-, h⟩
    refine ⟨exp_pos _, by positivity, fun a b ha hb => ?_⟩
    have k := h (log a) (1 / b) (by positivity)
    have := gumbel_more rows hs (show 0 < 1 / b by positivity) (mu := mu) (mu' := log a)
    rw [exp_log ha, one_div_one_div] at this; linarith
  · rintro ⟨-, -, h⟩
    refine ⟨hs, fun mu' s' hs' => ?_⟩
    have k := h (rexp mu') (1 / s') (exp_pos _) (by positivity)
    have := gumbel_more rows hs hs' (mu := mu) (mu' := mu'); linarith

theorem gumbel_top (hs : 0 < sigma) : IsTopLine (gumbelLik rows) mu sigma ↔ IsTop (rows.map LineRow.exp) (rexp mu) (1 / sigma) := by
  have b0 : 0 < 1 / sigma := by positivity
  constructor
  · rintro ⟨-, h⟩
    refine ⟨exp_pos _, b0, ?_⟩
    filter_upwards [(to_back mu hs).eventually h, continuousAt_fst.eventually (lt_mem_nhds (exp_pos mu)), continuousAt_snd.eventually (lt_mem_nhds b0)] with p k h1 h2
    have h2 : 0 < p.2 := h2
    have := gumbel_more rows hs (show 0 < 1 / p.2 by positivity) (mu := mu) (mu' := log p.1)
    rw [exp_log h1, one_div_one_div] at this
    simp only [toGumbel] at k; linarith
  · rintro ⟨-, -, h⟩
    refine ⟨hs, ?_⟩
    filter_upwards [(to_there mu hs).eventually h, continuousAt_snd.eventually (lt_mem_nhds hs)] with p k h2
    have := gumbel_more rows hs h2 (mu := mu) (mu' := p.1)
    simp only [toWeibull] at k; linarith

theorem gumbel_peak (hs : 0 < sigma) : IsPeakLine (gumbelLik rows) mu sigma ↔ IsPeak (rows.map LineRow.exp) (rexp mu) (1 / sigma) := by
  have b0 : 0 < 1 / sigma := by positivity
  constructor
  · rintro ⟨-, h⟩
    refine ⟨exp_pos _, b0, ?_⟩
    filter_upwards [(to_back mu hs).eventually h, continuousAt_fst.eventually (lt_mem_nhds (exp_pos mu)), continuousAt_snd.eventually (lt_mem_nhds b0)] with p k h1 h2 hne
    have h2 : 0 < p.2 := h2
    have h1 : 0 < p.1 := h1
    have := gumbel_more rows hs (show 0 < 1 / p.2 by positivity) (mu := mu) (mu' := log p.1)
    rw [exp_log h1, one_div_one_div] at this
    have k := k fun e => hne (by
      have e1 : log p.1 = mu := congrArg Prod.fst e
      have e2 : 1 / p.2 = sigma := congrArg Prod.snd e
      exact Prod.ext (by rw [← e1, exp_log h1]) (by rw [← e2, one_div_one_div]))
    simp only [toGumbel] at k; linarith
  · rintro ⟨-, -, h⟩
    refine ⟨hs, ?_⟩
    filter_upwards [(to_there mu hs).eventually h, continuousAt_snd.eventually (lt_mem_nhds hs)] with p k h2 hne
    have h2 : 0 < p.2 := h2
    have := gumbel_more rows hs h2 (mu := mu) (mu' := p.1)
    have k := k fun e => hne (by
      have e1 : rexp p.1 = rexp mu := congrArg Prod.fst e
      have e2 : 1 / p.2 = 1 / sigma := congrArg Prod.snd e
      rw [one_div, one_div, inv_inj] at e2
      exact Prod.ext (exp_injective e1) e2)
    simp only [toWeibull] at k; linarith

/-! ## A GumbelLEV -/

/-- **A GumbelLEV's log-likelihood is a Gumbel's** on the ages with the other sign. -/
theorem lev_lik (sigma : ℝ) : levLik rows mu sigma = gumbelLik (rows.map LineRow.turned) (-mu) sigma := by
  have e : ∀ x, (-x - -mu) / sigma = -(x - mu) / sigma := fun x => by ring
  have e1 : ∀ x, gSurv (-mu) sigma (-x) = vFail mu sigma x := fun x => by unfold gSurv vFail; rw [e]
  have e2 : ∀ x, gDens (-mu) sigma (-x) = vDens mu sigma x := fun x => by unfold gDens vDens; rw [e]
  have e3 : ∀ r : Option ℝ, gFrom (-mu) sigma (r.map fun x => -x) = vTo mu sigma r := fun r => by cases r <;> simp only [Option.map_none, Option.map_some, gFrom, vTo, e1]
  have e4 : ∀ l : Option ℝ, gTo (-mu) sigma (l.map fun x => -x) = vFrom mu sigma l := fun l => by cases l <;> simp only [Option.map_none, Option.map_some, gTo, vFrom, e1]
  suffices key : ∀ row : LineRow, LineRow.lev mu sigma row = LineRow.gumbel (-mu) sigma row.turned by
    unfold levLik gumbelLik
    rw [List.map_map, show LineRow.lev mu sigma = LineRow.gumbel (-mu) sigma ∘ LineRow.turned from funext key]
  rintro ⟨seen, l, r, n⟩
  cases seen <;> simp only [LineRow.lev, LineRow.gumbel, LineRow.turned, e1, e2, e3, e4]

theorem lev_best : IsBestLine (levLik rows) mu sigma ↔ IsBestLine (gumbelLik (rows.map LineRow.turned)) (-mu) sigma := by
  refine and_congr_right fun _ => ⟨fun h mu' s' hs' => ?_, fun h mu' s' hs' => ?_⟩
  · have := h (-mu') s' hs'
    rwa [lev_lik, lev_lik, neg_neg] at this
  · rw [lev_lik, lev_lik]; exact h _ s' hs'

lemma turn_there (sigma : ℝ) : Tendsto (fun p : ℝ × ℝ => (-p.1, p.2)) (𝓝 (mu, sigma)) (𝓝 (-mu, sigma)) := (show Continuous fun p : ℝ × ℝ => (-p.1, p.2) by fun_prop).tendsto (mu, sigma)

lemma turn_back (sigma : ℝ) : Tendsto (fun p : ℝ × ℝ => (-p.1, p.2)) (𝓝 (-mu, sigma)) (𝓝 (mu, sigma)) := by
  have := turn_there (-mu) sigma; rwa [neg_neg] at this

theorem lev_top : IsTopLine (levLik rows) mu sigma ↔ IsTopLine (gumbelLik (rows.map LineRow.turned)) (-mu) sigma := by
  refine and_congr_right fun _ => ⟨fun h => ?_, fun h => ?_⟩
  · filter_upwards [(turn_back mu sigma).eventually h] with p hp
    rwa [lev_lik, lev_lik, neg_neg] at hp
  · filter_upwards [(turn_there mu sigma).eventually h] with p hp
    rw [lev_lik, lev_lik]; exact hp

theorem lev_peak : IsPeakLine (levLik rows) mu sigma ↔ IsPeakLine (gumbelLik (rows.map LineRow.turned)) (-mu) sigma := by
  refine and_congr_right fun _ => ⟨fun h => ?_, fun h => ?_⟩
  · filter_upwards [(turn_back mu sigma).eventually h] with p hp hne
    have := hp fun e => hne (Prod.ext (by have := (Prod.mk.inj e).1; rw [← this, neg_neg]) (Prod.mk.inj e).2)
    rwa [lev_lik, lev_lik, neg_neg] at this
  · filter_upwards [(turn_there mu sigma).eventually h] with p hp hne
    rw [lev_lik, lev_lik]
    exact hp fun e => hne (Prod.ext (neg_injective (Prod.mk.inj e).1) (Prod.mk.inj e).2)

end Surpyval.GumbelRows

#print axioms Surpyval.GumbelRows.exp_legal
#print axioms Surpyval.GumbelRows.gumbel_lik
#print axioms Surpyval.GumbelRows.gumbel_more
#print axioms Surpyval.GumbelRows.gumbel_best
#print axioms Surpyval.GumbelRows.gumbel_top
#print axioms Surpyval.GumbelRows.gumbel_peak
#print axioms Surpyval.GumbelRows.lev_lik
#print axioms Surpyval.GumbelRows.lev_best
#print axioms Surpyval.GumbelRows.lev_top
#print axioms Surpyval.GumbelRows.lev_peak
