import SurpyvalProofs.EveryLimit

/-!
# Truncated data and a Weibull: the laws that it tends to, and the number to beat

The data are any mix of failures at known ages, units still running, units found failed and units that failed between two ages, each with a window of its own that
may have a start, an end, both or neither, and with any weight above 0.

As its parameters run off a Weibull tends, inside the windows, to one of four laws: failures that gather at one age, a flat law (as likely at every log of the age),
a law that falls like a power of the age, and one that rises like a power of the age. Here each is written out for one sample, with the log-likelihood of the rows
under it, and the highest of those is `numberToBeat`: the number that the package works out from the rows (`number_to_beat`). It takes only comparisons of ages to
say which of the laws no row rules out, and if one age explains every row (`oneAge_iff_ages`).

For `docs/proofs/truncated.rst`, the section "The limits", for the Weibull. That the Weibull tends to these and to nothing else is in `TruncatedLimits.lean` and
`TruncatedBest.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.Truncated

/-! ## The laws -/

/-- What a row adds to the log-likelihood of a law that gives the stretch from `p` to `q` the mass `m p q` and the age `x` the density `d x`: the log of what is
known less the log of the window, as in `Row.logLik`. -/
noncomputable def underLaw (m : ℝ → WithTop ℝ → ℝ) (d : ℝ → ℝ) (row : Row) : ℝ :=
  row.n * (log (match row.seen with
    | .failedAt x => d x
    | .running x => m x row.r
    | .failedBy x => m row.l x
    | .failedBetween a b => m a b) - log (m row.l row.r))

/-- The law that *falls* like a power of the age: the mass `p ^ (-H) - q ^ (-H)`. -/
noncomputable def fallMass (H p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => p ^ (-H)
  | (q : ℝ) => p ^ (-H) - q ^ (-H)

/-- Its density. -/
noncomputable def fallDens (H x : ℝ) : ℝ := H * x ^ (-H - 1)

/-- The *flat* law: as likely at every log of the age, the mass `log (q / p)`. -/
noncomputable def flatMass (p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (q : ℝ) => log q - log p

/-- Its density. -/
noncomputable def flatDens (x : ℝ) : ℝ := 1 / x

/-- The law that *rises* like a power of the age: the mass `q ^ b - p ^ b`. -/
noncomputable def riseMass (b p : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 0
  | (q : ℝ) => q ^ b - p ^ b

/-- Its density. -/
noncomputable def riseDens (b x : ℝ) : ℝ := b * x ^ (b - 1)

lemma log_fallMass {H p : ℝ} (hH : 0 < H) (hp : 0 < p) {q : WithTop ℝ} (hpq : (p : WithTop ℝ) < q) :
    log (fallMass H p q) = -(H * log p) + onEnd (fun q => log (1 - exp (-(H * cum p q 0)))) q := by
  induction q with
  | top => show log (p ^ (-H)) = _ + 0; rw [log_rpow hp]; ring
  | coe q =>
    have hpq := WithTop.coe_lt_coe.mp hpq
    have hq := hp.trans hpq
    have hl := log_lt_log hp hpq
    have e : p ^ (-H) - q ^ (-H) = p ^ (-H) * (1 - exp (-(H * cum p q 0))) := by
      unfold cum
      rw [ite_eq_left rfl, rpow_def_of_pos hp, rpow_def_of_pos hq, mul_sub, mul_one, ← exp_add]; ring_nf
    show log (p ^ (-H) - q ^ (-H)) = _ + log (1 - exp (-(H * cum p q 0)))
    have hc : 0 < H * cum p q 0 := mul_pos hH (cum_pos_edge hp.le hpq le_rfl (Or.inl hp))
    rw [e, log_mul (rpow_pos_of_pos hp _).ne' (fail_pos hc).ne', log_rpow hp]; ring

/-- A row under the law that falls is the row at the shape 0. -/
lemma under_fall {row : Row} (h : row.Legal) (hl : 0 < row.l) {H : ℝ} (hH : 0 < H) :
    underLaw (fallMass H) (fallDens H) row = row.adds 0 H := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have w := log_fallMass hH hl hlr
  have s := log_fallMass hH (hl.trans_le hls) hstop
  have hx := hl.trans_le hls
  have c : cum row.l row.aliveAt 0 = log row.aliveAt - log row.l := by unfold cum; rw [ite_eq_left rfl]
  unfold underLaw Row.adds
  rw [w, c]
  obtain ⟨seen, l, r, n⟩ := row
  congr 1
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hx
    show log (H * x ^ (-H - 1)) - _ = 1 * (log H + 0 * log x - log x) - H * (log x - log l) + 0 - _
    rw [log_mul hH.ne' (rpow_pos_of_pos hx _).ne', log_rpow hx]; ring
  | running x =>
    show log (fallMass H x r) - _ = 0 * _ - H * (log x - log l) + onEnd _ r - _
    rw [show log (fallMass H x r) = _ from s]; simp only [Row.aliveAt, Row.goneBy]; ring
  | failedBy x =>
    show log (fallMass H l x) - _ = 0 * _ - H * (log l - log l) + _ - _
    rw [show log (fallMass H l x) = _ from s]; simp only [Row.aliveAt, Row.goneBy]; ring
  | failedBetween a b =>
    show log (fallMass H a b) - _ = 0 * _ - H * (log a - log l) + _ - _
    rw [show log (fallMass H a b) = _ from s]; simp only [Row.aliveAt, Row.goneBy]; ring

/-- A row under the flat law. -/
lemma under_flat {row : Row} (h : row.Legal) (hl : 0 < row.l) (hr : row.r ≠ ⊤) : underLaw flatMass flatDens row = row.rare 0 := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have c : ∀ p q : ℝ, cum p q 0 = log q - log p := fun p q => by unfold cum; rw [ite_eq_left rfl]
  have hx := hl.trans_le hls
  obtain ⟨seen, l, r, n⟩ := row
  lift r to ℝ using hr
  unfold underLaw Row.rare
  congr 1
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hx
    show log (1 / x) - log (log r - log l) = 1 * (0 * log x - log x) + 0 - log (cum l r 0)
    rw [c, one_div, log_inv]; ring
  | running x => show log (log r - log x) - log (log r - log l) = 0 * _ + log (cum x r 0) - log (cum l r 0); rw [c, c]; ring
  | failedBy x => show log (log x - log l) - log (log r - log l) = 0 * _ + log (cum l x 0) - log (cum l r 0); rw [c, c]; ring
  | failedBetween a b => show log (log b - log a) - log (log r - log l) = 0 * _ + log (cum a b 0) - log (cum l r 0); rw [c, c]; ring

/-- A row under the law that rises. -/
lemma under_rise {row : Row} (h : row.Legal) (hr : row.r ≠ ⊤) {b : ℝ} (hb : 0 < b) : underLaw (riseMass b) (riseDens b) row = row.rare b := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have c : ∀ p q : ℝ, 0 ≤ p → p < q → log (cum p q b) = log (q ^ b - p ^ b) - log b := fun p q hp hpq => by
    unfold cum; rw [ite_eq_right hb.ne', log_div (power_gap hp hpq hb).ne' hb.ne']
  obtain ⟨seen, l, r, n⟩ := row
  lift r to ℝ using hr
  have hlt : l < r := WithTop.coe_lt_coe.mp hlr
  have hl0 : 0 ≤ l := hl0
  obtain ⟨-, -, h⟩ := h
  unfold underLaw Row.rare
  congr 1
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl0 h.1
    show log (b * x ^ (b - 1)) - log (r ^ b - l ^ b) = 1 * (b * log x - log x) + 0 - log (cum l r b)
    rw [c l r hl0 hlt, log_mul hb.ne' (rpow_pos_of_pos hx _).ne', log_rpow hx]; ring
  | running x =>
    show log (r ^ b - x ^ b) - log (r ^ b - l ^ b) = 0 * _ + log (cum x r b) - log (cum l r b)
    rw [c l r hl0 hlt, c x r (hl0.trans h.1) (WithTop.coe_lt_coe.mp h.2)]; ring
  | failedBy x =>
    show log (x ^ b - l ^ b) - log (r ^ b - l ^ b) = 0 * _ + log (cum l x b) - log (cum l r b)
    rw [c l r hl0 hlt, c l x hl0 h.1]; ring
  | failedBetween a e =>
    show log (e ^ b - a ^ b) - log (r ^ b - l ^ b) = 0 * _ + log (cum a e b) - log (cum l r b)
    rw [c l r hl0 hlt, c a e (hl0.trans h.1) h.2.1]; ring

/-- In a window without an end only a failure counts where failures are rare. -/
lemma rare_open {row : Row} (hr : row.r = ⊤) (ho : ¬row.EndsOpen) (b : ℝ) : row.rare b = 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hr
  subst hr
  cases seen with
  | failedAt x => exact absurd ⟨WithTop.coe_lt_top x, rfl⟩ ho
  | running x => show n * (0 * _ + 0 - 0) = 0; ring
  | failedBy x => exact absurd ⟨WithTop.coe_lt_top x, rfl⟩ ho
  | failedBetween a c => exact absurd ⟨WithTop.coe_lt_top c, rfl⟩ ho

/-! ## The ages that the rows share -/

/-- The latest start of what is known, of the rows for which it starts later than their windows; `⊥` if there are none (`latest` in the package). -/
noncomputable def lastStart (rows : List Row) : EReal := by
  classical exact (rows.map fun row => if row.StartsInside then (row.aliveAt : EReal) else ⊥).foldr max ⊥

/-- The earliest end of what is known, of the rows for which it ends sooner than their windows; `⊤` if there are none (`earliest` in the package). -/
noncomputable def firstEnd (rows : List Row) : EReal := by
  classical exact (rows.map fun row => if row.EndsInside then (row.endAge : EReal) else ⊤).foldr min ⊤

lemma lastStart_le {rows : List Row} {t : EReal} : lastStart rows ≤ t ↔ ∀ row ∈ rows, row.StartsInside → (row.aliveAt : EReal) ≤ t := by
  classical
  unfold lastStart
  induction rows with
  | nil => simp
  | cons row rows ih =>
    simp only [List.map_cons, List.foldr_cons, max_le_iff, ih, List.forall_mem_cons]
    refine and_congr_left fun _ => ?_
    by_cases hs : row.StartsInside <;> simp [hs]

lemma le_firstEnd {rows : List Row} {t : EReal} : t ≤ firstEnd rows ↔ ∀ row ∈ rows, row.EndsInside → t ≤ (row.endAge : EReal) := by
  classical
  unfold firstEnd
  induction rows with
  | nil => simp
  | cons row rows ih =>
    simp only [List.map_cons, List.foldr_cons, le_min_iff, ih, List.forall_mem_cons]
    refine and_congr_left fun _ => ?_
    by_cases hs : row.EndsInside <;> simp [hs]

lemma lastStart_mem (rows : List Row) : lastStart rows = ⊥ ∨ ∃ row ∈ rows, row.StartsInside ∧ (row.aliveAt : EReal) = lastStart rows := by
  classical
  unfold lastStart
  induction rows with
  | nil => exact Or.inl rfl
  | cons row rows ih =>
    simp only [List.map_cons, List.foldr_cons]
    rcases max_choice (if row.StartsInside then (row.aliveAt : EReal) else ⊥)
      ((rows.map fun row => if row.StartsInside then (row.aliveAt : EReal) else ⊥).foldr max ⊥) with e | e <;> rw [e]
    · by_cases hs : row.StartsInside
      · exact Or.inr ⟨row, List.mem_cons_self, hs, by rw [ite_eq_left hs]⟩
      · exact Or.inl (ite_eq_right hs)
    · rcases ih with ih | ⟨r, hr, h1, h2⟩
      exacts [Or.inl ih, Or.inr ⟨r, List.mem_cons_of_mem _ hr, h1, h2⟩]

lemma firstEnd_mem (rows : List Row) : firstEnd rows = ⊤ ∨ ∃ row ∈ rows, row.EndsInside ∧ (row.endAge : EReal) = firstEnd rows := by
  classical
  unfold firstEnd
  induction rows with
  | nil => exact Or.inl rfl
  | cons row rows ih =>
    simp only [List.map_cons, List.foldr_cons]
    rcases min_choice (if row.EndsInside then (row.endAge : EReal) else ⊤)
      ((rows.map fun row => if row.EndsInside then (row.endAge : EReal) else ⊤).foldr min ⊤) with e | e <;> rw [e]
    · by_cases hs : row.EndsInside
      · exact Or.inr ⟨row, List.mem_cons_self, hs, by rw [ite_eq_left hs]⟩
      · exact Or.inl (ite_eq_right hs)
    · rcases ih with ih | ⟨r, hr, h1, h2⟩
      exacts [Or.inl ih, Or.inr ⟨r, List.mem_cons_of_mem _ hr, h1, h2⟩]

lemma explained_ages {row : Row} (h : row.Legal) {t : ℝ} (ht : 0 < t) :
    row.ExplainedBy t ↔ (row.StartsInside → row.aliveAt ≤ t) ∧ (row.EndsInside → t ≤ row.endAge) := by
  obtain ⟨p1, p2⟩ := ages_pos h
  have := explained_log h (log t)
  rw [exp_log ht] at this
  rw [this]
  exact and_congr (forall_congr' fun hs => log_le_log_iff (p1 hs) ht) (forall_congr' fun hs => log_le_log_iff ht (p2 hs).1)

/-- An age explains every row exactly if it is from the latest start to the earliest end. -/
lemma explains_iff {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {t : ℝ} (ht : 0 < t) :
    (∀ row ∈ rows, row.ExplainedBy t) ↔ lastStart rows ≤ t ∧ (t : EReal) ≤ firstEnd rows := by
  rw [lastStart_le, le_firstEnd]
  simp only [EReal.coe_le_coe_iff]
  exact ⟨fun k => ⟨fun row hr => ((explained_ages (h row hr) ht).mp (k row hr)).1, fun row hr => ((explained_ages (h row hr) ht).mp (k row hr)).2⟩,
    fun k row hr => (explained_ages (h row hr) ht).mpr ⟨k.1 row hr, k.2 row hr⟩⟩

/-- **One age explains every row exactly if the latest start is not after the earliest end**: the comparison that the package makes. -/
theorem oneAge_iff_ages {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : OneAgeExplains rows ↔ lastStart rows ≤ firstEnd rows := by
  constructor
  · rintro ⟨t, ht, k⟩
    obtain ⟨h1, h2⟩ := (explains_iff h ht).mp k
    exact h1.trans h2
  · intro hle
    rcases lastStart_mem rows with h1 | ⟨row, hr, hs, h1⟩
    · rcases firstEnd_mem rows with h2 | ⟨row, hr, hs, h2⟩
      · exact ⟨1, one_pos, (explains_iff h one_pos).mpr ⟨by rw [h1]; exact bot_le, by rw [h2]; exact le_top⟩⟩
      · have hp := ((ages_pos (h row hr)).2 hs).1
        exact ⟨row.endAge, hp, (explains_iff h hp).mpr ⟨by rw [h1]; exact bot_le, h2.le⟩⟩
    · have hp := (ages_pos (h row hr)).1 hs
      exact ⟨row.aliveAt, hp, (explains_iff h hp).mpr ⟨h1.ge, h1.le.trans hle⟩⟩

/-- With room between the two, an age strictly between them. -/
lemma room_between {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hlt : lastStart rows < firstEnd rows) :
    ∃ t : ℝ, 0 < t ∧ lastStart rows < t ∧ (t : EReal) < firstEnd rows := by
  have pos : (0 : EReal) < firstEnd rows := by
    rcases firstEnd_mem rows with h2 | ⟨row, hr, hs, h2⟩
    · rw [h2]; exact EReal.zero_lt_top
    · rw [← h2]; exact EReal.coe_pos.mpr ((ages_pos (h row hr)).2 hs).1
  obtain ⟨t, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (max_lt hlt pos)
  exact ⟨t, EReal.coe_pos.mp ((le_max_right _ _).trans_lt h1), (le_max_left _ _).trans_lt h1, h2⟩

/-! ## Which laws are not ruled out -/

/-- No unit that was watched from the start is known to have been alive at some age. (Else no law that falls.) -/
def FallAllowed (rows : List Row) : Prop := ∀ row ∈ rows, 0 < row.aliveAt → 0 < row.l

/-- No unit whose window has no end is known to have failed by some age. (Else no law that rises.) -/
def RiseAllowed (rows : List Row) : Prop := ∀ row ∈ rows, row.stop ≠ ⊤ → row.r ≠ ⊤

/-- Each unit that was alive at one age and had failed by another has a window with a start and an end. (Else no flat law.) -/
def FlatAllowed (rows : List Row) : Prop := ∀ row ∈ rows, 0 < row.aliveAt → row.stop ≠ ⊤ → 0 < row.l ∧ row.r ≠ ⊤

lemma starts_iff_lt {row : Row} (h : row.Legal) : row.StartsInside ↔ row.l < row.aliveAt := by
  refine ⟨startsInside_lt, fun hlt => ?_⟩
  by_contra hs
  exact hlt.ne (not_startsInside h hs).1.symm

lemma ends_iff_lt {row : Row} (h : row.Legal) : (row.EndsInside ↔ row.stop < row.r) ∧ row.stop ≤ row.r := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, -, h⟩ := h
  cases seen with
  | failedAt x => exact ⟨Iff.rfl, h.2⟩
  | running x => exact ⟨⟨fun h => h.elim, fun h => absurd h (lt_irrefl _)⟩, le_rfl⟩
  | failedBy x => exact ⟨Iff.rfl, h.2⟩
  | failedBetween a c => exact ⟨Iff.rfl, h.2.2⟩

lemma endsOpen_iff {row : Row} (h : row.Legal) : row.EndsOpen ↔ row.stop ≠ ⊤ ∧ row.r = ⊤ := by
  unfold Row.EndsOpen
  rw [(ends_iff_lt h).1]
  constructor
  · rintro ⟨h1, h2⟩; rw [h2] at h1; exact ⟨h1.ne, h2⟩
  · rintro ⟨h1, h2⟩; rw [h2]; exact ⟨lt_top_iff_ne_top.mpr h1, rfl⟩

lemma alive_nonneg {row : Row} (h : row.Legal) : 0 ≤ row.aliveAt := by
  obtain ⟨-, hl0, hls, -⟩ := Row.parts h
  exact hl0.trans hls

variable {rows : List Row}

lemma fall_iff (h : ∀ row ∈ rows, row.Legal) : FallAllowed rows ↔ ∀ row ∈ rows, row.l = 0 → ¬row.StartsInside := by
  refine forall₂_congr fun row hr => ?_
  have h0 : 0 ≤ row.l := (h row hr).2.1
  rw [starts_iff_lt (h row hr)]
  constructor
  · intro k hl hs; rw [hl] at hs; exact (k hs).ne' hl
  · intro k hs
    by_contra hl
    have hl : row.l = 0 := le_antisymm (not_lt.mp hl) h0
    exact k hl (hl ▸ hs)

lemma rise_iff (h : ∀ row ∈ rows, row.Legal) : RiseAllowed rows ↔ ∀ row ∈ rows, ¬row.EndsOpen := by
  refine forall₂_congr fun row hr => ?_
  rw [endsOpen_iff (h row hr)]; tauto

lemma flat_iff_sides (h : ∀ row ∈ rows, row.Legal) : FlatAllowed rows ↔ ∀ row ∈ rows,
    (row.StartsInside → row.l = 0 → row.r = ⊤ ∧ ¬row.EndsOpen) ∧ (row.EndsOpen → row.l = 0 ∧ ¬row.StartsInside) := by
  refine forall₂_congr fun row hr => ?_
  have h0 : 0 ≤ row.l := (h row hr).2.1
  have ha := alive_nonneg (h row hr)
  have hs := starts_iff_lt (h row hr)
  have ho := endsOpen_iff (h row hr)
  have hle := (ends_iff_lt (h row hr)).2
  constructor
  · intro k
    constructor
    · intro h1 hl
      have h2 : 0 < row.aliveAt := hl ▸ hs.mp h1
      have h3 : row.stop = ⊤ := by
        by_contra h3
        exact (k h2 h3).1.ne' hl
      exact ⟨top_le_iff.mp (h3 ▸ hle), fun h4 => (ho.mp h4).1 h3⟩
    · intro h1
      obtain ⟨h2, h3⟩ := ho.mp h1
      have h4 : ¬0 < row.aliveAt := fun h4 => (k h4 h2).2 h3
      have h5 : row.aliveAt = 0 := le_antisymm (not_lt.mp h4) ha
      have h6 : row.l ≤ row.aliveAt := by
        obtain ⟨-, -, hls, -⟩ := Row.parts (h row hr)
        exact hls
      exact ⟨by linarith, fun h7 => by linarith [hs.mp h7]⟩
  · rintro ⟨k1, k2⟩ h1 h2
    constructor
    · by_contra hl
      have hl : row.l = 0 := le_antisymm (not_lt.mp hl) h0
      obtain ⟨h3, h4⟩ := k1 (hs.mpr (hl ▸ h1)) hl
      exact h4 (ho.mpr ⟨h2, h3⟩)
    · intro h3
      obtain ⟨h4, h5⟩ := k2 (ho.mpr ⟨h2, h3⟩)
      exact h5 (hs.mpr (h4 ▸ h1))

/-! ## The log-likelihood of each -/

/-- The log-likelihood of `u` units on one side and `v` on the other, with the shares that they have. -/
noncomputable def twoShares (u v : ℝ) : ℝ := u * log (u / (u + v)) + v * log (v / (u + v))

/-- The law that falls like the age to the power `-H`: the units watched from the start failed before every age in the data. -/
noncomputable def fallLawLik (rows : List Row) (H : ℝ) : ℝ := by
  classical exact (rows.map fun row => if 0 < row.l then underLaw (fallMass H) (fallDens H) row else 0).sum

/-- The law that rises like the age to the power `b`: those whose window has no end fail after every age. -/
noncomputable def riseLawLik (rows : List Row) (b : ℝ) : ℝ := by
  classical exact (rows.map fun row => if row.r ≠ ⊤ then underLaw (riseMass b) (riseDens b) row else 0).sum

/-- The weight of the units without a window that were found failed. -/
noncomputable def freeFailed (rows : List Row) : ℝ := by
  classical exact (rows.map fun row => if row.l = 0 ∧ row.r = ⊤ ∧ row.EndsInside then row.n else 0).sum

/-- The weight of the units without a window that were still running. -/
noncomputable def freeRunning (rows : List Row) : ℝ := by
  classical exact (rows.map fun row => if row.l = 0 ∧ row.r = ⊤ ∧ row.StartsInside then row.n else 0).sum

/-- The flat law, and the best shares before and after it for the units without a window. -/
noncomputable def flatLawLik (rows : List Row) : ℝ := by
  classical exact (rows.map fun row => if 0 < row.l ∧ row.r ≠ ⊤ then underLaw flatMass flatDens row else 0).sum + twoShares (freeFailed rows) (freeRunning rows)

/-- The weight of the rows that end inside their windows at the earliest such end. -/
noncomputable def endingThere (rows : List Row) : ℝ := by
  classical exact (rows.map fun row => if row.EndsInside ∧ (row.endAge : EReal) = firstEnd rows then row.n else 0).sum

/-- The weight of the rows that start inside their windows at the latest such start. -/
noncomputable def startingThere (rows : List Row) : ℝ := by
  classical exact (rows.map fun row => if row.StartsInside ∧ (row.aliveAt : EReal) = lastStart rows then row.n else 0).sum

/-- **The number to beat**: the highest log-likelihood of the laws that the Weibull tends to, as `number_to_beat` of the package works it out from the rows. If one
age explains every row it is `⊤` with a failure at a known age, 0 if there is room about that age, and else that of the best shares before and after it. The others
are the flat law and the best laws that fall and that rise like a power of the age, each where no row rules it out. -/
noncomputable def numberToBeat (rows : List Row) : EReal := by
  classical exact if lastStart rows ≤ firstEnd rows ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x then ⊤ else
    (if lastStart rows < firstEnd rows then 0 else if lastStart rows = firstEnd rows then ((twoShares (endingThere rows) (startingThere rows) : ℝ) : EReal) else ⊥) ⊔
    (if FlatAllowed rows then ((flatLawLik rows : ℝ) : EReal) else ⊥) ⊔
    (if FallAllowed rows then ⨆ H : {H : ℝ // 0 < H}, ((fallLawLik rows H : ℝ) : EReal) else ⊥) ⊔
    (if RiseAllowed rows then ⨆ b : {b : ℝ // 0 < b}, ((riseLawLik rows b : ℝ) : EReal) else ⊥)

/-! ## Two shares -/

lemma twoShares_nonpos {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) : twoShares u v ≤ 0 := by
  have h : ∀ x y : ℝ, 0 ≤ x → 0 ≤ y → x * log (x / (x + y)) ≤ 0 := fun x y hx hy =>
    mul_nonpos_of_nonneg_of_nonpos hx (log_nonpos (div_nonneg hx (add_nonneg hx hy)) (div_le_one_of_le₀ (by linarith) (add_nonneg hx hy)))
  have h2 := h v u hv hu
  rw [add_comm v u] at h2
  exact add_nonpos (h u v hu hv) h2

lemma twoShares_zero (u : ℝ) : twoShares u 0 = 0 ∧ twoShares 0 u = 0 := by
  unfold twoShares
  constructor <;> by_cases hu : u = 0 <;> simp [hu]

/-- No other shares do better. -/
lemma share_le_best {u v w : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (hw : 0 < w) (hw1 : w < 1) : u * log w + v * log (1 - w) ≤ twoShares u v := by
  have hw' : 0 < 1 - w := by linarith
  have neg1 : log w ≤ 0 := log_nonpos hw.le hw1.le
  have neg2 : log (1 - w) ≤ 0 := log_nonpos hw'.le (by linarith)
  rcases hu.eq_or_lt with rfl | hu
  · rw [(twoShares_zero v).2]; nlinarith
  rcases hv.eq_or_lt with rfl | hv
  · rw [(twoShares_zero u).1]; nlinarith
  have hs : 0 < u + v := add_pos hu hv
  have key : ∀ x y : ℝ, 0 < x → 0 < y → x * log y - x * log (x / (u + v)) ≤ y * (u + v) - x := by
    intro x y hx hy
    have h1 := log_le_sub_one_of_pos (show 0 < y * (u + v) / x by positivity)
    rw [log_div (by positivity) hx.ne', log_mul hy.ne' hs.ne'] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hx.le
    rw [show x * (y * (u + v) / x - 1) = y * (u + v) - x by field_simp] at h2
    rw [log_div hx.ne' hs.ne']; linarith
  have h1 := key u w hu hw
  have h2 := key v (1 - w) hv hw'
  unfold twoShares; nlinarith

/-- in terms of a hazard `H`: the share that fails is `1 - exp (-H)` -/
lemma share_le_hazard {u v H : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (hH : 0 < H) : u * log (1 - exp (-H)) + v * -H ≤ twoShares u v := by
  have h1 := exp_pos (-H)
  have h2 : exp (-H) < 1 := by rw [exp_lt_one_iff]; linarith
  have := share_le_best hu hv (w := 1 - exp (-H)) (by linarith) (by linarith)
  rw [sub_sub_cancel, log_exp] at this
  linarith

lemma share_reached {u v : ℝ} (hu : 0 < u) (hv : 0 < v) : ∃ H, 0 < H ∧ u * log (1 - exp (-H)) + v * -H = twoShares u v := by
  have hs : 0 < u + v := add_pos hu hv
  have h1 : 0 < v / (u + v) := by positivity
  have h2 : v / (u + v) < 1 := (div_lt_one hs).mpr (by linarith)
  refine ⟨-log (v / (u + v)), by linarith [log_neg h1 h2], ?_⟩
  rw [neg_neg, exp_log h1, show 1 - v / (u + v) = u / (u + v) by field_simp; ring]
  unfold twoShares; ring

end Surpyval.Truncated

#print axioms Surpyval.Truncated.oneAge_iff_ages
#print axioms Surpyval.Truncated.share_le_best
