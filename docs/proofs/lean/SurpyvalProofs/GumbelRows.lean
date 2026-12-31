import SurpyvalProofs.RingLevel

/-!
# A Gumbel is a Weibull on the log of the age

`docs/proofs/counting_peaks.rst` and `turning_count.rst` have one likelihood for the Weibull (on the log of the age), the Gumbel (on the age) and the GumbelLEV (on minus the age). The theorems of this folder on rows are for the Weibull. Here is why they hold for the other two:
a Gumbel at rows with the ages `y` has the log-likelihood of a Weibull at the ages `exp y`, up to a number that hangs on neither parameter (`gumbel_logLik`), so its peaks are one to one with the Weibull's (`gumbel_peaks`). A GumbelLEV is a Gumbel on minus the ages (`gumbelLEV_logLik`, `gumbelLEV_peaks`).
-/

open Real Set Filter Topology

namespace Surpyval

/-- The chance to live longer than `y`, `y` an age or the start of time (`Gumbel.sf`); 0 for no end. -/
noncomputable def gumbelSurv (m s : ℝ) (y : ℝ) : ℝ := exp (-exp ((y - m) / s))

/-- The density (`Gumbel.df`). -/
noncomputable def gumbelDf (m s : ℝ) (y : ℝ) : ℝ := 1 / s * exp ((y - m) / s - exp ((y - m) / s))

/-- The chance to fail after `p` and by `q`. -/
noncomputable def gumbelBetween (m s : ℝ) (p : WithBot ℝ) (q : WithTop ℝ) : ℝ :=
  (match p with | ⊥ => 1 | (p : ℝ) => gumbelSurv m s p) - (match q with | ⊤ => 0 | (q : ℝ) => gumbelSurv m s q)

/-- A row of the data of a Gumbel: as `Row`, but an age can be any number and the window can start at `⊥`. -/
structure GumbelRow where
  seen : Seen
  l : WithBot ℝ
  r : WithTop ℝ
  n : ℝ

/-- As `Row.Legal`. -/
def GumbelRow.Legal (row : GumbelRow) : Prop :=
  0 < row.n ∧
    match row.seen with
    | .failedAt x => row.l < x ∧ (x : WithTop ℝ) ≤ row.r
    | .running x => row.l ≤ x ∧ (x : WithTop ℝ) < row.r
    | .failedBy x => row.l < x ∧ (x : WithTop ℝ) ≤ row.r
    | .failedBetween a b => row.l ≤ a ∧ a < b ∧ (b : WithTop ℝ) ≤ row.r

noncomputable def GumbelRow.seenChance (m s : ℝ) (row : GumbelRow) : ℝ :=
  match row.seen with
  | .failedAt x => gumbelDf m s x
  | .running x => gumbelBetween m s x row.r
  | .failedBy x => gumbelBetween m s row.l x
  | .failedBetween a b => gumbelBetween m s a b

/-- The log-likelihood of a Gumbel. -/
noncomputable def gumbelLogLik (rows : List GumbelRow) (m s : ℝ) : ℝ :=
  (rows.map fun row => row.n * (log (row.seenChance m s) - log (gumbelBetween m s row.l row.r))).sum

/-- A peak of it. -/
def IsGumbelPeak (rows : List GumbelRow) (m s : ℝ) : Prop :=
  0 < s ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (m, s), p ≠ (m, s) → gumbelLogLik rows p.1 p.2 < gumbelLogLik rows m s

/-- The start and the end of a window, as `exp`; `⊥` is 0. -/
noncomputable def startExp : WithBot ℝ → ℝ | ⊥ => 0 | (l : ℝ) => exp l
noncomputable def endExp : WithTop ℝ → WithTop ℝ | ⊤ => ⊤ | (r : ℝ) => (exp r : ℝ)

/-- The row of the Weibull: every age `y` is `exp y`, and `⊥` is 0. -/
noncomputable def GumbelRow.toRow (row : GumbelRow) : Row where
  seen := match row.seen with
    | .failedAt x => .failedAt (exp x)
    | .running x => .running (exp x)
    | .failedBy x => .failedBy (exp x)
    | .failedBetween a b => .failedBetween (exp a) (exp b)
  l := startExp row.l
  r := endExp row.r
  n := row.n

/-- What does not hang on the parameters: the logs of the ages of the failures at known ages. -/
noncomputable def GumbelRow.left (row : GumbelRow) : ℝ := match row.seen with | .failedAt x => row.n * x | _ => 0

lemma GumbelRow.toRow_legal {row : GumbelRow} (h : row.Legal) : row.toRow.Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have l1 : ∀ {l : WithBot ℝ} {x : ℝ}, l < x → startExp l < exp x := fun {l x} h => by
    induction l with
    | bot => exact exp_pos x
    | coe l => exact exp_lt_exp.mpr (WithBot.coe_lt_coe.mp h)
  have l2 : ∀ {l : WithBot ℝ} {x : ℝ}, l ≤ x → startExp l ≤ exp x := fun {l x} h => by
    induction l with
    | bot => exact (exp_pos x).le
    | coe l => exact exp_le_exp.mpr (WithBot.coe_le_coe.mp h)
  have r1 : ∀ {r : WithTop ℝ} {x : ℝ}, (x : WithTop ℝ) < r → ((exp x : ℝ) : WithTop ℝ) < endExp r := fun {r x} h => by
    induction r with
    | top => exact WithTop.coe_lt_top _
    | coe r => exact WithTop.coe_lt_coe.mpr (exp_lt_exp.mpr (WithTop.coe_lt_coe.mp h))
  have r2 : ∀ {r : WithTop ℝ} {x : ℝ}, (x : WithTop ℝ) ≤ r → ((exp x : ℝ) : WithTop ℝ) ≤ endExp r := fun {r x} h => by
    induction r with
    | top => exact le_top
    | coe r => exact WithTop.coe_le_coe.mpr (exp_le_exp.mpr (WithTop.coe_le_coe.mp h))
  refine ⟨hn, by induction l with | bot => exact le_rfl | coe l => exact (exp_pos l).le, ?_⟩
  cases seen with
  | failedAt x => exact ⟨l1 h.1, r2 h.2⟩
  | running x => exact ⟨l2 h.1, r1 h.2⟩
  | failedBy x => exact ⟨l1 h.1, r2 h.2⟩
  | failedBetween a b => exact ⟨l2 h.1, exp_lt_exp.mpr h.2.1, r2 h.2.2⟩

section same

variable {m s : ℝ} (hs : 0 < s)
include hs

omit hs in
lemma gumbelSurv_exp (y : ℝ) : surv (exp m) (1 / s) (exp y) = gumbelSurv m s y := by
  unfold surv gumbelSurv
  rw [← exp_sub, ← exp_mul]; congr 3; ring

lemma between_exp (p : WithBot ℝ) (q : WithTop ℝ) :
    between (exp m) (1 / s) (startExp p) (endExp q) = gumbelBetween m s p q := by
  have z : surv (exp m) (1 / s) 0 = 1 := surv_zero (one_div_pos.mpr hs)
  induction p with
  | bot => induction q with
    | top => simp only [between, gumbelBetween, startExp, endExp, z, sub_zero]
    | coe q => simp only [between, gumbelBetween, startExp, endExp, z, gumbelSurv_exp]
  | coe p => induction q with
    | top => simp only [between, gumbelBetween, startExp, endExp, gumbelSurv_exp, sub_zero]
    | coe q => simp only [between, gumbelBetween, startExp, endExp, gumbelSurv_exp]

lemma dens_exp (y : ℝ) : log (gumbelDf m s y) = log (dens (exp m) (1 / s) (exp y)) + y := by
  have e : gumbelDf m s y = dens (exp m) (1 / s) (exp y) * exp y := by
    have := gumbelSurv_exp (m := m) (s := s) y
    unfold surv gumbelSurv at this
    unfold gumbelDf dens
    rw [this, ← exp_sub, ← exp_mul, div_eq_mul_inv (1 / s) (exp m), ← exp_neg, mul_assoc, mul_assoc, mul_assoc, ← exp_add, ← exp_add, ← exp_add]
    congr 2; field_simp; ring
  rw [e, log_mul (dens_pos (exp_pos _) (one_div_pos.mpr hs) (exp_pos _)).ne' (exp_pos _).ne', log_exp]

/-- **A Gumbel is a Weibull on `exp y`**, with `alpha = exp mu` and `beta = 1 / sigma`. -/
theorem gumbel_logLik (rows : List GumbelRow) : gumbelLogLik rows m s = logLik (rows.map GumbelRow.toRow) (exp m) (1 / s) + (rows.map GumbelRow.left).sum := by
  unfold gumbelLogLik logLik
  induction rows with
  | nil => simp
  | cons row rows ih =>
    simp only [List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    have : row.n * (log (row.seenChance m s) - log (gumbelBetween m s row.l row.r)) = row.toRow.logLik (exp m) (1 / s) + row.left := by
      have w := between_exp (m := m) hs row.l row.r
      obtain ⟨seen, l, r, n⟩ := row
      unfold Row.logLik Row.windowChance
      show _ = n * (_ - log (between (exp m) (1 / s) (startExp l) (endExp r))) + _
      simp only at w
      rw [w]
      cases seen with
      | failedAt x =>
        simp only [GumbelRow.seenChance, Row.seenChance, GumbelRow.toRow, GumbelRow.left]
        rw [dens_exp hs]; ring
      | running x =>
        simp only [GumbelRow.seenChance, Row.seenChance, GumbelRow.toRow, GumbelRow.left]
        rw [← between_exp hs]; simp only [startExp, endExp, add_zero]
      | failedBy x =>
        simp only [GumbelRow.seenChance, Row.seenChance, GumbelRow.toRow, GumbelRow.left]
        rw [← between_exp hs]; simp only [startExp, endExp, add_zero]
      | failedBetween a b =>
        simp only [GumbelRow.seenChance, Row.seenChance, GumbelRow.toRow, GumbelRow.left]
        rw [← between_exp hs]; simp only [startExp, endExp, add_zero]
    rw [this]; ring

end same

/-- **The peaks of a Gumbel** are one to one with those of the Weibull. -/
theorem isGumbelPeak_iff (rows : List GumbelRow) {m s : ℝ} (hs : 0 < s) : IsGumbelPeak rows m s ↔ IsPeak (rows.map GumbelRow.toRow) (exp m) (1 / s) := by
  constructor
  · rintro ⟨-, hev⟩
    refine ⟨exp_pos _, one_div_pos.mpr hs, ?_⟩
    have t : Tendsto (fun q : ℝ × ℝ => (log q.1, 1 / q.2)) (𝓝 (exp m, 1 / s)) (𝓝 (m, s)) := by
      have c : ContinuousAt (fun q : ℝ × ℝ => (log q.1, 1 / q.2)) (exp m, 1 / s) :=
        (continuousAt_fst.log (exp_pos m).ne').prodMk (continuousAt_const.div continuousAt_snd (one_div_pos.mpr hs).ne')
      have := c.tendsto
      simpa only [log_exp, one_div_one_div] using this
    filter_upwards [t.eventually hev, (continuous_fst.tendsto (exp m, 1 / s)).eventually (Ioi_mem_nhds (exp_pos m)), (continuous_snd.tendsto (exp m, 1 / s)).eventually (Ioi_mem_nhds (one_div_pos.mpr hs))] with q h1 q1 q2 ne
    have q1 : 0 < q.1 := q1
    have q2 : 0 < q.2 := q2
    have := h1 fun e => ne (Prod.ext (by have := congrArg Prod.fst e; simp only at this; rw [← this, exp_log q1]) (by have := congrArg Prod.snd e; simp only at this; rw [← this, one_div_one_div]))
    rw [gumbel_logLik (one_div_pos.mpr q2), gumbel_logLik hs, exp_log q1, one_div_one_div] at this
    linarith
  · rintro ⟨-, -, hev⟩
    refine ⟨hs, ?_⟩
    have t : Tendsto (fun q : ℝ × ℝ => (exp q.1, 1 / q.2)) (𝓝 (m, s)) (𝓝 (exp m, 1 / s)) :=
      (continuous_exp.continuousAt.comp continuousAt_fst).prodMk (continuousAt_const.div continuousAt_snd hs.ne')
    filter_upwards [t.eventually hev, (continuous_snd.tendsto (m, s)).eventually (Ioi_mem_nhds hs)] with q h1 q2 ne
    have q2 : 0 < q.2 := q2
    have := h1 fun e => ne (Prod.ext (exp_injective (congrArg Prod.fst e)) (by have := congrArg Prod.snd e; simpa using this))
    rw [gumbel_logLik q2, gumbel_logLik hs]; linarith

/-- So there are as many. -/
theorem gumbel_peaks (rows : List GumbelRow) : {p : ℝ × ℝ | IsGumbelPeak rows p.1 p.2}.encard = {p : ℝ × ℝ | IsPeak (rows.map GumbelRow.toRow) p.1 p.2}.encard := by
  have im : {p : ℝ × ℝ | IsPeak (rows.map GumbelRow.toRow) p.1 p.2} = (fun p : ℝ × ℝ => (exp p.1, 1 / p.2)) '' {p : ℝ × ℝ | IsGumbelPeak rows p.1 p.2} := by
    ext q; constructor
    · intro hq
      have hq : IsPeak _ q.1 q.2 := hq
      refine ⟨(log q.1, 1 / q.2), ?_, Prod.ext (exp_log hq.1) (one_div_one_div _)⟩
      show IsGumbelPeak rows (log q.1) (1 / q.2)
      rw [isGumbelPeak_iff rows (one_div_pos.mpr hq.2.1), exp_log hq.1, one_div_one_div]; exact hq
    · rintro ⟨p, hp, rfl⟩
      exact (isGumbelPeak_iff rows hp.1).mp hp
  rw [im, Function.Injective.encard_image]
  intro p q e
  exact Prod.ext (exp_injective (congrArg Prod.fst e)) (by have := congrArg Prod.snd e; simpa using this)

/-! ## The GumbelLEV -/

/-- The chance to have failed by `y` (`GumbelLEV.ff`), and the density (`GumbelLEV.df`). -/
noncomputable def levFf (m s y : ℝ) : ℝ := exp (-exp (-(y - m) / s))
noncomputable def levDf (m s y : ℝ) : ℝ := 1 / s * exp (-(y - m) / s - exp (-(y - m) / s))

noncomputable def levBetween (m s : ℝ) (p : WithBot ℝ) (q : WithTop ℝ) : ℝ :=
  (match q with | ⊤ => 1 | (q : ℝ) => levFf m s q) - (match p with | ⊥ => 0 | (p : ℝ) => levFf m s p)

noncomputable def GumbelRow.levChance (m s : ℝ) (row : GumbelRow) : ℝ :=
  match row.seen with
  | .failedAt x => levDf m s x
  | .running x => levBetween m s x row.r
  | .failedBy x => levBetween m s row.l x
  | .failedBetween a b => levBetween m s a b

/-- The log-likelihood of a GumbelLEV. -/
noncomputable def levLogLik (rows : List GumbelRow) (m s : ℝ) : ℝ :=
  (rows.map fun row => row.n * (log (row.levChance m s) - log (levBetween m s row.l row.r))).sum

def IsLevPeak (rows : List GumbelRow) (m s : ℝ) : Prop :=
  0 < s ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (m, s), p ≠ (m, s) → levLogLik rows p.1 p.2 < levLogLik rows m s

/-- The two ends of a window, with minus the ages. -/
def flipEnd : WithTop ℝ → WithBot ℝ | ⊤ => ⊥ | (r : ℝ) => (-r : ℝ)
def flipStart : WithBot ℝ → WithTop ℝ | ⊥ => ⊤ | (l : ℝ) => (-l : ℝ)

/-- Minus the ages: a unit still running is then one found failed. -/
def GumbelRow.flip (row : GumbelRow) : GumbelRow where
  seen := match row.seen with
    | .failedAt x => .failedAt (-x)
    | .running x => .failedBy (-x)
    | .failedBy x => .running (-x)
    | .failedBetween a b => .failedBetween (-b) (-a)
  l := flipEnd row.r
  r := flipStart row.l
  n := row.n

/-- Rows that are legal for a GumbelLEV: a failure at a known age is before the end of its window. -/
def GumbelRow.LevLegal (row : GumbelRow) : Prop :=
  0 < row.n ∧
    match row.seen with
    | .failedAt x => row.l ≤ x ∧ (x : WithTop ℝ) < row.r
    | .running x => row.l ≤ x ∧ (x : WithTop ℝ) < row.r
    | .failedBy x => row.l < x ∧ (x : WithTop ℝ) ≤ row.r
    | .failedBetween a b => row.l ≤ a ∧ a < b ∧ (b : WithTop ℝ) ≤ row.r

lemma GumbelRow.flip_legal {row : GumbelRow} (h : row.LevLegal) : row.flip.Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have l1 : ∀ {l : WithBot ℝ} {x : ℝ}, l < x → ((-x : ℝ) : WithTop ℝ) < flipStart l := fun {l x} h => by
    induction l with
    | bot => exact WithTop.coe_lt_top _
    | coe l => exact WithTop.coe_lt_coe.mpr (neg_lt_neg (WithBot.coe_lt_coe.mp h))
  have l2 : ∀ {l : WithBot ℝ} {x : ℝ}, l ≤ x → ((-x : ℝ) : WithTop ℝ) ≤ flipStart l := fun {l x} h => by
    induction l with
    | bot => exact le_top
    | coe l => exact WithTop.coe_le_coe.mpr (neg_le_neg (WithBot.coe_le_coe.mp h))
  have r1 : ∀ {r : WithTop ℝ} {x : ℝ}, (x : WithTop ℝ) < r → flipEnd r < ((-x : ℝ) : WithBot ℝ) := fun {r x} h => by
    induction r with
    | top => exact WithBot.bot_lt_coe _
    | coe r => exact WithBot.coe_lt_coe.mpr (neg_lt_neg (WithTop.coe_lt_coe.mp h))
  have r2 : ∀ {r : WithTop ℝ} {x : ℝ}, (x : WithTop ℝ) ≤ r → flipEnd r ≤ ((-x : ℝ) : WithBot ℝ) := fun {r x} h => by
    induction r with
    | top => exact bot_le
    | coe r => exact WithBot.coe_le_coe.mpr (neg_le_neg (WithTop.coe_le_coe.mp h))
  refine ⟨hn, ?_⟩
  cases seen with
  | failedAt x => exact ⟨r1 h.2, l2 h.1⟩
  | running x => exact ⟨r1 h.2, l2 h.1⟩
  | failedBy x => exact ⟨r2 h.2, l1 h.1⟩
  | failedBetween a b => exact ⟨r2 h.2.2, neg_lt_neg h.2.1, l2 h.1⟩

lemma levBetween_flip (m s : ℝ) (p : WithBot ℝ) (q : WithTop ℝ) :
    gumbelBetween (-m) s (flipEnd q) (flipStart p) = levBetween m s p q := by
  have e : ∀ y : ℝ, gumbelSurv (-m) s (-y) = levFf m s y := fun y => by unfold gumbelSurv levFf; congr 4; ring
  induction p with
  | bot => induction q with
    | top => rfl
    | coe q => simp only [gumbelBetween, levBetween, flipEnd, flipStart, e]
  | coe p => induction q with
    | top => simp only [gumbelBetween, levBetween, flipEnd, flipStart, e]
    | coe q => simp only [gumbelBetween, levBetween, flipEnd, flipStart, e]

/-- **A GumbelLEV is a Gumbel on minus the ages**, with `-mu` for `mu`. -/
theorem gumbelLEV_logLik (rows : List GumbelRow) (m s : ℝ) : levLogLik rows m s = gumbelLogLik (rows.map GumbelRow.flip) (-m) s := by
  unfold levLogLik gumbelLogLik
  rw [List.map_map]
  congr 1
  refine List.map_congr_left fun row _ => ?_
  have w := levBetween_flip m s row.l row.r
  obtain ⟨seen, l, r, n⟩ := row
  simp only at w
  simp only [Function.comp]
  show _ = n * (_ - log (gumbelBetween (-m) s (flipEnd r) (flipStart l)))
  rw [w]
  congr 3
  cases seen with
  | failedAt x =>
    simp only [GumbelRow.levChance, GumbelRow.seenChance, GumbelRow.flip, levDf, gumbelDf]
    rw [show -(x - m) = -x - -m by ring]
  | running x => exact (levBetween_flip m s x r).symm
  | failedBy x => exact (levBetween_flip m s l x).symm
  | failedBetween a b => exact (levBetween_flip m s a b).symm

lemma isLevPeak_flip (rows : List GumbelRow) (m s : ℝ) : IsLevPeak rows m s ↔ IsGumbelPeak (rows.map GumbelRow.flip) (-m) s := by
  refine and_congr_right fun _ => ?_
  have H : (𝓝 (-m, s) : Filter (ℝ × ℝ)) = Filter.map (fun p : ℝ × ℝ => (-p.1, p.2)) (𝓝 (m, s)) :=
    (((Homeomorph.neg ℝ).prodCongr (Homeomorph.refl ℝ)).map_nhds_eq (m, s)).symm
  rw [H, Filter.eventually_map]
  refine eventually_congr (Eventually.of_forall fun p => ?_)
  rw [gumbelLEV_logLik, gumbelLEV_logLik]
  simp [Prod.ext_iff]

/-- **The peaks of a GumbelLEV** are one to one with those of the Weibull at the ages `exp (-y)`, with `alpha = exp (-mu)` and `beta = 1 / sigma`. -/
theorem isLevPeak_iff (rows : List GumbelRow) {m s : ℝ} (hs : 0 < s) : IsLevPeak rows m s ↔ IsPeak ((rows.map GumbelRow.flip).map GumbelRow.toRow) (exp (-m)) (1 / s) :=
  (isLevPeak_flip rows m s).trans (isGumbelPeak_iff _ hs)

/-- So there are as many. -/
theorem gumbelLEV_peaks (rows : List GumbelRow) :
    {p : ℝ × ℝ | IsLevPeak rows p.1 p.2}.encard = {p : ℝ × ℝ | IsPeak ((rows.map GumbelRow.flip).map GumbelRow.toRow) p.1 p.2}.encard := by
  rw [← gumbel_peaks]
  have iff := isLevPeak_flip rows
  have im : {p : ℝ × ℝ | IsGumbelPeak (rows.map GumbelRow.flip) p.1 p.2} = (fun p : ℝ × ℝ => (-p.1, p.2)) '' {p : ℝ × ℝ | IsLevPeak rows p.1 p.2} := by
    ext q; constructor
    · intro hq
      refine ⟨(-q.1, q.2), (iff _ _).mpr ?_, by simp⟩
      rw [neg_neg]; exact hq
    · rintro ⟨p, hp, rfl⟩
      exact (iff _ _).mp hp
  rw [im, Function.Injective.encard_image]
  intro p q e
  simpa [Prod.ext_iff] using e

end Surpyval

#print axioms Surpyval.isGumbelPeak_iff
#print axioms Surpyval.gumbel_peaks
#print axioms Surpyval.isLevPeak_iff
#print axioms Surpyval.gumbelLEV_peaks
