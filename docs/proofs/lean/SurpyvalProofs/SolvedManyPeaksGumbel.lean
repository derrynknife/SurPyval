import SurpyvalProofs.SolvedManyPeaksAll
import SurpyvalProofs.TruncatedPackage
import SurpyvalProofs.TruncatedLimitsCeiling

/-!
# The Gumbel and the GumbelLEV

`docs/proofs/solved_many_peaks.rst` is about the cumulative hazard `θ e ^ (b y)`: a Weibull on the log `y` of the age, a Gumbel on the age, a GumbelLEV on minus the age with starts and
ends exchanged. The other files `SolvedManyPeaks*.lean` prove it for the Weibull on ages. Here is the step to the other two, for SurPyval's own likelihoods (`gumbelLik`,
`gumbelLevLik`), all rows in all windows (`LineRow`, `NormalRegression.lean`).

* `gumbel_same`, `lev_same`: for rows with (D) there are rows of ages, with (D), of which the log-likelihood of the Weibull is the same but for a constant (`Same`): with
  `alpha = e ^ mu` and `beta = 1 / sigma`, for the GumbelLEV `alpha = e ^ (- mu)`.
* So `ℓ*` is the same curve but for the constant (`Same.curve`), the values are the same but for it (`Same.values`), and the peaks are the same (`Same.peaks`, `Same.peaks_card`): what is proven of
  the curve and the peaks of the Weibull holds for the two.
* Said for them in full: `line_near_tangent` (Lemma 1; Theorems 2 (a), (b) and 3 (a) rest on it alone, by `halved_looks`, `halved_looks_peaks`, `left_near_best`), `line_right`, `line_ends` (Theorem 1).
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksGumbel

open TruncatedDefinitions TruncatedPackage TruncatedLimits TruncatedLimitsCeiling TruncatedLimitsRight SolvedManyPeaksMethod SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksRight SolvedManyPeaksFar SolvedManyPeaksStart
  SolvedManyPeaksWeibull

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## The likelihoods -/

/-- The log-likelihood of `Gumbel` (`mu`, `sigma`). -/
noncomputable def gumbelLik (D : ι → LineRow) (mu sigma : ℝ) : ℝ := lineLikOf (gumbelFF mu sigma) (gumbelDF mu sigma) D

/-- The log-likelihood of `GumbelLEV` (`mu`, `sigma`). -/
noncomputable def gumbelLevLik (D : ι → LineRow) (mu sigma : ℝ) : ℝ := lineLikOf (gumbelLevFF mu sigma) (gumbelLevDF mu sigma) D

/-- (D) of the page: some row starts after its window does, at `s`, some ends before its window does, at `e`, and `e < s`, or `e = s` and no row is a failure at a known age. -/
def ApartLine (D : ι → LineRow) : Prop :=
  ∃ s e : ℝ, (∃ i, (D i).StartsAt s) ∧ (∃ i, (D i).EndsAt e) ∧ (e < s ∨ e = s ∧ ∀ i y, (D i).seen ≠ .at y)

/-- The highest value at the shape `b = 1 / sigma`, over all places. -/
noncomputable def lineHighest (lik : ℝ → ℝ → ℝ) (b : ℝ) : ℝ := sSup (range fun mu => lik mu (1 / b))

/-- A peak of a likelihood of a place and a spread. -/
def IsLinePeak (lik : ℝ → ℝ → ℝ) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (mu, sigma), p ≠ (mu, sigma) → lik p.1 p.2 < lik mu sigma

/-! ## Rows of ages for rows on the line -/

/-- The age whose log it is, for an end of a range or the start of a window. -/
noncomputable def expAge : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 0
  | (x : ℝ) => exp x

/-- The same for the end of a window. -/
noncomputable def expEnd : EReal → WithTop ℝ
  | ⊥ => ((0 : ℝ) : WithTop ℝ)
  | ⊤ => ⊤
  | (x : ℝ) => (exp x : ℝ)

@[simp] lemma expAge_bot : expAge ⊥ = 0 := rfl
@[simp] lemma expAge_coe (x : ℝ) : expAge (x : EReal) = exp x := rfl
@[simp] lemma expEnd_top : expEnd ⊤ = ⊤ := rfl
@[simp] lemma expEnd_coe (x : ℝ) : expEnd (x : EReal) = (exp x : ℝ) := rfl

open Classical in
/-- The row of ages. -/
noncomputable def expRow (row : LineRow) : Row where
  seen := match row.seen with
    | .at y => .failedAt (exp y)
    | .within p q => if q = ⊤ then .running (expAge p) else .failedBetween (expAge p) (expAge q)
  l := expAge row.l
  r := expEnd row.r
  n := row.n

lemma logEnd_expAge {e : EReal} (h : e ≠ ⊤) : logEnd (expAge e) = e := by
  induction e with
  | bot => simp [logEnd]
  | top => exact absurd rfl h
  | coe x => simp [logEnd, (exp_pos x).not_ge]

lemma expAge_nonneg (e : EReal) : 0 ≤ expAge e := by
  induction e with
  | bot => exact le_rfl
  | top => exact le_rfl
  | coe x => exact (exp_pos x).le

lemma expAge_le {a b : EReal} (hb : b ≠ ⊤) (h : a ≤ b) : expAge a ≤ expAge b := by
  induction b with
  | top => exact absurd rfl hb
  | bot => rw [le_bot_iff.mp h]
  | coe b =>
    induction a with
    | bot => exact (exp_pos b).le
    | top => exact absurd h (not_le.mpr (EReal.coe_lt_top b))
    | coe a => exact exp_le_exp.mpr (EReal.coe_le_coe_iff.mp h)

lemma expAge_lt {a b : EReal} (hb : b ≠ ⊤) (h : a < b) : expAge a < expAge b := by
  induction b with
  | top => exact absurd rfl hb
  | bot => exact absurd h not_lt_bot
  | coe b =>
    induction a with
    | bot => exact exp_pos b
    | top => exact absurd h not_top_lt
    | coe a => exact exp_lt_exp.mpr (EReal.coe_lt_coe_iff.mp h)

lemma expAge_le_end {a b : EReal} (h : a ≤ b) : (expAge a : WithTop ℝ) ≤ expEnd b := by
  induction b with
  | top => exact le_top
  | bot => rw [le_bot_iff.mp h]; exact le_rfl
  | coe b => exact WithTop.coe_le_coe.mpr (expAge_le (EReal.coe_ne_top b) h)

lemma expAge_lt_end {a b : EReal} (h : a < b) : (expAge a : WithTop ℝ) < expEnd b := by
  induction b with
  | top => exact WithTop.coe_lt_top _
  | bot => exact absurd h not_lt_bot
  | coe b => exact WithTop.coe_lt_coe.mpr (expAge_lt (EReal.coe_ne_top b) h)

lemma logEndTop_expEnd {e : EReal} (h : e ≠ ⊥) : logEndTop (expEnd e) = e := by
  induction e with
  | bot => exact absurd rfl h
  | top => rfl
  | coe x => exact logEnd_expAge (EReal.coe_ne_top x)

lemma expRow_spec {row : LineRow} (h : row.Legal) : (expRow row).Legal ∧ (expRow row).onLog = row := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  cases seen with
  | «at» y =>
    have hl : l ≠ ⊤ := (h.1.trans_le le_top).ne
    have hr : r ≠ ⊥ := ((EReal.bot_lt_coe y).trans_le h.2).ne'
    refine ⟨⟨hn, expAge_nonneg _, expAge_lt (EReal.coe_ne_top y) h.1, expAge_le_end h.2⟩, ?_⟩
    simp only [expRow, Row.onLog, logEnd_expAge hl, logEndTop_expEnd hr, log_exp]
  | within p q =>
    obtain ⟨h₁, h₂, h₃⟩ := h
    have hp : p ≠ ⊤ := (h₂.trans_le le_top).ne
    have hl : l ≠ ⊤ := (h₁.trans_lt (h₂.trans_le le_top)).ne
    have hr : r ≠ ⊥ := ((bot_le.trans_lt h₂).trans_le h₃).ne'
    by_cases hq : q = ⊤
    · subst hq
      obtain rfl := top_le_iff.mp h₃
      have e : expRow ⟨.within p ⊤, l, ⊤, n⟩ = ⟨.running (expAge p), expAge l, ⊤, n⟩ := by simp [expRow]
      rw [e]
      refine ⟨⟨hn, expAge_nonneg _, expAge_le hp h₁, WithTop.coe_lt_top _⟩, ?_⟩
      simp only [Row.onLog, logEnd_expAge hl, logEnd_expAge hp]; rfl
    · have e : expRow ⟨.within p q, l, r, n⟩ = ⟨.failedBetween (expAge p) (expAge q), expAge l, expEnd r, n⟩ := by simp [expRow, hq]
      rw [e]
      refine ⟨⟨hn, expAge_nonneg _, expAge_le hp h₁, expAge_lt hq h₂, expAge_le_end h₃⟩, ?_⟩
      simp only [Row.onLog, logEnd_expAge hl, logEndTop_expEnd hr, logEnd_expAge hp, logEnd_expAge hq]

/-- The rows of ages of a data set, as a list. -/
noncomputable def ageRows (D : ι → LineRow) : List Row := Finset.univ.toList.map fun i => expRow (D i)

lemma mem_ageRows {row : Row} : row ∈ ageRows D ↔ ∃ i, expRow (D i) = row := by simp [ageRows]

lemma ageRows_legal (h : ∀ i, (D i).Legal) : ∀ row ∈ ageRows D, row.Legal := fun row hr => by
  obtain ⟨i, rfl⟩ := mem_ageRows.mp hr; exact (expRow_spec (h i)).1

lemma ageRows_apart (hD : ApartLine D) : Apart (ageRows D) := by
  obtain ⟨s, e, ⟨i, hi⟩, ⟨j, hj⟩, hh⟩ := hD
  refine ⟨exp s, exp e, ⟨_, mem_ageRows.mpr ⟨i, rfl⟩, ?_, ?_⟩, ⟨_, mem_ageRows.mpr ⟨j, rfl⟩, ?_, ?_⟩, ?_⟩
  · obtain ⟨h₁, h₂⟩ := hi
    generalize D i = row at *
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => simp only [LineRow.starts, EReal.coe_eq_coe_iff] at h₁; subst h₁; rfl
    | within p q =>
      simp only [LineRow.starts] at h₁; subst h₁
      by_cases hq : q = ⊤ <;> simp [expRow, hq, Row.start]
  · exact expAge_lt (EReal.coe_ne_top s) hi.2
  · obtain ⟨h₁, h₂⟩ := hj
    generalize D j = row at *
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => simp only [LineRow.stops, EReal.coe_eq_coe_iff] at h₁; subst h₁; rfl
    | within p q => simp only [LineRow.stops] at h₁; subst h₁; simp [expRow, Row.stop]
  · exact expAge_lt_end hj.2
  · refine hh.imp (fun h => exp_lt_exp.mpr h) fun ⟨h₁, h₂⟩ => ⟨by rw [h₁], fun row hr => ?_⟩
    obtain ⟨i, rfl⟩ := mem_ageRows.mp hr
    have := h₂ i
    generalize D i = row at *
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact absurd rfl (this y)
    | within p q => by_cases hq : q = ⊤ <;> simp [expRow, hq, Row.exact]

/-! ## The same likelihood -/

/-- The likelihood `lik` of a place `mu` and a spread `sigma` is that of a Weibull on the rows `R`, but for the constant `c`: with `alpha = e ^ (w mu)` and `beta = 1 / sigma`, `w` being 1 or -1. -/
structure Same (lik : ℝ → ℝ → ℝ) (R : List Row) (c w : ℝ) : Prop where
  legal : ∀ row ∈ R, row.Legal
  apart : Apart R
  sign : w * w = 1
  eq : ∀ mu sigma, 0 < sigma → lik mu sigma = logLik R (exp (w * mu)) (1 / sigma) + c

lemma gumbel_eq (h : ∀ i, (D i).Legal) {mu sigma : ℝ} (hs : 0 < sigma) :
    gumbelLik D mu sigma = logLik (ageRows D) (exp mu) (1 / sigma) + ∑ i, (expRow (D i)).logAge := by
  have hs' : 0 < 1 / sigma := one_div_pos.mpr hs
  have hE : ∀ i, (expRow (D i)).Legal := fun i => (expRow_spec (h i)).1
  have e₁ : logLik (ageRows D) (exp mu) (1 / sigma) = ∑ i, Row.logLik (exp mu) (1 / sigma) (expRow (D i)) := by
    unfold logLik ageRows; rw [List.map_map]; exact Finset.sum_map_toList _ _
  rw [e₁, weibull_logLik (exp_pos mu) hs' hE, weibull_ageLik (exp_pos mu) hs' hE, sub_add_cancel, log_exp]
  have e₂ : (fun i => (expRow (D i)).onLog) = D := funext fun i => (expRow_spec (h i)).2
  rw [e₂, show -(1 / sigma * mu) = -mu / sigma by ring]
  exact (lineLik_eq hs mu D).2.2.1

/-- **The Gumbel**: its likelihood is that of a Weibull on the ages `e ^ y`. -/
theorem gumbel_same (h : ∀ i, (D i).Legal) (hD : ApartLine D) : Same (gumbelLik D) (ageRows D) (∑ i, (expRow (D i)).logAge) 1 where
  legal := ageRows_legal h
  apart := ageRows_apart hD
  sign := one_mul 1
  eq := fun mu sigma hs => by rw [one_mul]; exact gumbel_eq h hs

lemma lev_eq {mu sigma : ℝ} (hs : 0 < sigma) : gumbelLevLik D mu sigma = gumbelLik (mirror D) (-mu) sigma := by
  unfold gumbelLevLik gumbelLik
  rw [(lineLik_eq hs mu D).2.2.2, (lineLik_eq hs (-mu) (mirror D)).2.2.1, ← largest_flip, show -(-mu) / sigma = -(-mu / sigma) by ring]
  exact (lik_mirror (L := largest) (1 / sigma) (-mu / sigma)).symm

omit [Fintype ι] in
lemma mirror_apart (hD : ApartLine D) : ApartLine (mirror D) := by
  obtain ⟨s, e, ⟨i, hi⟩, ⟨j, hj⟩, hh⟩ := hD
  refine ⟨-e, -s, ⟨j, ?_, ?_⟩, ⟨i, ?_, ?_⟩, ?_⟩
  · rw [mirror, flip_starts, hj.1]; rfl
  · exact EReal.neg_lt_neg_iff.mpr hj.2
  · rw [mirror, flip_stops, hi.1]; rfl
  · exact EReal.neg_lt_neg_iff.mpr hi.2
  · refine hh.imp (fun h => neg_lt_neg h) fun ⟨h₁, h₂⟩ => ⟨by rw [h₁], fun i y hc => ?_⟩
    have := h₂ i
    unfold mirror at hc
    generalize D i = row at *
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» z => exact this z rfl
    | within p q => simp [LineRow.flip] at hc

/-- **The GumbelLEV**: its likelihood is that of a Weibull on the ages `e ^ (- y)`, with starts and ends exchanged. No failure at a known age is at the end of its own window: that is the first part
of (D), and here in `(D i).flip.Legal`. -/
theorem lev_same (h : ∀ i, (D i).flip.Legal) (hD : ApartLine D) : Same (gumbelLevLik D) (ageRows (mirror D)) (∑ i, (expRow (mirror D i)).logAge) (-1) where
  legal := ageRows_legal h
  apart := ageRows_apart (mirror_apart hD)
  sign := by norm_num
  eq := fun mu sigma hs => by rw [lev_eq hs, gumbel_eq (D := mirror D) h hs, neg_one_mul]

/-! ## What is carried over -/

section Carried

variable {lik : ℝ → ℝ → ℝ} {R : List Row} {c w : ℝ} (hS : Same lik R c w)
include hS

lemma Same.back {alpha b : ℝ} (ha : 0 < alpha) (hb : 0 < b) : lik (w * log alpha) (1 / b) = logLik R alpha b + c := by
  rw [hS.eq _ _ (one_div_pos.mpr hb), ← mul_assoc, hS.sign, one_mul, exp_log ha, one_div_one_div]

/-- **The curve `ℓ*` is the same**, but for the constant. -/
theorem Same.curve {b : ℝ} (hb : 0 < b) : lineHighest lik b = highest R b + c := by
  have lub : IsLUB ((fun alpha => logLik R alpha b) '' Ioi 0) (highest R b) := by
    refine isLUB_csSup ⟨_, 1, mem_Ioi.mpr one_pos, rfl⟩ ⟨highest R b, ?_⟩
    rintro _ ⟨alpha, ha, rfl⟩; exact logLik_le_highest hS.legal hS.apart ha hb
  refine IsLUB.sSup_eq ⟨?_, fun M hM => ?_⟩
  · rintro _ ⟨mu, rfl⟩
    simp only
    rw [hS.eq _ _ (one_div_pos.mpr hb), one_div_one_div]
    linarith [lub.1 ⟨exp (w * mu), exp_pos _, rfl⟩]
  · have : highest R b ≤ M - c := lub.2 (by
      rintro _ ⟨alpha, ha, rfl⟩
      have := hM ⟨w * log alpha, rfl⟩
      simp only at this ⊢
      rw [hS.back ha hb] at this; linarith)
    linarith

/-- The log-likelihoods of all members of the family. -/
def lineValues (lik : ℝ → ℝ → ℝ) : Set ℝ := {V | ∃ mu sigma, 0 < sigma ∧ V = lik mu sigma}

/-- **The values are the same**, but for the constant. -/
theorem Same.values {L : ℝ} : IsLUB (lineValues lik) L ↔ IsLUB (SolvedManyPeaksRight.values R) (L - c) := by
  have e : ∀ M, M ∈ upperBounds (lineValues lik) ↔ M - c ∈ upperBounds (SolvedManyPeaksRight.values R) := fun M => by
    constructor
    · rintro hM _ ⟨alpha, b, ha, hb, rfl⟩
      have := hM ⟨w * log alpha, 1 / b, one_div_pos.mpr hb, rfl⟩
      rw [hS.back ha hb] at this; linarith
    · rintro hM _ ⟨mu, sigma, hs, rfl⟩
      have := hM ⟨exp (w * mu), 1 / sigma, exp_pos _, one_div_pos.mpr hs, rfl⟩
      rw [hS.eq _ _ hs]; linarith
  constructor
  · rintro ⟨h₁, h₂⟩
    refine ⟨(e L).mp h₁, fun M hM => ?_⟩
    have := h₂ ((e (M + c)).mpr (by rwa [add_sub_cancel_right])); linarith
  · rintro ⟨h₁, h₂⟩
    refine ⟨(e L).mpr h₁, fun M hM => ?_⟩
    have := h₂ ((e M).mp hM); linarith

/-- **The peaks are the same.** -/
theorem Same.peaks {mu sigma : ℝ} (hs : 0 < sigma) : IsLinePeak lik mu sigma ↔ IsPeak R (exp (w * mu)) (1 / sigma) := by
  have hb := one_div_pos.mpr hs
  have w0 : w ≠ 0 := fun e => by have := hS.sign; rw [e] at this; norm_num at this
  constructor
  · rintro ⟨-, hp⟩
    refine ⟨exp_pos _, hb, ?_⟩
    have cont : Tendsto (fun p : ℝ × ℝ => (w * log p.1, 1 / p.2)) (𝓝 (exp (w * mu), 1 / sigma)) (𝓝 (mu, sigma)) := by
      have h₁ : ContinuousAt (fun p : ℝ × ℝ => (w * log p.1, 1 / p.2)) (exp (w * mu), 1 / sigma) :=
        ((continuousAt_fst.log (exp_pos _).ne').const_mul w).prodMk (continuousAt_const.div continuousAt_snd hb.ne')
      have h₂ := h₁.tendsto
      simp only [log_exp, one_div_one_div] at h₂
      rwa [← mul_assoc, hS.sign, one_mul] at h₂
    have pos : ∀ᶠ p : ℝ × ℝ in 𝓝 (exp (w * mu), 1 / sigma), 0 < p.1 ∧ 0 < p.2 := (continuousAt_fst.eventually (lt_mem_nhds (exp_pos _))).and (continuousAt_snd.eventually (lt_mem_nhds hb))
    filter_upwards [cont.eventually hp, pos] with p h₁ ⟨p₁, p₂⟩ hne
    have := h₁ fun e => hne (by
      obtain ⟨e₁, e₂⟩ := Prod.mk.inj e
      refine Prod.ext ?_ ?_
      · simp only; rw [← e₁, ← mul_assoc, hS.sign, one_mul, exp_log p₁]
      · simp only; rw [← e₂, one_div_one_div])
    rw [hS.back p₁ p₂, hS.eq _ _ hs] at this
    linarith
  · rintro ⟨-, -, hp⟩
    refine ⟨hs, ?_⟩
    have cont : Tendsto (fun p : ℝ × ℝ => (exp (w * p.1), 1 / p.2)) (𝓝 (mu, sigma)) (𝓝 (exp (w * mu), 1 / sigma)) :=
      (((continuousAt_fst.const_mul w).rexp).prodMk (continuousAt_const.div continuousAt_snd hs.ne') : ContinuousAt (fun p : ℝ × ℝ => (exp (w * p.1), 1 / p.2)) (mu, sigma)).tendsto
    filter_upwards [cont.eventually hp, continuousAt_snd.eventually (lt_mem_nhds hs)] with p h₁ p₂ hne
    have := h₁ fun e => hne (by
      obtain ⟨e₁, e₂⟩ := Prod.mk.inj e
      refine Prod.ext (mul_left_cancel₀ w0 (exp_injective e₁)) ?_
      simp only
      have p₂ : 0 < p.2 := p₂
      rw [one_div, one_div] at e₂; exact inv_injective e₂)
    rw [hS.eq _ _ hs, hS.eq _ _ p₂]
    linarith

/-- **There are as many.** -/
theorem Same.peaks_card : {p : ℝ × ℝ | IsLinePeak lik p.1 p.2}.encard = {p : ℝ × ℝ | IsPeak R p.1 p.2}.encard := by
  have w0 : w ≠ 0 := fun e => by have := hS.sign; rw [e] at this; norm_num at this
  have im : {p : ℝ × ℝ | IsPeak R p.1 p.2} = (fun p : ℝ × ℝ => (exp (w * p.1), 1 / p.2)) '' {p | IsLinePeak lik p.1 p.2} := by
    ext q
    constructor
    · intro hq
      have hq : IsPeak R q.1 q.2 := hq
      have e : (exp (w * (w * log q.1)), 1 / (1 / q.2)) = q := by rw [← mul_assoc, hS.sign, one_mul, exp_log hq.1, one_div_one_div]
      refine ⟨(w * log q.1, 1 / q.2), ?_, e⟩
      have := (hS.peaks (mu := w * log q.1) (one_div_pos.mpr hq.2.1)).mpr
      refine this ?_
      rw [(Prod.mk.inj e).1, (Prod.mk.inj e).2]; exact hq
    · rintro ⟨p, hp, rfl⟩; exact (hS.peaks hp.1).mp hp
  rw [im, InjOn.encard_image]
  rintro p hp q hq e
  obtain ⟨e₁, e₂⟩ := Prod.mk.inj e
  refine Prod.ext (mul_left_cancel₀ w0 (exp_injective e₁)) ?_
  rw [one_div, one_div] at e₂; exact inv_injective e₂

/-- **Lemma 1** of solved_many_peaks.rst for the family: on a closed stretch of shapes `ℓ*` is within `C (b - m) ^ 2 / 2` of its tangents, and each piece has a ceiling that is too high by
at most `C h ^ 2`. (That is all that Theorems 2 (a), (b) and 3 (a) use of the family: `halved_looks`, `halved_looks_peaks`, `left_near_best`.) -/
theorem line_near_tangent {b₀ B : ℝ} (hb₀ : 0 < b₀) : ∃ C, 0 ≤ C ∧ ∃ d : ℝ → ℝ,
    (∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |lineHighest lik b - (lineHighest lik m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2) ∧
      ∀ x y, b₀ ≤ x → x < y → y ≤ B → (∀ b ∈ Icc x y, lineHighest lik b ≤ ceiling (lineHighest lik) d C x y) ∧
        ∀ M, (∀ b ∈ Icc x y, lineHighest lik b ≤ M) → ceiling (lineHighest lik) d C x y ≤ M + C * ((y - x) / 2) ^ 2 := by
  obtain ⟨C, t, -, hl⟩ := lemma1_holds hS.legal hS.apart hb₀ (B := B)
  have near : ∀ m ∈ Icc b₀ B, ∀ b ∈ Icc b₀ B, |lineHighest lik b - (lineHighest lik m + (SolvedManyPeaksBend.inShape (inTwo R) (m, t m)) * (b - m))| ≤ C / 2 * (b - m) ^ 2 := fun m hm b hb => by
    rw [hS.curve (hb₀.trans_le hm.1), hS.curve (hb₀.trans_le hb.1)]
    refine le_trans (le_of_eq ?_) (hl.near m hm b hb)
    congr 1; ring
  exact ⟨C, hl.nonneg, _, near, fun x y hx hxy hy => ceiling_is near hl.nonneg hx hxy hy⟩

/-- The ceilings beyond the ends, for the family: those of the Weibull's rows, and the constant. -/
theorem line_ceilings {U : ℝ → ℝ → ℝ} {best : EReal} (above : ∀ x y b, 0 < x → x ≤ b → b ≤ y → lineHighest lik b ≤ U x y)
    (tends : ∀ b M, 0 < b → lineHighest lik b ≤ M → best ≤ M → ∀ η > 0, ∃ δ > 0, ∀ x y, 0 < x → x < y → b - δ < x → y < b + δ → U x y ≤ M + η) :
    Ceilings (lineHighest lik) U (fun v => lowerCeiling R v + (c : EReal)) (fun v => upperCeiling R v + (c : EReal)) best where
  smooth := ((highest_smooth hS.legal hS.apart).add continuousOn_const).congr fun b hb => hS.curve hb
  above := above
  tends := tends
  above₀ := fun v b hb hbv => by rw [hS.curve hb, EReal.coe_add]; exact add_le_add_left (lower_above hS.legal hb hbv) _
  above₁ := fun v b hv hvb => by rw [hS.curve (hv.trans_le hvb), EReal.coe_add]; exact add_le_add_left (upper_above hS.legal hv hvb) _
  tends₀ := fun M hM η hη => by
    have h₁ : ∀ᶠ b in 𝓝[>] (0:ℝ), highest R b ≤ M - c := by
      filter_upwards [hM, self_mem_nhdsWithin] with b h₁ hb
      rw [hS.curve hb] at h₁; linarith
    filter_upwards [(lower_tends hS.legal hS.apart).1 _ h₁ η hη] with v hv
    refine (add_le_add_left hv _).trans (le_of_eq ?_)
    rw [← EReal.coe_add]; congr 1; ring
  tends₁ := fun M hM η hη => by
    have h₁ : ∀ᶠ b in atTop, highest R b ≤ M - c := by
      filter_upwards [hM, eventually_gt_atTop 0] with b h₁ hb
      rw [hS.curve hb] at h₁; linarith
    filter_upwards [(upper_tends hS.legal hS.apart).1 _ h₁ η hη] with v hv
    refine (add_le_add_left hv _).trans (le_of_eq ?_)
    rw [← EReal.coe_add]; congr 1; ring
  some₀ := by
    obtain ⟨v, hv, h⟩ := (lower_tends hS.legal hS.apart).2
    exact ⟨v, hv, (EReal.add_lt_top h (EReal.coe_ne_top c)).ne⟩
  some₁ := by
    obtain ⟨v, hv, h⟩ := (upper_tends hS.legal hS.apart).2
    exact ⟨v, hv, (EReal.add_lt_top h (EReal.coe_ne_top c)).ne⟩

lemma line_bound {L : ℝ} : IsLUB (lineHighest lik '' Ioi 0) L ↔ IsLUB (lineValues lik) L := by
  rw [hS.values, ← same_bound hS.legal hS.apart]
  have e : ∀ M, M ∈ upperBounds (lineHighest lik '' Ioi 0) ↔ M - c ∈ upperBounds (highest R '' Ioi 0) := fun M => by
    constructor
    · rintro hM _ ⟨b, hb, rfl⟩
      have := hM ⟨b, hb, rfl⟩
      rw [hS.curve hb] at this; linarith
    · rintro hM _ ⟨b, hb, rfl⟩
      have := hM ⟨b, hb, rfl⟩
      rw [hS.curve hb]; linarith
  constructor
  · rintro ⟨h₁, h₂⟩
    refine ⟨(e L).mp h₁, fun M hM => ?_⟩
    have := h₂ ((e (M + c)).mpr (by rwa [add_sub_cancel_right])); linarith
  · rintro ⟨h₁, h₂⟩
    refine ⟨(e L).mpr h₁, fun M hM => ?_⟩
    have := h₂ ((e M).mp hM); linarith

/-- **Theorem 1** of solved_many_peaks.rst for the Gumbel and the GumbelLEV (`gumbel_same`, `lev_same`): for every `ε > 0` the method does not go on without end, and when it stops, `L - ε ≤ H ≤ L`
and no member has a log-likelihood above `H + ε`. `U` is any ceiling of the pieces as the page asks for (`PieceCeiling` in `SolvedManyPeaksRight.lean`). -/
theorem line_right_and_ends {U : ℝ → ℝ → ℝ} {best : EReal} (above : ∀ x y b, 0 < x → x ≤ b → b ≤ y → lineHighest lik b ≤ U x y)
    (tends : ∀ b M, 0 < b → lineHighest lik b ≤ M → best ≤ M → ∀ η > 0, ∃ δ > 0, ∀ x y, 0 < x → x < y → b - δ < x → y < b + δ → U x y ≤ M + η) :
    ∃ (E₀ E₁ : ℝ → EReal) (L : ℝ), IsLUB (lineValues lik) L ∧ (best ≤ L → ∀ ε > 0,
      (¬∃ s : ℕ → State, Begins (lineHighest lik) best (s 0) ∧ ∀ n, Goes (lineHighest lik) U E₀ E₁ ε (s n) (s (n + 1))) ∧
      ∀ s t H, Begins (lineHighest lik) best s → Relation.ReflTransGen (Goes (lineHighest lik) U E₀ E₁ ε) s t → Looked (lineHighest lik) t H → Stops U E₀ E₁ ε t H →
        L - ε ≤ H ∧ H ≤ L ∧ ∀ mu sigma, 0 < sigma → lik mu sigma ≤ H + ε) := by
  have hC := line_ceilings hS above tends
  obtain ⟨L, hL⟩ := weibull_bounded hS.legal hS.apart
  have hL' : IsLUB (lineValues lik) (L + c) := hS.values.mpr (by rwa [add_sub_cancel_right])
  have hL₂ := (line_bound hS).mpr hL'
  refine ⟨_, _, L + c, hL', fun hbest ε hε => ⟨method_ends hC hL₂ hbest hε, fun s t H hs hgo hlook hstop => ?_⟩⟩
  obtain ⟨h₁, h₂, h₃⟩ := method_right hC hL₂ hbest hs hgo hlook hε hstop
  refine ⟨h₂, h₃, fun mu sigma hs' => ?_⟩
  have hb := one_div_pos.mpr hs'
  refine le_trans ?_ (h₁ _ hb)
  rw [hS.curve hb, hS.eq _ _ hs']
  linarith [logLik_le_highest hS.legal hS.apart (exp_pos (w * mu)) hb]

end Carried

end Surpyval.SolvedManyPeaksGumbel

#print axioms Surpyval.SolvedManyPeaksGumbel.gumbel_same
#print axioms Surpyval.SolvedManyPeaksGumbel.lev_same
#print axioms Surpyval.SolvedManyPeaksGumbel.Same.peaks_card
#print axioms Surpyval.SolvedManyPeaksGumbel.line_near_tangent
#print axioms Surpyval.SolvedManyPeaksGumbel.line_right_and_ends
