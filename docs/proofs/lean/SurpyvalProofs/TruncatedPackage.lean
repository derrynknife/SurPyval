import SurpyvalProofs.TruncatedTouch
import SurpyvalProofs.LogisticEntry

/-!
# The seven families of SurPyval, and the laws of truncated.rst

The theorems on `docs/proofs/truncated.rst` are about `Law.lik`, with `a = 1 / sigma` and `b = -mu / sigma`,
and `y` the log of the age for a Weibull, a LogNormal and a LogLogistic. Here is the step to SurPyval's own
parameters and ages.

A family is given by its share failed `ff` and its density `df` as in SurPyval. `ageLik` is the
log-likelihood of rows of ages (`Row` of `Definitions.lean`, the lines of `fit(x, c, n, tl, tr)`), and
`lineLikOf` that of rows on the whole line.

* `lineLik_eq`: for the Normal, the Logistic, the Gumbel and the GumbelLEV they are the same number.
* `ageLik_eq`: for the Weibull, the LogNormal and the LogLogistic they differ by the weighted sum of the logs
  of the known failure ages, which no parameter changes; so the best answers are the same (`ageBest_iff`).
* `weibull_logLik`: for the Weibull `ageLik` is `logLik` of `Definitions.lean`.
* `hr_line`, `hr_age`: with SurPyval's `hr=` the share failed is `1 - sf ^ hr`, and that is `Law.ratio`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedPackage

open TruncatedDefinitions TruncatedOneTime

/-! ## The families as SurPyval has them -/

/-- `Normal.ff` and `Normal.df` (`mu`, `sigma`), by Mathlib's normal law. -/
noncomputable def normalFF (mu sigma x : ℝ) : ℝ := normalChance mu sigma ⊥ x
noncomputable def normalDF (mu sigma x : ℝ) : ℝ := normalDens mu sigma x

/-- `Logistic.ff` and `Logistic.df`. -/
noncomputable def logisticFF (mu sigma x : ℝ) : ℝ := 1 / (1 + exp (-((x - mu) / sigma)))
noncomputable def logisticDF (mu sigma x : ℝ) : ℝ := exp (-((x - mu) / sigma)) / (sigma * (1 + exp (-((x - mu) / sigma))) ^ 2)

/-- `Gumbel.ff` and `Gumbel.df`: the smallest value. -/
noncomputable def gumbelFF (mu sigma x : ℝ) : ℝ := 1 - exp (-exp ((x - mu) / sigma))
noncomputable def gumbelDF (mu sigma x : ℝ) : ℝ := 1 / sigma * exp ((x - mu) / sigma - exp ((x - mu) / sigma))

/-- `GumbelLEV.ff` and `GumbelLEV.df`: the largest value. -/
noncomputable def gumbelLevFF (mu sigma x : ℝ) : ℝ := exp (-exp (-((x - mu) / sigma)))
noncomputable def gumbelLevDF (mu sigma x : ℝ) : ℝ := 1 / sigma * exp (-((x - mu) / sigma + exp (-((x - mu) / sigma))))

/-- `Weibull.ff` and `Weibull.df` (`alpha`, `beta`). -/
noncomputable def weibullFF (alpha beta x : ℝ) : ℝ := 1 - surv alpha beta x
noncomputable def weibullDF (alpha beta x : ℝ) : ℝ := Surpyval.dens alpha beta x

/-- `LogNormal.ff` and `LogNormal.df` (`mu`, `sigma`), at an age above `0`. -/
noncomputable def lognormalFF (mu sigma x : ℝ) : ℝ := normalChance mu sigma ⊥ (log x : ℝ)
noncomputable def lognormalDF (mu sigma x : ℝ) : ℝ := normalDens mu sigma (log x) / x

/-- `LogLogistic.ff` and `LogLogistic.df` (`alpha`, `beta`). -/
noncomputable def loglogisticFF (alpha beta x : ℝ) : ℝ := 1 - llSurv alpha beta x
noncomputable def loglogisticDF (alpha beta x : ℝ) : ℝ := llDens alpha beta x

/-! ## The log-likelihood as SurPyval works it out -/

/-- The share failed by an end. -/
def endFF (ff : ℝ → ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (x : ℝ) => ff x

/-- The log-likelihood of rows on the line, from a share failed and a density. -/
noncomputable def lineLikOf {ι : Type*} [Fintype ι] (ff df : ℝ → ℝ) (D : ι → LineRow) : ℝ :=
  ∑ i, (D i).n * (log (match (D i).seen with
    | .at y => df y
    | .within p q => endFF ff q - endFF ff p) - log (endFF ff (D i).r - endFF ff (D i).l))

/-- The share failed by an age; nothing has failed at `0`, and everything in the end. -/
noncomputable def ageFF (ff : ℝ → ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (x : ℝ) => if x ≤ 0 then 0 else ff x

/-- The log-likelihood of rows of ages. -/
noncomputable def ageLik {ι : Type*} [Fintype ι] (ff df : ℝ → ℝ) (D : ι → Row) : ℝ :=
  ∑ i, (D i).n * (log (match (D i).seen with
    | .failedAt x => df x
    | .running x => ageFF ff (D i).r - ageFF ff x
    | .failedBy x => ageFF ff x - ageFF ff (D i).l
    | .failedBetween x y => ageFF ff y - ageFF ff x) - log (ageFF ff (D i).r - ageFF ff (D i).l))

variable {ι : Type*} [Fintype ι]

/-- Rows on the line. -/
lemma lineLik_of {L : Law} {ff df : ℝ → ℝ} {a b : ℝ} (h1 : ∀ x, ff x = L.F (a * x + b)) (h2 : ∀ x, df x = a * L.f (a * x + b)) (D : ι → LineRow) :
    lineLikOf ff df D = L.lik D a b := by
  have e : ∀ x : EReal, endFF ff x = L.upTo a b x := fun x => by
    induction x with
    | bot => rfl
    | top => rfl
    | coe x => exact h1 x
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Law.add, Law.chance, e]
  cases (D i).seen with
  | «at» y => simp only [Law.seen, Law.dens, h2]
  | within p q => simp only [Law.seen, Law.chance]

/-- Rows of ages. -/
lemma ageLik_of {L : Law} {ff df : ℝ → ℝ} {a b : ℝ} (ha : 0 < a) (h1 : ∀ x, 0 < x → ff x = L.F (a * log x + b))
    (h2 : ∀ x, 0 < x → df x = a * L.f (a * log x + b) / x) {D : ι → Row} (hD : ∀ i, (D i).Legal) :
    ageLik ff df D = L.lik (fun i => (D i).onLog) a b - ∑ i, (D i).logAge := by
  have e1 : ∀ x : ℝ, ageFF ff (x : WithTop ℝ) = L.upTo a b (logEnd x) := fun x => by
    change (if x ≤ 0 then 0 else ff x) = _
    unfold logEnd
    split_ifs with h
    · rfl
    · exact h1 x (not_le.mp h)
  have e2 : ∀ x : WithTop ℝ, ageFF ff x = L.upTo a b (logEndTop x) := fun x => by
    induction x with
    | top => rfl
    | coe x => exact e1 x
  rw [Law.lik, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hl := hD i
  revert hl
  generalize D i = row
  obtain ⟨seen, l, r, n⟩ := row
  intro hl
  simp only [e1, e2]
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl.2.1 hl.2.2.1
    simp only [Row.onLog, Row.logAge, Law.add, Law.seen, Law.chance]
    rw [h2 x hx, log_div (mul_pos ha (L.pos _)).ne' hx.ne']
    unfold Law.dens; ring
  | running x => simp only [Row.onLog, Row.logAge, Law.add, Law.seen, Law.chance, sub_zero]
  | failedBy x => simp only [Row.onLog, Row.logAge, Law.add, Law.seen, Law.chance, sub_zero]
  | failedBetween x y => simp only [Row.onLog, Row.logAge, Law.add, Law.seen, Law.chance, sub_zero]

/-! ## Each family -/

private lemma place {mu sigma x : ℝ} : 1 / sigma * x + -mu / sigma = (x - mu) / sigma := by ring

/-- **Normal, Logistic, Gumbel and GumbelLEV.** SurPyval's log-likelihood is that of the page. -/
theorem lineLik_eq {sigma : ℝ} (hs : 0 < sigma) (mu : ℝ) (D : ι → LineRow) :
    lineLikOf (normalFF mu sigma) (normalDF mu sigma) D = normal.lik D (1 / sigma) (-mu / sigma) ∧
    lineLikOf (logisticFF mu sigma) (logisticDF mu sigma) D = logistic.lik D (1 / sigma) (-mu / sigma) ∧
    lineLikOf (gumbelFF mu sigma) (gumbelDF mu sigma) D = smallest.lik D (1 / sigma) (-mu / sigma) ∧
    lineLikOf (gumbelLevFF mu sigma) (gumbelLevDF mu sigma) D = largest.lik D (1 / sigma) (-mu / sigma) := by
  refine ⟨lineLik_of (fun x => ?_) (fun x => ?_) D, lineLik_of (fun x => ?_) (fun x => ?_) D, lineLik_of (fun x => ?_) (fun x => ?_) D, lineLik_of (fun x => ?_) (fun x => ?_) D⟩ <;>
    rw [place]
  · simp [normalFF, normalChance, normal]
  · simp only [normalDF, normalDens, normal]; field_simp
  · rfl
  · simp only [logisticDF, logistic]; field_simp
  · rfl
  · simp only [gumbelDF, smallest]; rw [sub_eq_add_neg, exp_add]
  · rfl
  · simp only [gumbelLevDF, largest]; rw [neg_add, exp_add]

private lemma power {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) : (x / alpha) ^ beta = exp (beta * log x + -(beta * log alpha)) := by
  rw [rpow_def_of_pos (div_pos hx ha), log_div hx.ne' ha.ne']; congr 1; ring

private lemma power' {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) : beta / alpha * (x / alpha) ^ (beta - 1) = beta * exp (beta * log x + -(beta * log alpha)) / x := by
  rw [rpow_sub_one (div_pos hx ha).ne', power ha hx]; field_simp

/-- **Weibull.** `a` is the shape `beta`, and `b` is `-beta log alpha`. -/
theorem weibull_ageLik {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) {D : ι → Row} (hD : ∀ i, (D i).Legal) :
    ageLik (weibullFF alpha beta) (weibullDF alpha beta) D = smallest.lik (fun i => (D i).onLog) beta (-(beta * log alpha)) - ∑ i, (D i).logAge := by
  refine ageLik_of hb (fun x hx => ?_) (fun x hx => ?_) hD
  · simp only [weibullFF, surv, smallest, power ha hx]
  · simp only [weibullDF, Surpyval.dens, smallest]; rw [power' ha hx, power ha hx]; ring

/-- **LogLogistic**, the same `a` and `b`. -/
theorem loglogistic_ageLik {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) {D : ι → Row} (hD : ∀ i, (D i).Legal) :
    ageLik (loglogisticFF alpha beta) (loglogisticDF alpha beta) D = logistic.lik (fun i => (D i).onLog) beta (-(beta * log alpha)) - ∑ i, (D i).logAge := by
  refine ageLik_of hb (fun x hx => ?_) (fun x hx => ?_) hD
  · simp only [loglogisticFF, llSurv, logistic, power ha hx, exp_neg]
    have := exp_pos (beta * log x + -(beta * log alpha))
    field_simp; ring
  · simp only [loglogisticDF, llDens, logistic]; rw [power' ha hx, power ha hx, exp_neg]
    have := exp_pos (beta * log x + -(beta * log alpha))
    field_simp; ring

/-- **LogNormal.** -/
theorem lognormal_ageLik {mu sigma : ℝ} (hs : 0 < sigma) {D : ι → Row} (hD : ∀ i, (D i).Legal) :
    ageLik (lognormalFF mu sigma) (lognormalDF mu sigma) D = normal.lik (fun i => (D i).onLog) (1 / sigma) (-mu / sigma) - ∑ i, (D i).logAge := by
  refine ageLik_of (by positivity) (fun x hx => ?_) (fun x hx => ?_) hD
  · rw [place]; simp [lognormalFF, normalChance, normal]
  · rw [place]; simp only [lognormalDF, normalDens, normal]; field_simp

/-- The likelihood of `Definitions.lean` is this one. -/
theorem weibull_logLik {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) {D : ι → Row} (hD : ∀ i, (D i).Legal) :
    ∑ i, Row.logLik alpha beta (D i) = ageLik (weibullFF alpha beta) (weibullDF alpha beta) D := by
  have e1 : ∀ x : ℝ, 0 ≤ x → ageFF (weibullFF alpha beta) (x : WithTop ℝ) = 1 - surv alpha beta x := fun x hx => by
    change (if x ≤ 0 then 0 else _) = _
    split_ifs with h
    · rw [le_antisymm h hx, surv_zero hb]; ring
    · rfl
  have e2 : ∀ (x : ℝ) (y : WithTop ℝ), 0 ≤ x → (x : WithTop ℝ) ≤ y → ageFF (weibullFF alpha beta) y - ageFF (weibullFF alpha beta) x = between alpha beta x y := fun x y hx hxy => by
    rw [e1 x hx]
    induction y with
    | top => simp [ageFF, between]
    | coe y => rw [e1 y (hx.trans (WithTop.coe_le_coe.mp hxy))]; simp only [between]; ring
  refine Finset.sum_congr rfl fun i _ => ?_
  have hl := hD i
  revert hl
  generalize D i = row
  obtain ⟨seen, l, r, n⟩ := row
  rintro ⟨-, hl, h⟩
  simp only [Row.logLik, Row.seenChance, Row.windowChance]
  cases seen with
  | failedAt x => rw [e2 l r hl ((WithTop.coe_le_coe.mpr h.1.le).trans h.2)]; rfl
  | running x => dsimp only; rw [e2 l r hl ((WithTop.coe_le_coe.mpr h.1).trans h.2.le), e2 x r (hl.trans h.1) h.2.le]
  | failedBy x => dsimp only; rw [e2 l r hl ((WithTop.coe_le_coe.mpr h.1.le).trans h.2), e2 l x hl (WithTop.coe_le_coe.mpr h.1.le)]
  | failedBetween x y =>
    have h2 := h.2.1.le
    dsimp only
    rw [e2 l r hl ((WithTop.coe_le_coe.mpr (h.1.trans h2)).trans h.2.2), e2 x y (hl.trans h.1) (WithTop.coe_le_coe.mpr h2)]

/-! ## A known hazard ratio -/

/-- With `hr=` SurPyval's chance to live on is `sf ^ hr` and its density `hr * df * sf ^ (hr - 1)`: on the line that is `Law.ratio`. -/
theorem hr_line {L : Law} {ff df : ℝ → ℝ} {a b rho : ℝ} (hr : 0 < rho) (h1 : ∀ x, ff x = L.F (a * x + b)) (h2 : ∀ x, df x = a * L.f (a * x + b)) (D : ι → LineRow) :
    lineLikOf (fun x => 1 - (1 - ff x) ^ rho) (fun x => rho * df x * (1 - ff x) ^ (rho - 1)) D = (L.ratio rho hr).lik D a b := by
  refine lineLik_of (fun x => ?_) (fun x => ?_) D
  · simp only [Law.ratio, h1]
  · simp only [Law.ratio, h1, h2]; ring

/-- And on ages. -/
theorem hr_age {L : Law} {ff df : ℝ → ℝ} {a b rho : ℝ} (hr : 0 < rho) (ha : 0 < a) (h1 : ∀ x, 0 < x → ff x = L.F (a * log x + b))
    (h2 : ∀ x, 0 < x → df x = a * L.f (a * log x + b) / x) {D : ι → Row} (hD : ∀ i, (D i).Legal) :
    ageLik (fun x => 1 - (1 - ff x) ^ rho) (fun x => rho * df x * (1 - ff x) ^ (rho - 1)) D = (L.ratio rho hr).lik (fun i => (D i).onLog) a b - ∑ i, (D i).logAge := by
  refine ageLik_of ha (fun x hx => ?_) (fun x hx => ?_) hD
  · simp only [Law.ratio, h1 x hx]
  · simp only [Law.ratio, h1 x hx, h2 x hx]; ring

/-! ## The data -/

omit [Fintype ι] in
/-- Rows of ages that make sense and say something are data of the page, on the log scale. -/
lemma data_onLog {D : ι → Row} (h1 : ∀ i, (D i).Legal) (h2 : ∀ i, (D i).Says) (h3 : Nonempty ι) : Data fun i => (D i).onLog :=
  ⟨fun i => Row.onLog_legal (h1 i), fun i => (Row.onLog_says (h1 i)).mpr (h2 i), h3⟩

/-- The best answers of SurPyval's parameters, for a Weibull. -/
theorem weibull_best_iff {D : ι → Row} (hD : ∀ i, (D i).Legal) :
    (∃ alpha beta, 0 < alpha ∧ 0 < beta ∧ ∀ a b, 0 < a → 0 < b → ∑ i, Row.logLik a b (D i) ≤ ∑ i, Row.logLik alpha beta (D i)) ↔
      smallest.HasBest fun i => (D i).onLog := by
  have e : ∀ a b, 0 < a → 0 < b → ∑ i, Row.logLik a b (D i) = smallest.lik (fun i => (D i).onLog) b (-(b * log a)) - ∑ i, (D i).logAge :=
    fun a b ha hb => (weibull_logLik ha hb hD).trans (weibull_ageLik ha hb hD)
  constructor
  · rintro ⟨alpha, beta, ha, hb, h⟩
    refine ⟨beta, -(beta * log alpha), hb, fun a' b' ha' => ?_⟩
    have := h (exp (-b' / a')) a' (exp_pos _) ha'
    rw [e _ _ (exp_pos _) ha', e _ _ ha hb, log_exp] at this
    have e2 : -(a' * (-b' / a')) = b' := by field_simp
    rw [e2] at this; linarith
  · rintro ⟨a, b, ha, h⟩
    refine ⟨exp (-b / a), a, exp_pos _, ha, fun a' b' ha' hb' => ?_⟩
    rw [e _ _ ha' hb', e _ _ (exp_pos _) ha, log_exp]
    have e2 : -(a * (-b / a)) = b := by field_simp
    rw [e2]; linarith [h b' (-(b' * log a')) hb']

end Surpyval.TruncatedPackage

#print axioms Surpyval.TruncatedPackage.lineLik_eq
#print axioms Surpyval.TruncatedPackage.weibull_ageLik
#print axioms Surpyval.TruncatedPackage.loglogistic_ageLik
#print axioms Surpyval.TruncatedPackage.lognormal_ageLik
#print axioms Surpyval.TruncatedPackage.weibull_logLik
#print axioms Surpyval.TruncatedPackage.hr_line
#print axioms Surpyval.TruncatedPackage.hr_age
#print axioms Surpyval.TruncatedPackage.weibull_best_iff
