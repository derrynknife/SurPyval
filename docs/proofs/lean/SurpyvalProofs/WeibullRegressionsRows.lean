import SurpyvalProofs.WeibullRegressionsUnits
import SurpyvalProofs.ExistencePH
import SurpyvalProofs.LogisticSolved

/-!
# The Weibull regression without a search: the likelihood of the rows

Theorems 1, 2 and 3 of `docs/proofs/weibull_direct_regressions.rst`, of the log-likelihood of `WeibullPH` (`phLogLik` of `Covariates.lean`)
and of `WeibullAFT` (`aftLogLik`, here). No unit has a window (`Row.NoWindow`).

The unknowns are `θ = (b, a, g)`: the shape, `-b log alpha`, and the coefficients of `WeibullPH`, or `b` times those of `WeibullAFT`. The log of the
cumulative hazard at the age `x` is `b log x + a + g'z`, which is `LS.odds θ (log x) z`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.WeibullRegressions

variable {p : ℕ}

/-! ## The two models and the line -/

/-- The log-likelihood of `WeibullAFT`: the age `x` of a unit with the covariates `z` counts as `x e^(gamma'z)`, so its scale is
`alpha e^(-gamma'z)`. -/
noncomputable def aftLogLik (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : ℝ :=
  (rows.map fun r => r.row.logLik (alpha * exp (-(gamma ⬝ᵥ r.z))) beta).sum

/-- A best answer of `WeibullAFT`. -/
def IsAFTBest (rows : List (PHRow p)) (alpha beta : ℝ) (gamma : Fin p → ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ a b g, 0 < a → 0 < b → aftLogLik rows a b g ≤ aftLogLik rows alpha beta gamma

/-- The chance to live longer than `x` is that of `WeibullAFT`. -/
lemma surv_aft {alpha beta x : ℝ} {gamma z : Fin p → ℝ} : surv (alpha * exp (-(gamma ⬝ᵥ z))) beta x = exp (-(x * exp (gamma ⬝ᵥ z) / alpha) ^ beta) := by
  have : x / (alpha * exp (-(gamma ⬝ᵥ z))) = x * exp (gamma ⬝ᵥ z) / alpha := by rw [exp_neg]; field_simp
  rw [surv, this]

/-- The two models have one likelihood. -/
lemma aft_eq_ph (rows : List (PHRow p)) {beta : ℝ} (hb : 0 < beta) (alpha : ℝ) (gamma : Fin p → ℝ) :
    aftLogLik rows alpha beta gamma = phLogLik rows alpha beta (beta • gamma) := by
  unfold aftLogLik phLogLik phScale
  have : ∀ z : Fin p → ℝ, -(beta • gamma ⬝ᵥ z) / beta = -(gamma ⬝ᵥ z) := fun z => by rw [smul_dotProduct, smul_eq_mul]; field_simp
  simp only [this]

/-- `(b, a, g)`. -/
noncomputable def toLine (alpha beta : ℝ) (g : Fin p → ℝ) : Fin (p + 2) → ℝ := vecCons beta (vecCons (-(beta * log alpha)) g)

/-- The scale at `θ`; the shape is `θ 0`. -/
noncomputable def scaleOf (θ : Fin (p + 2) → ℝ) : ℝ := exp (-θ 1 / θ 0)

/-- The coefficients of `WeibullPH` at `θ`. -/
def coefs (θ : Fin (p + 2) → ℝ) : Fin p → ℝ := fun j => θ j.succ.succ

/-- `F` of the page with all that it leaves out: minus the log-likelihood at `θ`. -/
noncomputable def minusLogLik (rows : List (PHRow p)) (θ : Fin (p + 2) → ℝ) : ℝ := -phLogLik rows (scaleOf θ) (θ 0) (coefs θ)

lemma toLine_of {θ : Fin (p + 2) → ℝ} (h : 0 < θ 0) : toLine (scaleOf θ) (θ 0) (coefs θ) = θ := by
  funext i
  refine Fin.cases ?_ (fun i => Fin.cases ?_ (fun i => ?_) i) i
  · simp [toLine]
  · simp only [toLine, scaleOf, log_exp, cons_val_succ, cons_val_zero]
    have := h.ne'
    rw [show (Fin.succ 0 : Fin (p + 2)) = 1 from rfl]; field_simp
  · simp [toLine, coefs]

lemma of_toLine {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (g : Fin p → ℝ) :
    scaleOf (toLine alpha beta g) = alpha ∧ toLine alpha beta g 0 = beta ∧ coefs (toLine alpha beta g) = g := by
  refine ⟨?_, rfl, rfl⟩
  have e0 : toLine alpha beta g 0 = beta := rfl
  have e1 : toLine alpha beta g 1 = -(beta * log alpha) := rfl
  rw [scaleOf, e0, e1, neg_neg, mul_div_cancel_left₀ _ hb.ne', exp_log ha]

/-! ## What the rows are -/

open Classical in
/-- The kind of a unit. A range that starts at the age 0 is a unit that had failed by its end; a unit still running at 0 says nothing. -/
noncomputable def kindOf : Seen → Kind
  | .failedAt _ => .exact
  | .running x => if x = 0 then .none else .running
  | .failedBy _ => .failedBy
  | .failedBetween x y => if x = 0 then .failedBy else .gap (log y - log x)

open Classical in
/-- Its age, the first of two. -/
noncomputable def ageOf : Seen → ℝ
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween x y => if x = 0 then y else x

/-- The part of minus the log-likelihood that does not hang on `θ`: `n log x` of a failure at the age `x`. -/
noncomputable def apart (r : PHRow p) : ℝ :=
  match r.row.seen with
  | .failedAt x => r.row.n * log x
  | _ => 0

/-- The rows as units of `WeibullRegressionsUnits.lean`. -/
noncomputable def unitsOf (rows : List (PHRow p)) : Units (Fin (p + 2)) (Fin rows.length) where
  n i := rows[i].row.n
  r i := LS.oddsVec (log (ageOf rows[i].row.seen)) rows[i].z
  k i := kindOf rows[i].row.seen
  v := Pi.single 0 1

lemma v_dot (rows : List (PHRow p)) (θ : Fin (p + 2) → ℝ) : (unitsOf rows).v ⬝ᵥ θ = θ 0 := by simp [unitsOf]

lemma mem_dom {rows : List (PHRow p)} {θ : Fin (p + 2) → ℝ} : θ ∈ (unitsOf rows).bowl.Dom ↔ 0 < θ 0 := by
  show 0 < (unitsOf rows).v ⬝ᵥ θ ↔ _
  rw [v_dot]

lemma age_pos {row : Row} (h : row.Legal) (hk : kindOf row.seen ≠ .none) : 0 < ageOf row.seen := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, hl, h⟩ := h
  cases seen with
  | failedAt x => exact lt_of_le_of_lt hl h.1
  | running x =>
    have h0 : 0 ≤ x := le_trans hl h.1
    refine lt_of_le_of_ne h0 fun e => hk ?_
    have : x = 0 := e.symm
    simp [kindOf, this]
  | failedBy x => exact lt_of_le_of_lt hl h.1
  | failedBetween x y =>
    have h0 : 0 ≤ x := le_trans hl h.1
    by_cases hx : x = 0
    · have : 0 < y := lt_of_le_of_lt h0 h.2.1
      simpa [ageOf, hx] using this
    · simpa [ageOf, hx] using lt_of_le_of_ne h0 (Ne.symm hx)

lemma unitsOf_legal {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) : (unitsOf rows).Legal where
  n_pos i := (h _ (List.getElem_mem i.2)).1
  legal i := by
    obtain ⟨-, hl, hs⟩ := h _ (List.getElem_mem i.2)
    show (kindOf rows[i].row.seen).Legal
    revert hs
    show (match rows[i].row.seen with
    | .failedAt x => rows[i].row.l < x ∧ (x : WithTop ℝ) ≤ rows[i].row.r
    | .running x => rows[i].row.l ≤ x ∧ (x : WithTop ℝ) < rows[i].row.r
    | .failedBy x => rows[i].row.l < x ∧ (x : WithTop ℝ) ≤ rows[i].row.r
    | .failedBetween a b => rows[i].row.l ≤ a ∧ a < b ∧ (b : WithTop ℝ) ≤ rows[i].row.r) → _
    cases rows[i].row.seen with
    | failedAt x => exact fun _ => trivial
    | running x => intro _; simp only [kindOf]; split_ifs <;> trivial
    | failedBy x => exact fun _ => trivial
    | failedBetween x y =>
      intro hs
      simp only [kindOf]; split_ifs with hx
      · trivial
      · have h0 : 0 < x := lt_of_le_of_ne (le_trans hl hs.1) (Ne.symm hx)
        exact sub_pos.2 (log_lt_log h0 hs.2.1)

/-- The cumulative hazard is `e^η`. -/
lemma hazard_eq {alpha beta x : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hx : 0 < x) (g z : Fin p → ℝ) :
    (x / phScale alpha beta g z) ^ beta = exp (LS.odds (toLine alpha beta g) (log x) z) := by
  have h1 : 0 < phScale alpha beta g z := phScale_pos ha
  rw [rpow_def_of_pos (div_pos hx h1), log_div hx.ne' h1.ne', phScale, log_mul ha.ne' (exp_pos _).ne', log_exp]
  congr 1
  have : (fun j : Fin p => toLine alpha beta g j.succ.succ) = g := rfl
  rw [LS.odds, this, show toLine alpha beta g 0 = beta from rfl, show toLine alpha beta g 1 = -(beta * log alpha) from rfl]
  field_simp; ring

/-- Minus what a row adds to the log-likelihood is what `Kind.val` says, and `apart`. -/
lemma row_logLik {r : PHRow p} (h : r.row.Legal) (hw : r.row.NoWindow) {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (g : Fin p → ℝ) :
    -r.row.logLik (phScale alpha beta g r.z) beta =
      r.row.n * (kindOf r.row.seen).val (LS.odds (toLine alpha beta g) (log (ageOf r.row.seen)) r.z) beta + apart r := by
  have hS := fun (x : ℝ) (hx : 0 < x) => hazard_eq ha hb hx g r.z
  have pos : 0 < phScale alpha beta g r.z := phScale_pos ha
  obtain ⟨⟨seen, l, e, n⟩, z⟩ := r
  obtain ⟨rfl, rfl⟩ : l = 0 ∧ e = ⊤ := hw
  obtain ⟨-, -, h⟩ := h
  simp only at hS pos
  set A := phScale alpha beta g z
  have win : Row.windowChance A beta ⟨seen, 0, ⊤, n⟩ = 1 := window_from_zero hb
  rw [Row.logLik, win, log_one, sub_zero]
  have by_age : ∀ x : ℝ, 0 < x → log (between A beta 0 (x : WithTop ℝ)) = -q (LS.odds (toLine alpha beta g) (log x) z) := fun x hx => by
    rw [between_eq_ff, surv_zero hb, sub_self, sub_zero, surv, hS x hx, q, neg_neg]
  cases seen with
  | failedAt x =>
    have hx : 0 < x := h.1
    simp only [Row.seenChance, kindOf, ageOf, apart, Kind.val]
    have e : dens A beta x = beta / x * (x / A) ^ beta * exp (-(x / A) ^ beta) := by
      rw [dens, rpow_sub_one (div_pos hx pos).ne']; field_simp
    rw [e, hS x hx, log_mul (by positivity) (exp_pos _).ne', log_mul (by positivity) (exp_pos _).ne', log_div hb.ne' hx.ne', log_exp, log_exp]
    ring
  | running x =>
    have hx : 0 ≤ x := h.1
    simp only [Row.seenChance, kindOf, ageOf, apart]
    split_ifs with h0
    · rw [h0, window_from_zero hb]; simp [Kind.val]
    · have hx : 0 < x := lt_of_le_of_ne hx (Ne.symm h0)
      simp only [between, surv, Kind.val]
      rw [hS x hx, log_exp]; ring
  | failedBy x =>
    have hx : 0 < x := h.1
    simp only [Row.seenChance, kindOf, ageOf, apart, Kind.val]
    rw [by_age x hx]; ring
  | failedBetween x y =>
    have hx : 0 ≤ x := h.1
    have hxy : x < y := h.2.1
    have hy : 0 < y := lt_of_le_of_lt hx hxy
    simp only [Row.seenChance, kindOf, ageOf, apart]
    split_ifs with h0
    · rw [h0, by_age y hy]; simp only [Kind.val]; ring
    · have hx : 0 < x := lt_of_le_of_ne hx (Ne.symm h0)
      simp only [Kind.val]
      set η := LS.odds (toLine alpha beta g) (log x) z with hη
      have e2 : LS.odds (toLine alpha beta g) (log y) z = η + (log y - log x) * beta := by
        rw [hη, LS.odds, LS.odds, show toLine alpha beta g 0 = beta from rfl]; ring
      have hτ : 0 < log y - log x := sub_pos.2 (log_lt_log hx hxy)
      have g0 := gapGrown_pos hτ hb
      have ew : exp (gapLog (log y - log x) η beta) = exp (η + (log y - log x) * beta) - exp η := by
        rw [gapLog, exp_add, exp_log g0, exp_add]; ring
      have e3 : between A beta x (y : WithTop ℝ) = exp (-exp η) * (1 - exp (-exp (gapLog (log y - log x) η beta))) := by
        simp only [between, surv]
        rw [hS x hx, hS y hy, e2, ← hη, ew, mul_sub, mul_one, ← exp_add]; congr 2; ring
      rw [e3, log_mul (exp_pos _).ne' (seen_pos _).ne', log_exp, q]; ring

/-- Minus the log-likelihood is `F` of `unitsOf`, and a number that does not hang on the unknowns. -/
theorem minusLogLik_eq {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) {θ : Fin (p + 2) → ℝ} (hθ : 0 < θ 0) :
    minusLogLik rows θ = (unitsOf rows).bowl.G θ + (rows.map apart).sum := by
  have e : ∀ r ∈ rows, -r.row.logLik (phScale (scaleOf θ) (θ 0) (coefs θ) r.z) (θ 0) =
      r.row.n * (kindOf r.row.seen).val (LS.odds θ (log (ageOf r.row.seen)) r.z) (θ 0) + apart r := fun r hr => by
    have := row_logLik (h r hr) (hw r hr) (exp_pos (-θ 1 / θ 0)) hθ (coefs θ)
    rw [show toLine (exp (-θ 1 / θ 0)) (θ 0) (coefs θ) = θ from toLine_of hθ] at this
    exact this
  have a : minusLogLik rows θ = (rows.map fun r => r.row.n * (kindOf r.row.seen).val (LS.odds θ (log (ageOf r.row.seen)) r.z) (θ 0) + apart r).sum := by
    rw [minusLogLik, phLogLik, ← List.map_congr_left e]
    clear e h hw
    induction rows with
    | nil => simp
    | cons r l ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; ring
  rw [a, List.sum_map_add]
  congr 1
  rw [← Fin.sum_univ_fun_getElem]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Units.at]
  rw [v_dot]
  show _ = rows[i].row.n * (kindOf rows[i].row.seen).val (LS.oddsVec (log (ageOf rows[i].row.seen)) rows[i].z ⬝ᵥ θ) (θ 0)
  rw [LS.oddsVec_dot]; rfl

/-! ## Best answers and lowest points -/

lemma ph_le_iff {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) {θ θ' : Fin (p + 2) → ℝ} (h0 : 0 < θ 0) (h1 : 0 < θ' 0) :
    (unitsOf rows).bowl.G θ - (unitsOf rows).bowl.G θ' = phLogLik rows (scaleOf θ') (θ' 0) (coefs θ') - phLogLik rows (scaleOf θ) (θ 0) (coefs θ) := by
  have a := minusLogLik_eq h hw h0
  have b := minusLogLik_eq h hw h1
  unfold minusLogLik at a b; linarith

/-- A lowest point of `F` is a best `WeibullPH`. -/
lemma lowest_iff {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) {θ : Fin (p + 2) → ℝ} (h0 : 0 < θ 0) :
    (unitsOf rows).bowl.Lowest θ ↔ IsPHBest rows (scaleOf θ) (θ 0) (coefs θ) := by
  constructor
  · rintro ⟨-, hl⟩
    refine ⟨exp_pos _, h0, fun a b g ha hb => ?_⟩
    have hp : 0 < toLine a b g 0 := hb
    have := hl _ (mem_dom.2 hp)
    have k := ph_le_iff h hw h0 hp
    obtain ⟨e1, e2, e3⟩ := of_toLine ha hb g
    rw [e1, e2, e3] at k; linarith
  · rintro ⟨-, -, hl⟩
    refine ⟨mem_dom.2 h0, fun θ' h' => ?_⟩
    have h1 := mem_dom.1 h'
    have := hl _ _ (coefs θ') (exp_pos (-θ' 1 / θ' 0)) h1
    have k := ph_le_iff h hw h0 h1
    unfold scaleOf at k; unfold scaleOf at this; linarith

lemma lowest_toLine {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) {a b : ℝ} {g : Fin p → ℝ} (hb : IsPHBest rows a b g) :
    (unitsOf rows).bowl.Lowest (toLine a b g) := by
  refine (lowest_iff h hw (show 0 < toLine a b g 0 from hb.2.1)).2 ?_
  obtain ⟨e1, e2, e3⟩ := of_toLine hb.1 hb.2.1 g
  rw [e1, e2, e3]; exact hb

/-- A best `WeibullAFT` is a best `WeibullPH` with `b` times the coefficients. -/
lemma aftBest_iff {rows : List (PHRow p)} {a b : ℝ} {g : Fin p → ℝ} (hb : 0 < b) : IsAFTBest rows a b g ↔ IsPHBest rows a b (b • g) := by
  constructor
  · rintro ⟨h1, h2, h3⟩
    refine ⟨h1, h2, fun a' b' g' ha' hb' => ?_⟩
    have := h3 a' b' (b'⁻¹ • g') ha' hb'
    rwa [aft_eq_ph rows hb', aft_eq_ph rows hb, smul_smul, mul_inv_cancel₀ hb'.ne', one_smul] at this
  · rintro ⟨h1, h2, h3⟩
    refine ⟨h1, h2, fun a' b' g' ha' hb' => ?_⟩
    rw [aft_eq_ph rows hb', aft_eq_ph rows hb]; exact h3 _ _ _ ha' hb'

/-! ## Theorem 1 -/

/-- The rows *determine the unknowns*: no direction but 0 leaves the log hazard alone at every age above 0 that a row speaks of, both of them
for a unit that failed between two. -/
def RowsDetermine (rows : List (PHRow p)) : Prop :=
  ∀ h : Fin (p + 2) → ℝ, (∀ r ∈ rows, ∀ e, r.row.HasEnd e → LS.odds h (log e) r.z = 0) → h = 0

/-- What the ends of a row say of a direction. -/
lemma ends_iff {r : PHRow p} (hl : r.row.Legal) (h : Fin (p + 2) → ℝ) :
    (∀ e, r.row.HasEnd e → LS.odds h (log e) r.z = 0) ↔
      (kindOf r.row.seen ≠ .none → LS.odds h (log (ageOf r.row.seen)) r.z = 0) ∧ (∀ τ, kindOf r.row.seen = .gap τ → h 0 = 0) := by
  obtain ⟨⟨seen, l, u, n⟩, z⟩ := r
  obtain ⟨-, l0, hl⟩ := hl
  have l0 : 0 ≤ l := l0
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt l0 hl.1
    simp only [Row.HasEnd, kindOf, ageOf]
    constructor
    · intro k; exact ⟨fun _ => k x ⟨hx, rfl⟩, fun τ e => by simp at e⟩
    · rintro ⟨k, -⟩ e ⟨-, rfl⟩; exact k (by simp)
  | running x =>
    have hx : 0 ≤ x := le_trans l0 hl.1
    simp only [Row.HasEnd, kindOf, ageOf]
    by_cases h0 : x = 0
    · simp only [h0, ite_true]
      constructor
      · intro _; exact ⟨fun k => absurd rfl k, fun τ e => by simp at e⟩
      · rintro - e ⟨he, rfl⟩; exact absurd he (lt_irrefl _)
    · simp only [h0, ite_false]
      constructor
      · intro k; exact ⟨fun _ => k x ⟨lt_of_le_of_ne hx (Ne.symm h0), rfl⟩, fun τ e => by simp at e⟩
      · rintro ⟨k, -⟩ e ⟨-, rfl⟩; exact k (by simp)
  | failedBy x =>
    have hx : 0 < x := lt_of_le_of_lt l0 hl.1
    simp only [Row.HasEnd, kindOf, ageOf]
    constructor
    · intro k; exact ⟨fun _ => k x ⟨hx, rfl⟩, fun τ e => by simp at e⟩
    · rintro ⟨k, -⟩ e ⟨-, rfl⟩; exact k (by simp)
  | failedBetween x y =>
    have hx : 0 ≤ x := le_trans l0 hl.1
    have hxy : x < y := hl.2.1
    have hy : 0 < y := lt_of_le_of_lt hx hxy
    simp only [Row.HasEnd, kindOf, ageOf]
    by_cases h0 : x = 0
    · simp only [h0, ite_true]
      constructor
      · intro k; exact ⟨fun _ => k y ⟨hy, Or.inr rfl⟩, fun τ e => by simp at e⟩
      · rintro ⟨k, -⟩ e ⟨he, e0 | e1⟩
        · rw [e0] at he; exact absurd he (lt_irrefl _)
        · rw [e1]; exact k (by simp)
    · have hx : 0 < x := lt_of_le_of_ne hx (Ne.symm h0)
      have hτ : 0 < log y - log x := sub_pos.2 (log_lt_log hx hxy)
      simp only [h0, ite_false]
      constructor
      · intro k
        have k1 := k x ⟨hx, Or.inl rfl⟩
        have k2 := k y ⟨hy, Or.inr rfl⟩
        refine ⟨fun _ => k1, fun τ _ => ?_⟩
        rw [LS.odds] at k1 k2
        have : h 0 * (log y - log x) = 0 := by linarith
        exact (mul_eq_zero.1 this).resolve_right hτ.ne'
      · rintro ⟨k1, k2⟩ e ⟨-, e0 | e1⟩
        · rw [e0]; exact k1 (by simp)
        · have a := k1 (by simp)
          have b := k2 _ rfl
          rw [e1]; rw [LS.odds, b] at a ⊢; linarith

lemma determined_of {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hd : RowsDetermine rows) : (unitsOf rows).Determined := by
  refine fun d hh => hd d fun r hr => (ends_iff (h r hr) d).2 ?_
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hr
  obtain ⟨a, b⟩ := hh ⟨i, hi⟩
  refine ⟨fun k => ?_, fun τ hτ => ?_⟩
  · have := a k
    rwa [show (unitsOf rows).r ⟨i, hi⟩ = LS.oddsVec (log (ageOf rows[i].row.seen)) rows[i].z from rfl, LS.oddsVec_dot] at this
  · have := b (by show (kindOf rows[i].row.seen).HoldsShape; rw [hτ]; trivial)
    rwa [v_dot] at this

lemma dom_eq (rows : List (PHRow p)) : (unitsOf rows).bowl.Dom = {θ : Fin (p + 2) → ℝ | 0 < θ 0} := by ext θ; exact mem_dom

/-- **Theorem 1** of weibull_direct_regressions.rst. In the shape, `-b log alpha` and the coefficients minus the log-likelihood is convex. If the
rows determine the unknowns it is strictly convex, and there is one best `WeibullPH` and one best `WeibullAFT` at most. If they do not there is none, or
there are infinitely many. -/
theorem weibull_regression_convex {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) :
    ConvexOn ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} (minusLogLik rows) ∧
    (RowsDetermine rows → StrictConvexOn ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} (minusLogLik rows) ∧
      (∀ a b g a' b' g', IsPHBest rows a b g → IsPHBest rows a' b' g' → a = a' ∧ b = b' ∧ g = g') ∧
      ∀ a b g a' b' g', IsAFTBest rows a b g → IsAFTBest rows a' b' g' → a = a' ∧ b = b' ∧ g = g') ∧
    (¬RowsDetermine rows → (¬∃ a b g, IsPHBest rows a b g) ∨ {q : ℝ × ℝ × (Fin p → ℝ) | IsPHBest rows q.1 q.2.1 q.2.2}.Infinite) := by
  classical
  have hU := unitsOf_legal h
  have eq : Set.EqOn (fun θ => (unitsOf rows).bowl.G θ + (rows.map apart).sum) (minusLogLik rows) {θ : Fin (p + 2) → ℝ | 0 < θ 0} := fun θ hθ => (minusLogLik_eq h hw hθ).symm
  refine ⟨?_, fun hd => ?_, fun hd => ?_⟩
  · have := (unitsOf rows).convexOn hU
    rw [dom_eq] at this
    exact (this.add_const _).congr eq
  · have good := (unitsOf rows).good hU (determined_of h hd)
    have s := good.strictConvexOn
    rw [dom_eq] at s
    have one : ∀ a b g a' b' g', IsPHBest rows a b g → IsPHBest rows a' b' g' → a = a' ∧ b = b' ∧ g = g' := fun a b g a' b' g' h1 h2 => by
      have e := good.lowest_unique (lowest_toLine h hw h1) (lowest_toLine h hw h2)
      obtain ⟨e1, e2, e3⟩ := of_toLine h1.1 h1.2.1 g
      obtain ⟨f1, f2, f3⟩ := of_toLine h2.1 h2.2.1 g'
      rw [e] at e1 e2 e3
      exact ⟨e1.symm.trans f1, e2.symm.trans f2, e3.symm.trans f3⟩
    refine ⟨(s.add_const _).congr eq, one, fun a b g a' b' g' h1 h2 => ?_⟩
    obtain ⟨e1, e2, e3⟩ := one _ _ _ _ _ _ ((aftBest_iff h1.2.1).1 h1) ((aftBest_iff h2.2.1).1 h2)
    refine ⟨e1, e2, ?_⟩
    rw [← e2] at e3
    have := congrArg (fun x => b⁻¹ • x) e3
    simpa only [smul_smul, inv_mul_cancel₀ h1.2.1.ne', one_smul] using this
  · -- a direction along which all is level but `-log b`
    unfold RowsDetermine at hd
    push Not at hd
    obtain ⟨d, hdr, hne⟩ := hd
    refine or_iff_not_imp_left.2 fun hex => ?_
    obtain ⟨a, b, g, hbest⟩ := not_not.1 hex
    set θ := toLine a b g with hθ
    have b0 : 0 < θ 0 := hbest.2.1
    have low := lowest_toLine h hw hbest
    -- what is left of a move
    have move : ∀ t : ℝ, 0 < θ 0 + t * d 0 → (unitsOf rows).bowl.G (θ + t • d) - (unitsOf rows).bowl.G θ =
        ∑ i, (if (unitsOf rows).k i = .exact then (unitsOf rows).n i * (log (θ 0) - log (θ 0 + t * d 0)) else 0) := fun t ht => by
      show ∑ i, (unitsOf rows).at Kind.val (θ + t • d) i - ∑ i, (unitsOf rows).at Kind.val θ i = _
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hr := List.getElem_mem i.2
      obtain ⟨k1, k2⟩ := (ends_iff (h _ hr) d).1 (hdr _ hr)
      have r0 : (unitsOf rows).k i ≠ .none → (unitsOf rows).r i ⬝ᵥ d = 0 := fun k => by
        rw [show (unitsOf rows).r i = LS.oddsVec (log (ageOf rows[i].row.seen)) rows[i].z from rfl, LS.oddsVec_dot]; exact k1 k
      have g0 : ∀ τ, (unitsOf rows).k i = .gap τ → d 0 = 0 := k2
      rw [Units.at, Units.at, Bowl.dot_line, v_dot, v_dot]
      have e0 : (θ + t • d) 0 = θ 0 + t * d 0 := rfl
      rw [e0]
      cases hk : (unitsOf rows).k i with
      | none => simp [Kind.val]
      | exact => rw [r0 (by rw [hk]; simp)]; simp [Kind.val]; ring
      | running => rw [r0 (by rw [hk]; simp)]; simp [Kind.val]
      | failedBy => rw [r0 (by rw [hk]; simp)]; simp [Kind.val]
      | gap τ => rw [r0 (by rw [hk]; simp), g0 τ hk]; simp
    by_cases hc : (∃ i, (unitsOf rows).k i = .exact) ∧ d 0 ≠ 0
    · -- it goes down along `d` or `-d`
      obtain ⟨⟨i, hi⟩, d0⟩ := hc
      exfalso
      have ht : θ 0 + (d 0)⁻¹ * d 0 = θ 0 + 1 := by rw [inv_mul_cancel₀ d0]
      have m := move (d 0)⁻¹ (by rw [ht]; linarith)
      rw [ht] at m
      have lg : log (θ 0) - log (θ 0 + 1) < 0 := sub_neg.2 (log_lt_log b0 (by linarith))
      have neg : ∑ i, (if (unitsOf rows).k i = .exact then (unitsOf rows).n i * (log (θ 0) - log (θ 0 + 1)) else 0) < 0 := by
        refine Finset.sum_neg' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
        · split_ifs
          · exact (mul_neg_of_pos_of_neg (hU.n_pos j) lg).le
          · exact le_rfl
        · rw [ite_eq_left hi]; exact mul_neg_of_pos_of_neg (hU.n_pos i) lg
      have := low.2 (θ + (d 0)⁻¹ • d) (mem_dom.2 (by show 0 < θ 0 + (d 0)⁻¹ * d 0; rw [ht]; linarith))
      linarith
    · -- it is level along `d`
      have level : ∀ t : ℝ, 0 < θ 0 + t * d 0 → (unitsOf rows).bowl.Lowest (θ + t • d) := fun t ht => by
        have m := move t ht
        rw [Finset.sum_eq_zero fun i _ => ?_] at m
        · exact ⟨mem_dom.2 ht, fun y hy => by have := low.2 y hy; linarith⟩
        · split_ifs with hk
          · have : d 0 = 0 := by by_contra h'; exact hc ⟨⟨i, hk⟩, h'⟩
            rw [this]; simp
          · rfl
      -- a step for each number
      let s : ℕ → ℝ := fun n => θ 0 / (2 * (|d 0| + 1)) / (n + 1)
      have s0 : ∀ n, 0 < s n := fun n => by positivity
      have ok : ∀ n, 0 < θ 0 + s n * d 0 := fun n => by
        have a1 : s n ≤ θ 0 / (2 * (|d 0| + 1)) := div_le_self (by positivity) (by linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)])
        have a2 : s n * (|d 0| + 1) ≤ θ 0 / 2 := by
          calc _ ≤ θ 0 / (2 * (|d 0| + 1)) * (|d 0| + 1) := mul_le_mul_of_nonneg_right a1 (by positivity)
            _ = _ := by field_simp
        nlinarith [neg_abs_le (d 0), s0 n]
      have inj : Function.Injective s := fun n k e => by
        have c : 0 < θ 0 / (2 * (|d 0| + 1)) := by positivity
        have : (n : ℝ) + 1 = k + 1 := by
          have := congrArg (fun x => θ 0 / (2 * (|d 0| + 1)) / x) e
          simpa only [s, div_div_cancel₀ c.ne'] using this
        exact_mod_cast add_right_cancel this
      refine Set.infinite_of_injective_forall_mem (f := fun n : ℕ => (scaleOf (θ + s n • d), (θ + s n • d) 0, coefs (θ + s n • d))) (fun n k e => ?_) fun n => ?_
      · simp only [Prod.mk.injEq] at e
        have e' : θ + s n • d = θ + s k • d := by
          rw [← toLine_of (show 0 < (θ + s n • d) 0 from ok n), ← toLine_of (show 0 < (θ + s k • d) 0 from ok k), e.1, e.2.1, e.2.2]
        have : (s n - s k) • d = 0 := by rw [sub_smul]; exact sub_eq_zero.2 (add_left_cancel e')
        exact inj (sub_eq_zero.1 ((smul_eq_zero.1 this).resolve_right hne))
      · exact (lowest_iff h hw (show 0 < (θ + s n • d) 0 from ok n)).1 (level _ (ok n))

/-- **Theorem 1**, its last part for `WeibullAFT`: if the rows do not determine the unknowns there is no best answer, or there are infinitely many. -/
theorem weibull_aft_none_or_many {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) (hd : ¬RowsDetermine rows) :
    (¬∃ a b g, IsAFTBest rows a b g) ∨ {q : ℝ × ℝ × (Fin p → ℝ) | IsAFTBest rows q.1 q.2.1 q.2.2}.Infinite := by
  have back : ∀ {a b : ℝ} {g : Fin p → ℝ}, IsPHBest rows a b g → IsAFTBest rows a b (b⁻¹ • g) := fun {a b g} hb =>
    (aftBest_iff hb.2.1).2 (by rw [smul_smul, mul_inv_cancel₀ hb.2.1.ne', one_smul]; exact hb)
  rcases (weibull_regression_convex h hw).2.2 hd with hn | hi
  · exact Or.inl fun ⟨a, b, g, hb⟩ => hn ⟨a, b, b • g, (aftBest_iff hb.2.1).1 hb⟩
  · refine Or.inr ((hi.image (f := fun q : ℝ × ℝ × (Fin p → ℝ) => (q.1, q.2.1, q.2.1⁻¹ • q.2.2)) ?_).mono ?_)
    · rintro ⟨a, b, g⟩ hq ⟨a', b', g'⟩ - e
      simp only [Prod.mk.injEq] at e
      obtain ⟨e1, e2, e3⟩ := e
      subst e1; subst e2
      have b0 : b ≠ 0 := (show IsPHBest rows a b g from hq).2.1.ne'
      have := congrArg (fun x => b • x) e3
      simp only [smul_smul, mul_inv_cancel₀ b0, one_smul] at this
      rw [this]
    · rintro _ ⟨⟨a, b, g⟩, hq, rfl⟩; exact back hq

/-! ## Theorem 2 -/

/-- One step of the fit on the unknowns `(b, a, g)`. -/
noncomputable def fitStep (rows : List (PHRow p)) : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ := (unitsOf rows).bowl.newton

/-- The slope and the second slopes that the steps are made of are those of minus the log-likelihood. -/
theorem weibull_regression_steps_slopes {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) {θ : Fin (p + 2) → ℝ} (hθ : 0 < θ 0) :
    HasFDerivAt (minusLogLik rows) (LinearMap.toContinuousLinearMap (dotProductBilin ℝ ℝ ((unitsOf rows).bowl.grad θ))) θ ∧
      HasFDerivAt (unitsOf rows).bowl.grad (LinearMap.toContinuousLinearMap ((unitsOf rows).bowl.hess θ).mulVecLin) θ := by
  have hU := unitsOf_legal h
  refine ⟨?_, (unitsOf rows).dg hU (mem_dom.2 hθ)⟩
  have a := ((unitsOf rows).dG hU (mem_dom.2 hθ)).add_const (rows.map apart).sum
  refine a.congr_of_eventuallyEq ?_
  filter_upwards [(unitsOf rows).bowl.isOpen_dom.mem_nhds (mem_dom.2 hθ)] with x hx using minusLogLik_eq h hw (mem_dom.1 hx)

/-- **Theorem 2** of weibull_direct_regressions.rst. Let the rows determine the unknowns, let there be a best `WeibullPH`, and let some unit have
failed at a known age or between two (the first above 0). Then from any start with a shape above 0 the steps go to it. From some step on the whole
step is taken, and each distance to it is at most a constant times the square of the one before. -/
theorem weibull_regression_newton {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) (hd : RowsDetermine rows)
    (hf : ∃ r ∈ rows, (∃ x, r.row.seen = .failedAt x) ∨ ∃ x y, r.row.seen = .failedBetween x y ∧ 0 < x) {a b : ℝ} {g : Fin p → ℝ}
    (hbest : IsPHBest rows a b g) {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) :
    Tendsto (fun i => (fitStep rows)^[i] θ0) atTop (𝓝 (toLine a b g)) ∧
      ∃ C, ∀ᶠ i in atTop, (unitsOf rows).bowl.taken ((fitStep rows)^[i] θ0) = 1 ∧
        ‖(fitStep rows)^[i + 1] θ0 - toLine a b g‖ ≤ C * ‖(fitStep rows)^[i] θ0 - toLine a b g‖ ^ 2 := by
  have hU := unitsOf_legal h
  have good := (unitsOf rows).good hU (determined_of h hd)
  have low := lowest_toLine h hw hbest
  have edge : (unitsOf rows).bowl.Edge := by
    refine (unitsOf rows).edge hU ?_
    obtain ⟨r, hr, hs⟩ := hf
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hr
    refine ⟨⟨i, hi⟩, ?_⟩
    show (kindOf rows[i].row.seen).HoldsShape
    rcases hs with ⟨x, e⟩ | ⟨x, y, e, hx⟩
    · rw [e]; trivial
    · rw [e]; simp only [kindOf, hx.ne', ite_false]; trivial
  have t := good.newton_converges edge low (mem_dom.2 h0)
  refine ⟨t, ?_⟩
  obtain ⟨C, hC⟩ := good.newton_squares low
  refine ⟨C, (t.eventually hC).mono fun i hi => ⟨hi.1, ?_⟩⟩
  rw [Function.iterate_succ_apply']; exact hi.2

/-- **Theorem 2** for `WeibullAFT`: the same steps; at their end `g` is the shape times the coefficients. -/
theorem weibull_aft_newton {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) (hd : RowsDetermine rows)
    (hf : ∃ r ∈ rows, (∃ x, r.row.seen = .failedAt x) ∨ ∃ x y, r.row.seen = .failedBetween x y ∧ 0 < x) {a b : ℝ} {g : Fin p → ℝ}
    (hbest : IsAFTBest rows a b g) {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) :
    Tendsto (fun i => (fitStep rows)^[i] θ0) atTop (𝓝 (toLine a b (b • g))) ∧
      ∃ C, ∀ᶠ i in atTop, (unitsOf rows).bowl.taken ((fitStep rows)^[i] θ0) = 1 ∧
        ‖(fitStep rows)^[i + 1] θ0 - toLine a b (b • g)‖ ≤ C * ‖(fitStep rows)^[i] θ0 - toLine a b (b • g)‖ ^ 2 :=
  weibull_regression_newton h hw hd hf ((aftBest_iff hbest.2.1).1 hbest) h0

/-! ## Theorem 3 -/

/-- `H̄` of the page. -/
noncomputable def leastHess (rows : List (PHRow p)) (θ : Fin (p + 2) → ℝ) : Matrix (Fin (p + 2)) (Fin (p + 2)) ℝ := (unitsOf rows).least θ

/-- `λ̄` of the page. -/
noncomputable def lambdaBar (rows : List (PHRow p)) (θ : Fin (p + 2) → ℝ) : ℝ := reach (leastHess rows θ) ((unitsOf rows).bowl.grad θ)

/-- `Λ` is at least all that the page lists. -/
def AtLeastListed (rows : List (PHRow p)) (θ : Fin (p + 2) → ℝ) (Λ : ℝ) : Prop := 2 * (unitsOf rows).sigma θ ≤ Λ ∧ ∀ i, (unitsOf rows).Listed θ Λ i

/-- `t ≤ T` of the page. -/
def WithinT (rows : List (PHRow p)) (θ : Fin (p + 2) → ℝ) (t : ℝ) : Prop := ∀ i, (unitsOf rows).Within θ t i

/-- **Theorem 3** of weibull_direct_regressions.rst. One look from `θ`, a shape above 0: if `H̄` is positive definite, `u = λ̄ Λ ≤ 1/2` and
`t* = -log(1 - u) / Λ ≤ T`, there is exactly one best `WeibullPH`; its log-likelihood is higher than that of `θ` by at most
`(u + (1 - u) log(1 - u)) / Λ²`; and in the unknowns `(b, a, g)` it is no further off than `t*`, measured by `H̄`, so each unknown is within `t*` times
the root of its entry in the diagonal of `H̄⁻¹`. -/
theorem weibull_regression_look {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) {θ : Fin (p + 2) → ℝ} (hθ : 0 < θ 0)
    (hH : (leastHess rows θ).PosDef) {Λ : ℝ} (hΛ : AtLeastListed rows θ Λ) (hu : lambdaBar rows θ * Λ ≤ 1 / 2)
    (hT : WithinT rows θ (-log (1 - lambdaBar rows θ * Λ) / Λ)) :
    ∃ a b g, IsPHBest rows a b g ∧ (∀ a' b' g', IsPHBest rows a' b' g' → a' = a ∧ b' = b ∧ g' = g) ∧
      phLogLik rows a b g - phLogLik rows (scaleOf θ) (θ 0) (coefs θ) ≤
        (lambdaBar rows θ * Λ + (1 - lambdaBar rows θ * Λ) * log (1 - lambdaBar rows θ * Λ)) / Λ ^ 2 ∧
      len (leastHess rows θ) (toLine a b g - θ) ≤ -log (1 - lambdaBar rows θ * Λ) / Λ ∧
      ∀ j, |toLine a b g j - θ j| ≤ -log (1 - lambdaBar rows θ * Λ) / Λ * √((leastHess rows θ)⁻¹ j j) := by
  have hU := unitsOf_legal h
  have hv : 0 < (unitsOf rows).v ⬝ᵥ θ := by rw [v_dot]; exact hθ
  obtain ⟨θs, low, uniq, off, near⟩ := (unitsOf rows).look hU hH hv hΛ.1 hΛ.2 hu hT
  have b0 := mem_dom.1 low.1
  have e := toLine_of b0
  refine ⟨scaleOf θs, θs 0, coefs θs, (lowest_iff h hw b0).1 low, fun a' b' g' h' => ?_, ?_, by rw [e]; exact near, fun j => ?_⟩
  · have := uniq _ (lowest_toLine h hw h')
    obtain ⟨e1, e2, e3⟩ := of_toLine h'.1 h'.2.1 g'
    rw [this] at e1 e2 e3
    exact ⟨e1.symm, e2.symm, e3.symm⟩
  · rw [← ph_le_iff h hw hθ b0]; exact off
  · rw [e]
    have a := dot_le_reach hH (Pi.single j 1) (θs - θ)
    rw [single_dotProduct, one_mul, reach, single_dotProduct, one_mul, mulVec_single_one, col_apply, mul_comm] at a
    exact a.trans (mul_le_mul_of_nonneg_right near (sqrt_nonneg _))

/-- **Theorem 3** for `WeibullAFT`. -/
theorem weibull_aft_look {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.NoWindow) {θ : Fin (p + 2) → ℝ} (hθ : 0 < θ 0)
    (hH : (leastHess rows θ).PosDef) {Λ : ℝ} (hΛ : AtLeastListed rows θ Λ) (hu : lambdaBar rows θ * Λ ≤ 1 / 2)
    (hT : WithinT rows θ (-log (1 - lambdaBar rows θ * Λ) / Λ)) :
    ∃ a b g, IsAFTBest rows a b g ∧ (∀ a' b' g', IsAFTBest rows a' b' g' → a' = a ∧ b' = b ∧ g' = g) ∧
      aftLogLik rows a b g - aftLogLik rows (scaleOf θ) (θ 0) ((θ 0)⁻¹ • coefs θ) ≤
        (lambdaBar rows θ * Λ + (1 - lambdaBar rows θ * Λ) * log (1 - lambdaBar rows θ * Λ)) / Λ ^ 2 ∧
      len (leastHess rows θ) (toLine a b (b • g) - θ) ≤ -log (1 - lambdaBar rows θ * Λ) / Λ ∧
      ∀ j, |toLine a b (b • g) j - θ j| ≤ -log (1 - lambdaBar rows θ * Λ) / Λ * √((leastHess rows θ)⁻¹ j j) := by
  obtain ⟨a, b, g, hbest, uniq, off, near, each⟩ := weibull_regression_look h hw hθ hH hΛ hu hT
  have b0 := hbest.2.1
  have eg : b • b⁻¹ • g = g := by rw [smul_smul, mul_inv_cancel₀ b0.ne', one_smul]
  refine ⟨a, b, b⁻¹ • g, (aftBest_iff b0).2 (by rw [eg]; exact hbest), fun a' b' g' h' => ?_, ?_, by rw [eg]; exact near, by rw [eg]; exact each⟩
  · obtain ⟨e1, e2, e3⟩ := uniq _ _ _ ((aftBest_iff h'.2.1).1 h')
    refine ⟨e1, e2, ?_⟩
    rw [← e3, ← e2, smul_smul, inv_mul_cancel₀ h'.2.1.ne', one_smul]
  · rw [aft_eq_ph rows b0, aft_eq_ph rows hθ, eg, smul_smul, mul_inv_cancel₀ hθ.ne', one_smul]; exact off

end Surpyval.WeibullRegressions

#print axioms Surpyval.WeibullRegressions.weibull_regression_convex
#print axioms Surpyval.WeibullRegressions.weibull_aft_none_or_many
#print axioms Surpyval.WeibullRegressions.weibull_regression_steps_slopes
#print axioms Surpyval.WeibullRegressions.weibull_regression_newton
#print axioms Surpyval.WeibullRegressions.weibull_aft_newton
#print axioms Surpyval.WeibullRegressions.weibull_regression_look
#print axioms Surpyval.WeibullRegressions.weibull_aft_look
