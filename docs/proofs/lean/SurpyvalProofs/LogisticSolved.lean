import SurpyvalProofs.LogisticLowest
import SurpyvalProofs.Definitions

/-!
# The solved Logistic and LogLogistic: the likelihood of the rows

Theorems 1 and 2 of `docs/proofs/logistic_solved.rst`, of the likelihood itself.

A row (`SeenRow`) has what is known of `n` units, one of the four kinds `Seen` of `Definitions.lean`, and their covariates `z`. It is a `Row` of `Definitions.lean` without its window: no unit has a truncation here, and for a
Logistic an age can be any number. An age has the Logistic with the middle `m + κ'z` and the spread `σ`, or the LogLogistic whose `log alpha` is `m + κ'z` and whose shape is `beta`.
In `θ = (b, a, γ) = (1/σ, -m/σ, -κ/σ)` the log odds to have failed by the age `y` are `b y + a + γ'z` (`odds`).
-/

open Real Set Filter Topology

namespace Surpyval.LS

variable {p : ℕ}

/-! ## The data and the likelihood -/

/-- `n` units of which the same is known, with the covariates `z`. -/
structure SeenRow (p : ℕ) where
  seen : Seen
  n : ℝ
  z : Fin p → ℝ

/-- A weight above 0; and the ages of a range differ. -/
def SeenRow.Legal (row : SeenRow p) : Prop :=
  0 < row.n ∧ match row.seen with
    | .failedBetween x y => x < y
    | _ => True

/-- The chance to fail by `x` under the Logistic with the middle `m` and the spread `s`. -/
noncomputable def logisF (m s x : ℝ) : ℝ := 1 / (1 + exp (-((x - m) / s)))

/-- Its density. -/
noncomputable def logisDens (m s x : ℝ) : ℝ := exp (-((x - m) / s)) / (s * (1 + exp (-((x - m) / s))) ^ 2)

/-- The chance of what is known of a unit, the density for a failure at a known age, under a law with the chance `F` to have failed and the density `f`. -/
def seenChance (F f : ℝ → ℝ) : Seen → ℝ
  | .failedAt x => f x
  | .running x => 1 - F x
  | .failedBy x => F x
  | .failedBetween x y => F y - F x

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of the Logistic, or of a regression: the middle of a unit is `k.1 + k.2 ⬝ᵥ z`, the spread `s`. -/
noncomputable def logisLik (D : ι → SeenRow p) (s : ℝ) (k : ℝ × (Fin p → ℝ)) : ℝ :=
  ∑ i, (D i).n * log (seenChance (logisF (k.1 + k.2 ⬝ᵥ (D i).z) s) (logisDens (k.1 + k.2 ⬝ᵥ (D i).z) s) (D i).seen)

/-- The share failed has the density for its slope. -/
lemma hasDeriv_logisF {s : ℝ} (hs : 0 < s) (m x : ℝ) : HasDerivAt (logisF m s) (logisDens m s x) x := by
  have h1 : HasDerivAt (fun x : ℝ => 1 + exp (-((x - m) / s))) (-(exp (-((x - m) / s)) * (1 / s))) x := by
    have := ((((hasDerivAt_id x).sub_const m).div_const s).neg.exp).const_add 1
    refine this.congr_deriv ?_
    simp
  have h2 := h1.inv (by positivity)
  have e : logisF m s = (fun x : ℝ => 1 + exp (-((x - m) / s)))⁻¹ := by funext x; simp [logisF]
  rw [e]
  refine h2.congr_deriv ?_
  rw [logisDens]; field_simp

/-- It goes from 0 to 1. -/
lemma logisF_ends {s : ℝ} (hs : 0 < s) (m : ℝ) : Tendsto (logisF m s) atBot (𝓝 0) ∧ Tendsto (logisF m s) atTop (𝓝 1) := by
  have up : Tendsto (fun x : ℝ => (x - m) / s) atTop atTop := (tendsto_atTop_add_const_right _ (-m) tendsto_id).atTop_div_const hs
  have dn : Tendsto (fun x : ℝ => (x - m) / s) atBot atBot := (tendsto_atBot_add_const_right _ (-m) tendsto_id).atBot_div_const hs
  constructor
  · have := (tendsto_atTop_add_const_left _ 1 (tendsto_exp_atTop.comp (tendsto_neg_atBot_atTop.comp dn))).inv_tendsto_atTop
    refine this.congr fun x => ?_
    simp [logisF]
  · have := ((tendsto_exp_neg_atTop_nhds_zero.comp up).const_add 1).inv₀ (by norm_num)
    simp only [add_zero, inv_one] at this
    refine this.congr fun x => ?_
    simp [logisF]

/-! ## The line of the log odds -/

/-- The log odds of having failed by `x`: `b x + a + γ'z`. -/
def odds (θ : Fin (p + 2) → ℝ) (x : ℝ) (z : Fin p → ℝ) : ℝ := θ 0 * x + θ 1 + (fun i : Fin p => θ i.succ.succ) ⬝ᵥ z

/-- The log-likelihood in the numbers of the line. -/
noncomputable def lineLogLik (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ := logisLik D (1 / θ 0) (-θ 1 / θ 0, fun i => -θ i.succ.succ / θ 0)

/-- The numbers of the line, from the spread and the middle. -/
noncomputable def toLine (s : ℝ) (k : ℝ × (Fin p → ℝ)) : Fin (p + 2) → ℝ := Matrix.vecCons (1 / s) (Matrix.vecCons (-k.1 / s) fun i => -k.2 i / s)

lemma lineLogLik_toLine (D : ι → SeenRow p) {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) : lineLogLik D (toLine s k) = logisLik D s k := by
  have h := hs.ne'
  have e1 : 1 / toLine s k 0 = s := by simp [toLine]
  have e2 : -toLine s k 1 / toLine s k 0 = k.1 := by simp [toLine]; field_simp
  have e3 : (fun i : Fin p => -toLine s k i.succ.succ / toLine s k 0) = k.2 := by funext i; simp [toLine]; field_simp
  rw [lineLogLik, e1, e2, e3]

lemma toLine_pos {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) : 0 < toLine s k 0 := by simp [toLine, hs]

lemma toLine_surj {θ : Fin (p + 2) → ℝ} (h : 0 < θ 0) : toLine (1 / θ 0) (-θ 1 / θ 0, fun i => -θ i.succ.succ / θ 0) = θ := by
  have h' := h.ne'
  funext i
  refine Fin.cases ?_ (fun i => Fin.cases ?_ (fun i => ?_) i) i <;> simp [toLine] <;> field_simp

lemma toLine_inj {s s' : ℝ} (hs : 0 < s) (hs' : 0 < s') {k k' : ℝ × (Fin p → ℝ)} (e : toLine s k = toLine s' k') : s = s' ∧ k = k' := by
  have e0 := congrFun e 0
  have e1 := congrFun e 1
  have e2 : ∀ i : Fin p, toLine s k i.succ.succ = toLine s' k' i.succ.succ := fun i => congrFun e _
  simp only [toLine, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_succ, one_div, inv_inj] at e0 e1 e2
  subst e0
  refine ⟨rfl, Prod.ext ?_ (funext fun i => ?_)⟩
  · have := hs.ne'; field_simp at e1; linarith
  · have := e2 i; have := hs.ne'; field_simp at *; linarith

/-- The vector with `r'θ` the log odds at `x`. -/
def oddsVec (x : ℝ) (z : Fin p → ℝ) : Fin (p + 2) → ℝ := Matrix.vecCons x (Matrix.vecCons 1 z)

lemma oddsVec_dot (x : ℝ) (z : Fin p → ℝ) (θ : Fin (p + 2) → ℝ) : oddsVec x z ⬝ᵥ θ = odds θ x z := by
  simp only [oddsVec, odds, dotProduct, Fin.sum_univ_succ, Matrix.cons_val_zero, Matrix.cons_val_succ]
  have : ∑ i : Fin p, z i * θ i.succ.succ = ∑ i : Fin p, θ i.succ.succ * z i := Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [this]
  have : (Fin.succ 0 : Fin (p + 2)) = 1 := rfl
  rw [this]; ring

/-- The two looks of a row (the second is empty for a unit that was only looked at), and what it adds besides. -/
def rowLook (row : SeenRow p) : Bool → Fin (p + 2) → ℝ := fun c =>
  match row.seen, c with
  | .failedAt x, false => oddsVec x row.z
  | .failedAt x, true => -oddsVec x row.z
  | .running x, false => -oddsVec x row.z
  | .running _, true => 0
  | .failedBy x, false => oddsVec x row.z
  | .failedBy _, true => 0
  | .failedBetween _ y, false => oddsVec y row.z
  | .failedBetween x _, true => -oddsVec x row.z

def rowEnd (row : SeenRow p) : End :=
  match row.seen with
  | .failedAt _ => .spread
  | .running _ => .free
  | .failedBy _ => .free
  | .failedBetween x y => .gap (y - x)

/-- What the empty looks add. -/
noncomputable def rowConst (row : SeenRow p) : ℝ :=
  match row.seen with
  | .running _ => log 2
  | .failedBy _ => log 2
  | _ => 0

/-- The sum of `LogisticConvex.lean` for the rows. -/
def looksOf (D : ι → SeenRow p) : Looks (Fin (p + 2)) (ι × Bool) ι where
  n j := (D j.1).n
  r j := rowLook (D j.1) j.2
  w i := (D i).n
  e i := rowEnd (D i)
  v := Pi.single 0 1

omit [Fintype ι] in
lemma v_dot (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : (looksOf D).v ⬝ᵥ θ = θ 0 := by simp [looksOf]

lemma lookVal_neg_log (z : ℝ) : lookVal z = -log (1 / (1 + exp (-z))) := by rw [one_div, log_inv, neg_neg, lookVal]

/-- **Lemma 1**: minus the log of the chance of a row. -/
lemma row_log {row : SeenRow p} (h : row.Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) :
    log (seenChance (logisF (-θ 1 / θ 0 + (fun i : Fin p => -θ i.succ.succ / θ 0) ⬝ᵥ row.z) (1 / θ 0)) (logisDens (-θ 1 / θ 0 + (fun i : Fin p => -θ i.succ.succ / θ 0) ⬝ᵥ row.z) (1 / θ 0)) row.seen) =
      rowConst row - (lookVal (rowLook row false ⬝ᵥ θ) + lookVal (rowLook row true ⬝ᵥ θ) + (rowEnd row).val (θ 0)) := by
  obtain ⟨seen, n, z⟩ := row
  have hb' := hb.ne'
  set m := -θ 1 / θ 0 + (fun i : Fin p => -θ i.succ.succ / θ 0) ⬝ᵥ z with hm
  have ez : ∀ x : ℝ, (x - m) / (1 / θ 0) = odds θ x z := fun x => by
    have : (fun i : Fin p => -θ i.succ.succ / θ 0) ⬝ᵥ z = -((fun i : Fin p => θ i.succ.succ) ⬝ᵥ z) / θ 0 := by
      simp only [dotProduct]; rw [neg_div, Finset.sum_div, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [hm, this, odds]; field_simp; ring
  have eF : ∀ x, logisF m (1 / θ 0) x = 1 / (1 + exp (-odds θ x z)) := fun x => by rw [logisF, ez]
  have eS : ∀ x, 1 - logisF m (1 / θ 0) x = 1 / (1 + exp (odds θ x z)) := fun x => by rw [eF, share_eq]; ring
  have l0 : lookVal 0 = log 2 := by rw [lookVal]; norm_num
  have ln : ∀ u, lookVal (-u) = -log (1 / (1 + exp u)) := fun u => by rw [lookVal_neg_log, neg_neg]
  cases seen with
  | failedAt x =>
    simp only [seenChance, rowConst, rowLook, rowEnd, neg_dotProduct, oddsVec_dot, End.val]
    have e : logisDens m (1 / θ 0) x = θ 0 * (1 / (1 + exp (-odds θ x z)) * (1 / (1 + exp (odds θ x z)))) := by
      rw [logisDens, ez]
      have := exp_pos (odds θ x z); have := exp_pos (-odds θ x z)
      have h1 : exp (-odds θ x z) * exp (odds θ x z) = 1 := by rw [← exp_add]; simp
      field_simp; linear_combination h1
    rw [e, log_mul hb' (by positivity), log_mul (by positivity) (by positivity), lookVal_neg_log, ln]; ring
  | running x =>
    simp only [seenChance, rowConst, rowLook, rowEnd, neg_dotProduct, zero_dotProduct, oddsVec_dot, End.val, l0]
    rw [eS, ln]; ring
  | failedBy x =>
    simp only [seenChance, rowConst, rowLook, rowEnd, zero_dotProduct, oddsVec_dot, End.val, l0]
    rw [eF, lookVal_neg_log]; ring
  | failedBetween x y =>
    have hxy : x < y := h.2
    simp only [seenChance, rowConst, rowLook, rowEnd, neg_dotProduct, oddsVec_dot, End.val]
    have ed : odds θ y z = odds θ x z + (y - x) * θ 0 := by simp only [odds]; ring
    have h1 : exp (-((y - x) * θ 0)) < 1 := exp_lt_one_iff.2 (by nlinarith)
    have e : logisF m (1 / θ 0) y - logisF m (1 / θ 0) x = 1 / (1 + exp (-odds θ y z)) * (1 / (1 + exp (odds θ x z))) * (1 - exp (-((y - x) * θ 0))) := by
      rw [eF, eF]
      have a := exp_pos (odds θ x z); have b := exp_pos (-odds θ x z); have c := exp_pos (-odds θ y z)
      have h2 : exp (-odds θ y z) = exp (-odds θ x z) * exp (-((y - x) * θ 0)) := by rw [← exp_add, ed]; congr 1; ring
      have h3 : exp (-odds θ x z) * exp (odds θ x z) = 1 := by rw [← exp_add]; simp
      rw [h2]
      have d := exp_pos (-((y - x) * θ 0))
      field_simp
      linear_combination (1 - exp (-((y - x) * θ 0))) * h3
    rw [e, log_mul (by positivity) (by linarith), log_mul (by positivity) (by positivity), lookVal_neg_log, ln]; ring

variable {D : ι → SeenRow p}

/-- **Lemma 1**: the log-likelihood is a constant less the sum `G`. -/
theorem lineLogLik_eq (hD : ∀ i, (D i).Legal) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) :
    lineLogLik D θ = ∑ i, (D i).n * rowConst (D i) - (looksOf D).G θ := by
  have e : (looksOf D).G θ = ∑ i, (D i).n * (lookVal (rowLook (D i) false ⬝ᵥ θ) + lookVal (rowLook (D i) true ⬝ᵥ θ) + (rowEnd (D i)).val (θ 0)) := by
    rw [Looks.G, Fintype.sum_prod_type, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Fintype.sum_bool, v_dot]; simp only [looksOf]; ring
  rw [e, ← Finset.sum_sub_distrib, lineLogLik, logisLik]
  exact Finset.sum_congr rfl fun i _ => by rw [row_log (hD i) hb]; ring

omit [Fintype ι] in
lemma looksOf_legal (hD : ∀ i, (D i).Legal) : (looksOf D).Legal := by
  refine ⟨fun j => (hD j.1).1, fun i => (hD i).1, fun i => ?_⟩
  have := (hD i).2
  simp only [looksOf, rowEnd]
  cases hs : (D i).seen <;> simp_all [End.Legal]

/-! ## The conditions, of the rows -/

/-- The row is a failure at a known age, or between two. -/
def SeenRow.Ended (row : SeenRow p) : Prop :=
  match row.seen with
  | .failedAt _ => True
  | .failedBetween _ _ => True
  | _ => False

/-- The rows determine the unknowns: only the direction 0 changes no log odds that a row speaks of, nor `b` if a unit failed at a known age. -/
def RowsDetermine (D : ι → SeenRow p) : Prop :=
  ∀ h : Fin (p + 2) → ℝ, (∀ i, match (D i).seen with
    | .failedAt x => odds h x (D i).z = 0 ∧ h 0 = 0
    | .running x => odds h x (D i).z = 0
    | .failedBy x => odds h x (D i).z = 0
    | .failedBetween x y => odds h x (D i).z = 0 ∧ odds h y (D i).z = 0) → h = 0

/-- The direction `h` agrees with the row. -/
def SeenRow.AgreesWith (h : Fin (p + 2) → ℝ) (row : SeenRow p) : Prop :=
  match row.seen with
  | .failedAt x => odds h x row.z = 0
  | .running x => odds h x row.z ≤ 0
  | .failedBy x => 0 ≤ odds h x row.z
  | .failedBetween x y => odds h x row.z ≤ 0 ∧ 0 ≤ odds h y row.z

omit [Fintype ι] in
lemma hasEnd_iff : (looksOf D).HasEnd ↔ ∃ i, (D i).Ended := by
  refine exists_congr fun i => ?_
  simp only [looksOf, rowEnd, SeenRow.Ended]
  cases (D i).seen <;> simp

omit [Fintype ι] in
lemma determined_of (h : RowsDetermine D) : (looksOf D).Determined := by
  intro u hu hE
  refine h u fun i => ?_
  have h1 := hu (i, false)
  have h2 := hu (i, true)
  have h3 : (D i).Ended → u 0 = 0 := fun hi => by rw [← v_dot D u]; exact hE (hasEnd_iff.2 ⟨i, hi⟩)
  simp only [looksOf, rowLook] at h1 h2
  simp only [SeenRow.Ended] at h3
  cases hs : (D i).seen <;> simp only [hs, neg_dotProduct, oddsVec_dot, neg_eq_zero, true_imp_iff] at h1 h2 h3 ⊢
  exacts [⟨h1, h3⟩, h1, h1, ⟨h2, h1⟩]

omit [Fintype ι] in
lemma agrees_iff {u : Fin (p + 2) → ℝ} : (∀ j, 0 ≤ (looksOf D).r j ⬝ᵥ u) ↔ ∀ i, (D i).AgreesWith u := by
  rw [Prod.forall]
  refine forall_congr' fun i => ?_
  rw [Bool.forall_bool]
  simp only [looksOf, rowLook, SeenRow.AgreesWith]
  cases (D i).seen <;> simp only [neg_dotProduct, oddsVec_dot, zero_dotProduct, neg_nonneg, le_refl, and_true]
  · exact ⟨fun h => le_antisymm h.2 h.1, fun h => ⟨h.ge, h.le⟩⟩
  · exact and_comm

lemma right_convex : Convex ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} := fun x hx y hy a b ha hb hab => by
  simp only [mem_ofPred_eq, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at *
  rcases ha.eq_or_lt with rfl | ha
  · rw [zero_add] at hab; rw [hab]; linarith
  · have := mul_pos ha hx; have := mul_nonneg hb hy.le; linarith

omit [Fintype ι] in
lemma right_sub_dom : {θ : Fin (p + 2) → ℝ | 0 < θ 0} ⊆ (looksOf D).Dom := fun θ hθ _ => by rw [v_dot]; exact hθ

/-! ## Theorem 1 -/

/-- **Theorem 1.** The log-likelihood is concave in the numbers of the line. -/
theorem lineLogLik_concave (hD : ∀ i, (D i).Legal) : ConcaveOn ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} (lineLogLik D) := by
  have := (((looksOf D).convexOn_G (looksOf_legal hD)).subset right_sub_dom right_convex).neg.add_const (∑ i, (D i).n * rowConst (D i))
  refine this.congr fun θ hθ => ?_
  rw [lineLogLik_eq hD hθ]; exact (sub_eq_neg_add _ _).symm

/-- **Theorem 1.** Strictly, if the rows determine the unknowns. -/
theorem lineLogLik_strictConcave (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) : StrictConcaveOn ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} (lineLogLik D) := by
  have := (((looksOf D).strictConvexOn_G (looksOf_legal hD) (determined_of hd)).subset right_sub_dom right_convex).neg.add_const (∑ i, (D i).n * rowConst (D i))
  refine this.congr fun θ hθ => ?_
  rw [lineLogLik_eq hD hθ]; exact (sub_eq_neg_add _ _).symm

/-- `(s, k)` is a best answer: no spread, middle and coefficients are more likely. -/
def IsLogisBest (D : ι → SeenRow p) (s : ℝ) (k : ℝ × (Fin p → ℝ)) : Prop := 0 < s ∧ ∀ s' k', 0 < s' → logisLik D s' k' ≤ logisLik D s k

lemma isLogisBest_iff {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) : IsLogisBest D s k ↔ ∀ θ, 0 < θ 0 → lineLogLik D θ ≤ lineLogLik D (toLine s k) := by
  rw [lineLogLik_toLine D hs]
  constructor
  · intro h θ hθ
    have := h.2 (1 / θ 0) (-θ 1 / θ 0, fun i => -θ i.succ.succ / θ 0) (by positivity)
    exact this
  · intro h
    refine ⟨hs, fun s' k' hs' => ?_⟩
    rw [← lineLogLik_toLine D hs']; exact h _ (toLine_pos hs' k')

/-- **Theorem 1.** There is one best answer at most. -/
theorem logistic_one_best (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) {s s' : ℝ} {k k' : ℝ × (Fin p → ℝ)} (h : IsLogisBest D s k) (h' : IsLogisBest D s' k') : s = s' ∧ k = k' := by
  refine toLine_inj h.1 h'.1 ((lineLogLik_strictConcave hD hd).eq_of_isMaxOn (fun θ hθ => ?_) (fun θ hθ => ?_) (toLine_pos h.1 k) (toLine_pos h'.1 k'))
  · exact (isLogisBest_iff h.1 k).1 h θ hθ
  · exact (isLogisBest_iff h'.1 k').1 h' θ hθ

/-- **Theorem 1.** And no other place where the slope is 0: where it is 0 along every line, the likelihood is higher than anywhere else. -/
theorem logistic_flat_best (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) {θ θ' : Fin (p + 2) → ℝ} (hb : 0 < θ 0) (h0 : ∀ h : Fin (p + 2) → ℝ, HasDerivAt (fun t : ℝ => lineLogLik D (θ + t • h)) 0 0)
    (hb' : 0 < θ' 0) (hne : θ' ≠ θ) : lineLogLik D θ' < lineLogLik D θ := by
  have hl := looksOf_legal hD
  have key : ∀ h, (looksOf D).slope θ h = 0 := fun h => by
    have mem : θ + (0 : ℝ) • h ∈ (looksOf D).Dom := by rw [zero_smul, add_zero]; exact right_sub_dom hb
    have a := ((looksOf D).hasDeriv_G hl mem).const_sub (∑ i, (D i).n * rowConst (D i))
    have near : ∀ᶠ t : ℝ in 𝓝 0, 0 < (θ + t • h) 0 := by
      have c : Continuous fun t : ℝ => (θ + t • h) 0 := by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; fun_prop
      exact c.continuousAt.eventually (lt_mem_nhds (by simpa using hb))
    have b := a.congr_of_eventuallyEq (f₁ := fun t : ℝ => lineLogLik D (θ + t • h)) (near.mono fun t ht => lineLogLik_eq hD ht)
    have := b.unique (h0 h)
    rw [zero_smul, add_zero] at this; linarith
  have := (looksOf D).flat_lowest hl (determined_of hd) (right_sub_dom hb) key (right_sub_dom hb') hne
  rw [lineLogLik_eq hD hb, lineLogLik_eq hD hb']; linarith

/-! ## Theorem 2 -/

lemma best_iff_lowest (hD : ∀ i, (D i).Legal) {s : ℝ} (hs : 0 < s) (k : ℝ × (Fin p → ℝ)) :
    IsLogisBest D s k ↔ ∀ θ, 0 < θ 0 → (looksOf D).G (toLine s k) ≤ (looksOf D).G θ := by
  rw [isLogisBest_iff hs]
  refine forall₂_congr fun θ hθ => ?_
  rw [lineLogLik_eq hD hθ, lineLogLik_eq hD (toLine_pos hs k), sub_le_sub_iff_left]

lemma exists_best_iff (hD : ∀ i, (D i).Legal) : (∃ s k, IsLogisBest D s k) ↔ ∃ θ, 0 < θ 0 ∧ ∀ θ', 0 < θ' 0 → (looksOf D).G θ ≤ (looksOf D).G θ' := by
  constructor
  · rintro ⟨s, k, h⟩; exact ⟨toLine s k, toLine_pos h.1 k, (best_iff_lowest hD h.1 k).1 h⟩
  · rintro ⟨θ, hθ, h⟩
    refine ⟨1 / θ 0, _, (best_iff_lowest hD (by positivity) (-θ 1 / θ 0, fun i => -θ i.succ.succ / θ 0)).2 ?_⟩
    rwa [toLine_surj hθ]

/-- **Theorem 2 (a).** With a failure at a known age or between two there is a best answer exactly if no direction, but 0, with `b` not falling agrees with every row. -/
theorem logistic_best_iff (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) (hE : ∃ i, (D i).Ended) :
    (∃ s k, IsLogisBest D s k) ↔ ¬ ∃ h : Fin (p + 2) → ℝ, h ≠ 0 ∧ 0 ≤ h 0 ∧ ∀ i, (D i).AgreesWith h := by
  have hE' := hasEnd_iff.2 hE
  have dom : ∀ θ, θ ∈ (looksOf D).Dom ↔ 0 < θ 0 := fun θ => by rw [← v_dot D θ]; exact ⟨fun h => h hE', fun h _ => h⟩
  rw [exists_best_iff hD]
  have := (looksOf D).lowest_iff (looksOf_legal hD) (determined_of hd) ⟨Pi.single 0 1, (dom _).2 (by simp)⟩
  have e : (∃ θ, 0 < θ 0 ∧ ∀ θ', 0 < θ' 0 → (looksOf D).G θ ≤ (looksOf D).G θ') ↔ ∃! θ, (looksOf D).Lowest θ := by
    constructor
    · rintro ⟨θ, h1, h2⟩
      have low : (looksOf D).Lowest θ := ⟨(dom θ).2 h1, fun θ' h => h2 θ' ((dom θ').1 h)⟩
      exact this.2 fun ⟨h, hh⟩ => (looksOf D).no_lowest_of_agrees (looksOf_legal hD) (determined_of hd) hh ⟨θ, low⟩
    · rintro ⟨θ, h, -⟩; exact ⟨θ, (dom θ).1 h.1, fun θ' h' => h.2 θ' ((dom θ').2 h')⟩
  rw [e, this]
  refine not_congr (exists_congr fun h => ?_)
  rw [Looks.Agrees, agrees_iff, v_dot]
  simp only [hE', true_imp_iff]

/-- The log-likelihood of units that were only looked at, for any numbers of the line, `b ≤ 0` too: the log odds of having failed by `x` are `odds θ x z`. -/
noncomputable def lookedLik (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  ∑ i, (D i).n * match (D i).seen with
    | .running x => log (1 / (1 + exp (odds θ x (D i).z)))
    | .failedBy x => log (1 / (1 + exp (-odds θ x (D i).z)))
    | _ => 0

lemma lookedLik_eq (hE : ¬ ∃ i, (D i).Ended) (θ : Fin (p + 2) → ℝ) : lookedLik D θ = ∑ i, (D i).n * rowConst (D i) - (looksOf D).G θ := by
  have l0 : lookVal 0 = log 2 := by rw [lookVal]; norm_num
  have e : (looksOf D).G θ = ∑ i, (D i).n * (lookVal (rowLook (D i) false ⬝ᵥ θ) + lookVal (rowLook (D i) true ⬝ᵥ θ) + (rowEnd (D i)).val (θ 0)) := by
    rw [Looks.G, Fintype.sum_prod_type, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Fintype.sum_bool, v_dot]; simp only [looksOf]; ring
  rw [e, ← Finset.sum_sub_distrib, lookedLik]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hi : ¬ (D i).Ended := fun h => hE ⟨i, h⟩
  rw [← mul_sub]; congr 1
  simp only [rowConst, rowLook, rowEnd]
  simp only [SeenRow.Ended] at hi
  cases hs : (D i).seen <;> simp only [hs, not_true] at hi ⊢
  · simp only [neg_dotProduct, zero_dotProduct, oddsVec_dot, End.val, l0]; rw [lookVal_neg_log, neg_neg]; ring
  · simp only [zero_dotProduct, oddsVec_dot, End.val, l0]; rw [lookVal_neg_log]; ring

/-- On `b > 0` it is the log-likelihood. -/
lemma lookedLik_eq_line (hD : ∀ i, (D i).Legal) (hE : ¬ ∃ i, (D i).Ended) {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) : lookedLik D θ = lineLogLik D θ := by
  rw [lookedLik_eq hE, lineLogLik_eq hD hb]

omit [Fintype ι] in
lemma dom_univ (hE : ¬ ∃ i, (D i).Ended) : (looksOf D).Dom = univ := eq_univ_of_forall fun _ h => absurd (hasEnd_iff.1 h) hE

/-- **Theorem 2 (b).** If all units are running or failed by an age the log-likelihood is finite and concave for every `θ`. -/
theorem lookedLik_concave (hD : ∀ i, (D i).Legal) (hE : ¬ ∃ i, (D i).Ended) : ConcaveOn ℝ univ (lookedLik D) := by
  have := ((looksOf D).convexOn_G (looksOf_legal hD)).neg.add_const (∑ i, (D i).n * rowConst (D i))
  rw [dom_univ hE] at this
  refine this.congr fun θ _ => ?_
  rw [lookedLik_eq hE]; exact (sub_eq_neg_add _ _).symm

/-- **Theorem 2 (b).** There is a best answer exactly if no direction but 0, of any sign of `b`, agrees with every row, and the place that is then the highest of all has `b > 0`. -/
theorem logistic_best_iff_looked (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) (hE : ¬ ∃ i, (D i).Ended) :
    (∃ s k, IsLogisBest D s k) ↔ (¬ ∃ h : Fin (p + 2) → ℝ, h ≠ 0 ∧ ∀ i, (D i).AgreesWith h) ∧ ∃ θ, (∀ θ', lookedLik D θ' ≤ lookedLik D θ) ∧ 0 < θ 0 := by
  have hE' : ¬ (looksOf D).HasEnd := fun h => hE (hasEnd_iff.1 h)
  have := (looksOf D).lowest_right_iff (looksOf_legal hD) (determined_of hd) hE'
  simp only [v_dot] at this
  rw [exists_best_iff hD, this]
  refine and_congr (not_congr (exists_congr fun h => ?_)) (exists_congr fun θ => ?_)
  · rw [Looks.Agrees, agrees_iff]; simp only [hE', false_imp_iff, true_and]
  · rw [Looks.Lowest]
    refine and_congr_left fun _ => ?_
    simp only [lookedLik_eq hE, sub_le_sub_iff_left]
    exact ⟨fun h θ' => h.2 θ' fun h' => absurd h' hE', fun h => ⟨fun h' => absurd h' hE', fun θ' _ => h θ'⟩⟩

/-- If no direction agrees there is one such place, and one only. -/
theorem looked_highest (hD : ∀ i, (D i).Legal) (hd : RowsDetermine D) (hE : ¬ ∃ i, (D i).Ended) (hno : ¬ ∃ h : Fin (p + 2) → ℝ, h ≠ 0 ∧ ∀ i, (D i).AgreesWith h) :
    ∃! θ, ∀ θ', lookedLik D θ' ≤ lookedLik D θ := by
  have hE' : ¬ (looksOf D).HasEnd := fun h => hE (hasEnd_iff.1 h)
  have e : ∀ θ, (looksOf D).Lowest θ ↔ ∀ θ', lookedLik D θ' ≤ lookedLik D θ := fun θ => by
    simp only [lookedLik_eq hE, sub_le_sub_iff_left, Looks.Lowest, dom_univ hE, mem_univ, true_and, true_imp_iff]
  rw [← existsUnique_congr e]
  refine ((looksOf D).lowest_iff (looksOf_legal hD) (determined_of hd) (by rw [dom_univ hE]; exact univ_nonempty)).2 fun ⟨h, h1, _, h3⟩ => hno ⟨h, h1, agrees_iff.1 h3⟩

end Surpyval.LS

#print axioms Surpyval.LS.lineLogLik_strictConcave
#print axioms Surpyval.LS.logistic_one_best
#print axioms Surpyval.LS.logistic_flat_best
#print axioms Surpyval.LS.logistic_best_iff
#print axioms Surpyval.LS.logistic_best_iff_looked
#print axioms Surpyval.LS.looked_highest
#print axioms Surpyval.LS.row_log
#print axioms Surpyval.LS.lineLogLik_eq
#print axioms Surpyval.LS.lineLogLik_concave
#print axioms Surpyval.LS.lookedLik_concave
