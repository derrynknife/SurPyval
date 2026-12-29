import SurpyvalProofs.RepairAges

/-!
# Imperfect repair: the rows and the likelihood (`docs/proofs/repair.rst`)

A `Rows` is what the Kijima and ARA likelihoods see of a sample: for each row its gap, whether it ends in a failure, the item's
covariates, the age at its start as a function of `q` (`RepairAges`), and which row is the first of its item. `ofItems` makes it
from items for each of the three kinds of repair, and `ofItems_legal` shows that what `Rows.Legal` asks for is then so.

`logLik q b θ` is `L` of the page, with `θ = (a, γ)` and the hazard `e ^ (a + γ ⬝ z) t ^ (b - 1)`.
-/

open Finset Real

namespace Surpyval.RepairRows

open Surpyval.RepairAges

/-- The rows of a sample. -/
structure Rows (ι : Type*) (p : ℕ) where
  /-- the gap -/
  x : ι → ℝ
  /-- whether it ends in a failure -/
  fail : ι → Bool
  /-- the covariates of the item -/
  z : ι → Fin p → ℝ
  /-- the age at the start, for each `q` -/
  v : ι → ℝ → ℝ
  /-- its highest power of `q`, 0 for an item's first row -/
  d : ι → ℕ
  /-- the coefficient of that power -/
  a : ι → ℝ
  /-- the first row of the same item -/
  first : ι → ι

variable {ι : Type*} {p : ℕ}

/-- `η` of the page: the log of the row's `k`. -/
def eta (S : Rows ι p) (θ : ℝ × (Fin p → ℝ)) (r : ι) : ℝ := θ.1 + S.z r ⬝ᵥ θ.2

namespace Rows

/-- What the page takes for granted of the rows. -/
structure Legal (S : Rows ι p) : Prop where
  x_nonneg : ∀ r, 0 ≤ S.x r
  /-- a gap of 0 that ends without a failure is left out -/
  running : ∀ r, S.fail r = false → 0 < S.x r
  first_pos : ∀ r, 0 < S.x (S.first r)
  first_new : ∀ r, S.d (S.first r) = 0
  start : ∀ r, S.d r = 0 → S.first r = r ∧ ∀ q, S.v r q = 0
  later : ∀ r, 0 < S.d r → AgeAt (S.v r) (S.d r) (S.a r) ∧ S.fail (S.first r) = true
  same : ∀ r, S.z (S.first r) = S.z r
  fails : ∀ r, S.fail r = true → S.fail (S.first r) = true
  /-- some row ends in a failure -/
  some_fail : ∃ r, S.fail r = true
  /-- no covariate is made up of a constant and the others -/
  rank : ∀ θ : ℝ × (Fin p → ℝ), (∀ r, eta S θ r = 0) → θ = 0

/-- The age at the end of a row. -/
def u (S : Rows ι p) (r : ι) (q : ℝ) : ℝ := S.v r q + S.x r

/-- `J` of the page: the integral of `t ^ (b - 1)` over the ages of the row (`J_eq_integral`). -/
noncomputable def J (S : Rows ι p) (r : ι) (q b : ℝ) : ℝ := (S.u r q ^ b - S.v r q ^ b) / b

variable [Fintype ι]

/-- `L` of the page: the log-likelihood of a life with the hazard `e ^ η t ^ (b - 1)`. -/
noncomputable def logLik (S : Rows ι p) (q b : ℝ) (θ : ℝ × (Fin p → ℝ)) : ℝ :=
  (∑ r, if S.fail r then eta S θ r + (b - 1) * log (S.u r q) else 0) - ∑ r, exp (eta S θ r) * S.J r q b

/-- The parameters: the repair in `K`, the shape in `B`, and no failure at the age 0 but where the hazard is constant (elsewhere
the likelihood is 0 or without limit there). -/
def Dom (S : Rows ι p) (K B : Set ℝ) : Set (ℝ × ℝ × (ℝ × (Fin p → ℝ))) :=
  {P | P.1 ∈ K ∧ P.2.1 ∈ B ∧ (P.2.1 = 1 ∨ ∀ r, S.fail r = true → 0 < S.u r P.1)}

/-- There is a highest point. -/
def HasBest (S : Rows ι p) (K B : Set ℝ) : Prop :=
  ∃ P ∈ S.Dom K B, ∀ P' ∈ S.Dom K B, S.logLik P'.1 P'.2.1 P'.2.2 ≤ S.logLik P.1 P.2.1 P.2.2

/-- A failure is tied if its gap is 0. -/
def Tied (S : Rows ι p) : Prop := ∃ r, S.fail r = true ∧ S.x r = 0

/-- The covariates separate. -/
def Separates (S : Rows ι p) : Prop :=
  ∃ θ, (∀ r, S.fail r = true → eta S θ r = 0) ∧ (∀ r, eta S θ r ≤ 0) ∧ ∃ r, eta S θ r < 0

/-- One age explains the data at `q`. -/
def OneAge (S : Rows ι p) (q : ℝ) : Prop :=
  ∃ θ, (∀ r, S.fail r = true → log (S.u r q) = eta S θ r) ∧ ∀ r, log (S.u r q) ≤ eta S θ r

end Rows

open Rows

variable {S : Rows ι p}

/-! ## `η` -/

lemma eta_add (θ θ' : ℝ × (Fin p → ℝ)) (r : ι) : eta S (θ + θ') r = eta S θ r + eta S θ' r := by
  simp only [eta, Prod.fst_add, Prod.snd_add, dotProduct_add]; ring

lemma eta_smul (c : ℝ) (θ : ℝ × (Fin p → ℝ)) (r : ι) : eta S (c • θ) r = c * eta S θ r := by
  simp only [eta, Prod.smul_fst, Prod.smul_snd, dotProduct_smul, smul_eq_mul]; ring

lemma eta_zero (r : ι) : eta S 0 r = 0 := by simp [eta]

lemma eta_neg (θ : ℝ × (Fin p → ℝ)) (r : ι) : eta S (-θ) r = -eta S θ r := by
  have := eta_smul (S := S) (-1) θ r
  simpa using this

lemma eta_const (c : ℝ) (r : ι) : eta S (c, 0) r = c := by simp [eta]

@[fun_prop]
lemma continuous_eta (r : ι) : Continuous fun θ => eta S θ r := by unfold eta; fun_prop

namespace Rows.Legal

lemma eta_first (h : S.Legal) (θ : ℝ × (Fin p → ℝ)) (r : ι) : eta S θ (S.first r) = eta S θ r := by rw [eta, eta, h.same]

lemma v_nonneg (h : S.Legal) (r : ι) {q : ℝ} (hq : 0 ≤ q) : 0 ≤ S.v r q := by
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · rw [(h.start r h0).2]
  · exact (h.later r h0).1.nonneg hq

@[fun_prop]
lemma continuous_v (h : S.Legal) (r : ι) : Continuous (S.v r) := by
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · rw [funext (h.start r h0).2]; exact continuous_const
  · exact (h.later r h0).1.continuous

lemma v_zero (h : S.Legal) (r : ι) : S.v r 0 = 0 := by
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · exact (h.start r h0).2 0
  · exact (h.later r h0).1.at_zero

lemma v_mono (h : S.Legal) (r : ι) : MonotoneOn (S.v r) (Set.Ici 0) := by
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · rw [funext (h.start r h0).2]; exact monotoneOn_const
  · exact (h.later r h0).1.monotoneOn

lemma v_first (h : S.Legal) (r : ι) (q : ℝ) : S.v (S.first r) q = 0 := (h.start _ (h.first_new r)).2 q

lemma u_first (h : S.Legal) (r : ι) (q : ℝ) : S.u (S.first r) q = S.x (S.first r) := by rw [u, h.v_first, zero_add]

lemma continuous_u (h : S.Legal) (r : ι) : Continuous (S.u r) := (h.continuous_v r).add continuous_const

lemma v_le_u (h : S.Legal) (r : ι) (q : ℝ) : S.v r q ≤ S.u r q := le_add_of_nonneg_right (h.x_nonneg r)

lemma u_nonneg (h : S.Legal) (r : ι) {q : ℝ} (hq : 0 ≤ q) : 0 ≤ S.u r q := (h.v_nonneg r hq).trans (h.v_le_u r q)

lemma u_pos (h : S.Legal) {r : ι} (hx : 0 < S.x r) {q : ℝ} (hq : 0 ≤ q) : 0 < S.u r q :=
  lt_of_lt_of_le hx (le_add_of_nonneg_left (h.v_nonneg r hq))

/-- Without ties every gap is above 0. -/
lemma x_pos (h : S.Legal) (ht : ¬S.Tied) (r : ι) : 0 < S.x r := by
  cases hf : S.fail r with
  | false => exact h.running r hf
  | true => exact lt_of_le_of_ne (h.x_nonneg r) fun e => ht ⟨r, hf, e.symm⟩

lemma J_nonneg (h : S.Legal) (r : ι) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) : 0 ≤ S.J r q b :=
  div_nonneg (sub_nonneg.2 (rpow_le_rpow (h.v_nonneg r hq) (h.v_le_u r q) hb.le)) hb.le

lemma J_pos (h : S.Legal) {r : ι} (hx : 0 < S.x r) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) : 0 < S.J r q b :=
  div_pos (sub_pos.2 (rpow_lt_rpow (h.v_nonneg r hq) (lt_add_of_pos_right _ hx) hb)) hb

lemma J_first (h : S.Legal) (r : ι) (q : ℝ) {b : ℝ} (hb : 0 < b) : S.J (S.first r) q b = S.x (S.first r) ^ b / b := by
  rw [J, h.u_first, h.v_first, zero_rpow hb.ne', sub_zero]

lemma continuousOn_J (h : S.Legal) (r : ι) : ContinuousOn (fun P : ℝ × ℝ => S.J r P.1 P.2) (Set.univ ×ˢ Set.Ioi 0) := by
  intro P hP
  have hb : 0 < P.2 := hP.2
  refine ContinuousAt.continuousWithinAt (ContinuousAt.div (ContinuousAt.sub ?_ ?_) continuousAt_snd hb.ne')
  · exact ((h.continuous_u r).continuousAt.comp continuousAt_fst).rpow continuousAt_snd (Or.inr hb)
  · exact ((h.continuous_v r).continuousAt.comp continuousAt_fst).rpow continuousAt_snd (Or.inr hb)

/-- `J` is the integral of `t ^ (b - 1)` over the ages of the row, as on the page. -/
theorem J_eq_integral (r : ι) (q : ℝ) {b : ℝ} (hb : 0 < b) : S.J r q b = ∫ t in S.v r q..S.u r q, t ^ (b - 1) := by
  rw [integral_rpow (Or.inl (by linarith)), J, sub_add_cancel]

end Rows.Legal

/-! ## The rows of items -/

/-- An item: its gaps in order, whether the last one ended without a failure, and its covariates. -/
structure Item (p : ℕ) where
  gaps : List ℝ
  running : Bool
  z : Fin p → ℝ

/-- What an item must be: the first gap above 0, none below 0, and a last one without a failure above 0. -/
structure Item.Legal (I : Item p) : Prop where
  nonempty : I.gaps ≠ []
  nonneg : ∀ x ∈ I.gaps, 0 ≤ x
  first : 0 < I.gaps.head nonempty
  last : I.running = true → 0 < I.gaps.getLast nonempty

/-- The three kinds of repair. -/
inductive Repair
  | kijimaI
  | kijimaII
  /-- with its memory, `none` for all failures -/
  | ara (m : Option ℕ)

/-- The memory of an ARA is 1 or more. -/
def Repair.Legal : Repair → Prop
  | .ara m => m ≠ some 0
  | _ => True

/-- The age at the start of a row after the gaps `h`, the latest first. -/
def Repair.age : Repair → ℝ → List ℝ → ℝ
  | .kijimaI, q, h => RepairAges.kijimaI q h
  | .kijimaII, q, h => RepairAges.kijimaII q h
  | .ara m, q, h => RepairAges.ara m q h

/-- Its highest power of `q` after `n` failures. -/
def Repair.power : Repair → ℕ → ℕ
  | .kijimaI, n => min 1 n
  | .kijimaII, n => n
  | .ara m, n => reach m n

lemma Repair.power_zero (R : Repair) : R.power 0 = 0 := by
  cases R with
  | ara m => cases m <;> simp [power, reach]
  | _ => simp [power]

/-- The gaps of an item before its row `j`, the latest first. -/
def Item.before (I : Item p) (j : ℕ) : List ℝ := (I.gaps.take j).reverse

lemma Repair.power_pos {R : Repair} (hR : R.Legal) {n : ℕ} (hn : 0 < n) : 0 < R.power n := by
  cases R with
  | kijimaI => exact lt_min one_pos hn
  | kijimaII => exact hn
  | ara m =>
    cases m with
    | none => simpa [power, reach] using hn
    | some k => exact lt_min (Nat.pos_of_ne_zero fun e => hR (by rw [e])) hn

lemma Repair.ageAt {R : Repair} (hR : R.Legal) {h : List ℝ} (H : Before h) (hne : h ≠ []) :
    ∃ a, AgeAt (fun q => R.age q h) (R.power h.length) a := by
  cases R with
  | kijimaI =>
    have : min 1 h.length = 1 := min_eq_left (List.length_pos_iff.2 hne)
    simpa [age, power, this] using repair_age_kijimaI H hne
  | kijimaII => exact repair_age_kijimaII H hne
  | ara m => exact repair_age_ara hR H hne

open Classical in
/-- The rows of the items `I` under the repair `R`. -/
noncomputable def ofItems {κ : Type*} (R : Repair) (I : κ → Item p) : Rows (Σ i, Fin (I i).gaps.length) p where
  x r := (I r.1).gaps[r.2]
  fail r := !((I r.1).running && r.2.1 + 1 == (I r.1).gaps.length)
  z r := (I r.1).z
  v r q := R.age q ((I r.1).before r.2)
  d r := R.power r.2
  a r := if h : ∃ a, AgeAt (fun q => R.age q ((I r.1).before r.2)) (R.power r.2) a then h.choose else 0
  first r := ⟨r.1, 0, (Nat.zero_le _).trans_lt r.2.2⟩

lemma Item.Legal.before {I : Item p} (h : I.Legal) (j : ℕ) : Before (I.before j) := by
  refine ⟨fun x hx => h.nonneg x (List.mem_of_mem_take (List.mem_reverse.1 hx)), fun x hx => ?_⟩
  rw [Item.before, List.getLast?_reverse] at hx
  have e : (I.gaps.take j).head? = some x := hx
  rcases Nat.eq_zero_or_pos j with rfl | hj
  · simp at e
  · rw [List.head?_take, ite_eq_right hj.ne', List.head?_eq_some_head h.nonempty, Option.some.injEq] at e
    exact e ▸ h.first

/-- The rows of legal items are legal, if some item failed and the constant and the covariates are told apart by the items. -/
theorem ofItems_legal {κ : Type*} {R : Repair} (hR : R.Legal) {I : κ → Item p} (h : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length)
    (hz : ∀ θ : ℝ × (Fin p → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0) : (ofItems R I).Legal := by
  have len : ∀ i, 0 < (I i).gaps.length := fun i => List.length_pos_iff.2 (h i).nonempty
  have lenb : ∀ r : Σ i, Fin (I i).gaps.length, ((I r.1).before r.2).length = r.2 := fun r => by
    simp [Item.before, r.2.2.le]
  have first_fails : ∀ r : Σ i, Fin (I i).gaps.length, 0 < r.2.1 → (ofItems R I).fail ((ofItems R I).first r) = true := fun r hr => by
    have := r.2.2
    simp only [ofItems, Bool.not_eq_true', Bool.and_eq_false_iff, beq_eq_false_iff_ne]
    right; omega
  refine ⟨fun r => (h r.1).nonneg _ (List.getElem_mem _), fun r hr => ?_, fun r => ?_, fun r => R.power_zero, fun r hr => ?_,
    fun r hr => ?_, fun r => rfl, fun r hr => ?_, ?_, fun θ hθ => hz θ fun i => hθ ⟨i, 0, len i⟩⟩
  · simp only [ofItems, Bool.not_eq_false', Bool.and_eq_true, beq_iff_eq] at hr
    have := (h r.1).last hr.1
    rw [List.getLast_eq_getElem] at this
    have e : (r.2 : ℕ) = (I r.1).gaps.length - 1 := by omega
    simpa [ofItems, e] using this
  · have := (h r.1).first
    rw [List.head_eq_getElem] at this
    simpa [ofItems] using this
  · have h0 : (r.2 : ℕ) = 0 := by
      by_contra hne
      exact absurd hr (R.power_pos hR (Nat.pos_of_ne_zero hne)).ne'
    refine ⟨?_, fun q => ?_⟩
    · obtain ⟨i, j⟩ := r
      simp only [ofItems]
      congr 1
      exact Fin.ext h0.symm
    · simp only [ofItems, h0, Item.before, List.take_zero, List.reverse_nil]
      cases R <;> simp [Repair.age, RepairAges.kijimaI, RepairAges.kijimaII, RepairAges.ara]
  · have hj : 0 < (r.2 : ℕ) := Nat.pos_of_ne_zero fun e => by
      simp only [ofItems, e, R.power_zero, lt_irrefl] at hr
    refine ⟨?_, first_fails r hj⟩
    have key := R.ageAt hR ((h r.1).before r.2) (fun e => by have := lenb r; rw [e] at this; simp at this; omega)
    rw [lenb] at key
    simp only [ofItems, dite_eq_left key]
    exact key.choose_spec
  · rcases Nat.eq_zero_or_pos (r.2 : ℕ) with e | e
    · have : (ofItems R I).first r = r := by
        obtain ⟨i, j⟩ := r
        simp only [ofItems]
        congr 1
        exact Fin.ext e.symm
      rw [this]; exact hr
    · exact first_fails r e
  · obtain ⟨i, hi⟩ := hf
    refine ⟨⟨i, 0, len i⟩, ?_⟩
    simp only [ofItems, Bool.not_eq_true', Bool.and_eq_false_iff, beq_eq_false_iff_ne]
    rcases hi with hi | hi
    · exact Or.inl hi
    · right; omega

#print axioms ofItems_legal
#print axioms Rows.Legal.J_eq_integral

end Surpyval.RepairRows
