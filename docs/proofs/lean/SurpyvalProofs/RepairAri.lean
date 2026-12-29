import SurpyvalProofs.RepairNone

/-!
# Imperfect repair: ARI (`docs/proofs/repair.rst`, Theorem 12), the likelihood and its bounds

The baseline intensity is `e ^ η φ_b(t)`: `t ^ (b - 1)` for a power law (`Base.power`; Crow-AMSAA, and Duane with `b` its `α`), and
`e ^ (b t)` for Cox-Lewis (`Base.coxLewis`). A row runs from the age `lo` to `hi`, the times since the item was new; `hist` are the failures
before it that the memory reaches, the latest first; `inten` is `I` of the page with `s = 1 - ρ`.
-/

open Finset Real Filter Topology MeasureTheory

namespace Surpyval.RepairAri

open RepairRows

/-- The two baselines. -/
inductive Base
  | power
  | coxLewis

/-- `φ_b(t)`. -/
noncomputable def Base.φ : Base → ℝ → ℝ → ℝ
  | .power, b, t => t ^ (b - 1)
  | .coxLewis, b, t => exp (b * t)

/-- The scale on which an item's last age is compared: its log for a power law, and itself for Cox-Lewis. -/
noncomputable def Base.scale : Base → ℝ → ℝ
  | .power, t => log t
  | .coxLewis, t => t

/-- The shapes that the baseline can have. -/
def Base.shapes : Base → Set ℝ
  | .power => Set.Ioi 0
  | .coxLewis => Set.univ

/-- The rows of a sample. -/
structure Rows (ι : Type*) (p : ℕ) where
  lo : ι → ℝ
  hi : ι → ℝ
  hist : ι → List ℝ
  fail : ι → Bool
  z : ι → Fin p → ℝ
  /-- the first row of the same item, -/
  first : ι → ι
  /-- and its last row of a length above 0 -/
  last : ι → ι

/-- `I` of the page. -/
noncomputable def inten (φ : ℝ → ℝ) (s : ℝ) (hist : List ℝ) (t : ℝ) : ℝ :=
  φ t - (1 - s) * ∑ j ∈ range hist.length, s ^ j * φ (hist.getD j 0)

variable {ι : Type*} {p : ℕ}

namespace Rows

/-- What the page takes for granted. -/
structure Legal (S : Rows ι p) : Prop where
  lo_nonneg : ∀ r, 0 ≤ S.lo r
  lo_le : ∀ r, S.lo r ≤ S.hi r
  /-- an item's first row runs from 0, and its first gap is above 0 -/
  first_lo : ∀ r, S.lo (S.first r) = 0 ∧ 0 < S.hi (S.first r) ∧ S.hist (S.first r) = []
  /-- every other row starts at a failure, which is at an age above 0 -/
  start : ∀ r, S.first r = r ∨ 0 < S.lo r
  /-- the failures before a row are at ages above 0, and none after its start -/
  before : ∀ r, ∀ t ∈ S.hist r, 0 < t ∧ t ≤ S.lo r
  last_len : ∀ r, S.lo (S.last r) < S.hi (S.last r)
  /-- no row of the item ends later -/
  last_hi : ∀ r, S.hi r ≤ S.hi (S.last r)
  same : ∀ r, S.z (S.first r) = S.z r ∧ S.z (S.last r) = S.z r
  some_fail : ∃ r, S.fail r = true
  rank : ∀ θ : ℝ × (Fin p → ℝ), (∀ r, θ.1 + S.z r ⬝ᵥ θ.2 = 0) → θ = 0

/-- `η` of the page. -/
def eta (S : Rows ι p) (θ : ℝ × (Fin p → ℝ)) (r : ι) : ℝ := θ.1 + S.z r ⬝ᵥ θ.2

/-- What the row adds to the integral `E` of its item: that of `I`, where it is above 0. -/
noncomputable def risk (S : Rows ι p) (B : Base) (r : ι) (s b : ℝ) : ℝ := ∫ t in S.lo r..S.hi r, max (inten (B.φ b) s (S.hist r) t) 0

variable [Fintype ι]

/-- `L` of the page, where the intensity is above 0 at every failure. -/
noncomputable def logLik (S : Rows ι p) (B : Base) (s b : ℝ) (θ : ℝ × (Fin p → ℝ)) : ℝ :=
  (∑ r, if S.fail r then S.eta θ r + log (inten (B.φ b) s (S.hist r) (S.hi r)) else 0) - ∑ r, exp (S.eta θ r) * S.risk B r s b

/-- The parameters at which the likelihood is above 0: `s` from 0 to 1, a shape of `Sh`, and an intensity above 0 at every failure. (At the
others `L` is `-∞`.) -/
def Dom (S : Rows ι p) (B : Base) (Sh : Set ℝ) : Set (ℝ × ℝ × (ℝ × (Fin p → ℝ))) :=
  {P | P.1 ∈ Set.Icc (0 : ℝ) 1 ∧ P.2.1 ∈ Sh ∧ ∀ r, S.fail r = true → 0 < inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r)}

/-- There is a highest point. -/
def HasBest (S : Rows ι p) (B : Base) (Sh : Set ℝ) : Prop :=
  ∃ P ∈ S.Dom B Sh, ∀ P' ∈ S.Dom B Sh, S.logLik B P'.1 P'.2.1 P'.2.2 ≤ S.logLik B P.1 P.2.1 P.2.2

/-- The covariates separate. -/
def Separates (S : Rows ι p) : Prop :=
  ∃ θ, (∀ r, S.fail r = true → S.eta θ r = 0) ∧ (∀ r, S.eta θ r ≤ 0) ∧ ∃ r, S.eta θ r < 0

/-- Condition 2 of Theorem 12 is about this: every failure is at its item's last age `M`, and some `(α, γ)` has `log M = α + γ ⬝ z` (`M` itself for
Cox-Lewis) for every item with a failure, and no less for any item. -/
def AllLast (S : Rows ι p) (B : Base) : Prop :=
  (∀ r, S.fail r = true → S.hi r = S.hi (S.last r)) ∧
    ∃ θ, (∀ r, S.fail r = true → B.scale (S.hi (S.last r)) = S.eta θ r) ∧ ∀ r, B.scale (S.hi (S.last r)) ≤ S.eta θ r

end Rows

variable {S : Rows ι p} {B : Base}

/-! ## The intensity -/

lemma Base.φ_pos (B : Base) (b : ℝ) {t : ℝ} (ht : 0 < t) : 0 < B.φ b t := by
  cases B
  · exact rpow_pos_of_pos ht _
  · exact exp_pos _

lemma Base.φ_nonneg (B : Base) (b : ℝ) {t : ℝ} (ht : 0 ≤ t) : 0 ≤ B.φ b t := by
  cases B
  · exact rpow_nonneg ht _
  · exact (exp_pos _).le

lemma getD_mem {l : List ℝ} {j : ℕ} (hj : j ∈ range l.length) : l.getD j 0 ∈ l := by
  rw [List.getD_eq_getElem _ _ (mem_range.1 hj)]; exact List.getElem_mem _

/-- What is taken off is never below 0. -/
lemma inten_le {φ : ℝ → ℝ} {s : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) {hist : List ℝ} (hφ : ∀ t ∈ hist, 0 ≤ φ t) (t : ℝ) : inten φ s hist t ≤ φ t := by
  refine sub_le_self _ (mul_nonneg (by linarith [hs.2]) (sum_nonneg fun j hj => mul_nonneg (pow_nonneg hs.1 j) (hφ _ (getD_mem hj))))

/-- It is at most the highest of the baseline at the failures: the weights `(1 - s) s ^ j` add up to 1 at most. -/
lemma le_inten {φ : ℝ → ℝ} {s : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) {hist : List ℝ} {m : ℝ} (hm : 0 ≤ m) (hφ : ∀ t ∈ hist, φ t ≤ m) (t : ℝ) :
    φ t - m ≤ inten φ s hist t := by
  have h1 : ∑ j ∈ range hist.length, s ^ j * φ (hist.getD j 0) ≤ (∑ j ∈ range hist.length, s ^ j) * m := by
    rw [sum_mul]; exact sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (hφ _ (getD_mem hj)) (pow_nonneg hs.1 j)
  have h2 : (1 - s) * ∑ j ∈ range hist.length, s ^ j ≤ 1 := by
    rw [mul_neg_geom_sum]; linarith [pow_nonneg hs.1 hist.length]
  have h3 := mul_le_mul_of_nonneg_left h1 (show 0 ≤ 1 - s by linarith [hs.2])
  have h4 := mul_le_mul_of_nonneg_right h2 hm
  rw [inten]
  linarith

lemma inten_one (φ : ℝ → ℝ) (hist : List ℝ) (t : ℝ) : inten φ 1 hist t = φ t := by simp [inten]

lemma inten_nil (φ : ℝ → ℝ) (s t : ℝ) : inten φ s [] t = φ t := by simp [inten]

namespace Rows.Legal

lemma hi_pos (h : S.Legal) (r : ι) : 0 < S.hi r := by
  rcases h.start r with e | e
  · have := (h.first_lo r).2.1; rwa [e] at this
  · exact e.trans_le (h.lo_le r)

lemma hist_nonneg (h : S.Legal) (r : ι) (b : ℝ) : ∀ t ∈ S.hist r, 0 ≤ B.φ b t := fun t ht => (B.φ_pos b (h.before r t ht).1).le

lemma φ_there (h : S.Legal) (r : ι) {b : ℝ} (hb : b ∈ B.shapes) : IntervalIntegrable (B.φ b) volume (S.lo r) (S.hi r) := by
  cases B
  · exact intervalIntegral.intervalIntegrable_rpow' (by have : (0 : ℝ) < b := hb; linarith)
  · exact (by fun_prop : Continuous fun t => exp (b * t)).intervalIntegrable _ _

lemma risk_there (h : S.Legal) (r : ι) {b : ℝ} (hb : b ∈ B.shapes) (s : ℝ) :
    IntervalIntegrable (fun t => max (inten (B.φ b) s (S.hist r) t) 0) volume (S.lo r) (S.hi r) := by
  have h1 : IntervalIntegrable (inten (B.φ b) s (S.hist r)) volume (S.lo r) (S.hi r) := (h.φ_there r hb).sub intervalIntegrable_const
  exact ⟨h1.1.pos_part, h1.2.pos_part⟩

lemma risk_nonneg (h : S.Legal) (r : ι) (s b : ℝ) : 0 ≤ S.risk B r s b :=
  intervalIntegral.integral_nonneg (h.lo_le r) fun _ _ => le_max_right _ _

/-- A row takes off at most what the baseline alone would. -/
lemma risk_le (h : S.Legal) (r : ι) {s b : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) (hb : b ∈ B.shapes) :
    S.risk B r s b ≤ ∫ t in S.lo r..S.hi r, B.φ b t :=
  intervalIntegral.integral_mono_on (h.lo_le r) (h.risk_there r hb s) (h.φ_there r hb) fun t ht =>
    max_le (inten_le hs (h.hist_nonneg r b) t) (B.φ_nonneg b ((h.lo_nonneg r).trans ht.1))

lemma risk_first (h : S.Legal) (r : ι) (s b : ℝ) : S.risk B (S.first r) s b = ∫ t in (0 : ℝ)..S.hi (S.first r), B.φ b t := by
  obtain ⟨h1, h2, h3⟩ := h.first_lo r
  rw [Rows.risk, h1, h3]
  refine intervalIntegral.integral_congr fun t ht => ?_
  rw [Set.uIcc_of_le h2.le] at ht
  show max (inten _ _ _ _) 0 = _
  rw [inten_nil]
  exact max_eq_left (B.φ_nonneg b ht.1)

lemma eta_first (h : S.Legal) (θ : ℝ × (Fin p → ℝ)) (r : ι) : S.eta θ (S.first r) = S.eta θ r := by rw [Rows.eta, Rows.eta, (h.same r).1]

lemma eta_last (h : S.Legal) (θ : ℝ × (Fin p → ℝ)) (r : ι) : S.eta θ (S.last r) = S.eta θ r := by rw [Rows.eta, Rows.eta, (h.same r).2]

end Rows.Legal

/-- The integral of the baseline: `(u ^ b - v ^ b) / b` or `(e ^ (b u) - e ^ (b v)) / b`. -/
lemma φ_integral {b : ℝ} (hb : b ∈ B.shapes) (h0 : b ≠ 0) (v u : ℝ) :
    ∫ t in v..u, B.φ b t = (match B with | .power => u ^ b - v ^ b | .coxLewis => exp (b * u) - exp (b * v)) / b := by
  cases B
  · have hb : (0 : ℝ) < b := hb
    show ∫ t in v..u, t ^ (b - 1) = _
    rw [integral_rpow (Or.inl (by linarith)), sub_add_cancel]
  · show ∫ t in v..u, exp (b * t) = _
    rw [intervalIntegral.integral_comp_mul_left (fun t => exp t) h0, integral_exp, smul_eq_mul]
    field_simp

/-! ## The likelihood as a sum over the rows of a sample seen already

Three samples of `RepairRows` with the same failures and covariates, in which each row stands alone and starts from new, carry the parts of the proof
that are about covariates. -/

/-- Rows that each stand alone, with the gaps `x`. -/
def alone (S : Rows ι p) (x : ι → ℝ) : RepairRows.Rows ι p where
  x := x
  fail := S.fail
  z := S.z
  v _ _ := 0
  d _ := 0
  a _ := 0
  first r := r

lemma alone_legal (h : S.Legal) {x : ι → ℝ} (hx : ∀ r, 0 < x r) : (alone S x).Legal where
  x_nonneg r := (hx r).le
  running r _ := hx r
  first_pos := hx
  first_new _ := rfl
  start _ _ := ⟨rfl, fun _ => rfl⟩
  later _ hr := absurd hr (lt_irrefl 0)
  same _ := rfl
  fails _ hr := hr
  some_fail := h.some_fail
  rank := h.rank

lemma alone_untied {x : ι → ℝ} (hx : ∀ r, 0 < x r) : ¬(alone S x).Tied := fun ⟨r, _, h⟩ => (hx r).ne' h

lemma alone_eta (x : ι → ℝ) (θ : ℝ × (Fin p → ℝ)) (r : ι) : RepairRows.eta (alone S x) θ r = S.eta θ r := rfl

lemma alone_separates (x : ι → ℝ) : (alone S x).Separates ↔ S.Separates := Iff.rfl

lemma alone_u (x : ι → ℝ) (r : ι) (q : ℝ) : (alone S x).u r q = x r := by simp [RepairRows.Rows.u, alone]

variable [Fintype ι]

/-- A row of its item weighs on each row of it. -/
lemma sum_share (h : S.Legal) {R : ι → ι} (hR : ∀ r, S.z (R r) = S.z r) (s b : ℝ) (θ : ℝ × (Fin p → ℝ)) :
    ∑ r, exp (S.eta θ r) * (S.risk B (R r) s b / Fintype.card ι) ≤ ∑ r, exp (S.eta θ r) * S.risk B r s b := by
  set T := ∑ r, exp (S.eta θ r) * S.risk B r s b
  have t0 : ∀ r, 0 ≤ exp (S.eta θ r) * S.risk B r s b := fun r => mul_nonneg (exp_pos _).le (h.risk_nonneg r s b)
  obtain ⟨r₀, -⟩ := h.some_fail
  have hn : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.2 ⟨r₀⟩
  calc _ ≤ ∑ _r : ι, T / Fintype.card ι := by
        refine sum_le_sum fun r _ => ?_
        have h1 := single_le_sum (f := fun r => exp (S.eta θ r) * S.risk B r s b) (fun r _ => t0 r) (mem_univ (R r))
        have e : S.eta θ (R r) = S.eta θ r := by rw [Rows.eta, Rows.eta, hR r]
        simp only [e] at h1
        rw [← mul_div_assoc]
        gcongr
    _ = T := by rw [sum_const, card_univ, nsmul_eq_mul]; field_simp

end Surpyval.RepairAri
