import SurpyvalProofs.OffsetsMixturesNoMemory

/-!
# A Gompertz with an offset

Theorem 2 (b) of `docs/proofs/offsets_mixtures.rst` for a Gompertz on exact failures and units still running, with any late
entry. The hazard at the time `w` since the offset is `rate * e^(shape * w)`, the shape any number, as in the package. In terms
of the age `x` it is `B e^(shape * x)` with `B = rate * e^(-shape * γ)` (`atBirth`): with the shape and `B` held the offset
says only when the hazard starts, and a later one takes hazard away.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesGompertz

open GeneralBest OffsetsMixturesHeld OffsetsMixturesNoMemory

/-- `∫₀ʷ e^(a t) dt`. -/
noncomputable def grown (a w : ℝ) : ℝ := if a = 0 then w else (exp (a * w) - 1) / a

/-- The cumulative hazard (`Gompertz.Hf`), 0 up to the offset. -/
noncomputable def gomH (a rate w : ℝ) : ℝ := if w ≤ 0 then 0 else rate * grown a w

/-- What a row adds: a failure at `x` or a unit still running at `x`, that entered at `l`. The log of the hazard at the
failure, less the cumulative hazard since the entry. -/
noncomputable def gomRow (a rate : ℝ) (r : WinRow) (γ : ℝ) : ℝ :=
  r.n * match r.seen with
    | .failedAt x => log rate + a * (x - γ) - (gomH a rate (x - γ) - byStart (fun x => gomH a rate (x - γ)) r.l)
    | .running x => -(gomH a rate (x - γ) - byStart (fun x => gomH a rate (x - γ)) r.l)
    | _ => 0

/-- The rows: failures from `x₁` on and units still running, that entered before their age or at no age. -/
def FitsGom (x₁ : ℝ) (r : WinRow) : Prop :=
  0 < r.n ∧ match r.seen with
    | .failedAt x => x₁ ≤ x ∧ r.l < x
    | .running x => r.l ≤ x
    | _ => False

/-- The slope of `rise a` is `e^(a x)`: how much hazard an age brings, for `B = 1`. -/
noncomputable def rise (a x : ℝ) : ℝ := if a = 0 then x else exp (a * x) / a

lemma rise_strictMono (a : ℝ) : StrictMono (rise a) := by
  unfold rise
  split_ifs with h
  · exact strictMono_id
  · refine strictMono_of_hasDerivAt_pos (f' := fun x => exp (a * x)) (fun x => ?_) fun x => exp_pos _
    exact ((((hasDerivAt_id x).const_mul a).exp).div_const a).congr_deriv (by simp only [id]; field_simp)

/-- The hazard of the time from the offset to `x`, in terms of the hazard at birth. -/
lemma gomH_is (a rate x γ : ℝ) : gomH a rate (x - γ) = rate * exp (-(a * γ)) * (rise a (max x γ) - rise a γ) := by
  unfold gomH rise grown
  by_cases ha : a = 0
  · simp only [ha, ite_true, zero_mul, neg_zero, exp_zero, mul_one]
    split_ifs with h
    · rw [max_eq_right (by linarith)]; ring
    · rw [max_eq_left (by linarith)]
  · simp only [ha, ite_false]
    split_ifs with h
    · rw [max_eq_right (by linarith)]; ring
    · rw [max_eq_left (by linarith), show a * (x - γ) = a * x + -(a * γ) by ring, exp_add]
      have : exp (-(a * γ)) * exp (a * γ) = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
      field_simp
      linear_combination rate * this

/-- A row with the shape `a` and the hazard at birth `B`. -/
noncomputable def birthRow (a B : ℝ) (r : WinRow) (γ : ℝ) : ℝ :=
  r.n * match r.seen with
    | .failedAt x => log B + a * x - B * (rise a x - rise a (start r.l γ))
    | .running x => -(B * (rise a (max x γ) - rise a (start r.l γ)))
    | _ => 0

lemma gomRow_is {a rate x₁ γ : ℝ} (hr : 0 < rate) {r : WinRow} (h : FitsGom x₁ r) (hγ : γ ≤ x₁) :
    gomRow a rate r γ = birthRow a (rate * exp (-(a * γ))) r γ := by
  obtain ⟨seen, n, l, u⟩ := r
  obtain ⟨-, h⟩ := h
  have e : byStart (fun x => gomH a rate (x - γ)) l =
      rate * exp (-(a * γ)) * (rise a (start l γ) - rise a γ) := by
    cases l with
    | bot => simp [byStart, start]
    | coe l => exact gomH_is a rate l γ
  cases seen with
  | failedAt x =>
    have hx : γ ≤ x := hγ.trans h.1
    simp only [gomRow, birthRow]
    rw [e, gomH_is, max_eq_left hx, log_mul hr.ne' (exp_ne_zero _), log_exp]; ring
  | running x =>
    simp only [gomRow, birthRow]
    rw [e, gomH_is]; ring
  | failedBy x => exact h.elim
  | failedBetween p q => exact h.elim

/-- With the shape and the hazard at birth held a row never falls as the offset rises to `x₁`; a unit whose hazard starts later
adds strictly more. -/
lemma birthRow_rises {a B x₁ : ℝ} (hB : 0 < B) {r : WinRow} (h : FitsGom x₁ r) {γ γ' : ℝ} (hγ : γ ≤ γ') :
    birthRow a B r γ ≤ birthRow a B r γ' ∧
      (start r.l γ < start r.l γ' → (∀ x, r.seen = .running x → γ' ≤ x) → birthRow a B r γ < birthRow a B r γ') := by
  obtain ⟨seen, n, l, u⟩ := r
  obtain ⟨hn, h⟩ := h
  have hs := (rise_strictMono a).monotone (start_mono l hγ)
  cases seen with
  | failedAt x =>
    refine ⟨mul_le_mul_of_nonneg_left ?_ (le_of_lt hn), fun hlt _ => mul_lt_mul_of_pos_left ?_ hn⟩
    · simp only at hs ⊢; nlinarith
    · have := rise_strictMono a hlt
      simp only at this ⊢; nlinarith
  | running x =>
    have key : rise a (max x γ') - rise a (start l γ') ≤ rise a (max x γ) - rise a (start l γ) := by
      rcases le_total γ' x with h1 | h1
      · rw [max_eq_left h1, max_eq_left (hγ.trans h1)]; linarith
      · have h2 : start l γ' = γ' := by
          cases l with
          | bot => rfl
          | coe l => exact max_eq_right ((WithBot.coe_le_coe.mp h).trans h1)
        have h3 : start l γ ≤ max x γ := start_le (le_trans h (WithBot.coe_le_coe.mpr (le_max_left _ _))) (le_max_right _ _)
        have := (rise_strictMono a).monotone h3
        rw [h2, max_eq_right h1]; linarith
    refine ⟨mul_le_mul_of_nonneg_left (by simp only; nlinarith) (le_of_lt hn), fun hlt hx => mul_lt_mul_of_pos_left ?_ hn⟩
    have h1 := hx x rfl
    have := rise_strictMono a hlt
    simp only at this ⊢
    rw [max_eq_left h1, max_eq_left (hγ.trans h1)]; nlinarith
  | failedBy x => exact h.elim
  | failedBetween p q => exact h.elim

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of a Gompertz with the offset `γ` at `θ = (shape, rate)`. -/
noncomputable def gomLik (rows : ι → WinRow) (γ : ℝ) (θ : ℝ × ℝ) : ℝ := ∑ i, gomRow θ.1 θ.2 (rows i) γ

/-- The same in the shape and the hazard at birth. -/
noncomputable def birthLik (rows : ι → WinRow) (γ : ℝ) (θ : ℝ × ℝ) : ℝ := ∑ i, birthRow θ.1 θ.2 (rows i) γ

/-- The parameters: any shape, a rate above 0. -/
def shapes : Set (ℝ × ℝ) := {θ | 0 < θ.2}

/-- From the rate to the hazard at birth, with the offset `γ` held. -/
noncomputable def atBirth (γ : ℝ) : ℝ × ℝ ≃ₜ ℝ × ℝ where
  toFun θ := (θ.1, θ.2 * exp (-(θ.1 * γ)))
  invFun θ := (θ.1, θ.2 * exp (θ.1 * γ))
  left_inv θ := by ext <;> simp [mul_assoc, ← exp_add]
  right_inv θ := by ext <;> simp [mul_assoc, ← exp_add]
  continuous_toFun := by fun_prop
  continuous_invFun := by fun_prop

/-- The same for the offset and the parameters together. -/
noncomputable def allAtBirth : ℝ × (ℝ × ℝ) ≃ₜ ℝ × (ℝ × ℝ) where
  toFun q := (q.1, (q.2.1, q.2.2 * exp (-(q.2.1 * q.1))))
  invFun q := (q.1, (q.2.1, q.2.2 * exp (q.2.1 * q.1)))
  left_inv q := by ext <;> simp [mul_assoc, ← exp_add]
  right_inv q := by ext <;> simp [mul_assoc, ← exp_add]
  continuous_toFun := by fun_prop
  continuous_invFun := by fun_prop

lemma atBirth_shapes (γ : ℝ) : atBirth γ ⁻¹' shapes = shapes := by
  ext θ; exact mul_pos_iff_of_pos_right (exp_pos _)

lemma allAtBirth_shapes (x₁ : ℝ) : allAtBirth ⁻¹' (Iic x₁ ×ˢ shapes) = Iic x₁ ×ˢ shapes := by
  ext q; exact and_congr Iff.rfl (mul_pos_iff_of_pos_right (exp_pos _))

lemma mem_atBirth {γ : ℝ} {θ : ℝ × ℝ} (h : θ ∈ shapes) : atBirth γ θ ∈ shapes := by
  have := (atBirth_shapes γ).symm ▸ h; exact this

variable {rows : ι → WinRow} {x₁ : ℝ}

lemma gomLik_is (h : ∀ i, FitsGom x₁ (rows i)) {γ : ℝ} (hγ : γ ≤ x₁) {θ : ℝ × ℝ} (hθ : θ ∈ shapes) :
    gomLik rows γ θ = birthLik rows γ (atBirth γ θ) := Finset.sum_congr rfl fun i _ => gomRow_is hθ (h i) hγ

lemma birthLik_mono (h : ∀ i, FitsGom x₁ (rows i)) : ∀ θ ∈ shapes, MonotoneOn (fun γ => birthLik rows γ θ) (Iic x₁) :=
  fun _ hθ _ _ _ _ hle => Finset.sum_le_sum fun i _ => (birthRow_rises hθ (h i) hle).1

lemma birthLik_low (h : ∀ i, FitsGom x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) {θ : ℝ × ℝ} (hθ : θ ∈ shapes) {γ : ℝ}
    (hγ : γ < x₁) : birthLik rows γ θ < birthLik rows x₁ θ := by
  obtain ⟨i, hi⟩ := h1
  refine Finset.sum_lt_sum (fun j _ => (birthRow_rises hθ (h j) hγ.le).1) ⟨i, Finset.mem_univ _, ?_⟩
  refine (birthRow_rises hθ (h i) hγ.le).2 ?_ fun x hx => by rw [hi] at hx; cases hx
  have hf := (h i).2
  rw [hi] at hf
  have hl := hf.2
  cases hr' : (rows i).l with
  | bot => exact hγ
  | coe l =>
    rw [hr'] at hl
    have : l < x₁ := WithBot.coe_lt_coe.mp hl
    simp only [start, max_eq_right this.le]; exact max_lt this hγ

/-- **Theorem 2 (b)** of offsets_mixtures.rst for a Gompertz: the highest point. For every member of the family there is one
with the offset `x₁` and the same shape that is at least as good; there is a highest point exactly where the family without
an offset has one on the ages less `x₁` (the offset held there); and it is that one. -/
theorem gompertz_offset_first (h : ∀ i, FitsGom x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) :
    (∀ γ ≤ x₁, ∀ a rate, 0 < rate → ∃ rate', 0 < rate' ∧ gomLik rows γ (a, rate) ≤ gomLik rows x₁ (a, rate')) ∧
    ((∃ q, Highest (both (gomLik rows)) (Iic x₁ ×ˢ shapes) q) ↔ ∃ θ, Highest (gomLik rows x₁) shapes θ) ∧
    (∀ γ θ, Highest (both (gomLik rows)) (Iic x₁ ×ˢ shapes) (γ, θ) ↔ γ = x₁ ∧ Highest (gomLik rows x₁) shapes θ) := by
  have hm := birthLik_mono h
  -- the member with the offset `x₁` that has the same hazard at birth
  have move {γ : ℝ} (hγ : γ ≤ x₁) {θ : ℝ × ℝ} (hθ : θ ∈ shapes) : ∃ rate', 0 < rate' ∧
      gomLik rows γ θ ≤ gomLik rows x₁ (θ.1, rate') ∧ (γ < x₁ → gomLik rows γ θ < gomLik rows x₁ (θ.1, rate')) := by
    have hB := mem_atBirth (γ := γ) hθ
    have h2 : (atBirth x₁).symm (atBirth γ θ) ∈ shapes := by
      rw [← atBirth_shapes x₁]; change atBirth x₁ _ ∈ shapes; rwa [Homeomorph.apply_symm_apply]
    refine ⟨((atBirth x₁).symm (atBirth γ θ)).2, h2, ?_⟩
    have e : gomLik rows x₁ (θ.1, ((atBirth x₁).symm (atBirth γ θ)).2) = birthLik rows x₁ (atBirth γ θ) := by
      have := gomLik_is h le_rfl h2
      rw [Homeomorph.apply_symm_apply] at this; exact this
    rw [e, gomLik_is h hγ hθ]
    exact ⟨hm _ hB hγ (mem_Iic.mpr le_rfl) hγ, fun hlt => birthLik_low h h1 hB hlt⟩
  have iff (γ : ℝ) (θ : ℝ × ℝ) : Highest (both (gomLik rows)) (Iic x₁ ×ˢ shapes) (γ, θ) ↔
      γ = x₁ ∧ Highest (gomLik rows x₁) shapes θ := by
    constructor
    · rintro ⟨hq, ht⟩
      obtain ⟨rate', hr', -, hlt⟩ := move hq.1 hq.2
      obtain rfl : γ = x₁ := by
        by_contra hne
        exact absurd (ht (x₁, (θ.1, rate')) ⟨mem_Iic.mpr le_rfl, hr'⟩) (not_le.mpr (hlt (lt_of_le_of_ne hq.1 hne)))
      exact ⟨rfl, hq.2, fun θ' h' => ht (γ, θ') ⟨hq.1, h'⟩⟩
    · rintro ⟨rfl, hq, ht⟩
      refine ⟨⟨mem_Iic.mpr le_rfl, hq⟩, fun q hq' => ?_⟩
      obtain ⟨rate', hr', hle, -⟩ := move hq'.1 hq'.2
      exact hle.trans (ht (q.2.1, rate') hr')
  refine ⟨fun γ hγ a rate hr => ?_, ⟨?_, ?_⟩, iff⟩
  · obtain ⟨r', h', hle, -⟩ := move hγ (θ := (a, rate)) hr
    exact ⟨r', h', hle⟩
  · rintro ⟨⟨γ, θ⟩, hq⟩; exact ⟨θ, ((iff γ θ).mp hq).2⟩
  · rintro ⟨θ, hθ⟩; exact ⟨(x₁, θ), (iff x₁ θ).mpr ⟨rfl, hθ⟩⟩

lemma top_congr {X : Type*} [TopologicalSpace X] {F G : X → ℝ} {T : Set X} {x : X} (h : ∀ y ∈ T, F y = G y) :
    IsTopOf F T x ↔ IsTopOf G T x := by
  constructor <;> rintro ⟨hx, ht⟩ <;> refine ⟨hx, ht.mono fun y hy hyT => ?_⟩
  · rw [← h y hyT, ← h x hx]; exact hy hyT
  · rw [h y hyT, h x hx]; exact hy hyT

lemma top_birth (h : ∀ i, FitsGom x₁ (rows i)) {γ : ℝ} (hγ : γ ≤ x₁) {θ : ℝ × ℝ} :
    IsTopOf (gomLik rows γ) shapes θ ↔ IsTopOf (birthLik rows γ) shapes (atBirth γ θ) := by
  rw [← isTopOf_homeo (atBirth γ), atBirth_shapes]
  exact top_congr fun θ hθ => gomLik_is h hγ hθ

lemma top_all_birth (h : ∀ i, FitsGom x₁ (rows i)) {q : ℝ × (ℝ × ℝ)} :
    IsTopOf (both (gomLik rows)) (Iic x₁ ×ˢ shapes) q ↔ IsTopOf (both (birthLik rows)) (Iic x₁ ×ˢ shapes) (allAtBirth q) := by
  rw [← isTopOf_homeo allAtBirth, allAtBirth_shapes]
  exact top_congr fun q hq => gomLik_is h hq.1 hq.2

/-- **Theorem 2 (b)** for a Gompertz: the peaks. If some row without a late entry is a failure or a unit seen running at `x₁` or
later, the peaks are those of the family without an offset on the ages less `x₁`, and no others. -/
theorem gompertz_offset_peaks (h : ∀ i, FitsGom x₁ (rows i)) (hs : ∃ i, (rows i).Says x₁) {γ : ℝ} {θ : ℝ × ℝ} :
    IsTopOf (both (gomLik rows)) (Iic x₁ ×ˢ shapes) (γ, θ) ↔ γ = x₁ ∧ IsTopOf (gomLik rows x₁) shapes θ := by
  rw [top_all_birth h]
  change IsTopOf (both (birthLik rows)) (Iic x₁ ×ˢ shapes) (γ, atBirth γ θ) ↔ _
  rw [peaks_at_first (S := shapes) fun θ hθ γ hγ γ' hγ' hlt => ?_]
  · constructor
    · rintro ⟨rfl, ht⟩; exact ⟨rfl, (top_birth h le_rfl).mpr ht⟩
    · rintro ⟨rfl, ht⟩; exact ⟨rfl, (top_birth h le_rfl).mp ht⟩
  · obtain ⟨i, hl, hsay⟩ := hs
    refine Finset.sum_lt_sum (fun j _ => (birthRow_rises hθ (h j) hlt.le).1) ⟨i, Finset.mem_univ _, ?_⟩
    refine (birthRow_rises hθ (h i) hlt.le).2 (by rw [hl]; exact hlt) fun x hx => ?_
    rw [hx] at hsay; exact (mem_Iic.mp hγ').trans hsay

/-- **Theorem 2 (b)** for a Gompertz: every unit entered late, none before `e`. Then the likelihood is level in the offset up to
`e` with the shape and the hazard at birth held, and lower than at `x₁` (`gompertz_offset_lower`); and where the family has a peak with such an offset
held, it is a local maximum in all three, and so is the same law at every other offset before `e`. -/
theorem gompertz_offset_level {e : ℝ} (h : ∀ i, FitsGom x₁ (rows i)) (he : ∀ i, (e : WithBot ℝ) ≤ (rows i).l) (hx : e ≤ x₁) :
    (∀ γ ≤ e, ∀ a B, 0 < B → gomLik rows γ (a, B * exp (a * γ)) = gomLik rows e (a, B * exp (a * e))) ∧
      ∀ γ < e, ∀ a B, IsTopOf (gomLik rows γ) shapes (a, B * exp (a * γ)) →
        ∀ γ' < e, IsTopOf (both (gomLik rows)) (Iic x₁ ×ˢ shapes) (γ', (a, B * exp (a * γ'))) := by
  have back (γ a B : ℝ) : atBirth γ (a, B * exp (a * γ)) = (a, B) := (atBirth γ).right_inv (a, B)
  have level : ∀ γ ≤ e, ∀ θ : ℝ × ℝ, birthLik rows γ θ = birthLik rows e θ := by
    intro γ hγ θ
    refine Finset.sum_congr rfl fun i _ => ?_
    have hl := he i
    have hf := (h i).2
    have e1 : start (rows i).l γ = start (rows i).l e := by
      cases hr' : (rows i).l with
      | bot => rw [hr'] at hl; simp at hl
      | coe l =>
        rw [hr'] at hl
        have hl : e ≤ l := WithBot.coe_le_coe.mp hl
        simp only [start, max_eq_left hl, max_eq_left (hγ.trans hl)]
    unfold birthRow
    rw [e1]
    cases hsn : (rows i).seen with
    | running x =>
      rw [hsn] at hf
      have : e ≤ x := WithBot.coe_le_coe.mp (hl.trans hf)
      simp only [max_eq_left this, max_eq_left (hγ.trans this)]
    | _ => rfl
  refine ⟨fun γ hγ a B hB => ?_, fun γ hγ a B ht γ' hγ' => ?_⟩
  · rw [gomLik_is h (hγ.trans hx) (mul_pos hB (exp_pos _)), gomLik_is h hx (mul_pos hB (exp_pos _)), back, back, level γ hγ]
  · rw [top_birth h (hγ.le.trans hx), back] at ht
    rw [top_all_birth h]
    change IsTopOf (both (birthLik rows)) (Iic x₁ ×ˢ shapes) (γ', atBirth γ' (a, B * exp (a * γ')))
    rw [back]
    refine peaks_level (g := birthLik rows γ) (fun γ'' h'' θ _ => ?_) hγ' (hγ'.le.trans hx) ht
    rw [level γ'' h''.le, level γ hγ.le]

/-- **Theorem 2 (b)** for a Gompertz: with the shape and the hazard at birth held the likelihood is strictly lower at every offset
before `x₁` than at `x₁`, whether the units entered late or not. -/
theorem gompertz_offset_lower (h : ∀ i, FitsGom x₁ (rows i)) (h1 : ∃ i, (rows i).seen = .failedAt x₁) (a : ℝ) {B : ℝ} (hB : 0 < B)
    {γ : ℝ} (hγ : γ < x₁) : gomLik rows γ (a, B * exp (a * γ)) < gomLik rows x₁ (a, B * exp (a * x₁)) := by
  have back (γ : ℝ) : atBirth γ (a, B * exp (a * γ)) = (a, B) := (atBirth γ).right_inv (a, B)
  rw [gomLik_is h hγ.le (mul_pos hB (exp_pos _)), gomLik_is h le_rfl (mul_pos hB (exp_pos _)), back, back]
  exact birthLik_low h h1 (θ := (a, B)) hB hγ

end Surpyval.OffsetsMixturesGompertz

#print axioms Surpyval.OffsetsMixturesGompertz.gompertz_offset_first
#print axioms Surpyval.OffsetsMixturesGompertz.gompertz_offset_peaks
#print axioms Surpyval.OffsetsMixturesGompertz.gompertz_offset_level
#print axioms Surpyval.OffsetsMixturesGompertz.gompertz_offset_lower
