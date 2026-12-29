import SurpyvalProofs.CoxLogSum

/-!
# The terms of the partial likelihood: Breslow, Efron, Kalbfleisch and Prentice

`docs/proofs/cox.rst`, Theorem 1 and Lemma E for these three ways of ties. An event has its deaths `D` and its survivors
`S`; `φ i` is the linear predictor of the row `i`, `φ i β = β' z_i`.
-/

open Real Set Filter Topology Surpyval.CoxHill Surpyval.CoxLogSum

namespace Surpyval.CoxEvents

/-- An event: the rows that fail at an age in a stratum, and the others at risk there. -/
structure Event (ι : Type*) where
  /-- the deaths -/
  D : Finset ι
  /-- the survivors -/
  S : Finset ι
  some : D.Nonempty
  apart : Disjoint D S

variable {ι : Type*} [DecidableEq ι] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

namespace Event

/-- the risk set -/
def R (e : Event ι) : Finset ι := e.D ∪ e.S

lemma R_some (e : Event ι) : e.R.Nonempty := e.some.mono Finset.subset_union_left
lemma D_sub (e : Event ι) : e.D ⊆ e.R := Finset.subset_union_left
lemma S_sub (e : Event ι) : e.S ⊆ e.R := Finset.subset_union_right
lemma card_R (e : Event ι) : e.R.card = e.D.card + e.S.card := Finset.card_union_of_disjoint e.apart

end Event

variable (φ : ι → E →L[ℝ] ℝ) (e : Event ι)

/-! ## Which directions are level, and which never fall -/

/-- Never falls, for Breslow's and Efron's ties: every death is at least as high as every row at risk. -/
def neverB : Set E := {d | ∀ i ∈ e.D, ∀ j ∈ e.R, φ j d ≤ φ i d}

/-- Never falls, for the two others: every death is at least as high as every survivor. -/
def neverK : Set E := {d | ∀ i ∈ e.D, ∀ j ∈ e.S, φ j d ≤ φ i d}

/-- Level, for Breslow's and Efron's ties: the same for every row at risk. -/
def levelB : Submodule ℝ E := levelOn φ e.R

/-- Level, for the two others: the same, or there is no survivor. -/
def levelK : Submodule ℝ E := if e.S = ∅ then ⊤ else levelOn φ e.R

lemma mem_levelK {d : E} : d ∈ levelK φ e ↔ e.S = ∅ ∨ d ∈ levelOn φ e.R := by
  unfold levelK; split_ifs with h <;> simp [h]

/-- The deaths have one value, and no survivor a higher one: the page's words for `neverB`. -/
lemma mem_neverB {d : E} : d ∈ neverB φ e ↔
    (∀ i ∈ e.D, ∀ j ∈ e.D, φ i d = φ j d) ∧ ∀ i ∈ e.D, ∀ j ∈ e.S, φ j d ≤ φ i d := by
  constructor
  · intro h
    exact ⟨fun i hi j hj => le_antisymm (h j hj i (e.D_sub hi)) (h i hi j (e.D_sub hj)),
      fun i hi j hj => h i hi j (e.S_sub hj)⟩
  · rintro ⟨h1, h2⟩ i hi j hj
    rcases Finset.mem_union.mp hj with h | h
    · exact (h1 j h i hi).le
    · exact h2 i hi j h

/-! ## Breslow and Efron -/

section shared
variable {κ : Type*} [Fintype κ] (w : ι → ℝ) (c : κ → ℝ) (a : κ → ι → ℝ)

/-- `∑_D w η - ∑ c_k log ∑_R a_k e^η`, the page's form of Breslow's and Efron's terms. -/
noncomputable def sharedTerm (y : E) : ℝ :=
  ∑ i ∈ e.D, w i * φ i y - ∑ k, c k * log (∑ i ∈ e.R, a k i * exp (φ i y))

variable {φ e w c a}

/-- `∑_D w φ` as a linear map -/
noncomputable def linD (φ : ι → E →L[ℝ] ℝ) (e : Event ι) (w : ι → ℝ) : E →L[ℝ] ℝ := ∑ i ∈ e.D, w i • φ i

lemma linD_apply (y : E) : linD φ e w y = ∑ i ∈ e.D, w i * φ i y := by simp [linD]

lemma sharedTerm_eq : sharedTerm φ e w c a = logSumTerm (linD φ e w) c a φ e.R := by
  funext y; rw [sharedTerm, logSumTerm, linD_apply]; rfl

lemma shared_slope (hsum : ∑ k, c k = ∑ i ∈ e.D, w i) (d : E) : endSlope (linD φ e w) c φ e.R e.R_some d =
    ∑ i ∈ e.D, w i * (φ i d - e.R.sup' e.R_some fun i => φ i d) := by
  rw [endSlope, linD_apply, hsum, Finset.sum_mul, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

lemma shared_slope_zero (hw : ∀ i ∈ e.D, 0 < w i) (hsum : ∑ k, c k = ∑ i ∈ e.D, w i) (d : E) :
    endSlope (linD φ e w) c φ e.R e.R_some d ≤ 0 ∧
      (endSlope (linD φ e w) c φ e.R e.R_some d = 0 ↔ d ∈ neverB φ e) := by
  rw [shared_slope hsum]
  set M := e.R.sup' e.R_some fun i => φ i d with hM
  have h1 : ∀ i ∈ e.D, w i * (φ i d - M) ≤ 0 := fun i hi =>
    mul_nonpos_of_nonneg_of_nonpos (hw i hi).le (sub_nonpos.mpr (Finset.le_sup' (fun i => φ i d) (e.D_sub hi)))
  refine ⟨Finset.sum_nonpos h1, ?_⟩
  rw [Finset.sum_eq_zero_iff_of_nonpos h1]
  constructor
  · intro h i hi j hj
    have h2 := h i hi
    rw [mul_eq_zero, or_iff_right (hw i hi).ne', sub_eq_zero] at h2
    rw [h2]; exact Finset.le_sup' (fun i => φ i d) hj
  · intro h i hi
    have h2 : φ i d = M := le_antisymm (Finset.le_sup' (fun i => φ i d) (e.D_sub hi))
      (Finset.sup'_le _ _ fun j hj => h i hi j hj)
    rw [h2, sub_self, mul_zero]

/-- **Theorem 1** and **Lemma E** of cox.rst for Breslow's and Efron's ties, in the page's form: any shares `c` and `a` above
0, the `c` adding up to the weights of the deaths. -/
theorem shared_is_term [Nonempty κ] (hw : ∀ i ∈ e.D, 0 < w i) (hc : ∀ k, 0 < c k) (ha : ∀ k, ∀ i ∈ e.R, 0 < a k i)
    (hsum : ∑ k, c k = ∑ i ∈ e.D, w i) : Term (sharedTerm φ e w c a) (levelB φ e) (neverB φ e) := by
  have hz := shared_slope_zero (φ := φ) hw hsum
  have h := logSum_term (lin := linD φ e w) (φ := φ) e.R_some hc ha (fun d => (hz d).1) fun d hd =>
    (hz d).2.mpr fun i hi j hj => (hd j hj i (e.D_sub hi)).le
  have hs : {d | endSlope (linD φ e w) c φ e.R e.R_some d = 0} = neverB φ e := by ext d; exact (hz d).2
  rw [hs] at h
  rw [sharedTerm_eq]; exact h

end shared

/-- Breslow's term. -/
noncomputable def breslow (w : ι → ℝ) (y : E) : ℝ :=
  ∑ i ∈ e.D, w i * φ i y - (∑ i ∈ e.D, w i) * log (∑ i ∈ e.R, w i * exp (φ i y))

/-- Efron's term: the mean weight of the deaths for each of the `m` shares, and `1 - k / m` of each death. -/
noncomputable def efron (w : ι → ℝ) (y : E) : ℝ :=
  ∑ i ∈ e.D, w i * φ i y - ∑ k : Fin e.D.card, (∑ i ∈ e.D, w i) / e.D.card *
    log (∑ i ∈ e.R, (if i ∈ e.D then 1 - (k : ℝ) / e.D.card else 1) * w i * exp (φ i y))

variable {φ e} {w : ι → ℝ}

/-- **Theorem 1** and **Lemma E** of cox.rst for Breslow's ties. -/
theorem breslow_is_term (hw : ∀ i ∈ e.R, 0 < w i) : Term (breslow φ e w) (levelB φ e) (neverB φ e) := by
  have hwD : ∀ i ∈ e.D, 0 < w i := fun i hi => hw i (e.D_sub hi)
  have h := shared_is_term (φ := φ) (e := e) (κ := Unit) (w := w) (c := fun _ => ∑ i ∈ e.D, w i) (a := fun _ => w) hwD
    (fun _ => Finset.sum_pos hwD e.some) (fun _ => hw) (by simp)
  have : breslow φ e w = sharedTerm φ e w (fun _ : Unit => ∑ i ∈ e.D, w i) fun _ => w := by
    funext y; simp [breslow, sharedTerm]
  rw [this]; exact h

/-- **Theorem 1** and **Lemma E** of cox.rst for Efron's ties. -/
theorem efron_is_term (hw : ∀ i ∈ e.R, 0 < w i) : Term (efron φ e w) (levelB φ e) (neverB φ e) := by
  have hwD : ∀ i ∈ e.D, 0 < w i := fun i hi => hw i (e.D_sub hi)
  have hm : 0 < e.D.card := Finset.card_pos.mpr e.some
  have hm' : (0 : ℝ) < e.D.card := Nat.cast_pos.mpr hm
  haveI : Nonempty (Fin e.D.card) := ⟨⟨0, hm⟩⟩
  exact shared_is_term (φ := φ) (e := e) (w := w) (c := fun _ : Fin e.D.card => (∑ i ∈ e.D, w i) / e.D.card)
    (a := fun k i => (if i ∈ e.D then 1 - (k : ℝ) / e.D.card else 1) * w i) hwD
    (fun _ => div_pos (Finset.sum_pos hwD e.some) hm')
    (fun k i hi => by
      refine mul_pos ?_ (hw i hi)
      split_ifs
      · have : (k : ℝ) < e.D.card := Nat.cast_lt.mpr k.2
        rw [sub_pos, div_lt_one hm']; exact this
      · exact one_pos)
    (by simp; field_simp)

/-! ## Kalbfleisch and Prentice -/

variable (φ e)

/-- The groups of as many rows at risk as failed. -/
def groups : Finset (Finset ι) := e.R.powersetCard e.D.card

/-- Kalbfleisch and Prentice's term. -/
noncomputable def kalbfleischPrentice (y : E) : ℝ :=
  ∑ i ∈ e.D, φ i y - log (∑ A ∈ groups e, exp (∑ i ∈ A, φ i y))

variable {φ e}

lemma D_group : e.D ∈ groups e := Finset.mem_powersetCard.mpr ⟨e.D_sub, rfl⟩

/-- the linear predictor of a group -/
noncomputable def ofGroup (φ : ι → E →L[ℝ] ℝ) (A : Finset ι) : E →L[ℝ] ℝ := ∑ i ∈ A, φ i

lemma ofGroup_apply (A : Finset ι) (y : E) : ofGroup φ A y = ∑ i ∈ A, φ i y := by simp [ofGroup]

lemma kp_eq : kalbfleischPrentice φ e = logSumTerm (ofGroup φ e.D) (fun _ : Unit => (1 : ℝ)) (fun _ _ => 1)
    (ofGroup φ) (groups e) := by
  funext y; simp [kalbfleischPrentice, logSumTerm, logSum, ofGroup_apply]

/-- With a survivor two rows can be exchanged, so that the groups are level exactly if the rows are. -/
lemma groups_level : levelOn (ofGroup φ) (groups e) = levelK φ e := by
  ext d
  rw [mem_levelK]
  constructor
  · intro h
    by_cases hS : e.S = ∅
    · exact Or.inl hS
    refine Or.inr fun i hi j hj => ?_
    by_cases hij : i = j
    · rw [hij]
    -- `m - 1` other rows
    have hm : 0 < e.D.card := Finset.card_pos.mpr e.some
    have hs : 0 < e.S.card := Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr hS)
    have hcard : e.D.card - 1 ≤ ((e.R.erase i).erase j).card := by
      rw [Finset.card_erase_of_mem (Finset.mem_erase.mpr ⟨Ne.symm hij, hj⟩), Finset.card_erase_of_mem hi, e.card_R]
      omega
    obtain ⟨B, hB, hBc⟩ := Finset.exists_subset_card_eq hcard
    have hiB : i ∉ B := fun h => by have := hB h; simp at this
    have hjB : j ∉ B := fun h => by have := hB h; simp at this
    have hBR : B ⊆ e.R := fun k hk => Finset.mem_of_mem_erase (Finset.mem_of_mem_erase (hB hk))
    have g : ∀ k ∈ e.R, k ∉ B → insert k B ∈ groups e := fun k hk hkB => by
      refine Finset.mem_powersetCard.mpr ⟨Finset.insert_subset hk hBR, ?_⟩
      rw [Finset.card_insert_of_notMem hkB, hBc]; omega
    have h1 := h _ (g i hi hiB) _ (g j hj hjB)
    rw [ofGroup_apply, ofGroup_apply, Finset.sum_insert hiB, Finset.sum_insert hjB] at h1
    linarith
  · rintro (h | h) A hA B hB
    · -- without a survivor there is one group
      have hR : e.R = e.D := by rw [Event.R, h, Finset.union_empty]
      have one : ∀ A ∈ groups e, A = e.D := fun A hA => by
        obtain ⟨h1, h2⟩ := Finset.mem_powersetCard.mp hA
        rw [hR] at h1; exact Finset.eq_of_subset_of_card_le h1 h2.ge
      rw [one A hA, one B hB]
    · obtain ⟨h1, h2⟩ := Finset.mem_powersetCard.mp hA
      obtain ⟨h3, h4⟩ := Finset.mem_powersetCard.mp hB
      obtain ⟨j, hj⟩ := e.R_some
      have h5 : ∀ A : Finset ι, A ⊆ e.R → ∑ i ∈ A, φ i d = A.card * φ j d := fun A hA => by
        rw [Finset.sum_congr rfl fun i hi => h i (hA hi) j hj, Finset.sum_const, nsmul_eq_mul]
      rw [ofGroup_apply, ofGroup_apply, h5 A h1, h5 B h3, h2, h4]

lemma groups_some : (groups e).Nonempty := ⟨_, D_group⟩

lemma kp_slope_zero (d : E) :
    endSlope (ofGroup φ e.D) (fun _ : Unit => (1 : ℝ)) (ofGroup φ) (groups e) groups_some d ≤ 0 ∧
      (endSlope (ofGroup φ e.D) (fun _ : Unit => (1 : ℝ)) (ofGroup φ) (groups e) groups_some d = 0 ↔
        d ∈ neverK φ e) := by
  set M := (groups e).sup' groups_some fun A => ofGroup φ A d with hM
  have he : endSlope (ofGroup φ e.D) (fun _ : Unit => (1 : ℝ)) (ofGroup φ) (groups e) groups_some d =
      ofGroup φ e.D d - M := by simp [endSlope, hM]
  have hle : ofGroup φ e.D d ≤ M := Finset.le_sup' (fun A => ofGroup φ A d) D_group
  rw [he]
  refine ⟨by linarith, ?_⟩
  rw [sub_eq_zero]
  constructor
  · -- one exchange would give a larger sum
    intro h i hi j hj
    have hjD : j ∉ e.D := fun h => (Finset.disjoint_left.mp e.apart h) hj
    have hjE : j ∉ e.D.erase i := fun h => hjD (Finset.mem_of_mem_erase h)
    have hA : insert j (e.D.erase i) ∈ groups e := by
      refine Finset.mem_powersetCard.mpr ⟨Finset.insert_subset (e.S_sub hj)
        ((Finset.erase_subset _ _).trans e.D_sub), ?_⟩
      rw [Finset.card_insert_of_notMem hjE, Finset.card_erase_of_mem hi]
      have := Finset.card_pos.mpr e.some; omega
    have h1 : ofGroup φ (insert j (e.D.erase i)) d ≤ M := Finset.le_sup' (fun A => ofGroup φ A d) hA
    rw [← h, ofGroup_apply, ofGroup_apply, Finset.sum_insert hjE, ← Finset.add_sum_erase _ _ hi] at h1
    linarith
  · intro h
    refine le_antisymm hle (Finset.sup'_le _ _ fun A hA => ?_)
    obtain ⟨h1, h2⟩ := Finset.mem_powersetCard.mp hA
    obtain ⟨j, hj, hmin⟩ := Finset.exists_min_image e.D (fun i => φ i d) e.some
    -- what is only in the group is not above the lowest death, and what is only in `D` not below it
    have h3 : ∑ i ∈ A \ e.D, φ i d ≤ (A \ e.D).card * φ j d := by
      rw [← nsmul_eq_mul]
      refine Finset.sum_le_card_nsmul _ _ _ fun i hi => ?_
      obtain ⟨h4, h5⟩ := Finset.mem_sdiff.mp hi
      exact h j hj i ((Finset.mem_union.mp (h1 h4)).resolve_left h5)
    have h4 : (e.D \ A).card * φ j d ≤ ∑ i ∈ e.D \ A, φ i d := by
      rw [← nsmul_eq_mul]
      exact Finset.card_nsmul_le_sum _ _ _ fun i hi => hmin i (Finset.mem_sdiff.mp hi).1
    have h5 : (A \ e.D).card = (e.D \ A).card := Finset.card_sdiff_comm h2
    rw [ofGroup_apply, ofGroup_apply, ← Finset.sum_inter_add_sum_sdiff A e.D, ← Finset.sum_inter_add_sum_sdiff e.D A,
      Finset.inter_comm e.D A]
    rw [h5] at h3; linarith

/-- **Theorem 1** and **Lemma E** of cox.rst for Kalbfleisch and Prentice's ties. -/
theorem kp_is_term : Term (kalbfleischPrentice φ e) (levelK φ e) (neverK φ e) := by
  have hz := kp_slope_zero (φ := φ) (e := e)
  have h := logSum_term (lin := ofGroup φ e.D) (φ := ofGroup φ) (κ := Unit) (c := fun _ => (1 : ℝ))
    (a := fun _ _ => (1 : ℝ)) groups_some (fun _ => one_pos) (fun _ _ _ => one_pos) (fun d => (hz d).1) fun d hd => by
      refine (hz d).2.mpr ?_
      rw [groups_level, mem_levelK] at hd
      rcases hd with hS | hd
      · intro i _ j hj; rw [hS] at hj; simp at hj
      · exact fun i hi j hj => (hd j (e.S_sub hj) i (e.D_sub hi)).le
  have hs : {d | endSlope (ofGroup φ e.D) (fun _ : Unit => (1 : ℝ)) (ofGroup φ) (groups e) groups_some d = 0} =
      neverK φ e := by ext d; exact (hz d).2
  rw [hs, groups_level] at h
  rw [kp_eq]; exact h

/-- With one death Breslow's, Efron's and Kalbfleisch and Prentice's terms without weights are the same. -/
theorem one_death_same {i : ι} (h : e.D = {i}) (y : E) : breslow φ e (fun _ => 1) y = efron φ e (fun _ => 1) y ∧
    breslow φ e (fun _ => 1) y = kalbfleischPrentice φ e y := by
  have hc : e.D.card = 1 := by rw [h, Finset.card_singleton]
  constructor
  · rw [breslow, efron]
    have : ∀ k : Fin e.D.card, (k : ℝ) = 0 := fun k => by have h1 := k.2; have h2 : k.val = 0 := by omega
                                                          rw [h2, Nat.cast_zero]
    simp only [this, zero_div, sub_zero, ite_self, one_mul]
    simp [hc]
  · have hg : groups e = e.R.map ⟨fun j => {j}, Finset.singleton_injective⟩ := by
      rw [groups, hc, Finset.powersetCard_one]
    rw [breslow, kalbfleischPrentice, hg, Finset.sum_map]
    simp [h]

end Surpyval.CoxEvents

#print axioms Surpyval.CoxEvents.breslow_is_term
#print axioms Surpyval.CoxEvents.efron_is_term
#print axioms Surpyval.CoxEvents.kp_is_term
#print axioms Surpyval.CoxEvents.one_death_same
