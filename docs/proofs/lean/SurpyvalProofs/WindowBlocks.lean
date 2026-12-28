import SurpyvalProofs.Windows

/-!
# How the condition on closed sets is tested

Theorem 28 of `docs/proofs/nonparametric.rst`: stable runs, and blocks. The definitions are in `NonparametricData.lean`, under "Windows".
-/

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι] {X : Type*} [MeasurableSpace X] {S W : ι → Set X} {n : ι → ℝ} {P Q : Measure X}

/-! ## Theorem 28 (i) -/

omit [Fintype ι] [MeasurableSpace X] in
/-- **Theorem 28 (i).** For runs: every closed set of points of the supports that is not empty meets every window, exactly when there is no stable run. -/
theorem closed_iff_no_stable [LinearOrder X] (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hW : ∀ i, (W i).OrdConnected) :
    (∀ A : Set X, A ⊆ {x | ∃ i, x ∈ S i} → A.Nonempty → ClosedSet S W A → ∀ i, (W i ∩ A).Nonempty) ↔ ¬ ∃ R, StableRun S W R := by
  constructor
  · rintro h ⟨R, hR⟩
    obtain ⟨i, y, hy, hyR⟩ := hR.not_all
    obtain ⟨j, hj⟩ := hR.holds
    obtain ⟨z, hz, -, hzR⟩ := h {x | (∃ i, x ∈ S i) ∧ x ∉ R} (fun x hx => hx.1) ⟨y, ⟨i, hy⟩, hyR⟩ (by
      rintro k ⟨z, hz, -, hzR⟩
      obtain ⟨u, hu, huR⟩ := not_subset.1 fun h' => hzR (hR.stable k h' hz)
      exact ⟨u, hu, ⟨k, hu⟩, huR⟩) j
    exact hzR (hR.stable j hj hz)
  · intro h A hAU hA hcl j
    by_contra hne
    obtain ⟨x, hx⟩ := hS j
    -- the run around `x` that is clear of `A`
    have hin : ∀ i, ∀ y ∈ W i, uIcc x y ⊆ Aᶜ → ¬ (W i ∩ A).Nonempty → ∀ z ∈ W i, uIcc x z ⊆ Aᶜ := fun i y hy hxy hi z hz t ht => by
      rcases uIcc_subset_uIcc_union_uIcc (b := y) ht with h' | h'
      · exact hxy h'
      · exact fun htA => hi ⟨t, (hW i).uIcc_subset hy hz h', htA⟩
    refine h ⟨ordConnectedComponent Aᶜ x, inferInstance, ?_, ⟨j, fun z hz => ?_⟩, fun i hi z hz => ?_⟩
    · obtain ⟨a, ha⟩ := hA
      obtain ⟨i, hi⟩ := hAU ha
      exact ⟨i, a, hi, fun h' => (h' : uIcc x a ⊆ Aᶜ) right_mem_uIcc ha⟩
    · exact fun t ht htA => hne ⟨t, (hW j).uIcc_subset (hSW j hx) (hSW j hz) ht, htA⟩
    · obtain ⟨y, hy⟩ := hS i
      refine hin i y (hSW i hy) (hi hy) (fun hm => ?_) z hz
      obtain ⟨u, hu, huA⟩ := hcl i hm
      exact (hi hu : uIcc x u ⊆ Aᶜ) right_mem_uIcc huA

/-! ## Theorem 28 (ii) -/

/-- The points of the supports. -/
def points (S : ι → Set X) : Set X := ⋃ i, S i

/-- The points of the supports in the windows of the rows with `J`. -/
def region (S W : ι → Set X) (J : ι → Prop) : Set X := points S ∩ ⋃ i, ⋃ _ : J i, W i

omit [Fintype ι] [MeasurableSpace X] in
lemma RowJoined.symm {i j : ι} (h : RowJoined S W i j) : RowJoined S W j i := by
  induction h with
  | refl => exact .refl
  | tail _ hbc ih => obtain ⟨y, h0, h1, h2⟩ := hbc; exact .head ⟨y, h0, h2, h1⟩ ih

lemma measurableSet_points (h : IsWindows S W n) : MeasurableSet (points S) := MeasurableSet.iUnion h.measS

lemma measurableSet_region (h : IsWindows S W n) (J : ι → Prop) : MeasurableSet (region S W J) :=
  (measurableSet_points h).inter (MeasurableSet.iUnion fun i => MeasurableSet.iUnion fun _ => h.measW i)

omit [Fintype ι] [MeasurableSpace X] in
/-- The windows of a block, as far as the supports go, are in its region, and those of other rows are clear of it. -/
lemma region_mem {i k : ι} {y : X} (hy : y ∈ W k) (hr : y ∈ region S W (RowJoined S W i)) : RowJoined S W i k := by
  obtain ⟨h0, h1⟩ := hr
  simp only [mem_iUnion, exists_prop] at h1
  obtain ⟨l, hl, hyl⟩ := h1
  exact hl.tail ⟨y, by simpa [points] using h0, hyl, hy⟩

omit [Fintype ι] [MeasurableSpace X] in
lemma mem_region (hSW : ∀ i, S i ⊆ W i) {J : ι → Prop} {k : ι} (hk : J k) : S k ⊆ region S W J := fun _ hy =>
  ⟨mem_iUnion.2 ⟨k, hy⟩, mem_iUnion.2 ⟨k, mem_iUnion.2 ⟨hk, hSW k hy⟩⟩⟩

/-- A finite measure put to the total 1. -/
lemma exists_normed [Nonempty ι] (R : Measure X) [IsFiniteMeasure R] (hR : ∀ i, 0 < R.real (S i)) (hSW : ∀ i, S i ⊆ W i) :
    ∃ Q : Measure X, IsProbabilityMeasure Q ∧ (∀ i, 0 < Q.real (W i)) ∧ windowLik S W n Q = windowLik S W n R ∧ 0 < R.real univ ∧ ∀ A, Q.real A = (R.real univ)⁻¹ * R.real A := by
  have hu : 0 < R.real univ := (hR (Classical.arbitrary ι)).trans_le (measureReal_mono (subset_univ _))
  have hu' : R univ ≠ 0 := fun h => hu.ne' (by simp [measureReal_def, h])
  have e : ∀ A, ((R univ)⁻¹ • R).real A = (R.real univ)⁻¹ * R.real A := fun A => by
    rw [measureReal_ennreal_smul_apply, ENNReal.toReal_inv]; rfl
  refine ⟨(R univ)⁻¹ • R, ⟨?_⟩, fun i => ?_, Finset.prod_congr rfl fun i _ => ?_, hu, e⟩
  · rw [smul_apply, smul_eq_mul, ENNReal.inv_mul_cancel hu' (measure_ne_top _ _)]
  · rw [e]; exact mul_pos (inv_pos.2 hu) ((hR i).trans_le (measureReal_mono (hSW i)))
  · rw [e, e, mul_div_mul_left _ _ (inv_pos.2 hu).ne']

/-- The likelihood of the rows with `J` alone. -/
lemma windowLik_split (J : ι → Prop) [DecidablePred J] :
    windowLik S W n P = windowLik (fun k : {k // J k} => S k) (fun k : {k // J k} => W k) (fun k : {k // J k} => n k) P *
      ∏ i with ¬ J i, (P.real (S i) / P.real (W i)) ^ n i := by
  rw [windowLik, ← Finset.prod_filter_mul_prod_filter_not Finset.univ J, windowLik]
  congr 1
  exact Finset.prod_subtype _ (fun i => by simp) _

omit [Fintype ι] in
lemma IsWindows.sub_rows (h : IsWindows S W n) (J : ι → Prop) :
    IsWindows (fun k : {k // J k} => S k) (fun k : {k // J k} => W k) (fun k : {k // J k} => n k) :=
  ⟨fun k => h.sub k, fun k => h.nonempty k, fun k => h.measS k, fun k => h.measW k, fun k => h.n_pos k⟩

/-- `Q` in the region of a block, and `P` in the other regions. -/
noncomputable def patch (S W : ι → Set X) (i : ι) (Q P : Measure X) : Measure X :=
  Q.restrict (region S W (RowJoined S W i)) + P.restrict (points S \ region S W (RowJoined S W i))

instance [IsFiniteMeasure P] [IsFiniteMeasure Q] (i : ι) : IsFiniteMeasure (patch S W i Q P) := by unfold patch; infer_instance

omit [Fintype ι] in
lemma patch_real [IsFiniteMeasure P] [IsFiniteMeasure Q] (i : ι) {A : Set X} (hA : MeasurableSet A) :
    (patch S W i Q P).real A = Q.real (A ∩ region S W (RowJoined S W i)) + P.real (A ∩ (points S \ region S W (RowJoined S W i))) := by
  rw [patch, measureReal_add_apply, measureReal_restrict_apply hA, measureReal_restrict_apply hA]

omit [Fintype ι] in
/-- What the patch gives the rows of the block, and the others. -/
lemma patch_rows [IsFiniteMeasure P] [IsFiniteMeasure Q] (h : IsWindows S W n) (i k : ι) :
    (RowJoined S W i k → (patch S W i Q P).real (S k) = Q.real (S k) ∧ (patch S W i Q P).real (W k) ≤ Q.real (W k)) ∧
      (¬ RowJoined S W i k → (patch S W i Q P).real (S k) = P.real (S k) ∧ (patch S W i Q P).real (W k) ≤ P.real (W k)) := by
  constructor
  · intro hk
    have e1 : S k ∩ region S W (RowJoined S W i) = S k := inter_eq_left.2 (mem_region h.sub hk)
    have e3 : ∀ {A : Set X}, A ⊆ W k → A ∩ (points S \ region S W (RowJoined S W i)) = ∅ := fun {A} hA =>
      eq_empty_iff_forall_notMem.2 fun y hy => hy.2.2 ⟨hy.2.1, mem_iUnion.2 ⟨k, mem_iUnion.2 ⟨hk, hA hy.1⟩⟩⟩
    rw [patch_real i (h.measS k), patch_real i (h.measW k), e1, e3 (h.sub k), e3 Subset.rfl]
    simp only [measureReal_empty, add_zero, true_and]
    exact measureReal_mono inter_subset_left
  · intro hk
    have e1 : ∀ {A : Set X}, A ⊆ W k → A ∩ region S W (RowJoined S W i) = ∅ := fun {A} hA =>
      eq_empty_iff_forall_notMem.2 fun y hy => hk (region_mem (hA hy.1) hy.2)
    have e2 : S k ∩ (points S \ region S W (RowJoined S W i)) = S k :=
      inter_eq_left.2 fun y hy => ⟨mem_iUnion.2 ⟨k, hy⟩, fun hr => hk (region_mem (h.sub k hy) hr)⟩
    rw [patch_real i (h.measS k), patch_real i (h.measW k), e1 (h.sub k), e1 Subset.rfl, e2]
    simp only [measureReal_empty, zero_add, true_and]
    exact measureReal_mono inter_subset_left

lemma row_le {a b c d m : ℝ} (hm : 0 < m) (ha : 0 < a) (e : c = a) (hd : 0 < d) (hdb : d ≤ b) : (a / b) ^ m ≤ (c / d) ^ m :=
  Real.rpow_le_rpow (div_nonneg ha.le (hd.trans_le hdb).le) (by rw [e]; exact div_le_div_of_nonneg_left ha.le hd hdb) hm.le

/-- The likelihood of the rows of the block of `i` alone. -/
noncomputable abbrev blockLik (S W : ι → Set X) (n : ι → ℝ) (i : ι) (P : Measure X) : ℝ :=
  windowLik (fun k : {k // RowJoined S W i k} => S k) (fun k : {k // RowJoined S W i k} => W k) (fun k : {k // RowJoined S W i k} => n k) P

/-- A best answer is one for the rows of each block. -/
lemma WindowBest.block (h : IsWindows S W n) (hP : WindowBest S W n P) (i : ι) :
    BlockBest S W n i P := by
  classical
  have : Nonempty ι := ⟨i⟩
  have := hP.1
  have hs := windowLik_support h (hP.lik_pos h)
  refine ⟨hP.1, fun k => hP.2.1 k, fun Q hQ _ => ?_⟩
  rcases (show 0 ≤ blockLik S W n i Q from windowLik_nonneg).eq_or_lt with e | e
  · exact le_of_eq_of_le e.symm windowLik_nonneg
  have hq := windowLik_support (h.sub_rows _) e
  have hR : ∀ k, 0 < (patch S W i Q P).real (S k) := fun k => by
    by_cases hk : RowJoined S W i k
    · rw [((patch_rows h i k).1 hk).1]; exact hq ⟨k, hk⟩
    · rw [((patch_rows h i k).2 hk).1]; exact hs k
  have hRW : ∀ k, 0 < (patch S W i Q P).real (W k) := fun k => (hR k).trans_le (measureReal_mono (h.sub k))
  obtain ⟨R, r1, r2, r3, -⟩ := exists_normed (n := n) (patch S W i Q P) hR h.sub
  have hle := hP.2.2 R r1 r2
  rw [r3, windowLik_split (RowJoined S W i), windowLik_split (P := P) (RowJoined S W i)] at hle
  have c0 : 0 < ∏ k with ¬ RowJoined S W i k, (P.real (S k) / P.real (W k)) ^ n k :=
    Finset.prod_pos fun k _ => Real.rpow_pos_of_pos (div_pos (hs k) (hP.2.1 k)) _
  refine le_of_mul_le_mul_right (le_trans ?_ hle) c0
  refine mul_le_mul (Finset.prod_le_prod₀ (fun k _ => Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _) fun k _ => ?_)
    (Finset.prod_le_prod₀ (fun k _ => Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _) fun k hk => ?_) c0.le windowLik_nonneg
  · exact row_le (h.n_pos k) (hq k) ((patch_rows h i k).1 k.2).1 (hRW k) ((patch_rows h i k).1 k.2).2
  · have hk := (Finset.mem_filter.1 hk).2
    exact row_le (h.n_pos k) (hs k) ((patch_rows h i k).2 hk).1 (hRW k) ((patch_rows h i k).2 hk).2

/-- A best answer that is replaced in one block by one that is best there is a best answer. -/
lemma patch_better [IsFiniteMeasure P] (h : IsWindows S W n) (i : ι) (hP : ∀ k, 0 < P.real (S k))
    (hQ : BlockBest S W n i Q) :
    ∀ k, 0 < (patch S W i Q P).real (S k) := fun k => by
  have := hQ.1
  have : Nonempty {k // RowJoined S W i k} := ⟨⟨i, .refl⟩⟩
  by_cases hk : RowJoined S W i k
  · rw [((patch_rows h i k).1 hk).1]; exact windowLik_support (h.sub_rows _) (hQ.lik_pos (h.sub_rows _)) ⟨k, hk⟩
  · rw [((patch_rows h i k).2 hk).1]; exact hP k

/-- Patched block by block: a measure whose rows have, in every block of `F`, at least the likelihood of the best there. -/
lemma exists_patched [Nonempty ι] (h : IsWindows S W n)
    (hB : ∀ i, ∃ P, BlockBest S W n i P) (F : Finset ι) :
    ∃ R : Measure X, IsFiniteMeasure R ∧ (∀ k, 0 < R.real (S k)) ∧ ∀ i ∈ F, ∀ Q : Measure X, IsProbabilityMeasure Q → (∀ i, 0 < Q.real (W i)) →
      blockLik S W n i Q ≤
        blockLik S W n i R := by
  classical
  induction F using Finset.induction_on with
  | empty =>
    obtain ⟨Q, h1, h2, h3⟩ := exists_windowLik_pos h
    exact ⟨Q, inferInstance, windowLik_support h h3, by simp⟩
  | insert i F _ ih =>
    obtain ⟨R, hR, hRS, hbest⟩ := ih
    obtain ⟨P, hP⟩ := hB i
    have := hP.1
    have hpos := patch_better h i hRS hP
    have hposW : ∀ k, 0 < (patch S W i P R).real (W k) := fun k => (hpos k).trans_le (measureReal_mono (h.sub k))
    have : Nonempty {k // RowJoined S W i k} := ⟨⟨i, .refl⟩⟩
    have hPS := windowLik_support (h.sub_rows _) (hP.lik_pos (h.sub_rows _))
    -- the rows of the block of `i`, and those of a block that is another one
    have hin : ∀ j, RowJoined S W i j → ∀ Q : Measure X, IsProbabilityMeasure Q → (∀ i, 0 < Q.real (W i)) →
        blockLik S W n j Q ≤
          blockLik S W n j (patch S W i P R) := by
      intro j hj Q hQ hQW
      have e : ∀ Q : Measure X, blockLik S W n j Q = blockLik S W n i Q := fun Q =>
        Fintype.prod_equiv (Equiv.subtypeEquivRight fun k => ⟨fun hk => hj.trans hk, fun hk => hj.symm.trans hk⟩) _ _ fun _ => rfl
      rw [e, e]
      refine (hP.2.2 Q hQ fun k => hQW k).trans (Finset.prod_le_prod₀ (fun k _ => Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _) fun k _ => ?_)
      exact row_le (h.n_pos k) (hPS k) ((patch_rows h i k).1 k.2).1 (hposW k) ((patch_rows h i k).1 k.2).2
    refine ⟨patch S W i P R, inferInstance, hpos, fun j hj Q hQ hQW => ?_⟩
    by_cases hij : RowJoined S W i j
    · exact hin j hij Q hQ hQW
    · rcases Finset.mem_insert.1 hj with rfl | hjF
      · exact absurd .refl hij
      · refine (hbest j hjF Q hQ hQW).trans (Finset.prod_le_prod₀ (fun k _ => Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _) fun k _ => ?_)
        have hk : ¬ RowJoined S W i k := fun h' => hij (h'.trans k.2.symm)
        exact row_le (h.n_pos k) (hRS k) ((patch_rows h i k).2 hk).1 (hposW k) ((patch_rows h i k).2 hk).2

/-- The likelihood is the product of those of the blocks, each taken once. -/
lemma windowLik_blocks : ∃ F : Finset ι, ∀ P : Measure X, windowLik S W n P =
    ∏ i ∈ F, blockLik S W n i P := by
  classical
  let s : Setoid ι := ⟨RowJoined S W, fun _ => .refl, fun h => h.symm, fun h h' => h.trans h'⟩
  let r : ι → ι := fun i => (Quotient.mk s i).out
  have hr : ∀ i, RowJoined S W (r i) i := fun i => Quotient.exact (Quotient.out_eq (Quotient.mk s i))
  have hr2 : ∀ {i j}, RowJoined S W i j → r i = r j := fun {i j} h => by
    show (Quotient.mk s i).out = (Quotient.mk s j).out; rw [Quotient.sound (show s i j from h)]
  refine ⟨Finset.univ.image r, fun P => ?_⟩
  rw [windowLik, ← Finset.prod_fiberwise_of_maps_to (fun i _ => Finset.mem_image_of_mem r (Finset.mem_univ i))]
  refine Finset.prod_congr rfl fun i hi => ?_
  obtain ⟨j, -, rfl⟩ := Finset.mem_image.1 hi
  exact Finset.prod_subtype _ (fun k => by
    rw [Finset.mem_filter]
    refine (and_iff_right (Finset.mem_univ k)).trans ?_
    exact ⟨fun e => e ▸ hr k, fun h => (hr2 ((hr j).symm.trans h)).symm⟩) _

/-- **Theorem 28 (ii).** There is a best answer exactly when each block, with its own rows, has one. (The block is that of the row `i`.) -/
theorem windowBest_iff_blocks [Nonempty ι] (h : IsWindows S W n) : (∃ P, WindowBest S W n P) ↔
    ∀ i, ∃ P, BlockBest S W n i P := by
  constructor
  · rintro ⟨P, hP⟩ i; exact ⟨P, hP.block h i⟩
  · intro hB
    obtain ⟨F, hF⟩ := windowLik_blocks (S := S) (W := W) (n := n)
    obtain ⟨R, hR, hRS, hbest⟩ := exists_patched h hB F
    obtain ⟨P, h1, h2, h3, -⟩ := exists_normed (n := n) R hRS h.sub
    refine ⟨P, h1, h2, fun Q hQ hQW => ?_⟩
    rw [h3, hF, hF]
    exact Finset.prod_le_prod₀ (fun _ _ => windowLik_nonneg) fun i hi => hbest i hi Q hQ hQW

/-- **Theorem 28 (ii)**, last sentence: with two blocks or more the best answer is not the only one. Two of them, with all their mass at points of the supports, differ in the chance of a support. -/
theorem not_unique_of_blocks (h : IsWindows S W n) (hP : WindowBest S W n P) {i j : ι} (hij : ¬ RowJoined S W i j) :
    ∃ P₁ P₂, WindowBest S W n P₁ ∧ WindowBest S W n P₂ ∧ P₁.real (points S) = 1 ∧ P₂.real (points S) = 1 ∧ P₁.real (S i) ≠ P₂.real (S i) := by
  classical
  have : Nonempty ι := ⟨i⟩
  have := hP.1
  have hs := windowLik_support h (hP.lik_pos h)
  -- the block of `i` with `c` times its mass
  have key : ∀ c : ℝ, 0 < c → ∃ Q, WindowBest S W n Q ∧ Q.real (points S) = 1 ∧
      Q.real (S i) = (c * P.real (region S W (RowJoined S W i)) + P.real (points S \ region S W (RowJoined S W i)))⁻¹ * (c * P.real (S i)) := by
    intro c hc
    let R := patch S W i (ENNReal.ofReal c • P) P
    have hcP : ∀ A, (ENNReal.ofReal c • P).real A = c * P.real A := fun A => by rw [measureReal_ennreal_smul_apply, ENNReal.toReal_ofReal hc.le]
    have : IsFiniteMeasure (ENNReal.ofReal c • P) := Measure.smul_finite _ ENNReal.ofReal_ne_top
    have hRS : ∀ k, 0 < R.real (S k) := fun k => by
      by_cases hk : RowJoined S W i k
      · rw [((patch_rows h i k).1 hk).1, hcP]; exact mul_pos hc (hs k)
      · rw [((patch_rows h i k).2 hk).1]; exact hs k
    have hRW : ∀ k, 0 < R.real (W k) := fun k => (hRS k).trans_le (measureReal_mono (h.sub k))
    obtain ⟨Q, h1, h2, h3, h4, h5⟩ := exists_normed (n := n) R hRS h.sub
    have hu : R.real univ = c * P.real (region S W (RowJoined S W i)) + P.real (points S \ region S W (RowJoined S W i)) := by
      rw [patch_real i MeasurableSet.univ, univ_inter, univ_inter, hcP]
    refine ⟨Q, ⟨h1, h2, fun Q' hQ' hW' => (hP.2.2 Q' hQ' hW').trans ?_⟩, ?_, ?_⟩
    · rw [h3]
      refine Finset.prod_le_prod₀ (fun k _ => Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _) fun k _ => ?_
      by_cases hk : RowJoined S W i k
      · have := (patch_rows (P := P) (Q := ENNReal.ofReal c • P) h i k).1 hk
        rw [hcP, hcP] at this
        rw [← mul_div_mul_left _ _ hc.ne']
        exact row_le (h.n_pos k) (mul_pos hc (hs k)) this.1 (hRW k) this.2
      · have := (patch_rows (P := P) (Q := ENNReal.ofReal c • P) h i k).2 hk
        exact row_le (h.n_pos k) (hs k) this.1 (hRW k) this.2
    · have : R.real (points S) = R.real univ := by
        rw [hu, patch_real i (measurableSet_points h), hcP, inter_eq_right.2 (show region S W (RowJoined S W i) ⊆ points S from inter_subset_left), inter_eq_right.2 sdiff_subset]
      rw [h5, this, inv_mul_cancel₀ h4.ne']
    · rw [h5, hu, ((patch_rows h i i).1 .refl).1, hcP]
  obtain ⟨P₁, a1, a2, a3⟩ := key 1 one_pos
  obtain ⟨P₂, b1, b2, b3⟩ := key 2 two_pos
  refine ⟨P₁, P₂, a1, b1, a2, b2, ?_⟩
  have r0 : 0 < P.real (region S W (RowJoined S W i)) := (hs i).trans_le (measureReal_mono (mem_region h.sub .refl))
  have o0 : 0 < P.real (points S \ region S W (RowJoined S W i)) :=
    (hs j).trans_le (measureReal_mono fun y hy => ⟨mem_iUnion.2 ⟨j, hy⟩, fun hr => hij (region_mem (h.sub j hy) hr)⟩)
  rw [a3, b3, inv_mul_eq_div, inv_mul_eq_div, Ne, div_eq_div_iff (by positivity) (by positivity)]
  intro e
  nlinarith [mul_pos (hs i) o0]

end Surpyval.NP

#print axioms Surpyval.NP.closed_iff_no_stable
#print axioms Surpyval.NP.windowBest_iff_blocks
#print axioms Surpyval.NP.not_unique_of_blocks
