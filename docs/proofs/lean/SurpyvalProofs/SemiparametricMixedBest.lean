import SurpyvalProofs.SemiparametricMixedBounds

/-!
# Enough for a best answer, with everything mixed: the theorem

**Theorem 5** of `docs/proofs/semiparametric.rst`: proportional hazards with intervals, late entry, right truncation and any number of causes, over the baselines that rise in given steps. The model is in `SemiparametricMixed.lean`, the bounds in `SemiparametricMixedBounds.lean`.

* `rest_loses_nothing`: "a step in which no failure may lie and that no unit ran through" may as well have no hazard;
* `mixed_exists`: **Theorem 5**, with conditions 1 to 3;
* `mixed_exists_one_covariate`: **Theorem 5** with one covariate.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricMixed

variable {p m C : ℕ} {ι : Type*} {D : ι → MixRow p m C} {may : Fin m → Fin C → Prop}

/-- A failure may lie in step `j`. -/
def Hit (D : ι → MixRow p m C) (j : Fin m) : Prop := ∃ i A, (D i).what = .failed A ∧ ∃ q ∈ A, q.1 = j

/-- **Condition 1**: no step that a failure may lie in, and that no unit ran through, is followed by an entry. -/
def Cond1 (D : ι → MixRow p m C) : Prop := ∀ j, Hit D j → (∀ i, ¬(D i).Ran j) → ∀ i, (D i).start ≤ j

/-- **Condition 2**: for each cause `c`, `d = 0` is the only direction with `d ⬝ (z i - z k) ≥ 0` for every failure `i` of cause `c` without right truncation and every unit `k` that ran, after its entry, through every step in which `i` may have failed. -/
def Cond2 (D : ι → MixRow p m C) : Prop := ∀ (c : Fin C) (d : Fin p → ℝ),
  (∀ i A, Plain (D i) A → (∀ q ∈ A, q.2 = c) → ∀ k, (∀ q ∈ A, (D k).Ran q.1) → 0 ≤ d ⬝ᵥ ((D i).z - (D k).z)) → d = 0

/-- **Condition 3**: the window of each right-truncated unit holds the whole interval of some failure without right truncation. -/
def Cond3 (D : ι → MixRow p m C) : Prop := ∀ i t, (D i).tau = some t → ∃ k A, Plain (D k) A ∧ ∀ q ∈ A, (D i).start ≤ q.1 ∧ (q.1 : ℕ) < t

/-- The baselines can give every row a chance: each step has a cause that may strike in it, and each failure a step and a cause of its own that may. -/
def Able (D : ι → MixRow p m C) (may : Fin m → Fin C → Prop) : Prop := (∀ j, ∃ c, may j c) ∧ ∀ i A, (D i).what = .failed A → ∃ q ∈ A, may q.1 q.2

open Classical in
/-- No hazard in the steps in which no failure may lie and that no unit ran through. -/
noncomputable def rest (D : ι → MixRow p m C) (x : Par p m C) : Par p m C := (x.1, fun j => if Hit D j ∨ ∃ i, (D i).Ran j then x.2.1 j else 1, x.2.2)

lemma rest_past {x : Par p m C} (hx : Base D may x) (z : Fin p → ℝ) (j : Fin m) : past x z j ≤ past (rest D x) z j ∧ (Hit D j → past (rest D x) z j = past x z j) := by
  classical
  have e : ratio (rest D x) z j = ratio x z j := rfl
  unfold past
  rw [e]
  by_cases h : Hit D j ∨ ∃ i, (D i).Ran j
  · have : (rest D x).2.1 j = x.2.1 j := by simp only [rest, ite_eq_left h]
    rw [this]; exact ⟨le_rfl, fun _ => rfl⟩
  · have : (rest D x).2.1 j = 1 := by simp only [rest, ite_eq_right h]
    rw [this, one_rpow]; exact ⟨(past_mem hx z j).2, fun h2 => (h (.inl h2)).elim⟩

lemma rest_base {x : Par p m C} (hx : Base D may x) : Base D may (rest D x) := by
  classical
  refine ⟨fun j => ?_, hx.2.1, hx.2.2.1, hx.2.2.2.1, fun j hj => ?_⟩
  · simp only [rest]; split_ifs
    · exact hx.1 j
    · exact ⟨zero_le_one, le_rfl⟩
  · simp only [rest] at hj; split_ifs at hj
    · exact hx.2.2.2.2 j hj
    · exact (one_ne_zero hj).elim

lemma rest_upTo {x : Par p m C} (hx : Base D may x) (r : MixRow p m C) (k : ℕ) : r.upTo x k ≤ r.upTo (rest D x) k :=
  prod_le_prod₀ (fun j _ => (past_mem hx r.z j).1) fun j _ => (rest_past hx r.z j).1

variable [Fintype ι]

/-- *A step in which no failure may lie and that no unit ran through* may as well have no hazard: that makes no row's chance smaller, and no window's larger. -/
theorem rest_loses_nothing {x : Par p m C} (hD : ∀ i, (D i).Legal) (hx : Fine D may x) : Fine D may (rest D x) ∧ mixLik D x ≤ mixLik D (rest D x) := by
  classical
  have hs : ∀ i, (D i).seen x ≤ (D i).seen (rest D x) := fun i => by
    unfold MixRow.seen
    rcases hw : (D i).what with stop | A
    · exact rest_upTo hx.1 _ _
    · refine sum_le_sum fun q hq => ?_
      have h1 : fail (rest D x) (D i).z q.1 q.2 = fail x (D i).z q.1 q.2 := by
        have e := (rest_past hx.1 (D i).z q.1).2 ⟨i, A, hw, q, hq, rfl⟩
        have e2 : ratio (rest D x) (D i).z q.1 = ratio x (D i).z q.1 := rfl
        have e3 : (rest D x).2.2 q.1 q.2 * exp ((rest D x).1 q.2 ⬝ᵥ (D i).z) = x.2.2 q.1 q.2 * exp (x.1 q.2 ⬝ᵥ (D i).z) := rfl
        unfold fail; rw [e, e2, e3]
      rw [h1]; exact mul_le_mul_of_nonneg_right (rest_upTo hx.1 _ _) (fail_nonneg hx.1 _ _ _)
  have hw : ∀ i, (D i).window (rest D x) ≤ (D i).window x := fun i => by
    unfold MixRow.window
    rcases (D i).tau with _ | t
    · exact le_rfl
    · simp only; linarith [rest_upTo hx.1 (D i) t]
  have hb := rest_base (D := D) hx.1
  have p1 : ∀ i, 0 < (D i).seen (rest D x) := fun i => (hx.2 i).1.trans_le (hs i)
  have p2 : ∀ i, 0 < (D i).window (rest D x) := fun i => (p1 i).trans_le (seen_mem hb (hD i)).2
  refine ⟨⟨hb, fun i => ⟨p1 i, p2 i⟩⟩, sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hD i).1.le⟩
  exact log_le_log (div_pos (hx.2 i).1 (hx.2 i).2) (div_le_div₀ (p1 i).le (hs i) (p2 i) (hw i))

omit [Fintype ι] in
/-- There are parameters at which every row has a chance. -/
lemma fine_exists (hD : ∀ i, (D i).Legal) (hA : Able D may) : ∃ x : Par p m C, Fine D may x := by
  classical
  set k : Fin m → ℝ := fun j => ((univ.filter fun c => may j c).card : ℝ)
  have hk : ∀ j, 0 < k j := fun j => by
    obtain ⟨c, hc⟩ := hA.1 j
    exact Nat.cast_pos.2 (card_pos.2 ⟨c, by simpa using hc⟩)
  set x : Par p m C := (0, fun _ => 1 / 2, fun j c => if may j c then 1 / k j else 0)
  have hb : Base D may x := by
    refine ⟨fun j => by constructor <;> simp only [x] <;> norm_num, fun j c => ?_, fun j => ?_, fun j c h => by simp only [x, ite_eq_right h], fun j h => ?_⟩
    · simp only [x]; split_ifs
      · exact (one_div_pos.2 (hk j)).le
      · exact le_rfl
    · simp only [x]
      rw [← sum_filter, sum_const, nsmul_eq_mul]
      exact mul_one_div_cancel (hk j).ne'
    · simp only [x] at h; norm_num at h
  have hp : ∀ z j, 0 < past x z j ∧ past x z j < 1 := fun z j =>
    ⟨rpow_pos_of_pos (by simp only [x]; norm_num) _, rpow_lt_one (by simp only [x]; norm_num) (by simp only [x]; norm_num) (ratio_pos hb z j)⟩
  have hu : ∀ (r : MixRow p m C) s, 0 < r.upTo x s := fun r s => prod_pos fun j _ => (hp r.z j).1
  have hs : ∀ i, 0 < (D i).seen x := fun i => by
    unfold MixRow.seen
    rcases hw : (D i).what with stop | A
    · exact hu _ _
    · obtain ⟨q, hq, hm⟩ := hA.2 i A hw
      refine sum_pos' (fun q _ => mul_nonneg (hu _ _).le (fail_nonneg hb _ _ _)) ⟨q, hq, mul_pos (hu _ _) ?_⟩
      refine mul_pos (div_pos (mul_pos ?_ (exp_pos _)) (ratio_pos hb _ _)) (by linarith [(hp (D i).z q.1).2])
      simp only [x, ite_eq_left hm]; exact one_div_pos.2 (hk _)
  exact ⟨x, hb, fun i => ⟨hs i, (hs i).trans_le (seen_mem hb (hD i)).2⟩⟩

/-! ## The chances are continuous -/

section Continuous

variable {S : Set (Par p m C)}

lemma ratio_cont (z : Fin p → ℝ) (j : Fin m) : Continuous fun x : Par p m C => ratio x z j := by
  unfold ratio
  refine continuous_finsetSum _ fun c _ => Continuous.mul (by fun_prop) (continuous_exp.comp ?_)
  exact continuous_finsetSum _ fun k _ => Continuous.mul (by fun_prop) continuous_const

lemma past_cont (hS : ∀ x ∈ S, ∀ z j, 0 < ratio x z j) (z : Fin p → ℝ) (j : Fin m) : ContinuousOn (fun x : Par p m C => past x z j) S := by
  refine ContinuousOn.rpow (by fun_prop) (ratio_cont z j).continuousOn fun x hx => .inr (hS x hx z j)

lemma upTo_cont (hS : ∀ x ∈ S, ∀ z j, 0 < ratio x z j) (r : MixRow p m C) (k : ℕ) : ContinuousOn (fun x : Par p m C => r.upTo x k) S :=
  continuousOn_finsetProd _ fun j _ => past_cont hS r.z j

lemma fail_cont (hS : ∀ x ∈ S, ∀ z j, 0 < ratio x z j) (z : Fin p → ℝ) (j : Fin m) (c : Fin C) : ContinuousOn (fun x : Par p m C => fail x z j c) S := by
  have h1 : Continuous fun x : Par p m C => x.2.2 j c * exp (x.1 c ⬝ᵥ z) := by
    refine Continuous.mul (by fun_prop) (continuous_exp.comp ?_)
    exact continuous_finsetSum _ fun k _ => Continuous.mul (by fun_prop) continuous_const
  exact (h1.continuousOn.div (ratio_cont z j).continuousOn fun x hx => (hS x hx z j).ne').mul (continuousOn_const.sub (past_cont hS z j))

lemma seen_cont (hS : ∀ x ∈ S, ∀ z j, 0 < ratio x z j) (r : MixRow p m C) : ContinuousOn (fun x : Par p m C => r.seen x) S := by
  unfold MixRow.seen
  rcases r.what with stop | A
  · exact upTo_cont hS r stop
  · exact continuousOn_finsetSum _ fun q _ => (upTo_cont hS r q.1).mul (fail_cont hS r.z q.1 q.2)

lemma window_cont (hS : ∀ x ∈ S, ∀ z j, 0 < ratio x z j) (r : MixRow p m C) : ContinuousOn (fun x : Par p m C => r.window x) S := by
  unfold MixRow.window
  rcases r.tau with _ | t
  · exact continuousOn_const
  · exact continuousOn_const.sub (upTo_cont hS r t)

end Continuous

/-! ## The highest point -/

/-- **Theorem 5** of semiparametric.rst, with condition 2 as what the proof takes from it: bounds on the differences bound the coefficients. -/
theorem mixed_exists_of_bounded (hD : ∀ i, (D i).Legal) (hA : Able D may) (h1 : Cond1 D) (h2 : ∀ R c, ∃ B, ∀ b, Near D R c b → ‖b‖ ≤ B) (h3 : Cond3 D) : ∃ x : Par p m C, BestMix D may x := by
  classical
  obtain ⟨y, hy⟩ := fine_exists hD hA
  obtain ⟨e, he, he1, hpart⟩ := least_part (may := may) hD (mixLik D y)
  -- the coefficients
  choose B hB using fun c => h2 (-log (e / (1 + m * C) / -log (e / (1 + e)))) c
  set M : ℝ := ∑ c, ∑ i, |B c| * ∑ k, |(D i).z k|
  have hM : ∀ b : Fin C → Fin p → ℝ, (∀ c, ‖b c‖ ≤ B c) → ∀ c i, |b c ⬝ᵥ (D i).z| ≤ M := fun b hb c i => by
    have s1 : |b c ⬝ᵥ (D i).z| ≤ |B c| * ∑ k, |(D i).z k| := by
      rw [mul_sum]
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (((norm_le_pi_norm (b c) k).trans (hb c)).trans (le_abs_self _)) (abs_nonneg _)
    have nn : ∀ c i, 0 ≤ |B c| * ∑ k, |(D i).z k| := fun c i => mul_nonneg (abs_nonneg _) (sum_nonneg fun _ _ => abs_nonneg _)
    exact (s1.trans (single_le_sum (f := fun i => |B c| * ∑ k, |(D i).z k|) (fun i _ => nn c i) (mem_univ i))).trans
      (single_le_sum (f := fun c => ∑ i, |B c| * ∑ k, |(D i).z k|) (fun c _ => sum_nonneg fun i _ => nn c i) (mem_univ c))
  -- the numbers that the hazards and the windows stay above
  set η : ℝ := min 1 ((e / (1 + e)) ^ exp M)
  have hη : 0 < η := lt_min one_pos (rpow_pos_of_pos (by positivity) _)
  have pos : (1 : ℝ) ≤ 1 + m * C := by have : (0 : ℝ) ≤ m * C := by positivity
                                       linarith
  set δ : ℝ := 1 - (1 - e / (1 + m * C)) ^ exp (-(2 * M))
  have hδ : 0 < δ := by
    have e2 : 0 < e / (1 + m * C) := by positivity
    have e3 : e / (1 + m * C) ≤ 1 := (div_le_one (by linarith)).2 (by linarith)
    exact sub_pos.2 (rpow_lt_one (by linarith) (by linarith) (exp_pos _))
  -- a compact set that holds all parameters that are as good as `y`
  set P : Set (Par p m C) := {x | (∀ c, ‖x.1 c‖ ≤ B c) ∧ (∀ j, 0 ≤ x.2.1 j ∧ x.2.1 j ≤ 1) ∧ (∀ j c, 0 ≤ x.2.2 j c) ∧ (∀ j, ∑ c, x.2.2 j c = 1) ∧ (∀ j c, ¬may j c → x.2.2 j c = 0) ∧ ∀ j : Fin m, (∃ i, (j : ℕ) < (D i).start) → η ≤ x.2.1 j}
  have PB : ∀ x ∈ P, Base D may x := fun x hx => ⟨hx.2.1, hx.2.2.1, hx.2.2.2.1, hx.2.2.2.2.1, fun j hj i => by
    by_contra hno; push Not at hno
    have := hx.2.2.2.2.2 j ⟨i, hno⟩
    rw [hj] at this; exact absurd hη (not_lt.2 this)⟩
  have PE : ∀ x ∈ P, ∀ z j, 0 < ratio x z j := fun x hx z j => ratio_pos (PB x hx) z j
  have Pcl : IsClosed P := by
    simp only [P, Set.ofPred_and, Set.ofPred_forall]
    refine IsClosed.inter (isClosed_iInter fun c => isClosed_le (by fun_prop) continuous_const) (IsClosed.inter (isClosed_iInter fun j => IsClosed.inter (isClosed_le continuous_const (by fun_prop)) (isClosed_le (by fun_prop) continuous_const)) (IsClosed.inter (isClosed_iInter fun j => isClosed_iInter fun c => isClosed_le continuous_const (by fun_prop)) (IsClosed.inter (isClosed_iInter fun j => isClosed_eq (by fun_prop) continuous_const) (IsClosed.inter (isClosed_iInter fun j => isClosed_iInter fun c => isClosed_iInter fun _ => isClosed_eq (by fun_prop) continuous_const) (isClosed_iInter fun j => isClosed_iInter fun _ => isClosed_le continuous_const (by fun_prop))))))
  have Pc : IsCompact P := by
    refine IsCompact.of_isClosed_subset ((isCompact_univ_pi fun c => isCompact_closedBall (0 : Fin p → ℝ) (B c)).prod ((isCompact_univ_pi fun _ : Fin m => isCompact_Icc (a := (0 : ℝ)) (b := 1)).prod (isCompact_univ_pi fun _ : Fin m => isCompact_univ_pi fun _ : Fin C => isCompact_Icc (a := (0 : ℝ)) (b := 1)))) Pcl ?_
    intro x hx
    refine ⟨fun c _ => by simpa using hx.1 c, fun j _ => hx.2.1 j, fun j _ c _ => ⟨hx.2.2.1 j c, ?_⟩⟩
    rw [← hx.2.2.2.1 j]; exact single_le_sum (f := fun c => x.2.2 j c) (fun c _ => hx.2.2.1 j c) (mem_univ c)
  set K : Set (Par p m C) := {x | x ∈ P ∧ ∀ i, δ ≤ (D i).window x ∧ e * δ ≤ (D i).seen x}
  have Kc : IsCompact K := by
    have : K = ⋂ i : Option ι, match i with
        | none => P
        | some i => P ∩ {x | δ ≤ (D i).window x ∧ e * δ ≤ (D i).seen x} := by
      ext x; simp only [K, Set.mem_ofPred_eq, Set.mem_iInter]
      constructor
      · rintro ⟨h, h'⟩ (_ | i)
        · exact h
        · exact ⟨h, h' i⟩
      · intro h; exact ⟨h none, fun i => (h (some i)).2⟩
    refine Pc.of_isClosed_subset ?_ fun x hx => hx.1
    rw [this]
    refine isClosed_iInter fun i => ?_
    rcases i with _ | i
    · exact Pcl
    · have a := (window_cont PE (D i)).preimage_isClosed_of_isClosed Pcl (isClosed_Ici (a := δ))
      have b := (seen_cont PE (D i)).preimage_isClosed_of_isClosed Pcl (isClosed_Ici (a := e * δ))
      have := a.inter b
      convert this using 1
      ext x; simp only [Set.mem_inter_iff, Set.mem_ofPred_eq, Set.mem_preimage, Set.mem_Ici]; tauto
  have KP : K ⊆ P := fun x hx => hx.1
  have KF : ∀ x ∈ K, Fine D may x := fun x hx => ⟨PB x hx.1, fun i => ⟨(mul_pos he hδ).trans_le (hx.2 i).2, hδ.trans_le (hx.2 i).1⟩⟩
  have inK : ∀ x, Fine D may x → mixLik D y ≤ mixLik D x → rest D x ∈ K := fun x hx hyx => by
    obtain ⟨f1, f2⟩ := rest_loses_nothing hD hx
    have hp := hpart _ f1 (hyx.trans f2)
    have hb : ∀ c, ‖(rest D x).1 c‖ ≤ B c := fun c => hB c _ (gap_ge hD f1 he hp c)
    have hw := window_ge f1 (hM _ hb) he he1 hp h3
    refine ⟨⟨hb, f1.1.1, f1.1.2.1, f1.1.2.2.1, f1.1.2.2.2.1, fun j ⟨i, hi⟩ => ?_⟩, fun i => ⟨hw i, (mul_le_mul_of_nonneg_left (hw i) he.le).trans (hp i)⟩⟩
    by_cases hr : ∃ k, (D k).Ran j
    · obtain ⟨k, hk⟩ := hr
      exact (min_le_right _ _).trans (quota_ge f1.1 (fun c => hM _ hb c k) (by positivity) (past_ge hD f1 he (hp k) hk))
    · have hh : ¬Hit D j := fun hh => absurd (h1 j hh (fun k hk => hr ⟨k, hk⟩) i) (not_le.2 hi)
      have : (rest D x).2.1 j = 1 := by simp only [rest]; rw [ite_eq_right (by tauto)]
      rw [this]; exact min_le_left _ _
  have Lc : ContinuousOn (mixLik D) K := by
    refine continuousOn_finsetSum _ fun i _ => continuousOn_const.mul (ContinuousOn.log ?_ fun x hx => (div_pos ((KF x hx).2 i).1 ((KF x hx).2 i).2).ne')
    exact ((seen_cont PE (D i)).mono KP).div ((window_cont PE (D i)).mono KP) fun x hx => ((KF x hx).2 i).2.ne'
  obtain ⟨x, hx, hmax⟩ := Kc.exists_isMaxOn ⟨_, inK y hy le_rfl⟩ Lc
  refine ⟨x, KF x hx, fun v hv => ?_⟩
  by_cases hyv : mixLik D y ≤ mixLik D v
  · exact (rest_loses_nothing hD hv).2.trans (hmax (inK v hv hyv))
  · exact ((not_le.1 hyv).le.trans (rest_loses_nothing hD hy).2).trans (hmax (inK y hy le_rfl))

/-- **Theorem 5** of semiparametric.rst: with conditions 1, 2 and 3 there is a highest point. -/
theorem mixed_exists (hD : ∀ i, (D i).Legal) (hA : Able D may) (h1 : Cond1 D) (h2 : Cond2 D) (h3 : Cond3 D) : ∃ x : Par p m C, BestMix D may x := by
  classical
  refine mixed_exists_of_bounded hD hA h1 (fun R c => ?_) h3
  set V : Finset (Fin p → ℝ) := (univ.filter fun ik : ι × ι => ∃ A, Plain (D ik.1) A ∧ (∀ q ∈ A, q.2 = c) ∧ ∀ q ∈ A, (D ik.2).Ran q.1).image fun ik => (D ik.1).z - (D ik.2).z
  obtain ⟨B, hB⟩ := cone_bounded V (fun d hd => h2 c d fun i A hP hc k hk => hd _ (mem_image.2 ⟨(i, k), mem_filter.2 ⟨mem_univ _, A, hP, hc, hk⟩, rfl⟩)) R
  refine ⟨B, fun b hb => hB b fun v hv => ?_⟩
  obtain ⟨⟨i, k⟩, hik, rfl⟩ := mem_image.1 hv
  obtain ⟨A, hP, hc, hk⟩ := (mem_filter.1 hik).2
  obtain ⟨q, hq, h⟩ := hb i A hP hc
  exact h k (hk q hq)

/-- **Theorem 5** of semiparametric.rst with one covariate. Condition 2 is replaced by: for each cause, some failure of it without right truncation has, at each step in which it may lie, a unit that ran through it with a strictly higher `z`; and some such failure has at each step one with a strictly lower `z`. -/
theorem mixed_exists_one_covariate {D : ι → MixRow 1 m C} (hD : ∀ i, (D i).Legal) (hA : Able D may) (h1 : Cond1 D)
    (hi : ∀ c, ∃ i A, Plain (D i) A ∧ (∀ q ∈ A, q.2 = c) ∧ ∀ q ∈ A, ∃ k, (D k).Ran q.1 ∧ (D i).z 0 < (D k).z 0)
    (lo : ∀ c, ∃ i A, Plain (D i) A ∧ (∀ q ∈ A, q.2 = c) ∧ ∀ q ∈ A, ∃ k, (D k).Ran q.1 ∧ (D k).z 0 < (D i).z 0) (h3 : Cond3 D) : ∃ x : Par 1 m C, BestMix D may x :=
  mixed_exists_of_bounded hD hA h1 (fun R c => line_bounded (hi c) (lo c) R) h3

end Surpyval.SemiparametricMixed

#print axioms Surpyval.SemiparametricMixed.rest_loses_nothing
#print axioms Surpyval.SemiparametricMixed.mixed_exists
#print axioms Surpyval.SemiparametricMixed.mixed_exists_one_covariate
