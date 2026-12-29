import SurpyvalProofs.SemiparametricOdds
import SurpyvalProofs.SemiparametricArrives

/-!
# Proportional odds with no entry after the first failure: the best answer

**Theorem 4** of `docs/proofs/semiparametric.rst`, for the likelihood `oddsLik` of `SemiparametricOdds.lean`.

* `odds_best_iff`: there is a best answer exactly if no direction of the coefficients has every failure at least as high as every unit last seen at its age or later;
* `odds_one_best`: it is the only one;
* `odds_flat_is_best`: a point where the slope is zero is it;
* `odds_climb`: the climb of Lemma B tends to it from any start.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricOdds

open SemiparametricOneLook SemiparametricLemmas

variable {p M : ℕ} {ι : Type*} [Fintype ι]

/-- `x` is a best answer: no parameters have a higher log-likelihood. -/
def BestOdds (D : ι → OddsRow p M) (x : Par p M) : Prop := Rises x ∧ ∀ y, Rises y → oddsLik D y ≤ oddsLik D x

/-- `d` agrees with the data: every failure is at least as high along it as every unit last seen at its age or later, failing or not. -/
def Agrees (D : ι → OddsRow p M) (d : Fin p → ℝ) : Prop := ∀ i j, (D i).failed → (D i).step ≤ (D j).step → d ⬝ᵥ (D j).z ≤ d ⬝ᵥ (D i).z

/-- No direction of the coefficients moves every unit by one number. (The baseline would take it up; the page leaves such a direction out.) -/
def NoShift (D : ι → OddsRow p M) : Prop := ∀ d : Fin p → ℝ, (∃ a, ∀ i, d ⬝ᵥ (D i).z = a) → d = 0

/-- The parts: one for each row and one for each step of the baseline. -/
noncomputable def part (D : ι → OddsRow p M) : ι ⊕ Fin M → ℝ → ℝ
  | .inl i, s => (D i).n * one (D i) * s - (D i).n * (1 + one (D i)) * log (1 + exp s)
  | .inr k, w => failedAt D k.succ * log (1 - exp (-w))

/-- Where a part is finite. -/
def fine : ι ⊕ Fin M → Set ℝ
  | .inl _ => Set.univ
  | .inr _ => Set.Ioi 0

/-- All `s` and `w`. -/
noncomputable def all (D : ι → OddsRow p M) : Par p M →ₗ[ℝ] (ι ⊕ Fin M → ℝ) := LinearMap.pi (Sum.elim (S D) W)

/-- The sum of the parts, and where it is finite. -/
noncomputable def total (D : ι → OddsRow p M) (u : ι ⊕ Fin M → ℝ) : ℝ := ∑ j, part D j (u j)
def Fine : Set (ι ⊕ Fin M → ℝ) := ⋂ j, (LinearMap.proj j : (ι ⊕ Fin M → ℝ) →ₗ[ℝ] ℝ) ⁻¹' fine j

omit [Fintype ι] in
lemma fine_iff (D : ι → OddsRow p M) (x : Par p M) : all D x ∈ Fine (ι := ι) ↔ Rises x := by
  simp only [Fine, Set.mem_iInter, Set.mem_preimage, LinearMap.proj_apply, Sum.forall, fine, Set.mem_univ, implies_true, true_and, Set.mem_Ioi]
  exact forall_congr' fun k => by simp [all, W_apply]

lemma total_eq (D : ι → OddsRow p M) {x : Par p M} (hx : Rises x) : total D (all D x) = oddsLik D x := by
  rw [oddsLik_eq D hx, total, Fintype.sum_sum_type, ell]
  simp [part, all]

lemma lo_strictMono : StrictMono lo := by
  refine strictMono_of_deriv_pos fun s => ?_
  rw [(deriv_lo s).deriv]; have := lo_pos s; exact mul_pos this.1 (by linarith)

lemma part_strict {D : ι → OddsRow p M} (hD : Legal D) (j : ι ⊕ Fin M) : StrictConcaveOn ℝ (fine j) (part D j) := by
  cases j with
  | inl i =>
    have d : ∀ s, HasDerivAt (part D (.inl i)) ((D i).n * one (D i) * 1 - (D i).n * (1 + one (D i)) * lo s) s := fun s =>
      ((hasDerivAt_id s).const_mul _).sub ((deriv_log1 s).const_mul _)
    refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ (fun s _ => (d s).continuousAt.continuousWithinAt) fun s _ t _ hst => ?_
    rw [(d s).deriv, (d t).deriv]
    have h1 := lo_strictMono hst
    have h2 : 0 < (D i).n * (1 + one (D i)) := mul_pos (hD.pos i) (by linarith [one_nonneg (D i)])
    nlinarith
  | inr k =>
    have d : ∀ w ∈ Set.Ioi (0:ℝ), HasDerivAt (part D (.inr k)) (failedAt D k.succ * bo w) w := fun w hw => (deriv_log2 hw).const_mul _
    refine StrictAntiOn.strictConcaveOn_of_deriv (convex_Ioi 0) (fun s hs => (d s hs).continuousAt.continuousWithinAt) fun s hs t ht hst => ?_
    simp only [interior_Ioi] at hs ht
    rw [(d s hs).deriv, (d t ht).deriv]
    refine mul_lt_mul_of_pos_left ?_ (failedAt_pos hD _)
    have a := sub_pos.2 (one_lt_exp_iff.2 hs)
    exact one_div_lt_one_div_of_lt a (sub_lt_sub_right (exp_lt_exp.2 hst) 1)

lemma log1_ge (s : ℝ) : 0 ≤ log (1 + exp s) ∧ s ≤ log (1 + exp s) := by
  have := exp_pos s
  exact ⟨log_nonneg (by linarith), by rw [le_log_iff_exp_le (by positivity)]; linarith⟩

lemma part_nonpos {D : ι → OddsRow p M} (hD : Legal D) (j : ι ⊕ Fin M) : ∀ s ∈ fine j, part D j s ≤ 0 := by
  cases j with
  | inl i =>
    intro s _
    have h := log1_ge s; have hn := hD.pos i
    simp only [part, one]
    split_ifs <;> nlinarith
  | inr k =>
    intro w hw
    have h1 : exp (-w) < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 (neg_lt_zero.2 hw)
    exact mul_nonpos_of_nonneg_of_nonpos (failedAt_pos hD _).le (log_nonpos (by linarith) (by linarith [exp_pos (-w)]))

lemma part_cont {D : ι → OddsRow p M} (j : ι ⊕ Fin M) : ContinuousOn (part D j) (fine j) := by
  cases j with
  | inl i => exact fun s _ => (((hasDerivAt_id s).const_mul _).sub ((deriv_log1 s).const_mul _)).continuousAt.continuousWithinAt
  | inr k => exact fun w hw => ((deriv_log2 hw).const_mul _).continuousAt.continuousWithinAt

lemma part_closed {D : ι → OddsRow p M} (hD : Legal D) (j : ι ⊕ Fin M) : ClosedFn (fine j) (part D j) := fun t => by
  cases j with
  | inl i =>
    have e : {u | u ∈ fine (.inl i : ι ⊕ Fin M) ∧ t ≤ part D (.inl i) u} = part D (.inl i) ⁻¹' Set.Ici t := by ext; simp [fine]
    rw [e]; exact isClosed_Ici.preimage (continuousOn_univ.1 (part_cont (.inl i)))
  | inr k =>
    have hd := failedAt_pos hD k.succ
    -- `log (1 - exp (-w)) ≥ t / D` says `w ≥` a number above 0
    by_cases ht : 0 ≤ t
    · have e : {u | u ∈ fine (.inr k : ι ⊕ Fin M) ∧ t ≤ part D (.inr k) u} = ∅ := by
        refine Set.eq_empty_of_forall_notMem fun w ⟨hw, h⟩ => ?_
        have h1 : exp (-w) < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 (neg_lt_zero.2 hw)
        have h2 : log (1 - exp (-w)) < 0 := log_neg (by linarith) (by linarith [exp_pos (-w)])
        have : part D (.inr k) w < 0 := mul_neg_of_pos_of_neg hd h2
        linarith
      rw [e]; exact isClosed_empty
    · push Not at ht
      have hq : exp (t / failedAt D k.succ) < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 (div_neg_of_neg_of_pos ht hd)
      have e : {u | u ∈ fine (.inr k : ι ⊕ Fin M) ∧ t ≤ part D (.inr k) u} = Set.Ici (-log (1 - exp (t / failedAt D k.succ))) := by
        ext w
        have key : ∀ w, 0 < w → (t ≤ part D (.inr k) w ↔ -log (1 - exp (t / failedAt D k.succ)) ≤ w) := fun w hw => by
          have h1 : exp (-w) < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 (neg_lt_zero.2 hw)
          simp only [part]
          rw [← div_le_iff₀' hd, le_log_iff_exp_le (show 0 < 1 - exp (-w) by linarith), neg_le, le_log_iff_exp_le (show 0 < 1 - exp (t / failedAt D k.succ) by linarith)]
          constructor <;> intro h <;> linarith
        constructor
        · rintro ⟨hw, h⟩; exact (key w hw).1 h
        · intro h
          have hw : 0 < w := lt_of_lt_of_le (neg_pos.2 (log_neg (by linarith) (by linarith [exp_pos (t / failedAt D k.succ)]))) h
          exact ⟨hw, (key w hw).2 h⟩
      rw [e]; exact isClosed_Ici

lemma total_strict {D : ι → OddsRow p M} (hD : Legal D) : StrictConcaveOn ℝ (Fine (ι := ι) (M := M)) (total D) :=
  strict_sum (fun j => (LinearMap.proj j : (ι ⊕ Fin M → ℝ) →ₗ[ℝ] ℝ)) (part_strict hD) fun _ _ h => funext h

lemma total_closed {D : ι → OddsRow p M} (hD : Legal D) : ClosedFn (Fine (ι := ι) (M := M)) (total D) := by
  refine closed_sum (F := fun j (u : ι ⊕ Fin M → ℝ) => part D j (u j)) (fun j t => ?_) (fun j => ?_) fun j u hu => part_nonpos hD j _ hu
  · have h : IsClosed ((fun u : ι ⊕ Fin M → ℝ => u j) ⁻¹' {v | v ∈ fine j ∧ t ≤ part D j v}) := (part_closed hD j t : IsClosed _).preimage (continuous_apply j)
    exact h
  · exact (part_cont j).comp (continuous_apply j).continuousOn fun u hu => hu

/-- A best answer is a highest point of Lemma A, with `w ≥ 0`. -/
lemma best_iff (D : ι → OddsRow p M) (x : Par p M) : BestOdds D x ↔ Best (Poly (W (p := p) (M := M)) 0) (all D) Fine (total D) x := by
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨fun k => (sub_pos.2 (h1 k)).le, (fine_iff D x).2 h1, fun y _ hy => by
      have hy := (fine_iff D y).1 hy; rw [total_eq D hy, total_eq D h1]; exact h2 y hy⟩
  · rintro ⟨-, h1, h2⟩
    have h1 := (fine_iff D x).1 h1
    exact ⟨h1, fun y hy => by have := h2 y (fun k => (sub_pos.2 (hy k)).le) ((fine_iff D y).2 hy); rwa [total_eq D hy, total_eq D h1] at this⟩

omit [Fintype ι] in
lemma all_zero {D : ι → OddsRow p M} (hD : ∀ k, ∃ i, (D i).failed ∧ (D i).step = k) (hs : NoShift D) {w : Par p M} (h1 : ∀ i, S D i w = 0) (h2 : ∀ k, W k w = 0) : w = 0 := by
  have hg : ∀ k, w.2 k = w.2 0 := fun k => by
    induction k using Fin.induction with
    | zero => rfl
    | succ k ih => have := h2 k; rw [W_apply] at this; linarith
  have hd : w.1 = 0 := hs _ ⟨-w.2 0, fun i => by have := h1 i; rw [S_apply, hg] at this; linarith⟩
  refine Prod.ext hd (funext fun k => ?_)
  obtain ⟨i, -, rfl⟩ := hD k
  have := h1 i; rw [S_apply, hd, zero_dotProduct, add_zero] at this; exact this

lemma falls_failure {D : ι → OddsRow p M} (hD : Legal D) {i : ι} (hi : (D i).failed) (x : Par p M) {w : Par p M} (hw : S D i w ≠ 0) : Falls (all D) Fine (total D) x w := by
  refine falls_of_part (F := fun j (u : ι ⊕ Fin M → ℝ) => part D j (u j)) (fun j u hu => part_nonpos hD j _ hu) (.inl i) fun t => ?_
  have h1 : Filter.Tendsto (fun s : ℝ => |S D i x + S D i w * s|) Filter.atTop Filter.atTop := by
    rcases lt_or_gt_of_ne hw with h | h
    · exact Filter.tendsto_abs_atBot_atTop.comp (Filter.tendsto_atBot_add_const_left _ _ (Filter.tendsto_id.const_mul_atTop_of_neg h))
    · exact Filter.tendsto_abs_atTop_atTop.comp (Filter.tendsto_atTop_add_const_left _ _ (Filter.tendsto_id.const_mul_atTop h))
  filter_upwards [(h1.const_mul_atTop (hD.pos i)).eventually_gt_atTop (-t)] with s hs _
  have e : all D (x + s • w) (.inl i) = S D i x + S D i w * s := by simp [all, mul_comm]
  rw [e]
  have h2 := log1_ge (S D i x + S D i w * s)
  have h3 : |S D i x + S D i w * s| ≤ 2 * log (1 + exp (S D i x + S D i w * s)) - (S D i x + S D i w * s) := abs_le'.2 ⟨by linarith, by linarith⟩
  have := mul_le_mul_of_nonneg_left h3 (hD.pos i).le
  simp only [part, one, hi, ite_true]; linarith

lemma falls_running {D : ι → OddsRow p M} (hD : Legal D) {i : ι} (hi : ¬(D i).failed) (x : Par p M) {w : Par p M} (hw : 0 < S D i w) : Falls (all D) Fine (total D) x w := by
  refine falls_of_part (F := fun j (u : ι ⊕ Fin M → ℝ) => part D j (u j)) (fun j u hu => part_nonpos hD j _ hu) (.inl i) fun t => ?_
  have h1 : Filter.Tendsto (fun s : ℝ => S D i x + S D i w * s) Filter.atTop Filter.atTop := Filter.tendsto_atTop_add_const_left _ _ (Filter.tendsto_id.const_mul_atTop hw)
  filter_upwards [(h1.const_mul_atTop (hD.pos i)).eventually_gt_atTop (-t)] with s hs _
  have e : all D (x + s • w) (.inl i) = S D i x + S D i w * s := by simp [all, mul_comm]
  rw [e]
  have := mul_le_mul_of_nonneg_left (log1_ge (S D i x + S D i w * s)).2 (hD.pos i).le
  simp only [part, one, hi]; simp; linarith

/-- A baseline to start from. -/
def start0 : Par p M := (0, fun k => (k : ℝ))

lemma start_rises : Rises (start0 : Par p M) := fun k => by simp [start0]

/-- If no direction agrees with the data, the log-likelihood goes to minus infinity along every open direction but 0. -/
lemma open_falls {D : ι → OddsRow p M} (hD : Legal D) (hno : ¬∃ d, d ≠ 0 ∧ Agrees D d) {w : Par p M} (hw0 : w ≠ 0) (hw : ∀ k, 0 ≤ W k w) :
    ∃ x ∈ Poly (W (p := p) (M := M)) 0, all D x ∈ Fine (ι := ι) ∧ Falls (all D) Fine (total D) x w := by
  refine ⟨start0, fun k => (sub_pos.2 (start_rises k)).le, (fine_iff D _).2 start_rises, ?_⟩
  by_contra hf
  have f1 : ∀ i, (D i).failed → S D i w = 0 := fun i hi => by by_contra h; exact hf (falls_failure hD hi _ h)
  have f2 : ∀ i, S D i w ≤ 0 := fun i => by
    by_cases hi : (D i).failed
    · exact (f1 i hi).le
    · by_contra h; exact hf (falls_running hD hi _ (not_le.1 h))
  have mono : Monotone w.2 := Fin.monotone_iff_le_succ.2 fun k => by have := hw k; rw [W_apply] at this; linarith
  have hd : w.1 = 0 := by
    by_contra h
    refine hno ⟨w.1, h, fun i j hi hij => ?_⟩
    have a := f1 i hi; have b := f2 j; have c := mono hij
    rw [S_apply] at a b; linarith
  have hg : w.2 = 0 := funext fun k => by
    obtain ⟨i, hi, rfl⟩ := hD.fails k
    have := f1 i hi; rw [S_apply, hd, zero_dotProduct, add_zero] at this; exact this
  exact hw0 (Prod.ext hd hg)

/-- **Theorem 4** of semiparametric.rst, existence: there is a best answer exactly if no direction `d ≠ 0` of the coefficients agrees with the data. -/
theorem odds_best_iff {D : ι → OddsRow p M} (hD : Legal D) (hs : NoShift D) : (∃ x, BestOdds D x) ↔ ¬∃ d, d ≠ 0 ∧ Agrees D d := by
  constructor
  · rintro ⟨x, hx, best⟩ ⟨d, hd0, hd⟩
    choose f hf1 hf2 using hD.fails
    set w : Par p M := (d, fun k => -(d ⬝ᵥ (D (f k)).z)) with hw
    have s1 : ∀ i, (D i).failed → S D i w = 0 := fun i hi => by
      have a := hd i (f (D i).step) hi (hf2 _).ge
      have b := hd (f (D i).step) i (hf1 _) (hf2 _).le
      simp only [S_apply, hw]; linarith
    have s2 : ∀ i, S D i w ≤ 0 := fun i => by
      have b := hd (f (D i).step) i (hf1 _) (hf2 _).le
      simp only [S_apply, hw]; linarith
    have s3 : ∀ k, 0 ≤ W k w := fun k => by
      have b := hd (f k.castSucc) (f k.succ) (hf1 _) (by rw [hf2, hf2]; exact Fin.castSucc_lt_succ.le)
      simp only [W_apply, hw]; linarith
    have hy : Rises (x + w) := fun k => by have a := hx k; have b := s3 k; rw [W_apply] at b; simp only [Prod.snd_add, Pi.add_apply]; linarith
    have key : ∀ j, part D j (all D x j) ≤ part D j (all D (x + w) j) := fun j => by
      cases j with
      | inl i =>
        have e : all D (x + w) (.inl i) = S D i x + S D i w := by simp [all]
        have e0 : all D x (.inl i) = S D i x := by simp [all]
        rw [e, e0]
        by_cases hi : (D i).failed
        · rw [s1 i hi, add_zero]
        · have : log (1 + exp (S D i x + S D i w)) ≤ log (1 + exp (S D i x)) := log_le_log (by positivity) (by linarith [exp_le_exp.2 (show S D i x + S D i w ≤ S D i x by linarith [s2 i])])
          have := mul_le_mul_of_nonneg_left this (hD.pos i).le
          simp only [part, one, hi]; simp; linarith
      | inr k =>
        have e : all D (x + w) (.inr k) = W k x + W k w := by simp [all]
        have e0 : all D x (.inr k) = W k x := by simp [all]
        rw [e, e0]
        have hp : 0 < W k x := sub_pos.2 (hx k)
        have h1 : exp (-W k x) < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 (by linarith)
        exact mul_le_mul_of_nonneg_left (log_le_log (by linarith) (by linarith [exp_le_exp.2 (show -(W k x + W k w) ≤ -W k x by linarith [s3 k])])) (failedAt_pos hD _).le
    have strict : ∃ j, part D j (all D x j) < part D j (all D (x + w) j) := by
      by_contra hno
      push Not at hno
      refine hd0 (congrArg Prod.fst (all_zero hD.fails hs (w := w) (fun i => ?_) fun k => ?_))
      · by_contra h
        have hlt := lt_of_le_of_ne (s2 i) h
        have hi : ¬(D i).failed := fun hi => h (s1 i hi)
        have e : all D (x + w) (.inl i) = S D i x + S D i w := by simp [all]
        have e0 : all D x (.inl i) = S D i x := by simp [all]
        have hc := hno (.inl i)
        rw [e, e0] at hc
        have : log (1 + exp (S D i x + S D i w)) < log (1 + exp (S D i x)) := log_lt_log (by positivity) (by linarith [exp_lt_exp.2 (show S D i x + S D i w < S D i x by linarith)])
        have := mul_lt_mul_of_pos_left this (hD.pos i)
        simp only [part, one, hi] at hc; simp at hc; linarith
      · by_contra h
        have hlt := lt_of_le_of_ne (s3 k) (Ne.symm h)
        have e : all D (x + w) (.inr k) = W k x + W k w := by simp [all]
        have e0 : all D x (.inr k) = W k x := by simp [all]
        have hc := hno (.inr k)
        rw [e, e0] at hc
        have hp : 0 < W k x := sub_pos.2 (hx k)
        have h1 : exp (-W k x) < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 (by linarith)
        have : log (1 - exp (-W k x)) < log (1 - exp (-(W k x + W k w))) := log_lt_log (by linarith) (by linarith [exp_lt_exp.2 (show -(W k x + W k w) < -W k x by linarith)])
        have := mul_lt_mul_of_pos_left this (failedAt_pos hD k.succ)
        simp only [part] at hc; linarith
    obtain ⟨j, hj⟩ := strict
    have := sum_lt_sum (fun j _ => key j) ⟨j, mem_univ j, hj⟩
    have h2 := best _ hy
    rw [← total_eq D hx, ← total_eq D hy] at h2
    exact absurd this (not_lt.2 h2)
  · intro hno
    obtain ⟨x, hx⟩ := lemmaA_exists (total_strict hD).concaveOn (total_closed hD) (A := W (p := p) (M := M)) (b := 0) (M := all D)
      ⟨_, fun k => (sub_pos.2 (start_rises k)).le, (fine_iff D _).2 start_rises⟩ fun w hw hMw => open_falls hD hno (by rintro rfl; exact hMw (map_zero _)) hw
    exact ⟨x, (best_iff D x).2 hx⟩

/-- **Theorem 4** of semiparametric.rst: there is one best answer at most. -/
theorem odds_one_best {D : ι → OddsRow p M} (hD : Legal D) (hs : NoShift D) {x y : Par p M} (hx : BestOdds D x) (hy : BestOdds D y) : x = y :=
  lemmaA_one (total_strict hD) (fun w hw => all_zero hD.fails hs (fun i => by simpa [all] using congrFun hw (.inl i)) fun k => by simpa [all] using congrFun hw (.inr k))
    ((best_iff D x).1 hx) ((best_iff D y).1 hy)

/-- **Theorem 4** of semiparametric.rst: a point where the slope is zero is a best answer. -/
theorem odds_flat_is_best {D : ι → OddsRow p M} (hD : Legal D) {x : Par p M} (hx : Rises x) (flat : ∀ v, oddsSlope D x v = 0) : BestOdds D x := by
  refine ⟨hx, fun y hy => ?_⟩
  have hc : ConcaveOn ℝ (Set.Icc 0 1) fun t : ℝ => oddsLik D (x + t • (y - x)) := by
    have hr : ∀ t ∈ Set.Icc (0:ℝ) 1, Rises (x + t • (y - x)) := fun t ht k => by
      have a := hx k; have b := hy k
      simp only [Prod.snd_add, Prod.smul_snd, Prod.snd_sub, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
      rcases ht.1.eq_or_lt with h | h
      · rw [← h]; linarith
      · nlinarith [mul_pos h (sub_pos.2 b), mul_nonneg (sub_nonneg.2 ht.2) (sub_pos.2 a).le]
    refine ⟨convex_Icc 0 1, fun s hs t ht a b ha hb hab => ?_⟩
    have h1 := (total_strict hD).concaveOn.2 ((fine_iff D _).2 (hr s hs)) ((fine_iff D _).2 (hr t ht)) ha hb hab
    have hm : a • s + b • t ∈ Set.Icc (0:ℝ) 1 := convex_Icc 0 1 hs ht ha hb hab
    have e : a • all D (x + s • (y - x)) + b • all D (x + t • (y - x)) = all D (x + (a • s + b • t) • (y - x)) := by
      rw [← map_smul, ← map_smul, ← map_add]; congr 1
      obtain rfl : b = 1 - a := by linarith
      simp only [smul_eq_mul]; module
    rw [e, total_eq D (hr s hs), total_eq D (hr t ht), total_eq D (hr _ hm)] at h1
    exact h1
  have h2 := hc.slope_le_of_hasDerivAt (by simp) (by simp) one_pos (oddsLik_derivs D hx (y - x)).1
  rw [flat, slope_def_field] at h2
  simpa using h2

/-! ## The climb -/

/-- The parameters as a list of numbers, with the usual distance. -/
abbrev Nums (p M : ℕ) := EuclideanSpace ℝ (Fin p ⊕ Fin (M + 1))

/-- The coefficients and the baseline of the list. -/
noncomputable def par : Nums p M →ₗ[ℝ] Par p M where
  toFun x := (fun i => x (.inl i), fun k => x (.inr k))
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

lemma par_inj {w : Nums p M} (h : par w = 0) : w = 0 := by
  ext j
  cases j with
  | inl i => exact congrFun (congrArg Prod.fst h) i
  | inr k => exact congrFun (congrArg Prod.snd h) k

lemma par_onto (y : Par p M) : ∃ x : Nums p M, par x = y := ⟨WithLp.toLp 2 (Sum.elim y.1 y.2), rfl⟩

lemma fine_open : IsOpen (Fine (ι := ι) (M := M)) := by
  refine isOpen_iInter_of_finite fun j => IsOpen.preimage (continuous_apply j) ?_
  cases j with
  | inl i => exact isOpen_univ
  | inr k => exact isOpen_Ioi

lemma total_smooth (D : ι → OddsRow p M) : ContDiffOn ℝ 2 (total D) (Fine (ι := ι) (M := M)) := by
  refine ContDiffOn.sum fun j _ => ?_
  have hp : ContDiff ℝ 2 fun u : ι ⊕ Fin M → ℝ => u j := (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : ι ⊕ Fin M => ℝ) j).contDiff
  cases j with
  | inl i =>
    have h : ContDiff ℝ 2 (part D (.inl i)) := (contDiff_const.mul contDiff_id).sub (contDiff_const.mul ((contDiff_const.add contDiff_exp).log fun s => by positivity))
    exact (h.comp hp).contDiffOn
  | inr k =>
    have h : ContDiffOn ℝ 2 (part D (.inr k)) (Set.Ioi 0) := contDiffOn_const.mul ((contDiff_const.sub (contDiff_exp.comp contDiff_neg)).contDiffOn.log fun w hw => by
      have : exp (-w) < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 (neg_lt_zero.2 hw)
      exact (sub_pos.2 this).ne')
    exact h.comp hp.contDiffOn fun u hu => Set.mem_iInter.1 hu (.inr k)

/-- **Theorem 4** of semiparametric.rst, the climb: if no direction agrees with the data, the climb of Lemma B, in the coefficients and the logs of the baseline odds, tends to the best answer from any start. (`oddsLik` is the function that is climbed, `total_eq`.) -/
theorem odds_climb {D : ι → OddsRow p M} (hD : Legal D) (hs : NoShift D) (hno : ¬∃ d, d ≠ 0 ∧ Agrees D d) {x₀ : Nums p M} (h0 : Rises (par x₀)) :
    ∃ a, BestOdds D (par a) ∧ ∀ x : ℕ → Nums p M, x 0 = x₀ →
      (∀ k, SemiparametricClimb.Step (Poly (fun k => (W k).comp par) 0) {x | Rises (par x)} (fun x => total D (all D (par x))) (slopeAt ((all D).comp par) (total D)) (x k) (x (k + 1))) →
      Filter.Tendsto x Filter.atTop (nhds a) := by
  have inj : ∀ w : Nums p M, ((all D).comp par) w = 0 → w = 0 := fun w hw =>
    par_inj (all_zero hD.fails hs (fun i => by simpa [all] using congrFun hw (.inl i)) fun k => by simpa [all] using congrFun hw (.inr k))
  obtain ⟨z, hz⟩ := par_onto (start0 : Par p M)
  obtain ⟨a, h1, h2, -⟩ := climb_arrives (A := fun k => (W k).comp par) (b := 0) (M := (all D).comp par) (total_strict hD) (total_closed hD) fine_open (total_smooth D) inj (fun w hw0 hw => by
      obtain ⟨x, a1, a2, a3⟩ := open_falls hD hno (w := par w) (fun h => hw0 (par_inj h)) hw
      obtain ⟨y, rfl⟩ := par_onto x
      exact ⟨y, a1, a2, a3⟩) (x₀ := x₀) (fun k => (sub_pos.2 (h0 k)).le) ((fine_iff D _).2 h0)
  refine ⟨a, (best_iff D _).2 ⟨h1.1, h1.2.1, fun y hy hyU => ?_⟩, fun x hx0 hx => h2 x hx0 fun k => ?_⟩
  · obtain ⟨y, rfl⟩ := par_onto y
    exact h1.2.2 y hy hyU
  · have e : {x | Rises (par x)} = ((all D).comp par) ⁻¹' (Fine (ι := ι) (M := M)) := by ext x; exact (fine_iff D (par x)).symm
    have := hx k; rw [e] at this; exact this

#print axioms odds_climb
#print axioms odds_best_iff
#print axioms odds_one_best
#print axioms odds_flat_is_best

end Surpyval.SemiparametricOdds
