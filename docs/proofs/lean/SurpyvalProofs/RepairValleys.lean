import SurpyvalProofs.RepairTwoPeaks

/-!
# Imperfect repair: the valleys at a constant rate (`docs/proofs/repair.rst`, Theorem 20)
-/

open Finset Real Polynomial

namespace Surpyval.RepairValleys

open RepairAges RepairRows Rows RepairBest RepairPeaks RepairTwoPeaks RepairProfile

/-- Rolle, counted: between two zeros of `f` there is one of its slope. -/
lemma zeros_of_slope {f f' : ℝ → ℝ} (hd : ∀ q, 0 < q → HasDerivAt f (f' q) q) {n : ℕ} (Z : Finset ℝ) (hZ : ∀ q ∈ Z, 0 < q ∧ f q = 0)
    (hn : #Z = n + 1) : ∃ Z' : Finset ℝ, (∀ q ∈ Z', 0 < q ∧ f' q = 0) ∧ #Z' = n := by
  classical
  set e := Z.orderEmbOfFin hn
  have he : ∀ i, 0 < e i ∧ f (e i) = 0 := fun i => hZ _ (Z.orderEmbOfFin_mem hn i)
  have step : ∀ i : Fin n, ∃ c ∈ Set.Ioo (e i.castSucc) (e i.succ), f' c = 0 := fun i => by
    have hlt : e i.castSucc < e i.succ := e.strictMono Fin.castSucc_lt_succ
    exact exists_hasDerivAt_eq_zero hlt
      (fun t ht => (hd t ((he _).1.trans_le ht.1)).continuousAt.continuousWithinAt) (by rw [(he _).2, (he _).2])
      fun t ht => hd t ((he _).1.trans ht.1)
  choose c hc hc0 using step
  have hmono : StrictMono c := fun i j hij => by
    refine (hc i).2.trans_le (le_trans ?_ (hc j).1.le)
    exact e.monotone (Fin.succ_le_castSucc_iff.2 hij)
  refine ⟨univ.image c, fun q hq => ?_, by rw [card_image_of_injective _ hmono.injective, card_univ, Fintype.card_fin]⟩
  obtain ⟨i, -, rfl⟩ := mem_image.1 hq
  exact ⟨(he _).1.trans (hc i).1, hc0 i⟩

variable {ι : Type*} [Fintype ι] {S : Rows ι 0}

/-- The rows after a failure. -/
def laterRows (S : Rows ι 0) : Finset ι := {r | 0 < S.d r}

/-- `S'` of the page. -/
noncomputable def slope₁ (S : Rows ι 0) (q : ℝ) : ℝ :=
  ∑ r ∈ laterRows S, ((if S.fail r then 1 / (q + S.x r / S.a r) else 0) -
    fails S / (∑ r, S.x r) * (S.a r * (log (S.a r * q + S.x r) - log (S.a r * q))))

/-- `S''` of the page. -/
noncomputable def slope₂ (S : Rows ι 0) (q : ℝ) : ℝ :=
  ∑ r ∈ laterRows S, ((if S.fail r then -1 / (q + S.x r / S.a r) ^ 2 else 0) +
    fails S / (∑ r, S.x r) * (S.x r / (q * (q + S.x r / S.a r))))

omit [Fintype ι] in
lemma v_eq (h : S.Legal) (h1 : ∀ r, S.d r ≤ 1) {r : ι} (hr : 0 < S.d r) (q : ℝ) : S.v r q = S.a r * q := by
  rw [v_linear h h1, sinceNew, ite_eq_right hr.ne']

lemma hasDeriv_slopeOne (h : S.Legal) (ht : ¬S.Tied) (h1 : ∀ r, S.d r ≤ 1) {q : ℝ} (hq : 0 < q) :
    HasDerivAt (slopeOne S) (slope₁ S q) q := by
  classical
  have hx := h.x_pos ht
  -- what a row adds
  set g : ι → ℝ → ℝ := fun r q => (if S.fail r then log (S.u r q) else 0) -
    fails S / (∑ r, S.x r) * (S.u r q * log (S.u r q) - S.v r q * log (S.v r q) - S.x r)
  have e : slopeOne S = fun q => ∑ r, g r q := by
    funext q; simp only [slopeOne, g]; rw [sum_filter, mul_sum, ← sum_sub_distrib]
  have e' : slope₁ S q = ∑ r, if 0 < S.d r then ((if S.fail r then 1 / (q + S.x r / S.a r) else 0) -
      fails S / (∑ r, S.x r) * (S.a r * (log (S.a r * q + S.x r) - log (S.a r * q)))) else 0 := by
    rw [slope₁, laterRows, sum_filter]
  rw [e, e']
  refine HasDerivAt.fun_sum fun r _ => ?_
  by_cases hd : 0 < S.d r
  · rw [ite_eq_left hd]
    have ha : 0 < S.a r := (h.later r hd).1.lead
    have hv : HasDerivAt (fun q => S.a r * q) (S.a r) q := by simpa using (hasDerivAt_id q).const_mul (S.a r)
    have hu : HasDerivAt (fun q => S.a r * q + S.x r) (S.a r) q := hv.add_const _
    have pv : 0 < S.a r * q := by positivity
    have pu : 0 < S.a r * q + S.x r := by have := hx r; positivity
    have d1 : HasDerivAt (fun q => if S.fail r then log (S.a r * q + S.x r) else 0) (if S.fail r then 1 / (q + S.x r / S.a r) else 0) q := by
      split_ifs
      · refine (hu.log pu.ne').congr_deriv ?_
        field_simp
      · exact hasDerivAt_const _ _
    have d2 : HasDerivAt (fun q => (S.a r * q + S.x r) * log (S.a r * q + S.x r) - S.a r * q * log (S.a r * q) - S.x r)
        (S.a r * (log (S.a r * q + S.x r) - log (S.a r * q))) q := by
      refine (((hu.mul (hu.log pu.ne')).sub (hv.mul (hv.log pv.ne'))).sub_const _).congr_deriv ?_
      field_simp; ring
    have d3 := d1.sub (d2.const_mul (fails S / (∑ r, S.x r)))
    refine d3.congr_of_eventuallyEq (Filter.Eventually.of_forall fun q => ?_)
    simp only [g, Rows.u, v_eq h h1 hd]; rfl
  · rw [ite_eq_right hd]
    have hv := (h.start r (Nat.eq_zero_of_not_pos hd)).2
    simp only [g, Rows.u, hv]
    exact hasDerivAt_const _ _

lemma hasDeriv_slope₁ (h : S.Legal) (ht : ¬S.Tied) {q : ℝ} (hq : 0 < q) : HasDerivAt (slope₁ S) (slope₂ S q) q := by
  refine HasDerivAt.fun_sum fun r hr => ?_
  have hx := h.x_pos ht r
  have ha : 0 < S.a r := (h.later r (mem_filter.1 hr).2).1.lead
  have hv : HasDerivAt (fun q => S.a r * q) (S.a r) q := by simpa using (hasDerivAt_id q).const_mul (S.a r)
  have hu : HasDerivAt (fun q => S.a r * q + S.x r) (S.a r) q := hv.add_const _
  have pv : 0 < S.a r * q := by positivity
  have pu : 0 < S.a r * q + S.x r := by positivity
  have pq : 0 < q + S.x r / S.a r := by positivity
  have d1 : HasDerivAt (fun q => if S.fail r then 1 / (q + S.x r / S.a r) else 0) (if S.fail r then -1 / (q + S.x r / S.a r) ^ 2 else 0) q := by
    split_ifs
    · simpa using ((hasDerivAt_id q).add_const (S.x r / S.a r)).fun_inv pq.ne'
    · exact hasDerivAt_const _ _
  have d2 : HasDerivAt (fun q => S.a r * (log (S.a r * q + S.x r) - log (S.a r * q))) (-(S.x r / (q * (q + S.x r / S.a r)))) q := by
    refine (((hu.log pu.ne').sub (hv.log pv.ne')).const_mul (S.a r)).congr_deriv ?_
    field_simp; ring
  refine (d1.sub (d2.const_mul (fails S / (∑ r, S.x r)))).congr_deriv ?_
  ring

/-- The numerator of `S''` over the denominator `q ∏ (q + a_r) ^ 2`. -/
noncomputable def numer [DecidableEq ι] (S : Rows ι 0) : ℝ[X] :=
  ∑ r ∈ laterRows S, ((if S.fail r then -X else 0) + C (fails S / (∑ r, S.x r) * S.x r) * (X + C (S.x r / S.a r))) *
    ∏ s ∈ (laterRows S).erase r, (X + C (S.x s / S.a s)) ^ 2

lemma numer_eval [DecidableEq ι] (h : S.Legal) (ht : ¬S.Tied) {q : ℝ} (hq : 0 < q) :
    (numer S).eval q = slope₂ S q * (q * ∏ s ∈ laterRows S, (q + S.x s / S.a s) ^ 2) := by
  rw [numer, eval_finsetSum, slope₂, sum_mul]
  refine sum_congr rfl fun r hr => ?_
  have hx := h.x_pos ht r
  have ha : 0 < S.a r := (h.later r (mem_filter.1 hr).2).1.lead
  have pq : 0 < q + S.x r / S.a r := by positivity
  rw [← mul_prod_erase _ _ hr, eval_mul, eval_prod]
  simp only [eval_pow, eval_add, eval_X, eval_C, eval_mul]
  rw [show ∀ a b c d : ℝ, a * (b * (c * d)) = (a * (b * c)) * d by intros; ring]
  congr 1
  split_ifs
  · simp only [eval_neg, eval_X]
    field_simp
  · simp only [eval_zero, zero_add]
    field_simp

lemma numer_degree [DecidableEq ι] : (numer S).natDegree ≤ 2 * #(laterRows S) - 1 := by
  refine natDegree_sum_le_of_forall_le _ _ fun r hr => ?_
  have hc : 0 < #(laterRows S) := card_pos.2 ⟨r, hr⟩
  have d1 : ((if S.fail r then -X else 0) + C (fails S / (∑ r, S.x r) * S.x r) * (X + C (S.x r / S.a r)) : ℝ[X]).natDegree ≤ 1 := by
    refine natDegree_add_le_of_degree_le ?_ ?_
    · split_ifs <;> simp
    · exact (natDegree_C_mul_le _ _).trans (by rw [natDegree_X_add_C])
  have d2 : (∏ s ∈ (laterRows S).erase r, (X + C (S.x s / S.a s)) ^ 2 : ℝ[X]).natDegree ≤ 2 * (#(laterRows S) - 1) := by
    refine (natDegree_prod_le _ _).trans ?_
    refine (sum_le_card_nsmul _ _ 2 fun s _ => ?_).trans (by rw [card_erase_of_mem hr, smul_eq_mul, mul_comm])
    exact natDegree_pow_le.trans (by rw [natDegree_X_add_C])
  exact natDegree_mul_le.trans (by omega)

/-- It is above 0 at `q = 0`, so it is not 0 throughout. -/
lemma numer_ne [DecidableEq ι] (h : S.Legal) (ht : ¬S.Tied) (h2 : ∃ r, 0 < S.d r) : numer S ≠ 0 := by
  have hN : (0 : ℝ) < fails S := by exact_mod_cast fails_pos h
  have hX := sum_x_pos h
  have : 0 < (numer S).eval 0 := by
    rw [numer, eval_finsetSum]
    obtain ⟨r, hr⟩ := h2
    refine sum_pos (fun r hr => ?_) ⟨r, by simp [laterRows, hr]⟩
    have hx := h.x_pos ht
    have ha : ∀ r ∈ laterRows S, 0 < S.a r := fun r hr => (h.later r (mem_filter.1 hr).2).1.lead
    rw [eval_mul, eval_prod]
    refine mul_pos ?_ (prod_pos fun s hs => ?_)
    · have hxr := hx r
      have har := ha r hr
      have : 0 < fails S / (∑ r, S.x r) * S.x r * (S.x r / S.a r) := by positivity
      split_ifs <;> simpa using this
    · have hxs := hx s
      have has := ha s (mem_of_mem_erase hs)
      simp only [eval_pow, eval_add, eval_X, eval_C, zero_add]; positivity
  intro e
  rw [e, eval_zero] at this
  exact lt_irrefl _ this

/-- **Theorem 20** of repair.rst, of rows: the best shape is 1 at no more than `2 k + 1` repairs above 0. -/
theorem valleys_at_most (h : S.Legal) (ht : ¬S.Tied) (h1 : ∀ r, S.d r ≤ 1) (h2 : ∃ r, 0 < S.d r) :
    {q | 0 < q ∧ ∀ b, 0 < b → profile S one q b ≤ profile S one q 1}.encard ≤ 2 * #(laterRows S) + 1 := by
  classical
  have hk : 0 < #(laterRows S) := by obtain ⟨r, hr⟩ := h2; exact card_pos.2 ⟨r, by simp [laterRows, hr]⟩
  by_contra hcon
  obtain ⟨Z, hZ, hcard⟩ := Set.exists_subset_encard_eq (Order.add_one_le_of_lt (not_le.1 hcon))
  have hfin : Z.Finite := Set.finite_of_encard_le_coe (k := 2 * #(laterRows S) + 1 + 1) (by rw [hcard]; norm_cast)
  obtain ⟨Z, rfl⟩ := hfin.exists_finset_coe
  have hZc : #Z = 2 * #(laterRows S) + 1 + 1 := by rw [Set.encard_coe_eq_coe_finsetCard] at hcard; exact_mod_cast hcard
  obtain ⟨Z₁, h3, h4⟩ := zeros_of_slope (fun q hq => hasDeriv_slopeOne h ht h1 hq) Z
    (fun q hq => ⟨(hZ hq).1, (best_shape_one h (hZ hq).1.le).1 (hZ hq).2⟩) hZc
  obtain ⟨Z₂, h5, h6⟩ := zeros_of_slope (fun q hq => hasDeriv_slope₁ h ht hq) Z₁ h3 h4
  have h7 : Z₂ ⊆ (numer S).roots.toFinset := fun q hq => by
    rw [Multiset.mem_toFinset, mem_roots (numer_ne h ht h2), IsRoot, numer_eval h ht (h5 q hq).1, (h5 q hq).2, zero_mul]
  have h8 := (card_le_card h7).trans ((Multiset.toFinset_card_le _).trans ((card_roots' _).trans numer_degree))
  omega

variable {κ : Type*} [Fintype κ]

/-- **Theorem 20** of repair.rst: of items under Kijima I or ARA with memory 1, without covariates and with no tied failure: with `k` rows after a
failure, the best shape is 1 at no more than `2 k + 1` repairs above 0. -/
theorem repair_valleys {R : Repair} (hR : R = .kijimaI ∨ R = .ara (some 1)) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) (h2 : ∃ i, 1 < (I i).gaps.length) (ht : ¬(ofItems R I).Tied) :
    {q | 0 < q ∧ ∀ b, 0 < b → profile (ofItems R I) one q b ≤ profile (ofItems R I) one q 1}.encard ≤
      2 * #({r | 0 < (r.2 : ℕ)} : Finset (Σ i, Fin (I i).gaps.length)) + 1 := by
  have hL : R.Legal := by rcases hR with rfl | rfl <;> simp [Repair.Legal]
  obtain ⟨i, hi⟩ := h2
  have key := valleys_at_most (ofItems_legal hL hI hf (rank_plain hf)) ht (fun r => power_le_one hR _) ⟨⟨i, 1, hi⟩, R.power_pos hL one_pos⟩
  have e : laterRows (ofItems R I) = ({r | 0 < (r.2 : ℕ)} : Finset (Σ i, Fin (I i).gaps.length)) := by
    ext r
    simp only [laterRows, mem_filter, mem_univ, true_and]
    exact ⟨fun h => Nat.pos_of_ne_zero fun e => by simp only [ofItems, e, R.power_zero, lt_irrefl] at h, fun h => R.power_pos hL h⟩
  rwa [e] at key

#print axioms valleys_at_most
#print axioms repair_valleys

end Surpyval.RepairValleys
