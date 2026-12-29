import Mathlib

/-!
# How often a mix of logs and polynomials can be 0

The claim in the proof of Theorem 31 of other_measures.rst. A sum of products of at most `d` of the `log (p i - g)`, `i < k`, each with a polynomial in `g` of degree at most `D` before it,
is 0 throughout an interval below all `p i`, or at no more places of it than a number that depends on `k`, `d` and `D` alone. (With rational functions before the products, multiply by what is below them.)
-/

open Set Real Filter Topology

namespace Surpyval.OtherMeasuresPlotZeros

/-- Polynomials in `g`, and polynomials in the logs with those before them. -/
abbrev Co := Polynomial ℝ
abbrev Mix (k : ℕ) := MvPolynomial (Fin k) Co

variable {k : ℕ}

/-- The value at `g`. -/
noncomputable def ev (p : Fin k → ℝ) (g : ℝ) : Mix k →+* ℝ := MvPolynomial.eval₂Hom (Polynomial.evalRingHom g) fun i => log (p i - g)

lemma ev_C (p : Fin k → ℝ) (g : ℝ) (R : Co) : ev p g (MvPolynomial.C R) = R.eval g := by simp [ev]
lemma ev_X (p : Fin k → ℝ) (g : ℝ) (i : Fin k) : ev p g (MvPolynomial.X i) = log (p i - g) := by simp [ev]

/-! ## The slope -/

/-- The slopes of the polynomials before the products. -/
noncomputable def dCo (q : Mix k) : Mix k := ∑ m ∈ q.support, MvPolynomial.monomial m (Polynomial.derivative (q.coeff m))

lemma coeff_dCo (q : Mix k) (m : Fin k →₀ ℕ) : (dCo q).coeff m = Polynomial.derivative (q.coeff m) := by
  classical
  rw [dCo, MvPolynomial.coeff_sum]
  simp only [MvPolynomial.coeff_monomial]
  rw [Finset.sum_ite_eq q.support m fun n => Polynomial.derivative (q.coeff n)]
  split_ifs with h
  · rfl
  · rw [MvPolynomial.notMem_support_iff.1 h, Polynomial.derivative_zero]

lemma dCo_add (q r : Mix k) : dCo (q + r) = dCo q + dCo r := by
  ext1 m; simp only [coeff_dCo, MvPolynomial.coeff_add, Polynomial.derivative_add]

lemma dCo_mul_X (q : Mix k) (i : Fin k) : dCo (q * MvPolynomial.X i) = dCo q * MvPolynomial.X i := by
  classical
  ext1 m
  simp only [coeff_dCo, MvPolynomial.coeff_mul_X']
  split_ifs <;> simp [coeff_dCo]

lemma dCo_C (R : Co) : dCo (MvPolynomial.C R : Mix k) = MvPolynomial.C (Polynomial.derivative R) := by
  classical
  ext1 m
  simp only [coeff_dCo, MvPolynomial.coeff_C]
  split_ifs <;> simp

lemma hasDerivAt_ev (p : Fin k → ℝ) {g : ℝ} (hg : ∀ i, g < p i) (q : Mix k) :
    HasDerivAt (fun g => ev p g q) (ev p g (dCo q) + ∑ i, -(1 / (p i - g)) * ev p g (MvPolynomial.pderiv i q)) g := by
  classical
  induction q using MvPolynomial.induction_on with
  | C R =>
    simp only [ev_C, dCo_C, MvPolynomial.pderiv_C, map_zero, mul_zero, Finset.sum_const_zero, add_zero]
    exact R.hasDerivAt g
  | add q r hq hr =>
    refine ((hq.add hr).congr_of_eventuallyEq (Eventually.of_forall fun g => by simp only [map_add, Pi.add_apply])).congr_deriv ?_
    simp only [dCo_add, map_add, mul_add, Finset.sum_add_distrib]; ring
  | mul_X q j hq =>
    have hl : HasDerivAt (fun g => log (p j - g)) (-(1 / (p j - g))) g :=
      (((hasDerivAt_id g).const_sub (p j)).log (sub_pos.2 (hg j)).ne').congr_deriv (by simp only [id]; ring)
    refine ((hq.mul hl).congr_of_eventuallyEq (Eventually.of_forall fun g => by simp only [map_mul, ev_X, Pi.mul_apply])).congr_deriv ?_
    have e : ∀ i, -(1 / (p i - g)) * ev p g (MvPolynomial.pderiv i (q * MvPolynomial.X j)) =
        -(1 / (p i - g)) * ev p g (MvPolynomial.pderiv i q) * log (p j - g) + if i = j then -(1 / (p j - g)) * ev p g q else 0 := fun i => by
      rw [MvPolynomial.pderiv_mul, map_add, map_mul, map_mul, ev_X, MvPolynomial.pderiv_X]
      by_cases hij : i = j
      · subst hij; simp; ring
      · simp [hij, Ne.symm hij]; ring
    rw [Finset.sum_congr rfl fun i _ => e i, Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_ite_eq' Finset.univ j, ite_eq_left (Finset.mem_univ j),
      dCo_mul_X, map_mul, ev_X]
    ring

/-! ## Without what is below -/

noncomputable def W (p : Fin k → ℝ) : Co := ∏ i, (Polynomial.C (p i) - Polynomial.X)
noncomputable def W1 (p : Fin k → ℝ) (i : Fin k) : Co := ∏ j ∈ Finset.univ.erase i, (Polynomial.C (p j) - Polynomial.X)

lemma eval_W (p : Fin k → ℝ) (g : ℝ) : (W p).eval g = ∏ i, (p i - g) := by simp [W, Polynomial.eval_prod]
lemma eval_W1 (p : Fin k → ℝ) (g : ℝ) (i : Fin k) : (W1 p i).eval g = ∏ j ∈ Finset.univ.erase i, (p j - g) := by simp [W1, Polynomial.eval_prod]

lemma W_pos {p : Fin k → ℝ} {g : ℝ} (hg : ∀ i, g < p i) : 0 < (W p).eval g := by
  rw [eval_W]; exact Finset.prod_pos fun i _ => sub_pos.2 (hg i)

lemma factor_degree (c : ℝ) : (Polynomial.C c - Polynomial.X : Co).natDegree ≤ 1 := by
  refine (Polynomial.natDegree_sub_le _ _).trans ?_
  simp

lemma W_degree (p : Fin k → ℝ) : (W p).natDegree ≤ k := by
  refine (Polynomial.natDegree_prod_le _ _).trans ((Finset.sum_le_sum fun i _ => factor_degree (p i)).trans ?_)
  simp

lemma W1_degree (p : Fin k → ℝ) (i : Fin k) : (W1 p i).natDegree ≤ k := by
  refine (Polynomial.natDegree_prod_le _ _).trans ((Finset.sum_le_sum fun i _ => factor_degree (p i)).trans ?_)
  simp only [Finset.sum_const, smul_eq_mul, mul_one]
  exact (Finset.card_le_univ _).trans (by simp)

/-- The slope of a mix, times the product of all `p i - g`. -/
noncomputable def sl (p : Fin k → ℝ) (q : Mix k) : Mix k := MvPolynomial.C (W p) * dCo q + ∑ i, MvPolynomial.C (-W1 p i) * MvPolynomial.pderiv i q

lemma ev_sl {p : Fin k → ℝ} {g : ℝ} (hg : ∀ i, g < p i) (q : Mix k) :
    ev p g (sl p q) = (W p).eval g * (ev p g (dCo q) + ∑ i, -(1 / (p i - g)) * ev p g (MvPolynomial.pderiv i q)) := by
  rw [sl, map_add, map_mul, ev_C, map_sum, mul_add, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_mul, ev_C, Polynomial.eval_neg, eval_W1, eval_W, ← Finset.mul_prod_erase _ _ (Finset.mem_univ i)]
  have := (sub_pos.2 (hg i)).ne'
  field_simp

/-- What is left after dividing by the polynomial `R` and taking the slope. -/
noncomputable def step (p : Fin k → ℝ) (R : Co) (q : Mix k) : Mix k := MvPolynomial.C R * sl p q - MvPolynomial.C (W p * Polynomial.derivative R) * q

lemma quotient_slope {p : Fin k → ℝ} {g : ℝ} (hg : ∀ i, g < p i) (q : Mix k) {R : Co} (hR : R.eval g ≠ 0) :
    HasDerivAt (fun g => ev p g q / R.eval g) (ev p g (step p R q) / ((W p).eval g * R.eval g ^ 2)) g := by
  refine ((hasDerivAt_ev p hg q).div (R.hasDerivAt g) hR).congr_deriv ?_
  have hW := (W_pos hg).ne'
  rw [step, map_sub, map_mul, map_mul, ev_C, ev_C, ev_sl hg, Polynomial.eval_mul]
  field_simp

/-! ## How large it is -/

/-- No product of more than `d` logs, and no polynomial of a degree above `D`. -/
structure Small (d D : ℕ) (q : Mix k) : Prop where
  few : ∀ m : Fin k →₀ ℕ, d < m.degree → q.coeff m = 0
  low : ∀ m, (q.coeff m).natDegree ≤ D

/-- How many products of `d` logs there are. -/
noncomputable def tops (d : ℕ) (q : Mix k) : ℕ := by classical exact (q.support.filter fun m => m.degree = d).card

lemma coeff_step (p : Fin k → ℝ) (R : Co) (q : Mix k) (m : Fin k →₀ ℕ) : (step p R q).coeff m =
    R * (W p * Polynomial.derivative (q.coeff m) + ∑ i, -W1 p i * (q.coeff (m + Finsupp.single i 1) * (m i + 1))) - W p * Polynomial.derivative R * q.coeff m := by
  rw [step, MvPolynomial.coeff_sub, MvPolynomial.coeff_C_mul, MvPolynomial.coeff_C_mul, sl, MvPolynomial.coeff_add, MvPolynomial.coeff_C_mul, coeff_dCo,
    MvPolynomial.coeff_sum]
  congr 3
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [MvPolynomial.coeff_C_mul, MvPolynomial.coeff_pderiv]

lemma step_small {d D : ℕ} {q : Mix k} (h : Small d D q) (p : Fin k → ℝ) {R : Co} (hR : R.natDegree ≤ D) : Small d (2 * D + k) (step p R q) := by
  constructor
  · intro m hm
    rw [coeff_step, h.few m hm]
    have : ∀ i, q.coeff (m + Finsupp.single i 1) = 0 := fun i => h.few _ (by rw [map_add]; omega)
    simp [this]
  · intro m
    rw [coeff_step]
    have a1 : (W p * Polynomial.derivative (q.coeff m)).natDegree ≤ k + D :=
      Polynomial.natDegree_mul_le.trans (add_le_add (W_degree p) ((Polynomial.natDegree_derivative_le _).trans (by have := h.low m; omega)))
    have a2 : ∀ i, (-W1 p i * (q.coeff (m + Finsupp.single i 1) * ((m i : Co) + 1))).natDegree ≤ k + D := fun i => by
      refine Polynomial.natDegree_mul_le.trans (add_le_add (by rw [Polynomial.natDegree_neg]; exact W1_degree p i) (Polynomial.natDegree_mul_le.trans ?_))
      have : ((m i : Co) + 1).natDegree = 0 := by
        have : ((m i : Co) + 1) = ((m i + 1 : ℕ) : Co) := by push_cast; ring
        rw [this, Polynomial.natDegree_natCast]
      rw [this, add_zero]; exact h.low _
    have a3 : (∑ i, -W1 p i * (q.coeff (m + Finsupp.single i 1) * ((m i : Co) + 1))).natDegree ≤ k + D :=
      Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ => a2 i
    have a4 : (W p * Polynomial.derivative R * q.coeff m).natDegree ≤ k + D + D :=
      Polynomial.natDegree_mul_le.trans (add_le_add (Polynomial.natDegree_mul_le.trans (add_le_add (W_degree p)
        ((Polynomial.natDegree_derivative_le _).trans (by omega)))) (h.low m))
    refine (Polynomial.natDegree_sub_le _ _).trans (max_le ?_ (a4.trans (by omega)))
    refine Polynomial.natDegree_mul_le.trans ?_
    have := (Polynomial.natDegree_add_le _ _).trans (max_le a1 a3)
    omega

/-- **One product of the highest degree fewer.** -/
lemma tops_step {d D : ℕ} {q : Mix k} (h : Small d D q) (p : Fin k → ℝ) {m0 : Fin k →₀ ℕ} (h0 : m0 ∈ q.support) (hd : m0.degree = d) :
    tops d (step p (q.coeff m0) q) < tops d q := by
  classical
  unfold tops
  refine Finset.card_lt_card ⟨fun m hm => ?_, fun hsub => ?_⟩
  · rw [Finset.mem_filter] at hm ⊢
    refine ⟨?_, hm.2⟩
    by_contra hn
    refine (MvPolynomial.mem_support_iff.1 hm.1) ?_
    have : ∀ i, q.coeff (m + Finsupp.single i 1) = 0 := fun i => h.few _ (by rw [map_add, hm.2]; simp)
    rw [coeff_step, MvPolynomial.notMem_support_iff.1 hn]
    simp [this]
  · have := hsub (Finset.mem_filter.2 ⟨h0, hd⟩)
    rw [Finset.mem_filter] at this
    refine (MvPolynomial.mem_support_iff.1 this.1) ?_
    have : ∀ i, q.coeff (m0 + Finsupp.single i 1) = 0 := fun i => h.few _ (by rw [map_add, hd]; simp)
    rw [coeff_step]
    simp only [this]; simp; ring

/-- There are only so many products of `d` logs. -/
lemma tops_le (d : ℕ) (q : Mix k) : tops d q ≤ (Finset.finsuppAntidiag (Finset.univ : Finset (Fin k)) d).card := by
  classical
  refine Finset.card_le_card fun m hm => ?_
  rw [Finset.mem_filter] at hm
  rw [Finset.mem_finsuppAntidiag]
  refine ⟨?_, Finset.subset_univ _⟩
  rw [← hm.2, Finsupp.degree_eq_sum]

/-! ## Between two zeros -/

lemma analytic_ev {p : Fin k → ℝ} {J : Set ℝ} (hJ : ∀ g ∈ J, ∀ i, g < p i) (q : Mix k) : AnalyticOnNhd ℝ (fun g => ev p g q) J := by
  intro g hg
  induction q using MvPolynomial.induction_on with
  | C R => simp only [ev_C]; exact AnalyticAt.aeval_polynomial (analyticAt_id) R
  | add q r hq hr => simp only [map_add]; exact hq.add hr
  | mul_X q j hq =>
    simp only [map_mul, ev_X]
    exact hq.mul ((analyticAt_const.sub analyticAt_id).log (sub_pos.2 (hJ g hg j)))

/-- **The claim.** -/
theorem zeros_bounded (k d : ℕ) : ∀ t D : ℕ, ∃ B : ℕ, ∀ (q : Mix k) (p : Fin k → ℝ) (J : Set ℝ), Small d D q → tops d q ≤ t → IsOpen J → J.OrdConnected →
    (∀ g ∈ J, ∀ i, g < p i) → (∃ g ∈ J, ev p g q ≠ 0) → {g ∈ J | ev p g q = 0}.encard ≤ B := by
  induction d with
  | zero =>
    intro t D
    refine ⟨D, fun q p J h _ _ _ _ hne => ?_⟩
    have e : q = MvPolynomial.C (q.coeff 0) := by
      classical
      ext1 m
      rw [MvPolynomial.coeff_C]
      split_ifs with hm
      · rw [hm]
      · exact h.few m (Nat.pos_of_ne_zero fun h0 => hm ((Finsupp.degree_eq_zero_iff m).1 h0))
    obtain ⟨g0, -, hg0⟩ := hne
    rw [e, ev_C] at hg0
    have hR : q.coeff 0 ≠ 0 := fun h0 => hg0 (by rw [h0, Polynomial.eval_zero])
    refine (encard_le_encard (t := ((q.coeff 0).roots.toFinset : Set ℝ)) fun g hg => ?_).trans ?_
    · have := hg.2
      rw [e, ev_C] at this
      simp only [Finset.mem_coe, Multiset.mem_toFinset, Polynomial.mem_roots hR]; exact this
    · rw [encard_coe_eq_coe_finsetCard]
      exact_mod_cast (Multiset.toFinset_card_le _).trans ((Polynomial.card_roots' _).trans (h.low 0))
  | succ d ihd =>
    intro t
    induction t with
    | zero =>
      intro D
      obtain ⟨B, hB⟩ := ihd (Finset.finsuppAntidiag (Finset.univ : Finset (Fin k)) d).card D
      refine ⟨B, fun q p J h ht hJ hc hp hne => hB q p J ⟨fun m hm => ?_, h.low⟩ (tops_le d q) hJ hc hp hne⟩
      classical
      rcases (Nat.succ_le_of_lt hm).eq_or_lt with h1 | h1
      · by_contra hn
        have : 0 < tops (d + 1) q := Finset.card_pos.2 ⟨m, Finset.mem_filter.2 ⟨MvPolynomial.mem_support_iff.2 hn, h1.symm⟩⟩
        omega
      · exact h.few m h1
    | succ t iht =>
      intro D
      obtain ⟨B1, hB1⟩ := iht (2 * D + k)
      obtain ⟨B0, hB0⟩ := iht D
      refine ⟨max B0 (2 * D + B1 + 1), fun q p J h ht hJ hc hp hne => ?_⟩
      classical
      rcases Nat.lt_or_ge t (tops (d + 1) q) with htq | htq
      swap
      · exact (hB0 q p J h htq hJ hc hp hne).trans (by exact_mod_cast le_max_left _ _)
      refine le_trans ?_ (show ((2 * D + B1 + 1 : ℕ) : ℕ∞) ≤ _ by exact_mod_cast le_max_right _ _)
      -- a product of the highest degree
      obtain ⟨m0, hm0⟩ : ((q.support.filter fun m => m.degree = d + 1)).Nonempty := Finset.card_pos.1 (by unfold tops at htq; omega)
      rw [Finset.mem_filter] at hm0
      set R := q.coeff m0 with hRdef
      have hR0 : R ≠ 0 := MvPolynomial.mem_support_iff.1 hm0.1
      have hRD : R.natDegree ≤ D := h.low m0
      have hsmall := step_small h p hRD
      have htops : tops (d + 1) (step p R q) ≤ t := by
        have : tops (d + 1) (step p R q) < tops (d + 1) q := tops_step h p hm0.1 hm0.2
        omega
      have an := analytic_ev hp q
      have pre : IsPreconnected J := hc.isPreconnected
      -- `q` is not 0 on any stretch
      have stretch : ∀ a ∈ J, ∀ b ∈ J, a < b → (∀ g ∈ Ioo a b, ev p g q = 0) → False := fun a ha b hb hab h0 => by
        obtain ⟨g0, hg0, hne⟩ := hne
        have hm : (a + b) / 2 ∈ Ioo a b := ⟨by linarith, by linarith⟩
        refine hne (an.eqOn_zero_of_preconnected_of_eventuallyEq_zero pre (hc.out ha hb ⟨hm.1.le, hm.2.le⟩) ?_ hg0)
        filter_upwards [Ioo_mem_nhds hm.1 hm.2] with g hg using h0 g hg
      by_contra hbig
      push Not at hbig
      obtain ⟨Z, hZ, hcard⟩ := exists_subset_encard_eq (s := {g ∈ J | ev p g q = 0}) (k := ((2 * D + B1 + 1 + 1 : ℕ) : ℕ∞))
        (by have := Order.add_one_le_of_lt hbig; exact_mod_cast this)
      have hfin : Z.Finite := finite_of_encard_eq_coe hcard
      -- the places between which something is
      obtain ⟨T1, hT1, hT1c⟩ : ∃ T1 : Finset ℝ, T1.card ≤ B1 ∧ ((∃ g ∈ J, ev p g (step p R q) ≠ 0) → ∀ g ∈ J, ev p g (step p R q) = 0 → g ∈ T1) := by
        by_cases hs : ∃ g ∈ J, ev p g (step p R q) ≠ 0
        · have b := hB1 (step p R q) p J hsmall htops hJ hc hp hs
          have f : {g ∈ J | ev p g (step p R q) = 0}.Finite := finite_of_encard_le_coe b
          refine ⟨f.toFinset, ?_, fun _ g hg h0 => f.mem_toFinset.2 ⟨hg, h0⟩⟩
          rw [f.encard_eq_coe_toFinset_card] at b; exact_mod_cast b
        · exact ⟨∅, by simp, fun h => absurd h hs⟩
      set Z0 := hfin.toFinset with hZ0
      have cZ : Z0.card = 2 * D + B1 + 1 + 1 := by
        rw [hfin.encard_eq_coe_toFinset_card] at hcard; exact_mod_cast hcard
      set Z1 := Z0.filter fun g => R.eval g ≠ 0 with hZ1
      set T := R.roots.toFinset ∪ T1 with hT
      have cR : R.roots.toFinset.card ≤ D := (Multiset.toFinset_card_le _).trans ((Polynomial.card_roots' _).trans hRD)
      have c1 : Z0.card ≤ Z1.card + R.roots.toFinset.card := by
        rw [← Finset.card_filter_add_card_filter_not (s := Z0) (fun g => R.eval g ≠ 0)]
        refine Nat.add_le_add_left (Finset.card_le_card fun g hg => ?_) _
        rw [Finset.mem_filter, not_not] at hg
        simp only [Multiset.mem_toFinset, Polynomial.mem_roots hR0]; exact hg.2
      have c2 : Z1.card ≤ T.card + 1 := by
        refine Finset.card_le_of_interleaved fun a ha b hb hab _ => ?_
        by_contra hno
        push Not at hno
        rw [hZ1, Finset.mem_filter, hZ0, Finite.mem_toFinset] at ha hb
        have zA := hZ ha.1
        have zB := hZ hb.1
        have inJ : ∀ g ∈ Icc a b, g ∈ J := fun g hg => hc.out zA.1 zB.1 hg
        have Rne : ∀ g ∈ Icc a b, R.eval g ≠ 0 := fun g hg h0 => by
          rcases hg.1.eq_or_lt with rfl | hga
          · exact ha.2 h0
          rcases hg.2.eq_or_lt with rfl | hgb
          · exact hb.2 h0
          have : g ∈ T := Finset.mem_union_left _ (by simp only [Multiset.mem_toFinset, Polynomial.mem_roots hR0]; exact h0)
          exact absurd hgb (not_lt.2 (hno g this hga))
        have hd : ∀ g ∈ Icc a b, HasDerivAt (fun g => ev p g q / R.eval g) (ev p g (step p R q) / ((W p).eval g * R.eval g ^ 2)) g := fun g hg =>
          quotient_slope (hp g (inJ g hg)) q (Rne g hg)
        have mean : ∀ c ∈ Ioc a b, ∃ g ∈ Ioo a c, ev p g (step p R q) / ((W p).eval g * R.eval g ^ 2) = (ev p c q / R.eval c - ev p a q / R.eval a) / (c - a) := fun c hcc =>
          exists_hasDerivAt_eq_slope _ _ hcc.1 (fun g hg => (hd g ⟨hg.1, hg.2.trans hcc.2⟩).continuousAt.continuousWithinAt)
            fun g hg => hd g ⟨hg.1.le, hg.2.le.trans hcc.2⟩
        by_cases hs : ∃ g ∈ J, ev p g (step p R q) ≠ 0
        · obtain ⟨g, hg, e⟩ := mean b ⟨hab, le_rfl⟩
          rw [zA.2, zB.2, zero_div, zero_div, sub_zero, zero_div] at e
          have hgI : g ∈ Icc a b := ⟨hg.1.le, hg.2.le⟩
          have hW := W_pos (hp g (inJ g hgI))
          have hRg := Rne g hgI
          have : ev p g (step p R q) = 0 := by
            rcases div_eq_zero_iff.1 e with e | e
            · exact e
            · exact absurd e (mul_ne_zero hW.ne' (pow_ne_zero 2 hRg))
          exact absurd hg.2 (not_lt.2 (hno g (Finset.mem_union_right _ (hT1c hs g (inJ g hgI) this)) hg.1))
        · push Not at hs
          refine stretch a zA.1 b zB.1 hab fun c hcc => ?_
          obtain ⟨g, hg, e⟩ := mean c ⟨hcc.1, hcc.2.le⟩
          have hgI : g ∈ Icc a b := ⟨hg.1.le, (hg.2.trans hcc.2).le⟩
          rw [hs g (inJ g hgI), zero_div, zA.2, zero_div, sub_zero] at e
          have e' := e.symm
          have hca : c - a ≠ 0 := (sub_pos.2 hcc.1).ne'
          have hRc := Rne c ⟨hcc.1.le, hcc.2.le⟩
          rcases div_eq_zero_iff.1 e' with e1 | e1
          · rcases div_eq_zero_iff.1 e1 with e2 | e2
            · exact e2
            · exact absurd e2 hRc
          · exact absurd e1 hca
      have c3 : T.card ≤ D + B1 := (Finset.card_union_le _ _).trans (add_le_add cR hT1)
      omega

end Surpyval.OtherMeasuresPlotZeros

#print axioms Surpyval.OtherMeasuresPlotZeros.zeros_bounded
