import Mathlib

/-!
# The zeros of a sum of polynomials times exponentials

Lemma 6 of `docs/proofs/growth.rst` (`growth_exponential_zeros`), and what Theorem 4a needs of such sums: they can be added and multiplied (`Rep`), and between two peaks of a function there is another place with the slope 0 (`peaks_slopes`).
-/

open Real Set Polynomial Pointwise

namespace Surpyval.GrowthZeros

/-! ## Rolle's theorem, counted -/

/-- A differentiation takes away at most one zero. -/
lemma rolle_count {f f' : ℝ → ℝ} (h : ∀ x, HasDerivAt f (f' x) x) (Z : Finset ℝ) (hZ : ∀ x ∈ Z, f x = 0) : ∃ Z' : Finset ℝ, (∀ x ∈ Z', f' x = 0) ∧ Z.card ≤ Z'.card + 1 := by
  rcases hc : Z.card with _ | n
  · exact ⟨∅, by simp, by simp⟩
  · set e := Z.orderEmbOfFin hc
    have mem : ∀ i, e i ∈ Z := fun i => Z.orderEmbOfFin_mem hc i
    have r : ∀ i : Fin n, ∃ c ∈ Ioo (e i.castSucc) (e i.succ), f' c = 0 := fun i => by
      obtain ⟨c, hc, h0⟩ := exists_hasDerivAt_eq_zero (f := f) (f' := f') (e.strictMono (Fin.castSucc_lt_succ (i := i))) (fun x _ => (h x).continuousAt.continuousWithinAt) (by rw [hZ _ (mem _), hZ _ (mem _)]) fun x _ => h x
      exact ⟨c, hc, h0⟩
    choose c hc h0 using r
    have mono : StrictMono c := fun i j hij => (hc i).2.trans_le ((e.monotone (Fin.le_iff_val_le_val.2 (by simpa using hij))).trans (hc j).1.le)
    refine ⟨Finset.univ.image c, by simp [h0], ?_⟩
    rw [Finset.card_image_of_injective _ mono.injective]; simp

/-! ## Lemma 6 -/

/-- What a differentiation makes of the polynomial `p` before `e^(μ s)`. -/
noncomputable def turn (μ : ℝ) (p : ℝ[X]) : ℝ[X] := derivative p + C μ * p

lemma turn_deriv (μ : ℝ) (p : ℝ[X]) (s : ℝ) : HasDerivAt (fun s => p.eval s * exp (μ * s)) ((turn μ p).eval s * exp (μ * s)) s := by
  refine ((p.hasDerivAt s).mul (((hasDerivAt_id s).const_mul μ).exp)).congr_deriv ?_
  simp only [turn, eval_add, eval_mul, eval_C, id]; ring

lemma turn_degree {μ : ℝ} (hμ : μ ≠ 0) {p : ℝ[X]} (hp : p ≠ 0) : turn μ p ≠ 0 ∧ (turn μ p).natDegree = p.natDegree := by
  have hC : C μ * p ≠ 0 := mul_ne_zero (C_ne_zero.2 hμ) hp
  have lt : (derivative p).degree < (C μ * p).degree := by
    rw [degree_C_mul hμ]; exact degree_derivative_lt hp
  have d : (turn μ p).degree = (C μ * p).degree := degree_add_eq_right_of_degree_lt lt
  rw [degree_C_mul hμ] at d
  exact ⟨fun e => by rw [e, degree_zero] at d; exact hp (degree_eq_bot.1 d.symm), natDegree_eq_natDegree d⟩

lemma turn_iter {μ : ℝ} (hμ : μ ≠ 0) {p : ℝ[X]} (hp : p ≠ 0) (n : ℕ) : (turn μ)^[n] p ≠ 0 ∧ ((turn μ)^[n] p).natDegree = p.natDegree := by
  induction n with
  | zero => exact ⟨hp, rfl⟩
  | succ n ih =>
    rw [Function.iterate_succ_apply']
    obtain ⟨a, b⟩ := turn_degree hμ ih.1
    exact ⟨a, b.trans ih.2⟩

/-- Many differentiations. -/
lemma rolle_iter (S : Finset ℝ) (ν : ℝ → ℝ) (p : ℝ → ℝ[X]) (n : ℕ) (Z : Finset ℝ) (hZ : ∀ x ∈ Z, ∑ l ∈ S, (p l).eval x * exp (ν l * x) = 0) :
    ∃ Z' : Finset ℝ, (∀ x ∈ Z', ∑ l ∈ S, ((turn (ν l))^[n] (p l)).eval x * exp (ν l * x) = 0) ∧ Z.card ≤ Z'.card + n := by
  induction n with
  | zero => exact ⟨Z, hZ, le_rfl⟩
  | succ n ih =>
    obtain ⟨Z1, h1, c1⟩ := ih
    obtain ⟨Z2, h2, c2⟩ := rolle_count (fun x => HasDerivAt.fun_sum fun l _ => turn_deriv (ν l) ((turn (ν l))^[n] (p l)) x) Z1 h1
    refine ⟨Z2, fun x hx => ?_, by omega⟩
    simp only [Function.iterate_succ_apply']; exact h2 x hx

/-- **Lemma 6** of growth.rst: a sum of terms `p_λ(s) e^(λ s)`, the `λ` in `S` all different and the polynomials not 0, has fewer than `Σ (degree + 1)` real zeros. -/
theorem growth_exponential_zeros (S : Finset ℝ) (hS : S.Nonempty) (p : ℝ → ℝ[X]) (hp : ∀ l ∈ S, p l ≠ 0) (Z : Finset ℝ) (hZ : ∀ x ∈ Z, ∑ l ∈ S, (p l).eval x * exp (l * x) = 0) :
    Z.card + 1 ≤ ∑ l ∈ S, ((p l).natDegree + 1) := by
  classical
  induction hn : S.card generalizing S p Z with
  | zero => exact absurd hS (by rw [Finset.card_eq_zero.1 hn]; simp)
  | succ n ih =>
    obtain ⟨m, hm⟩ := hS
    rcases Finset.eq_empty_or_nonempty (S.erase m) with e | ne
    · -- one term
      have eS : S = {m} := by rw [← Finset.insert_erase hm, e]; rfl
      subst eS
      rw [Finset.sum_singleton]
      have sub : Z ⊆ (p m).roots.toFinset := fun x hx => by
        have := hZ x hx
        rw [Finset.sum_singleton] at this
        rw [Multiset.mem_toFinset, mem_roots (hp m hm)]
        exact (mul_eq_zero.1 this).resolve_right (exp_pos _).ne'
      have := (Finset.card_le_card sub).trans ((Multiset.toFinset_card_le _).trans (card_roots' _))
      omega
    · -- divide by the exponential of one term, and differentiate it away
      have hZ' : ∀ x ∈ Z, ∑ l ∈ S, (p l).eval x * exp ((l - m) * x) = 0 := fun x hx => by
        have : ∑ l ∈ S, (p l).eval x * exp ((l - m) * x) = exp (-(m * x)) * ∑ l ∈ S, (p l).eval x * exp (l * x) := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by rw [show (l - m) * x = -(m * x) + l * x by ring, exp_add]; ring
        rw [this, hZ x hx, mul_zero]
      obtain ⟨Z1, h1, c1⟩ := rolle_iter S (fun l => l - m) p ((p m).natDegree + 1) Z hZ'
      have gone : (turn (m - m))^[(p m).natDegree + 1] (p m) = 0 := by
        have e : turn (m - m) = fun q => derivative q := by funext q; simp [turn]
        rw [e]; exact iterate_derivative_eq_zero (Nat.lt_succ_self _)
      have h2 : ∀ x ∈ Z1, ∑ l ∈ S.erase m, ((turn (l - m))^[(p m).natDegree + 1] (p l)).eval x * exp (l * x) = 0 := fun x hx => by
        have a := h1 x hx
        rw [← Finset.add_sum_erase _ _ hm, gone, eval_zero, zero_mul, zero_add] at a
        have : ∑ l ∈ S.erase m, ((turn (l - m))^[(p m).natDegree + 1] (p l)).eval x * exp (l * x) = exp (m * x) * ∑ l ∈ S.erase m, ((turn (l - m))^[(p m).natDegree + 1] (p l)).eval x * exp ((l - m) * x) := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by rw [show l * x = m * x + (l - m) * x by ring, exp_add]; ring
        rw [this, a, mul_zero]
      have k := fun l (hl : l ∈ S.erase m) => turn_iter (sub_ne_zero.2 (Finset.ne_of_mem_erase hl)) (hp l (Finset.mem_of_mem_erase hl)) ((p m).natDegree + 1)
      have := ih (S.erase m) ne (fun l => (turn (l - m))^[(p m).natDegree + 1] (p l)) (fun l hl => (k l hl).1) Z1 h2 (by rw [Finset.card_erase_of_mem hm, hn]; rfl)
      rw [Finset.sum_congr rfl fun l hl => by rw [(k l hl).2]] at this
      rw [← Finset.add_sum_erase _ _ hm]
      omega

/-! ## Sums and products of such sums -/

/-- `F` is a sum of polynomials of the degree `n` at most times `e^(λ s)`, `λ` in `L`. -/
def Rep (n : ℕ) (L : Finset ℝ) (F : ℝ → ℝ) : Prop := ∃ p : ℝ → ℝ[X], (∀ l, (p l).natDegree ≤ n) ∧ ∀ s, F s = ∑ l ∈ L, (p l).eval s * exp (l * s)

variable {n m : ℕ} {L M : Finset ℝ} {F G : ℝ → ℝ}

lemma Rep.add (hF : Rep n L F) (hG : Rep n L G) : Rep n L fun s => F s + G s := by
  obtain ⟨p, dp, ep⟩ := hF
  obtain ⟨q, dq, eq⟩ := hG
  refine ⟨fun l => p l + q l, fun l => (natDegree_add_le _ _).trans (max_le (dp l) (dq l)), fun s => ?_⟩
  simp only [ep, eq]; rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun l _ => by rw [eval_add]; ring

lemma Rep.poly_mul (hF : Rep n L F) (r : ℝ[X]) (hr : r.natDegree ≤ m) : Rep (m + n) L fun s => r.eval s * F s := by
  obtain ⟨p, dp, ep⟩ := hF
  refine ⟨fun l => r * p l, fun l => natDegree_mul_le.trans (add_le_add hr (dp l)), fun s => ?_⟩
  simp only [ep]; rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun l _ => by rw [eval_mul]; ring

lemma Rep.const_mul (hF : Rep n L F) (c : ℝ) : Rep n L fun s => c * F s := by
  have := hF.poly_mul (C c) (m := 0) (by simp)
  simpa using this

lemma Rep.mono (hF : Rep n L F) (h : n ≤ m) : Rep m L F := by
  obtain ⟨p, dp, ep⟩ := hF
  exact ⟨p, fun l => (dp l).trans h, ep⟩

lemma Rep.zero (n : ℕ) (L : Finset ℝ) : Rep n L fun _ => 0 := ⟨fun _ => 0, fun _ => by simp, fun s => by simp⟩

lemma Rep.sum {α : Type*} (A : Finset α) {f : α → ℝ → ℝ} (h : ∀ a ∈ A, Rep n L (f a)) : Rep n L fun s => ∑ a ∈ A, f a s := by
  classical
  induction A using Finset.induction_on with
  | empty => simpa using Rep.zero n L
  | insert a A ha ih =>
    simp only [Finset.sum_insert ha]
    exact (h a (Finset.mem_insert_self _ _)).add (ih fun b hb => h b (Finset.mem_insert_of_mem hb))

/-- A product has the sums of the exponents. -/
lemma Rep.mul (hF : Rep n L F) (hG : Rep m M G) : Rep (n + m) (L + M) fun s => F s * G s := by
  classical
  obtain ⟨p, dp, ep⟩ := hF
  obtain ⟨q, dq, eq⟩ := hG
  refine ⟨fun v => ∑ x ∈ (L ×ˢ M).filter (fun x => x.1 + x.2 = v), p x.1 * q x.2, fun v => ?_, fun s => ?_⟩
  · exact natDegree_sum_le_of_forall_le _ _ fun x _ => natDegree_mul_le.trans (add_le_add (dp _) (dq _))
  · simp only [ep, eq, eval_finsetSum]
    rw [Finset.sum_mul_sum, ← Finset.sum_product']
    have maps : ∀ x ∈ L ×ˢ M, x.1 + x.2 ∈ L + M := fun x hx => Finset.add_mem_add (Finset.mem_product.1 hx).1 (Finset.mem_product.1 hx).2
    rw [← Finset.sum_fiberwise_of_maps_to maps]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun x hx => ?_
    rw [← (Finset.mem_filter.1 hx).2, eval_mul, show (x.1 + x.2) * s = x.1 * s + x.2 * s by ring, exp_add]; ring

lemma Rep.superset (hF : Rep n L F) (h : L ⊆ M) : Rep n M F := by
  classical
  obtain ⟨p, dp, ep⟩ := hF
  refine ⟨fun l => if l ∈ L then p l else 0, fun l => by by_cases hl : l ∈ L <;> simp [hl, dp l], fun s => ?_⟩
  rw [ep, ← Finset.sum_subset h (fun l _ hl => by simp [hl])]
  exact Finset.sum_congr rfl fun l hl => by simp [hl]

/-- A product of many. -/
lemma Rep.prod {α : Type*} [DecidableEq α] (A : Finset α) {d : α → ℕ} {L : α → Finset ℝ} {f : α → ℝ → ℝ} (h : ∀ a ∈ A, Rep (d a) (L a) (f a)) : Rep (∑ a ∈ A, d a) (∑ a ∈ A, L a) fun s => ∏ a ∈ A, f a s := by
  induction A using Finset.induction_on with
  | empty =>
    refine ⟨fun _ => 1, fun _ => by simp, fun s => ?_⟩
    simp only [Finset.prod_empty]; rw [Finset.sum_empty, show (0 : Finset ℝ) = {0} from rfl, Finset.sum_singleton]; simp
  | insert a A ha ih =>
    simp only [Finset.sum_insert ha, Finset.prod_insert ha]
    exact (h a (Finset.mem_insert_self _ _)).mul (ih fun b hb => h b (Finset.mem_insert_of_mem hb))

lemma card_sum {α : Type*} [DecidableEq α] (A : Finset α) {L : α → Finset ℝ} (h : ∀ a ∈ A, (L a).card ≤ 2) : (∑ a ∈ A, L a).card ≤ 2 ^ A.card := by
  induction A using Finset.induction_on with
  | empty => simp
  | insert a A ha ih =>
    rw [Finset.sum_insert ha, Finset.card_insert_of_notMem ha, pow_succ, mul_comm]
    exact Finset.card_add_le.trans (Nat.mul_le_mul (h a (Finset.mem_insert_self _ _)) (ih fun b hb => h b (Finset.mem_insert_of_mem hb)))

/-- Such a sum is 0 everywhere, or has fewer than `(n + 1)` times as many zeros as it has exponents. -/
theorem Rep.zeros (hF : Rep n L F) : (∀ s, F s = 0) ∨ ∀ Z : Finset ℝ, (∀ x ∈ Z, F x = 0) → Z.card + 1 ≤ L.card * (n + 1) := by
  classical
  obtain ⟨p, dp, ep⟩ := hF
  set S := L.filter fun l => p l ≠ 0 with hS
  have eS : ∀ s, F s = ∑ l ∈ S, (p l).eval s * exp (l * s) := fun s => by
    rw [ep, hS, Finset.sum_filter]
    exact Finset.sum_congr rfl fun l _ => by by_cases h : p l = 0 <;> simp [h]
  rcases S.eq_empty_or_nonempty with e | ne
  · exact Or.inl fun s => by rw [eS, e, Finset.sum_empty]
  · refine Or.inr fun Z hZ => ?_
    have a := growth_exponential_zeros S ne p (fun l hl => (Finset.mem_filter.1 hl).2) Z fun x hx => by rw [← eS]; exact hZ x hx
    refine a.trans ((Finset.sum_le_sum fun l _ => Nat.add_le_add_right (dp l) 1).trans ?_)
    rw [Finset.sum_const, smul_eq_mul]
    exact Nat.mul_le_mul_right _ (Finset.card_le_card (Finset.filter_subset _ _))

/-! ## Peaks -/

/-- Between two peaks there is another place with the slope 0: `q` peaks make `2 q - 1` such places. -/
theorem peaks_slopes {S : Set ℝ} (hS : Convex ℝ S) (ho : IsOpen S) {f f' : ℝ → ℝ} (h : ∀ x ∈ S, HasDerivAt f (f' x) x) (fin : {x ∈ S | f' x = 0}.Finite) (Q : Finset ℝ) (hQ : ∀ x ∈ Q, x ∈ S ∧ IsLocalMax f x) :
    ∃ Z : Finset ℝ, (∀ x ∈ Z, x ∈ S ∧ f' x = 0) ∧ 2 * Q.card ≤ Z.card + 1 := by
  classical
  have q0 : ∀ x ∈ Q, f' x = 0 := fun x hx => (hQ x hx).2.hasDerivAt_eq_zero (h x (hQ x hx).1)
  rcases hc : Q.card with _ | n
  · exact ⟨∅, by simp, by simp⟩
  · set e := Q.orderEmbOfFin hc
    have mem : ∀ i, e i ∈ Q := fun i => Q.orderEmbOfFin_mem hc i
    -- the lowest place between two neighbours
    have r : ∀ i : Fin n, ∃ c ∈ Ioo (e i.castSucc) (e i.succ), f' c = 0 ∧ ¬IsLocalMax f c := fun i => by
      have lt := e.strictMono (Fin.castSucc_lt_succ (i := i))
      set a := e i.castSucc
      set b := e i.succ
      have aS := (hQ _ (mem i.castSucc)).1
      have bS := (hQ _ (mem i.succ)).1
      have sub : Icc a b ⊆ S := hS.ordConnected.out aS bS
      have cont : ContinuousOn f (Icc a b) := fun x hx => (h x (sub hx)).continuousAt.continuousWithinAt
      obtain ⟨c, hc, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.2 lt.le) cont
      have hmin := isMinOn_iff.1 hmin
      -- `f` is constant near no place of `S`
      have flat : ∀ x ∈ S, ∀ u v : ℝ, u < v → Ioo u v ⊆ S → ¬∀ y ∈ Ioo u v, f y = f x := fun x _ u v huv hs hcon => by
        have : Ioo u v ⊆ {x ∈ S | f' x = 0} := fun y hy => ⟨hs hy, by
          have d := h y (hs hy)
          have : f =ᶠ[nhds y] fun _ => f x := by filter_upwards [isOpen_Ioo.mem_nhds hy] with z hz using hcon z hz
          exact (d.unique ((hasDerivAt_const y (f x)).congr_of_eventuallyEq this))⟩
        exact (Ioo_infinite huv) (fin.subset this)
      -- it is not at an end, nor a peak
      have key : ¬IsLocalMax f c := fun hm => by
        obtain ⟨ε, hε, ball⟩ := Metric.eventually_nhds_iff_ball.1 hm
        rcases lt_or_ge c b with l | l
        · refine flat c (sub hc) c (min b (c + ε)) (lt_min l (by linarith)) (fun y hy => sub ⟨hc.1.trans hy.1.le, (hy.2.trans_le (min_le_left _ _)).le⟩) fun y hy => ?_
          have y2 := hy.2.trans_le (min_le_right _ _)
          exact le_antisymm (ball y (by rw [Metric.mem_ball, dist_eq, abs_of_pos (by linarith [hy.1])]; linarith)) (hmin y ⟨hc.1.trans hy.1.le, (hy.2.trans_le (min_le_left _ _)).le⟩)
        · have e1 : c = b := le_antisymm hc.2 l
          refine flat c (sub hc) (max a (c - ε)) c (max_lt (by rw [e1]; exact lt) (by linarith)) (fun y hy => sub ⟨((le_max_left _ _).trans_lt hy.1).le, hy.2.le.trans hc.2⟩) fun y hy => ?_
          have y1 := (le_max_right _ _).trans_lt hy.1
          exact le_antisymm (ball y (by rw [Metric.mem_ball, dist_eq, abs_of_neg (by linarith [hy.2])]; linarith)) (hmin y ⟨((le_max_left _ _).trans_lt hy.1).le, hy.2.le.trans hc.2⟩)
      have ca : c ≠ a := fun e1 => key (by rw [e1]; exact (hQ _ (mem i.castSucc)).2)
      have cb : c ≠ b := fun e1 => key (by rw [e1]; exact (hQ _ (mem i.succ)).2)
      have inn : c ∈ Ioo a b := ⟨lt_of_le_of_ne hc.1 (Ne.symm ca), lt_of_le_of_ne hc.2 cb⟩
      have mn : IsLocalMin f c := by filter_upwards [Icc_mem_nhds inn.1 inn.2] with y hy using hmin y hy
      exact ⟨c, inn, mn.hasDerivAt_eq_zero (h c (sub hc)), key⟩
    choose c hc h0 hn using r
    have mono : StrictMono c := fun i j hij => (hc i).2.trans_le ((e.monotone (Fin.le_iff_val_le_val.2 (by simpa using hij))).trans (hc j).1.le)
    have dis : Disjoint Q (Finset.univ.image c) := by
      rw [Finset.disjoint_left]
      intro x hx hx'
      obtain ⟨i, -, rfl⟩ := Finset.mem_image.1 hx'
      exact hn i (hQ _ hx).2
    refine ⟨Q ∪ Finset.univ.image c, fun x hx => ?_, ?_⟩
    · rcases Finset.mem_union.1 hx with hx | hx
      · exact ⟨(hQ x hx).1, q0 x hx⟩
      · obtain ⟨i, -, rfl⟩ := Finset.mem_image.1 hx
        exact ⟨hS.ordConnected.out (hQ _ (mem i.castSucc)).1 (hQ _ (mem i.succ)).1 ⟨(hc i).1.le, (hc i).2.le⟩, h0 i⟩
    · rw [Finset.card_union_of_disjoint dis, Finset.card_image_of_injective _ mono.injective, Finset.card_univ, Fintype.card_fin]; omega

end Surpyval.GrowthZeros

#print axioms Surpyval.GrowthZeros.growth_exponential_zeros
#print axioms Surpyval.GrowthZeros.Rep.zeros
#print axioms Surpyval.GrowthZeros.peaks_slopes
