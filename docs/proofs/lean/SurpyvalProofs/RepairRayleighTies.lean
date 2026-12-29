import SurpyvalProofs.RepairTwoPeaks
import SurpyvalProofs.RepairShift

/-!
# Imperfect repair: a Rayleigh life under Kijima I and II with ties, and `B` for Kijima I (`docs/proofs/repair.rst`, "The Rayleigh life" and Lemma 4)

No covariates. `top S` is `D` of the page, the highest power of `q` among the rows with a gap above 0.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairRayleighTies

open RepairAges RepairRows Rows RepairBest RepairAra RepairNone RepairProfile RepairKijima RepairPeaks RepairTwoPeaks RepairShift

variable {ι : Type*} [Fintype ι] {S : Rows ι 0}

/-- `D` of the page. -/
def top (S : Rows ι 0) [DecidablePred fun r => 0 < S.x r] : ℕ := ({r | 0 < S.x r} : Finset ι).sup S.d

/-- `P(q, 2)` of the page. -/
noncomputable def ray (S : Rows ι 0) (q : ℝ) : ℝ := profile S one q 2

lemma ray_eq (q : ℝ) : ray S q = ∑ r with S.fail r = true, log (S.u r q) - fails S * log (∑ r, S.J r q 2) + fails S * log (fails S) - fails S := by
  simp only [ray, profile, univ_unique, sum_singleton, groupTerm, groupFails_one, groupJ_one, fails]
  ring

open Classical in
/-- What a row's integral leaves over `q ^ D`. -/
noncomputable def left (S : Rows ι 0) (r : ι) : ℝ :=
  if S.d r = top S then (if S.d r = 0 then S.x r ^ 2 / 2 else S.x r * S.a r) else 0

open Classical in
lemma top_facts (h : S.Legal) : (∃ r, 0 < S.x r ∧ S.d r = top S) ∧ ∀ r, 0 < S.x r → S.d r ≤ top S := by
  obtain ⟨r₀, -⟩ := h.some_fail
  have hne : ({r | 0 < S.x r} : Finset ι).Nonempty := ⟨S.first r₀, by simp [h.first_pos r₀]⟩
  obtain ⟨r, hr, e⟩ := exists_mem_eq_sup _ hne S.d
  exact ⟨⟨r, (mem_filter.1 hr).2, e.symm⟩, fun r hr => le_sup (f := S.d) (mem_filter.2 ⟨mem_univ r, hr⟩)⟩

open Classical in
lemma J_over_power (h : S.Legal) (r : ι) : Tendsto (fun q => S.J r q 2 / q ^ top S) atTop (𝓝 (left S r)) := by
  have hJ : ∀ q, S.J r q 2 = S.x r * S.v r q + S.x r ^ 2 / 2 := fun q => by
    rw [Rows.J, Rows.u]; simp only [rpow_ofNat]; ring
  simp only [hJ]
  obtain ⟨-, hle⟩ := top_facts h
  rcases (h.x_nonneg r).eq_or_lt with hx | hx
  · have : left S r = 0 := by rw [left, ← hx]; simp
    rw [this, ← hx]; simp
  rw [left]
  rcases Nat.eq_zero_or_pos (S.d r) with hd | hd
  · -- a first row
    have hv := (h.start r hd).2
    simp only [hv, mul_zero, zero_add]
    split_ifs with h1
    · rw [← h1, hd]; simp
    · have ht : top S ≠ 0 := fun e => h1 (hd.trans e.symm)
      exact tendsto_const_nhds.div_atTop (tendsto_pow_atTop ht)
  · have hV := (h.later r hd).1
    have ht : top S ≠ 0 := fun e => by have := hle r hx; omega
    have h2 : Tendsto (fun q : ℝ => S.x r ^ 2 / 2 / q ^ top S) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_pow_atTop ht)
    have h3 := age_over_power hV hd
    have h4 : Tendsto (fun q => S.v r q / q ^ top S) atTop (𝓝 (if S.d r = top S then S.a r else 0)) := by
      split_ifs with h1
      · rwa [← h1]
      · have hlt : S.d r < top S := lt_of_le_of_ne (hle r hx) h1
        have h5 : Tendsto (fun q : ℝ => 1 / q ^ (top S - S.d r)) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_pow_atTop (by omega))
        have h6 := h3.mul h5
        rw [mul_zero] at h6
        refine h6.congr' ?_
        filter_upwards [eventually_gt_atTop 0] with q hq
        rw [div_mul_div_comm, mul_one, ← pow_add]; congr 2; omega
    have h7 := (h4.const_mul (S.x r)).add h2
    rw [add_zero] at h7
    have e : (if S.d r = top S then if S.d r = 0 then S.x r ^ 2 / 2 else S.x r * S.a r else 0) = S.x r * if S.d r = top S then S.a r else 0 := by
      split_ifs
      · exact absurd ‹S.d r = 0› hd.ne'
      · rfl
      · simp
    rw [e]
    exact h7.congr fun q => by ring

open Classical in
/-- **The Rayleigh life** of repair.rst, with ties: as `q → ∞`, `P(q, 2) = N (d̄ - D) log q + O(1)`; what is left has a limit. -/
theorem ray_far (h : S.Legal) : ∃ ℓ, Tendsto (fun q => ray S q - (∑ r with S.fail r = true, (S.d r : ℝ) - fails S * top S) * log q) atTop (𝓝 ℓ) := by
  have logu : ∀ r, S.fail r = true → Tendsto (fun q => log (S.u r q) - S.d r * log q) atTop (𝓝 (ell S r)) := fun r hr => by
    by_cases hd : S.d r = 0
    · rw [ell, ite_eq_left hd]
      refine tendsto_const_nhds.congr fun q => ?_
      rw [Rows.u, (h.start r hd).2, hd]; simp
    · rw [ell, ite_eq_right hd]
      have hd' := Nat.pos_of_ne_zero hd
      have hV := (h.later r hd').1
      refine log_over_power hV.lead ?_
      have h1 : Tendsto (fun q : ℝ => S.x r / q ^ S.d r) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_pow_atTop hd)
      have := (age_over_power hV hd').add h1
      rw [add_zero] at this
      exact this.congr fun q => by rw [Rows.u, add_div]
  have pos : 0 < ∑ r, left S r := by
    obtain ⟨⟨r, hx, hd⟩, -⟩ := top_facts h
    have nn : ∀ r, 0 ≤ left S r := fun r => by
      rw [left]
      split_ifs with h1 h2
      · positivity
      · exact mul_nonneg (h.x_nonneg r) (h.later r (Nat.pos_of_ne_zero h2)).1.lead.le
      · exact le_rfl
    refine sum_pos' (fun r _ => nn r) ⟨r, mem_univ r, ?_⟩
    rw [left, ite_eq_left hd]
    split_ifs with h2
    · positivity
    · exact mul_pos hx (h.later r (Nat.pos_of_ne_zero h2)).1.lead
  have hJ : Tendsto (fun q => log (∑ r, S.J r q 2) - top S * log q) atTop (𝓝 (log (∑ r, left S r))) := by
    refine log_over_power pos ?_
    simp only [sum_div]
    exact tendsto_finsetSum _ fun r _ => J_over_power h r
  have hsum : Tendsto (fun q => ∑ r with S.fail r = true, (log (S.u r q) - S.d r * log q)) atTop (𝓝 (∑ r with S.fail r = true, ell S r)) :=
    tendsto_finsetSum _ fun r hr => logu r (mem_filter.1 hr).2
  refine ⟨_, ((hsum.sub (hJ.const_mul (fails S : ℝ))).add_const (fails S * log (fails S) - fails S : ℝ)).congr fun q => ?_⟩
  rw [ray_eq, sum_sub_distrib, ← sum_mul]; ring

/-- Where the likelihood in the tail is nowhere above that of one repair, there is a highest point. -/
lemma best_of_tail (h : S.Legal) {q₀ Q : ℝ} (h0 : q₀ ∈ Off S (Set.Ici 0)) (tail : ∀ q, Q ≤ q → ray S q ≤ ray S q₀) : S.HasBest (Set.Ici 0) {2} := by
  set Q' := max (max Q q₀) 1
  have hQ' : 0 < Q' := lt_of_lt_of_le one_pos (le_max_right _ _)
  obtain ⟨P, hP, hbest⟩ := best_on_rayleigh h (not_separates h) (K := Set.Icc 0 Q') isCompact_Icc (fun q hq => hq.1) (q₀ := Q') ⟨hQ'.le, le_rfl⟩ hQ'
  refine ⟨P, ⟨hP.1.1, hP.2⟩, ?_⟩
  rintro ⟨q, b, θ⟩ ⟨h1, h2, h3⟩
  obtain rfl : b = 2 := h2
  have hq0 : 0 ≤ q₀ := h0.1
  rcases le_total q Q' with h4 | h4
  · exact hbest _ ⟨⟨h1, h4⟩, rfl, h3⟩
  · obtain ⟨θ₀, hθ₀⟩ := exists_logLik_eq h hq0 two_pos
    calc S.logLik q 2 θ ≤ ray S q := logLik_le_profile h h1 two_pos θ
      _ ≤ ray S q₀ := tail q (((le_max_left _ _).trans (le_max_left _ _)).trans h4)
      _ = S.logLik q₀ 2 θ₀ := hθ₀.symm
      _ ≤ _ := hbest (q₀, 2, θ₀) ⟨⟨hq0, (le_max_right _ _).trans (le_max_left _ _)⟩, rfl, Or.inr h0.2⟩

lemma off_of_pos (h : S.Legal) {q : ℝ} (hq : 0 < q) : q ∈ Off S (Set.Ici 0) := ⟨hq.le, fun r hr => by
  rcases Nat.eq_zero_or_pos (S.d r) with e | e
  · have := h.first_pos r
    rw [(h.start r e).1] at this
    exact h.u_pos this hq.le
  · exact lt_of_lt_of_le ((h.later r e).1.pos e hq) (h.v_le_u r q)⟩

open Classical in
/-- **The Rayleigh life** of repair.rst, with ties and no covariates: with `d̄` the mean of `d` over the failures, there is a highest point if `d̄ < D`, ... -/
theorem rayleigh_ties_best (h : S.Legal) (hlt : ∑ r with S.fail r = true, (S.d r : ℝ) < fails S * top S) : S.HasBest (Set.Ici 0) {2} := by
  obtain ⟨ℓ, hℓ⟩ := ray_far h
  have lim : Tendsto (ray S) atTop atBot := by
    have h1 := hℓ.add_atBot (tendsto_log_atTop.const_mul_atTop_of_neg (sub_neg.2 hlt))
    exact h1.congr fun q => by ring
  obtain ⟨Q, hQ⟩ := eventually_atTop.1 (lim.eventually_le_atBot (ray S 1))
  exact best_of_tail h (off_of_pos h one_pos) hQ

open Classical in
/-- ... none if `d̄ > D`, ... -/
theorem rayleigh_ties_none (h : S.Legal) (hlt : fails S * top S < ∑ r with S.fail r = true, (S.d r : ℝ)) : ¬S.HasBest (Set.Ici 0) {2} := by
  rintro ⟨P, -, hbest⟩
  obtain ⟨ℓ, hℓ⟩ := ray_far h
  have lim : Tendsto (ray S) atTop atTop := by
    have h1 := hℓ.add_atTop (tendsto_log_atTop.const_mul_atTop (sub_pos.2 hlt))
    exact h1.congr fun q => by ring
  obtain ⟨q, h1, h2⟩ := ((lim.eventually_gt_atTop (S.logLik P.1 P.2.1 P.2.2)).and (eventually_gt_atTop 0)).exists
  obtain ⟨θ, hθ⟩ := exists_logLik_eq h h2.le two_pos
  refine absurd (hbest (q, 2, θ) ⟨h2.le, rfl, Or.inr (off_of_pos h h2).2⟩) (not_le.2 ?_)
  show _ < S.logLik q 2 θ
  rw [hθ]; exact h1

open Classical in
/-- ... and if they are equal `P(q, 2)` tends to a number, and there is one if and only if some `q` does as well as that number. -/
theorem rayleigh_ties_equal (h : S.Legal) (heq : ∑ r with S.fail r = true, (S.d r : ℝ) = fails S * top S) : ∃ ℓ, Tendsto (ray S) atTop (𝓝 ℓ) ∧
    (S.HasBest (Set.Ici 0) {2} ↔ ∃ q ∈ Off S (Set.Ici 0), ℓ ≤ ray S q) := by
  obtain ⟨ℓ, hℓ⟩ := ray_far h
  rw [heq, sub_self] at hℓ
  simp only [zero_mul, sub_zero] at hℓ
  refine ⟨ℓ, hℓ, ?_, ?_⟩
  · rintro ⟨⟨q, b, θ⟩, ⟨h1, h2, h3⟩, hbest⟩
    obtain rfl : b = 2 := h2
    refine ⟨q, ⟨h1, h3.resolve_left (by norm_num)⟩, le_of_tendsto hℓ ?_⟩
    filter_upwards [eventually_gt_atTop 0] with q' hq'
    obtain ⟨θ', hθ'⟩ := exists_logLik_eq h hq'.le two_pos
    have := hbest (q', 2, θ') ⟨hq'.le, rfl, Or.inr (off_of_pos h hq').2⟩
    simp only [hθ'] at this
    exact this.trans (logLik_le_profile h h1 two_pos θ)
  · rintro ⟨q₁, hq₁, h1⟩
    by_cases hall : ∀ q ∈ Off S (Set.Ici 0), ray S q ≤ ray S q₁
    · exact best_of_tail h (Q := 1) hq₁ fun q hq => hall q (off_of_pos h (by linarith))
    · push Not at hall
      obtain ⟨q₂, hq₂, h2⟩ := hall
      obtain ⟨Q, hQ⟩ := eventually_atTop.1 (hℓ.eventually_lt_const (h1.trans_lt h2))
      exact best_of_tail h hq₂ fun q hq => (hQ q hq).le

/-! ## The height of the edge for Kijima I -/

/-- The failures that end first gaps, ... -/
def n₁ (S : Rows ι 0) : ℕ := #{r | S.fail r = true ∧ S.d r = 0}
/-- ... and later ones, ... -/
def n₂ (S : Rows ι 0) : ℕ := #{r | S.fail r = true ∧ ¬S.d r = 0}
/-- ... and the time in each. -/
def X₁ (S : Rows ι 0) : ℝ := ∑ r with S.d r = 0, S.x r
/-- The time in the later gaps. -/
def X₂ (S : Rows ι 0) : ℝ := ∑ r with ¬S.d r = 0, S.x r

lemma edge_two (h1 : ∀ r, S.d r ≤ 1) (θ : ℝ × (Fin 0 → ℝ)) (c : ℝ) :
    edge S θ c = (n₁ S * θ.1 - X₁ S * exp θ.1) + (n₂ S * (θ.1 + c) - X₂ S * exp (θ.1 + c)) := by
  have hd : ∀ r, ¬S.d r = 0 → S.d r = 1 := fun r hr => by have := h1 r; omega
  have count : ∀ (P : ι → Prop) [DecidablePred P] (t : ℝ), (#{r | P r} : ℝ) * t = ∑ r, if P r then t else 0 := fun P _ t => by
    rw [← sum_filter, sum_const, nsmul_eq_mul]
  have e1 : (∑ r, if S.fail r then eta S θ r + c * S.d r else 0) = n₁ S * θ.1 + n₂ S * (θ.1 + c) := by
    rw [n₁, n₂, count, count, ← sum_add_distrib]
    refine sum_congr rfl fun r _ => ?_
    rw [eta_none]
    by_cases hf : S.fail r = true <;> by_cases h0 : S.d r = 0
    · simp [hf, h0]
    · simp [hf, hd r h0]
    · simp [hf]
    · simp [hf]
  have e2 : ∑ r, S.x r * exp (eta S θ r + c * S.d r) = X₁ S * exp θ.1 + X₂ S * exp (θ.1 + c) := by
    rw [X₁, X₂, sum_mul, sum_mul, sum_filter, sum_filter, ← sum_add_distrib]
    refine sum_congr rfl fun r _ => ?_
    rw [eta_none]
    by_cases h0 : S.d r = 0
    · simp [h0]
    · simp [hd r h0]
  rw [edge, e1, e2]; ring

/-- **Lemma 4** of repair.rst, what stands before it: for Kijima I without covariates, `B = n₁ log (n₁ / X₁) + n₂ log (n₂ / X₂) - N`, where some item failed
twice: it is the highest value of `F`. -/
theorem edge_height_kijimaI (h : S.Legal) (ht : ¬S.Tied) (h2 : Twice S) (h1 : ∀ r, S.d r ≤ 1) :
    (∀ θ c, edge S θ c ≤ n₁ S * log (n₁ S / X₁ S) + n₂ S * log (n₂ S / X₂ S) - fails S) ∧
      edge S (log (n₁ S / X₁ S), 0) (log (n₂ S / X₂ S) - log (n₁ S / X₁ S)) =
        n₁ S * log (n₁ S / X₁ S) + n₂ S * log (n₂ S / X₂ S) - fails S := by
  have hx := h.x_pos ht
  obtain ⟨s, hs, hd⟩ := h2
  have hf := (h.later s hd).2
  have p1 : (0 : ℝ) < n₁ S := by exact_mod_cast card_pos.2 ⟨S.first s, by simp [hf, h.first_new]⟩
  have p2 : (0 : ℝ) < n₂ S := by exact_mod_cast card_pos.2 ⟨s, by simp [hs, hd.ne']⟩
  have q1 : 0 < X₁ S := sum_pos (fun r _ => hx r) ⟨S.first s, by simp [h.first_new]⟩
  have q2 : 0 < X₂ S := sum_pos (fun r _ => hx r) ⟨s, by simp [hd.ne']⟩
  have hN : (fails S : ℝ) = n₁ S + n₂ S := by
    rw [fails, n₁, n₂, ← Nat.cast_add, ← filter_filter, ← filter_filter, card_filter_add_card_filter_not]
  have one : ∀ {n X : ℝ}, 0 < n → 0 < X → ∀ t, n * t - X * exp t ≤ n * log (n / X) - n := fun {n X} hn hX t => by
    have h3 := sub_mul_exp_le (show 0 < X / n by positivity) t
    have h4 := mul_le_mul_of_nonneg_left h3 hn.le
    have h5 : n * (t - X / n * exp t) = n * t - X * exp t := by field_simp
    rw [show log (X / n) = -log (n / X) by rw [← log_inv, inv_div]] at h4
    linarith
  refine ⟨fun θ c => ?_, ?_⟩
  · rw [edge_two h1, hN]
    linarith [one p1 q1 θ.1, one p2 q2 (θ.1 + c)]
  · rw [edge_two h1, hN]
    simp only [add_sub_cancel]
    rw [exp_log (by positivity), exp_log (by positivity), mul_div_cancel₀ _ q1.ne', mul_div_cancel₀ _ q2.ne']
    ring

#print axioms ray_far
#print axioms rayleigh_ties_best
#print axioms rayleigh_ties_none
#print axioms rayleigh_ties_equal
#print axioms edge_height_kijimaI

end Surpyval.RepairRayleighTies
