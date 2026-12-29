import SurpyvalProofs.RepairHand

/-!
# Imperfect repair: the first cell, and the two together with ties (`docs/proofs/repair.rst`, Theorems 8 (1) and 11)

`cell_growth` (`RepairCells.lean`) bounds a later row's mean of `v' / t` over a cell from `q₁ > 0`. Here is the cell from `q₁ = 0`, where the row's
ages start at 0. And Theorem 11 where a failure is tied and the life is a Rayleigh: at `q = 0` that failure is at the age 0 and the likelihood is `-∞`,
so that no bound is asked for there.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairFirstCell

open RepairAges RepairRows Rows RepairMeans RepairCells RepairProfile RepairNone RepairAra RepairHand

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

omit [Fintype ι] in
/-- **Theorem 8 (1)** of repair.rst, a later row's mean of `v' / t` in the cell from 0, from below. -/
theorem first_cell_low (h : S.Legal) {r : ι} (hd : 0 < S.d r) (hx : 0 < S.x r) {q q₂ b b₂ : ℝ} (hq : 0 < q) (hq2 : q ≤ q₂) (hb : 0 < b)
    (hb2 : b ≤ b₂) : deriv (S.v r) 0 * mean (fun t => 1 / t) (S.v r q₂) (S.u r q₂) b₂ ≤
      deriv (S.v r) q * mean (fun t => 1 / t) (S.v r q) (S.u r q) b := by
  have A := (h.later r hd).1
  have hq20 : 0 < q₂ := hq.trans_le hq2
  have m2 : S.v r q ≤ S.v r q₂ := h.v_mono r hq.le hq20.le hq2
  have hv := A.pos hd hq
  have hv2 := A.pos hd hq20
  obtain ⟨v', h1, -, h2, -⟩ := repair_ages_rise A hd
  have e : ∀ q, deriv (S.v r) q = v' q := fun q => (h1 q).deriv
  have fall : ∀ v u, 0 < v → v ≤ u → Falls (fun t : ℝ => 1 / t) v u := fun v u h1 h2 => .of_antitone (one_div_falls h1) h2
  have pos : 0 ≤ mean (fun t => 1 / t) (S.v r q₂) (S.v r q₂ + S.x r) b₂ := by
    have := (mean_mem (fall _ _ hv2 (by linarith)) hv2.le (show S.v r q₂ < S.v r q₂ + S.x r by linarith) (hb.trans_le hb2)).1
    exact le_trans (by positivity) this
  have p : 0 ≤ v' q := by rw [← e]; exact deriv_v_nonneg h r hq.le
  simp only [Rows.u]
  rw [e, e]
  exact mul_le_mul (h2 (Set.mem_Ici.2 le_rfl) hq.le hq.le) ((repair_mean_falls_shape hv2.le (by linarith) hb hb2 (fall _ _ hv2 (by linarith))).trans
    (repair_mean_falls_age hv.le m2 hx hb (fall _ _ hv (by linarith)))) pos p

/-- The mean of `1 / t` over a row at a shape `b > 1` is at most that of a row of the same length from the age 0. -/
lemma mean_inv_le {v x b : ℝ} (hv : 0 < v) (hx : 0 < x) (hb : 1 < b) : mean (fun t => 1 / t) v (v + x) b ≤ b / (b - 1) / x := by
  have hb0 : 0 < b := by linarith
  have hb1 : 0 < b - 1 := by linarith
  have hu : 0 < v + x := by linarith
  have e1 : ∫ t in v..v + x, 1 / t * t ^ (b - 1) = ((v + x) ^ (b - 1) - v ^ (b - 1)) / (b - 1) := by
    have e : ∫ t in v..v + x, 1 / t * t ^ (b - 1) = ∫ t in v..v + x, t ^ (b - 2) := by
      refine intervalIntegral.integral_congr fun t ht => ?_
      rw [Set.uIcc_of_le (by linarith)] at ht
      have ht0 : 0 < t := hv.trans_le ht.1
      show 1 / t * t ^ (b - 1) = t ^ (b - 2)
      rw [show b - 2 = (b - 1) - 1 by ring, rpow_sub_one ht0.ne' (b - 1)]; ring
    rw [e, integral_rpow (Or.inl (by linarith)), show b - 2 + 1 = b - 1 by ring]
  have e2 : mass v (v + x) b = ((v + x) ^ b - v ^ b) / b := by
    rw [mass, integral_rpow (Or.inl (by linarith)), sub_add_cancel]
  have hm : 0 < (v + x) ^ b - v ^ b := sub_pos.2 (rpow_lt_rpow hv.le (by linarith) hb0)
  rw [mean, e1, e2, div_div_div_eq, div_div, div_le_div_iff₀ (by positivity) (by positivity)]
  have p1 : (v + x) ^ b = (v + x) ^ (b - 1) * (v + x) := by rw [← rpow_add_one hu.ne']; congr 1; ring
  have p2 : v ^ b = v ^ (b - 1) * v := by rw [← rpow_add_one hv.ne']; congr 1; ring
  have p3 : v ^ (b - 1) ≤ (v + x) ^ (b - 1) := rpow_le_rpow hv.le (by linarith) hb1.le
  have p4 : 0 < v ^ (b - 1) := by positivity
  have key : ((v + x) ^ (b - 1) - v ^ (b - 1)) * x ≤ (v + x) ^ b - v ^ b := by rw [p1, p2]; nlinarith
  have := mul_le_mul_of_nonneg_left key (show 0 ≤ b * (b - 1) by positivity)
  linarith

omit [Fintype ι] in
/-- **Theorem 8 (1)** of repair.rst, a later row's mean of `v' / t` in the cell from 0, from above, where the shapes are above 1. -/
theorem first_cell_high (h : S.Legal) {r : ι} (hd : 0 < S.d r) (hx : 0 < S.x r) {q q₂ b₁ b : ℝ} (hq : 0 < q) (hq2 : q ≤ q₂) (hb1 : 1 < b₁)
    (hb : b₁ ≤ b) : deriv (S.v r) q * mean (fun t => 1 / t) (S.v r q) (S.u r q) b ≤ deriv (S.v r) q₂ * (b₁ / (b₁ - 1) / S.x r) := by
  have A := (h.later r hd).1
  have hv := A.pos hd hq
  have hq20 : 0 < q₂ := hq.trans_le hq2
  obtain ⟨v', h1, -, h2, -⟩ := repair_ages_rise A hd
  have e : ∀ q, deriv (S.v r) q = v' q := fun q => (h1 q).deriv
  have fall : Falls (fun t : ℝ => 1 / t) (S.v r q) (S.v r q + S.x r) := .of_antitone (one_div_falls hv) (by linarith)
  have pos : 0 ≤ mean (fun t => 1 / t) (S.v r q) (S.v r q + S.x r) b := by
    have := (mean_mem fall hv.le (show S.v r q < S.v r q + S.x r by linarith) (show 0 < b by linarith)).1
    exact le_trans (by positivity) this
  have p2 : 0 ≤ v' q₂ := by rw [← e]; exact deriv_v_nonneg h r hq20.le
  simp only [Rows.u]
  rw [e, e]
  exact mul_le_mul (h2 hq.le hq20.le hq2)
    ((repair_mean_falls_shape hv.le (by linarith) (by linarith) hb fall).trans (mean_inv_le hv hx hb1)) pos p2

/-! ## The two together, where a failure can be tied -/

variable {Sh : Set ℝ}

/-- **Theorem 11 (1)** of repair.rst, where a failure can be tied (a Rayleigh life): the bounds are asked for only where no failure is at the age 0, and hold
there; elsewhere the likelihood is 0. -/
theorem repair_two_together_ties (hSh : ∀ b ∈ Sh, 0 < b) (h : S.Legal) (hG : GoodGroups S G) {Q V V' : ℝ}
    (cells : ∀ q ∈ Set.Icc 0 Q, (∀ r, S.fail r = true → 0 < S.u r q) → ∀ b ∈ Sh, profile S G q b ≤ V)
    (tail : ∀ q, Q ≤ q → ∀ b ∈ Sh, profile S G q b ≤ V') {q b : ℝ} (hq : 0 ≤ q) (hu : ∀ r, S.fail r = true → 0 < S.u r q) (hb : b ∈ Sh)
    (η : γ → ℝ) : scaled S G q b η ≤ max V V' ∧ ∀ fit ε, max V V' ≤ fit + ε → scaled S G q b η ≤ fit + ε := by
  have h1 : scaled S G q b η ≤ max V V' := by
    refine (scaled_le_profile h hG hq (hSh b hb) η).trans ?_
    rcases le_total q Q with h2 | h2
    · exact (cells q ⟨hq, h2⟩ hu b hb).trans (le_max_left _ _)
    · exact (tail q h2 b hb).trans (le_max_right _ _)
  exact ⟨h1, fun fit ε h2 => h1.trans h2⟩

/-- **Theorem 11 (2)** of repair.rst, where a failure can be tied. -/
theorem repair_rises_none_ties (hSh : ∀ b ∈ Sh, 0 < b) (h : S.Legal) (hG : GoodGroups S G) {Q V B : ℝ} {bh : ℝ → ℝ} (hQ : 0 < Q)
    (cells : ∀ q ∈ Set.Icc 0 Q, (∀ r, S.fail r = true → 0 < S.u r q) → ∀ b ∈ Sh, profile S G q b ≤ V) (hVB : V < B)
    (hbh : ∀ q, Q ≤ q → bh q ∈ Sh ∧ ∀ b ∈ Sh, profile S G q b ≤ profile S G q (bh q))
    (rises : StrictMonoOn (fun q => profile S G q (bh q)) (Set.Ici Q)) (lim : Tendsto (fun q => profile S G q (bh q)) atTop (𝓝 B))
    {q b : ℝ} (hq : 0 ≤ q) (hu : ∀ r, S.fail r = true → 0 < S.u r q) (hb : b ∈ Sh) (η : γ → ℝ) :
    ∃ q' b' η', 0 < q' ∧ (∀ r, S.fail r = true → 0 < S.u r q') ∧ b' ∈ Sh ∧ scaled S G q b η < scaled S G q' b' η' := by
  have below : scaled S G q b η < B := by
    refine (scaled_le_profile h hG hq (hSh b hb) η).trans_lt ?_
    rcases le_total q Q with h2 | h2
    · exact (cells q ⟨hq, h2⟩ hu b hb).trans_lt hVB
    · exact tail_of_rises hbh rises lim q h2 b hb
  obtain ⟨q', h1, h2⟩ := ((lim.eventually_const_lt below).and (eventually_ge_atTop Q)).exists
  have hq' : 0 < q' := hQ.trans_le h2
  refine ⟨q', bh q', _, hq', fun r hr => ?_, (hbh q' h2).1, by rw [scaled_best h hG hq'.le (hSh _ (hbh q' h2).1)]; exact h1⟩
  rcases Nat.eq_zero_or_pos (S.d r) with e | e
  · have := h.first_pos r
    rw [(h.start r e).1] at this
    exact h.u_pos this hq'.le
  · exact lt_of_lt_of_le ((h.later r e).1.pos e hq') (h.v_le_u r q')

/-- **Theorem 11 (3)** of repair.rst, a Rayleigh life, where a failure can be tied: if `p` falls in the tail there is a maximum. -/
theorem repair_falls_best_rayleigh (h : S.Legal) (hG : GoodGroups S G) (hs : ¬S.Separates) {η : (ℝ × (Fin p → ℝ)) → γ → ℝ}
    (hη : ∀ θ r, eta S θ r = η θ (G r)) (onto : ∀ f : γ → ℝ, ∃ θ, η θ = f) {Q : ℝ} (hQ : 0 < Q)
    (falls : AntitoneOn (fun q => profile S G q 2) (Set.Ici Q)) : S.HasBest (Set.Ici 0) {2} := by
  obtain ⟨P, hP, hbest⟩ := best_on_rayleigh h hs (K := Set.Icc 0 Q) isCompact_Icc (fun q hq => hq.1) (q₀ := Q) ⟨hQ.le, le_rfl⟩ hQ
  refine ⟨P, ⟨hP.1.1, hP.2⟩, ?_⟩
  rintro ⟨q, b, θ⟩ ⟨h1, h2, h3⟩
  obtain rfl : b = 2 := h2
  rcases le_total q Q with h4 | h4
  · exact hbest _ ⟨⟨h1, h4⟩, rfl, h3⟩
  · obtain ⟨θ', hθ'⟩ := onto fun g => log (#(groupFails S G g) / groupJ S G g Q 2)
    have huQ : ∀ r, S.fail r = true → 0 < S.u r Q := fun r hr => by
      rcases Nat.eq_zero_or_pos (S.d r) with e | e
      · have := h.first_pos r
        rw [(h.start r e).1] at this
        exact h.u_pos this hQ.le
      · exact lt_of_lt_of_le ((h.later r e).1.pos e hQ) (h.v_le_u r Q)
    refine le_trans ?_ (hbest (Q, 2, θ') ⟨⟨hQ.le, le_rfl⟩, rfl, Or.inr huQ⟩)
    show S.logLik q 2 θ ≤ S.logLik Q 2 θ'
    rw [logLik_eq_scaled q 2 θ (hη θ), logLik_eq_scaled Q 2 θ' (hη θ'), hθ', scaled_best h hG hQ.le two_pos]
    exact (scaled_le_profile h hG (hQ.le.trans h4) two_pos _).trans (falls (Set.mem_Ici.2 le_rfl) h4 h4)

#print axioms first_cell_low
#print axioms first_cell_high
#print axioms repair_two_together_ties
#print axioms repair_rises_none_ties
#print axioms repair_falls_best_rayleigh

end Surpyval.RepairFirstCell
