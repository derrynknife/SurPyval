import SurpyvalProofs.TruncatedProven
import SurpyvalProofs.TruncatedFarTail

/-!
# The box at the corner of two edges

For **Theorem 12 (b)** of `docs/proofs/truncated.rst`: next to the flat laws a box begins at two edges, and the chart ends at `a ≤ h exp (-Z)` or `k ≤ h² / Z²`. `corner_slope`: with the slope in `h` at most `S₁` and that in the other coordinate at most `S₂` all over the box, the
log-likelihood falls on the straight way from the corner where `S₁` and the positive part of `S₂` times the greatest `k / h` are together below 0. `falls_below_bound`: it is enough that this holds of a function that is not below the log-likelihood
and comes to it at the corner, such as the one in which a unit still running after `p` counts as `-h (p - l)` (`running_line`), as SurPyval has it for the normal law.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedCorner

open TruncatedDefinitions TruncatedLimits TruncatedLimitsWhole TruncatedLimitsReached TruncatedFour TruncatedProven TruncatedFarTail

/-- **The slope on the straight way from the corner** to `(h, k)`, `k ≤ ρ h`. -/
theorem corner_slope {g : ℝ × ℝ → ℝ} {h k ρ S₁ S₂ t : ℝ} {g₁ g₂ : ℝ} (hh : 0 < h) (hk : 0 ≤ k) (hρ : k ≤ ρ * h) (hd : HasFDerivAt g (g₁ • ContinuousLinearMap.fst ℝ ℝ ℝ + g₂ • ContinuousLinearMap.snd ℝ ℝ ℝ) (t * h, t * k))
    (h1 : g₁ ≤ S₁) (h2 : g₂ ≤ S₂) (h3 : S₁ + max S₂ 0 * ρ < 0) : ∃ m < 0, HasDerivAt (fun t : ℝ => g (t * h, t * k)) m t := by
  have line : HasDerivAt (fun t : ℝ => (t * h, t * k)) (h, k) t := by
    have a : HasDerivAt (fun t : ℝ => t * h) h t := by simpa using (hasDerivAt_id t).mul_const h
    have b : HasDerivAt (fun t : ℝ => t * k) k t := by simpa using (hasDerivAt_id t).mul_const k
    exact a.prodMk b
  refine ⟨g₁ * h + g₂ * k, ?_, (HasFDerivAt.comp_hasDerivAt (l := g) (f := fun t : ℝ => (t * h, t * k)) t hd line).congr_deriv (by simp)⟩
  have m0 : 0 ≤ max S₂ 0 := le_max_right _ _
  have a : g₁ * h ≤ S₁ * h := mul_le_mul_of_nonneg_right h1 hh.le
  have b : g₂ * k ≤ max S₂ 0 * k := mul_le_mul_of_nonneg_right (h2.trans (le_max_left _ _)) hk
  have c : max S₂ 0 * k ≤ max S₂ 0 * (ρ * h) := mul_le_mul_of_nonneg_left hρ m0
  nlinarith

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- **Below the best limit by way of a bound**: `g` falls all along the way `γ`, which comes from outside of every closed and bounded set of members; it is not below the log-likelihood at the member that the way ends at, and comes to it at the start. -/
theorem falls_below_bound (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) {γ : ℝ → ℝ × ℝ} {g : ℝ → ℝ} {X : ℝ} (hX : 0 < X) (hpos : ∀ x, 0 < x → x ≤ X → 0 < (γ x).1) (hg : ∀ x, 0 < x → x ≤ X → ∃ m < 0, HasDerivAt g m x)
    (hend : F.law.lik D (γ X).1 (γ X).2 ≤ g X) (hstart : Tendsto (fun x => F.law.lik D (γ x).1 (γ x).2 - g x) (𝓝[>] 0) (𝓝 0)) (hl : ∀ K : Set (ℝ × ℝ), IsCompact K → K ⊆ {p | 0 < p.1} → ∀ᶠ x in 𝓝[>] 0, γ x ∉ K) :
    (F.law.lik D (γ X).1 (γ X).2 : EReal) < limitTop D := by
  have anti : StrictAntiOn g (Ioc 0 X) := by
    refine strictAntiOn_of_deriv_neg (convex_Ioc 0 X) (fun x hx => ?_) fun x hx => ?_
    · obtain ⟨m, -, h⟩ := hg x hx.1 hx.2; exact h.continuousAt.continuousWithinAt
    · have hx := interior_subset hx
      obtain ⟨m, hm, h⟩ := hg x hx.1 hx.2; rw [h.deriv]; exact hm
  let x : ℕ → ℝ := fun k => X / 2 * (1 / ((k : ℝ) + 1))
  have x0 : ∀ k, 0 < x k := fun k => by simp only [x]; positivity
  have x1 : ∀ k, x k ≤ X / 2 := fun k => by
    have : 1 / ((k : ℝ) + 1) ≤ 1 := by rw [div_le_one (by positivity)]; have : (0 : ℝ) ≤ k := k.cast_nonneg; linarith
    simp only [x]; nlinarith
  have hx : Tendsto x atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.mpr ⟨by simpa only [mul_zero] using (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul (X / 2), .of_forall x0⟩
  have ends := (ways_out F hF hD hN).1 (fun k => (γ (x k)).1) (fun k => (γ (x k)).2) (fun k => hpos _ (x0 k) ((x1 k).trans (by linarith))) fun K hK hp => hx.eventually (hl K hK hp)
  have half : g X < g (X / 2) := anti ⟨half_pos hX, by linarith⟩ ⟨hX, le_rfl⟩ (half_lt_self hX)
  set e := (g (X / 2) - g X) / 2 with he
  have e0 : 0 < e := by rw [he]; linarith
  have near := (hstart.comp hx).eventually (lt_mem_nhds (show -e < 0 by linarith))
  refine (EReal.coe_lt_coe_iff.mpr (show _ < g (X / 2) - e by linarith)).trans_le (le_trans ?_ ends)
  refine le_limsup_of_le (by isBoundedDefault) fun c hc => ?_
  obtain ⟨k, hk, hk'⟩ := (hc.and near).exists
  refine le_trans (EReal.coe_le_coe_iff.mpr ?_) hk
  have := anti.antitoneOn ⟨x0 k, (x1 k).trans (by linarith)⟩ ⟨half_pos hX, by linarith⟩ (x1 k)
  simp only [Function.comp_apply] at hk'; linarith

/-- **A unit still running under the normal law** has at most `-h (p - l)`, `h = a b`, and at least that less `(a + a² p) (p - l)`: next to the corner, where `a` goes to 0, the two are one. -/
theorem running_line {a b l p n : ℝ} (hn : 0 < n) (ha : 0 < a) (hb : 0 ≤ b) (hl : 0 ≤ l) (hlp : l < p) :
    normal.add a b ⟨.within p ⊤, l, ⊤, n⟩ ≤ n * -(a * b * (p - l)) ∧ n * -(a * b * (p - l) + (a + a ^ 2 * p) * (p - l)) ≤ normal.add a b ⟨.within p ⊤, l, ⊤, n⟩ := by
  have fair : TruncatedLimitsRight.Fair ⟨.within p ⊤, l, ⊤, n⟩ := LineRow.Legal.fair ⟨hn, (EReal.coe_le_coe_iff.mpr hlp.le), EReal.coe_lt_top p, le_rfl⟩
  refine ⟨tail_range TruncatedRates.normal_tame fair ha hb hl hlp.le fun y hy => rate_normal ha (hl.trans hy), ?_⟩
  -- the hazard is at most `1 + z`
  have hz : ∀ z : ℝ, 0 ≤ z → hazN z ≤ 1 + z := fun z h0 => by
    have m : MonotoneOn (fun z => z - hazN z) (Ici 0) := by
      have d : ∀ z, HasDerivAt (fun z => z - hazN z) (1 - hazN z * (hazN z - z)) z := fun z => (hasDerivAt_id z).sub (hasDeriv_hazN z)
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x _ => ?_
      rw [(d x).deriv]; linarith [(hazN_slope x).2]
    have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr h0) h0
    have h1 := (hazN_slope 0).2
    have : hazN 0 < 1 := by have := hazN_pos 0; nlinarith
    simp only at *; linarith
  have e : normal.add a b ⟨.within p ⊤, l, ⊤, n⟩ = n * -(TruncatedSteepCeilings.lossRange normal a (-b / a) l p) := by
    unfold TruncatedSteepCeilings.lossRange TruncatedSteepCeilings.live
    rw [at_mode ha, at_mode ha]
    simp only [Law.add, Law.seen, Law.chance, Law.upTo_top, Law.upTo_coe]; ring
  rw [e]
  refine mul_le_mul_of_nonneg_left (neg_le_neg ?_) hn.le
  have d : ∀ y, HasDerivAt (fun y => (a * b + a + a ^ 2 * p) * y - -log (TruncatedSteepCeilings.live normal (a * y + b))) ((a * b + a + a ^ 2 * p) - a * hazN (a * y + b)) y := fun y => by
    have k : HasDerivAt (fun y : ℝ => a * y + b) a y := by simpa using ((hasDerivAt_id y).const_mul a).add_const b
    have k2 : HasDerivAt (fun y => -log (TruncatedSteepCeilings.live normal (a * y + b))) (TruncatedRates.haz normal (a * y + b) * a) y := HasDerivAt.comp (h₂ := fun z => -log (TruncatedSteepCeilings.live normal z)) (h := fun y => a * y + b) y (TruncatedSteepCeilings.deriv_live _) k
    rw [TruncatedRates.haz_normal] at k2
    exact (((hasDerivAt_id y).const_mul _).fun_sub k2).congr_deriv (by ring)
  have m : MonotoneOn (fun y => (a * b + a + a ^ 2 * p) * y - -log (TruncatedSteepCeilings.live normal (a * y + b))) (Icc l p) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc l p) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun y hy => ?_
    have hy := interior_subset hy
    rw [(d y).deriv]
    have y0 : 0 ≤ y := hl.trans hy.1
    have h1 := mul_le_mul_of_nonneg_left (hz (a * y + b) (by positivity)) ha.le
    have h2 : a ^ 2 * y ≤ a ^ 2 * p := mul_le_mul_of_nonneg_left hy.2 (sq_nonneg a)
    nlinarith
  have := m (left_mem_Icc.mpr hlp.le) (right_mem_Icc.mpr hlp.le) hlp.le
  unfold TruncatedSteepCeilings.lossRange
  rw [at_mode ha, at_mode ha]
  simp only at this; linarith

end Surpyval.TruncatedCorner

#print axioms Surpyval.TruncatedCorner.corner_slope
#print axioms Surpyval.TruncatedCorner.falls_below_bound
#print axioms Surpyval.TruncatedCorner.running_line
