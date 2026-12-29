import SurpyvalProofs.RepairWay

/-!
# Imperfect repair: a fit in hand, the two together (`docs/proofs/repair.rst`, Theorems 11 and 13)

The likelihood here is `scaled`: with a scale for each group, whose logs are `η`. `edge_height` is `p → B` of Theorem 10.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairHand

open RepairAges RepairRows Rows GeneralBest RepairProfile RepairMeans RepairCells RepairKijima RepairTail RepairEnvelope RepairWay

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

/-- Beside the edge: for `q ≥ 1` and a shape of 1/2 or more, `P` is within a number times `|b - 1|` of `F((b - 1) log q)`. -/
theorem profile_near_tailF (h : S.Legal) (hG : GoodGroups S G) (ht : ¬S.Tied) : ∃ C ≥ 0, ∀ q, 1 ≤ q → ∀ b, 1 / 2 ≤ b →
    |profile S G q b - tailF S G ((b - 1) * log q)| ≤ C * |b - 1| := by
  obtain ⟨Λ, hΛ0, hΛ⟩ := exists_scaled_bound h ht
  refine ⟨∑ g, (#(groupFails S G g) : ℝ) * (2 * Λ + 2), sum_nonneg fun g _ => by positivity, fun q hq b hb => ?_⟩
  have hb0 : 0 < b := by linarith
  have hq0 : 0 < q := by linarith
  set c := (b - 1) * log q
  set δ := |b - 1| * (Λ + 2)
  have hδ : 0 ≤ δ := by positivity
  rw [profile, tailF, ← sum_sub_distrib, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun g _ => ?_)
  have hN : (0 : ℝ) ≤ #(groupFails S G g) := Nat.cast_nonneg _
  have hE := edgeTime_pos h hG g c
  have hJ := hG.groupJ_pos h g hq0.le hb0
  have e : ∀ s : ℝ, ∑ r with G r = g, S.x r * exp (c * S.d r + s) = exp s * edgeTime S G g c := fun s => by
    rw [edgeTime, mul_sum]; exact sum_congr rfl fun r _ => by rw [exp_add]; ring
  have low : exp (-δ) * edgeTime S G g c ≤ groupJ S G g q b := by
    rw [← e]; exact sum_le_sum fun r _ => by simpa [δ, c, sub_eq_add_neg] using (J_next h ht hΛ0 hq hb0 (hΛ q hq r)).1
  have high : groupJ S G g q b ≤ exp δ * edgeTime S G g c := by
    rw [← e]; exact sum_le_sum fun r _ => (J_next h ht hΛ0 hq hb0 (hΛ q hq r)).2 hb
  have l1 := log_le_log (mul_pos (exp_pos _) hE) low
  have l2 := log_le_log hJ high
  rw [log_mul (exp_pos _).ne' hE.ne', log_exp] at l1 l2
  have l3 : |log (groupJ S G g q b) - log (edgeTime S G g c)| ≤ δ := abs_le.2 ⟨by linarith, by linarith⟩
  have l4 : |∑ r ∈ groupFails S G g, lam S r q (S.u r q)| ≤ #(groupFails S G g) * Λ := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    have := sum_le_card_nsmul (groupFails S G g) (fun r => |lam S r q (S.u r q)|) Λ fun r _ => (hΛ q hq r).1
    rwa [nsmul_eq_mul] at this
  have e5 : (b - 1) * ∑ r ∈ groupFails S G g, log (S.u r q) =
      c * ∑ r ∈ groupFails S G g, (S.d r : ℝ) + (b - 1) * ∑ r ∈ groupFails S G g, lam S r q (S.u r q) := by
    rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun r _ => by simp only [lam, c]; ring
  have e6 : groupTerm S G g q b - (c * ∑ r ∈ groupFails S G g, (S.d r : ℝ) - #(groupFails S G g) * log (edgeTime S G g c) +
      #(groupFails S G g) * log #(groupFails S G g) - #(groupFails S G g)) =
      (b - 1) * ∑ r ∈ groupFails S G g, lam S r q (S.u r q) - #(groupFails S G g) * (log (groupJ S G g q b) - log (edgeTime S G g c)) := by
    rw [groupTerm, e5]; ring
  rw [e6]
  refine (abs_sub _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_nonneg hN]
  have h1 := mul_le_mul_of_nonneg_left l4 (abs_nonneg (b - 1))
  have h2 := mul_le_mul_of_nonneg_left l3 hN
  simp only [δ] at h2
  linarith

/-- **Theorem 10** of repair.rst, "toward `B`": where the best shape is within `C / log q` of 1, `p` tends to `B`, the highest value of `F(c)`. -/
theorem edge_height (h : S.Legal) (hG : GoodGroups S G) (ht : ¬S.Tied) {B cs C Q : ℝ} (hB : ∀ c, tailF S G c ≤ B) (hcs : tailF S G cs = B)
    {bh : ℝ → ℝ} (hbh : ∀ q, Q ≤ q → 1 / 2 ≤ bh q ∧ |(bh q - 1) * log q| ≤ C ∧ ∀ b, 0 < b → profile S G q b ≤ profile S G q (bh q)) :
    Tendsto (fun q => profile S G q (bh q)) atTop (𝓝 B) := by
  obtain ⟨K, hK0, hK⟩ := profile_near_tailF h hG ht
  have lim : ∀ a : ℝ, Tendsto (fun q : ℝ => a / log q) atTop (𝓝 0) := fun a => tendsto_const_nhds.div_atTop tendsto_log_atTop
  have lo : Tendsto (fun q => B - K * |cs / log q|) atTop (𝓝 B) := by simpa using ((lim cs).abs.const_mul K).const_sub B
  have hi : Tendsto (fun q => B + K * (C / log q)) atTop (𝓝 B) := by simpa using ((lim C).const_mul K).const_add B
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' lo hi ?_ ?_
  · filter_upwards [eventually_gt_atTop 1, eventually_ge_atTop Q, (lim cs).eventually (Ioo_mem_nhds (show -(1 / 2 : ℝ) < 0 by norm_num)
      (show (0 : ℝ) < 1 / 2 by norm_num))] with q h1 h2 h3
    have hθ := log_pos h1
    have h4 := hK q h1.le (1 + cs / log q) (by linarith [h3.1])
    have e : (1 + cs / log q - 1) * log q = cs := by rw [add_sub_cancel_left]; field_simp
    rw [e, hcs, add_sub_cancel_left] at h4
    have h5 := (hbh q h2).2.2 (1 + cs / log q) (by linarith [h3.1])
    linarith [(abs_le.1 h4).1]
  · filter_upwards [eventually_gt_atTop 1, eventually_ge_atTop Q] with q h1 h2
    have hθ := log_pos h1
    obtain ⟨h3, h4, -⟩ := hbh q h2
    have h5 := hK q h1.le (bh q) h3
    have h6 : |bh q - 1| ≤ C / log q := by
      rw [le_div_iff₀ hθ]; rwa [abs_mul, abs_of_pos hθ] at h4
    linarith [(abs_le.1 h5).2, hB ((bh q - 1) * log q), mul_le_mul_of_nonneg_left h6 hK0]

/-! ## Theorem 11

`Sh` are the shapes that the life can have: all above 0 for a Weibull, `{2}` for a Rayleigh. -/

variable {Sh : Set ℝ}

/-- **Theorem 11 (1)** of repair.rst: with `V` a bound of `P` for `q` from 0 to `Q` (Theorem 8) and `V'` one beyond `Q`, no parameter values have a
log-likelihood above the larger. A fit within `ε` of it is within `ε` of the highest there is. -/
theorem repair_two_together (hSh : ∀ b ∈ Sh, 0 < b) (h : S.Legal) (hG : GoodGroups S G) {Q V V' : ℝ} (cells : ∀ q ∈ Set.Icc 0 Q, ∀ b ∈ Sh, profile S G q b ≤ V)
    (tail : ∀ q, Q ≤ q → ∀ b ∈ Sh, profile S G q b ≤ V') {q b : ℝ} (hq : 0 ≤ q) (hb : b ∈ Sh) (η : γ → ℝ) :
    scaled S G q b η ≤ max V V' ∧ ∀ fit ε, max V V' ≤ fit + ε → scaled S G q b η ≤ fit + ε := by
  have h1 : scaled S G q b η ≤ max V V' := by
    refine (scaled_le_profile h hG hq (hSh b hb) η).trans ?_
    rcases le_total q Q with h2 | h2
    · exact (cells q ⟨hq, h2⟩ b hb).trans (le_max_left _ _)
    · exact (tail q h2 b hb).trans (le_max_right _ _)
  exact ⟨h1, fun fit ε h2 => h1.trans h2⟩

/-- **Theorem 11 (1)** of repair.rst, where `p` falls in the tail: `V' = V`. -/
theorem tail_of_falls {Q V : ℝ} {bh : ℝ → ℝ} (hQ : 0 ≤ Q) (cells : ∀ q ∈ Set.Icc 0 Q, ∀ b ∈ Sh, profile S G q b ≤ V)
    (hbh : ∀ q, Q ≤ q → bh q ∈ Sh ∧ ∀ b ∈ Sh, profile S G q b ≤ profile S G q (bh q))
    (falls : StrictAntiOn (fun q => profile S G q (bh q)) (Set.Ici Q)) : ∀ q, Q ≤ q → ∀ b ∈ Sh, profile S G q b ≤ V :=
  fun q hq b hb => ((hbh q hq).2 b hb).trans ((falls.antitoneOn Set.self_mem_Ici hq hq).trans (cells Q ⟨hQ, le_rfl⟩ _ (hbh Q le_rfl).1))

/-- **Theorem 11 (1)** of repair.rst, where `p` rises in the tail towards `B`: `V' = B`, and no value there is as high. -/
theorem tail_of_rises {Q B : ℝ} {bh : ℝ → ℝ} (hbh : ∀ q, Q ≤ q → bh q ∈ Sh ∧ ∀ b ∈ Sh, profile S G q b ≤ profile S G q (bh q))
    (rises : StrictMonoOn (fun q => profile S G q (bh q)) (Set.Ici Q)) (lim : Tendsto (fun q => profile S G q (bh q)) atTop (𝓝 B)) :
    ∀ q, Q ≤ q → ∀ b ∈ Sh, profile S G q b < B := fun q hq b hb => by
  have h1 : profile S G (q + 1) (bh (q + 1)) ≤ B := ge_of_tendsto lim (by
    filter_upwards [eventually_ge_atTop (q + 1)] with q' hq'
    exact rises.monotoneOn (show Q ≤ q + 1 by linarith) (show Q ≤ q' by linarith) hq')
  exact ((hbh q hq).2 b hb).trans_lt ((rises hq (show Q ≤ q + 1 by linarith) (lt_add_one q)).trans_le h1)

/-- **Theorem 11 (2)** of repair.rst: if `p` rises in the tail towards `B`, and is nowhere on `[0, Q]` above some `V < B`, there is no maximum: every
parameter values have better ones. -/
theorem repair_rises_none (hSh : ∀ b ∈ Sh, 0 < b) (h : S.Legal) (hG : GoodGroups S G) {Q V B : ℝ} {bh : ℝ → ℝ} (hQ : 0 ≤ Q)
    (cells : ∀ q ∈ Set.Icc 0 Q, ∀ b ∈ Sh, profile S G q b ≤ V) (hVB : V < B)
    (hbh : ∀ q, Q ≤ q → bh q ∈ Sh ∧ ∀ b ∈ Sh, profile S G q b ≤ profile S G q (bh q))
    (rises : StrictMonoOn (fun q => profile S G q (bh q)) (Set.Ici Q)) (lim : Tendsto (fun q => profile S G q (bh q)) atTop (𝓝 B))
    {q b : ℝ} (hq : 0 ≤ q) (hb : b ∈ Sh) (η : γ → ℝ) : ∃ q' b' η', 0 ≤ q' ∧ b' ∈ Sh ∧ scaled S G q b η < scaled S G q' b' η' := by
  have below : scaled S G q b η < B := by
    refine (scaled_le_profile h hG hq (hSh b hb) η).trans_lt ?_
    rcases le_total q Q with h2 | h2
    · exact (cells q ⟨hq, h2⟩ b hb).trans_lt hVB
    · exact tail_of_rises hbh rises lim q h2 b hb
  obtain ⟨q', h1, h2⟩ := ((lim.eventually_const_lt below).and (eventually_ge_atTop Q)).exists
  have hq' : 0 ≤ q' := hQ.trans h2
  exact ⟨q', bh q', _, hq', (hbh q' h2).1, by rw [scaled_best h hG hq' (hSh _ (hbh q' h2).1)]; exact h1⟩

/-- **Theorem 11 (3)** of repair.rst: if `p` falls in the tail there is a maximum. The best shapes for `q` from 0 to `Q` are between two numbers
above 0, as the cells of Theorem 8 have it. -/
theorem repair_falls_best (hSh : ∀ b ∈ Sh, 0 < b) (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {Q b₁ b₂ : ℝ} {bh : ℝ → ℝ} (hQ : 0 ≤ Q) (hb₁ : 0 < b₁)
    (hcl : IsClosed (Set.Icc b₁ b₂ ∩ Sh))
    (shapes : ∀ q ∈ Set.Icc 0 Q, ∃ b ∈ Set.Icc b₁ b₂, b ∈ Sh ∧ ∀ b' ∈ Sh, profile S G q b' ≤ profile S G q b)
    (hbh : ∀ q, Q ≤ q → bh q ∈ Sh ∧ ∀ b ∈ Sh, profile S G q b ≤ profile S G q (bh q))
    (falls : StrictAntiOn (fun q => profile S G q (bh q)) (Set.Ici Q)) :
    ∃ q b η, 0 ≤ q ∧ b ∈ Sh ∧ ∀ q' b' η', 0 ≤ q' → b' ∈ Sh → scaled S G q' b' η' ≤ scaled S G q b η := by
  obtain ⟨b₀, hb₀, hb₀S, -⟩ := shapes 0 ⟨le_rfl, hQ⟩
  obtain ⟨⟨q, b⟩, ⟨hq, hb⟩, hmax⟩ := (isCompact_Icc.prod (isCompact_Icc.of_isClosed_subset hcl Set.inter_subset_left)).exists_isMaxOn
    (s := Set.Icc 0 Q ×ˢ (Set.Icc b₁ b₂ ∩ Sh)) ⟨(0, b₀), ⟨le_rfl, hQ⟩, hb₀, hb₀S⟩
    ((continuousOn_profile₂ h hG hx).mono fun P hP => ⟨hP.1.1, hb₁.trans_le hP.2.1.1⟩)
  simp only at hq hb
  have hb0 : 0 < b := hb₁.trans_le hb.1.1
  have inside : ∀ q' ∈ Set.Icc 0 Q, ∀ b' ∈ Sh, profile S G q' b' ≤ profile S G q b := fun q' hq' b' hb' => by
    obtain ⟨b'', h1, h2, h3⟩ := shapes q' hq'
    exact (h3 b' hb').trans (isMaxOn_iff.1 hmax (q', b'') ⟨hq', h1, h2⟩)
  refine ⟨q, b, fun g => log (#(groupFails S G g) / groupJ S G g q b), hq.1, hb.2, fun q' b' η' hq' hb' => ?_⟩
  rw [scaled_best h hG hq.1 hb0]
  refine (scaled_le_profile h hG hq' (hSh b' hb') η').trans ?_
  rcases le_total q' Q with h1 | h1
  · exact inside q' ⟨hq', h1⟩ b' hb'
  · exact tail_of_falls (V := profile S G q b) hQ inside hbh falls q' h1 b' hb'

/-! ## Theorem 13 -/

/-- **Theorem 13** of repair.rst (a search in boxes): `L`, whose values can be `-∞`, is upper semicontinuous on a closed and bounded part `R` of the
parameters, at most `V` on it and at most `V'` outside it. Then no value is above the larger of the two; and if some point of `R` has
`L ≥ V'`, there is a highest point. -/
theorem repair_boxes {X : Type*} [TopologicalSpace X] {L : X → EReal} {R : Set X} {V V' : EReal} (hR : IsCompact R)
    (hL : UpperSemicontinuousOn L R) (h1 : ∀ x ∈ R, L x ≤ V) (h2 : ∀ x ∉ R, L x ≤ V') :
    (∀ x, L x ≤ max V V') ∧ ((∃ x ∈ R, V' ≤ L x) → ∃ x, ∀ y, L y ≤ L x) := by
  refine ⟨fun x => ?_, ?_⟩
  · by_cases hx : x ∈ R
    · exact (h1 x hx).trans (le_max_left _ _)
    · exact (h2 x hx).trans (le_max_right _ _)
  · rintro ⟨x₀, hx₀, h3⟩
    obtain ⟨x, hx, hmax⟩ := hL.exists_isMaxOn ⟨x₀, hx₀⟩ hR
    refine ⟨x, fun y => ?_⟩
    by_cases hy : y ∈ R
    · exact isMaxOn_iff.1 hmax y hy
    · exact (h2 y hy).trans (h3.trans (isMaxOn_iff.1 hmax x₀ hx₀))

#print axioms profile_near_tailF
#print axioms edge_height
#print axioms repair_two_together
#print axioms tail_of_falls
#print axioms tail_of_rises
#print axioms repair_rises_none
#print axioms repair_falls_best
#print axioms repair_boxes

end Surpyval.RepairHand
