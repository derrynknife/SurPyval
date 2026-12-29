import SurpyvalProofs.RepairTail

/-!
# Imperfect repair: which way the tail of a Kijima fit goes (`docs/proofs/repair.rst`, Theorem 10)

`gapH` and `gapΔ` are `H` and `Δ` of the page, with the rows' own weights `J`. The slope of `P` in the shape is `log q H + Δ` (`bend_eq`),
and that of the best over the shapes in `log q` is `(b - 1) (H - R)`, with an `R` that goes to 0 as `1 / q` (`growth_near`).
-/

open Finset Real Filter Topology

namespace Surpyval.RepairWay

open RepairAges RepairRows Rows GeneralBest RepairProfile RepairMeans RepairCells RepairKijima RepairTail RepairEnvelope

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

/-- `H` of the page: `∑_F d - ∑ N E [d]`. -/
noncomputable def gapH (S : Rows ι p) (G : ι → γ) (q b : ℝ) : ℝ :=
  ∑ g, (∑ r ∈ groupFails S G g, (S.d r : ℝ) - #(groupFails S G g) * ((∑ r with G r = g, S.J r q b * S.d r) / groupJ S G g q b))

/-- `Δ` of the page: `∑_F λ(u) - ∑ N E [λ]`. -/
noncomputable def gapΔ (S : Rows ι p) (G : ι → γ) (q b : ℝ) : ℝ :=
  ∑ g, (∑ r ∈ groupFails S G g, lam S r q (S.u r q) -
    #(groupFails S G g) * ((∑ r with G r = g, S.J r q b * meanLam S r q b) / groupJ S G g q b))

lemma meanLam_eq (h : S.Legal) {r : ι} (hx : 0 < S.x r) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) :
    meanLam S r q b = -mean (fun t => log (1 / t)) (S.v r q) (S.u r q) b - S.d r * log q := by
  have hm := mass_pos (h.v_nonneg r hq) (show S.v r q < S.u r q by rw [Rows.u]; linarith) hb
  have f1 := (Falls.of_log 1 (h.v_nonneg r hq) (h.v_le_u r q) one_pos).there b hb
  have low := mass_there (S.v r q) (S.u r q) hb
  have e : ∫ t in S.v r q..S.u r q, lam S r q t * t ^ (b - 1) =
      -(∫ t in S.v r q..S.u r q, log (1 / t) * t ^ (b - 1)) - S.d r * log q * mass (S.v r q) (S.u r q) b := by
    rw [mass, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_neg]
    refine Eq.trans ?_ (intervalIntegral.integral_sub f1.neg (low.const_mul _))
    refine intervalIntegral.integral_congr fun t _ => ?_
    show lam S r q t * t ^ (b - 1) = -(log (1 / t) * t ^ (b - 1)) - S.d r * log q * t ^ (b - 1)
    rw [one_div, log_inv, lam]; ring
  rw [meanLam, mean, e, mean]
  field_simp

/-- The slope of `P` in the shape is `log q H + Δ`. -/
theorem bend_eq (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) :
    bend S G q b = log q * gapH S G q b + gapΔ S G q b := by
  rw [bend, gapH, gapΔ, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun g _ => ?_
  have hJ := hG.groupJ_pos h g hq hb
  have e1 := meanLog_eq h hG g hq hb one_pos hx
  rw [log_one, zero_sub] at e1
  have e2 : ∑ r with G r = g, S.J r q b * meanLam S r q b =
      -(∑ r with G r = g, S.J r q b * mean (fun t => log (1 / t)) (S.v r q) (S.u r q) b) -
        log q * ∑ r with G r = g, S.J r q b * S.d r := by
    rw [mul_sum, ← sum_neg_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun r _ => by rw [meanLam_eq h (hx r) hq hb]; ring
  have e3 : ∑ r ∈ groupFails S G g, lam S r q (S.u r q) =
      ∑ r ∈ groupFails S G g, log (S.u r q) - log q * ∑ r ∈ groupFails S G g, (S.d r : ℝ) := by
    rw [mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun r _ => by rw [lam]; ring
  have e4 : meanLog S G g q b = -((∑ r with G r = g, S.J r q b * mean (fun t => log (1 / t)) (S.v r q) (S.u r q) b) / groupJ S G g q b) := by
    linarith
  rw [e2, e3, e4]
  field_simp
  ring

/-- `R` of the page: what `q G` differs from `H` by is at most `N X`, where no later row's `d (u / (a q ^ d) - 1)` is above `X`. -/
theorem growth_near (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {q b X : ℝ} (hq : 0 < q) (hb : 0 < b) (hX0 : 0 ≤ X)
    (hX : ∀ r, 0 < S.d r → S.d r * (S.u r q / (S.a r * q ^ S.d r) - 1) ≤ X) :
    |q * growth S G q b - gapH S G q b| ≤ (∑ g, (#(groupFails S G g) : ℝ)) * X := by
  have at_t : ∀ r t, 0 < t → S.v r q ≤ t → t ≤ S.u r q → 0 ≤ S.d r - q * deriv (S.v r) q / t ∧ S.d r - q * deriv (S.v r) q / t ≤ X :=
    fun r t ht h1 h2 => by
      rcases Nat.eq_zero_or_pos (S.d r) with e | e
      · rw [deriv_v_first h e, e]; simpa using hX0
      · have A := (h.later r e).1
        have hp : 0 < S.a r * q ^ S.d r := mul_pos A.lead (by positivity)
        have hr := growth_range h e hq
        have hd : (0 : ℝ) < S.d r := by exact_mod_cast e
        constructor
        · rw [sub_nonneg, div_le_iff₀ ht]
          exact hr.2.trans (mul_le_mul_of_nonneg_left h1 hd.le)
        · refine le_trans ?_ (hX r e)
          have hu : 0 < S.u r q := ht.trans_le h2
          have h3 : S.d r * (S.a r * q ^ S.d r) / S.u r q ≤ q * deriv (S.v r) q / t :=
            div_le_div₀ ((mul_pos hd hp).le.trans hr.1) hr.1 ht h2
          have h4 : 1 - S.a r * q ^ S.d r / S.u r q ≤ S.u r q / (S.a r * q ^ S.d r) - 1 := by
            have h5 : 2 ≤ S.u r q / (S.a r * q ^ S.d r) + S.a r * q ^ S.d r / S.u r q := by
              rw [div_add_div _ _ hp.ne' hu.ne', le_div_iff₀ (mul_pos hp hu)]
              nlinarith [sq_nonneg (S.u r q - S.a r * q ^ S.d r)]
            linarith
          have h5 := mul_le_mul_of_nonneg_left h4 hd.le
          rw [mul_sub, mul_one, ← mul_div_assoc] at h5
          linarith
  -- the mean of `d - q v' / t` in each row, times its weight
  have row : ∀ r, 0 ≤ S.J r q b * S.d r - q * (S.J r q b * (deriv (S.v r) q * mean (fun t => 1 / t) (S.v r q) (S.u r q) b)) ∧
      S.J r q b * S.d r - q * (S.J r q b * (deriv (S.v r) q * mean (fun t => 1 / t) (S.v r q) (S.u r q) b)) ≤ S.J r q b * X := fun r => by
    have hJ := h.J_pos (hx r) hq.le hb
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · rw [deriv_v_first h e, e]
      simpa using mul_nonneg hJ.le hX0
    · have A := (h.later r e).1
      have hv := A.pos e hq
      have hlt : S.v r q < S.u r q := by rw [Rows.u]; linarith [hx r]
      have fall : Falls (fun t : ℝ => 1 / t) (S.v r q) (S.u r q) := .of_antitone (one_div_falls hv) hlt.le
      have mm := mean_mem fall hv.le hlt hb
      have hi := mm.2 (1 / S.v r q) fun t ht => one_div_le_one_div_of_le hv ht.1.le
      have h1 := (at_t r _ hv le_rfl hlt.le).1
      have h2 := (at_t r _ (hv.trans hlt) hlt.le le_rfl).2
      have hd0 : 0 ≤ q * deriv (S.v r) q := mul_nonneg hq.le (deriv_v_nonneg h r hq.le)
      set m := mean (fun t : ℝ => 1 / t) (S.v r q) (S.u r q) b
      have h3 : q * deriv (S.v r) q * m ≤ q * deriv (S.v r) q / S.v r q := by
        have := mul_le_mul_of_nonneg_left hi hd0
        rwa [mul_one_div] at this
      have h4 : q * deriv (S.v r) q / S.u r q ≤ q * deriv (S.v r) q * m := by
        have := mul_le_mul_of_nonneg_left mm.1 hd0
        rwa [mul_one_div] at this
      have e1 : S.J r q b * S.d r - q * (S.J r q b * (deriv (S.v r) q * m)) = S.J r q b * (S.d r - q * deriv (S.v r) q * m) := by ring
      rw [e1]
      exact ⟨mul_nonneg hJ.le (by linarith), mul_le_mul_of_nonneg_left (by linarith) hJ.le⟩
  have hu : ∀ r, 0 < S.u r q := fun r => h.u_pos (hx r) hq.le
  rw [growth, gapH, mul_sum, ← sum_sub_distrib, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun g _ => ?_)
  have hJ := hG.groupJ_pos h g hq.le hb
  set N : ℝ := (#(groupFails S G g) : ℝ)
  have hN : 0 ≤ N := Nat.cast_nonneg _
  have f1 : 0 ≤ ∑ r ∈ groupFails S G g, ((S.d r : ℝ) - q * deriv (S.v r) q / S.u r q) ∧
      ∑ r ∈ groupFails S G g, ((S.d r : ℝ) - q * deriv (S.v r) q / S.u r q) ≤ N * X := by
    refine ⟨sum_nonneg fun r _ => (at_t r _ (hu r) (h.v_le_u r q) le_rfl).1, ?_⟩
    have := sum_le_card_nsmul (groupFails S G g) _ X fun r _ => (at_t r _ (hu r) (h.v_le_u r q) le_rfl).2
    rwa [nsmul_eq_mul] at this
  set M := (∑ r with G r = g, S.J r q b * S.d r) / groupJ S G g q b - q * meanGrowth S G g q b
  have f2 : 0 ≤ M ∧ M ≤ X := by
    have e1 : M = (∑ r with G r = g, (S.J r q b * S.d r -
        q * (S.J r q b * (deriv (S.v r) q * mean (fun t => 1 / t) (S.v r q) (S.u r q) b)))) / groupJ S G g q b := by
      simp only [M]
      rw [← meanGrowth_eq h g hq.le hb hx, sum_sub_distrib, ← mul_sum]; ring
    rw [e1]
    refine ⟨div_nonneg (sum_nonneg fun r _ => (row r).1) hJ.le, (div_le_iff₀ hJ).2 ?_⟩
    rw [groupJ, mul_sum]
    exact sum_le_sum fun r _ => (row r).2.trans (le_of_eq (mul_comm _ _))
  have e2 : q * (∑ r ∈ groupFails S G g, deriv (S.v r) q / S.u r q - N * meanGrowth S G g q b) -
      (∑ r ∈ groupFails S G g, (S.d r : ℝ) - N * ((∑ r with G r = g, S.J r q b * S.d r) / groupJ S G g q b)) =
      N * M - ∑ r ∈ groupFails S G g, ((S.d r : ℝ) - q * deriv (S.v r) q / S.u r q) := by
    rw [sum_sub_distrib]
    have : ∑ r ∈ groupFails S G g, q * deriv (S.v r) q / S.u r q = q * ∑ r ∈ groupFails S G g, deriv (S.v r) q / S.u r q := by
      rw [mul_sum]; exact sum_congr rfl fun r _ => by ring
    rw [this]; simp only [M]; ring
  rw [e2]
  have := mul_le_mul_of_nonneg_left f2.2 hN
  have := mul_nonneg hN f2.1
  exact abs_le.2 ⟨by linarith [f1.2], by linarith [f1.1]⟩

/-- `P` is continuous in both. -/
lemma continuousOn_profile₂ (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) :
    ContinuousOn (fun P : ℝ × ℝ => profile S G P.1 P.2) (Set.Ici 0 ×ˢ Set.Ioi 0) := by
  have c1 : ∀ r, ContinuousOn (fun P : ℝ × ℝ => log (S.u r P.1)) (Set.Ici 0 ×ˢ Set.Ioi 0) := fun r =>
    ((h.continuous_u r).comp continuous_fst).continuousOn.log fun P hP => (h.u_pos (hx r) hP.1).ne'
  have c2 : ∀ g, ContinuousOn (fun P : ℝ × ℝ => groupJ S G g P.1 P.2) (Set.Ici 0 ×ˢ Set.Ioi 0) := fun g =>
    continuousOn_finsetSum _ fun r _ => (h.continuousOn_J r).mono fun P hP => ⟨Set.mem_univ _, hP.2⟩
  have c3 : ContinuousOn (fun P : ℝ × ℝ => P.2 - 1) (Set.Ici 0 ×ˢ Set.Ioi 0) := by fun_prop
  unfold profile groupTerm
  exact continuousOn_finsetSum _ fun g _ => (((c3.mul (continuousOn_finsetSum _ fun r _ => c1 r)).sub
    (continuousOn_const.mul ((c2 g).log fun P hP => (hG.groupJ_pos h g hP.1 hP.2).ne'))).add continuousOn_const).sub continuousOn_const

/-- What Theorem 10 supposes of the tail, for every `log q ≥ s`. `c₁` and `c₂` are of one sign, as the page's `c*` between them; `X` is no less than
any later row's `d x⁺` at `log q = s`. -/
structure Tail (S : Rows ι p) (G : ι → γ) (s c₁ c₂ h₁ h₂ Δ₀ X : ℝ) : Prop where
  s1 : 1 ≤ s
  c12 : c₁ < c₂
  one_sign : 0 < c₁ ∨ c₂ < 0
  small : |c₁| ≤ s / 2 ∧ |c₂| ≤ s / 2
  low : 0 < h₁ ∧ ∀ q, 0 < q → s ≤ log q → h₁ ≤ gapH S G q (1 + c₁ / log q) ∧ 0 < s * h₁ + gapΔ S G q (1 + c₁ / log q)
  high : 0 < h₂ ∧ ∀ q, 0 < q → s ≤ log q → gapH S G q (1 + c₂ / log q) ≤ -h₂ ∧ -(s * h₂) + gapΔ S G q (1 + c₂ / log q) < 0
  X0 : 0 ≤ X
  excess : ∀ r, 0 < S.d r → S.d r * (S.u r (exp s) / (S.a r * exp s ^ S.d r) - 1) ≤ X
  gain : (∑ g, (#(groupFails S G g) : ℝ)) * X < Δ₀ / s

variable {s c₁ c₂ h₁ h₂ Δ₀ X : ℝ}

/-- In the tail the best shape is between `1 + c₁ / log q` and `1 + c₂ / log q`, ... -/
lemma Tail.shape [Nonempty γ] (T : Tail S G s c₁ c₂ h₁ h₂ Δ₀ X) (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {q : ℝ}
    (hq : 0 < q) (hqs : s ≤ log q) : ∃ b, 1 / 2 ≤ b ∧ b ≤ 3 / 2 ∧ c₁ < (b - 1) * log q ∧ (b - 1) * log q < c₂ ∧
      ∀ b', 0 < b' → profile S G q b' ≤ profile S G q b := by
  have hθ : 0 < log q := by linarith [T.s1]
  have half : ∀ c, |c| ≤ s / 2 → |c / log q| ≤ 1 / 2 := fun c hc => by
    rw [abs_div, abs_of_pos hθ, div_le_iff₀ hθ]; linarith
  have b1 := abs_le.1 (half c₁ T.small.1)
  have b2 := abs_le.1 (half c₂ T.small.2)
  have hb1 : 0 < 1 + c₁ / log q := by linarith
  have hb2 : 0 < 1 + c₂ / log q := by linarith
  obtain ⟨l1, l2⟩ := T.low.2 q hq hqs
  obtain ⟨m1, m2⟩ := T.high.2 q hq hqs
  have up : 0 < bend S G q (1 + c₁ / log q) := by
    rw [bend_eq h hG hx hq.le hb1]
    have := mul_le_mul hqs l1 T.low.1.le hθ.le
    linarith
  have down : bend S G q (1 + c₂ / log q) < 0 := by
    rw [bend_eq h hG hx hq.le hb2]
    have h1 := mul_le_mul_of_nonneg_left m1 hθ.le
    have h2 := mul_le_mul_of_nonneg_right hqs T.high.1.le
    linarith
  obtain ⟨b, hb, hbest⟩ := cell_shape h hG hq.le hb1 (by have := div_lt_div_of_pos_right T.c12 hθ; linarith) up down
  refine ⟨b, by linarith [hb.1], by linarith [hb.2], ?_, ?_, hbest⟩
  · have := (div_lt_iff₀ hθ).1 (show c₁ / log q < b - 1 by linarith [hb.1]); exact this
  · have := (lt_div_iff₀ hθ).1 (show b - 1 < c₂ / log q by linarith [hb.2]); exact this

/-- ... and there the slope of `p` in `log q` has the sign of `-(b - 1) Δ`. -/
lemma Tail.slope (T : Tail S G s c₁ c₂ h₁ h₂ Δ₀ X) (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {q b : ℝ}
    (hq : 0 < q) (hqs : s ≤ log q) (hb : 0 < b) (hbest : ∀ b', 0 < b' → profile S G q b' ≤ profile S G q b) :
    (Δ₀ ≤ gapΔ S G q b → growth S G q b < 0) ∧ (gapΔ S G q b ≤ -Δ₀ → 0 < growth S G q b) := by
  have hs0 : 0 < s := by linarith [T.s1]
  have hθ : 0 < log q := hs0.trans_le hqs
  have flat : bend S G q b = 0 := by
    have d := (profile_slope h hG hq.le hb).1
    have loc : IsLocalMax (profile S G q) b := by
      filter_upwards [Ioi_mem_nhds hb] with b' hb'
      exact hbest b' hb'
    exact loc.hasDerivAt_eq_zero d
  rw [bend_eq h hG hx hq.le hb] at flat
  set N := ∑ g, (#(groupFails S G g) : ℝ)
  have hN : 0 ≤ N := sum_nonneg fun g _ => Nat.cast_nonneg _
  -- `x⁺` falls as `1 / q`
  have near := growth_near h hG hx (X := X * (exp s / q)) hq hb (mul_nonneg T.X0 (by positivity)) fun r hr => by
    have h1 := (excess_falls h hr (exp_pos s) ((le_log_iff_exp_le hq).1 hqs)).2
    have h2 := mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg (α := ℝ) (S.d r))
    have h3 := mul_le_mul_of_nonneg_right (T.excess r hr) (show 0 ≤ exp s / q by positivity)
    linarith
  -- and `1 / log q` more slowly
  have slow : N * (X * (exp s / q)) < Δ₀ / log q := by
    have e1 : exp s / q = exp (-(log q - s)) := by rw [neg_sub, exp_sub, exp_log hq]
    have h1 : log q / s ≤ exp (log q - s) := by
      have h2 := add_one_le_exp (log q - s)
      have h3 : log q / s ≤ 1 + (log q - s) := by
        rw [div_le_iff₀ hs0]
        nlinarith [T.s1]
      linarith
    have hΔ : 0 < Δ₀ / s := lt_of_le_of_lt (mul_nonneg hN T.X0) T.gain
    have hΔ0 : 0 < Δ₀ := by have := mul_pos hΔ hs0; rwa [div_mul_cancel₀ _ hs0.ne'] at this
    calc N * (X * (exp s / q)) = N * X * exp (-(log q - s)) := by rw [e1]; ring
      _ < Δ₀ / s * exp (-(log q - s)) := mul_lt_mul_of_pos_right T.gain (exp_pos _)
      _ ≤ Δ₀ / log q := by
        rw [exp_neg, ← div_eq_mul_inv, div_div, div_le_div_iff_of_pos_left hΔ0 (by positivity) hθ]
        rwa [div_le_iff₀ hs0, mul_comm] at h1
  have near := abs_le.1 near
  constructor
  · intro hΔ
    have h1 : gapH S G q b ≤ -(Δ₀ / log q) := by
      rw [← neg_div, le_div_iff₀ hθ]; linarith
    have : q * growth S G q b < 0 := by linarith
    by_contra h2
    linarith [mul_nonneg hq.le (not_lt.1 h2)]
  · intro hΔ
    have h1 : Δ₀ / log q ≤ gapH S G q b := by
      rw [div_le_iff₀ hθ]; linarith
    have : 0 < q * growth S G q b := by linarith
    by_contra h2
    linarith [mul_nonpos_of_nonneg_of_nonpos hq.le (not_lt.1 h2)]

/-- **Theorem 10** of repair.rst (which way the tail goes): under its three conditions, in groups, of rows without a gap of 0. With `bh q` the best
shape, `p q = P(q, bh q)` falls for all `log q ≥ s` if `c* Δ > 0`, and rises if `c* Δ < 0`. -/
theorem repair_tail_way [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) (T : Tail S G s c₁ c₂ h₁ h₂ Δ₀ X) :
    ∃ bh : ℝ → ℝ, (∀ q ∈ Set.Ici (exp s), 1 / 2 ≤ bh q ∧ bh q ≤ 3 / 2 ∧ c₁ < (bh q - 1) * log q ∧ (bh q - 1) * log q < c₂ ∧
        ∀ b, 0 < b → profile S G q b ≤ profile S G q (bh q)) ∧
      ((∀ q, 0 < q → s ≤ log q → ∀ b, c₁ ≤ (b - 1) * log q → (b - 1) * log q ≤ c₂ → Δ₀ ≤ SignType.sign c₁ * gapΔ S G q b) →
        StrictAntiOn (fun q => profile S G q (bh q)) (Set.Ici (exp s))) ∧
      ((∀ q, 0 < q → s ≤ log q → ∀ b, c₁ ≤ (b - 1) * log q → (b - 1) * log q ≤ c₂ → SignType.sign c₁ * gapΔ S G q b ≤ -Δ₀) →
        StrictMonoOn (fun q => profile S G q (bh q)) (Set.Ici (exp s))) := by
  have hs0 : 0 < s := by linarith [T.s1]
  have pos : ∀ q ∈ Set.Ici (exp s), 0 < q ∧ s ≤ log q := fun q hq =>
    have h0 : 0 < q := (exp_pos s).trans_le hq
    ⟨h0, (le_log_iff_exp_le h0).2 hq⟩
  choose! bh hbh using fun q (hq : q ∈ Set.Ici (exp s)) => T.shape h hG hx (pos q hq).1 (pos q hq).2
  refine ⟨bh, hbh, ?_⟩
  have bpos : ∀ q ∈ Set.Ici (exp s), 0 < bh q := fun q hq => by linarith [(hbh q hq).1]
  have env : ∀ q ∈ Set.Ioi (exp s), HasDerivAt (fun q => profile S G q (bh q)) ((bh q - 1) * growth S G q (bh q)) q := fun q hq =>
    repair_envelope h hG hx isOpen_Ioi (fun q (hq : exp s < q) => (exp_pos s).trans hq)
      (fun q (hq : exp s < q) => ⟨bpos q hq.le, (hbh q hq.le).2.2.2.2⟩) hq
  have cont2 := continuousOn_profile₂ h hG hx
  -- the closed end, from above and from below
  have endLow : ∀ ε > 0, ∀ᶠ q in 𝓝[>] (exp s), profile S G (exp s) (bh (exp s)) - ε < profile S G q (bh q) := fun ε hε => by
    have hb := bpos (exp s) Set.self_mem_Ici
    have c : ContinuousAt (fun q => profile S G q (bh (exp s))) (exp s) :=
      (continuousOn_profile h hG (fun r _ => hx r) hb).continuousAt (Ici_mem_nhds (exp_pos s))
    filter_upwards [(c.tendsto.mono_left nhdsWithin_le_nhds).eventually_const_lt (sub_lt_self _ hε), self_mem_nhdsWithin] with q h1 h2
    exact h1.trans_le ((hbh q (Set.mem_Ici.2 (le_of_lt (Set.mem_Ioi.1 h2)))).2.2.2.2 _ hb)
  have endHigh : ∀ ε > 0, ∀ᶠ q in 𝓝[>] (exp s), profile S G q (bh q) < profile S G (exp s) (bh (exp s)) + ε := fun ε hε => by
    have comp : IsCompact (Set.Icc (exp s) (exp s + 1) ×ˢ Set.Icc (1 / 2 : ℝ) (3 / 2)) := isCompact_Icc.prod isCompact_Icc
    have uc := comp.uniformContinuousOn_of_continuous (cont2.mono fun P hP =>
      ⟨(exp_pos s).le.trans hP.1.1, show 0 < P.2 by linarith [hP.2.1]⟩)
    obtain ⟨δ, hδ, hu⟩ := Metric.uniformContinuousOn_iff.1 uc ε hε
    filter_upwards [Ioo_mem_nhdsGT (show exp s < exp s + min δ 1 by linarith [lt_min hδ one_pos])] with q hq
    have hq' : q ∈ Set.Ici (exp s) := hq.1.le
    have hb := hbh q hq'
    have h1 := hu (q, bh q) ⟨⟨hq.1.le, by linarith [hq.2, min_le_right δ 1]⟩, hb.1, hb.2.1⟩ (exp s, bh q)
      ⟨⟨le_rfl, by linarith⟩, hb.1, hb.2.1⟩ (by
        rw [Prod.dist_eq, dist_self, max_eq_left dist_nonneg, Real.dist_eq, abs_of_pos (by linarith [hq.1])]
        linarith [hq.2, min_le_left δ 1])
    rw [Real.dist_eq] at h1
    have h2 := (hbh (exp s) Set.self_mem_Ici).2.2.2.2 (bh q) (bpos q hq')
    linarith [(abs_lt.1 h1).2]
  have sgn : ∀ q ∈ Set.Ici (exp s), 0 < SignType.sign c₁ * (bh q - 1) := fun q hq => by
    obtain ⟨-, -, h1, h2, -⟩ := hbh q hq
    have hθ : 0 < log q := hs0.trans_le (pos q hq).2
    rcases T.one_sign with h3 | h3
    · rw [sign_pos h3]
      have := pos_of_mul_pos_left (h3.trans h1) hθ.le
      simpa using this
    · rw [sign_neg (T.c12.trans h3)]
      have : bh q - 1 < 0 := by
        by_contra h4
        linarith [mul_nonneg (not_lt.1 h4) hθ.le]
      simpa using this
  have sq : (SignType.sign c₁ : ℝ) * SignType.sign c₁ = 1 := by
    rcases T.one_sign with h3 | h3
    · rw [sign_pos h3]; simp
    · rw [sign_neg (T.c12.trans h3)]; simp
  constructor
  · intro hΔ
    have open' : StrictAntiOn (fun q => profile S G q (bh q)) (Set.Ioi (exp s)) := by
      refine strictAntiOn_of_deriv_neg (convex_Ioi _) (fun q hq => (env q hq).continuousAt.continuousWithinAt) fun q hq => ?_
      rw [interior_Ioi] at hq
      have hq' : q ∈ Set.Ici (exp s) := Set.mem_Ici.2 (le_of_lt (Set.mem_Ioi.1 hq))
      obtain ⟨-, -, h1, h2, h3⟩ := hbh q hq'
      rw [(env q hq).deriv]
      have h4 := hΔ q (pos q hq').1 (pos q hq').2 (bh q) h1.le h2.le
      have h5 := T.slope h hG hx (pos q hq').1 (pos q hq').2 (bpos q hq') h3
      have h6 := sgn q hq'
      rcases T.one_sign with h7 | h7
      · rw [sign_pos h7] at h4 h6
        simp only [SignType.coe_one, one_mul] at h4 h6
        exact mul_neg_of_pos_of_neg h6 (h5.1 h4)
      · rw [sign_neg (T.c12.trans h7)] at h4 h6
        simp only [SignType.coe_neg_one, neg_mul, one_mul] at h4 h6
        exact mul_neg_of_neg_of_pos (by linarith) (h5.2 (by linarith))
    intro q hq q' hq' hlt
    rcases (show exp s ≤ q from hq).eq_or_lt with rfl | h1
    · -- from the closed end
      set m := (exp s + q') / 2
      have hm : exp s < m ∧ m < q' := ⟨by simp only [m]; linarith, by simp only [m]; linarith⟩
      have h2 := open' (Set.mem_Ioi.2 hm.1) (Set.mem_Ioi.2 hlt) hm.2
      obtain ⟨q'', h3, h4⟩ := ((endHigh _ (sub_pos.2 h2)).and (Ioo_mem_nhdsGT hm.1)).exists
      have h5 := open' (Set.mem_Ioi.2 h4.1) (Set.mem_Ioi.2 hm.1) h4.2
      simp only at h2 h3 h5 ⊢
      linarith
    · exact open' (Set.mem_Ioi.2 h1) (Set.mem_Ioi.2 (h1.trans hlt)) hlt
  · intro hΔ
    have open' : StrictMonoOn (fun q => profile S G q (bh q)) (Set.Ioi (exp s)) := by
      refine strictMonoOn_of_deriv_pos (convex_Ioi _) (fun q hq => (env q hq).continuousAt.continuousWithinAt) fun q hq => ?_
      rw [interior_Ioi] at hq
      have hq' : q ∈ Set.Ici (exp s) := Set.mem_Ici.2 (le_of_lt (Set.mem_Ioi.1 hq))
      obtain ⟨-, -, h1, h2, h3⟩ := hbh q hq'
      rw [(env q hq).deriv]
      have h4 := hΔ q (pos q hq').1 (pos q hq').2 (bh q) h1.le h2.le
      have h5 := T.slope h hG hx (pos q hq').1 (pos q hq').2 (bpos q hq') h3
      have h6 := sgn q hq'
      rcases T.one_sign with h7 | h7
      · rw [sign_pos h7] at h4 h6
        simp only [SignType.coe_one, one_mul] at h4 h6
        exact mul_pos h6 (h5.2 h4)
      · rw [sign_neg (T.c12.trans h7)] at h4 h6
        simp only [SignType.coe_neg_one, neg_mul, one_mul] at h4 h6
        exact mul_pos_of_neg_of_neg (by linarith) (h5.1 (by linarith))
    intro q hq q' hq' hlt
    rcases (show exp s ≤ q from hq).eq_or_lt with rfl | h1
    · set m := (exp s + q') / 2
      have hm : exp s < m ∧ m < q' := ⟨by simp only [m]; linarith, by simp only [m]; linarith⟩
      have h2 := open' (Set.mem_Ioi.2 hm.1) (Set.mem_Ioi.2 hlt) hm.2
      obtain ⟨q'', h3, h4⟩ := ((endLow _ (sub_pos.2 h2)).and (Ioo_mem_nhdsGT hm.1)).exists
      have h5 := open' (Set.mem_Ioi.2 h4.1) (Set.mem_Ioi.2 hm.1) h4.2
      simp only at h2 h3 h5 ⊢
      linarith
    · exact open' (Set.mem_Ioi.2 h1) (Set.mem_Ioi.2 (h1.trans hlt)) hlt

#print axioms bend_eq
#print axioms growth_near
#print axioms repair_tail_way

end Surpyval.RepairWay
