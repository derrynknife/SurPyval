import SurpyvalProofs.RepairEnvelope
import SurpyvalProofs.RepairKijima

/-!
# Imperfect repair: a Kijima fit in hand, very old items (`docs/proofs/repair.rst`, Theorems 9 and 15)

`tailF` is `F(c)` of the page's Theorem 9: the edge's log-likelihood at the best scale of each group.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairTail

open RepairAges RepairRows Rows GeneralBest RepairProfile RepairMeans RepairCells RepairKijima

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

/-- The edge's time at risk of a group: `∑ x e ^ (c d)`. -/
noncomputable def edgeTime (S : Rows ι p) (G : ι → γ) (g : γ) (c : ℝ) : ℝ := ∑ r with G r = g, S.x r * exp (c * S.d r)

/-- `F(c)` of the page. -/
noncomputable def tailF (S : Rows ι p) (G : ι → γ) (c : ℝ) : ℝ :=
  ∑ g, (c * ∑ r ∈ groupFails S G g, (S.d r : ℝ) - #(groupFails S G g) * log (edgeTime S G g c) +
    #(groupFails S G g) * log #(groupFails S G g) - #(groupFails S G g))

/-- Its slope. -/
noncomputable def tailF' (S : Rows ι p) (G : ι → γ) (c : ℝ) : ℝ :=
  ∑ g, (∑ r ∈ groupFails S G g, (S.d r : ℝ) -
    #(groupFails S G g) * ((∑ r with G r = g, S.x r * exp (c * S.d r) * S.d r) / edgeTime S G g c))

lemma edgeTime_pos (h : S.Legal) (hG : GoodGroups S G) (g : γ) (c : ℝ) : 0 < edgeTime S G g c := by
  obtain ⟨r, hr, hx⟩ := hG.gap g
  exact sum_pos' (fun r _ => mul_nonneg (h.x_nonneg r) (exp_pos _).le) ⟨r, by simp [hr], mul_pos hx (exp_pos _)⟩

/-- `tailF` is the edge's log-likelihood (`edge`, `F(a, γ, c)` of the page) at the best scale of each group, ... -/
lemma edge_le_tailF (h : S.Legal) (hG : GoodGroups S G) {θ : ℝ × (Fin p → ℝ)} {η : γ → ℝ} (hη : ∀ r, eta S θ r = η (G r)) (c : ℝ) :
    edge S θ c ≤ tailF S G c := by
  have e : edge S θ c = ∑ g, (c * ∑ r ∈ groupFails S G g, (S.d r : ℝ) + #(groupFails S G g) * η g - exp (η g) * edgeTime S G g c) := by
    rw [edge, sum_sub_distrib]
    congr 1
    · rw [← sum_fiberwise (s := univ) (g := G)]
      refine sum_congr rfl fun g _ => ?_
      rw [← sum_filter, filter_filter, mul_sum, ← nsmul_eq_mul, ← sum_const, ← sum_add_distrib]
      refine sum_congr rfl fun r hr => ?_
      rw [hη, (mem_filter.1 hr).2.1]; ring
    · rw [← sum_fiberwise (s := univ) (g := G)]
      refine sum_congr rfl fun g _ => ?_
      rw [edgeTime, mul_sum]
      exact sum_congr rfl fun r hr => by rw [hη, (mem_filter.1 hr).2, exp_add]; ring
  rw [e]
  refine sum_le_sum fun g _ => ?_
  have hN : (0 : ℝ) < #(groupFails S G g) := by exact_mod_cast hG.fails g
  have hE := edgeTime_pos h hG g c
  have h1 := add_one_le_exp (η g + log (edgeTime S G g c) - log #(groupFails S G g))
  rw [exp_sub, exp_add, exp_log hE, exp_log hN, le_div_iff₀ hN] at h1
  linarith

/-- `F(c)` is concave: it is nowhere above its tangents. -/
lemma tailF_le_tangent (h : S.Legal) (hG : GoodGroups S G) (c₀ c : ℝ) : tailF S G c ≤ tailF S G c₀ + tailF' S G c₀ * (c - c₀) := by
  rw [tailF, tailF, tailF', sum_mul, ← sum_add_distrib]
  refine sum_le_sum fun g _ => ?_
  have hN : (0 : ℝ) ≤ #(groupFails S G g) := Nat.cast_nonneg _
  have hE := edgeTime_pos h hG g c₀
  have hE' := edgeTime_pos h hG g c
  set m := (∑ r with G r = g, S.x r * exp (c₀ * S.d r) * S.d r) / edgeTime S G g c₀
  -- `log ∑ x e ^ (c d) ≥ log ∑ x e ^ (c₀ d) + (c - c₀) m`
  have key : exp ((c - c₀) * m) * edgeTime S G g c₀ ≤ edgeTime S G g c := by
    have each : ∀ r, S.x r * exp (c₀ * S.d r) * (exp ((c - c₀) * m) * (1 + (c - c₀) * (S.d r - m))) ≤ S.x r * exp (c * S.d r) := fun r => by
      have h1 := add_one_le_exp ((c - c₀) * (S.d r - m))
      have h2 : exp (c * S.d r) = exp (c₀ * S.d r) * (exp ((c - c₀) * m) * exp ((c - c₀) * (S.d r - m))) := by
        rw [← exp_add, ← exp_add]; congr 1; ring
      rw [h2, mul_assoc]
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ (exp_pos _).le) (exp_pos _).le) (h.x_nonneg r)
      linarith
    refine le_trans (le_of_eq ?_) (sum_le_sum fun r _ => each r)
    have hm : ∑ r with G r = g, S.x r * exp (c₀ * S.d r) * S.d r = m * edgeTime S G g c₀ := (div_mul_cancel₀ _ hE.ne').symm
    have e : ∀ r, S.x r * exp (c₀ * S.d r) * (exp ((c - c₀) * m) * (1 + (c - c₀) * (S.d r - m))) =
        exp ((c - c₀) * m) * ((1 - (c - c₀) * m) * (S.x r * exp (c₀ * S.d r)) + (c - c₀) * (S.x r * exp (c₀ * S.d r) * S.d r)) := fun r => by ring
    simp only [e]
    rw [← mul_sum, sum_add_distrib, ← mul_sum, ← mul_sum, hm]
    rw [show ∑ r with G r = g, S.x r * exp (c₀ * S.d r) = edgeTime S G g c₀ from rfl]
    ring
  have h3 := log_le_log (mul_pos (exp_pos _) hE) key
  rw [log_mul (exp_pos _).ne' hE.ne', log_exp] at h3
  have h4 := mul_le_mul_of_nonneg_left h3 hN
  linarith

/-! ## Theorem 9 -/

/-- `λ` of the page: the log of an age of the row less `d log q`. -/
noncomputable def lam (S : Rows ι p) (r : ι) (q t : ℝ) : ℝ := log t - S.d r * log q

/-- `m_r(q, b)` of the page: the mean of `λ` in the row. -/
noncomputable def meanLam (S : Rows ι p) (r : ι) (q b : ℝ) : ℝ := mean (lam S r q) (S.v r q) (S.u r q) b

/-- What the page's `K` is no less than: the failures' `λ` less, for each group, `N` times a mean of the rows' means. -/
noncomputable def bracket (S : Rows ι p) (G : ι → γ) (q b : ℝ) (ω : ι → ℝ) : ℝ :=
  ∑ g, (∑ r ∈ groupFails S G g, lam S r q (S.u r q) - #(groupFails S G g) * ∑ r with G r = g, ω r * meanLam S r q b)

omit [Fintype ι] in
lemma lam_there (h : S.Legal) (r : ι) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) :
    IntervalIntegrable (fun t => lam S r q t * t ^ (b - 1)) MeasureTheory.volume (S.v r q) (S.u r q) := by
  have f1 := (Falls.of_log 1 (h.v_nonneg r hq) (h.v_le_u r q) one_pos).there b hb
  refine (f1.neg.sub ((mass_there (S.v r q) (S.u r q) hb).const_mul (S.d r * log q))).congr fun t _ => ?_
  show -(log (1 / t) * t ^ (b - 1)) - S.d r * log q * t ^ (b - 1) = lam S r q t * t ^ (b - 1)
  rw [one_div, log_inv, lam]; ring

/-- The likelihood beside the edge, with the page's bracket at the shape 1 and the weights of the edge. -/
theorem profile_le_tailF (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {q b : ℝ} (hq : 0 < q) (hb : 0 < b) :
    profile S G q b ≤ tailF S G ((b - 1) * log q) +
      (b - 1) * bracket S G q 1 (fun r => S.x r * exp ((b - 1) * log q * S.d r) / edgeTime S G (G r) ((b - 1) * log q)) := by
  set c := (b - 1) * log q
  set ω : ι → ℝ := fun r => S.x r * exp (c * S.d r) / edgeTime S G (G r) c
  rw [profile, tailF, bracket, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun g _ => ?_
  have hN : (0 : ℝ) ≤ #(groupFails S G g) := Nat.cast_nonneg _
  have hE := edgeTime_pos h hG g c
  set m := ∑ r with G r = g, ω r * meanLam S r q 1
  have hm : ∑ r with G r = g, S.x r * exp (c * S.d r) * meanLam S r q 1 = m * edgeTime S G g c := by
    simp only [m]
    rw [sum_mul]
    refine sum_congr rfl fun r hr => ?_
    simp only [ω, (mem_filter.1 hr).2]
    field_simp
  -- each row: `t ^ (b - 1) = e ^ (c d) e ^ ((b - 1) λ)`, and `e ^ y` is above its tangent
  have row : ∀ r, S.x r * exp (c * S.d r) * (exp ((b - 1) * m) * (1 + (b - 1) * (meanLam S r q 1 - m))) ≤ S.J r q b := fun r => by
    have hv := h.v_nonneg r hq.le
    have hlt : S.v r q < S.u r q := by rw [Rows.u]; linarith [hx r]
    have t1 := lam_there h r hq.le one_pos
    simp only [sub_self, rpow_zero, mul_one] at t1
    have hmass : mass (S.v r q) (S.u r q) 1 = S.x r := by simp [mass, Rows.u]
    have e1 : ∫ t in S.v r q..S.u r q, lam S r q t = S.x r * meanLam S r q 1 := by
      rw [meanLam, mean, hmass, mul_div_cancel₀ _ (hx r).ne']; simp
    have e2 : ∫ t in S.v r q..S.u r q, exp (c * S.d r) * (exp ((b - 1) * m) * (1 + (b - 1) * (lam S r q t - m))) =
        S.x r * exp (c * S.d r) * (exp ((b - 1) * m) * (1 + (b - 1) * (meanLam S r q 1 - m))) := by
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul]
      have e3 : ∀ t, 1 + (b - 1) * (lam S r q t - m) = (1 - (b - 1) * m) + (b - 1) * lam S r q t := fun t => by ring
      simp only [e3]
      rw [intervalIntegral.integral_add intervalIntegrable_const (t1.const_mul _), intervalIntegral.integral_const,
        intervalIntegral.integral_const_mul, e1, smul_eq_mul, show S.u r q - S.v r q = S.x r by rw [Rows.u]; ring]
      ring
    rw [← e2, Rows.Legal.J_eq_integral r q hb]
    have e3 : ∀ t, 1 + (b - 1) * (lam S r q t - m) = (1 - (b - 1) * m) + (b - 1) * lam S r q t := fun t => by ring
    refine intervalIntegral.integral_mono_on_of_le_Ioo hlt.le ?_ (mass_there _ _ hb) fun t ht => ?_
    · simp only [e3]
      exact ((intervalIntegrable_const.add (t1.const_mul _)).const_mul _).const_mul _
    · have ht0 := hv.trans_lt ht.1
      have h1 := add_one_le_exp ((b - 1) * (lam S r q t - m))
      have h2 : t ^ (b - 1) = exp (c * S.d r) * (exp ((b - 1) * m) * exp ((b - 1) * (lam S r q t - m))) := by
        rw [rpow_def_of_pos ht0, ← exp_add, ← exp_add]; congr 1; simp only [lam, c]; ring
      rw [h2]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le) (exp_pos _).le
  have key : exp ((b - 1) * m) * edgeTime S G g c ≤ groupJ S G g q b := by
    refine le_trans (le_of_eq ?_) (sum_le_sum fun r _ => row r)
    have e : ∀ r, S.x r * exp (c * S.d r) * (exp ((b - 1) * m) * (1 + (b - 1) * (meanLam S r q 1 - m))) =
        exp ((b - 1) * m) * ((1 - (b - 1) * m) * (S.x r * exp (c * S.d r)) + (b - 1) * (S.x r * exp (c * S.d r) * meanLam S r q 1)) :=
      fun r => by ring
    simp only [e]
    rw [← mul_sum, sum_add_distrib, ← mul_sum, ← mul_sum, hm]
    rw [show ∑ r with G r = g, S.x r * exp (c * S.d r) = edgeTime S G g c from rfl]
    ring
  have h3 := log_le_log (mul_pos (exp_pos _) hE) key
  rw [log_mul (exp_pos _).ne' hE.ne', log_exp] at h3
  have h4 := mul_le_mul_of_nonneg_left h3 hN
  have e5 : (b - 1) * ∑ r ∈ groupFails S G g, log (S.u r q) =
      c * ∑ r ∈ groupFails S G g, (S.d r : ℝ) + (b - 1) * ∑ r ∈ groupFails S G g, lam S r q (S.u r q) := by
    rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun r _ => by simp only [lam, c]; ring
  rw [groupTerm, e5]
  linarith

/-- **Theorem 9** of repair.rst (the tail), without covariates or in groups, of any rows without a gap of 0. `K` is the page's: no less than the
bracket for every `log q ≥ s`, every shape within 1/2 of 1 and all weights of the rows that add up to 1 in each group. Then for every
`log q ≥ s`, whatever the shape, `P` is at most every number `V` that no `F(c) + |c| K / s` passes. -/
theorem repair_tail_ceiling [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) (hx : ∀ r, 0 < S.x r) {s K : ℝ} (hs : 0 < s)
    (hK : ∀ q, 0 < q → s ≤ log q → ∀ b, |b - 1| ≤ 1 / 2 → ∀ ω : ι → ℝ, (∀ r, 0 ≤ ω r) → (∀ g, ∑ r with G r = g, ω r = 1) →
      |bracket S G q b ω| ≤ K)
    (h1 : tailF S G (s / 2) + K / 2 < tailF S G 0) (h2 : tailF S G (-(s / 2)) + K / 2 < tailF S G 0)
    (h3 : tailF' S G (s / 2) + K / s < 0) (h4 : -tailF' S G (-(s / 2)) + K / s < 0) {V : ℝ}
    (hV : ∀ c, tailF S G c + |c| * K / s ≤ V) {q : ℝ} (hq : 0 < q) (hqs : s ≤ log q) {b : ℝ} (hb : 0 < b) : profile S G q b ≤ V := by
  have hK0 : 0 ≤ K := by
    obtain ⟨g₀⟩ := ‹Nonempty γ›
    exact (abs_nonneg _).trans (hK q hq hqs 1 (by norm_num) (fun r => S.x r * exp (0 * S.d r) / edgeTime S G (G r) 0)
      (fun r => div_nonneg (mul_nonneg (hx r).le (exp_pos _).le) (edgeTime_pos h hG _ _).le) fun g => by
        have hE := edgeTime_pos h hG g 0
        rw [sum_congr rfl fun r hr => by rw [(mem_filter.1 hr).2], ← sum_div]
        exact div_self hE.ne')
  have hθ : 0 < log q := hs.trans_le hqs
  -- for every shape
  have all : ∀ b, 0 < b → profile S G q b ≤ tailF S G ((b - 1) * log q) + |b - 1| * K := fun b hb => by
    have h5 := profile_le_tailF h hG hx hq hb
    have h6 := hK q hq hqs 1 (by norm_num) (fun r => S.x r * exp ((b - 1) * log q * S.d r) / edgeTime S G (G r) ((b - 1) * log q))
      (fun r => div_nonneg (mul_nonneg (hx r).le (exp_pos _).le) (edgeTime_pos h hG _ _).le) fun g => by
        have hE := edgeTime_pos h hG g ((b - 1) * log q)
        rw [sum_congr rfl fun r hr => by rw [(mem_filter.1 hr).2], ← sum_div]
        exact div_self hE.ne'
    refine h5.trans (add_le_add_right ((le_abs_self _).trans ?_) _)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left h6 (abs_nonneg _)
  have at1 : profile S G q 1 = tailF S G 0 := by
    rw [profile, tailF]
    refine sum_congr rfl fun g _ => ?_
    simp [groupTerm, groupJ, edgeTime, Rows.J, Rows.u]
  have hKs : 0 ≤ K / s := by positivity
  -- at the shapes 1/2 and 3/2 the value is below that at 1
  have hi : profile S G q (3 / 2) < profile S G q 1 := by
    have h5 := all (3 / 2) (by norm_num)
    have h6 := tailF_le_tangent h hG (s / 2) ((3 / 2 - 1) * log q)
    have h7 : tailF' S G (s / 2) * ((3 / 2 - 1) * log q - s / 2) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
    rw [show |(3 / 2 : ℝ) - 1| = 1 / 2 by norm_num] at h5
    rw [at1]; linarith
  have lo : profile S G q (1 / 2) < profile S G q 1 := by
    have h5 := all (1 / 2) (by norm_num)
    have h6 := tailF_le_tangent h hG (-(s / 2)) ((1 / 2 - 1) * log q)
    have h7 : tailF' S G (-(s / 2)) * ((1 / 2 - 1) * log q - -(s / 2)) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)
    rw [show |(1 / 2 : ℝ) - 1| = 1 / 2 by norm_num] at h5
    rw [at1]; linarith
  have conc := (profile_strictConcave h hG hq.le).concaveOn
  have hV0 : tailF S G 0 ≤ V := by simpa using hV 0
  by_cases h5 : |b - 1| ≤ 1 / 2
  · refine (all b hb).trans ((add_le_add_right ?_ _).trans (hV ((b - 1) * log q)))
    rw [abs_mul, abs_of_pos hθ, le_div_iff₀ hs]
    have := mul_le_mul_of_nonneg_left hqs (mul_nonneg (abs_nonneg (b - 1)) hK0)
    linarith
  · -- beyond them, by concavity
    refine le_trans ?_ (at1.le.trans hV0)
    rw [abs_le, not_and_or] at h5
    rcases h5 with h5 | h5
    · have := conc.min_le_of_mem_Icc (x := b) (y := 1) (z := 1 / 2) hb (Set.mem_Ioi.2 one_pos) ⟨by linarith, by norm_num⟩
      by_contra h6
      rw [min_eq_right (not_le.1 h6).le] at this
      linarith
    · have := conc.min_le_of_mem_Icc (x := 1) (y := b) (z := 3 / 2) (Set.mem_Ioi.2 one_pos) hb ⟨by norm_num, by linarith⟩
      by_contra h6
      rw [min_eq_left (not_le.1 h6).le] at this
      linarith

/-- **Theorem 9** of repair.rst, "bounds on `λ`": a first row has `λ = log x` at its end and the mean `log x - 1 / b`, ... -/
theorem lam_first (h : S.Legal) {r : ι} (h0 : S.d r = 0) (hx : 0 < S.x r) (q : ℝ) {b : ℝ} (hb : 0 < b) :
    lam S r q (S.u r q) = log (S.x r) ∧ meanLam S r q b = log (S.x r) - 1 / b := by
  have hu : S.u r q = S.x r := by rw [Rows.u, (h.start r h0).2, zero_add]
  have e : ∀ t, lam S r q t = log t := fun t => by rw [lam, h0]; simp
  refine ⟨by rw [e, hu], ?_⟩
  have hm : mass 0 (S.x r) b = S.x r ^ b / b := by
    rw [mass, integral_rpow (Or.inl (by linarith)), sub_add_cancel, zero_rpow hb.ne', sub_zero]
  -- `t ^ b (log t - 1 / b) / b` is continuous from 0 and has the slope `log t t ^ (b - 1)`
  have key : ∫ t in (0 : ℝ)..S.x r, log t * t ^ (b - 1) = S.x r ^ b * (log (S.x r) - 1 / b) / b := by
    have there : IntervalIntegrable (fun t => log t * t ^ (b - 1)) MeasureTheory.volume 0 (S.x r) := by
      have f1 := (Falls.of_log 1 le_rfl hx.le one_pos).there b hb
      refine f1.neg.congr fun t _ => ?_
      show -(log (1 / t) * t ^ (b - 1)) = _
      rw [one_div, log_inv]; ring
    have cont : ContinuousOn (fun t => t ^ b * (log t - 1 / b) / b) (Set.Icc 0 (S.x r)) := by
      intro t ht
      rcases ht.1.eq_or_lt with rfl | ht0
      · have h1 : Tendsto (fun t : ℝ => log t * t ^ b) (𝓝[>] 0) (𝓝 0) := tendsto_log_mul_rpow_nhdsGT_zero hb
        have h2 : Tendsto (fun t : ℝ => t ^ b) (𝓝[>] 0) (𝓝 0) := by
          have := (continuousAt_rpow_const 0 b (Or.inr hb.le)).tendsto
          rw [zero_rpow hb.ne'] at this
          exact this.mono_left nhdsWithin_le_nhds
        have h3 : Tendsto (fun t : ℝ => t ^ b * (log t - 1 / b) / b) (𝓝[>] 0) (𝓝 0) := by
          have := (h1.sub (h2.mul_const (1 / b))).div_const b
          simp only [zero_mul, sub_zero, zero_div] at this
          exact this.congr fun t => by ring
        have h4 : ContinuousWithinAt (fun t : ℝ => t ^ b * (log t - 1 / b) / b) (Set.Ioi 0) 0 := by
          rw [ContinuousWithinAt, zero_rpow hb.ne', zero_mul, zero_div]; exact h3
        exact (continuousWithinAt_Ioi_iff_Ici.1 h4).mono Set.Icc_subset_Ici_self
      · exact ((((continuousAt_id.rpow_const (Or.inl ht0.ne')).mul ((continuousAt_log ht0.ne').sub continuousAt_const)).div_const b)).continuousWithinAt
    have := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hx.le cont (f' := fun t => log t * t ^ (b - 1)) (fun t ht => by
      have ht0 : 0 < t := ht.1
      have d := (((hasDerivAt_rpow_const (p := b) (Or.inl ht0.ne')).mul ((hasDerivAt_log ht0.ne').sub_const (1 / b))).div_const b)
      refine d.congr_deriv ?_
      have e2 : t ^ b = t ^ (b - 1) * t := by rw [← rpow_add_one ht0.ne']; congr 1; ring
      rw [e2]; field_simp; ring) there
    rw [this, zero_rpow hb.ne']; ring
  rw [meanLam, hu, (h.start r h0).2]
  simp only [mean, e]
  rw [hm, key]
  have := rpow_pos_of_pos hx b
  field_simp

omit [Fintype ι] in
/-- **Theorem 9** of repair.rst, "bounds on `λ`": ... and in another row every `λ` is between `log a` and `log (u / q ^ d)`, which falls as `q`
grows. -/
theorem lam_later (h : S.Legal) {r : ι} (hd : 0 < S.d r) {q : ℝ} (hq : 0 < q) {t : ℝ} (ht : t ∈ Set.Icc (S.v r q) (S.u r q)) :
    log (S.a r) ≤ lam S r q t ∧ lam S r q t ≤ log (S.u r q / q ^ S.d r) := by
  have A := (h.later r hd).1
  have hv := A.pos hd hq
  have ht0 := hv.trans_le ht.1
  have hp : 0 < q ^ S.d r := by positivity
  have h1 := log_le_log (mul_pos A.lead hp) ((A.lead_le hd hq.le).trans ht.1)
  rw [log_mul A.lead.ne' hp.ne', log_pow] at h1
  rw [log_div (ht0.trans_le ht.2).ne' hp.ne', log_pow, lam]
  exact ⟨by linarith, by linarith [log_le_log ht0 ht.2]⟩

omit [Fintype ι] in
/-- The end of a later row over its power of `q` falls, and what it is above `a` falls at least as `1 / q`. -/
lemma excess_falls (h : S.Legal) {r : ι} (hd : 0 < S.d r) {q₁ q₂ : ℝ} (hq : 0 < q₁) (h12 : q₁ ≤ q₂) :
    0 ≤ S.u r q₂ / (S.a r * q₂ ^ S.d r) - 1 ∧
      S.u r q₂ / (S.a r * q₂ ^ S.d r) - 1 ≤ q₁ / q₂ * (S.u r q₁ / (S.a r * q₁ ^ S.d r) - 1) := by
  have A := (h.later r hd).1
  have hq2 : 0 < q₂ := hq.trans_le h12
  have p2 : 0 < S.a r * q₂ ^ S.d r := mul_pos A.lead (by positivity)
  have p1 : 0 < S.a r * q₁ ^ S.d r := mul_pos A.lead (by positivity)
  refine ⟨?_, ?_⟩
  · rw [sub_nonneg, le_div_iff₀ p2, one_mul]
    exact (A.lead_le hd hq2.le).trans (h.v_le_u r q₂)
  · -- `u - a q ^ d = ∑_{j < d} c_j q ^ j + x`, each term over `q ^ d` falls as `1 / q` or faster
    obtain ⟨⟨c, c0, e0, e⟩, -⟩ := A
    set d := S.d r
    have split : ∀ q, S.u r q = (∑ j ∈ Ico 1 d, c j * q ^ j + S.x r) + S.a r * q ^ d := fun q => by
      rw [Rows.u, e, ← e0, show Icc 1 d = Ico 1 (d + 1) from rfl, sum_Ico_succ_top hd]; ring
    have low : ∀ q, 0 < q → S.u r q / (S.a r * q ^ d) - 1 = (∑ j ∈ Ico 1 d, c j * q ^ j + S.x r) / (S.a r * q ^ d) := fun q hq => by
      have hl : 0 < S.a r := by rw [← e0]; exact lt_of_le_of_ne (c0 d) fun e => by simp [e0 ▸ e.symm] at p1
      rw [split]; have : (0 : ℝ) < q ^ d := by positivity
      field_simp; ring
    rw [low q₁ hq, low q₂ hq2, div_mul_div_comm, div_le_div_iff₀ p2 (mul_pos hq2 p1)]
    have term : ∀ j, j + 1 ≤ d → q₂ ^ j * (q₂ * q₁ ^ d) ≤ q₁ * q₁ ^ j * q₂ ^ d := fun j hj => by
      obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hj
      rw [hk]
      have : q₁ ^ k ≤ q₂ ^ k := pow_le_pow_left₀ hq.le h12 k
      calc q₂ ^ j * (q₂ * q₁ ^ (j + 1 + k)) = q₂ ^ (j + 1) * q₁ ^ (j + 1) * q₁ ^ k := by ring
        _ ≤ q₂ ^ (j + 1) * q₁ ^ (j + 1) * q₂ ^ k := mul_le_mul_of_nonneg_left this (by positivity)
        _ = _ := by ring
    have ha : 0 < S.a r := by
      rcases (c0 d).eq_or_lt with h0 | h0
      · rw [← e0, ← h0, zero_mul] at p1; exact absurd p1 (lt_irrefl 0)
      · rwa [e0] at h0
    have hsum : (∑ j ∈ Ico 1 d, c j * q₂ ^ j + S.x r) * (q₂ * q₁ ^ d) ≤ q₁ * (∑ j ∈ Ico 1 d, c j * q₁ ^ j + S.x r) * q₂ ^ d := by
      have t0 := term 0 (by omega)
      rw [pow_zero, one_mul, pow_zero, mul_one] at t0
      have t1 : S.x r * (q₂ * q₁ ^ d) ≤ S.x r * (q₁ * q₂ ^ d) := mul_le_mul_of_nonneg_left t0 (h.x_nonneg r)
      have t2 : (∑ j ∈ Ico 1 d, c j * q₂ ^ j) * (q₂ * q₁ ^ d) ≤ (∑ j ∈ Ico 1 d, c j * q₁ ^ j) * (q₁ * q₂ ^ d) := by
        rw [sum_mul, sum_mul]
        refine sum_le_sum fun j hj => ?_
        have := mul_le_mul_of_nonneg_left (term j (by have := (mem_Ico.1 hj).2; omega)) (c0 j)
        linarith
      linarith
    have := mul_le_mul_of_nonneg_left hsum ha.le
    linarith

/-! ## Theorem 15 -/

/-- `Σ q v' x / J` of the page: the mean of `q v' / t` at the shape 2. -/
lemma growth_two (h : S.Legal) (hG : GoodGroups S G) {q : ℝ} (hq : 0 < q) : q * growth S G q 2 =
    ∑ g, (∑ r ∈ groupFails S G g, q * deriv (S.v r) q / S.u r q -
      #(groupFails S G g) * ((∑ r with G r = g, q * deriv (S.v r) q * S.x r) / groupJ S G g q 2)) := by
  rw [growth, mul_sum]
  refine sum_congr rfl fun g _ => ?_
  rw [mul_sub, mul_sum, meanGrowth]
  congr 1
  · exact sum_congr rfl fun r _ => by ring
  · have e : ∀ r, deriv (S.v r) q * ∫ t in S.v r q..S.u r q, 1 / t * t ^ ((2 : ℝ) - 1) = deriv (S.v r) q * S.x r := fun r => by
      rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
      · rw [deriv_v_first h h0, zero_mul, zero_mul]
      · have hv := (h.later r h0).1.pos h0 hq
        have : ∫ t in S.v r q..S.u r q, 1 / t * t ^ ((2 : ℝ) - 1) = ∫ t in S.v r q..S.u r q, (1 : ℝ) := by
          refine intervalIntegral.integral_congr fun t ht => ?_
          rw [Set.uIcc_of_le (h.v_le_u r q)] at ht
          have ht0 : 0 < t := hv.trans_le ht.1
          show 1 / t * t ^ ((2 : ℝ) - 1) = 1
          rw [show (2 : ℝ) - 1 = 1 by norm_num, rpow_one]; field_simp
        rw [this, intervalIntegral.integral_const, smul_eq_mul, mul_one, Rows.u]; ring
    rw [sum_congr rfl fun r _ => e r, mul_left_comm, ← mul_div_assoc, mul_sum]
    congr 2
    exact sum_congr rfl fun r _ => by ring

omit [Fintype ι] in
/-- `d a q ^ d ≤ q v' ≤ d v`, as the page has it. -/
lemma growth_range (h : S.Legal) {r : ι} (hd : 0 < S.d r) {q : ℝ} (hq : 0 < q) :
    S.d r * (S.a r * q ^ S.d r) ≤ q * deriv (S.v r) q ∧ q * deriv (S.v r) q ≤ S.d r * S.v r q := by
  obtain ⟨⟨c, c0, e0, e⟩, -⟩ := (h.later r hd).1
  have d1 : deriv (S.v r) q = ∑ j ∈ Icc 1 (S.d r), c j * (j * q ^ (j - 1)) := by
    refine HasDerivAt.deriv ?_
    rw [funext e]
    exact HasDerivAt.fun_sum fun j _ => (hasDerivAt_pow j q).const_mul (c j)
  have e2 : q * deriv (S.v r) q = ∑ j ∈ Icc 1 (S.d r), j * (c j * q ^ j) := by
    rw [d1, mul_sum]
    refine sum_congr rfl fun j hj => ?_
    obtain ⟨k, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by have := (mem_Icc.1 hj).1; omega⟩
    rw [Nat.add_sub_cancel, pow_succ]; ring
  rw [e2, e, ← e0]
  refine ⟨single_le_sum (f := fun j : ℕ => (j : ℝ) * (c j * q ^ j)) (fun j _ => mul_nonneg (Nat.cast_nonneg j)
    (mul_nonneg (c0 j) (by positivity))) (mem_Icc.2 ⟨hd, le_rfl⟩), ?_⟩
  rw [mul_sum]
  exact sum_le_sum fun j hj => mul_le_mul_of_nonneg_right (by exact_mod_cast (mem_Icc.1 hj).2) (mul_nonneg (c0 j) (by positivity))

/-- A row's weight at the shape 2, `J = x (v + x / 2)`. -/
lemma J_two (r : ι) (q : ℝ) : S.J r q 2 = S.x r * (S.v r q + S.x r / 2) := by
  rw [Rows.J, Rows.u, rpow_two, rpow_two]; ring

/-- The weights that the page allows a row at `Q`: between `x a Q ^ d` and `e ^ Γ_r` times that, `e ^ Γ_r = u / (a Q ^ d)`; for a first row
`x ^ 2 / 2`. -/
def Allowed (S : Rows ι p) (Q : ℝ) (r : ι) (w : ℝ) : Prop :=
  if S.d r = 0 then w = S.x r ^ 2 / 2 else S.x r * (S.a r * Q ^ S.d r) ≤ w ∧ w ≤ S.x r * S.u r Q

/-- **Theorem 15** of repair.rst (the tail of a Rayleigh life), in groups, with tied failures too. `Γ g` is no less than the log of
`u / (a Q ^ d)` in the group's later rows with a gap above 0 (and than 0), and `D g` no more than the mean of `d` with any weights that are
allowed at `Q`. If `∑_F d - ∑ N e ^ (-Γ) D < 0`, then `p`, here `P(q, 2)`, falls for all `q ≥ Q`. -/
theorem repair_tail_rayleigh (h : S.Legal) (hG : GoodGroups S G) {Q : ℝ} (hQ : 0 < Q) {Γ D : γ → ℝ} (hΓ0 : ∀ g, 0 ≤ Γ g)
    (hΓ : ∀ r, 0 < S.d r → 0 < S.x r → log (S.u r Q / (S.a r * Q ^ S.d r)) ≤ Γ (G r)) (hD0 : ∀ g, 0 ≤ D g)
    (hD : ∀ g, ∀ w : ι → ℝ, (∀ r, Allowed S Q r (w r)) → D g * ∑ r with G r = g, w r ≤ ∑ r with G r = g, w r * S.d r)
    (hneg : ∑ g, (∑ r ∈ groupFails S G g, (S.d r : ℝ) - #(groupFails S G g) * (exp (-Γ g) * D g)) < 0) :
    StrictAntiOn (fun q => profile S G q 2) (Set.Ici Q) := by
  have hu : ∀ q, 0 < q → ∀ r, 0 < S.u r q := fun q hq r => by
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · have := h.first_pos r
      rw [(h.start r e).1] at this
      exact h.u_pos this hq.le
    · exact lt_of_lt_of_le ((h.later r e).1.pos e hq) (h.v_le_u r q)
  have slope : ∀ q, 0 < q → HasDerivAt (fun q => profile S G q 2) ((2 - 1) * growth S G q 2) q := fun q hq =>
    profile_slope_repair h hG hq (by norm_num) fun r _ => hu q hq r
  refine strictAntiOn_of_deriv_neg (convex_Ici Q) (fun q hq => (slope q (hQ.trans_le hq)).continuousAt.continuousWithinAt) fun q hq => ?_
  rw [interior_Ici] at hq
  have hQq : Q ≤ q := le_of_lt hq
  have hq0 : 0 < q := hQ.trans hq
  rw [(slope q hq0).deriv]
  suffices H : q * growth S G q 2 < 0 by
    have := (mul_neg_iff.1 H).resolve_right fun h => absurd hq0 (not_lt.2 h.1.le)
    linarith [this.2]
  rw [growth_two h hG hq0]
  refine lt_of_le_of_lt (sum_le_sum fun g _ => ?_) hneg
  have hJ := hG.groupJ_pos h g hq0.le (show (0 : ℝ) < 2 by norm_num)
  refine sub_le_sub (sum_le_sum fun r _ => ?_) (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  · -- `q v' / u ≤ d`
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · rw [deriv_v_first h e, e]; simp
    · rw [div_le_iff₀ (hu q hq0 r)]
      exact (growth_range h e hq0).2.trans (mul_le_mul_of_nonneg_left (h.v_le_u r q) (Nat.cast_nonneg _))
  · rw [le_div_iff₀ hJ]
    -- the weights at `q`, over `(q / Q) ^ d`, are allowed at `Q`
    set ρ := q / Q
    have hρ : 1 ≤ ρ := (one_le_div hQ).2 hQq
    have hρ0 : 0 < ρ := by linarith
    set w : ι → ℝ := fun r => S.J r q 2 / ρ ^ S.d r
    have eJ : ∀ r, S.J r q 2 = w r * ρ ^ S.d r := fun r => by simp only [w]; field_simp
    have allowed : ∀ r, Allowed S Q r (w r) := fun r => by
      unfold Allowed
      split_ifs with e
      · simp only [w, J_two, (h.start r e).2, e, pow_zero]; ring
      · have e' := Nat.pos_of_ne_zero e
        have A := (h.later r e').1
        have hp : 0 < ρ ^ S.d r := by positivity
        have hQd : 0 < Q ^ S.d r := by positivity
        have eq1 : q ^ S.d r = Q ^ S.d r * ρ ^ S.d r := by rw [← mul_pow]; congr 1; simp only [ρ]; field_simp
        have h1 := A.lead_le e' hq0.le
        have hx := h.x_nonneg r
        have h2 := (excess_falls h e' hQ hQq).2
        have h3 := (excess_falls h e' hQ (le_refl Q)).1
        have h4 : Q / q ≤ 1 := (div_le_one hq0).2 hQq
        have h5 : S.u r q / (S.a r * q ^ S.d r) ≤ S.u r Q / (S.a r * Q ^ S.d r) := by
          have := mul_le_mul_of_nonneg_right h4 h3
          linarith
        rw [div_le_div_iff₀ (mul_pos A.lead (by positivity)) (mul_pos A.lead hQd)] at h5
        have h6 : S.u r q ≤ S.u r Q * ρ ^ S.d r := by
          rw [eq1] at h5
          have : 0 < S.a r * Q ^ S.d r := mul_pos A.lead hQd
          refine le_of_mul_le_mul_right ?_ this
          linarith
        have h7 : S.u r q = S.v r q + S.x r := rfl
        rw [eq1] at h1
        simp only [w, J_two]
        constructor
        · rw [le_div_iff₀ hp]
          have := mul_le_mul_of_nonneg_left (show S.a r * (Q ^ S.d r * ρ ^ S.d r) ≤ S.v r q + S.x r / 2 by linarith) hx
          linarith
        · rw [div_le_iff₀ hp]
          have := mul_le_mul_of_nonneg_left (show S.v r q + S.x r / 2 ≤ S.u r Q * ρ ^ S.d r by linarith) hx
          linarith
    have h1 := hD g w allowed
    -- a factor that rises with `d` raises the mean of `d`
    have h2 : D g * groupJ S G g q 2 ≤ ∑ r with G r = g, S.J r q 2 * S.d r := by
      have each : ∀ r, ρ ^ (D g) * (w r * S.d r - D g * w r) ≤ S.J r q 2 * S.d r - D g * S.J r q 2 := fun r => by
        have hw : 0 ≤ w r := div_nonneg (h.J_nonneg r hq0.le (by norm_num)) (by positivity)
        rw [eJ r, ← rpow_natCast]
        have : ρ ^ (D g) * ((S.d r : ℝ) - D g) ≤ ρ ^ (S.d r : ℝ) * ((S.d r : ℝ) - D g) := by
          rcases le_total (D g) (S.d r : ℝ) with h3 | h3
          · exact mul_le_mul_of_nonneg_right (rpow_le_rpow_of_exponent_le hρ h3) (sub_nonneg.2 h3)
          · exact mul_le_mul_of_nonpos_right (rpow_le_rpow_of_exponent_le hρ h3) (sub_nonpos.2 h3)
        have := mul_le_mul_of_nonneg_left this hw
        linarith
      have h3 : 0 ≤ ∑ r with G r = g, ρ ^ (D g) * (w r * S.d r - D g * w r) := by
        rw [← mul_sum, sum_sub_distrib, ← mul_sum]
        exact mul_nonneg (rpow_nonneg hρ0.le _) (by linarith)
      have h4 := h3.trans (sum_le_sum fun r _ => each r)
      rw [sum_sub_distrib, ← mul_sum] at h4
      rw [groupJ]; linarith
    -- `q v' x ≥ e ^ (-Γ) d J`
    have h3 : ∀ r ∈ ({r | G r = g} : Finset ι), exp (-Γ g) * (S.J r q 2 * S.d r) ≤ q * deriv (S.v r) q * S.x r := fun r hr => by
      rcases Nat.eq_zero_or_pos (S.d r) with e | e
      · rw [deriv_v_first h e, e]; simp
      · rcases (h.x_nonneg r).eq_or_lt with hx | hx
        · rw [J_two, ← hx]; simp
        · have A := (h.later r e).1
          have hp : 0 < S.a r * q ^ S.d r := mul_pos A.lead (by positivity)
          have hpQ : 0 < S.a r * Q ^ S.d r := mul_pos A.lead (by positivity)
          have h4 := hΓ r e hx
          rw [(mem_filter.1 hr).2, log_le_iff_le_exp (div_pos (hu Q hQ r) hpQ)] at h4
          have h5 : S.u r q / (S.a r * q ^ S.d r) ≤ exp (Γ g) := by
            have h2 := (excess_falls h e hQ hQq).2
            have h3 := (excess_falls h e hQ (le_refl Q)).1
            have := mul_le_mul_of_nonneg_right ((div_le_one hq0).2 hQq) h3
            linarith
          rw [div_le_iff₀ hp] at h5
          have h6 : exp (-Γ g) * S.u r q ≤ S.a r * q ^ S.d r := by
            have := mul_le_mul_of_nonneg_left h5 (exp_pos (-Γ g)).le
            rwa [← mul_assoc, ← exp_add, neg_add_cancel, exp_zero, one_mul] at this
          have h7 := (growth_range h e hq0).1
          have h8 : S.J r q 2 ≤ S.x r * S.u r q := by
            rw [J_two, Rows.u]; exact mul_le_mul_of_nonneg_left (by linarith) hx.le
          calc exp (-Γ g) * (S.J r q 2 * S.d r) ≤ exp (-Γ g) * (S.x r * S.u r q * S.d r) :=
                mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h8 (Nat.cast_nonneg _)) (exp_pos _).le
            _ = S.d r * (exp (-Γ g) * S.u r q) * S.x r := by ring
            _ ≤ S.d r * (S.a r * q ^ S.d r) * S.x r :=
                mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h6 (Nat.cast_nonneg _)) hx.le
            _ ≤ _ := mul_le_mul_of_nonneg_right h7 hx.le
    calc exp (-Γ g) * D g * groupJ S G g q 2 = exp (-Γ g) * (D g * groupJ S G g q 2) := by ring
      _ ≤ exp (-Γ g) * ∑ r with G r = g, S.J r q 2 * S.d r := mul_le_mul_of_nonneg_left h2 (exp_pos _).le
      _ = ∑ r with G r = g, exp (-Γ g) * (S.J r q 2 * S.d r) := mul_sum _ _ _
      _ ≤ _ := sum_le_sum h3

#print axioms edge_le_tailF
#print axioms profile_le_tailF
#print axioms repair_tail_ceiling
#print axioms lam_first
#print axioms lam_later
#print axioms repair_tail_rayleigh

end Surpyval.RepairTail
