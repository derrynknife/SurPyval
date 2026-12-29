import Mathlib

/-!
# A climb with halved steps

For Theorem 2 (ii) of `docs/proofs/gamma_direct.rst`, of any function `F` on a finite-dimensional space with the slope `g` and second slopes `-H`. At `z` the direction is `h = D(z) g(z)`, where `D(z)` is symmetric enough to have `⟨D v, v⟩ ≥ c |v|²` and
`|D v| ≤ C |v|` on every bounded set (`Climb.Fair`); the length is `t₀(z)`, halved until `F` has gained `t ⟨g, h⟩ / 10` (`Climb.step`).

* `climb_arrives`: if the points as high as the start are a bounded closed set, and one point alone has no slope, the steps go there.
* `climb_squares`: if `D = H⁻¹` and `t₀ = 1` near a strict peak, near it the whole step is taken, and each distance is at most a constant times the square of the one before.
-/

open Set Filter Topology

namespace Surpyval.GammaDirectClimb

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- The function, its slope, minus its second slopes, the matrix of the direction and the first length. -/
structure Climb (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  F : E → ℝ
  g : E → E
  H : E → E →L[ℝ] E
  D : E → E →L[ℝ] E
  t₀ : E → ℝ

/-- The direction. -/
def Climb.dir (c : Climb E) (z : E) : E := c.D z (c.g z)

/-- `λ² = ⟨g, h⟩`. -/
noncomputable def Climb.dec (c : Climb E) (z : E) : ℝ := ⟪c.g z, c.dir z⟫

/-- The step of the length `t` gains enough. -/
def Climb.Enough (c : Climb E) (z : E) (t : ℝ) : Prop := c.F z + t * c.dec z / 10 ≤ c.F (z + t • c.dir z)

open Classical in
/-- How often the length is halved. -/
noncomputable def Climb.halvings (c : Climb E) (z : E) : ℕ := if h : ∃ i : ℕ, c.Enough z (c.t₀ z / 2 ^ i) then Nat.find h else 0

/-- The length that is taken. -/
noncomputable def Climb.len (c : Climb E) (z : E) : ℝ := c.t₀ z / 2 ^ c.halvings z

/-- One step. -/
noncomputable def Climb.step (c : Climb E) (z : E) : E := z + c.len z • c.dir z

/-- The slopes are what they are called, and they depend on the place without a jump. -/
structure Climb.Smooth (c : Climb E) : Prop where
  slope : ∀ z v (t : ℝ), HasDerivAt (fun t : ℝ => c.F (z + t • v)) ⟪c.g (z + t • v), v⟫ t
  bend : ∀ z v w (t : ℝ), HasDerivAt (fun t : ℝ => ⟪c.g (z + t • v), w⟫) (-⟪c.H (z + t • v) v, w⟫) t
  contF : Continuous c.F
  contg : Continuous c.g
  contH : Continuous c.H

/-- On every bounded set the matrix of the direction is between two numbers above 0; the first length is at most 1 and moves by at most `r`, and is less than 1 only where a whole step would move by more than some number. -/
structure Climb.Fair (c : Climb E) (r s : ℝ) : Prop where
  rpos : 0 < r
  spos : 0 < s
  low : ∀ R, ∃ a > 0, ∀ z, ‖z‖ ≤ R → ∀ v, a * ‖v‖ ^ 2 ≤ ⟪v, c.D z v⟫
  high : ∀ R, ∃ A, 0 < A ∧ ∀ z, ‖z‖ ≤ R → ∀ v, ‖c.D z v‖ ≤ A * ‖v‖
  tpos : ∀ z, 0 < c.t₀ z
  tone : ∀ z, c.t₀ z ≤ 1
  move : ∀ z, c.t₀ z * ‖c.dir z‖ ≤ r
  whole : ∀ z, c.t₀ z = 1 ∨ s ≤ c.t₀ z * ‖c.dir z‖

variable {c : Climb E}

open Classical in
/-- The length that is taken is enough, and twice it is not, unless it is the first. -/
lemma Climb.len_spec {z : E} (h0 : 0 < c.t₀ z) (ex : ∃ i : ℕ, c.Enough z (c.t₀ z / 2 ^ i)) : c.Enough z (c.len z) ∧ (c.len z = c.t₀ z ∨ (2 * c.len z ≤ c.t₀ z ∧ ¬c.Enough z (2 * c.len z))) := by
  have hhalf : c.halvings z = Nat.find ex := by unfold Climb.halvings; exact dite_eq_left ex
  refine ⟨by unfold Climb.len; rw [hhalf]; exact Nat.find_spec ex, ?_⟩
  unfold Climb.len
  rcases Nat.eq_zero_or_pos (c.halvings z) with e | e
  · left; rw [e, pow_zero, div_one]
  · right
    obtain ⟨i, hi⟩ := Nat.exists_eq_succ_of_ne_zero e.ne'
    have no : ¬c.Enough z (c.t₀ z / 2 ^ i) := Nat.find_min ex (by rw [← hhalf, hi]; exact Nat.lt_succ_self i)
    have q : 2 * (c.t₀ z / 2 ^ c.halvings z) = c.t₀ z / 2 ^ i := by rw [hi, Nat.succ_eq_add_one, pow_succ]; field_simp
    rw [q]; exact ⟨div_le_self h0.le (one_le_pow₀ one_le_two), no⟩

/-- If the first length is enough it is taken. -/
lemma Climb.len_whole {z : E} (h : c.Enough z (c.t₀ z)) : c.len z = c.t₀ z := by
  classical
  have ex : ∃ i : ℕ, c.Enough z (c.t₀ z / 2 ^ i) := ⟨0, by simpa using h⟩
  have : c.halvings z = 0 := by
    unfold Climb.halvings; rw [dite_eq_left ex]
    exact Nat.le_zero.1 (Nat.find_min' ex (by simpa using h))
  unfold Climb.len; rw [this, pow_zero, div_one]

/-- A lower bound along a segment, from a bound on the second slopes. -/
lemma Climb.Smooth.taylor (hs : c.Smooth) {z v : E} {M : ℝ} (hM : ∀ t ∈ Icc (0 : ℝ) 1, ⟪c.H (z + t • v) v, v⟫ ≤ M) : c.F z + ⟪c.g z, v⟫ - M / 2 ≤ c.F (z + v) := by
  -- the slope falls by at most `M t`
  have m1 : MonotoneOn (fun t : ℝ => ⟪c.g (z + t • v), v⟫ + M * t) (Icc 0 1) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) (f' := fun t => -⟪c.H (z + t • v) v, v⟫ + M) (fun t _ => ((hs.bend z v v t).continuousAt.add (by fun_prop)).continuousWithinAt) (fun t _ => ?_) fun t ht => ?_
    · exact (((hs.bend z v v t).add ((hasDerivAt_id t).const_mul M)).congr_deriv (by simp)).hasDerivWithinAt
    · linarith [hM t (interior_subset ht)]
  have m2 : MonotoneOn (fun t : ℝ => c.F (z + t • v) - ⟪c.g z, v⟫ * t + M * t ^ 2 / 2) (Icc 0 1) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) (f' := fun t => ⟪c.g (z + t • v), v⟫ - ⟪c.g z, v⟫ + M * t)
      (fun t _ => (((hs.slope z v t).continuousAt.sub (by fun_prop)).add (by fun_prop)).continuousWithinAt) (fun t _ => ?_) fun t ht => ?_
    · refine ((((hs.slope z v t).sub ((hasDerivAt_id t).const_mul ⟪c.g z, v⟫)).add (((hasDerivAt_pow 2 t).const_mul M).div_const 2)).congr_deriv ?_).hasDerivWithinAt
      simp; ring
    · have h1 := interior_subset ht
      have := m1 (left_mem_Icc.2 zero_le_one) h1 h1.1
      simp only [zero_smul, add_zero, mul_zero] at this; linarith
  have := m2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
  simp only [zero_smul, add_zero, one_smul, mul_zero, sub_zero] at this
  norm_num at this; linarith

section Arrives

variable [FiniteDimensional ℝ E]

/-- On a bounded set the second slopes are bounded. -/
lemma Climb.Smooth.bounded (hs : c.Smooth) (R : ℝ) : ∃ M, 0 ≤ M ∧ (∀ z, ‖z‖ ≤ R → ‖c.H z‖ ≤ M) ∧ ∀ z, ‖z‖ ≤ R → ‖c.g z‖ ≤ M := by
  obtain ⟨M1, h1⟩ := (isCompact_closedBall (0 : E) R).exists_bound_of_continuousOn hs.contH.continuousOn
  obtain ⟨M2, h2⟩ := (isCompact_closedBall (0 : E) R).exists_bound_of_continuousOn hs.contg.continuousOn
  exact ⟨max (max M1 M2) 0, le_max_right _ _, fun z hz => (h1 z (by simpa using hz)).trans ((le_max_left _ _).trans (le_max_left _ _)),
    fun z hz => (h2 z (by simpa using hz)).trans ((le_max_right _ _).trans (le_max_left _ _))⟩

/-- **On a bounded set every step gains at least a share of `|g|²`.** -/
lemma Climb.gains (hs : c.Smooth) {r s : ℝ} (hf : c.Fair r s) (R : ℝ) : ∃ b > 0, ∀ z, ‖z‖ ≤ R → c.F z + b * ‖c.g z‖ ^ 2 ≤ c.F (c.step z) := by
  obtain ⟨a, ha, low⟩ := hf.low R
  obtain ⟨A, hA, high⟩ := hf.high R
  obtain ⟨M, hM0, hH, hg⟩ := hs.bounded (R + r)
  -- lengths that are short enough
  set t₁ := a / (M * A ^ 2 + 1) with ht₁
  have hden : 0 < M * A ^ 2 + 1 := by positivity
  have ht₁0 : 0 < t₁ := by positivity
  set t₂ := s / (A * M + 1) with ht₂
  have ht₂0 : 0 < t₂ := div_pos hf.spos (by positivity)
  set τ := min (min 1 t₂) (t₁ / 2) with hτ
  have hτ0 : 0 < τ := lt_min (lt_min one_pos ht₂0) (by linarith)
  refine ⟨τ * a / 10, by positivity, fun z hz => ?_⟩
  have hr := hf.rpos
  have hzr : ‖z‖ ≤ R + r := by linarith
  have h0 : a * ‖c.g z‖ ^ 2 ≤ c.dec z := low z hz (c.g z)
  have hdir : ‖c.dir z‖ ≤ A * ‖c.g z‖ := high z hz (c.g z)
  have hdec0 : 0 ≤ c.dec z := le_trans (by positivity) h0
  -- every short length is enough
  have short : ∀ t, 0 < t → t ≤ c.t₀ z → t ≤ t₁ → c.Enough z t := fun t h1 h2 h3 => by
    have hmove : ‖t • c.dir z‖ ≤ r := by
      rw [norm_smul, Real.norm_of_nonneg h1.le]
      exact (mul_le_mul_of_nonneg_right h2 (norm_nonneg _)).trans (hf.move z)
    have tay := hs.taylor (z := z) (v := t • c.dir z) (M := M * (t * (A * ‖c.g z‖)) ^ 2) fun u hu => by
      have hn : ‖z + u • t • c.dir z‖ ≤ R + r := by
        refine (norm_add_le _ _).trans (add_le_add hz ?_)
        rw [norm_smul, Real.norm_of_nonneg hu.1]
        exact (mul_le_of_le_one_left (norm_nonneg _) hu.2).trans hmove
      have hv : ‖t • c.dir z‖ ≤ t * (A * ‖c.g z‖) := by rw [norm_smul, Real.norm_of_nonneg h1.le]; gcongr
      calc _ ≤ ‖c.H (z + u • t • c.dir z) (t • c.dir z)‖ * ‖t • c.dir z‖ := real_inner_le_norm _ _
        _ ≤ (M * ‖t • c.dir z‖) * ‖t • c.dir z‖ := by gcongr; exact (ContinuousLinearMap.le_opNorm _ _).trans (by gcongr; exact hH _ hn)
        _ = M * ‖t • c.dir z‖ ^ 2 := by ring
        _ ≤ _ := by gcongr
    rw [inner_smul_right] at tay
    unfold Climb.Enough
    refine le_trans ?_ tay
    have k1 : t * (M * A ^ 2) ≤ a := by
      have := mul_le_mul_of_nonneg_right h3 hden.le
      rw [ht₁, div_mul_cancel₀ _ hden.ne'] at this
      nlinarith
    have k2 : M * (t * (A * ‖c.g z‖)) ^ 2 / 2 ≤ t * (a * ‖c.g z‖ ^ 2) / 2 := by
      have := mul_le_mul_of_nonneg_right k1 (by positivity : 0 ≤ t * ‖c.g z‖ ^ 2)
      nlinarith
    have k3 := mul_le_mul_of_nonneg_left h0 h1.le
    have k4 : 0 ≤ t * c.dec z := by positivity
    show _ ≤ c.F z + t * c.dec z - _
    linarith
  have hT := hf.tpos z
  have ex : ∃ i : ℕ, c.Enough z (c.t₀ z / 2 ^ i) := by
    obtain ⟨i, hi⟩ := ((tendsto_const_nhds.div_atTop (tendsto_pow_atTop_atTop_of_one_lt (one_lt_two (α := ℝ)))).eventually (gt_mem_nhds ht₁0) : ∀ᶠ i : ℕ in atTop, c.t₀ z / 2 ^ i < t₁).exists
    exact ⟨i, short _ (by positivity) (div_le_self hT.le (one_le_pow₀ one_le_two)) hi.le⟩
  obtain ⟨good, last⟩ := c.len_spec hT ex
  -- it is not short
  have big : τ ≤ c.len z := by
    have t0big : min 1 t₂ ≤ c.t₀ z := by
      rcases hf.whole z with e | e
      · rw [e]; exact min_le_left _ _
      · refine (min_le_right _ _).trans ?_
        rw [ht₂, div_le_iff₀ (by positivity)]
        have : ‖c.dir z‖ ≤ A * M := hdir.trans (by gcongr; exact hg z hzr)
        calc s ≤ c.t₀ z * ‖c.dir z‖ := e
          _ ≤ c.t₀ z * (A * M + 1) := by gcongr; linarith
    have l0 : 0 < c.len z := by unfold Climb.len; positivity
    rcases last with e | e
    · rw [e]; exact (min_le_left _ _).trans t0big
    · have : t₁ < 2 * c.len z := by
        by_contra hc; push Not at hc
        exact e.2 (short _ (by linarith) e.1 hc)
      exact (min_le_right _ _).trans (by linarith)
  unfold Climb.Enough at good
  refine le_trans ?_ good
  have : τ * (a * ‖c.g z‖ ^ 2) ≤ c.len z * c.dec z := mul_le_mul big h0 (by positivity) (hτ0.le.trans big)
  linarith

/-- **The climb arrives.** The points that are at least as high as the start lie in a bounded set, and `z'` alone has no slope. -/
theorem climb_arrives (hs : c.Smooth) {r s : ℝ} (hf : c.Fair r s) (z₀ : E) {R : ℝ} (hK : ∀ z, c.F z₀ ≤ c.F z → ‖z‖ ≤ R) {z' : E} (one : ∀ z, c.g z = 0 → z = z') :
    Tendsto (fun n => c.step^[n] z₀) atTop (𝓝 z') := by
  obtain ⟨b, hb, gain⟩ := c.gains hs hf R
  set z : ℕ → E := fun n => c.step^[n] z₀ with hz
  have hstep : ∀ n, z (n + 1) = c.step (z n) := fun n => Function.iterate_succ_apply' _ _ _
  have up : ∀ n, c.F z₀ ≤ c.F (z n) := by
    intro n
    induction n with
    | zero => exact le_rfl
    | succ n ih => rw [hstep]; have := gain (z n) (hK _ ih); have : 0 ≤ b * ‖c.g (z n)‖ ^ 2 := by positivity
                   linarith
  have inK : ∀ n, ‖z n‖ ≤ R := fun n => hK _ (up n)
  -- the slopes go to 0
  obtain ⟨M, hM⟩ := (isCompact_closedBall (0 : E) R).exists_bound_of_continuousOn hs.contF.continuousOn
  have mono : Monotone fun n => c.F (z n) := monotone_nat_of_le_succ fun n => by
    rw [hstep]; have := gain (z n) (inK n); have : 0 ≤ b * ‖c.g (z n)‖ ^ 2 := by positivity
    linarith
  have hl := tendsto_atTop_ciSup mono ⟨M, by rintro _ ⟨n, rfl⟩; exact (le_abs_self _).trans (hM _ (by simpa using inK n))⟩
  have small : Tendsto (fun n => ‖c.g (z n)‖ ^ 2) atTop (𝓝 0) := by
    have d : Tendsto (fun n => (c.F (z (n + 1)) - c.F (z n)) / b) atTop (𝓝 0) := by simpa using ((hl.comp (tendsto_add_atTop_nat 1)).sub hl).div_const b
    refine squeeze_zero (fun n => by positivity) (fun n => ?_) d
    rw [le_div_iff₀ hb, hstep]; have := gain (z n) (inK n); linarith
  have small' : Tendsto (fun n => ‖c.g (z n)‖) atTop (𝓝 0) := by
    have := (Real.continuous_sqrt.tendsto 0).comp small
    simpa [Function.comp_def, Real.sqrt_sq] using this
  -- so every limit point has no slope
  refine (isCompact_closedBall (0 : E) R).tendsto_nhds_of_unique_mapClusterPt (Eventually.of_forall fun n => by simpa using inK n) fun y _ hy => one y ?_
  obtain ⟨ψ, hψ, lim⟩ := hy.tendsto_subseq
  have c1 : Tendsto (fun n => ‖c.g (z (ψ n))‖) atTop (𝓝 ‖c.g y‖) := (hs.contg.norm.tendsto y).comp lim
  exact norm_eq_zero.1 (tendsto_nhds_unique c1 (small'.comp hψ.tendsto_atTop))

end Arrives

/-! ## Near a strict peak -/

/-- What makes the last steps Newton's: near `z'` the direction is `H⁻¹ g`, the first length is 1, and the second slopes, those of a strict peak at `z'`, change by at most a number times the distance. -/
structure Climb.Newton (c : Climb E) (z' : E) : Prop where
  flat : c.g z' = 0
  strict : ∃ m > 0, ∀ v, m * ‖v‖ ^ 2 ≤ ⟪c.H z' v, v⟫
  inv : ∀ᶠ z in 𝓝 z', ∀ v, c.H z (c.D z v) = v
  one : ∀ᶠ z in 𝓝 z', c.t₀ z = 1
  lip : ∃ B, 0 ≤ B ∧ ∃ ρ > 0, ∀ z ∈ Metric.ball z' ρ, ∀ w ∈ Metric.ball z' ρ, ‖c.H z - c.H w‖ ≤ B * ‖z - w‖

/-- **Near a strict peak** the whole step is taken, and the distance to the peak after it is at most a number times the square of that before. -/
theorem climb_squares (hs : c.Smooth) {z' : E} (hn : c.Newton z') : ∃ C, 0 ≤ C ∧ ∀ᶠ z in 𝓝 z', c.len z = 1 ∧ c.step z = z + c.dir z ∧ ‖c.step z - z'‖ ≤ C * ‖z - z'‖ ^ 2 := by
  obtain ⟨m, hm, strict⟩ := hn.strict
  obtain ⟨B, hB, ρ, hρ, lip⟩ := hn.lip
  -- a ball in which the second slopes are at least half of those at the peak
  set r := min ρ (m / (2 * (B + 1))) with hr
  have hr0 : 0 < r := lt_min hρ (by positivity)
  have low : ∀ z ∈ Metric.ball z' r, ∀ v, m / 2 * ‖v‖ ^ 2 ≤ ⟪c.H z v, v⟫ := fun z hz v => by
    have hz1 : z ∈ Metric.ball z' ρ := Metric.ball_subset_ball (min_le_left _ _) hz
    have hd : ‖z - z'‖ < m / (2 * (B + 1)) := by rw [← dist_eq_norm]; exact (Metric.mem_ball.1 hz).trans_le (min_le_right _ _)
    have l := lip z hz1 z' (Metric.mem_ball_self hρ)
    have e : ⟪c.H z v, v⟫ = ⟪c.H z' v, v⟫ + ⟪(c.H z - c.H z') v, v⟫ := by rw [← inner_add_left]; congr 1; simp
    have b1 : |⟪(c.H z - c.H z') v, v⟫| ≤ B * ‖z - z'‖ * ‖v‖ * ‖v‖ := (abs_real_inner_le_norm _ _).trans (by gcongr; exact (ContinuousLinearMap.le_opNorm _ _).trans (by gcongr))
    have b2 : B * ‖z - z'‖ ≤ m / 2 := by
      rw [lt_div_iff₀ (by positivity)] at hd
      nlinarith [norm_nonneg (z - z')]
    have b3 := mul_le_mul_of_nonneg_right b2 (by positivity : 0 ≤ ‖v‖ ^ 2)
    have := (abs_le.1 b1).1
    rw [e]; linarith [strict v]
  -- so `H z x = y` bounds `x`
  have solve : ∀ z ∈ Metric.ball z' r, ∀ x, ‖x‖ ≤ 2 / m * ‖c.H z x‖ := fun z hz x => by
    have a := (low z hz x).trans (real_inner_le_norm _ _)
    by_cases h0 : ‖x‖ = 0
    · rw [h0]; positivity
    · have p : 0 < ‖x‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
      have : m / 2 * ‖x‖ ≤ ‖c.H z x‖ := by
        have : m / 2 * ‖x‖ * ‖x‖ ≤ ‖c.H z x‖ * ‖x‖ := by nlinarith
        exact le_of_mul_le_mul_right this p
      have e : 2 / m * ‖c.H z x‖ - ‖x‖ = 2 / m * (‖c.H z x‖ - m / 2 * ‖x‖) := by field_simp
      have : 0 ≤ 2 / m * (‖c.H z x‖ - m / 2 * ‖x‖) := mul_nonneg (by positivity) (by linarith)
      linarith
  refine ⟨2 / m * B, by positivity, ?_⟩
  -- near `z'` the direction is short
  have cg : Tendsto (fun z => 2 / m * ‖c.g z‖) (𝓝 z') (𝓝 0) := by
    have := (hs.contg.norm.tendsto z').const_mul (2 / m)
    rwa [hn.flat, norm_zero, mul_zero] at this
  set q := min (r / 2) (m / (5 * (B + 1))) with hq
  have hq0 : 0 < q := lt_min (by linarith) (by positivity)
  filter_upwards [hn.inv, hn.one, cg.eventually (gt_mem_nhds hq0), Metric.ball_mem_nhds z' (by linarith : 0 < r / 2)] with z inv one hg hz
  have hzr : z ∈ Metric.ball z' r := Metric.ball_subset_ball (by linarith) hz
  have hzd : ‖z - z'‖ < r / 2 := by rw [← dist_eq_norm]; exact hz
  have hH : c.H z (c.dir z) = c.g z := inv _
  have hd : ‖c.dir z‖ < q := by have := solve z hzr (c.dir z); rw [hH] at this; linarith
  have hd1 : ‖c.dir z‖ < r / 2 := hd.trans_le (min_le_left _ _)
  have hd2 : B * ‖c.dir z‖ ≤ m / 5 := by
    have := hd.trans_le (min_le_right (r / 2) (m / (5 * (B + 1))))
    rw [lt_div_iff₀ (by positivity)] at this
    nlinarith [norm_nonneg (c.dir z)]
  have hdec : c.dec z = ⟪c.H z (c.dir z), c.dir z⟫ := by unfold Climb.dec; rw [hH]
  have hdec2 := low z hzr (c.dir z)
  rw [← hdec] at hdec2
  -- the whole step is enough
  have whole : c.Enough z (c.t₀ z) := by
    rw [one]; unfold Climb.Enough; rw [one_smul, one_mul]
    have tay := hs.taylor (z := z) (v := c.dir z) (M := c.dec z + B * ‖c.dir z‖ * ‖c.dir z‖ ^ 2) fun t ht => by
      have mem : z + t • c.dir z ∈ Metric.ball z' ρ := by
        refine Metric.ball_subset_ball (min_le_left ρ (m / (2 * (B + 1)))) ?_
        rw [Metric.mem_ball, dist_eq_norm, add_sub_right_comm]
        refine (norm_add_le _ _).trans_lt ?_
        have : ‖t • c.dir z‖ ≤ ‖c.dir z‖ := by rw [norm_smul, Real.norm_of_nonneg ht.1]; exact mul_le_of_le_one_left (norm_nonneg _) ht.2
        linarith
      have l := lip _ mem z (Metric.ball_subset_ball (min_le_left _ _) hzr)
      rw [add_sub_cancel_left, norm_smul, Real.norm_of_nonneg ht.1] at l
      have e : ⟪c.H (z + t • c.dir z) (c.dir z), c.dir z⟫ = c.dec z + ⟪(c.H (z + t • c.dir z) - c.H z) (c.dir z), c.dir z⟫ := by rw [hdec, ← inner_add_left]; congr 1; simp
      rw [e]
      have b1 : ⟪(c.H (z + t • c.dir z) - c.H z) (c.dir z), c.dir z⟫ ≤ B * (t * ‖c.dir z‖) * ‖c.dir z‖ * ‖c.dir z‖ :=
        (real_inner_le_norm _ _).trans (by gcongr; exact (ContinuousLinearMap.le_opNorm _ _).trans (by gcongr))
      have b2 : B * (t * ‖c.dir z‖) * ‖c.dir z‖ * ‖c.dir z‖ ≤ B * ‖c.dir z‖ * ‖c.dir z‖ ^ 2 := by
        have := mul_le_of_le_one_left (by positivity : 0 ≤ B * ‖c.dir z‖ * ‖c.dir z‖ ^ 2) ht.2
        linarith
      linarith
    have b := mul_le_mul_of_nonneg_right hd2 (by positivity : 0 ≤ ‖c.dir z‖ ^ 2)
    have d : ⟪c.g z, c.dir z⟫ = c.dec z := rfl
    rw [d] at tay
    have : 0 ≤ m * ‖c.dir z‖ ^ 2 := by positivity
    linarith
  have len1 : c.len z = 1 := by rw [c.len_whole whole, one]
  have st : c.step z = z + c.dir z := by unfold Climb.step; rw [len1, one_smul]
  refine ⟨len1, st, ?_⟩
  -- the square
  set e := z - z' with he
  set y := c.H z e + c.g z with hy
  have hx : c.H z (c.step z - z') = y := by rw [st, add_sub_right_comm, map_add, hH]
  have key : ‖y‖ ≤ B * ‖e‖ ^ 2 := by
    obtain ⟨ξ, hξ, mv⟩ := exists_hasDerivAt_eq_slope (fun t : ℝ => ⟪c.g (z' + t • e), y⟫) (fun t => -⟪c.H (z' + t • e) e, y⟫) one_pos (fun t _ => (hs.bend z' e y t).continuousAt.continuousWithinAt) fun t _ => hs.bend z' e y t
    have z1 : z' + (1 : ℝ) • e = z := by rw [he, one_smul]; abel
    rw [z1, zero_smul, add_zero, hn.flat, inner_zero_left, sub_zero, sub_zero, div_one] at mv
    have mem : z' + ξ • e ∈ Metric.ball z' ρ := by
      refine Metric.ball_subset_ball (min_le_left ρ (m / (2 * (B + 1)))) ?_
      rw [Metric.mem_ball, dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_of_nonneg hξ.1.le]
      have := mul_le_of_le_one_left (norm_nonneg e) hξ.2.le
      linarith
    have l := lip z (Metric.ball_subset_ball (min_le_left _ _) hzr) _ mem
    have dz : ‖z - (z' + ξ • e)‖ ≤ ‖e‖ := by
      have : z - (z' + ξ • e) = (1 - ξ) • e := by rw [sub_smul, one_smul, he]; abel
      rw [this, norm_smul, Real.norm_of_nonneg (by linarith [hξ.2])]
      exact mul_le_of_le_one_left (norm_nonneg _) (by linarith [hξ.1])
    have sq : ‖y‖ ^ 2 = ⟪(c.H z - c.H (z' + ξ • e)) e, y⟫ := by
      rw [← real_inner_self_eq_norm_sq]
      nth_rewrite 1 [hy]
      have sp : (c.H z - c.H (z' + ξ • e)) e = c.H z e - c.H (z' + ξ • e) e := rfl
      rw [inner_add_left, ← mv, sp, inner_sub_left]; ring
    have b : ‖y‖ ^ 2 ≤ B * ‖e‖ ^ 2 * ‖y‖ := by
      rw [sq]
      refine (real_inner_le_norm _ _).trans ?_
      gcongr
      calc _ ≤ ‖c.H z - c.H (z' + ξ • e)‖ * ‖e‖ := ContinuousLinearMap.le_opNorm _ _
        _ ≤ B * ‖e‖ * ‖e‖ := by gcongr; exact l.trans (by gcongr)
        _ = B * ‖e‖ ^ 2 := by ring
    by_cases h0 : ‖y‖ = 0
    · rw [h0]; positivity
    · have p : 0 < ‖y‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
      rw [pow_two] at b; exact le_of_mul_le_mul_right b p
  have := solve z hzr (c.step z - z')
  rw [hx] at this
  calc _ ≤ 2 / m * ‖y‖ := this
    _ ≤ 2 / m * (B * ‖e‖ ^ 2) := by gcongr
    _ = _ := by ring

end Surpyval.GammaDirectClimb

#print axioms Surpyval.GammaDirectClimb.climb_arrives
#print axioms Surpyval.GammaDirectClimb.climb_squares
