import SurpyvalProofs.RingBounds

/-!
# `η` at a small complex place

The rest of **Lemma 3** of `docs/proofs/turning_count.rst` (`eta_small`): for `|w| ≤ 1`, `|η - 1|` and `|D ^ j η|`, `j = 1, …, 4`, are at most `|w| (1 / 2 + c_j |w|)`.
`D` is taken term by term in the series `η(w) = 1 - w / 2 + ∑ 2 w ^ 2 / (w ^ 2 + (2 π n) ^ 2)`, and the sums over `n` of the powers 2, 4 and 6 are those of the zeta function.
-/

open Set Filter Topology Complex
open scoped Real

namespace Surpyval.RingTurns

/-- `D ^ j` of `2 u / (1 + u)` for `u = w ^ 2 / a`. -/
noncomputable def poleD : ℕ → ℂ → ℂ
  | 0, u => 2 * u / (1 + u)
  | 1, u => 4 * u / (1 + u) ^ 2
  | 2, u => 8 * (u * (1 - u)) / (1 + u) ^ 3
  | 3, u => 16 * (u * (1 - 4 * u + u ^ 2)) / (1 + u) ^ 4
  | _, u => 32 * (u * (1 - 11 * u + 11 * u ^ 2 - u ^ 3)) / (1 + u) ^ 5

/-- What bounds it: `(A + B x + C x ^ 2) x`. -/
noncomputable def poleA : ℕ → ℝ | 0 => 2 | 1 => 4 | 2 => 8 | 3 => 16 | _ => 32
noncomputable def poleB : ℕ → ℝ | 0 => 2 | 1 => 8 | 2 => 32 | 3 => 128 | _ => 512
noncomputable def poleC : ℕ → ℝ | 0 => 2.06 | 1 => 12.5 | 2 => 76 | 3 => 465 | _ => 2830

lemma quot_moves {N : ℂ → ℂ} {N' u : ℂ} (m : ℕ) (hN : HasDerivAt N N' u) (h : 1 + u ≠ 0) : HasDerivAt (fun u => N u / (1 + u) ^ m) (N' / (1 + u) ^ m - m * N u / (1 + u) ^ (m + 1)) u := by
  have d := hN.div (((hasDerivAt_id u).const_add 1).pow m) (pow_ne_zero m h)
  refine d.congr_deriv ?_
  simp only [Pi.pow_apply, id]
  rcases m with _ | m
  · simp
  · rw [Nat.add_sub_cancel]; field_simp; ring

lemma poleD_moves {j : ℕ} (hj : j < 4) {u : ℂ} (h : 1 + u ≠ 0) : ∃ d, HasDerivAt (poleD j) d u ∧ 2 * u * d = poleD (j + 1) u := by
  have i := hasDerivAt_id u
  interval_cases j
  · refine ⟨_, (quot_moves 1 (i.const_mul 2) h).congr_of_eventuallyEq (Eventually.of_forall fun u => by simp only [poleD, pow_one, id]), ?_⟩
    simp only [poleD, id]; field_simp; push_cast; ring
  · refine ⟨_, quot_moves 2 (i.const_mul 4) h, ?_⟩
    simp only [poleD]; field_simp; push_cast; ring
  · refine ⟨_, quot_moves 3 ((i.mul (i.const_sub 1)).const_mul 8) h, ?_⟩
    simp only [poleD, id]; field_simp; push_cast; ring
  · refine ⟨_, quot_moves 4 ((i.mul (((i.const_mul 4).const_sub 1).add (i.pow 2))).const_mul 16) h, ?_⟩
    simp only [poleD, Pi.add_apply, Pi.pow_apply, id]; field_simp; push_cast; ring

/-- The bound, for `|u| ≤ 1 / 39`. -/
lemma poleD_bound {j : ℕ} (hj : j < 5) {u : ℂ} (hu : ‖u‖ ≤ 1 / 39) : ‖poleD j u‖ ≤ (poleA j + poleB j * ‖u‖ + poleC j * ‖u‖ ^ 2) * ‖u‖ := by
  have x0 := norm_nonneg u
  have low : 1 - ‖u‖ ≤ ‖1 + u‖ := by have := norm_sub_norm_le 1 (-u); rwa [norm_one, norm_neg, sub_neg_eq_add] at this
  have p : 0 < 1 - ‖u‖ := by linarith
  have key : ∀ (m : ℕ) (N : ℂ) (c a : ℝ), 0 ≤ a → ‖N‖ ≤ a * ‖u‖ → a ≤ c * (1 - ‖u‖) ^ m → ‖N / (1 + u) ^ m‖ ≤ c * ‖u‖ := fun m N c a a0 h1 h2 => by
    rw [norm_div, norm_pow]
    have q := pow_pos p m
    have q' := pow_le_pow_left₀ p.le low m
    rw [div_le_iff₀ (q.trans_le q')]
    have c0 : 0 ≤ c := by by_contra hc; nlinarith
    calc ‖N‖ ≤ a * ‖u‖ := h1
      _ ≤ c * (1 - ‖u‖) ^ m * ‖u‖ := mul_le_mul_of_nonneg_right h2 x0
      _ ≤ c * ‖1 + u‖ ^ m * ‖u‖ := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left q' c0) x0
      _ = _ := by ring
  have n2 : ‖(2:ℂ)‖ = 2 := Complex.norm_two
  have x2 := pow_nonneg x0 2
  have x3 := pow_nonneg x0 3
  have x4 := pow_nonneg x0 4
  have x5 := pow_nonneg x0 5
  have x6 := pow_nonneg x0 6
  have x7 := pow_nonneg x0 7
  have y : ∀ m : ℕ, ‖u‖ ^ (m + 1) ≤ ‖u‖ ^ m / 39 := fun m => by rw [pow_succ]; have := mul_le_mul_of_nonneg_left hu (pow_nonneg x0 m); linarith
  have y3 := y 2
  have y4 := y 3
  have y5 := y 4
  have y6 := y 5
  have y7 := y 6
  norm_num at y3 y4 y5 y6 y7
  generalize hx : ‖u‖ = x at *
  interval_cases j
  · have := key 1 (2 * u) (poleA 0 + poleB 0 * x + poleC 0 * x ^ 2) 2 (by norm_num) (by rw [norm_mul, n2, hx]) (by simp only [poleA, poleB, poleC]; ring_nf; nlinarith)
    rwa [pow_one] at this
  · exact key 2 (4 * u) (poleA 1 + poleB 1 * x + poleC 1 * x ^ 2) 4 (by norm_num) (by rw [norm_mul, hx]; norm_num) (by simp only [poleA, poleB, poleC]; ring_nf; nlinarith)
  · refine key 3 (8 * (u * (1 - u))) (poleA 2 + poleB 2 * x + poleC 2 * x ^ 2) (8 * (1 + x)) (by positivity) ?_ (by simp only [poleA, poleB, poleC]; ring_nf; nlinarith)
    have : ‖1 - u‖ ≤ 1 + x := (norm_sub_le _ _).trans (by rw [norm_one, hx])
    rw [norm_mul, norm_mul, hx]
    calc _ = 8 * (x * ‖1 - u‖) := by norm_num
      _ ≤ 8 * (x * (1 + x)) := by gcongr
      _ = _ := by ring
  · refine key 4 (16 * (u * (1 - 4 * u + u ^ 2))) (poleA 3 + poleB 3 * x + poleC 3 * x ^ 2) (16 * (1 + 4 * x + x ^ 2)) (by positivity) ?_ (by simp only [poleA, poleB, poleC]; ring_nf; nlinarith)
    have : ‖1 - 4 * u + u ^ 2‖ ≤ 1 + 4 * x + x ^ 2 := (norm_add_le _ _).trans (add_le_add ((norm_sub_le _ _).trans (by rw [norm_one, norm_mul, hx]; norm_num)) (by rw [norm_pow, hx]))
    rw [norm_mul, norm_mul, hx]
    calc _ = 16 * (x * ‖1 - 4 * u + u ^ 2‖) := by norm_num
      _ ≤ 16 * (x * (1 + 4 * x + x ^ 2)) := by gcongr
      _ = _ := by ring
  · refine key 5 (32 * (u * (1 - 11 * u + 11 * u ^ 2 - u ^ 3))) (poleA 4 + poleB 4 * x + poleC 4 * x ^ 2) (32 * (1 + 11 * x + 11 * x ^ 2 + x ^ 3)) (by positivity) ?_ (by simp only [poleA, poleB, poleC]; ring_nf; nlinarith)
    have : ‖1 - 11 * u + 11 * u ^ 2 - u ^ 3‖ ≤ 1 + 11 * x + 11 * x ^ 2 + x ^ 3 :=
      (norm_sub_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add ((norm_sub_le _ _).trans (by rw [norm_one, norm_mul, hx]; norm_num)) (by rw [norm_mul, norm_pow, hx]; norm_num))) (by rw [norm_pow, hx]))
    rw [norm_mul, norm_mul, hx]
    calc _ = 32 * (x * ‖1 - 11 * u + 11 * u ^ 2 - u ^ 3‖) := by norm_num
      _ ≤ 32 * (x * (1 + 11 * x + 11 * x ^ 2 + x ^ 3)) := by gcongr
      _ = _ := by ring

/-- `∑ 1 / (2 π n) ^ 2 = 1 / 24`, `∑ 1 / (2 π n) ^ 4 = 1 / 1440` and `∑ 1 / (2 π n) ^ 6 = 1 / 60480`. -/
lemma pole_sums : HasSum (fun n => 1 / poleSq n) (1 / 24) ∧ HasSum (fun n => (1 / poleSq n) ^ 2) (1 / 1440) ∧ HasSum (fun n => (1 / poleSq n) ^ 3) (1 / 60480) := by
  have π0 := Real.pi_ne_zero
  have shift : ∀ (k : ℕ) (S : ℝ), k ≠ 0 → HasSum (fun n : ℕ => 1 / (n : ℝ) ^ (2 * k)) S → HasSum (fun n => (1 / poleSq n) ^ k) (1 / (2 * π) ^ (2 * k) * S) := fun k S hk h => by
    have := ((hasSum_nat_add_iff' 1).mpr h).mul_left (1 / (2 * π) ^ (2 * k))
    simp only [Finset.sum_range_one, Nat.cast_zero, zero_pow (mul_ne_zero two_ne_zero hk), div_zero, sub_zero] at this
    have e : (fun n => (1 / poleSq n) ^ k) = fun n : ℕ => 1 / (2 * π) ^ (2 * k) * (1 / ((n + 1 : ℕ) : ℝ) ^ (2 * k)) := funext fun n => by
      unfold poleSq
      rw [div_pow, one_pow, ← pow_mul, mul_pow, div_mul_div_comm, one_mul]; push_cast; rfl
    rw [e]; exact this
  refine ⟨?_, ?_, ?_⟩
  · have := shift 1 _ one_ne_zero hasSum_zeta_two
    simp only [pow_one] at this
    convert this using 1; field_simp; ring
  · have := shift 2 _ two_ne_zero hasSum_zeta_four
    convert this using 1; field_simp; ring
  · have := shift 3 _ three_ne_zero (hasSum_zeta_nat three_ne_zero)
    convert this using 1
    rw [bernoulli_eq_bernoulli'_of_ne_one (by decide)]
    simp only [Nat.reduceMul, bernoulli'_six]
    norm_num [Nat.factorial]; field_simp; norm_num

/-! ## The sums -/

noncomputable def poleSum (j : ℕ) (w : ℂ) : ℂ := ∑' n, poleD j (w ^ 2 / poleSq n)

lemma pole_near {w : ℂ} (hw : ‖w‖ < 1.001) (n : ℕ) : ‖w ^ 2 / (poleSq n : ℂ)‖ = ‖w‖ ^ 2 * (1 / poleSq n) ∧ ‖w ^ 2 / (poleSq n : ℂ)‖ ≤ 1 / 39 := by
  have a0 : 0 < poleSq n := by linarith [poleSq_big n]
  have e : ‖w ^ 2 / (poleSq n : ℂ)‖ = ‖w‖ ^ 2 * (1 / poleSq n) := by rw [norm_div, norm_pow, norm_real, Real.norm_of_nonneg a0.le]; ring
  refine ⟨e, ?_⟩
  have b : 39.4 < poleSq n := by
    have p : 3.14 < π := Real.pi_gt_d2
    have n0 : (0:ℝ) ≤ n := n.cast_nonneg
    unfold poleSq
    nlinarith [mul_nonneg (by linarith : 0 ≤ π) n0]
  rw [e, mul_one_div, div_le_div_iff₀ a0 (by norm_num)]
  nlinarith [norm_nonneg w]

/-- `|D ^ j ∑| ≤ (A / 24 + B / 1440 + C / 60480) |w| ^ 2` for `|w| ≤ 1`. -/
lemma pole_sum_bound {j : ℕ} (hj : j < 5) {w : ℂ} (hw : ‖w‖ ≤ 1) : ‖poleSum j w‖ ≤ (poleA j / 24 + poleB j / 1440 + poleC j / 60480) * ‖w‖ ^ 2 := by
  obtain ⟨s1, s2, s3⟩ := pole_sums
  have r0 := norm_nonneg w
  have pos : 0 ≤ poleB j ∧ 0 ≤ poleC j := by interval_cases j <;> norm_num [poleB, poleC]
  have s := ((s1.mul_left (poleA j * ‖w‖ ^ 2)).add (s2.mul_left (poleB j * ‖w‖ ^ 2))).add (s3.mul_left (poleC j * ‖w‖ ^ 2))
  have := tsum_of_norm_bounded s (f := fun n => poleD j (w ^ 2 / poleSq n)) fun n => by
    obtain ⟨e, le⟩ := pole_near (by linarith : ‖w‖ < 1.001) n
    have b := poleD_bound hj le
    rw [e] at b
    have i0 : 0 ≤ 1 / poleSq n := by have := poleSq_big n; positivity
    refine b.trans ?_
    generalize 1 / poleSq n = i at *
    have w2 : ‖w‖ ^ 2 ≤ 1 := pow_le_one₀ r0 hw
    have w20 := pow_nonneg r0 2
    generalize ‖w‖ ^ 2 = t at *
    have h1 : poleB j * i ^ 2 * (t * t) ≤ poleB j * i ^ 2 * t := mul_le_mul_of_nonneg_left (by nlinarith) (mul_nonneg pos.1 (sq_nonneg i))
    have h2 : poleC j * i ^ 3 * (t * t * t) ≤ poleC j * i ^ 3 * t := mul_le_mul_of_nonneg_left (by nlinarith [mul_nonneg w20 w20]) (mul_nonneg pos.2 (pow_nonneg i0 3))
    nlinarith
  refine this.trans (le_of_eq ?_)
  ring

attribute [local irreducible] poleD poleSq

lemma pole_term_moves {j : ℕ} (hj : j < 4) (n : ℕ) {x : ℂ} (hx : ‖x‖ < 1.001) : ∃ d, HasDerivAt (fun w : ℂ => poleD j (w ^ 2 / poleSq n)) d x ∧ x * d = poleD (j + 1) (x ^ 2 / poleSq n) := by
  have one : 1 + x ^ 2 / (poleSq n : ℂ) ≠ 0 := fun e => by
    have := (pole_near hx n).2
    rw [eq_neg_of_add_eq_zero_right e, norm_neg, norm_one] at this; norm_num at this
  obtain ⟨d, hd, e⟩ := poleD_moves hj one
  have du : HasDerivAt (fun w : ℂ => w ^ 2 / (poleSq n : ℂ)) (2 * x / poleSq n) x := ((hasDerivAt_pow 2 x).div_const _).congr_deriv (by norm_num)
  exact ⟨d * (2 * x / poleSq n), HasDerivAt.comp (h₂ := poleD j) (h := fun w : ℂ => w ^ 2 / (poleSq n : ℂ)) x hd du, by rw [← e]; ring⟩

lemma pole_term_big {j : ℕ} (hj : j < 4) : ∃ M : ℝ, ∀ (n : ℕ) (x : ℂ), ‖x‖ < 1.001 → ‖poleD j (x ^ 2 / poleSq n)‖ ≤ M * (1 / poleSq n) := by
  have pos : 0 ≤ poleA j ∧ 0 ≤ poleB j ∧ 0 ≤ poleC j := by interval_cases j <;> norm_num [poleA, poleB, poleC]
  obtain ⟨p1, p2, p3⟩ := pos
  refine ⟨(poleA j + poleB j + poleC j) * 2, fun n x hx => ?_⟩
  obtain ⟨e, le⟩ := pole_near hx n
  have b := poleD_bound (by omega : j < 5) le
  have i0 : 0 ≤ 1 / poleSq n := by have := poleSq_big n; positivity
  have y0 := norm_nonneg (x ^ 2 / (poleSq n : ℂ))
  have hy : ‖x ^ 2 / (poleSq n : ℂ)‖ ≤ 2 * (1 / poleSq n) := by
    rw [e]; refine mul_le_mul_of_nonneg_right ?_ i0
    nlinarith [norm_nonneg x]
  refine b.trans ?_
  generalize ‖x ^ 2 / (poleSq n : ℂ)‖ = y at *
  have : poleA j + poleB j * y + poleC j * y ^ 2 ≤ poleA j + poleB j + poleC j := by
    have h1 : poleB j * y ≤ poleB j * 1 := mul_le_mul_of_nonneg_left (by linarith) p2
    have h2 : poleC j * y ^ 2 ≤ poleC j * 1 := mul_le_mul_of_nonneg_left (by nlinarith) p3
    linarith
  calc _ ≤ (poleA j + poleB j + poleC j) * y := mul_le_mul_of_nonneg_right this y0
    _ ≤ (poleA j + poleB j + poleC j) * (2 * (1 / poleSq n)) := mul_le_mul_of_nonneg_left hy (by linarith)
    _ = _ := by ring

/-- `D` term by term. -/
lemma pole_sum_moves {j : ℕ} (hj : j < 4) {w : ℂ} (hw : ‖w‖ < 1.001) : DifferentiableAt ℂ (poleSum j) w ∧ w * deriv (poleSum j) w = poleSum (j + 1) w := by
  obtain ⟨M, big⟩ := pole_term_big hj
  have mem : ∀ {x : ℂ}, x ∈ Metric.ball (0:ℂ) 1.001 ↔ ‖x‖ < 1.001 := mem_ball_zero_iff
  have sm : Summable fun n => M * (1 / poleSq n) := pole_sums.1.summable.mul_left _
  have df : ∀ n : ℕ, DifferentiableOn ℂ (fun w : ℂ => poleD j (w ^ 2 / poleSq n)) (Metric.ball (0:ℂ) 1.001) := fun n x hx => by
    obtain ⟨d, hd, -⟩ := pole_term_moves hj n (mem.mp hx); exact hd.differentiableAt.differentiableWithinAt
  have big' : ∀ (n : ℕ) (x : ℂ), x ∈ Metric.ball (0:ℂ) 1.001 → ‖poleD j (x ^ 2 / poleSq n)‖ ≤ M * (1 / poleSq n) := fun n x hx => big n x (mem.mp hx)
  have s := (hasSum_deriv_of_summable_norm sm df Metric.isOpen_ball big' (mem.mpr hw)).mul_left w
  have e : poleSum j = fun w => ∑' n, poleD j (w ^ 2 / poleSq n) := rfl
  refine ⟨by rw [e]; exact (differentiableOn_tsum_of_summable_norm sm df Metric.isOpen_ball big').differentiableAt (Metric.isOpen_ball.mem_nhds (mem.mpr hw)), ?_⟩
  rw [e, ← s.tsum_eq]
  unfold poleSum
  refine tsum_congr fun n => ?_
  obtain ⟨d, hd, e⟩ := pole_term_moves hj n hw
  rw [hd.deriv, e]

/-- No pole near. -/
lemma small_no_pole {w : ℂ} (w0 : w ≠ 0) (hw : ‖w‖ < 1.001) : exp w ≠ 1 := fun h => by
  obtain ⟨n, e⟩ := exp_eq_one_iff.mp h
  have n0 : n ≠ 0 := fun h => w0 (by rw [e, h]; simp)
  have : (1:ℝ) ≤ |(n:ℝ)| := by exact_mod_cast Int.one_le_abs n0
  have nn : ‖w‖ = |(n:ℝ)| * (2 * π) := by
    rw [e, norm_mul, norm_mul, norm_mul, Complex.norm_I, Complex.norm_two, norm_real, Real.norm_of_nonneg Real.pi_pos.le, norm_intCast]; ring
  rw [nn] at hw
  nlinarith [Real.pi_gt_three]

lemma eta_parts {w : ℂ} (w0 : w ≠ 0) (hw : ‖w‖ < 1.001) : cEta w = 1 - w / 2 + poleSum 0 w := by
  have s := eta_series (small_no_pole w0 hw)
  have e : poleSum 0 w = cEta w - 1 + w / 2 := by
    rw [← s.tsum_eq]; unfold poleSum
    refine tsum_congr fun n => ?_
    have a0 : (poleSq n : ℂ) ≠ 0 := ofReal_ne_zero.mpr (by linarith [poleSq_big n])
    simp only [poleD]
    rw [show 2 * (w ^ 2 / (poleSq n : ℂ)) = 2 * w ^ 2 / poleSq n by ring, show 1 + w ^ 2 / (poleSq n : ℂ) = (w ^ 2 + poleSq n) / poleSq n by field_simp; ring, div_div_div_cancel_right₀ a0]
  rw [e]; ring

/-- `D ^ j η = - w / 2 + D ^ j ∑` for `j = 1, …, 4`. -/
lemma turns_parts : ∀ j < 4, ∀ w : ℂ, w ≠ 0 → ‖w‖ < 1.001 → turnD^[j + 1] cEta w = -(w / 2) + poleSum (j + 1) w := by
  have near : ∀ w : ℂ, w ≠ 0 → ‖w‖ < 1.001 → ∀ᶠ x in 𝓝 w, x ≠ 0 ∧ ‖x‖ < 1.001 := fun w w0 hw =>
    (show ∀ᶠ x in 𝓝 w, x ≠ 0 from isOpen_ne.mem_nhds w0).and (continuous_norm.continuousAt.eventually (gt_mem_nhds hw))
  intro j
  induction j with
  | zero =>
    intro _ w w0 hw
    obtain ⟨d, e⟩ := pole_sum_moves (j := 0) (by norm_num) hw
    have : HasDerivAt cEta (0 - 1 / 2 + deriv (poleSum 0) w) w :=
      (((hasDerivAt_const w (1:ℂ)).sub ((hasDerivAt_id w).div_const 2)).add d.hasDerivAt).congr_of_eventuallyEq ((near w w0 hw).mono fun x hx => eta_parts hx.1 hx.2)
    simp only [zero_add, Function.iterate_one]
    unfold turnD
    rw [this.deriv, ← e]; ring
  | succ j ih =>
    intro hj w w0 hw
    obtain ⟨d, e⟩ := pole_sum_moves (j := j + 1) (by omega) hw
    have : HasDerivAt (turnD^[j + 1] cEta) (-(1 / 2) + deriv (poleSum (j + 1)) w) w :=
      (((hasDerivAt_id w).div_const 2).neg.add d.hasDerivAt).congr_of_eventuallyEq ((near w w0 hw).mono fun x hx => ih (by omega) x hx.1 hx.2)
    rw [Function.iterate_succ_apply']
    unfold turnD at this ⊢
    rw [this.deriv, ← e]; ring

/-- **Lemma 3, the rest**, away from 0. For `|w| ≤ 1` the sizes of `η - 1` and of `D ^ j η`, `j = 1, …, 4`, are at most `|w| (1 / 2 + c_j |w|)`. -/
lemma eta_small_off {w : ℂ} (w0 : w ≠ 0) (hw : ‖w‖ ≤ 1) :
    ‖cEta w - 1‖ ≤ ‖w‖ * (1 / 2 + 0.0848 * ‖w‖) ∧ ‖turnD cEta w‖ ≤ ‖w‖ * (1 / 2 + 0.1725 * ‖w‖) ∧ ‖turnD^[2] cEta w‖ ≤ ‖w‖ * (1 / 2 + 0.357 * ‖w‖) ∧
    ‖turnD^[3] cEta w‖ ≤ ‖w‖ * (1 / 2 + 0.764 * ‖w‖) ∧ ‖turnD^[4] cEta w‖ ≤ ‖w‖ * (1 / 2 + 1.736 * ‖w‖) := by
  have hw' : ‖w‖ < 1.001 := by linarith
  have key : ∀ j < 5, ∀ c : ℝ, poleA j / 24 + poleB j / 1440 + poleC j / 60480 ≤ c → ‖-(w / 2) + poleSum j w‖ ≤ ‖w‖ * (1 / 2 + c * ‖w‖) := fun j hj c hc => by
    have b := pole_sum_bound hj hw
    have half : ‖-(w / 2)‖ = ‖w‖ / 2 := by rw [norm_neg, norm_div, Complex.norm_two]
    calc _ ≤ ‖w‖ / 2 + (poleA j / 24 + poleB j / 1440 + poleC j / 60480) * ‖w‖ ^ 2 := (norm_add_le _ _).trans (by rw [half]; linarith)
      _ ≤ ‖w‖ / 2 + c * ‖w‖ ^ 2 := by have := mul_le_mul_of_nonneg_right hc (sq_nonneg ‖w‖); linarith
      _ = _ := by ring
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [show cEta w - 1 = -(w / 2) + poleSum 0 w by rw [eta_parts w0 hw']; ring]
    exact key 0 (by norm_num) _ (by norm_num [poleA, poleB, poleC])
  · have := turns_parts 0 (by norm_num) w w0 hw'
    simp only [zero_add, Function.iterate_one] at this
    rw [this]; exact key 1 (by norm_num) _ (by norm_num [poleA, poleB, poleC])
  · rw [turns_parts 1 (by norm_num) w w0 hw']; exact key 2 (by norm_num) _ (by norm_num [poleA, poleB, poleC])
  · rw [turns_parts 2 (by norm_num) w w0 hw']; exact key 3 (by norm_num) _ (by norm_num [poleA, poleB, poleC])
  · rw [turns_parts 3 (by norm_num) w w0 hw']; exact key 4 (by norm_num) _ (by norm_num [poleA, poleB, poleC])

/-- `η` with its value 1 at 0, where the formula of `cEta` has none; and `D η`, `D ^ 2 η`, ..., from `D η = η (1 - w - η)`. -/
noncomputable def etaWhole (w : ℂ) : ℂ := if w = 0 then 1 else cEta w

/-- Off 0 the two are the same near a place, and so are their slopes. -/
lemma turns_whole (j : ℕ) : ∀ w : ℂ, w ≠ 0 → turnD^[j] etaWhole w = turnD^[j] cEta w := by
  induction j with
  | zero => exact fun w hw => ite_eq_right hw
  | succ j ih =>
    intro w hw
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    unfold turnD at ih ⊢
    have near : ∀ᶠ x in 𝓝 w, x ≠ 0 := isOpen_ne.mem_nhds hw
    rw [Filter.EventuallyEq.deriv_eq (near.mono fun x hx => ih x hx)]

/-- **Lemma 3, the rest.** For `|w| ≤ 1`, 0 too, the sizes of `η - 1` and of `D ^ j η`, `j = 1, …, 4`, are at most `|w| (1 / 2 + c_j |w|)`. -/
theorem eta_small {w : ℂ} (hw : ‖w‖ ≤ 1) :
    ‖etaWhole w - 1‖ ≤ ‖w‖ * (1 / 2 + 0.0848 * ‖w‖) ∧ ‖turnD etaWhole w‖ ≤ ‖w‖ * (1 / 2 + 0.1725 * ‖w‖) ∧ ‖turnD^[2] etaWhole w‖ ≤ ‖w‖ * (1 / 2 + 0.357 * ‖w‖) ∧
    ‖turnD^[3] etaWhole w‖ ≤ ‖w‖ * (1 / 2 + 0.764 * ‖w‖) ∧ ‖turnD^[4] etaWhole w‖ ≤ ‖w‖ * (1 / 2 + 1.736 * ‖w‖) := by
  by_cases w0 : w = 0
  · have z : ∀ f : ℂ → ℂ, turnD f 0 = 0 := fun f => by unfold turnD; rw [zero_mul]
    subst w0
    refine ⟨by simp [etaWhole], ?_, ?_, ?_, ?_⟩
    · rw [z]; simp
    all_goals rw [Function.iterate_succ_apply', z]; simp
  · have e := turns_whole
    have e1 := e 1 w w0
    simp only [Function.iterate_one] at e1
    rw [show etaWhole w = cEta w from ite_eq_right w0, e1, e 2 w w0, e 3 w w0, e 4 w w0]
    exact eta_small_off w0 hw

end Surpyval.RingTurns

#print axioms Surpyval.RingTurns.eta_small
