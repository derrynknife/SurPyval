import SurpyvalProofs.NormalDirectLaw

/-!
# How slowly the second slopes of a unit that failed between two ages change

Lemma 3 of `docs/proofs/normal_direct.rst`.
-/

open Real Set Filter Topology

namespace Surpyval.NormalDirectRange

open NormalDirectLaw

/-! ## Positive numbers whose logs change no faster than six times the largest of them -/

/-- The bound `M / (1 - 6 M s)`. -/
noncomputable def cap (M s : ℝ) : ℝ := M / (1 - 6 * M * s)

lemma cap_pos {M s T : ℝ} (hM : 0 < M) (hT : 6 * M * T < 1) (hs : s ≤ T) : 0 < cap M s :=
  div_pos hM (by nlinarith)

/-- If the six products `c q` start below `M` and the log of each `q` rises by no more than six times the largest of them, they stay below `M / (1 - 6 M s)`. -/
lemma stay_below {J : Type*} [Finite J] {c : J → ℝ} {q q' : J → ℝ → ℝ} {M T : ℝ} (hM : 0 < M) (hT : 6 * M * T < 1) (hc : ∀ j, 0 ≤ c j) (hq : ∀ j, ∀ s ∈ Icc 0 T, 0 < q j s)
    (d : ∀ j, ∀ s ∈ Icc 0 T, HasDerivAt (q j) (q' j s) s) (start : ∀ j, c j * q j 0 < M)
    (rate : ∀ s ∈ Icc 0 T, ∀ B, (∀ i, c i * q i s ≤ B) → ∀ j, q' j s ≤ 6 * B * q j s) : ∀ s ∈ Icc 0 T, ∀ j, c j * q j s < cap M s := by
  have cc : ∀ s ∈ Icc 0 T, 0 < 1 - 6 * M * s := fun s hs => by nlinarith [hs.2]
  have dcap : ∀ s ∈ Icc 0 T, HasDerivAt (cap M) (6 * cap M s * cap M s) s := fun s hs => by
    have a : HasDerivAt (fun s : ℝ => 1 - 6 * M * s) (-(6 * M)) s := by simpa using ((hasDerivAt_id s).const_mul (6 * M)).const_sub 1
    refine ((hasDerivAt_const s M).div a (cc s hs).ne').congr_deriv ?_
    have := (cc s hs).ne'
    rw [cap]; field_simp; ring
  by_contra hcon
  push Not at hcon
  -- the first place where one of them is not below
  let C : Set ℝ := ⋃ j, {s | s ∈ Icc 0 T ∧ cap M s ≤ c j * q j s}
  have hC : IsClosed C := isClosed_iUnion_of_finite fun j => by
    have c1 : ContinuousOn (cap M) (Icc 0 T) := fun s hs => (dcap s hs).continuousAt.continuousWithinAt
    have c2 : ContinuousOn (fun s => c j * q j s) (Icc 0 T) := fun s hs => ((d j s hs).continuousAt.const_mul (c j)).continuousWithinAt
    exact isClosed_Icc.isClosed_le c1 c2
  have hCK : IsCompact C := isCompact_Icc.of_isClosed_subset hC (iUnion_subset fun j s hs => hs.1)
  obtain ⟨s0, hs0, j0, h0⟩ := hcon
  obtain ⟨τ, hτ, least⟩ := hCK.exists_isLeast ⟨s0, mem_iUnion.2 ⟨j0, hs0, h0⟩⟩
  obtain ⟨j, hτI, hj⟩ := mem_iUnion.1 hτ
  have before : ∀ s ∈ Icc 0 T, s < τ → ∀ i, c i * q i s ≤ cap M s := fun s hs hlt i => by
    by_contra h'
    exact absurd (least (mem_iUnion.2 ⟨i, hs, (not_le.1 h').le⟩)) (not_le.2 hlt)
  have sub : Icc 0 τ ⊆ Icc 0 T := Icc_subset_Icc le_rfl hτI.2
  have dg : ∀ s ∈ Icc 0 τ, HasDerivAt (fun s => log (q j s) - log (cap M s)) (q' j s / q j s - 6 * cap M s) s := fun s hs => by
    have p := cap_pos hM hT (sub hs).2
    refine (((d j s (sub hs)).log (hq j s (sub hs)).ne').sub ((dcap s (sub hs)).log p.ne')).congr_deriv ?_
    rw [mul_div_cancel_right₀ _ p.ne']
  have anti : AntitoneOn (fun s => log (q j s) - log (cap M s)) (Icc 0 τ) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 τ) (fun s hs => (dg s hs).continuousAt.continuousWithinAt) (fun s hs => (dg s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => by
      have hsI := interior_subset hs
      rw [interior_Icc] at hs
      rw [(dg s hsI).deriv, sub_nonpos, div_le_iff₀ (hq j s (sub hsI))]
      exact rate s (sub hsI) _ (before s (sub hsI) hs.2) j
  have z0 : (0 : ℝ) ∈ Icc 0 T := ⟨le_rfl, hτI.1.trans hτI.2⟩
  have k := anti (left_mem_Icc.2 hτI.1) (right_mem_Icc.2 hτI.1) hτI.1
  have q0 := hq j 0 z0
  have qτ := hq j τ hτI
  have pτ := cap_pos hM hT hτI.2
  have cpos : 0 < c j := by
    refine lt_of_le_of_ne (hc j) fun e => ?_
    rw [← e, zero_mul] at hj; exact absurd hj (not_le.2 pτ)
  have cap0 : cap M 0 = M := by simp [cap]
  simp only [cap0] at k
  rw [← log_div qτ.ne' pτ.ne', ← log_div q0.ne' hM.ne'] at k
  have k := (log_le_log_iff (div_pos qτ pτ) (div_pos q0 hM)).1 k
  have a : 1 ≤ c j * (q j τ / cap M τ) := by rw [← mul_div_assoc, le_div_iff₀ pτ, one_mul]; exact hj
  have b : c j * (q j 0 / M) < 1 := by rw [← mul_div_assoc, div_lt_iff₀ hM, one_mul]; exact start j
  linarith [mul_le_mul_of_nonneg_left k cpos.le]

/-- `-log(1 - x) ≤ 1.24 x` up to 0.35. -/
lemma neg_log_small {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 0.35) : -log (1 - x) ≤ 1.24 * x := by
  have c := strictConcaveOn_log_Ioi.concaveOn.2 (show (1 : ℝ) ∈ Ioi 0 by norm_num) (show (0.65 : ℝ) ∈ Ioi 0 by norm_num) (show 0 ≤ 1 - x / 0.35 by rw [sub_nonneg, div_le_one (by norm_num)]; exact h1)
    (show 0 ≤ x / 0.35 by positivity) (by ring)
  simp only [smul_eq_mul, log_one, mul_zero, zero_add] at c
  rw [show (1 - x / 0.35) * 1 + x / 0.35 * 0.65 = 1 - x by ring] at c
  have e : -0.434 ≤ log 0.65 := by
    rw [le_log_iff_exp_le (by norm_num), Real.exp_neg]
    have s := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 0.434 by norm_num) 4
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial] at s
    norm_num at s
    rw [inv_le_comm₀ (exp_pos _) (by norm_num)]
    have e2 : (0.434 : ℝ) = 217 / 500 := by norm_num
    rw [e2]; exact le_trans (b := 1156351813 / 750000000) (by norm_num) s
  have : x / 0.35 * -0.434 ≤ x / 0.35 * log 0.65 := mul_le_mul_of_nonneg_left e (by positivity)
  have : x / 0.35 * 0.434 = 1.24 * x := by ring
  linarith

/-- The six products of Lemma 3: `k₁`, `k₂` for `κ(r₁)`, `κ(r₂)` and `δ` for `D σ_b`. -/
structure Six (u v k1 k2 δ M : ℝ) : Prop where
  s1 : e1 u v * k1 ≤ M
  s2 : e2 u v * k2 ≤ M
  s3 : p1 u v * δ ≤ M
  s4 : p2 u v * δ ≤ M
  s5 : p2 u v * e2 u v / e1 u v * δ ≤ M
  s6 : p1 u v * e1 u v / e2 u v * δ ≤ M

/-- **Lemma 3** of normal_direct.rst. The two points `η₁ < η₂` move along a line with the slopes `a'`, `b'`, at most `κ(r₁)`, `κ(r₂)` in size and `b' - a'` at most `D σ_b`, and `M` is at least the six products at the start. As long as
`12 M t ≤ log 2` and `η₁ < η₂` on the way, the logs of `p₁ e₁`, `p₂ e₂` and `p₁ p₂` fall by at most `5 M t`. -/
theorem normal_range_slow {u v a' b' k1 k2 δ M t : ℝ} (hM : 0 < M) (h6 : Six u v k1 k2 δ M) (h1 : |a'| ≤ k1) (h2 : |b'| ≤ k2) (h3 : |b' - a'| ≤ δ) (ht0 : 0 ≤ t) (ht : 12 * M * t ≤ log 2)
    (hab : ∀ s ∈ Icc 0 t, u + s * a' < v + s * b') :
    let q : (ℝ → ℝ → ℝ) → ℝ → ℝ := fun f s => f (u + s * a') (v + s * b')
    exp (-(5 * M * t)) * (q p1 0 * q e1 0) ≤ q p1 t * q e1 t ∧ exp (-(5 * M * t)) * (q p2 0 * q e2 0) ≤ q p2 t * q e2 t ∧ exp (-(5 * M * t)) * (q p1 0 * q p2 0) ≤ q p1 t * q p2 t := by
  intro q
  have k10 : 0 ≤ k1 := (abs_nonneg _).trans h1
  have k20 : 0 ≤ k2 := (abs_nonneg _).trans h2
  have δ0 : 0 ≤ δ := (abs_nonneg _).trans h3
  -- a little more than `M`
  set M' := 1.005 * M with hM'
  have M0 : 0 < M' := by positivity
  have small : 6 * M' * t ≤ 0.35 := by rw [hM']; nlinarith [log_two_lt_d9]
  have lt1 : 6 * M' * t < 1 := by linarith
  have da : ∀ s, HasDerivAt (fun s : ℝ => u + s * a') a' s := fun s => by simpa using ((hasDerivAt_id s).mul_const a').const_add u
  have db : ∀ s, HasDerivAt (fun s : ℝ => v + s * b') b' s := fun s => by simpa using ((hasDerivAt_id s).mul_const b').const_add v
  have S := fun s (hs : s ∈ Icc 0 t) => normal_between_slopes (hab s hs) (da s) (db s)
  have P1 := fun s (hs : s ∈ Icc 0 t) => p1_pos (hab s hs)
  have P2 := fun s (hs : s ∈ Icc 0 t) => p2_pos (hab s hs)
  have Z := fun s (hs : s ∈ Icc 0 t) => normal_between_sizes (hab s hs)
  -- the rates of the four numbers, as shares
  let r1 : ℝ → ℝ := fun s => q e1 s * a' - q p2 s * (b' - a')
  let r2 : ℝ → ℝ := fun s => -(q e2 s * b') - q p1 s * (b' - a')
  let sp : ℝ → ℝ := fun s => spread ((u + s * a' : ℝ) : EReal) ((v + s * b' : ℝ) : EReal)
  let r3 : ℝ → ℝ := fun s => (-(sp s * a') + q p2 s * q e2 s * (b' - a')) / q e1 s
  let r4 : ℝ → ℝ := fun s => (sp s * b' + q p1 s * q e1 s * (b' - a')) / q e2 s
  have d1 : ∀ s ∈ Icc 0 t, HasDerivAt (q p1) (q p1 s * r1 s) s := fun s hs => (S s hs).2.1
  have d2 : ∀ s ∈ Icc 0 t, HasDerivAt (q p2) (q p2 s * r2 s) s := fun s hs => (S s hs).2.2.1
  have d3 : ∀ s ∈ Icc 0 t, HasDerivAt (q e1) (q e1 s * r3 s) s := fun s hs => (S s hs).2.2.2.1.congr_deriv (by simp only [r3]; rw [mul_div_cancel₀ _ (Z s hs).1.ne'])
  have d4 : ∀ s ∈ Icc 0 t, HasDerivAt (q e2) (q e2 s * r4 s) s := fun s hs => (S s hs).2.2.2.2.congr_deriv (by simp only [r4]; rw [mul_div_cancel₀ _ (Z s hs).2.1.ne'])
  -- each share is at most twice the largest of the six
  have shares : ∀ s ∈ Icc 0 t, ∀ B, q e1 s * k1 ≤ B → q e2 s * k2 ≤ B → q p1 s * δ ≤ B → q p2 s * δ ≤ B → q p2 s * q e2 s / q e1 s * δ ≤ B → q p1 s * q e1 s / q e2 s * δ ≤ B →
      |r1 s| ≤ 2 * B ∧ |r2 s| ≤ 2 * B ∧ |r3 s| ≤ 2 * B ∧ |r4 s| ≤ 2 * B := by
    intro s hs B b1 b2 b3 b4 b5 b6
    have p1' : 0 < q p1 s := P1 s hs
    have p2' : 0 < q p2 s := P2 s hs
    obtain ⟨z1, z2, -, z3, z4, z5⟩ := Z s hs
    have z1 : 0 < q e1 s := z1
    have z2 : 0 < q e2 s := z2
    have z3 : 0 < sp s := z3
    have z4 : sp s ≤ q e1 s ^ 2 := z4
    have z5 : sp s ≤ q e2 s ^ 2 := z5
    have times : ∀ x y k : ℝ, 0 ≤ x → |y| ≤ k → |x * y| ≤ x * k := fun x y k hx hy => by rw [abs_mul, abs_of_nonneg hx]; exact mul_le_mul_of_nonneg_left hy hx
    have t1 := times _ _ _ z1.le h1
    have t2 := times _ _ _ z2.le h2
    have t3 := times _ _ _ p1'.le h3
    have t4 := times _ _ _ p2'.le h3
    refine ⟨?_, ?_, ?_, ?_⟩
    · exact (abs_sub _ _).trans (by linarith)
    · refine (abs_sub _ _).trans ?_
      rw [abs_neg]; linarith
    · have e : r3 s = -(sp s / q e1 s * a') + q p2 s * q e2 s / q e1 s * (b' - a') := by simp only [r3]; field_simp
      have t5 := times (sp s / q e1 s) a' k1 (div_nonneg z3.le z1.le) h1
      have t6 := times (q p2 s * q e2 s / q e1 s) (b' - a') δ (by positivity) h3
      have t7 : sp s / q e1 s * k1 ≤ q e1 s * k1 := mul_le_mul_of_nonneg_right (by rw [div_le_iff₀ z1]; nlinarith) k10
      rw [e]
      refine (abs_add_le _ _).trans ?_
      rw [abs_neg]; linarith
    · have e : r4 s = sp s / q e2 s * b' + q p1 s * q e1 s / q e2 s * (b' - a') := by simp only [r4]; field_simp
      have t5 := times (sp s / q e2 s) b' k2 (div_nonneg z3.le z2.le) h2
      have t6 := times (q p1 s * q e1 s / q e2 s) (b' - a') δ (by positivity) h3
      have t7 : sp s / q e2 s * k2 ≤ q e2 s * k2 := mul_le_mul_of_nonneg_right (by rw [div_le_iff₀ z2]; nlinarith) k20
      rw [e]
      exact (abs_add_le _ _).trans (by linarith)
  -- the six, with their factors
  let c : Fin 6 → ℝ := ![k1, k2, δ, δ, δ, δ]
  let w : Fin 6 → ℝ → ℝ := ![q e1, q e2, q p1, q p2, fun s => q p2 s * q e2 s / q e1 s, fun s => q p1 s * q e1 s / q e2 s]
  let w' : Fin 6 → ℝ → ℝ := ![fun s => q e1 s * r3 s, fun s => q e2 s * r4 s, fun s => q p1 s * r1 s, fun s => q p2 s * r2 s,
    fun s => q p2 s * q e2 s / q e1 s * (r2 s + r4 s - r3 s), fun s => q p1 s * q e1 s / q e2 s * (r1 s + r3 s - r4 s)]
  have start : ∀ f : ℝ → ℝ → ℝ, q f 0 = f u v := fun f => by simp only [q, zero_mul, add_zero]
  have MM : M < M' := by rw [hM']; linarith
  have below := stay_below (c := c) (q := w) (q' := w') M0 lt1
    (fun j => by fin_cases j <;> assumption)
    (fun j s hs => by
      have := P1 s hs; have := P2 s hs; have := (Z s hs).1; have := (Z s hs).2.1
      fin_cases j <;> simp [w, q] <;> positivity)
    (fun j s hs => by
      have x1 := d1 s hs; have x2 := d2 s hs; have x3 := d3 s hs; have x4 := d4 s hs
      have n1 : q e1 s ≠ 0 := (Z s hs).1.ne'
      have n2 : q e2 s ≠ 0 := (Z s hs).2.1.ne'
      fin_cases j
      · exact x3
      · exact x4
      · exact x1
      · exact x2
      · refine ((x2.mul x4).div x3 n1).congr_deriv ?_
        simp only [w', Pi.mul_apply]; simp; field_simp
      · refine ((x1.mul x3).div x4 n2).congr_deriv ?_
        simp only [w', Pi.mul_apply]; simp; field_simp)
    (fun j => by
      refine lt_of_le_of_lt ?_ MM
      fin_cases j <;> simp only [c, w] <;> simp [start]
      · rw [mul_comm]; exact h6.s1
      · rw [mul_comm]; exact h6.s2
      · rw [mul_comm]; exact h6.s3
      · rw [mul_comm]; exact h6.s4
      · rw [mul_comm]; exact h6.s5
      · rw [mul_comm]; exact h6.s6)
    (fun s hs B hB j => by
      have b1 := hB 0; have b2 := hB 1; have b3 := hB 2; have b4 := hB 3; have b5 := hB 4; have b6 := hB 5
      simp only [c, w] at b1 b2 b3 b4 b5 b6
      simp at b1 b2 b3 b4 b5 b6
      rw [mul_comm] at b1 b2 b3 b4 b5 b6
      obtain ⟨x1, x2, x3, x4⟩ := shares s hs B b1 b2 b3 b4 b5 b6
      rw [abs_le] at x1 x2 x3 x4
      have y1 : 0 < q p1 s := P1 s hs; have y2 : 0 < q p2 s := P2 s hs; have y3 : 0 < q e1 s := (Z s hs).1; have y4 : 0 < q e2 s := (Z s hs).2.1
      have B0 : 0 ≤ B := (mul_nonneg y3.le k10).trans b1
      have fin : ∀ x r : ℝ, 0 < x → r ≤ 6 * B → x * r ≤ 6 * B * x := fun x r hx hr => by rw [mul_comm (6 * B)]; exact mul_le_mul_of_nonneg_left hr hx.le
      fin_cases j <;> simp only [w, w'] <;> simp
      · exact fin _ _ y3 (by linarith)
      · exact fin _ _ y4 (by linarith)
      · exact fin _ _ y1 (by linarith)
      · exact fin _ _ y2 (by linarith)
      · exact fin _ _ (by positivity) (by linarith)
      · exact fin _ _ (by positivity) (by linarith))
  -- a product of two factors falls no faster than `4 cap`
  have two : ∀ (x : ℝ → ℝ) (r : ℝ → ℝ), (∀ s ∈ Icc 0 t, 0 < x s) → (∀ s ∈ Icc 0 t, HasDerivAt x (x s * r s) s) → (∀ s ∈ Icc 0 t, -(4 * cap M' s) ≤ r s) → exp (-(5 * M * t)) * x 0 ≤ x t := by
    intro x r hx hd hr
    have cc : ∀ s ∈ Icc 0 t, 0 < 1 - 6 * M' * s := fun s hs => by nlinarith [hs.2]
    have dl : ∀ s ∈ Icc 0 t, HasDerivAt (fun s : ℝ => log (x s) - 2 / 3 * log (1 - 6 * M' * s)) (r s + 4 * cap M' s) s := fun s hs => by
      have a : HasDerivAt (fun s : ℝ => 1 - 6 * M' * s) (-(6 * M')) s := by simpa using ((hasDerivAt_id s).const_mul (6 * M')).const_sub 1
      refine (((hd s hs).log (hx s hs).ne').sub ((a.log (cc s hs).ne').const_mul (2 / 3))).congr_deriv ?_
      have := (hx s hs).ne'; have := (cc s hs).ne'
      rw [cap]; field_simp; ring
    have mono : MonotoneOn (fun s : ℝ => log (x s) - 2 / 3 * log (1 - 6 * M' * s)) (Icc 0 t) :=
      monotoneOn_of_deriv_nonneg (convex_Icc 0 t) (fun s hs => (dl s hs).continuousAt.continuousWithinAt) (fun s hs => (dl s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => by
        rw [(dl s (interior_subset hs)).deriv]; linarith [hr s (interior_subset hs)]
    have k := mono (left_mem_Icc.2 ht0) (right_mem_Icc.2 ht0) ht0
    simp only [mul_zero, sub_zero, log_one] at k
    have n := neg_log_small (x := 6 * M' * t) (by positivity) small
    have x0 := hx 0 (left_mem_Icc.2 ht0)
    have xt := hx t (right_mem_Icc.2 ht0)
    have : log (x 0) - 5 * M * t ≤ log (x t) := by
      have : 2 / 3 * (1.24 * (6 * M' * t)) ≤ 5 * M * t := by rw [hM']; nlinarith [mul_nonneg hM.le ht0]
      linarith
    have := exp_le_exp.2 this
    rw [exp_sub, exp_log x0, exp_log xt, div_eq_mul_inv, ← Real.exp_neg] at this
    linarith
  have bounds : ∀ s ∈ Icc 0 t, |r1 s| ≤ 2 * cap M' s ∧ |r2 s| ≤ 2 * cap M' s ∧ |r3 s| ≤ 2 * cap M' s ∧ |r4 s| ≤ 2 * cap M' s := fun s hs => by
    have b1 := below s hs 0; have b2 := below s hs 1; have b3 := below s hs 2; have b4 := below s hs 3; have b5 := below s hs 4; have b6 := below s hs 5
    simp only [c, w] at b1 b2 b3 b4 b5 b6
    simp at b1 b2 b3 b4 b5 b6
    rw [mul_comm] at b1 b2 b3 b4 b5 b6
    exact shares s hs _ b1.le b2.le b3.le b4.le b5.le b6.le
  refine ⟨two (fun s => q p1 s * q e1 s) (fun s => r1 s + r3 s) (fun s hs => mul_pos (P1 s hs) (Z s hs).1) (fun s hs => ((d1 s hs).mul (d3 s hs)).congr_deriv (by ring)) fun s hs => ?_,
    two (fun s => q p2 s * q e2 s) (fun s => r2 s + r4 s) (fun s hs => mul_pos (P2 s hs) (Z s hs).2.1) (fun s hs => ((d2 s hs).mul (d4 s hs)).congr_deriv (by ring)) fun s hs => ?_,
    two (fun s => q p1 s * q p2 s) (fun s => r1 s + r2 s) (fun s hs => mul_pos (P1 s hs) (P2 s hs)) (fun s hs => ((d1 s hs).mul (d2 s hs)).congr_deriv (by ring)) fun s hs => ?_⟩
  all_goals
    obtain ⟨x1, x2, x3, x4⟩ := bounds s hs
    rw [abs_le] at x1 x2 x3 x4
    linarith [x1.1, x2.1, x3.1, x4.1]

end Surpyval.NormalDirectRange

#print axioms Surpyval.NormalDirectRange.normal_range_slow
