import SurpyvalProofs.WeibullAnyThird
import SurpyvalProofs.CurvePeaks

/-!
# One look at a Weibull: Theorem 2

`docs/proofs/weibull_direct_any.rst`, Theorem 2: a bound `Λ` of the third slopes of the log-likelihood in the whole ball, from what is worked out at its middle. `weibullAny_look` puts it together with Theorem 1.
-/

open Real Set Filter Topology

namespace Surpyval.WeibullAnyLook

open WeibullAnyNear WeibullAnyNewton WeibullAnyNumbers WeibullAnyStretch WeibullAnyThird

/-! ## The numbers of the page -/

/-- The entries of `J` at `x`. -/
noncomputable def jbb (rows : List Row) (x : ℝ × ℝ) : ℝ := -bend (value rows) x (1, 0) (1, 0)
noncomputable def jbf (rows : List Row) (x : ℝ × ℝ) : ℝ := -bend (value rows) x (1, 0) (0, 1)
noncomputable def jff (rows : List Row) (x : ℝ × ℝ) : ℝ := -bend (value rows) x (0, 1) (0, 1)

/-- `w'J⁻¹w` for `w = (m, 1)`, and `β = √((J⁻¹)_bb)`. -/
noncomputable def across (rows : List Row) (x : ℝ × ℝ) (m : ℝ) : ℝ :=
  (m ^ 2 * jff rows x - 2 * m * jbf rows x + jbb rows x) / (jbb rows x * jff rows x - jbf rows x ^ 2)
noncomputable def beta (rows : List Row) (x : ℝ × ℝ) : ℝ := √(jff rows x / (jbb rows x * jff rows x - jbf rows x ^ 2))

/-- The least shape in the ball, `b - ρ β`. -/
noncomputable def low (rows : List Row) (x : ℝ × ℝ) (ρ : ℝ) : ℝ := x.1 - ρ * beta rows x

/-- `V̄`, `A`, `C` and `T` of a stretch. -/
noncomputable def Vbar (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ := ageVar p q (low rows x ρ)
noncomputable def Aof (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ := √(across rows x (ageMean p q x.1)) + ρ * beta rows x ^ 2 * Vbar rows x ρ p q
noncomputable def Cof (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ := beta rows x ^ 2 * Vbar rows x ρ p q

open Classical in
/-- `min(τ, 2 / b)`; the length `τ` is without a limit for a stretch from the start. -/
noncomputable def reach (p q b : ℝ) : ℝ := if 0 < p then min (log q - log p) (2 / b) else 2 / b
noncomputable def Tof (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ := beta rows x ^ 3 * reach p q (low rows x ρ) * Vbar rows x ρ p q

/-- `z⁻` and `z⁺`. -/
noncomputable def zlo (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ := zOf p q x * exp (-(ρ * Aof rows x ρ p q))
noncomputable def zhi (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ := zOf p q x * exp (ρ * Aof rows x ρ p q)

open Classical in
/-- `γ₂` and `γ₃` from `z⁻` and `z⁺`; `γ₁` is `etaOf z⁻`. -/
noncomputable def gam2 (z z' : ℝ) : ℝ := if 1.6 ≤ z then min (min 0.42 z') (etaOf z * z) else min 0.42 z'
open Classical in
noncomputable def gam3 (z z' : ℝ) : ℝ := if 2.9 ≤ z then min (min 0.43 z') (etaOf z * z ^ 2) else min 0.43 z'

/-- What the stretch before a row's range gives, and what a range or a window does. -/
noncomputable def before (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ :=
  zhi rows x ρ p q * (Aof rows x ρ p q ^ 3 + 3 * Aof rows x ρ p q * Cof rows x ρ p q + Tof rows x ρ p q)
noncomputable def ranged (rows : List Row) (x : ℝ × ℝ) (ρ p q : ℝ) : ℝ :=
  gam3 (zlo rows x ρ p q) (zhi rows x ρ p q) * Aof rows x ρ p q ^ 3 + 3 * gam2 (zlo rows x ρ p q) (zhi rows x ρ p q) * Aof rows x ρ p q * Cof rows x ρ p q + etaOf (zlo rows x ρ p q) * Tof rows x ρ p q

/-- **`Λ` of the page.** (A stretch without a length before a range has `z = 0` and adds nothing.) -/
noncomputable def Lam (rows : List Row) (x : ℝ × ℝ) (ρ : ℝ) : ℝ :=
  sumRows rows fun row => row.n * (before rows x ρ row.l row.aliveAt + onEnd (fun q => ranged rows x ρ row.aliveAt q) row.goneBy + onEnd (fun r => ranged rows x ρ row.l r) row.r)

/-! ## In the ball -/

/-- What Theorem 2 asks. -/
structure Asked (rows : List Row) (x : ℝ × ℝ) (ρ : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  shape : x ∈ Shapes
  bends : ∀ v, v ≠ 0 → 0 < -bend (value rows) x v v
  rho : 0 < ρ
  low_pos : 0 < low rows x ρ

section
variable {rows : List Row} {x : ℝ × ℝ} {ρ : ℝ} (h : Asked rows x ρ)
include h

lemma Asked.product : Product (-bend (value rows) x) where
  symm v w := by simp only [neg_apply]; rw [bend_symm shapes_open (value_smooth h.legal) h.shape]
  pos v hv := h.bends v hv

lemma Asked.entries (v : ℝ × ℝ) : len (value rows) x v ^ 2 = jbb rows x * v.1 ^ 2 + 2 * jbf rows x * v.1 * v.2 + jff rows x * v.2 ^ 2 := by
  have e : v = v.1 • ((1 : ℝ), (0 : ℝ)) + v.2 • ((0 : ℝ), (1 : ℝ)) := by ext <;> simp
  rw [len, size_sq h.product]
  have s := h.product.symm (1, 0) (0, 1)
  set B := -bend (value rows) x with hB
  have : B v v = B (1, 0) (1, 0) * v.1 ^ 2 + 2 * B (1, 0) (0, 1) * v.1 * v.2 + B (0, 1) (0, 1) * v.2 ^ 2 := by
    conv_lhs => rw [e]
    simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
    rw [← s]; ring
  exact this

lemma Asked.det_pos : 0 < jff rows x ∧ 0 < jbb rows x * jff rows x - jbf rows x ^ 2 := by
  have a : 0 < jff rows x := h.bends (0, 1) (by simp)
  refine ⟨a, ?_⟩
  have v0 : ((jff rows x, -jbf rows x) : ℝ × ℝ) ≠ 0 := fun c => a.ne' (congrArg Prod.fst c)
  have b : 0 < len (value rows) x (jff rows x, -jbf rows x) ^ 2 := pow_pos (size_pos h.product v0) 2
  rw [h.entries] at b
  have : jff rows x * (jbb rows x * jff rows x - jbf rows x ^ 2) = jbb rows x * jff rows x ^ 2 + 2 * jbf rows x * jff rows x * -jbf rows x + jff rows x * (-jbf rows x) ^ 2 := by ring
  exact (mul_pos_iff_of_pos_left a).mp (by rw [this]; exact b)

/-- `|w'v| ≤ √(w'J⁻¹w) |v|`. -/
lemma Asked.across_le (m : ℝ) (v : ℝ × ℝ) : |v.2 + v.1 * m| ≤ √(across rows x m) * len (value rows) x v := by
  obtain ⟨a, d⟩ := h.det_pos
  have e := h.entries v
  have key : (v.2 + v.1 * m) ^ 2 ≤ across rows x m * len (value rows) x v ^ 2 := by
    rw [e, across, div_mul_eq_mul_div, le_div_iff₀ d]
    nlinarith [sq_nonneg ((m * jff rows x - jbf rows x) * v.2 - (jbb rows x - m * jbf rows x) * v.1)]
  have ac : 0 ≤ across rows x m := by
    refine div_nonneg ?_ d.le
    nlinarith [sq_nonneg (m * jff rows x - jbf rows x)]
  refine abs_le_of_sq_le_sq ?_ (mul_nonneg (sqrt_nonneg _) (size_nonneg v))
  rw [mul_pow, sq_sqrt ac]; exact key

/-- `|v_b| ≤ β |v|`. -/
lemma Asked.beta_le (v : ℝ × ℝ) : |v.1| ≤ beta rows x * len (value rows) x v := by
  obtain ⟨a, d⟩ := h.det_pos
  have e := h.entries v
  have key : v.1 ^ 2 ≤ jff rows x / (jbb rows x * jff rows x - jbf rows x ^ 2) * len (value rows) x v ^ 2 := by
    rw [e, div_mul_eq_mul_div, le_div_iff₀ d]
    nlinarith [sq_nonneg (jbf rows x * v.1 + jff rows x * v.2)]
  refine abs_le_of_sq_le_sq ?_ (mul_nonneg (sqrt_nonneg _) (size_nonneg v))
  rw [mul_pow, beta, sq_sqrt (div_nonneg a.le d.le)]; exact key

omit h in
lemma beta_nonneg : 0 ≤ beta rows x := sqrt_nonneg _

lemma Asked.low_le {y : ℝ × ℝ} (hy : y ∈ Ball (value rows) x ρ) : low rows x ρ ≤ y.1 ∧ |y.1 - x.1| ≤ ρ * beta rows x := by
  have a := h.beta_le (y - x)
  have b := mul_le_mul_of_nonneg_left (show len (value rows) x (y - x) ≤ ρ from hy) (beta_nonneg (rows := rows) (x := x))
  have c : |y.1 - x.1| ≤ ρ * beta rows x := a.trans (b.trans (le_of_eq (mul_comm _ _)))
  exact ⟨by unfold low; linarith [(abs_le.mp c).1], c⟩

lemma Asked.in_shapes {y : ℝ × ℝ} (hy : y ∈ Ball (value rows) x ρ) : y ∈ Shapes := h.low_pos.trans_le (h.low_le hy).1

variable {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q)
include hp hpq

lemma Asked.Vbar_nonneg : 0 ≤ Vbar rows x ρ p q := ageVar_nonneg hp hpq h.low_pos

lemma Asked.var_le {b : ℝ} (hb : low rows x ρ ≤ b) : ageVar p q b ≤ Vbar rows x ρ p q := ageVar_anti hp hpq h.low_pos hb

/-- The three slopes of `ζ` in the ball, along `v`. -/
lemma Asked.zeta_le {y : ℝ × ℝ} (hy : y ∈ Ball (value rows) x ρ) (v : ℝ × ℝ) : |ze1 p q y v| ≤ Aof rows x ρ p q * len (value rows) x v ∧ |ze2 p q y v| ≤ Cof rows x ρ p q * len (value rows) x v ^ 2 ∧
    |ze3 p q y v| ≤ Tof rows x ρ p q * len (value rows) x v ^ 3 := by
  obtain ⟨l1, l2⟩ := h.low_le hy
  have y0 : 0 < y.1 := h.in_shapes hy
  have hv := h.beta_le v
  have B0 := (beta_nonneg (rows := rows) (x := x))
  have L0 : 0 ≤ len (value rows) x v := size_nonneg v
  have V0 := h.Vbar_nonneg hp hpq
  have v1 := ageVar_nonneg hp hpq y0
  have v2 := h.var_le hp hpq l1
  have r2 : v.1 ^ 2 ≤ (beta rows x * len (value rows) x v) ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hv 2
  refine ⟨?_, ?_, ?_⟩
  · -- the mean moves by at most `ρ β V̄`
    have mv : |ageMean p q y.1 - ageMean p q x.1| ≤ Vbar rows x ρ p q * |y.1 - x.1| := by
      have := (convex_Ici (low rows x ρ)).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := ageMean p q) (f' := ageVar p q) (C := Vbar rows x ρ p q) (x := x.1) (y := y.1)
        (fun b hb => (hasDeriv_ageMean hp hpq (h.low_pos.trans_le hb)).hasDerivWithinAt) (fun b hb => by rw [norm_eq_abs, abs_of_nonneg (ageVar_nonneg hp hpq (h.low_pos.trans_le hb))]; exact h.var_le hp hpq hb)
        (by have := mul_nonneg h.rho.le B0; simp only [mem_Ici, low]; linarith) l1
      simpa only [norm_eq_abs] using this
    have a := h.across_le (ageMean p q x.1) v
    have e : ze1 p q y v = (v.2 + v.1 * ageMean p q x.1) + v.1 * (ageMean p q y.1 - ageMean p q x.1) := by unfold ze1; ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have b := mul_le_mul hv (mv.trans (mul_le_mul_of_nonneg_left l2 V0)) (abs_nonneg _) (mul_nonneg B0 L0)
    unfold Aof; linarith
  · unfold ze2 Cof
    rw [abs_of_nonneg (mul_nonneg (sq_nonneg _) v1)]
    exact (mul_le_mul r2 v2 v1 (sq_nonneg _)).trans (le_of_eq (by ring))
  · have k : |ageThird p q y.1| ≤ reach p q (low rows x ρ) * Vbar rows x ρ p q := by
      have s1 := third_by_shape hp hpq y0
      have s2 : 2 / y.1 ≤ 2 / low rows x ρ := div_le_div_of_nonneg_left zero_le_two h.low_pos l1
      have s3 : |ageThird p q y.1| ≤ 2 / low rows x ρ * Vbar rows x ρ p q := s1.trans (mul_le_mul s2 v2 v1 (div_nonneg zero_le_two h.low_pos.le))
      unfold reach; split
      · rename_i h0
        have s4 := third_by_length h0 hpq y0
        have w : 0 ≤ log q - log p := sub_nonneg.mpr (log_le_log h0 hpq.le)
        rcases min_choice (log q - log p) (2 / low rows x ρ) with e | e <;> rw [e]
        · exact s4.trans (mul_le_mul_of_nonneg_left v2 w)
        · exact s3
      · exact s3
    have r3 : |v.1| ^ 3 ≤ (beta rows x * len (value rows) x v) ^ 3 := pow_le_pow_left₀ (abs_nonneg _) hv 3
    unfold ze3 Tof
    rw [abs_mul, abs_pow]
    exact (mul_le_mul r3 k (abs_nonneg _) (pow_nonneg (mul_nonneg B0 L0) 3)).trans (le_of_eq (by ring))

lemma Asked.parts_nonneg : 0 ≤ Aof rows x ρ p q ∧ 0 ≤ Cof rows x ρ p q ∧ 0 ≤ Tof rows x ρ p q := by
  have V0 := h.Vbar_nonneg hp hpq
  have B0 := (beta_nonneg (rows := rows) (x := x))
  have r0 := h.rho
  have R0 : 0 ≤ reach p q (low rows x ρ) := by
    have := div_nonneg zero_le_two h.low_pos.le
    unfold reach; split
    · rename_i h0; exact le_min (sub_nonneg.mpr (log_le_log h0 hpq.le)) this
    · exact this
  refine ⟨?_, ?_, ?_⟩
  · unfold Aof; have := sqrt_nonneg (across rows x (ageMean p q x.1)); positivity
  · unfold Cof; positivity
  · unfold Tof; positivity

/-- `z` stays between `z⁻` and `z⁺` in the ball. -/
lemma Asked.z_between {y : ℝ × ℝ} (hy : y ∈ Ball (value rows) x ρ) : zlo rows x ρ p q ≤ zOf p q y ∧ zOf p q y ≤ zhi rows x ρ p q := by
  set u := y - x with hu
  have mid : x ∈ Ball (value rows) x ρ := by show len (value rows) x (x - x) ≤ ρ; rw [sub_self, len, size_zero]; exact h.rho.le
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, x + t • u ∈ Ball (value rows) x ρ := fun t ht => by
    show len (value rows) x (x + t • u - x) ≤ ρ
    rw [add_sub_cancel_left, len, size_smul, abs_of_nonneg ht.1]
    exact (mul_le_of_le_one_left (size_nonneg _) ht.2).trans hy
  have d : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => log (zOf p q (x + t • u))) (ze1 p q (x + t • u) u) t := fun t ht => by
    have y0 : 0 < (x + t • u).1 := h.in_shapes (mem t ht)
    have z0 := z_pos (x := x + t • u) hp hpq y0
    have a := (z_line (v := u) hp hpq.le y0).log (by rw [at0]; exact z0.ne')
    rw [at0, mul_div_cancel_left₀ _ z0.ne'] at a
    have b := HasDerivAt.comp_of_eq t a ((hasDerivAt_id t).sub_const t) (by simp)
    rw [mul_one] at b
    refine b.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
    simp only [Function.comp, id]
    congr 2; module
  have A0 := (h.parts_nonneg hp hpq).1
  have L : len (value rows) x u ≤ ρ := hy
  have mv := norm_image_sub_le_of_norm_deriv_le_segment_01' (f := fun t : ℝ => log (zOf p q (x + t • u))) (f' := fun t => ze1 p q (x + t • u) u) (C := Aof rows x ρ p q * ρ) (fun t ht => (d t ht).hasDerivWithinAt)
    fun t ht => ((h.zeta_le hp hpq (mem t ⟨ht.1, ht.2.le⟩) u).1).trans (mul_le_mul_of_nonneg_left L A0)
  have e1 : x + (1 : ℝ) • u = y := by rw [one_smul, hu, add_sub_cancel]
  rw [e1, at0, norm_eq_abs, abs_le] at mv
  have zy := z_pos (x := y) hp hpq (h.in_shapes hy)
  have zx := z_pos (x := x) hp hpq h.shape
  unfold zlo zhi
  constructor
  · rw [← log_le_log_iff (by positivity) zy, log_mul zx.ne' (exp_pos _).ne', log_exp]; linarith [mv.1]
  · rw [← log_le_log_iff zy (by positivity), log_mul zx.ne' (exp_pos _).ne', log_exp]; linarith [mv.2]

/-- What a stretch before a range adds to the third slope. -/
lemma Asked.before_le {y : ℝ × ℝ} (hy : y ∈ Ball (value rows) x ρ) (v : ℝ × ℝ) : |zOf p q y * (ze1 p q y v ^ 3 + 3 * ze1 p q y v * ze2 p q y v + ze3 p q y v)| ≤ before rows x ρ p q * len (value rows) x v ^ 3 := by
  obtain ⟨z1, z2, z3⟩ := h.zeta_le hp hpq hy v
  obtain ⟨A0, C0, T0⟩ := h.parts_nonneg hp hpq
  have L0 : 0 ≤ len (value rows) x v := size_nonneg v
  have zy := z_pos (x := y) hp hpq (h.in_shapes hy)
  have hz := (h.z_between hp hpq hy).2
  have k1 : |ze1 p q y v ^ 3| ≤ (Aof rows x ρ p q * len (value rows) x v) ^ 3 := by rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) z1 3
  have k2 : |3 * ze1 p q y v * ze2 p q y v| ≤ 3 * ((Aof rows x ρ p q * len (value rows) x v) * (Cof rows x ρ p q * len (value rows) x v ^ 2)) := by
    rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3), mul_assoc]
    exact mul_le_mul_of_nonneg_left (mul_le_mul z1 z2 (abs_nonneg _) (mul_nonneg A0 L0)) (by norm_num)
  rw [abs_mul, abs_of_pos zy]
  have k : |ze1 p q y v ^ 3 + 3 * ze1 p q y v * ze2 p q y v + ze3 p q y v| ≤ (Aof rows x ρ p q ^ 3 + 3 * Aof rows x ρ p q * Cof rows x ρ p q + Tof rows x ρ p q) * len (value rows) x v ^ 3 := by
    refine (abs_add_three _ _ _).trans ?_; linarith
  exact (mul_le_mul hz k (abs_nonneg _) (zy.le.trans hz)).trans (le_of_eq (by unfold before; ring))

/-- And a range or a window. -/
lemma Asked.ranged_le {y : ℝ × ℝ} (hy : y ∈ Ball (value rows) x ρ) (v : ℝ × ℝ) : |ge3 p q y v| ≤ ranged rows x ρ p q * len (value rows) x v ^ 3 := by
  obtain ⟨z1, z2, z3⟩ := h.zeta_le hp hpq hy v
  obtain ⟨A0, C0, T0⟩ := h.parts_nonneg hp hpq
  have L0 : 0 ≤ len (value rows) x v := size_nonneg v
  have zy := z_pos (x := y) hp hpq (h.in_shapes hy)
  obtain ⟨l1, l2⟩ := h.z_between hp hpq hy
  have zl : 0 < zlo rows x ρ p q := mul_pos (z_pos hp hpq h.shape) (exp_pos _)
  have g1 : |etaOf (zOf p q y)| ≤ etaOf (zlo rows x ρ p q) := by rw [abs_of_pos (etaOf_pos zy)]; exact etaOf_anti zl l1
  have g2 : |-second (zOf p q y)| ≤ gam2 (zlo rows x ρ p q) (zhi rows x ρ p q) := by
    rw [abs_neg, abs_of_pos (second_pos zy)]
    have a : second (zOf p q y) ≤ min 0.42 (zhi rows x ρ p q) := le_min (small_all zy).1 ((second_le_z zy).trans l2)
    unfold gam2; split
    · rename_i hc
      refine le_min a ((second_le_eta zy).trans ?_)
      exact weibullAny_chance_slopes.2.2.2.2.2.2.1 (mem_Ici.mpr hc) (mem_Ici.mpr (hc.trans l1)) l1
    · exact a
  have g3 : |thirdOf (zOf p q y)| ≤ gam3 (zlo rows x ρ p q) (zhi rows x ρ p q) := by
    have a : |thirdOf (zOf p q y)| ≤ min 0.43 (zhi rows x ρ p q) := le_min (small_all zy).2 ((third_le_z zy).trans l2)
    unfold gam3; split
    · rename_i hc
      refine le_min a ((third_le_eta (le_trans (by norm_num) (hc.trans l1))).trans ?_)
      exact weibullAny_chance_slopes.2.2.2.2.2.2.2 (mem_Ici.mpr hc) (mem_Ici.mpr (hc.trans l1)) l1
    · exact a
  have G1 := (abs_nonneg _).trans g1
  have G2 := (abs_nonneg _).trans g2
  have G3 := (abs_nonneg _).trans g3
  have k1 : |thirdOf (zOf p q y) * ze1 p q y v ^ 3| ≤ gam3 (zlo rows x ρ p q) (zhi rows x ρ p q) * (Aof rows x ρ p q * len (value rows) x v) ^ 3 := by
    rw [abs_mul, abs_pow]; exact mul_le_mul g3 (pow_le_pow_left₀ (abs_nonneg _) z1 3) (by positivity) G3
  have k2 : |3 * (-second (zOf p q y)) * ze1 p q y v * ze2 p q y v| ≤ 3 * gam2 (zlo rows x ρ p q) (zhi rows x ρ p q) * (Aof rows x ρ p q * len (value rows) x v) * (Cof rows x ρ p q * len (value rows) x v ^ 2) := by
    rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
    exact mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left g2 (by norm_num)) z1 (abs_nonneg _) (by positivity)) z2 (abs_nonneg _) (by positivity)
  have k3 : |etaOf (zOf p q y) * ze3 p q y v| ≤ etaOf (zlo rows x ρ p q) * (Tof rows x ρ p q * len (value rows) x v ^ 3) := by
    rw [abs_mul]; exact mul_le_mul g1 z3 (abs_nonneg _) G1
  unfold ge3 ranged
  refine (abs_add_three _ _ _).trans ?_
  linarith
end

section
variable {rows : List Row} {x : ℝ × ℝ} {ρ : ℝ}

lemma sum_abs {F G : Row → ℝ} (h : ∀ row ∈ rows, |F row| ≤ G row) : |sumRows rows F| ≤ sumRows rows G := by
  induction rows with
  | nil => simp [sumRows]
  | cons row rows ih =>
    have e : ∀ F : Row → ℝ, sumRows (row :: rows) F = F row + sumRows rows F := fun F => by simp [sumRows]
    rw [e, e]
    exact (abs_add_le _ _).trans (add_le_add (h row List.mem_cons_self) (ih fun r hr => h r (List.mem_cons_of_mem _ hr)))

lemma sum_mul (F : Row → ℝ) (c : ℝ) : sumRows rows F * c = sumRows rows fun row => F row * c := by
  unfold sumRows; rw [List.sum_map_mul_right]

/-- **Theorem 2** of weibull_direct_any.rst. At `x = (b, φ)`, with `J` positive definite and `b - ρ β > 0`, the ball `|p - x| ≤ ρ` has only shapes above 0, and the third slope of the log-likelihood at each of its places along any direction `v` is at most
`Λ |v| ^ 3`. -/
theorem weibullAny_third (h : Asked rows x ρ) {y : ℝ × ℝ} (hy : y ∈ Ball (value rows) x ρ) : y ∈ Shapes ∧ ∀ v, |third (value rows) y v v v| ≤ Lam rows x ρ * len (value rows) x v ^ 3 := by
  refine ⟨h.in_shapes hy, fun v => ?_⟩
  rw [(value_slopes h.legal (h.in_shapes hy) v).2.2, Lam, sum_mul]
  refine sum_abs fun row hr => ?_
  obtain ⟨hn, hl, hls, hstop, hlr, -⟩ := Row.parts (h.legal row hr)
  have ha : 0 ≤ row.aliveAt := hl.trans hls
  have b1 : |zOf row.l row.aliveAt y * (ze1 row.l row.aliveAt y v ^ 3 + 3 * ze1 row.l row.aliveAt y v * ze2 row.l row.aliveAt y v + ze3 row.l row.aliveAt y v)| ≤ before rows x ρ row.l row.aliveAt * len (value rows) x v ^ 3 := by
    rcases hls.eq_or_lt with e | hlt
    · have z : ∀ y, zOf row.l row.aliveAt y = 0 := fun y => by rw [← e]; simp [zOf, hazSize]
      have b : before rows x ρ row.l row.aliveAt = 0 := by unfold before zhi; rw [z]; ring
      rw [z, b]; simp
    · exact h.before_le hl hlt hy v
  have ends : ∀ {p : ℝ} {e : WithTop ℝ}, 0 ≤ p → (p : WithTop ℝ) < e → |onEnd (fun q => ge3 p q y v) e| ≤ onEnd (fun q => ranged rows x ρ p q) e * len (value rows) x v ^ 3 := fun {p e} hp he => by
    induction e with
    | top => simp [onEnd]
    | coe q => exact h.ranged_le hp (WithTop.coe_lt_coe.mp he) hy v
  have b2 := ends ha hstop
  have b3 := ends hl hlr
  unfold along3
  rw [abs_mul, abs_of_pos hn, mul_assoc row.n (_ + _ + _)]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  rw [abs_le] at b1 b2 b3 ⊢
  constructor <;> linarith [b1.1, b1.2, b2.1, b2.2, b3.1, b3.2]
/-! ## Theorem 1 at a Weibull -/

/-- `value` is the log-likelihood, at the scale `(e^φ / b) ^ (-1 / b)`. -/
lemma value_is_logLik (h : ∀ row ∈ rows, row.Legal) {alpha b : ℝ} (ha : 0 < alpha) (hb : 0 < b) : value rows (b, log (b * alpha ^ (-b))) = logLik rows alpha b := (value_at h ha hb).symm

lemma Asked.lam_nonneg (h : Asked rows x ρ) : 0 ≤ Lam rows x ρ := by
  have mid : x ∈ Ball (value rows) x ρ := by show len (value rows) x (x - x) ≤ ρ; rw [sub_self, len, size_zero]; exact h.rho.le
  have a := (abs_nonneg _).trans ((weibullAny_third h mid).2 (1, 0))
  have b : 0 < len (value rows) x (1, 0) ^ 3 := pow_pos (size_pos h.product (by simp)) 3
  exact nonneg_of_mul_nonneg_left a b

/-- **One look**: with Newton's step `s` at `x`, `ρ ≥ 2 |s|` and `Λ ρ ≤ 1 / 2` with the `Λ` of Theorem 2, all that Theorem 1 asks holds. -/
theorem weibullAny_look (h : Asked rows x ρ) {s : ℝ × ℝ} (hs : StepAt (value rows) x s) (h2 : 2 * len (value rows) x s ≤ ρ) (hq : Lam rows x ρ * ρ ≤ 1 / 2) : Near (value rows) Shapes x s ρ (Lam rows x ρ) where
  opn := shapes_open
  smooth := value_smooth h.legal
  bends := h.bends
  step := hs
  rho_pos := h.rho
  rho := h2
  ball _ hy := h.in_shapes hy
  lam_nonneg := h.lam_nonneg
  bound _ hy := (weibullAny_third h hy).2
  small := hq
end

end Surpyval.WeibullAnyLook

#print axioms Surpyval.WeibullAnyLook.weibullAny_third
#print axioms Surpyval.WeibullAnyLook.weibullAny_look
