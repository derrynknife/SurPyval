import SurpyvalProofs.GammaDirectGauss
import SurpyvalProofs.GammaDirectThird

/-!
# The sums over the pieces

Lemma 3 (i) of `docs/proofs/gamma_direct.rst`. On the line of `w`, the log of an age from the mean, a piece from `a` to `b` has the middle `v`, half the length `ℓ`, and for a `ϱ > 1` the numbers `X`, `Y`, `u`, `Z`, `Q`, `F`, `M` of the page (`Piece`), and `share` is its `ε(ϱ)`.
Over the piece, or a shorter one inside it, the sum over Gauss's twelve places for `e^{-P}` times at most two factors out of `σ = β - P` and `√k e / q` is off by at most `ε` times the integral of `Π^p e^{-P}`, and that for `h e^{-P}` by at most `ε` times itself (`piece_products`, `piece_heavy`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectPieces

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectGauss GammaDirectThird

/-! ## The exponential function off the line -/

lemma norm_exp_sub_one (z : ℂ) : ‖Complex.exp z - 1‖ ≤ ‖z‖ * max 1 (exp z.re) ∧ ‖Complex.exp z - 1‖ ≤ exp z.re + 1 := by
  constructor
  · have d : ∀ t : ℝ, HasDerivAt (fun t : ℝ => Complex.exp (t * z)) (z * Complex.exp (t * z)) t := fun t => by
      have h : HasDerivAt (fun t : ℝ => (t : ℂ) * z) z t := by simpa using (Complex.ofRealCLM.hasDerivAt (x := t)).mul_const z
      exact h.cexp.congr_deriv (by ring)
    have m := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (C := ‖z‖ * max 1 (exp z.re)) (fun t _ => (d t).hasDerivWithinAt) (fun t ht => by
      rw [norm_mul, Complex.norm_exp]
      refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
      have e : ((t : ℂ) * z).re = t * z.re := by simp
      rw [e]
      rcases le_total 0 z.re with h | h
      · exact (exp_le_exp.2 (mul_le_of_le_one_left h ht.2)).trans (le_max_right _ _)
      · exact (exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos ht.1 h)).trans (le_max_left _ _)) (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one)
    simpa using m
  · refine (norm_sub_le _ _).trans ?_
    rw [Complex.norm_exp]; simp

lemma norm_exp_sub_one_sub (z : ℂ) : ‖Complex.exp z - 1 - z‖ ≤ ‖z‖ ^ 2 / 2 * max 1 (exp z.re) ∧ ‖Complex.exp z - 1 - z‖ ≤ exp z.re + 1 + ‖z‖ := by
  constructor
  · set m := max 1 (exp z.re) with hm
    have m1 : 1 ≤ m := le_max_left _ _
    have d : ∀ t : ℝ, HasDerivAt (fun t : ℝ => Complex.exp (t * z) - 1 - t * z) (z * (Complex.exp (t * z) - 1)) t := fun t => by
      have h : HasDerivAt (fun t : ℝ => (t : ℂ) * z) z t := by simpa using (Complex.ofRealCLM.hasDerivAt (x := t)).mul_const z
      exact ((h.cexp.sub_const 1).sub h).congr_deriv (by ring)
    have b := image_norm_le_of_norm_deriv_right_le_deriv_boundary (a := (0 : ℝ)) (b := 1) (f := fun t : ℝ => Complex.exp (t * z) - 1 - t * z) (f' := fun t => z * (Complex.exp (t * z) - 1))
      (fun t _ => (d t).continuousAt.continuousWithinAt) (fun t _ => (d t).hasDerivWithinAt) (B := fun t => ‖z‖ ^ 2 * m * t ^ 2 / 2) (B' := fun t => ‖z‖ ^ 2 * m * t) (by simp)
      (fun t => (((hasDerivAt_pow 2 t).const_mul (‖z‖ ^ 2 * m)).div_const 2).congr_deriv (by simp; ring)) (fun t ht => by
        have ht0 : 0 ≤ t := ht.1
        have ht1 : t ≤ 1 := ht.2.le
        rw [norm_mul]
        have q := (norm_exp_sub_one (t * z)).1
        have e : ((t : ℂ) * z).re = t * z.re := by simp
        have e2 : ‖(t : ℂ) * z‖ = t * ‖z‖ := by rw [norm_mul, Complex.norm_real, norm_of_nonneg ht0]
        have c : max 1 (exp ((t : ℂ) * z).re) ≤ m := by
          rw [e]
          refine max_le m1 ?_
          rcases le_total 0 z.re with h | h
          · exact (exp_le_exp.2 (mul_le_of_le_one_left h ht1)).trans (le_max_right _ _)
          · exact (exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos ht0 h)).trans m1
        rw [e2] at q
        calc _ ≤ ‖z‖ * (t * ‖z‖ * m) := by gcongr; exact q.trans (by gcongr)
          _ = _ := by ring) (right_mem_Icc.2 zero_le_one)
    simp only [Complex.ofReal_one, one_mul, one_pow, mul_one] at b
    linarith
  · refine (norm_sub_le _ _).trans ?_
    linarith [(norm_exp_sub_one z).2]

/-- `P` off the line: `k (e^z - 1 - z)`. -/
noncomputable def pz (k : ℝ) (z : ℂ) : ℂ := k * (Complex.exp z - 1 - z)

lemma pz_real (k w : ℝ) : pz k w = ((k * phi w : ℝ) : ℂ) := by unfold pz phi; push_cast; rfl

lemma differentiable_pz (k : ℝ) : Differentiable ℂ (pz k) := by unfold pz; fun_prop

/-- `|e^{-P(z)}| = e^{-P(x) + k e^x (1 - cos y)}`. -/
lemma norm_exp_pz (k x y : ℝ) : ‖Complex.exp (-pz k (x + y * Complex.I))‖ = exp (-(k * phi x) + k * exp x * (1 - cos y)) := by
  rw [Complex.norm_exp]; congr 1
  have e : (Complex.exp (x + y * Complex.I)).re = exp x * cos y := by rw [Complex.exp_re]; simp
  unfold pz phi
  simp only [Complex.neg_re, Complex.re_ofReal_mul, Complex.sub_re, e, Complex.one_re, Complex.add_re, Complex.ofReal_re, Complex.mul_re, Complex.I_re, Complex.ofReal_im, Complex.I_im]
  ring

/-! ## A piece -/

/-- A piece from `a` to `b`, and a `ϱ > 1`. -/
structure Piece where
  a : ℝ
  b : ℝ
  rho : ℝ
  lt : a < b
  one : 1 < rho

namespace Piece

variable (p : Piece) (k : ℝ)

/-- The middle. -/
noncomputable def v : ℝ := (p.a + p.b) / 2
/-- Half the length. -/
noncomputable def ℓ : ℝ := (p.b - p.a) / 2
noncomputable def X : ℝ := p.ℓ / 2 * (p.rho + 1 / p.rho)
noncomputable def Y : ℝ := p.ℓ / 2 * (p.rho - 1 / p.rho)
noncomputable def u : ℝ := p.v + p.X
noncomputable def Z : ℝ := √((|p.v| + p.X) ^ 2 + p.Y ^ 2)
/-- `Q = 1 + k min(Z² / 2 max(1, e^u), e^u + 1 + Z)`. -/
noncomputable def Q : ℝ := 1 + k * min (p.Z ^ 2 / 2 * max 1 (exp p.u)) (exp p.u + 1 + p.Z)
/-- `F = √k / q min(Z max(1, e^u), e^u + 1)`. -/
noncomputable def F : ℝ := √k / max 1 (1 / √k) * min (p.Z * max 1 (exp p.u)) (exp p.u + 1)
noncomputable def M : ℝ := max (p.Q k) (p.F k)

/-- `ε(ϱ)`, with `P₀` at most `P` on the line from `v - X` to `v + X`, and `P₁`, `P₂` the lower and the higher of the `P` at the ends. -/
noncomputable def share (P₀ P₁ P₂ : ℝ) : ℝ :=
  32 / 15 * (p.rho⁻¹ ^ 24 / (1 - p.rho⁻¹ ^ 2)) * (p.M k / (1 + P₁)) ^ 3 * exp (k * exp p.u * min 2 (p.Y ^ 2 / 2) + P₂ - P₀ + p.M k / 100)

lemma ℓ_pos : 0 < p.ℓ := by unfold ℓ; linarith [p.lt]

lemma rho_pos : 0 < p.rho := by linarith [p.one]

lemma X_ge : p.ℓ ≤ p.X := by
  have h := p.rho_pos
  have : 2 ≤ p.rho + 1 / p.rho := by
    have : p.rho + 1 / p.rho - 2 = (p.rho - 1) ^ 2 / p.rho := by field_simp; ring
    have : 0 ≤ (p.rho - 1) ^ 2 / p.rho := by positivity
    linarith
  unfold X; nlinarith [p.ℓ_pos]

lemma Y_nonneg : 0 ≤ p.Y := by
  have h := p.rho_pos
  have : 1 / p.rho ≤ 1 := by rw [div_le_one h]; exact p.one.le
  exact mul_nonneg (by linarith [p.ℓ_pos]) (by linarith [p.one])

/-- The rectangle about the ellipse. -/
def Box (x y : ℝ) : Prop := |x - p.v| ≤ p.X ∧ |y| ≤ p.Y

variable {p k}

lemma box_norm {x y : ℝ} (h : p.Box x y) : ‖(x + y * Complex.I : ℂ)‖ ≤ p.Z ∧ x ≤ p.u := by
  constructor
  · rw [Complex.norm_add_mul_I]
    refine sqrt_le_sqrt (add_le_add ?_ ?_)
    · rw [← sq_abs x]
      refine pow_le_pow_left₀ (abs_nonneg _) ?_ 2
      have := abs_sub_abs_le_abs_sub x p.v
      linarith [h.1]
    · rw [← sq_abs y]; exact pow_le_pow_left₀ (abs_nonneg _) h.2 2
  · unfold u; linarith [(abs_le.1 h.1).2]

lemma box_re (x y : ℝ) : (x + y * Complex.I : ℂ).re = x := by simp

lemma Z_nonneg : 0 ≤ p.Z := sqrt_nonneg _

/-- `|P| ≤ Q - 1` in the rectangle. -/
lemma box_P (hk : 0 < k) {x y : ℝ} (h : p.Box x y) : ‖pz k (x + y * Complex.I)‖ ≤ p.Q k - 1 := by
  obtain ⟨n, hx⟩ := box_norm h
  obtain ⟨e1, e2⟩ := norm_exp_sub_one_sub (x + y * Complex.I)
  rw [box_re] at e1 e2
  have ex : exp x ≤ exp p.u := exp_le_exp.2 hx
  unfold pz Q
  rw [norm_mul, Complex.norm_real, norm_of_nonneg hk.le, add_sub_cancel_left]
  refine mul_le_mul_of_nonneg_left (le_min (e1.trans ?_) (e2.trans (by linarith))) hk.le
  have := Z_nonneg (p := p)
  gcongr

/-- `√k |e| / q ≤ F` in the rectangle. -/
lemma box_F {x y : ℝ} (h : p.Box x y) : ‖((√k / max 1 (1 / √k) : ℝ) : ℂ) * (Complex.exp (x + y * Complex.I) - 1)‖ ≤ p.F k := by
  obtain ⟨n, hx⟩ := box_norm h
  obtain ⟨e1, e2⟩ := norm_exp_sub_one (x + y * Complex.I)
  rw [box_re] at e1 e2
  have ex : exp x ≤ exp p.u := exp_le_exp.2 hx
  have c : 0 ≤ √k / max 1 (1 / √k) := div_nonneg (sqrt_nonneg _) (zero_le_one.trans (le_max_left _ _))
  unfold F
  rw [norm_mul, Complex.norm_real, norm_of_nonneg c]
  refine mul_le_mul_of_nonneg_left (le_min (e1.trans ?_) (e2.trans (by linarith))) c
  have := Z_nonneg (p := p)
  gcongr

/-- `|e^{-P}| ≤ exp(-P₀ + k e^u min(2, Y² / 2))` in the rectangle. -/
lemma box_exp (hk : 0 < k) {P₀ : ℝ} (h0 : ∀ x, |x - p.v| ≤ p.X → P₀ ≤ k * phi x) {x y : ℝ} (h : p.Box x y) :
    ‖Complex.exp (-pz k (x + y * Complex.I))‖ ≤ exp (-P₀ + k * exp p.u * min 2 (p.Y ^ 2 / 2)) := by
  rw [norm_exp_pz]
  refine exp_le_exp.2 ?_
  have a := h0 x h.1
  have ex : exp x ≤ exp p.u := exp_le_exp.2 (box_norm h).2
  have c0 : 0 ≤ 1 - cos y := by linarith [cos_le_one y]
  have c : 1 - cos y ≤ min 2 (p.Y ^ 2 / 2) := by
    refine le_min (by linarith [neg_one_le_cos y]) ?_
    have := one_sub_sq_div_two_le_cos (x := y)
    have : y ^ 2 ≤ p.Y ^ 2 := by rw [← sq_abs y]; exact pow_le_pow_left₀ (abs_nonneg _) h.2 2
    linarith
  have : k * exp x * (1 - cos y) ≤ k * exp p.u * min 2 (p.Y ^ 2 / 2) := by
    have := exp_pos x
    gcongr
  linarith

lemma Q_le_M : p.Q k ≤ p.M k := le_max_left _ _
lemma F_le_M : p.F k ≤ p.M k := le_max_right _ _

/-- A shorter piece inside, from `a'` to `b'`, has with the same `ϱ` an ellipse in the same rectangle. -/
lemma inner_box {a' b' : ℝ} (ha : p.a ≤ a') (hab : a' < b') (hb : b' ≤ p.b) {x y : ℝ} (hx : |x - (a' + b') / 2| ≤ (b' - a') / 2 / 2 * (p.rho + 1 / p.rho)) (hy : |y| ≤ (b' - a') / 2 / 2 * (p.rho - 1 / p.rho)) : p.Box x y := by
  have h := p.rho_pos
  have r1 : 1 / p.rho ≤ 1 := by rw [div_le_one h]; exact p.one.le
  have hX := p.X_ge
  constructor
  · -- the middle is off by at most `ℓ - ℓ'`, and `X ≥ ℓ`
    have m : |(a' + b') / 2 - p.v| ≤ p.ℓ - (b' - a') / 2 := by unfold v ℓ; rw [abs_le]; constructor <;> linarith
    have t := abs_sub_le x ((a' + b') / 2) p.v
    have g : p.ℓ - (b' - a') / 2 ≤ (p.ℓ - (b' - a') / 2) / 2 * (p.rho + 1 / p.rho) := by
      have : 2 ≤ p.rho + 1 / p.rho := by
        have : p.rho + 1 / p.rho - 2 = (p.rho - 1) ^ 2 / p.rho := by field_simp; ring
        have : 0 ≤ (p.rho - 1) ^ 2 / p.rho := by positivity
        linarith
      have : 0 ≤ p.ℓ - (b' - a') / 2 := by unfold ℓ; linarith
      nlinarith
    unfold X; linarith
  · refine hy.trans ?_
    unfold Y
    refine mul_le_mul_of_nonneg_right ?_ (by linarith [p.one])
    unfold ℓ; linarith

end Piece

/-! ## Lemma 3 (i) -/

/-- The sum over Gauss's twelve places for a function on the piece from `a'` to `b'`. -/
noncomputable def sum12 (G : Rule) (a' b' : ℝ) (f : ℝ → ℝ) : ℝ := (b' - a') / 2 * ∑ i, G.w i * f ((a' + b') / 2 + (b' - a') / 2 * G.at' i)

/-- For a function that is an entire one on the line, at most `K` in size in the rectangle. -/
lemma sum12_le (G : Rule) (p : Piece) {a' b' : ℝ} (ha : p.a ≤ a') (hab : a' < b') (hb : b' ≤ p.b) {f : ℝ → ℝ} {g : ℂ → ℂ} (hg : Differentiable ℂ g) (hfg : ∀ x : ℝ, g x = (f x : ℂ)) {K : ℝ}
    (hK : ∀ x y, p.Box x y → ‖g (x + y * Complex.I)‖ ≤ K) : |sum12 G a' b' f - ∫ x in a'..b', f x| ≤ (b' - a') / 2 * (64 / 15 * K * (p.rho⁻¹ ^ 24 / (1 - p.rho⁻¹ ^ 2))) := by
  have e := gauss_error G hg ((a' + b') / 2) ((b' - a') / 2) (K := K) (by linarith) p.one fun x y hx hy => hK x y (Piece.inner_box ha hab hb hx hy)
  have e1 : (a' + b') / 2 - (b' - a') / 2 = a' := by ring
  have e2 : (a' + b') / 2 + (b' - a') / 2 = b' := by ring
  rw [e1, e2] at e
  have i : (∫ x in a'..b', g x) = ((∫ x in a'..b', f x : ℝ) : ℂ) := by
    rw [← intervalIntegral.integral_ofReal]; exact intervalIntegral.integral_congr fun x _ => hfg x
  have s : (((b' - a') / 2 : ℝ) : ℂ) * ∑ j, (G.w j : ℂ) * g (((a' + b') / 2 + (b' - a') / 2 * G.at' j : ℝ) : ℂ) = ((sum12 G a' b' f : ℝ) : ℂ) := by
    unfold sum12; simp only [hfg]; push_cast; rfl
  rw [i, s, ← Complex.ofReal_sub, Complex.norm_real, norm_eq_abs, abs_sub_comm] at e
  exact e

/-- `σ = β - P` at `w`. -/
noncomputable def sigma (k w : ℝ) : ℝ := beta k - k * phi w
/-- `√k e / q` at `w`. -/
noncomputable def rise (k w : ℝ) : ℝ := √k / max 1 (1 / √k) * (exp w - 1)
/-- `Π = 1 + P` at `w`. -/
noncomputable def big (k w : ℝ) : ℝ := 1 + k * phi w

section Shares

variable {G : Rule} {p : Piece} {k P₀ P₁ P₂ a' b' : ℝ} (hk : 0 < k) (h0 : ∀ x, |x - p.v| ≤ p.X → P₀ ≤ k * phi x) (h1 : ∀ w ∈ Icc p.a p.b, P₁ ≤ k * phi w) (h2 : ∀ w ∈ Icc p.a p.b, k * phi w ≤ P₂) (hP : 0 ≤ P₁)

include hk h1 hP in
/-- `M ≥ 1 + P₁`. -/
lemma M_ge : 1 + P₁ ≤ p.M k := by
  have b : p.Box p.a 0 := ⟨by
    have := p.X_ge
    have e : p.a - p.v = -p.ℓ := by unfold Piece.v Piece.ℓ; ring
    rw [e, abs_neg, abs_of_pos p.ℓ_pos]; exact this, by rw [abs_zero]; exact p.Y_nonneg⟩
  have n := Piece.box_P hk b
  have q := h1 p.a (left_mem_Icc.2 p.lt.le)
  simp only [Complex.ofReal_zero, zero_mul, add_zero] at n
  rw [pz_real, Complex.norm_real, norm_of_nonneg (hP.trans q)] at n
  linarith [Piece.Q_le_M (p := p) (k := k)]

include hk h0 h1 h2 hP in
/-- What both parts come to: the error against the least that the integral can be. -/
lemma share_le (ha : p.a ≤ a') (hab : a' < b') (hb : b' ≤ p.b) {f g : ℝ → ℝ} {m : ℕ} (hm : m ≤ 3) {c : ℝ} (hc : c ≤ p.M k / 100) (cg : Continuous g)
    (e : |sum12 G a' b' f - ∫ x in a'..b', f x| ≤ (b' - a') / 2 * (64 / 15 * (p.M k ^ m * exp c * exp (-P₀ + k * exp p.u * min 2 (p.Y ^ 2 / 2))) * (p.rho⁻¹ ^ 24 / (1 - p.rho⁻¹ ^ 2))))
    (low : ∀ w ∈ Icc p.a p.b, (1 + P₁) ^ m * exp (-P₂) ≤ g w) : |sum12 G a' b' f - ∫ x in a'..b', f x| ≤ p.share k P₀ P₁ P₂ * ∫ x in a'..b', g x := by
  have hM := M_ge hk h1 hP
  have hM0 : 0 < p.M k := by linarith
  have q0 : 0 < p.rho⁻¹ := inv_pos.2 p.rho_pos
  have q1 : p.rho⁻¹ < 1 := inv_lt_one_of_one_lt₀ p.one
  have r0 : 0 ≤ p.rho⁻¹ ^ 24 / (1 - p.rho⁻¹ ^ 2) := div_nonneg (by positivity) (by have := pow_lt_one₀ q0.le q1 two_ne_zero; linarith)
  set r := p.rho⁻¹ ^ 24 / (1 - p.rho⁻¹ ^ 2) with hr
  have int : (b' - a') * ((1 + P₁) ^ m * exp (-P₂)) ≤ ∫ x in a'..b', g x := by
    have := intervalIntegral.integral_mono_on (μ := volume) (f := fun _ => (1 + P₁) ^ m * exp (-P₂)) (g := g) hab.le (continuous_const.intervalIntegrable a' b') (cg.intervalIntegrable a' b') fun w hw => low w ⟨ha.trans hw.1, hw.2.trans hb⟩
    rwa [intervalIntegral.integral_const, smul_eq_mul] at this
  have s0 : 0 ≤ p.share k P₀ P₁ P₂ := by unfold Piece.share; rw [← hr]; positivity
  refine e.trans (le_trans ?_ (mul_le_mul_of_nonneg_left int s0))
  unfold Piece.share; rw [← hr]
  set y := k * exp p.u * min 2 (p.Y ^ 2 / 2) with hy
  have t1 : 1 ≤ p.M k / (1 + P₁) := by rw [le_div_iff₀ (by linarith)]; linarith
  have t2 : p.M k ^ m ≤ (p.M k / (1 + P₁)) ^ 3 * (1 + P₁) ^ m := by
    have : p.M k ^ m = (p.M k / (1 + P₁)) ^ m * (1 + P₁) ^ m := by rw [← mul_pow, div_mul_cancel₀ _ (by linarith : (1 + P₁) ≠ 0)]
    rw [this]; exact mul_le_mul_of_nonneg_right (pow_le_pow_right₀ t1 hm) (by positivity)
  have t3 : exp c * exp (-P₀ + y) ≤ exp (y + P₂ - P₀ + p.M k / 100) * exp (-P₂) := by rw [← exp_add, ← exp_add]; exact exp_le_exp.2 (by linarith)
  have t4 := mul_le_mul t2 t3 (by positivity) (by positivity)
  have hd : 0 < b' - a' := by linarith
  calc _ = (b' - a') * (32 / 15 * r) * (p.M k ^ m * (exp c * exp (-P₀ + y))) := by ring
    _ ≤ (b' - a') * (32 / 15 * r) * ((p.M k / (1 + P₁)) ^ 3 * (1 + P₁) ^ m * (exp (y + P₂ - P₀ + p.M k / 100) * exp (-P₂))) := mul_le_mul_of_nonneg_left t4 (by positivity)
    _ = _ := by ring

include hk h0 h1 h2 hP in
/-- **Lemma 3 (i)** of gamma_direct.rst, first part. Over a piece, or a shorter one inside it, the sum for `e^{-P}` times `i` factors `σ` and `j` factors `√k e / q`, `i + j ≤ 2`, is off by at most `ε` times the integral of `Π^{i+j} e^{-P}` over it. -/
theorem piece_products (ha : p.a ≤ a') (hab : a' < b') (hb : b' ≤ p.b) {i j : ℕ} (hij : i + j ≤ 2) :
    |sum12 G a' b' (fun w => sigma k w ^ i * rise k w ^ j * exp (-(k * phi w))) - ∫ w in a'..b', sigma k w ^ i * rise k w ^ j * exp (-(k * phi w))| ≤
      p.share k P₀ P₁ P₂ * ∫ w in a'..b', big k w ^ (i + j) * exp (-(k * phi w)) := by
  have hM := M_ge hk h1 hP
  have hM0 : 0 < p.M k := by linarith
  obtain ⟨b1, b2⟩ := beta_bounds hk
  have cp := continuous_phi
  refine share_le hk h0 h1 h2 hP ha hab hb (m := i + j) (by omega) (c := 0) (by positivity) (by unfold big; fun_prop) ?_ fun w hw => ?_
  · refine sum12_le G p ha hab hb (g := fun z => (beta k - pz k z) ^ i * (((√k / max 1 (1 / √k) : ℝ) : ℂ) * (Complex.exp z - 1)) ^ j * Complex.exp (-pz k z)) ?_ (fun x => ?_) fun x y h => ?_
    · have := differentiable_pz k; fun_prop
    · rw [pz_real]; unfold sigma rise; push_cast; rfl
    · rw [norm_mul, norm_mul, norm_pow, norm_pow, exp_zero, mul_one, pow_add]
      have n1 : ‖(beta k : ℂ) - pz k (x + y * Complex.I)‖ ≤ p.M k := by
        refine (norm_sub_le _ _).trans ?_
        rw [Complex.norm_real, norm_of_nonneg (by linarith)]
        linarith [Piece.box_P hk h, Piece.Q_le_M (p := p) (k := k)]
      have n2 := (Piece.box_F (k := k) h).trans Piece.F_le_M
      have n3 := Piece.box_exp hk h0 h
      gcongr
  · have l := h1 w hw
    have u := h2 w hw
    unfold big
    exact mul_le_mul (pow_le_pow_left₀ (by linarith) (by linarith) _) (exp_le_exp.2 (by linarith)) (exp_pos _).le (pow_nonneg (by linarith) _)

include hk h0 h1 h2 hP in
/-- **Lemma 3 (i)** of gamma_direct.rst, second part. The sum for `h e^{-P}`, `h = Π³ e^{Π / 100}`, is off by at most `ε` times the integral. -/
theorem piece_heavy (ha : p.a ≤ a') (hab : a' < b') (hb : b' ≤ p.b) :
    |sum12 G a' b' (fun w => big k w ^ 3 * exp (big k w / 100) * exp (-(k * phi w))) - ∫ w in a'..b', big k w ^ 3 * exp (big k w / 100) * exp (-(k * phi w))| ≤
      p.share k P₀ P₁ P₂ * ∫ w in a'..b', big k w ^ 3 * exp (big k w / 100) * exp (-(k * phi w)) := by
  have hM := M_ge hk h1 hP
  have hM0 : 0 < p.M k := by linarith
  have cp := continuous_phi
  refine share_le hk h0 h1 h2 hP ha hab hb (m := 3) le_rfl (c := p.M k / 100) le_rfl (by unfold big; fun_prop) ?_ fun w hw => ?_
  · refine sum12_le G p ha hab hb (g := fun z => (1 + pz k z) ^ 3 * Complex.exp ((1 + pz k z) / 100) * Complex.exp (-pz k z)) ?_ (fun x => ?_) fun x y h => ?_
    · have := differentiable_pz k; fun_prop
    · rw [pz_real]; unfold big; push_cast; rfl
    · rw [norm_mul, norm_mul, norm_pow]
      have n1 : ‖1 + pz k (x + y * Complex.I)‖ ≤ p.M k := by
        refine (norm_add_le _ _).trans ?_
        rw [norm_one]; linarith [Piece.box_P hk h, Piece.Q_le_M (p := p) (k := k)]
      have n2 : ‖Complex.exp ((1 + pz k (x + y * Complex.I)) / 100)‖ ≤ exp (p.M k / 100) := by
        rw [Complex.norm_exp]
        refine exp_le_exp.2 ((Complex.re_le_norm _).trans ?_)
        rw [norm_div]
        have : ‖(100 : ℂ)‖ = 100 := by norm_num
        rw [this]; exact div_le_div_of_nonneg_right n1 (by norm_num)
      have n3 := Piece.box_exp hk h0 h
      gcongr
  · have l := h1 w hw
    have u := h2 w hw
    have b0 : 0 ≤ k * phi w := hP.trans l
    unfold big
    have x1 : (1 + P₁) ^ 3 ≤ (1 + k * phi w) ^ 3 := pow_le_pow_left₀ (by linarith) (by linarith) _
    have x2 : 1 ≤ exp ((1 + k * phi w) / 100) := one_le_exp_iff.2 (by positivity)
    refine mul_le_mul (x1.trans (le_mul_of_one_le_right (by positivity) x2)) (exp_le_exp.2 (by linarith)) (exp_pos _).le (by positivity)

end Shares

end Surpyval.GammaDirectPieces

#print axioms Surpyval.GammaDirectPieces.piece_products
#print axioms Surpyval.GammaDirectPieces.piece_heavy
