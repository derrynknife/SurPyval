import SurpyvalProofs.GammaBetaGompertzBends

/-!
# The second derivatives of a Gamma's rows

Lemma 7 of `docs/proofs/gamma_beta_gompertz.rst`: at a shape `k`, how small the size of the second derivative of a row's term in the log of the rate can get while that log moves by at most `δ`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzBends

open GammaDirectLaw

variable {k y e δ : ℝ}

/-! ## A running unit and one found failed -/

lemma late_mono (hk : 0 < k) : Monotone (late k) := monotone_of_deriv_nonneg (fun v => (late_slope hk v).differentiableAt) fun v => by
  rw [(late_slope hk v).deriv]; exact (mul_pos (late_pos hk v) (left_pos hk v)).le

/-- The page's: `A` falls by at most the factor `e^{-δ max(k, 1)}`. -/
lemma late_move (hk : 0 < k) (he : |e| ≤ δ) : late k y * exp (-(δ * max k 1)) ≤ late k (y + e) := by
  have p := late_pos hk y
  have M0 : 0 < max k 1 := lt_max_of_lt_right one_pos
  obtain ⟨h1, h2⟩ := abs_le.1 he
  rcases le_total 0 e with h | h
  · have a := late_mono hk (by linarith : y ≤ y + e)
    have b : exp (-(δ * max k 1)) ≤ 1 := exp_le_one_iff.2 (by have := mul_nonneg (h.trans h2) M0.le; linarith)
    nlinarith
  · have d : ∀ v, HasDerivAt (fun v => late k v * exp (-(max k 1 * v))) (late k v * exp (-(max k 1 * v)) * (left k v - max k 1)) v := fun v =>
      ((late_slope hk v).mul (((hasDerivAt_id v).const_mul (max k 1)).neg.exp)).congr_deriv (by simp only [id, Pi.neg_apply]; ring)
    have anti : Antitone fun v => late k v * exp (-(max k 1 * v)) := antitone_of_deriv_nonpos (fun v => (d v).differentiableAt) fun v => by
      rw [(d v).deriv]; exact mul_nonpos_of_nonneg_of_nonpos (mul_pos (late_pos hk v) (exp_pos _)).le (by linarith [left_le hk v])
    have a := mul_le_mul_of_nonneg_right (anti (by linarith : y + e ≤ y)) (exp_pos (max k 1 * (y + e))).le
    simp only at a
    rw [mul_assoc, mul_assoc, ← exp_add, ← exp_add, show -(max k 1 * y) + max k 1 * (y + e) = max k 1 * e by ring, show -(max k 1 * (y + e)) + max k 1 * (y + e) = 0 by ring, exp_zero, mul_one] at a
    refine le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) p.le) a
    nlinarith

lemma left_move (hk : 0 < k) (he : |e| ≤ δ) : (1 ≤ k → max (left k y - exp y * (exp δ - 1)) 1 ≤ left k (y + e)) ∧ (k ≤ 1 → max (left k y * exp (-(δ * late k y))) k ≤ left k (y + e)) := by
  obtain ⟨h1, h2⟩ := abs_le.1 he
  have δ0 : 0 ≤ δ := (abs_nonneg e).trans he
  constructor <;> intro h
  · refine max_le ?_ ((left_between hk _).1 h).1
    rcases le_total 0 e with q | q
    · have d : ∀ v, HasDerivAt (fun v => left k v + exp v) (late k v * left k v - exp v + exp v) v := fun v => (left_slope hk v).add (hasDerivAt_exp v)
      have mono : Monotone fun v => left k v + exp v := monotone_of_deriv_nonneg (fun v => (d v).differentiableAt) fun v => by
        rw [(d v).deriv]; have := mul_pos (late_pos hk v) (left_pos hk v); linarith
      have a := mono (by linarith : y ≤ y + e)
      simp only at a
      have b : exp (y + e) ≤ exp y * exp δ := by rw [← exp_add]; exact exp_le_exp.2 (by linarith)
      nlinarith
    · have anti : Antitone (left k) := antitone_of_deriv_nonpos (fun v => (left_slope hk v).differentiableAt) fun v => by
        rw [(left_slope hk v).deriv]; linarith [(left_way hk v).1 h]
      have a := anti (by linarith : y + e ≤ y)
      have := mul_nonneg (exp_pos y).le (by linarith [one_le_exp δ0] : 0 ≤ exp δ - 1)
      linarith
  · refine max_le ?_ ((left_between hk _).2 h).1
    have q0 := left_pos hk y
    have A0 := late_pos hk y
    rcases le_total 0 e with q | q
    · have mono : Monotone (left k) := monotone_of_deriv_nonneg (fun v => (left_slope hk v).differentiableAt) fun v => by
        rw [(left_slope hk v).deriv]; linarith [(left_way hk v).2 h]
      have a := mono (by linarith : y ≤ y + e)
      have b : exp (-(δ * late k y)) ≤ 1 := exp_le_one_iff.2 (by have := mul_nonneg δ0 A0.le; linarith)
      nlinarith
    · set A := late k y
      have d : ∀ v, HasDerivAt (fun v => left k v * exp (-(A * v))) (exp (-(A * v)) * (late k v * left k v - exp v - A * left k v)) v := fun v =>
        ((left_slope hk v).mul (((hasDerivAt_id v).const_mul A).neg.exp)).congr_deriv (by simp only [id, Pi.neg_apply]; ring)
      have anti : AntitoneOn (fun v => left k v * exp (-(A * v))) (Iic y) := antitoneOn_of_deriv_nonpos (convex_Iic y) (fun v _ => (d v).continuousAt.continuousWithinAt) (fun v _ => (d v).differentiableAt.differentiableWithinAt) fun v hv => by
        rw [interior_Iic] at hv
        rw [(d v).deriv]
        have := mul_le_mul_of_nonneg_right (late_mono hk (le_of_lt hv)) (left_pos hk v).le
        exact mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (by linarith [exp_pos v])
      have a := mul_le_mul_of_nonneg_right (anti (mem_Iic.2 (by linarith : y + e ≤ y)) (mem_Iic.2 le_rfl) (by linarith)) (exp_pos (A * (y + e))).le
      simp only at a
      rw [mul_assoc, mul_assoc, ← exp_add, ← exp_add, show -(A * y) + A * (y + e) = A * e by ring, show -(A * (y + e)) + A * (y + e) = 0 by ring, exp_zero, mul_one] at a
      refine le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) q0.le) a
      nlinarith

lemma soon_move (hk : 0 < k) (he : |e| ≤ δ) : soon k y * exp (-(δ * (exp y * exp δ))) ≤ soon k (y + e) := by
  obtain ⟨h1, h2⟩ := abs_le.1 he
  have δ0 : 0 ≤ δ := (abs_nonneg e).trans he
  have p := soon_pos hk y
  set Z := exp y * exp δ with hZ
  have Z0 : 0 < Z := by positivity
  clear_value Z
  rcases le_total 0 e with q | q
  · have d : ∀ v, HasDerivAt (fun v => soon k v * exp (Z * v)) (soon k v * exp (Z * v) * (Z - gone k v)) v := fun v =>
      ((soon_slope hk v).mul (((hasDerivAt_id v).const_mul Z).exp)).congr_deriv (by simp only [id]; ring)
    have mono : MonotoneOn (fun v => soon k v * exp (Z * v)) (Iic (y + δ)) := monotoneOn_of_deriv_nonneg (convex_Iic _) (fun v _ => (d v).continuousAt.continuousWithinAt) (fun v _ => (d v).differentiableAt.differentiableWithinAt) fun v hv => by
      rw [interior_Iic] at hv
      rw [(d v).deriv]
      have : exp v ≤ Z := by rw [hZ, ← exp_add]; exact exp_le_exp.2 (le_of_lt hv)
      exact mul_nonneg (mul_pos (soon_pos hk v) (exp_pos _)).le (by linarith [(gone_between hk v).2])
    have a := mul_le_mul_of_nonneg_right (mono (mem_Iic.2 (by linarith : y ≤ y + δ)) (mem_Iic.2 (by linarith : y + e ≤ y + δ)) (by linarith)) (exp_pos (-(Z * (y + e)))).le
    simp only at a
    rw [mul_assoc, mul_assoc, ← exp_add, ← exp_add, show Z * y + -(Z * (y + e)) = -(Z * e) by ring, show Z * (y + e) + -(Z * (y + e)) = 0 by ring, exp_zero, mul_one] at a
    refine le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) p.le) a
    nlinarith
  · have anti : Antitone (soon k) := antitone_of_deriv_nonpos (fun v => (soon_slope hk v).differentiableAt) fun v => by
      rw [(soon_slope hk v).deriv]; have := mul_pos (soon_pos hk v) (gone_between hk v).1; linarith
    have a := anti (by linarith : y + e ≤ y)
    have b : exp (-(δ * Z)) ≤ 1 := exp_le_one_iff.2 (by have := mul_nonneg δ0 Z0.le; linarith)
    nlinarith

lemma gone_move (hk : 0 < k) (he : |e| ≤ δ) : gone k y - exp y * (1 - exp (-δ)) ≤ gone k (y + e) := by
  obtain ⟨h1, h2⟩ := abs_le.1 he
  have δ0 : 0 ≤ δ := (abs_nonneg e).trans he
  rcases le_total 0 e with q | q
  · have mono : Monotone (gone k) := monotone_of_deriv_nonneg (fun v => (gone_slope hk v).differentiableAt) fun v => by
      rw [(gone_slope hk v).deriv]; linarith [gone_way hk v]
    have a := mono (by linarith : y ≤ y + e)
    have b : exp (-δ) ≤ 1 := exp_le_one_iff.2 (by linarith)
    have := mul_nonneg (exp_pos y).le (sub_nonneg.2 b)
    linarith
  · have d : ∀ v, HasDerivAt (fun v => gone k v - exp v) (exp v - soon k v * gone k v - exp v) v := fun v => (gone_slope hk v).sub (hasDerivAt_exp v)
    have anti : Antitone fun v => gone k v - exp v := antitone_of_deriv_nonpos (fun v => (d v).differentiableAt) fun v => by
      rw [(d v).deriv]; have := mul_pos (soon_pos hk v) (gone_between hk v).1; linarith
    have a := anti (by linarith : y + e ≤ y)
    simp only at a
    have b : exp y * exp (-δ) ≤ exp (y + e) := by rw [← exp_add]; exact exp_le_exp.2 (by linarith)
    nlinarith

/-! ## An interval -/

/-- The `j`-th moment of `U` over the interval from `a` to `b` of `log U`, but for `Γ(k)`. -/
noncomputable def moment (k : ℝ) (j : ℕ) (a b : ℝ) : ℝ := sooner (k + j) b - sooner (k + j) a

lemma moment_eq (hk : 0 < k) (j : ℕ) {a b : ℝ} (hab : a ≤ b) : moment k j a b = ∫ v in Ioc a b, exp v ^ j * dens k v := by
  have hj : 0 < k + j := by positivity
  unfold moment
  have := GeneralSpread.upTo_diff (dens_int hj) hab
  unfold GeneralSpread.upTo at this
  unfold sooner; rw [this]
  refine integral_congr_ae (Eventually.of_forall fun v => ?_)
  simp only [dens]; rw [← exp_natCast_mul, ← exp_add]; congr 1; ring

/-- As the interval moves on the log scale. -/
lemma moment_slope (hk : 0 < k) (j : ℕ) (a b e : ℝ) : HasDerivAt (fun e => moment k j (a + e) (b + e)) ((k + j) * moment k j (a + e) (b + e) - moment k (j + 1) (a + e) (b + e)) e := by
  have hj : 0 < k + j := by positivity
  have t : ∀ c, HasDerivAt (fun e => c + e) 1 e := fun c => (hasDerivAt_id e).const_add c
  have s : ∀ c, HasDerivAt (fun e => sooner (k + j) (c + e)) (dens (k + j) (c + e)) e := fun c => by
    have := (sooner_slope hj (c + e)).comp e (t c); rwa [mul_one] at this
  refine ((s b).sub (s a)).congr_deriv ?_
  -- `h(K) - K (chance) + (chance of the next shape)` is constant
  have c : ∀ v, HasDerivAt (fun v => dens (k + j) v - (k + j) * sooner (k + j) v + sooner (k + j + 1) v) 0 v := fun v => by
    refine (((dens_slope (k + j) v).sub ((sooner_slope hj v).const_mul (k + j))).add (sooner_slope (by linarith) v)).congr_deriv ?_
    rw [← dens_up]; ring
  have k' := is_const_of_deriv_eq_zero (fun v => (c v).differentiableAt) (fun v => (c v).deriv) (b + e) (a + e)
  unfold moment; push_cast; rw [← add_assoc]; linarith

lemma moment_pos (hk : 0 < k) (j : ℕ) {a b : ℝ} (hab : a < b) : 0 < moment k j a b := by
  have hj : 0 < k + j := by positivity
  have mono : StrictMono (sooner (k + j)) := strictMono_of_deriv_pos fun v => by rw [(sooner_slope hj v).deriv]; exact dens_pos _ _
  exact sub_pos.2 (mono hab)

/-- `E(U) - Var(U)` in the interval. -/
noncomputable def inside (k a b : ℝ) : ℝ := moment k 1 a b / moment k 0 a b - (moment k 2 a b / moment k 0 a b - (moment k 1 a b / moment k 0 a b) ^ 2)

/-- A polynomial of `U` that is not below 0 in the interval has no mean below 0. -/
lemma moment_sign (hk : 0 < k) {a b : ℝ} (hab : a < b) (c₀ c₁ c₂ c₃ : ℝ) (h : ∀ u, exp a ≤ u → u ≤ exp b → 0 ≤ c₀ + c₁ * u + c₂ * u ^ 2 + c₃ * u ^ 3) :
    0 ≤ c₀ + c₁ * (moment k 1 a b / moment k 0 a b) + c₂ * (moment k 2 a b / moment k 0 a b) + c₃ * (moment k 3 a b / moment k 0 a b) := by
  have i : ∀ j : ℕ, IntegrableOn (fun v => exp v ^ j * dens k v) (Ioc a b) := fun j => ((by have := dens_cont k; fun_prop : Continuous fun v => exp v ^ j * dens k v).integrableOn_Icc).mono_set Ioc_subset_Icc_self
  have p := moment_pos hk 0 hab
  have s : 0 ≤ ∫ v in Ioc a b, (c₀ * (exp v ^ 0 * dens k v) + c₁ * (exp v ^ 1 * dens k v) + c₂ * (exp v ^ 2 * dens k v) + c₃ * (exp v ^ 3 * dens k v)) := by
    refine setIntegral_nonneg measurableSet_Ioc fun v hv => ?_
    have := mul_nonneg (h (exp v) (exp_le_exp.2 hv.1.le) (exp_le_exp.2 hv.2)) (dens_pos k v).le
    calc 0 ≤ _ := this
      _ = _ := by ring
  have e1 := integral_add ((i 0).const_mul c₀) ((i 1).const_mul c₁)
  have e2 := integral_add (((i 0).const_mul c₀).add ((i 1).const_mul c₁)) ((i 2).const_mul c₂)
  have e3 := integral_add ((((i 0).const_mul c₀).add ((i 1).const_mul c₁)).add ((i 2).const_mul c₂)) ((i 3).const_mul c₃)
  simp only [Pi.add_apply] at e1 e2 e3
  rw [e3, e2, e1, integral_const_mul, integral_const_mul, integral_const_mul, integral_const_mul, ← moment_eq hk 0 hab.le, ← moment_eq hk 1 hab.le, ← moment_eq hk 2 hab.le, ← moment_eq hk 3 hab.le] at s
  have := div_nonneg s p.le
  calc 0 ≤ _ := this
    _ = _ := by field_simp

/-- The mean and the mean square, as the interval moves. -/
lemma means_slope (hk : 0 < k) {a b : ℝ} (hab : a < b) (e : ℝ) : HasDerivAt (fun e => moment k 1 (a + e) (b + e) / moment k 0 (a + e) (b + e)) (inside k (a + e) (b + e)) e ∧
    HasDerivAt (fun e => moment k 2 (a + e) (b + e) / moment k 0 (a + e) (b + e)) (2 * (moment k 2 (a + e) (b + e) / moment k 0 (a + e) (b + e)) + moment k 1 (a + e) (b + e) / moment k 0 (a + e) (b + e) * (moment k 2 (a + e) (b + e) / moment k 0 (a + e) (b + e)) - moment k 3 (a + e) (b + e) / moment k 0 (a + e) (b + e)) e := by
  have p := (moment_pos hk 0 (by linarith : a + e < b + e)).ne'
  have d := fun j => moment_slope hk j a b e
  constructor
  · refine ((d 1).div (d 0) p).congr_deriv ?_
    unfold inside
    simp only [Nat.reduceAdd, Nat.cast_one, Nat.cast_zero, add_zero]
    generalize moment k 0 (a + e) (b + e) = M0 at *
    generalize moment k 1 (a + e) (b + e) = M1
    generalize moment k 2 (a + e) (b + e) = M2
    field_simp; ring
  · refine ((d 2).div (d 0) p).congr_deriv ?_
    simp only [Nat.reduceAdd, Nat.cast_ofNat, Nat.cast_zero, add_zero]
    generalize moment k 0 (a + e) (b + e) = M0 at *
    generalize moment k 1 (a + e) (b + e) = M1
    generalize moment k 2 (a + e) (b + e) = M2
    generalize moment k 3 (a + e) (b + e) = M3
    field_simp; ring

/-- The log of the chance of the interval, as it moves: its slope is `k` less the mean. -/
lemma chance_slope (hk : 0 < k) {a b : ℝ} (hab : a < b) (e : ℝ) : HasDerivAt (fun e => log (moment k 0 (a + e) (b + e))) (k - moment k 1 (a + e) (b + e) / moment k 0 (a + e) (b + e)) e := by
  have p := (moment_pos hk 0 (by linarith : a + e < b + e)).ne'
  refine ((moment_slope hk 0 a b e).log p).congr_deriv ?_
  simp only [Nat.cast_zero, add_zero, zero_add]; field_simp

lemma inside_nonneg (hk : 0 < k) {a b : ℝ} (hab : a < b) (e : ℝ) : 0 ≤ inside k (a + e) (b + e) := by
  have G := Gamma_pos_of_pos hk
  have K := GeneralLogConcave.LogConcaveLaw.log_range_concave (GeneralLogConcave.log_gamma_law hk)
  have form : ∀ c, ∫ u in Iic c, exp (k * u - exp u) / Gamma k = sooner k c / Gamma k := fun c => by rw [integral_div]; rfl
  have conc : ConcaveOn ℝ univ fun e => log (moment k 0 (a + e) (b + e)) := by
    refine ⟨convex_univ, fun x _ z _ α β hα hβ hαβ => ?_⟩
    have := K.2 (x := (a + x, b + x)) (by change a + x < b + x; linarith) (y := (a + z, b + z)) (by change a + z < b + z; linarith) hα hβ hαβ
    simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, form, ← sub_div] at this
    have q : ∀ v, 0 < sooner k (b + v) - sooner k (a + v) := fun v => by have := moment_pos hk 0 (by linarith : a + v < b + v); unfold moment at this; simpa using this
    have e1 : α * (a + x) + β * (a + z) = a + (α * x + β * z) := by linear_combination a * hαβ
    have e2 : α * (b + x) + β * (b + z) = b + (α * x + β * z) := by linear_combination b * hαβ
    rw [e1, e2, log_div (q x).ne' G.ne', log_div (q z).ne' G.ne', log_div (q _).ne' G.ne'] at this
    simp only [moment, Nat.cast_zero, add_zero, smul_eq_mul]
    have : log (Gamma k) = α * log (Gamma k) + β * log (Gamma k) := by rw [← add_mul, hαβ, one_mul]
    linarith
  have anti := conc.antitoneOn_deriv fun e _ => (chance_slope hk hab e).differentiableAt
  have mono : Monotone fun e => moment k 1 (a + e) (b + e) / moment k 0 (a + e) (b + e) := fun x z h => by
    have := anti (mem_univ x) (mem_univ z) h
    rw [(chance_slope hk hab x).deriv, (chance_slope hk hab z).deriv] at this
    simp only; linarith
  have := mono.deriv_nonneg (x := e)
  rwa [(means_slope hk hab e).1.deriv] at this

/-- `E(U) - Var(U)` is not below 0, and as the interval moves it changes at a rate of at most itself and `(2 + ω) ω² / 4`, `ω` the width of the interval. -/
lemma inside_rate (hk : 0 < k) {a b : ℝ} (hab : a < b) {ω : ℝ} (e : ℝ) (hω : exp (b + e) - exp (a + e) ≤ ω) : 0 ≤ inside k (a + e) (b + e) ∧ ∃ w, HasDerivAt (fun e => inside k (a + e) (b + e)) w e ∧ |w| ≤ inside k (a + e) (b + e) + (2 + ω) * ω ^ 2 / 4 := by
  have hab' : a + e < b + e := by linarith
  have p := moment_pos hk 0 hab'
  obtain ⟨D1, D2⟩ := means_slope hk hab e
  have W0 := inside_nonneg hk hab e
  set A := a + e with hA
  set B := b + e with hB
  set E1 := moment k 1 A B / moment k 0 A B with hE1
  set E2 := moment k 2 A B / moment k 0 A B with hE2
  set E3 := moment k 3 A B / moment k 0 A B with hE3
  set V := E2 - E1 ^ 2 with hV
  set κ := E3 - 3 * E1 * E2 + 2 * E1 ^ 3 with hκ
  have lt : exp A < exp B := exp_lt_exp.2 hab'
  have pA := exp_pos A
  -- what the interval says of the moments
  have sg := fun c₀ c₁ c₂ c₃ h => moment_sign hk hab' c₀ c₁ c₂ c₃ h
  have mean1 := sg (-exp A) 1 0 0 fun u h1 h2 => by linarith
  have mean2 := sg (exp B) (-1) 0 0 fun u h1 h2 => by linarith
  have var0 := sg (E1 ^ 2) (-2 * E1) 1 0 fun u h1 h2 => by nlinarith [sq_nonneg (u - E1)]
  have var1 := sg (-(exp A * exp B)) (exp A + exp B) (-1) 0 fun u h1 h2 => by nlinarith [mul_nonneg (sub_nonneg.2 h1) (sub_nonneg.2 h2)]
  rw [← hE1, ← hE2, ← hE3] at mean1 mean2 var0 var1
  have wide : 0 < ω := by linarith
  have third1 := sg (E1 ^ 2 * (ω - E1)) (-2 * E1 * (ω - E1) + E1 ^ 2) (ω - 3 * E1) 1 fun u h1 h2 => by
    have : 0 ≤ (u - E1) ^ 2 * (ω + (u - E1)) := mul_nonneg (sq_nonneg _) (by linarith)
    nlinarith
  have third2 := sg (E1 ^ 2 * (ω + E1)) (-2 * E1 * (ω + E1) - E1 ^ 2) (ω + 3 * E1) (-1) fun u h1 h2 => by
    have : 0 ≤ (u - E1) ^ 2 * (ω - (u - E1)) := mul_nonneg (sq_nonneg _) (by linarith)
    nlinarith
  rw [← hE1, ← hE2, ← hE3] at third1 third2
  have V0 : 0 ≤ V := by rw [hV]; nlinarith
  have V1 : V ≤ ω ^ 2 / 4 := by
    have : V ≤ (E1 - exp A) * (exp B - E1) := by rw [hV]; nlinarith
    nlinarith [sq_nonneg ((E1 - exp A) - (exp B - E1))]
  have K1 : -(ω * V) ≤ κ := by rw [hκ, hV]; nlinarith
  have K2 : κ ≤ ω * V := by rw [hκ, hV]; nlinarith
  have form : inside k A B = E1 - V := by unfold inside; rw [← hE1, ← hE2]
  refine ⟨W0, E1 - V - 2 * V + κ, ?_, ?_⟩
  · refine (D1.sub (D2.sub (D1.pow 2))).congr_deriv ?_
    rw [form]
    push_cast
    rw [hκ, hV]; ring
  · rw [form, abs_le]
    rw [form] at W0
    have : ω * V ≤ ω * (ω ^ 2 / 4) := mul_le_mul_of_nonneg_left V1 wide.le
    constructor <;> nlinarith

/-- So over a move of at most `δ` it stays above `W e^{-δ} - (2 + ω) ω² / 4 (1 - e^{-δ})`. -/
lemma inside_move (hk : 0 < k) {a b : ℝ} (hab : a < b) (he : |e| ≤ δ) :
    inside k a b * exp (-δ) - (2 + (exp b - exp a) * exp δ) * ((exp b - exp a) * exp δ) ^ 2 / 4 * (1 - exp (-δ)) ≤ inside k (a + e) (b + e) := by
  have δ0 : 0 ≤ δ := (abs_nonneg e).trans he
  have lt : 0 < exp b - exp a := sub_pos.2 (exp_lt_exp.2 hab)
  set ω := (exp b - exp a) * exp δ with hω
  have ω0 : 0 < ω := by positivity
  set C := (2 + ω) * ω ^ 2 / 4 with hC
  have C0 : 0 < C := by positivity
  have wide : ∀ v, v ≤ δ → exp (b + v) - exp (a + v) ≤ ω := fun v hv => by
    rw [exp_add, exp_add, ← sub_mul]; exact mul_le_mul_of_nonneg_left (exp_le_exp.2 hv) lt.le
  have rate := fun v (hv : v ≤ δ) => inside_rate hk hab v (wide v hv)
  choose! w dw bw using fun v (hv : v ≤ δ) => (rate v hv).2
  obtain ⟨h1, h2⟩ := abs_le.1 he
  have start : inside k (a + 0) (b + 0) = inside k a b := by rw [add_zero, add_zero]
  have W0 : 0 ≤ inside k a b := by rw [← start]; exact (rate 0 δ0).1
  -- `(W + C) e^v` rises, `(W + C) e^{-v}` falls
  have goal : (inside k a b + C) * exp (-δ) ≤ inside k (a + e) (b + e) + C := by
    rcases le_total 0 e with q | q
    · have d : ∀ v ∈ Iio δ, HasDerivAt (fun v => (inside k (a + v) (b + v) + C) * exp v) ((w v + (inside k (a + v) (b + v) + C)) * exp v) v := fun v hv =>
        (((dw v (le_of_lt hv)).add_const C).mul (hasDerivAt_exp v)).congr_deriv (by ring)
      have cont : ContinuousOn (fun v => (inside k (a + v) (b + v) + C) * exp v) (Iic δ) := fun v hv => (((dw v hv).add_const C).mul (hasDerivAt_exp v)).continuousAt.continuousWithinAt
      have mono : MonotoneOn (fun v => (inside k (a + v) (b + v) + C) * exp v) (Iic δ) := monotoneOn_of_deriv_nonneg (convex_Iic δ) cont (fun v hv => by rw [interior_Iic] at hv; exact (d v hv).differentiableAt.differentiableWithinAt) fun v hv => by
        rw [interior_Iic] at hv; rw [(d v hv).deriv]
        exact mul_nonneg (by linarith [(abs_le.1 (bw v (le_of_lt hv))).1]) (exp_pos v).le
      have a1 := mul_le_mul_of_nonneg_right (mono (mem_Iic.2 δ0) (mem_Iic.2 h2) q) (exp_pos (-e)).le
      simp only [exp_zero, mul_one, start] at a1
      rw [mul_assoc, ← exp_add, add_neg_cancel, exp_zero, mul_one] at a1
      exact le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 (by linarith)) (by linarith)) a1
    · have d : ∀ v ∈ Iio δ, HasDerivAt (fun v => (inside k (a + v) (b + v) + C) * exp (-v)) ((w v - (inside k (a + v) (b + v) + C)) * exp (-v)) v := fun v hv =>
        (((dw v (le_of_lt hv)).add_const C).mul (hasDerivAt_neg v).exp).congr_deriv (by ring)
      have cont : ContinuousOn (fun v => (inside k (a + v) (b + v) + C) * exp (-v)) (Iic δ) := fun v hv => (((dw v hv).add_const C).mul (hasDerivAt_neg v).exp).continuousAt.continuousWithinAt
      have anti : AntitoneOn (fun v => (inside k (a + v) (b + v) + C) * exp (-v)) (Iic δ) := antitoneOn_of_deriv_nonpos (convex_Iic δ) cont (fun v hv => by rw [interior_Iic] at hv; exact (d v hv).differentiableAt.differentiableWithinAt) fun v hv => by
        rw [interior_Iic] at hv; rw [(d v hv).deriv]
        exact mul_nonpos_of_nonpos_of_nonneg (by linarith [(abs_le.1 (bw v (le_of_lt hv))).2]) (exp_pos _).le
      have a1 := mul_le_mul_of_nonneg_right (anti (mem_Iic.2 h2) (mem_Iic.2 δ0) q) (exp_pos e).le
      simp only [neg_zero, exp_zero, mul_one, start] at a1
      rw [mul_assoc, ← exp_add, neg_add_cancel, exp_zero, mul_one] at a1
      exact le_trans (mul_le_mul_of_nonneg_left (exp_le_exp.2 (by linarith)) (by linarith)) a1
  linarith

end Surpyval.GammaBetaGompertzBends
