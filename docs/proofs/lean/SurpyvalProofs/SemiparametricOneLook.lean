import Mathlib

/-!
# Proportional odds: a ceiling from one point

The part of Theorem 8 of `docs/proofs/semiparametric.rst` that does not hang on the data. `ell` is a sum of `a i * S i x - c i * log (1 + exp (S i x))` and of `D k * log (1 - exp (-W k x))`, with
`S i` and `W k` linear in the parameters `x`, where all `W k x` are above 0. That the likelihood of `ProportionalOdds` is one is shown in `SemiparametricOdds.lean`.

* `one_look_ceiling`: if the length `lam` of the Newton step is below `0.67 t₀`, nothing is more than `lam ^ 2 / 1.34` above the fit.
-/

open Real Finset

namespace Surpyval.SemiparametricOneLook

/-! ## The two functions of one number -/

/-- `exp s / (1 + exp s)`. -/
noncomputable def lo (s : ℝ) : ℝ := exp s / (1 + exp s)

/-- `1 / (exp w - 1)`. -/
noncomputable def bo (w : ℝ) : ℝ := 1 / (exp w - 1)

lemma lo_pos (s : ℝ) : 0 < lo s ∧ lo s < 1 := by
  have := exp_pos s
  exact ⟨by unfold lo; positivity, by unfold lo; rw [div_lt_one (by positivity)]; linarith⟩

lemma bo_pos {w : ℝ} (hw : 0 < w) : 0 < bo w := by
  have := sub_pos.2 (one_lt_exp_iff.2 hw); unfold bo; positivity

lemma deriv_log1 (s : ℝ) : HasDerivAt (fun s => log (1 + exp s)) (lo s) s :=
  ((hasDerivAt_exp s).const_add 1).log (by positivity)

lemma deriv_lo (s : ℝ) : HasDerivAt lo (lo s * (1 - lo s)) s := by
  have h : 1 + exp s ≠ 0 := by positivity
  refine ((hasDerivAt_exp s).div ((hasDerivAt_exp s).const_add 1) h).congr_deriv ?_
  unfold lo; field_simp
  try ring

lemma deriv_log2 {w : ℝ} (hw : 0 < w) : HasDerivAt (fun w => log (1 - exp (-w))) (bo w) w := by
  have h1 : exp (-w) < 1 := by rw [← exp_zero]; exact exp_lt_exp.2 (by linarith)
  have h2 := sub_pos.2 (one_lt_exp_iff.2 hw)
  refine ((((hasDerivAt_neg w).exp).const_sub 1).log (sub_pos.2 h1).ne').congr_deriv ?_
  have h3 : 1 - exp (-w) ≠ 0 := (sub_pos.2 h1).ne'
  have h4 := exp_pos w
  rw [bo, div_eq_div_iff h3 h2.ne']
  rw [Real.exp_neg]; field_simp

lemma deriv_bo {w : ℝ} (hw : 0 < w) : HasDerivAt bo (-(bo w * (1 + bo w))) w := by
  have h2 := sub_pos.2 (one_lt_exp_iff.2 hw)
  refine ((hasDerivAt_const w (1:ℝ)).div ((hasDerivAt_exp w).sub_const 1) h2.ne').congr_deriv ?_
  unfold bo; field_simp; ring

/-! ## On a line -/

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- Minus the second derivative along a line on which `s i` and `w k` have the slopes `u i` and `v k`. -/
noncomputable def bend (c : ι → ℝ) (D : κ → ℝ) (s u : ι → ℝ) (w v : κ → ℝ) (t : ℝ) : ℝ :=
  ∑ i, c i * (lo (s i + u i * t) * (1 - lo (s i + u i * t))) * u i ^ 2 + ∑ k, D k * (bo (w k + v k * t) * (1 + bo (w k + v k * t))) * v k ^ 2

/-- What bends does so slowly: if `bend` is 1 at the start, it stays above `0.67` up to `t₀ = 0.2 / max R C`. -/
lemma bend_stays {c : ι → ℝ} {D : κ → ℝ} {s u : ι → ℝ} {w v : κ → ℝ} (hc : ∀ i, 0 ≤ c i) (hD : ∀ k, 0 < D k) {R C : ℝ} (hR : 0 < R) (hC : 0 ≤ C) (hu : ∀ i, |u i| ≤ R) (hv : ∀ k, |v k| ≤ R)
    (hCD : ∀ k, 2 / √(D k) ≤ C) (h1 : bend c D s u w v 0 = 1) {T : ℝ} (hw : ∀ t ∈ Set.Icc 0 T, ∀ k, 0 < w k + v k * t) {t : ℝ} (ht : t ∈ Set.Icc 0 T) (h0 : t ≤ 0.2 / max R C) :
    0.67 < bend c D s u w v t := by
  set y := bend c D s u w v with hy
  -- it is above 0
  have pos : ∀ t ∈ Set.Icc 0 T, 0 < y t := fun t ht => by
    have a1 : ∀ i, 0 ≤ c i * (lo (s i + u i * t) * (1 - lo (s i + u i * t))) * u i ^ 2 := fun i => by
      have := lo_pos (s i + u i * t); exact mul_nonneg (mul_nonneg (hc i) (mul_nonneg this.1.le (by linarith))) (sq_nonneg _)
    have a2 : ∀ k, 0 ≤ D k * (bo (w k + v k * t) * (1 + bo (w k + v k * t))) * v k ^ 2 := fun k => by
      have := bo_pos (hw t ht k); have := hD k; positivity
    refine lt_of_le_of_ne (add_nonneg (Finset.sum_nonneg fun i _ => a1 i) (sum_nonneg fun k _ => a2 k)) fun e => ?_
    have e' := (add_eq_zero_iff_of_nonneg (Finset.sum_nonneg fun i _ => a1 i) (sum_nonneg fun k _ => a2 k)).1 e.symm
    have b1 := (sum_eq_zero_iff_of_nonneg fun i _ => a1 i).1 e'.1
    have b2 := (sum_eq_zero_iff_of_nonneg fun k _ => a2 k).1 e'.2
    have z : y 0 = 0 := by
      rw [hy, bend, sum_eq_zero, sum_eq_zero, add_zero]
      · intro k hk
        have := b2 k hk
        have p1 := bo_pos (hw t ht k); have p2 := hD k
        have : v k ^ 2 = 0 := by
          rcases mul_eq_zero.1 this with h | h
          · exact absurd h (by positivity)
          · exact h
        rw [this, mul_zero]
      · intro i hi
        rcases mul_eq_zero.1 (b1 i hi) with h | h
        · rcases mul_eq_zero.1 h with h | h
          · rw [h]; simp
          · have p1 := lo_pos (s i + u i * t)
            exact absurd h (mul_pos p1.1 (by linarith)).ne'
        · rw [h, mul_zero]
    rw [z] at h1; exact zero_ne_one h1
  -- its slope
  have slope : ∀ t ∈ Set.Icc 0 T, ∃ y', HasDerivAt y y' t ∧ -(R * y t + C * (y t * √(y t))) ≤ y' := fun t ht => by
    set l := fun i => lo (s i + u i * t)
    set b := fun k => bo (w k + v k * t)
    have hs : ∀ i, HasDerivAt (fun t => s i + u i * t) (u i) t := fun i => by simpa using ((hasDerivAt_id t).const_mul (u i)).const_add (s i)
    have hww : ∀ k, HasDerivAt (fun t => w k + v k * t) (v k) t := fun k => by simpa using ((hasDerivAt_id t).const_mul (v k)).const_add (w k)
    have d1 : ∀ i, HasDerivAt (fun t => c i * (lo (s i + u i * t) * (1 - lo (s i + u i * t))) * u i ^ 2) (c i * (l i * (1 - l i)) * u i ^ 2 * ((1 - 2 * l i) * u i)) t := fun i => by
      have h := (deriv_lo (s i + u i * t)).comp t (hs i)
      exact (((h.mul (h.const_sub 1)).const_mul (c i)).mul_const (u i ^ 2)).congr_deriv (by simp only [l, Function.comp_apply]; ring)
    have d2 : ∀ k, HasDerivAt (fun t => D k * (bo (w k + v k * t) * (1 + bo (w k + v k * t))) * v k ^ 2) (-(D k * (b k * (1 + b k)) * v k ^ 2 * ((1 + 2 * b k) * v k))) t := fun k => by
      have h := (deriv_bo (hw t ht k)).comp t (hww k)
      exact (((h.mul (h.const_add 1)).const_mul (D k)).mul_const (v k ^ 2)).congr_deriv (by simp only [b, Function.comp_apply]; ring)
    refine ⟨_, (HasDerivAt.fun_sum fun i _ => d1 i).add (HasDerivAt.fun_sum fun k _ => d2 k), ?_⟩
    set A := fun i => c i * (l i * (1 - l i)) * u i ^ 2
    set B := fun k => D k * (b k * (1 + b k)) * v k ^ 2
    have hA : ∀ i, 0 ≤ A i := fun i => by
      have := lo_pos (s i + u i * t); exact mul_nonneg (mul_nonneg (hc i) (mul_nonneg this.1.le (by simp only [l]; linarith))) (sq_nonneg _)
    have hB : ∀ k, 0 ≤ B k := fun k => by
      have : 0 < b k := bo_pos (hw t ht k); have := hD k; positivity
    have ey : y t = ∑ i, A i + ∑ k, B k := rfl
    have e1 : ∀ i, -(R * A i) ≤ A i * ((1 - 2 * l i) * u i) := fun i => by
      have p := lo_pos (s i + u i * t)
      have q : |(1 - 2 * l i) * u i| ≤ R := by
        rw [abs_mul]
        have : |1 - 2 * l i| ≤ 1 := abs_le.2 ⟨by simp only [l]; linarith, by simp only [l]; linarith⟩
        calc _ ≤ 1 * R := mul_le_mul this (hu i) (abs_nonneg _) zero_le_one
          _ = R := one_mul R
      nlinarith [(abs_le.1 q).1, hA i]
    have e2 : ∀ k, -(R * B k + C * (B k * √(y t))) ≤ -(B k * ((1 + 2 * b k) * v k)) := fun k => by
      have p : 0 < b k := bo_pos (hw t ht k)
      have hk := hD k
      have le : B k ≤ y t := by
        rw [ey]
        have := single_le_sum (f := B) (fun k _ => hB k) (mem_univ k)
        linarith [sum_nonneg fun i (_ : i ∈ univ) => hA i]
      -- `b |v| ≤ √(B / D)`
      have r1 : b k * |v k| ≤ √(B k) / √(D k) := by
        rw [← sqrt_div' _ hk.le]
        refine le_sqrt_of_sq_le ?_
        rw [mul_pow, sq_abs, le_div_iff₀ hk]
        simp only [B]
        have : 0 ≤ D k * b k * v k ^ 2 := by positivity
        nlinarith
      have r2 : 2 * (b k * |v k|) ≤ C * √(y t) := by
        have : √(B k) ≤ √(y t) := sqrt_le_sqrt le
        have h2 := hCD k
        have h3 : 0 < √(D k) := sqrt_pos.2 hk
        calc 2 * (b k * |v k|) ≤ 2 * (√(B k) / √(D k)) := by linarith
          _ = 2 / √(D k) * √(B k) := by ring
          _ ≤ C * √(y t) := mul_le_mul h2 this (sqrt_nonneg _) hC
      have r3 : (1 + 2 * b k) * v k ≤ R + C * √(y t) := by
        have := le_abs_self (v k); have := hv k
        nlinarith
      nlinarith [hB k]
    have f1 := sum_le_sum fun i (_ : i ∈ univ) => e1 i
    have f2 := sum_le_sum fun k (_ : k ∈ univ) => e2 k
    simp only [sum_neg_distrib, sum_add_distrib, ← mul_sum] at f1 f2
    have f3 : ∑ k, B k * √(y t) = (∑ k, B k) * √(y t) := (sum_mul _ _ _).symm
    have f4 : C * ((∑ k, B k) * √(y t)) ≤ C * (y t * √(y t)) := by
      refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right ?_ (sqrt_nonneg _)) hC
      rw [ey]; linarith [sum_nonneg fun i (_ : i ∈ univ) => hA i]
    simp only [sum_neg_distrib]
    rw [f3] at f2
    have f5 : R * y t = R * ∑ i, A i + R * ∑ k, B k := by rw [ey]; ring
    simp only [A, B] at *
    linarith
  -- `x = 1 / √y` grows slowly
  set K := C / R
  have hT : (0:ℝ) ≤ T := ht.1.trans ht.2
  set E : ℝ → ℝ := fun t => exp (-(R / 2 * t)) * ((√(y t))⁻¹ + K) with hE
  have anti : AntitoneOn E (Set.Icc 0 T) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc 0 T) ?_ ?_ ?_
    · intro t ht
      obtain ⟨y', h, -⟩ := slope t ht
      have h2 := (h.sqrt (pos t ht).ne').inv (sqrt_pos.2 (pos t ht)).ne'
      have h3 := (((hasDerivAt_id t).const_mul (R / 2)).neg).exp
      exact (h3.mul (h2.add_const K)).continuousAt.continuousWithinAt
    · intro t ht
      rw [interior_Icc] at ht
      obtain ⟨y', h, -⟩ := slope t (Set.Ioo_subset_Icc_self ht)
      have h2 := (h.sqrt (pos t (Set.Ioo_subset_Icc_self ht)).ne').inv (sqrt_pos.2 (pos t (Set.Ioo_subset_Icc_self ht))).ne'
      have h3 := (((hasDerivAt_id t).const_mul (R / 2)).neg).exp
      exact (h3.mul (h2.add_const K)).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Icc] at ht
      have p := pos t (Set.Ioo_subset_Icc_self ht)
      obtain ⟨y', h, hy'⟩ := slope t (Set.Ioo_subset_Icc_self ht)
      have h2 := (h.sqrt p.ne').inv (sqrt_pos.2 p).ne'
      have h3 : HasDerivAt (fun t => exp (-(R / 2 * t))) (exp (-(R / 2 * t)) * -(R / 2)) t := by
        simpa using (((hasDerivAt_id t).const_mul (R / 2)).neg).exp
      have h4 : HasDerivAt E _ t := h3.mul (h2.add_const K)
      rw [h4.deriv]
      set q := √(y t) with hq
      have hq0 : 0 < q := sqrt_pos.2 p
      have hq2 : y t = q ^ 2 := (sq_sqrt p.le).symm
      have h5 : -(y' / (2 * q)) / q ^ 2 ≤ R / 2 * q⁻¹ + C / 2 := by
        rw [hq2] at hy'
        have : -(y' / (2 * q)) / q ^ 2 = -y' / (2 * q ^ 3) := by field_simp
        rw [this, div_le_iff₀ (by positivity)]
        have e : (R / 2 * q⁻¹ + C / 2) * (2 * q ^ 3) = R * q ^ 2 + C * q ^ 3 := by field_simp
        rw [e]; linarith [show q ^ 2 * q = q ^ 3 by ring]
      have e6 : R / 2 * K = C / 2 := by simp only [K]; field_simp
      have h7 := exp_pos (-(R / 2 * t))
      have : exp (-(R / 2 * t)) * -(R / 2) * (q⁻¹ + K) + exp (-(R / 2 * t)) * (-(y' / (2 * q)) / q ^ 2) = exp (-(R / 2 * t)) * (-(y' / (2 * q)) / q ^ 2 - (R / 2 * q⁻¹ + R / 2 * K)) := by ring
      rw [this, e6]
      exact mul_nonpos_of_nonneg_of_nonpos h7.le (by linarith)
  have hle := anti ⟨le_rfl, hT⟩ ht ht.1
  -- the numbers
  have p := pos t ht
  set q := √(y t) with hq
  have hq0 : 0 < q := sqrt_pos.2 p
  have hE0 : E 0 = 1 + K := by simp only [hE, h1]; simp
  have hEt : E t = exp (-(R / 2 * t)) * (q⁻¹ + K) := rfl
  rw [hE0, hEt] at hle
  have hm : 0 < max R C := lt_max_of_lt_left hR
  have hx : R / 2 * t ≤ 0.1 := by
    have := (le_div_iff₀ hm).1 h0
    nlinarith [le_max_left R C, ht.1]
  have hxc : C * t ≤ 0.2 := by
    have := (le_div_iff₀ hm).1 h0
    nlinarith [le_max_right R C, ht.1]
  set z := R / 2 * t
  have hz0 : 0 ≤ z := mul_nonneg (by positivity) ht.1
  have hez : exp z ≤ 1 + 1.075 * z := by
    have := exp_bound' hz0 (by linarith) (n := 2) (by norm_num)
    norm_num [sum_range_succ, Nat.factorial] at this
    nlinarith
  have h2 : q⁻¹ + K ≤ exp z * (1 + K) := by
    have := mul_le_mul_of_nonneg_left hle (exp_pos z).le
    rwa [← mul_assoc, ← exp_add, add_neg_cancel, exp_zero, one_mul] at this
  have hK : K * z = C * t / 2 := by simp only [K, z]; field_simp
  have hK0 : 0 ≤ K := div_nonneg hC hR.le
  have h3 : q⁻¹ ≤ 1.215 := by nlinarith
  have h4 : 1 / 1.215 ≤ q := by rw [div_le_iff₀ (by norm_num)]; have := mul_le_mul_of_nonneg_left h3 hq0.le; rwa [mul_inv_cancel₀ hq0.ne'] at this
  have h5 : y t = q ^ 2 := (sq_sqrt p.le).symm
  rw [h5]
  have : (1 / 1.215 : ℝ) ^ 2 ≤ q ^ 2 := pow_le_pow_left₀ (by norm_num) h4 2
  norm_num at this ⊢
  linarith

/-! ## All parameters -/

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

/-- The log-likelihood: linear parts `a i * S i x`, less `c i * log (1 + exp (S i x))`, and `D k * log (1 - exp (-W k x))`. -/
noncomputable def ell (a c : ι → ℝ) (D : κ → ℝ) (S : ι → V →ₗ[ℝ] ℝ) (W : κ → V →ₗ[ℝ] ℝ) (x : V) : ℝ :=
  ∑ i, (a i * S i x - c i * log (1 + exp (S i x))) + ∑ k, D k * log (1 - exp (-W k x))

/-- Its slope at `x` in the direction `v`. -/
noncomputable def slope (a c : ι → ℝ) (D : κ → ℝ) (S : ι → V →ₗ[ℝ] ℝ) (W : κ → V →ₗ[ℝ] ℝ) (x v : V) : ℝ :=
  ∑ i, (a i - c i * lo (S i x)) * S i v + ∑ k, D k * bo (W k x) * W k v

/-- `v' H v`, with `H` minus the second derivative at `x`. -/
noncomputable def curve (c : ι → ℝ) (D : κ → ℝ) (S : ι → V →ₗ[ℝ] ℝ) (W : κ → V →ₗ[ℝ] ℝ) (x v : V) : ℝ :=
  ∑ i, c i * (lo (S i x) * (1 - lo (S i x))) * S i v ^ 2 + ∑ k, D k * (bo (W k x) * (1 + bo (W k x))) * W k v ^ 2

variable {a c : ι → ℝ} {D : κ → ℝ} {S : ι → V →ₗ[ℝ] ℝ} {W : κ → V →ₗ[ℝ] ℝ}

lemma line (L : V →ₗ[ℝ] ℝ) (x v : V) (t : ℝ) : L (x + t • v) = L x + L v * t := by simp [mul_comm]

/-- `slope` and `curve` are what they are called. -/
lemma deriv_ell {x v : V} {t : ℝ} (hw : ∀ k, 0 < W k (x + t • v)) :
    HasDerivAt (fun t : ℝ => ell a c D S W (x + t • v)) (slope a c D S W (x + t • v) v) t ∧
    HasDerivAt (fun t : ℝ => slope a c D S W (x + t • v) v) (-curve c D S W (x + t • v) v) t := by
  have h1 : ∀ i, HasDerivAt (fun t : ℝ => S i (x + t • v)) (S i v) t := fun i => by
    simp only [line]; simpa using ((hasDerivAt_id t).const_mul (S i v)).const_add (S i x)
  have h2 : ∀ k, HasDerivAt (fun t : ℝ => W k (x + t • v)) (W k v) t := fun k => by
    simp only [line]; simpa using ((hasDerivAt_id t).const_mul (W k v)).const_add (W k x)
  have q1 : ∀ i, HasDerivAt (fun t : ℝ => log (1 + exp (S i (x + t • v)))) (lo (S i (x + t • v)) * S i v) t := fun i =>
    HasDerivAt.comp (h₂ := fun s => log (1 + exp s)) t (deriv_log1 _) (h1 i)
  have q2 : ∀ k, HasDerivAt (fun t : ℝ => log (1 - exp (-W k (x + t • v)))) (bo (W k (x + t • v)) * W k v) t := fun k =>
    HasDerivAt.comp (h₂ := fun w => log (1 - exp (-w))) t (deriv_log2 (hw k)) (h2 k)
  have q3 : ∀ i, HasDerivAt (fun t : ℝ => lo (S i (x + t • v))) (lo (S i (x + t • v)) * (1 - lo (S i (x + t • v))) * S i v) t := fun i => HasDerivAt.comp (h₂ := lo) t (deriv_lo _) (h1 i)
  have q4 : ∀ k, HasDerivAt (fun t : ℝ => bo (W k (x + t • v))) (-(bo (W k (x + t • v)) * (1 + bo (W k (x + t • v)))) * W k v) t := fun k => HasDerivAt.comp (h₂ := bo) t (deriv_bo (hw k)) (h2 k)
  constructor
  · have e1 : ∀ i, HasDerivAt (fun t : ℝ => a i * S i (x + t • v) - c i * log (1 + exp (S i (x + t • v)))) ((a i - c i * lo (S i (x + t • v))) * S i v) t := fun i =>
      (((h1 i).const_mul (a i)).sub ((q1 i).const_mul (c i))).congr_deriv (by ring)
    have e2 : ∀ k, HasDerivAt (fun t : ℝ => D k * log (1 - exp (-W k (x + t • v)))) (D k * bo (W k (x + t • v)) * W k v) t := fun k =>
      ((q2 k).const_mul (D k)).congr_deriv (by ring)
    exact (HasDerivAt.fun_sum fun i _ => e1 i).add (HasDerivAt.fun_sum fun k _ => e2 k)
  · have e1 : ∀ i, HasDerivAt (fun t : ℝ => (a i - c i * lo (S i (x + t • v))) * S i v) (-(c i * (lo (S i (x + t • v)) * (1 - lo (S i (x + t • v)))) * S i v ^ 2)) t := fun i =>
      ((((q3 i).const_mul (c i)).const_sub (a i)).mul_const (S i v)).congr_deriv (by ring)
    have e2 : ∀ k, HasDerivAt (fun t : ℝ => D k * bo (W k (x + t • v)) * W k v) (-(D k * (bo (W k (x + t • v)) * (1 + bo (W k (x + t • v)))) * W k v ^ 2)) t := fun k =>
      (((q4 k).const_mul (D k)).mul_const (W k v)).congr_deriv (by ring)
    refine ((HasDerivAt.fun_sum fun i _ => e1 i).add (HasDerivAt.fun_sum fun k _ => e2 k)).congr_deriv ?_
    simp only [curve, sum_neg_distrib]; ring

lemma curve_nonneg (hc : ∀ i, 0 ≤ c i) (hD : ∀ k, 0 < D k) {x : V} (hw : ∀ k, 0 < W k x) (v : V) : 0 ≤ curve c D S W x v := by
  refine add_nonneg (sum_nonneg fun i _ => ?_) (sum_nonneg fun k _ => ?_)
  · have := lo_pos (S i x); exact mul_nonneg (mul_nonneg (hc i) (mul_nonneg this.1.le (by linarith))) (sq_nonneg _)
  · have := bo_pos (hw k); have := hD k; positivity

/-- **Theorem 8** of semiparametric.rst, but for the data. `x` is the fit. `lam` bounds the slope in every direction of length 1 in `H` (the length of the Newton step does, by Cauchy and Schwarz, `newton_length`), `R` the sizes of all `S i v` and `W k v`
in those directions, and `C ≥ 2 / √(D k)`. If `lam < 0.67 t₀` with `t₀ = 0.2 / max R C`, no parameters have a log-likelihood more than `lam ^ 2 / 1.34` above the fit's. -/
theorem one_look_ceiling (hc : ∀ i, 0 ≤ c i) (hD : ∀ k, 0 < D k) {x : V} (hx : ∀ k, 0 < W k x) (pos : ∀ v, v ≠ 0 → 0 < curve c D S W x v) {R C lam : ℝ} (hR : 0 < R) (hC : 0 ≤ C)
    (hS : ∀ v, curve c D S W x v = 1 → ∀ i, |S i v| ≤ R) (hW : ∀ v, curve c D S W x v = 1 → ∀ k, |W k v| ≤ R) (hCD : ∀ k, 2 / √(D k) ≤ C)
    (hlam : ∀ v, curve c D S W x v = 1 → slope a c D S W x v ≤ lam) (h0 : lam < 0.67 * (0.2 / max R C)) {z : V} (hz : ∀ k, 0 < W k z) :
    ell a c D S W z ≤ ell a c D S W x + lam ^ 2 / 1.34 := by
  by_cases hzx : z = x
  · subst hzx; exact le_add_of_nonneg_right (by positivity)
  set r := √(curve c D S W x (z - x)) with hr
  have hr0 : 0 < r := sqrt_pos.2 (pos _ (sub_ne_zero.2 hzx))
  set v := r⁻¹ • (z - x) with hv
  have hv1 : curve c D S W x v = 1 := by
    have e : curve c D S W x v = r⁻¹ ^ 2 * curve c D S W x (z - x) := by
      simp only [curve, hv, map_smul, smul_eq_mul, mul_add, mul_sum]
      congr 1 <;> exact sum_congr rfl fun _ _ => by ring
    rw [e, ← sq_sqrt (pos _ (sub_ne_zero.2 hzx)).le, ← hr]; field_simp
  have hzv : z = x + r • v := by rw [hv, smul_smul, mul_inv_cancel₀ hr0.ne', one_smul]; abel
  have hw : ∀ t ∈ Set.Icc 0 r, ∀ k, 0 < W k (x + t • v) := fun t ht k => by
    have h1 := hz k; rw [hzv] at h1
    rw [line] at h1 ⊢
    rcases le_or_gt 0 (W k v) with h | h
    · have := hx k; have := mul_nonneg h ht.1; linarith
    · nlinarith [ht.2]
  set f : ℝ → ℝ := fun t => ell a c D S W (x + t • v) with hf
  set g : ℝ → ℝ := fun t => slope a c D S W (x + t • v) v with hg
  have df : ∀ t ∈ Set.Icc 0 r, HasDerivAt f (g t) t := fun t ht => (deriv_ell (hw t ht)).1
  have dg : ∀ t ∈ Set.Icc 0 r, HasDerivAt g (-curve c D S W (x + t • v) v) t := fun t ht => (deriv_ell (hw t ht)).2
  have g0 : g 0 ≤ lam := by simpa [hg] using hlam v hv1
  set t₀ := 0.2 / max R C with ht₀
  have ht₀0 : 0 < t₀ := div_pos (by norm_num) (lt_max_of_lt_left hR)
  -- the slope, up to `t₀` and beyond
  have near : ∀ t ∈ Set.Icc 0 r, t ≤ t₀ → g t ≤ lam - 0.67 * t := fun t ht h => by
    have mono : AntitoneOn (fun t => g t + 0.67 * t) (Set.Icc 0 t) := by
      have sub : Set.Icc 0 t ⊆ Set.Icc 0 r := Set.Icc_subset_Icc_right ht.2
      have d : ∀ u ∈ Set.Icc 0 t, HasDerivAt (fun t => g t + 0.67 * t) (-curve c D S W (x + u • v) v + 0.67 * 1) u := fun u hu => (dg u (sub hu)).add ((hasDerivAt_id u).const_mul 0.67)
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 t) (fun u hu => (d u hu).continuousAt.continuousWithinAt) (fun u hu => (d u (interior_subset hu)).differentiableAt.differentiableWithinAt) fun u hu => ?_
      have hu := interior_subset hu
      rw [(d u hu).deriv]
      have := bend_stays hc hD hR hC (s := fun i => S i x) (w := fun k => W k x) (hS v hv1) (hW v hv1) hCD (by simpa [bend, curve] using hv1) (T := r)
        (fun u hu k => by simpa only [line] using hw u hu k) (sub hu) (hu.2.trans h)
      have e : bend c D (fun i => S i x) (fun i => S i v) (fun k => W k x) (fun k => W k v) u = curve c D S W (x + u • v) v := by simp only [bend, curve, line]
      rw [e] at this; linarith
    have := mono ⟨le_rfl, ht.1⟩ ⟨ht.1, le_rfl⟩ ht.1
    simp only [mul_zero, add_zero] at this; linarith
  have anti : AntitoneOn g (Set.Icc 0 r) :=
    antitoneOn_of_deriv_nonpos (convex_Icc 0 r) (fun u hu => (dg u hu).continuousAt.continuousWithinAt) (fun u hu => (dg u (interior_subset hu)).differentiableAt.differentiableWithinAt)
      fun u hu => by rw [(dg u (interior_subset hu)).deriv]; exact neg_nonpos.2 (curve_nonneg hc hD (hw u (interior_subset hu)) v)
  -- the gain up to `t₀`
  have gain : ∀ t ∈ Set.Icc 0 r, t ≤ t₀ → f t ≤ f 0 + lam ^ 2 / 1.34 := fun t ht h => by
    have mono : AntitoneOn (fun t => f t - (lam * t - 0.335 * t ^ 2)) (Set.Icc 0 t) := by
      have sub : Set.Icc 0 t ⊆ Set.Icc 0 r := Set.Icc_subset_Icc_right ht.2
      have d : ∀ u ∈ Set.Icc 0 t, HasDerivAt (fun t => f t - (lam * t - 0.335 * t ^ 2)) (g u - (lam * 1 - 0.335 * (2 * u))) u := fun u hu =>
        (df u (sub hu)).sub (((hasDerivAt_id u).const_mul lam).sub ((by simpa using hasDerivAt_pow 2 u : HasDerivAt (fun t : ℝ => t ^ 2) (2 * u) u).const_mul 0.335))
      refine antitoneOn_of_deriv_nonpos (convex_Icc 0 t) (fun u hu => (d u hu).continuousAt.continuousWithinAt) (fun u hu => (d u (interior_subset hu)).differentiableAt.differentiableWithinAt) fun u hu => ?_
      have hu := interior_subset hu
      rw [(d u hu).deriv]
      have := near u (sub hu) (hu.2.trans h); linarith
    have := mono ⟨le_rfl, ht.1⟩ ⟨ht.1, le_rfl⟩ ht.1
    simp only at this
    have h2 : lam * t - 0.335 * t ^ 2 ≤ lam ^ 2 / 1.34 := by rw [le_div_iff₀ (by norm_num)]; nlinarith [sq_nonneg (lam - 0.67 * t)]
    linarith
  have ez : ell a c D S W z = f r := by rw [hf, hzv]
  have ex : ell a c D S W x = f 0 := by simp [hf]
  rw [ez, ex]
  rcases le_total r t₀ with h | h
  · exact gain r ⟨hr0.le, le_rfl⟩ h
  · refine le_trans ?_ (gain t₀ ⟨ht₀0.le, h⟩ le_rfl)
    have sub : Set.Icc t₀ r ⊆ Set.Icc 0 r := Set.Icc_subset_Icc_left ht₀0.le
    refine antitoneOn_of_deriv_nonpos (convex_Icc t₀ r) (fun u hu => (df u (sub hu)).continuousAt.continuousWithinAt) (fun u hu => (df u (sub (interior_subset hu))).differentiableAt.differentiableWithinAt)
      (fun u hu => ?_) ⟨le_rfl, h⟩ ⟨h, le_rfl⟩ h
    have hu := interior_subset hu
    rw [(df u (sub hu)).deriv]
    have h1 := near t₀ ⟨ht₀0.le, h⟩ le_rfl
    have h2 := anti ⟨ht₀0.le, h⟩ (sub hu) hu.1
    linarith

#print axioms one_look_ceiling

end Surpyval.SemiparametricOneLook
