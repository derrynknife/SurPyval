import SurpyvalProofs.CountingPeaksWatched
import SurpyvalProofs.CountingPeaksKinds

/-!
# Failures and running units through windows: the ridge and its slopes

**Theorem 4 (a) and (d)** of `docs/proofs/counting_peaks.rst`, for any sizes of stretches with the slopes that they have for a Gompertz and a Weibull (`Watched`). `O` are the failures without an end of their own, `U` those with one, and all other units were still
running. `Watched.lik b θ` is the log-likelihood, and `Watched.L b c` the same with `c = θ A(b)`, continued below 0 where `O` is empty.

* `best_iff`: when there is a best `θ`; `best_eq`: the equation for `c` there;
* `curve_slope`, `curve_bend`: the slope `g` of the ridge and the slope of that, by Theorem 1 (c), for the continued ridge as well.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksWindows

open CountingPeaksWatched CountingPeaksSlopes CountingPeaksKinds SolvedManyPeaksBend

/-- The units. For each: the weight, the age (or its log) at which it failed or was last seen, the size of the stretch in which it was watched, with the mean and the variance there; and the same three for the window of a failure in `U`. -/
structure Watched (ι : Type*) where
  B : Set ℝ
  O : Finset ι
  U : Finset ι
  n : ι → ℝ
  x : ι → ℝ
  E₀ : ι → ℝ → ℝ
  m₀ : ι → ℝ → ℝ
  v₀ : ι → ℝ → ℝ
  E₁ : ι → ℝ → ℝ
  m₁ : ι → ℝ → ℝ
  v₁ : ι → ℝ → ℝ

/-- A size with its mean and its variance, on the shapes `B`. -/
structure Sized (B : Set ℝ) (E m v : ℝ → ℝ) : Prop where
  pos : ∀ b ∈ B, 0 < E b
  size : ∀ b ∈ B, HasDerivAt E (E b * m b) b
  mean : ∀ b ∈ B, HasDerivAt m (v b) b
  vpos : ∀ b ∈ B, 0 < v b
  cont : ContinuousOn v B

variable {ι : Type*} [Fintype ι]

/-- What is asked of the units: weights above 0, sizes with the right slopes, and at least one failure. -/
structure Good (W : Watched ι) : Prop where
  op : IsOpen W.B
  disj : Disjoint W.O W.U
  some : W.O.Nonempty ∨ W.U.Nonempty
  npos : ∀ i, 0 < W.n i
  watched : ∀ i, Sized W.B (W.E₀ i) (W.m₀ i) (W.v₀ i)
  window : ∀ i ∈ W.U, Sized W.B (W.E₁ i) (W.m₁ i) (W.v₁ i)

namespace Watched

variable (W : Watched ι)

/-- `A(b)`. -/
noncomputable def A (b : ℝ) : ℝ := ∑ i, W.n i * W.E₀ i b
/-- `μ`: the mean of the age under the number watched times `e ^ (b t)`. -/
noncomputable def M (b : ℝ) : ℝ := (∑ i, W.n i * (W.E₀ i b * W.m₀ i b)) / W.A b
/-- `V`: the variance. -/
noncomputable def V (b : ℝ) : ℝ := (∑ i, W.n i * (W.E₀ i b * (W.v₀ i b + W.m₀ i b ^ 2))) / W.A b - W.M b ^ 2
/-- The weight of `O`. -/
noncomputable def nO : ℝ := ∑ i ∈ W.O, W.n i
/-- `A_i / A`. -/
noncomputable def e (i : ι) (b : ℝ) : ℝ := W.E₁ i b / W.A b
/-- `d_i = μ_i - μ`. -/
noncomputable def d (i : ι) (b : ℝ) : ℝ := W.m₁ i b - W.M b

/-- The log-likelihood. -/
noncomputable def lik (b θ : ℝ) : ℝ :=
  ∑ i ∈ W.O, W.n i * (log θ + b * W.x i) + ∑ i ∈ W.U, W.n i * (log θ + b * W.x i - log (1 - exp (-(θ * W.E₁ i b)))) - θ * W.A b

/-- The log-likelihood with `c = θ A(b)`. -/
noncomputable def L (b c : ℝ) : ℝ :=
  ∑ i ∈ W.O, W.n i * (b * W.x i + log c - log (W.A b)) + ∑ i ∈ W.U, W.n i * (b * W.x i - log (W.E₁ i b) + lam (c * W.e i b)) - c

/-- The numbers `c` for which it is there: all, if no failure is without an end of its own. -/
def J : Set ℝ := {c | W.O = ∅ ∨ 0 < c}

/-! The slopes, as on the page. -/

noncomputable def Lc (b c : ℝ) : ℝ := W.nO / c + ∑ i ∈ W.U, W.n i * (W.e i b * mm (c * W.e i b)) - 1
noncomputable def Lcc (b c : ℝ) : ℝ := -(W.nO / c ^ 2) - ∑ i ∈ W.U, W.n i * (W.e i b ^ 2 * ss (c * W.e i b))
/-- `ℓ_b`: at the best `c` the slope `g` of the ridge. -/
noncomputable def g (b c : ℝ) : ℝ :=
  ∑ i ∈ W.O, W.n i * (W.x i - W.M b) + ∑ i ∈ W.U, W.n i * (W.x i - (1 - psi (c * W.e i b)) * W.m₁ i b - psi (c * W.e i b) * W.M b)
noncomputable def Lbc (b c : ℝ) : ℝ := ∑ i ∈ W.U, W.n i * (W.e i b * W.d i b * (mm (c * W.e i b) - c * W.e i b * ss (c * W.e i b)))
noncomputable def Lbb (b c : ℝ) : ℝ :=
  -(W.nO * W.V b) - ∑ i ∈ W.U, W.n i * ((1 - psi (c * W.e i b)) * W.v₁ i b + psi (c * W.e i b) * W.V b - (psi (c * W.e i b) - chi (c * W.e i b)) * W.d i b ^ 2)
/-- `g'` of the page. -/
noncomputable def g' (b c : ℝ) : ℝ :=
  W.Lbb b c + (∑ i ∈ W.U, W.n i * W.d i b * (psi (c * W.e i b) - chi (c * W.e i b))) ^ 2 / (W.nO + ∑ i ∈ W.U, W.n i * chi (c * W.e i b))

end Watched

variable {W : Watched ι} (h : Good W)
include h

lemma nonempty_units : Nonempty ι := by rcases h.some with ⟨i, -⟩ | ⟨i, -⟩ <;> exact ⟨i⟩

lemma A_pos {b : ℝ} (hb : b ∈ W.B) : 0 < W.A b := by
  have := nonempty_units h
  exact Finset.sum_pos (fun i _ => mul_pos (h.npos i) ((h.watched i).pos b hb)) Finset.univ_nonempty

lemma hasDeriv_A {b : ℝ} (hb : b ∈ W.B) : HasDerivAt W.A (W.A b * W.M b) b := by
  have := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ((h.watched i).size b hb).const_mul (W.n i)
  refine this.congr_deriv ?_
  unfold Watched.M; have := (A_pos h hb).ne'; field_simp

lemma hasDeriv_M {b : ℝ} (hb : b ∈ W.B) : HasDerivAt W.M (W.V b) b := by
  have s := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => (((h.watched i).size b hb).mul ((h.watched i).mean b hb)).const_mul (W.n i)
  have := s.div (hasDeriv_A h hb) (A_pos h hb).ne'
  refine this.congr_deriv ?_
  have p := (A_pos h hb).ne'
  have e : ∑ i, W.n i * (W.E₀ i b * W.m₀ i b * W.m₀ i b + W.E₀ i b * W.v₀ i b) = ∑ i, W.n i * (W.E₀ i b * (W.v₀ i b + W.m₀ i b ^ 2)) := Finset.sum_congr rfl fun i _ => by ring
  have k : ∑ i, W.n i * (W.E₀ i b * W.m₀ i b) = W.M b * W.A b := by unfold Watched.M; field_simp
  unfold Watched.V
  simp only [Pi.mul_apply] at *
  rw [e, k]; field_simp

/-- The variance of the ages watched is above 0. -/
lemma V_pos {b : ℝ} (hb : b ∈ W.B) : 0 < W.V b := by
  have := nonempty_units h
  have p := A_pos h hb
  have w : ∀ i, 0 < W.n i * W.E₀ i b := fun i => mul_pos (h.npos i) ((h.watched i).pos b hb)
  have e : W.V b = (∑ i, W.n i * W.E₀ i b * (W.v₀ i b + (W.m₀ i b - W.M b) ^ 2)) / W.A b := by
    have k : ∑ i, W.n i * (W.E₀ i b * W.m₀ i b) = W.M b * W.A b := by unfold Watched.M; field_simp
    have s : ∑ i, W.n i * W.E₀ i b * (W.v₀ i b + (W.m₀ i b - W.M b) ^ 2) =
        ∑ i, W.n i * (W.E₀ i b * (W.v₀ i b + W.m₀ i b ^ 2)) - 2 * W.M b * ∑ i, W.n i * (W.E₀ i b * W.m₀ i b) + W.M b ^ 2 * ∑ i, W.n i * W.E₀ i b := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [s, k, show ∑ i, W.n i * W.E₀ i b = W.A b from rfl]; unfold Watched.V; field_simp; ring
  rw [e]
  exact div_pos (Finset.sum_pos (fun i _ => mul_pos (w i) (add_pos_of_pos_of_nonneg ((h.watched i).vpos b hb) (sq_nonneg _))) Finset.univ_nonempty) p

lemma V_cont : ContinuousOn W.V W.B := by
  have cE : ∀ i, ContinuousOn (W.E₀ i) W.B := fun i b hb => ((h.watched i).size b hb).continuousAt.continuousWithinAt
  have cm : ∀ i, ContinuousOn (W.m₀ i) W.B := fun i b hb => ((h.watched i).mean b hb).continuousAt.continuousWithinAt
  have cA : ContinuousOn W.A W.B := fun b hb => (hasDeriv_A h hb).continuousAt.continuousWithinAt
  have cM : ContinuousOn W.M W.B := fun b hb => (hasDeriv_M h hb).continuousAt.continuousWithinAt
  exact ((continuousOn_finsetSum _ fun i _ => continuousOn_const.mul ((cE i).mul (((h.watched i).cont).add ((cm i).pow 2)))).div cA fun b hb => (A_pos h hb).ne').sub (cM.pow 2)

omit h in
omit [Fintype ι] in
/-- A size has two continuous derivatives. -/
lemma sized_smooth {B : Set ℝ} (oB : IsOpen B) {E m v : ℝ → ℝ} (s : Sized B E m v) : ContDiffOn ℝ 2 E B := by
  have m1 : ContDiffOn ℝ 1 m B := by
    rw [show (1 : WithTop ℕ∞) = 0 + 1 from (zero_add _).symm, contDiffOn_succ_iff_deriv_of_isOpen oB]
    refine ⟨fun b hb => (s.mean b hb).differentiableAt.differentiableWithinAt, by simp, contDiffOn_zero.mpr (s.cont.congr fun b hb => (s.mean b hb).deriv)⟩
  have E1 : ContDiffOn ℝ 1 E B := by
    rw [show (1 : WithTop ℕ∞) = 0 + 1 from (zero_add _).symm, contDiffOn_succ_iff_deriv_of_isOpen oB]
    refine ⟨fun b hb => (s.size b hb).differentiableAt.differentiableWithinAt, by simp, contDiffOn_zero.mpr ?_⟩
    exact ContinuousOn.congr (fun b hb => ((s.size b hb).continuousAt.mul (s.mean b hb).continuousAt).continuousWithinAt) fun b hb => (s.size b hb).deriv
  rw [show (2 : WithTop ℕ∞) = 1 + 1 from one_add_one_eq_two.symm, contDiffOn_succ_iff_deriv_of_isOpen oB]
  exact ⟨fun b hb => (s.size b hb).differentiableAt.differentiableWithinAt, by simp, (E1.mul m1).congr fun b hb => (s.size b hb).deriv⟩

lemma A_sized : Sized W.B W.A W.M W.V := ⟨fun _ hb => A_pos h hb, fun _ hb => hasDeriv_A h hb, fun _ hb => hasDeriv_M h hb, fun _ hb => V_pos h hb, V_cont h⟩

lemma e_pos {i : ι} (hi : i ∈ W.U) {b : ℝ} (hb : b ∈ W.B) : 0 < W.e i b := div_pos ((h.window i hi).pos b hb) (A_pos h hb)

lemma hasDeriv_e {i : ι} (hi : i ∈ W.U) {b : ℝ} (hb : b ∈ W.B) : HasDerivAt (W.e i) (W.e i b * W.d i b) b := by
  refine (((h.window i hi).size b hb).div (hasDeriv_A h hb) (A_pos h hb).ne').congr_deriv ?_
  unfold Watched.e Watched.d; have := (A_pos h hb).ne'; field_simp

lemma hasDeriv_d {i : ι} (hi : i ∈ W.U) {b : ℝ} (hb : b ∈ W.B) : HasDerivAt (W.d i) (W.v₁ i b - W.V b) b := ((h.window i hi).mean b hb).sub (hasDeriv_M h hb)

omit h [Fintype ι] in
lemma isOpen_J : IsOpen W.J := by
  by_cases hO : W.O = ∅
  · have : W.J = univ := by ext c; simp [Watched.J, hO]
    rw [this]; exact isOpen_univ
  · have : W.J = Ioi 0 := by ext c; simp [Watched.J, hO]
    rw [this]; exact isOpen_Ioi

omit h [Fintype ι] in
lemma convex_J : Convex ℝ W.J := by
  by_cases hO : W.O = ∅
  · have : W.J = univ := by ext c; simp [Watched.J, hO]
    rw [this]; exact convex_univ
  · have : W.J = Ioi 0 := by ext c; simp [Watched.J, hO]
    rw [this]; exact convex_Ioi 0

/-! ## The slopes in `c` -/

omit h [Fintype ι] in
lemma nO_zero (hO : W.O = ∅) : W.nO = 0 := by unfold Watched.nO; rw [hO]; simp

omit h in
lemma deriv_c {b c : ℝ} (hc : c ∈ W.J) : HasDerivAt (W.L b) (W.Lc b c) c ∧ HasDerivAt (W.Lc b) (W.Lcc b c) c := by
  have u1 : HasDerivAt (fun c => ∑ i ∈ W.U, W.n i * (b * W.x i - log (W.E₁ i b) + lam (c * W.e i b))) (∑ i ∈ W.U, W.n i * (W.e i b * mm (c * W.e i b))) c :=
    HasDerivAt.fun_sum fun i _ => ((((hasDeriv_lam (c * W.e i b)).comp c ((hasDerivAt_id c).mul_const (W.e i b))).const_add _).const_mul (W.n i)).congr_deriv (by ring)
  have u2 : HasDerivAt (fun c => ∑ i ∈ W.U, W.n i * (W.e i b * mm (c * W.e i b))) (-∑ i ∈ W.U, W.n i * (W.e i b ^ 2 * ss (c * W.e i b))) c := by
    rw [← Finset.sum_neg_distrib]
    exact HasDerivAt.fun_sum fun i _ => (((HasDerivAt.comp (h₂ := mm) c (hasDeriv_mm (c * W.e i b)) ((hasDerivAt_id c).mul_const (W.e i b))).const_mul (W.e i b)).const_mul (W.n i)).congr_deriv (by ring)
  rcases hc with hO | hc
  · have z := nO_zero (W := W) hO
    constructor
    · have e : W.L b = fun c => ∑ i ∈ W.U, W.n i * (b * W.x i - log (W.E₁ i b) + lam (c * W.e i b)) - c := by funext c; simp [Watched.L, hO]
      rw [e]; exact (u1.sub (hasDerivAt_id c)).congr_deriv (by unfold Watched.Lc; rw [z]; ring)
    · have e : W.Lc b = fun c => ∑ i ∈ W.U, W.n i * (W.e i b * mm (c * W.e i b)) - 1 := by funext c; unfold Watched.Lc; rw [z]; ring
      rw [e]; exact (u2.sub_const 1).congr_deriv (by unfold Watched.Lcc; rw [z]; ring)
  · constructor
    · have o : HasDerivAt (fun c => ∑ i ∈ W.O, W.n i * (b * W.x i + log c - log (W.A b))) (∑ i ∈ W.O, W.n i * c⁻¹) c :=
        HasDerivAt.fun_sum fun i _ => (((hasDerivAt_log hc.ne').const_add _).sub_const _).const_mul (W.n i)
      refine ((o.add u1).sub (hasDerivAt_id c)).congr_deriv ?_
      unfold Watched.Lc Watched.nO; rw [← Finset.sum_mul, div_eq_mul_inv]
    · have o : HasDerivAt (fun c => W.nO / c) (-(W.nO / c ^ 2)) c := ((hasDerivAt_const c W.nO).div (hasDerivAt_id c) hc.ne').congr_deriv (by simp only [id]; ring)
      exact ((o.add u2).sub_const 1).congr_deriv (by unfold Watched.Lcc; ring)

lemma Lcc_neg {b c : ℝ} (hb : b ∈ W.B) (hc : c ∈ W.J) : W.Lcc b c < 0 := by
  have u : 0 ≤ ∑ i ∈ W.U, W.n i * (W.e i b ^ 2 * ss (c * W.e i b)) := Finset.sum_nonneg fun i hi => mul_nonneg (h.npos i).le (mul_nonneg (sq_nonneg _) (ss_pos _).le)
  unfold Watched.Lcc
  by_cases hO : W.O = ∅
  · have hU : W.U.Nonempty := h.some.resolve_left (by rw [hO]; exact Finset.not_nonempty_empty)
    have : 0 < ∑ i ∈ W.U, W.n i * (W.e i b ^ 2 * ss (c * W.e i b)) := Finset.sum_pos (fun i hi => mul_pos (h.npos i) (mul_pos (pow_pos (e_pos h hi hb) 2) (ss_pos _))) hU
    rw [nO_zero hO, zero_div]; linarith
  · have hc : 0 < c := hc.resolve_left hO
    have : 0 < W.nO := Finset.sum_pos (fun i _ => h.npos i) (Finset.ne_empty_iff_nonempty.mp hO)
    have : 0 < W.nO / c ^ 2 := by positivity
    linarith

/-! ## The slopes in `b` -/

lemma deriv_psi {i : ι} (hi : i ∈ W.U) {b : ℝ} (c : ℝ) (hb : b ∈ W.B) : HasDerivAt (fun b => psi (c * W.e i b)) ((psi (c * W.e i b) - chi (c * W.e i b)) * W.d i b) b := by
  have q := (hasDeriv_e h hi hb).const_mul c
  have k : HasDerivAt psi (mm (c * W.e i b) + c * W.e i b * -ss (c * W.e i b)) (c * W.e i b) := ((hasDerivAt_id _).mul (hasDeriv_mm _)).congr_deriv (by ring)
  refine (HasDerivAt.comp (h₂ := psi) (h := fun b => c * W.e i b) b k q).congr_deriv ?_
  unfold psi chi; ring

/-- One term of `g`. -/
lemma deriv_g_term {i : ι} (hi : i ∈ W.U) {b : ℝ} (c : ℝ) (hb : b ∈ W.B) : HasDerivAt (fun b => W.n i * (W.x i - (1 - psi (c * W.e i b)) * W.m₁ i b - psi (c * W.e i b) * W.M b))
    (-(W.n i * ((1 - psi (c * W.e i b)) * W.v₁ i b + psi (c * W.e i b) * W.V b - (psi (c * W.e i b) - chi (c * W.e i b)) * W.d i b ^ 2))) b := by
  have ps := deriv_psi h hi c hb
  have a : HasDerivAt (fun b => (1 - psi (c * W.e i b)) * W.m₁ i b) _ b := (ps.const_sub 1).mul ((h.window i hi).mean b hb)
  have a' : HasDerivAt (fun b => psi (c * W.e i b) * W.M b) _ b := ps.mul (hasDeriv_M h hb)
  refine (((a.const_sub (W.x i)).sub a').const_mul (W.n i)).congr_deriv ?_
  generalize psi (c * W.e i b) = P
  generalize chi (c * W.e i b) = K
  unfold Watched.d; ring

lemma deriv_b {b c : ℝ} (hb : b ∈ W.B) : HasDerivAt (fun b => W.L b c) (W.g b c) b ∧ HasDerivAt (fun b => W.Lc b c) (W.Lbc b c) b ∧ HasDerivAt (fun b => W.g b c) (W.Lbb b c) b := by
  have a := (hasDeriv_A h hb).log (A_pos h hb).ne'
  have p := (A_pos h hb).ne'
  have in' : ∀ i ∈ W.U, HasDerivAt (fun b => c * W.e i b) (c * (W.e i b * W.d i b)) b := fun i hi => (hasDeriv_e h hi hb).const_mul c
  refine ⟨?_, ?_, ?_⟩
  · have o : HasDerivAt (fun b => ∑ i ∈ W.O, W.n i * (b * W.x i + log c - log (W.A b))) (∑ i ∈ W.O, W.n i * (W.x i - W.M b)) b :=
      HasDerivAt.fun_sum fun i _ => ((((hasDerivAt_id b).mul_const (W.x i)).add_const _).sub a).const_mul (W.n i) |>.congr_deriv (by field_simp)
    have u : HasDerivAt (fun b => ∑ i ∈ W.U, W.n i * (b * W.x i - log (W.E₁ i b) + lam (c * W.e i b)))
        (∑ i ∈ W.U, W.n i * (W.x i - (1 - psi (c * W.e i b)) * W.m₁ i b - psi (c * W.e i b) * W.M b)) b :=
      HasDerivAt.fun_sum fun i hi => by
        have q := ((h.window i hi).pos b hb).ne'
        refine (((((hasDerivAt_id b).mul_const (W.x i)).sub (((h.window i hi).size b hb).log q)).add ((hasDeriv_lam (c * W.e i b)).comp b (in' i hi))).const_mul (W.n i)).congr_deriv ?_
        unfold psi Watched.d; field_simp; ring
    exact (o.add u).sub_const c
  · have u : HasDerivAt (fun b => ∑ i ∈ W.U, W.n i * (W.e i b * mm (c * W.e i b))) (W.Lbc b c) b :=
      HasDerivAt.fun_sum fun i hi => (((hasDeriv_e h hi hb).mul (HasDerivAt.comp (h₂ := mm) b (hasDeriv_mm (c * W.e i b)) (in' i hi))).const_mul (W.n i)).congr_deriv (by simp only [Function.comp]; ring)
    exact (u.const_add _).sub_const 1
  · have o : HasDerivAt (fun b => ∑ i ∈ W.O, W.n i * (W.x i - W.M b)) (-(W.nO * W.V b)) b := by
      rw [Watched.nO, Finset.sum_mul, ← Finset.sum_neg_distrib]
      exact HasDerivAt.fun_sum fun i _ => (((hasDeriv_M h hb).const_sub (W.x i)).const_mul (W.n i)).congr_deriv (by ring)
    have u : HasDerivAt (fun b => ∑ i ∈ W.U, W.n i * (W.x i - (1 - psi (c * W.e i b)) * W.m₁ i b - psi (c * W.e i b) * W.M b))
        (-∑ i ∈ W.U, W.n i * ((1 - psi (c * W.e i b)) * W.v₁ i b + psi (c * W.e i b) * W.V b - (psi (c * W.e i b) - chi (c * W.e i b)) * W.d i b ^ 2)) b := by
      rw [← Finset.sum_neg_distrib]
      exact HasDerivAt.fun_sum fun i hi => deriv_g_term h hi c hb
    exact (o.add u).congr_deriv (by unfold Watched.Lbb; ring)

omit h [Fintype ι] in
lemma lam_smooth : ContDiff ℝ 2 lam := by
  have : ContDiff ℝ 2 fun w : ℝ => ageSize 0 1 (-w) := ContDiff.comp (g := fun z : ℝ × ℝ => ageSize 0 1 z.1) (f := fun w : ℝ => (-w, (0:ℝ))) (SolvedGompertzCurve.ageSize_smooth zero_le_one) (contDiff_neg.prodMk contDiff_const)
  exact (this.log fun w => (ageSize_pos one_pos (-w)).ne').neg

/-- The log-likelihood has two continuous derivatives in the two numbers. -/
lemma L_smooth : ContDiffOn ℝ 2 (both W.L) (W.B ×ˢ W.J) := by
  have on : ∀ {f : ℝ → ℝ}, ContDiffOn ℝ 2 f W.B → ContDiffOn ℝ 2 (fun q : ℝ × ℝ => f q.1) (W.B ×ˢ W.J) := fun hf => hf.comp contDiffOn_fst fun q hq => hq.1
  have lA := on ((sized_smooth h.op (A_sized h)).log fun b hb => (A_pos h hb).ne')
  have sA := sized_smooth h.op (A_sized h)
  unfold both Watched.L
  refine ContDiffOn.sub (ContDiffOn.add (ContDiffOn.sum fun i hi => ?_) (ContDiffOn.sum fun i hi => ?_)) contDiffOn_snd
  · have hO : W.O ≠ ∅ := Finset.ne_empty_of_mem hi
    exact contDiffOn_const.mul (((contDiffOn_fst.mul contDiffOn_const).add (contDiffOn_snd.log fun q hq => (hq.2.resolve_left hO).ne')).sub lA)
  · have sE := sized_smooth h.op (h.window i hi)
    have se : ContDiffOn ℝ 2 (W.e i) W.B := sE.div sA fun b hb => (A_pos h hb).ne'
    exact contDiffOn_const.mul (((contDiffOn_fst.mul contDiffOn_const).sub (on (sE.log fun b hb => ((h.window i hi).pos b hb).ne'))).add
      (lam_smooth.comp_contDiffOn (contDiffOn_snd.mul (on se))))

/-- At each shape it is strictly concave in `c`. -/
lemma L_concave {b : ℝ} (hb : b ∈ W.B) : StrictConcaveOn ℝ W.J (W.L b) :=
  GeneralBest.strictConcaveOn_of_derivs convex_J fun _ hc => ⟨(deriv_c hc).1, (deriv_c hc).2, Lcc_neg h hb hc⟩

lemma L_ridge : HasRidge W.L W.B W.J := fun _ hb => strict_oneWay isOpen_J (L_concave h hb)

/-- The slope of the slope of the ridge, `ℓ_bb - ℓ_bc ^ 2 / ℓ_cc`. -/
noncomputable def _root_.Surpyval.CountingPeaksWindows.Watched.bend (W : Watched ι) (b c : ℝ) : ℝ := W.Lbb b c - W.Lbc b c ^ 2 / W.Lcc b c

omit h in
/-- **Theorem 4 (d)** of counting_peaks.rst: the page's formula for it. -/
lemma bend_eq {b c : ℝ} (hc : c ≠ 0) : W.bend b c = W.g' b c := by
  have k1 : W.Lbc b c = (∑ i ∈ W.U, W.n i * W.d i b * (psi (c * W.e i b) - chi (c * W.e i b))) / c := by
    unfold Watched.Lbc; rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun i _ => by unfold psi chi; field_simp
  have k2 : W.Lcc b c = -((W.nO + ∑ i ∈ W.U, W.n i * chi (c * W.e i b)) / c ^ 2) := by
    unfold Watched.Lcc; rw [add_div, Finset.sum_div, neg_add, ← sub_eq_add_neg]; congr 1
    exact Finset.sum_congr rfl fun i _ => by unfold chi; field_simp
  unfold Watched.bend Watched.g'
  rw [k1, k2, div_neg, sub_neg_eq_add, div_pow, div_div_div_cancel_right₀ (pow_ne_zero 2 hc)]

/-- **Theorem 4 (a) and (d)** of counting_peaks.rst, the slopes: where there is a best `c`, continued below 0 where the page does, the equation for it, the slope `g` of the ridge, and the slope of that. -/
theorem ridge_facts {b : ℝ} (hb : b ∈ ridgeSet W.L W.B W.J) : W.Lc b (bestAt W.L W.J b) = 0 ∧ HasDerivAt (curve W.L W.J) (W.g b (bestAt W.L W.J b)) b ∧
    HasDerivAt (deriv (curve W.L W.J)) (W.bend b (bestAt W.L W.J b)) b ∧ ContinuousAt (bestAt W.L W.J) b := by
  have sm := L_smooth h
  have oBJ : IsOpen (W.B ×ˢ W.J) := h.op.prod isOpen_J
  have sm1 : ContDiffOn ℝ 1 (both W.L) (W.B ×ˢ W.J) := sm.of_le one_le_two
  have rate : ∀ q ∈ W.B ×ˢ W.J, inRate (both W.L) q = W.Lc q.1 q.2 := fun q hq => (hasDeriv_inRate oBJ sm1 (b := q.1) (θ := q.2) hq).unique (deriv_c hq.2).1
  have shape : ∀ q ∈ W.B ×ˢ W.J, inShape (both W.L) q = W.g q.1 q.2 := fun q hq => (hasDeriv_inShape oBJ sm1 (b := q.1) (θ := q.2) hq).unique (deriv_b h hq.1).1
  have sm2 : ContDiffOn ℝ ((1:ℕ) + 1) (both W.L) (W.B ×ˢ W.J) := by simpa [one_add_one_eq_two] using sm
  have sR : ContDiffOn ℝ 1 (inRate (both W.L)) (W.B ×ˢ W.J) := by simpa using inRate_smooth oBJ sm2
  have sS : ContDiffOn ℝ 1 (inShape (both W.L)) (W.B ×ˢ W.J) := by simpa using inShape_smooth oBJ sm2
  have lineR : ∀ q ∈ W.B ×ˢ W.J, ∀ᶠ c in 𝓝 q.2, (q.1, c) ∈ W.B ×ˢ W.J := fun q hq => (Continuous.prodMk_right q.1).continuousAt.eventually (oBJ.mem_nhds hq)
  have lineS : ∀ q ∈ W.B ×ˢ W.J, ∀ᶠ b in 𝓝 q.1, (b, q.2) ∈ W.B ×ˢ W.J := fun q hq => (Continuous.prodMk_left q.2).continuousAt.eventually (oBJ.mem_nhds hq)
  have rr : ∀ q ∈ W.B ×ˢ W.J, inRate (inRate (both W.L)) q = W.Lcc q.1 q.2 := fun q hq =>
    (hasDeriv_inRate oBJ sR (b := q.1) (θ := q.2) hq).unique ((deriv_c hq.2).2.congr_of_eventuallyEq ((lineR q hq).mono fun c hc => rate _ hc))
  have sr : ∀ q ∈ W.B ×ˢ W.J, inShape (inRate (both W.L)) q = W.Lbc q.1 q.2 := fun q hq =>
    (hasDeriv_inShape oBJ sR (b := q.1) (θ := q.2) hq).unique ((deriv_b h hq.1).2.1.congr_of_eventuallyEq ((lineS q hq).mono fun c hc => rate _ hc))
  have ss' : ∀ q ∈ W.B ×ˢ W.J, inShape (inShape (both W.L)) q = W.Lbb q.1 q.2 := fun q hq =>
    (hasDeriv_inShape oBJ sS (b := q.1) (θ := q.2) hq).unique ((deriv_b h hq.1).2.2.congr_of_eventuallyEq ((lineS q hq).mono fun c hc => shape _ hc))
  have m : (b, bestAt W.L W.J b) ∈ W.B ×ˢ W.J := ⟨hb.1, (ridge_spec hb.2).1⟩
  obtain ⟨s1, s2, s3⟩ := ridge_slopes h.op isOpen_J sm (L_ridge h) (fun q hq _ => by rw [rr q hq]; exact Lcc_neg h hq.1 hq.2) hb
  rw [shape _ m] at s2
  rw [ss' _ m, sr _ m, rr _ m] at s3
  refine ⟨?_, s2, s3, s1.continuousAt⟩
  rw [← rate _ m]
  exact rate_zero isOpen_J hb ((sm.contDiffAt (oBJ.mem_nhds m)).differentiableAt two_ne_zero)

end Surpyval.CountingPeaksWindows

#print axioms Surpyval.CountingPeaksWindows.ridge_facts
