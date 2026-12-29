import SurpyvalProofs.CoxWeightsSetting

/-!
# The influence of a weight on a Cox model's curve

`docs/proofs/cox_weights.rst`, Theorem 1, for shares of event times, so for Breslow's and for Efron's ties: how the coefficients
and the curve move with the log of one weight, the coefficients being fitted again.
-/

open Real Set Filter Topology Matrix Surpyval.CoxLogSum Surpyval.CoxWeightsSetting

namespace Surpyval.CoxWeightsInfluence

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] {p : ℕ}
variable {s : κ → Share ι} {Z : ι → Fin p → ℝ} {w : ι → ℝ} {b : Fin p → ℝ}

/-- The weights with the log of that of `i` moved by `ep`. -/
noncomputable def tilt (w : ι → ℝ) (i : ι) (ep : ℝ) (l : ι) : ℝ := w l * exp (ep * if l = i then 1 else 0)

omit [Fintype ι] in
lemma tilt_pos (hw : ∀ i, 0 < w i) (i : ι) (ep : ℝ) (l : ι) : 0 < tilt w i ep l := mul_pos (hw l) (exp_pos _)

omit [Fintype ι] in
lemma tilt_zero (i : ι) : tilt w i 0 = w := by funext l; simp [tilt]

omit [Fintype ι] in
/-- Only the weight of `i` moves: it is `w_i e^ep`, so that its log moves by `ep`. -/
lemma tilt_self (i : ι) (ep : ℝ) : tilt w i ep i = w i * exp ep := by simp [tilt]

omit [Fintype ι] in
lemma tilt_other {i l : ι} (h : l ≠ i) (ep : ℝ) : tilt w i ep l = w l := by simp [tilt, h]

/-! ## Along a line of the log weight and the coefficients -/

/-- how fast the linear predictor and the log weight of `l` move together -/
noncomputable def pace (Z : ι → Fin p → ℝ) (i : ι) (tau : ℝ) (d : Fin p → ℝ) (l : ι) : ℝ :=
  tau * (if l = i then 1 else 0) + Z l ⬝ᵥ d

omit [Fintype ι] in
lemma line_term (i l : ι) (tau : ℝ) (d : Fin p → ℝ) (h g c : ℝ) :
    c * tilt w i (h * tau) l * exp (Z l ⬝ᵥ (b + h • d)) * g = c * w l * exp (Z l ⬝ᵥ b + h * pace Z i tau d l) * g := by
  have : exp (h * tau * if l = i then 1 else 0) * exp (Z l ⬝ᵥ (b + h • d)) = exp (Z l ⬝ᵥ b + h * pace Z i tau d l) := by
    rw [← exp_add, pace, dotProduct_add, dotProduct_smul, smul_eq_mul]; congr 1; ring
  rw [tilt, ← this]; ring

omit [Fintype ι] [Fintype κ] in
lemma S0_line (i : ι) (tau : ℝ) (d : Fin p → ℝ) (h : ℝ) (k : κ) : S0 s Z (tilt w i (h * tau)) (b + h • d) k =
    total (part s w k) (s k).R (fun l => Z l ⬝ᵥ b + h * pace Z i tau d l) fun _ => 1 :=
  Finset.sum_congr rfl fun l _ => by
    have := line_term (w := w) (Z := Z) (b := b) i l tau d h 1 ((s k).f l)
    simpa [part] using this

omit [Fintype ι] [Fintype κ] in
lemma E_line (i : ι) (tau : ℝ) (d : Fin p → ℝ) (h : ℝ) (k : κ) (j : Fin p) : E s Z (tilt w i (h * tau)) (b + h • d) k j =
    mean (part s w k) (s k).R (fun l => Z l ⬝ᵥ b + h * pace Z i tau d l) fun l => Z l j := by
  rw [E, mean, S0_line]
  congr 1
  exact Finset.sum_congr rfl fun l _ => line_term i l tau d h (Z l j) ((s k).f l)

omit [Fintype ι] [Fintype κ] in
/-- the mean of what one unit has -/
lemma mean_one (i : ι) (k : κ) (g : ι → ℝ) : mean (part s w k) (s k).R (fun l => Z l ⬝ᵥ b) (fun l => g l * if l = i then 1 else 0) =
    if i ∈ (s k).R then (s k).f i * w i * exp (Z i ⬝ᵥ b) * g i / S0 s Z w b k else 0 := by
  rw [mean, ← S0_total, total]
  simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', part]
  split_ifs <;> simp

omit [Fintype ι] [Fintype κ] in
/-- the mean of the pace, times `g` -/
lemma mean_pace (i : ι) (tau : ℝ) (d : Fin p → ℝ) (k : κ) (g : ι → ℝ) :
    mean (part s w k) (s k).R (fun l => Z l ⬝ᵥ b) (fun l => g l * pace Z i tau d l) =
      tau * (if i ∈ (s k).R then (s k).f i * w i * exp (Z i ⬝ᵥ b) * g i / S0 s Z w b k else 0) +
        mean (part s w k) (s k).R (fun l => Z l ⬝ᵥ b) fun l => g l * (Z l ⬝ᵥ d) := by
  rw [← mean_one, ← mean_mul, ← mean_add]
  congr 1; funext l; rw [pace]; ring

omit [Fintype ι] [Fintype κ] in
lemma failures_line (i : ι) (tau : ℝ) (k : κ) (g : ι → ℝ) :
    HasDerivAt (fun h : ℝ => ∑ l ∈ (s k).D, tilt w i (h * tau) l * g l) (tau * if i ∈ (s k).D then w i * g i else 0) 0 := by
  have h1 : ∀ l ∈ (s k).D, HasDerivAt (fun h : ℝ => tilt w i (h * tau) l * g l) (tau * (if l = i then w l * g l else 0)) 0 := fun l _ => by
    have h2 := (((hasDerivAt_id (0 : ℝ)).mul_const tau).mul_const (if l = i then (1 : ℝ) else 0)).exp
    have h3 := (h2.const_mul (w l)).mul_const (g l)
    refine h3.congr_deriv ?_
    split_ifs <;> simp <;> ring
  refine (HasDerivAt.fun_sum h1).congr_deriv ?_
  rw [← Finset.mul_sum, Finset.sum_ite_eq']

/-- The score along a line: in the log weight of `i` it moves at `w_i U_i`, and in the coefficients at minus the information. -/
lemma score_line (hw : ∀ i, 0 < w i) (i : ι) (tau : ℝ) (d : Fin p → ℝ) (j : Fin p) :
    HasDerivAt (fun h : ℝ => score s Z (tilt w i (h * tau)) (b + h • d) j)
      (tau * (w i * U s Z w b i j) - (info s Z w b *ᵥ d) j) 0 := by
  have h1 : ∀ k, HasDerivAt (fun h : ℝ => (s k).u * ((∑ l ∈ (s k).D, tilt w i (h * tau) l * Z l j) -
      (∑ l ∈ (s k).D, tilt w i (h * tau) l) * E s Z (tilt w i (h * tau)) (b + h • d) k j))
      (tau * (w i * ((Z i j - E s Z w b k j) * dM s Z w b k i)) - (s k).u * (∑ i ∈ (s k).D, w i) *
        (mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i j * (Z i ⬝ᵥ d)) -
          mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => Z i j) *
            mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) fun i => Z i ⬝ᵥ d)) 0 := fun k => by
    have a1 := failures_line (s := s) (w := w) i tau k fun l => Z l j
    have a2 := failures_line (s := s) (w := w) i tau k fun _ => 1
    simp only [mul_one] at a2
    have a3 := mean_deriv (R_some k) (part_pos (s := s) hw k) (fun l => Z l ⬝ᵥ b) (pace Z i tau d) (g := fun _ l => Z l j)
      (g' := fun _ => 0) (s := 0) fun l => hasDerivAt_const _ _
    simp only [← E_line] at a3
    refine ((a1.sub (a2.mul a3)).const_mul (s k).u).congr_deriv ?_
    have h0 := (S0_pos (s := s) (Z := Z) (b := b) hw k).ne'
    have m1 := mean_pace (s := s) (w := w) (Z := Z) (b := b) i tau d k fun l => Z l j
    have m2 := mean_pace (s := s) (w := w) (Z := Z) (b := b) i tau d k fun _ => 1
    simp only [one_mul, mul_one] at m2
    simp only [zero_mul, add_zero, zero_smul, tilt_zero, m1, m2, ← E_mean]
    rw [dM, dL]
    split_ifs <;> field_simp <;> ring
  have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun k _ => h1 k
  refine (h2.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun h => score_eq (tilt_pos hw i _) j)
  rw [Finset.sum_sub_distrib, info_mul, U, Finset.mul_sum, Finset.mul_sum]

/-- The curve along a line: `e^(β' z) {a_i + q' D_i}` with any `d` for `D_i`. -/
lemma curve_line (hw : ∀ i, 0 < w i) (i : ι) (tau : ℝ) (d : Fin p → ℝ) (t : ℝ) (z : Fin p → ℝ) :
    HasDerivAt (fun h : ℝ => curve s Z (tilt w i (h * tau)) (b + h • d) t z)
      (exp (z ⬝ᵥ b) * (tau * a s Z w b i t + q s Z w b t z ⬝ᵥ d)) 0 := by
  have h1 : ∀ k, HasDerivAt (fun h : ℝ => dL s Z (tilt w i (h * tau)) (b + h • d) k)
      (tau * (w i / S0 s Z w b k * dM s Z w b k i) - dL s Z w b k * ∑ j, d j * E s Z w b k j) 0 := fun k => by
    have a2 := failures_line (s := s) (w := w) i tau k fun _ => 1
    simp only [mul_one] at a2
    have a3 := total_deriv (part s w k) (s k).R (fun l => Z l ⬝ᵥ b) (pace Z i tau d) (g := fun _ _ => 1) (g' := fun _ => 0) (s := 0)
      fun l => hasDerivAt_const _ _
    simp only [← S0_line, zero_mul, add_zero, one_mul] at a3
    have h0 := (S0_pos (s := s) (Z := Z) (b := b) hw k).ne'
    have h0' : S0 s Z (tilt w i (0 * tau)) (b + (0 : ℝ) • d) k ≠ 0 := by rw [zero_mul, zero_smul, add_zero, tilt_zero]; exact h0
    have a4 := (a2.const_mul (s k).u).div a3 h0'
    refine a4.congr_deriv ?_
    have m2 := mean_pace (s := s) (w := w) (Z := Z) (b := b) i tau d k fun _ => 1
    simp only [one_mul, mul_one] at m2
    have m3 : mean (part s w k) (s k).R (fun l => Z l ⬝ᵥ b) (fun l => Z l ⬝ᵥ d) = ∑ j, d j * E s Z w b k j := by
      simp only [E_mean]; rw [← mean_lin]; congr 1; funext l; exact Finset.sum_congr rfl fun j _ => mul_comm _ _
    have m4 : total (part s w k) (s k).R (fun l => Z l ⬝ᵥ b) (pace Z i tau d) = S0 s Z w b k *
        mean (part s w k) (s k).R (fun l => Z l ⬝ᵥ b) (pace Z i tau d) := by rw [mean, ← S0_total, mul_div_cancel₀ _ h0]
    simp only [zero_mul, zero_smul, add_zero, tilt_zero, m4]
    rw [show (fun l => pace Z i tau d l) = pace Z i tau d from rfl] at m2
    rw [m2, m3, dM, dL]
    split_ifs <;> field_simp <;> ring
  have h2 := HasDerivAt.fun_sum (u := Finset.univ.filter fun k => (s k).age ≤ t) fun k _ => h1 k
  have h3 : HasDerivAt (fun h : ℝ => exp (z ⬝ᵥ (b + h • d))) (exp (z ⬝ᵥ b) * (z ⬝ᵥ d)) 0 := by
    have := (((hasDerivAt_id (0 : ℝ)).mul_const (z ⬝ᵥ d)).const_add (z ⬝ᵥ b)).exp
    simp only [id, zero_mul, add_zero, one_mul] at this
    exact this.congr_of_eventuallyEq (Eventually.of_forall fun h => by simp [dotProduct_add, dotProduct_smul])
  refine (h3.mul h2).congr_deriv ?_
  simp only [zero_smul, add_zero, zero_mul, tilt_zero]
  have h4 : q s Z w b t z ⬝ᵥ d = (z ⬝ᵥ d) * ∑ k with (s k).age ≤ t, dL s Z w b k -
      ∑ k with (s k).age ≤ t, dL s Z w b k * ∑ j, d j * E s Z w b k j := by
    have h5 : ∀ k, ∑ j, (z j - E s Z w b k j) * dL s Z w b k * d j = (z ⬝ᵥ d) * dL s Z w b k -
        dL s Z w b k * ∑ j, d j * E s Z w b k j := fun k => by
      rw [dotProduct, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    change ∑ j, (∑ k with (s k).age ≤ t, (z j - E s Z w b k j) * dL s Z w b k) * d j = _
    rw [Finset.sum_congr rfl fun j _ => Finset.sum_mul _ _ _, Finset.sum_comm, Finset.sum_congr rfl fun k _ => h5 k,
      Finset.sum_sub_distrib, ← Finset.mul_sum]
  have h6 : ∑ k with (s k).age ≤ t, (tau * (w i / S0 s Z w b k * dM s Z w b k i) - dL s Z w b k * ∑ j, d j * E s Z w b k j) =
      tau * a s Z w b i t - ∑ k with (s k).age ≤ t, dL s Z w b k * ∑ j, d j * E s Z w b k j := by
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, a]
  rw [h4, h6]; ring

/-! ## One root, whatever the weights -/

/-- "It has an inverse": then no direction gives the units at risk one number at every event. -/
lemma not_flat (hI : IsUnit (info s Z w b).det) {d : Fin p → ℝ} (hd : d ≠ 0) :
    ¬∀ k, ∀ i ∈ (s k).R, ∀ j ∈ (s k).R, Z i ⬝ᵥ d = Z j ⬝ᵥ d := by
  intro hflat
  refine hd ?_
  have h1 : info s Z w b *ᵥ d = 0 := by
    funext j
    rw [info_mul]
    refine Finset.sum_eq_zero fun k _ => ?_
    obtain ⟨i0, hi0⟩ := R_some (s := s) k
    have h2 : ∀ g : ι → ℝ, mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun i => g i * (Z i ⬝ᵥ d)) =
        (Z i0 ⬝ᵥ d) * mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) g := fun g => by
      rw [← mean_mul]; exact mean_congr (fun i hi => by rw [hflat k i hi i0 hi0]; ring) _
    by_cases h0 : total (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun _ => 1) = 0
    · simp [mean, h0]
    · have h3 := h2 fun _ => 1
      simp only [one_mul] at h3
      have h4 : mean (part s w k) (s k).R (fun i => Z i ⬝ᵥ b) (fun _ => 1) = 1 := div_self h0
      rw [h2, h3, h4]; ring
  rw [← one_mulVec d, ← nonsing_inv_mul _ hI, ← mulVec_mulVec, h1, mulVec_zero]

/-- The slope of the score along a line of the coefficients is minus the information. -/
lemma score_slope {v : ι → ℝ} (hv : ∀ i, 0 < v i) [Nonempty ι] (x d : Fin p → ℝ) (t : ℝ) (j : Fin p) :
    HasDerivAt (fun h : ℝ => score s Z v (x + h • d) j) (-(info s Z v (x + t • d) *ᵥ d) j) t := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  have h4 : HasDerivAt (fun h : ℝ => score s Z v (x + t • d + h • d) j) (-(info s Z v (x + t • d) *ᵥ d) j) (t - t) := by
    have := score_line (s := s) (Z := Z) (b := x + t • d) hv i 0 d j
    simp only [mul_zero, tilt_zero, zero_mul, zero_sub] at this
    rwa [sub_self]
  have h5 := h4.comp_sub_const t t
  have h6 : (fun h : ℝ => score s Z v (x + t • d + (h - t) • d) j) = fun h => score s Z v (x + h • d) j := by
    funext h
    have : x + t • d + (h - t) • d = x + h • d := by rw [sub_smul]; abel
    rw [this]
  rw [h6] at h5
  exact h5

/-- With any weights above 0 the score has at most one root. -/
lemma root_unique (hI : IsUnit (info s Z w b).det) {v : ι → ℝ} (hv : ∀ i, 0 < v i) {x y : Fin p → ℝ}
    (hx : ∀ j, score s Z v x j = 0) (hy : ∀ j, score s Z v y j = 0) : x = y := by
  by_contra hne
  obtain ⟨d, hd'⟩ : ∃ d, d = y - x := ⟨_, rfl⟩
  have hd : d ≠ 0 := hd' ▸ sub_ne_zero.mpr (Ne.symm hne)
  have hflat := not_flat hI hd
  push Not at hflat
  obtain ⟨k0, hk0⟩ := hflat
  haveI : Nonempty ι := ⟨(R_some (s := s) k0).choose⟩
  -- the slope in the direction `y - x` falls all the way
  have h1 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => ∑ j, d j * score s Z v (x + t • d) j) (-(d ⬝ᵥ info s Z v (x + t • d) *ᵥ d)) t := fun t => by
    refine (HasDerivAt.fun_sum fun j _ => (score_slope hv x d t j).const_mul (d j)).congr_deriv ?_
    rw [dotProduct, ← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun j _ => by ring
  have hneg : ∀ t : ℝ, -(d ⬝ᵥ info s Z v (x + t • d) *ᵥ d) < 0 := fun t => by
    rw [info_var hv, neg_lt_zero]
    refine Finset.sum_pos' (fun k _ => ?_) ⟨k0, Finset.mem_univ _, ?_⟩
    · exact mul_nonneg (mul_nonneg (s k).u_pos.le (Finset.sum_nonneg fun i _ => (hv i).le)) (var_nonneg (R_some k) (part_pos hv k) _ _)
    · refine mul_pos (mul_pos (s k0).u_pos (Finset.sum_pos (fun i _ => hv i) (s k0).some)) (var_pos (R_some k0) (part_pos hv k0) _ ?_)
      push Not; exact hk0
  have h2 : StrictAnti fun t : ℝ => ∑ j, d j * score s Z v (x + t • d) j :=
    strictAnti_of_deriv_neg fun t => by rw [(h1 t).deriv]; exact hneg t
  have h3 := h2 (zero_lt_one' ℝ)
  have h4 : x + d = y := by rw [hd']; abel
  simp only [one_smul, zero_smul, add_zero, h4, hx, hy, mul_zero, Finset.sum_const_zero] at h3
  exact lt_irrefl _ h3

/-! ## Everything is smooth -/

omit [Fintype ι] in
lemma tilt_smooth (i l : ι) : ContDiff ℝ 1 fun x : ℝ × (Fin p → ℝ) => tilt w i x.1 l := by unfold tilt; fun_prop

omit [Fintype ι] in
lemma term_smooth (i l : ι) (c : ℝ) : ContDiff ℝ 1 fun x : ℝ × (Fin p → ℝ) => c * tilt w i x.1 l * exp (Z l ⬝ᵥ x.2) := by
  unfold tilt dotProduct; fun_prop

omit [Fintype ι] [Fintype κ] in
lemma S0_smooth (i : ι) (k : κ) : ContDiff ℝ 1 fun x : ℝ × (Fin p → ℝ) => S0 s Z (tilt w i x.1) x.2 k :=
  ContDiff.sum fun l _ => term_smooth i l _

omit [Fintype ι] [Fintype κ] in
lemma E_smooth (hw : ∀ i, 0 < w i) (i : ι) (k : κ) (j : Fin p) : ContDiff ℝ 1 fun x : ℝ × (Fin p → ℝ) => E s Z (tilt w i x.1) x.2 k j :=
  (ContDiff.sum fun l _ => (term_smooth i l _).mul contDiff_const).div (S0_smooth i k) fun x => (S0_pos (tilt_pos hw i x.1) k).ne'

omit [Fintype ι] [Fintype κ] in
lemma dL_smooth (hw : ∀ i, 0 < w i) (i : ι) (k : κ) : ContDiff ℝ 1 fun x : ℝ × (Fin p → ℝ) => dL s Z (tilt w i x.1) x.2 k :=
  (contDiff_const.mul (ContDiff.sum fun l _ => tilt_smooth i l)).div (S0_smooth i k) fun x => (S0_pos (tilt_pos hw i x.1) k).ne'

lemma score_smooth (hw : ∀ i, 0 < w i) (i : ι) (j : Fin p) : ContDiff ℝ 1 fun x : ℝ × (Fin p → ℝ) => score s Z (tilt w i x.1) x.2 j := by
  have h : (fun x : ℝ × (Fin p → ℝ) => score s Z (tilt w i x.1) x.2 j) = fun x => ∑ k, (s k).u * ((∑ l ∈ (s k).D, tilt w i x.1 l * Z l j) -
      (∑ l ∈ (s k).D, tilt w i x.1 l) * E s Z (tilt w i x.1) x.2 k j) := funext fun x => score_eq (tilt_pos hw i x.1) j
  rw [h]
  exact ContDiff.sum fun k _ => contDiff_const.mul ((ContDiff.sum fun l _ => (tilt_smooth i l).mul contDiff_const).sub
    ((ContDiff.sum fun l _ => tilt_smooth i l).mul (E_smooth hw i k j)))

omit [Fintype ι] in
lemma curve_smooth (hw : ∀ i, 0 < w i) (i : ι) (t : ℝ) (z : Fin p → ℝ) :
    ContDiff ℝ 1 fun x : ℝ × (Fin p → ℝ) => curve s Z (tilt w i x.1) x.2 t z := by
  unfold curve
  refine ContDiff.mul ?_ (ContDiff.sum fun k _ => dL_smooth hw i k)
  unfold dotProduct; fun_prop

/-- from the slope along every line to the whole derivative -/
lemma fderiv_line {F : ℝ × (Fin p → ℝ) → ℝ} (hF : ContDiff ℝ 1 F) {tau : ℝ} {d : Fin p → ℝ} {c : ℝ}
    (h : HasDerivAt (fun h : ℝ => F (h * tau, b + h • d)) c 0) : fderiv ℝ F (0, b) (tau, d) = c := by
  have h1 : HasDerivAt (fun h : ℝ => ((h * tau, b + h • d) : ℝ × (Fin p → ℝ))) (tau, d) 0 := by
    have a1 := (hasDerivAt_id (0 : ℝ)).mul_const tau
    have a2 := ((hasDerivAt_id (0 : ℝ)).smul_const d).const_add b
    simpa using a1.prodMk a2
  have h2 : HasFDerivAt F (fderiv ℝ F (0, b)) ((0 : ℝ) * tau, b + (0 : ℝ) • d) := by
    simpa using ((hF.differentiable one_ne_zero) (0, b)).hasFDerivAt
  exact (h2.comp_hasDerivAt (0 : ℝ) h1).unique h

/-! ## Theorem 1 -/

/-- **Theorem 1** of cox_weights.rst (influence), for shares, so for Breslow's ties and for Efron's: let `b` be the fitted
coefficients and the information have an inverse there. Then with the log of the weight `w_i` moved by any small `ep` there is
exactly one root of the score; and if `B ep` is that root, "the coefficients being fitted again", its derivative is `D_i`, and that
of the curve is `e^(β' z) {a_i(t) + q(t)' D_i}`, at every age `t` and for all covariates `z`. -/
theorem weights_influence (hw : ∀ i, 0 < w i) (hroot : ∀ j, score s Z w b j = 0) (hI : IsUnit (info s Z w b).det) (i : ι) :
    (∀ᶠ ep in 𝓝 (0 : ℝ), ∃! y, ∀ j, score s Z (tilt w i ep) y j = 0) ∧
    ∀ B : ℝ → Fin p → ℝ, (∀ᶠ ep in 𝓝 (0 : ℝ), ∀ j, score s Z (tilt w i ep) (B ep) j = 0) →
      HasDerivAt B (dfbeta s Z w b i) 0 ∧
      ∀ t z, HasDerivAt (fun ep => curve s Z (tilt w i ep) (B ep) t z)
        (exp (z ⬝ᵥ b) * (a s Z w b i t + q s Z w b t z ⬝ᵥ dfbeta s Z w b i)) 0 := by
  -- the log weight, and the score there
  let Phi : ℝ × (Fin p → ℝ) → ℝ × (Fin p → ℝ) := fun x => (x.1, fun j => score s Z (tilt w i x.1) x.2 j)
  have hPhi : ContDiff ℝ 1 Phi := contDiff_fst.prodMk (contDiff_pi.mpr fun j => score_smooth hw i j)
  have h0 : Phi (0, b) = (0, 0) := by
    refine Prod.ext rfl (funext fun j => ?_)
    show score s Z (tilt w i 0) b j = 0
    rw [tilt_zero]; exact hroot j
  have hL : ∀ tau d, fderiv ℝ Phi (0, b) (tau, d) = (tau, tau • (w i • U s Z w b i) - info s Z w b *ᵥ d) := fun tau d => by
    have h1 : HasFDerivAt Phi ((ContinuousLinearMap.fst ℝ ℝ (Fin p → ℝ)).prod (ContinuousLinearMap.pi fun j =>
        fderiv ℝ (fun x : ℝ × (Fin p → ℝ) => score s Z (tilt w i x.1) x.2 j) (0, b))) (0, b) :=
      hasFDerivAt_fst.prodMk (hasFDerivAt_pi.mpr fun j => ((score_smooth hw i j).differentiable one_ne_zero (0, b)).hasFDerivAt)
    rw [h1.fderiv]
    refine Prod.ext rfl (funext fun j => ?_)
    exact fderiv_line (F := fun x => score s Z (tilt w i x.1) x.2 j) (score_smooth hw i j) (score_line hw i tau d j)
  have hinj : Function.Injective (fderiv ℝ Phi (0, b)) := by
    refine (injective_iff_map_eq_zero _).mpr fun x hx => ?_
    obtain ⟨tau, d⟩ := x
    rw [hL] at hx
    obtain ⟨h1, h2⟩ := Prod.mk.inj hx
    subst h1
    have h3 : info s Z w b *ᵥ d = 0 := by simpa using h2
    have h4 : d = 0 := by rw [← one_mulVec d, ← nonsing_inv_mul _ hI, ← mulVec_mulVec, h3, mulVec_zero]
    rw [h4]; rfl
  let eqv : (ℝ × (Fin p → ℝ)) ≃L[ℝ] (ℝ × (Fin p → ℝ)) :=
    (LinearEquiv.ofInjectiveEndo (fderiv ℝ Phi (0, b) : (ℝ × (Fin p → ℝ)) →ₗ[ℝ] (ℝ × (Fin p → ℝ))) hinj).toContinuousLinearEquiv
  have hcoe : (eqv : (ℝ × (Fin p → ℝ)) →L[ℝ] (ℝ × (Fin p → ℝ))) = fderiv ℝ Phi (0, b) := ContinuousLinearMap.ext fun _ => rfl
  have hstrict : HasStrictFDerivAt Phi (eqv : (ℝ × (Fin p → ℝ)) →L[ℝ] (ℝ × (Fin p → ℝ))) (0, b) := by
    rw [hcoe]; exact hPhi.contDiffAt.hasStrictFDerivAt' (hPhi.differentiable one_ne_zero _).hasFDerivAt one_ne_zero
  let g := hstrict.localInverse Phi eqv (0, b)
  have hg := hstrict.to_localInverse.hasFDerivAt
  rw [h0] at hg
  have hback : ∀ᶠ ep in 𝓝 (0 : ℝ), Phi (g (ep, 0)) = (ep, 0) := by
    have h1 := hstrict.eventually_right_inverse
    rw [h0] at h1
    have h2 : Tendsto (fun ep : ℝ => ((ep, 0) : ℝ × (Fin p → ℝ))) (𝓝 0) (𝓝 (0, 0)) :=
      (Continuous.prodMk continuous_id continuous_const).tendsto 0
    exact h2.eventually h1
  have hsol : ∀ᶠ ep in 𝓝 (0 : ℝ), ∀ j, score s Z (tilt w i ep) (g (ep, 0)).2 j = 0 := by
    filter_upwards [hback] with ep hep j
    have h1 : (g (ep, 0)).1 = ep := congrArg Prod.fst hep
    have h2 := congrFun (congrArg Prod.snd hep) j
    change score s Z (tilt w i (g (ep, 0)).1) (g (ep, 0)).2 j = 0 at h2
    rwa [h1] at h2
  refine ⟨?_, fun B hB => ?_⟩
  · filter_upwards [hsol] with ep hep
    exact ⟨_, hep, fun y hy => root_unique hI (tilt_pos hw i ep) hy hep⟩
  · have hBg : B =ᶠ[𝓝 0] fun ep => (g (ep, 0)).2 := by
      filter_upwards [hsol, hB] with ep h1 h2 using root_unique hI (tilt_pos hw i ep) h2 h1
    have hder : HasDerivAt B (dfbeta s Z w b i) 0 := by
      have h1 : HasDerivAt (fun ep : ℝ => ((ep, 0) : ℝ × (Fin p → ℝ))) (1, 0) 0 := (hasDerivAt_id 0).prodMk (hasDerivAt_const _ _)
      have h2 := hasFDerivAt_snd.comp_hasDerivAt (0 : ℝ) (hg.comp_hasDerivAt (0 : ℝ) h1)
      refine (h2.congr_deriv ?_).congr_of_eventuallyEq hBg
      -- what `Phi`'s derivative takes to `(1, 0)`
      have h3 : eqv (1, dfbeta s Z w b i) = (1, 0) := by
        show fderiv ℝ Phi (0, b) (1, dfbeta s Z w b i) = _
        rw [hL, dfbeta, mulVec_smul, mulVec_mulVec, mul_nonsing_inv _ hI, one_mulVec, one_smul, sub_self]
      show (eqv.symm (1, 0)).2 = _
      rw [← h3, eqv.symm_apply_apply]
    refine ⟨hder, fun t z => ?_⟩
    have hB0 : B 0 = b := by
      have h1 := hB.self_of_nhds
      rw [tilt_zero] at h1
      exact root_unique hI hw h1 hroot
    have h1 : HasDerivAt (fun ep : ℝ => ((ep, B ep) : ℝ × (Fin p → ℝ))) (1, dfbeta s Z w b i) 0 := (hasDerivAt_id 0).prodMk hder
    have h2 : HasFDerivAt (fun x : ℝ × (Fin p → ℝ) => curve s Z (tilt w i x.1) x.2 t z)
        (fderiv ℝ (fun x : ℝ × (Fin p → ℝ) => curve s Z (tilt w i x.1) x.2 t z) (0, b)) (0, B 0) := by
      rw [hB0]; exact ((curve_smooth hw i t z).differentiable one_ne_zero (0, b)).hasFDerivAt
    refine (h2.comp_hasDerivAt (0 : ℝ) h1).congr_deriv ?_
    rw [fderiv_line (F := fun x => curve s Z (tilt w i x.1) x.2 t z) (curve_smooth hw i t z) (curve_line hw i 1 _ t z), one_mul]

end Surpyval.CoxWeightsInfluence

#print axioms Surpyval.CoxWeightsInfluence.weights_influence
