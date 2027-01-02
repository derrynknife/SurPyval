import SurpyvalProofs.LogisticLowest

/-!
# The solved Logistic: how far off, from one look

Lemma 2 and Theorem 4 of `docs/proofs/logistic_solved.rst`, for the sum `Looks.G` of `LogisticConvex.lean`. Of the rows it is in `LogisticVerified.lean`.

`g` is the slope of `G` at `θ` and `H` the matrix of its second slopes (`Looks.grad`, `Looks.hess`), `λ = √(g'H⁻¹g)` (`Looks.dec`), `κ(r) = √(r'H⁻¹r)` (`Looks.reach`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.LS

variable {m J K : Type*} [Fintype m] [DecidableEq m] [Fintype J] [Fintype K] {S : Looks m J K} {θ θ' h : m → ℝ}

/-! ## The slope and the second slopes, as a vector and a matrix -/

noncomputable def Looks.grad (S : Looks m J K) (θ : m → ℝ) : m → ℝ :=
  ∑ j, (S.n j * lookSlope (S.r j ⬝ᵥ θ)) • S.r j + ∑ k, (S.w k * (S.e k).slope (S.v ⬝ᵥ θ)) • S.v

noncomputable def Looks.hess (S : Looks m J K) (θ : m → ℝ) : Matrix m m ℝ :=
  ∑ j, (S.n j * lookBend (S.r j ⬝ᵥ θ)) • vecMulVec (S.r j) (S.r j) + ∑ k, (S.w k * (S.e k).bend (S.v ⬝ᵥ θ)) • vecMulVec S.v S.v

omit [DecidableEq m] in
lemma Looks.grad_dot (θ h : m → ℝ) : S.grad θ ⬝ᵥ h = S.slope θ h := by
  simp only [Looks.grad, Looks.slope, add_dotProduct, sum_dotProduct, smul_dotProduct, smul_eq_mul]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => by ring

omit [DecidableEq m] in
lemma Looks.hess_quad (θ h : m → ℝ) : h ⬝ᵥ (S.hess θ *ᵥ h) = S.bend θ h := by
  have one : ∀ r : m → ℝ, h ⬝ᵥ (vecMulVec r r *ᵥ h) = (r ⬝ᵥ h) ^ 2 := fun r => by
    rw [vecMulVec_mulVec, dotProduct_smul, dotProduct_comm h r]; simp [sq]
  simp only [Looks.hess, Looks.bend, add_mulVec, sum_mulVec, smul_mulVec, dotProduct_add, dotProduct_sum, dotProduct_smul, one, smul_eq_mul]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => by ring

/-- `√(r'H⁻¹r)`. -/
noncomputable def Looks.reach (S : Looks m J K) (θ r : m → ℝ) : ℝ := √(r ⬝ᵥ ((S.hess θ)⁻¹ *ᵥ r))

/-- `λ`. -/
noncomputable def Looks.dec (S : Looks m J K) (θ : m → ℝ) : ℝ := S.reach θ (S.grad θ)

/-- `r'h` is at most `√(r'H⁻¹r) √(h'Hh)`. -/
lemma Looks.dot_le_reach (hH : (S.hess θ).PosDef) (r h : m → ℝ) : |r ⬝ᵥ h| ≤ S.reach θ r * √(S.bend θ h) := by
  set H := S.hess θ with hHd
  have hu : IsUnit H.det := hH.det_pos.ne'.isUnit
  have sym : ∀ a b : m → ℝ, a ⬝ᵥ (H *ᵥ b) = b ⬝ᵥ (H *ᵥ a) := fun a b => by
    have ht : Hᵀ = H := by simpa using hH.isHermitian.eq
    rw [dotProduct_mulVec, ← mulVec_transpose, ht, dotProduct_comm]
  set q := H⁻¹ *ᵥ r with hq
  have hHq : H *ᵥ q = r := by rw [hq, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  have quad0 : ∀ x : m → ℝ, 0 ≤ x ⬝ᵥ (H *ᵥ x) := fun x => by simpa using hH.posSemidef.dotProduct_mulVec_nonneg x
  have e1 : r ⬝ᵥ q = q ⬝ᵥ (H *ᵥ q) := by rw [hHq, dotProduct_comm]
  have e2 : r ⬝ᵥ h = q ⬝ᵥ (H *ᵥ h) := by rw [sym, hHq, dotProduct_comm]
  have eb : S.bend θ h = h ⬝ᵥ (H *ᵥ h) := (S.hess_quad θ h).symm
  -- the square of `t q + h` has no negative length
  have hq2 : ∀ t : ℝ, 0 ≤ (r ⬝ᵥ q) * (t * t) + 2 * (r ⬝ᵥ h) * t + S.bend θ h := fun t => by
    have := quad0 (t • q + h)
    simp only [mulVec_add, mulVec_smul, add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul] at this
    rw [sym h q, ← e1, ← e2, ← eb] at this
    linarith
  have disc := discrim_le_zero hq2
  have a0 : 0 ≤ r ⬝ᵥ q := e1 ▸ quad0 q
  have b0 : 0 ≤ S.bend θ h := eb ▸ quad0 h
  rw [Looks.reach, ← sqrt_mul a0]
  refine abs_le_sqrt ?_
  rw [discrim] at disc; linarith

/-! ## Lemma 2 -/

/-- `-(τ b)` with `b` up by the share `s`: the second slope of a gap does not fall faster than `e^(-(2 + τ b) s)`. -/
lemma gap_slow {τ b s : ℝ} (hτ : 0 < τ) (hb : 0 < b) (hs : 0 ≤ s) : exp (-((2 + τ * b) * s)) * (End.gap τ).bend b ≤ (End.gap τ).bend (b * (1 + s)) := by
  set x := τ * b / 2 with hx
  have x0 : 0 < x := by positivity
  have s1 : 0 < sinh x := sinh_pos_iff.2 x0
  have ey : τ * (b * (1 + s)) / 2 = x * (1 + s) := by rw [hx]; ring
  have s2 : 0 < sinh (x * (1 + s)) := sinh_pos_iff.2 (by positivity)
  -- `sinh (x (1 + s)) ≤ e^(x s) (1 + s) sinh x`
  have key : sinh (x * (1 + s)) ≤ exp ((1 + x) * s) * sinh x := by
    have h1 : sinh (x * (1 + s)) = exp (x * s) * sinh x + exp (-x) * sinh (x * s) := by
      rw [show x * (1 + s) = x + x * s by ring, sinh_add, sinh_eq, sinh_eq, cosh_eq, cosh_eq]; ring
    have h2 : exp (-x) * sinh (x * s) ≤ s * exp (x * s) * sinh x := by
      -- `2 sinh y ≤ 2 y e^y` and `x e^(-x) ≤ sinh x`
      have a : sinh (x * s) ≤ x * s * exp (x * s) := by
        have e : exp (x * s) * exp (-(2 * (x * s))) = exp (-(x * s)) := by rw [← exp_add]; ring_nf
        have := add_one_le_exp (-(2 * (x * s)))
        rw [sinh_eq]; nlinarith [exp_pos (x * s)]
      have b : x * exp (-x) ≤ sinh x := (mul_le_of_le_one_right x0.le (exp_le_one_iff.2 (by linarith))).trans (self_le_sinh_iff.2 x0.le)
      calc exp (-x) * sinh (x * s) ≤ exp (-x) * (x * s * exp (x * s)) := mul_le_mul_of_nonneg_left a (exp_pos _).le
        _ = s * exp (x * s) * (x * exp (-x)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left b (by positivity)
    have h3 : exp ((1 + x) * s) = exp s * exp (x * s) := by rw [← exp_add]; ring_nf
    have h4 := add_one_le_exp s
    rw [h1, h3]
    nlinarith [mul_pos (exp_pos (x * s)) s1]
  simp only [End.bend]
  rw [ey, ← hx, div_pow, div_pow, ← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
  have e : exp (-((2 + τ * b) * s)) * exp ((1 + x) * s) ^ 2 = 1 := by
    rw [sq, ← exp_add, ← exp_add, exp_eq_one_iff, hx]; ring
  have k2 := pow_le_pow_left₀ s2.le key 2
  rw [mul_pow] at k2
  calc exp (-((2 + τ * b) * s)) * τ ^ 2 * (2 * sinh (x * (1 + s))) ^ 2 = 4 * τ ^ 2 * exp (-((2 + τ * b) * s)) * sinh (x * (1 + s)) ^ 2 := by ring
    _ ≤ 4 * τ ^ 2 * exp (-((2 + τ * b) * s)) * (exp ((1 + x) * s) ^ 2 * sinh x ^ 2) := mul_le_mul_of_nonneg_left k2 (by positivity)
    _ = 4 * τ ^ 2 * (exp (-((2 + τ * b) * s)) * exp ((1 + x) * s) ^ 2) * sinh x ^ 2 := by ring
    _ = τ ^ 2 * (2 * sinh x) ^ 2 := by rw [e]; ring

lemma End.bend_anti {e : End} (he : e.Legal) {b c : ℝ} (hb : 0 < b) (hbc : b ≤ c) : e.bend c ≤ e.bend b := by
  cases e with
  | free => exact le_rfl
  | spread => exact pow_le_pow_left₀ (inv_nonneg.2 (hb.trans_le hbc).le) (inv_anti₀ hb hbc) 2
  | gap τ =>
    have h0 : 0 < τ := he
    have s1 : 0 < sinh (τ * b / 2) := sinh_pos_iff.2 (by positivity)
    have : sinh (τ * b / 2) ≤ sinh (τ * c / 2) := sinh_le_sinh.2 (by nlinarith)
    exact pow_le_pow_left₀ (div_nonneg h0.le (by linarith)) (div_le_div_of_nonneg_left h0.le (by linarith) (by linarith)) 2

/-- The size `τ b` of a gap, 0 for what is not one. -/
def End.size : End → ℝ → ℝ
  | .gap τ, b => τ * b
  | _, _ => 0

/-- With `b` changed by the share `s > -1` no end's second slope falls faster than `e^(-(2 + D₀) |s|)`. -/
lemma End.bend_slow {e : End} (he : e.Legal) {b s D0 : ℝ} (hb : 0 < b) (hs : -1 < s) (h0 : 0 ≤ D0) (hD : e.size b ≤ D0) :
    exp (-((2 + D0) * |s|)) * e.bend b ≤ e.bend (b * (1 + s)) := by
  have hle : ∀ c, 0 ≤ c → exp (-c) ≤ 1 := fun c hc => exp_le_one_iff.2 (by linarith)
  rcases le_total s 0 with h | h
  · refine (mul_le_of_le_one_left (e.bend_nonneg b) (hle _ (by positivity))).trans (End.bend_anti he (mul_pos hb (by linarith)) (by nlinarith))
  · rw [abs_of_nonneg h]
    cases e with
    | free => simp [End.bend]
    | spread =>
      simp only [End.bend]
      have h1 : 0 < 1 + s := by linarith
      have h2 : exp (-((2 + D0) * s)) * (1 + s) ^ 2 ≤ 1 := by
        have a := add_one_le_exp s
        have b : (1 + s) ^ 2 ≤ exp (2 * s) := by
          rw [show 2 * s = s + s by ring, exp_add, ← sq]; exact pow_le_pow_left₀ h1.le (by linarith) 2
        calc _ ≤ exp (-((2 + D0) * s)) * exp (2 * s) := mul_le_mul_of_nonneg_left b (exp_pos _).le
          _ = exp (-(D0 * s)) := by rw [← exp_add]; ring_nf
          _ ≤ 1 := hle _ (by positivity)
      rw [mul_inv, mul_pow, inv_pow (1 + s), mul_comm]
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      rwa [← one_div, le_div_iff₀ (by positivity)]
    | gap τ =>
      refine le_trans (mul_le_mul_of_nonneg_right (exp_le_exp.2 (neg_le_neg ?_)) (End.bend_nonneg _ _)) (gap_slow he hb h)
      exact mul_le_mul_of_nonneg_right (add_le_add le_rfl hD) h

/-- What Theorem 4 asks of the number `M`, at `θ`: it is at least `κ(r)` for every look, and at least `(2 + D₀) σ_b`, where `D₀ ≥ 0` is at least every `D`. -/
structure Looks.Reaches (S : Looks m J K) (θ : m → ℝ) (M : ℝ) : Prop where
  pos : 0 < M
  looks : ∀ j, S.reach θ (S.r j) ≤ M
  ends : ∃ D0, 0 ≤ D0 ∧ (∀ k, (S.e k).size (S.v ⬝ᵥ θ) ≤ D0) ∧ (2 + D0) * (S.reach θ S.v / (S.v ⬝ᵥ θ)) ≤ M

lemma Looks.reach_nonneg (θ r : m → ℝ) : 0 ≤ S.reach θ r := sqrt_nonneg _

/-- The share by which `b` changes along `h`. -/
lemma Looks.share_le (hH : (S.hess θ).PosDef) (hb : 0 < S.v ⬝ᵥ θ) {M : ℝ} (hM : S.Reaches θ M) (h : m → ℝ) : 2 * |S.v ⬝ᵥ h / (S.v ⬝ᵥ θ)| ≤ M * √(S.bend θ h) := by
  obtain ⟨D0, h0, -, h2⟩ := hM.ends
  have a := S.dot_le_reach hH S.v h
  rw [abs_div, abs_of_pos hb]
  have c : 0 ≤ S.reach θ S.v / (S.v ⬝ᵥ θ) := div_nonneg (S.reach_nonneg _ _) hb.le
  have q := sqrt_nonneg (S.bend θ h)
  calc 2 * (|S.v ⬝ᵥ h| / (S.v ⬝ᵥ θ)) ≤ 2 * (S.reach θ S.v * √(S.bend θ h) / (S.v ⬝ᵥ θ)) := by gcongr
    _ = 2 * (S.reach θ S.v / (S.v ⬝ᵥ θ)) * √(S.bend θ h) := by ring
    _ ≤ M * √(S.bend θ h) := mul_le_mul_of_nonneg_right (le_trans (by nlinarith) h2) q

/-- **Lemma 2.** At `θ + h`, with `|h|` the length of `h`, the second slope along `h` is at least `e^(-M |h|)` times what it is at `θ`, as long as `b` stays above 0. -/
theorem Looks.bend_slow (hS : S.Legal) (hH : (S.hess θ).PosDef) (hb : 0 < S.v ⬝ᵥ θ) {M : ℝ} (hM : S.Reaches θ M) (hb' : 0 < S.v ⬝ᵥ (θ + h)) (u : m → ℝ) :
    exp (-(M * √(S.bend θ h))) * S.bend θ u ≤ S.bend (θ + h) u := by
  set L := √(S.bend θ h)
  have L0 : 0 ≤ L := sqrt_nonneg _
  rw [Looks.bend, Looks.bend, mul_add, Finset.mul_sum, Finset.mul_sum]
  refine add_le_add (Finset.sum_le_sum fun j _ => ?_) (Finset.sum_le_sum fun k _ => ?_)
  · have a : |S.r j ⬝ᵥ h| ≤ M * L := (S.dot_le_reach hH _ h).trans (mul_le_mul_of_nonneg_right (hM.looks j) L0)
    have b := (mul_le_mul_of_nonneg_right (exp_le_exp.2 (neg_le_neg a)) (lookBend_pos (S.r j ⬝ᵥ θ)).le).trans (lookBend_slow (S.r j ⬝ᵥ θ) (S.r j ⬝ᵥ h))
    rw [dotProduct_add]
    calc _ = S.n j * (exp (-(M * L)) * lookBend (S.r j ⬝ᵥ θ) * (S.r j ⬝ᵥ u) ^ 2) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right b (sq_nonneg _)) (hS.n_pos j).le
  · obtain ⟨D0, h0, h1, h2⟩ := hM.ends
    set s := S.v ⬝ᵥ h / (S.v ⬝ᵥ θ) with hs
    have es : S.v ⬝ᵥ (θ + h) = S.v ⬝ᵥ θ * (1 + s) := by rw [dotProduct_add, hs]; field_simp
    have s1 : -1 < s := by rw [es] at hb'; have := (pos_iff_pos_of_mul_pos hb').1 hb; linarith
    have a : (2 + D0) * |s| ≤ M * L := by
      rw [hs, abs_div, abs_of_pos hb]
      have q := S.dot_le_reach hH S.v h
      calc (2 + D0) * (|S.v ⬝ᵥ h| / (S.v ⬝ᵥ θ)) ≤ (2 + D0) * (S.reach θ S.v * L / (S.v ⬝ᵥ θ)) := by gcongr
        _ = (2 + D0) * (S.reach θ S.v / (S.v ⬝ᵥ θ)) * L := by ring
        _ ≤ M * L := mul_le_mul_of_nonneg_right h2 L0
    have b := (mul_le_mul_of_nonneg_right (exp_le_exp.2 (neg_le_neg a)) (End.bend_nonneg (S.e k) _)).trans (End.bend_slow (hS.legal k) hb s1 h0 (h1 k))
    rw [es]
    calc _ = S.w k * (exp (-(M * L)) * (S.e k).bend (S.v ⬝ᵥ θ) * (S.v ⬝ᵥ u) ^ 2) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right b (sq_nonneg _)) (hS.w_pos k).le

/-! ## Theorem 4 -/

/-- The length of `h`, `√(h'Hh)`. -/
noncomputable def Looks.len (S : Looks m J K) (θ h : m → ℝ) : ℝ := √(S.bend θ h)

omit [DecidableEq m] in
lemma Looks.len_nonneg (θ h : m → ℝ) : 0 ≤ S.len θ h := sqrt_nonneg _

omit [DecidableEq m] in
lemma Looks.len_sq (hS : S.Legal) (θ h : m → ℝ) : S.len θ h ^ 2 = S.bend θ h := sq_sqrt (S.bend_nonneg hS θ h)

omit [DecidableEq m] in
lemma Looks.len_smul (θ h : m → ℝ) {c : ℝ} (hc : 0 ≤ c) : S.len θ (c • h) = c * S.len θ h := by
  rw [Looks.len, S.bend_smul, sqrt_mul (sq_nonneg c), sqrt_sq hc, Looks.len]

lemma Looks.slope_ge (hH : (S.hess θ).PosDef) (h : m → ℝ) : -(S.dec θ * S.len θ h) ≤ S.slope θ h := by
  rw [← S.grad_dot]; exact (abs_le.1 (S.dot_le_reach hH (S.grad θ) h)).1

/-- How `G` and its slope go up from `θ`, at the least. -/
lemma Looks.grows (hS : S.Legal) (hH : (S.hess θ).PosDef) (hb : 0 < S.v ⬝ᵥ θ) {M : ℝ} (hM : S.Reaches θ M) (hb' : 0 < S.v ⬝ᵥ (θ + h)) :
    -(S.dec θ * S.len θ h) + S.len θ h * (1 - exp (-(M * S.len θ h))) / M ≤ S.slope (θ + h) h ∧
      S.G θ - S.dec θ * S.len θ h + (exp (-(M * S.len θ h)) - 1 + M * S.len θ h) / M ^ 2 ≤ S.G (θ + h) := by
  set L := S.len θ h with hL
  set l := S.dec θ
  have M0 := hM.pos
  have L0 : 0 ≤ L := S.len_nonneg θ h
  have pos : ∀ t ∈ Icc (0 : ℝ) 1, 0 < S.v ⬝ᵥ (θ + t • h) := fun t ht => by
    rw [dot_line]; rw [dotProduct_add] at hb'
    rcases le_total 0 (S.v ⬝ᵥ h) with c | c
    · have := mul_nonneg ht.1 c; linarith
    · nlinarith [ht.2, mul_nonneg (sub_nonneg.2 ht.2) (neg_nonneg.2 c)]
  have mem : ∀ t ∈ Icc (0 : ℝ) 1, θ + t • h ∈ S.Dom := fun t ht _ => pos t ht
  -- the slope less what it has to be
  have d1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => S.slope (θ + t • h) h - L * (1 - exp (-(M * L * t))) / M) (S.bend (θ + t • h) h - L ^ 2 * exp (-(M * L * t))) t := fun t ht => by
    have a := S.hasDeriv_slope hS (mem t ht)
    have b : HasDerivAt (fun t : ℝ => L * (1 - exp (-(M * L * t))) / M) (L ^ 2 * exp (-(M * L * t))) t := by
      have := (((((hasDerivAt_id t).const_mul (M * L)).neg.exp).const_sub 1).const_mul L).div_const M
      refine this.congr_deriv ?_
      simp only [id, mul_one, Pi.neg_apply]; field_simp
    exact a.sub b
  have m1 : MonotoneOn (fun t : ℝ => S.slope (θ + t • h) h - L * (1 - exp (-(M * L * t))) / M) (Icc 0 1) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun t ht => (d1 t ht).continuousAt.continuousWithinAt) (fun t ht => (d1 t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
      have ht := interior_subset ht
      rw [(d1 t ht).deriv]
      have := S.bend_slow hS hH hb hM (pos t ht) h
      have e : √(S.bend θ (t • h)) = t * L := S.len_smul θ h ht.1
      rw [e, ← S.len_sq hS, ← hL, show M * (t * L) = M * L * t by ring] at this
      linarith
  have s0 := S.slope_ge hH h
  have low : ∀ t ∈ Icc (0 : ℝ) 1, -(l * L) + L * (1 - exp (-(M * L * t))) / M ≤ S.slope (θ + t • h) h := fun t ht => by
    have := m1 (left_mem_Icc.2 zero_le_one) ht ht.1
    simp only [zero_smul, add_zero, mul_zero, neg_zero, exp_zero, sub_self, zero_div, sub_zero] at this
    linarith
  have d2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t : ℝ => S.G (θ + t • h) + l * L * t - (exp (-(M * L * t)) - 1 + M * L * t) / M ^ 2)
      (S.slope (θ + t • h) h + l * L - L * (1 - exp (-(M * L * t))) / M) t := fun t ht => by
    have a := S.hasDeriv_G hS (mem t ht)
    have b : HasDerivAt (fun t : ℝ => (exp (-(M * L * t)) - 1 + M * L * t) / M ^ 2) (L * (1 - exp (-(M * L * t))) / M) t := by
      have := (((((hasDerivAt_id t).const_mul (M * L)).neg.exp).sub_const 1).add ((hasDerivAt_id t).const_mul (M * L))).div_const (M ^ 2)
      refine this.congr_deriv ?_
      simp only [id, mul_one, Pi.neg_apply]; field_simp; ring
    have c : HasDerivAt (fun t : ℝ => l * L * t) (l * L) t := by simpa using (hasDerivAt_id t).const_mul (l * L)
    exact (a.add c).sub b
  have m2 : MonotoneOn (fun t : ℝ => S.G (θ + t • h) + l * L * t - (exp (-(M * L * t)) - 1 + M * L * t) / M ^ 2) (Icc 0 1) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun t ht => (d2 t ht).continuousAt.continuousWithinAt) (fun t ht => (d2 t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => by
      have ht := interior_subset ht
      rw [(d2 t ht).deriv]; linarith [low t ht]
  constructor
  · have := low 1 (right_mem_Icc.2 zero_le_one)
    simpa only [one_smul, mul_one] using this
  · have := m2 (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
    simp only [zero_smul, add_zero, mul_zero, neg_zero, exp_zero, sub_self, zero_div, sub_zero, one_smul, mul_one] at this
    linarith

/-- The number of Theorem 4: `u + (1 - u) log(1 - u)`. -/
noncomputable def offBy (u : ℝ) : ℝ := u + (1 - u) * log (1 - u)

/-- **Theorem 4**, the log-likelihood: nowhere on `b > 0` is `G` lower than at `θ` by more than this. It needs `u < 1` only. -/
theorem Looks.off_at_most (hS : S.Legal) (hH : (S.hess θ).PosDef) (hb : 0 < S.v ⬝ᵥ θ) {M : ℝ} (hM : S.Reaches θ M) (hu : S.dec θ * M < 1) (hb' : 0 < S.v ⬝ᵥ θ') :
    S.G θ - S.G θ' ≤ offBy (S.dec θ * M) / M ^ 2 := by
  have e : θ' = θ + (θ' - θ) := by module
  have := (S.grows hS hH hb hM (h := θ' - θ) (by rwa [← e])).2
  rw [← e] at this
  set L := S.len θ (θ' - θ)
  set u := S.dec θ * M with hud
  have M0 := hM.pos
  have u1 : 0 < 1 - u := by linarith
  -- the exponential is above its tangent
  have tan : (1 - u) * (1 - M * L - log (1 - u)) ≤ exp (-(M * L)) := by
    have a := add_one_le_exp (-(M * L) - log (1 - u))
    rw [exp_sub, exp_log u1, le_div_iff₀ u1] at a; linarith
  have key : -offBy u / M ^ 2 ≤ -(S.dec θ * L) + (exp (-(M * L)) - 1 + M * L) / M ^ 2 := by
    have e2 : -(S.dec θ * L) = -(u * (M * L)) / M ^ 2 := by rw [hud]; field_simp
    rw [e2, ← add_div]
    refine div_le_div_of_nonneg_right ?_ (sq_nonneg M)
    rw [offBy]; nlinarith
  rw [neg_div] at key
  linarith

omit [DecidableEq m] in
lemma Looks.determined_of_posDef (hH : (S.hess θ).PosDef) : S.Determined := by
  intro h h1 h2
  by_contra h0
  have pos : 0 < h ⬝ᵥ (S.hess θ *ᵥ h) := by simpa using hH.dotProduct_mulVec_pos h0
  rw [S.hess_quad] at pos
  refine pos.ne' ?_
  rw [Looks.bend, Finset.sum_eq_zero fun j _ => by rw [h1 j]; ring, Finset.sum_eq_zero fun k _ => ?_, add_zero]
  by_cases hk : S.e k = .free
  · rw [hk]; simp [End.bend]
  · rw [h2 ⟨k, hk⟩]; ring

/-- **Theorem 4.** From one look at `θ`: if `H` is positive definite there and `u = λ M ≤ 1/2`, then `G` has a lowest point, one only, it has `b > 0`, and it is no further off than `-log(1 - u) / M`. -/
theorem Looks.look (hS : S.Legal) (hH : (S.hess θ).PosDef) (hb : 0 < S.v ⬝ᵥ θ) {M : ℝ} (hM : S.Reaches θ M) (hu : S.dec θ * M ≤ 1 / 2) :
    ∃ θs, S.Lowest θs ∧ (∀ θ', S.Lowest θ' → θ' = θs) ∧ 0 < S.v ⬝ᵥ θs ∧ S.len θ (θs - θ) ≤ -log (1 - S.dec θ * M) / M := by
  set l := S.dec θ with hl
  set u := l * M with hud
  have M0 := hM.pos
  have l0 : 0 ≤ l := S.reach_nonneg _ _
  have u0 : 0 ≤ u := mul_nonneg l0 M0.le
  have u1 : 0 < 1 - u := by linarith
  set T := -log (1 - u) / M with hT
  have MT : M * T = -log (1 - u) := by rw [hT]; field_simp
  have T0 : 0 ≤ T := div_nonneg (neg_nonneg.2 (log_nonpos u1.le (by linarith))) M0.le
  have MT1 : M * T < 1 := by
    have : log (1 / 2) ≤ log (1 - u) := log_le_log (by norm_num) (by linarith)
    rw [one_div, log_inv] at this; linarith [log_two_lt_d9]
  have eT : exp (-(M * T)) = 1 - u := by rw [MT, neg_neg, exp_log u1]
  have hd := S.determined_of_posDef hH
  have uniq : ∀ {a}, S.Lowest a → ∀ θ', S.Lowest θ' → θ' = a := fun {a} ha θ' hθ' =>
    (S.strictConvexOn_G hS hd).eq_of_isMinOn (fun x hx => hθ'.2 x hx) (fun x hx => ha.2 x hx) hθ'.1 ha.1
  -- in the ball `b` is above 0
  have ball : ∀ h, S.len θ h ≤ T → 0 < S.v ⬝ᵥ (θ + h) := fun h hh => by
    have a := S.share_le hH hb hM h
    have b : M * √(S.bend θ h) ≤ M * T := mul_le_mul_of_nonneg_left hh M0.le
    have c := neg_abs_le (S.v ⬝ᵥ h / (S.v ⬝ᵥ θ))
    have e : S.v ⬝ᵥ (θ + h) = S.v ⬝ᵥ θ * (1 + S.v ⬝ᵥ h / (S.v ⬝ᵥ θ)) := by rw [dotProduct_add]; field_simp
    rw [e]; exact mul_pos hb (by linarith)
  let B : Set (m → ℝ) := {h | S.len θ h ≤ T}
  have cont : Continuous (S.len θ) := by
    refine continuous_sqrt.comp ((continuous_finsetSum _ fun j _ => ?_).add (continuous_finsetSum _ fun k _ => ?_))
    · exact continuous_const.mul (continuous_const.mul ((continuous_dot _).pow 2))
    · exact continuous_const.mul (continuous_const.mul ((continuous_dot _).pow 2))
  have hB : IsCompact B := by
    refine (isCompact_univ_pi fun i : m => isCompact_Icc (a := -(S.reach θ (Pi.single i 1) * T)) (b := S.reach θ (Pi.single i 1) * T)).of_isClosed_subset (isClosed_le cont continuous_const) fun h hh i _ => ?_
    have := (S.dot_le_reach hH (Pi.single i 1) h).trans (mul_le_mul_of_nonneg_left hh (S.reach_nonneg _ _))
    rw [single_dotProduct, one_mul] at this
    exact abs_le.1 this
  have hc : ContinuousOn (fun h => S.G (θ + h)) B := (S.continuousOn_G hS).comp (by fun_prop) fun h hh _ => ball h hh
  have l00 : S.len θ 0 = 0 := by have := S.len_smul θ (0 : m → ℝ) le_rfl; simpa using this
  obtain ⟨h1, hh1, hmin⟩ := hB.exists_isMinOn ⟨0, show S.len θ 0 ≤ T by rw [l00]; exact T0⟩ hc
  have low : S.Lowest (θ + h1) := by
    refine ⟨fun _ => ball h1 hh1, fun y hy => ?_⟩
    set h := y - θ with hh
    have ey : y = θ + h := by rw [hh]; module
    rcases le_or_gt (S.len θ h) T with hin | hout
    · rw [ey]; exact hmin hin
    -- beyond the ball: the slope at its edge points up
    have L0 : 0 < S.len θ h := T0.trans_lt hout
    set c := T / S.len θ h with hcd
    have c0 : 0 ≤ c := div_nonneg T0 L0.le
    have c1 : c < 1 := (div_lt_one L0).2 hout
    have lc : S.len θ (c • h) = T := by rw [S.len_smul θ h c0, hcd]; field_simp
    have hb2 := ball (c • h) lc.le
    refine (hmin (show c • h ∈ B from lc.le)).trans ?_
    have t1 := S.above_tangent hS (θ := θ + c • h) (θ' := y) (fun _ => hb2) hy
    have up : 0 ≤ S.slope (θ + c • h) h := by
      rcases T0.eq_or_lt with hT0 | hTp
      · -- then `θ` is the lowest point itself
        have : c = 0 := by rw [hcd, ← hT0, zero_div]
        have hu0 : l = 0 := by
          have : exp (-(M * T)) = 1 := by rw [← hT0]; simp
          rw [eT] at this
          have : l * M = 0 := by linarith
          exact (mul_eq_zero.1 this).resolve_right M0.ne'
        rw [‹c = 0›, zero_smul, add_zero]
        have := S.slope_ge hH h
        rw [← hl, hu0, zero_mul, neg_zero] at this; exact this
      · have g := (S.grows hS hH hb hM (h := c • h) hb2).1
        rw [lc, eT, S.slope_smul, ← hl] at g
        have e0 : -(l * T) + T * (1 - (1 - u)) / M = 0 := by rw [hud]; field_simp; ring
        rw [e0] at g
        exact nonneg_of_mul_nonneg_right g (div_pos hTp L0)
    have e : y - (θ + c • h) = (1 - c) • h := by rw [hh]; module
    rw [e, S.slope_smul] at t1
    have := mul_nonneg (sub_nonneg.2 c1.le) up
    show S.G (θ + c • h) ≤ S.G y
    linarith
  refine ⟨θ + h1, low, uniq low, ball h1 hh1, ?_⟩
  rw [add_sub_cancel_left]; exact hh1

/-- The bound of Theorem 4 as the page has it. For `u = 0` both sides are 0. -/
lemma offBy_eq {l M : ℝ} (hM : 0 < M) : offBy (l * M) / M ^ 2 = offBy (l * M) / (l * M) ^ 2 * l ^ 2 := by
  by_cases h : l = 0
  · simp [h, offBy]
  · field_simp

/-- It is at most `1.23 λ² / 2` for `u ≤ 1/2`. -/
lemma offBy_le {u : ℝ} (h0 : 0 ≤ u) (h1 : u ≤ 1 / 2) : offBy u ≤ 1.23 * u ^ 2 / 2 := by
  let f : ℝ → ℝ := fun u => 1.23 * u ^ 2 / 2 - offBy u
  let f1 : ℝ → ℝ := fun u => 1.23 * u + log (1 - u)
  have d1 : ∀ x < 1, HasDerivAt f (f1 x) x := fun x hx => by
    have hx' : (1 - x) ≠ 0 := by linarith
    have a : HasDerivAt (fun u : ℝ => 1 - u) (-1) x := by simpa using (hasDerivAt_id x).const_sub 1
    have b := (hasDerivAt_id x).add (a.mul (a.log hx'))
    have c : HasDerivAt (fun u : ℝ => 1.23 * u ^ 2 / 2) (1.23 * x) x := by
      refine ((((hasDerivAt_id x).pow 2).const_mul 1.23).div_const 2).congr_deriv ?_
      simp only [id]; push_cast; ring
    refine (c.sub b).congr_deriv ?_
    simp only [f1]; field_simp; ring
  have d2 : ∀ x < 1, HasDerivAt f1 (1.23 - 1 / (1 - x)) x := fun x hx => by
    have hx' : (1 - x) ≠ 0 := by linarith
    have a : HasDerivAt (fun u : ℝ => 1 - u) (-1) x := by simpa using (hasDerivAt_id x).const_sub 1
    have c : HasDerivAt (fun u : ℝ => 1.23 * u) 1.23 x := by simpa using (hasDerivAt_id x).const_mul (1.23 : ℝ)
    refine (c.add (a.log hx')).congr_deriv ?_
    ring
  have f0 : f 0 = 0 := by simp [f, offBy]
  -- up to `23/123` it rises from 0
  have first : ∀ x ∈ Icc (0 : ℝ) (23 / 123), 0 ≤ f x := fun x hx => by
    have m : MonotoneOn f (Icc 0 (23 / 123)) := monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun t ht => (d1 t (by linarith [ht.2])).continuousAt.continuousWithinAt)
      (fun t ht => (d1 t (by linarith [(interior_subset ht).2])).differentiableAt.differentiableWithinAt) fun t ht => by
        have ht := interior_subset ht
        rw [(d1 t (by linarith [ht.2])).deriv]
        have p : 0 < 1 - t := by linarith [ht.2]
        have a := log_le_sub_one_of_pos (inv_pos.2 p)
        rw [log_inv] at a
        have b : (1 - t)⁻¹ - 1 ≤ 1.23 * t := by
          rw [inv_eq_one_div, div_sub_one p.ne', div_le_iff₀ p]; nlinarith [ht.1, ht.2]
        simp only [f1]; linarith
    have := m (left_mem_Icc.2 (by norm_num)) hx hx.1
    rwa [f0] at this
  have at_half : 0 ≤ f (1 / 2) := by
    simp only [f, offBy]
    rw [show (1 : ℝ) - 1 / 2 = 2⁻¹ by norm_num, log_inv]
    have := log_two_gt_d9
    norm_num; linarith
  rcases le_total u (23 / 123) with h | h
  · have := first u ⟨h0, h⟩; simp only [f] at this; linarith
  · -- from there on it is concave, and so above the line between its ends
    have c : ConcaveOn ℝ (Icc (23 / 123 : ℝ) (1 / 2)) f := by
      refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Icc _ _) (f' := f1) (f'' := fun x => 1.23 - 1 / (1 - x)) (fun t ht => (d1 t (by linarith [ht.2])).continuousAt.continuousWithinAt)
        (fun t ht => (d1 t (by linarith [(interior_subset ht).2])).hasDerivWithinAt) (fun t ht => (d2 t (by linarith [(interior_subset ht).2])).hasDerivWithinAt) fun t ht => ?_
      have ht := interior_subset ht
      have p : 0 < 1 - t := by linarith [ht.2]
      rw [sub_nonpos, le_div_iff₀ p]; linarith [ht.1]
    have hle := c.min_le_of_mem_Icc (left_mem_Icc.2 (by norm_num)) (right_mem_Icc.2 (by norm_num)) ⟨h, h1⟩
    have := (le_min (first _ ⟨by norm_num, le_rfl⟩) at_half).trans hle
    simp only [f] at this; linarith

end Surpyval.LS
#print axioms Surpyval.LS.Looks.bend_slow
#print axioms Surpyval.LS.Looks.off_at_most
#print axioms Surpyval.LS.Looks.look
