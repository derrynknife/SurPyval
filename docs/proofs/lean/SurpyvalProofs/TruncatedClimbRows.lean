import SurpyvalProofs.TruncatedClimbEnd
import SurpyvalProofs.TiltedMean

/-!
# The numbers `c i` of Lemma E1

**Lemma E1, its second part** ("The `c i`") of `docs/proofs/truncated.rst`: for each kind of row the page's number does what the lemma asks, `Keeps`.

* a flat Weibull or Gumbel: `weibull_keeps` with 1, `weibull_range_keeps` with `max 1 (2 r E)`;
* a flat LogNormal or Normal: `lognormal_known_keeps` with `2 / η`, `lognormal_range_keeps` with `E + 2 / η`, `lognormal_running_keeps` with 0;
* the law `exp (-η v)` in a window: `shut_window_keeps` with its width, `open_right` and `open_left` with `2 / |η|`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedClimbRows

open TruncatedClimbEnd

variable {p : ℕ}

/-- What is asked of the number `c` for a row at `η`: where `c |δ| ≤ log 2`, its function is defined, and its second slope at least `exp (-c |δ|)` times that at `η`. -/
def Keeps (T : Term p) (η c : ℝ) : Prop := 0 ≤ c ∧ ∀ δ : ℝ, c * |δ| ≤ log 2 → η + δ ∈ T.on ∧ exp (-(c * |δ|)) * |T.φ'' η| ≤ |T.φ'' (η + δ)|

lemma holds_of_keeps {ι : Type*} [Fintype ι] {T : ι → Term p} {k₀ : Fin p → ℝ} {c : ι → ℝ} (h : ∀ i, Keeps (T i) ((T i).x ⬝ᵥ k₀) (c i)) : Holds T k₀ c := h

/-- A number above 0 whose slope is at most `c` times itself keeps `exp (-c |δ|)` of itself. -/
lemma keep_of_slope {g g' : ℝ → ℝ} {η δ c : ℝ} (hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt g (g' (η + t * δ)) (η + t * δ)) (hb : ∀ t ∈ Icc (0 : ℝ) 1, |g' (η + t * δ)| ≤ c * g (η + t * δ)) :
    exp (-(c * |δ|)) * g η ≤ g (η + δ) := by
  have der : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => g (η + t * δ) * exp (c * |δ| * t)) ((g' (η + t * δ) * δ + c * |δ| * g (η + t * δ)) * exp (c * |δ| * t)) t := fun t ht => by
    have h1 := HasDerivAt.comp t (hd t ht) (along η δ t)
    have h2 : HasDerivAt (fun t : ℝ => exp (c * |δ| * t)) (exp (c * |δ| * t) * (c * |δ|)) t := by simpa using ((hasDerivAt_id t).const_mul (c * |δ|)).exp
    exact (h1.mul h2).congr_deriv (by simp only [Function.comp_apply]; ring)
  have mono : MonotoneOn (fun t => g (η + t * δ) * exp (c * |δ| * t)) (Icc 0 1) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun t ht => (der t ht).continuousAt.continuousWithinAt) (fun t ht => (der t (interior_subset ht)).differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    rw [(der t ht).deriv]
    refine mul_nonneg ?_ (exp_pos _).le
    have a := neg_abs_le (g' (η + t * δ) * δ)
    rw [abs_mul] at a
    have b := mul_le_mul_of_nonneg_right (hb t ht) (abs_nonneg δ)
    linarith
  have := mono ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ zero_le_one
  simp only [zero_mul, add_zero, mul_zero, exp_zero, mul_one, one_mul] at this
  rw [exp_neg, inv_mul_le_iff₀ (exp_pos _)]; linarith

/-! ## A flat Weibull or Gumbel -/

/-- An exact failure (`f = 1`) or a unit still running (`f = 0`), `w` the time that it was under watch: `f η - w exp η`. -/
noncomputable def weibullTerm (n f w : ℝ) (x : Fin p → ℝ) : Term p := ⟨n, x, fun η => f * η - w * exp η, fun η => f - w * exp η, fun η => -(w * exp η), univ⟩

lemma weibull_fair {n f w : ℝ} (hn : 0 < n) (hw : 0 ≤ w) (x : Fin p → ℝ) : (weibullTerm n f w x).Fair where
  weight := hn
  opened := isOpen_univ
  whole := convex_univ
  slope η _ := (((hasDerivAt_id η).const_mul f).sub ((hasDerivAt_exp η).const_mul w)).congr_deriv (by simp only [weibullTerm]; ring)
  bend η _ := ((hasDerivAt_exp η).const_mul w).const_sub f
  concave η _ := neg_nonpos.mpr (mul_nonneg hw (exp_pos η).le)

lemma exp_keeps {η δ : ℝ} : exp (-|δ|) * exp η ≤ exp (η + δ) := by rw [← exp_add, exp_le_exp]; have := neg_abs_le δ; linarith

/-- **Exact failures and units still running: 1.** -/
theorem weibull_keeps {n f w : ℝ} (hw : 0 ≤ w) (x : Fin p → ℝ) (η : ℝ) : Keeps (weibullTerm n f w x) η 1 := by
  refine ⟨zero_le_one, fun δ _ => ⟨mem_univ _, ?_⟩⟩
  simp only [weibullTerm, one_mul, abs_neg, abs_mul, abs_of_nonneg hw, abs_exp]
  have := mul_le_mul_of_nonneg_left (exp_keeps (η := η) (δ := δ)) hw; linarith

/-- `q = x / (exp x - 1)`. -/
noncomputable def qOf (x : ℝ) : ℝ := x / (exp x - 1)

/-- `p = x + q - 1`. -/
noncomputable def pOf (x : ℝ) : ℝ := x + qOf x - 1

lemma q_facts {x : ℝ} (hx : 0 < x) : 0 < qOf x ∧ qOf x ≤ 1 ∧ 0 < pOf x ∧ pOf x ≤ x ∧ x ≤ pOf x * (x + 2 * qOf x) := by
  have e : 0 < exp x - 1 := by have := add_one_lt_exp hx.ne'; linarith
  have q0 : 0 < qOf x := div_pos hx e
  have q1 : qOf x ≤ 1 := (div_le_one e).mpr (by have := add_one_le_exp x; linarith)
  -- `1 - x < q`
  have p0 : 1 - x < qOf x := by
    rw [qOf, lt_div_iff₀ e]
    have h1 := add_one_lt_exp (neg_ne_zero.mpr hx.ne')
    have h2 : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
    have h3 := mul_lt_mul_of_pos_right h1 (exp_pos x)
    nlinarith
  -- `q + x / 2 ≥ 1`
  have m1 : 1 ≤ qOf x + x / 2 := by
    have key : (2 - x) * exp x ≤ 2 + x := by
      have mono : MonotoneOn (fun x : ℝ => 2 + x - (2 - x) * exp x) (Ici 0) := by
        have der : ∀ x : ℝ, HasDerivAt (fun x : ℝ => 2 + x - (2 - x) * exp x) (1 - (1 - x) * exp x) x := fun x => by
          have := ((hasDerivAt_id x).const_add 2).sub (((hasDerivAt_id x).const_sub 2).mul (hasDerivAt_exp x))
          refine this.congr_deriv ?_
          simp only [id]; ring
        refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (der x).continuousAt.continuousWithinAt) (fun x _ => (der x).differentiableAt.differentiableWithinAt) fun x _ => ?_
        rw [(der x).deriv]
        have h1 := add_one_le_exp (-x)
        have h2 : exp (-x) * exp x = 1 := by rw [← exp_add]; simp
        have h3 := mul_le_mul_of_nonneg_right h1 (exp_pos x).le
        nlinarith
      have := mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hx.le) hx.le
      simp only [exp_zero] at this; linarith
    have : 1 - x / 2 ≤ qOf x := by rw [qOf, le_div_iff₀ e]; nlinarith
    linarith
  refine ⟨q0, q1, by unfold pOf; linarith, by unfold pOf; linarith, ?_⟩
  unfold pOf
  nlinarith [mul_nonneg (sub_nonneg.mpr m1) (show 0 ≤ x + 2 * (qOf x + x / 2) by linarith)]

lemma deriv_q {x : ℝ} (hx : 0 < x) : HasDerivAt qOf (-(qOf x * pOf x) / x) x := by
  have e : 0 < exp x - 1 := by have := add_one_lt_exp hx.ne'; linarith
  refine ((hasDerivAt_id x).div ((hasDerivAt_exp x).sub_const 1) e.ne').congr_deriv ?_
  unfold pOf qOf; simp only [id]; field_simp; ring

/-- `E exp η`. -/
lemma deriv_xe (E η : ℝ) : HasDerivAt (fun η => E * exp η) (E * exp η) η := (hasDerivAt_exp η).const_mul E

lemma deriv_qe {E : ℝ} (hE : 0 < E) (η : ℝ) : HasDerivAt (fun η => qOf (E * exp η)) (-(qOf (E * exp η) * pOf (E * exp η))) η := by
  have hx : 0 < E * exp η := by positivity
  refine (HasDerivAt.comp η (deriv_q hx) (deriv_xe E η)).congr_deriv ?_
  field_simp

/-- A failure in a range of the length `E` that begins `w` after the entry: `-w exp η + log (1 - exp (-E exp η))`. -/
noncomputable def weibullRange (n w E : ℝ) (x : Fin p → ℝ) : Term p :=
  ⟨n, x, fun η => -(w * exp η) + log (1 - exp (-(E * exp η))), fun η => -(w * exp η) + qOf (E * exp η), fun η => -(w * exp η) - qOf (E * exp η) * pOf (E * exp η), univ⟩

lemma weibull_range_fair {n w E : ℝ} (hn : 0 < n) (hw : 0 ≤ w) (hE : 0 < E) (x : Fin p → ℝ) : (weibullRange n w E x).Fair where
  weight := hn
  opened := isOpen_univ
  whole := convex_univ
  slope η _ := by
    have hx : 0 < E * exp η := by positivity
    have h1 : 0 < 1 - exp (-(E * exp η)) := sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos hx))
    refine (((hasDerivAt_exp η).const_mul w).neg.add (((deriv_xe E η).neg.exp.const_sub 1).log h1.ne')).congr_deriv ?_
    have e : 0 < exp (E * exp η) - 1 := by have := add_one_lt_exp hx.ne'; linarith
    simp only [Pi.neg_apply, weibullRange, qOf]
    rw [exp_neg] at h1 ⊢
    congr 1
    have := (exp_pos (E * exp η)).ne'
    field_simp
  bend η _ := (((hasDerivAt_exp η).const_mul w).neg.add (deriv_qe hE η)).congr_deriv (by simp only [weibullRange]; ring)
  concave η _ := by
    obtain ⟨q0, -, p0, -⟩ := q_facts (show 0 < E * exp η by positivity)
    have := mul_pos q0 p0; have := mul_nonneg hw (exp_pos η).le; simp only [weibullRange]; linarith

/-- **A range: `max 1 (2 r E)`**, `r = exp η`. -/
theorem weibull_range_keeps {n w E : ℝ} (hw : 0 ≤ w) (hE : 0 < E) (x : Fin p → ℝ) (η : ℝ) : Keeps (weibullRange n w E x) η (max 1 (2 * exp η * E)) := by
  set c := max 1 (2 * exp η * E) with hc
  have c1 : 1 ≤ c := le_max_left _ _
  refine ⟨by linarith, fun δ hδ => ⟨mem_univ _, ?_⟩⟩
  have d2 : |δ| ≤ log 2 := (le_mul_of_one_le_left (abs_nonneg δ) c1).trans hδ
  have pos : ∀ η, 0 < qOf (E * exp η) * pOf (E * exp η) := fun η => by obtain ⟨q0, -, p0, -⟩ := q_facts (show 0 < E * exp η by positivity); exact mul_pos q0 p0
  have two := keep_of_slope (g := fun η => qOf (E * exp η) * pOf (E * exp η)) (g' := fun η => qOf (E * exp η) * (E * exp η - pOf (E * exp η) * (E * exp η + 2 * qOf (E * exp η) - 1))) (η := η) (δ := δ) (c := c) (fun t _ => ?_) fun t ht => ?_
  · have one : exp (-(c * |δ|)) * (w * exp η) ≤ w * exp (η + δ) := by
      have h1 : exp (-(c * |δ|)) ≤ exp (-|δ|) := exp_le_exp.mpr (by have := le_mul_of_one_le_left (abs_nonneg δ) c1; linarith)
      have h2 := (mul_le_mul_of_nonneg_right h1 (exp_pos η).le).trans exp_keeps
      have := mul_le_mul_of_nonneg_left h2 hw; linarith
    have a : ∀ η, |(weibullRange n w E x).φ'' η| = w * exp η + qOf (E * exp η) * pOf (E * exp η) := fun η => by
      have := pos η; have := mul_nonneg hw (exp_pos η).le
      simp only [weibullRange]; rw [abs_of_nonpos (by linarith)]; ring
    rw [a, a]; linarith
  · have h := deriv_qe hE (η + t * δ)
    refine (h.mul (((deriv_xe E (η + t * δ)).add h).sub_const 1)).congr_deriv ?_
    simp only [pOf, Pi.add_apply]; ring
  · -- `|d log (q p)| ≤ max 1 x`, and `x` at most doubles
    set y := E * exp (η + t * δ) with hy
    have y0 : 0 < y := by positivity
    obtain ⟨q0, q1, p0, p1, r⟩ := q_facts y0
    have yc : y ≤ c := by
      have : exp (η + t * δ) ≤ exp η * 2 := by
        have e2 : exp η * 2 = exp (η + log 2) := by rw [exp_add, exp_log two_pos]
        rw [e2, exp_le_exp]
        have : t * δ ≤ |δ| := (le_abs_self _).trans (by rw [abs_mul, abs_of_nonneg ht.1]; exact mul_le_of_le_one_left (abs_nonneg _) ht.2)
        linarith
      refine le_trans ?_ (le_max_right _ _)
      have := mul_le_mul_of_nonneg_left this hE.le; linarith
    rw [abs_mul, abs_of_pos q0, ← mul_assoc, mul_comm c, mul_assoc]
    refine mul_le_mul_of_nonneg_left (abs_le.mpr ⟨?_, ?_⟩) q0.le
    · have h1 : pOf y * (y + 2 * qOf y - 1) ≤ pOf y * y + y := by nlinarith
      have h2 := mul_le_mul_of_nonneg_right yc p0.le
      linarith
    · have := mul_le_mul_of_nonneg_right c1 p0.le
      linarith

/-! ## A flat LogNormal or Normal -/

/-- An exact failure `w` after its entry: `log η - w η`, `η > 0`. -/
noncomputable def lognormalKnown (n w : ℝ) (x : Fin p → ℝ) : Term p := ⟨n, x, fun η => log η - w * η, fun η => η⁻¹ - w, fun η => -(η ^ 2)⁻¹, Ioi 0⟩

lemma lognormal_known_fair {n : ℝ} (hn : 0 < n) (w : ℝ) (x : Fin p → ℝ) : (lognormalKnown n w x).Fair where
  weight := hn
  opened := isOpen_Ioi
  whole := convex_Ioi 0
  slope η h := ((hasDerivAt_log (ne_of_gt h)).sub ((hasDerivAt_id η).const_mul w)).congr_deriv (by simp only [lognormalKnown]; ring)
  bend η h := (hasDerivAt_inv (ne_of_gt h)).sub_const w
  concave η h := by simp only [lognormalKnown]; have : 0 ≤ (η ^ 2)⁻¹ := by positivity
                    linarith

/-- Half of `log 2` of `η` leaves `η` above 0. -/
lemma stays_above {η δ c : ℝ} (hη : 0 < η) (hc : 2 / η ≤ c) (hδ : c * |δ| ≤ log 2) : 0 < η + δ := by
  have h1 := (mul_le_mul_of_nonneg_right hc (abs_nonneg δ)).trans hδ
  rw [div_mul_eq_mul_div, div_le_iff₀ hη] at h1
  have := log_two_lt_d9; have := neg_abs_le δ; nlinarith

lemma square_keeps {η δ : ℝ} (hη : 0 < η) (h : 0 < η + δ) : exp (-(2 / η * |δ|)) * (η ^ 2)⁻¹ ≤ ((η + δ) ^ 2)⁻¹ := by
  have h1 : (η + δ) ^ 2 ≤ η ^ 2 * exp (2 / η * |δ|) := by
    have a := add_one_le_exp (|δ| / η)
    have b : η + δ ≤ η * exp (|δ| / η) := by
      have := mul_le_mul_of_nonneg_left a hη.le
      have e : η * (|δ| / η + 1) = |δ| + η := by field_simp
      have := le_abs_self δ; linarith
    calc (η + δ) ^ 2 ≤ (η * exp (|δ| / η)) ^ 2 := by gcongr
      _ = _ := by rw [mul_pow, ← exp_nat_mul]; congr 2; push_cast; ring
  rw [exp_neg, ← mul_inv]
  exact inv_anti₀ (by positivity) (by linarith)

/-- **An exact failure: `2 / η`.** -/
theorem lognormal_known_keeps (n w : ℝ) (x : Fin p → ℝ) {η : ℝ} (hη : 0 < η) : Keeps (lognormalKnown n w x) η (2 / η) := by
  refine ⟨by positivity, fun δ hδ => ?_⟩
  have h := stays_above hη le_rfl hδ
  refine ⟨h, ?_⟩
  have a : ∀ η : ℝ, |(lognormalKnown n w x).φ'' η| = (η ^ 2)⁻¹ := fun η => by simp only [lognormalKnown]; rw [abs_neg, abs_of_nonneg (by positivity)]
  rw [a, a]; exact square_keeps hη h

/-- A failure in a range of the length `E` that begins `w` after the entry: `-w η + log (1 - exp (-E η))`. -/
noncomputable def lognormalRange (n w E : ℝ) (x : Fin p → ℝ) : Term p :=
  ⟨n, x, fun η => -(w * η) + log (1 - exp (-(E * η))), fun η => -w + E / (exp (E * η) - 1), fun η => -(E ^ 2 / (4 * sinh (E * η / 2) ^ 2)), Ioi 0⟩

lemma lognormal_range_fair {n w E : ℝ} (hn : 0 < n) (hE : 0 < E) (x : Fin p → ℝ) : (lognormalRange n w E x).Fair where
  weight := hn
  opened := isOpen_Ioi
  whole := convex_Ioi 0
  slope η h := by
    have h : 0 < η := h
    have hx : 0 < E * η := by positivity
    have h1 : 0 < 1 - exp (-(E * η)) := sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos hx))
    have d : HasDerivAt (fun η : ℝ => E * η) E η := by simpa using (hasDerivAt_id η).const_mul E
    have d' : HasDerivAt (fun η : ℝ => w * η) w η := by simpa using (hasDerivAt_id η).const_mul w
    refine (d'.neg.add ((d.neg.exp.const_sub 1).log h1.ne')).congr_deriv ?_
    have e : 0 < exp (E * η) - 1 := by have := add_one_lt_exp hx.ne'; linarith
    simp only [Pi.neg_apply]
    rw [exp_neg] at h1 ⊢
    congr 1
    have := (exp_pos (E * η)).ne'
    field_simp
  bend η h := by
    have h : 0 < η := h
    have hx : 0 < E * η := by positivity
    have e : 0 < exp (E * η) - 1 := by have := add_one_lt_exp hx.ne'; linarith
    have d : HasDerivAt (fun η : ℝ => E * η) E η := by simpa using (hasDerivAt_id η).const_mul E
    refine (((d.exp.sub_const 1).inv e.ne').const_mul E |>.const_add (-w)).congr_deriv ?_
    have s : 4 * sinh (E * η / 2) ^ 2 = (exp (E * η) - 1) ^ 2 / exp (E * η) := by
      have a : exp (E * η) = exp (E * η / 2) ^ 2 := by rw [← exp_nat_mul]; congr 1; push_cast; ring
      rw [sinh_eq, a, exp_neg]; have := (exp_pos (E * η / 2)).ne'; field_simp; ring
    simp only [lognormalRange]
    rw [s]; have := (exp_pos (E * η)).ne'; field_simp
  concave η _ := by simp only [lognormalRange]; have : 0 ≤ E ^ 2 / (4 * sinh (E * η / 2) ^ 2) := by positivity
                    linarith

/-- `sinh (a + h) ≤ sinh a exp (h + h / a)`. -/
lemma sinh_step {a h : ℝ} (ha : 0 < a) (hh : 0 ≤ h) : sinh (a + h) ≤ sinh a * exp (h + h / a) := by
  have sa : 0 < sinh a := sinh_pos_iff.mpr ha
  have e1 : sinh (a + h) = sinh a * exp h + sinh h * exp (-a) := by
    rw [sinh_eq, sinh_eq, sinh_eq, neg_add, exp_add, exp_add]; ring
  -- `sinh h ≤ h exp h`, `a exp (-a) ≤ sinh a`
  have e2 : sinh h ≤ h * exp h := by
    have := add_one_le_exp (-(2 * h))
    have b : exp (-h) = exp h * exp (-(2 * h)) := by rw [← exp_add]; congr 1; ring
    rw [sinh_eq, b]; have := mul_le_mul_of_nonneg_left this (exp_pos h).le; linarith
  have e3 : exp (-a) ≤ sinh a / a := by
    rw [le_div_iff₀ ha, sinh_eq]
    have := add_one_le_exp (2 * a)
    have b : exp a = exp (-a) * exp (2 * a) := by rw [← exp_add]; congr 1; ring
    rw [b]; have := mul_le_mul_of_nonneg_left this (exp_pos (-a)).le; linarith
  have e4 : sinh h * exp (-a) ≤ h * exp h * (sinh a / a) := mul_le_mul e2 e3 (exp_pos _).le (by positivity)
  calc sinh (a + h) ≤ sinh a * exp h * (1 + h / a) := by rw [e1]; have : h * exp h * (sinh a / a) = sinh a * exp h * (h / a) := by ring
                                                         linarith
    _ ≤ sinh a * exp h * exp (h / a) := by have := add_one_le_exp (h / a); gcongr; linarith
    _ = _ := by rw [mul_assoc, ← exp_add]

/-- **A range: `E + 2 / η`.** -/
theorem lognormal_range_keeps (n w : ℝ) {E : ℝ} (hE : 0 < E) (x : Fin p → ℝ) {η : ℝ} (hη : 0 < η) : Keeps (lognormalRange n w E x) η (E + 2 / η) := by
  refine ⟨by positivity, fun δ hδ => ?_⟩
  have h := stays_above hη (by linarith) hδ
  refine ⟨h, ?_⟩
  have a : ∀ η, |(lognormalRange n w E x).φ'' η| = E ^ 2 / (4 * sinh (E * η / 2) ^ 2) := fun η => by simp only [lognormalRange]; rw [abs_neg, abs_of_nonneg (by positivity)]
  rw [a, a]
  have s1 : 0 < sinh (E * η / 2) := sinh_pos_iff.mpr (by positivity)
  have s2 : 0 < sinh (E * (η + δ) / 2) := sinh_pos_iff.mpr (by positivity)
  have key : sinh (E * (η + δ) / 2) ^ 2 ≤ sinh (E * η / 2) ^ 2 * exp ((E + 2 / η) * |δ|) := by
    have k : sinh (E * (η + δ) / 2) ≤ sinh (E * η / 2) * exp (E * |δ| / 2 + E * |δ| / 2 / (E * η / 2)) := by
      refine le_trans (sinh_le_sinh.mpr ?_) (sinh_step (by positivity) (by positivity))
      have := le_abs_self δ; have := mul_le_mul_of_nonneg_left this hE.le; linarith
    calc sinh (E * (η + δ) / 2) ^ 2 ≤ (sinh (E * η / 2) * exp (E * |δ| / 2 + E * |δ| / 2 / (E * η / 2))) ^ 2 := by gcongr
      _ = _ := by rw [mul_pow, ← exp_nat_mul]; congr 2; push_cast; field_simp
  rw [exp_neg, inv_mul_eq_div, div_div]
  exact div_le_div_of_nonneg_left (by positivity) (by positivity) (by linarith)

/-- A unit still running, with a rate above 0: a line, on which nothing bends. -/
noncomputable def lognormalRunning (n w : ℝ) (x : Fin p → ℝ) : Term p := ⟨n, x, fun η => -(w * η), fun _ => -w, fun _ => 0, univ⟩

lemma lognormal_running_fair {n : ℝ} (hn : 0 < n) (w : ℝ) (x : Fin p → ℝ) : (lognormalRunning n w x).Fair where
  weight := hn
  opened := isOpen_univ
  whole := convex_univ
  slope η _ := ((hasDerivAt_id η).const_mul w).neg.congr_deriv (by simp only [lognormalRunning]; ring)
  bend η _ := hasDerivAt_const η _
  concave _ _ := le_rfl

/-- **A unit still running: 0.** -/
theorem lognormal_running_keeps (n w : ℝ) (x : Fin p → ℝ) (η : ℝ) : Keeps (lognormalRunning n w x) η 0 := ⟨le_rfl, fun _ _ => ⟨mem_univ _, by simp [lognormalRunning]⟩⟩

/-! ## The law `exp (-η v)` in a window -/

/-- An exact failure at `v` in the window from `l` to `r`, both finite: `-η v - log ∫ exp (-η v)`. -/
noncomputable def shutTerm (n v l r : ℝ) (x : Fin p → ℝ) : Term p :=
  ⟨n, x, fun η => -(η * v) - log (tiltInt (volume.restrict (Ioo l r)) (fun y => -y) 0 η), fun η => -v - tiltMean (volume.restrict (Ioo l r)) (fun y => -y) η, fun η => -tiltVar (volume.restrict (Ioo l r)) (fun y => -y) η, univ⟩

section Shut
variable {l r : ℝ} (hlr : l < r)
include hlr

lemma shut_facts : AEMeasurable (fun y : ℝ => -y) (volume.restrict (Ioo l r)) ∧ (∀ᵐ y ∂volume.restrict (Ioo l r), -r ≤ -y) ∧ (∀ᵐ y ∂volume.restrict (Ioo l r), -y ≤ -l) ∧ ∀ c, ¬ (fun y : ℝ => -y) =ᵐ[volume.restrict (Ioo l r)] fun _ => c := by
  refine ⟨by fun_prop, ?_, ?_, fun c h => ?_⟩
  · filter_upwards [ae_restrict_mem measurableSet_Ioo] with y hy; linarith [hy.2]
  · filter_upwards [ae_restrict_mem measurableSet_Ioo] with y hy; linarith [hy.1]
  · have h1 : volume.restrict (Ioo l r) {y | ¬ -y = c} = 0 := ae_iff.mp h
    rw [Measure.restrict_apply' measurableSet_Ioo] at h1
    have h2 : volume (Ioo l r) ≤ 0 := by
      have a : Ioo l r ⊆ {y | ¬ -y = c} ∩ Ioo l r ∪ {-c} := fun y hy => by
        by_cases e : -y = c
        · exact .inr (by rw [mem_singleton_iff, ← e, neg_neg])
        · exact .inl ⟨e, hy⟩
      exact (measure_mono a).trans ((measure_union_le _ _).trans (by rw [h1, Real.volume_singleton, add_zero]))
    rw [Real.volume_Ioo, nonpos_iff_eq_zero, ENNReal.ofReal_eq_zero] at h2
    linarith

lemma shut_term_fair {n : ℝ} (hn : 0 < n) (v : ℝ) (x : Fin p → ℝ) : (shutTerm n v l r x).Fair := by
  obtain ⟨h1, h2, h3, h4⟩ := shut_facts hlr
  have hb := fun η => bounded_all h1 h2 h3 η
  have hp := fun η => tiltInt_pos (hb η) (measure_ne_zero h4)
  refine ⟨hn, isOpen_univ, convex_univ, fun η _ => ?_, fun η _ => ?_, fun η _ => neg_nonpos.mpr (tiltVar_pos (hb η) (hp η) h4).le⟩
  · refine (((hasDerivAt_id η).mul_const v).neg.sub ((hasDeriv_tiltInt (hb η) 0).log (hp η).ne')).congr_deriv ?_
    simp only [shutTerm, tiltMean]; ring
  · exact (hasDeriv_tiltMean (hb η) (hp η)).const_sub (-v)

/-- **A window that is shut: its width.** -/
theorem shut_window_keeps (n v : ℝ) (x : Fin p → ℝ) (η : ℝ) : Keeps (shutTerm n v l r x) η (r - l) := by
  obtain ⟨h1, h2, h3, h4⟩ := shut_facts hlr
  have hb := fun η => bounded_all h1 h2 h3 η
  have hp := fun η => tiltInt_pos (hb η) (measure_ne_zero h4)
  refine ⟨by linarith, fun δ _ => ⟨mem_univ _, ?_⟩⟩
  have a : ∀ η, |(shutTerm n v l r x).φ'' η| = tiltVar (volume.restrict (Ioo l r)) (fun y => -y) η := fun η => by simp only [shutTerm]; rw [abs_neg, abs_of_pos (tiltVar_pos (hb η) (hp η) h4)]
  rw [a, a]
  refine keep_of_slope (g' := tiltThird (volume.restrict (Ioo l r)) fun y => -y) (fun t _ => hasDeriv_tiltVar (hb _) (hp _) (.of_forall fun b => ⟨hb b, hp b⟩)) fun t _ => ?_
  have := third_bounded h1 h2 h3 h4 (η + t * δ)
  rwa [neg_sub_neg] at this

end Shut

/-- **A window open to the right, from `l`: `2 / η`.** Its rows are those of a flat LogNormal, with the time from `l` on. -/
theorem open_right (n v l : ℝ) (x : Fin p → ℝ) {η : ℝ} (hη : 0 < η) :
    (∀ η, 0 < η → (lognormalKnown n (v - l) x).φ η = -(η * v) - log (∫ y in Ioi l, exp (η * -y))) ∧ Keeps (lognormalKnown n (v - l) x) η (2 / |η|) := by
  refine ⟨fun η hη => ?_, by rw [abs_of_pos hη]; exact lognormal_known_keeps _ _ _ hη⟩
  have e : ∫ y in Ioi l, exp (η * -y) = exp (-(η * l)) / η := by
    have := integral_exp_mul_Ioi (a := -η) (by linarith) l
    rw [show (fun y : ℝ => exp (η * -y)) = fun y => exp (-η * y) from funext fun y => by ring_nf, this]
    rw [neg_div_neg_eq]; ring_nf
  rw [e, log_div (exp_pos _).ne' hη.ne', log_exp]; simp only [lognormalKnown]; ring

/-- An exact failure at `v` in a window open to the left, up to `r`: `-η v - log ∫ exp (-η v)`, `η < 0`. -/
noncomputable def leftTerm (n v r : ℝ) (x : Fin p → ℝ) : Term p := ⟨n, x, fun η => log (-η) + η * (r - v), fun η => η⁻¹ + (r - v), fun η => -(η ^ 2)⁻¹, Iio 0⟩

lemma left_term_fair {n : ℝ} (hn : 0 < n) (v r : ℝ) (x : Fin p → ℝ) : (leftTerm n v r x).Fair where
  weight := hn
  opened := isOpen_Iio
  whole := convex_Iio 0
  slope η h := by
    have h : η < 0 := h
    exact (((hasDerivAt_id η).neg.log (by simp only [Pi.neg_apply, id]; linarith)).add ((hasDerivAt_id η).mul_const (r - v))).congr_deriv (by simp only [leftTerm, Pi.neg_apply, id, neg_div_neg_eq, one_div, one_mul])
  bend η h := (hasDerivAt_inv (ne_of_lt h)).add_const (r - v)
  concave η h := by simp only [leftTerm]; have : 0 ≤ (η ^ 2)⁻¹ := by positivity
                    linarith

/-- **A window open to the left, up to `r`: `2 / |η|`.** -/
theorem open_left (n v r : ℝ) (x : Fin p → ℝ) {η : ℝ} (hη : η < 0) : (∀ η, η < 0 → (leftTerm n v r x).φ η = -(η * v) - log (∫ y in Iio r, exp (η * -y))) ∧ Keeps (leftTerm n v r x) η (2 / |η|) := by
  refine ⟨fun η hη => ?_, by positivity, fun δ hδ => ?_⟩
  · have e : ∫ y in Iio r, exp (η * -y) = exp (-(η * r)) / -η := by
      have := integral_exp_mul_Iic (a := -η) (by linarith) r
      rw [← integral_Iic_eq_integral_Iio, show (fun y : ℝ => exp (η * -y)) = fun y => exp (-η * y) from funext fun y => by ring_nf, this]; ring_nf
    rw [e, log_div (exp_pos _).ne' (by linarith), log_exp]; simp only [leftTerm]; ring
  · have h0 : 0 < -η := by linarith
    rw [abs_of_neg hη] at hδ ⊢
    have h := stays_above (η := -η) (δ := -δ) h0 le_rfl (by rwa [abs_neg])
    refine ⟨show η + δ < 0 by linarith, ?_⟩
    have a : ∀ η : ℝ, |(leftTerm n v r x).φ'' η| = (η ^ 2)⁻¹ := fun η => by simp only [leftTerm]; rw [abs_neg, abs_of_nonneg (by positivity)]
    have k := square_keeps h0 h
    rw [abs_neg, neg_sq, show (-η + -δ) ^ 2 = (η + δ) ^ 2 by ring] at k
    rw [a, a]; exact k

end Surpyval.TruncatedClimbRows

#print axioms Surpyval.TruncatedClimbRows.weibull_keeps
#print axioms Surpyval.TruncatedClimbRows.weibull_range_keeps
#print axioms Surpyval.TruncatedClimbRows.lognormal_known_keeps
#print axioms Surpyval.TruncatedClimbRows.lognormal_range_keeps
#print axioms Surpyval.TruncatedClimbRows.lognormal_running_keeps
#print axioms Surpyval.TruncatedClimbRows.shut_window_keeps
#print axioms Surpyval.TruncatedClimbRows.open_right
#print axioms Surpyval.TruncatedClimbRows.open_left
