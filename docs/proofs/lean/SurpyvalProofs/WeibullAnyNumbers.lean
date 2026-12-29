import SurpyvalProofs.CeilingRows

/-!
# The slopes of the log of a chance to have failed: Lemma 2

`docs/proofs/weibull_direct_any.rst`, Lemma 2. `G z = log (1 - exp (-z))` in `ζ = log z`, its three slopes `etaOf z`, `-second z` and `thirdOf z`, and their bounds. That the second is at most 0.42 and the third at most 0.43 in size is
shown by whole numbers: on each of 1,023 stretches of `z` from 1/128 to 8 the bounds follow from those of `exp` at the ends (`run_sound`), and the kernel of Lean works them out (`run_all`).
-/

open Real Set Filter Topology

namespace Surpyval.WeibullAnyNumbers

/-- `z + η - 1`, and `-G₂ = η (z + η - 1)`. -/
noncomputable def lift (z : ℝ) : ℝ := z + etaOf z - 1
noncomputable def second (z : ℝ) : ℝ := etaOf z * lift z

/-- `G₃ = η ((z + η - 1) (z + 2 η - 1) - z)`. -/
noncomputable def thirdOf (z : ℝ) : ℝ := etaOf z * (lift z * (z + 2 * etaOf z - 1) - z)

section
variable {z : ℝ}

lemma eta_ge_half (hz : 0 < z) : 1 - z / 2 ≤ etaOf z := by
  have h0 := expm1_pos hz
  -- `(2 - z) e^z ≤ 2 + z`
  have key : (2 - z) * exp z ≤ 2 + z := by
    have mono : AntitoneOn (fun x : ℝ => (2 - x) * exp x - (2 + x)) (Ici 0) := by
      refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici 0) (by fun_prop) (f' := fun x => (1 - x) * exp x - 1) (fun x _ => ?_) fun x hx => ?_
      · refine (((((hasDerivAt_id x).const_sub 2).mul (Real.hasDerivAt_exp x)).sub ((hasDerivAt_id x).const_add 2)).congr_deriv ?_).hasDerivWithinAt
        simp only [id]; ring
      · have a := add_one_le_exp (-x)
        have b := mul_le_mul_of_nonneg_right a (exp_pos x).le
        rw [← exp_add, neg_add_cancel, exp_zero] at b; linarith
    have := mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr hz.le) hz.le
    simp only [exp_zero] at this; linarith
  rw [etaOf, le_div_iff₀ h0]; linarith

lemma lift_pos (hz : 0 < z) : 0 < lift z := by have := eta_ge_half hz; unfold lift; linarith
lemma lift_le (hz : 0 < z) : lift z ≤ z := by have := etaOf_lt_one hz; unfold lift; linarith

/-- `z + η` rises. -/
lemma lift_mono {v w : ℝ} (hv : 0 < v) (h : v ≤ w) : lift v ≤ lift w := by have := restOf_anti hv h; unfold lift; linarith

/-- `z + 2 η` rises. -/
lemma twice_mono {v w : ℝ} (hv : 0 < v) (h : v ≤ w) : v + 2 * etaOf v ≤ w + 2 * etaOf w := by
  have mono : MonotoneOn (fun x => x + 2 * etaOf x) (Ioi 0) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi 0) (f' := fun x => 1 + 2 * (etaOf x * (1 - x - etaOf x) / x)) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
    · exact (continuousAt_id.add ((hasDeriv_etaOf hx).continuousAt.const_mul 2)).continuousWithinAt
    · exact ((hasDerivAt_id x).add ((hasDeriv_etaOf (interior_subset hx)).const_mul 2)).hasDerivWithinAt
    · have hx : 0 < x := interior_subset hx
      -- `η (x + η - 1) ≤ x / 2`
      have h0 := expm1_pos hx
      have a := chiOf_le hx
      have b := etaOf_chiOf hx
      have c := eta_ge_half hx
      have key : etaOf x * lift x ≤ x / 2 := by
        -- `η (x + η) = 1 - χ ≤ 1` and `η ≥ 1 - x / 2`
        have d := chiOf_nonneg hx
        unfold lift; nlinarith
      have e : 1 + 2 * (etaOf x * (1 - x - etaOf x) / x) = 2 * (x / 2 - etaOf x * lift x) / x := by unfold lift; field_simp; ring
      rw [e]; exact div_nonneg (by linarith) hx.le
  exact mono hv (hv.trans_le h) h

/-- **Lemma 2**, the slopes in `ζ = log z`. -/
lemma g_slopes (ζ : ℝ) : HasDerivAt (fun ζ => log (1 - exp (-exp ζ))) (etaOf (exp ζ)) ζ ∧ HasDerivAt (fun ζ => etaOf (exp ζ)) (-second (exp ζ)) ζ ∧
    HasDerivAt (fun ζ => -second (exp ζ)) (thirdOf (exp ζ)) ζ := by
  have hz := exp_pos ζ
  have e1 : HasDerivAt (fun ζ => etaOf (exp ζ)) (-second (exp ζ)) ζ := by
    refine ((hasDeriv_etaOf hz).comp ζ (Real.hasDerivAt_exp ζ)).congr_deriv ?_
    unfold second lift; field_simp; ring
  refine ⟨?_, e1, ?_⟩
  · refine ((hasDeriv_logFail hz).comp ζ (Real.hasDerivAt_exp ζ)).congr_deriv ?_
    have := hz.ne'; field_simp
  · refine ((e1.mul (((Real.hasDerivAt_exp ζ).add e1).sub_const 1)).neg.congr_of_eventuallyEq (Eventually.of_forall fun x => rfl)).congr_deriv ?_
    simp only [Pi.add_apply]; unfold thirdOf second lift; ring

lemma second_pos (hz : 0 < z) : 0 < second z := mul_pos (etaOf_pos hz) (lift_pos hz)

lemma second_le_eta (hz : 0 < z) : second z ≤ etaOf z * z := mul_le_mul_of_nonneg_left (lift_le hz) (etaOf_pos hz).le

lemma second_le_z (hz : 0 < z) : second z ≤ z := (second_le_eta hz).trans (mul_le_of_le_one_left hz.le (etaOf_lt_one hz).le)

lemma third_bounds (hz : 0 < z) : -(etaOf z * z) ≤ thirdOf z ∧ thirdOf z ≤ etaOf z * z ^ 2 := by
  have h0 := etaOf_pos hz
  have h1 := eta_ge_half hz
  have h2 := etaOf_lt_one hz
  have h3 := lift_pos hz
  have h4 := lift_le hz
  have a : 1 ≤ z + 2 * etaOf z - 1 := by linarith
  have b : z + 2 * etaOf z - 1 ≤ z + 1 := by linarith
  have p1 : 0 ≤ lift z * (z + 2 * etaOf z - 1) := mul_nonneg h3.le (by linarith)
  have p2 : lift z * (z + 2 * etaOf z - 1) ≤ z * (z + 1) := mul_le_mul h4 b (by linarith) hz.le
  constructor
  · have := mul_nonneg h0.le p1; unfold thirdOf; linarith
  · have := mul_le_mul_of_nonneg_left (show lift z * (z + 2 * etaOf z - 1) - z ≤ z ^ 2 by linarith) h0.le; exact this

/-- `z η < 1`. -/
lemma z_eta (hz : 0 < z) : etaOf z * z ≤ 1 := by
  have b := etaOf_chiOf hz
  have c := chiOf_nonneg hz
  have := sq_nonneg (etaOf z)
  nlinarith

lemma third_le_z (hz : 0 < z) : |thirdOf z| ≤ z := by
  obtain ⟨a, b⟩ := third_bounds hz
  have h0 := etaOf_pos hz
  have c : etaOf z * z ≤ z := mul_le_of_le_one_left hz.le (etaOf_lt_one hz).le
  have d : etaOf z * z ^ 2 ≤ z := by have := mul_le_mul_of_nonneg_right (z_eta hz) hz.le; linarith
  exact abs_le.mpr ⟨by linarith, by linarith⟩

lemma third_le_eta (hz : 1 ≤ z) : |thirdOf z| ≤ etaOf z * z ^ 2 := by
  have z0 : 0 < z := by linarith
  obtain ⟨a, b⟩ := third_bounds z0
  have := mul_le_mul_of_nonneg_left (show z ≤ z ^ 2 by nlinarith) (etaOf_pos z0).le
  exact abs_le.mpr ⟨by linarith, b⟩

/-- `z ^ m η` falls from `c` on, if `(m + 1) (1 - e^(-c)) ≤ c`. -/
lemma power_eta_anti {m : ℕ} {c : ℝ} (hc : 0 < c) (h : ((m : ℝ) + 1) * (1 - exp (-c)) ≤ c) {v w : ℝ} (hv : c ≤ v) (hvw : v ≤ w) : etaOf w * w ^ m ≤ etaOf v * v ^ m := by
  -- the condition holds further on
  have all : ∀ x ≥ c, ((m : ℝ) + 1) * (1 - exp (-x)) ≤ x := fun x hx => by
    have x0 : 0 < x := hc.trans_le hx
    have l1 : c / x ≤ 1 := (div_le_one x0).mpr hx
    have k := convexOn_exp.2 (mem_univ (-x)) (mem_univ 0) (div_pos hc x0).le (sub_nonneg.mpr l1) (by ring : c / x + (1 - c / x) = 1)
    have e : c / x * -x = -c := by field_simp
    simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one, e] at k
    have k2 := mul_le_mul_of_nonneg_left k (show (0 : ℝ) ≤ (m : ℝ) + 1 by positivity)
    have k3 : c / x * (((m : ℝ) + 1) * (1 - exp (-x))) ≤ c / x * x := by rw [div_mul_cancel₀ _ x0.ne']; linarith
    exact le_of_mul_le_mul_left k3 (div_pos hc x0)
  have anti : AntitoneOn (fun x => etaOf x * x ^ m) (Ici c) := by
    refine antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ici c) (f' := fun x => etaOf x * (1 - x - etaOf x) / x * x ^ m + etaOf x * (m * x ^ (m - 1))) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
    · exact ((hasDeriv_etaOf (hc.trans_le hx)).continuousAt.mul (by fun_prop)).continuousWithinAt
    · exact ((hasDeriv_etaOf (hc.trans_le (interior_subset hx))).mul (hasDerivAt_pow m x)).hasDerivWithinAt
    · have hx : c ≤ x := interior_subset hx
      have x0 := hc.trans_le hx
      have e0 := expm1_pos x0
      have k := all x hx
      -- `x + η = x / (1 - e^(-x))`
      have e1 : (m : ℝ) + 1 ≤ x + etaOf x := by
        have e2 : x + etaOf x = x * exp x / (exp x - 1) := by unfold etaOf; field_simp; ring
        rw [e2, le_div_iff₀ e0]
        have e3 := mul_le_mul_of_nonneg_right k (exp_pos x).le
        have e4 : exp (-x) * exp x = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
        nlinarith
      have e5 : etaOf x * (1 - x - etaOf x) / x * x ^ m + etaOf x * (m * x ^ (m - 1)) = etaOf x * x ^ m / x * (m + 1 - (x + etaOf x)) := by
        rcases m with _ | m
        · simp; ring
        · rw [Nat.add_sub_cancel, pow_succ]; field_simp; ring
      rw [e5]
      exact mul_nonpos_of_nonneg_of_nonpos (by have := etaOf_pos x0; positivity) (by linarith)
  exact anti hv (hv.trans hvw) hvw
end

/-! ## 0.42 and 0.43 -/

/-- The unit of the numbers for `exp`, and that for `z` and `η`: `z = k / 128` is `k * 10 ^ 7` of the second. -/
def big : ℕ := 10 ^ 14
def unit : ℕ := 1280000000

/-- `η` at `k / 128` from above and below, from bounds `lo` and `hi` of `exp (k / 128)`. -/
def etaUp (k lo : ℕ) : ℕ := k * 10000000 * big / (lo - big) + 1
def etaDown (k hi : ℕ) : ℕ := k * 10000000 * big / (hi - big)

/-- The next bounds of `exp`. `1.0078430972064479 ≤ exp (1 / 128) ≤ 1.0078430972064480`. -/
def nextLo (lo : ℕ) : ℕ := lo * 100784309720644 / big
def nextHi (hi : ℕ) : ℕ := hi * 100784309720645 / big + 1

/-- What is asked of the numbers of one stretch: `e` and `d` are bounds of `η` at its start and `f` at its end. -/
def check (B U t lo k e f d : ℕ) : Bool :=
  decide (B < lo ∧ (0 : ℤ) ≤ (k : ℤ) * t + d - U ∧ (0 : ℤ) ≤ (k : ℤ) * t + 2 * d - U ∧ (100 : ℤ) * (e * (((k : ℤ) + 1) * t + f - U)) ≤ 42 * (U : ℤ) ^ 2 ∧
    (100 : ℤ) * (e * ((((k : ℤ) + 1) * t + f - U) * (((k : ℤ) + 1) * t + 2 * f - U) - (k : ℤ) * t * U)) ≤ 43 * (U : ℤ) ^ 3 ∧
    (100 : ℤ) * (e * (((k : ℤ) + 1) * t * U - ((k : ℤ) * t + d - U) * ((k : ℤ) * t + 2 * d - U))) ≤ 43 * (U : ℤ) ^ 3)

/-- One stretch, from `k / 128` to `(k + 1) / 128`. -/
def cellOk (k lo hi : ℕ) : Bool := check big unit 10000000 lo k (etaUp k lo) (etaUp (k + 1) (nextLo lo)) (etaDown k hi)

/-- `n` stretches from `k / 128` on. -/
def run : ℕ → ℕ → ℕ → ℕ → Bool
  | 0, _, _, _ => true
  | n + 1, k, lo, hi => cellOk k lo hi && run n (k + 1) (nextLo lo) (nextHi hi)

/-- The kernel works them out: from 1/128 to 8. -/
theorem run_all : run 1023 1 100784309720644 100784309720645 = true := by decide +kernel

/-- `lo` and `hi` are bounds of `exp (k / 128)`. -/
def Holds (k lo hi : ℕ) : Prop := (lo : ℝ) / big ≤ exp (k / 128) ∧ exp (k / 128) ≤ (hi : ℝ) / big

lemma big_pos : (0 : ℝ) < (big : ℕ) := by norm_num [big]

lemma floor_le (a b : ℕ) : ((a / b : ℕ) : ℝ) ≤ (a : ℝ) / b := Nat.cast_div_le
lemma le_ceil (a : ℕ) {b : ℕ} (hb : 0 < b) : (a : ℝ) / b ≤ ((a / b + 1 : ℕ) : ℝ) := by
  rw [div_le_iff₀ (by exact_mod_cast hb)]
  have := (Nat.lt_div_mul_add (a := a) hb).le
  exact_mod_cast this.trans (by ring_nf; exact le_rfl)

lemma start_holds : (1.00784309720644 : ℝ) ≤ exp (1 / 128) ∧ exp (1 / 128) ≤ 1.00784309720645 := by
  constructor
  · refine le_trans ?_ (sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 128) 7)
    norm_num [Finset.sum_range_succ, Nat.factorial]
  · refine (exp_bound' (by norm_num : (0 : ℝ) ≤ 1 / 128) (by norm_num) (n := 7) (by norm_num)).trans ?_
    norm_num [Finset.sum_range_succ, Nat.factorial]

lemma next_holds {k lo hi : ℕ} (h : Holds k lo hi) : Holds (k + 1) (nextLo lo) (nextHi hi) := by
  have e : exp (((k + 1 : ℕ) : ℝ) / 128) = exp (k / 128) * exp (1 / 128) := by rw [← exp_add]; congr 1; push_cast; ring
  obtain ⟨s1, s2⟩ := start_holds
  have B := big_pos
  have hb : (big : ℝ) = 10 ^ 14 := by norm_num [big]
  constructor
  · rw [e]
    have a : (nextLo lo : ℝ) ≤ (lo * 100784309720644 : ℕ) / big := floor_le _ _
    have b : (lo : ℝ) / big * 1.00784309720644 ≤ exp (k / 128) * exp (1 / 128) := mul_le_mul h.1 s1 (by norm_num) (exp_pos _).le
    refine le_trans ?_ b
    rw [div_le_iff₀ B]; refine a.trans (le_of_eq ?_); push_cast; rw [hb]; field_simp; norm_num; ring
  · rw [e]
    have a : ((hi * 100784309720645 : ℕ) : ℝ) / big ≤ nextHi hi := le_ceil _ (by norm_num [big])
    have b : exp (k / 128) * exp (1 / 128) ≤ (hi : ℝ) / big * 1.00784309720645 := mul_le_mul h.2 s2 (exp_pos _).le (div_nonneg (Nat.cast_nonneg _) B.le)
    refine b.trans ?_
    rw [le_div_iff₀ B]; refine le_trans (le_of_eq ?_) a; push_cast; rw [hb]; field_simp; norm_num; ring

lemma unit_pos : (0 : ℝ) < (unit : ℕ) := by norm_num [unit]

/-- The bounds of `η`. -/
lemma eta_holds {k lo hi : ℕ} (hk : 0 < k) (h : Holds k lo hi) (hl : big < lo) :
    etaOf (k / 128) ≤ (etaUp k lo : ℝ) / unit ∧ (etaDown k hi : ℝ) / unit ≤ etaOf (k / 128) := by
  have B := big_pos
  have U := unit_pos
  have hu : (unit : ℝ) = 128 * 10000000 := by norm_num [unit]
  have k0 : (0 : ℝ) < k := by exact_mod_cast hk
  have z0 : (0 : ℝ) < k / 128 := by positivity
  have E := expm1_pos z0
  have hh : big < hi := by
    have : (lo : ℝ) / big ≤ hi / big := h.1.trans h.2
    have : (lo : ℝ) ≤ hi := (div_le_div_iff_of_pos_right B).mp this
    exact hl.trans_le (by exact_mod_cast this)
  have hl' : (0 : ℝ) < (lo : ℝ) - big := sub_pos.mpr (by exact_mod_cast hl)
  have hh' : (0 : ℝ) < (hi : ℝ) - big := sub_pos.mpr (by exact_mod_cast hh)
  constructor
  · have a : ((k * 10000000 * big : ℕ) : ℝ) / ((lo - big : ℕ) : ℝ) ≤ etaUp k lo := le_ceil _ (Nat.sub_pos_of_lt hl)
    rw [Nat.cast_sub hl.le] at a
    rw [le_div_iff₀ U]
    refine le_trans ?_ a
    have : (lo - big : ℝ) / big ≤ exp (k / 128) - 1 := by rw [sub_div, div_self B.ne']; linarith [h.1]
    unfold etaOf
    rw [le_div_iff₀ hl', div_mul_eq_mul_div, div_mul_eq_mul_div, div_le_iff₀ E]
    rw [div_le_iff₀ B] at this
    push_cast; rw [hu]
    have := mul_le_mul_of_nonneg_left this (show (0 : ℝ) ≤ k * 10000000 by positivity)
    linarith
  · have a : (etaDown k hi : ℝ) ≤ ((k * 10000000 * big : ℕ) : ℝ) / ((hi - big : ℕ) : ℝ) := floor_le _ _
    rw [Nat.cast_sub hh.le] at a
    rw [div_le_iff₀ U]
    refine a.trans ?_
    have : exp (k / 128) - 1 ≤ (hi - big : ℝ) / big := by rw [sub_div, div_self B.ne']; linarith [h.2]
    unfold etaOf
    rw [div_le_iff₀ hh', div_mul_eq_mul_div, div_mul_eq_mul_div, le_div_iff₀ E]
    rw [le_div_iff₀ B] at this
    push_cast; rw [hu]
    have := mul_le_mul_of_nonneg_left this (show (0 : ℝ) ≤ k * 10000000 by positivity)
    linarith

/-- What is shown on a stretch. -/
def Small (z : ℝ) : Prop := second z ≤ 0.42 ∧ |thirdOf z| ≤ 0.43

lemma step_big {B l A : ℕ} (hB : 0 < B) (hA : B ≤ A) (h : B < l) : B < l * A / B := by
  refine Nat.succ_le_iff.mp ((Nat.le_div_iff_mul_le hB).mpr ?_)
  exact (Nat.mul_le_mul_right B (Nat.succ_le_iff.mpr h)).trans (Nat.mul_le_mul_left l hA)

lemma next_big {lo : ℕ} (h : big < lo) : big < nextLo lo := step_big (by norm_num [big]) (by norm_num [big]) h

/-- What the check of a stretch says. -/
lemma check_says {B U t lo k e f d : ℕ} (hc : check B U t lo k e f d = true) : B < lo ∧ (0 : ℝ) ≤ (k : ℝ) * t + d - U ∧ (0 : ℝ) ≤ (k : ℝ) * t + 2 * d - U ∧
    (100 : ℝ) * (e * (((k : ℝ) + 1) * t + f - U)) ≤ 42 * (U : ℝ) ^ 2 ∧
    (100 : ℝ) * (e * ((((k : ℝ) + 1) * t + f - U) * (((k : ℝ) + 1) * t + 2 * f - U) - (k : ℝ) * t * U)) ≤ 43 * (U : ℝ) ^ 3 ∧
    (100 : ℝ) * (e * (((k : ℝ) + 1) * t * U - ((k : ℝ) * t + d - U) * ((k : ℝ) * t + 2 * d - U))) ≤ 43 * (U : ℝ) ^ 3 := by
  obtain ⟨c0, c1, c2, c3, c4, c5⟩ := of_decide_eq_true hc
  exact ⟨c0, by exact_mod_cast c1, by exact_mod_cast c2, by exact_mod_cast c3, by exact_mod_cast c4, by exact_mod_cast c5⟩

lemma cell_sound {k lo hi : ℕ} (hk : 0 < k) (h : Holds k lo hi) (hc : cellOk k lo hi = true) {z : ℝ} (h1 : (k : ℝ) / 128 ≤ z) (h2 : z ≤ ((k + 1 : ℕ) : ℝ) / 128) : Small z := by
  obtain ⟨c0, c1, c2, c3, c4, c5⟩ := check_says hc
  rw [show ((10000000 : ℕ) : ℝ) = 10000000 by norm_num] at c1 c2 c3 c4 c5
  have U := unit_pos
  have hu : (unit : ℝ) = 128 * 10000000 := by norm_num [unit]
  have k0 : (0 : ℝ) < k := by exact_mod_cast hk
  have a0 : (0 : ℝ) < (k : ℝ) / 128 := by positivity
  have z0 := a0.trans_le h1
  have b0 : (0 : ℝ) < ((k + 1 : ℕ) : ℝ) / 128 := z0.trans_le h2
  have hn := next_holds h
  have n0 : big < nextLo lo := next_big c0
  obtain ⟨e1, e2⟩ := eta_holds hk h c0
  obtain ⟨f1, -⟩ := eta_holds (Nat.succ_pos k) hn n0
  -- in real numbers
  set e := (etaUp k lo : ℝ) / unit with he
  set d := (etaDown k hi : ℝ) / unit with hd
  set f := (etaUp (k + 1) (nextLo lo) : ℝ) / unit with hf
  set a := (k : ℝ) / 128 with ha
  set b := ((k + 1 : ℕ) : ℝ) / 128 with hb
  have ea : a * unit = k * 10000000 := by rw [ha, hu]; ring
  have eb : b * unit = (k + 1) * 10000000 := by rw [hb, hu]; push_cast; ring
  have ee : e * unit = etaUp k lo := div_mul_cancel₀ _ U.ne'
  have ed : d * unit = etaDown k hi := div_mul_cancel₀ _ U.ne'
  have ef : f * unit = etaUp (k + 1) (nextLo lo) := div_mul_cancel₀ _ U.ne'
  have r1 : 0 ≤ a + d - 1 := by
    have : (0 : ℝ) ≤ (k : ℝ) * 10000000 + etaDown k hi - unit := c1
    rw [← ea, ← ed] at this
    have : 0 ≤ (a + d - 1) * unit := by linarith
    exact nonneg_of_mul_nonneg_left this U
  have r2 : 0 ≤ a + 2 * d - 1 := by
    have : (0 : ℝ) ≤ (k : ℝ) * 10000000 + 2 * etaDown k hi - unit := c2
    rw [← ea, ← ed] at this
    have : 0 ≤ (a + 2 * d - 1) * unit := by linarith
    exact nonneg_of_mul_nonneg_left this U
  have r3 : e * (b + f - 1) ≤ 0.42 := by
    have : (100 : ℝ) * (etaUp k lo * (((k : ℝ) + 1) * 10000000 + etaUp (k + 1) (nextLo lo) - unit)) ≤ 42 * (unit : ℝ) ^ 2 := c3
    rw [← ee, ← eb, ← ef] at this
    have : e * (b + f - 1) * (unit : ℝ) ^ 2 ≤ 0.42 * (unit : ℝ) ^ 2 := by linarith
    exact le_of_mul_le_mul_right this (pow_pos U 2)
  have r4 : e * ((b + f - 1) * (b + 2 * f - 1) - a) ≤ 0.43 := by
    have : (100 : ℝ) * (etaUp k lo * ((((k : ℝ) + 1) * 10000000 + etaUp (k + 1) (nextLo lo) - unit) * (((k : ℝ) + 1) * 10000000 + 2 * etaUp (k + 1) (nextLo lo) - unit) - (k : ℝ) * 10000000 * unit)) ≤ 43 * (unit : ℝ) ^ 3 := c4
    rw [← ee, ← eb, ← ef, ← ea] at this
    have : e * ((b + f - 1) * (b + 2 * f - 1) - a) * (unit : ℝ) ^ 3 ≤ 0.43 * (unit : ℝ) ^ 3 := by linarith
    exact le_of_mul_le_mul_right this (pow_pos U 3)
  have r5 : e * (b - (a + d - 1) * (a + 2 * d - 1)) ≤ 0.43 := by
    have : (100 : ℝ) * (etaUp k lo * (((k : ℝ) + 1) * 10000000 * unit - ((k : ℝ) * 10000000 + etaDown k hi - unit) * ((k : ℝ) * 10000000 + 2 * etaDown k hi - unit))) ≤ 43 * (unit : ℝ) ^ 3 := c5
    rw [← ee, ← eb, ← ed, ← ea] at this
    have : e * (b - (a + d - 1) * (a + 2 * d - 1)) * (unit : ℝ) ^ 3 ≤ 0.43 * (unit : ℝ) ^ 3 := by linarith
    exact le_of_mul_le_mul_right this (pow_pos U 3)
  -- the parts at `z`
  have p1 : etaOf z ≤ e := (etaOf_anti a0 h1).trans e1
  have p0 := etaOf_pos z0
  have q1 : lift z ≤ b + f - 1 := (lift_mono z0 h2).trans (by unfold lift; linarith)
  have q2 : z + 2 * etaOf z - 1 ≤ b + 2 * f - 1 := by have := twice_mono z0 h2; linarith
  have q3 : a + d - 1 ≤ lift z := le_trans (by unfold lift; linarith) (lift_mono a0 h1)
  have q4 : a + 2 * d - 1 ≤ z + 2 * etaOf z - 1 := by have := twice_mono a0 h1; linarith
  have l0 := lift_pos z0
  have t0 : 0 ≤ z + 2 * etaOf z - 1 := r2.trans q4
  have m1 := mul_le_mul q1 q2 t0 (l0.le.trans q1)
  have m2 := mul_le_mul q3 q4 r2 l0.le
  refine ⟨(mul_le_mul p1 q1 l0.le (p0.le.trans p1)).trans r3, abs_le.mpr ⟨?_, ?_⟩⟩
  · -- from below
    have : z - lift z * (z + 2 * etaOf z - 1) ≤ b - (a + d - 1) * (a + 2 * d - 1) := by linarith
    have : -thirdOf z ≤ 0.43 := by
      rcases le_total 0 (b - (a + d - 1) * (a + 2 * d - 1)) with s | s
      · have x1 := mul_le_mul_of_nonneg_left this p0.le
        have x2 := mul_le_mul_of_nonneg_right p1 s
        unfold thirdOf; linarith
      · have x1 := mul_le_mul_of_nonneg_left this p0.le
        have x2 := mul_nonpos_of_nonneg_of_nonpos p0.le s
        unfold thirdOf; linarith
    linarith
  · have : lift z * (z + 2 * etaOf z - 1) - z ≤ (b + f - 1) * (b + 2 * f - 1) - a := by linarith
    rcases le_total 0 ((b + f - 1) * (b + 2 * f - 1) - a) with s | s
    · have x1 := mul_le_mul_of_nonneg_left this p0.le
      have x2 := mul_le_mul_of_nonneg_right p1 s
      unfold thirdOf; linarith
    · have x1 := mul_le_mul_of_nonneg_left this p0.le
      have x2 := mul_nonpos_of_nonneg_of_nonpos p0.le s
      unfold thirdOf; linarith

lemma run_sound : ∀ (n k lo hi : ℕ), 0 < k → Holds k lo hi → run n k lo hi = true → ∀ z : ℝ, (k : ℝ) / 128 ≤ z → z ≤ ((k + n : ℕ) : ℝ) / 128 → 0 < n → Small z := by
  intro n
  induction n with
  | zero => intro k lo hi _ _ _ z _ _ h; exact absurd h (lt_irrefl _)
  | succ n ih =>
    intro k lo hi hk h hr z h1 h2 _
    simp only [run, Bool.and_eq_true] at hr
    rcases le_total z (((k + 1 : ℕ) : ℝ) / 128) with s | s
    · exact cell_sound hk h hr.1 h1 s
    · rcases Nat.eq_zero_or_pos n with rfl | hn
      · exact cell_sound hk h hr.1 h1 h2
      · exact ih (k + 1) _ _ (Nat.succ_pos k) (next_holds h) hr.2 z s (by rwa [show k + 1 + n = k + (n + 1) by ring]) hn

lemma small_all {z : ℝ} (hz : 0 < z) : Small z := by
  rcases le_total z (1 / 128) with a | a
  · exact ⟨(second_le_z hz).trans (a.trans (by norm_num)), (third_le_z hz).trans (a.trans (by norm_num))⟩
  rcases le_total z 8 with b | b
  · have h1 : Holds 1 100784309720644 100784309720645 := by
      obtain ⟨s1, s2⟩ := start_holds
      unfold Holds big; push_cast
      exact ⟨le_trans (by norm_num) s1, s2.trans (by norm_num)⟩
    exact run_sound 1023 1 _ _ one_pos h1 run_all z (by push_cast; exact a) (by norm_num; exact b) (by norm_num)
  · -- `η z ^ 2` falls
    have e8 : (512 : ℝ) / 0.4 + 1 ≤ exp 8 := by
      have := exp_one_gt_d9
      have k : exp 8 = exp 1 ^ 8 := by rw [← exp_natCast_mul]; norm_num
      rw [k]; exact le_trans (by norm_num) (pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2.7) (by linarith) 8)
    have t := power_eta_anti (m := 2) (c := 8) (by norm_num) (by push_cast; have := exp_pos (-8 : ℝ); linarith) le_rfl b
    have t8 : etaOf 8 * 8 ^ 2 ≤ 0.4 := by
      unfold etaOf; rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]; linarith
    have s := third_le_eta (show 1 ≤ z by linarith)
    have s2 := second_le_eta hz
    have := mul_le_mul_of_nonneg_left (show z ≤ z ^ 2 by nlinarith) (etaOf_pos hz).le
    exact ⟨by linarith, by linarith⟩

/-- **Lemma 2** of weibull_direct_any.rst. With `ζ = log z` the slopes of `G = log (1 - e^(-z))` are `η`, `-η (z + η - 1)` and `η ((z + η - 1) (z + 2 η - 1) - z)`; `0 < η < 1` and it falls; the second is at most `z`, `η z` and 0.42 in size, the
third at most `z` and 0.43, and at most `η z ^ 2` for `z ≥ 1`; `η z` falls from 1.6 on, and `η z ^ 2` from 2.9 on. -/
theorem weibullAny_chance_slopes :
    (∀ ζ, HasDerivAt (fun ζ => log (1 - exp (-exp ζ))) (etaOf (exp ζ)) ζ ∧ HasDerivAt (fun ζ => etaOf (exp ζ)) (-(etaOf (exp ζ) * (exp ζ + etaOf (exp ζ) - 1))) ζ ∧
      HasDerivAt (fun ζ => -(etaOf (exp ζ) * (exp ζ + etaOf (exp ζ) - 1))) (etaOf (exp ζ) * ((exp ζ + etaOf (exp ζ) - 1) * (exp ζ + 2 * etaOf (exp ζ) - 1) - exp ζ)) ζ) ∧
    (∀ z, 0 < z → 0 < etaOf z ∧ etaOf z < 1) ∧ AntitoneOn etaOf (Ioi 0) ∧
    (∀ z, 0 < z → |-(etaOf z * (z + etaOf z - 1))| ≤ min z (min (etaOf z * z) 0.42)) ∧
    (∀ z, 0 < z → |etaOf z * ((z + etaOf z - 1) * (z + 2 * etaOf z - 1) - z)| ≤ min z 0.43) ∧
    (∀ z, 1 ≤ z → |etaOf z * ((z + etaOf z - 1) * (z + 2 * etaOf z - 1) - z)| ≤ etaOf z * z ^ 2) ∧
    AntitoneOn (fun z => etaOf z * z) (Ici 1.6) ∧ AntitoneOn (fun z => etaOf z * z ^ 2) (Ici 2.9) := by
  refine ⟨g_slopes, fun z hz => ⟨etaOf_pos hz, etaOf_lt_one hz⟩, fun v hv w _ h => etaOf_anti hv h, fun z hz => ?_, fun z hz => ?_, fun z hz => third_le_eta hz, fun v hv w hw h => ?_, fun v hv w hw h => ?_⟩
  · rw [abs_neg]
    change |second z| ≤ _
    rw [abs_of_pos (second_pos hz)]
    exact le_min (second_le_z hz) (le_min (second_le_eta hz) (small_all hz).1)
  · exact le_min (third_le_z hz) (small_all hz).2
  · have := power_eta_anti (m := 1) (c := 1.6) (by norm_num) ?_ hv h
    · simpa using this
    · have k : exp 1.6 ≤ 5 := by
        refine le_of_pow_le_pow_left₀ (n := 5) (by norm_num) (by norm_num) ?_
        have e : exp 1.6 ^ 5 = exp 1 ^ 8 := by rw [← exp_natCast_mul, ← exp_natCast_mul]; norm_num
        rw [e]; exact (pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le 8).trans (by norm_num)
      have : (1 : ℝ) / 5 ≤ exp (-1.6) := by rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (exp_pos _) k
      push_cast; linarith
  · refine power_eta_anti (m := 2) (c := 2.9) (by norm_num) ?_ hv h
    have k : exp 2.9 ≤ 30 := by
      have e : exp 3 = exp 1 ^ 3 := by rw [← exp_natCast_mul]; norm_num
      refine (exp_le_exp.mpr (by norm_num : (2.9 : ℝ) ≤ 3)).trans ?_
      rw [e]; exact (pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le 3).trans (by norm_num)
    have : (1 : ℝ) / 30 ≤ exp (-2.9) := by rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (exp_pos _) k
    push_cast; linarith

end Surpyval.WeibullAnyNumbers

#print axioms Surpyval.WeibullAnyNumbers.weibullAny_chance_slopes
