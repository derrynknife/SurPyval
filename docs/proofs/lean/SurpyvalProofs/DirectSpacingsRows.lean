import Mathlib
import SurpyvalProofs.DirectSpacingsLaw
import SurpyvalProofs.DirectSpacingsNewton

/-!
# The log-likelihood of rows without windows, as something to climb

For Theorem 5 of `docs/proofs/direct_moments_and_spacings.rst`. The law's place and spread are `mu` and `sigma`, and the rows are looked at in
`a = mu / sigma` and `b = 1 / sigma`, as in the package: the log-likelihood `ell` is three times smooth on `b > 0`, its second
slope is below 0 in every direction, and the points at least as high as any one are a closed and bounded set.
-/

open Real Set Filter Topology

namespace Surpyval.DirectSpacingsRows

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsNewton

/-- What is known of a unit, by ages (or their logs). -/
inductive Known where
  /-- it failed at `y` -/
  | failedAt (y : ℝ)
  /-- it was found failed at `q` -/
  | failedBy (q : ℝ)
  /-- it was still running at `p` -/
  | running (p : ℝ)
  /-- it failed after `p` and by `q` -/
  | failedBetween (p q : ℝ)

variable (K : Law)

/-- What a unit adds to the log-likelihood at `(a, b)`. -/
noncomputable def Known.val (x : ℝ × ℝ) : Known → ℝ
  | .failedAt y => log x.2 + K.h (x.2 * y - x.1)
  | .failedBy q => log (K.F (x.2 * q - x.1))
  | .running p => log (K.S (x.2 * p - x.1))
  | .failedBetween p q => log (K.F (x.2 * q - x.1) - K.F (x.2 * p - x.1))

/-- Ages in order. -/
def Known.Legal : Known → Prop
  | .failedBetween p q => p < q
  | _ => True

/-- A failure at a known age, or in a range with two ends. -/
def Known.Narrow : Known → Prop
  | .failedAt _ => True
  | .failedBetween _ _ => True
  | _ => False

/-- Where the parameters are. -/
def Dom : Set (ℝ × ℝ) := {x | 0 < x.2}

lemma isOpen_dom : IsOpen Dom := isOpen_lt continuous_const continuous_snd
lemma convex_dom : Convex ℝ Dom := by
  intro x hx y hy s t hs ht hst
  have hx' : 0 < x.2 := hx
  have hy' : 0 < y.2 := hy
  change 0 < (s • x + t • y).2
  simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
  rcases hs.eq_or_lt with rfl | h
  · rw [zero_add] at hst; subst hst; simpa using hy'
  · have := mul_nonneg ht hy'.le
    have := mul_pos h hx'
    linarith

variable {K}

lemma smooth_phi : ContDiff ℝ 3 K.phi := K.smooth.exp

lemma smooth_F : ContDiff ℝ 3 K.F := by
  have : ContDiff ℝ (3 + 1) K.F := by
    refine contDiff_succ_iff_deriv.2 ⟨fun w => (K.hasDerivAt_F w).differentiableAt, by simp, ?_⟩
    rw [show deriv K.F = K.phi from funext fun w => (K.hasDerivAt_F w).deriv]
    exact smooth_phi
  exact this.of_le (by norm_num)

lemma smooth_S : ContDiff ℝ 3 K.S := by
  rw [show K.S = fun w => 1 - K.F w by funext w; linarith [K.F_add_S w]]
  exact contDiff_const.sub smooth_F

lemma smooth_at (y : ℝ) : ContDiff ℝ 3 fun x : ℝ × ℝ => x.2 * y - x.1 :=
  (contDiff_snd.mul contDiff_const).sub contDiff_fst

lemma range_pos' {p q : ℝ} (hpq : p < q) {x : ℝ × ℝ} (hx : x ∈ Dom) :
    0 < K.F (x.2 * q - x.1) - K.F (x.2 * p - x.1) := by
  have hx' : 0 < x.2 := hx
  exact K.range_pos (by gcongr)

lemma val_smooth {r : Known} (hr : r.Legal) {x : ℝ × ℝ} (hx : x ∈ Dom) : ContDiffAt ℝ 3 (fun x => r.val K x) x := by
  have hx' : x.2 ≠ 0 := ne_of_gt hx
  cases r with
  | failedAt y => exact (contDiffAt_snd.log hx').add (K.smooth.comp (smooth_at y)).contDiffAt
  | failedBy q => exact (smooth_F.comp (smooth_at q)).contDiffAt.log (K.F_pos _).ne'
  | running p => exact (smooth_S.comp (smooth_at p)).contDiffAt.log (K.S_pos _).ne'
  | failedBetween p q =>
    exact ((smooth_F.comp (smooth_at q)).contDiffAt.sub (smooth_F.comp (smooth_at p)).contDiffAt).log
      (range_pos' hr hx).ne'

/-- Along a line through a place `g` has the second slope `c` there. -/
def Bent (g : ℝ → ℝ) (c : ℝ) : Prop :=
  ∃ g' : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt g (g' t) t) ∧ HasDerivAt g' c 0

lemma bent_const (k : ℝ) : Bent (fun _ => k) 0 :=
  ⟨fun _ => 0, Eventually.of_forall fun t => hasDerivAt_const t k, hasDerivAt_const 0 0⟩

lemma val_bends {r : Known} (hr : r.Legal) {x : ℝ × ℝ} (hx : x ∈ Dom) (v : ℝ × ℝ) :
    ∃ c, Bent (fun t : ℝ => r.val K (x + t • v)) c ∧ c ≤ 0 ∧ (r.Narrow → v ≠ 0 → c < 0) := by
  have hx' : 0 < x.2 := hx
  have e : ∀ y t : ℝ, (x + t • v).2 * y - (x + t • v).1 = (x.2 * y - x.1) + t * (v.2 * y - v.1) := fun y t => by
    simp only [Prod.snd_add, Prod.fst_add, Prod.smul_snd, Prod.smul_fst, smul_eq_mul]; ring
  cases r with
  | failedAt y =>
    simp only [Known.val, e]
    have hb : ∀ t : ℝ, HasDerivAt (fun t : ℝ => (x + t • v).2) v.2 t := fun t => by
      simpa using ((hasDerivAt_id t).mul_const v.2).const_add x.2
    have hl : ∀ t : ℝ, HasDerivAt (fun t => (x.2 * y - x.1) + t * (v.2 * y - v.1)) (v.2 * y - v.1) t := fun t => by
      simpa using ((hasDerivAt_id t).mul_const (v.2 * y - v.1)).const_add (x.2 * y - x.1)
    have near : ∀ᶠ t : ℝ in 𝓝 0, 0 < (x + t • v).2 := (hb 0).continuousAt.eventually (lt_mem_nhds (by simpa using hx'))
    refine ⟨-(v.2 ^ 2 / x.2 ^ 2) + K.h2 (x.2 * y - x.1) * (v.2 * y - v.1) ^ 2, ⟨fun t => v.2 / (x + t • v).2 +
      K.h1 ((x.2 * y - x.1) + t * (v.2 * y - v.1)) * (v.2 * y - v.1), ?_, ?_⟩, ?_, fun _ hv => ?_⟩
    · filter_upwards [near] with t ht
      exact ((hb t).log ht.ne').add ((K.d1 _).comp t (hl t))
    · have h0 : (x + (0 : ℝ) • v).2 ≠ 0 := by simpa using hx'.ne'
      refine ((((hasDerivAt_const (0 : ℝ) v.2).div (hb 0) h0)).add
        (((K.d2 _).comp 0 (hl 0)).mul_const (v.2 * y - v.1))).congr_deriv ?_
      simp only [zero_smul, add_zero, zero_mul, zero_sub]
      ring
    · have h1 := (K.bends (x.2 * y - x.1)).le
      have h2 : 0 ≤ v.2 ^ 2 / x.2 ^ 2 := by positivity
      have h3 := mul_nonneg (neg_nonneg.2 h1) (sq_nonneg (v.2 * y - v.1))
      linarith
    · have h1 := K.bends (x.2 * y - x.1)
      by_cases h2 : v.2 = 0
      · have h3 : v.1 ≠ 0 := fun h => hv (Prod.ext h h2)
        have h4 : 0 < (v.2 * y - v.1) ^ 2 := by rw [h2, zero_mul, zero_sub, neg_sq]; positivity
        have := mul_pos (neg_pos.2 h1) h4
        rw [h2]; rw [h2] at this
        simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, neg_zero, zero_add]
        linarith
      · have h3 : 0 < v.2 ^ 2 / x.2 ^ 2 := by positivity
        have h4 := mul_nonneg (neg_nonneg.2 h1.le) (sq_nonneg (v.2 * y - v.1))
        linarith
  | failedBy q =>
    simp only [Known.val, e]
    by_cases h : v.2 * q - v.1 = 0
    · refine ⟨0, ?_, le_rfl, fun h => h.elim⟩
      rw [h]; simpa using bent_const _
    · obtain ⟨h1, h2⟩ := K.left_second_slope (q := x.2 * q - x.1) (q' := v.2 * q - v.1)
      exact ⟨_, h1, (h2 h).le, fun h => h.elim⟩
  | running p =>
    simp only [Known.val, e]
    by_cases h : v.2 * p - v.1 = 0
    · refine ⟨0, ?_, le_rfl, fun h => h.elim⟩
      rw [h]; simpa using bent_const _
    · obtain ⟨h1, h2⟩ := K.right_second_slope (p := x.2 * p - x.1) (p' := v.2 * p - v.1)
      exact ⟨_, h1, (h2 h).le, fun h => h.elim⟩
  | failedBetween p q =>
    have hpq : p < q := hr
    simp only [Known.val, e]
    have hlt : x.2 * p - x.1 < x.2 * q - x.1 := by gcongr
    by_cases hv : v = 0
    · refine ⟨0, ?_, le_rfl, fun _ h => (h hv).elim⟩
      rw [hv]; simpa using bent_const _
    · obtain ⟨h1, h2⟩ := K.range_second_slope (p' := v.2 * p - v.1) (q' := v.2 * q - v.1) hlt
      have hne : ¬(v.2 * p - v.1 = 0 ∧ v.2 * q - v.1 = 0) := fun ⟨a1, a2⟩ => by
        have h3 : v.2 * (q - p) = 0 := by linarith
        have h4 : v.2 = 0 := (mul_eq_zero.1 h3).resolve_right (by linarith)
        rw [h4, zero_mul, zero_sub, neg_eq_zero] at a1
        exact hv (Prod.ext a1 h4)
      refine ⟨_, ?_, (h2 hne).le, fun _ _ => h2 hne⟩
      have : ∀ t : ℝ, ∫ w in (x.2 * p - x.1 + t * (v.2 * p - v.1))..(x.2 * q - x.1 + t * (v.2 * q - v.1)), K.phi w =
          K.F (x.2 * q - x.1 + t * (v.2 * q - v.1)) - K.F (x.2 * p - x.1 + t * (v.2 * p - v.1)) := fun t =>
        (intervalIntegral.integral_Iic_sub_Iic K.integrable_phi.integrableOn K.integrable_phi.integrableOn).symm
      simp only [this] at h1
      exact h1

/-- The second slope along a line is that of the whole. -/
lemma second_of_line {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {f : E → ℝ} {x v : E} {c : ℝ}
    (hf : ContDiffAt ℝ 3 f x) (hc : Bent (fun t : ℝ => f (x + t • v)) c) : D2 f x v v = c := by
  obtain ⟨g', h1, h2⟩ := hc
  have hl : ∀ t : ℝ, HasDerivAt (fun t : ℝ => x + t • v) v t := fun t => by
    simpa using ((hasDerivAt_id t).smul_const v).const_add x
  have near : ∀ᶠ t : ℝ in 𝓝 0, DifferentiableAt ℝ f (x + t • v) := by
    have h3 : ∀ᶠ y in 𝓝 x, DifferentiableAt ℝ f y :=
      (hf.eventually (by norm_num)).mono fun y hy => hy.differentiableAt (by norm_num)
    have : ContinuousAt (fun t : ℝ => x + t • v) 0 := (hl 0).continuousAt
    exact this.eventually (by simpa using h3)
  have h4 : HasDerivAt (fun t : ℝ => D1 f (x + t • v) v) (D2 f x v v) 0 := by
    have h5 : HasFDerivAt (D1 f) (D2 f x) (x + (0 : ℝ) • v) := by
      rw [zero_smul, add_zero]
      exact ((hf.fderiv_right (m := 2) (by norm_num)).differentiableAt (by norm_num)).hasFDerivAt
    have h6 : HasDerivAt (fun t : ℝ => D1 f (x + t • v)) (D2 f x v) 0 := h5.comp_hasDerivAt (0 : ℝ) (hl 0)
    exact (h6.clm_apply (hasDerivAt_const (0 : ℝ) v)).congr_deriv (by simp)
  refine h4.unique (h2.congr_of_eventuallyEq ?_)
  filter_upwards [near, h1] with t a1 a2
  exact (a1.hasFDerivAt.comp_hasDerivAt t (hl t)).unique a2

/-! ## The rows -/

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of rows `r i` with the weights `n i`. -/
noncomputable def ell (K : Law) (n : ι → ℝ) (r : ι → Known) (x : ℝ × ℝ) : ℝ := ∑ i, n i * (r i).val K x

/-- What the climb needs: ages in order and no weight below 0; with a weight above 0, a failure at a known age or between two; and a unit still running
at an age after one at which another was found failed. -/
structure Held (n : ι → ℝ) (r : ι → Known) : Prop where
  legal : ∀ i, (r i).Legal
  weights : ∀ i, 0 ≤ n i
  narrow : ∃ i, 0 < n i ∧ (r i).Narrow
  apart : ∃ i j p q, r i = .running p ∧ r j = .failedBy q ∧ 0 < n i ∧ 0 < n j ∧ q < p

variable {n : ι → ℝ} {r : ι → Known}

lemma ell_smooth (h : Held n r) {x : ℝ × ℝ} (hx : x ∈ Dom) : ContDiffAt ℝ 3 (ell K n r) x :=
  ContDiffAt.sum fun i _ => contDiffAt_const.mul (val_smooth (h.legal i) hx)

lemma bent_sum {g : ι → ℝ → ℝ} {c : ι → ℝ} (h : ∀ i, Bent (g i) (c i)) (n : ι → ℝ) :
    Bent (fun t => ∑ i, n i * g i t) (∑ i, n i * c i) := by
  choose g' h1 h2 using h
  refine ⟨fun t => ∑ i, n i * g' i t, ?_, HasDerivAt.fun_sum fun i _ => (h2 i).const_mul (n i)⟩
  filter_upwards [eventually_all.2 h1] with t ht
  exact HasDerivAt.fun_sum fun i _ => (ht i).const_mul (n i)

lemma ell_bends (h : Held n r) {x : ℝ × ℝ} (hx : x ∈ Dom) {v : ℝ × ℝ} (hv : v ≠ 0) : D2 (ell K n r) x v v < 0 := by
  choose c h1 h2 h3 using fun i => val_bends (K := K) (h.legal i) hx v
  rw [second_of_line (ell_smooth h hx) (bent_sum h1 n)]
  obtain ⟨j, hj0, hj⟩ := h.narrow
  exact Finset.sum_neg' (fun i _ => mul_nonpos_of_nonneg_of_nonpos (h.weights i) (h2 i))
    ⟨j, Finset.mem_univ j, mul_neg_of_pos_of_neg hj0 (h3 j hj hv)⟩

/-! ## The points that are high enough -/

/-- The density has a highest value. -/
lemma exists_top (K : Law) : ∃ M, 0 ≤ M ∧ ∀ w, K.h w ≤ M := by
  obtain ⟨w1, h1⟩ := K.exists_rise
  obtain ⟨w2, h2⟩ := K.mirror.exists_rise
  have h2' : K.h1 (-w2) < 0 := neg_pos.1 h2
  -- between them the slope is 0 somewhere
  have hc : Continuous K.h1 := continuous_iff_continuousAt.2 fun w => (K.d2 w).continuousAt
  obtain ⟨w0, h0⟩ := mem_range_of_exists_le_of_exists_ge hc ⟨-w2, h2'.le⟩ ⟨w1, h1.le⟩
  refine ⟨max (K.h w0) 0, le_max_right _ _, fun w => ?_⟩
  have := K.tangent w0 w
  rw [h0, zero_mul, add_zero] at this
  exact this.trans (le_max_left _ _)

/-- What a row is at most: a number that depends on `b` alone. -/
noncomputable def most (M b : ℝ) : ℝ := max 0 (log b + M)

lemma most_nonneg (M b : ℝ) : 0 ≤ most M b := le_max_left _ _

lemma val_le {M : ℝ} (hM : ∀ w, K.h w ≤ M) {r : Known} (hr : r.Legal) {x : ℝ × ℝ} (hx : x ∈ Dom) : r.val K x ≤ most M x.2 := by
  cases r with
  | failedAt y => exact le_max_of_le_right (by simp only [Known.val]; linarith [hM (x.2 * y - x.1)])
  | failedBy q => exact le_max_of_le_left (log_nonpos (K.F_pos _).le (K.F_lt_one _).le)
  | running p => exact le_max_of_le_left (log_nonpos (K.S_pos _).le (K.S_lt_one _).le)
  | failedBetween p q =>
    refine le_max_of_le_left (log_nonpos (range_pos' hr hx).le ?_)
    linarith [K.F_lt_one (x.2 * q - x.1), K.F_pos (x.2 * p - x.1)]

/-- The whole is no more than one of its rows and that number for each of the others. -/
lemma ell_le {M : ℝ} (hM : ∀ w, K.h w ≤ M) (h : Held n r) {x : ℝ × ℝ} (hx : x ∈ Dom) (i : ι) :
    ell K n r x ≤ n i * (r i).val K x + (∑ j, n j) * most M x.2 := by
  classical
  rw [ell, ← Finset.add_sum_erase _ _ (Finset.mem_univ i), Finset.sum_mul]
  gcongr
  calc ∑ j ∈ Finset.univ.erase i, n j * (r j).val K x ≤ ∑ j ∈ Finset.univ.erase i, n j * most M x.2 :=
        Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (val_le hM (h.legal j) hx) (h.weights j)
    _ ≤ _ := Finset.sum_le_univ_sum_of_nonneg fun j => mul_nonneg (h.weights j) (most_nonneg _ _)

/-- The logs of the two tails fall at least as fast as a line. -/
lemma log_F_le (K : Law) : ∃ C k, 0 < k ∧ ∀ z, log (K.F z) ≤ C + k * z := by
  obtain ⟨w, hw⟩ := K.exists_rise
  refine ⟨log (K.phi w / K.h1 w) - K.h1 w * w, K.h1 w, hw, fun z => ?_⟩
  have := log_le_log (K.F_pos z) (K.F_le hw z)
  rw [log_mul (div_pos (K.phi_pos w) hw).ne' (exp_pos _).ne', log_exp] at this
  linarith

lemma log_S_le (K : Law) : ∃ C k, 0 < k ∧ ∀ z, log (K.S z) ≤ C - k * z := by
  obtain ⟨C, k, hk, h⟩ := log_F_le K.mirror
  exact ⟨C, k, hk, fun z => by rw [K.S_eq]; linarith [h (-z)]⟩

/-- A point that is at least as high as `c` has a `b` between two numbers above 0, and an `a` between two numbers. -/
lemma in_a_box (h : Held n r) (c : ℝ) :
    ∃ A b0 b1, 0 < b0 ∧ ∀ x ∈ Dom, c ≤ ell K n r x → |x.1| ≤ A ∧ b0 ≤ x.2 ∧ x.2 ≤ b1 := by
  obtain ⟨M, hM0, hM⟩ := exists_top K
  obtain ⟨i, j, p, q, hi, hj, ni, nj, hqp⟩ := h.apart
  obtain ⟨m, nm, hm⟩ := h.narrow
  obtain ⟨C1, k1, hk1, hF⟩ := log_F_le K
  obtain ⟨C2, k2, hk2, hS⟩ := log_S_le K
  set N := ∑ j, n j with hN
  have hN0 : 0 ≤ N := Finset.sum_nonneg fun j _ => (h.weights j)
  -- the two rows that hold `a`
  have up : ∀ x ∈ Dom, c ≤ ell K n r x → n i * (k2 * (x.2 * p - x.1)) ≤ n i * C2 + N * most M x.2 - c := fun x hx hc => by
    have h1 := ell_le hM h hx i
    rw [hi] at h1
    have h2 := mul_le_mul_of_nonneg_left (hS (x.2 * p - x.1)) ni.le
    simp only [Known.val] at h1
    linarith
  have down : ∀ x ∈ Dom, c ≤ ell K n r x → -(n j * (k1 * (x.2 * q - x.1))) ≤ n j * C1 + N * most M x.2 - c := fun x hx hc => by
    have h1 := ell_le hM h hx j
    rw [hj] at h1
    have h2 := mul_le_mul_of_nonneg_left (hF (x.2 * q - x.1)) nj.le
    simp only [Known.val] at h1
    linarith
  -- together they hold `b` from above
  have small : ∀ x ∈ Dom, c ≤ ell K n r x →
      x.2 * (p - q) ≤ (n i * C2 + N * most M x.2 - c) / (n i * k2) + (n j * C1 + N * most M x.2 - c) / (n j * k1) := fun x hx hc => by
    have h1 : x.2 * p - x.1 ≤ (n i * C2 + N * most M x.2 - c) / (n i * k2) := by
      rw [le_div_iff₀ (by positivity)]; linarith [up x hx hc]
    have h2 : -(x.2 * q - x.1) ≤ (n j * C1 + N * most M x.2 - c) / (n j * k1) := by
      rw [le_div_iff₀ (by positivity)]; linarith [down x hx hc]
    linarith
  obtain ⟨b1, hb1⟩ : ∃ b1, ∀ x ∈ Dom, c ≤ ell K n r x → x.2 ≤ b1 := by
    -- `log b` is of a smaller order than `b`
    set D := p - q with hD
    have hD0 : 0 < D := by linarith
    set e := N / (n i * k2) + N / (n j * k1) with he
    have he0 : 0 ≤ e := by positivity
    set g := (n i * C2 - c) / (n i * k2) + (n j * C1 - c) / (n j * k1) with hg
    have hlog : ∀ b, 0 < b → e * log b ≤ D / 2 * b + e * log (2 * (e + 1) / D) := fun b hb => by
      have h1 : log (b * (D / (2 * (e + 1)))) ≤ b * (D / (2 * (e + 1))) := (log_le_sub_one_of_pos (by positivity)).trans (by linarith)
      have h2 : log b = log (b * (D / (2 * (e + 1)))) + log (2 * (e + 1) / D) := by
        rw [← log_mul (by positivity) (by positivity)]; congr 1; field_simp
      rw [h2, mul_add]
      have h3 : e * log (b * (D / (2 * (e + 1)))) ≤ D / 2 * b := by
        calc e * log (b * (D / (2 * (e + 1)))) ≤ e * (b * (D / (2 * (e + 1)))) := mul_le_mul_of_nonneg_left h1 he0
          _ ≤ (e + 1) * (b * (D / (2 * (e + 1)))) := by gcongr; linarith
          _ = _ := by field_simp
      linarith
    refine ⟨max (g / D) ((g + e * log (2 * (e + 1) / D) + e * M) / (D / 2)), fun x hx hc => ?_⟩
    have hx' : 0 < x.2 := hx
    have h1 := small x hx hc
    have h2 : (n i * C2 + N * most M x.2 - c) / (n i * k2) + (n j * C1 + N * most M x.2 - c) / (n j * k1) =
        g + e * most M x.2 := by rw [hg, he]; ring
    rw [h2] at h1
    rcases le_total (log x.2 + M) 0 with h3 | h3
    · refine le_max_of_le_left ?_
      rw [le_div_iff₀ hD0]
      rw [most, max_eq_left h3] at h1; linarith
    · refine le_max_of_le_right ?_
      rw [le_div_iff₀ (by positivity)]
      rw [most, max_eq_right h3] at h1
      have := hlog x.2 hx'
      nlinarith
  -- the narrow row holds it from below
  obtain ⟨b0, hb0, hlow⟩ : ∃ b0 > 0, ∀ x ∈ Dom, c ≤ ell K n r x → b0 ≤ x.2 := by
    obtain ⟨G, hG⟩ : ∃ G, ∀ x ∈ Dom, (r m).val K x ≤ log x.2 + G := by
      cases hrm : r m with
      | failedAt y => exact ⟨M, fun x _ => by simp only [Known.val]; linarith [hM (x.2 * y - x.1)]⟩
      | failedBy q => rw [hrm] at hm; exact hm.elim
      | running p => rw [hrm] at hm; exact hm.elim
      | failedBetween p' q' =>
        have hpq : p' < q' := by have := h.legal m; rwa [hrm] at this
        refine ⟨M + log (q' - p'), fun x hx => ?_⟩
        have hx' : 0 < x.2 := hx
        have h0 := sub_pos.2 hpq
        have h1 : K.F (x.2 * q' - x.1) - K.F (x.2 * p' - x.1) ≤ exp M * (x.2 * (q' - p')) := by
          have hle : x.2 * p' - x.1 ≤ x.2 * q' - x.1 := by gcongr
          rw [← K.range_eq hle]
          have := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) hle (K.cont_phi.intervalIntegrable _ _)
            (intervalIntegrable_const (c := exp M)) (fun w _ => exp_le_exp.2 (hM w))
          refine this.trans (le_of_eq ?_)
          rw [intervalIntegral.integral_const, smul_eq_mul]; ring
        have h2 := log_le_log (range_pos' (K := K) hpq hx) h1
        rw [log_mul (exp_pos _).ne' (by positivity), log_exp, log_mul hx'.ne' h0.ne'] at h2
        simp only [Known.val]; linarith
    refine ⟨min (exp (-M)) (exp ((c - n m * G) / n m)), lt_min (exp_pos _) (exp_pos _), fun x hx hc => ?_⟩
    have hx' : 0 < x.2 := hx
    rcases le_total (exp (-M)) x.2 with h1 | h1
    · exact (min_le_left _ _).trans h1
    · refine (min_le_right _ _).trans ?_
      have h2 : log x.2 + M ≤ 0 := by have := log_le_log hx' h1; rw [log_exp] at this; linarith
      have h3 := ell_le hM h hx m
      rw [most, max_eq_left h2, mul_zero, add_zero] at h3
      have h4 := mul_le_mul_of_nonneg_left (hG x hx) nm.le
      rw [← le_log_iff_exp_le hx', div_le_iff₀ nm]
      linarith
  -- and then `a` is held
  set E := most M b1 with hE
  have hEx : ∀ x ∈ Dom, c ≤ ell K n r x → most M x.2 ≤ E := fun x hx hc => by
    have hx' : 0 < x.2 := hx
    have := log_le_log hx' (hb1 x hx hc)
    exact max_le_max le_rfl (by linarith)
  refine ⟨|(n i * C2 + N * E - c) / (n i * k2)| + |(n j * C1 + N * E - c) / (n j * k1)| + b1 * (|p| + |q|), b0, b1, hb0,
    fun x hx hc => ⟨?_, hlow x hx hc, hb1 x hx hc⟩⟩
  have hx' : 0 < x.2 := hx
  have hb := hb1 x hx hc
  have e1 := hEx x hx hc
  have h1 : x.2 * p - x.1 ≤ (n i * C2 + N * E - c) / (n i * k2) := by
    rw [le_div_iff₀ (by positivity)]
    have := up x hx hc
    have := mul_le_mul_of_nonneg_left e1 hN0
    linarith
  have h2 : -(x.2 * q - x.1) ≤ (n j * C1 + N * E - c) / (n j * k1) := by
    rw [le_div_iff₀ (by positivity)]
    have := down x hx hc
    have := mul_le_mul_of_nonneg_left e1 hN0
    linarith
  have h3 : |x.2 * p| ≤ b1 * |p| := by rw [abs_mul, abs_of_pos hx']; gcongr
  have h4 : |x.2 * q| ≤ b1 * |q| := by rw [abs_mul, abs_of_pos hx']; gcongr
  have h5 := le_abs_self ((n i * C2 + N * E - c) / (n i * k2))
  have h6 := le_abs_self ((n j * C1 + N * E - c) / (n j * k1))
  have h7 := abs_nonneg ((n i * C2 + N * E - c) / (n i * k2))
  have h8 := abs_nonneg ((n j * C1 + N * E - c) / (n j * k1))
  have h9 := abs_le.1 h3
  have h10 := abs_le.1 h4
  have h11 : 0 ≤ b1 * |p| := (abs_nonneg _).trans h3
  have h12 : 0 ≤ b1 * |q| := (abs_nonneg _).trans h4
  rw [abs_le]
  constructor <;> linarith [h9.1, h9.2, h10.1, h10.2]

lemma ell_held (h : Held n r) (c : ℝ) : IsCompact {y | y ∈ Dom ∧ c ≤ ell K n r y} := by
  obtain ⟨A, b0, b1, hb0, hbox⟩ := in_a_box (K := K) h c
  have hB : IsCompact (Icc (-A) A ×ˢ Icc b0 b1) := isCompact_Icc.prod isCompact_Icc
  have hBO : ∀ x ∈ Icc (-A) A ×ˢ Icc b0 b1, x ∈ Dom := fun x hx => hb0.trans_le hx.2.1
  have hcont : ContinuousOn (ell K n r) (Icc (-A) A ×ˢ Icc b0 b1) := fun x hx =>
    (ell_smooth h (hBO x hx)).continuousAt.continuousWithinAt
  have e : {y | y ∈ Dom ∧ c ≤ ell K n r y} = (Icc (-A) A ×ˢ Icc b0 b1) ∩ ell K n r ⁻¹' Ici c := by
    ext y
    constructor
    · rintro ⟨h1, h2⟩
      obtain ⟨h3, h4, h5⟩ := hbox y h1 h2
      exact ⟨⟨abs_le.1 h3, h4, h5⟩, h2⟩
    · rintro ⟨h1, h2⟩
      exact ⟨hBO y h1, h2⟩
  rw [e]
  exact hB.of_isClosed_subset (hcont.preimage_isClosed_of_isClosed hB.isClosed isClosed_Ici) inter_subset_left

/-- The log-likelihood of such rows is a hill that Newton's halved steps climb. -/
theorem rows_hill (h : Held n r) : Hill (ell K n r) Dom where
  opened := isOpen_dom
  convex := convex_dom
  smooth := fun x hx => (ell_smooth h hx).contDiffWithinAt
  bends := fun _ hx _ hv => ell_bends h hx hv
  held := fun x _ => ell_held h (ell K n r x)

end Surpyval.DirectSpacingsRows

#print axioms Surpyval.DirectSpacingsRows.rows_hill
