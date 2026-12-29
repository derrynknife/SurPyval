import SurpyvalProofs.DirectLooksAnywhere

/-!
# The Weibull shape as a sum, from any place: the sum

The second part of Theorem 5 of `docs/proofs/weibull_direct_looks.rst`. `seriesExpr l` is the finite expression for the term `β_l`, the same for all data.
-/

open Set Filter Topology Finset

namespace Surpyval.DirectLooksSum

open DirectLooksPasses DirectLooksExpressions DirectLooksAnywhere Expr

variable {ι : Type*}

/-! ## The expressions -/

/-- `K'` from the sums. -/
def meanExpr : Expr := mul (letter (.sum 1)) (inv (letter (.sum 0)))

/-- The slope of `h`: `1 + b K'' / K'`. -/
def lookSlopeExpr : Expr :=
  add (rat 1) (mul (letter .b) (mul (add (mul (letter (.sum 2)) (inv (letter (.sum 0)))) (mul (rat (-1)) (mul meanExpr meanExpr))) (inv meanExpr)))

/-- `g = 1 - e^(-a)`. -/
def gExpr : Expr := add (rat 1) (mul (rat (-1)) (letter .ea))

/-- The slope in `t` of `s(h(0) (1 - w(t)))`: `-h(0) g / (a (1 - g t) h')`. -/
def firstExpr : Expr :=
  mul (mul (mul (rat (-1)) (letter .h0)) gExpr) (mul (inv (letter .a)) (mul (inv (add (rat 1) (mul (rat (-1)) (mul gExpr (letter .t))))) (inv lookSlopeExpr)))

/-- And the slopes of that. -/
def slopesExpr : ℕ → Expr
  | 0 => firstExpr
  | k + 1 => slope firstExpr (slopesExpr k)

/-- The term `β_l`, `l ≥ 1`: the slope of order `l` at `t = 0`, over `l!`. -/
def seriesExpr (l : ℕ) : Expr := mul (rat (1 / (l.factorial : ℚ))) (slopesExpr (l - 1)).atZero

lemma slopes_upTo (k : ℕ) : (slopesExpr k).UpTo (k + 2) := by
  induction k with
  | zero => simp [slopesExpr, firstExpr, gExpr, lookSlopeExpr, meanExpr, UpTo]
  | succ k ih =>
    refine slope_upTo (upTo_mono (P := 2) (by omega) ?_) ih
    simp [firstExpr, gExpr, lookSlopeExpr, meanExpr, UpTo]

/-- **The terms of Theorem 5 are finite expressions** in `a`, `e^(-a)`, `h(0)`, `b0` and the sums with `u ^ p` for `p` up to `l + 1`. -/
theorem series_letters {l : ℕ} (hl : 1 ≤ l) : (seriesExpr l).UpTo (l + 1) ∧ (seriesExpr l).NoPlace :=
  ⟨⟨trivial, atZero_upTo (by have := slopes_upTo (l - 1); rwa [show l - 1 + 2 = l + 1 by omega] at this)⟩, trivial, atZero_noPlace _⟩

/-- What the letters are for the data, at the shape `b`. -/
noncomputable def realLetters (S : Finset ι) (n u : ι → ℝ) (a h0 b : ℝ) : Letter → ℝ
  | .a => a
  | .ea => Real.exp (-a)
  | .h0 => h0
  | .b => b
  | .t => 0
  | .sum p => powSum S n u p b

noncomputable def cLetters (S : Finset ι) (n u : ι → ℝ) (a h0 : ℝ) (b t : ℂ) : Letter → ℂ
  | .a => a
  | .ea => (Real.exp (-a) : ℝ)
  | .h0 => h0
  | .b => b
  | .t => t
  | .sum p => cSum S n u p b

lemma letters_real (S : Finset ι) (n u : ι → ℝ) (a h0 b : ℝ) : cLetters S n u a h0 b 0 = fun v => (Complex.ofRealHom (realLetters S n u a h0 b v)) := by
  funext v
  cases v <;> simp [cLetters, realLetters, cSum_real]

lemma lookSlope_val (S : Finset ι) (n u : ι → ℝ) (a h0 : ℝ) (b t : ℂ) : lookSlopeExpr.val (cLetters S n u a h0 b t) = cSlope S n u b := by
  simp [lookSlopeExpr, meanExpr, Expr.val, cLetters, cSlope]

/-! ## Where the numbers go -/

/-- `w(t)` for a complex `t`. -/
noncomputable def cBend (a : ℝ) (t : ℂ) : ℂ := -(1 / a) * Complex.log (1 - (1 - Real.exp (-a) : ℝ) * t)

lemma cBend_near {a : ℝ} (ha : 0 < a) {t : ℂ} (ht : ‖t‖ ≤ 1) :
    0 < (1 - ((1 - Real.exp (-a) : ℝ) : ℂ) * t).re ∧ ∃ c ∈ Set.Icc (0:ℝ) 1, ‖cBend a t - c‖ ≤ 4 / a := by
  obtain ⟨g, hg⟩ : ∃ g, g = 1 - Real.exp (-a) := ⟨_, rfl⟩
  have he : Real.exp (-a) < 1 := (by rw [← Real.exp_zero]; exact Real.exp_lt_exp.mpr (by linarith))
  have hep := Real.exp_pos (-a)
  have hg0 : 0 < g := by linarith
  rw [← hg]
  obtain ⟨z, hz⟩ : ∃ z, z = 1 - (g : ℂ) * t := ⟨_, rfl⟩
  have hre : Real.exp (-a) ≤ z.re := by
    have : z.re = 1 - g * t.re := by rw [hz]; simp
    have := (abs_le.mp ((Complex.abs_re_le_norm t).trans ht)).2
    nlinarith
  have hz2 : ‖z‖ ≤ 2 := by
    rw [hz]; refine (norm_sub_le _ _).trans ?_
    rw [norm_one, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hg0]
    nlinarith [norm_nonneg t]
  have hzl : Real.exp (-a) ≤ ‖z‖ := hre.trans (Complex.re_le_norm z)
  have hz0 : 0 < ‖z‖ := hep.trans_le hzl
  rw [← hz]
  refine ⟨hep.trans_le hre, ?_⟩
  have l1 : -a ≤ Real.log ‖z‖ := (Real.le_log_iff_exp_le hz0).mpr hzl
  have l2 : Real.log ‖z‖ ≤ 0.7 := (Real.log_le_log hz0 hz2).trans (by linarith [Real.log_two_lt_d9])
  obtain ⟨x, hx⟩ : ∃ x, x = -(1 / a) * Real.log ‖z‖ := ⟨_, rfl⟩
  have hx1 : x ≤ 1 := by
    rw [hx]; have : -(1 / a) * Real.log ‖z‖ ≤ -(1 / a) * -a := mul_le_mul_of_nonpos_left l1 (by simp [ha.le])
    refine this.trans (le_of_eq ?_); field_simp
  have hx0 : -(0.7 / a) ≤ x := by
    rw [hx]; have := mul_le_mul_of_nonpos_left l2 (show -(1 / a) ≤ 0 by simp [ha.le])
    refine le_trans (le_of_eq ?_) this; ring
  refine ⟨max 0 x, ⟨le_max_left _ _, max_le zero_le_one hx1⟩, ?_⟩
  have e : cBend a t - (max 0 x : ℝ) = ((x - max 0 x : ℝ) : ℂ) + ((-(1 / a) * z.arg : ℝ) : ℂ) * Complex.I := by
    rw [cBend, ← hg, ← hz, Complex.log, hx]; push_cast; ring
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, abs_neg, abs_of_pos (one_div_pos.mpr ha)]
  have a1 : |x - max 0 x| ≤ 0.7 / a := by
    rcases le_total 0 x with h | h
    · rw [max_eq_right h, sub_self, abs_zero]; positivity
    · rw [max_eq_left h, sub_zero, abs_of_nonpos h]; linarith
  have a2 : 1 / a * |z.arg| ≤ 3.15 / a := by
    rw [one_div, inv_mul_eq_div]
    exact div_le_div_of_nonneg_right ((Complex.abs_arg_le_pi z).trans Real.pi_lt_d2.le) ha.le
  calc _ ≤ 0.7 / a + 3.15 / a := add_le_add a1 a2
    _ ≤ 4 / a := by rw [← add_div]; exact div_le_div_of_nonneg_right (by norm_num) ha.le

lemma cBend_real {a : ℝ} (ha : 0 < a) {t : ℝ} (ht : t ≤ 1) : cBend a t = (bend a t : ℂ) := by
  have : 0 ≤ 1 - (1 - Real.exp (-a)) * t := by
    have := Real.exp_pos (-a)
    have : Real.exp (-a) < 1 := (by rw [← Real.exp_zero]; exact Real.exp_lt_exp.mpr (by linarith))
    nlinarith
  rw [cBend, bend]; push_cast [Complex.ofReal_log this]; ring_nf

lemma cBend_deriv {a : ℝ} {t : ℂ} (ht : 1 - ((1 - Real.exp (-a) : ℝ) : ℂ) * t ∈ Complex.slitPlane) :
    HasDerivAt (cBend a) (1 / a * ((1 - Real.exp (-a) : ℝ) / (1 - ((1 - Real.exp (-a) : ℝ) : ℂ) * t))) t := by
  have d : HasDerivAt (fun t : ℂ => 1 - ((1 - Real.exp (-a) : ℝ) : ℂ) * t) (-((1 - Real.exp (-a) : ℝ) : ℂ)) t := by
    simpa using ((hasDerivAt_id t).const_mul ((1 - Real.exp (-a) : ℝ) : ℂ)).const_sub 1
  refine ((d.clog ht).const_mul (-(1 / a : ℂ))).congr_deriv ?_
  ring

/-! ## The theorem -/

section Five

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hM : ∃ i ∈ S, 0 < u i) {bs : ℝ} (hbs : 0 < bs) (hroot : looksG S n u bs = 0) {b0 : ℝ} (hb0 : 0 < b0)
  (hU : 0 < meanU S n u b0)

include hn hM hbs hroot hb0 hU

/-- The best shape has the log look 0, and all places from `b0` to it have `K' > 0`. -/
lemma way_there : logLook S n u b0 (Real.log (bs / b0)) = 0 ∧ uIcc 0 (Real.log (bs / b0)) ⊆ upPlaces S n u b0 := by
  obtain ⟨i, hi, -⟩ := id hM
  have hm : meanU S n u bs = 1 / bs := meanU_root hn hM hbs ((looksG_zero hn hM hbs).mp hroot)
  have e : b0 * Real.exp (Real.log (bs / b0)) = bs := by rw [Real.exp_log (div_pos hbs hb0)]; field_simp
  constructor
  · rw [logLook, e, hm, mul_one_div_cancel hbs.ne', Real.log_one]
  · intro s hs
    change 0 < meanU S n u (b0 * Real.exp s)
    rcases le_total 0 (Real.log (bs / b0)) with h | h
    · rw [uIcc_of_le h] at hs
      have : b0 ≤ b0 * Real.exp s := le_mul_of_one_le_right hb0.le (Real.one_le_exp hs.1)
      exact hU.trans_le (meanU_mono hn ⟨i, hi⟩ this)
    · rw [uIcc_of_ge h] at hs
      have : bs ≤ b0 * Real.exp s := by rw [← e]; exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr hs.1) hb0.le
      exact (hm ▸ one_div_pos.mpr hbs : 0 < meanU S n u bs).trans_le (meanU_mono hn ⟨i, hi⟩ this)

omit hbs hroot hU hM in
lemma logLook_cont (hS : S.Nonempty) {s : ℝ} (hs : s ∈ upPlaces S n u b0) : ContinuousAt (logLook S n u b0) s ∧ ContinuousAt (fun s => meanU S n u (b0 * Real.exp s)) s := by
  have c : ∀ b, ContinuousAt (meanU S n u) b := fun b => by
    have := sum0_pos (u := u) hn hS b
    rw [powSum_zero] at this
    exact (hasDeriv_expSum1 b).continuousAt.div (hasDeriv_expSum b).continuousAt this.ne'
  have cb : ContinuousAt (fun s => b0 * Real.exp s) s := by fun_prop
  have cm : ContinuousAt (fun s => meanU S n u (b0 * Real.exp s)) s := ContinuousAt.comp (g := meanU S n u) (c _) cb
  have hs' : 0 < meanU S n u (b0 * Real.exp s) := hs
  exact ⟨(cb.mul cm).log (mul_pos (mul_pos hb0 (Real.exp_pos s)) hs').ne', cm⟩

/-- **Theorem 5** of weibull_direct_looks.rst, for failures at known ages and units still running, from any `b0 > 0` with `K'(b0) > 0`. There is a number `a0` such that for all `a > a0` the function
`s(h(0) (1 - w(t)))` is a power series in `t` for `t` from -1 to 1. Its terms at `t = 1` add up to `log (b* / b0)`, and go to 0 geometrically. Each is a finite expression, the same for all data, in `a`, `e^(-a)`, `h(0)`,
`b0` and the sums `∑ n u ^ p e^(b0 u)`, with `p ≤ l + 1` in the term `l` (`series_letters`). -/
theorem shape_from_anywhere : ∃ a0 > 0, ∀ a > a0, ∃ β : ℕ → ℝ,
    (∀ t ∈ Set.Icc (-1 : ℝ) 1, HasSum (fun l => β l * t ^ l) (logPlace S n u b0 (logLook S n u b0 0 * (1 - bend a t)))) ∧
    HasSum (fun l => β (l + 1)) (Real.log (bs / b0)) ∧ (∃ C q : ℝ, 0 < q ∧ q < 1 ∧ ∀ l, |β l| ≤ C * q ^ l) ∧
    ∀ l ≥ 1, β l = (seriesExpr l).val (realLetters S n u a (logLook S n u b0 0) b0) := by
  have hS : S.Nonempty := by obtain ⟨i, hi, -⟩ := hM; exact ⟨i, hi⟩
  obtain ⟨way0, wayUp⟩ := way_there hn hM hbs hroot hb0 hU
  obtain ⟨se, hse⟩ : ∃ se, se = Real.log (bs / b0) := ⟨_, rfl⟩
  rw [← hse] at way0 wayUp ⊢
  obtain ⟨h0, hh0⟩ : ∃ h0, h0 = logLook S n u b0 0 := ⟨_, rfl⟩
  rw [← hh0]
  have real := fun s hs => look_real (u := u) hn hS hb0 (s := s) hs
  have mono := logLook_mono (u := u) hn hS hb0
  obtain ⟨H, hH⟩ : ∃ H : ℂ → ℂ, H = fun s => Complex.log (cLook S n u b0 s) := ⟨_, rfl⟩
  have Hreal : ∀ s ∈ upPlaces S n u b0, H (s:ℂ) = (logLook S n u b0 s : ℂ) := fun s hs => by rw [hH]; exact (real s hs).2
  have Jinj : InjOn H ((fun s : ℝ => (s : ℂ)) '' uIcc 0 se) := by
    rintro _ ⟨s, hs, rfl⟩ _ ⟨t, ht, rfl⟩ e
    simp only [Hreal s (wayUp hs), Hreal t (wayUp ht), Complex.ofReal_inj] at e
    simp only [mono.injOn (wayUp hs) (wayUp ht) e]
  obtain ⟨Ω, Ωo, JΩ, ΩP, Ωinj, HΩ, dinv⟩ := inverse_near (H := H) (H' := fun s => cSlope S n u (b0 * Complex.exp s)) (openPlaces_open (S := S) (n := n) (u := u) (b0 := b0))
    (fun s hs => by rw [hH]; exact cLook_deriv hs) (fun s hs => slope_cont hs.1 (look_ne hs.2.1).2) (fun s hs => hs.2.2)
    (isCompact_uIcc.image Complex.continuous_ofReal) (by rintro _ ⟨s, hs, rfl⟩; exact (real s (wayUp hs)).1) Jinj
  -- the real values
  obtain ⟨Vr, hVr⟩ : ∃ Vr : Set ℝ, Vr = logLook S n u b0 '' {s : ℝ | (s:ℂ) ∈ Ω ∧ s ∈ upPlaces S n u b0} := ⟨_, rfl⟩
  have Vro : IsOpen Vr := by
    rw [isOpen_iff_mem_nhds, hVr]
    rintro _ ⟨s, ⟨hs1, hs2⟩, rfl⟩
    have ev : ∀ᶠ t : ℝ in 𝓝 s, (t:ℂ) ∈ Ω ∧ t ∈ upPlaces S n u b0 :=
      Filter.Eventually.and ((Ωo.preimage Complex.continuous_ofReal).mem_nhds hs1) ((logLook_cont hn hb0 hS hs2).2.eventually_const_lt (show 0 < meanU S n u (b0 * Real.exp s) from hs2))
    obtain ⟨η, hη, hb⟩ := Metric.eventually_nhds_iff.mp ev
    have inb : ∀ t ∈ Set.Icc (s - η / 2) (s + η / 2), (t:ℂ) ∈ Ω ∧ t ∈ upPlaces S n u b0 := fun t ht => hb (by
      rw [Real.dist_eq, abs_lt]; constructor <;> linarith [ht.1, ht.2])
    have iv := intermediate_value_Icc (show s - η / 2 ≤ s + η / 2 by linarith) (f := logLook S n u b0) fun t ht => (logLook_cont hn hb0 hS (inb t ht).2).1.continuousWithinAt
    refine mem_of_superset (Icc_mem_nhds ?_ ?_) (iv.trans (image_mono inb))
    · exact mono (inb _ ⟨le_rfl, by linarith⟩).2 hs2 (by linarith)
    · exact mono hs2 (inb _ ⟨by linarith, le_rfl⟩).2 (by linarith)
  have back : ∀ y ∈ Vr, (y:ℂ) ∈ H '' Ω ∧ Function.invFunOn H Ω y = (logPlace S n u b0 y : ℂ) := by
    rw [hVr]
    rintro _ ⟨s, ⟨hs1, hs2⟩, rfl⟩
    have m : ((logLook S n u b0 s : ℝ) : ℂ) ∈ H '' Ω := ⟨s, hs1, Hreal s hs2⟩
    refine ⟨m, ?_⟩
    have e1 : Function.invFunOn H Ω (logLook S n u b0 s : ℝ) = (s : ℂ) :=
      Ωinj (Function.invFunOn_mem m) hs1 ((Function.invFunOn_eq m).trans (Hreal s hs2).symm)
    have ex : ∃ x ∈ upPlaces S n u b0, logLook S n u b0 x = logLook S n u b0 s := ⟨s, hs2, rfl⟩
    have e2 : logPlace S n u b0 (logLook S n u b0 s) = s := mono.injOn (Function.invFunOn_mem ex) hs2 (Function.invFunOn_eq ex)
    rw [e1, e2]
  have KV : uIcc h0 0 ⊆ Vr := by
    have iv := intermediate_value_uIcc (a := 0) (b := se) (f := logLook S n u b0) fun t ht => (logLook_cont hn hb0 hS (wayUp ht)).1.continuousWithinAt
    rw [way0, ← hh0] at iv
    rw [hVr]
    exact iv.trans (image_mono fun s hs => ⟨JΩ ⟨s, hs, rfl⟩, wayUp hs⟩)
  -- the values near the segment
  obtain ⟨W, hW⟩ : ∃ W : Set ℂ, W = H '' Ω ∩ Complex.re ⁻¹' Vr := ⟨_, rfl⟩
  have Wo : IsOpen W := by rw [hW]; exact HΩ.inter (Vro.preimage Complex.continuous_re)
  have KW : (fun s : ℝ => (s:ℂ)) '' uIcc h0 0 ⊆ W := by
    rw [hW]; rintro _ ⟨y, hy, rfl⟩
    exact ⟨(back y (KV hy)).1, by simpa using KV hy⟩
  obtain ⟨ε, hε, hεW⟩ := (isCompact_uIcc.image Complex.continuous_ofReal).exists_thickening_subset_open Wo KW
  refine ⟨4 * |h0| / ε + 1, by positivity, fun a ha => ?_⟩
  have ha0 : 0 < a := lt_trans (by positivity) ha
  have inW : ∀ t : ℂ, ‖t‖ ≤ 1 → (h0:ℂ) * (1 - cBend a t) ∈ W := by
    intro t ht
    obtain ⟨-, c, hc, hd⟩ := cBend_near ha0 ht
    refine hεW (Metric.mem_thickening_iff.mpr ⟨((h0 * (1 - c) : ℝ) : ℂ), ⟨h0 * (1 - c), ?_, rfl⟩, ?_⟩)
    · have h1 : 0 ≤ 1 - c := by linarith [hc.2]
      have h2 : 1 - c ≤ 1 := by linarith [hc.1]
      rcases le_total 0 h0 with h | h
      · rw [uIcc_of_ge h]; exact ⟨mul_nonneg h h1, by nlinarith⟩
      · rw [uIcc_of_le h]; exact ⟨by nlinarith, mul_nonpos_of_nonpos_of_nonneg h h1⟩
    · rw [dist_eq_norm, show (h0:ℂ) * (1 - cBend a t) - ((h0 * (1 - c) : ℝ) : ℂ) = -(h0:ℂ) * (cBend a t - c) by push_cast; ring, norm_mul, norm_neg, Complex.norm_real, Real.norm_eq_abs]
      calc _ ≤ |h0| * (4 / a) := mul_le_mul_of_nonneg_left hd (abs_nonneg _)
        _ < ε := by
          rw [mul_div_assoc', div_lt_iff₀ ha0]
          have : 4 * |h0| / ε < a := by linarith
          rw [div_lt_iff₀ hε] at this; linarith
  -- a disc that is a little larger
  obtain ⟨g, hg⟩ : ∃ g : ℂ, g = ((1 - Real.exp (-a) : ℝ) : ℂ) := ⟨_, rfl⟩
  obtain ⟨O, hO⟩ : ∃ O : Set ℂ, O = (fun t => 1 - g * t) ⁻¹' Complex.slitPlane ∩ (fun t => (h0:ℂ) * (1 - cBend a t)) ⁻¹' W := ⟨_, rfl⟩
  have cont1 : Continuous fun t : ℂ => 1 - g * t := by fun_prop
  have Oo : IsOpen O := by
    rw [hO]
    refine ContinuousOn.isOpen_inter_preimage (fun t ht => ?_) (Complex.isOpen_slitPlane.preimage cont1) Wo
    have ht' : 1 - ((1 - Real.exp (-a) : ℝ) : ℂ) * t ∈ Complex.slitPlane := by rw [← hg]; exact ht
    exact (continuousAt_const.mul (continuousAt_const.sub (cBend_deriv ht').continuousAt)).continuousWithinAt
  have discO : Metric.closedBall (0:ℂ) 1 ⊆ O := by
    intro t ht
    have ht' : ‖t‖ ≤ 1 := by simpa using ht
    rw [hO]
    refine ⟨?_, inW t ht'⟩
    rw [hg]
    exact Complex.mem_slitPlane_iff.mpr (.inl (cBend_near ha0 ht').1)
  obtain ⟨δ, hδ, hδO⟩ := (isCompact_closedBall (0:ℂ) 1).exists_cthickening_subset_open Oo discO
  rw [cthickening_closedBall hδ.le zero_le_one] at hδO
  -- the function and its slopes
  obtain ⟨F, hF⟩ : ∃ F : ℂ → ℂ, F = fun t => Function.invFunOn H Ω (h0 * (1 - cBend a t)) := ⟨_, rfl⟩
  obtain ⟨env, henv⟩ : ∃ env : ℂ → Letter → ℂ, env = fun t => cLetters S n u a h0 (b0 * Complex.exp (F t)) t := ⟨_, rfl⟩
  have place : ∀ t ∈ O, F t ∈ openPlaces S n u b0 := fun t ht => by
    rw [hO] at ht
    have := ht.2; rw [hW] at this
    rw [hF]; exact ΩP (Function.invFunOn_mem this.1)
  have dF : ∀ t ∈ O, HasDerivAt F (firstExpr.val (env t)) t := by
    intro t ht
    have hp := place t ht
    rw [hO] at ht
    have h2 := ht.2; rw [hW] at h2
    have ht' : 1 - ((1 - Real.exp (-a) : ℝ) : ℂ) * t ∈ Complex.slitPlane := by rw [← hg]; exact ht.1
    have d1 := (((cBend_deriv ht').const_sub 1).const_mul (h0:ℂ))
    have d2 := HasDerivAt.comp (h₂ := Function.invFunOn H Ω) t (dinv _ h2.1) d1
    have eF : Function.invFunOn H Ω ((h0:ℂ) * (1 - cBend a t)) = F t := by rw [hF]
    have eF' : (Function.invFunOn H Ω ∘ fun t => (h0:ℂ) * (1 - cBend a t)) = F := hF.symm
    rw [eF'] at d2
    refine d2.congr_deriv ?_
    rw [eF, firstExpr]
    simp only [Expr.val, henv, lookSlope_val]
    simp only [gExpr, Expr.val, cLetters]
    push_cast; ring
  have good : ∀ t ∈ O, firstExpr.Good (env t) := by
    intro t ht
    obtain ⟨p1, p2, p3⟩ := place t ht
    have p4 := (look_ne p2).2
    rw [hO] at ht
    have ht' := Complex.slitPlane_ne_zero ht.1
    have ea : (a:ℂ) ≠ 0 := by exact_mod_cast ha0.ne'
    have e1 : lookSlopeExpr.val (env t) ≠ 0 := by rw [henv]; simp only [lookSlope_val]; exact p3
    have e0 : env t (.sum 0) ≠ 0 := by rw [henv]; exact p1
    have e4 : env t (.sum 1) ≠ 0 := by rw [henv]; exact p4
    have em : meanExpr.val (env t) ≠ 0 := mul_ne_zero e4 (inv_ne_zero e0)
    have gm : meanExpr.Good (env t) := ⟨trivial, trivial, e0⟩
    refine ⟨⟨⟨trivial, trivial⟩, trivial, trivial, trivial⟩, ⟨trivial, by rw [henv]; exact ea⟩, ⟨⟨trivial, trivial, ⟨trivial, trivial, trivial⟩, trivial⟩, ?_⟩,
      ⟨trivial, trivial, ⟨⟨trivial, trivial, e0⟩, trivial, gm, gm⟩, gm, em⟩, e1⟩
    have : (add (rat 1) (mul (rat (-1)) (mul gExpr (letter .t)))).val (env t) = 1 - g * t := by
      rw [henv, hg]; simp only [gExpr, Expr.val, cLetters]; push_cast; ring
    rw [this]; exact ht'
  have moves : ∀ t ∈ O, ∀ v, HasDerivAt (fun t => env t v) ((letterSlope firstExpr v).val (env t)) t := by
    intro t ht v
    have db : HasDerivAt (fun t => (b0:ℂ) * Complex.exp (F t)) (b0 * Complex.exp (F t) * firstExpr.val (env t)) t :=
      HasDerivAt.comp (h₂ := fun s : ℂ => (b0:ℂ) * Complex.exp s) t (shape_deriv b0 (F t)) (dF t ht)
    cases v with
    | t =>
      have : (fun x => env x .t) = id := by rw [henv]; rfl
      rw [this]; refine (hasDerivAt_id t).congr_deriv ?_; simp [letterSlope, Expr.val]
    | b =>
      have : (fun x => env x .b) = fun t => (b0:ℂ) * Complex.exp (F t) := by rw [henv]; rfl
      rw [this]; refine db.congr_deriv ?_
      simp only [letterSlope, Expr.val]; rw [henv]; rfl
    | sum p =>
      have : (fun x => env x (.sum p)) = fun t => cSum S n u p (b0 * Complex.exp (F t)) := by rw [henv]; rfl
      rw [this]; refine (HasDerivAt.comp (h₂ := cSum S n u p) t (cSum_deriv S n u p _) db).congr_deriv ?_
      simp only [letterSlope, Expr.val]; rw [henv]; rfl
    | a =>
      have : (fun x => env x .a) = fun _ => (a:ℂ) := by rw [henv]; rfl
      rw [this]; refine (hasDerivAt_const t (a:ℂ)).congr_deriv ?_; simp [letterSlope, Expr.val]
    | ea =>
      have : (fun x => env x .ea) = fun _ => ((Real.exp (-a) : ℝ) : ℂ) := by rw [henv]; rfl
      rw [this]; refine (hasDerivAt_const t _).congr_deriv ?_; simp [letterSlope, Expr.val]
    | h0 =>
      have : (fun x => env x .h0) = fun _ => (h0:ℂ) := by rw [henv]; rfl
      rw [this]; refine (hasDerivAt_const t _).congr_deriv ?_; simp [letterSlope, Expr.val]
  have goods : ∀ k, ∀ t ∈ O, (slopesExpr k).Good (env t) := by
    intro k
    induction k with
    | zero => exact good
    | succ k ih => exact fun t ht => slope_good (good t ht) (ih t ht)
  have slopes : ∀ k, ∀ t ∈ O, iteratedDeriv (k + 1) F t = (slopesExpr k).val (env t) := by
    intro k
    induction k with
    | zero => intro t ht; rw [zero_add, iteratedDeriv_one]; exact (dF t ht).deriv
    | succ k ih =>
      intro t ht
      rw [iteratedDeriv_succ]
      have : iteratedDeriv (k + 1) F =ᶠ[𝓝 t] fun t => (slopesExpr k).val (env t) := eventually_of_mem (Oo.mem_nhds ht) ih
      rw [this.deriv_eq]
      exact (expr_slope (moves t ht) (goods k t ht)).deriv
  have diff : DifferentiableOn ℂ F (Metric.ball 0 (1 + δ)) := fun t ht =>
    (dF t (hδO (Metric.ball_subset_closedBall (by rwa [add_comm]  at ht)))).differentiableAt.differentiableWithinAt
  have taylor := fun z hz => Complex.hasSum_taylorSeries_on_ball (z := z) diff hz
  obtain ⟨βc, hβc⟩ : ∃ βc : ℕ → ℂ, βc = fun l => (l.factorial : ℂ)⁻¹ * iteratedDeriv l F 0 := ⟨_, rfl⟩
  have taylor' : ∀ z : ℂ, ‖z‖ < 1 + δ → HasSum (fun l => βc l * z ^ l) (F z) := fun z hz => by
    refine (taylor z (by simpa using hz)).congr_fun fun l => ?_
    rw [hβc]; simp only [sub_zero, smul_eq_mul]; ring
  have Freal : ∀ t ∈ Set.Icc (-1 : ℝ) 1, F t = (logPlace S n u b0 (h0 * (1 - bend a t)) : ℂ) := by
    intro t ht
    have := inW t (by rw [Complex.norm_real, Real.norm_eq_abs, abs_le]; exact ht)
    have e : (h0:ℂ) * (1 - cBend a t) = ((h0 * (1 - bend a t) : ℝ) : ℂ) := by rw [cBend_real ha0 ht.2]; push_cast; ring
    rw [e, hW] at this
    have m : h0 * (1 - bend a t) ∈ Vr := by simpa using this.2
    rw [hF]; simp only; rw [e]; exact (back _ m).2
  have realSum : ∀ t ∈ Set.Icc (-1 : ℝ) 1, HasSum (fun l => (βc l).re * t ^ l) (logPlace S n u b0 (h0 * (1 - bend a t))) := by
    intro t ht
    have h := taylor' t (by rw [Complex.norm_real, Real.norm_eq_abs]; exact (abs_le.mpr ht).trans_lt (by linarith))
    rw [Freal t ht] at h
    have := Complex.hasSum_re h
    simp only [Complex.ofReal_re] at this
    refine this.congr_fun fun l => ?_
    rw [← Complex.ofReal_pow, Complex.re_mul_ofReal]
  have zeroUp : (0:ℝ) ∈ upPlaces S n u b0 := wayUp left_mem_uIcc
  have inv0 : logPlace S n u b0 h0 = 0 := by
    have ex : ∃ x ∈ upPlaces S n u b0, logLook S n u b0 x = h0 := ⟨0, zeroUp, hh0.symm⟩
    exact mono.injOn (Function.invFunOn_mem ex) zeroUp ((Function.invFunOn_eq ex).trans hh0)
  have inv1 : logPlace S n u b0 0 = se := by
    have ex : ∃ x ∈ upPlaces S n u b0, logLook S n u b0 x = 0 := ⟨se, wayUp right_mem_uIcc, way0⟩
    exact mono.injOn (Function.invFunOn_mem ex) (wayUp right_mem_uIcc) ((Function.invFunOn_eq ex).trans way0.symm)
  have b0z : (βc 0).re = 0 := by
    have h := realSum 0 ⟨by norm_num, by norm_num⟩
    rw [(bend_ends ha0).1, sub_zero, mul_one, inv0] at h
    have h' := hasSum_single (f := fun l => (βc l).re * (0:ℝ) ^ l) 0 (fun l hl => by simp [hl])
    simpa using h'.unique h
  refine ⟨fun l => (βc l).re, realSum, ?_, ?_, ?_⟩
  · have h := realSum 1 ⟨by norm_num, by norm_num⟩
    rw [(bend_ends ha0).2, sub_self, mul_zero, inv1] at h
    simp only [one_pow, mul_one] at h
    have := (hasSum_nat_add_iff' 1).mpr h
    simpa [b0z] using this
  · have h := (taylor' ((1 + δ / 2 : ℝ) : ℂ) (by rw [Complex.norm_real, Real.norm_eq_abs, abs_of_pos (by linarith)]; linarith)).summable.tendsto_atTop_zero.norm
    obtain ⟨C, hC⟩ := h.bddAbove_range
    refine ⟨C, (1 + δ / 2)⁻¹, by positivity, inv_lt_one_of_one_lt₀ (by linarith), fun l => ?_⟩
    have := hC ⟨l, rfl⟩
    simp only [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs] at this
    rw [abs_of_pos (show 0 < 1 + δ / 2 by linarith)] at this
    rw [inv_pow, ← div_eq_mul_inv, le_div_iff₀ (by positivity)]
    exact (mul_le_mul_of_nonneg_right (Complex.abs_re_le_norm _) (by positivity)).trans this
  · intro l hl
    obtain ⟨k, rfl⟩ : ∃ k, l = k + 1 := ⟨l - 1, by omega⟩
    have zO : (0:ℂ) ∈ O := discO (by simp)
    have F0 : F 0 = 0 := by
      have := Freal 0 ⟨by norm_num, by norm_num⟩
      rw [(bend_ends ha0).1, sub_zero, mul_one, inv0] at this
      simpa using this
    have env0 : env 0 = fun v => Complex.ofRealHom (realLetters S n u a h0 b0 v) := by
      rw [henv]; simp only [F0, Complex.exp_zero, mul_one]; exact letters_real S n u a h0 b0
    have : βc (k + 1) = (((seriesExpr (k + 1)).val (realLetters S n u a h0 b0) : ℝ) : ℂ) := by
      rw [hβc]; simp only
      rw [slopes k 0 zO, env0, val_map, seriesExpr, Expr.val, atZero_val rfl, Nat.add_sub_cancel]
      simp [Expr.val]
    simp only [this, Complex.ofReal_re]

end Five

/-- **Theorem 5** of weibull_direct_looks.rst: for a complete sample `b0` is any number above 0. -/
theorem shape_from_anywhere_complete {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (h0 : ∑ i ∈ S, n i * u i = 0) (hM : ∃ i ∈ S, 0 < u i) {bs : ℝ} (hbs : 0 < bs)
    (hroot : looksG S n u bs = 0) {b0 : ℝ} (hb0 : 0 < b0) : ∃ a0 > 0, ∀ a > a0, ∃ β : ℕ → ℝ,
    (∀ t ∈ Set.Icc (-1 : ℝ) 1, HasSum (fun l => β l * t ^ l) (logPlace S n u b0 (logLook S n u b0 0 * (1 - bend a t)))) ∧
    HasSum (fun l => β (l + 1)) (Real.log (bs / b0)) ∧ (∃ C q : ℝ, 0 < q ∧ q < 1 ∧ ∀ l, |β l| ≤ C * q ^ l) ∧
    ∀ l ≥ 1, β l = (seriesExpr l).val (realLetters S n u a (logLook S n u b0 0) b0) :=
  shape_from_anywhere hn hM hbs hroot hb0 (div_pos (expSum1_pos hn h0 (u_ne hM) hb0) (expSum_pos hn (u_ne hM) b0))

end Surpyval.DirectLooksSum

#print axioms Surpyval.DirectLooksSum.series_letters
#print axioms Surpyval.DirectLooksSum.shape_from_anywhere
#print axioms Surpyval.DirectLooksSum.shape_from_anywhere_complete
