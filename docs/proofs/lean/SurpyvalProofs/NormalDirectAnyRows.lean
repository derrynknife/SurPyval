import SurpyvalProofs.NormalDirectAnyWindow
import SurpyvalProofs.NormalDirectAnySteps
import SurpyvalProofs.NormalRegression

/-!
# The Normal and the LogNormal in windows, without a search: the likelihood, and one look

Theorem 1 of `docs/proofs/normal_direct_any.rst`. Unit `i` failed at `y` and is in the data only because that is in its window, from `l` to `r`; either can be without an end. `n` is a count or a weight.

In `θ = (k, h) = (1/σ², μ/σ²)` minus the log-likelihood is `F θ = ∑ n (A θ - h y + k y² / 2)` (`normal_win_eq`).
-/

open Real Set Filter Topology Matrix MeasureTheory

namespace Surpyval.NormalDirectAnyRows

open NormalDirectAnyWindow NormalDirectSteps

/-! ## The likelihood -/

/-- `n` units that failed at `y`, each in the window from `l` to `r`. -/
structure WinRow where
  y : ℝ
  l : EReal
  r : EReal
  n : ℝ

/-- A weight above 0, and the failure in its window, which is no single point. -/
def WinRow.Legal (row : WinRow) : Prop := 0 < row.n ∧ row.l ≤ row.y ∧ (row.y : EReal) ≤ row.r ∧ row.l < row.r

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood of the Normal with the mean `mu` and the spread `s`: the density at the failure over the chance of the window. -/
noncomputable def winLik (D : ι → WinRow) (mu s : ℝ) : ℝ := ∑ i, (D i).n * (log (normalDens mu s (D i).y) - log (normalChance mu s (D i).l (D i).r))

/-- `(1 / σ², μ / σ²)`. -/
noncomputable def toKH (mu s : ℝ) : Fin 2 → ℝ := ![1 / s ^ 2, mu / s ^ 2]

/-- What a row adds to `F`, for one unit; with its slope and its second slopes. -/
noncomputable def oneVal (row : WinRow) (θ : Fin 2 → ℝ) : ℝ := log (mom row.l row.r 0 θ) - θ 1 * row.y + θ 0 * row.y ^ 2 / 2

noncomputable def mean1 (row : WinRow) (j : ℕ) (θ : Fin 2 → ℝ) : ℝ := mom row.l row.r j θ / mom row.l row.r 0 θ

noncomputable def oneGrad (row : WinRow) (θ : Fin 2 → ℝ) : Fin 2 → ℝ := ![row.y ^ 2 / 2 - mean1 row 2 θ / 2, mean1 row 1 θ - row.y]

noncomputable def oneHess (row : WinRow) (θ : Fin 2 → ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![(mean1 row 4 θ - mean1 row 2 θ ^ 2) / 4, -(mean1 row 3 θ - mean1 row 1 θ * mean1 row 2 θ) / 2; -(mean1 row 3 θ - mean1 row 1 θ * mean1 row 2 θ) / 2, mean1 row 2 θ - mean1 row 1 θ ^ 2]

/-- `F` of the page, with its slope and second slopes; `k` stays above 0. -/
noncomputable def winFall (D : ι → WinRow) : Fall (Fin 2) where
  G θ := ∑ i, (D i).n * oneVal (D i) θ
  g θ := ∑ i, (D i).n • oneGrad (D i) θ
  H θ := ∑ i, (D i).n • oneHess (D i) θ
  v := Pi.single 0 1

lemma win_dom_iff (D : ι → WinRow) (θ : Fin 2 → ℝ) : θ ∈ (winFall D).Dom ↔ 0 < θ 0 := by simp [Fall.Dom, winFall]

/-! ### It is the log-likelihood -/

lemma area_of_window {a b : EReal} (h : a < b) : ∫ u in win a b, bell u = areaE b - areaE a := by
  induction a with
  | top => exact absurd h not_top_lt
  | bot =>
    induction b with
    | bot => exact absurd h (lt_irrefl _)
    | top =>
      have : win ⊥ ⊤ = univ := eq_univ_of_forall fun y => ⟨EReal.bot_lt_coe y, EReal.coe_lt_top y⟩
      rw [this, setIntegral_univ, areaE_top, areaE_bot, sub_zero, allArea]
    | coe b =>
      have : win ⊥ b = Iio b := by ext y; simp [win]
      rw [this, areaE_coe, areaE_bot, sub_zero, area, integral_Iic_eq_integral_Iio]
  | coe a =>
    induction b with
    | bot => exact absurd h not_lt_bot
    | top =>
      have : win a ⊤ = Ioi a := by ext y; simp [win]
      rw [this, areaE_top, areaE_coe, area, allArea]
      have := intervalIntegral.integral_Iic_add_Ioi (b := a) integrable_bell.integrableOn integrable_bell.integrableOn
      linarith
    | coe b =>
      have hab : a < b := EReal.coe_lt_coe_iff.1 h
      have : win a b = Ioo a b := by ext y; simp [win]
      rw [this, areaE_coe, areaE_coe, area_sub, intervalIntegral.integral_of_le hab.le, integral_Ioc_eq_integral_Ioo]

lemma std_lt_iff {mu s : ℝ} (hs : 0 < s) (e : EReal) (y : ℝ) : (std mu s e < (((y - mu) / s : ℝ) : EReal) ↔ e < y) ∧ ((((y - mu) / s : ℝ) : EReal) < std mu s e ↔ (y : EReal) < e) := by
  have : (((y - mu) / s : ℝ) : EReal) = std mu s (y : EReal) := rfl
  rw [this]
  exact ⟨(std_strictMono hs).lt_iff_lt, (std_strictMono hs).lt_iff_lt⟩

/-- `exp A` is the chance of the window, but for a factor. -/
lemma mom_zero_eq {mu s : ℝ} (hs : 0 < s) {l r : EReal} (h : l < r) : mom l r 0 (toKH mu s) = exp (mu ^ 2 / (2 * s ^ 2)) * s * allArea * normalChance mu s l r := by
  have e1 : ∀ y, y ^ 0 * exp (ex (toKH mu s) y) = exp (mu ^ 2 / (2 * s ^ 2)) * bell ((y - mu) / s) := fun y => by
    rw [pow_zero, one_mul, bell, ← exp_add]; congr 1
    simp only [ex, toKH, cons_val_zero, cons_val_one]; field_simp; ring
  have hA := allArea_pos.ne'
  rw [mom, normalChance, ← area_of_window (std_strictMono hs h)]
  simp only [e1]
  rw [integral_const_mul]
  have e2 : ∫ y in win l r, bell ((y - mu) / s) = s * ∫ u in win (std mu s l) (std mu s r), bell u := by
    rw [← integral_indicator (win_open _ _).measurableSet, ← integral_indicator (win_open _ _).measurableSet]
    set f := (win (std mu s l) (std mu s r)).indicator bell with hf
    have a : ∀ y, (win l r).indicator (fun y => bell ((y - mu) / s)) y = f ((y - mu) / s) := fun y => by
      have : y ∈ win l r ↔ (y - mu) / s ∈ win (std mu s l) (std mu s r) := by
        simp only [win, mem_ofPred_eq]; rw [(std_lt_iff hs l y).1, (std_lt_iff hs r y).2]
      by_cases hy : y ∈ win l r
      · rw [indicator_of_mem hy, hf, indicator_of_mem (this.1 hy)]
      · rw [indicator_of_notMem hy, hf, indicator_of_notMem fun h => hy (this.2 h)]
    simp only [a]
    rw [integral_sub_right_eq_self (fun y => f (y / s)) mu, Measure.integral_comp_div, abs_of_pos hs, smul_eq_mul]
  rw [e2]; field_simp

/-- **Minus the log-likelihood is `F`**, with nothing left over. -/
theorem normal_win_eq {D : ι → WinRow} (hD : ∀ i, (D i).Legal) {mu s : ℝ} (hs : 0 < s) : winLik D mu s = -(winFall D).G (toKH mu s) := by
  simp only [winLik, winFall]
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := (hD i).2.2.2
  have hA := allArea_pos
  have P := normalChance_pos (m := mu) hs h
  rw [← mul_neg]; congr 1
  rw [oneVal, mom_zero_eq hs h, log_mul (by positivity) P.ne', log_mul (by positivity) hA.ne', log_mul (exp_pos _).ne' hs.ne', log_exp, normalDens, log_div (bell_pos _).ne' (by positivity), log_mul hs.ne' hA.ne', bell, log_exp]
  simp only [toKH, cons_val_zero, cons_val_one]
  field_simp; ring

lemma toKH_pos {mu s : ℝ} (hs : 0 < s) : 0 < toKH mu s 0 := by simp only [toKH, cons_val_zero]; positivity

lemma toKH_surj {θ : Fin 2 → ℝ} (h : 0 < θ 0) : toKH (θ 1 / θ 0) (1 / √(θ 0)) = θ := by
  have e : (1 / √(θ 0)) ^ 2 = 1 / θ 0 := by rw [div_pow, sq_sqrt h.le, one_pow]
  funext i
  fin_cases i
  · show 1 / (1 / √(θ 0)) ^ 2 = θ 0
    rw [e, one_div_one_div]
  · simp only [toKH, e]; simp; field_simp

lemma toKH_inj {mu mu' s s' : ℝ} (hs : 0 < s) (hs' : 0 < s') (e : toKH mu s = toKH mu' s') : mu = mu' ∧ s = s' := by
  have e0 := congrFun e 0
  have e1 := congrFun e 1
  simp only [toKH, cons_val_zero, cons_val_one] at e0 e1
  have q : s ^ 2 = s' ^ 2 := by field_simp at e0; linarith
  have q' : s = s' := by nlinarith [sq_eq_sq₀ hs.le hs'.le |>.1 q]
  subst q'
  refine ⟨?_, rfl⟩
  field_simp at e1; exact e1

/-! ## `F` is smooth, and its third slope is tame -/

variable {row : WinRow} {θ d : Fin 2 → ℝ}

lemma one_line (h : row.l < row.r) (hk : 0 < θ 0) : HasDerivAt (fun t : ℝ => oneVal row (θ + t • d)) (oneGrad row θ ⬝ᵥ d) 0 := by
  have a := (window_slopes (d := d) h hk).1
  have c : ∀ i, HasDerivAt (fun t : ℝ => (θ + t • d) i) (d i) 0 := fun i => by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (d i)).const_add (θ i)
  refine ((a.sub ((c 1).mul_const row.y)).add (((c 0).mul_const (row.y ^ 2)).div_const 2)).congr_deriv ?_
  simp only [oneGrad, mean1, on1, dotProduct, Fin.sum_univ_two, cons_val_zero, cons_val_one]; ring

lemma mean1_line (h : row.l < row.r) (hk : 0 < θ 0) (j : ℕ) :
    HasDerivAt (fun t : ℝ => mean1 row j (θ + t • d)) (d 1 * (mean1 row (j + 1) θ - mean1 row j θ * mean1 row 1 θ) - d 0 / 2 * (mean1 row (j + 2) θ - mean1 row j θ * mean1 row 2 θ)) 0 := by
  have z0 : θ + (0 : ℝ) • d = θ := by rw [zero_smul, add_zero]
  have p := (mom_zero_pos h hk).ne'
  refine ((mom_line j hk).div (mom_line 0 hk) (by rw [z0]; exact p)).congr_deriv ?_
  simp only [z0, mean1, zero_add]; field_simp; ring

lemma one_grad_line (h : row.l < row.r) (hk : 0 < θ 0) (e : Fin 2 → ℝ) : HasDerivAt (fun t : ℝ => oneGrad row (θ + t • d) ⬝ᵥ e) (e ⬝ᵥ (oneHess row θ *ᵥ d)) 0 := by
  have a := (((mean1_line (d := d) h hk 2).div_const 2).const_sub (row.y ^ 2 / 2)).mul_const (e 0)
  have b := ((mean1_line (d := d) h hk 1).sub_const row.y).mul_const (e 1)
  refine ((a.add b).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv ?_
  · simp only [oneGrad, dotProduct, Fin.sum_univ_two, cons_val_zero, cons_val_one, Pi.add_apply]
  · simp only [oneHess, mulVec, dotProduct, Fin.sum_univ_two, of_apply, cons_val_zero, cons_val_one, cons_val', cons_val_fin_one]; ring

lemma one_quad (h : row.l < row.r) (hk : 0 < θ 0) : d ⬝ᵥ (oneHess row θ *ᵥ d) = var row.l row.r d θ := by
  have p := (mom_zero_pos h hk).ne'
  simp only [oneHess, mulVec, dotProduct, Fin.sum_univ_two, of_apply, cons_val_zero, cons_val_one, cons_val', cons_val_fin_one, var, on1, on2, mean1]
  field_simp; ring

lemma mean1_smooth (h : row.l < row.r) (hk : 0 < θ 0) (j : ℕ) : ContDiffAt ℝ 1 (mean1 row j) θ := (mom_smooth _ _ j hk).div (mom_smooth _ _ 0 hk) (mom_zero_pos h hk).ne'

variable {D : ι → WinRow}

lemma win_quad (hD : ∀ i, (D i).Legal) (hk : 0 < θ 0) (d : Fin 2 → ℝ) : d ⬝ᵥ ((winFall D).H θ *ᵥ d) = ∑ i, (D i).n * var (D i).l (D i).r d θ := by
  simp only [winFall, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, smul_eq_mul]
  exact Finset.sum_congr rfl fun i _ => by rw [one_quad (hD i).2.2.2 hk]

/-- `F` is smooth and strictly convex, whatever the windows are, if there is a unit. -/
theorem winFall_smooth [Nonempty ι] (hD : ∀ i, (D i).Legal) : (winFall D).Smooth where
  d1 θ hθ h := by
    rw [win_dom_iff] at hθ
    simp only [winFall, sum_dotProduct, smul_dotProduct, smul_eq_mul]
    exact HasDerivAt.fun_sum fun i _ => (one_line (hD i).2.2.2 hθ).const_mul (D i).n
  d2 θ hθ h k := by
    rw [win_dom_iff] at hθ
    simp only [winFall, sum_dotProduct, smul_dotProduct, smul_eq_mul, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul]
    exact HasDerivAt.fun_sum fun i _ => (one_grad_line (hD i).2.2.2 hθ k).const_mul (D i).n
  cg θ hθ j := by
    rw [win_dom_iff] at hθ
    simp only [winFall, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    refine ContDiffAt.sum fun i _ => contDiffAt_const.mul ?_
    have m := mean1_smooth (hD i).2.2.2 hθ
    fin_cases j
    · exact contDiffAt_const.sub ((m 2).div_const 2)
    · exact (m 1).sub contDiffAt_const
  cH θ hθ j k := by
    rw [win_dom_iff] at hθ
    simp only [winFall, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]
    refine ContDiffAt.sum fun i _ => contDiffAt_const.mul ?_
    have m := mean1_smooth (hD i).2.2.2 hθ
    have off := (((m 3).sub ((m 1).mul (m 2))).neg).div_const 2
    fin_cases j <;> fin_cases k
    · exact ((m 4).sub ((m 2).pow 2)).div_const 4
    · exact off
    · exact off
    · exact (m 2).sub ((m 1).pow 2)
  cG θ hθ := by
    rw [win_dom_iff] at hθ
    refine (tendsto_finsetSum _ fun i _ => ?_).mono_left nhdsWithin_le_nhds
    have c := fun j => (continuous_apply (A := fun _ : Fin 2 => ℝ) j).continuousAt (x := θ)
    exact ((((mom_cont 0 hθ).log (mom_zero_pos (hD i).2.2.2 hθ).ne').sub ((c 1).mul_const _)).add (((c 0).mul_const _).div_const 2)).const_mul (D i).n
  pos θ hθ := by
    rw [win_dom_iff] at hθ
    refine Matrix.PosDef.of_dotProduct_mulVec_pos ?_ fun h h0 => ?_
    · simp only [winFall, IsHermitian, conjTranspose_sum, conjTranspose_smul, star_trivial]
      refine Finset.sum_congr rfl fun i _ => ?_
      congr 1
      ext j k; fin_cases j <;> fin_cases k <;> simp [oneHess]
    · rw [star_trivial, win_quad hD hθ]
      exact Finset.sum_pos (fun i _ => mul_pos (hD i).1 (window_var_pos (hD i).2.2.2 hθ h0)) Finset.univ_nonempty

/-- The rows with the window of row `i` count together. -/
noncomputable def together (D : ι → WinRow) (i : ι) : ℝ := by
  classical exact ∑ j, if (D j).l = (D i).l ∧ (D j).r = (D i).r then (D j).n else 0

/-- The page's `Λ = C / √n`, `C = 1620`. -/
noncomputable def lam (n : ℝ) : ℝ := 1620 / √n

lemma lam_pos {n : ℝ} (hn : 0 < n) : 0 < lam n := div_pos (by norm_num) (sqrt_pos.2 hn)

/-- The third slope of `F` along any line is at most `Λ` times the 3/2 power of the second, where the units of each window have the weight `n` at least. -/
theorem winFall_tame (hD : ∀ i, (D i).Legal) {n : ℝ} (hn : 0 < n) (hw : ∀ i, n ≤ together D i) : (winFall D).Tame (lam n) := by
  classical
  intro θ hθ h
  rw [win_dom_iff] at hθ
  refine ⟨∑ i, (D i).n * cum (D i).l (D i).r h θ, ?_, ?_⟩
  · have a := HasDerivAt.fun_sum (u := Finset.univ) fun i _ => ((window_slopes (d := h) (hD i).2.2.2 hθ).2.2).const_mul (D i).n
    have near : ∀ᶠ t : ℝ in 𝓝 0, 0 < (θ + t • h) 0 := by
      have c : Continuous fun t : ℝ => (θ + t • h) 0 := by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; fun_prop
      exact Tendsto.eventually_const_lt (by simpa using hθ) c.continuousAt
    exact a.congr_of_eventuallyEq (near.mono fun t ht => win_quad hD ht h)
  · rw [win_quad hD hθ]
    set V := fun i => var (D i).l (D i).r h θ with hV
    have V0 : ∀ i, 0 ≤ V i := fun i => by
      by_cases h0 : h = 0
      · simp [hV, h0, var, on1, on2]
      · exact (window_var_pos (hD i).2.2.2 hθ h0).le
    set Q := ∑ i, (D i).n * V i with hQ
    have Q0 : 0 ≤ Q := Finset.sum_nonneg fun i _ => mul_nonneg (hD i).1.le (V0 i)
    have sn := sqrt_pos.2 hn
    -- one window has at most the whole
    have part : ∀ i, √(V i) ≤ √Q / √n := fun i => by
      rw [le_div_iff₀ sn, ← sqrt_mul (V0 i)]
      refine sqrt_le_sqrt ?_
      calc V i * n ≤ V i * together D i := mul_le_mul_of_nonneg_left (hw i) (V0 i)
        _ = ∑ j, if (D j).l = (D i).l ∧ (D j).r = (D i).r then (D j).n * V j else 0 := by
          rw [together, Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          split_ifs with hj
          · simp only [hV]; rw [hj.1, hj.2]; ring
          · ring
        _ ≤ Q := Finset.sum_le_sum fun j _ => by
          split_ifs
          · exact le_rfl
          · exact mul_nonneg (hD j).1.le (V0 j)
    calc |∑ i, (D i).n * cum (D i).l (D i).r h θ| ≤ ∑ i, (D i).n * (1620 * √(V i) ^ 3) := (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => by
          rw [abs_mul, abs_of_pos (hD i).1]; exact mul_le_mul_of_nonneg_left (window_third (hD i).2.2.2 hθ) (hD i).1.le)
      _ ≤ ∑ i, (D i).n * V i * (1620 * (√Q / √n)) := Finset.sum_le_sum fun i _ => by
          have e : √(V i) ^ 3 = V i * √(V i) := by rw [pow_succ, sq_sqrt (V0 i)]
          rw [e]
          have := mul_le_mul_of_nonneg_left (part i) (mul_nonneg (mul_nonneg (hD i).1.le (V0 i)) (show (0 : ℝ) ≤ 1620 by norm_num))
          linarith
      _ = lam n * √Q ^ 3 := by rw [← Finset.sum_mul, ← hQ, lam, pow_succ (√Q), sq_sqrt Q0]; ring

/-! ## Theorem 1 -/

/-- `(mu, s)` is a best answer. -/
def IsWinBest (D : ι → WinRow) (mu s : ℝ) : Prop := 0 < s ∧ ∀ mu' s', 0 < s' → winLik D mu' s' ≤ winLik D mu s

lemma win_best_iff (hD : ∀ i, (D i).Legal) {mu s : ℝ} (hs : 0 < s) : IsWinBest D mu s ↔ (winFall D).Lowest (toKH mu s) := by
  constructor
  · intro h
    refine ⟨(win_dom_iff D _).2 (toKH_pos hs), fun θ hθ => ?_⟩
    rw [win_dom_iff] at hθ
    have p : 0 < 1 / √(θ 0) := by have := sqrt_pos.2 hθ; positivity
    have := h.2 (θ 1 / θ 0) _ p
    rw [normal_win_eq hD hs, normal_win_eq hD p, toKH_surj hθ] at this; linarith
  · intro h
    refine ⟨hs, fun mu' s' hs' => ?_⟩
    rw [normal_win_eq hD hs, normal_win_eq hD hs']
    linarith [h.2 _ ((win_dom_iff D _).2 (toKH_pos (mu := mu') hs'))]

/-- Whatever the windows are, there is one best answer at most. -/
theorem normal_win_one_best [Nonempty ι] (hD : ∀ i, (D i).Legal) {mu s mu' s' : ℝ} (h : IsWinBest D mu s) (h' : IsWinBest D mu' s') : mu = mu' ∧ s = s' :=
  toKH_inj h.1 h'.1 ((winFall_smooth hD).one_lowest ((win_best_iff hD h.1).1 h) ((win_best_iff hD h'.1).1 h'))

/-- `λ`, and the way `-log(1 - u) / Λ` that the best is off at the most. -/
noncomputable def winDec (D : ι → WinRow) (θ : Fin 2 → ℝ) : ℝ := (winFall D).dec θ
noncomputable def winFar (D : ι → WinRow) (θ : Fin 2 → ℝ) (n : ℝ) : ℝ := -log (1 - winDec D θ * lam n) / lam n

/-- **Theorem 1** of normal_direct_any.rst. One look at `(mu, s)`. The units of each window have the weight `n` at least, all together, and `Λ = 1620 / √n`. If `u = λ Λ ≤ 1/2` and `t* √((H⁻¹)_kk) < k` with `t* = -log(1 - u) / Λ`, then there is a best Normal, one only; the log-likelihood is below its by at
most `(u + (1 - u) log(1 - u)) / Λ²`; and in the lengths `√(d'Hd)` it is at most `t*` away. -/
theorem normal_win_verified [Nonempty ι] (hD : ∀ i, (D i).Legal) {n : ℝ} (hn : 0 < n) (hw : ∀ i, n ≤ together D i) {mu s : ℝ} (hs : 0 < s) (hu : winDec D (toKH mu s) * lam n ≤ 1 / 2)
    (hk : winFar D (toKH mu s) n * √(((winFall D).H (toKH mu s))⁻¹ 0 0) < 1 / s ^ 2) :
    ∃ mu' s', IsWinBest D mu' s' ∧ (∀ mu'' s'', IsWinBest D mu'' s'' → mu'' = mu' ∧ s'' = s') ∧
      0 ≤ winLik D mu' s' - winLik D mu s ∧ winLik D mu' s' - winLik D mu s ≤ offBy (winDec D (toKH mu s) * lam n) / lam n ^ 2 ∧
        √((toKH mu' s' - toKH mu s) ⬝ᵥ ((winFall D).H (toKH mu s) *ᵥ (toKH mu' s' - toKH mu s))) ≤ winFar D (toKH mu s) n := by
  have hS := winFall_smooth hD
  set θ := toKH mu s with hθd
  have hθ : θ ∈ (winFall D).Dom := (win_dom_iff D _).2 (toKH_pos hs)
  have hH := hS.pos θ hθ
  have L0 := lam_pos hn
  have k0 : θ 0 = 1 / s ^ 2 := by simp [hθd, toKH]
  have reach : (winFall D).reach θ (Pi.single 0 1) = √(((winFall D).H θ)⁻¹ 0 0) := by
    rw [Fall.reach]; congr 1
    simp only [single_dotProduct, one_mul, mulVec_single_one, col_apply]
  -- `k` stays above 0 on the way
  have dom : ∀ h, (winFall D).len θ h = 1 → ∀ t ∈ Icc 0 ((winFall D).far θ (lam n)), θ + t • h ∈ (winFall D).Dom := fun h h1 t ht => by
    rw [win_dom_iff]
    have a := (winFall D).dot_le_reach hH (Pi.single 0 1) h
    rw [reach, h1, mul_one, single_dotProduct, one_mul] at a
    have b : |t * h 0| ≤ winFar D θ n * √(((winFall D).H θ)⁻¹ 0 0) := by
      rw [abs_mul, abs_of_nonneg ht.1]; exact mul_le_mul ht.2 a (abs_nonneg _) (ht.1.trans ht.2)
    have c := (abs_le.1 b).1
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    linarith
  obtain ⟨t, low, uniq, h1, h2⟩ := hS.fall_look hθ L0 hu fun h hh t ht => ⟨dom h hh t ht, hS.slow_line (winFall_tame hD hn hw) hh (dom h hh) ht⟩
  have ht := (win_dom_iff D t).1 low.1
  have p : 0 < 1 / √(t 0) := by have := sqrt_pos.2 ht; positivity
  have es := toKH_surj ht
  have best : IsWinBest D (t 1 / t 0) (1 / √(t 0)) := (win_best_iff hD p).2 (by rwa [es])
  refine ⟨_, _, best, fun mu'' s'' h' => ?_, ?_, ?_, ?_⟩
  · refine toKH_inj h'.1 p ?_
    rw [uniq _ ((win_best_iff hD h'.1).1 h'), es]
  · linarith [best.2 mu s hs]
  · rw [normal_win_eq hD p, normal_win_eq hD hs, es, ← hθd]; unfold winDec; linarith
  · rw [es]; exact h2

/-! ## The LogNormal -/

/-- `n` units that failed at the age `x`, each in the window of ages from `l` to `r`. -/
structure AgeRow where
  x : ℝ
  l : ℝ
  r : WithTop ℝ
  n : ℝ

/-- A weight above 0, ages that are not below 0, and the failure in its window. -/
def AgeRow.Legal (row : AgeRow) : Prop := 0 < row.n ∧ 0 ≤ row.l ∧ 0 < row.x ∧ row.l ≤ row.x ∧ (row.x : WithTop ℝ) ≤ row.r ∧ (row.l : WithTop ℝ) < row.r

/-- The row on the logs of the ages. -/
noncomputable def AgeRow.onLogs (row : AgeRow) : WinRow := ⟨log row.x, logEnd row.l, logEndTop row.r, row.n⟩

lemma AgeRow.onLogs_legal {row : AgeRow} (h : row.Legal) : row.onLogs.Legal := by
  obtain ⟨hn, hl, hx, h1, h2, h3⟩ := h
  refine ⟨hn, ?_, ?_, logEndTop_lt hl h3⟩
  · show logEnd row.l ≤ (log row.x : ℝ)
    rw [← logEnd_coe hx]
    rcases h1.eq_or_lt with e | h1
    · rw [e]
    · exact (logEnd_lt hl h1).le
  · show ((log row.x : ℝ) : EReal) ≤ logEndTop row.r
    rw [← logEnd_coe hx]; exact logEndTop_le hx.le h2

/-- The log-likelihood of the LogNormal: the log of the age is normal with the mean `mu` and the spread `s`. -/
noncomputable def lognormWinLik (D : ι → AgeRow) (mu s : ℝ) : ℝ :=
  ∑ i, (D i).n * (log (normalDens mu s (log (D i).x) / (D i).x) - log (normalChance mu s (logEnd (D i).l) (logEndTop (D i).r)))

/-- It is that of the Normal on the logs of the ages, less what does not hang on the parameters. -/
theorem lognorm_win_eq {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) {mu s : ℝ} (hs : 0 < s) :
    lognormWinLik D mu s = winLik (fun i => (D i).onLogs) mu s - ∑ i, (D i).n * log (D i).x := by
  rw [lognormWinLik, winLik, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [log_div (normalDens_pos hs _).ne' (hD i).2.2.1.ne']
  simp only [AgeRow.onLogs]; ring

/-- `(mu, s)` is a best LogNormal. -/
def IsLognormWinBest (D : ι → AgeRow) (mu s : ℝ) : Prop := 0 < s ∧ ∀ mu' s', 0 < s' → lognormWinLik D mu' s' ≤ lognormWinLik D mu s

lemma lognorm_win_best {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) {mu s : ℝ} (hs : 0 < s) : IsLognormWinBest D mu s ↔ IsWinBest (fun i => (D i).onLogs) mu s := by
  refine and_congr_right fun _ => forall₂_congr fun mu' s' => forall_congr' fun hs' => ?_
  rw [lognorm_win_eq hD hs', lognorm_win_eq hD hs, sub_le_sub_iff_right]

/-- Whatever the windows are, there is one best LogNormal at most. -/
theorem lognormal_win_one_best [Nonempty ι] {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) {mu s mu' s' : ℝ} (h : IsLognormWinBest D mu s) (h' : IsLognormWinBest D mu' s') : mu = mu' ∧ s = s' :=
  normal_win_one_best (fun i => AgeRow.onLogs_legal (hD i)) ((lognorm_win_best hD h.1).1 h) ((lognorm_win_best hD h'.1).1 h')

/-- **Theorem 1** of normal_direct_any.rst for the LogNormal: the same look, on the logs of the ages. -/
theorem lognormal_win_verified [Nonempty ι] {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) {E : ι → WinRow} (hE : E = fun i => (D i).onLogs) {n : ℝ} (hn : 0 < n) (hw : ∀ i, n ≤ together E i) {mu s : ℝ} (hs : 0 < s)
    (hu : winDec E (toKH mu s) * lam n ≤ 1 / 2) (hk : winFar E (toKH mu s) n * √(((winFall E).H (toKH mu s))⁻¹ 0 0) < 1 / s ^ 2) :
    ∃ mu' s', IsLognormWinBest D mu' s' ∧ (∀ mu'' s'', IsLognormWinBest D mu'' s'' → mu'' = mu' ∧ s'' = s') ∧
      0 ≤ lognormWinLik D mu' s' - lognormWinLik D mu s ∧ lognormWinLik D mu' s' - lognormWinLik D mu s ≤ offBy (winDec E (toKH mu s) * lam n) / lam n ^ 2 ∧
        √((toKH mu' s' - toKH mu s) ⬝ᵥ ((winFall E).H (toKH mu s) *ᵥ (toKH mu' s' - toKH mu s))) ≤ winFar E (toKH mu s) n := by
  have hL : ∀ i, (E i).Legal := fun i => by rw [hE]; exact AgeRow.onLogs_legal (hD i)
  obtain ⟨mu', s', h1, h2, h3, h4, h5⟩ := normal_win_verified hL hn hw hs hu hk
  have hs' := h1.1
  have d : lognormWinLik D mu' s' - lognormWinLik D mu s = winLik E mu' s' - winLik E mu s := by rw [lognorm_win_eq hD hs', lognorm_win_eq hD hs, hE]; ring
  exact ⟨mu', s', (lognorm_win_best hD hs').2 (hE ▸ h1), fun mu'' s'' h => h2 _ _ (hE ▸ (lognorm_win_best hD h.1).1 h), by rw [d]; exact h3, by rw [d]; exact h4, h5⟩

end Surpyval.NormalDirectAnyRows

#print axioms Surpyval.NormalDirectAnyRows.normal_win_eq
#print axioms Surpyval.NormalDirectAnyRows.winFall_smooth
#print axioms Surpyval.NormalDirectAnyRows.winFall_tame
#print axioms Surpyval.NormalDirectAnyRows.normal_win_one_best
#print axioms Surpyval.NormalDirectAnyRows.normal_win_verified
#print axioms Surpyval.NormalDirectAnyRows.lognorm_win_eq
#print axioms Surpyval.NormalDirectAnyRows.lognormal_win_one_best
#print axioms Surpyval.NormalDirectAnyRows.lognormal_win_verified
