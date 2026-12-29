import SurpyvalProofs.TruncatedBestTilt

/-!
# Failures through any windows, for the Normal: Theorem 8

`docs/proofs/truncated.rst`, Theorem 8. Every row is a failure at a known time, in any window. One point at most has a slope of zero, and it is the only highest one (`normal_windows_one`). There is a
highest point if no law `exp (-H y)` can be one in every window (`normal_windows_open`), and else exactly if the sum of the squares of the failures is below that of the means of `y ^ 2` under the best
such law cut to the windows (`normal_windows_best_iff`). The LogNormal is the Normal on the logs (`TruncatedPackage.lean`).

In `k = a ^ 2` and `h = - a b` minus the log-likelihood is `F` of `docs/proofs/normal_direct_any.rst`, which is smooth and strictly convex (`winFall_smooth`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedBestWindows

open TruncatedDefinitions TruncatedLimits TruncatedLimitsRight TruncatedLimitsWhole TruncatedLimitsReached TruncatedFour TruncatedBestNear TruncatedBestFlat TruncatedBestTilt NormalDirectAnyWindow NormalDirectAnyRows NormalDirectSteps

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## The likelihood in `k` and `h` -/

/-- The row as in `NormalDirectAnyRows.lean`. -/
noncomputable def toWin (row : LineRow) : WinRow := ⟨age row, row.l, row.r, row.n⟩

omit [Fintype ι] in
lemma win_legal (hD : ∀ i, (D i).Legal) (hE : Exact D) (i : ι) : (toWin (D i)).Legal := by
  obtain ⟨-, k2, k3, k4, k5⟩ := row_facts hD hE i
  exact ⟨k4, k2.le, k3, k5⟩

/-- `(k, h) = (a ^ 2, - a b)`. -/
noncomputable def coords (a b : ℝ) : Fin 2 → ℝ := ![a ^ 2, -(a * b)]

lemma coords_eq {a : ℝ} (ha : 0 < a) (b : ℝ) : toKH (-b / a) (1 / a) = coords a b := by
  unfold toKH coords; congr 1
  · field_simp
  · congr 1; field_simp

lemma upTo_area {a : ℝ} (ha : 0 < a) (b : ℝ) (e : EReal) : normal.upTo a b e = areaE (std (-b / a) (1 / a) e) / allArea := by
  induction e with
  | bot => simp
  | top => simp [div_self allArea_pos.ne']
  | coe x =>
    rw [Law.upTo_coe, std_coe, areaE_coe]
    have : (x - -b / a) / (1 / a) = a * x + b := by field_simp; ring
    rw [this]; rfl

/-- **The log-likelihood is `-F`** in these numbers. -/
lemma lik_fall (hD : ∀ i, (D i).Legal) (hE : Exact D) {a : ℝ} (ha : 0 < a) (b : ℝ) : normal.lik D a b = -(winFall fun i => toWin (D i)).G (coords a b) := by
  rw [← coords_eq ha, ← normal_win_eq (win_legal hD hE) (one_div_pos.mpr ha)]
  refine Finset.sum_congr rfl fun i _ => ?_
  have d : normal.seen a b (D i).seen = normalDens (-b / a) (1 / a) (age (D i)) := by
    rw [(row_facts hD hE i).1]
    simp only [Law.seen, Law.dens, normalDens, normal]
    have : (age (D i) - -b / a) / (1 / a) = a * age (D i) + b := by field_simp; ring
    rw [this]; field_simp
  have c : normal.chance a b (D i).l (D i).r = normalChance (-b / a) (1 / a) (D i).l (D i).r := by rw [Law.chance, upTo_area ha, upTo_area ha, normalChance, sub_div]
  rw [Law.add, d, c]; rfl

lemma coords_dom {a : ℝ} (ha : 0 < a) (b : ℝ) : coords a b ∈ (winFall fun i => toWin (D i)).Dom := (win_dom_iff _ _).mpr (by simp only [coords, Matrix.cons_val_zero]; positivity)

lemma coords_back {θ : Fin 2 → ℝ} (h : 0 < θ 0) : coords (√(θ 0)) (-θ 1 / √(θ 0)) = θ := by
  have := (sqrt_pos.mpr h).ne'
  funext i; fin_cases i
  · simp [coords, sq_sqrt h.le]
  · simp only [coords]; simp; field_simp

lemma best_iff_lowest (hD : ∀ i, (D i).Legal) (hE : Exact D) {a : ℝ} (ha : 0 < a) (b : ℝ) : normal.IsBest D a b ↔ (winFall fun i => toWin (D i)).Lowest (coords a b) := by
  constructor
  · refine fun h => ⟨coords_dom ha b, fun θ hθ => ?_⟩
    rw [win_dom_iff] at hθ
    have k := h.2 (√(θ 0)) (-θ 1 / √(θ 0)) (sqrt_pos.mpr hθ)
    rw [lik_fall hD hE ha, lik_fall hD hE (sqrt_pos.mpr hθ), coords_back hθ] at k; linarith
  · refine fun h => ⟨ha, fun a' b' ha' => ?_⟩
    rw [lik_fall hD hE ha, lik_fall hD hE ha']
    exact neg_le_neg (h.2 _ (coords_dom ha' b'))

/-- **Theorem 8** of truncated.rst, first statement. For the Normal and failures in any windows: a member at which the log-likelihood has a slope of zero is a highest point, and there is no other
highest point and no other member with a slope of zero. -/
theorem normal_windows_one [Nonempty ι] (hD : ∀ i, (D i).Legal) (hE : Exact D) {a b : ℝ} (ha : 0 < a) (h0 : HasFDerivAt (fun q : ℝ × ℝ => normal.lik D q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (a, b)) :
    normal.IsBest D a b ∧ (∀ a' b', normal.IsBest D a' b' → a' = a ∧ b' = b) ∧
      ∀ a' b', 0 < a' → HasFDerivAt (fun q : ℝ × ℝ => normal.lik D q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (a', b') → a' = a ∧ b' = b := by
  have hS := winFall_smooth (win_legal hD hE)
  have flat : ∀ a b, 0 < a → HasFDerivAt (fun q : ℝ × ℝ => normal.lik D q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (a, b) → normal.IsBest D a b := fun a b ha h0 => by
    refine (best_iff_lowest hD hE ha b).mpr (hS.lowest_of_flat (coords_dom ha b) ?_)
    have key : ∀ v : Fin 2 → ℝ, (winFall fun i => toWin (D i)).g (coords a b) ⬝ᵥ v = 0 := fun v => by
      -- the members along a line in `(k, h)`
      let k : ℝ → ℝ := fun t => a ^ 2 + t * v 0
      let h : ℝ → ℝ := fun t => -(a * b) + t * v 1
      have k0 : k 0 = a ^ 2 := by simp [k]
      have dk : HasDerivAt k (v 0) 0 := (((hasDerivAt_id (0 : ℝ)).mul_const (v 0)).const_add (a ^ 2)).congr_deriv (one_mul _)
      have dh : HasDerivAt h (v 1) 0 := (((hasDerivAt_id (0 : ℝ)).mul_const (v 1)).const_add (-(a * b))).congr_deriv (one_mul _)
      have a2 : 0 < a ^ 2 := by positivity
      have ds := dk.sqrt (by rw [k0]; exact a2.ne')
      have s0 : √(k 0) = a := by rw [k0, sqrt_sq ha.le]
      have dq := (dh.neg.div ds (by rw [s0]; exact ha.ne'))
      have pt : (√(k 0), -h 0 / √(k 0)) = (a, b) := by rw [s0]; simp only [h, zero_mul, add_zero, neg_neg]; congr 1; field_simp
      have path := ds.prodMk dq
      have c : HasDerivAt (fun t : ℝ => normal.lik D (√(k t)) (-h t / √(k t))) 0 0 := by
        have h1 : HasFDerivAt (fun q : ℝ × ℝ => normal.lik D q.1 q.2) (0 : ℝ × ℝ →L[ℝ] ℝ) ((fun t : ℝ => (√(k t), -h t / √(k t))) 0) := by simp only [pt]; exact h0
        have h2 := h1.comp_hasDerivAt (0 : ℝ) path
        rw [zero_apply] at h2; exact h2
      have e := hS.d1 (coords a b) (coords_dom ha b) v
      have ev : ∀ᶠ t in 𝓝 (0 : ℝ), 0 < k t := dk.continuousAt.eventually (lt_mem_nhds (by rw [k0]; exact a2))
      have c' : HasDerivAt (fun t : ℝ => (winFall fun i => toWin (D i)).G (coords a b + t • v)) 0 0 := by
        refine (c.fun_neg.congr_deriv neg_zero).congr_of_eventuallyEq (ev.mono fun t ht => ?_)
        have l := lik_fall hD hE (sqrt_pos.mpr ht) (-h t / √(k t))
        have w : coords (√(k t)) (-h t / √(k t)) = coords a b + t • v := by
          have := coords_back (θ := coords a b + t • v) (by simpa [coords] using ht)
          simpa [coords, k, h] using this
        rw [w] at l
        show (winFall fun i => toWin (D i)).G (coords a b + t • v) = -normal.lik D (√(k t)) (-h t / √(k t))
        rw [l, neg_neg]
      exact e.unique c'
    funext i
    have := key (Pi.single i 1)
    simpa using this
  have one : ∀ a' b', normal.IsBest D a' b' → a' = a ∧ b' = b := fun a' b' h' => by
    have e := hS.one_lowest ((best_iff_lowest hD hE h'.1 b').mp h') ((best_iff_lowest hD hE ha b).mp (flat a b ha h0))
    have e0 : a' ^ 2 = a ^ 2 := by simpa [coords] using congrFun e 0
    have e1 : a' * b' = a * b := by simpa [coords] using congrFun e 1
    have ea : a' = a := (sq_eq_sq₀ h'.1.le ha.le).mp e0
    subst ea
    exact ⟨rfl, mul_left_cancel₀ ha.ne' e1⟩
  exact ⟨flat a b ha h0, one, fun a' b' ha' h' => one a' b' (flat a' b' ha' h')⟩

/-! ## The tangent plane at a limit law -/

/-- One window: the integral of the Normal's part is above that of its tangent at the law `exp (-H y)`. -/
lemma tangent {l r : EReal} {H : ℝ} (h : Carries l r H) (hw : l < r) {θ : Fin 2 → ℝ} (hk : 0 < θ 0) :
    log (size l r H) + ((θ 1 + H) * (moment l r 1 H / size l r H) - θ 0 / 2 * (moment l r 2 H / size l r H)) < log (mom l r 0 θ) := by
  have sp := size_pos h hw
  set c := (θ 1 + H) * (moment l r 1 H / size l r H) - θ 0 / 2 * (moment l r 2 H / size l r H) with hc
  let v : ℝ → ℝ := fun y => (θ 1 + H) * y - θ 0 / 2 * y ^ 2 - c
  let f : ℝ → ℝ := fun y => exp (-(H * y)) * (exp (v y) - (1 + v y))
  have i0 := win_integrable h
  have i1 := moment_integrable h 1
  have i2 := moment_integrable h 2
  have im : IntegrableOn (fun y => exp (ex θ y)) (win l r) := by simpa using mom_int l r 0 hk
  have e1 : ∀ y, f y = exp (-c) * exp (ex θ y) - ((1 - c) * exp (-(H * y)) + (θ 1 + H) * (y ^ 1 * exp (-(H * y))) - θ 0 / 2 * (y ^ 2 * exp (-(H * y)))) := fun y => by
    have : exp (-(H * y)) * exp (v y) = exp (-c) * exp (ex θ y) := by rw [← exp_add, ← exp_add]; congr 1; simp only [v, ex]; ring
    simp only [f]; rw [mul_sub, this]; simp only [v]; ring
  have ii : IntegrableOn (fun y => (1 - c) * exp (-(H * y)) + (θ 1 + H) * (y ^ 1 * exp (-(H * y))) - θ 0 / 2 * (y ^ 2 * exp (-(H * y)))) (win l r) :=
    ((i0.const_mul _).add (i1.const_mul _)).sub (i2.const_mul _)
  have fi : IntegrableOn f (win l r) := by
    rw [show f = _ from funext e1]; exact (im.const_mul _).sub ii
  have total : ∫ y in win l r, f y = exp (-c) * mom l r 0 θ - size l r H := by
    simp only [e1]
    have j1 : ∫ y in win l r, ((1 - c) * exp (-(H * y)) + (θ 1 + H) * (y ^ 1 * exp (-(H * y)))) = (1 - c) * (∫ y in win l r, exp (-(H * y))) + (θ 1 + H) * ∫ y in win l r, y ^ 1 * exp (-(H * y)) := by
      rw [← integral_const_mul, ← integral_const_mul]; exact integral_add (i0.const_mul _) (i1.const_mul _)
    have j2 : ∫ y in win l r, ((1 - c) * exp (-(H * y)) + (θ 1 + H) * (y ^ 1 * exp (-(H * y))) - θ 0 / 2 * (y ^ 2 * exp (-(H * y)))) =
        (∫ y in win l r, ((1 - c) * exp (-(H * y)) + (θ 1 + H) * (y ^ 1 * exp (-(H * y))))) - θ 0 / 2 * ∫ y in win l r, y ^ 2 * exp (-(H * y)) := by
      rw [← integral_const_mul]; exact integral_sub ((i0.const_mul _).add (i1.const_mul _)) (i2.const_mul _)
    rw [integral_sub (im.const_mul _) ii, integral_const_mul, j2, j1]
    have m : ∀ j, ∫ y in win l r, y ^ j * exp (-(H * y)) = moment l r j H := fun j => by rw [moment, cut_win]
    rw [m, m, show ∫ y in win l r, exp (-(H * y)) = size l r H by rw [size, cut_win], show ∫ y in win l r, exp (ex θ y) = mom l r 0 θ by simp [mom]]
    have : c * size l r H = (θ 1 + H) * moment l r 1 H - θ 0 / 2 * moment l r 2 H := by rw [hc]; field_simp
    linear_combination this
  have nn : ∀ y, 0 ≤ f y := fun y => mul_nonneg (exp_pos _).le (by have := add_one_le_exp (v y); linarith)
  have cf : Continuous f := by simp only [f, v]; fun_prop
  -- three places of the window: the square cannot be 0 at all three
  obtain ⟨y, hy, hv⟩ : ∃ y ∈ win l r, v y ≠ 0 := by
    obtain ⟨x1, a1, b1⟩ := EReal.lt_iff_exists_real_btwn.mp hw
    obtain ⟨x2, a2, b2⟩ := EReal.lt_iff_exists_real_btwn.mp b1
    obtain ⟨x3, a3, b3⟩ := EReal.lt_iff_exists_real_btwn.mp b2
    by_contra hn
    push Not at hn
    have z1 := hn x1 ⟨a1, b1⟩
    have z2 := hn x2 ⟨a1.trans a2, b2⟩
    have z3 := hn x3 ⟨a1.trans (a2.trans a3), b3⟩
    have l12 := EReal.coe_lt_coe_iff.mp a2
    have l23 := EReal.coe_lt_coe_iff.mp a3
    simp only [v] at z1 z2 z3
    have : θ 0 / 2 * ((x2 - x1) * (x3 - x2) * (x3 - x1)) = 0 := by linear_combination -(x3 - x2) * z1 + (x3 - x1) * z2 - (x2 - x1) * z3
    exact this.not_gt (mul_pos (half_pos hk) (mul_pos (mul_pos (sub_pos.mpr l12) (sub_pos.mpr l23)) (sub_pos.mpr (l12.trans l23))))
  have pos : 0 < ∫ y in win l r, f y := by
    rw [setIntegral_pos_iff_support_of_nonneg_ae (.of_forall nn) fi]
    refine (cf.isOpen_support.inter (win_open l r)).measure_pos volume ⟨y, ?_, hy⟩
    exact (mul_pos (exp_pos _) (by have := add_one_lt_exp hv; linarith)).ne'
  rw [total, sub_pos] at pos
  have := log_lt_log sp pos
  rw [log_mul (exp_pos _).ne' (mom_zero_pos hw hk).ne', log_exp] at this
  linarith

/-- The mean of `y ^ 2` under the law `exp (-H y)` cut to the window. -/
lemma mean_square (l r : EReal) (H : ℝ) : meanOver H (fun y => y ^ 2) l r = moment l r 2 H / size l r H := rfl

/-- **No member is above the tangent plane** at the best limit law. -/
lemma below_plane [Nonempty ι] (hD : ∀ i, (D i).Legal) (hE : Exact D) {H : ℝ} (h : AllCarry D H) (best : ∀ H', AllCarry D H' → tiltValue D H' ≤ tiltValue D H) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    normal.lik D a b < tiltValue D H + a ^ 2 / 2 * (∑ i, (D i).n * meanOver H (fun y => y ^ 2) (D i).l (D i).r - ∑ i, (D i).n * age (D i) ^ 2) := by
  have bal := balance hD hE h best
  have rows := row_facts hD hE
  have k0 : 0 < coords a b 0 := by simp only [coords, Matrix.cons_val_zero]; positivity
  have e : tiltValue D H + a ^ 2 / 2 * (∑ i, (D i).n * meanOver H (fun y => y ^ 2) (D i).l (D i).r - ∑ i, (D i).n * age (D i) ^ 2) =
      ∑ i, (D i).n * -(log (size (D i).l (D i).r H) + ((coords a b 1 + H) * (moment (D i).l (D i).r 1 H / size (D i).l (D i).r H) - coords a b 0 / 2 * (moment (D i).l (D i).r 2 H / size (D i).l (D i).r H))
        - coords a b 1 * age (D i) + coords a b 0 * age (D i) ^ 2 / 2) := by
    have c0 : coords a b 0 = a ^ 2 := by simp [coords]
    rw [value_units, ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib, ← sub_eq_zero, ← Finset.sum_sub_distrib]
    trans (coords a b 1 + H) * ∑ i, (D i).n * (moment (D i).l (D i).r 1 H / size (D i).l (D i).r H - age (D i))
    · rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by rw [mean_square, c0]; simp only [TruncatedBestTilt.unit]; ring
    · rw [bal, mul_zero]
  rw [lik_fall hD hE ha, e, winFall, ← Finset.sum_neg_distrib]
  refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun i _ => ?_
  rw [← mul_neg]
  refine mul_lt_mul_of_pos_left (neg_lt_neg ?_) (rows i).2.2.2.1
  have := tangent (h i) (rows i).2.2.2.2 k0
  simp only [oneVal, toWin]; linarith

/-! ## Theorem 8 -/

lemma apart_of [Nonempty ι] (hD : Data D) (hE : Exact D) (ht : ¬∃ t : ℝ, Explains D t) : NoTime D := by
  obtain ⟨i⟩ := ‹Nonempty ι›
  exact .inl (by_contra fun h => ht (explains_of_not_apart hD ⟨i, hE i⟩ h))

lemma top_eq (hD : Data D) (hE : Exact D) : limitTop D = sSup {x : EReal | ∃ H : ℝ, AllCarry D H ∧ x = (tiltValue D H : ℝ)} := by
  have := hD.nonempty
  rw [limitTop, limits_are_tilts hD.legal hE]

omit [Fintype ι] in
lemma lev_normal : LevAllowed .normal D := fun h => by cases h

/-- **Theorem 8** of truncated.rst, `B = -∞`: if no law `exp (-H y)` can be one in every window (one window has no lower limit and one no upper limit), and no single time explains every row, there is a
highest point. -/
theorem normal_windows_open (hD : Data D) (hE : Exact D) (ht : ¬∃ t : ℝ, Explains D t) (hC : ¬∃ H, AllCarry D H) : limitTop D = ⊥ ∧ normal.HasBest D := by
  have := hD.nonempty
  have top : limitTop D = ⊥ := by
    rw [top_eq hD hE]; exact sSup_eq_bot.mpr fun x hx => by obtain ⟨H, hH, -⟩ := hx; exact absurd ⟨H, hH⟩ hC
  exact ⟨top, best_of_no_limit .normal lev_normal hD (apart_of hD hE ht) top⟩

/-- **Theorem 8** of truncated.rst, at any `H` at which `B` is reached, above 0, below 0 or 0. -/
theorem normal_windows_best_iff_at (hD : Data D) (hE : Exact D) (ht : ¬∃ t : ℝ, Explains D t) {H : ℝ} (h : AllCarry D H) (hB : limitTop D = (tiltValue D H : ℝ)) :
    normal.HasBest D ↔ ∑ i, (D i).n * age (D i) ^ 2 < ∑ i, (D i).n * meanOver H (fun y => y ^ 2) (D i).l (D i).r := by
  have := hD.nonempty
  have hN := apart_of hD hE ht
  have rows := row_facts hD.legal hE
  have best : ∀ H', AllCarry D H' → tiltValue D H' ≤ tiltValue D H := fun H' h' => by
    have : ((tiltValue D H' : ℝ) : EReal) ≤ limitTop D := by rw [top_eq hD hE]; exact le_sSup ⟨H', h', rfl⟩
    rw [hB] at this; exact EReal.coe_le_coe_iff.mp this
  constructor
  · intro hb
    obtain ⟨a, b, ha, k⟩ := (best_iff_limits .normal lev_normal hD hN).mp hb
    rw [hB] at k
    have k := EReal.coe_le_coe_iff.mp k
    have := below_plane hD.legal hE h best ha b
    by_contra hc
    have : a ^ 2 / 2 * (∑ i, (D i).n * meanOver H (fun y => y ^ 2) (D i).l (D i).r - ∑ i, (D i).n * age (D i) ^ 2) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.mpr (not_lt.mp hc))
    linarith!
  · intro hs
    rw [← sub_pos, ← Finset.sum_sub_distrib] at hs
    rcases lt_trichotomy H 0 with h0 | rfl | h0
    · have hr : ∀ i, (D i).r ≠ ⊤ := fun i c => lt_asymm h0 ((h i).2 c)
      have val := rise_tilt hD.legal hE (neg_pos.mpr h0) hr
      rw [neg_neg] at val
      refine best_beside_rise .normal lev_normal hD hN (neg_pos.mpr h0) (fun i c => absurd c (by simpa [mirror, LineRow.flip] using hr i)) (by rw [val, hB]) (hs.trans_eq (Finset.sum_congr rfl fun i _ => ?_))
      have l' : (mirror D i).l ≠ ⊥ := by simpa [mirror, LineRow.flip] using hr i
      have s : (mirror D i).seen = .at (-age (D i)) := by rw [mirror, LineRow.flip, (rows i).1]
      have m : meanOver (-H) (fun y => y ^ 2) (-(D i).r) (-(D i).l) = meanOver H (fun y => y ^ 2) (D i).l (D i).r := by
        rw [mean_square, mean_square, moment_flip, size_flip, neg_neg]; norm_num
      show _ = nearAdd (-H) 0 (fun y => y ^ 2) (mirror D i)
      rw [nearAdd, ite_eq_right l', s, meanSeen, show (mirror D i).l = -(D i).r from rfl, show (mirror D i).r = -(D i).l from rfl, show (mirror D i).n = (D i).n from rfl, m]
      ring
    · have hw : ∀ i, (D i).l ≠ ⊥ ∧ (D i).r ≠ ⊤ := fun i => ⟨fun c => lt_irrefl _ ((h i).1 c), fun c => lt_irrefl _ ((h i).2 c)⟩
      refine best_beside_flat_square .normal lev_normal hD hN hw (by rw [hB, flat_tilt hD.legal hE hw]) (hs.trans_eq (Finset.sum_congr rfl fun i _ => ?_))
      rw [(rows i).1, meanSeen]; ring
    · have hl : ∀ i, (D i).l ≠ ⊥ := fun i c => lt_asymm h0 ((h i).1 c)
      refine best_beside_fall .normal lev_normal hD hN h0 (fun i c => absurd c (hl i)) (by rw [hB, fall_tilt hD.legal hE h0 hl]) (hs.trans_eq (Finset.sum_congr rfl fun i _ => ?_))
      show _ = nearAdd H 0 (fun y => y ^ 2) (D i)
      rw [nearAdd, ite_eq_right (hl i), (rows i).1, meanSeen]; ring

/-- **Theorem 8** of truncated.rst. If no single time explains every row and some law `exp (-H y)` can be one in every window, `B` is the log-likelihood of one of them, and with its `H` there is a highest
point exactly if the sum of the squares of the failures is below that of the means of `y ^ 2` under that law cut to the windows. -/
theorem normal_windows_best_iff (hD : Data D) (hE : Exact D) (ht : ¬∃ t : ℝ, Explains D t) (hC : ∃ H, AllCarry D H) : ∃ H, AllCarry D H ∧ limitTop D = (tiltValue D H : ℝ) ∧
    (normal.HasBest D ↔ ∑ i, (D i).n * age (D i) ^ 2 < ∑ i, (D i).n * meanOver H (fun y => y ^ 2) (D i).l (D i).r) := by
  have := hD.nonempty
  obtain ⟨H, h, best⟩ := tilt_reached hD.legal hE ht hC
  have hB : limitTop D = (tiltValue D H : ℝ) := by
    rw [top_eq hD hE]
    refine le_antisymm (sSup_le ?_) (le_sSup ⟨H, h, rfl⟩)
    rintro x ⟨H', h', rfl⟩; exact EReal.coe_le_coe_iff.mpr (best H' h')
  exact ⟨H, h, hB, normal_windows_best_iff_at hD hE ht h hB⟩

end Surpyval.TruncatedBestWindows

#print axioms Surpyval.TruncatedBestWindows.normal_windows_one
#print axioms Surpyval.TruncatedBestWindows.normal_windows_open
#print axioms Surpyval.TruncatedBestWindows.normal_windows_best_iff_at
#print axioms Surpyval.TruncatedBestWindows.normal_windows_best_iff
