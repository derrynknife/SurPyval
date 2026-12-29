import SurpyvalProofs.TruncatedBestNear

/-!
# Members beside the flat law: Theorem 6 (b) and (c)

`docs/proofs/truncated.rst`, Theorem 6 (b) and (c). With `b` held and `a` small the log-likelihood is `A + a D_0 (b)`, but for less than
`a`; and with every window finite and `b = 0` it is `A + a² |h''(0)| / 2` times a sum, but for less than `a²`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedBestFlat

open TruncatedDefinitions TruncatedRates TruncatedTouch TruncatedLimits TruncatedLimitsRight TruncatedLimitsWhole TruncatedLimitsReached TruncatedLimitsCeiling TruncatedFour
  TruncatedBestNear

/-! ## A chance to any order -/

/-- Beside `b` the density is `f b + k s ^ m`, but for less than `s ^ m`. -/
def Curves (L : Law) (b k : ℝ) (m : ℕ) : Prop := Tendsto (fun s => (L.f (b + s) - L.f b) / s ^ m) (𝓝[≠] 0) (𝓝 k)

section
variable {L : Law} {b k : ℝ} {m : ℕ}

/-- From the slope of the log density. -/
lemma Curves.one {ψ : ℝ → ℝ} (h : ∀ z, HasDerivAt L.f (L.f z * ψ z) z) (b : ℝ) : Curves L b (L.f b * ψ b) 1 := by
  have d : HasDerivAt (fun s => L.f (b + s)) (L.f b * ψ b) 0 := by
    have := HasDerivAt.comp_const_add b 0 (by rw [add_zero]; exact h b)
    exact this
  refine (hasDerivAt_iff_tendsto_slope.mp d).congr fun s => ?_
  simp only [slope_def_field, add_zero, sub_zero, pow_one]

/-- At the top of the density, where the slope of its log is 0 and falls at the rate `-c`. -/
lemma Curves.two {ψ : ℝ → ℝ} (h : ∀ z, HasDerivAt L.f (L.f z * ψ z) z) (h0 : ψ 0 = 0) {c : ℝ} (h2 : HasDerivAt ψ (-c) 0) : Curves L 0 (-(L.f 0 * c) / 2) 2 := by
  have s1 : Tendsto (fun s => L.f s * ψ s / s ^ 1) (𝓝[≠] 0) (𝓝 (L.f 0 * -c)) := by
    have := (hasDerivAt_iff_tendsto_slope.mp h2)
    refine (((L.cont.tendsto 0).mono_left nhdsWithin_le_nhds).mul this).congr fun s => ?_
    simp only [slope_def_field, h0, sub_zero, pow_one]; ring
  have := power_step (G := fun s => L.f s - L.f 0) (g := fun s => L.f s * ψ s) (m := 1) (fun s => (h s).sub_const _) (by simp) s1
  unfold Curves
  simp only [zero_add]
  refine this.trans_eq ?_
  norm_num

lemma small_mul (y : ℝ) (hy : y ≠ 0) : Tendsto (fun a : ℝ => a * y) (𝓝[>] 0) (𝓝[≠] 0) := small_times hy

/-- The density at an age. -/
lemma Curves.dens (h : Curves L b k m) (hm : m ≠ 0) (y : ℝ) : Tendsto (fun a => (L.f (a * y + b) - L.f b) / a ^ m) (𝓝[>] 0) (𝓝 (k * y ^ m)) := by
  rcases eq_or_ne y 0 with rfl | hy
  · simp [hm]
  · refine (((Tendsto.comp h (small_mul y hy))).mul_const (y ^ m)).congr' (ev_pos.mono fun a ha => ?_)
    simp only [Function.comp, mul_pow]
    rw [add_comm b]; have := pow_ne_zero m hy; field_simp

/-- The chance to have failed by an age. -/
lemma Curves.upTo (h : Curves L b k m) (y : ℝ) : Tendsto (fun a => (L.F (a * y + b) - L.F b - L.f b * (a * y)) / a ^ (m + 1)) (𝓝[>] 0) (𝓝 (k / (m + 1) * y ^ (m + 1))) := by
  have := power_step (G := fun s => L.F (b + s) - L.F b - L.f b * s) (g := fun s => L.f (b + s) - L.f b) (m := m) (k := k) (fun s => by
    have d := ((L.deriv (b + s)).comp s ((hasDerivAt_id s).const_add b))
    refine ((d.sub_const _).sub ((hasDerivAt_id s).const_mul (L.f b))).congr_deriv (by simp)) (by simp) h
  rcases eq_or_ne y 0 with rfl | hy
  · simp
  · refine ((this.comp (small_mul y hy)).mul_const (y ^ (m + 1))).congr' (ev_pos.mono fun a ha => ?_)
    simp only [Function.comp, mul_pow]
    rw [add_comm b]; have := pow_ne_zero (m + 1) hy; field_simp

/-- The mean of `y ^ m` over a stretch. -/
lemma mean_pow {p q : ℝ} (h : p < q) (m : ℕ) : meanOver 0 (fun y => y ^ m) p q = (q ^ (m + 1) - p ^ (m + 1)) / (m + 1) / (q - p) := by
  have e : cut p q = Ioc p q := by ext y; simp [cut]
  simp only [meanOver, e, zero_mul, neg_zero, exp_zero, mul_one]
  rw [← intervalIntegral.integral_of_le h.le, ← intervalIntegral.integral_of_le h.le, integral_pow, intervalIntegral.integral_const, smul_eq_mul, mul_one]

/-- What a row in a window with two finite ends moves by, over `a ^ m`. -/
noncomputable def finiteMove (m : ℕ) (row : LineRow) : ℝ := row.n * (meanSeen 0 (fun y => y ^ m) row.seen - meanOver 0 (fun y => y ^ m) row.l row.r)

/-- **A row in a window with two finite ends.** -/
lemma finite_step (h : Curves L b k m) (hm : m ≠ 0) {row : LineRow} (hF : Fair row) (hl : row.l ≠ ⊥) (hr : row.r ≠ ⊤) :
    Tendsto (fun a => (L.add a b row - flatAdd row) / a ^ m) (𝓝[>] 0) (𝓝 (k / L.f b * finiteMove m row)) := by
  obtain ⟨seen, l, r, n⟩ := row
  have hw := hF.window
  have h1 := hF.first
  have h2 := hF.last
  obtain ⟨l, rfl⟩ : ∃ l' : ℝ, l = l' := ⟨l.toReal, (EReal.coe_toReal (hw.trans_le le_top).ne hl).symm⟩
  obtain ⟨r, rfl⟩ : ∃ r' : ℝ, r = r' := ⟨r.toReal, (EReal.coe_toReal hr ((EReal.bot_lt_coe l).trans hw).ne').symm⟩
  have f0 := L.pos b
  have sm : Tendsto (fun a : ℝ => a ^ m) (𝓝[>] 0) (𝓝 0) := by simpa [hm] using small_id.pow m
  have ev : ∀ᶠ a in 𝓝[>] (0 : ℝ), 0 < a ^ m := ev_pos.mono fun a ha => pow_pos ha m
  have step : ∀ p q : ℝ, p < q → Tendsto (fun a => (log (L.chance a b p q / a) - log (L.f b * (q - p))) / a ^ m) (𝓝[>] 0) (𝓝 (k / L.f b * meanOver 0 (fun y => y ^ m) p q)) := fun p q hpq => by
    have pq : 0 < q - p := sub_pos.mpr hpq
    have := log_step (x := fun a => L.chance a b p q / a) (mul_pos f0 pq) ev sm (((h.upTo q).sub (h.upTo p)).congr' (ev_pos.mono fun a ha => by
      simp only [Law.chance, Law.upTo_coe]; field_simp; ring))
    refine this.trans_eq ?_
    rw [mean_pow hpq]; congr 1; field_simp
  have fl : ¬((l : EReal) = ⊥ ∨ (r : EReal) = ⊤) := by simp
  have w := step l r (EReal.coe_lt_coe_iff.mp hw)
  have rl : 0 < r - l := sub_pos.mpr (EReal.coe_lt_coe_iff.mp hw)
  cases seen with
  | «at» y =>
    have s := log_step (x := fun a => L.f (a * y + b)) f0 ev sm (h.dens hm y)
    refine (((s.sub w).const_mul n).congr' (ev_pos.mono fun a ha => ?_)).trans_eq ?_
    · rw [log_div (L.chance_pos ha _ hw).ne' ha.ne', log_mul f0.ne' rl.ne']
      simp only [Law.add, Law.seen, Law.dens, flatAdd, ite_eq_right fl, flatLen, EReal.toReal_coe, log_one]
      rw [log_mul ha.ne' (L.pos _).ne']; ring
    · congr 1; simp only [finiteMove, meanSeen]; field_simp
  | within p q =>
    have hp : (l : EReal) ≤ p := h1
    have hq : q ≤ (r : EReal) := h2
    have hpq : p < q := hF.range _ _ rfl
    obtain ⟨p, rfl⟩ : ∃ p' : ℝ, p = p' := ⟨p.toReal, (EReal.coe_toReal (hpq.trans_le le_top).ne ((EReal.bot_lt_coe l).trans_le hp).ne').symm⟩
    obtain ⟨q, rfl⟩ : ∃ q' : ℝ, q = q' := ⟨q.toReal, (EReal.coe_toReal (hq.trans_lt (EReal.coe_lt_top r)).ne ((EReal.bot_lt_coe p).trans hpq).ne').symm⟩
    have pq : 0 < q - p := sub_pos.mpr (EReal.coe_lt_coe_iff.mp hpq)
    refine ((((step p q (EReal.coe_lt_coe_iff.mp hpq)).sub w).const_mul n).congr' (ev_pos.mono fun a ha => ?_)).trans_eq ?_
    · rw [log_div (L.chance_pos ha _ hw).ne' ha.ne', log_div (L.chance_pos ha _ hpq).ne' ha.ne', log_mul f0.ne' rl.ne', log_mul f0.ne' pq.ne']
      simp only [Law.add, Law.seen, flatAdd, ite_eq_right fl, flatLen, EReal.toReal_coe]; ring
    · congr 1; simp only [finiteMove, meanSeen]; ring
end

/-! ## Units whose windows have an open end -/

section
variable {L : Law} {b : ℝ}

lemma logF_step (y : ℝ) : Tendsto (fun a => (log (L.F (a * y + b)) - log (L.F b)) / a) (𝓝[>] 0) (𝓝 (rev L b * y)) := by
  have d : HasDerivAt (fun a => log (L.F (a * y + b))) (rev L b * y) 0 := by
    have h1 : HasDerivAt (fun a : ℝ => a * y + b) y 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const y).add_const b
    have h2 := hasDeriv_logF (L := L) (0 * y + b)
    have := h2.comp (0 : ℝ) h1
    rwa [zero_mul, zero_add] at this
  have s := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))
  exact s.congr fun a => by simp only [slope_def_field, zero_mul, zero_add, sub_zero]

lemma logS_step (y : ℝ) : Tendsto (fun a => (log (1 - L.F (a * y + b)) - log (1 - L.F b)) / a) (𝓝[>] 0) (𝓝 (-(haz L b * y))) := by
  have d : HasDerivAt (fun a => log (1 - L.F (a * y + b))) (-(haz L b * y)) 0 := by
    have h1 : HasDerivAt (fun a : ℝ => a * y + b) y 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const y).add_const b
    have h2 := (((L.deriv (0 * y + b)).comp (0 : ℝ) h1).const_sub 1).log (sub_pos.mpr (L.F_lt_one _)).ne'
    refine h2.congr_deriv ?_
    simp only [Function.comp, zero_mul, zero_add, haz]; ring
  have s := (hasDerivAt_iff_tendsto_slope.mp d).mono_left (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))
  exact s.congr fun a => by simp only [slope_def_field, zero_mul, zero_add, sub_zero]

open Classical in
/-- **What a row adds to `D_0 (b)`** of Theorem 6 (b), `ψ` the slope of the log density. The limits of a window count as 0 where it has none (`toReal`). -/
noncomputable def flatMove (L : Law) (ψ : ℝ → ℝ) (b : ℝ) (row : LineRow) : ℝ :=
  if row.l = ⊥ ∨ row.r = ⊤ then
    (if row.starts = ⊥ then L.f b / L.F b * (row.n * (row.stops.toReal - row.r.toReal)) else -(L.f b / (1 - L.F b) * (row.n * (row.starts.toReal - row.l.toReal))))
  else ψ b * finiteMove 1 row

/-- **`D_0 (b)`.** -/
noncomputable def flatSum {ι : Type*} [Fintype ι] (L : Law) (ψ : ℝ → ℝ) (b : ℝ) (D : ι → LineRow) : ℝ := ∑ i, flatMove L ψ b (D i)

lemma flat_step {ψ : ℝ → ℝ} (h : ∀ z, HasDerivAt L.f (L.f z * ψ z) z) {row : LineRow} (hF : Fair row)
    (hA : ∀ p q : ℝ, row.starts = p → row.stops = q → row.l ≠ ⊥ ∧ row.r ≠ ⊤) (hS : row.Says) :
    Tendsto (fun a => (L.add a b row - (flatAdd row + openAdd L b row)) / a) (𝓝[>] 0) (𝓝 (flatMove L ψ b row)) := by
  by_cases ho : row.l = ⊥ ∨ row.r = ⊤
  · obtain ⟨seen, l, r, n⟩ := row
    have hw := hF.window
    have h1 := hF.first
    have h2 := hF.last
    -- no failure at a known time, and only one finite end
    cases seen with
    | «at» y => exact absurd ho (not_or.mpr (hA y y rfl rfl))
    | within p q =>
      have hp : l ≤ p := h1
      have hq : q ≤ r := h2
      have hpq : p < q := hF.range _ _ rfl
      have ho' : l = ⊥ ∨ r = ⊤ := ho
      have hA' : ∀ x y : ℝ, p = x → q = y → l ≠ ⊥ ∧ r ≠ ⊤ := fun x y => hA x y
      by_cases hb : p = ⊥
      · subst hb
        obtain rfl : l = ⊥ := le_bot_iff.mp hp
        have hqr : q < r := by
          rcases hS with e | e
          · exact absurd e (lt_irrefl _)
          · exact e
        obtain ⟨q, rfl⟩ : ∃ q' : ℝ, q = q' := ⟨q.toReal, (EReal.coe_toReal (hqr.trans_le le_top).ne hpq.ne').symm⟩
        induction r with
        | bot => exact absurd hqr not_lt_bot
        | top =>
          refine (((logF_step (L := L) (b := b) q).const_mul n).congr' (ev_pos.mono fun a ha => ?_)).trans_eq ?_
          · simp [Law.add, Law.seen, Law.chance, flatAdd, openAdd, LineRow.starts, LineRow.stops]; ring
          · congr 1; simp [flatMove, LineRow.starts, LineRow.stops, rev]; ring
        | coe r =>
          refine ((((logF_step (L := L) (b := b) q).sub (logF_step (L := L) (b := b) r)).const_mul n).congr' (ev_pos.mono fun a ha => ?_)).trans_eq ?_
          · simp [Law.add, Law.seen, Law.chance, flatAdd, openAdd, LineRow.starts, LineRow.stops]; ring
          · congr 1; simp [flatMove, LineRow.starts, LineRow.stops, rev]; ring
      · obtain ⟨p, rfl⟩ : ∃ p' : ℝ, p = p' := ⟨p.toReal, (EReal.coe_toReal (hpq.trans_le le_top).ne hb).symm⟩
        obtain rfl : q = ⊤ := by
          by_contra hq'
          obtain ⟨q, rfl⟩ : ∃ q' : ℝ, q = q' := ⟨q.toReal, (EReal.coe_toReal hq' (bot_le.trans_lt hpq).ne').symm⟩
          exact absurd ho' (not_or.mpr (hA' p q rfl rfl))
        obtain rfl : r = ⊤ := top_le_iff.mp hq
        induction l with
        | top => exact absurd hp (by simp)
        | bot =>
          refine (((logS_step (L := L) (b := b) p).const_mul n).congr' (ev_pos.mono fun a ha => ?_)).trans_eq ?_
          · simp [Law.add, Law.seen, Law.chance, flatAdd, openAdd, LineRow.starts, LineRow.stops]; ring
          · congr 1; simp [flatMove, LineRow.starts, haz]; ring
        | coe l =>
          refine ((((logS_step (L := L) (b := b) p).sub (logS_step (L := L) (b := b) l)).const_mul n).congr' (ev_pos.mono fun a ha => ?_)).trans_eq ?_
          · simp [Law.add, Law.seen, Law.chance, flatAdd, openAdd, LineRow.starts, LineRow.stops]; ring
          · congr 1; simp [flatMove, LineRow.starts, haz]; ring
  · obtain ⟨hl, hr⟩ := not_or.mp ho
    have e : openAdd L b row = 0 := by simp [openAdd, hl]
    refine ((finite_step (Curves.one h b) one_ne_zero hF hl hr).congr fun a => by rw [e, add_zero, pow_one]).trans_eq ?_
    rw [flatMove, ite_eq_right ho, mul_div_cancel_left₀ _ (L.pos b).ne']
end

/-! ## Theorem 6 (b) -/

section
variable {ι : Type*} [Fintype ι] {D : ι → LineRow} {L : Law}

/-- The value of the flat law whose chance on the lower side is `F b`. -/
lemma open_sum (b : ℝ) : ∑ i, openAdd L b (D i) = foundWeight D * log (L.F b) + runWeight D * log (1 - L.F b) := by
  simp only [openAdd, Finset.sum_add_distrib, ← Finset.sum_mul, foundWeight, runWeight]

/-- **What the page asks of `b`**: the share of the units without a window that were found failed, or any number if there are none of the kind. -/
def Splits (L : Law) (D : ι → LineRow) (b : ℝ) : Prop :=
  (0 < foundWeight D ∧ 0 < runWeight D ∧ L.F b = foundWeight D / (foundWeight D + runWeight D)) ∨ (foundWeight D = 0 ∧ runWeight D = 0)

lemma open_split {b : ℝ} (h : Splits L D b) : ∑ i, openAdd L b (D i) = split (foundWeight D) (runWeight D) := by
  rw [open_sum]
  rcases h with ⟨h1, h2, h3⟩ | ⟨h1, h2⟩
  · have : 1 - L.F b = runWeight D / (foundWeight D + runWeight D) := by rw [h3]; field_simp; ring
    rw [this, h3]; rfl
  · simp [h1, h2, split]

/-- **The log-likelihood is `A + a D_0 (b)`, but for less than `a`.** -/
lemma flat_lik_step {ψ : ℝ → ℝ} (h : ∀ z, HasDerivAt L.f (L.f z * ψ z) z) (hD : Data D) (hA : FlatAllowed D) {b : ℝ} (hb : Splits L D b) :
    Tendsto (fun a => (L.lik D a b - flatValue D) / a) (𝓝[>] 0) (𝓝 (flatSum L ψ b D)) := by
  refine (tendsto_finsetSum Finset.univ fun i _ => flat_step (b := b) h (hD.legal i).fair (hA i) (hD.speaks i)).congr fun a => ?_
  rw [Law.lik, flatValue, ← open_split hb, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, Finset.sum_div]

/-- The slope of the log density, the `h'` of the page. -/
noncomputable def slope : Family → ℝ → ℝ
  | .normal => fun z => -z
  | .logistic => fun z => 1 - 2 * logistic.F z
  | .smallest => fun z => 1 - exp z
  | .largest => fun z => exp (-z) - 1

lemma slope_spec : ∀ (F : Family) (z : ℝ), HasDerivAt F.law.f (F.law.f z * slope F z) z
  | .normal, z => normal_shape.slope z
  | .logistic, z => by
    have := logistic_shape.slope z
    refine this.congr_deriv ?_
    simp only [Family.law, slope, logistic, one_div]
  | .smallest, z => smallest_shape.slope z
  | .largest, z => by
    have h : HasDerivAt largest.f _ z := (((hasDerivAt_neg z).exp).mul (((hasDerivAt_neg z).exp).neg.exp))
    refine h.congr_deriv ?_
    simp only [Family.law, slope, largest, Pi.neg_apply]; ring

/-- **Theorem 6 (b)** of truncated.rst. If the highest limit is that of the flat law, and `D_0 (b) > 0` for some `b` that gives the units without a window their shares,
or for any `b` if there are none, there is a highest point. -/
theorem best_beside_flat (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) (hA : FlatAllowed D) (hB : limitTop D = (flatValue D : ℝ)) {b : ℝ}
    (hb : Splits F.law D b) (h : 0 < flatSum F.law (slope F) b D) : F.law.HasBest D := by
  obtain ⟨a, h1, h2⟩ := (((flat_lik_step (slope_spec F) hD hA hb).eventually (lt_mem_nhds h)).and ev_pos).exists
  have := (div_pos_iff_of_pos_right h2).mp h1
  exact (best_iff_limits F hF hD hN).mpr ⟨a, b, h2, by rw [hB]; exact EReal.coe_le_coe_iff.mpr (by linarith)⟩

/-! ## Theorem 6 (c) -/

/-- How fast the slope of the log density falls at the top: `-h''(0)`. -/
noncomputable def bend : Family → ℝ
  | .normal => 1
  | .logistic => 1 / 2
  | .smallest => 1
  | .largest => 1

lemma bend_spec : ∀ F : Family, 0 < bend F ∧ slope F 0 = 0 ∧ HasDerivAt (slope F) (-bend F) 0
  | .normal => ⟨one_pos, by simp [slope], hasDerivAt_neg 0⟩
  | .logistic => ⟨by norm_num [bend], by simp only [slope, logistic]; norm_num, by
      have := ((logistic.deriv 0).const_mul 2).const_sub 1
      refine this.congr_deriv ?_
      simp only [logistic, bend]; norm_num⟩
  | .smallest => ⟨one_pos, by simp [slope], by
      have := (Real.hasDerivAt_exp 0).const_sub 1
      refine this.congr_deriv ?_; simp [bend]⟩
  | .largest => ⟨one_pos, by simp [slope], by
      have := ((hasDerivAt_neg (0 : ℝ)).exp).sub_const 1
      refine this.congr_deriv ?_; simp [bend]⟩

/-- **Theorem 6 (c)** of truncated.rst. If every window has two finite limits, the highest limit is that of the flat law, and the mean squares over the windows are the
greater in the sum, there is a highest point. -/
theorem best_beside_flat_square (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) (hw : ∀ i, (D i).l ≠ ⊥ ∧ (D i).r ≠ ⊤) (hB : limitTop D = (flatValue D : ℝ))
    (h : 0 < ∑ i, (D i).n * (meanOver 0 (fun y => y ^ 2) (D i).l (D i).r - meanSeen 0 (fun y => y ^ 2) (D i).seen)) : F.law.HasBest D := by
  obtain ⟨c0, s0, s2⟩ := bend_spec F
  have f0 := F.law.pos 0
  have hc := Curves.two (slope_spec F) s0 s2
  have lim := tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) => finite_step hc two_ne_zero (hD.legal i).fair (hw i).1 (hw i).2
  have e0 : flatValue D = ∑ i, flatAdd (D i) := by
    have e1 : foundWeight D = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun k => (hw i).1 k.1
    have e2 : runWeight D = 0 := Finset.sum_eq_zero fun i _ => ite_eq_right fun k => (hw i).1 k.1
    simp [flatValue, e1, e2, split]
  have pos : 0 < ∑ i, -(F.law.f 0 * bend F) / 2 / F.law.f 0 * finiteMove 2 (D i) := by
    rw [← Finset.mul_sum]
    have e : ∑ i, finiteMove 2 (D i) = -∑ i, (D i).n * (meanOver 0 (fun y => y ^ 2) (D i).l (D i).r - meanSeen 0 (fun y => y ^ 2) (D i).seen) := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by unfold finiteMove; ring
    rw [e, show -(F.law.f 0 * bend F) / 2 / F.law.f 0 = -(bend F / 2) by field_simp, neg_mul_neg]
    positivity
  obtain ⟨a, h1, h2⟩ := ((lim.eventually (lt_mem_nhds pos)).and ev_pos).exists
  have h3 : 0 < (F.law.lik D a 0 - flatValue D) / a ^ 2 := by
    rw [Law.lik, e0, ← Finset.sum_sub_distrib, Finset.sum_div]; exact h1
  have := (div_pos_iff_of_pos_right (pow_pos h2 2)).mp h3
  exact (best_iff_limits F hF hD hN).mpr ⟨a, 0, h2, by rw [hB]; exact EReal.coe_le_coe_iff.mpr (by linarith)⟩
end

end Surpyval.TruncatedBestFlat

#print axioms Surpyval.TruncatedBestFlat.best_beside_flat
#print axioms Surpyval.TruncatedBestFlat.best_beside_flat_square
