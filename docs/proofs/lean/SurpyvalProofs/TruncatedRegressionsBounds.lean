import SurpyvalProofs.TruncatedRegressionsNone
import SurpyvalProofs.TruncatedRegressionsNormalRows
import SurpyvalProofs.TruncatedRegressionsSmallest
import SurpyvalProofs.TruncatedRegressionsLogistic

/-!
# How much a row can add, and how it falls far out

Lemma 19 of `docs/proofs/truncated_regressions.rst` and the bounds for one row that the proof of its Theorem 7 takes, for any of the three laws (`Tame`): `small_tame`,
`logis_tame`, `norm_tame`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

/-- A peaked law whose log density rises no faster than `1 + |z|`. -/
structure Tame (F g ψ : ℝ → ℝ) : Prop extends Peaked F g ψ where
  grows : ∀ z, ψ z ≤ 1 + |z|

theorem small_tame : Tame smallF smallDens (fun z => 1 - exp z) := ⟨sev_peaked, fun z => by linarith [exp_pos z, abs_nonneg z]⟩

theorem logis_tame : Tame logisF (fun z => logisF z * (1 - logisF z)) (fun z => 1 - 2 * logisF z) :=
  ⟨logistic_peaked, fun z => by have : 0 < logisF z := by { unfold logisF; positivity }
                                linarith [abs_nonneg z]⟩

theorem norm_tame : Tame normF normDens (fun z => -z) := ⟨⟨normal_is_law, fun _ _ h => neg_lt_neg h, neg_zero⟩, fun z => by linarith [neg_le_abs z]⟩

variable {F g ψ : ℝ → ℝ} {μ b : ℝ}

/-! ## The density -/

lemma Peaked.anti (h : Peaked F g ψ) : AntitoneOn g (Ici 0) :=
  antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun z _ => (h.slope z).continuousAt.continuousWithinAt)
    (fun z _ => (h.slope z).differentiableAt.differentiableWithinAt) fun z hz => by
      rw [interior_Ici] at hz
      rw [(h.slope z).deriv]
      exact mul_nonpos_of_nonneg_of_nonpos (h.pos z).le (h.mode ▸ h.falls (mem_Ioi.1 hz).le)

lemma Peaked.le_top (h : Peaked F g ψ) (z : ℝ) : g z ≤ g 0 := by
  rcases le_total 0 z with hz | hz
  · exact h.anti (mem_Ici.2 le_rfl) hz hz
  · have := h.flip.anti (mem_Ici.2 le_rfl) (mem_Ici.2 (neg_nonneg.2 hz)) (neg_nonneg.2 hz)
    simpa using this

/-- The log of the density changes, from `u` to `v`, by no more than the slope at `u` times the way. -/
lemma density_after (h : LogConcaveLaw F g ψ) {u v : ℝ} (huv : u ≤ v) : g v ≤ g u * exp (ψ u * (v - u)) := by
  have d : ∀ z, HasDerivAt (fun z => log (g z)) (ψ z) z := fun z => ((h.slope z).log (h.pos z).ne').congr_deriv (mul_div_cancel_left₀ _ (h.pos z).ne')
  have := (convex_Icc u v).image_sub_le_mul_sub_of_deriv_le (fun z _ => (d z).continuousAt.continuousWithinAt) (fun z _ => (d z).differentiableAt.differentiableWithinAt)
    (C := ψ u) (fun z hz => by rw [interior_Icc] at hz; rw [(d z).deriv]; exact h.falls hz.1.le) u ⟨le_rfl, huv⟩ v ⟨huv, le_rfl⟩ huv
  have e : log (g v) ≤ log (g u) + ψ u * (v - u) := by linarith
  calc g v = exp (log (g v)) := (exp_log (h.pos v)).symm
    _ ≤ exp (log (g u) + ψ u * (v - u)) := exp_le_exp.2 e
    _ = _ := by rw [exp_add, exp_log (h.pos u)]

/-- The chance above `z`, from the density there. -/
lemma above_le (h : Peaked F g ψ) {z : ℝ} (hz : 1 ≤ z) : (1 - F z) * -ψ 1 ≤ g z := by
  have u2 : -ψ z * (1 - F z) ≤ g z := by have := (h.toLogConcaveLaw.flip.below (-z)).1; simpa using this
  have u3 : -ψ 1 ≤ -ψ z := neg_le_neg (h.falls hz)
  nlinarith [h.F_lt_one z]

lemma slope_one (h : Peaked F g ψ) : 0 < -ψ 1 := neg_pos.2 (h.mode ▸ h.strict zero_lt_one)

/-- The chance of a stretch of the law, from the least density on it. -/
lemma stretch_ge (h : LogConcaveLaw F g ψ) {u v m : ℝ} (huv : u < v) (hm : ∀ z ∈ Ioo u v, m ≤ g z) : m * (v - u) ≤ F v - F u := by
  obtain ⟨ξ, hξ, e⟩ := exists_hasDerivAt_eq_slope F g huv (fun z _ => (h.density z).continuousAt.continuousWithinAt) fun z _ => h.density z
  have e2 : F v - F u = g ξ * (v - u) := by rw [e]; field_simp [(sub_pos.2 huv).ne']
  rw [e2]; exact mul_le_mul_of_nonneg_right (hm ξ hξ) (sub_pos.2 huv).le

lemma stretch_le (h : Peaked F g ψ) {u v : ℝ} (huv : u < v) : F v - F u ≤ g 0 * (v - u) := by
  obtain ⟨ξ, -, e⟩ := exists_hasDerivAt_eq_slope F g huv (fun z _ => (h.density z).continuousAt.continuousWithinAt) fun z _ => h.density z
  have e2 : F v - F u = g ξ * (v - u) := by rw [e]; field_simp [(sub_pos.2 huv).ne']
  rw [e2]; exact mul_le_mul_of_nonneg_right (h.le_top ξ) (sub_pos.2 huv).le

lemma chanceIn_mono (h : LogConcaveLaw F g ψ) (hb : 0 < b) {A B l r : EReal} (hl : l ≤ A) (hr : B ≤ r) : chanceIn F μ b A B ≤ chanceIn F μ b l r := by
  have := failedBy_mono' (μ := μ) h hb hl; have := failedBy_mono' (μ := μ) h hb hr
  unfold chanceIn; linarith

/-! ## Lemma 19 -/

/-- **Lemma 19** of truncated_regressions.rst. An exact failure adds at most `C + log (1 + b) + log (1 + |z_s|)`, with a `C` that the row alone gives. (The page says so with the
weight in front.) -/
theorem exact_adds_at_most (h : Tame F g ψ) {row : LineRow} (hr : row.Legal) {s : ℝ} (hs : row.seen = .at s) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ μ b : ℝ, 0 < b → rowTerm F g row μ b ≤ C + log (1 + b) + log (1 + |μ + b * s|) := by
  obtain ⟨seen, l, r, n⟩ := row
  subst hs
  obtain ⟨-, hl, hsr⟩ := hr
  simp only at hl hsr
  -- a start of the window, or something later than it, at a finite age
  obtain ⟨a, ha1, ha2⟩ := EReal.lt_iff_exists_real_btwn.1 hl
  have hw : 0 < s - a := sub_pos.2 (EReal.coe_lt_coe_iff.1 ha2)
  refine ⟨1 + log (2 + (s - a)⁻¹), by have := log_nonneg (show (1 : ℝ) ≤ 2 + (s - a)⁻¹ by have := inv_pos.2 hw; linarith); linarith, fun μ b hb => ?_⟩
  set z := μ + b * s with hz
  have hq : 0 < 2 + |z| := by positivity
  -- the length of the stretch
  set τ := min (2 + |z|)⁻¹ (b * (s - a)) with hτ
  have τ0 : 0 < τ := lt_min (inv_pos.2 hq) (mul_pos hb hw)
  have τ1 : τ ≤ (2 + |z|)⁻¹ := min_le_left _ _
  have τ1' : τ ≤ 1 := τ1.trans (inv_le_one_of_one_le₀ (by linarith [abs_nonneg z]))
  have dens : ∀ w ∈ Ioo (z - τ) z, g z * exp (-1) ≤ g w := by
    intro w hw'
    have a1 := density_after h.toLogConcaveLaw hw'.2.le
    have a2 : ψ w ≤ 2 + |z| := by
      refine (h.grows w).trans ?_
      have : |w| ≤ |z| + 1 := by
        have : |w - z| ≤ 1 := abs_le.2 ⟨by linarith [hw'.1], by linarith [hw'.2]⟩
        linarith [abs_sub_abs_le_abs_sub w z]
      linarith
    have a3 : ψ w * (z - w) ≤ 1 := by
      have : (2 + |z|) * (z - w) ≤ 1 := by
        have : z - w ≤ (2 + |z|)⁻¹ := by linarith [hw'.1]
        calc (2 + |z|) * (z - w) ≤ (2 + |z|) * (2 + |z|)⁻¹ := mul_le_mul_of_nonneg_left this hq.le
          _ = 1 := mul_inv_cancel₀ hq.ne'
      exact (mul_le_mul_of_nonneg_right a2 (by linarith [hw'.2])).trans this
    calc g z * exp (-1) ≤ g w * exp (ψ w * (z - w)) * exp (-1) := mul_le_mul_of_nonneg_right a1 (exp_pos _).le
      _ = g w * exp (ψ w * (z - w) - 1) := by rw [mul_assoc, ← exp_add]; rfl
      _ ≤ g w * 1 := mul_le_mul_of_nonneg_left (exp_le_one_iff.2 (by linarith)) (h.pos w).le
      _ = g w := mul_one _
  have low : g z * exp (-1) * τ ≤ chanceIn F μ b l r := by
    have a1 := stretch_ge h.toLogConcaveLaw (sub_lt_self z τ0) dens
    rw [sub_sub_cancel] at a1
    refine a1.trans (le_trans ?_ (chanceIn_mono h.toLogConcaveLaw hb ha1.le hsr))
    have : F (μ + b * a) ≤ F (z - τ) := h.strictMono.monotone (by have := min_le_right (2 + |z|)⁻¹ (b * (s - a)); rw [← hτ] at this; rw [hz]; linarith)
    simp only [chanceIn, failedBy_coe, ← hz]; linarith
  have p : 0 < g z * exp (-1) * τ := by have := h.pos z; positivity
  show log (b * g z) - log (chanceIn F μ b l r) ≤ _
  have gz := h.pos z
  have step : log (b * g z) - log (chanceIn F μ b l r) ≤ 1 + log (b / τ) := by
    have := log_le_log p low
    have e : log (g z * exp (-1) * τ) = log (g z) - 1 + log τ := by
      rw [log_mul (by positivity) τ0.ne', log_mul gz.ne' (exp_pos _).ne', log_exp]; ring
    rw [log_mul hb.ne' gz.ne', log_div hb.ne' τ0.ne']; linarith
  refine step.trans ?_
  have : b / τ ≤ (2 + (s - a)⁻¹) * ((1 + b) * (1 + |z|)) := by
    rw [div_le_iff₀ τ0]
    have k0 := inv_pos.2 hw
    have az := abs_nonneg z
    rcases le_total (2 + |z|)⁻¹ (b * (s - a)) with c | c
    · rw [hτ, min_eq_left c, ← div_eq_mul_inv, le_div_iff₀ hq]
      have e1 : b * (2 + |z|) ≤ (1 + b) * (2 * (1 + |z|)) := by nlinarith [mul_nonneg hb.le az]
      have e2 : 0 ≤ (s - a)⁻¹ * ((1 + b) * (1 + |z|)) := by positivity
      nlinarith
    · rw [hτ, min_eq_right c]
      have e1 : (s - a)⁻¹ * ((1 + b) * (1 + |z|)) * (b * (s - a)) = b * ((1 + b) * (1 + |z|)) := by field_simp
      have e2 : 1 ≤ (1 + b) * (1 + |z|) := by nlinarith [mul_nonneg hb.le az]
      have e3 : 0 ≤ 2 * ((1 + b) * (1 + |z|)) * (b * (s - a)) := by positivity
      nlinarith [mul_le_mul_of_nonneg_left e2 hb.le]
  have l1 := log_le_log (div_pos hb τ0) this
  rw [log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity)] at l1
  linarith

/-! ## A row far out -/

/-- What is known of the row starts at the finite `s`. -/
def StartsAt (row : LineRow) (s : ℝ) : Prop :=
  match row.seen with
  | .at y => y = s
  | .within A _ => A = s

/-- ... ends at the finite `e`. -/
def EndsAt (row : LineRow) (e : ℝ) : Prop :=
  match row.seen with
  | .at y => y = e
  | .within _ B => B = e

/-- What a row that starts at `s` has above the line is no more than `(1 + b)` times the density at `s`, a constant aside, once `z_s ≥ 1`. -/
lemma above_part (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) {s : ℝ} (hs : StartsAt row s) (hb : 0 < b) (hz : 1 ≤ μ + b * s) :
    rowTerm F g row μ b ≤ log (1 + b) + log (1 + (-ψ 1)⁻¹) + log (g (μ + b * s)) - log (chanceIn F μ b row.l row.r) := by
  have m0 := slope_one h
  have gz := h.pos (μ + b * s)
  have k := inv_pos.2 m0
  have e : log (1 + b) + log (1 + (-ψ 1)⁻¹) + log (g (μ + b * s)) = log ((1 + b) * (1 + (-ψ 1)⁻¹) * g (μ + b * s)) := by
    rw [log_mul (by positivity) gz.ne', log_mul (by positivity) (by positivity)]
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    obtain rfl : y = s := hs
    show log (b * g (μ + b * y)) - _ ≤ _
    rw [e]
    refine sub_le_sub_right (log_le_log (mul_pos hb gz) (mul_le_mul_of_nonneg_right ?_ gz.le)) _
    nlinarith
  | within A B =>
    obtain rfl : A = s := hs
    obtain ⟨-, hl, hAB, hB⟩ := hr
    show log (chanceIn F μ b s B) - _ ≤ _
    rw [e]
    refine sub_le_sub_right (log_le_log (chanceIn_pos h.toLogConcaveLaw hb hAB) ?_) _
    have a1 : chanceIn F μ b s B ≤ 1 - F (μ + b * s) := by
      have := chanceIn_nonneg (μ := μ) h.toLogConcaveLaw hb (le_top (a := B))
      simp only [chanceIn, failedBy_top, failedBy_coe] at this ⊢; linarith
    have a2 : 1 - F (μ + b * s) ≤ (-ψ 1)⁻¹ * g (μ + b * s) := by
      rw [inv_mul_eq_div, le_div_iff₀ m0]; exact above_le h hz
    refine (a1.trans a2).trans (mul_le_mul_of_nonneg_right ?_ gz.le)
    nlinarith [mul_pos hb k]

/-- **In a window without a start** a row that starts at `s` falls as `z_s` grows. -/
lemma falls_from_open (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) (hl : row.l = ⊥) {s : ℝ} (hs : StartsAt row s) :
    ∃ C : ℝ, ∀ μ b : ℝ, 0 < b → 1 ≤ μ + b * s → rowTerm F g row μ b ≤ C + log (1 + b) - -ψ 1 * (μ + b * s) := by
  refine ⟨log (1 + (-ψ 1)⁻¹) + log (g 1) + -ψ 1 - log (F 1), fun μ b hb hz => ?_⟩
  have a1 := above_part h hr hs hb hz
  have sr : (s : EReal) ≤ row.r := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => obtain rfl : y = s := hs; exact hr.2.2
    | within A B => obtain rfl : A = s := hs; exact (hr.2.2.1.trans_le hr.2.2.2).le
  have a2 : F 1 ≤ chanceIn F μ b row.l row.r := by
    rw [hl]
    refine le_trans ?_ (chanceIn_mono h.toLogConcaveLaw hb le_rfl sr)
    simpa [chanceIn] using h.strictMono.monotone hz
  have a3 := log_le_log (h.F_pos 1) a2
  have a4 := density_after h.toLogConcaveLaw hz
  have a5 := log_le_log (h.pos _) a4
  rw [log_mul (h.pos 1).ne' (exp_pos _).ne', log_exp] at a5
  linarith

/-- **In any window**: a row that starts at `s`, with an age `c` of its window before `s`, falls as the way from `z_c ≥ 0` to `z_s` grows. -/
lemma falls_from_inside (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) {s c : ℝ} (hs : StartsAt row s) (hlc : row.l ≤ c) :
    ∃ C : ℝ, ∀ μ b : ℝ, 0 < b → 0 ≤ μ + b * c → μ + b * c + 1 ≤ μ + b * s → rowTerm F g row μ b ≤ C + log (1 + b) - -ψ 1 * (b * (s - c)) := by
  refine ⟨log (1 + (-ψ 1)⁻¹) + -ψ 1, fun μ b hb hc hz => ?_⟩
  have a1 := above_part (μ := μ) h hr hs hb (by linarith)
  have sr : (s : EReal) ≤ row.r := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => obtain rfl : y = s := hs; exact hr.2.2
    | within A B => obtain rfl : A = s := hs; exact (hr.2.2.1.trans_le hr.2.2.2).le
  set zc := μ + b * c with hzc
  have a2 : g (zc + 1) ≤ chanceIn F μ b row.l row.r := by
    refine le_trans ?_ (chanceIn_mono h.toLogConcaveLaw hb hlc sr)
    have := stretch_ge h.toLogConcaveLaw (lt_add_one zc) (m := g (zc + 1)) fun z hz => h.anti (mem_Ici.2 (hc.trans hz.1.le)) (mem_Ici.2 (by linarith)) hz.2.le
    have m := h.strictMono.monotone hz
    simp only [chanceIn, failedBy_coe, ← hzc]; linarith
  have a3 := log_le_log (h.pos _) a2
  have a4 := density_after h.toLogConcaveLaw hz
  have a5 := log_le_log (h.pos _) a4
  rw [log_mul (h.pos _).ne' (exp_pos _).ne', log_exp] at a5
  have a6 : ψ (zc + 1) * (μ + b * s - (zc + 1)) ≤ ψ 1 * (μ + b * s - (zc + 1)) := mul_le_mul_of_nonneg_right (h.falls (by linarith)) (by linarith)
  have e : ψ 1 * (μ + b * s - (zc + 1)) = ψ 1 * (b * (s - c)) - ψ 1 := by rw [hzc]; ring
  linarith

/-- **With a shape near 0**: an exact failure, or a range with two finite ends, has a chance of at most a multiple of `b`. -/
lemma falls_with_shape (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) {s e : ℝ} (hs : StartsAt row s) (he : EndsAt row e) :
    ∃ C : ℝ, ∀ μ b : ℝ, 0 < b → rowTerm F g row μ b ≤ C + log b - log (chanceIn F μ b row.l row.r) := by
  have g0 := h.pos 0
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    refine ⟨log (g 0), fun μ b hb => sub_le_sub_right ?_ _⟩
    rw [add_comm, ← log_mul hb.ne' g0.ne']
    exact log_le_log (mul_pos hb (h.pos _)) (mul_le_mul_of_nonneg_left (h.le_top _) hb.le)
  | within A B =>
    obtain rfl : A = s := hs
    obtain rfl : B = e := he
    have hse : s < e := EReal.coe_lt_coe_iff.1 hr.2.2.1
    refine ⟨log (g 0 * (e - s)), fun μ b hb => sub_le_sub_right ?_ _⟩
    have p := mul_pos g0 (sub_pos.2 hse)
    rw [add_comm, ← log_mul hb.ne' p.ne']
    refine log_le_log (chanceIn_pos h.toLogConcaveLaw hb hr.2.2.1) ?_
    have := stretch_le h (show μ + b * s < μ + b * e by have := mul_lt_mul_of_pos_left hse hb; linarith)
    simp only [chanceIn, failedBy_coe]; linarith

/-! ## The mirror image -/

/-- The row with its ages turned round. -/
noncomputable def turned (row : LineRow) : LineRow := ⟨match row.seen with | .at y => .at (-y) | .within A B => .within (-B) (-A), -row.r, -row.l, row.n⟩

lemma turned_term (F g : ℝ → ℝ) (row : LineRow) (μ b : ℝ) : rowTerm (fun z => 1 - F (-z)) (fun z => g (-z)) (turned row) (-μ) b = rowTerm F g row μ b := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    show log (b * g (-(-μ + b * -y))) - log (chanceIn _ (-μ) b (-r) (-l)) = log (b * g (μ + b * y)) - log (chanceIn F μ b l r)
    rw [chanceIn_flip]; ring_nf
  | within A B =>
    show log (chanceIn _ (-μ) b (-B) (-A)) - log (chanceIn _ (-μ) b (-r) (-l)) = log (chanceIn F μ b A B) - log (chanceIn F μ b l r)
    rw [chanceIn_flip, chanceIn_flip]

/-- An exact failure at the end of its window is turned into one at the start of its window, which is why `Legal` is not kept for it. -/
def TurnsWell (row : LineRow) : Prop := ∀ y, row.seen = .at y → (y : EReal) < row.r

lemma turned_legal {row : LineRow} (hr : row.Legal) (ht : TurnsWell row) : (turned row).Legal := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact ⟨hr.1, EReal.neg_lt_neg_iff.2 (ht y rfl), EReal.neg_le_neg_iff.2 hr.2.1.le⟩
  | within A B => exact ⟨hr.1, EReal.neg_le_neg_iff.2 hr.2.2.2, EReal.neg_lt_neg_iff.2 hr.2.2.1, EReal.neg_le_neg_iff.2 hr.2.1⟩

lemma turned_starts {row : LineRow} {e : ℝ} (he : EndsAt row e) : StartsAt (turned row) (-e) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact neg_inj.2 he
  | within A B => show -B = ((-e : ℝ) : EReal); rw [show B = (e : EReal) from he]; simp

/-- The mirror image of `falls_from_open`. -/
lemma falls_to_open (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) (hl : row.r = ⊤) {e : ℝ} (he : EndsAt row e) :
    ∃ C : ℝ, ∀ μ b : ℝ, 0 < b → μ + b * e ≤ -1 → rowTerm F g row μ b ≤ C + log (1 + b) - ψ (-1) * -(μ + b * e) := by
  obtain ⟨C, hC⟩ := falls_from_open h.flip (turned_legal hr fun y _ => by rw [hl]; exact EReal.coe_lt_top y) (by simp [turned, hl]) (turned_starts he)
  refine ⟨C, fun μ b hb hz => ?_⟩
  have := hC (-μ) b hb (by linarith)
  rw [turned_term] at this
  simp only [neg_neg] at this
  convert this using 2; ring

/-- The mirror image of `falls_from_inside`. -/
lemma falls_to_inside (h : Peaked F g ψ) {row : LineRow} (hr : row.Legal) (ht : TurnsWell row) {e c : ℝ} (he : EndsAt row e) (hcr : (c : EReal) ≤ row.r) :
    ∃ C : ℝ, ∀ μ b : ℝ, 0 < b → μ + b * c ≤ 0 → μ + b * e + 1 ≤ μ + b * c → rowTerm F g row μ b ≤ C + log (1 + b) - ψ (-1) * (b * (c - e)) := by
  obtain ⟨C, hC⟩ := falls_from_inside h.flip (turned_legal hr ht) (turned_starts he) (c := -c) (by simpa [turned] using EReal.neg_le_neg_iff.2 hcr)
  refine ⟨C, fun μ b hb h1 h2 => ?_⟩
  have := hC (-μ) b hb (by linarith) (by linarith)
  rw [turned_term] at this
  simp only [neg_neg] at this
  convert this using 2; ring

#print axioms exact_adds_at_most
#print axioms falls_to_inside

end Surpyval.TruncatedRegressions
