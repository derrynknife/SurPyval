import SurpyvalProofs.GammaDirectScale

/-!
# When there is a best Gamma

Theorem 2 (i) of `docs/proofs/gamma_beta_gompertz.rst` for the Gamma, one half: rows of every kind without truncation, one of them at least an exact failure or a range with two ends. If no
age explains every row, the log-likelihood goes to minus infinity on every way out of the range of the parameters (`gamma_ways_out`), and there is a best answer (`gamma_has_best`).

The unknowns are `κ = log k` and `θ = log m`, `m = k / r`; the ways out of the plane of `(κ, θ)` are those of the open quadrant of `(k, r)`. Here the proof has bounds in the place of the page's
sequences: a row that does not hold the mean `m` has a chance of at most `e^{-P}` at its nearest end.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-- The row does not allow every age: a unit still running was seen at an age above 0. (Every other legal row says something.) -/
def Row.Says (row : Row) : Prop := ∀ x, row.seen = .running x → 0 < x

/-- A row of the page: legal, nothing truncated, and it says something. -/
def Row.Plain (row : Row) : Prop := row.Legal ∧ row.Whole ∧ row.Says

/-- An exact failure, or a range with two ends inside the ages. -/
def Row.TwoEnded (row : Row) : Prop := (∃ x, row.seen = .failedAt x) ∨ ∃ a b, row.seen = .failedBetween a b ∧ 0 < a

end Surpyval

namespace Surpyval.GammaBetaGompertzExists

open GammaDirectLaw GammaDirectDigamma GammaDirectScale

/-- The log-likelihood in `κ = log k` and `θ = log m`. -/
noncomputable def scaledLik (rows : List Row) (p : ℝ × ℝ) : ℝ := gammaLogLik rows (exp p.1) (exp (p.1 - p.2))

/-! ## The integral above `q` -/

/-- `∫ e^{-P} dw` over `w > q`. -/
noncomputable def above (k q : ℝ) : ℝ := ∫ w in Ioi q, core k w

lemma above_pos {k q : ℝ} (hk : 0 < k) : 0 < above k q := by
  unfold above
  rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (core_pos k t).le) (integrable_core hk).integrableOn]
  have : Function.support (core k) ∩ Ioi q = Ioi q := inter_eq_right.2 fun t _ => (core_pos k t).ne'
  rw [this]; simp

lemma above_add_below {k q : ℝ} (hk : 0 < k) : (∫ w in Iic q, core k w) + above k q = bigN k := by
  rw [← integral_core hk]
  have i := integrable_core hk
  have := integral_add_compl (s := Iic q) measurableSet_Iic i
  rwa [compl_Iic] at this

lemma below_pos {k q : ℝ} (hk : 0 < k) : 0 < ∫ w in Iic q, core k w := by
  rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (core_pos k t).le) (integrable_core hk).integrableOn]
  have : Function.support (core k) ∩ Iic q = Iic q := inter_eq_right.2 fun t _ => (core_pos k t).ne'
  rw [this]; simp

lemma above_sub {k p q : ℝ} (hk : 0 < k) (hpq : p ≤ q) : above k p - above k q = ∫ w in Ioc p q, core k w := by
  have i := integrable_core hk
  unfold above
  rw [← Ioc_union_Ioi_eq_Ioi hpq, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn]; ring

lemma continuousAt_above {k q : ℝ} (hk : 0 < k) : ContinuousAt (fun p : ℝ × ℝ => above p.1 p.2) (k, q) := by
  have e : (fun p : ℝ × ℝ => above p.1 p.2) = fun p => ∫ v in Ioi 0, core p.1 (v + p.2) := by funext p; exact shift_Ioi _ _
  rw [e]
  refine continuousAt_of_dominated (bound := fun v => exp (2 * k * (|q| + 2)) * exp (-(k / 2 * v))) ?_ ?_ ?_ ?_
  · exact Eventually.of_forall fun p => ((continuous_core p.1).comp (by fun_prop)).aestronglyMeasurable
  · have n1 : ∀ᶠ p : ℝ × ℝ in 𝓝 (k, q), k / 2 < p.1 := continuous_fst.continuousAt.eventually (lt_mem_nhds (by simp only; linarith))
    have n2 : ∀ᶠ p : ℝ × ℝ in 𝓝 (k, q), p.1 < 2 * k := continuous_fst.continuousAt.eventually (gt_mem_nhds (by simp only; linarith))
    have n3 : ∀ᶠ p : ℝ × ℝ in 𝓝 (k, q), |p.2| < |q| + 1 := (continuous_abs.comp continuous_snd).continuousAt.eventually (gt_mem_nhds (by simp))
    filter_upwards [n1, n2, n3] with p h1 h2 h3
    refine (ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun v hv => ?_)
    have hv : 0 < v := hv
    rw [norm_of_nonneg (core_pos _ _).le]; unfold core; rw [← exp_add]
    refine exp_le_exp.2 ?_
    have a := phi_ge_abs (v + p.2)
    have b : v - |p.2| ≤ |v + p.2| := by have := abs_sub_abs_le_abs_sub v (-p.2); rw [abs_neg, abs_of_pos hv, sub_neg_eq_add] at this; exact this
    have hp : 0 < p.1 := by linarith
    have c : p.1 * (v - |q| - 2) ≤ p.1 * phi (v + p.2) := mul_le_mul_of_nonneg_left (by linarith) hp.le
    have d : k / 2 * v ≤ p.1 * v := by gcongr
    have f : p.1 * (|q| + 2) ≤ 2 * k * (|q| + 2) := by gcongr
    nlinarith
  · have := (integrable_pow_exp 0 (by linarith : 0 < k / 2)).const_mul (exp (2 * k * (|q| + 2)))
    simpa using this
  · refine Eventually.of_forall fun v => ?_
    have := continuous_phi
    have : Continuous fun p : ℝ × ℝ => core p.1 (v + p.2) := by unfold core; fun_prop
    exact this.continuousAt

/-! ## The rows -/

/-- Where a row's age is from the mean, on the log scale: 0 if the row holds the mean. -/
noncomputable def off (row : Row) (θ : ℝ) : ℝ :=
  match row.seen with
  | .failedAt x => log x - θ
  | .running x => max (log x - θ) 0
  | .failedBy x => min (log x - θ) 0
  | .failedBetween a b => if a = 0 then min (log b - θ) 0 else max (log a - θ) 0 + min (log b - θ) 0

/-- `gammaSurv` at `(κ, θ)`. -/
lemma surv_at {c : ℝ} (hc : 0 < c) (κ θ : ℝ) : gammaSurv (exp κ) (exp (κ - θ)) c = above (exp κ) (log c - θ) / bigN (exp κ) := by
  have e : c * exp (κ - θ) / exp κ = exp (log c - θ) := by rw [exp_sub, exp_sub, exp_log hc]; have := exp_pos κ; field_simp
  rw [gammaSurv_scaled (exp_pos _) (exp_pos _) hc, e, log_exp]; rfl

lemma upper_le {k q : ℝ} (hk : 0 < k) : above k q / bigN k ≤ exp (-(k * phi (max q 0))) := by
  have hN := bigN_pos hk
  rw [div_le_iff₀ hN]
  rcases le_total 0 q with h | h
  · rw [max_eq_left h]; exact upper_tail hk h
  · rw [max_eq_right h, phi_zero]; simp only [mul_zero, neg_zero, exp_zero, one_mul]
    linarith [above_add_below (q := q) hk, below_pos (q := q) hk]

lemma lower_le {k q : ℝ} (hk : 0 < k) : 1 - above k q / bigN k ≤ exp (-(k * phi (min q 0))) := by
  have hN := bigN_pos hk
  have e : 1 - above k q / bigN k = (∫ w in Iic q, core k w) / bigN k := by rw [← above_add_below (q := q) hk]; have : 0 < (∫ w in Iic q, core k w) + above k q := by rw [above_add_below hk]; exact hN
                                                                            field_simp; ring
  rw [e, div_le_iff₀ hN]
  rcases le_total q 0 with h | h
  · rw [min_eq_left h]; exact lower_tail hk h
  · rw [min_eq_right h, phi_zero]; simp only [mul_zero, neg_zero, exp_zero, one_mul]
    linarith [above_add_below (q := q) hk, above_pos (q := q) hk]

/-- The chance of what is known is above 0. -/
lemma seen_pos {row : Row} (h : row.Plain) (p : ℝ × ℝ) : 0 < lawSeen (gammaDens (exp p.1) (exp (p.1 - p.2))) (gammaSurv (exp p.1) (exp (p.1 - p.2))) row := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h
  have hk := exp_pos p.1
  have hr := exp_pos (p.1 - p.2)
  have key : ∀ a b, 0 ≤ a → a < b → 0 < gammaSurv (exp p.1) (exp (p.1 - p.2)) a - gammaSurv (exp p.1) (exp (p.1 - p.2)) b := by
    intro a b ha hab
    have i := (integrable_gammaDens hk hr).mono_set (Ioi_subset_Ioi ha)
    have e : gammaSurv (exp p.1) (exp (p.1 - p.2)) a - gammaSurv (exp p.1) (exp (p.1 - p.2)) b = ∫ x in Ioc a b, gammaDens (exp p.1) (exp (p.1 - p.2)) x := by
      unfold gammaSurv
      rw [← Ioc_union_Ioi_eq_Ioi hab.le] at i ⊢
      rw [setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi (i.mono_set subset_union_left) (i.mono_set subset_union_right)]; ring
    rw [e, setIntegral_pos_iff_support_of_nonneg_ae]
    · have : Function.support (gammaDens (exp p.1) (exp (p.1 - p.2))) ∩ Ioc a b = Ioc a b := inter_eq_right.2 fun t ht => (gammaDens_pos hk hr (ha.trans_lt ht.1)).ne'
      rw [this]; simpa using hab
    · exact (ae_restrict_iff' measurableSet_Ioc).2 (Eventually.of_forall fun t ht => (gammaDens_pos hk hr (ha.trans_lt ht.1)).le)
    · exact i.mono_set (Ioc_subset_Ioi_self)
  cases seen with
  | failedAt x => exact gammaDens_pos hk hr hl.1
  | running x => exact gammaSurv_pos hk hr hl.1
  | failedBy x => exact key 0 x le_rfl hl.1
  | failedBetween a b => exact key a b hl.1 hl.2.1

/-- The log of what is known of the row, at `(κ, θ)`. -/
noncomputable def logSeen (row : Row) (κ θ : ℝ) : ℝ := log (lawSeen (gammaDens (exp κ) (exp (κ - θ))) (gammaSurv (exp κ) (exp (κ - θ))) row)

lemma logSeen_failed {x l n : ℝ} {r : WithTop ℝ} (hx : 0 < x) (κ θ : ℝ) :
    logSeen ⟨.failedAt x, l, r, n⟩ κ θ = -log (bigN (exp κ)) - exp κ * phi (log x - θ) - log x := by
  have hk := exp_pos κ
  have hr := exp_pos (κ - θ)
  have e : x * exp (κ - θ) / exp κ = exp (log x - θ) := by rw [exp_sub, exp_sub, exp_log hx]; field_simp
  have g := gammaDens_scaled hk hr hx
  have l1 : log (gammaDens (exp κ) (exp (κ - θ)) x * x) = log (core (exp κ) (log x - θ) / bigN (exp κ)) := by rw [g, e, log_exp]
  rw [log_mul (gammaDens_pos hk hr hx).ne' hx.ne', log_div (core_pos _ _).ne' (bigN_pos hk).ne', core, log_exp] at l1
  show log (gammaDens (exp κ) (exp (κ - θ)) x) = _
  linarith

/-- A row that is not an exact failure adds at most `-P` at its nearest end. -/
lemma logSeen_range {row : Row} (h : row.Plain) (hx : ∀ x, row.seen ≠ .failedAt x) (κ θ : ℝ) : logSeen row κ θ ≤ -(exp κ * phi (off row θ)) := by
  have hp := seen_pos h (κ, θ)
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h
  have hk := exp_pos κ
  have hr := exp_pos (κ - θ)
  have s0 := gammaSurv_zero hk hr
  have goal : ∀ c, c ≤ exp (-(exp κ * phi (off ⟨seen, 0, ⊤, n⟩ θ))) → 0 < c → log c ≤ -(exp κ * phi (off ⟨seen, 0, ⊤, n⟩ θ)) := fun c h1 h2 => by
    rw [← log_exp (-(exp κ * phi (off ⟨seen, 0, ⊤, n⟩ θ)))]; exact log_le_log h2 h1
  refine goal _ ?_ hp
  have low : ∀ b, 0 < b → gammaSurv (exp κ) (exp (κ - θ)) 0 - gammaSurv (exp κ) (exp (κ - θ)) b ≤ exp (-(exp κ * phi (min (log b - θ) 0))) := fun b hb => by
    rw [s0, surv_at hb]; exact lower_le hk
  have up : ∀ a, 0 < a → gammaSurv (exp κ) (exp (κ - θ)) a ≤ exp (-(exp κ * phi (max (log a - θ) 0))) := fun a ha => by
    rw [surv_at ha]; exact upper_le hk
  cases seen with
  | failedAt x => exact absurd rfl (hx x)
  | running x => exact up x (hs x rfl)
  | failedBy x => exact low x hl.1
  | failedBetween a b =>
    obtain ⟨h1, h2, -⟩ := hl
    have h1 : 0 ≤ a := h1
    show gammaSurv (exp κ) (exp (κ - θ)) a - gammaSurv (exp κ) (exp (κ - θ)) b ≤ _
    by_cases ha : a = 0
    · subst ha; simp only [off, ite_true]; exact low b h2
    · have ha0 : 0 < a := lt_of_le_of_ne h1 (Ne.symm ha)
      have hb0 : 0 < b := ha0.trans h2
      have hlog : log a < log b := log_lt_log ha0 h2
      simp only [off, ite_eq_right ha]
      have pb := gammaSurv_pos hk hr hb0.le
      have pa : gammaSurv (exp κ) (exp (κ - θ)) a ≤ 1 := (up a ha0).trans (exp_le_one_iff.2 (by have := phi_nonneg (max (log a - θ) 0); nlinarith))
      rcases le_total 0 (log a - θ) with h | h
      · rw [min_eq_right (by linarith : 0 ≤ log b - θ), add_zero]; linarith [up a ha0]
      · rw [max_eq_right h, zero_add]; have := low b hb0; rw [s0] at this; linarith

/-- A range with two ends inside the ages adds at most `-log N` and a number that hangs on the ends alone. -/
lemma logSeen_width {a b l n : ℝ} {r : WithTop ℝ} (ha : 0 < a) (hab : a < b) (κ θ : ℝ) :
    logSeen ⟨.failedBetween a b, l, r, n⟩ κ θ ≤ log (log b - log a) - log (bigN (exp κ)) := by
  have hk := exp_pos κ
  have hN := bigN_pos hk
  have hlog : log a < log b := log_lt_log ha hab
  have e : lawSeen (gammaDens (exp κ) (exp (κ - θ))) (gammaSurv (exp κ) (exp (κ - θ))) ⟨.failedBetween a b, l, r, n⟩ = (∫ w in Ioc (log a - θ) (log b - θ), core (exp κ) w) / bigN (exp κ) := by
    show gammaSurv (exp κ) (exp (κ - θ)) a - gammaSurv (exp κ) (exp (κ - θ)) b = _
    rw [surv_at ha, surv_at (ha.trans hab), ← above_sub hk (by linarith)]; ring
  have i := (integrable_core hk).integrableOn (s := Ioc (log a - θ) (log b - θ))
  have pos : 0 < ∫ w in Ioc (log a - θ) (log b - θ), core (exp κ) w := by
    rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (core_pos _ t).le) i]
    have : Function.support (core (exp κ)) ∩ Ioc (log a - θ) (log b - θ) = Ioc (log a - θ) (log b - θ) := inter_eq_right.2 fun t _ => (core_pos _ t).ne'
    rw [this]; simpa using hlog
  have le : (∫ w in Ioc (log a - θ) (log b - θ), core (exp κ) w) ≤ log b - log a := by
    have := setIntegral_mono_on i (integrableOn_const (C := (1 : ℝ)) (by simp)) measurableSet_Ioc fun w _ => core_le_one hk w
    refine this.trans (le_of_eq ?_)
    simp [hlog.le]
  unfold logSeen; rw [e, log_div pos.ne' hN.ne']
  linarith [log_le_log pos le]

/-- What a row adds at most: for shapes from 1 on, up to 1, and up to 1 if it is an exact failure or has two ends. -/
lemma logSeen_le {row : Row} (h : row.Plain) : ∃ C, ∀ κ θ, (0 ≤ κ → logSeen row κ θ ≤ C + κ - exp κ * phi (off row θ)) ∧
    (κ ≤ 0 → logSeen row κ θ ≤ C - exp κ * phi (off row θ) / 2) ∧ (κ ≤ 0 → row.TwoEnded → logSeen row κ θ ≤ C + κ / 4 - exp κ * phi (off row θ) / 2) := by
  have large : ∀ κ : ℝ, 0 ≤ κ → -log (bigN (exp κ)) ≤ κ := fun κ hκ => by have := logN_large (one_le_exp_iff.2 hκ); rw [log_exp] at this; linarith
  have small : ∀ κ : ℝ, κ ≤ 0 → -log (bigN (exp κ)) ≤ κ / 2 := fun κ hκ => by have := logN_small (exp_pos κ) (exp_le_one_iff.2 hκ); rw [log_exp] at this; linarith
  have nn : ∀ κ θ, 0 ≤ exp κ * phi (off row θ) := fun κ θ => mul_nonneg (exp_pos κ).le (phi_nonneg _)
  by_cases hx : ∃ x, row.seen = .failedAt x
  · obtain ⟨x, hx⟩ := hx
    obtain ⟨seen, l, r, n⟩ := row
    simp only at hx; subst hx
    obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩ := h
    have hx0 : 0 < x := hl.1
    refine ⟨-log x, fun κ θ => ?_⟩
    have n1 := nn κ θ
    rw [logSeen_failed hx0]
    simp only [off] at n1 ⊢
    exact ⟨fun hκ => by linarith [large κ hκ], fun hκ => by linarith [small κ hκ], fun hκ _ => by linarith [small κ hκ]⟩
  · push Not at hx
    by_cases ht : ∃ a b, row.seen = .failedBetween a b ∧ 0 < a
    · obtain ⟨a, b, e, ha⟩ := ht
      obtain ⟨seen, l, r, n⟩ := row
      simp only at e; subst e
      have hab : a < b := h.1.2.2.2.1
      refine ⟨max (log (log b - log a)) 0, fun κ θ => ?_⟩
      have r1 := logSeen_range h hx κ θ
      have r2 := logSeen_width (l := l) (n := n) (r := r) ha hab κ θ
      have m1 := le_max_left (log (log b - log a)) 0
      have m2 := le_max_right (log (log b - log a)) 0
      have n1 := nn κ θ
      exact ⟨fun hκ => by linarith, fun hκ => by linarith, fun hκ _ => by linarith [small κ hκ]⟩
    · refine ⟨0, fun κ θ => ?_⟩
      have r1 := logSeen_range h hx κ θ
      have n1 := nn κ θ
      refine ⟨fun hκ => by linarith, fun hκ => by linarith, fun _ h2 => ?_⟩
      rcases h2 with ⟨x, e⟩ | h2
      · exact absurd e (hx x)
      · exact absurd h2 ht

/-! ## How far the rows are from one mean -/

/-- `∑ n φ` at the nearest ends. -/
noncomputable def offSum (rows : List Row) (θ : ℝ) : ℝ := (rows.map fun row => row.n * phi (off row θ)).sum

lemma continuous_off (row : Row) : Continuous (off row) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => unfold off; fun_prop
  | running x => unfold off; fun_prop
  | failedBy x => unfold off; fun_prop
  | failedBetween a b => unfold off; by_cases ha : a = 0
                         · simp only [ha, ite_true]; fun_prop
                         · simp only [ite_eq_right ha]; fun_prop

lemma continuous_offSum (rows : List Row) : Continuous (offSum rows) := by
  unfold offSum
  induction rows with
  | nil => simpa using continuous_const
  | cons row rest ih => simp only [List.map_cons, List.sum_cons]
                        exact (continuous_const.mul (continuous_phi.comp (continuous_off row))).add ih

/-- A row that is not off holds the mean. -/
lemma off_explains {row : Row} (h : row.Plain) {θ : ℝ} (h0 : off row θ = 0) : row.ExplainedBy (exp θ) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hl.1
    have e : x = exp θ := by simp only [off] at h0; rw [← exp_log hx]; congr 1; linarith
    exact ⟨e.le, fun _ => e.ge⟩
  | running x =>
    intro hx
    have hx : 0 < x := hx
    have : log x - θ ≤ 0 := max_eq_right_iff.1 h0
    rw [← exp_log hx]; exact exp_le_exp.2 (by linarith)
  | failedBy x =>
    intro _
    have hx : 0 < x := hl.1
    have : 0 ≤ log x - θ := min_eq_right_iff.1 h0
    show exp θ ≤ x
    rw [← exp_log hx]; exact exp_le_exp.2 (by linarith)
  | failedBetween a b =>
    obtain ⟨h1, h2, -⟩ := hl
    have h1 : 0 ≤ a := h1
    have hb : 0 < b := h1.trans_lt h2
    by_cases ha : a = 0
    · subst ha
      simp only [off, ite_true] at h0
      have : 0 ≤ log b - θ := min_eq_right_iff.1 h0
      exact ⟨fun h => absurd h (lt_irrefl _), fun _ => by rw [← exp_log hb]; exact exp_le_exp.2 (by linarith)⟩
    · have ha0 : 0 < a := lt_of_le_of_ne h1 (Ne.symm ha)
      have hlog : log a < log b := log_lt_log ha0 h2
      simp only [off, ite_eq_right ha] at h0
      have k1 : log a - θ ≤ 0 := by
        by_contra hc; push Not at hc
        rw [max_eq_left hc.le, min_eq_right (by linarith)] at h0; linarith
      rw [max_eq_right k1, zero_add] at h0
      have k2 : 0 ≤ log b - θ := min_eq_right_iff.1 h0
      exact ⟨fun _ => by rw [← exp_log ha0]; exact exp_le_exp.2 (by linarith), fun _ => by rw [← exp_log hb]; exact exp_le_exp.2 (by linarith)⟩

lemma term_nonneg {row : Row} (h : row.Plain) (θ : ℝ) : 0 ≤ row.n * phi (off row θ) := mul_nonneg h.1.1.le (phi_nonneg _)

variable {rows : List Row}

lemma term_le_offSum (h : ∀ row ∈ rows, row.Plain) {row : Row} (hr : row ∈ rows) (θ : ℝ) : row.n * phi (off row θ) ≤ offSum rows θ :=
  List.single_le_sum (l := rows.map fun row => row.n * phi (off row θ)) (fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact term_nonneg (h row hr) θ) _ (List.mem_map_of_mem hr)

lemma offSum_pos (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) (θ : ℝ) : 0 < offSum rows θ := by
  unfold OneAgeExplains at hno; push Not at hno
  obtain ⟨row, hr, hn⟩ := hno (exp θ) (exp_pos θ)
  have : off row θ ≠ 0 := fun h0 => hn (off_explains (h row hr) h0)
  exact (mul_pos (h row hr).1.1 (phi_pos this)).trans_le (term_le_offSum h hr θ)

/-- Some row ends: the sum grows as the mean goes to infinity. -/
lemma grows_right (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) : ∃ c > 0, ∃ C, ∀ θ, c * θ - C ≤ offSum rows θ := by
  have : ∃ row ∈ rows, ∀ x, row.seen ≠ .running x := by
    by_contra hc; push Not at hc
    refine hno ?_
    have : ∃ t : ℝ, 0 < t ∧ ∀ row ∈ rows, row.age ≤ t := by
      clear hno h hc
      induction rows with
      | nil => exact ⟨1, one_pos, by simp⟩
      | cons row rest ih =>
        obtain ⟨t, ht, a⟩ := ih
        refine ⟨max t row.age, lt_max_of_lt_left ht, fun q hq => ?_⟩
        rcases List.mem_cons.1 hq with rfl | hq
        · exact le_max_right _ _
        · exact (a q hq).trans (le_max_left _ _)
    obtain ⟨t, ht, a⟩ := this
    refine ⟨t, ht, fun row hr => ?_⟩
    obtain ⟨x, hx⟩ := hc row hr
    have := a row hr
    unfold Row.age at this; unfold Row.ExplainedBy; rw [hx] at this ⊢; exact fun _ => this
  obtain ⟨row, hr, hx⟩ := this
  have hn := (h row hr).1.1
  have key : ∃ b, ∀ θ, off row θ ≤ b - θ := by
    have hp := h row hr
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := hp
    cases seen with
    | failedAt x => exact ⟨log x, fun θ => le_rfl⟩
    | running x => exact absurd rfl (hx x)
    | failedBy x => exact ⟨log x, fun θ => min_le_left _ _⟩
    | failedBetween a b =>
      obtain ⟨h1, h2, -⟩ := hl
      have h1 : 0 ≤ a := h1
      by_cases ha : a = 0
      · exact ⟨log b, fun θ => by simp only [off, ite_eq_left ha]; exact min_le_left _ _⟩
      · have hlog : log a < log b := log_lt_log (lt_of_le_of_ne h1 (Ne.symm ha)) h2
        refine ⟨log b, fun θ => ?_⟩
        simp only [off, ite_eq_right ha]
        rcases le_total 0 (log a - θ) with q | q
        · rw [max_eq_left q, min_eq_right (by linarith)]; linarith
        · rw [max_eq_right q, zero_add]; exact min_le_left _ _
  obtain ⟨b, hb⟩ := key
  refine ⟨row.n, hn, row.n * (b + 1), fun θ => le_trans ?_ (term_le_offSum h hr θ)⟩
  have a := phi_ge_abs (off row θ)
  have a2 := neg_abs_le (off row θ)
  have := mul_le_mul_of_nonneg_left (by linarith [hb θ] : θ - (b + 1) ≤ phi (off row θ)) hn.le
  linarith

/-- Some row begins: the sum grows as the mean goes to 0. -/
lemma grows_left (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) : ∃ c > 0, ∃ C, ∀ θ, -(c * θ) - C ≤ offSum rows θ := by
  have : ∃ row ∈ rows, ∃ a, ∀ θ, a - θ ≤ off row θ := by
    by_contra hc; push Not at hc
    refine hno ?_
    have : ∃ t : ℝ, 0 < t ∧ ∀ row ∈ rows, 0 < row.age → t ≤ row.age := by
      clear hno h hc
      induction rows with
      | nil => exact ⟨1, one_pos, by simp⟩
      | cons row rest ih =>
        obtain ⟨t, ht, a⟩ := ih
        by_cases hp : 0 < row.age
        · refine ⟨min t row.age, lt_min ht hp, fun q hq hq0 => ?_⟩
          rcases List.mem_cons.1 hq with rfl | hq
          · exact min_le_right _ _
          · exact (min_le_left _ _).trans (a q hq hq0)
        · refine ⟨t, ht, fun q hq hq0 => ?_⟩
          rcases List.mem_cons.1 hq with rfl | hq
          · exact absurd hq0 hp
          · exact a q hq hq0
    obtain ⟨t, ht, a⟩ := this
    refine ⟨t, ht, fun row hr => ?_⟩
    have a := a row hr
    have c := hc row hr
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h _ hr
    cases seen with
    | failedAt x => obtain ⟨θ, q⟩ := c (log x); exact absurd q (lt_irrefl _)
    | running x => obtain ⟨θ, q⟩ := c (log x); exact absurd q (not_lt.2 (le_max_left _ _))
    | failedBy x => exact fun _ => a hl.1
    | failedBetween a' b =>
      obtain ⟨h1, h2, -⟩ := hl
      have h1 : 0 ≤ a' := h1
      by_cases ha : a' = 0
      · subst ha; exact ⟨fun h => absurd h (lt_irrefl _), fun _ => a h2⟩
      · have hlog : log a' < log b := log_lt_log (lt_of_le_of_ne h1 (Ne.symm ha)) h2
        obtain ⟨θ, q⟩ := c (log a')
        refine absurd q (not_lt.2 ?_)
        simp only [off, ite_eq_right ha]
        rcases le_total 0 (log b - θ) with q | q
        · rw [min_eq_right q, add_zero]; exact le_max_left _ _
        · rw [max_eq_right (by linarith), min_eq_left q]; linarith
  obtain ⟨row, hr, b, hb⟩ := this
  have hn := (h row hr).1.1
  refine ⟨row.n, hn, row.n * (1 - b), fun θ => le_trans ?_ (term_le_offSum h hr θ)⟩
  have a := phi_ge_abs (off row θ)
  have a2 := le_abs_self (off row θ)
  have := mul_le_mul_of_nonneg_left (by linarith [hb θ] : -θ - (1 - b) ≤ phi (off row θ)) hn.le
  linarith

/-- Where no age explains every row, the sum is at least some share of `1 + |θ|`. -/
lemma offSum_ge (h : ∀ row ∈ rows, row.Plain) (hno : ¬OneAgeExplains rows) : ∃ δ > 0, ∀ θ, δ * (1 + |θ|) ≤ offSum rows θ := by
  obtain ⟨c1, hc1, C1, g1⟩ := grows_right h hno
  obtain ⟨c2, hc2, C2, g2⟩ := grows_left h hno
  set c := min c1 c2 with hc
  have hc0 : 0 < c := lt_min hc1 hc2
  set C := max (max C1 C2) 0 with hC
  have hC0 : 0 ≤ C := le_max_right _ _
  have grow : ∀ θ, c * |θ| - C ≤ offSum rows θ := fun θ => by
    have e1 : C1 ≤ C := (le_max_left _ _).trans (le_max_left _ _)
    have e2 : C2 ≤ C := (le_max_right _ _).trans (le_max_left _ _)
    rcases le_total 0 θ with q | q
    · rw [abs_of_nonneg q]; have := mul_le_mul_of_nonneg_right (min_le_left c1 c2) q; linarith [g1 θ]
    · rw [abs_of_nonpos q]; have := mul_le_mul_of_nonneg_right (min_le_right c1 c2) (neg_nonneg.2 q); linarith [g2 θ]
  -- far out the growth is enough; within, the least value
  set R := (2 * C + c) / c with hR
  have hR0 : 0 ≤ R := by positivity
  obtain ⟨θ0, -, hmin⟩ := (isCompact_Icc (a := -R) (b := R)).exists_isMinOn ⟨0, by constructor <;> linarith⟩ (continuous_offSum rows).continuousOn
  have p0 := offSum_pos h hno θ0
  refine ⟨min (c / 2) (offSum rows θ0 / (1 + R)), lt_min (by linarith) (by positivity), fun θ => ?_⟩
  have hθ := abs_nonneg θ
  by_cases q : |θ| ≤ R
  · have a := hmin (abs_le.1 q)
    have b : min (c / 2) (offSum rows θ0 / (1 + R)) * (1 + |θ|) ≤ offSum rows θ0 / (1 + R) * (1 + R) := mul_le_mul (min_le_right _ _) (by linarith) (by linarith) (by positivity)
    have d : offSum rows θ0 / (1 + R) * (1 + R) = offSum rows θ0 := by field_simp
    exact (b.trans d.le).trans a
  · push Not at q
    have b := mul_le_mul_of_nonneg_right (min_le_left (c / 2) (offSum rows θ0 / (1 + R))) (by linarith : 0 ≤ 1 + |θ|)
    have d : 2 * C + c ≤ c * |θ| := by rw [hR, div_lt_iff₀ hc0] at q; linarith
    linarith [grow θ]

/-! ## The ways out -/

lemma scaledLik_eq (h : ∀ row ∈ rows, row.Plain) (p : ℝ × ℝ) : scaledLik rows p = (rows.map fun row => row.n * logSeen row p.1 p.2).sum := by
  unfold scaledLik
  rw [gammaLogLik_whole (fun row hr => (h row hr).2.1) (exp_pos _) (exp_pos _)]; rfl

/-- What all rows add, at most: `lo` for shapes up to 1, `hi` for shapes from 1 on. -/
lemma lik_le (h : ∀ row ∈ rows, row.Plain) (htwo : ∃ row ∈ rows, row.TwoEnded) : ∃ C W w, 0 < W ∧ 0 < w ∧ ∀ κ θ,
    (0 ≤ κ → scaledLik rows (κ, θ) ≤ C + W * κ - exp κ * offSum rows θ) ∧ (κ ≤ 0 → scaledLik rows (κ, θ) ≤ C + w * κ - exp κ * offSum rows θ / 2) := by
  have weak : ∀ rows : List Row, (∀ row ∈ rows, row.Plain) → ∃ C W, 0 ≤ W ∧ ∀ κ θ, (0 ≤ κ → (rows.map fun row => row.n * logSeen row κ θ).sum ≤ C + W * κ - exp κ * offSum rows θ) ∧
      (κ ≤ 0 → (rows.map fun row => row.n * logSeen row κ θ).sum ≤ C - exp κ * offSum rows θ / 2) := by
    intro rows
    induction rows with
    | nil => intro _; exact ⟨0, 0, le_rfl, fun κ θ => by simp [offSum]⟩
    | cons row rest ih =>
      intro h
      obtain ⟨C, W, hW, g⟩ := ih fun q hq => h q (by simp [hq])
      have hr := h row (by simp)
      obtain ⟨c, hc⟩ := logSeen_le hr
      have hn := hr.1.1
      refine ⟨C + row.n * c, W + row.n, by positivity, fun κ θ => ?_⟩
      obtain ⟨g1, g2⟩ := g κ θ
      obtain ⟨c1, c2, -⟩ := hc κ θ
      unfold offSum at g1 g2 ⊢
      simp only [List.map_cons, List.sum_cons]
      exact ⟨fun hκ => by have := mul_le_mul_of_nonneg_left (c1 hκ) hn.le; have := g1 hκ; linarith, fun hκ => by have := mul_le_mul_of_nonneg_left (c2 hκ) hn.le; have := g2 hκ; linarith⟩
  obtain ⟨row, hr, ht⟩ := htwo
  obtain ⟨as, bs, rfl⟩ := List.append_of_mem hr
  obtain ⟨C1, W1, hW1, g1⟩ := weak as fun q hq => h q (by simp [hq])
  obtain ⟨C2, W2, hW2, g2⟩ := weak bs fun q hq => h q (by simp [hq])
  have hp := h row hr
  obtain ⟨c, hc⟩ := logSeen_le hp
  have hn := hp.1.1
  refine ⟨C1 + C2 + row.n * c, W1 + W2 + row.n, row.n / 4, by positivity, by positivity, fun κ θ => ?_⟩
  rw [scaledLik_eq h]
  obtain ⟨a1, a2⟩ := g1 κ θ
  obtain ⟨b1, b2⟩ := g2 κ θ
  obtain ⟨c1, -, c3⟩ := hc κ θ
  unfold offSum at a1 a2 b1 b2 ⊢
  simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons]
  exact ⟨fun hκ => by have := mul_le_mul_of_nonneg_left (c1 hκ) hn.le; have := a1 hκ; have := b1 hκ; linarith,
    fun hκ => by have := mul_le_mul_of_nonneg_left (c3 hκ ht) hn.le; have := a2 hκ; have := b2 hκ; linarith⟩

/-- **Theorem 2 (i)** of gamma_beta_gompertz.rst for the Gamma, the ways out. Rows of every kind, one of them an exact failure or a range with two ends, and no age explains every row. Then the log-likelihood goes to minus infinity
wherever `(log k, log m)` leaves every bounded set. -/
theorem gamma_ways_out (h : ∀ row ∈ rows, row.Plain) (htwo : ∃ row ∈ rows, row.TwoEnded) (hno : ¬OneAgeExplains rows) :
    Tendsto (scaledLik rows) (cocompact (ℝ × ℝ)) atBot := by
  obtain ⟨C, W, w, hW, hw, g⟩ := lik_le h htwo
  obtain ⟨δ, hδ, d⟩ := offSum_ge h hno
  refine tendsto_atBot.2 fun B => ?_
  -- for shapes from 1 on
  set a := W + 1 with ha
  set K1 := a * log (a / δ) with hK1
  have big : ∀ κ, a * κ - δ * exp κ ≤ K1 := fun κ => by
    have ha0 : 0 < a := by linarith
    have e := add_one_le_exp (κ - log (a / δ))
    rw [exp_sub, exp_log (div_pos ha0 hδ)] at e
    have : a * (κ - log (a / δ) + 1) ≤ δ * exp κ := by
      have := mul_le_mul_of_nonneg_left e ha0.le
      have q : a * (exp κ / (a / δ)) = δ * exp κ := by field_simp
      linarith
    rw [hK1]; linarith
  set M1 := |C| + |K1| + |B| with hM1
  have hM : 0 ≤ M1 := by positivity
  have c1 := le_abs_self C
  have c2 := le_abs_self K1
  have c3 := neg_abs_le B
  -- for shapes up to 1
  set L := M1 / w with hL
  have hL0 : 0 ≤ L := by positivity
  set R := max (max M1 (M1 / δ)) (max L (2 * M1 / (δ * exp (-L)))) with hR
  have far : ∀ᶠ p : ℝ × ℝ in cocompact (ℝ × ℝ), R < ‖p‖ := (tendsto_norm_cocompact_atTop (E := ℝ × ℝ)).eventually (eventually_gt_atTop R)
  filter_upwards [far] with p hp
  obtain ⟨κ, θ⟩ := p
  rw [Prod.norm_def] at hp
  simp only [norm_eq_abs] at hp
  have hd := d θ
  have hθ := abs_nonneg θ
  have he := exp_pos κ
  have r1 : M1 ≤ R := (le_max_left _ _).trans (le_max_left _ _)
  have r2 : M1 / δ ≤ R := (le_max_right _ _).trans (le_max_left _ _)
  have r3 : L ≤ R := (le_max_left _ _).trans (le_max_right _ _)
  have r4 : 2 * M1 / (δ * exp (-L)) ≤ R := (le_max_right _ _).trans (le_max_right _ _)
  rcases le_total 0 κ with hκ | hκ
  · have g1 := (g κ θ).1 hκ
    have e1 : 1 ≤ exp κ := one_le_exp_iff.2 hκ
    have m1 := mul_le_mul_of_nonneg_left hd he.le
    have m2 : δ * |θ| ≤ exp κ * (δ * |θ|) := le_mul_of_one_le_left (by positivity) e1
    have b := big κ
    have total : scaledLik rows (κ, θ) ≤ C + K1 - κ - δ * |θ| := by rw [ha] at b; linarith
    rcases lt_max_iff.1 hp with q | q
    · rw [abs_of_nonneg hκ] at q
      have : 0 ≤ δ * |θ| := by positivity
      linarith
    · have : M1 < δ * |θ| := by have := r2.trans_lt q; rw [div_lt_iff₀ hδ] at this; linarith
      linarith
  · have g1 := (g κ θ).2 hκ
    have m1 := mul_le_mul_of_nonneg_left hd he.le
    have m3 : 0 ≤ exp κ * δ := by positivity
    have total : scaledLik rows (κ, θ) ≤ C + w * κ - exp κ * δ * |θ| / 2 := by linarith
    have m4 : 0 ≤ exp κ * δ * |θ| := by positivity
    have m5 : w * κ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hw.le hκ
    by_cases q : L < |κ|
    · rw [abs_of_nonpos hκ, hL, div_lt_iff₀ hw] at q
      have := abs_nonneg K1
      linarith
    · push Not at q
      have q2 : R < |θ| := by
        rcases lt_max_iff.1 hp with q' | q'
        · linarith
        · exact q'
      rw [abs_of_nonpos hκ] at q
      have e2 : exp (-L) ≤ exp κ := exp_le_exp.2 (by linarith)
      have q3 := r4.trans_lt q2
      rw [div_lt_iff₀ (by positivity)] at q3
      have m6 : |θ| * (δ * exp (-L)) ≤ exp κ * δ * |θ| := by have := mul_le_mul_of_nonneg_right e2 (by positivity : 0 ≤ δ * |θ|); linarith
      have := abs_nonneg K1
      linarith

lemma continuous_logSeen {row : Row} (h : row.Plain) : Continuous fun p : ℝ × ℝ => logSeen row p.1 p.2 := by
  have ca : ∀ c, Continuous fun p : ℝ × ℝ => above (exp p.1) (log c - p.2) := fun c => continuous_iff_continuousAt.2 fun p =>
    ContinuousAt.comp (f := fun p : ℝ × ℝ => (exp p.1, log c - p.2)) (g := fun p : ℝ × ℝ => above p.1 p.2) (continuousAt_above (exp_pos _)) (by fun_prop)
  have cN : Continuous fun p : ℝ × ℝ => bigN (exp p.1) := by
    have : (fun p : ℝ × ℝ => bigN (exp p.1)) = fun p => exp (log (bigN (exp p.1))) := by funext p; rw [exp_log (bigN_pos (exp_pos _))]
    rw [this]; exact continuous_exp.comp (differentiable_logN.continuous.comp continuous_fst)
  have cS : ∀ c, 0 < c → Continuous fun p : ℝ × ℝ => gammaSurv (exp p.1) (exp (p.1 - p.2)) c := fun c hc => by
    have : (fun p : ℝ × ℝ => gammaSurv (exp p.1) (exp (p.1 - p.2)) c) = fun p => above (exp p.1) (log c - p.2) / bigN (exp p.1) := by funext p; exact surv_at hc _ _
    rw [this]; exact (ca c).div cN fun p => (bigN_pos (exp_pos _)).ne'
  have c0 : Continuous fun p : ℝ × ℝ => gammaSurv (exp p.1) (exp (p.1 - p.2)) 0 := by
    have : (fun p : ℝ × ℝ => gammaSurv (exp p.1) (exp (p.1 - p.2)) 0) = fun _ => 1 := by funext p; exact gammaSurv_zero (exp_pos _) (exp_pos _)
    rw [this]; exact continuous_const
  have hpos := seen_pos h
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h
  cases seen with
  | failedAt x =>
    have e : (fun p : ℝ × ℝ => logSeen ⟨.failedAt x, 0, ⊤, n⟩ p.1 p.2) = fun p => -log (bigN (exp p.1)) - exp p.1 * phi (log x - p.2) - log x := by funext p; exact logSeen_failed hl.1 _ _
    have := continuous_phi
    have := differentiable_logN.continuous.comp (continuous_fst (X := ℝ) (Y := ℝ))
    rw [e]; exact (this.neg.sub (by fun_prop)).sub continuous_const
  | running x => exact Continuous.log (cS x (hs x rfl)) fun p => (hpos p).ne'
  | failedBy x => exact Continuous.log (c0.sub (cS x hl.1)) fun p => (hpos p).ne'
  | failedBetween a b =>
    obtain ⟨h1, h2, -⟩ := hl
    have h1 : 0 ≤ a := h1
    rcases eq_or_lt_of_le h1 with ha | ha
    · subst ha; exact Continuous.log (c0.sub (cS b h2)) fun p => (hpos p).ne'
    · exact Continuous.log ((cS a ha).sub (cS b (ha.trans h2))) fun p => (hpos p).ne'

lemma continuous_scaledLik (h : ∀ row ∈ rows, row.Plain) : Continuous (scaledLik rows) := by
  have e : scaledLik rows = fun p => (rows.map fun row => row.n * logSeen row p.1 p.2).sum := funext fun p => scaledLik_eq h p
  rw [e]; clear e
  induction rows with
  | nil => simpa using continuous_const
  | cons row rest ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (continuous_const.mul (continuous_logSeen (h row (by simp)))).add (ih fun q hq => h q (by simp [hq]))

/-- **Theorem 2 (i)** of gamma_beta_gompertz.rst for the Gamma, one half. Rows of every kind, one of them an exact failure or a range with two ends. If no age explains every row there is a best Gamma. -/
theorem gamma_has_best (h : ∀ row ∈ rows, row.Plain) (htwo : ∃ row ∈ rows, row.TwoEnded) (hno : ¬OneAgeExplains rows) :
    ∃ k r, 0 < k ∧ 0 < r ∧ ∀ k' r', 0 < k' → 0 < r' → gammaLogLik rows k' r' ≤ gammaLogLik rows k r := by
  obtain ⟨p, hp⟩ := (continuous_scaledLik h).exists_forall_ge (gamma_ways_out h htwo hno)
  refine ⟨exp p.1, exp (p.1 - p.2), exp_pos _, exp_pos _, fun k' r' hk hr => ?_⟩
  have := hp (log k', log k' - log r')
  unfold scaledLik at this
  simpa [exp_log hk, exp_log hr] using this

end Surpyval.GammaBetaGompertzExists

#print axioms Surpyval.GammaBetaGompertzExists.gamma_ways_out
#print axioms Surpyval.GammaBetaGompertzExists.gamma_has_best
