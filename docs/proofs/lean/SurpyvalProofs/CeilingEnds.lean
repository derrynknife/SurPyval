import SurpyvalProofs.CeilingRows
import SurpyvalProofs.MiddleRule

/-!
# A ceiling at the ends

Theorem 11 (b) and (c) of `docs/proofs/counting_peaks.rst` for a Weibull: a bound of the log-likelihood at all shapes from `B` on.
Part (a), the shapes from 0 to `v`, is `ceiling_small_shapes` in `CeilingNumbers.lean`.

* `ceiling_from_worse_rows`: without a failure at a known age, other rows (`Row.worse`) are at least as likely at `B` as these rows are at
  any shape from `B` on. So a ceiling for those at the one shape `B` is a ceiling for these at all shapes from `B` on.
* `ceiling_large_shapes`: with failures at known ages, two closed bounds.
* `walk_covers`: the ends and the strips between them leave no shape out.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The chance of a range in its window -/

/-- The cumulative hazard at the age `x`. -/
noncomputable def cumAt (alpha b x : ℝ) : ℝ := (x / alpha) ^ b

lemma surv_cumAt (alpha b x : ℝ) : surv alpha b x = exp (-cumAt alpha b x) := rfl

lemma cumAt_nonneg {alpha b x : ℝ} (ha : 0 < alpha) (hx : 0 ≤ x) : 0 ≤ cumAt alpha b x :=
  rpow_nonneg (div_nonneg hx ha.le) _

lemma cumAt_pos {alpha b x : ℝ} (ha : 0 < alpha) (hx : 0 < x) : 0 < cumAt alpha b x :=
  rpow_pos_of_pos (div_pos hx ha) _

lemma cumAt_le {alpha b x y : ℝ} (ha : 0 < alpha) (hb : 0 < b) (hx : 0 ≤ x) (hxy : x ≤ y) :
    cumAt alpha b x ≤ cumAt alpha b y :=
  rpow_le_rpow (div_nonneg hx ha.le) (div_le_div_of_nonneg_right hxy ha.le) hb.le

/-- From one age to another. -/
lemma cumAt_ratio {alpha b x y : ℝ} (ha : 0 < alpha) (hx : 0 ≤ x) (hy : 0 < y) :
    cumAt alpha b x = cumAt alpha b y * (x / y) ^ b := by
  unfold cumAt
  rw [← mul_rpow (div_pos hy ha).le (div_nonneg hx hy.le)]
  congr 1; field_simp

/-- The log of the chance to fail by the age `q`, seen only if by `r`. -/
noncomputable def logEarly (alpha b q : ℝ) : WithTop ℝ → ℝ
  | ⊤ => log (1 - exp (-cumAt alpha b q))
  | (r : ℝ) => log (1 - exp (-cumAt alpha b q)) - log (1 - exp (-cumAt alpha b r))

lemma fail_pos {z : ℝ} (hz : 0 < z) : 0 < 1 - exp (-z) := by
  have : exp (-z) < 1 := by rw [exp_lt_one_iff]; linarith
  linarith

section Chances

variable {alpha b l a q : ℝ} {r : WithTop ℝ}

/-- What is known of a unit, given its window, is at most as likely as that it failed by the end of the range, given that it did by the end of
the window. -/
lemma range_le_early (ha : 0 < alpha) (hb : 0 < b) (hl : 0 ≤ l) (hla : l ≤ a) (haq : a < q) (hqr : (q : WithTop ℝ) ≤ r) :
    log (between alpha b a q) - log (between alpha b l r) ≤ logEarly alpha b q r := by
  have hq : 0 < q := lt_of_le_of_lt (hl.trans hla) haq
  have p1 := between_pos ha hb (hl.trans hla) (WithTop.coe_lt_coe.mpr haq)
  have p2 := between_pos ha hb hl (lt_of_lt_of_le (WithTop.coe_lt_coe.mpr (lt_of_le_of_lt hla haq)) hqr)
  have f1 := fail_pos (cumAt_pos (b := b) ha hq)
  have x1 : surv alpha b a ≤ surv alpha b l := exp_le_exp.mpr (neg_le_neg (cumAt_le ha hb hl hla))
  have x2 : surv alpha b l ≤ 1 := by
    rw [surv_cumAt, exp_le_one_iff]; linarith [cumAt_nonneg (b := b) ha hl]
  have x3 : 0 < surv alpha b q := exp_pos _
  have e1 : exp (-cumAt alpha b q) = surv alpha b q := rfl
  rw [← log_div p1.ne' p2.ne']
  induction r with
  | top =>
    refine log_le_log (div_pos p1 p2) ?_
    show (surv alpha b a - surv alpha b q) / surv alpha b l ≤ 1 - surv alpha b q
    have p2' : 0 < surv alpha b l := p2
    rw [div_le_iff₀ p2']
    nlinarith
  | coe r =>
    have hqr : q ≤ r := WithTop.coe_le_coe.mp hqr
    have f2 := fail_pos (cumAt_pos (b := b) ha (hq.trans_le hqr))
    show _ ≤ log (1 - exp (-cumAt alpha b q)) - log (1 - exp (-cumAt alpha b r))
    rw [← log_div f1.ne' f2.ne']
    refine log_le_log (div_pos p1 p2) ?_
    have x4 : surv alpha b r ≤ surv alpha b q := exp_le_exp.mpr (neg_le_neg (cumAt_le ha hb hq.le hqr))
    show (surv alpha b a - surv alpha b q) / (surv alpha b l - surv alpha b r) ≤ (1 - surv alpha b q) / (1 - surv alpha b r)
    have p2' : 0 < surv alpha b l - surv alpha b r := p2
    have f2' : 0 < 1 - surv alpha b r := f2
    rw [div_le_div_iff₀ p2' f2']
    nlinarith [mul_nonneg (sub_nonneg.mpr x1) f2'.le, mul_nonneg (sub_nonneg.mpr x2) (sub_nonneg.mpr x4)]

/-- It is at most as likely as that it was still running at the start of the range, given that it was at the start of the window. -/
lemma range_le_late {q : WithTop ℝ} (ha : 0 < alpha) (hb : 0 < b) (hl : 0 ≤ l) (hla : l ≤ a) (haq : (a : WithTop ℝ) < q)
    (hqr : q ≤ r) :
    log (between alpha b a q) - log (between alpha b l r) ≤ -(cumAt alpha b a - cumAt alpha b l) := by
  have hla' : (l : WithTop ℝ) ≤ a := WithTop.coe_le_coe.mpr hla
  have p1 := between_pos ha hb (hl.trans hla) haq
  have p2 := between_pos ha hb hl (lt_of_le_of_lt hla' (lt_of_lt_of_le haq hqr))
  have el : cumAt alpha b l = l ^ b * alpha ^ (-b) := by
    rw [cumAt, div_rpow hl ha.le, rpow_neg ha.le]; rfl
  have ea : cumAt alpha b a = a ^ b * alpha ^ (-b) := by
    rw [cumAt, div_rpow (hl.trans hla) ha.le, rpow_neg ha.le]; rfl
  have hr : 0 < alpha ^ (-b) := rpow_pos_of_pos ha _
  rw [← scaleAt_rate ha hb, log_between_scaleAt hb hr (hl.trans hla) haq,
    log_between_scaleAt hb hr hl (lt_of_le_of_lt hla' (lt_of_lt_of_le haq hqr)), scaleAt_rate ha hb, el, ea]
  -- a longer stretch is more likely to hold a failure
  have key : logMass (gap b a q) (alpha ^ (-b)) ≤ logMass (gap b l r) (alpha ^ (-b)) := by
    have g1 := gap_pos hb (hl.trans hla) haq
    have g2 := gap_le hb hl hla haq hqr
    generalize gap b a q = d at *
    generalize gap b l r = D at *
    have top : ∀ d : ℝ, 0 < d → log (1 - exp (-(d * alpha ^ (-b)))) ≤ 0 := fun d hd =>
      log_nonpos (fail_pos (mul_pos hd hr)).le (by linarith [exp_pos (-(d * alpha ^ (-b)))])
    induction d with
    | top => rw [top_le_iff.mp g2]
    | coe d =>
      have hd : 0 < d := WithTop.coe_pos.mp g1
      induction D with
      | top => exact top d hd
      | coe D =>
        have hdD : d ≤ D := WithTop.coe_le_coe.mp g2
        refine log_le_log (fail_pos (mul_pos hd hr)) ?_
        have := exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right hdD hr.le))
        linarith
  linarith

end Chances

/-! ## Worse rows -/

/-- With `rho` held, the share rises with the hazard. -/
lemma share_mono {rho u v : ℝ} (hr : 0 < rho) (hr1 : rho ≤ 1) (hu : 0 < u) (huv : u ≤ v) :
    log (1 - exp (-(rho * u))) - log (1 - exp (-u)) ≤ log (1 - exp (-(rho * v))) - log (1 - exp (-v)) := by
  have d : ∀ x : ℝ, 0 < x → HasDerivAt (fun u : ℝ => log (1 - exp (-(rho * u))) - log (1 - exp (-u)))
      ((etaOf (rho * x) - etaOf x) / x) x := by
    intro x hx
    have h1 := (HasDerivAt.comp x (hasDeriv_logFail (mul_pos hr hx)) ((hasDerivAt_id x).const_mul rho))
    refine (h1.sub (hasDeriv_logFail hx)).congr_deriv ?_
    field_simp
  have : MonotoneOn (fun u : ℝ => log (1 - exp (-(rho * u))) - log (1 - exp (-u))) (Ioi 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun x hx => (d x hx).continuousAt.continuousWithinAt)
      (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) ?_
    intro x hx
    have hx : 0 < x := interior_subset hx
    rw [(d x hx).deriv]
    exact div_nonneg (sub_nonneg.mpr (etaOf_anti (mul_pos hr hx) (by nlinarith))) hx.le
  exact this hu (hu.trans_le huv) huv

lemma logFail_mono {u v : ℝ} (hu : 0 < u) (huv : u ≤ v) : log (1 - exp (-u)) ≤ log (1 - exp (-v)) :=
  log_le_log (fail_pos hu) (by linarith [exp_le_exp.mpr (neg_le_neg huv)])

/-- With the hazard at `tau` held, an early row is less likely the greater the shape. -/
lemma early_falls {alpha alpha' b B q tau : ℝ} {r : WithTop ℝ} (ha : 0 < alpha) (ha' : 0 < alpha') (hB : 0 < B) (hBb : B ≤ b)
    (hq : 0 < q) (hqr : (q : WithTop ℝ) < r) (hqt : q ≤ tau) (e : cumAt alpha' B tau = cumAt alpha b tau) :
    logEarly alpha b q r ≤ logEarly alpha' B q r := by
  have ht : 0 < tau := hq.trans_le hqt
  have hL := cumAt_pos (b := b) ha ht
  have small : ∀ x : ℝ, 0 < x → x ≤ 1 → x ^ b ≤ x ^ B := fun x hx hx1 => rpow_le_rpow_of_exponent_ge hx hx1 hBb
  have down : ∀ x : ℝ, 0 < x → x ≤ tau → cumAt alpha b x ≤ cumAt alpha' B x := by
    intro x hx hxt
    rw [cumAt_ratio ha hx.le ht, cumAt_ratio ha' hx.le ht, e]
    exact mul_le_mul_of_nonneg_left (small _ (div_pos hx ht) ((div_le_one ht).mpr hxt)) hL.le
  have hz := cumAt_pos (b := b) ha hq
  induction r with
  | top => exact logFail_mono hz (down q hq hqt)
  | coe r =>
    have hqr : q < r := WithTop.coe_lt_coe.mp hqr
    have hr : 0 < r := hq.trans hqr
    show log _ - log _ ≤ log _ - log _
    rcases le_total tau r with htr | hrt
    · have up : cumAt alpha' B r ≤ cumAt alpha b r := by
        rw [cumAt_ratio ha hr.le ht, cumAt_ratio ha' hr.le ht, e]
        exact mul_le_mul_of_nonneg_left (rpow_le_rpow_of_exponent_le ((one_le_div ht).mpr htr) hBb) hL.le
      linarith [logFail_mono hz (down q hq hqt), logFail_mono (cumAt_pos (b := B) ha' hr) up]
    · have hq1 : 0 < q / r := div_pos hq hr
      have hq2 : q / r ≤ 1 := (div_le_one hr).mpr hqr.le
      have e1 : cumAt alpha b q = (q / r) ^ b * cumAt alpha b r := by rw [cumAt_ratio ha hq.le hr, mul_comm]
      have e2 : cumAt alpha' B q = (q / r) ^ B * cumAt alpha' B r := by rw [cumAt_ratio ha' hq.le hr, mul_comm]
      have h1 := share_mono (rpow_pos_of_pos hq1 b) (rpow_le_one hq1.le hq2 (hB.le.trans hBb))
        (cumAt_pos (b := b) ha hr) (down r hr hrt)
      have hr' := cumAt_pos (b := B) ha' hr
      have h2 := logFail_mono (mul_pos (rpow_pos_of_pos hq1 b) hr')
        (mul_le_mul_of_nonneg_right (small _ hq1 hq2) hr'.le)
      rw [e1, e2]; linarith

/-- And a late row too. -/
lemma late_falls {alpha alpha' b B l p tau : ℝ} (ha : 0 < alpha) (ha' : 0 < alpha') (hB : 0 < B) (hBb : B ≤ b)
    (hl : 0 ≤ l) (hlp : l < p) (ht : 0 < tau) (htp : tau ≤ p) (e : cumAt alpha' B tau = cumAt alpha b tau) :
    cumAt alpha' B p - cumAt alpha' B l ≤ cumAt alpha b p - cumAt alpha b l := by
  have hL := cumAt_pos (b := b) ha ht
  have hp : 0 < p := ht.trans_le htp
  have hb : 0 < b := hB.trans_le hBb
  have one : 1 ≤ p / tau := (one_le_div ht).mpr htp
  rw [cumAt_ratio ha hp.le ht, cumAt_ratio ha' hp.le ht, cumAt_ratio ha hl ht, cumAt_ratio ha' hl ht, e, ← mul_sub,
    ← mul_sub]
  refine mul_le_mul_of_nonneg_left ?_ hL.le
  have h1 : (p / tau) ^ B ≤ (p / tau) ^ b := rpow_le_rpow_of_exponent_le one hBb
  rcases le_total l tau with h | h
  · have h2 : (l / tau) ^ b ≤ (l / tau) ^ B := by
      rcases hl.eq_or_lt with rfl | hl
      · rw [zero_div, zero_rpow hb.ne', zero_rpow hB.ne']
      · exact rpow_le_rpow_of_exponent_ge (div_pos hl ht) ((div_le_one ht).mpr h) hBb
    linarith
  · have hl0 : 0 < l := ht.trans_le h
    have e1 : p / tau = l / tau * (p / l) := by field_simp
    have h2 : (l / tau) ^ B ≤ (l / tau) ^ b := rpow_le_rpow_of_exponent_le ((one_le_div ht).mpr h) hBb
    have h3 : (p / l) ^ B ≤ (p / l) ^ b := rpow_le_rpow_of_exponent_le ((one_le_div hl0).mpr hlp.le) hBb
    have h4 : 1 ≤ (p / l) ^ B := one_le_rpow ((one_le_div hl0).mpr hlp.le) hB.le
    have h5 : 0 < (l / tau) ^ B := rpow_pos_of_pos (div_pos hl0 ht) B
    rw [e1, mul_rpow (div_pos hl0 ht).le (div_pos hp hl0).le, mul_rpow (div_pos hl0 ht).le (div_pos hp hl0).le]
    nlinarith [mul_nonneg (sub_nonneg.mpr h2) (show 0 ≤ (p / l) ^ b - 1 by linarith),
      mul_nonneg h5.le (sub_nonneg.mpr h3)]

/-- A late row: the unit is only known to have run to where its range starts, and its window has no end. -/
noncomputable def Row.lateFrom (tau : ℝ) (row : Row) : Option Row := by
  classical exact if row.l < row.aliveAt ∧ tau ≤ row.aliveAt then some ⟨.running row.aliveAt, row.l, ⊤, row.n⟩ else none

/-- **The worse rows of Theorem 11 (b).** A row whose range ends by `tau` and before its window does is *early*: of the unit only this is kept, that
it failed by the end of the range, seen by the end of the window. Any other whose range starts at `tau` or later, and later than its window, is *late*. The
rest are left out. -/
noncomputable def Row.worse (tau : ℝ) (row : Row) : Option Row := by
  classical exact match row.goneBy with
    | ⊤ => row.lateFrom tau
    | (q : ℝ) => if (q : WithTop ℝ) < row.r ∧ q ≤ tau then some ⟨.failedBy q, 0, row.r, row.n⟩ else row.lateFrom tau

lemma Row.exact_ne {row : Row} (h : row.exact = 0) : ∀ x, row.seen ≠ .failedAt x := by
  intro x hx
  unfold Row.exact at h
  rw [hx] at h
  exact one_ne_zero h

/-- A row that is no failure at a known age is a range in its window. -/
lemma Row.logLik_range {row : Row} (h0 : row.exact = 0) (alpha b : ℝ) : row.logLik alpha b =
    row.n * (log (between alpha b row.aliveAt row.goneBy) - log (between alpha b row.l row.r)) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd rfl (Row.exact_ne h0 x)
  | running x => rfl
  | failedBy x => rfl
  | failedBetween a c => rfl

lemma Row.worse_spec {row : Row} (h : row.Legal) (h0 : row.exact = 0) {tau : ℝ} (ht : 0 < tau) :
    (∀ w, row.worse tau = some w → w.Legal) ∧ ∀ {alpha alpha' b B : ℝ}, 0 < alpha → 0 < alpha' → 0 < B → B ≤ b →
      cumAt alpha' B tau = cumAt alpha b tau →
      row.logLik alpha b ≤ ((row.worse tau).map fun w => w.logLik alpha' B).getD 0 := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  have hsr : row.goneBy ≤ row.r := by
    rcases hkind with ⟨h1, -, -⟩ | ⟨-, h2⟩
    · rw [h0] at h1; exact absurd h1 zero_ne_one
    · exact h2
  -- a late one, or one that is left out
  have late : (∀ w, row.lateFrom tau = some w → w.Legal) ∧ ∀ {alpha alpha' b B : ℝ}, 0 < alpha → 0 < alpha' → 0 < B → B ≤ b →
      cumAt alpha' B tau = cumAt alpha b tau →
      row.logLik alpha b ≤ ((row.lateFrom tau).map fun w => w.logLik alpha' B).getD 0 := by
    unfold Row.lateFrom
    split_ifs with hc
    · refine ⟨fun w hw => ?_, fun {alpha alpha' b B} ha ha' hB hBb e => ?_⟩
      · obtain rfl := Option.some.inj hw
        exact ⟨hn, hl, hls, WithTop.coe_lt_top _⟩
      · have h1 := range_le_late ha (hB.trans_le hBb) hl hls hstop hsr
        have h2 := late_falls ha ha' hB hBb hl hc.1 ht hc.2 e
        rw [Row.logLik_range h0]
        show _ ≤ row.n * (log (surv alpha' B row.aliveAt) - log (surv alpha' B row.l))
        rw [surv_cumAt, surv_cumAt, log_exp, log_exp]
        exact mul_le_mul_of_nonneg_left (by linarith) hn.le
    · refine ⟨fun w hw => by simp at hw, fun {alpha alpha' b B} ha ha' hB hBb e => ?_⟩
      have hb := hB.trans_le hBb
      have h1 := range_le_late ha hb hl hls hstop hsr
      rw [Row.logLik_range h0]
      show _ ≤ (0:ℝ)
      exact mul_nonpos_of_nonneg_of_nonpos hn.le (by linarith [cumAt_le ha hb hl hls])
  unfold Row.worse
  generalize hg : row.goneBy = q at *
  induction q with
  | top => exact late
  | coe q =>
    simp only
    split_ifs with hc
    · have hq : 0 < q := lt_of_le_of_lt (hl.trans hls) (WithTop.coe_lt_coe.mp hstop)
      refine ⟨fun w hw => ?_, fun {alpha alpha' b B} ha ha' hB hBb e => ?_⟩
      · obtain rfl := Option.some.inj hw
        exact ⟨hn, le_rfl, hq, hc.1.le⟩
      · have h1 := range_le_early ha (hB.trans_le hBb) hl hls (WithTop.coe_lt_coe.mp hstop) hc.1.le
        have h2 := early_falls ha ha' hB hBb hq hc.1 hc.2 e
        rw [Row.logLik_range h0, hg]
        have e3 : (Row.mk (.failedBy q) 0 row.r row.n).logLik alpha' B = row.n * logEarly alpha' B q row.r := by
          unfold Row.logLik Row.seenChance Row.windowChance
          congr 1
          simp only
          generalize row.r = r
          induction r with
          | top => simp only [between, surv_zero hB, logEarly, log_one, sub_zero]; rfl
          | coe r => simp only [between, surv_zero hB, logEarly]; rfl
        show _ ≤ (Row.mk (.failedBy q) 0 row.r row.n).logLik alpha' B
        rw [e3]
        exact mul_le_mul_of_nonneg_left (h1.trans h2) hn.le
    · exact late

lemma worse_legal {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (h0 : ∀ row ∈ rows, row.exact = 0) {tau : ℝ} (ht : 0 < tau) :
    ∀ row ∈ rows.filterMap (Row.worse tau), row.Legal := by
  intro w hw
  obtain ⟨row, hr, e⟩ := List.mem_filterMap.mp hw
  exact (Row.worse_spec (h row hr) (h0 row hr) ht).1 w e

/-- **Theorem 11 (b).** No failure is at a known age. If no Weibull with the shape `B` is above `v` on the worse rows, then no Weibull with a
shape from `B` on is above `v` on these. -/
theorem ceiling_from_worse_rows {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (h0 : ∀ row ∈ rows, row.exact = 0) {tau B v : ℝ}
    (ht : 0 < tau) (hB : 0 < B) (hv : ∀ alpha, 0 < alpha → logLik (rows.filterMap (Row.worse tau)) alpha B ≤ v) :
    ∀ b, B ≤ b → ∀ alpha, 0 < alpha → logLik rows alpha b ≤ v := by
  intro b hBb alpha ha
  -- the scale with the same hazard at `tau`
  have hL := cumAt_pos (b := b) ha ht
  have hL' : 0 < cumAt alpha b tau ^ (1 / B) := rpow_pos_of_pos hL _
  have ha' : 0 < tau / cumAt alpha b tau ^ (1 / B) := div_pos ht hL'
  have e : cumAt (tau / cumAt alpha b tau ^ (1 / B)) B tau = cumAt alpha b tau := by
    rw [cumAt, div_div_cancel₀ ht.ne', ← rpow_mul hL.le, one_div_mul_cancel hB.ne', rpow_one]
  refine le_trans ?_ (hv _ ha')
  clear hv
  induction rows with
  | nil => simp [logLik]
  | cons row rows ih =>
    have h1 := (Row.worse_spec (h row List.mem_cons_self) (h0 row List.mem_cons_self) ht).2 ha ha' hB hBb e
    have h2 := ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) (fun r hr => h0 r (List.mem_cons_of_mem _ hr))
    unfold logLik at h2 ⊢
    rw [List.filterMap_cons]
    cases hw : row.worse tau with
    | none => rw [hw] at h1; simp only [Option.map_none, Option.getD_none] at h1; simp only [List.map_cons, List.sum_cons]; linarith
    | some w => rw [hw] at h1; simp only [Option.map_some, Option.getD_some] at h1; simp only [List.map_cons, List.sum_cons]; linarith

/-! ## Large shapes, with failures at known ages -/

/-- `1 - (l / x) ^ b`, on the log scale `1 - exp (-b (log x - log l))`: the share of the hazard at `x` that adds up after `l`. It is 1 for `l = 0`,
and for `x = ⊤`. -/
noncomputable def shareAfter (l b : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (x : ℝ) => 1 - (l / x) ^ b

lemma shareAfter_pos {l b x : ℝ} (hl : 0 ≤ l) (hlx : l < x) (hb : 0 < b) : 0 < shareAfter l b x := by
  have hx : 0 < x := lt_of_le_of_lt hl hlx
  have : (l / x) ^ b < 1 := rpow_lt_one (div_nonneg hl hx.le) ((div_lt_one hx).mpr hlx) hb
  show 0 < 1 - (l / x) ^ b
  linarith

lemma shareAfter_spec {l : ℝ} {r : WithTop ℝ} {b B : ℝ} (hl : 0 ≤ l) (hlr : (l : WithTop ℝ) < r) (hB : 0 < B) (hBb : B ≤ b) :
    0 < shareAfter l B r ∧ shareAfter l B r ≤ shareAfter l b r ∧ shareAfter l b r ≤ 1 := by
  induction r with
  | top => exact ⟨one_pos, le_rfl, le_rfl⟩
  | coe x =>
    have hlx : l < x := WithTop.coe_lt_coe.mp hlr
    have hx : 0 < x := lt_of_le_of_lt hl hlx
    have h1 := rpow_nonneg (div_nonneg hl hx.le) b
    refine ⟨shareAfter_pos hl hlx hB, ?_, ?_⟩
    · show 1 - (l / x) ^ B ≤ 1 - (l / x) ^ b
      have : (l / x) ^ b ≤ (l / x) ^ B := by
        rcases hl.eq_or_lt with rfl | hl
        · rw [zero_div, zero_rpow hB.ne', zero_rpow (hB.trans_le hBb).ne']
        · exact rpow_le_rpow_of_exponent_ge (div_pos hl hx) ((div_le_one hx).mpr hlx.le) hBb
      linarith
    · show 1 - (l / x) ^ b ≤ 1
      linarith

lemma cumAt_after {alpha b l x : ℝ} (ha : 0 < alpha) (hl : 0 ≤ l) (hx : 0 < x) :
    cumAt alpha b x - cumAt alpha b l = shareAfter l b x * cumAt alpha b x := by
  rw [cumAt_ratio (x := l) ha hl hx]
  show _ = (1 - (l / x) ^ b) * _
  ring

/-- The log-likelihood of a failure at the age `x`. -/
lemma exact_logLik {alpha b l x : ℝ} {r : WithTop ℝ} (ha : 0 < alpha) (hb : 0 < b) (hl : 0 ≤ l) (hlx : l < x)
    (hxr : (x : WithTop ℝ) ≤ r) :
    log (dens alpha b x) - log (between alpha b l r) = log b + log (cumAt alpha b x) - log x -
      (cumAt alpha b x - cumAt alpha b l) -
      onEnd (fun r => log (1 - exp (-(cumAt alpha b r - cumAt alpha b l)))) r := by
  have hx : 0 < x := lt_of_le_of_lt hl hlx
  have hz := cumAt_pos (b := b) ha hx
  have e1 : dens alpha b x = b * cumAt alpha b x / x * exp (-cumAt alpha b x) := by
    have hq : 0 < x / alpha := div_pos hx ha
    unfold dens cumAt
    rw [rpow_sub_one hq.ne']; field_simp
  rw [e1, log_mul (by positivity) (exp_ne_zero _), log_exp, log_div (by positivity) hx.ne', log_mul hb.ne' hz.ne']
  induction r with
  | top =>
    show _ - log (surv alpha b l) = _ - (0:ℝ)
    rw [surv_cumAt, log_exp]; ring
  | coe r =>
    have hxr : x ≤ r := WithTop.coe_le_coe.mp hxr
    have hlr : l < r := hlx.trans_le hxr
    have hr : 0 < r := hx.trans_le hxr
    have h1 : 0 < cumAt alpha b r - cumAt alpha b l := by
      rw [cumAt_after ha hl hr]; exact mul_pos (shareAfter_pos hl hlr hb) (cumAt_pos ha hr)
    have e2 : between alpha b l (r : WithTop ℝ) = exp (-cumAt alpha b l) * (1 - exp (-(cumAt alpha b r - cumAt alpha b l))) := by
      show surv alpha b l - surv alpha b r = _
      rw [surv_cumAt, surv_cumAt, mul_sub, mul_one, ← exp_add]; ring_nf
    show _ = _ - log (1 - exp (-(cumAt alpha b r - cumAt alpha b l)))
    rw [e2, log_mul (exp_ne_zero _) (fail_pos h1).ne', log_exp]; ring

/-- `log (z / (exp z - 1))`, the most that a failure at a known age adds but for a number, with the hazard `z` since its window started. -/
lemma exact_le {alpha b l x : ℝ} {r : WithTop ℝ} (ha : 0 < alpha) (hb : 0 < b) (hl : 0 ≤ l) (hlx : l < x)
    (hxr : (x : WithTop ℝ) ≤ r) :
    log (dens alpha b x) - log (between alpha b l r) ≤
      log b - log (shareAfter l b x) - log x + log (etaOf (cumAt alpha b x - cumAt alpha b l)) := by
  have hx : 0 < x := lt_of_le_of_lt hl hlx
  have hH := cumAt_pos (b := b) ha hx
  have hs := shareAfter_pos hl hlx hb
  have ez := cumAt_after (b := b) ha hl hx
  have hz : 0 < cumAt alpha b x - cumAt alpha b l := by rw [ez]; positivity
  have e1 : log (etaOf (cumAt alpha b x - cumAt alpha b l)) = log (shareAfter l b x) + log (cumAt alpha b x) -
      (cumAt alpha b x - cumAt alpha b l) - log (1 - exp (-(cumAt alpha b x - cumAt alpha b l))) := by
    set z := cumAt alpha b x - cumAt alpha b l with hzdef
    have h0 := expm1_pos hz
    have e2 : exp z - 1 = exp z * (1 - exp (-z)) := by
      rw [mul_sub, mul_one, ← exp_add]; simp
    unfold etaOf
    rw [log_div hz.ne' h0.ne', e2, log_mul (exp_ne_zero _) (fail_pos hz).ne', log_exp, ← log_mul hs.ne' hH.ne', ← ez]
    ring
  rw [exact_logLik ha hb hl hlx hxr, e1]
  have key : log (1 - exp (-(cumAt alpha b x - cumAt alpha b l))) ≤
      onEnd (fun r => log (1 - exp (-(cumAt alpha b r - cumAt alpha b l)))) r := by
    induction r with
    | top => exact log_nonpos (fail_pos hz).le (by linarith [exp_pos (-(cumAt alpha b x - cumAt alpha b l))])
    | coe r => exact logFail_mono hz (sub_le_sub_right (cumAt_le ha hb hx.le (WithTop.coe_le_coe.mp hxr)) _)
  linarith

/-- `1 - exp (-u)` is at least `0.625 min 1 u`. -/
lemma share_min {u : ℝ} (hu : 0 < u) : 5 / 8 * min 1 u ≤ 1 - exp (-u) := by
  have h1 : 5 / 8 ≤ 1 - exp (-1) := by
    have : exp (-1) ≤ 3 / 8 := by dyadic_interval [prec := 40]
    linarith
  rcases le_total u 1 with h | h
  · rw [min_eq_right h]
    have h2 := shareOf_anti hu h
    rw [div_one, le_div_iff₀ hu] at h2
    nlinarith
  · rw [min_eq_left h]
    linarith [exp_le_exp.mpr (neg_le_neg h)]

/-- A small hazard at `q`, and small beside that at `r`, makes a failure by `q` unlikely. -/
lemma early_small {u v e : ℝ} (hu : 0 < u) (hv : 0 < v) (he : 0 < e) (h1 : u ≤ e) (h2 : u ≤ v * e) :
    log u - log (1 - exp (-v)) ≤ log (8 / 5) + log e := by
  have hf := fail_pos hv
  rw [← log_div hu.ne' hf.ne', ← log_mul (by norm_num) he.ne']
  refine log_le_log (div_pos hu hf) ?_
  rw [div_le_iff₀ hf]
  have h3 := share_min hv
  have h4 : u ≤ e * min 1 v := by
    rcases le_total 1 v with h | h
    · rw [min_eq_left h, mul_one]; exact h1
    · rw [min_eq_right h]; linarith
  nlinarith [mul_le_mul_of_nonneg_left h3 he.le]

lemma logFail_le_log {u : ℝ} (hu : 0 < u) : log (1 - exp (-u)) ≤ log u :=
  log_le_log (fail_pos hu) (by linarith [add_one_le_exp (-u)])

section Large

variable {row : Row} {alpha b B q p g : ℝ}

/-- What each row adds at most: a failure at a known age `log b`, less two numbers, and any other nothing. -/
noncomputable def Row.most (row : Row) (B b : ℝ) : ℝ :=
  row.n * (row.exact * (log b - log (shareAfter row.l B row.aliveAt) - log row.aliveAt))

/-- Every row. -/
lemma Row.le_most (h : row.Legal) (ha : 0 < alpha) (hB : 0 < B) (hBb : B ≤ b) : row.logLik alpha b ≤ row.most B b := by
  have hb := hB.trans_le hBb
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  obtain ⟨seen, l, r, n⟩ := row
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have other : ∀ (a : ℝ) (q : WithTop ℝ), l ≤ a → (a : WithTop ℝ) < q → q ≤ r →
      log (between alpha b a q) - log (between alpha b l r) ≤ 0 * (log b - log (shareAfter l B a) - log a) := by
    intro a q h1 h2 h3
    rw [zero_mul]
    linarith [range_le_late ha hb hl h1 h2 h3, cumAt_le ha hb hl h1]
  cases seen with
  | failedAt x =>
    have hlx : l < x := h.2.2.1
    have h1 := exact_le ha hb hl hlx h.2.2.2
    have hz : 0 < cumAt alpha b x - cumAt alpha b l := by
      rw [cumAt_after ha hl (lt_of_le_of_lt hl hlx)]
      exact mul_pos (shareAfter_pos hl hlx hb) (cumAt_pos ha (lt_of_le_of_lt hl hlx))
    have h2 := log_nonpos (etaOf_pos hz).le (etaOf_lt_one hz).le
    obtain ⟨s1, s2, -⟩ := shareAfter_spec (r := (x : WithTop ℝ)) hl (WithTop.coe_lt_coe.mpr hlx) hB hBb
    have h3 := log_le_log s1 s2
    show log (dens alpha b x) - log (between alpha b l r) ≤ 1 * (log b - log (shareAfter l B x) - log x)
    rw [one_mul]; linarith
  | running x => exact other x r hls hstop le_rfl
  | failedBy x => exact other l x le_rfl hstop h.2.2.2
  | failedBetween a c => exact other a c hls hstop h.2.2.2.2

/-- An early row, if the hazard at its end is small. -/
lemma Row.early_most (h : row.Legal) (ha : 0 < alpha) (hB : 0 < B) (hBb : B ≤ b) (hq0 : 0 < q) (hq : row.stop = q)
    (hqr : (q : WithTop ℝ) < row.r) (hgr : ∀ r : ℝ, row.r = r → g ≤ log r - log q)
    (hsmall : cumAt alpha b q ≤ exp (-(b * g))) :
    row.logLik alpha b ≤ row.most B b + row.n * (log (8 / 5) - b * g - log (shareAfter row.l B row.r)) := by
  have hb := hB.trans_le hBb
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hl hlr hqr hgr hn
  have hu := cumAt_pos (b := b) ha hq0
  obtain ⟨s1, s2, s3⟩ := shareAfter_spec hl hlr hB hBb
  have hs := log_le_log s1 s2
  have hs0 := log_nonpos s1.le (s2.trans s3)
  -- the hazard at `q` over the share failed by `r`
  have small : log (cumAt alpha b q) - onEnd (fun r => log (1 - exp (-cumAt alpha b r))) r ≤
      log (8 / 5) - b * g := by
    induction r with
    | top =>
      have h1 := log_le_log hu hsmall
      rw [log_exp] at h1
      have h2 : 0 ≤ log (8 / 5) := log_nonneg (by norm_num)
      show log (cumAt alpha b q) - 0 ≤ _
      linarith
    | coe r =>
      have hqr : q < r := WithTop.coe_lt_coe.mp hqr
      have hr : 0 < r := hq0.trans hqr
      have h1 := early_small (v := cumAt alpha b r) hu (cumAt_pos ha hr) (exp_pos (-(b * g))) hsmall (by
        rw [cumAt_ratio ha hq0.le hr]
        refine mul_le_mul_of_nonneg_left ?_ (cumAt_nonneg ha hr.le)
        rw [rpow_def_of_pos (div_pos hq0 hr), log_div hq0.ne' hr.ne', exp_le_exp]
        nlinarith [hgr r rfl])
      rw [log_exp] at h1
      show log (cumAt alpha b q) - log (1 - exp (-cumAt alpha b r)) ≤ _
      linarith
  have other : ∀ a : ℝ, l ≤ a → a < q → log (between alpha b a q) - log (between alpha b l r) ≤
      0 * (log b - log (shareAfter l B a) - log a) + (log (8 / 5) - b * g - log (shareAfter l B r)) := by
    intro a h1 h2
    have h3 := range_le_early ha hb hl h1 h2 hqr.le
    have h4 := logFail_le_log hu
    have h5 : logEarly alpha b q r ≤ log (cumAt alpha b q) - onEnd (fun r => log (1 - exp (-cumAt alpha b r))) r := by
      induction r with
      | top => show _ ≤ _ - (0:ℝ); rw [sub_zero]; exact h4
      | coe r => exact sub_le_sub_right h4 _
    linarith
  unfold Row.most
  rw [← mul_add]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  cases seen with
  | failedAt x =>
    have hx : x = q := WithTop.coe_eq_coe.mp hq
    subst hx
    have hlx : l < x := h.2.2.1
    obtain ⟨t1, t2, t3⟩ := shareAfter_spec (r := (x : WithTop ℝ)) hl (WithTop.coe_lt_coe.mpr hlx) hB hBb
    have t4 := log_nonpos t1.le (t2.trans t3)
    show log (dens alpha b x) - log (between alpha b l r) ≤ 1 * (log b - log (shareAfter l B x) - log x) + _
    rw [exact_logLik ha hb hl hlx h.2.2.2, one_mul]
    have h6 := cumAt_le ha hb hl hlx.le
    have key : onEnd (fun r => log (1 - exp (-cumAt alpha b r))) r + log (shareAfter l b r) ≤
        onEnd (fun r => log (1 - exp (-(cumAt alpha b r - cumAt alpha b l)))) r := by
      induction r with
      | top => show (0:ℝ) + log 1 ≤ 0; simp
      | coe r =>
        have hr : 0 < r := hq0.trans (WithTop.coe_lt_coe.mp hqr)
        have hH := cumAt_pos (b := b) ha hr
        have hsp : 0 < shareAfter l b r := s1.trans_le s2
        show log (1 - exp (-cumAt alpha b r)) + log (shareAfter l b r) ≤ log (1 - exp (-(cumAt alpha b r - cumAt alpha b l)))
        rw [cumAt_after ha hl hr, ← log_mul (fail_pos hH).ne' hsp.ne']
        refine log_le_log (mul_pos (fail_pos hH) hsp) ?_
        have h7 := shareOf_anti (mul_pos hsp hH) (show shareAfter l b r * cumAt alpha b r ≤ cumAt alpha b r by nlinarith)
        rw [div_le_div_iff₀ hH (mul_pos hsp hH)] at h7
        nlinarith [h7]
    linarith
  | running x => exact absurd hqr (by rw [show r = (q : WithTop ℝ) from hq]; exact lt_irrefl _)
  | failedBy x =>
    have hx : x = q := WithTop.coe_eq_coe.mp hq
    subst hx
    exact other l le_rfl h.2.2.1
  | failedBetween a c =>
    have hx : c = q := WithTop.coe_eq_coe.mp hq
    subst hx
    exact other a h.2.2.1 h.2.2.2.1

/-- A late row, if the hazard since its window started is great. -/
lemma Row.late_most (h : row.Legal) (ha : 0 < alpha) (hB : 0 < B) (hBb : B ≤ b) (hp : row.start = p) (hlp : row.l < p) {zeta : ℝ}
    (hz : 2 ≤ zeta) (hlarge : zeta ≤ cumAt alpha b p - cumAt alpha b row.l) :
    row.logLik alpha b ≤ row.most B b - row.n * (zeta - log zeta - 46 / 100) := by
  have hb := hB.trans_le hBb
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hl hlr hn hlp hlarge
  have hz0 : 0 < zeta := by linarith
  have hlz : 0 ≤ log zeta := log_nonneg (by linarith)
  have other : ∀ q : WithTop ℝ, (p : WithTop ℝ) < q → q ≤ r → log (between alpha b p q) - log (between alpha b l r) ≤
      0 * (log b - log (shareAfter l B p) - log p) - (zeta - log zeta - 46 / 100) := by
    intro q h1 h2
    linarith [range_le_late ha hb hl hlp.le h1 h2]
  unfold Row.most
  rw [← mul_sub]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  cases seen with
  | failedAt x =>
    have hx : x = p := hp
    subst hx
    obtain ⟨t1, t2, t3⟩ := shareAfter_spec (r := (x : WithTop ℝ)) hl (WithTop.coe_lt_coe.mpr hlp) hB hBb
    have h1 := exact_le ha hb hl hlp h.2.2.2
    have h2 := log_le_log (etaOf_pos (hz0.trans_le hlarge)) (etaOf_anti hz0 hlarge)
    have h3 : log (etaOf zeta) ≤ log zeta - zeta + 46 / 100 := by
      have e2 : exp zeta - 1 = exp zeta * (1 - exp (-zeta)) := by
        rw [mul_sub, mul_one, ← exp_add]; simp
      unfold etaOf
      rw [log_div hz0.ne' (expm1_pos hz0).ne', e2, log_mul (exp_ne_zero _) (fail_pos hz0).ne', log_exp]
      have h4 := logFail_mono two_pos hz
      have h5 : -(46 / 100) ≤ log (1 - exp (-2)) := by dyadic_interval [prec := 40]
      linarith
    have h6 := log_le_log t1 t2
    show log (dens alpha b x) - log (between alpha b l r) ≤ 1 * (log b - log (shareAfter l B x) - log x) - _
    linarith
  | running x =>
    have hx : x = p := hp
    subst hx
    exact other r hstop le_rfl
  | failedBy x =>
    have hx : l = p := hp
    exact absurd hlp (by rw [hx]; exact lt_irrefl _)
  | failedBetween a c =>
    have hx : a = p := hp
    subst hx
    exact other c hstop h.2.2.2.2

end Large

lemma sumRows_add (rows : List Row) (F G : Row → ℝ) : (sumRows rows fun row => F row + G row) = sumRows rows F + sumRows rows G := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rs ih => simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢; rw [ih]; ring

lemma sumRows_mul (rows : List Row) (F : Row → ℝ) (c : ℝ) : (sumRows rows fun row => F row * c) = sumRows rows F * c := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rs ih => simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢; rw [ih]; ring

open Classical in
/-- **Theorem 11 (c): large shapes, with failures at known ages.** `E` are rows whose ranges, or known ages, end at the same `q` and before their
windows; `F` are rows whose ranges, or known ages, start at the same `p` and later than their windows; and `q < p`. The sums below are

* `N`, the weight of the failures at known ages, and `nE`, `nF`, the weights of `E` and `F`;
* `C`, that is `N log B` less the logs of the shares `1 - (l / x) ^ B` and of the ages `x`, over the failures at known ages.

`2 G` is the distance from `q` to `p` in the log of the age, `g` is at most `G / 2` and at most the distance from `q` to the end of any window of `E`, and
`zeta` is `κ exp (3 B G / 2)`, with `κ` at most `1 - (l / p) ^ B` for each row of `F`. If `B g nE > N`, `zeta ≥ 2` and `3 / 2 B G (zeta - 1) nF > N`, no Weibull
with a shape from `B` on is above the larger of the two bounds. -/
theorem ceiling_large_shapes {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {q p B G g κ zeta : ℝ} {E F : Row → Prop} (hB : 0 < B)
    (hq : 0 < q) (hqp : q < p) (hG : G = (log p - log q) / 2)
    (hE : ∀ row ∈ rows, E row → row.stop = q ∧ (q : WithTop ℝ) < row.r)
    (hF : ∀ row ∈ rows, F row → row.start = p ∧ row.l < p)
    (hg : g ≤ G / 2) (hgE : ∀ row ∈ rows, E row → ∀ r : ℝ, row.r = r → g ≤ log r - log q)
    (hκ : ∀ row ∈ rows, F row → κ ≤ shareAfter row.l B p) (hzeta : zeta = κ * exp (3 / 2 * B * G))
    {N nE nF C : ℝ} (hN : N = sumRows rows fun row => row.n * row.exact)
    (hnE : nE = sumRows rows fun row => if E row then row.n else 0) (hnF : nF = sumRows rows fun row => if F row then row.n else 0)
    (hC : C = N * log B - sumRows rows fun row => row.n * row.exact * (log (shareAfter row.l B row.aliveAt) + log row.aliveAt))
    (c1 : N < B * g * nE) (c2 : 2 ≤ zeta) (c3 : N < 3 / 2 * B * G * (zeta - 1) * nF) :
    ∀ b, B ≤ b → ∀ alpha, 0 < alpha → logLik rows alpha b ≤
      max (C + sumRows rows fun row => if E row then row.n * (log (8 / 5) - B * g - log (shareAfter row.l B row.r)) else 0)
        (C - nF * (zeta - log zeta - 46 / 100)) := by
  intro b hBb alpha ha
  have hb := hB.trans_le hBb
  have hp : 0 < p := hq.trans hqp
  have hG0 : 0 < G := by rw [hG]; linarith [log_lt_log hq hqp]
  have hκ0 : 0 < κ := by
    by_contra hcon
    have := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp hcon) (exp_pos (3 / 2 * B * G)).le
    linarith
  have hN0 : 0 ≤ N := by
    rw [hN]
    refine List.sum_nonneg fun x hx => ?_
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    have := (Row.parts (h row hr)).1
    have h1 : 0 ≤ row.exact := by unfold Row.exact; split <;> norm_num
    positivity
  have weight : ∀ P : Row → Prop, 0 ≤ sumRows rows fun row => if P row then row.n else 0 := by
    intro P
    refine List.sum_nonneg fun x hx => ?_
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
    have := (Row.parts (h row hr)).1
    split_ifs
    · exact this.le
    · exact le_rfl
  have hnE0 : 0 ≤ nE := hnE ▸ weight E
  have hnF0 : 0 ≤ nF := hnF ▸ weight F
  -- `N log b` against `N log B`
  have hlog : N * log b ≤ N * log B + N * (b - B) / B := by
    have h1 := log_le_sub_one_of_pos (div_pos hb hB)
    rw [log_div hb.ne' hB.ne'] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 hN0
    have : N * (b / B - 1) = N * (b - B) / B := by field_simp
    linarith
  have hd : 0 ≤ (b - B) / B := div_nonneg (sub_nonneg.mpr hBb) hB.le
  have hmost : (sumRows rows fun row => row.most B b) = N * log b + (C - N * log B) := by
    have e1 : (sumRows rows fun row => row.most B b) = sumRows rows fun row => row.n * row.exact * log b +
        row.n * row.exact * (log (shareAfter row.l B row.aliveAt) + log row.aliveAt) * (-1) :=
      sumRows_congr fun row _ => by unfold Row.most; ring
    rw [e1, sumRows_add, sumRows_mul, sumRows_mul, ← hN, hC]; ring
  -- the hazard at the middle of `q` and `p`
  have eq : cumAt alpha b q = cumAt alpha b p * exp (-(2 * b * G)) := by
    rw [cumAt_ratio ha hq.le hp, rpow_def_of_pos (div_pos hq hp), log_div hq.ne' hp.ne', hG]; ring_nf
  rcases le_total (cumAt alpha b q) (exp (-(b * G / 2))) with hsmall | hlarge
  · refine le_trans ?_ (le_max_left _ _)
    have hsm : cumAt alpha b q ≤ exp (-(b * g)) := hsmall.trans (exp_le_exp.mpr (by nlinarith))
    have h1 : logLik rows alpha b ≤ sumRows rows fun row => row.most B b +
        (if E row then row.n * (log (8 / 5) - b * g - log (shareAfter row.l B row.r)) else 0) := by
      refine sumRows_le fun row hr => ?_
      split_ifs with hEr
      · exact Row.early_most (h row hr) ha hB hBb hq (hE row hr hEr).1 (hE row hr hEr).2 (hgE row hr hEr) hsm
      · rw [add_zero]; exact Row.le_most (h row hr) ha hB hBb
    have h2 : (sumRows rows fun row => if E row then row.n * (log (8 / 5) - b * g - log (shareAfter row.l B row.r)) else 0) =
        (sumRows rows fun row => if E row then row.n * (log (8 / 5) - B * g - log (shareAfter row.l B row.r)) else 0) +
          nE * (-((b - B) * g)) := by
      rw [hnE, ← sumRows_mul, ← sumRows_add]
      refine sumRows_congr fun row _ => ?_
      split_ifs <;> ring
    rw [sumRows_add, hmost, h2] at h1
    have h3 := mul_le_mul_of_nonneg_right c1.le hd
    have e3 : B * g * nE * ((b - B) / B) = nE * ((b - B) * g) := by field_simp
    have e4 : N * ((b - B) / B) = N * (b - B) / B := by ring
    linarith
  · refine le_trans ?_ (le_max_right _ _)
    set t := 3 / 2 * G * (b - B) with ht
    have ht0 : 0 ≤ t := mul_nonneg (by positivity) (sub_nonneg.mpr hBb)
    set zb := zeta * exp t with hzb
    have ezb : zb = κ * exp (3 / 2 * b * G) := by
      rw [hzb, hzeta, mul_assoc, ← exp_add, ht]; ring_nf
    have hz0 : 0 < zeta := by linarith
    have h2z : 2 ≤ zb := by
      have := one_le_exp ht0
      nlinarith
    have hPp : exp (3 / 2 * b * G) ≤ cumAt alpha b p := by
      have h1 := mul_le_mul_of_nonneg_right hlarge (exp_pos (2 * b * G)).le
      have e1 : exp (-(2 * b * G)) * exp (2 * b * G) = 1 := by rw [← exp_add]; simp
      have e2 : exp (-(b * G / 2)) * exp (2 * b * G) = exp (3 / 2 * b * G) := by rw [← exp_add]; ring_nf
      rwa [eq, mul_assoc (cumAt alpha b p), e1, e2, mul_one] at h1
    have h1 : logLik rows alpha b ≤ sumRows rows fun row => row.most B b +
        (if F row then row.n else 0) * (-(zb - log zb - 46 / 100)) := by
      refine sumRows_le fun row hr => ?_
      split_ifs with hFr
      · obtain ⟨f1, f2⟩ := hF row hr hFr
        have hl := (Row.parts (h row hr)).2.1
        have h3 := Row.late_most (h row hr) ha hB hBb f1 f2 h2z (by
          rw [ezb, cumAt_after ha hl hp]
          obtain ⟨s1, s2, -⟩ := shareAfter_spec (r := (p : WithTop ℝ)) hl (WithTop.coe_lt_coe.mpr f2) hB hBb
          exact mul_le_mul ((hκ row hr hFr).trans s2) hPp (exp_pos _).le (s1.trans_le s2).le)
        linarith
      · rw [zero_mul, add_zero]; exact Row.le_most (h row hr) ha hB hBb
    rw [sumRows_add, hmost, sumRows_mul, ← hnF] at h1
    -- `zeta - log zeta` rises fast enough
    have h4 : log zb = log zeta + t := by rw [hzb, log_mul hz0.ne' (exp_ne_zero _), log_exp]
    have h5 : (zeta - 1) * t ≤ zb - zeta - t := by
      have := add_one_le_exp t
      have h6 := mul_le_mul_of_nonneg_left this hz0.le
      rw [hzb]; linarith
    have h6 := mul_le_mul_of_nonneg_left h5 hnF0
    have h7 := mul_le_mul_of_nonneg_right c3.le hd
    have e3 : 3 / 2 * B * G * (zeta - 1) * nF * ((b - B) / B) = nF * ((zeta - 1) * t) := by rw [ht]; field_simp
    have e4 : N * ((b - B) / B) = N * (b - B) / B := by ring
    rw [h4] at h1
    nlinarith [h1, h6, h7, hlog]

/-- **The walk.** Nothing is above `v` at the shapes up to the first end, on the strips between the ends, and from the last end on: then no
Weibull at all is above `v`. -/
theorem walk_covers {rows : List Row} {v : ℝ} (ends : ℕ → ℝ) (n : ℕ)
    (h0 : ∀ b, 0 < b → b ≤ ends 0 → ∀ alpha, 0 < alpha → logLik rows alpha b ≤ v)
    (h : ∀ i < n, ∀ b ∈ Icc (ends i) (ends (i + 1)), ∀ alpha, 0 < alpha → logLik rows alpha b ≤ v)
    (h1 : ∀ b, ends n ≤ b → ∀ alpha, 0 < alpha → logLik rows alpha b ≤ v) :
    ∀ alpha b, 0 < alpha → 0 < b → logLik rows alpha b ≤ v := by
  intro alpha b ha hb
  by_cases c0 : b ≤ ends 0
  · exact h0 b hb c0 alpha ha
  by_cases c1 : ends n ≤ b
  · exact h1 b c1 alpha ha
  · exact strips_cover (P := fun b => ∀ alpha, 0 < alpha → logLik rows alpha b ≤ v) ends n h b (not_le.mp c0).le
      (not_le.mp c1) alpha ha

end Surpyval

#print axioms Surpyval.worse_legal
#print axioms Surpyval.ceiling_from_worse_rows
#print axioms Surpyval.ceiling_large_shapes
#print axioms Surpyval.walk_covers
