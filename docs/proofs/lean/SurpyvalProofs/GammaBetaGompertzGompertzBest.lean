import SurpyvalProofs.GammaBetaGompertzGompertzWays
import SurpyvalProofs.GammaBetaGompertzGammaOneSided

/-!
# When there is a best Gompertz

Theorem 3 of `docs/proofs/gamma_beta_gompertz.rst`: any number as the shape, rows of every kind without truncation.

* `gompertz_best_iff_apart`: (i), with an exact failure or a range with two ends: a best answer exactly when no age explains every row.
* `gompertz_one_sided_level`: (ii), rows that are all one-sided: exactly when some member is at least level with `E`.
* `gompertz_one_sided_young`: there is one if the share found failed at the youngest age is below `p̂`. `gompertz_one_sided_none`: there is none if the share up to an age is never below `p̂`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzGompertz

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzInvGauss GammaBetaGompertzOneSided

variable {b r t x y s θ : ℝ} {rows : List Row}

/-! ## The log-likelihood has no jumps -/

lemma unit_continuous (x : ℝ) : Continuous fun s => unitHaz s x := by
  have e : (fun s => unitHaz s x) = fun s => ∫ u in (0 : ℝ)..x, exp (s * u) := by
    funext s
    have := intervalIntegral.integral_eq_sub_of_hasDerivAt (f := gompHaz s 1) (f' := fun u => 1 * exp (s * u)) (a := 0) (b := x) (fun u _ => haz_slope s 1 u) (Continuous.intervalIntegrable (by fun_prop) _ _)
    rw [haz_zero, sub_zero] at this
    simp only [one_mul] at this
    exact this.symm
  rw [e]
  exact intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (by fun_prop) 0 x

lemma surv_continuous (x : ℝ) : Continuous fun p : ℝ × ℝ => gompSurv p.1 (exp p.2) x := by
  have e : (fun p : ℝ × ℝ => gompSurv p.1 (exp p.2) x) = fun p => exp (-(exp p.2 * unitHaz p.1 x)) := by funext p; unfold gompSurv; rw [haz_scale]
  have := (unit_continuous x).comp (continuous_fst (X := ℝ) (Y := ℝ))
  have : Continuous fun p : ℝ × ℝ => unitHaz p.1 x := this
  rw [e]; fun_prop

lemma dens_continuous (x : ℝ) : Continuous fun p : ℝ × ℝ => gompDens p.1 (exp p.2) x := by
  have := surv_continuous x
  unfold gompSurv at this
  unfold gompDens; fun_prop

lemma seen_pos {row : Row} (h : row.Plain) (s : ℝ) (hr : 0 < r) : 0 < lawSeen (gompDens s r) (gompSurv s r) row :=
  inAges_pos gompertz_family (s, ⟨r, hr⟩) (inAges_all (rows := [row]) (fun q hq => by rw [List.mem_singleton.1 hq]; exact h) row (by simp))

lemma gLik_continuous (h : ∀ row ∈ rows, row.Plain) : Continuous (gLik rows) := by
  rw [funext fun p => gLik_sum h p]
  induction rows with
  | nil => simpa using continuous_const
  | cons row rest ih =>
    simp only [List.map_cons, List.sum_cons]
    refine (continuous_const.mul ?_).add (ih fun q hq => h q (by simp [hq]))
    have hp := h row (by simp)
    have pos : ∀ p : ℝ × ℝ, lawSeen (gompDens p.1 (exp p.2)) (gompSurv p.1 (exp p.2)) row ≠ 0 := fun p => (seen_pos hp p.1 (exp_pos _)).ne'
    change Continuous fun p : ℝ × ℝ => log (lawSeen (gompDens p.1 (exp p.2)) (gompSurv p.1 (exp p.2)) row)
    refine Continuous.log ?_ pos
    obtain ⟨seen, l, w, n⟩ := row
    obtain ⟨-, ⟨rfl, rfl⟩, -⟩ := hp
    cases seen with
    | failedAt x => exact dens_continuous x
    | running x => exact surv_continuous x
    | failedBy x => exact (surv_continuous 0).sub (surv_continuous x)
    | failedBetween a b => exact (surv_continuous a).sub (surv_continuous b)

/-! ## Shapes going to minus infinity -/

/-- For a shape far below 0 the hazard has added up to nearly all it ever will. -/
lemma haz_bounded {q Z : ℝ} (hq : 0 < q) : ∃ S : ℝ, 0 < S ∧ ∀ s r : ℝ, s ≤ -S → 0 < r → gompHaz s r q ≤ Z → r / -s ≤ 2 * Z ∧ ∀ x, gompHaz s r x = r / -s * (1 - exp (s * x)) := by
  refine ⟨log 2 / q, by positivity, fun s r hs hr hZ => ?_⟩
  have l2 : 0 < log 2 / q := by positivity
  have s0 : s < 0 := by linarith
  have form : ∀ x, gompHaz s r x = r / -s * (1 - exp (s * x)) := fun x => by
    unfold gompHaz; rw [ite_eq_right s0.ne]; field_simp; ring
  have half : exp (s * q) ≤ 1 / 2 := by
    have : s * q ≤ -log 2 := by
      have := mul_le_mul_of_nonneg_right hs hq.le
      rwa [neg_mul, div_mul_cancel₀ _ hq.ne'] at this
    calc exp (s * q) ≤ exp (-log 2) := exp_le_exp.2 this
      _ = 1 / 2 := by rw [exp_neg, exp_log two_pos]; norm_num
  have p : 0 < r / -s := div_pos hr (by linarith)
  rw [form q] at hZ
  exact ⟨by nlinarith, form⟩

lemma exp_vanish (hx : 0 < x) (C : ℝ) {η : ℝ} (hη : 0 < η) : ∃ S : ℝ, ∀ s ≤ -S, C * exp (s * x) < η := by
  have l : Tendsto (fun s : ℝ => C * exp (s * x)) atBot (𝓝 0) := by
    simpa using (tendsto_exp_atBot.comp (tendsto_id.atBot_mul_const hx)).const_mul C
  obtain ⟨S, hS⟩ := eventually_atBot.1 (l.eventually (gt_mem_nhds hη))
  exact ⟨-S, fun s hs => hS s (by linarith)⟩

/-- An exact failure, or a range with two ends, gets as unlikely as wanted. -/
lemma two_ended_falls {row : Row} (h : row.Plain) (h2 : row.TwoEnded) {q Z : ℝ} (hq : 0 < q) (hZ : 0 < Z) (M : ℝ) : ∃ S : ℝ, ∀ s θ : ℝ, s ≤ -S → gompHaz s (exp θ) q ≤ Z → term row s (exp θ) < M := by
  obtain ⟨S, S0, hS⟩ := haz_bounded (Z := Z) hq
  obtain ⟨⟨-, -, hl⟩, ⟨h0, h1⟩, -⟩ := h
  obtain ⟨seen, l, w, n⟩ := row
  simp only at h0 h1; subst h0 h1
  rcases h2 with ⟨x, e⟩ | ⟨a, b, e, ha⟩
  · simp only at e; subst e
    have hx : 0 < x := hl.1
    -- the hazard over what it has added up to is `|s| / (e^{|s| x} - 1)`, at most `x⁻¹ e^{s x / 2}`
    obtain ⟨S', hS'⟩ := exp_vanish (by positivity : 0 < x / 2) (4 / x) (exp_pos M)
    refine ⟨max (max S S') (log 2 / x), fun s θ hs hz => ?_⟩
    have s1 : s ≤ -S' := by linarith [le_max_left (max S S') (log 2 / x), le_max_right S S']
    have s2 : s ≤ -(log 2 / x) := by linarith [le_max_right (max S S') (log 2 / x)]
    have l2 : 0 < log 2 / x := by positivity
    have s0 : s < 0 := by linarith
    have r0 := exp_pos θ
    have u := unit_pos s hx
    change log (gompDens s (exp θ) x) < M
    rw [exact_term r0 hx]
    have H := haz_pos (s := s) r0 hx
    have a1 := log_le_sub_one_of_pos H
    have half : exp (s * x) ≤ 1 / 2 := by
      have : s * x ≤ -log 2 := by
        have := mul_le_mul_of_nonneg_right s2 hx.le
        rwa [neg_mul, div_mul_cancel₀ _ hx.ne'] at this
      calc exp (s * x) ≤ exp (-log 2) := exp_le_exp.2 this
        _ = 1 / 2 := by rw [exp_neg, exp_log two_pos]; norm_num
    have e := unit_eq s x
    have k1 : exp (s * x) / unitHaz s x ≤ 2 * -s * exp (s * x) := by
      rw [div_le_iff₀ u]
      have : 2 * -s * exp (s * x) * unitHaz s x = 2 * exp (s * x) * (1 - exp (s * x)) := by linear_combination (-2 * exp (s * x)) * e
      rw [this]; nlinarith [exp_pos (s * x)]
    have k2 : 2 * -s * exp (s * x) ≤ 4 / x * exp (s * (x / 2)) := by
      have a := add_one_le_exp (-(s * (x / 2)))
      have b : exp (s * x) = exp (s * (x / 2)) * exp (s * (x / 2)) := by rw [← exp_add]; congr 1; ring
      have c : exp (-(s * (x / 2))) * exp (s * (x / 2)) = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
      have p := exp_pos (s * (x / 2))
      have k : -(s * (x / 2)) * exp (s * (x / 2)) ≤ 1 := by nlinarith
      rw [b, div_mul_eq_mul_div, le_div_iff₀ hx]
      nlinarith
    have a2 : log (exp (s * x) / unitHaz s x) < M := by
      rw [log_lt_iff_lt_exp (div_pos (exp_pos _) u)]
      exact (k1.trans k2).trans_lt (hS' s s1)
    linarith
  · simp only at e; subst e
    obtain ⟨S', hS'⟩ := exp_vanish ha (2 * Z) (exp_pos M)
    refine ⟨max S S', fun s θ hs hz => ?_⟩
    have r0 := exp_pos θ
    obtain ⟨g1, g2⟩ := hS s (exp θ) (by linarith [le_max_left S S']) r0 hz
    obtain ⟨p, -, -, d⟩ := range_term (s := s) r0 ha.le hl.2.1
    change log (gompSurv s (exp θ) a - gompSurv s (exp θ) b) < M
    rw [log_lt_iff_lt_exp p]
    refine d.trans_lt (lt_of_le_of_lt ?_ (hS' s (by linarith [le_max_right S S'])))
    rw [g2 a, g2 b]
    have q1 := exp_pos (s * a)
    have q2 := exp_pos (s * b)
    have s0 : s < 0 := by linarith [le_max_left S S']
    have : 0 < exp θ / -s := div_pos r0 (by linarith)
    nlinarith

/-- **Theorem 3 (i)** of gamma_beta_gompertz.rst, the ways out: outside some closed and bounded set of the shape and the log of the rate the log-likelihood is below any number. -/
theorem gompertz_ways_apart (h : ∀ row ∈ rows, row.Plain) (htwo : ∃ row ∈ rows, row.TwoEnded) (hno : ¬OneAgeExplains rows) (e : ℝ) : ∃ K ⊆ (univ : Set (ℝ × ℝ)), IsCompact K ∧ ∀ p ∈ univ, p ∉ K → gLik rows p < e := by
  classical
  refine gompertz_ways h hno fun q Z hq => ?_
  obtain ⟨T, hT, two⟩ := htwo
  obtain ⟨C, hC, k⟩ := common_most h
  set N := (rows.map fun row => row.n).sum with hN
  have nT := (h T hT).1.1
  by_cases hZ : 0 < Z
  · obtain ⟨S, hS⟩ := two_ended_falls (h T hT) two hq hZ ((e - N * log C) / T.n)
    refine ⟨max S 0, fun s θ hs hz => ?_⟩
    have s0 : s ≤ 0 := by linarith [le_max_right S 0]
    have t := hS s θ (by linarith [le_max_left S 0]) hz
    rw [lt_div_iff₀ nT] at t
    have l0 := log_nonneg hC
    have m : ∀ row ∈ rows, row.n * term row s (exp θ) ≤ row.n * log C := fun row hr => by
      have := (k row hr s (exp θ) (exp_pos θ)).1
      rw [max_eq_right s0, zero_add] at this
      exact mul_le_mul_of_nonneg_left this (h row hr).1.1.le
    rw [gLik_sum h]
    have split : ∀ f : Row → ℝ, (rows.map f).sum = f T + ((rows.erase T).map f).sum := fun f => by
      rw [((List.perm_cons_erase hT).map f).sum_eq, List.map_cons, List.sum_cons]
    have a1 := split fun row => row.n * term row s (exp θ)
    have a2 := split fun row => row.n * log C
    have a3 : ((rows.erase T).map fun row => row.n * term row s (exp θ)).sum ≤ ((rows.erase T).map fun row => row.n * log C).sum := List.sum_le_sum fun row hr => m row (List.mem_of_mem_erase hr)
    have a4 : (rows.map fun row => row.n * log C).sum = N * log C := List.sum_map_mul_right ..
    have a5 : 0 ≤ T.n * log C := mul_nonneg nT.le l0
    linarith
  · exact ⟨0, fun s θ _ hz => absurd (haz_pos (s := s) (exp_pos θ) hq) (not_lt.2 (hz.trans (not_lt.1 hZ)))⟩

lemma best_same : (∃ b r, 0 < r ∧ ∀ b' r', 0 < r' → lawLogLik (gompDens b' r') (gompSurv b' r') rows ≤ lawLogLik (gompDens b r) (gompSurv b r) rows) ↔ ∃ p ∈ (univ : Set (ℝ × ℝ)), ∀ p' ∈ (univ : Set (ℝ × ℝ)), gLik rows p' ≤ gLik rows p := by
  constructor
  · rintro ⟨b, r, hr, best⟩
    refine ⟨(b, log r), mem_univ _, fun p' _ => ?_⟩
    have := best p'.1 (exp p'.2) (exp_pos _)
    unfold gLik; simpa only [exp_log hr] using this
  · rintro ⟨p, -, best⟩
    refine ⟨p.1, exp p.2, exp_pos _, fun b' r' hr => ?_⟩
    have := best (b', log r') (mem_univ _)
    unfold gLik at this
    simpa only [exp_log hr] using this

/-- **Theorem 3 (i)** of gamma_beta_gompertz.rst. Rows of every kind without truncation, one of them an exact failure or a range with two ends: there is a best Gompertz, with any number as its shape, exactly when no age explains every row. -/
theorem gompertz_best_iff_apart (h : ∀ row ∈ rows, row.Plain) (htwo : ∃ row ∈ rows, row.TwoEnded) :
    (∃ b r, 0 < r ∧ ∀ b' r', 0 < r' → lawLogLik (gompDens b' r') (gompSurv b' r') rows ≤ lawLogLik (gompDens b r) (gompSurv b r) rows) ↔ ¬OneAgeExplains rows := by
  constructor
  · rintro ⟨b, r, hr, best⟩ ⟨t, ht, he⟩
    obtain ⟨row, hrow, h2⟩ := htwo
    obtain ⟨b₁, r₁, h1, lt⟩ := gompertz_none_explained h ht he ⟨row, hrow, GammaBetaGompertzGamma.not_oneSided (h row hrow) h2 t⟩ b hr
    exact absurd (best b₁ r₁ h1) (not_le.2 lt)
  · intro hno
    exact best_same.2 (top_of_ways (z := (0, 0)) (gLik_continuous h).continuousOn (mem_univ _) (gompertz_ways_apart h htwo hno))

/-! ## Rows that are all one-sided -/

lemma lik_eq (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (p : ℝ × ℝ) : gLik rows p = markLik (marks (Ioi 0) rows) fun x => 1 - gompSurv p.1 (exp p.2) x :=
  lik_marks gompertz_family (inAges_all h) hs (p.1, ⟨exp p.2, exp_pos _⟩)

lemma chances (s : ℝ) (hr : 0 < r) (hx : 0 < x) : 0 < 1 - gompSurv s r x ∧ 1 - gompSurv s r x < 1 := by
  have H := haz_pos (s := s) hr hx
  have a : gompSurv s r x < 1 := exp_lt_one_iff.2 (by linarith)
  have b : 0 < gompSurv s r x := exp_pos _
  constructor <;> linarith

lemma crossed_of (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (hno : ¬OneAgeExplains rows) : Crossed (marks (Ioi 0) rows) :=
  marks_crossed ordConnected_Ioi ⟨1, mem_Ioi.2 one_pos⟩ (inAges_all h) hs hno

/-- Outside a closed and bounded set of the shape and the log of the rate the log-likelihood of one-sided rows is below any number above `E`. -/
lemma gompertz_ways_flat (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (hno : ¬OneAgeExplains rows) (e : ℝ) (he : flatLik (marks (Ioi 0) rows) < e) :
    ∃ K ⊆ (univ : Set (ℝ × ℝ)), IsCompact K ∧ ∀ p ∈ univ, p ∉ K → gLik rows p < e := by
  have fair := marks_fair (inAges_all h)
  have c := crossed_of h hs hno
  have mem := marks_in (inAges_all h) hs
  obtain ⟨f0, r0, -, -⟩ := share_in fair c
  obtain ⟨q₁, hq₁, first⟩ := first_age c
  have x0 : 0 < q₁.1 := mem _ hq₁
  refine gompertz_ways h hno fun q Z hq => ?_
  by_cases hZ : 0 < Z
  · obtain ⟨S, S0, hS⟩ := haz_bounded (Z := Z) hq
    set W := fails (marks (Ioi 0) rows) + runs (marks (Ioi 0) rows)
    have W0 : 0 < W := by positivity
    obtain ⟨S', hS'⟩ := exp_vanish x0 (W * (2 * Z)) (by linarith : 0 < e - flatLik (marks (Ioi 0) rows))
    refine ⟨max S S', fun s θ hs' hz => ?_⟩
    have t0 := exp_pos θ
    have s1 : s ≤ -S := by linarith [le_max_left S S']
    obtain ⟨g1, g2⟩ := hS s (exp θ) s1 t0 hz
    have g0 : 0 < exp θ / -s := div_pos t0 (by linarith)
    have k := nearly_flat fair c (F := fun x => 1 - gompSurv s (exp θ) x) (fun q hq => chances s t0 (mem q hq)) (η := 2 * Z * exp (s * q₁.1)) (by positivity) fun q hq r hr => by
      rcases lt_or_ge r.1 q.1 with o | o
      · obtain ⟨-, -, -, d⟩ := range_term (s := s) t0 (le_of_lt (mem r hr)) o
        rw [g2, g2] at d
        have e1 : exp (s * r.1) ≤ exp (s * q₁.1) := exp_le_exp.2 (mul_le_mul_of_nonpos_left (first r hr) (by linarith))
        have e2 := exp_pos (s * q.1)
        have e3 := mul_le_mul g1 e1 (exp_pos _).le (by positivity)
        nlinarith
      · have : gompSurv s (exp θ) r.1 ≤ gompSurv s (exp θ) q.1 := exp_le_exp.2 (neg_le_neg ((haz_mono t0).monotone o))
        have : 0 ≤ 2 * Z * exp (s * q₁.1) := by positivity
        linarith
    rw [lik_eq h hs]
    have := hS' s (by linarith [le_max_right S S'])
    refine k.trans_lt ?_
    linarith
  · exact ⟨0, fun s θ _ hz => absurd (haz_pos (s := s) (exp_pos θ) hq) (not_lt.2 (hz.trans (not_lt.1 hZ)))⟩

open Classical in
/-- Gompertz laws with shapes going to minus infinity, by which the share `p̂` ever fails: they spread out flat, and the youngest age is the one at which the most is still to come. -/
lemma gompertz_flattens {Q : List Mark} (h : Fair Q) (c : Crossed Q) (mem : ∀ q ∈ Q, 0 < q.1) {t : ℝ} (ht : ∃ q ∈ Q, q.1 = t) (young : ∀ q ∈ Q, t ≤ q.1) :
    Flattens (univ : Set (ℝ × ℝ)) (fun p x => 1 - gompSurv p.1 (exp p.2) x) Q fun x => if x = t then -1 else 0 := by
  obtain ⟨-, -, p0, p1⟩ := share_in h c
  have t0 : 0 < t := by obtain ⟨q, hq, e⟩ := ht; rw [← e]; exact mem q hq
  set Λ := -log (1 - share Q) with hΛ
  have L0 : 0 < Λ := by have := log_neg (by linarith : 0 < 1 - share Q) (by linarith); linarith
  have q0 : 0 < 1 - share Q := by linarith
  have w0 : ∀ x : ℝ, 0 < x → Tendsto (fun s : ℝ => Λ * exp (s * x)) atBot (𝓝 0) := fun x hx => by
    simpa using (tendsto_exp_atBot.comp (tendsto_id.atBot_mul_const hx)).const_mul Λ
  refine flattens_of (l := atBot) (m := fun s : ℝ => (s, log (Λ * -s))) (ε := fun s => (1 - share Q) * (Λ * exp (s * t))) (Eventually.of_forall fun _ => mem_univ _) (Eventually.of_forall fun s => by positivity)
    (by simpa using (w0 t t0).const_mul (1 - share Q)) fun q hq => ?_
  have hx := mem q hq
  -- the ratio, between two that have the limit
  have form : ∀ s : ℝ, s < 0 → -(exp (Λ * exp (s * q.1)) * exp (s * (q.1 - t))) ≤ (1 - gompSurv s (exp (log (Λ * -s))) q.1 - share Q) / ((1 - share Q) * (Λ * exp (s * t))) ∧
      (1 - gompSurv s (exp (log (Λ * -s))) q.1 - share Q) / ((1 - share Q) * (Λ * exp (s * t))) ≤ -exp (s * (q.1 - t)) := fun s hs => by
    have s1 : 0 < -s := by linarith
    have r0 : 0 < Λ * -s := by positivity
    rw [exp_log r0]
    have e1 : gompSurv s (Λ * -s) q.1 = (1 - share Q) * exp (Λ * exp (s * q.1)) := by
      have : gompHaz s (Λ * -s) q.1 = Λ - Λ * exp (s * q.1) := by have := hs.ne; unfold gompHaz; rw [ite_eq_right hs.ne]; field_simp; ring
      unfold gompSurv
      rw [this, show -(Λ - Λ * exp (s * q.1)) = log (1 - share Q) + Λ * exp (s * q.1) by rw [hΛ]; ring, exp_add, exp_log q0]
    have e2 : exp (s * (q.1 - t)) * exp (s * t) = exp (s * q.1) := by rw [← exp_add]; congr 1; ring
    set w := Λ * exp (s * q.1) with hw
    have w1 : 0 < w := by positivity
    have e3 : exp (s * (q.1 - t)) * ((1 - share Q) * (Λ * exp (s * t))) = (1 - share Q) * w := by rw [hw, ← e2]; ring
    have a1 := add_one_le_exp w
    have a2 := mul_le_mul_of_nonneg_right (add_one_le_exp (-w)) (exp_pos w).le
    rw [← exp_add, neg_add_cancel, exp_zero] at a2
    rw [e1, le_div_iff₀ (by positivity), div_le_iff₀ (by positivity)]
    constructor
    · rw [neg_mul, mul_assoc, e3]; nlinarith
    · rw [neg_mul, e3]; nlinarith
  have k : Tendsto (fun s : ℝ => exp (s * (q.1 - t))) atBot (𝓝 (if q.1 = t then 1 else 0)) := by
    split_ifs with e
    · rw [e]; simpa using tendsto_const_nhds
    · exact tendsto_exp_atBot.comp (tendsto_id.atBot_mul_const (sub_pos.2 (lt_of_le_of_ne (young q hq) (Ne.symm e))))
  have k2 : Tendsto (fun s : ℝ => exp (Λ * exp (s * q.1)) * exp (s * (q.1 - t))) atBot (𝓝 (if q.1 = t then 1 else 0)) := by
    simpa using (w0 q.1 hx).rexp.mul k
  have e : (if q.1 = t then (-1 : ℝ) else 0) = -(if q.1 = t then 1 else 0) := by split_ifs <;> simp
  rw [e]
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' k2.neg k.neg (by filter_upwards [eventually_lt_atBot 0] with s hs using (form s hs).1) (by filter_upwards [eventually_lt_atBot 0] with s hs using (form s hs).2)

/-- **Theorem 3 (ii)** of gamma_beta_gompertz.rst. Every row says only on which side of an age its unit failed, and no age explains every row. There is a best Gompertz exactly when some member has a log-likelihood of at least `E`. -/
theorem gompertz_one_sided_level (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (hno : ¬OneAgeExplains rows) :
    (∃ b r, 0 < r ∧ ∀ b' r', 0 < r' → lawLogLik (gompDens b' r') (gompSurv b' r') rows ≤ lawLogLik (gompDens b r) (gompSurv b r) rows) ↔ ∃ b r, 0 < r ∧ flatLik (marks (Ioi 0) rows) ≤ lawLogLik (gompDens b r) (gompSurv b r) rows := by
  have fair := marks_fair (inAges_all h)
  have c := crossed_of h hs hno
  obtain ⟨q₁, hq₁, first⟩ := first_age c
  have f := gompertz_flattens fair c (marks_in (inAges_all h) hs) ⟨q₁, hq₁, rfl⟩ first
  have level := best_iff_level (U := (univ : Set (ℝ × ℝ))) (G := fun p x => 1 - gompSurv p.1 (exp p.2) x) fair c f (by
    have := (gLik_continuous h).continuousOn (s := univ); rwa [funext (lik_eq h hs)] at this) (fun e he => by
    obtain ⟨K, h1, h2, h3⟩ := gompertz_ways_flat h hs hno e he
    exact ⟨K, h1, h2, fun p hp hn => by rw [← lik_eq h hs]; exact h3 p hp hn⟩)
  simp only [← lik_eq h hs] at level
  rw [best_same, level]
  constructor
  · rintro ⟨p, -, k⟩; exact ⟨p.1, exp p.2, exp_pos _, k⟩
  · rintro ⟨b, r, hr, k⟩; exact ⟨(b, log r), mem_univ _, by unfold gLik; simpa only [exp_log hr] using k⟩

open Classical in
/-- **Theorem 3 (ii)** of gamma_beta_gompertz.rst: there is a best Gompertz if the share found failed at the youngest age `t` of the rows is below the share `p̂` found failed of all. -/
theorem gompertz_one_sided_young (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (hno : ¬OneAgeExplains rows) {t : ℝ} (ht : ∃ q ∈ marks (Ioi 0) rows, q.1 = t) (young : ∀ q ∈ marks (Ioi 0) rows, t ≤ q.1)
    (few : ((marks (Ioi 0) rows).map fun q => if q.1 = t then q.2.1 else 0).sum < share (marks (Ioi 0) rows) * ((marks (Ioi 0) rows).map fun q => if q.1 = t then q.2.1 + q.2.2 else 0).sum) :
    ∃ b r, 0 < r ∧ ∀ b' r', 0 < r' → lawLogLik (gompDens b' r') (gompSurv b' r') rows ≤ lawLogLik (gompDens b r) (gompSurv b r) rows := by
  have fair := marks_fair (inAges_all h)
  have c := crossed_of h hs hno
  obtain ⟨-, -, p0, p1⟩ := share_in fair c
  have f := gompertz_flattens fair c (marks_in (inAges_all h) hs) ht young
  obtain ⟨p, -, k⟩ := flat_beaten fair c f (by
    set Q := marks (Ioi 0) rows
    have e1 : (Q.map fun q => q.2.1 * (if q.1 = t then (-1 : ℝ) else 0)).sum = -(Q.map fun q => if q.1 = t then q.2.1 else 0).sum := by
      rw [neg_eq_neg_one_mul (List.sum _), ← List.sum_map_mul_left]; exact congrArg List.sum (List.map_congr_left fun q _ => by split_ifs <;> ring)
    have e2 : (Q.map fun q => q.2.2 * (if q.1 = t then (-1 : ℝ) else 0)).sum = -(Q.map fun q => if q.1 = t then q.2.2 else 0).sum := by
      rw [neg_eq_neg_one_mul (List.sum _), ← List.sum_map_mul_left]; exact congrArg List.sum (List.map_congr_left fun q _ => by split_ifs <;> ring)
    have e3 : (Q.map fun q => if q.1 = t then q.2.1 + q.2.2 else 0).sum = (Q.map fun q => if q.1 = t then q.2.1 else 0).sum + (Q.map fun q => if q.1 = t then q.2.2 else 0).sum := by
      rw [← List.sum_map_add]; exact congrArg List.sum (List.map_congr_left fun q _ => by split_ifs <;> ring)
    rw [e1, e2, div_lt_div_iff₀ (by linarith) p0]
    rw [e3] at few
    linarith)
  exact (gompertz_one_sided_level h hs hno).2 ⟨p.1, exp p.2, exp_pos _, by have := lik_eq h hs p; unfold gLik at this; rw [this]; exact k.le⟩

/-- **Theorem 3 (ii)** of gamma_beta_gompertz.rst: there is no best Gompertz if the share found failed among the rows up to an age is never below `p̂`. -/
theorem gompertz_one_sided_none (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (hno : ¬OneAgeExplains rows)
    (never : ∀ y : ℝ, share (marks (Ioi 0) rows) * ((marks (Ioi 0) rows).map fun q => if q.1 ≤ y then q.2.1 + q.2.2 else 0).sum ≤ ((marks (Ioi 0) rows).map fun q => if q.1 ≤ y then q.2.1 else 0).sum) :
    ¬∃ b r, 0 < r ∧ ∀ b' r', 0 < r' → lawLogLik (gompDens b' r') (gompSurv b' r') rows ≤ lawLogLik (gompDens b r) (gompSurv b r) rows := by
  rw [gompertz_one_sided_level h hs hno]
  rintro ⟨b, r, hr, k⟩
  have mem := marks_in (inAges_all h) hs
  have low := one_sided_below (F := fun x => 1 - gompSurv b r x) (marks_fair (inAges_all h)) (crossed_of h hs hno) (fun q hq => chances b hr (mem q hq))
    (fun q _ r' _ o => by have : gompSurv b r r'.1 < gompSurv b r q.1 := exp_lt_exp.2 (neg_lt_neg (haz_mono hr o)); linarith) never
  have e := lik_eq h hs (b, log r)
  unfold gLik at e
  simp only [exp_log hr] at e
  rw [e] at k
  exact absurd low (not_lt.2 k)

end Surpyval.GammaBetaGompertzGompertz

#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_ways_apart
#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_best_iff_apart
#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_one_sided_level
#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_one_sided_young
#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_one_sided_none
