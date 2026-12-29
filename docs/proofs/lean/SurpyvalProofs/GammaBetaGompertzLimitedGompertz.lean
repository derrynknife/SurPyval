import SurpyvalProofs.GammaBetaGompertzLimited
import SurpyvalProofs.GammaBetaGompertzGompertzBest
import SurpyvalProofs.GammaBetaGompertzInvGaussHeld

/-!
# A limited share: the Gompertz

Theorem 18 of `docs/proofs/gamma_beta_gompertz.rst` for the Gompertz, any number as its shape, and rows of every kind without truncation.

* `gompertz_limited_exists`: (i), some failed row an exact failure or with two ends, and no age that explains every failed row: there is a best answer.
* `gompertz_limited_none`: (i), if one age does, and some failed row is an exact failure, there is none.
* `gompertz_limited_iff`: (ii), no exact failure: a best answer exactly when some member is at least level with the best step.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzLimited

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzGompertz

variable {rows : List Row} {E : Finset ℝ}

/-! ## Gathering at an age -/

/-- The rate with which the share `α` fails by `t`. -/
noncomputable def rateAt (α t s : ℝ) : ℝ := -log (1 - α) / unitHaz s t

lemma rateAt_haz {α t s : ℝ} (ht : 0 < t) (x : ℝ) : gompHaz s (rateAt α t s) x = -log (1 - α) * (unitHaz s x / unitHaz s t) := by
  rw [haz_scale]; unfold rateAt; ring

lemma gather_facts {α t : ℝ} (ht : 0 < t) (h0 : 0 < α) (h1 : α < 1) : (∀ s, 0 < rateAt α t s ∧ gompSurv s (rateAt α t s) t = 1 - α) ∧ (∀ x, 0 < x → x < t → Tendsto (fun s => gompSurv s (rateAt α t s) x) atTop (𝓝 1)) ∧
    (∀ x, t < x → Tendsto (fun s => gompSurv s (rateAt α t s) x) atTop (𝓝 0)) ∧ Tendsto (fun s => gompDens s (rateAt α t s) t) atTop atTop := by
  have c0 : 0 < -log (1 - α) := by linarith [log_neg (by linarith : 0 < 1 - α) (by linarith)]
  have same : ∀ s, gompSurv s (rateAt α t s) t = 1 - α := fun s => by
    unfold gompSurv; rw [rateAt_haz ht, div_self (unit_pos s ht).ne', mul_one, neg_neg, exp_log (by linarith)]
  refine ⟨fun s => ⟨div_pos c0 (unit_pos s ht), same s⟩, fun x hx hxt => ?_, fun x hxt => ?_, ?_⟩
  · have l : Tendsto (fun s : ℝ => -log (1 - α) * exp (-(s * (t - x)))) atTop (𝓝 0) := by
      simpa using (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (sub_pos.2 hxt))).const_mul (-log (1 - α))
    have H : Tendsto (fun s => gompHaz s (rateAt α t s) x) atTop (𝓝 0) := by
      refine squeeze_zero' (Eventually.of_forall fun s => (haz_pos (div_pos c0 (unit_pos s ht)) hx).le) ?_ l
      filter_upwards [eventually_ge_atTop 0] with s hs
      rw [rateAt_haz ht]
      refine mul_le_mul_of_nonneg_left ?_ c0.le
      have := unit_ratio (s := s) hx hxt
      rw [max_eq_left hs] at this
      rw [div_le_iff₀ (unit_pos s ht), exp_neg, ← div_eq_inv_mul, le_div_iff₀ (exp_pos _)]; linarith
    have := H.neg.rexp
    simpa [gompSurv] using this
  · have l : Tendsto (fun s : ℝ => -log (1 - α) * exp (s * (x - t))) atTop atTop := (tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const (sub_pos.2 hxt))).const_mul_atTop c0
    have H : Tendsto (fun s => gompHaz s (rateAt α t s) x) atTop atTop := by
      refine tendsto_atTop_mono' _ ?_ l
      filter_upwards [eventually_ge_atTop 0] with s hs
      rw [rateAt_haz ht]
      refine mul_le_mul_of_nonneg_left ?_ c0.le
      have := unit_ratio (s := s) ht hxt
      rw [max_eq_left hs] at this
      rwa [le_div_iff₀ (unit_pos s ht)]
    exact tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp H)
  · have l : Tendsto (fun s : ℝ => (1 - α) * -log (1 - α) * s) atTop atTop := tendsto_id.const_mul_atTop (mul_pos (by linarith) c0)
    refine tendsto_atTop_mono' _ ?_ l
    filter_upwards [eventually_gt_atTop 0] with s hs
    have W := unit_pos s ht
    have e := unit_eq s t
    have form : gompDens s (rateAt α t s) t = (1 - α) * -log (1 - α) * (exp (s * t) / unitHaz s t) := by
      have : gompDens s (rateAt α t s) t = rateAt α t s * exp (s * t) * gompSurv s (rateAt α t s) t := rfl
      rw [this, same]; unfold rateAt; ring
    rw [form]
    refine mul_le_mul_of_nonneg_left ?_ (mul_pos (by linarith) c0).le
    rw [le_div_iff₀ W]; linarith

/-! ## Theorem 18 (i) -/

/-- The unit is known to have failed. -/
def Failed (row : Row) : Bool := match row.seen with
  | .running _ => false
  | _ => true

/-- `log p` for each failed row, and the log-likelihood of the failed rows alone when every unit can fail, is at least the log-likelihood. -/
lemma limLik_le (h : ∀ row ∈ rows, row.Plain) {p : ℝ} (hp : p ∈ Ioc (0 : ℝ) 1) (q : ℝ × ℝ) :
    limLik rows p (gompDens q.1 (exp q.2)) (gompSurv q.1 (exp q.2)) ≤ ((rows.filter Failed).map fun row => row.n).sum * log p + gLik (rows.filter Failed) q := by
  have s0 : limSurv p (gompSurv q.1 (exp q.2)) 0 = 1 := by unfold limSurv; rw [surv_start]; ring
  unfold limLik
  rw [lawLogLik_whole h s0, gLik_sum fun row hr => h row (List.mem_of_mem_filter hr)]
  induction rows with
  | nil => simp
  | cons row R ih =>
    have ih := ih fun r hr => h r (by simp [hr])
    have hp' := h row (by simp)
    have n0 := hp'.1.1
    have pos := seen_pos hp' q.1 (exp_pos q.2)
    simp only [List.map_cons, List.sum_cons]
    by_cases f : Failed row = true
    · rw [List.filter_cons_of_pos f]
      simp only [List.map_cons, List.sum_cons]
      have e : lawSeen (limDens p (gompDens q.1 (exp q.2))) (limSurv p (gompSurv q.1 (exp q.2))) row = p * lawSeen (gompDens q.1 (exp q.2)) (gompSurv q.1 (exp q.2)) row := by
        obtain ⟨seen, l, r, n⟩ := row
        cases seen with
        | failedAt x => rfl
        | running x => cases f
        | failedBy x => change limSurv p _ l - limSurv p _ x = p * (gompSurv _ _ l - gompSurv _ _ x); unfold limSurv; ring
        | failedBetween a b => change limSurv p _ a - limSurv p _ b = p * (gompSurv _ _ a - gompSurv _ _ b); unfold limSurv; ring
      rw [e, log_mul hp.1.ne' pos.ne']
      unfold term at *; linarith
    · rw [List.filter_cons_of_neg f]
      have neg : log (lawSeen (limDens p (gompDens q.1 (exp q.2))) (limSurv p (gompSurv q.1 (exp q.2))) row) ≤ 0 := by
        obtain ⟨seen, l, r, n⟩ := row
        obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := hp'
        cases seen with
        | failedAt x => exact absurd rfl f
        | running x =>
          have c := chances q.1 (exp_pos q.2) (hs x rfl)
          change log (1 - p * (1 - gompSurv q.1 (exp q.2) x)) ≤ 0
          exact log_nonpos (by nlinarith [hp.1, hp.2, c.1, c.2]) (by nlinarith [hp.1, c.1])
        | failedBy x => exact absurd rfl f
        | failedBetween a b => exact absurd rfl f
      have := mul_nonpos_of_nonneg_of_nonpos n0.le neg
      linarith

lemma lim_pos {row : Row} (h : row.Plain) {p : ℝ} (hp : p ∈ Ioc (0 : ℝ) 1) (s : ℝ) {r : ℝ} (hr : 0 < r) : 0 < lawSeen (limDens p (gompDens s r)) (limSurv p (gompSurv s r)) row := by
  have pos := seen_pos h s hr
  obtain ⟨seen, l, u, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h
  cases seen with
  | failedAt x => exact mul_pos hp.1 pos
  | running x =>
    have c := chances s hr (hs x rfl)
    change 0 < 1 - p * (1 - gompSurv s r x); nlinarith [hp.1, hp.2, c.1, c.2]
  | failedBy x =>
    have : 0 < gompSurv s r 0 - gompSurv s r x := pos
    change 0 < limSurv p _ 0 - limSurv p _ x; unfold limSurv; have := mul_pos hp.1 this; linarith
  | failedBetween a b =>
    have : 0 < gompSurv s r a - gompSurv s r b := pos
    change 0 < limSurv p _ a - limSurv p _ b; unfold limSurv; have := mul_pos hp.1 this; linarith

lemma limLik_cont (h : ∀ row ∈ rows, row.Plain) : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => limLik rows q.1 (gompDens q.2.1 (exp q.2.2)) (gompSurv q.2.1 (exp q.2.2))) (Ioc (0 : ℝ) 1 ×ˢ univ) := by
  have e : ∀ q : ℝ × (ℝ × ℝ), limLik rows q.1 (gompDens q.2.1 (exp q.2.2)) (gompSurv q.2.1 (exp q.2.2)) = (rows.map fun row => row.n * log (lawSeen (limDens q.1 (gompDens q.2.1 (exp q.2.2))) (limSurv q.1 (gompSurv q.2.1 (exp q.2.2))) row)).sum := fun q =>
    lawLogLik_whole h (by unfold limSurv; rw [surv_start]; ring)
  simp only [e]
  clear e
  induction rows with
  | nil => simpa using continuousOn_const
  | cons row R ih =>
    simp only [List.map_cons, List.sum_cons]
    have hp := h row (by simp)
    refine (continuousOn_const.mul (ContinuousOn.log ?_ fun q (hq : q ∈ Ioc (0 : ℝ) 1 ×ˢ (univ : Set (ℝ × ℝ))) => (lim_pos hp hq.1 _ (exp_pos _)).ne')).add (ih fun q hq => h q (by simp [hq]))
    refine Continuous.continuousOn ?_
    have cS : ∀ x, Continuous fun q : ℝ × (ℝ × ℝ) => limSurv q.1 (gompSurv q.2.1 (exp q.2.2)) x := fun x => by
      have : Continuous fun q : ℝ × (ℝ × ℝ) => gompSurv q.2.1 (exp q.2.2) x := (surv_continuous x).comp continuous_snd
      unfold limSurv; fun_prop
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, ⟨rfl, rfl⟩, -⟩ := hp
    cases seen with
    | failedAt x =>
      have : Continuous fun q : ℝ × (ℝ × ℝ) => gompDens q.2.1 (exp q.2.2) x := (dens_continuous x).comp continuous_snd
      exact continuous_fst.mul this
    | running x => exact cS x
    | failedBy x => exact (cS 0).sub (cS x)
    | failedBetween a b => exact (cS a).sub (cS b)

/-- **Theorem 18 (i)** of gamma_beta_gompertz.rst for the Gompertz: a limited share, rows of every kind without truncation, some failed row an exact failure or with two ends. If no age explains every failed row, there is a best answer. -/
theorem gompertz_limited_exists (h : ∀ row ∈ rows, row.Plain) (htwo : ∃ row ∈ rows.filter Failed, row.TwoEnded) (hno : ¬OneAgeExplains (rows.filter Failed)) :
    ∃ p ∈ Ioc (0 : ℝ) 1, ∃ b r, 0 < r ∧ ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ b' r', 0 < r' → limLik rows p' (gompDens b' r') (gompSurv b' r') ≤ limLik rows p (gompDens b r) (gompSurv b r) := by
  have hF : ∀ row ∈ rows.filter Failed, row.Plain := fun row hr => h row (List.mem_of_mem_filter hr)
  set N := ((rows.filter Failed).map fun row => row.n).sum with hN
  have N0 : 0 < N := List.sum_pos _ (fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact (hF row hr).1.1) (by
    intro e; rw [List.map_eq_nil_iff] at e; obtain ⟨row, hr, -⟩ := htwo; rw [e] at hr; exact absurd hr List.not_mem_nil)
  obtain ⟨m, -, top⟩ := top_of_ways (z := ((0 : ℝ), (0 : ℝ))) (gLik_continuous hF).continuousOn (mem_univ _) (gompertz_ways_apart hF htwo hno)
  obtain ⟨⟨p, q⟩, ⟨hp, -⟩, best⟩ := top_of_ways (z := ((1 : ℝ), ((0 : ℝ), (0 : ℝ)))) (limLik_cont h) ⟨⟨one_pos, le_rfl⟩, mem_univ _⟩ fun c => by
    obtain ⟨K, -, cK, low⟩ := gompertz_ways_apart hF htwo hno c
    set p₀ := exp ((c - gLik (rows.filter Failed) m) / N) with hp₀
    refine ⟨Icc (min p₀ 1) 1 ×ˢ K, prod_mono (fun x hx => ⟨(lt_min (exp_pos _) one_pos).trans_le hx.1, hx.2⟩) (subset_univ _), isCompact_Icc.prod cK, ?_⟩
    rintro ⟨p, q⟩ ⟨hp, -⟩ hn
    have hp : p ∈ Ioc (0 : ℝ) 1 := hp
    have le := limLik_le h hp q
    have lp : log p ≤ 0 := log_nonpos hp.1.le hp.2
    by_cases k : q ∈ K
    · have small : p < min p₀ 1 := by
        by_contra j; exact hn ⟨⟨not_lt.1 j, hp.2⟩, k⟩
      have a := log_lt_log hp.1 (small.trans_le (min_le_left _ _))
      rw [hp₀, log_exp, lt_div_iff₀ N0] at a
      have b := top q (mem_univ _)
      simp only; linarith
    · have := low q (mem_univ _) k
      have := mul_nonpos_of_nonneg_of_nonpos N0.le lp
      simp only; linarith
  refine ⟨p, hp, q.1, exp q.2, exp_pos _, fun p' hp' b' r' hr' => ?_⟩
  have := best (p', (b', log r')) ⟨hp', mem_univ _⟩
  simpa only [exp_log hr'] using this

/-- **Theorem 18 (i)** of gamma_beta_gompertz.rst for the Gompertz: if one age explains every failed row, and some failed row is an exact failure, there is no best answer: the log-likelihood gets above any number. -/
theorem gompertz_limited_none (h : ∀ row ∈ rows, row.Plain) {t : ℝ} (ht : 0 < t) (he : ∀ row ∈ rows, Failed row = true → row.ExplainedBy t) (hx : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (B : ℝ) :
    ∃ p ∈ Ioc (0 : ℝ) 1, ∃ b r, 0 < r ∧ B < limLik rows p (gompDens b r) (gompSurv b r) := by
  obtain ⟨f1, f2, f3, f4⟩ := gather_facts ht (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  set r := rateAt (1 / 2) t with hr
  have start : ∀ s, limSurv (1 / 2) (gompSurv s (r s)) 0 = 1 := fun s => by unfold limSurv; rw [surv_start]; ring
  have f0 : ∀ x, 0 ≤ x → ∃ c, Tendsto (fun s => gompSurv s (r s) x) atTop (𝓝 c) ∧ 0 ≤ c ∧ c ≤ 1 ∧ (x ≤ t → 1 / 2 ≤ c) ∧ (t ≤ x → c ≤ 1 / 2) ∧ (x < t → c = 1) ∧ (t < x → c = 0) := fun x hx => by
    rcases lt_trichotomy x t with q | q | q
    · refine ⟨1, ?_, zero_le_one, le_rfl, fun _ => by norm_num, fun k => absurd q (not_lt.2 k), fun _ => rfl, fun k => absurd q (not_lt.2 k.le)⟩
      rcases eq_or_lt_of_le hx with e | e
      · subst e; simp only [surv_start]; exact tendsto_const_nhds
      · exact f2 x e q
    · subst q
      refine ⟨1 / 2, ?_, by norm_num, by norm_num, fun _ => le_rfl, fun _ => le_rfl, fun k => absurd k (lt_irrefl _), fun k => absurd k (lt_irrefl _)⟩
      simp only [(f1 _).2]; norm_num
    · exact ⟨0, f3 x q, le_rfl, zero_le_one, fun k => absurd q (not_lt.2 k), fun _ => by norm_num, fun k => absurd q (not_lt.2 k.le), fun _ => rfl⟩
  have lim : Tendsto (fun s => limLik rows (1 / 2) (gompDens s (r s)) (gompSurv s (r s))) atTop atTop := by
    unfold limLik
    simp only [lawLogLik_whole h (start _)]
    have exact_row : ∀ row ∈ rows, (∃ x, row.seen = .failedAt x) → Tendsto (fun s => log (lawSeen (limDens (1 / 2) (gompDens s (r s))) (limSurv (1 / 2) (gompSurv s (r s))) row)) atTop atTop := fun row hq => by
      rintro ⟨x, e⟩
      have p := h row hq
      have q := he row hq (by unfold Failed; rw [e])
      obtain ⟨seen, l, u, n⟩ := row
      obtain ⟨-, ⟨rfl, rfl⟩, -⟩ := p
      simp only at e; subst e
      have : x = t := le_antisymm q.1 (q.2 (WithTop.coe_lt_top x))
      subst this
      exact tendsto_log_atTop.comp (f4.const_mul_atTop (by norm_num))
    refine GammaBetaGompertzInvGaussHeld.sum_rises (f := fun row s => log (lawSeen (limDens (1 / 2) (gompDens s (r s))) (limSurv (1 / 2) (gompSurv s (r s))) row)) (fun row hq => (h row hq).1.1) (fun row hq => ?_)
      (by obtain ⟨row, hq, k⟩ := hx; exact ⟨row, hq, exact_row row hq k⟩)
    by_cases k : ∃ x, row.seen = .failedAt x
    · exact Or.inr (exact_row row hq k)
    · refine Or.inl ?_
      have p := h row hq
      have q := he row hq
      obtain ⟨seen, l, u, n⟩ := row
      obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := p
      cases seen with
      | failedAt x => exact absurd ⟨x, rfl⟩ k
      | running x =>
        obtain ⟨c, l, c0, c1, -⟩ := f0 x hl.1
        exact ⟨_, ((l.const_sub 1).const_mul (1 / 2) |>.const_sub 1).log (by linarith)⟩
      | failedBy x =>
        have hx : 0 < x := hl.1
        have tx : t ≤ x := q rfl (WithTop.coe_lt_top x)
        obtain ⟨c, l, -, -, -, c2, -⟩ := f0 x hx.le
        have := c2 tx
        refine ⟨_, Tendsto.log (x := 1 - (1 - 1 / 2 * (1 - c))) ?_ (by linarith)⟩
        refine (((l.const_sub 1).const_mul (1 / 2) |>.const_sub 1).const_sub 1).congr fun s => ?_
        change _ = limSurv (1 / 2) (gompSurv s (r s)) 0 - limSurv (1 / 2) (gompSurv s (r s)) x
        rw [start]; rfl
      | failedBetween a b =>
        have ab : a < b := hl.2.1
        have a0 : 0 ≤ a := hl.1
        obtain ⟨q1, q2⟩ := q rfl
        have ta : a ≤ t := by rcases eq_or_lt_of_le a0 with e | e; · rw [← e]; exact ht.le
                              · exact q1 e
        have tb : t ≤ b := q2 (WithTop.coe_lt_top b)
        obtain ⟨c, l, -, -, c1, -, c3, -⟩ := f0 a a0
        obtain ⟨c', l', -, -, -, c2', -, c4'⟩ := f0 b (a0.trans ab.le)
        have gap : c' < c := by
          rcases eq_or_lt_of_le ta with e | e
          · rw [c4' (e ▸ ab)]; linarith [c1 ta]
          · rw [c3 e]; linarith [c2' tb]
        exact ⟨_, Tendsto.log (((l.const_sub 1).const_mul (1 / 2) |>.const_sub 1).sub ((l'.const_sub 1).const_mul (1 / 2) |>.const_sub 1)) (by linarith)⟩
  obtain ⟨s, hs⟩ := (lim.eventually (eventually_gt_atTop B)).exists
  exact ⟨1 / 2, ⟨by norm_num, by norm_num⟩, s, r s, (f1 s).1, hs⟩

/-! ## Theorem 18 (ii) -/

/-- The ages of a finite set are apart. -/
lemma apart (E : Finset ℝ) : ∃ g > 0, ∀ x ∈ E, ∀ y ∈ E, x < y → g ≤ y - x := by
  classical
  set D := ((E ×ˢ E).filter fun p => p.1 < p.2).image fun p => p.2 - p.1 with hD
  by_cases ne : D.Nonempty
  · have m := D.min'_mem ne
    obtain ⟨p, hp, e⟩ := Finset.mem_image.1 m
    refine ⟨D.min' ne, ?_, fun x hx y hy h => D.min'_le _ (Finset.mem_image.2 ⟨(x, y), Finset.mem_filter.2 ⟨Finset.mk_mem_product hx hy, h⟩, rfl⟩)⟩
    rw [← e]; exact sub_pos.2 (Finset.mem_filter.1 hp).2
  · refine ⟨1, one_pos, fun x hx y hy h => absurd ?_ ne⟩
    exact ⟨_, Finset.mem_image.2 ⟨(x, y), Finset.mem_filter.2 ⟨Finset.mk_mem_product hx hy, h⟩, rfl⟩⟩

/-- The Gompertz gathers at any age, and far out it has gathered at one or spread out flat. -/
lemma gompertz_limited (ne : E.Nonempty) (pos : ∀ x ∈ E, 0 < x) : Limited E (univ : Set (ℝ × ℝ)) fun p => gompSurv p.1 (exp p.2) where
  ne := ne
  pos := pos
  start := fun p _ => surv_start _ _
  fall := fun p _ x y _ _ h => exp_lt_exp.2 (neg_lt_neg (haz_mono (exp_pos _) h))
  live := fun p _ x _ => exp_pos _
  cont := fun x _ => (surv_continuous x).continuousOn
  gathers := fun t ht α h0 h1 ε hε => by
    obtain ⟨f1, f2, f3, -⟩ := gather_facts (pos t ht) h0 h1
    have all : ∀ᶠ s in atTop, ∀ x ∈ E, (x < t → 1 - gompSurv s (rateAt α t s) x ≤ ε) ∧ (t < x → gompSurv s (rateAt α t s) x ≤ ε) := (Finset.eventually_all _).2 fun x hx => by
      rcases lt_trichotomy x t with q | q | q
      · filter_upwards [(f2 x (pos x hx) q).eventually (lt_mem_nhds (by linarith : 1 - ε < 1))] with s hs using ⟨fun _ => by linarith, fun k => absurd q (not_lt.2 k.le)⟩
      · exact Eventually.of_forall fun s => ⟨fun k => absurd k (by rw [q]; exact lt_irrefl _), fun k => absurd k (by rw [q]; exact lt_irrefl _)⟩
      · filter_upwards [(f3 x q).eventually (gt_mem_nhds hε)] with s hs using ⟨fun k => absurd q (not_lt.2 k.le), fun _ => hs.le⟩
    obtain ⟨s, hs⟩ := all.exists
    refine ⟨(s, log (rateAt α t s)), mem_univ _, ?_⟩
    simp only [exp_log (f1 s).1]
    exact ⟨by rw [(f1 s).2]; ring, fun x hx k => (hs x hx).1 k, fun x hx k => (hs x hx).2 k⟩
  leaves := fun ε hε => by
    set x₀ := E.min' ne with hx₀
    set x₁ := E.max' ne with hx₁
    have m0 : x₀ ∈ E := E.min'_mem ne
    have m1 : x₁ ∈ E := E.max'_mem ne
    have p0 := pos _ m0
    have p1 := pos _ m1
    obtain ⟨g, g0, gap⟩ := apart E
    -- a hazard of `Z` leaves at most `ε`
    set Z := |log ε| + 1 with hZ
    have Z0 : 0 < Z := by positivity
    have big : ∀ s r x, Z ≤ gompHaz s r x → gompSurv s r x ≤ ε := fun s r x h => by
      unfold gompSurv; rw [← le_log_iff_exp_le hε]; linarith [neg_abs_le (log ε)]
    have small : ∀ s r x, gompHaz s r x ≤ ε → 1 - gompSurv s r x ≤ ε := fun s r x h => by
      unfold gompSurv; linarith [add_one_le_exp (-gompHaz s r x)]
    have mono : ∀ s (θ : ℝ) {x y : ℝ}, x ≤ y → gompHaz s (exp θ) x ≤ gompHaz s (exp θ) y := fun s θ x y h => (haz_mono (exp_pos θ)).monotone h
    -- all of them large, or all small
    have late : ∀ s θ, Z ≤ gompHaz s (exp θ) x₀ → ∃ t ∈ E, (∀ x ∈ E, x < t → 1 - gompSurv s (exp θ) x ≤ ε) ∧ ∀ x ∈ E, t < x → gompSurv s (exp θ) x ≤ ε := fun s θ h =>
      ⟨x₀, m0, fun x hx k => absurd k (not_lt.2 (E.min'_le x hx)), fun x hx k => big _ _ _ (h.trans (mono s θ k.le))⟩
    have early : ∀ s θ, gompHaz s (exp θ) x₁ ≤ ε → ∃ t ∈ E, (∀ x ∈ E, x < t → 1 - gompSurv s (exp θ) x ≤ ε) ∧ ∀ x ∈ E, t < x → gompSurv s (exp θ) x ≤ ε := fun s θ h =>
      ⟨x₁, m1, fun x hx k => small _ _ _ ((mono s θ k.le).trans h), fun x hx k => absurd k (not_lt.2 (E.le_max' x hx))⟩
    -- the two bounds of the shape
    obtain ⟨S₂, hS₂⟩ := eventually_atTop.1 (((tendsto_exp_atTop.comp (tendsto_id.atTop_mul_const g0)).atTop_mul_const hε).eventually (eventually_ge_atTop Z))
    obtain ⟨S₁, S10, hS₁⟩ := haz_bounded (Z := Z) p0
    obtain ⟨S₃, hS₃⟩ := exp_vanish p0 (2 * Z) hε
    set M := max (max S₁ S₃) (max S₂ 0) with hM
    have M1 : S₁ ≤ M := (le_max_left _ _).trans (le_max_left _ _)
    have M3 : S₃ ≤ M := (le_max_right _ _).trans (le_max_left _ _)
    have M2 : S₂ ≤ M := (le_max_left _ _).trans (le_max_right _ _)
    have M0 : 0 ≤ M := (le_max_right _ _).trans (le_max_right _ _)
    set T := |log Z| + |log ε| + (|log x₀| + M * x₀) + (|log x₁| + M * x₁) with hT
    refine ⟨Icc (-M) M ×ˢ Icc (-T) T, subset_univ _, isCompact_Icc.prod isCompact_Icc, ?_⟩
    rintro ⟨s, θ⟩ - hK
    have r0 := exp_pos θ
    simp only
    rcases lt_or_ge s (-M) with q | q
    · -- far below 0
      by_cases k : gompHaz s (exp θ) x₀ ≤ Z
      · obtain ⟨a1, a2⟩ := hS₁ s (exp θ) (by linarith) r0 k
        have s0 : s < 0 := by linarith
        have L0 : 0 < exp θ / -s := div_pos r0 (by linarith)
        have v := hS₃ s (by linarith)
        have diff : ∀ x ∈ E, ∀ y ∈ E, x < y → |gompSurv s (exp θ) x - gompSurv s (exp θ) y| ≤ ε := fun x hx y hy h => by
          obtain ⟨b1, -, -, b4⟩ := range_term (s := s) r0 (pos x hx).le h
          rw [abs_of_pos b1]
          refine b4.trans ?_
          rw [a2, a2]
          have c1 : exp (s * x) ≤ exp (s * x₀) := exp_le_exp.2 (mul_le_mul_of_nonpos_left (E.min'_le x hx) s0.le)
          have c2 := exp_pos (s * y)
          have c3 := mul_le_mul a1 c1 (exp_pos _).le (by positivity)
          nlinarith
        refine Or.inr fun x hx y hy => ?_
        rcases lt_trichotomy x y with h | h | h
        · exact diff x hx y hy h
        · rw [h, sub_self, abs_zero]; exact hε.le
        · rw [abs_sub_comm]; exact diff y hy x hx h
      · exact Or.inl (late s θ (not_le.1 k).le)
    · rcases lt_or_ge M s with q' | q'
      · -- far above 0
        by_cases k : ∃ x ∈ E, ε < gompHaz s (exp θ) x
        · have fne : (E.filter fun x => ε < gompHaz s (exp θ) x).Nonempty := by obtain ⟨x, hx, h⟩ := k; exact ⟨x, Finset.mem_filter.2 ⟨hx, h⟩⟩
          set t := (E.filter fun x => ε < gompHaz s (exp θ) x).min' fne
          have ht := Finset.mem_filter.1 ((E.filter fun x => ε < gompHaz s (exp θ) x).min'_mem fne)
          refine Or.inl ⟨t, ht.1, fun x hx h => small _ _ _ (not_lt.1 fun j => ?_), fun x hx h => big _ _ _ ?_⟩
          · exact absurd ((E.filter fun x => ε < gompHaz s (exp θ) x).min'_le x (Finset.mem_filter.2 ⟨hx, j⟩)) (not_le.2 h)
          · have r := unit_ratio (s := s) (pos t ht.1) h
            rw [max_eq_left (by linarith)] at r
            have a := hS₂ s (by linarith)
            simp only [Function.comp, id] at a
            have b : exp (s * g) ≤ exp (s * (x - t)) := exp_le_exp.2 (mul_le_mul_of_nonneg_left (gap t ht.1 x hx h) (by linarith))
            have c := mul_le_mul_of_nonneg_left r r0.le
            have d : ε < exp θ * unitHaz s t := by have := ht.2; rwa [haz_scale] at this
            rw [haz_scale]
            have f := mul_le_mul b d.le hε.le (exp_pos _).le
            linarith
        · push Not at k
          exact Or.inl (early s θ (k x₁ m1))
      · -- the shape bounded, the rate not
        have sM : |s| ≤ M := abs_le.2 ⟨q, q'⟩
        have hθ : T < |θ| := by
          by_contra j; exact hK ⟨⟨q, q'⟩, abs_le.1 (not_lt.1 j)⟩
        have w0 := abs_le.1 (unit_log (s := s) p0)
        have w1 := abs_le.1 (unit_log (s := s) p1)
        have b0 : |s| * x₀ ≤ M * x₀ := mul_le_mul_of_nonneg_right sM p0.le
        have b1 : |s| * x₁ ≤ M * x₁ := mul_le_mul_of_nonneg_right sM p1.le
        have n0 : 0 ≤ M * x₀ := by positivity
        have n1 : 0 ≤ M * x₁ := by positivity
        have a0 := abs_nonneg (log x₀)
        have a1 := abs_nonneg (log x₁)
        have a2 := abs_nonneg (log Z)
        have a3 := abs_nonneg (log ε)
        have form : ∀ x, 0 < x → log (gompHaz s (exp θ) x) = θ + log (unitHaz s x) := fun x hx => by rw [haz_scale, log_mul r0.ne' (unit_pos s hx).ne', log_exp]
        rcases lt_abs.1 hθ with j | j
        · refine Or.inl (late s θ ?_)
          rw [← log_le_log_iff Z0 (haz_pos r0 p0), form x₀ p0]
          linarith [le_abs_self (log Z), w0.1]
        · refine Or.inl (early s θ ?_)
          rw [← log_le_log_iff (haz_pos r0 p1) hε, form x₁ p1]
          linarith [neg_abs_le (log ε), w1.2]

/-- **Theorem 18 (ii)** of gamma_beta_gompertz.rst for the Gompertz: a limited share, rows without truncation, no failed row an exact failure; `E` are the ages of the rows. There is a best answer exactly when some member is at least level with the best step. -/
theorem gompertz_limited_iff (ne : E.Nonempty) (pos : ∀ x ∈ E, 0 < x) (h : ∀ row ∈ rows, Known E row) :
    (∃ p ∈ Ioc (0 : ℝ) 1, ∃ b r, 0 < r ∧ ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ b' r', 0 < r' → limLik rows p' (gompDens b' r') (gompSurv b' r') ≤ limLik rows p (gompDens b r) (gompSurv b r)) ↔
      ∃ p ∈ Ioc (0 : ℝ) 1, ∃ b r, 0 < r ∧ stepBest rows E ≤ exp (limLik rows p (gompDens b r) (gompSurv b r)) := by
  have k := limited_iff (gompertz_limited ne pos) h fun p => gompDens p.1 (exp p.2)
  constructor
  · rintro ⟨p, hp, b, r, hr, best⟩
    obtain ⟨p', hp', m, -, l⟩ := k.1 ⟨p, hp, (b, log r), mem_univ _, fun p' hp' m' _ => by simp only [exp_log hr]; exact best p' hp' m'.1 (exp m'.2) (exp_pos _)⟩
    exact ⟨p', hp', m.1, exp m.2, exp_pos _, l⟩
  · rintro ⟨p, hp, b, r, hr, l⟩
    obtain ⟨p', hp', m, -, best⟩ := k.2 ⟨p, hp, (b, log r), mem_univ _, by simpa only [exp_log hr] using l⟩
    refine ⟨p', hp', m.1, exp m.2, exp_pos _, fun p'' h1 b' r' hr' => ?_⟩
    have := best p'' h1 (b', log r') (mem_univ _)
    simpa only [exp_log hr'] using this

end Surpyval.GammaBetaGompertzLimited

#print axioms Surpyval.GammaBetaGompertzLimited.gompertz_limited_exists
#print axioms Surpyval.GammaBetaGompertzLimited.gompertz_limited_none
#print axioms Surpyval.GammaBetaGompertzLimited.gompertz_limited_iff
