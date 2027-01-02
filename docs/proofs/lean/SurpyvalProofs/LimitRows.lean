import SurpyvalProofs.LateEntryAny
import SurpyvalProofs.Groups

/-!
# What one row adds as the regression runs off

`b` is the shape, `y` the log of an age, and the hazard in `y` is `k * exp (b * y)`, so `k / b` is the rate `alpha ^ (-b)`. The lemmas of this file say
what a row adds to the log-likelihood in the limit, along any filter, in three cases:

* `b` tends to a number and `log k` to a number or to one of the infinities (`Row.middle_limit`, `Row.middle_falls`); with late entry that number may be 0;
* `b` tends to 0 and the unit was watched from the age `0` on (`Row.start_limit`, `Row.start_falls`): what counts is `log (k / b)`;
* `b` tends to infinity (`Row.steep_limit`, `Row.steep_falls`): what counts is the log of the cumulative hazard at the ends of what is known.

They are used in `EveryLimit.lean`.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## What a row adds, at the shape 0 as well -/

/-- What the row adds for the hazard `k * exp (b * y)`. At `b = 0` it is the log-likelihood for a hazard that is constant in the log of the age. -/
noncomputable def Row.adds (row : Row) (b k : ℝ) : ℝ :=
  row.n * (row.exact * (log k + b * log row.aliveAt - log row.aliveAt) - k * cum row.l row.aliveAt b +
    onEnd (fun q => log (1 - exp (-(k * cum row.aliveAt q b)))) row.goneBy -
    onEnd (fun r => log (1 - exp (-(k * cum row.l r b)))) row.r)

/-- What it adds, less a multiple of `log k`, where failures are rare without limit: the log of the share that what is known has of its window. -/
noncomputable def Row.rare (row : Row) (b : ℝ) : ℝ :=
  row.n * (row.exact * (b * log row.aliveAt - log row.aliveAt) + onEnd (fun q => log (cum row.aliveAt q b)) row.goneBy -
    onEnd (fun r => log (cum row.l r b)) row.r)

lemma cum_eq_hazSize {b : ℝ} (hb : 0 < b) (x y : ℝ) : cum x y b = hazSize x y b := by
  unfold cum hazSize; rw [ite_eq_right hb.ne']

lemma onEnd_congr {f g : ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → f x = g x) : onEnd f q = onEnd g q := by
  induction q with
  | top => rfl
  | coe q => exact h q rfl

/-- `adds` is what the row adds to the log-likelihood. -/
lemma Row.adds_eq {row : Row} (h : row.Legal) {b w : ℝ} (hb : 0 < b) : row.logLik (scaleOf (b, w)) b = row.adds b (exp w) := by
  have e := Row.valueAt_eq h hb (exp_pos w)
  show row.logLik (scaleAt b (exp w / b)) b = _
  rw [e]
  unfold Row.valueAt Row.adds
  simp only [cum_eq_hazSize hb]

lemma tendsto_onEnd {X : Type*} {U : Filter X} {F : X → ℝ → ℝ} {G : ℝ → ℝ} {q : WithTop ℝ}
    (h : ∀ x : ℝ, q = x → Tendsto (fun t => F t x) U (𝓝 (G x))) : Tendsto (fun t => onEnd (F t) q) U (𝓝 (onEnd G q)) := by
  induction q with
  | top => exact tendsto_const_nhds
  | coe q => exact h q rfl

lemma cum_pos_edge {x y b : ℝ} (hx : 0 ≤ x) (hxy : x < y) (hb : 0 ≤ b) (h : 0 < x ∨ 0 < b) : 0 < cum x y b := by
  rcases hb.eq_or_lt with rfl | hb
  · have hx : 0 < x := by rcases h with h | h; exacts [h, absurd h (lt_irrefl _)]
    unfold cum; rw [ite_eq_left rfl]; exact sub_pos.mpr (log_lt_log hx hxy)
  · exact cum_pos hx hxy hb

lemma cum_tendsto {X : Type*} {U : Filter X} {b : X → ℝ} {b0 x y : ℝ} (hb : Tendsto b U (𝓝 b0)) (_hx : 0 ≤ x) (hxy : x ≤ y)
    (hb0 : 0 ≤ b0) (h : 0 < x ∨ 0 < b0) : Tendsto (fun t => cum x y (b t)) U (𝓝 (cum x y b0)) := by
  rcases hb0.eq_or_lt with rfl | hb1
  · have hx : 0 < x := by rcases h with h | h; exacts [h, absurd h (lt_irrefl _)]
    exact ((cum_continuous hx (hx.trans_le hxy)).tendsto _).comp hb
  · exact (((cum_continuousOn x y).continuousAt (Ioi_mem_nhds hb1)).tendsto).comp hb

lemma shareFn_log {k C : ℝ} (hk : 0 < k) (hC : 0 < C) : log (1 - exp (-(k * C))) = log k + log C + log (shareFn (k * C)) := by
  have hz := mul_pos hk hC
  have h1 := fail_pos hz
  rw [shareFn_ne hz.ne', log_div h1.ne' hz.ne', log_mul hk.ne' hC.ne']; ring

/-- The part that goes to `rare`. -/
noncomputable def Row.rest (row : Row) (b k : ℝ) : ℝ :=
  row.n * (row.exact * (b * log row.aliveAt - log row.aliveAt) - k * cum row.l row.aliveAt b +
    onEnd (fun q => log (cum row.aliveAt q b) + log (shareFn (k * cum row.aliveAt q b))) row.goneBy -
    onEnd (fun r => log (cum row.l r b) + log (shareFn (k * cum row.l r b))) row.r)

lemma Row.adds_split {row : Row} (h : row.Legal) {b k : ℝ} (hb : 0 ≤ b) (hl : 0 < row.l ∨ 0 < b) (hk : 0 < k) :
    row.adds b k = row.freeWeight * log k + row.rest b k := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have part : ∀ (p : ℝ) (q : WithTop ℝ), 0 ≤ p → (0 < p ∨ 0 < b) → (p : WithTop ℝ) < q → onEnd (fun q => log (1 - exp (-(k * cum p q b)))) q =
      onEnd (fun _ => 1) q * log k + onEnd (fun q => log (cum p q b) + log (shareFn (k * cum p q b))) q := by
    intro p q hp hpb hpq
    induction q with
    | top => simp [onEnd]
    | coe q =>
      show log (1 - exp (-(k * cum p q b))) = 1 * log k + (log (cum p q b) + log (shareFn (k * cum p q b)))
      rw [shareFn_log hk (cum_pos_edge hp (WithTop.coe_lt_coe.mp hpq) hb hpb)]; ring
  unfold Row.adds Row.freeWeight Row.rest
  rw [part _ _ (hl0.trans hls) (hl.imp_left fun h => h.trans_le hls) hstop, part _ _ hl0 hl hlr]
  ring

section Middle

variable {X : Type*} {U : Filter X} {b w : X → ℝ} {b0 : ℝ} {row : Row}

lemma logFail_tendsto {z : X → ℝ} {z0 : ℝ} (hz : Tendsto z U (𝓝 z0)) (h0 : 0 < z0) :
    Tendsto (fun t => log (1 - exp (-(z t)))) U (𝓝 (log (1 - exp (-z0)))) :=
  ((continuous_const.sub (continuous_exp.comp continuous_neg)).continuousAt.tendsto.comp hz).log (fail_pos h0).ne'

lemma logFail_atTop {z : X → ℝ} (hz : Tendsto z U atTop) : Tendsto (fun t => log (1 - exp (-(z t)))) U (𝓝 0) := by
  have h1 : Tendsto (fun t => 1 - exp (-(z t))) U (𝓝 (1 - 0)) := (tendsto_exp_neg_atTop_nhds_zero.comp hz).const_sub 1
  have := h1.log (by norm_num)
  simpa using this

/-- what the row adds in the limit, where `log k` tends to a number, to minus infinity, or to infinity -/
noncomputable def Row.middleValue (row : Row) (b : ℝ) (L : EReal) : ℝ :=
  if L = ⊥ then row.rare b else if L = ⊤ then 0 else row.adds b (exp L.toReal)

lemma Row.adds_continuous (h : row.Legal) (hb : Tendsto b U (𝓝 b0)) (hb0 : 0 ≤ b0) (hl : 0 < row.l ∨ 0 < b0) {k : X → ℝ} {k0 : ℝ}
    (hk : Tendsto k U (𝓝 k0)) (h0 : 0 < k0) : Tendsto (fun t => row.adds (b t) (k t)) U (𝓝 (row.adds b0 k0)) := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have hs := hl.imp_left fun h => h.trans_le hls
  unfold Row.adds
  refine Tendsto.const_mul _ (((Tendsto.const_mul _ (((hk.log h0.ne').add (hb.mul_const _)).sub_const _)).sub
    (hk.mul (cum_tendsto hb hl0 hls hb0 hl))).add (tendsto_onEnd fun q hq => ?_) |>.sub (tendsto_onEnd fun r hr => ?_))
  · have hsq := WithTop.coe_lt_coe.mp (hq ▸ hstop)
    exact logFail_tendsto (hk.mul (cum_tendsto hb (hl0.trans hls) hsq.le hb0 hs)) (mul_pos h0 (cum_pos_edge (hl0.trans hls) hsq hb0 hs))
  · have hsq := WithTop.coe_lt_coe.mp (hr ▸ hlr)
    exact logFail_tendsto (hk.mul (cum_tendsto hb hl0 hsq.le hb0 hl)) (mul_pos h0 (cum_pos_edge hl0 hsq hb0 hl))

lemma Row.rest_tendsto (h : row.Legal) (hb : Tendsto b U (𝓝 b0)) (hb0 : 0 ≤ b0) (hl : 0 < row.l ∨ 0 < b0) {k : X → ℝ}
    (hk : Tendsto k U (𝓝 0)) : Tendsto (fun t => row.rest (b t) (k t)) U (𝓝 (row.rare b0)) := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have hs := hl.imp_left fun h => h.trans_le hls
  have part : ∀ p q : ℝ, 0 ≤ p → p < q → (0 < p ∨ 0 < b0) →
      Tendsto (fun t => log (cum p q (b t)) + log (shareFn (k t * cum p q (b t)))) U (𝓝 (log (cum p q b0))) := by
    intro p q hp hpq hpb
    have h1 := cum_tendsto hb hp hpq.le hb0 hpb
    have h2 : Tendsto (fun t => shareFn (k t * cum p q (b t))) U (𝓝 1) := by
      have := (continuous_shareFn.tendsto 0).comp (by simpa using hk.mul h1 : Tendsto (fun t => k t * cum p q (b t)) U (𝓝 0))
      rwa [shareFn_zero] at this
    simpa using (h1.log (cum_pos_edge hp hpq hb0 hpb).ne').add (h2.log one_ne_zero)
  unfold Row.rest Row.rare
  refine Tendsto.const_mul _ (Tendsto.sub (Tendsto.add ?_ (tendsto_onEnd fun q hq => ?_)) (tendsto_onEnd fun r hr => ?_))
  · simpa using (Tendsto.const_mul row.exact ((hb.mul_const (log row.aliveAt)).sub_const (log row.aliveAt))).sub
      (hk.mul (cum_tendsto hb hl0 hls hb0 hl))
  · exact part _ _ (hl0.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)) hs
  · exact part _ _ hl0 (WithTop.coe_lt_coe.mp (hr ▸ hlr)) hl

lemma tendsto_real_of {f : X → ℝ} {L : EReal} (hf : Tendsto (fun t => (f t : EReal)) U (𝓝 L)) :
    (L = ⊥ → Tendsto f U atBot) ∧ (L = ⊤ → Tendsto f U atTop) ∧ (L ≠ ⊥ → L ≠ ⊤ → Tendsto f U (𝓝 L.toReal)) := by
  refine ⟨?_, ?_, fun h1 h2 => ?_⟩
  · rintro rfl; exact EReal.tendsto_coe_nhds_bot_iff.mp hf
  · rintro rfl; exact EReal.tendsto_coe_nhds_top_iff.mp hf
  · lift L to ℝ using ⟨h2, h1⟩; exact EReal.tendsto_coe.mp hf

lemma not_startsInside (h : row.Legal) (hs : ¬row.StartsInside) : row.aliveAt = row.l ∧ row.exact = 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  cases seen with
  | failedAt x => exact absurd h.1 hs
  | running x => exact ⟨le_antisymm (not_lt.mp hs) h.1, rfl⟩
  | failedBy x => exact ⟨rfl, rfl⟩
  | failedBetween a c => exact ⟨le_antisymm (not_lt.mp hs) h.1, rfl⟩

lemma startsInside_lt (hs : row.StartsInside) : row.l < row.aliveAt := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact hs
  | running x => exact hs
  | failedBy x => exact hs.elim
  | failedBetween a c => exact hs

/-- **A shape that stays, or late entry**: what the row adds has a limit, unless a unit that lived meets a hazard without limit or one that failed, in a window
without an end, none at all. -/
lemma Row.middle_limit (h : row.Legal) (hb : Tendsto b U (𝓝 b0)) (hbp : ∀ᶠ t in U, 0 < b t) (hb0 : 0 ≤ b0) (hl : 0 < row.l ∨ 0 < b0) {L : EReal}
    (hw : Tendsto (fun t => (w t : EReal)) U (𝓝 L)) (h1 : row.StartsInside → L ≠ ⊤) (h2 : row.EndsOpen → L ≠ ⊥) :
    Tendsto (fun t => row.adds (b t) (exp (w t))) U (𝓝 (row.middleValue b0 L)) := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  obtain ⟨w1, w2, w3⟩ := tendsto_real_of hw
  unfold Row.middleValue
  split_ifs with hL hL'
  · have hO : ¬row.EndsOpen := fun ho => h2 ho hL
    refine (Row.rest_tendsto h hb hb0 hl (tendsto_exp_atBot.comp (w1 hL))).congr' ?_
    filter_upwards [hbp] with t ht
    rw [Row.adds_split h ht.le (Or.inr ht) (exp_pos _), (Row.freeWeight_pos h).2 hO, zero_mul, zero_add]; rfl
  · have hS : ¬row.StartsInside := fun hs => h1 hs hL'
    obtain ⟨e1, e2⟩ := not_startsInside h hS
    have hk := tendsto_exp_atTop.comp (w2 hL')
    unfold Row.adds
    rw [e1, e2]
    have part : ∀ q : WithTop ℝ, (row.l : WithTop ℝ) < q →
        Tendsto (fun t => onEnd (fun q => log (1 - exp (-(exp (w t) * cum row.l q (b t))))) q) U (𝓝 0) := by
      intro q hq
      induction q with
      | top => exact tendsto_const_nhds
      | coe q =>
        have hq := WithTop.coe_lt_coe.mp hq
        exact logFail_atTop (hk.atTop_mul_pos (cum_pos_edge hl0 hq hb0 hl) (cum_tendsto hb hl0 hq.le hb0 hl))
    have := ((part _ (e1 ▸ hstop)).sub (part _ hlr)).const_mul row.n
    simp only [sub_zero, mul_zero] at this
    refine this.congr fun t => ?_
    rw [cum_self]; ring
  · exact Row.adds_continuous h hb hb0 hl ((continuous_exp.tendsto _).comp (w3 hL hL')) (exp_pos _)

/-- The two exceptions. -/
lemma Row.middle_falls (h : row.Legal) (hb : Tendsto b U (𝓝 b0)) (hbp : ∀ᶠ t in U, 0 < b t) (hb0 : 0 ≤ b0) (hl : 0 < row.l ∨ 0 < b0) {L : EReal}
    (hw : Tendsto (fun t => (w t : EReal)) U (𝓝 L)) (hL : row.StartsInside ∧ L = ⊤ ∨ row.EndsOpen ∧ L = ⊥) :
    Tendsto (fun t => row.adds (b t) (exp (w t))) U atBot := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  obtain ⟨w1, w2, w3⟩ := tendsto_real_of hw
  rcases hL with ⟨hS, hL⟩ | ⟨hO, hL⟩
  · have hla := startsInside_lt hS
    have hs := hl.imp_left fun h => h.trans_le hls
    have hw := w2 hL
    have hk := tendsto_exp_atTop.comp hw
    have part : ∀ (p : ℝ) (q : WithTop ℝ), 0 ≤ p → (0 < p ∨ 0 < b0) → (p : WithTop ℝ) < q →
        Tendsto (fun t => onEnd (fun q => log (1 - exp (-(exp (w t) * cum p q (b t))))) q) U (𝓝 0) := by
      intro p q hp hpb hq
      induction q with
      | top => exact tendsto_const_nhds
      | coe q =>
        have hq := WithTop.coe_lt_coe.mp hq
        exact logFail_atTop (hk.atTop_mul_pos (cum_pos_edge hp hq hb0 hpb) (cum_tendsto hb hp hq.le hb0 hpb))
    have c1 := cum_tendsto hb hl0 hls hb0 hl
    have c0 := cum_pos_edge hl0 hla hb0 hl
    -- `log k - k C` falls without end
    have fall : Tendsto (fun t => row.exact * w t - exp (w t) * cum row.l row.aliveAt (b t)) U atBot := by
      have h3 : Tendsto (fun t => w t * (row.exact - exp (w t) / w t * cum row.l row.aliveAt (b t))) U atBot := by
        have h4 : Tendsto (fun t => exp (w t) / w t) U atTop := by
          exact ((tendsto_exp_div_pow_atTop 1).comp hw).congr fun t => by simp
        refine hw.atTop_mul_atBot₀ ?_
        have h5 := (h4.atTop_mul_pos c0 c1)
        have := tendsto_atBot_add_const_left U row.exact (tendsto_neg_atTop_atBot.comp h5)
        exact this.congr fun t => by simp only [Function.comp]; ring
      refine h3.congr' ?_
      filter_upwards [hw.eventually_gt_atTop 0] with t ht
      field_simp
    have rest : Tendsto (fun t => row.exact * (b t * log row.aliveAt - log row.aliveAt) +
        onEnd (fun q => log (1 - exp (-(exp (w t) * cum row.aliveAt q (b t))))) row.goneBy -
        onEnd (fun r => log (1 - exp (-(exp (w t) * cum row.l r (b t))))) row.r) U
        (𝓝 (row.exact * (b0 * log row.aliveAt - log row.aliveAt) + 0 - 0)) :=
      ((Tendsto.const_mul _ ((hb.mul_const _).sub_const _)).add (part _ _ (hl0.trans hls) hs hstop)).sub (part _ _ hl0 hl hlr)
    refine (Tendsto.const_mul_atBot hn (fall.atBot_add rest)).congr fun t => ?_
    unfold Row.adds; rw [log_exp]; ring
  · have hr := Row.rest_tendsto h hb hb0 hl (tendsto_exp_atBot.comp (w1 hL))
    refine ((Tendsto.const_mul_atBot hn (w1 hL)).atBot_add hr).congr' ?_
    filter_upwards [hbp] with t ht
    rw [Row.adds_split h ht.le (Or.inr ht) (exp_pos _), (Row.freeWeight_pos h).1 hO, log_exp]; rfl

end Middle

/-! ## The shape falls to 0, and the unit was watched from the start -/

lemma ends_iff {row : Row} (h : row.Legal) (h0 : row.exact = 0) : (row.EndsInside ↔ row.goneBy < row.r) ∧ row.goneBy ≤ row.r := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  cases seen with
  | failedAt x => simp [Row.exact] at h0
  | running x => exact ⟨⟨fun h => h.elim, fun h => absurd h (lt_irrefl _)⟩, le_rfl⟩
  | failedBy x => exact ⟨Iff.rfl, h.2⟩
  | failedBetween a c => exact ⟨Iff.rfl, h.2.2⟩

/-- A part of a stretch that has almost all of its hazard has almost all of its chance, whatever the hazard. -/
lemma part_tendsto {X : Type*} {U : Filter X} {x rho : X → ℝ} (hx : ∀ᶠ t in U, 0 < x t) (hr : ∀ᶠ t in U, 0 < rho t ∧ rho t ≤ 1)
    (h : Tendsto rho U (𝓝 1)) : Tendsto (fun t => log (1 - exp (-(rho t * x t))) - log (1 - exp (-(x t)))) U (𝓝 0) := by
  have h1 : Tendsto (fun t => log (rho t)) U (𝓝 0) := by simpa using h.log one_ne_zero
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' h1 tendsto_const_nhds ?_ ?_
  · filter_upwards [hx, hr] with t hx hr
    have f1 := fail_pos hx
    have f2 := fail_pos (mul_pos hr.1 hx)
    have k : rho t * (1 - exp (-(x t))) ≤ 1 - exp (-(rho t * x t)) := by
      have := convexOn_exp.2 (mem_univ (-(x t))) (mem_univ (0:ℝ)) hr.1.le (sub_nonneg.mpr hr.2) (by ring)
      simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one, mul_neg] at this
      linarith
    have := log_le_log (mul_pos hr.1 f1) k
    rw [log_mul hr.1.ne' f1.ne'] at this
    linarith
  · filter_upwards [hx, hr] with t hx hr
    have := logFail_mono (mul_pos hr.1 hx) (show rho t * x t ≤ x t by nlinarith)
    linarith

section Start

variable {X : Type*} {U : Filter X} {b v : X → ℝ} {row : Row}

/-- what the row adds in the limit, where the log of its rate `k / b` tends to a number or to one of the infinities -/
noncomputable def Row.startValue (row : Row) (V : EReal) : ℝ := by
  classical exact if V = ⊥ ∨ V = ⊤ then 0 else if row.StartsInside then -(row.n * exp V.toReal) else
    if row.EndsOpen then row.n * log (1 - exp (-exp V.toReal)) else 0

lemma haz_start {b v q : ℝ} (hb : 0 < b) (hq : 0 < q) : exp (v + log b) * cum 0 q b = exp (v + b * log q) := by
  rw [cum_eq_hazSize hb]; unfold hazSize
  rw [zero_rpow hb.ne', exp_add, exp_log hb, exp_add, rpow_def_of_pos hq, mul_comm (log q) b]; field_simp; ring

/-- the log of the cumulative hazard at any age tends to the same -/
lemma start_age (hb : Tendsto b U (𝓝 0)) {V : EReal} (hv : Tendsto (fun t => (v t : EReal)) U (𝓝 V)) (y : ℝ) :
    Tendsto (fun t => ((v t + b t * y : ℝ) : EReal)) U (𝓝 V) := by
  obtain ⟨v1, v2, v3⟩ := tendsto_real_of hv
  have hy : Tendsto (fun t => b t * y) U (𝓝 0) := by simpa using hb.mul_const y
  by_cases h1 : V = ⊥
  · subst h1; exact EReal.tendsto_coe_nhds_bot_iff.mpr ((v1 rfl).atBot_add hy)
  by_cases h2 : V = ⊤
  · subst h2; exact EReal.tendsto_coe_nhds_top_iff.mpr ((v2 rfl).atTop_add hy)
  · have := (v3 h1 h2).add hy
    rw [add_zero] at this
    lift V to ℝ using ⟨h2, h1⟩
    exact EReal.tendsto_coe.mpr this

lemma running_of (h : row.Legal) (hs : row.StartsInside) (hr : row.r = ⊤) (ho : ¬row.EndsOpen) : row.goneBy = ⊤ ∧ row.exact = 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  have hr : r = ⊤ := hr
  subst hr
  cases seen with
  | failedAt x => exact absurd ⟨WithTop.coe_lt_top _, rfl⟩ ho
  | running x => exact ⟨rfl, rfl⟩
  | failedBy x => exact hs.elim
  | failedBetween a c => exact absurd ⟨WithTop.coe_lt_top _, rfl⟩ ho

/-- **The shape falls to 0**, for a unit watched from the start: the limit. -/
lemma Row.start_limit (h : row.Legal) (hl : row.l = 0) (hb : Tendsto b U (𝓝 0)) (hbp : ∀ᶠ t in U, 0 < b t) {V : EReal}
    (hv : Tendsto (fun t => (v t : EReal)) U (𝓝 V)) (h1 : row.StartsInside → row.r = ⊤ ∧ ¬row.EndsOpen ∧ V ≠ ⊤) (h2 : row.EndsOpen → V ≠ ⊥) :
    Tendsto (fun t => row.adds (b t) (exp (v t + log (b t)))) U (𝓝 (row.startValue V)) := by
  classical
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  unfold Row.startValue
  by_cases hs : row.StartsInside
  · obtain ⟨hr, ho, hV⟩ := h1 hs
    obtain ⟨hg, he⟩ := running_of h hs hr ho
    have hla := startsInside_lt hs
    rw [hl] at hla
    have e : ∀ᶠ t in U, -(row.n * exp (v t + b t * log row.aliveAt)) = row.adds (b t) (exp (v t + log (b t))) := by
      filter_upwards [hbp] with t ht
      unfold Row.adds
      rw [hg, hr, he, hl, haz_start ht hla]; simp [onEnd]
    refine Tendsto.congr' e ?_
    obtain ⟨v1, -, v3⟩ := tendsto_real_of (start_age hb hv (log row.aliveAt))
    by_cases hB : V = ⊥
    · rw [ite_eq_left (Or.inl hB)]
      simpa using ((tendsto_exp_atBot.comp (v1 hB)).const_mul row.n).neg
    · rw [ite_eq_right (by tauto), ite_eq_left hs]
      exact (((continuous_exp.tendsto _).comp (v3 hB hV)).const_mul row.n).neg
  · obtain ⟨e1, e2⟩ := not_startsInside h hs
    rw [hl] at e1 hlr
    rw [e1] at hstop
    obtain ⟨hend, hle⟩ := ends_iff h e2
    have e : ∀ t, row.adds (b t) (exp (v t + log (b t))) = row.n *
        (onEnd (fun q => log (1 - exp (-(exp (v t + log (b t)) * cum 0 q (b t))))) row.goneBy -
          onEnd (fun r => log (1 - exp (-(exp (v t + log (b t)) * cum 0 r (b t))))) row.r) := by
      intro t; unfold Row.adds; rw [e1, e2, hl, cum_self]; ring
    simp only [e]
    by_cases hr : row.r = ⊤
    · rw [hr]
      by_cases hg : row.goneBy = ⊤
      · have ho : ¬row.EndsOpen := fun ho => absurd (hend.mp ho.1) (by rw [hg, hr]; exact lt_irrefl _)
        rw [hg]; simp [onEnd, hs, ho, tendsto_const_nhds]
      · have ho : row.EndsOpen := ⟨hend.mpr (by rw [hr]; exact lt_top_iff_ne_top.mpr hg), hr⟩
        obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hg
        rw [← hq] at hstop ⊢
        have hq0 : 0 < q := WithTop.coe_lt_coe.mp hstop
        have e3 : ∀ᶠ t in U, row.n * log (1 - exp (-exp (v t + b t * log q))) = row.n *
            (onEnd (fun q => log (1 - exp (-(exp (v t + log (b t)) * cum 0 q (b t))))) (q : WithTop ℝ) -
              onEnd (fun r => log (1 - exp (-(exp (v t + log (b t)) * cum 0 r (b t))))) ⊤) := by
          filter_upwards [hbp] with t ht
          simp only [onEnd]; rw [haz_start ht hq0, sub_zero]
        refine Tendsto.congr' e3 ?_
        obtain ⟨-, v2, v3⟩ := tendsto_real_of (start_age hb hv (log q))
        by_cases hT : V = ⊤
        · rw [ite_eq_left (Or.inr hT)]
          simpa using (logFail_atTop (tendsto_exp_atTop.comp (v2 hT))).const_mul row.n
        · have hB := h2 ho
          rw [ite_eq_right (by tauto), ite_eq_right hs, ite_eq_left ho]
          exact (logFail_tendsto ((continuous_exp.tendsto _).comp (v3 hB hT)) (exp_pos _)).const_mul row.n
    · have ho : ¬row.EndsOpen := fun ho => hr ho.2
      rw [ite_eq_right hs, ite_eq_right ho, ite_self]
      obtain ⟨r, hr'⟩ := WithTop.ne_top_iff_exists.mp hr
      rw [← hr'] at hle hlr ⊢
      have hg : row.goneBy ≠ ⊤ := ne_top_of_le_ne_top WithTop.coe_ne_top hle
      obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hg
      rw [← hq] at hstop hle ⊢
      have hq0 : 0 < q := WithTop.coe_lt_coe.mp hstop
      have hqr : q ≤ r := WithTop.coe_le_coe.mp hle
      have hr0 : 0 < r := hq0.trans_le hqr
      have hr1 : Tendsto (fun t => exp (b t * (log q - log r))) U (𝓝 1) := by
        have := (continuous_exp.tendsto _).comp (hb.mul_const (log q - log r))
        rw [zero_mul, exp_zero] at this
        exact this
      have k := (part_tendsto (U := U) (x := fun t => exp (v t + b t * log r)) (Eventually.of_forall fun t => exp_pos _)
        (rho := fun t => exp (b t * (log q - log r))) (by
          filter_upwards [hbp] with t ht
          exact ⟨exp_pos _, exp_le_one_iff.mpr (mul_nonpos_of_nonneg_of_nonpos ht.le (sub_nonpos.mpr (log_le_log hq0 hqr)))⟩) hr1).const_mul row.n
      rw [mul_zero] at k
      refine Tendsto.congr' ?_ k
      filter_upwards [hbp] with t ht
      simp only [onEnd]
      rw [haz_start ht hq0, haz_start ht hr0, ← exp_add]
      congr 6; ring_nf

/-- The exceptions: a unit that lived to a later age, and failed or is known only because it failed; one that lived and meets a hazard without limit; one that
failed, in a window without an end, and meets none. -/
lemma Row.start_falls (h : row.Legal) (hl : row.l = 0) (hb : Tendsto b U (𝓝 0)) (hbp : ∀ᶠ t in U, 0 < b t) {V : EReal}
    (hv : Tendsto (fun t => (v t : EReal)) U (𝓝 V))
    (hL : row.StartsInside ∧ (row.r ≠ ⊤ ∨ row.EndsOpen ∨ V = ⊤) ∨ row.EndsOpen ∧ V = ⊥) :
    Tendsto (fun t => row.adds (b t) (exp (v t + log (b t)))) U atBot := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have hlog : Tendsto (fun t => log (b t)) U atBot :=
    tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨hb, hbp⟩)
  -- by the bound `n log b + C`
  have small : ∀ row' : Row, row'.Legal → row'.FromStart → row'.n = row.n → (∀ a b, row'.logLik a b = row.logLik a b) →
      Tendsto (fun t => row.adds (b t) (exp (v t + log (b t)))) U atBot := by
    intro row' h' hf hn' he
    obtain ⟨C, hC⟩ := Row.start_small h' hf
    refine tendsto_atBot_mono' U ?_ (tendsto_atBot_add_const_right U C (Tendsto.const_mul_atBot hn hlog))
    filter_upwards [hbp, hb.eventually_le_const one_pos] with t ht ht1
    rw [← Row.adds_eq h ht, ← he, ← hn']
    exact hC _ _ ht ht1 (div_pos (exp_pos _) ht)
  have inside : row.StartsInside → (row.r ≠ ⊤ ∨ row.EndsOpen) → Tendsto (fun t => row.adds (b t) (exp (v t + log (b t)))) U atBot := by
    intro hs hr
    obtain ⟨seen, l, r, n⟩ := row
    have hl : l = 0 := hl
    subst hl
    cases seen with
    | failedAt x => exact small _ h ⟨rfl, Or.inl ⟨x, rfl⟩⟩ rfl fun _ _ => rfl
    | running x =>
      have hr : r ≠ ⊤ := by
        rcases hr with hr | hr
        · exact hr
        · exact hr.1.elim
      obtain ⟨r, rfl⟩ := WithTop.ne_top_iff_exists.mp hr
      have hs : 0 < x := hs
      exact small ⟨.failedBetween x r, 0, r, n⟩ ⟨hn, le_rfl, hs.le, WithTop.coe_lt_coe.mp h.2.2.2, le_rfl⟩
        ⟨rfl, Or.inr ⟨x, r, rfl, hs⟩⟩ rfl fun _ _ => rfl
    | failedBy x => exact hs.elim
    | failedBetween a c => exact small _ h ⟨rfl, Or.inr ⟨a, c, rfl, hs⟩⟩ rfl fun _ _ => rfl
  by_cases hs : row.StartsInside
  · by_cases hr : row.r ≠ ⊤ ∨ row.EndsOpen
    · exact inside hs hr
    · push Not at hr
      obtain ⟨hg, he⟩ := running_of h hs hr.1 hr.2
      have hV : V = ⊤ := by tauto
      have hla := startsInside_lt hs
      rw [hl] at hla
      obtain ⟨-, v2, -⟩ := tendsto_real_of (start_age hb hv (log row.aliveAt))
      refine (tendsto_neg_atTop_atBot.comp ((tendsto_exp_atTop.comp (v2 hV)).const_mul_atTop hn)).congr' ?_
      filter_upwards [hbp] with t ht
      unfold Row.adds
      rw [hg, hr.1, he, hl, haz_start ht hla]; simp [onEnd]
  · obtain ⟨ho, hV⟩ : row.EndsOpen ∧ V = ⊥ := by tauto
    obtain ⟨e1, e2⟩ := not_startsInside h hs
    rw [hl] at e1 hlr
    rw [e1] at hstop
    have hlt := (ends_iff h e2).1.mp ho.1
    obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hlt.ne_top
    rw [← hq] at hstop
    have hq0 : 0 < q := WithTop.coe_lt_coe.mp hstop
    obtain ⟨v1, -, -⟩ := tendsto_real_of (start_age hb hv (log q))
    refine tendsto_atBot_mono' U ?_ (Tendsto.const_mul_atBot hn (v1 hV))
    filter_upwards [hbp] with t ht
    unfold Row.adds
    rw [e1, e2, hl, cum_self, ← hq, ho.2]
    simp only [onEnd]
    rw [haz_start ht hq0]
    have := logFail_le_log (exp_pos (v t + b t * log q))
    rw [log_exp] at this
    have := mul_le_mul_of_nonneg_left this hn.le
    linarith

end Start

/-! ## The shape grows without limit -/

section Steep

variable {X : Type*} {U : Filter X} {b v : X → ℝ} {row : Row}

/-- The end of what is known, as a number; 1 if it has none. -/
noncomputable def Row.endAge (row : Row) : ℝ := row.stop.untopD 1

/-- what the row adds in the limit, where the log of the cumulative hazard at the start of what is known tends to `A` and at its end to `B` -/
noncomputable def Row.steepValue (row : Row) (A B : EReal) : ℝ := by
  classical exact (if row.StartsInside ∧ A ≠ ⊥ ∧ A ≠ ⊤ then -(row.n * exp A.toReal) else 0) +
    if row.EndsInside ∧ B ≠ ⊥ ∧ B ≠ ⊤ then row.n * log (1 - exp (-exp B.toReal)) else 0

lemma haz_steep {b v p q : ℝ} (hb : 0 < b) (hp : 0 ≤ p) (hq : 0 < q) :
    exp (v + log b) * cum p q b = exp (v + b * log q) * (1 - (p / q) ^ b) := by
  have := (rpow_pos_of_pos hq b).ne'
  rw [cum_eq_hazSize hb, div_rpow hp hq.le]; unfold hazSize
  rw [exp_add, exp_log hb, exp_add, show exp (b * log q) = q ^ b by rw [rpow_def_of_pos hq, mul_comm]]; field_simp

lemma power_to_zero (hb : Tendsto b U atTop) {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : Tendsto (fun t => (p / q) ^ b t) U (𝓝 0) := by
  have hq := hp.trans_lt hpq
  exact (tendsto_rpow_atTop_of_base_lt_one _ (by linarith [div_nonneg hp hq.le]) ((div_lt_one hq).mpr hpq)).comp hb

lemma share_one (hb : Tendsto b U atTop) {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : Tendsto (fun t => 1 - (p / q) ^ b t) U (𝓝 1) := by
  simpa using (power_to_zero hb hp hpq).const_sub 1

lemma share_pos {b p q : ℝ} (hb : 0 < b) (hp : 0 ≤ p) (hpq : p < q) : 0 < 1 - (p / q) ^ b := by
  have hq := hp.trans_lt hpq
  exact sub_pos.mpr (rpow_lt_one (div_nonneg hp hq.le) ((div_lt_one hq).mpr hpq) hb)

/-- the hazard met on a stretch, by the log of the cumulative hazard at its end -/
lemma steep_haz (hb : Tendsto b U atTop) {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) {L : EReal}
    (hv : Tendsto (fun t => ((v t + b t * log q : ℝ) : EReal)) U (𝓝 L)) :
    (L = ⊥ → Tendsto (fun t => exp (v t + log (b t)) * cum p q (b t)) U (𝓝 0)) ∧
    (L = ⊤ → Tendsto (fun t => exp (v t + log (b t)) * cum p q (b t)) U atTop) ∧
    (L ≠ ⊥ → L ≠ ⊤ → Tendsto (fun t => exp (v t + log (b t)) * cum p q (b t)) U (𝓝 (exp L.toReal))) := by
  obtain ⟨v1, v2, v3⟩ := tendsto_real_of hv
  have e : (fun t => exp (v t + b t * log q) * (1 - (p / q) ^ b t)) =ᶠ[U] fun t => exp (v t + log (b t)) * cum p q (b t) := by
    filter_upwards [hb.eventually_gt_atTop 0] with t ht
    exact (haz_steep ht hp (hp.trans_lt hpq)).symm
  have s := share_one hb hp hpq
  refine ⟨fun h => ?_, fun h => ?_, fun h h' => ?_⟩
  · refine Tendsto.congr' e ?_
    simpa using (tendsto_exp_atBot.comp (v1 h)).mul s
  · exact Tendsto.congr' e ((tendsto_exp_atTop.comp (v2 h)).atTop_mul_pos one_pos s)
  · refine Tendsto.congr' e ?_
    have := ((continuous_exp.tendsto _).comp (v3 h h')).mul s
    rw [mul_one] at this
    exact this

/-- At a later age than one at which the cumulative hazard does not vanish it grows without limit. -/
lemma steep_later (hb : Tendsto b U atTop) {q r : ℝ} (hq : 0 < q) (hqr : q < r) {L : EReal}
    (hv : Tendsto (fun t => ((v t + b t * log q : ℝ) : EReal)) U (𝓝 L)) (hL : L ≠ ⊥) :
    Tendsto (fun t => ((v t + b t * log r : ℝ) : EReal)) U (𝓝 ⊤) := by
  obtain ⟨-, v2, v3⟩ := tendsto_real_of hv
  have hd := hb.atTop_mul_const (sub_pos.mpr (log_lt_log hq hqr))
  refine EReal.tendsto_coe_nhds_top_iff.mpr ?_
  have e : ∀ t, (v t + b t * log q) + b t * (log r - log q) = v t + b t * log r := fun t => by ring
  by_cases hT : L = ⊤
  · exact ((v2 hT).atTop_add_atTop hd).congr e
  · exact ((v3 hL hT).add_atTop hd).congr e

lemma stop_of (h0 : row.exact = 0) : row.stop = row.goneBy := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => simp [Row.exact] at h0
  | running x => rfl
  | failedBy x => rfl
  | failedBetween a c => rfl

/-- **The shape grows without limit**, for a row that is not a failure at a known age: the limit. -/
lemma Row.steep_limit (h : row.Legal) (h0 : row.exact = 0) (hb : Tendsto b U atTop) {A B : EReal}
    (hA : Tendsto (fun t => ((v t + b t * log row.aliveAt : ℝ) : EReal)) U (𝓝 A))
    (hB : Tendsto (fun t => ((v t + b t * log row.endAge : ℝ) : EReal)) U (𝓝 B))
    (h1 : row.StartsInside → A ≠ ⊤) (h2 : row.EndsInside → B ≠ ⊥) :
    Tendsto (fun t => row.adds (b t) (exp (v t + log (b t)))) U (𝓝 (row.steepValue A B)) := by
  classical
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  obtain ⟨hend, hle⟩ := ends_iff h h0
  have hs0 := hl0.trans hls
  have hbp := hb.eventually_gt_atTop 0
  have e : ∀ t, row.adds (b t) (exp (v t + log (b t))) = row.n * (-(exp (v t + log (b t)) * cum row.l row.aliveAt (b t))) + row.n *
      (onEnd (fun q => log (1 - exp (-(exp (v t + log (b t)) * cum row.aliveAt q (b t))))) row.goneBy -
        onEnd (fun r => log (1 - exp (-(exp (v t + log (b t)) * cum row.l r (b t))))) row.r) := by
    intro t; unfold Row.adds; rw [h0]; ring
  simp only [e]
  unfold Row.steepValue
  refine Tendsto.add ?_ ?_
  · by_cases hs : row.StartsInside
    · obtain ⟨z1, -, z3⟩ := steep_haz hb hl0 (startsInside_lt hs) hA
      by_cases hbot : A = ⊥
      · rw [ite_eq_right (by tauto)]
        simpa using (z1 hbot).neg.const_mul row.n
      · rw [ite_eq_left ⟨hs, hbot, h1 hs⟩, ← mul_neg]
        exact (z3 hbot (h1 hs)).neg.const_mul row.n
    · rw [ite_eq_right (by tauto), (not_startsInside h hs).1]
      simp only [cum_self, mul_zero, neg_zero]; exact tendsto_const_nhds
  · by_cases hi : row.EndsInside
    · have hlt := hend.mp hi
      obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hlt.ne_top
      have hqe : row.endAge = q := by unfold Row.endAge; rw [stop_of h0, ← hq]; rfl
      rw [hqe] at hB
      rw [← hq] at hstop hlt ⊢
      have hsq := WithTop.coe_lt_coe.mp hstop
      have hq0 : 0 < q := hs0.trans_lt hsq
      obtain ⟨-, z2, z3⟩ := steep_haz hb hs0 hsq hB
      have last : Tendsto (fun t => onEnd (fun r => log (1 - exp (-(exp (v t + log (b t)) * cum row.l r (b t))))) row.r) U (𝓝 0) := by
        generalize hr : row.r = r at hlt hlr
        induction r with
        | top => exact tendsto_const_nhds
        | coe r =>
          have hqr := WithTop.coe_lt_coe.mp hlt
          exact logFail_atTop ((steep_haz hb hl0 (WithTop.coe_lt_coe.mp hlr) (steep_later hb hq0 hqr hB (h2 hi))).2.1 rfl)
      by_cases hT : B = ⊤
      · rw [ite_eq_right (by tauto)]
        have := ((logFail_atTop (z2 hT)).sub last).const_mul row.n
        rw [sub_zero, mul_zero] at this
        exact this
      · rw [ite_eq_left ⟨hi, h2 hi, hT⟩]
        have := ((logFail_tendsto (z3 (h2 hi) hT) (exp_pos _)).sub last).const_mul row.n
        rw [sub_zero] at this
        exact this
    · rw [ite_eq_right (by tauto)]
      have hg : row.goneBy = row.r := le_antisymm hle (not_lt.mp fun h' => hi (hend.mpr h'))
      rw [hg] at hstop ⊢
      generalize row.r = r at hstop hlr
      induction r with
      | top => simp [onEnd, tendsto_const_nhds]
      | coe r =>
        have hsr := WithTop.coe_lt_coe.mp hstop
        have hr0 := hs0.trans_lt hsr
        have hlr := WithTop.coe_lt_coe.mp hlr
        have k := (part_tendsto (U := U) (x := fun t => exp (v t + log (b t)) * cum row.l r (b t)) (by
          filter_upwards [hbp] with t ht
          exact mul_pos (exp_pos _) (cum_pos hl0 hlr ht))
          (rho := fun t => (1 - (row.aliveAt / r) ^ b t) / (1 - (row.l / r) ^ b t)) (by
            filter_upwards [hbp] with t ht
            refine ⟨div_pos (share_pos ht hs0 hsr) (share_pos ht hl0 hlr), (div_le_one (share_pos ht hl0 hlr)).mpr ?_⟩
            have := rpow_le_rpow (div_nonneg hl0 hr0.le) (div_le_div_of_nonneg_right hls hr0.le) ht.le
            linarith) (by
            have := (share_one hb hs0 hsr).div (share_one hb hl0 hlr) one_ne_zero
            rw [div_one] at this
            exact this)).const_mul row.n
        rw [mul_zero] at k
        refine Tendsto.congr' ?_ k
        filter_upwards [hbp] with t ht
        simp only [onEnd]
        rw [haz_steep ht hs0 hr0, haz_steep ht hl0 hr0]
        have := (share_pos ht hl0 hlr).ne'
        congr 6; field_simp

/-- The chance of an early end in its window is at most a multiple of a number that tends to 0. -/
lemma steep_down (hb : Tendsto b U atTop) {s q : ℝ} {r : WithTop ℝ} (hs0 : 0 ≤ s) (hsq : s < q) (hl0 : 0 ≤ row.l)
    (hlr : (row.l : WithTop ℝ) < r) (hlt : (q : WithTop ℝ) < r)
    (hz : Tendsto (fun t => exp (v t + log (b t)) * cum s q (b t)) U (𝓝 0)) :
    ∃ e : X → ℝ, Tendsto e U (𝓝 0) ∧ ∀ᶠ t in U, 0 < e t ∧ log (1 - exp (-(exp (v t + log (b t)) * cum s q (b t)))) -
      onEnd (fun r => log (1 - exp (-(exp (v t + log (b t)) * cum row.l r (b t))))) r ≤ log (8 / 5) + log (e t) := by
  have hq0 : 0 < q := hs0.trans_lt hsq
  have hbp := hb.eventually_gt_atTop 0
  have hzp : ∀ᶠ t in U, 0 < exp (v t + log (b t)) * cum s q (b t) := by
    filter_upwards [hbp] with t ht
    exact mul_pos (exp_pos _) (cum_pos hs0 hsq ht)
  induction r with
  | top =>
    refine ⟨fun t => exp (v t + log (b t)) * cum s q (b t), hz, ?_⟩
    filter_upwards [hzp] with t ht
    have h1 := logFail_le_log ht
    have h2 := log_nonneg (show (1:ℝ) ≤ 8 / 5 by norm_num)
    refine ⟨ht, ?_⟩
    rw [show onEnd (fun r => log (1 - exp (-(exp (v t + log (b t)) * cum row.l r (b t))))) ⊤ = 0 from rfl]
    linarith
  | coe r =>
    have hqr := WithTop.coe_lt_coe.mp hlt
    have hlr := WithTop.coe_lt_coe.mp hlr
    have hr0 := hq0.trans hqr
    have hratio : Tendsto (fun t => (q / r) ^ b t * ((1 - (s / q) ^ b t) / (1 - (row.l / r) ^ b t))) U (𝓝 0) := by
      have := (power_to_zero hb hq0.le hqr).mul ((share_one hb hs0 hsq).div (share_one hb hl0 hlr) one_ne_zero)
      rw [zero_mul] at this; exact this
    have hsum := hz.add hratio
    rw [add_zero] at hsum
    refine ⟨fun t => exp (v t + log (b t)) * cum s q (b t) + (q / r) ^ b t * ((1 - (s / q) ^ b t) / (1 - (row.l / r) ^ b t)), hsum, ?_⟩
    filter_upwards [hbp, hzp] with t ht hzt
    have p1 := rpow_pos_of_pos (div_pos hq0 hr0) (b t)
    have p2 := share_pos ht hs0 hsq
    have p3 := share_pos ht hl0 hlr
    have p4 : 0 < (q / r) ^ b t * ((1 - (s / q) ^ b t) / (1 - (row.l / r) ^ b t)) := by positivity
    have hv : 0 < exp (v t + log (b t)) * cum row.l r (b t) := mul_pos (exp_pos _) (cum_pos hl0 hlr ht)
    have he := add_pos hzt p4
    refine ⟨he, ?_⟩
    have e1 : exp (v t + log (b t)) * cum row.l r (b t) * ((q / r) ^ b t * ((1 - (s / q) ^ b t) / (1 - (row.l / r) ^ b t))) =
        exp (v t + log (b t)) * cum s q (b t) := by
      rw [haz_steep ht hl0 hr0, haz_steep ht hs0 hq0, div_rpow hq0.le hr0.le, exp_add, exp_add,
        show exp (b t * log q) = q ^ b t by rw [rpow_def_of_pos hq0, mul_comm],
        show exp (b t * log r) = r ^ b t by rw [rpow_def_of_pos hr0, mul_comm]]
      have := (rpow_pos_of_pos hr0 (b t)).ne'
      have := p3.ne'
      field_simp
    have k := early_small hzt hv he (by linarith) (by
      rw [mul_add, e1]
      exact le_add_of_nonneg_left (mul_pos hv hzt).le)
    have k2 := logFail_le_log hzt
    rw [show onEnd (fun r => log (1 - exp (-(exp (v t + log (b t)) * cum row.l r (b t))))) (r : WithTop ℝ) =
      log (1 - exp (-(exp (v t + log (b t)) * cum row.l r (b t)))) from rfl]
    linarith

/-- A row that is not a failure at a known age adds no more than the log of the chance to be alive at the start of what is known. -/
lemma Row.adds_le_alive (h : row.Legal) (h0 : row.exact = 0) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    row.adds b k ≤ row.n * -(k * cum row.l row.aliveAt b) := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  obtain ⟨-, hle⟩ := ends_iff h h0
  have hs0 := hl0.trans hls
  have k1 : onEnd (fun q => log (1 - exp (-(k * cum row.aliveAt q b)))) row.goneBy -
      onEnd (fun r => log (1 - exp (-(k * cum row.l r b)))) row.r ≤ 0 := by
    refine sub_nonpos.mpr ?_
    generalize row.goneBy = g at hstop hle
    generalize row.r = r at hlr hle
    induction r with
    | top =>
      induction g with
      | top =>
        show (0:ℝ) ≤ 0
        exact le_rfl
      | coe q =>
        have hq := WithTop.coe_lt_coe.mp hstop
        have := exp_pos (-(k * cum row.aliveAt q b))
        exact log_nonpos (fail_pos (mul_pos hk (cum_pos hs0 hq hb))).le (by linarith)
    | coe r =>
      induction g with
      | top => exact absurd hle (by simp)
      | coe q =>
        have hq := WithTop.coe_lt_coe.mp hstop
        have hqr : q ≤ r := WithTop.coe_le_coe.mp hle
        have hc : cum row.aliveAt q b ≤ cum row.l r b := by
          rw [cum_eq_hazSize hb, cum_eq_hazSize hb]
          unfold hazSize
          have := rpow_le_rpow (hs0.trans hq.le) hqr hb.le
          have := rpow_le_rpow hl0 hls hb.le
          exact div_le_div_of_nonneg_right (by linarith) hb.le
        exact logFail_mono (mul_pos hk (cum_pos hs0 hq hb)) (mul_le_mul_of_nonneg_left hc hk.le)
  unfold Row.adds
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  rw [h0, zero_mul]
  linarith

/-- And no more than the log of the chance to have failed by its end. -/
lemma Row.adds_le_gone (h : row.Legal) (h0 : row.exact = 0) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) {q : ℝ} (hq : row.goneBy = q) :
    row.adds b k ≤ row.n * (log (1 - exp (-(k * cum row.aliveAt q b))) - onEnd (fun r => log (1 - exp (-(k * cum row.l r b)))) row.r) := by
  obtain ⟨hn, hl0, hls, -⟩ := Row.parts h
  unfold Row.adds
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have h1 : 0 ≤ cum row.l row.aliveAt b := by
    rcases hls.eq_or_lt with hh | hh
    · rw [← hh, cum_self]
    · exact (cum_pos hl0 hh hb).le
  have h2 := mul_nonneg hk.le h1
  rw [h0, zero_mul, hq, show onEnd (fun q => log (1 - exp (-(k * cum row.aliveAt q b)))) (q : WithTop ℝ) =
    log (1 - exp (-(k * cum row.aliveAt q b))) from rfl]
  linarith

/-- The exceptions: a unit that lived to a later age meets a hazard without limit, or one that failed sooner than its window ends meets none. -/
lemma Row.steep_falls (h : row.Legal) (h0 : row.exact = 0) (hb : Tendsto b U atTop) {A B : EReal}
    (hA : Tendsto (fun t => ((v t + b t * log row.aliveAt : ℝ) : EReal)) U (𝓝 A))
    (hB : Tendsto (fun t => ((v t + b t * log row.endAge : ℝ) : EReal)) U (𝓝 B))
    (hL : row.StartsInside ∧ A = ⊤ ∨ row.EndsInside ∧ B = ⊥) :
    Tendsto (fun t => row.adds (b t) (exp (v t + log (b t)))) U atBot := by
  obtain ⟨hn, hl0, hls, hstop, hlr, -⟩ := Row.parts h
  have hs0 := hl0.trans hls
  have hbp := hb.eventually_gt_atTop 0
  rcases hL with ⟨hs, hA'⟩ | ⟨hi, hB'⟩
  · have hz := (steep_haz hb hl0 (startsInside_lt hs) hA).2.1 hA'
    have hz' : Tendsto (fun t => row.n * -(exp (v t + log (b t)) * cum row.l row.aliveAt (b t))) U atBot :=
      Tendsto.const_mul_atBot hn (tendsto_neg_atTop_atBot.comp hz)
    refine tendsto_atBot_mono' U ?_ hz'
    filter_upwards [hbp] with t ht
    exact Row.adds_le_alive h h0 ht (exp_pos _)
  · have hlt := (ends_iff h h0).1.mp hi
    obtain ⟨q, hq⟩ := WithTop.ne_top_iff_exists.mp hlt.ne_top
    have hqe : row.endAge = q := by unfold Row.endAge; rw [stop_of h0, ← hq]; rfl
    rw [hqe] at hB
    rw [← hq] at hstop hlt
    have hsq := WithTop.coe_lt_coe.mp hstop
    have hz := (steep_haz hb hs0 hsq hB).1 hB'
    obtain ⟨e, he, hle⟩ := steep_down (row := row) hb hs0 hsq hl0 hlr hlt hz
    have hlog : Tendsto (fun t => log (e t)) U atBot :=
      tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨he, hle.mono fun t h => h.1⟩)
    have hz' : Tendsto (fun t => row.n * (log (8 / 5) + log (e t))) U atBot :=
      Tendsto.const_mul_atBot hn (tendsto_atBot_add_const_left U (log (8 / 5)) hlog)
    refine tendsto_atBot_mono' U ?_ hz'
    filter_upwards [hbp, hle] with t ht h'
    exact (Row.adds_le_gone h h0 ht (exp_pos _) hq.symm).trans (mul_le_mul_of_nonneg_left h'.2 hn.le)

end Steep

end Surpyval

#print axioms Surpyval.Row.middle_limit
#print axioms Surpyval.Row.middle_falls
#print axioms Surpyval.Row.start_limit
#print axioms Surpyval.Row.start_falls
#print axioms Surpyval.Row.steep_limit
#print axioms Surpyval.Row.steep_falls
