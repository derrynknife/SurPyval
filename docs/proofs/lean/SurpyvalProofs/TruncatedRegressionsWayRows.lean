import SurpyvalProofs.TruncatedRegressionsZeros
import SurpyvalProofs.TruncatedRegressionsTails
import SurpyvalProofs.LimitRows

/-!
# What a row tends to when the parameters run off

For Theorems 19 and 20 of `docs/proofs/truncated_regressions.rst`: the limits of what one row adds, by where its own numbers go.

* `b → ∞` (steep ways), for any law with a peak: `steep_before`, `steep_after`, `steep_row`;
* `b` stays and `μ` runs off (tail ways), logistic: `tail_down`, and `logis_turned` for the mirror image;
* `b → 0` (the flat way), logistic: in `TruncatedRegressionsFlatRows.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

variable {X : Type*} {U : Filter X} {μ b : X → ℝ} {F g ψ : ℝ → ℝ}

lemma rowTerm_eq (F g : ℝ → ℝ) (row : LineRow) (μ b : ℝ) : rowTerm F g row μ b = log (seenChance F g row μ b) - log (chanceIn F μ b row.l row.r) := by
  unfold rowTerm seenChance; cases row.seen <;> rfl

lemma seen_pos_of (h : LogConcaveLaw F g ψ) {row : LineRow} (hr : row.Legal) {μ b : ℝ} (hb : 0 < b) : 0 < seenChance F g row μ b := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact mul_pos hb (h.pos _)
  | within A B => exact chanceIn_pos h hb hr.2.2.1

/-- The log of a share that goes to 0 falls to minus infinity. -/
lemma log_share_falls {s w : X → ℝ} (hs : ∀ᶠ t in U, 0 < s t) (hw : ∀ᶠ t in U, 0 < w t) (h : Tendsto (fun t => s t / w t) U (𝓝 0)) : Tendsto (fun t => log (s t) - log (w t)) U atBot := by
  have a : Tendsto (fun t => s t / w t) U (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨h, by filter_upwards [hs, hw] with t h1 h2 using div_pos h1 h2⟩
  refine (tendsto_log_nhdsGT_zero.comp a).congr' ?_
  filter_upwards [hs, hw] with t h1 h2 using log_div h1.ne' h2.ne'

lemma log_share_tends {s w : X → ℝ} {c : ℝ} (hc : 0 < c) (hs : ∀ᶠ t in U, 0 < s t) (hw : ∀ᶠ t in U, 0 < w t) (h : Tendsto (fun t => s t / w t) U (𝓝 c)) :
    Tendsto (fun t => log (s t) - log (w t)) U (𝓝 (log c)) := by
  refine ((continuousAt_log hc.ne').tendsto.comp h).congr' ?_
  filter_upwards [hs, hw] with t h1 h2 using log_div h1.ne' h2.ne'

/-! ## The shape grows without limit -/

/-- Below 0 the log of `F` rises at least at a fixed rate. -/
lemma log_F_rises (h : Peaked F g ψ) {u v : ℝ} (huv : u ≤ v) (hv : v ≤ 0) : F u ≤ F v * exp (-(g 0 / F 0 * (v - u))) := by
  have anti : Antitone fun z => g z / F z := antitone_of_deriv_nonpos (fun z => (h.hasDeriv_log_below z).2.differentiableAt) fun z => by
    rw [(h.hasDeriv_log_below z).2.deriv]
    exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (h.pos z).le (by linarith [(h.below z).1])) (sq_nonneg _)
  have := (convex_Icc u v).mul_sub_le_image_sub_of_le_deriv (f := fun z => log (F z)) (fun z _ => (h.hasDeriv_log_below z).1.continuousAt.continuousWithinAt)
    (fun z _ => (h.hasDeriv_log_below z).1.differentiableAt.differentiableWithinAt) (C := g 0 / F 0)
    (fun z hz => by rw [interior_Icc] at hz; rw [(h.hasDeriv_log_below z).1.deriv]; exact anti (hz.2.le.trans hv)) u ⟨le_rfl, huv⟩ v ⟨huv, le_rfl⟩ huv
  have e : log (F u) ≤ log (F v) + -(g 0 / F 0 * (v - u)) := by linarith
  calc F u = exp (log (F u)) := (exp_log (h.F_pos u)).symm
    _ ≤ exp (log (F v) + -(g 0 / F 0 * (v - u))) := exp_le_exp.2 e
    _ = _ := by rw [exp_add, exp_log (h.F_pos v)]

section steep
variable (hb : Tendsto b U atTop)
include hb

lemma steep_ends (h : LogConcaveLaw F g ψ) {l r : EReal} {a : ℝ} {ζ : ℝ} (hz : Tendsto (fun t => μ t + b t * a) U (𝓝 ζ)) :
    (l < a → Tendsto (fun t => failedBy F (μ t) (b t) l) U (𝓝 0)) ∧ ((a : EReal) < r → Tendsto (fun t => failedBy F (μ t) (b t) r) U (𝓝 1)) := by
  constructor
  · intro hl
    induction l with
    | bot => simp only [failedBy_bot]; exact tendsto_const_nhds
    | top => exact absurd hl (not_lt.2 le_top)
    | coe l =>
      have hl := EReal.coe_lt_coe_iff.1 hl
      simp only [failedBy_coe]
      refine h.low.comp ?_
      have : Tendsto (fun t => (μ t + b t * a) + b t * (l - a)) U atBot := hz.add_atBot (hb.atTop_mul_const_of_neg (sub_neg.2 hl))
      exact this.congr fun t => by ring
  · intro hr
    induction r with
    | bot => exact absurd hr (not_lt.2 bot_le)
    | top => simp only [failedBy_top]; exact tendsto_const_nhds
    | coe r =>
      have hr := EReal.coe_lt_coe_iff.1 hr
      simp only [failedBy_coe]
      refine h.high.comp ?_
      have : Tendsto (fun t => (μ t + b t * a) + b t * (r - a)) U atTop := hz.add_atTop (hb.atTop_mul_const (sub_pos.2 hr))
      exact this.congr fun t => by ring

/-- **The share before an age** `a` inside the window: `F(ζ)` if `z_a → ζ`, and 0 if `z_a → -∞`. -/
lemma steep_before (h : Peaked F g ψ) {l r : EReal} {a : ℝ} (hl : l < a) (hr : (a : EReal) < r) :
    (∀ ζ, Tendsto (fun t => μ t + b t * a) U (𝓝 ζ) → Tendsto (fun t => chanceIn F (μ t) (b t) l a / chanceIn F (μ t) (b t) l r) U (𝓝 (F ζ))) ∧
      (Tendsto (fun t => μ t + b t * a) U atBot → Tendsto (fun t => chanceIn F (μ t) (b t) l a / chanceIn F (μ t) (b t) l r) U (𝓝 0)) := by
  have hL := h.toLogConcaveLaw
  constructor
  · intro ζ hz
    obtain ⟨e1, e2⟩ := steep_ends hb hL (l := l) (r := r) hz
    have cF : Continuous F := continuous_iff_continuousAt.2 fun z => (h.density z).continuousAt
    have e3 : Tendsto (fun t => failedBy F (μ t) (b t) a) U (𝓝 (F ζ)) := (cF.tendsto ζ).comp hz
    have := (e3.sub (e1 hl)).div ((e2 hr).sub (e1 hl)) (by norm_num)
    rw [sub_zero, sub_zero, div_one] at this
    exact this
  · intro hz
    -- at most `F(z_a) / F(z_r)`
    have b0 : ∀ᶠ t in U, 0 < b t := hb.eventually_gt_atTop 0
    have up : ∀ᶠ t in U, chanceIn F (μ t) (b t) l a / chanceIn F (μ t) (b t) l r ≤ failedBy F (μ t) (b t) a / failedBy F (μ t) (b t) r := by
      filter_upwards [b0] with t ht
      have p1 := chanceIn_pos (μ := μ t) hL ht (hl.trans hr)
      have p0 := failedBy_mono' (μ := μ t) hL ht (bot_le (a := l))
      have p2 := failedBy_mono (μ := μ t) hL ht (hl.trans hr)
      have p3 := failedBy_mono (μ := μ t) hL ht hr
      rw [failedBy_bot] at p0
      rw [div_le_div_iff₀ p1 (p0.trans_lt p2)]
      unfold chanceIn; nlinarith
    have lim : Tendsto (fun t => failedBy F (μ t) (b t) a / failedBy F (μ t) (b t) r) U (𝓝 0) := by
      have Fa : Tendsto (fun t => failedBy F (μ t) (b t) a) U (𝓝 0) := h.low.comp hz
      induction r with
      | bot => exact absurd hr (not_lt.2 bot_le)
      | top => simpa using Fa
      | coe r =>
        have hr' := EReal.coe_lt_coe_iff.1 hr
        set c := g 0 / F 0 with hc
        have c0 : 0 < c := div_pos (h.pos 0) (h.F_pos 0)
        -- `z_r ≥ 0`: over `F(0)`; `z_r ≤ 0`: the ratio is at most `e^(-c b (r - a))`
        have k1 : Tendsto (fun t => F (μ t + b t * a) / F 0) U (𝓝 0) := by simpa using Fa.div_const (F 0)
        have k2 : Tendsto (fun t => exp (-(c * (b t * (r - a))))) U (𝓝 0) :=
          tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp ((hb.atTop_mul_const (sub_pos.2 hr')).const_mul_atTop c0))
        have k3 := k1.add k2
        rw [add_zero] at k3
        refine squeeze_zero' ?_ ?_ k3
        · filter_upwards with t; exact div_nonneg (h.F_pos _).le (h.F_pos _).le
        · filter_upwards [b0] with t ht
          simp only [failedBy_coe]
          have z : μ t + b t * a ≤ μ t + b t * r := by have := mul_le_mul_of_nonneg_left hr'.le ht.le; linarith
          have e1 := exp_pos (-(c * (b t * (r - a))))
          have e2 : 0 ≤ F (μ t + b t * a) / F 0 := div_nonneg (h.F_pos _).le (h.F_pos _).le
          rcases le_total 0 (μ t + b t * r) with hs | hs
          · have := div_le_div_of_nonneg_left (h.F_pos (μ t + b t * a)).le (h.F_pos 0) (h.strictMono.monotone hs)
            linarith
          · have := log_F_rises h z hs
            rw [show μ t + b t * r - (μ t + b t * a) = b t * (r - a) by ring] at this
            have k4 : F (μ t + b t * a) / F (μ t + b t * r) ≤ exp (-(c * (b t * (r - a)))) := by
              rw [div_le_iff₀ (h.F_pos _)]; exact this.trans (le_of_eq (mul_comm _ _))
            linarith
    refine squeeze_zero' ?_ up lim
    filter_upwards [b0] with t ht
    exact div_nonneg (chanceIn_nonneg hL ht hl.le) (chanceIn_nonneg hL ht (hl.trans hr).le)

/-- **The share after an age** `a` inside the window: `1 - F(ζ)` if `z_a → ζ`, and 0 if `z_a → ∞`. -/
lemma steep_after (h : Peaked F g ψ) {l r : EReal} {a : ℝ} (hl : l < a) (hr : (a : EReal) < r) :
    (∀ ζ, Tendsto (fun t => μ t + b t * a) U (𝓝 ζ) → Tendsto (fun t => chanceIn F (μ t) (b t) a r / chanceIn F (μ t) (b t) l r) U (𝓝 (1 - F ζ))) ∧
      (Tendsto (fun t => μ t + b t * a) U atTop → Tendsto (fun t => chanceIn F (μ t) (b t) a r / chanceIn F (μ t) (b t) l r) U (𝓝 0)) := by
  have k := steep_before (F := fun z => 1 - F (-z)) (μ := fun t => -μ t) hb h.flip (l := -r) (r := -l) (a := -a) (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.2 hr)
    (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.2 hl)
  simp only [EReal.coe_neg, chanceIn_flip] at k
  refine ⟨fun ζ hz => ?_, fun hz => k.2 (tendsto_neg_atTop_atBot.comp hz |>.congr fun t => by simp only [Function.comp]; ring)⟩
  have := k.1 (-ζ) (hz.neg.congr fun t => by ring)
  simpa using this

/-- **A range in a steep limit.** Its row falls to minus infinity if `z → ∞` at the start that is inside the window, or `z → -∞` at the end that is. If not, it tends to `log(1 - F(ζ))` where the start
has a finite limit `ζ`, to `log F(ζ)` where the end has, and to 0 where neither has. -/
lemma steep_row [U.NeBot] (h : Peaked F g ψ) {l r A B : EReal} {n : ℝ} (hr : (⟨.within A B, l, r, n⟩ : LineRow).Legal) {Zs Ze : EReal}
    (hs : ∀ a : ℝ, A = a → l < A → Tendsto (fun t => ((μ t + b t * a : ℝ) : EReal)) U (𝓝 Zs)) (he : ∀ e : ℝ, B = e → B < r → Tendsto (fun t => ((μ t + b t * e : ℝ) : EReal)) U (𝓝 Ze)) :
    ((l < A ∧ Zs = ⊤ ∨ B < r ∧ Ze = ⊥) → Tendsto (fun t => rowTerm F g ⟨.within A B, l, r, n⟩ (μ t) (b t)) U atBot) ∧
      (¬(l < A ∧ Zs = ⊤ ∨ B < r ∧ Ze = ⊥) → Tendsto (fun t => rowTerm F g ⟨.within A B, l, r, n⟩ (μ t) (b t)) U
        (𝓝 ((by classical exact if l < A ∧ Zs ≠ ⊥ then log (1 - F Zs.toReal) else 0) + (by classical exact if B < r ∧ Ze ≠ ⊤ then log (F Ze.toReal) else 0)))) := by
  classical
  have hL := h.toLogConcaveLaw
  obtain ⟨-, hlA, hAB, hBr⟩ := hr
  simp only at hlA hAB hBr
  have b0 : ∀ᶠ t in U, 0 < b t := hb.eventually_gt_atTop 0
  have hlr : l < r := hlA.trans_lt (hAB.trans_le hBr)
  have ps : ∀ᶠ t in U, 0 < chanceIn F (μ t) (b t) A B := b0.mono fun t ht => chanceIn_pos hL ht hAB
  have pw : ∀ᶠ t in U, 0 < chanceIn F (μ t) (b t) l r := b0.mono fun t ht => chanceIn_pos hL ht hlr
  -- the ends that are inside are finite
  have realA : l < A → ∃ a : ℝ, A = a := fun hl => by
    induction A with
    | bot => exact absurd hl (not_lt.2 bot_le)
    | top => exact absurd hAB (not_lt.2 le_top)
    | coe a => exact ⟨a, rfl⟩
  have realB : B < r → ∃ e : ℝ, B = e := fun hl => by
    induction B with
    | bot => exact absurd hAB (not_lt.2 bot_le)
    | top => exact absurd hl (not_lt.2 le_top)
    | coe a => exact ⟨a, rfl⟩
  show (_ → Tendsto (fun t => log (chanceIn F (μ t) (b t) A B) - log (chanceIn F (μ t) (b t) l r)) U atBot) ∧
    (_ → Tendsto (fun t => log (chanceIn F (μ t) (b t) A B) - log (chanceIn F (μ t) (b t) l r)) U _)
  constructor
  · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
    · obtain ⟨a, rfl⟩ := realA h1
      have t1 := (tendsto_real_of (hs a rfl h1)).2.1 h2
      have t2 := (steep_after hb h h1 (hAB.trans_le hBr)).2 t1
      refine log_share_falls ps pw (squeeze_zero' ?_ ?_ t2)
      · filter_upwards [ps, pw] with t a b using (div_pos a b).le
      · filter_upwards [b0, pw] with t a b' using div_le_div_of_nonneg_right (chanceIn_mono hL a le_rfl hBr) b'.le
    · obtain ⟨e, rfl⟩ := realB h1
      have t1 := (tendsto_real_of (he e rfl h1)).1 h2
      have t2 := (steep_before hb h (hlA.trans_lt hAB) h1).2 t1
      refine log_share_falls ps pw (squeeze_zero' ?_ ?_ t2)
      · filter_upwards [ps, pw] with t a b using (div_pos a b).le
      · filter_upwards [b0, pw] with t a b' using div_le_div_of_nonneg_right (chanceIn_mono hL a hlA le_rfl) b'.le
  · intro hn
    push Not at hn
    -- the share before the start, and after the end
    have t1 : Tendsto (fun t => chanceIn F (μ t) (b t) l A / chanceIn F (μ t) (b t) l r) U (𝓝 (if l < A ∧ Zs ≠ ⊥ then F Zs.toReal else 0)) := by
      by_cases h1 : l < A
      · obtain ⟨a, rfl⟩ := realA h1
        have k := steep_before hb h h1 (hAB.trans_le hBr) (μ := μ) (b := b)
        have lim := tendsto_real_of (hs a rfl h1)
        by_cases h2 : Zs = ⊥
        · rw [ite_eq_right fun hh => hh.2 h2]; exact k.2 (lim.1 h2)
        · rw [ite_eq_left ⟨h1, h2⟩]; exact k.1 _ (lim.2.2 h2 (hn.1 h1))
      · rw [ite_eq_right fun hh => h1 hh.1, le_antisymm (not_lt.1 h1) hlA]
        simp only [chanceIn_self, zero_div]; exact tendsto_const_nhds
    have t2 : Tendsto (fun t => chanceIn F (μ t) (b t) B r / chanceIn F (μ t) (b t) l r) U (𝓝 (if B < r ∧ Ze ≠ ⊤ then 1 - F Ze.toReal else 0)) := by
      by_cases h1 : B < r
      · obtain ⟨e, rfl⟩ := realB h1
        have k := steep_after hb h (hlA.trans_lt hAB) h1 (μ := μ) (b := b)
        have lim := tendsto_real_of (he e rfl h1)
        by_cases h2 : Ze = ⊤
        · rw [ite_eq_right fun hh => hh.2 h2]; exact k.2 (lim.2.1 h2)
        · rw [ite_eq_left ⟨h1, h2⟩]; exact k.1 _ (lim.2.2 (hn.2 h1) h2)
      · rw [ite_eq_right fun hh => h1 hh.1, le_antisymm hBr (not_lt.1 h1)]
        simp only [chanceIn_self, zero_div]; exact tendsto_const_nhds
    have t3 : Tendsto (fun t => chanceIn F (μ t) (b t) A B / chanceIn F (μ t) (b t) l r) U
        (𝓝 (1 - (if l < A ∧ Zs ≠ ⊥ then F Zs.toReal else 0) - (if B < r ∧ Ze ≠ ⊤ then 1 - F Ze.toReal else 0))) := by
      refine ((tendsto_const_nhds.sub t1).sub t2).congr' ?_
      filter_upwards [pw] with t ht
      have e1 := chanceIn_add F (μ t) (b t) l A B
      have e2 := chanceIn_add F (μ t) (b t) l B r
      field_simp; linarith
    -- not both ends have finite limits
    have one : ¬((l < A ∧ Zs ≠ ⊥) ∧ (B < r ∧ Ze ≠ ⊤)) := by
      rintro ⟨⟨h1, h2⟩, h3, h4⟩
      obtain ⟨a, rfl⟩ := realA h1
      obtain ⟨e, rfl⟩ := realB h3
      have l1 := (tendsto_real_of (hs a rfl h1)).2.2 h2 (hn.1 h1)
      have l2 := (tendsto_real_of (he e rfl h3)).2.2 (hn.2 h3) h4
      have l3 : Tendsto (fun t => b t * (e - a)) U atTop := hb.atTop_mul_const (sub_pos.2 (EReal.coe_lt_coe_iff.1 hAB))
      have l4 : Tendsto (fun t => b t * (e - a)) U (𝓝 (Ze.toReal - Zs.toReal)) := (l2.sub l1).congr fun t => by ring
      exact not_tendsto_nhds_of_tendsto_atTop l3 _ l4
    by_cases c1 : l < A ∧ Zs ≠ ⊥
    · have c2 : ¬(B < r ∧ Ze ≠ ⊤) := fun hh => one ⟨c1, hh⟩
      rw [ite_eq_left c1, ite_eq_right c2] at t3 ⊢
      rw [add_zero]
      rw [sub_zero] at t3
      exact log_share_tends (sub_pos.2 (h.F_lt_one _)) ps pw t3
    · rw [ite_eq_right c1] at t3 ⊢
      rw [zero_add]
      by_cases c2 : B < r ∧ Ze ≠ ⊤
      · rw [ite_eq_left c2] at t3 ⊢
        rw [show (1 : ℝ) - 0 - (1 - F Ze.toReal) = F Ze.toReal by ring] at t3
        exact log_share_tends (h.F_pos _) ps pw t3
      · rw [ite_eq_right c2] at t3 ⊢
        rw [show (1 : ℝ) - 0 - 0 = 1 by ring] at t3
        have := log_share_tends one_pos ps pw t3
        rwa [log_one] at this

end steep

/-! ## The logistic law: the shape stays and the predictor runs off -/

/-- `∫_{-∞}^v b e^(b u) du`: `e^(b v)`, and 0 for `v = -∞`. -/
noncomputable def expUpTo (b : ℝ) : EReal → ℝ
  | (v : ℝ) => exp (b * v)
  | _ => 0

@[simp] lemma expUpTo_bot (b : ℝ) : expUpTo b ⊥ = 0 := rfl
@[simp] lemma expUpTo_coe (b v : ℝ) : expUpTo b (v : EReal) = exp (b * v) := rfl

lemma expUpTo_mono {b : ℝ} (hb : 0 < b) {A B : EReal} (h : A < B) (hB : B < ⊤) : expUpTo b A < expUpTo b B := by
  induction B with
  | bot => exact absurd h (not_lt.2 bot_le)
  | top => exact absurd hB (lt_irrefl _)
  | coe B => induction A with
    | bot => simpa using exp_pos _
    | top => exact absurd h (not_lt.2 le_top)
    | coe A => exact exp_lt_exp.2 (mul_lt_mul_of_pos_left (EReal.coe_lt_coe_iff.1 h) hb)

/-- What is known of a row under the density `b e^(b v)`: the chance of its range, or the density at its age. -/
noncomputable def expSeen (b : ℝ) (row : LineRow) : ℝ := match row.seen with
  | .at s => b * exp (b * s)
  | .within A B => expUpTo b B - expUpTo b A

/-- The log of the share of a row in its window, whose end is finite, under the density in proportion to `e^(b v)`. -/
noncomputable def expShare (b : ℝ) (row : LineRow) : ℝ := log (expSeen b row) - log (expUpTo b row.r - expUpTo b row.l)

lemma expSeen_pos {b : ℝ} (hb : 0 < b) {row : LineRow} (hw : ∀ A B, row.seen = .within A B → A < B ∧ B < ⊤) : 0 < expSeen b row := by
  unfold expSeen
  cases e : row.seen with
  | «at» s => exact mul_pos hb (exp_pos _)
  | within A B => obtain ⟨a, c⟩ := hw A B e; exact sub_pos.2 (expUpTo_mono hb a c)

section tail
variable {b0 : ℝ} (h0 : 0 < b0) (hb : Tendsto b U (𝓝 b0))
include h0 hb

omit h0 in
/-- As `μ → -∞` the chance to have failed by `v` goes as `e^μ e^(b v)`. -/
lemma tail_failed (hμ : Tendsto μ U atBot) {v : EReal} (hv : v < ⊤) : Tendsto (fun t => exp (-μ t) * failedBy logisF (μ t) (b t) v) U (𝓝 (expUpTo b0 v)) := by
  induction v with
  | bot => simp only [failedBy_bot, mul_zero, expUpTo_bot]; exact tendsto_const_nhds
  | top => exact absurd hv (lt_irrefl _)
  | coe v =>
    simp only [failedBy_coe, expUpTo_coe]
    have z : Tendsto (fun t => μ t + b t * v) U atBot := hμ.atBot_add (hb.mul_const v)
    have k : Tendsto (fun t => exp (b t * v) / (1 + exp (μ t + b t * v))) U (𝓝 (exp (b0 * v) / (1 + 0))) :=
      ((continuous_exp.tendsto _).comp (hb.mul_const v)).div ((tendsto_exp_atBot.comp z).const_add 1) (by norm_num)
    rw [add_zero, div_one] at k
    refine k.congr fun t => ?_
    rw [logisF_eq, ← mul_div_assoc, ← exp_add]; ring_nf

omit h0 in
lemma tail_density (hμ : Tendsto μ U atBot) (s : ℝ) : Tendsto (fun t => exp (-μ t) * (b t * logisDens (μ t + b t * s))) U (𝓝 (b0 * exp (b0 * s))) := by
  have k := tail_failed hb hμ (v := s) (EReal.coe_lt_top s)
  simp only [failedBy_coe, expUpTo_coe] at k
  have z : Tendsto (fun t => μ t + b t * s) U atBot := hμ.atBot_add (hb.mul_const s)
  have k2 := (hb.mul k).mul ((logis_tame.low.comp z).const_sub 1)
  rw [sub_zero, mul_one] at k2
  refine k2.congr fun t => ?_
  simp only [Function.comp]
  rw [show logisDens (μ t + b t * s) = logisF (μ t + b t * s) * (1 - logisF (μ t + b t * s)) from rfl]; ring

/-- **The predictor goes down**: a row whose window ends tends to its share under `e^(b v)`; in a window without an end a unit that failed by some age falls to minus infinity, and one still running tends
to 0. -/
lemma tail_down [U.NeBot] (hμ : Tendsto μ U atBot) {row : LineRow} (hlr : row.l < row.r) (hw : ∀ A B, row.seen = .within A B → A < B ∧ B ≤ row.r) :
    (row.r < ⊤ → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U (𝓝 (expShare b0 row))) ∧
      (row.r = ⊤ → (row.EndsInside → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U atBot) ∧
        (¬row.EndsInside → Tendsto (fun t => rowTerm logisF logisDens row (μ t) (b t)) U (𝓝 0))) := by
  have b0' : ∀ᶠ t in U, 0 < b t := hb.eventually (lt_mem_nhds h0)
  have hL := logis_tame.toLogConcaveLaw
  have ps : ∀ᶠ t in U, 0 < seenChance logisF logisDens row (μ t) (b t) := b0'.mono fun t ht => by
    unfold seenChance
    cases e : row.seen with
    | «at» y => exact mul_pos ht (logis_tame.pos _)
    | within A B => exact chanceIn_pos hL ht (hw A B e).1
  have pw : ∀ᶠ t in U, 0 < chanceIn logisF (μ t) (b t) row.l row.r := b0'.mono fun t ht => chanceIn_pos hL ht hlr
  constructor
  · intro hr
    have s1 : Tendsto (fun t => exp (-μ t) * seenChance logisF logisDens row (μ t) (b t)) U (𝓝 (expSeen b0 row)) := by
      unfold seenChance expSeen
      cases e : row.seen with
      | «at» y => exact tail_density hb hμ y
      | within A B =>
        obtain ⟨a, c⟩ := hw A B e
        have := (tail_failed hb hμ (c.trans_lt hr)).sub (tail_failed hb hμ (a.trans_le le_top))
        exact this.congr fun t => by unfold chanceIn; ring
    have s2 : Tendsto (fun t => exp (-μ t) * chanceIn logisF (μ t) (b t) row.l row.r) U (𝓝 (expUpTo b0 row.r - expUpTo b0 row.l)) := by
      have := (tail_failed hb hμ hr).sub (tail_failed hb hμ (hlr.trans_le le_top))
      exact this.congr fun t => by unfold chanceIn; ring
    have p1 := expSeen_pos h0 (row := row) fun A B e => ⟨(hw A B e).1, (hw A B e).2.trans_lt hr⟩
    have p2 := sub_pos.2 (expUpTo_mono h0 hlr hr)
    refine ((s1.log p1.ne').sub (s2.log p2.ne')).congr' ?_
    filter_upwards [ps, pw] with t h1 h2
    rw [rowTerm_eq, log_mul (exp_pos _).ne' h1.ne', log_mul (exp_pos _).ne' h2.ne']; ring
  · intro hr
    have small : ∀ v : EReal, v < ⊤ → Tendsto (fun t => failedBy logisF (μ t) (b t) v) U (𝓝 0) := fun v hv => by
      have := (tail_failed hb hμ hv).mul (tendsto_exp_atBot.comp hμ)
      rw [mul_zero] at this
      refine this.congr fun t => ?_
      simp only [Function.comp]
      rw [mul_right_comm, ← exp_add]; simp
    have wn : Tendsto (fun t => chanceIn logisF (μ t) (b t) row.l row.r) U (𝓝 1) := by
      have := (small row.l (hr ▸ hlr)).const_sub 1
      rw [sub_zero] at this
      refine this.congr fun t => ?_
      rw [hr]; simp [chanceIn]
    constructor
    · intro he
      have s0 : Tendsto (fun t => seenChance logisF logisDens row (μ t) (b t)) U (𝓝 0) := by
        unfold seenChance
        unfold LineRow.EndsInside at he
        cases e : row.seen with
        | «at» y =>
          have := (tail_density hb hμ y).mul (tendsto_exp_atBot.comp hμ)
          rw [mul_zero] at this
          refine this.congr fun t => ?_
          simp only [Function.comp]
          rw [mul_right_comm, ← exp_add]; simp
        | within A B =>
          rw [e, hr] at he
          have := (small B he).sub (small A ((hw A B e).1.trans_le le_top))
          rw [sub_zero] at this; exact this
      have := s0.div wn one_ne_zero
      rw [zero_div] at this
      simp only [rowTerm_eq]
      exact log_share_falls ps pw this
    · intro he
      have s0 : Tendsto (fun t => seenChance logisF logisDens row (μ t) (b t)) U (𝓝 1) := by
        unfold seenChance
        unfold LineRow.EndsInside at he
        cases e : row.seen with
        | «at» y => rw [e, hr] at he; exact absurd (EReal.coe_lt_top y) he
        | within A B =>
          rw [e, hr] at he
          have eB : B = ⊤ := top_le_iff.1 (not_lt.1 he)
          have := (small A ((hw A B e).1.trans_le le_top)).const_sub 1
          rw [sub_zero] at this
          refine this.congr fun t => ?_
          rw [eB]; simp [chanceIn]
      have := s0.div wn one_ne_zero
      rw [div_one] at this
      simp only [rowTerm_eq]
      have k := log_share_tends one_pos ps pw this
      rwa [log_one] at k

end tail

/-- The logistic law is its own mirror image. -/
lemma logis_flip : (fun z => 1 - logisF (-z)) = logisF ∧ (fun z => logisDens (-z)) = logisDens := by
  have a : ∀ z, 1 - logisF (-z) = logisF z := fun z => by rw [logisF_neg]; ring
  refine ⟨funext a, funext fun z => ?_⟩
  show logisF (-z) * (1 - logisF (-z)) = logisF z * (1 - logisF z)
  rw [logisF_neg]; ring

lemma logis_turned (row : LineRow) (μ b : ℝ) : rowTerm logisF logisDens (turned row) (-μ) b = rowTerm logisF logisDens row μ b := by
  have := turned_term logisF logisDens row μ b
  rwa [logis_flip.1, logis_flip.2] at this

#print axioms steep_row
#print axioms tail_down

end Surpyval.TruncatedRegressions
