import SurpyvalProofs.PromotionWeibullEnds
import SurpyvalProofs.CountsWindowCover

/-!
# PromotionTime with a Weibull F₀: when there is a best answer

Theorem 23 (c), (d) and (e) of `docs/proofs/counts.rst`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.PromotionWeibullBest

open PromotionRows PromotionExists PromotionWeibull PromotionWeibullEnds CountsWindowCover

variable {rows : List PRow}

/-- Failures at two ages, and every unit watched from new. -/
def WeibRows (rows : List PRow) : Prop := FromNew rows ∧ ∃ r ∈ rows, ∃ r' ∈ rows, r.failed = true ∧ r'.failed = true ∧ r.x < r'.x

lemma WeibRows.one (h : WeibRows rows) : ∃ r ∈ rows, r.failed = true := by obtain ⟨-, r, hr, -, -, hf, -⟩ := h; exact ⟨r, hr, hf⟩

/-- `(b, κ, q)`: a shape above 0, and `q ≥ 0`. -/
def closedSet : Set (ℝ × ℝ × ℝ) := {y | 0 < y.1 ∧ 0 ≤ y.2.2}

lemma expInt_unit {q w : ℝ} (hw : 0 < w) : expInt q w = w * ∫ v in (0 : ℝ)..1, exp (-(q * w * v)) := by
  unfold expInt
  rw [← intervalIntegral.integral_of_le hw.le]
  have := intervalIntegral.integral_comp_mul_left (fun u : ℝ => exp (-(q * u))) hw.ne' (a := 0) (b := 1)
  rw [mul_zero, mul_one, smul_eq_mul] at this
  have e : ∫ v in (0 : ℝ)..1, exp (-(q * w * v)) = ∫ v in (0 : ℝ)..1, exp (-(q * (w * v))) := intervalIntegral.integral_congr fun v _ => by rw [mul_assoc]
  rw [e, this, ← mul_assoc, mul_inv_cancel₀ hw.ne', one_mul]

lemma WLik_cont (h : FromNew rows) : ContinuousOn (fun y : ℝ × ℝ × ℝ => WLik rows y.1 y.2.1 y.2.2) closedSet := by
  have φ : Continuous fun z : ℝ => ∫ v in (0 : ℝ)..1, exp (-(z * v)) := intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (by fun_prop) 0 1
  unfold WLik
  have term : ∀ r ∈ rows, ContinuousOn (fun y : ℝ × ℝ × ℝ => r.n * ((if r.failed then log y.1 + (y.1 - 1) * log r.x + (y.2.1 - y.2.2 * r.x ^ y.1) else 0) - exp y.2.1 * expInt y.2.2 (r.x ^ y.1))) closedSet := fun r hr => by
    have x0 := (row_pos h hr).1
    have cw : Continuous fun y : ℝ × ℝ × ℝ => r.x ^ y.1 := by
      have : (fun y : ℝ × ℝ × ℝ => r.x ^ y.1) = fun y => exp (log r.x * y.1) := by funext y; rw [rpow_def_of_pos x0]
      rw [this]; fun_prop
    have cE : Continuous fun y : ℝ × ℝ × ℝ => expInt y.2.2 (r.x ^ y.1) := by
      have : (fun y : ℝ × ℝ × ℝ => expInt y.2.2 (r.x ^ y.1)) = fun y => r.x ^ y.1 * ∫ v in (0 : ℝ)..1, exp (-(y.2.2 * r.x ^ y.1 * v)) := by funext y; exact expInt_unit (rpow_pos_of_pos x0 _)
      rw [this]; exact cw.mul (φ.comp (continuous_snd.snd.mul cw))
    have cl : ContinuousOn (fun y : ℝ × ℝ × ℝ => log y.1) closedSet := continuousOn_fst.log fun y hy => ne_of_gt hy.1
    have part : ContinuousOn (fun y : ℝ × ℝ × ℝ => if r.failed then log y.1 + (y.1 - 1) * log r.x + (y.2.1 - y.2.2 * r.x ^ y.1) else 0) closedSet := by
      by_cases hf : r.failed = true
      · simp only [hf, ite_true]
        refine (cl.add (by fun_prop : Continuous fun y : ℝ × ℝ × ℝ => (y.1 - 1) * log r.x).continuousOn).add ?_
        exact (continuous_snd.fst.sub (continuous_snd.snd.mul cw)).continuousOn
      · simp only [hf, ite_false]; exact continuousOn_const
    exact continuousOn_const.mul (part.sub ((by fun_prop : Continuous fun y : ℝ × ℝ × ℝ => exp y.2.1).mul cE).continuousOn)
  clear h
  induction rows with
  | nil => simpa using continuousOn_const
  | cons r rows ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (term r List.mem_cons_self).add (ih fun s hs => term s (List.mem_cons_of_mem _ hs))

/-- One term and what the others add at most. -/
lemma one_term {l : List PRow} {f g : PRow → ℝ} (h : ∀ r ∈ l, f r ≤ g r) (g0 : ∀ r ∈ l, 0 ≤ g r) {r : PRow} (hr : r ∈ l) : (l.map f).sum ≤ f r + (l.map g).sum := by
  induction l with
  | nil => simp at hr
  | cons s l ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h s List.mem_cons_self
    have h2 := g0 s List.mem_cons_self
    have h3 : (l.map f).sum ≤ (l.map g).sum := List.sum_le_sum fun x hx => h x (List.mem_cons_of_mem _ hx)
    rcases List.mem_cons.mp hr with rfl | hr
    · linarith
    · linarith [ih (fun x hx => h x (List.mem_cons_of_mem _ hx)) (fun x hx => g0 x (List.mem_cons_of_mem _ hx)) hr]

/-- **At shapes in a bounded range** what is as likely as `c` or more has bounded `κ` and `q`. -/
lemma bounded_there (h : FromNew rows) (hf : ∃ r ∈ rows, r.failed = true) {b0 b1 : ℝ} (hb0 : 0 < b0) (c : ℝ) :
    ∃ Q κ0 κ1 : ℝ, ∀ b κ q, b0 ≤ b → b ≤ b1 → 0 ≤ q → c ≤ WLik rows b κ q → q ≤ Q ∧ κ0 ≤ κ ∧ κ ≤ κ1 := by
  obtain ⟨r, hr, hf⟩ := hf
  obtain ⟨x0, n0⟩ := row_pos h hr
  set B := max |log b0| |log b1| with hB
  set G := (rows.map fun r => r.n * (B + |log r.x|)).sum with hG
  set T := (c - G) / r.n with hT
  set y := |log r.x| with hy
  -- the sizes of `w`
  set A := T - B - y with hA
  set M := (|b1| + 1) * y with hM
  refine ⟨2 * exp (-A) * exp M, T - B - M, log (-2 * A + 2) + (log (1 + 2 * exp (-A) * exp M * exp M) + M), fun b κ q h0 h1 hq hc => ?_⟩
  have b0' : 0 < b := hb0.trans_le h0
  have lb : |log b| ≤ B := by
    rw [abs_le]; constructor
    · have := log_le_log hb0 h0
      linarith [neg_abs_le (log b0), le_max_left |log b0| |log b1|]
    · have := log_le_log b0' h1
      linarith [le_abs_self (log b1), le_max_right |log b0| |log b1|]
  have y0 : 0 ≤ y := abs_nonneg _
  have B0 : 0 ≤ B := (abs_nonneg _).trans (le_max_left _ _)
  -- the failure in hand adds at least `T`
  have term : T ≤ adds b κ q r := by
    rw [WLik_adds] at hc
    have := one_term (l := rows) (f := fun r => r.n * adds b κ q r) (g := fun r => r.n * (B + |log r.x|)) (fun s hs => by
      obtain ⟨sx, sn⟩ := row_pos h hs
      refine mul_le_mul_of_nonneg_left ?_ sn.le
      by_cases hf : s.failed = true
      · have := adds_failed_le (b := b) (κ := κ) hq sx hf
        linarith [le_abs_self (log b), neg_abs_le (log s.x)]
      · simp only [Bool.not_eq_true] at hf
        have := adds_running_le (b := b) (κ := κ) hq sx hf
        linarith [abs_nonneg (log s.x)]) (fun s hs => mul_nonneg (row_pos h hs).2.le (add_nonneg B0 (abs_nonneg _))) hr
    rw [hT, div_le_iff₀ n0]; linarith
  have w0 : 0 < r.x ^ b := rpow_pos_of_pos x0 _
  set w := r.x ^ b with hw
  have E0 := expInt_pos hq w0
  set E := expInt q w with hE
  have J0 : 0 < exp κ * E := mul_pos (exp_pos _) E0
  rw [adds_failed hq x0 hf, ← hw, ← hE] at term
  have k1 := log_le_sub J0
  have k2 := log_le_log (mul_pos w0 (exp_pos _)) (expInt_low hq w0)
  rw [← hE] at k2
  have s1 := le_abs_self (log b)
  have s2 := neg_abs_le (log r.x)
  -- both brackets are at least `A`
  have a1 : A ≤ log (exp κ * E) - exp κ * E := by rw [hA]; linarith
  have a2 : A ≤ log (w * exp (-(q * w))) - log E := by rw [hA]; linarith
  have bM : b * y ≤ M := by rw [hM]; exact mul_le_mul_of_nonneg_right (by linarith [le_abs_self b1]) y0
  have lw : |log w| ≤ M := by rw [hw, log_rpow x0, abs_mul, abs_of_pos b0']; exact bM
  have wM : w ≤ exp M := by rw [← exp_log w0]; exact exp_le_exp.mpr ((le_abs_self _).trans lw)
  have wm : exp (-M) ≤ w := by rw [← exp_log w0]; exact exp_le_exp.mpr (by linarith [neg_abs_le (log w)])
  -- `q w` is bounded
  have qw : q * w ≤ 2 * exp (-A) := by
    have g := expInt_grow (q := q) w0
    rw [← hE] at g
    have g2 : log E - log (w * exp (-(q * w))) ≤ -A := by linarith
    rw [← log_div E0.ne' (mul_pos w0 (exp_pos _)).ne'] at g2
    have g3 := (log_le_iff_le_exp (div_pos E0 (mul_pos w0 (exp_pos _)))).mp g2
    rw [div_le_iff₀ (mul_pos w0 (exp_pos _))] at g3
    have g4 : E * exp (q * w) ≤ exp (-A) * w := by
      have := mul_le_mul_of_nonneg_right g3 (exp_pos (q * w)).le
      have e : exp (-A) * (w * exp (-(q * w))) * exp (q * w) = exp (-A) * w := by rw [mul_assoc, mul_assoc, ← exp_add, neg_add_cancel, exp_zero, mul_one]
      rwa [e] at this
    have g5 : 1 + q * w / 2 ≤ exp (-A) := by
      have : w * (1 + q * w / 2) ≤ w * exp (-A) := by linarith
      exact le_of_mul_le_mul_left this w0
    linarith
  have Q1 : q ≤ 2 * exp (-A) * exp M := by
    have h2 : q * exp (-M) ≤ 2 * exp (-A) := (mul_le_mul_of_nonneg_left wm hq).trans qw
    have h3 := mul_le_mul_of_nonneg_right h2 (exp_pos M).le
    rwa [mul_assoc, ← exp_add, neg_add_cancel, exp_zero, mul_one] at h3
  refine ⟨Q1, ?_, ?_⟩
  · -- `κ` from below
    have e : log (exp κ * E) = κ + log E := by rw [log_mul (exp_pos _).ne' E0.ne', log_exp]
    have e2 : log (w * exp (-(q * w))) = log w - q * w := by rw [log_mul w0.ne' (exp_pos _).ne', log_exp]; ring
    rw [e, e2] at term
    have := abs_le.mp lw
    have hbm : log w = b * log r.x := by rw [hw, log_rpow x0]
    have b2 : (b - 1) * log r.x ≤ M := by
      have h3 : |b - 1| ≤ |b1| + 1 := by rw [abs_le]; constructor <;> linarith [le_abs_self b1, abs_nonneg b1]
      calc (b - 1) * log r.x ≤ |(b - 1) * log r.x| := le_abs_self _
        _ = |b - 1| * y := abs_mul _ _
        _ ≤ M := by rw [hM]; exact mul_le_mul_of_nonneg_right h3 y0
    nlinarith [mul_nonneg hq w0.le]
  · -- and from above
    have J1 : exp κ * E ≤ -2 * A + 2 := by
      have := log_le_sub_one_of_pos (half_pos J0)
      rw [log_div J0.ne' two_ne_zero] at this
      have l2 : log 2 ≤ 1 := by have := log_le_sub_one_of_pos (two_pos : (0 : ℝ) < 2); linarith
      linarith
    have l1 := log_le_log J0 J1
    rw [log_mul (exp_pos _).ne' E0.ne', log_exp] at l1
    have low := expInt_low' hq w0
    rw [← hE] at low
    have p1 : 0 < 1 + q * w := by have := mul_nonneg hq w0.le; linarith
    have l3 := log_le_log w0 low
    rw [log_mul p1.ne' E0.ne'] at l3
    have l4 : log (1 + q * w) ≤ log (1 + 2 * exp (-A) * exp M * exp M) := log_le_log p1 (by
      have := mul_le_mul Q1 wM w0.le (hq.trans Q1); linarith)
    linarith [(abs_le.mp lw).1]

/-- **Theorem 23 (c)** of counts.rst: over all shapes, with `q = 0` allowed, there is a highest point. -/
theorem promotion_weibull_highest (h : WeibRows rows) : ∃ b κ q, 0 < b ∧ 0 ≤ q ∧ ∀ b' κ' q', 0 < b' → 0 ≤ q' → WLik rows b' κ' q' ≤ WLik rows b κ q := by
  set c := WLik rows 1 0 0 with hc
  obtain ⟨b0, b1, hb0, ends⟩ := promotion_weibull_ends h.1 h.2 c
  obtain ⟨Q, κ0, κ1, inner⟩ := bounded_there h.1 h.one (b0 := b0) (b1 := b1) hb0 c
  set K : Set (ℝ × ℝ × ℝ) := Icc b0 b1 ×ˢ (Icc κ0 κ1 ×ˢ Icc 0 Q) with hK
  have hKU : K ⊆ closedSet := fun y hy => ⟨hb0.trans_le hy.1.1, hy.2.2.1⟩
  obtain ⟨y, hy, hm⟩ := best_of_cover (WLik_cont h.1) (isCompact_Icc.prod (isCompact_Icc.prod isCompact_Icc)) hKU (x0 := (1, 0, 0)) ⟨one_pos, le_rfl⟩ fun y hy hyK => by
    by_contra hlt
    push Not at hlt
    have hb : b0 ≤ y.1 ∧ y.1 ≤ b1 := by
      by_contra hn
      have := ends y.1 y.2.1 y.2.2 hy.1 hy.2 (by by_contra h2; push Not at h2; exact hn h2)
      simp only at hlt; linarith
    obtain ⟨k1, k2, k3⟩ := inner y.1 y.2.1 y.2.2 hb.1 hb.2 hy.2 hlt.le
    exact hyK ⟨hb, ⟨k2, k3⟩, hy.2, k1⟩
  exact ⟨y.1, y.2.1, y.2.2, hy.1, hy.2, fun b' κ' q' h1 h2 => hm (b', κ', q') ⟨h1, h2⟩⟩

/-! ## In the own parameters -/

/-- The parameters of a member: `(θ, α, b)`, all above 0. -/
def weibSet : Set (ℝ × ℝ × ℝ) := {m | 0 < m.1 ∧ 0 < m.2.1 ∧ 0 < m.2.2}

lemma to_member {b κ q : ℝ} (hb : 0 < b) (hq : 0 < q) : ∃ m ∈ weibSet, m.2.2 = b ∧ log (m.1 * m.2.1 ^ (-m.2.2)) = κ ∧ m.2.1 ^ (-m.2.2) = q := by
  have e : (q ^ (-(1 / b))) ^ (-b) = q := by rw [← rpow_mul hq.le]; have : -(1 / b) * -b = 1 := by field_simp
                                             rw [this, rpow_one]
  refine ⟨(exp κ / q, q ^ (-(1 / b)), b), ⟨div_pos (exp_pos _) hq, rpow_pos_of_pos hq _, hb⟩, rfl, ?_, e⟩
  simp only; rw [e, div_mul_cancel₀ _ hq.ne', log_exp]

/-- There is a best `PromotionTime` exactly if `L` has a highest point among those with `q > 0`. -/
lemma best_iff_WLik (h : FromNew rows) : (∃ m, Highest (fun m : ℝ × ℝ × ℝ => promoLik rows m.1 (weibDens m.2.1 m.2.2)) weibSet m) ↔ ∃ b κ q, 0 < b ∧ 0 < q ∧ ∀ b' κ' q', 0 < b' → 0 < q' → WLik rows b' κ' q' ≤ WLik rows b κ q := by
  have val : ∀ m ∈ weibSet, promoLik rows m.1 (weibDens m.2.1 m.2.2) = WLik rows m.2.2 (log (m.1 * m.2.1 ^ (-m.2.2))) (m.2.1 ^ (-m.2.2)) := fun m hm => weib_promo h hm.1 hm.2.1 hm.2.2
  constructor
  · rintro ⟨m, hm, hb⟩
    refine ⟨m.2.2, log (m.1 * m.2.1 ^ (-m.2.2)), m.2.1 ^ (-m.2.2), hm.2.2, rpow_pos_of_pos hm.2.1 _, fun b' κ' q' hb' hq' => ?_⟩
    obtain ⟨m', hm', e1, e2, e3⟩ := to_member (κ := κ') hb' hq'
    have := hb m' hm'
    simp only at this
    rw [val m hm, val m' hm', e2, e3, e1] at this
    exact this
  · rintro ⟨b, κ, q, hb, hq, hm⟩
    obtain ⟨m, hm', e1, e2, e3⟩ := to_member (κ := κ) hb hq
    refine ⟨m, hm', fun m' h' => ?_⟩
    simp only
    rw [val m hm', val m' h', e2, e3, e1]
    exact hm _ _ _ h'.2.2 (rpow_pos_of_pos h'.2.1 _)

/-- **Theorem 23 (d)** of counts.rst. Let `a` be the shape of the best Weibull fit to the same rows: no Weibull, `q = 0`, is above the best one at `a`. If `s(a) > 0` there is a best answer. -/
theorem promotion_weibull_best (h : WeibRows rows) {a : ℝ} (ha : 0 < a) (best : ∀ b κ, 0 < b → WLik rows b κ 0 ≤ WLik rows a (log (cAt rows a)) 0) (hs : 0 < sAt rows a) :
    ∃ m, Highest (fun m : ℝ × ℝ × ℝ => promoLik rows m.1 (weibDens m.2.1 m.2.2)) weibSet m := by
  rw [best_iff_WLik h.1]
  obtain ⟨b, κ, q, hb, hq, hm⟩ := promotion_weibull_highest h
  obtain ⟨κ', q', hq', top, iff, -, -⟩ := promotion_weibull_shape h.1 h.one a
  have q0 := iff.mpr hs
  have above := top (log (cAt rows a)) 0 le_rfl fun e => q0.ne (congrArg Prod.snd e)
  refine ⟨b, κ, q, hb, lt_of_le_of_ne hq fun e => ?_, fun b' κ' q' h1 h2 => hm b' κ' q' h1 h2.le⟩
  subst e
  linarith [best b κ hb, hm a κ' q' ha hq']

/-- **Theorem 23 (e)** of counts.rst. Let `ℓ₀` be at most `P(b')` for some shape `b'`, and let at each shape either `P(b) < ℓ₀` or `s(b) ≤ 0`. Then there is no best answer. -/
theorem promotion_weibull_none (h : WeibRows rows) {l0 : ℝ} (some : ∃ b' κ' q', 0 < b' ∧ 0 ≤ q' ∧ l0 ≤ WLik rows b' κ' q') (each : ∀ b, 0 < b → (∀ κ q, 0 ≤ q → WLik rows b κ q < l0) ∨ sAt rows b ≤ 0) :
    ¬∃ m, Highest (fun m : ℝ × ℝ × ℝ => promoLik rows m.1 (weibDens m.2.1 m.2.2)) weibSet m := by
  rw [best_iff_WLik h.1]
  rintro ⟨b, κ, q, hb, hq, hm⟩
  -- members come near to every point with `q = 0`
  have near : l0 ≤ WLik rows b κ q := by
    obtain ⟨b', κ', q', hb', hq', hl⟩ := some
    refine hl.trans ?_
    have c := (WLik_cont h.1) (b', κ', q') ⟨hb', hq'⟩
    have t : Tendsto (fun ε : ℝ => ((b', κ', q' + ε) : ℝ × ℝ × ℝ)) (𝓝[>] 0) (𝓝[closedSet] (b', κ', q')) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨?_, by filter_upwards [self_mem_nhdsWithin] with ε hε using ⟨hb', by have : 0 < ε := hε; exact (add_nonneg hq' this.le : 0 ≤ q' + ε)⟩⟩
      have : Continuous fun ε : ℝ => ((b', κ', q' + ε) : ℝ × ℝ × ℝ) := by fun_prop
      have := this.tendsto 0
      rw [add_zero] at this
      exact this.mono_left nhdsWithin_le_nhds
    refine le_of_tendsto (c.tendsto.comp t) ?_
    filter_upwards [self_mem_nhdsWithin] with ε hε
    have : 0 < ε := hε
    exact hm b' κ' (q' + ε) hb' (by linarith)
  rcases each b hb with h1 | h1
  · exact absurd (h1 κ q hq.le) (not_lt.mpr near)
  · obtain ⟨-, -, -, -, -, iff, -⟩ := promotion_weibull_shape h.1 h.one b
    exact absurd (iff.mp ⟨κ, q, hq, fun κ'' q'' hq'' => hm b κ'' q'' hb hq''⟩) (not_lt.mpr h1)

end Surpyval.PromotionWeibullBest

#print axioms Surpyval.PromotionWeibullBest.promotion_weibull_highest
#print axioms Surpyval.PromotionWeibullBest.promotion_weibull_best
#print axioms Surpyval.PromotionWeibullBest.promotion_weibull_none
