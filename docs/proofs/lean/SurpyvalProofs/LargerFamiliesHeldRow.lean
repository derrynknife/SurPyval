import SurpyvalProofs.LargerFamiliesHeld
import SurpyvalProofs.LargerFamiliesPlace

/-!
Theorem 5 of larger_families.rst, one row that is a range: from its chance at one shape and at one more, at one pair of ends, a bound on its chance
at a shape on the other side, at any ends.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesNormalShape Surpyval.LargerFamiliesMoments Surpyval.LargerFamiliesMiddle Surpyval.LargerFamiliesHeld
open Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesStirling Surpyval.LargerFamiliesOneSided Surpyval.GeneralLogConcave
open Surpyval.LargerFamiliesOneAge

namespace Surpyval.LargerFamiliesHeldRow

/-- The range with the ends `e`; the end that is open is not used. -/
def Kind.range (e : ℝ × ℝ) : Kind → Set ℝ
  | .running => Ici e.1
  | .failedBy => Iic e.2
  | .between => Icc e.1 e.2

/-- Its chance at the shape `Q`. -/
noncomputable def chance (k : Kind) (Q : ℝ) (e : ℝ × ℝ) : ℝ := ∫ t in Kind.range e k, gw Q t

/-- An interval has a length. -/
def Kind.Fine (e : ℝ × ℝ) : Kind → Prop
  | .between => e.1 < e.2
  | _ => True

/-- The slopes of the log of the chance in the ends. -/
noncomputable def slopes (k : Kind) (Q : ℝ) (e : ℝ × ℝ) : ℝ × ℝ :=
  match k with
  | .running => (-(gw Q e.1 / chance .running Q e), 0)
  | .failedBy => (0, gw Q e.2 / chance .failedBy Q e)
  | .between => (-(gw Q e.1 / chance .between Q e), gw Q e.2 / chance .between Q e)

variable {Q q M R : ℝ} {m e : ℝ × ℝ} {k : Kind}

lemma gw_eq (hQ : 0 < Q) : gw Q = ggLaw 0 1 Q := by
  ext t
  have h : 0 < Surpyval.LargerFamiliesGamma.ggamma 0 1 Q t := by
    have := (ggLaw_law (mu := 0) (sigma := 1) Q one_pos).1 t
    rwa [ggLaw, ite_eq_right hQ.ne'] at this
  rw [gw, fw_eq hQ.ne', exp_log h, ggLaw, ite_eq_right hQ.ne']

lemma gw_law (hQ : 0 < Q) : (∀ t, 0 < gw Q t) ∧ Integrable (gw Q) ∧ ∫ t, gw Q t = 1 := by
  rw [gw_eq hQ]; exact ggLaw_law Q one_pos

lemma chance_pos (hQ : 0 < Q) (hf : Kind.Fine e k) : 0 < chance k Q e := by
  obtain ⟨p, i, -⟩ := gw_law hQ
  cases k with
  | running => exact Surpyval.LargerFamiliesOneAge.chance_pos p i (show e.1 < e.1 + 1 by linarith) fun z hz => hz.1.le
  | failedBy => exact Surpyval.LargerFamiliesOneAge.chance_pos p i (show e.2 - 1 < e.2 by linarith) fun z hz => hz.2.le
  | between => exact Surpyval.LargerFamiliesOneAge.chance_pos p i hf Ioo_subset_Icc_self

lemma signs (hQ : 0 < Q) (hf : Kind.Fine e k) : k.Signs (slopes k Q e) := by
  have h := chance_pos hQ hf
  cases k with
  | running => exact ⟨neg_neg_of_pos (div_pos (gw_pos _ _) h), rfl⟩
  | failedBy => exact ⟨rfl, div_pos (gw_pos _ _) h⟩
  | between => exact ⟨neg_neg_of_pos (div_pos (gw_pos _ _) h), div_pos (gw_pos _ _) h⟩

/-! ## The chance is below its tangent plane in the ends -/

lemma concave_step {f : ℝ → ℝ} (hf : ConcaveOn ℝ (Icc 0 1) f) {d : ℝ} (hd : HasDerivAt f d 0) : f 1 ≤ f 0 + d := by
  have h := hf.neg.le_slope_of_hasDerivAt (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) one_pos hd.neg
  simp only [slope, sub_zero, inv_one, one_smul, vsub_eq_sub, Pi.neg_apply] at h
  linarith

theorem tangent (hQ : 0 < Q) (hf : Kind.Fine e k) {e' : ℝ × ℝ} (hf' : Kind.Fine e' k) :
    log (chance k Q e') ≤ log (chance k Q e) + ((slopes k Q e).1 * (e'.1 - e.1) + (slopes k Q e).2 * (e'.2 - e.2)) := by
  obtain ⟨p, i, o⟩ := gw_law hQ
  obtain ⟨ψ, law, hψ⟩ := gg_logConcave (gw Q) ⟨0, 1, Q, one_pos, gw_eq hQ⟩
  have hpos := chance_pos hQ hf
  cases k with
  | running =>
    have e1 : ∀ x : ℝ × ℝ, chance .running Q x = 1 - ∫ z in Iic x.1, gw Q z := fun x => chance_after i o x.1
    have d := ((law.density e.1).const_sub 1).log (by rw [← e1]; exact hpos.ne')
    have t := (below_tangent (law.log_above_strictConcave hψ) d e'.1).1
    simp only [← e1] at t
    simp only [slopes]
    rw [neg_div] at t
    linarith
  | failedBy =>
    have d := (law.density e.2).log (show (∫ z in Iic e.2, gw Q z) ≠ 0 from hpos.ne')
    have t := (below_tangent (law.log_below_strictConcave hψ) d e'.2).1
    simp only [slopes]
    show log (∫ z in Iic e'.2, gw Q z) ≤ log (∫ z in Iic e.2, gw Q z) + (0 * _ + gw Q e.2 / (∫ z in Iic e.2, gw Q z) * _)
    linarith
  | between =>
    have hf : e.1 < e.2 := hf
    have hf' : e'.1 < e'.2 := hf'
    have e1 : ∀ x : ℝ × ℝ, x.1 < x.2 → chance .between Q x = (∫ z in Iic x.2, gw Q z) - ∫ z in Iic x.1, gw Q z := fun x hx => by
      show ∫ z in Icc x.1 x.2, gw Q z = _
      rw [integral_Icc_eq_integral_Ioc, ← Iic_union_Ioc_eq_Iic hx.le, setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc i.integrableOn
        i.integrableOn]; ring
    set D : ℝ → ℝ := fun y => ∫ z in Iic y, gw Q z with hD
    have hc := (law.log_range_strictConcave hψ).concaveOn
    let φ : ℝ → ℝ := fun s => log (D (e.2 + s * (e'.2 - e.2)) - D (e.1 + s * (e'.1 - e.1)))
    have at_ : ∀ s ∈ Icc (0 : ℝ) 1, (e.1 + s * (e'.1 - e.1), e.2 + s * (e'.2 - e.2)) ∈ {q : ℝ × ℝ | q.1 < q.2} := fun s hs => by
      show e.1 + s * (e'.1 - e.1) < e.2 + s * (e'.2 - e.2)
      rcases hs.1.eq_or_lt with h | h
      · rw [← h]; linarith
      · nlinarith [mul_pos h (sub_pos.2 hf'), mul_nonneg (sub_nonneg.2 hs.2) (sub_pos.2 hf).le]
    have conc : ConcaveOn ℝ (Icc (0 : ℝ) 1) φ := by
      refine ⟨convex_Icc _ _, fun s hs t ht a b ha hb hab => ?_⟩
      have := hc.2 (at_ s hs) (at_ t ht) ha hb hab
      simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul] at this
      have a1 : a * (e.1 + s * (e'.1 - e.1)) + b * (e.1 + t * (e'.1 - e.1)) = e.1 + (a * s + b * t) * (e'.1 - e.1) := by
        linear_combination e.1 * hab
      have a2 : a * (e.2 + s * (e'.2 - e.2)) + b * (e.2 + t * (e'.2 - e.2)) = e.2 + (a * s + b * t) * (e'.2 - e.2) := by
        linear_combination e.2 * hab
      rw [a1, a2] at this
      simpa only [smul_eq_mul, φ] using this
    have line : ∀ x y : ℝ, HasDerivAt (fun s : ℝ => x + s * y) y 0 := fun x y => by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const y).const_add x
    have dl : ∀ x y : ℝ, HasDerivAt (fun s : ℝ => D (x + s * y)) (gw Q x * y) 0 := fun x y => by
      have h := law.density (x + 0 * y)
      have h2 := HasDerivAt.comp (h₂ := D) (0 : ℝ) h (line x y)
      exact HasDerivAt.congr_deriv (f := fun s : ℝ => D (x + s * y)) h2 (by simp)
    have hne : D (e.2 + 0 * (e'.2 - e.2)) - D (e.1 + 0 * (e'.1 - e.1)) ≠ 0 := by
      rw [zero_mul, zero_mul, add_zero, add_zero, ← e1 e hf]; exact hpos.ne'
    have d : HasDerivAt φ ((gw Q e.2 * (e'.2 - e.2) - gw Q e.1 * (e'.1 - e.1)) / (D (e.2 + 0 * (e'.2 - e.2)) - D (e.1 + 0 * (e'.1 - e.1)))) 0 :=
      ((dl e.2 (e'.2 - e.2)).sub (dl e.1 (e'.1 - e.1))).log hne
    have t := concave_step conc d
    simp only [φ, zero_mul, add_zero, one_mul, add_sub_cancel] at t
    have s1 : slopes .between Q e = (-(gw Q e.1 / (D e.2 - D e.1)), gw Q e.2 / (D e.2 - D e.1)) := by simp only [slopes, e1 e hf, hD]
    rw [s1, e1 e' hf', e1 e hf]
    show log (D e'.2 - D e'.1) ≤ log (D e.2 - D e.1) + _
    refine t.trans (le_of_eq ?_)
    ring

/-! ## Far ends in the place of open ones -/

/-- The ends of the range cut off at `-R` and `R`. -/
def cutEnds (k : Kind) (R : ℝ) (e : ℝ × ℝ) : ℝ × ℝ :=
  match k with
  | .running => (e.1, R)
  | .failedBy => (-R, e.2)
  | .between => e

lemma cut_mem (hf : Kind.Fine e k) : ∀ᶠ R in atTop, 0 < R ∧ cutEnds k R e ∈ k.ends R ∧ (cutEnds k R e).1 < (cutEnds k R e).2 := by
  filter_upwards [eventually_gt_atTop |e.1|, eventually_gt_atTop |e.2|] with R h1 h2
  have a1 := abs_lt.1 h1
  have a2 := abs_lt.1 h2
  refine ⟨(abs_nonneg _).trans_lt h1, ?_⟩
  cases k with
  | running => exact ⟨⟨a1.1.le, a1.2.le, rfl⟩, a1.2⟩
  | failedBy => exact ⟨⟨rfl, a2.1.le, a2.2.le⟩, a2.1⟩
  | between => exact ⟨⟨a1.1.le, le_of_lt hf, a2.2.le⟩, hf⟩

/-- The log of what is held, in the limit. -/
lemma held_lim (hQ : 0 < Q) (hf : Kind.Fine e k) (hs : k.Signs m) :
    Tendsto (fun R => log (held fw m Q (cutEnds k R e))) atTop (𝓝 (log (chance k Q e) - (m.1 * e.1 + m.2 * e.2))) := by
  obtain ⟨p, i, o⟩ := gw_law hQ
  have hpos := chance_pos hQ hf
  have h : Tendsto (fun R => held fw m Q (cutEnds k R e)) atTop (𝓝 (chance k Q e * exp (-(m.1 * e.1 + m.2 * e.2)))) := by
    cases k with
    | running =>
      have h1 := intervalIntegral_tendsto_integral_Ioi e.1 i.integrableOn tendsto_id
      rw [← integral_Ici_eq_integral_Ioi] at h1
      have : (fun R => held fw m Q (cutEnds .running R e)) = fun R => (∫ t in e.1..id R, gw Q t) * exp (-(m.1 * e.1 + m.2 * e.2)) := by
        ext R; simp only [held, cutEnds, hs.2, zero_mul, id]; rfl
      rw [this]; exact h1.mul_const _
    | failedBy =>
      have h1 := intervalIntegral_tendsto_integral_Iic e.2 i.integrableOn tendsto_neg_atTop_atBot
      have : (fun R => held fw m Q (cutEnds .failedBy R e)) = fun R => (∫ t in (-R)..e.2, gw Q t) * exp (-(m.1 * e.1 + m.2 * e.2)) := by
        ext R; simp only [held, cutEnds, hs.1, zero_mul]; rfl
      rw [this]; exact h1.mul_const _
    | between =>
      have : ∀ R, held fw m Q (cutEnds .between R e) = chance .between Q e * exp (-(m.1 * e.1 + m.2 * e.2)) := fun R => by
        show (∫ t in e.1..e.2, gw Q t) * exp (-(m.1 * e.1 + m.2 * e.2)) = (∫ t in Icc e.1 e.2, gw Q t) * exp (-(m.1 * e.1 + m.2 * e.2))
        rw [intervalIntegral.integral_of_le (le_of_lt hf), integral_Icc_eq_integral_Ioc]
      simp only [this]; exact tendsto_const_nhds
  have := h.log (mul_pos hpos (exp_pos _)).ne'
  rwa [log_mul hpos.ne' (exp_pos _).ne', log_exp, ← sub_eq_add_neg] at this

lemma ends_facts (hR : 0 < R) (k : Kind) : IsCompact (k.ends R) ∧ Convex ℝ (k.ends R) ∧ (∀ e ∈ k.ends R, -R ≤ e.1 ∧ e.1 ≤ e.2 ∧ e.2 ≤ R) ∧
    ∃ e ∈ k.ends R, e.1 < e.2 := by
  have lin : ∀ {a b c x y : ℝ}, 0 ≤ a → 0 ≤ b → a + b = 1 → c ≤ x → c ≤ y → c ≤ a * x + b * y := fun ha hb hab h1 h2 => by
    calc _ = _ * _ + _ * _ := by rw [← add_mul, hab, one_mul]
      _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
  have lin' : ∀ {a b c x y : ℝ}, 0 ≤ a → 0 ≤ b → a + b = 1 → x ≤ c → y ≤ c → a * x + b * y ≤ c := fun ha hb hab h1 h2 => by
    calc _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
      _ = _ := by rw [← add_mul, hab, one_mul]
  have box : ∀ e ∈ k.ends R, -R ≤ e.1 ∧ e.1 ≤ e.2 ∧ e.2 ≤ R := by
    intro e he
    cases k with
    | running => obtain ⟨h1, h2, h3⟩ := he; exact ⟨h1, by linarith, by linarith⟩
    | failedBy => obtain ⟨h1, h2, h3⟩ := he; exact ⟨by linarith, by linarith, h3⟩
    | between => exact he
  refine ⟨?_, ?_, box, ?_⟩
  · refine (isCompact_Icc (a := ((-R, -R) : ℝ × ℝ)) (b := (R, R))).of_isClosed_subset ?_ fun e he => ?_
    · have c1 : Continuous fun e : ℝ × ℝ => e.1 := continuous_fst
      have c2 : Continuous fun e : ℝ × ℝ => e.2 := continuous_snd
      have cc : ∀ x : ℝ, Continuous fun _ : ℝ × ℝ => x := fun x => continuous_const
      cases k with
      | running => exact (isClosed_le (cc (-R)) c1).inter ((isClosed_le c1 (cc R)).inter (isClosed_eq c2 (cc R)))
      | failedBy => exact (isClosed_eq c1 (cc (-R))).inter ((isClosed_le (cc (-R)) c2).inter (isClosed_le c2 (cc R)))
      | between => exact (isClosed_le (cc (-R)) c1).inter ((isClosed_le c1 c2).inter (isClosed_le c2 (cc R)))
    · obtain ⟨h1, h2, h3⟩ := box e he
      exact ⟨⟨h1, h1.trans h2⟩, ⟨h2.trans h3, h3⟩⟩
  · intro x hx y hy a b ha hb hab
    cases k with
    | running =>
      obtain ⟨h1, h2, h3⟩ := hx
      obtain ⟨g1, g2, g3⟩ := hy
      refine ⟨lin ha hb hab h1 g1, lin' ha hb hab h2 g2, ?_⟩
      show a * x.2 + b * y.2 = R
      rw [h3, g3, ← add_mul, hab, one_mul]
    | failedBy =>
      obtain ⟨h1, h2, h3⟩ := hx
      obtain ⟨g1, g2, g3⟩ := hy
      refine ⟨?_, lin ha hb hab h2 g2, lin' ha hb hab h3 g3⟩
      show a * x.1 + b * y.1 = -R
      rw [h1, g1, ← add_mul, hab, one_mul]
    | between =>
      obtain ⟨h1, h2, h3⟩ := hx
      obtain ⟨g1, g2, g3⟩ := hy
      exact ⟨lin ha hb hab h1 g1, add_le_add (mul_le_mul_of_nonneg_left h2 ha) (mul_le_mul_of_nonneg_left g2 hb), lin' ha hb hab h3 g3⟩
  · cases k with
    | running => exact ⟨(0, R), ⟨by simp only; linarith, hR.le, rfl⟩, hR⟩
    | failedBy => exact ⟨(-R, 0), ⟨rfl, by simp only; linarith, hR.le⟩, by simp only; linarith⟩
    | between => exact ⟨(-R, R), ⟨le_rfl, by simp only; linarith, le_rfl⟩, by simp only; linarith⟩

lemma _root_.Surpyval.LargerFamiliesMiddle.Smooth.mono {S T : Set ℝ} {f a b c : ℝ × ℝ → ℝ} (h : Smooth S f a b c) (hT : T ⊆ S) : Smooth T f a b c := by
  have hs : T ×ˢ (univ : Set ℝ) ⊆ S ×ˢ univ := prod_mono hT le_rfl
  refine ⟨h.cont.mono hs, fun Q t u v => ?_, h.ca.mono hs, h.cb.mono hs, h.cc.mono hs, fun p hp => h.neg p (hs hp)⟩
  obtain ⟨g, hg⟩ := h.line Q t u v
  exact ⟨g, fun s hs => hg s (hT hs)⟩

/-- A concave function at a point past two others. -/
lemma past_two {S : Set ℝ} {F : ℝ → ℝ} (hF : ConcaveOn ℝ S F) {a c b : ℝ} (ha : a ∈ S) (hb : b ∈ S) {θ : ℝ} (hθ : 0 < θ) (hc : b - c = θ * (c - a)) :
    F b ≤ F c + θ * (F c - F a) := by
  have h := hF.2 ha hb (show 0 ≤ θ / (1 + θ) by positivity) (show 0 ≤ 1 / (1 + θ) by positivity) (by field_simp; ring)
  simp only [smul_eq_mul] at h
  have e : θ / (1 + θ) * a + 1 / (1 + θ) * b = c := by field_simp; linarith
  rw [e, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, div_le_iff₀ (by positivity)] at h
  linarith

/-! ## The row -/

/-- **Theorem 5** of larger_families.rst for one row that is a range. At the shape `c` its ends are `e`, with the slopes `m` in them; `a` and `b` are
shapes on the two sides of `c`, below `q ≤ 1/4`, with `b - c = θ (c - a)`. Then the log of its chance at the shape `b` with any ends `e'` is at
most what a line in the ends and one in the shape give, the second through the chance at `a` with the ends `e`, and
`K (b - c)(b - a) / 2` for the bend, where `K` is `-1/6 + q⁴/12 + M/6` and `M` the bound of Lemma 7. -/
theorem range_row {a b c θ : ℝ} (hq1 : q ≤ 1 / 4) (ha : a ∈ Ioo 0 q) (hb : b ∈ Ioo 0 q) (hc : c ∈ Ioo 0 q) (hθ : 0 < θ) (hbc : b - c = θ * (c - a))
    (hf : Kind.Fine e k) (hm : m = slopes k c e) (hM : k.Below m q M) {e' : ℝ × ℝ} (hf' : Kind.Fine e' k) :
    log (chance k b e') ≤ log (chance k c e) + (m.1 * (e'.1 - e.1) + m.2 * (e'.2 - e.2)) +
      θ * (log (chance k c e) - log (chance k a e)) + (-1 / 6 + q ^ 4 / 12 + M / 6) * ((b - c) * (b - a)) / 2 := by
  set K := -1 / 6 + q ^ 4 / 12 + M / 6 with hK
  have hs : k.Signs m := hm ▸ signs hc.1 hf
  have smooth : Smooth (Ioo 0 q) fw fa fb fc := fw_smooth.mono Ioo_subset_Ioi_self
  -- with the ends cut off
  have cut : ∀ᶠ R in atTop, log (held fw m b (cutEnds k R e')) ≤ (log (chance k c e) - (m.1 * e.1 + m.2 * e.2)) +
      θ * ((log (chance k c e) - (m.1 * e.1 + m.2 * e.2)) - log (held fw m a (cutEnds k R e))) + K * ((b - c) * (b - a)) / 2 := by
    filter_upwards [cut_mem hf, cut_mem hf'] with R ⟨hR, m1, l1⟩ ⟨_, m2, l2⟩
    obtain ⟨comp, conv, box, ne⟩ := ends_facts hR k
    have conc : ConcaveOn ℝ (Ioo 0 q) fun Q => log (best fw m (k.ends R) Q) - K * Q ^ 2 / 2 := by
      refine families_range_bend isOpen_Ioo (convex_Ioo 0 q) smooth comp conv box ne fun Q hQ x hx hlt hmax => ?_
      have hQ0 : 0 < Q := hQ.1
      have h1 := ggamma_held_fourth hQ0 hQ.2.le hq1 hR hs hM hx hlt hmax
      have I0 := area_pos hQ0.ne' hlt
      have cg := gw_cont hQ0.ne'
      have cf := Surpyval.LargerFamiliesMomentsRest.fourth_cont hQ0
      have cm : Continuous fun t => most fa fb fc (Q, t) := slice_cont (most_cont smooth) hQ
      have h2 : ∫ t in x.1..x.2, most fa fb fc (Q, t) * gw Q t ≤ ∫ t in x.1..x.2, (cw2 Q * gw Q t + 1 / 6 * (fourth Q t * gw Q t)) := by
        refine intervalIntegral.integral_mono_on hlt.le (ii (cm.mul cg) _ _)
          (ii ((continuous_const.mul cg).add (continuous_const.mul (cf.mul cg))) _ _) fun t _ => ?_
        have := mul_le_mul_of_nonneg_right (most_le hQ0 t) (gw_pos Q t).le
        rw [fourth]; linarith
      have i1 : IntervalIntegrable (fun t => cw2 Q * gw Q t) volume x.1 x.2 := ii (continuous_const.mul cg) _ _
      have i2 : IntervalIntegrable (fun t => 1 / 6 * (fourth Q t * gw Q t)) volume x.1 x.2 := ii (continuous_const.mul (cf.mul cg)) _ _
      rw [intervalIntegral.integral_add i1 i2, intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at h2
      have h3 : cw2 Q ≤ -1 / 6 + q ^ 4 / 12 := by
        have h4 := (ggamma_top_bend hQ0.ne' (by rw [abs_of_pos hQ0]; linarith [hQ.2])).2.2
        have h5 := pow_le_pow_left₀ hQ0.le hQ.2.le 4
        linarith
      have h6 := mul_le_mul_of_nonneg_right h3 I0.le
      show ∫ t in x.1..x.2, most fa fb fc (Q, t) * gw Q t ≤ K * ∫ t in x.1..x.2, gw Q t
      rw [hK]
      linarith
    have three := past_two conc ha hb hθ hbc
    have up := log_le_log (held_pos (m := m) smooth.cont hb l2) (le_best (m := m) smooth.cont comp (fun x hx => (box x hx).2.1) ne hb m2)
    have low := log_le_log (held_pos (m := m) smooth.cont ha l1) (le_best (m := m) smooth.cont comp (fun x hx => (box x hx).2.1) ne ha m1)
    -- at `c` the best is no more than at the ends `e`
    have mid : log (best fw m (k.ends R) c) ≤ log (chance k c e) - (m.1 * e.1 + m.2 * e.2) := by
      obtain ⟨x, hx, hlt, -, hbst⟩ := exists_best (m := m) smooth.cont comp (fun x hx => (box x hx).2.1) ne hc
      obtain ⟨p, i, -⟩ := gw_law hc.1
      have I0 := area_pos hc.1.ne' hlt
      -- the range with open ends that `x` stands for
      obtain ⟨y, hy, hy1, hy2, sub⟩ : ∃ y : ℝ × ℝ, Kind.Fine y k ∧ m.1 * y.1 = m.1 * x.1 ∧ m.2 * y.2 = m.2 * x.2 ∧ Ioc x.1 x.2 ⊆ Kind.range y k := by
        cases k with
        | running => exact ⟨x, trivial, rfl, rfl, fun t ht => ht.1.le⟩
        | failedBy => exact ⟨x, trivial, rfl, rfl, fun t ht => ht.2⟩
        | between => exact ⟨x, hlt, rfl, rfl, Ioc_subset_Icc_self⟩
      have h1 : ∫ t in x.1..x.2, gw c t ≤ chance k c y := by
        rw [intervalIntegral.integral_of_le hlt.le]
        exact setIntegral_mono_set i.integrableOn (.of_forall fun t => (p t).le) (.of_forall sub)
      have h2 := tangent hc.1 hf hy
      rw [← hm] at h2
      have h3 := log_le_log I0 h1
      rw [hbst]
      show log ((∫ t in x.1..x.2, gw c t) * exp (-(m.1 * x.1 + m.2 * x.2))) ≤ _
      rw [log_mul I0.ne' (exp_pos _).ne', log_exp]
      linarith
    have e2 : K * b ^ 2 / 2 - K * c ^ 2 / 2 - θ * (K * c ^ 2 / 2 - K * a ^ 2 / 2) = K * ((b - c) * (b - a)) / 2 := by
      have hb' : b = c + θ * (c - a) := by linarith
      rw [hb']; ring
    have := mul_le_mul_of_nonneg_left low hθ.le
    have := mul_le_mul_of_nonneg_left mid (show 0 ≤ 1 + θ by linarith)
    linarith
  have l1 := held_lim hb.1 hf' hs
  have l2 := held_lim ha.1 hf hs
  have := le_of_tendsto_of_tendsto l1 (((tendsto_const_nhds.add ((tendsto_const_nhds.sub l2).const_mul θ)).add tendsto_const_nhds)) cut
  linarith

end Surpyval.LargerFamiliesHeldRow

#print axioms Surpyval.LargerFamiliesHeldRow.range_row
