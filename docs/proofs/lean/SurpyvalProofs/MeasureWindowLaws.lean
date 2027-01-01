import SurpyvalProofs.MeasureWindowTilts
import SurpyvalProofs.WindowedReached

/-!
# The limits of a law seen through windows, by its chances at the points

The proof of Theorem 35, part 3, of `docs/proofs/other_measures.rst` (section "Units seen through windows"), for any law of the line (`Law`: a density above 0 everywhere, the
slope of whose log falls strictly) for which that slope cannot change faster than an exponential (`Tame`). A member with the location `m` and the spread `s` is the point
`(m / s, 1 / s)` of the half-plane `half`. The slope of its log density at the age `y` is `rate L θ y`. The points, the steps and the tilts are those of
`MeasureWindowTilts.lean`: each point has a start or an end.

* `runs_to`: members run off to a member; or so that the slope of the log density tends to the same at every age, a number or one of the infinities; or so that the spread goes
  to 0 and the location to a number. `part_tilt`, `part_zero`, `part_one`, `part_step` say what a chance given its window tends to in each case.
* `some_slope`: for each number `k` there are members along which the slope tends to `k` at every age. `reached`: so members come as near as one likes to each limit law.
* `closure_parts`: the laws that members come as near to as one likes, at the points, are the members and the limit laws, all of these and no others.
* `closure_age` and `closure_log`: the same for a `Family` in its own parameters, whose law is that of the age, or that of the log of the age. For the second the ages are
  above 0, a window that starts at the age 0 is one without a start, and each point has a start above 0 or an end (`AgePoints`). Its limit laws (`IsAgeLimit`) are the steps and
  the tilts at the logs of the ages, which `ageTilt_coe`, `ageTilt_top` and `ageTilt_zero` write out in the ages.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowLaws

open FirstPageLaw FirstPageRows FirstPageFamilies FirstPageExists WindowedLaw WindowedRows WindowedLimits WindowedEnds WindowedReached MeasureWindowTilts
open MeasureWindowSquares (off step)

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {L : Law}

/-- The chance of failure by the age `x` given the window `(a, b]`, of the member `p`. -/
noncomputable def part (L : Law) (a : EReal) (x : ℝ) (b : EReal) (p : ℝ × ℝ) : ℝ := ch L p a x / ch L p a b

section One

variable {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) {a b : EReal} {x : ℝ} (ha : a < x) (hb : (x : EReal) < b)

include ha hb in
lemma part_mem {p : ℝ × ℝ} (hp : p ∈ half) : part L a x b p ∈ Icc (0 : ℝ) 1 :=
  ⟨(div_pos (ch_pos hp ha) (ch_pos hp (ha.trans hb))).le, (div_le_one (ch_pos hp (ha.trans hb))).mpr (ch_mono hp le_rfl hb.le)⟩

include ha hb in
/-- The ages turned round. -/
lemma part_turned {p : ℝ × ℝ} (hp : p ∈ half) : part L.mirror (-b) (-x) (-a) (turned p) = 1 - part L a x b p := by
  have h := (ch_pos (L := L) hp (ha.trans hb)).ne'
  rw [part, part, EReal.coe_neg, ch_turned, ch_turned, eq_sub_iff_add_eq, ← add_div, div_eq_one_iff_eq h]
  unfold ch Law.chance; ring

include hF ha hb

/-- A limit for the mirror image is one for the law. -/
lemma part_of_mirror {r : ℝ} (h : Tendsto (part L.mirror (-b) (-x) (-a)) (F.map turned) (𝓝 r)) : Tendsto (part L a x b) F (𝓝 (1 - r)) := by
  have h : Tendsto (fun p => part L.mirror (-b) (-x) (-a) (turned p)) F (𝓝 r) := h
  refine (h.const_sub 1).congr' ?_
  filter_upwards [hF] with p hp
  rw [part_turned ha hb hp, sub_sub_cancel]

/-- Where the density comes to rise without end at some number after the age and inside the window, the chance goes to 0. -/
lemma part_zero {d : ℝ} (hd : x < d) (hdb : (d : EReal) ≤ b) (h : Tendsto (fun p => rate L p d) F atTop) : Tendsto (part L a x b) F (𝓝 0) := by
  have t : Tendsto (fun p : ℝ × ℝ => exp (-(rate L p d * (d - x)))) F (𝓝 0) :=
    tendsto_exp_neg_atTop_nhds_zero.comp (h.atTop_mul_const (sub_pos.mpr hd))
  refine squeeze_zero' (hF.mono fun p hp => (part_mem ha hb hp).1) ?_ t
  filter_upwards [hF] with p hp
  rw [part, div_le_iff₀ (ch_pos hp (ha.trans hb))]
  exact (ch_shift' hp hd.le ha.le).trans (mul_le_mul_of_nonneg_left (ch_mono hp le_rfl hdb) (exp_pos _).le)

/-- Where it comes to fall without end at some number before the age and inside the window, the chance goes to 1. -/
lemma part_one {d : ℝ} (hd : d < x) (had : a ≤ d) (h : Tendsto (fun p => rate L p d) F atBot) : Tendsto (part L a x b) F (𝓝 1) := by
  have := part_of_mirror (L := L) hF ha hb (part_zero (L := L.mirror) (F := F.map turned) (d := -d) hF (EReal.neg_lt_neg_iff.mpr hb)
    (EReal.neg_lt_neg_iff.mpr ha) (neg_lt_neg hd) (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr had) (by
      change Tendsto (fun p => rate L.mirror (turned p) (-d)) F atTop
      simp only [rate_turned]; exact tendsto_neg_atBot_atTop.comp h))
  rwa [sub_zero] at this

omit hF ha hb in
lemma rates_turned {k : ℝ} (hk : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 k)) (y : ℝ) : Tendsto (fun p => rate L.mirror p y) (F.map turned) (𝓝 (-k)) := by
  change Tendsto (fun p => rate L.mirror (turned p) y) F (𝓝 (-k))
  refine (hk (-y)).neg.congr fun p => ?_
  rw [← rate_turned, neg_neg]

omit ha hb in
lemma part_tilt_coe {a x b k : ℝ} (ha : a < x) (hb : x < b) (hk : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 k)) : Tendsto (part L a x b) F (𝓝 (tilt k a x b)) := by
  have hk' : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 (-(-k))) := by simpa using hk
  have t := (ch_tends_coe hF hk' ha).div (ch_tends_coe hF hk' (ha.trans hb)) (power_coe_pos (-k) (ha.trans hb)).ne'
  have e : power (-k) a x / power (-k) a b = tilt k a x b := by
    rw [tilt_coe]
    split_ifs with h
    · subst h; rw [neg_zero, power_zero ha.le, power_zero (ha.trans hb).le]
    · rw [power_real (neg_ne_zero.mpr h) ha.le, power_real (neg_ne_zero.mpr h) (ha.trans hb).le, div_div_div_cancel_right₀ (neg_ne_zero.mpr h)]
      have e : ∀ y, exp (-(-k * a)) - exp (-(-k * y)) = -exp (k * a) * (exp (k * (y - a)) - 1) := fun y => by
        have : exp (k * y) = exp (k * a) * exp (k * (y - a)) := by rw [← exp_add]; ring_nf
        rw [show -(-k * a) = k * a by ring, show -(-k * y) = k * y by ring, this]; ring
      rw [e, e, mul_div_mul_left _ _ (neg_ne_zero.mpr (exp_pos _).ne')]
  rw [← e]
  refine t.congr' ?_
  filter_upwards [hF] with p hp
  exact div_div_div_cancel_right₀ (de_pos hp 0).ne' _ _

omit ha hb in
lemma part_tilt_top {a x k : ℝ} (ha : a < x) (hk : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 k)) : Tendsto (part L a x ⊤) F (𝓝 (tilt k a x ⊤)) := by
  have ha' : (a : EReal) < x := EReal.coe_lt_coe_iff.mpr ha
  rw [tilt_top]
  split_ifs with h
  · have hk' : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 (-(-k))) := by simpa using hk
    have h0 : 0 < -k := neg_pos.mpr h
    have t := (ch_tends_coe hF hk' ha).div (ch_tends_top hF hk' h0 a) (power_pos (b := ⊤) (EReal.coe_lt_top a) (Or.inr h0)).ne'
    have e : power (-k) a x / power (-k) a ⊤ = 1 - exp (k * (x - a)) := by
      rw [power_real h0.ne' ha.le, power_top h0, div_div_div_cancel_right₀ h0.ne', sub_div, div_self (exp_pos _).ne', ← exp_sub]
      congr 2; ring
    rw [← e]
    refine t.congr' ?_
    filter_upwards [hF] with p hp
    exact div_div_div_cancel_right₀ (de_pos hp 0).ne' _ _
  · -- a long window has as little before the age as one likes
    refine tendsto_order.mpr ⟨fun c hc => hF.mono fun p hp => hc.trans_le (part_mem ha' (EReal.coe_lt_top x) hp).1, fun c hc => ?_⟩
    have far : Tendsto (fun M : ℝ => (x - a) / (M - a)) atTop (𝓝 0) := (tendsto_atTop_add_const_right _ (-a) tendsto_id).const_div_atTop _
    obtain ⟨M, h1, h2⟩ := ((far.eventually (gt_mem_nhds hc)).and (eventually_gt_atTop x)).exists
    have h3 : tilt k a x M < c := by
      refine lt_of_le_of_lt (window_tilt_falls ha' (EReal.coe_lt_coe_iff.mpr h2) (Or.inl (by simp)) (not_lt.mp h)) ?_
      simpa [tilt_coe] using h1
    filter_upwards [hF, (part_tilt_coe hF ha h2 hk).eventually (gt_mem_nhds h3)] with p hp h4
    exact lt_of_le_of_lt (div_le_div_of_nonneg_left (ch_pos hp ha').le (ch_pos hp (EReal.coe_lt_coe_iff.mpr (ha.trans h2))) (ch_mono hp le_rfl le_top)) h4

/-- Where the slope of the log density tends to one number `k` at every age the chance tends to the tilt. -/
lemma part_tilt (he : a ≠ ⊥ ∨ b ≠ ⊤) {k : ℝ} (hk : ∀ y, Tendsto (fun p => rate L p y) F (𝓝 k)) : Tendsto (part L a x b) F (𝓝 (tilt k a x b)) := by
  induction a with
  | top => simp at ha
  | bot =>
    have hb' := he.resolve_left (by simp)
    lift b to ℝ using ⟨hb', ne_bot_of_gt hb⟩
    have t := part_of_mirror (L := L) hF ha hb (r := tilt (-k) (-(b : EReal)) (-x) (-⊥)) (by
      rw [EReal.neg_bot, ← EReal.coe_neg]
      exact part_tilt_top (L := L.mirror) (F := F.map turned) hF (neg_lt_neg (EReal.coe_lt_coe_iff.mp hb)) (rates_turned hk))
    rwa [← tilt_turned k ha hb he] at t
  | coe a =>
    induction b with
    | bot => simp at hb
    | top => exact part_tilt_top hF (EReal.coe_lt_coe_iff.mp ha) hk
    | coe b => exact part_tilt_coe hF (EReal.coe_lt_coe_iff.mp ha) (EReal.coe_lt_coe_iff.mp hb) hk

end One

/-! ## Where a member runs off to -/

section Off

/-- A chance at a place that runs off: above every mode it is 1, below it 0. -/
lemma upto_tends {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {e : EReal} :
    ((m : EReal) < e → Tendsto (fun p : ℝ × ℝ => L.Fe (place p.1 p.2 e)) F (𝓝 1)) ∧
    (e < m → Tendsto (fun p : ℝ × ℝ => L.Fe (place p.1 p.2 e)) F (𝓝 0)) := by
  have up : ∀ {L : Law} {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
      (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {e : EReal}, (m : EReal) < e → Tendsto (fun p : ℝ × ℝ => L.Fe (place p.1 p.2 e)) F (𝓝 1) :=
    fun {L F} hF hβ {m} hm {e} h => by
    induction e with
    | bot => simp at h
    | top => simpa using tendsto_const_nhds
    | coe e => exact L.top.comp (place_top hF hβ hm (EReal.coe_lt_coe_iff.mp h))
  refine ⟨up hF hβ hm, fun h => ?_⟩
  have t := up (L := L.mirror) (F := F.map turned) (m := -m) (e := -e) hF hβ
    (by simpa [Tendsto, Filter.map_map, Function.comp_def, turned, neg_div] using hm.neg) (by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mpr h)
  have t : Tendsto (fun p : ℝ × ℝ => L.mirror.Fe (place (turned p).1 (turned p).2 (-e))) F (𝓝 1) := t
  simp only [place_turned, Fe_mirror] at t
  simpa using t.const_sub 1

/-- The spread goes to 0 and the location to `m`: the density comes to rise without end before `m`, and to fall without end after it. -/
lemma gather_rates {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {d : ℝ} :
    (m < d → Tendsto (fun p => rate L p d) F atBot) ∧ (d < m → Tendsto (fun p => rate L p d) F atTop) := by
  have up : ∀ {L : Law} {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
      (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {d : ℝ}, m < d → Tendsto (fun p => rate L p d) F atBot := fun {L F} hF hβ {m} hm {d} h => by
    obtain ⟨k, hk, h1⟩ := gather_rate (L := L) hF hβ hm h
    exact tendsto_atBot_mono' F h1 (tendsto_neg_atTop_atBot.comp (hβ.const_mul_atTop hk))
  refine ⟨up hF hβ hm, fun h => ?_⟩
  have t := up (L := L.mirror) (F := F.map turned) (m := -m) (d := -d) hF hβ
    (by simpa [Tendsto, Filter.map_map, Function.comp_def, turned, neg_div] using hm.neg) (neg_lt_neg h)
  have t : Tendsto (fun p => rate L.mirror (turned p) (-d)) F atBot := t
  simp only [rate_turned] at t
  simpa [Function.comp_def] using tendsto_neg_atBot_atTop.comp t

/-- The spread goes to 0 and the location to `m`: the step at `m`, with the number to which the chance at `m` goes. -/
lemma part_step {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop) {m : ℝ}
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F (𝓝 m)) {q : ℝ} (hq : Tendsto (fun p : ℝ × ℝ => L.F (p.2 * m - p.1)) F (𝓝 q)) {a b : EReal} {x : ℝ}
    (ha : a < x) (hb : (x : EReal) < b) : Tendsto (part L a x b) F (𝓝 (step m q x)) := by
  rcases lt_trichotomy x m with h | h | h
  · rw [step, ite_eq_left h]
    obtain ⟨d, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (lt_min hb (EReal.coe_lt_coe_iff.mpr h))
    exact part_zero hF ha hb (EReal.coe_lt_coe_iff.mp h1) (h2.trans_le (min_le_left _ _)).le
      ((gather_rates hF hβ hm).2 (EReal.coe_lt_coe_iff.mp (h2.trans_le (min_le_right _ _))))
  · rw [step, ite_eq_right h.not_lt, ite_eq_left h]
    subst h
    have t := (hq.sub ((upto_tends (L := L) hF hβ hm).2 ha)).div (((upto_tends (L := L) hF hβ hm).1 hb).sub ((upto_tends (L := L) hF hβ hm).2 ha)) (by norm_num)
    rw [sub_zero, sub_zero, div_one] at t
    exact t
  · rw [step, ite_eq_right h.not_gt, ite_eq_right h.ne']
    obtain ⟨d, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (max_lt ha (EReal.coe_lt_coe_iff.mpr h))
    exact part_one hF ha hb (EReal.coe_lt_coe_iff.mp h2) ((le_max_left _ _).trans_lt h1).le
      ((gather_rates hF hβ hm).1 (EReal.coe_lt_coe_iff.mp ((le_max_right _ _).trans_lt h1)))

/-- A member with limits inside the half-plane tends to a member. -/
lemma part_member {F : Filter (ℝ × ℝ)} {p₀ : ℝ × ℝ} (h0 : p₀ ∈ half) (hp : F ≤ 𝓝 p₀) {a b : EReal} {x : ℝ} (ha : a < x) (hb : (x : EReal) < b) :
    Tendsto (part L a x b) F (𝓝 (part L a x b p₀)) := by
  have c : ∀ e, Tendsto (fun p : ℝ × ℝ => L.Fe (place p.1 p.2 e)) F (𝓝 (L.Fe (place p₀.1 p₀.2 e))) := fun e => ((continuous_Fe_place L e).tendsto p₀).mono_left hp
  exact ((c x).sub (c a)).div ((c b).sub (c a)) (ch_pos h0 (ha.trans hb)).ne'

/-- While `1 / s` stays bounded, a slope that falls without end at one age does so at every age at which it is not above 0. -/
lemma rate_sinks (T : Tame L) {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) {B : ℝ} (bound : ∀ᶠ p : ℝ × ℝ in F, p.2 ≤ B) {y : ℝ}
    (neg : ∀ᶠ p in F, rate L p y ≤ 0) (h0 : Tendsto (fun p => rate L p 0) F atBot) : Tendsto (fun p => rate L p y) F atBot := by
  obtain ⟨K, hK⟩ : ∃ K, K = exp (B * |0 - y|) := ⟨_, rfl⟩
  have K0 : 0 < K := hK ▸ exp_pos _
  have t : Tendsto (fun p => B + -(|rate L p 0| / K)) F atBot :=
    tendsto_const_nhds.add_atBot (tendsto_neg_atTop_atBot.comp ((tendsto_abs_atBot_atTop.comp h0).atTop_div_const K0))
  refine tendsto_atBot_mono' _ ?_ t
  filter_upwards [hF, bound, neg] with p hp h1 h2
  have h3 : 0 < p.2 := hp
  have h4 := T.rate_near h3.le y 0
  have h5 : exp (p.2 * |0 - y|) ≤ K := hK ▸ exp_le_exp.mpr (mul_le_mul_of_nonneg_right h1 (abs_nonneg _))
  have h6 := abs_sub_abs_le_abs_sub (rate L p 0) (rate L p y)
  have h7 := abs_nonneg (rate L p y)
  have h8 : exp (p.2 * |0 - y|) * (p.2 + |rate L p y|) ≤ K * (B + |rate L p y|) := mul_le_mul h5 (by linarith) (by positivity) K0.le
  have h9 : |rate L p 0| / K ≤ B + |rate L p y| := by rw [div_le_iff₀ K0]; linarith
  rw [abs_of_nonpos h2] at h9
  linarith

/-- Every age far above the mode while `1 / s` stays bounded: the slope of the log density tends to the same at every age, a number or minus infinity. -/
lemma rates_low (T : Tame L) {U : Ultrafilter (ℝ × ℝ)} (hF : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) {β : ℝ}
    (hb : Tendsto (fun p : ℝ × ℝ => p.2) U (𝓝 β)) (ha : Tendsto (fun p : ℝ × ℝ => p.1) U atBot) :
    ∃ R : EReal, ∀ y, Tendsto (fun p => ((rate L p y : ℝ) : EReal)) U (𝓝 R) := by
  have hz : ∀ y : ℝ, Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) U atTop := fun y => by
    simpa [sub_eq_add_neg] using (hb.mul_const y).add_atTop (tendsto_neg_atBot_atTop.comp ha)
  have hb0 : 0 ≤ β := ge_of_tendsto hb (hF.mono fun p hp => le_of_lt hp)
  obtain ⟨w, hw⟩ := L.falls_somewhere
  have neg : ∀ y, ∀ᶠ p in (U : Filter (ℝ × ℝ)), rate L p y ≤ 0 := fun y => by
    filter_upwards [hF, (hz y).eventually (eventually_ge_atTop w)] with p hp h1
    exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt hp) ((L.falls.antitone h1).trans hw.le)
  have bound : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p.2 ≤ β + 1 := hb.eventually (ge_mem_nhds (by linarith))
  obtain ⟨R, -, hR⟩ := isCompact_univ.ultrafilter_le_nhds (U.map fun p => ((rate L p 0 : ℝ) : EReal)) (by simp)
  have hR : Tendsto (fun p => ((rate L p 0 : ℝ) : EReal)) U (𝓝 R) := hR
  have hR0 : R ≤ 0 := le_of_tendsto hR ((neg 0).mono fun p hp => by exact_mod_cast hp)
  refine ⟨R, fun y => ?_⟩
  induction R with
  | top => exact absurd hR0 (by simp)
  | coe R => exact EReal.tendsto_coe.mpr (rates_all T hF hb ha (EReal.tendsto_coe.mp hR) y)
  | bot =>
    exact EReal.tendsto_coe_nhds_bot_iff.mpr (rate_sinks T hF bound (neg y) (EReal.tendsto_coe_nhds_bot_iff.mp hR))

/-- The same where every age is far below the mode: a number or infinity. -/
lemma rates_high (T : Tame L) {U : Ultrafilter (ℝ × ℝ)} (hF : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) {β : ℝ}
    (hb : Tendsto (fun p : ℝ × ℝ => p.2) U (𝓝 β)) (ha : Tendsto (fun p : ℝ × ℝ => p.1) U atTop) :
    ∃ R : EReal, ∀ y, Tendsto (fun p => ((rate L p y : ℝ) : EReal)) U (𝓝 R) := by
  obtain ⟨R, h⟩ := rates_low T.mirror (U := U.map turned) hF hb (tendsto_neg_atTop_atBot.comp ha)
  refine ⟨-R, fun y => ?_⟩
  have h : Tendsto (fun p => ((rate L.mirror (turned p) (-y) : ℝ) : EReal)) U (𝓝 R) := h (-y)
  simp only [rate_turned, EReal.coe_neg] at h
  simpa using h.neg

/-- The spread goes to 0 and the location runs off: the slope of the log density goes to infinity at every age, or to minus infinity. -/
lemma rates_far {F : Filter (ℝ × ℝ)} (hF : ∀ᶠ p in F, p ∈ half) (hβ : Tendsto (fun p : ℝ × ℝ => p.2) F atTop)
    (hm : Tendsto (fun p : ℝ × ℝ => p.1 / p.2) F atBot) (y : ℝ) : Tendsto (fun p => rate L p y) F atBot := by
  have far : Tendsto (fun p : ℝ × ℝ => y - p.1 / p.2) F atTop := by
    simpa [sub_eq_add_neg] using tendsto_const_nhds.add_atTop (tendsto_neg_atBot_atTop.comp hm)
  have hz : Tendsto (fun p : ℝ × ℝ => p.2 * y - p.1) F atTop := (hβ.atTop_mul_atTop₀ far).congr' (hF.mono fun p hp => (place_eq hp y).symm)
  obtain ⟨w, hw⟩ := L.falls_somewhere
  refine tendsto_atBot_mono' F ?_ (tendsto_neg_atTop_atBot.comp (hβ.const_mul_atTop (show 0 < -L.h' w by linarith)))
  filter_upwards [hF, hz.eventually (eventually_ge_atTop w)] with p hp h1
  have := mul_le_mul_of_nonneg_left (L.falls.antitone h1) (le_of_lt hp)
  simp only [Function.comp_apply, rate]; linarith

/-- **Where members can run off to**: to a member; or so that the slope of the log density tends to the same at every age, a number or one of the infinities; or so that the
spread goes to 0 and the location to a number. -/
theorem runs_to (T : Tame L) (U : Ultrafilter (ℝ × ℝ)) (hF : ∀ᶠ p in (U : Filter (ℝ × ℝ)), p ∈ half) :
    (∃ p₀ ∈ half, (U : Filter (ℝ × ℝ)) ≤ 𝓝 p₀) ∨ (∃ R : EReal, ∀ y, Tendsto (fun p => ((rate L p y : ℝ) : EReal)) U (𝓝 R)) ∨
      ∃ m : ℝ, Tendsto (fun p : ℝ × ℝ => p.2) U atTop ∧ Tendsto (fun p : ℝ × ℝ => p.1 / p.2) U (𝓝 m) := by
  have cpt : ∀ f : ℝ × ℝ → ℝ, ∃ r : EReal, Tendsto (fun p => ((f p : ℝ) : EReal)) U (𝓝 r) := fun f => by
    obtain ⟨r, -, hr⟩ := isCompact_univ.ultrafilter_le_nhds (U.map fun p => ((f p : ℝ) : EReal)) (by simp)
    exact ⟨r, hr⟩
  obtain ⟨β, hβ⟩ := cpt fun p => p.2
  have hβ0 : 0 ≤ β := ge_of_tendsto hβ (hF.mono fun p hp => EReal.coe_nonneg.mpr (le_of_lt hp))
  induction β with
  | bot => simp at hβ0
  | top =>
    have hβ := EReal.tendsto_coe_nhds_top_iff.mp hβ
    obtain ⟨m, hm⟩ := cpt fun p => p.1 / p.2
    induction m with
    | coe m => exact Or.inr (Or.inr ⟨m, hβ, EReal.tendsto_coe.mp hm⟩)
    | bot => exact Or.inr (Or.inl ⟨⊥, fun y => EReal.tendsto_coe_nhds_bot_iff.mpr (rates_far hF hβ (EReal.tendsto_coe_nhds_bot_iff.mp hm) y)⟩)
    | top =>
      have hm := EReal.tendsto_coe_nhds_top_iff.mp hm
      refine Or.inr (Or.inl ⟨⊤, fun y => EReal.tendsto_coe_nhds_top_iff.mpr ?_⟩)
      have t := rates_far (L := L.mirror) (F := (U : Filter (ℝ × ℝ)).map turned) hF hβ
        (by simpa [Tendsto, Filter.map_map, Function.comp_def, turned, neg_div] using tendsto_neg_atTop_atBot.comp hm) (-y)
      have t : Tendsto (fun p => rate L.mirror (turned p) (-y)) U atBot := t
      simp only [rate_turned] at t
      simpa [Function.comp_def] using tendsto_neg_atBot_atTop.comp t
  | coe β =>
    have hβ := EReal.tendsto_coe.mp hβ
    have hβ0 : 0 ≤ β := by exact_mod_cast hβ0
    obtain ⟨α, hα⟩ := cpt fun p => p.1
    induction α with
    | bot => exact Or.inr (Or.inl (rates_low T hF hβ (EReal.tendsto_coe_nhds_bot_iff.mp hα)))
    | top => exact Or.inr (Or.inl (rates_high T hF hβ (EReal.tendsto_coe_nhds_top_iff.mp hα)))
    | coe α =>
      have h0 : (U : Filter (ℝ × ℝ)) ≤ 𝓝 (α, β) := by
        have := (EReal.tendsto_coe.mp hα).prodMk_nhds hβ
        exact this
      rcases hβ0.eq_or_lt with rfl | hβ0
      · exact Or.inr (Or.inl ⟨(0 : ℝ), fun y => EReal.tendsto_coe.mpr (flat_rates T hF h0 y)⟩)
      · exact Or.inl ⟨_, hβ0, h0⟩

/-! ## Members that go to each tilt -/

/-- Members along which the slope of the log density tends to a number below 0 at every age. -/
lemma some_slope_neg (T : Tame L) {H : ℝ} (hH : 0 < H) :
    ∃ F : Filter (ℝ × ℝ), F.NeBot ∧ (∀ᶠ p in F, p ∈ half) ∧ ∀ y, Tendsto (fun p => rate L p y) F (𝓝 (-H)) := by
  obtain ⟨w₀, hw₀⟩ := L.falls_somewhere
  set g : ℝ → ℝ × ℝ := fun w => (-w, H / -L.h' w) with hg
  have pos : ∀ w, w₀ ≤ w → 0 < -L.h' w ∧ -L.h' w₀ ≤ -L.h' w := fun w hw => by
    have := L.falls.antitone hw; constructor <;> linarith
  have hF : ∀ᶠ p in map g atTop, p ∈ half := by
    rw [eventually_map]
    filter_upwards [eventually_ge_atTop w₀] with w hw using div_pos hH (pos w hw).1
  have hb : ∀ᶠ p in map g atTop, p.2 ≤ H / -L.h' w₀ := by
    rw [eventually_map]
    filter_upwards [eventually_ge_atTop w₀] with w hw using div_le_div_of_nonneg_left hH.le (pos w₀ le_rfl).1 (pos w hw).2
  have hα : Tendsto (fun p : ℝ × ℝ => p.1) (map g atTop) atBot := tendsto_neg_atTop_atBot
  have h0 : Tendsto (fun p => rate L p 0) (map g atTop) (𝓝 (-H)) := by
    refine tendsto_const_nhds.congr' ?_
    change ∀ᶠ w in atTop, -H = rate L (g w) 0
    filter_upwards [eventually_ge_atTop w₀] with w hw
    have := (pos w hw).1.ne'
    simp only [rate, hg, mul_zero, zero_sub, neg_neg]
    rw [div_neg, neg_mul, div_mul_cancel₀ _ (by linarith [(pos w hw).1])]
  refine ⟨map g atTop, inferInstance, hF, fun y => ?_⟩
  rw [tendsto_iff_ultrafilter]
  intro U hU
  obtain ⟨b, -, hb'⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := H / -L.h' w₀)).ultrafilter_le_nhds (U.map fun p => p.2) (by
    rw [le_principal_iff]
    exact hU ((hF.and hb).mono fun p hp => ⟨le_of_lt hp.1, hp.2⟩))
  exact rates_all T (hU hF) hb' (hα.mono_left hU) (h0.mono_left hU) y

/-- And to any number. -/
lemma some_slope (T : Tame L) (k : ℝ) : ∃ F : Filter (ℝ × ℝ), F.NeBot ∧ (∀ᶠ p in F, p ∈ half) ∧ ∀ y, Tendsto (fun p => rate L p y) F (𝓝 k) := by
  rcases lt_trichotomy k 0 with h | rfl | h
  · simpa using some_slope_neg T (neg_pos.mpr h)
  · have hF : ∀ᶠ p in map (fun b : ℝ => ((0 : ℝ), b)) (𝓝[>] 0), p ∈ half := self_mem_nhdsWithin
    have hle : map (fun b : ℝ => ((0 : ℝ), b)) (𝓝[>] 0) ≤ 𝓝 (0, 0) :=
      ((by fun_prop : Continuous fun b : ℝ => ((0 : ℝ), b)).tendsto 0).mono_left nhdsWithin_le_nhds
    exact ⟨_, inferInstance, hF, flat_rates T hF hle⟩
  · obtain ⟨F, hN, hF, hk⟩ := some_slope_neg T.mirror h
    refine ⟨F.map turned, inferInstance, hF, fun y => ?_⟩
    have := rates_turned (L := L.mirror) hk y
    rwa [mirror_mirror, neg_neg] at this

end Off

/-! ## The limits of the members are the limit laws -/

variable {ι : Type*} [Fintype ι] {w p x : ι → ℝ} {a b : ι → EReal}

/-- The chances at the points of the member `θ = (m / s, 1 / s)`. -/
noncomputable def parts (L : Law) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) (θ : ℝ × ℝ) : ι → ℝ := fun i => part L (a i) (x i) (b i) θ

/-- What a family of members tends to is a member or a limit law. -/
lemma limit_is (T : Tame L) (hs : Points w p a x b) (U : Ultrafilter (ℝ × ℝ)) (hU : ∀ᶠ θ in (U : Filter (ℝ × ℝ)), θ ∈ half) :
    ∃ v ∈ parts L a x b '' half ∪ {v | IsLimitLaw a x b v}, Tendsto (parts L a x b) U (𝓝 v) := by
  rcases runs_to T U hU with ⟨θ, hθ, h⟩ | ⟨R, h⟩ | ⟨m, hβ, hm⟩
  · exact ⟨_, Or.inl ⟨θ, hθ, rfl⟩, tendsto_pi_nhds.mpr fun i => part_member hθ h (hs.after i) (hs.before i)⟩
  · induction R with
    | bot =>
      refine ⟨_, Or.inr .one, tendsto_pi_nhds.mpr fun i => ?_⟩
      obtain ⟨d, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (hs.after i)
      exact part_one hU (hs.after i) (hs.before i) (EReal.coe_lt_coe_iff.mp h2) h1.le (EReal.tendsto_coe_nhds_bot_iff.mp (h d))
    | top =>
      refine ⟨_, Or.inr .zero, tendsto_pi_nhds.mpr fun i => ?_⟩
      obtain ⟨d, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (hs.before i)
      exact part_zero hU (hs.after i) (hs.before i) (EReal.coe_lt_coe_iff.mp h1) h2.le (EReal.tendsto_coe_nhds_top_iff.mp (h d))
    | coe k => exact ⟨_, Or.inr (.tilt k), tendsto_pi_nhds.mpr fun i => part_tilt hU (hs.after i) (hs.before i) (hs.ends i) fun y => EReal.tendsto_coe.mp (h y)⟩
  · obtain ⟨q, hq, h⟩ := (isCompact_Icc (a := (0 : ℝ)) (b := 1)).ultrafilter_le_nhds (U.map fun θ : ℝ × ℝ => L.F (θ.2 * m - θ.1)) (by
      rw [le_principal_iff]
      change ∀ᶠ θ : ℝ × ℝ in (U : Filter (ℝ × ℝ)), L.F (θ.2 * m - θ.1) ∈ Icc (0 : ℝ) 1
      exact Eventually.of_forall fun θ => ⟨(L.F_pos _).le, (L.F_lt_one _).le⟩)
    exact ⟨_, Or.inr (IsLimitLaw.step m hq), tendsto_pi_nhds.mpr fun i => part_step hU hβ hm h (hs.after i) (hs.before i)⟩

/-- Members come as near as one likes to each limit law. -/
lemma reached (T : Tame L) (hs : Points w p a x b) {v : ι → ℝ} (hv : IsLimitLaw a x b v) : v ∈ closure (parts L a x b '' half) := by
  have steps : ∀ t, ∀ q ∈ Icc (0 : ℝ) 1, (fun i => step t q (x i)) ∈ closure (parts L a x b '' half) := fun t => by
    have c : Continuous fun (q : ℝ) (i : ι) => step t q (x i) := continuous_pi fun i => by unfold step; split_ifs <;> fun_prop
    have k := closure_minimal (s := Ioo (0 : ℝ) 1) (t := {q | (fun i => step t q (x i)) ∈ closure (parts L a x b '' half)}) (fun q hq => ?_)
      (isClosed_closure.preimage c)
    · rwa [closure_Ioo zero_ne_one] at k
    · obtain ⟨z, hz⟩ := quantile L hq.1 hq.2
      refine mem_closure_of_tendsto (b := toward t z) (tendsto_pi_nhds.mpr fun i => part_step (toward_half t z) (toward_top t z) (toward_mode t z) ?_ (hs.after i)
        (hs.before i)) ((toward_half t z).mono fun θ h => ⟨θ, h, rfl⟩)
      refine tendsto_const_nhds.congr' ((toward_place t z).mono fun θ h => ?_)
      change q = L.F (θ.2 * t - θ.1)
      rw [h, hz]
  cases hv with
  | zero =>
    obtain ⟨M, hM⟩ := (Set.finite_range x).bddAbove
    convert steps (M + 1) 0 (by norm_num) using 2 with i
    have : x i < M + 1 := (hM ⟨i, rfl⟩).trans_lt (lt_add_one M)
    simp [step, this]
  | one =>
    obtain ⟨M, hM⟩ := (Set.finite_range x).bddBelow
    convert steps (M - 1) 0 (by norm_num) using 2 with i
    have : M - 1 < x i := (sub_one_lt M).trans_le (hM ⟨i, rfl⟩)
    simp [step, this.not_gt, this.ne']
  | step t hq => exact steps t _ hq
  | tilt k =>
    obtain ⟨F, hN, hF, hk⟩ := some_slope T k
    exact mem_closure_of_tendsto (b := F) (tendsto_pi_nhds.mpr fun i => part_tilt hF (hs.after i) (hs.before i) (hs.ends i) hk) (hF.mono fun θ h => ⟨θ, h, rfl⟩)

/-- **What the limits are**, for a law of the line: the laws that members come as near to as one likes, by their chances at the points, are the members and the limit laws, all
of these and no others. -/
theorem closure_parts (T : Tame L) (hs : Points w p a x b) : closure (parts L a x b '' half) = parts L a x b '' half ∪ {v | IsLimitLaw a x b v} := by
  refine Subset.antisymm (fun v hv => ?_) (union_subset subset_closure fun v hv => reached T hs hv)
  rw [mem_closure_iff_clusterPt, ← map_principal] at hv
  obtain ⟨U, hU, t⟩ := mapClusterPt_iff_ultrafilter.mp hv
  obtain ⟨v', hv', t'⟩ := limit_is T hs U (le_principal_iff.mp hU)
  rw [tendsto_nhds_unique t t']
  exact hv'

/-! ## Families in their own parameters -/

section Families

variable {D : Set (ℝ × ℝ)} {ab back : ℝ × ℝ → ℝ × ℝ} {G g : ℝ × ℝ → ℝ → ℝ}

/-- A family of the age itself. -/
lemma members_age (H : Family L .age D ab back G g) : members D G a x b = parts L a x b '' half := by
  have e : ∀ θ ∈ D, chances G a x b θ = parts L a x b (ab θ) := fun θ hθ => by
    have h1 : ∀ y : ℝ, G θ y = L.F ((ab θ).2 * y - (ab θ).1) := fun y => H.dist θ hθ y trivial
    have h2 : ∀ e, upTo (G θ) e = L.Fe (place (ab θ).1 (ab θ).2 e) := fun e => by
      induction e with
      | bot => rfl
      | top => rfl
      | coe y => exact h1 y
    ext i
    simp only [chances, given, parts, part, ch, Law.chance, h2, h1, place_coe, Law.Fe_coe]
  ext v
  constructor
  · rintro ⟨θ, hθ, rfl⟩; exact ⟨ab θ, H.maps hθ, (e θ hθ).symm⟩
  · rintro ⟨q, hq, rfl⟩; exact ⟨back q, H.maps' hq, by rw [e _ (H.maps' hq), H.right q hq]⟩

/-- An end of a window on the scale of the logs. The log of the age 0 is minus infinity: a window from age 0 has no start. -/
noncomputable def logOf : EReal → EReal
  | ⊥ => ⊥
  | ⊤ => ⊤
  | (y : ℝ) => if y ≤ 0 then ⊥ else (log y : ℝ)

lemma logOf_pos {y : ℝ} (h : 0 < y) : logOf y = (log y : ℝ) := by
  change (if y ≤ 0 then ⊥ else ((log y : ℝ) : EReal)) = _
  rw [ite_eq_right (not_le.mpr h)]

lemma logOf_zero : logOf 0 = ⊥ := by
  change (if (0 : ℝ) ≤ 0 then ⊥ else ((log 0 : ℝ) : EReal)) = _
  rw [ite_eq_left le_rfl]

/-- What the plotted points are for a law of the log of the age: as `Points`, with ages above 0 and windows that start at the age 0 or later. A point without a start has
`a i = 0`, and one without an end `b i = ⊤`. Each point has a start above 0 or an end. -/
structure AgePoints (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : Prop where
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1
  start : ∀ i, 0 ≤ a i
  after : ∀ i, a i < x i
  before : ∀ i, (x i : EReal) < b i
  ends : ∀ i, a i ≠ 0 ∨ b i ≠ ⊤

lemma AgePoints.age_pos (hs : AgePoints w p a x b) (i : ι) : 0 < x i := by exact_mod_cast (hs.start i).trans_lt (hs.after i)

/-- The same points on the scale of the logs. -/
lemma AgePoints.logs (hs : AgePoints w p a x b) : Points w p (fun i => logOf (a i)) (fun i => log (x i)) fun i => logOf (b i) := by
  have lt : ∀ i, logOf (a i) < (log (x i) : ℝ) ∧ (a i ≠ 0 → logOf (a i) ≠ ⊥) := fun i => by
    have h1 := hs.start i
    have h2 := hs.after i
    generalize a i = a at *
    induction a with
    | bot => simp at h1
    | top => simp at h2
    | coe a =>
      have h1 : 0 ≤ a := by exact_mod_cast h1
      have h2 := EReal.coe_lt_coe_iff.mp h2
      rcases h1.eq_or_lt with rfl | h1
      · rw [EReal.coe_zero, logOf_zero]; exact ⟨EReal.bot_lt_coe _, fun h => absurd rfl h⟩
      · rw [logOf_pos h1]; exact ⟨EReal.coe_lt_coe_iff.mpr (log_lt_log h1 h2), fun _ => EReal.coe_ne_bot _⟩
  have gt : ∀ i, (log (x i) : ℝ) < logOf (b i) ∧ (b i ≠ ⊤ → logOf (b i) ≠ ⊤) := fun i => by
    have h1 := hs.age_pos i
    have h2 := hs.before i
    generalize b i = b at *
    induction b with
    | bot => simp at h2
    | top => exact ⟨EReal.coe_lt_top _, fun h => absurd rfl h⟩
    | coe b =>
      have h2 := EReal.coe_lt_coe_iff.mp h2
      rw [logOf_pos (h1.trans h2)]; exact ⟨EReal.coe_lt_coe_iff.mpr (log_lt_log h1 h2), fun _ => EReal.coe_ne_top _⟩
  exact ⟨hs.weight, hs.chance, fun i => (lt i).1, fun i => (gt i).1, fun i => (hs.ends i).imp (lt i).2 (gt i).2⟩

/-- A family of the log of the age. -/
lemma members_log (H : Family L .log D ab back G g) (hs : AgePoints w p a x b) :
    members D G a x b = parts L (fun i => logOf (a i)) (fun i => log (x i)) (fun i => logOf (b i)) '' half := by
  have e : ∀ θ ∈ D, chances G a x b θ = parts L (fun i => logOf (a i)) (fun i => log (x i)) (fun i => logOf (b i)) (ab θ) := fun θ hθ => by
    have h1 : ∀ y : ℝ, 0 < y → G θ y = L.F ((ab θ).2 * log y - (ab θ).1) := fun y hy => H.dist θ hθ y hy
    have h2 : ∀ e : EReal, 0 ≤ e → upTo (G θ) e = L.Fe (place (ab θ).1 (ab θ).2 (logOf e)) := fun e he => by
      induction e with
      | bot => simp at he
      | top => rfl
      | coe y =>
        have he : 0 ≤ y := by exact_mod_cast he
        rcases he.eq_or_lt with rfl | hy
        · rw [EReal.coe_zero, logOf_zero]; exact H.dist_zero rfl θ hθ
        · rw [logOf_pos hy]; exact h1 y hy
    ext i
    have hb : 0 ≤ b i := (hs.start i).trans ((hs.after i).trans (hs.before i)).le
    simp only [chances, given, parts, part, ch, Law.chance, h2 _ (hs.start i), h2 _ hb, h1 _ (hs.age_pos i), place_coe, Law.Fe_coe]
  ext v
  constructor
  · rintro ⟨θ, hθ, rfl⟩; exact ⟨ab θ, H.maps hθ, (e θ hθ).symm⟩
  · rintro ⟨q, hq, rfl⟩; exact ⟨back q, H.maps' hq, by rw [e _ (H.maps' hq), H.right q hq]⟩

lemma parts_range (hs : Points w p a x b) : parts L a x b '' half ⊆ Icc 0 1 := by
  rintro _ ⟨θ, hθ, rfl⟩
  have k := fun i => part_mem (L := L) (hs.after i) (hs.before i) hθ
  exact ⟨fun i => (k i).1, fun i => (k i).2⟩

/-- The limit laws of a family of the age. -/
theorem closure_age (T : Tame L) (H : Family L .age D ab back G g) (hs : Points w p a x b) :
    closure (members D G a x b) = members D G a x b ∪ {v | IsLimitLaw a x b v} := by
  rw [members_age H]; exact closure_parts T hs

lemma range_age (H : Family L .age D ab back G g) (hs : Points w p a x b) : members D G a x b ⊆ Icc 0 1 := by
  rw [members_age H]; exact parts_range hs

/-- The tilt `k` on the scale of the logs, for an age and a window on that of the ages: a density that goes as `x ^ (k - 1)` inside the window. Written out it is
`(x ^ k - a ^ k) / (b ^ k - a ^ k)`, and for the other windows what `ageTilt_coe`, `ageTilt_top` and `ageTilt_zero` say. -/
noncomputable def ageTilt (k : ℝ) (a : EReal) (x : ℝ) (b : EReal) : ℝ := tilt k (logOf a) (log x) (logOf b)

lemma exp_logs (k : ℝ) {y z : ℝ} (hy : 0 < y) (hz : 0 < z) : exp (k * (log z - log y)) = (z / y) ^ k := by
  rw [rpow_def_of_pos (div_pos hz hy), log_div hz.ne' hy.ne', mul_comm]

lemma ageTilt_coe (k : ℝ) {a x b : ℝ} (ha : 0 < a) (hx : a < x) (hb : x < b) :
    ageTilt k a x b = if k = 0 then log (x / a) / log (b / a) else (x ^ k - a ^ k) / (b ^ k - a ^ k) := by
  have hx0 := ha.trans hx
  have hb0 := hx0.trans hb
  rw [ageTilt, logOf_pos ha, logOf_pos hb0, tilt_coe, exp_logs k ha hx0, exp_logs k ha hb0, log_div hx0.ne' ha.ne', log_div hb0.ne' ha.ne', div_rpow hx0.le ha.le,
    div_rpow hb0.le ha.le]
  have h := (rpow_pos_of_pos ha k).ne'
  rw [div_sub_one h, div_sub_one h, div_div_div_cancel_right₀ h]

lemma ageTilt_top (k : ℝ) {a x : ℝ} (ha : 0 < a) (hx : a < x) : ageTilt k a x ⊤ = if k < 0 then 1 - (x / a) ^ k else 0 := by
  rw [ageTilt, logOf_pos ha, ← exp_logs k ha (ha.trans hx)]; rfl

lemma ageTilt_zero (k : ℝ) {x b : ℝ} (hx : 0 < x) (hb : x < b) : ageTilt k 0 x b = if 0 < k then (x / b) ^ k else 1 := by
  rw [ageTilt, logOf_zero, logOf_pos (hx.trans hb), ← exp_logs k (hx.trans hb) hx]; rfl

/-- **The limit laws of Theorem 35, part 3, for a law of the log of the age**, by their chances at the points: 0 at every age, 1 at every age, the steps at the ages above
0, and the tilts on the scale of the logs. -/
inductive IsAgeLimit (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) : (ι → ℝ) → Prop
  | zero : IsAgeLimit a x b fun _ => 0
  | one : IsAgeLimit a x b fun _ => 1
  | step {t q : ℝ} (ht : 0 < t) (hq : q ∈ Icc (0 : ℝ) 1) : IsAgeLimit a x b fun i => step t q (x i)
  | tilt (k : ℝ) : IsAgeLimit a x b fun i => ageTilt k (a i) (x i) (b i)

lemma step_log {t x : ℝ} (ht : 0 < t) (hx : 0 < x) (q : ℝ) : step (log t) q (log x) = step t q x := by
  simp only [step, log_lt_log_iff hx ht, log_injOn_pos.eq_iff (mem_Ioi.mpr hx) (mem_Ioi.mpr ht)]

/-- They are the limit laws of part 3 at the logs of the ages and of the ends of the windows. -/
theorem ageLimit_iff (hx : ∀ i, 0 < x i) (v : ι → ℝ) :
    IsAgeLimit a x b v ↔ IsLimitLaw (fun i => logOf (a i)) (fun i => log (x i)) (fun i => logOf (b i)) v := by
  constructor
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | @step t q ht hq =>
      have := IsLimitLaw.step (a := fun i => logOf (a i)) (x := fun i => log (x i)) (b := fun i => logOf (b i)) (log t) hq
      simpa only [step_log ht (hx _)] using this
    | tilt k => exact .tilt k
  · intro h
    cases h with
    | zero => exact .zero
    | one => exact .one
    | @step t q hq =>
      have := IsAgeLimit.step (a := a) (x := x) (b := b) (exp_pos t) hq
      simpa only [← step_log (exp_pos t) (hx _), log_exp] using this
    | tilt k => exact .tilt k

/-- The limit laws of a family of the log of the age. -/
theorem closure_log (T : Tame L) (H : Family L .log D ab back G g) (hs : AgePoints w p a x b) :
    closure (members D G a x b) = members D G a x b ∪ {v | IsAgeLimit a x b v} := by
  simp only [ageLimit_iff hs.age_pos]
  rw [members_log H hs]; exact closure_parts T hs.logs

lemma range_log (H : Family L .log D ab back G g) (hs : AgePoints w p a x b) : members D G a x b ⊆ Icc 0 1 := by
  rw [members_log H hs]; exact parts_range hs.logs

/-- `tiltBound` on the scale of the logs: the sum of the squares of the distances from the plotted chances to the ranges of the tilt's chances over `k0 ≤ k ≤ k1`. -/
noncomputable def ageBound (w p : ι → ℝ) (a : ι → EReal) (x : ι → ℝ) (b : ι → EReal) (k0 k1 : EReal) : ℝ :=
  tiltBound w p (fun i => logOf (a i)) (fun i => log (x i)) (fun i => logOf (b i)) k0 k1

/-- `least_of_ranges` for a family of the log of the age. -/
theorem least_of_ranges_log (T : Tame L) (H : Family L .log D ab back G g) (hs : AgePoints w p a x b) {θ : ℝ × ℝ} (hθ : θ ∈ D) {κ : Type*} {k0 k1 : κ → EReal}
    (cover : ∀ k : ℝ, ∃ j, k0 j ≤ k ∧ (k : EReal) ≤ k1 j) (far : ∀ j, squares G w p a x b θ ≤ ageBound w p a x b (k0 j) (k1 j))
    (steps : ∀ j, squares G w p a x b θ ≤ off w p fun i => step (x j) (meanAt w p x (x j)) (x i)) : ∃ θ, IsLeast D G w p a x b θ := by
  have hc := closure_log T H hs
  simp only [ageLimit_iff hs.age_pos] at hc
  refine least_of_ranges hc (range_log H hs) hs.logs hθ cover far fun j => ?_
  have e : meanAt w p (fun i => log (x i)) (log (x j)) = meanAt w p x (x j) := by
    classical
    simp only [meanAt, log_injOn_pos.eq_iff (mem_Ioi.mpr (hs.age_pos _)) (mem_Ioi.mpr (hs.age_pos j))]
  simpa only [e, step_log (hs.age_pos j) (hs.age_pos _)] using steps j

end Families

end Surpyval.MeasureWindowLaws

#print axioms Surpyval.MeasureWindowLaws.runs_to
#print axioms Surpyval.MeasureWindowLaws.closure_parts
#print axioms Surpyval.MeasureWindowLaws.closure_age
#print axioms Surpyval.MeasureWindowLaws.closure_log
#print axioms Surpyval.MeasureWindowLaws.ageLimit_iff
#print axioms Surpyval.MeasureWindowLaws.least_of_ranges_log
