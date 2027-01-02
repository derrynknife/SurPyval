import SurpyvalProofs.FirstPageMembers
import SurpyvalProofs.NormalEnds

/-!
# A member of a place and a spread: how fast its density falls, and what a window lets through

The page "Proofs for Fits to Truncated Data" (`docs/proofs/truncated.rst`), what its Theorem 1 rests on. A member is a point `p = (μ / σ, 1 / σ)` of the
half-plane, as on the first page: `p.2` is the page's `a` and `p.1` its `-b`. At the time `y` its place is `z = p.2 * y - p.1`, its density
`de L p y`, and the slope of the log of that `rate L p y` (minus the `ρ` of the page). `ch L p a b` is its chance of the stretch from `a` to `b`.

What the four laws of the page have in common, besides a slope of the log density that falls strictly (`Law`), is `Tame`: that slope cannot change
faster than an exponential. It holds for the normal, the logistic, the smallest value's and the largest value's law. `SoftLeft` says that the slope
grows more slowly than any exponential to the left, which holds for all but the largest value's (GumbelLEV).
-/

open Real Set Filter Topology

namespace Surpyval.WindowedLaw

open FirstPageLaw FirstPageRows FirstPageMembers FirstPageExists

/-! ## The four laws -/

/-- The slope `h'` of the log density cannot change faster than an exponential. -/
structure Tame (L : Law) : Prop where
  near : ∀ z z', |L.h' z' - L.h' z| ≤ (exp |z' - z| - 1) * (1 + |L.h' z|)
  far : ∃ C, 0 ≤ C ∧ ∀ z, 1 ≤ |z| → log (1 + |L.h' (2 * z)|) ≤ C * (1 + log (1 + |L.h' z|))

/-- To the left the slope `h'` grows more slowly than any exponential. -/
def SoftLeft (L : Law) : Prop := ∀ ε : ℝ, 0 < ε → ∃ C, ∀ z ≤ 0, log (1 + |L.h' z|) ≤ C + ε * |z|

/-- To the right. -/
def SoftRight (L : Law) : Prop := ∀ ε : ℝ, 0 < ε → ∃ C, ∀ z, 0 ≤ z → log (1 + |L.h' z|) ≤ C + ε * |z|

lemma Tame.mirror {L : Law} (T : Tame L) : Tame L.mirror := by
  obtain ⟨C, hC, h⟩ := T.far
  refine ⟨fun z z' => ?_, C, hC, fun z hz => ?_⟩
  · have := T.near (-z) (-z')
    simp only [Law.mirror, abs_neg]
    rw [show -L.h' (-z') - -L.h' (-z) = -(L.h' (-z') - L.h' (-z)) by ring, abs_neg, show |z' - z| = |-z' - -z| by rw [← abs_neg]; ring_nf]
    exact this
  · have := h (-z) (by rwa [abs_neg])
    simp only [Law.mirror, abs_neg]
    rwa [show -(2 * z) = 2 * -z by ring]

lemma SoftRight.mirror {L : Law} (T : SoftRight L) : SoftLeft L.mirror := fun ε hε => by
  obtain ⟨C, h⟩ := T ε hε
  exact ⟨C, fun z hz => by simpa [Law.mirror] using h (-z) (by linarith)⟩

lemma SoftLeft.mirror {L : Law} (T : SoftLeft L) : SoftRight L.mirror := fun ε hε => by
  obtain ⟨C, h⟩ := T ε hε
  exact ⟨C, fun z hz => by simpa [Law.mirror] using h (-z) (by linarith)⟩

private lemma exp_step (d : ℝ) : |exp d - 1| ≤ exp |d| - 1 := by
  rcases le_total 0 d with h | h
  · rw [abs_of_nonneg h, abs_of_nonneg (by linarith [add_one_le_exp d])]
  · rw [abs_of_nonpos h, abs_of_nonpos (by linarith [exp_le_one_iff.mpr h])]
    have e : exp d * exp (-d) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos d, exp_pos (-d), sq_nonneg (exp d - exp (-d)), sq_nonneg (exp d - 1), sq_nonneg (exp (-d) - 1)]

private lemma log_two_le : log 2 ≤ 1 := by linarith [log_two_lt_d9]

private lemma log_bounded {x : ℝ} (h : |x| ≤ 1) : log (1 + |x|) ≤ 1 :=
  (log_le_log (by positivity) (by linarith)).trans log_two_le

private lemma log_one_add_nonneg (x : ℝ) : 0 ≤ log (1 + |x|) := log_nonneg (by linarith [abs_nonneg x])

lemma normal_tame : Tame normal := by
  refine ⟨fun z z' => ?_, 1, zero_le_one, fun z hz => ?_⟩
  · simp only [normal]
    rw [show -z' - -z = -(z' - z) by ring, abs_neg, abs_neg]
    have h1 := add_one_le_exp |z' - z|
    have h2 := abs_nonneg (z' - z)
    have h3 := abs_nonneg z
    nlinarith
  · simp only [normal, abs_neg, abs_mul, abs_two, one_mul]
    have h3 := abs_nonneg z
    calc log (1 + 2 * |z|) ≤ log (2 * (1 + |z|)) := log_le_log (by positivity) (by linarith)
      _ = log 2 + log (1 + |z|) := log_mul two_ne_zero (by positivity)
      _ ≤ _ := by linarith [log_two_le]

lemma smallest_tame : Tame smallest := by
  refine ⟨fun z z' => ?_, 2, by norm_num, fun z hz => ?_⟩
  · simp only [smallest]
    have e : exp z' = exp z * exp (z' - z) := by rw [← exp_add]; ring_nf
    rw [show 1 - exp z' - (1 - exp z) = -(exp z * (exp (z' - z) - 1)) by rw [e]; ring, abs_neg, abs_mul, abs_of_pos (exp_pos z), mul_comm]
    refine mul_le_mul (exp_step _) ?_ (exp_pos z).le ((abs_nonneg _).trans (exp_step _))
    linarith [neg_abs_le (1 - exp z)]
  · simp only [smallest]
    have h0 := log_one_add_nonneg (1 - exp z)
    rcases le_total 0 z with h | h
    · have e1 : 1 + |1 - exp (2 * z)| = exp (2 * z) := by
        rw [abs_of_nonpos (by linarith [one_le_exp (show 0 ≤ 2 * z by linarith)])]; ring
      have e2 : 1 + |1 - exp z| = exp z := by rw [abs_of_nonpos (by linarith [one_le_exp h])]; ring
      rw [e1, e2, log_exp, log_exp]; linarith
    · have : |1 - exp (2 * z)| ≤ 1 := by
        rw [abs_of_nonneg (by linarith [exp_le_one_iff.mpr (show 2 * z ≤ 0 by linarith)])]; linarith [exp_pos (2 * z)]
      linarith [log_bounded this]

lemma largest_tame : Tame largest := by
  have := smallest_tame.mirror
  refine ⟨fun z z' => ?_, ?_⟩
  · have := this.near z z'
    simp only [Law.mirror, smallest, largest] at this ⊢
    convert this using 3 <;> ring_nf
  · obtain ⟨C, hC, h⟩ := this.far
    refine ⟨C, hC, fun z hz => ?_⟩
    have := h z hz
    simp only [Law.mirror, smallest, largest] at this ⊢
    convert this using 4 <;> ring_nf

private lemma logistic_slope (z : ℝ) : |logistic.h' z| ≤ 1 := by
  have h1 : 0 < exp z / (1 + exp z) := by positivity
  have h2 : exp z / (1 + exp z) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
  simp only [logistic]
  rw [abs_le]; constructor <;> linarith

lemma logistic_tame : Tame logistic := by
  refine ⟨fun z z' => ?_, 1, zero_le_one, fun z hz => ?_⟩
  · have key : ∀ u v : ℝ, u ≤ v → |logistic.h' v - logistic.h' u| ≤ exp (v - u) - 1 := fun u v huv => by
      have e : exp v = exp u * exp (v - u) := by rw [← exp_add]; ring_nf
      have hE : 1 ≤ exp (v - u) := one_le_exp (by linarith)
      have hu := exp_pos u
      have hv := exp_pos v
      have d : logistic.h' v - logistic.h' u = -(2 * (exp u * (exp (v - u) - 1)) / ((1 + exp u) * (1 + exp v))) := by
        simp only [logistic]; field_simp; rw [e]; ring
      rw [d, abs_neg, abs_of_nonneg (by have := mul_nonneg hu.le (sub_nonneg.mpr hE); positivity), div_le_iff₀ (by positivity)]
      have : exp u ≤ exp v := exp_le_exp.mpr huv
      nlinarith [mul_nonneg (sub_nonneg.mpr hE) hu.le, mul_nonneg (sub_nonneg.mpr hE) hv.le, mul_pos hu hv,
        mul_nonneg (sub_nonneg.mpr hE) (mul_pos hu hv).le]
    have : |logistic.h' z' - logistic.h' z| ≤ exp |z' - z| - 1 := by
      rcases le_total z z' with h | h
      · rw [abs_of_nonneg (sub_nonneg.mpr h)]; exact key z z' h
      · rw [abs_sub_comm, abs_sub_comm z' z, abs_of_nonneg (sub_nonneg.mpr h)]; exact key z' z h
    have h1 := one_le_exp (abs_nonneg (z' - z))
    nlinarith [abs_nonneg (logistic.h' z)]
  · linarith [log_bounded (logistic_slope (2 * z)), log_one_add_nonneg (logistic.h' z)]

private lemma soft_of_bounded {f : ℝ → ℝ} {S : Set ℝ} (h : ∀ z ∈ S, |f z| ≤ 1) {ε : ℝ} (hε : 0 < ε) :
    ∀ z ∈ S, log (1 + |f z|) ≤ 1 + ε * |z| := fun z hz => by
  linarith [log_bounded (h z hz), mul_nonneg hε.le (abs_nonneg z)]

private lemma normal_soft {ε : ℝ} (hε : 0 < ε) : ∃ C, ∀ z : ℝ, log (1 + |z|) ≤ C + ε * |z| := by
  refine ⟨ε - log ε, fun z => ?_⟩
  have hz := abs_nonneg z
  have := log_le_sub_one_of_pos (show 0 < ε * (1 + |z|) by positivity)
  rw [log_mul hε.ne' (by positivity)] at this
  linarith

lemma smallest_softLeft : SoftLeft smallest := fun _ hε => ⟨1, soft_of_bounded (S := Iic 0) (fun z hz => by
  have hz : z ≤ 0 := hz
  simp only [smallest]; rw [abs_of_nonneg (by linarith [exp_le_one_iff.mpr hz])]; linarith [exp_pos z]) hε⟩

lemma largest_softRight : SoftRight largest := fun _ hε => ⟨1, soft_of_bounded (S := Ici 0) (fun z hz => by
  have hz : 0 ≤ z := hz
  simp only [largest]
  rw [abs_of_nonpos (by linarith [exp_le_one_iff.mpr (neg_nonpos.mpr hz)])]; linarith [exp_pos (-z)]) hε⟩

lemma logistic_softLeft : SoftLeft logistic := fun _ hε =>
  ⟨1, soft_of_bounded (S := Iic 0) (fun z _ => logistic_slope z) hε⟩

lemma logistic_softRight : SoftRight logistic := fun _ hε =>
  ⟨1, soft_of_bounded (S := Ici 0) (fun z _ => logistic_slope z) hε⟩

lemma normal_softLeft : SoftLeft normal := fun _ hε => by
  obtain ⟨C, h⟩ := normal_soft hε
  exact ⟨C, fun z _ => by simpa [normal] using h z⟩

lemma normal_softRight : SoftRight normal := fun _ hε => by
  obtain ⟨C, h⟩ := normal_soft hε
  exact ⟨C, fun z _ => by simpa [normal] using h z⟩

/-- For every law `|h'|` grows at most like the exponential. -/
lemma Tame.log_le {L : Law} (T : Tame L) (z : ℝ) : log (1 + |L.h' z|) ≤ log (1 + |L.h' 0|) + |z| := by
  have h := T.near 0 z
  rw [sub_zero] at h
  have h1 : 1 + |L.h' z| ≤ (1 + |L.h' 0|) * exp |z| := by
    have : |L.h' z| ≤ |L.h' z - L.h' 0| + |L.h' 0| := by simpa using abs_add_le (L.h' z - L.h' 0) (L.h' 0)
    linarith
  calc _ ≤ log ((1 + |L.h' 0|) * exp |z|) := log_le_log (by positivity) h1
    _ = _ := by rw [log_mul (by positivity) (exp_pos _).ne', log_exp]

/-! ## A stretch of the line and the density at its ends -/

variable (L : Law)

/-- Moving a stretch back by `δ`, to where the density falls less fast than it does at `c`. -/
lemma fall_shift (c : ℝ) {δ : ℝ} (hδ : 0 ≤ δ) {q : EReal} (hq : ((c + δ : ℝ) : EReal) ≤ q) :
    L.chance (c + δ : ℝ) q ≤ exp (L.h' c * δ) * L.chance c q := by
  have real : ∀ q : ℝ, c + δ ≤ q → L.F q - L.F (c + δ) ≤ exp (L.h' c * δ) * (L.F (q - δ) - L.F c) := by
    intro q hq
    have d : ∀ t, HasDerivAt (fun t => exp (L.h' c * δ) * (L.F (t - δ) - L.F c) - (L.F t - L.F (c + δ)))
        (exp (L.h' c * δ) * L.φ (t - δ) - L.φ t) t := fun t => by
      have h1 : HasDerivAt (fun t => L.F (t - δ)) (L.φ (t - δ)) t := by
        exact ((L.hasDeriv_F (t - δ)).comp t ((hasDerivAt_id t).sub_const δ)).congr_deriv (mul_one _)
      exact ((h1.sub_const _).const_mul _).sub ((L.hasDeriv_F t).sub_const _)
    have m : MonotoneOn (fun t => exp (L.h' c * δ) * (L.F (t - δ) - L.F c) - (L.F t - L.F (c + δ))) (Ici (c + δ)) := by
      refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici _) (continuous_iff_continuousAt.mpr fun t => (d t).continuousAt).continuousOn
        (fun t _ => (d t).hasDerivWithinAt) fun t ht => ?_
      rw [interior_Ici] at ht
      have ht : c + δ < t := ht
      rw [Law.φ, Law.φ, ← exp_add, sub_nonneg, exp_le_exp]
      have h1 := L.h_le (t - δ) t
      have h2 := L.falls.antitone (show c ≤ t - δ by linarith)
      have := mul_le_mul_of_nonneg_right h2 hδ
      rw [show t - (t - δ) = δ by ring] at h1
      linarith
    have := m self_mem_Ici (mem_Ici.mpr hq) hq
    simp only [add_sub_cancel_right, sub_self, mul_zero] at this
    linarith
  have step : ∀ q : ℝ, c + δ ≤ q → L.F q - L.F (c + δ) ≤ exp (L.h' c * δ) * (L.F q - L.F c) := fun q hq => by
    refine (real q hq).trans (mul_le_mul_of_nonneg_left ?_ (exp_pos _).le)
    linarith [L.F_mono.monotone (show q - δ ≤ q by linarith)]
  induction q with
  | bot => exact absurd hq (by simp)
  | coe q =>
    simp only [Law.chance, Law.Fe_coe]
    exact step q (EReal.coe_le_coe_iff.mp hq)
  | top =>
    simp only [Law.chance, Law.Fe_top, Law.Fe_coe]
    refine le_of_tendsto_of_tendsto (L.top.sub_const _) ((L.top.sub_const _).const_mul _) ?_
    filter_upwards [eventually_ge_atTop (c + δ)] with q hq using step q hq

lemma chance_mono {a b l r : EReal} (h1 : l ≤ a) (h2 : b ≤ r) : L.chance a b ≤ L.chance l r := by
  have := L.Fe_mono.monotone h1
  have := L.Fe_mono.monotone h2
  unfold Law.chance; linarith

/-- Between two points the chance is the density at some point between, times the length. -/
lemma chance_mean {x y : ℝ} (h : x < y) : ∃ w ∈ Ioo x y, L.F y - L.F x = (y - x) * L.φ w := by
  obtain ⟨w, hw, e⟩ := exists_hasDerivAt_eq_slope L.F L.φ h L.continuous_F.continuousOn fun x _ => L.hasDeriv_F x
  refine ⟨w, hw, ?_⟩
  rw [e]; field_simp

/-! ## In the time of the data -/

/-- The slope of the log density at the time `y`: it falls at the rate `-rate` there. -/
noncomputable def rate (p : ℝ × ℝ) (y : ℝ) : ℝ := p.2 * L.h' (p.2 * y - p.1)

/-- The density at the time `y`. -/
noncomputable def de (p : ℝ × ℝ) (y : ℝ) : ℝ := p.2 * L.φ (p.2 * y - p.1)

/-- The chance of the stretch from `a` to `b`, ends that may be infinite. -/
noncomputable def ch (p : ℝ × ℝ) (a b : EReal) : ℝ := L.chance (place p.1 p.2 a) (place p.1 p.2 b)

lemma ch_coe (p : ℝ × ℝ) (a b : ℝ) : ch L p a b = L.F (p.2 * b - p.1) - L.F (p.2 * a - p.1) := rfl
lemma ch_bot (p : ℝ × ℝ) (b : ℝ) : ch L p ⊥ b = L.F (p.2 * b - p.1) := sub_zero _
lemma ch_top (p : ℝ × ℝ) (a : ℝ) : ch L p a ⊤ = 1 - L.F (p.2 * a - p.1) := rfl
lemma ch_all (p : ℝ × ℝ) : ch L p ⊥ ⊤ = 1 := sub_zero _

variable {L} {p : ℝ × ℝ} (hp : p ∈ half)
include hp

lemma de_pos (y : ℝ) : 0 < de L p y := mul_pos hp (L.φ_pos _)

lemma ch_pos {a b : EReal} (h : a < b) : 0 < ch L p a b := L.chance_pos (place_mono hp h)

lemma ch_mono {a b l r : EReal} (h1 : l ≤ a) (h2 : b ≤ r) : ch L p a b ≤ ch L p l r :=
  chance_mono L ((place_mono hp).monotone h1) ((place_mono hp).monotone h2)

lemma rate_anti : StrictAnti (rate L p) := fun x y h => by
  have h0 : 0 < p.2 := hp
  exact mul_lt_mul_of_pos_left (L.falls (by nlinarith)) h0

/-- The log of the density lies below its tangents. -/
lemma log_de_le (x y : ℝ) : log (de L p y) ≤ log (de L p x) + rate L p x * (y - x) := by
  have h0 : 0 < p.2 := hp
  have := L.h_le (p.2 * x - p.1) (p.2 * y - p.1)
  rw [show p.2 * y - p.1 - (p.2 * x - p.1) = p.2 * (y - x) by ring] at this
  unfold de rate
  rw [log_mul h0.ne' (L.φ_pos _).ne', log_mul h0.ne' (L.φ_pos _).ne', Law.φ, Law.φ, log_exp, log_exp]
  linarith

lemma de_le (x y : ℝ) : de L p y ≤ de L p x * exp (rate L p x * (y - x)) := by
  rw [← log_le_log_iff (de_pos hp y) (mul_pos (de_pos hp x) (exp_pos _)), log_mul (de_pos hp x).ne' (exp_pos _).ne', log_exp]
  exact log_de_le hp x y

lemma le_de (x y : ℝ) : de L p x * exp (rate L p y * (y - x)) ≤ de L p y := by
  have := de_le (L := L) hp y x
  calc _ ≤ de L p y * exp (rate L p y * (x - y)) * exp (rate L p y * (y - x)) := mul_le_mul_of_nonneg_right this (exp_pos _).le
    _ = de L p y := by rw [mul_assoc, ← exp_add]; ring_nf; simp

/-- **Lemma 1** of "Proofs for Fits to Truncated Data", part 1, for a member: a stretch that starts `x - c` after `c` has at most the share
`exp (rate c * (x - c))` of the stretch from `c` on. -/
lemma ch_shift {c x : ℝ} (hx : c ≤ x) {q : EReal} (hq : (x : EReal) ≤ q) :
    ch L p x q ≤ exp (rate L p c * (x - c)) * ch L p c q := by
  have h0 : 0 < p.2 := hp
  have := fall_shift L (p.2 * c - p.1) (δ := p.2 * (x - c)) (mul_nonneg h0.le (sub_nonneg.mpr hx)) (q := place p.1 p.2 q) (by
    rw [show p.2 * c - p.1 + p.2 * (x - c) = p.2 * x - p.1 by ring, ← place_coe]; exact (place_mono hp).monotone hq)
  rw [show p.2 * c - p.1 + p.2 * (x - c) = p.2 * x - p.1 by ring, show L.h' (p.2 * c - p.1) * (p.2 * (x - c)) = rate L p c * (x - c) by
    unfold rate; ring] at this
  exact this

/-- Between two times the chance is the density at some time between, times the length. -/
lemma ch_mean {x y : ℝ} (h : x < y) : ∃ w ∈ Ioo x y, ch L p x y = (y - x) * de L p w := by
  have h0 : 0 < p.2 := hp
  obtain ⟨w, hw, e⟩ := chance_mean L (show p.2 * x - p.1 < p.2 * y - p.1 by nlinarith)
  refine ⟨(w + p.1) / p.2, ⟨?_, ?_⟩, ?_⟩
  · rw [lt_div_iff₀ h0]; linarith [hw.1]
  · rw [div_lt_iff₀ h0]; linarith [hw.2]
  · simp only [ch, place_coe, Law.chance, Law.Fe_coe, de]
    rw [e, mul_div_cancel₀ _ h0.ne']; ring_nf

/-- **Lemma 1**, part 2: the density at `y` is small beside the chance of the stretch from `c` to `y`, where it falls from `c` on. -/
lemma de_fall {c y : ℝ} (h : c < y) (hc : rate L p c ≤ 0) :
    de L p y ≤ 2 / (y - c) * exp (rate L p c * ((y - c) / 2)) * ch L p c y := by
  have hy : 0 < y - c := sub_pos.mpr h
  obtain ⟨w, hw, e⟩ := ch_mean (L := L) hp (show c < c + (y - c) / 2 by linarith)
  have h1 : ch L p c (c + (y - c) / 2 : ℝ) ≤ ch L p c y := ch_mono hp le_rfl (EReal.coe_le_coe_iff.mpr (by linarith))
  have h2 := de_le (L := L) hp w y
  have h3 : rate L p w * (y - w) ≤ rate L p c * ((y - c) / 2) := by
    have a := (rate_anti (L := L) hp).antitone hw.1.le
    have b : (y - c) / 2 ≤ y - w := by linarith [hw.2]
    nlinarith
  have h4 := mul_le_mul_of_nonneg_left (exp_le_exp.mpr h3) (de_pos (L := L) hp w).le
  have e2 : de L p w = 2 / (y - c) * ch L p c (c + (y - c) / 2 : ℝ) := by rw [e]; field_simp; ring
  have h5 : de L p w ≤ 2 / (y - c) * ch L p c y := by rw [e2]; exact mul_le_mul_of_nonneg_left h1 (by positivity)
  calc de L p y ≤ de L p w * exp (rate L p c * ((y - c) / 2)) := h2.trans h4
    _ ≤ 2 / (y - c) * ch L p c y * exp (rate L p c * ((y - c) / 2)) := mul_le_mul_of_nonneg_right h5 (exp_pos _).le
    _ = _ := by ring

/-- **Lemma 2**, on a stretch after `y`: beside that the density at `y` is large only as far as it falls fast. -/
lemma de_after {y s : ℝ} (hs : 0 < s) : de L p y ≤ (1 + |rate L p (y + s)|) / s * exp s * ch L p y (y + s : ℝ) := by
  set R := |rate L p (y + s)| with hR
  have hR0 : 0 ≤ R := abs_nonneg _
  have ht : 0 < s / (1 + R) := by positivity
  have hts : s / (1 + R) ≤ s := div_le_self hs.le (by linarith)
  obtain ⟨w, hw, e⟩ := ch_mean (L := L) hp (show y < y + s / (1 + R) by linarith)
  have h1 : ch L p y (y + s / (1 + R) : ℝ) ≤ ch L p y (y + s : ℝ) := ch_mono hp le_rfl (EReal.coe_le_coe_iff.mpr (by linarith))
  have h2 := le_de (L := L) hp y w
  have h3 : -s ≤ rate L p w * (w - y) := by
    have a := (rate_anti (L := L) hp).antitone (show w ≤ y + s by linarith [hw.2])
    have b := neg_abs_le (rate L p (y + s))
    have c : 0 ≤ w - y := by linarith [hw.1]
    have d : w - y ≤ s / (1 + R) := by linarith [hw.2]
    have f : R * (s / (1 + R)) ≤ s := by rw [mul_div_assoc', div_le_iff₀ (by positivity)]; nlinarith
    nlinarith [mul_le_mul_of_nonneg_left d hR0]
  have h4 : de L p y * exp (-s) ≤ de L p w := (mul_le_mul_of_nonneg_left (exp_le_exp.mpr h3) (de_pos (L := L) hp y).le).trans h2
  have h5 : de L p y ≤ exp s * de L p w := by
    have := mul_le_mul_of_nonneg_left h4 (exp_pos s).le
    rw [mul_left_comm, ← exp_add] at this; simpa using this
  have h6 : de L p w ≤ (1 + R) / s * ch L p y (y + s : ℝ) := by
    have : de L p w = (1 + R) / s * ch L p y (y + s / (1 + R) : ℝ) := by rw [e]; field_simp; ring
    rw [this]; exact mul_le_mul_of_nonneg_left h1 (by positivity)
  calc de L p y ≤ exp s * de L p w := h5
    _ ≤ exp s * ((1 + R) / s * ch L p y (y + s : ℝ)) := mul_le_mul_of_nonneg_left h6 (exp_pos s).le
    _ = _ := by ring

omit hp in
/-- How far the slope can be from what it is at another time. -/
lemma Tame.rate_near (T : Tame L) (hp : 0 ≤ p.2) (x y : ℝ) :
    |rate L p y - rate L p x| ≤ (exp (p.2 * |y - x|) - 1) * (p.2 + |rate L p x|) := by
  have := T.near (p.2 * x - p.1) (p.2 * y - p.1)
  rw [show p.2 * y - p.1 - (p.2 * x - p.1) = p.2 * (y - x) by ring, abs_mul, abs_of_nonneg hp] at this
  unfold rate
  rw [← mul_sub, abs_mul, abs_mul, abs_of_nonneg hp]
  have := mul_le_mul_of_nonneg_left this hp
  linarith

/-! ## The mirror image -/

omit hp in
/-- The member of the mirror image. -/
def turned (p : ℝ × ℝ) : ℝ × ℝ := (-p.1, p.2)

omit hp in
@[simp] lemma turned_turned (p : ℝ × ℝ) : turned (turned p) = p := by simp [turned]

omit hp in
@[simp] lemma turned_half {p : ℝ × ℝ} : turned p ∈ half ↔ p ∈ half := Iff.rfl

omit hp in
lemma continuous_turned : Continuous turned := by unfold turned; fun_prop

omit hp in
lemma rate_turned (L : Law) (p : ℝ × ℝ) (y : ℝ) : rate L.mirror (turned p) (-y) = -rate L p y := by
  simp only [rate, turned, Law.mirror]; ring_nf

omit hp in
lemma de_turned (L : Law) (p : ℝ × ℝ) (y : ℝ) : de L.mirror (turned p) (-y) = de L p y := by
  simp only [de, turned, Law.mirror, Law.φ]; ring_nf

omit hp in
lemma Fe_mirror (L : Law) (e : EReal) : L.mirror.Fe (-e) = 1 - L.Fe e := by
  induction e with
  | bot => simp
  | top => simp
  | coe w => rw [← EReal.coe_neg, Law.Fe_coe, Law.Fe_coe]; simp [Law.mirror]

omit hp in
lemma place_turned (p : ℝ × ℝ) (e : EReal) : place (turned p).1 (turned p).2 (-e) = -place p.1 p.2 e := by
  induction e with
  | bot => rfl
  | top => rfl
  | coe y => rw [← EReal.coe_neg, place_coe, place_coe, ← EReal.coe_neg]; simp only [turned]; ring_nf

omit hp in
lemma ch_turned (L : Law) (p : ℝ × ℝ) (a b : EReal) : ch L.mirror (turned p) (-b) (-a) = ch L p a b := by
  simp only [ch, place_turned, Law.chance, Fe_mirror]; ring

omit hp in
lemma mirror_mirror (L : Law) : L.mirror.mirror = L := by
  obtain ⟨h, h', F, _, _, _, _, _⟩ := L
  simp [Law.mirror]

/-- Lemma 1, part 1, for a range that ends before the end of its window. -/
lemma ch_shift' {c x : ℝ} (hx : x ≤ c) {q : EReal} (hq : q ≤ (x : EReal)) :
    ch L p q x ≤ exp (-(rate L p c * (c - x))) * ch L p q c := by
  have := ch_shift (L := L.mirror) (p := turned p) hp (neg_le_neg hx) (q := -q) (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.mpr hq)
  rw [EReal.coe_neg, EReal.coe_neg, ch_turned, ch_turned, rate_turned] at this
  convert this using 3; ring

lemma de_fall' {c y : ℝ} (h : y < c) (hc : 0 ≤ rate L p c) :
    de L p y ≤ 2 / (c - y) * exp (-(rate L p c * ((c - y) / 2))) * ch L p y c := by
  have := de_fall (L := L.mirror) (p := turned p) hp (neg_lt_neg h) (by rw [rate_turned]; linarith)
  rw [EReal.coe_neg, EReal.coe_neg, ch_turned, rate_turned, de_turned] at this
  convert this using 4 <;> ring

/-- Lemma 2, on a stretch before `y`. -/
lemma de_before {y s : ℝ} (hs : 0 < s) : de L p y ≤ (1 + |rate L p (y - s)|) / s * exp s * ch L p (y - s : ℝ) y := by
  have := de_after (L := L.mirror) (p := turned p) hp (y := -y) hs
  rw [show -y + s = -(y - s) by ring, EReal.coe_neg, EReal.coe_neg, ch_turned, rate_turned, de_turned, abs_neg] at this
  exact this

end Surpyval.WindowedLaw

#print axioms Surpyval.WindowedLaw.normal_tame
#print axioms Surpyval.WindowedLaw.logistic_tame
#print axioms Surpyval.WindowedLaw.smallest_tame
#print axioms Surpyval.WindowedLaw.largest_tame
#print axioms Surpyval.WindowedLaw.ch_shift
#print axioms Surpyval.WindowedLaw.de_fall
#print axioms Surpyval.WindowedLaw.de_after
