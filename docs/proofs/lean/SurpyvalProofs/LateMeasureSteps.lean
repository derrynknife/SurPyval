import SurpyvalProofs.LateMeasure
import SurpyvalProofs.LateLastSteps
import SurpyvalProofs.LateSearch

/-!
# The looks, the steps and the search, for any time under watch

Theorems 2 to 5 and "Good proposals" of `docs/proofs/weibull_direct_late.rst` for any time under watch `μ`, in the setting of `LateMeasure.lean`. There are two kinds.

* `Tail`: some units were watched from the start, that is from minus infinity on, and nothing was watched after `M`. The shapes are those above 0, `k = R + 6 / b`.
* `Inside`: all of the time under watch is between `al` and `M`. Any number can be a shape, `k = R`.

`R = M - al`. `look_tail`, `look_within`: one look says how far off the root is, and what the likelihood can be above that of the place. `steps_tail`, `steps_within`: Newton's and Halley's last steps. `search_tail`, `search_within`: the search between two ends.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.LateMeasure

/-- Below `al` the time under watch is even, `c0` units; above `M` nothing was watched. -/
structure Tail (μ : Measure ℝ) (c0 : ENNReal) (al M : ℝ) : Prop where
  pos : c0 ≠ 0
  fin : c0 ≠ ⊤
  le : al ≤ M
  even : μ.restrict (Set.Iio al) = c0 • volume.restrict (Set.Iio al)
  above : μ (Set.Ioi M) = 0
  mid : μ (Set.Icc al M) ≠ ⊤

/-- All of it is between `al` and `M`. -/
structure Inside (μ : Measure ℝ) (al M : ℝ) : Prop where
  fin : IsFiniteMeasure μ
  low : ∀ᵐ x ∂μ, al ≤ x
  high : ∀ᵐ x ∂μ, x ≤ M
  var : ∀ c, ¬(fun x : ℝ => x) =ᵐ[μ] fun _ => c

variable {μ : Measure ℝ} {c0 : ENNReal} {al M : ℝ}

lemma Tail.watched (h : Tail μ c0 al M) : Watched μ (Set.Ioi 0) where
  isOpen := isOpen_Ioi
  conv := convex_Ioi 0
  int _ hb := tail_all h.fin h.even h.above h.mid hb
  ne := tail_ne_zero h.pos h.even
  var := tail_not_const h.pos h.even

lemma Inside.watched (h : Inside μ al M) : Watched μ Set.univ where
  isOpen := isOpen_univ
  conv := convex_univ
  int b _ := by have := h.fin; exact bounded_all aemeasurable_id h.low h.high b
  ne := measure_ne_zero h.var
  var := h.var

/-- For the shapes above 0 only. -/
lemma Inside.watched_pos (h : Inside μ al M) : Watched μ (Set.Ioi 0) where
  isOpen := isOpen_Ioi
  conv := convex_Ioi 0
  int b _ := h.watched.int b (mem_univ b)
  ne := h.watched.ne
  var := h.var

/-- `q` with units watched from the start. -/
noncomputable def qTail (μ : Measure ℝ) (al M g b : ℝ) : ℝ := lookSize (off μ g) (tiltVar μ fun x => x) (fun b => M - al + 6 / b) b

/-- `q` with none. -/
noncomputable def qInside (μ : Measure ℝ) (al M g b : ℝ) : ℝ := lookSize (off μ g) (tiltVar μ fun x => x) (fun _ => M - al) b

/-- Newton's place. -/
noncomputable def newtonAt (μ : Measure ℝ) (g b : ℝ) : ℝ := b - off μ g b / tiltVar μ (fun x => x) b

/-- Halley's place in the log of the shape. -/
noncomputable def factorAt (μ : Measure ℝ) (g b : ℝ) : ℝ :=
  b * exp (LateHalley.halleyLog (b * off μ g b) (b ^ 2 * tiltVar μ (fun x => x) b) (b ^ 3 * tiltThird μ (fun x => x) b))

/-- Halley's place in the shape itself. -/
noncomputable def stepAt (μ : Measure ℝ) (g b : ℝ) : ℝ := LateLast.halleyPlace (off μ g) (tiltVar μ fun x => x) (tiltThird μ fun x => x) b

section Tails

variable (h : Tail μ c0 al M) (g : ℝ)

include h

lemma Tail.bend : SlowBend (off μ g) (tiltVar μ fun x => x) (tiltThird μ fun x => x) (fun b => M - al + 6 / b) (Set.Ioi 0) :=
  slowBend_tail h.pos h.fin h.le h.even h.above h.mid g

/-- **One look, units watched from the start.** -/
theorem look_tail {r : ℝ} (hr : 0 < r) {b : ℝ} (hb : 0 < b) (hq : qTail μ al M g b ≤ 1 / 2) :
    ∃ c, 0 < c ∧ off μ g c = 0 ∧ |c - b| ≤ -log (1 - qTail μ al M g b) / (M - al + 6 / b) ∧ ∀ b' m', 0 < b' → 0 < m' →
      score μ r g b' m' ≤ score μ r g b (r / whole μ b) + r * |off μ g b| * (-log (1 - qTail μ al M g b) / (M - al + 6 / b)) := by
  obtain ⟨c, hc, h0, hd⟩ := (h.bend g).look hb hq
  refine ⟨c, hc, h0, hd, fun b' m' hb' hm' => (score_lost_root h.watched hr g hb hc h0 hb' hm').trans ?_⟩
  have := mul_le_mul_of_nonneg_left hd (mul_nonneg hr.le (abs_nonneg (off μ g b)))
  unfold qTail; linarith

/-- **The last steps, units watched from the start.** -/
theorem steps_tail (hR : al < M) {T : ℕ → ℝ} (h0 : 0 < T 0) (hq : qTail μ al M g (T 0) ≤ 1 / 4)
    (hT : ∀ i, T (i + 1) = newtonAt μ g (T i) ∨ |T i * off μ g (T i)| ≤ 1 / 2 ∧ T (i + 1) = factorAt μ g (T i)) :
    ∃ r, 0 < r ∧ off μ g r = 0 ∧ Tendsto T atTop (𝓝 r) ∧ ∀ n, 0 < T n ∧ qTail μ al M g (T n) ≤ 0.94 ^ n / 4 ∧ qTail μ al M g (T (12 + n)) ≤ 0.6 ^ n / 8 ∧
      |r - T n| ≤ -log (1 - qTail μ al M g (T n)) / (M - al + 6 / T n) := by
  have sb := h.bend g
  have good : ∀ i, LateLast.Good (off μ g) (tiltVar μ fun x => x) (fun b => M - al + 6 / b) (Set.Ioi 0) T i := fun i hi hqi => by
    have hi : 0 < T i := hi
    rcases hT i with e | ⟨hx, e⟩
    · rw [e]; exact LateLast.newton_last_step sb hi hqi
    · rw [e]
      have third := third_tail h.pos h.fin h.le h.even h.above h.mid hi
      have a1 : |tiltThird μ (fun x => x) (T i)| ≤ (M - al + 6 / T i - 3 / T i) * tiltVar μ (fun x => x) (T i) := by
        rwa [show M - al + 6 / T i - 3 / T i = M - al + 3 / T i by ring]
      have a2 : 6 ≤ T i * (M - al + 6 / T i) := by
        have : T i * (M - al + 6 / T i) = T i * (M - al) + 6 := by field_simp
        rw [this]; nlinarith
      obtain ⟨k1, k2⟩ := LateLast.halley_log_step sb hi hi a1 a2 hqi hx
      exact ⟨k1, k2, fun near => LateLast.halley_log_step_near sb hi hi a1 a2 near hx⟩
  have low : ∃ K, 0 < K ∧ ∀ x ∈ Set.Ioi (0:ℝ), K ≤ M - al + 6 / x := ⟨M - al, sub_pos.mpr hR, fun x hx => by
    have : 0 < 6 / x := div_pos (by norm_num) hx
    linarith⟩
  have one : ∀ r ∈ Set.Ioi (0:ℝ), ∀ r' ∈ Set.Ioi (0:ℝ), off μ g r = 0 → off μ g r' = 0 → r = r' := fun r hr r' hr' e e' => (off_mono h.watched g).injOn hr hr' (e.trans e'.symm)
  obtain ⟨r, hr0, hr, all, lim⟩ := LateLast.last_steps sb h0 hq good low one
  exact ⟨r, hr0, hr, lim, fun n => ⟨(all n).1, (all n).2.1, LateLast.last_steps_fast sb h0 hq good low one n, (all n).2.2⟩⟩

/-- **The search, units watched from the start.** The root `r` is between `l` and `c`; places are on the log scale, and any may be proposed. -/
theorem search_tail {r : ℝ} (hr0 : 0 < r) (hr : off μ g r = 0) {l c x0 : ℝ} (hl0 : 0 < l) (hl : l ≤ r) (hc : r ≤ c)
    (hx0 : x0 ∈ Set.Icc (log l) (log c)) (s : ℝ → ℝ) (J : ℕ) (P : ℕ → ℝ) (m : ℕ) (hm : ((M - al) * c + 6) * (log c - log l) / 0.214 ≤ 2 ^ m) :
    qTail μ al M g (exp (hunt (fun x => off μ g (exp x)) s J P (log l) (log c) x0 (2 * m + 1 + J)).x) ≤ 1 / 4 := by
  have sb := h.bend g
  have haM := h.le
  have mono := off_mono h.watched g
  have side : ∀ x, (off μ g (exp x) ≤ 0 → x ≤ log r) ∧ (0 < off μ g (exp x) → log r ≤ x) := fun x => by
    constructor
    · intro hx
      rw [le_log_iff_exp_le hr0]
      by_contra hcon
      have k : off μ g r < off μ g (exp x) := mono hr0 (exp_pos x) (not_le.mp hcon)
      rw [hr] at k; exact absurd hx (not_le.mpr k)
    · intro hx
      rw [log_le_iff_le_exp hr0]
      by_contra hcon
      have k : off μ g (exp x) < off μ g r := mono (exp_pos x) hr0 (not_le.mp hcon)
      rw [hr] at k; exact absurd hx (not_lt.mpr k.le)
  have hl' := log_le_log hl0 hl
  have hc' := log_le_log hr0 hc
  have w := hunt_width (s := s) (J := J) side P hl' hc' hx0 m
  have ins := hunt_inside (s := s) (J := J) side P hl' hc' hx0 (2 * m + 1 + J)
  have hol := hunt_holds (s := s) (J := J) side P hl' hc' hx0 (2 * m + 1 + J)
  set x := (hunt (fun x => off μ g (exp x)) s J P (log l) (log c) x0 (2 * m + 1 + J)).x
  have hc0 : 0 < c := hr0.trans_le hc
  have hR : 0 ≤ M - al := by linarith
  have hK : 0 < (M - al) * c + 6 := by positivity
  have hbc : exp x ≤ c := by rw [← exp_log hc0]; exact exp_le_exp.mpr (hol.2.2.2.trans ins.2)
  have hbp := exp_pos x
  -- the distance on the log scale
  have w1 : ((M - al) * c + 6) * |x - log r| ≤ 0.214 := by
    have p : (0:ℝ) < 2 ^ m := by positivity
    rw [le_div_iff₀ p] at w
    have k1 := mul_le_mul_of_nonneg_left w hK.le
    rw [div_le_iff₀ (by norm_num)] at hm
    have : ((M - al) * c + 6) * |x - log r| * 2 ^ m ≤ 0.214 * 2 ^ m := by linarith
    exact le_of_mul_le_mul_right this p
  set d := |x - log r| with hd0
  have d0 : 0 ≤ d := abs_nonneg _
  have d1 : d ≤ 0.036 := by
    have : 6 * d ≤ ((M - al) * c + 6) * d := mul_le_mul_of_nonneg_right (by linarith [mul_nonneg hR hc0.le]) d0
    linarith
  -- and on the plain one
  have near : |r - exp x| ≤ exp x * (exp d - 1) := by
    have e1 : r = exp x * exp (log r - x) := by rw [← exp_add, add_sub_cancel, exp_log hr0]
    have e2 : exp (log r - x) ≤ exp d := exp_le_exp.mpr (by rw [hd0, abs_sub_comm]; exact le_abs_self _)
    have e3 : exp (-d) ≤ exp (log r - x) := exp_le_exp.mpr (by rw [hd0, abs_sub_comm]; exact neg_abs_le _)
    have e4 : 2 ≤ exp d + exp (-d) := by linarith [add_one_le_exp d, add_one_le_exp (-d)]
    have e5 : |exp (log r - x) - 1| ≤ exp d - 1 := by rw [abs_le]; constructor <;> linarith
    calc |r - exp x| = exp x * |exp (log r - x) - 1| := by rw [← abs_of_pos hbp, ← abs_mul, abs_of_pos hbp, mul_sub, mul_one, ← e1]
      _ ≤ _ := mul_le_mul_of_nonneg_left e5 hbp.le
  refine sb.near_root (b := exp x) (r := r) hbp hr (le_trans ?_ log_five_fourths.le)
  have E : exp d - 1 ≤ 1.0367 * d := by
    have c1 := convexOn_exp.2 (mem_univ (0:ℝ)) (mem_univ (0.036 : ℝ)) (show 0 ≤ 1 - d / 0.036 by rw [sub_nonneg, div_le_one (by norm_num)]; exact d1)
      (show 0 ≤ d / 0.036 by positivity) (by ring)
    simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one] at c1
    rw [show d / 0.036 * 0.036 = d by field_simp] at c1
    have h5 : exp (0.036 : ℝ) ≤ 1.03667 := by dyadic_interval [prec := 60]
    have h6 : d / 0.036 * exp 0.036 ≤ d / 0.036 * 1.03667 := mul_le_mul_of_nonneg_left h5 (by positivity)
    have h7 : d / 0.036 * 1.03667 - d / 0.036 = d * (0.03667 / 0.036) := by field_simp; ring
    have h8 : d * (0.03667 / 0.036) ≤ d * 1.0367 := by
      refine mul_le_mul_of_nonneg_left (by norm_num) d0
    linarith
  calc (M - al + 6 / exp x) * |r - exp x| ≤ (M - al + 6 / exp x) * (exp x * (exp d - 1)) := mul_le_mul_of_nonneg_left near (by positivity)
    _ = ((M - al) * exp x + 6) * (exp d - 1) := by field_simp
    _ ≤ ((M - al) * c + 6) * (1.0367 * d) := mul_le_mul (by linarith [mul_le_mul_of_nonneg_left hbc hR]) E (by linarith [add_one_le_exp d]) hK.le
    _ ≤ 0.2231 := by linarith


end Tails

section Insides

variable (h : Inside μ al M) (g : ℝ)

include h

lemma Inside.bend : SlowBend (off μ g) (tiltVar μ fun x => x) (tiltThird μ fun x => x) (fun _ => M - al) Set.univ := by
  have := h.fin; exact slowBend_bounded aemeasurable_id h.low h.high h.var g

lemma Inside.mono : StrictMono (off μ g) := strictMonoOn_univ.mp (off_mono h.watched g)

/-- **One look, all of the time under watch between two ends**: the root can be any number. The bound on the likelihood holds for all shapes, and so among those above 0. -/
theorem look_within {r : ℝ} (hr : 0 < r) {b : ℝ} (hq : qInside μ al M g b ≤ 1 / 2) :
    ∃ c, off μ g c = 0 ∧ |c - b| ≤ -log (1 - qInside μ al M g b) / (M - al) ∧ ∀ b' m', 0 < m' →
      score μ r g b' m' ≤ score μ r g b (r / whole μ b) + r * |off μ g b| * (-log (1 - qInside μ al M g b) / (M - al)) := by
  obtain ⟨c, hc, h0, hd⟩ := (h.bend g).look (mem_univ b) hq
  refine ⟨c, h0, hd, fun b' m' hm' => (score_lost_root h.watched hr g (mem_univ b) hc h0 (mem_univ b') hm').trans ?_⟩
  have := mul_le_mul_of_nonneg_left hd (mul_nonneg hr.le (abs_nonneg (off μ g b)))
  unfold qInside; linarith

/-- **The last steps, all of the time under watch between two ends.** -/
theorem steps_within {T : ℕ → ℝ} (hq : qInside μ al M g (T 0) ≤ 1 / 4) (hT : ∀ i, T (i + 1) = newtonAt μ g (T i) ∨ T (i + 1) = stepAt μ g (T i)) :
    ∃ r, off μ g r = 0 ∧ Tendsto T atTop (𝓝 r) ∧ ∀ n, qInside μ al M g (T n) ≤ 0.94 ^ n / 4 ∧ qInside μ al M g (T (12 + n)) ≤ 0.6 ^ n / 8 ∧
      |r - T n| ≤ -log (1 - qInside μ al M g (T n)) / (M - al) := by
  have sb := h.bend g
  have good : ∀ i, LateLast.Good (off μ g) (tiltVar μ fun x => x) (fun _ => M - al) Set.univ T i := fun i hi hqi => by
    rcases hT i with e | e
    · rw [e]; exact LateLast.newton_last_step sb hi hqi
    · rw [e]
      obtain ⟨-, k1, k2⟩ := LateLast.halley_step sb hi (fun _ _ => rfl) hqi
      have n0 : 0 ≤ lookSize (off μ g) (tiltVar μ fun x => x) (fun _ => M - al) (T i) :=
        div_nonneg (mul_nonneg (sb.kpos _ hi).le (abs_nonneg _)) (sb.pos _ hi).le
      exact ⟨k1, k2.trans (by nlinarith), fun _ => k2.trans (by nlinarith)⟩
  have low : ∃ K, 0 < K ∧ ∀ x ∈ (Set.univ : Set ℝ), K ≤ M - al := ⟨M - al, sb.kpos 0 (mem_univ 0), fun x _ => le_rfl⟩
  have one : ∀ r ∈ (Set.univ : Set ℝ), ∀ r' ∈ (Set.univ : Set ℝ), off μ g r = 0 → off μ g r' = 0 → r = r' := fun r _ r' _ e e' => (h.mono g).injective (e.trans e'.symm)
  obtain ⟨r, -, hr, all, lim⟩ := LateLast.last_steps sb (mem_univ _) hq good low one
  exact ⟨r, hr, lim, fun n => ⟨(all n).2.1, LateLast.last_steps_fast sb (mem_univ _) hq good low one n, (all n).2.2⟩⟩

/-- **The search, all of the time under watch between two ends.** -/
theorem search_within {r : ℝ} (hr : off μ g r = 0) {l c x0 : ℝ} (hl : l ≤ r) (hc : r ≤ c) (hx0 : x0 ∈ Set.Icc l c) (s : ℝ → ℝ) (J : ℕ)
    (P : ℕ → ℝ) (m : ℕ) (hm : 4.5 * (M - al) * (c - l) ≤ 2 ^ m) : qInside μ al M g (hunt (off μ g) s J P l c x0 (2 * m + 1 + J)).x ≤ 1 / 4 := by
  have sb := h.bend g
  have mono := h.mono g
  have side : ∀ x, (off μ g x ≤ 0 → x ≤ r) ∧ (0 < off μ g x → r ≤ x) := fun x => by
    rw [← hr]; exact ⟨fun hx => mono.le_iff_le.mp hx, fun hx => (mono.lt_iff_lt.mp hx).le⟩
  have w := hunt_width (s := s) (J := J) side P hl hc hx0 m
  refine sb.near_root (mem_univ _) hr (le_trans ?_ log_five_fourths.le)
  have hR := sb.kpos 0 (mem_univ 0)
  have hR : 0 < M - al := hR
  change (M - al) * |r - _| ≤ 0.2231
  rw [abs_sub_comm]
  have p : (0:ℝ) < 2 ^ m := by positivity
  have k1 := mul_le_mul_of_nonneg_left w hR.le
  have k2 : (M - al) * ((c - l) / 2 ^ m) ≤ 1 / 4.5 := by
    rw [← mul_div_assoc, div_le_iff₀ p]; linarith
  exact (k1.trans k2).trans (by norm_num)

end Insides

end Surpyval.LateMeasure

#print axioms Surpyval.LateMeasure.look_tail
#print axioms Surpyval.LateMeasure.steps_tail
#print axioms Surpyval.LateMeasure.search_tail
#print axioms Surpyval.LateMeasure.look_within
#print axioms Surpyval.LateMeasure.steps_within
#print axioms Surpyval.LateMeasure.search_within
