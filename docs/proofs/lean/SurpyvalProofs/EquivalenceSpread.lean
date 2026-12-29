import SurpyvalProofs.EquivalenceModel
import SurpyvalProofs.EquivalenceGammaShape

/-!
# The highest density of failures whose log ages are spread over `Δ`

`docs/proofs/equivalence_ageing.rst`, Lemma 3: `-N log Δ`, but for a number that does not depend on the ages. For a Weibull, a LogNormal and a LogLogistic at every `Δ > 0`, and for a Gamma, by the page's `G` and `D`,
too. (The page says so of a Gamma for `Δ` up to 1, and for a larger one only that it is bounded above. It holds for all.)
-/

open Real Set Filter Topology

namespace Surpyval.EquivalenceSpread

open Surpyval.DirectSpacingsLaw Surpyval.EquivalenceModel Surpyval.EquivalenceGammaShape Surpyval.GammaDirectDigamma

variable {ι : Type*} [Fintype ι]

/-- `d` is the distance between the least and the largest of the `y`. -/
def Apart (y : ι → ℝ) (d : ℝ) : Prop := (∃ i j, y j - y i = d) ∧ ∀ i j, y j - y i ≤ d

/-- What the parameters put in: the sum of `log β + h(β y - a)` by weight, for `(a, β)`. -/
noncomputable def density (K : Law) (n y : ι → ℝ) (a b : ℝ) : ℝ := ∑ i, n i * (log b + K.h (b * y i - a))

/-- **Lemma 3** of equivalence_ageing.rst, for a Weibull, a LogNormal and a LogLogistic: the highest of `Σ n [log β + η(β y - a)]` is `-N log Δ` within a number `C` that is the same for all `y`. -/
theorem service_density_highest (K : Law) {n : ι → ℝ} (hn : ∀ i, 0 < n i) : ∃ C, ∀ (y : ι → ℝ) (d : ℝ), 0 < d → Apart y d →
    (∀ a b, 0 < b → density K n y a b ≤ -(∑ i, n i) * log d + C) ∧ ∃ a b, 0 < b ∧ -(∑ i, n i) * log d - C ≤ density K n y a b := by
  classical
  rcases isEmpty_or_nonempty ι with he | hne
  · exact ⟨0, fun y d hd h => by obtain ⟨i, _⟩ := h.1; exact (he.false i).elim⟩
  have hN : 0 < ∑ i, n i := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  obtain ⟨A, B, hA, hB, tail, -, -⟩ := tails K
  have lt : ∀ w, K.h w ≤ log A - B * |w| := fun w => by
    have h := log_le_log (K.phi_pos w) (tail w)
    rw [Law.phi, log_exp, log_mul (by linarith) (exp_pos _).ne', log_exp] at h; linarith
  have lA : 0 ≤ log A := log_nonneg hA
  obtain ⟨m, hm0, hm⟩ : ∃ m, 0 < m ∧ ∀ i, m ≤ n i := by
    obtain ⟨i, _, hi⟩ := Finset.exists_min_image Finset.univ n Finset.univ_nonempty
    exact ⟨n i, hn i, fun j => hi j (Finset.mem_univ j)⟩
  obtain ⟨w0, _, hw0⟩ := isCompact_Icc.exists_isMinOn (s := Icc (0 : ℝ) 1) ⟨0, by norm_num⟩ K.smooth.continuous.continuousOn
  set k := m * B / 2 with hk
  have k0 : 0 < k := by positivity
  set N := ∑ i, n i with hNdef
  set C1 := N * log A + N * (log (N / k) - 1)
  refine ⟨max C1 (-(N * K.h w0)), fun y d hd hy => ⟨fun a b hb => ?_, ?_⟩⟩
  · obtain ⟨⟨i, j, hij⟩, _⟩ := hy
    -- one of the two outer ones is at least `β d / 2` from 0
    obtain ⟨e, he⟩ : ∃ e, b * d / 2 ≤ |b * y e - a| := by
      by_contra hc
      push Not at hc
      have h1 := (abs_lt.1 (hc i)).1
      have h2 := (abs_lt.1 (hc j)).2
      have : b * d = b * y j - b * y i := by rw [← hij]; ring
      linarith
    have h1 : density K n y a b ≤ N * log b + N * log A - m * B * (b * d / 2) := by
      have each : ∀ i, n i * (log b + K.h (b * y i - a)) ≤ n i * (log b + log A) - (if i = e then m * B * (b * d / 2) else 0) := fun i => by
        have h2 := mul_le_mul_of_nonneg_left (lt (b * y i - a)) (hn i).le
        split_ifs with h
        · subst h
          have h3 : m * (B * (b * d / 2)) ≤ n i * (B * |b * y i - a|) := mul_le_mul (hm i) (mul_le_mul_of_nonneg_left he hB.le) (by positivity) (hn i).le
          linarith
        · have := mul_nonneg (hn i).le (mul_nonneg hB.le (abs_nonneg (b * y i - a))); linarith
      refine (Finset.sum_le_sum fun i _ => each i).trans (le_of_eq ?_)
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_ite_eq' Finset.univ e]; simp; ring
    -- the top over `β`
    have h2 : log (k * b * d / N) ≤ k * b * d / N - 1 := log_le_sub_one_of_pos (by positivity)
    have h3 := mul_le_mul_of_nonneg_left h2 hN.le
    have h4 : N * (k * b * d / N - 1) = k * b * d - N := by field_simp
    rw [log_div (by positivity) hN.ne', log_mul (by positivity) hd.ne', log_mul k0.ne' hb.ne'] at h3
    have h5 : log (N / k) = log N - log k := log_div hN.ne' k0.ne'
    have h6 : C1 = N * log A + N * (log N - log k - 1) := by rw [← h5]
    have h7 := le_max_left C1 (-(N * K.h w0))
    have h8 : m * B * (b * d / 2) = k * b * d := by rw [hk]; ring
    linarith
  · obtain ⟨⟨i0, j0, _⟩, hle⟩ := hy
    obtain ⟨i, _, hi⟩ := Finset.exists_min_image Finset.univ y Finset.univ_nonempty
    refine ⟨1 / d * y i, 1 / d, by positivity, ?_⟩
    have each : ∀ j, n j * (-log d + K.h w0) ≤ n j * (log (1 / d) + K.h (1 / d * y j - 1 / d * y i)) := fun j => by
      refine mul_le_mul_of_nonneg_left ?_ (hn j).le
      have hw : 1 / d * y j - 1 / d * y i ∈ Icc (0 : ℝ) 1 := by
        have h1 := hi j (Finset.mem_univ j)
        have h2 := hle i j
        have e : 1 / d * y j - 1 / d * y i = (y j - y i) / d := by ring
        rw [e]; exact ⟨div_nonneg (by linarith) hd.le, (div_le_one hd).2 h2⟩
      have h3 : K.h w0 ≤ K.h (1 / d * y j - 1 / d * y i) := hw0 hw
      have h4 : log (1 / d) = -log d := by rw [one_div, log_inv]
      rw [h4]; linarith
    have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => each j
    rw [← Finset.sum_mul] at h1
    have h2 := le_max_right C1 (-(N * K.h w0))
    unfold density
    linarith

/-! ## The Gamma -/

/-- `gap α = log α - ψ(α)` goes to 0 no slower than `1 / (2 α)`. -/
lemma gap_le {a : ℝ} (ha : 0 < a) : gap a ≤ 1 / (2 * a) + 1 / (12 * a ^ 2) := by
  set f : ℝ → ℝ := fun a => gap a - (1 / 2 * a⁻¹ + 1 / 12 * (a ^ 2)⁻¹) with hf
  have d : ∀ a ∈ Ioi (0 : ℝ), HasDerivAt f (-spread a / a ^ 2 - (1 / 2 * (-(a ^ 2)⁻¹) + 1 / 12 * (-(2 * a) / (a ^ 2) ^ 2))) a := fun a ha => by
    have ha : 0 < a := ha
    have h2 : HasDerivAt (fun a : ℝ => (a ^ 2)⁻¹) (-(2 * a) / (a ^ 2) ^ 2) a := by
      have h := (hasDerivAt_pow 2 a).inv (pow_pos ha 2).ne'
      simpa [Pi.inv_def] using h
    exact (hasDerivAt_gap ha).sub (((hasDerivAt_inv ha.ne').const_mul _).add (h2.const_mul _))
  have mono : MonotoneOn f (Ioi 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun a ha => (d a ha).continuousAt.continuousWithinAt) (fun a ha => ?_) fun a ha => ?_ <;> rw [interior_Ioi] at ha
    · exact (d a ha).differentiableAt.differentiableWithinAt
    · rw [(d a ha).deriv]
      have ha : 0 < a := ha
      have h := spread_le_half_add ha
      have e : -spread a / a ^ 2 - (1 / 2 * (-(a ^ 2)⁻¹) + 1 / 12 * (-(2 * a) / (a ^ 2) ^ 2)) = (1 / 2 + 1 / (6 * a) - spread a) / a ^ 2 := by field_simp; ring
      rw [e]; exact div_nonneg (by linarith) (by positivity)
  have lim : Tendsto f atTop (𝓝 0) := by
    have h1 : Tendsto (fun a : ℝ => a⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero
    have h2 : Tendsto (fun a : ℝ => (a ^ 2)⁻¹) atTop (𝓝 0) := (tendsto_pow_atTop (by norm_num : (2 : ℕ) ≠ 0)).inv_tendsto_atTop
    have h3 : Tendsto gap atTop (𝓝 0) := squeeze_zero' (by filter_upwards [eventually_gt_atTop 0] with a ha using by have := (gap_bounds ha).1; have := inv_pos.2 ha; linarith)
      (by filter_upwards [eventually_gt_atTop 0] with a ha using (gap_bounds ha).2.le) h1
    simpa using h3.sub ((h1.const_mul (1 / 2)).add (h2.const_mul (1 / 12)))
  have h : f a ≤ 0 := ge_of_tendsto lim (by filter_upwards [eventually_ge_atTop a] with b hb using mono ha (mem_Ioi.2 (ha.trans_le hb)) hb)
  have e1 : 1 / (2 * a) + 1 / (12 * a ^ 2) = 1 / 2 * a⁻¹ + 1 / 12 * (a ^ 2)⁻¹ := by field_simp
  rw [e1]; simp only [hf] at h; linarith

/-- `rise α ≤ rise 1 + 1/12 + ½ log α` from the shape 1 on. -/
lemma rise_le {a : ℝ} (ha : 1 ≤ a) : rise a ≤ rise 1 + 1 / 12 + 1 / 2 * log a := by
  set f : ℝ → ℝ := fun a => rise a - (1 / 2 * log a + 1 / 12 * (-a⁻¹)) with hf
  have d : ∀ a ∈ Ioi (0 : ℝ), HasDerivAt f (gap a - (1 / 2 * a⁻¹ + 1 / 12 * (a ^ 2)⁻¹)) a := fun a ha => by
    have ha : 0 < a := ha
    have h := (hasDerivAt_rise ha).sub (((hasDerivAt_log ha.ne').const_mul (1 / 2)).add ((hasDerivAt_inv ha.ne').neg.const_mul (1 / 12)))
    refine h.congr_deriv ?_; ring
  have anti : AntitoneOn f (Ioi 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun a ha => (d a ha).continuousAt.continuousWithinAt) (fun a ha => ?_) fun a ha => ?_ <;> rw [interior_Ioi] at ha
    · exact (d a ha).differentiableAt.differentiableWithinAt
    · rw [(d a ha).deriv]
      have ha : 0 < a := ha
      have e1 : 1 / (2 * a) + 1 / (12 * a ^ 2) = 1 / 2 * a⁻¹ + 1 / 12 * (a ^ 2)⁻¹ := by field_simp
      have := gap_le ha; rw [e1] at this; linarith
  have h := anti (mem_Ioi.2 one_pos) (mem_Ioi.2 (by linarith)) ha
  simp only [hf, log_one, inv_one] at h
  have : 0 < a⁻¹ := inv_pos.2 (by linarith)
  linarith

/-- `G(d) = -½ log d` within a number, for `d` up to 1. -/
lemma topOf_bounds : ∃ C, ∀ d, 0 < d → (topOf d ≤ C + max 0 (-(1 / 2 * log d))) ∧ (d ≤ 1 → -(1 / 2 * log d) - C ≤ topOf d) := by
  refine ⟨|rise 1| + 2, fun d hd => ⟨?_, fun hd1 => ?_⟩⟩
  · obtain ⟨a, ha, h⟩ := topOf_eq hd
    rw [h]
    have h1 := le_abs_self (rise 1)
    have had := mul_pos ha hd
    rcases le_total a 1 with h2 | h2
    · have h3 := rise_bounds.2 a ha h2
      have h4 := log_nonpos ha.le h2
      have := le_max_left 0 (-(1 / 2 * log d)); linarith
    · have h3 := rise_le h2
      have h4 := log_le_sub_one_of_pos had
      rw [log_mul ha.ne' hd.ne'] at h4
      have := le_max_right 0 (-(1 / 2 * log d)); linarith
  · have h1 := le_topOf hd (one_div_pos.2 hd)
    have h2 := (rise_bounds.1 (1 / d) ((one_le_div hd).2 hd1)).1
    have h5 : log (1 / d) = -log d := by rw [one_div, log_inv]
    rw [h5] at h2
    have h3 := neg_abs_le (rise 1)
    have h4 : 1 / d * d = 1 := by field_simp
    rw [h4] at h1; linarith

/-- `D`: the log of the mean of the ages `e^y` less the mean of the logs. -/
noncomputable def farOf (n y : ι → ℝ) : ℝ := log ((∑ i, n i * exp (y i)) / ∑ i, n i) - (∑ i, n i * y i) / ∑ i, n i

/-- `D` is between two multiples of `Δ²` for `Δ` up to 1, and above a number for a larger one. -/
lemma farOf_bounds [Nonempty ι] {n : ι → ℝ} (hn : ∀ i, 0 < n i) : ∃ c, 0 < c ∧ ∀ (y : ι → ℝ) (d : ℝ), 0 < d → Apart y d →
    c * min 1 d ^ 2 ≤ farOf n y ∧ (d ≤ 1 → farOf n y ≤ d ^ 2) := by
  have hN : 0 < ∑ i, n i := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  obtain ⟨m, hm0, hm⟩ : ∃ m, 0 < m ∧ ∀ i, m ≤ n i := by
    obtain ⟨i, _, hi⟩ := Finset.exists_min_image Finset.univ n Finset.univ_nonempty
    exact ⟨n i, hn i, fun j => hi j (Finset.mem_univ j)⟩
  set N := ∑ i, n i with hNdef
  have hmN : m ≤ N := (hm (Classical.arbitrary ι)).trans (Finset.single_le_sum (fun i _ => (hn i).le) (Finset.mem_univ _))
  refine ⟨m / N / 64, by positivity, fun y d hd hy => ?_⟩
  set yb := (∑ i, n i * y i) / N with hyb
  have zero : ∑ i, n i * (y i - yb) = 0 := by
    simp only [mul_sub]; rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hyb]; field_simp; ring
  have e : farOf n y = log ((∑ i, n i * exp (y i - yb)) / N) := by
    have h1 : (∑ i, n i * exp (y i)) / N = exp yb * ((∑ i, n i * exp (y i - yb)) / N) := by
      rw [← mul_div_assoc, Finset.mul_sum]; congr 1
      exact Finset.sum_congr rfl fun i _ => by rw [exp_sub]; field_simp
    have h2 : 0 < (∑ i, n i * exp (y i - yb)) / N := div_pos (Finset.sum_pos (fun i _ => mul_pos (hn i) (exp_pos _)) Finset.univ_nonempty) hN
    rw [farOf, h1, log_mul (exp_pos _).ne' h2.ne', log_exp]; ring
  obtain ⟨⟨i, j, hij⟩, hle⟩ := hy
  have near : ∀ i, |y i - yb| ≤ d := fun i => by
    have h1 : N * (y i - yb) = ∑ j, n j * (y i - y j) := by
      simp only [mul_sub]; rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hyb]; field_simp; ring
    have h2 : |∑ j, n j * (y i - y j)| ≤ N * d := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum fun j _ => ?_
      rw [abs_mul, abs_of_pos (hn j)]
      exact mul_le_mul_of_nonneg_left (abs_le.2 ⟨by linarith [hle i j], hle j i⟩) (hn j).le
    rw [← h1, abs_mul, abs_of_pos hN] at h2
    exact le_of_mul_le_mul_left h2 hN
  rw [e]
  constructor
  · -- one of the two is at least `d / 2` from the mean
    obtain ⟨k, hk⟩ : ∃ k, d / 2 ≤ |y k - yb| := by
      by_contra hc
      push Not at hc
      have h1 := (abs_lt.1 (hc i)).1
      have h2 := (abs_lt.1 (hc j)).2
      linarith
    set r := min 1 d with hr
    have r0 : 0 < r := lt_min one_pos hd
    have r1 : r ≤ 1 := min_le_left _ _
    -- `e^u ≥ 1 + u + r²/16` there, `e^u ≥ 1 + u` elsewhere
    have low : 1 + (y k - yb) + r ^ 2 / 16 ≤ exp (y k - yb) := by
      set u := y k - yb
      have hu : r / 2 ≤ |u| := (div_le_div_of_nonneg_right (min_le_right 1 d) (by norm_num)).trans hk
      have h1 : 1 + u / 2 ≤ exp (u / 2) := by linarith [add_one_le_exp (u / 2)]
      have h2 : exp u = exp (u / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
      rcases le_total 0 (1 + u / 2) with h3 | h3
      · have h4 := pow_le_pow_left₀ h3 h1 2
        rw [h2]
        have h5 : (r / 2) ^ 2 ≤ u ^ 2 := by rw [← sq_abs u]; exact pow_le_pow_left₀ (by positivity) hu 2
        nlinarith
      · have : r ^ 2 ≤ 1 := by nlinarith
        linarith [exp_pos u]
    have h1 : N + m * (r ^ 2 / 16) ≤ ∑ i, n i * exp (y i - yb) := by
      classical
      have each : ∀ i, n i * (1 + (y i - yb)) + (if i = k then m * (r ^ 2 / 16) else 0) ≤ n i * exp (y i - yb) := fun i => by
        split_ifs with h
        · subst h
          have := mul_le_mul_of_nonneg_left low (hn i).le
          have := mul_le_mul_of_nonneg_right (hm i) (by positivity : 0 ≤ r ^ 2 / 16)
          linarith
        · have := mul_le_mul_of_nonneg_left (add_one_le_exp (y i - yb)) (hn i).le; linarith
      refine le_trans (le_of_eq ?_) (Finset.sum_le_sum fun i _ => each i)
      rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ k]
      simp only [mul_add, mul_one]; rw [Finset.sum_add_distrib, zero]; simp [hNdef]
    set q := m / N * (r ^ 2 / 16) with hq
    have q0 : 0 < q := by positivity
    have q1 : q ≤ 1 := by
      have : m / N ≤ 1 := (div_le_one hN).2 hmN
      have : r ^ 2 ≤ 1 := by nlinarith
      calc q ≤ 1 * (1 / 16) := mul_le_mul ‹_› (by linarith) (by positivity) (by norm_num)
        _ ≤ _ := by norm_num
    have h2 : 1 + q ≤ (∑ i, n i * exp (y i - yb)) / N := by
      rw [le_div_iff₀ hN, hq]; calc _ = N + m * (r ^ 2 / 16) := by field_simp
        _ ≤ _ := h1
    have h3 : q / 2 ≤ log (1 + q) := by
      have h4 := one_sub_inv_le_log_of_pos (by linarith : 0 < 1 + q)
      have h5 : q / 2 ≤ 1 - (1 + q)⁻¹ := by
        have : 1 - (1 + q)⁻¹ = q / (1 + q) := by field_simp; ring
        rw [this]; exact div_le_div_of_nonneg_left q0.le (by linarith) (by linarith)
      linarith
    have h4 := log_le_log (by linarith) h2
    have h5 : 0 ≤ m / N * r ^ 2 := by positivity
    calc m / N / 64 * r ^ 2 ≤ q / 2 := by rw [hq]; linarith
      _ ≤ _ := h3.trans h4
  · intro hd1
    have up : ∀ i, n i * exp (y i - yb) ≤ n i * (1 + (y i - yb) + d ^ 2) := fun i => by
      refine mul_le_mul_of_nonneg_left ?_ (hn i).le
      have h1 := abs_exp_sub_one_sub_id_le ((near i).trans hd1)
      have h2 := le_abs_self (exp (y i - yb) - 1 - (y i - yb))
      have h3 : (y i - yb) ^ 2 ≤ d ^ 2 := by rw [← sq_abs (y i - yb)]; exact pow_le_pow_left₀ (abs_nonneg _) (near i) 2
      linarith
    have h1 : ∑ i, n i * exp (y i - yb) ≤ N * (1 + d ^ 2) := by
      refine (Finset.sum_le_sum fun i _ => up i).trans (le_of_eq ?_)
      simp only [mul_add, mul_one]; rw [Finset.sum_add_distrib, Finset.sum_add_distrib, zero, ← Finset.sum_mul]; ring
    have p : 0 < (∑ i, n i * exp (y i - yb)) / N := div_pos (Finset.sum_pos (fun i _ => mul_pos (hn i) (exp_pos _)) Finset.univ_nonempty) hN
    have h2 := log_le_sub_one_of_pos p
    have h3 : (∑ i, n i * exp (y i - yb)) / N ≤ 1 + d ^ 2 := by rw [div_le_iff₀ hN]; linarith
    linarith

/-- For a larger spread `D` is between two multiples of `Δ`. -/
lemma farOf_large [Nonempty ι] {n : ι → ℝ} (hn : ∀ i, 0 < n i) : ∃ c, 0 < c ∧ ∀ (y : ι → ℝ) (d : ℝ), 1 ≤ d → Apart y d → c * d ≤ farOf n y ∧ farOf n y ≤ d := by
  have hN : 0 < ∑ i, n i := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  obtain ⟨c, hc, far⟩ := farOf_bounds hn
  set N := ∑ i, n i with hNdef
  refine ⟨c, hc, fun y d hd1 hy => ?_⟩
  have hd : 0 < d := by linarith
  constructor
  · -- the same ages with their logs divided by `d`
    have h1 := (far (fun i => 1 / d * y i) 1 one_pos ⟨by
      obtain ⟨i, j, hij⟩ := hy.1
      exact ⟨i, j, by rw [← mul_sub, hij]; field_simp⟩, fun i j => by
        rw [← mul_sub, one_div, inv_mul_le_iff₀ hd]; linarith [hy.2 i j]⟩).1
    have h2 : farOf n (fun i => 1 / d * y i) ≤ 1 / d * farOf n y := by
      have w1 : ∑ i, n i / N = 1 := by rw [← Finset.sum_div, div_self hN.ne']
      have h3 := rpow_arith_mean_le_arith_mean_rpow Finset.univ (fun i => n i / N) (fun i => exp (1 / d * y i)) (fun i _ => (div_pos (hn i) hN).le) w1 (fun i _ => (exp_pos _).le) hd1
      have e1 : ∀ i, exp (1 / d * y i) ^ d = exp (y i) := fun i => by rw [← exp_mul]; congr 1; field_simp
      have e2 : ∀ z : ι → ℝ, ∑ i, n i / N * z i = (∑ i, n i * z i) / N := fun z => by rw [Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
      simp only [e1] at h3
      rw [e2, e2] at h3
      have p1 : 0 < (∑ i, n i * exp (1 / d * y i)) / N := div_pos (Finset.sum_pos (fun i _ => mul_pos (hn i) (exp_pos _)) Finset.univ_nonempty) hN
      have h4 := log_le_log (rpow_pos_of_pos p1 d) h3
      rw [log_rpow p1] at h4
      have e3 : ∑ i, n i * (1 / d * y i) = 1 / d * ∑ i, n i * y i := by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
      rw [farOf, farOf, e3, mul_sub, ← hNdef, mul_div_assoc]
      have h5 : log ((∑ i, n i * exp (1 / d * y i)) / N) ≤ 1 / d * log ((∑ i, n i * exp (y i)) / N) := by
        have h6 := mul_le_mul_of_nonneg_left h4 (one_div_pos.2 hd).le
        rwa [← mul_assoc, one_div_mul_cancel hd.ne', one_mul] at h6
      linarith
    rw [min_eq_left le_rfl, one_pow, mul_one] at h1
    have h6 := mul_le_mul_of_nonneg_left (h1.trans h2) hd.le
    calc c * d = d * c := mul_comm _ _
      _ ≤ d * (1 / d * farOf n y) := h6
      _ = farOf n y := by field_simp
  · obtain ⟨j, _, hj⟩ := Finset.exists_max_image Finset.univ y Finset.univ_nonempty
    have h1 : (∑ i, n i * exp (y i)) / N ≤ exp (y j) := by
      rw [div_le_iff₀ hN, hNdef, Finset.mul_sum]
      exact Finset.sum_le_sum fun i _ => by rw [mul_comm (exp (y j))]; exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (hj i (Finset.mem_univ i))) (hn i).le
    have p1 : 0 < (∑ i, n i * exp (y i)) / N := div_pos (Finset.sum_pos (fun i _ => mul_pos (hn i) (exp_pos _)) Finset.univ_nonempty) hN
    have h2 := log_le_log p1 h1
    rw [log_exp] at h2
    have h3 : y j - d ≤ (∑ i, n i * y i) / N := by
      rw [le_div_iff₀ hN, hNdef, Finset.mul_sum]
      exact Finset.sum_le_sum fun i _ => by rw [mul_comm]; exact mul_le_mul_of_nonneg_left (by linarith [hy.2 i j]) (hn i).le
    rw [farOf]; linarith

/-- `G(d) ≤ -log d` and a number, for `d` from 1 up. -/
lemma topOf_far : ∃ C, 0 ≤ C ∧ ∀ d, 0 < d → topOf d ≤ -log d + C ∧ (1 ≤ d → -log d - C ≤ topOf d) := by
  -- next to the shape 0: `Γ(α) = Γ(α + 1) / α`
  obtain ⟨g, hg, hgle⟩ : ∃ g, 0 < g ∧ ∀ a ∈ Icc (0 : ℝ) 1, g ≤ Gamma (a + 1) := by
    have hc : ContinuousOn (fun a : ℝ => Gamma (a + 1)) (Icc 0 1) := fun a ha =>
      ((differentiableAt_Gamma fun m => by have : (0 : ℝ) ≤ m := m.cast_nonneg
                                           linarith [ha.1]).continuousAt.comp (by fun_prop)).continuousWithinAt
    obtain ⟨a, ha, h⟩ := isCompact_Icc.exists_isMinOn ⟨0, by norm_num⟩ hc
    exact ⟨_, Gamma_pos_of_pos (by linarith [ha.1]), fun b hb => h hb⟩
  have lg := neg_abs_le (log g)
  have l1 := neg_abs_le (rise 1)
  have l2 := le_abs_self (rise 1)
  refine ⟨|log g| + |rise 1| + 2, by positivity, fun d hd => ⟨?_, fun hd1 => ?_⟩⟩
  · obtain ⟨a, ha, h⟩ := topOf_eq hd
    rw [h]
    have had := mul_pos ha hd
    have h4 := log_le_sub_one_of_pos had
    rw [log_mul ha.ne' hd.ne'] at h4
    rcases le_total a 1 with h2 | h2
    · have h5 : log (Gamma (a + 1)) = log a + log (Gamma a) := logGamma_add_one ha
      have h6 := log_le_log hg (hgle a ⟨ha.le, h2⟩)
      have h7 : a * log a ≤ 0 := mul_nonpos_of_nonneg_of_nonpos ha.le (log_nonpos ha.le h2)
      have := abs_nonneg (rise 1)
      have h8 : rise a = a * log a - a - log (Gamma a) := rfl
      rw [h8]; linarith
    · have h5 := rise_le h2
      have := log_nonneg h2
      have := abs_nonneg (log g); linarith
  · have h1 := le_topOf hd (one_div_pos.2 hd)
    have h2 := (less_log (c := 1) (x := 1 / d) (y := 1) (one_div_pos.2 hd) ((div_le_one hd).2 hd1)).2 fun a ha => by rw [one_mul]; exact (gap_bounds ha).2.le
    have h5 : log (1 / d) = -log d := by rw [one_div, log_inv]
    have h4 : 1 / d * d = 1 := by field_simp
    rw [h5, log_one] at h2
    rw [h4] at h1
    have := abs_nonneg (log g); linarith

/-- **Lemma 3** of equivalence_ageing.rst, for a Gamma: the highest at the log ages `y` is `N G(D)`, which is `-N log Δ` within a number that is the same for all `y`. -/
theorem service_density_highest_gamma [Nonempty ι] {n : ι → ℝ} (hn : ∀ i, 0 < n i) : ∃ C, ∀ (y : ι → ℝ) (d : ℝ), 0 < d → Apart y d →
    0 < farOf n y ∧ |(∑ i, n i) * topOf (farOf n y) - -(∑ i, n i) * log d| ≤ C := by
  have hN : 0 < ∑ i, n i := Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty
  obtain ⟨c, hc, near⟩ := farOf_bounds hn
  obtain ⟨c', hc', far⟩ := farOf_large hn
  obtain ⟨C, top⟩ := topOf_bounds
  obtain ⟨C', C0, top'⟩ := topOf_far
  set N := ∑ i, n i
  refine ⟨N * (|C| + |log c| + C' + |log c'|), fun y d hd hy => ?_⟩
  obtain ⟨h1, h2⟩ := near y d hd hy
  have r0 : 0 < min 1 d := lt_min one_pos hd
  have f0 : 0 < farOf n y := (by positivity : 0 < c * min 1 d ^ 2).trans_le h1
  have lc := neg_abs_le (log c)
  have lc' := neg_abs_le (log c')
  have lC := le_abs_self C
  have l0 := abs_nonneg (log c)
  have l0' := abs_nonneg (log c')
  have l0C := abs_nonneg C
  refine ⟨f0, ?_⟩
  suffices h : |topOf (farOf n y) + log d| ≤ |C| + |log c| + C' + |log c'| by
    have e : N * topOf (farOf n y) - -N * log d = N * (topOf (farOf n y) + log d) := by ring
    rw [e, abs_mul, abs_of_pos hN]; exact mul_le_mul_of_nonneg_left h hN.le
  rw [abs_le]
  rcases le_total d 1 with hd1 | hd1
  · rw [min_eq_right hd1] at h1
    have h4 := h2 hd1
    have h5 := (top _ f0).2 (h4.trans (by nlinarith))
    have h6 := log_le_log f0 h4
    have h7 := log_le_log (by positivity) h1
    rw [log_mul hc.ne' (by positivity), log_pow] at h7; push_cast at h7
    rw [log_pow] at h6; push_cast at h6
    have h8 := (top _ f0).1
    have h9 : log d ≤ 0 := log_nonpos hd.le hd1
    have : max 0 (-(1 / 2 * log (farOf n y))) ≤ |log c| - log d := max_le (by linarith) (by linarith)
    exact ⟨by linarith, by linarith⟩
  · obtain ⟨h3, h4⟩ := far y d hd1 hy
    have h5 := log_le_log (by positivity) h3
    rw [log_mul hc'.ne' hd.ne'] at h5
    have h6 := (top' _ f0).1
    have h7 := log_nonneg hd1
    refine ⟨?_, by linarith⟩
    rcases le_total (farOf n y) 1 with h8 | h8
    · have h9 := (top _ f0).2 h8
      have := log_nonpos f0.le h8; linarith
    · have h9 := (top' _ f0).2 h8
      have := log_le_log f0 h4; linarith

end Surpyval.EquivalenceSpread

#print axioms Surpyval.EquivalenceSpread.service_density_highest
#print axioms Surpyval.EquivalenceSpread.service_density_highest_gamma
