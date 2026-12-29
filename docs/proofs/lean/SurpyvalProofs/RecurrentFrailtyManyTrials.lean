import SurpyvalProofs.RecurrentFrailtyManyPeaks
import SurpyvalProofs.RecurrentFrailtyPooled
import SurpyvalProofs.RecurrentFrailtyTwoPeaks

/-!
# Pooled probabilities: no limit to the peaks

Theorem 26 of `recurrent_frailty.rst` for `pooled_rate` for probabilities. With `R T` trials in the place of the
exposure `T`, the likelihood in `m = R μ` and `t = θ / μ` tends to that of the counts with a gamma frailty, evenly
over bounded ranges; so the peaks of the counts stay.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions hiding Data
open Surpyval.RecurrentFrailtyPooled Surpyval.RecurrentFrailtyManyLimit Surpyval.RecurrentFrailtyMany
open Surpyval.RecurrentFrailtyManyPeaks Surpyval.RecurrentFrailtyTwoPeaks

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyManyTrials

lemma log_sub_ge {v : ℝ} (h0 : 0 ≤ v) (h1 : v ≤ 1 / 2) : -v - 2 * v ^ 2 ≤ log (1 - v) := by
  have hpos : 0 < 1 - v := by linarith
  refine le_trans ?_ (one_sub_inv_le_log_of_pos hpos)
  rw [show 1 - (1 - v)⁻¹ = -v / (1 - v) by field_simp; ring, le_div_iff₀ hpos]
  have h3 : 0 ≤ v ^ 2 * (1 - 2 * v) := mul_nonneg (sq_nonneg _) (by linarith)
  linarith

/-- One source: `R T` trials with `x` events at the mean `m / R` and the spread `m t / R` are, but for `x log R`,
nearly `x` events at the exposure `T` with the rate `m` and a gamma frailty of variance `t`. -/
lemma source_near {T x : ℕ} {m₂ t₂ : ℝ} : ∃ C, 0 ≤ C ∧ ∀ R : ℕ, 2 * m₂ ≤ R → x ≤ R * T → 0 < R → ∀ m t : ℝ, 0 < m → m ≤ m₂ →
    0 < t → t ≤ t₂ → |source x (R * T) (m / R) (m * t / R) + x * log R - adds gammaLaw T x (log m) t| ≤ C / R := by
  refine ⟨2 * T * |m₂| ^ 2 + T * |m₂| ^ 2 * |t₂| + x * |m₂| + 2 * (x * (x * |m₂| * |t₂|)), by positivity,
    fun R hR hx hR0 m t hm hm2 ht ht2 => ?_⟩
  have hR' : (0 : ℝ) < R := by exact_mod_cast hR0
  have hmm : m ≤ |m₂| := hm2.trans (le_abs_self _)
  have htt : t ≤ |t₂| := ht2.trans (le_abs_self _)
  obtain ⟨n, hn⟩ : ∃ n, n = R * T - x := ⟨_, rfl⟩
  have hnx : n + x = R * T := by omega
  have hnR : (n : ℝ) + x = R * T := by exact_mod_cast hnx
  have hnle : (n : ℝ) ≤ R * T := by have : (0 : ℝ) ≤ x := Nat.cast_nonneg x; linarith
  obtain ⟨w, hw⟩ : ∃ w, w = m * t / R := ⟨_, rfl⟩
  have hw0 : 0 < w := by rw [hw]; positivity
  set y : ℕ → ℝ := fun k => 1 + k * w with hy
  have hy1 : ∀ k, 1 ≤ y k := fun k => by simp only [hy]; have : 0 ≤ (k : ℝ) * w := by positivity
                                         linarith
  have hy0 : ∀ k, 0 < y k := fun k => one_pos.trans_le (hy1 k)
  obtain ⟨z, hz⟩ : ∃ z, z = m / R := ⟨_, rfl⟩
  have hz0 : 0 < z := by rw [hz]; positivity
  have hz2 : z ≤ 1 / 2 := by rw [hz, div_le_div_iff₀ hR' (by norm_num)]; linarith
  have hwz : w = t * z := by rw [hw, hz]; ring
  -- the exposure's end
  set Y := 1 + t * (T * m) with hYd
  have hY : Y = y n + x * w := by
    have : (T : ℝ) * m = (n + x) * z := by rw [hnR, hz]; field_simp
    simp only [hYd, hy]; rw [this, hwz]; ring
  -- the likelihood of the counts
  have hcounts : adds gammaLaw T x (log m) t = x * log m + ∑ k ∈ Finset.range x, log (1 + (k : ℝ) * t) - (x + 1 / t) * log Y := by
    unfold adds
    rw [exp_log hm, RecurrentFrailtyUnbounded.recurrent_gamma_adds ht x (by positivity)]; ring
  -- that of the trials
  have hsrc : source x (R * T) z w + x * log R = x * log m + ∑ k ∈ Finset.range x, log (1 + (k : ℝ) * t) +
      ∑ k ∈ Finset.range n, (log (1 - z + k * w) - log (y k)) - ∑ k ∈ Finset.range x, log (y (n + k)) := by
    have e1 : ∑ k ∈ Finset.range x, log (z + k * w) = x * log z + ∑ k ∈ Finset.range x, log (1 + (k : ℝ) * t) := by
      have : ∀ k : ℕ, log (z + k * w) = log z + log (1 + (k : ℝ) * t) := fun k => by
        rw [← log_mul hz0.ne' (by positivity), hwz]; ring_nf
      simp only [this, Finset.sum_add_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    have e2 : ∑ k ∈ Finset.range (R * T), log (1 + (k : ℝ) * w) =
        ∑ k ∈ Finset.range n, log (y k) + ∑ k ∈ Finset.range x, log (y (n + k)) := by
      rw [← hnx, Finset.sum_range_add]
    have e3 : log z = log m - log R := by rw [hz, log_div hm.ne' hR'.ne']
    unfold source
    rw [e1, e2, ← hn, e3, Finset.sum_sub_distrib]; ring
  -- each row of trials without an event
  have row : ∀ k : ℕ, |(log (1 - z + k * w) - log (y k)) + 1 / t * (log (y (k + 1)) - log (y k))| ≤ 2 * z ^ 2 + z * w := fun k => by
    have hyk := hy0 k
    have hzy : z / y k ≤ z := div_le_self hz0.le (hy1 k)
    have hzy0 : 0 < z / y k := by positivity
    have e1 : 1 - z + k * w = y k * (1 - z / y k) := by simp only [hy]; field_simp; ring
    have hpos : 0 < 1 - z / y k := by linarith
    have e2 : y (k + 1) = y k * (1 + w / y k) := by simp only [hy]; push_cast; field_simp; ring
    have hwy : 0 < w / y k := by positivity
    rw [e1, e2, log_mul hyk.ne' hpos.ne', log_mul hyk.ne' (by positivity), add_sub_cancel_left, add_sub_cancel_left]
    have a1 : log (1 - z / y k) ≤ -(z / y k) := by have := log_le_sub_one_of_pos hpos; linarith
    have a2 : -(z / y k) - 2 * (z / y k) ^ 2 ≤ log (1 - z / y k) := log_sub_ge hzy0.le (by linarith)
    have a3 : log (1 + w / y k) ≤ w / y k := by have := log_le_sub_one_of_pos (show 0 < 1 + w / y k by positivity); linarith
    have a4 := log_ge (w / y k) hwy.le
    have b1 : 1 / t * (w / y k) = z / y k := by rw [hwz]; field_simp
    have b2 : 1 / t * ((w / y k) ^ 2 / 2) = z / y k * (w / y k) / 2 := by rw [hwz]; field_simp
    have ht' : 0 ≤ 1 / t := by positivity
    have a5 := mul_le_mul_of_nonneg_left a3 ht'
    have a6 := mul_le_mul_of_nonneg_left a4 ht'
    rw [mul_sub, b1, b2] at a6
    rw [b1] at a5
    have hwy' : w / y k ≤ w := div_le_self hw0.le (hy1 k)
    have c1 : (z / y k) ^ 2 ≤ z ^ 2 := by gcongr
    have c2 : z / y k * (w / y k) ≤ z * w := by gcongr
    have c3 : 0 ≤ z * w := by positivity
    have c4 : 0 ≤ z ^ 2 := by positivity
    exact abs_le.2 ⟨by linarith, by linarith⟩
  -- the ends
  have hYle : ∀ k, k ≤ x → log (y (n + k)) ≤ log Y ∧ log Y - log (y (n + k)) ≤ x * w := fun k hk => by
    have hk' : (k : ℝ) ≤ x := by exact_mod_cast hk
    have h1 : y (n + k) ≤ Y := by rw [hY]; simp only [hy]; push_cast; nlinarith
    have hY0 : 0 < Y := (hy0 _).trans_le h1
    refine ⟨log_le_log (hy0 _) h1, ?_⟩
    rw [← log_div hY0.ne' (hy0 _).ne']
    refine (log_le_sub_one_of_pos (div_pos hY0 (hy0 _))).trans ?_
    rw [show Y / y (n + k) - 1 = (Y - y (n + k)) / y (n + k) by have := (hy0 (n + k)).ne'; field_simp]
    have h2 : Y - y (n + k) ≤ x * w := by
      rw [hY]; simp only [hy]; push_cast
      have : 0 ≤ (k : ℝ) * w := by positivity
      linarith
    exact (div_le_self (sub_nonneg.2 h1) (hy1 _)).trans h2
  have tele : ∑ k ∈ Finset.range n, (log (y (k + 1)) - log (y k)) = log (y n) := by
    rw [Finset.sum_range_sub fun k => log (y k)]; simp [hy]
  have s1 := (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k (_ : k ∈ Finset.range n) => row k)
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, tele, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at s1
  have s2 : |∑ k ∈ Finset.range x, (log Y - log (y (n + k)))| ≤ x * (x * w) := by
    have h1 : ∀ k ∈ Finset.range x, |log Y - log (y (n + k))| ≤ x * w := fun k hk => by
      have := hYle k (Finset.mem_range.1 hk).le
      rw [abs_of_nonneg (by linarith)]; exact this.2
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum h1).trans (le_of_eq ?_))
    simp
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range, nsmul_eq_mul] at s2
  have s3 := hYle 0 (Nat.zero_le x)
  rw [add_zero] at s3
  have s4 : 1 / t * (log Y - log (y n)) ≤ x * z := by
    have := mul_le_mul_of_nonneg_left s3.2 (show 0 ≤ 1 / t by positivity)
    refine this.trans (le_of_eq ?_)
    rw [hwz]; field_simp
  have s5 : 0 ≤ 1 / t * (log Y - log (y n)) := mul_nonneg (by positivity) (by linarith [s3.1])
  have hww : m * t / R = w := hw.symm
  rw [hww, ← hz, hsrc, hcounts]
  -- all together
  have e : x * log m + ∑ k ∈ Finset.range x, log (1 + (k : ℝ) * t) + ∑ k ∈ Finset.range n, (log (1 - z + k * w) - log (y k)) -
      ∑ k ∈ Finset.range x, log (y (n + k)) - (x * log m + ∑ k ∈ Finset.range x, log (1 + (k : ℝ) * t) - (x + 1 / t) * log Y) =
      (∑ k ∈ Finset.range n, (log (1 - z + k * w) - log (y k)) + 1 / t * log (y n)) +
        (x * log Y - ∑ k ∈ Finset.range x, log (y (n + k))) + 1 / t * (log Y - log (y n)) := by ring
  rw [e]
  have h1 := abs_le.1 s1
  have h2 := abs_le.1 s2
  have hxw : 0 ≤ (x : ℝ) * (x * w) := by positivity
  have hnn : 0 ≤ (n : ℝ) * (2 * z ^ 2 + z * w) := by positivity
  have hxz : 0 ≤ (x : ℝ) * z := by positivity
  have b1 : (n : ℝ) * (2 * z ^ 2 + z * w) ≤ (2 * T * |m₂| ^ 2 + T * |m₂| ^ 2 * |t₂|) / R := by
    calc _ ≤ (R * T : ℝ) * (2 * z ^ 2 + z * w) := by gcongr
      _ = (2 * T * m ^ 2 + T * m ^ 2 * t) / R := by rw [hwz, hz]; field_simp
      _ ≤ _ := by gcongr
  have b2 : (x : ℝ) * z ≤ x * |m₂| / R := by rw [hz, mul_div_assoc]; gcongr
  have b3 : (x : ℝ) * (x * w) ≤ x * (x * |m₂| * |t₂|) / R := by
    calc _ = x * (x * m * t) / R := by rw [hw]; ring
      _ ≤ _ := by gcongr
  have b4 : (2 * T * |m₂| ^ 2 + T * |m₂| ^ 2 * |t₂| + x * |m₂| + 2 * (x * (x * |m₂| * |t₂|))) / R =
      (2 * T * |m₂| ^ 2 + T * |m₂| ^ 2 * |t₂|) / R + x * |m₂| / R + 2 * (x * (x * |m₂| * |t₂|) / R) := by ring
  rw [b4]
  exact abs_le.2 ⟨by linarith [h1.1, h2.1], by linarith [h1.2, h2.2]⟩

/-- The likelihood of the trials, in `m` and `t`. -/
noncomputable def turned {γ : Type*} [Fintype γ] (D T : γ → ℕ) (R : ℕ) (m t : ℝ) : ℝ :=
  lik D (fun g => R * T g) (m / R) (m * t / R)

/-- Where the parameters of the trials are allowed. -/
def allowed (r : ℝ) : Set (ℝ × ℝ) := {p | 0 < p.1 ∧ p.1 < r ∧ 0 ≤ p.2}

lemma logs_continuousOn {f : ℝ × ℝ → ℝ} (hf : Continuous f) {S : Set (ℝ × ℝ)} (h : ∀ p ∈ S, 0 < f p ∧ 0 ≤ p.2) (n : ℕ) :
    ContinuousOn (fun p : ℝ × ℝ => ∑ k ∈ Finset.range n, log (f p + (k : ℝ) * p.2)) S := by
  refine continuousOn_finsetSum _ fun k _ => ContinuousOn.log ?_ fun p hp => ?_
  · exact (hf.add (continuous_const.mul continuous_snd)).continuousOn
  · exact (add_pos_of_pos_of_nonneg (h p hp).1 (mul_nonneg (Nat.cast_nonneg _) (h p hp).2)).ne'

lemma source_continuousOn (x N : ℕ) : ContinuousOn (fun p : ℝ × ℝ => source x N p.1 p.2) (allowed 1) := by
  have h1 := logs_continuousOn (S := allowed 1) continuous_fst (fun p hp => ⟨hp.1, hp.2.2⟩) x
  have h2 := logs_continuousOn (S := allowed 1) (f := fun p => 1 - p.1) (by fun_prop)
    (fun p hp => ⟨sub_pos.2 hp.2.1, hp.2.2⟩) (N - x)
  have h3 := logs_continuousOn (S := allowed 1) (f := fun _ => 1) continuous_const (fun p hp => ⟨one_pos, hp.2.2⟩) N
  exact (h1.add h2).sub h3

lemma turned_continuousOn {γ : Type*} [Fintype γ] (D T : γ → ℕ) {R : ℕ} (hR : 0 < R) :
    ContinuousOn (fun p : ℝ × ℝ => turned D T R p.1 p.2) (allowed R) := by
  have hR' : (0 : ℝ) < R := by exact_mod_cast hR
  have c1 : ContinuousOn (fun p : ℝ × ℝ => (p.1 / R, p.1 * p.2 / R)) (allowed R) :=
    ((continuous_fst.div_const _).prodMk ((continuous_fst.mul continuous_snd).div_const _)).continuousOn
  have m1 : MapsTo (fun p : ℝ × ℝ => (p.1 / R, p.1 * p.2 / R)) (allowed R) (allowed 1) := fun p hp =>
    ⟨div_pos hp.1 hR', (div_lt_one hR').2 hp.2.1, div_nonneg (mul_nonneg hp.1.le hp.2.2) hR'.le⟩
  unfold turned lik
  refine continuousOn_finsetSum _ fun g _ => ?_
  obtain ⟨N, hN⟩ : ∃ N, N = R * T g := ⟨_, rfl⟩
  simp only [← hN]
  have h2 := ContinuousOn.comp (g := fun q : ℝ × ℝ => source (D g) N q.1 q.2)
    (f := fun p : ℝ × ℝ => (p.1 / R, p.1 * p.2 / R)) (source_continuousOn (D g) N) c1 m1
  exact h2

/-- One peak of the counts stays. -/
lemma one_stays {γ : Type*} [Fintype γ] [Nonempty γ] {T D : γ → ℕ} (hT : ∀ g, 0 < T g) (hD : ∀ g, 0 < D g) {α β c : ℝ}
    (h0 : 0 < α) (h1 : α < c) (h2 : c < β) (hα : ∀ l, counts gammaLaw T D l α < counts gammaLaw T D 0 c)
    (hβ : ∀ l, counts gammaLaw T D l β < counts gammaLaw T D 0 c) :
    ∀ᶠ R : ℕ in atTop, ∃ m t : ℝ, 0 < m ∧ m < R ∧ α < t ∧ t < β ∧
      ∀ᶠ p : ℝ × ℝ in 𝓝 (m, t), turned D T R p.1 p.2 ≤ turned D T R m t := by
  have hk := three_kinds gammaLaw (by simp)
  obtain ⟨H, hH, hfar⟩ := counts_far (D := D) hk hT hD β (counts gammaLaw T D 0 c - 1)
  have hcont := counts_continuousOn (D := D) hk hT
  -- a gap between the edge of the box and the place inside
  have gap : ∀ s, 0 ≤ s → (∀ l, counts gammaLaw T D l s < counts gammaLaw T D 0 c) → ∃ δ, 0 < δ ∧
      ∀ l ∈ Icc (-H) H, counts gammaLaw T D l s ≤ counts gammaLaw T D 0 c - δ := fun s hs hlt => by
    have hc1 : ContinuousOn (fun l => counts gammaLaw T D l s) (Icc (-H) H) :=
      hcont.comp (f := fun l : ℝ => (l, s)) (by fun_prop) fun l _ => ⟨trivial, hs⟩
    obtain ⟨l₀, -, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨0, by linarith, hH.le⟩ hc1
    exact ⟨counts gammaLaw T D 0 c - counts gammaLaw T D l₀ s, sub_pos.2 (hlt l₀), fun l hl => by
      have := isMaxOn_iff.1 hmax l hl; linarith⟩
  obtain ⟨δ₁, hδ₁, hg1⟩ := gap α h0.le hα
  obtain ⟨δ₂, hδ₂, hg2⟩ := gap β (by linarith) hβ
  set δ := min 1 (min δ₁ δ₂) with hδ
  have hδ0 : 0 < δ := by positivity
  have hδ1 : δ ≤ 1 := min_le_left _ _
  have hδ2 : δ ≤ δ₁ := (min_le_right _ _).trans (min_le_left _ _)
  have hδ3 : δ ≤ δ₂ := (min_le_right _ _).trans (min_le_right _ _)
  choose C hC hnear using fun g => source_near (T := T g) (x := D g) (m₂ := exp H) (t₂ := β)
  set B := ∑ g, C g with hB
  have ev1 : ∀ᶠ R : ℕ in atTop, B / R < δ / 2 :=
    (tendsto_natCast_atTop_atTop.const_div_atTop B).eventually (gt_mem_nhds (by positivity))
  have ev2 : ∀ᶠ R : ℕ in atTop, 2 * exp H ≤ (R : ℝ) := tendsto_natCast_atTop_atTop.eventually_ge_atTop _
  filter_upwards [ev1, ev2, eventually_ge_atTop (∑ g, D g), eventually_gt_atTop 0] with R r1 r2 r3 r4
  have hR' : (0 : ℝ) < R := by exact_mod_cast r4
  -- the two likelihoods are near each other
  set κ := ∑ g, (D g : ℝ) * log R with hκ
  have near : ∀ m t, 0 < m → m ≤ exp H → 0 < t → t ≤ β →
      |turned D T R m t + κ - counts gammaLaw T D (log m) t| < δ / 2 := fun m t hm hm2 ht ht2 => by
    have e : turned D T R m t + κ - counts gammaLaw T D (log m) t =
        ∑ g, (source (D g) (R * T g) (m / R) (m * t / R) + D g * log R - adds gammaLaw (T g) (D g) (log m) t) := by
      unfold turned lik counts
      rw [Finset.sum_sub_distrib, Finset.sum_add_distrib]
    rw [e]
    refine ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun g _ => hnear g R r2 ?_ r4 m t hm hm2 ht ht2)).trans_lt
      (by rw [← Finset.sum_div]; exact r1)
    calc D g ≤ ∑ g, D g := Finset.single_le_sum (fun g _ => Nat.zero_le (D g)) (Finset.mem_univ g)
      _ ≤ R := r3
      _ ≤ R * T g := Nat.le_mul_of_pos_right R (hT g)
  set box : Set (ℝ × ℝ) := Icc (exp (-H)) (exp H) ×ˢ Icc α β with hbox
  have hin : (1, c) ∈ box := ⟨⟨exp_le_one_iff.2 (by linarith), one_le_exp hH.le⟩, h1.le, h2.le⟩
  have hsub : box ⊆ allowed R := fun p hp =>
    ⟨(exp_pos _).trans_le hp.1.1, by have := hp.1.2; have := exp_pos H; linarith, h0.le.trans hp.2.1⟩
  obtain ⟨p, hp, hmax⟩ := (isCompact_Icc.prod isCompact_Icc : IsCompact box).exists_isMaxOn ⟨_, hin⟩
    ((turned_continuousOn D T r4).mono hsub)
  obtain ⟨m, t⟩ := p
  have hm : 0 < m := (exp_pos _).trans_le hp.1.1
  have ht : 0 < t := h0.trans_le hp.2.1
  have top : counts gammaLaw T D 0 c - δ < counts gammaLaw T D (log m) t := by
    have a1 := (abs_lt.1 (near 1 c one_pos (one_le_exp hH.le) (h0.trans h1) h2.le)).1
    have a2 := (abs_lt.1 (near m t hm hp.1.2 ht hp.2.2)).2
    have a3 : turned D T R 1 c ≤ turned D T R m t := isMaxOn_iff.1 hmax (1, c) hin
    rw [log_one] at a1
    linarith
  have hlm : log m ∈ Icc (-H) H := ⟨(le_log_iff_exp_le hm).2 hp.1.1, (log_le_iff_le_exp hm).2 hp.1.2⟩
  have b1 : exp (-H) < m := lt_of_le_of_ne hp.1.1 fun h => by
    have h3 : log m = -H := by rw [← h, log_exp]
    have := hfar (log m) (by rw [h3, abs_neg, abs_of_pos hH]) t ⟨ht.le, hp.2.2⟩
    linarith
  have b2 : m < exp H := lt_of_le_of_ne hp.1.2 fun h => by
    have h3 : log m = H := by rw [h, log_exp]
    have := hfar (log m) (by rw [h3, abs_of_pos hH]) t ⟨ht.le, hp.2.2⟩
    linarith
  have b3 : α < t := lt_of_le_of_ne hp.2.1 fun h => by
    have := hg1 _ hlm; rw [h] at this; linarith
  have b4 : t < β := lt_of_le_of_ne hp.2.2 fun h => by
    have := hg2 _ hlm; rw [← h] at this; linarith
  refine ⟨m, t, hm, (hsub hp).2.1, b3, b4, ?_⟩
  have : box ∈ 𝓝 (m, t) := prod_mem_nhds (Icc_mem_nhds b1 b2) (Icc_mem_nhds b3 b4)
  filter_upwards [this] with p hp' using isMaxOn_iff.1 hmax p hp'

/-- **Theorem 26, `pooled_rate`** for probabilities, of recurrent_frailty.rst. -/
theorem recurrent_many_peaks_probabilities (K : ℕ) : ∃ x N : Pairs K → ℕ, (∀ g, x g ≤ N g) ∧ (∀ g, 0 < N g) ∧
    ManyPeaks K (Ioo (0 : ℝ) 1) (lik x N) := by
  obtain ⟨T, D, α, β, c, hT, hD, h1, h2, h3⟩ := many_counts_three K gammaLaw (by simp)
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · exact ⟨fun _ => 0, fun _ => 1, fun _ => zero_le_one, fun _ => one_pos, no_peaks⟩
  have : Nonempty (Pairs K) := ⟨(⟨0, hK⟩, true)⟩
  have ev : ∀ᶠ R : ℕ in atTop, ∀ i, ∃ m t : ℝ, 0 < m ∧ m < R ∧ α i < t ∧ t < β i ∧
      ∀ᶠ p : ℝ × ℝ in 𝓝 (m, t), turned D T R p.1 p.2 ≤ turned D T R m t := eventually_all.2 fun i =>
    one_stays hT hD (h1 i).1 (h1 i).2.1 (h1 i).2.2 (fun l => (h3 i l).1) fun l => (h3 i l).2
  obtain ⟨R, ⟨hR, hR0⟩, hRD⟩ := ((ev.and (eventually_gt_atTop 0)).and (eventually_ge_atTop (∑ g, D g))).exists
  have hR' : (0 : ℝ) < R := by exact_mod_cast hR0
  choose m t m0 mR t1 t2 hpk using hR
  have ht0 : ∀ i, 0 < t i := fun i => (h1 i).1.trans (t1 i)
  refine ⟨D, fun g => R * T g, fun g => ?_, fun g => Nat.mul_pos hR0 (hT g), fun i => (m i / R, m i * t i / R), ?_,
    fun i => ⟨⟨by have := m0 i; positivity, (div_lt_one hR').2 (mR i)⟩, by have := m0 i; have := ht0 i; positivity, ?_⟩⟩
  · calc D g ≤ ∑ g, D g := Finset.single_le_sum (fun g _ => Nat.zero_le (D g)) (Finset.mem_univ g)
      _ ≤ R := hRD
      _ ≤ R * T g := Nat.le_mul_of_pos_right R (hT g)
  · intro i j hij
    have e1 : m i / R = m j / R := congrArg Prod.fst hij
    have e2 : m i * t i / R = m j * t j / R := congrArg Prod.snd hij
    have e3 : m i = m j := by field_simp at e1; exact e1
    have e4 : t i = t j := by
      rw [e3] at e2
      have := (m0 j).ne'
      field_simp at e2; exact e2
    have mono : ∀ i j, i < j → t i < t j := fun i j hij => ((t2 i).trans (h2 i j hij)).trans (t1 j)
    rcases lt_trichotomy i j with h' | h' | h'
    · exact absurd e4 (mono i j h').ne
    · exact h'
    · exact absurd e4 (mono j i h').ne'
  · -- back from `m` and `t`
    have hm := m0 i
    set back : ℝ × ℝ → ℝ × ℝ := fun p => (R * p.1, p.2 / p.1) with hback
    have hb0 : back (m i / R, m i * t i / R) = (m i, t i) := by
      simp only [hback]; ext <;> field_simp
    have hbc : ContinuousAt back (m i / R, m i * t i / R) :=
      (continuousAt_const.mul continuousAt_fst).prodMk (continuousAt_snd.div continuousAt_fst (by positivity))
    have h4 := hbc.eventually (show ∀ᶠ p in 𝓝 (back (m i / R, m i * t i / R)), turned D T R p.1 p.2 ≤ turned D T R (m i) (t i) by
      rw [hb0]; exact hpk i)
    have h5 : ∀ᶠ p : ℝ × ℝ in 𝓝 (m i / R, m i * t i / R), 0 < p.1 := continuousAt_fst.eventually (lt_mem_nhds (by positivity))
    filter_upwards [h4, h5] with p p1 p2
    have e : ∀ μ θ : ℝ, 0 < μ → turned D T R (R * μ) (θ / μ) = lik D (fun g => R * T g) μ θ := fun μ θ hμ => by
      unfold turned
      rw [mul_div_cancel_left₀ _ hR'.ne', show R * μ * (θ / μ) / R = θ by field_simp]
    have p1 : turned D T R (R * p.1) (p.2 / p.1) ≤ turned D T R (m i) (t i) := p1
    rw [e _ _ p2] at p1
    exact p1

end Surpyval.RecurrentFrailtyManyTrials

#print axioms Surpyval.RecurrentFrailtyManyTrials.recurrent_many_peaks_probabilities
