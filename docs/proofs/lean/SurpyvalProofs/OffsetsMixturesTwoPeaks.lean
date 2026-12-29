import SurpyvalProofs.OffsetsMixturesRates
import SurpyvalProofs.OffsetsMixturesTwoParts

/-!
# How many peaks a mixture of two Exponentials, Rayleighs or Geometrics can have: the theorem

Theorem 13 of `docs/proofs/offsets_mixtures.rst` and the remark on Geometrics after it. A member is its rate, as in
`OffsetsMixturesRates` (a Rayleigh's is `1 / (2 σ²)`, a Geometric's `-log (1 - p)`).
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesTwoPeaks

open OffsetsMixturesRates OffsetsMixturesTwoParts

/-- The log-likelihood of one failure at each of the ages `x 1, ..., x K` under a mixture of two members: `q` is the weight of
the second part, the rate of the first and the rate of the second. -/
noncomputable def pairLik (fam : RateFamily) (x : ℕ → ℝ) (K : ℕ) (q : ℝ × ℝ × ℝ) : ℝ :=
  ∑ j ∈ Finset.Icc 1 K, log ((1 - q.1) * fam.f q.2.1 (x j) + q.1 * fam.f q.2.2 (x j))

/-- `K - 1` peaks. The first part has the lower rate at each, and the rate of the second part is different at each, so no two of
them are one mixture with other names of its parts. -/
def PairPeaks (G : ℝ × ℝ × ℝ → ℝ) (K : ℕ) : Prop :=
  ∃ q : ℕ → ℝ × ℝ × ℝ, (∀ i, 1 ≤ i → i < K → 0 < (q i).1 ∧ (q i).1 < 1 ∧ 0 < (q i).2.1 ∧ (q i).2.1 < (q i).2.2 ∧ IsLocalMax G (q i)) ∧
    ∀ i i', 1 ≤ i → i < i' → i' < K → (q i').2.2 < (q i).2.2

/-- A ball around the middle, inside the box, and so small that the places of different `i` are apart. -/
lemma ball_exists {K i : ℕ} (hi : 1 ≤ i) (hiK : i < K) : ∃ e > 0, e ≤ 1 / 4 ∧ Metric.closedBall (mid K i) e ⊆ box := by
  obtain ⟨d, hd, hdb⟩ := Metric.isOpen_iff.mp isOpen_box _ (mid_mem hi hiK)
  refine ⟨min (d / 2) (1 / 4), lt_min (half_pos hd) (by norm_num), min_le_right _ _, ?_⟩
  exact (Metric.closedBall_subset_ball ((min_le_left _ _).trans_lt (half_lt_self hd))).trans hdb

/-- From the scaled rates back. -/
noncomputable def back (K i : ℕ) (Ω : ℝ) (q : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ := (q.1, q.2.2 / Ω ^ K, q.2.1 / Ω ^ i)

lemma scaled_eq (K i : ℕ) (Ω : ℝ) (q : ℝ × ℝ × ℝ) : scaled K i Ω q = pairLik .exponential (fun j => Ω ^ j) K (back K i Ω q) +
    ∑ j ∈ Finset.Icc 1 K, if j ≤ i then log (Ω ^ i) else log (Ω ^ K) := rfl

/-- A mixture's likelihood is continuous where the densities are, and above 0. -/
lemma mix_continuous {f g : ℝ × ℝ × ℝ → ℝ} (hf : ContinuousOn f box) (hg : ContinuousOn g box) (hf0 : ∀ q ∈ box, 0 < f q)
    (hg0 : ∀ q ∈ box, 0 < g q) : ContinuousOn (fun q : ℝ × ℝ × ℝ => log ((1 - q.1) * f q + q.1 * g q)) box := by
  have h1 : ContinuousOn (fun q : ℝ × ℝ × ℝ => 1 - q.1) box := by fun_prop
  have h2 : ContinuousOn (fun q : ℝ × ℝ × ℝ => q.1) box := by fun_prop
  refine ((h1.mul hf).add (h2.mul hg)).log fun q hq => ?_
  have a := mul_pos (sub_pos.mpr hq.2.1) (hf0 q hq)
  have b := mul_pos hq.1 (hg0 q hq)
  exact (add_pos a b).ne'

lemma scaled_continuous (K i : ℕ) {Ω : ℝ} (hΩ : 0 < Ω) : ContinuousOn (scaled K i Ω) box := by
  have h1 := pow_pos hΩ K
  have h2 := pow_pos hΩ i
  have r (c y : ℝ) : Continuous fun p : ℝ => p / c * exp (-(p / c * y)) := by fun_prop
  have term (j : ℕ) : ContinuousOn (fun q : ℝ × ℝ × ℝ => log ((1 - q.1) * (q.2.2 / Ω ^ K * exp (-(q.2.2 / Ω ^ K * Ω ^ j))) +
      q.1 * (q.2.1 / Ω ^ i * exp (-(q.2.1 / Ω ^ i * Ω ^ j))))) box :=
    mix_continuous (f := fun q => q.2.2 / Ω ^ K * exp (-(q.2.2 / Ω ^ K * Ω ^ j))) (g := fun q => q.2.1 / Ω ^ i * exp (-(q.2.1 / Ω ^ i * Ω ^ j)))
      ((r _ _).comp continuous_snd.snd).continuousOn ((r _ _).comp continuous_snd.fst).continuousOn
      (fun q hq => mul_pos (div_pos hq.2.2.2 h1) (exp_pos _)) fun q hq => mul_pos (div_pos hq.2.2.1 h2) (exp_pos _)
  have h3 := continuousOn_finsetSum (Finset.Icc 1 K) fun j _ => term j
  exact h3.add (continuousOn_const (c := ∑ j ∈ Finset.Icc 1 K, if j ≤ i then log (Ω ^ i) else log (Ω ^ K)))

/-- A local maximum in the scaled rates is one in the rates. -/
lemma local_back {G : ℝ × ℝ × ℝ → ℝ} {K i : ℕ} {Ω c : ℝ} (hΩ : 0 < Ω) {q : ℝ × ℝ × ℝ} (h : IsLocalMax (fun q => G (back K i Ω q) + c) q) :
    IsLocalMax G (back K i Ω q) := by
  have h1 := pow_pos hΩ K
  have h2 := pow_pos hΩ i
  have hc : Continuous fun q : ℝ × ℝ × ℝ => (q.1, q.2.2 * Ω ^ i, q.2.1 * Ω ^ K) := by fun_prop
  have e : ((back K i Ω q).1, (back K i Ω q).2.2 * Ω ^ i, (back K i Ω q).2.1 * Ω ^ K) = q := by
    ext <;> simp only [back] <;> field_simp
  have h3 := hc.tendsto (back K i Ω q)
  rw [e] at h3
  filter_upwards [h3.eventually h] with z hz
  have e2 : back K i Ω (z.1, z.2.2 * Ω ^ i, z.2.1 * Ω ^ K) = z := by ext <;> simp only [back] <;> field_simp
  rw [e2] at hz; linarith

lemma near_mid {K i : ℕ} (hi : 1 ≤ i) (hiK : i < K) {e : ℝ} (he : e ≤ 1 / 4) {q : ℝ × ℝ × ℝ} (hq : q ∈ Metric.ball (mid K i) e) :
    3 / 4 < q.2.1 ∧ q.2.1 < K + 1 ∧ 3 / 4 < q.2.2 ∧ q.2.2 < K + 1 := by
  have h1 : (1 : ℝ) ≤ i := Nat.one_le_cast.mpr hi
  have h2 : (i : ℝ) + 1 ≤ K := by exact_mod_cast hiK
  rw [Metric.mem_ball, Prod.dist_eq, Prod.dist_eq] at hq
  obtain ⟨-, hq⟩ := max_lt_iff.mp hq
  obtain ⟨a, b⟩ := max_lt_iff.mp hq
  rw [Real.dist_eq, abs_lt] at a b
  simp only [mid] at a b
  refine ⟨by linarith [a.1], by linarith [a.2], by linarith [b.1], by linarith [b.2]⟩

/-- A small number over a high power of a large `Ω` is less than three quarters over a lower one. -/
lemma powers_apart {K m k : ℕ} (hmk : m < k) {Ω p p' : ℝ} (hΩ : 2 * ((K : ℝ) + 1) < Ω) (hp : 3 / 4 < p) (hp' : p' < K + 1) :
    p' / Ω ^ k < p / Ω ^ m := by
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have h1 : 1 < Ω := by linarith
  have h0 : 0 < Ω := by linarith
  have hm := pow_pos h0 m
  have hk := pow_pos h0 k
  have h2 : Ω ^ m * Ω ≤ Ω ^ k := by rw [← pow_succ]; exact pow_le_pow_right₀ h1.le hmk
  rw [div_lt_div_iff₀ hk hm]
  have h3 : p' * Ω ^ m ≤ ((K : ℝ) + 1) * Ω ^ m := by nlinarith
  have h4 : 3 / 4 * Ω ^ k ≤ p * Ω ^ k := by nlinarith
  have h5 : 2 * ((K : ℝ) + 1) * Ω ^ m < Ω ^ k := by nlinarith
  linarith

/-- What is found for an Exponential: `Ω`, and for each `i` a ball in which the likelihood is highest inside. -/
lemma exponential_tops (K : ℕ) : ∃ Ω : ℝ, 2 * ((K : ℝ) + 1) < Ω ∧ ∀ i, 1 ≤ i → i < K → ∃ e > 0, e ≤ 1 / 4 ∧
    Metric.closedBall (mid K i) e ⊆ box ∧ ∃ q, TopIn (scaled K i Ω) (Metric.closedBall (mid K i) e) (Metric.ball (mid K i) e) q := by
  have each : ∀ i ∈ Finset.Ico 1 K, ∀ᶠ Ω : ℝ in atTop, ∃ e > 0, e ≤ 1 / 4 ∧ Metric.closedBall (mid K i) e ⊆ box ∧
      ∃ q, TopIn (scaled K i Ω) (Metric.closedBall (mid K i) e) (Metric.ball (mid K i) e) q := by
    intro i hi
    obtain ⟨hi, hiK⟩ := Finset.mem_Ico.mp hi
    obtain ⟨e, he, he4, hb⟩ := ball_exists hi hiK
    have h := peak_of_limit (l := atTop) (F := scaled K i) (g := limitLik K i) (isCompact_closedBall (mid K i) e) Metric.isOpen_ball
      Metric.ball_subset_closedBall (Metric.mem_ball_self he)
      (fun q hq => limit_top hi hiK (hb hq.1) fun hc => hq.2 (hc ▸ Metric.mem_ball_self he)) (fun q hq => scaled_lim hiK (hb hq)) ?_
    · filter_upwards [h] with Ω hΩ using ⟨e, he, he4, hb, hΩ⟩
    · filter_upwards [eventually_gt_atTop (0 : ℝ)] with Ω hΩ
      exact (scaled_continuous K i hΩ).mono hb
  obtain ⟨Ω, h1, h2⟩ := (((Finset.eventually_all _).mpr each).and (eventually_gt_atTop (2 * ((K : ℝ) + 1)))).exists
  exact ⟨Ω, h2, fun i hi hiK => h1 i (Finset.mem_Ico.mpr ⟨hi, hiK⟩)⟩

/-- Tops in the scaled rates, one for each `i`, are `K - 1` peaks. -/
lemma pair_of_tops {G : ℝ × ℝ × ℝ → ℝ} {K : ℕ} {Ω s : ℝ} (hs : 0 < s) (hΩ : 2 * ((K : ℝ) + 1) < Ω)
    (h : ∀ i, 1 ≤ i → i < K → ∃ q, q ∈ box ∧ q ∈ Metric.ball (mid K i) (1 / 4) ∧
      IsLocalMax G ((back K i Ω q).1, (back K i Ω q).2.1 * s, (back K i Ω q).2.2 * s)) : PairPeaks G K := by
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have h0 : 0 < Ω := by linarith
  choose! q hbox hball hloc using h
  refine ⟨fun i => ((back K i Ω (q i)).1, (back K i Ω (q i)).2.1 * s, (back K i Ω (q i)).2.2 * s), fun i hi hiK => ?_, fun i i' hi hii hiK => ?_⟩
  · obtain ⟨a1, a2, a3, a4⟩ := hbox i hi hiK
    obtain ⟨b1, -, -, b4⟩ := near_mid hi hiK le_rfl (hball i hi hiK)
    exact ⟨a1, a2, mul_pos (div_pos a4 (pow_pos h0 K)) hs, mul_lt_mul_of_pos_right (powers_apart hiK hΩ b1 b4) hs, hloc i hi hiK⟩
  · have hiK' := hii.trans hiK
    obtain ⟨b1, -, -, -⟩ := near_mid hi hiK' le_rfl (hball i hi hiK')
    obtain ⟨-, c2, -, -⟩ := near_mid (hi.trans hii.le) hiK le_rfl (hball i' (hi.trans hii.le) hiK)
    exact mul_lt_mul_of_pos_right (powers_apart hii hΩ b1 c2) hs

/-- **Theorem 13** of offsets_mixtures.rst for Exponentials: for every `K` there are `K` exact failures, at different ages above
0, on which a mixture of two of them has at least `K - 1` peaks, not counting the two parts' names. -/
theorem exponential_mixture_many_peaks (K : ℕ) : ∃ x : ℕ → ℝ, StrictMono x ∧ (∀ j, 0 < x j) ∧ PairPeaks (pairLik .exponential x K) K := by
  obtain ⟨Ω, hΩ, h⟩ := exponential_tops K
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have h1 : 1 < Ω := by linarith
  refine ⟨fun j => Ω ^ j, pow_right_strictMono₀ h1, fun j => pow_pos (one_pos.trans h1) j, pair_of_tops one_pos hΩ fun i hi hiK => ?_⟩
  obtain ⟨e, he, he4, hb, q, hq⟩ := h i hi hiK
  refine ⟨q, hb (Metric.ball_subset_closedBall hq.1), Metric.ball_subset_ball he4 hq.1, ?_⟩
  have := local_back (G := pairLik .exponential (fun j => Ω ^ j) K) (one_pos.trans h1) (hq.isLocalMax Metric.isOpen_ball Metric.ball_subset_closedBall)
  simpa only [mul_one] using this

/-- **Theorem 13** for Rayleighs, which are Exponentials in the squared age. -/
theorem rayleigh_mixture_many_peaks (K : ℕ) : ∃ x : ℕ → ℝ, StrictMono x ∧ (∀ j, 0 < x j) ∧ PairPeaks (pairLik .rayleigh x K) K := by
  obtain ⟨x, hx, hpos, q, hq, hq2⟩ := exponential_mixture_many_peaks K
  refine ⟨fun j => √(x j), fun i j hij => sqrt_lt_sqrt (hpos i).le (hx hij), fun j => sqrt_pos.mpr (hpos j), q, fun i hi hiK => ?_, hq2⟩
  obtain ⟨a1, a2, a3, a4, a5⟩ := hq i hi hiK
  refine ⟨a1, a2, a3, a4, ?_⟩
  have e : ∀ q : ℝ × ℝ × ℝ, 0 < q.1 → q.1 < 1 → 0 < q.2.1 → 0 < q.2.2 → pairLik .rayleigh (fun j => √(x j)) K q =
      (∑ j ∈ Finset.Icc 1 K, log (2 * √(x j))) + pairLik .exponential x K q := by
    intro q b1 b2 b3 b4
    have b2 : 0 < 1 - q.1 := sub_pos.mpr b2
    rw [pairLik, pairLik, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have := sqrt_pos.mpr (hpos j)
    simp only [RateFamily.f, sq_sqrt (hpos j).le]
    rw [← log_mul (by positivity) (by positivity)]
    congr 1; ring
  have o : box ∈ 𝓝 (q i) := isOpen_box.mem_nhds ⟨a1, a2, a3, a3.trans a4⟩
  filter_upwards [a5, o] with z hz ⟨b1, b2, b3, b4⟩
  rw [e z b1 b2 b3 b4, e (q i) a1 a2 a3 (a3.trans a4)]; linarith

/-! ## Geometrics -/

/-- `B (1 - e^(-a / B))` goes to `a`, with `a` moving. -/
lemma chance_lim (a : ℝ) : Tendsto (fun z : ℕ × ℝ => (z.1 : ℝ) * (1 - exp (-(z.2 / z.1)))) (atTop ×ˢ 𝓝 a) (𝓝 a) := by
  have hs : Tendsto (fun z : ℕ × ℝ => z.2 / (z.1 : ℝ)) (atTop ×ˢ 𝓝 a) (𝓝 0) :=
    tendsto_snd.div_atTop (tendsto_natCast_atTop_atTop.comp tendsto_fst)
  -- `(1 - e^(-u)) - u` is of the size `u²`
  have hb : ∀ᶠ z : ℕ × ℝ in atTop ×ˢ 𝓝 a, |(z.1 : ℝ) * (1 - exp (-(z.2 / z.1))) - z.2| ≤ |z.2| * |z.2 / z.1| := by
    have h1 : ∀ᶠ z : ℕ × ℝ in atTop ×ˢ 𝓝 a, |z.2 / (z.1 : ℝ)| < 1 := by
      have := hs.abs; rw [abs_zero] at this; exact this.eventually (gt_mem_nhds one_pos)
    filter_upwards [h1, tendsto_fst.eventually (eventually_gt_atTop 0)] with z h2 h3
    have hz : (0 : ℝ) < z.1 := Nat.cast_pos.mpr h3
    set u := z.2 / (z.1 : ℝ) with hu
    have e1 : z.2 = z.1 * u := by rw [hu]; field_simp
    have h4 := Real.abs_exp_sub_one_sub_id_le (x := -u) (by rw [abs_neg]; exact h2.le)
    have e2 : (z.1 : ℝ) * (1 - exp (-u)) - z.2 = -(z.1 * (exp (-u) - 1 - -u)) := by rw [e1]; ring
    rw [e2, abs_neg, abs_mul, abs_of_pos hz]
    have e3 : |z.2| * |u| = z.1 * (-u) ^ 2 := by rw [e1, abs_mul, abs_of_pos hz, neg_sq, ← sq_abs u]; ring
    rw [e3]; exact mul_le_mul_of_nonneg_left h4 hz.le
  have h0 : Tendsto (fun z : ℕ × ℝ => |z.2| * |z.2 / (z.1 : ℝ)|) (atTop ×ˢ 𝓝 a) (𝓝 0) := by
    have := (tendsto_snd (f := (atTop : Filter ℕ)) (g := 𝓝 a)).abs.mul hs.abs
    simpa using this
  have h1 : Tendsto (fun z : ℕ × ℝ => (z.1 : ℝ) * (1 - exp (-(z.2 / z.1))) - z.2) (atTop ×ˢ 𝓝 a) (𝓝 0) := squeeze_zero_norm' hb h0
  have := h1.add (tendsto_snd (f := (atTop : Filter ℕ)) (g := 𝓝 a))
  rw [zero_add] at this
  exact this.congr fun z => by ring

/-- `B` times the chance of the count `⌈B x⌉` goes to the density of the Exponential at `x`. -/
lemma geometric_lim {x : ℝ} (hx : 0 < x) (a : ℝ) :
    Tendsto (fun z : ℕ × ℝ => (z.1 : ℝ) * RateFamily.geometric.f (z.2 / z.1) (⌈x * z.1⌉₊ : ℝ)) (atTop ×ˢ 𝓝 a) (𝓝 (RateFamily.exponential.f a x)) := by
  have hc : Tendsto (fun B : ℕ => ((⌈x * B⌉₊ : ℝ) - 1) / B) atTop (𝓝 x) := by
    have h1 := (tendsto_nat_ceil_mul_div_atTop hx.le).comp (tendsto_natCast_atTop_atTop (R := ℝ))
    have h2 := h1.sub (tendsto_one_div_atTop_nhds_zero_nat (𝕜 := ℝ))
    rw [sub_zero] at h2
    exact h2.congr fun B => by simp only [Function.comp]; ring
  have h1 : Tendsto (fun z : ℕ × ℝ => exp (-(z.2 * (((⌈x * z.1⌉₊ : ℝ) - 1) / z.1)))) (atTop ×ˢ 𝓝 a) (𝓝 (exp (-(a * x)))) :=
    (continuous_exp.tendsto _).comp (tendsto_snd.mul (hc.comp tendsto_fst)).neg
  have h2 := (chance_lim a).mul h1
  refine h2.congr fun z => ?_
  simp only [RateFamily.f]
  rw [show z.2 / (z.1 : ℝ) * ((⌈x * z.1⌉₊ : ℝ) - 1) = z.2 * (((⌈x * z.1⌉₊ : ℝ) - 1) / z.1) by ring]; ring

/-- The log-likelihood of two Geometrics on the counts `⌈B Ω^j⌉`, in the scaled rates, plus what does not depend on them. -/
noncomputable def geo (K i : ℕ) (Ω : ℝ) (B : ℕ) (q : ℝ × ℝ × ℝ) : ℝ :=
  pairLik .geometric (fun j => (⌈Ω ^ j * B⌉₊ : ℝ)) K (q.1, q.2.2 / Ω ^ K / B, q.2.1 / Ω ^ i / B) +
    ((∑ _j ∈ Finset.Icc 1 K, log B) + ∑ j ∈ Finset.Icc 1 K, if j ≤ i then log (Ω ^ i) else log (Ω ^ K))

lemma geo_pos (k : ℝ) {ρ : ℝ} (hρ : 0 < ρ) : 0 < RateFamily.geometric.f ρ k :=
  mul_pos (exp_pos _) (sub_pos.mpr (exp_lt_one_iff.mpr (by linarith)))

lemma geo_continuous (K i : ℕ) {Ω : ℝ} (hΩ : 0 < Ω) {B : ℕ} (hB : 0 < B) : ContinuousOn (geo K i Ω B) box := by
  have hB : (0 : ℝ) < B := Nat.cast_pos.mpr hB
  have h1 := pow_pos hΩ K
  have h2 := pow_pos hΩ i
  have r (c k : ℝ) : Continuous fun p : ℝ => RateFamily.geometric.f (p / c / B) k := by simp only [RateFamily.f]; fun_prop
  have term (j : ℕ) : ContinuousOn (fun q : ℝ × ℝ × ℝ => log ((1 - q.1) * RateFamily.geometric.f (q.2.2 / Ω ^ K / B) (⌈Ω ^ j * B⌉₊ : ℝ) +
      q.1 * RateFamily.geometric.f (q.2.1 / Ω ^ i / B) (⌈Ω ^ j * B⌉₊ : ℝ))) box :=
    mix_continuous (f := fun q => RateFamily.geometric.f (q.2.2 / Ω ^ K / B) (⌈Ω ^ j * B⌉₊ : ℝ))
      (g := fun q => RateFamily.geometric.f (q.2.1 / Ω ^ i / B) (⌈Ω ^ j * B⌉₊ : ℝ))
      ((r _ _).comp continuous_snd.snd).continuousOn ((r _ _).comp continuous_snd.fst).continuousOn
      (fun q hq => geo_pos _ (div_pos (div_pos hq.2.2.2 h1) hB)) fun q hq => geo_pos _ (div_pos (div_pos hq.2.2.1 h2) hB)
  have h3 := continuousOn_finsetSum (Finset.Icc 1 K) fun j _ => term j
  exact h3.add (continuousOn_const (c := (∑ _j ∈ Finset.Icc 1 K, log (B : ℝ)) + ∑ j ∈ Finset.Icc 1 K, if j ≤ i then log (Ω ^ i) else log (Ω ^ K)))

lemma geo_lim (K i : ℕ) {Ω : ℝ} (h0 : 0 < Ω) {q : ℝ × ℝ × ℝ} (hq : q ∈ box) :
    Tendsto (fun z : ℕ × (ℝ × ℝ × ℝ) => geo K i Ω z.1 z.2) (atTop ×ˢ 𝓝 q) (𝓝 (scaled K i Ω q)) := by
  have hk := pow_pos h0 K
  have hm := pow_pos h0 i
  obtain ⟨a1, a2, a3, a4⟩ := id hq
  have a2 : 0 < 1 - q.1 := sub_pos.mpr a2
  have tw : Tendsto (fun z : ℕ × (ℝ × ℝ × ℝ) => z.2.1) (atTop ×ˢ 𝓝 q) (𝓝 q.1) := (continuous_fst.tendsto q).comp tendsto_snd
  have t1 : Tendsto (fun z : ℕ × (ℝ × ℝ × ℝ) => (z.1, z.2.2.2 / Ω ^ K)) (atTop ×ˢ 𝓝 q) (atTop ×ˢ 𝓝 (q.2.2 / Ω ^ K)) :=
    tendsto_fst.prodMk (((by fun_prop : Continuous fun q : ℝ × ℝ × ℝ => q.2.2 / Ω ^ K).tendsto q).comp tendsto_snd)
  have t2 : Tendsto (fun z : ℕ × (ℝ × ℝ × ℝ) => (z.1, z.2.2.1 / Ω ^ i)) (atTop ×ˢ 𝓝 q) (atTop ×ˢ 𝓝 (q.2.1 / Ω ^ i)) :=
    tendsto_fst.prodMk (((by fun_prop : Continuous fun q : ℝ × ℝ × ℝ => q.2.1 / Ω ^ i).tendsto q).comp tendsto_snd)
  have term (j : ℕ) : Tendsto (fun z : ℕ × (ℝ × ℝ × ℝ) => log ((1 - z.2.1) *
      ((z.1 : ℝ) * RateFamily.geometric.f (z.2.2.2 / Ω ^ K / z.1) (⌈Ω ^ j * z.1⌉₊ : ℝ)) +
      z.2.1 * ((z.1 : ℝ) * RateFamily.geometric.f (z.2.2.1 / Ω ^ i / z.1) (⌈Ω ^ j * z.1⌉₊ : ℝ)))) (atTop ×ˢ 𝓝 q)
      (𝓝 (log ((1 - q.1) * RateFamily.exponential.f (q.2.2 / Ω ^ K) (Ω ^ j) + q.1 * RateFamily.exponential.f (q.2.1 / Ω ^ i) (Ω ^ j)))) := by
    have g1 := (geometric_lim (pow_pos h0 j) (q.2.2 / Ω ^ K)).comp t1
    have g2 := (geometric_lim (pow_pos h0 j) (q.2.1 / Ω ^ i)).comp t2
    have p1 : 0 < RateFamily.exponential.f (q.2.2 / Ω ^ K) (Ω ^ j) := mul_pos (div_pos a4 hk) (exp_pos _)
    have p2 : 0 < RateFamily.exponential.f (q.2.1 / Ω ^ i) (Ω ^ j) := mul_pos (div_pos a3 hm) (exp_pos _)
    exact (((tw.const_sub 1).mul g1).add (tw.mul g2)).log (add_pos (mul_pos a2 p1) (mul_pos a1 p2)).ne'
  have h3 := (tendsto_finsetSum (Finset.Icc 1 K) fun j _ => term j).add_const
    (∑ j ∈ Finset.Icc 1 K, if j ≤ i then log (Ω ^ i) else log (Ω ^ K))
  refine h3.congr' ?_
  have pos : ∀ᶠ z : ℕ × (ℝ × ℝ × ℝ) in atTop ×ˢ 𝓝 q, z.2 ∈ box := tendsto_snd.eventually (isOpen_box.mem_nhds hq)
  filter_upwards [tendsto_fst.eventually (eventually_gt_atTop 0), pos] with z hz ⟨b1, b2, b3, b4⟩
  have hB : (0 : ℝ) < z.1 := Nat.cast_pos.mpr hz
  have b2 : 0 < 1 - z.2.1 := sub_pos.mpr b2
  unfold geo pairLik
  rw [← add_assoc]
  congr 1
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  have g1 := geo_pos (⌈Ω ^ j * z.1⌉₊ : ℝ) (div_pos (div_pos b4 hk) hB)
  have g2 := geo_pos (⌈Ω ^ j * z.1⌉₊ : ℝ) (div_pos (div_pos b3 hm) hB)
  rw [← log_mul (add_pos (mul_pos b2 g1) (mul_pos b1 g2)).ne' hB.ne']; congr 1; ring

/-- The remark after **Theorem 13** of offsets_mixtures.rst: for every `K` there are `K` counts, of 1 or more, on which a mixture
of two Geometrics has at least `K - 1` peaks, not counting the two parts' names. -/
theorem geometric_mixture_many_peaks (K : ℕ) : ∃ c : ℕ → ℕ, (∀ j, 1 ≤ c j) ∧ PairPeaks (pairLik .geometric (fun j => (c j : ℝ)) K) K := by
  obtain ⟨Ω, hΩ, h⟩ := exponential_tops K
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have h0 : 0 < Ω := by linarith
  have each : ∀ i ∈ Finset.Ico 1 K, ∀ᶠ B : ℕ in atTop, ∃ q, q ∈ box ∧ q ∈ Metric.ball (mid K i) (1 / 4) ∧ IsLocalMax (geo K i Ω B) q := by
    intro i hi
    obtain ⟨hi, hiK⟩ := Finset.mem_Ico.mp hi
    obtain ⟨e, he, he4, hb, q₀, hq₀⟩ := h i hi hiK
    have lim := peak_of_limit (l := (atTop : Filter ℕ)) (g := scaled K i Ω) (F := geo K i Ω) (isCompact_closedBall (mid K i) e)
      Metric.isOpen_ball Metric.ball_subset_closedBall hq₀.1 (fun q hq => hq₀.2.2 q hq) (fun q hq => geo_lim K i h0 (hb hq))
      (by filter_upwards [eventually_gt_atTop 0] with B hB using (geo_continuous K i h0 hB).mono hb)
    filter_upwards [lim] with B ⟨q, hq⟩
    exact ⟨q, hb (Metric.ball_subset_closedBall hq.1), Metric.ball_subset_ball he4 hq.1, hq.isLocalMax Metric.isOpen_ball Metric.ball_subset_closedBall⟩
  obtain ⟨B, h1, hB⟩ := (((Finset.eventually_all _).mpr each).and (eventually_gt_atTop 0)).exists
  have hB' : (0 : ℝ) < B := Nat.cast_pos.mpr hB
  refine ⟨fun j => ⌈Ω ^ j * B⌉₊, fun j => Nat.one_le_iff_ne_zero.mpr (Nat.ceil_pos.mpr (mul_pos (pow_pos h0 j) hB')).ne',
    pair_of_tops (one_div_pos.mpr hB') hΩ fun i hi hiK => ?_⟩
  obtain ⟨q, a1, a2, a3⟩ := h1 i (Finset.mem_Ico.mpr ⟨hi, hiK⟩)
  refine ⟨q, a1, a2, ?_⟩
  set G := pairLik .geometric (fun j => (⌈Ω ^ j * B⌉₊ : ℝ)) K with hG
  have h2 : IsLocalMax (fun q : ℝ × ℝ × ℝ => G (q.1, q.2.1 / B, q.2.2 / B)) (back K i Ω q) :=
    local_back (G := fun q => G (q.1, q.2.1 / B, q.2.2 / B)) h0 a3
  -- from the rates times `B` to the rates
  have hc : Continuous fun z : ℝ × ℝ × ℝ => (z.1, z.2.1 * (B : ℝ), z.2.2 * (B : ℝ)) := by fun_prop
  have e : ((back K i Ω q).1, (back K i Ω q).2.1 * (1 / B) * (B : ℝ), (back K i Ω q).2.2 * (1 / B) * (B : ℝ)) = back K i Ω q := by
    ext <;> simp only <;> field_simp
  have h3 := hc.tendsto ((back K i Ω q).1, (back K i Ω q).2.1 * (1 / B), (back K i Ω q).2.2 * (1 / B))
  simp only at h3
  rw [e] at h3
  filter_upwards [h3.eventually h2] with z hz
  have e2 : (z.1, z.2.1 * (B : ℝ) / B, z.2.2 * (B : ℝ) / B) = z := by ext <;> simp only <;> field_simp
  have e3 (y : ℝ) : y * (1 / (B : ℝ)) = y / B := by ring
  simp only [e3]
  simp only [e2] at hz
  exact hz

end Surpyval.OffsetsMixturesTwoPeaks

#print axioms Surpyval.OffsetsMixturesTwoPeaks.exponential_mixture_many_peaks
#print axioms Surpyval.OffsetsMixturesTwoPeaks.rayleigh_mixture_many_peaks
#print axioms Surpyval.OffsetsMixturesTwoPeaks.geometric_mixture_many_peaks
