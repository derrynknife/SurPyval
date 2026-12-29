import SurpyvalProofs.OffsetsMixturesStable

/-!
# How many peaks a mixture of two Exponentials can have

Theorem 13 of `docs/proofs/offsets_mixtures.rst`, with (B) of the page (`peak_of_limit`): the Exponential, the Rayleigh, and the
Geometric of the remark after it. The ages are `Ω, Ω², ..., Ω^K`, one failure at each, for a large `Ω`. The parts are named by
their rates: at each peak the first rate is below the second, and the second is different at each. So no two of them are one
mixture with the names of its parts exchanged.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesTwoParts

open OffsetsMixturesStable (on_compact)

/-! ## (B) -/

/-- `q` is higher than every place of `C` outside `O`, and no place of `C` is higher: so it is a peak inside `C`. -/
def TopIn {E : Type*} (F : E → ℝ) (C O : Set E) (q : E) : Prop :=
  q ∈ O ∧ (∀ q' ∈ C, F q' ≤ F q) ∧ ∀ q' ∈ C \ O, F q' < F q

lemma TopIn.isLocalMax {E : Type*} [TopologicalSpace E] {F : E → ℝ} {C O : Set E} {q : E} (h : TopIn F C O q) (hO : IsOpen O) (hOC : O ⊆ C) :
    IsLocalMax F q := by
  filter_upwards [hO.mem_nhds h.1] with q' hq' using h.2.1 q' (hOC hq')

/-- **(B)** of offsets_mixtures.rst: if functions `F r` go to `g`, uniformly on a compact set `C` (here: at each place of it, with
the place moving), and `g` is higher at one place of the open `O` inside `C` than anywhere in the rest of `C`, then in the end
each continuous `F r` has a local maximum inside `O`. -/
theorem peak_of_limit {X E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {l : Filter X} {F : X → E → ℝ} {g : E → ℝ} {C O : Set E} (hC : IsCompact C)
    (hO : IsOpen O) (hOC : O ⊆ C) {q₀ : E} (hq₀ : q₀ ∈ O) (hg : ∀ q ∈ C \ O, g q < g q₀)
    (hc : ∀ q ∈ C, Tendsto (fun z : X × E => F z.1 z.2) (l ×ˢ 𝓝 q) (𝓝 (g q))) (hF : ∀ᶠ r in l, ContinuousOn (F r) C) :
    ∀ᶠ r in l, ∃ q, TopIn (F r) C O q := by
  have hF0 : Tendsto (fun r => F r q₀) l (𝓝 (g q₀)) := (hc q₀ (hOC hq₀)).comp (tendsto_id.prodMk tendsto_const_nhds)
  have key : ∀ᶠ r in l, ∀ q ∈ C \ O, F r q < F r q₀ :=
    on_compact (hC.diff hO) fun q hq => (hc q hq.1).eventually_lt (hF0.comp tendsto_fst) (hg q hq)
  filter_upwards [key, hF] with r h1 h2
  obtain ⟨q, hq, htop⟩ := hC.exists_isMaxOn ⟨q₀, hOC hq₀⟩ h2
  have hqO : q ∈ O := by
    by_contra hn
    exact absurd (htop (hOC hq₀)) (not_le.mpr (h1 q ⟨hq, hn⟩))
  exact ⟨q, hqO, fun q' hq' => htop hq', fun q' hq' => (h1 q' hq').trans_le (htop (hOC hq₀))⟩

/-! ## The log-likelihood of two Exponentials -/

/-- The log-likelihood of one failure at each of the ages `x 1, ..., x K` for the weight `w` of the second part and the rates
`a` and `b` of the two parts. -/
noncomputable def twoLik (x : ℕ → ℝ) (K : ℕ) (w a b : ℝ) : ℝ :=
  ∑ j ∈ Finset.Icc 1 K, log ((1 - w) * (a * exp (-(a * x j))) + w * (b * exp (-(b * x j))))

/-- The limit: `i` failures of the second part, whose last is at `x i`, and `K - i` of the first. -/
noncomputable def limitLik (K i : ℕ) (q : ℝ × ℝ × ℝ) : ℝ :=
  ∑ j ∈ Finset.Icc 1 K, if j ≤ i then log (q.1 * q.2.1 * exp (-(if j = i then q.2.1 else 0)))
    else log ((1 - q.1) * q.2.2 * exp (-(if j = K then q.2.2 else 0)))

/-- The weight inside `(0, 1)`, and both rates above 0. -/
def box : Set (ℝ × ℝ × ℝ) := {q | 0 < q.1 ∧ q.1 < 1 ∧ 0 < q.2.1 ∧ 0 < q.2.2}

lemma isOpen_box : IsOpen box := by
  have a : IsOpen {q : ℝ × ℝ × ℝ | 0 < q.1} := isOpen_lt continuous_const continuous_fst
  have b : IsOpen {q : ℝ × ℝ × ℝ | q.1 < 1} := isOpen_lt continuous_fst continuous_const
  have c : IsOpen {q : ℝ × ℝ × ℝ | 0 < q.2.1} := isOpen_lt continuous_const continuous_snd.fst
  have d : IsOpen {q : ℝ × ℝ × ℝ | 0 < q.2.2} := isOpen_lt continuous_const continuous_snd.snd
  exact a.inter (b.inter (c.inter d))

lemma limitLik_eq {K i : ℕ} (hi : 1 ≤ i) (hiK : i < K) {q : ℝ × ℝ × ℝ} (hq : q ∈ box) : limitLik K i q =
    i * log q.1 + (K - i) * log (1 - q.1) + (i * log q.2.1 - q.2.1) + ((K - i) * log q.2.2 - q.2.2) := by
  obtain ⟨h1, h2, h3, h4⟩ := hq
  have h2 : 0 < 1 - q.1 := sub_pos.mpr h2
  have split : Finset.Icc 1 K = Finset.Icc 1 i ∪ Finset.Icc (i + 1) K := by ext j; simp only [Finset.mem_union, Finset.mem_Icc]; omega
  have disj : Disjoint (Finset.Icc 1 i) (Finset.Icc (i + 1) K) :=
    Finset.disjoint_left.mpr fun j hj hj' => by simp only [Finset.mem_Icc] at hj hj'; omega
  have a1 : ∀ j ∈ Finset.Icc 1 i, (if j ≤ i then log (q.1 * q.2.1 * exp (-(if j = i then q.2.1 else 0)))
      else log ((1 - q.1) * q.2.2 * exp (-(if j = K then q.2.2 else 0)))) = (log q.1 + log q.2.1) - if j = i then q.2.1 else 0 := by
    intro j hj
    rw [ite_eq_left (Finset.mem_Icc.mp hj).2, log_mul (by positivity) (exp_ne_zero _), log_exp, log_mul h1.ne' h3.ne']; ring
  have a2 : ∀ j ∈ Finset.Icc (i + 1) K, (if j ≤ i then log (q.1 * q.2.1 * exp (-(if j = i then q.2.1 else 0)))
      else log ((1 - q.1) * q.2.2 * exp (-(if j = K then q.2.2 else 0)))) = (log (1 - q.1) + log q.2.2) - if j = K then q.2.2 else 0 := by
    intro j hj
    have := (Finset.mem_Icc.mp hj).1
    rw [ite_eq_right (by omega), log_mul (by positivity) (exp_ne_zero _), log_exp, log_mul h2.ne' h4.ne']; ring
  rw [limitLik, split, Finset.sum_union disj, Finset.sum_congr rfl a1, Finset.sum_congr rfl a2, Finset.sum_sub_distrib,
    Finset.sum_sub_distrib, Finset.sum_const, Finset.sum_const, Finset.sum_ite_eq', Finset.sum_ite_eq', Nat.card_Icc, Nat.card_Icc,
    ite_eq_left (Finset.mem_Icc.mpr ⟨hi, le_rfl⟩), ite_eq_left (Finset.mem_Icc.mpr ⟨hiK, le_rfl⟩), nsmul_eq_mul, nsmul_eq_mul]
  have e1 : ((i + 1 - 1 : ℕ) : ℝ) = i := by simp
  have e2 : ((K + 1 - (i + 1) : ℕ) : ℝ) = K - i := by rw [Nat.add_sub_add_right, Nat.cast_sub hiK.le]
  rw [e1, e2]; ring

/-- `a log p - p` is highest at `p = a`, and only there. -/
lemma rate_top {a p : ℝ} (ha : 0 < a) (hp : 0 < p) : a * log p - p ≤ a * log a - a ∧ (p ≠ a → a * log p - p < a * log a - a) := by
  have h0 : 0 < p / a := div_pos hp ha
  have e : log (p / a) = log p - log a := log_div hp.ne' ha.ne'
  have e2 : a * (p / a) = p := by field_simp
  constructor
  · have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos h0) ha.le
    rw [e] at this; linarith
  · intro hne
    have := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos h0 fun h => hne (by rwa [div_eq_one_iff_eq ha.ne'] at h)) ha
    rw [e] at this; linarith

/-- `a log w + b log (1 - w)` is highest at `w = a / (a + b)`, and only there. -/
lemma weight_top {a b w : ℝ} (ha : 0 < a) (hb : 0 < b) (hw : 0 < w) (hw1 : w < 1) :
    a * log w + b * log (1 - w) ≤ a * log (a / (a + b)) + b * log (1 - a / (a + b)) ∧
      (w ≠ a / (a + b) → a * log w + b * log (1 - w) < a * log (a / (a + b)) + b * log (1 - a / (a + b))) := by
  have hab : 0 < a + b := add_pos ha hb
  have h1 : 0 < 1 - w := sub_pos.mpr hw1
  have e0 : 1 - a / (a + b) = b / (a + b) := by field_simp; ring
  rw [e0]
  have x1 : 0 < w / (a / (a + b)) := by positivity
  have x2 : 0 < (1 - w) / (b / (a + b)) := by positivity
  have l1 := log_div hw.ne' (show a / (a + b) ≠ 0 by positivity)
  have l2 := log_div h1.ne' (show b / (a + b) ≠ 0 by positivity)
  have s : a * (w / (a / (a + b))) + b * ((1 - w) / (b / (a + b))) = a + b := by field_simp; ring
  have m1 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos x1) ha.le
  have m2 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos x2) hb.le
  rw [l1] at m1; rw [l2] at m2
  refine ⟨by linarith, fun hne => ?_⟩
  have := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos x1 fun h => hne (by rwa [div_eq_one_iff_eq (by positivity)] at h)) ha
  rw [l1] at this; linarith

/-- Where the limit is highest. -/
noncomputable def mid (K i : ℕ) : ℝ × ℝ × ℝ := ((i : ℝ) / K, i, (K : ℝ) - i)

lemma mid_mem {K i : ℕ} (hi : 1 ≤ i) (hiK : i < K) : mid K i ∈ box := by
  have h1 : (0 : ℝ) < i := Nat.cast_pos.mpr hi
  have h2 : (i : ℝ) < K := Nat.cast_lt.mpr hiK
  exact ⟨div_pos h1 (h1.trans h2), (div_lt_one (h1.trans h2)).mpr h2, h1, sub_pos.mpr h2⟩

lemma limit_top {K i : ℕ} (hi : 1 ≤ i) (hiK : i < K) {q : ℝ × ℝ × ℝ} (hq : q ∈ box) (hne : q ≠ mid K i) :
    limitLik K i q < limitLik K i (mid K i) := by
  have h1 : (0 : ℝ) < i := Nat.cast_pos.mpr hi
  have h2 : (0 : ℝ) < K - i := sub_pos.mpr (Nat.cast_lt.mpr hiK)
  rw [limitLik_eq hi hiK hq, limitLik_eq hi hiK (mid_mem hi hiK)]
  obtain ⟨a1, a2, a3, a4⟩ := hq
  have e : (i : ℝ) / K = i / (i + (K - i)) := by rw [add_sub_cancel]
  simp only [mid, e]
  obtain ⟨b1, c1⟩ := weight_top h1 h2 a1 a2
  obtain ⟨b2, c2⟩ := rate_top h1 a3
  obtain ⟨b3, c3⟩ := rate_top h2 a4
  by_cases n1 : q.1 = i / (i + (K - i) : ℝ)
  · by_cases n2 : q.2.1 = i
    · have n3 : q.2.2 ≠ (K : ℝ) - i := fun n3 => hne (by rw [mid, e]; exact Prod.ext n1 (Prod.ext n2 n3))
      have := c3 n3; linarith
    · have := c2 n2; linarith
  · have := c1 n1; linarith

/-! ## The limit -/

/-- The log-likelihood in the scaled rates, without what does not depend on them. -/
noncomputable def scaled (K i : ℕ) (Ω : ℝ) (q : ℝ × ℝ × ℝ) : ℝ :=
  twoLik (fun j => Ω ^ j) K q.1 (q.2.2 / Ω ^ K) (q.2.1 / Ω ^ i) +
    ∑ j ∈ Finset.Icc 1 K, if j ≤ i then log (Ω ^ i) else log (Ω ^ K)

lemma ratio_zero {m k : ℕ} (h : m < k) : Tendsto (fun Ω : ℝ => Ω ^ m / Ω ^ k) atTop (𝓝 0) := tendsto_pow_div_pow_atTop_zero h

lemma ratio_lim (m k : ℕ) (h : m ≤ k) : Tendsto (fun Ω : ℝ => Ω ^ m / Ω ^ k) atTop (𝓝 (if m = k then 1 else 0)) := by
  rcases h.eq_or_lt with rfl | h
  · simp only [ite_true]
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with Ω hΩ
    exact (div_self (pow_pos hΩ m).ne').symm
  · rw [ite_eq_right h.ne]; exact ratio_zero h

lemma scaled_lim {K i : ℕ} (hiK : i < K) {q : ℝ × ℝ × ℝ} (hq : q ∈ box) :
    Tendsto (fun z : ℝ × (ℝ × ℝ × ℝ) => scaled K i z.1 z.2) (atTop ×ˢ 𝓝 q) (𝓝 (limitLik K i q)) := by
  obtain ⟨h1, h2, h3, h4⟩ := hq
  have h2 : 0 < 1 - q.1 := sub_pos.mpr h2
  have tw : Tendsto (fun z : ℝ × (ℝ × ℝ × ℝ) => z.2.1) (atTop ×ˢ 𝓝 q) (𝓝 q.1) := (continuous_fst.tendsto q).comp tendsto_snd
  have tp : Tendsto (fun z : ℝ × (ℝ × ℝ × ℝ) => z.2.2.1) (atTop ×ˢ 𝓝 q) (𝓝 q.2.1) := (continuous_snd.fst.tendsto q).comp tendsto_snd
  have tt : Tendsto (fun z : ℝ × (ℝ × ℝ × ℝ) => z.2.2.2) (atTop ×ˢ 𝓝 q) (𝓝 q.2.2) := (continuous_snd.snd.tendsto q).comp tendsto_snd
  have r (m k : ℕ) (h : m ≤ k) : Tendsto (fun z : ℝ × (ℝ × ℝ × ℝ) => z.1 ^ m / z.1 ^ k) (atTop ×ˢ 𝓝 q) (𝓝 (if m = k then 1 else 0)) :=
    (ratio_lim m k h).comp tendsto_fst
  have hΩ : ∀ᶠ z : ℝ × (ℝ × ℝ × ℝ) in atTop ×ˢ 𝓝 q, 1 < z.1 := tendsto_fst.eventually (eventually_gt_atTop 1)
  have pos : ∀ᶠ z : ℝ × (ℝ × ℝ × ℝ) in atTop ×ˢ 𝓝 q, z.2 ∈ box :=
    tendsto_snd.eventually (isOpen_box.mem_nhds ⟨h1, sub_pos.mp h2, h3, h4⟩)
  simp only [scaled, twoLik, ← Finset.sum_add_distrib]
  refine tendsto_finsetSum _ fun j hj => ?_
  obtain ⟨hj1, hjK⟩ := Finset.mem_Icc.mp hj
  by_cases hji : j ≤ i
  · -- the second part explains this failure
    simp only [ite_eq_left hji]
    have lim : Tendsto (fun z : ℝ × (ℝ × ℝ × ℝ) => (1 - z.2.1) * (z.2.2.2 * (z.1 ^ i / z.1 ^ K) * exp (-(z.2.2.2 * (z.1 ^ j / z.1 ^ K)))) +
        z.2.1 * (z.2.2.1 * exp (-(z.2.2.1 * (z.1 ^ j / z.1 ^ i))))) (atTop ×ˢ 𝓝 q)
        (𝓝 ((1 - q.1) * (q.2.2 * 0 * exp (-(q.2.2 * 0))) + q.1 * (q.2.1 * exp (-(q.2.1 * if j = i then 1 else 0))))) := by
      have r1 := r i K hiK.le
      have r2 := r j K hjK
      rw [ite_eq_right hiK.ne] at r1
      rw [ite_eq_right (by omega : ¬j = K)] at r2
      exact ((tw.const_sub 1).mul ((tt.mul r1).mul (continuous_exp.tendsto _ |>.comp (tt.mul r2).neg))).add
        (tw.mul (tp.mul (continuous_exp.tendsto _ |>.comp (tp.mul (r j i hji)).neg)))
    have e : (1 - q.1) * (q.2.2 * 0 * exp (-(q.2.2 * 0))) + q.1 * (q.2.1 * exp (-(q.2.1 * if j = i then 1 else 0))) =
        q.1 * q.2.1 * exp (-(if j = i then q.2.1 else 0)) := by
      have : (q.2.1 * if j = i then (1 : ℝ) else 0) = if j = i then q.2.1 else 0 := by split_ifs <;> ring
      rw [this]; ring
    rw [e] at lim
    refine (lim.log (by positivity)).congr' ?_
    filter_upwards [hΩ, pos] with z hz ⟨p1, p2, p3, p4⟩
    have hz0 : 0 < z.1 := one_pos.trans hz
    have hi0 := pow_pos hz0 i
    have hK0 := pow_pos hz0 K
    have p2 : 0 < 1 - z.2.1 := sub_pos.mpr p2
    rw [← log_mul (by positivity) hi0.ne']
    congr 1
    rw [show z.2.2.2 / z.1 ^ K * z.1 ^ j = z.2.2.2 * (z.1 ^ j / z.1 ^ K) by ring, show z.2.2.1 / z.1 ^ i * z.1 ^ j = z.2.2.1 * (z.1 ^ j / z.1 ^ i) by ring]
    field_simp
  · -- the first part explains it
    push Not at hji
    simp only [ite_eq_right (not_le.mpr hji)]
    -- the second part's share of the density
    have small : Tendsto (fun z : ℝ × (ℝ × ℝ × ℝ) => z.1 ^ (K - i) * exp (-(z.2.2.1 * z.1 ^ (j - i)))) (atTop ×ˢ 𝓝 q) (𝓝 0) := by
      have b1 : Tendsto (fun Ω : ℝ => Ω ^ (K - i) * exp (-(q.2.1 / 2) * Ω)) atTop (𝓝 0) := by
        simpa using tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero ((K - i : ℕ) : ℝ) (q.2.1 / 2) (half_pos h3)
      have near : ∀ᶠ z : ℝ × (ℝ × ℝ × ℝ) in atTop ×ˢ 𝓝 q, q.2.1 / 2 < z.2.2.1 := tp.eventually (lt_mem_nhds (half_lt_self h3))
      refine squeeze_zero' ?_ ?_ (b1.comp tendsto_fst)
      · filter_upwards [hΩ] with z hz
        have : 0 < z.1 := one_pos.trans hz
        positivity
      · filter_upwards [hΩ, near] with z hz hp
        have hz0 : 0 < z.1 := one_pos.trans hz
        refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (pow_pos hz0 _).le
        have g1 : z.1 ≤ z.1 ^ (j - i) := le_self_pow₀ hz.le (by omega)
        have g2 := mul_le_mul hp.le g1 hz0.le (by linarith)
        linarith
    have lim : Tendsto (fun z : ℝ × (ℝ × ℝ × ℝ) => (1 - z.2.1) * (z.2.2.2 * exp (-(z.2.2.2 * (z.1 ^ j / z.1 ^ K)))) +
        z.2.1 * (z.2.2.1 * (z.1 ^ (K - i) * exp (-(z.2.2.1 * z.1 ^ (j - i)))))) (atTop ×ˢ 𝓝 q)
        (𝓝 ((1 - q.1) * (q.2.2 * exp (-(q.2.2 * if j = K then 1 else 0))) + q.1 * (q.2.1 * 0))) :=
      ((tw.const_sub 1).mul (tt.mul (continuous_exp.tendsto _ |>.comp (tt.mul (r j K hjK)).neg))).add (tw.mul (tp.mul small))
    have e : (1 - q.1) * (q.2.2 * exp (-(q.2.2 * if j = K then 1 else 0))) + q.1 * (q.2.1 * 0) =
        (1 - q.1) * q.2.2 * exp (-(if j = K then q.2.2 else 0)) := by
      have : (q.2.2 * if j = K then (1 : ℝ) else 0) = if j = K then q.2.2 else 0 := by split_ifs <;> ring
      rw [this]; ring
    rw [e] at lim
    refine (lim.log (by positivity)).congr' ?_
    filter_upwards [hΩ, pos] with z hz ⟨p1, p2, p3, p4⟩
    have hz0 : 0 < z.1 := one_pos.trans hz
    have hi0 := pow_pos hz0 i
    have hK0 := pow_pos hz0 K
    have p2 : 0 < 1 - z.2.1 := sub_pos.mpr p2
    rw [← log_mul (by positivity) hK0.ne']
    congr 1
    have f1 : z.1 ^ K = z.1 ^ (K - i) * z.1 ^ i := by rw [← pow_add]; congr 1; omega
    have f2 : z.1 ^ j = z.1 ^ (j - i) * z.1 ^ i := by rw [← pow_add]; congr 1; omega
    rw [show z.2.2.2 / z.1 ^ K * z.1 ^ j = z.2.2.2 * (z.1 ^ j / z.1 ^ K) by ring,
      show z.2.2.1 / z.1 ^ i * z.1 ^ j = z.2.2.1 * z.1 ^ (j - i) by rw [f2]; field_simp]
    have f3 : z.2.2.1 / z.1 ^ i * z.1 ^ K = z.2.2.1 * z.1 ^ (K - i) := by rw [f1]; field_simp
    have f4 : z.2.2.2 / z.1 ^ K * z.1 ^ K = z.2.2.2 := by field_simp
    linear_combination -((1 - z.2.1) * exp (-(z.2.2.2 * (z.1 ^ j / z.1 ^ K)))) * f4 - z.2.1 * exp (-(z.2.2.1 * z.1 ^ (j - i))) * f3

end Surpyval.OffsetsMixturesTwoParts
