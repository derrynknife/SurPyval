import SurpyvalProofs.OffsetsMixturesStable

/-!
# Many peaks with an offset: one more failure, one more peak

For Theorems 6, 7 and 7a of `docs/proofs/offsets_mixtures.rst`, for any law `L` with the four properties of `Bends`. If the best
log-likelihood of exact failures goes low, high, low, ... `K` times and is on its way up again before the first failure, then a
few more failures put on the way up give data on which it does so `K + 1` times (`one_more`).
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesZigzag

open OffsetsMixturesProfile OffsetsMixturesStable FirstPageRows

variable {L : FirstPageLaw.Law} {β₀ x₁ : ℝ} {D : List (ℝ × ℝ)}

/-- What is asked of the law. `β₀` is a number (1 for a Weibull and a LogLogistic, 0 for a LogNormal): where the best shape is
`β₀` or less, the best log-likelihood rises with the offset; and where it is more, a few more failures at the offset make a dip
just before it. -/
structure Bends (L : FirstPageLaw.Law) (β₀ : ℝ) : Prop where
  smooth : Continuous L.h'
  dip : ∀ q ∈ half, ¬β₀ < q.2 → ∀ z, L.h' z * q.2 < 1
  push : ∀ (x₁ : ℝ) (D : List (ℝ × ℝ)) (x : ℝ), Sample x₁ D → x < x₁ → β₀ < (best L D x).2 → ∃ c < prof L D x, ∀ η : ℝ, 0 < η →
    ∀ᶠ r in 𝓝[>] (0 : ℝ), ∃ l ∈ Ioo (x - η) x, prof L ((x, r) :: D) l < c ∧ β₀ < (best L ((x, r) :: D) l).2
  climb : ∀ (x₁ : ℝ) (D : List (ℝ × ℝ)), Sample x₁ D → ∀ l < x₁, ∀ C, ∃ γ ∈ Ioo l x₁, C < prof L D γ

/-! ## The slope in the offset, for exact failures -/

/-- The slope of what one failure adds, in the offset. -/
noncomputable def oneSlope (L : FirstPageLaw.Law) (x γ : ℝ) (q : ℝ × ℝ) : ℝ := (1 - L.h' (q.2 * log (x - γ) - q.1) * q.2) / (x - γ)

noncomputable def exactSlope (L : FirstPageLaw.Law) (D : List (ℝ × ℝ)) (γ : ℝ) (q : ℝ × ℝ) : ℝ :=
  (D.map fun p => p.2 * oneSlope L p.1 γ q).sum

lemma one_slope {x γ : ℝ} (hγ : γ < x) (q : ℝ × ℝ) : HasDerivAt (fun γ => one L x γ q) (oneSlope L x γ q) γ := by
  have h0 : x - γ ≠ 0 := by linarith
  have h1 : HasDerivAt (fun γ => log (x - γ)) (-(1 / (x - γ))) γ :=
    (((hasDerivAt_id γ).const_sub x).log h0).congr_deriv (by simp only [id]; ring)
  refine ((((L.slope _).comp γ ((h1.const_mul q.2).sub_const q.1)).const_add (log q.2)).sub h1).congr_deriv ?_
  unfold oneSlope; ring

lemma exact_slope (hf : ∀ p ∈ D, x₁ ≤ p.1) {γ : ℝ} (hγ : γ < x₁) (q : ℝ × ℝ) :
    HasDerivAt (fun γ => exact L D γ q) (exactSlope L D γ q) γ := by
  simp only [exact_sum]
  unfold exactSlope
  induction D with
  | nil => simpa using hasDerivAt_const γ (0 : ℝ)
  | cons p D ih =>
    simp only [List.map_cons, List.sum_cons]
    exact ((one_slope (hγ.trans_le (hf p List.mem_cons_self)) q).const_mul p.2).add (ih fun p' hp' => hf p' (List.mem_cons_of_mem _ hp'))

lemma oneSlope_continuous (hs : Continuous L.h') {x : ℝ} (hx : x₁ ≤ x) :
    ContinuousOn (fun z : ℝ × (ℝ × ℝ) => oneSlope L x z.1 z.2) (Iio x₁ ×ˢ half) := by
  have h0 : ∀ z ∈ Iio x₁ ×ˢ half, x - z.1 ≠ 0 := fun z hz => by
    have h1 : z.1 < x₁ := hz.1
    linarith
  have h2 : ContinuousOn (fun z : ℝ × (ℝ × ℝ) => x - z.1) (Iio x₁ ×ˢ half) := by fun_prop
  have h3 : ContinuousOn (fun z : ℝ × (ℝ × ℝ) => z.2.2 * log (x - z.1) - z.2.1) (Iio x₁ ×ˢ half) :=
    ((by fun_prop : ContinuousOn (fun z : ℝ × (ℝ × ℝ) => z.2.2) _).mul (h2.log h0)).sub (by fun_prop)
  exact (continuousOn_const.sub ((hs.comp_continuousOn h3).mul (by fun_prop))).div h2 h0

lemma exactSlope_continuous (hs : Continuous L.h') (hf : ∀ p ∈ D, x₁ ≤ p.1) :
    ContinuousOn (fun z : ℝ × (ℝ × ℝ) => exactSlope L D z.1 z.2) (Iio x₁ ×ˢ half) :=
  continuousOn_list_sum D fun p hp => continuousOn_const.mul (oneSlope_continuous hs (hf p hp))

/-- Where the best shape is `β₀` or less the best log-likelihood has a slope above 0. -/
lemma rises_below (hL : Bends L β₀) (h : Sample x₁ D) {γ : ℝ} (hγ : γ < x₁) (hb : ¬β₀ < (best L D γ).2) :
    ∃ s, 0 < s ∧ HasDerivAt (prof L D) s γ := by
  refine ⟨exactSlope L D γ (best L D γ), ?_, offset_profile_value_slope isOpen_Iio isOpen_half (fun γ hγ q _ => exact_slope h.first hγ q)
    (exactSlope_continuous hL.smooth h.first) (best_spec L h) (best_continuous L h) hγ⟩
  have hq := (best_spec L h γ hγ).1
  obtain ⟨p₀, hp₀, -⟩ := h.isAge
  have pos (p : ℝ × ℝ) (hp : p ∈ D) : 0 < p.2 * oneSlope L p.1 γ (best L D γ) := by
    have h1 := h.first p hp
    exact mul_pos (h.pos p hp) (div_pos (sub_pos.mpr (hL.dip _ hq hb _)) (by linarith))
  have hne : D ≠ [] := List.ne_nil_of_mem hp₀
  unfold exactSlope
  refine List.sum_pos _ (fun y hy => ?_) (by simpa using hne)
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hy
  exact pos p hp

/-- From a place `l` with a good shape there is a last lowest place at or after it, still with a good shape, and right after
it the way up. -/
lemma last_low (hL : Bends L β₀) (h : Sample x₁ D) {l : ℝ} (hl : l < x₁) (hb : β₀ < (best L D l).2) :
    ∃ c ∈ Ico l x₁, prof L D c ≤ prof L D l ∧ ∃ x ∈ Ioo c x₁, prof L D c < prof L D x ∧ β₀ < (best L D x).2 := by
  obtain ⟨y, hy, hhigh⟩ := hL.climb x₁ D h l hl (prof L D l)
  have hsub : Icc l y ⊆ Iio x₁ := fun t ht => lt_of_le_of_lt ht.2 hy.2
  have hc := (prof_continuous L h).mono hsub
  have ml : l ∈ Icc l y := left_mem_Icc.mpr hy.1.le
  obtain ⟨c₀, hc₀, hmin⟩ := isCompact_Icc.exists_isMinOn ⟨l, ml⟩ hc
  -- the last of the lowest places
  have hK : IsCompact (Icc l y ∩ prof L D ⁻¹' {prof L D c₀}) :=
    isCompact_Icc.of_isClosed_subset (hc.preimage_isClosed_of_isClosed isClosed_Icc isClosed_singleton) inter_subset_left
  obtain ⟨c, ⟨hcI, hcv⟩, hlast⟩ := hK.exists_isGreatest ⟨c₀, hc₀, rfl⟩
  have hcv : prof L D c = prof L D c₀ := hcv
  have hlow : ∀ t ∈ Icc l y, prof L D c ≤ prof L D t := fun t ht => hcv.trans_le (hmin ht)
  have hcy : c < y := by
    refine lt_of_le_of_ne hcI.2 fun he => ?_
    have h1 := hlow l ml; rw [he] at h1; exact absurd hhigh (not_lt.mpr h1)
  have hcx := hsub hcI
  have hgood : β₀ < (best L D c).2 := by
    rcases hcI.1.eq_or_lt with he | hlc
    · rw [← he]; exact hb
    · by_contra hn
      obtain ⟨s, hs, hd⟩ := rises_below hL h hcx hn
      have hloc : IsLocalMin (prof L D) c := by
        filter_upwards [Ioo_mem_nhds hlc hcy] with t ht using hlow t (Ioo_subset_Icc_self ht)
      exact hs.ne' (hloc.hasDerivAt_eq_zero hd)
  refine ⟨c, ⟨hcI.1, hcx⟩, hlow l ml, ?_⟩
  have hnear : ∀ᶠ t in 𝓝[>] c, β₀ < (best L D t).2 := by
    have : ContinuousAt (fun t => (best L D t).2) c := continuous_snd.continuousAt.comp ((best_continuous L h).continuousAt (Iio_mem_nhds hcx))
    exact (this.tendsto.mono_left nhdsWithin_le_nhds).eventually (lt_mem_nhds hgood)
  obtain ⟨t, ht1, ht2⟩ := (hnear.and (Ioo_mem_nhdsGT hcy)).exists
  refine ⟨t, ⟨ht2.1, ht2.2.trans hy.2⟩, lt_of_le_of_ne (hlow t ⟨hcI.1.trans ht2.1.le, ht2.2.le⟩) fun he => ?_, ht1⟩
  exact absurd (hlast ⟨⟨hcI.1.trans ht2.1.le, ht2.2.le⟩, he.symm.trans hcv⟩) (not_le.mpr ht2.1)

/-! ## The zigzag -/

/-- The best log-likelihood is low at `l j`, high at `m j` and low again at `l (j + 1)`, for each `j < K`; and after `l K` there
is a place that is higher and has a good shape. -/
def Zigzag (L : FirstPageLaw.Law) (β₀ x₁ : ℝ) (D : List (ℝ × ℝ)) (K : ℕ) : Prop :=
  ∃ l m : ℕ → ℝ, (∀ j < K, l j < m j ∧ m j < l (j + 1) ∧ prof L D (l j) < prof L D (m j) ∧ prof L D (l (j + 1)) < prof L D (m j)) ∧
    l K < x₁ ∧ ∃ x ∈ Ioo (l K) x₁, prof L D (l K) < prof L D x ∧ β₀ < (best L D x).2

lemma zig_order {l m : ℕ → ℝ} {K : ℕ} (h : ∀ j < K, l j < m j ∧ m j < l (j + 1)) : ∀ j ≤ K, l j ≤ l K := by
  intro j hj
  induction K, hj using Nat.le_induction with
  | base => exact le_rfl
  | succ K hK ih =>
    exact (ih fun j hj => h j (hj.trans (Nat.lt_succ_self K))).trans (by have := h K (Nat.lt_succ_self K); linarith)

/-- A few more failures on the way up: one more peak. -/
theorem one_more (hL : Bends L β₀) (h : Sample x₁ D) {K : ℕ} (hZ : Zigzag L β₀ x₁ D K) :
    ∃ x < x₁, ∃ r > 0, Zigzag L β₀ x ((x, r) :: D) (K + 1) := by
  obtain ⟨l, m, hz, hlK, x, hx, hup, hb⟩ := hZ
  obtain ⟨c, hc, hpush⟩ := hL.push x₁ D x h hx.2 hb
  have ord := zig_order (K := K) fun j hj => ⟨(hz j hj).1, (hz j hj).2.1⟩
  -- a high place just before `x`
  obtain ⟨M, hM1, hM2⟩ := exists_between (max_lt hc hup)
  have hnear : ∀ᶠ t in 𝓝[<] x, M < prof L D t := by
    have := (prof_continuous L h).continuousAt (Iio_mem_nhds hx.2)
    exact (this.tendsto.mono_left nhdsWithin_le_nhds).eventually (lt_mem_nhds hM2)
  obtain ⟨y, hy1, hy2⟩ := (hnear.and (Ioo_mem_nhdsLT hx.1)).exists
  have hcM : c < M := (le_max_left _ _).trans_lt hM1
  have hlM : prof L D (l K) < M := (le_max_right _ _).trans_lt hM1
  -- the old lows and highs stay as they are
  have old : ∀ᶠ r in 𝓝[>] (0 : ℝ), ∀ j ∈ Finset.range K, prof L ((x, r) :: D) (l j) < prof L ((x, r) :: D) (m j) ∧
      prof L ((x, r) :: D) (l (j + 1)) < prof L ((x, r) :: D) (m j) := by
    refine (Finset.eventually_all _).mpr fun j hj => ?_
    have hj := Finset.mem_range.mp hj
    obtain ⟨a1, a2, a3, a4⟩ := hz j hj
    have p2 : l (j + 1) < x := (ord (j + 1) hj).trans_lt hx.1
    have p1 : m j < x := a2.trans p2
    have p0 : l j < x := a1.trans p1
    obtain ⟨u, hu1, hu2⟩ := exists_between (max_lt a3 a4)
    filter_upwards [prof_persists L h hx.2 p0 (sub_one_lt _) ((le_max_left _ _).trans_lt hu1),
      prof_persists L h hx.2 p2 (sub_one_lt _) ((le_max_right _ _).trans_lt hu1),
      prof_persists L h hx.2 p1 hu2 (lt_add_one _)] with r b1 b2 b3
    exact ⟨b1.2.trans b3.1, b2.2.trans b3.1⟩
  have hK : ∀ᶠ r in 𝓝[>] (0 : ℝ), prof L ((x, r) :: D) (l K) < M := by
    filter_upwards [prof_persists L h hx.2 hx.1 (sub_one_lt _) hlM] with r hr using hr.2
  have hy : ∀ᶠ r in 𝓝[>] (0 : ℝ), M < prof L ((x, r) :: D) y := by
    filter_upwards [prof_persists L h hx.2 hy2.2 hy1 (lt_add_one _)] with r hr using hr.1
  obtain ⟨r, a1, a2, a3, ⟨l', hl', a4, a5⟩, hr⟩ :=
    (old.and (hK.and (hy.and ((hpush (x - y) (sub_pos.mpr hy2.2)).and self_mem_nhdsWithin)))).exists
  have hr : 0 < r := hr
  have hS := h.cons hx.2 hr
  obtain ⟨c', hc', hle, hnext⟩ := last_low hL hS hl'.2 a5
  refine ⟨x, hx.2, r, hr, fun j => if j ≤ K then l j else c', fun j => if j < K then m j else y, ?_, ?_, ?_⟩
  · intro j hj
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
    · have h1 : j ≤ K := hj.le
      have h2 : j + 1 ≤ K := hj
      simp only [h1, h2, hj, ite_true]
      have := a1 j (Finset.mem_range.mpr hj)
      exact ⟨(hz j hj).1, (hz j hj).2.1, this.1, this.2⟩
    · have h2 : ¬j + 1 ≤ j := by omega
      simp only [le_refl, h2, lt_irrefl, ite_true, ite_false]
      have : y < l' := by have := hl'.1; linarith
      exact ⟨hy2.1, this.trans_le hc'.1, a2.trans a3, (hle.trans_lt a4).trans (hcM.trans a3)⟩
  · have h2 : ¬K + 1 ≤ K := by omega
    simp only [h2, ite_false]; exact hc'.2
  · have h2 : ¬K + 1 ≤ K := by omega
    simp only [h2, ite_false]; exact hnext

/-- A start: data and an offset with a good shape. -/
theorem first_low (hL : Bends L β₀) (h : Sample x₁ D) {x : ℝ} (hx : x < x₁) (hb : β₀ < (best L D x).2) :
    ∃ r > 0, Zigzag L β₀ x ((x, r) :: D) 0 := by
  obtain ⟨c, -, hpush⟩ := hL.push x₁ D x h hx hb
  obtain ⟨r, ⟨l, hl, -, h2⟩, hr⟩ := ((hpush 1 one_pos).and self_mem_nhdsWithin).exists
  have hr : 0 < r := hr
  obtain ⟨c', hc', -, hnext⟩ := last_low hL (h.cons hx hr) hl.2 h2
  exact ⟨r, hr, fun _ => c', fun _ => 0, fun j hj => absurd hj (Nat.not_lt_zero j), hc'.2, hnext⟩

/-- A zigzag has a peak between any two of its lows: a local maximum of the log-likelihood in the offset and both parameters. -/
theorem peaks_of_zigzag (h : Sample x₁ D) {K : ℕ} (hZ : Zigzag L β₀ x₁ D K) :
    ∃ γ : ℕ → ℝ, (∀ i < K, ∀ j < K, i < j → γ i < γ j) ∧ ∀ j < K, γ j < x₁ ∧ best L D (γ j) ∈ half ∧
      IsLocalMax (fun z : ℝ × (ℝ × ℝ) => exact L D z.1 z.2) (γ j, best L D (γ j)) := by
  obtain ⟨l, m, hz, hlK, -⟩ := hZ
  have ord := zig_order (K := K) fun j hj => ⟨(hz j hj).1, (hz j hj).2.1⟩
  have key : ∀ j, ∃ γ, j < K → γ ∈ Ioo (l j) (l (j + 1)) ∧ γ < x₁ ∧
      IsLocalMax (fun z : ℝ × (ℝ × ℝ) => exact L D z.1 z.2) (γ, best L D γ) := by
    intro j
    by_cases hj : j < K
    · obtain ⟨a1, a2, a3, a4⟩ := hz j hj
      have hsub : Icc (l j) (l (j + 1)) ⊆ Iio x₁ := fun t ht => (ht.2.trans (ord (j + 1) hj)).trans_lt hlK
      have hm : m j ∈ Icc (l j) (l (j + 1)) := ⟨a1.le, a2.le⟩
      obtain ⟨γ, hγ, htop⟩ := isCompact_Icc.exists_isMaxOn ⟨m j, hm⟩ ((prof_continuous L h).mono hsub)
      have h1 : prof L D (m j) ≤ prof L D γ := htop hm
      have hin : γ ∈ Ioo (l j) (l (j + 1)) :=
        ⟨lt_of_le_of_ne hγ.1 fun he => by rw [← he] at h1; linarith, lt_of_le_of_ne hγ.2 fun he => by rw [he] at h1; linarith⟩
      exact ⟨γ, fun _ => ⟨hin, hsub hγ, peak_of_profile isOpen_half (best_spec L h) (Ioo_subset_Icc_self.trans hsub) hin
        fun x hx => htop (Ioo_subset_Icc_self hx)⟩⟩
    · exact ⟨0, fun hc => absurd hc hj⟩
  choose γ hγ using key
  refine ⟨γ, fun i hi j hj hij => ?_, fun j hj => ⟨(hγ j hj).2.1, (best_spec L h _ (hγ j hj).2.1).1, (hγ j hj).2.2⟩⟩
  have h1 := (hγ i hi).1.2
  have h2 := (hγ j hj).1.1
  have h3 : l (i + 1) ≤ l j := zig_order (K := j) (fun k hk => ⟨(hz k (hk.trans hj)).1, (hz k (hk.trans hj)).2.1⟩) (i + 1) hij
  linarith

end Surpyval.OffsetsMixturesZigzag
