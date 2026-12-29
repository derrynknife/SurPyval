import SurpyvalProofs.LargerFamiliesBounded

/-!
Theorem 1 of larger_families.rst: let no age explain every row, and let some row be a failure at a known age or an interval. With `B` the
highest log-likelihood among the limit laws, to which members come as near as one likes, there is a best answer if and only if
some member's log-likelihood is at least `B`.
-/

open Real Set MeasureTheory Filter Topology
open scoped ENNReal
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesDensity Surpyval.GeneralLogConcave Surpyval.LargerFamiliesBounded

namespace Surpyval.LargerFamiliesLimits

/-! ## The likelihood of any law -/

/-- `c` is not above the density of the law `μ` next to `y`: as near to `y` as one likes there is a stretch whose chance over its length is
as near to `c` as one likes, or higher. -/
def NotAbove (μ : Measure ℝ) (y c : ℝ) : Prop :=
  ∀ e > 0, ∃ a b, y - e < a ∧ a < b ∧ b < y + e ∧ (c - e) * (b - a) ≤ μ.real (Icc a b)

/-- The density of a law at `y`; where it jumps, its higher side. -/
noncomputable def higher (μ : Measure ℝ) (y : ℝ) : ℝ := sSup {c | NotAbove μ y c}

/-- What is known has this density or chance under the law `μ`. -/
noncomputable def limLik (μ : Measure ℝ) (k : Known) : ℝ :=
  match k with
  | .failedAt y => higher μ y
  | other => μ.real other.range

/-- The log-likelihood of the data under the law `μ` of the log of the age, a density that jumps counted at its higher side. -/
noncomputable def limLogLik (rows : List Row) (μ : Measure ℝ) : ℝ :=
  (rows.map fun row => row.n * log (limLik μ row.known)).sum

/-- The law with the density `g`. -/
noncomputable def lawOf (g : ℝ → ℝ) : Measure ℝ := volume.withDensity fun y => ENNReal.ofReal (g y)

variable {g : ℝ → ℝ} {t : ℝ}

lemma lawOf_real (hg : ∀ y, 0 < g y) (hi : Integrable g) {S : Set ℝ} (hS : MeasurableSet S) :
    (lawOf g).real S = ∫ y in S, g y := by
  rw [Measure.real, lawOf, withDensity_apply _ hS, ← ofReal_integral_eq_lintegral_ofReal hi.integrableOn (.of_forall fun y => (hg y).le),
    ENNReal.toReal_ofReal (integral_nonneg fun y => (hg y).le)]

lemma lawOf_prob (hg : ∀ y, 0 < g y) (hi : Integrable g) (h1 : ∫ y, g y = 1) : IsProbabilityMeasure (lawOf g) :=
  ⟨by rw [lawOf, withDensity_apply _ MeasurableSet.univ, setLIntegral_univ,
    ← ofReal_integral_eq_lintegral_ofReal hi (.of_forall fun y => (hg y).le), h1, ENNReal.ofReal_one]⟩

variable {M : Set (ℝ → ℝ)}

/-- The law of a member. -/
noncomputable def lawIn (hM : Laws M) (g : M) : ProbabilityMeasure ℝ :=
  ⟨lawOf g.1, lawOf_prob (hM.pos _ g.2) (hM.integrable _ g.2) (hM.one _ g.2)⟩

/-- A *limit law* of the family: the limit of members, not a member, and not a single point. -/
def IsLimitLaw (hM : Laws M) (μ : ProbabilityMeasure ℝ) : Prop :=
  (∃ s : ℕ → M, Tendsto (fun n => lawIn hM (s n)) atTop (𝓝 μ)) ∧ (∀ g ∈ M, (μ : Measure ℝ) ≠ lawOf g) ∧
    ∀ y, (μ : Measure ℝ) ≠ Measure.dirac y

/-- The data are possible under the law `μ`: no row has the density or the chance 0. (The log of 0 is 0 in Lean, and minus infinity on the
page: the best limit law is looked for among these.) -/
def Possible (rows : List Row) (μ : Measure ℝ) : Prop := ∀ row ∈ rows, 0 < limLik μ row.known

/-- At a member the higher density is its density. -/
lemma higher_member (hg : ∀ y, 0 < g y) (hi : Integrable g) (hc : Continuous g) (y : ℝ) : higher (lawOf g) y = g y := by
  have le : ∀ c, NotAbove (lawOf g) y c → c ≤ g y := by
    intro c hn
    by_contra! hlt
    set e := (c - g y) / 3 with he
    have he0 : 0 < e := by rw [he]; linarith
    obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.1 (hc.continuousAt (x := y)) e he0
    obtain ⟨a, b, ha, hab, hb, hr⟩ := hn (min e δ) (lt_min he0 hδ)
    rw [lawOf_real hg hi measurableSet_Icc] at hr
    have h1 : ∫ z in Icc a b, g z ≤ ∫ _ in Icc a b, (g y + e) := by
      refine setIntegral_mono_on hi.integrableOn (integrableOn_const (by simp)) measurableSet_Icc fun z hz => ?_
      have hz' : dist z y < δ := by
        rw [Real.dist_eq, abs_lt]
        have := min_le_right e δ
        exact ⟨by linarith [hz.1], by linarith [hz.2]⟩
      have := hball hz'
      rw [Real.dist_eq, abs_lt] at this; linarith [this.2]
    rw [setIntegral_const, Real.volume_real_Icc_of_le hab.le, smul_eq_mul] at h1
    have h2 : min e δ ≤ e := min_le_left _ _
    have h3 : (c - min e δ) * (b - a) ≤ (g y + e) * (b - a) := by linarith
    have h4 := le_of_mul_le_mul_right h3 (by linarith)
    rw [he] at h2 h4; linarith
  have mem : NotAbove (lawOf g) y (g y) := by
    intro e he
    obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.1 (hc.continuousAt (x := y)) e he
    set h := min e δ / 2 with hh
    have h0 : 0 < h := by have := lt_min he hδ; rw [hh]; linarith
    have hhe : h < e := by have := min_le_left e δ; have := lt_min he hδ; rw [hh]; linarith
    have hhd : h < δ := by have := min_le_right e δ; have := lt_min he hδ; rw [hh]; linarith
    refine ⟨y, y + h, by linarith, by linarith, by linarith, ?_⟩
    rw [lawOf_real hg hi measurableSet_Icc]
    have h1 : ∫ _ in Icc y (y + h), (g y - e) ≤ ∫ z in Icc y (y + h), g z := by
      refine setIntegral_mono_on (integrableOn_const (by simp)) hi.integrableOn measurableSet_Icc fun z hz => ?_
      have hz' : dist z y < δ := by
        rw [Real.dist_eq, abs_lt]; exact ⟨by linarith [hz.1], by linarith [hz.2]⟩
      have := hball hz'
      rw [Real.dist_eq, abs_lt] at this; linarith [this.1]
    rw [setIntegral_const, Real.volume_real_Icc_of_le (by linarith), smul_eq_mul] at h1
    linarith
  exact le_antisymm (csSup_le ⟨_, mem⟩ le) (le_csSup ⟨g y, le⟩ mem)

/-- At a member this is its log-likelihood. -/
theorem limLogLik_member (hg : ∀ y, 0 < g y) (hi : Integrable g) (hc : Continuous g) (rows : List Row) :
    limLogLik rows (lawOf g) = logLik rows g := by
  refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
  obtain ⟨k, n⟩ := row
  cases k with
  | failedAt y => simp only [limLik, Known.lik, higher_member hg hi hc]
  | running y => simp only [limLik, Known.lik, Known.range, lawOf_real hg hi measurableSet_Ici]
  | failedBy y => simp only [limLik, Known.lik, Known.range, lawOf_real hg hi measurableSet_Iic]
  | failedBetween l r => simp only [limLik, Known.lik, Known.range, lawOf_real hg hi measurableSet_Icc]

/-! ## A density does not drop at once -/

/-- To the right of its peak, where half of the chance is, a density falls no faster than `e^{-4 K (z - t)}` at first. -/
lemma holds_right (h : Peaked g t) {K : ℝ} (hK : g t ≤ K) (half : 1 / 2 ≤ ∫ y in Ioi t, g y) {z : ℝ} (hz : t ≤ z)
    (hzK : z - t ≤ 1 / (4 * K)) : g t * exp (-(4 * K) * (z - t)) ≤ g z := by
  have hM := h.pos t
  have hK0 : 0 < K := hM.trans_le hK
  rcases hz.eq_or_lt with rfl | hz
  · simp
  by_contra! hlt
  have hlog : log (g z) < log (g t) + -(4 * K) * (z - t) := by
    have := log_lt_log (h.pos z) hlt
    rwa [log_mul hM.ne' (exp_pos _).ne', log_exp] at this
  have past : ∀ s ∈ Ioi z, g s ≤ g t * exp (-(4 * K) * (s - t)) := by
    intro s hs
    have hs : z < s := hs
    have hc := h.concave.slope_anti_adjacent (mem_univ t) (mem_univ s) hz hs
    rw [div_le_iff₀ (by linarith)] at hc
    have h1 : (log (g z) - log (g t)) / (z - t) ≤ -(4 * K) := by rw [div_le_iff₀ (by linarith)]; linarith
    have h2 := mul_le_mul_of_nonneg_right h1 (show 0 ≤ s - z by linarith)
    have h3 : log (g s) ≤ log (g t) + -(4 * K) * (s - t) := by nlinarith
    calc g s = exp (log (g s)) := (exp_log (h.pos s)).symm
      _ ≤ _ := exp_le_exp.2 h3
      _ = _ := by rw [exp_add, exp_log hM]
  have hneg : -(4 * K) < 0 := by linarith
  have e : (fun s => g t * exp (-(4 * K) * (s - t))) = fun s => g t * exp (4 * K * t) * exp (-(4 * K) * s) := by
    ext s; rw [mul_assoc, ← exp_add]; congr 2; ring
  have ti : IntegrableOn (fun s => g t * exp (-(4 * K) * (s - t))) (Ioi z) := by
    rw [e]; exact (integrableOn_exp_mul_Ioi hneg z).const_mul _
  have tv : ∫ s in Ioi z, g t * exp (-(4 * K) * (s - t)) = g t * exp (-(4 * K) * (z - t)) / (4 * K) := by
    rw [e, integral_const_mul, integral_exp_mul_Ioi hneg]
    have : exp (-(4 * K) * (z - t)) = exp (4 * K * t) * exp (-(4 * K) * z) := by rw [← exp_add]; congr 1; ring
    rw [this]; field_simp
  have b1 : ∫ s in Ioi z, g s ≤ g t * exp (-(4 * K) * (z - t)) / (4 * K) := by
    rw [← tv]; exact setIntegral_mono_on h.integrable.integrableOn ti measurableSet_Ioi past
  have b2 : ∫ s in Ioc t z, g s ≤ g t * (z - t) := by
    have := setIntegral_mono_on (f := g) (g := fun _ => g t) (s := Ioc t z) h.integrable.integrableOn (integrableOn_const (by simp))
      measurableSet_Ioc fun y _ => h.top y
    rw [setIntegral_const, Real.volume_real_Ioc_of_le hz.le, smul_eq_mul] at this
    linarith
  have split : ∫ s in Ioi t, g s = (∫ s in Ioc t z, g s) + ∫ s in Ioi z, g s := by
    rw [← setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi h.integrable.integrableOn h.integrable.integrableOn,
      Ioc_union_Ioi_eq_Ioi hz.le]
  have c1 : g t * exp (-(4 * K) * (z - t)) / (4 * K) < 1 / 4 := by
    have : exp (-(4 * K) * (z - t)) < 1 := exp_lt_one_iff.2 (mul_neg_of_neg_of_pos hneg (by linarith))
    rw [div_lt_iff₀ (by linarith)]
    nlinarith
  have c2 : g t * (z - t) ≤ 1 / 4 := by
    have := mul_le_mul hK hzK (by linarith) hK0.le
    calc _ ≤ _ := this
      _ = 1 / 4 := by field_simp
  linarith

/-- Next to any age `y` there is a stretch of a given small length where the density is hardly below that at `y`. -/
lemma stretch (h : Peaked g t) {K : ℝ} (hK : g t ≤ K) (y : ℝ) {d : ℝ} (hd : 0 < d) (hdK : d ≤ 1 / (4 * K)) :
    ∃ a ∈ Icc (y - 2 * d) (y + d), ∀ z ∈ Icc a (a + d), g y * exp (-(4 * K) * d) ≤ g z := by
  have hK0 : 0 < K := (h.pos t).trans_le hK
  have he : exp (-(4 * K) * d) ≤ 1 := exp_le_one_iff.2 (by nlinarith)
  have hgy := h.pos y
  have between : ∀ z, z ∈ segment ℝ y t → g y ≤ g z := by
    intro z hz
    have := h.concave.min_le_of_mem_segment (mem_univ y) (mem_univ t) hz
    rw [min_eq_left (log_le_log hgy (h.top y))] at this
    exact (log_le_log_iff hgy (h.pos z)).1 this
  have small : ∀ {z}, g y ≤ g z → g y * exp (-(4 * K) * d) ≤ g z := fun hz => (mul_le_of_le_one_right hgy.le he).trans hz
  rcases le_or_gt (y + d) t with h1 | h1
  · exact ⟨y, ⟨by linarith, by linarith⟩, fun z hz => small (between z (by
      rw [segment_eq_Icc (by linarith)]; exact ⟨hz.1, hz.2.trans h1⟩))⟩
  rcases le_or_gt t (y - d) with h2 | h2
  · exact ⟨y - d, ⟨by linarith, by linarith⟩, fun z hz => small (between z (by
      rw [segment_symm, segment_eq_Icc (by linarith)]; exact ⟨h2.trans hz.1, by linarith [hz.2]⟩))⟩
  have tot : (∫ s in Iic t, g s) + ∫ s in Ioi t, g s = 1 := by
    rw [← h.one, ← integral_add_compl (measurableSet_Iic (a := t)) h.integrable, compl_Iic]
  have down : ∀ {s}, 0 ≤ s → s ≤ d → g y * exp (-(4 * K) * d) ≤ g t * exp (-(4 * K) * s) := fun h0 hs =>
    mul_le_mul (h.top y) (exp_le_exp.2 (by nlinarith)) (exp_pos _).le (h.pos t).le
  rcases le_or_gt (1 / 2) (∫ s in Ioi t, g s) with h3 | h3
  · exact ⟨t, ⟨by linarith, by linarith⟩, fun z hz => (down (by linarith [hz.1]) (by linarith [hz.2])).trans
      (holds_right h hK h3 hz.1 (by linarith [hz.2]))⟩
  · refine ⟨t - d, ⟨by linarith, by linarith⟩, fun z hz => (down (s := t - z) (by linarith [hz.2]) (by linarith [hz.1])).trans ?_⟩
    have half : 1 / 2 ≤ ∫ s in Ioi (-t), g (-s) := by rw [integral_comp_neg_Ioi, neg_neg]; linarith
    have := holds_right h.reversed (by simpa using hK) half (z := -z) (by linarith [hz.2]) (by linarith [hz.1])
    simp only [neg_neg] at this
    rwa [show -z - -t = t - z by ring] at this

/-! ## No limit is less likely than what leads to it -/

/-- A chance that members keep up on a closed set is there in the limit. -/
lemma closed_keeps {μ : ProbabilityMeasure ℝ} {P : ℕ → ProbabilityMeasure ℝ} (hP : Tendsto P atTop (𝓝 μ)) {S : Set ℝ} (hS : IsClosed S)
    {v : ℕ → ℝ} {c : ℝ} (hv : Tendsto v atTop (𝓝 c)) (hle : ∀ n, v n ≤ (P n : Measure ℝ).real S) : c ≤ (μ : Measure ℝ).real S := by
  by_contra! hlt
  obtain ⟨q, hq1, hq2⟩ := exists_between hlt
  have h1 := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto hP hS
  have h2 : ENNReal.ofReal q ≤ atTop.limsup fun n => (P n : Measure ℝ) S := by
    refine le_limsup_of_frequently_le (Eventually.frequently ?_)
    filter_upwards [hv.eventually_const_lt hq2] with n hn
    exact (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).2 (hn.le.trans (hle n))
  have h3 := (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top _ _)).1 (h2.trans h1)
  exact absurd h3 (not_le.2 hq1)

variable {s : ℕ → ℝ → ℝ} {tt : ℕ → ℝ} {μ : ProbabilityMeasure ℝ} {P : ℕ → ProbabilityMeasure ℝ} {K : ℝ}

/-- A limit of densities that are at most `K` gives no stretch more than `K` times its length. -/
lemma chance_le_length (hP : Tendsto P atTop (𝓝 μ)) (hPs : ∀ n, (P n : Measure ℝ) = lawOf (s n))
    (hp : ∀ n, Peaked (s n) (tt n)) (hK : ∀ n, s n (tt n) ≤ K) {a b : ℝ} (hab : a < b) :
    (μ : Measure ℝ).real (Icc a b) ≤ K * (b - a) := by
  have hK0 : 0 < K := ((hp 0).pos _).trans_le (hK 0)
  refine le_of_forall_pos_le_add fun e he => ?_
  set δ := e / (2 * K) with hδ
  have hδ0 : 0 < δ := by positivity
  -- the complement of a wider open stretch is closed
  have h := closed_keeps hP (S := (Ioo (a - δ) (b + δ))ᶜ) isOpen_Ioo.isClosed_compl
    (v := fun _ => 1 - K * (b + δ - (a - δ))) tendsto_const_nhds fun n => by
      rw [probReal_compl_eq_one_sub measurableSet_Ioo, hPs n, lawOf_real (hp n).pos (hp n).integrable measurableSet_Ioo]
      have := setIntegral_mono_on (f := s n) (g := fun _ => K) (s := Ioo (a - δ) (b + δ)) (hp n).integrable.integrableOn
        (integrableOn_const (by simp)) measurableSet_Ioo fun y _ => ((hp n).top y).trans (hK n)
      rw [setIntegral_const, Real.volume_real_Ioo_of_le (by linarith), smul_eq_mul] at this
      linarith
  rw [probReal_compl_eq_one_sub measurableSet_Ioo] at h
  have h1 : (μ : Measure ℝ).real (Icc a b) ≤ (μ : Measure ℝ).real (Ioo (a - δ) (b + δ)) :=
    measureReal_mono fun z hz => ⟨by linarith [hz.1], by linarith [hz.2]⟩
  have h2 : K * (b + δ - (a - δ)) = K * (b - a) + e := by rw [hδ]; field_simp; ring
  linarith

/-- The densities at `y` do not tend to more than the density of the limit there. -/
lemma density_keeps (hP : Tendsto P atTop (𝓝 μ)) (hPs : ∀ n, (P n : Measure ℝ) = lawOf (s n))
    (hp : ∀ n, Peaked (s n) (tt n)) (hK : ∀ n, s n (tt n) ≤ K) {y c : ℝ} (hc : Tendsto (fun n => s n y) atTop (𝓝 c)) :
    c ≤ higher μ y := by
  have hK0 : 0 < K := ((hp 0).pos _).trans_le (hK 0)
  have hc0 : 0 ≤ c := ge_of_tendsto' hc fun n => ((hp n).pos y).le
  refine le_csSup ⟨K, fun c' hc' => ?_⟩ fun e he => ?_
  · refine le_of_forall_pos_le_add fun e he => ?_
    obtain ⟨a, b, -, hab, -, hr⟩ := hc' e he
    have := le_of_mul_le_mul_right (hr.trans (chance_le_length hP hPs hp hK hab)) (by linarith)
    linarith
  -- a short stretch
  have lim : Tendsto (fun d : ℝ => c * exp (-(4 * K) * d) / (1 + 2 * d)) (𝓝[>] 0) (𝓝 c) := by
    have h : ContinuousAt (fun d : ℝ => c * exp (-(4 * K) * d) / (1 + 2 * d)) 0 := by
      have h1 : ContinuousAt (fun d : ℝ => c * exp (-(4 * K) * d)) 0 := by fun_prop
      have h2 : ContinuousAt (fun d : ℝ => 1 + 2 * d) 0 := by fun_prop
      exact h1.div h2 (by norm_num)
    have := h.tendsto
    simp only [mul_zero, exp_zero, mul_one, add_zero, div_one] at this
    exact this.mono_left nhdsWithin_le_nhds
  have ev : ∀ᶠ d in 𝓝[>] (0 : ℝ), d ∈ Ioo 0 (min (min (1 / (4 * K)) (e / 4)) 1) := Ioo_mem_nhdsGT (by positivity)
  obtain ⟨d, hd1, hd2⟩ := ((lim.eventually_const_lt (show c - e < c by linarith)).and ev).exists
  have hd0 : 0 < d := hd2.1
  have hdK : d ≤ 1 / (4 * K) := hd2.2.le.trans ((min_le_left _ _).trans (min_le_left _ _))
  have hde : d < e / 4 := hd2.2.trans_le ((min_le_left _ _).trans (min_le_right _ _))
  have hd1' : d < 1 := hd2.2.trans_le (min_le_right _ _)
  choose a ha haz using fun n => stretch (hp n) (hK n) y hd0 hdK
  obtain ⟨A, hA, φ, hφ, hφa⟩ := isCompact_Icc.tendsto_subseq ha
  set δ := d ^ 2 with hδ
  have hδ0 : 0 < δ := by positivity
  have hδd : δ < d := by rw [hδ]; nlinarith
  refine ⟨A - δ, A + d + δ, by linarith [hA.1], by linarith, by linarith [hA.2], ?_⟩
  -- the chance there
  obtain ⟨n0, hn0⟩ := (hφa.eventually (Metric.ball_mem_nhds A hδ0)).exists_forall_of_atTop
  have key := closed_keeps (hP.comp (hφ.tendsto_atTop.comp (tendsto_add_atTop_nat n0))) (S := Icc (A - δ) (A + d + δ)) isClosed_Icc
    (v := fun n => s (φ (n + n0)) y * exp (-(4 * K) * d) * d) (c := c * exp (-(4 * K) * d) * d)
    (((hc.comp (hφ.tendsto_atTop.comp (tendsto_add_atTop_nat n0))).mul_const _).mul_const _) fun n => by
      have hb := hn0 (n + n0) (Nat.le_add_left _ _)
      rw [Real.dist_eq, abs_lt] at hb
      simp only [Function.comp] at hb ⊢
      set m := φ (n + n0)
      rw [hPs m, lawOf_real (hp m).pos (hp m).integrable measurableSet_Icc]
      have h1 := setIntegral_mono_on (f := fun _ => s m y * exp (-(4 * K) * d)) (g := s m) (s := Icc (a m) (a m + d))
        (integrableOn_const (by simp)) (hp m).integrable.integrableOn measurableSet_Icc (haz m)
      rw [setIntegral_const, Real.volume_real_Icc_of_le (by linarith), smul_eq_mul, add_sub_cancel_left] at h1
      have h2 := chance_le (hp m).pos (hp m).integrable (S := Icc (a m) (a m + d)) (T := Icc (A - δ) (A + d + δ))
        fun z hz => ⟨by linarith [hz.1, hb.1], by linarith [hz.2, hb.2]⟩
      linarith
  refine le_trans ?_ key
  rw [lt_div_iff₀ (by positivity)] at hd1
  have e1 : A + d + δ - (A - δ) = (1 + 2 * d) * d := by rw [hδ]; ring
  rw [e1, ← mul_assoc]
  exact mul_le_mul_of_nonneg_right hd1.le hd0.le

/-! ## Theorem 1 -/

/-- The limit of rows' likelihoods is not above the likelihood of the limit. -/
lemma lik_keeps (hP : Tendsto P atTop (𝓝 μ)) (hPs : ∀ n, (P n : Measure ℝ) = lawOf (s n))
    (hp : ∀ n, Peaked (s n) (tt n)) (hK : ∀ n, s n (tt n) ≤ K) {k : Known} {c : ℝ}
    (hc : Tendsto (fun n => k.lik (s n)) atTop (𝓝 c)) : c ≤ limLik μ k := by
  cases k with
  | failedAt y => exact density_keeps hP hPs hp hK hc
  | running y =>
    exact closed_keeps hP isClosed_Ici hc fun n => by
      rw [hPs n, lawOf_real (hp n).pos (hp n).integrable measurableSet_Ici]; exact le_rfl
  | failedBy y =>
    exact closed_keeps hP isClosed_Iic hc fun n => by
      rw [hPs n, lawOf_real (hp n).pos (hp n).integrable measurableSet_Iic]; exact le_rfl
  | failedBetween l r =>
    exact closed_keeps hP isClosed_Icc hc fun n => by
      rw [hPs n, lawOf_real (hp n).pos (hp n).integrable measurableSet_Icc]; exact le_rfl

/-- The members of `M` with a peak between `m` and `K` at a place within `T` are tight. -/
lemma tight {m T : ℝ} (hm : 0 < m) {S : Set (ProbabilityMeasure ℝ)}
    (hS : ∀ P ∈ S, ∃ g t, Peaked g t ∧ m ≤ g t ∧ |t| ≤ T ∧ (P : Measure ℝ) = lawOf g) : IsCompact (closure S) := by
  refine isCompact_closure_of_isTightMeasureSet (isTightMeasureSet_iff_exists_isCompact_measure_compl_le.2 fun ε hε => ?_)
  -- far enough out
  obtain ⟨δ, hδ0, hδ⟩ : ∃ δ : ℝ, 0 < δ ∧ ENNReal.ofReal δ ≤ ε := by
    rcases eq_or_ne ε ⊤ with rfl | h
    · exact ⟨1, one_pos, le_top⟩
    · exact ⟨ε.toReal, ENNReal.toReal_pos hε.ne' h, by rw [ENNReal.ofReal_toReal h]⟩
  have lim : Tendsto (fun D : ℝ => 4 * exp (-(D * m / 2))) atTop (𝓝 0) := by
    have h1 : Tendsto (fun D : ℝ => D * m / 2) atTop atTop :=
      (tendsto_id.atTop_mul_const hm).atTop_div_const two_pos
    simpa using (tendsto_exp_neg_atTop_nhds_zero.comp h1).const_mul 4
  obtain ⟨D, hD1, hD2⟩ := ((lim.eventually_lt_const hδ0).and (eventually_gt_atTop (2 / m))).exists
  refine ⟨Icc (-(T + D)) (T + D), isCompact_Icc, ?_⟩
  rintro _ ⟨P, hP, rfl⟩
  obtain ⟨g, t, hp, hmt, hT, e⟩ := hS P hP
  have hDg : 2 / g t < D := lt_of_le_of_lt (div_le_div_of_nonneg_left (by norm_num) hm hmt) hD2
  have hD0 : 0 < D := lt_trans (div_pos two_pos hm) hD2
  have h1 := (families_fall_right hp (y := t + D) (by simpa using hDg)).2
  have h2 := (families_fall_left hp (y := t - D) (by simpa using hDg)).2
  simp only [add_sub_cancel_left, sub_sub_cancel] at h1 h2
  have h3 : exp (-(D * g t / 2)) ≤ exp (-(D * m / 2)) := exp_le_exp.2 (by nlinarith)
  have := P.2
  have ht := abs_le.1 hT
  have sub : (Icc (-(T + D)) (T + D))ᶜ ⊆ Iio (t - D) ∪ Ioi (t + D) := by
    intro z hz
    by_contra hn
    simp only [mem_union, mem_Iio, mem_Ioi, not_or, not_lt] at hn
    exact hz ⟨by linarith [hn.1], by linarith [hn.2]⟩
  refine le_trans ?_ hδ
  rw [← ENNReal.ofReal_toReal (measure_ne_top (P : Measure ℝ) _)]
  refine ENNReal.ofReal_le_ofReal ?_
  have h4 : (P : Measure ℝ).real (Icc (-(T + D)) (T + D))ᶜ ≤ (P : Measure ℝ).real (Iio (t - D)) + (P : Measure ℝ).real (Ioi (t + D)) :=
    (measureReal_mono sub).trans (measureReal_union_le _ _)
  rw [e, lawOf_real hp.pos hp.integrable measurableSet_Iio, lawOf_real hp.pos hp.integrable measurableSet_Ioi, ← e] at h4
  show (P : Measure ℝ).real _ ≤ δ
  linarith

/-- The least upper bound of the log-likelihood is not above that of a law, a member or a limit law. -/
theorem exists_limit_of (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hrows : ∃ row, row ∈ rows)
    {g0 : ℝ → ℝ} (hg0 : g0 ∈ M) (hbd : Bounds M rows (logLik rows g0)) :
    ∃ μ : ProbabilityMeasure ℝ, ((∃ g ∈ M, (μ : Measure ℝ) = lawOf g) ∨ IsLimitLaw hM μ) ∧
      Possible rows μ ∧ ∀ f ∈ M, logLik rows f ≤ limLogLik rows μ := by
  set L0 := logLik rows g0 with hL0
  obtain ⟨m, K, T, hm, hK2, hb⟩ := hbd
  have hlogK : 0 ≤ log K := log_nonneg (by linarith)
  -- the least upper bound
  have liks : ∀ g ∈ M, L0 ≤ logLik rows g → ∀ row ∈ rows, row.known.lik g ≤ K := fun g hg hL row _ => by
    obtain ⟨t, hp, -, hgt, -⟩ := hb g hg hL
    exact (lik_le hp _).trans (max_le hgt (by linarith))
  obtain ⟨q0, hq0⟩ := hrows
  have above : BddAbove (logLik rows '' M) := by
    refine ⟨max L0 (total rows * log K + q0.n * log K), ?_⟩
    rintro _ ⟨g, hg, rfl⟩
    rcases le_total L0 (logLik rows g) with hL | hL
    · refine le_max_of_le_right ?_
      have := logLik_le_of_row (hM.pos g hg) (hM.integrable g hg) h (by linarith : 1 ≤ K) (liks g hg hL) hq0
      have h2 := mul_le_mul_of_nonneg_left (log_le_log (lik_pos (hM.pos g hg) (hM.integrable g hg) (h q0 hq0)) (liks g hg hL q0 hq0))
        (h q0 hq0).1.le
      linarith
    · exact le_max_of_le_left hL
  set S := sSup (logLik rows '' M) with hS
  have leS : ∀ f ∈ M, logLik rows f ≤ S := fun f hf => le_csSup above ⟨f, hf, rfl⟩
  -- members that come to it
  have seq : ∀ n : ℕ, ∃ g ∈ M, L0 ≤ logLik rows g ∧ S - 1 / ((n : ℝ) + 1) ≤ logLik rows g := by
    intro n
    have hn : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
    obtain ⟨_, ⟨g, hg, rfl⟩, hlt⟩ := exists_lt_of_lt_csSup (show (logLik rows '' M).Nonempty from ⟨_, g0, hg0, rfl⟩)
      (show S - 1 / ((n : ℝ) + 1) < S by linarith)
    rcases le_total L0 (logLik rows g) with hL | hL
    · exact ⟨g, hg, hL, hlt.le⟩
    · exact ⟨g0, hg0, le_rfl, hlt.le.trans hL⟩
  choose g hgM hgL hgS using seq
  choose t hp hmt hKt hT using fun n => hb (g n) (hgM n) (hgL n)
  have hgto : Tendsto (fun n => logLik rows (g n)) atTop (𝓝 S) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le (g := fun n : ℕ => S - 1 / ((n : ℝ) + 1)) ?_ tendsto_const_nhds hgS fun n => leS _ (hgM n)
    simpa using (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_sub S
  -- their laws converge, some of them
  let Q : ℕ → ProbabilityMeasure ℝ := fun n => lawIn hM ⟨g n, hgM n⟩
  have comp : IsCompact (closure (range Q))   := tight hm (T := T) (by
    rintro _ ⟨n, rfl⟩; exact ⟨g n, t n, hp n, hmt n, hT n, rfl⟩)
  obtain ⟨μ, -, φ, hφ, hμ⟩ := comp.tendsto_subseq fun n => subset_closure (mem_range_self (f := Q) n)
  -- and so do the likelihoods of the rows
  let v : ℕ → Fin rows.length → ℝ := fun n i => (rows.get i).known.lik (g (φ n))
  have vK : ∀ n, v n ∈ Set.pi univ fun _ : Fin rows.length => Icc (0 : ℝ) K := fun n i _ =>
    ⟨(lik_pos (hM.pos _ (hgM _)) (hM.integrable _ (hgM _)) (h _ (List.get_mem _ _))).le, liks _ (hgM _) (hgL _) _ (List.get_mem _ _)⟩
  obtain ⟨V, -, χ, hχ, hV⟩ := (isCompact_univ_pi fun _ : Fin rows.length => isCompact_Icc).tendsto_subseq vK
  have hV := tendsto_pi_nhds.1 hV
  set idx := fun n => φ (χ n) with hidx
  have hidxT : Tendsto idx atTop atTop := hφ.tendsto_atTop.comp hχ.tendsto_atTop
  have hlaw : Tendsto (fun n => Q (idx n)) atTop (𝓝 μ) := hμ.comp hχ.tendsto_atTop
  -- none of them goes to 0
  have Vpos : ∀ i, 0 < V i := by
    intro i
    set row := rows.get i
    have hr : row ∈ rows := List.get_mem _ _
    have hn := (h row hr).1
    refine lt_of_lt_of_le (exp_pos ((L0 - total rows * log K) / row.n)) (ge_of_tendsto' (hV i) fun n => ?_)
    have hpos := lik_pos (hM.pos _ (hgM (idx n))) (hM.integrable _ (hgM (idx n))) (h row hr)
    have e := logLik_le_of_row (hM.pos _ (hgM (idx n))) (hM.integrable _ (hgM (idx n))) h (by linarith : 1 ≤ K)
      (liks _ (hgM _) (hgL _)) hr
    have e2 := hgL (idx n)
    show _ ≤ row.known.lik (g (idx n))
    rw [← exp_log hpos, exp_le_exp, div_le_iff₀ hn]; linarith
  have asSum : ∀ F : Row → ℝ, (rows.map F).sum = ∑ i : Fin rows.length, F (rows.get i) := fun F => by
    rw [← List.sum_ofFn]; congr 1
    conv_lhs => rw [← List.ofFn_get rows]
    rw [List.map_ofFn]; rfl
  have sumto : Tendsto (fun n => logLik rows (g (idx n))) atTop (𝓝 (∑ i : Fin rows.length, (rows.get i).n * log (V i))) := by
    have e : ∀ n, logLik rows (g (idx n)) = ∑ i : Fin rows.length, (rows.get i).n * log ((rows.get i).known.lik (g (idx n))) :=
      fun n => asSum _
    simp only [e]
    exact tendsto_finsetSum _ fun i _ => ((hV i).log (Vpos i).ne').const_mul _
  have hSV := tendsto_nhds_unique (hgto.comp hidxT) sumto
  have keeps : ∀ i, V i ≤ limLik μ (rows.get i).known := fun i =>
    lik_keeps (s := fun n => g (idx n)) (tt := fun n => t (idx n)) hlaw (fun n => rfl) (fun n => hp _) (fun n => hKt _) (hV i)
  have hle : S ≤ limLogLik rows μ := by
    rw [hSV, limLogLik, asSum]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_log (Vpos i) (keeps i)) (h _ (List.get_mem _ _)).1.le
  refine ⟨μ, ?_, fun row hr => ?_, fun f hf => (leS f hf).trans hle⟩
  swap
  · obtain ⟨i, rfl⟩ := List.get_of_mem hr
    exact (Vpos i).trans_le (keeps i)
  by_cases hmem : ∃ g ∈ M, (μ : Measure ℝ) = lawOf g
  · exact Or.inl hmem
  · refine Or.inr ⟨⟨fun n => ⟨g (idx n), hgM _⟩, hlaw⟩, fun f hf e => hmem ⟨f, hf, e⟩, fun y e => ?_⟩
    -- a single point has too much chance in a short stretch
    have hK0 : 0 < K := by linarith
    have hs := chance_le_length (s := fun n => g (idx n)) (tt := fun n => t (idx n)) hlaw (fun n => rfl) (fun n => hp _) (fun n => hKt _)
      (show y - 1 / (4 * K) < y + 1 / (4 * K) by have : 0 < 1 / (4 * K) := by positivity
                                                 linarith)
    have h1 : (Measure.dirac y : Measure ℝ).real (Icc (y - 1 / (4 * K)) (y + 1 / (4 * K))) = 1 := by
      have : y ∈ Icc (y - 1 / (4 * K)) (y + 1 / (4 * K)) := by
        have : 0 < 1 / (4 * K) := by positivity
        exact ⟨by linarith, by linarith⟩
      rw [Measure.real, Measure.dirac_apply' _ measurableSet_Icc, indicator_of_mem this]; simp
    rw [e, h1] at hs
    have h2 : K * (y + 1 / (4 * K) - (y - 1 / (4 * K))) = 1 / 2 := by field_simp; ring
    rw [h2] at hs; norm_num at hs

theorem exists_limit (hc : LogConcaveLaws M) (hM : Laws M) (hne : M.Nonempty) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) (hnear : ∃ row ∈ rows, Near row.known) :
    ∃ μ : ProbabilityMeasure ℝ, ((∃ g ∈ M, (μ : Measure ℝ) = lawOf g) ∨ IsLimitLaw hM μ) ∧
      Possible rows μ ∧ ∀ f ∈ M, logLik rows f ≤ limLogLik rows μ := by
  obtain ⟨g0, hg0⟩ := hne
  obtain ⟨q, hq, -⟩ := id hnear
  exact exists_limit_of hM h ⟨q, hq⟩ hg0 (bounded hc hM h hno hnear _)

/-- **Theorem 1** of larger_families.rst. Let no age explain every row, and let some row be a failure at a known age or an interval. Let `B`
be no lower than the log-likelihood of any limit law under which the data are possible, a density that jumps counted at its higher side, and let members come as near
to `B` as one likes (as they do to the best limit law). Then there is a best answer if and only if some member's log-likelihood is
at least `B`. -/
theorem families_best_iff (hc : LogConcaveLaws M) (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) (hnear : ∃ row ∈ rows, Near row.known) {B : ℝ}
    (hB : ∀ μ, IsLimitLaw hM μ → Possible rows μ → limLogLik rows μ ≤ B) (hnearB : ∀ e > 0, ∃ g ∈ M, B - e < logLik rows g) :
    (∃ g, IsBest M rows g) ↔ ∃ g ∈ M, B ≤ logLik rows g := by
  constructor
  · rintro ⟨g, hg, hb⟩
    refine ⟨g, hg, le_of_forall_pos_lt_add fun e he => ?_⟩
    obtain ⟨f, hf, hlt⟩ := hnearB e he
    linarith [hb f hf]
  · rintro ⟨g, hg, hle⟩
    obtain ⟨μ, hμ, hpos, hall⟩ := exists_limit hc hM ⟨g, hg⟩ h hno hnear
    rcases hμ with ⟨f, hf, e⟩ | hlim
    · obtain ⟨ψ, law, -⟩ := hc f hf
      have hcont : Continuous f := continuous_iff_continuousAt.2 fun z => (law.slope z).continuousAt
      refine ⟨f, hf, fun k hk => (hall k hk).trans (le_of_eq ?_)⟩
      rw [e, limLogLik_member (hM.pos f hf) (hM.integrable f hf) hcont]
    · exact ⟨g, hg, fun k hk => (hall k hk).trans ((hB μ hlim hpos).trans hle)⟩

/-- **Theorem 1** of larger_families.rst, without the number `B`. Let members come as near as one likes to the log-likelihood of each limit
law under which the data are possible. There is a best answer if and only if some member is at least as likely as all of these. -/
theorem families_best_iff_limits (hc : LogConcaveLaws M) (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
    (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range) (hnear : ∃ row ∈ rows, Near row.known)
    (near : ∀ μ, IsLimitLaw hM μ → Possible rows μ → ∀ e > 0, ∃ g ∈ M, limLogLik rows μ - e < logLik rows g) :
    (∃ g, IsBest M rows g) ↔ ∃ g ∈ M, ∀ μ, IsLimitLaw hM μ → Possible rows μ → limLogLik rows μ ≤ logLik rows g := by
  constructor
  · rintro ⟨g, hg, hb⟩
    refine ⟨g, hg, fun μ hμ hp => le_of_forall_pos_lt_add fun e he => ?_⟩
    obtain ⟨f, hf, hlt⟩ := near μ hμ hp e he
    linarith [hb f hf]
  · rintro ⟨g, hg, hle⟩
    obtain ⟨μ, hμ, hpos, hall⟩ := exists_limit hc hM ⟨g, hg⟩ h hno hnear
    rcases hμ with ⟨f, hf, e⟩ | hlim
    · obtain ⟨ψ, law, -⟩ := hc f hf
      have hcont : Continuous f := continuous_iff_continuousAt.2 fun z => (law.slope z).continuousAt
      refine ⟨f, hf, fun k hk => (hall k hk).trans (le_of_eq ?_)⟩
      rw [e, limLogLik_member (hM.pos f hf) (hM.integrable f hf) hcont]
    · exact ⟨g, hg, fun k hk => (hall k hk).trans (hle μ hlim hpos)⟩

end Surpyval.LargerFamiliesLimits

#print axioms Surpyval.LargerFamiliesLimits.limLogLik_member
#print axioms Surpyval.LargerFamiliesLimits.exists_limit
#print axioms Surpyval.LargerFamiliesLimits.families_best_iff
#print axioms Surpyval.LargerFamiliesLimits.families_best_iff_limits
