import SurpyvalProofs.MixtureHighestPeakEqual
import SurpyvalProofs.OffsetsMixturesHeld

/-!
# The height of a box

Theorem 5 of `docs/proofs/mixture_highest_peak.rst` and what is lost on a box. `h i k` is the log of the density or chance that part `k` gives row `i`, as a function of `θ = (b, c)`; `n i` the number of units of a row.
-/

open Set Filter Topology Real

namespace Surpyval.MixtureHighestPeakHeight

open MixtureHighestPeakEqual

variable {ι κ : Type*} [Fintype ι] [Fintype κ] {n μ : ι → ℝ}

/-- The log-likelihood of the mixture at the parts' numbers `g i k = h i k (θ k)`. -/
noncomputable def mixH (n : ι → ℝ) (w : κ → ℝ) (g : ι → κ → ℝ) : ℝ := ∑ i, n i * log (∑ k, w k * exp (g i k))

/-- The weights: not below 0, with the sum 1. -/
def Weights (w : κ → ℝ) : Prop := (∀ k, 0 ≤ w k) ∧ ∑ k, w k = 1

lemma mix_pos {w : κ → ℝ} (hw : Weights w) (g : κ → ℝ) : 0 < ∑ k, w k * exp (g k) := by
  have : ∃ k, 0 < w k := by
    by_contra h; push Not at h
    have := Finset.sum_nonpos fun k (_ : k ∈ Finset.univ) => h k
    linarith [hw.2]
  obtain ⟨k, hk⟩ := this
  exact Finset.sum_pos' (fun k _ => mul_nonneg (hw.1 k) (exp_pos _).le) ⟨k, Finset.mem_univ k, mul_pos hk (exp_pos _)⟩

/-- The first step of Theorem 5, for any numbers `μ > 0`: `ℓ ≤ ∑ n log μ - N + ∑ w_k F_k`, `F_k = ∑ (n / μ) e^h`. -/
lemma height_step (hn : ∀ i, 0 ≤ n i) (hμ : ∀ i, 0 < μ i) {w : κ → ℝ} (hw : Weights w) (g : ι → κ → ℝ) :
    mixH n w g ≤ ∑ i, n i * log (μ i) - ∑ i, n i + ∑ k, w k * ∑ i, n i / μ i * exp (g i k) := by
  have e : ∑ k, w k * ∑ i, n i / μ i * exp (g i k) = ∑ i, n i * ((∑ k, w k * exp (g i k)) / μ i) := by
    simp only [Finset.mul_sum, Finset.sum_div]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  rw [e, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have p := mix_pos hw (g i)
  have h := log_le_sub_one_of_pos (div_pos p (hμ i))
  rw [log_div p.ne' (hμ i).ne'] at h
  have := mul_le_mul_of_nonneg_left h (hn i)
  linarith

/-- A box `b₀ ≤ b ≤ b₁`, `a₀ ≤ a ≤ a₁`, in `θ = (b, c)`, `c = a b`, and its four corners. -/
structure Box where
  b₀ : ℝ
  b₁ : ℝ
  a₀ : ℝ
  a₁ : ℝ

def Box.Has (B : Box) (θ : ℝ × ℝ) : Prop := B.b₀ ≤ θ.1 ∧ θ.1 ≤ B.b₁ ∧ B.a₀ * θ.1 ≤ θ.2 ∧ θ.2 ≤ B.a₁ * θ.1

noncomputable def Box.corner (B : Box) : Bool × Bool → ℝ × ℝ
  | (s, t) => (if s then B.b₁ else B.b₀, (if t then B.a₁ else B.a₀) * if s then B.b₁ else B.b₀)

/-- A convex function on the box is highest at a corner. -/
lemma corner_highest {B : Box} (hb : 0 < B.b₀) {S : Set (ℝ × ℝ)} {F : ℝ × ℝ → ℝ} (hF : ConvexOn ℝ S F) (hS : ∀ θ, B.Has θ → θ ∈ S) {M : ℝ} (hM : ∀ c, F (B.corner c) ≤ M) {θ : ℝ × ℝ}
    (hθ : B.Has θ) : F θ ≤ M := by
  obtain ⟨h1, h2, h3, h4⟩ := hθ
  have t0 : 0 < θ.1 := hb.trans_le h1
  have hbb : B.b₀ ≤ B.b₁ := h1.trans h2
  have haa : B.a₀ ≤ B.a₁ := le_of_mul_le_mul_right (h3.trans h4) t0
  -- on an edge `c = a b`
  have edge (a : ℝ) (ha : B.a₀ ≤ a ∧ a ≤ B.a₁) (e0 : F (B.b₀, a * B.b₀) ≤ M) (e1 : F (B.b₁, a * B.b₁) ≤ M) : F (θ.1, a * θ.1) ≤ M := by
    have m0 : B.Has (B.b₀, a * B.b₀) := ⟨le_rfl, hbb, mul_le_mul_of_nonneg_right ha.1 hb.le, mul_le_mul_of_nonneg_right ha.2 hb.le⟩
    have b1 : 0 < B.b₁ := hb.trans_le hbb
    have m1 : B.Has (B.b₁, a * B.b₁) := ⟨hbb, le_rfl, mul_le_mul_of_nonneg_right ha.1 b1.le, mul_le_mul_of_nonneg_right ha.2 b1.le⟩
    refine (hF.le_max_of_mem_segment (hS _ m0) (hS _ m1) ?_).trans (max_le e0 e1)
    rw [segment_eq_image]
    rcases hbb.eq_or_lt with h | h
    · refine ⟨0, ⟨le_rfl, zero_le_one⟩, ?_⟩
      have : θ.1 = B.b₀ := le_antisymm (h ▸ h2) h1
      simp [this]
    · have d : 0 < B.b₁ - B.b₀ := sub_pos.mpr h
      refine ⟨(θ.1 - B.b₀) / (B.b₁ - B.b₀), ⟨div_nonneg (by linarith) d.le, (div_le_one d).mpr (by linarith)⟩, ?_⟩
      ext
      · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; field_simp; ring
      · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]; field_simp; ring
  have c0 := edge B.a₀ ⟨le_rfl, haa⟩ (by simpa [Box.corner] using hM (false, false)) (by simpa [Box.corner] using hM (true, false))
  have c1 := edge B.a₁ ⟨haa, le_rfl⟩ (by simpa [Box.corner] using hM (false, true)) (by simpa [Box.corner] using hM (true, true))
  -- and across
  have m0 : B.Has (θ.1, B.a₀ * θ.1) := ⟨h1, h2, le_rfl, mul_le_mul_of_nonneg_right haa t0.le⟩
  have m1 : B.Has (θ.1, B.a₁ * θ.1) := ⟨h1, h2, mul_le_mul_of_nonneg_right haa t0.le, le_rfl⟩
  refine (hF.le_max_of_mem_segment (hS _ m0) (hS _ m1) ?_).trans (max_le c0 c1)
  rw [segment_eq_image]
  rcases (h3.trans h4).eq_or_lt with h | h
  · refine ⟨0, ⟨le_rfl, zero_le_one⟩, ?_⟩
    have : θ.2 = B.a₀ * θ.1 := le_antisymm (h ▸ h4) h3
    ext <;> simp [this]
  · have d : 0 < B.a₁ * θ.1 - B.a₀ * θ.1 := sub_pos.mpr h
    refine ⟨(θ.2 - B.a₀ * θ.1) / (B.a₁ * θ.1 - B.a₀ * θ.1), ⟨div_nonneg (by linarith) d.le, (div_le_one d).mpr (by linarith)⟩, ?_⟩
    ext
    · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; ring
    · simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
      have := d.ne'
      calc _ = B.a₀ * θ.1 + (θ.2 - B.a₀ * θ.1) / (B.a₁ * θ.1 - B.a₀ * θ.1) * (B.a₁ * θ.1 - B.a₀ * θ.1) := by ring
        _ = θ.2 := by rw [div_mul_cancel₀ _ this]; ring

/-- A sum of exponentials of planes, with factors not below 0, is convex. -/
lemma planes_convex (hn : ∀ i, 0 ≤ n i) (hμ : ∀ i, 0 < μ i) (T : ι → ℝ × ℝ →ᵃ[ℝ] ℝ) : ConvexOn ℝ univ fun θ => ∑ i, n i / μ i * exp (T i θ) := by
  refine ⟨convex_univ, fun a _ b _ s t hs ht hst => ?_⟩
  simp only [smul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h := (convexOn_exp.comp_affineMap (T i)).2 (mem_univ a) (mem_univ b) hs ht hst
  simp only [Function.comp, smul_eq_mul] at h
  have := mul_le_mul_of_nonneg_left h (div_nonneg (hn i) (hμ i).le)
  linarith

/-- **Theorem 5 (b)** of mixture_highest_peak.rst. Each part `k` is in its box; `T i k` is above `h i k` wherever `b > 0` (as a plane that touches it); `M k` is at least the sum `∑ (n / μ) e^T` at each
corner of the part's box; and the weights are in the polygon with the corners `V`, on each of which `∑ w_k M_k ≤ U`. Then `ℓ ≤ ∑ n log μ - N + U`. -/
theorem box_height_polygon (hn : ∀ i, 0 ≤ n i) (hμ : ∀ i, 0 < μ i) {h : ι → κ → ℝ × ℝ → ℝ} {T : ι → κ → ℝ × ℝ →ᵃ[ℝ] ℝ} (hT : ∀ i k θ, 0 < θ.1 → h i k θ ≤ T i k θ) {B : κ → Box}
    (hb : ∀ k, 0 < (B k).b₀) {M : κ → ℝ} (hM : ∀ k c, ∑ i, n i / μ i * exp (T i k ((B k).corner c)) ≤ M k) {V : Set (κ → ℝ)} {U : ℝ} (hU : ∀ v ∈ V, ∑ k, v k * M k ≤ U)
    {w : κ → ℝ} (hw : Weights w) (hwV : w ∈ convexHull ℝ V) {θ : κ → ℝ × ℝ} (hθ : ∀ k, (B k).Has (θ k)) :
    mixH n w (fun i k => h i k (θ k)) ≤ ∑ i, n i * log (μ i) - ∑ i, n i + U := by
  have F (k : κ) : ∑ i, n i / μ i * exp (h i k (θ k)) ≤ M k := by
    refine le_trans (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (exp_le_exp.mpr (hT i k _ ((hb k).trans_le (hθ k).1))) (div_nonneg (hn i) (hμ i).le)) ?_
    exact corner_highest (hb k) (planes_convex hn hμ fun i => T i k) (fun _ _ => mem_univ _) (hM k) (hθ k)
  have lin : ConvexOn ℝ univ fun v : κ → ℝ => ∑ k, v k * M k := by
    refine ⟨convex_univ, fun a _ b _ s t _ _ _ => le_of_eq ?_⟩
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun k _ => by ring
  obtain ⟨v, hv, hle⟩ := (lin.subset (subset_univ _) (convex_convexHull ℝ V)).exists_ge_of_mem_convexHull (subset_convexHull ℝ V) hwV
  have := height_step hn hμ hw fun i k => h i k (θ k)
  have h2 : ∑ k, w k * ∑ i, n i / μ i * exp (h i k (θ k)) ≤ ∑ k, w k * M k := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (F k) (hw.1 k)
  have h3 : ∑ k, w k * M k ≤ U := hle.trans (hU v hv)
  linarith

/-- **Theorem 5 (a)** of mixture_highest_peak.rst: for all parts in their boxes and all weights, `ℓ ≤ ∑ n log μ - N + max_k max_corners ∑ (n / μ) e^T`; `U` is that maximum or any number above it. -/
theorem box_height (hn : ∀ i, 0 ≤ n i) (hμ : ∀ i, 0 < μ i) {h : ι → κ → ℝ × ℝ → ℝ} {T : ι → κ → ℝ × ℝ →ᵃ[ℝ] ℝ} (hT : ∀ i k θ, 0 < θ.1 → h i k θ ≤ T i k θ) {B : κ → Box}
    (hb : ∀ k, 0 < (B k).b₀) {U : ℝ} (hU : ∀ k c, ∑ i, n i / μ i * exp (T i k ((B k).corner c)) ≤ U) {w : κ → ℝ} (hw : Weights w) {θ : κ → ℝ × ℝ} (hθ : ∀ k, (B k).Has (θ k)) :
    mixH n w (fun i k => h i k (θ k)) ≤ ∑ i, n i * log (μ i) - ∑ i, n i + U :=
  box_height_polygon (V := {w}) hn hμ hT hb (M := fun _ => U) hU (fun v hv => by rw [mem_singleton_iff.mp hv, ← Finset.sum_mul, hw.2, one_mul]) hw (by simp) hθ

/-- "A box without an end in `a`" and any other bound of the parts' sums: only `F_k ≤ U` is needed. For a Weibull with `a ≥ a₀ ≥ y` and `b₀ ≤ b ≤ b₁` the log density is at most `log b₁ - b₀ (a₀ - y)`, and the log
chance to be running at most 0. -/
theorem endless_box (hn : ∀ i, 0 ≤ n i) (hμ : ∀ i, 0 < μ i) {g : ι → κ → ℝ} {U : ℝ} (hU : ∀ k, ∑ i, n i / μ i * exp (g i k) ≤ U) {w : κ → ℝ} (hw : Weights w) :
    mixH n w g ≤ ∑ i, n i * log (μ i) - ∑ i, n i + U ∧ ∀ y a b a₀ b₀ b₁ : ℝ, 0 < b₀ → b₀ ≤ b → b ≤ b₁ → y ≤ a₀ → a₀ ≤ a →
      hh true y (b, a * b) ≤ log b₁ - b₀ * (a₀ - y) ∧ hh false y (b, a * b) ≤ 0 := by
  constructor
  · have h1 := height_step hn hμ hw g
    have h2 : ∑ k, w k * ∑ i, n i / μ i * exp (g i k) ≤ ∑ k, w k * U := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hU k) (hw.1 k)
    rw [← Finset.sum_mul, hw.2, one_mul] at h2
    linarith
  · intro y a b a₀ b₀ b₁ hb0 hb hb1 hy ha
    have b0 : 0 < b := hb0.trans_le hb
    have l := log_le_log b0 hb1
    simp only [hh, ite_true, Bool.false_eq_true, ite_false]
    refine ⟨?_, neg_nonpos.mpr (exp_pos _).le⟩
    have e := exp_pos (b * y - a * b)
    have h1 : b * (a₀ - y) ≤ b * (a - y) := mul_le_mul_of_nonneg_left (by linarith) b0.le
    have h2 : b₀ * (a₀ - y) ≤ b * (a₀ - y) := mul_le_mul_of_nonneg_right hb (by linarith)
    linarith

/-- **Theorem 5 (c)** of mixture_highest_peak.rst: at one point, with `μ` the mixture's own values at the best weights there, no part's sum is above `N`, that of a part with weight is `N`, and the bound is an equality. -/
theorem point_height {g : ι → κ → ℝ} {w : κ → ℝ} (hw : Weights w) (hbest : ∀ v, Weights v → mixH n v g ≤ mixH n w g) :
    let f := fun i => ∑ k, w k * exp (g i k)
    (∀ k, ∑ i, n i / f i * exp (g i k) ≤ ∑ i, n i) ∧ (∀ k, 0 < w k → ∑ i, n i / f i * exp (g i k) = ∑ i, n i) ∧
      IsLUB (range fun k => ∑ i, n i / f i * exp (g i k)) (∑ i, n i) ∧ mixH n w g = ∑ i, n i * log (f i) - ∑ i, n i + ∑ i, n i := by
  classical
  intro f
  have f0 (i : ι) : 0 < f i := mix_pos hw (g i)
  -- moving weight towards part `k` gains nothing
  have le (k : κ) : ∑ i, n i / f i * exp (g i k) ≤ ∑ i, n i := by
    set G := fun t : ℝ => ∑ i, n i * log ((1 - t) * f i + t * exp (g i k)) with hG
    have d : HasDerivAt G (∑ i, n i * ((exp (g i k) - f i) / f i)) 0 := by
      refine HasDerivAt.fun_sum fun i _ => ?_
      have h1 : HasDerivAt (fun t : ℝ => (1 - t) * f i + t * exp (g i k)) (exp (g i k) - f i) 0 :=
        ((((hasDerivAt_id' (0 : ℝ)).const_sub 1).mul_const (f i)).add ((hasDerivAt_id' (0 : ℝ)).mul_const (exp (g i k)))).congr_deriv (by ring)
      have := (h1.log (by simpa using (f0 i).ne')).const_mul (n i)
      simpa using this
    have top (t : ℝ) (h0 : 0 ≤ t) (h1 : t ≤ 1) : G t ≤ G 0 := by
      have wv : Weights fun j => (1 - t) * w j + t * if j = k then 1 else 0 := by
        refine ⟨fun j => add_nonneg (mul_nonneg (by linarith) (hw.1 j)) (mul_nonneg h0 (by split_ifs <;> norm_num)), ?_⟩
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hw.2]; simp
      have := hbest _ wv
      have e1 : mixH n (fun j => (1 - t) * w j + t * if j = k then 1 else 0) g = G t := by
        unfold mixH
        refine Finset.sum_congr rfl fun i _ => ?_
        congr 2
        simp only [f, Finset.mul_sum, add_mul]
        rw [Finset.sum_add_distrib]
        congr 1
        · exact Finset.sum_congr rfl fun j _ => by ring
        · rw [Finset.sum_eq_single k (fun j _ hj => by simp [hj]) (fun h => absurd (Finset.mem_univ k) h)]; simp
      have e2 : mixH n w g = G 0 := by simp only [mixH, hG, f, sub_zero, one_mul, zero_mul, add_zero]
      rwa [e1, e2] at this
    have : ∑ i, n i * ((exp (g i k) - f i) / f i) ≤ 0 := by
      by_contra hc
      push Not at hc
      have t := ((hasDerivAt_iff_tendsto_slope.mp d).eventually (lt_mem_nhds hc)).filter_mono (nhdsGT_le_nhdsNE 0)
      obtain ⟨s, h1, h2⟩ := (t.and (Ioo_mem_nhdsGT one_pos)).exists
      rw [slope_def_field, sub_zero] at h1
      have := (div_pos_iff_of_pos_right h2.1).mp h1
      linarith [top s h2.1.le h2.2.le]
    have e : ∑ i, n i * ((exp (g i k) - f i) / f i) = ∑ i, n i / f i * exp (g i k) - ∑ i, n i := by
      rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by have := (f0 i).ne'; field_simp
    linarith
  -- the mean of the sums is `N`
  have mean : ∑ k, w k * ∑ i, n i / f i * exp (g i k) = ∑ i, n i := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : ∑ k, w k * (n i / f i * exp (g i k)) = n i / f i * f i := by simp only [f, Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
    rw [this, div_mul_cancel₀ _ (f0 i).ne']
  have eq (k : κ) (hk : 0 < w k) : ∑ i, n i / f i * exp (g i k) = ∑ i, n i := by
    refine le_antisymm (le k) ?_
    by_contra hc
    push Not at hc
    have : ∑ j, w j * ∑ i, n i / f i * exp (g i j) < ∑ j, w j * ∑ i, n i :=
      Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (le j) (hw.1 j)) ⟨k, Finset.mem_univ k, mul_lt_mul_of_pos_left hc hk⟩
    rw [mean, ← Finset.sum_mul, hw.2, one_mul] at this
    exact lt_irrefl _ this
  refine ⟨le, eq, ⟨?_, fun u hu => ?_⟩, by simp only [mixH, f]; ring⟩
  · rintro _ ⟨k, rfl⟩; exact le k
  · have : ∃ k, 0 < w k := by
      by_contra h; push Not at h
      have := Finset.sum_nonpos fun k (_ : k ∈ Finset.univ) => h k
      linarith [hw.2]
    obtain ⟨k, hk⟩ := this
    rw [← eq k hk]; exact hu ⟨k, rfl⟩

/-- The families: for each law of the first page a row (a failure, a running unit, one found failed, a range) has a log density or chance that is concave in `(b, c)`, so it is below each of its tangent planes. -/
theorem families_concave (L : FirstPageLaw.Law) {row : FirstPageRows.TimeRow} (h : row.Legal) :
    ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1} fun θ => row.value L θ.2 θ.1 := by
  have hc := FirstPageRows.first_concave L (rows := [row]) (by simpa using h)
  let sw : ℝ × ℝ →ₗ[ℝ] ℝ × ℝ := (LinearMap.snd ℝ ℝ ℝ).prod (LinearMap.fst ℝ ℝ ℝ)
  have := hc.comp_linearMap sw
  exact this.congr fun θ _ => by simp [FirstPageRows.ell, sw]

/-- A concave function is below a plane that touches it. -/
lemma below_plane {S : Set (ℝ × ℝ)} {f : ℝ × ℝ → ℝ} (hf : ConcaveOn ℝ S f) {p : ℝ × ℝ} (hp : p ∈ S) {f' : ℝ × ℝ →L[ℝ] ℝ} (hd : HasFDerivAt f f' p) {θ : ℝ × ℝ} (hθ : θ ∈ S) :
    f θ ≤ f p + f' (θ - p) := by
  have l : HasDerivAt (fun t : ℝ => f (p + t • (θ - p))) (f' (θ - p)) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => p + t • (θ - p)) (θ - p) 0 := by simpa using ((hasDerivAt_id' (0 : ℝ)).smul_const (θ - p)).const_add p
    have h2 : HasFDerivAt f f' (p + (0 : ℝ) • (θ - p)) := by simpa using hd
    exact h2.comp_hasDerivAt (0 : ℝ) h1
  by_contra hc
  push Not at hc
  -- the chord is above the slope
  have t := ((hasDerivAt_iff_tendsto_slope.mp l).eventually (gt_mem_nhds (show f' (θ - p) < f θ - f p by linarith))).filter_mono (nhdsGT_le_nhdsNE 0)
  obtain ⟨s, h1, h2⟩ := (t.and (Ioo_mem_nhdsGT one_pos)).exists
  rw [slope_def_field, sub_zero, zero_smul, add_zero, div_lt_iff₀ h2.1] at h1
  have h3 := hf.2 hp hθ (show 0 ≤ 1 - s by linarith [h2.2]) h2.1.le (by ring)
  have e : (1 - s) • p + s • θ = p + s • (θ - p) := by rw [smul_sub, sub_smul, one_smul]; abel
  rw [e, smul_eq_mul, smul_eq_mul] at h3
  linarith

/-! ## What is lost on a box -/

/-- `ρ - 1 - log ρ` is of the second order. -/
lemma second_order {ρ : ℝ} (h : 1 / 2 ≤ ρ) : ρ - 1 - log ρ ≤ 2 * (ρ - 1) ^ 2 := by
  have p : 0 < ρ := by linarith
  have h1 := log_le_sub_one_of_pos (inv_pos.mpr p)
  rw [log_inv] at h1
  have e : ρ - 1 + (ρ⁻¹ - 1) = (ρ - 1) ^ 2 / ρ := by field_simp; ring
  have h2 : (ρ - 1) ^ 2 / ρ ≤ (ρ - 1) ^ 2 / (1 / 2) := div_le_div_of_nonneg_left (sq_nonneg _) (by norm_num) h
  have e2 : (ρ - 1) ^ 2 / (1 / 2) = 2 * (ρ - 1) ^ 2 := by ring
  linarith

/-- The loss, for numbers: at a point with the weights `w` and the parts' numbers `g`, `f = ∑ w e^g`, let the planes be above `g` by at most `ε ≤ 1` and let `μ` be within the factor `1 ± δ` of `f`, `δ ≤ 1/3`. Then the bound
there is above `ℓ` by at most `N (5 ε + 5 δ²)`. -/
lemma loss_at (hn : ∀ i, 0 ≤ n i) (hμ : ∀ i, 0 < μ i) {w : κ → ℝ} (hw : Weights w) {g T : ι → κ → ℝ} {ε δ : ℝ} (hε : 0 ≤ ε) (hε1 : ε ≤ 1) (hT : ∀ i k, T i k ≤ g i k + ε)
    (hδ1 : δ ≤ 1 / 3) (hf : ∀ i, |(∑ k, w k * exp (g i k)) - μ i| ≤ δ * μ i) :
    ∑ i, n i * log (μ i) - ∑ i, n i + ∑ k, w k * ∑ i, n i / μ i * exp (T i k) ≤ mixH n w g + (∑ i, n i) * (5 * ε + 5 * δ ^ 2) := by
  have e : ∑ k, w k * ∑ i, n i / μ i * exp (T i k) = ∑ i, n i * ((∑ k, w k * exp (T i k)) / μ i) := by
    simp only [Finset.mul_sum, Finset.sum_div]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
  rw [e, mixH, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  set f := ∑ k, w k * exp (g i k) with hfdef
  have f0 : 0 < f := mix_pos hw (g i)
  have m0 := hμ i
  set ρ := f / μ i with hρ
  have hρ1 : |ρ - 1| ≤ δ := by
    have : ρ - 1 = (f - μ i) / μ i := by rw [hρ]; field_simp
    rw [this, abs_div, abs_of_pos m0, div_le_iff₀ m0]; exact hf i
  obtain ⟨l, u⟩ := abs_le.mp hρ1
  have up : ∑ k, w k * exp (T i k) ≤ exp ε * f := by
    rw [hfdef, Finset.mul_sum]
    refine Finset.sum_le_sum fun k _ => ?_
    have := mul_le_mul_of_nonneg_left (exp_le_exp.mpr (hT i k)) (hw.1 k)
    rw [exp_add] at this; linarith
  have ee : exp ε ≤ 1 + 2 * ε := by
    have h := Real.exp_bound' hε hε1 (n := 1) (by norm_num)
    norm_num at h; linarith
  have r1 : (∑ k, w k * exp (T i k)) / μ i ≤ (1 + 2 * ε) * ρ := by
    rw [hρ, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right (up.trans (mul_le_mul_of_nonneg_right ee f0.le)) m0.le
  have r2 : (1 + 2 * ε) * ρ ≤ ρ + 3 * ε := by nlinarith
  have so := second_order (ρ := ρ) (by linarith)
  have lr : log ρ = log f - log (μ i) := by rw [hρ, log_div f0.ne' m0.ne']
  have sq : (ρ - 1) ^ 2 ≤ δ ^ 2 := sq_le_sq' l u
  have key : log (μ i) - 1 + (∑ k, w k * exp (T i k)) / μ i ≤ log f + (5 * ε + 5 * δ ^ 2) := by
    have := sq_nonneg δ
    linarith
  have := mul_le_mul_of_nonneg_left key (hn i)
  linarith

/-- On the numbers `b ≥ β`, `|b y - c| ≤ Z`, a Weibull's log density and log chance to be running change by at most `C` for a step of size 1, and are below their tangent planes by at most `C` times the square of the step. -/
lemma weibull_smooth (fd : Bool) (y : ℝ) {β Z : ℝ} (hβ : 0 < β) : ∃ C, 0 ≤ C ∧ ∀ p θ : ℝ × ℝ, β ≤ p.1 → β ≤ θ.1 → |p.1 * y - p.2| ≤ Z → |θ.1 * y - θ.2| ≤ Z → ∀ δ, |θ.1 - p.1| ≤ δ → |θ.2 - p.2| ≤ δ →
    |hh fd y θ - hh fd y p| ≤ C * δ ∧ hh fd y p + h1 fd y p (θ - p) ≤ hh fd y θ + C * δ ^ 2 := by
  set Y := |y| + 1 with hY
  have Y1 : 1 ≤ Y := by have := abs_nonneg y; linarith
  set X := exp Z with hX
  have X0 : 0 < X := exp_pos _
  refine ⟨1 / β + Y * (1 + X) + 1 / β ^ 2 + Y ^ 2 * X, by positivity, fun p θ hp hθ zp zθ δ d1 d2 => ?_⟩
  have δ0 : 0 ≤ δ := (abs_nonneg _).trans d1
  set d := θ - p with hd
  have ed1 : |d.1| ≤ δ := d1
  have ed2 : |d.2| ≤ δ := d2
  have dy : |d.1 * y - d.2| ≤ Y * δ := by
    refine (abs_sub _ _).trans ?_
    rw [abs_mul]
    have := mul_le_mul_of_nonneg_right ed1 (abs_nonneg y)
    simp only [hY]; linarith
  -- along the way
  have way {s : ℝ} (hs : s ∈ uIcc (0 : ℝ) 1) : β ≤ (p + s • d).1 ∧ exp ((p + s • d).1 * y - (p + s • d).2) ≤ X := by
    rw [uIcc_of_le zero_le_one] at hs
    have e1 : (p + s • d).1 = (1 - s) * p.1 + s * θ.1 := by simp [hd]; ring
    have e2 : (p + s • d).2 = (1 - s) * p.2 + s * θ.2 := by simp [hd]; ring
    have a1 := mul_le_mul_of_nonneg_left hp (sub_nonneg.mpr hs.2)
    have a2 := mul_le_mul_of_nonneg_left hθ hs.1
    refine ⟨by rw [e1]; linarith, exp_le_exp.mpr ?_⟩
    have b1 := mul_le_mul_of_nonneg_left (abs_le.mp zp).2 (sub_nonneg.mpr hs.2)
    have b2 := mul_le_mul_of_nonneg_left (abs_le.mp zθ).2 hs.1
    rw [e1, e2]; linarith
  have H1 {s : ℝ} (hs : s ∈ uIcc (0 : ℝ) 1) : |h1 fd y (p + s • d) d| ≤ (1 / β + Y * (1 + X)) * δ := by
    obtain ⟨w1, w2⟩ := way hs
    have b0 : 0 < (p + s • d).1 := hβ.trans_le w1
    have e0 := exp_pos ((p + s • d).1 * y - (p + s • d).2)
    set x := exp ((p + s • d).1 * y - (p + s • d).2)
    have q1 : |d.1 / (p + s • d).1| ≤ 1 / β * δ := by
      rw [abs_div, abs_of_pos b0, div_mul_eq_mul_div, one_mul]
      exact div_le_div₀ δ0 ed1 hβ w1
    have q2 : |(d.1 * y - d.2) * (1 - x)| ≤ Y * δ * (1 + X) := by
      rw [abs_mul]
      refine mul_le_mul dy ?_ (abs_nonneg _) (by positivity)
      rw [abs_le]; constructor <;> linarith
    have q3 : |(d.1 * y - d.2) * x| ≤ Y * δ * (1 + X) := by
      rw [abs_mul, abs_of_pos e0]
      exact mul_le_mul dy (by linarith) e0.le (by positivity)
    cases fd with
    | true => simp only [h1, ite_true]; refine (abs_add_le _ _).trans ?_; linarith
    | false =>
      simp only [h1, Bool.false_eq_true, ite_false, abs_neg]
      have : 0 ≤ 1 / β * δ := by positivity
      linarith
  have H2 {s : ℝ} (hs : s ∈ uIcc (0 : ℝ) 1) : -((1 / β ^ 2 + Y ^ 2 * X) * δ ^ 2) ≤ h2 fd y (p + s • d) d := by
    obtain ⟨w1, w2⟩ := way hs
    have e0 := exp_pos ((p + s • d).1 * y - (p + s • d).2)
    have q1 : d.1 ^ 2 / (p + s • d).1 ^ 2 ≤ 1 / β ^ 2 * δ ^ 2 := by
      rw [div_mul_eq_mul_div, one_mul]
      exact div_le_div₀ (sq_nonneg δ) (sq_le_sq' (abs_le.mp ed1).1 (abs_le.mp ed1).2) (by positivity) (pow_le_pow_left₀ hβ.le w1 2)
    have q2 : (d.1 * y - d.2) ^ 2 * exp ((p + s • d).1 * y - (p + s • d).2) ≤ (Y * δ) ^ 2 * X :=
      mul_le_mul (sq_le_sq' (abs_le.mp dy).1 (abs_le.mp dy).2) w2 e0.le (sq_nonneg _)
    cases fd with
    | true => simp only [h2, ite_true]; nlinarith
    | false =>
      simp only [h2, Bool.false_eq_true, ite_false]
      have : 0 ≤ 1 / β ^ 2 * δ ^ 2 := by positivity
      nlinarith
  have sl {s : ℝ} (hs : s ∈ uIcc (0 : ℝ) 1) := line_slopes fd y p d (s := s) (hβ.trans_le (way hs).1)
  have ends : p + (1 : ℝ) • d = θ := by rw [one_smul, hd, add_sub_cancel]
  have C1 : 0 ≤ 1 / β ^ 2 + Y ^ 2 * X := by positivity
  have C2 : 0 ≤ 1 / β + Y * (1 + X) := by positivity
  constructor
  · have := (convex_uIcc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := fun s : ℝ => hh fd y (p + s • d)) (f' := fun s => h1 fd y (p + s • d) d)
      (C := (1 / β + Y * (1 + X)) * δ) (fun s hs => (sl hs).1.hasDerivWithinAt) (fun s hs => H1 hs) left_mem_uIcc right_mem_uIcc
    simp only [ends, zero_smul, add_zero, sub_zero, norm_eq_abs, abs_one, mul_one] at this
    refine this.trans ?_
    have := mul_nonneg C1 δ0
    linarith
  · have := above_tangent (F := fun s : ℝ => hh fd y (p + s • d)) (δ := 1) (β := -((1 / β ^ 2 + Y ^ 2 * X) * δ ^ 2)) (fun s hs => (sl hs).1) (fun s hs => (sl hs).2) fun s hs => H2 hs
    simp only [ends, zero_smul, add_zero, mul_one, one_pow] at this
    have := mul_nonneg C1 (sq_nonneg δ)
    have := mul_nonneg C2 (sq_nonneg δ)
    linarith

/-- On a bounded set of numbers a Weibull's log density and its log chance to be running are at most `|log β| + |log β₁| + Z + e^Z` in size. -/
lemma weibull_size (fd : Bool) (y : ℝ) {β β₁ Z : ℝ} (hβ : 0 < β) {θ : ℝ × ℝ} (h0 : β ≤ θ.1) (h1 : θ.1 ≤ β₁) (hz : |θ.1 * y - θ.2| ≤ Z) : |hh fd y θ| ≤ |log β| + |log β₁| + Z + exp Z := by
  have l0 := log_le_log hβ h0
  have l1 := log_le_log (hβ.trans_le h0) h1
  have a0 := neg_abs_le (log β)
  have a1 := le_abs_self (log β₁)
  have n0 := abs_nonneg (log β)
  have n1 := abs_nonneg (log β₁)
  obtain ⟨z0, z1⟩ := abs_le.mp hz
  have e0 := exp_pos (θ.1 * y - θ.2)
  have e1 := exp_le_exp.mpr z1
  cases fd with
  | true => simp only [hh, ite_true]; rw [abs_le]; constructor <;> linarith
  | false => simp only [hh, Bool.false_eq_true, ite_false]; rw [abs_le]; constructor <;> linarith

/-- Two mixtures near each other, for numbers: weights within `δ`, parts' numbers within `D δ ≤ 1` and of a size of at most `S`. The values are within the factor `1 ± (4 D + 2 H e^(2 S)) δ` of each other, `H` the number of parts. -/
lemma values_near {w w' g g' : κ → ℝ} {δ D S : ℝ} (hw : Weights w) (hw' : Weights w') (h0 : 0 ≤ δ) (hD : 0 ≤ D) (hD1 : D * δ ≤ 1) (hs : (Fintype.card κ * exp (2 * S)) * δ ≤ 1) (h1 : ∀ k, |w k - w' k| ≤ δ)
    (h2 : ∀ k, |g k - g' k| ≤ D * δ) (h3 : ∀ k, |g' k| ≤ S) :
    |(∑ k, w k * exp (g k)) - ∑ k, w' k * exp (g' k)| ≤ (4 * D + Fintype.card κ * exp (2 * S)) * δ * ∑ k, w' k * exp (g' k) := by
  set μ := ∑ k, w' k * exp (g' k) with hμ
  have μ0 : 0 < μ := mix_pos hw' g'
  set R := (Fintype.card κ : ℝ) * exp (2 * S) with hR
  have R0 : 0 ≤ R := by positivity
  -- each part's number is at most `e^(2S)` times the mixture's
  have big (k : κ) : exp (g' k) ≤ exp (2 * S) * μ := by
    have : ∑ j, w' j * exp (g' k) ≤ ∑ j, w' j * (exp (2 * S) * exp (g' j)) := by
      refine Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (hw'.1 j)
      rw [← exp_add]
      exact exp_le_exp.mpr (by linarith [(abs_le.mp (h3 k)).2, (abs_le.mp (h3 j)).1])
    rw [← Finset.sum_mul, hw'.2, one_mul] at this
    refine this.trans (le_of_eq ?_)
    rw [hμ, Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
  have A : ∑ k, |w k - w' k| * exp (g' k) ≤ R * δ * μ := by
    calc _ ≤ ∑ _k : κ, δ * (exp (2 * S) * μ) := Finset.sum_le_sum fun k _ => mul_le_mul (h1 k) (big k) (exp_pos _).le h0
      _ = R * δ * μ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, hR]; ring
  have B : ∑ k, w k * exp (g' k) ≤ 2 * μ := by
    have : ∑ k, w k * exp (g' k) ≤ ∑ k, |w k - w' k| * exp (g' k) + μ := by
      rw [hμ, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun k _ => ?_
      have := mul_le_mul_of_nonneg_right (le_abs_self (w k - w' k)) (exp_pos (g' k)).le
      linarith
    have := mul_le_mul_of_nonneg_right hs μ0.le
    linarith
  have Dδ : 0 ≤ D * δ := mul_nonneg hD h0
  have C (k : κ) : |exp (g k) - exp (g' k)| ≤ 2 * (D * δ) * exp (g' k) := by
    have h := Real.abs_exp_sub_one_le ((h2 k).trans hD1)
    have e : exp (g k) - exp (g' k) = exp (g' k) * (exp (g k - g' k) - 1) := by rw [mul_sub, ← exp_add]; ring_nf
    rw [e, abs_mul, abs_of_pos (exp_pos _)]
    have := mul_le_mul_of_nonneg_left (h.trans (mul_le_mul_of_nonneg_left (h2 k) zero_le_two)) (exp_pos (g' k)).le
    linarith
  have e : (∑ k, w k * exp (g k)) - μ = ∑ k, (w k * (exp (g k) - exp (g' k)) + (w k - w' k) * exp (g' k)) := by
    rw [hμ, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun k _ => by ring
  rw [e]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc _ ≤ ∑ k, (2 * (D * δ) * (w k * exp (g' k)) + |w k - w' k| * exp (g' k)) := by
        refine Finset.sum_le_sum fun k _ => (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_mul, abs_of_nonneg (hw.1 k), abs_of_pos (exp_pos (g' k))]
        have := mul_le_mul_of_nonneg_left (C k) (hw.1 k)
        linarith
    _ = 2 * (D * δ) * ∑ k, w k * exp (g' k) + ∑ k, |w k - w' k| * exp (g' k) := by rw [Finset.sum_add_distrib, Finset.mul_sum]
    _ ≤ _ := by
        have := mul_le_mul_of_nonneg_left B (by linarith : 0 ≤ 2 * (D * δ))
        linarith

/-- **What is lost on a box** of mixture_highest_peak.rst, for failures and running units and any number of Weibulls: on the bounded set of numbers `β ≤ b ≤ β₁`, `|b y_i - c| ≤ Z` there is a `K` that depends on these and the data alone, so that for every size
`δ ≤ 1 / K` the following holds. Take a point `(w, θ)` and planes that touch at points `p i k` within `δ` of the `θ k`, and let `μ` be the mixture's own values at a point `(w', θ')` within `δ`, weights included. Then the bound of Theorem 5 (b) taken at
`(w, θ)` is at most `ℓ + K δ²` there. (Bound (b) is taken at one corner of each part's box and one of the weights' range, which together are a point of the box.) -/
theorem loss_on_box (hn : ∀ i, 0 ≤ n i) (fd : ι → Bool) (y : ι → ℝ) {β β₁ Z : ℝ} (hβ : 0 < β) : ∃ K, 0 < K ∧ ∀ δ, 0 ≤ δ → K * δ ≤ 1 → ∀ (w w' : κ → ℝ) (θ θ' : κ → ℝ × ℝ) (p : ι → κ → ℝ × ℝ),
    Weights w → Weights w' → (∀ k, |w k - w' k| ≤ δ) → (∀ k, β ≤ (θ k).1 ∧ β ≤ (θ' k).1 ∧ (θ' k).1 ≤ β₁) → (∀ i k, β ≤ (p i k).1) →
    (∀ i k, |(θ k).1 * y i - (θ k).2| ≤ Z ∧ |(θ' k).1 * y i - (θ' k).2| ≤ Z ∧ |(p i k).1 * y i - (p i k).2| ≤ Z) →
    (∀ k, |(θ k).1 - (θ' k).1| ≤ δ ∧ |(θ k).2 - (θ' k).2| ≤ δ) → (∀ i k, |(θ k).1 - (p i k).1| ≤ δ ∧ |(θ k).2 - (p i k).2| ≤ δ) →
    let μ := fun i => ∑ k, w' k * exp (hh (fd i) (y i) (θ' k))
    ∑ i, n i * log (μ i) - ∑ i, n i + ∑ k, w k * ∑ i, n i / μ i * exp (hh (fd i) (y i) (p i k) + h1 (fd i) (y i) (p i k) (θ k - p i k)) ≤
      mixH n w (fun i k => hh (fd i) (y i) (θ k)) + K * δ ^ 2 := by
  choose C C0 hC using fun i => weibull_smooth (Z := Z) (fd i) (y i) hβ
  set D := ∑ i, C i with hD
  have D0 : 0 ≤ D := Finset.sum_nonneg fun i _ => C0 i
  have CD (i : ι) : C i ≤ D := Finset.single_le_sum (f := C) (fun i _ => C0 i) (Finset.mem_univ i)
  set S := |log β| + |log β₁| + Z + exp Z
  set R := (Fintype.card κ : ℝ) * exp (2 * S) with hR
  have R0 : 0 ≤ R := by positivity
  set E := 4 * D + R with hE
  set N := ∑ i, n i with hN
  have N0 : 0 ≤ N := Finset.sum_nonneg fun i _ => hn i
  have P0 : 0 ≤ N * (5 * D + 5 * E ^ 2) := by positivity
  refine ⟨3 * (E + 1) + N * (5 * D + 5 * E ^ 2), by positivity, fun δ δ0 hδ w w' θ θ' p hw hw' dw hb hbp hz dθ dp => ?_⟩
  intro μ
  have Pδ := mul_nonneg P0 δ0
  have Dδ := mul_nonneg D0 δ0
  have Rδ := mul_nonneg R0 δ0
  have small : 3 * (4 * (D * δ) + R * δ + δ) ≤ 1 := by rw [hE] at hδ; linarith
  have near (i : ι) : |(∑ k, w k * exp (hh (fd i) (y i) (θ k))) - μ i| ≤ (E * δ) * μ i :=
    values_near hw hw' δ0 D0 (by linarith) (by rw [← hR]; linarith) dw
      (fun k => ((hC i _ _ (hb k).2.1 (hb k).1 (hz i k).2.1 (hz i k).1 δ (dθ k).1 (dθ k).2).1).trans (mul_le_mul_of_nonneg_right (CD i) δ0))
      fun k => weibull_size (fd i) (y i) hβ (hb k).2.1 (hb k).2.2 (hz i k).2.1
  have plane (i : ι) (k : κ) : hh (fd i) (y i) (p i k) + h1 (fd i) (y i) (p i k) (θ k - p i k) ≤ hh (fd i) (y i) (θ k) + D * δ ^ 2 :=
    ((hC i _ _ (hbp i k) (hb k).1 (hz i k).2.2 (hz i k).1 δ (dp i k).1 (dp i k).2).2).trans (by linarith [mul_le_mul_of_nonneg_right (CD i) (sq_nonneg δ)])
  have eps : D * δ ^ 2 ≤ 1 := by
    have : D * δ * δ ≤ 1 * 1 := mul_le_mul (by linarith) (by linarith) δ0 zero_le_one
    linarith
  have h := loss_at hn (fun i => mix_pos hw' fun k => hh (fd i) (y i) (θ' k)) hw (by positivity) eps plane (δ := E * δ) (by rw [hE]; linarith) near
  have r : 0 ≤ 3 * (E + 1) * δ ^ 2 := by positivity
  rw [← hN] at h
  have e : N * (5 * (D * δ ^ 2) + 5 * (E * δ) ^ 2) = N * (5 * D + 5 * E ^ 2) * δ ^ 2 := by ring
  rw [e] at h
  linarith

end Surpyval.MixtureHighestPeakHeight

#print axioms Surpyval.MixtureHighestPeakHeight.box_height
#print axioms Surpyval.MixtureHighestPeakHeight.box_height_polygon
#print axioms Surpyval.MixtureHighestPeakHeight.point_height
#print axioms Surpyval.MixtureHighestPeakHeight.endless_box
#print axioms Surpyval.MixtureHighestPeakHeight.loss_on_box
#print axioms Surpyval.MixtureHighestPeakHeight.families_concave
