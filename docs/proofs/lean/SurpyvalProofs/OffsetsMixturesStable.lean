import SurpyvalProofs.OffsetsMixturesLogNormal

/-!
# Many peaks with an offset: what survives a small change of the data

For Theorems 6, 7 and 7a of `docs/proofs/offsets_mixtures.rst`. In place of (B) of the page, which asks for uniform limits, the
Lean proof counts peaks by a *zigzag*: places `l₀ < m₀ < l₁ < m₁ < ...` at which the best log-likelihood is low, high, low, and
so on. Between two lows there is a peak, and a zigzag needs limits at its finitely many places only.

* `best_stable`: where concave functions `F r` go to `g` and `g` has one highest place, the highest places and values of `F r` go to
  those of `g`.
* `Sample`: exact failures at two ages or more; `prof`: the best log-likelihood at an offset; `best`: where it is.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesStable

open OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetsMixturesProfile OffsetsMixturesLogNormal FirstPageRows

/-! ## Limits of concave functions -/

section
variable {X E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- What holds near each place of a compact set holds on all of it. -/
lemma on_compact {l : Filter X} {K : Set E} (hK : IsCompact K) {Q : X → E → Prop}
    (h : ∀ q ∈ K, ∀ᶠ z : X × E in l ×ˢ 𝓝 q, Q z.1 z.2) : ∀ᶠ r in l, ∀ q ∈ K, Q r q := by
  have h1 : ∀ q ∈ K, ∃ A ∈ l, ∃ B ∈ 𝓝 q, ∀ r ∈ A, ∀ y ∈ B, Q r y := fun q hq => by
    obtain ⟨A, hA, B, hB, hAB⟩ := Filter.mem_prod_iff.mp (h q hq)
    exact ⟨A, hA, B, hB, fun r hr y hy => hAB (mk_mem_prod hr hy)⟩
  choose! A hA B hB hAB using h1
  obtain ⟨t, htK, ht⟩ := hK.elim_nhds_subcover B hB
  filter_upwards [(Filter.biInter_finset_mem t).mpr fun q hq => hA q (htK q hq)] with r hr q hq
  obtain ⟨p, hp, hqp⟩ := mem_iUnion₂.mp (ht hq)
  exact hAB p (htK p hp) r (mem_iInter₂.mp hr p hp) q hqp

variable [ProperSpace E]

/-- Concave functions `F r` that go to `g`, which has one highest place `q₀`: a highest place of `F r` is in the end in any
neighbourhood of `q₀`, its value is below any number above `g q₀`, and there is one if `F r` is continuous. -/
theorem best_stable {l : Filter X} {F : X → E → ℝ} {g : E → ℝ} {U : Set E} (hU : IsOpen U) {q₀ : E} (hq₀ : q₀ ∈ U)
    (hg : ∀ q ∈ U, q ≠ q₀ → g q < g q₀) (hc : ∀ q ∈ U, Tendsto (fun z : X × E => F z.1 z.2) (l ×ˢ 𝓝 q) (𝓝 (g q)))
    (hF : ∀ᶠ r in l, ConcaveOn ℝ U (F r)) {O : Set E} (hO : O ∈ 𝓝 q₀) {c : ℝ} (hcg : g q₀ < c) :
    ∀ᶠ r in l, (∀ q, Highest (F r) U q → q ∈ O ∧ F r q < c) ∧ (ContinuousOn (F r) U → ∃ q, Highest (F r) U q) := by
  obtain ⟨d, hd, hdU⟩ := Metric.mem_nhds_iff.mp (inter_mem hO (hU.mem_nhds hq₀))
  have he0 : 0 < d / 2 := half_pos hd
  have hball : Metric.closedBall q₀ (d / 2) ⊆ O ∩ U := (Metric.closedBall_subset_ball (half_lt_self hd)).trans hdU
  have hF0 : Tendsto (fun r => F r q₀) l (𝓝 (g q₀)) := (hc q₀ hq₀).comp (tendsto_id.prodMk tendsto_const_nhds)
  have key : ∀ᶠ r in l, ∀ q ∈ Metric.sphere q₀ (d / 2), F r q < F r q₀ := by
    refine on_compact (isCompact_sphere _ _) fun q hq => ?_
    have hqU := (hball (Metric.sphere_subset_closedBall hq)).2
    have hne : q ≠ q₀ := fun h => by rw [h, Metric.mem_sphere, dist_self] at hq; exact he0.ne hq
    exact (hc q hqU).eventually_lt (hF0.comp tendsto_fst) (hg q hqU hne)
  have low : ∀ᶠ r in l, ∀ q ∈ Metric.closedBall q₀ (d / 2), F r q < c := by
    refine on_compact (isCompact_closedBall _ _) fun q hq => ?_
    refine (hc q (hball hq).2).eventually (gt_mem_nhds ?_)
    rcases eq_or_ne q q₀ with rfl | hne
    · exact hcg
    · exact (hg q (hball hq).2 hne).trans hcg
  filter_upwards [key, low, hF] with r h1 h2 h3
  -- no place outside the ball is as high as `q₀`
  have out : ∀ q ∈ U, q ∉ Metric.closedBall q₀ (d / 2) → F r q < F r q₀ := by
    intro q hq hfar
    rw [Metric.mem_closedBall, not_le] at hfar
    have hr : 0 < dist q q₀ := he0.trans hfar
    set t := d / 2 / dist q q₀ with ht
    have ht0 : 0 < t := div_pos he0 hr
    have ht1 : t < 1 := (div_lt_one hr).mpr hfar
    have hs : (1 - t) • q₀ + t • q ∈ Metric.sphere q₀ (d / 2) := by
      rw [Metric.mem_sphere, dist_eq_norm, show (1 - t) • q₀ + t • q - q₀ = t • (q - q₀) by
        rw [sub_smul, one_smul, smul_sub]; abel, norm_smul, Real.norm_of_nonneg ht0.le, ← dist_eq_norm, ht]
      exact div_mul_cancel₀ _ hr.ne'
    have a1 := h1 _ hs
    have a2 := h3.2 hq₀ hq (sub_nonneg.mpr ht1.le) ht0.le (by ring : 1 - t + t = 1)
    simp only [smul_eq_mul] at a2
    by_contra hn
    nlinarith
  refine ⟨fun q ⟨hq, htop⟩ => ?_, fun hcont => ?_⟩
  · have hin : q ∈ Metric.closedBall q₀ (d / 2) := by
      by_contra hn
      exact absurd (htop q₀ hq₀) (not_le.mpr (out q hq hn))
    exact ⟨(hball hin).1, h2 q hin⟩
  · obtain ⟨q, hq, htop⟩ := (isCompact_closedBall q₀ (d / 2)).exists_isMaxOn ⟨q₀, Metric.mem_closedBall_self he0.le⟩
      (hcont.mono fun q hq => (hball hq).2)
    refine ⟨q, (hball hq).2, fun q' hq' => ?_⟩
    by_cases hin : q' ∈ Metric.closedBall q₀ (d / 2)
    · exact htop hin
    · exact (out q' hq' hin).le.trans (htop (Metric.mem_closedBall_self he0.le))

end

/-! ## Exact failures and the best log-likelihood at an offset -/

variable (L : FirstPageLaw.Law)

/-- The row of `p.2` failures at the age `p.1`. -/
def failRow (p : ℝ × ℝ) : OffRow := ⟨.failedAt p.1, p.2⟩

/-- Exact failures with counts above 0, the first at `x₁`, and not all at one age. -/
structure Sample (x₁ : ℝ) (D : List (ℝ × ℝ)) : Prop where
  pos : ∀ p ∈ D, 0 < p.2
  first : ∀ p ∈ D, x₁ ≤ p.1
  isAge : ∃ p ∈ D, p.1 = x₁
  other : ∃ p ∈ D, p.1 ≠ x₁

/-- What one failure at `x` adds with the offset `γ`. -/
noncomputable def one (x γ : ℝ) (q : ℝ × ℝ) : ℝ := log q.2 + L.h (q.2 * log (x - γ) - q.1) - log (x - γ)

/-- The log-likelihood of exact failures. -/
noncomputable def exact (D : List (ℝ × ℝ)) (γ : ℝ) (q : ℝ × ℝ) : ℝ := total L (D.map failRow) γ q

lemma exact_cons (x r : ℝ) (D : List (ℝ × ℝ)) (γ : ℝ) (q : ℝ × ℝ) : exact L ((x, r) :: D) γ q = r * one L x γ q + exact L D γ q := by
  simp only [exact, total, List.map_cons, List.sum_cons, rowVal, failRow, one]

lemma exact_sum (D : List (ℝ × ℝ)) (γ : ℝ) (q : ℝ × ℝ) : exact L D γ q = (D.map fun p => p.2 * one L p.1 γ q).sum := by
  simp only [exact, total, List.map_map]; rfl

variable {L} {x₁ : ℝ} {D : List (ℝ × ℝ)}

namespace Sample

lemma fits (h : Sample x₁ D) : ∀ r ∈ D.map failRow, r.Fits x₁ := by
  intro r hr
  obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hr
  exact ⟨h.pos p hp, h.first p hp⟩

lemma has (h : Sample x₁ D) : ∃ r ∈ D.map failRow, r.seen = .failedAt x₁ := by
  obtain ⟨p, hp, e⟩ := h.isAge
  exact ⟨failRow p, List.mem_map_of_mem hp, by rw [failRow, e]⟩

lemma not_one (h : Sample x₁ D) : ¬∃ t, ∀ r ∈ D.map failRow, Explains t r := by
  rintro ⟨t, ht⟩
  obtain ⟨p, hp, e⟩ := h.isAge
  obtain ⟨p', hp', e'⟩ := h.other
  have h1 : p.1 = t := ht _ (List.mem_map_of_mem hp)
  have h2 : p'.1 = t := ht _ (List.mem_map_of_mem hp')
  exact e' (h2.trans (h1.symm.trans e))

/-- More failures at an age before the first. -/
lemma cons (h : Sample x₁ D) {x r : ℝ} (hx : x < x₁) (hr : 0 < r) : Sample x ((x, r) :: D) where
  pos p hp := by rcases List.mem_cons.mp hp with rfl | hp; exacts [hr, h.pos p hp]
  first p hp := by rcases List.mem_cons.mp hp with rfl | hp; exacts [le_rfl, hx.le.trans (h.first p hp)]
  isAge := ⟨_, List.mem_cons_self, rfl⟩
  other := by
    obtain ⟨p, hp, e⟩ := h.isAge
    exact ⟨p, List.mem_cons_of_mem _ hp, by rw [e]; exact hx.ne'⟩

variable (L) in
lemma continuous (h : Sample x₁ D) : ContinuousOn (fun q : ℝ × (ℝ × ℝ) => exact L D q.1 q.2) (Iio x₁ ×ˢ half) :=
  total_continuous L h.fits

variable (L) in
lemma concave (h : Sample x₁ D) {γ : ℝ} (hγ : γ < x₁) : ConcaveOn ℝ half (exact L D γ) := total_concave L h.fits hγ

end Sample

open Classical in
/-- The best parameters at an offset (`0` where there are none). -/
noncomputable def best (L : FirstPageLaw.Law) (D : List (ℝ × ℝ)) (γ : ℝ) : ℝ × ℝ :=
  if h : ∃ q, q ∈ half ∧ ∀ q' ∈ half, q' ≠ q → exact L D γ q' < exact L D γ q then h.choose else 0

/-- The best log-likelihood at an offset. -/
noncomputable def prof (L : FirstPageLaw.Law) (D : List (ℝ × ℝ)) (γ : ℝ) : ℝ := exact L D γ (best L D γ)

variable (L) in
lemma best_spec (h : Sample x₁ D) : OneBest (exact L D) (Iio x₁) half (best L D) := by
  obtain ⟨p, hp⟩ := offset_one_best L h.fits h.has h.not_one
  intro γ hγ
  have hex : ∃ q, q ∈ half ∧ ∀ q' ∈ half, q' ≠ q → exact L D γ q' < exact L D γ q := ⟨p γ, hp γ hγ⟩
  have e : best L D γ = hex.choose := dite_eq_left hex
  rw [e]; exact hex.choose_spec

variable (L) in
lemma best_highest (h : Sample x₁ D) {γ : ℝ} (hγ : γ < x₁) : Highest (exact L D γ) half (best L D γ) :=
  ⟨(best_spec L h γ hγ).1, fun _ hq => (best_spec L h).le hγ hq⟩

variable (L) in
lemma best_continuous (h : Sample x₁ D) : ContinuousOn (best L D) (Iio x₁) :=
  best_moves isOpen_Iio isOpen_half (h.continuous L) (fun _ hγ => h.concave L hγ) (best_spec L h)

variable (L) in
lemma prof_continuous (h : Sample x₁ D) : ContinuousOn (prof L D) (Iio x₁) :=
  profile_continuous isOpen_Iio isOpen_half (h.continuous L) (fun _ hγ => h.concave L hγ) (best_spec L h)

lemma one_continuousAt {x γ : ℝ} (hγ : γ < x) {q : ℝ × ℝ} (hq : q ∈ half) : ContinuousAt (fun z : ℝ × (ℝ × ℝ) => one L x z.1 z.2) (γ, q) := by
  have h1 : ContinuousAt (fun z : ℝ × (ℝ × ℝ) => log (x - z.1)) (γ, q) :=
    ContinuousAt.log (by fun_prop) (by simp only; linarith)
  exact ((ContinuousAt.log (by fun_prop) (ne_of_gt hq)).add (L.continuous_h.continuousAt.comp
    ((by fun_prop : ContinuousAt (fun z : ℝ × (ℝ × ℝ) => z.2.2) (γ, q)).mul h1 |>.sub (by fun_prop)))).sub h1

variable (L) in
/-- A few more failures at `x` hardly change the best at an offset before `x`. -/
lemma prof_persists (h : Sample x₁ D) {x γ : ℝ} (hx : x < x₁) (hγ : γ < x) {c c' : ℝ} (hc : c < prof L D γ) (hc' : prof L D γ < c') :
    ∀ᶠ r in 𝓝[>] (0 : ℝ), c < prof L ((x, r) :: D) γ ∧ prof L ((x, r) :: D) γ < c' := by
  have hγ₁ : γ < x₁ := hγ.trans hx
  obtain ⟨hb, hlt⟩ := best_spec L h γ hγ₁
  have hlim : ∀ q ∈ half, Tendsto (fun z : ℝ × (ℝ × ℝ) => exact L ((x, z.1) :: D) γ z.2) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 (exact L D γ q)) := by
    intro q hq
    have h1 : ContinuousAt (one L x γ) q :=
      ContinuousAt.comp (g := fun z : ℝ × (ℝ × ℝ) => one L x z.1 z.2) (f := fun q => (γ, q)) (one_continuousAt hγ hq) (by fun_prop)
    have h2 : ContinuousAt (exact L D γ) q :=
      ContinuousAt.comp (g := fun z : ℝ × (ℝ × ℝ) => exact L D z.1 z.2) (f := fun q => (γ, q))
        ((h.continuous L).continuousAt ((isOpen_Iio.prod isOpen_half).mem_nhds ⟨hγ₁, hq⟩)) (by fun_prop)
    have h3 : Tendsto (fun z : ℝ × (ℝ × ℝ) => z.1) (𝓝[>] 0 ×ˢ 𝓝 q) (𝓝 0) := tendsto_fst.mono_right nhdsWithin_le_nhds
    have := (h3.mul (h1.tendsto.comp tendsto_snd)).add (h2.tendsto.comp (tendsto_snd (f := 𝓝[>] (0 : ℝ))))
    rw [zero_mul, zero_add] at this
    exact this.congr fun z => (exact_cons L x z.1 D γ z.2).symm
  have hF : ∀ᶠ r in 𝓝[>] (0 : ℝ), ConcaveOn ℝ half (exact L ((x, r) :: D) γ) := by
    filter_upwards [self_mem_nhdsWithin] with r hr using (h.cons hx hr).concave L hγ
  have h1 := best_stable isOpen_half hb hlt hlim hF univ_mem hc'
  have h2 := ((hlim _ hb).comp (tendsto_id.prodMk tendsto_const_nhds)).eventually (lt_mem_nhds hc)
  filter_upwards [h1, h2, self_mem_nhdsWithin] with r a1 a2 hr
  have hS := h.cons hx hr
  exact ⟨lt_of_lt_of_le a2 ((best_highest L hS hγ).2 _ hb), (a1.1 _ (best_highest L hS hγ)).2⟩

end Surpyval.OffsetsMixturesStable
