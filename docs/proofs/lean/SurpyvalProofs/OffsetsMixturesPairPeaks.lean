import SurpyvalProofs.OffsetsMixturesPairs

/-!
# How many peaks a mixture of two laws with a place and a scale can have: the theorem

Theorem 15 of `docs/proofs/offsets_mixtures.rst` for the Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel and
GumbelLEV (`Law` and `Axis` of `OffsetsMixturesLaws`). A part is `(a, b)` with `z = a + b y`, `y` the age or its log.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesPairPeaks

open FirstPageRows OffsetsMixturesTwoParts OffsetsMixturesPairs OffsetsMixturesLaws
open OffsetsMixturesHeld (stdLaw stdLaw_φ)

/-- The log-likelihood of one failure at each of the ages `x`, under a mixture of two parts: `q` is the weight of the second
part, the `(a, b)` of the first and the `(a, b)` of the second. -/
noncomputable def twoLaws {ι : Type*} [Fintype ι] (l : Law) (t : Axis) (x : ι → ℝ) (q : Q) : ℝ :=
  ∑ i, log ((1 - q.1) * linef l.g t q.2.1.1 q.2.1.2 (x i) + q.1 * linef l.g t q.2.2.1 q.2.2.2 (x i))

/-- The age with the time `y` on the axis. -/
noncomputable def ageAt : Axis → ℝ → ℝ
  | .age, y => y
  | .logAge, y => exp y

lemma ageAt_y (t : Axis) (y : ℝ) : t.y (ageAt t y) = y := by cases t <;> simp [ageAt, Axis.y]

lemma ageAt_has (t : Axis) (y : ℝ) : t.Has (ageAt t y) := by
  cases t
  · trivial
  · exact exp_pos y

lemma ageAt_injective (t : Axis) : Function.Injective (ageAt t) := fun a b h => by rw [← ageAt_y t a, h, ageAt_y]

/-- The age of failure `k`: `k.1 - δ` or `k.1 + δ` on the axis. -/
noncomputable def pairAge (t : Axis) {K : ℕ} (δ : ℝ) (k : Fin K × Bool) : ℝ := ageAt t (((k.1 : ℕ) : ℝ) + side k.2 * δ)

/-- From the units of the pair `j` to the two parts. -/
noncomputable def toParts (j δ : ℝ) (q : Q) : Q := (q.1, (-q.2.2.1, q.2.2.2), (-(q.2.1.1 + q.2.1.2 / δ * j), q.2.1.2 / δ))

lemma pairs_is (l : Law) (t : Axis) {K : ℕ} (j : Fin K) {δ : ℝ} (hδ : 0 < δ) {q : Q} (hq : q ∈ room) :
    pairs (stdLaw l) K j δ q = twoLaws l t (pairAge (K := K) t δ) (toParts ((j : ℕ) : ℝ) δ q) +
      ∑ k : Fin K × Bool, ((if k.1 = j then log δ else 0) - log (t.J (pairAge t δ k))) := by
  obtain ⟨⟨w0, w1⟩, h2, h1⟩ := hq
  have w1 : 0 < 1 - q.1 := sub_pos.mpr w1
  have h2 : 0 < q.2.1.2 := h2
  have h1 : 0 < q.2.2.2 := h1
  rw [pairs, twoLaws, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hJ : 0 < t.J (pairAge t δ k) := Axis.J_pos (ageAt_has t _)
  have hy : t.y (pairAge t δ k) = ((k.1 : ℕ) : ℝ) + side k.2 * δ := ageAt_y t _
  simp only [toParts, linef, hy, stdLaw_φ]
  rw [show q.2.1.2 * (((((k.1 : ℕ) : ℝ) - ((j : ℕ) : ℝ)) + side k.2 * δ) / δ) - q.2.1.1 =
      -(q.2.1.1 + q.2.1.2 / δ * ((j : ℕ) : ℝ)) + q.2.1.2 / δ * (((k.1 : ℕ) : ℝ) + side k.2 * δ) by field_simp; ring,
    show q.2.2.2 * (((k.1 : ℕ) : ℝ) + side k.2 * δ) - q.2.2.1 = -q.2.2.1 + q.2.2.2 * (((k.1 : ℕ) : ℝ) + side k.2 * δ) by ring]
  have p1 := l.ok.pos (-q.2.2.1 + q.2.2.2 * (((k.1 : ℕ) : ℝ) + side k.2 * δ))
  have p2 := l.ok.pos (-(q.2.1.1 + q.2.1.2 / δ * ((j : ℕ) : ℝ)) + q.2.1.2 / δ * (((k.1 : ℕ) : ℝ) + side k.2 * δ))
  generalize l.g (-q.2.2.1 + q.2.2.2 * (((k.1 : ℕ) : ℝ) + side k.2 * δ)) = A at p1 ⊢
  generalize l.g (-(q.2.1.1 + q.2.1.2 / δ * ((j : ℕ) : ℝ)) + q.2.1.2 / δ * (((k.1 : ℕ) : ℝ) + side k.2 * δ)) = B at p2 ⊢
  have e : (1 - q.1) * (q.2.2.2 * A * t.J (pairAge t δ k)) + q.1 * (q.2.1.2 / δ * B * t.J (pairAge t δ k)) =
      ((1 - q.1) * (q.2.2.2 * A) + q.1 * (q.2.1.2 / δ * B)) * t.J (pairAge t δ k) := by ring
  rw [e, log_mul (by positivity) hJ.ne']; ring

lemma pairs_continuous (L : FirstPageLaw.Law) {K : ℕ} (j : Fin K) {δ : ℝ} (hδ : 0 < δ) : ContinuousOn (pairs L K j δ) room := by
  have dens (y c : ℝ) : Continuous fun p : ℝ × ℝ => p.2 / c * L.φ (p.2 * y - p.1) := by
    have h1 : Continuous fun p : ℝ × ℝ => L.φ (p.2 * y - p.1) := L.continuous_φ.comp (by fun_prop)
    have h2 : Continuous fun p : ℝ × ℝ => p.2 / c := by fun_prop
    exact h2.mul h1
  have term (k : Fin K × Bool) : ContinuousOn (fun q : Q => log ((1 - q.1) * (q.2.2.2 * L.φ (q.2.2.2 * (((k.1 : ℕ) : ℝ) + side k.2 * δ) - q.2.2.1)) +
      q.1 * (q.2.1.2 / δ * L.φ (q.2.1.2 * (((((k.1 : ℕ) : ℝ) - ((j : ℕ) : ℝ)) + side k.2 * δ) / δ) - q.2.1.1)))) room := by
    have a1 : Continuous fun q : Q => q.2.2.2 * L.φ (q.2.2.2 * (((k.1 : ℕ) : ℝ) + side k.2 * δ) - q.2.2.1) :=
      ((dens (((k.1 : ℕ) : ℝ) + side k.2 * δ) 1).comp continuous_snd.snd).congr fun q => by simp only [Function.comp, div_one]
    have a2 : Continuous fun q : Q => q.2.1.2 / δ * L.φ (q.2.1.2 * (((((k.1 : ℕ) : ℝ) - ((j : ℕ) : ℝ)) + side k.2 * δ) / δ) - q.2.1.1) :=
      (dens _ δ).comp continuous_snd.fst
    have a3 : Continuous fun q : Q => 1 - q.1 := continuous_const.sub continuous_fst
    refine ((a3.mul a1).add (continuous_fst.mul a2)).continuousOn.log fun q ⟨⟨w0, w1⟩, h2, h1⟩ => ?_
    have b1 := mul_pos (sub_pos.mpr w1) (density_pos L h1 (((k.1 : ℕ) : ℝ) + side k.2 * δ))
    have b2 := mul_pos w0 (mul_pos (div_pos (show 0 < q.2.1.2 from h2) hδ)
      (L.φ_pos (q.2.1.2 * (((((k.1 : ℕ) : ℝ) - ((j : ℕ) : ℝ)) + side k.2 * δ) / δ) - q.2.1.1)))
    exact (add_pos b1 b2).ne'
  exact continuousOn_finsetSum _ fun k _ => (term k).add continuousOn_const

/-- A local maximum in the units of the pair is one in the two parts. -/
lemma local_parts {G : Q → ℝ} {j δ c : ℝ} (hδ : 0 < δ) {q : Q} (h : IsLocalMax (fun q => G (toParts j δ q) + c) q) :
    IsLocalMax G (toParts j δ q) := by
  have hc : Continuous fun q : Q => ((q.1, (-(q.2.2.1 + q.2.2.2 * j), q.2.2.2 * δ), (-q.2.1.1, q.2.1.2)) : Q) := by fun_prop
  have e (q : Q) : (((toParts j δ q).1, (-((toParts j δ q).2.2.1 + (toParts j δ q).2.2.2 * j), (toParts j δ q).2.2.2 * δ),
      (-(toParts j δ q).2.1.1, (toParts j δ q).2.1.2)) : Q) = q := by
    obtain ⟨w, ⟨a, b⟩, ⟨a', b'⟩⟩ := q
    simp only [toParts, Prod.mk.injEq, true_and, neg_neg]
    refine ⟨⟨by ring, by field_simp⟩, trivial⟩
  have h3 := hc.tendsto (toParts j δ q)
  rw [e] at h3
  filter_upwards [h3.eventually h] with z hz
  have e2 : toParts j δ ((z.1, (-(z.2.2.1 + z.2.2.2 * j), z.2.2.2 * δ), (-z.2.1.1, z.2.1.2)) : Q) = z := by
    obtain ⟨w, ⟨a, b⟩, ⟨a', b'⟩⟩ := z
    simp only [toParts, Prod.mk.injEq, true_and, neg_neg]
    refine ⟨by field_simp; ring, by field_simp⟩
  rw [e2] at hz; linarith

/-- **Theorem 15** of offsets_mixtures.rst: for every `K` of 3 or more there are `2 K` exact failures, at different ages, on which
a mixture of two Weibulls, LogNormals, LogLogistics, Normals, Logistics, Gumbels or GumbelLEVs has at least `K` peaks, all of
them with both weights and both scales above 0. At each peak the second part is the narrower one (`b` is 1 over the scale), and
its place `-a / b` is within a quarter of `j`: so the peaks are different mixtures, whatever their parts are called. -/
theorem pairs_many_peaks (l : Law) (t : Axis) {K : ℕ} (hK : 3 ≤ K) :
    ∃ x : Fin K × Bool → ℝ, Function.Injective x ∧ (∀ k, t.Has (x k)) ∧ ∃ q : Fin K → Q, ∀ j, 0 < (q j).1 ∧ (q j).1 < 1 ∧
      0 < (q j).2.1.2 ∧ (q j).2.1.2 < (q j).2.2.2 ∧ |-(q j).2.2.1 / (q j).2.2.2 - ((j : ℕ) : ℝ)| < 1 / 4 ∧ IsLocalMax (twoLaws l t x) (q j) := by
  have each : ∀ j ∈ (Finset.univ : Finset (Fin K)), ∀ᶠ δ : ℝ in 𝓝[>] 0, ∃ q : Q, q ∈ room ∧ q.2.2.2 < q.2.1.2 / δ ∧
      |δ * q.2.1.1 / q.2.1.2| < 1 / 4 ∧ IsLocalMax (pairs (stdLaw l) K j δ) q := by
    intro j _
    obtain ⟨q₀, hq₀, htop⟩ := apart_top (stdLaw l) hK j
    have hb1 : 0 < q₀.2.2.2 := hq₀.2.2
    have hb2 : 0 < q₀.2.1.2 := hq₀.2.1
    -- a neighbourhood in which the two parts are of the size that they have at `q₀`
    have hN : room ∩ ({q : Q | q.2.2.2 < 2 * q₀.2.2.2} ∩ ({q : Q | q₀.2.1.2 / 2 < q.2.1.2} ∩ {q : Q | |q.2.1.1| < |q₀.2.1.1| + 1})) ∈ 𝓝 q₀ := by
      refine inter_mem (isOpen_room.mem_nhds hq₀) (inter_mem ?_ (inter_mem ?_ ?_))
      · exact (continuous_snd.snd.snd.tendsto q₀).eventually (gt_mem_nhds (by linarith))
      · exact (continuous_snd.fst.snd.tendsto q₀).eventually (lt_mem_nhds (by linarith))
      · exact (continuous_snd.fst.fst.abs.tendsto q₀).eventually (gt_mem_nhds (by linarith))
    obtain ⟨d, hd, hdN⟩ := Metric.mem_nhds_iff.mp hN
    have hball : Metric.closedBall q₀ (d / 2) ⊆ room ∩ _ := (Metric.closedBall_subset_ball (half_lt_self hd)).trans hdN
    have lim := peak_of_limit (l := 𝓝[>] (0 : ℝ)) (F := pairs (stdLaw l) K j) (g := apart (stdLaw l) K j) (isCompact_closedBall q₀ (d / 2))
      Metric.isOpen_ball Metric.ball_subset_closedBall (Metric.mem_ball_self (half_pos hd))
      (fun q hq => htop q (hball hq.1).1 fun hc => hq.2 (hc ▸ Metric.mem_ball_self (half_pos hd)))
      (fun q hq => pairs_lim (stdLaw l) j (hball hq).1)
      (by filter_upwards [self_mem_nhdsWithin] with δ hδ using (pairs_continuous (stdLaw l) j hδ).mono fun q hq => (hball hq).1)
    have s1 : ∀ᶠ δ : ℝ in 𝓝[>] 0, δ < q₀.2.1.2 / 2 / (2 * q₀.2.2.2) := mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (by positivity))
    have s2 : ∀ᶠ δ : ℝ in 𝓝[>] 0, δ < 1 / 4 * (q₀.2.1.2 / 2) / (|q₀.2.1.1| + 1) := mem_nhdsWithin_of_mem_nhds (Iio_mem_nhds (by positivity))
    filter_upwards [lim, s1, s2, self_mem_nhdsWithin] with δ ⟨q, hq⟩ h1 h2 hδ
    have hδ : 0 < δ := hδ
    obtain ⟨m0, m1, m2, m3⟩ := hball (Metric.ball_subset_closedBall hq.1)
    have m1 : q.2.2.2 < 2 * q₀.2.2.2 := m1
    have m2 : q₀.2.1.2 / 2 < q.2.1.2 := m2
    have m3 : |q.2.1.1| < |q₀.2.1.1| + 1 := m3
    have hb : 0 < q.2.1.2 := by linarith
    refine ⟨q, m0, ?_, ?_, hq.isLocalMax Metric.isOpen_ball Metric.ball_subset_closedBall⟩
    · rw [lt_div_iff₀ hδ]
      rw [lt_div_iff₀ (by positivity)] at h1
      nlinarith
    · rw [abs_div, abs_mul, abs_of_pos hδ, abs_of_pos hb, div_lt_iff₀ hb]
      rw [lt_div_iff₀ (by positivity)] at h2
      have : δ * |q.2.1.1| ≤ δ * (|q₀.2.1.1| + 1) := mul_le_mul_of_nonneg_left m3.le hδ.le
      linarith
  have hsmall : ∀ᶠ δ : ℝ in 𝓝[>] 0, δ ∈ Ioo (0 : ℝ) (1 / 4) := Ioo_mem_nhdsGT (by norm_num)
  obtain ⟨δ, h1, hδ, hδ4⟩ := (((Finset.eventually_all _).mpr each).and hsmall).exists
  refine ⟨pairAge t δ, ?_, fun k => ageAt_has t _, ?_⟩
  · rintro ⟨a, s⟩ ⟨b, s'⟩ h
    have h := ageAt_injective t h
    simp only at h
    have hab : a = b := by
      have h3 : |((a : ℕ) : ℝ) - ((b : ℕ) : ℝ)| < 1 := by
        have : ((a : ℕ) : ℝ) - ((b : ℕ) : ℝ) = (side s' - side s) * δ := by linarith
        rw [this, abs_mul, abs_of_pos hδ]
        have : |side s' - side s| ≤ 2 := by cases s <;> cases s' <;> norm_num [side]
        nlinarith
      have h4 : |((a : ℕ) : ℤ) - ((b : ℕ) : ℤ)| < 1 := by exact_mod_cast h3
      have h5 := Int.abs_lt_one_iff.mp h4
      exact Fin.ext (by omega)
    subst hab
    have h6 : side s = side s' := mul_right_cancel₀ hδ.ne' (by linarith)
    have : s = s' := by cases s <;> cases s' <;> first | rfl | (norm_num [side] at h6)
    rw [this]
  · choose q hq using fun j => h1 j (Finset.mem_univ j)
    refine ⟨fun j => toParts ((j : ℕ) : ℝ) δ (q j), fun j => ?_⟩
    obtain ⟨⟨⟨w0, w1⟩, r2, r1⟩, a1, a2, a3⟩ := hq j
    have r2 : 0 < (q j).2.1.2 := r2
    refine ⟨w0, w1, r1, a1, ?_, local_parts (G := twoLaws l t (pairAge t δ)) hδ (c := ∑ k : Fin K × Bool, ((if k.1 = j then log δ else 0) - log (t.J (pairAge t δ k)))) ?_⟩
    · have e : -(toParts ((j : ℕ) : ℝ) δ (q j)).2.2.1 / (toParts ((j : ℕ) : ℝ) δ (q j)).2.2.2 - ((j : ℕ) : ℝ) = δ * (q j).2.1.1 / (q j).2.1.2 := by
        simp only [toParts]; field_simp; ring
      rw [e]; exact a2
    · have hmem : room ∈ 𝓝 (q j) := isOpen_room.mem_nhds ⟨⟨w0, w1⟩, r2, r1⟩
      filter_upwards [a3, hmem] with z hz hzr
      have e1 := pairs_is l t j hδ hzr
      have e2 := pairs_is l t j hδ (show q j ∈ room from ⟨⟨w0, w1⟩, r2, r1⟩)
      rw [← e1, ← e2]; exact hz

end Surpyval.OffsetsMixturesPairPeaks

#print axioms Surpyval.OffsetsMixturesPairPeaks.pairs_many_peaks
