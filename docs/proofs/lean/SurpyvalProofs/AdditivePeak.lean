import SurpyvalProofs.AdditiveCeilingFar

/-!
# Additive hazards: a peak next to the fit

Theorem A9 of `docs/proofs/additive_distributional.rst` (`additive_peak_there`). The spreads `1 / s`, with `s` up to `S`, are cut into strips, and on each the
code has ceilings. Say that they show that no such fit is higher than the fit in hand by more than `δ`, and that those with `s ≤ ε` and with `s = S` are lower
than it. Then there is a peak with `s` between `ε` and `S`, at most `δ` above the fit.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditivePeak

open Surpyval.AdditiveDefinitions Surpyval.AdditiveCeiling Surpyval.AdditiveCompact Surpyval.AdditiveCeilingFar

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- The numbers of the likelihood go where the hazards and cumulative hazards go. -/
lemma numLik_tendsto {D : AddData ι p} {X : Type*} {U : Filter X} {h H : X → ι → ℝ} {h' H' : ι → ℝ} (hh : ∀ i, Tendsto (fun x => h x i) U (𝓝 (h' i)))
    (hH : ∀ i, Tendsto (fun x => H x i) U (𝓝 (H' i))) (hpos : ∀ i ∈ D.failed, 0 < h' i) :
    Tendsto (fun x => numLik D (h x) (H x)) U (𝓝 (numLik D h' H')) :=
  (tendsto_finsetSum _ fun i hi => ((hh i).log (hpos i hi).ne').const_mul _).sub (tendsto_finsetSum _ fun i _ => (hH i).const_mul _)

/-- Where `a` goes to minus infinity and `s` stays bounded, the baseline goes away. -/
lemma left_gone (L : Law) {x : ℝ} (hx : 0 < x) {S : ℝ} {a s : ℕ → ℝ} (hs : ∀ n, 0 < s n ∧ s n ≤ S) (ha : Tendsto a atTop atBot) :
    Tendsto (fun n => (lineBase L (a n) (s n)).haz x) atTop (𝓝 0) ∧ Tendsto (fun n => (lineBase L (a n) (s n)).cum x) atTop (𝓝 0) := by
  have hz : Tendsto (fun n => a n + s n * L.y x) atTop atBot := by
    refine tendsto_atBot_mono (fun n => ?_) (tendsto_atBot_add_const_right _ (S * |L.y x|) ha)
    have h1 : s n * L.y x ≤ s n * |L.y x| := mul_le_mul_of_nonneg_left (le_abs_self _) (hs n).1.le
    have h2 : s n * |L.y x| ≤ S * |L.y x| := mul_le_mul_of_nonneg_right (hs n).2 (abs_nonneg _)
    linarith
  refine ⟨?_, L.G_atBot.comp hz⟩
  have h1 : Tendsto (fun n => S * exp (1 + (a n + s n * L.y x)) * L.J x) atTop (𝓝 (S * 0 * L.J x)) :=
    ((tendsto_exp_atBot.comp (tendsto_atBot_add_const_left _ 1 hz)).const_mul S).mul_const _
  rw [mul_zero, zero_mul] at h1
  refine squeeze_zero' (Eventually.of_forall fun n => ?_) ?_ h1
  · exact mul_nonneg (mul_nonneg (hs n).1.le (L.g_pos _).le) (L.J_pos hx).le
  · filter_upwards [hz.eventually_le_atBot 0] with n hn
    simp only [lineBase]
    have h2 := L.g_le hn
    have h3 : s n * L.g (a n + s n * L.y x) ≤ S * exp (1 + (a n + s n * L.y x)) := mul_le_mul (hs n).2 h2 (L.g_pos _).le ((hs n).1.le.trans (hs n).2)
    exact mul_le_mul_of_nonneg_right h3 (L.J_pos hx).le

/-- If every fit with `s` up to `ε` is lower than `lvl` by some margin, then points that are as good as `lvl`, with `s` between `ε` and `S`, do not run off to the left. -/
lemma left_bounded (L : Law) {D : AddData ι p} (hD : D.Legal) (hi : D.Independent) {ε S lo lvl : ℝ} (he : 0 < ε) (hlo : lo < lvl)
    (hsmall : ∀ a β, D.Finite (lineBase L a ε) β → D.logLik (lineBase L a ε) β ≤ lo) :
    ∃ A : ℝ, ∀ a s β, ε ≤ s → s ≤ S → D.Finite (lineBase L a s) β → lvl ≤ D.logLik (lineBase L a s) β → A ≤ a := by
  by_contra hno
  push Not at hno
  choose a s β h1 h2 h3 h4 h5 using fun n : ℕ => hno (-(n : ℝ))
  have ha : Tendsto a atTop atBot := tendsto_atBot_mono (fun n => (h5 n).le) (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop)
  have hgone := fun i => left_gone L (hD.x_pos i) (fun n => ⟨he.trans_le (h1 n), h2 n⟩) ha
  -- the coefficients stay bounded
  obtain ⟨R, hR⟩ := coef_bounded hD hi zero_le_one lvl
  have hev : ∀ᶠ n in atTop, β n ∈ Metric.closedBall (0 : Fin p → ℝ) R := by
    have e1 := eventually_all.2 fun i => ((hgone i).1.eventually_lt_const zero_lt_one)
    have e2 := eventually_all.2 fun i => ((hgone i).2.eventually_lt_const zero_lt_one)
    filter_upwards [e1, e2] with n n1 n2
    exact mem_closedBall_zero_iff.2 (hR _ _ (fun i => ⟨(n1 i).le, (L.G_pos _).le, (n2 i).le⟩) (h3 n) (h4 n))
  obtain ⟨b, -, φ, hφ, hlim⟩ := (isCompact_closedBall (0 : Fin p → ℝ) R).tendsto_subseq' hev.frequently
  have hdot : ∀ i, Tendsto (fun n => β (φ n) ⬝ᵥ D.z i) atTop (𝓝 (b ⬝ᵥ D.z i)) := fun i =>
    ((show Continuous fun q : Fin p → ℝ => q ⬝ᵥ D.z i from continuous_id.dotProduct continuous_const).tendsto b).comp hlim
  have l1 : ∀ i, Tendsto (fun n => D.haz (lineBase L (a (φ n)) (s (φ n))) (β (φ n)) i) atTop (𝓝 (b ⬝ᵥ D.z i)) := fun i => by
    have := ((hgone i).1.comp hφ.tendsto_atTop).add (hdot i); rwa [zero_add] at this
  have l2 : ∀ i, Tendsto (fun n => D.cum (lineBase L (a (φ n)) (s (φ n))) (β (φ n)) i) atTop (𝓝 (D.x i * (b ⬝ᵥ D.z i))) := fun i => by
    have := ((hgone i).2.comp hφ.tendsto_atTop).add ((hdot i).const_mul (D.x i)); rwa [zero_add] at this
  obtain ⟨k1, k2, -⟩ := numbers_limit hD l1 l2 (Eventually.of_forall fun n => (h3 (φ n)).2) (Eventually.of_forall fun n => h4 (φ n))
  have hnn : ∀ i, 0 ≤ b ⬝ᵥ D.z i := fun i => ge_of_tendsto' (l1 i) fun n => ((h3 (φ n)).1 i).1
  -- the same coefficients with `s = ε` come as near to that limit
  have ha' : Tendsto (fun n : ℕ => -(n : ℝ)) atTop atBot := tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop
  have hgone' := fun i => left_gone L (hD.x_pos i) (S := ε) (s := fun _ => ε) (fun n => ⟨he, le_rfl⟩) ha'
  have m1 : ∀ i, Tendsto (fun n : ℕ => D.haz (lineBase L (-(n : ℝ)) ε) b i) atTop (𝓝 (b ⬝ᵥ D.z i)) := fun i => by
    have := (hgone' i).1.add_const (b ⬝ᵥ D.z i); rwa [zero_add] at this
  have m2 : ∀ i, Tendsto (fun n : ℕ => D.cum (lineBase L (-(n : ℝ)) ε) b i) atTop (𝓝 (D.x i * (b ⬝ᵥ D.z i))) := fun i => by
    have := (hgone' i).2.add_const (D.x i * (b ⬝ᵥ D.z i)); rwa [zero_add] at this
  have m3 := (numLik_tendsto (D := D) m1 m2 k1).eventually_const_lt (hlo.trans_le k2)
  obtain ⟨n, hn⟩ := m3.exists
  have hf : D.Finite (lineBase L (-(n : ℝ)) ε) b := by
    have hz : ∀ i, 0 < (lineBase L (-(n : ℝ)) ε).haz (D.x i) := fun i => mul_pos (mul_pos he (L.g_pos _)) (L.J_pos (hD.x_pos i))
    have hc : ∀ i, 0 < (lineBase L (-(n : ℝ)) ε).cum (D.x i) := fun i => L.G_pos _
    refine ⟨fun i => ⟨add_nonneg (hz i).le (hnn i), add_nonneg (hc i).le (mul_nonneg (hD.x_pos i).le (hnn i))⟩, fun i _ => add_pos_of_pos_of_nonneg (hz i) (hnn i)⟩
  exact absurd (hsmall _ _ hf) (not_le.2 hn)

/-- A strip of the code: the range `s1 ≤ s ≤ s2`, balanced `μ`, and the place `A` from which on Theorem A8 is used. -/
structure CodeStrip (ι : Type*) where
  s1 : ℝ
  s2 : ℝ
  μ : ι → ℝ
  A : ℝ

/-- **Theorem A9** of additive_distributional.rst. Let finitely many strips cover the `s` from `ε` to `S`, each with numbers that balance and a place from which on Theorem A8
holds. Let no fit with `s` up to `S` be above `lvl + δ`, let those with `s ≤ ε` and those with `s = S` be at most `lo < lvl`, and let the fit in hand, with `s` up to `S`, have the
log-likelihood `lvl`. Then the log-likelihood has a peak on the support with `s` between `ε` and `S`, at least as high as the fit, and at most `δ` higher. -/
theorem additive_peak_there (L : Law) {D : AddData ι p} (hD : D.Legal) (hi : D.Independent) {ε S lo lvl δ : ℝ} (he : 0 < ε) (hlo : lo < lvl) {strips : List (CodeStrip ι)}
    (hcover : ∀ s, ε ≤ s → s ≤ S → ∃ t ∈ strips, t.s1 ≤ s ∧ s ≤ t.s2)
    (hright : ∀ t ∈ strips, 0 ≤ t.s1 ∧ Balanced D t.μ ∧ RightHolds D L t.μ t.A t.s1 t.s2)
    (hall : ∀ a s β, 0 < s → s ≤ S → D.Finite (lineBase L a s) β → D.logLik (lineBase L a s) β ≤ lvl + δ)
    (hsmall : ∀ a s β, 0 < s → s ≤ ε → D.Finite (lineBase L a s) β → D.logLik (lineBase L a s) β ≤ lo)
    (hlarge : ∀ a β, D.Finite (lineBase L a S) β → D.logLik (lineBase L a S) β ≤ lo)
    (hfit : ∃ a s β, 0 < s ∧ s ≤ S ∧ D.Finite (lineBase L a s) β ∧ D.logLik (lineBase L a s) β = lvl) :
    ∃ m s β, ε < s ∧ s < S ∧ D.Finite (L.base m s) β ∧ lvl ≤ D.logLik (L.base m s) β ∧ D.logLik (L.base m s) β ≤ lvl + δ ∧
      ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (m, s, β), D.Finite (L.base q.1 q.2.1) q.2.2 → D.logLik (L.base q.1 q.2.1) q.2.2 ≤ D.logLik (L.base m s) β := by
  obtain ⟨A1, hA1⟩ := left_bounded L hD hi (S := S) he hlo fun a β hf => hsmall a ε β he le_rfl hf
  -- to the right the ceilings fall below `lvl`
  have hA2 : ∃ A2, ∀ t ∈ strips, ∀ s, t.s1 ≤ s → s ≤ t.s2 → ∀ a, A2 ≤ a → ceil D t.μ (lineBase L a s) ≤ lo := by
    clear hcover
    induction strips with
    | nil => exact ⟨0, fun t ht => absurd ht List.not_mem_nil⟩
    | cons t ts ih =>
      obtain ⟨B, hB⟩ := ih fun t ht => hright t (List.mem_cons_of_mem _ ht)
      obtain ⟨h1, h2, h3⟩ := hright t List.mem_cons_self
      obtain ⟨B', hB'⟩ := right_falls hD h2.1 h1 h3 lo
      refine ⟨max B B', fun t' ht' s a1 a2 a ha => ?_⟩
      rcases List.mem_cons.1 ht' with rfl | ht'
      · exact hB' s a1 a2 a ((le_max_right _ _).trans ha)
      · exact hB t' ht' s a1 a2 a ((le_max_left _ _).trans ha)
  obtain ⟨A2, hA2⟩ := hA2
  have hbox : ∀ a s β, ε ≤ s → s ≤ S → D.Finite (lineBase L a s) β → lvl ≤ D.logLik (lineBase L a s) β → a ∈ Icc A1 A2 := by
    intro a s β h1 h2 hf hl
    refine ⟨hA1 a s β h1 h2 hf hl, ?_⟩
    by_contra hn
    obtain ⟨t, ht, t1, t2⟩ := hcover s h1 h2
    have a1 := additive_ceiling hD (hright t ht).2.1 _ hf
    have a2 := hA2 t ht s t1 t2 a (not_le.1 hn).le
    linarith
  obtain ⟨a0, s0, β0, hs0, hsS, hf0, h0⟩ := hfit
  have hs0ε : ε ≤ s0 := by
    by_contra hn
    have := hsmall a0 s0 β0 hs0 (not_le.1 hn).le hf0
    linarith
  obtain ⟨⟨a, s⟩, hq, β, hf, hmax⟩ := highest_on_compact hD hi (F := fun q : ℝ × ℝ => lineBase L q.1 q.2) (K := Icc A1 A2 ×ˢ Icc ε S) (isCompact_Icc.prod isCompact_Icc)
    (fun i => (lineBase_continuous L _).1.continuousOn) (fun i => (lineBase_continuous L _).2.continuousOn) (fun q _ i => (L.G_pos _).le)
    ⟨(a0, s0), ⟨hbox a0 s0 β0 hs0ε hsS hf0 h0.ge, hs0ε, hsS⟩, β0, hf0⟩
  have hlvl : lvl ≤ D.logLik (lineBase L a s) β := h0.symm.le.trans (hmax (a0, s0) ⟨hbox a0 s0 β0 hs0ε hsS hf0 h0.ge, hs0ε, hsS⟩ β0 hf0)
  have hsε : ε < s := lt_of_le_of_ne hq.2.1 fun e => by
    have := hsmall a s β (he.trans_le hq.2.1) e.symm.le hf
    linarith
  have hsS' : s < S := lt_of_le_of_ne hq.2.2 fun e => by
    have := hlarge a β (by rw [← e]; exact hf)
    rw [← e] at this; linarith
  have hs : 0 < s := he.trans hsε
  have eb : L.base (-a / s) s = lineBase L a s := by
    rw [lineBase_eq]; congr 1; field_simp
  refine ⟨-a / s, s, β, hsε, hsS', by rw [eb]; exact hf, by rw [eb]; exact hlvl, by rw [eb]; exact hall a s β hs hsS'.le hf, ?_⟩
  have hopen : ∀ᶠ q : ℝ × ℝ × (Fin p → ℝ) in 𝓝 (-a / s, s, β), q.2.1 ∈ Ioo ε S :=
    (continuous_snd.fst.tendsto _).eventually (Ioo_mem_nhds hsε hsS')
  filter_upwards [hopen] with q hq' hfq
  rw [eb]
  rw [lineBase_eq] at hfq ⊢
  rcases le_total lvl (D.logLik (lineBase L (-(q.2.1 * q.1)) q.2.1) q.2.2) with h | h
  · exact hmax (-(q.2.1 * q.1), q.2.1) ⟨hbox _ _ _ hq'.1.le hq'.2.le hfq h, hq'.1.le, hq'.2.le⟩ _ hfq
  · exact h.trans hlvl

end Surpyval.AdditivePeak

#print axioms Surpyval.AdditivePeak.additive_peak_there
