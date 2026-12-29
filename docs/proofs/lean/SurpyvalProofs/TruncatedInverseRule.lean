import SurpyvalProofs.TruncatedKnownOther

/-!
# The InverseGaussian on failures at known times: the rule

What `docs/proofs/truncated.rst` says after **Theorem 14**: for exact failures in any windows there is a highest point exactly if the log-likelihood rises inwards from the best point of the edges `v = 0` and `u = 0` (`inverse_rises_inwards`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedInverseRule

open TruncatedDefinitions TruncatedTilt TruncatedMembers TruncatedTiltMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedGoesOut
  TruncatedLimitsWhole TruncatedEnough TruncatedFour TruncatedTiltEdges TruncatedTiltCorner TruncatedTiltLimits TruncatedOther TruncatedTiltKnown TruncatedKnownOther

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- The points of the edges at which every row still has a law: all with `v = 0 < u`, and those with `u = 0` where every window has a start. -/
def OnEdge (D : ι → LineRow) (θ : ℝ × ℝ) : Prop := θ ∈ Corner ∧ θ ∉ Inside ∧ (0 < θ.1 ∨ ∀ i, (D i).l ≠ ⊥)

/-- The best of them. -/
def EdgeBest (D : ι → LineRow) (θ : ℝ × ℝ) : Prop := OnEdge D θ ∧ ∀ θ', OnEdge D θ' → inverseGaussian.lik D θ' ≤ inverseGaussian.lik D θ

/-- The log-likelihood rises from `θ₀` on the way to some member. -/
def RisesInwards (D : ι → LineRow) (θ₀ : ℝ × ℝ) : Prop := ∃ θ : Inside, ∀ t ∈ Ioo (0 : ℝ) 1, inverseGaussian.lik D θ₀ < inverseGaussian.lik D ((1 - t) • θ₀ + t • (θ : ℝ × ℝ))

omit [Fintype ι] in
lemma edge_where (hD : ∀ i, (D i).Legal) {θ : ℝ × ℝ} (h : θ ∈ Corner) (h' : 0 < θ.1 ∨ ∀ i, (D i).l ≠ ⊥) : θ ∈ Where inverseGaussian D := fun i => by
  rcases h' with h' | h'
  · exact inverse_finite h' h.2
  · have e := EReal.coe_toReal ((hD i).fair.window.trans_le le_top).ne (h' i)
    have := finite_join (finite_real inverseGaussian θ (D i).l.toReal 0) (inverseShape.finiteR' (by norm_num [inverseShape]) θ h.1 h.2 0)
    rw [e] at this
    exact finite_mono this le_rfl le_top

lemma edge_le (hk : AllKnown D) {θ : ℝ × ℝ} (h : OnEdge D θ) : (inverseGaussian.lik D θ : EReal) ≤ fallingTop inverseGaussian D := by
  obtain ⟨x, y⟩ := θ
  obtain ⟨hc, hn, hl⟩ := h
  refine le_sSup ?_
  rcases hc.1.eq_or_lt with e | e <;> dsimp only at e hl
  · subst e
    have hl := hl.resolve_left (lt_irrefl _)
    exact .inr ⟨(fall_known hk).mpr hl, y, hc.2, by rw [fallEdge_known hl]⟩
  · have : y = 0 := le_antisymm (not_lt.mp fun h => hn ⟨e, h⟩) hc.2
    subst this; exact .inl (.inr ⟨x, e, rfl⟩)

/-- The best limit is reached on an edge. -/
lemma edge_reached (hD : Data D) (hk : AllKnown D) (hN : NoTime D) : ∃ θ₀, OnEdge D θ₀ ∧ fallingTop inverseGaussian D = (inverseGaussian.lik D θ₀ : ℝ) := by
  have hw : inverseShape.w' < 0 := by norm_num [inverseShape]
  have hF := fun i => (hD.legal i).fair
  have := hD.nonempty
  obtain ⟨-, θ, ho, hlim⟩ := ends_sequences (falling_ends inverseShape hw hD hN)
  let u := Ultrafilter.of (atTop : Filter ℕ)
  have hu : (u : Filter ℕ) ≤ atTop := Ultrafilter.of_le _
  have hlim := hlim.mono_left hu
  have up : ∀ M : ℝ, (M : EReal) < fallingTop inverseGaussian D → ∀ᶠ k in (u : Filter ℕ), M ≤ inverseGaussian.lik D (θ k) := fun M hM => by
    filter_upwards [hlim.eventually (lt_mem_nhds hM)] with k hk
    exact (EReal.coe_lt_coe_iff.mp hk).le
  have big : ((inverseGaussian.lik D (1, 0) : ℝ) : EReal) ≤ fallingTop inverseGaussian D := le_sSup (.inl (.inr ⟨1, one_pos, rfl⟩))
  have up1 := up (inverseGaussian.lik D (1, 0) - 1) ((EReal.coe_lt_coe_iff.mpr (by linarith)).trans_le big)
  rcases ways u θ (ho.mono_left hu) with hW | ⟨θ₀, h0, hn, hθ⟩
  · obtain ⟨c, hc, -⟩ := steep_ceiling inverseShape hD hN hW up1
    exact absurd ⟨Classical.arbitrary ι, hk _⟩ hc.2.2
  · have key : (0 < θ₀.1 ∨ ∀ i, (D i).l ≠ ⊥) ∧ ∀ M : ℝ, (M : EReal) < fallingTop inverseGaussian D → M ≤ inverseGaussian.lik D θ₀ := by
      rcases h0.1.eq_or_lt with e1 | e1
      · have hl := (fall_known hk).mp (fall_ceiling inverseShape hF h0 e1.symm (.inr hw) hθ up1).1
        refine ⟨.inr hl, fun M hM => ?_⟩
        have := (fall_ceiling inverseShape hF h0 e1.symm (.inr hw) hθ (up M hM)).2
        rw [fallEdge_known hl] at this
        rwa [show θ₀ = (0, θ₀.2) from Prod.ext e1.symm rfl]
      · exact ⟨.inl e1, fun M hM => ge_of_tendsto (proper_tends inverseShape hF h0 e1 (.inr hw) hθ) (up M hM)⟩
    have edge : OnEdge D θ₀ := ⟨h0, hn, key.1⟩
    refine ⟨θ₀, edge, le_antisymm (not_lt.mp fun hlt => ?_) (edge_le hk edge)⟩
    obtain ⟨M, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hlt
    exact absurd (key.2 M h2) (not_le.mpr (EReal.coe_lt_coe_iff.mp h1))

/-- **The rule after Theorem 14** of truncated.rst. Exact failures in any windows, not all explained by one time, under the InverseGaussian: the edges have a best point, and there is a highest point exactly if the log-likelihood rises inwards from it. -/
theorem inverse_rises_inwards (hD : Data D) (hk : AllKnown D) (hN : ¬ ∃ t : ℝ, Explains D t) :
    (∃ θ₀, EdgeBest D θ₀) ∧ ∀ θ₀, EdgeBest D θ₀ → (HasBest inverseGaussian D ↔ RisesInwards D θ₀) := by
  have := hD.nonempty
  have hN : NoTime D := .inl (known_apart hD hk hN)
  have best := ends_best_iff (tilt_lik_cont inverseShape hD.legal) (falling_ends inverseShape (by norm_num [inverseShape]) hD hN)
  obtain ⟨θ₁, h1, eB⟩ := edge_reached hD hk hN
  have le1 : ∀ θ', OnEdge D θ' → inverseGaussian.lik D θ' ≤ inverseGaussian.lik D θ₁ := fun θ' h => by
    have := edge_le hk h; rw [eB] at this; exact EReal.coe_le_coe_iff.mp this
  refine ⟨⟨θ₁, h1, le1⟩, fun θ₀ h0 => ?_⟩
  have e0 : inverseGaussian.lik D θ₁ = inverseGaussian.lik D θ₀ := le_antisymm (h0.2 _ h1) (le1 _ h0.1)
  rw [e0] at eB
  have inside : ∀ (θ : Inside) (t : ℝ), t ∈ Ioo (0 : ℝ) 1 → (1 - t) • θ₀ + t • (θ : ℝ × ℝ) ∈ Inside := fun θ t ht => by
    have a := h0.1.1; have b := θ.2
    simp only [Inside, Corner, mem_ofPred_eq, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul] at *
    have : 0 < 1 - t := by linarith [ht.2]
    exact ⟨add_pos_of_nonneg_of_pos (mul_nonneg this.le a.1) (mul_pos ht.1 b.1), add_pos_of_nonneg_of_pos (mul_nonneg this.le a.2) (mul_pos ht.1 b.2)⟩
  constructor
  · intro hb
    obtain ⟨θ, hθ⟩ := (show HasBest inverseGaussian D ↔ _ from best).mp hb
    rw [eB] at hθ
    have hθ := EReal.coe_le_coe_iff.mp hθ
    refine ⟨θ, fun t ht => ?_⟩
    have := (known_strict inverseShape.toSlopes hD.legal hk).2 (edge_where hD.legal h0.1.1 h0.1.2.2) (edge_where hD.legal (inner_corner θ.2) (.inl θ.2.1)) (fun e => h0.1.2.1 (e ▸ θ.2)) (sub_pos.mpr ht.2) ht.1 (sub_add_cancel 1 t)
    simp only [smul_eq_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left hθ ht.1.le]
  · rintro ⟨θ, h⟩
    refine (show HasBest inverseGaussian D ↔ _ from best).mpr ⟨⟨_, inside θ (1 / 2) ⟨by norm_num, by norm_num⟩⟩, ?_⟩
    rw [eB]
    exact EReal.coe_le_coe_iff.mpr (h (1 / 2) ⟨by norm_num, by norm_num⟩).le

end Surpyval.TruncatedInverseRule

#print axioms Surpyval.TruncatedInverseRule.inverse_rises_inwards
