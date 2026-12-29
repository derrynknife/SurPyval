import SurpyvalProofs.TruncatedTiltLaws
import SurpyvalProofs.TruncatedGoesOut
import SurpyvalProofs.TruncatedLimitsWhole

/-!
# What the rows tend to at the edges, for the Gamma, the Beta and the InverseGaussian

For Theorems 13 and 14 of `docs/proofs/truncated.rst`: next to the edge `u = 0` (`fall_ceiling`, `fall_near`). The edge `v = 0` is the mirror image where `w` is level (`rise_ceiling`, `rise_near`); where `w` falls every row converges there (`proper_tends`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedTiltEdges

open TruncatedDefinitions TruncatedTilt TruncatedMembers TruncatedTiltMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedGoesOut
  TruncatedLimitsWhole TruncatedEnough TruncatedFour

variable {T : Tilt} {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## The values -/

open Classical in
/-- With `u = 0`: the rows in a window with a start, under the density `exp (-v C + w)`. All other failures are before every age. -/
noncomputable def fallEdge (T : Tilt) (D : ι → LineRow) (v : ℝ) : ℝ := ∑ i, if (D i).l = ⊥ then 0 else T.add (0, v) (D i)

open Classical in
/-- With `v = 0`: the rows in a window with an end, under the density `exp (u A + w)`. All other failures are after every age. -/
noncomputable def riseEdge (T : Tilt) (D : ι → LineRow) (u : ℝ) : ℝ := ∑ i, if (D i).r = ⊤ then 0 else T.add (u, 0) (D i)

omit [Fintype ι] in
/-- No row without an end of its window has a finite end. -/
def RiseAllowed (D : ι → LineRow) : Prop := ∀ i, (D i).r = ⊤ → (D i).stops = ⊤

/-! ## Single rows -/

section
variable {α : Type*} {u : Filter α} {θ : α → Inside} {θ₀ : ℝ × ℝ}

lemma to_corner (h : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Corner] θ₀) :=
  h.mono_right (nhdsWithin_mono _ fun _ => inner_corner)

lemma _root_.Surpyval.TruncatedLimitsRight.Fair.seenPos {row : LineRow} (hF : Fair row) (h : Shape T) (θ : Inside) : 0 < T.seen θ row.seen := by
  cases e : row.seen with
  | «at» y => exact exp_pos _
  | within p q => exact mass_pos (hF.range p q e) (whole h θ.2 p q)

/-- The log of a ratio that goes to 0. -/
lemma tilt_atBot (h : Shape T) {row : LineRow} (hF : Fair row) (ht : Tendsto (fun k => T.seen (θ k) row.seen / T.mass (θ k) row.l row.r) u (𝓝 0)) :
    Tendsto (fun k => T.add (θ k) row) u atBot := by
  have w := fun k => mass_pos hF.window (whole h (θ k).2 row.l row.r)
  have h1 : Tendsto (fun k => T.seen (θ k) row.seen / T.mass (θ k) row.l row.r) u (𝓝[>] 0) := tendsto_nhdsWithin_iff.mpr ⟨ht, .of_forall fun k => div_pos (hF.seenPos h _) (w k)⟩
  refine ((tendsto_log_nhdsGT_zero.comp h1).const_mul_atBot hF.weight).congr fun k => ?_
  simp only [Function.comp_apply, Tilt.add]
  rw [log_div (hF.seenPos h _).ne' (w k).ne']

lemma psi_tends (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) (y : ℝ) : Tendsto (fun k => exp (T.psi (θ k) y)) u (𝓝 (exp (T.psi θ₀ y))) := by
  have : Continuous fun θ : ℝ × ℝ => exp (T.psi θ y) := by unfold Tilt.psi; fun_prop
  exact (this.tendsto θ₀).comp (hθ.mono_right nhdsWithin_le_nhds)

/-- A range adds at most 0. -/
lemma tilt_add_le (h : Shape T) {row : LineRow} (hF : Fair row) (hk : ∀ y, row.seen ≠ .at y) (θ : Inside) : T.add θ row ≤ 0 := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd rfl (hk y)
  | within p q => exact mul_nonpos_of_nonneg_of_nonpos hF.weight.le (sub_nonpos.mpr (log_le_log (mass_pos (hF.range p q rfl) (whole h θ.2 p q)) (mass_mono hF.first hF.last (whole h θ.2 l r))))

/-- Where the integral over the window converges, so does what the row adds. -/
lemma tilt_add_tends (h : Shape T) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) {row : LineRow} (hF : Fair row)
    (hm : ∀ p q : EReal, row.l ≤ p → q ≤ row.r → p < q → Tendsto (fun k => T.mass (θ k) p q) u (𝓝 (T.mass θ₀ p q)) ∧ θ₀ ∈ T.Finite p q) :
    Tendsto (fun k => T.add (θ k) row) u (𝓝 (T.add θ₀ row)) := by
  obtain ⟨w1, w2⟩ := hm row.l row.r le_rfl le_rfl hF.window
  have s : Tendsto (fun k => T.seen (θ k) row.seen) u (𝓝 (T.seen θ₀ row.seen)) ∧ 0 < T.seen θ₀ row.seen := by
    cases e : row.seen with
    | «at» y => exact ⟨psi_tends hθ y, exp_pos _⟩
    | within p q =>
      have h1 := hF.first; have h2 := hF.last
      rw [LineRow.starts, e] at h1; rw [LineRow.stops, e] at h2
      obtain ⟨k1, k2⟩ := hm p q h1 h2 (hF.range p q e)
      exact ⟨k1, mass_pos (hF.range p q e) k2⟩
  exact ((s.1.log s.2.ne').sub (w1.log (mass_pos hF.window w2).ne')).const_mul _

/-- Which integrals converge next to the edge `u = 0`: those from a finite start. -/
lemma mass_tends_right (h : Shape T) (h0 : θ₀ ∈ Corner) (hv : 0 < θ₀.2 ∨ h.w' < 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) {p q : EReal} (hp : p ≠ ⊥) (hpq : p < q) :
    Tendsto (fun k => T.mass (θ k) p q) u (𝓝 (T.mass θ₀ p q)) ∧ θ₀ ∈ T.Finite p q := by
  induction p with
  | bot => exact absurd rfl hp
  | top => exact absurd hpq not_top_lt
  | coe p =>
    have f : θ₀ ∈ T.Finite p ⊤ := by
      rcases hv with hv | hw
      · exact h.finiteR θ₀ h0.1 hv p
      · exact h.finiteR' hw θ₀ h0.1 h0.2 p
    refine ⟨?_, finite_mono f le_rfl le_top⟩
    induction q with
    | bot => exact absurd hpq not_lt_bot
    | top => exact (cont_right h h0 hv p).tendsto.comp (to_corner hθ)
    | coe q => exact (cont_real h h0 p q).tendsto.comp (to_corner hθ)

/-- A window without a start has ever more, and what is from a finite start on stays: next to `u = 0`. -/
lemma fall_lost (h : Shape T) (h0 : θ₀ ∈ Corner) (hu : θ₀.1 = 0) (hv : 0 < θ₀.2 ∨ h.w' < 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) {row : LineRow} (hF : Fair row)
    (hl : row.l = ⊥) (hs : row.starts ≠ ⊥) : Tendsto (fun k => T.add (θ k) row) u atBot := by
  refine tilt_atBot h hF ?_
  have w : Tendsto (fun k => T.mass (θ k) row.l row.r) u atTop := by
    have hw := hF.window
    rw [hl] at hw ⊢
    obtain ⟨r, hr, hr'⟩ := EReal.lt_iff_exists_real_btwn.mp hw
    refine tendsto_atTop_mono (fun k => mass_mono le_rfl hr'.le (whole h (θ k).2 _ _)) ((mass_left_infinite h h0 hu r).comp hθ)
  cases e : row.seen with
  | «at» y => exact (psi_tends hθ y).div_atTop w
  | within p q =>
    have : p ≠ ⊥ := by rwa [LineRow.starts, e] at hs
    exact (mass_tends_right h h0 hv hθ this (hF.range p q e)).1.div_atTop w

/-- A failure with no start at all, in a window without one, adds nothing in the end: next to `u = 0`. -/
lemma fall_whole (h : Shape T) (h0 : θ₀ ∈ Corner) (hu : θ₀.1 = 0) (hv : 0 < θ₀.2 ∨ h.w' < 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) {row : LineRow} (hF : Fair row)
    (hl : row.l = ⊥) (hs : row.starts = ⊥) : Tendsto (fun k => T.add (θ k) row) u (𝓝 0) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  cases seen with
  | «at» y => simp [LineRow.starts] at hs
  | within p q =>
    obtain rfl : p = ⊥ := hs
    have hq := hF.range ⊥ q rfl
    have hqr : q ≤ r := hF.last
    -- the part of the window after the range over the whole
    have out : Tendsto (fun k => T.mass (θ k) q r / T.mass (θ k) ⊥ r) u (𝓝 0) := by
      have w : Tendsto (fun k => T.mass (θ k) ⊥ r) u atTop := by
        obtain ⟨x, hx, hx'⟩ := EReal.lt_iff_exists_real_btwn.mp hF.window
        exact tendsto_atTop_mono (fun k => mass_mono le_rfl hx'.le (whole h (θ k).2 _ _)) ((mass_left_infinite h h0 hu x).comp hθ)
      rcases hqr.eq_or_lt with rfl | hqr
      · simpa [mass_self] using tendsto_const_nhds
      · exact (mass_tends_right h h0 hv hθ hq.ne' hqr).1.div_atTop w
    have := (((out.const_sub 1).log (by norm_num)).const_mul n)
    rw [sub_zero, log_one, mul_zero] at this
    refine this.congr fun k => ?_
    have m := mass_split (T := T) (θ := θ k) bot_le hqr (whole h (θ k).2 ⊥ r)
    have w := mass_pos hF.window (whole h (θ k).2 ⊥ r)
    have s := mass_pos hq (whole h (θ k).2 ⊥ q)
    simp only [Tilt.add, Tilt.seen]
    rw [← log_div s.ne' w.ne']; congr 2; field_simp; linarith

/-! ## Next to the edge `u = 0` -/

/-- Members next to the edge `u = 0` end no higher than that edge. -/
lemma fall_ceiling [u.NeBot] (h : Shape T) (hF : ∀ i, Fair (D i)) (h0 : θ₀ ∈ Corner) (hu : θ₀.1 = 0) (hv : 0 < θ₀.2 ∨ h.w' < 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) {M : ℝ}
    (hM : ∀ᶠ k in u, M ≤ T.lik D (θ k)) : FallAllowed D ∧ M ≤ fallEdge T D θ₀.2 := by
  classical
  have e0 : θ₀ = (0, θ₀.2) := Prod.ext hu rfl
  have key : ∀ i, Under u (fun k => T.add (θ k) (D i)) (if (D i).l = ⊥ then 0 else T.add (0, θ₀.2) (D i)) := fun i => by
    by_cases hl : (D i).l = ⊥
    · rw [if_pos hl]
      by_cases hs : (D i).starts = ⊥
      · exact (fall_whole h h0 hu hv hθ (hF i) hl hs).under
      · exact (fall_lost h h0 hu hv hθ (hF i) hl hs).under_bot 0
    · rw [if_neg hl, ← e0]
      exact (tilt_add_tends h hθ (hF i) fun p q hp _ hpq => mass_tends_right h h0 hv hθ (fun e => hl (le_bot_iff.mp (e ▸ hp))) hpq).under
  exact ⟨fun i hl => by_contra fun hs => none_lost key hM i (fall_lost h h0 hu hv hθ (hF i) hl hs), sum_under key hM⟩

/-- And come near to it, where it is not ruled out. -/
lemma fall_near (h : Shape T) (hF : ∀ i, Fair (D i)) (h0 : θ₀ ∈ Corner) (hu : θ₀.1 = 0) (hv : 0 < θ₀.2 ∨ h.w' < 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) (hA : FallAllowed D) :
    Tendsto (fun k => T.lik D (θ k)) u (𝓝 (fallEdge T D θ₀.2)) := by
  classical
  have e0 : θ₀ = (0, θ₀.2) := Prod.ext hu rfl
  refine tendsto_finsetSum _ fun i _ => ?_
  by_cases hl : (D i).l = ⊥
  · rw [if_pos hl]; exact fall_whole h h0 hu hv hθ (hF i) hl (hA i hl)
  · rw [if_neg hl, ← e0]
    exact tilt_add_tends h hθ (hF i) fun p q hp _ hpq => mass_tends_right h h0 hv hθ (fun e => hl (le_bot_iff.mp (e ▸ hp))) hpq

/-! ## The mirror image -/

/-- With `w` level the mirror image has the shape too. -/
def _root_.Surpyval.TruncatedTiltMembers.Shape.flip (h : Shape T) (hw : h.w' = 0) : Shape T.flip where
  toSlopes := h.toSlopes.flip
  notRising := by simp [Slopes.flip, hw]
  finiteR θ h1 h2 l := by
    have := h.finiteL θ.swap h2 h1 (-l)
    have := finite_flip.mpr this
    simpa using this
  finiteL θ h1 h2 r := by
    have := h.finiteR θ.swap h2 h1 (-r)
    have := finite_flip.mpr this
    simpa using this
  finiteR' h1 := by simp [Slopes.flip, hw] at h1

lemma seen_flip (T : Tilt) (θ : ℝ × ℝ) (row : LineRow) : T.flip.seen θ.swap row.flip.seen = T.seen θ row.seen := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => simp only [LineRow.flip, Tilt.seen, psi_flip, neg_neg]
  | within p q => simp only [LineRow.flip, Tilt.seen, mass_flip]

lemma tilt_add_flip (T : Tilt) (θ : ℝ × ℝ) (row : LineRow) : T.flip.add θ.swap row.flip = T.add θ row := by
  have e : T.flip.mass θ.swap row.flip.l row.flip.r = T.mass θ row.l row.r := mass_flip T θ row.l row.r
  unfold Tilt.add; rw [seen_flip, e]; rfl

lemma tilt_lik_flip (T : Tilt) (θ : ℝ × ℝ) : T.flip.lik (mirror D) θ.swap = T.lik D θ := Finset.sum_congr rfl fun i _ => tilt_add_flip T θ (D i)

lemma riseEdge_flip (T : Tilt) (v : ℝ) : fallEdge T.flip (mirror D) v = riseEdge T D v := by
  classical
  refine Finset.sum_congr rfl fun i _ => ?_
  have e1 : ((mirror D i).l = ⊥) ↔ (D i).r = ⊤ := by simp [mirror, LineRow.flip]
  have e2 : T.flip.add (0, v) (mirror D i) = T.add (v, 0) (D i) := tilt_add_flip T (v, 0) (D i)
  simp only [e1, e2]

omit [Fintype ι] in
lemma riseAllowed_flip : FallAllowed (mirror D) ↔ RiseAllowed D := by
  refine forall_congr' fun i => ?_
  rw [mirror, flip_starts, EReal.neg_eq_bot_iff]
  exact imp_congr (by simp [LineRow.flip]) Iff.rfl

/-- The point with the parameters changed over. -/
def swapIn (θ : Inside) : Inside := ⟨(θ : ℝ × ℝ).swap, θ.2.2, θ.2.1⟩

lemma swap_tends (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) : Tendsto (fun k => (swapIn (θ k) : ℝ × ℝ)) u (𝓝[Inside] θ₀.swap) :=
  tendsto_nhdsWithin_iff.mpr ⟨(continuous_swap.tendsto θ₀).comp (hθ.mono_right nhdsWithin_le_nhds), .of_forall fun k => (swapIn (θ k)).2⟩

lemma rise_ceiling [u.NeBot] (h : Shape T) (hw : h.w' = 0) (hF : ∀ i, Fair (D i)) (h0 : θ₀ ∈ Corner) (hu : 0 < θ₀.1) (hv : θ₀.2 = 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) {M : ℝ}
    (hM : ∀ᶠ k in u, M ≤ T.lik D (θ k)) : RiseAllowed D ∧ M ≤ riseEdge T D θ₀.1 := by
  obtain ⟨h1, h2⟩ := fall_ceiling (D := mirror D) (h.flip hw) (fun i => (hF i).flip) (swap_corner h0) hv (.inl hu) (swap_tends hθ) (hM.mono fun k hk => by
    have := tilt_lik_flip (D := D) T (θ k); rwa [← this] at hk)
  exact ⟨riseAllowed_flip.mp h1, by rwa [Prod.snd_swap, riseEdge_flip] at h2⟩

lemma rise_near (h : Shape T) (hw : h.w' = 0) (hF : ∀ i, Fair (D i)) (h0 : θ₀ ∈ Corner) (hu : 0 < θ₀.1) (hv : θ₀.2 = 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) (hA : RiseAllowed D) :
    Tendsto (fun k => T.lik D (θ k)) u (𝓝 (riseEdge T D θ₀.1)) := by
  have := fall_near (D := mirror D) (h.flip hw) (fun i => (hF i).flip) (swap_corner h0) hv (.inl hu) (swap_tends hθ) (riseAllowed_flip.mpr hA)
  rw [Prod.snd_swap, riseEdge_flip] at this
  exact this.congr fun k => tilt_lik_flip T (θ k)

/-! ## Next to `v = 0` where `w` falls -/

/-- With `u > 0`, and `v > 0` or `w` falling, every integral converges. -/
lemma mass_tends_whole (h : Shape T) (h0 : θ₀ ∈ Corner) (hu : 0 < θ₀.1) (hv : 0 < θ₀.2 ∨ h.w' < 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) {p q : EReal} (hpq : p < q) :
    Tendsto (fun k => T.mass (θ k) p q) u (𝓝 (T.mass θ₀ p q)) ∧ θ₀ ∈ T.Finite p q := by
  by_cases hp : p = ⊥
  · subst hp
    have f1 := h.finiteL θ₀ hu h0.2
    induction q with
    | bot => exact absurd hpq (lt_irrefl _)
    | coe q => exact ⟨(cont_left h h0 hu q).tendsto.comp (to_corner hθ), f1 q⟩
    | top =>
      refine ⟨(cont_whole h h0 hu hv).tendsto.comp (to_corner hθ), finite_join (f1 0) ?_⟩
      rcases hv with hv | hw
      · exact h.finiteR θ₀ h0.1 hv 0
      · exact h.finiteR' hw θ₀ h0.1 h0.2 0
  · exact mass_tends_right h h0 hv hθ hp hpq

lemma proper_tends (h : Shape T) (hF : ∀ i, Fair (D i)) (h0 : θ₀ ∈ Corner) (hu : 0 < θ₀.1) (hv : 0 < θ₀.2 ∨ h.w' < 0) (hθ : Tendsto (fun k => (θ k : ℝ × ℝ)) u (𝓝[Inside] θ₀)) :
    Tendsto (fun k => T.lik D (θ k)) u (𝓝 (T.lik D θ₀)) :=
  tendsto_finsetSum _ fun i _ => tilt_add_tends h hθ (hF i) fun _ _ _ _ hpq => mass_tends_whole h h0 hu hv hθ hpq

end

end Surpyval.TruncatedTiltEdges
