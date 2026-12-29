import SurpyvalProofs.DirectLrBoundsMembers

/-!
# Direct likelihood-ratio bounds: where no unit is known to have failed at a time or between two

"Where it is open" of `direct_lr_bounds.rst`. The log-likelihood then goes on to `b = 0`. `openR` are the
members and `edge` is the page's `R₀`.
-/

open Real Set Filter Topology Matrix

set_option linter.unusedSectionVars false

namespace Surpyval.DirectLrBoundsOpen

open DirectLrBoundsLaw DirectLrBoundsMembers

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]

/-- The members of Theorem 1 for a function `f`: `b > 0`, and lower than at `x₀` by at most `d`. -/
def openR (b : E →ᵃ[ℝ] ℝ) (f : E → ℝ) (x₀ : E) (d : ℝ) : Set E := {x | 0 < b x ∧ f x₀ - d ≤ f x}

/-- `R₀`: the points with `b = 0` that are as high. -/
def edge (b : E →ᵃ[ℝ] ℝ) (f : E → ℝ) (x₀ : E) (d : ℝ) : Set E := {x | b x = 0 ∧ f x₀ - d ≤ f x}

section general

variable {b : E →ᵃ[ℝ] ℝ} {f : E → ℝ} {x₀ : E} {d : ℝ}

lemma step_member (cc : ConcaveOn ℝ univ f) (pos : 0 < b x₀) (hd : 0 ≤ d) {y : E} (hy : y ∈ edge b f x₀ d)
    {t : ℝ} (h0 : 0 < t) (h1 : t ≤ 1) :
    (1 - t) • y + t • x₀ ∈ openR b f x₀ d ∧ b ((1 - t) • y + t • x₀) = t * b x₀ := by
  have hb : ∀ g : E →ᵃ[ℝ] ℝ, g ((1 - t) • y + t • x₀) = (1 - t) * g y + t * g x₀ := fun g => by
    have := Convex.combo_affine_apply (f := g) (x := y) (y := x₀) (a := 1 - t) (b := t) (by ring)
    simpa [smul_eq_mul] using this
  have e : b ((1 - t) • y + t • x₀) = t * b x₀ := by rw [hb, hy.1]; ring
  refine ⟨⟨by rw [e]; positivity, ?_⟩, e⟩
  have h2 := cc.2 (mem_univ y) (mem_univ x₀) (sub_nonneg.2 h1) h0.le (by ring)
  simp only [smul_eq_mul] at h2
  have h3 := mul_le_mul_of_nonneg_left hy.2 (sub_nonneg.2 h1)
  have h4 := mul_nonneg h0.le hd
  linarith

lemma closed_compact (cc : ConcaveOn ℝ univ f) (pos : 0 < b x₀) (highest : ∀ x, 0 < b x → f x ≤ f x₀)
    (bends : Bends f x₀) (hd : 0 ≤ d) : IsCompact {x | 0 ≤ b x ∧ f x₀ - d ≤ f x} := by
  have := FiniteDimensional.proper_real E
  have bc : Continuous b := b.continuous_of_finiteDimensional
  have fc : Continuous f := continuousOn_univ.1 (cc.continuousOn isOpen_univ)
  obtain ⟨r, hr⟩ := members_bounded_of_bends (U := Half b) (cc.subset (subset_univ _) (convex_half b))
    (isOpen_lt continuous_const bc) pos highest bends d
  refine Metric.isCompact_of_isClosed_isBounded
    ((isClosed_le continuous_const bc).inter (isClosed_le continuous_const fc)) ?_
  refine (Metric.isBounded_closedBall (x := x₀) (r := r)).subset fun x hx => ?_
  rw [mem_closedBall_iff_norm]
  rcases hx.1.eq_or_lt with h | h
  · -- a limit of members on the line to the top
    have hy : x ∈ edge b f x₀ d := ⟨h.symm, hx.2⟩
    have ht : Tendsto (fun t : ℝ => ‖(1 - t) • x + t • x₀ - x₀‖) (𝓝[>] 0) (𝓝 ‖(1 - (0 : ℝ)) • x + (0 : ℝ) • x₀ - x₀‖) :=
      ((by fun_prop : Continuous fun t : ℝ => ‖(1 - t) • x + t • x₀ - x₀‖).tendsto 0).mono_left nhdsWithin_le_nhds
    rw [sub_zero, one_smul, zero_smul, add_zero] at ht
    refine le_of_tendsto ht ?_
    filter_upwards [Ioc_mem_nhdsGT one_pos] with t h1
    obtain ⟨h2, -⟩ := step_member cc pos hd hy h1.1 h1.2
    exact hr _ h2.1 h2.2
  · exact hr x h hx.2

/-- **"Where it is open", `R₀` empty**, of direct_lr_bounds.rst: all of Theorem 1 holds. -/
theorem open_edge_empty (cc : ConcaveOn ℝ univ f) (pos : 0 < b x₀) (highest : ∀ x, 0 < b x → f x ≤ f x₀)
    (bends : Bends f x₀) (hd : 0 ≤ d) (h0 : edge b f x₀ d = ∅) :
    Convex ℝ (openR b f x₀ d) ∧ IsClosed (openR b f x₀ d) ∧ Bornology.IsBounded (openR b f x₀ d) ∧
      ∃ b₀ > 0, ∀ x ∈ openR b f x₀ d, b₀ ≤ b x := by
  have hK := closed_compact cc pos highest bends hd
  have e : openR b f x₀ d = {x | 0 ≤ b x ∧ f x₀ - d ≤ f x} := by
    ext x
    refine ⟨fun h => ⟨h.1.le, h.2⟩, fun h => ⟨lt_of_le_of_ne h.1 fun h1 => ?_, h.2⟩⟩
    have : x ∈ edge b f x₀ d := ⟨h1.symm, h.2⟩
    rw [h0] at this; exact this
  have h1 : x₀ ∈ {x | 0 ≤ b x ∧ f x₀ - d ≤ f x} := ⟨pos.le, by linarith⟩
  obtain ⟨p, hp, hmin⟩ := hK.exists_isMinOn ⟨x₀, h1⟩ b.continuous_of_finiteDimensional.continuousOn
  refine ⟨?_, by rw [e]; exact hK.isClosed, by rw [e]; exact hK.isBounded, b p, ?_, fun x hx => ?_⟩
  · have := (cc.subset (subset_univ (Half b)) (convex_half b)).convex_ge (f x₀ - d)
    exact this
  · rw [← e] at hp; exact hp.1
  · rw [e] at hx; exact isMinOn_iff.1 hmin x hx

/-- **"Where it is open", `R₀` not empty**, of direct_lr_bounds.rst: `b` has no bound above 0 on the
members. -/
theorem open_no_least (cc : ConcaveOn ℝ univ f) (pos : 0 < b x₀) (hd : 0 ≤ d) {y : E} (hy : y ∈ edge b f x₀ d)
    {ε : ℝ} (hε : 0 < ε) : ∃ x ∈ openR b f x₀ d, b x < ε := by
  have h1 : 0 < min 1 (ε / (2 * b x₀)) := lt_min one_pos (by positivity)
  obtain ⟨h2, h3⟩ := step_member cc pos hd hy h1 (min_le_left _ _)
  refine ⟨_, h2, ?_⟩
  rw [h3]
  calc _ ≤ ε / (2 * b x₀) * b x₀ := by gcongr; exact min_le_right _ _
    _ = ε / 2 := by field_simp
    _ < ε := by linarith

/-- **"Where it is open", when the end of a time is not there**, of direct_lr_bounds.rst. `(q - m x) / b x` is the
time of a share, on the scale of the law, with `m x = a + g'z`. It has no upper bound over the members if `R₀`
has a point with `m < q`, and no lower bound if it has one with `m > q`. -/
theorem open_time_unbounded (cc : ConcaveOn ℝ univ f) (pos : 0 < b x₀) (hd : 0 ≤ d) (m : E →ᵃ[ℝ] ℝ) (q : ℝ) {y : E}
    (hy : y ∈ edge b f x₀ d) :
    (m y < q → ∀ M, ∃ x ∈ openR b f x₀ d, M < (q - m x) / b x) ∧
      (q < m y → ∀ M, ∃ x ∈ openR b f x₀ d, (q - m x) / b x < M) := by
  have hm : ∀ t : ℝ, m ((1 - t) • y + t • x₀) = (1 - t) * m y + t * m x₀ := fun t => by
    have := Convex.combo_affine_apply (f := m) (x := y) (y := x₀) (a := 1 - t) (b := t) (by ring)
    simpa [smul_eq_mul] using this
  have val : ∀ t : ℝ, 0 < t → t ≤ 1 → (q - m ((1 - t) • y + t • x₀)) / b ((1 - t) • y + t • x₀) =
      (q - m y) / b x₀ * t⁻¹ + (m y - m x₀) / b x₀ := fun t h0 h1 => by
    rw [(step_member cc pos hd hy h0 h1).2, hm]; field_simp; ring
  have near : ∀ {P : ℝ → Prop}, (∀ᶠ s in atTop, P s) → ∃ t : ℝ, 0 < t ∧ t ≤ 1 ∧ P t⁻¹ := fun hP => by
    obtain ⟨s, hs, h1⟩ := (hP.and (eventually_ge_atTop 1)).exists
    exact ⟨s⁻¹, by positivity, inv_le_one_of_one_le₀ h1, by rwa [inv_inv]⟩
  constructor
  · intro h M
    have ht : Tendsto (fun s : ℝ => (q - m y) / b x₀ * s + (m y - m x₀) / b x₀) atTop atTop :=
      tendsto_atTop_add_const_right _ _ (tendsto_id.const_mul_atTop (div_pos (sub_pos.2 h) pos))
    obtain ⟨t, h0, h1, h2⟩ := near (ht.eventually_gt_atTop M)
    exact ⟨_, (step_member cc pos hd hy h0 h1).1, by rw [val t h0 h1]; exact h2⟩
  · intro h M
    have ht : Tendsto (fun s : ℝ => (q - m y) / b x₀ * s + (m y - m x₀) / b x₀) atTop atBot :=
      tendsto_atBot_add_const_right _ _ (tendsto_id.const_mul_atTop_of_neg (div_neg_of_neg_of_pos (sub_neg.2 h) pos))
    obtain ⟨t, h0, h1, h2⟩ := near (ht.eventually_lt_atBot M)
    exact ⟨_, (step_member cc pos hd hy h0 h1).1, by rw [val t h0 h1]; exact h2⟩

/-- **"Where it is open", and only then**, of direct_lr_bounds.rst: if every point of `R₀` has `m > q` the time
has an upper bound over the members, and if every one has `m < q` it has a lower bound. -/
theorem open_time_bounded (cc : ConcaveOn ℝ univ f) (pos : 0 < b x₀) (highest : ∀ x, 0 < b x → f x ≤ f x₀)
    (bends : Bends f x₀) (hd : 0 ≤ d) (m : E →ᵃ[ℝ] ℝ) (q : ℝ) :
    ((∀ y ∈ edge b f x₀ d, q < m y) → ∃ M, ∀ x ∈ openR b f x₀ d, (q - m x) / b x ≤ M) ∧
      ((∀ y ∈ edge b f x₀ d, m y < q) → ∃ M, ∀ x ∈ openR b f x₀ d, M ≤ (q - m x) / b x) := by
  have hK := closed_compact cc pos highest bends hd
  -- one half for any affine `s` in the place of `q - m`
  have key : ∀ s : E →ᵃ[ℝ] ℝ, (∀ y ∈ edge b f x₀ d, s y < 0) →
      ∃ M, ∀ x ∈ openR b f x₀ d, s x / b x ≤ M := fun s hs => by
    have sc : Continuous s := s.continuous_of_finiteDimensional
    have hK' : IsCompact ({x | 0 ≤ b x ∧ f x₀ - d ≤ f x} ∩ {x | 0 ≤ s x}) :=
      hK.inter_right (isClosed_le continuous_const sc)
    have hb : ∀ x ∈ {x | 0 ≤ b x ∧ f x₀ - d ≤ f x} ∩ {x | 0 ≤ s x}, b x ≠ 0 := fun x hx h =>
      absurd (hs x ⟨h, hx.1.2⟩) (not_lt.2 hx.2)
    obtain ⟨M, hM⟩ := (hK'.image_of_continuousOn
      (sc.continuousOn.div b.continuous_of_finiteDimensional.continuousOn hb)).bddAbove
    refine ⟨max M 0, fun x hx => ?_⟩
    rcases le_total 0 (s x) with h | h
    · exact (hM ⟨x, ⟨⟨hx.1.le, hx.2⟩, h⟩, rfl⟩).trans (le_max_left _ _)
    · exact (div_nonpos_of_nonpos_of_nonneg h hx.1.le).trans (le_max_right _ _)
  constructor
  · intro h
    obtain ⟨M, hM⟩ := key (AffineMap.const ℝ E q - m) fun y hy => by simpa using h y hy
    exact ⟨M, fun x hx => by simpa using hM x hx⟩
  · intro h
    obtain ⟨M, hM⟩ := key (m - AffineMap.const ℝ E q) fun y hy => by simpa using h y hy
    refine ⟨-M, fun x hx => ?_⟩
    have := hM x hx
    simp only [FunLike.coe_sub, Pi.sub_apply, AffineMap.const_apply] at this
    have e : (q - m x) / b x = -((m x - q) / b x) := by ring
    rw [e]; linarith

end general

/-- **"Where it is open": the log-likelihood goes on to `b = 0`**, of direct_lr_bounds.rst. If no unit is known to
have failed at a time or between two, the log-likelihood is concave (so continuous) on all of the space, and the
theorems above are of it. -/
theorem open_lik_concave (L : Law) (b : E →ᵃ[ℝ] ℝ) (obs : List (Obs E)) (legal : ∀ o ∈ obs, o.Legal)
    (none : ∀ o ∈ obs, ¬ o.Ended) : ConcaveOn ℝ univ (lik L b obs) := by
  induction obs with
  | nil =>
    have e : lik L b [] = fun _ => 0 := by funext x; simp [lik]
    rw [e]; exact concaveOn_const 0 convex_univ
  | cons o os ih =>
    have h := (legal o (by simp)).1
    have hn := none o (by simp)
    have t : ConcaveOn ℝ univ fun x => term L o.known (o.eta x) (b x) := by
      rcases hk : o.known with _ | _ | _ | τ
      · simp [Obs.Ended, hk] at hn
      · exact L.log_S_concave.comp_affineMap o.eta
      · exact L.log_F_concave.comp_affineMap o.eta
      · simp [Obs.Ended, hk] at hn
    have e : lik L b (o :: os) = (fun x => o.n • term L o.known (o.eta x) (b x)) + lik L b os := by
      funext x; simp [lik]
    rw [e]
    exact (t.smul h.le).add (ih (fun q hq => legal q (by simp [hq])) fun q hq => none q (by simp [hq]))

end Surpyval.DirectLrBoundsOpen

#print axioms Surpyval.DirectLrBoundsOpen.open_edge_empty
#print axioms Surpyval.DirectLrBoundsOpen.open_no_least
#print axioms Surpyval.DirectLrBoundsOpen.open_time_unbounded
#print axioms Surpyval.DirectLrBoundsOpen.open_time_bounded
#print axioms Surpyval.DirectLrBoundsOpen.open_lik_concave
