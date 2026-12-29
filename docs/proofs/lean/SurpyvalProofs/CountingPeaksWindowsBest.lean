import SurpyvalProofs.CountingPeaksWindows

/-!
# When there is a best rate, and where the slope of the ridge has one sign

**Theorem 4 (a) and (b)** of `docs/proofs/counting_peaks.rst`, on the units of `CountingPeaksWindows.lean`:

* `best_iff`: there is a best `θ` at `b` exactly if some failure has no end of its own, or `∑ n A_i > 2 A` over the others;
* `best_facts`: there `c = θ A` is above 0 and solves the page's equation, and the slope of the highest value over all `θ` is the page's `g`;
* `slope_below`, `slope_above`: the two sums that give the slope one sign from a shape on, or up to one.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksWindows

open CountingPeaksWatched CountingPeaksSlopes CountingPeaksKinds

variable {ι : Type*} [Fintype ι] {W : Watched ι} (h : Good W)
include h

/-- The log-likelihood in the two scales of the rate. -/
lemma lik_eq {b θ : ℝ} (hb : b ∈ W.B) (hθ : 0 < θ) : W.lik b θ = W.L b (θ * W.A b) := by
  have p := A_pos h hb
  have o : ∑ i ∈ W.O, W.n i * (log θ + b * W.x i) = ∑ i ∈ W.O, W.n i * (b * W.x i + log (θ * W.A b) - log (W.A b)) :=
    Finset.sum_congr rfl fun i _ => by rw [log_mul hθ.ne' p.ne']; ring
  have u : ∑ i ∈ W.U, W.n i * (log θ + b * W.x i - log (1 - exp (-(θ * W.E₁ i b)))) = ∑ i ∈ W.U, W.n i * (b * W.x i - log (W.E₁ i b) + lam (θ * W.A b * W.e i b)) :=
    Finset.sum_congr rfl fun i hi => by
      have q := (h.window i hi).pos b hb
      have e : θ * W.A b * W.e i b = θ * W.E₁ i b := by unfold Watched.e; field_simp
      have r : 0 < 1 - exp (-(θ * W.E₁ i b)) := by have := exp_lt_one_iff.mpr (show -(θ * W.E₁ i b) < 0 by have := mul_pos hθ q; linarith); linarith
      rw [e, lam_eq (mul_pos hθ q).ne', log_div (mul_pos hθ q).ne' r.ne', log_mul hθ.ne' q.ne']; ring
  unfold Watched.lik Watched.L; rw [o, u]

omit h [Fintype ι] in
lemma pos_J : Ioi 0 ⊆ W.J := fun _ hc => Or.inr hc

omit h [Fintype ι] in
lemma psi_lt_one {w : ℝ} (hw : 0 < w) : 0 < psi w ∧ psi w < 1 := by
  refine ⟨mul_pos hw (mm_mem w).1, ?_⟩
  rw [psi_eq hw.ne']
  have : 0 < exp w - 1 := by have := add_one_lt_exp hw.ne'; linarith
  have := div_pos hw this
  linarith

/-- `c` times the slope in `c`. -/
lemma root_eq {b c : ℝ} (hc : c ≠ 0) : W.Lc b c = 0 ↔ c = W.nO + ∑ i ∈ W.U, W.n i * psi (c * W.e i b) := by
  have : W.Lc b c * c = W.nO + ∑ i ∈ W.U, W.n i * psi (c * W.e i b) - c := by
    unfold Watched.Lc psi
    rw [sub_mul, add_mul, div_mul_cancel₀ _ hc, Finset.sum_mul, one_mul]
    congr 2; exact Finset.sum_congr rfl fun i _ => by ring
  constructor
  · intro e; rw [e, zero_mul] at this; linarith
  · intro e; rw [← e, sub_self] at this; exact (mul_eq_zero.mp this).resolve_right hc

/-- There is a `c > 0` with the slope 0 exactly under the page's condition. -/
lemma root_iff {b : ℝ} (hb : b ∈ W.B) : (∃ c, 0 < c ∧ W.Lc b c = 0) ↔ W.O.Nonempty ∨ 2 * W.A b < ∑ i ∈ W.U, W.n i * W.E₁ i b := by
  have p := A_pos h hb
  have se : ∑ i ∈ W.U, W.n i * W.e i b = (∑ i ∈ W.U, W.n i * W.E₁ i b) / W.A b := by rw [Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by unfold Watched.e; ring
  have cond : 2 * W.A b < ∑ i ∈ W.U, W.n i * W.E₁ i b ↔ 2 < ∑ i ∈ W.U, W.n i * W.e i b := by rw [se, lt_div_iff₀ p]
  have half : ∀ {w : ℝ}, 0 < w → mm w < 1 / 2 := fun hw => mm_zero ▸ mm_anti hw
  rw [cond]
  constructor
  · rintro ⟨c, hc, e⟩
    by_contra hno
    rw [not_or, Finset.not_nonempty_iff_eq_empty, not_lt] at hno
    obtain ⟨hO, hle⟩ := hno
    have hU : W.U.Nonempty := h.some.resolve_left (by rw [hO]; exact Finset.not_nonempty_empty)
    unfold Watched.Lc at e
    rw [nO_zero hO, zero_div, zero_add] at e
    have : ∑ i ∈ W.U, W.n i * (W.e i b * mm (c * W.e i b)) < ∑ i ∈ W.U, W.n i * W.e i b * (1 / 2) := Finset.sum_lt_sum_of_nonempty hU fun i hi => by
      have q := e_pos h hi hb
      have := mul_lt_mul_of_pos_left (half (mul_pos hc q)) (mul_pos (h.npos i) q)
      linarith
    rw [← Finset.sum_mul] at this
    linarith
  · intro hyp
    have cont : ContinuousOn (W.Lc b) W.J := fun c hc => (deriv_c hc).2.continuousAt.continuousWithinAt
    -- a place at which it is above 0
    obtain ⟨u, hu, up⟩ : ∃ u, 0 < u ∧ 0 < W.Lc b u := by
      by_cases hO : W.O.Nonempty
      · have n0 : 0 < W.nO := Finset.sum_pos (fun i _ => h.npos i) hO
        refine ⟨W.nO / 2, by linarith, ?_⟩
        have : 0 ≤ ∑ i ∈ W.U, W.n i * (W.e i b * mm (W.nO / 2 * W.e i b)) := Finset.sum_nonneg fun i hi => mul_nonneg (h.npos i).le (mul_nonneg (e_pos h hi hb).le (mm_mem _).1.le)
        unfold Watched.Lc
        rw [show W.nO / (W.nO / 2) = 2 by field_simp]; linarith
      · have z := hyp.resolve_left hO
        rw [Finset.not_nonempty_iff_eq_empty] at hO
        have at0 : 0 < W.Lc b 0 := by
          unfold Watched.Lc
          simp only [zero_mul, mm_zero, div_zero, zero_add]
          have : ∑ i ∈ W.U, W.n i * (W.e i b * (1 / 2)) = (∑ i ∈ W.U, W.n i * W.e i b) * (1 / 2) := by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by ring
          rw [this]; linarith
        have near := ((deriv_c (W := W) (b := b) (c := 0) (Or.inl hO)).2.continuousAt).eventually (lt_mem_nhds at0)
        obtain ⟨u, h1, h2⟩ := ((near.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi 0))).exists
        exact ⟨u, h2, h1⟩
    -- and one at which it is below
    obtain ⟨v, hv, down⟩ : ∃ v, 0 < v ∧ W.Lc b v < 0 := by
      have nn : 0 ≤ W.nO := Finset.sum_nonneg fun i _ => (h.npos i).le
      have nU : 0 ≤ ∑ i ∈ W.U, W.n i := Finset.sum_nonneg fun i _ => (h.npos i).le
      refine ⟨W.nO + ∑ i ∈ W.U, W.n i + 1, by linarith, ?_⟩
      set v := W.nO + ∑ i ∈ W.U, W.n i + 1 with hvdef
      have v0 : 0 < v := by linarith
      have le : ∑ i ∈ W.U, W.n i * (W.e i b * mm (v * W.e i b)) ≤ (∑ i ∈ W.U, W.n i) / v := by
        rw [Finset.sum_div]
        refine Finset.sum_le_sum fun i hi => ?_
        have := (psi_lt_one (mul_pos v0 (e_pos h hi hb))).2
        unfold psi at this
        rw [le_div_iff₀ v0]
        have := mul_le_mul_of_nonneg_left this.le (h.npos i).le
        linarith
      have : W.nO / v + (∑ i ∈ W.U, W.n i) / v < 1 := by rw [← add_div, div_lt_one v0]; linarith
      unfold Watched.Lc; linarith
    have sub : uIcc u v ⊆ Ioi 0 := fun x hx => (lt_min hu hv).trans_le hx.1
    obtain ⟨c, hc, e⟩ := intermediate_value_uIcc (cont.mono (sub.trans pos_J)) (show (0:ℝ) ∈ uIcc (W.Lc b u) (W.Lc b v) from ⟨(min_le_right _ _).trans down.le, up.le.trans (le_max_left _ _)⟩)
    exact ⟨c, sub hc, e⟩

/-- A `c` with the slope 0 is the best one on `J`. -/
lemma root_best {b c : ℝ} (hb : b ∈ W.B) (hc : c ∈ W.J) (e : W.Lc b c = 0) : b ∈ ridgeSet W.L W.B W.J ∧ c = bestAt W.L W.J b := by
  have top : ∀ y ∈ W.J, W.L b y ≤ W.L b c := by
    have := (GeneralBest.highest_iff_slope isOpen_J (L_concave h hb) (fun x hx => (deriv_c hx).1) hc).mpr e
    exact this.2
  have rf := strict_falls (L_concave h hb) hc top
  exact ⟨⟨hb, c, rf⟩, rf.unique (ridge_spec ⟨c, rf⟩)⟩

/-- The page's *best `θ` at `b`*. -/
def IsBestRate (W : Watched ι) (b θ : ℝ) : Prop := 0 < θ ∧ ∀ θ', 0 < θ' → W.lik b θ' ≤ W.lik b θ

/-- A rate is best exactly if its `c` is on the ridge. -/
lemma best_rate_iff {b θ : ℝ} (hb : b ∈ W.B) : IsBestRate W b θ ↔ b ∈ ridgeSet W.L W.B W.J ∧ 0 < bestAt W.L W.J b ∧ θ = bestAt W.L W.J b / W.A b := by
  have p := A_pos h hb
  constructor
  · rintro ⟨hθ, top⟩
    have hc : 0 < θ * W.A b := mul_pos hθ p
    have loc : IsLocalMax (W.L b) (θ * W.A b) := by
      filter_upwards [lt_mem_nhds hc] with c hc'
      have := top (c / W.A b) (div_pos hc' p)
      rwa [lik_eq h hb (div_pos hc' p), lik_eq h hb hθ, div_mul_cancel₀ _ p.ne'] at this
    have m : θ * W.A b ∈ W.J := pos_J hc
    have e : W.Lc b (θ * W.A b) = 0 := loc.hasDerivAt_eq_zero (deriv_c m).1
    obtain ⟨r1, r2⟩ := root_best h hb m e
    exact ⟨r1, r2 ▸ hc, by rw [← r2]; field_simp⟩
  · rintro ⟨r1, r2, rfl⟩
    refine ⟨div_pos r2 p, fun θ' hθ' => ?_⟩
    rw [lik_eq h hb hθ', lik_eq h hb (div_pos r2 p), div_mul_cancel₀ _ p.ne']
    exact (ridge_spec r1.2).le (pos_J (mul_pos hθ' p))

/-- **Theorem 4 (a)** of counting_peaks.rst: there is a best `θ` at `b` exactly if `n_O > 0` or `∑_U n_i A_i > 2 A`. -/
theorem best_iff {b : ℝ} (hb : b ∈ W.B) : (∃ θ, IsBestRate W b θ) ↔ W.O.Nonempty ∨ 2 * W.A b < ∑ i ∈ W.U, W.n i * W.E₁ i b := by
  rw [← root_iff h hb]
  constructor
  · rintro ⟨θ, hθ⟩
    obtain ⟨r1, r2, -⟩ := (best_rate_iff h hb).mp hθ
    exact ⟨_, r2, (ridge_facts h r1).1⟩
  · rintro ⟨c, hc, e⟩
    obtain ⟨r1, r2⟩ := root_best h hb (pos_J hc) e
    exact ⟨_, (best_rate_iff h hb).mpr ⟨r1, r2 ▸ hc, rfl⟩⟩

/-- `ℓ*`: the highest value at `b`. -/
noncomputable def highestLik (W : Watched ι) (b : ℝ) : ℝ := sSup (W.lik b '' Ioi 0)

/-- **Theorem 4 (a)**: at the best `θ` the number `c = θ A` is above 0 and solves `c = n_O + ∑_U n_i ψ(w_i)`, and the slope of `ℓ*` is the page's `g`. -/
theorem best_facts {b θ : ℝ} (hb : b ∈ W.B) (hθ : IsBestRate W b θ) : 0 < θ * W.A b ∧ θ * W.A b = W.nO + ∑ i ∈ W.U, W.n i * psi (θ * W.A b * W.e i b) ∧ highestLik W b = W.lik b θ ∧
    HasDerivAt (highestLik W) (W.g b (θ * W.A b)) b ∧ HasDerivAt (deriv (highestLik W)) (W.g' b (θ * W.A b)) b := by
  have p := A_pos h hb
  obtain ⟨r1, r2, r3⟩ := (best_rate_iff h hb).mp hθ
  have e : θ * W.A b = bestAt W.L W.J b := by rw [r3]; field_simp
  obtain ⟨f1, f2, f3, f4⟩ := ridge_facts h r1
  have high : ∀ {b θ}, IsBestRate W b θ → highestLik W b = W.lik b θ := fun {b θ} hθ => IsLUB.sSup_eq ⟨by rintro _ ⟨y, hy, rfl⟩; exact hθ.2 y hy, fun M hM => hM ⟨θ, hθ.1, rfl⟩⟩
  have near : ∀ᶠ b' in 𝓝 b, highestLik W b' = curve W.L W.J b' := by
    have oR := (ridge_continuous h.op isOpen_J (L_smooth h).continuousOn (L_ridge h)).1
    filter_upwards [oR.mem_nhds r1, f4.eventually (lt_mem_nhds r2)] with b' h1 h2
    have hb' := (best_rate_iff h h1.1).mpr ⟨h1, h2, rfl⟩
    rw [high hb', lik_eq h h1.1 hb'.1, div_mul_cancel₀ _ (A_pos h h1.1).ne']; rfl
  refine ⟨mul_pos hθ.1 p, (root_eq h (mul_pos hθ.1 p).ne').mp (by rw [e]; exact f1), high hθ, ?_, ?_⟩
  · rw [e]; exact f2.congr_of_eventuallyEq near
  · rw [e, ← bend_eq r2.ne']
    refine f3.congr_of_eventuallyEq ?_
    exact (eventually_eventually_nhds.mpr near).mono fun b' h' => EventuallyEq.deriv_eq h'

/-! ## (b) -/

/-- The page's sum with the smaller of the two means. -/
noncomputable def _root_.Surpyval.CountingPeaksWindows.Watched.lowSum (W : Watched ι) (b : ℝ) : ℝ := ∑ i ∈ W.O, W.n i * (W.x i - W.M b) + ∑ i ∈ W.U, W.n i * (W.x i - min (W.M b) (W.m₁ i b))
/-- And with the larger. -/
noncomputable def _root_.Surpyval.CountingPeaksWindows.Watched.highSum (W : Watched ι) (b : ℝ) : ℝ := ∑ i ∈ W.O, W.n i * (W.x i - W.M b) + ∑ i ∈ W.U, W.n i * (W.x i - max (W.M b) (W.m₁ i b))

/-- The means rise with `b`. -/
lemma M_mono (cB : Convex ℝ W.B) : StrictMonoOn W.M W.B := by
  refine strictMonoOn_of_deriv_pos cB (fun b hb => (hasDeriv_M h hb).continuousAt.continuousWithinAt) fun b hb => ?_
  rw [h.op.interior_eq] at hb; rw [(hasDeriv_M h hb).deriv]; exact V_pos h hb

omit [Fintype ι] in
lemma m_mono (cB : Convex ℝ W.B) {i : ι} (hi : i ∈ W.U) : StrictMonoOn (W.m₁ i) W.B := by
  refine strictMonoOn_of_deriv_pos cB (fun b hb => ((h.window i hi).mean b hb).continuousAt.continuousWithinAt) fun b hb => ?_
  rw [h.op.interior_eq] at hb; rw [((h.window i hi).mean b hb).deriv]; exact (h.window i hi).vpos b hb

/-- `g` is between the two sums. -/
lemma g_between {b c : ℝ} (hb : b ∈ W.B) (hc : 0 < c) : W.highSum b ≤ W.g b c ∧ W.g b c ≤ W.lowSum b := by
  have one : ∀ i ∈ W.U, min (W.M b) (W.m₁ i b) ≤ (1 - psi (c * W.e i b)) * W.m₁ i b + psi (c * W.e i b) * W.M b ∧ (1 - psi (c * W.e i b)) * W.m₁ i b + psi (c * W.e i b) * W.M b ≤ max (W.M b) (W.m₁ i b) := fun i hi => by
    obtain ⟨p0, p1⟩ := psi_lt_one (mul_pos hc (e_pos h hi hb))
    generalize psi (c * W.e i b) = P at *
    constructor
    · have := mul_le_mul_of_nonneg_left (min_le_left (W.M b) (W.m₁ i b)) p0.le
      have := mul_le_mul_of_nonneg_left (min_le_right (W.M b) (W.m₁ i b)) (sub_nonneg.mpr p1.le)
      linarith
    · have := mul_le_mul_of_nonneg_left (le_max_left (W.M b) (W.m₁ i b)) p0.le
      have := mul_le_mul_of_nonneg_left (le_max_right (W.M b) (W.m₁ i b)) (sub_nonneg.mpr p1.le)
      linarith
  constructor
  · exact add_le_add le_rfl (Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (by linarith [(one i hi).2]) (h.npos i).le)
  · exact add_le_add le_rfl (Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (by linarith [(one i hi).1]) (h.npos i).le)

/-- **Theorem 4 (b)** of counting_peaks.rst: if the sum with the smaller means is below 0 at `b₁`, then `g < 0` at every `b ≥ b₁` at which there is a best `θ`. -/
theorem slope_below (cB : Convex ℝ W.B) {b₁ : ℝ} (h1 : b₁ ∈ W.B) (neg : W.lowSum b₁ < 0) {b θ : ℝ} (hb : b ∈ W.B) (hbb : b₁ ≤ b) (hθ : IsBestRate W b θ) : W.g b (θ * W.A b) < 0 := by
  refine (g_between h hb (mul_pos hθ.1 (A_pos h hb))).2.trans_lt (lt_of_le_of_lt ?_ neg)
  have mM := (M_mono h cB).monotoneOn h1 hb hbb
  refine add_le_add (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by linarith) (h.npos i).le) (Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left ?_ (h.npos i).le)
  have := min_le_min mM ((m_mono h cB hi).monotoneOn h1 hb hbb)
  linarith

/-- **Theorem 4 (b)** of counting_peaks.rst: if the sum with the larger means is above 0 at `b₀`, then `g > 0` at every such `b ≤ b₀`. -/
theorem slope_above (cB : Convex ℝ W.B) {b₀ : ℝ} (h0 : b₀ ∈ W.B) (pos : 0 < W.highSum b₀) {b θ : ℝ} (hb : b ∈ W.B) (hbb : b ≤ b₀) (hθ : IsBestRate W b θ) : 0 < W.g b (θ * W.A b) := by
  refine lt_of_lt_of_le (lt_of_lt_of_le pos ?_) (g_between h hb (mul_pos hθ.1 (A_pos h hb))).1
  have mM := (M_mono h cB).monotoneOn hb h0 hbb
  refine add_le_add (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by linarith) (h.npos i).le) (Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left ?_ (h.npos i).le)
  have := max_le_max mM ((m_mono h cB hi).monotoneOn hb h0 hbb)
  linarith

end Surpyval.CountingPeaksWindows

#print axioms Surpyval.CountingPeaksWindows.best_iff
#print axioms Surpyval.CountingPeaksWindows.best_facts
#print axioms Surpyval.CountingPeaksWindows.slope_below
#print axioms Surpyval.CountingPeaksWindows.slope_above
