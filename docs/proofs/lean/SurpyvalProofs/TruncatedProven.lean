import SurpyvalProofs.TruncatedLimitsReached
import SurpyvalProofs.TruncatedGompertz
import SurpyvalProofs.TruncatedSaundersLimits

/-!
# What ceilings on the parts of a cover prove

**Theorems 12 and 18** of `docs/proofs/truncated.rst`, the step from ceilings to the statement: `ceilings_prove_fit` (12 (a)), `ceilings_prove_none` (12 (b)), `ceilings_prove_other_fits` (18). That the ceilings which the page writes down are ceilings is in
`TruncatedCeilings.lean` and the files after it. That the numbers which SurPyval works out for them are right, but for the digits that it allows for, is an assumption on the page as well, and not in Lean.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedProven

open TruncatedDefinitions TruncatedLimits TruncatedLimitsWhole TruncatedLimitsReached TruncatedEnough TruncatedFour TruncatedTiltLaws TruncatedOther TruncatedTiltLimits TruncatedGomp TruncatedGompLimits TruncatedPlanes TruncatedSaundersLimits

/-! ## (a) -/

/-- Parts that cover all members, each with a ceiling on `f`. -/
structure Covered {X J : Type*} (f : X → ℝ) (part : J → Set X) (top : J → ℝ) : Prop where
  cover : ∀ x, ∃ j, x ∈ part j
  below : ∀ j, ∀ x ∈ part j, f x ≤ top j

/-- If every ceiling is below a lower bound of `f` at the fit and `ε`, nothing is more than `ε` above the fit. -/
lemma covered_fit {X J : Type*} {f : X → ℝ} {part : J → Set X} {top : J → ℝ} (h : Covered f part top) {fit : X} {l ε : ℝ} (hl : l ≤ f fit) (ht : ∀ j, top j ≤ l + ε) (x : X) : f x ≤ f fit + ε := by
  obtain ⟨j, hj⟩ := h.cover x
  have := h.below j x hj; have := ht j; linarith

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-- The members of a law of a place and a spread. -/
abbrev Half : Type := {p : ℝ × ℝ // 0 < p.1}

/-- **Theorem 12 (a)** of truncated.rst, the seven families. Parts cover the members, each with a ceiling that is below `l + ε`, with `l` a lower bound of the log-likelihood at the fit. Then nothing is more than `ε` above the fit. If also `l ≥ B`,
there is a highest point, and the fit is within `ε` of it. -/
theorem ceilings_prove_fit (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) {J : Type*} {part : J → Set Half} {top : J → ℝ} (h : Covered (fun p : Half => F.law.lik D p.1.1 p.1.2) part top) {fit : Half} {l ε : ℝ}
    (hl : l ≤ F.law.lik D fit.1.1 fit.1.2) (ht : ∀ j, top j ≤ l + ε) :
    (∀ a b, 0 < a → F.law.lik D a b ≤ F.law.lik D fit.1.1 fit.1.2 + ε) ∧
      (limitTop D ≤ (l : EReal) → ∃ a b, F.law.IsBest D a b ∧ F.law.lik D a b ≤ F.law.lik D fit.1.1 fit.1.2 + ε) := by
  have key := fun a b (ha : 0 < a) => covered_fit h hl ht ⟨(a, b), ha⟩
  refine ⟨key, fun hB => ?_⟩
  obtain ⟨a, b, hb⟩ := (best_iff_limits F hF hD hN).mpr ⟨_, _, fit.2, hB.trans (EReal.coe_le_coe_iff.mpr hl)⟩
  exact ⟨a, b, hb, key a b hb.1⟩

/-! ## (b) -/

/-- The member `(a, b)` is the end of a path that comes from outside of every closed and bounded set, the log-likelihood falling all along it. -/
def FallsFromLimit (L : Law) (D : ι → LineRow) (a b : ℝ) : Prop :=
  ∃ (γ : ℝ → ℝ × ℝ) (X : ℝ), 0 < X ∧ γ X = (a, b) ∧ (∀ x, 0 < x → x ≤ X → 0 < (γ x).1 ∧ ∃ m < 0, HasDerivAt (fun x => L.lik D (γ x).1 (γ x).2) m x) ∧
    ∀ K : Set (ℝ × ℝ), IsCompact K → K ⊆ {p | 0 < p.1} → ∀ᶠ x in 𝓝[>] 0, γ x ∉ K

lemma falls_below (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) {a b : ℝ} (h : FallsFromLimit F.law D a b) : (F.law.lik D a b : EReal) < limitTop D := by
  obtain ⟨γ, X, hX, e, hd, hl⟩ := h
  -- along the path the log-likelihood falls
  have anti : StrictAntiOn (fun x => F.law.lik D (γ x).1 (γ x).2) (Ioc 0 X) := by
    refine strictAntiOn_of_deriv_neg (convex_Ioc 0 X) (fun x hx => ?_) fun x hx => ?_
    · obtain ⟨m, -, h⟩ := (hd x hx.1 hx.2).2; exact h.continuousAt.continuousWithinAt
    · have hx := interior_subset hx
      obtain ⟨m, hm, h⟩ := (hd x hx.1 hx.2).2; rw [h.deriv]; exact hm
  let x : ℕ → ℝ := fun k => X / 2 * (1 / ((k : ℝ) + 1))
  have x0 : ∀ k, 0 < x k := fun k => by simp only [x]; positivity
  have x1 : ∀ k, x k ≤ X / 2 := fun k => by
    have : 1 / ((k : ℝ) + 1) ≤ 1 := by rw [div_le_one (by positivity)]; have : (0 : ℝ) ≤ k := k.cast_nonneg; linarith
    simp only [x]; nlinarith
  have hx : Tendsto x atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.mpr ⟨by simpa only [mul_zero] using (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).const_mul (X / 2), .of_forall x0⟩
  have ends := (ways_out F hF hD hN).1 (fun k => (γ (x k)).1) (fun k => (γ (x k)).2) (fun k => (hd _ (x0 k) ((x1 k).trans (by linarith))).1) fun K hK hpos => hx.eventually (hl K hK hpos)
  have half : F.law.lik D a b < F.law.lik D (γ (X / 2)).1 (γ (X / 2)).2 := by
    have := anti ⟨half_pos hX, by linarith⟩ ⟨hX, le_rfl⟩ (half_lt_self hX)
    simp only [e] at this; exact this
  refine (EReal.coe_lt_coe_iff.mpr half).trans_le (le_trans ?_ ends)
  refine le_limsup_of_le (by isBoundedDefault) fun c hc => ?_
  obtain ⟨k, hk⟩ := hc.exists
  refine le_trans (EReal.coe_le_coe_iff.mpr ?_) hk
  exact anti.antitoneOn ⟨x0 k, (x1 k).trans (by linarith)⟩ ⟨half_pos hX, by linarith⟩ (x1 k)

/-- **Theorem 12 (b)** of truncated.rst, the seven families. If every member is in a part with a ceiling below `B`, or at the end of a path from outside of every closed and bounded set along which the log-likelihood falls, then no member reaches `B`,
and there is no highest point. The page's paths go straight from an edge of a chart to the member (`from_flat_edge`, `from_normal_edge`, `from_smallest_edge`, `from_exponential_edge`), or from the corner of two edges (`from_corner`). -/
theorem ceilings_prove_none (F : Family) (hF : LevAllowed F D) (hD : Data D) (hN : NoTime D) (h : ∀ a b, 0 < a → (∃ t : ℝ, F.law.lik D a b ≤ t ∧ (t : EReal) < limitTop D) ∨ FallsFromLimit F.law D a b) :
    (∀ a b, 0 < a → (F.law.lik D a b : EReal) < limitTop D) ∧ ¬ F.law.HasBest D := by
  have key : ∀ a b, 0 < a → (F.law.lik D a b : EReal) < limitTop D := fun a b ha => by
    rcases h a b ha with ⟨t, h1, h2⟩ | h
    · exact (EReal.coe_le_coe_iff.mpr h1).trans_lt h2
    · exact falls_below F hF hD hN h
  refine ⟨key, fun hb => ?_⟩
  obtain ⟨a, b, ha, h⟩ := (best_iff_limits F hF hD hN).mp hb
  exact absurd (key a b ha) (not_lt.mpr h)

/-! ### The page's paths -/

lemma leaves_slow {γ : ℝ → ℝ × ℝ} (h : Tendsto (fun x => (γ x).1) (𝓝[>] 0) (𝓝 0)) {K : Set (ℝ × ℝ)} (hK : IsCompact K) (hpos : K ⊆ {p | 0 < p.1}) : ∀ᶠ x in 𝓝[>] 0, γ x ∉ K := by
  rcases K.eq_empty_or_nonempty with rfl | hne
  · exact .of_forall fun k => notMem_empty _
  obtain ⟨p, hp, hmin⟩ := hK.exists_isMinOn hne continuous_fst.continuousOn
  have h0 : 0 < p.1 := hpos hp
  filter_upwards [h.eventually (gt_mem_nhds h0)] with x hx hmem
  exact absurd (isMinOn_iff.mp hmin _ hmem) (not_le.mpr hx)

lemma leaves_far {γ : ℝ → ℝ × ℝ} (h : Tendsto (fun x => (γ x).2) (𝓝[>] 0) atTop) {K : Set (ℝ × ℝ)} (hK : IsCompact K) : ∀ᶠ x in 𝓝[>] 0, γ x ∉ K := by
  obtain ⟨B, hB⟩ := (hK.image continuous_snd).bddAbove
  filter_upwards [h.eventually_gt_atTop B] with x hx hmem
  exact absurd (hB ⟨_, hmem, rfl⟩) (not_le.mpr hx)

lemma to_zero : Tendsto (fun x : ℝ => x) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds

/-- Next to the ages, in `(a, s) = (a, a c + b)`: from the edge `a = 0` with `s` held. -/
lemma from_flat_edge (L : Law) (c : ℝ) {a s : ℝ} (ha : 0 < a) (h : ∀ x, 0 < x → x ≤ a → ∃ m < 0, HasDerivAt (fun x => L.lik D x (s - x * c)) m x) : FallsFromLimit L D a (s - a * c) :=
  ⟨fun x => (x, s - x * c), a, ha, rfl, fun x h0 h1 => ⟨h0, h x h0 h1⟩, fun _ hK hpos => leaves_slow to_zero hK hpos⟩

/-- The normal law's upper tail, in `(h, k) = (a b, a ^ 2)`: from the edge `k = 0` with `h` held. -/
lemma from_normal_edge (L : Law) {h k : ℝ} (hk : 0 < k) (hd : ∀ x, 0 < x → x ≤ k → ∃ m < 0, HasDerivAt (fun x => L.lik D √x (h / √x)) m x) : FallsFromLimit L D √k (h / √k) := by
  refine ⟨fun x => (√x, h / √x), k, hk, rfl, fun x h0 h1 => ⟨sqrt_pos.mpr h0, hd x h0 h1⟩, fun _ hK hpos => leaves_slow ?_ hK hpos⟩
  have := (continuous_sqrt.tendsto 0).comp to_zero
  rw [sqrt_zero] at this; exact this

/-- The smallest value's upper tail, in `(h, a)`, `h = a exp b`: from the edge `a = 0` with `h` held. -/
lemma from_smallest_edge (L : Law) {h a : ℝ} (ha : 0 < a) (hd : ∀ x, 0 < x → x ≤ a → ∃ m < 0, HasDerivAt (fun x => L.lik D x (log (h / x))) m x) : FallsFromLimit L D a (log (h / a)) :=
  ⟨fun x => (x, log (h / x)), a, ha, rfl, fun x h0 h1 => ⟨h0, hd x h0 h1⟩, fun _ hK hpos => leaves_slow to_zero hK hpos⟩

/-- The logistic's and the largest value's upper tail, in `(a, e)`, `e = exp (-b)`: from the edge `e = 0` with `a` held. -/
lemma from_exponential_edge (L : Law) {a e : ℝ} (ha : 0 < a) (he : 0 < e) (hd : ∀ x, 0 < x → x ≤ e → ∃ m < 0, HasDerivAt (fun x => L.lik D a (-log x)) m x) : FallsFromLimit L D a (-log e) :=
  ⟨fun x => (a, -log x), e, he, rfl, fun x h0 h1 => ⟨ha, hd x h0 h1⟩, fun _ hK _ => leaves_far (tendsto_neg_atBot_atTop.comp tendsto_log_nhdsGT_zero) hK⟩

/-- From the corner of two edges, along the curve on which `b` is held: in the normal's tail `(x h, x ^ 2 k)`, in the smallest value's `(x h, x a)`. -/
lemma from_corner (L : Law) {a b : ℝ} (ha : 0 < a) (hd : ∀ x, 0 < x → x ≤ 1 → ∃ m < 0, HasDerivAt (fun x => L.lik D (x * a) b) m x) : FallsFromLimit L D a b := by
  refine ⟨fun x => (x * a, b), 1, one_pos, by simp only [one_mul], fun x h0 h1 => ⟨mul_pos h0 ha, hd x h0 h1⟩, fun _ hK hpos => leaves_slow ?_ hK hpos⟩
  have := (to_zero).mul_const a
  rw [zero_mul] at this; exact this

/-- The mirror image, for the lower tails: a path for the mirrored law and data is one for the law. -/
lemma falls_mirror {L : Law} {a b : ℝ} (h : FallsFromLimit L.flip (mirror D) a (-b)) : FallsFromLimit L D a b := by
  obtain ⟨γ, X, hX, e, hd, hl⟩ := h
  refine ⟨fun x => ((γ x).1, -(γ x).2), X, hX, by simp only [e, neg_neg], fun x h0 h1 => ⟨(hd x h0 h1).1, ?_⟩, fun K hK hpos => ?_⟩
  · obtain ⟨m, hm, h⟩ := (hd x h0 h1).2
    refine ⟨m, hm, h.congr_of_eventuallyEq (.of_forall fun x => ?_)⟩
    have := TruncatedLimitsCeiling.lik_mirror (L := L) (D := D) (γ x).1 (-(γ x).2)
    rw [neg_neg] at this; exact this.symm
  · have c : Continuous fun p : ℝ × ℝ => (p.1, -p.2) := by fun_prop
    filter_upwards [hl _ (hK.image c) (by rintro _ ⟨p, hp, rfl⟩; have h0 : 0 < p.1 := hpos hp; exact h0)] with x hx hmem
    exact hx ⟨_, hmem, by simp⟩

/-! ## Theorem 18 -/

/-- **Theorem 18** of truncated.rst: Theorem 12 (a) for the Gamma, the Beta, the InverseGaussian, the BirnbaumSaunders and the Gompertz, with the limits of Theorems 13 to 16. -/
theorem ceilings_prove_other_fits (hD : Data D) (hN : NoTime D) {J : Type*} {l ε : ℝ} {top : J → ℝ} (ht : ∀ j, top j ≤ l + ε) :
    (∀ T, Level T → ∀ (part : J → Set Inside) (fit : Inside), Covered (fun θ : Inside => T.lik D θ) part top → l ≤ T.lik D fit →
      (∀ θ : Inside, T.lik D θ ≤ T.lik D fit + ε) ∧ (levelTop T D ≤ (l : EReal) → HasBest T D)) ∧
    (∀ (part : J → Set Inside) (fit : Inside), Covered (fun θ : Inside => TruncatedTilt.inverseGaussian.lik D θ) part top → l ≤ TruncatedTilt.inverseGaussian.lik D fit →
      (∀ θ : Inside, TruncatedTilt.inverseGaussian.lik D θ ≤ TruncatedTilt.inverseGaussian.lik D fit + ε) ∧ (fallingTop TruncatedTilt.inverseGaussian D ≤ (l : EReal) → HasBest TruncatedTilt.inverseGaussian D)) ∧
    (∀ (part : J → Set Inside) (fit : Inside), Covered (fun θ : Inside => saundersLik D θ) part top → l ≤ saundersLik D fit →
      (∀ θ : Inside, saundersLik D θ ≤ saundersLik D fit + ε) ∧ (saundersTop D ≤ (l : EReal) → SaundersHasBest D)) ∧
    (Aged D → ∀ (part : J → Set Gomp) (fit : Gomp), Covered (fun θ : Gomp => gompLine D θ.1.1 θ.1.2) part top → l ≤ gompLine D fit.1.1 fit.1.2 →
      (∀ θ : Gomp, gompLine D θ.1.1 θ.1.2 ≤ gompLine D fit.1.1 fit.1.2 + ε) ∧ (gompTop D ≤ (l : EReal) → GompHasBest D)) :=
  ⟨fun _ hT _ fit h hl => ⟨covered_fit h hl ht, fun hB => (gamma_beta_limits hT hD hN).2.mpr ⟨fit, hB.trans (EReal.coe_le_coe_iff.mpr hl)⟩⟩,
    fun _ fit h hl => ⟨covered_fit h hl ht, fun hB => (inverse_limits hD hN).2.mpr ⟨fit, hB.trans (EReal.coe_le_coe_iff.mpr hl)⟩⟩,
    fun _ fit h hl => ⟨covered_fit h hl ht, fun hB => (saunders_limits hD hN).2.mpr ⟨fit, hB.trans (EReal.coe_le_coe_iff.mpr hl)⟩⟩,
    fun hA _ fit h hl => ⟨covered_fit h hl ht, fun hB => (TruncatedGompertz.gompertz_limits hD hA hN).2.mpr ⟨fit, hB.trans (EReal.coe_le_coe_iff.mpr hl)⟩⟩⟩

end Surpyval.TruncatedProven

#print axioms Surpyval.TruncatedProven.ceilings_prove_fit
#print axioms Surpyval.TruncatedProven.ceilings_prove_none
#print axioms Surpyval.TruncatedProven.ceilings_prove_other_fits
