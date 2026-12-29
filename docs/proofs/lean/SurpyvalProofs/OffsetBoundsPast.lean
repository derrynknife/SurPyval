import SurpyvalProofs.OffsetBoundsPath
import SurpyvalProofs.OffsetBoundsPairs

/-!
# Bounds of a model with an offset: a time that an offset can be past, and the slopes on a cell (`docs/proofs/offset_bounds.rst`)

What the page says beside its theorems: the bound at a time that some offsets are past, the second slopes of `F (δ, ξ)`, and the distance between two times in the far coordinate.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.OffsetBoundsPast

open FirstPageLaw FirstPageRows OffsetsMixturesNoBest OffsetsMixturesOffsetRows OffsetBoundsFloors OffsetBoundsPath
open OffsetBoundsRows (loss)

variable {L : Law} {rows : List OffRow} {x₁ l : ℝ}

/-- The members of the family with an offset below the first failure. -/
def Member (x₁ : ℝ) : Type := {θ : ℝ × (ℝ × ℝ) // θ.1 < x₁ ∧ 0 < θ.2.2}

instance : TopologicalSpace (Member x₁) := inferInstanceAs (TopologicalSpace {θ : ℝ × (ℝ × ℝ) // θ.1 < x₁ ∧ 0 < θ.2.2})

/-- `L` on the members. -/
noncomputable def lossOf (L : Law) (rows : List OffRow) (θ : Member x₁) : ℝ := loss L rows θ.1.1 θ.1.2

/-- The `C` of Proposition 1, a piece of the space of members, and that of Theorem 3 and Proposition 2, a piece of the set `R` of triples, are one. -/
theorem piece_is_piece (best : Member x₁) (hb : lossOf L rows best ≤ l) :
    Subtype.val '' piece (lossOf L rows) l best = connectedComponentIn (Region L rows x₁ l) best.1 := by
  have ind : IsInducing (Subtype.val : Member x₁ → ℝ × (ℝ × ℝ)) := ⟨rfl⟩
  have hbR : best.1 ∈ Region L rows x₁ l := ⟨best.2.1, best.2.2, hb⟩
  have hbS : best ∈ {x | lossOf L rows x ≤ l} := hb
  apply Subset.antisymm
  · refine IsPreconnected.subset_connectedComponentIn (ind.isPreconnected_image.2 isPreconnected_connectedComponentIn) ⟨best, mem_connectedComponentIn hbS, rfl⟩ ?_
    rintro _ ⟨x, hx, rfl⟩
    exact ⟨x.2.1, x.2.2, connectedComponentIn_subset _ _ hx⟩
  · intro y hy
    have hsub : connectedComponentIn (Region L rows x₁ l) best.1 ⊆ Region L rows x₁ l := connectedComponentIn_subset _ _
    have e : Subtype.val '' (Subtype.val ⁻¹' connectedComponentIn (Region L rows x₁ l) best.1 : Set (Member x₁)) = connectedComponentIn (Region L rows x₁ l) best.1 := by
      refine image_preimage_eq_of_subset fun z hz => ?_
      exact ⟨⟨z, (hsub hz).1, (hsub hz).2.1⟩, rfl⟩
    have pc : IsPreconnected (Subtype.val ⁻¹' connectedComponentIn (Region L rows x₁ l) best.1 : Set (Member x₁)) := by
      refine ind.isPreconnected_image.1 ?_
      have h := isPreconnected_connectedComponentIn (F := Region L rows x₁ l) (x := best.1)
      rw [← e] at h; exact h
    rw [← e] at hy
    obtain ⟨x, hx, rfl⟩ := hy
    exact ⟨x, pc.subset_connectedComponentIn (mem_connectedComponentIn hbR) (fun w hw => (hsub hw).2.2) hx, rfl⟩

/-! ## A time that an offset can be past -/

/-- "take its standard value there as minus infinity, to which that of the members goes as `γ` comes up to `t`". -/
theorem past_limit {t : ℝ} {p₀ : ℝ × ℝ} (h0 : 0 < p₀.2) :
    Tendsto (fun θ : ℝ × (ℝ × ℝ) => OffsetBoundsRows.std t θ.1 θ.2) (𝓝[{θ | θ.1 < t}] (t, p₀)) atBot := by
  have t1 : Tendsto (fun θ : ℝ × (ℝ × ℝ) => t - θ.1) (𝓝[{θ | θ.1 < t}] (t, p₀)) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
    · have : ContinuousAt (fun θ : ℝ × (ℝ × ℝ) => t - θ.1) (t, p₀) := by fun_prop
      simpa using this.tendsto.mono_left (nhdsWithin_le_nhds (s := {θ : ℝ × (ℝ × ℝ) | θ.1 < t}))
    · filter_upwards [self_mem_nhdsWithin] with θ hθ using sub_pos.2 hθ
  have t2 : Tendsto (fun θ : ℝ × (ℝ × ℝ) => θ.2.2) (𝓝[{θ | θ.1 < t}] (t, p₀)) (𝓝 p₀.2) :=
    ((by fun_prop : Continuous fun θ : ℝ × (ℝ × ℝ) => θ.2.2).tendsto (t, p₀)).mono_left nhdsWithin_le_nhds
  have t3 : Tendsto (fun θ : ℝ × (ℝ × ℝ) => -θ.2.1) (𝓝[{θ | θ.1 < t}] (t, p₀)) (𝓝 (-p₀.1)) :=
    ((by fun_prop : Continuous fun θ : ℝ × (ℝ × ℝ) => -θ.2.1).tendsto (t, p₀)).mono_left nhdsWithin_le_nhds
  exact ((t2.pos_mul_atBot h0 (tendsto_log_nhdsGT_zero.comp t1)).atBot_add t3).congr fun θ => (sub_eq_add_neg _ _).symm

lemma share_continuous (L : Law) (t : ℝ) : Continuous fun θ : Member x₁ => byAge L (t - θ.1.1) θ.1.2 := by
  have h := (byAge_continuous L).comp_continuous (f := fun θ : Member x₁ => (t - θ.1.1, θ.1.2))
    (by have := continuous_subtype_val (p := fun θ : ℝ × (ℝ × ℝ) => θ.1 < x₁ ∧ 0 < θ.2.2); fun_prop) fun θ => ⟨mem_univ _, θ.2.2⟩
  exact h

/-- "the proof of Proposition 1 for an upper bound on it holds as it stands", with condition 2 asked "for offsets before `t` alone": on `C` no standard value at `t` is as high as `v`, whatever the
place of `t` among the offsets of the stretch. The same with `γ₁ = -∞`. -/
theorem time_past {t v γ₁ γ₂ : ℝ} {best : Member x₁} (hb : lossOf L rows best ≤ l) (hb2 : best.1.1 < γ₂)
    (h0 : best.1.1 < t → OffsetBoundsRows.std t best.1.1 best.1.2 < v) (g2 : ∀ θ : Member x₁, θ.1.1 = γ₂ → l < lossOf L rows θ) :
    ((γ₁ < best.1.1 ∧ (∀ θ : Member x₁, θ.1.1 = γ₁ → l < lossOf L rows θ) ∧
        ∀ θ : Member x₁, γ₁ < θ.1.1 → θ.1.1 < γ₂ → θ.1.1 < t → OffsetBoundsRows.std t θ.1.1 θ.1.2 = v → l < lossOf L rows θ) ∨
      ∀ θ : Member x₁, θ.1.1 < γ₂ → θ.1.1 < t → OffsetBoundsRows.std t θ.1.1 θ.1.2 = v → l < lossOf L rows θ) →
    ∀ θ ∈ piece (lossOf L rows) l best, θ.1.1 < t → OffsetBoundsRows.std t θ.1.1 θ.1.2 < v := by
  have hoff : Continuous fun θ : Member x₁ => θ.1.1 := by
    have := continuous_subtype_val (p := fun θ : ℝ × (ℝ × ℝ) => θ.1 < x₁ ∧ 0 < θ.2.2); exact continuous_fst.comp this
  have below : ∀ θ : Member x₁, (θ.1.1 < t → OffsetBoundsRows.std t θ.1.1 θ.1.2 < v) ↔ byAge L (t - θ.1.1) θ.1.2 < L.F v := fun θ => by
    rw [byAge]
    split_ifs with h
    · exact ⟨fun _ => L.F_pos v, fun _ h' => absurd h' (by linarith)⟩
    · exact ⟨fun e => L.F_mono (e (by linarith)), fun e _ => L.F_mono.lt_iff_lt.1 e⟩
  have self : JoinedIn {x | lossOf L rows x ≤ l} best best := JoinedIn.refl hb
  intro h θ hθ
  rw [below]
  rcases h with ⟨hb1, g1, h2⟩ | h2
  · refine ((offset_bound_between hoff (share_continuous L t).continuousOn hb hb1 hb2 ((below _).1 h0) (fun θ hθ => hθ.elim (g1 θ) (g2 θ)) ?_ self).1 θ hθ).2
    intro θ a1 a2 e
    obtain ⟨b1, b2⟩ := OffsetBoundsRows.quantile_held (L := L) (γ := θ.1.1) θ.1.2 |>.1 e
    exact h2 θ a1 a2 b1 b2
  · refine ((offset_bound_between_far hoff (share_continuous L t).continuousOn hb hb2 ((below _).1 h0) g2 ?_ self).1 θ hθ).2
    intro θ a2 e
    obtain ⟨b1, b2⟩ := OffsetBoundsRows.quantile_held (L := L) (γ := θ.1.1) θ.1.2 |>.1 e
    exact h2 θ a2 b1 b2

/-! ## The slopes on a cell -/

section Slopes

variable {ℓ τ g g' h h' : ℝ → ℝ} {g'' h'' u N T x₀ s₀ δ ξ : ℝ}

set_option maxHeartbeats 1000000 in
/-- The formulas after **Theorem 2** of offset_bounds.rst, for one row: `z = x g + h` with `x = x₀ + T δ + ξ`, and `t`, `u` the slope of the row's term of the log-likelihood and minus its second slope.
With `z' = T g + x g' + h'` and `z'' = 2 T g' + x g'' + h''` the slopes of minus the term are `-t g` and `-t z'`, and the second ones `u g²`, `u z' g - t g'` and `u z'² - t z''`. -/
theorem row_slopes {z z' : ℝ} (ez : z = (x₀ + T * δ + ξ) * g (s₀ + δ) + h (s₀ + δ)) (ez' : z' = T * g (s₀ + δ) + (x₀ + T * δ + ξ) * g' (s₀ + δ) + h' (s₀ + δ))
    (hℓ : ∀ w, HasDerivAt ℓ (τ w) w) (hτ : HasDerivAt τ (-u) z)
    (hg : HasDerivAt g (g' (s₀ + δ)) (s₀ + δ)) (hg' : HasDerivAt g' g'' (s₀ + δ)) (hh : HasDerivAt h (h' (s₀ + δ)) (s₀ + δ)) (hh' : HasDerivAt h' h'' (s₀ + δ)) :
    HasDerivAt (fun ξ => -ℓ ((x₀ + T * δ + ξ) * g (s₀ + δ) + h (s₀ + δ))) (-τ z * g (s₀ + δ)) ξ ∧
    HasDerivAt (fun ξ => -τ ((x₀ + T * δ + ξ) * g (s₀ + δ) + h (s₀ + δ)) * g (s₀ + δ)) (u * g (s₀ + δ) ^ 2) ξ ∧
    HasDerivAt (fun δ => -τ ((x₀ + T * δ + ξ) * g (s₀ + δ) + h (s₀ + δ)) * g (s₀ + δ)) (u * z' * g (s₀ + δ) - τ z * g' (s₀ + δ)) δ ∧
    HasDerivAt (fun δ => -ℓ ((x₀ + T * δ + ξ) * g (s₀ + δ) + h (s₀ + δ))) (-τ z * z') δ ∧
    HasDerivAt (fun δ => -τ ((x₀ + T * δ + ξ) * g (s₀ + δ) + h (s₀ + δ)) * (T * g (s₀ + δ) + (x₀ + T * δ + ξ) * g' (s₀ + δ) + h' (s₀ + δ)))
      (u * z' ^ 2 - τ z * (2 * T * g' (s₀ + δ) + (x₀ + T * δ + ξ) * g'' + h'')) δ := by
  subst ez
  have sh : ∀ {f : ℝ → ℝ} {f' : ℝ}, HasDerivAt f f' (s₀ + δ) → HasDerivAt (fun δ => f (s₀ + δ)) f' δ := fun hf => hf.comp_const_add s₀ δ
  have xξ : HasDerivAt (fun ξ => x₀ + T * δ + ξ) 1 ξ := (hasDerivAt_id ξ).const_add _
  have xδ : HasDerivAt (fun δ => x₀ + T * δ + ξ) T δ := by simpa using (((hasDerivAt_id δ).const_mul T).const_add x₀).add_const ξ
  have zξ : HasDerivAt (fun ξ => (x₀ + T * δ + ξ) * g (s₀ + δ) + h (s₀ + δ)) (g (s₀ + δ)) ξ := ((xξ.mul_const _).add_const _).congr_deriv (one_mul _)
  have zδ : HasDerivAt (fun δ => (x₀ + T * δ + ξ) * g (s₀ + δ) + h (s₀ + δ)) z' δ := ((xδ.fun_mul (sh hg)).fun_add (sh hh)).congr_deriv ez'.symm
  have τξ := HasDerivAt.comp ξ (h₂ := τ) hτ zξ
  have τδ := HasDerivAt.comp δ (h₂ := τ) hτ zδ
  have z2 := (((sh hg).const_mul T).fun_add (xδ.fun_mul (sh hg'))).fun_add (sh hh')
  refine ⟨((hℓ _).comp ξ zξ).fun_neg.congr_deriv (by ring), (τξ.fun_neg.mul_const _).congr_deriv (by ring), (τδ.fun_neg.fun_mul (sh hg)).congr_deriv ?_,
    ((hℓ _).comp δ zδ).fun_neg.congr_deriv (by ring), (τδ.fun_neg.fun_mul z2).congr_deriv ?_⟩
  · simp only [Function.comp]; ring
  · simp only [Function.comp]; rw [ez']; ring

/-- The terms in `N`, from `-N log x`: `N / x²`, `N T / x²` and `N T² / x²`. -/
theorem count_slopes (hx : 0 < x₀ + T * δ + ξ) :
    HasDerivAt (fun ξ => -(N * log (x₀ + T * δ + ξ))) (-(N / (x₀ + T * δ + ξ))) ξ ∧ HasDerivAt (fun ξ => -(N / (x₀ + T * δ + ξ))) (N / (x₀ + T * δ + ξ) ^ 2) ξ ∧
      HasDerivAt (fun δ => -(N / (x₀ + T * δ + ξ))) (N * T / (x₀ + T * δ + ξ) ^ 2) δ ∧ HasDerivAt (fun δ => -(N * log (x₀ + T * δ + ξ))) (-(N * T / (x₀ + T * δ + ξ))) δ ∧
        HasDerivAt (fun δ => -(N * T / (x₀ + T * δ + ξ))) (N * T ^ 2 / (x₀ + T * δ + ξ) ^ 2) δ := by
  have xξ : HasDerivAt (fun ξ => x₀ + T * δ + ξ) 1 ξ := (hasDerivAt_id ξ).const_add _
  have xδ : HasDerivAt (fun δ => x₀ + T * δ + ξ) T δ := by simpa using (((hasDerivAt_id δ).const_mul T).const_add x₀).add_const ξ
  refine ⟨((xξ.log hx.ne').const_mul N).fun_neg.congr_deriv (by ring), ((hasDerivAt_const ξ N).fun_div xξ hx.ne').fun_neg.congr_deriv (by ring),
    ((hasDerivAt_const δ N).fun_div xδ hx.ne').fun_neg.congr_deriv (by ring), ((xδ.log hx.ne').const_mul N).fun_neg.congr_deriv (by ring),
    ((hasDerivAt_const δ (N * T)).fun_div xδ hx.ne').fun_neg.congr_deriv (by ring)⟩

/-- "with that `T` so is `F_δξ (0, 0)`": minus the ratio of the mixed second slope to that in `x` takes the mixed slope away. -/
theorem mixed_gone {fsx fxx : ℝ} (h : fxx ≠ 0) : fsx + -(fsx / fxx) * fxx = 0 := by field_simp; ring

/-- "and so for two ways at once": the mixed second slope of `log P`, for a unit that failed between two times. `(gz, gD)` are the slopes of `z` and `D` on the one way, as functions along the other,
on which the slopes of `z` and `D` are `a'` and `b'`. -/
theorem pair_two_ways {a b gz gD : ℝ → ℝ} {t a' b' gz' gD' : ℝ} (hD : 0 < b t) (ha : HasDerivAt a a' t) (hb : HasDerivAt b b' t) (hz : HasDerivAt gz gz' t)
    (hd : HasDerivAt gD gD' t) : HasDerivAt (fun t => OffsetBoundsPairs.e L (a t) (b t) * gz t + OffsetBoundsPairs.p₂ L (a t) (b t) * gD t)
      (-(OffsetBoundsPairs.kzz L (a t) (b t) * (a' * gz t) + OffsetBoundsPairs.kzD L (a t) (b t) * (a' * gD t + b' * gz t) + OffsetBoundsPairs.kDD L (a t) (b t) * (b' * gD t)
        - OffsetBoundsPairs.e L (a t) (b t) * gz' - OffsetBoundsPairs.p₂ L (a t) (b t) * gD')) t := by
  obtain ⟨r1, r2⟩ := OffsetBoundsPairs.ratio_way (L := L) hD ha hb
  refine (((r2.sub r1).mul hz).add (r2.mul hd)).congr_deriv ?_
  simp only [Pi.sub_apply, OffsetBoundsPairs.kzz, OffsetBoundsPairs.kzD, OffsetBoundsPairs.kDD, OffsetBoundsPairs.e]; ring

end Slopes

/-! ## Two times in the far coordinate -/

/-- `∫ v ^ n / (1 + s v) ^ (n + 1)` from `d` to `d'`. -/
noncomputable def farBit (n : ℕ) (d d' s : ℝ) : ℝ := ∫ v in d..d', v ^ n / (1 + s * v) ^ (n + 1)

lemma farBit_deriv (n : ℕ) {d d' s : ℝ} (hd : d ≤ d') (h1 : 0 < 1 + s * d) (h2 : 0 < 1 + s * d') :
    HasDerivAt (farBit n d d') (-((n + 1 : ℕ) * farBit (n + 1) d d' s)) s := by
  -- near `s` the ages stay away from 0
  set m := min (1 + s * d) (1 + s * d')
  set M := max |d| |d'|
  have hm : 0 < m := lt_min h1 h2
  have hM : 0 ≤ M := (abs_nonneg d).trans (le_max_left _ _)
  set ε := m / (2 * (M + 1))
  have hε : 0 < ε := by positivity
  have vM : ∀ v ∈ Icc d d', |v| ≤ M := fun v hv => abs_le.2 ⟨by have := neg_abs_le d; have := le_max_left |d| |d'|; linarith [hv.1],
    by have := le_abs_self d'; have := le_max_right |d| |d'|; linarith [hv.2]⟩
  have low : ∀ v ∈ Icc d d', ∀ r ∈ Metric.ball s ε, m / 2 ≤ 1 + r * v := fun v hv r hr => by
    have a1 : m ≤ 1 + s * v := by
      rcases le_total 0 s with h | h
      · exact (min_le_left _ _).trans (by have := mul_le_mul_of_nonneg_left hv.1 h; linarith)
      · exact (min_le_right _ _).trans (by have := mul_le_mul_of_nonpos_left hv.2 h; linarith)
    have a2 : |(r - s) * v| ≤ ε * M := by
      rw [abs_mul]; exact mul_le_mul (by rw [← Real.dist_eq]; exact (Metric.mem_ball.1 hr).le) (vM v hv) (abs_nonneg _) hε.le
    have a3 : ε * M ≤ m / 2 := by
      have : ε * (M + 1) = m / 2 := by simp only [ε]; field_simp
      nlinarith
    have := (abs_le.1 (a2.trans a3)).1
    linarith [show (r - s) * v = r * v - s * v by ring]
  have uI : uIoc d d' ⊆ Icc d d' := by rw [uIoc_of_le hd]; exact Ioc_subset_Icc_self
  have cont : ∀ k j : ℕ, ∀ r ∈ Metric.ball s ε, ContinuousOn (fun v : ℝ => v ^ k / (1 + r * v) ^ j) (Icc d d') := fun k j r hr =>
    (by fun_prop : ContinuousOn (fun v : ℝ => v ^ k) _).div (by fun_prop) fun v hv => pow_ne_zero _ (show 0 < 1 + r * v by linarith [low v hv r hr]).ne'
  have hs : s ∈ Metric.ball s ε := Metric.mem_ball_self hε
  have key := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := d) (b := d') (s := Metric.ball s ε) (x₀ := s)
    (F := fun r v => v ^ n / (1 + r * v) ^ (n + 1)) (F' := fun r v => -((n + 1 : ℕ) * (v ^ (n + 1) / (1 + r * v) ^ (n + 2))))
    (bound := fun _ => (n + 1 : ℕ) * (M ^ (n + 1) / (m / 2) ^ (n + 2))) (Metric.ball_mem_nhds s hε) ?_ ?_ ?_ ?_ ?_ ?_
  · refine key.2.congr_deriv ?_
    rw [intervalIntegral.integral_neg, intervalIntegral.integral_const_mul]; rfl
  · filter_upwards [Metric.ball_mem_nhds s hε] with r hr
    exact ((cont n (n + 1) r hr).mono uI).aestronglyMeasurable measurableSet_uIoc
  · refine ContinuousOn.intervalIntegrable ?_
    rw [uIcc_of_le hd]; exact cont n (n + 1) s hs
  · exact (((cont (n + 1) (n + 2) s hs).const_mul _).neg.mono uI).aestronglyMeasurable measurableSet_uIoc
  · refine Eventually.of_forall fun v hv r hr => ?_
    have l1 := low v (uI hv) r hr
    have l0 : 0 < 1 + r * v := by linarith
    rw [norm_neg, norm_mul, norm_div, norm_pow, norm_pow, Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_pos l0, abs_of_nonneg (Nat.cast_nonneg _)]
    refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
    exact div_le_div₀ (pow_nonneg hM _) (pow_le_pow_left₀ (abs_nonneg _) (vM v (uI hv)) _) (by positivity) (pow_le_pow_left₀ (by positivity) l1 _)
  · exact intervalIntegrable_const
  · refine Eventually.of_forall fun v hv r hr => ?_
    have l1 := low v (uI hv) r hr
    have l0 : 1 + r * v ≠ 0 := (show 0 < 1 + r * v by linarith).ne'
    have d1 : HasDerivAt (fun r => 1 + r * v) v r := by simpa using ((hasDerivAt_id r).mul_const v).const_add 1
    refine ((hasDerivAt_const r (v ^ n)).fun_div (d1.fun_pow (n + 1)) (pow_ne_zero _ l0)).congr_deriv ?_
    push_cast
    field_simp
    ring

/-- "In the far coordinate it and its derivatives are the integrals over `d` from the first time to the second of `1 / (1 + s d)`, `-d / (1 + s d)²` and `2 d² / (1 + s d)³`". -/
theorem far_distance {d d' s : ℝ} (hd : d ≤ d') (h1 : 0 < 1 + s * d) (h2 : 0 < 1 + s * d') :
    far_y s d' - far_y s d = ∫ v in d..d', 1 / (1 + s * v) ∧
      HasDerivAt (fun s => ∫ v in d..d', 1 / (1 + s * v)) (∫ v in d..d', -v / (1 + s * v) ^ 2) s ∧
        HasDerivAt (fun s => ∫ v in d..d', -v / (1 + s * v) ^ 2) (∫ v in d..d', 2 * v ^ 2 / (1 + s * v) ^ 3) s := by
  have e0 : (fun s => ∫ v in d..d', 1 / (1 + s * v)) = farBit 0 d d' := by funext s; simp [farBit]
  have e1 : (fun s => ∫ v in d..d', -v / (1 + s * v) ^ 2) = fun s => -farBit 1 d d' s := by
    funext s; rw [farBit, ← intervalIntegral.integral_neg]; refine intervalIntegral.integral_congr fun v _ => ?_; ring
  have e2 : ∫ v in d..d', 2 * v ^ 2 / (1 + s * v) ^ 3 = 2 * farBit 2 d d' s := by
    rw [farBit, ← intervalIntegral.integral_const_mul]; refine intervalIntegral.integral_congr fun v _ => ?_; ring
  refine ⟨?_, ?_, ?_⟩
  · rcases eq_or_ne s 0 with rfl | hs
    · simp [far_y]
    · have pos : ∀ v ∈ uIcc d d', 1 + s * v ≠ 0 := fun v hv => by
        rw [uIcc_of_le hd] at hv
        have : 0 < 1 + s * v := by
          rcases le_total 0 s with h | h
          · have := mul_le_mul_of_nonneg_left hv.1 h; linarith
          · have := mul_le_mul_of_nonpos_left hv.2 h; linarith
        exact this.ne'
      rw [far_y, far_y, ite_eq_right hs, ite_eq_right hs]
      refine (intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun v => log (1 + s * v) / s) (fun v hv => ?_) ?_).symm
      · have d1 : HasDerivAt (fun v => 1 + s * v) s v := by simpa using ((hasDerivAt_id v).const_mul s).const_add 1
        exact ((d1.log (pos v hv)).div_const s).congr_deriv (by have := pos v hv; field_simp)
      · exact ContinuousOn.intervalIntegrable (continuousOn_const.div (by fun_prop : Continuous fun v : ℝ => 1 + s * v).continuousOn pos)
  · rw [e0]
    refine (farBit_deriv 0 hd h1 h2).congr_deriv ?_
    rw [show ∫ v in d..d', -v / (1 + s * v) ^ 2 = -farBit 1 d d' s from congrFun e1 s]; simp
  · rw [e1, e2]
    exact (farBit_deriv 1 hd h1 h2).fun_neg.congr_deriv (by push_cast; ring)

/-- After **Theorem 3** of offset_bounds.rst: "a unit still running that the offset comes near or passes on the cell is put at the most that it adds". With the age as `u = log (x - γ) + q ≤ U`, `A ≤ A'`
and `b` between `b₁` and `b₂`, its standard value is at most `A' + max (b₁ U, b₂ U)`, the first where `U ≤ 0`, and `-log S₀` rises. -/
theorem running_most {A A' b b₁ b₂ u U : ℝ} (hA : A ≤ A') (hb : 0 ≤ b) (h1 : b₁ ≤ b) (h2 : b ≤ b₂) (hu : u ≤ U) :
    A + b * u ≤ A' + max (b₁ * U) (b₂ * U) ∧ (U ≤ 0 → max (b₁ * U) (b₂ * U) = b₁ * U) ∧ Monotone fun w => -log (1 - L.F w) := by
  refine ⟨?_, fun hU => max_eq_left (mul_le_mul_of_nonpos_right (h1.trans h2) hU), fun w w' h => ?_⟩
  · have a1 := mul_le_mul_of_nonneg_left hu hb
    have a2 : b * U ≤ max (b₁ * U) (b₂ * U) := by
      rcases le_total 0 U with h | h
      · exact (mul_le_mul_of_nonneg_right h2 h).trans (le_max_right _ _)
      · exact (mul_le_mul_of_nonpos_right h1 h).trans (le_max_left _ _)
    linarith
  · have := log_le_log (sub_pos.2 (L.F_lt_one w')) (sub_le_sub_left (L.F_mono.monotone h) 1)
    simp only; linarith

#print axioms piece_is_piece
#print axioms past_limit
#print axioms time_past
#print axioms row_slopes
#print axioms count_slopes
#print axioms mixed_gone
#print axioms pair_two_ways
#print axioms far_distance
#print axioms running_most

end Surpyval.OffsetBoundsPast
