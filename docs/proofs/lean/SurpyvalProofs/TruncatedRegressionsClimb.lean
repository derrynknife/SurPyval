import SurpyvalProofs.TruncatedRegressionsOnePeak
import SurpyvalProofs.FirstPageClimb

/-!
# A climb arrives

Theorem 13 of `docs/proofs/truncated_regressions.rst`. The climb is that of the first page (`IsClimb`), in any parameters that are one-to-one with `(k, b)` and smooth both ways.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave FirstPageClimb

/-! ## The log-likelihood is smooth -/

/-- The law is smooth. -/
structure Smooth (F g : ℝ → ℝ) : Prop where
  F : ContDiff ℝ 2 F
  g : ContDiff ℝ 2 g

lemma small_smooth : Smooth smallF smallDens := ⟨by unfold smallF; fun_prop, by unfold smallDens; fun_prop⟩

lemma logisF_smooth : ContDiff ℝ 2 logisF := by
  unfold logisF
  exact (contDiff_const.add (contDiff_exp.comp contDiff_neg)).inv fun z => (show (0 : ℝ) < 1 + exp (-z) by positivity).ne'

lemma logis_smooth : Smooth logisF (fun z => logisF z * (1 - logisF z)) := ⟨logisF_smooth, logisF_smooth.mul (contDiff_const.sub logisF_smooth)⟩

lemma normDens_smooth : ContDiff ℝ 2 normDens := by unfold normDens bell; fun_prop

lemma norm_smooth : Smooth normF normDens := by
  refine ⟨?_, normDens_smooth⟩
  have d : deriv normF = normDens := funext fun z => (normal_is_law.density z).deriv
  rw [show (2 : WithTop ℕ∞) = 1 + 1 by norm_num, contDiff_succ_iff_deriv]
  exact ⟨fun z => (normal_is_law.density z).differentiableAt, by simp, by rw [d]; exact normDens_smooth.of_le (by norm_num)⟩

variable {F g ψ : ℝ → ℝ}

lemma rowTerm_smooth (h : LogConcaveLaw F g ψ) (hs : Smooth F g) {row : LineRow} (hr : row.Legal) {q : ℝ × ℝ} (hq : 0 < q.2) :
    ContDiffAt ℝ 2 (fun q : ℝ × ℝ => rowTerm F g row q.1 q.2) q := by
  have f : ∀ v : EReal, ContDiff ℝ 2 fun q : ℝ × ℝ => failedBy F q.1 q.2 v := by
    intro v
    induction v with
    | bot => simp only [failedBy_bot]; exact contDiff_const
    | top => simp only [failedBy_top]; exact contDiff_const
    | coe v => simp only [failedBy_coe]; exact hs.F.comp (by fun_prop)
  have c : ∀ A B, ContDiff ℝ 2 fun q : ℝ × ℝ => chanceIn F q.1 q.2 A B := fun A B => (f B).sub (f A)
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y =>
    have d : ContDiff ℝ 2 fun q : ℝ × ℝ => q.2 * g (q.1 + q.2 * y) := contDiff_snd.mul (hs.g.comp (by fun_prop))
    exact (d.contDiffAt.log (mul_pos hq (h.pos _)).ne').sub ((c l r).contDiffAt.log (chanceIn_pos h hq (hr.2.1.trans_le hr.2.2)).ne')
  | within A B =>
    exact ((c A B).contDiffAt.log (chanceIn_pos h hq hr.2.2.1).ne').sub ((c l r).contDiffAt.log (chanceIn_pos h hq (hr.2.1.trans_lt (hr.2.2.1.trans_le hr.2.2.2))).ne')

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

lemma lawLik_smooth (h : LogConcaveLaw F g ψ) (hs : Smooth F g) (hr : ∀ i, (rows i).Legal) : ContDiffOn ℝ 2 (lawLik F g rows x) (halfSpace p) := by
  intro θ hθ
  refine ContDiffAt.contDiffWithinAt ?_
  refine ContDiffAt.sum fun i _ => contDiffAt_const.mul ?_
  have e : (fun θ : (Fin p → ℝ) × ℝ => (x i ⬝ᵥ θ.1, θ.2)) = fun θ => (zAt (x i) 0 θ, θ.2) := by funext θ; rw [zAt_apply, mul_zero, add_zero]
  have c : ContDiffAt ℝ 2 (fun θ : (Fin p → ℝ) × ℝ => (x i ⬝ᵥ θ.1, θ.2)) θ := by rw [e]; exact ((zAt (x i) 0).contDiff.prodMk contDiff_snd).contDiffAt
  exact ContDiffAt.comp (f := fun θ : (Fin p → ℝ) × ℝ => (x i ⬝ᵥ θ.1, θ.2)) (g := fun q : ℝ × ℝ => rowTerm F g (rows i) q.1 q.2) θ (rowTerm_smooth h hs (hr i) hθ) c

/-- Parameters that are one-to-one with `(k, b)`, `b > 0`, and smooth both ways: `V` is their range, `T` gives `(k, b)`, `T'` goes back. -/
structure RegressionParameters {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (V : Set E) (T : E → (Fin p → ℝ) × ℝ) (T' : (Fin p → ℝ) × ℝ → E) : Prop where
  isOpen : IsOpen V
  smooth : ContDiffOn ℝ 2 T V
  smooth' : ContDiffOn ℝ 2 T' (halfSpace p)
  maps : MapsTo T V (halfSpace p)
  maps' : MapsTo T' (halfSpace p) V
  left : ∀ y ∈ V, T' (T y) = y
  right : ∀ θ ∈ halfSpace p, T (T' θ) = θ

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {V : Set E} {T : E → (Fin p → ℝ) × ℝ} {T' : (Fin p → ℝ) × ℝ → E}

/-- If the points as good as the start are a closed and bounded set of the half-space, and a point with the slope 0 is higher than every other, a climb goes to the best answer. -/
lemma climb_arrives (h : LogConcaveLaw F g ψ) (hs : Smooth F g) (hr : ∀ i, (rows i).Legal) (hT : RegressionParameters V T T')
    (one : ∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → HasFDerivAt (lawLik F g rows x) (0 : (Fin p → ℝ) × ℝ →L[ℝ] ℝ) θ → ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik F g rows x θ' < lawLik F g rows x θ)
    {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {y : ℕ → E} (hy : IsClimb V (fun y => lawLik F g rows x (T y)) lo hi P y) (h0 : y 0 ∈ V)
    (hK : IsCompact {θ : (Fin p → ℝ) × ℝ | 0 < θ.2 ∧ lawLik F g rows x (T (y 0)) ≤ lawLik F g rows x θ}) :
    ∃ θ, IsBest F g rows x θ ∧ (∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik F g rows x θ' < lawLik F g rows x θ) ∧ Tendsto y atTop (𝓝 (T' θ)) := by
  have op := isOpen_halfSpace p
  have smooth := lawLik_smooth (x := x) h hs hr
  obtain ⟨θ, hθ, best⟩ := GeneralBest.exists_highest_of_bounded (J := halfSpace p) (f := lawLik F g rows x) hK (fun θ hθ => hθ.1)
    (fun θ hθ => (lawLik_continuousAt h hr hθ.1).continuousWithinAt) (x₀ := T (y 0)) (hT.maps h0) fun θ h1 h2 => ⟨h1, h2⟩
  have flat : ∀ θ ∈ halfSpace p, DifferentiableAt ℝ (lawLik F g rows x) θ := fun θ hθ => ((smooth.contDiffAt (op.mem_nhds hθ)).differentiableAt (by norm_num))
  have loc : IsLocalMax (lawLik F g rows x) θ := by filter_upwards [op.mem_nhds hθ] with z hz using best z hz
  have d0 : HasFDerivAt (lawLik F g rows x) (0 : (Fin p → ℝ) × ℝ →L[ℝ] ℝ) θ := by
    have := (flat θ hθ).hasFDerivAt; rwa [loc.fderiv_eq_zero] at this
  have top := one θ hθ d0
  refine ⟨θ, ⟨hθ, best⟩, top, ?_⟩
  refine climb_converges hT.isOpen (smooth.comp hT.smooth hT.maps) hlo hy h0 ?_ fun z hz hz0 => ?_
  · have : {z ∈ V | lawLik F g rows x (T (y 0)) ≤ lawLik F g rows x (T z)} = T' '' {θ : (Fin p → ℝ) × ℝ | 0 < θ.2 ∧ lawLik F g rows x (T (y 0)) ≤ lawLik F g rows x θ} := by
      ext z
      constructor
      · rintro ⟨h1, h2⟩; exact ⟨T z, ⟨hT.maps h1, h2⟩, hT.left z h1⟩
      · rintro ⟨q, ⟨h1, h2⟩, rfl⟩; exact ⟨hT.maps' h1, by rw [hT.right q h1]; exact h2⟩
    show IsCompact {z ∈ V | lawLik F g rows x (T (y 0)) ≤ lawLik F g rows x (T z)}
    rw [this]; exact hK.image_of_continuousOn (hT.smooth'.continuousOn.mono fun q hq => hq.1)
  · have hTz := hT.maps hz
    have a : HasFDerivAt (fun y => lawLik F g rows x (T y)) (0 : E →L[ℝ] ℝ) (T' (T z)) := by
      rw [hT.left z hz, ← hz0]
      exact (((smooth.comp hT.smooth hT.maps).contDiffAt (hT.isOpen.mem_nhds hz)).differentiableAt (by norm_num)).hasFDerivAt
    have b := a.comp (T z) ((hT.smooth'.contDiffAt (op.mem_nhds hTz)).differentiableAt (by norm_num)).hasFDerivAt
    rw [ContinuousLinearMap.zero_comp] at b
    have c : HasFDerivAt (lawLik F g rows x) (0 : (Fin p → ℝ) × ℝ →L[ℝ] ℝ) (T z) := by
      refine b.congr_of_eventuallyEq ?_
      filter_upwards [op.mem_nhds hTz] with q hq
      simp only [Function.comp]; rw [hT.right q hq]
    by_contra hne
    have ne : θ ≠ T z := fun e => hne (by rw [e, hT.left z hz])
    exact absurd (best _ hTz) (not_le.2 (one _ hTz c θ hθ ne))

/-- The kinds of data of Theorem 10. -/
inductive OnePeakKind (rows : ι → LineRow) (x : ι → Fin p → ℝ) : (ℝ → ℝ) → (ℝ → ℝ) → Prop
  | followed (hf : ∀ i, Followed (rows i)) (hrank : LawFullRank x) (ho : ∃ o, ∀ i, x i ⬝ᵥ o = 1) : OnePeakKind rows x smallF smallDens
  | normal (he : ∀ i, Exact (rows i)) (hrank : LawFullRank x) : OnePeakKind rows x normF normDens
  | open_small (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤)
      (hd : ((∃ i, Exact (rows i)) ∧ LawFullRank x) ∨ ∀ (κ : Fin p → ℝ) (β : ℝ), (∀ i v, FiniteEnd (rows i) v → x i ⬝ᵥ κ + β * v = 0) → κ = 0 ∧ β = 0) : OnePeakKind rows x smallF smallDens
  | open_normal (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤)
      (hd : ((∃ i, Exact (rows i)) ∧ LawFullRank x) ∨ ∀ (κ : Fin p → ℝ) (β : ℝ), (∀ i v, FiniteEnd (rows i) v → x i ⬝ᵥ κ + β * v = 0) → κ = 0 ∧ β = 0) : OnePeakKind rows x normF normDens
  | open_logistic (hw : ∀ i, (rows i).l = ⊥ ∧ (rows i).r = ⊤)
      (hd : ((∃ i, Exact (rows i)) ∧ LawFullRank x) ∨ ∀ (κ : Fin p → ℝ) (β : ℝ), (∀ i v, FiniteEnd (rows i) v → x i ⬝ᵥ κ + β * v = 0) → κ = 0 ∧ β = 0) :
      OnePeakKind rows x logisF (fun z => logisF z * (1 - logisF z))

/-- **Theorem 10** in one: for each of its kinds a point with the slope 0 is higher than every other. -/
theorem one_peak [Nonempty ι] (hk : OnePeakKind rows x F g) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) :
    ∀ θ : (Fin p → ℝ) × ℝ, 0 < θ.2 → HasFDerivAt (lawLik F g rows x) (0 : (Fin p → ℝ) × ℝ →L[ℝ] ℝ) θ → ∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik F g rows x θ' < lawLik F g rows x θ := by
  intro θ hθ h0
  cases hk with
  | followed hf hrank ho => exact one_peak_followed hr hsay hf hrank ho hθ (Or.inl h0)
  | normal he hrank => exact one_peak_normal hr he hrank hθ (Or.inl h0)
  | open_small hw hd => exact one_peak_no_windows small_tame.toPeaked hr hsay hw hd hθ (Or.inl h0)
  | open_normal hw hd => exact one_peak_no_windows norm_tame.toPeaked hr hsay hw hd hθ (Or.inl h0)
  | open_logistic hw hd => exact one_peak_no_windows logis_tame.toPeaked hr hsay hw hd hθ (Or.inl h0)

/-- **Theorem 13** of truncated_regressions.rst, where 1 to 3 of Theorem 7 hold: for data of a kind in Theorem 10 a climb, as the first page defines it, goes to the best answer from any
start. -/
theorem climb_to_best_of_three [Nonempty ι] (hk : OnePeakKind rows x F g) (hr : ∀ i, (rows i).Legal) (hsay : ∀ i, (rows i).Says) (h1 : Held rows x) (h2 : OpenAtAnEnd rows)
    (h3 : ¬∃ γ, RuleExplains rows x γ) (hT : RegressionParameters V T T') {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {y : ℕ → E}
    (hy : IsClimb V (fun y => lawLik F g rows x (T y)) lo hi P y) (h0 : y 0 ∈ V) :
    ∃ θ, IsBest F g rows x θ ∧ (∀ θ' : (Fin p → ℝ) × ℝ, 0 < θ'.2 → θ' ≠ θ → lawLik F g rows x θ' < lawLik F g rows x θ) ∧ Tendsto y atTop (𝓝 (T' θ)) := by
  have one := one_peak hk hr hsay
  have go : ∀ {ψ : ℝ → ℝ}, Tame F g ψ → Smooth F g → _ := fun ht hs =>
    climb_arrives ht.toLogConcaveLaw hs hr hT one hlo hy h0 (level_compact ht hr h1 h2 h3 _)
  cases hk with
  | followed hf hrank ho => exact go small_tame small_smooth
  | normal he hrank => exact go norm_tame norm_smooth
  | open_small hw hd => exact go small_tame small_smooth
  | open_normal hw hd => exact go norm_tame norm_smooth
  | open_logistic hw hd => exact go logis_tame logis_smooth

end rows

#print axioms climb_arrives
#print axioms climb_to_best_of_three

end Surpyval.TruncatedRegressions
