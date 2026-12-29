import SurpyvalProofs.ExcessRates

/-!
# `ExcessHazard`: when there is a best answer

Theorems E3 and E4 of `docs/proofs/additive_distributional.rst`: without covariates (`excess_no_covariates`), with groups and one interval (`excess_groups_iff`), and
covariates that separate (`excess_separated`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.ExcessNoBest

open Surpyval.ExcessRates

variable {ι κ : Type*} [Fintype ι] {p : ℕ} {D : ExData ι κ p}

/-! ## One rate: where the slope at 0 is not above 0 the function falls -/

omit [Fintype ι] in
lemma one_falls {E : Finset ι} {n q a : ι → ℝ} {T : ℝ} (hn : ∀ i ∈ E, 0 < n i) (hq : ∀ i ∈ E, 0 ≤ q i) (ha : ∀ i ∈ E, 0 < a i)
    (h : ¬ Lifts E n q a T) {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    oneLik E n q a T y ≤ oneLik E n q a T x ∧ (0 < T → x < y → oneLik E n q a T y < oneLik E n q a T x) := by
  have h1 : (∀ i ∈ E, q i ≠ 0) ∧ ∑ i ∈ E, n i * a i / q i - T ≤ 0 := by unfold Lifts at h; push Not at h; exact h
  have hq' : ∀ i ∈ E, 0 < q i := fun i hi => lt_of_le_of_ne (hq i hi) (h1.1 i hi).symm
  have hf : ∀ {x}, 0 ≤ x → OneFinite E q a x := fun hx => ⟨hx, fun i hi => add_pos_of_pos_of_nonneg (hq' i hi) (mul_nonneg hx (ha i hi).le)⟩
  have h2 := one_tangent (T := T) hn ha (hf hx) (hf (hx.trans hxy))
  have h3 : oneSlope E n q a T x ≤ 0 := by
    refine le_trans (sub_le_sub_right (Finset.sum_le_sum fun i hi => ?_) _) h1.2
    exact div_le_div_of_nonneg_left (mul_nonneg (hn i hi).le (ha i hi).le) (hq' i hi) (by linarith [mul_nonneg hx (ha i hi).le])
  have h4 := mul_nonpos_of_nonpos_of_nonneg h3 (sub_nonneg.2 hxy)
  refine ⟨by linarith [h2.1], fun hT hlt => ?_⟩
  rcases E.eq_empty_or_nonempty with rfl | hE
  · simp only [oneLik, Finset.sum_empty, zero_sub]; nlinarith
  · linarith [h2.2 hE hlt.ne']

/-! ## Theorem E3 -/

/-- **Theorem E3** of additive_distributional.rst, without covariates. There is a best answer, and the best answers are those in which each interval has its own best rate
(Lemma E1). -/
theorem excess_no_covariates [Fintype κ] (hD : D.Legal) (hz : ∀ i, D.z i = 0) :
    (∃ lam β, IsExBest D lam β) ∧ ∀ lam β, IsExBest D lam β ↔ ∀ k, D.PartFinite k (lam k) β ∧ ∀ x, D.PartFinite k x β → D.partLik k x β ≤ D.partLik k (lam k) β := by
  classical
  have hr : ∀ β i, D.r β i = 1 := fun β i => by simp [ExData.r, hz]
  have hp : ∀ k x β β', D.partLik k x β = D.partLik k x β' := fun k x β β' => by simp only [ExData.partLik, hr]
  have hfin : ∀ k x β β', D.PartFinite k x β → D.PartFinite k x β' := fun k x β β' h => by simpa only [ExData.PartFinite, hr] using h
  have hiff : ∀ lam β, IsExBest D lam β ↔ ∀ k, D.PartFinite k (lam k) β ∧ ∀ x, D.PartFinite k x β → D.partLik k x β ≤ D.partLik k (lam k) β := by
    intro lam β
    constructor
    · intro hb k
      refine ⟨hb.1 k, fun x hx => ?_⟩
      have h1 := hb.2 (Function.update lam k x) β fun j => by
        by_cases hj : j = k
        · subst hj; rwa [Function.update_self]
        · rw [Function.update_of_ne hj]; exact hb.1 j
      unfold ExData.logLik at h1
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), ← Finset.add_sum_erase Finset.univ (fun k => D.partLik k (lam k) β) (Finset.mem_univ k), Function.update_self] at h1
      have h2 : ∑ j ∈ Finset.univ.erase k, D.partLik j (Function.update lam k x j) β = ∑ j ∈ Finset.univ.erase k, D.partLik j (lam j) β :=
        Finset.sum_congr rfl fun j hj => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
      linarith
    · intro h
      refine ⟨fun k => (h k).1, fun lam' β' hf => Finset.sum_le_sum fun k _ => ?_⟩
      rw [hp k (lam' k) β' β]
      exact (h k).2 _ (hfin k _ β' β (hf k))
  refine ⟨?_, hiff⟩
  choose lam h1 h2 _ using fun k => (excess_rate_best hD k 0).2
  exact ⟨lam, 0, (hiff lam 0).2 fun k => ⟨h1 k, fun x hx => (h2 k x hx).1⟩⟩

section Rows

variable [DecidableEq (Fin p → ℝ)]

/-- What the units with the covariates `ζ` add in the interval `k`, with the excess hazard `x`. -/
noncomputable def rowLik (D : ExData ι κ p) (k : κ) (ζ : Fin p → ℝ) (x : ℝ) : ℝ :=
  oneLik ((D.events k).filter fun i => D.z i = ζ) D.n D.pop (fun _ => 1) (∑ i with D.z i = ζ, D.n i * D.time i k) x

/-- `σ_k^ζ > 0`: the slope of that at 0 is above 0, or infinite. -/
def RowUp (D : ExData ι κ p) (k : κ) (ζ : Fin p → ℝ) : Prop :=
  Lifts ((D.events k).filter fun i => D.z i = ζ) D.n D.pop (fun _ => 1) (∑ i with D.z i = ζ, D.n i * D.time i k)

/-- The covariates `ζ` are those of a unit that was watched in the interval `k`. -/
def Watched (D : ExData ι κ p) (k : κ) (ζ : Fin p → ℝ) : Prop := ∃ i, D.z i = ζ ∧ 0 < D.time i k

lemma rowUp_iff (k : κ) (ζ : Fin p → ℝ) : RowUp D k ζ ↔ (∃ i ∈ D.events k, D.z i = ζ ∧ D.pop i = 0) ∨ 0 < D.slopeAt k ζ := by
  unfold RowUp Lifts ExData.slopeAt
  simp only [mul_one, Finset.mem_filter, and_assoc]

/-- An interval's part is the sum over the distinct rows of the covariates. -/
lemma partLik_rows (k : κ) (lam : ℝ) (β : Fin p → ℝ) : D.partLik k lam β = ∑ ζ ∈ Finset.univ.image D.z, rowLik D k ζ (lam * exp (β ⬝ᵥ ζ)) := by
  have h1 : ∑ i ∈ D.events k, D.n i * log (D.pop i + lam * D.r β i) =
      ∑ ζ ∈ Finset.univ.image D.z, ∑ i ∈ D.events k with D.z i = ζ, D.n i * log (D.pop i + lam * D.r β i) :=
    (Finset.sum_fiberwise_of_maps_to (fun i _ => Finset.mem_image_of_mem _ (Finset.mem_univ i)) _).symm
  have h2 : ∑ i, D.n i * D.time i k * D.r β i = ∑ ζ ∈ Finset.univ.image D.z, ∑ i with D.z i = ζ, D.n i * D.time i k * D.r β i :=
    (Finset.sum_fiberwise_of_maps_to (fun i _ => Finset.mem_image_of_mem _ (Finset.mem_univ i)) _).symm
  rw [ExData.partLik, h1, h2, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun ζ _ => ?_
  unfold rowLik oneLik
  congr 1
  · refine Finset.sum_congr rfl fun i hi => ?_
    rw [ExData.r, (Finset.mem_filter.1 hi).2, mul_one]
  · rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [ExData.r, (Finset.mem_filter.1 hi).2]; ring

lemma time_pos (hD : D.Legal) {k : κ} {ζ : Fin p → ℝ} (hw : Watched D k ζ) : 0 < ∑ i with D.z i = ζ, D.n i * D.time i k := by
  obtain ⟨j, hj, h⟩ := hw
  exact Finset.sum_pos' (fun i _ => mul_nonneg (hD.n_pos i).le (hD.time_nonneg i k)) ⟨j, Finset.mem_filter.2 ⟨Finset.mem_univ j, hj⟩, mul_pos (hD.n_pos j) h⟩

/-- Where a row's slope is not above 0, its part does not rise with the excess hazard, and falls if some unit of it was watched. -/
lemma row_falls (hD : D.Legal) {k : κ} {ζ : Fin p → ℝ} (h : ¬ RowUp D k ζ) {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    rowLik D k ζ y ≤ rowLik D k ζ x ∧ (Watched D k ζ → x < y → rowLik D k ζ y < rowLik D k ζ x) := by
  have := one_falls (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun _ _ => one_pos) h hx hxy
  exact ⟨this.1, fun hw => this.2 (time_pos hD hw)⟩

/-- Each part has one best excess hazard: 0 exactly if the slope is not above 0. -/
lemma row_best (hD : D.Legal) {k : κ} {ζ : Fin p → ℝ} (hw : Watched D k ζ) : ∃ x, 0 ≤ x ∧ (x = 0 ↔ ¬ RowUp D k ζ) ∧
    ∀ y, (0 ≤ y ∧ ∀ i ∈ D.events k, D.z i = ζ → 0 < D.pop i + y) → rowLik D k ζ y ≤ rowLik D k ζ x ∧ (y ≠ x → rowLik D k ζ y < rowLik D k ζ x) := by
  obtain ⟨x, hx, h1, h2⟩ := one_rate (E := (D.events k).filter fun i => D.z i = ζ) (n := D.n) (q := D.pop) (a := fun _ => 1) (fun i _ => hD.n_pos i)
    (fun i _ => hD.pop_nonneg i) (fun _ _ => one_pos) (time_pos hD hw)
  exact ⟨x, hx.1, h2, fun y hy => h1 y ⟨hy.1, fun i hi => by rw [mul_one]; exact hy.2 i (Finset.mem_filter.1 hi).1 (Finset.mem_filter.1 hi).2⟩⟩

/-- The covariates give each group a rate of its own: the distinct rows, with a 1 before each, are independent. -/
def OwnRates (D : ExData ι κ p) : Prop := LinearIndepOn ℝ (fun ζ : Fin p → ℝ => ((1 : ℝ), ζ)) (range D.z)

omit [DecidableEq (Fin p → ℝ)] [Fintype ι] in
/-- Then any numbers for the groups are a constant and a mix of the covariates. -/
lemma OwnRates.names (h : OwnRates D) (w : (Fin p → ℝ) → ℝ) : ∃ (c : ℝ) (κ' : Fin p → ℝ), ∀ i, c + κ' ⬝ᵥ D.z i = w (D.z i) := by
  classical
  have h' : LinearIndepOn ℝ id ((fun ζ : Fin p → ℝ => ((1 : ℝ), ζ)) '' range D.z) := h.id_image
  let b := Module.Basis.extend h'
  let f : (ℝ × (Fin p → ℝ)) →ₗ[ℝ] ℝ := b.constr ℝ fun q => w q.1.2
  have hf : ∀ i, f (1, D.z i) = w (D.z i) := by
    intro i
    have hm : ((1 : ℝ), D.z i) ∈ h'.extend (subset_univ _) := h'.subset_extend _ ⟨D.z i, ⟨i, rfl⟩, rfl⟩
    have h1 : f (b ⟨_, hm⟩) = w (D.z i) := b.constr_basis ℝ _ _
    rwa [show b ⟨_, hm⟩ = ((1 : ℝ), D.z i) from Module.Basis.extend_apply_self h' _] at h1
  refine ⟨f (1, 0), fun j => f (0, Pi.single j 1), fun i => ?_⟩
  rw [← hf i]
  have e : ((1 : ℝ), D.z i) = (1, 0) + ∑ j, D.z i j • ((0 : ℝ), (Pi.single j (1 : ℝ) : Fin p → ℝ)) := by
    ext j
    · simp [Prod.fst_sum]
    · simp [Prod.snd_sum, Finset.sum_apply, Pi.single_apply]
  rw [e, map_add, map_sum]
  simp only [map_smul, smul_eq_mul, dotProduct]
  congr 1
  exact Finset.sum_congr rfl fun j _ => mul_comm _ _

/-- **Theorem E3** of additive_distributional.rst, groups. With one interval, and covariates that give each group a rate of its own, each group with a unit that was watched for a
time, there is a best answer exactly if the slope at a rate of 0 is above 0 in every group, or in none. -/
theorem excess_groups_iff [Unique κ] (hD : D.Legal) (hown : OwnRates D) (hw : ∀ i, Watched D default (D.z i)) :
    (∃ lam β, IsExBest D lam β) ↔ (∀ i, RowUp D default (D.z i)) ∨ ∀ i, ¬ RowUp D default (D.z i) := by
  classical
  set Z := Finset.univ.image D.z with hZ
  have hmem : ∀ {ζ}, ζ ∈ Z ↔ ∃ i, D.z i = ζ := by intro ζ; simp [hZ]
  have hlik : ∀ (lam : κ → ℝ) β, D.logLik lam β = ∑ ζ ∈ Z, rowLik D default ζ (lam default * exp (β ⬝ᵥ ζ)) := fun lam β => by
    rw [ExData.logLik, Fintype.sum_unique, partLik_rows]
  have hwZ : ∀ ζ ∈ Z, Watched D default ζ := fun ζ hζ => by obtain ⟨i, rfl⟩ := hmem.1 hζ; exact hw i
  -- the best number of each group
  have hbest : ∀ ζ, ∃ x, 0 ≤ x ∧ (ζ ∈ Z → (x = 0 ↔ ¬ RowUp D default ζ) ∧
      ∀ y, (0 ≤ y ∧ ∀ i ∈ D.events default, D.z i = ζ → 0 < D.pop i + y) → rowLik D default ζ y ≤ rowLik D default ζ x ∧ (y ≠ x → rowLik D default ζ y < rowLik D default ζ x)) := by
    intro ζ
    by_cases hζ : ζ ∈ Z
    · obtain ⟨x, h0, h1, h2⟩ := row_best hD (hwZ ζ hζ)
      exact ⟨x, h0, fun _ => ⟨h1, h2⟩⟩
    · exact ⟨0, le_rfl, fun h => absurd h hζ⟩
  choose x hx0 hx using hbest
  have hfin : ∀ {lam : κ → ℝ} {β}, D.Finite lam β → ∀ ζ ∈ Z, 0 ≤ lam default * exp (β ⬝ᵥ ζ) ∧ ∀ i ∈ D.events default, D.z i = ζ → 0 < D.pop i + lam default * exp (β ⬝ᵥ ζ) := by
    intro lam β hf ζ _
    exact ⟨mul_nonneg (hf default).1 (exp_pos _).le, fun i hi e => by have := (hf default).2 i hi; rwa [ExData.r, e] at this⟩
  have hle : ∀ {lam : κ → ℝ} {β}, D.Finite lam β → D.logLik lam β ≤ ∑ ζ ∈ Z, rowLik D default ζ (x ζ) := fun hf => by
    rw [hlik]; exact Finset.sum_le_sum fun ζ hζ => ((hx ζ hζ).2 _ (hfin hf ζ hζ)).1
  -- numbers above 0 for the groups are had
  have reach : ∀ η : (Fin p → ℝ) → ℝ, (∀ ζ, 0 < η ζ) → ∃ lam β, D.Finite lam β ∧ D.logLik lam β = ∑ ζ ∈ Z, rowLik D default ζ (η ζ) := by
    intro η hη
    obtain ⟨c, κ', h⟩ := hown.names fun ζ => log (η ζ)
    have e : ∀ i, exp c * exp (κ' ⬝ᵥ D.z i) = η (D.z i) := fun i => by rw [← exp_add, h i, exp_log (hη _)]
    refine ⟨fun _ => exp c, κ', fun k => ⟨(exp_pos c).le, fun i _ => add_pos_of_nonneg_of_pos (hD.pop_nonneg i) (mul_pos (exp_pos _) (r_pos _ _))⟩, ?_⟩
    rw [hlik]
    refine Finset.sum_congr rfl fun ζ hζ => ?_
    obtain ⟨i, rfl⟩ := hmem.1 hζ
    rw [e]
  constructor
  · rintro ⟨lam, β, hf, hb⟩
    by_contra hno
    push Not at hno
    obtain ⟨⟨i, hi⟩, j, hj⟩ := hno
    -- the upper limit is the sum of the groups' best
    have h1 : ∑ ζ ∈ Z, rowLik D default ζ (x ζ) ≤ D.logLik lam β := by
      have hc : ∀ ζ ∈ Z, Tendsto (fun t : ℝ => rowLik D default ζ (x ζ + t)) (𝓝[>] 0) (𝓝 (rowLik D default ζ (x ζ))) := by
        intro ζ hζ
        have hc : ContinuousAt (rowLik D default ζ) (x ζ) := by
          unfold rowLik oneLik
          refine ContinuousAt.sub (tendsto_finsetSum _ fun i hi => ?_) (continuousAt_id.mul continuousAt_const)
          refine (((continuous_const.add (continuous_id.mul continuous_const)).continuousAt).log ?_).const_mul _
          intro h0
          have h0 : D.pop i + x ζ * 1 = 0 := h0
          have hp := hD.pop_nonneg i
          have hx1 := hx0 ζ
          have : x ζ = 0 := by linarith
          have h2 := ((hx ζ hζ).1).1 this
          rw [rowUp_iff] at h2
          exact h2 (Or.inl ⟨i, (Finset.mem_filter.1 hi).1, (Finset.mem_filter.1 hi).2, by linarith⟩)
        have hadd : Tendsto (fun t : ℝ => x ζ + t) (𝓝[>] 0) (𝓝 (x ζ)) := by
          have := (tendsto_id (α := ℝ) (x := 𝓝 0)).const_add (x ζ)
          rw [add_zero] at this
          exact this.mono_left nhdsWithin_le_nhds
        exact hc.tendsto.comp hadd
      refine le_of_tendsto (tendsto_finsetSum _ hc) ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      obtain ⟨lam', β', hf', e⟩ := reach (fun ζ => x ζ + t) fun ζ => add_pos_of_nonneg_of_pos (hx0 ζ) ht
      rw [← e]; exact hb lam' β' hf'
    -- so each group has its best number
    have h2 : ∀ ζ ∈ Z, lam default * exp (β ⬝ᵥ ζ) = x ζ := by
      intro ζ hζ
      by_contra hne
      have := Finset.sum_lt_sum (fun ζ hζ => ((hx ζ hζ).2 _ (hfin hf ζ hζ)).1) ⟨ζ, hζ, ((hx ζ hζ).2 _ (hfin hf ζ hζ)).2 hne⟩
      rw [← hlik] at this
      linarith
    have hzi := hmem.2 ⟨i, rfl⟩
    have hzj := hmem.2 ⟨j, rfl⟩
    have e1 := h2 _ hzi
    have e2 := h2 _ hzj
    rw [((hx _ hzi).1).2 hi] at e1
    have hl : lam default = 0 := (mul_eq_zero.1 e1).resolve_right (exp_ne_zero _)
    rw [hl, zero_mul] at e2
    exact ((hx _ hzj).1).1 e2.symm hj
  · rintro (hup | hdown)
    · obtain ⟨lam, β, hf, e⟩ := reach (fun ζ => if ζ ∈ Z then x ζ else 1) fun ζ => by
        split_ifs with hζ
        · refine lt_of_le_of_ne (hx0 ζ) fun h0 => ?_
          obtain ⟨i, rfl⟩ := hmem.1 hζ
          exact ((hx _ hζ).1).1 h0.symm (hup i)
        · exact one_pos
      refine ⟨lam, β, hf, fun lam' β' hf' => (hle hf').trans (le_of_eq ?_)⟩
      rw [e]; exact Finset.sum_congr rfl fun ζ hζ => by rw [ite_eq_left hζ]
    · have hf : D.Finite (fun _ => 0) 0 := fun k => ⟨le_rfl, fun i hi => by
        rw [Unique.eq_default k] at hi
        have := hdown i
        rw [rowUp_iff] at this
        push Not at this
        rw [zero_mul, add_zero]
        exact lt_of_le_of_ne (hD.pop_nonneg i) (this.1 i hi rfl).symm⟩
      refine ⟨_, _, hf, fun lam' β' hf' => (hle hf').trans (le_of_eq ?_)⟩
      rw [hlik]
      refine Finset.sum_congr rfl fun ζ hζ => ?_
      obtain ⟨i, rfl⟩ := hmem.1 hζ
      rw [((hx _ hζ).1).2 (hdown i), zero_mul]

/-! ## Theorem E4 -/

/-- **Theorem E4** of additive_distributional.rst. Leave out the settled intervals. Suppose that numbers `dθ` for the intervals and `dβ` for the coefficients leave every distinct row whose slope
at 0 is above 0, and raise no other that was watched. Suppose too that in some interval `k0` every row watched has a slope above 0, or moves down, or has the slope 0, with one of each of the
first two kinds. Then there is no best answer. -/
theorem excess_separated [Fintype κ] (hD : D.Legal) {dθ : κ → ℝ} {dβ : Fin p → ℝ}
    (hup : ∀ k, ¬ D.Settled k → ∀ ζ, Watched D k ζ → RowUp D k ζ → dθ k + dβ ⬝ᵥ ζ = 0)
    (hdown : ∀ k, ¬ D.Settled k → ∀ ζ, Watched D k ζ → ¬ RowUp D k ζ → dθ k + dβ ⬝ᵥ ζ ≤ 0)
    {k0 : κ} (hk0 : ¬ D.Settled k0) (hall : ∀ ζ, Watched D k0 ζ → RowUp D k0 ζ ∨ dθ k0 + dβ ⬝ᵥ ζ < 0 ∨ D.slopeAt k0 ζ = 0)
    (h1 : ∃ ζ, Watched D k0 ζ ∧ RowUp D k0 ζ) (h2 : ∃ ζ, Watched D k0 ζ ∧ dθ k0 + dβ ⬝ᵥ ζ < 0) : ¬ ∃ lam β, IsExBest D lam β := by
  classical
  rintro ⟨lam, β, hf, hb⟩
  set Z := Finset.univ.image D.z with hZ
  have hmem : ∀ {ζ}, ζ ∈ Z ↔ ∃ i, D.z i = ζ := by intro ζ; simp [hZ]
  have hnow : ∀ {k ζ}, ¬ Watched D k ζ → ∀ x, rowLik D k ζ x = 0 := by
    intro k ζ hw x
    have ht : ∀ i, D.z i = ζ → D.time i k = 0 := fun i hi => le_antisymm (not_lt.1 fun h => hw ⟨i, hi, h⟩) (hD.time_nonneg i k)
    have e1 : ∑ i with D.z i = ζ, D.n i * D.time i k = 0 := Finset.sum_eq_zero fun i hi => by rw [ht i (Finset.mem_filter.1 hi).2, mul_zero]
    have e2 : (D.events k).filter (fun i => D.z i = ζ) = ∅ := Finset.filter_eq_empty_iff.2 fun i hi e =>
      (hD.own i k (mem_events.1 hi)).ne' (ht i e)
    simp [rowLik, oneLik, e1, e2]
  -- in the settled intervals the rate is 0
  have hset : ∀ k, D.Settled k → lam k = 0 := by
    intro k hk
    by_contra hne
    have h3 := hb (Function.update lam k 0) β fun j => by
      by_cases hj : j = k
      · subst hj; rw [Function.update_self]; exact (excess_settled hD hk β).1
      · rw [Function.update_of_ne hj]; exact hf j
    have h4 := ((excess_settled hD hk β).2 _ (hf k)).2 hne
    unfold ExData.logLik at h3
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), ← Finset.add_sum_erase Finset.univ (fun k => D.partLik k (lam k) β) (Finset.mem_univ k), Function.update_self] at h3
    have h5 : ∑ j ∈ Finset.univ.erase k, D.partLik j (Function.update lam k 0 j) β = ∑ j ∈ Finset.univ.erase k, D.partLik j (lam j) β :=
      Finset.sum_congr rfl fun j hj => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
    linarith
  -- the path
  let lam' : ℝ → κ → ℝ := fun t k => lam k * exp (t * dθ k)
  let β' : ℝ → Fin p → ℝ := fun t => β + t • dβ
  have hη : ∀ t k ζ, lam' t k * exp (β' t ⬝ᵥ ζ) = lam k * exp (β ⬝ᵥ ζ) * exp (t * (dθ k + dβ ⬝ᵥ ζ)) := by
    intro t k ζ
    simp only [lam', β', add_dotProduct, smul_dotProduct, smul_eq_mul, exp_add, mul_add]; ring
  have hη0 : ∀ k ζ, 0 ≤ lam k * exp (β ⬝ᵥ ζ) := fun k ζ => mul_nonneg (hf k).1 (exp_pos _).le
  have hf' : ∀ t, D.Finite (lam' t) (β' t) := by
    intro t k
    refine ⟨mul_nonneg (hf k).1 (exp_pos _).le, fun i hi => ?_⟩
    rcases (hf k).1.eq_or_lt with h0 | h0
    · have := (hf k).2 i hi
      rw [← h0, zero_mul, add_zero] at this
      simp only [lam', ← h0, zero_mul, add_zero]; exact this
    · exact add_pos_of_nonneg_of_pos (hD.pop_nonneg i) (mul_pos (mul_pos h0 (exp_pos _)) (r_pos _ _))
  have hrow : ∀ t, 0 ≤ t → ∀ k, ¬ D.Settled k → ∀ ζ, rowLik D k ζ (lam k * exp (β ⬝ᵥ ζ)) ≤ rowLik D k ζ (lam' t k * exp (β' t ⬝ᵥ ζ)) := by
    intro t ht k hk ζ
    rw [hη]
    by_cases hw : Watched D k ζ
    · by_cases hu : RowUp D k ζ
      · rw [hup k hk ζ hw hu, mul_zero, exp_zero, mul_one]
      · have h3 := mul_nonpos_of_nonneg_of_nonpos ht (hdown k hk ζ hw hu)
        exact (row_falls hD hu (mul_nonneg (hη0 k ζ) (exp_pos _).le) (mul_le_of_le_one_right (hη0 k ζ) (exp_le_one_iff.2 h3))).1
    · rw [hnow hw, hnow hw]
  have hpart : ∀ t, 0 ≤ t → ∀ k, D.partLik k (lam k) β ≤ D.partLik k (lam' t k) (β' t) := by
    intro t ht k
    by_cases hk : D.Settled k
    · simp only [lam', hset k hk, zero_mul]
      simp [ExData.partLik]
    · rw [partLik_rows, partLik_rows]; exact Finset.sum_le_sum fun ζ _ => hrow t ht k hk ζ
  rcases (hf k0).1.eq_or_lt with h0 | h0
  · -- a rate of 0 there: far enough along a small rate is better
    have hpop : ∀ i ∈ D.events k0, 0 < D.pop i := fun i hi => by have := (hf k0).2 i hi; rwa [← h0, zero_mul, add_zero] at this
    have hslope : ∀ ζ, RowUp D k0 ζ → 0 < D.slopeAt k0 ζ := fun ζ hu => by
      rcases (rowUp_iff k0 ζ).1 hu with ⟨i, hi, -, h⟩ | h
      · exact absurd h (hpop i hi).ne'
      · exact h
    have hlim : Tendsto (fun t : ℝ => ∑ ζ ∈ Z, exp (β ⬝ᵥ ζ) * exp (t * (dθ k0 + dβ ⬝ᵥ ζ)) * D.slopeAt k0 ζ) atTop
        (𝓝 (∑ ζ ∈ Z, if RowUp D k0 ζ then exp (β ⬝ᵥ ζ) * D.slopeAt k0 ζ else 0)) := by
      refine tendsto_finsetSum _ fun ζ _ => ?_
      by_cases hw : Watched D k0 ζ
      · by_cases hu : RowUp D k0 ζ
        · simp only [ite_eq_left hu, hup k0 hk0 ζ hw hu, mul_zero, exp_zero, mul_one]; exact tendsto_const_nhds
        · simp only [ite_eq_right hu]
          rcases hall ζ hw with h | h | h
          · exact absurd h hu
          · have h3 : Tendsto (fun t : ℝ => exp (t * (dθ k0 + dβ ⬝ᵥ ζ))) atTop (𝓝 0) := tendsto_exp_atBot.comp (tendsto_id.atTop_mul_const_of_neg h)
            have := (h3.const_mul (exp (β ⬝ᵥ ζ))).mul_const (D.slopeAt k0 ζ)
            rwa [mul_zero, zero_mul] at this
          · simp only [h, mul_zero]; exact tendsto_const_nhds
      · have hs0 : D.slopeAt k0 ζ = 0 := by
          have ht : ∀ i, D.z i = ζ → D.time i k0 = 0 := fun i hi => le_antisymm (not_lt.1 fun h => hw ⟨i, hi, h⟩) (hD.time_nonneg i k0)
          unfold ExData.slopeAt
          rw [Finset.sum_eq_zero fun i hi => ?_, Finset.sum_eq_zero fun i hi => ?_, sub_zero]
          · rw [ht i (Finset.mem_filter.1 hi).2, mul_zero]
          · exact absurd (ht i (Finset.mem_filter.1 hi).2) (hD.own i k0 (mem_events.1 (Finset.mem_filter.1 hi).1)).ne'
        simp only [hs0, mul_zero, ite_self]; exact tendsto_const_nhds
    have hpos : 0 < ∑ ζ ∈ Z, if RowUp D k0 ζ then exp (β ⬝ᵥ ζ) * D.slopeAt k0 ζ else 0 := by
      obtain ⟨ζ, hw, hu⟩ := h1
      refine Finset.sum_pos' (fun ζ _ => ?_) ⟨ζ, hmem.2 (by obtain ⟨i, hi, -⟩ := hw; exact ⟨i, hi⟩), ?_⟩
      · split_ifs with h
        exacts [mul_nonneg (exp_pos _).le (hslope ζ h).le, le_rfl]
      · rw [ite_eq_left hu]; exact mul_pos (exp_pos _) (hslope ζ hu)
    obtain ⟨t, ht, ht0⟩ := ((hlim.eventually_const_lt hpos).and (eventually_ge_atTop 0)).exists
    have hUp : D.Up k0 (β' t) := by
      refine Or.inr ?_
      rw [slope_rows]
      have e : ∑ ζ ∈ Z, exp (β ⬝ᵥ ζ) * exp (t * (dθ k0 + dβ ⬝ᵥ ζ)) * D.slopeAt k0 ζ = exp (t * dθ k0) * ∑ ζ ∈ Z, exp (β' t ⬝ᵥ ζ) * D.slopeAt k0 ζ := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ζ _ => ?_
        simp only [β', add_dotProduct, smul_dotProduct, smul_eq_mul, exp_add, mul_add]; ring
      rw [e] at ht
      exact (mul_pos_iff_of_pos_left (exp_pos _)).1 ht
    obtain ⟨x, hx, hxb, hx0⟩ := (excess_rate_best hD k0 (β' t)).2
    have hne : x ≠ 0 := fun h => (hx0.1 h) hUp
    have hzero : D.PartFinite k0 0 (β' t) := ⟨le_rfl, fun i hi => by rw [zero_mul, add_zero]; exact hpop i hi⟩
    have h3 := (hxb 0 hzero).2 hne.symm
    have h4 := hb (Function.update (lam' t) k0 x) (β' t) fun j => by
      by_cases hj : j = k0
      · subst hj; rwa [Function.update_self]
      · rw [Function.update_of_ne hj]; exact hf' t j
    refine absurd h4 (not_le.2 ?_)
    refine Finset.sum_lt_sum (fun k _ => ?_) ⟨k0, Finset.mem_univ k0, ?_⟩
    · by_cases hj : k = k0
      · subst hj
        rw [Function.update_self]
        refine (hpart t ht0 k).trans ?_
        simp only [lam', ← h0, zero_mul]; exact h3.le
      · rw [Function.update_of_ne hj]; exact hpart t ht0 k
    · rw [Function.update_self]
      refine lt_of_le_of_lt (hpart t ht0 k0) ?_
      simp only [lam', ← h0, zero_mul]; exact h3
  · -- a rate above 0 there: the row that moves down gains
    obtain ⟨ζ, hw, hlt⟩ := h2
    have hu : ¬ RowUp D k0 ζ := fun hu => hlt.ne (hup k0 hk0 ζ hw hu)
    refine absurd (hb (lam' 1) (β' 1) (hf' 1)) (not_le.2 ?_)
    refine Finset.sum_lt_sum (fun k _ => hpart 1 zero_le_one k) ⟨k0, Finset.mem_univ k0, ?_⟩
    rw [partLik_rows, partLik_rows]
    refine Finset.sum_lt_sum (fun ζ _ => hrow 1 zero_le_one k0 hk0 ζ) ⟨ζ, hmem.2 (by obtain ⟨i, hi, -⟩ := hw; exact ⟨i, hi⟩), ?_⟩
    rw [hη, one_mul]
    have h3 : 0 < lam k0 * exp (β ⬝ᵥ ζ) := mul_pos h0 (exp_pos _)
    have h4 : exp (dθ k0 + dβ ⬝ᵥ ζ) < 1 := exp_lt_one_iff.2 hlt
    exact (row_falls hD hu (mul_pos h3 (exp_pos _)).le (mul_le_of_le_one_right h3.le h4.le)).2 hw (mul_lt_of_lt_one_right h3 h4)

end Rows

end Surpyval.ExcessNoBest

#print axioms Surpyval.ExcessNoBest.excess_no_covariates
#print axioms Surpyval.ExcessNoBest.excess_groups_iff
#print axioms Surpyval.ExcessNoBest.excess_separated
