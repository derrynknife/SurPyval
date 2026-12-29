import SurpyvalProofs.LateShareNatural

/-!
# A limited share with all running units at one age: the plain fit decides, for the families that are exponential in some parameters

Theorem 8 (d) of `docs/proofs/weibull_direct_late.rst`, in the setting of `LateShareNatural.lean`: the Normal, LogNormal, Gamma, Beta, InverseGaussian, Exponential and Rayleigh in the parameters of the table in `limited_share.rst`. `m` units are running, all at `T`; there are `r = failed d` failures; `F = exp (logF T θ)` is
the chance to have failed by `T`. `θ₁` is a best answer with the share 1 (`φ = 0`).

* `plain_is_best_iff`: with the share 1 it is the best answer of all exactly if `F ≤ r / (r + m)`, and then it is the only one.
* `share_and_failures_alone`: any best answer with a share below 1 has `p F = r / (r + m)`, and its `θ` is the best one for the failures alone.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LateShareNatural

variable {E : Type*} [AddCommGroup E] [Module ℝ E] {κ : Measure ℝ} {e : E →ₗ[ℝ] (ℝ → ℝ)} {fails : List (ℝ × ℝ)} {T m : ℝ} {Θ : Set E}

/-- The log-likelihood of the failures alone, given that they failed by `T`. -/
noncomputable def failuresAlone (κ : Measure ℝ) (e : E →ₗ[ℝ] (ℝ → ℝ)) (fails : List (ℝ × ℝ)) (T : ℝ) (θ : E) : ℝ :=
  (fails.map fun x => x.2 * (e θ x.1 - logSum κ e θ - logF κ e T θ)).sum

variable (S : Setting κ e ⟨fails, [(T, m)]⟩ Θ)

include S

lemma failed_pos : 0 < failed ⟨fails, [(T, m)]⟩ ∧ 0 < m := by
  refine ⟨?_, S.rpos (T, m) (List.mem_singleton.mpr rfl)⟩
  obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ S.somef
  have : x.2 ≤ failed ⟨fails, [(T, m)]⟩ := List.single_le_sum (fun y hy => by
    obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hy; exact (S.fpos z hz).le) _ (List.mem_map_of_mem hx)
  exact (S.fpos x hx).trans_le this

/-- The expected number is at most the number of failures exactly if `p F ≤ r / (r + m)`. -/
lemma expected_iff {θ : E} (hθ : θ ∈ Θ) {φ : ℝ} (hφ : φ ≤ 0) : (expected κ e ⟨fails, [(T, m)]⟩ θ φ ≤ failed ⟨fails, [(T, m)]⟩ ↔
    exp φ * exp (logF κ e T θ) ≤ failed ⟨fails, [(T, m)]⟩ / (failed ⟨fails, [(T, m)]⟩ + m)) ∧ (expected κ e ⟨fails, [(T, m)]⟩ θ φ = failed ⟨fails, [(T, m)]⟩ ↔
    exp φ * exp (logF κ e T θ) = failed ⟨fails, [(T, m)]⟩ / (failed ⟨fails, [(T, m)]⟩ + m)) := by
  obtain ⟨r0, m0⟩ := failed_pos S
  have hu := (weight_pos S (List.mem_singleton.mpr rfl : (T, m) ∈ [(T, m)]) hθ hφ).1
  set r := failed ⟨fails, [(T, m)]⟩
  have p : 0 < 1 - exp (φ + logF κ e T θ) := by have := exp_lt_one_iff.mpr hu; linarith
  have e1 : expected κ e ⟨fails, [(T, m)]⟩ θ φ = m * exp (φ + logF κ e T θ) / (1 - exp (φ + logF κ e T θ)) := by unfold expected weightOf; simp [mul_div_assoc]
  have hN : 0 < r + m := by linarith
  rw [e1, ← exp_add, div_le_iff₀ p, le_div_iff₀ hN, div_eq_iff p.ne', eq_div_iff hN.ne']
  exact ⟨⟨fun h => by linarith, fun h => by linarith⟩, ⟨fun h => by linarith, fun h => by linarith⟩⟩

/-- **Theorem 8 (d), the plain fit.** -/
theorem plain_is_best_iff {θ₁ : E} (h1 : θ₁ ∈ Θ) (plain : ∀ θ ∈ Θ, lik κ e ⟨fails, [(T, m)]⟩ θ 0 ≤ lik κ e ⟨fails, [(T, m)]⟩ θ₁ 0) :
    ((∀ θ ∈ Θ, ∀ φ ≤ 0, lik κ e ⟨fails, [(T, m)]⟩ θ φ ≤ lik κ e ⟨fails, [(T, m)]⟩ θ₁ 0) ↔ exp (logF κ e T θ₁) ≤ failed ⟨fails, [(T, m)]⟩ / (failed ⟨fails, [(T, m)]⟩ + m)) ∧
    (exp (logF κ e T θ₁) ≤ failed ⟨fails, [(T, m)]⟩ / (failed ⟨fails, [(T, m)]⟩ + m) → ∀ θ ∈ Θ, ∀ φ ≤ 0, ¬(θ = θ₁ ∧ φ = 0) → lik κ e ⟨fails, [(T, m)]⟩ θ φ < lik κ e ⟨fails, [(T, m)]⟩ θ₁ 0) := by
  have ex := (expected_iff S h1 le_rfl).1
  rw [exp_zero, one_mul] at ex
  have only : exp (logF κ e T θ₁) ≤ failed ⟨fails, [(T, m)]⟩ / (failed ⟨fails, [(T, m)]⟩ + m) → ∀ θ ∈ Θ, ∀ φ ≤ 0, ¬(θ = θ₁ ∧ φ = 0) → lik κ e ⟨fails, [(T, m)]⟩ θ φ < lik κ e ⟨fails, [(T, m)]⟩ θ₁ 0 := fun h θ hθ φ hφ hne => by
    refine only_highest S ⟨h1, le_rfl, fun θ' hθ' ε hε => ?_, ex.mpr h, fun h => absurd h (lt_irrefl _)⟩ hθ hφ hne
    filter_upwards [Ioc_mem_nhdsGT (show (0:ℝ) < 1 by norm_num)] with t ht
    have mm : θ₁ + t • (θ' - θ₁) = (1 - t) • θ₁ + t • θ' := by module
    have := plain (θ₁ + t • (θ' - θ₁)) (by rw [mm]; exact S.conv h1 hθ' (sub_nonneg.mpr ht.2) ht.1.le (by ring))
    have := mul_pos hε ht.1
    linarith
  refine ⟨⟨fun best => ?_, fun h θ hθ φ hφ => ?_⟩, only⟩
  · -- the slope in the share is not below 0
    rw [← ex]
    by_contra hcon
    have neg : failed ⟨fails, [(T, m)]⟩ - expected κ e ⟨fails, [(T, m)]⟩ θ₁ 0 < 0 := by linarith [not_le.mp hcon]
    have s := (hasDerivAt_iff_tendsto_slope.mp (slope_phi S h1 le_rfl)).eventually (gt_mem_nhds neg)
    have s' : ∀ᶠ y in 𝓝[<] (0:ℝ), slope (lik κ e ⟨fails, [(T, m)]⟩ θ₁) 0 y < 0 := s.filter_mono (nhdsWithin_mono 0 fun y hy => ne_of_lt hy)
    obtain ⟨y, h1', h3⟩ := (s'.and self_mem_nhdsWithin).exists
    have h3 : y < 0 := h3
    have h2 := best θ₁ h1 y h3.le
    rw [slope_def_field, div_neg_iff] at h1'
    rcases h1' with h | h <;> linarith [h.1, h.2]
  · by_cases hh : θ = θ₁ ∧ φ = 0
    · rw [hh.1, hh.2]
    · exact (only h θ hθ φ hφ hh).le

/-- **Theorem 8 (d), a share below 1.** At a peak with a share below 1 the number of failures expected by `T` is their number, `p F = r / (r + m)`, and the parameters are the best ones for the failures alone. -/
theorem share_and_failures_alone {θ : E} {φ : ℝ} (F : Flat κ e ⟨fails, [(T, m)]⟩ Θ θ φ) (hφ : φ < 0) :
    exp φ * exp (logF κ e T θ) = failed ⟨fails, [(T, m)]⟩ / (failed ⟨fails, [(T, m)]⟩ + m) ∧ ∀ θ' ∈ Θ, failuresAlone κ e fails T θ' ≤ failuresAlone κ e fails T θ := by
  have hE := F.share' hφ
  refine ⟨(expected_iff S F.mem F.le).2.mp hE, fun θ' hθ' => ?_⟩
  have key : ∀ θ', upperU κ e ⟨fails, [(T, m)]⟩ θ φ θ' = failuresAlone κ e fails T θ' := fun θ' => by
    have h1 : m * weightOf (φ + logF κ e T θ) = (fails.map Prod.snd).sum := by
      have : expected κ e ⟨fails, [(T, m)]⟩ θ φ = m * weightOf (φ + logF κ e T θ) := by unfold expected; simp
      rw [← this, hE]; rfl
    have h2 : ∀ l : List (ℝ × ℝ), (l.map fun x => x.2 * (e θ' x.1 - logSum κ e θ')).sum - (l.map Prod.snd).sum * logF κ e T θ' = (l.map fun x => x.2 * (e θ' x.1 - logSum κ e θ' - logF κ e T θ')).sum := fun l => by
      induction l with
      | nil => simp
      | cons x l ih => simp only [List.map_cons, List.sum_cons, ← ih]; ring
    unfold upperU failuresAlone
    rw [← h2, ← h1]; simp
  rw [← key, ← key]; exact upperU_le S F hθ'

/-- And there is no other such answer: only one `θ` can be the best for the failures alone. -/
theorem failures_alone_one {θ θ' : E} (hθ : θ ∈ Θ) (hθ' : θ' ∈ Θ) (h : ∀ η ∈ Θ, failuresAlone κ e fails T η ≤ failuresAlone κ e fails T θ) (h' : ∀ η ∈ Θ, failuresAlone κ e fails T η ≤ failuresAlone κ e fails T θ') : θ = θ' := by
  by_contra hne
  obtain ⟨r0, -⟩ := failed_pos S
  have hc := logSum_strictConvex S.conv (S.upto (T, m) (List.mem_singleton.mpr rfl))
  have eq : ∀ η, failuresAlone κ e fails T η = (fails.map fun x => x.2 * e η x.1).sum - (fails.map Prod.snd).sum * logSum (κ.restrict (Set.Iic T)) e η := fun η => by
    unfold failuresAlone logF
    have : ∀ l : List (ℝ × ℝ), (l.map fun x => x.2 * (e η x.1 - logSum κ e η - (logSum (κ.restrict (Set.Iic T)) e η - logSum κ e η))).sum = (l.map fun x => x.2 * e η x.1).sum - (l.map Prod.snd).sum * logSum (κ.restrict (Set.Iic T)) e η := fun l => by
      induction l with
      | nil => simp
      | cons x l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
    exact this fails
  have hl : ∀ l : List (ℝ × ℝ), (l.map fun z => z.2 * e ((1 / 2 : ℝ) • θ + (1 / 2 : ℝ) • θ') z.1).sum = 1 / 2 * (l.map fun z => z.2 * e θ z.1).sum + 1 / 2 * (l.map fun z => z.2 * e θ' z.1).sum := fun l => by
    induction l with
    | nil => simp
    | cons z l ih => rw [List.map_cons, List.sum_cons, ih, map_add, map_smul, map_smul]; simp only [List.map_cons, List.sum_cons, Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
  have hm := S.conv hθ hθ' (show (0:ℝ) ≤ 1 / 2 by norm_num) (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
  have c := hc.2 hθ hθ' hne (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num) (by norm_num)
  simp only [smul_eq_mul] at c
  have k1 := h _ hm
  have k2 := h' _ hm
  rw [eq, eq, hl] at k1 k2
  have := mul_lt_mul_of_pos_left c (show 0 < (fails.map Prod.snd).sum from r0)
  linarith

end Surpyval.LateShareNatural

#print axioms Surpyval.LateShareNatural.plain_is_best_iff
#print axioms Surpyval.LateShareNatural.share_and_failures_alone
#print axioms Surpyval.LateShareNatural.failures_alone_one
