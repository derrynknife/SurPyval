import SurpyvalProofs.MultistateLaws

/-!
# Causes with a law each, and windows: no best answer, by the law of one cause

Theorem 20, parts 1 and 2, and Theorem 26 of `docs/proofs/multistate.rst`, for any families of laws. What the proofs ask of the family of the
cause `k` that runs off is that it has laws that gather at an age: `Peaks` (its density there grows without end) and `Gathers`.
`MultistateLawsFamilies.lean` shows it of the families of a location and a slope.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

variable {K : Type*} [Fintype K] [DecidableEq K] {st : K → EReal} {F : K → ℝ → ℝ}

/-- The family `G` has laws that gather at the age `τ`, with a density there that grows without end. -/
def Peaks (s : EReal) (G : Set (ℝ → ℝ)) (τ : ℝ) : Prop :=
  ∃ (g : ℕ → ℝ → ℝ) (c : ℝ), 0 < c ∧ (∀ i, g i ∈ G ∧ Life s (g i) ∧ c ≤ surv (g i) τ ∧ surv (g i) τ ≤ 1 - c) ∧
    Tendsto (fun i => g i τ) atTop atTop ∧ (∀ t : EReal, t < τ → Tendsto (fun i => surv (g i) t) atTop (𝓝 1)) ∧
    ∀ t : EReal, (τ : EReal) < t → Tendsto (fun i => surv (g i) t) atTop (𝓝 0)

/-- The family `G` has laws that gather between any two ages of its support. -/
def Gathers (s : EReal) (G : Set (ℝ → ℝ)) : Prop :=
  ∀ t u : ℝ, s < (t : EReal) → t < u → ∀ ε > 0, ∃ g ∈ G, Life s g ∧ 1 - ε ≤ surv g t ∧ surv g u ≤ ε

/-- The laws of all causes that are allowed: each cause has one of its own family, and that of `k` can be changed to any of `G`. -/
structure Allows (J : Set (K → ℝ → ℝ)) (st : K → EReal) (k : K) (G : Set (ℝ → ℝ)) : Prop where
  life : ∀ f ∈ J, ∀ j, Life (st j) (f j)
  change : ∀ f ∈ J, ∀ g ∈ G, Function.update f k g ∈ J

lemma others_update (F : K → ℝ → ℝ) (k : K) (g : ℝ → ℝ) (l : EReal) : others (Function.update F k g) k l = others F k l :=
  Finset.prod_congr rfl fun j hj => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]

lemma free_update (F : K → ℝ → ℝ) (k : K) (g : ℝ → ℝ) (l : EReal) : free (Function.update F k g) l = surv g l * others F k l := by
  rw [free_eq _ k, others_update, Function.update_self]

lemma life_update (h : ∀ k, Life (st k) (F k)) {k : K} {g : ℝ → ℝ} (hg : Life (st k) g) (j : K) :
    Life (st j) (Function.update F k g j) := by
  by_cases hj : j = k
  · subst hj; simpa using hg
  · simpa [Function.update_of_ne hj] using h j

/-- The chance to be free of all causes but the two, `k` and `j`. -/
noncomputable def rest (f : K → ℝ → ℝ) (k j : K) (l : EReal) : ℝ := ∏ i ∈ (Finset.univ.erase j).erase k, surv (f i) l

lemma others_eq (F : K → ℝ → ℝ) {k j : K} (h : j ≠ k) (l : EReal) : others F j l = surv (F k) l * rest F k j l :=
  (Finset.mul_prod_erase _ _ (Finset.mem_erase.mpr ⟨h.symm, Finset.mem_univ k⟩)).symm

lemma others_update_ne (F : K → ℝ → ℝ) {k j : K} (h : j ≠ k) (g : ℝ → ℝ) (l : EReal) :
    others (Function.update F k g) j l = surv g l * rest F k j l := by
  rw [others_eq _ h, Function.update_self]
  congr 1
  exact Finset.prod_congr rfl fun i hi => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hi)]

section
variable (h : ∀ k, Life (st k) (F k))
include h

lemma rest_nonneg (k j : K) (l : EReal) : 0 ≤ rest F k j l := Finset.prod_nonneg fun i _ => (h i).surv_nonneg l

lemma rest_continuous (k j : K) : Continuous fun y : ℝ => rest F k j y := continuous_finsetProd _ fun i _ => (h i).surv_continuous

/-- The chance of a failure from `j` in a window if there were no `k`. -/
lemma without_integrable {k j : K} (hj : j ≠ k) : Integrable fun y : ℝ => F j y * rest F k j y := by
  refine ((h j).int.mul_bdd (c := 1) (rest_continuous h k j).aestronglyMeasurable (ae_of_all _ fun y => ?_))
  rw [Real.norm_eq_abs, abs_of_nonneg (rest_nonneg h k j _)]
  exact Finset.prod_le_one₀ (fun i _ => (h i).surv_nonneg _) fun i _ => (h i).surv_le_one _

/-- Another cause's window that ends by `t` has, with the law `g` for `k`, at least the share `surv g t` of its chance without `k`. -/
lemma within_update_ge {k j : K} (hj : j ≠ k) {g : ℝ → ℝ} (hg : Life (st k) g) {l r t : EReal} (hr : r ≤ t) :
    surv g t * (∫ y in win l r, F j y * rest F k j y) ≤ chance (Function.update F k g) (.within l r j) := by
  rw [← integral_const_mul]
  refine setIntegral_mono_on ((without_integrable h hj).const_mul _).integrableOn
    (first_integrable (life_update h hg) j).integrableOn (measurable_win l r) fun y hy => ?_
  rw [others_update_ne F hj, Function.update_of_ne hj]
  have := mul_le_mul_of_nonneg_right (hg.surv_anti (hy.2.trans hr)) (mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y))
  linarith

/-- And at most that chance. -/
lemma within_le_without {k j : K} (hj : j ≠ k) (l r : EReal) :
    chance F (.within l r j) ≤ ∫ y in win l r, F j y * rest F k j y := by
  refine setIntegral_mono_on (first_integrable h j).integrableOn (without_integrable h hj).integrableOn (measurable_win l r) fun y _ => ?_
  rw [others_eq F hj]
  have := mul_le_mul_of_nonneg_right ((h k).surv_le_one y) (mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y))
  linarith

omit h in
/-- Dividing by the chance to be free at the entry: with the law `g` for `k` it helps no less than without `k`. -/
lemma value_update_ge (h : ∀ k, Life (st k) (F k)) {k : K} {g : ℝ → ℝ} (hg : Life (st k) g) {row : Row K} (he : row.entry < ⊤) {v : ℝ} (hv : 0 ≤ v)
    (hc : v ≤ chance (Function.update F k g) row.seen) : v / others F k row.entry ≤ value (Function.update F k g) row := by
  unfold value
  rw [free_update]
  have h1 := others_pos h k he
  have h2 := hg.surv_pos he
  refine div_le_div₀ (hv.trans hc) hc (mul_pos h2 h1) ?_
  exact mul_le_of_le_one_left h1.le (hg.surv_le_one _)

end

/-! ## Theorem 20, part 1 -/

/-- What part 1 of Theorem 20 asks of a row: that it allows the cause `k` to fail at the age `τ`, and if it is of another cause's window, that the
window opens before. -/
def AllowsAge (k : K) (τ : ℝ) (row : Row K) : Prop :=
  row.entry ≤ τ ∧ match row.seen with
    | .at y j => (j = k ∧ y = τ) ∨ (j ≠ k ∧ y ≤ τ)
    | .running y => y ≤ τ
    | .within l r j => l < r ∧ ((j = k ∧ l ≤ τ ∧ (τ : EReal) ≤ r) ∨ (j ≠ k ∧ l < τ))
    | .unknown l r => l < r ∧ l ≤ τ ∧ (τ : EReal) ≤ r

/-- **Theorem 20, part 1** of multistate.rst, for any families: the failures from `k` at a known age, one at least, are all at the age `τ`, inside the
support of every cause; every row alone allows `τ`; and no window of another cause opens at `τ` or later. Units may have entered late, at `τ` or
before. Whatever the laws of the others, the likelihood has no upper limit in the law of `k`, and so there is no best answer. -/
theorem laws_none_one_age {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) {J : Set (K → ℝ → ℝ)} {k : K} {G : Set (ℝ → ℝ)}
    (hJ : Allows J st k G) {τ : ℝ} (hG : Peaks (st k) G τ) (hst : ∀ j, st j < τ) (hrow : ∀ i, AllowsAge k τ (rows i))
    (hex : ∃ i, (rows i).seen = .at τ k) :
    (∀ f ∈ J, 0 < lik rows f → ∀ B, ∃ g ∈ J, B < lik rows g) ∧ ¬∃ f, Best rows J f := by
  have main : ∀ f ∈ J, 0 < lik rows f → ∀ B, ∃ g ∈ J, B < lik rows g := by
    intro F hF hpos B
    have h := hJ.life F hF
    obtain ⟨g, c, hc, hg, hinf, hlo, hhi⟩ := hG
    have hv : ∀ i, 0 < value F (rows i) := value_pos hn (fun i => div_nonneg (chance_nonneg h fun l r e => by
      have := (hrow i).2; rw [e] at this; exact this.1.le) (free_nonneg h _)) hpos
    have hchance : ∀ i, 0 < chance F (rows i).seen := fun i => by
      have := hv i
      unfold value at this
      by_contra hcon
      exact absurd this (not_lt.mpr (div_nonpos_of_nonpos_of_nonneg (not_lt.mp hcon) (free_nonneg h _)))
    have hent : ∀ i, (rows i).entry < ⊤ := fun i => lt_of_le_of_lt (hrow i).1 (EReal.coe_lt_top τ)
    have hc1 : c < 1 := by linarith [(hg 0).2.2.1, (hg 0).2.2.2]
    -- every row keeps something
    have keep : ∀ i, ∃ b > 0, ∀ᶠ a in atTop, b ≤ value (Function.update F k (g a)) (rows i) := by
      intro i
      suffices H : ∃ b > 0, ∀ᶠ a in atTop, b ≤ chance (Function.update F k (g a)) (rows i).seen by
        obtain ⟨b, hb, H⟩ := H
        refine ⟨b / others F k (rows i).entry, div_pos hb (others_pos h k (hent i)), ?_⟩
        filter_upwards [H] with a ha
        exact value_update_ge h (hg a).2.1 (hent i) hb.le ha
      have hτ : 0 < others F k τ := others_pos h k (EReal.coe_lt_top τ)
      -- a window of `k` that holds `τ`
      have own : ∀ l r : EReal, l < r → l ≤ τ → (τ : EReal) ≤ r →
          ∃ b > 0, ∀ᶠ a in atTop, b ≤ chance (Function.update F k (g a)) (.within l r k) := by
        intro l r hlr hl hr
        rcases lt_or_eq_of_le hl with hl' | rfl
        · refine ⟨c / 2 * others F k τ, by positivity, ?_⟩
          filter_upwards [(hlo l hl').eventually (lt_mem_nhds (show 1 - c / 2 < 1 by linarith))] with a ha
          have hu := life_update h (hg a).2.1
          refine le_trans ?_ ((within_ge hu k hl).trans (within_mono hu k le_rfl hr))
          rw [others_update, Function.update_self]
          exact mul_le_mul_of_nonneg_right (by linarith [(hg a).2.2.2]) hτ.le
        · obtain ⟨r', h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp hlr
          have hr' := others_pos h k (EReal.coe_lt_top r')
          refine ⟨c / 2 * others F k r', by positivity, ?_⟩
          filter_upwards [(hhi r' h1).eventually (gt_mem_nhds (show 0 < c / 2 by linarith))] with a ha
          have hu := life_update h (hg a).2.1
          refine le_trans ?_ ((within_ge hu k h1.le).trans (within_mono hu k le_rfl h2.le))
          rw [others_update, Function.update_self]
          exact mul_le_mul_of_nonneg_right (by linarith [(hg a).2.2.1]) hr'.le
      have hR := (hrow i).2
      have hC := hchance i
      cases e : (rows i).seen with
      | «at» y j =>
        rw [e] at hR hC
        rcases hR with ⟨rfl, rfl⟩ | ⟨hj, hy⟩
        · refine ⟨others F j y, hτ, ?_⟩
          filter_upwards [hinf.eventually (eventually_ge_atTop 1)] with a ha
          simp only [chance, others_update, Function.update_self]
          exact le_mul_of_one_le_left hτ.le ha
        · simp only [chance, others_eq F hj] at hC
          have h0 : 0 < F j y * rest F k j y := by
            have h1 := mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y)
            refine lt_of_le_of_ne h1 fun h2 => hC.ne' ?_
            rw [mul_left_comm, ← h2, mul_zero]
          refine ⟨c * (F j y * rest F k j y), by positivity, Eventually.of_forall fun a => ?_⟩
          simp only [chance, others_update_ne F hj, Function.update_of_ne hj]
          have := mul_le_mul_of_nonneg_right ((hg a).2.2.1.trans ((hg a).2.1.surv_anti (EReal.coe_le_coe_iff.mpr hy))) h0.le
          linarith
      | running y =>
        rw [e] at hR
        have hy : (y : EReal) ≤ τ := EReal.coe_le_coe_iff.mpr hR
        refine ⟨c * others F k y, mul_pos hc (others_pos h k (EReal.coe_lt_top y)), Eventually.of_forall fun a => ?_⟩
        simp only [chance, free_update]
        exact mul_le_mul_of_nonneg_right ((hg a).2.2.1.trans ((hg a).2.1.surv_anti hy)) (others_nonneg h k y)
      | within l r j =>
        rw [e] at hR hC
        obtain ⟨hlr, ⟨rfl, hl, hr⟩ | ⟨hj, hl⟩⟩ := hR
        · exact own l r hlr hl hr
        · -- the part of the window up to `τ`
          have hsr : st j < min r τ := by
            refine lt_min ?_ (hst j)
            by_contra hcon
            refine hC.ne' (setIntegral_eq_zero_of_forall_eq_zero fun y hy => ?_)
            rw [(h j).zero y (hy.2.trans (not_lt.mp hcon)), zero_mul]
          have hw : 0 < ∫ y in win l (min r τ), F j y := (h j).win_pos (lt_min hlr hl) hsr
          have hrτ : 0 < rest F k j τ := Finset.prod_pos fun i _ => (h i).surv_pos (EReal.coe_lt_top τ)
          refine ⟨c * (∫ y in win l (min r τ), F j y * rest F k j y), mul_pos hc ?_, Eventually.of_forall fun a => ?_⟩
          · refine lt_of_lt_of_le (mul_pos hw hrτ) ?_
            rw [← integral_mul_const]
            refine setIntegral_mono_on ((h j).int.mul_const _).integrableOn (without_integrable h hj).integrableOn (measurable_win _ _) fun y hy => ?_
            exact mul_le_mul_of_nonneg_left (Finset.prod_le_prod₀ (fun i _ => (h i).surv_nonneg _)
              fun i _ => (h i).surv_anti (hy.2.trans (min_le_right _ _))) ((h j).nonneg y)
          · have hu := life_update h (hg a).2.1
            refine le_trans ?_ ((within_update_ge h hj (hg a).2.1 (min_le_right r (τ : EReal))).trans (within_mono hu j le_rfl (min_le_left _ _)))
            exact mul_le_mul_of_nonneg_right (hg a).2.2.1
              (setIntegral_nonneg (measurable_win _ _) fun y _ => mul_nonneg ((h j).nonneg y) (rest_nonneg h k j y))
      | unknown l r =>
        rw [e] at hR
        obtain ⟨b, hb, H⟩ := own l r hR.1 hR.2.1 hR.2.2
        refine ⟨b, hb, ?_⟩
        filter_upwards [H] with a ha
        exact ha.trans (within_le_unknown (life_update h (hg a).2.1) k hR.1.le)
    choose b hb keep using keep
    obtain ⟨i₀, h₀⟩ := hex
    -- and the failure at `τ` gains without end
    have hτ : 0 < others F k τ := others_pos h k (EReal.coe_lt_top τ)
    have hgrow : Tendsto (fun a => (g a τ * others F k τ / others F k (rows i₀).entry) ^ (rows i₀).n * ∏ i ∈ Finset.univ.erase i₀, b i ^ (rows i).n)
        atTop atTop := by
      refine Tendsto.atTop_mul_const (Finset.prod_pos fun i _ => rpow_pos_of_pos (hb i) _) ?_
      exact (tendsto_rpow_atTop (hn i₀)).comp ((hinf.atTop_mul_const hτ).atTop_div_const (others_pos h k (hent i₀)))
    obtain ⟨a, ha1, ha2⟩ := ((hgrow.eventually (eventually_gt_atTop B)).and (eventually_all.mpr keep)).exists
    refine ⟨_, hJ.change F hF (g a) (hg a).1, ha1.trans_le ?_⟩
    have ha0 : 0 ≤ g a τ := (hg a).2.1.nonneg τ
    unfold lik
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i₀)]
    have hfirst : 0 ≤ g a τ * others F k τ / others F k (rows i₀).entry :=
      div_nonneg (mul_nonneg ha0 hτ.le) (others_nonneg h k _)
    refine mul_le_mul (rpow_le_rpow hfirst ?_ (hn i₀).le) ?_ (Finset.prod_nonneg fun i _ => rpow_nonneg (hb i).le _)
      (rpow_nonneg (hfirst.trans ?_) _)
    · refine value_update_ge h (hg a).2.1 (hent i₀) (mul_nonneg ha0 hτ.le) ?_
      rw [h₀]; simp [chance, others_update]
    · exact Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (hb i).le _) fun i _ => rpow_le_rpow (hb i).le (ha2 i) (hn i).le
    · refine value_update_ge h (hg a).2.1 (hent i₀) (mul_nonneg ha0 hτ.le) ?_
      rw [h₀]; simp [chance, others_update]
  refine ⟨main, fun ⟨f, hf, hp, hbest⟩ => ?_⟩
  obtain ⟨g, hg, hlt⟩ := main f hf hp (lik rows f)
  exact absurd (hbest g hg) (not_le.mpr hlt)

end Surpyval.MultistateLaws
