import SurpyvalProofs.MultistateLawsEarly

/-!
# Causes with a law each, and windows: the likelihood in the places and the slopes

For Theorem 19 of `docs/proofs/multistate.rst`: the chances are continuous in the places and the slopes of the laws, and the likelihood is at most the
product of what the rows of each cause alone give.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies FirstPageRows

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- If the likelihood is at most the product of one bounded function of the parameters of each cause, of which each has its high places in a closed and bounded
part of what is allowed, there is a best answer. -/
lemma exists_best_of_alone {X : Type*} [TopologicalSpace X] {J : K → Set X} {f : (K → X) → ℝ} {A : K → X → ℝ} (h0 : ∀ k, ∀ p ∈ J k, 0 ≤ A k p)
    (hM : ∀ k, ∃ M, ∀ p ∈ J k, A k p ≤ M) (hlevel : ∀ k, ∀ c > 0, ∃ C ⊆ J k, IsCompact C ∧ ∀ p ∈ J k, c ≤ A k p → p ∈ C)
    (hle : ∀ θ ∈ Set.pi univ J, f θ ≤ ∏ k, A k (θ k)) (hc : ContinuousOn f (Set.pi univ J)) {θ₀ : K → X} (hθ₀ : θ₀ ∈ Set.pi univ J) (hpos : 0 < f θ₀) :
    ∃ θ ∈ Set.pi univ J, 0 < f θ ∧ ∀ θ' ∈ Set.pi univ J, f θ' ≤ f θ := by
  choose M hM using hM
  set N : K → ℝ := fun k => max (M k) 1
  have hN : ∀ k, 0 < N k := fun k => lt_of_lt_of_le one_pos (le_max_right _ _)
  have hMN : ∀ k, ∀ p ∈ J k, A k p ≤ N k := fun k p hp => (hM k p hp).trans (le_max_left _ _)
  choose C hCJ hC hCin using fun k => hlevel k (f θ₀ / ∏ j ∈ Finset.univ.erase k, N j) (div_pos hpos (Finset.prod_pos fun j _ => hN j))
  have hin : ∀ θ ∈ Set.pi univ J, f θ₀ ≤ f θ → θ ∈ Set.pi univ C := fun θ hθ h k _ => by
    refine hCin k _ (hθ k (mem_univ k)) ?_
    rw [div_le_iff₀ (Finset.prod_pos fun j _ => hN j)]
    refine (h.trans (hle θ hθ)).trans ?_
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ k)]
    exact mul_le_mul_of_nonneg_left (Finset.prod_le_prod₀ (fun j _ => h0 j _ (hθ j (mem_univ j))) fun j _ => hMN j _ (hθ j (mem_univ j)))
      (h0 k _ (hθ k (mem_univ k)))
  have hsub : Set.pi univ C ⊆ Set.pi univ J := Set.pi_mono fun k _ => hCJ k
  obtain ⟨θ, hθ, hmax⟩ := (isCompact_univ_pi hC).exists_isMaxOn ⟨θ₀, hin θ₀ hθ₀ le_rfl⟩ (hc.mono hsub)
  have h1 := isMaxOn_iff.mp hmax θ₀ (hin θ₀ hθ₀ le_rfl)
  refine ⟨θ, hsub hθ, hpos.trans_le h1, fun θ' hθ' => ?_⟩
  rcases le_total (f θ₀) (f θ') with h | h
  · exact isMaxOn_iff.mp hmax θ' (hin θ' hθ' h)
  · exact h.trans h1

/-! ## Continuity -/

/-- A place and a slope for every cause. -/
noncomputable def lawsAt (c : K → Clock) (L : K → Law) (θ : K → ℝ × ℝ) : K → ℝ → ℝ := fun k => scaleDens (c k) (L k) (θ k).1 (θ k).2

/-- The slopes are above 0. -/
def Slopes : Set (K → ℝ × ℝ) := {θ | ∀ k, 0 < (θ k).2}

lemma isOpen_slopes : IsOpen (Slopes : Set (K → ℝ × ℝ)) := by
  have : (Slopes : Set (K → ℝ × ℝ)) = ⋂ k, {θ | 0 < (θ k).2} := by ext θ; simp [Slopes]
  rw [this]
  exact isOpen_iInter_of_finite fun k => isOpen_lt continuous_const (by fun_prop)

variable {c : K → Clock} {L : K → Law}

lemma lawsAt_life {θ : K → ℝ × ℝ} (hθ : θ ∈ Slopes) (k : K) : Life (start (c k)) (lawsAt c L θ k) := scale_life (hθ k)

lemma surv_lawsAt_continuous (k : K) (l : EReal) : ContinuousOn (fun θ : K → ℝ × ℝ => surv (lawsAt c L θ k) l) Slopes := by
  rcases le_or_gt l (start (c k)) with h | h
  · exact continuousOn_const.congr fun θ hθ => (lawsAt_life hθ k).surv_start h
  · induction l with
    | bot => exact absurd h not_lt_bot
    | top => exact continuousOn_const.congr fun θ hθ => (lawsAt_life hθ k).surv_top
    | coe x =>
      refine ContinuousOn.congr (f := fun θ : K → ℝ × ℝ => 1 - (L k).F ((θ k).2 * (c k).at x + (θ k).1)) ?_ fun θ hθ => scale_surv (hθ k) h
      exact (continuous_const.sub ((L k).continuous_F.comp (by fun_prop))).continuousOn

lemma dens_lawsAt_continuous (k : K) (x : ℝ) : Continuous fun θ : K → ℝ × ℝ => lawsAt c L θ k x := by
  by_cases h : start (c k) < (x : EReal)
  · have : (fun θ : K → ℝ × ℝ => lawsAt c L θ k x) = fun θ => (θ k).2 * (L k).φ ((θ k).2 * (c k).at x + (θ k).1) * pace (c k) x :=
      funext fun θ => scaleDens_eq h
    rw [this]
    exact ((by fun_prop : Continuous fun θ : K → ℝ × ℝ => (θ k).2).mul ((L k).continuous_φ.comp (by fun_prop))).mul continuous_const
  · have : (fun θ : K → ℝ × ℝ => lawsAt c L θ k x) = fun _ => 0 := funext fun θ => by simp [lawsAt, scaleDens, h]
    rw [this]; exact continuous_const

/-- Near any place and slope the densities have one bound with a finite integral. -/
lemma dens_dominated (k : K) {θ₀ : K → ℝ × ℝ} (h₀ : θ₀ ∈ Slopes) :
    ∃ g : ℝ → ℝ, Integrable g ∧ ∀ᶠ θ in 𝓝 θ₀, ∀ x, lawsAt c L θ k x ≤ g x := by
  obtain ⟨A, B, hA, hB, htail⟩ := (L k).density_tails
  set b₀ := (θ₀ k).2
  have hb₀ : 0 < b₀ := h₀ k
  set κ := B * (b₀ / 2)
  have hκ : 0 < κ := by positivity
  set R := |(θ₀ k).1| + 1
  set M := 2 * b₀ * (A * exp (B * R)) * (4 / κ)
  have hM : 0 ≤ M := by positivity
  -- the Logistic has tails that are heavy enough
  have hlog : ∀ w : ℝ, exp (-|w|) ≤ 4 * FirstPageMembers.logistic.φ w := fun w => by
    have hp := exp_pos (-w)
    have e : FirstPageMembers.logistic.φ w = (1 + exp (-w))⁻¹ * (1 - (1 + exp (-w))⁻¹) := by
      have hw := exp_pos w
      have h1 : FirstPageMembers.logistic.φ w = exp w / (1 + exp w) ^ 2 := by
        show exp (w - 2 * log (1 + exp w)) = _
        rw [exp_sub, two_mul, exp_add, exp_log (by positivity), sq]
      rw [h1, exp_neg]
      field_simp; ring
    have e2 : (1 + exp (-w))⁻¹ * (1 - (1 + exp (-w))⁻¹) = exp (-w) / (1 + exp (-w)) ^ 2 := by field_simp; ring
    rw [e, e2]
    rcases abs_cases w with ⟨h, h'⟩ | ⟨h, h'⟩ <;> rw [h]
    · have : exp (-w) ≤ 1 := exp_le_one_iff.mpr (by linarith)
      rw [← mul_div_assoc, le_div_iff₀ (by positivity)]
      nlinarith [mul_le_mul_of_nonneg_left (show (1 + exp (-w)) ^ 2 ≤ 4 by nlinarith) hp.le]
    · have h1 : 1 ≤ exp (-w) := one_le_exp (by linarith)
      have h2 : exp (- -w) = (exp (-w))⁻¹ := exp_neg _
      rw [h2, ← mul_div_assoc, le_div_iff₀ (by positivity)]
      have h3 : (exp (-w))⁻¹ * (1 + exp (-w)) ^ 2 ≤ (exp (-w))⁻¹ * (4 * exp (-w) ^ 2) := mul_le_mul_of_nonneg_left (by nlinarith) (inv_nonneg.mpr hp.le)
      refine h3.trans (le_of_eq ?_)
      field_simp
  refine ⟨fun x => M * scaleDens (c k) FirstPageMembers.logistic 0 κ x, (scale_life hκ).int.const_mul M, ?_⟩
  have e1 : ∀ᶠ θ : K → ℝ × ℝ in 𝓝 θ₀, |(θ k).1| < R := (show Continuous fun θ : K → ℝ × ℝ => |(θ k).1| by fun_prop).continuousAt.eventually
    (gt_mem_nhds (by simp [R]))
  have e2 : ∀ᶠ θ : K → ℝ × ℝ in 𝓝 θ₀, (θ k).2 < 2 * b₀ := (show Continuous fun θ : K → ℝ × ℝ => (θ k).2 by fun_prop).continuousAt.eventually
    (gt_mem_nhds (by change b₀ < 2 * b₀; linarith))
  have e3 : ∀ᶠ θ : K → ℝ × ℝ in 𝓝 θ₀, b₀ / 2 < (θ k).2 := (show Continuous fun θ : K → ℝ × ℝ => (θ k).2 by fun_prop).continuousAt.eventually
    (lt_mem_nhds (by change b₀ / 2 < b₀; linarith))
  filter_upwards [e1, e2, e3] with θ h1 h2 h3 x
  by_cases h : start (c k) < (x : EReal)
  swap
  · simp [lawsAt, scaleDens, h]
  rw [lawsAt, scaleDens_eq h, scaleDens_eq h]
  have hp := pace_pos h
  set u := (c k).at x
  have hu : b₀ / 2 * |u| - R ≤ |(θ k).2 * u + (θ k).1| := by
    have h4 : |(θ k).2 * u| = (θ k).2 * |u| := by rw [abs_mul, abs_of_pos (by linarith)]
    have h5 := abs_sub_abs_le_abs_sub ((θ k).2 * u) (-(θ k).1)
    rw [abs_neg, sub_neg_eq_add, h4] at h5
    nlinarith [mul_le_mul_of_nonneg_right h3.le (abs_nonneg u)]
  have h6 : (L k).φ ((θ k).2 * u + (θ k).1) ≤ A * exp (B * R) * exp (-|κ * u|) := by
    refine (htail _).trans ?_
    rw [mul_assoc, ← exp_add]
    refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) hA.le
    rw [abs_mul, abs_of_pos hκ]
    have := mul_le_mul_of_nonneg_left hu hB.le
    simp only [κ]; linarith
  have h7 := hlog (κ * u)
  have h8 : (θ k).2 * (L k).φ ((θ k).2 * u + (θ k).1) ≤ 2 * b₀ * (A * exp (B * R) * (4 * FirstPageMembers.logistic.φ (κ * u))) :=
    mul_le_mul h2.le (h6.trans (mul_le_mul_of_nonneg_left h7 (by positivity))) ((L k).φ_pos _).le (by positivity)
  refine (mul_le_mul_of_nonneg_right h8 hp.le).trans (le_of_eq ?_)
  simp only [M, add_zero]
  field_simp

lemma others_lawsAt_continuous (k : K) (l : EReal) : ContinuousOn (fun θ : K → ℝ × ℝ => others (lawsAt c L θ) k l) Slopes :=
  continuousOn_finsetProd _ fun j _ => surv_lawsAt_continuous j l

lemma free_lawsAt_continuous (l : EReal) : ContinuousOn (fun θ : K → ℝ × ℝ => free (lawsAt c L θ) l) Slopes :=
  continuousOn_finsetProd _ fun j _ => surv_lawsAt_continuous j l

lemma chance_lawsAt_continuous (x : Seen K) : ContinuousOn (fun θ : K → ℝ × ℝ => chance (lawsAt c L θ) x) Slopes := by
  cases x with
  | «at» y k => exact (dens_lawsAt_continuous k y).continuousOn.mul (others_lawsAt_continuous k y)
  | running y => exact free_lawsAt_continuous y
  | unknown l r => exact (free_lawsAt_continuous l).sub (free_lawsAt_continuous r)
  | within l r k =>
    intro θ₀ h₀
    obtain ⟨g, hg, hdom⟩ := dens_dominated (c := c) (L := L) k h₀
    have hs : ∀ᶠ θ in 𝓝 θ₀, θ ∈ (Slopes : Set (K → ℝ × ℝ)) := isOpen_slopes.mem_nhds h₀
    refine (continuousAt_of_dominated (bound := g) ?_ ?_ hg.integrableOn ?_).continuousWithinAt
    · filter_upwards [hs] with θ hθ
      exact (first_integrable (lawsAt_life hθ) k).integrableOn.aestronglyMeasurable
    · filter_upwards [hs, hdom] with θ hθ h1
      refine ae_of_all _ fun y => ?_
      rw [Real.norm_eq_abs, abs_of_nonneg (first_nonneg (lawsAt_life hθ) k y)]
      exact (mul_le_of_le_one_right ((lawsAt_life hθ k).nonneg y) (others_le_one (lawsAt_life hθ) k y)).trans (h1 y)
    · exact ae_of_all _ fun y => (dens_lawsAt_continuous k y).continuousAt.mul ((others_lawsAt_continuous k y).continuousAt (isOpen_slopes.mem_nhds h₀))

lemma lik_lawsAt_continuous {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) (he : ∀ i, (rows i).entry < ⊤) :
    ContinuousOn (fun θ : K → ℝ × ℝ => lik rows (lawsAt c L θ)) Slopes := by
  refine continuousOn_finsetProd _ fun i _ => ContinuousOn.rpow_const ?_ fun θ _ => Or.inr (hn i).le
  exact (chance_lawsAt_continuous _).div (free_lawsAt_continuous _) fun θ hθ => (free_pos (lawsAt_life hθ) (he i)).ne'

/-! ## The rows of each cause alone -/

/-- The latest age at which the unit is known to have been running, or that of its failure. -/
noncomputable def opened : Seen K → EReal
  | .at y _ => y
  | .running y => y
  | .within l _ _ => l
  | .unknown l _ => l

/-- What the row of `x` gives to the cause `k` alone, with the density `f`: its own failure as it is, and any other unit as still running at the age at which its
window opened, or its own. -/
noncomputable def alone (f : ℝ → ℝ) (k : K) : Seen K → ℝ
  | .at y j => if j = k then f y else surv f y
  | .running y => surv f y
  | .within l r j => if j = k then surv f l - surv f r else surv f l
  | .unknown l _ => surv f l

/-- The likelihood of the rows alone. -/
noncomputable def aloneLik {m : ℕ} (rows : Fin m → Row K) (k : K) (f : ℝ → ℝ) : ℝ := ∏ i, (alone f k (rows i).seen / surv f (rows i).entry) ^ (rows i).n

/-- What can be a row at all: a unit enters no later than the first age that is known of it, a window opens before it ends, and it ends, in the support of
its cause (of some cause, if that is not known); a failure at a known age is in the support of its cause. -/
def RowLegal (st : K → EReal) (row : Row K) : Prop :=
  row.entry < ⊤ ∧ row.entry ≤ opened row.seen ∧ match row.seen with
    | .at y j => st j < y
    | .running _ => True
    | .within l r j => l < r ∧ st j < r ∧ r < ⊤
    | .unknown l r => l < r ∧ r < ⊤ ∧ ∃ j, st j < r

variable {st : K → EReal} {F : K → ℝ → ℝ}

lemma alone_nonneg {s : EReal} {f : ℝ → ℝ} (h : Life s f) (k : K) {x : Seen K} (hx : ∀ l r j, x = .within l r j → l ≤ r) : 0 ≤ alone f k x := by
  cases x with
  | «at» y j => simp only [alone]; split_ifs; exacts [h.nonneg y, h.surv_nonneg _]
  | running y => exact h.surv_nonneg _
  | within l r j => simp only [alone]; split_ifs; exacts [sub_nonneg.mpr (h.surv_anti (hx l r j rfl)), h.surv_nonneg _]
  | unknown l r => exact h.surv_nonneg _

lemma chance_le_alone (h : ∀ k, Life (st k) (F k)) {x : Seen K} (hx : ∀ l r j, x = .within l r j → l ≤ r) : chance F x ≤ ∏ k, alone (F k) k x := by
  cases x with
  | «at» y j =>
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ j)]
    simp only [alone, ite_true, chance, others]
    refine le_of_eq (congrArg _ (Finset.prod_congr rfl fun k hk => ?_))
    rw [ite_eq_right (Finset.ne_of_mem_erase hk).symm]
  | running y => exact le_rfl
  | within l r j =>
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ j)]
    refine (within_le h j (hx l r j rfl)).trans ?_
    simp only [alone, ite_true, others]
    refine le_of_eq (congrArg _ (Finset.prod_congr rfl fun k hk => ?_))
    rw [ite_eq_right (Finset.ne_of_mem_erase hk).symm]
  | unknown l r => simp only [chance, alone]; exact sub_le_self _ (free_nonneg h r)

/-- The likelihood is at most the product of the likelihoods of the causes alone. -/
lemma lik_le_alone (h : ∀ k, Life (st k) (F k)) {m : ℕ} {rows : Fin m → Row K} (hn : ∀ i, 0 < (rows i).n) (hr : ∀ i, RowLegal st (rows i)) :
    lik rows F ≤ ∏ k, aloneLik rows k (F k) := by
  have hw : ∀ i l r j, (rows i).seen = .within l r j → l ≤ r := fun i l r j e => by
    have := (hr i).2.2; rw [e] at this; exact this.1.le
  have hun : ∀ i l r, (rows i).seen = .unknown l r → l ≤ r := fun i l r e => by
    have := (hr i).2.2; rw [e] at this; exact this.1.le
  unfold aloneLik lik
  rw [Finset.prod_comm]
  refine Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (div_nonneg (chance_nonneg h (hun i)) (free_nonneg h _)) _) fun i _ => ?_
  rw [Real.finsetProd_rpow _ _ (fun k _ => div_nonneg (alone_nonneg (h k) k (hw i)) ((h k).surv_nonneg _))]
  refine rpow_le_rpow (div_nonneg (chance_nonneg h (hun i)) (free_nonneg h _)) ?_ (hn i).le
  rw [Finset.prod_div_distrib, value]
  exact div_le_div_of_nonneg_right (chance_le_alone h (hw i)) (free_nonneg h _)

/-- Rows that can be have a chance above 0. -/
lemma lik_pos (h : ∀ k, Life (st k) (F k)) {m : ℕ} {rows : Fin m → Row K} (hr : ∀ i, RowLegal st (rows i)) : 0 < lik rows F := by
  refine Finset.prod_pos fun i _ => rpow_pos_of_pos (div_pos ?_ (free_pos h (hr i).1)) _
  have hw : ∀ {l r j}, l < r → st j < r → r < ⊤ → 0 < chance F (.within l r j) := fun {l r j} h1 h2 h3 =>
    lt_of_lt_of_le (mul_pos (sub_pos.mpr ((h j).surv_lt h1 h2)) (others_pos h j h3)) (within_ge h j h1.le)
  have hR := (hr i).2.2
  cases e : (rows i).seen with
  | «at» y j => rw [e] at hR; exact mul_pos ((h j).pos y hR) (others_pos h j (EReal.coe_lt_top y))
  | running y => exact free_pos h (EReal.coe_lt_top y)
  | within l r j => rw [e] at hR; exact hw hR.1 hR.2.1 hR.2.2
  | unknown l r => rw [e] at hR; obtain ⟨h1, h2, j, h3⟩ := hR; exact (hw h1 h3 h2).trans_le (within_le_unknown h j h1.le)

end Surpyval.MultistateLaws
