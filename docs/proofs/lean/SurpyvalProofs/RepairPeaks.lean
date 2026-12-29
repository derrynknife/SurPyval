import SurpyvalProofs.RepairKijimaBest
import SurpyvalProofs.RepairEnvelope

/-!
# Imperfect repair: the peaks (`docs/proofs/repair.rst`, Lemma 2 "the two have the same peaks", and Theorem 7)

`one` puts all rows in one group, as they are without covariates. A peak is a point of the parameters that no other near it is higher than
(`IsLocalMaxOn`), near it among the parameters: at the end of a range on one side only.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairPeaks

open RepairAges RepairRows Rows RepairProfile RepairCells RepairKijima

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ}

section Groups

variable {S : Rows ι p} {G : ι → γ}

/-- The logs of the best scales. -/
noncomputable def bestScale (S : Rows ι p) (G : ι → γ) (P : ℝ × ℝ) (g : γ) : ℝ := log (#(groupFails S G g) / groupJ S G g P.1 P.2)

lemma continuousWithinAt_bestScale (h : S.Legal) (hG : GoodGroups S G) {D : Set (ℝ × ℝ)} {P : ℝ × ℝ} (h1 : 0 ≤ P.1) (h2 : 0 < P.2) :
    ContinuousWithinAt (bestScale S G) D P := by
  refine ContinuousAt.continuousWithinAt (continuousAt_pi.2 fun g => ?_)
  have hJ := hG.groupJ_pos h g h1 h2
  have c : ContinuousAt (fun P : ℝ × ℝ => groupJ S G g P.1 P.2) P := by
    refine tendsto_finsetSum _ fun r _ => ?_
    exact ((h.continuousOn_J r).continuousAt ((isOpen_univ.prod isOpen_Ioi).mem_nhds ⟨Set.mem_univ _, h2⟩)).tendsto
  have hN : (0 : ℝ) < #(groupFails S G g) := by exact_mod_cast hG.fails g
  exact (continuousAt_const.div c hJ.ne').log (div_pos hN hJ).ne'

/-- **Lemma 2** of repair.rst, "the two have the same peaks": a point is a peak of the likelihood exactly when its scales are the best ones
and it is a peak of `P`. -/
theorem same_peaks (h : S.Legal) (hG : GoodGroups S G) {D : Set (ℝ × ℝ)} (hD : ∀ P ∈ D, 0 ≤ P.1 ∧ 0 < P.2) {P : ℝ × ℝ} (hP : P ∈ D)
    {η : γ → ℝ} : IsLocalMaxOn (fun X : (ℝ × ℝ) × (γ → ℝ) => scaled S G X.1.1 X.1.2 X.2) (D ×ˢ Set.univ) (P, η) ↔
      η = bestScale S G P ∧ IsLocalMaxOn (fun P : ℝ × ℝ => profile S G P.1 P.2) D P := by
  obtain ⟨h1, h2⟩ := hD P hP
  constructor
  · intro hmax
    have e : η = bestScale S G P := by
      funext g
      have hJ := hG.groupJ_pos h g h1 h2
      have hN : (0 : ℝ) < #(groupFails S G g) := by exact_mod_cast hG.fails g
      -- along the scale of the group
      set δ : γ → ℝ := fun g' => if g' = g then 1 else 0
      have line : HasDerivAt (fun s : ℝ => scaled S G P.1 P.2 fun g' => η g' + s * δ g')
          (∑ g', (#(groupFails S G g') * δ g' - exp (η g') * δ g' * groupJ S G g' P.1 P.2)) 0 := by
        simp only [scaled_eq_sum]
        refine HasDerivAt.fun_sum fun g' _ => ?_
        have h3 : HasDerivAt (fun s : ℝ => η g' + s * δ g') (δ g') 0 := by
          simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (δ g')).const_add (η g')
        have h4 := h3.exp.mul_const (groupJ S G g' P.1 P.2)
        simp only [zero_mul, add_zero] at h4
        exact ((h3.const_mul (#(groupFails S G g') : ℝ)).const_add _).sub h4
      have hloc : IsLocalMax (fun s : ℝ => scaled S G P.1 P.2 fun g' => η g' + s * δ g') 0 := by
        have c : Tendsto (fun s : ℝ => (P, fun g' => η g' + s * δ g')) (𝓝 0) (𝓝[D ×ˢ Set.univ] (P, η)) := by
          refine tendsto_nhdsWithin_iff.2 ⟨?_, Eventually.of_forall fun s => ⟨hP, Set.mem_univ _⟩⟩
          have : Continuous fun s : ℝ => (P, fun g' => η g' + s * δ g') := by fun_prop
          simpa using this.tendsto 0
        have := c.eventually hmax
        filter_upwards [this] with s hs
        simpa using hs
      have h5 := hloc.hasDerivAt_eq_zero line
      rw [sum_eq_single g (fun g' _ hne => by simp [δ, hne]) (fun hg => absurd (mem_univ g) hg)] at h5
      simp only [δ, ite_true, mul_one] at h5
      rw [bestScale, ← log_exp (η g)]
      congr 1
      rw [eq_div_iff hJ.ne']; linarith
    refine ⟨e, ?_⟩
    have c : Tendsto (fun P' : ℝ × ℝ => (P', bestScale S G P')) (𝓝[D] P) (𝓝[D ×ˢ Set.univ] (P, η)) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
      · rw [e]; exact (continuousWithinAt_id.prodMk (continuousWithinAt_bestScale h hG h1 h2)).tendsto
      · filter_upwards [self_mem_nhdsWithin] with P' hP'; exact ⟨hP', Set.mem_univ _⟩
    have := c.eventually hmax
    filter_upwards [this, self_mem_nhdsWithin] with P' h3 hP'
    simp only [e] at h3
    have h4 := scaled_best h hG (hD P' hP').1 (hD P' hP').2
    have h5 := scaled_best h hG h1 h2
    rw [← h4, ← h5]; exact h3
  · rintro ⟨rfl, hmax⟩
    have c : Tendsto (fun X : (ℝ × ℝ) × (γ → ℝ) => X.1) (𝓝[D ×ˢ Set.univ] (P, bestScale S G P)) (𝓝[D] P) :=
      tendsto_nhdsWithin_iff.2 ⟨(continuous_fst.tendsto _).mono_left nhdsWithin_le_nhds, by
        filter_upwards [self_mem_nhdsWithin] with X hX; exact hX.1⟩
    have := c.eventually hmax
    filter_upwards [this, self_mem_nhdsWithin] with X h3 hX
    refine (scaled_le_profile h hG (hD _ hX.1).1 (hD _ hX.1).2 X.2).trans (h3.trans ?_)
    exact (scaled_best h hG h1 h2).ge

end Groups

/-! ## Without covariates -/

variable {S : Rows ι 0}

/-- All rows in one group. -/
def one (_ : ι) : Unit := ()

omit [Fintype ι] in
lemma eta_none (θ : ℝ × (Fin 0 → ℝ)) (r : ι) : eta S θ r = θ.1 := by simp [eta]

lemma groupFails_one (g : Unit) : groupFails S one g = ({r | S.fail r = true} : Finset ι) := by ext r; simp [groupFails, one]

lemma groupJ_one (g : Unit) (q b : ℝ) : groupJ S one g q b = ∑ r, S.J r q b := by simp [groupJ, one]

lemma good_one (h : S.Legal) : GoodGroups S one := by
  refine ⟨fun g => ?_, fun g => ?_⟩
  · obtain ⟨r, hr⟩ := h.some_fail
    rw [groupFails_one]; exact card_pos.2 ⟨r, by simp [hr]⟩
  · obtain ⟨r, -⟩ := h.some_fail
    exact ⟨S.first r, rfl, h.first_pos r⟩

lemma logLik_one (q b : ℝ) (θ : ℝ × (Fin 0 → ℝ)) : S.logLik q b θ = scaled S one q b fun _ => θ.1 :=
  logLik_eq_scaled q b θ fun r => eta_none θ r

/-- Without covariates nothing separates. -/
lemma not_separates (h : S.Legal) : ¬S.Separates := by
  rintro ⟨θ, h0, -, r, hr⟩
  obtain ⟨s, hs⟩ := h.some_fail
  have := h0 s hs
  rw [eta_none] at this hr
  exact absurd this hr.ne

/-- **Lemma 2** of repair.rst, "the two have the same peaks", of the likelihood without covariates. -/
theorem same_peaks_plain (h : S.Legal) {K B : Set ℝ} (hK : ∀ q ∈ K, 0 ≤ q) (hB : ∀ b ∈ B, 0 < b) {P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ))}
    (hP : P ∈ S.Dom K B) (hmax : IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom K B) P) :
    P.2.2.1 = bestScale S one (P.1, P.2.1) () ∧
      IsLocalMaxOn (fun X : ℝ × ℝ => profile S one X.1 X.2)
        {X | X.1 ∈ K ∧ X.2 ∈ B ∧ (X.2 = 1 ∨ ∀ r, S.fail r = true → 0 < S.u r X.1)} (P.1, P.2.1) := by
  obtain ⟨q, b, a, γ₀⟩ := P
  set D : Set (ℝ × ℝ) := {X | X.1 ∈ K ∧ X.2 ∈ B ∧ (X.2 = 1 ∨ ∀ r, S.fail r = true → 0 < S.u r X.1)}
  have hD : ∀ P ∈ D, 0 ≤ P.1 ∧ 0 < P.2 := fun P hP => ⟨hK _ hP.1, hB _ hP.2.1⟩
  have key : IsLocalMaxOn (fun X : (ℝ × ℝ) × (Unit → ℝ) => scaled S one X.1.1 X.1.2 X.2) (D ×ˢ Set.univ) ((q, b), fun _ => a) := by
    have c : Tendsto (fun X : (ℝ × ℝ) × (Unit → ℝ) => (X.1.1, X.1.2, (X.2 (), γ₀))) (𝓝[D ×ˢ Set.univ] ((q, b), fun _ => a))
        (𝓝[S.Dom K B] (q, b, (a, γ₀))) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
      · have : Continuous fun X : (ℝ × ℝ) × (Unit → ℝ) => (X.1.1, X.1.2, (X.2 (), γ₀)) := by fun_prop
        exact (this.tendsto ((q, b), fun _ => a)).mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with X hX; exact hX.1
    have := c.eventually hmax
    filter_upwards [this] with X hX
    simp only [logLik_one] at hX
    exact hX
  have := (same_peaks h (good_one h) hD (P := (q, b)) hP).1 key
  exact ⟨congrFun this.1 (), this.2⟩

/-! ## Theorem 7 -/

/-- One peak along a line: `s` is the slope of `f` where `q > 0`, and once it is not above 0 it is below 0 from there on. -/
lemma one_peak {f s : ℝ → ℝ} {K : Set ℝ} (hK : K.OrdConnected) (hK0 : ∀ q ∈ K, 0 ≤ q) (hc : ContinuousOn f K)
    (hd : ∀ q ∈ K, 0 < q → HasDerivAt f (s q) q) (hs : ∀ q₁ q₂, 0 < q₁ → q₁ < q₂ → s q₁ ≤ 0 → s q₂ < 0)
    {q₁ q₂ : ℝ} (h1 : q₁ ∈ K) (h2 : q₂ ∈ K) (m1 : IsLocalMaxOn f K q₁) (m2 : IsLocalMaxOn f K q₂) : q₁ = q₂ := by
  wlog hlt : q₁ < q₂ generalizing q₁ q₂
  · rcases (not_lt.1 hlt).eq_or_lt with e | e
    · exact e.symm
    · exact (this h2 h1 m2 m1 e).symm
  exfalso
  have sub : Set.Icc q₁ q₂ ⊆ K := hK.out h1 h2
  -- the slope is not above 0 somewhere between
  have right : ∃ᶠ q in 𝓝[>] q₁, q ∈ Set.Ioo q₁ q₂ ∧ f q ≤ f q₁ := by
    have near : ∀ᶠ q in 𝓝[>] q₁, q ∈ Set.Ioo q₁ q₂ := Ioo_mem_nhdsGT hlt
    refine Eventually.frequently (near.and ?_)
    have : 𝓝[>] q₁ ≤ 𝓝[K] q₁ := by
      rw [← nhdsWithin_Ioo_eq_nhdsGT hlt]; exact nhdsWithin_mono _ (Set.Ioo_subset_Icc_self.trans sub)
    exact this m1
  obtain ⟨q, ⟨h3, h4⟩, h5⟩ := right.exists
  obtain ⟨c, hc1, hc2⟩ := exists_hasDerivAt_eq_slope f s h3 (hc.mono fun t ht => sub ⟨ht.1, ht.2.trans h4.le⟩)
    fun t ht => hd t (sub ⟨ht.1.le, (ht.2.trans h4).le⟩) ((hK0 _ h1).trans_lt ht.1)
  have hc0 : 0 < c := (hK0 _ h1).trans_lt hc1.1
  have h6 : s c ≤ 0 := by rw [hc2]; exact div_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
  have hcq : c < q₂ := hc1.2.trans h4
  have anti : StrictAntiOn f (Set.Icc c q₂) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (hc.mono fun t ht => sub ⟨hc1.1.le.trans ht.1, ht.2⟩) fun t ht => ?_
    rw [interior_Icc] at ht
    rw [(hd t (sub ⟨hc1.1.le.trans ht.1.le, ht.2.le⟩) (hc0.trans ht.1)).deriv]
    exact hs c t hc0 ht.1 h6
  have left : ∀ᶠ q in 𝓝[<] q₂, q ∈ Set.Ioo c q₂ ∧ f q ≤ f q₂ := by
    have near : ∀ᶠ q in 𝓝[<] q₂, q ∈ Set.Ioo c q₂ := Ioo_mem_nhdsLT hcq
    refine near.and ?_
    have : 𝓝[<] q₂ ≤ 𝓝[K] q₂ := by
      rw [← nhdsWithin_Ioo_eq_nhdsLT hlt]; exact nhdsWithin_mono _ (Set.Ioo_subset_Icc_self.trans sub)
    exact this m2
  obtain ⟨t, ht, h7⟩ := left.exists
  exact absurd (anti ⟨ht.1.le, ht.2.le⟩ ⟨hcq.le, le_rfl⟩ ht.2) (not_lt.2 h7)

/-- `T` of the page: the age at the start of a row is `T q`, where the ages have no higher power of `q` than the first. -/
noncomputable def sinceNew (S : Rows ι 0) (r : ι) : ℝ := if S.d r = 0 then 0 else S.a r

omit [Fintype ι] in
lemma v_linear (h : S.Legal) (h1 : ∀ r, S.d r ≤ 1) (r : ι) (q : ℝ) : S.v r q = sinceNew S r * q := by
  rcases Nat.eq_zero_or_pos (S.d r) with e | e
  · rw [(h.start r e).2, sinceNew, ite_eq_left e, zero_mul]
  · have e1 : S.d r = 1 := le_antisymm (h1 r) e
    obtain ⟨⟨c, -, h2, h3⟩, -⟩ := (h.later r e).1
    rw [h3, sinceNew, ite_eq_right e.ne', ← h2, e1]
    simp

omit [Fintype ι] in
lemma sinceNew_nonneg (h : S.Legal) (r : ι) : 0 ≤ sinceNew S r := by
  unfold sinceNew
  split_ifs with e
  · exact le_rfl
  · exact (h.later r (Nat.pos_of_ne_zero e)).1.lead.le

omit [Fintype ι] in
lemma sinceNew_pos (h : S.Legal) {r : ι} (hr : 0 < S.d r) : 0 < sinceNew S r := by
  rw [sinceNew, ite_eq_right hr.ne']; exact (h.later r hr).1.lead

/-- The slope of `P` in `q`, with a Rayleigh life. -/
noncomputable def raySlope (S : Rows ι 0) (q : ℝ) : ℝ :=
  ∑ r with S.fail r = true, sinceNew S r / (sinceNew S r * q + S.x r) -
    #{r | S.fail r = true} * ((∑ r, sinceNew S r * S.x r) / (∑ r, S.x r ^ 2 / 2 + q * ∑ r, sinceNew S r * S.x r))

lemma sum_J_rayleigh (h : S.Legal) (h1 : ∀ r, S.d r ≤ 1) (q : ℝ) :
    ∑ r, S.J r q 2 = ∑ r, S.x r ^ 2 / 2 + q * ∑ r, sinceNew S r * S.x r := by
  rw [mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun r _ => ?_
  rw [Rows.J, Rows.u, v_linear h h1]
  simp only [rpow_ofNat]
  ring

lemma sum_sq_pos (h : S.Legal) : 0 < ∑ r, S.x r ^ 2 / 2 := by
  obtain ⟨r, -⟩ := h.some_fail
  exact sum_pos' (fun r _ => by positivity) ⟨S.first r, mem_univ _, by have := h.first_pos r; positivity⟩

lemma profile_rayleigh_slope (h : S.Legal) (h1 : ∀ r, S.d r ≤ 1) {q : ℝ} (hq : 0 < q) :
    HasDerivAt (fun q => profile S one q 2) (raySlope S q) q := by
  have hB := sum_sq_pos h
  have hA : 0 ≤ ∑ r, sinceNew S r * S.x r := sum_nonneg fun r _ => mul_nonneg (sinceNew_nonneg h r) (h.x_nonneg r)
  have hu : ∀ r, S.fail r = true → 0 < sinceNew S r * q + S.x r := fun r hr => by
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · have := h.first_pos r
      rw [(h.start r e).1] at this
      have := sinceNew_nonneg h r
      positivity
    · have := sinceNew_pos h e
      have := h.x_nonneg r
      positivity
  have d1 : HasDerivAt (fun q => ∑ r with S.fail r = true, log (sinceNew S r * q + S.x r))
      (∑ r with S.fail r = true, sinceNew S r / (sinceNew S r * q + S.x r)) q := by
    refine HasDerivAt.fun_sum fun r hr => ?_
    have h3 : HasDerivAt (fun q => sinceNew S r * q + S.x r) (sinceNew S r) q := by
      simpa using ((hasDerivAt_id q).const_mul (sinceNew S r)).add_const (S.x r)
    exact h3.log (hu r (mem_filter.1 hr).2).ne'
  have d2 : HasDerivAt (fun q => log (∑ r, S.x r ^ 2 / 2 + q * ∑ r, sinceNew S r * S.x r))
      ((∑ r, sinceNew S r * S.x r) / (∑ r, S.x r ^ 2 / 2 + q * ∑ r, sinceNew S r * S.x r)) q := by
    have h3 : HasDerivAt (fun q => ∑ r, S.x r ^ 2 / 2 + q * ∑ r, sinceNew S r * S.x r) (∑ r, sinceNew S r * S.x r) q := by
      simpa using ((hasDerivAt_id q).mul_const (∑ r, sinceNew S r * S.x r)).const_add (∑ r, S.x r ^ 2 / 2)
    exact h3.log (by positivity)
  have e : (fun q => profile S one q 2) = fun q => ∑ r with S.fail r = true, log (sinceNew S r * q + S.x r) -
      #{r | S.fail r = true} * log (∑ r, S.x r ^ 2 / 2 + q * ∑ r, sinceNew S r * S.x r) +
      (#{r | S.fail r = true} * log #{r | S.fail r = true} - #{r | S.fail r = true}) := by
    funext q
    simp only [profile, univ_unique, sum_singleton, groupTerm, groupFails_one, groupJ_one, sum_J_rayleigh h h1, Rows.u, v_linear h h1]
    ring
  rw [e]
  exact (d1.sub (d2.const_mul _)).add_const _

/-- **Theorem 7** of repair.rst: once the slope in `q` is not above 0 it is below 0 from there on. -/
theorem rayleigh_slope_once (h : S.Legal) (h1 : ∀ r, S.d r ≤ 1) (h2 : ∃ r, 0 < S.d r) {q₁ q₂ : ℝ} (hq : 0 < q₁) (hlt : q₁ < q₂)
    (hs : raySlope S q₁ ≤ 0) : raySlope S q₂ < 0 := by
  set A := ∑ r, sinceNew S r * S.x r
  set C := ∑ r, S.x r ^ 2 / 2
  have hC : 0 < C := sum_sq_pos h
  have hA0 : ∀ r, 0 ≤ sinceNew S r * S.x r := fun r => mul_nonneg (sinceNew_nonneg h r) (h.x_nonneg r)
  have hA : 0 ≤ A := sum_nonneg fun r _ => hA0 r
  have T0 : ∀ r, S.d r = 0 → sinceNew S r = 0 := fun r e => by rw [sinceNew, ite_eq_left e]
  have later : ∀ q, ∑ r with S.fail r = true, sinceNew S r / (sinceNew S r * q + S.x r) =
      ∑ r with S.fail r = true ∧ 0 < S.d r, sinceNew S r / (sinceNew S r * q + S.x r) := fun q => by
    rw [← filter_filter, sum_filter_of_ne (p := fun r => 0 < S.d r)]
    intro r _ hne
    exact Nat.pos_of_ne_zero fun e => hne (by rw [T0 r e, zero_div])
  rcases hA.eq_or_lt with e | hA'
  · -- every later row is a tied failure: `P` rises
    exfalso
    have hx : ∀ r, 0 < S.d r → S.x r = 0 := fun r hr => by
      have := (sum_eq_zero_iff_of_nonneg fun r _ => hA0 r).1 e.symm r (mem_univ r)
      exact (mul_eq_zero.1 this).resolve_left (sinceNew_pos h hr).ne'
    obtain ⟨r, hr⟩ := h2
    have hf : S.fail r = true := by
      by_contra hf
      have := h.running r (by simpa using hf)
      rw [hx r hr] at this
      exact lt_irrefl _ this
    rw [raySlope, later] at hs
    simp only [show ∑ r, sinceNew S r * S.x r = 0 from e.symm, zero_div, mul_zero, sub_zero] at hs
    refine absurd hs (not_le.2 (sum_pos (fun r hr => ?_) ⟨r, by simp [hf, hr]⟩))
    have := sinceNew_pos h (mem_filter.1 hr).2.2
    have := h.x_nonneg r
    positivity
  · set F : Finset ι := {r | S.fail r = true ∧ 0 < S.d r}
    set N : ℝ := ((#{r | S.fail r = true} : ℕ) : ℝ)
    -- a first gap ended in a failure
    have hn : (#F : ℝ) < N := by
      obtain ⟨s, hs⟩ := h.some_fail
      have : F ⊂ ({r | S.fail r = true} : Finset ι) := by
        refine (Finset.ssubset_iff_of_subset fun r hr => ?_).2 ⟨S.first s, ?_, ?_⟩
        · simp only [F, mem_filter] at hr ⊢; exact ⟨hr.1, hr.2.1⟩
        · simp [h.fails s hs]
        · simp [F, h.first_new]
      simp only [N]
      exact_mod_cast card_lt_card this
    set β := C / A
    have hβ : 0 < β := div_pos hC hA'
    set α : ι → ℝ := fun r => S.x r / sinceNew S r
    have hTF : ∀ r ∈ F, 0 < sinceNew S r := fun r hr => sinceNew_pos h (mem_filter.1 hr).2.2
    have hα : ∀ r ∈ F, 0 ≤ α r := fun r hr => div_nonneg (h.x_nonneg r) (hTF r hr).le
    have form : ∀ q, 0 < q → (q + β) * raySlope S q = ∑ r ∈ F, (β - α r) / (q + α r) - (N - #F) := fun q hq => by
      have h3 : (q + β) * (N * (A / (C + q * A))) = N := by
        have : (q + β) = (C + q * A) / A := by simp only [β]; field_simp; ring
        rw [this]; field_simp
      have h4 : ∀ r ∈ F, (q + β) * (sinceNew S r / (sinceNew S r * q + S.x r)) = (β - α r) / (q + α r) + 1 := fun r hr => by
        have hT := hTF r hr
        have ha := hα r hr
        have e1 : sinceNew S r / (sinceNew S r * q + S.x r) = 1 / (q + α r) := by
          have : sinceNew S r * q + S.x r = sinceNew S r * (q + α r) := by simp only [α]; field_simp
          rw [this]; field_simp
        have : q + α r ≠ 0 := by positivity
        rw [e1]; field_simp; ring
      have e : raySlope S q = ∑ r ∈ F, sinceNew S r / (sinceNew S r * q + S.x r) - N * (A / (C + q * A)) := by
        rw [raySlope, later]
      rw [e, mul_sub, h3, mul_sum, sum_congr rfl h4, sum_add_distrib, sum_const, nsmul_eq_mul, mul_one]
      ring
    have hq2 : 0 < q₂ := hq.trans hlt
    have g1 : ∑ r ∈ F, (β - α r) / (q₁ + α r) ≤ N - #F := by
      have := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ q₁ + β by positivity) hs
      rw [form q₁ hq] at this; linarith
    -- `(q + β) g(q)` falls
    have fall : (q₂ + β) * ∑ r ∈ F, (β - α r) / (q₂ + α r) ≤ (q₁ + β) * ∑ r ∈ F, (β - α r) / (q₁ + α r) := by
      rw [mul_sum, mul_sum]
      refine sum_le_sum fun r hr => ?_
      have ha := hα r hr
      have e : ∀ q, 0 < q → (q + β) * ((β - α r) / (q + α r)) = (β - α r) + (β - α r) ^ 2 / (q + α r) := fun q hq => by
        have : q + α r ≠ 0 := by positivity
        field_simp; ring
      rw [e q₂ hq2, e q₁ hq]
      gcongr
    have h5 : (q₂ + β) * ∑ r ∈ F, (β - α r) / (q₂ + α r) < (q₂ + β) * (N - #F) := calc
      _ ≤ (q₁ + β) * (N - #F) := fall.trans (mul_le_mul_of_nonneg_left g1 (by positivity))
      _ < _ := mul_lt_mul_of_pos_right (by linarith) (by linarith)
    have h6 := lt_of_mul_lt_mul_left h5 (by positivity)
    have h7 : (q₂ + β) * raySlope S q₂ < 0 := by rw [form q₂ hq2]; linarith
    exact neg_of_mul_neg_right h7 (by positivity)

/-- The repairs at which no failure is at the age 0. -/
def Off (S : Rows ι 0) (K : Set ℝ) : Set ℝ := {q | q ∈ K ∧ ∀ r, S.fail r = true → 0 < S.u r q}

omit [Fintype ι] in
lemma off_ordConnected (h : S.Legal) {K : Set ℝ} (hK : K.OrdConnected) (hK0 : ∀ q ∈ K, 0 ≤ q) : (Off S K).OrdConnected := by
  refine ⟨fun a ha b hb c hc => ⟨hK.out ha.1 hb.1 hc, fun r hr => (ha.2 r hr).trans_le ?_⟩⟩
  exact add_le_add_left (h.v_mono r (hK0 a ha.1) ((hK0 a ha.1).trans hc.1) hc.1) _

lemma profile_rayleigh_continuous (h : S.Legal) (h1 : ∀ r, S.d r ≤ 1) {K : Set ℝ} (hK0 : ∀ q ∈ K, 0 ≤ q) :
    ContinuousOn (fun q => profile S one q 2) (Off S K) := by
  intro q hq
  refine ContinuousAt.continuousWithinAt ?_
  have hJ : 0 < ∑ r, S.J r q 2 := by have := (good_one h).groupJ_pos h () (hK0 q hq.1) two_pos; rwa [groupJ_one] at this
  simp only [profile, univ_unique, sum_singleton, groupTerm, groupFails_one, groupJ_one]
  have c1 : ContinuousAt (fun q => ∑ r with S.fail r = true, log (S.u r q)) q :=
    tendsto_finsetSum _ fun r hr => ((h.continuous_u r).continuousAt.log (hq.2 r (mem_filter.1 hr).2).ne').tendsto
  have c2 : ContinuousAt (fun q => ∑ r, S.J r q 2) q := by
    simp only [sum_J_rayleigh h h1]; fun_prop
  exact (((continuousAt_const.mul c1).sub (continuousAt_const.mul (c2.log hJ.ne'))).add continuousAt_const).sub continuousAt_const

/-- **Theorem 7** of repair.rst, of rows: a Rayleigh life without covariates, ages with no higher power of `q` than the first, some row after
a failure: any two peaks of the likelihood are one. -/
theorem one_peak_rayleigh (h : S.Legal) (h1 : ∀ r, S.d r ≤ 1) (h2 : ∃ r, 0 < S.d r) {K : Set ℝ} (hK : K.OrdConnected) (hK0 : ∀ q ∈ K, 0 ≤ q)
    {P P' : ℝ × ℝ × (ℝ × (Fin 0 → ℝ))} (hP : P ∈ S.Dom K {2}) (hP' : P' ∈ S.Dom K {2})
    (m : IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom K {2}) P)
    (m' : IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom K {2}) P') : P = P' := by
  have hB : ∀ b ∈ ({2} : Set ℝ), 0 < b := fun b (hb : b = 2) => by rw [hb]; exact two_pos
  have along : ∀ P ∈ S.Dom K {2}, IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => S.logLik P.1 P.2.1 P.2.2) (S.Dom K {2}) P →
      P.2.1 = 2 ∧ P.1 ∈ Off S K ∧ IsLocalMaxOn (fun q => profile S one q 2) (Off S K) P.1 ∧ P.2.2.1 = bestScale S one (P.1, 2) () := by
    rintro ⟨q, b, a, γ₀⟩ hP m
    obtain ⟨h3, h4⟩ := same_peaks_plain h hK0 hB hP m
    obtain ⟨k1, k2, k3⟩ := hP
    obtain rfl : b = 2 := k2
    have k4 : ∀ r, S.fail r = true → 0 < S.u r q := k3.resolve_left (by norm_num)
    refine ⟨rfl, ⟨k1, k4⟩, ?_, h3⟩
    have c : Tendsto (fun q' : ℝ => (q', (2 : ℝ))) (𝓝[Off S K] q)
        (𝓝[{X : ℝ × ℝ | X.1 ∈ K ∧ X.2 ∈ ({2} : Set ℝ) ∧ (X.2 = 1 ∨ ∀ r, S.fail r = true → 0 < S.u r X.1)}] (q, 2)) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩
      · exact ((by fun_prop : Continuous fun q' : ℝ => (q', (2 : ℝ))).tendsto q).mono_left nhdsWithin_le_nhds
      · filter_upwards [self_mem_nhdsWithin] with q' hq'; exact ⟨hq'.1, rfl, Or.inr hq'.2⟩
    exact c.eventually h4
  obtain ⟨e1, o1, l1, a1⟩ := along P hP m
  obtain ⟨e2, o2, l2, a2⟩ := along P' hP' m'
  have e : P.1 = P'.1 := one_peak (off_ordConnected h hK hK0) (fun q hq => hK0 q hq.1) (profile_rayleigh_continuous h h1 hK0)
    (fun q _ hq0 => profile_rayleigh_slope h h1 hq0) (fun q₁ q₂ a b c => rayleigh_slope_once h h1 h2 a b c) o1 o2 l1 l2
  refine Prod.ext e (Prod.ext (e1.trans e2.symm) (Prod.ext ?_ (Subsingleton.elim _ _)))
  rw [a1, a2, e]

/-- **Theorem 7** of repair.rst, "no other point with a slope of zero in `q`": where the slope is 0, `P` is highest, and lower at every other
repair. -/
theorem zero_slope_rayleigh (h : S.Legal) (h1 : ∀ r, S.d r ≤ 1) (h2 : ∃ r, 0 < S.d r) {q : ℝ} (hq : 0 < q) (hs : raySlope S q = 0) :
    ∀ q' ∈ Off S (Set.Ici 0), q' ≠ q → profile S one q' 2 < profile S one q 2 := by
  have hK0 : ∀ q ∈ Set.Ici (0 : ℝ), 0 ≤ q := fun q hq => hq
  have hc := profile_rayleigh_continuous h h1 hK0
  have ho := off_ordConnected h Set.ordConnected_Ici hK0
  have hqO : q ∈ Off S (Set.Ici 0) := ⟨hq.le, fun r hr => by
    rcases Nat.eq_zero_or_pos (S.d r) with e | e
    · have := h.first_pos r
      rw [(h.start r e).1] at this
      exact h.u_pos this hq.le
    · exact lt_of_lt_of_le ((h.later r e).1.pos e hq) (h.v_le_u r q)⟩
  intro q' hq' hne
  rcases lt_or_gt_of_ne hne with hlt | hlt
  · refine strictMonoOn_of_deriv_pos (convex_Icc q' q) (hc.mono (ho.out hq' hqO)) (fun t ht => ?_) ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt
    rw [interior_Icc] at ht
    have ht0 : 0 < t := (hK0 _ hq'.1).trans_lt ht.1
    rw [(profile_rayleigh_slope h h1 ht0).deriv]
    by_contra h3
    exact absurd hs (rayleigh_slope_once h h1 h2 ht0 ht.2 (not_lt.1 h3)).ne
  · refine strictAntiOn_of_deriv_neg (convex_Icc q q') (hc.mono (ho.out hqO hq')) (fun t ht => ?_) ⟨le_rfl, hlt.le⟩ ⟨hlt.le, le_rfl⟩ hlt
    rw [interior_Icc] at ht
    rw [(profile_rayleigh_slope h h1 (hq.trans ht.1)).deriv]
    exact rayleigh_slope_once h h1 h2 hq ht.1 hs.le

variable {κ : Type*} [Fintype κ]

/-- Kijima I and ARA with memory 1 have no higher power of `q` than the first. -/
lemma power_le_one {R : Repair} (hR : R = .kijimaI ∨ R = .ara (some 1)) (n : ℕ) : R.power n ≤ 1 := by
  rcases hR with rfl | rfl <;> simp [Repair.power, reach]

/-- Without covariates the constant is told from nothing. -/
lemma rank_plain {I : κ → Item 0} (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) :
    ∀ θ : ℝ × (Fin 0 → ℝ), (∀ i, θ.1 + (I i).z ⬝ᵥ θ.2 = 0) → θ = 0 := fun θ h => by
  obtain ⟨i, -⟩ := hf
  have := h i
  simp only [Matrix.dotProduct_of_isEmpty, add_zero] at this
  exact Prod.ext this (Subsingleton.elim _ _)

/-- **Theorem 7** of repair.rst: with a Rayleigh life and no covariates the likelihood of items under Kijima I (`K` all repairs from 0) and
ARA with memory 1 (`K` from 0 to 1) has one peak, where some item was watched after a failure. -/
theorem repair_one_peak {R : Repair} (hR : R = .kijimaI ∨ R = .ara (some 1)) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) (h2 : ∃ i, 1 < (I i).gaps.length) {K : Set ℝ} (hK : K.OrdConnected)
    (hK0 : ∀ q ∈ K, 0 ≤ q) {P P' : ℝ × ℝ × (ℝ × (Fin 0 → ℝ))} (hP : P ∈ (ofItems R I).Dom K {2}) (hP' : P' ∈ (ofItems R I).Dom K {2})
    (m : IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems R I).logLik P.1 P.2.1 P.2.2) ((ofItems R I).Dom K {2}) P)
    (m' : IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems R I).logLik P.1 P.2.1 P.2.2) ((ofItems R I).Dom K {2}) P') : P = P' := by
  have hL : R.Legal := by rcases hR with rfl | rfl <;> simp [Repair.Legal]
  obtain ⟨i, hi⟩ := h2
  exact one_peak_rayleigh (ofItems_legal hL hI hf (rank_plain hf)) (fun r => power_le_one hR _) ⟨⟨i, 1, hi⟩, R.power_pos hL one_pos⟩
    hK hK0 hP hP' m m'

#print axioms same_peaks
#print axioms same_peaks_plain
#print axioms rayleigh_slope_once
#print axioms zero_slope_rayleigh
#print axioms repair_one_peak

end Surpyval.RepairPeaks
