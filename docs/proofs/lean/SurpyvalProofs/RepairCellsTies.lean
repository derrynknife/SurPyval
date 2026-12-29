import SurpyvalProofs.RepairFirstCell
import SurpyvalProofs.RepairFar

/-!
# Imperfect repair: cells where a failure can be tied (`docs/proofs/repair.rst`, Theorem 8 (3) and (4))

For a Rayleigh life the package bounds data with tied failures too. At `q = 0` a tied failure is at the age 0 and the likelihood is `-∞`; `On S` are the
repairs at which none is. The bounds of `RepairCells.lean` hold at these.
-/

open Finset Real

namespace Surpyval.RepairCellsTies

open RepairAges RepairRows Rows RepairCells RepairProfile RepairFar

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

/-- The repairs at which no failure is at the age 0. -/
def On (S : Rows ι p) : Set ℝ := {q | 0 ≤ q ∧ ∀ r, S.fail r = true → 0 < S.u r q}

omit [Fintype ι] in
lemma on_up (h : S.Legal) {q q' : ℝ} (hq : q ∈ On S) (hle : q ≤ q') : q' ∈ On S :=
  ⟨hq.1.trans hle, fun r hr => (hq.2 r hr).trans_le (add_le_add_left (h.v_mono r hq.1 (hq.1.trans hle) hle) _)⟩

omit [Fintype ι] in
lemma on_pos (h : S.Legal) {q : ℝ} (hq : 0 < q) : q ∈ On S := ⟨hq.le, fun r hr => by
  rcases Nat.eq_zero_or_pos (S.d r) with e | e
  · have := h.first_pos r
    rw [(h.start r e).1] at this
    exact h.u_pos this hq.le
  · exact lt_of_lt_of_le ((h.later r e).1.pos e hq) (h.v_le_u r q)⟩

lemma continuousOn_profile_on (h : S.Legal) (hG : GoodGroups S G) {b : ℝ} (hb : 0 < b) : ContinuousOn (fun q => profile S G q b) (On S) := by
  intro q hq
  refine ContinuousAt.continuousWithinAt ?_
  unfold profile
  refine tendsto_finsetSum _ fun g _ => ?_
  have c1 : ContinuousAt (fun q => ∑ r ∈ groupFails S G g, log (S.u r q)) q :=
    tendsto_finsetSum _ fun r hr => ((h.continuous_u r).continuousAt.log (hq.2 r (mem_filter.1 hr).2.2).ne').tendsto
  have c2 : ContinuousAt (fun q => groupJ S G g q b) q := by
    refine tendsto_finsetSum _ fun r _ => ?_
    exact (((h.continuousOn_J r).continuousAt (x := (q, b)) ((isOpen_univ.prod isOpen_Ioi).mem_nhds ⟨Set.mem_univ q, hb⟩)).comp
      (f := fun q : ℝ => (q, b)) (by fun_prop)).tendsto
  exact ((((continuousAt_const.mul c1).sub (continuousAt_const.mul (c2.log (hG.groupJ_pos h g hq.1 hb).ne'))).add continuousAt_const).sub
    continuousAt_const).tendsto

/-- A box of `q` and `b`, where a failure can be tied. -/
structure Box (S : Rows ι p) (G : ι → γ) (B : Set ℝ) (q₁ q₂ b₁ b₂ : ℝ) : Prop where
  q0 : 0 ≤ q₁
  q12 : q₁ ≤ q₂
  b0 : 0 < b₁
  best : ∀ q ∈ Set.Icc q₁ q₂, q ∈ On S → ∃ b ∈ Set.Icc b₁ b₂, b ∈ B ∧ ∀ b' ∈ B, profile S G q b' ≤ profile S G q b

variable {q₁ q₂ b₁ b₂ : ℝ} {B : Set ℝ}

/-- **Theorem 8 (3)** of repair.rst, where a failure can be tied: if `(b - 1) G` is above 0 over the box, `p` is highest at the upper end, ... -/
theorem cell_rises_ties (h : S.Legal) (hG : GoodGroups S G) (H : Box S G B q₁ q₂ b₁ b₂)
    (sign : ∀ q ∈ Set.Ioo q₁ q₂, ∀ b ∈ Set.Icc b₁ b₂, 0 < (b - 1) * growth S G q b) {q : ℝ} (hq : q ∈ Set.Icc q₁ q₂) (hqO : q ∈ On S) {b : ℝ}
    (hb : b ∈ B) : ∃ b' ∈ B, profile S G q b ≤ profile S G q₂ b' ∧ (q < q₂ → profile S G q b < profile S G q₂ b') := by
  obtain ⟨b', hb', hbB, hbest⟩ := H.best q hq hqO
  have hb0 : 0 < b' := H.b0.trans_le hb'.1
  have mono : StrictMonoOn (fun q => profile S G q b') (Set.Icc q q₂) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc _ _) ((continuousOn_profile_on h hG hb0).mono fun t ht => on_up h hqO ht.1) fun t ht => ?_
    rw [interior_Icc] at ht
    have ht0 : 0 < t := hqO.1.trans_lt ht.1
    rw [(profile_slope_repair h hG ht0 hb0 (on_up h hqO ht.1.le).2).deriv]
    exact sign t ⟨hq.1.trans_lt ht.1, ht.2⟩ b' hb'
  exact ⟨b', hbB, (hbest b hb).trans (mono.monotoneOn ⟨le_rfl, hq.2⟩ ⟨hq.2, le_rfl⟩ hq.2),
    fun hlt => (hbest b hb).trans_lt (mono ⟨le_rfl, hq.2⟩ ⟨hq.2, le_rfl⟩ hlt)⟩

/-- **Theorem 8 (3)** of repair.rst, where a failure can be tied: ... and if it is below 0, at the lower one, if no failure is at the age 0 there. -/
theorem cell_falls_ties (h : S.Legal) (hG : GoodGroups S G) (H : Box S G B q₁ q₂ b₁ b₂) (h1 : q₁ ∈ On S)
    (sign : ∀ q ∈ Set.Ioo q₁ q₂, ∀ b ∈ Set.Icc b₁ b₂, (b - 1) * growth S G q b < 0) {q : ℝ} (hq : q ∈ Set.Icc q₁ q₂) {b : ℝ} (hb : b ∈ B) :
    ∃ b' ∈ B, profile S G q b ≤ profile S G q₁ b' ∧ (q₁ < q → profile S G q b < profile S G q₁ b') := by
  obtain ⟨b', hb', hbB, hbest⟩ := H.best q hq (on_up h h1 hq.1)
  have hb0 : 0 < b' := H.b0.trans_le hb'.1
  have mono : StrictAntiOn (fun q => profile S G q b') (Set.Icc q₁ q₂) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc _ _) ((continuousOn_profile_on h hG hb0).mono fun t ht => on_up h h1 ht.1) fun t ht => ?_
    rw [interior_Icc] at ht
    have ht0 : 0 < t := h1.1.trans_lt ht.1
    rw [(profile_slope_repair h hG ht0 hb0 (on_up h h1 ht.1.le).2).deriv]
    exact sign t ht b' hb'
  have hend : q₁ ∈ Set.Icc q₁ q₂ := ⟨le_rfl, H.q12⟩
  exact ⟨b', hbB, (hbest b hb).trans (mono.antitoneOn hend hq hq.1), fun hlt => (hbest b hb).trans_lt (mono hend hq hlt)⟩

/-- **Theorem 8 (3)** of repair.rst, where a failure can be tied: without a sign, with `M` a bound of `|(b - 1) G|` over the box, and `q₀` a repair at which no
failure is at the age 0. -/
theorem cell_ceiling_ties [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) (H : Box S G B q₁ q₂ b₁ b₂) {M : ℝ}
    (hM : ∀ q ∈ Set.Ioo q₁ q₂, ∀ b ∈ Set.Icc b₁ b₂, |(b - 1) * growth S G q b| ≤ M) {q₀ b₀ : ℝ} (hq₀ : q₀ ∈ Set.Icc q₁ q₂) (hO : q₀ ∈ On S)
    (hb₀ : b₀ ∈ Set.Icc b₁ b₂) {q : ℝ} (hq : q ∈ Set.Icc q₁ q₂) (hqO : q ∈ On S) {b : ℝ} (hb : b ∈ B) :
    profile S G q b ≤ profile S G q₀ b₀ + |bend S G q₀ b₀| * (b₂ - b₁) + M * max (q₂ - q₀) (q₀ - q₁) := by
  obtain ⟨b', hb', hbB, hbest⟩ := H.best q hq hqO
  have hb0 : 0 < b' := H.b0.trans_le hb'.1
  have hb00 : 0 < b₀ := H.b0.trans_le hb₀.1
  -- along `q` at the shape `b'`
  have two : ∀ s t, s ∈ On S → s ∈ Set.Icc q₁ q₂ → t ∈ Set.Icc q₁ q₂ → s < t → |profile S G t b' - profile S G s b'| ≤ M * (t - s) :=
    fun s t hsO hs ht hst => by
      obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun q => profile S G q b') (fun q => (b' - 1) * growth S G q b') hst
        ((continuousOn_profile_on h hG hb0).mono fun x hx => on_up h hsO hx.1)
        fun x hx => profile_slope_repair h hG (hsO.1.trans_lt hx.1) hb0 (on_up h hsO hx.1.le).2
      have h1 := hM c ⟨hs.1.trans_lt hc.1, hc.2.trans_le ht.2⟩ b' hb'
      have hts : 0 < t - s := by linarith
      rw [eq_div_iff hts.ne'] at e
      rw [← e, abs_mul, abs_of_pos hts]
      exact mul_le_mul_of_nonneg_right h1 hts.le
  have M0 : q ≠ q₀ → 0 ≤ M := fun hne => by
    rcases lt_or_gt_of_ne hne with hlt | hlt
    · have := (abs_nonneg _).trans (two q q₀ hqO hq hq₀ hlt)
      exact nonneg_of_mul_nonneg_left this (by linarith)
    · have := (abs_nonneg _).trans (two q₀ q hO hq₀ hq hlt)
      exact nonneg_of_mul_nonneg_left this (by linarith)
  have h1 : profile S G q b' ≤ profile S G q₀ b' + M * max (q₂ - q₀) (q₀ - q₁) ∨ q = q₀ := by
    rcases lt_trichotomy q q₀ with hlt | heq | hlt
    · left
      have h2 := two q q₀ hqO hq hq₀ hlt
      have h3 : M * (q₀ - q) ≤ M * max (q₂ - q₀) (q₀ - q₁) := mul_le_mul_of_nonneg_left (le_max_of_le_right (by linarith [hq.1])) (M0 hlt.ne)
      linarith [neg_abs_le (profile S G q₀ b' - profile S G q b')]
    · exact Or.inr heq
    · left
      have h2 := two q₀ q hO hq₀ hq hlt
      have h3 : M * (q - q₀) ≤ M * max (q₂ - q₀) (q₀ - q₁) := mul_le_mul_of_nonneg_left (le_max_of_le_left (by linarith [hq.2])) (M0 hlt.ne')
      linarith [le_abs_self (profile S G q b' - profile S G q₀ b')]
  have h4 : profile S G q₀ b' ≤ profile S G q₀ b₀ + |bend S G q₀ b₀| * (b₂ - b₁) := by
    have h5 := profile_le_tangent h hG hO.1 hb00 hb0
    have h6 : bend S G q₀ b₀ * (b' - b₀) ≤ |bend S G q₀ b₀| * (b₂ - b₁) := (le_abs_self _).trans (by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (abs_le.2 ⟨by linarith [hb'.1, hb₀.2], by linarith [hb'.2, hb₀.1]⟩) (abs_nonneg _))
    linarith
  have h7 : 0 ≤ M * max (q₂ - q₀) (q₀ - q₁) := by
    rcases (H.q12).eq_or_lt with e | e
    · have e1 : q₀ = q₁ := le_antisymm (by rw [e]; exact hq₀.2) hq₀.1
      rw [e1, ← e, sub_self, max_self, mul_zero]
    · have : 0 ≤ M := (abs_nonneg _).trans (hM ((q₁ + q₂) / 2) ⟨by linarith, by linarith⟩ b' hb')
      exact mul_nonneg this (le_max_of_le_left (by linarith [hq₀.2]))
  rcases h1 with h1 | rfl
  · linarith [hbest b hb]
  · linarith [hbest b hb]

/-- **Theorem 8 (1)** of repair.rst, a failure's own `v' / u` over a cell: between the slope of the age at one end over the age at the other. -/
theorem cell_failure (h : S.Legal) {r : ι} (hq1 : 0 ≤ q₁) (hu : 0 < S.u r q₁) {q : ℝ} (hq : q ∈ Set.Icc q₁ q₂) :
    deriv (S.v r) q₁ / S.u r q₂ ≤ deriv (S.v r) q / S.u r q ∧ deriv (S.v r) q / S.u r q ≤ deriv (S.v r) q₂ / S.u r q₁ := by
  have hq0 := hq1.trans hq.1
  have hq2 := hq0.trans hq.2
  have m1 : S.u r q₁ ≤ S.u r q := add_le_add_left (h.v_mono r hq1 hq0 hq.1) _
  have m2 : S.u r q ≤ S.u r q₂ := add_le_add_left (h.v_mono r hq0 hq2 hq.2) _
  have hu' := hu.trans_le m1
  rcases Nat.eq_zero_or_pos (S.d r) with e | e
  · simp [deriv_v_first h e]
  · obtain ⟨v', h1, -, h2, -⟩ := RepairMeans.repair_ages_rise (h.later r e).1 e
    have e : ∀ q, deriv (S.v r) q = v' q := fun q => (h1 q).deriv
    have p : ∀ q, 0 ≤ q → 0 ≤ deriv (S.v r) q := fun q hq => deriv_v_nonneg h r hq
    constructor
    · exact div_le_div₀ (p q hq0) (by rw [e, e]; exact h2 hq1 hq0 hq.1) hu' m2
    · exact div_le_div₀ (p q₂ hq2) (by rw [e, e]; exact h2 hq0 hq2 hq.2) hu m1

#print axioms cell_rises_ties
#print axioms cell_falls_ties
#print axioms cell_ceiling_ties
#print axioms cell_failure

end Surpyval.RepairCellsTies
