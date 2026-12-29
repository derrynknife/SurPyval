import SurpyvalProofs.RepairProfile
import SurpyvalProofs.RepairMeans

/-!
# Imperfect repair: a fit in hand, cell by cell (`docs/proofs/repair.rst`, Lemma 5 and Theorem 8)

`profile_slope_repair` is the slope of `P` in the repair `q` at a shape that is held (Lemma 5 without the best shape: `RepairEnvelope`
has that). `cell_shape`, `cell_rises`, `cell_falls`, `cell_ceiling` and `cells_ceiling` are Theorem 8, parts 2 to 4, and `mean_le_of_bounds`,
`mean_ge_of_bounds` and `cell_rows` part 1.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairCells

open RepairAges RepairRows Rows GeneralBest RepairProfile RepairMeans

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : Rows ι p} {G : ι → γ}

/-! ## The slope in the repair -/

omit [Fintype ι] in
lemma hasDeriv_v (h : S.Legal) (r : ι) (q : ℝ) : HasDerivAt (S.v r) (deriv (S.v r) q) q := by
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · rw [funext (h.start r h0).2, deriv_const]; exact hasDerivAt_const q 0
  · obtain ⟨v', v'', h1, -⟩ := (h.later r h0).1.repair_age_slopes
    rw [(h1 q).deriv]; exact h1 q

omit [Fintype ι] in
lemma deriv_v_first (h : S.Legal) {r : ι} (h0 : S.d r = 0) (q : ℝ) : deriv (S.v r) q = 0 := by
  rw [funext (h.start r h0).2, deriv_const]

omit [Fintype ι] in
lemma deriv_v_nonneg (h : S.Legal) (r : ι) {q : ℝ} (hq : 0 ≤ q) : 0 ≤ deriv (S.v r) q := by
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · rw [deriv_v_first h h0]
  · obtain ⟨v', v'', h1, -, h3⟩ := (h.later r h0).1.repair_age_slopes
    rw [(h1 q).deriv]; exact (h3 q hq).1

omit [Fintype ι] in
/-- What one row's integral gains with `q`, in both of the page's forms. -/
lemma hasDeriv_J (h : S.Legal) (r : ι) {q b : ℝ} (hq : 0 < q) (hb : 0 < b) :
    HasDerivAt (fun q => S.J r q b) ((b - 1) * (deriv (S.v r) q * ∫ t in S.v r q..S.u r q, 1 / t * t ^ (b - 1))) q := by
  rcases Nat.eq_zero_or_pos (S.d r) with h0 | h0
  · rw [deriv_v_first h h0, zero_mul, mul_zero]
    have : (fun q => S.J r q b) = fun _ => S.J r 0 b := funext fun q => by
      rw [Rows.J, Rows.J, Rows.u, Rows.u, (h.start r h0).2, (h.start r h0).2]
    rw [this]; exact hasDerivAt_const _ _
  · have hv : 0 < S.v r q := (h.later r h0).1.pos h0 hq
    have hu : 0 < S.u r q := hv.trans_le (h.v_le_u r q)
    have d := hasDeriv_v h r q
    have du : HasDerivAt (S.u r) (deriv (S.v r) q) q := d.add_const _
    have key := ((du.rpow_const (p := b) (Or.inl hu.ne')).sub (d.rpow_const (p := b) (Or.inl hv.ne'))).div_const b
    refine key.congr_deriv ?_
    have e : ∫ t in S.v r q..S.u r q, 1 / t * t ^ (b - 1) = ∫ t in S.v r q..S.u r q, t ^ (b - 2) := by
      refine intervalIntegral.integral_congr fun t ht => ?_
      rw [Set.uIcc_of_le (h.v_le_u r q)] at ht
      have ht0 : 0 < t := hv.trans_le ht.1
      show 1 / t * t ^ (b - 1) = t ^ (b - 2)
      rw [show b - 2 = (b - 1) - 1 by ring, rpow_sub_one ht0.ne' (b - 1)]; ring
    rw [e]
    rcases eq_or_ne b 1 with rfl | h1
    · simp
    · rw [integral_rpow (Or.inr ⟨fun e => h1 (by linarith), ?_⟩)]
      · have h2 : b - 1 ≠ 0 := sub_ne_zero.2 h1
        rw [show b - 2 + 1 = b - 1 by ring]
        field_simp
      · rw [Set.uIcc_of_le (h.v_le_u r q)]; exact fun h3 => absurd h3.1 (not_le.2 hv)

/-- `E [v' / t]` of the page, for one group. -/
noncomputable def meanGrowth (S : Rows ι p) (G : ι → γ) (g : γ) (q b : ℝ) : ℝ :=
  (∑ r with G r = g, deriv (S.v r) q * ∫ t in S.v r q..S.u r q, 1 / t * t ^ (b - 1)) / groupJ S G g q b

/-- `G` of the page's Lemma 5. -/
noncomputable def growth (S : Rows ι p) (G : ι → γ) (q b : ℝ) : ℝ :=
  ∑ g, (∑ r ∈ groupFails S G g, deriv (S.v r) q / S.u r q - #(groupFails S G g) * meanGrowth S G g q b)

/-- **Lemma 5** of repair.rst, at a shape that is held: the slope of `P` in the repair is `(b - 1) G`. -/
theorem profile_slope_repair (h : S.Legal) (hG : GoodGroups S G) {q b : ℝ} (hq : 0 < q) (hb : 0 < b)
    (hu : ∀ r, S.fail r = true → 0 < S.u r q) : HasDerivAt (fun q => profile S G q b) ((b - 1) * growth S G q b) q := by
  have each : ∀ g, HasDerivAt (fun q => groupTerm S G g q b)
      ((b - 1) * (∑ r ∈ groupFails S G g, deriv (S.v r) q / S.u r q - #(groupFails S G g) * meanGrowth S G g q b)) q := fun g => by
    have h1 : HasDerivAt (fun q => ∑ r ∈ groupFails S G g, log (S.u r q)) (∑ r ∈ groupFails S G g, deriv (S.v r) q / S.u r q) q :=
      HasDerivAt.fun_sum fun r hr => ((hasDeriv_v h r q).add_const (S.x r)).log (hu r (mem_filter.1 hr).2.2).ne'
    have h2 : HasDerivAt (fun q => groupJ S G g q b)
        (∑ r with G r = g, (b - 1) * (deriv (S.v r) q * ∫ t in S.v r q..S.u r q, 1 / t * t ^ (b - 1))) q :=
      HasDerivAt.fun_sum fun r _ => hasDeriv_J h r hq hb
    have h3 := (((h1.const_mul (b - 1)).sub ((h2.log (hG.groupJ_pos h g hq.le hb).ne').const_mul (#(groupFails S G g) : ℝ))).add_const
      (#(groupFails S G g) * log #(groupFails S G g) : ℝ)).sub_const (#(groupFails S G g) : ℝ)
    refine h3.congr_deriv ?_
    rw [meanGrowth, ← mul_sum]
    ring
  rw [growth, mul_sum]
  exact HasDerivAt.fun_sum fun g _ => each g

/-- The slope of `P` in the shape. -/
noncomputable def bend (S : Rows ι p) (G : ι → γ) (q b : ℝ) : ℝ :=
  ∑ g, (∑ r ∈ groupFails S G g, log (S.u r q) - #(groupFails S G g) * meanLog S G g q b)

lemma continuousOn_profile (h : S.Legal) (hG : GoodGroups S G) (hu : ∀ r, S.fail r = true → 0 < S.x r) {b : ℝ} (hb : 0 < b) :
    ContinuousOn (fun q => profile S G q b) (Set.Ici 0) := by
  refine continuousOn_finsetSum _ fun g _ => ?_
  unfold groupTerm
  have h1 : ContinuousOn (fun q => ∑ r ∈ groupFails S G g, log (S.u r q)) (Set.Ici 0) :=
    continuousOn_finsetSum _ fun r hr => (h.continuous_u r).continuousOn.log fun q hq => (h.u_pos (hu r (mem_filter.1 hr).2.2) hq).ne'
  have h2 : ContinuousOn (fun q => groupJ S G g q b) (Set.Ici 0) := continuousOn_finsetSum _ fun r _ =>
    (h.continuousOn_J r).comp (f := fun q : ℝ => (q, b)) (by fun_prop) fun q _ => ⟨Set.mem_univ _, hb⟩
  exact (((continuousOn_const.mul h1).sub (continuousOn_const.mul (h2.log fun q hq => (hG.groupJ_pos h g hq hb).ne'))).add
    continuousOn_const).sub continuousOn_const

/-! ## Theorem 8, parts 2 to 4 -/

/-- **Theorem 8 (2)** of repair.rst: if the slope of `P` in the shape is above 0 at `b₁` and below 0 at `b₂`, the best shape is between them. -/
theorem cell_shape [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) {q b₁ b₂ : ℝ} (hq : 0 ≤ q) (h1 : 0 < b₁) (h12 : b₁ < b₂)
    (low : 0 < bend S G q b₁) (high : bend S G q b₂ < 0) :
    ∃ b ∈ Set.Ioo b₁ b₂, ∀ b', 0 < b' → profile S G q b' ≤ profile S G q b := by
  have slope : ∀ b, 0 < b → HasDerivAt (profile S G q) (bend S G q b) b := fun b hb => (profile_slope h hG hq hb).1
  have hc : ContinuousOn (bend S G q) (Set.Icc b₁ b₂) := fun b hb =>
    ((profile_slope h hG hq (h1.trans_le hb.1)).2.1.continuousAt).continuousWithinAt
  obtain ⟨b, hb, h0⟩ := intermediate_value_Ioo' h12.le hc ⟨high, low⟩
  have hb0 : 0 < b := h1.trans hb.1
  refine ⟨b, hb, fun b' hb' => ?_⟩
  exact ((highest_iff_slope isOpen_Ioi (profile_strictConcave h hG hq) (fun b hb => slope b hb) hb0).2 h0).2 b' hb'

/-- A box of `q` and `b` for Theorem 8: the shapes are above 0 and hold the best one for each repair. `B` are the shapes that the life can
have: all above 0 for a Weibull, and `{2}` for a Rayleigh, whose shape is known (`b₁ = b₂ = 2`, the remark at Theorem 11). -/
structure Box (S : Rows ι p) (G : ι → γ) (B : Set ℝ) (q₁ q₂ b₁ b₂ : ℝ) : Prop where
  q0 : 0 ≤ q₁
  q12 : q₁ ≤ q₂
  b0 : 0 < b₁
  /-- as `cell_shape` has it -/
  best : ∀ q ∈ Set.Icc q₁ q₂, ∃ b ∈ Set.Icc b₁ b₂, b ∈ B ∧ ∀ b' ∈ B, profile S G q b' ≤ profile S G q b

variable {q₁ q₂ b₁ b₂ : ℝ} {B : Set ℝ}

/-- **Theorem 8 (3)** of repair.rst: if `(b - 1) G` is above 0 over the box, the best over the shapes is highest at the upper end, ... -/
theorem cell_rises (h : S.Legal) (hG : GoodGroups S G) (hu : ∀ r, S.fail r = true → 0 < S.x r) (H : Box S G B q₁ q₂ b₁ b₂)
    (sign : ∀ q ∈ Set.Ioo q₁ q₂, ∀ b ∈ Set.Icc b₁ b₂, 0 < (b - 1) * growth S G q b) {q : ℝ} (hq : q ∈ Set.Icc q₁ q₂) {b : ℝ} (hb : b ∈ B) :
    ∃ b' ∈ B, profile S G q b ≤ profile S G q₂ b' ∧ (q < q₂ → profile S G q b < profile S G q₂ b') := by
  obtain ⟨b', hb', hbB, hbest⟩ := H.best q hq
  have hb0 : 0 < b' := H.b0.trans_le hb'.1
  have mono : StrictMonoOn (fun q => profile S G q b') (Set.Icc q₁ q₂) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc _ _) ((continuousOn_profile h hG hu hb0).mono fun q hq => H.q0.trans hq.1) fun q hq => ?_
    rw [interior_Icc] at hq
    have hq0 : 0 < q := H.q0.trans_lt hq.1
    rw [(profile_slope_repair h hG hq0 hb0 fun r hr => h.u_pos (hu r hr) hq0.le).deriv]
    exact sign q hq b' hb'
  have hend : q₂ ∈ Set.Icc q₁ q₂ := ⟨H.q12, le_rfl⟩
  exact ⟨b', hbB, (hbest b hb).trans (mono.monotoneOn hq hend hq.2), fun hlt => (hbest b hb).trans_lt (mono hq hend hlt)⟩

/-- **Theorem 8 (3)** of repair.rst: ... and if it is below 0, at the lower one. -/
theorem cell_falls (h : S.Legal) (hG : GoodGroups S G) (hu : ∀ r, S.fail r = true → 0 < S.x r) (H : Box S G B q₁ q₂ b₁ b₂)
    (sign : ∀ q ∈ Set.Ioo q₁ q₂, ∀ b ∈ Set.Icc b₁ b₂, (b - 1) * growth S G q b < 0) {q : ℝ} (hq : q ∈ Set.Icc q₁ q₂) {b : ℝ} (hb : b ∈ B) :
    ∃ b' ∈ B, profile S G q b ≤ profile S G q₁ b' ∧ (q₁ < q → profile S G q b < profile S G q₁ b') := by
  obtain ⟨b', hb', hbB, hbest⟩ := H.best q hq
  have hb0 : 0 < b' := H.b0.trans_le hb'.1
  have mono : StrictAntiOn (fun q => profile S G q b') (Set.Icc q₁ q₂) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc _ _) ((continuousOn_profile h hG hu hb0).mono fun q hq => H.q0.trans hq.1) fun q hq => ?_
    rw [interior_Icc] at hq
    have hq0 : 0 < q := H.q0.trans_lt hq.1
    rw [(profile_slope_repair h hG hq0 hb0 fun r hr => h.u_pos (hu r hr) hq0.le).deriv]
    exact sign q hq b' hb'
  have hend : q₁ ∈ Set.Icc q₁ q₂ := ⟨le_rfl, H.q12⟩
  exact ⟨b', hbB, (hbest b hb).trans (mono.antitoneOn hend hq hq.1), fun hlt => (hbest b hb).trans_lt (mono hend hq hlt)⟩

/-- **Theorem 8 (3)** of repair.rst: without a sign, with `M` a bound of `|(b - 1) G|` over the box, nothing in the cell is above
`P(q₀, b₀) + |∂_b P(q₀, b₀)| (b₂ - b₁) + M max (q₂ - q₀, q₀ - q₁)`. -/
theorem cell_ceiling [Nonempty γ] (h : S.Legal) (hG : GoodGroups S G) (hu : ∀ r, S.fail r = true → 0 < S.x r) (H : Box S G B q₁ q₂ b₁ b₂)
    {M : ℝ} (hM : ∀ q ∈ Set.Ioo q₁ q₂, ∀ b ∈ Set.Icc b₁ b₂, |(b - 1) * growth S G q b| ≤ M) {q₀ b₀ : ℝ} (hq₀ : q₀ ∈ Set.Icc q₁ q₂)
    (hb₀ : b₀ ∈ Set.Icc b₁ b₂) {q : ℝ} (hq : q ∈ Set.Icc q₁ q₂) {b : ℝ} (hb : b ∈ B) :
    profile S G q b ≤ profile S G q₀ b₀ + |bend S G q₀ b₀| * (b₂ - b₁) + M * max (q₂ - q₀) (q₀ - q₁) := by
  obtain ⟨b', hb', hbB, hbest⟩ := H.best q hq
  have hb0 : 0 < b' := H.b0.trans_le hb'.1
  have hb00 : 0 < b₀ := H.b0.trans_le hb₀.1
  -- along `q` at the shape `b'`
  have h1 : profile S G q b' ≤ profile S G q₀ b' + M * max (q₂ - q₀) (q₀ - q₁) := by
    rcases eq_or_ne q q₀ with rfl | hne
    · have h2 : 0 ≤ M * max (q₂ - q) (q - q₁) := by
        rcases (H.q12).eq_or_lt with h3 | h3
        · have : max (q₂ - q) (q - q₁) = 0 := by
            have := hq.1; have := hq.2
            rw [show q₂ - q = 0 by linarith, show q - q₁ = 0 by linarith, max_self]
          rw [this, mul_zero]
        · have := (abs_nonneg _).trans (hM ((q₁ + q₂) / 2) ⟨by linarith, by linarith⟩ b' hb')
          exact mul_nonneg this ((sub_nonneg.2 hq.2).trans (le_max_left _ _))
      linarith
    · have cont := (continuousOn_profile h hG hu hb0).mono fun q (hq : q ∈ Set.Icc q₁ q₂) => H.q0.trans hq.1
      have slope : ∀ q ∈ Set.Ioo q₁ q₂, HasDerivAt (fun q => profile S G q b') ((b' - 1) * growth S G q b') q := fun q hq => by
        have hq0 : 0 < q := H.q0.trans_lt hq.1
        exact profile_slope_repair h hG hq0 hb0 fun r hr => h.u_pos (hu r hr) hq0.le
      have two : ∀ s t, s ∈ Set.Icc q₁ q₂ → t ∈ Set.Icc q₁ q₂ → s < t → |profile S G t b' - profile S G s b'| ≤ M * (t - s) :=
        fun s t hs ht hst => by
          obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun q => profile S G q b') (fun q => (b' - 1) * growth S G q b') hst
            (cont.mono (Set.Icc_subset_Icc hs.1 ht.2)) fun q hq => slope q ⟨hs.1.trans_lt hq.1, hq.2.trans_le ht.2⟩
          have h4 := hM c ⟨hs.1.trans_lt hc.1, hc.2.trans_le ht.2⟩ b' hb'
          have h5 : 0 < t - s := sub_pos.2 hst
          rw [e, abs_div, abs_of_pos h5, div_le_iff₀ h5] at h4
          exact h4
      have hM0 : 0 ≤ M := by
        have h3 : q₁ < q₂ := by
          rcases lt_or_gt_of_ne hne with h | h
          · exact hq.1.trans_lt (h.trans_le hq₀.2)
          · exact hq₀.1.trans_lt (h.trans_le hq.2)
        exact (abs_nonneg _).trans (hM ((q₁ + q₂) / 2) ⟨by linarith, by linarith⟩ b' hb')
      rcases lt_or_gt_of_ne hne with hlt | hlt
      · have h4 := two q q₀ hq hq₀ hlt
        have h5 : M * (q₀ - q) ≤ M * max (q₂ - q₀) (q₀ - q₁) :=
          mul_le_mul_of_nonneg_left (le_trans (by linarith [hq.1]) (le_max_right _ _)) hM0
        linarith [neg_abs_le (profile S G q₀ b' - profile S G q b')]
      · have h4 := two q₀ q hq₀ hq hlt
        have h5 : M * (q - q₀) ≤ M * max (q₂ - q₀) (q₀ - q₁) :=
          mul_le_mul_of_nonneg_left (le_trans (by linarith [hq.2]) (le_max_left _ _)) hM0
        linarith [le_abs_self (profile S G q b' - profile S G q₀ b')]
  -- along the shape at `q₀`
  have h2 : profile S G q₀ b' ≤ profile S G q₀ b₀ + |bend S G q₀ b₀| * (b₂ - b₁) := by
    have hq00 : 0 ≤ q₀ := H.q0.trans hq₀.1
    have line : HasDerivAt (fun t : ℝ => profile S G q₀ (b₀ + t • (b' - b₀))) (bend S G q₀ b₀ * (b' - b₀)) 0 := by
      have h3 : HasDerivAt (fun t : ℝ => b₀ + t • (b' - b₀)) (b' - b₀) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (b' - b₀)).const_add b₀
      have h4 := (profile_slope h hG hq00 hb00).1
      have h5 : HasDerivAt (profile S G q₀) (bend S G q₀ b₀) (b₀ + (0 : ℝ) • (b' - b₀)) := by
        rw [zero_smul, add_zero]; exact h4
      exact h5.comp (0 : ℝ) h3
    have h3 := le_tangent (profile_strictConcave h hG hq00).concaveOn (x := b₀) (y := b') hb00 hb0 line
    have h4 : bend S G q₀ b₀ * (b' - b₀) ≤ |bend S G q₀ b₀| * (b₂ - b₁) :=
      (le_abs_self _).trans (by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left (abs_le.2 ⟨by linarith [hb'.1, hb₀.2], by linarith [hb'.2, hb₀.1]⟩) (abs_nonneg _))
    linarith
  linarith [hbest b hb]

/-- **Theorem 8 (4)** of repair.rst: cells `[c i, c (i + 1)]` cover `[0, Q]`. In each, `f` is nowhere above `V`, or nowhere above what it
has at the upper end (`up`), or at the lower one (`down`). If `V` is no less than the best at each end that both neighbours, or the one there
is, rise to, `f` is nowhere above `V`. (`f q b` is `P`, and `b` any shape of `B`.) -/
theorem cells_ceiling {f : ℝ → ℝ → ℝ} {n : ℕ} {c : ℕ → ℝ} {V : ℝ} {up down : ℕ → Prop}
    (cell : ∀ i < n, (∀ q ∈ Set.Icc (c i) (c (i + 1)), ∀ b ∈ B, f q b ≤ V) ∨
      (up i ∧ ∀ q ∈ Set.Icc (c i) (c (i + 1)), ∀ b ∈ B, ∃ b' ∈ B, f q b ≤ f (c (i + 1)) b') ∨
      (down i ∧ ∀ q ∈ Set.Icc (c i) (c (i + 1)), ∀ b ∈ B, ∃ b' ∈ B, f q b ≤ f (c i) b'))
    (order : ∀ i < n, c i ≤ c (i + 1))
    (ends : ∀ i ≤ n, (∀ j, j + 1 = i → up j) → (i < n → down i) → ∀ b ∈ B, f (c i) b ≤ V) {q : ℝ}
    (hq : ∃ i < n, q ∈ Set.Icc (c i) (c (i + 1))) {b : ℝ} (hb : b ∈ B) : f q b ≤ V := by
  -- from a cell that rises go up, to one that does not
  have goUp : ∀ k i, i + k = n → 0 < i → up (i - 1) → ∀ b ∈ B, f (c i) b ≤ V := by
    intro k
    induction k with
    | zero =>
      intro i hi h0 hup b hb
      exact ends i (by omega) (fun j hj => by rwa [show i - 1 = j by omega] at hup) (fun hlt => by omega) b hb
    | succ k ih =>
      intro i hi h0 hup b hb
      have mem : c i ∈ Set.Icc (c i) (c (i + 1)) := ⟨le_rfl, order i (by omega)⟩
      rcases cell i (by omega) with h1 | ⟨h1, h2⟩ | ⟨h1, -⟩
      · exact h1 _ mem b hb
      · obtain ⟨b', hb', h3⟩ := h2 _ mem b hb
        exact h3.trans (ih (i + 1) (by omega) (by omega) (by simpa using h1) b' hb')
      · exact ends i (by omega) (fun j hj => by rwa [show i - 1 = j by omega] at hup) (fun _ => h1) b hb
  have goDown : ∀ i < n, down i → ∀ b ∈ B, f (c i) b ≤ V := by
    intro i
    induction i with
    | zero => intro hi hd b hb; exact ends 0 (by omega) (fun j hj => by omega) (fun _ => hd) b hb
    | succ i ih =>
      intro hi hd b hb
      have mem : c (i + 1) ∈ Set.Icc (c i) (c (i + 1)) := ⟨order i (by omega), le_rfl⟩
      rcases cell i (by omega) with h1 | ⟨h1, -⟩ | ⟨h1, h2⟩
      · exact h1 _ mem b hb
      · exact ends (i + 1) (by omega) (fun j hj => by rwa [show j = i by omega]) (fun _ => hd) b hb
      · obtain ⟨b', hb', h3⟩ := h2 _ mem b hb
        exact h3.trans (ih (by omega) h1 b' hb')
  obtain ⟨i, hi, hqi⟩ := hq
  rcases cell i hi with h1 | ⟨h1, h2⟩ | ⟨h1, h2⟩
  · exact h1 q hqi b hb
  · obtain ⟨b', hb', h3⟩ := h2 q hqi b hb
    exact h3.trans (goUp (n - (i + 1)) (i + 1) (by omega) (by omega) (by simpa using h1) b' hb')
  · obtain ⟨b', hb', h3⟩ := h2 q hqi b hb
    exact h3.trans (goDown i hi h1 b' hb')

/-! ## Theorem 8, part 1 -/

/-- **Theorem 8 (1)** of repair.rst: a mean over rows with weights between `J⁻` and `J⁺` and values of at most `f⁺`: with any number `m`, it is
at most `m` and the page's quotient, whose sum below is the lower one if what is above is not below 0, else the higher. -/
theorem mean_le_of_bounds {κ : Type*} (s : Finset κ) {J f lo hi top : κ → ℝ} (hJ : ∀ r ∈ s, lo r ≤ J r ∧ J r ≤ hi r)
    (hlo : ∀ r ∈ s, 0 ≤ lo r) (hf : ∀ r ∈ s, f r ≤ top r) (hpos : 0 < ∑ r ∈ s, lo r) (m : ℝ) :
    (∑ r ∈ s, J r * f r) / (∑ r ∈ s, J r) - m ≤ (∑ r ∈ s, (hi r * max (top r - m) 0 - lo r * max (m - top r) 0)) /
      (if 0 ≤ ∑ r ∈ s, (hi r * max (top r - m) 0 - lo r * max (m - top r) 0) then ∑ r ∈ s, lo r else ∑ r ∈ s, hi r) := by
  have hW : ∑ r ∈ s, lo r ≤ ∑ r ∈ s, J r := sum_le_sum fun r hr => (hJ r hr).1
  have hW2 : ∑ r ∈ s, J r ≤ ∑ r ∈ s, hi r := sum_le_sum fun r hr => (hJ r hr).2
  have hW0 : 0 < ∑ r ∈ s, J r := hpos.trans_le hW
  set A := ∑ r ∈ s, (hi r * max (top r - m) 0 - lo r * max (m - top r) 0)
  have h1 : (∑ r ∈ s, J r * f r) - m * ∑ r ∈ s, J r ≤ A := by
    rw [mul_sum, ← sum_sub_distrib]
    refine sum_le_sum fun r hr => ?_
    have hj0 : 0 ≤ J r := (hlo r hr).trans (hJ r hr).1
    have h2 : J r * f r - m * J r ≤ J r * (top r - m) := by
      have := mul_le_mul_of_nonneg_left (hf r hr) hj0
      linarith
    refine h2.trans ?_
    rcases le_total m (top r) with h3 | h3
    · rw [max_eq_left (sub_nonneg.2 h3), max_eq_right (sub_nonpos.2 h3), mul_zero, sub_zero]
      exact mul_le_mul_of_nonneg_right (hJ r hr).2 (sub_nonneg.2 h3)
    · rw [max_eq_right (sub_nonpos.2 h3), max_eq_left (sub_nonneg.2 h3), mul_zero, zero_sub]
      have := mul_le_mul_of_nonneg_right (hJ r hr).1 (sub_nonneg.2 h3)
      linarith
  have e : (∑ r ∈ s, J r * f r) / (∑ r ∈ s, J r) - m = ((∑ r ∈ s, J r * f r) - m * ∑ r ∈ s, J r) / ∑ r ∈ s, J r := by field_simp
  rw [e]
  refine (div_le_div_of_nonneg_right h1 hW0.le).trans ?_
  split_ifs with h3
  · exact div_le_div_of_nonneg_left h3 hpos hW
  · rw [div_le_div_iff₀ hW0 (hW0.trans_le hW2)]
    exact mul_le_mul_of_nonpos_left hW2 (not_le.1 h3).le

/-- **Theorem 8 (1)** of repair.rst: ... "and in the same way from below". -/
theorem mean_ge_of_bounds {κ : Type*} (s : Finset κ) {J f lo hi bot : κ → ℝ} (hJ : ∀ r ∈ s, lo r ≤ J r ∧ J r ≤ hi r)
    (hlo : ∀ r ∈ s, 0 ≤ lo r) (hf : ∀ r ∈ s, bot r ≤ f r) (hpos : 0 < ∑ r ∈ s, lo r) (m : ℝ) :
    m - (∑ r ∈ s, J r * f r) / (∑ r ∈ s, J r) ≤ (∑ r ∈ s, (hi r * max (m - bot r) 0 - lo r * max (bot r - m) 0)) /
      (if 0 ≤ ∑ r ∈ s, (hi r * max (m - bot r) 0 - lo r * max (bot r - m) 0) then ∑ r ∈ s, lo r else ∑ r ∈ s, hi r) := by
  have := mean_le_of_bounds s (f := fun r => -f r) (top := fun r => -bot r) hJ hlo (fun r hr => neg_le_neg (hf r hr)) hpos (-m)
  simp only [mul_neg, sum_neg_distrib, neg_div, sub_neg_eq_add, neg_add_eq_sub] at this
  exact this

omit [Fintype ι] in
/-- What a function that moves one way with `v`, up or down, does between two ages. -/
lemma between_ends {φ : ℝ → ℝ} {v₁ v v₂ : ℝ} (h : MonotoneOn φ (Set.Icc v₁ v₂) ∨ AntitoneOn φ (Set.Icc v₁ v₂)) (h1 : v₁ ≤ v) (h2 : v ≤ v₂) :
    min (φ v₁) (φ v₂) ≤ φ v ∧ φ v ≤ max (φ v₁) (φ v₂) := by
  have m : v ∈ Set.Icc v₁ v₂ := ⟨h1, h2⟩
  have m1 : v₁ ∈ Set.Icc v₁ v₂ := ⟨le_rfl, h1.trans h2⟩
  have m2 : v₂ ∈ Set.Icc v₁ v₂ := ⟨h1.trans h2, le_rfl⟩
  rcases h with h | h
  · exact ⟨(min_le_left _ _).trans (h m1 m h1), (h m m2 h2).trans (le_max_right _ _)⟩
  · exact ⟨(min_le_right _ _).trans (h m m2 h2), (h m1 m h1).trans (le_max_left _ _)⟩

lemma J_eq_mass (r : ι) (q : ℝ) {b : ℝ} (hb : 0 < b) : S.J r q b = mass (S.v r q) (S.v r q + S.x r) b := Rows.Legal.J_eq_integral r q hb

/-- **Theorem 8 (1)** of repair.rst, the row's weight: over a box, and over `T ^ b` with a `T` that no age of the box passes, it is between
what it has at the ends of the box. -/
theorem cell_weight (h : S.Legal) (r : ι) (hq1 : 0 ≤ q₁) (hb1 : 0 < b₁) {T : ℝ} (hT0 : 0 < T) (hT : S.u r q₂ ≤ T) {q b : ℝ}
    (hq : q ∈ Set.Icc q₁ q₂) (hb : b ∈ Set.Icc b₁ b₂) :
    T ^ (-b₂) * min (S.J r q₁ b₂) (S.J r q₂ b₂) ≤ T ^ (-b) * S.J r q b ∧
      T ^ (-b) * S.J r q b ≤ T ^ (-b₁) * max (S.J r q₁ b₁) (S.J r q₂ b₁) := by
  have hb0 : 0 < b := hb1.trans_le hb.1
  have hb2 : 0 < b₂ := hb0.trans_le hb.2
  have hx := h.x_nonneg r
  have hq0 : 0 ≤ q := hq1.trans hq.1
  have hv1 := h.v_nonneg r hq1
  have hv := h.v_nonneg r hq0
  have m1 : S.v r q₁ ≤ S.v r q := h.v_mono r hq1 hq0 hq.1
  have m2 : S.v r q ≤ S.v r q₂ := h.v_mono r hq0 (hq0.trans hq.2) hq.2
  have huT : S.v r q + S.x r ≤ T := le_trans (by rw [Rows.u]; linarith) hT
  have one : ∀ b, 0 < b → MonotoneOn (fun v => mass v (v + S.x r) b) (Set.Icc (S.v r q₁) (S.v r q₂)) ∨
      AntitoneOn (fun v => mass v (v + S.x r) b) (Set.Icc (S.v r q₁) (S.v r q₂)) := fun b hb => by
    rcases le_total 1 b with h1 | h1
    · exact Or.inl fun s hs t _ hst => repair_mass_rises_age (hv1.trans hs.1) hst hx h1
    · exact Or.inr fun s hs t _ hst => repair_mass_falls_age (hv1.trans hs.1) hst hx hb h1
  rw [J_eq_mass r q hb0, J_eq_mass r q₁ hb2, J_eq_mass r q₂ hb2, J_eq_mass r q₁ hb1, J_eq_mass r q₂ hb1]
  exact ⟨(mul_le_mul_of_nonneg_left (between_ends (one b₂ hb2) m1 m2).1 (rpow_nonneg hT0.le _)).trans
      (repair_mass_falls_shape hv (by linarith) huT hT0 hb0 hb.2),
    (repair_mass_falls_shape hv (by linarith) huT hT0 hb1 hb.1).trans
      (mul_le_mul_of_nonneg_left (between_ends (one b₁ hb1) m1 m2).2 (rpow_nonneg hT0.le _))⟩

/-- **Theorem 8 (1)** of repair.rst, a row's mean of `log (T / t)`: it is between those at `(q₂, b₂)` and `(q₁, b₁)`. -/
theorem cell_log (h : S.Legal) (r : ι) (hx : 0 < S.x r) (hq1 : 0 ≤ q₁) (hb1 : 0 < b₁) {T : ℝ} (hT0 : 0 < T) {q b : ℝ}
    (hq : q ∈ Set.Icc q₁ q₂) (hb : b ∈ Set.Icc b₁ b₂) :
    mean (fun t => log (T / t)) (S.v r q₂) (S.u r q₂) b₂ ≤ mean (fun t => log (T / t)) (S.v r q) (S.u r q) b ∧
      mean (fun t => log (T / t)) (S.v r q) (S.u r q) b ≤ mean (fun t => log (T / t)) (S.v r q₁) (S.u r q₁) b₁ := by
  have hb0 : 0 < b := hb1.trans_le hb.1
  have hq0 : 0 ≤ q := hq1.trans hq.1
  have m1 : S.v r q₁ ≤ S.v r q := h.v_mono r hq1 hq0 hq.1
  have m2 : S.v r q ≤ S.v r q₂ := h.v_mono r hq0 (hq0.trans hq.2) hq.2
  have hv1 := h.v_nonneg r hq1
  have hv := h.v_nonneg r hq0
  have fall : ∀ v u, 0 ≤ v → v ≤ u → Falls (fun t => log (T / t)) v u := fun v u h1 h2 => .of_log T h1 h2 hT0
  simp only [Rows.u]
  exact ⟨(repair_mean_falls_shape (hv.trans m2) (by linarith) hb0 hb.2 (fall _ _ (hv.trans m2) (by linarith))).trans
      (repair_mean_falls_age hv m2 hx hb0 (fall _ _ hv (by linarith))),
    (repair_mean_falls_age hv1 m1 hx hb0 (fall _ _ hv1 (by linarith))).trans
      (repair_mean_falls_shape hv1 (by linarith) hb1 hb.1 (fall _ _ hv1 (by linarith)))⟩

/-- **Theorem 8 (1)** of repair.rst, a later row's mean of `v' / t`: it is between the slope of the age at one end times the mean of `1 / t`
at the other. -/
theorem cell_growth (h : S.Legal) {r : ι} (hd : 0 < S.d r) (hx : 0 < S.x r) (hq1 : 0 < q₁) (hb1 : 0 < b₁) {q b : ℝ}
    (hq : q ∈ Set.Icc q₁ q₂) (hb : b ∈ Set.Icc b₁ b₂) :
    deriv (S.v r) q₁ * mean (fun t => 1 / t) (S.v r q₂) (S.u r q₂) b₂ ≤ deriv (S.v r) q * mean (fun t => 1 / t) (S.v r q) (S.u r q) b ∧
      deriv (S.v r) q * mean (fun t => 1 / t) (S.v r q) (S.u r q) b ≤
        deriv (S.v r) q₂ * mean (fun t => 1 / t) (S.v r q₁) (S.u r q₁) b₁ := by
  have hb0 : 0 < b := hb1.trans_le hb.1
  have hb2 : 0 < b₂ := hb0.trans_le hb.2
  have hq0 : 0 < q := hq1.trans_le hq.1
  have hq2 : 0 < q₂ := hq0.trans_le hq.2
  have A := (h.later r hd).1
  have m1 : S.v r q₁ ≤ S.v r q := h.v_mono r hq1.le hq0.le hq.1
  have m2 : S.v r q ≤ S.v r q₂ := h.v_mono r hq0.le hq2.le hq.2
  have hv1 := A.pos hd hq1
  have hv := A.pos hd hq0
  have hv2 := A.pos hd hq2
  obtain ⟨v', h1, -, h2, -⟩ := repair_ages_rise A hd
  have e : ∀ q, deriv (S.v r) q = v' q := fun q => (h1 q).deriv
  have fall : ∀ v u, 0 < v → v ≤ u → Falls (fun t : ℝ => 1 / t) v u := fun v u h1 h2 => .of_antitone (one_div_falls h1) h2
  have pos : ∀ q b, 0 < q → 0 < b → 0 ≤ mean (fun t => 1 / t) (S.v r q) (S.v r q + S.x r) b := fun q b h3 h4 => by
    have hvq := A.pos hd h3
    have := (mean_mem (fall _ _ hvq (by linarith)) hvq.le (show S.v r q < S.v r q + S.x r by linarith) h4).1
    exact le_trans (by positivity) this
  simp only [Rows.u]
  rw [e, e, e]
  have p1 : 0 ≤ v' q₁ := by rw [← e]; exact deriv_v_nonneg h r hq1.le
  have p : 0 ≤ v' q := by rw [← e]; exact deriv_v_nonneg h r hq0.le
  exact ⟨mul_le_mul (h2 hq1.le hq0.le hq.1)
      ((repair_mean_falls_shape hv2.le (by linarith) hb0 hb.2 (fall _ _ hv2 (by linarith))).trans
        (repair_mean_falls_age hv.le m2 hx hb0 (fall _ _ hv (by linarith)))) (pos q₂ b₂ hq2 hb2) p,
    mul_le_mul (h2 hq0.le hq2.le hq.2)
      ((repair_mean_falls_age hv1.le m1 hx hb0 (fall _ _ hv1 (by linarith))).trans
        (repair_mean_falls_shape hv1.le (by linarith) hb1 hb.1 (fall _ _ hv1 (by linarith)))) (pos q b hq0 hb0)
      (p.trans (h2 hq0.le hq2.le hq.2))⟩

/-- **Theorem 8 (1)** of repair.rst, "where the ages are long beside the gaps": a later row's mean of `q v' / t`, as `q v' / v` times the mean
of `v / t`. -/
theorem cell_growth_ratio (h : S.Legal) {r : ι} (hd : 0 < S.d r) (hx : 0 < S.x r) (hq1 : 0 < q₁) (hb1 : 0 < b₁) {q b : ℝ}
    (hq : q ∈ Set.Icc q₁ q₂) (hb : b ∈ Set.Icc b₁ b₂) :
    q₁ * deriv (S.v r) q₁ / S.v r q₁ * mean (fun t => S.v r q₁ / t) (S.v r q₁) (S.u r q₁) b₂ ≤
        q * deriv (S.v r) q / S.v r q * mean (fun t => S.v r q / t) (S.v r q) (S.u r q) b ∧
      q * deriv (S.v r) q / S.v r q * mean (fun t => S.v r q / t) (S.v r q) (S.u r q) b ≤
        q₂ * deriv (S.v r) q₂ / S.v r q₂ * mean (fun t => S.v r q₂ / t) (S.v r q₂) (S.u r q₂) b₁ := by
  have hb0 : 0 < b := hb1.trans_le hb.1
  have hb2 : 0 < b₂ := hb0.trans_le hb.2
  have hq0 : 0 < q := hq1.trans_le hq.1
  have hq2 : 0 < q₂ := hq0.trans_le hq.2
  have A := (h.later r hd).1
  have m1 : S.v r q₁ ≤ S.v r q := h.v_mono r hq1.le hq0.le hq.1
  have m2 : S.v r q ≤ S.v r q₂ := h.v_mono r hq0.le hq2.le hq.2
  have hv1 := A.pos hd hq1
  have hv := A.pos hd hq0
  have hv2 := A.pos hd hq2
  obtain ⟨v', h1, -, -, h2⟩ := repair_ages_rise A hd
  have e : ∀ q, deriv (S.v r) q = v' q := fun q => (h1 q).deriv
  have pos : ∀ q b, 0 < q → 0 < b → 0 ≤ mean (fun t => S.v r q / t) (S.v r q) (S.v r q + S.x r) b := fun q b h3 h4 => by
    have hvq := A.pos hd h3
    have := (mean_mem (.of_antitone (fun s hs t _ hst => div_le_div_of_nonneg_left hvq.le (hvq.trans_le hs.1) hst) (by linarith)) hvq.le
      (show S.v r q < S.v r q + S.x r by linarith) h4).1
    exact le_trans (by positivity) this
  have p : ∀ q, 0 < q → 0 ≤ q * v' q / S.v r q := fun q hq => by
    have := deriv_v_nonneg h r hq.le
    rw [e] at this
    exact div_nonneg (mul_nonneg hq.le this) (A.pos hd hq).le
  simp only [Rows.u]
  rw [e, e, e]
  exact ⟨mul_le_mul (h2 hq1 hq0 hq.1) ((repair_ratio_falls_shape hv1 (by linarith) hb0 hb.2).trans
      (repair_ratio_rises_age hv1 m1 hx hb0)) (pos q₁ b₂ hq1 hb2) (p q hq0),
    mul_le_mul (h2 hq0 hq2 hq.2) ((repair_ratio_rises_age hv m2 hx hb0).trans (repair_ratio_falls_shape hv2 (by linarith) hb1 hb.1))
      (pos q b hq0 hb0) (p q₂ hq2)⟩

/-- The two means of the page's slopes are means of the rows' own with the weights `J`: that of `log (T / t)`, ... -/
theorem meanLog_eq (h : S.Legal) (hG : GoodGroups S G) (g : γ) {q b T : ℝ} (hq : 0 ≤ q) (hb : 0 < b) (hT : 0 < T) (hx : ∀ r, 0 < S.x r) :
    (∑ r with G r = g, S.J r q b * mean (fun t => log (T / t)) (S.v r q) (S.u r q) b) / groupJ S G g q b =
      log T - meanLog S G g q b := by
  have hJ := hG.groupJ_pos h g hq hb
  have inside := spent_inside (G := G) h g hq (show -1 < b - 1 by linarith)
  have e1 : tiltInt (spent S G g q) log 1 (b - 1) = ∑ r with G r = g, ∫ t in S.v r q..S.u r q, log t * t ^ (b - 1) := by
    have there := integrable_pow inside 1
    rw [tiltInt, spent, MeasureTheory.integral_finsetSum_measure (MeasureTheory.integrable_finsetSum_measure.1 there)]
    refine sum_congr rfl fun r _ => ?_
    rw [intervalIntegral.integral_of_le (h.v_le_u r q)]
    refine MeasureTheory.setIntegral_congr_fun measurableSet_Ioc fun t ht => ?_
    show log t ^ 1 * exp ((b - 1) * log t) = log t * t ^ (b - 1)
    rw [pow_one, rpow_def_of_pos ((h.v_nonneg r hq).trans_lt ht.1), mul_comm (b - 1)]
  have e2 : ∀ r, S.J r q b * mean (fun t => log (T / t)) (S.v r q) (S.u r q) b =
      log T * S.J r q b - ∫ t in S.v r q..S.u r q, log t * t ^ (b - 1) := fun r => by
    have hm := mass_pos (h.v_nonneg r hq) (show S.v r q < S.u r q by rw [Rows.u]; linarith [hx r]) hb
    have low := mass_there (S.v r q) (S.u r q) hb
    have f1 := (Falls.of_log 1 (h.v_nonneg r hq) (h.v_le_u r q) one_pos).there b hb
    have f2 : IntervalIntegrable (fun t => log t * t ^ (b - 1)) MeasureTheory.volume (S.v r q) (S.u r q) := by
      refine f1.neg.congr fun t _ => ?_
      show -(log (1 / t) * t ^ (b - 1)) = _
      rw [one_div, log_inv]; ring
    have e3 : S.J r q b = mass (S.v r q) (S.u r q) b := J_eq_mass r q hb
    rw [mean, e3, mul_div_cancel₀ _ hm.ne', mass, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_sub (low.const_mul _) f2]
    refine intervalIntegral.integral_congr_ae (Eventually.of_forall fun t ht => ?_)
    rw [Set.uIoc_of_le (h.v_le_u r q)] at ht
    rw [log_div hT.ne' ((h.v_nonneg r hq).trans_lt ht.1).ne']; ring
  rw [sum_congr rfl fun r _ => e2 r, sum_sub_distrib, ← mul_sum, ← e1, meanLog, tiltMean, ← groupJ_eq h g hq hb, sub_div]
  congr 1
  exact mul_div_cancel_right₀ _ hJ.ne'

/-- ... and that of `v' / t`. -/
theorem meanGrowth_eq (h : S.Legal) (g : γ) {q b : ℝ} (hq : 0 ≤ q) (hb : 0 < b) (hx : ∀ r, 0 < S.x r) :
    (∑ r with G r = g, S.J r q b * (deriv (S.v r) q * mean (fun t => 1 / t) (S.v r q) (S.u r q) b)) / groupJ S G g q b =
      meanGrowth S G g q b := by
  rw [meanGrowth]
  congr 1
  refine sum_congr rfl fun r _ => ?_
  have hm := mass_pos (h.v_nonneg r hq) (show S.v r q < S.u r q by rw [Rows.u]; linarith [hx r]) hb
  rw [show S.J r q b = mass (S.v r q) (S.u r q) b from J_eq_mass r q hb, mean, mul_left_comm, mul_div_cancel₀ _ hm.ne']

#print axioms profile_slope_repair
#print axioms cell_shape
#print axioms cell_rises
#print axioms cell_falls
#print axioms cell_ceiling
#print axioms cells_ceiling
#print axioms mean_le_of_bounds
#print axioms mean_ge_of_bounds
#print axioms cell_weight
#print axioms cell_log
#print axioms cell_growth
#print axioms cell_growth_ratio
#print axioms meanLog_eq
#print axioms meanGrowth_eq

end Surpyval.RepairCells
