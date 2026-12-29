import SurpyvalProofs.TruncatedRegressionsSteep
import SurpyvalProofs.TruncatedRegressionsEdgeNormal

/-!
# The normal law far out

For Theorem 20 of `docs/proofs/truncated_regressions.rst`: what an exact failure can add (`exact_adds_sharp`), how a row falls (`normal_row_falls`), and that along parameters with `b ‖(k, b)‖ → ∞` the
log-likelihood falls to minus infinity if some row is against the direction (`normal_falls_far`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

/-! ## The mirror image -/

lemma normF_neg (z : ℝ) : 1 - normF (-z) = normF z := by
  have d : ∀ z, HasDerivAt (fun z => normF z + normF (-z)) 0 z := fun z => by
    have := (normal_is_law.density z).add ((normal_is_law.density (-z)).comp z (hasDerivAt_neg z))
    refine this.congr_deriv ?_
    simp [normDens, bell]
  have c : ∀ z, normF z + normF (-z) = normF 0 + normF (-0) := fun z => is_const_of_deriv_eq_zero (fun z => (d z).differentiableAt) (fun z => (d z).deriv) z 0
  have lim : Tendsto (fun z => normF z + normF (-z)) atTop (𝓝 (1 + 0)) := normal_is_law.high.add (normal_is_law.low.comp tendsto_neg_atTop_atBot)
  have : normF 0 + normF (-0) = 1 + 0 := tendsto_nhds_unique (tendsto_const_nhds.congr fun z => (c z).symm) lim
  linarith [c z]

lemma normal_turned (row : LineRow) (μ b : ℝ) : rowTerm normF normDens (turned row) (-μ) b = rowTerm normF normDens row μ b := by
  have := turned_term normF normDens row μ b
  have e1 : (fun z => 1 - normF (-z)) = normF := funext normF_neg
  have e2 : (fun z => normDens (-z)) = normDens := funext fun z => by simp [normDens, bell]
  rwa [e1, e2] at this

/-! ## What an exact failure can add -/

/-- **Lemma 19**, as its proof has it: an exact failure adds at most `C + log (1 + b + b |z_s|)`. -/
lemma exact_adds_sharp {row : LineRow} (hr : row.Legal) :
    ∃ (C : ℝ) (s : ℝ), 0 ≤ C ∧ ∀ μ b : ℝ, 0 < b → rowTerm normF normDens row μ b ≤ C + log (1 + b + b * |μ + b * s|) := by
  have h := norm_tame
  cases e : row.seen with
  | within A B =>
    refine ⟨0, 0, le_rfl, fun μ b hb => (range_adds_at_most_zero h.toLogConcaveLaw hr e hb μ).trans ?_⟩
    rw [zero_add]; exact log_nonneg (by have := mul_nonneg hb.le (abs_nonneg (μ + b * 0)); linarith)
  | «at» s =>
    obtain ⟨seen, l, r, n⟩ := row
    subst e
    obtain ⟨-, hl, hsr⟩ := hr
    simp only at hl hsr
    obtain ⟨a, ha1, ha2⟩ := EReal.lt_iff_exists_real_btwn.1 hl
    have hw : 0 < s - a := sub_pos.2 (EReal.coe_lt_coe_iff.1 ha2)
    have k0 := inv_pos.2 hw
    refine ⟨1 + log (2 + (s - a)⁻¹), s, by have := log_nonneg (show (1 : ℝ) ≤ 2 + (s - a)⁻¹ by linarith); linarith, fun μ b hb => ?_⟩
    set z := μ + b * s with hz
    have az := abs_nonneg z
    have hq : 0 < 2 + |z| := by positivity
    set τ := min (2 + |z|)⁻¹ (b * (s - a)) with hτ
    have τ0 : 0 < τ := lt_min (inv_pos.2 hq) (mul_pos hb hw)
    have τ1 : τ ≤ (2 + |z|)⁻¹ := min_le_left _ _
    have τ1' : τ ≤ 1 := τ1.trans (inv_le_one_of_one_le₀ (by linarith))
    have gz := h.pos z
    have dens : ∀ w ∈ Ioo (z - τ) z, normDens z * exp (-1) ≤ normDens w := by
      intro w hw'
      have a1 := density_after h.toLogConcaveLaw hw'.2.le
      have a2 : -w ≤ 2 + |z| := by have := neg_abs_le z; linarith [hw'.1]
      have a3 : -w * (z - w) ≤ 1 := by
        have : (2 + |z|) * (z - w) ≤ 1 := by
          calc (2 + |z|) * (z - w) ≤ (2 + |z|) * (2 + |z|)⁻¹ := mul_le_mul_of_nonneg_left (by linarith [hw'.1]) hq.le
            _ = 1 := mul_inv_cancel₀ hq.ne'
        exact (mul_le_mul_of_nonneg_right a2 (by linarith [hw'.2])).trans this
      calc normDens z * exp (-1) ≤ normDens w * exp (-w * (z - w)) * exp (-1) := mul_le_mul_of_nonneg_right a1 (exp_pos _).le
        _ = normDens w * exp (-w * (z - w) - 1) := by rw [mul_assoc, ← exp_add]; rfl
        _ ≤ normDens w * 1 := mul_le_mul_of_nonneg_left (exp_le_one_iff.2 (by linarith)) (h.pos w).le
        _ = normDens w := mul_one _
    have low : normDens z * exp (-1) * τ ≤ chanceIn normF μ b l r := by
      have a1 := stretch_ge h.toLogConcaveLaw (sub_lt_self z τ0) dens
      rw [sub_sub_cancel] at a1
      refine a1.trans (le_trans ?_ (chanceIn_mono h.toLogConcaveLaw hb ha1.le hsr))
      have : normF (μ + b * a) ≤ normF (z - τ) := h.strictMono.monotone (by have := min_le_right (2 + |z|)⁻¹ (b * (s - a)); rw [← hτ] at this; rw [hz]; linarith)
      simp only [chanceIn, failedBy_coe, ← hz]; linarith
    have p : 0 < normDens z * exp (-1) * τ := by positivity
    show log (b * normDens z) - log (chanceIn normF μ b l r) ≤ _
    have l1 := log_le_log p low
    have e : log (normDens z * exp (-1) * τ) = log (normDens z) - 1 + log τ := by rw [log_mul (by positivity) τ0.ne', log_mul gz.ne' (exp_pos _).ne', log_exp]; ring
    have bz := mul_nonneg hb.le az
    have l2 : b / τ ≤ (2 + (s - a)⁻¹) * (1 + b + b * |z|) := by
      rw [div_le_iff₀ τ0]
      rcases le_total (2 + |z|)⁻¹ (b * (s - a)) with c | c
      · rw [hτ, min_eq_left c, ← div_eq_mul_inv, le_div_iff₀ hq]
        nlinarith [mul_nonneg k0.le (show 0 ≤ 1 + b + b * |z| by positivity)]
      · rw [hτ, min_eq_right c]
        have e1 : (s - a)⁻¹ * (1 + b + b * |z|) * (b * (s - a)) = b * (1 + b + b * |z|) := by field_simp
        have e2 : 0 ≤ 2 * (1 + b + b * |z|) * (b * (s - a)) := by positivity
        nlinarith [mul_pos hb hb, mul_nonneg hb.le bz]
    have l3 := log_le_log (div_pos hb τ0) l2
    rw [log_mul (by positivity) (by positivity), log_div hb.ne' τ0.ne'] at l3
    rw [log_mul hb.ne' gz.ne']; linarith

/-! ## How a row falls -/

/-- **A row against the direction**: with an age `c` of the window before its start `s`, and `ρ = b z_c > 0`, `ρ (s - c) ≥ 1`, it adds at most `log (1 + ρ) + log 2 - ρ (s - c)`. -/
lemma normal_row_falls {row : LineRow} (hr : row.Legal) {s c : ℝ} (hs : StartsAt row s) (hlc : row.l ≤ c) (hcs : c < s) {μ b : ℝ} (hb : 0 < b) (h0 : 0 < b * (μ + b * c))
    (h1 : 1 ≤ b * (μ + b * c) * (s - c)) : rowTerm normF normDens row μ b ≤ log (1 + b * (μ + b * c)) + log 2 - b * (μ + b * c) * (s - c) := by
  have h := norm_tame
  have hL := h.toLogConcaveLaw
  set zc := μ + b * c with hzc
  set zs := μ + b * s with hzs
  have z0 : 0 < zc := (mul_pos_iff_of_pos_left hb).1 h0
  have d0 : zs - zc = b * (s - c) := by rw [hzc, hzs]; ring
  have dpos : 0 < zs - zc := by rw [d0]; exact mul_pos hb (sub_pos.2 hcs)
  have eρ : zc * (zs - zc) = b * zc * (s - c) := by rw [d0]; ring
  set E := exp (zc * (zs - zc)) with hE
  have E2 : 2 ≤ E := by
    have := add_one_le_exp (zc * (zs - zc)); rw [eρ] at this; rw [hE, eρ]; linarith
  have gz := h.pos zs
  -- the window holds at least `g(z_s) (E - 1) / z_c`
  have win : normDens zs * (E - 1) / zc ≤ chanceIn normF μ b row.l row.r := by
    have sr : (s : EReal) ≤ row.r := by
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | «at» y => obtain rfl : y = s := hs; exact hr.2.2
      | within A B => obtain rfl : A = s := hs; exact (hr.2.2.1.trans_le hr.2.2.2).le
    refine le_trans ?_ (chanceIn_mono hL hb hlc sr)
    have m : MonotoneOn (fun z => normF z + normDens zs * exp (zc * (zs - z)) / zc) (Icc zc zs) := by
      have d : ∀ z, HasDerivAt (fun z => normF z + normDens zs * exp (zc * (zs - z)) / zc) (normDens z - normDens zs * exp (zc * (zs - z))) z := fun z => by
        have := (hL.density z).add (((((hasDerivAt_id z).const_sub zs).const_mul zc).exp.const_mul (normDens zs)).div_const zc)
        refine this.congr_deriv ?_
        simp only [id]; field_simp; ring
      refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun z _ => (d z).continuousAt.continuousWithinAt) (fun z _ => (d z).differentiableAt.differentiableWithinAt) fun z hz => ?_
      rw [interior_Icc] at hz
      rw [(d z).deriv, sub_nonneg]
      have a1 := density_after hL hz.2.le
      calc normDens zs * exp (zc * (zs - z)) ≤ normDens z * exp (-z * (zs - z)) * exp (zc * (zs - z)) := mul_le_mul_of_nonneg_right a1 (exp_pos _).le
        _ = normDens z * exp (-((z - zc) * (zs - z))) := by rw [mul_assoc, ← exp_add]; ring_nf
        _ ≤ normDens z * 1 := mul_le_mul_of_nonneg_left (exp_le_one_iff.2 (neg_nonpos.2 (mul_nonneg (sub_pos.2 hz.1).le (sub_pos.2 hz.2).le))) (h.pos z).le
        _ = _ := mul_one _
    have := m ⟨le_rfl, (sub_pos.1 dpos).le⟩ ⟨(sub_pos.1 dpos).le, le_rfl⟩ (sub_pos.1 dpos).le
    simp only [sub_self, mul_zero, exp_zero, mul_one] at this
    simp only [chanceIn, failedBy_coe]
    rw [mul_sub, mul_one, sub_div]; linarith
  -- what is seen is at most `(1 + b z_c) g(z_s) / z_c`
  have seen : seenChance normF normDens row μ b ≤ (1 + b * zc) * normDens zs / zc := by
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y =>
      obtain rfl : y = s := hs
      show b * normDens zs ≤ _
      rw [le_div_iff₀ z0]; nlinarith
    | within A B =>
      obtain rfl : A = s := hs
      have a1 : chanceIn normF μ b s B ≤ 1 - normF zs := by
        have := chanceIn_nonneg (μ := μ) hL hb (le_top (a := B))
        simp only [chanceIn, failedBy_top, failedBy_coe] at this ⊢; linarith
      have a2 : zs * (1 - normF zs) ≤ normDens zs := by
        have := (hL.flip.below (-zs)).1; simpa using this
      have a3 : 0 ≤ 1 - normF zs := (sub_pos.2 (h.F_lt_one _)).le
      refine a1.trans ?_
      rw [le_div_iff₀ z0]
      have : (1 - normF zs) * zc ≤ (1 - normF zs) * zs := mul_le_mul_of_nonneg_left (sub_pos.1 dpos).le a3
      nlinarith [mul_pos h0 gz]
  have p1 := seen_pos_of hL hr (μ := μ) hb
  have p2 : 0 < normDens zs * (E - 1) / zc := div_pos (mul_pos gz (by linarith)) z0
  rw [rowTerm_eq]
  have l1 := log_le_log p1 seen
  have l2 := log_le_log p2 win
  have e1 : log ((1 + b * zc) * normDens zs / zc) - log (normDens zs * (E - 1) / zc) = log (1 + b * zc) - log (E - 1) := by
    rw [log_div (by positivity) z0.ne', log_div (mul_pos gz (by linarith)).ne' z0.ne', log_mul (by positivity) gz.ne', log_mul gz.ne' (by linarith)]; ring
  have l3 : b * zc * (s - c) - log 2 ≤ log (E - 1) := by
    have : E / 2 ≤ E - 1 := by linarith
    have := log_le_log (by positivity) this
    have lE : log E = b * zc * (s - c) := by rw [hE, log_exp, eρ]
    rwa [log_div (exp_pos _).ne' two_ne_zero, lE] at this
  linarith

/-! ## Far out -/

section rows
variable {ι : Type*} [Fintype ι] {p : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ}

/-- The direction `d` is against some row: it starts at `s` inside its window, and at an earlier age `c` of the window `x'κ + β c > 0`; or the mirror image. -/
def AgainstSome (rows : ι → LineRow) (x : ι → Fin p → ℝ) (d : (Fin p → ℝ) × ℝ) : Prop :=
  ∃ i, (∃ s c : ℝ, StartsAt (rows i) s ∧ (rows i).l ≤ c ∧ c < s ∧ 0 < zAt (x i) c d) ∨
    (TurnsWell (rows i) ∧ ∃ e c : ℝ, EndsAt (rows i) e ∧ (c : EReal) ≤ (rows i).r ∧ e < c ∧ zAt (x i) c d < 0)

omit [Fintype ι] in
lemma against_steep (hr : ∀ i, (rows i).Legal) (h3 : ¬∃ γ, RuleExplains rows x γ) {d : (Fin p → ℝ) × ℝ} (hd : 0 < d.2) : AgainstSome rows x d := by
  have : ¬RuleExplains rows x (-(d.2⁻¹ • d.1)) := fun e => h3 ⟨_, e⟩
  simp only [RuleExplains, not_forall] at this
  obtain ⟨i, hi⟩ := this
  have e : ∀ c, zAt (x i) c d = d.2 * (c - x i ⬝ᵥ (-(d.2⁻¹ • d.1))) := by
    intro c; rw [zAt_apply, dotProduct_neg, dotProduct_smul, smul_eq_mul]; field_simp; ring
  rcases disagrees (hr i) hi with ⟨s, c, a1, a2, a3, a4⟩ | ⟨a0, e', c, a1, a2, a3, a4⟩
  · exact ⟨i, Or.inl ⟨s, c, a1, a2, a3, by rw [e]; exact mul_pos hd (sub_pos.2 a4)⟩⟩
  · exact ⟨i, Or.inr ⟨a0, e', c, a1, a2, a3, by rw [e]; exact mul_neg_of_pos_of_neg hd (sub_neg.2 a4)⟩⟩

omit [Fintype ι] in
lemma against_sideways (hr : ∀ i, (rows i).Legal) (hrank : LawFullRank x) (h1 : ¬∃ κ, OneWay rows x κ ∧ ∃ i, x i ⬝ᵥ κ ≠ 0) {d : (Fin p → ℝ) × ℝ} (hd : d.2 = 0) (hd' : d ≠ 0) : AgainstSome rows x d := by
  have hk : d.1 ≠ 0 := fun e => hd' (Prod.ext e hd)
  by_contra hn
  refine h1 ⟨d.1, fun i => ⟨fun hs => ?_, fun he => ?_⟩, ?_⟩
  · by_contra hlt
    refine hn ⟨i, Or.inl ?_⟩
    have at' := start_real (hr i) hs
    have hls : (rows i).l < startOf (rows i) := by
      have a := hr i; revert hs at'
      cases h : (rows i).seen with
      | «at» y => intro _ _; have := a.2; rw [h] at this; simpa [startOf, h] using this.1
      | within A B => intro hs at'; simp only [LineRow.StartsInside, StartsAt, h] at hs at'; rwa [at'] at hs
    obtain ⟨c, c1, c2⟩ := EReal.lt_iff_exists_real_btwn.1 hls
    exact ⟨_, c, at', c1.le, EReal.coe_lt_coe_iff.1 c2, by rw [zAt_apply, hd]; simpa using not_le.1 hlt⟩
  · by_contra hlt
    refine hn ⟨i, Or.inr ⟨fun y hy => by simpa [LineRow.EndsInside, hy] using he, ?_⟩⟩
    have at' := end_real (hr i) he
    have hls : ((endOf (rows i) : ℝ) : EReal) < (rows i).r := by
      revert he at'
      cases h : (rows i).seen with
      | «at» y => intro hs _; simpa [endOf, LineRow.EndsInside, h] using hs
      | within A B => intro hs at'; simp only [LineRow.EndsInside, EndsAt, h] at hs at'; rwa [at'] at hs
    obtain ⟨c, c1, c2⟩ := EReal.lt_iff_exists_real_btwn.1 hls
    exact ⟨_, c, at', c2.le, EReal.coe_lt_coe_iff.1 c1, by rw [zAt_apply, hd]; simpa using not_le.1 hlt⟩
  · by_contra hall
    push Not at hall
    exact hk (hrank _ hall)

/-- **Far out**: where `b ‖(k, b)‖ → ∞`, `‖(k, b)‖ → ∞` and the direction is against some row, the log-likelihood falls to minus infinity. -/
lemma normal_falls_far (hr : ∀ i, (rows i).Legal) {X : Type*} {U : Filter X} {θ : X → (Fin p → ℝ) × ℝ} (hb : ∀ᶠ t in U, 0 < (θ t).2) (hfar : Tendsto (fun t => ‖θ t‖) U atTop)
    (hR : Tendsto (fun t => (θ t).2 * ‖θ t‖) U atTop) {d : (Fin p → ℝ) × ℝ} (hd : Tendsto (fun t => ‖θ t‖⁻¹ • θ t) U (𝓝 d)) (hrow : AgainstSome rows x d) :
    Tendsto (fun t => lawLik normF normDens rows x (θ t)) U atBot := by
  classical
  have grow : ∀ L : (Fin p → ℝ) × ℝ →L[ℝ] ℝ, 0 < L d → ∀ᶠ t in U, L d / 2 * ‖θ t‖ ≤ L (θ t) := by
    intro L hL
    have := (L.continuous.tendsto d).comp hd
    filter_upwards [this.eventually_const_le (half_lt_self hL), hfar.eventually_gt_atTop 0] with t ht hn
    simp only [Function.comp_apply, map_smul, smul_eq_mul] at ht
    rwa [inv_mul_eq_div, le_div_iff₀ hn] at ht
  -- every row, by `R = b ‖θ‖`
  have each : ∀ i, ∃ C : ℝ, ∀ᶠ t in U, rowTerm normF normDens (rows i) (x i ⬝ᵥ (θ t).1) (θ t).2 ≤ C + log (1 + (θ t).2 * ‖θ t‖) := fun i => by
    obtain ⟨C, s, C0, hC⟩ := exact_adds_sharp (hr i)
    set K := ‖zAt (x i) s‖
    have K0 : 0 ≤ K := norm_nonneg _
    refine ⟨C + log (2 + K), ?_⟩
    filter_upwards [hb] with t h0
    refine (hC _ _ h0).trans ?_
    have n0 := norm_nonneg (θ t)
    have b1 : (θ t).2 ≤ ‖θ t‖ := (le_abs_self _).trans (norm_snd_le (θ t))
    have R0 : 0 ≤ (θ t).2 * ‖θ t‖ := mul_nonneg h0.le n0
    have z1 : |x i ⬝ᵥ (θ t).1 + (θ t).2 * s| ≤ K * ‖θ t‖ := by have := (zAt (x i) s).le_opNorm (θ t); rwa [zAt_apply, Real.norm_eq_abs] at this
    have z2 := mul_le_mul_of_nonneg_left z1 h0.le
    have b2 : (θ t).2 ≤ 1 + (θ t).2 * ‖θ t‖ := by nlinarith [sq_nonneg ((θ t).2 - 1)]
    have up : 1 + (θ t).2 + (θ t).2 * |x i ⬝ᵥ (θ t).1 + (θ t).2 * s| ≤ (2 + K) * (1 + (θ t).2 * ‖θ t‖) := by nlinarith
    have az := mul_nonneg h0.le (abs_nonneg (x i ⬝ᵥ (θ t).1 + (θ t).2 * s))
    have := log_le_log (by linarith) up
    rw [log_mul (by positivity) (by positivity)] at this
    linarith
  choose C hC using each
  -- the row that falls
  obtain ⟨i, D, c0, hc0, hi⟩ : ∃ i, ∃ D c0 : ℝ, 0 < c0 ∧ ∀ᶠ t in U, rowTerm normF normDens (rows i) (x i ⬝ᵥ (θ t).1) (θ t).2 ≤ D + log (1 + (θ t).2 * ‖θ t‖) - c0 * ((θ t).2 * ‖θ t‖) := by
    have shape : ∀ {row : LineRow} (_ : row.Legal) {s c : ℝ} (_ : StartsAt row s) (_ : row.l ≤ c) (_ : c < s) (y : Fin p → ℝ) (_ : 0 < zAt y c d) (sg : ℝ) (_ : sg = 1),
        ∃ D c0 : ℝ, 0 < c0 ∧ ∀ᶠ t in U, rowTerm normF normDens row (y ⬝ᵥ (θ t).1) (θ t).2 ≤ D + log (1 + (θ t).2 * ‖θ t‖) - c0 * ((θ t).2 * ‖θ t‖) := by
      intro row hrow s c a1 a2 a3 y a4 _ _
      set g := zAt y c d
      set K := ‖zAt y c‖
      have w := sub_pos.2 a3
      refine ⟨log 2 + log (1 + K), g / 2 * (s - c), by positivity, ?_⟩
      filter_upwards [hb, grow _ a4, hR.eventually_ge_atTop (2 / (g * (s - c)))] with t h0 h1 h2
      rw [zAt_apply y c (θ t)] at h1
      have n0 := norm_nonneg (θ t)
      have ρ : g / 2 * ((θ t).2 * ‖θ t‖) ≤ (θ t).2 * (y ⬝ᵥ (θ t).1 + (θ t).2 * c) := by have := mul_le_mul_of_nonneg_left h1 h0.le; linarith
      rw [div_le_iff₀ (by positivity)] at h2
      have R1 : 1 ≤ g / 2 * ((θ t).2 * ‖θ t‖) * (s - c) := by linarith
      have R0 : 0 < g / 2 * ((θ t).2 * ‖θ t‖) := (mul_pos_iff_of_pos_right w).1 (one_pos.trans_le R1)
      have k := normal_row_falls hrow a1 a2 a3 h0 (R0.trans_le ρ) (R1.trans (mul_le_mul_of_nonneg_right ρ w.le))
      have z1 : y ⬝ᵥ (θ t).1 + (θ t).2 * c ≤ K * ‖θ t‖ := by have := (zAt y c).le_opNorm (θ t); rw [zAt_apply, Real.norm_eq_abs] at this; exact (le_abs_self _).trans this
      have z2 := mul_le_mul_of_nonneg_left z1 h0.le
      have K0 : 0 ≤ K := norm_nonneg _
      have RR : 0 ≤ (θ t).2 * ‖θ t‖ := mul_nonneg h0.le n0
      have l1 : log (1 + (θ t).2 * (y ⬝ᵥ (θ t).1 + (θ t).2 * c)) ≤ log (1 + K) + log (1 + (θ t).2 * ‖θ t‖) := by
        rw [← log_mul (by positivity) (by positivity)]
        exact log_le_log (by linarith) (by nlinarith)
      have := mul_le_mul_of_nonneg_right ρ w.le
      linarith
    obtain ⟨i, ⟨s, c, a1, a2, a3, a4⟩ | ⟨tw, s, c, a1, a2, a3, a4⟩⟩ := hrow
    · exact ⟨i, shape (hr i) a1 a2 a3 (x i) a4 1 rfl⟩
    · refine ⟨i, ?_⟩
      -- the mirror image, with the shape as it is and the predictor turned
      set g := -zAt (x i) c d
      have g0 : 0 < g := neg_pos.2 a4
      set K := ‖zAt (x i) c‖
      have w := sub_pos.2 a3
      refine ⟨log 2 + log (1 + K), g / 2 * (c - s), by positivity, ?_⟩
      filter_upwards [hb, grow (-zAt (x i) c) (by rw [_root_.neg_apply]; exact g0), hR.eventually_ge_atTop (2 / (g * (c - s)))] with t h0 h1 h2
      have e1 : (-zAt (x i) c) (θ t) = -(x i ⬝ᵥ (θ t).1 + (θ t).2 * c) := by rw [_root_.neg_apply, zAt_apply]
      have e2 : (-zAt (x i) c) d = g := by rw [_root_.neg_apply]
      rw [e1, e2] at h1
      have n0 := norm_nonneg (θ t)
      have ez : -(x i ⬝ᵥ (θ t).1) + (θ t).2 * -c = -(x i ⬝ᵥ (θ t).1 + (θ t).2 * c) := by ring
      have ρ : g / 2 * ((θ t).2 * ‖θ t‖) ≤ (θ t).2 * (-(x i ⬝ᵥ (θ t).1) + (θ t).2 * -c) := by rw [ez]; have := mul_le_mul_of_nonneg_left h1 h0.le; linarith
      rw [div_le_iff₀ (by positivity)] at h2
      have R1 : 1 ≤ g / 2 * ((θ t).2 * ‖θ t‖) * (c - s) := by linarith
      have R0 : 0 < g / 2 * ((θ t).2 * ‖θ t‖) := (mul_pos_iff_of_pos_right w).1 (one_pos.trans_le R1)
      have w' : -s - -c = c - s := by ring
      have k := normal_row_falls (turned_legal (hr i) tw) (turned_starts a1) (c := -c) (by rw [EReal.coe_neg]; exact EReal.neg_le_neg_iff.2 a2) (neg_lt_neg a3) h0 (R0.trans_le ρ)
        (by rw [w']; exact R1.trans (mul_le_mul_of_nonneg_right ρ w.le))
      rw [normal_turned, w'] at k
      have z1 : -(x i ⬝ᵥ (θ t).1 + (θ t).2 * c) ≤ K * ‖θ t‖ := by have := (zAt (x i) c).le_opNorm (θ t); rw [zAt_apply, Real.norm_eq_abs] at this; exact (neg_le_abs _).trans this
      have z2 := mul_le_mul_of_nonneg_left z1 h0.le
      have K0 : 0 ≤ K := norm_nonneg _
      have RR : 0 ≤ (θ t).2 * ‖θ t‖ := mul_nonneg h0.le n0
      have l1 : log (1 + (θ t).2 * (-(x i ⬝ᵥ (θ t).1) + (θ t).2 * -c)) ≤ log (1 + K) + log (1 + (θ t).2 * ‖θ t‖) := by
        rw [← log_mul (by positivity) (by positivity)]
        refine log_le_log (by linarith) ?_
        rw [ez]; nlinarith
      have := mul_le_mul_of_nonneg_right ρ w.le
      linarith
  have ni := (hr i).1
  set S := ∑ j ∈ Finset.univ.erase i, (rows j).n * C j
  set N := ∑ j ∈ Finset.univ.erase i, (rows j).n
  have N0 : 0 ≤ N := Finset.sum_nonneg fun j _ => (hr j).1.le
  have lim := (line_beats_log ((rows i).n * D + S) (add_nonneg ni.le N0) (mul_pos ni hc0)).comp hR
  refine tendsto_atBot_mono' _ ?_ lim
  filter_upwards [hi, eventually_all.2 hC] with t h1 h2
  show ∑ j, (rows j).n * rowTerm normF normDens (rows j) (x j ⬝ᵥ (θ t).1) (θ t).2 ≤ _
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
  have k1 : ∑ j ∈ Finset.univ.erase i, (rows j).n * rowTerm normF normDens (rows j) (x j ⬝ᵥ (θ t).1) (θ t).2 ≤ ∑ j ∈ Finset.univ.erase i, ((rows j).n * C j + (rows j).n * log (1 + (θ t).2 * ‖θ t‖)) :=
    Finset.sum_le_sum fun j _ => by rw [← mul_add]; exact mul_le_mul_of_nonneg_left (h2 j) (hr j).1.le
  rw [Finset.sum_add_distrib, ← Finset.sum_mul] at k1
  have k2 := mul_le_mul_of_nonneg_left h1 ni.le
  simp only [Function.comp]
  linarith

end rows

#print axioms normal_row_falls
#print axioms normal_falls_far

end Surpyval.TruncatedRegressions
