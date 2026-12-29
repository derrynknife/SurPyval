import SurpyvalProofs.AdditiveGamma

/-!
# Additive hazards with a Gamma baseline: when there is a highest point

Theorem A3 of `docs/proofs/additive_distributional.rst` for a Gamma (`additive_gamma_best_exists`), from step 1 (`ceiling_in_baseline`), the bounds of `AdditiveGamma.lean` for step 3, and steps 4 and 5 (`best_of_falls`). The parameters are the logs of the shape
and of the rate. A path that runs off has the rate going to infinity, the shape going to infinity, the rate going to 0, or the shape going to 0 with a rate that stays away from 0.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveGammaBest

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit Surpyval.AdditiveCompact Surpyval.AdditiveBalance Surpyval.AdditiveGamma

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- A best answer with a Gamma baseline. -/
def IsGammaBest (D : AddData ι p) (a b : ℝ) (β : Fin p → ℝ) : Prop :=
  0 < a ∧ 0 < b ∧ D.Finite (gammaBase a b) β ∧ ∀ a' b' β', 0 < a' → 0 < b' → D.Finite (gammaBase a' b') β' → D.logLik (gammaBase a' b') β' ≤ D.logLik (gammaBase a b) β

/-- A line outweighs a log. -/
lemma log_less_line (A N : ℝ) {κ : ℝ} (hκ : 0 < κ) : Tendsto (fun t : ℝ => A + N * log (1 + t) - κ * t) atTop atBot := by
  have h5 : Tendsto (fun s : ℝ => log (1 + s) / s) atTop (𝓝 0) := by
    have h6 : Tendsto (fun s : ℝ => log (1 + s) / (1 + s) * ((1 + s) / s)) atTop (𝓝 (0 * 1)) := by
      refine (isLittleO_log_id_atTop.tendsto_div_nhds_zero.comp (tendsto_atTop_add_const_left _ 1 tendsto_id)).mul ?_
      have h7 : Tendsto (fun s : ℝ => 1 / s + 1) atTop (𝓝 (0 + 1)) := (tendsto_const_nhds.div_atTop tendsto_id).add_const 1
      rw [zero_add] at h7
      refine h7.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with s hs; field_simp
    rw [zero_mul] at h6
    refine h6.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with s hs
    have : 1 + s ≠ 0 := by linarith
    field_simp
  have h1 : Tendsto (fun t : ℝ => t * (N * (log (1 + t) / t) - κ)) atTop atBot := by
    have h4 := (h5.const_mul N).sub_const κ
    rw [mul_zero, zero_sub] at h4
    exact tendsto_id.atTop_mul_neg (neg_neg_of_pos hκ) h4
  refine (tendsto_atBot_add_const_left _ A h1).congr' ?_
  filter_upwards [eventually_gt_atTop 0] with t ht
  field_simp; ring

/-- **Theorem A3** of additive_distributional.rst, for a Gamma. Let one balance hold a failure, and let all ages of a second be after all those of the first. Then there is a highest point. -/
theorem additive_gamma_best_exists {D : AddData ι p} (hD : D.Legal) (hi : D.Independent) {B1 B2 : Finset ι} {w1 w2 : ι → ℝ} (h1 : Balance D B1 w1) (h2 : Balance D B2 w2) (hne : B2.Nonempty)
    (hfail : ∃ f ∈ B1, f ∈ D.failed) (hlater : ∀ i ∈ B1, ∀ k ∈ B2, D.x i < D.x k) : ∃ a b β, IsGammaBest D a b β := by
  classical
  obtain ⟨f, hf, hfF⟩ := hfail
  obtain ⟨l, hl⟩ := hne
  obtain ⟨o, ho, homax⟩ := Finset.exists_max_image B1 D.x ⟨f, hf⟩
  obtain ⟨C, κ, hκ, hceil⟩ := ceiling_in_baseline hD h1 h2 hf hfF hl
  have hxo := hD.x_pos o
  have hxl := hD.x_pos l
  have hol := hlater o ho l hl
  have hnf := hD.n_pos f
  let F : ℝ × ℝ → Base := fun θ => gammaBase (exp θ.1) (exp θ.2)
  have hpos : ∀ θ i, 0 < (F θ).haz (D.x i) := fun θ i => gamma_haz_pos (exp_pos _) (exp_pos _) (hD.x_pos i)
  have hcum : ∀ θ i, 0 ≤ (F θ).cum (D.x i) := fun θ i => gamma_cum_nonneg (exp_pos _) (exp_pos _) (hD.x_pos i)
  -- what the hazards are at most
  set K : ι → ℝ := fun i => exp 1 / D.x i + exp 1 with hK
  have hK0 : ∀ i, 0 < K i := fun i => by have := hD.x_pos i; simp only [hK]; positivity
  have hhaz : ∀ θ i, (F θ).haz (D.x i) ≤ K i * (1 + exp θ.2) := fun θ i => by
    refine (haz_le (exp_pos _) (exp_pos _) (hD.x_pos i)).trans ?_
    have hx := hD.x_pos i
    have e : exp 1 / D.x i * (1 + exp θ.2 * D.x i) = exp 1 / D.x i + exp 1 * exp θ.2 := by field_simp
    have := mul_pos (div_pos (exp_pos 1) hx) (exp_pos θ.2)
    have := exp_pos 1
    rw [e]; simp only [hK]; nlinarith
  set N := ∑ i ∈ D.failed, D.n i with hN
  have hN0 : 0 ≤ N := Finset.sum_nonneg fun i _ => (hD.n_pos i).le
  set A := ∑ i ∈ D.failed, D.n i * |log (K i)| with hA
  have hA0 : 0 ≤ A := Finset.sum_nonneg fun i _ => mul_nonneg (hD.n_pos i).le (abs_nonneg _)
  have hlog0 : ∀ θ : ℝ × ℝ, 0 ≤ log (1 + exp θ.2) := fun θ => log_nonneg (by linarith [exp_pos θ.2])
  have hsum : ∀ θ, ∑ i ∈ D.failed, D.n i * max (log ((F θ).haz (D.x i))) 0 ≤ A + N * log (1 + exp θ.2) := fun θ => by
    rw [hA, hN, Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_add]
    refine mul_le_mul_of_nonneg_left (max_le ?_ (add_nonneg (abs_nonneg _) (hlog0 θ))) (hD.n_pos i).le
    have h3 := log_le_log (hpos θ i) (hhaz θ i)
    rw [log_mul (hK0 i).ne' (by positivity)] at h3
    linarith [le_abs_self (log (K i))]
  set W := ∑ i ∈ B1, w1 i * K i with hW
  have hW0 : 0 < W := Finset.sum_pos (fun i hi => mul_pos (h1.pos i hi) (hK0 i)) ⟨f, hf⟩
  have hfirst0 : ∀ θ, 0 < ∑ i ∈ B1, w1 i * (F θ).haz (D.x i) := fun θ => Finset.sum_pos (fun i hi => mul_pos (h1.pos i hi) (hpos θ i)) ⟨f, hf⟩
  have hfirst : ∀ θ, log (∑ i ∈ B1, w1 i * (F θ).haz (D.x i)) ≤ log W + log (1 + exp θ.2) := fun θ => by
    rw [← log_mul hW0.ne' (by positivity)]
    refine log_le_log (hfirst0 θ) ?_
    rw [hW, Finset.sum_mul]
    refine Finset.sum_le_sum fun i hi => ?_
    have := mul_le_mul_of_nonneg_left (hhaz θ i) (h1.pos i hi).le
    linarith
  let E : ℝ × ℝ → ℝ := fun θ => lid D B1 w1 f l C κ (F θ)
  -- the steps between the two balances
  set xs := (D.x o + D.x l) / 2 with hxs
  have hxs0 : 0 < xs := by rw [hxs]; linarith
  set ρ := D.x l / xs with hρ
  have hρ1 : 1 < ρ := by rw [hρ, one_lt_div hxs0, hxs]; linarith
  set r := D.x o / xs with hr
  have hr0 : 0 < r := div_pos hxo hxs0
  have hr1 : r < 1 := by rw [hr, div_lt_one hxs0, hxs]; linarith
  obtain ⟨ε, hε, hfar⟩ := cum_far hρ1
  set δ := r - 1 - log r with hδ
  have hδ0 : 0 < δ := by have := log_lt_sub_one_of_pos hr0 hr1.ne; linarith
  have hfall : ∀ (U : Ultrafilter ℕ) (u : ℕ → ℝ × ℝ) (x y : EReal), (U : Filter ℕ) ≤ atTop → Tendsto (fun n => ((u n).1 : EReal)) U (𝓝 x) → Tendsto (fun n => ((u n).2 : EReal)) U (𝓝 y) →
      (x = ⊤ ∨ x = ⊥ ∨ y = ⊤ ∨ y = ⊥) → Tendsto (fun n => E (u n)) U atBot := by
    intro U u x y _ hx hy hoff
    -- the rate goes to infinity, and the mean is before the middle
    have caseA : (∀ᶠ n in (U : Filter ℕ), exp (u n).1 ≤ exp (u n).2 * xs) → Tendsto (fun n => exp (u n).2) U atTop → Tendsto (fun n => E (u n)) U atBot := fun h3 h4 => by
      refine tendsto_atBot_mono' _ ?_ ((log_less_line (C + D.n f * log W + A) (D.n f + N) (show 0 < κ * (ε * D.x l) by positivity)).comp h4)
      filter_upwards [h3] with n hn
      have h5 : ε * (exp (u n).2 * D.x l) ≤ (F (u n)).cum (D.x l) := hfar (exp_pos _) (exp_pos _) hxl (by
        rw [hρ, div_mul_eq_mul_div, div_le_iff₀ hxs0]; have := mul_le_mul_of_nonneg_left hn hxl.le; linarith)
      have h6 := mul_le_mul_of_nonneg_left h5 hκ.le
      have h7 := mul_le_mul_of_nonneg_left (hfirst (u n)) hnf.le
      have h8 := hsum (u n)
      simp only [E, lid, Function.comp]; linarith
    -- the shape goes to infinity, and the mean is after the middle
    have caseB : (∀ᶠ n in (U : Filter ℕ), exp (u n).2 * xs ≤ exp (u n).1) → Tendsto (fun n => exp (u n).1) U atTop → Tendsto (fun n => E (u n)) U atBot := fun h3 h4 => by
      set W' := ∑ i ∈ B1, w1 i * (exp 1 / D.x i) with hW'
      have hW'0 : 0 < W' := Finset.sum_pos (fun i hi => mul_pos (h1.pos i hi) (div_pos (exp_pos 1) (hD.x_pos i))) ⟨f, hf⟩
      refine tendsto_atBot_mono' _ ?_ ((log_less_line (C + D.n f * log W' + A + N * log (1 + 1 / xs)) (D.n f + N) (mul_pos hnf hδ0)).comp h4)
      filter_upwards [h3, h4.eventually_ge_atTop 1] with n n1 n2
      have h5 : log (∑ i ∈ B1, w1 i * (F (u n)).haz (D.x i)) ≤ log W' + log (1 + exp (u n).1) - δ * exp (u n).1 := by
        have h6 : ∑ i ∈ B1, w1 i * (F (u n)).haz (D.x i) ≤ W' * (exp (u n).1 * exp (-(exp (u n).1 * δ))) := by
          rw [hW', Finset.sum_mul]
          refine Finset.sum_le_sum fun i hi => ?_
          have h7 := haz_steep (r := r) n2 (exp_pos (u n).2) (hD.x_pos i) hr0 hr1 (by
            rw [hr, div_mul_eq_mul_div, le_div_iff₀ hxs0]
            have a1 := mul_le_mul_of_nonneg_left (homax i hi) (exp_pos (u n).2).le
            have a2 := mul_le_mul_of_nonneg_right a1 hxs0.le
            have a3 := mul_le_mul_of_nonneg_left n1 hxo.le
            linarith)
          have := mul_le_mul_of_nonneg_left h7 (h1.pos i hi).le
          linarith
        have h8 := log_le_log (hfirst0 (u n)) h6
        rw [log_mul hW'0.ne' (by positivity), log_mul (exp_ne_zero _) (exp_ne_zero _), log_exp (-(exp (u n).1 * δ))] at h8
        have h9 : log (exp (u n).1) ≤ log (1 + exp (u n).1) := log_le_log (exp_pos _) (by linarith)
        linarith
      have h10 : log (1 + exp (u n).2) ≤ log (1 + 1 / xs) + log (1 + exp (u n).1) := by
        rw [← log_mul (by positivity) (by positivity)]
        refine log_le_log (by positivity) ?_
        have : exp (u n).2 ≤ 1 / xs * exp (u n).1 := by rw [one_div, ← div_eq_inv_mul, le_div_iff₀ hxs0]; exact n1
        have := one_div_pos.2 hxs0
        nlinarith [exp_pos (u n).1]
      have h11 := mul_le_mul_of_nonneg_left h10 hN0
      have h12 := mul_le_mul_of_nonneg_left h5 hnf.le
      have h13 := hsum (u n)
      have h14 := mul_nonneg hκ.le (hcum (u n) l)
      simp only [E, lid, Function.comp]; linarith
    by_cases hyt : y = ⊤
    · rw [hyt] at hy
      have hb : Tendsto (fun n => exp (u n).2) U atTop := tendsto_exp_atTop.comp (EReal.tendsto_coe_nhds_top_iff.1 hy)
      rcases U.em fun n => exp (u n).1 ≤ exp (u n).2 * xs with h | h
      · exact caseA h hb
      · have h' : ∀ᶠ n in (U : Filter ℕ), exp (u n).2 * xs ≤ exp (u n).1 := h.mono fun n hn => (not_le.1 hn).le
        exact caseB h' (tendsto_atTop_mono' _ h' (hb.atTop_mul_const hxs0))
    by_cases hxt : x = ⊤
    · rw [hxt] at hx
      have ha : Tendsto (fun n => exp (u n).1) U atTop := tendsto_exp_atTop.comp (EReal.tendsto_coe_nhds_top_iff.1 hx)
      rcases U.em fun n => exp (u n).2 * xs ≤ exp (u n).1 with h | h
      · exact caseB h ha
      · have h' : ∀ᶠ n in (U : Filter ℕ), exp (u n).1 ≤ exp (u n).2 * xs := h.mono fun n hn => (not_le.1 hn).le
        refine caseA h' (tendsto_atTop_mono' _ (h'.mono fun n hn => ?_) (ha.atTop_mul_const (inv_pos.2 hxs0)))
        rw [← div_eq_mul_inv, div_le_iff₀ hxs0]; exact hn
    obtain ⟨S, hS⟩ : ∃ S : ℝ, ∀ᶠ n in (U : Filter ℕ), (u n).2 ≤ S := by
      obtain ⟨S, hS, -⟩ := EReal.lt_iff_exists_real_btwn.1 (lt_top_iff_ne_top.2 hyt)
      exact ⟨S, (hy.eventually_lt_const hS).mono fun n hn => (EReal.coe_lt_coe_iff.1 hn).le⟩
    have hbd : ∀ᶠ n in (U : Filter ℕ), log (1 + exp (u n).2) ≤ log (1 + exp S) := hS.mono fun n hn => log_le_log (by positivity) (by linarith [exp_le_exp.2 hn])
    by_cases hyb : y = ⊥
    · -- the rate goes to 0
      rw [hyb] at hy
      have hb : Tendsto (fun n => exp (u n).2) U (𝓝 0) := tendsto_exp_atBot.comp (EReal.tendsto_coe_nhds_bot_iff.1 hy)
      have h3 : ∀ i, Tendsto (fun n => (F (u n)).haz (D.x i)) U (𝓝 0) := fun i => by
        have hx := hD.x_pos i
        have h4 : Tendsto (fun n => exp (u n).2 * D.x i) U (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨by simpa using hb.mul_const (D.x i), Eventually.of_forall fun n => mul_pos (exp_pos _) hx⟩
        have h5 : Tendsto (fun n => log (1 / (exp (u n).2 * D.x i))) U atTop := by
          have := tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp h4)
          exact this.congr fun n => by simp only [Function.comp, one_div, log_inv]
        have h6 : Tendsto (fun n => exp 1 / D.x i / log (1 / (exp (u n).2 * D.x i))) U (𝓝 0) := tendsto_const_nhds.div_atTop h5
        refine squeeze_zero' (Eventually.of_forall fun n => (hpos (u n) i).le) ?_ h6
        filter_upwards [(tendsto_nhdsWithin_iff.1 h4).1.eventually_lt_const one_pos] with n hn using haz_small (exp_pos _) (exp_pos _) hx hn
      have h7 : Tendsto (fun n => ∑ i ∈ B1, w1 i * (F (u n)).haz (D.x i)) U (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨by
        have := tendsto_finsetSum B1 fun i _ => (h3 i).const_mul (w1 i)
        simpa using this, Eventually.of_forall fun n => hfirst0 (u n)⟩
      have h8 := (tendsto_log_nhdsGT_zero.comp h7).const_mul_atBot hnf
      refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ (C + A + N * log (1 + exp S)) h8)
      filter_upwards [hbd] with n hn
      have h9 := hsum (u n)
      have h10 := mul_le_mul_of_nonneg_left hn hN0
      have h11 := mul_nonneg hκ.le (hcum (u n) l)
      simp only [E, lid, Function.comp]; linarith
    · -- the shape goes to 0, and the rate does not
      have hxb : x = ⊥ := by tauto
      rw [hxb] at hx
      have ha : Tendsto (fun n => exp (u n).1) U (𝓝 0) := tendsto_exp_atBot.comp (EReal.tendsto_coe_nhds_bot_iff.1 hx)
      obtain ⟨s, hs⟩ : ∃ s : ℝ, ∀ᶠ n in (U : Filter ℕ), s ≤ (u n).2 := by
        obtain ⟨s, -, hs⟩ := EReal.lt_iff_exists_real_btwn.1 (bot_lt_iff_ne_bot.2 hyb)
        exact ⟨s, (hy.eventually_const_lt hs).mono fun n hn => (EReal.coe_lt_coe_iff.1 hn).le⟩
      have hGam : Tendsto (fun n => log (Gamma (exp (u n).1))) U atTop := by
        refine tendsto_log_atTop.comp ?_
        have h3 : Tendsto (fun n => Gamma (exp (u n).1 + 1)) U (𝓝 (Gamma (0 + 1))) := by
          have : ContinuousAt Gamma (0 + 1) := (differentiableAt_Gamma fun m => by have : (0 : ℝ) ≤ m := Nat.cast_nonneg m; linarith).continuousAt
          exact this.tendsto.comp (ha.add_const 1)
        rw [zero_add, Gamma_one] at h3
        have h4 : Tendsto (fun n => (exp (u n).1)⁻¹) U atTop := tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨ha, Eventually.of_forall fun n => exp_pos _⟩)
        refine (h3.pos_mul_atTop one_pos h4).congr fun n => ?_
        rw [Gamma_add_one (exp_ne_zero _)]; field_simp
      set t0 := exp s * D.x l with ht0
      have ht00 : 0 < t0 := by positivity
      refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ (C + D.n f * log W + A + (D.n f + N) * log (1 + exp S) + κ * log (1 + 1 / t0)) (tendsto_neg_atTop_atBot.comp (hGam.const_mul_atTop hκ)))
      filter_upwards [hbd, hs, ha.eventually_lt_const one_pos] with n n1 n2 n3
      have h5 : log (Gamma (exp (u n).1)) - log (1 + 1 / t0) ≤ (F (u n)).cum (D.x l) :=
        cum_small_shape (exp_pos _) n3.le (exp_pos _) hxl ht00 (mul_le_mul_of_nonneg_right (exp_le_exp.2 n2) hxl.le)
      have h6 := mul_le_mul_of_nonneg_left h5 hκ.le
      have h7 := mul_le_mul_of_nonneg_left (hfirst (u n)) hnf.le
      have h8 := hsum (u n)
      have h9 := mul_le_mul_of_nonneg_left n1 (add_nonneg hnf.le hN0)
      simp only [E, lid, Function.comp]; linarith
  have hcont : ∀ i, Continuous fun θ : ℝ × ℝ => gammaAbove (exp θ.1) (exp θ.2 * D.x i) := fun i => gammaAbove_continuous (hD.x_pos i)
  have hup : ∀ (θ : ℝ × ℝ) i, 0 < gammaAbove (exp θ.1) (exp θ.2 * D.x i) := fun θ i => gammaAbove_pos (exp_pos _) (mul_pos (exp_pos _) (hD.x_pos i))
  have hG : Continuous fun θ : ℝ × ℝ => Gamma (exp θ.1) := continuous_iff_continuousAt.2 fun θ => by
    have h3 : ContinuousAt Gamma (exp θ.1) := (differentiableAt_Gamma fun m => by have : (0 : ℝ) ≤ m := Nat.cast_nonneg m; have := exp_pos θ.1; linarith).continuousAt
    exact h3.comp (f := fun θ : ℝ × ℝ => exp θ.1) (by fun_prop)
  obtain ⟨θ, β, hfin, hmax⟩ := best_of_falls hD hi (F := F)
    (fun i => by
      refine Continuous.div (Continuous.mul (Continuous.rpow (by fun_prop) (by fun_prop) fun θ => Or.inl ?_) (by fun_prop)) (continuous_const.mul (hcont i)) fun θ => ?_
      · exact (mul_pos (exp_pos _) (hD.x_pos i)).ne'
      · exact (mul_pos (hD.x_pos i) (hup θ i)).ne')
    (fun i => ((hcont i).div hG fun θ => (Gamma_pos_of_pos (exp_pos _)).ne').log (fun θ => (div_pos (hup θ i) (Gamma_pos_of_pos (exp_pos _))).ne') |>.neg)
    hpos hcum (E := E) (fun θ β hf' => hceil _ β (hpos θ) (hcum θ) hf') hfall
  refine ⟨_, _, β, exp_pos θ.1, exp_pos θ.2, hfin, fun a' b' β' ha hb hf' => ?_⟩
  have := hmax (log a', log b') β'
  simp only [F, exp_log ha, exp_log hb] at this
  exact this hf'

end Surpyval.AdditiveGammaBest

#print axioms Surpyval.AdditiveGammaBest.additive_gamma_best_exists
