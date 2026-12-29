import SurpyvalProofs.GrowthInflectionLimits

/-!
# `InflectionS`: the complete list of the limits, and when there is a best curve

Theorem 9 of `docs/proofs/growth.rst`. `Way` is the list of the page: `flat` its case 1, `edge` and `corner` its 2, `start` its 3, `rising` its 4 and `steep` its 5 (where `b` and `m` both go to a constant rate it is `flat`). `growth_limits` says that the list is complete, `growth_limit_values` what `P` tends to in the cases with a rate at the end, and `growth_best_exists` that there is a best curve if some curve is above the upper limit of `P` along each of them.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthInflectionWays

open GrowthRates GrowthInflectionCurve GrowthInflectionModel GrowthInflectionBeyond GrowthInflectionLimits

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-! ## The rates at the edges -/

lemma aa_edge {b s t : ℝ} (hs : 0 < s) : aa b (1 / ee b s) (t - s) * ee b s = exp (-(b * (t - s))) * ee b t := by
  have p := (ee_pos b hs).ne'
  have e : ee b t = ee b s + exp (b * s) * ee b (t - s) := by
    unfold ee
    have c : Continuous fun y => exp (b * y) := by fun_prop
    rw [← intervalIntegral.integral_add_adjacent_intervals (c.intervalIntegrable 0 s) (c.intervalIntegrable s t), ← intervalIntegral.integral_const_mul]
    congr 1
    have := intervalIntegral.integral_comp_add_right (a := 0) (b := t - s) (fun y => exp (b * y)) s
    rw [zero_add, sub_add_cancel] at this
    rw [← this]; exact intervalIntegral.integral_congr fun y _ => by simp only [← exp_add]; ring_nf
  have m := ee_mul b (t - s)
  have m2 := ee_mul b s
  have x : exp (-(b * (t - s))) * exp (b * (t - s)) = 1 := by rw [← exp_add]; simp
  have y : exp (b * s) = b * ee b s + 1 := by linarith
  unfold aa
  rw [ee_neg, e, y, add_mul, one_mul, mul_right_comm, one_div, inv_mul_cancel₀ p]
  linear_combination (-(ee b s)) * x - exp (-(b * (t - s))) * ee b s * m

lemma edge_rate {b s t : ℝ} (hs : 0 < s) (ht : s ≤ t) : 0 < aa b (1 / ee b s) (t - s) ∧ unitR b (1 / ee b s) (t - s) = exp (b * (t - s)) * ee b s ^ 2 / ee b t ^ 2 := by
  have p := ee_pos b hs
  have q := ee_pos b (hs.trans_le ht)
  have e := aa_edge (b := b) (t := t) hs
  have a : aa b (1 / ee b s) (t - s) = exp (-(b * (t - s))) * ee b t / ee b s := by rw [← e, mul_div_cancel_right₀ _ p.ne']
  refine ⟨by rw [a]; positivity, ?_⟩
  have x : exp (b * (t - s)) = (exp (-(b * (t - s))))⁻¹ := by rw [← exp_neg, neg_neg]
  unfold unitR; rw [a, x]
  have := exp_pos (-(b * (t - s)))
  field_simp

lemma rise_rate (b u : ℝ) : aa b (-b) u = exp (-(b * u)) ∧ unitR b (-b) u = exp (b * u) := by
  have a : aa b (-b) u = exp (-(b * u)) := by unfold aa; rw [ee_mul, ← neg_mul]; ring
  refine ⟨a, ?_⟩
  unfold unitR; rw [a, sq, div_mul_eq_div_div, div_self (exp_pos _).ne', one_div, ← exp_neg, neg_neg]

lemma flat_rate (τ u : ℝ) : aa 0 τ u = 1 + τ * u ∧ unitR 0 τ u = 1 / (1 + τ * u) ^ 2 := by
  have a : aa 0 τ u = 1 + τ * u := by unfold aa; rw [neg_zero, ee_flat]
  exact ⟨a, by unfold unitR; rw [a]; simp⟩

lemma sinh_rate {b t : ℝ} (hb : 0 < b) : 1 / sinh (b * t / 2) ^ 2 = 4 / b ^ 2 * (exp (b * t) / ee b t ^ 2) := by
  have x : exp (b * t) = exp (b * t / 2) ^ 2 := by rw [← exp_natCast_mul]; push_cast; ring_nf
  have y : exp (-(b * t / 2)) = (exp (b * t / 2))⁻¹ := exp_neg _
  rw [ee_eq hb.ne', sinh_eq, x, y]
  have p := exp_pos (b * t / 2)
  rcases eq_or_ne (exp (b * t / 2) ^ 2 - 1) 0 with z | z
  · have : exp (b * t / 2) - (exp (b * t / 2))⁻¹ = 0 := by field_simp; linarith
    rw [z, this]; simp
  · have : exp (b * t / 2) - (exp (b * t / 2))⁻¹ ≠ 0 := fun h0 => z (by field_simp at h0; linarith)
    field_simp; ring

/-! ## The list is complete -/

lemma ee_zero (b : ℝ) : ee b 0 = 0 := by simp [ee]

lemma sig_eq {b ψ : ℝ} (hψ : -1 < ψ) : sig (b, ψ) = hOf 0 b ψ + b / 2 := by
  have : 1 + ψ ≠ 0 := by linarith
  unfold sig hOf; simp only [mul_zero, neg_zero, exp_zero, mul_one]; field_simp; ring

/-- Where `h` goes to infinity all that a system watched from 0 expects is at once. -/
lemma start_share {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) {B : ℝ} (tb : Tendsto (fun n => (u n).1) atTop (𝓝 B)) (th : Tendsto (fun n => hOf 0 (u n).1 (u n).2) atTop atTop) {t T : ℝ} (ht : 0 < t) (hT : t < T) :
    Tendsto (fun n => (∫ v in t..T, infl (u n).1 (u n).2 v) / ∫ v in (0:ℝ)..T, infl (u n).1 (u n).2 v) atTop (𝓝 0) := by
  have lim : Tendsto (fun n => 1 / aa (u n).1 (hOf 0 (u n).1 (u n).2) (t - 0)) atTop (𝓝 0) := by
    have a : Tendsto (fun n => 1 + hOf 0 (u n).1 (u n).2 * ee (-(u n).1) (t - 0)) atTop atTop :=
      tendsto_atTop_add_const_left _ _ (th.atTop_mul_pos (ee_pos (-B) (by simpa using ht)) (ee_tend tb.neg tendsto_const_nhds))
    exact tendsto_const_nhds.div_atTop a
  refine squeeze_zero (fun n => ?_) (fun n => ?_) lim
  · exact div_nonneg (intervalIntegral.integral_nonneg hT.le fun v hv => (infl_pos (hu n).1 (hu n).2 (ht.le.trans hv.1)).le) (intervalIntegral.integral_nonneg (ht.trans hT).le fun v hv => (infl_pos (hu n).1 (hu n).2 hv.1).le)
  · set b := (u n).1
    set h := hOf 0 b (u n).2
    have hb : 0 < b := (hu n).1
    have f := fun v (hv : 0 ≤ v) => infl_unit le_rfl hb (hu n).2 hv
    set c := b * (1 + (u n).2) * exp (-(b * 0)) / (1 + (u n).2 * exp (-(b * 0))) ^ 2 with ec
    have hc : 0 < c := by have : 0 < 1 + (u n).2 := by linarith [(hu n).2]
                          rw [ec]; simp only [mul_zero, neg_zero, exp_zero, mul_one]; positivity
    have i : ∀ l, 0 ≤ l → l ≤ T → ∫ v in l..T, infl b (u n).2 v = c * ((ee (-b) (T - 0) - ee (-b) (l - 0)) / (aa b h (l - 0) * aa b h (T - 0))) := fun l hl hr => by
      rw [← unit_int hr fun v hv => (f v (hl.trans hv.1)).1, ← intervalIntegral.integral_const_mul]
      exact intervalIntegral.integral_congr fun v hv => by rw [uIcc_of_le hr] at hv; exact (f v (hl.trans hv.1)).2
    have at' : 0 < aa b h (t - 0) := (f t ht.le).1
    have aT : 0 < aa b h (T - 0) := (f T (ht.trans hT).le).1
    have a0 : aa b h (0 - 0) = 1 := by unfold aa; rw [sub_zero, ee_zero]; ring
    rw [i t ht.le hT.le, i 0 le_rfl (ht.trans hT).le, a0, one_mul]
    simp only [sub_zero, ee_zero] at at' aT ⊢
    have eT : 0 < ee (-b) T := ee_pos _ (by linarith)
    have et : 0 < ee (-b) t := ee_pos _ ht
    rw [mul_div_mul_left _ _ hc.ne', div_div_div_eq, div_le_div_iff₀ (by positivity) at']
    have : (ee (-b) T - ee (-b) t) * aa b h T * aa b h t ≤ ee (-b) T * aa b h T * aa b h t :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by linarith) aT.le) at'.le
    linarith

/-- The place of the closed chart that a sequence of curves tends to, by its kind. -/
lemma way_of_place {s : ℝ} (hs : 0 ≤ s) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) (no : ∀ p ∈ Shapes, ¬ Tendsto u atTop (𝓝 p)) {B H : ℝ} (tb : Tendsto (fun n => (u n).1) atTop (𝓝 B)) (th : Tendsto (fun n => hOf s (u n).1 (u n).2) atTop (𝓝 H)) : Way s u := by
  have B0 : 0 ≤ B := ge_of_tendsto' tb fun n => (hu n).1.le
  have r := fun n => hOf_range hs (hu n).1 (hu n).2
  have H1 : -B ≤ H := le_of_tendsto_of_tendsto' tb.neg th fun n => (r n).1.le
  have H2 : H * ee B s ≤ 1 := le_of_tendsto' (th.mul (ee_tend tb tendsto_const_nhds)) fun n => (r n).2.le
  have tψ : H + B ≠ 0 → Tendsto (fun n => (u n).2) atTop (𝓝 (psiOf s B H)) := fun ne => by
    have : Tendsto (fun n => psiOf s (u n).1 (hOf s (u n).1 (u n).2)) atTop (𝓝 (psiOf s B H)) := by
      unfold psiOf; exact ((th.mul ((tb.mul_const s).rexp)).neg).div (th.add tb) ne
    exact this.congr fun n => psi_h hs (hu n).1 (hu n).2
  have both : ∀ {q}, Tendsto (fun n => (u n).2) atTop (𝓝 q) → Tendsto u atTop (𝓝 (B, q)) := fun t => tb.prodMk_nhds t
  -- the edge `ψ = -1`
  have side : H * ee B s = 1 → 0 < s ∧ H = 1 / ee B s ∧ psiOf s B H = -1 ∧ H + B ≠ 0 := fun e => by
    have s0 : 0 < s := by
      rcases hs.eq_or_lt with z | z
      · rw [← z, ee_zero, mul_zero] at e; norm_num at e
      · exact z
    have p := ee_pos B s0
    have eH : H = 1 / ee B s := by rw [eq_div_iff p.ne']; exact e
    have H0 : 0 < H := by rw [eH]; positivity
    have q : 0 < H + B := by linarith
    refine ⟨s0, eH, ?_, q.ne'⟩
    unfold psiOf
    rw [div_eq_iff q.ne']
    have := ee_mul B s
    linear_combination H * this - B * e
  rcases B0.eq_or_lt with z | z
  · subst z
    rw [neg_zero] at H1
    rw [ee_flat] at H2 side
    rcases H2.eq_or_lt with e | e
    · obtain ⟨s0, eH, eψ, ne⟩ := side e
      have eH' : H = 1 / ee 0 s := by rw [ee_flat]; exact eH
      refine Way.corner s0 (by have := both (tψ ne); rwa [eψ] at this) (toward_of hs hu (b := 0) (h := H) (C := (s ^ 2)⁻¹) (by positivity) tb th (fun t ht => ?_) fun t ht => ?_)
      · rw [eH']; exact (edge_rate s0 ht).1.ne'
      · rw [eH', (edge_rate s0 ht).2]; simp only [ee_flat, zero_mul, exp_zero, one_mul]; field_simp
    · refine Way.flat H H1 e tb (toward_of hs hu (b := 0) (h := H) one_pos tb th (fun t ht => ?_) fun t ht => ?_)
      · rw [(flat_rate _ _).1]; have := mul_nonneg H1 (sub_nonneg.2 ht); linarith
      · rw [(flat_rate _ _).2, one_mul]
  · rcases H1.eq_or_lt with e | e
    · refine Way.rising B z tb ?_ (toward_of hs hu (b := B) (h := H) (C := exp (B * s)) (exp_pos _) tb th (fun t ht => ?_) fun t ht => ?_)
      · have : Tendsto (fun n => psiOf s (u n).1 (hOf s (u n).1 (u n).2)) atTop atTop := by
          unfold psiOf
          have num : Tendsto (fun n => -(hOf s (u n).1 (u n).2 * exp ((u n).1 * s))) atTop (𝓝 (-(H * exp (B * s)))) := (th.mul ((tb.mul_const s).rexp)).neg
          have den : Tendsto (fun n => hOf s (u n).1 (u n).2 + (u n).1) atTop (𝓝[>] 0) := by
            refine tendsto_nhdsWithin_iff.2 ⟨?_, Eventually.of_forall fun n => mem_Ioi.2 (by linarith [(r n).1])⟩
            have := th.add tb; rwa [← e, neg_add_cancel] at this
          have p : 0 < -(H * exp (B * s)) := by rw [← e]; have := mul_pos z (exp_pos (B * s)); linarith
          simp only [div_eq_mul_inv]
          exact num.pos_mul_atTop p den.inv_tendsto_nhdsGT_zero
        exact this.congr fun n => psi_h hs (hu n).1 (hu n).2
      · rw [← e, (rise_rate _ _).1]; exact (exp_pos _).ne'
      · rw [← e, (rise_rate _ _).2, ← exp_add]; ring_nf
    · rcases H2.eq_or_lt with f | f
      · obtain ⟨s0, eH, eψ, ne⟩ := side f
        have p := ee_pos B s0
        refine Way.edge B s0 z (by have := both (tψ ne); rwa [eψ] at this) (toward_of hs hu (b := B) (h := H) (C := 4 / B ^ 2 * (exp (B * s) / ee B s ^ 2)) (by positivity) tb th (fun t ht => ?_) fun t ht => ?_)
        · rw [eH]; exact (edge_rate s0 ht).1.ne'
        · have q := ee_pos B (s0.trans_le ht)
          have x : exp (B * t) = exp (B * s) * exp (B * (t - s)) := by rw [← exp_add]; ring_nf
          rw [eH, (edge_rate s0 ht).2, sinh_rate z, x]; field_simp
      · exact absurd (both (tψ (by linarith))) (no _ ⟨z, psiOf_gt z e f⟩)

/-- **Theorem 9** of growth.rst: the list is complete. A sequence of curves along which no subsequence tends to a curve of the model has a subsequence that is one of `Way`. -/
theorem growth_limits {s : ℝ} (hs : 0 ≤ s) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) (no : ∀ φ : ℕ → ℕ, StrictMono φ → ∀ p ∈ Shapes, ¬ Tendsto (u ∘ φ) atTop (𝓝 p)) : ∃ φ : ℕ → ℕ, StrictMono φ ∧ Way s (u ∘ φ) := by
  by_cases hM : ∃ M, ∃ᶠ n in atTop, (u n).1 ≤ M
  · obtain ⟨M, hM⟩ := hM
    obtain ⟨φ, hφ, bM⟩ := extraction_of_frequently_atTop hM
    obtain ⟨B, -, χ, hχ, tb⟩ := isCompact_Icc.tendsto_subseq (x := fun n => (u (φ n)).1) (s := Icc 0 M) fun n => ⟨(hu _).1.le, bM n⟩
    have tb : Tendsto (fun n => (u (φ (χ n))).1) atTop (𝓝 B) := tb
    by_cases hK : ∃ K, ∃ᶠ n in atTop, hOf s (u (φ (χ n))).1 (u (φ (χ n))).2 ≤ K
    · obtain ⟨K, hK⟩ := hK
      obtain ⟨ω, hω, hK⟩ := extraction_of_frequently_atTop hK
      obtain ⟨H, -, ζ, hζ, th⟩ := isCompact_Icc.tendsto_subseq (x := fun n => hOf s (u (φ (χ (ω n)))).1 (u (φ (χ (ω n)))).2) (s := Icc (-M) K) fun n =>
        ⟨by have := (hOf_range hs (hu (φ (χ (ω n)))).1 (hu (φ (χ (ω n)))).2).1; have := bM (χ (ω n)); linarith, hK n⟩
      have sm : StrictMono fun n => φ (χ (ω (ζ n))) := hφ.comp (hχ.comp (hω.comp hζ))
      exact ⟨_, sm, way_of_place hs (fun n => hu _) (fun p hp => no _ sm p hp) (tb.comp (hω.comp hζ).tendsto_atTop) th⟩
    · have th : Tendsto (fun n => hOf s (u (φ (χ n))).1 (u (φ (χ n))).2) atTop atTop := by
        push Not at hK
        exact tendsto_atTop.2 fun K => (hK K).mono fun n hn => hn.le
      have s0 : s = 0 := by
        by_contra hne
        have p : 0 < s := lt_of_le_of_ne hs (Ne.symm hne)
        obtain ⟨n, hn⟩ := (th.eventually_gt_atTop (1 / s)).exists
        have r := (hOf_range hs (hu (φ (χ n))).1 (hu (φ (χ n))).2).2
        have q : 0 < hOf s (u (φ (χ n))).1 (u (φ (χ n))).2 := (one_div_pos.2 p).trans hn
        have := mul_le_mul_of_nonneg_left (le_ee (hu (φ (χ n))).1.le hs) q.le
        rw [div_lt_iff₀ p] at hn; linarith
      subst s0
      refine ⟨fun n => φ (χ n), hφ.comp hχ, Way.start B rfl (ge_of_tendsto' tb fun n => (hu _).1.le) tb ?_ fun t T h1 h2 => start_share (fun n => hu _) tb th h1 h2⟩
      refine tendsto_atTop_mono (fun n => ?_) th
      have := sig_eq (b := (u (φ (χ n))).1) (hu (φ (χ n))).2
      have := (hu (φ (χ n))).1
      show _ ≤ sig (u (φ (χ n)))
      linarith
  · push Not at hM
    exact ⟨id, strictMono_id, Way.steep (tendsto_atTop.2 fun K => (hM K).mono fun n hn => hn.le)⟩

/-! ## What `P` tends to -/

/-- The place in the chart is known from the rates. -/
lemma place_of_toward {s : ℝ} (hs : 0 ≤ s) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) {B H C : ℝ} (hC : 0 < C) {g : ℝ → ℝ} (tb : Tendsto (fun n => (u n).1) atTop (𝓝 B)) (tw : Toward s u g)
    (pos : ∀ t, s ≤ t → 0 < aa B H (t - s)) (e : ∀ t, s ≤ t → C * unitR B H (t - s) = g t) : Tendsto (fun n => hOf s (u n).1 (u n).2) atTop (𝓝 H) := by
  obtain ⟨c, hc, tc⟩ := tw
  set h := fun n => hOf s (u n).1 (u n).2 with eh
  let f := fun n => (u n).1 * (1 + (u n).2) * exp (-((u n).1 * s)) / (1 + (u n).2 * exp (-((u n).1 * s))) ^ 2
  have E : ∀ t, s ≤ t → Tendsto (fun n => c n * f n * unitR (u n).1 (h n) (t - s)) atTop (𝓝 (C * unitR B H (t - s))) := fun t ht => by
    rw [e t ht]; refine (tc t ht).congr fun n => ?_
    rw [(infl_unit hs (hu n).1 (hu n).2 ht).2]
    simp only [f, eh]; ring
  have u0 : ∀ b h, unitR b h (s - s) = 1 := fun b h => by unfold unitR aa; rw [sub_self, ee_zero]; simp
  have F : Tendsto (fun n => c n * f n) atTop (𝓝 C) := by simpa only [u0, mul_one] using E s le_rfl
  have one := s + 1
  have hu1 : s ≤ s + 1 := by linarith
  have U : Tendsto (fun n => unitR (u n).1 (h n) (s + 1 - s)) atTop (𝓝 (unitR B H (s + 1 - s))) := by
    have := (E (s + 1) hu1).div F hC.ne'
    rw [mul_div_cancel_left₀ _ hC.ne'] at this
    refine this.congr' ?_
    filter_upwards [F.eventually (lt_mem_nhds hC)] with n hn
    exact mul_div_cancel_left₀ _ (ne_of_gt hn)
  rw [add_sub_cancel_left] at U
  have aB : 0 < aa B H 1 := by have := pos (s + 1) hu1; rwa [add_sub_cancel_left] at this
  have an : ∀ n, 0 < aa (u n).1 (h n) 1 := fun n => by have := (infl_unit hs (hu n).1 (hu n).2 hu1).1; rwa [add_sub_cancel_left] at this
  have A : Tendsto (fun n => aa (u n).1 (h n) 1) atTop (𝓝 (aa B H 1)) := by
    have k : ∀ b h, 0 < aa b h 1 → √(exp (-(b * 1)) / unitR b h 1) = aa b h 1 := fun b h p => by
      unfold unitR; rw [div_div_eq_mul_div, mul_div_cancel_left₀ _ (exp_pos _).ne', sqrt_sq p.le]
    have uB : unitR B H 1 ≠ 0 := (div_pos (exp_pos _) (pow_pos aB 2)).ne'
    have := (((tb.mul_const 1).neg.rexp).div U uB).sqrt
    rw [k _ _ aB] at this
    exact this.congr fun n => k _ _ (an n)
  have p1 : ∀ b, 0 < ee (-b) 1 := fun b => ee_pos _ one_pos
  have back : ∀ b h, (aa b h 1 - 1) / ee (-b) 1 = h := fun b h => by unfold aa; rw [add_sub_cancel_left, mul_div_cancel_right₀ _ (p1 b).ne']
  have := (A.sub_const 1).div (ee_tend tb.neg (tendsto_const_nhds (x := (1:ℝ)))) (p1 B).ne'
  rw [back] at this
  exact this.congr fun n => back _ _

lemma value_of_place (h : D.Legal) {s : ℝ} (hs : From D s) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) {B H C : ℝ} (hC : 0 < C) {g : ℝ → ℝ} (tb : Tendsto (fun n => (u n).1) atTop (𝓝 B)) (th : Tendsto (fun n => hOf s (u n).1 (u n).2) atTop (𝓝 H))
    (pos : ∀ t, s ≤ t → 0 < aa B H (t - s)) (e : ∀ t, s ≤ t → C * unitR B H (t - s) = g t) : Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop (𝓝 (profile D g)) := by
  have up : Up s (B, H) := pos
  have t := unit_tends h hs (u := fun n => ((u n).1, hOf s (u n).1 (u n).2)) (p := (B, H)) (fun n => (infl_profile h hs (hu n).1 (hu n).2).1) up (tb.prodMk_nhds th)
  have fin := unit_finite h hs up
  have e' : ∀ t, s ≤ t → g t = C * unitR B H (t - s) := fun t ht => (e t ht).symm
  have v := (profile_of h hs hC e' fin).2
  rw [v]
  exact t.congr fun n => (infl_profile h hs (hu n).1 (hu n).2).2.symm

/-- `P` is continuous over the model. -/
lemma value_inside (h : D.Legal) {s : ℝ} (hs : From D s) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) {p : ℝ × ℝ} (hp : p ∈ Shapes) (t : Tendsto u atTop (𝓝 p)) : Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop (𝓝 (profile D (infl p.1 p.2))) := by
  have ds := denom_pos hp.1 hp.2 hs.1
  have p2 : 0 < 1 + p.2 := by linarith [hp.2]
  have p1 := hp.1
  have ex : Tendsto (fun n => exp (-((u n).1 * s))) atTop (𝓝 (exp (-(p.1 * s)))) := (t.fst_nhds.mul_const s).neg.rexp
  have th : Tendsto (fun n => hOf s (u n).1 (u n).2) atTop (𝓝 (hOf s p.1 p.2)) := by
    unfold hOf
    exact (((t.snd_nhds.mul t.fst_nhds).mul ex).neg).div ((t.snd_nhds.mul ex).const_add 1) ds.ne'
  have c : 0 < p.1 * (1 + p.2) * exp (-(p.1 * s)) / (1 + p.2 * exp (-(p.1 * s))) ^ 2 := by positivity
  exact value_of_place h hs hu c t.fst_nhds th (fun t ht => (infl_unit hs.1 hp.1 hp.2 ht).1) fun t ht => (infl_unit hs.1 hp.1 hp.2 ht).2.symm

/-- What `P` tends to along each of the ways that end at a rate: `P` of that rate. -/
theorem growth_limit_values (h : D.Legal) {s : ℝ} (hs : From D s) {u : ℕ → ℝ × ℝ} (hu : ∀ n, u n ∈ Shapes) :
    (∀ τ, 0 ≤ τ → Tendsto (fun n => (u n).1) atTop (𝓝 0) → Toward s u (fun t => 1 / (1 + τ * (t - s)) ^ 2) → Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop (𝓝 (profile D fun t => 1 / (1 + τ * (t - s)) ^ 2))) ∧
    (0 < s → ∀ b, 0 < b → Tendsto (fun n => (u n).1) atTop (𝓝 b) → Toward s u (fun t => 1 / sinh (b * t / 2) ^ 2) → Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop (𝓝 (profile D fun t => 1 / sinh (b * t / 2) ^ 2))) ∧
    (0 < s → Tendsto (fun n => (u n).1) atTop (𝓝 0) → Toward s u (fun t => 1 / t ^ 2) → Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop (𝓝 (profile D fun t => 1 / t ^ 2))) ∧
    (∀ b, Tendsto (fun n => (u n).1) atTop (𝓝 b) → Toward s u (fun t => exp (b * t)) → Tendsto (fun n => profile D (infl (u n).1 (u n).2)) atTop (𝓝 (profile D fun t => exp (b * t)))) := by
  refine ⟨fun τ hτ tb tw => ?_, fun s0 b hb tb tw => ?_, fun s0 tb tw => ?_, fun b tb tw => ?_⟩
  · have pos : ∀ t, s ≤ t → 0 < aa 0 τ (t - s) := fun t ht => by rw [(flat_rate _ _).1]; have := mul_nonneg hτ (sub_nonneg.2 ht); linarith
    have e : ∀ t, s ≤ t → 1 * unitR 0 τ (t - s) = 1 / (1 + τ * (t - s)) ^ 2 := fun t _ => by rw [(flat_rate _ _).2, one_mul]
    exact value_of_place h hs hu one_pos tb (place_of_toward hs.1 hu one_pos tb tw pos e) pos e
  · have p := ee_pos b s0
    have pos : ∀ t, s ≤ t → 0 < aa b (1 / ee b s) (t - s) := fun t ht => (edge_rate s0 ht).1
    have e : ∀ t, s ≤ t → 4 / b ^ 2 * (exp (b * s) / ee b s ^ 2) * unitR b (1 / ee b s) (t - s) = 1 / sinh (b * t / 2) ^ 2 := fun t ht => by
      have q := ee_pos b (s0.trans_le ht)
      have x : exp (b * t) = exp (b * s) * exp (b * (t - s)) := by rw [← exp_add]; ring_nf
      rw [(edge_rate s0 ht).2, sinh_rate hb, x]; field_simp
    have hC : 0 < 4 / b ^ 2 * (exp (b * s) / ee b s ^ 2) := by positivity
    exact value_of_place h hs hu hC tb (place_of_toward hs.1 hu hC tb tw pos e) pos e
  · have pos : ∀ t, s ≤ t → 0 < aa 0 (1 / ee 0 s) (t - s) := fun t ht => (edge_rate s0 ht).1
    have e : ∀ t, s ≤ t → (s ^ 2)⁻¹ * unitR 0 (1 / ee 0 s) (t - s) = 1 / t ^ 2 := fun t ht => by
      have := s0.trans_le ht
      rw [(edge_rate s0 ht).2]; simp only [ee_flat, zero_mul, exp_zero, one_mul]; field_simp
    have hC : 0 < (s ^ 2)⁻¹ := by positivity
    exact value_of_place h hs hu hC tb (place_of_toward hs.1 hu hC tb tw pos e) pos e
  · have pos : ∀ t, s ≤ t → 0 < aa b (-b) (t - s) := fun t ht => by rw [(rise_rate _ _).1]; exact exp_pos _
    have e : ∀ t, s ≤ t → exp (b * s) * unitR b (-b) (t - s) = exp (b * t) := fun t _ => by rw [(rise_rate _ _).2, ← exp_add]; ring_nf
    exact value_of_place h hs hu (exp_pos _) tb (place_of_toward hs.1 hu (exp_pos _) tb tw pos e) pos e

/-! ## A best curve -/

/-- No curve of the model is higher. -/
def BestInflection (D : History ι κ σ) (a b ψ : ℝ) : Prop := 0 < a ∧ (b, ψ) ∈ Shapes ∧ ∀ a' b' ψ', 0 < a' → (b', ψ') ∈ Shapes → growthLik D (infl b' ψ') a' ≤ growthLik D (infl b ψ) a

/-- A best curve is a highest point of `P`, with the scale of Theorem 1. -/
theorem inflection_best_iff (h : D.Legal) {a b ψ : ℝ} : BestInflection D a b ψ ↔ (b, ψ) ∈ Shapes ∧ a = D.N / D.G (infl b ψ) ∧ ∀ p ∈ Shapes, profile D (infl p.1 p.2) ≤ profile D (infl b ψ) := by
  have fin : ∀ p ∈ Shapes, D.Finite (infl p.1 p.2) := fun p hp => (infl_finite h hp.1 hp.2).1
  have le : ∀ p ∈ Shapes, ∀ a', 0 < a' → growthLik D (infl p.1 p.2) a' ≤ profile D (infl p.1 p.2) + D.N * log D.N - D.N := fun p hp a' ha' => by
    rw [← (growth_best_scale h (fin p hp)).1]
    rcases eq_or_ne a' (D.N / D.G (infl p.1 p.2)) with e | e
    · rw [e]
    · exact ((growth_best_scale h (fin p hp)).2 a' ha' e).le
  have sp : ∀ p ∈ Shapes, 0 < D.N / D.G (infl p.1 p.2) := fun p hp => div_pos h.N_pos (fin p hp).over_all
  constructor
  · rintro ⟨ha, hs, hb⟩
    have ea : a = D.N / D.G (infl b ψ) := by
      by_contra hne
      exact absurd (hb _ _ _ (sp _ hs) hs) (not_le.2 ((growth_best_scale h (fin _ hs)).2 a ha hne))
    refine ⟨hs, ea, fun p hp => ?_⟩
    have := hb _ _ _ (sp p hp) hp
    rw [ea, (growth_best_scale h (fin _ hs)).1, (growth_best_scale h (fin p hp)).1] at this
    linarith
  · rintro ⟨hs, rfl, hb⟩
    have sp0 : 0 < D.N / D.G (infl b ψ) := sp (b, ψ) hs
    have f0 : D.Finite (infl b ψ) := fin (b, ψ) hs
    refine ⟨sp0, hs, fun a' b' ψ' ha' hp => ?_⟩
    have x : growthLik D (infl b' ψ') a' ≤ profile D (infl b' ψ') + D.N * log D.N - D.N := le (b', ψ') hp a' ha'
    have y : profile D (infl b' ψ') ≤ profile D (infl b ψ) := hb (b', ψ') hp
    rw [(growth_best_scale h f0).1]
    linarith

/-- **Theorem 9** of growth.rst: there is a best curve if some curve has a `P` above the upper limit of `P` along each of the ways. -/
theorem growth_best_exists (h : D.Legal) {s : ℝ} (hs : From D s) {p : ℝ × ℝ} (hp : p ∈ Shapes)
    (up : ∀ u : ℕ → ℝ × ℝ, (∀ n, u n ∈ Shapes) → Way s u → limsup (fun n => (profile D (infl (u n).1 (u n).2) : EReal)) atTop < profile D (infl p.1 p.2)) : ∃ a b ψ, BestInflection D a b ψ := by
  set F : ℝ × ℝ → ℝ := fun p => profile D (infl p.1 p.2) with eF
  suffices ∃ q ∈ Shapes, ∀ p ∈ Shapes, F p ≤ F q by
    obtain ⟨q, hq, top⟩ := this
    exact ⟨_, q.1, q.2, (inflection_best_iff h).2 ⟨hq, rfl, top⟩⟩
  obtain ⟨v, -, tv, hv⟩ := exists_seq_tendsto_sSup (S := (fun p => (F p : EReal)) '' Shapes) ⟨_, p, hp, rfl⟩ (OrderTop.bddAbove _)
  choose u hu eu using hv
  set M := sSup ((fun p => (F p : EReal)) '' Shapes)
  have tF : Tendsto (fun n => (F (u n) : EReal)) atTop (𝓝 M) := tv.congr fun n => (eu n).symm
  have leM : ∀ p ∈ Shapes, (F p : EReal) ≤ M := fun p hp => le_sSup ⟨p, hp, rfl⟩
  by_cases no : ∀ φ : ℕ → ℕ, StrictMono φ → ∀ p ∈ Shapes, ¬ Tendsto (u ∘ φ) atTop (𝓝 p)
  · obtain ⟨φ, hφ, w⟩ := growth_limits hs.1 hu no
    have := up _ (fun n => hu _) w
    have t : Tendsto (fun n => (F (u (φ n)) : EReal)) atTop (𝓝 M) := tF.comp hφ.tendsto_atTop
    have e : limsup (fun n => (F (u (φ n)) : EReal)) atTop = M := t.limsup_eq
    exact absurd ((leM p hp).trans_lt (lt_of_eq_of_lt e.symm this)) (lt_irrefl _)
  · push Not at no
    obtain ⟨φ, hφ, q, hq, t⟩ := no
    have a := (value_inside h hs (fun n => hu (φ n)) hq t)
    have a' : Tendsto (fun n => (F (u (φ n)) : EReal)) atTop (𝓝 (F q : EReal)) := EReal.tendsto_coe.2 a
    have e : M = F q := tendsto_nhds_unique (tF.comp hφ.tendsto_atTop) a'
    exact ⟨q, hq, fun p hp => by have x := leM p hp; rw [e] at x; exact EReal.coe_le_coe_iff.1 x⟩

end Surpyval.GrowthInflectionWays

#print axioms Surpyval.GrowthInflectionWays.growth_limits
#print axioms Surpyval.GrowthInflectionWays.growth_limit_values
#print axioms Surpyval.GrowthInflectionWays.inflection_best_iff
#print axioms Surpyval.GrowthInflectionWays.growth_best_exists
