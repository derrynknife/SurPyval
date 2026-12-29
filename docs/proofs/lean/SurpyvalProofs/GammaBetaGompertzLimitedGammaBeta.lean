import SurpyvalProofs.GammaBetaGompertzLimitedGompertz
import SurpyvalProofs.GammaBetaGompertzBetaOneSided
import SurpyvalProofs.GammaBetaGompertzHeldFits

/-!
# A limited share without exact failures: the Gamma and the Beta

Theorem 18 (ii) of `docs/proofs/gamma_beta_gompertz.rst` for the Gamma and the Beta: no failed row is an exact failure, and none runs to the end of the ages. There is a best answer exactly when some member is at least level with the best step. (Theorem 18 (i) for these two is in `LimitedShareSolved.lean`.)
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzLimited

open GammaDirectLaw GammaDirectScale GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzExists GammaBetaGompertzGamma

variable {rows : List Row} {E : Finset ℝ}

/-- The ages of a set, each far on one side of a place or the other but for one of them at most: the law has gathered at an age of the set. -/
lemma gathered_at (ne : E.Nonempty) {F : ℝ → ℝ} {y : ℝ → ℝ} {c δ ε : ℝ} (gap : ∀ x ∈ E, ∀ z ∈ E, x < z → y x + 2 * δ ≤ y z) (δ0 : 0 < δ) (lo : ∀ x ∈ E, y x ≤ c - δ → F x ≤ ε) (hi : ∀ x ∈ E, c + δ ≤ y x → 1 - F x ≤ ε) :
    ∃ t ∈ E, (∀ x ∈ E, x < t → F x ≤ ε) ∧ ∀ x ∈ E, t < x → 1 - F x ≤ ε := by
  by_cases k : (E.filter fun x => c - δ < y x).Nonempty
  · have m := Finset.mem_filter.1 ((E.filter fun x => c - δ < y x).min'_mem k)
    refine ⟨_, m.1, fun x hx h => lo x hx (not_lt.1 fun j => ?_), fun x hx h => hi x hx ?_⟩
    · exact absurd ((E.filter fun x => c - δ < y x).min'_le x (Finset.mem_filter.2 ⟨hx, j⟩)) (not_le.2 h)
    · have := gap _ m.1 x hx h; linarith [m.2]
  · refine ⟨E.max' ne, E.max'_mem ne, fun x hx h => lo x hx (not_lt.1 fun j => k ⟨x, Finset.mem_filter.2 ⟨hx, j⟩⟩), fun x hx h => absurd (E.le_max' x hx) (not_le.2 h)⟩

/-- A shape so high that an age `δ` away, on the log scale, from the middle has at most `ε` on its far side. -/
lemma gamma_sharp {δ ε : ℝ} (hδ : 0 < δ) (hε : 0 < ε) : ∃ κ₀ : ℝ, ∀ p : ℝ × ℝ, κ₀ ≤ p.1 → ∀ x, 0 < x → (log x ≤ p.2 - δ → 1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x ≤ ε) ∧ (p.2 + δ ≤ log x → gammaSurv (exp p.1) (exp (p.1 - p.2)) x ≤ ε) := by
  -- `phi` away from 0
  have pos : ∀ w : ℝ, w ≠ 0 → 0 < phi w := fun w hw => by unfold phi; linarith [add_one_lt_exp hw]
  have up : ∀ w, δ ≤ w → phi δ ≤ phi w := fun w hw => by
    unfold phi
    have a := add_one_le_exp (w - δ)
    have b : exp w = exp (w - δ) * exp δ := by rw [← exp_add]; congr 1; ring
    have c := one_le_exp hδ.le
    rw [b]; nlinarith
  have dn : ∀ w, w ≤ -δ → phi (-δ) ≤ phi w := fun w hw => by
    unfold phi
    have a := add_one_le_exp (w + δ)
    have b : exp w = exp (w + δ) * exp (-δ) := by rw [← exp_add]; congr 1; ring
    have c : exp (-δ) ≤ 1 := exp_le_one_iff.2 (by linarith)
    have d := exp_pos (-δ)
    rw [b]; nlinarith
  set m := min (phi δ) (phi (-δ)) with hm
  have m0 : 0 < m := lt_min (pos δ hδ.ne') (pos (-δ) (by linarith))
  have T : Tendsto (fun κ : ℝ => exp (-(exp κ * m))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_exp_atTop.atTop_mul_const m0)
  obtain ⟨κ₀, h⟩ := eventually_atTop.1 (T.eventually (gt_mem_nhds hε))
  refine ⟨κ₀, fun p hp x hx => ⟨fun k => ?_, fun k => ?_⟩⟩
  · rw [surv_at hx]
    refine (lower_le (exp_pos _)).trans (le_trans (exp_le_exp.2 (neg_le_neg ?_)) (h p.1 hp).le)
    rw [min_eq_left (by linarith)]
    exact mul_le_mul_of_nonneg_left ((min_le_right _ _).trans (dn _ (by linarith))) (exp_pos _).le
  · rw [surv_at hx]
    refine (upper_le (exp_pos _)).trans (le_trans (exp_le_exp.2 (neg_le_neg ?_)) (h p.1 hp).le)
    rw [max_eq_left (by linarith)]
    exact mul_le_mul_of_nonneg_left ((min_le_left _ _).trans (up _ (by linarith))) (exp_pos _).le

/-- The Gamma gathers at any age, and far out it has gathered at one or spread out flat. -/
lemma gamma_limited (ne : E.Nonempty) (pos : ∀ x ∈ E, 0 < x) : Limited E (univ : Set (ℝ × ℝ)) fun p => gammaSurv (exp p.1) (exp (p.1 - p.2)) := by
  -- the logs of the ages are apart
  obtain ⟨g, g0, gap⟩ : ∃ g > 0, ∀ x ∈ E, ∀ z ∈ E, x < z → g ≤ log z - log x := by
    classical
    obtain ⟨g, g0, gap⟩ := apart (E.image log)
    exact ⟨g, g0, fun x hx z hz h => gap _ (Finset.mem_image_of_mem _ hx) _ (Finset.mem_image_of_mem _ hz) (log_lt_log (pos x hx) h)⟩
  exact {
  ne := ne
  pos := pos
  start := fun p _ => gammaSurv_zero (exp_pos _) (exp_pos _)
  fall := fun p _ x y hx _ h => GammaBetaGompertzGammaOneSided.surv_falls (exp_pos _) (exp_pos _) (hx.elim (fun e => e.ge) fun k => (pos x k).le) h
  live := fun p _ x hx => gammaSurv_pos (exp_pos _) (exp_pos _) (pos x hx).le
  cont := fun x hx => by
    have c := (GammaBetaGompertzHeld.gamma_surv_cont (pos x hx)).comp (by fun_prop : Continuous fun p : ℝ × ℝ => (p.1, p.1 - p.2))
    exact c.continuousOn
  gathers := fun t ht α h0 h1 ε hε => by
    set δ := g / 2 with hδ
    have δ0 : 0 < δ := by positivity
    obtain ⟨κ₀, sharp⟩ := gamma_sharp (δ := δ / 2) (ε := min ε (min (α / 2) ((1 - α) / 2))) (by positivity) (lt_min hε (lt_min (by linarith) (by linarith)))
    obtain ⟨r, hr, e⟩ := rate_exists (exp_pos κ₀) (pos t ht) (by linarith : 0 < 1 - α) (by linarith)
    have er : exp (κ₀ - (κ₀ - log r)) = r := by rw [sub_sub_cancel, exp_log hr]
    set θ := κ₀ - log r with hθ
    have k := sharp (κ₀, θ) le_rfl
    simp only [er] at k
    have le1 : min ε (min (α / 2) ((1 - α) / 2)) ≤ ε := min_le_left _ _
    have le2 : min ε (min (α / 2) ((1 - α) / 2)) ≤ α / 2 := (min_le_right _ _).trans (min_le_left _ _)
    have le3 : min ε (min (α / 2) ((1 - α) / 2)) ≤ (1 - α) / 2 := (min_le_right _ _).trans (min_le_right _ _)
    -- the middle is near `t`
    have n1 : θ - δ / 2 < log t := by by_contra j; have := (k t (pos t ht)).1 (not_lt.1 j); linarith
    have n2 : log t < θ + δ / 2 := by by_contra j; have := (k t (pos t ht)).2 (not_lt.1 j); linarith
    refine ⟨(κ₀, θ), mem_univ _, by simp only [er]; linarith, fun x hx h => ?_, fun x hx h => ?_⟩
    · simp only [er]
      exact ((k x (pos x hx)).1 (by have := gap x hx t ht h; linarith)).trans le1
    · simp only [er]
      exact ((k x (pos x hx)).2 (by have := gap t ht x hx h; linarith)).trans le1
  leaves := fun ε hε => by
    set x₀ := E.min' ne with hx₀
    set x₁ := E.max' ne with hx₁
    have m0 : x₀ ∈ E := E.min'_mem ne
    have m1 : x₁ ∈ E := E.max'_mem ne
    have l0 : ∀ x ∈ E, log x₀ ≤ log x := fun x hx => log_le_log (pos _ m0) (E.min'_le x hx)
    have l1 : ∀ x ∈ E, log x ≤ log x₁ := fun x hx => log_le_log (pos x hx) (E.le_max' x hx)
    obtain ⟨κ₀, sharp⟩ := gamma_sharp (δ := g / 2) (by positivity) hε
    -- shapes going to 0
    have lim : Tendsto (fun κ : ℝ => (log x₁ - log x₀) * exp (κ / 2 - 1)) atBot (𝓝 0) := by
      have : Tendsto (fun κ : ℝ => exp (κ / 2 - 1)) atBot (𝓝 0) := tendsto_exp_atBot.comp (tendsto_atBot_add_const_right _ _ (tendsto_id.atBot_div_const (by norm_num)))
      simpa using this.const_mul (log x₁ - log x₀)
    obtain ⟨κ₁, flat⟩ := eventually_atBot.1 (lim.eventually (gt_mem_nhds hε))
    set A := min κ₁ 0 with hA
    -- shapes between, the scale far off
    have T : Tendsto (fun R : ℝ => exp (-(exp A * (R - 1)))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_atTop_add_const_right _ (-1) tendsto_id).const_mul_atTop (exp_pos A))
    obtain ⟨R, hR⟩ := eventually_atTop.1 (T.eventually (gt_mem_nhds hε))
    set R' := max R 1 with hR'
    set B := max κ₀ 0 with hB
    set W := R' + |log x₀| + |log x₁| with hW
    refine ⟨Icc A B ×ˢ Icc (-W) W, subset_univ _, isCompact_Icc.prod isCompact_Icc, ?_⟩
    rintro ⟨κ, θ⟩ - hK
    simp only
    rcases lt_or_ge κ A with q | q
    · -- flat
      refine Or.inr fun x hx y hy => ?_
      have hN := bigN_pos (exp_pos κ)
      have n := logN_small (exp_pos κ) (exp_le_one_iff.2 (by linarith [min_le_right κ₁ 0]))
      rw [log_exp] at n
      have n1 : (bigN (exp κ))⁻¹ ≤ exp (κ / 2 - 1) := by
        rw [inv_le_comm₀ hN (exp_pos _), ← exp_neg]
        exact (le_log_iff_exp_le hN).1 (by linarith)
      have f := flat κ (by linarith [min_le_left κ₁ 0])
      have one : ∀ x ∈ E, ∀ y ∈ E, gammaSurv (exp κ) (exp (κ - θ)) x - gammaSurv (exp κ) (exp (κ - θ)) y ≤ ε := fun x hx y hy => by
        have c := GammaBetaGompertzGammaOneSided.chance_between (κ, θ) (pos y hy) (pos x hx)
        simp only at c
        have d : |log y - log x| ≤ log x₁ - log x₀ := abs_le.2 ⟨by linarith [l0 y hy, l1 x hx], by linarith [l0 x hx, l1 y hy]⟩
        have d0 := (abs_nonneg _).trans d
        rw [div_eq_mul_inv] at c
        have := mul_le_mul d n1 (inv_nonneg.2 hN.le) d0
        linarith
      rw [abs_le]; constructor <;> linarith [one x hx y hy, one y hy x hx]
    · refine Or.inl ?_
      rcases lt_or_ge B κ with q' | q'
      · -- sharp
        have s := sharp (κ, θ) (by simp only; linarith [le_max_left κ₀ 0])
        have k := gathered_at (F := fun x => 1 - gammaSurv (exp κ) (exp (κ - θ)) x) (y := log) (c := θ) (δ := g / 2) (ε := ε) ne (fun x hx z hz h => by have := gap x hx z hz h; linarith) (by positivity) (fun x hx h => (s x (pos x hx)).1 h) fun x hx h => by rw [sub_sub_cancel]; exact (s x (pos x hx)).2 h
        simpa only [sub_sub_cancel] using k
      · -- the scale far off
        have hθ : W < |θ| := by by_contra j; exact hK ⟨⟨q, q'⟩, abs_le.1 (not_lt.1 j)⟩
        have R1 : 1 ≤ R' := le_max_right _ _
        have eA : exp A ≤ exp κ := exp_le_exp.2 q
        have b0 := neg_abs_le (log x₀); have b0' := le_abs_self (log x₀)
        have b1 := neg_abs_le (log x₁); have b1' := le_abs_self (log x₁)
        have c0 := abs_nonneg (log x₀); have c1 := abs_nonneg (log x₁)
        have tail : ∀ w : ℝ, R' ≤ |w| → exp (-(exp κ * phi w)) ≤ ε := fun w hw => by
          refine le_trans (exp_le_exp.2 (neg_le_neg ?_)) (hR R' (le_max_left _ _)).le
          have := phi_ge_abs w
          exact mul_le_mul eA (by linarith) (by linarith) (exp_pos _).le
        rcases lt_abs.1 hθ with j | j
        · -- far above every age: all early
          refine ⟨x₁, m1, fun x hx _ => ?_, fun x hx h => absurd (E.le_max' x hx) (not_le.2 h)⟩
          rw [surv_at (pos x hx)]
          refine (lower_le (exp_pos _)).trans ?_
          have w : log x - θ ≤ -R' := by linarith [l1 x hx]
          rw [min_eq_left (by linarith)]
          exact tail _ (by rw [abs_of_nonpos (by linarith)]; linarith)
        · refine ⟨x₀, m0, fun x hx h => absurd (E.min'_le x hx) (not_le.2 h), fun x hx _ => ?_⟩
          rw [surv_at (pos x hx)]
          refine (upper_le (exp_pos _)).trans ?_
          have w : R' ≤ log x - θ := by linarith [l0 x hx]
          rw [max_eq_left (by linarith)]
          exact tail _ (by rw [abs_of_nonneg (by linarith)]; exact w) }

/-- **Theorem 18 (ii)** of gamma_beta_gompertz.rst for the Gamma: a limited share, rows without truncation, no failed row an exact failure; `E` are the ages of the rows. There is a best answer exactly when some member is at least level with the best step. -/
theorem gamma_limited_iff (ne : E.Nonempty) (pos : ∀ x ∈ E, 0 < x) (h : ∀ row ∈ rows, Known E row) :
    (∃ p ∈ Ioc (0 : ℝ) 1, ∃ k r, 0 < k ∧ 0 < r ∧ ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ k' r', 0 < k' → 0 < r' → limLik rows p' (gammaDens k' r') (gammaSurv k' r') ≤ limLik rows p (gammaDens k r) (gammaSurv k r)) ↔
      ∃ p ∈ Ioc (0 : ℝ) 1, ∃ k r, 0 < k ∧ 0 < r ∧ stepBest rows E ≤ exp (limLik rows p (gammaDens k r) (gammaSurv k r)) := by
  have q := limited_iff (gamma_limited ne pos) h fun p => gammaDens (exp p.1) (exp (p.1 - p.2))
  constructor
  · rintro ⟨p, hp, k, r, hk, hr, best⟩
    obtain ⟨p', hp', m, -, l⟩ := q.1 ⟨p, hp, (log k, log k - log r), mem_univ _, fun p' hp' m' _ => by simp only [sub_sub_cancel, exp_log hk, exp_log hr]; exact best p' hp' _ _ (exp_pos _) (exp_pos _)⟩
    exact ⟨p', hp', _, _, exp_pos _, exp_pos _, l⟩
  · rintro ⟨p, hp, k, r, hk, hr, l⟩
    obtain ⟨p', hp', m, -, best⟩ := q.2 ⟨p, hp, (log k, log k - log r), mem_univ _, by simpa only [sub_sub_cancel, exp_log hk, exp_log hr] using l⟩
    refine ⟨p', hp', exp m.1, exp (m.1 - m.2), exp_pos _, exp_pos _, fun p'' h1 k' r' hk' hr' => ?_⟩
    have := best p'' h1 (log k', log k' - log r') (mem_univ _)
    simpa only [sub_sub_cancel, exp_log hk', exp_log hr'] using this

/-! ## The Beta -/

open GammaBetaGompertzBetaLaw GammaBetaGompertzBetaOneAge GammaBetaGompertzBetaOneSided GammaBetaGompertzBetaWays

/-- With `a + b` large, an age `δ` away from the mean has at most `ε` on its far side. -/
lemma beta_sharp {δ ε : ℝ} (hδ : 0 < δ) (hε : 0 < ε) : ∃ N₀ : ℝ, 0 < N₀ ∧ ∀ a b : ℝ, 0 < a → 0 < b → N₀ ≤ a + b → ∀ x ∈ Ioo (0 : ℝ) 1, (x ≤ a / (a + b) - δ → 1 - betaSurv a b x ≤ ε) ∧ (a / (a + b) + δ ≤ x → betaSurv a b x ≤ ε) := by
  have T : Tendsto (fun N : ℝ => exp (1 - (δ / 2) ^ 2 * N)) atTop (𝓝 0) := by
    refine tendsto_exp_atBot.comp ((tendsto_atBot_add_const_left _ (1 : ℝ) (tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop (by positivity : 0 < (δ / 2) ^ 2)))).congr fun N => ?_)
    simp only [Function.comp, id]; ring
  obtain ⟨N₀, h⟩ := eventually_atTop.1 (T.eventually (gt_mem_nhds hε))
  refine ⟨max N₀ 1, by positivity, fun a b ha hb hN x hx => ⟨fun k => ?_, fun k => ?_⟩⟩
  · have t := tail_down ha hb (d := δ / 2) (y := x) (by positivity) hx.1.le (by linarith)
    rw [← both_sides ha hb hx.1.le]
    exact t.trans (h _ ((le_max_left _ _).trans hN)).le
  · have t := tail_up ha hb (d := δ / 2) (y := x) (by positivity) hx.2.le (by linarith)
    have m := ch_mono ha hb (Ioi_subset_Ici_self : Ioi x ⊆ Ici x)
    have e : betaSurv a b x = ch a b (Ioi x) := (law ha hb).2.2 x hx.1.le
    rw [e]; exact (m.trans t).trans (h _ ((le_max_left _ _).trans hN)).le

/-- The Beta gathers at any age between 0 and 1, and far out it has gathered at one or spread out flat. -/
lemma beta_limited (ne : E.Nonempty) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) : Limited E Both fun v => betaSurv v.1 v.2 := by
  obtain ⟨g, g0, gap⟩ := apart E
  exact {
  ne := ne
  pos := fun x hx => (ins x hx).1
  start := fun v hv => surv_one hv.1 hv.2
  fall := fun v hv x y hx _ h => GammaBetaGompertzBetaOneAge.surv_falls hv.1 hv.2 (hx.imp id (ins x)) h
  live := fun v hv x hx => surv_pos hv.1 hv.2 (ins x hx)
  cont := fun x hx => surv_cont (ins x hx)
  gathers := fun t ht α h0 h1 ε hε => by
    obtain ⟨N₀, n0, sharp⟩ := beta_sharp (δ := g / 2) (ε := min ε (min (α / 2) ((1 - α) / 2))) (by positivity) (lt_min hε (lt_min (by linarith) (by linarith)))
    obtain ⟨a, a0, a1, e⟩ := split_for n0 (ins t ht) (by linarith : 0 < 1 - α) (by linarith)
    have b0 : 0 < N₀ - a := by linarith
    have k := sharp a (N₀ - a) a0 b0 (by linarith)
    have le1 : min ε (min (α / 2) ((1 - α) / 2)) ≤ ε := min_le_left _ _
    have le2 : min ε (min (α / 2) ((1 - α) / 2)) ≤ α / 2 := (min_le_right _ _).trans (min_le_left _ _)
    have le3 : min ε (min (α / 2) ((1 - α) / 2)) ≤ (1 - α) / 2 := (min_le_right _ _).trans (min_le_right _ _)
    set μ := a / (a + (N₀ - a))
    have n1 : μ - g / 2 < t := by by_contra j; have := (k t (ins t ht)).1 (not_lt.1 j); linarith
    have n2 : t < μ + g / 2 := by by_contra j; have := (k t (ins t ht)).2 (not_lt.1 j); linarith
    exact ⟨(a, N₀ - a), ⟨a0, b0⟩, by simp only; linarith, fun x hx h => ((k x (ins x hx)).1 (by have := gap x hx t ht h; linarith)).trans le1, fun x hx h => ((k x (ins x hx)).2 (by have := gap t ht x hx h; linarith)).trans le1⟩
  leaves := fun ε hε => by
    obtain ⟨R, R0, sharp⟩ := beta_sharp (δ := g / 2) (by positivity) hε
    obtain ⟨C, C0, hC⟩ := dens_flat R
    obtain ⟨D, D0, hD⟩ := GammaBetaGompertzGammaOneSided.list_bound E.toList odds
    set η := ε / (C * (2 * D + 1)) with hη
    have η0 : 0 < η := by positivity
    refine ⟨Icc η R ×ˢ Icc η R, fun v hv => ⟨η0.trans_le hv.1.1, η0.trans_le hv.2.1⟩, isCompact_Icc.prod isCompact_Icc, ?_⟩
    rintro ⟨a, b⟩ ⟨ha, hb⟩ hK
    simp only at ha hb ⊢
    rcases le_or_gt R (a + b) with hN | hN
    · have s := sharp a b ha hb hN
      have k := gathered_at (F := fun x => 1 - betaSurv a b x) (y := fun x => x) (c := a / (a + b)) (δ := g / 2) (ε := ε) ne (fun x hx z hz h => by have := gap x hx z hz h; linarith) (by positivity) (fun x hx h => (s x (ins x hx)).1 h) fun x hx h => by rw [sub_sub_cancel]; exact (s x (ins x hx)).2 h
      exact Or.inl (by simpa only [sub_sub_cancel] using k)
    · refine Or.inr fun x hx y hy => ?_
      have h1 : a ≤ R := by linarith
      have h2 : b ≤ R := by linarith
      have hm : min a b < η := by
        by_contra h; push Not at h
        exact hK ⟨⟨h.trans (min_le_left _ _), h1⟩, h.trans (min_le_right _ _), h2⟩
      have m0 : 0 < min a b := lt_min ha hb
      have one : ∀ x ∈ E, ∀ y ∈ E, x < y → |betaSurv a b x - betaSurv a b y| ≤ ε := fun x hx y hy h => by
        have d1 := abs_le.1 (hD x (Finset.mem_toList.2 hx))
        have d2 := abs_le.1 (hD y (Finset.mem_toList.2 hy))
        obtain ⟨i, ei⟩ := odds_integral (ins x hx) (ins y hy) h.le
        have := setIntegral_mono_on ((beta_integrable (v := (a, b)) ⟨ha, hb⟩).1.integrableOn (s := Ioc x y)) (i.const_mul (C * min a b)) measurableSet_Ioc fun u hu => hC a b ha hb h1 h2 u ⟨(ins x hx).1.trans hu.1, hu.2.trans_lt (ins y hy).2⟩
        rw [← chance_diff ha hb (ins x hx) h.le, integral_const_mul, ei] at this
        rw [abs_of_pos (sub_pos.2 (GammaBetaGompertzBetaOneAge.surv_falls ha hb (Or.inr (ins x hx)) h))]
        refine this.trans ?_
        have u1 : C * min a b * (odds y - odds x) ≤ C * min a b * (2 * D + 1) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
        have u2 : C * min a b * (2 * D + 1) ≤ C * η * (2 * D + 1) := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hm.le C0.le) (by positivity)
        have u3 : C * η * (2 * D + 1) = ε := by rw [hη]; field_simp
        linarith
      rcases lt_trichotomy x y with h | h | h
      · exact one x hx y hy h
      · rw [h, sub_self, abs_zero]; exact hε.le
      · rw [abs_sub_comm]; exact one y hy x hx h }

/-- **Theorem 18 (ii)** of gamma_beta_gompertz.rst for the Beta: a limited share, rows without truncation, no failed row an exact failure, and all ages of the rows, `E`, between 0 and 1. There is a best answer exactly when some member is at least level with the best step. -/
theorem beta_limited_iff (ne : E.Nonempty) (ins : ∀ x ∈ E, x ∈ Ioo (0 : ℝ) 1) (h : ∀ row ∈ rows, Known E row) :
    (∃ p ∈ Ioc (0 : ℝ) 1, ∃ v ∈ Both, ∀ p' ∈ Ioc (0 : ℝ) 1, ∀ v' ∈ Both, limLik rows p' (betaDens v'.1 v'.2) (betaSurv v'.1 v'.2) ≤ limLik rows p (betaDens v.1 v.2) (betaSurv v.1 v.2)) ↔
      ∃ p ∈ Ioc (0 : ℝ) 1, ∃ v ∈ Both, stepBest rows E ≤ exp (limLik rows p (betaDens v.1 v.2) (betaSurv v.1 v.2)) :=
  limited_iff (beta_limited ne ins) h fun v => betaDens v.1 v.2

end Surpyval.GammaBetaGompertzLimited

#print axioms Surpyval.GammaBetaGompertzLimited.gamma_limited_iff
#print axioms Surpyval.GammaBetaGompertzLimited.beta_limited_iff
