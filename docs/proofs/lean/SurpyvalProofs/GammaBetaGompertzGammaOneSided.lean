import SurpyvalProofs.GammaBetaGompertzOneSidedRows
import SurpyvalProofs.GeneralLogConcave

/-!
# When there is a best Gamma on one-sided rows

Theorem 2 (ii) of `docs/proofs/gamma_beta_gompertz.rst` for the Gamma: every row says only on which side of an age its unit failed, and no age explains them all. There is a best Gamma exactly when the units found failed have a higher mean `log x` than those still running.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzGammaOneSided

open GammaDirectLaw GammaDirectScale GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzExists GammaBetaGompertzGamma GammaBetaGompertzOneSided GeneralLogConcave

variable {k r t x : ℝ} {rows : List Row}

lemma surv_falls (hk : 0 < k) (hr : 0 < r) {x y : ℝ} (hx : 0 ≤ x) (hxy : x < y) : gammaSurv k r y < gammaSurv k r x := by
  have i := integrable_gammaDens hk hr
  have p := piece_pos measurableSet_Ioc (i.mono_set (Ioc_subset_Ioi_self.trans (Ioi_subset_Ioi hx))) hxy Ioo_subset_Ioc_self fun z hz => gammaDens_pos hk hr (hx.trans_lt hz.1)
  have e : gammaSurv k r x = (∫ z in Ioc x y, gammaDens k r z) + gammaSurv k r y := by
    unfold gammaSurv
    rw [← setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi (i.mono_set (Ioc_subset_Ioi_self.trans (Ioi_subset_Ioi hx))) (i.mono_set (Ioi_subset_Ioi (hx.trans hxy.le))), Ioc_union_Ioi_eq_Ioi hxy.le]
  linarith

/-- The Gamma laws, in `log k` and `log m`, are a family of the kind. -/
lemma gamma_family : Family (Ioi 0) (fun p : ℝ × ℝ => gammaDens (exp p.1) (exp (p.1 - p.2))) (fun p => gammaSurv (exp p.1) (exp (p.1 - p.2))) where
  ages := fun x hx => hx
  start := fun i => gammaSurv_zero (exp_pos _) (exp_pos _)
  fall := fun i x y hx h => surv_falls (exp_pos _) (exp_pos _) (hx.elim (fun e => e.ge) fun h => le_of_lt h) h
  live := fun i x hx => gammaSurv_pos (exp_pos _) (exp_pos _) (le_of_lt hx)
  gone := fun i x hx h => absurd h hx
  dens := fun i x hx => gammaDens_pos (exp_pos _) (exp_pos _) hx
  sharp := fun i t ht => by
    obtain ⟨k₁, r₁, h1, h2, s⟩ := gamma_sharper (exp_pos i.1) (exp_pos (i.1 - i.2)) ht
    exact ⟨(log k₁, log k₁ - log r₁), by simpa [exp_log h1, exp_log h2] using s⟩
  every := fun t ht p h0 h1 => by
    obtain ⟨r, h, e⟩ := rate_exists one_pos ht h0 h1
    exact ⟨(0, 0 - log r), by simpa [exp_log h] using e⟩

/-- The chance to outlive `t` is at most the mean age over `t`. -/
lemma outlive_le (hk : 0 < k) (hr : 0 < r) (ht : 0 < t) : gammaSurv k r t ≤ k / r / t := by
  have hk1 : 0 < k + 1 := by linarith
  rw [le_div_iff₀ ht, mul_comm]
  unfold gammaSurv
  refine piece_le (g := gammaDens (k + 1) r) measurableSet_Ioi measurableSet_Ioi (Ioi_subset_Ioi ht.le) (integrable_gammaDens hk hr) (integrable_gammaDens hk1 hr) (gammaSurv_zero hk1 hr) (fun x hx => (gammaDens_pos hk1 hr hx).le) (by positivity) fun x hx => ?_
  · have hx : t < x := hx
    have h0 := ht.trans hx
    have e : k / r * gammaDens (k + 1) r x = x * gammaDens k r x := by
      unfold gammaDens
      rw [Gamma_add_one hk.ne', rpow_add_one hr.ne', show k + 1 - 1 = k - 1 + 1 by ring, rpow_add_one h0.ne']
      have := (Gamma_pos_of_pos hk).ne'
      field_simp
    rw [e]; exact mul_le_mul_of_nonneg_right hx.le (gammaDens_pos hk hr h0).le

/-- `log x` of a Gamma, its scale taken off, is a law with a strictly log-concave density. -/
lemma core_law (hk : 0 < k) : LogConcaveLaw (fun z => 1 - above k z / bigN k) (fun z => core k z / bigN k) (fun z => k * (1 - exp z)) := by
  have hN := bigN_pos hk
  have d := LogConcaveLaw.of_density (g := fun z => core k z / bigN k) (ψ := fun z => k * (1 - exp z)) (fun z => by
    have : HasDerivAt (fun z => core k z) (core k z * (k * (1 - exp z))) z := by
      unfold core phi
      exact ((((hasDerivAt_exp z).sub_const 1).sub (hasDerivAt_id z)).const_mul k).neg.exp.congr_deriv (by simp only [Pi.neg_apply, Pi.sub_apply, id]; ring)
    exact (this.div_const _).congr_deriv (by ring)) (fun z => div_pos (core_pos k z) hN) (fun x y h => mul_le_mul_of_nonneg_left (by linarith [exp_le_exp.2 h]) hk.le) ((integrable_core hk).div_const _) (by rw [integral_div, integral_core hk, div_self hN.ne'])
  have e : (fun z => 1 - above k z / bigN k) = fun z => ∫ u in Iic z, core k u / bigN k := by
    funext z
    rw [integral_div, ← above_add_below (q := z) hk]
    have : (∫ w in Iic z, core k w) + above k z ≠ 0 := by rw [above_add_below hk]; exact hN.ne'
    field_simp; ring
  rw [e]; exact d

/-- The marks' log-likelihood. -/
lemma lik_eq (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (p : ℝ × ℝ) : scaledLik rows p = markLik (marks (Ioi 0) rows) fun x => 1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x :=
  lik_marks gamma_family (inAges_all h) hs p

lemma chances (p : ℝ × ℝ) (hx : 0 < x) : 0 < 1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x ∧ 1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x < 1 := by
  have a := gammaSurv_pos (exp_pos p.1) (exp_pos (p.1 - p.2)) hx.le
  have b := surv_falls (exp_pos p.1) (exp_pos (p.1 - p.2)) le_rfl hx
  rw [gammaSurv_zero (exp_pos _) (exp_pos _)] at b
  constructor <;> linarith

/-- **Theorem 2 (ii)** of gamma_beta_gompertz.rst for the Gamma, the second half: units found failed whose mean `log x` is at most that of those still running. -/
lemma gamma_below (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (hno : ¬OneAgeExplains rows) (mean : failMean (marks (Ioi 0) rows) log ≤ runMean (marks (Ioi 0) rows) log) (p : ℝ × ℝ) :
    scaledLik rows p < flatLik (marks (Ioi 0) rows) := by
  have hin := inAges_all h
  have fair := marks_fair hin
  have c := marks_crossed ordConnected_Ioi ⟨1, mem_Ioi.2 one_pos⟩ hin hs hno
  have L := core_law (exp_pos p.1)
  have falls : StrictAnti fun z => exp p.1 * (1 - exp z) := fun x y h => mul_lt_mul_of_pos_left (by linarith [exp_lt_exp.2 h]) (exp_pos _)
  have b := spread_below fair c (y := fun x => log x + -p.2) (fun q hq r hr k => by have := log_lt_log (marks_in hin hs q hq) k; linarith) (fun u => ⟨L.F_pos u, L.F_lt_one u⟩) L.strictMono (L.log_below_strictConcave falls) (L.log_above_strictConcave falls)
    (fun z => (L.density z).differentiableAt) ((mean_shift fair c log (-p.2)).2 mean)
  rw [lik_eq h hs]
  refine lt_of_eq_of_lt ?_ b
  unfold markLik
  refine congrArg List.sum (List.map_congr_left fun q hq => ?_)
  simp only; rw [surv_at (marks_in hin hs q hq), ← sub_eq_add_neg]

lemma list_bound {α : Type*} (l : List α) (f : α → ℝ) : ∃ D, 0 ≤ D ∧ ∀ q ∈ l, |f q| ≤ D := by
  refine ⟨(l.map fun q => |f q|).sum, List.sum_nonneg fun x hx => ?_, fun q hq => List.single_le_sum (fun x hx => ?_) _ (List.mem_map.2 ⟨q, hq, rfl⟩)⟩ <;>
    (obtain ⟨q, -, rfl⟩ := List.mem_map.1 hx; exact abs_nonneg _)

/-- The chance between two ages is at most the distance of their logs over `N(k)`. -/
lemma chance_between (p : ℝ × ℝ) {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : (1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x) - (1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) y) ≤ |log x - log y| / bigN (exp p.1) := by
  have hN := bigN_pos (exp_pos p.1)
  rcases le_total x y with h | h
  · have : gammaSurv (exp p.1) (exp (p.1 - p.2)) y ≤ gammaSurv (exp p.1) (exp (p.1 - p.2)) x := by
      rcases eq_or_lt_of_le h with e | e
      · rw [e]
      · exact (surv_falls (exp_pos p.1) (exp_pos (p.1 - p.2)) hx.le e).le
    have : 0 ≤ |log x - log y| / bigN (exp p.1) := by positivity
    linarith
  · have hl := log_le_log hy h
    rw [surv_at hx, surv_at hy, abs_of_nonneg (by linarith)]
    have := setIntegral_mono_on ((integrable_core (exp_pos p.1)).integrableOn (s := Ioc (log y - p.2) (log x - p.2))) (integrableOn_const (C := (1 : ℝ)) (by simp)) measurableSet_Ioc fun w _ => core_le_one (exp_pos p.1) w
    rw [← above_sub (exp_pos p.1) (by linarith)] at this
    have e : ∫ _ in Ioc (log y - p.2) (log x - p.2), (1 : ℝ) = log x - log y := by simp [hl]
    rw [e] at this
    rw [sub_sub_sub_cancel_left, ← sub_div]
    exact div_le_div_of_nonneg_right this hN.le

/-- The way out on which a Gamma spreads out flat, `k → 0`, and all others: outside a closed and bounded set of `(log k, log m)` the log-likelihood of one-sided rows is below any number above `E`. -/
lemma gamma_flat_ways (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (hno : ¬OneAgeExplains rows) (e : ℝ) (he : flatLik (marks (Ioi 0) rows) < e) :
    ∃ K ⊆ (univ : Set (ℝ × ℝ)), IsCompact K ∧ ∀ p ∈ univ, p ∉ K → scaledLik rows p < e := by
  have hin := inAges_all h
  have fair := marks_fair hin
  have c := marks_crossed ordConnected_Ioi ⟨1, mem_Ioi.2 one_pos⟩ hin hs hno
  have mem := marks_in hin hs
  obtain ⟨a, b, -, -⟩ := share_in fair c
  obtain ⟨D, D0, hD⟩ := list_bound (marks (Ioi 0) rows) fun q => log q.1
  obtain ⟨δ, hδ, off0⟩ := offSum_ge h hno
  have falls : ∀ p : ℝ × ℝ, scaledLik rows p ≤ -(exp p.1 * offSum rows p.2) := fun p => by
    rw [scaledLik_eq h]; unfold offSum
    rw [← neg_mul, ← List.sum_map_mul_left]
    refine List.sum_le_sum fun row hr => ?_
    have := mul_le_mul_of_nonneg_left (logSeen_range (h row hr) (fun x k => (sided_age (hin row hr) (hs row hr)).2 |> fun o => by unfold Row.OneSidedAt at o; rw [k] at o; exact o) p.1 p.2) (h row hr).1.1.le
    linarith
  -- the flat way
  set W := fails (marks (Ioi 0) rows) + runs (marks (Ioi 0) rows) with hW
  have hW0 : 0 < W := by linarith
  have lim : Tendsto (fun κ : ℝ => W * (2 * D * exp (κ / 2 - 1))) atBot (𝓝 0) := by
    have : Tendsto (fun κ : ℝ => exp (κ / 2 - 1)) atBot (𝓝 0) := tendsto_exp_atBot.comp (tendsto_atBot_add_const_right _ _ (tendsto_id.atBot_div_const (by norm_num)))
    simpa using (this.const_mul (2 * D)).const_mul W
  obtain ⟨κ₀, hκ₀⟩ := eventually_atBot.1 (lim.eventually (gt_mem_nhds (by linarith : 0 < e - flatLik (marks (Ioi 0) rows))))
  set L := max (-κ₀) 0 with hL
  have L0 : 0 ≤ L := le_max_right _ _
  have flat : ∀ p : ℝ × ℝ, p.1 ≤ -L → scaledLik rows p < e := fun p hp => by
    have hN := bigN_pos (exp_pos p.1)
    have n := logN_small (exp_pos p.1) (exp_le_one_iff.2 (by linarith))
    rw [log_exp] at n
    have n1 : (bigN (exp p.1))⁻¹ ≤ exp (p.1 / 2 - 1) := by
      rw [inv_le_comm₀ hN (exp_pos _), ← exp_neg]
      exact (le_log_iff_exp_le hN).1 (by linarith)
    have k := nearly_flat fair c (F := fun x => 1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x) (fun q hq => chances p (mem q hq)) (η := 2 * D * exp (p.1 / 2 - 1)) (by positivity) fun q hq r hr => by
      refine (chance_between p (mem q hq) (mem r hr)).trans ?_
      rw [div_eq_mul_inv]
      have h1 := abs_le.1 (hD q hq)
      have h2 := abs_le.1 (hD r hr)
      exact mul_le_mul (abs_le.2 ⟨by linarith, by linarith⟩) n1 (inv_nonneg.2 hN.le) (by linarith)
    rw [lik_eq h hs]
    have := hκ₀ p.1 (by linarith [le_max_left (-κ₀) 0])
    linarith
  set R := max L (|e| / (δ * exp (-L)) + 1) with hR
  have R1 : |e| < R * (δ * exp (-L)) := by
    have : |e| / (δ * exp (-L)) < R := lt_of_lt_of_le (by linarith) (le_max_right _ _)
    rwa [div_lt_iff₀ (by positivity)] at this
  have R0 : 0 ≤ R := L0.trans (le_max_left _ _)
  refine ⟨Metric.closedBall 0 R, subset_univ _, isCompact_closedBall _ _, fun p _ hp => ?_⟩
  rw [mem_closedBall_zero_iff, not_le, Prod.norm_def, norm_eq_abs, norm_eq_abs] at hp
  rcases le_or_gt p.1 (-L) with q | q
  · exact flat p q
  · have o := off0 p.2
    have key : R * exp (-L) ≤ exp p.1 * (1 + |p.2|) := by
      have h1 : exp (-L) ≤ exp p.1 := exp_le_exp.2 q.le
      have h2 := exp_pos p.1
      have h3 := abs_nonneg p.2
      have h4 : exp (-L) ≤ 1 := exp_le_one_iff.2 (by linarith)
      rcases lt_max_iff.1 hp with w | w
      · have : R < p.1 := by
          rcases abs_cases p.1 with ⟨e1, -⟩ | ⟨e1, -⟩
          · linarith
          · linarith [le_max_left L (|e| / (δ * exp (-L)) + 1)]
        have := add_one_le_exp p.1
        nlinarith
      · nlinarith [mul_le_mul h1 w.le R0 h2.le]
    have m := mul_le_mul_of_nonneg_left o (exp_pos p.1).le
    have := falls p
    have := neg_abs_le e
    nlinarith

/-- Gammas of small shapes, by which the share found failed fails by the first age: they spread out flat, like `log x`. -/
lemma gamma_flattens {Q : List Mark} (h : Fair Q) (c : Crossed Q) (mem : ∀ q ∈ Q, 0 < q.1) :
    ∃ x₁, Flattens (univ : Set (ℝ × ℝ)) (fun p x => 1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x) Q fun x => log x - log x₁ := by
  obtain ⟨-, -, p0, p1⟩ := share_in h c
  obtain ⟨q₁, hq₁, first⟩ := first_age c
  set x₁ := q₁.1
  have hx₁ : 0 < x₁ := mem _ hq₁
  have ex : ∀ k : ℝ, ∃ r, 0 < k → 0 < r ∧ gammaSurv k r x₁ = 1 - share Q := fun k => by
    by_cases hk : 0 < k
    · obtain ⟨r, hr⟩ := rate_exists hk hx₁ (by linarith : 0 < 1 - share Q) (by linarith); exact ⟨r, fun _ => hr⟩
    · exact ⟨0, fun h => absurd h hk⟩
  choose r hr using ex
  refine ⟨x₁, flattens_of (l := 𝓝[>] (0 : ℝ)) (m := fun k => (log k, log k - log (r k))) (ε := fun k => core k (log x₁ - (log k - log (r k))) / bigN k) (Eventually.of_forall fun _ => mem_univ _) ?_ ?_ fun q hq => ?_⟩
  · filter_upwards [self_mem_nhdsWithin] with k hk using div_pos (core_pos _ _) (bigN_pos hk)
  · -- the density goes to 0
    have l : Tendsto (fun k : ℝ => exp (log k / 2 - 1)) (𝓝[>] 0) (𝓝 0) := tendsto_exp_atBot.comp (tendsto_atBot_add_const_right _ _ (tendsto_log_nhdsGT_zero.atBot_div_const (by norm_num)))
    refine squeeze_zero' (by filter_upwards [self_mem_nhdsWithin] with k hk using (div_pos (core_pos _ _) (bigN_pos hk)).le) ?_ l
    filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (gt_mem_nhds one_pos)] with k hk h1
    have hk : 0 < k := hk
    have hN := bigN_pos hk
    have n := logN_small hk (le_of_lt h1)
    refine (div_le_div_of_nonneg_right (core_le_one hk _) hN.le).trans ?_
    rw [one_div, inv_le_comm₀ hN (exp_pos _), ← exp_neg]
    exact (le_log_iff_exp_le hN).1 (by linarith)
  · set D := log q.1 - log x₁ with hDd
    have hq0 := mem q hq
    have D0 : 0 ≤ D := sub_nonneg.2 (log_le_log hx₁ (first q hq))
    have r0 : Tendsto r (𝓝[>] 0) (𝓝 0) := by
      have l : Tendsto (fun k : ℝ => k * ((1 - share Q) * x₁)⁻¹) (𝓝[>] 0) (𝓝 0) := by
        have := (tendsto_nhdsWithin_of_tendsto_nhds (tendsto_id (α := ℝ) (x := 𝓝 0)) (s := Ioi 0)).mul_const (((1 - share Q) * x₁)⁻¹)
        simpa using this
      refine squeeze_zero' (by filter_upwards [self_mem_nhdsWithin] with k hk using (hr k hk).1.le) ?_ l
      filter_upwards [self_mem_nhdsWithin] with k hk
      have hk : 0 < k := hk
      obtain ⟨h1, h2⟩ := hr k hk
      have := outlive_le hk h1 hx₁
      have hp : 0 < 1 - share Q := by linarith
      rw [h2, div_div, le_div_iff₀ (by positivity)] at this
      rw [← div_eq_mul_inv, le_div_iff₀ (by positivity)]
      linarith
    have low : Tendsto (fun k => D * exp (-(r k * q.1))) (𝓝[>] 0) (𝓝 D) := by
      have : Tendsto (fun k => exp (-(r k * q.1))) (𝓝[>] 0) (𝓝 1) := by
        have := (r0.mul_const q.1).neg.rexp
        simpa using this
      simpa using this.const_mul D
    have high : Tendsto (fun k => D * exp (k * D)) (𝓝[>] 0) (𝓝 D) := by
      have := ((by fun_prop : Continuous fun k : ℝ => D * exp (k * D)).tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      simpa using this
    have form : ∀ k, 0 < k → D * exp (-(r k * q.1)) ≤ (1 - gammaSurv (exp (log k)) (exp (log k - (log k - log (r k)))) q.1 - share Q) / (core k (log x₁ - (log k - log (r k))) / bigN k) ∧
        (1 - gammaSurv (exp (log k)) (exp (log k - (log k - log (r k)))) q.1 - share Q) / (core k (log x₁ - (log k - log (r k))) / bigN k) ≤ D * exp (k * D) := fun k hk => by
      obtain ⟨h1, h2⟩ := hr k hk
      have hN := bigN_pos hk
      set θ := log k - log (r k) with hθ
      have e0 : exp (log k - θ) = r k := by rw [hθ, sub_sub_cancel, exp_log h1]
      have e1 := surv_at hx₁ (log k) θ
      have e2 := surv_at hq0 (log k) θ
      rw [exp_log hk, e0] at e1 e2
      rw [exp_log hk, e0]
      set w₁ := log x₁ - θ
      have w : log q.1 - θ = w₁ + D := by rw [hDd]; ring
      have cp := core_pos k w₁
      have e3 : (1 - gammaSurv k (r k) q.1 - share Q) / (core k w₁ / bigN k) = (∫ u in Ioc w₁ (w₁ + D), core k u) / core k w₁ := by
        have : 1 - gammaSurv k (r k) q.1 - share Q = gammaSurv k (r k) x₁ - gammaSurv k (r k) q.1 := by rw [h2]; ring
        rw [this, e1, e2, w, ← sub_div, above_sub hk (by linarith)]
        field_simp
      have e4 : k * exp (w₁ + D) = r k * q.1 := by
        rw [← w, exp_sub, exp_log hq0, hθ, exp_sub, exp_log hk, exp_log h1]; field_simp
      have i := (integrable_core hk).integrableOn (s := Ioc w₁ (w₁ + D))
      have ratio : ∀ u, core k u = core k w₁ * exp (k * (u - w₁) - (k * exp u - k * exp w₁)) := fun u => by
        unfold core phi; rw [← exp_add]; congr 1; ring
      have vol : ∀ C : ℝ, ∫ _ in Ioc w₁ (w₁ + D), C = D * C := fun C => by simp [D0]
      rw [e3, le_div_iff₀ cp, div_le_iff₀ cp]
      constructor
      · have := setIntegral_mono_on (integrableOn_const (C := exp (-(r k * q.1)) * core k w₁) (by simp)) i measurableSet_Ioc fun u hu => by
          rw [ratio u, mul_comm]
          refine mul_le_mul_of_nonneg_left (exp_le_exp.2 ?_) cp.le
          have a1 : k * exp u ≤ r k * q.1 := by rw [← e4]; exact mul_le_mul_of_nonneg_left (exp_le_exp.2 hu.2) hk.le
          have a2 : 0 ≤ k * exp w₁ := by positivity
          have a3 : 0 ≤ k * (u - w₁) := mul_nonneg hk.le (by linarith [hu.1])
          linarith
        rw [vol] at this; linarith
      · have := setIntegral_mono_on i (integrableOn_const (C := exp (k * D) * core k w₁) (by simp)) measurableSet_Ioc fun u hu => by
          rw [ratio u, mul_comm]
          refine mul_le_mul_of_nonneg_right (exp_le_exp.2 ?_) cp.le
          have a1 : k * exp w₁ ≤ k * exp u := mul_le_mul_of_nonneg_left (exp_le_exp.2 hu.1.le) hk.le
          have a3 : k * (u - w₁) ≤ k * D := mul_le_mul_of_nonneg_left (by linarith [hu.2]) hk.le
          linarith
        rw [vol] at this; linarith
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' low high (by filter_upwards [self_mem_nhdsWithin] with k hk using (form k hk).1) (by filter_upwards [self_mem_nhdsWithin] with k hk using (form k hk).2)

/-- **Theorem 2 (ii)** of gamma_beta_gompertz.rst for the Gamma. Every row says only on which side of an age its unit failed, and no age explains every row. There is a best Gamma exactly when the units found failed have a higher mean `log x`, by weight, than those still running. -/
theorem gamma_one_sided_best_iff (h : ∀ row ∈ rows, row.Plain) (hs : ∀ row ∈ rows, Sided (Ioi 0) row) (hno : ¬OneAgeExplains rows) :
    (∃ k r, 0 < k ∧ 0 < r ∧ ∀ k' r', 0 < k' → 0 < r' → gammaLogLik rows k' r' ≤ gammaLogLik rows k r) ↔ runMean (marks (Ioi 0) rows) log < failMean (marks (Ioi 0) rows) log := by
  have hin := inAges_all h
  have fair := marks_fair hin
  have c := marks_crossed ordConnected_Ioi ⟨1, mem_Ioi.2 one_pos⟩ hin hs hno
  obtain ⟨x₁, f⟩ := gamma_flattens fair c (marks_in hin hs)
  have lik : ∀ p, scaledLik rows p = markLik (marks (Ioi 0) rows) fun x => 1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x := lik_eq h hs
  have level := best_iff_level (U := (univ : Set (ℝ × ℝ))) (G := fun p x => 1 - gammaSurv (exp p.1) (exp (p.1 - p.2)) x) fair c f (by
    have := (continuous_scaledLik h).continuousOn (s := univ); rwa [funext lik] at this) (fun e he => by
    obtain ⟨K, h1, h2, h3⟩ := gamma_flat_ways h hs hno e he
    exact ⟨K, h1, h2, fun p hp hn => by rw [← lik]; exact h3 p hp hn⟩)
  simp only [← lik] at level
  have same : (∃ k r, 0 < k ∧ 0 < r ∧ ∀ k' r', 0 < k' → 0 < r' → gammaLogLik rows k' r' ≤ gammaLogLik rows k r) ↔ ∃ p ∈ (univ : Set (ℝ × ℝ)), ∀ p' ∈ (univ : Set (ℝ × ℝ)), scaledLik rows p' ≤ scaledLik rows p := by
    constructor
    · rintro ⟨k, r, hk, hr, best⟩
      refine ⟨(log k, log k - log r), mem_univ _, fun p' _ => ?_⟩
      have := best (exp p'.1) (exp (p'.1 - p'.2)) (exp_pos _) (exp_pos _)
      unfold scaledLik; simpa [exp_log hk, exp_log hr] using this
    · rintro ⟨p, -, best⟩
      refine ⟨exp p.1, exp (p.1 - p.2), exp_pos _, exp_pos _, fun k' r' hk hr => ?_⟩
      have := best (log k', log k' - log r') (mem_univ _)
      unfold scaledLik at this
      simpa [exp_log hk, exp_log hr] using this
  rw [same, level]
  constructor
  · rintro ⟨p, -, k⟩
    by_contra hn
    exact absurd (gamma_below h hs hno (not_lt.1 hn) p) (not_lt.2 k)
  · intro m
    obtain ⟨p, hp, k⟩ := flat_beaten fair c f ((gain_iff fair c log (log x₁)).2 m)
    exact ⟨p, hp, by rw [lik]; exact k.le⟩

end Surpyval.GammaBetaGompertzGammaOneSided

#print axioms Surpyval.GammaBetaGompertzGammaOneSided.gamma_one_sided_best_iff
