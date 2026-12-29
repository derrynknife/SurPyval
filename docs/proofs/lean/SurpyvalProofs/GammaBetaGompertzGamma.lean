import SurpyvalProofs.GammaBetaGompertzSharper
import SurpyvalProofs.GammaBetaGompertzExists

/-!
# The best Gamma, and when there is none

For the Gamma in `docs/proofs/gamma_beta_gompertz.rst`:

* `gamma_sharper`: Lemma 2, a sharper Gamma about any age.
* `gamma_none_explained`: Theorem 1, where one age explains every row, but for rows that are all one-sided at that age.
* `gamma_one_sided_one_kind`, `gamma_one_sided_curve`: Theorem 1 for those: none is the best if there is one kind of row, and a whole curve if there are both.
* `gamma_best_iff`: Theorem 2 (i), a best answer exactly when no age explains every row.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzGamma

open GammaDirectLaw GammaDirectScale GammaBetaGompertzSharper GammaBetaGompertzExists

lemma inter_Ioi {x : ℝ} (hx : 0 ≤ x) : Ioi (0 : ℝ) ∩ Ioi x = Ioi x := inter_eq_right.2 (Ioi_subset_Ioi hx)

lemma gamma_isLaw {k r : ℝ} (hk : 0 < k) (hr : 0 < r) : IsLaw (Ioi 0) (gammaDens k r) (gammaSurv k r) :=
  ⟨integrable_gammaDens hk hr, gammaSurv_zero hk hr, fun x hx => by rw [inter_Ioi hx]; rfl⟩

/-! ## Moving the rate -/

lemma surv_above {k r c : ℝ} (hk : 0 < k) (hr : 0 < r) (hc : 0 < c) : gammaSurv k r c = above k (log (c * r / k)) / bigN k := gammaSurv_scaled hk hr hc

lemma continuousOn_rate {k c : ℝ} (hk : 0 < k) (hc : 0 < c) : ContinuousOn (fun r => gammaSurv k r c) (Ioi 0) := by
  have e : EqOn (fun r => gammaSurv k r c) (fun r => above k (log (c * r / k)) / bigN k) (Ioi 0) := fun r hr => surv_above hk hr hc
  refine ContinuousOn.congr ?_ e
  refine fun r hr => ContinuousAt.continuousWithinAt ?_
  have hr : 0 < r := hr
  have a : ContinuousAt (fun r : ℝ => (k, log (c * r / k))) r := by
    have : c * r / k ≠ 0 := by positivity
    fun_prop (disch := assumption)
  exact (ContinuousAt.comp (f := fun r : ℝ => (k, log (c * r / k))) (g := fun p : ℝ × ℝ => above p.1 p.2) (continuousAt_above hk) a).div_const _

/-- A higher rate, a lower chance to outlive any age. -/
lemma rate_lt {k r r₁ c : ℝ} (hk : 0 < k) (hr : 0 < r) (h : r < r₁) (hc : 0 < c) : gammaSurv k r₁ c < gammaSurv k r c := by
  have hr₁ := hr.trans h
  rw [surv_above hk hr hc, surv_above hk hr₁ hc]
  have l : log (c * r / k) < log (c * r₁ / k) := log_lt_log (by positivity) (by gcongr)
  refine div_lt_div_of_pos_right (sub_pos.1 ?_) (bigN_pos hk)
  rw [above_sub hk l.le]
  exact piece_pos measurableSet_Ioc (integrable_core hk).integrableOn l Ioo_subset_Ioc_self fun x _ => core_pos k x

/-- As the rate grows, no unit outlives `c`. -/
lemma rate_at_infinity {k c : ℝ} (hk : 0 < k) (hc : 0 < c) : Tendsto (fun r => gammaSurv k r c) atTop (𝓝 0) := by
  have a : Tendsto (fun r => log (c * r / k)) atTop atTop := tendsto_log_atTop.comp ((tendsto_id.const_mul_atTop hc).atTop_div_const hk)
  have b : Tendsto (fun r => exp (-(k * phi (max (log (c * r / k)) 0)))) atTop (𝓝 0) := by
    refine tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (Tendsto.const_mul_atTop hk ?_))
    refine tendsto_atTop_mono (fun r => ?_) (tendsto_atTop_add_const_right _ (-1) a)
    have := phi_ge_abs (max (log (c * r / k)) 0)
    have h1 := le_max_left (log (c * r / k)) 0
    have h2 := le_abs_self (max (log (c * r / k)) 0)
    linarith
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds b ?_ ?_
  · filter_upwards [Ioi_mem_atTop 0] with r hr using (gammaSurv_pos hk hr hc.le).le
  · filter_upwards [Ioi_mem_atTop 0] with r hr
    rw [surv_above hk hr hc]; exact upper_le hk

/-- As the rate goes to 0, every unit outlives `c`. -/
lemma rate_at_zero {k c : ℝ} (hk : 0 < k) (hc : 0 < c) : Tendsto (fun r => gammaSurv k r c) (𝓝[>] 0) (𝓝 1) := by
  have a : Tendsto (fun r => log (c * r / k)) (𝓝[>] 0) atBot := by
    refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
    · have := (by fun_prop : Continuous fun r : ℝ => c * r / k).tendsto 0
      simp only [mul_zero, zero_div] at this
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with r hr
      have hr : 0 < r := hr
      exact mem_Ioi.2 (by positivity)
  have b : Tendsto (fun r => 1 - exp (-(k * phi (min (log (c * r / k)) 0)))) (𝓝[>] 0) (𝓝 1) := by
    have : Tendsto (fun r => exp (-(k * phi (min (log (c * r / k)) 0)))) (𝓝[>] 0) (𝓝 0) := by
      refine tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp (Tendsto.const_mul_atTop hk ?_))
      refine tendsto_atTop_mono (fun r => ?_) (tendsto_atTop_add_const_right _ (-1) (tendsto_neg_atBot_atTop.comp a))
      have := phi_ge_abs (min (log (c * r / k)) 0)
      have h1 := min_le_left (log (c * r / k)) 0
      have h2 := neg_abs_le (min (log (c * r / k)) 0)
      simp only [Function.comp]; linarith
    simpa using this.const_sub 1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' b tendsto_const_nhds ?_ ?_
  · filter_upwards [self_mem_nhdsWithin] with r hr
    rw [surv_above hk hr hc]; linarith [lower_le (q := log (c * r / k)) hk]
  · filter_upwards [self_mem_nhdsWithin] with r hr
    rw [surv_above hk hr hc]
    refine (upper_le hk).trans (exp_le_one_iff.2 ?_)
    have := phi_nonneg (max (log (c * r / k)) 0)
    nlinarith

/-- For each shape some rate gives a unit any chance to outlive `c`. -/
lemma rate_exists {k c p : ℝ} (hk : 0 < k) (hc : 0 < c) (hp : 0 < p) (hp1 : p < 1) : ∃ r, 0 < r ∧ gammaSurv k r c = p := by
  obtain ⟨a, ha0, ha⟩ := (((rate_at_zero hk hc).eventually (lt_mem_nhds hp1)).and self_mem_nhdsWithin).exists.imp fun a h => And.symm h
  obtain ⟨b, hb, hab⟩ := (((rate_at_infinity hk hc).eventually (gt_mem_nhds hp)).and (Ioi_mem_atTop a)).exists
  have ha0 : 0 < a := ha0
  have hab : a < b := hab
  obtain ⟨r, hr, e⟩ := intermediate_value_Icc' hab.le ((continuousOn_rate hk hc).mono fun x hx => ha0.trans_le hx.1) ⟨hb.le, ha.le⟩
  exact ⟨r, ha0.trans_le hr.1, e⟩

/-! ## Lemma 2 -/

/-- With the same rate and one more in the shape the failure is later. -/
lemma shape_later {k r t : ℝ} (hk : 0 < k) (hr : 0 < r) (ht : 0 < t) : gammaSurv k r t < gammaSurv (k + 1) r t := by
  have hk1 : 0 < k + 1 := by linarith
  have ratio : ∀ x ∈ Ioi (0 : ℝ), gammaDens (k + 1) r x = r * x / k * gammaDens k r x := fun x hx => by
    have hx : 0 < x := hx
    unfold gammaDens
    rw [Gamma_add_one hk.ne', rpow_add_one hr.ne', show k + 1 - 1 = k - 1 + 1 by ring, rpow_add_one hx.ne']
    have := (Gamma_pos_of_pos hk).ne'
    field_simp
  have i := integrable_gammaDens hk hr
  have j := integrable_gammaDens hk1 hr
  by_cases h : r * t / k < 1
  · -- lower before `t`
    have low : 0 < ∫ x in Ioc 0 t, (gammaDens k r x - gammaDens (k + 1) r x) := by
      refine piece_pos measurableSet_Ioc ((i.mono_set Ioc_subset_Ioi_self).sub (j.mono_set Ioc_subset_Ioi_self)) ht Ioo_subset_Ioc_self fun x hx => ?_
      rw [ratio x hx.1]
      have a := gammaDens_pos hk hr hx.1
      have : r * x / k ≤ r * t / k := by have := hx.2; gcongr
      nlinarith
    rw [integral_sub (i.mono_set Ioc_subset_Ioi_self) (j.mono_set Ioc_subset_Ioi_self)] at low
    have sp : ∀ q, 0 < q → (∫ x in Ioc 0 t, gammaDens q r x) + gammaSurv q r t = 1 := fun q hq => by
      have l := integrable_gammaDens hq hr
      rw [← gammaSurv_zero hq hr]; unfold gammaSurv
      rw [← setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi (l.mono_set Ioc_subset_Ioi_self) (l.mono_set (Ioi_subset_Ioi ht.le)), Ioc_union_Ioi_eq_Ioi ht.le]
    linarith [sp k hk, sp (k + 1) hk1]
  · push Not at h
    have i' := i.mono_set (Ioi_subset_Ioi ht.le)
    have j' := j.mono_set (Ioi_subset_Ioi ht.le)
    have hi : 0 < ∫ x in Ioi t, (gammaDens (k + 1) r x - gammaDens k r x) := by
      refine piece_pos measurableSet_Ioi (j'.sub i') (by linarith : t < t + 1) Ioo_subset_Ioi_self fun x hx => ?_
      have hx : t < x := hx
      rw [ratio x (ht.trans hx)]
      have a := gammaDens_pos hk hr (ht.trans hx)
      have : r * t / k < r * x / k := by gcongr
      nlinarith
    rw [integral_sub j' i'] at hi
    unfold gammaSurv; linarith

/-- **Lemma 2** of gamma_beta_gompertz.rst for the Gamma. For every Gamma and every age `t` there is another with the same chance to fail by `t`, a lower one by every earlier age, a higher one by every later age, and a higher density at `t`. -/
theorem gamma_sharper {k r t : ℝ} (hk : 0 < k) (hr : 0 < r) (ht : 0 < t) :
    ∃ k₁ r₁, 0 < k₁ ∧ 0 < r₁ ∧ Sharper (Ioi 0) t (gammaDens k r) (gammaSurv k r) (gammaDens k₁ r₁) (gammaSurv k₁ r₁) := by
  have hk1 : 0 < k + 1 := by linarith
  have later := shape_later hk hr ht
  have h0 := gammaSurv_pos hk hr ht.le
  obtain ⟨b, hb, hrb⟩ := (((rate_at_infinity hk1 ht).eventually (gt_mem_nhds h0)).and (Ioi_mem_atTop r)).exists
  have hrb : r < b := hrb
  obtain ⟨r₁, h1, e⟩ := intermediate_value_Icc' hrb.le ((continuousOn_rate hk1 ht).mono fun x hx => hr.trans_le hx.1) ⟨hb.le, later.le⟩
  have hr₁ : 0 < r₁ := hr.trans_le h1.1
  have hne : r < r₁ := lt_of_le_of_ne h1.1 fun h => by subst h; exact later.ne' e
  refine ⟨k + 1, r₁, hk1, hr₁, sharper_of_concave isOpen_Ioi ordConnected_Ioi ht (gamma_isLaw hk hr) (gamma_isLaw hk1 hr₁) (fun x hx => gammaDens_pos hk hr hx) (fun x hx => gammaDens_pos hk1 hr₁ hx)
    ?_ e (fun x hx => (mem_Ioi.1 hx).le) fun x hx h0 => Or.inl ?_⟩
  · have c : StrictConcaveOn ℝ (Ioi 0) fun x : ℝ => log x + (((k + 1) * log r₁ - log (Gamma (k + 1)) - (k * log r - log (Gamma k))) - (r₁ - r) * x) := by
      refine strictConcaveOn_log_Ioi.add_concaveOn ⟨convex_Ioi 0, fun x _ y _ a b _ _ hab => ?_⟩
      simp only [smul_eq_mul]
      refine le_of_eq ?_
      linear_combination ((k + 1) * log r₁ - log (Gamma (k + 1)) - (k * log r - log (Gamma k))) * hab
    refine c.congr fun x hx => ?_
    simp only; rw [gamma_failed hk1 hr₁ hx, gamma_failed hk hr hx]; ring
  · have : x = 0 := le_antisymm (not_lt.1 hx) h0
    rw [this, inter_self]

/-! ## Theorem 1 -/

variable {rows : List Row}

lemma seen_pos' {row : Row} (h : row.Plain) {k r : ℝ} (hk : 0 < k) (hr : 0 < r) : 0 < lawSeen (gammaDens k r) (gammaSurv k r) row := by
  have := seen_pos h (log k, log k - log r)
  simpa [exp_log hk, exp_log hr] using this

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Gamma. If one age `t` explains every row, no Gamma is the best: for each there is a higher one. (But for rows that are all one-sided at `t`: see the two theorems that follow.) -/
theorem gamma_none_explained (h : ∀ row ∈ rows, row.Plain) {t : ℝ} (ht : 0 < t) (he : ∀ row ∈ rows, row.ExplainedBy t) (hn : ∃ row ∈ rows, ¬row.OneSidedAt (Ioi 0) t)
    {k r : ℝ} (hk : 0 < k) (hr : 0 < r) : ∃ k₁ r₁, 0 < k₁ ∧ 0 < r₁ ∧ gammaLogLik rows k r < gammaLogLik rows k₁ r₁ := by
  obtain ⟨k₁, r₁, hk₁, hr₁, s⟩ := gamma_sharper hk hr ht
  exact ⟨k₁, r₁, hk₁, hr₁, sharper_lik ht s (gammaSurv_zero hk hr) (gammaSurv_zero hk₁ hr₁) h he (fun row hrow => seen_pos' (h row hrow) hk hr) hn⟩

/-- The weight of a unit still running. -/
noncomputable def runWeight (row : Row) : ℝ :=
  match row.seen with
  | .running _ => row.n
  | _ => 0

/-- The weight of a unit that is known to have failed. -/
noncomputable def failWeight (row : Row) : ℝ :=
  match row.seen with
  | .running _ => 0
  | _ => row.n

/-- Rows that are all one-sided at `t` hang on the chance to outlive `t` alone. -/
lemma oneSided_lik (h : ∀ row ∈ rows, row.Plain) {t : ℝ} (ho : ∀ row ∈ rows, row.OneSidedAt (Ioi 0) t) {k r : ℝ} (hk : 0 < k) (hr : 0 < r) :
    gammaLogLik rows k r = (rows.map failWeight).sum * log (1 - gammaSurv k r t) + (rows.map runWeight).sum * log (gammaSurv k r t) := by
  unfold gammaLogLik; rw [lawLogLik_whole h (gammaSurv_zero hk hr)]
  induction rows with
  | nil => simp
  | cons row rest ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih (fun q hq => h q (by simp [hq])) fun q hq => ho q (by simp [hq])]
    have hp := h row (by simp)
    have o := ho row (by simp)
    obtain ⟨seen, l, r', n⟩ := row
    obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := hp
    have s0 := gammaSurv_zero hk hr
    cases seen with
    | failedAt x => exact absurd o id
    | running x =>
      have e : x = t := o (hs x rfl)
      subst e
      have : lawSeen (gammaDens k r) (gammaSurv k r) ⟨.running x, 0, ⊤, n⟩ = gammaSurv k r x := rfl
      rw [this]; simp only [failWeight, runWeight]; ring
    | failedBy x =>
      have e : x = t := o hl.1
      subst e
      have : lawSeen (gammaDens k r) (gammaSurv k r) ⟨.failedBy x, 0, ⊤, n⟩ = 1 - gammaSurv k r x := by rw [← s0]; rfl
      rw [this]; simp only [failWeight, runWeight]; ring
    | failedBetween a b =>
      obtain ⟨h1, h2, -⟩ := hl
      have h1 : 0 ≤ a := h1
      have eb : b = t := o.2 (h1.trans_lt h2)
      have ea : a = 0 := by
        by_contra hne
        have := o.1 (lt_of_le_of_ne h1 (Ne.symm hne)); linarith
      subst eb; subst ea
      have : lawSeen (gammaDens k r) (gammaSurv k r) ⟨.failedBetween 0 b, 0, ⊤, n⟩ = 1 - gammaSurv k r b := by rw [← s0]; rfl
      rw [this]; simp only [failWeight, runWeight]; ring

lemma surv_lt_one {k r t : ℝ} (hk : 0 < k) (hr : 0 < r) (ht : 0 < t) : gammaSurv k r t < 1 := by
  rw [surv_above hk hr ht, div_lt_one (bigN_pos hk)]
  linarith [above_add_below (q := log (t * r / k)) hk, below_pos (q := log (t * r / k)) hk]

lemma weights_nonneg (h : ∀ row ∈ rows, row.Plain) : 0 ≤ (rows.map failWeight).sum ∧ 0 ≤ (rows.map runWeight).sum := by
  constructor <;> refine List.sum_nonneg fun x hx => ?_ <;> obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx <;> have := (h row hr).1.1.le <;> obtain ⟨seen, l, r, n⟩ := row <;> cases seen <;>
    simp only [failWeight, runWeight] <;> first | exact this | exact le_rfl

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Gamma: rows that are all one-sided at the same age, and of one kind (no unit is known to have failed, or none is still running). Then no Gamma is the best. -/
theorem gamma_one_sided_one_kind (h : ∀ row ∈ rows, row.Plain) (hne : rows ≠ []) {t : ℝ} (ht : 0 < t) (ho : ∀ row ∈ rows, row.OneSidedAt (Ioi 0) t)
    (one : (rows.map failWeight).sum = 0 ∨ (rows.map runWeight).sum = 0) {k r : ℝ} (hk : 0 < k) (hr : 0 < r) : ∃ r₁, 0 < r₁ ∧ gammaLogLik rows k r < gammaLogLik rows k r₁ := by
  have tot : 0 < (rows.map failWeight).sum + (rows.map runWeight).sum := by
    have e : (rows.map failWeight).sum + (rows.map runWeight).sum = (rows.map Row.n).sum := by
      clear h hne ho one
      induction rows with
      | nil => simp
      | cons row rest ih =>
        simp only [List.map_cons, List.sum_cons]
        have : failWeight row + runWeight row = row.n := by obtain ⟨seen, l, r, n⟩ := row; cases seen <;> simp [failWeight, runWeight]
        linarith
    rw [e]; exact List.sum_pos _ (fun x hx => by obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hx; exact (h row hr).1.1) (by simpa using hne)
  rcases one with e | e
  · have hr1 : 0 < r / 2 := by linarith
    refine ⟨r / 2, hr1, ?_⟩
    rw [oneSided_lik h ho hk hr, oneSided_lik h ho hk hr1, e]
    have := log_lt_log (gammaSurv_pos hk hr ht.le) (rate_lt hk hr1 (by linarith : r / 2 < r) ht)
    rw [e, zero_add] at tot; nlinarith
  · have hr1 : 0 < 2 * r := by linarith
    refine ⟨2 * r, hr1, ?_⟩
    rw [oneSided_lik h ho hk hr, oneSided_lik h ho hk hr1, e]
    have a := surv_lt_one hk hr ht
    have b := rate_lt hk hr (by linarith : r < 2 * r) ht
    have := log_lt_log (by linarith : 0 < 1 - gammaSurv k r t) (by linarith : 1 - gammaSurv k r t < 1 - gammaSurv k (2 * r) t)
    rw [e, add_zero] at tot; nlinarith

/-- `F log (1 - x) + R log x` is highest at `x = R / (F + R)` alone. -/
lemma two_kinds {F R x : ℝ} (hF : 0 < F) (hR : 0 < R) (hx : 0 < x) (hx1 : x < 1) (hne : x ≠ R / (F + R)) :
    F * log (1 - x) + R * log x < F * log (1 - R / (F + R)) + R * log (R / (F + R)) := by
  have hT : 0 < F + R := by linarith
  have e : 1 - R / (F + R) = F / (F + R) := by field_simp; ring
  rw [e]
  have p1 : 0 < R / (F + R) := by positivity
  have p2 : 0 < F / (F + R) := by positivity
  have l1 := log_lt_sub_one_of_pos (div_pos hx p1) fun q => hne ((div_eq_one_iff_eq p1.ne').1 q)
  have l2 := log_le_sub_one_of_pos (div_pos (by linarith : 0 < 1 - x) p2)
  rw [log_div hx.ne' p1.ne'] at l1
  rw [log_div (by linarith) p2.ne'] at l2
  have m1 := mul_lt_mul_of_pos_left l1 hR
  have m2 := mul_le_mul_of_nonneg_left l2 hF.le
  have q1 : R * (x / (R / (F + R)) - 1) = (F + R) * x - R := by field_simp
  have q2 : F * ((1 - x) / (F / (F + R)) - 1) = (F + R) * (1 - x) - F := by field_simp
  rw [q1] at m1; rw [q2] at m2; linarith

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Gamma, its one exception: every row is one-sided at the same age `t`, and there are rows of both kinds. The best Gammas are those by which the share found failed fails by `t`, and there is one of every
shape: a whole curve. -/
theorem gamma_one_sided_curve (h : ∀ row ∈ rows, row.Plain) {t : ℝ} (ht : 0 < t) (ho : ∀ row ∈ rows, row.OneSidedAt (Ioi 0) t)
    (hF : 0 < (rows.map failWeight).sum) (hR : 0 < (rows.map runWeight).sum) :
    (∀ k, 0 < k → ∃ r, 0 < r ∧ gammaSurv k r t = (rows.map runWeight).sum / ((rows.map failWeight).sum + (rows.map runWeight).sum)) ∧
      ∀ k r, 0 < k → 0 < r → ((∀ k' r', 0 < k' → 0 < r' → gammaLogLik rows k' r' ≤ gammaLogLik rows k r) ↔
        gammaSurv k r t = (rows.map runWeight).sum / ((rows.map failWeight).sum + (rows.map runWeight).sum)) := by
  set F := (rows.map failWeight).sum with hFd
  set R := (rows.map runWeight).sum with hRd
  have p1 : R / (F + R) < 1 := by rw [div_lt_one (by linarith)]; linarith
  have ex : ∀ k, 0 < k → ∃ r, 0 < r ∧ gammaSurv k r t = R / (F + R) := fun k hk => rate_exists hk ht (by positivity) p1
  refine ⟨ex, fun k r hk hr => ⟨fun best => ?_, fun e k' r' hk' hr' => ?_⟩⟩
  · by_contra hne
    obtain ⟨r₁, hr₁, e⟩ := ex k hk
    have b := best k r₁ hk hr₁
    rw [oneSided_lik h ho hk hr, oneSided_lik h ho hk hr₁, e] at b
    exact absurd b (not_le.2 (two_kinds hF hR (gammaSurv_pos hk hr ht.le) (surv_lt_one hk hr ht) hne))
  · rw [oneSided_lik h ho hk hr, oneSided_lik h ho hk' hr', e]
    by_cases q : gammaSurv k' r' t = R / (F + R)
    · rw [q]
    · exact (two_kinds hF hR (gammaSurv_pos hk' hr' ht.le) (surv_lt_one hk' hr' ht) q).le

/-- An exact failure, or a range with two ends, is not one-sided. -/
lemma not_oneSided {row : Row} (h : row.Plain) (h2 : row.TwoEnded) (t : ℝ) : ¬row.OneSidedAt (Ioi 0) t := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, -⟩ := h
  rcases h2 with ⟨x, e⟩ | ⟨a, b, e, ha⟩
  · simp only at e; subst e; exact id
  · simp only at e; subst e
    obtain ⟨-, hab, -⟩ := hl
    exact fun q => hab.ne ((q.1 ha).trans (q.2 (ha.trans hab)).symm)

/-- **Theorem 2 (i)** of gamma_beta_gompertz.rst for the Gamma. Rows of every kind without truncation, one of them an exact failure or a range with two ends: there is a best Gamma exactly when no age explains every row. -/
theorem gamma_best_iff (h : ∀ row ∈ rows, row.Plain) (htwo : ∃ row ∈ rows, row.TwoEnded) :
    (∃ k r, 0 < k ∧ 0 < r ∧ ∀ k' r', 0 < k' → 0 < r' → gammaLogLik rows k' r' ≤ gammaLogLik rows k r) ↔ ¬OneAgeExplains rows := by
  refine ⟨?_, gamma_has_best h htwo⟩
  rintro ⟨k, r, hk, hr, best⟩ ⟨t, ht, he⟩
  obtain ⟨row, hrow, h2⟩ := htwo
  obtain ⟨k₁, r₁, hk₁, hr₁, lt⟩ := gamma_none_explained h ht he ⟨row, hrow, not_oneSided (h row hrow) h2 t⟩ hk hr
  exact absurd (best k₁ r₁ hk₁ hr₁) (not_le.2 lt)

end Surpyval.GammaBetaGompertzGamma

#print axioms Surpyval.GammaBetaGompertzGamma.gamma_sharper
#print axioms Surpyval.GammaBetaGompertzGamma.gamma_none_explained
#print axioms Surpyval.GammaBetaGompertzGamma.gamma_one_sided_one_kind
#print axioms Surpyval.GammaBetaGompertzGamma.gamma_one_sided_curve
#print axioms Surpyval.GammaBetaGompertzGamma.gamma_best_iff
