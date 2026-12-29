import SurpyvalProofs.LargerFamiliesRows

/-!
Theorem 2 of larger_families.rst: where one age explains every row there is no best answer, but where every finite end is that one
age and there are both units found failed and units still running: then a whole curve of laws is the best. It is of any set of
densities of the log age that holds, with a law, that law moved and stretched, as each of the families of the page does.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows

namespace Surpyval.LargerFamiliesOneAge

/-- A set of laws of the log age, given by their densities: above 0 everywhere, with the integral 1; and with a law of `u` it has the
law of `y` with `u = ρ y - a`. -/
structure Laws (M : Set (ℝ → ℝ)) : Prop where
  pos : ∀ g ∈ M, ∀ y, 0 < g y
  integrable : ∀ g ∈ M, Integrable g
  one : ∀ g ∈ M, ∫ y, g y = 1
  placed : ∀ g ∈ M, ∀ r a, 0 < r → placed g r a ∈ M

/-- A best answer in `M`. -/
def IsBest (M : Set (ℝ → ℝ)) (rows : List Row) (g : ℝ → ℝ) : Prop :=
  g ∈ M ∧ ∀ f ∈ M, logLik rows f ≤ logLik rows g

variable {M : Set (ℝ → ℝ)} {g : ℝ → ℝ}

lemma chance_pos (hg : ∀ y, 0 < g y) (hi : Integrable g) {S : Set ℝ} {l r : ℝ} (hlr : l < r) (hsub : Ioo l r ⊆ S) :
    0 < ∫ y in S, g y := by
  refine (setIntegral_pos_iff_support_of_nonneg_ae (.of_forall fun y => (hg y).le) hi.integrableOn).2 ?_
  have : Function.support g = univ := by ext y; simp [(hg y).ne']
  rw [this, univ_inter]
  exact lt_of_lt_of_le (by simpa using hlr) (measure_mono hsub)

lemma chance_lt (hg : ∀ y, 0 < g y) (hi : Integrable g) {S T : Set ℝ} (hS : MeasurableSet S) (hT : MeasurableSet T)
    (hST : S ⊆ T) {l r : ℝ} (hlr : l < r) (hsub : Ioo l r ⊆ T \ S) : ∫ y in S, g y < ∫ y in T, g y := by
  have h := chance_pos hg hi hlr hsub
  rw [setIntegral_sdiff hS hi.integrableOn hST] at h
  linarith

lemma chance_le (hg : ∀ y, 0 < g y) (hi : Integrable g) {S T : Set ℝ} (hST : S ⊆ T) :
    ∫ y in S, g y ≤ ∫ y in T, g y :=
  setIntegral_mono_set hi.integrableOn (.of_forall fun y => (hg y).le) (.of_forall fun _ hx => hST hx)

lemma lik_pos (hg : ∀ y, 0 < g y) (hi : Integrable g) {row : Row} (h : row.Legal) : 0 < row.known.lik g := by
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y => exact hg y
  | .running y => exact chance_pos hg hi (show y < y + 1 by linarith) fun z hz => hz.1.le
  | .failedBy y => exact chance_pos hg hi (show y - 1 < y by linarith) fun z hz => hz.2.le
  | .failedBetween l r => exact chance_pos hg hi h.2 Ioo_subset_Icc_self

/-- The law of `t + (Y - t) / s`. -/
def drawn (g : ℝ → ℝ) (t s : ℝ) : ℝ → ℝ := placed g s ((s - 1) * t)

lemma drawn_chance {t s : ℝ} (hs : 0 < s) {S : Set ℝ} (hS : MeasurableSet S) :
    ∫ y in S, drawn g t s y = ∫ y in {u | (u + (s - 1) * t) / s ∈ S}, g y := by
  rw [drawn, integral_placed _ hs _ hS, integral_indicator (measurable_allowed hS _ _)]

/-- Whether a row gains: a failure at `t`, or a finite end other than `t`. -/
def Gains (t : ℝ) : Known → Prop
  | .failedAt y => y = t
  | .running y => y ≠ t
  | .failedBy y => y ≠ t
  | .failedBetween _ _ => True

lemma drawn_lik (hg : ∀ y, 0 < g y) (hi : Integrable g) {t s : ℝ} (hs : 1 < s) {row : Row} (h : row.Legal)
    (ht : t ∈ row.known.range) :
    row.known.lik g ≤ row.known.lik (drawn g t s) ∧ (Gains t row.known → row.known.lik g < row.known.lik (drawn g t s)) := by
  have h0 : 0 < s := by linarith
  -- `u` in terms of `(u + (s - 1) t) / s`
  have le1 : ∀ {u y : ℝ}, y ≤ (u + (s - 1) * t) / s ↔ t + s * (y - t) ≤ u := by
    intro u y; rw [le_div_iff₀ h0]; constructor <;> intro h <;> linarith
  have le2 : ∀ {u y : ℝ}, (u + (s - 1) * t) / s ≤ y ↔ u ≤ t + s * (y - t) := by
    intro u y; rw [div_le_iff₀ h0]; constructor <;> intro h <;> linarith
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    have e : y = t := ht.symm
    subst e
    have : drawn g y s y = s * g y := by simp only [drawn, placed]; congr 2; ring
    simp only [Known.lik, this]
    have := hg y
    exact ⟨by nlinarith, fun _ => by nlinarith⟩
  | .running y =>
    have ht : y ≤ t := ht
    simp only [Known.lik, Known.range]
    rw [drawn_chance h0 measurableSet_Ici]
    have hsub : Ici y ⊆ {u | (u + (s - 1) * t) / s ∈ Ici y} := fun u hu => le1.2 (by
      have : y ≤ u := hu; nlinarith)
    refine ⟨chance_le hg hi hsub, fun hy => ?_⟩
    have hy : y < t := lt_of_le_of_ne ht hy
    refine chance_lt hg hi measurableSet_Ici (measurable_allowed measurableSet_Ici _ _) hsub
      (show t + s * (y - t) < y by nlinarith) fun u hu => ⟨le1.2 hu.1.le, fun h => ?_⟩
    have : y ≤ u := h
    linarith [hu.2]
  | .failedBy y =>
    have ht : t ≤ y := ht
    simp only [Known.lik, Known.range]
    rw [drawn_chance h0 measurableSet_Iic]
    have hsub : Iic y ⊆ {u | (u + (s - 1) * t) / s ∈ Iic y} := fun u hu => le2.2 (by
      have : u ≤ y := hu; nlinarith)
    refine ⟨chance_le hg hi hsub, fun hy => ?_⟩
    have hy : t < y := lt_of_le_of_ne ht (Ne.symm hy)
    refine chance_lt hg hi measurableSet_Iic (measurable_allowed measurableSet_Iic _ _) hsub
      (show y < t + s * (y - t) by nlinarith) fun u hu => ⟨le2.2 hu.2.le, fun h => ?_⟩
    have : u ≤ y := h
    linarith [hu.1]
  | .failedBetween l r =>
    have hlt : l ≤ t := ht.1
    have htr : t ≤ r := ht.2
    have hlr : l < r := h.2
    simp only [Known.lik, Known.range]
    rw [drawn_chance h0 measurableSet_Icc]
    have hsub : Icc l r ⊆ {u | (u + (s - 1) * t) / s ∈ Icc l r} := fun u hu =>
      ⟨le1.2 (by nlinarith [hu.1]), le2.2 (by nlinarith [hu.2])⟩
    refine ⟨chance_le hg hi hsub, fun _ => ?_⟩
    rcases hlt.lt_or_eq with hl | hl
    · refine chance_lt hg hi measurableSet_Icc (measurable_allowed measurableSet_Icc _ _) hsub
        (show t + s * (l - t) < l by nlinarith) fun u hu => ⟨⟨le1.2 hu.1.le, le2.2 (by nlinarith [hu.2])⟩, fun h => ?_⟩
      linarith [hu.2, h.1]
    · have hr : t < r := by linarith
      refine chance_lt hg hi measurableSet_Icc (measurable_allowed measurableSet_Icc _ _) hsub
        (show r < t + s * (r - t) by nlinarith) fun u hu => ⟨⟨le1.2 (by nlinarith [hu.1]), le2.2 hu.2.le⟩, fun h => ?_⟩
      linarith [hu.1, h.2]

/-- **Theorem 2** of larger_families.rst, first part. Let the age `t` explain every row (be in its range). If some row is a failure, or
has a finite end other than `t`, then every member is less likely than another: there is no best answer. -/
theorem families_no_best_of_one_age (hM : Laws M) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {t : ℝ}
    (ht : ∀ row ∈ rows, t ∈ row.known.range) (hgain : ∃ row ∈ rows, Gains t row.known) (g : ℝ → ℝ) : ¬IsBest M rows g := by
  rintro ⟨hgM, hbest⟩
  have hg := hM.pos g hgM
  have hi := hM.integrable g hgM
  have hd : drawn g t 2 ∈ M := hM.placed g hgM 2 _ two_pos
  refine absurd (hbest _ hd) (not_le.2 ?_)
  obtain ⟨row, hrow, hr⟩ := hgain
  refine List.sum_lt_sum _ _ (fun r hr => ?_) ⟨row, hrow, ?_⟩
  · exact mul_le_mul_of_nonneg_left (log_le_log (lik_pos hg hi (h r hr))
      (drawn_lik hg hi one_lt_two (h r hr) (ht r hr)).1) (h r hr).1.le
  · exact mul_lt_mul_of_pos_left (log_lt_log (lik_pos hg hi (h row hrow))
      ((drawn_lik hg hi one_lt_two (h row hrow) (ht row hrow)).2 hr)) (h row hrow).1

/-- **Theorem 2** in the words of the page: a failure at a known age (then at `t`) is a gain. -/
theorem families_failure_gains {rows : List Row} {t y n : ℝ} (ht : ∀ row ∈ rows, t ∈ row.known.range)
    (hr : ⟨.failedAt y, n⟩ ∈ rows) : ∃ row ∈ rows, Gains t row.known :=
  ⟨_, hr, (ht _ hr : t = y).symm⟩

/-! ## Every finite end is the one age -/

/-- The weight of the units found failed, and of those still running. -/
def foundFailed (rows : List Row) : ℝ := (rows.map fun row => match row.known with | .failedBy _ => row.n | _ => 0).sum
def stillRunning (rows : List Row) : ℝ := (rows.map fun row => match row.known with | .running _ => row.n | _ => 0).sum

lemma chance_after (hi : Integrable g) (h1 : ∫ y, g y = 1) (t : ℝ) : ∫ y in Ici t, g y = 1 - ∫ y in Iic t, g y := by
  rw [integral_Ici_eq_integral_Ioi, ← h1, ← integral_add_compl measurableSet_Iic hi, compl_Iic]; ring

lemma logLik_one_age (hi : Integrable g) (h1 : ∫ y, g y = 1) {rows : List Row} {t : ℝ}
    (hno : ∀ row ∈ rows, ¬Gains t row.known) (ht : ∀ row ∈ rows, t ∈ row.known.range) :
    logLik rows g = foundFailed rows * log (∫ y in Iic t, g y) + stillRunning rows * log (1 - ∫ y in Iic t, g y) := by
  induction rows with
  | nil => simp [logLik, foundFailed, stillRunning]
  | cons row rows ih =>
    have ih := ih (fun r hr => hno r (List.mem_cons_of_mem _ hr)) fun r hr => ht r (List.mem_cons_of_mem _ hr)
    have h0 := hno row List.mem_cons_self
    have h2 := ht row List.mem_cons_self
    simp only [logLik, foundFailed, stillRunning, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    obtain ⟨known, n⟩ := row
    match known with
    | .failedAt y => exact absurd (h2 : t = y).symm h0
    | .running y =>
      have e : y = t := not_not.1 h0
      subst e
      simp only [Known.lik, Known.range, chance_after hi h1]; ring
    | .failedBy y =>
      have e : y = t := not_not.1 h0
      subst e
      simp only [Known.lik, Known.range]; ring
    | .failedBetween l r => exact absurd trivial h0

lemma up_to_mem (hg : ∀ y, 0 < g y) (hi : Integrable g) (h1 : ∫ y, g y = 1) (t : ℝ) :
    0 < ∫ y in Iic t, g y ∧ ∫ y in Iic t, g y < 1 := by
  have a := chance_pos hg hi (show t - 1 < t by linarith) (S := Iic t) fun z hz => hz.2.le
  have b := chance_pos hg hi (show t < t + 1 by linarith) (S := Ici t) fun z hz => hz.1.le
  rw [chance_after hi h1] at b
  exact ⟨a, by linarith⟩

/-- A law can be moved so that any share between 0 and 1 is up to `t`. -/
lemma moved_to (hi : Integrable g) (h1 : ∫ y, g y = 1) (t : ℝ) {x : ℝ} (h0x : 0 < x) (hx1 : x < 1) :
    ∃ a, ∫ y in Iic t, placed g 1 a y = x := by
  have e : ∀ a, ∫ y in Iic t, placed g 1 a y = ∫ y in Iic (t - a), g y := by
    intro a
    rw [integral_placed _ one_pos _ measurableSet_Iic, integral_indicator (measurable_allowed measurableSet_Iic _ _)]
    congr 2; ext u
    show (u + a) / 1 ≤ t ↔ u ≤ t - a
    rw [div_one]; constructor <;> intro h <;> linarith
  have hc : Continuous fun z => ∫ y in Iic z, g y := by
    have h : (fun z => ∫ y in Iic z, g y) = fun z => (∫ y in Iic 0, g y) + ∫ y in (0 : ℝ)..z, g y := by
      ext z
      rw [← intervalIntegral.integral_Iic_sub_Iic hi.integrableOn hi.integrableOn]; ring
    rw [h]
    exact continuous_const.add (intervalIntegral.continuous_primitive (fun a b => hi.intervalIntegrable) 0)
  have hbot : Filter.Tendsto (fun z => ∫ y in Iic z, g y) Filter.atBot (nhds 0) := by
    have h := (aecover_Ioi (μ := volume) (Filter.tendsto_id (α := ℝ) (x := Filter.atBot))).integral_tendsto_of_countably_generated hi
    have e : (fun z => ∫ y in Iic z, g y) = fun z => 1 - ∫ y in Ioi (id z), g y := by
      ext z
      rw [← h1, ← integral_add_compl (measurableSet_Iic (a := z)) hi, compl_Iic]; simp
    rw [e, show (0 : ℝ) = 1 - ∫ y, g y by rw [h1]; ring]
    exact h.const_sub 1
  have htop : Filter.Tendsto (fun z => ∫ y in Iic z, g y) Filter.atTop (nhds 1) := by
    rw [← h1]
    exact (aecover_Iic (μ := volume) (Filter.tendsto_id (α := ℝ) (x := Filter.atTop))).integral_tendsto_of_countably_generated hi
  obtain ⟨p, hp⟩ := (hbot.eventually_lt_const h0x).exists
  obtain ⟨q, hq⟩ := (htop.eventually_const_lt hx1).exists
  obtain ⟨z, hz⟩ := mem_range_of_exists_le_of_exists_ge hc ⟨p, hp.le⟩ ⟨q, hq.le⟩
  exact ⟨t - z, by rw [e, sub_sub_cancel]; exact hz⟩

/-- `A log x + B log (1 - x)` is highest at `x = A / (A + B)` alone. -/
lemma share_le {A B x : ℝ} (hA : 0 < A) (hB : 0 < B) (h0 : 0 < x) (h1 : x < 1) :
    A * log x + B * log (1 - x) ≤ A * log (A / (A + B)) + B * log (1 - A / (A + B)) ∧
      (A * log x + B * log (1 - x) = A * log (A / (A + B)) + B * log (1 - A / (A + B)) → x = A / (A + B)) := by
  set p := A / (A + B) with hp
  have hp0 : 0 < p := by positivity
  have hp1 : 1 - p = B / (A + B) := by rw [hp]; field_simp; ring
  have hq0 : 0 < 1 - p := by rw [hp1]; positivity
  have a1 : A = (A + B) * p := by rw [hp]; field_simp
  have b1 : B = (A + B) * (1 - p) := by rw [hp1]; field_simp
  have l1 : log x - log p = log (x / p) := (log_div h0.ne' hp0.ne').symm
  have l2 : log (1 - x) - log (1 - p) = log ((1 - x) / (1 - p)) := (log_div (by linarith) hq0.ne').symm
  have s : A * (x / p - 1) + B * ((1 - x) / (1 - p) - 1) = 0 := by
    have e1 : A * (x / p) = (A + B) * x := by rw [div_eq_mul_inv]; nth_rewrite 1 [a1]; field_simp
    have e2 : B * ((1 - x) / (1 - p)) = (A + B) * (1 - x) := by rw [div_eq_mul_inv]; nth_rewrite 1 [b1]; field_simp
    linear_combination e1 + e2
  have u1 := log_le_sub_one_of_pos (div_pos h0 hp0)
  have u2 := log_le_sub_one_of_pos (div_pos (show 0 < 1 - x by linarith) hq0)
  refine ⟨by nlinarith, fun h => ?_⟩
  by_contra hne
  have := log_lt_sub_one_of_pos (div_pos h0 hp0) (by rw [Ne, div_eq_one_iff_eq hp0.ne']; exact hne)
  nlinarith

/-- **Theorem 2** of larger_families.rst, the exception. Let every finite end be the age `t`, and no row a failure at a known age (no row
`Gains`). With units found failed and units still running, the best answers are exactly the laws by which the share of
those found failed has failed by `t`. -/
theorem families_best_of_one_age (hM : Laws M) (hne : M.Nonempty) {rows : List Row} {t : ℝ}
    (ht : ∀ row ∈ rows, t ∈ row.known.range) (hno : ∀ row ∈ rows, ¬Gains t row.known) (hF : 0 < foundFailed rows)
    (hR : 0 < stillRunning rows) (g : ℝ → ℝ) :
    IsBest M rows g ↔ g ∈ M ∧ ∫ y in Iic t, g y = foundFailed rows / (foundFailed rows + stillRunning rows) := by
  set A := foundFailed rows
  set B := stillRunning rows
  have e : ∀ f ∈ M, logLik rows f = A * log (∫ y in Iic t, f y) + B * log (1 - ∫ y in Iic t, f y) := fun f hf =>
    logLik_one_age (hM.integrable f hf) (hM.one f hf) hno ht
  have m := fun f hf => up_to_mem (hM.pos f hf) (hM.integrable f hf) (hM.one f hf) t
  constructor
  · rintro ⟨hg, hb⟩
    refine ⟨hg, ?_⟩
    obtain ⟨f, hf⟩ := hne
    have hp : 0 < A / (A + B) ∧ A / (A + B) < 1 := ⟨by positivity, (div_lt_one (by positivity)).2 (by linarith)⟩
    obtain ⟨a, ha⟩ := moved_to (hM.integrable f hf) (hM.one f hf) t hp.1 hp.2
    have h := hb _ (hM.placed f hf 1 a one_pos)
    rw [e _ (hM.placed f hf 1 a one_pos), e g hg, ha] at h
    have s := share_le hF hR (m g hg).1 (m g hg).2
    exact s.2 (le_antisymm s.1 h)
  · rintro ⟨hg, hx⟩
    refine ⟨hg, fun f hf => ?_⟩
    rw [e f hf, e g hg, hx]
    exact (share_le hF hR (m f hf).1 (m f hf).2).1

/-- ... and these are a whole curve: at every spread (`placed g r 0` for a member `g` and `r > 0`) there is one, once it is moved. -/
theorem families_curve_of_one_age (hM : Laws M) {rows : List Row} {t : ℝ}
    (ht : ∀ row ∈ rows, t ∈ row.known.range) (hno : ∀ row ∈ rows, ¬Gains t row.known) (hF : 0 < foundFailed rows)
    (hR : 0 < stillRunning rows) (hg : g ∈ M) {r : ℝ} (hr : 0 < r) :
    ∃ a, IsBest M rows (placed (placed g r 0) 1 a) := by
  have hf := hM.placed g hg r 0 hr
  have hp : 0 < foundFailed rows / (foundFailed rows + stillRunning rows) := by positivity
  obtain ⟨a, ha⟩ := moved_to (hM.integrable _ hf) (hM.one _ hf) t hp ((div_lt_one (by positivity)).2 (by linarith))
  exact ⟨a, (families_best_of_one_age hM ⟨g, hg⟩ ht hno hF hR _).2 ⟨hM.placed _ hf 1 a one_pos, ha⟩⟩

/-- **Theorem 2** of larger_families.rst, with every finite end at `t` and one kind of row only: there is no best answer. -/
theorem families_no_best_of_one_kind (hM : Laws M) {rows : List Row} {t : ℝ}
    (ht : ∀ row ∈ rows, t ∈ row.known.range) (hno : ∀ row ∈ rows, ¬Gains t row.known)
    (hone : (0 < foundFailed rows ∧ stillRunning rows = 0) ∨ (foundFailed rows = 0 ∧ 0 < stillRunning rows)) (g : ℝ → ℝ) :
    ¬IsBest M rows g := by
  rintro ⟨hg, hb⟩
  have m := up_to_mem (hM.pos g hg) (hM.integrable g hg) (hM.one g hg) t
  set x := ∫ y in Iic t, g y with hx
  have e : ∀ f ∈ M, logLik rows f = _ := fun f hf => logLik_one_age (hM.integrable f hf) (hM.one f hf) hno ht
  rcases hone with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · obtain ⟨a, ha⟩ := moved_to (hM.integrable g hg) (hM.one g hg) t (show 0 < (x + 1) / 2 by linarith) (by linarith)
    have hf := hM.placed g hg 1 a one_pos
    have h := hb _ hf
    rw [e _ hf, e g hg, ha, h2, zero_mul, zero_mul, add_zero, add_zero, ← hx] at h
    exact absurd h (not_le.2 (mul_lt_mul_of_pos_left (log_lt_log m.1 (by linarith)) h1))
  · obtain ⟨a, ha⟩ := moved_to (hM.integrable g hg) (hM.one g hg) t (show 0 < x / 2 by linarith) (by linarith)
    have hf := hM.placed g hg 1 a one_pos
    have h := hb _ hf
    rw [e _ hf, e g hg, ha, h1, zero_mul, zero_mul, zero_add, zero_add, ← hx] at h
    exact absurd h (not_le.2 (mul_lt_mul_of_pos_left (log_lt_log (by linarith) (by linarith)) h2))

end Surpyval.LargerFamiliesOneAge

#print axioms Surpyval.LargerFamiliesOneAge.families_no_best_of_one_age
#print axioms Surpyval.LargerFamiliesOneAge.families_best_of_one_age
#print axioms Surpyval.LargerFamiliesOneAge.families_curve_of_one_age
#print axioms Surpyval.LargerFamiliesOneAge.families_no_best_of_one_kind
