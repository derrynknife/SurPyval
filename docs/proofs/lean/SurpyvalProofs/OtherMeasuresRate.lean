import SurpyvalProofs.OtherMeasuresSpacings
import SurpyvalProofs.GeneralBest

/-!
# The Exponential and the Rayleigh by spacings

**Theorem 8** of `docs/proofs/other_measures.rst`. `y` is the age, or half its square (`Gauge`), and the chance to outlive an age is `exp (- l y)`. The rate `l > 0` is that of the Exponential, and `1 / σ ^ 2` for the Rayleigh (`rayleigh_gauge`).

* `rate_one_best_iff`: for any rows of units (`Units` of `FirstPageFamilies.lean`): there is exactly one best rate exactly if some unit is known to have failed and some to have lasted past an age above 0. `rate_none`: else there is none, if some row says something. `rate_only_peak`: no other top.
* `spacings_rate_iff`: so by Theorem 6 for the product of spacings, where one exact failure is enough.
-/

open Real Set Filter Topology

namespace Surpyval.OtherMeasuresRate

open FirstPageFamilies DirectSpacingsFit OtherMeasuresSpacings

/-- The age, or half its square, with its slope. -/
structure Gauge where
  y : ℝ → ℝ
  dy : ℝ → ℝ
  zero : y 0 = 0
  rises : StrictMonoOn y (Ici 0)
  slope : ∀ x, 0 < x → HasDerivAt y (dy x) x
  slope_pos : ∀ x, 0 < x → 0 < dy x

namespace Gauge

/-- The Exponential. -/
def age : Gauge := ⟨fun x => x, fun _ => 1, rfl, fun _ _ _ _ h => h, fun x _ => hasDerivAt_id x, fun _ _ => one_pos⟩

/-- The Rayleigh. -/
noncomputable def square : Gauge := ⟨fun x => x ^ 2 / 2, fun x => x, by simp, fun a (ha : 0 ≤ a) b _ h => by simp only; nlinarith, fun x _ => ((hasDerivAt_pow 2 x).div_const 2).congr_deriv (by norm_num), fun _ h => h⟩

variable (g : Gauge)

/-- The chance to have failed by an age, and the density. -/
noncomputable def F (l x : ℝ) : ℝ := 1 - exp (-(l * g.y x))
noncomputable def f (l x : ℝ) : ℝ := l * g.dy x * exp (-(l * g.y x))

lemma y_pos {x : ℝ} (hx : 0 < x) : 0 < g.y x := by have := g.rises (mem_Ici.2 le_rfl) (mem_Ici.2 hx.le) hx; rwa [g.zero] at this

lemma y_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ g.y x := by
  rcases hx.eq_or_lt with rfl | h
  · rw [g.zero]
  · exact (g.y_pos h).le

end Gauge

/-- The Rayleigh of SurPyval with the scale `σ`. -/
theorem rayleigh_gauge {σ : ℝ} (hσ : 0 < σ) (x : ℝ) : Gauge.square.F (1 / σ ^ 2) x = 1 - exp (-(x ^ 2 / (2 * σ ^ 2))) ∧ Gauge.square.f (1 / σ ^ 2) x = x / σ ^ 2 * exp (-(x ^ 2 / (2 * σ ^ 2))) := by
  have e : 1 / σ ^ 2 * (x ^ 2 / 2) = x ^ 2 / (2 * σ ^ 2) := by field_simp
  simp only [Gauge.F, Gauge.f, Gauge.square, e]
  exact ⟨trivial, by ring⟩

variable {g : Gauge} {units : List Units}

/-- The unit is known to have failed, exactly or by some age. -/
def Failed (u : Units) : Prop := match u.seen with | .running _ => False | _ => True

/-- The unit is known to have lasted past an age above 0. -/
def Lasted (u : Units) : Prop := match u.seen with | .failedAt x => 0 < x | .running x => 0 < x | .failedBy _ => False | .failedBetween x _ => 0 < x

/-- What a row of one unit adds, by the values of `y`, and its slope in the rate. -/
noncomputable def value (g : Gauge) (u : Units) (l : ℝ) : ℝ := log (LS.seenChance (g.F l) (g.f l) u.seen)

/-- `w / (exp (l w) - 1)`. -/
noncomputable def pull (w l : ℝ) : ℝ := w / (exp (l * w) - 1)

noncomputable def slope (g : Gauge) (u : Units) (l : ℝ) : ℝ := match u.seen with
  | .failedAt x => 1 / l - g.y x
  | .running x => -g.y x
  | .failedBy x => pull (g.y x) l
  | .failedBetween x z => -g.y x + pull (g.y z - g.y x) l

lemma pull_deriv {w l : ℝ} (hw : 0 < w) (hl : 0 < l) : HasDerivAt (fun l => log (1 - exp (-(l * w)))) (pull w l) l := by
  have p : 0 < 1 - exp (-(l * w)) := sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos hl hw)))
  have q : 0 < exp (l * w) - 1 := sub_pos.2 (one_lt_exp_iff.2 (mul_pos hl hw))
  refine (((((hasDerivAt_id l).mul_const w).neg.exp).const_sub 1).log p.ne').congr_deriv ?_
  simp only [id, Pi.neg_apply, pull]
  have e : exp (l * w) * exp (-(l * w)) = 1 := by rw [← exp_add]; simp
  rw [div_eq_div_iff p.ne' q.ne']; linear_combination w * e

lemma pull_falls {w : ℝ} (hw : 0 < w) : StrictAntiOn (pull w) (Ioi 0) := fun l hl l' _ h => by
  have hl : 0 < l := hl
  have q : 0 < exp (l * w) - 1 := sub_pos.2 (one_lt_exp_iff.2 (mul_pos hl hw))
  exact div_lt_div_of_pos_left hw q (sub_lt_sub_right (exp_lt_exp.2 (mul_lt_mul_of_pos_right h hw)) 1)

lemma pull_pos {w l : ℝ} (hw : 0 < w) (hl : 0 < l) : 0 < pull w l := div_pos hw (sub_pos.2 (one_lt_exp_iff.2 (mul_pos hl hw)))

/-- The value, written out. -/
noncomputable def formula (g : Gauge) (u : Units) (l : ℝ) : ℝ := match u.seen with
  | .failedAt x => log l + log (g.dy x) - l * g.y x
  | .running x => -(l * g.y x)
  | .failedBy x => log (1 - exp (-(l * g.y x)))
  | .failedBetween x z => -(l * g.y x) + log (1 - exp (-(l * (g.y z - g.y x))))

lemma value_eq {u : Units} (h : u.Legal .log) {l : ℝ} (hl : 0 < l) : value g u l = formula g u l := by
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, h⟩ := h
  cases seen with
  | failedAt x =>
    have := g.slope_pos x h
    simp only [value, formula, LS.seenChance, Gauge.f]
    rw [log_mul (by positivity) (exp_pos _).ne', log_mul hl.ne' this.ne', log_exp]; ring
  | running x => simp only [value, formula, LS.seenChance, Gauge.F]; rw [sub_sub_cancel, log_exp]
  | failedBy x => rfl
  | failedBetween x z =>
    have w : 0 < g.y z - g.y x := sub_pos.2 (g.rises (mem_Ici.2 h.1) (mem_Ici.2 (h.1.trans h.2.le)) h.2)
    have p : 0 < 1 - exp (-(l * (g.y z - g.y x))) := sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos hl w)))
    have e : 1 - exp (-(l * g.y z)) - (1 - exp (-(l * g.y x))) = exp (-(l * g.y x)) * (1 - exp (-(l * (g.y z - g.y x)))) := by rw [mul_sub, ← exp_add]; ring_nf
    simp only [value, formula, LS.seenChance, Gauge.F]
    rw [e, log_mul (exp_pos _).ne' p.ne', log_exp]

lemma gap_pos {x z : ℝ} (h : 0 ≤ x ∧ x < z) : 0 < g.y z - g.y x := sub_pos.2 (g.rises (mem_Ici.2 h.1) (mem_Ici.2 (h.1.trans h.2.le)) h.2)

lemma value_deriv {u : Units} (h : u.Legal .log) {l : ℝ} (hl : 0 < l) : HasDerivAt (value g u) (slope g u l) l := by
  have key : value g u =ᶠ[𝓝 l] formula g u := by filter_upwards [lt_mem_nhds hl] with z hz using value_eq h hz
  refine HasDerivAt.congr_of_eventuallyEq ?_ key
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, h⟩ := h
  have lin : ∀ c : ℝ, HasDerivAt (fun l => l * c) c l := fun c => by simpa using (hasDerivAt_id l).mul_const c
  cases seen with
  | failedAt x => exact (((hasDerivAt_log hl.ne').add_const _).sub (lin _)).congr_deriv (by simp [slope])
  | running x => exact (lin _).neg
  | failedBy x => exact pull_deriv (g.y_pos h) hl
  | failedBetween x z => exact (lin _).neg.add (pull_deriv (gap_pos h) hl)

lemma slope_falls {u : Units} (h : u.Legal .log) : AntitoneOn (slope g u) (Ioi 0) ∧ (Failed u → StrictAntiOn (slope g u) (Ioi 0)) := by
  have strict : Failed u → StrictAntiOn (slope g u) (Ioi 0) := fun hf => by
    obtain ⟨seen, n⟩ := u
    obtain ⟨-, h⟩ := h
    cases seen with
    | failedAt x => exact fun l hl l' _ hlt => sub_lt_sub_right (one_div_lt_one_div_of_lt hl hlt) _
    | running x => exact hf.elim
    | failedBy x => exact pull_falls (g.y_pos h)
    | failedBetween x z => exact fun l hl l' hl' hlt => (add_lt_add_iff_left _).2 (pull_falls (gap_pos h) hl hl' hlt)
  refine ⟨?_, strict⟩
  by_cases hf : Failed u
  · exact (strict hf).antitoneOn
  · obtain ⟨seen, n⟩ := u
    cases seen with
    | running x => exact fun _ _ _ _ _ => le_rfl
    | _ => exact absurd trivial hf

/-- The log-likelihood of the rows, and its slope. -/
noncomputable def total (g : Gauge) (units : List Units) (l : ℝ) : ℝ := (units.map fun u => u.n * value g u l).sum
noncomputable def totalSlope (g : Gauge) (units : List Units) (l : ℝ) : ℝ := (units.map fun u => u.n * slope g u l).sum

lemma total_deriv (h : ∀ u ∈ units, u.Legal .log) {l : ℝ} (hl : 0 < l) : HasDerivAt (total g units) (totalSlope g units l) l := by
  unfold total totalSlope
  induction units with
  | nil => simpa using hasDerivAt_const l (0:ℝ)
  | cons u k ih =>
    simp only [List.map_cons, List.sum_cons]
    exact ((value_deriv (h u (by simp)) hl).const_mul u.n).add (ih fun v hv => h v (by simp [hv]))

lemma total_concave (h : ∀ u ∈ units, u.Legal .log) (hf : ∃ u ∈ units, Failed u) : StrictConcaveOn ℝ (Ioi 0) (total g units) := by
  refine StrictAntiOn.strictConcaveOn_of_deriv (convex_Ioi 0) (fun l hl => (total_deriv h hl).continuousAt.continuousWithinAt) ?_
  rw [interior_Ioi]
  intro l hl l' hl' hlt
  rw [(total_deriv h hl).deriv, (total_deriv h hl').deriv]
  obtain ⟨u, m, hu⟩ := hf
  exact List.sum_lt_sum _ _ (fun v hv => mul_le_mul_of_nonneg_left ((slope_falls (h v hv)).1 hl hl' hlt.le) (h v hv).1.le) ⟨u, m, mul_lt_mul_of_pos_left ((slope_falls (h u m)).2 hu hl hl' hlt) (h u m).1⟩

/-- No row grows faster than the log of the rate; one that lasted falls. -/
lemma value_above {u : Units} (h : u.Legal .log) : ∃ C, 0 ≤ C ∧ (∀ l, 0 < l → value g u l ≤ C + max 0 (log l)) ∧ (Lasted u → ∃ c, 0 < c ∧ ∀ l, 0 < l → value g u l ≤ C + max 0 (log l) - c * l) := by
  have neg : ∀ {w l : ℝ}, 0 < w → 0 < l → log (1 - exp (-(l * w))) ≤ 0 := fun {w l} hw hl => log_nonpos (sub_nonneg.2 (exp_le_one_iff.2 (neg_nonpos.2 (mul_pos hl hw).le))) (by linarith [exp_pos (-(l * w))])
  have m0 : ∀ l : ℝ, 0 ≤ max 0 (log l) := fun l => le_max_left _ _
  have key := fun l (hl : 0 < l) => value_eq (g := g) h hl
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, h⟩ := h
  cases seen with
  | failedAt x =>
    have hy := g.y_pos h
    refine ⟨|log (g.dy x)|, abs_nonneg _, fun l hl => ?_, fun _ => ⟨g.y x, hy, fun l hl => ?_⟩⟩ <;> rw [key l hl] <;> simp only [formula]
    · have := le_max_right 0 (log l); have := le_abs_self (log (g.dy x)); have := mul_pos hl hy; linarith
    · have := le_max_right 0 (log l); have := le_abs_self (log (g.dy x)); linarith
  | running x =>
    have hy := g.y_nonneg h
    refine ⟨0, le_rfl, fun l hl => ?_, fun hx => ⟨g.y x, g.y_pos hx, fun l hl => ?_⟩⟩ <;> rw [key l hl] <;> simp only [formula]
    · have := mul_nonneg hl.le hy; have := m0 l; linarith
    · have := m0 l; linarith
  | failedBy x =>
    refine ⟨0, le_rfl, fun l hl => ?_, fun hx => hx.elim⟩
    rw [key l hl]; have := neg (g.y_pos h) hl; have := m0 l; simp only [formula]; linarith
  | failedBetween x z =>
    have w := gap_pos (g := g) h
    have hy := g.y_nonneg h.1
    refine ⟨0, le_rfl, fun l hl => ?_, fun hx => ⟨g.y x, g.y_pos hx, fun l hl => ?_⟩⟩ <;> rw [key l hl] <;> have := neg w hl <;> have := m0 l <;> simp only [formula]
    · have := mul_nonneg hl.le hy; linarith
    · linarith

lemma total_above (h : ∀ u ∈ units, u.Legal .log) : ∃ C N, 0 ≤ C ∧ 0 ≤ N ∧ (∀ l, 0 < l → total g units l ≤ C + N * max 0 (log l)) ∧ ((∃ u ∈ units, Lasted u) → ∃ c, 0 < c ∧ ∀ l, 0 < l → total g units l ≤ C + N * max 0 (log l) - c * l) := by
  unfold total
  induction units with
  | nil => exact ⟨0, 0, le_rfl, le_rfl, fun l _ => by simp, fun ⟨u, m, _⟩ => by simp at m⟩
  | cons u k ih =>
    obtain ⟨C, N, hC, hN, h1, h2⟩ := ih fun v hv => h v (by simp [hv])
    obtain ⟨C', hC', h1', h2'⟩ := value_above (g := g) (h u (by simp))
    have hn := (h u (by simp)).1
    refine ⟨u.n * C' + C, u.n + N, by positivity, by positivity, fun l hl => ?_, fun ⟨v, m, hv⟩ => ?_⟩
    · simp only [List.map_cons, List.sum_cons]
      have := mul_le_mul_of_nonneg_left (h1' l hl) hn.le
      linarith [h1 l hl]
    · simp only [List.map_cons, List.sum_cons]
      rcases List.mem_cons.1 m with rfl | m
      · obtain ⟨c, hc, h3⟩ := h2' hv
        refine ⟨v.n * c, by positivity, fun l hl => ?_⟩
        have := mul_le_mul_of_nonneg_left (h3 l hl) hn.le
        linarith [h1 l hl]
      · obtain ⟨c, hc, h3⟩ := h2 ⟨v, m, hv⟩
        refine ⟨c, hc, fun l hl => ?_⟩
        have := mul_le_mul_of_nonneg_left (h1' l hl) hn.le
        linarith [h3 l hl]

/-- As the rate goes to 0, a unit known to have failed is ever less likely. -/
lemma value_zero {u : Units} (h : u.Legal .log) (hf : Failed u) : Tendsto (value g u) (𝓝[>] 0) atBot := by
  have key : value g u =ᶠ[𝓝[>] 0] formula g u := by filter_upwards [self_mem_nhdsWithin] with l hl using value_eq h hl
  refine Tendsto.congr' key.symm ?_
  have id' : Tendsto (fun l : ℝ => l) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
  have small : ∀ {w : ℝ}, 0 < w → Tendsto (fun l => log (1 - exp (-(l * w)))) (𝓝[>] 0) atBot := fun {w} hw => by
    refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
    · have : Continuous fun l : ℝ => 1 - exp (-(l * w)) := by fun_prop
      simpa using (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    · filter_upwards [self_mem_nhdsWithin] with l hl
      exact sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos hl hw)))
  obtain ⟨seen, n⟩ := u
  obtain ⟨-, h⟩ := h
  cases seen with
  | failedAt x =>
    have : Tendsto (fun l => log (g.dy x) - l * g.y x) (𝓝[>] 0) (𝓝 (log (g.dy x) - 0 * g.y x)) := (id'.mul_const _).const_sub _
    exact (tendsto_log_nhdsGT_zero.atBot_add this).congr fun l => by simp only [formula]; ring
  | running x => exact hf.elim
  | failedBy x => exact small (g.y_pos h)
  | failedBetween x z =>
    have : Tendsto (fun l => -(l * g.y x)) (𝓝[>] 0) (𝓝 (-(0 * g.y x))) := (id'.mul_const _).neg
    exact this.add_atBot (small (gap_pos h))

lemma total_zero (h : ∀ u ∈ units, u.Legal .log) (hf : ∃ u ∈ units, Failed u) : Tendsto (total g units) (𝓝[>] 0) atBot := by
  have small : ∀ᶠ l in 𝓝[>] (0:ℝ), l ∈ Ioo (0:ℝ) 1 := Ioo_mem_nhdsGT one_pos
  unfold total
  induction units with
  | nil => simp at hf
  | cons u k ih =>
    simp only [List.map_cons, List.sum_cons]
    have hk : ∀ v ∈ k, v.Legal .log := fun v hv => h v (by simp [hv])
    have hu := h u (by simp)
    obtain ⟨v, m, hv⟩ := hf
    rcases List.mem_cons.1 m with rfl | m
    · obtain ⟨C, N, -, -, h1, -⟩ := total_above (g := g) hk
      refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_right _ C ((value_zero (g := g) hu hv).const_mul_atBot hu.1))
      filter_upwards [small] with l hl
      have := h1 l hl.1
      rw [max_eq_left (log_nonpos hl.1.le hl.2.le), mul_zero, add_zero] at this
      exact (add_le_add_iff_left _).2 this
    · obtain ⟨C, -, h1, -⟩ := value_above (g := g) hu
      refine tendsto_atBot_mono' _ ?_ (tendsto_atBot_add_const_left _ (u.n * C) (ih hk ⟨v, m, hv⟩))
      filter_upwards [small] with l hl
      have := h1 l hl.1
      rw [max_eq_left (log_nonpos hl.1.le hl.2.le), add_zero] at this
      exact (add_le_add_iff_right _).2 (mul_le_mul_of_nonneg_left this hu.1.le)

lemma total_far (h : ∀ u ∈ units, u.Legal .log) (hl : ∃ u ∈ units, Lasted u) : Tendsto (total g units) atTop atBot := by
  obtain ⟨C, N, -, hN, -, h2⟩ := total_above (g := g) h
  obtain ⟨c, hc, h3⟩ := h2 hl
  have h4 : Tendsto (fun l : ℝ => C + l * (N * (log l / l) - c)) atTop atBot := by
    have a : Tendsto (fun l : ℝ => log l / l) atTop (𝓝 0) := by simpa using isLittleO_log_id_atTop.tendsto_div_nhds_zero
    have b := (a.const_mul N).sub_const c
    rw [mul_zero, zero_sub] at b
    exact tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_neg (neg_neg_of_pos hc) b)
  refine tendsto_atBot_mono' _ ?_ h4
  filter_upwards [eventually_ge_atTop 1] with l hl
  have h0 : 0 < l := by linarith
  have := h3 l h0
  rw [max_eq_right (log_nonneg hl)] at this
  refine this.trans (le_of_eq ?_)
  field_simp; ring

/-- Without a unit known to have failed, or without one that lasted, every row that says something goes one way. -/
lemma one_way (h : ∀ u ∈ units, u.Legal .log) (hs : ∃ u ∈ units, ¬u.Empty .log) (hn : ¬((∃ u ∈ units, Failed u) ∧ ∃ u ∈ units, Lasted u)) : ∀ l, 0 < l → ∃ l', 0 < l' ∧ total g units l < total g units l' := by
  intro l hl
  obtain ⟨w, mw, hw⟩ := hs
  by_cases hf : ∃ u ∈ units, Failed u
  · -- none lasted: all rise
    have hL : ∀ u ∈ units, ¬Lasted u := fun u m hu => hn ⟨hf, u, m, hu⟩
    have each : ∀ u ∈ units, value g u l ≤ value g u (l + 1) ∧ (¬u.Empty .log → value g u l < value g u (l + 1)) := fun u m => by
      have hu := h u m
      have e1 := value_eq (g := g) hu hl
      have e2 := value_eq (g := g) hu (show 0 < l + 1 by linarith)
      have hL := hL u m
      have up : ∀ {c : ℝ}, 0 < c → log (1 - exp (-(l * c))) < log (1 - exp (-((l + 1) * c))) := fun {c} hc =>
        log_lt_log (sub_pos.2 (exp_lt_one_iff.2 (neg_neg_of_pos (mul_pos hl hc)))) (sub_lt_sub_left (exp_lt_exp.2 (by linarith)) 1)
      rw [e1, e2]
      unfold formula
      obtain ⟨seen, n⟩ := u
      obtain ⟨-, hu⟩ := hu
      cases seen with
      | failedAt x => exact absurd hu hL
      | running x =>
        have hx : x = 0 := le_antisymm (not_lt.1 hL) hu
        subst hx
        exact ⟨by simp [g.zero], fun he => absurd ⟨rfl, rfl⟩ he⟩
      | failedBy x => exact ⟨(up (g.y_pos hu)).le, fun _ => up (g.y_pos hu)⟩
      | failedBetween x z =>
        have hx : x = 0 := le_antisymm (not_lt.1 hL) hu.1
        subst hx
        have p := up (gap_pos (g := g) hu)
        simp only [g.zero, mul_zero, neg_zero, zero_add] at p ⊢
        exact ⟨p.le, fun _ => p⟩
    refine ⟨l + 1, by linarith, List.sum_lt_sum _ _ (fun u m => mul_le_mul_of_nonneg_left (each u m).1 (h u m).1.le) ⟨w, mw, mul_lt_mul_of_pos_left ((each w mw).2 hw) (h w mw).1⟩⟩
  · -- none failed: all fall
    push Not at hf
    have each : ∀ u ∈ units, value g u l ≤ value g u (l / 2) ∧ (¬u.Empty .log → value g u l < value g u (l / 2)) := fun u m => by
      have hu := h u m
      have e1 := value_eq (g := g) hu hl
      have e2 := value_eq (g := g) hu (show 0 < l / 2 by linarith)
      have hf := hf u m
      rw [e1, e2]
      unfold formula
      obtain ⟨seen, n⟩ := u
      obtain ⟨-, hu⟩ := hu
      cases seen with
      | running x =>
        have hy := g.y_nonneg hu
        refine ⟨by simp only; nlinarith, fun he => ?_⟩
        have hx : 0 < x := lt_of_le_of_ne hu fun e => he ⟨rfl, by rw [← e]⟩
        have := mul_pos hl (g.y_pos hx)
        simp only; linarith
      | _ => exact absurd trivial hf
    refine ⟨l / 2, by linarith, List.sum_lt_sum _ _ (fun u m => mul_le_mul_of_nonneg_left (each u m).1 (h u m).1.le) ⟨w, mw, mul_lt_mul_of_pos_left ((each w mw).2 hw) (h w mw).1⟩⟩

/-- There is no best rate if no unit is known to have failed, or none to have lasted past an age above 0, and some row says something. -/
theorem rate_none (h : ∀ u ∈ units, u.Legal .log) (hs : ∃ u ∈ units, ¬u.Empty .log) (hn : ¬((∃ u ∈ units, Failed u) ∧ ∃ u ∈ units, Lasted u)) : ¬∃ l, Highest (total g units) (Ioi 0) l := by
  rintro ⟨l, hl, hm⟩
  obtain ⟨l', h1, h2⟩ := one_way h hs hn l hl
  exact absurd (hm l' h1) (not_le.2 h2)

/-- With both there is exactly one, the only place with a slope of 0 and the only top. -/
theorem rate_only_peak (h : ∀ u ∈ units, u.Legal .log) (hf : ∃ u ∈ units, Failed u) (hl : ∃ u ∈ units, Lasted u) :
    ∃ l₀, 0 < l₀ ∧ (∀ l, 0 < l → l ≠ l₀ → total g units l < total g units l₀) ∧ (∀ l, 0 < l → (deriv (total g units) l = 0 ↔ l = l₀)) ∧ ∀ l, IsTopOf (total g units) (Ioi 0) l → l = l₀ := by
  have hc := total_concave (g := g) h hf
  obtain ⟨l₀, h0⟩ := GeneralBest.exists_highest_pos (fun l hl => (total_deriv (g := g) h hl).continuousAt.continuousWithinAt) (total_zero h hf) (total_far h hl)
  refine ⟨l₀, h0.1, fun l hl hne => GeneralBest.highest_lt hc h0 hl hne, fun l hl => ?_, fun l ht => GeneralBest.highest_unique hc (GeneralBest.highest_of_top hc.concaveOn ht) h0⟩
  rw [(total_deriv h hl).deriv, ← GeneralBest.highest_iff_slope isOpen_Ioi hc (fun l hl => total_deriv h hl) hl]
  exact ⟨fun h1 => GeneralBest.highest_unique hc h1 h0, fun h1 => h1 ▸ h0⟩

/-- **Theorem 8** of other_measures.rst, its last case: if every row is a unit still running at age 0, all rates are as good as each other. -/
theorem rate_all_the_same (h : ∀ u ∈ units, u.Legal .log) (he : ∀ u ∈ units, u.Empty .log) {l l' : ℝ} (hl : 0 < l) (hl' : 0 < l') : total g units l = total g units l' := by
  have z : ∀ l, 0 < l → total g units l = 0 := fun l hl => by
    unfold total
    rw [List.map_congr_left (g := fun _ => (0:ℝ)) fun u m => ?_]
    · simp
    · rw [value_eq (h u m) hl, formula, (he u m).2]; simp [g.zero]
  rw [z l hl, z l' hl']

/-- **Theorem 8** of other_measures.rst, for any rows. For the Exponential and the Rayleigh there is exactly one best answer exactly if some unit is known to have failed, exactly or by some age, and some unit to have lasted past an age above 0. -/
theorem rate_one_best_iff (h : ∀ u ∈ units, u.Legal .log) : (∃! l, Highest (total g units) (Ioi 0) l) ↔ (∃ u ∈ units, Failed u) ∧ ∃ u ∈ units, Lasted u := by
  constructor
  · rintro ⟨l, hl, hu⟩
    by_contra hn
    by_cases hs : ∃ u ∈ units, ¬u.Empty .log
    · exact rate_none h hs hn ⟨l, hl⟩
    · -- nothing is said: all rates are as good
      push Not at hs
      have z : ∀ l, 0 < l → total g units l = 0 := fun l hl => by
        unfold total
        rw [List.map_congr_left (g := fun _ => (0:ℝ)) fun u m => ?_]
        · simp
        · rw [value_eq (h u m) hl, formula, (hs u m).2]; simp [g.zero]
      have h0 : 0 < l := hl.1
      have := hu (l + 1) ⟨show 0 < l + 1 by linarith, fun l' hl' => by rw [z l' hl', z (l + 1) (by linarith)]⟩
      linarith
  · rintro ⟨hf, hl⟩
    obtain ⟨l₀, h0, h1, -⟩ := rate_only_peak (g := g) h hf hl
    refine ⟨l₀, ⟨h0, fun l hl => ?_⟩, fun l hl => ?_⟩
    · rcases eq_or_ne l l₀ with rfl | hne
      · exact le_rfl
      · exact (h1 l hl hne).le
    · by_contra hne
      exact absurd (hl.2 l₀ h0) (not_le.2 (h1 l hl.1 hne))

/-- **Theorem 8** of other_measures.rst, by spacings. With an exact failure at an age above 0 the product of spacings of an Exponential, or of a Rayleigh, has exactly one best answer, and no other top. -/
theorem spacings_rate {d : Data} (hf : Fits d .log) : ∃ l₀, 0 < l₀ ∧ (∀ l, 0 < l → l ≠ l₀ → d.measure (g.F l) (g.f l) < d.measure (g.F l₀) (g.f l₀)) ∧ ∀ l, IsTopOf (fun l => d.measure (g.F l) (g.f l)) (Ioi 0) l → l = l₀ := by
  have e : (fun l => d.measure (g.F l) (g.f l)) = total g (madeUp d) := funext fun l => spacings_are_rows d _ _
  obtain ⟨l₀, h0, h1, -, h2⟩ := rate_only_peak (g := g) (legal hf) ⟨_, (mem_madeUp d).2 (Or.inl rfl), trivial⟩ ⟨_, (mem_madeUp d).2 (Or.inr (Or.inl rfl)), (hf rfl).1 _⟩
  rw [← e] at h1 h2
  exact ⟨l₀, h0, h1, h2⟩

end Surpyval.OtherMeasuresRate

#print axioms Surpyval.OtherMeasuresRate.rate_none
#print axioms Surpyval.OtherMeasuresRate.rate_only_peak
#print axioms Surpyval.OtherMeasuresRate.rate_one_best_iff
#print axioms Surpyval.OtherMeasuresRate.spacings_rate
