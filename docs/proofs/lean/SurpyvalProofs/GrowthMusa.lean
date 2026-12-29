import SurpyvalProofs.GrowthCeilingEnds

/-!
# `MusaOkumoto`: the limits, when there is a best curve, and the ceiling

Theorems 5 and 6 of `docs/proofs/growth.rst` for `MusaOkumoto`, whose rate is a multiple of `1 / (1 + s t)` (`musa`), and of `1 / (σ + t)` with `σ = 1 / s` (`steep`; `musa_steep`). `profile` is `P` of the page. No failure is at the time 0.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthMusa

open GrowthRates GrowthEnds GrowthLimits GrowthNear GrowthCeiling

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-- The rate with `σ = 1 / s`. -/
noncomputable def steep (c t : ℝ) : ℝ := 1 / (c + t)

/-- What is asked of the shape: the rate is finite and above 0 at every time that is needed. -/
def Fine (D : History ι κ σ) (c : ℝ) : Prop := 0 < c ∨ (c = 0 ∧ ∀ j, D.a j ≠ 0)

lemma ii_musa {s l r : ℝ} (hs : 0 ≤ s) (h : 0 ≤ l) (h' : l ≤ r) : IntervalIntegrable (musa s) volume l r := by
  refine ContinuousOn.intervalIntegrable fun t ht => ContinuousAt.continuousWithinAt ?_
  rw [uIcc_of_le h'] at ht
  have : 0 < 1 + s * t := by have := mul_nonneg hs (h.trans ht.1); linarith
  have c : ContinuousAt (fun t : ℝ => 1 + s * t) t := by fun_prop
  exact continuousAt_const.div c this.ne'

lemma ii_steep {c l r : ℝ} (_ : 0 ≤ c) (h : 0 < c + l) (h' : l ≤ r) : IntervalIntegrable (steep c) volume l r := by
  refine ContinuousOn.intervalIntegrable fun t ht => ContinuousAt.continuousWithinAt ?_
  rw [uIcc_of_le h'] at ht
  have : 0 < c + t := by linarith [ht.1]
  have k : ContinuousAt (fun t : ℝ => c + t) t := by fun_prop
  exact continuousAt_const.div k this.ne'

/-- The integral of the steep rate. -/
lemma int_steep {c l r : ℝ} (hc : 0 ≤ c) (h : 0 < c + l) (h' : l ≤ r) : ∫ t in l..r, steep c t = log ((c + r) / (c + l)) := by
  have d : ∀ t ∈ uIcc l r, HasDerivAt (fun t => log (c + t)) (steep c t) t := fun t ht => by
    rw [uIcc_of_le h'] at ht
    have : 0 < c + t := by linarith [ht.1]
    exact ((hasDerivAt_id t).const_add c).log this.ne'
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (ii_steep hc h h'), ← log_div (by linarith) h.ne']

/-- The integral of the rate. -/
lemma int_musa {s l r : ℝ} (hs : 0 < s) (hl : 0 ≤ l) (hr : l ≤ r) : ∫ t in l..r, musa s t = log ((1 + s * r) / (1 + s * l)) / s := by
  have : musa s = fun t => 1 / s * steep (1 / s) t := by
    funext t; unfold musa steep
    by_cases h0 : 1 + s * t = 0
    · have : 1 / s + t = 0 := by field_simp; linarith
      rw [h0, this]; simp
    · have : 1 / s + t ≠ 0 := fun e => h0 (by field_simp at e; linarith)
      field_simp
  rw [this, intervalIntegral.integral_const_mul, int_steep (by positivity) (by positivity) hr]
  have : (1 / s + r) / (1 / s + l) = (1 + s * r) / (1 + s * l) := by field_simp
  rw [this]; ring

lemma musa_finite (h : D.Legal) {s : ℝ} (hs : 0 ≤ s) : D.Finite (musa s) := by
  have x0 : ∀ i, 0 ≤ D.x i := fun i => by obtain ⟨j, h1, -⟩ := h.x_in i; exact (h.a_nonneg j).trans h1
  have pos : ∀ {l r : ℝ}, 0 ≤ l → l < r → 0 < ∫ t in l..r, musa s t := fun hl hr => intervalIntegral.intervalIntegral_pos_of_pos_on (ii_musa hs hl hr.le) (fun t ht => one_div_pos.2 (by have := mul_nonneg hs (hl.trans ht.1.le); linarith)) hr
  refine ⟨fun i => one_div_pos.2 (by have := mul_nonneg hs (x0 i); linarith), fun k => pos (h.l_nonneg k) (h.l_lt k), ?_⟩
  obtain ⟨j⟩ := h.someW
  exact Finset.sum_pos (fun j _ => pos (h.a_nonneg j) (h.a_lt j)) ⟨j, Finset.mem_univ j⟩

lemma fine_pos (h : D.Legal) {c : ℝ} (hc : Fine D c) : 0 ≤ c ∧ (∀ i, 0 < D.x i → 0 < c + D.x i) ∧ (∀ k, 0 < c + D.l k) ∧ ∀ j, 0 < c + D.a j := by
  have c0 : 0 ≤ c := hc.elim le_of_lt fun h => h.1.ge
  have a : ∀ j, 0 < c + D.a j := fun j => by
    rcases hc with hc | ⟨rfl, hc⟩
    · linarith [h.a_nonneg j]
    · rw [zero_add]; exact lt_of_le_of_ne (h.a_nonneg j) (Ne.symm (hc j))
  exact ⟨c0, fun i hi => by linarith, fun k => by obtain ⟨j, h1, -⟩ := h.k_in k; linarith [a j], a⟩

lemma steep_finite (h : D.Legal) (hx : ∀ i, 0 < D.x i) {c : ℝ} (hc : Fine D c) : D.Finite (steep c) := by
  obtain ⟨c0, x0, l0, a0⟩ := fine_pos h hc
  have pos : ∀ {l r : ℝ}, 0 < c + l → l < r → 0 < ∫ t in l..r, steep c t := fun {l r} hl hr => intervalIntegral.intervalIntegral_pos_of_pos_on (ii_steep c0 hl hr.le) (fun t ht => one_div_pos.2 (by linarith [ht.1])) hr
  refine ⟨fun i => one_div_pos.2 (x0 i (hx i)), fun k => pos (l0 k) (h.l_lt k), ?_⟩
  obtain ⟨j⟩ := h.someW
  exact Finset.sum_pos (fun j _ => pos (a0 j) (h.a_lt j)) ⟨j, Finset.mem_univ j⟩

/-- The two are the same curve. -/
lemma musa_steep (h : D.Legal) (hx : ∀ i, 0 < D.x i) {s : ℝ} (hs : 0 < s) : profile D (musa s) = profile D (steep (1 / s)) := by
  rw [← growth_profile_scale (steep_finite h hx (Or.inl (by positivity : 0 < 1 / s))) (show 0 < 1 / s by positivity)]
  congr 1; funext t
  unfold musa steep
  by_cases h0 : 1 + s * t = 0
  · have : 1 / s + t = 0 := by field_simp; linarith
    rw [h0, this]; simp
  · have : 1 / s + t ≠ 0 := fun e => h0 (by field_simp at e; linarith)
    field_simp

/-! ## The best curve -/

/-- No curve of the model is higher. -/
def BestMusa (D : History ι κ σ) (A s : ℝ) : Prop := 0 < A ∧ 0 < s ∧ ∀ A' s', 0 < A' → 0 < s' → growthLik D (musa s') A' ≤ growthLik D (musa s) A

lemma best_musa_iff (h : D.Legal) {A s : ℝ} : BestMusa D A s ↔ 0 < s ∧ A = D.N / D.G (musa s) ∧ ∀ s', 0 < s' → profile D (musa s') ≤ profile D (musa s) := by
  have hN := h.N_pos
  have sc := fun {s : ℝ} (hs : 0 < s) => growth_best_scale h (musa_finite h hs.le)
  have G0 := fun {s : ℝ} (hs : 0 < s) => (musa_finite h hs.le).over_all
  constructor
  · rintro ⟨hA, hs, hb⟩
    have eA : A = D.N / D.G (musa s) := by
      by_contra hne
      exact absurd (hb _ _ (div_pos hN (G0 hs)) hs) (not_le.2 ((sc hs).2 A hA hne))
    refine ⟨hs, eA, fun s' hs' => ?_⟩
    have := hb _ _ (div_pos hN (G0 hs')) hs'
    rw [eA, (sc hs).1, (sc hs').1] at this; linarith
  · rintro ⟨hs, rfl, hb⟩
    refine ⟨div_pos hN (G0 hs), hs, fun A' s' hA' hs' => ?_⟩
    have a : growthLik D (musa s') A' ≤ growthLik D (musa s') (D.N / D.G (musa s')) := by
      by_cases e : A' = D.N / D.G (musa s')
      · rw [e]
      · exact ((sc hs').2 A' hA' e).le
    refine a.trans ?_
    rw [(sc hs).1, (sc hs').1]; linarith [hb s' hs']

/-! ## The limits -/

/-- An integral that a number close to 1 bounds from below. -/
lemma squeeze_int {l r c : ℝ} {f g : ℝ → ℝ} (h : l ≤ r) (hf : IntervalIntegrable f volume l r) (hg : IntervalIntegrable g volume l r) (h1 : ∀ t ∈ Icc l r, c * g t ≤ f t ∧ f t ≤ g t) : c * ∫ t in l..r, g t ≤ ∫ t in l..r, f t ∧ ∫ t in l..r, f t ≤ ∫ t in l..r, g t := by
  constructor
  · rw [← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_mono_on h (hg.const_mul c) hf fun t ht => (h1 t ht).1
  · exact intervalIntegral.integral_mono_on h hf hg fun t ht => (h1 t ht).2

/-- `P` goes with its parts. -/
lemma profile_lim {f : ℝ → ℝ → ℝ} {g : ℝ → ℝ} {F : Filter ℝ} (hg : D.Finite g) (hx : ∀ i, Tendsto (fun s => f s (D.x i)) F (𝓝 (g (D.x i)))) (hk : ∀ k, Tendsto (fun s => ∫ t in (D.l k)..(D.r k), f s t) F (𝓝 (∫ t in (D.l k)..(D.r k), g t)))
    (hj : ∀ j, Tendsto (fun s => ∫ t in (D.a j)..(D.e j), f s t) F (𝓝 (∫ t in (D.a j)..(D.e j), g t))) : Tendsto (fun s => profile D (f s)) F (𝓝 (profile D g)) :=
  ((tendsto_finsetSum Finset.univ fun i _ => ((hx i).log (hg.at_x i).ne').const_mul (D.w i)).add (tendsto_finsetSum Finset.univ fun k _ => ((hk k).log (hg.over_k k).ne').const_mul (D.n k))).sub
    (((tendsto_finsetSum Finset.univ fun j _ => hj j).log hg.over_all.ne').const_mul D.N)

/-- **Theorem 5** of growth.rst for `MusaOkumoto`: as the shape goes to 0 `P` goes to its value at a constant rate. -/
theorem musa_near (h : D.Legal) : Tendsto (fun s => profile D (musa s)) (𝓝[>] 0) (𝓝 (profile D fun _ => 1)) := by
  have e0 : musa 0 = fun _ => 1 := by funext t; simp [musa]
  have ts : Tendsto (fun s : ℝ => s) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have cell : ∀ {l r : ℝ}, 0 ≤ l → l < r → Tendsto (fun s => ∫ t in l..r, musa s t) (𝓝[>] 0) (𝓝 (∫ t in l..r, (1:ℝ))) := fun {l r} hl hr => by
    have low : Tendsto (fun s => 1 / (1 + s * r) * ∫ t in l..r, (1:ℝ)) (𝓝[>] 0) (𝓝 (∫ t in l..r, (1:ℝ))) := by
      have := ((((ts.mul_const r).const_add 1).inv₀ (by simp)).mul_const (∫ t in l..r, (1:ℝ)))
      simpa using this
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low tendsto_const_nhds ?_ ?_ <;>
    · filter_upwards [self_mem_nhdsWithin] with s hs
      have hs : 0 < s := hs
      have := squeeze_int (c := 1 / (1 + s * r)) hr.le (ii_musa hs.le hl hr.le) (intervalIntegrable_const (c := (1:ℝ))) fun t ht => by
        have t0 : 0 ≤ t := hl.trans ht.1
        have a1 : s * t ≤ s * r := mul_le_mul_of_nonneg_left ht.2 hs.le
        have a2 := mul_nonneg hs.le t0
        unfold musa
        exact ⟨by rw [mul_one]; exact one_div_le_one_div_of_le (by linarith) (by linarith), by rw [div_le_one (by linarith)]; linarith⟩
      first | exact this.1 | exact this.2
  refine profile_lim (by rw [← e0]; exact musa_finite h le_rfl) (fun i => ?_) (fun k => cell (h.l_nonneg k) (h.l_lt k)) fun j => cell (h.a_nonneg j) (h.a_lt j)
  have := ((ts.mul_const (D.x i)).const_add 1).inv₀ (by simp)
  simpa [musa] using this

/-- **Theorem 5** of growth.rst for `MusaOkumoto`: with every system watched from after 0, as the shape goes to infinity `P` goes to its value at the rate `1 / t`. -/
theorem musa_far_late (h : D.Legal) (ha : ∀ j, D.a j ≠ 0) : Tendsto (fun s => profile D (musa s)) atTop (𝓝 (profile D fun t => 1 / t)) := by
  have hx : ∀ i, 0 < D.x i := fun i => by obtain ⟨j, h1, -⟩ := h.x_in i; exact (lt_of_le_of_ne (h.a_nonneg j) (Ne.symm (ha j))).trans_le h1
  have hl : ∀ k, 0 < D.l k := fun k => by obtain ⟨j, h1, -⟩ := h.k_in k; exact (lt_of_le_of_ne (h.a_nonneg j) (Ne.symm (ha j))).trans_le h1
  have e0 : steep 0 = fun t => 1 / t := by funext t; simp [steep]
  have ts : Tendsto (fun s : ℝ => 1 / s) atTop (𝓝 0) := by simpa using tendsto_inv_atTop_zero (𝕜 := ℝ)
  have cell : ∀ {l r : ℝ}, 0 < l → l < r → Tendsto (fun s : ℝ => ∫ t in l..r, steep (1 / s) t) atTop (𝓝 (∫ t in l..r, 1 / t)) := fun {l r} hl hr => by
    have i0 : IntervalIntegrable (fun t : ℝ => 1 / t) volume l r := by rw [← e0]; exact ii_steep le_rfl (by linarith) hr.le
    have low : Tendsto (fun s : ℝ => l / (1 / s + l) * ∫ t in l..r, 1 / t) atTop (𝓝 (∫ t in l..r, 1 / t)) := by
      have := ((tendsto_const_nhds (x := l)).div (ts.add_const l) (by simp [hl.ne'])).mul_const (∫ t in l..r, 1 / t)
      rwa [zero_add, div_self hl.ne', one_mul] at this
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' low tendsto_const_nhds ?_ ?_ <;>
    · filter_upwards [eventually_gt_atTop 0] with s hs
      have c0 : 0 < 1 / s := by positivity
      have := squeeze_int (c := l / (1 / s + l)) hr.le (ii_steep c0.le (by linarith) hr.le) i0 fun t ht => by
        have t0 : 0 < t := hl.trans_le ht.1
        unfold steep
        constructor
        · rw [← mul_one_div, mul_assoc, one_div_mul_one_div, ← div_eq_mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
          nlinarith [mul_le_mul_of_nonneg_left ht.1 c0.le]
        · exact one_div_le_one_div_of_le t0 (by linarith)
      first | exact this.1 | exact this.2
  have t := profile_lim (f := fun s => steep (1 / s)) (g := fun t => 1 / t) (F := atTop) (by rw [← e0]; exact steep_finite h hx (Or.inr ⟨rfl, ha⟩)) (fun i => by
    have := (ts.add_const (D.x i)).inv₀ (by simp [(hx i).ne'])
    simpa [steep] using this) (fun k => cell (hl k) (h.l_lt k)) fun j => cell (lt_of_le_of_ne (h.a_nonneg j) (Ne.symm (ha j))) (h.a_lt j)
  refine t.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with s hs using (musa_steep h hx hs).symm

/-- What the parts of `P` come to with a system watched from the time 0, the log of `log(1 / σ)` taken out. -/
lemma musa_from0 (h : D.Legal) (hx : ∀ i, 0 < D.x i) (ha : ∃ j, D.a j = 0) : ∃ C, Tendsto (fun s : ℝ => profile D (musa s) + (D.N - ∑ k, if D.l k = 0 then D.n k else 0) * log (log s)) atTop (𝓝 C) ∧
    (IsEmpty ι → (∀ k, D.l k = 0) → C = -(D.N * log (from0J D))) := by
  classical
  have J0 : 0 < from0J D := by obtain ⟨j, hj⟩ := ha; exact Finset.card_pos.2 ⟨j, by simp [hj]⟩
  have J1 : (0:ℝ) < from0J D := by exact_mod_cast J0
  have ts : Tendsto (fun s : ℝ => 1 / s) atTop (𝓝 0) := by simpa using tendsto_inv_atTop_zero (𝕜 := ℝ)
  -- an integral from 0, over `log s`
  have c0 : ∀ {r : ℝ}, 0 < r → Tendsto (fun s : ℝ => (∫ t in (0:ℝ)..r, steep (1 / s) t) / log s) atTop (𝓝 1) := fun {r} hr => by
    have a := ((ts.add_const r).log (by simp [hr.ne'])).div_atTop tendsto_log_atTop
    have a := a.add_const 1
    rw [zero_add] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 1] with s hs
    have s0 : 0 < s := by linarith
    have ls := log_pos hs
    rw [int_steep (by positivity) (by positivity) hr.le, add_zero, log_div (by positivity) (by positivity), one_div, log_inv]
    field_simp
    ring
  have c1 : ∀ {l r : ℝ}, 0 < l → l < r → Tendsto (fun s : ℝ => ∫ t in l..r, steep (1 / s) t) atTop (𝓝 (log (r / l))) := fun {l r} hl hr => by
    have a := ((ts.add_const r).div (ts.add_const l) (by simp [hl.ne'])).log (by simp [hl.ne', (hl.trans hr).ne'])
    rw [zero_add, zero_add] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with s hs
    have c0 : 0 < 1 / s := by positivity
    exact (int_steep c0.le (by linarith) hr.le).symm
  -- the parts
  have pk : ∀ k, ∃ C, Tendsto (fun s : ℝ => D.n k * log (∫ t in (D.l k)..(D.r k), steep (1 / s) t) - (if D.l k = 0 then D.n k else 0) * log (log s)) atTop (𝓝 C) ∧ (D.l k = 0 → C = 0) := fun k => by
    by_cases hk : D.l k = 0
    · have r0 : 0 < D.r k := by have := h.l_lt k; rwa [hk] at this
      refine ⟨0, ?_, fun _ => rfl⟩
      have a := ((c0 r0).log one_ne_zero).const_mul (D.n k)
      rw [log_one, mul_zero] at a
      refine a.congr' ?_
      filter_upwards [eventually_gt_atTop 1] with s hs
      have c0' : 0 < 1 / s := by positivity
      have p : 0 < ∫ t in (0:ℝ)..(D.r k), steep (1 / s) t := by
        rw [int_steep c0'.le (by linarith) r0.le]; refine log_pos ?_; rw [add_zero, lt_div_iff₀ c0']; linarith
      rw [ite_eq_left hk, hk, log_div p.ne' (log_pos hs).ne']; ring
    · have l0 : 0 < D.l k := lt_of_le_of_ne (h.l_nonneg k) (Ne.symm hk)
      refine ⟨D.n k * log (log (D.r k / D.l k)), ?_, fun e => absurd e hk⟩
      have a := ((c1 l0 (h.l_lt k)).log (log_pos (by rw [lt_div_iff₀ l0]; linarith [h.l_lt k])).ne').const_mul (D.n k)
      simpa [ite_eq_right hk] using a
  choose C hC C0 using pk
  have pW : Tendsto (fun s : ℝ => log (D.G (steep (1 / s))) - log (log s)) atTop (𝓝 (log (from0J D))) := by
    have each : ∀ j, Tendsto (fun s : ℝ => (∫ t in (D.a j)..(D.e j), steep (1 / s) t) / log s) atTop (𝓝 (if D.a j = 0 then 1 else 0)) := fun j => by
      split_ifs with hj
      · rw [hj]; exact c0 (by have := h.a_lt j; rwa [hj] at this)
      · exact (c1 (lt_of_le_of_ne (h.a_nonneg j) (Ne.symm hj)) (h.a_lt j)).div_atTop tendsto_log_atTop
    have t := tendsto_finsetSum Finset.univ fun j _ => each j
    rw [Finset.sum_boole] at t
    refine (t.log J1.ne').congr' ?_
    filter_upwards [eventually_gt_atTop 1] with s hs
    have g := (steep_finite h hx (Or.inl (show 0 < 1 / s by positivity))).over_all
    rw [← Finset.sum_div]
    exact log_div g.ne' (log_pos hs).ne'
  have px : Tendsto (fun s : ℝ => ∑ i, D.w i * log (steep (1 / s) (D.x i))) atTop (𝓝 (∑ i, D.w i * log (1 / D.x i))) := by
    refine tendsto_finsetSum Finset.univ fun i _ => ?_
    have := (((ts.add_const (D.x i)).inv₀ (by simp [(hx i).ne'])).log (by simp [(hx i).ne'])).const_mul (D.w i)
    simpa [steep] using this
  refine ⟨_, ((px.add (tendsto_finsetSum Finset.univ fun k _ => hC k)).sub (pW.const_mul D.N)).congr' ?_, fun he hl => ?_⟩
  · filter_upwards [eventually_gt_atTop 0] with s hs
    rw [musa_steep h hx hs]
    unfold profile
    simp only [Finset.sum_sub_distrib, ← Finset.sum_mul]; ring
  · rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty, Finset.sum_eq_zero fun k _ => C0 k (hl k)]; ring

/-- **Theorem 5** of growth.rst for `MusaOkumoto`, a system watched from the time 0 and some event not counted from it: as the shape goes to infinity `P` goes to minus infinity. -/
theorem musa_far_from0 (h : D.Legal) (hx : ∀ i, 0 < D.x i) (ha : ∃ j, D.a j = 0) (hn : NotFrom0 D) : Tendsto (fun s => profile D (musa s)) atTop atBot := by
  obtain ⟨C, hC, -⟩ := musa_from0 h hx ha
  have N1 : 0 < D.N - ∑ k, if D.l k = 0 then D.n k else 0 := by
    have le : (∑ k, if D.l k = 0 then D.n k else 0) ≤ ∑ k, D.n k := Finset.sum_le_sum fun k _ => by split_ifs <;> linarith [h.n_pos k]
    rcases hn with ⟨⟨i⟩⟩ | ⟨k, hk⟩
    · have : 0 < ∑ i, D.w i := Finset.sum_pos (fun i _ => h.w_pos i) ⟨i, Finset.mem_univ i⟩
      unfold History.N; linarith
    · have : (∑ k, if D.l k = 0 then D.n k else 0) < ∑ k, D.n k := Finset.sum_lt_sum (fun k _ => by split_ifs <;> linarith [h.n_pos k]) ⟨k, Finset.mem_univ k, by rw [ite_eq_right hk]; exact h.n_pos k⟩
      have : 0 ≤ ∑ i, D.w i := Finset.sum_nonneg fun i _ => (h.w_pos i).le
      unfold History.N; linarith
  have l : Tendsto (fun s : ℝ => -((D.N - ∑ k, if D.l k = 0 then D.n k else 0) * log (log s))) atTop atBot := tendsto_neg_atTop_atBot.comp ((tendsto_log_atTop.comp tendsto_log_atTop).const_mul_atTop N1)
  exact (hC.add_atBot l).congr fun s => by ring

/-- **Theorem 5** of growth.rst for `MusaOkumoto`, every event counted from the time 0: `P` goes to `-N log J`, `J` the systems watched from 0. -/
theorem musa_far_counted [IsEmpty ι] (h : D.Legal) (hl : ∀ k, D.l k = 0) : Tendsto (fun s => profile D (musa s)) atTop (𝓝 (-(D.N * log (from0J D)))) := by
  have ha : ∃ j, D.a j = 0 := by
    obtain ⟨i | k⟩ := h.some_event
    · exact isEmptyElim i
    · obtain ⟨j, h1, -⟩ := h.k_in k
      rw [hl] at h1; exact ⟨j, le_antisymm h1 (h.a_nonneg j)⟩
  obtain ⟨C, hC, eC⟩ := musa_from0 h (fun i => isEmptyElim i) ha
  rw [← eC inferInstance hl]
  have z : D.N - (∑ k, if D.l k = 0 then D.n k else 0) = 0 := by
    unfold History.N; rw [Finset.univ_eq_empty (α := ι), Finset.sum_empty]; simp [hl]
  simpa [z] using hC

lemma musa_cell_cont {l r s : ℝ} (hs : 0 < s) (hl : 0 ≤ l) (hr : l ≤ r) : ContinuousAt (fun s => ∫ t in l..r, musa s t) s := by
  have p1 : 0 < 1 + s * l := by have := mul_nonneg hs.le hl; linarith
  have p2 : 0 < 1 + s * r := by have := mul_nonneg hs.le (hl.trans hr); linarith
  have c1 : ContinuousAt (fun s : ℝ => 1 + s * l) s := by fun_prop
  have c2 : ContinuousAt (fun s : ℝ => 1 + s * r) s := by fun_prop
  have c := ((c2.div c1 p1.ne').log (div_pos p2 p1).ne').div continuousAt_id hs.ne'
  refine c.congr ?_
  filter_upwards [lt_mem_nhds hs] with u hu using (int_musa hu hl hr).symm

lemma musa_cont (h : D.Legal) (hx : ∀ i, 0 < D.x i) : ContinuousOn (fun s => profile D (musa s)) (Ioi 0) := by
  intro s hs
  have hs : 0 < s := hs
  refine ContinuousAt.continuousWithinAt ?_
  refine profile_lim (F := 𝓝 s) (musa_finite h hs.le) (fun i => ?_) (fun k => musa_cell_cont hs (h.l_nonneg k) (h.l_lt k).le) fun j => musa_cell_cont hs (h.a_nonneg j) (h.a_lt j).le
  have p : 0 < 1 + s * D.x i := by have := mul_pos hs (hx i); linarith
  have c1 : ContinuousAt (fun s : ℝ => 1 + s * D.x i) s := by fun_prop
  exact continuousAt_const.div c1 p.ne'

/-- **Theorem 5** of growth.rst for `MusaOkumoto`: there is a best curve exactly if some curve has a `P` that is at least as high as both limits. -/
theorem musa_best_iff_limits (h : D.Legal) (hx : ∀ i, 0 < D.x i) {L : EReal} (t1 : Tendsto (fun s => (profile D (musa s) : EReal)) atTop (𝓝 L)) :
    (∃ A s, BestMusa D A s) ↔ ∃ s, 0 < s ∧ profile D (fun _ => 1) ≤ profile D (musa s) ∧ L ≤ profile D (musa s) := by
  have hc := musa_cont h hx
  have t0 : Tendsto (fun s => (profile D (musa s) : EReal)) (𝓝[>] 0) (𝓝 (profile D fun _ => 1 : ℝ)) := (continuous_coe_real_ereal.tendsto _).comp (musa_near h)
  have b := growth_highest_iff_limits hc (l0 := 𝓝[>] 0) (l1 := atTop) self_mem_nhdsWithin (eventually_gt_atTop 0) half_ends t0 t1
  have c : (∃ A s, BestMusa D A s) ↔ ∃ s ∈ Ioi (0:ℝ), ∀ s' ∈ Ioi (0:ℝ), profile D (musa s') ≤ profile D (musa s) := by
    constructor
    · rintro ⟨A, s, hb⟩
      obtain ⟨hs, -, top⟩ := (best_musa_iff h).1 hb
      exact ⟨s, hs, top⟩
    · rintro ⟨s, hs, top⟩
      exact ⟨_, s, (best_musa_iff h).2 ⟨hs, rfl, top⟩⟩
  rw [c, b]
  simp only [EReal.coe_le_coe_iff, mem_Ioi]

end Surpyval.GrowthMusa

#print axioms Surpyval.GrowthMusa.musa_near
#print axioms Surpyval.GrowthMusa.musa_far_late
#print axioms Surpyval.GrowthMusa.musa_far_from0
#print axioms Surpyval.GrowthMusa.musa_far_counted
#print axioms Surpyval.GrowthMusa.musa_best_iff_limits
