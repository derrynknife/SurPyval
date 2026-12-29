import SurpyvalProofs.SolvedManyPeaksCeiling
import SurpyvalProofs.OneNumber

/-!
# What a better rate adds, and the ceiling at a rate of 0

Lemmas 3 and 4 of `docs/proofs/solved_many_peaks.rst`, for the rows of a Weibull. `k` is the factor of the hazard on the log age, and
`hazSize p q b` the hazard of a stretch over `k`, the page's `E` in that unit of the rate.

* `row_bend_least`: Lemma 4 (a). `steps_gain`, `rows_steps_gain`: Lemma 4 (b).
* `limit_not_above`, `rate_zero_ceiling`: Lemma 3. `slope_at_zero`: the slope at a rate of 0, after the lemma.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksRate

open SolvedManyPeaksRows SolvedManyPeaksBend SolvedManyPeaksBest SolvedManyPeaksCeiling

variable {rows : List Row} {row : Row} {b k : ℝ}

/-! ## Lemma 4 (a) -/

/-- The unit of the row is known to have failed (one still running in a window that ends is one of these). -/
def Row.Found (row : Row) : Prop := row.exact = 1 ∨ row.goneBy ≠ ⊤

/-- The least that a row known to have failed adds to minus the second slope in `x`, the rate over that of the line, for `|x - 1| ≤ f`:
the page's formula, with `most` at least the hazard of its range on the piece and `least` at most that of its window. -/
noncomputable def Row.leastBend (row : Row) (f most least : ℝ) : ℝ :=
  row.n * max 0 (max
    (((if row.r = ⊤ then 1 else chiOf ((1 + f) * least)) / (1 + f) ^ 2) - if row.exact = 1 then 0 else mostChi f most)
    (if row.r = ⊤ then (1 - if row.exact = 1 then 0 else chiOf ((1 + f) * most)) / (1 + f) ^ 2 else 0))

lemma chiOf_lt_one {z : ℝ} (hz : 0 < z) : chiOf z ≤ 1 := by
  have := etaOf_chiOf hz
  have h₁ := etaOf_pos hz
  have : 0 ≤ etaOf z * (z + etaOf z) := by positivity
  linarith

/-- **Lemma 4 (a)** of solved_many_peaks.rst, the formula: a row known to have failed adds `n (A - χ(x z₁)) / x ^ 2` to minus the second
slope in `x`, with `A = 1` for a window without an end and `A = χ(x z₂)` else, and `χ(x z₁)` left out for an exact failure. -/
theorem row_bend_eq (h : row.Legal) (hf : Row.Found row) (x : ℝ) :
    row.bendsInRate b (x * k) = row.n * (onEnd (fun r => chiOf (x * k * hazSize row.l r b)) row.r + (if row.r = ⊤ then 1 else 0) -
      onEnd (fun q => chiOf (x * k * hazSize row.aliveAt q b)) row.goneBy) := by
  have e : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => 1 - F q) q = (if q = ⊤ then 0 else 1) - onEnd F q := by
    intro F q
    induction q with
    | top => simp [onEnd]
    | coe q => simp [onEnd]
  obtain ⟨-, -, -, -, -, hk⟩ := row.parts h
  rw [Row.bendsInRate, e, e]
  rcases hk with ⟨h₁, h₂, -⟩ | ⟨h₁, h₂⟩
  · rw [h₁, h₂]
    by_cases hr : row.r = ⊤ <;> simp [hr, onEnd]
  · have hg : row.goneBy ≠ ⊤ := hf.resolve_left (by rw [h₁]; norm_num)
    rw [h₁]
    by_cases hr : row.r = ⊤ <;> simp [hr, hg, onEnd]

/-- `χ(x z) / x ^ 2` falls in `x` and rises in `z`. -/
lemma window_least {f x L z : ℝ} (hx : 0 < x) (hx1 : x ≤ 1 + f) (hL : 0 < L) (hLz : L ≤ z) :
    chiOf ((1 + f) * L) / (1 + f) ^ 2 ≤ chiOf (x * z) / x ^ 2 := by
  have hf : 0 < 1 + f := hx.trans_le hx1
  have h₁ := chiSq_anti (mul_pos hx hL) (mul_le_mul_of_nonneg_right hx1 hL.le)
  rw [mul_pow, mul_pow, ← div_div, ← div_div, div_le_div_iff_of_pos_right (by positivity)] at h₁
  refine h₁.trans (div_le_div_of_nonneg_right ?_ (by positivity))
  exact chiOf_mono (mul_pos hx hL) (mul_le_mul_of_nonneg_left hLz hx.le)

/-- **Lemma 4 (a)** of solved_many_peaks.rst, the bound: each row known to have failed adds at least `Row.leastBend`, and that is not
below 0. -/
theorem row_bend_least (h : row.Legal) (hf : Row.Found row) (hb : 0 < b) (hk : 0 < k) {f x most least : ℝ} (hx : 0 < x) (hxf : |x - 1| ≤ f)
    (hmost : ∀ q : ℝ, row.goneBy = q → k * hazSize row.aliveAt q b ≤ most)
    (hleast : ∀ r : ℝ, row.r = r → 0 < least ∧ least ≤ k * hazSize row.l r b) :
    0 ≤ Row.leastBend row f most least ∧ Row.leastBend row f most least ≤ row.bendsInRate b (x * k) / x ^ 2 := by
  obtain ⟨hn, hl, hla, hag, hlr, hkind⟩ := row.parts h
  refine ⟨mul_nonneg hn.le (le_max_left _ _), ?_⟩
  have hx1 : x ≤ 1 + f := by linarith [(abs_le.mp hxf).2]
  have hf0 : 0 < 1 + f := hx.trans_le hx1
  have hx2 : x ^ 2 ≤ (1 + f) ^ 2 := by gcongr
  have hx0 : 0 < x ^ 2 := by positivity
  rw [row_bend_eq h hf, mul_div_assoc, Row.leastBend]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  have hz₂ : ∀ r : ℝ, row.r = r → 0 < hazSize row.l r b := fun r hr => hazSize_pos hl (WithTop.coe_lt_coe.mp (hr ▸ hlr)) hb
  have hz₁ : ∀ q : ℝ, row.goneBy = q → 0 < hazSize row.aliveAt q b := fun q hq =>
    hazSize_pos (hl.trans hla) (WithTop.coe_lt_coe.mp (hq ▸ hag)) hb
  have one : 1 / (1 + f) ^ 2 ≤ 1 / x ^ 2 := by gcongr
  rcases hkind with ⟨h₁, h₂, -⟩ | ⟨h₁, h₂⟩
  · -- an exact failure
    have h₁' : row.exact = 1 := h₁
    simp only [h₁', h₂, ite_true, onEnd, sub_zero]
    rcases eq_or_ne row.r ⊤ with hr | hr
    · simp only [hr, ite_true, zero_add]
      exact max_le (by positivity) (max_le one one)
    · obtain ⟨r, hr'⟩ := WithTop.ne_top_iff_exists.mp hr
      obtain ⟨hL, hLz⟩ := hleast r hr'.symm
      have hw := window_least hx hx1 hL hLz
      have h0 : 0 ≤ chiOf (x * (k * hazSize row.l r b)) / x ^ 2 :=
        div_nonneg (chiOf_nonneg (mul_pos hx (mul_pos hk (hz₂ r hr'.symm)))) hx0.le
      simp only [← hr', WithTop.coe_ne_top, ite_false, add_zero, mul_assoc]
      exact max_le h0 (max_le hw h0)
  · have hg : row.goneBy ≠ ⊤ := hf.resolve_left (by rw [h₁]; norm_num)
    obtain ⟨q, hq'⟩ := WithTop.ne_top_iff_exists.mp hg
    have hq := hq'.symm
    have hzq := hz₁ q hq
    have hc := mostChi_ge hx hxf (mul_pos hk hzq) (hmost q hq)
    have hcm : chiOf (x * (k * hazSize row.aliveAt q b)) ≤ chiOf ((1 + f) * most) :=
      chiOf_mono (mul_pos hx (mul_pos hk hzq)) (mul_le_mul hx1 (hmost q hq) (mul_pos hk hzq).le hf0.le)
    have h01 : (0:ℝ) ≠ 1 := zero_ne_one
    simp only [h₁, h01, ite_false, hq, onEnd, mul_assoc]
    rcases eq_or_ne row.r ⊤ with hr | hr
    · simp only [hr, ite_true, zero_add]
      have hle := chiOf_lt_one (mul_pos hx (mul_pos hk hzq))
      have hmost0 : 0 < most := (mul_pos hk hzq).trans_le (hmost q hq)
      have hle' := chiOf_lt_one (mul_pos hf0 hmost0)
      refine max_le (div_nonneg (by linarith) hx0.le) (max_le ?_ ?_)
      · rw [sub_div]; linarith
      · calc (1 - chiOf ((1 + f) * most)) / (1 + f) ^ 2 ≤ (1 - chiOf ((1 + f) * most)) / x ^ 2 := by
              gcongr
          _ ≤ _ := by gcongr
    · obtain ⟨r, hr'⟩ := WithTop.ne_top_iff_exists.mp hr
      obtain ⟨hL, hLz⟩ := hleast r hr'.symm
      have hw := window_least hx hx1 hL hLz
      have hqr : q ≤ r := WithTop.coe_le_coe.mp (hq ▸ hr' ▸ h₂)
      have hzz : hazSize row.aliveAt q b ≤ hazSize row.l r b := by
        have i₁ : row.l ^ b ≤ row.aliveAt ^ b := rpow_le_rpow hl hla hb.le
        have i₂ : q ^ b ≤ r ^ b := rpow_le_rpow ((hl.trans hla).trans (WithTop.coe_lt_coe.mp (hq ▸ hag)).le) hqr hb.le
        unfold hazSize; gcongr
      have hmono : chiOf (x * (k * hazSize row.aliveAt q b)) ≤ chiOf (x * (k * hazSize row.l r b)) :=
        chiOf_mono (mul_pos hx (mul_pos hk hzq)) (by gcongr)
      have h0 : 0 ≤ (chiOf (x * (k * hazSize row.l r b)) - chiOf (x * (k * hazSize row.aliveAt q b))) / x ^ 2 :=
        div_nonneg (by linarith) hx0.le
      simp only [← hr', WithTop.coe_ne_top, ite_false, add_zero]
      refine max_le h0 (max_le ?_ h0)
      rw [sub_div]; linarith

/-- The log-likelihood is concave in the rate over that of a line. -/
lemma conc_rate (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) (hk : 0 < k) :
    ConcaveOn ℝ (Ioi 0) fun x => sumRows rows fun row => row.valueAt b (x * k) := by
  have e : ∀ x, 0 < x → (sumRows rows fun row => row.valueAt b (x * k)) = logLik rows (scaleAt b (x * (k / b))) b := by
    intro x hx
    rw [← logLik_sumRows h hb (mul_pos hx hk), mul_div_assoc]; rfl
  have hc := sample_concave_rate h hb
  have hk' : 0 < k / b := div_pos hk hb
  refine ⟨convex_Ioi 0, fun x hx y hy u v hu hv huv => ?_⟩
  have hx' : 0 < x := hx
  have hy' : 0 < y := hy
  have hxy : 0 < u • x + v • y := (convex_Ioi (0:ℝ)) hx hy hu hv huv
  have e' : (u • x + v • y) * (k / b) = u • (x * (k / b)) + v • (y * (k / b)) := by simp only [smul_eq_mul]; ring
  have := hc.2 (mul_pos hx' hk') (mul_pos hy' hk') hu hv huv
  change u • (sumRows rows fun row => row.valueAt b (x * k)) + v • (sumRows rows fun row => row.valueAt b (y * k)) ≤
    sumRows rows fun row => row.valueAt b ((u • x + v • y) * k)
  rw [e x hx', e y hy', e _ hxy, e']
  exact this

/-- **Lemma 4 (a)**, that the sum can be put for `μ` in Theorem 10b of the counting page: with `leasts` the sum of these bounds, a slope
of at most `s` in size in `log x` at the line, and `s ≤ f μ`, no rate is higher by more than `s ^ 2 / (2 μ)`. -/
theorem better_rate_adds (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) (hk : 0 < k) {f s μ : ℝ} (most least : Row → ℝ)
    (hmost : ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → k * hazSize row.aliveAt q b ≤ most row)
    (hleast : ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ k * hazSize row.l r b)
    (hμ : 0 < μ) (hμ' : μ ≤ sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0)
    (hs : |sumRows rows fun row => row.inRate b k| ≤ s) (hsf : s ≤ f * μ) {x : ℝ} (hx : 0 < x) :
    (sumRows rows fun row => row.valueAt b (x * k)) ≤ (sumRows rows fun row => row.valueAt b k) + s ^ 2 / (2 * μ) := by
  classical
  have d₁ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.valueAt b (x * k)) (sumRows rows fun row => row.inRate b (x * k) / x) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.valueAt b (x * k)) (F' := fun row x => row.inRate b (x * k) / x)
      fun row hr => (Row.hasDeriv_rate (h row hr) hb hk hx).1
  have d₂ : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.inRate b (x * k) / x)
      (sumRows rows fun row => -(row.bendsInRate b (x * k) / x ^ 2)) x :=
    fun x hx => hasDeriv_sumRows (F := fun row x => row.inRate b (x * k) / x) (F' := fun row x => -(row.bendsInRate b (x * k) / x ^ 2))
      fun row hr => (Row.hasDeriv_rate (h row hr) hb hk hx).2
  have conc := conc_rate h hb hk
  have := gain_any (g := fun x => sumRows rows fun row => row.valueAt b (x * k)) hμ conc d₁ d₂ (f := f) (s := s) (fun x hx hxf => ?_)
    (by simpa using hs) hsf hx
  · simpa using this
  · rw [sumRows_neg, neg_le_neg_iff]
    refine hμ'.trans (sumRows_le fun row hr => ?_)
    split_ifs with hf
    · exact (row_bend_least (h row hr) hf hb hk hx hxf (hmost row hr) (hleast row hr)).2
    · push Not at hf
      obtain ⟨-, -, -, -, -, hkind⟩ := row.parts (h row hr)
      have hex : row.exact = 0 := by
        rcases hkind with ⟨h₁, -⟩ | ⟨h₁, -⟩
        · exact absurd h₁ hf.1
        · exact h₁
      have hr' : row.r = ⊤ := by
        rcases hkind with ⟨h₁, -⟩ | ⟨-, h₂⟩
        · exact absurd h₁ hf.1
        · exact top_le_iff.mp (hf.2 ▸ h₂)
      simp [Row.bendsInRate, hex, hf.2, hr', onEnd]

/-! ## Lemma 4 (b) -/

lemma tangent_above {g : ℝ → ℝ} (hc : ConcaveOn ℝ (Ioi 0) g) {x y d : ℝ} (hx : 0 < x) (hy : 0 < y) (hd : HasDerivAt g d x) :
    g y ≤ g x + d * (y - x) := by
  rcases lt_trichotomy x y with h | rfl | h
  · have := hc.slope_le_of_hasDerivAt hx hy h hd
    rw [slope_def_field, div_le_iff₀ (by linarith)] at this
    linarith
  · simp
  · have := hc.le_slope_of_hasDerivAt hy hx h hd
    rw [slope_def_field, le_div_iff₀ (by linarith)] at this
    linarith

/-- **Lemma 4 (b)** of solved_many_peaks.rst, for any concave function of the rate: with the slope in `log x` at most `S i` at
`1 = x 0 < x 1 < … < x m`, at least `-S'` at 1, and `S m < 0`, no rate adds more than the larger of the sum of
`max (S i) 0 * (x (i + 1) / x i - 1)` and `max S' 0`. -/
theorem steps_gain {g g' : ℝ → ℝ} (hc : ConcaveOn ℝ (Ioi 0) g) (hd : ∀ x, 0 < x → HasDerivAt g (g' x) x) {x S : ℕ → ℝ} {m : ℕ} {S' : ℝ}
    (h0 : x 0 = 1) (hx : ∀ i < m, x i < x (i + 1)) (hS : ∀ i ≤ m, g' (x i) * x i ≤ S i) (hS' : -S' ≤ g' 1) (hm : S m ≤ 0) {y : ℝ}
    (hy : 0 < y) : g y ≤ g 1 + max (∑ i ∈ Finset.range m, max (S i) 0 * (x (i + 1) / x i - 1)) (max S' 0) := by
  have pos : ∀ i ≤ m, 1 ≤ x i := by
    intro i
    induction i with
    | zero => exact fun _ => h0.ge
    | succ i ih => exact fun hi => (ih (Nat.le_of_succ_le hi)).trans (hx i hi).le
  rcases le_total y 1 with h | h
  · have h₁ := tangent_above hc one_pos hy (hd 1 one_pos)
    have h₂ : g' 1 * (y - 1) ≤ max S' 0 := by
      have h₃ : 0 ≤ 1 - y := by linarith
      calc g' 1 * (y - 1) = -g' 1 * (1 - y) := by ring
        _ ≤ max S' 0 * (1 - y) := mul_le_mul_of_nonneg_right ((by linarith : -g' 1 ≤ S').trans (le_max_left _ _)) h₃
        _ ≤ max S' 0 * 1 := mul_le_mul_of_nonneg_left (by linarith) (le_max_right _ _)
        _ = _ := mul_one _
    linarith [le_max_right (∑ i ∈ Finset.range m, max (S i) 0 * (x (i + 1) / x i - 1)) (max S' 0)]
  · -- step by step
    have steps : ∀ n ≤ m, ∀ y, 1 ≤ y → y ≤ x n → g y ≤ g 1 + ∑ i ∈ Finset.range n, max (S i) 0 * (x (i + 1) / x i - 1) := by
      intro n
      induction n with
      | zero => intro _ y h₁ h₂; rw [le_antisymm (h0 ▸ h₂) h₁]; simp
      | succ n ih =>
        intro hn y h₁ h₂
        have hn' := Nat.le_of_succ_le hn
        have hp : 0 < x n := one_pos.trans_le (pos n hn')
        have term : 0 ≤ max (S n) 0 * (x (n + 1) / x n - 1) := by
          refine mul_nonneg (le_max_right _ _) (sub_nonneg.mpr ?_)
          rw [le_div_iff₀ hp, one_mul]; exact (hx n hn).le
        rw [Finset.sum_range_succ]
        rcases le_total y (x n) with h₃ | h₃
        · linarith [ih hn' y h₁ h₃]
        · have h₄ := tangent_above hc hp (one_pos.trans_le h₁) (hd (x n) hp)
          have h₅ : g' (x n) * (y - x n) ≤ max (S n) 0 * (x (n + 1) / x n - 1) := by
            calc g' (x n) * (y - x n) = g' (x n) * x n * (y / x n - 1) := by field_simp
              _ ≤ max (S n) 0 * (y / x n - 1) := by
                refine mul_le_mul_of_nonneg_right ((hS n hn').trans (le_max_left _ _)) (sub_nonneg.mpr ?_)
                rw [le_div_iff₀ hp, one_mul]; exact h₃
              _ ≤ _ := by
                refine mul_le_mul_of_nonneg_left ?_ (le_max_right _ _)
                gcongr
          linarith [ih hn' (x n) (pos n hn') le_rfl]
    refine le_trans ?_ (add_le_add le_rfl (le_max_left _ _))
    rcases le_total y (x m) with h₁ | h₁
    · exact steps m le_rfl y h h₁
    · have hp : 0 < x m := one_pos.trans_le (pos m le_rfl)
      have h₂ := tangent_above hc hp hy (hd (x m) hp)
      have h₃ : g' (x m) ≤ 0 := nonpos_of_mul_nonpos_left ((hS m le_rfl).trans hm) hp
      have h₄ : g' (x m) * (y - x m) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg h₃ (by linarith)
      linarith [steps m le_rfl (x m) (pos m le_rfl) le_rfl]

/-- **Lemma 4 (b)** of solved_many_peaks.rst, for the rows: `S i` at least the slope in `log x` at the rate `x i` times that of the line. -/
theorem rows_steps_gain (h : ∀ row ∈ rows, row.Legal) (hb : 0 < b) (hk : 0 < k) {x S : ℕ → ℝ} {m : ℕ} {S' : ℝ}
    (h0 : x 0 = 1) (hx : ∀ i < m, x i < x (i + 1)) (hS : ∀ i ≤ m, (sumRows rows fun row => row.inRate b (x i * k)) ≤ S i)
    (hS' : -S' ≤ sumRows rows fun row => row.inRate b k) (hm : S m ≤ 0) {y : ℝ} (hy : 0 < y) :
    (sumRows rows fun row => row.valueAt b (y * k)) ≤ (sumRows rows fun row => row.valueAt b k) +
      max (∑ i ∈ Finset.range m, max (S i) 0 * (x (i + 1) / x i - 1)) (max S' 0) := by
  have pos : ∀ i ≤ m, 0 < x i := by
    intro i
    induction i with
    | zero => exact fun _ => h0 ▸ one_pos
    | succ i ih => exact fun hi => (ih (Nat.le_of_succ_le hi)).trans (hx i hi)
  have d : ∀ x, 0 < x → HasDerivAt (fun x => sumRows rows fun row => row.valueAt b (x * k)) ((sumRows rows fun row => row.inRate b (x * k)) / x) x := by
    intro x hx
    have := hasDeriv_sumRows (F := fun row x => row.valueAt b (x * k)) (F' := fun row x => row.inRate b (x * k) / x)
      fun row hr => (Row.hasDeriv_rate (h row hr) hb hk hx).1
    refine this.congr_deriv ?_
    simp only [sumRows, div_eq_mul_inv]
    rw [List.sum_map_mul_right]
  have := steps_gain (conc_rate h hb hk) d h0 hx (S := S) (S' := S') (fun i hi => ?_) (by simpa using hS') hm hy
  · simpa using this
  · rw [div_mul_cancel₀ _ (pos i hi).ne']; exact hS i hi

open Classical in
/-- **What a better rate adds at most** to the rates `K b`, at all shapes in `I`: `add` is one of the numbers of Lemma 4. By (a) it is `s ^ 2 / (2 μ)`, with `s` at least the slope in the log of the rate in size, `μ` at most the sum of the lemma, and
`s ≤ f μ`. By (b) it is the sum of the steps to the rates `x i K b`, with the slope at each at most `S i` and at the last not above 0, or with no step at all, where the slope at `K b` is not above 0, what the way down to the rate 0 adds. -/
def Adds (rows : List Row) (I : Set ℝ) (K : ℝ → ℝ) (add : ℝ) : Prop :=
  (∃ (s f μ : ℝ) (most least : Row → ℝ), (∀ b ∈ I, |sumRows rows fun row => row.inRate b (K b)| ≤ s) ∧ (∀ b ∈ I, ∀ row ∈ rows, ∀ q : ℝ, row.goneBy = q → K b * hazSize row.aliveAt q b ≤ most row) ∧
    (∀ b ∈ I, ∀ row ∈ rows, ∀ r : ℝ, row.r = r → 0 < least row ∧ least row ≤ K b * hazSize row.l r b) ∧ 0 < μ ∧
    μ ≤ (sumRows rows fun row => if row.exact = 1 ∨ row.goneBy ≠ ⊤ then Row.leastBend row f (most row) (least row) else 0) ∧ s ≤ f * μ ∧ add = s ^ 2 / (2 * μ)) ∨
  ∃ (m : ℕ) (x S : ℕ → ℝ) (S' : ℝ), x 0 = 1 ∧ (∀ i < m, x i < x (i + 1)) ∧ (∀ b ∈ I, ∀ i ≤ m, (sumRows rows fun row => row.inRate b (x i * K b)) ≤ S i) ∧ (∀ b ∈ I, -S' ≤ sumRows rows fun row => row.inRate b (K b)) ∧ S m ≤ 0 ∧
    add = max (∑ i ∈ Finset.range m, max (S i) 0 * (x (i + 1) / x i - 1)) (max S' 0)

/-- **Lemma 4**: no rate is higher than `K b` by more than that. -/
theorem adds_above (h : ∀ row ∈ rows, row.Legal) {I : Set ℝ} {K : ℝ → ℝ} {add : ℝ} (hA : Adds rows I K add) (hI : b ∈ I) (hb : 0 < b) (hK : 0 < K b) (hk : 0 < k) :
    (sumRows rows fun row => row.valueAt b k) ≤ (sumRows rows fun row => row.valueAt b (K b)) + add := by
  classical
  have e : k = k / K b * K b := by rw [div_mul_cancel₀ _ hK.ne']
  rcases hA with ⟨s, f, μ, most, least, hs, hmost, hleast, hμ, hμ', hsf, rfl⟩ | ⟨m, x, S, S', h0, hx, hS, hS', hm, rfl⟩
  · rw [e]; exact better_rate_adds h hb hK most least (hmost b hI) (hleast b hI) hμ (by convert hμ') (hs b hI) hsf (div_pos hk hK)
  · rw [e]; exact rows_steps_gain h hb hK h0 hx (hS b hI) (hS' b hI) hm (div_pos hk hK)

end Surpyval.SolvedManyPeaksRate

#print axioms Surpyval.SolvedManyPeaksRate.row_bend_eq
#print axioms Surpyval.SolvedManyPeaksRate.row_bend_least
#print axioms Surpyval.SolvedManyPeaksRate.better_rate_adds
#print axioms Surpyval.SolvedManyPeaksRate.steps_gain
#print axioms Surpyval.SolvedManyPeaksRate.rows_steps_gain
