import SurpyvalProofs.MeasureWindowSquares

/-!
# How a Weibull's chance given a window rises and falls, and a bound over a rectangle

Theorem 36, part 1, of `docs/proofs/other_measures.rst` (section "Units seen through windows"), for the two-parameter Weibull. The points are those of
`MeasureWindowSquares.lean`: the age `x i` in the window `(a i, b i]`, with `b i = ⊤` for a window without an end.

The coordinates are those of the page. `P` is the last age and `A` the first start (here any two ages `0 ≤ A < P` with no start before `A` will do), `H x = (x / α) ^ β`
is the cumulative hazard, and `h = H P - H A` (`height`). `ρ i` and `σ i` are the shares of `h` between `a i` and `x i` and between `a i` and `b i` (`rho`). The chance
is `(1 - exp (-h ρ)) / (1 - exp (-h σ))`, and `1 - exp (-h ρ)` without an end (`chanceAt`, `given_by_height`). The Weibulls are all `h` and `β` above 0 (`height_pos`,
`height_onto`).

* **Up and down.** The chance rises with `h` (`chance_rises`), with `h σ` and with `ρ / σ` (`byShare_mono_left`, `byShare_mono_right`); `ρ / σ` falls as `β` rises
  (`part_falls`); at the same `h` the chance rises with `ρ` and falls as `σ` rises (`rises_falls`); and for a window that starts at `A` and ends at `P` or later it
  falls as `β` rises (`chance_falls`). ("Rises" is: does not fall.)
* **One window.** Where all windows are of that kind the chances over a rectangle of `(h, β)` lie between those at two of its corners (`between_corners`), and the sum
  of squares is at least that of how far the plotted chances are outside them (`corner_bound`). The sides can begin at 0 and be infinite.
* **Any windows.** `ρ` and `σ` of a point with another window can rise and fall again as `β` rises, and then no corner has the highest chance (`corners_do_not_bound`).
  `LowBy` and `HighBy` list the ways in which the package gets its numbers `l i` and `u i` from numbers between which `ρ` and `σ` lie over the side of `β`, and
  `cell_bound` is the bound. `rho_between` gives such numbers from the two ends of the side.
* **Steep laws.** For a large `β` the rectangles are of `(α, β)`, and the numbers are worked out from their corners (`steep_holds`, `steep_bound`).

All of it is about exact numbers. A bound on the rounding is not proven. -/

open Real Set Filter Topology

namespace Surpyval.MeasureWindowCorners

open MeasureWindowSquares

set_option linter.unusedSectionVars false

/-! ## The coordinates `h` and `β` -/

/-- `h = H P - H A`, the cumulative hazard `H x = (x / α) ^ β` between two ages `A < P`. -/
noncomputable def height (A P α β : ℝ) : ℝ := (P / α) ^ β - (A / α) ^ β

/-- The share `(v ^ β - u ^ β) / (P ^ β - A ^ β)` of `h` that lies between the ages `u` and `v`: `ρ i` is that between `a i` and `x i`, and `σ i` that between `a i` and
`b i`. For `β = 0` it is the limit: `log (v / u) / log (P / A)`, and if `A = 0` it is 1 from the age 0 on and 0 between two later ages. -/
noncomputable def rho (A P β u v : ℝ) : ℝ :=
  if β = 0 then if A = 0 then if u = 0 then 1 else 0 else log (v / u) / log (P / A) else (v ^ β - u ^ β) / (P ^ β - A ^ β)

/-- `ρ i / σ i`, the share `(x ^ β - a ^ β) / (b ^ β - a ^ β)` of the window's hazard that lies before `x`. For `β = 0` the limit, `log (x / a) / log (b / a)`, and 1 if
`a = 0`. -/
noncomputable def part (β a x b : ℝ) : ℝ := if β = 0 then if a = 0 then 1 else log (x / a) / log (b / a) else (x ^ β - a ^ β) / (b ^ β - a ^ β)

/-- The chance by `E`, the hazard of the whole window, and the share `q` of it that lies before the age: `(1 - exp (-E q)) / (1 - exp (-E))`, and for `E = 0` the limit
`q`. -/
noncomputable def byShare (E q : ℝ) : ℝ := if E = 0 then q else gone (E * q) / gone E

/-- The chance `F i` at `(h, β)`, each of which can be 0: `1 - exp (-h ρ)` without an end, and else `(1 - exp (-h ρ)) / (1 - exp (-h σ))`, written by `h σ` and `ρ / σ`
(`chanceAt_coe`), so that there is a number for `h = 0` too. -/
noncomputable def chanceAt (A P h β a x : ℝ) : WithTop ℝ → ℝ
  | ⊤ => gone (h * rho A P β a x)
  | (b : ℝ) => byShare (h * rho A P β a b) (part β a x b)

section One

variable {A P h h' β β' a x b u v : ℝ}

lemma pow_pos_sub (hu : 0 ≤ u) (huv : u < v) (hβ : 0 < β) : 0 < v ^ β - u ^ β := sub_pos.mpr (rpow_lt_rpow hu huv hβ)

lemma rho_of_pos (hβ : 0 < β) : rho A P β u v = (v ^ β - u ^ β) / (P ^ β - A ^ β) := by rw [rho, ite_eq_right hβ.ne']
lemma part_of_pos (hβ : 0 < β) : part β a x b = (x ^ β - a ^ β) / (b ^ β - a ^ β) := by rw [part, ite_eq_right hβ.ne']
lemma byShare_of_pos {E q : ℝ} (hE : 0 < E) : byShare E q = gone (E * q) / gone E := by rw [byShare, ite_eq_right hE.ne']

lemma rho_pos (hA : 0 ≤ A) (hP : A < P) (hβ : 0 < β) (hu : 0 ≤ u) (huv : u < v) : 0 < rho A P β u v := by
  rw [rho_of_pos hβ]; exact div_pos (pow_pos_sub hu huv hβ) (pow_pos_sub hA hP hβ)

lemma part_mem (ha : 0 ≤ a) (hx : a < x) (hb : x ≤ b) (hβ : 0 < β) : part β a x b ∈ Ioc (0 : ℝ) 1 := by
  rw [part_of_pos hβ]
  have k := pow_pos_sub ha (hx.trans_le hb) hβ
  exact ⟨div_pos (pow_pos_sub ha hx hβ) k, (div_le_one k).mpr (sub_le_sub_right (rpow_le_rpow (ha.trans hx.le) hb hβ.le) _)⟩

/-- `part` is `ρ / σ`. -/
lemma part_eq (hA : 0 ≤ A) (hP : A < P) (hβ : 0 < β) : part β a x b = rho A P β a x / rho A P β a b := by
  rw [part_of_pos hβ, rho_of_pos hβ, rho_of_pos hβ, div_div_div_cancel_right₀ (pow_pos_sub hA hP hβ).ne']

/-- The chance at `(h, β)` is the one of the page. -/
lemma chanceAt_coe (hA : 0 ≤ A) (hP : A < P) (hh : 0 < h) (hβ : 0 < β) (ha : 0 ≤ a) (hb : a < b) :
    chanceAt A P h β a x b = gone (h * rho A P β a x) / gone (h * rho A P β a b) := by
  have k := rho_pos hA hP hβ ha hb
  change byShare _ _ = _
  rw [byShare_of_pos (mul_pos hh k), part_eq hA hP hβ, mul_assoc, mul_div_cancel₀ _ k.ne']

lemma chanceAt_top : chanceAt A P h β a x ⊤ = gone (h * rho A P β a x) := rfl
lemma chanceAt_real : chanceAt A P h β a x (b : ℝ) = byShare (h * rho A P β a b) (part β a x b) := rfl

lemma height_pos {α : ℝ} (hA : 0 ≤ A) (hP : A < P) (hα : 0 < α) (hβ : 0 < β) : 0 < height A P α β := hazard_pos hα hβ hA hP

lemma hazard_by_height {α : ℝ} (hA : 0 ≤ A) (hP : A < P) (hα : 0 < α) (hβ : 0 < β) (hu : 0 ≤ u) (hv : 0 ≤ v) :
    (v / α) ^ β - (u / α) ^ β = height A P α β * rho A P β u v := by
  rw [height, rho_of_pos hβ, hazard_eq hα hu hv, hazard_eq hα hA (hA.trans hP.le)]
  have := (pow_pos_sub hA hP hβ).ne'
  field_simp

/-- The chance of the Weibull `(α, β)` is that at its `(h, β)`. -/
theorem given_by_height {α : ℝ} {b : WithTop ℝ} (hA : 0 ≤ A) (hP : A < P) (hα : 0 < α) (hβ : 0 < β) (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) :
    given α β a x b = chanceAt A P (height A P α β) β a x b := by
  have h1 := hazard_by_height hA hP hα hβ ha (ha.trans hx.le)
  induction b using WithTop.recTopCoe with
  | top => rw [given_top, chanceAt_top, h1]
  | coe b =>
    have hb := hx.trans (WithTop.coe_lt_coe.mp hb)
    rw [given_coe, chanceAt_coe hA hP (height_pos hA hP hα hβ) hβ ha hb, h1, hazard_by_height hA hP hα hβ ha (ha.trans hb.le)]

/-- Every `h` above 0 is that of a Weibull with the shape `β`. -/
theorem height_onto (hA : 0 ≤ A) (hP : A < P) (hh : 0 < h) (hβ : 0 < β) : ∃ α, 0 < α ∧ height A P α β = h := by
  have k := pow_pos_sub hA hP hβ
  refine ⟨((P ^ β - A ^ β) / h) ^ (1 / β), rpow_pos_of_pos (div_pos k hh) _, ?_⟩
  rw [height, hazard_eq (rpow_pos_of_pos (div_pos k hh) _) hA (hA.trans hP.le), ← rpow_mul (div_pos k hh).le]
  have e : 1 / β * -β = -1 := by field_simp
  rw [e, rpow_neg_one]
  field_simp

/-! ## How the chance rises and falls -/

/-- The chord of `y ^ q`, `0 ≤ q ≤ 1`, from 1 to `y` lies below it. -/
lemma chord {y q t : ℝ} (hy : 0 ≤ y) (hq : q ∈ Icc (0 : ℝ) 1) (ht : t ∈ Icc (0 : ℝ) 1) : 1 + t * (y ^ q - 1) ≤ (1 + t * (y - 1)) ^ q := by
  have k := (concaveOn_rpow hq.1 hq.2).2 (mem_Ici.mpr hy) (mem_Ici.mpr zero_le_one) ht.1 (sub_nonneg.mpr ht.2) (add_sub_cancel t 1)
  simp only [smul_eq_mul, one_rpow, mul_one] at k
  convert k using 1 <;> [ring; (congr 1; ring)]

/-- **The chance rises with `h σ`.** -/
theorem byShare_mono_left {E E' q : ℝ} (h0 : 0 ≤ E) (hE : E ≤ E') (hq : q ∈ Icc (0 : ℝ) 1) : byShare E q ≤ byShare E' q := by
  rcases h0.eq_or_lt with rfl | h0
  · rw [byShare, ite_eq_left rfl]
    rcases hE.eq_or_lt with rfl | h'
    · rw [byShare, ite_eq_left rfl]
    · rw [byShare_of_pos h', le_div_iff₀ (gone_pos h')]
      have := concave_gone (mul_nonneg h'.le hq.1) (mul_le_of_le_one_right h'.le hq.2) h'
      rwa [mul_div_cancel_left₀ _ h'.ne'] at this
  · have h' := h0.trans_le hE
    rw [byShare_of_pos h0, byShare_of_pos h', div_le_div_iff₀ (gone_pos h0) (gone_pos h')]
    -- `exp (-E)` lies between `exp (-E')` and 1
    have e : ∀ E, exp (-(E * q)) = exp (-E) ^ q := fun E => by rw [← exp_mul]; congr 1; ring
    have g0 := gone_pos h'
    have t := chord (y := exp (-E')) (t := gone E / gone E') (exp_pos _).le hq ⟨(div_pos (gone_pos h0) g0).le, (div_le_one g0).mpr (gone_mono hE)⟩
    have e1 : 1 + gone E / gone E' * (exp (-E') - 1) = exp (-E) := by
      have : exp (-E') - 1 = -gone E' := by rw [gone]; ring
      rw [this, mul_neg, div_mul_cancel₀ _ g0.ne', gone]; ring
    rw [e1, ← e, ← e] at t
    have t2 : 1 - exp (-(E * q)) ≤ gone E / gone E' * (1 - exp (-(E' * q))) := by linarith
    have t3 := mul_le_mul_of_nonneg_right t2 g0.le
    have e2 : gone E / gone E' * (1 - exp (-(E' * q))) * gone E' = (1 - exp (-(E' * q))) * gone E := by field_simp
    rw [e2] at t3
    exact t3

/-- **The chance rises with `ρ / σ`.** -/
theorem byShare_mono_right {E q q' : ℝ} (h0 : 0 ≤ E) (hq : q ≤ q') : byShare E q ≤ byShare E q' := by
  rcases h0.eq_or_lt with rfl | h0
  · simpa [byShare] using hq
  · rw [byShare_of_pos h0, byShare_of_pos h0]
    exact div_le_div_of_nonneg_right (gone_mono (mul_le_mul_of_nonneg_left hq h0.le)) (gone_pos h0).le

/-- **The chance rises with `ρ` and falls as `σ` rises**, at the same `h`. -/
theorem rises_falls {r r' s s' : ℝ} (hh : 0 ≤ h) (h0 : 0 ≤ r) (hr : r ≤ r') (s0 : 0 < s) (hs : s ≤ s') :
    gone (h * r) / gone (h * s') ≤ gone (h * r') / gone (h * s) := by
  rcases hh.eq_or_lt with rfl | hh
  · simp [gone_zero]
  · exact div_le_div₀ (gone_nonneg (mul_nonneg hh.le (h0.trans hr))) (gone_mono (mul_le_mul_of_nonneg_left hr hh.le)) (gone_pos (mul_pos hh s0))
      (gone_mono (mul_le_mul_of_nonneg_left hs hh.le))

/-- `log (x / a) / log (b / a)`, the share of `x` in the window on the log scale, and `part` by it. -/
lemma part_by_log (ha : 0 < a) (hx : a < x) (hb : x ≤ b) (hβ : 0 < β) :
    log (x / a) / log (b / a) ∈ Ioc (0 : ℝ) 1 ∧ 1 < (b / a) ^ β ∧ part β a x b = (((b / a) ^ β) ^ (log (x / a) / log (b / a)) - 1) / ((b / a) ^ β - 1) := by
  have hb' := hx.trans_le hb
  have lb : 0 < log (b / a) := log_pos ((one_lt_div ha).mpr hb')
  have lx : 0 < log (x / a) := log_pos ((one_lt_div ha).mpr hx)
  have b0 : 0 < b / a := div_pos (ha.trans hb') ha
  refine ⟨⟨div_pos lx lb, (div_le_one lb).mpr (log_le_log (div_pos (ha.trans hx) ha) ((div_le_div_iff_of_pos_right ha).mpr hb))⟩,
    one_lt_rpow ((one_lt_div ha).mpr hb') hβ, ?_⟩
  have e : ((b / a) ^ β) ^ (log (x / a) / log (b / a)) = (x / a) ^ β := by
    rw [← rpow_mul b0.le, rpow_def_of_pos b0, rpow_def_of_pos (div_pos (ha.trans hx) ha)]
    congr 1; field_simp
  rw [e, part_of_pos hβ, div_rpow (ha.trans hx).le ha.le, div_rpow (ha.trans hb').le ha.le]
  have := (rpow_pos_of_pos ha β).ne'
  rw [div_sub_one this, div_sub_one this, div_div_div_cancel_right₀ this]

/-- **`ρ / σ` falls as `β` rises**, from its limit at `β = 0`. -/
theorem part_falls (ha : 0 ≤ a) (hx : a < x) (hb : x ≤ b) (h0 : 0 ≤ β) (hβ : β ≤ β') : part β' a x b ≤ part β a x b := by
  rcases h0.eq_or_lt with rfl | h0
  · rcases hβ.eq_or_lt with rfl | h'
    · exact le_rfl
    · rcases ha.eq_or_lt with rfl | ha
      · rw [part, part, ite_eq_left rfl, ite_eq_left rfl, ite_eq_right h'.ne']
        have := (part_mem le_rfl hx hb h').2
        rwa [part_of_pos h'] at this
      · obtain ⟨hs, h1, e⟩ := part_by_log ha hx hb h'
        rw [e, part, ite_eq_left rfl, ite_eq_right ha.ne', div_le_iff₀ (sub_pos.mpr h1)]
        have := rpow_one_add_le_one_add_mul_self (s := (b / a) ^ β' - 1) (by linarith) hs.1.le hs.2
        rw [add_sub_cancel] at this
        linarith
  · have h' := h0.trans_le hβ
    rcases ha.eq_or_lt with rfl | ha
    · have hb0 := hx.trans_le hb
      rw [part_of_pos h0, part_of_pos h', zero_rpow h0.ne', zero_rpow h'.ne', sub_zero, sub_zero, sub_zero, sub_zero, ← div_rpow hx.le hb0.le, ← div_rpow hx.le hb0.le]
      exact rpow_le_rpow_of_exponent_ge (div_pos hx hb0) ((div_le_one hb0).mpr hb) hβ
    · obtain ⟨hs, h1, e⟩ := part_by_log ha hx hb h0
      obtain ⟨-, h1', e'⟩ := part_by_log ha hx hb h'
      rw [e, e']
      set s := log (x / a) / log (b / a)
      have mono : (b / a) ^ β ≤ (b / a) ^ β' := rpow_le_rpow_of_exponent_le ((one_lt_div ha).mpr (hx.trans_le hb)).le hβ
      set y := (b / a) ^ β
      set y' := (b / a) ^ β'
      have p := sub_pos.mpr h1
      have p' := sub_pos.mpr h1'
      have t := chord (y := y') (t := (y - 1) / (y' - 1)) (by linarith) ⟨hs.1.le, hs.2⟩ ⟨(div_pos p p').le, (div_le_one p').mpr (by linarith)⟩
      rw [div_mul_cancel₀ _ p'.ne', add_sub_cancel] at t
      rw [div_le_div_iff₀ p' p]
      have := mul_le_mul_of_nonneg_right t p'.le
      have e2 : (1 + (y - 1) / (y' - 1) * (y' ^ s - 1)) * (y' - 1) = (y' - 1) + (y - 1) * (y' ^ s - 1) := by field_simp
      rw [e2] at this
      linarith

/-- The same at a pair `(h, β)` that can have a 0. -/
lemma rho_nonneg (hA : 0 ≤ A) (hP : A < P) (hβ : 0 ≤ β) (hu : A ≤ u) (huv : u < v) : 0 ≤ rho A P β u v := by
  rcases hβ.eq_or_lt with rfl | hβ
  · rw [rho, ite_eq_left rfl]
    split_ifs with h1 h2
    · exact zero_le_one
    · exact le_rfl
    · have hA' := lt_of_le_of_ne hA (Ne.symm h1)
      exact div_nonneg (log_nonneg ((one_le_div (hA'.trans_le hu)).mpr huv.le)) (log_nonneg ((one_le_div hA').mpr hP.le))
  · exact (rho_pos hA hP hβ (hA.trans hu) huv).le

lemma part_mem' (ha : 0 ≤ a) (hx : a < x) (hb : x ≤ b) (hβ : 0 ≤ β) : part β a x b ∈ Ioc (0 : ℝ) 1 := by
  rcases hβ.eq_or_lt with rfl | hβ
  · rcases ha.eq_or_lt with rfl | ha
    · simp [part]
    · rw [part, ite_eq_left rfl, ite_eq_right ha.ne']
      exact (part_by_log ha hx hb one_pos).1
  · exact part_mem ha hx hb hβ

lemma rho_mul_part (hA : 0 ≤ A) (hP : A < P) (hβ : 0 ≤ β) (ha : A ≤ a) (hx : a < x) (hb : x ≤ b) : rho A P β a b * part β a x b = rho A P β a x := by
  rcases hβ.eq_or_lt with rfl | hβ
  · rw [rho, rho, part, ite_eq_left rfl, ite_eq_left rfl, ite_eq_left rfl]
    split_ifs with h1 h2 h2
    · ring
    · ring
    · exact absurd (le_antisymm (h2 ▸ ha) hA) h1
    · have := (log_pos ((one_lt_div (lt_of_le_of_ne (hA.trans ha) (Ne.symm h2))).mpr (hx.trans_le hb))).ne'
      field_simp
  · rw [part_eq hA hP hβ, mul_div_cancel₀ _ (rho_pos hA hP hβ (hA.trans ha) (hx.trans_le hb)).ne']

/-- **Theorem 36, part 1: the chance rises with `h`.** -/
theorem chance_rises {b : WithTop ℝ} (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (hβ : 0 ≤ β) (h0 : 0 ≤ h) (hh : h ≤ h') :
    chanceAt A P h β a x b ≤ chanceAt A P h' β a x b := by
  induction b using WithTop.recTopCoe with
  | top => exact gone_mono (mul_le_mul_of_nonneg_right hh (rho_nonneg hA hP hβ ha hx))
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    have k := rho_nonneg hA hP hβ ha (hx.trans hb)
    have q := part_mem' (hA.trans ha) hx hb.le hβ
    exact byShare_mono_left (mul_nonneg h0 k) (mul_le_mul_of_nonneg_right hh k) ⟨q.1.le, q.2⟩

/-- Between the first start and an age up to the last one `ρ` falls as `β` rises, and for an end after the last age `σ` rises. -/
lemma rho_falls (hA : 0 ≤ A) (h0 : 0 ≤ β) (hβ : β ≤ β') (hv : A < v) (hvP : v ≤ P) : rho A P β' A v ≤ rho A P β A v := by
  have e : ∀ β, rho A P β A v = part β A v P := fun β => by rw [rho, part]; split_ifs <;> rfl
  rw [e, e]; exact part_falls hA hv hvP h0 hβ

lemma rho_rises (hA : 0 ≤ A) (hP : A < P) (h0 : 0 ≤ β) (hβ : β ≤ β') (hvP : P ≤ v) : rho A P β A v ≤ rho A P β' A v := by
  have e : ∀ β, 0 ≤ β → rho A P β A v = 1 / part β A P v := fun β h => by
    have k := (part_mem' hA hP hvP h).1.ne'
    rw [eq_div_iff k, rho_mul_part hA hP h le_rfl hP hvP, rho]
    split_ifs with h1 h2
    · rfl
    · exact div_self (log_pos ((one_lt_div (lt_of_le_of_ne hA (Ne.symm h2))).mpr hP)).ne'
    · exact div_self (pow_pos_sub hA hP (lt_of_le_of_ne h (Ne.symm h1))).ne'
  rw [e β h0, e β' (h0.trans hβ)]
  exact one_div_le_one_div_of_le (part_mem' hA hP hvP (h0.trans hβ)).1 (part_falls hA hP hvP h0 hβ)

/-- **Theorem 36, part 1: for a point whose window starts at the first start and ends at the last age or later, the chance falls as `β` rises.** -/
theorem chance_falls {b : WithTop ℝ} (hA : 0 ≤ A) (hP : A < P) (hx : A < x) (hxP : x ≤ P) (hb : (x : WithTop ℝ) < b) (hPb : (P : WithTop ℝ) ≤ b) (hh : 0 ≤ h)
    (h0 : 0 ≤ β) (hβ : β ≤ β') :
    chanceAt A P h β' A x b ≤ chanceAt A P h β A x b := by
  have r := rho_falls hA h0 hβ hx hxP
  have h0' := h0.trans hβ
  induction b using WithTop.recTopCoe with
  | top => exact gone_mono (mul_le_mul_of_nonneg_left r hh)
  | coe b =>
    have hb := WithTop.coe_lt_coe.mp hb
    have hPb := WithTop.coe_le_coe.mp hPb
    rw [chanceAt_real, chanceAt_real]
    rcases hh.eq_or_lt with rfl | hh
    · rw [zero_mul, zero_mul, byShare, byShare, ite_eq_left rfl, ite_eq_left rfl]
      exact part_falls hA hx hb.le h0 hβ
    · have pos : ∀ {β}, 0 ≤ β → 0 < rho A P β A b := fun {β} h => by
        refine lt_of_le_of_ne (rho_nonneg hA hP h le_rfl (hx.trans hb)) fun e => ?_
        have k := rho_rises hA hP le_rfl h hPb
        rw [← e, rho, ite_eq_left rfl] at k
        split_ifs at k with h1
        · linarith
        · have hA' := lt_of_le_of_ne hA (Ne.symm h1)
          exact absurd k (not_le.mpr (div_pos (log_pos ((one_lt_div hA').mpr (hx.trans hb))) (log_pos ((one_lt_div hA').mpr hP))))
      rw [byShare_of_pos (mul_pos hh (pos h0)), byShare_of_pos (mul_pos hh (pos h0')), mul_assoc, mul_assoc, rho_mul_part hA hP h0 le_rfl hx hb.le,
        rho_mul_part hA hP h0' le_rfl hx hb.le]
      exact rises_falls hh.le (rho_nonneg hA hP h0' le_rfl hx) r (pos h0) (rho_rises hA hP h0 hβ hPb)

end One

/-! ## Rectangles -/

/-- A rectangle of `(h, β)`: `h` from `h0` to `h1` and `β` from `b0` to `b1`. The lower ends can be 0 and the upper ones infinite. -/
structure Rect where
  h0 : ℝ
  h1 : WithTop ℝ
  b0 : ℝ
  b1 : WithTop ℝ

/-- The rectangle holds the pair `(h, β)`. -/
def Rect.Holds (R : Rect) (h β : ℝ) : Prop := (R.h0 ≤ h ∧ (h : WithTop ℝ) ≤ R.h1) ∧ R.b0 ≤ β ∧ (β : WithTop ℝ) ≤ R.b1

/-- The chance at the corner `(h0, b1)`, of the least `h` and the greatest `β`. For `b1 = ∞` its limit: 0 before the last age `P`, and `1 - exp (-h0)` at it. -/
noncomputable def lowCorner (A P : ℝ) (R : Rect) (a x : ℝ) (b : WithTop ℝ) : ℝ :=
  match R.b1 with
  | ⊤ => if x < P then 0 else gone R.h0
  | (β : ℝ) => chanceAt A P R.h0 β a x b

/-- The chance at the corner `(h1, b0)`, of the greatest `h` and the least `β`. For `h1 = ∞` it is 1. -/
noncomputable def highCorner (A P : ℝ) (R : Rect) (a x : ℝ) (b : WithTop ℝ) : ℝ :=
  match R.h1 with
  | ⊤ => 1
  | (h : ℝ) => chanceAt A P h R.b0 a x b

section Corners

variable {A P h β a x : ℝ} {b : WithTop ℝ} {R : Rect}

lemma chanceAt_mem (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (hh : 0 < h) (hβ : 0 < β) :
    chanceAt A P h β a x b ∈ Ioo (0 : ℝ) 1 := by
  obtain ⟨α, hα, rfl⟩ := height_onto hA hP hh hβ
  rw [← given_by_height hA hP hα hβ (hA.trans ha) hx hb]
  exact given_mem hα hβ (hA.trans ha) hx hb

/-- **Theorem 36, part 1, the two corners.** For a point whose window starts at the first start `A` and ends at the last age `P` or later the chance over a rectangle
lies between its numbers at two corners. -/
theorem between_corners (hA : 0 ≤ A) (hP : A < P) (hx : A < x) (hxP : x ≤ P) (hb : (x : WithTop ℝ) < b) (hPb : (P : WithTop ℝ) ≤ b) (h0 : 0 ≤ R.h0)
    (b0 : 0 ≤ R.b0) (hh : 0 < h) (hβ : 0 < β) (hR : R.Holds h β) :
    lowCorner A P R A x b ≤ chanceAt A P h β A x b ∧ chanceAt A P h β A x b ≤ highCorner A P R A x b := by
  obtain ⟨u0, u1, v0, v1⟩ := R
  obtain ⟨⟨k1, k2⟩, k3, k4⟩ := hR
  simp only at k1 k2 k3 k4 h0 b0
  have m := chanceAt_mem hA hP le_rfl hx hb hh hβ
  constructor
  · induction v1 using WithTop.recTopCoe with
    | top =>
      change (if x < P then 0 else gone u0) ≤ _
      split_ifs with hlt
      · exact m.1.le
      · obtain rfl : x = P := le_antisymm hxP (not_lt.mp hlt)
        obtain ⟨α, hα, rfl⟩ := height_onto hA hP hh hβ
        rw [← given_by_height hA hP hα hβ hA hP hb]
        exact (gone_mono k1).trans (gone_le_given hα hβ hA hP hb)
    | coe v1 =>
      have k4 := WithTop.coe_le_coe.mp k4
      exact (chance_rises hA hP le_rfl hx hb (hβ.le.trans k4) h0 k1).trans (chance_falls hA hP hx hxP hb hPb hh.le hβ.le k4)
  · induction u1 using WithTop.recTopCoe with
    | top => exact m.2.le
    | coe u1 =>
      have k2 := WithTop.coe_le_coe.mp k2
      exact (chance_falls hA hP hx hxP hb hPb hh.le b0 k3).trans (chance_rises hA hP le_rfl hx hb b0 hh.le k2)

/-- `ρ / σ` at the greatest `β`, which can be infinite: then it is 0, as the age is before the end. -/
noncomputable def partTo (b1 : WithTop ℝ) (a x b : ℝ) : ℝ :=
  match b1 with
  | ⊤ => 0
  | (β : ℝ) => part β a x b

lemma partTo_le {b1 : WithTop ℝ} {b : ℝ} (ha : 0 ≤ a) (hx : a < x) (hb : x ≤ b) (hβ : 0 < β) (h : (β : WithTop ℝ) ≤ b1) :
    partTo b1 a x b ≤ part β a x b ∧ 0 ≤ partTo b1 a x b := by
  induction b1 using WithTop.recTopCoe with
  | top => exact ⟨(part_mem ha hx hb hβ).1.le, le_rfl⟩
  | coe b1 =>
    have h := WithTop.coe_le_coe.mp h
    exact ⟨part_falls ha hx hb hβ.le h, (part_mem ha hx hb (hβ.trans_le h)).1.le⟩

/-- **The ways in which a number below the chance `F i` is worked out over a rectangle**, for a point with any window `(a, b]`.

* `zero`: 0;
* `corner`: the number at the corner, for a window that starts at the first start and ends at the last age or later;
* `age`: with a number `r` that `ρ` is not below on the side of `β`, the chance `1 - exp (-h0 r)`;
* `parts`: with such a number, and a number `s` that `σ` is not above, `(1 - exp (-h0 r)) / (1 - exp (-h0 s))`;
* `share`: with a number `s` that `σ` is not below, and `ρ / σ` at the greatest `β`, the chance by these;
* `both`: the greater one of two such numbers. -/
inductive LowBy (A P : ℝ) (R : Rect) (a x : ℝ) (b : WithTop ℝ) : ℝ → Prop
  | zero : LowBy A P R a x b 0
  | corner (ha : a = A) (hx : x ≤ P) (hb : (P : WithTop ℝ) ≤ b) : LowBy A P R a x b (lowCorner A P R a x b)
  | age {r : ℝ} (hr : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → r ≤ rho A P β a x) : LowBy A P R a x b (gone (R.h0 * r))
  | parts {c r s : ℝ} (hc : b = c) (hr : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → r ≤ rho A P β a x)
      (hs : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → rho A P β a c ≤ s) : LowBy A P R a x b (gone (R.h0 * r) / gone (R.h0 * s))
  | share {c s : ℝ} (hc : b = c) (h0 : 0 ≤ s) (hs : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → s ≤ rho A P β a c) :
      LowBy A P R a x b (byShare (R.h0 * s) (partTo R.b1 a x c))
  | both {l l' : ℝ} (h : LowBy A P R a x b l) (h' : LowBy A P R a x b l') : LowBy A P R a x b (max l l')

/-- **The ways in which a number above the chance `F i` is worked out over a rectangle.**

* `one`: 1;
* `corner`: the number at the corner, as above;
* `age`: for a window without an end, with a number `r` that `ρ` is not above on the side of `β`, the chance `1 - exp (-h1 r)`;
* `parts`: with such a number, and a number `s` above 0 that `σ` is not below, `(1 - exp (-h1 r)) / (1 - exp (-h1 s))`;
* `share`: with a number `s` that `σ` is not above, and `ρ / σ` at the least `β`, the chance by these;
* `both`: the lesser one of two such numbers. -/
inductive HighBy (A P : ℝ) (R : Rect) (a x : ℝ) (b : WithTop ℝ) : ℝ → Prop
  | one : HighBy A P R a x b 1
  | corner (ha : a = A) (hx : x ≤ P) (hb : (P : WithTop ℝ) ≤ b) : HighBy A P R a x b (highCorner A P R a x b)
  | age {h r : ℝ} (hb : b = ⊤) (hh : R.h1 = h) (hr : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → rho A P β a x ≤ r) : HighBy A P R a x b (gone (h * r))
  | parts {h c r s : ℝ} (hc : b = c) (hh : R.h1 = h) (h0 : 0 < s) (hr : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → rho A P β a x ≤ r)
      (hs : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → s ≤ rho A P β a c) : HighBy A P R a x b (gone (h * r) / gone (h * s))
  | share {h c s : ℝ} (hc : b = c) (hh : R.h1 = h) (hs : ∀ β : ℝ, 0 < β → R.b0 ≤ β → (β : WithTop ℝ) ≤ R.b1 → rho A P β a c ≤ s) :
      HighBy A P R a x b (byShare (h * s) (part R.b0 a x c))
  | both {l l' : ℝ} (h : HighBy A P R a x b l) (h' : HighBy A P R a x b l') : HighBy A P R a x b (min l l')

/-- **Theorem 36, part 1, the lower number.** -/
theorem low_holds (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0) (hh : 0 < h) (hβ : 0 < β)
    (hR : R.Holds h β) {l : ℝ} (hl : LowBy A P R a x b l) : l ≤ chanceAt A P h β a x b := by
  have a0 := hA.trans ha
  obtain ⟨⟨k1, k2⟩, k3, k4⟩ := id hR
  have m := chanceAt_mem hA hP ha hx hb hh hβ
  have pr := rho_pos hA hP hβ a0 hx
  induction hl with
  | zero => exact m.1.le
  | corner ha' hx' hb' => subst ha'; exact (between_corners hA hP hx hx' hb hb' h0 b0 hh hβ hR).1
  | @age r hr =>
    have k : gone (R.h0 * r) ≤ gone (h * rho A P β a x) := gone_mono ((mul_le_mul_of_nonneg_left (hr β hβ k3 k4) h0).trans (mul_le_mul_of_nonneg_right k1 pr.le))
    obtain ⟨α, hα, rfl⟩ := height_onto hA hP hh hβ
    rw [← given_by_height hA hP hα hβ a0 hx hb]
    rw [← hazard_by_height hA hP hα hβ a0 (a0.trans hx.le)] at k
    exact k.trans (gone_le_given hα hβ a0 hx hb)
  | @parts c r s hc hr hs =>
    subst hc
    have hb := WithTop.coe_lt_coe.mp hb
    have ps := rho_pos hA hP hβ a0 (hx.trans hb)
    rcases h0.eq_or_lt with e | h0'
    · rw [← e, zero_mul, gone_zero, zero_div]; exact m.1.le
    · refine le_trans ?_ (chance_rises hA hP ha hx (WithTop.coe_lt_coe.mpr hb) hβ.le h0 k1)
      rw [chanceAt_coe hA hP h0' hβ a0 (hx.trans hb)]
      have hs' := hs β hβ k3 k4
      refine (div_le_div_of_nonneg_right (gone_mono (mul_le_mul_of_nonneg_left (hr β hβ k3 k4) h0)) (gone_nonneg (mul_nonneg h0 (ps.le.trans hs')))).trans ?_
      exact rises_falls h0 pr.le le_rfl ps hs'
  | @share c s hc s0 hs =>
    subst hc
    have hb := WithTop.coe_lt_coe.mp hb
    have ps := rho_pos hA hP hβ a0 (hx.trans hb)
    have q := partTo_le (b1 := R.b1) a0 hx hb.le hβ k4
    have q1 := (part_mem a0 hx hb.le hβ).2
    rw [chanceAt_real]
    exact (byShare_mono_left (mul_nonneg h0 s0) ((mul_le_mul_of_nonneg_left (hs β hβ k3 k4) h0).trans (mul_le_mul_of_nonneg_right k1 ps.le)) ⟨q.2, q.1.trans q1⟩).trans
      (byShare_mono_right (mul_nonneg hh.le ps.le) q.1)
  | both _ _ ih ih' => exact max_le ih ih'

/-- **Theorem 36, part 1, the upper number.** -/
theorem high_holds (hA : 0 ≤ A) (hP : A < P) (ha : A ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0) (hh : 0 < h) (hβ : 0 < β)
    (hR : R.Holds h β) {u : ℝ} (hu : HighBy A P R a x b u) : chanceAt A P h β a x b ≤ u := by
  have a0 := hA.trans ha
  obtain ⟨⟨k1, k2⟩, k3, k4⟩ := id hR
  have m := chanceAt_mem hA hP ha hx hb hh hβ
  have pr := rho_pos hA hP hβ a0 hx
  induction hu with
  | one => exact m.2.le
  | corner ha' hx' hb' => subst ha'; exact (between_corners hA hP hx hx' hb hb' h0 b0 hh hβ hR).2
  | @age h1 r hb' e hr =>
    subst hb'
    rw [e] at k2
    have k2 := WithTop.coe_le_coe.mp k2
    exact gone_mono ((mul_le_mul_of_nonneg_right k2 pr.le).trans (mul_le_mul_of_nonneg_left (hr β hβ k3 k4) (hh.le.trans k2)))
  | @parts h1 c r s hc e s0 hr hs =>
    subst hc
    rw [e] at k2
    have k2 := WithTop.coe_le_coe.mp k2
    have hb := WithTop.coe_lt_coe.mp hb
    have h1' := hh.trans_le k2
    refine (chance_rises hA hP ha hx (WithTop.coe_lt_coe.mpr hb) hβ.le hh.le k2).trans ?_
    rw [chanceAt_coe hA hP h1' hβ a0 (hx.trans hb)]
    exact rises_falls h1'.le pr.le (hr β hβ k3 k4) s0 (hs β hβ k3 k4)
  | @share h1 c s hc e hs =>
    subst hc
    rw [e] at k2
    have k2 := WithTop.coe_le_coe.mp k2
    have hb := WithTop.coe_lt_coe.mp hb
    have h1' := hh.trans_le k2
    have ps := rho_pos hA hP hβ a0 (hx.trans hb)
    have hs' := hs β hβ k3 k4
    have q := part_mem' a0 hx hb.le b0
    rw [chanceAt_real]
    exact (byShare_mono_right (mul_nonneg hh.le ps.le) (part_falls a0 hx hb.le b0 k3)).trans
      (byShare_mono_left (mul_nonneg hh.le ps.le) ((mul_le_mul_of_nonneg_right k2 ps.le).trans (mul_le_mul_of_nonneg_left hs' h1'.le)) ⟨q.1.le, q.2⟩)
  | both _ _ ih ih' => exact le_min ih ih'

/-- Numbers between which `ρ` lies for `β` from `b0 > 0` to `b1`, from the two ends of that side alone. (For `σ` take the end for `v`.) It is the product of
`(v / P) ^ β`, of `1 - (u / v) ^ β`, and of one over `1 - (A / P) ^ β`, each of which rises or falls. -/
theorem rho_between {u v b0 b1 : ℝ} (hA : 0 ≤ A) (hP : A < P) (hu : 0 ≤ u) (hv : u < v) (h0 : 0 < b0) (hβ : b0 ≤ β) (hβ' : β ≤ b1) :
    min ((v / P) ^ b0) ((v / P) ^ b1) * (1 - (u / v) ^ b0) / (1 - (A / P) ^ b1) ≤ rho A P β u v ∧
      rho A P β u v ≤ max ((v / P) ^ b0) ((v / P) ^ b1) * (1 - (u / v) ^ b1) / (1 - (A / P) ^ b0) := by
  have pβ := h0.trans_le hβ
  have P0 := hA.trans_lt hP
  have v0 := hu.trans_lt hv
  have e : rho A P β u v = (v / P) ^ β * (1 - (u / v) ^ β) / (1 - (A / P) ^ β) := by
    rw [rho_of_pos pβ, div_rpow v0.le P0.le, div_rpow hu v0.le, div_rpow hA P0.le]
    have := (rpow_pos_of_pos v0 β).ne'
    have := (rpow_pos_of_pos P0 β).ne'
    have := (pow_pos_sub hA hP pβ).ne'
    have h3 : 1 - A ^ β / P ^ β = (P ^ β - A ^ β) / P ^ β := by field_simp
    rw [h3]
    field_simp
  have falls : ∀ {y s t : ℝ}, 0 ≤ y → y < 1 → 0 < s → s ≤ t → y ^ t ≤ y ^ s := fun {y s t} hy hy1 hs hst => by
    rcases hy.eq_or_lt with rfl | hy
    · rw [zero_rpow hs.ne', zero_rpow (hs.trans_le hst).ne']
    · exact rpow_le_rpow_of_exponent_ge hy hy1.le hst
  have below : ∀ {y s : ℝ}, 0 ≤ y → y < 1 → 0 < s → 0 < 1 - y ^ s := fun hy hy1 hs => sub_pos.mpr (rpow_lt_one hy hy1 hs)
  have a1 : 0 ≤ A / P := div_nonneg hA P0.le
  have a2 : A / P < 1 := (div_lt_one P0).mpr hP
  have u1 : 0 ≤ u / v := div_nonneg hu v0.le
  have u2 : u / v < 1 := (div_lt_one v0).mpr hv
  have vp : 0 < v / P := div_pos v0 P0
  have pb1 := pβ.trans_le hβ'
  have mid : min ((v / P) ^ b0) ((v / P) ^ b1) ≤ (v / P) ^ β ∧ (v / P) ^ β ≤ max ((v / P) ^ b0) ((v / P) ^ b1) := by
    rcases le_total (v / P) 1 with h | h
    · exact ⟨(min_le_right _ _).trans (rpow_le_rpow_of_exponent_ge vp h hβ'), (rpow_le_rpow_of_exponent_ge vp h hβ).trans (le_max_left _ _)⟩
    · exact ⟨(min_le_left _ _).trans (rpow_le_rpow_of_exponent_le h hβ), (rpow_le_rpow_of_exponent_le h hβ').trans (le_max_right _ _)⟩
  rw [e]
  constructor
  · exact div_le_div₀ (mul_nonneg (rpow_pos_of_pos vp _).le (below u1 u2 pβ).le)
      (mul_le_mul mid.1 (sub_le_sub_left (falls u1 u2 h0 hβ) 1) (below u1 u2 h0).le (rpow_pos_of_pos vp _).le) (below a1 a2 pβ) (sub_le_sub_left (falls a1 a2 pβ hβ') 1)
  · have big := (rpow_pos_of_pos vp β).le.trans mid.2
    exact div_le_div₀ (mul_nonneg big (below u1 u2 pb1).le) (mul_le_mul mid.2 (sub_le_sub_left (falls u1 u2 pβ hβ') 1) (below u1 u2 pβ).le big) (below a1 a2 h0)
      (sub_le_sub_left (falls a1 a2 h0 hβ) 1)

/-- **For a window that starts later the corners do not bound the chance.** The first start is 1 and the last age 10, and a unit of another group has the age 6 in the
window from 4 on. At every `h` its chance with `β = 1` is above those with `β = 0` and with `β = 2`. -/
theorem corners_do_not_bound (hh : 0 < h) : chanceAt 1 10 h 0 4 6 ⊤ < chanceAt 1 10 h 1 4 6 ⊤ ∧ chanceAt 1 10 h 2 4 6 ⊤ < chanceAt 1 10 h 1 4 6 ⊤ := by
  have up : ∀ {s t : ℝ}, s < t → gone (h * s) < gone (h * t) := fun {s t} k => by
    rw [gone, gone]; linarith [exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left k hh))]
  have e1 : rho 1 10 1 4 6 = 2 / 9 := by rw [rho_of_pos one_pos]; norm_num
  have e2 : rho 1 10 2 4 6 = 20 / 99 := by rw [rho_of_pos two_pos]; norm_num
  have e0 : rho 1 10 0 4 6 < 2 / 9 := by
    rw [rho, ite_eq_left rfl, ite_eq_right one_ne_zero, div_one, div_lt_iff₀ (log_pos (by norm_num))]
    have k : log ((6 / 4 : ℝ) ^ 9) < log (10 ^ 2) := log_lt_log (by norm_num) (by norm_num)
    rw [log_pow, log_pow] at k
    push_cast at k; linarith
  simp only [chanceAt_top]
  exact ⟨up (by rw [e1]; exact e0), up (by rw [e1, e2]; norm_num)⟩

end Corners

/-! ## Steep laws: rectangles of `(α, β)`

Where `β` is large and `h` above 1 the chance at an age between two steps from 0 to 1 within a short way of `α`, and no number of `h` shows where. There the place `α`,
the page's `m`, takes the place of `h`. -/

/-- A rectangle of `(α, β)`: `α` from `a0` to `a1` and `β` from `b0` to `b1`. The lower ends can be 0, and `b1` infinite. -/
structure Steep where
  a0 : ℝ
  a1 : ℝ
  b0 : ℝ
  b1 : WithTop ℝ

/-- The rectangle holds the Weibull `(α, β)`. -/
def Steep.Holds (R : Steep) (α β : ℝ) : Prop := (R.a0 ≤ α ∧ α ≤ R.a1) ∧ R.b0 ≤ β ∧ (β : WithTop ℝ) ≤ R.b1

/-- The least that the cumulative hazard `(y / α) ^ β` can be over the rectangle. -/
noncomputable def hazLow (R : Steep) (y : ℝ) : ℝ :=
  if R.a1 ≤ y then (y / R.a1) ^ R.b0 else match R.b1 with
    | ⊤ => 0
    | (β : ℝ) => (y / R.a1) ^ β

/-- The most that it can be, which may be infinite. -/
noncomputable def hazHigh (R : Steep) (y : ℝ) : WithTop ℝ :=
  if y ≤ R.a0 then ((y / R.a0) ^ R.b0 : ℝ) else if R.a0 = 0 then ⊤ else match R.b1 with
    | ⊤ => ⊤
    | (β : ℝ) => ((y / R.a0) ^ β : ℝ)

/-- `1 - (u / v) ^ b1`, and 1 for an infinite `b1`. -/
noncomputable def restTo (b1 : WithTop ℝ) (u v : ℝ) : ℝ :=
  match b1 with
  | ⊤ => 1
  | (β : ℝ) => 1 - (u / v) ^ β

/-- The least that the hazard between the ages `u` and `v`, `H v (1 - (u / v) ^ β)`, can be. -/
noncomputable def betLow (R : Steep) (u v : ℝ) : ℝ := hazLow R v * (1 - (u / v) ^ R.b0)

/-- The most that it can be. -/
noncomputable def betHigh (R : Steep) (u v : ℝ) : WithTop ℝ :=
  match hazHigh R v with
  | ⊤ => ⊤
  | (H : ℝ) => (H * restTo R.b1 u v : ℝ)

/-- The chance of a failure by the hazard `D` up to the age and `C` from there to the end of the window, which may be infinite. -/
noncomputable def byRest (D : ℝ) : WithTop ℝ → ℝ
  | ⊤ => gone D
  | (C : ℝ) => gone D / gone (D + C)

/-- The number below the chance over a steep rectangle: by the hazards up to the age and after it, or by the hazard of the window and the share of it, whichever is
greater. -/
noncomputable def steepLow (R : Steep) (a x : ℝ) : WithTop ℝ → ℝ
  | ⊤ => gone (betLow R a x)
  | (b : ℝ) => max (byRest (betLow R a x) (betHigh R x b)) (byShare (betLow R a b) (partTo R.b1 a x b))

/-- The number above it: 1 where a hazard has no bound. -/
noncomputable def steepHigh (R : Steep) (a x : ℝ) (b : WithTop ℝ) : ℝ :=
  match b with
  | ⊤ => match betHigh R a x with
    | ⊤ => 1
    | (D : ℝ) => gone D
  | (b : ℝ) => min (match betHigh R a x with | ⊤ => 1 | (D : ℝ) => byRest D (betLow R x b)) (match betHigh R a b with | ⊤ => 1 | (E : ℝ) => byShare E (part R.b0 a x b))

section SteepLaws

variable {R : Steep} {α β a x : ℝ} {b : WithTop ℝ}

lemma hazLow_le (b0 : 0 ≤ R.b0) (hα : 0 < α) (hR : R.Holds α β) {y : ℝ} (hy : 0 < y) : hazLow R y ≤ (y / α) ^ β ∧ 0 ≤ hazLow R y := by
  obtain ⟨⟨-, k2⟩, k3, k4⟩ := hR
  have p1 : 0 < R.a1 := hα.trans_le k2
  have q := div_pos hy p1
  have hβ := b0.trans k3
  have up : (y / R.a1) ^ β ≤ (y / α) ^ β := rpow_le_rpow q.le (div_le_div_of_nonneg_left hy.le hα k2) hβ
  rw [hazLow]
  split_ifs with h
  · exact ⟨(rpow_le_rpow_of_exponent_le ((one_le_div p1).mpr h) k3).trans up, rpow_nonneg q.le _⟩
  · generalize R.b1 = b1 at k4
    induction b1 using WithTop.recTopCoe with
    | top => exact ⟨rpow_nonneg (div_pos hy hα).le _, le_rfl⟩
    | coe b1 =>
      exact ⟨(rpow_le_rpow_of_exponent_ge q ((div_le_one p1).mpr (not_le.mp h).le) (WithTop.coe_le_coe.mp k4)).trans up, rpow_nonneg q.le _⟩

lemma le_hazHigh (a0 : 0 ≤ R.a0) (b0 : 0 ≤ R.b0) (hα : 0 < α) (hR : R.Holds α β) {y : ℝ} (hy : 0 < y) : (((y / α) ^ β : ℝ) : WithTop ℝ) ≤ hazHigh R y := by
  obtain ⟨⟨k1, -⟩, k3, k4⟩ := hR
  have hβ := b0.trans k3
  rw [hazHigh]
  split_ifs with h h'
  · have p0 := hy.trans_le h
    refine WithTop.coe_le_coe.mpr ((rpow_le_rpow (div_pos hy hα).le (div_le_div_of_nonneg_left hy.le p0 k1) hβ).trans ?_)
    exact rpow_le_rpow_of_exponent_ge (div_pos hy p0) ((div_le_one p0).mpr h) k3
  · exact le_top
  · have p0 := lt_of_le_of_ne a0 (Ne.symm h')
    generalize R.b1 = b1 at k4
    induction b1 using WithTop.recTopCoe with
    | top => exact le_top
    | coe b1 =>
      refine WithTop.coe_le_coe.mpr ((rpow_le_rpow (div_pos hy hα).le (div_le_div_of_nonneg_left hy.le p0 k1) hβ).trans ?_)
      exact rpow_le_rpow_of_exponent_le ((one_le_div p0).mpr (not_le.mp h).le) (WithTop.coe_le_coe.mp k4)

lemma pow_falls {y s t : ℝ} (hy : 0 ≤ y) (hy1 : y ≤ 1) (hs : 0 ≤ s) (hst : s ≤ t) : y ^ t ≤ y ^ s := by
  rcases hy.eq_or_lt with rfl | hy
  · rcases hs.eq_or_lt with rfl | hs
    · rw [rpow_zero]; exact rpow_le_one le_rfl zero_le_one hst
    · rw [zero_rpow hs.ne', zero_rpow (hs.trans_le hst).ne']
  · exact rpow_le_rpow_of_exponent_ge hy hy1 hst

lemma betLow_le (b0 : 0 ≤ R.b0) (hα : 0 < α) (hR : R.Holds α β) {u v : ℝ} (hu : 0 ≤ u) (hv : u < v) : betLow R u v ≤ (v / α) ^ β - (u / α) ^ β ∧ 0 ≤ betLow R u v := by
  have v0 := hu.trans_lt hv
  obtain ⟨k1, k2⟩ := hazLow_le b0 hα hR v0
  have r0 := div_nonneg hu v0.le
  have r1 := ((div_lt_one v0).mpr hv).le
  have f : 0 ≤ 1 - (u / v) ^ R.b0 := sub_nonneg.mpr (rpow_le_one r0 r1 b0)
  rw [hazard_split v0 hα hu, betLow]
  exact ⟨mul_le_mul k1 (sub_le_sub_left (pow_falls r0 r1 b0 hR.2.1) 1) f (rpow_nonneg (div_pos v0 hα).le _), mul_nonneg k2 f⟩

lemma le_betHigh (a0 : 0 ≤ R.a0) (b0 : 0 ≤ R.b0) (hα : 0 < α) (hR : R.Holds α β) {u v : ℝ} (hu : 0 ≤ u) (hv : u < v) :
    (((v / α) ^ β - (u / α) ^ β : ℝ) : WithTop ℝ) ≤ betHigh R u v := by
  have v0 := hu.trans_lt hv
  have k := le_hazHigh a0 b0 hα hR v0
  have r0 := div_nonneg hu v0.le
  have r1 := ((div_lt_one v0).mpr hv).le
  have hβ := b0.trans hR.2.1
  have f : 1 - (u / v) ^ β ≤ restTo R.b1 u v := by
    have k4 := hR.2.2
    generalize R.b1 = b1 at k4
    induction b1 using WithTop.recTopCoe with
    | top => exact sub_le_self _ (rpow_nonneg r0 _)
    | coe b1 => exact sub_le_sub_left (pow_falls r0 r1 hβ (WithTop.coe_le_coe.mp k4)) 1
  rw [hazard_split v0 hα hu, betHigh]
  generalize hazHigh R v = H at k
  induction H using WithTop.recTopCoe with
  | top => exact le_top
  | coe H =>
    have k := WithTop.coe_le_coe.mp k
    have h0 := rpow_nonneg (div_pos v0 hα).le β
    exact WithTop.coe_le_coe.mpr (mul_le_mul k f (sub_nonneg.mpr (rpow_le_one r0 r1 hβ)) (h0.trans k))

/-- The chance rises with the hazard up to the age and falls as that after it rises. -/
theorem byRest_rises {D D' C C' : ℝ} (h0 : 0 ≤ D) (hD : D ≤ D') (hD' : 0 < D') (c0 : 0 ≤ C') (hC : C' ≤ C) : byRest D C ≤ byRest D' C' := by
  change gone D / gone (D + C) ≤ gone D' / gone (D' + C')
  rcases h0.eq_or_lt with rfl | h0
  · rw [gone_zero, zero_div]; exact div_nonneg (gone_nonneg hD'.le) (gone_nonneg (add_nonneg hD'.le c0))
  · rw [div_le_div_iff₀ (gone_pos (by linarith)) (gone_pos (by linarith))]
    have e : ∀ s t, exp (-(s + t)) = exp (-s) * exp (-t) := fun s t => by rw [← exp_add]; congr 1; ring
    simp only [gone, e]
    have k1 := exp_le_exp.mpr (neg_le_neg hD)
    have k2 := exp_le_exp.mpr (neg_le_neg hC)
    have k3 := exp_le_one_iff.mpr (neg_nonpos.mpr c0)
    have k4 := exp_le_one_iff.mpr (neg_nonpos.mpr hD'.le)
    have k5 := exp_pos (-D)
    nlinarith [mul_nonneg (sub_nonneg.mpr k1) (sub_nonneg.mpr k3), mul_nonneg (mul_nonneg k5.le (sub_nonneg.mpr k2)) (sub_nonneg.mpr k4)]

/-- **The chance over a steep rectangle** lies between the two numbers that are worked out from its corners. -/
theorem steep_holds (a0 : 0 ≤ R.a0) (b0 : 0 ≤ R.b0) (hα : 0 < α) (hβ : 0 < β) (hR : R.Holds α β) (ha : 0 ≤ a) (hx : a < x) (hb : (x : WithTop ℝ) < b) :
    steepLow R a x b ≤ given α β a x b ∧ given α β a x b ≤ steepHigh R a x b := by
  have m := given_mem hα hβ ha hx hb
  have D0 := hazard_pos hα hβ ha hx
  obtain ⟨l1, l2⟩ := betLow_le b0 hα hR ha hx
  have h1 := le_betHigh a0 b0 hα hR ha hx
  induction b using WithTop.recTopCoe with
  | top =>
    rw [given_top]
    refine ⟨gone_mono l1, ?_⟩
    change _ ≤ (match betHigh R a x with | ⊤ => 1 | (D : ℝ) => gone D)
    generalize betHigh R a x = D at h1
    induction D using WithTop.recTopCoe with
    | top => exact (gone_lt_one _).le
    | coe D => exact gone_mono (WithTop.coe_le_coe.mp h1)
  | coe b =>
    have hb' := WithTop.coe_lt_coe.mp hb
    have x0 := ha.trans hx.le
    have C0 := hazard_pos hα hβ x0 hb'
    have E0 := hazard_pos hα hβ ha (hx.trans hb')
    obtain ⟨l3, l4⟩ := betLow_le b0 hα hR x0 hb'
    obtain ⟨l5, l6⟩ := betLow_le b0 hα hR ha (hx.trans hb')
    have h2 := le_betHigh a0 b0 hα hR x0 hb'
    have h3 := le_betHigh a0 b0 hα hR ha (hx.trans hb')
    have q := partTo_le (b1 := R.b1) ha hx hb'.le hβ hR.2.2
    have q1 := (part_mem ha hx hb'.le hβ).2
    have e1 : given α β a x b = byRest ((x / α) ^ β - (a / α) ^ β) (((b / α) ^ β - (x / α) ^ β : ℝ) : WithTop ℝ) := by
      rw [given_coe]; change _ = gone _ / gone _; congr 2; ring
    have e2 : given α β a x b = byShare ((b / α) ^ β - (a / α) ^ β) (part β a x b) := by
      rw [given_coe, byShare_of_pos E0, part_of_pos hβ, hazard_eq hα ha x0, hazard_eq hα ha (x0.trans hb'.le)]
      have := (pow_pos_sub ha (hx.trans hb') hβ).ne'
      congr 2; field_simp
    constructor
    · refine max_le ?_ ?_
      · generalize betHigh R x b = C at h2
        induction C using WithTop.recTopCoe with
        | top => exact (gone_mono l1).trans (gone_le_given hα hβ ha hx hb)
        | coe C => rw [e1]; exact byRest_rises l2 l1 D0 C0.le (WithTop.coe_le_coe.mp h2)
      · rw [e2]
        exact (byShare_mono_left l6 l5 ⟨q.2, q.1.trans q1⟩).trans (byShare_mono_right E0.le q.1)
    · refine le_min ?_ ?_
      · generalize betHigh R a x = D at h1
        induction D using WithTop.recTopCoe with
        | top => exact m.2.le
        | coe D =>
          have h1 := WithTop.coe_le_coe.mp h1
          rw [e1]; exact byRest_rises D0.le h1 (D0.trans_le h1) l4 l3
      · generalize betHigh R a b = E at h3
        induction E using WithTop.recTopCoe with
        | top => exact m.2.le
        | coe E =>
          have h3 := WithTop.coe_le_coe.mp h3
          have q0 := part_mem' ha hx hb'.le b0
          rw [e2]
          exact (byShare_mono_right E0.le (part_falls ha hx hb'.le b0 hR.2.1)).trans (byShare_mono_left E0.le h3 ⟨q0.1.le, q0.2⟩)

end SteepLaws

/-! ## The bound of the sum of squares -/

section Sum

variable {ι : Type*} [Fintype ι] {w p a x : ι → ℝ} {b : ι → WithTop ℝ} {A P h β : ℝ} {R : Rect}

/-- `Σ w i max (0, l i - p i, p i - u i) ^ 2`, from numbers `l i` and `u i` between which the chances lie. -/
noncomputable def rangeBound (w p l u : ι → ℝ) : ℝ := ∑ i, w i * max 0 (max (l i - p i) (p i - u i)) ^ 2

/-- Chances between `l i` and `u i` have at least this sum of squares. -/
theorem range_bound (hw : ∀ i, 0 < w i) {l u F : ι → ℝ} (h : ∀ i, l i ≤ F i ∧ F i ≤ u i) : rangeBound w p l u ≤ off w p F := by
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hw i).le
  rw [← sq_abs (F i - p i)]
  refine pow_le_pow_left₀ (le_max_left _ _) (max_le (abs_nonneg _) (max_le ?_ ?_)) 2
  · exact (sub_le_sub_right (h i).1 _).trans (le_abs_self _)
  · rw [abs_sub_comm]; exact (sub_le_sub_left (h i).2 _).trans (le_abs_self _)

/-- `S` over the plane of `(h, β)`. -/
noncomputable def squaresAt (w p a x : ι → ℝ) (b : ι → WithTop ℝ) (A P h β : ℝ) : ℝ := ∑ i, w i * (chanceAt A P h β (a i) (x i) (b i) - p i) ^ 2

/-- `S` of a Weibull is that at its `(h, β)`. -/
theorem squares_by_height {α : ℝ} (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (hα : 0 < α) (hβ : 0 < β) :
    squares w p a x b α β = squaresAt w p a x b A P (height A P α β) β :=
  Finset.sum_congr rfl fun i _ => by rw [given_by_height hA hP hα hβ (hs.start i) (hs.after i) (hs.before i)]

/-- **Theorem 36, part 1, for one window.** All windows start at `A` and end at the last age `P` or later. Over a rectangle of `(h, β)` the sum of squares is at least
that of how far the plotted chances are outside the chances of its two corners. -/
theorem corner_bound (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, a i = A) (hx : ∀ i, x i ≤ P) (hb : ∀ i, (P : WithTop ℝ) ≤ b i) (h0 : 0 ≤ R.h0)
    (b0 : 0 ≤ R.b0) (hh : 0 < h) (hβ : 0 < β) (hR : R.Holds h β) :
    rangeBound w p (fun i => lowCorner A P R (a i) (x i) (b i)) (fun i => highCorner A P R (a i) (x i) (b i)) ≤ squaresAt w p a x b A P h β :=
  range_bound hs.weight (F := fun i => chanceAt A P h β (a i) (x i) (b i)) fun i => by
    have k := hs.after i
    rw [ha i] at k ⊢
    exact between_corners hA hP k (hx i) (hs.before i) (hb i) h0 b0 hh hβ hR

/-- **Theorem 36, part 1, for any windows**, which all start at `A` or later: the same with numbers `l i` and `u i` that are worked out in one of the ways of `LowBy`
and `HighBy`. -/
theorem cell_bound (hs : Points w p a x b) (hA : 0 ≤ A) (hP : A < P) (ha : ∀ i, A ≤ a i) (h0 : 0 ≤ R.h0) (b0 : 0 ≤ R.b0) {l u : ι → ℝ}
    (hl : ∀ i, LowBy A P R (a i) (x i) (b i) (l i)) (hu : ∀ i, HighBy A P R (a i) (x i) (b i) (u i)) (hh : 0 < h) (hβ : 0 < β) (hR : R.Holds h β) :
    rangeBound w p l u ≤ squaresAt w p a x b A P h β :=
  range_bound hs.weight (F := fun i => chanceAt A P h β (a i) (x i) (b i)) fun i =>
    ⟨low_holds hA hP (ha i) (hs.after i) (hs.before i) h0 b0 hh hβ hR (hl i), high_holds hA hP (ha i) (hs.after i) (hs.before i) h0 b0 hh hβ hR (hu i)⟩

/-- **The same over a steep rectangle** of `(α, β)`. -/
theorem steep_bound {R : Steep} {α : ℝ} (hs : Points w p a x b) (a0 : 0 ≤ R.a0) (b0 : 0 ≤ R.b0) (hα : 0 < α) (hβ : 0 < β) (hR : R.Holds α β) :
    rangeBound w p (fun i => steepLow R (a i) (x i) (b i)) (fun i => steepHigh R (a i) (x i) (b i)) ≤ squares w p a x b α β :=
  range_bound hs.weight (F := fun i => given α β (a i) (x i) (b i)) fun i => steep_holds a0 b0 hα hβ hR (hs.start i) (hs.after i) (hs.before i)

end Sum

end Surpyval.MeasureWindowCorners

#print axioms Surpyval.MeasureWindowCorners.given_by_height
#print axioms Surpyval.MeasureWindowCorners.height_onto
#print axioms Surpyval.MeasureWindowCorners.chance_rises
#print axioms Surpyval.MeasureWindowCorners.chance_falls
#print axioms Surpyval.MeasureWindowCorners.byShare_mono_left
#print axioms Surpyval.MeasureWindowCorners.byShare_mono_right
#print axioms Surpyval.MeasureWindowCorners.part_falls
#print axioms Surpyval.MeasureWindowCorners.rises_falls
#print axioms Surpyval.MeasureWindowCorners.between_corners
#print axioms Surpyval.MeasureWindowCorners.rho_between
#print axioms Surpyval.MeasureWindowCorners.corners_do_not_bound
#print axioms Surpyval.MeasureWindowCorners.low_holds
#print axioms Surpyval.MeasureWindowCorners.high_holds
#print axioms Surpyval.MeasureWindowCorners.steep_holds
#print axioms Surpyval.MeasureWindowCorners.corner_bound
#print axioms Surpyval.MeasureWindowCorners.cell_bound
#print axioms Surpyval.MeasureWindowCorners.steep_bound
