import SurpyvalProofs.MeasureOffsetWindowSquaresFloor

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: a point that the offset reaches within a cell

Theorem 47, parts 3 and 4, of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows").

* `hazard_is_power`: `e = ζ ^ β` with `ζ = (1 - s u)⁺ / (1 - s v)` and `β = λ / s`. For `λ = 0` only where the age is not reached, as `0 ^ 0` is not 0.
* `power_slope_rate` and `power_slope_place`: its slopes in `c` and in `s`, in each kind of cell.
* `power_log_falls`, `power_log_hump`, `power_falls`: how `ζ ^ β log (1 / ζ)` and `ζ ^ (β - 1)` go.
* `chance_slope_height`, `chance_slope_open`, `chance_slope_end`: the slopes of the chance of such a point, by `h` and by another number. `loose_slopes`: for the points and the cells of the page, by `c` and by `s`.
The two numbers between which they lie are in `MeasureOffsetWindowSquaresNumbers.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

open MeasureOffsetSquares (N N_closed)
open MeasureWindowSquares (gone gone_pos)
open MeasureWindowKappa

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Part 3 -/

/-- `ζ = (1 - s u)⁺ / (1 - s v)`. -/
noncomputable def zeta (v u s : ℝ) : ℝ := max 0 (1 - s * u) / (1 - s * v)

section Power

variable {v u l s c : ℝ}

lemma zeta_in (hu : s * u < 1) : zeta v u s = (1 - s * u) / (1 - s * v) := by rw [zeta, max_eq_right (by linarith)]
lemma zeta_pos (hv : s * v < 1) (hu : s * u < 1) : 0 < zeta v u s := by rw [zeta_in hu]; exact div_pos (by linarith) (by linarith)

/-- A place after the pivot's has a `ζ` of no more than 1. -/
lemma zeta_mem (s0 : 0 ≤ s) (hv : s * v < 1) (h : v ≤ u) : zeta v u s ∈ Icc (0 : ℝ) 1 := by
  have p : 0 < 1 - s * v := by linarith
  refine ⟨div_nonneg (le_max_left _ _) p.le, (div_le_one p).mpr (max_le p.le ?_)⟩
  have := mul_le_mul_of_nonneg_left h s0; linarith

/-- **Theorem 47, part 3, the formula.** `e = ζ ^ β` with `β = λ / s`. -/
theorem hazard_is_power (s0 : 0 < s) (hv : s * v < 1) (hl : l = 0 → s * u < 1) : hazardAt v u l s = zeta v u s ^ (l / s) := by
  rcases lt_or_ge (s * u) 1 with hu | hu
  · rw [hazardAt_in hu, rpow_def_of_pos (zeta_pos hv hu), zeta_in hu, N_closed s0.ne' hv hu, ← inv_div (1 - s * v), log_inv]
    congr 1; ring
  · have l0 : l ≠ 0 := fun e => absurd (hl e) (not_lt.mpr hu)
    rw [hazardAt_out hu, zeta, max_eq_left (by linarith), zero_div, zero_rpow (div_ne_zero l0 s0.ne')]

/-- And at `λ = 0` with the age reached the two differ: `e` is 0, and `0 ^ 0` is 1. (Such a point is in `Z`.) -/
theorem power_at_zero (hu : 1 ≤ s * u) : hazardAt v u 0 s = 0 ∧ zeta v u s ^ ((0 : ℝ) / s) = 1 := ⟨hazardAt_out hu, by rw [zero_div, rpow_zero]⟩

/-- `dζ / ds = -(u - v) / (1 - s v)²`. -/
lemma zeta_slope (hv : s * v < 1) (hu : s * u < 1) : HasDerivAt (zeta v u) (-((u - v) / (1 - s * v) ^ 2)) s := by
  have p : 1 - s * v ≠ 0 := by linarith
  have d : HasDerivAt (fun s => (1 - s * u) / (1 - s * v)) (-((u - v) / (1 - s * v) ^ 2)) s := by
    refine ((((hasDerivAt_id s).mul_const u).const_sub 1).div (((hasDerivAt_id s).mul_const v).const_sub 1) p).congr_deriv ?_
    simp only [id]; field_simp; ring
  refine d.congr_of_eventuallyEq ?_
  filter_upwards [(isOpen_lt (by fun_prop) continuous_const : IsOpen {r : ℝ | r * u < 1}).mem_nhds hu] with r hr using zeta_in hr

/-- **Theorem 47, part 3, the slope in `c`**: `ζ ^ β log (1 / ζ)` in a slow cell, and `-ζ ^ β log (1 / ζ) / s` in another. -/
theorem power_slope_rate (κ : Kind) (s0 : 0 < s) (hv : s * v < 1) (hu : s * u < 1) :
    HasDerivAt (fun c => hazardAt v u (κ.rate c s) s)
      (if κ = .slow then zeta v u s ^ (κ.rate c s / s) * log (1 / zeta v u s) else -(zeta v u s ^ (κ.rate c s / s) * log (1 / zeta v u s) / s)) c := by
  have z := zeta_pos hv hu
  have e : (fun c => hazardAt v u (κ.rate c s) s) = fun c => zeta v u s ^ (κ.rate c s / s) := by ext c; exact hazard_is_power s0 hv fun _ => hu
  have lg : log (1 / zeta v u s) = -log (zeta v u s) := by rw [one_div, log_inv]
  rw [e, lg]
  have go : ∀ {d : ℝ}, HasDerivAt (fun c => κ.rate c s) d c → HasDerivAt (fun c => zeta v u s ^ (κ.rate c s / s)) (zeta v u s ^ (κ.rate c s / s) * log (zeta v u s) * (d / s)) c :=
    fun {d} hd => ((hd.div_const s).const_rpow z).congr_deriv (by ring)
  cases κ with
  | fast => exact (go ((hasDerivAt_id c).add_const s)).congr_deriv (by simp; ring)
  | slow => exact (go (((hasDerivAt_id c).const_sub 1).mul_const s)).congr_deriv (by simp; field_simp)
  | passed => exact (go (hasDerivAt_id c)).congr_deriv (by simp; ring)

/-- **Theorem 47, part 3, the slope in `s`**: `-β ζ ^ (β - 1) (u - v) / (1 - s v)²`, with `c / s² ζ ^ β log (1 / ζ)` more if the cell is not slow. -/
theorem power_slope_place (κ : Kind) (s0 : 0 < s) (hv : s * v < 1) (hu : s * u < 1) :
    HasDerivAt (fun s => hazardAt v u (κ.rate c s) s)
      (-(κ.rate c s / s * zeta v u s ^ (κ.rate c s / s - 1) * ((u - v) / (1 - s * v) ^ 2)) +
        if κ = .slow then 0 else c / s ^ 2 * (zeta v u s ^ (κ.rate c s / s) * log (1 / zeta v u s))) s := by
  have z := zeta_pos hv hu
  have lg : log (1 / zeta v u s) = -log (zeta v u s) := by rw [one_div, log_inv]
  rw [lg]
  have near : (fun s => hazardAt v u (κ.rate c s) s) =ᶠ[𝓝 s] fun s => zeta v u s ^ (κ.rate c s / s) := by
    have o : ∀ y : ℝ, IsOpen {r : ℝ | r * y < 1} := fun y => isOpen_lt (by fun_prop) continuous_const
    filter_upwards [(o v).mem_nhds hv, (o u).mem_nhds hu, lt_mem_nhds s0] with r h1 h2 h3 using hazard_is_power h3 h1 fun _ => h2
  refine HasDerivAt.congr_of_eventuallyEq ?_ near
  have go : ∀ {d : ℝ}, HasDerivAt (fun s => κ.rate c s / s) d s → HasDerivAt (fun s => zeta v u s ^ (κ.rate c s / s))
      (-(κ.rate c s / s * zeta v u s ^ (κ.rate c s / s - 1) * ((u - v) / (1 - s * v) ^ 2)) + d * (zeta v u s ^ (κ.rate c s / s) * log (zeta v u s))) s :=
    fun {d} hd => ((zeta_slope hv hu).rpow hd z).congr_deriv (by ring)
  have n := s0.ne'
  have share_ : ∀ a : ℝ, HasDerivAt (fun s => (c + a * s) / s) (-(c / s ^ 2)) s := fun a =>
    ((((hasDerivAt_id s).const_mul a).const_add c).div (hasDerivAt_id s) n).congr_deriv (by simp only [id]; field_simp; ring)
  cases κ with
  | fast => exact (go (by simpa [Kind.rate] using share_ 1)).congr_deriv (by simp)
  | slow =>
    refine (go (d := 0) ((hasDerivAt_const s (1 - c)).congr_of_eventuallyEq ?_)).congr_deriv (by simp)
    filter_upwards [lt_mem_nhds s0] with r hr
    simp only [Kind.rate]; field_simp [ne_of_gt hr]
  | passed => exact (go (by simpa [Kind.rate] using share_ 0)).congr_deriv (by simp)

/-- **`ζ ^ β log (1 / ζ)` falls as `β` rises.** -/
theorem power_log_falls {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) : Antitone fun β : ℝ => t ^ β * log (1 / t) := fun β β' h => by
  rcases ht.1.eq_or_lt with rfl | t0
  · simp
  · exact mul_le_mul_of_nonneg_right (rpow_le_rpow_of_exponent_ge t0 ht.2 h) (log_nonneg ((one_le_div t0).mpr ht.2))

/-- **`ζ ^ (β - 1)` falls as `β` rises.** -/
theorem power_falls {t : ℝ} (h0 : 0 < t) (h1 : t ≤ 1) : Antitone fun β : ℝ => t ^ (β - 1) := fun _ _ h => rpow_le_rpow_of_exponent_ge h0 h1 (sub_le_sub_right h 1)

/-- **As a function of `ζ` it rises up to `ζ = exp (-1 / β)`, where it is `1 / (e β)`, and then falls** (`β > 0`). -/
theorem power_log_hump {β : ℝ} (hβ : 0 < β) :
    StrictMonoOn (fun t : ℝ => t ^ β * log (1 / t)) (Icc 0 (exp (-(1 / β)))) ∧ StrictAntiOn (fun t : ℝ => t ^ β * log (1 / t)) (Icc (exp (-(1 / β))) 1) ∧
      exp (-(1 / β)) ^ β * log (1 / exp (-(1 / β))) = 1 / (exp 1 * β) := by
  have d : ∀ t : ℝ, 0 < t → HasDerivAt (fun t : ℝ => t ^ β * log (1 / t)) (t ^ (β - 1) * (β * log (1 / t) - 1)) t := fun t ht => by
    have a := ((hasDerivAt_id t).rpow_const (p := β) (Or.inl ht.ne')).mul (hasDerivAt_log ht.ne').neg
    refine HasDerivAt.congr_of_eventuallyEq (f := fun t : ℝ => t ^ β * -log t) (a.congr_deriv ?_) (Eventually.of_forall fun r => by simp)
    have : t ^ β = t ^ (β - 1) * t := by rw [← rpow_add_one ht.ne', sub_add_cancel]
    simp only [id, one_div, log_inv, this, Pi.neg_apply]; field_simp; ring
  have small : exp (-(1 / β)) < 1 := exp_lt_one_iff.mpr (by have := one_div_pos.mpr hβ; linarith)
  have up : StrictMonoOn (fun t : ℝ => t ^ β * log (1 / t)) (Ioc 0 (exp (-(1 / β)))) := by
    refine strictMonoOn_of_deriv_pos (convex_Ioc _ _) (fun t ht => (d t ht.1).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Ioc] at ht
    rw [(d t ht.1).deriv]
    refine mul_pos (rpow_pos_of_pos ht.1 _) ?_
    have : log t < -(1 / β) := by rw [← log_exp (-(1 / β))]; exact log_lt_log ht.1 ht.2
    have := mul_lt_mul_of_pos_left this hβ
    rw [one_div, log_inv]; field_simp at this; linarith
  refine ⟨fun x hx y hy h => ?_, ?_, ?_⟩
  · rcases hx.1.eq_or_lt with rfl | x0
    · simp only [zero_rpow hβ.ne', zero_mul]
      exact mul_pos (rpow_pos_of_pos h _) (log_pos ((one_lt_div h).mpr (hy.2.trans_lt small)))
    · exact up ⟨x0, hx.2⟩ ⟨x0.trans h, hy.2⟩ h
  · refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (fun t ht => (d t ((exp_pos _).trans_le ht.1)).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Icc] at ht
    have t0 := (exp_pos _).trans ht.1
    rw [(d t t0).deriv]
    refine mul_neg_of_pos_of_neg (rpow_pos_of_pos t0 _) ?_
    have : -(1 / β) < log t := by rw [← log_exp (-(1 / β))]; exact log_lt_log (exp_pos _) ht.1
    have := mul_lt_mul_of_pos_left this hβ
    rw [one_div, log_inv]; field_simp at this; linarith
  · rw [one_div (exp _), log_inv, log_exp, neg_neg, ← exp_mul]
    have : -(1 / β) * β = -1 := by field_simp
    rw [this, exp_neg]; field_simp

end Power

/-! ## Part 4 -/

section Slopes

variable {v u h : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ} {c : ℝ}

/-- With both starts passed `ρ` is `e` of the age, and `σ` that of the end. -/
lemma ratio_passed {l s y : ℝ} (hl : l ≠ 0) (hA : Passed s A) (ha : Passed s a) : ratioTo v A a y l s = hazardAt v y l s := by
  rw [ratio_of_ne hl, hazardFrom_passed hA, hazardFrom_passed ha, sub_zero, sub_zero, div_one]

/-- **Theorem 47, part 4, the slope in `h`**, at an age that is not reached: `exp (-D) ρ` without an end, and `F (ρ κ'(D) - σ κ'(C))` with one. -/
theorem chance_slope_height {l s : ℝ} (hu : s * u < 1) :
    HasDerivAt (fun h => seenChance v A u a ⊥ h l s) (exp (-(h * ratioTo v A a u l s)) * ratioTo v A a u l s) h ∧
      HasDerivAt (fun h => seenChance v A u a (c : ℝ) h l s)
        (seenChance v A u a (c : ℝ) h l s * (ratioTo v A a u l s * kappa1 (h * ratioTo v A a u l s) - ratioTo v A a c l s * kappa1 (h * ratioTo v A a c l s))) h := by
  constructor
  · simp only [chance_no_end hu]
    have := ((((hasDerivAt_id h).mul_const (ratioTo v A a u l s)).neg).exp).const_sub 1
    exact this.congr_deriv (by simp)
  · simp only [seen_by_kappa hu]
    have d : ∀ r : ℝ, HasDerivAt (fun h => kappa (h * r)) (r * kappa1 (h * r)) h := fun r =>
      (HasDerivAt.comp (h₂ := kappa) (h := fun h => h * r) h (hasDerivAt_kappa (h * r)) ((hasDerivAt_id h).mul_const r)).congr_deriv (by rw [one_mul, mul_comm])
    exact (((d _).sub (d _)).exp.const_mul _).congr_deriv (by simp only [Pi.sub_apply]; ring)

variable {l s : ℝ → ℝ} {t e1 L : ℝ}

/-- **Theorem 47, part 4, the slope by another number, without an end**: `exp (-D) h e(x) j`. -/
theorem chance_slope_open (near : ∀ᶠ r in 𝓝 t, Passed (s r) A ∧ Passed (s r) a ∧ s r * u < 1 ∧ l r ≠ 0) (he : HasDerivAt (fun r => hazardAt v u (l r) (s r)) e1 t) :
    HasDerivAt (fun r => seenChance v A u a ⊥ h (l r) (s r)) (exp (-(h * ratioTo v A a u (l t) (s t))) * (h * e1)) t := by
  obtain ⟨p1, p2, p3, p4⟩ := near.self_of_nhds
  have d := (((he.const_mul h).neg).exp).const_sub 1
  rw [ratio_passed p4 p1 p2]
  refine (d.congr_deriv (by simp)).congr_of_eventuallyEq ?_
  filter_upwards [near] with r hr
  rw [chance_no_end hr.2.2.1, ratio_passed hr.2.2.2 hr.1 hr.2.1]; rfl

/-- `1 / (1 - exp (-C)) = (C + ψ(C)) / C`. -/
lemma psi_sum {C : ℝ} (hC : C ≠ 0) : 1 / gone C = (C + psi C) / C := by
  have n := expm1_ne hC
  have e : gone C = (exp C - 1) / exp C := by rw [gone, exp_neg]; field_simp
  have g : gone C ≠ 0 := by rw [e]; exact div_ne_zero n (exp_pos _).ne'
  rw [psi_closed hC, e]; field_simp; ring

/-- **Theorem 47, part 4, the slope by another number, with an end**: `exp (-D) (C + ψ(C)) / σ e(x) j - F ψ(C) (log σ) j`. -/
theorem chance_slope_end (near : ∀ᶠ r in 𝓝 t, Passed (s r) A ∧ Passed (s r) a ∧ s r * u < 1 ∧ l r ≠ 0) (hc : s t * c < 1) (he : HasDerivAt (fun r => hazardAt v u (l r) (s r)) e1 t)
    (hs : HasDerivAt (fun r => log (ratioTo v A a c (l r) (s r))) L t) (cont : ContinuousAt (fun r => hazardAt v c (l r) (s r)) t) :
    HasDerivAt (fun r => seenChance v A u a (c : ℝ) h (l r) (s r))
      (exp (-(h * ratioTo v A a u (l t) (s t))) * ((h * ratioTo v A a c (l t) (s t) + psi (h * ratioTo v A a c (l t) (s t))) / ratioTo v A a c (l t) (s t)) * e1 -
        seenChance v A u a (c : ℝ) h (l t) (s t) * psi (h * ratioTo v A a c (l t) (s t)) * L) t := by
  obtain ⟨p1, p2, p3, p4⟩ := near.self_of_nhds
  have is : ∀ᶠ r in 𝓝 t, ∀ y, ratioTo v A a y (l r) (s r) = hazardAt v y (l r) (s r) := by filter_upwards [near] with r hr y using ratio_passed hr.2.2.2 hr.1 hr.2.1
  have is0 := is.self_of_nhds
  have pu : 0 < hazardAt v u (l t) (s t) := by rw [hazardAt_in p3]; exact exp_pos _
  have pc : 0 < hazardAt v c (l t) (s t) := by rw [hazardAt_in hc]; exact exp_pos _
  -- the slope of `σ` itself
  have ds : HasDerivAt (fun r => hazardAt v c (l r) (s r)) (hazardAt v c (l t) (s t) * L) t := by
    have a := hs.exp
    rw [is0 c, exp_log pc] at a
    refine a.congr_of_eventuallyEq ?_
    filter_upwards [is, cont.eventually (lt_mem_nhds pc)] with r hr hp
    rw [hr c, exp_log hp]
  set ρ := hazardAt v u (l t) (s t) with hρ
  set σ := hazardAt v c (l t) (s t) with hσ
  have k1 := (hasDerivAt_kappa (h * ρ)).comp t (he.const_mul h)
  have k2 := (hasDerivAt_kappa (h * σ)).comp t (ds.const_mul h)
  have d := (he.div ds pc.ne').mul (k1.sub k2).exp
  have value : seenChance v A u a (c : ℝ) h (l t) (s t) = ρ / σ * exp (kappa (h * ρ) - kappa (h * σ)) := by rw [seen_by_kappa p3, is0 u, is0 c]
  rw [is0 u, is0 c, value]
  refine (d.congr_deriv ?_).congr_of_eventuallyEq ?_
  · -- `F ψ(D) / ρ = exp (-D) (C + ψ(C)) / σ`
    have key : exp (kappa (h * ρ) - kappa (h * σ)) * psi (h * ρ) = exp (-(h * ρ)) * (h * σ + psi (h * σ)) := by
      rcases eq_or_ne h 0 with rfl | h0
      · simp [psi]
      · have C0 : h * σ ≠ 0 := mul_ne_zero h0 pc.ne'
        have D0 : h * ρ ≠ 0 := mul_ne_zero h0 pu.ne'
        have gC : gone (h * σ) = h * σ * exp (kappa (h * σ)) := gone_by_kappa _
        have gD : gone (h * ρ) = h * ρ * exp (kappa (h * ρ)) := gone_by_kappa _
        have eD : psi (h * ρ) * gone (h * ρ) = h * ρ * exp (-(h * ρ)) := by
          rw [psi_closed D0, gone]
          have := expm1_ne D0
          have x : 1 - exp (-(h * ρ)) = (exp (h * ρ) - 1) * exp (-(h * ρ)) := by rw [sub_mul, ← exp_add, add_neg_cancel, exp_zero, one_mul]
          rw [x]; field_simp
        have eC := psi_sum C0
        have ne : exp (kappa (h * σ)) ≠ 0 := (exp_pos _).ne'
        have s1 : h * σ + psi (h * σ) = 1 / exp (kappa (h * σ)) := by rw [gC] at eC; field_simp at eC ⊢; linarith
        have s2 : psi (h * ρ) * exp (kappa (h * ρ)) = exp (-(h * ρ)) := by
          rw [gD] at eD; refine mul_left_cancel₀ D0 ?_; rw [← eD]; ring
        rw [s1, ← s2, exp_sub]; ring
    have ek : psi (h * ρ) = 1 + h * ρ * kappa1 (h * ρ) := rfl
    have ek2 : psi (h * σ) = 1 + h * σ * kappa1 (h * σ) := rfl
    have ρ0 := pu.ne'
    have σ0 := pc.ne'
    have step : exp (-(h * ρ)) * ((h * σ + psi (h * σ)) / σ) * e1 = exp (kappa (h * ρ) - kappa (h * σ)) * psi (h * ρ) / σ * e1 := by rw [key]; ring
    rw [step, ek, ek2]
    simp only [Function.comp_apply, Pi.div_apply, Pi.sub_apply, ← hρ, ← hσ]
    field_simp; ring
  · filter_upwards [near, is] with r hr h2
    rw [seen_by_kappa hr.2.2.1, h2 u, h2 c]; rfl

end Slopes

/-! ## The loose points of a cell -/

section Cells

variable {ι : Type*} [Fintype ι] {u w p : ι → ℝ} {a : ι → WithTop ℝ} {b : ι → WithBot ℝ} {k : ι} {K : Cell} {y : Fin 3 → ℝ} {j : Fin 3}

/-- With the start of the pivot passed, so is the start of a loose point all over the piece. -/
theorem loose_passed (hp : Placed u w p a b k) (V : K.Valid u a k) (hk : K.piece.kind = .passed) {i : ι} (hi : 1 ≤ K.s1 * u i) : Passed K.piece.low (a k) ∧ Passed K.piece.low (a i) := by
  refine ⟨V.fits.kind.mp hk, (V.fits.starts i).resolve_right ?_⟩
  rintro ⟨z, e, hz⟩
  have hu := hp.start i
  rw [e] at hu
  have hu := WithTop.coe_lt_coe.mp hu
  have top : K.s1 ≤ K.piece.high := by
    have := V.high
    rw [Cell.s1]; generalize K.hi 2 = t at this
    cases t with
    | top => exact absurd this (not_le.mpr (WithTop.coe_lt_top _))
    | coe r => exact WithTop.coe_le_coe.mp this
  have z0 := hp.start_pos i z e
  have h1 : 0 < K.s1 := by by_contra n; have := mul_nonpos_of_nonpos_of_nonneg (not_lt.mp n) (hp.nonneg i); linarith
  have := mul_lt_mul_of_pos_left hu h1
  have := mul_le_mul_of_nonneg_right top z0.le
  linarith

/-- Where both starts are passed the chance is that without the starts. -/
lemma chance_no_starts {v u h l s : ℝ} {A a : WithTop ℝ} {b : WithBot ℝ} (hl : l ≠ 0) (hA : Passed s A) (ha : Passed s a) : seenChance v A u a b h l s = seenChance v ⊤ u ⊤ b h l s := by
  have r : ∀ y, ratioTo v A a y l s = ratioTo v ⊤ ⊤ y l s := fun y => by rw [ratio_passed hl hA ha, ratio_passed hl passed_top passed_top]
  unfold seenChance; simp only [r]

/-- The numbers in the place of the `j` th of `(h, c, s)` with which the law is still one of the piece, or after it: all of them for `h` and `c`, and those from `s⁻` on for `s`. -/
def Cell.along (K : Cell) (y : Fin 3 → ℝ) (j : Fin 3) : Set ℝ := {t | K.piece.low ≤ Function.update y j t 2}

/-- So a slope along them is a slope, but for the one by `s` at `s⁻`, where it is that to the right. -/
lemma along_near (h : j ≠ 2 ∧ K.piece.low ≤ y 2 ∨ K.piece.low < y 2) : K.along y j ∈ 𝓝 (y j) := by
  rcases eq_or_ne j 2 with rfl | n
  · refine mem_of_superset (lt_mem_nhds (h.resolve_left fun q => q.1 rfl)) fun t ht => ?_
    change K.piece.low ≤ Function.update y 2 t 2
    rw [Function.update_self]; exact le_of_lt ht
  · refine mem_of_superset univ_mem fun t _ => ?_
    change K.piece.low ≤ Function.update y j t 2
    rw [Function.update_of_ne n.symm]; exact h.elim (fun q => q.2) le_of_lt

/-- **Theorem 47, part 4, for a loose point of a cell of a passed piece**, by `c` (`j = 1`) and by `s` (`j = 2`), where the age is not reached and `λ > 0`. `d` is the slope of `e` at the age (`power_slope_rate` and
`power_slope_place`), and `L` that of `log e` at the end, which is `σ`. -/
theorem loose_slopes (hp : Placed u w p a b k) (V : K.Valid u a k) (hk : K.piece.kind = .passed) {i : ι} (hi : 1 ≤ K.s1 * u i) (hy : K.Has y) (hu : y 2 * u i < 1)
    (c0 : 0 < y 1) {d : ℝ}
    (he : HasDerivAt (fun t => hazardAt (u k) (u i) (Function.update y j t 1) (Function.update y j t 2)) d (y j)) :
    (b i = ⊥ → HasDerivWithinAt (fun t => seenChance (u k) (a k) (u i) (a i) (b i) (y 0) (Function.update y j t 1) (Function.update y j t 2))
      (exp (-(y 0 * ratioTo (u k) (a k) (a i) (u i) (y 1) (y 2))) * (y 0 * d)) (K.along y j) (y j)) ∧
    ∀ c : ℝ, b i = c → ∀ L, HasDerivAt (fun t => log (hazardAt (u k) c (Function.update y j t 1) (Function.update y j t 2))) L (y j) →
      HasDerivWithinAt (fun t => seenChance (u k) (a k) (u i) (a i) (b i) (y 0) (Function.update y j t 1) (Function.update y j t 2))
        (exp (-(y 0 * ratioTo (u k) (a k) (a i) (u i) (y 1) (y 2))) *
            ((y 0 * ratioTo (u k) (a k) (a i) c (y 1) (y 2) + psi (y 0 * ratioTo (u k) (a k) (a i) c (y 1) (y 2))) / ratioTo (u k) (a k) (a i) c (y 1) (y 2)) * d -
          seenChance (u k) (a k) (u i) (a i) (b i) (y 0) (y 1) (y 2) * psi (y 0 * ratioTo (u k) (a k) (a i) c (y 1) (y 2)) * L) (K.along y j) (y j) := by
  obtain ⟨p1, p2⟩ := loose_passed hp V hk hi
  have p1 : ∀ {s}, K.piece.low ≤ s → Passed s (a k) := fun h => p1.mono (fun r e => (hp.start_pos k r e).le) h
  have p2 : ∀ {s}, K.piece.low ≤ s → Passed s (a i) := fun h => p2.mono (fun r e => (hp.start_pos i r e).le) h
  obtain ⟨-, l1, -, s0, s1⟩ := V.within hy
  have self : Function.update y j (y j) = y := Function.update_eq_self j y
  have all : Continuous fun t => Function.update y j t := continuous_const.update j continuous_id
  have ct : ∀ l, Continuous fun t => Function.update y j t l := fun l => (continuous_apply l).comp all
  have e2 : ∀ᶠ t in 𝓝 (y j), Function.update y j t 2 * u i < 1 := ((ct 2).mul continuous_const).continuousAt.eventually (gt_mem_nhds (by change Function.update y j (y j) 2 * u i < 1; rw [self]; exact hu))
  have e3 : ∀ᶠ t in 𝓝 (y j), 0 < Function.update y j t 1 := (ct 1).continuousAt.eventually (lt_mem_nhds (by simp only [self]; exact c0))
  have near : ∀ᶠ t in 𝓝 (y j), Passed (Function.update y j t 2) (⊤ : WithTop ℝ) ∧ Passed (Function.update y j t 2) (⊤ : WithTop ℝ) ∧ Function.update y j t 2 * u i < 1 ∧ Function.update y j t 1 ≠ 0 := by
    filter_upwards [e2, e3] with t h2 h3 using ⟨passed_top, passed_top, h2, h3.ne'⟩
  have r0 : ∀ y', ratioTo (u k) (a k) (a i) y' (y 1) (y 2) = ratioTo (u k) ⊤ ⊤ y' (y 1) (y 2) := fun y' => by
    rw [ratio_passed c0.ne' (p1 l1) (p2 l1), ratio_passed c0.ne' passed_top passed_top]
  have f0 := chance_no_starts (v := u k) (u := u i) (b := b i) (h := y 0) c0.ne' (p1 l1) (p2 l1)
  have same : (fun t => seenChance (u k) (a k) (u i) (a i) (b i) (y 0) (Function.update y j t 1) (Function.update y j t 2)) =ᶠ[𝓝[K.along y j] (y j)]
      fun t => seenChance (u k) ⊤ (u i) ⊤ (b i) (y 0) (Function.update y j t 1) (Function.update y j t 2) := by
    filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds e3] with t h1 h3
    exact chance_no_starts (ne_of_gt h3) (p1 h1) (p2 h1)
  have same0 : seenChance (u k) (a k) (u i) (a i) (b i) (y 0) (Function.update y j (y j) 1) (Function.update y j (y j) 2) =
      seenChance (u k) ⊤ (u i) ⊤ (b i) (y 0) (Function.update y j (y j) 1) (Function.update y j (y j) 2) := by rw [self]; exact f0
  constructor
  · intro e
    have := chance_slope_open (h := y 0) near he
    simp only [self] at this
    rw [r0]
    refine HasDerivWithinAt.congr_of_eventuallyEq ?_ same same0
    rw [e]; exact this.hasDerivWithinAt
  · intro c e L hL
    have cu : c < u i := by have := hp.finish i; rw [e] at this; exact WithBot.coe_lt_coe.mp this
    have hc := proper_before s0 cu.le hu
    have sm := (hazard_smooth (l := y 1) (hp.within s1) hc.ne).continuousAt
    have cont : ContinuousAt (fun t => hazardAt (u k) c (Function.update y j t 1) (Function.update y j t 2)) (y j) := by
      have c2 := ((ct 1).prodMk (ct 2)).continuousAt (x := y j)
      refine ContinuousAt.comp (f := fun t => (Function.update y j t 1, Function.update y j t 2)) (g := fun q : ℝ × ℝ => hazardAt (u k) c q.1 q.2) ?_ c2
      simp only [self]; exact sm
    have hL' : HasDerivAt (fun t => log (ratioTo (u k) ⊤ ⊤ c (Function.update y j t 1) (Function.update y j t 2))) L (y j) := by
      refine hL.congr_of_eventuallyEq ?_
      filter_upwards [near] with t ht
      rw [ratio_passed ht.2.2.2 passed_top passed_top]
    have := chance_slope_end (h := y 0) near (by simp only [self]; exact hc) he hL' cont
    simp only [self] at this
    rw [r0, r0, f0]
    refine HasDerivWithinAt.congr_of_eventuallyEq ?_ same same0
    rw [e]; exact this.hasDerivWithinAt

/-- **Theorem 47, part 4, its last words**: the slope of the square is `2 w (F - p)` times that of the chance. -/
theorem square_slope {F : ℝ → ℝ} {F1 t w p : ℝ} {T : Set ℝ} (h : HasDerivWithinAt F F1 T t) : HasDerivWithinAt (fun r => w * (F r - p) ^ 2) (2 * w * (F t - p) * F1) T t :=
  (((h.sub_const p).pow 2).const_mul w).congr_deriv (by push_cast; ring)

end Cells

end Surpyval.MeasureOffsetWindowSquares
