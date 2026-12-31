import SurpyvalProofs.RingRows
import SurpyvalProofs.RingZero
import SurpyvalProofs.RingArcs

/-!
# A ring of shapes

Theorems 2 and 3 of `docs/proofs/turning_count.rst` for any rows. A `Chart` is a loop `γ` in a complex variable `v` with the shape `β v` and a guess `κ v` of the log of the best scale. On the loop alone it is checked that the guess is good (`Good`).
Then at every shape inside there is one best scale near the guess (`best_scale`), and the slope of the curve times the slope along the loop turns round 0 once more than there are level points inside (`ring_counts`).
-/

open Set Filter Topology Complex
open scoped Real ComplexConjugate

namespace Surpyval.RingTurns

attribute [local irreducible] cRate cTwice cThrice cAlong cAlongMoves

/-- A loop in `v`, with the shape `β v` at it, and a guess `κ v` of the log of the best scale. Both are real for a real `v`, and the shape rises with it. -/
structure Chart (D : Set ℂ) (γ : ℝ → ℂ) (β κ : ℂ → ℂ) : Prop where
  loop : Loop D γ
  shape : AnalyticOnNhd ℂ β D
  guess : AnalyticOnNhd ℂ κ D
  steep : ∀ v ∈ D, deriv β v ≠ 0
  flips : ∀ v ∈ D, conj v ∈ D
  flips_shape : ∀ v ∈ D, ∀ᶠ w in 𝓝 v, β (conj w) = conj (β w)
  flips_guess : ∀ v ∈ D, ∀ᶠ w in 𝓝 v, κ (conj w) = conj (κ w)
  rises : ∀ x y : ℝ, (x : ℂ) ∈ D → (y : ℂ) ∈ D → x < y → (β x).re < (β y).re

/-- What Theorem 2 asks for, all of it on the loop: (a) the shape has a real part above 0; (b) the hazard of each range that a unit failed in keeps away from the places `2 π i`, `4 π i`, ...; (c) the guess is good; (d) the bend `ℓ_cc` does not turn round 0. -/
structure Good (rows : List Row) (γ : ℝ → ℂ) (β κ : ℂ → ℂ) (r : ℝ) : Prop where
  pos : 0 < r
  a : ∀ θ, 0 < (β (γ θ)).re
  b : ∀ row ∈ rows, ∀ p q, FailedIn row p q →
    (∀ θ, |(exp (κ (γ θ)) * cHaz p q (β (γ θ))).arg| + r < π / 2) ∨ ∀ θ, ‖exp (κ (γ θ)) * cHaz p q (β (γ θ))‖ * Real.exp r ≤ 1
  c : ∀ θ, ∃ T, (∀ u : ℂ, ‖u‖ ≤ r → ‖cThrice rows (β (γ θ)) (exp (κ (γ θ) + u))‖ ≤ T) ∧
    ‖cRate rows (β (γ θ)) (exp (κ (γ θ)))‖ + 1 / 2 * T * r ^ 2 < ‖cTwice rows (β (γ θ)) (exp (κ (γ θ)))‖ * r
  d : Turns (fun θ => cTwice rows (β (γ θ)) (exp (κ (γ θ)))) 0

lemma exp_ne_right {z : ℂ} (hz : 0 < z.re) : exp z ≠ 1 := fun e => by
  have := congrArg norm e
  rw [norm_exp, norm_one] at this
  exact (Real.one_lt_exp_iff.mpr hz).ne' this

lemma exp_ne_small {z : ℂ} (h0 : z ≠ 0) (hz : ‖z‖ ≤ 1) : exp z ≠ 1 := fun e => by
  obtain ⟨n, hn⟩ := exp_eq_one_iff.mp e
  have n0 : n ≠ 0 := by rintro rfl; simp at hn; exact h0 hn
  have : (1:ℝ) ≤ |(n:ℝ)| := by exact_mod_cast Int.one_le_abs n0
  have s : ‖z‖ = |(n:ℝ)| * (2 * π) := by rw [hn]; simp [abs_of_pos Real.pi_pos]
  nlinarith [Real.pi_gt_three]

section ring

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {D : Set ℂ} {γ : ℝ → ℂ} {β κ : ℂ → ℂ} (C : Chart D γ β κ) {r : ℝ} (G : Good rows γ β κ r)
include h C G

/-- (a) and (b) hold inside too, at all scales within `r` of the guess. -/
lemma safe_inside {v : ℂ} (hv : v ∈ D) {u : ℂ} (hu : ‖u‖ ≤ r) : Safe rows (β v) (exp (κ v + u)) := by
  have right : ∀ z ∈ D, 0 < (β z).re := fun z hz => right_inside C.loop C.shape G.a hz
  refine ⟨right v hv, fun row hr p q f => ?_⟩
  have o := f.order (h row hr)
  have an : AnalyticOnNhd ℂ (fun z => exp (κ z) * cHaz p q (β z)) D := fun z hz =>
    (C.guess z hz).cexp.mul ((cHaz_analytic o.1 (o.1.trans o.2.le) (fun e => by have := right z hz; rw [e] at this; simp at this)).comp_of_eq (C.shape z hz) rfl)
  have n0 : ∀ z ∈ D, exp (κ z) * cHaz p q (β z) ≠ 0 := fun z hz => mul_ne_zero (exp_ne_zero _) (cHaz_ne o.1 o.2 (right z hz))
  have e : exp (κ v + u) * cHaz p q (β v) = exp (κ v) * cHaz p q (β v) * exp u := by rw [exp_add]; ring
  rw [e]
  set z := exp (κ v) * cHaz p q (β v) with hz
  rcases G.b row hr p q f with k | k
  · refine exp_ne_right ?_
    have s := sector_inside C.loop an n0 (ρ := π / 2 - r) (by linarith [G.pos]) (fun θ => by linarith [k θ]) hv
    have i : |u.im| ≤ r := (abs_im_le_norm u).trans hu
    have a := abs_lt.mp s
    have b := abs_le.mp i
    have e' : z * exp u = (‖z‖ * Real.exp u.re : ℝ) * exp ((z.arg + u.im : ℝ) * I) := by
      conv_lhs => rw [← norm_mul_exp_arg_mul_I z, ← re_add_im u, exp_add]
      push_cast
      rw [add_mul, exp_add]; ring
    rw [e', re_ofReal_mul, exp_ofReal_mul_I_re]
    exact mul_pos (mul_pos (norm_pos_iff.mpr (n0 v hv)) (Real.exp_pos _)) (Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩)
  · refine exp_ne_small (mul_ne_zero (n0 v hv) (exp_ne_zero _)) ?_
    have m := most_at_edge C.loop an (C := Real.exp (-r)) (fun θ => by
      rw [Real.exp_neg, ← one_div, le_div_iff₀ (Real.exp_pos r)]; exact k θ) hv
    rw [norm_mul, norm_exp]
    calc ‖z‖ * Real.exp u.re ≤ Real.exp (-r) * Real.exp r := mul_le_mul m (Real.exp_le_exp.mpr ((re_le_norm u).trans hu)) (Real.exp_pos _).le (Real.exp_pos _).le
      _ = 1 := by rw [← Real.exp_add]; simp

/-- (c) as `one_zero_at` asks for it, at one place, with any `r'` up to `r`. -/
lemma guess_good {v : ℂ} (hv : v ∈ D) {r' T : ℝ} (hr' : r' ≤ r) (hT : ∀ u : ℂ, ‖u‖ ≤ r' → ‖cThrice rows (β v) (exp (κ v + u))‖ ≤ T)
    (hc : ‖cRate rows (β v) (exp (κ v))‖ + 1 / 2 * T * r' ^ 2 < ‖cTwice rows (β v) (exp (κ v))‖ * r') {u : ℂ} (hu : ‖u‖ = r') :
    ‖cRate rows (β v) (exp (κ v + u)) - cTwice rows (β v) (exp (κ v)) * u‖ < ‖cTwice rows (β v) (exp (κ v))‖ * r' := by
  have S := fun {u : ℂ} (hu : ‖u‖ ≤ r') => safe_inside h C G hv (hu.trans hr')
  have t := taylor_two (F := fun u => cRate rows (β v) (exp (κ v + u))) (F1 := fun u => cTwice rows (β v) (exp (κ v + u))) (F2 := fun u => cThrice rows (β v) (exp (κ v + u)))
    (fun u hu => HasDerivAt.comp_const_add (κ v) u (cRate_moves (S hu))) (fun u hu => HasDerivAt.comp_const_add (κ v) u (cTwice_moves (S hu))) hT hu.le
  simp only [add_zero, hu] at t
  calc _ = ‖cRate rows (β v) (exp (κ v)) + (cRate rows (β v) (exp (κ v + u)) - cRate rows (β v) (exp (κ v)) - cTwice rows (β v) (exp (κ v)) * u)‖ := by congr 1; ring
    _ ≤ _ := norm_add_le _ _
    _ < _ := by linarith

/-- **Theorem 2: the best scale inside a ring, from the ring alone.** For each `v` inside there is just one `u v` below the size `r` with `ℓ_c = 0` at the log rate `κ v + u v`, and it is analytic. It is real for a real `v`, and then `κ v + u v` is the log of the best rate at the shape `β v`. And if (c) holds
with an `r' < r` at a place then `u` is below `r'` there. -/
theorem best_scale : ∃ u : ℂ → ℂ, AnalyticOnNhd ℂ u D ∧
    (∀ v ∈ D, ‖u v‖ < r ∧ cRate rows (β v) (exp (κ v + u v)) = 0 ∧ ∀ w, ‖w‖ ≤ r → cRate rows (β v) (exp (κ v + w)) = 0 → w = u v) ∧
    (∀ v ∈ D, u (conj v) = conj (u v)) ∧
    (∀ x : ℝ, (x : ℂ) ∈ D → β x = ((β x).re : ℂ) ∧ 0 < (β x).re ∧ κ x + u x = ((κ x + u x).re : ℂ) ∧ rateSum rows (β x).re (Real.exp (κ x + u x).re) = 0) ∧
    ∀ v ∈ D, ∀ r' T, 0 < r' → r' ≤ r → (∀ w : ℂ, ‖w‖ ≤ r' → ‖cThrice rows (β v) (exp (κ v + w))‖ ≤ T) →
      ‖cRate rows (β v) (exp (κ v))‖ + 1 / 2 * T * r' ^ 2 < ‖cTwice rows (β v) (exp (κ v))‖ * r' → ‖u v‖ < r' := by
  have zero : ‖(0:ℂ)‖ ≤ r := by simpa using G.pos.le
  have joint : ∀ v ∈ D, ∀ u : ℂ, ‖u‖ ≤ r → AnalyticAt ℂ (fun x : ℂ × ℂ => cRate rows (β x.1) (exp (κ x.1 + x.2))) (v, u) := fun v hv u hu =>
    (cRate_analytic h (safe_inside h C G hv hu)).comp_of_eq (f := fun x : ℂ × ℂ => (β x.1, exp (κ x.1 + x.2)))
      (((C.shape v hv).comp_of_eq analyticAt_fst rfl).prod ((((C.guess v hv).comp_of_eq analyticAt_fst rfl).add analyticAt_snd).cexp)) rfl
  have bend : AnalyticOnNhd ℂ (fun v => cTwice rows (β v) (exp (κ v))) D := fun v hv => by
    have S := safe_inside h C G hv zero
    rw [add_zero] at S
    exact (cTwice_analytic h S).comp_of_eq (f := fun v => (β v, exp (κ v))) ((C.shape v hv).prod (C.guess v hv).cexp) rfl
  obtain ⟨u, au, hu⟩ := zero_analytic C.loop G.pos joint bend (fun θ u hu => by
    obtain ⟨T, hT, hc⟩ := G.c θ
    exact guess_good h C G (C.loop.on θ) le_rfl hT hc hu) G.d
  have mir : ∀ v ∈ D, u (conj v) = conj (u v) := fun v hv => by
    obtain ⟨a, b, -⟩ := hu v hv
    refine ((hu _ (C.flips v hv)).2.2 (conj (u v)) (by rw [norm_conj]; exact a.le) ?_).symm
    show cRate rows (β (conj v)) (exp (κ (conj v) + conj (u v))) = 0
    have b : cRate rows (β v) (exp (κ v + u v)) = 0 := b
    rw [(C.flips_shape v hv).self_of_nhds, (C.flips_guess v hv).self_of_nhds, ← map_add, exp_conj, cRate_conj h, b, map_zero]
  refine ⟨u, au, hu, mir, fun x hx => ?_, fun v hv r' T p hr' hT hc => ?_⟩
  · have e1 : β x = ((β x).re : ℂ) := by
      have := (C.flips_shape x hx).self_of_nhds; rw [conj_ofReal] at this
      exact (conj_eq_iff_re.mp this.symm).symm
    have e2 : κ x + u x = ((κ x + u x).re : ℂ) := by
      have a := (C.flips_guess x hx).self_of_nhds
      have b := mir x hx
      rw [conj_ofReal] at a b
      exact (conj_eq_iff_re.mp (by rw [map_add, ← a, ← b])).symm
    refine ⟨e1, right_inside C.loop C.shape G.a hx, e2, ?_⟩
    have z : cRate rows (β x) (exp (κ x + u x)) = 0 := (hu x hx).2.1
    rw [e1, e2, ← ofReal_exp, cRate_real h] at z
    exact_mod_cast z
  · obtain ⟨w, a, b, -⟩ := one_zero_at (F := fun u => cRate rows (β v) (exp (κ v + u))) p
      (fun w hw => (joint v hv w ((mem_closedBall_zero_iff.mp hw).trans hr')).comp_of_eq (f := fun u : ℂ => (v, u)) (analyticAt_const.prod analyticAt_id) rfl) fun w hw => guess_good h C G hv hr' hT hc hw
    rw [← (hu v hv).2.2 w (a.le.trans hr') b]; exact a

/-- **Theorem 3: the count.** `γ'` is the slope of the loop in `θ`, and all that is used of it is that it turns round 0 once (`hasDeriv_ring`, `ringMoves_once`). `H` is given by the formula for the slope of the curve along the loop (`page_ring` in `RingPage.lean` has that it is the slope of the log-likelihood). If it is not 0 on the loop, then it turns round 0 once more than there are level points inside, each as often as it counts
(`Z` holds them, and the order of the zero says how often each counts; a level point is a place with `ℓ_b = 0` at the best scale). `H` can be had from the guess: it is near `H'`, the same slope for the guess, by what is said last. -/
theorem ring_counts {u : ℂ → ℂ} (au : AnalyticOnNhd ℂ u D) (hu : ∀ v ∈ D, ‖u v‖ < r ∧ cRate rows (β v) (exp (κ v + u v)) = 0)
    {γ' : ℝ → ℂ} (once : Turns γ' 1) (H : ℝ → ℂ)
    (hH : ∀ θ, H θ = γ' θ * (deriv β (γ θ) * cAlong rows 0 1 (β (γ θ)) (exp (κ (γ θ) + u (γ θ))))) :
    AnalyticOnNhd ℂ (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) D ∧
    ((∀ θ, H θ ≠ 0) → ∃ Z : Finset ℂ, (∀ v, v ∈ Z ↔ v ∈ D ∧ cAlong rows 0 1 (β v) (exp (κ v + u v)) = 0) ∧ (∀ v ∈ Z, 1 ≤ analyticOrderNatAt (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) v) ∧
      Turns H ((∑ v ∈ Z, analyticOrderNatAt (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) v : ℕ) + 1)) ∧
    (∀ θ, H θ = cAlong rows (deriv κ (γ θ) * γ' θ) (deriv β (γ θ) * γ' θ) (β (γ θ)) (exp (κ (γ θ) + u (γ θ)))) ∧
    ∀ θ M, (∀ w : ℂ, ‖w‖ ≤ ‖u (γ θ)‖ → ‖cAlongMoves rows (deriv κ (γ θ) * γ' θ) (deriv β (γ θ) * γ' θ) (β (γ θ)) (exp (κ (γ θ) + w))‖ ≤ M) →
      ‖H θ - cAlong rows (deriv κ (γ θ) * γ' θ) (deriv β (γ θ) * γ' θ) (β (γ θ)) (exp (κ (γ θ)))‖ ≤ M * ‖u (γ θ)‖ := by
  have S := fun {v : ℂ} (hv : v ∈ D) {w : ℂ} (hw : ‖w‖ ≤ r) => safe_inside h C G hv hw
  have ag : AnalyticOnNhd ℂ (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) D := fun v hv =>
    (cAlong_analytic h (S hv (hu v hv).1.le) 0 1).comp_of_eq (f := fun v => (β v, exp (κ v + u v))) ((C.shape v hv).prod ((C.guess v hv).add (au v hv)).cexp) rfl
  have hH' : ∀ θ, H θ = cAlong rows (deriv κ (γ θ) * γ' θ) (deriv β (γ θ) * γ' θ) (β (γ θ)) (exp (κ (γ θ) + u (γ θ))) := fun θ => by
    rw [cAlong_split, (hu _ (C.loop.on θ)).2, hH]; ring
  refine ⟨ag, fun h0 => ?_, hH', fun θ M hM => ?_⟩
  · have af : AnalyticOnNhd ℂ (fun v => deriv β v * cAlong rows 0 1 (β v) (exp (κ v + u v))) D := fun v hv => (C.shape v hv).deriv.mul (ag v hv)
    have e0 : ∀ θ, deriv β (γ θ) * cAlong rows 0 1 (β (γ θ)) (exp (κ (γ θ) + u (γ θ))) ≠ 0 := fun θ e => h0 θ (by rw [hH, e, mul_zero])
    obtain ⟨Z, hZ, one, T⟩ := turns_eq_zeros C.loop af e0
    have ord : ∀ v ∈ Z, analyticOrderNatAt (fun v => deriv β v * cAlong rows 0 1 (β v) (exp (κ v + u v))) v = analyticOrderNatAt (fun v => cAlong rows 0 1 (β v) (exp (κ v + u v))) v := fun v hv => by
      have hv := ((hZ v).mp hv).1
      have z : analyticOrderAt (deriv β) v = 0 := (C.shape v hv).deriv.analyticOrderAt_eq_zero.mpr (C.steep v hv)
      have m := analyticOrderAt_mul (C.shape v hv).deriv (ag v hv)
      rw [z, zero_add] at m
      exact congrArg ENat.toNat m
    refine ⟨Z, fun v => (hZ v).trans (and_congr_right fun hv => by simp [C.steep v hv]), fun v hv => ord v hv ▸ one v hv, ?_⟩
    have := once.mul T
    rw [Finset.sum_congr rfl ord] at this
    rw [show (fun θ => γ' θ * (deriv β (γ θ) * cAlong rows 0 1 (β (γ θ)) (exp (κ (γ θ) + u (γ θ))))) = H from funext fun θ => (hH θ).symm] at this
    rwa [add_comm] at this
  · rw [hH']
    have t := taylor_one (F := fun w => cAlong rows (deriv κ (γ θ) * γ' θ) (deriv β (γ θ) * γ' θ) (β (γ θ)) (exp (κ (γ θ) + w)))
      (fun w hw => HasDerivAt.comp_const_add (κ (γ θ)) w (cAlong_moves (S (C.loop.on θ) (hw.trans (hu _ (C.loop.on θ)).1.le)) _ _)) hM le_rfl
    simpa using t

omit G in
/-- `H (-θ) = - conj (H θ)`, for a loop that is its own mirror image. -/
lemma slope_mirror {u : ℂ → ℂ} (mu : ∀ v ∈ D, u (conj v) = conj (u v)) {γ' : ℝ → ℂ} (m0 : ∀ θ, γ (-θ) = conj (γ θ)) (m1 : ∀ θ, γ' (-θ) = -conj (γ' θ)) (θ : ℝ) :
    γ' (-θ) * (deriv β (γ (-θ)) * cAlong rows 0 1 (β (γ (-θ))) (exp (κ (γ (-θ)) + u (γ (-θ))))) =
      -conj (γ' θ * (deriv β (γ θ) * cAlong rows 0 1 (β (γ θ)) (exp (κ (γ θ) + u (γ θ))))) := by
  have hv := C.loop.on θ
  have d : deriv β (conj (γ θ)) = conj (deriv β (γ θ)) := by
    have a := (C.shape _ hv).differentiableAt.hasDerivAt
    have b := a.conj_conj
    refine (b.congr_of_eventuallyEq ?_).deriv
    have := (C.flips_shape _ (C.flips _ hv))
    filter_upwards [this] with w hw
    simp only [Function.comp]
    rw [hw, conj_conj]
  have s := cAlong_conj h 0 1 (β (γ θ)) (exp (κ (γ θ) + u (γ θ)))
  rw [map_zero, map_one, ← exp_conj, map_add] at s
  rw [m0, m1, d, (C.flips_shape _ hv).self_of_nhds, (C.flips_guess _ hv).self_of_nhds, mu _ hv, s]
  simp

end ring

/-- The bend `ℓ_cc` along the loop: `i` times it has the same mirror image as `H`, so its turns are had in the same way (`turns_by_arcs`). -/
lemma bend_mirror {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {D : Set ℂ} {γ : ℝ → ℂ} {β κ : ℂ → ℂ} (C : Chart D γ β κ) (m0 : ∀ θ, γ (-θ) = conj (γ θ)) (θ : ℝ) :
    I * cTwice rows (β (γ (-θ))) (exp (κ (γ (-θ)))) = -conj (I * cTwice rows (β (γ θ)) (exp (κ (γ θ)))) := by
  have hv := C.loop.on θ
  rw [m0, (C.flips_shape _ hv).self_of_nhds, (C.flips_guess _ hv).self_of_nhds, exp_conj, cTwice_conj h]; simp

lemma turns_const {f : ℝ → ℂ} {n : ℤ} {c : ℂ} (hc : c ≠ 0) (H : Turns (fun θ => c * f θ) n) : Turns f n := by
  obtain ⟨L, cL, eL, dL⟩ := H
  exact ⟨fun θ => L θ - log c, cL.sub continuous_const, fun θ => by rw [exp_sub, eL, exp_log hc]; field_simp, by simpa using dL⟩

/-! ## The ellipse -/

/-- The slope of the ellipse in `θ`. -/
noncomputable def ringMoves (h s θ : ℝ) : ℂ := h * (sinh (s + θ * I) * I)

lemma hasDeriv_ring (μ h s θ : ℝ) : HasDerivAt (ring μ h s) (ringMoves h s θ) θ := by
  have a : HasDerivAt (fun θ : ℝ => (s : ℂ) + θ * I) I θ := by simpa using ((hasDerivAt_id θ).ofReal_comp.mul_const I).const_add (s : ℂ)
  exact ((HasDerivAt.comp θ (hasDerivAt_cosh _) a).const_mul (h : ℂ)).const_add (μ : ℂ)

/-- It turns round 0 once. -/
lemma ringMoves_once {h s : ℝ} (hh : 0 < h) (hs : 0 < s) : Turns (ringMoves h s) 1 := by
  -- `sinh w = exp w (1 - exp (-2 w)) / 2`
  have slit : ∀ θ : ℝ, 1 - exp (-(2 * (s + θ * I))) ∈ slitPlane := fun θ => one_sub_exp_slit (by simp; linarith)
  refine ⟨fun θ => Real.log h + (s + θ * I) + log (1 - exp (-(2 * (s + θ * I)))) - log 2 + log I, ?_, fun θ => ?_, ?_⟩
  · have : Continuous fun θ : ℝ => log (1 - exp (-(2 * ((s : ℂ) + θ * I)))) := Continuous.clog (by fun_prop) slit
    fun_prop
  · rw [exp_add, exp_sub, exp_add, exp_add, exp_log (slitPlane_ne_zero (slit θ)), exp_log two_ne_zero, exp_log I_ne_zero, ← ofReal_exp, Real.exp_log hh]
    unfold ringMoves
    set w : ℂ := s + θ * I
    have e : exp (-(2 * w)) = exp (-w) * exp (-w) := by rw [← exp_add]; congr 1; ring
    have : exp w * exp (-w) = 1 := by rw [← exp_add]; simp
    rw [sinh, e]
    linear_combination (-(h : ℂ) * exp (-w) * I / 2) * this
  · have : exp (-(2 * ((s : ℂ) + (2 * π : ℝ) * I))) = exp (-(2 * (s + (0 : ℝ) * I))) := by
      rw [show -(2 * ((s : ℂ) + (2 * π : ℝ) * I)) = -(2 * (s + (0 : ℝ) * I)) + ((-2 : ℤ) : ℂ) * (2 * π * I) by push_cast; ring, exp_add, exp_int_mul_two_pi_mul_I, mul_one]
    simp only [this]; push_cast; ring

lemma ring_mirror (μ h s θ : ℝ) : ring μ h s (-θ) = conj (ring μ h s θ) ∧ ringMoves h s (-θ) = -conj (ringMoves h s θ) := by
  unfold ring ringMoves
  constructor
  · rw [map_add, map_mul, ← cosh_conj]; simp
  · rw [map_mul, map_mul, ← sinh_conj]; simp

lemma ring_round (μ h s θ : ℝ) : ring μ h s (θ + 2 * π) = ring μ h s θ ∧ ringMoves h s (θ + 2 * π) = ringMoves h s θ := by
  have e : (s : ℂ) + ((θ + 2 * π : ℝ) : ℂ) * I = s + θ * I + 2 * π * I := by push_cast; ring
  unfold ring ringMoves
  rw [e]
  have x1 : exp (s + θ * I + 2 * π * I) = exp (s + θ * I) := exp_periodic _
  have x2 : exp (-(s + θ * I + 2 * π * I)) = exp (-(s + θ * I)) := by rw [exp_neg, x1, ← exp_neg]
  constructor
  · rw [cosh, cosh, x1, x2]
  · rw [sinh, sinh, x1, x2]

end Surpyval.RingTurns

#print axioms Surpyval.RingTurns.best_scale
#print axioms Surpyval.RingTurns.ring_counts
