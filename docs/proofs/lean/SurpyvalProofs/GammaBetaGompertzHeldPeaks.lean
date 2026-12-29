import SurpyvalProofs.GammaBetaGompertzHeldFits
import SurpyvalProofs.GeneralLogConcave
import SurpyvalProofs.GeneralBest

/-!
# One parameter held: one peak, where the free one is a scale

Theorem 7a of `docs/proofs/gamma_beta_gompertz.rst` for a Gompertz with its shape held and a Gamma with its shape held, any rows without late entry. In both the log of the free rate only moves the law of a function of the age, and that law has a strictly log-concave density: each row is strictly concave in it.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzHeld

open GammaDirectLaw GammaDirectScale GammaBetaGompertzSharper GammaBetaGompertzOneAge GammaBetaGompertzGompertz GammaBetaGompertzExists GammaBetaGompertzGamma GeneralLogConcave

variable {rows : List Row}

/-- A strictly concave function on a line of `u`, moved. -/
lemma strict_moved {f : ℝ → ℝ} (h : StrictConcaveOn ℝ univ f) (c : ℝ) : StrictConcaveOn ℝ univ fun u => f (u + c) := by
  refine ⟨convex_univ, fun x _ y _ hne a b ha hb hab => ?_⟩
  have := h.2 (mem_univ (x + c)) (mem_univ (y + c)) (fun e => hne (add_right_cancel e)) ha hb hab
  have e : a • x + b • y + c = a • (x + c) + b • (y + c) := by simp only [smul_eq_mul]; linear_combination (-c) * hab
  change a • f (x + c) + b • f (y + c) < f (a • x + b • y + c)
  rw [e]; exact this

/-- A family that only moves a law `G` with a strictly log-concave density `g`: each row's term is strictly concave in the move. -/
theorem moved_strict {G g ψ y c : ℝ → ℝ} (K : LogConcaveLaw G g ψ) (falls : StrictAnti ψ) {d S : ℝ → ℝ → ℝ} (start : ∀ u, S u 0 = 1) (surv : ∀ u x, 0 < x → S u x = 1 - G (u + y x)) (dens : ∀ u x, 0 < x → d u x = c x * g (u + y x)) (c0 : ∀ x, 0 < x → 0 < c x)
    (up : ∀ x x', 0 < x → x < x' → y x < y x') {row : Row} (h : row.Plain) : StrictConcaveOn ℝ univ fun u => log (lawSeen (d u) (S u) row) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h
  cases seen with
  | failedAt x =>
    have hx : 0 < x := hl.1
    refine ((strict_moved (K.log_density_strictConcave falls) (y x)).add_const (log (c x))).congr fun u _ => ?_
    change log (g (u + y x)) + log (c x) = log (d u x)
    rw [dens u x hx, log_mul (c0 x hx).ne' (K.pos _).ne', add_comm]
  | running x =>
    have hx := hs x rfl
    refine (strict_moved (K.log_above_strictConcave falls) (y x)).congr fun u _ => ?_
    change log (1 - G (u + y x)) = log (S u x)
    rw [surv u x hx]
  | failedBy x =>
    have hx : 0 < x := hl.1
    refine (strict_moved (K.log_below_strictConcave falls) (y x)).congr fun u _ => ?_
    change log (G (u + y x)) = log (S u 0 - S u x)
    rw [start, surv u x hx, sub_sub_cancel]
  | failedBetween a b =>
    obtain ⟨h1, h2, -⟩ := hl
    have h1 : 0 ≤ a := h1
    have hb : 0 < b := h1.trans_lt h2
    rcases eq_or_lt_of_le h1 with e | e
    · subst e
      refine (strict_moved (K.log_below_strictConcave falls) (y b)).congr fun u _ => ?_
      change log (G (u + y b)) = log (S u 0 - S u b)
      rw [start, surv u b hb, sub_sub_cancel]
    · have o := up a b e h2
      refine ⟨convex_univ, fun u _ v _ hne α β hα hβ hab => ?_⟩
      have k := (K.log_range_strictConcave falls).2 (x := (u + y a, u + y b)) (by change u + y a < u + y b; linarith) (y := (v + y a, v + y b)) (by change v + y a < v + y b; linarith) (fun q => hne (by simpa using congrArg Prod.fst q)) hα hβ hab
      have form : ∀ w, log (lawSeen (d w) (S w) ⟨.failedBetween a b, 0, ⊤, n⟩) = log (G (w + y b) - G (w + y a)) := fun w => by
        change log (S w a - S w b) = _
        rw [surv w a e, surv w b hb]; congr 1; ring
      simp only [form]
      simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul] at k ⊢
      rw [show α * u + β * v + y b = α * (u + y b) + β * (v + y b) by linear_combination (-(y b)) * hab, show α * u + β * v + y a = α * (u + y a) + β * (v + y a) by linear_combination (-(y a)) * hab]
      exact k

/-- With such rows, one at least, a place where the slope of the log-likelihood is zero is strictly the best. -/
lemma flat_strict {d S : ℝ → ℝ → ℝ} (start : ∀ u, S u 0 = 1) (h : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) (one : ∀ row ∈ rows, StrictConcaveOn ℝ univ fun u => log (lawSeen (d u) (S u) row)) {u : ℝ} (flat : HasDerivAt (fun u => lawLogLik (d u) (S u) rows) 0 u) {v : ℝ} (hne : v ≠ u) :
    lawLogLik (d v) (S v) rows < lawLogLik (d u) (S u) rows := by
  have e : ∀ u, lawLogLik (d u) (S u) rows = (rows.map fun row => row.n * log (lawSeen (d u) (S u) row)).sum := fun u => lawLogLik_whole h (start u)
  have conc : StrictConcaveOn ℝ univ fun u => lawLogLik (d u) (S u) rows := by
    refine ⟨convex_univ, fun x _ y _ hne a b ha hb hab => ?_⟩
    simp only [e, smul_eq_mul]
    obtain ⟨row, hr⟩ := List.exists_mem_of_ne_nil _ ne
    rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
    have each : ∀ row ∈ rows, a * (row.n * log (lawSeen (d x) (S x) row)) + b * (row.n * log (lawSeen (d y) (S y) row)) < row.n * log (lawSeen (d (a * x + b * y)) (S (a * x + b * y)) row) := fun row hr => by
      have := mul_lt_mul_of_pos_left ((one row hr).2 (mem_univ x) (mem_univ y) hne ha hb hab) (h row hr).1.1
      simp only [smul_eq_mul] at this; linarith
    exact List.sum_lt_sum _ _ (fun row hr => (each row hr).le) ⟨row, hr, each row hr⟩
  have top := GeneralBest.highest_of_flat (x := u) conc.concaveOn (mem_univ _) fun y _ => by
    have l : HasDerivAt (fun t : ℝ => u + t • (y - u)) (y - u) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - u)).const_add u
    have s : HasDerivAt (fun u => lawLogLik (d u) (S u) rows) 0 ((fun t : ℝ => u + t • (y - u)) 0) := by simpa using flat
    have := HasDerivAt.comp (0 : ℝ) s l
    rw [zero_mul] at this; exact this
  have key := GeneralBest.highest_lt conc top (mem_univ v) hne
  exact key

/-- A slope of zero in the rate is one in its log. -/
lemma flat_log {f : ℝ → ℝ} {r : ℝ} (hr : 0 < r) (flat : HasDerivAt f 0 r) : HasDerivAt (fun u => f (exp u)) 0 (log r) := by
  have a : HasDerivAt f 0 (exp (log r)) := by rwa [exp_log hr]
  have := HasDerivAt.comp (log r) a (hasDerivAt_exp (log r))
  rw [zero_mul] at this; exact this

/-- **Theorem 7a** of gamma_beta_gompertz.rst for the Gompertz with its shape held at `b`, any number, and any rows without late entry, one at least: a rate at which the slope of the log-likelihood is zero is the best, and every other is lower. -/
theorem gompertz_shape_held_one (b : ℝ) (h : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) {r : ℝ} (hr : 0 < r) (flat : HasDerivAt (fun r => lawLogLik (gompDens b r) (gompSurv b r) rows) 0 r) {r' : ℝ} (hr' : 0 < r') (hne : r' ≠ r) :
    lawLogLik (gompDens b r') (gompSurv b r') rows < lawLogLik (gompDens b r) (gompSurv b r) rows := by
  have k := flat_strict (d := fun u => gompDens b (exp u)) (S := fun u => gompSurv b (exp u)) (fun u => surv_start b _) h ne (fun row hq => moved_strict (y := fun x => log (unitHaz b x)) (c := fun x => exp (b * x) / unitHaz b x) sev_law sev_slope_falls (fun u => surv_start b _)
    (fun u x hx => by rw [surv_scale, exp_add, exp_log (unit_pos b hx)]; ring)
    (fun u x hx => by
      have W := unit_pos b hx
      unfold gompDens
      rw [haz_scale, exp_sub, exp_add, exp_log W, exp_neg]; field_simp)
    (fun x hx => div_pos (exp_pos _) (unit_pos b hx)) (fun x x' hx hxx => log_lt_log (unit_pos b hx) (haz_mono one_pos hxx)) (h row hq)) (flat_log hr flat) (v := log r') fun e => hne (log_injOn_pos hr' hr e)
  simpa only [exp_log hr, exp_log hr'] using k

/-- **Theorem 7a** of gamma_beta_gompertz.rst for the Gamma with its shape held, any rows without late entry, one at least: a rate at which the slope of the log-likelihood is zero is the best, and every other is lower. -/
theorem gamma_shape_held_one {k : ℝ} (hk : 0 < k) (h : ∀ row ∈ rows, row.Plain) (ne : rows ≠ []) {r : ℝ} (hr : 0 < r) (flat : HasDerivAt (fun r => gammaLogLik rows k r) 0 r) {r' : ℝ} (hr' : 0 < r') (hne : r' ≠ r) :
    gammaLogLik rows k r' < gammaLogLik rows k r := by
  have pos : ∀ (u : ℝ) {x : ℝ}, 0 < x → log (x * exp u / k) = u + (log x - log k) := fun u x hx => by
    rw [log_div (mul_pos hx (exp_pos u)).ne' hk.ne', log_mul hx.ne' (exp_pos u).ne', log_exp]; ring
  have q := flat_strict (d := fun u => gammaDens k (exp u)) (S := fun u => gammaSurv k (exp u)) (fun u => gammaSurv_zero hk (exp_pos u)) h ne (fun row hq => moved_strict (y := fun x => log x - log k) (c := fun x => x⁻¹) (GammaBetaGompertzGammaOneSided.core_law hk) (fun x y h => mul_lt_mul_of_pos_left (by linarith [exp_lt_exp.2 h]) hk) (fun u => gammaSurv_zero hk (exp_pos u))
    (fun u x hx => by rw [surv_above hk (exp_pos u) hx, pos u hx]; ring)
    (fun u x hx => by rw [dens_core hk (exp_pos u) hx, pos u hx]; field_simp)
    (fun x hx => inv_pos.2 hx) (fun x x' hx hxx => by have := log_lt_log hx hxx; linarith) (h row hq)) (flat_log hr flat) (v := log r') fun e => hne (log_injOn_pos hr' hr e)
  simp only [exp_log hr, exp_log hr'] at q; exact q

end Surpyval.GammaBetaGompertzHeld

#print axioms Surpyval.GammaBetaGompertzHeld.gompertz_shape_held_one
#print axioms Surpyval.GammaBetaGompertzHeld.gamma_shape_held_one
