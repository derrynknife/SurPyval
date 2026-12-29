import SurpyvalProofs.GammaBetaGompertzBendsRows

/-!
# Lemma 7, in the package's terms

`docs/proofs/gamma_beta_gompertz.rst`, Lemma 7. `leastBend k r δ row` is the page's bound for a row at the shape `k` and the rate `r`, written with the density and the chances of the Gamma. While the log of the rate moves by at most `δ`, the second derivative of the row's term is at least that far below 0.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzBends

open GammaDirectLaw GammaBetaGompertzHeld GammaBetaGompertzSharper

variable {k r x δ e : ℝ}

/-- The mean of `(r x)^j` over the ages from `a` to `b`, given that the unit failed there. -/
noncomputable def meanIn (k r : ℝ) (j : ℕ) (a b : ℝ) : ℝ := (∫ x in Ioc a b, (r * x) ^ j * gammaDens k r x) / ∫ x in Ioc a b, gammaDens k r x

/-- The page's `A` and `q` for a unit still running at `x`, and for one found failed by `x`. -/
noncomputable def runA (k r x : ℝ) : ℝ := x * gammaDens k r x / gammaSurv k r x
noncomputable def runQ (k r x : ℝ) : ℝ := runA k r x + k - r * x
noncomputable def failA (k r x : ℝ) : ℝ := x * gammaDens k r x / (1 - gammaSurv k r x)
noncomputable def failQ (k r x : ℝ) : ℝ := failA k r x + r * x - k

open Classical in
/-- The page's bounds: how small the size of the second derivative of a row's term can get. -/
noncomputable def leastBend (k r δ : ℝ) (row : Row) : ℝ := match row.seen with
  | .failedAt x => r * x * exp (-δ)
  | .running x => runA k r x * exp (-(δ * max k 1)) * if 1 ≤ k then max (runQ k r x - r * x * (exp δ - 1)) 1 else max (runQ k r x * exp (-(δ * runA k r x))) k
  | .failedBy x => max (failA k r x * exp (-(δ * (r * x * exp δ))) * (failQ k r x - r * x * (1 - exp (-δ)))) 0
  | .failedBetween a b => if a = 0 then max (failA k r b * exp (-(δ * (r * b * exp δ))) * (failQ k r b - r * b * (1 - exp (-δ)))) 0
      else max ((meanIn k r 1 a b - (meanIn k r 2 a b - meanIn k r 1 a b ^ 2)) * exp (-δ) - (2 + (r * b - r * a) * exp δ) * ((r * b - r * a) * exp δ) ^ 2 / 4 * (1 - exp (-δ))) 0

lemma tilt_dens (k v : ℝ) : tilt (fun y => exp (-exp y)) k v = dens k v := by unfold tilt dens; rw [← exp_add, sub_eq_add_neg]

/-- The chances and the density of a Gamma in these terms. -/
lemma gamma_later (hk : 0 < k) (hr : 0 < r) (hx : 0 < x) : gammaSurv k r x = later k (log (r * x)) / Gamma k ∧ x * gammaDens k r x = dens k (log (r * x)) / Gamma k ∧ 1 - gammaSurv k r x = sooner k (log (r * x)) / Gamma k := by
  have G := Gamma_pos_of_pos hk
  have a : gammaSurv k r x = later k (log (r * x)) / Gamma k := by
    have h := (exp_change hr (gamma_change (k := k) hr) (Ioi (log (r * x))) measurableSet_Ioi).2
    rw [image_above hr hx, integral_div] at h
    simp only [tilt_dens] at h; exact h
  have t : ∫ v, dens k v = Gamma k := by
    have h := (exp_change hr (gamma_change (k := k) hr) univ MeasurableSet.univ).2
    rw [image_whole hr, setIntegral_univ, integral_div] at h
    simp only [tilt_dens] at h
    have q : ∫ x in Ioi 0, gammaDens k r x = 1 := gammaSurv_zero hk hr
    rw [q, eq_div_iff G.ne'] at h; linarith
  refine ⟨a, ?_, ?_⟩
  · have h := gamma_change (k := k) hr (log (r * x))
    rw [exp_log (by positivity), mul_div_cancel_left₀ _ hr.ne', tilt_dens] at h; exact h
  · have := total hk (log (r * x))
    rw [t] at this
    rw [a, ← this]; have : sooner k (log (r * x)) + later k (log (r * x)) ≠ 0 := by rw [this]; exact G.ne'
    field_simp; ring

lemma run_terms (hk : 0 < k) (hr : 0 < r) (hx : 0 < x) : runA k r x = late k (log (r * x)) ∧ runQ k r x = left k (log (r * x)) ∧ failA k r x = soon k (log (r * x)) ∧ failQ k r x = gone k (log (r * x)) := by
  have G := (Gamma_pos_of_pos hk).ne'
  obtain ⟨a, b, c⟩ := gamma_later hk hr hx
  have l := (later_pos hk (log (r * x))).ne'
  have s := (sooner_pos hk (log (r * x))).ne'
  have e1 : runA k r x = late k (log (r * x)) := by unfold runA late; rw [a, b]; field_simp
  have e2 : failA k r x = soon k (log (r * x)) := by unfold failA soon; rw [c, b]; field_simp
  have z : exp (log (r * x)) = r * x := exp_log (by positivity)
  exact ⟨e1, by unfold runQ left; rw [e1, z], e2, by unfold failQ gone; rw [e2, z]⟩

lemma mean_terms (hk : 0 < k) (hr : 0 < r) {a b : ℝ} (ha : 0 < a) (hab : a < b) (j : ℕ) : meanIn k r j a b = moment k j (log (r * a)) (log (r * b)) / moment k 0 (log (r * a)) (log (r * b)) := by
  have hb := ha.trans hab
  have G := (Gamma_pos_of_pos hk).ne'
  have lt : log (r * a) < log (r * b) := log_lt_log (by positivity) (mul_lt_mul_of_pos_left hab hr)
  have im : (fun u => exp u / r) '' Ioc (log (r * a)) (log (r * b)) = Ioc a b := by
    ext z; simp only [mem_image, mem_Ioc]; constructor
    · rintro ⟨u, ⟨h1, h2⟩, rfl⟩
      rw [log_lt_iff_lt_exp (by positivity)] at h1
      rw [le_log_iff_exp_le (by positivity)] at h2
      exact ⟨by rw [lt_div_iff₀ hr]; linarith, by rw [div_le_iff₀ hr]; linarith⟩
    · rintro ⟨h1, h2⟩
      have z0 := ha.trans h1
      exact ⟨log (r * z), ⟨log_lt_log (by positivity) (mul_lt_mul_of_pos_left h1 hr), log_le_log (by positivity) (mul_le_mul_of_nonneg_left h2 hr.le)⟩, by rw [exp_log (by positivity)]; field_simp⟩
  have one : ∀ j : ℕ, ∫ x in Ioc a b, (r * x) ^ j * gammaDens k r x = moment k j (log (r * a)) (log (r * b)) / Gamma k := fun j => by
    have h := (exp_change (f := fun x => (r * x) ^ j * gammaDens k r x) (g := fun u => exp u ^ j * dens k u / Gamma k) hr (fun u => by
      have := gamma_change (k := k) hr u
      rw [tilt_dens] at this
      rw [mul_div_cancel₀ _ hr.ne']
      calc _ = exp u ^ j * (exp u / r * gammaDens k r (exp u / r)) := by ring
        _ = _ := by rw [this]; ring) (Ioc (log (r * a)) (log (r * b))) measurableSet_Ioc).2
    rw [im, integral_div, ← moment_eq hk j lt.le] at h; exact h
  have z := one 0
  simp only [pow_zero, one_mul] at z
  unfold meanIn
  rw [one j, z]; field_simp

lemma at_shift (hr : 0 < r) (hx : 0 < x) (v : ℝ) : log (r * exp v * x) = log (r * x) + v := by
  rw [show r * exp v * x = r * x * exp v by ring, log_mul (by positivity) (exp_pos v).ne', log_exp]

lemma shift_move (c v : ℝ) : HasDerivAt (fun v => c + v) 1 v := (hasDerivAt_id v).const_add c

lemma shifted (f : ℝ → ℝ) {f' c v : ℝ} (d : HasDerivAt f f' (c + v)) : HasDerivAt (fun v => f (c + v)) f' v := by
  have := HasDerivAt.comp v d (shift_move c v); rwa [mul_one] at this

/-- What is proved of each kind of row: a slope, a second derivative `-c`, and `c` at least the bound `B`. -/
def Bends (term : ℝ → ℝ) (e B : ℝ) : Prop := ∃ (slope : ℝ → ℝ) (c : ℝ), (∀ v, HasDerivAt term (slope v) v) ∧ HasDerivAt slope (-c) e ∧ B ≤ c

lemma found_bends (hk : 0 < k) (hr : 0 < r) (he : |e| ≤ δ) (hx : 0 < x) : Bends (fun v => log (1 - gammaSurv k (r * exp v) x)) e (max (failA k r x * exp (-(δ * (r * x * exp δ))) * (failQ k r x - r * x * (1 - exp (-δ)))) 0) := by
  have G := Gamma_pos_of_pos hk
  obtain ⟨-, -, e3, e4⟩ := run_terms hk hr hx
  have form : (fun v => log (1 - gammaSurv k (r * exp v) x)) = fun v => log (sooner k (log (r * x) + v)) - log (Gamma k) := funext fun v => by
    rw [(gamma_later hk (by positivity : 0 < r * exp v) hx).2.2, at_shift hr hx v, log_div (sooner_pos hk _).ne' G.ne']
  have z : exp (log (r * x)) = r * x := exp_log (by positivity)
  rw [form, e3, e4, ← z]
  generalize log (r * x) = y
  rw [log_exp]
  have a := soon_move (y := y) hk he
  have b := gone_move (y := y) hk he
  have p := mul_pos (soon_pos hk (y + e)) (gone_between hk (y + e)).1
  refine ⟨fun v => soon k (y + v), soon k (y + e) * gone k (y + e), fun v => ?_, (shifted (soon k) (soon_slope hk (y + e))).congr_deriv (by ring), ?_⟩
  · exact (((shifted (sooner k) (sooner_slope hk (y + v))).log (sooner_pos hk _).ne').sub_const _)
  · refine max_le ?_ p.le
    by_cases q : 0 ≤ gone k y - exp y * (1 - exp (-δ))
    · exact mul_le_mul a b q (soon_pos hk _).le
    · exact (mul_nonpos_of_nonneg_of_nonpos (mul_pos (soon_pos hk y) (exp_pos _)).le (not_le.1 q).le).trans p.le

lemma exact_bends (hk : 0 < k) (hr : 0 < r) (he : |e| ≤ δ) (hx : 0 < x) : Bends (fun v => log (gammaDens k (r * exp v) x)) e (r * x * exp (-δ)) := by
  have G := Gamma_pos_of_pos hk
  obtain ⟨h1, h2⟩ := abs_le.1 he
  have form : (fun v => log (gammaDens k (r * exp v) x)) = fun v => (k * (log (r * x) + v) - exp (log (r * x) + v)) - (log (Gamma k) + log x) := funext fun v => by
    have q := (gamma_later hk (by positivity : 0 < r * exp v) hx).2.1
    rw [at_shift hr hx v] at q
    have : gammaDens k (r * exp v) x = dens k (log (r * x) + v) / (Gamma k * x) := by
      rw [eq_div_iff (by positivity), mul_comm (Gamma k), ← mul_assoc, mul_comm _ x, q, div_mul_cancel₀ _ G.ne']
    rw [this, log_div (dens_pos _ _).ne' (by positivity), log_mul G.ne' hx.ne']; unfold dens; rw [log_exp]
  have z : exp (log (r * x)) = r * x := exp_log (by positivity)
  rw [form, ← z]
  generalize log (r * x) = y
  rw [log_exp]
  refine ⟨fun v => k - exp (y + v), exp (y + e), fun v => ?_, ?_, ?_⟩
  · exact ((((shift_move y v).const_mul k).sub ((shift_move y v).exp)).sub_const _).congr_deriv (by ring)
  · exact ((shift_move y e).exp.const_sub k).congr_deriv (by ring)
  · rw [← exp_add]; exact exp_le_exp.2 (by linarith)

lemma running_bends (hk : 0 < k) (hr : 0 < r) (he : |e| ≤ δ) (hx : 0 < x) : Bends (fun v => log (gammaSurv k (r * exp v) x)) e
    (runA k r x * exp (-(δ * max k 1)) * if 1 ≤ k then max (runQ k r x - r * x * (exp δ - 1)) 1 else max (runQ k r x * exp (-(δ * runA k r x))) k) := by
  have G := Gamma_pos_of_pos hk
  obtain ⟨e1, e2, -, -⟩ := run_terms hk hr hx
  have form : (fun v => log (gammaSurv k (r * exp v) x)) = fun v => log (later k (log (r * x) + v)) - log (Gamma k) := funext fun v => by
    rw [(gamma_later hk (by positivity : 0 < r * exp v) hx).1, at_shift hr hx v, log_div (later_pos hk _).ne' G.ne']
  have z : exp (log (r * x)) = r * x := exp_log (by positivity)
  rw [form, e1, e2, ← z]
  generalize log (r * x) = y
  rw [log_exp]
  have a := late_move (y := y) hk he
  have b := left_move (y := y) hk he
  refine ⟨fun v => -late k (y + v), late k (y + e) * left k (y + e), fun v => ?_, (shifted (late k) (late_slope hk (y + e))).neg, ?_⟩
  · refine (((shifted (later k) (later_slope hk (y + v))).log (later_pos hk _).ne').sub_const _).congr_deriv ?_
    unfold late; ring
  · split_ifs with c
    · exact mul_le_mul a (b.1 c) (by have := le_max_right (left k y - exp y * (exp δ - 1)) 1; linarith) (late_pos hk _).le
    · exact mul_le_mul a (b.2 (not_le.1 c).le) (hk.le.trans (le_max_right _ _)) (late_pos hk _).le

lemma between_bends (hk : 0 < k) (hr : 0 < r) (he : |e| ≤ δ) {a b : ℝ} (ha : 0 < a) (hab : a < b) : Bends (fun v => log (gammaSurv k (r * exp v) a - gammaSurv k (r * exp v) b)) e
    (max ((meanIn k r 1 a b - (meanIn k r 2 a b - meanIn k r 1 a b ^ 2)) * exp (-δ) - (2 + (r * b - r * a) * exp δ) * ((r * b - r * a) * exp δ) ^ 2 / 4 * (1 - exp (-δ))) 0) := by
  have G := Gamma_pos_of_pos hk
  have hb := ha.trans hab
  have lt : log (r * a) < log (r * b) := log_lt_log (by positivity) (mul_lt_mul_of_pos_left hab hr)
  have form : (fun v => log (gammaSurv k (r * exp v) a - gammaSurv k (r * exp v) b)) = fun v => log (moment k 0 (log (r * a) + v) (log (r * b) + v)) - log (Gamma k) := funext fun v => by
    have q1 := (gamma_later hk (by positivity : 0 < r * exp v) ha).2.2
    have q2 := (gamma_later hk (by positivity : 0 < r * exp v) hb).2.2
    rw [at_shift hr ha v] at q1
    rw [at_shift hr hb v] at q2
    have : gammaSurv k (r * exp v) a - gammaSurv k (r * exp v) b = moment k 0 (log (r * a) + v) (log (r * b) + v) / Gamma k := by
      unfold moment; simp only [Nat.cast_zero, add_zero]; rw [sub_div, ← q1, ← q2]; ring
    rw [this, log_div (moment_pos hk 0 (by linarith)).ne' G.ne']
  have z1 : exp (log (r * a)) = r * a := exp_log (by positivity)
  have z2 : exp (log (r * b)) = r * b := exp_log (by positivity)
  rw [form, mean_terms hk hr ha hab 1, mean_terms hk hr ha hab 2, ← z1, ← z2]
  generalize log (r * a) = y₁ at *
  generalize log (r * b) = y₂ at *
  simp only [log_exp]
  exact ⟨fun v => k - moment k 1 (y₁ + v) (y₂ + v) / moment k 0 (y₁ + v) (y₂ + v), inside k (y₁ + e) (y₂ + e), fun v => (chance_slope hk lt v).sub_const _, (means_slope hk lt e).1.const_sub k, max_le (inside_move hk lt he) (inside_nonneg hk lt e)⟩

/-- **Lemma 7** of gamma_beta_gompertz.rst. A Gamma of the shape `k` and the rate `r`, and any row without truncation. While the log of the rate moves by at most `δ`, the row's term has a second derivative in it, and that is at most minus the page's bound. -/
theorem gamma_row_bends (hk : 0 < k) (hr : 0 < r) {row : Row} (h : row.Plain) (he : |e| ≤ δ) : ∃ (slope : ℝ → ℝ) (c : ℝ), (∀ v, HasDerivAt (fun v => log (lawSeen (gammaDens k (r * exp v)) (gammaSurv k (r * exp v)) row)) (slope v) v) ∧ HasDerivAt slope (-c) e ∧ leastBend k r δ row ≤ c := by
  obtain ⟨seen, l, w, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := h
  have zero : ∀ x, (fun v => log (gammaSurv k (r * exp v) 0 - gammaSurv k (r * exp v) x)) = fun v => log (1 - gammaSurv k (r * exp v) x) := fun x => funext fun v => by
    rw [gammaSurv_zero hk (by positivity)]
  cases seen with
  | failedAt x => exact exact_bends hk hr he hl.1
  | running x => exact running_bends hk hr he (hs x rfl)
  | failedBy x =>
    have q := found_bends hk hr he hl.1
    rw [← zero] at q; exact q
  | failedBetween a b =>
    by_cases z : a = 0
    · subst z
      have q := found_bends hk hr he hl.2.1
      rw [← zero] at q
      obtain ⟨s, c, d1, d2, d3⟩ := q
      exact ⟨s, c, d1, d2, by simpa [leastBend] using d3⟩
    · obtain ⟨s, c, d1, d2, d3⟩ := between_bends hk hr he (lt_of_le_of_ne hl.1 (Ne.symm z)) hl.2.1
      exact ⟨s, c, d1, d2, by simpa [leastBend, z] using d3⟩

end Surpyval.GammaBetaGompertzBends

#print axioms Surpyval.GammaBetaGompertzBends.gamma_row_bends
