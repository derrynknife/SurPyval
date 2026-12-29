import SurpyvalProofs.RecurrentFrailtyMoments
import SurpyvalProofs.RecurrentFrailtySpread
import SurpyvalProofs.RecurrentFrailtyJ

/-!
# Recurrent events with a log-normal frailty: next to a variance of 0

Lemma 7 (a) of `recurrent_frailty.rst`: the slope of what a cluster adds in the variance (the heat equation),
a bound on the variance of `x = u A`, and the bound on `J` that they give.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.RecurrentFrailtyCeiling Surpyval.RecurrentFrailtyMoments

namespace Surpyval.RecurrentFrailtyHeat

variable {θ : ℝ}

/-! ## The slope in the variance -/

lemma sq_le_exps (w : ℝ) : w ^ 2 ≤ 2 * (exp w + exp (-w)) := by
  rcases le_total 0 w with h | h
  · have := quadratic_le_exp_of_nonneg h; have := exp_pos (-w); nlinarith
  · have := quadratic_le_exp_of_nonneg (neg_nonneg.2 h); have := exp_pos w; nlinarith

lemma sq_post_integrable (hθ : 0 < θ) (n : ℕ) (l : ℝ) : Integrable fun w => w ^ 2 * post n l θ w := by
  have h1 := (post_integrable hθ n l 1).1
  have h2 := (post_integrable hθ n l (-1)).1
  refine ((h1.add h2).const_mul 2).mono' (Continuous.aestronglyMeasurable (by unfold post; fun_prop))
    (ae_of_all _ fun w => ?_)
  have h3 := post_pos n l θ w
  rw [norm_of_nonneg (mul_nonneg (sq_nonneg _) h3.le)]
  refine (mul_le_mul_of_nonneg_right (sq_le_exps w) h3.le).trans (le_of_eq ?_)
  show _ = 2 * (exp (1 * w) * post n l θ w + exp (-1 * w) * post n l θ w)
  rw [one_mul, neg_one_mul]; ring

/-- The slope of the integral in the variance. -/
lemma raw_slope (hθ : 0 < θ) (n : ℕ) (l : ℝ) :
    HasDerivAt (fun θ => raw n l θ 0) (1 / (2 * θ ^ 2) * ∫ w, w ^ 2 * post n l θ w) θ := by
  have hx : ∀ θ', raw n l θ' 0 = ∫ w, post n l θ' w := fun θ' => by unfold raw; simp
  simp only [hx]
  have hmem : Ioo (θ / 2) (2 * θ) ∈ 𝓝 θ := Ioo_mem_nhds (by linarith) (by linarith)
  have h := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (x₀ := θ)
    (F := fun θ w => post n l θ w) (F' := fun θ w => 1 / (2 * θ ^ 2) * (w ^ 2 * post n l θ w))
    (s := Ioo (θ / 2) (2 * θ)) (bound := fun w => 2 / θ ^ 2 * (w ^ 2 * post n l (2 * θ) w)) hmem
    (Eventually.of_forall fun θ' => Continuous.aestronglyMeasurable (by unfold post; fun_prop))
    (by simpa using (post_integrable hθ n l 0).1)
    (Continuous.aestronglyMeasurable (by unfold post; fun_prop))
    (ae_of_all _ fun w θ' h' => ?_) ((sq_post_integrable (by positivity) n l).const_mul _)
    (ae_of_all _ fun w θ' h' => ?_)
  · have h2 := h.2
    rwa [integral_const_mul] at h2
  · have h1 : 0 < θ' := by linarith [h'.1]
    have h3 := post_pos n l θ' w
    rw [norm_of_nonneg (by positivity)]
    have h4 : 1 / (2 * θ' ^ 2) ≤ 2 / θ ^ 2 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [h'.1]
    have h5 : post n l θ' w ≤ post n l (2 * θ) w := by
      unfold post
      refine exp_le_exp.2 ?_
      have : 1 / (2 * θ) ≤ 1 / θ' := one_div_le_one_div_of_le h1 h'.2.le
      have := mul_le_mul_of_nonneg_right this (show 0 ≤ w ^ 2 / 2 by positivity)
      linarith
    exact mul_le_mul h4 (mul_le_mul_of_nonneg_left h5 (sq_nonneg _)) (by positivity) (by positivity)
  · have h1 : θ' ≠ 0 := by have := h'.1; intro h0; rw [h0] at this; linarith
    have hu : HasDerivAt (fun θ : ℝ => n * w - exp (w + l) - 1 / θ * (w ^ 2 / 2)) (1 / (2 * θ' ^ 2) * w ^ 2) θ' := by
      have := (((hasDerivAt_inv h1).mul_const (w ^ 2 / 2)).const_sub (n * w - exp (w + l)))
      simp only [one_div]
      refine this.congr_deriv ?_
      field_simp
    refine hu.exp.congr_deriv ?_
    show post n l θ' w * _ = _
    ring

/-- Integration by parts with `w` itself: `E [w ^ 2] / θ = 1 + n E w - E [w x]`. -/
lemma sq_by_parts (hθ : 0 < θ) (n : ℕ) (l : ℝ) :
    1 / θ * (∫ w, w ^ 2 * post n l θ w) = raw n l θ 0 + n * (∫ w, w * (exp (w + l) ^ 0 * post n l θ w)) -
      ∫ w, w * (exp (w + l) ^ 1 * post n l θ w) := by
  obtain ⟨i0, j0⟩ := raw_integrable hθ n l 0
  obtain ⟨-, j1⟩ := raw_integrable hθ n l 1
  have k := sq_post_integrable hθ n l
  have hd : ∀ w, HasDerivAt (fun w => w * (exp (w + l) ^ 0 * post n l θ w))
      ((exp (w + l) ^ 0 * post n l θ w + n * (w * (exp (w + l) ^ 0 * post n l θ w)) -
        w * (exp (w + l) ^ 1 * post n l θ w)) - 1 / θ * (w ^ 2 * post n l θ w)) w := fun w => by
    have h3 : HasDerivAt (fun w : ℝ => w ^ 2 / 2) w w := by
      have := (hasDerivAt_pow 2 w).div_const 2
      refine this.congr_deriv ?_
      push_cast; ring
    have hu : HasDerivAt (fun w : ℝ => n * w - exp (w + l) - 1 / θ * (w ^ 2 / 2))
        (n * 1 - exp (w + l) * 1 - 1 / θ * w) w :=
      ((((hasDerivAt_id' w).const_mul (n : ℝ)).sub ((hasDerivAt_id' w).add_const l).exp).sub (h3.const_mul (1 / θ)))
    have h4 := (hasDerivAt_id' w).mul hu.exp
    simp only [pow_zero, one_mul, pow_one]
    refine h4.congr_deriv ?_
    show 1 * post n l θ w + w * (post n l θ w * _) = _
    ring
  have a1 : Integrable fun w => exp (w + l) ^ 0 * post n l θ w + n * (w * (exp (w + l) ^ 0 * post n l θ w)) :=
    i0.add (j0.const_mul _)
  have a2 : Integrable fun w => exp (w + l) ^ 0 * post n l θ w + n * (w * (exp (w + l) ^ 0 * post n l θ w)) -
      w * (exp (w + l) ^ 1 * post n l θ w) := a1.sub j1
  have a3 : Integrable fun w => (exp (w + l) ^ 0 * post n l θ w + n * (w * (exp (w + l) ^ 0 * post n l θ w)) -
      w * (exp (w + l) ^ 1 * post n l θ w)) - 1 / θ * (w ^ 2 * post n l θ w) := a2.sub (k.const_mul _)
  have h := integral_eq_zero_of_hasDerivAt_of_integrable hd a3 j0
  rw [integral_sub a2 (k.const_mul _), integral_sub a1 j1, integral_add i0 (j0.const_mul _), integral_const_mul,
    integral_const_mul] at h
  have h : raw n l θ 0 + n * (∫ w, w * (exp (w + l) ^ 0 * post n l θ w)) -
    (∫ w, w * (exp (w + l) ^ 1 * post n l θ w)) - 1 / θ * (∫ w, w ^ 2 * post n l θ w) = 0 := h
  linarith

/-- **The heat equation in the proof of Lemma 7 (a)** of recurrent_frailty.rst: the slope of what a cluster
adds in the variance is `((n - m) ^ 2 - V) / 2`, for `m = A E[u | data]`. -/
theorem recurrent_lognormal_heat (hθ : 0 < θ) (n : ℕ) (l : ℝ) :
    HasDerivAt (fun θ => psi (lognormalLaw θ) n (exp l))
      (((n - pull (lognormalLaw θ) n (exp l)) ^ 2 - second (lognormalLaw θ) n l) / 2) θ := by
  have h0 : ∀ θ', 0 < θ' → psi (lognormalLaw θ') n (exp l) =
      -(1 / 2 * log θ') - 1 / 2 * log (2 * π) + log (raw n l θ' 0) := fun θ' h' => by
    have h1 := FrailtyCeiling.lognormal_mixes.mean (1 / θ') (by positivity) fun u => u ^ n * exp (-(u * exp l))
    rw [one_div_one_div] at h1
    have h2 : FrailtyCeiling.inner (fun _ => 0) (fun w => w ^ 2 / 2) (fun u => u ^ n * exp (-(u * exp l))) (1 / θ') =
        raw n l θ' 0 := by
      refine integral_congr_ae (ae_of_all _ fun w => ?_)
      simp only [post, exp_zero, mul_one, pow_zero, one_mul]
      simp only [← exp_natCast_mul, ← exp_add]
      ring_nf
    rw [psi, mass, h1, h2, log_mul (exp_pos _).ne' (raw_pos h' n l 0).ne', log_exp, one_div θ', log_inv]
    ring
  have hr := raw_pos hθ n l 0
  have h1 := (((hasDerivAt_log hθ.ne').const_mul (1 / 2)).neg.sub_const (1 / 2 * log (2 * π))).add
    ((raw_slope hθ n l).log hr.ne')
  refine (h1.congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [lt_mem_nhds hθ] with θ' h' using h0 θ' h'
  · have m1 : moment (lognormalLaw θ) n 1 l = pull (lognormalLaw θ) n (exp l) := moment_one _ n l
    have b0 := by_parts hθ n l 0
    have b1 := by_parts hθ n l 1
    have b2 := sq_by_parts hθ n l
    unfold second
    rw [← m1, moment_raw hθ, moment_raw hθ]
    set W2 := ∫ w, w ^ 2 * post n l θ w
    set W1 := ∫ w, w * (exp (w + l) ^ 1 * post n l θ w)
    set W0 := ∫ w, w * (exp (w + l) ^ 0 * post n l θ w)
    simp only [Nat.cast_zero, zero_add, Nat.cast_one] at b0 b1
    set F0 := raw n l θ 0
    set F1 := raw n l θ 1
    set F2 := raw n l θ (1 + 1)
    have c0 : W0 = θ * (n * F0 - F1) := by field_simp at b0; linarith
    have c1 : W1 = θ * ((1 + n) * F1 - F2) := by field_simp at b1; linarith
    have c2 : W2 = θ * (F0 + n * W0 - W1) := by field_simp at b2; linarith
    rw [c2, c0, c1]
    field_simp; ring

/-! ## The variance of `x`, by its own slope -/

/-- Let `f`, `G` and `h` have the slopes `f'`, `G'` and `h'` with `f' ^ 2 ≤ G' h'`, the last two above 0. Then
the square of a step of `f` is at most the product of the steps of `G` and `h`. -/
lemma steps_le {f G h f' G' h' : ℝ → ℝ} (df : ∀ w, HasDerivAt f (f' w) w) (dG : ∀ w, HasDerivAt G (G' w) w)
    (dh : ∀ w, HasDerivAt h (h' w) w) (pG : ∀ w, 0 < G' w) (ph : ∀ w, 0 < h' w)
    (hle : ∀ w, f' w ^ 2 ≤ G' w * h' w) (y w : ℝ) : (f w - f y) ^ 2 ≤ (G w - G y) * (h w - h y) := by
  have mono : ∀ a b, a < b → (f b - f a) ^ 2 ≤ (G b - G a) * (h b - h a) := by
    intro a b hab
    have sG : 0 < G b - G a := sub_pos.2 (strictMono_of_deriv_pos (fun w => by rw [(dG w).deriv]; exact pG w) hab)
    have sh : 0 < h b - h a := sub_pos.2 (strictMono_of_deriv_pos (fun w => by rw [(dh w).deriv]; exact ph w) hab)
    set A := G b - G a
    set B := h b - h a
    set r := √(B / A) with hr
    have hr0 : 0 < r := sqrt_pos.2 (div_pos sh sG)
    have hr2 : r ^ 2 = B / A := sq_sqrt (div_pos sh sG).le
    -- `r G + h / r ± 2 f` rises
    have key : ∀ e : ℝ, e ^ 2 = 1 → e * (2 * (f b - f a)) ≤ r * A + B / r := by
      intro e he
      have hm : Monotone fun w => r * G w + h w / r - e * (2 * f w) := by
        have hd : ∀ w, HasDerivAt (fun w => r * G w + h w / r - e * (2 * f w))
            (r * G' w + h' w / r - e * (2 * f' w)) w := fun w =>
          (((dG w).const_mul r).add ((dh w).div_const r)).sub (((df w).const_mul 2).const_mul e)
        refine monotone_of_deriv_nonneg (fun w => (hd w).differentiableAt) fun w => ?_
        rw [(hd w).deriv]
        have h1 := pG w
        have h2 := ph w
        have h3 : (e * f' w) ^ 2 ≤ (r * G' w) * (h' w / r) := by
          rw [mul_pow, he, one_mul]; refine (hle w).trans (le_of_eq ?_); field_simp
        have h4 : 0 < r * G' w := by positivity
        have h5 : 0 < h' w / r := by positivity
        have h6 : e * f' w ≤ √((r * G' w) * (h' w / r)) := le_sqrt_of_sq_le h3
        have h7 : 2 * √((r * G' w) * (h' w / r)) ≤ r * G' w + h' w / r := by
          rw [sqrt_mul h4.le]
          have a1 := sq_sqrt h4.le
          have a2 := sq_sqrt h5.le
          nlinarith [sq_nonneg (√(r * G' w) - √(h' w / r))]
        linarith
      have := hm hab.le
      simp only at this
      have e1 : r * A + B / r - e * (2 * (f b - f a)) =
          (r * G b + h b / r - e * (2 * f b)) - (r * G a + h a / r - e * (2 * f a)) := by ring
      linarith
    have h1 := key 1 (by norm_num)
    have h2 := key (-1) (by norm_num)
    have h3 : r * A + B / r = 2 * (r * A) := by
      have : B = r ^ 2 * A := by rw [hr2]; field_simp
      rw [this]; field_simp; ring
    have h4 : |f b - f a| ≤ r * A := abs_le.2 ⟨by linarith, by linarith⟩
    calc (f b - f a) ^ 2 = |f b - f a| ^ 2 := (sq_abs _).symm
      _ ≤ (r * A) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) h4 2
      _ = r ^ 2 * A * A := by ring
      _ = A * B := by rw [hr2]; field_simp
  rcases lt_trichotomy y w with hyw | rfl | hyw
  · exact mono y w hyw
  · simp
  · have := mono w y hyw
    calc (f w - f y) ^ 2 = (f y - f w) ^ 2 := by ring
      _ ≤ _ := this
      _ = _ := by ring

/-- `Var x ≤ E [x ^ 2 / (x + 1 / θ)]`, without the constant: what the page takes from Brascamp and Lieb. -/
lemma var_le_mean (hθ : 0 < θ) (n : ℕ) (l : ℝ) :
    ∃ c, ∫ w, (exp (w + l) - c) ^ 2 * post n l θ w ≤
      ∫ w, exp (w + l) ^ 2 / (exp (w + l) + 1 / θ) * post n l θ w := by
  set k := 1 / θ with hk
  have hk0 : 0 < k := by positivity
  set x := fun w : ℝ => exp (w + l) with hx
  have hx0 : ∀ w, 0 < x w := fun w => exp_pos _
  have dx : ∀ w, HasDerivAt x (x w) w := fun w => by
    have := ((hasDerivAt_id' w).add_const l).exp
    rwa [mul_one] at this
  set G := fun w => x w - k * log (x w + k) with hG
  set h := fun w : ℝ => x w + k * w - n with hh
  have dG : ∀ w, HasDerivAt G (x w ^ 2 / (x w + k)) w := fun w => by
    have h1 := hx0 w
    refine ((dx w).sub ((((dx w).add_const k).log (by positivity)).const_mul k)).congr_deriv ?_
    field_simp; ring
  have dh : ∀ w, HasDerivAt h (x w + k) w := fun w => by
    refine (((dx w).add ((hasDerivAt_id' w).const_mul k)).sub_const (n : ℝ)).congr_deriv ?_
    ring
  -- where the density is highest
  obtain ⟨w₀, hw₀⟩ : ∃ w₀, h w₀ = 0 := by
    have hc : Continuous h := continuous_iff_continuousAt.2 fun w => (dh w).continuousAt
    have h1 : Tendsto h atTop atTop := by
      refine tendsto_atTop_mono (fun w => ?_) (tendsto_atTop_add_const_right atTop (-(n : ℝ)) (tendsto_id.const_mul_atTop hk0))
      simp only [hh, id]; linarith [hx0 w]
    have h2 : Tendsto h atBot atBot := by
      have a1 : Tendsto (fun w : ℝ => k * w + (exp l - n)) atBot atBot :=
        tendsto_atBot_add_const_right atBot _ (tendsto_id.const_mul_atBot hk0)
      refine tendsto_atBot_mono' atBot ?_ a1
      filter_upwards [eventually_le_atBot 0] with w hw
      have : x w ≤ exp l := exp_le_exp.2 (by linarith)
      simp only [hh]; linarith
    exact hc.surjective h1 h2 0
  have point := steps_le (f := x) (G := G) (h := h) dx dG dh (fun w => by have := hx0 w; positivity)
    (fun w => by have := hx0 w; positivity) (fun w => by
      have := hx0 w
      exact le_of_eq (by field_simp)) w₀
  obtain ⟨i0, j0⟩ := raw_integrable hθ n l 0
  obtain ⟨i1, j1⟩ := raw_integrable hθ n l 1
  obtain ⟨i2, -⟩ := raw_integrable hθ n l 2
  simp only [pow_zero, one_mul] at i0 j0
  simp only [pow_one] at i1 j1
  have pp := fun w => (post_pos n l θ w)
  have cp : Continuous (post n l θ) := by unfold post; fun_prop
  have cx : Continuous x := by simp only [hx]; fun_prop
  have cG : Continuous G := continuous_iff_continuousAt.2 fun w => (dG w).continuousAt
  have ch : Continuous h := continuous_iff_continuousAt.2 fun w => (dh w).continuousAt
  -- `|G| ≤ 2 x + c`
  set c := k * |log k| with hc
  have hGle : ∀ w, |G w| ≤ 2 * x w + c := fun w => by
    have h1 := hx0 w
    have h2 : log k ≤ log (x w + k) := log_le_log hk0 (by linarith)
    have h3 : log (x w + k) ≤ log k + x w / k := by
      have := log_le_sub_one_of_pos (show 0 < (x w + k) / k by positivity)
      rw [log_div (by positivity) hk0.ne'] at this
      have e : (x w + k) / k - 1 = x w / k := by field_simp; ring
      linarith
    have h4 : k * log (x w + k) ≤ k * log k + x w := by
      have := mul_le_mul_of_nonneg_left h3 hk0.le
      have e : k * (log k + x w / k) = k * log k + x w := by field_simp
      linarith
    have h5 := mul_le_mul_of_nonneg_left h2 hk0.le
    have h6 := mul_le_mul_of_nonneg_left (le_abs_self (log k)) hk0.le
    have h7 := mul_le_mul_of_nonneg_left (neg_abs_le (log k)) hk0.le
    simp only [hG]
    exact abs_le.2 ⟨by linarith, by linarith⟩
  have hc0 : 0 ≤ c := by positivity
  have iG : Integrable fun w => G w * post n l θ w := by
    refine ((i1.const_mul 2).add (i0.const_mul c)).mono' (cG.mul cp).aestronglyMeasurable (ae_of_all _ fun w => ?_)
    rw [norm_mul, norm_of_nonneg (pp w).le, norm_eq_abs]
    refine (mul_le_mul_of_nonneg_right (hGle w) (pp w).le).trans (le_of_eq ?_)
    show _ = 2 * (exp (w + l) * post n l θ w) + c * post n l θ w
    ring
  have iw : Integrable fun w => |w| * post n l θ w := by
    refine j0.norm.congr (ae_of_all _ fun w => ?_)
    simp only [norm_mul, norm_eq_abs, abs_of_pos (pp w)]
  have iwx : Integrable fun w => |w| * (exp (w + l) * post n l θ w) := by
    refine j1.norm.congr (ae_of_all _ fun w => ?_)
    simp only [norm_mul, norm_eq_abs, abs_of_pos (pp w), abs_of_pos (exp_pos (w + l))]
  have iGh : Integrable fun w => G w * h w * post n l θ w := by
    refine ((((i2.const_mul 2).add (iwx.const_mul (2 * k))).add ((i1.const_mul (2 * n + c)))).add
      ((iw.const_mul (c * k)).add (i0.const_mul (c * n)))).mono' ((cG.mul ch).mul cp).aestronglyMeasurable
      (ae_of_all _ fun w => ?_)
    have h1 : |h w| ≤ x w + k * |w| + n := by
      simp only [hh]
      have h2 := mul_le_mul_of_nonneg_left (le_abs_self w) hk0.le
      have h3 := mul_le_mul_of_nonneg_left (neg_abs_le w) hk0.le
      have h4 := hx0 w
      have h5 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
      exact abs_le.2 ⟨by linarith, by linarith⟩
    rw [norm_mul, norm_mul, norm_of_nonneg (pp w).le, norm_eq_abs, norm_eq_abs]
    refine (mul_le_mul_of_nonneg_right (mul_le_mul (hGle w) h1 (abs_nonneg _)
      (by have := hx0 w; linarith)) (pp w).le).trans (le_of_eq ?_)
    show _ = 2 * (exp (w + l) ^ 2 * post n l θ w) + 2 * k * (|w| * (exp (w + l) * post n l θ w)) +
      (2 * n + c) * (exp (w + l) * post n l θ w) + (c * k * (|w| * post n l θ w) + c * n * post n l θ w)
    simp only [hx]; ring
  have iG' : Integrable fun w => x w ^ 2 / (x w + k) * post n l θ w := by
    refine i1.mono' (Continuous.aestronglyMeasurable ((Continuous.div (cx.pow 2) (cx.add continuous_const)
      fun w => (add_pos (hx0 w) hk0).ne').mul cp)) (ae_of_all _ fun w => ?_)
    have h1 := hx0 w
    rw [norm_mul, norm_of_nonneg (pp w).le, norm_of_nonneg (by positivity)]
    refine mul_le_mul_of_nonneg_right ?_ (pp w).le
    rw [div_le_iff₀ (by positivity)]; nlinarith
  have dp : ∀ w, HasDerivAt (post n l θ) (-(h w * post n l θ w)) w := fun w => by
    have h3 : HasDerivAt (fun w : ℝ => w ^ 2 / 2) w w := by
      refine ((hasDerivAt_pow 2 w).div_const 2).congr_deriv ?_
      push_cast; ring
    have hu : HasDerivAt (fun w : ℝ => n * w - exp (w + l) - k * (w ^ 2 / 2)) (n * 1 - x w - k * w) w :=
      ((((hasDerivAt_id' w).const_mul (n : ℝ)).sub (dx w)).sub (h3.const_mul k))
    refine hu.exp.congr_deriv ?_
    show post n l θ w * _ = _
    simp only [hh]; ring
  -- by parts: `E [G h] = E G'` and `E h = 0`
  have byG : ∫ w, G w * h w * post n l θ w = ∫ w, x w ^ 2 / (x w + k) * post n l θ w := by
    have hd : ∀ w, HasDerivAt (fun w => G w * post n l θ w)
        (x w ^ 2 / (x w + k) * post n l θ w - G w * h w * post n l θ w) w := fun w =>
      ((dG w).mul (dp w)).congr_deriv (by ring)
    have := integral_eq_zero_of_hasDerivAt_of_integrable hd (iG'.sub iGh) iG
    rw [integral_sub iG' iGh] at this
    linarith
  have ih : Integrable fun w => h w * post n l θ w := by
    have : Integrable fun w => (exp (w + l) * post n l θ w + k * (w * post n l θ w)) - n * post n l θ w :=
      (i1.add (j0.const_mul k)).sub (i0.const_mul (n : ℝ))
    refine this.congr (ae_of_all _ fun w => ?_)
    simp only [hh, hx]; ring
  have by1 : ∫ w, h w * post n l θ w = 0 := by
    have := integral_eq_zero_of_hasDerivAt_of_integrable (f := post n l θ) dp ih.neg i0
    rw [integral_neg] at this; linarith
  refine ⟨x w₀, ?_⟩
  have i3 : Integrable fun w => G w * h w * post n l θ w - G w₀ * (h w * post n l θ w) := iGh.sub (ih.const_mul _)
  have i4 : Integrable fun w => (exp (w + l) - x w₀) ^ 2 * post n l θ w := by
    have : Integrable fun w => exp (w + l) ^ 2 * post n l θ w - 2 * x w₀ * (exp (w + l) * post n l θ w) +
        x w₀ ^ 2 * post n l θ w := (i2.sub (i1.const_mul _)).add (i0.const_mul _)
    refine this.congr (ae_of_all _ fun w => ?_)
    simp only; ring
  calc _ ≤ ∫ w, (G w * h w * post n l θ w - G w₀ * (h w * post n l θ w)) := by
        refine integral_mono i4 i3 fun w => ?_
        have h1 := mul_le_mul_of_nonneg_right (point w) (pp w).le
        rw [hw₀, sub_zero] at h1
        refine h1.trans (le_of_eq ?_)
        ring
    _ = _ := by rw [integral_sub iGh (ih.const_mul _), integral_const_mul, by1, mul_zero, sub_zero, byG]

/-- **The bound on `V` in the proof of Lemma 7 (a)** of recurrent_frailty.rst: with `β = θ / (1 + θ m) ^ 2 < 1`,
`V ≥ m / (1 + θ m) - e`, where `e = θ m ^ 2 / (1 + θ m) * β / (1 - β)`. -/
theorem recurrent_lognormal_second_ge (hθ : 0 < θ) (n : ℕ) (l : ℝ) {m : ℝ}
    (hm : m = pull (lognormalLaw θ) n (exp l)) (hβ : θ / (1 + θ * m) ^ 2 < 1) :
    m / (1 + θ * m) - θ * m ^ 2 / (1 + θ * m) * (θ / (1 + θ * m) ^ 2 / (1 - θ / (1 + θ * m) ^ 2)) ≤
      second (lognormalLaw θ) n l := by
  have hμ := lognormalLaw_isFrailty θ
  have m1 : moment (lognormalLaw θ) n 1 l = m := by rw [hm]; exact moment_one _ n l
  have hm0 : 0 < m := by rw [← m1]; exact moment_pos hμ n 1 l
  obtain ⟨c, hc⟩ := var_le_mean hθ n l
  set k := 1 / θ with hk
  have hk0 : 0 < k := by positivity
  obtain ⟨i0, -⟩ := raw_integrable hθ n l 0
  obtain ⟨i1, -⟩ := raw_integrable hθ n l 1
  obtain ⟨i2, -⟩ := raw_integrable hθ n l 2
  have p0 := raw_pos hθ n l 0
  rw [moment_raw hθ, div_eq_iff p0.ne'] at m1
  set v2 := moment (lognormalLaw θ) n 2 l with hv2
  have m2 : raw n l θ 2 = v2 * raw n l θ 0 := by rw [hv2, moment_raw hθ]; field_simp
  -- the left side is at least the variance
  have lhs : ∫ w, (exp (w + l) - c) ^ 2 * post n l θ w = (v2 - 2 * c * m + c ^ 2) * raw n l θ 0 := by
    have e : ∀ w, (exp (w + l) - c) ^ 2 * post n l θ w = exp (w + l) ^ 2 * post n l θ w -
        2 * c * (exp (w + l) ^ 1 * post n l θ w) + c ^ 2 * (exp (w + l) ^ 0 * post n l θ w) := fun w => by ring
    have a1 : Integrable fun w => exp (w + l) ^ 2 * post n l θ w - 2 * c * (exp (w + l) ^ 1 * post n l θ w) :=
      i2.sub (i1.const_mul _)
    simp only [e]
    rw [integral_add a1 (i0.const_mul _), integral_sub i2 (i1.const_mul _), integral_const_mul, integral_const_mul]
    show raw n l θ 2 - 2 * c * raw n l θ 1 + c ^ 2 * raw n l θ 0 = _
    rw [m1, m2]; ring
  set β := k / (m + k) ^ 2 with hβd
  -- the right side by the tangent of `x / (x + k)` at `m`
  have rhs : ∫ w, exp (w + l) ^ 2 / (exp (w + l) + k) * post n l θ w ≤
      (m ^ 2 / (m + k) ^ 2 * m + β * v2) * raw n l θ 0 := by
    have a1 : Integrable fun w => m ^ 2 / (m + k) ^ 2 * (exp (w + l) ^ 1 * post n l θ w) +
        β * (exp (w + l) ^ 2 * post n l θ w) := (i1.const_mul _).add (i2.const_mul _)
    calc _ ≤ ∫ w, (m ^ 2 / (m + k) ^ 2 * (exp (w + l) ^ 1 * post n l θ w) + β * (exp (w + l) ^ 2 * post n l θ w)) := by
          refine integral_mono_of_nonneg (ae_of_all _ fun w => ?_) a1 (ae_of_all _ fun w => ?_)
          · have := post_pos n l θ w; have := exp_pos (w + l); show 0 ≤ _; positivity
          · have h1 := post_pos n l θ w
            set x := exp (w + l)
            have h2 : 0 < x := exp_pos _
            have h3 : x ^ 2 / (x + k) ≤ m ^ 2 / (m + k) ^ 2 * x + β * x ^ 2 := by
              rw [hβd, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, div_le_div_iff₀ (by positivity) (by positivity)]
              have : (m ^ 2 * x + k * x ^ 2) * (x + k) - x ^ 2 * (m + k) ^ 2 = k * x * (x - m) ^ 2 := by ring
              have : 0 ≤ k * x * (x - m) ^ 2 := by positivity
              linarith
            have := mul_le_mul_of_nonneg_right h3 h1.le
            refine this.trans (le_of_eq ?_)
            simp only [pow_one]; ring
      _ = _ := by
          rw [integral_add (i1.const_mul _) (i2.const_mul _), integral_const_mul, integral_const_mul]
          show m ^ 2 / (m + k) ^ 2 * raw n l θ 1 + β * raw n l θ 2 = _
          rw [m1, m2]; ring
  have h1 : v2 - 2 * c * m + c ^ 2 ≤ m ^ 2 / (m + k) ^ 2 * m + β * v2 :=
    le_of_mul_le_mul_right (lhs ▸ hc.trans rhs) p0
  set S := v2 - m ^ 2 with hS
  have h2 : S ≤ m ^ 2 / (m + k) + β * S := by
    have e : m ^ 2 / (m + k) ^ 2 * m + β * m ^ 2 = m ^ 2 / (m + k) := by rw [hβd]; field_simp
    have : S ≤ v2 - 2 * c * m + c ^ 2 := by nlinarith [sq_nonneg (c - m)]
    have : β * v2 = β * S + β * m ^ 2 := by rw [hS]; ring
    linarith
  have eβ : θ / (1 + θ * m) ^ 2 = β := by rw [hβd, hk]; field_simp; ring
  have ek : θ * m ^ 2 / (1 + θ * m) = m ^ 2 / (m + k) := by rw [hk]; field_simp; ring
  rw [eβ] at hβ ⊢
  have hb1 : 0 < 1 - β := by linarith
  have h3 : S ≤ m ^ 2 / (m + k) / (1 - β) := by rw [le_div_iff₀ hb1]; linarith
  have h4 : second (lognormalLaw θ) n l = m - S := by
    unfold second
    rw [RecurrentFrailtyMoments.moment_one, ← hm, hS, hv2]
  have h5 : m ^ 2 / (m + k) / (1 - β) = m ^ 2 / (m + k) + m ^ 2 / (m + k) * (β / (1 - β)) := by field_simp; ring
  have h6 : m / (1 + θ * m) = m - m ^ 2 / (m + k) := by rw [hk]; field_simp; ring
  rw [h4, ek, h6]; linarith

end Surpyval.RecurrentFrailtyHeat

#print axioms Surpyval.RecurrentFrailtyHeat.recurrent_lognormal_heat
#print axioms Surpyval.RecurrentFrailtyHeat.recurrent_lognormal_second_ge
