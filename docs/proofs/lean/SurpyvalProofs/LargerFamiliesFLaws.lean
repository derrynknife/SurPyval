import SurpyvalProofs.LargerFamiliesF
import SurpyvalProofs.LargerFamiliesPlace
import SurpyvalProofs.LargerFamiliesGammaLimits

/-!
The GeneralizedF of larger_families.rst as a set of laws: closed under moving and stretching, strictly log-concave, closed under reading the ages the other
way; Lemma 1 and Theorem 2 for it; and its density about the peak, with the four shapes that it tends to.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesF
open Surpyval.LargerFamiliesOneSided Surpyval.LargerFamiliesPlace Surpyval.GeneralLogConcave Surpyval.LargerFamiliesDensity

namespace Surpyval.LargerFamiliesFLaws

/-- The GeneralizedFs. -/
def GF : Set (ℝ → ℝ) := {g | ∃ mu sigma Q P, 0 < sigma ∧ 0 < P ∧ g = genF mu sigma Q P}

variable {p s r : ℝ}

lemma mem_gf (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) (hr : 0 < r) (a : ℝ) : placed ((ffamily p hp hp1).dens s) r a ∈ GF := by
  obtain ⟨mu, sigma, Q, P, h1, h2, e⟩ := placed_eq_genF hp hp1 hs hr a
  exact ⟨mu, sigma, Q, P, h1, h2, e⟩

lemma of_mem_gf {g : ℝ → ℝ} (hg : g ∈ GF) : ∃ p, ∃ hp : 0 < p, ∃ hp1 : p < 1, ∃ s > 0, ∃ r > 0, ∃ a, g = placed ((ffamily p hp hp1).dens s) r a := by
  obtain ⟨mu, sigma, Q, P, h1, h2, rfl⟩ := hg
  exact genF_eq_placed h1 h2

lemma dens_density (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) : IsDensity ((ffamily p hp hp1).dens s) := by
  have i := (fpsi_integral hp hp1 hs).1.const_mul (exp (fC p s))
  exact ⟨fun u => (exp_pos _).le, i.congr (.of_forall fun u => by show _ = exp (fC p s + fpsi p (s, u)); rw [exp_add]), ffamily_integral hp hp1 s hs⟩

lemma placed_twice (d : ℝ → ℝ) (r a r' a' : ℝ) : placed (placed d r a) r' a' = placed d (r * r') (r * a' + a) := by
  ext y; simp only [placed]; rw [← mul_assoc, mul_comm r' r]; congr 2; ring

theorem gf_laws : Laws GF := by
  have dens : ∀ g ∈ GF, (∀ y, 0 < g y) ∧ IsDensity g := fun g hg => by
    obtain ⟨p, hp, hp1, s, hs, r, hr, a, rfl⟩ := of_mem_gf hg
    exact ⟨fun y => mul_pos hr (exp_pos _), density_placed (dens_density hp hp1 hs) hr a⟩
  refine ⟨fun g hg => (dens g hg).1, fun g hg => (dens g hg).2.integrable, fun g hg => (dens g hg).2.one, fun g hg r' a' hr' => ?_⟩
  obtain ⟨p, hp, hp1, s, hs, r, hr, a, rfl⟩ := of_mem_gf hg
  rw [placed_twice]; exact mem_gf hp hp1 hs (mul_pos hr hr') _

theorem gf_logConcave : LogConcaveLaws GF := by
  intro g hg
  have hd := (gf_laws.integrable g hg)
  have ho := (gf_laws.one g hg)
  have hpos := gf_laws.pos g hg
  obtain ⟨p, hp, hp1, s, hs, r, hr, a, rfl⟩ := of_mem_gf hg
  have anti : StrictAnti fun y => r * (p - share ((r * y - a) / s)) := fun x y hxy => by
    have : (r * x - a) / s < (r * y - a) / s := div_lt_div_of_pos_right (by nlinarith) hs
    have := share_mono this
    exact mul_lt_mul_of_pos_left (by linarith) hr
  refine ⟨_, LogConcaveLaw.of_density (fun y => ?_) hpos anti.antitone hd ho, anti⟩
  have h1 : HasDerivAt (fun y => (r * y - a) / s) (r / s) y := by
    simpa using (((hasDerivAt_id y).const_mul r).sub_const a).div_const s
  have h2 : HasDerivAt (fun y => log (1 + exp ((r * y - a) / s))) (share ((r * y - a) / s) * (r / s)) y := by
    refine ((h1.exp.const_add 1).log (one_add_pos _).ne').congr_deriv ?_
    rw [share]; ring
  have h3 : HasDerivAt (fun y => p * (r * y - a) - s * log (1 + exp ((r * y - a) / s))) (p * r - s * (share ((r * y - a) / s) * (r / s))) y := by
    have : HasDerivAt (fun y => p * (r * y - a)) (p * r) y := by simpa using (((hasDerivAt_id y).const_mul r).sub_const a).const_mul p
    exact this.sub (h2.const_mul s)
  have h4 := ((h3.const_add (fC p s)).exp).const_mul r
  refine h4.congr_deriv ?_
  show _ = r * exp (fC p s + (p * (r * y - a) - s * log (1 + exp ((r * y - a) / s)))) * _
  field_simp

/-- Read the other way, `p` is `1 - p`. -/
lemma dens_reversed (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) (hq : 0 < 1 - p) (hq1 : 1 - p < 1) (r a : ℝ) :
    (fun y => placed ((ffamily p hp hp1).dens s) r a (-y)) = placed ((ffamily (1 - p) hq hq1).dens s) r (-a) := by
  ext y
  simp only [placed]
  show r * exp (fC p s + fpsi p (s, r * -y - a)) = r * exp (fC (1 - p) s + fpsi (1 - p) (s, r * y - -a))
  have e1 : fC (1 - p) s = fC p s := by
    simp only [fC, ProbabilityTheory.beta, sub_sub_cancel]; rw [mul_comm (Gamma _), add_comm (p * s)]
  have e2 : fpsi (1 - p) (s, r * y - -a) = fpsi p (s, r * -y - a) := by
    simp only [fpsi]
    set u := r * y - -a with hu
    have hu' : r * -y - a = -u := by rw [hu]; ring
    rw [hu']
    have h1 := one_add_pos (-u / s)
    have h2 : 1 + exp (u / s) = exp (u / s) * (1 + exp (-u / s)) := by
      rw [mul_add, ← exp_add, neg_div, add_neg_cancel, exp_zero]; ring
    rw [h2, log_mul (exp_pos _).ne' h1.ne', log_exp]; field_simp; ring
  rw [e1, e2]

/-- Read the other way: `Q` for `-Q`. -/
lemma gf_reversed {g : ℝ → ℝ} (hg : g ∈ GF) : (fun y => g (-y)) ∈ GF := by
  obtain ⟨p, hp, hp1, s, hs, r, hr, a, rfl⟩ := of_mem_gf hg
  have hq : 0 < 1 - p := by linarith
  rw [dens_reversed hp hp1 hs hq (by linarith)]; exact mem_gf hq _ hs hr _

/-- **Lemma 1** of larger_families.rst for the `GeneralizedF`: at fixed shapes the log-likelihood is concave in the spread and the place, and strictly where
the rows have two different finite ends or a failure at a known age. -/
theorem gf_place_concave (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ Places (fun q => logLik rows (placed ((ffamily p hp hp1).dens s) q.1 q.2)) ∧
      (Pinned rows → StrictConcaveOn ℝ Places fun q => logLik rows (placed ((ffamily p hp hp1).dens s) q.1 q.2)) := by
  have hm : (ffamily p hp hp1).dens s ∈ GF := by
    have := mem_gf hp hp1 hs one_pos 0
    have e : placed ((ffamily p hp hp1).dens s) 1 0 = (ffamily p hp hp1).dens s := by ext y; simp [placed]
    rwa [e] at this
  obtain ⟨ψ, law, hψ⟩ := gf_logConcave _ hm
  exact families_place_concave law hψ (fun _ => rfl) (gf_laws.integrable _ hm) (gf_laws.one _ hm) h

/-! ## Bells: densities about their peak -/

/-- Concave functions that are 0 at 0 and nowhere above it, whose exponentials tend to `E` off a set `Z`, along every sequence of places: the densities that
they give tend to the one that `E` gives. That `E` is below 1 at a place on each side keeps the integrals together. -/
theorem bells_tendsto {h : ℕ → ℝ → ℝ} (hc : ∀ n, ConcaveOn ℝ univ (h n)) (h0 : ∀ n, h n 0 = 0) (hle : ∀ n w, h n w ≤ 0)
    (hi : ∀ n, Integrable fun w => exp (h n w)) {E : ℝ → ℝ} {Z : Set ℝ} (hZ : Z.Countable)
    (lim : ∀ w, w ∉ Z → ∀ ws : ℕ → ℝ, Tendsto ws atTop (𝓝 w) → Tendsto (fun n => exp (h n (ws n))) atTop (𝓝 (E w)))
    {c : ℝ} (hc0 : 0 < c) (c1 : c ∉ Z) (c2 : -c ∉ Z) (e1 : E c < 1) (e2 : E (-c) < 1) (hpos : 0 < ∫ w, E w) :
    ∀ w, w ∉ Z → ∀ ws : ℕ → ℝ, Tendsto ws atTop (𝓝 w) →
      Tendsto (fun n => exp (h n (ws n)) / ∫ w, exp (h n w)) atTop (𝓝 (E w / ∫ w, E w)) := by
  -- a slope that all have on both sides from some `n` on
  obtain ⟨e, he0, he1, he2⟩ : ∃ e > 0, E c < exp (-e) ∧ E (-c) < exp (-e) := by
    obtain ⟨x, hx1, hx2⟩ := exists_between (max_lt (max_lt e1 e2) (zero_lt_one' ℝ))
    have x0 : 0 < x := (le_max_right _ _).trans_lt hx1
    refine ⟨-log x, by linarith [log_neg x0 hx2], ?_, ?_⟩ <;> rw [neg_neg, exp_log x0]
    · exact ((le_max_left _ _).trans (le_max_left _ _)).trans_lt hx1
    · exact ((le_max_right _ _).trans (le_max_left _ _)).trans_lt hx1
  have f1 := (lim c c1 _ tendsto_const_nhds).eventually_lt_const he1
  have f2 := (lim (-c) c2 _ tendsto_const_nhds).eventually_lt_const he2
  have bound : ∀ᶠ n in atTop, ∀ w, exp (h n w) ≤ exp e * exp (-(e / c) * |w|) := by
    filter_upwards [f1, f2] with n h1 h2 w
    have h1 := exp_lt_exp.1 h1
    have h2 := exp_lt_exp.1 h2
    rw [← exp_add, exp_le_exp]
    rcases le_or_gt |w| c with hw | hw
    · have : e / c * |w| ≤ e := by rw [div_mul_eq_mul_div, div_le_iff₀ hc0]; exact mul_le_mul_of_nonneg_left hw he0.le
      linarith [hle n w]
    · have hw0 : 0 < |w| := hc0.trans hw
      have key : ∀ v, h n v < -e → (c / |w|) * w = v → h n w ≤ e + -(e / c) * |w| := by
        intro v hv hvw
        have hs := (hc n).2 (mem_univ w) (mem_univ 0) (show 0 ≤ c / |w| by positivity)
          (show 0 ≤ 1 - c / |w| by rw [sub_nonneg, div_le_one hw0]; exact hw.le) (by ring)
        simp only [h0, smul_eq_mul, mul_zero, add_zero] at hs
        rw [hvw] at hs
        have := hs.trans_lt hv
        rw [div_mul_eq_mul_div, div_lt_iff₀ hw0] at this
        have h3 : h n w ≤ -(e / c) * |w| := by
          have e3 : -(e / c) * |w| = -e * |w| / c := by field_simp
          rw [e3, le_div_iff₀ hc0]; linarith
        linarith
      rcases lt_or_ge w 0 with hwn | hwp
      · exact key (-c) h2 (by rw [abs_of_neg hwn, div_neg, neg_mul, div_mul_cancel₀ _ hwn.ne])
      · have : w ≠ 0 := fun h => by rw [h, abs_zero] at hw0; exact lt_irrefl _ hw0
        exact key c h1 (by rw [abs_of_nonneg hwp]; field_simp)
  have dom : Integrable fun w : ℝ => exp e * exp (-(e / c) * |w|) := (Surpyval.LargerFamiliesGammaLimits.fall_integrable (by positivity)).const_mul _
  have ints : Tendsto (fun n => ∫ w, exp (h n w)) atTop (𝓝 (∫ w, E w)) := by
    refine tendsto_integral_filter_of_dominated_convergence _ (.of_forall fun n => (hi n).aestronglyMeasurable) ?_ dom ?_
    · filter_upwards [bound] with n hn
      exact .of_forall fun w => by rw [Real.norm_of_nonneg (exp_pos _).le]; exact hn w
    · filter_upwards [hZ.ae_notMem volume] with w hw
      exact lim w hw _ tendsto_const_nhds
  exact fun w hw ws hws => (lim w hw ws hws).div ints hpos.ne'

/-- Two densities in proportion are the same. -/
lemma same_of_prop {f g : ℝ → ℝ} (hf : ∫ y, f y = 1) (hg : ∫ y, g y = 1) {c : ℝ} (h : ∀ y, f y = c * g y) : f = g := by
  have : c = 1 := by
    rw [integral_congr_ae (.of_forall h), integral_const_mul, hg, mul_one] at hf; exact hf
  ext y; rw [h, this, one_mul]

/-! ## The GeneralizedF about its peak -/

/-- `z` from the peak, where `e^z = p / (1 - p)`: the log density less its highest value, with `a = s₁`. -/
noncomputable def hb (a p t : ℝ) : ℝ := a * (t - log (1 + p * (exp t - 1)) / p)

/-- The place of the peak. -/
noncomputable def mode (p : ℝ) : ℝ := log (p / (1 - p))

lemma arg_pos (hp : 0 < p) (hp1 : p < 1) (t : ℝ) : 0 < 1 + p * (exp t - 1) := by
  have : 1 + p * (exp t - 1) = (1 - p) + p * exp t := by ring
  rw [this]; have := exp_pos t; have : 0 < 1 - p := by linarith
  positivity

lemma hb_eq {a : ℝ} (hp : 0 < p) (hp1 : p < 1) (t : ℝ) :
    hb a p t = fz a (a / p * (1 - p)) (mode p + t) - fz a (a / p * (1 - p)) (mode p) := by
  have hq : 0 < 1 - p := by linarith
  have e1 : exp (mode p) = p / (1 - p) := exp_log (by positivity)
  have e2 : 1 + exp (mode p + t) = (1 + p * (exp t - 1)) / (1 - p) := by rw [exp_add, e1]; field_simp; ring
  have e3 : 1 + exp (mode p) = 1 / (1 - p) := by rw [e1]; field_simp; ring
  simp only [fz, hb]
  rw [e2, e3, log_div (arg_pos hp hp1 t).ne' hq.ne', log_div one_ne_zero hq.ne', log_one]
  field_simp; ring

lemma hb_zero (a p : ℝ) : hb a p 0 = 0 := by simp [hb]

lemma hb_nonpos {a : ℝ} (ha : 0 ≤ a) (hp : 0 < p) (hp1 : p < 1) (t : ℝ) : hb a p t ≤ 0 := by
  have h := convexOn_exp.2 (mem_univ t) (mem_univ 0) hp.le (show 0 ≤ 1 - p by linarith) (by ring)
  simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one] at h
  have h2 : p * t ≤ log (1 + p * (exp t - 1)) := by
    rw [le_log_iff_exp_le (arg_pos hp hp1 t)]; linarith
  refine mul_nonpos_of_nonneg_of_nonpos ha ?_
  rw [sub_nonpos, le_div_iff₀ hp]; linarith

lemma hb_concave {a : ℝ} (ha : 0 < a) (hp : 0 < p) (hp1 : p < 1) : ConcaveOn ℝ univ (hb a p) := by
  have hq : 0 < 1 - p := by linarith
  have hb' : 0 < a + a / p * (1 - p) := by positivity
  refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
  have h := soft_convex.2 (mem_univ (mode p + x)) (mem_univ (mode p + y)) hs ht hst
  simp only [smul_eq_mul] at h ⊢
  have e : s * (mode p + x) + t * (mode p + y) = mode p + (s * x + t * y) := by linear_combination mode p * hst
  rw [e] at h
  have := mul_le_mul_of_nonneg_left h hb'.le
  rw [hb_eq hp hp1, hb_eq hp hp1, hb_eq hp hp1]
  simp only [fz]
  have e2 : s * (a * (mode p + x)) + t * (a * (mode p + y)) = a * (mode p + (s * x + t * y)) := by rw [← e]; ring
  have e3 : ∀ c : ℝ, s * c + t * c = c := fun c => by rw [← add_mul, hst, one_mul]
  have := e3 (a * mode p - (a + a / p * (1 - p)) * log (1 + exp (mode p)))
  nlinarith

lemma hb_integrable {a : ℝ} (ha : 0 < a) (hp : 0 < p) (hp1 : p < 1) : Integrable fun t => exp (hb a p t) := by
  have hq : 0 < 1 - p := by linarith
  have h := ((fz_integral ha (show 0 < a / p * (1 - p) by positivity)).1.comp_add_left (mode p)).mul_const (exp (-fz a (a / p * (1 - p)) (mode p)))
  refine h.congr (.of_forall fun t => ?_)
  simp only; rw [← exp_add, hb_eq hp hp1]; rfl

/-- Its density, on the scale `t = l w`. -/
noncomputable def bell (a p l w : ℝ) : ℝ := exp (hb a p (l * w)) / ∫ w, exp (hb a p (l * w))

/-- A member is one of these, at every scale. -/
lemma member_bell (hp : 0 < p) (hp1 : p < 1) (hs : 0 < s) {l : ℝ} (hl : 0 < l) :
    placed ((ffamily p hp hp1).dens s) (s * l) (-(s * mode p)) = bell (p * s) p l := by
  have hp' : 0 < p * s := mul_pos hp hs
  have i : Integrable fun w => exp (hb (p * s) p (l * w)) := (hb_integrable hp' hp hp1).comp_mul_left' hl.ne'
  have ipos : 0 < ∫ w, exp (hb (p * s) p (l * w)) := integral_exp_pos i
  have one : ∫ w, bell (p * s) p l w = 1 := by
    simp only [bell]; rw [integral_div, div_self ipos.ne']
  refine same_of_prop (density_placed (dens_density hp hp1 hs) (mul_pos hs hl) _).one one
    (c := s * l * exp (fC p s + fz (p * s) ((1 - p) * s) (mode p)) * ∫ w, exp (hb (p * s) p (l * w))) fun w => ?_
  have e1 : p * s / p * (1 - p) = (1 - p) * s := by field_simp
  have e2 : (s * l * w - -(s * mode p)) / s = mode p + l * w := by field_simp; ring
  simp only [placed]
  show s * l * exp (fC p s + fpsi p (s, s * l * w - -(s * mode p))) = _
  rw [fpsi_eq hs, e2, bell, hb_eq hp hp1, e1]
  have e3 : exp (fC p s + fz (p * s) ((1 - p) * s) (mode p + l * w)) = exp (fC p s + fz (p * s) ((1 - p) * s) (mode p)) *
      exp (fz (p * s) ((1 - p) * s) (mode p + l * w) - fz (p * s) ((1 - p) * s) (mode p)) := by rw [← exp_add]; congr 1; ring
  rw [e3]
  generalize exp (fz (p * s) ((1 - p) * s) (mode p + l * w) - fz (p * s) ((1 - p) * s) (mode p)) = X
  generalize (∫ w, exp (hb (p * s) p (l * w))) = J at ipos ⊢
  have := ipos.ne'
  field_simp

end Surpyval.LargerFamiliesFLaws

#print axioms Surpyval.LargerFamiliesFLaws.gf_laws
#print axioms Surpyval.LargerFamiliesFLaws.gf_logConcave
#print axioms Surpyval.LargerFamiliesFLaws.gf_place_concave
#print axioms Surpyval.LargerFamiliesFLaws.bells_tendsto
