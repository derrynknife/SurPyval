import SurpyvalProofs.FirstPageExists
import SurpyvalProofs.NormalHazard
import SurpyvalProofs.OffsetsMixturesLaws

/-!
# A known offset or a known hazard ratio

Theorem 1 of `docs/proofs/offsets_mixtures.rst`.

(a) With the offset held the likelihood is that of the family without an offset on the ages less the offset, windows and all.
(b) With a known hazard ratio `r` the survival function is `S ^ r`. For the Weibull, Gumbel, LogNormal, Normal, LogLogistic,
Logistic and GumbelLEV that is again a law of the line with a strictly concave log density (`ratioLaw`). So the theorems of
"Proofs That a Fit Has a Solution", which are proven here for any such law, hold for it word for word: the log-likelihood is
concave in the `(a, b)` of that page on every kind of row without truncation, there is one best answer exactly where no
single time explains every row, and no other peak.
-/

open Real Set Filter Topology

namespace Surpyval.OffsetsMixturesHeld

open OffsetsMixturesLaws GeneralLogConcave LS OffsetsMixturesNoBest FirstPageRows

/-! ## (a) An offset that is held -/

/-- The ages less `γ`. -/
def later (γ : ℝ) : Seen → Seen
  | .failedAt x => .failedAt (x - γ)
  | .running x => .running (x - γ)
  | .failedBy x => .failedBy (x - γ)
  | .failedBetween a b => .failedBetween (a - γ) (b - γ)

/-- The chance to have failed by the end of a window (`⊤`: no end). -/
def byEnd (F : ℝ → ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (u : ℝ) => F u

/-- The log-likelihood of rows, row `i` of `n i` units with the window from `l i` to `r i` (`⊤`: no end), for a law with the chance
to have failed `F` and the density `f`. -/
noncomputable def windowLik {ι : Type*} [Fintype ι] (F f : ℝ → ℝ) (seen : ι → Seen) (n l : ι → ℝ) (r : ι → WithTop ℝ) : ℝ :=
  ∑ i, n i * (log (seenChance F f (seen i)) - log (byEnd F (r i) - F (l i)))

/-- **Theorem 1 (a)** of offsets_mixtures.rst. With the offset `γ` held the log-likelihood is that of the family without an
offset on the ages less `γ`, for every kind of row and every window. -/
theorem offset_held {ι : Type*} [Fintype ι] (F f : ℝ → ℝ) (γ : ℝ) (seen : ι → Seen) (n l : ι → ℝ) (r : ι → WithTop ℝ) :
    windowLik (fun x => F (x - γ)) (fun x => f (x - γ)) seen n l r =
      windowLik F f (fun i => later γ (seen i)) n (fun i => l i - γ) (fun i => (r i).map (· - γ)) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  have e1 : seenChance (fun x => F (x - γ)) (fun x => f (x - γ)) (seen i) = seenChance F f (later γ (seen i)) := by
    cases seen i <;> rfl
  have e2 : byEnd (fun x => F (x - γ)) (r i) = byEnd F ((r i).map (· - γ)) := by cases r i <;> rfl
  rw [e1, e2]

/-- **Theorem 1 (a)**, its last sentence: a unit last seen running by the offset adds nothing, as nothing has failed by age
0. -/
theorem running_before_offset {F f : ℝ → ℝ} (h0 : ∀ w ≤ 0, F w = 0) {γ x : ℝ} (hx : x ≤ γ) :
    log (seenChance (fun x => F (x - γ)) (fun x => f (x - γ)) (.running x)) = 0 := by
  simp [seenChance, h0 (x - γ) (by linarith)]

/-! ## (b) A known hazard ratio -/

/-- The four laws as laws of the first page. -/
noncomputable def stdLaw (l : Law) : FirstPageLaw.Law where
  h z := log (l.g z)
  h' := l.ψ
  F := l.F
  slope z := ((l.ok.slope z).log (l.ok.pos z).ne').congr_deriv (mul_div_cancel_left₀ _ (l.ok.pos z).ne')
  falls := l.falls
  dens z := (l.ok.density z).congr_deriv (exp_log (l.ok.pos z)).symm
  bot := l.ok.low
  top := l.ok.high

lemma stdLaw_φ (l : Law) (z : ℝ) : (stdLaw l).φ z = l.g z := exp_log (l.ok.pos z)

/-- The hazard of a law of the line. -/
noncomputable def haz (L : FirstPageLaw.Law) (w : ℝ) : ℝ := L.φ w / (1 - L.F w)

lemma hasDeriv_haz (L : FirstPageLaw.Law) (w : ℝ) : HasDerivAt (haz L) (haz L w * (L.h' w + haz L w)) w := by
  have hs : 1 - L.F w ≠ 0 := (sub_pos.mpr (L.F_lt_one w)).ne'
  refine ((L.hasDeriv_φ w).div ((L.hasDeriv_F w).const_sub 1) hs).congr_deriv ?_
  simp only [haz]; field_simp; ring

lemma haz_pos (L : FirstPageLaw.Law) (w : ℝ) : 0 < haz L w := div_pos (L.φ_pos w) (sub_pos.mpr (L.F_lt_one w))

/-- The hazard rises, as the density is log-concave. -/
lemma haz_rises (L : FirstPageLaw.Law) : StrictMono (haz L) := by
  refine strictMono_of_hasDerivAt_pos (hasDeriv_haz L) fun w => mul_pos (haz_pos L w) ?_
  have h := L.rise_top w
  have hs := sub_pos.mpr (L.F_lt_one w)
  have : L.h' w + haz L w = (L.h' w * (1 - L.F w) + L.φ w) / (1 - L.F w) := by
    simp only [haz]; field_simp
  rw [this]; exact div_pos (by linarith) hs

/-- The law with the survival function `S ^ r`, where the log of the hazard is concave. -/
noncomputable def ratioLaw (L : FirstPageLaw.Law) (hz : Antitone fun w => L.h' w + haz L w) {r : ℝ} (hr : 0 < r) :
    FirstPageLaw.Law where
  h w := log r + L.h w + (r - 1) * log (1 - L.F w)
  h' w := L.h' w - (r - 1) * haz L w
  F w := 1 - (1 - L.F w) ^ r
  slope w := by
    have hs := sub_pos.mpr (L.F_lt_one w)
    have h1 := (((L.hasDeriv_F w).const_sub 1).log hs.ne').const_mul (r - 1)
    exact (((L.slope w).const_add (log r)).add h1).congr_deriv (by simp only [haz]; ring)
  falls u v huv := by
    have h1 := L.falls huv
    rcases le_or_gt 1 r with h | h
    · have := mul_le_mul_of_nonneg_left ((haz_rises L) huv).le (sub_nonneg.mpr h)
      simp only; linarith
    · have h2 := mul_le_mul_of_nonneg_left (hz huv.le) (sub_nonneg.mpr h.le)
      have h3 := mul_lt_mul_of_pos_left h1 hr
      simp only at h2 ⊢; nlinarith
  dens w := by
    have hs := sub_pos.mpr (L.F_lt_one w)
    have h1 := (((L.hasDeriv_F w).const_sub 1).rpow_const (p := r) (Or.inl hs.ne')).const_sub 1
    refine h1.congr_deriv ?_
    rw [exp_add, exp_add, exp_log hr, mul_comm (r - 1), exp_mul, exp_log hs]
    simp only [FirstPageLaw.Law.φ]; ring
  bot := by
    have h : Tendsto (fun w => 1 - (1 - L.F w) ^ r) atBot (𝓝 (1 - (1 - 0) ^ r)) :=
      ((L.bot.const_sub 1).rpow_const (Or.inr hr.le)).const_sub 1
    simpa using h
  top := by
    have h : Tendsto (fun w => 1 - (1 - L.F w) ^ r) atTop (𝓝 (1 - (1 - 1) ^ r)) :=
      ((L.top.const_sub 1).rpow_const (Or.inr hr.le)).const_sub 1
    simpa [zero_rpow hr.ne'] using h

/-- The chance to be still running with the ratio is the `r`-th power of the one without. -/
lemma ratio_survival (L : FirstPageLaw.Law) (hz : Antitone fun w => L.h' w + haz L w) {r : ℝ} (hr : 0 < r) (w : ℝ) :
    1 - (ratioLaw L hz hr).F w = (1 - L.F w) ^ r := by simp [ratioLaw]

/-- And the hazard is `r` times the one without. -/
lemma ratio_hazard (L : FirstPageLaw.Law) (hz : Antitone fun w => L.h' w + haz L w) {r : ℝ} (hr : 0 < r) (w : ℝ) :
    haz (ratioLaw L hz hr) w = r * haz L w := by
  have hs := sub_pos.mpr (L.F_lt_one w)
  have e : (ratioLaw L hz hr).φ w = r * L.φ w * (1 - L.F w) ^ (r - 1) := by
    simp only [FirstPageLaw.Law.φ, ratioLaw]
    rw [exp_add, exp_add, exp_log hr, mul_comm (r - 1), exp_mul, exp_log hs]
  have hp := rpow_pos_of_pos hs r
  rw [haz, ratio_survival, e, haz, rpow_sub_one hs.ne']
  field_simp

/-- `u / (e^u - 1)` and `u` together, `u / (1 - e^{-u})`, rise. -/
lemma rises_of_ratio : MonotoneOn (fun u : ℝ => u + u * exp (-u) / (1 - exp (-u))) (Ioi 0) := by
  have hd (u : ℝ) (hu : 0 < u) : HasDerivAt (fun u : ℝ => u + u * exp (-u) / (1 - exp (-u)))
      ((1 - exp (-u)) ^ 2 / (1 - exp (-u)) ^ 2 + ((1 - u) * exp (-u) * (1 - exp (-u)) - u * exp (-u) * exp (-u)) / (1 - exp (-u)) ^ 2) u := by
    have h0 : 0 < 1 - exp (-u) := sub_pos.mpr (by rw [← exp_zero]; exact exp_lt_exp.2 (by linarith))
    have e := (hasDerivAt_neg u).exp
    refine ((hasDerivAt_id u).add (((hasDerivAt_id u).mul e).div (e.const_sub 1) h0.ne')).congr_deriv ?_
    simp only [id, Pi.mul_apply]
    rw [div_self (pow_pos h0 2).ne']
    ring
  refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun u hu => (hd u hu).continuousAt.continuousWithinAt)
    (fun u hu => (hd u (interior_subset hu)).differentiableAt.differentiableWithinAt) fun u hu => ?_
  have hu : 0 < u := by simpa using hu
  rw [(hd u hu).deriv, ← add_div]
  refine div_nonneg ?_ (sq_nonneg _)
  -- `1 - e - u e` is above 0, `e = exp (-u)`
  have h1 : (1 + u) * exp (-u) ≤ 1 := by
    have := mul_le_mul_of_nonneg_right (add_one_le_exp u) (exp_pos (-u)).le
    rw [← exp_add, add_neg_cancel, exp_zero] at this; linarith
  nlinarith

/-- The log of the hazard is concave for each of the four laws. -/
lemma log_hazard_concave (l : Law) : Antitone fun w => (stdLaw l).h' w + haz (stdLaw l) w := by
  have e (w : ℝ) : haz (stdLaw l) w = l.g w / (1 - l.F w) := by rw [haz, stdLaw_φ]; rfl
  intro u v huv
  simp only [e]
  cases l with
  | normal =>
    have hz (w : ℝ) : Law.g .normal w / (1 - Law.F .normal w) = hazN w := by
      have := allArea_pos
      have h2 := (tailN_pos w).ne'
      have h3 : 1 - area w / allArea = tailN w / allArea := by rw [tailN]; field_simp
      simp only [Law.g, Law.F, hazN, h3]; field_simp
    simp only [stdLaw, Law.ψ, hz]
    have key : Antitone fun w => hazN w - w := antitone_of_hasDerivAt_nonpos (f' := fun w => hazN w * (hazN w - w) - 1)
      (fun w => (hasDeriv_hazN w).sub (hasDerivAt_id w)) fun w => by have := (hazN_slope w).2; simp only [Pi.zero_apply]; linarith
    have := key huv; simp only at this; linarith
  | smallest =>
    have hz (w : ℝ) : Law.g .smallest w / (1 - Law.F .smallest w) = exp w := by
      simp only [Law.g, Law.F, sub_sub_cancel, ← exp_sub]; congr 1; ring
    simp [stdLaw, Law.ψ, hz]
  | largest =>
    have hz (w : ℝ) : Law.g .largest w / (1 - Law.F .largest w) = exp (-w) * exp (-exp (-w)) / (1 - exp (-exp (-w))) := by
      simp only [Law.g, Law.F, sub_eq_add_neg, exp_add]
    have : exp (-v) + exp (-v) * exp (-exp (-v)) / (1 - exp (-exp (-v))) ≤
        exp (-u) + exp (-u) * exp (-exp (-u)) / (1 - exp (-exp (-u))) :=
      rises_of_ratio (exp_pos (-v)) (exp_pos (-u)) (exp_le_exp.2 (neg_le_neg huv))
    simp only [stdLaw, Law.ψ, hz]; linarith
  | logistic =>
    have hz (w : ℝ) : Law.g .logistic w / (1 - Law.F .logistic w) = Law.F .logistic w :=
      mul_div_cancel_right₀ _ (sub_pos.mpr ((Law.ok .logistic).F_lt_one w)).ne'
    have := (Law.ok .logistic).strictMono.monotone huv
    simp only [hz, stdLaw, Law.ψ]
    simp only [Law.F] at this ⊢; linarith

/-- A family with the known hazard ratio `r`, as a law of the first page. -/
noncomputable def withRatio (l : Law) {r : ℝ} (hr : 0 < r) : FirstPageLaw.Law := ratioLaw (stdLaw l) (log_hazard_concave l) hr

/-- **Theorem 1 (b)** of offsets_mixtures.rst. With a known hazard ratio `r > 0` the log-likelihood of a Weibull, Gumbel,
LogNormal, Normal, LogLogistic, Logistic or GumbelLEV, on any rows without truncation, is concave in the `(a, b)` of the first
page. -/
theorem known_ratio_concave (l : Law) {r : ℝ} (hr : 0 < r) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ half (ell (withRatio l hr) rows) := first_concave _ h

/-- What follows for the other statements: with a failure at a known age or between two there is one best answer exactly where
no single time explains every row, as without the ratio. -/
theorem known_ratio_one_best_iff (l : Law) {r : ℝ} (hr : 0 < r) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal)
    (hb : ∃ row ∈ rows, row.Bounded) :
    (∃! p, p ∈ half ∧ ∀ q ∈ half, ell (withRatio l hr) rows q ≤ ell (withRatio l hr) rows p) ↔
      ¬∃ t : ℝ, ∀ row ∈ rows, row.Explained t := FirstPageExists.first_one_best_iff h hb

/-- And there is one peak at most, the best answer. -/
theorem known_ratio_only_peak (l : Law) {r : ℝ} (hr : 0 < r) {rows : List TimeRow} (h : ∀ row ∈ rows, row.Legal)
    (hs : Spread rows) {p : ℝ × ℝ} (hp : p ∈ half) (hd : IsLocalMax (ell (withRatio l hr) rows) p) :
    ∀ q ∈ half, q ≠ p → ell (withRatio l hr) rows q < ell (withRatio l hr) rows p := first_only_peak _ h hs hp (Or.inl hd)

/-! ## The BirnbaumSaunders -/

/-- The log-likelihood that a unit adds to a BirnbaumSaunders with the hazard ratio `r`, in the coordinates `p, q` in which
`z = p √t - q / √t`: `p = 1 / (α √β)`, `q = √β / α`. A failure at `t` has the density `φ_r z` times the slope of `z` in `t`. -/
noncomputable def bsRow (L : FirstPageLaw.Law) (n : ℝ) (θ : ℝ × ℝ) : Seen → ℝ
  | .failedAt t => n * (L.h (θ.1 * √t - θ.2 / √t) + log ((θ.1 / √t + θ.2 / (t * √t)) / 2))
  | .running t => n * log (1 - L.F (θ.1 * √t - θ.2 / √t))
  | .failedBy t => n * log (L.F (θ.1 * √t - θ.2 / √t))
  | .failedBetween s t => n * log (L.F (θ.1 * √t - θ.2 / √t) - L.F (θ.1 * √s - θ.2 / √s))

/-- A law of the first page has a log-concave density in the sense of the general lemmas. -/
lemma law_logConcave (L : FirstPageLaw.Law) : LogConcaveLaw L.F L.φ L.h' :=
  ⟨L.hasDeriv_F, L.hasDeriv_φ, L.φ_pos, L.falls.antitone, L.bot, L.top⟩

/-- The remark after **Theorem 1** of offsets_mixtures.rst: for a BirnbaumSaunders, with a known hazard ratio (or any other
law in place of the normal one), the log-likelihood is concave in the coordinates in which it is without one. -/
theorem birnbaum_ratio_concave (L : FirstPageLaw.Law) {n : ℝ} (hn : 0 < n) {s : Seen} (hs : Axis.logAge.Allows s) :
    ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} (fun θ => bsRow L n θ s) := by
  have hL := law_logConcave L
  have hD : Convex ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} := (convex_Ioi (0 : ℝ)).prod (convex_Ioi (0 : ℝ))
  let z (t : ℝ) : ℝ × ℝ →ₗ[ℝ] ℝ := √t • LinearMap.fst ℝ ℝ ℝ - (1 / √t) • LinearMap.snd ℝ ℝ ℝ
  have hz (t : ℝ) (θ : ℝ × ℝ) : z t θ = θ.1 * √t - θ.2 / √t := by simp [z]; ring
  cases s with
  | failedAt t =>
    have ht : 0 < t := hs
    let c : ℝ × ℝ →ₗ[ℝ] ℝ := (1 / (2 * √t)) • LinearMap.fst ℝ ℝ ℝ + (1 / (2 * (t * √t))) • LinearMap.snd ℝ ℝ ℝ
    have hc (θ : ℝ × ℝ) : c θ = (θ.1 / √t + θ.2 / (t * √t)) / 2 := by simp [c]; ring
    have h1 : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} fun θ => L.h (z t θ) :=
      (L.strictConcave_h.concaveOn.comp_linearMap (z t)).subset (subset_univ _) hD
    have h2 : ConcaveOn ℝ {θ : ℝ × ℝ | 0 < θ.1 ∧ 0 < θ.2} fun θ => log (c θ) :=
      (strictConcaveOn_log_Ioi.concaveOn.comp_linearMap c).subset (fun θ hθ => by
        have h1 : 0 < θ.1 := hθ.1
        have h2 : 0 < θ.2 := hθ.2
        change 0 < c θ
        rw [hc]; positivity) hD
    refine ((h1.add h2).smul hn.le).congr fun θ _ => ?_
    simp only [Pi.add_apply, hz, hc, bsRow, smul_eq_mul]
  | running t =>
    refine (((hL.log_above_concave.comp_linearMap (z t)).subset (subset_univ _) hD).smul hn.le).congr fun θ _ => ?_
    simp only [Function.comp, hz, bsRow, smul_eq_mul]
  | failedBy t =>
    refine (((hL.log_below_concave.comp_linearMap (z t)).subset (subset_univ _) hD).smul hn.le).congr fun θ _ => ?_
    simp only [Function.comp, hz, bsRow, smul_eq_mul]
  | failedBetween a t =>
    have ha : 0 < a := hs.1
    have h1 : √a < √t := sqrt_lt_sqrt ha.le hs.2
    have ha' := sqrt_pos.mpr ha
    refine (((hL.log_range_concave.comp_linearMap ((z a).prod (z t))).subset (fun θ hθ => ?_) hD).smul hn.le).congr fun θ _ => ?_
    · have h2 := mul_lt_mul_of_pos_left h1 (show 0 < θ.1 from hθ.1)
      have h3 := div_lt_div_of_pos_left (show 0 < θ.2 from hθ.2) ha' h1
      change z a θ < z t θ
      rw [hz, hz]; linarith
    · simp only [Function.comp, LinearMap.prod_apply, Function.prod, hz, bsRow, smul_eq_mul]

end Surpyval.OffsetsMixturesHeld

#print axioms Surpyval.OffsetsMixturesHeld.offset_held
#print axioms Surpyval.OffsetsMixturesHeld.running_before_offset
#print axioms Surpyval.OffsetsMixturesHeld.known_ratio_concave
#print axioms Surpyval.OffsetsMixturesHeld.known_ratio_one_best_iff
#print axioms Surpyval.OffsetsMixturesHeld.known_ratio_only_peak
#print axioms Surpyval.OffsetsMixturesHeld.birnbaum_ratio_concave
