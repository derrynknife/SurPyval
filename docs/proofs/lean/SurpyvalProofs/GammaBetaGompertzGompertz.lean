import SurpyvalProofs.GammaBetaGompertzOneAge
import SurpyvalProofs.GompertzRows

/-!
# When one age explains every row: the Gompertz

Lemma 2 and Theorem 1 of `docs/proofs/gamma_beta_gompertz.rst` for the Gompertz, any number as its shape. The log-likelihood `lawLogLik (gompDens b r) (gompSurv b r) rows` is `gompLogLik` of `GompertzStrip.lean`, written with the same density and chances.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzGompertz

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge

variable {b r t x y : ℝ}

/-- `H(x)` at the rate 1. -/
noncomputable def unitHaz (b x : ℝ) : ℝ := gompHaz b 1 x

lemma haz_scale (b r x : ℝ) : gompHaz b r x = r * unitHaz b x := by
  unfold unitHaz gompHaz; split_ifs <;> ring

lemma haz_zero (b r : ℝ) : gompHaz b r 0 = 0 := by unfold gompHaz; split_ifs <;> simp

lemma haz_slope (b r x : ℝ) : HasDerivAt (gompHaz b r) (r * exp (b * x)) x := by
  by_cases h : b = 0
  · have : gompHaz b r = fun x => r * x := by funext x; simp [gompHaz, h]
    rw [this, h, zero_mul, exp_zero, mul_one]; simpa using (hasDerivAt_id x).const_mul r
  · have : gompHaz b r = fun x => r / b * (exp (b * x) - 1) := by funext x; simp [gompHaz, h]
    rw [this]
    exact ((((hasDerivAt_id x).const_mul b).exp.sub_const 1).const_mul (r / b)).congr_deriv (by simp only [id]; field_simp)

lemma haz_mono (hr : 0 < r) : StrictMono (gompHaz b r) := strictMono_of_deriv_pos fun x => by rw [(haz_slope b r x).deriv]; positivity

lemma unit_pos (b : ℝ) (ht : 0 < t) : 0 < unitHaz b t := by
  have := haz_mono (b := b) one_pos ht; rwa [haz_zero] at this

/-- **Lemma 2** of gamma_beta_gompertz.rst for the Gompertz. For every Gompertz and every age `t` there is another with the same chance to fail by `t`, a lower one by every earlier age, a higher one by every later age, and a higher density at `t`. -/
theorem gompertz_sharper (b : ℝ) (hr : 0 < r) (ht : 0 < t) : ∃ b₁ r₁, 0 < r₁ ∧ Sharper (Ioi 0) t (gompDens b r) (gompSurv b r) (gompDens b₁ r₁) (gompSurv b₁ r₁) := by
  have u := unit_pos b ht
  have u₁ := unit_pos (b + 1) ht
  set r₁ := r * unitHaz b t / unitHaz (b + 1) t with hr₁d
  have hr₁ : 0 < r₁ := by positivity
  set G : ℝ → ℝ := fun x => gompHaz (b + 1) r₁ x - gompHaz b r x with hG
  have dG : ∀ x, HasDerivAt G (exp (b * x) * (r₁ * exp x - r)) x := fun x => ((haz_slope (b + 1) r₁ x).sub (haz_slope b r x)).congr_deriv (by rw [add_mul, one_mul, exp_add]; ring)
  have g0 : G 0 = 0 := by simp only [hG, haz_zero, sub_zero]
  have gt : G t = 0 := by simp only [hG]; rw [haz_scale (b + 1), haz_scale b, hr₁d]; field_simp; ring
  have cG : Continuous G := continuous_iff_continuousAt.2 fun x => (dG x).continuousAt
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_zero ht cG.continuousOn (g0.trans gt.symm) fun x _ => dG x
  have ec : r₁ * exp c = r := by
    rcases mul_eq_zero.1 e with q | q
    · exact absurd q (exp_pos _).ne'
    · linarith
  have down : StrictAntiOn G (Icc 0 c) := strictAntiOn_of_deriv_neg (convex_Icc 0 c) cG.continuousOn fun x hx => by
    rw [interior_Icc] at hx
    have := mul_lt_mul_of_pos_left (exp_lt_exp.2 hx.2) hr₁
    rw [(dG x).deriv]; exact mul_neg_of_pos_of_neg (exp_pos _) (by linarith)
  have up : StrictMonoOn G (Ici c) := strictMonoOn_of_deriv_pos (convex_Ici c) cG.continuousOn fun x hx => by
    rw [interior_Ici] at hx
    have := mul_lt_mul_of_pos_left (exp_lt_exp.2 (mem_Ioi.1 hx)) hr₁
    rw [(dG x).deriv]; exact mul_pos (exp_pos _) (by linarith)
  have same : gompHaz (b + 1) r₁ t = gompHaz b r t := sub_eq_zero.1 gt
  refine ⟨b + 1, r₁, hr₁, ⟨by unfold gompSurv; rw [same], fun x hx hxt => ?_, fun x hx hxt => ?_, fun x hx h0 => ?_, ?_⟩⟩
  · have hx : 0 < x := hx
    have : G x < 0 := by
      rcases le_total x c with q | q
      · rw [← g0]; exact down ⟨le_rfl, hc.1.le⟩ ⟨hx.le, q⟩ hx
      · rw [← gt]; exact up q hc.2.le hxt
    exact exp_lt_exp.2 (by simp only [hG] at this; linarith)
  · have : 0 < G x := by rw [← gt]; exact up hc.2.le (hc.2.le.trans hxt.le) hxt
    exact exp_lt_exp.2 (by simp only [hG] at this; linarith)
  · have : x = 0 := le_antisymm (not_lt.1 hx) h0
    rw [this]; unfold gompSurv; rw [haz_zero, haz_zero]
  · unfold gompDens
    rw [same]
    refine mul_lt_mul_of_pos_right ?_ (exp_pos _)
    have := mul_lt_mul_of_pos_left (exp_lt_exp.2 hc.2) hr₁
    rw [add_mul, one_mul, exp_add]
    nlinarith [exp_pos (b * t)]

/-- For each shape some rate gives any chance to outlive an age. -/
lemma rate_for (b : ℝ) (ht : 0 < t) {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : ∃ r, 0 < r ∧ gompSurv b r t = p := by
  have u := unit_pos b ht
  refine ⟨-log p / unitHaz b t, div_pos (by linarith [log_neg h0 h1]) u, ?_⟩
  unfold gompSurv; rw [haz_scale, div_mul_cancel₀ _ u.ne', neg_neg, exp_log h0]

/-- The Gompertz laws are a family of the kind. -/
lemma gompertz_family : Family (Ioi 0) (fun q : ℝ × {r : ℝ // 0 < r} => gompDens q.1 q.2) (fun q => gompSurv q.1 q.2) where
  ages := fun x hx => hx
  start := fun i => by simp only [gompSurv, haz_zero, neg_zero, exp_zero]
  fall := fun i x y _ h => exp_lt_exp.2 (neg_lt_neg (haz_mono i.2.2 h))
  live := fun i x _ => exp_pos _
  gone := fun i x hx h => absurd h hx
  dens := fun i x _ => by have := i.2.2; simp only [gompDens]; positivity
  sharp := fun i t ht => by
    obtain ⟨b₁, r₁, h, s⟩ := gompertz_sharper i.1 i.2.2 ht
    exact ⟨(b₁, ⟨r₁, h⟩), s⟩
  every := fun t ht p h0 h1 => by
    obtain ⟨r, h, e⟩ := rate_for 0 ht h0 h1
    exact ⟨(0, ⟨r, h⟩), e⟩

variable {rows : List Row}

lemma inAges_all (h : ∀ row ∈ rows, row.Plain) : ∀ row ∈ rows, InAges (Ioi 0) row := fun row hr => by
  have p := h row hr
  refine ⟨p, ?_⟩
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨-, -, hl⟩, ⟨rfl, rfl⟩, hs⟩ := p
  cases seen with
  | failedAt x => exact hl.1
  | running x => exact hs x rfl
  | failedBy x => trivial
  | failedBetween a b => exact (eq_or_lt_of_le hl.1).imp Eq.symm id

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Gompertz. If one age `t` explains every row, no Gompertz is the best: for each there is a higher one. (But for rows that are all one-sided at `t`: see the two theorems that follow.) -/
theorem gompertz_none_explained (h : ∀ row ∈ rows, row.Plain) (ht : 0 < t) (he : ∀ row ∈ rows, row.ExplainedBy t) (hn : ∃ row ∈ rows, ¬row.OneSidedAt (Ioi 0) t) (b : ℝ) (hr : 0 < r) :
    ∃ b₁ r₁, 0 < r₁ ∧ lawLogLik (gompDens b r) (gompSurv b r) rows < lawLogLik (gompDens b₁ r₁) (gompSurv b₁ r₁) rows := by
  obtain ⟨j, hj⟩ := none_explained gompertz_family (inAges_all h) ht he hn (b, ⟨r, hr⟩)
  exact ⟨j.1, j.2, j.2.2, hj⟩

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Gompertz: rows that are all one-sided at the same age, and of one kind (no unit is known to have failed, or none is still running). Then no Gompertz is the best. -/
theorem gompertz_one_sided_one_kind (h : ∀ row ∈ rows, row.Plain) (ht : 0 < t) (ho : ∀ row ∈ rows, row.OneSidedAt (Ioi 0) t)
    (one : ((rows.map (failWeight (Ioi 0))).sum = 0 ∧ 0 < (rows.map (runWeight (Ioi 0))).sum) ∨ (0 < (rows.map (failWeight (Ioi 0))).sum ∧ (rows.map (runWeight (Ioi 0))).sum = 0)) (b : ℝ) (hr : 0 < r) :
    ∃ b₁ r₁, 0 < r₁ ∧ lawLogLik (gompDens b r) (gompSurv b r) rows < lawLogLik (gompDens b₁ r₁) (gompSurv b₁ r₁) rows := by
  obtain ⟨j, hj⟩ := one_kind gompertz_family (inAges_all h) ht ho one (b, ⟨r, hr⟩)
  exact ⟨j.1, j.2, j.2.2, hj⟩

/-- **Theorem 1** of gamma_beta_gompertz.rst for the Gompertz, its one exception: every row is one-sided at the same age `t`, and there are rows of both kinds. The best are those by which the share found failed fails by `t`, and there is one of every shape: a whole curve. -/
theorem gompertz_one_sided_curve (h : ∀ row ∈ rows, row.Plain) (ht : 0 < t) (ho : ∀ row ∈ rows, row.OneSidedAt (Ioi 0) t)
    (hF : 0 < (rows.map (failWeight (Ioi 0))).sum) (hR : 0 < (rows.map (runWeight (Ioi 0))).sum) :
    (∀ b, ∃ r, 0 < r ∧ gompSurv b r t = (rows.map (runWeight (Ioi 0))).sum / ((rows.map (failWeight (Ioi 0))).sum + (rows.map (runWeight (Ioi 0))).sum)) ∧
      ∀ b r, 0 < r → ((∀ b' r', 0 < r' → lawLogLik (gompDens b' r') (gompSurv b' r') rows ≤ lawLogLik (gompDens b r) (gompSurv b r) rows) ↔
        gompSurv b r t = (rows.map (runWeight (Ioi 0))).sum / ((rows.map (failWeight (Ioi 0))).sum + (rows.map (runWeight (Ioi 0))).sum)) := by
  refine ⟨fun b => rate_for b ht (by positivity) (by rw [div_lt_one (by linarith)]; linarith), fun b r hr => ?_⟩
  rw [← both_kinds gompertz_family (inAges_all h) ht ho hF hR (b, ⟨r, hr⟩)]
  exact ⟨fun k j => k j.1 j.2 j.2.2, fun k b' r' hr' => k (b', ⟨r', hr'⟩)⟩

end Surpyval.GammaBetaGompertzGompertz

#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_sharper
#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_none_explained
#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_one_sided_one_kind
#print axioms Surpyval.GammaBetaGompertzGompertz.gompertz_one_sided_curve
