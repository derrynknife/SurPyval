import SurpyvalProofs.TruncatedSaunders
import SurpyvalProofs.TruncatedOther

/-!
# The BirnbaumSaunders, seen through windows

**Theorem 15** of `docs/proofs/truncated.rst`: `saunders_limits` (a), `saunders_window_one_time` and `saunders_window_touch` (b).
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedSaundersLimits

open TruncatedDefinitions TruncatedPlanes TruncatedMembers TruncatedTiltLaws TruncatedLimits TruncatedLimitsRight TruncatedLimitsCeiling TruncatedTouch TruncatedLimitsWhole TruncatedGoesOut TruncatedSaunders TruncatedTiltMembers TruncatedTiltLimits

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## Members that gather -/

/-- The member with the time `t` at the place `ζ`, with `u = a exp (-t / 2)`. -/
noncomputable def about (ζ t a : ℝ) : ℝ × ℝ := (a * exp (-(t / 2)), (a - ζ) * exp (t / 2))

lemma about_inside {ζ t a : ℝ} (h1 : 0 < a) (h2 : ζ < a) : about ζ t a ∈ Inside := ⟨mul_pos h1 (exp_pos _), mul_pos (sub_pos.mpr h2) (exp_pos _)⟩

lemma place_about (ζ t a y : ℝ) : place (about ζ t a) y = a * (exp ((y - t) / 2) - exp (-((y - t) / 2))) + ζ * exp (-((y - t) / 2)) := by
  have e1 : exp ((y - t) / 2) = exp (-(t / 2)) * exp (y / 2) := by rw [← exp_add]; congr 1; ring
  have e2 : exp (-((y - t) / 2)) = exp (t / 2) * exp (-(y / 2)) := by rw [← exp_add]; congr 1; ring
  rw [e1, e2]; simp only [place, about]; ring

lemma place_about_at (ζ t a : ℝ) : place (about ζ t a) t = ζ := by rw [place_about]; simp

/-- Far below, a longer way down leaves next to nothing. -/
lemma normal_falls {α : Type*} {u : Filter α} {p q : α → ℝ} (h : Tendsto (fun k => q k - p k) u atTop) (hq : (∃ c, ∀ k, q k = c) ∨ Tendsto q u atBot) : Tendsto (fun k => normal.F (p k) / normal.F (q k)) u (𝓝 0) := by
  rcases hq with ⟨c, hc⟩ | hq
  · have : Tendsto p u atBot := by
      have := tendsto_atBot_add_const_left u c (tendsto_neg_atTop_atBot.comp h)
      refine this.congr fun k => ?_
      simp only [Function.comp_apply, hc]; ring
    simpa only [hc, zero_div, Function.comp_def] using (normal.low.comp this).div_const (normal.F c)
  · obtain ⟨g, hg, h'⟩ := TruncatedGather.normal_steep.left
    have mono : MonotoneOn (fun u => normal.F u * exp (-(g * u))) (Iic 0) := by
      have d : ∀ u, HasDerivAt (fun u => normal.F u * exp (-(g * u))) ((normal.f u - g * normal.F u) * exp (-(g * u))) u := fun u => by
        have h1 : HasDerivAt (fun u : ℝ => -(g * u)) (-g) u := by
          have := ((hasDerivAt_id u).const_mul g).neg
          rw [mul_one] at this; exact this
        refine ((normal.deriv u).mul h1.exp).congr_deriv ?_
        ring
      refine monotoneOn_of_deriv_nonneg (convex_Iic 0) (fun u _ => (d u).continuousAt.continuousWithinAt) (fun u _ => (d u).differentiableAt.differentiableWithinAt) fun u hu => ?_
      rw [(d u).deriv]
      rw [interior_Iic] at hu
      exact mul_nonneg (sub_nonneg.mpr (h' u hu.le)) (exp_pos _).le
    have fall : Tendsto (fun k => exp (-(g * (q k - p k)))) u (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (h.const_mul_atTop hg)
    refine squeeze_zero' (.of_forall fun a => (div_pos (normal.F_pos _) (normal.F_pos _)).le) ?_ fall
    filter_upwards [hq.eventually_le_atBot 0, h.eventually_ge_atTop 0] with k k1 k2
    have h3 := mono (mem_Iic.mpr (show p k ≤ 0 by linarith)) (mem_Iic.mpr k1) (show p k ≤ q k by linarith)
    simp only at h3
    rw [div_le_iff₀ (normal.F_pos _)]
    have e1 : exp (-(g * (q k - p k))) = exp (g * p k) * exp (-(g * q k)) := by rw [← exp_add]; congr 1; ring
    calc normal.F (p k) = normal.F (p k) * exp (-(g * p k)) * exp (g * p k) := by rw [mul_assoc, ← exp_add]; simp
      _ ≤ normal.F (q k) * exp (-(g * q k)) * exp (g * p k) := by gcongr
      _ = _ := by rw [e1]; ring

lemma sinh_way {x y : ℝ} (h : x < y) : exp x - exp (-x) < exp y - exp (-y) := by
  have := exp_lt_exp.mpr h; have := exp_lt_exp.mpr (neg_lt_neg h); linarith

/-- The members about a time that get steeper gather there, with any share before it. -/
lemma about_gathers (ζ t : ℝ) {θ : ℕ → Inside} {a : ℕ → ℝ} (ha : Tendsto a atTop atTop) (hθ : ∀ k, (θ k : ℝ × ℝ) = about ζ t (a k)) :
    Gathers atTop (fun k => saunders_member (inside_quadrant (θ k).2)) t (normal.F ζ) ∧ Steeply atTop (fun k => saunders_member (inside_quadrant (θ k).2)) t := by
  have up : ∀ y : ℝ, ∀ k, (saunders_member (inside_quadrant (θ k).2)).upTo y = normal.F (place (about ζ t (a k)) y) := fun y k => by rw [← hθ]; rfl
  have gap : ∀ x y : ℝ, x < y → Tendsto (fun k => place (about ζ t (a k)) y - place (about ζ t (a k)) x) atTop atTop := fun x y hxy => by
    have := tendsto_atTop_add_const_right _ (ζ * exp (-((y - t) / 2)) - ζ * exp (-((x - t) / 2))) (ha.atTop_mul_const (sub_pos.mpr (sinh_way (show (x - t) / 2 < (y - t) / 2 by linarith))))
    refine this.congr fun k => ?_
    rw [place_about, place_about]; ring
  have low : ∀ y < t, Tendsto (fun k => place (about ζ t (a k)) y) atTop atBot := fun y hy => by
    have := tendsto_atBot_add_const_left atTop ζ (tendsto_neg_atTop_atBot.comp (gap y t hy))
    refine this.congr fun k => ?_
    simp only [Function.comp_apply, place_about_at]; ring
  have high : ∀ y > t, Tendsto (fun k => place (about ζ t (a k)) y) atTop atTop := fun y hy => by
    have := tendsto_atTop_add_const_left atTop ζ (gap t y hy)
    refine this.congr fun k => ?_
    simp only [place_about_at]; ring
  have away : ∀ y ≤ t, (∃ c, ∀ k, place (about ζ t (a k)) y = c) ∨ Tendsto (fun k => place (about ζ t (a k)) y) atTop atBot := fun y hy => by
    rcases hy.eq_or_lt with rfl | hy
    · exact .inl ⟨ζ, fun k => place_about_at _ _ _⟩
    · exact .inr (low y hy)
  refine ⟨⟨⟨normal.F_pos _, normal.F_lt_one _⟩, ?_, fun x y hxy hy => ?_, fun x y hx hxy => ?_⟩, fun y hy => ?_⟩
  · simp only [up, place_about_at]; exact tendsto_const_nhds
  · induction x with
    | bot => simp only [Member.bot, zero_div]; exact tendsto_const_nhds
    | top => exact absurd hxy not_top_lt
    | coe x => simp only [up]; exact normal_falls (gap x y (EReal.coe_lt_coe_iff.mp hxy)) (away y hy)
  · induction y with
    | bot => exact absurd hxy not_lt_bot
    | top => simp only [Member.top, sub_self, zero_div]; exact tendsto_const_nhds
    | coe y =>
      simp only [up, ← (normal_neg _).1]
      refine normal_falls ((gap x y (EReal.coe_lt_coe_iff.mp hxy)).congr fun k => by ring) ?_
      rcases hx.eq_or_lt with rfl | hx
      · exact .inl ⟨-ζ, fun k => by rw [place_about_at]⟩
      · exact .inr (tendsto_neg_atTop_atBot.comp (high x hx))
  · -- the density over the chance before it is at least a share of the slope
    have slope : Tendsto (fun k => placeSlope (θ k) y) atTop atTop := by
      have h1 : Tendsto (fun k => a k * (exp (-(t / 2)) * exp (y / 2) / 2)) atTop atTop := ha.atTop_mul_const (by positivity)
      refine tendsto_atTop_mono (fun k => ?_) h1
      have := (θ k).2.2
      rw [hθ] at this ⊢
      have := mul_pos this (exp_pos (-(y / 2)))
      simp only [placeSlope, about] at *; linarith
    have e : ∀ k, (saunders_member (inside_quadrant (θ k).2)).dens y / (saunders_member (inside_quadrant (θ k).2)).upTo y = normal.f (place (about ζ t (a k)) y) / normal.F (place (about ζ t (a k)) y) * placeSlope (θ k) y := fun k => by
      rw [up, ← hθ]; change normal.f _ * placeSlope _ y / _ = _; ring
    simp only [e]
    obtain ⟨g, hg, h'⟩ := TruncatedGather.normal_steep.left
    rcases away y hy with ⟨c, hc⟩ | hl
    · simp only [hc]; exact slope.const_mul_atTop (div_pos (normal.pos c) (normal.F_pos c))
    · refine tendsto_atTop_mono' atTop ?_ (slope.const_mul_atTop hg)
      filter_upwards [hl.eventually_le_atBot 0] with k hk
      refine mul_le_mul_of_nonneg_right ?_ (placeSlope_pos (inside_quadrant (θ k).2) y).le
      rw [le_div_iff₀ (normal.F_pos _)]; exact h' _ hk

lemma place_of_share {z : ℝ} (h0 : 0 < z) (h1 : z < 1) : ∃ ζ, normal.F ζ = z := by
  obtain ⟨p, hp⟩ := (normal.low.eventually (gt_mem_nhds h0)).exists
  obtain ⟨q, hq⟩ := (normal.high.eventually (lt_mem_nhds h1)).exists
  exact mem_range_of_exists_le_of_exists_ge normal.cont_F ⟨p, hp.le⟩ ⟨q, hq.le⟩

/-- Members about `t` with the place `ζ` there and `u` above any number. -/
lemma about_seq (ζ t : ℝ) : ∃ (θ : ℕ → Inside) (a : ℕ → ℝ), Tendsto a atTop atTop ∧ ∀ k, (θ k : ℝ × ℝ) = about ζ t (a k) := by
  refine ⟨fun k => ⟨about ζ t ((k : ℝ) + (|ζ| + 1)), about_inside (by positivity) ?_⟩, fun k => (k : ℝ) + (|ζ| + 1), tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop, fun k => rfl⟩
  have := le_abs_self ζ; have : (0 : ℝ) ≤ k := k.cast_nonneg; linarith

theorem saunders_gatherer (t : ℝ) : Gatherer (fun θ : Inside => saunders_member (inside_quadrant θ.2)) t := fun z h0 h1 => by
  obtain ⟨ζ, rfl⟩ := place_of_share h0 h1
  obtain ⟨θ, a, ha, hθ⟩ := about_seq ζ t
  exact ⟨θ, about_gathers ζ t ha hθ⟩

lemma upTo_cont (e : EReal) : Continuous fun θ : ℝ × ℝ => saundersUpTo θ e := by
  induction e with
  | bot => exact continuous_const
  | top => exact continuous_const
  | coe y => exact normal.cont_F.comp (place_cont y)

lemma chance_cont (p q : EReal) : Continuous fun θ : ℝ × ℝ => saundersChance θ p q := (upTo_cont q).sub (upTo_cont p)

/-! ## Theorem 15 (b) -/

/-- There is a highest point among `u, v > 0`. -/
def SaundersHasBest (D : ι → LineRow) : Prop := ∃ θ : Inside, ∀ θ' : Inside, saundersLik D θ' ≤ saundersLik D θ

/-- **Theorem 15 (b), Theorem 3** for the BirnbaumSaunders. -/
theorem saunders_window_one_time (hD : Data D) {t : ℝ} (ht : Explains D t) (h : lastStart D < firstEnd D ∨ SomeKnown D) :
    ¬ SaundersHasBest D ∧ (SomeKnown D → ∀ M, ∃ θ : Inside, M < saundersLik D θ) ∧
      (¬ SomeKnown D → (∀ θ : Inside, saundersLik D θ < 0) ∧ ∀ e > 0, ∃ θ : Inside, -e < saundersLik D θ) := by
  by_cases hk : SomeKnown D
  · simpa only [SaundersHasBest, saunders_member_lik] using member_no_best_of_one_time hD ht (saunders_gatherer t) (.inr hk)
  · obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (h.resolve_right hk)
    simpa only [SaundersHasBest, saunders_member_lik] using member_no_best_of_one_time hD ⟨h1.le, h2.le⟩ (saunders_gatherer x) (.inl ⟨h1, h2⟩)

/-- Of the members with `u + v` above any number some give the side of a window up to `t` any share that is asked for. -/
lemma saunders_window_share {t : ℝ} {lw rw : EReal} (hl : lw < t) (hr : (t : EReal) < rw) {w : ℝ} (h0 : 0 < w) (h1 : w < 1) (K : ℝ) :
    ∃ θ : Inside, K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2 ∧ saundersChance θ lw t / saundersChance θ lw rw = w := by
  have at_z : ∀ z, 0 < z → z < 1 → ∀ V ∈ 𝓝 z, ∃ θ : Inside, K < (θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2 ∧ saundersChance θ lw t / saundersChance θ lw rw ∈ V := fun z z0 z1 V hV => by
    obtain ⟨ζ, rfl⟩ := place_of_share z0 z1
    obtain ⟨θ, a, ha, hθ⟩ := about_seq ζ t
    have G := (about_gathers ζ t ha hθ).1
    have lim := (G.here.sub (G.low hl)).div ((G.high hr).sub (G.low hl)) (by norm_num)
    rw [sub_zero, sub_zero, div_one] at lim
    obtain ⟨k, k1, k2⟩ := ((lim.eventually_mem hV).and ((ha.atTop_mul_const (exp_pos (-(t / 2)))).eventually_gt_atTop K)).exists
    refine ⟨θ k, ?_, k1⟩
    have := (θ k).2.2
    have e : (θ k : ℝ × ℝ).1 = a k * exp (-(t / 2)) := by rw [hθ]; rfl
    linarith
  obtain ⟨θa, ka, ha⟩ := at_z (w / 2) (by linarith) (by linarith) (Iio w) (Iio_mem_nhds (by linarith))
  obtain ⟨θb, kb, hb⟩ := at_z ((1 + w) / 2) (by linarith) (by linarith) (Ioi w) (Ioi_mem_nhds (by linarith))
  have cont : Continuous fun θ : Inside => saundersChance θ lw t / saundersChance θ lw rw :=
    ((chance_cont _ _).comp continuous_subtype_val).div ((chance_cont _ _).comp continuous_subtype_val) fun θ => (saunders_chance_pos (inside_quadrant θ.2) (hl.trans hr)).ne'
  obtain ⟨θ, hθ, e⟩ := (steep_connected K).intermediate_value ka kb cont.continuousOn ⟨le_of_lt ha, le_of_lt hb⟩
  exact ⟨θ, hθ, e⟩

/-- **Theorem 15 (b), Theorem 4** for the BirnbaumSaunders. The members that give the two sides of the one window the shares of the weights are then the highest points, and there is more than one. -/
theorem saunders_window_touch {c : ℝ} {lw rw : EReal} (hT : Touch D c lw rw) :
    (∀ θ : Inside, saundersLik D θ ≤ split (endWeight D c) (startWeight D c)) ∧ ((¬ ∀ i, Fills c lw rw (D i)) → ¬ SaundersHasBest D) ∧
    ((∀ i, Fills c lw rw (D i)) →
      (∀ θ : Inside, (∀ θ' : Inside, saundersLik D θ' ≤ saundersLik D θ) ↔ saundersChance θ lw c / saundersChance θ lw rw = endWeight D c / (endWeight D c + startWeight D c)) ∧
      ∃ θ θ' : Inside, θ ≠ θ' ∧ (∀ θ₁ : Inside, saundersLik D θ₁ ≤ saundersLik D θ) ∧ ∀ θ₁ : Inside, saundersLik D θ₁ ≤ saundersLik D θ') := by
  obtain ⟨h1, h2, h3⟩ := member_touch hT (saunders_gatherer c)
  simp only [saunders_member_lik] at h1 h2 h3
  refine ⟨h1, h2, fun hf => ⟨h3 hf, ?_⟩⟩
  obtain ⟨hu, hv⟩ := weights_pos hT
  have w0 : 0 < endWeight D c / (endWeight D c + startWeight D c) := by positivity
  have w1 : endWeight D c / (endWeight D c + startWeight D c) < 1 := (div_lt_one (by positivity)).mpr (by linarith)
  obtain ⟨θ, -, e⟩ := saunders_window_share hT.before hT.after w0 w1 0
  obtain ⟨θ', hK, e'⟩ := saunders_window_share hT.before hT.after w0 w1 ((θ : ℝ × ℝ).1 + (θ : ℝ × ℝ).2)
  exact ⟨θ, θ', fun h => lt_irrefl _ (h ▸ hK), (h3 hf θ).mpr e, (h3 hf θ').mpr e'⟩

/-! ## The edges and the corner -/

section
variable {α : Type*} {u : Filter α} {θ : α → ℝ × ℝ}

/-- Towards any parameters but `u = v = 0` the log-likelihood tends to its value there. -/
lemma quadrant_tends (hD : ∀ i, Fair (D i)) {θ₀ : ℝ × ℝ} (h0 : θ₀ ∈ Quadrant) (h : Tendsto θ u (𝓝 θ₀)) : Tendsto (fun k => saundersLik D (θ k)) u (𝓝 (saundersLik D θ₀)) := by
  refine tendsto_finsetSum _ fun i _ => ?_
  refine Tendsto.const_mul _ (Tendsto.sub ?_ ((((chance_cont _ _).tendsto θ₀).comp h).log (saunders_chance_pos h0 (hD i).window).ne'))
  cases es : (D i).seen with
  | «at» y =>
    have c : Continuous fun θ : ℝ × ℝ => normal.f (place θ y) * placeSlope θ y := (normal.cont.comp (place_cont y)).mul (placeSlope_cont y)
    exact ((c.tendsto θ₀).comp h).log (mul_pos (normal.pos _) (placeSlope_pos h0 y)).ne'
  | within p q => exact (((chance_cont p q).tendsto θ₀).comp h).log (saunders_chance_pos h0 ((hD i).range p q es)).ne'

/-- The length of a range under the law of the density `u exp (y / 2) + v exp (-y / 2)`, half of that at a known time. On the age `x` it is `(1 + c / x) / √x` with `c = v / u`, but for a factor. -/
noncomputable def placeLen (d : ℝ × ℝ) : LineSeen → ℝ
  | .at y => placeSlope d y
  | .within p q => place d q.toReal - place d p.toReal

open Classical in
/-- What a row adds with `u = v = 0`: in a window with two limits under that law; without a window `log (1 / 2)`; nothing in the others. -/
noncomputable def cornerAdd (d : ℝ × ℝ) (row : LineRow) : ℝ :=
  if row.l = ⊥ ∨ row.r = ⊤ then (if row.l = ⊥ ∧ row.r = ⊤ then row.n * log (1 / 2) else 0) else row.n * (log (placeLen d row.seen) - log (place d row.r.toReal - place d row.l.toReal))

/-- The log-likelihood at `u = v = 0`, come to in the direction `d`. -/
noncomputable def cornerValue (D : ι → LineRow) (d : ℝ × ℝ) : ℝ := ∑ i, cornerAdd d (D i)

/-- The chances at `u = v = 0`: half of the failures at the age 0, and half after every age. -/
noncomputable def halfUp : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (_ : ℝ) => 1 / 2

@[simp] lemma halfUp_bot : halfUp ⊥ = 0 := rfl
@[simp] lemma halfUp_top : halfUp ⊤ = 1 := rfl
@[simp] lemma halfUp_coe (y : ℝ) : halfUp y = 1 / 2 := rfl

lemma normal_half : normal.F 0 = 1 / 2 := by have := (normal_neg 0).1; rw [neg_zero] at this; linarith

variable (hq : ∀ k, θ k ∈ Quadrant) {d : ℝ × ℝ} (hd : d ∈ Aims) (hW : Tendsto (fun k => size (θ k)) u (𝓝 0)) (hA : Tendsto (fun k => aim (θ k)) u (𝓝 d))
include hq hW hA

lemma corner_place (y : ℝ) : Tendsto (fun k => place (θ k) y) u (𝓝 0) := by
  have := hW.mul (((place_cont y).tendsto d).comp hA)
  rw [zero_mul] at this
  exact this.congr fun k => (place_aim (hq k).2.2 y).symm

lemma corner_slope (y : ℝ) : Tendsto (fun k => placeSlope (θ k) y) u (𝓝 0) := by
  have := hW.mul (((placeSlope_cont y).tendsto d).comp hA)
  rw [zero_mul] at this
  exact this.congr fun k => (placeSlope_aim (hq k).2.2 y).symm

lemma corner_upTo (e : EReal) : Tendsto (fun k => saundersUpTo (θ k) e) u (𝓝 (halfUp e)) := by
  induction e with
  | bot => exact tendsto_const_nhds
  | top => exact tendsto_const_nhds
  | coe y =>
    have := (normal.cont_F.tendsto 0).comp (corner_place hq hW hA y)
    rw [normal_half] at this; exact this

/-- Of a stretch between two ages, over `u + v`. -/
lemma corner_share (p q : ℝ) : Tendsto (fun k => saundersChance (θ k) p q / size (θ k)) u (𝓝 (normal.f 0 * (place d q - place d p))) := by
  have ds : ContinuousAt (dslope normal.F 0) 0 := continuousAt_dslope_same.mpr (normal.deriv 0).differentiableAt
  have d0 : dslope normal.F 0 0 = normal.f 0 := by rw [dslope_same]; exact (normal.deriv 0).deriv
  have one : ∀ y : ℝ, Tendsto (fun k => (normal.F (place (θ k) y) - normal.F 0) / size (θ k)) u (𝓝 (normal.f 0 * place d y)) := fun y => by
    have a := ds.tendsto.comp (corner_place hq hW hA y)
    rw [d0] at a
    refine (a.mul (((place_cont y).tendsto d).comp hA)).congr fun k => ?_
    have s := sub_smul_dslope normal.F 0 (place (θ k) y)
    rw [sub_zero, smul_eq_mul] at s
    have h := (hq k).2.2
    change 0 < size (θ k) at h
    rw [← s]
    nth_rewrite 1 [place_aim h y]
    simp only [Function.comp_apply]; field_simp
  have := (one q).sub (one p)
  rw [← mul_sub] at this
  refine this.congr fun k => ?_
  simp only [saundersChance, saundersUpTo_coe]; ring

include hd

/-- A row in a window with two limits. -/
lemma corner_flat_row {row : LineRow} (hL : Fair row) (h1 : row.l ≠ ⊥) (h2 : row.r ≠ ⊤) : Tendsto (fun k => saundersAdd (θ k) row) u (𝓝 (cornerAdd d row)) := by
  obtain ⟨seen, l, r, n⟩ := row
  have hw : l < r := hL.window
  lift l to ℝ using ⟨(hw.trans_le le_top).ne, h1⟩
  lift r to ℝ using ⟨h2, (bot_le.trans_lt hw).ne'⟩
  have mono := place_mono (aims_quadrant hd)
  have f0 := normal.pos 0
  have hlr := EReal.coe_lt_coe_iff.mp hw
  have w := corner_share hq hW hA l r
  have w0 : 0 < normal.f 0 * (place d r - place d l) := mul_pos f0 (sub_pos.mpr (mono hlr))
  have pos := fun k => (show 0 < size (θ k) from (hq k).2.2)
  have wl := w.log w0.ne'
  simp only [cornerAdd, EReal.coe_ne_bot, EReal.coe_ne_top, or_self, if_false, EReal.toReal_coe]
  refine Tendsto.const_mul n ?_
  cases seen with
  | «at» y =>
    have s : Tendsto (fun k => normal.f (place (θ k) y) * placeSlope (aim (θ k)) y) u (𝓝 (normal.f 0 * placeSlope d y)) :=
      ((normal.cont.tendsto 0).comp (corner_place hq hW hA y)).mul (((placeSlope_cont y).tendsto d).comp hA)
    have sl := placeSlope_pos (aims_quadrant hd) y
    have := (s.log (mul_pos f0 sl).ne').sub wl
    rw [log_mul f0.ne' sl.ne', log_mul f0.ne' (sub_pos.mpr (mono hlr)).ne', add_sub_add_left_eq_sub] at this
    refine this.congr fun k => ?_
    have a := placeSlope_pos (aims_quadrant (aim_mem (hq k))) y
    have b := saunders_chance_pos (hq k) hw
    simp only [saundersSeen]
    rw [log_div b.ne' (pos k).ne', placeSlope_aim (pos k), log_mul (normal.pos _).ne' a.ne', log_mul (normal.pos _).ne' (mul_pos (pos k) a).ne', log_mul (pos k).ne' a.ne']; ring
  | within p q =>
    have hpq := hL.range p q rfl
    have hp : (l : EReal) ≤ p := hL.first
    have hr : q ≤ (r : EReal) := hL.last
    lift p to ℝ using ⟨(hpq.trans_le le_top).ne, ((EReal.bot_lt_coe l).trans_le hp).ne'⟩
    lift q to ℝ using ⟨(hr.trans_lt (EReal.coe_lt_top r)).ne, (bot_le.trans_lt hpq).ne'⟩
    have hpq' := EReal.coe_lt_coe_iff.mp hpq
    have s := corner_share hq hW hA p q
    have := (s.log (mul_pos f0 (sub_pos.mpr (mono hpq'))).ne').sub wl
    rw [log_mul f0.ne' (sub_pos.mpr (mono hpq')).ne', log_mul f0.ne' (sub_pos.mpr (mono hlr)).ne', add_sub_add_left_eq_sub] at this
    refine this.congr fun k => ?_
    have b := saunders_chance_pos (hq k) hw
    have c := saunders_chance_pos (hq k) hpq
    simp only [saundersSeen]
    rw [log_div b.ne' (pos k).ne', log_div c.ne' (pos k).ne']; ring

omit hd

/-- A row in another window, open where its range is. -/
lemma corner_open_row {row : LineRow} (hL : Fair row) (hw : row.l = ⊥ ∨ row.r = ⊤) (h1 : row.starts = ⊥ ∨ row.stops = ⊤) (h2 : row.Says) : Tendsto (fun k => saundersAdd (θ k) row) u (𝓝 (cornerAdd d row)) := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => simp [LineRow.starts, LineRow.stops] at h1
  | within p q =>
    have c : ∀ a b : EReal, Tendsto (fun k => saundersChance (θ k) a b) u (𝓝 (halfUp b - halfUp a)) := fun a b => (corner_upTo hq hW hA b).sub (corner_upTo hq hW hA a)
    have pos : ∀ a b : EReal, a < b → (a = ⊥ ∨ b = ⊤) → 0 < halfUp b - halfUp a := fun a b hab h => by
      induction a with
      | top => exact absurd hab not_top_lt
      | bot => induction b with
        | bot => exact absurd hab (lt_irrefl _)
        | top => norm_num
        | coe b => norm_num
      | coe a => induction b with
        | bot => exact absurd hab not_lt_bot
        | top => norm_num
        | coe b => simp at h
    have hpq := hL.range p q rfl
    have hwin : l < r := hL.window
    have := (((c p q).log (pos p q hpq h1).ne').sub ((c l r).log (pos l r hwin hw).ne')).const_mul n
    refine this.trans (le_of_eq ?_)
    congr 1
    -- the two ways to say it
    have hp : l ≤ p := hL.first
    have hq' : q ≤ r := hL.last
    have h1 : p = ⊥ ∨ q = ⊤ := h1
    have hw : l = ⊥ ∨ r = ⊤ := hw
    have h2 : l < p ∨ q < r := h2
    simp only [cornerAdd, if_pos hw]
    rcases h1 with rfl | rfl
    · obtain rfl : l = ⊥ := le_bot_iff.mp hp
      have hqr : q < r := h2.resolve_left (lt_irrefl _)
      lift q to ℝ using ⟨(hqr.trans_le le_top).ne, hpq.ne'⟩
      induction r with
      | bot => exact absurd hqr not_lt_bot
      | top => simp
      | coe r => simp
    · obtain rfl : r = ⊤ := top_le_iff.mp hq'
      have hlp : l < p := h2.resolve_right (lt_irrefl _)
      lift p to ℝ using ⟨hpq.ne, (bot_le.trans_lt hlp).ne'⟩
      induction l with
      | bot => norm_num
      | top => exact absurd hlp not_top_lt
      | coe l => simp

/-- And one whose range has two ends there is lost. -/
lemma corner_lost_row {row : LineRow} (hL : Fair row) (hw : row.l = ⊥ ∨ row.r = ⊤) {p q : ℝ} (h1 : row.starts = p) (h2 : row.stops = q) : Tendsto (fun k => saundersAdd (θ k) row) u atBot := by
  have c : ∀ a b : EReal, Tendsto (fun k => saundersChance (θ k) a b) u (𝓝 (halfUp b - halfUp a)) := fun a b => (corner_upTo hq hW hA b).sub (corner_upTo hq hW hA a)
  have wpos : 0 < halfUp row.r - halfUp row.l := by
    have := hL.window
    revert this hw; generalize row.l = l; generalize row.r = r; intro hw hlr
    induction l with
    | top => exact absurd hlr not_top_lt
    | bot => induction r with
      | bot => exact absurd hlr (lt_irrefl _)
      | top => norm_num
      | coe b => norm_num
    | coe a => induction r with
      | bot => exact absurd hlr not_lt_bot
      | top => norm_num
      | coe b => simp at hw
  have s : Tendsto (fun k => saundersSeen (θ k) row.seen) u (𝓝 0) ∧ ∀ k, 0 < saundersSeen (θ k) row.seen := by
    cases es : row.seen with
    | «at» y =>
      refine ⟨?_, fun k => mul_pos (normal.pos _) (placeSlope_pos (hq k) y)⟩
      have := ((normal.cont.tendsto 0).comp (corner_place hq hW hA y)).mul (corner_slope hq hW hA y)
      rw [mul_zero] at this; exact this
    | within p' q' =>
      refine ⟨?_, fun k => saunders_chance_pos (hq k) (hL.range _ _ es)⟩
      have e1 : p' = p := by rwa [LineRow.starts, es] at h1
      have e2 : q' = q := by rwa [LineRow.stops, es] at h2
      have := c p q
      rw [halfUp_coe, halfUp_coe, sub_self] at this
      rw [e1, e2]; exact this
  refine Tendsto.const_mul_atBot hL.weight ?_
  have a := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.mpr ⟨s.1, .of_forall s.2⟩)
  exact (a.atBot_add ((c _ _).log wpos.ne').neg).congr fun k => by simp only [Function.comp_apply]; ring

include hd

lemma row_kinds {row : LineRow} (hL : Fair row) : (row.l ≠ ⊥ ∧ row.r ≠ ⊤) ∨ ((row.l = ⊥ ∨ row.r = ⊤) ∧ ((row.starts = ⊥ ∨ row.stops = ⊤) ∨ ∃ p q : ℝ, row.starts = p ∧ row.stops = q)) := by
  by_cases h1 : row.l ≠ ⊥ ∧ row.r ≠ ⊤
  · exact .inl h1
  refine .inr ⟨by tauto, ?_⟩
  by_cases h2 : row.starts = ⊥ ∨ row.stops = ⊤
  · exact .inl h2
  obtain ⟨h3, h4⟩ := not_or.mp h2
  have h5 : row.starts ≠ ⊤ := fun e => h4 (top_le_iff.mp (e ▸ hL.order))
  have h6 : row.stops ≠ ⊥ := fun e => h3 (le_bot_iff.mp (e ▸ hL.order))
  exact .inr ⟨_, _, (EReal.coe_toReal h5 h3).symm, (EReal.coe_toReal h4 h6).symm⟩

lemma saunders_corner_ceiling [u.NeBot] (hD : Data D) {M : ℝ} (hM : ∀ᶠ k in u, M ≤ saundersLik D (θ k)) : FlatAllowed D ∧ M ≤ cornerValue D d := by
  have hF := fun i => (hD.legal i).fair
  have key : ∀ i, Under u (fun k => saundersAdd (θ k) (D i)) (cornerAdd d (D i)) := fun i => by
    rcases row_kinds hq hd hW hA (hF i) with ⟨h1, h2⟩ | ⟨h, h1 | ⟨p, q, h1, h2⟩⟩
    · exact (corner_flat_row hq hd hW hA (hF i) h1 h2).under
    · exact (corner_open_row hq hW hA (hF i) h h1 (hD.speaks i)).under
    · exact (corner_lost_row hq hW hA (hF i) h h1 h2).under_bot _
  refine ⟨fun i p q h1 h2 => ?_, sum_under key hM⟩
  by_contra hc
  exact none_lost key hM i (corner_lost_row hq hW hA (hF i) (by tauto) h1 h2)

lemma saunders_corner_tends (hD : Data D) (h : FlatAllowed D) : Tendsto (fun k => saundersLik D (θ k)) u (𝓝 (cornerValue D d)) := by
  refine tendsto_finsetSum _ fun i _ => ?_
  have hF := (hD.legal i).fair
  rcases row_kinds hq hd hW hA hF with ⟨h1, h2⟩ | ⟨h', h1 | ⟨p, q, h1, h2⟩⟩
  · exact corner_flat_row hq hd hW hA hF h1 h2
  · exact corner_open_row hq hW hA hF h' h1 (hD.speaks i)
  · have := h i p q h1 h2; tauto

end

/-! ## Theorem 15 (a) -/

/-- The values that the log-likelihood can tend to: `T`; the laws with `v = 0 < u`, which have half of the failures at the age 0; those with `u = 0 < v`, with half after every age; and those at `u = v = 0`, in any direction. -/
def saundersValues (D : ι → LineRow) : Set EReal :=
  {x | ∃ c : ℝ, Touched D c ∧ x = (split (endWeight D c) (startWeight D c) : ℝ)} ∪ {x | ∃ a : ℝ, 0 < a ∧ (x = (saundersLik D (a, 0) : ℝ) ∨ x = (saundersLik D (0, a) : ℝ))} ∪
    {x | FlatAllowed D ∧ ∃ d ∈ Aims, x = (cornerValue D d : ℝ)}

/-- The best of them. -/
noncomputable def saundersTop (D : ι → LineRow) : EReal := sSup (saundersValues D)

/-- Members along which something above 0 tends to 0 leave every compact set. -/
lemma out_of_low {X : Type*} [TopologicalSpace X] {f : X → ℝ} (hf : Continuous f) (pos : ∀ x, 0 < f x) {α : Type*} {u : Filter α} {θ : α → X} (low : Tendsto (fun k => f (θ k)) u (𝓝 0)) : Tendsto θ u (cocompact X) := by
  refine (hasBasis_cocompact.tendsto_right_iff).mpr fun K hK => ?_
  rcases K.eq_empty_or_nonempty with rfl | hne
  · exact .of_forall fun k => notMem_empty _
  obtain ⟨m, -, hm⟩ := hK.exists_isMinOn hne hf.continuousOn
  filter_upwards [low.eventually (gt_mem_nhds (pos m))] with k hk h'
  exact absurd (isMinOn_iff.mp hm _ h') (not_le.mpr hk)

lemma saunders_out_of_gathers {α : Type*} {u : Filter α} {θ : α → Inside} {t z : ℝ} (hG : Gathers u (fun k => saunders_member (inside_quadrant (θ k).2)) t z) : Tendsto θ u (cocompact Inside) :=
  out_of_low (f := fun θ : Inside => normal.F (place (θ : ℝ × ℝ) (t - 1))) (normal.cont_F.comp ((place_cont _).comp continuous_subtype_val)) (fun _ => normal.F_pos _)
    (hG.low (EReal.coe_lt_coe_iff.mpr (sub_one_lt t)))

lemma saunders_cont (hD : ∀ i, (D i).Legal) : Continuous fun θ : Inside => saundersLik D θ :=
  continuous_iff_continuousAt.mpr fun θ => quadrant_tends (fun i => (hD i).fair) (inside_quadrant θ.2) continuous_subtype_val.continuousAt

lemma saunders_ends (hD : Data D) (hN : NoTime D) : Ends (fun θ : Inside => saundersLik D θ) (saundersTop D) := by
  have hF := fun i => (hD.legal i).fair
  have le : ∀ {M x : ℝ}, (x : EReal) ∈ saundersValues D → M ≤ x → (M : EReal) ≤ saundersTop D := fun h hM => (EReal.coe_le_coe_iff.mpr hM).trans (le_sSup h)
  constructor
  · refine fun M hM => below_of_ultra (fun u hu hl => ?_) hM
    rcases ways u id (show Tendsto id (u : Filter Inside) (cocompact Inside) from hu) with hW | ⟨θ₀, h0, hn, hθ⟩
    · obtain ⟨c, hc, hb⟩ := saunders_steep (u := u) (θ := fun θ : Inside => (θ : ℝ × ℝ)) hD hN (fun θ => inside_quadrant θ.2) hW hl
      exact le (.inl (.inl ⟨c, hc, rfl⟩)) hb
    · have hθ' : Tendsto (fun θ : Inside => (θ : ℝ × ℝ)) u (𝓝 θ₀) := hθ.mono_right nhdsWithin_le_nhds
      by_cases hz : 0 < θ₀.1 + θ₀.2
      · have hb := ge_of_tendsto (quadrant_tends hF ⟨h0.1, h0.2, hz⟩ hθ') hl
        obtain ⟨x, y⟩ := θ₀
        rcases h0.1.eq_or_lt with e | e <;> dsimp only at e hz
        · subst e; exact le (.inl (.inr ⟨y, by linarith, .inr rfl⟩)) hb
        · rcases h0.2.eq_or_lt with e' | e' <;> dsimp only at e'
          · subst e'; exact le (.inl (.inr ⟨x, e, .inl rfl⟩)) hb
          · exact absurd ⟨e, e'⟩ hn
      · have e0 : θ₀.1 + θ₀.2 = 0 := le_antisymm (not_lt.mp hz) (add_nonneg h0.1 h0.2)
        have hW : Tendsto (fun θ : Inside => size (θ : ℝ × ℝ)) u (𝓝 0) := by
          have := ((continuous_fst.add continuous_snd).tendsto θ₀).comp hθ'
          rw [← e0]; exact this
        obtain ⟨d, hd, hA⟩ := aims_compact.ultrafilter_le_nhds (u.map fun θ : Inside => aim (θ : ℝ × ℝ)) (by
          rw [le_principal_iff]; exact Eventually.of_forall (f := (u : Filter Inside)) (p := fun θ : Inside => aim (θ : ℝ × ℝ) ∈ Aims) fun θ => aim_mem (inside_quadrant θ.2))
        obtain ⟨h1, h2⟩ := saunders_corner_ceiling (fun θ : Inside => inside_quadrant θ.2) hd hW hA hD hl
        exact le (.inr ⟨h1, d, hd, rfl⟩) h2
  · intro y hy
    obtain ⟨x, hx, hyx⟩ := lt_sSup_iff.mp hy
    have edge : ∀ θ₀ ∈ Corner, θ₀ ∉ Inside → 0 < θ₀.1 + θ₀.2 → y < saundersLik D θ₀ → ∃ᶠ θ : Inside in cocompact Inside, y < saundersLik D θ := fun θ₀ h0 hn hz h => by
      obtain ⟨θ, hθ⟩ := edge_way h0
      exact near_of (out_of_edge hn hθ) ((quadrant_tends hF ⟨h0.1, h0.2, hz⟩ (hθ.mono_right nhdsWithin_le_nhds)).eventually (lt_mem_nhds h))
    rcases hx with (⟨c, hc, rfl⟩ | ⟨a, ha, rfl | rfl⟩) | ⟨hA, d, hd, rfl⟩ <;> have hyx := EReal.coe_lt_coe_iff.mp hyx
    · obtain ⟨θ, z, hG, hl⟩ := member_touch_near (F := fun θ : Inside => saunders_member (inside_quadrant θ.2)) hD hc (saunders_gatherer c)
      refine near_of (saunders_out_of_gathers hG) ((hl.eventually (lt_mem_nhds hyx)).mono fun k hk => ?_)
      rwa [saunders_member_lik] at hk
    · exact edge (a, 0) ⟨ha.le, le_rfl⟩ (fun h => lt_irrefl _ h.2) (by simpa using ha) hyx
    · exact edge (0, a) ⟨le_rfl, ha.le⟩ (fun h => lt_irrefl _ h.1) (by simpa using ha) hyx
    · -- towards the corner in the direction `d`
      have hw : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
      have w0 : ∀ k : ℕ, 0 < 1 / ((k : ℝ) + 1) := fun k => by positivity
      let w : ℕ → ℝ := fun k => 1 / ((k : ℝ) + 1)
      let θ : ℕ → Inside := fun k => ⟨(w k * (d.1 + w k), w k * (d.2 + w k)), mul_pos (w0 k) (add_pos_of_nonneg_of_pos hd.1 (w0 k)), mul_pos (w0 k) (add_pos_of_nonneg_of_pos hd.2.1 (w0 k))⟩
      have es : ∀ k, size (θ k : ℝ × ℝ) = w k * (1 + 2 * w k) := fun k => by
        change w k * (d.1 + w k) + w k * (d.2 + w k) = _; linear_combination w k * hd.2.2
      have hw : Tendsto w atTop (𝓝 0) := hw
      have hW : Tendsto (fun k => size (θ k : ℝ × ℝ)) atTop (𝓝 0) := by
        simp only [es]; simpa using hw.mul ((hw.const_mul 2).const_add 1)
      have hA' : Tendsto (fun k => aim (θ k : ℝ × ℝ)) atTop (𝓝 d) := by
        have den := (hw.const_mul 2).const_add 1
        have a : ∀ x : ℝ, Tendsto (fun k => (x + w k) / (1 + 2 * w k)) atTop (𝓝 x) := fun x => by
          have := (hw.const_add x).div den (by norm_num); simpa [Pi.div_def] using this
        refine ((a d.1).prodMk_nhds (a d.2)).congr fun k => ?_
        have p : 0 < w k := w0 k
        have p' : 0 < 1 + 2 * w k := by linarith
        simp only [aim, es]
        ext
        · change _ = w k * (d.1 + w k) / _; field_simp
        · change _ = w k * (d.2 + w k) / _; field_simp
      refine near_of (θ := θ) ?_ ((saunders_corner_tends (fun k => inside_quadrant (θ k).2) hd hW hA' hD hA).eventually (lt_mem_nhds hyx))
      refine (hasBasis_cocompact.tendsto_right_iff).mpr fun K hK => ?_
      rcases K.eq_empty_or_nonempty with rfl | hne
      · exact .of_forall fun k => notMem_empty _
      obtain ⟨m, -, hm⟩ := hK.exists_isMinOn hne (f := fun θ : Inside => size (θ : ℝ × ℝ)) (by unfold size; fun_prop)
      filter_upwards [hW.eventually (gt_mem_nhds (show 0 < size (m : ℝ × ℝ) from (inside_quadrant m.2).2.2))] with k hk h'
      exact absurd (isMinOn_iff.mp hm _ h') (not_le.mpr hk)

/-- **Theorem 15 (a)** of truncated.rst, the BirnbaumSaunders. Where no time explains every row, or one time is touched from both sides and no row is an exact failure, along members that leave every closed and bounded set of `u, v > 0` the log-likelihood
ends no higher than the best of the values of `saundersValues`, and along some it tends to that; and there is a highest point exactly if some member is as good. -/
theorem saunders_limits (hD : Data D) (hN : NoTime D) :
    ((∀ θ : ℕ → Inside, Tendsto θ atTop (cocompact Inside) → limsup (fun k => (saundersLik D (θ k) : EReal)) atTop ≤ saundersTop D) ∧
      ∃ θ : ℕ → Inside, Tendsto θ atTop (cocompact Inside) ∧ Tendsto (fun k => (saundersLik D (θ k) : EReal)) atTop (𝓝 (saundersTop D))) ∧
    (SaundersHasBest D ↔ ∃ θ : Inside, saundersTop D ≤ (saundersLik D θ : EReal)) := by
  have e := saunders_ends hD hN
  exact ⟨ends_sequences e, ends_best_iff (saunders_cont hD.legal) e⟩

end Surpyval.TruncatedSaundersLimits

#print axioms Surpyval.TruncatedSaundersLimits.saunders_limits
#print axioms Surpyval.TruncatedSaundersLimits.saunders_window_one_time
#print axioms Surpyval.TruncatedSaundersLimits.saunders_window_touch
