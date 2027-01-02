import SurpyvalProofs.LargeShapes

/-!
# Counting the peaks on strips of shapes, for any rows

**Theorem 18 (c)** of `docs/proofs/counting_peaks.rst` for a Weibull (`peaks_counted`). A strip of shapes is `[u, v]`. The *curve* is the best rate at each shape: the one `k` at which the slope in `log k` is 0. The slope of the likelihood on the curve is `Row.alongLine c₁` there, whatever `c₁` is.

If that slope moves one way all over the strip and is not 0 at the two ends, the strip has one peak if the slope is above 0 at `u` and below 0 at `v`, and no other. So the likelihood has as many peaks as there are such strips.
-/

open Real Set Filter Topology

namespace Surpyval

/-- The slope in `log k`, over the rows. -/
noncomputable def rateSum (rows : List Row) (b k : ℝ) : ℝ := sumRows rows fun row => row.inRate b k
/-- The slope along the line on which `log k` moves at the rate `φ`: `D` of the page. -/
noncomputable def lineSum (rows : List Row) (φ b k : ℝ) : ℝ := sumRows rows fun row => row.alongLine φ b k
/-- Minus the second derivative in `log k` where the first is 0. -/
noncomputable def bendSum (rows : List Row) (b k : ℝ) : ℝ := sumRows rows fun row => row.bendsInRate b k
/-- How the slope of the curve moves, `Q - C ^ 2 / ℓ_cc` of the page: `Q` is the second derivative along the line, and `C` how the slope along it moves with `log k`. -/
noncomputable def curveBend (rows : List Row) (φ b k : ℝ) : ℝ :=
  (sumRows rows fun row => row.bendsAlong φ b k) + (sumRows rows fun row => row.inRateMoves φ b k) ^ 2 / bendSum rows b k

/-- A strip of the third kind. At each shape there is a best rate, at which the likelihood bends down. The slope of the curve moves one way, and is not 0 at the ends. -/
structure CurvedStrip (rows : List Row) (φ u v : ℝ) : Prop where
  start : 0 < u
  wide : u < v
  there : ∀ b ∈ Icc u v, ∃ k, 0 < k ∧ rateSum rows b k = 0
  bends : ∀ b ∈ Icc u v, ∀ k, 0 < k → rateSum rows b k = 0 → 0 < bendSum rows b k
  oneWay : (∀ b ∈ Icc u v, ∀ k, 0 < k → rateSum rows b k = 0 → curveBend rows φ b k < 0) ∨ (∀ b ∈ Icc u v, ∀ k, 0 < k → rateSum rows b k = 0 → 0 < curveBend rows φ b k)
  left : ∀ k, 0 < k → rateSum rows u k = 0 → lineSum rows φ u k ≠ 0
  right : ∀ k, 0 < k → rateSum rows v k = 0 → lineSum rows φ v k ≠ 0

/-- The slope of the curve is above 0 at the left end and below 0 at the right. -/
def GoesOver (rows : List Row) (φ u v : ℝ) : Prop :=
  (∀ k, 0 < k → rateSum rows u k = 0 → 0 < lineSum rows φ u k) ∧ ∀ k, 0 < k → rateSum rows v k = 0 → lineSum rows φ v k < 0

/-! ## The slopes in `b` and `c = log k` -/

/-- The second derivative in `log k`. -/
noncomputable def Row.rateTwice (b k : ℝ) (row : Row) : ℝ :=
  row.n * (-(k * hazSize row.l row.aliveAt b) + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (1 - k * hazSize row.aliveAt q b - etaOf (k * hazSize row.aliveAt q b))) row.goneBy -
    onEnd (fun r => etaOf (k * hazSize row.l r b) * (1 - k * hazSize row.l r b - etaOf (k * hazSize row.l r b))) row.r)

lemma onEnd_combine {F G : ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → F x = G x) : onEnd F q = onEnd G q := by
  induction q with
  | top => rfl
  | coe q => exact h q rfl

lemma onEnd_plus (F G : ℝ → ℝ) (c : ℝ) (q : WithTop ℝ) : onEnd (fun x => F x + c * G x) q = onEnd F q + c * onEnd G q := by
  induction q with
  | top => simp only [gEnd_top]; ring
  | coe q => rfl

section RowSlopes

variable {row : Row} (h : row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k)

include h hb hk in
lemma rateTwice_eq : row.rateTwice b k = row.inRate b k - row.bendsInRate b k := by
  obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts h
  unfold Row.rateTwice Row.inRate Row.bendsInRate
  have part : ∀ (p : ℝ) (q : WithTop ℝ), 0 ≤ p → (p : WithTop ℝ) < q → onEnd (fun q => etaOf (k * hazSize p q b) * (1 - k * hazSize p q b - etaOf (k * hazSize p q b))) q =
      onEnd (fun q => etaOf (k * hazSize p q b)) q - onEnd (fun q => 1 - chiOf (k * hazSize p q b)) q := fun p q hp hq => by
    induction q with
    | top => simp only [gEnd_top]; ring
    | coe q =>
      simp only [gEnd_coe]
      rw [← etaOf_chiOf (mul_pos hk (hazSize_pos hp (WithTop.coe_lt_coe.mp hq) hb))]; ring
  rw [part _ _ (hl.trans hls) hstop, part _ _ hl hlr]; ring

include h hb hk in
/-- In `log k` the slope of `inRate` is `rateTwice`. -/
lemma hasDeriv_inRate_log {c : ℝ} (hc : exp c = k) : HasDerivAt (fun c => row.inRate b (exp c)) (row.rateTwice b k) c := by
  have d := (Row.hasDeriv_rate h hb hk one_pos).2
  have e : HasDerivAt (fun x => x * (row.inRate b (x * k) / x)) (row.inRate b k - row.bendsInRate b k) 1 := by
    refine ((hasDerivAt_id (1:ℝ)).mul d).congr_deriv ?_
    simp only [id, one_mul, div_one, one_pow]; ring
  have g : HasDerivAt (fun y => exp (y - c)) 1 c := by
    have := ((hasDerivAt_id c).sub_const c).exp
    simpa using this
  have e' : HasDerivAt (fun x => x * (row.inRate b (x * k) / x)) (row.inRate b k - row.bendsInRate b k) (exp (c - c)) := by rw [sub_self, exp_zero]; exact e
  have f := e'.comp c g
  rw [mul_one, ← rateTwice_eq h hb hk] at f
  refine f.congr_of_eventuallyEq (Eventually.of_forall fun y => ?_)
  have p := (exp_pos (y - c)).ne'
  show row.inRate b (exp y) = exp (y - c) * (row.inRate b (exp (y - c) * k) / exp (y - c))
  rw [show exp (y - c) * k = exp y by rw [← hc, ← exp_add]; congr 1; ring]
  field_simp

/-- What another line adds. -/
lemma turn_line (φ δ : ℝ) : row.alongLine (φ + δ) b k = row.alongLine φ b k + δ * row.inRate b k := by
  unfold Row.alongLine Row.inRate
  have e : ∀ (p : ℝ) (q : WithTop ℝ), onEnd (fun q => etaOf (k * hazSize p q b) * (φ + δ + ageMean p q b)) q =
      onEnd (fun q => etaOf (k * hazSize p q b) * (φ + ageMean p q b)) q + δ * onEnd (fun q => etaOf (k * hazSize p q b)) q := fun p q => by
    rw [← onEnd_plus]; exact onEnd_combine fun x _ => by ring
  rw [e, e]; ring

lemma turn_moves (φ δ : ℝ) : row.inRateMoves (φ + δ) b k = row.inRateMoves φ b k + δ * row.rateTwice b k := by
  unfold Row.inRateMoves Row.rateTwice
  have e : ∀ (p : ℝ) (q : WithTop ℝ), onEnd (fun q => etaOf (k * hazSize p q b) * (1 - k * hazSize p q b - etaOf (k * hazSize p q b)) * (φ + δ + ageMean p q b)) q =
      onEnd (fun q => etaOf (k * hazSize p q b) * (1 - k * hazSize p q b - etaOf (k * hazSize p q b)) * (φ + ageMean p q b)) q +
        δ * onEnd (fun q => etaOf (k * hazSize p q b) * (1 - k * hazSize p q b - etaOf (k * hazSize p q b))) q := fun p q => by
    rw [← onEnd_plus]; exact onEnd_combine fun x _ => by ring
  rw [e, e]; ring

lemma turn_bends (φ δ : ℝ) : row.bendsAlong (φ + δ) b k = row.bendsAlong φ b k + 2 * δ * row.inRateMoves φ b k + δ ^ 2 * row.rateTwice b k := by
  unfold Row.bendsAlong Row.inRateMoves Row.rateTwice
  have e : ∀ (p : ℝ) (q : WithTop ℝ), onEnd (fun q => bendPart (k * hazSize p q b) (φ + δ + ageMean p q b) (ageVar p q b)) q =
      onEnd (fun q => bendPart (k * hazSize p q b) (φ + ageMean p q b) (ageVar p q b)) q +
        2 * δ * onEnd (fun q => etaOf (k * hazSize p q b) * (1 - k * hazSize p q b - etaOf (k * hazSize p q b)) * (φ + ageMean p q b)) q +
        δ ^ 2 * onEnd (fun q => etaOf (k * hazSize p q b) * (1 - k * hazSize p q b - etaOf (k * hazSize p q b))) q := fun p q => by
    rw [← onEnd_plus, ← onEnd_plus]; exact onEnd_combine fun x _ => by unfold bendPart; ring
  rw [e, e]; ring

end RowSlopes

section Joint

variable {b c : ℝ} (hb : 0 < b)
include hb

/-- Continuity in the two numbers at once, part by part. -/
lemma near_haz {p q : ℝ} (hp : 0 ≤ p) (hpq : p ≤ q) : ContinuousAt (fun x : ℝ × ℝ => exp x.2 * hazSize p q x.1) (b, c) := by
  have h1 : ContinuousAt (fun b => hazSize p q b) b := by
    rcases hpq.eq_or_lt with rfl | lt
    · have : (fun b => hazSize p p b) = fun _ => 0 := by funext b; simp [hazSize]
      rw [this]; exact continuousAt_const
    · exact (hasDeriv_hazSize hp lt hb).continuousAt
  exact (continuous_exp.comp continuous_snd).continuousAt.mul (ContinuousAt.comp (f := Prod.fst) (x := (b, c)) h1 continuousAt_fst)

lemma near_eta {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : ContinuousAt (fun x : ℝ × ℝ => etaOf (exp x.2 * hazSize p q x.1)) (b, c) :=
  ContinuousAt.comp (f := fun x : ℝ × ℝ => exp x.2 * hazSize p q x.1) (x := (b, c)) (hasDeriv_etaOf (mul_pos (exp_pos c) (hazSize_pos hp hpq hb))).continuousAt (near_haz hb hp hpq.le)

lemma near_mean {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : ContinuousAt (fun x : ℝ × ℝ => ageMean p q x.1) (b, c) :=
  ContinuousAt.comp (f := Prod.fst) (x := (b, c)) (hasDeriv_ageMean hp hpq hb).continuousAt continuousAt_fst

omit hb in
lemma near_onEnd {F : ℝ × ℝ → ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → ContinuousAt (fun y => F y x) (b, c)) : ContinuousAt (fun y => onEnd (F y) q) (b, c) := by
  induction q with
  | top => simp only [gEnd_top]; exact continuousAt_const
  | coe q => simp only [gEnd_coe]; exact h q rfl

omit hb in
lemma near_sum {rows : List Row} {F : Row → ℝ × ℝ → ℝ} (h : ∀ row ∈ rows, ContinuousAt (F row) (b, c)) : ContinuousAt (fun y => sumRows rows fun row => F row y) (b, c) :=
  tendsto_sumRows (c := fun row => F row (b, c)) h

lemma near_line {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (φ : ℝ) : ContinuousAt (fun x : ℝ × ℝ => lineSum rows φ x.1 (exp x.2)) (b, c) := by
  refine near_sum fun row hr => ?_
  obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  unfold Row.alongLine
  have zs : ContinuousAt (fun x : ℝ × ℝ => exp x.2 * hazSize row.l row.aliveAt x.1 * (φ + ageMean row.l row.aliveAt x.1)) (b, c) := by
    rcases hls.eq_or_lt with e | lt
    · have : (fun x : ℝ × ℝ => exp x.2 * hazSize row.l row.aliveAt x.1 * (φ + ageMean row.l row.aliveAt x.1)) = fun _ => 0 := by funext x; rw [e]; simp [hazSize]
      rw [this]; exact continuousAt_const
    · exact (near_haz hb hl hls).mul (continuousAt_const.add (near_mean hb hl lt))
  refine continuousAt_const.mul (((continuousAt_const.sub zs).add (near_onEnd fun q hq => ?_)).sub (near_onEnd fun r hr => ?_))
  · have := WithTop.coe_lt_coe.mp (hq ▸ hstop)
    exact (near_eta hb (hl.trans hls) this).mul (continuousAt_const.add (near_mean hb (hl.trans hls) this))
  · have := WithTop.coe_lt_coe.mp (hr ▸ hlr)
    exact (near_eta hb hl this).mul (continuousAt_const.add (near_mean hb hl this))

lemma near_twice {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ContinuousAt (fun x : ℝ × ℝ => sumRows rows fun row => row.rateTwice x.1 (exp x.2)) (b, c) := by
  refine near_sum fun row hr => ?_
  obtain ⟨-, hl, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  unfold Row.rateTwice
  have part : ∀ p q : ℝ, 0 ≤ p → p < q → ContinuousAt (fun x : ℝ × ℝ => etaOf (exp x.2 * hazSize p q x.1) * (1 - exp x.2 * hazSize p q x.1 - etaOf (exp x.2 * hazSize p q x.1))) (b, c) := fun p q hp hpq =>
    (near_eta hb hp hpq).mul ((continuousAt_const.sub (near_haz hb hp hpq.le)).sub (near_eta hb hp hpq))
  exact continuousAt_const.mul (((near_haz hb hl hls).neg.add (near_onEnd fun q hq => part _ _ (hl.trans hls) (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (near_onEnd fun r hr => part _ _ hl (WithTop.coe_lt_coe.mp (hr ▸ hlr))))

end Joint

/-- The slope of the root `c x` of `F x` where the slope of `F a` in its second number is not 0 at the root. -/
lemma root_slope {F F2 : ℝ → ℝ → ℝ} {c : ℝ → ℝ} {a f1 : ℝ} (h0 : ∀ᶠ x in 𝓝 a, F x (c x) = 0) (cc : ContinuousAt c a) (h1 : HasDerivAt (fun x => F x (c a)) f1 a)
    (h2 : ContinuousAt (fun q : ℝ × ℝ => F2 q.1 q.2) (a, c a)) (hn : F2 a (c a) ≠ 0) (der : ∀ᶠ x in 𝓝 a, ∀ y, HasDerivAt (F x) (F2 x y) y) : HasDerivAt c (-f1 / F2 a (c a)) a := by
  have between : ∀ x, ∃ y, (F x (c x) = 0 ∧ ∀ y, HasDerivAt (F x) (F2 x y) y) → |y - c a| ≤ |c x - c a| ∧ -F x (c a) = F2 x y * (c x - c a) := fun x => by
    by_cases hx : F x (c x) = 0 ∧ ∀ y, HasDerivAt (F x) (F2 x y) y
    · obtain ⟨e, d⟩ := hx
      rcases lt_trichotomy (c x) (c a) with k | k | k
      · obtain ⟨z, hz, s⟩ := exists_hasDerivAt_eq_slope (F x) (F2 x) k (fun z _ => (d z).continuousAt.continuousWithinAt) fun z _ => d z
        refine ⟨z, fun _ => ⟨?_, ?_⟩⟩
        · rw [abs_of_neg (by linarith [hz.2]), abs_of_neg (by linarith)]; linarith [hz.1]
        · rw [s, e]; have : c a - c x ≠ 0 := by linarith
          field_simp; ring
      · exact ⟨c a, fun _ => ⟨by simp, by rw [k] at e; rw [e, k]; ring⟩⟩
      · obtain ⟨z, hz, s⟩ := exists_hasDerivAt_eq_slope (F x) (F2 x) k (fun z _ => (d z).continuousAt.continuousWithinAt) fun z _ => d z
        refine ⟨z, fun _ => ⟨?_, ?_⟩⟩
        · rw [abs_of_pos (by linarith [hz.1]), abs_of_pos (by linarith)]; linarith [hz.2]
        · rw [s, e]; have : c x - c a ≠ 0 := by linarith
          field_simp; ring
    · exact ⟨0, fun h => absurd h hx⟩
  choose y hy using between
  have good : ∀ᶠ x in 𝓝[≠] a, F x (c x) = 0 ∧ ∀ y, HasDerivAt (F x) (F2 x y) y := nhdsWithin_le_nhds (h0.and der)
  have cp := cc.tendsto.mono_left (nhdsWithin_le_nhds (s := {a}ᶜ))
  have ly : Tendsto y (𝓝[≠] a) (𝓝 (c a)) := by
    rw [tendsto_iff_dist_tendsto_zero] at cp ⊢
    refine squeeze_zero' (Eventually.of_forall fun x => dist_nonneg) (good.mono fun x hx => ?_) cp
    rw [Real.dist_eq, Real.dist_eq]; exact (hy x hx).1
  have lvv : Tendsto (fun x => F2 x (y x)) (𝓝[≠] a) (𝓝 (F2 a (c a))) := by
    have k : Tendsto (fun x => (x, y x)) (𝓝[≠] a) (𝓝 (a, c a)) := (tendsto_id.mono_left nhdsWithin_le_nhds).prodMk_nhds ly
    exact Tendsto.comp (g := fun q : ℝ × ℝ => F2 q.1 q.2) h2 k
  have ls : Tendsto (fun x => (F x (c a) - F a (c a)) / (x - a)) (𝓝[≠] a) (𝓝 f1) := by
    have k := hasDerivAt_iff_tendsto_slope.mp h1
    rwa [slope_fun_def_field] at k
  rw [h0.self_of_nhds] at ls
  rw [hasDerivAt_iff_tendsto_slope, slope_fun_def_field]
  have alg : ∀ A B C D : ℝ, -A = B * C → B ≠ 0 → D ≠ 0 → -((A - 0) / D) / B = C / D := fun A B C D e hB hD => by
    rw [show A = -(B * C) by linarith]; field_simp; ring
  refine Tendsto.congr' ?_ (ls.neg.div lvv hn)
  filter_upwards [good, self_mem_nhdsWithin, lvv.eventually_ne hn] with x hx hne hnx
  exact alg _ _ _ _ (hy x hx).2 hnx (sub_ne_zero.mpr hne)

/-! ## The curve -/

section Curve

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says)
include h

/-- Where a path `c b` of the log rate has the slope `c'`. -/
lemma path_slopes {c : ℝ → ℝ} {c' b : ℝ} (hc : HasDerivAt c c' b) (hb : 0 < b) :
    HasDerivAt (fun b => sumRows rows fun row => row.valueAt b (exp (c b))) (lineSum rows c' b (exp (c b))) b ∧
    HasDerivAt (fun b => lineSum rows c' b (exp (c b))) (sumRows rows fun row => row.bendsAlong c' b (exp (c b))) b ∧
    HasDerivAt (fun b => rateSum rows b (exp (c b))) (sumRows rows fun row => row.inRateMoves c' b (exp (c b))) b :=
  ⟨hasDeriv_sumRows (F := fun row b => row.valueAt b (exp (c b))) (F' := fun row b => row.alongLine c' b (exp (c b))) fun row hr => Row.hasDeriv_valueAt (h row hr) hc.exp (exp_pos _) hb,
    hasDeriv_sumRows (F := fun row b => row.alongLine c' b (exp (c b))) (F' := fun row b => row.bendsAlong c' b (exp (c b))) fun row hr => Row.hasDeriv_alongLine (h row hr) hc.exp (exp_pos _) hb,
    hasDeriv_sumRows (F := fun row b => row.inRate b (exp (c b))) (F' := fun row b => row.inRateMoves c' b (exp (c b))) fun row hr => Row.hasDeriv_inRate (h row hr) hc.exp (exp_pos _) hb⟩

omit h in
lemma sumRows_scaled (F : Row → ℝ) (c : ℝ) : (sumRows rows fun row => c * F row) = c * sumRows rows F := by
  unfold sumRows; rw [List.sum_map_mul_left]

omit h in
lemma turn_sum (φ δ b k : ℝ) : lineSum rows (φ + δ) b k = lineSum rows φ b k + δ * rateSum rows b k := by
  unfold lineSum rateSum
  rw [← sumRows_scaled, ← sumRows_add]; exact sumRows_congr fun row _ => turn_line φ δ

omit h in
/-- On the curve the slope does not depend on the line. -/
lemma line_same {b k : ℝ} (h0 : rateSum rows b k = 0) (φ ψ : ℝ) : lineSum rows φ b k = lineSum rows ψ b k := by
  have := turn_sum (rows := rows) ψ (φ - ψ) b k
  rw [h0, mul_zero, add_zero, add_sub_cancel] at this; exact this

/-- A point is a peak only on the curve, with the slope of the curve 0. -/
lemma peak_on_curve {alpha beta : ℝ} (hp : IsPeak rows alpha beta) (φ : ℝ) : 0 < beta * alpha ^ (-beta) ∧ rateSum rows beta (beta * alpha ^ (-beta)) = 0 ∧ lineSum rows φ beta (beta * alpha ^ (-beta)) = 0 :=
  ⟨mul_pos hp.2.1 (rpow_pos_of_pos hp.1 _), (peak_flatAt h hp).1, (peak_flatAt h hp).2 φ⟩

lemma value_at {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) : logLik rows alpha beta = sumRows rows fun row => row.valueAt beta (exp (log (beta * alpha ^ (-beta)))) := by
  have p := rpow_pos_of_pos ha (-beta)
  have := logLik_sumRows h hb (mul_pos hb p)
  rw [show beta * alpha ^ (-beta) / beta = alpha ^ (-beta) by field_simp, ← logLik_rate hb ha] at this
  rw [exp_log (mul_pos hb p)]; exact this

include hs

/-- At a held shape the one best rate, and the signs of the slope on both sides. -/
lemma best_rate {b c₀ : ℝ} (hb : 0 < b) (h0 : rateSum rows b (exp c₀) = 0) :
    (∀ c, c ≠ c₀ → (sumRows rows fun row => row.valueAt b (exp c)) < sumRows rows fun row => row.valueAt b (exp c₀)) ∧
    (∀ c, c < c₀ → 0 < rateSum rows b (exp c)) ∧ ∀ c, c₀ < c → rateSum rows b (exp c) < 0 := by
  -- in the rate `x = k / b`
  have slope : ∀ c, (sumRows rows fun row => row.inRate b (exp c / b * b) / (exp c / b)) = rateSum rows b (exp c) / (exp c / b) := fun c => by
    rw [div_mul_cancel₀ _ hb.ne']
    unfold sumRows rateSum sumRows; simp only [div_eq_mul_inv]; rw [List.sum_map_mul_right]
  have value : ∀ c, rateLik rows b (exp c / b) = sumRows rows fun row => row.valueAt b (exp c) := fun c => logLik_sumRows h hb (exp_pos c)
  have pos : ∀ c, 0 < exp c / b := fun c => div_pos (exp_pos c) hb
  have top : ∀ c₁, rateSum rows b (exp c₁) = 0 → ∀ c, c ≠ c₁ → (sumRows rows fun row => row.valueAt b (exp c)) < sumRows rows fun row => row.valueAt b (exp c₁) := fun c₁ h1 c hc => by
    rw [← value, ← value]
    refine flat_is_top (fun x hx => hasDeriv_rateSum h hb hx) (fun x y hx hxy => slope_anti h hb hx hxy) (rate_shape h hs hb) (pos c₁) (by rw [slope, h1, zero_div]) (pos c) fun e => hc ?_
    exact exp_injective (by have := hb.ne'; field_simp at e; exact e)
  have ne : ∀ c, c ≠ c₀ → rateSum rows b (exp c) ≠ 0 := fun c hc e => lt_asymm (top c₀ h0 c hc) (top c e c₀ (Ne.symm hc))
  refine ⟨top c₀ h0, fun c hc => ?_, fun c hc => ?_⟩
  · have := slope_anti h hb (pos c) (show exp c / b ≤ exp c₀ / b from div_le_div_of_nonneg_right (exp_le_exp.mpr hc.le) hb.le)
    rw [slope, slope, h0, zero_div] at this
    exact lt_of_le_of_ne (by by_contra hcon; exact absurd this (not_le.mpr (div_neg_of_neg_of_pos (not_le.mp hcon) (pos c)))) (Ne.symm (ne c hc.ne))
  · have := slope_anti h hb (pos c₀) (show exp c₀ / b ≤ exp c / b from div_le_div_of_nonneg_right (exp_le_exp.mpr hc.le) hb.le)
    rw [slope, slope, h0, zero_div] at this
    exact lt_of_le_of_ne (by by_contra hcon; exact absurd this (not_le.mpr (div_pos (not_le.mp hcon) (pos c)))) (ne c hc.ne')

/-- The curve is continuous. -/
lemma curve_continuous {I : Set ℝ} (hI : ∀ b ∈ I, 0 < b) {K : ℝ → ℝ} (hK : ∀ b ∈ I, rateSum rows b (exp (K b)) = 0) : ContinuousOn K I := by
  intro a ha
  have a0 := hI a ha
  rw [ContinuousWithinAt, Metric.tendsto_nhds]
  intro ε hε
  have cont : ∀ c, ContinuousAt (fun b => rateSum rows b (exp c)) a := fun c => (path_slopes h (hasDerivAt_const a c) a0).2.2.continuousAt
  have s := best_rate h hs a0 (hK a ha)
  have e1 := (cont (K a - ε)).eventually (lt_mem_nhds (s.2.1 (K a - ε) (by linarith)))
  have e2 := (cont (K a + ε)).eventually (gt_mem_nhds (s.2.2 (K a + ε) (by linarith)))
  filter_upwards [nhdsWithin_le_nhds e1, nhdsWithin_le_nhds e2, self_mem_nhdsWithin] with b h1 h2 hb
  have t := best_rate h hs (hI b hb) (hK b hb)
  rw [Real.dist_eq, abs_lt]
  constructor
  · by_contra hc
    have : K b ≤ K a - ε := by linarith
    rcases this.eq_or_lt with e | lt
    · rw [← e, hK b hb] at h1; exact absurd h1 (lt_irrefl _)
    · linarith [t.2.2 _ lt]
  · by_contra hc
    have : K a + ε ≤ K b := by linarith
    rcases this.eq_or_lt with e | lt
    · rw [e, hK b hb] at h2; exact absurd h2 (lt_irrefl _)
    · linarith [t.2.1 _ lt]

/-- The slope of the likelihood on the curve, and the slope of that. -/
lemma curve_slopes {φ u v : ℝ} (hu : 0 < u) {K : ℝ → ℝ} (hK : ∀ b ∈ Icc u v, rateSum rows b (exp (K b)) = 0) {b : ℝ} (hb : b ∈ Ioo u v) (hB : 0 < bendSum rows b (exp (K b))) :
    HasDerivAt (fun b => sumRows rows fun row => row.valueAt b (exp (K b))) (lineSum rows φ b (exp (K b))) b ∧
    HasDerivAt (fun b => lineSum rows φ b (exp (K b))) (curveBend rows φ b (exp (K b))) b := by
  have b0 := hu.trans hb.1
  have near : ∀ᶠ x in 𝓝 b, x ∈ Icc u v := Icc_mem_nhds hb.1 hb.2
  have flat := hK b ⟨hb.1.le, hb.2.le⟩
  have twice : (sumRows rows fun row => row.rateTwice b (exp (K b))) = -bendSum rows b (exp (K b)) := by
    have e : (sumRows rows fun row => row.rateTwice b (exp (K b))) = rateSum rows b (exp (K b)) - bendSum rows b (exp (K b)) := by
      unfold rateSum bendSum; rw [← sumRows_sub]; exact sumRows_congr fun row hr => rateTwice_eq (h row hr) b0 (exp_pos _)
    rw [e, flat, zero_sub]
  -- the curve has a slope
  obtain ⟨c', hc⟩ : ∃ c', HasDerivAt K c' b := ⟨_, root_slope (F := fun b c => rateSum rows b (exp c)) (F2 := fun b c => sumRows rows fun row => row.rateTwice b (exp c))
    (near.mono hK) ((curve_continuous h hs (I := Icc u v) (fun x hx => hu.trans_le hx.1) hK).continuousAt near)
    (path_slopes h (hasDerivAt_const b (K b)) b0).2.2 (near_twice b0 h) (by simp only [twice]; linarith)
    ((eventually_gt_nhds b0).mono fun x hx y => hasDeriv_sumRows (F := fun row c => row.inRate x (exp c)) (F' := fun row c => row.rateTwice x (exp c)) fun row hr =>
      hasDeriv_inRate_log (h row hr) hx (exp_pos y) rfl)⟩
  obtain ⟨d1, d2, d3⟩ := path_slopes h hc b0
  refine ⟨by rwa [line_same flat φ c'], ?_⟩
  -- the slope in `log k` stays 0
  have zero : (sumRows rows fun row => row.inRateMoves c' b (exp (K b))) = 0 :=
    d3.unique ((hasDerivAt_const b (0:ℝ)).congr_of_eventuallyEq (near.mono hK))
  have t1 : (sumRows rows fun row => row.inRateMoves c' b (exp (K b))) = (sumRows rows fun row => row.inRateMoves φ b (exp (K b))) + (c' - φ) * sumRows rows fun row => row.rateTwice b (exp (K b)) := by
    rw [← sumRows_scaled, ← sumRows_add]
    exact sumRows_congr fun row _ => by rw [← turn_moves, add_sub_cancel]
  have t2 : (sumRows rows fun row => row.bendsAlong c' b (exp (K b))) = (sumRows rows fun row => row.bendsAlong φ b (exp (K b))) + 2 * (c' - φ) * (sumRows rows fun row => row.inRateMoves φ b (exp (K b))) +
      (c' - φ) ^ 2 * sumRows rows fun row => row.rateTwice b (exp (K b)) := by
    rw [← sumRows_scaled, ← sumRows_scaled, ← sumRows_add, ← sumRows_add]
    exact sumRows_congr fun row _ => by rw [← turn_bends, add_sub_cancel]
  have e : curveBend rows φ b (exp (K b)) = sumRows rows fun row => row.bendsAlong c' b (exp (K b)) := by
    unfold curveBend
    rw [zero, twice] at t1
    rw [t2, twice]
    have m : (sumRows rows fun row => row.inRateMoves φ b (exp (K b))) = (c' - φ) * bendSum rows b (exp (K b)) := by linarith
    rw [m]; have := hB.ne'; field_simp; ring
  rw [e]
  exact d2.congr_of_eventuallyEq (near.mono fun x hx => line_same (hK x hx) φ c')

/-- **One strip.** If the slope of the curve goes from above 0 to below 0 there is just one peak on it, and otherwise none. No peak is at an end. -/
theorem peaks_on_strip {φ u v : ℝ} (hC : CurvedStrip rows φ u v) :
    (GoesOver rows φ u v → ∃ alpha beta, IsPeak rows alpha beta ∧ beta ∈ Ioo u v ∧ ∀ a b, IsPeak rows a b → b ∈ Icc u v → a = alpha ∧ b = beta) ∧
    (¬GoesOver rows φ u v → ∀ alpha beta, IsPeak rows alpha beta → beta ∉ Icc u v) := by
  have hu := hC.start
  have pos : ∀ b ∈ Icc u v, 0 < b := fun b hb => hu.trans_le hb.1
  have ex : ∀ b, ∃ c, b ∈ Icc u v → rateSum rows b (exp c) = 0 := fun b => by
    by_cases hb : b ∈ Icc u v
    · obtain ⟨k, hk, e⟩ := hC.there b hb
      exact ⟨log k, fun _ => by rw [exp_log hk]; exact e⟩
    · exact ⟨0, fun h => absurd h hb⟩
  choose K hK using ex
  have mu : u ∈ Icc u v := ⟨le_rfl, hC.wide.le⟩
  have mv : v ∈ Icc u v := ⟨hC.wide.le, le_rfl⟩
  -- the best rate is the only one
  have only : ∀ b ∈ Icc u v, ∀ k, 0 < k → rateSum rows b k = 0 → k = exp (K b) := fun b hb k hk e => by
    by_contra hne
    have hc : log k ≠ K b := fun e => hne (by rw [← e, exp_log hk])
    have t := best_rate h hs (pos b hb) (hK b hb)
    rcases lt_or_gt_of_ne hc with lt | lt
    · have := t.2.1 _ lt; rw [exp_log hk, e] at this; exact lt_irrefl _ this
    · have := t.2.2 _ lt; rw [exp_log hk, e] at this; exact lt_irrefl _ this
  have der := fun b (hb : b ∈ Ioo u v) => curve_slopes h hs (φ := φ) hu hK hb (hC.bends b ⟨hb.1.le, hb.2.le⟩ _ (exp_pos _) (hK b ⟨hb.1.le, hb.2.le⟩))
  have contK := curve_continuous h hs pos hK
  have cont : ContinuousOn (fun b => lineSum rows φ b (exp (K b))) (Icc u v) := fun b hb =>
    ContinuousAt.comp_continuousWithinAt (f := fun b => (b, K b)) (g := fun x : ℝ × ℝ => lineSum rows φ x.1 (exp x.2)) (near_line (pos b hb) h φ) (continuousWithinAt_id.prodMk (contK b hb))
  -- where the peaks are
  have at0 : ∀ alpha beta, IsPeak rows alpha beta → beta ∈ Icc u v → beta * alpha ^ (-beta) = exp (K beta) ∧ lineSum rows φ beta (exp (K beta)) = 0 ∧ beta ∈ Ioo u v := fun alpha beta hp hb => by
    obtain ⟨p1, p2, p3⟩ := peak_on_curve h hp φ
    have e := only beta hb _ p1 p2
    refine ⟨e, e ▸ p3, lt_of_le_of_ne hb.1 fun hc => ?_, lt_of_le_of_ne hb.2 fun hc => ?_⟩
    · subst hc; exact hC.left _ p1 p2 p3
    · subst hc; exact hC.right _ p1 p2 p3
  have scale : ∀ {alpha beta : ℝ}, 0 < alpha → 0 < beta → beta * alpha ^ (-beta) = exp (K beta) → alpha = scaleAt beta (exp (K beta) / beta) := fun {alpha beta} ha hb e => by
    rw [← e, mul_div_cancel_left₀ _ hb.ne', scaleAt_rate ha hb]
  rcases hC.oneWay with down | up
  · -- the slope of the curve falls
    have anti : StrictAntiOn (fun b => lineSum rows φ b (exp (K b))) (Icc u v) := by
      refine strictAntiOn_of_deriv_neg (convex_Icc u v) cont fun b hb => ?_
      rw [interior_Icc] at hb
      rw [(der b hb).2.deriv]
      exact down b ⟨hb.1.le, hb.2.le⟩ _ (exp_pos _) (hK b ⟨hb.1.le, hb.2.le⟩)
    constructor
    · rintro ⟨gu, gv⟩
      have gu := gu _ (exp_pos _) (hK u mu)
      have gv := gv _ (exp_pos _) (hK v mv)
      obtain ⟨b₀, hb₀, e0⟩ := intermediate_value_Icc' hC.wide.le cont ⟨gv.le, gu.le⟩
      have e0 : lineSum rows φ b₀ (exp (K b₀)) = 0 := e0
      have hi : b₀ ∈ Ioo u v := ⟨lt_of_le_of_ne hb₀.1 fun e => by rw [← e] at e0; linarith, lt_of_le_of_ne hb₀.2 fun e => by rw [e] at e0; linarith⟩
      have p0 := pos b₀ hb₀
      have a0 : 0 < scaleAt b₀ (exp (K b₀) / b₀) := scaleAt_pos (div_pos (exp_pos _) p0)
      have r0 : b₀ * scaleAt b₀ (exp (K b₀) / b₀) ^ (-b₀) = exp (K b₀) := by rw [rate_scaleAt p0 (div_pos (exp_pos _) p0)]; field_simp
      -- the curve is highest there
      have high : ∀ b ∈ Ioo u v, b ≠ b₀ → (sumRows rows fun row => row.valueAt b (exp (K b))) < sumRows rows fun row => row.valueAt b₀ (exp (K b₀)) := fun b hb hne => by
        rcases lt_or_gt_of_ne hne with lt | lt
        · have m : StrictMonoOn (fun b => sumRows rows fun row => row.valueAt b (exp (K b))) (Icc b b₀) := by
            refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x hx => (der x ⟨hb.1.trans_le hx.1, hx.2.trans_lt hi.2⟩).1.continuousAt.continuousWithinAt) fun x hx => ?_
            rw [interior_Icc] at hx
            rw [(der x ⟨hb.1.trans hx.1, hx.2.trans hi.2⟩).1.deriv]
            have := anti ⟨(hb.1.trans hx.1).le, (hx.2.trans hi.2).le⟩ hb₀ hx.2
            simp only [e0] at this; exact this
          exact m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
        · have m : StrictAntiOn (fun b => sumRows rows fun row => row.valueAt b (exp (K b))) (Icc b₀ b) := by
            refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (fun x hx => (der x ⟨hi.1.trans_le hx.1, hx.2.trans_lt hb.2⟩).1.continuousAt.continuousWithinAt) fun x hx => ?_
            rw [interior_Icc] at hx
            rw [(der x ⟨hi.1.trans hx.1, hx.2.trans hb.2⟩).1.deriv]
            have := anti hb₀ ⟨(hi.1.trans hx.1).le, (hx.2.trans hb.2).le⟩ hx.1
            simp only [e0] at this; exact this
          exact m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
      refine ⟨scaleAt b₀ (exp (K b₀) / b₀), b₀, ⟨a0, p0, ?_⟩, hi, fun a b hp hb => ?_⟩
      · filter_upwards [(continuous_fst.tendsto (scaleAt b₀ (exp (K b₀) / b₀), b₀)).eventually (Ioi_mem_nhds a0), (continuous_snd.tendsto (scaleAt b₀ (exp (K b₀) / b₀), b₀)).eventually (Ioo_mem_nhds hi.1 hi.2)] with q q1 q2 hne
        have q1 : 0 < q.1 := q1
        have qb := pos q.2 ⟨q2.1.le, q2.2.le⟩
        rw [value_at h q1 qb, value_at h a0 p0, r0, log_exp]
        have t := best_rate h hs qb (hK q.2 ⟨q2.1.le, q2.2.le⟩)
        by_cases c : log (q.2 * q.1 ^ (-q.2)) = K q.2
        · rw [c]
          refine high q.2 q2 fun e => hne ?_
          have e1 : q.2 * q.1 ^ (-q.2) = exp (K q.2) := by rw [← c, exp_log (mul_pos qb (rpow_pos_of_pos q1 _))]
          have := scale q1 qb e1
          rw [e] at this
          exact Prod.ext this e
        · refine (t.1 _ c).trans_le ?_
          by_cases e : q.2 = b₀
          · rw [e]
          · exact (high q.2 q2 e).le
      · obtain ⟨e1, e2, -⟩ := at0 a b hp hb
        have e : b = b₀ := by
          by_contra hne
          rcases lt_or_gt_of_ne hne with lt | lt
          · have := anti hb hb₀ lt; simp only [e0, e2] at this; exact lt_irrefl _ this
          · have := anti hb₀ hb lt; simp only [e0, e2] at this; exact lt_irrefl _ this
        exact ⟨by rw [scale hp.1 hp.2.1 e1, e], e⟩
    · intro hno alpha beta hp hb
      obtain ⟨-, e2, hi⟩ := at0 alpha beta hp hb
      refine hno ⟨fun k hk e => ?_, fun k hk e => ?_⟩
      · rw [only u mu k hk e]
        have := anti mu hb hi.1; simp only [e2] at this; exact this
      · rw [only v mv k hk e]
        have := anti hb mv hi.2; simp only [e2] at this; exact this
  · -- the slope of the curve rises
    have mono : StrictMonoOn (fun b => lineSum rows φ b (exp (K b))) (Icc u v) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc u v) cont fun b hb => ?_
      rw [interior_Icc] at hb
      rw [(der b hb).2.deriv]
      exact up b ⟨hb.1.le, hb.2.le⟩ _ (exp_pos _) (hK b ⟨hb.1.le, hb.2.le⟩)
    have none : ∀ alpha beta, IsPeak rows alpha beta → beta ∉ Icc u v := fun alpha beta hp hb => by
      obtain ⟨e1, e2, hi⟩ := at0 alpha beta hp hb
      have ea := scale hp.1 hp.2.1 e1
      have p0 := pos beta hb
      -- near points of the curve are not below it
      have cK := contK.continuousAt (Icc_mem_nhds hi.1 hi.2)
      have way : Tendsto (fun b => (scaleAt b (exp (K b) / b), b)) (𝓝 beta) (𝓝 (alpha, beta)) := by
        have c : ContinuousAt (fun b => scaleAt b (exp (K b) / b)) beta :=
          ((cK.rexp).div continuousAt_id p0.ne').rpow (continuousAt_const.div continuousAt_id p0.ne') (Or.inl (div_pos (exp_pos _) p0).ne')
        have t := c.tendsto
        simp only [← ea] at t
        exact t.prodMk_nhds tendsto_id
      obtain ⟨b, ⟨hb1, hb2⟩, hb3⟩ := (((way.eventually hp.2.2).and (Ioo_mem_nhds hi.1 hi.2)).filter_mono nhdsWithin_le_nhds |>.and (self_mem_nhdsWithin (s := Ioi beta))).exists
      have hb3 : beta < b := hb3
      have qb := hu.trans hb2.1
      have less := hb1 fun e => hb3.ne' (congrArg Prod.snd e)
      have ab : 0 < scaleAt b (exp (K b) / b) := scaleAt_pos (div_pos (exp_pos _) qb)
      rw [value_at h ab qb, value_at h hp.1 p0, rate_scaleAt qb (div_pos (exp_pos _) qb), mul_div_cancel₀ _ qb.ne', e1, log_exp, log_exp] at less
      have m : StrictMonoOn (fun b => sumRows rows fun row => row.valueAt b (exp (K b))) (Icc beta b) := by
        refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x hx => (der x ⟨hi.1.trans_le hx.1, hx.2.trans_lt hb2.2⟩).1.continuousAt.continuousWithinAt) fun x hx => ?_
        rw [interior_Icc] at hx
        rw [(der x ⟨hi.1.trans hx.1, hx.2.trans hb2.2⟩).1.deriv]
        have := mono hb ⟨(hi.1.trans hx.1).le, (hx.2.trans hb2.2).le⟩ hx.1
        simp only [e2] at this; exact this
      exact lt_asymm less (m ⟨le_rfl, hb3.le⟩ ⟨hb3.le, le_rfl⟩ hb3)
    refine ⟨fun ⟨gu, gv⟩ => ?_, fun _ => none⟩
    have gu := gu _ (exp_pos _) (hK u mu)
    have gv := gv _ (exp_pos _) (hK v mv)
    have := mono mu mv hC.wide
    simp only at this; linarith

/-- **Theorem 18 (c).** The shapes from `e 0` to `e n` are cut into `n` strips. On each either no point has both slopes 0, or it is a `CurvedStrip`; and no point before `e 0` or after `e n` has both slopes 0. Then there are exactly as many peaks as there are curved strips on which the slope of the curve goes from above 0 to below 0. -/
theorem peaks_counted (e φ : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1)) (small : ∀ b k, 0 < b → b < e 0 → 0 < k → ¬FlatAt rows b k) (large : ∀ b k, e n < b → 0 < k → ¬FlatAt rows b k)
    (strips : ∀ i < n, (∀ b ∈ Icc (e i) (e (i + 1)), ∀ k, 0 < k → ¬FlatAt rows b k) ∨ CurvedStrip rows (φ i) (e i) (e (i + 1))) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard = {i | i < n ∧ CurvedStrip rows (φ i) (e i) (e (i + 1)) ∧ GoesOver rows (φ i) (e i) (e (i + 1))}.encard := by
  classical
  have ex : ∀ i, ∃ p : ℝ × ℝ, i ∈ {i | i < n ∧ CurvedStrip rows (φ i) (e i) (e (i + 1)) ∧ GoesOver rows (φ i) (e i) (e (i + 1))} →
      IsPeak rows p.1 p.2 ∧ p.2 ∈ Ioo (e i) (e (i + 1)) ∧ ∀ a b, IsPeak rows a b → b ∈ Icc (e i) (e (i + 1)) → a = p.1 ∧ b = p.2 := fun i => by
    by_cases hi : i ∈ {i | i < n ∧ CurvedStrip rows (φ i) (e i) (e (i + 1)) ∧ GoesOver rows (φ i) (e i) (e (i + 1))}
    · obtain ⟨a, b, h1, h2, h3⟩ := (peaks_on_strip h hs hi.2.1).1 hi.2.2
      exact ⟨(a, b), fun _ => ⟨h1, h2, h3⟩⟩
    · exact ⟨(0, 0), fun h => absurd h hi⟩
  choose p hp using ex
  have im : {p : ℝ × ℝ | IsPeak rows p.1 p.2} = p '' {i | i < n ∧ CurvedStrip rows (φ i) (e i) (e (i + 1)) ∧ GoesOver rows (φ i) (e i) (e (i + 1))} := by
    ext q
    constructor
    · intro hq
      have hq : IsPeak rows q.1 q.2 := hq
      have flat := peak_flatAt h hq
      have k0 : 0 < q.2 * q.1 ^ (-q.2) := mul_pos hq.2.1 (rpow_pos_of_pos hq.1 _)
      have lo : e 0 ≤ q.2 := by by_contra hc; exact small _ _ hq.2.1 (not_le.mp hc) k0 flat
      have hi : q.2 ≤ e n := by by_contra hc; exact large _ _ (not_le.mp hc) k0 flat
      -- the strip it is on
      have find : ∀ m ≤ n, q.2 ≤ e m → (∃ i < m, q.2 ∈ Icc (e i) (e (i + 1))) ∨ q.2 = e 0 := fun m => by
        induction m with
        | zero => exact fun _ hm => Or.inr (le_antisymm hm lo)
        | succ m ih =>
          intro hm hq'
          rcases le_total q.2 (e m) with c | c
          · rcases ih (by omega) c with ⟨i, hi, k⟩ | k
            · exact Or.inl ⟨i, by omega, k⟩
            · exact Or.inr k
          · exact Or.inl ⟨m, by omega, c, hq'⟩
      have : ∃ i < n, q.2 ∈ Icc (e i) (e (i + 1)) := by
        rcases find n le_rfl hi with k | k
        · exact k
        · exact ⟨0, hn, k.ge, k.le.trans (order 0 hn).le⟩
      obtain ⟨i, hin, hi⟩ := this
      have hC := (strips i hin).resolve_left fun hc => hc _ hi _ k0 flat
      have hG : GoesOver rows (φ i) (e i) (e (i + 1)) := by
        by_contra hc; exact (peaks_on_strip h hs hC).2 hc _ _ hq hi
      refine ⟨i, ⟨hin, hC, hG⟩, ?_⟩
      obtain ⟨e1, e2⟩ := (hp i ⟨hin, hC, hG⟩).2.2 _ _ hq hi
      exact (Prod.ext e1 e2).symm
    · rintro ⟨i, hi, rfl⟩
      exact (hp i hi).1
  have inj : InjOn p {i | i < n ∧ CurvedStrip rows (φ i) (e i) (e (i + 1)) ∧ GoesOver rows (φ i) (e i) (e (i + 1))} := by
    have up : ∀ i j, i ≤ j → j ≤ n → e i ≤ e j := fun i j hij => by
      induction j, hij using Nat.le_induction with
      | base => exact fun _ => le_rfl
      | succ j _ ih => exact fun hj => (ih (by omega)).trans (order j (by omega)).le
    have apart : ∀ i j, i < j → j < n → i ∈ {i | i < n ∧ CurvedStrip rows (φ i) (e i) (e (i + 1)) ∧ GoesOver rows (φ i) (e i) (e (i + 1))} →
        j ∈ {i | i < n ∧ CurvedStrip rows (φ i) (e i) (e (i + 1)) ∧ GoesOver rows (φ i) (e i) (e (i + 1))} → p i ≠ p j := fun i j hij hj hi hj' e' => by
      have h1 := (hp i hi).2.1.2
      have h2 := (hp j hj').2.1.1
      have h3 := up (i + 1) j hij hj.le
      rw [e'] at h1; linarith
    intro i hi j hj e'
    rcases lt_trichotomy i j with k | k | k
    · exact absurd e' (apart i j k hj.1 hi hj)
    · exact k
    · exact absurd e'.symm (apart j i k hi.1 hj hi)
  rw [im, inj.encard_image]

/-- **The whole count, for any rows**: Theorem 17 up to `e 0`, Theorem 16 from `e n` on, and Theorem 18 (c) between them. -/
theorem peaks_counted_whole {P T g : ℝ} (e φ : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (order : ∀ i < n, e i < e (i + 1))
    (near : ∀ row ∈ rows, row.Within (e 0)) (hR : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt) (small : (sumRows rows fun row => row.n * row.smallCost (e 0) (oneMost rows (e 0))) < 0)
    (hE : EndsAt rows P T g) (large : SteepEnough rows P T g (e n))
    (strips : ∀ i < n, (∀ b ∈ Icc (e i) (e (i + 1)), ∀ k, 0 < k → ¬FlatAt rows b k) ∨ CurvedStrip rows (φ i) (e i) (e (i + 1))) :
    {p : ℝ × ℝ | IsPeak rows p.1 p.2}.encard = {i | i < n ∧ CurvedStrip rows (φ i) (e i) (e (i + 1)) ∧ GoesOver rows (φ i) (e i) (e (i + 1))}.encard :=
  peaks_counted h hs e φ hn order (fun _ _ hb hb' hk => no_flat_small h near hR small hb hb'.le hk) (fun _ _ hb hk => no_flat_large h hE large hb.le hk) strips

end Curve

end Surpyval

#print axioms Surpyval.peaks_counted_whole

#print axioms Surpyval.peaks_counted
