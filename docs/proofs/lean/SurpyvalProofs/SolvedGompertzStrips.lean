import SurpyvalProofs.SolvedGompertzNumbers
import SurpyvalProofs.CurvePeaks

/-!
# A strip of shapes with one peak, for a Gompertz

Theorem 18 (c) of `docs/proofs/counting_peaks.rst` for one strip, for a Gompertz with a shape anywhere on the line. `docs/proofs/solved_gompertz.rst` uses it for its Theorem 2. The *curve* is the best rate at each shape.
`GCurved` is a strip on which the slope of the curve moves one way and is not 0 at the ends; it has one peak if the slope is above 0 at the left end and below 0 at the right (`GOver`), and no other (`g_peaks_on_strip`).
The proofs are those of `CurvePeaks.lean`, which ask for `b > 0` nowhere but in the hazards of a Weibull.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedGompertzStrips

open SolvedGompertzCurve SolvedGompertzRight SolvedGompertzRate SolvedGompertzPieces SolvedGompertzNumbers SolvedManyPeaksRows SolvedManyPeaksBend SolvedManyPeaksBest SolvedManyPeaksCeiling SolvedManyPeaksRate

variable {rows : List Row}

/-- How the slope of the curve moves, `Q - C ^ 2 / ℓ_cc` of the page: `Q` is the second derivative along the line, and `C` how the slope along it moves with `log k`. -/
noncomputable def gCurveBend (rows : List Row) (φ b k : ℝ) : ℝ :=
  (sumRows rows fun row => row.gBends φ b k) + (sumRows rows fun row => row.gRateMoves φ b k) ^ 2 / gBendSum rows b k

/-- A strip of the third kind. At each shape there is a best rate, at which the likelihood bends down. The slope of the curve moves one way, and is not 0 at the ends. -/
structure GCurved (rows : List Row) (φ u v : ℝ) : Prop where
  wide : u < v
  there : ∀ b ∈ Icc u v, ∃ k, 0 < k ∧ gRateSum rows b k = 0
  bends : ∀ b ∈ Icc u v, ∀ k, 0 < k → gRateSum rows b k = 0 → 0 < gBendSum rows b k
  oneWay : (∀ b ∈ Icc u v, ∀ k, 0 < k → gRateSum rows b k = 0 → gCurveBend rows φ b k < 0) ∨ (∀ b ∈ Icc u v, ∀ k, 0 < k → gRateSum rows b k = 0 → 0 < gCurveBend rows φ b k)
  left : ∀ k, 0 < k → gRateSum rows u k = 0 → gLineSum rows φ u k ≠ 0
  right : ∀ k, 0 < k → gRateSum rows v k = 0 → gLineSum rows φ v k ≠ 0

/-- The slope of the curve is above 0 at the left end and below 0 at the right. -/
def GOver (rows : List Row) (φ u v : ℝ) : Prop :=
  (∀ k, 0 < k → gRateSum rows u k = 0 → 0 < gLineSum rows φ u k) ∧ ∀ k, 0 < k → gRateSum rows v k = 0 → gLineSum rows φ v k < 0

/-! ## The slopes in `b` and `c = log k` -/

/-- The second derivative in `log k`. -/
noncomputable def _root_.Surpyval.Row.gRateTwice (b k : ℝ) (row : Row) : ℝ :=
  row.n * (-(k * ageSize row.l row.aliveAt b) + onEnd (fun q => etaOf (k * ageSize row.aliveAt q b) * (1 - k * ageSize row.aliveAt q b - etaOf (k * ageSize row.aliveAt q b))) row.goneBy -
    onEnd (fun r => etaOf (k * ageSize row.l r b) * (1 - k * ageSize row.l r b - etaOf (k * ageSize row.l r b))) row.r)

section RowSlopes

variable {row : Row} (h : row.Legal) {b k : ℝ} (hk : 0 < k)

include h hk in
lemma gTwice_eq : row.gRateTwice b k = row.gRate b k - row.gBendsInRate b k := by
  obtain ⟨-, -, hls, hstop, hlr, -⟩ := Row.parts h
  unfold Row.gRateTwice Row.gRate Row.gBendsInRate
  have part : ∀ (p : ℝ) (q : WithTop ℝ), (p : WithTop ℝ) < q → onEnd (fun q => etaOf (k * ageSize p q b) * (1 - k * ageSize p q b - etaOf (k * ageSize p q b))) q =
      onEnd (fun q => etaOf (k * ageSize p q b)) q - onEnd (fun q => 1 - chiOf (k * ageSize p q b)) q := fun p q hq => by
    induction q with
    | top => simp only [gEnd_top]; ring
    | coe q =>
      simp only [gEnd_coe]
      rw [← etaOf_chiOf (mul_pos hk (ageSize_pos (WithTop.coe_lt_coe.mp hq) b))]; ring
  rw [part _ _ hstop, part _ _ hlr]; ring

include h hk in
/-- In `log k` the slope of `inRate` is `gRateTwice`. -/
lemma g_rate_log {c : ℝ} (hc : exp c = k) : HasDerivAt (fun c => row.gRate b (exp c)) (row.gRateTwice b k) c := by
  have d := (Row.hasDeriv_gRateIn (b := b) h hk one_pos).2
  have e : HasDerivAt (fun x => x * (row.gRate b (x * k) / x)) (row.gRate b k - row.gBendsInRate b k) 1 := by
    refine ((hasDerivAt_id (1:ℝ)).mul d).congr_deriv ?_
    simp only [id, one_mul, div_one, one_pow]; ring
  have g : HasDerivAt (fun y => exp (y - c)) 1 c := by
    have := ((hasDerivAt_id c).sub_const c).exp
    simpa using this
  have e' : HasDerivAt (fun x => x * (row.gRate b (x * k) / x)) (row.gRate b k - row.gBendsInRate b k) (exp (c - c)) := by rw [sub_self, exp_zero]; exact e
  have f := e'.comp c g
  rw [mul_one, ← gTwice_eq h hk] at f
  refine f.congr_of_eventuallyEq (Eventually.of_forall fun y => ?_)
  have p := (exp_pos (y - c)).ne'
  show row.gRate b (exp y) = exp (y - c) * (row.gRate b (exp (y - c) * k) / exp (y - c))
  rw [show exp (y - c) * k = exp y by rw [← hc, ← exp_add]; congr 1; ring]
  field_simp

/-- What another line adds. -/
lemma g_turn_line (φ δ : ℝ) : row.gAlong (φ + δ) b k = row.gAlong φ b k + δ * row.gRate b k := by
  unfold Row.gAlong Row.gRate
  have e : ∀ (p : ℝ) (q : WithTop ℝ), onEnd (fun q => etaOf (k * ageSize p q b) * (φ + δ + ageTilt p q b)) q =
      onEnd (fun q => etaOf (k * ageSize p q b) * (φ + ageTilt p q b)) q + δ * onEnd (fun q => etaOf (k * ageSize p q b)) q := fun p q => by
    rw [← onEnd_plus]; exact onEnd_combine fun x _ => by ring
  rw [e, e]; ring

lemma g_turn_moves (φ δ : ℝ) : row.gRateMoves (φ + δ) b k = row.gRateMoves φ b k + δ * row.gRateTwice b k := by
  unfold Row.gRateMoves Row.gRateTwice
  have e : ∀ (p : ℝ) (q : WithTop ℝ), onEnd (fun q => etaOf (k * ageSize p q b) * (1 - k * ageSize p q b - etaOf (k * ageSize p q b)) * (φ + δ + ageTilt p q b)) q =
      onEnd (fun q => etaOf (k * ageSize p q b) * (1 - k * ageSize p q b - etaOf (k * ageSize p q b)) * (φ + ageTilt p q b)) q +
        δ * onEnd (fun q => etaOf (k * ageSize p q b) * (1 - k * ageSize p q b - etaOf (k * ageSize p q b))) q := fun p q => by
    rw [← onEnd_plus]; exact onEnd_combine fun x _ => by ring
  rw [e, e]; ring

lemma g_turn_bends (φ δ : ℝ) : row.gBends (φ + δ) b k = row.gBends φ b k + 2 * δ * row.gRateMoves φ b k + δ ^ 2 * row.gRateTwice b k := by
  unfold Row.gBends Row.gRateMoves Row.gRateTwice
  have e : ∀ (p : ℝ) (q : WithTop ℝ), onEnd (fun q => bendPart (k * ageSize p q b) (φ + δ + ageTilt p q b) (ageSpread p q b)) q =
      onEnd (fun q => bendPart (k * ageSize p q b) (φ + ageTilt p q b) (ageSpread p q b)) q +
        2 * δ * onEnd (fun q => etaOf (k * ageSize p q b) * (1 - k * ageSize p q b - etaOf (k * ageSize p q b)) * (φ + ageTilt p q b)) q +
        δ ^ 2 * onEnd (fun q => etaOf (k * ageSize p q b) * (1 - k * ageSize p q b - etaOf (k * ageSize p q b))) q := fun p q => by
    rw [← onEnd_plus, ← onEnd_plus]; exact onEnd_combine fun x _ => by unfold bendPart; ring
  rw [e, e]; ring

end RowSlopes

section Joint

variable {b c : ℝ}

/-- Continuity in the two numbers at once, part by part. -/
lemma near_age {p q : ℝ} (hpq : p ≤ q) : ContinuousAt (fun x : ℝ × ℝ => exp x.2 * ageSize p q x.1) (b, c) := by
  have h1 : ContinuousAt (fun b => ageSize p q b) b := by
    rcases hpq.eq_or_lt with rfl | lt
    · have : (fun b => ageSize p p b) = fun _ => 0 := by funext b; simp [ageSize_self]
      rw [this]; exact continuousAt_const
    · exact (hasDeriv_ageSize lt b).continuousAt
  exact (continuous_exp.comp continuous_snd).continuousAt.mul (ContinuousAt.comp (f := Prod.fst) (x := (b, c)) h1 continuousAt_fst)

lemma g_near_eta {p q : ℝ} (hpq : p < q) : ContinuousAt (fun x : ℝ × ℝ => etaOf (exp x.2 * ageSize p q x.1)) (b, c) :=
  ContinuousAt.comp (f := fun x : ℝ × ℝ => exp x.2 * ageSize p q x.1) (x := (b, c)) (hasDeriv_etaOf (mul_pos (exp_pos c) (ageSize_pos hpq _))).continuousAt (near_age hpq.le)

lemma near_tilt {p q : ℝ} (hpq : p < q) : ContinuousAt (fun x : ℝ × ℝ => ageTilt p q x.1) (b, c) :=
  ContinuousAt.comp (f := Prod.fst) (x := (b, c)) (hasDeriv_ageTilt hpq b).continuousAt continuousAt_fst

lemma g_near_line {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (φ : ℝ) : ContinuousAt (fun x : ℝ × ℝ => gLineSum rows φ x.1 (exp x.2)) (b, c) := by
  refine near_sum fun row hr => ?_
  obtain ⟨-, -, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  unfold Row.gAlong
  have zs : ContinuousAt (fun x : ℝ × ℝ => exp x.2 * ageSize row.l row.aliveAt x.1 * (φ + ageTilt row.l row.aliveAt x.1)) (b, c) := by
    rcases hls.eq_or_lt with e | lt
    · have : (fun x : ℝ × ℝ => exp x.2 * ageSize row.l row.aliveAt x.1 * (φ + ageTilt row.l row.aliveAt x.1)) = fun _ => 0 := by funext x; rw [e]; simp [ageSize_self]
      rw [this]; exact continuousAt_const
    · exact (near_age hls).mul (continuousAt_const.add (near_tilt lt))
  refine continuousAt_const.mul (((continuousAt_const.sub zs).add (near_onEnd fun q hq => ?_)).sub (near_onEnd fun r hr => ?_))
  · have := WithTop.coe_lt_coe.mp (hq ▸ hstop)
    exact (g_near_eta this).mul (continuousAt_const.add (near_tilt this))
  · have := WithTop.coe_lt_coe.mp (hr ▸ hlr)
    exact (g_near_eta this).mul (continuousAt_const.add (near_tilt this))

lemma g_near_twice {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ContinuousAt (fun x : ℝ × ℝ => sumRows rows fun row => row.gRateTwice x.1 (exp x.2)) (b, c) := by
  refine near_sum fun row hr => ?_
  obtain ⟨-, -, hls, hstop, hlr, -⟩ := Row.parts (h row hr)
  unfold Row.gRateTwice
  have part : ∀ p q : ℝ, p < q → ContinuousAt (fun x : ℝ × ℝ => etaOf (exp x.2 * ageSize p q x.1) * (1 - exp x.2 * ageSize p q x.1 - etaOf (exp x.2 * ageSize p q x.1))) (b, c) := fun p q hpq =>
    (g_near_eta hpq).mul ((continuousAt_const.sub (near_age hpq.le)).sub (g_near_eta hpq))
  exact continuousAt_const.mul (((near_age hls).neg.add (near_onEnd fun q hq => part _ _ (WithTop.coe_lt_coe.mp (hq ▸ hstop)))).sub
    (near_onEnd fun r hr => part _ _ (WithTop.coe_lt_coe.mp (hr ▸ hlr))))

end Joint

section Curve

variable (h : ∀ row ∈ rows, row.Legal) (hD : Apart rows)
include h

/-- Where a path `c b` of the log rate has the slope `c'`. -/
lemma g_path_slopes {c : ℝ → ℝ} {c' b : ℝ} (hc : HasDerivAt c c' b) :
    HasDerivAt (fun b => sumRows rows fun row => row.gValue b (exp (c b))) (gLineSum rows c' b (exp (c b))) b ∧
    HasDerivAt (fun b => gLineSum rows c' b (exp (c b))) (sumRows rows fun row => row.gBends c' b (exp (c b))) b ∧
    HasDerivAt (fun b => gRateSum rows b (exp (c b))) (sumRows rows fun row => row.gRateMoves c' b (exp (c b))) b :=
  ⟨hasDeriv_sumRows (F := fun row b => row.gValue b (exp (c b))) (F' := fun row b => row.gAlong c' b (exp (c b))) fun row hr => Row.hasDeriv_gValue (h row hr) hc.exp (exp_pos _),
    hasDeriv_sumRows (F := fun row b => row.gAlong c' b (exp (c b))) (F' := fun row b => row.gBends c' b (exp (c b))) fun row hr => Row.hasDeriv_gAlong (h row hr) hc.exp (exp_pos _),
    hasDeriv_sumRows (F := fun row b => row.gRate b (exp (c b))) (F' := fun row b => row.gRateMoves c' b (exp (c b))) fun row hr => Row.hasDeriv_gRate (h row hr) hc.exp (exp_pos _)⟩

omit h in
lemma g_turn_sum (φ δ b k : ℝ) : gLineSum rows (φ + δ) b k = gLineSum rows φ b k + δ * gRateSum rows b k := by
  unfold gLineSum gRateSum
  rw [← sumRows_scaled, ← sumRows_add]; exact sumRows_congr fun row _ => g_turn_line φ δ

omit h in
/-- On the curve the slope does not depend on the line. -/
lemma g_line_same {b k : ℝ} (h0 : gRateSum rows b k = 0) (φ ψ : ℝ) : gLineSum rows φ b k = gLineSum rows ψ b k := by
  have := g_turn_sum (rows := rows) ψ (φ - ψ) b k
  rw [h0, mul_zero, add_zero, add_sub_cancel] at this; exact this

/-- `(b, k)` is a *peak* of the Gompertz: near it every other shape and rate is lower. -/
def GPeak (rows : List Row) (b k : ℝ) : Prop := IsPeakOf (fun z : ℝ × ℝ => gompLogLik rows z.1 z.2) {z | 0 < z.2} (b, k)

/-- A point is a peak only on the curve, with the slope of the curve 0. -/
lemma g_peak_on_curve {b k : ℝ} (hp : GPeak rows b k) (φ : ℝ) : 0 < k ∧ gRateSum rows b k = 0 ∧ gLineSum rows φ b k = 0 := by
  obtain ⟨hk, hp⟩ := hp
  have hk : 0 < k := hk
  have near : ∀ᶠ y : ℝ × ℝ in 𝓝 (b, k), 0 < y.2 := continuousAt_snd.eventually (lt_mem_nhds hk)
  have low : ∀ᶠ y : ℝ × ℝ in 𝓝 (b, k), gTwo rows y ≤ gTwo rows (b, k) := by
    filter_upwards [hp, near] with y hy h0
    rcases eq_or_ne y (b, k) with e | e
    · rw [e]
    · have := hy h0 e
      simp only [gTwo_eq h _ h0, gTwo_eq h _ hk] at this
      exact this.le
  have zero : fderiv ℝ (gTwo rows) (b, k) = 0 := IsLocalMax.fderiv_eq_zero low
  have r0 : inRate (gTwo rows) (b, k) = 0 := by unfold inRate; rw [zero]; rfl
  have s0 : inShape (gTwo rows) (b, k) = 0 := by unfold inShape; rw [zero]; rfl
  refine ⟨hk, by rw [gRateSum, ← gRate_rows h b hk, r0, zero_mul], ?_⟩
  rw [← exp_log hk] at r0 s0 ⊢
  exact (slope_along h r0).symm.trans s0

include hD

/-- At a held shape the one best rate, and the signs of the slope on both sides. -/
lemma g_best_rate {b c₀ : ℝ} (h0 : gRateSum rows b (exp c₀) = 0) :
    (∀ c, c ≠ c₀ → (sumRows rows fun row => row.gValue b (exp c)) < sumRows rows fun row => row.gValue b (exp c₀)) ∧
    (∀ c, c < c₀ → 0 < gRateSum rows b (exp c)) ∧ ∀ c, c₀ < c → gRateSum rows b (exp c) < 0 := by
  have is : ∀ c, gRateSum rows b (exp c) = inRate (gTwo rows) (b, exp c) * exp c := fun c => (gRate_rows h b (exp_pos c)).symm
  have z : inRate (gTwo rows) (b, exp c₀) = 0 := by rw [is] at h0; exact (mul_eq_zero.mp h0).resolve_right (exp_pos _).ne'
  have anti : StrictAntiOn (fun k => inRate (gTwo rows) (b, k)) (Ioi 0) := by
    refine strictAntiOn_of_deriv_neg (convex_Ioi 0) (fun k hk => (gTwo_deriv h (mem_gDomain hk)).2.continuousAt.continuousWithinAt) fun k hk => ?_
    rw [interior_Ioi] at hk
    rw [(gTwo_deriv h (mem_gDomain hk)).2.deriv]
    exact gomp_bends_down h hD (le_of_lt hk) (mem_gDomain hk)
  have top : ∀ x, 0 < x → gompLogLik rows b x ≤ gompLogLik rows b (exp c₀) := fun x hx => by
    rw [gompLogLik_eq h b (exp_pos c₀), ← gHighest_at h hD (exp_pos c₀) h0]
    exact gLik_le_highest h hD hx
  refine ⟨fun c hc => ?_, fun c hc => ?_, fun c hc => ?_⟩
  · rw [← gompLogLik_eq h b (exp_pos c₀), ← gompLogLik_eq h b (exp_pos c)]
    refine lt_of_le_of_ne (top _ (exp_pos c)) fun e => hc (exp_injective ?_)
    exact (gomp_strict h hD b).2 _ _ (exp_pos c) (exp_pos c₀) (fun x hx => (top x hx).trans e.ge) top
  · rw [is]; have := anti (mem_Ioi.mpr (exp_pos c)) (mem_Ioi.mpr (exp_pos c₀)) (exp_lt_exp.mpr hc)
    simp only [z] at this; exact mul_pos this (exp_pos _)
  · rw [is]; have := anti (mem_Ioi.mpr (exp_pos c₀)) (mem_Ioi.mpr (exp_pos c)) (exp_lt_exp.mpr hc)
    simp only [z] at this; exact mul_neg_of_neg_of_pos this (exp_pos _)

/-- The curve is continuous. -/
lemma g_curve_continuous {I : Set ℝ} {K : ℝ → ℝ} (hK : ∀ b ∈ I, gRateSum rows b (exp (K b)) = 0) : ContinuousOn K I := by
  intro a ha
  rw [ContinuousWithinAt, Metric.tendsto_nhds]
  intro ε hε
  have cont : ∀ c, ContinuousAt (fun b => gRateSum rows b (exp c)) a := fun c => (g_path_slopes h (hasDerivAt_const a c)).2.2.continuousAt
  have s := g_best_rate h hD (hK a ha)
  have e1 := (cont (K a - ε)).eventually (lt_mem_nhds (s.2.1 (K a - ε) (by linarith)))
  have e2 := (cont (K a + ε)).eventually (gt_mem_nhds (s.2.2 (K a + ε) (by linarith)))
  filter_upwards [nhdsWithin_le_nhds e1, nhdsWithin_le_nhds e2, self_mem_nhdsWithin] with b h1 h2 hb
  have t := g_best_rate h hD (hK b hb)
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
lemma g_curve_slopes {φ u v : ℝ} {K : ℝ → ℝ} (hK : ∀ b ∈ Icc u v, gRateSum rows b (exp (K b)) = 0) {b : ℝ} (hb : b ∈ Ioo u v) (hB : 0 < gBendSum rows b (exp (K b))) :
    HasDerivAt (fun b => sumRows rows fun row => row.gValue b (exp (K b))) (gLineSum rows φ b (exp (K b))) b ∧
    HasDerivAt (fun b => gLineSum rows φ b (exp (K b))) (gCurveBend rows φ b (exp (K b))) b := by
  have near : ∀ᶠ x in 𝓝 b, x ∈ Icc u v := Icc_mem_nhds hb.1 hb.2
  have flat := hK b ⟨hb.1.le, hb.2.le⟩
  have twice : (sumRows rows fun row => row.gRateTwice b (exp (K b))) = -gBendSum rows b (exp (K b)) := by
    have e : (sumRows rows fun row => row.gRateTwice b (exp (K b))) = gRateSum rows b (exp (K b)) - gBendSum rows b (exp (K b)) := by
      unfold gRateSum gBendSum; rw [← sumRows_sub]; exact sumRows_congr fun row hr => gTwice_eq (h row hr) (exp_pos _)
    rw [e, flat, zero_sub]
  -- the curve has a slope
  obtain ⟨c', hc⟩ : ∃ c', HasDerivAt K c' b := ⟨_, root_slope (F := fun b c => gRateSum rows b (exp c)) (F2 := fun b c => sumRows rows fun row => row.gRateTwice b (exp c))
    (near.mono hK) ((g_curve_continuous h hD (I := Icc u v) hK).continuousAt near)
    (g_path_slopes h (hasDerivAt_const b (K b))).2.2 (g_near_twice h) (by simp only [twice]; linarith)
    (Eventually.of_forall fun x y => hasDeriv_sumRows (F := fun row c => row.gRate x (exp c)) (F' := fun row c => row.gRateTwice x (exp c)) fun row hr =>
      g_rate_log (h row hr) (exp_pos y) rfl)⟩
  obtain ⟨d1, d2, d3⟩ := g_path_slopes h hc
  refine ⟨by rwa [g_line_same flat φ c'], ?_⟩
  -- the slope in `log k` stays 0
  have zero : (sumRows rows fun row => row.gRateMoves c' b (exp (K b))) = 0 :=
    d3.unique ((hasDerivAt_const b (0:ℝ)).congr_of_eventuallyEq (near.mono hK))
  have t1 : (sumRows rows fun row => row.gRateMoves c' b (exp (K b))) = (sumRows rows fun row => row.gRateMoves φ b (exp (K b))) + (c' - φ) * sumRows rows fun row => row.gRateTwice b (exp (K b)) := by
    rw [← sumRows_scaled, ← sumRows_add]
    exact sumRows_congr fun row _ => by rw [← g_turn_moves, add_sub_cancel]
  have t2 : (sumRows rows fun row => row.gBends c' b (exp (K b))) = (sumRows rows fun row => row.gBends φ b (exp (K b))) + 2 * (c' - φ) * (sumRows rows fun row => row.gRateMoves φ b (exp (K b))) +
      (c' - φ) ^ 2 * sumRows rows fun row => row.gRateTwice b (exp (K b)) := by
    rw [← sumRows_scaled, ← sumRows_scaled, ← sumRows_add, ← sumRows_add]
    exact sumRows_congr fun row _ => by rw [← g_turn_bends, add_sub_cancel]
  have e : gCurveBend rows φ b (exp (K b)) = sumRows rows fun row => row.gBends c' b (exp (K b)) := by
    unfold gCurveBend
    rw [zero, twice] at t1
    rw [t2, twice]
    have m : (sumRows rows fun row => row.gRateMoves φ b (exp (K b))) = (c' - φ) * gBendSum rows b (exp (K b)) := by linarith
    rw [m]; have := hB.ne'; field_simp; ring
  rw [e]
  exact d2.congr_of_eventuallyEq (near.mono fun x hx => g_line_same (hK x hx) φ c')

/-- **One strip.** If the slope of the curve goes from above 0 to below 0 there is just one peak on it, and otherwise none. No peak is at an end. -/
theorem g_peaks_on_strip {φ u v : ℝ} (hC : GCurved rows φ u v) :
    (GOver rows φ u v → ∃ beta κ, GPeak rows beta κ ∧ beta ∈ Ioo u v ∧ ∀ b k, GPeak rows b k → b ∈ Icc u v → b = beta ∧ k = κ) ∧
    (¬GOver rows φ u v → ∀ beta κ, GPeak rows beta κ → beta ∉ Icc u v) := by
  have ex : ∀ b, ∃ c, b ∈ Icc u v → gRateSum rows b (exp c) = 0 := fun b => by
    by_cases hb : b ∈ Icc u v
    · obtain ⟨k, hk, e⟩ := hC.there b hb
      exact ⟨log k, fun _ => by rw [exp_log hk]; exact e⟩
    · exact ⟨0, fun h => absurd h hb⟩
  choose K hK using ex
  have mu : u ∈ Icc u v := ⟨le_rfl, hC.wide.le⟩
  have mv : v ∈ Icc u v := ⟨hC.wide.le, le_rfl⟩
  -- the best rate is the only one
  have only : ∀ b ∈ Icc u v, ∀ k, 0 < k → gRateSum rows b k = 0 → k = exp (K b) := fun b hb k hk e => by
    by_contra hne
    have hc : log k ≠ K b := fun e => hne (by rw [← e, exp_log hk])
    have t := g_best_rate h hD (hK b hb)
    rcases lt_or_gt_of_ne hc with lt | lt
    · have := t.2.1 _ lt; rw [exp_log hk, e] at this; exact lt_irrefl _ this
    · have := t.2.2 _ lt; rw [exp_log hk, e] at this; exact lt_irrefl _ this
  have der := fun b (hb : b ∈ Ioo u v) => g_curve_slopes h hD (φ := φ) hK hb (hC.bends b ⟨hb.1.le, hb.2.le⟩ _ (exp_pos _) (hK b ⟨hb.1.le, hb.2.le⟩))
  have contK := g_curve_continuous h hD hK
  have cont : ContinuousOn (fun b => gLineSum rows φ b (exp (K b))) (Icc u v) := fun b hb =>
    ContinuousAt.comp_continuousWithinAt (f := fun b => (b, K b)) (g := fun x : ℝ × ℝ => gLineSum rows φ x.1 (exp x.2)) (g_near_line h φ) (continuousWithinAt_id.prodMk (contK b hb))
  -- where the peaks are
  have at0 : ∀ beta κ, GPeak rows beta κ → beta ∈ Icc u v → κ = exp (K beta) ∧ gLineSum rows φ beta (exp (K beta)) = 0 ∧ beta ∈ Ioo u v := fun beta κ hp hb => by
    obtain ⟨p1, p2, p3⟩ := g_peak_on_curve h hp φ
    have e := only beta hb _ p1 p2
    refine ⟨e, e ▸ p3, lt_of_le_of_ne hb.1 fun hc => ?_, lt_of_le_of_ne hb.2 fun hc => ?_⟩
    · subst hc; exact hC.left _ p1 p2 p3
    · subst hc; exact hC.right _ p1 p2 p3
  rcases hC.oneWay with down | up
  · -- the slope of the curve falls
    have anti : StrictAntiOn (fun b => gLineSum rows φ b (exp (K b))) (Icc u v) := by
      refine strictAntiOn_of_deriv_neg (convex_Icc u v) cont fun b hb => ?_
      rw [interior_Icc] at hb
      rw [(der b hb).2.deriv]
      exact down b ⟨hb.1.le, hb.2.le⟩ _ (exp_pos _) (hK b ⟨hb.1.le, hb.2.le⟩)
    constructor
    · rintro ⟨gu, gv⟩
      have gu := gu _ (exp_pos _) (hK u mu)
      have gv := gv _ (exp_pos _) (hK v mv)
      obtain ⟨b₀, hb₀, e0⟩ := intermediate_value_Icc' hC.wide.le cont ⟨gv.le, gu.le⟩
      have e0 : gLineSum rows φ b₀ (exp (K b₀)) = 0 := e0
      have hi : b₀ ∈ Ioo u v := ⟨lt_of_le_of_ne hb₀.1 fun e => by rw [← e] at e0; linarith, lt_of_le_of_ne hb₀.2 fun e => by rw [e] at e0; linarith⟩
      -- the curve is highest there
      have high : ∀ b ∈ Ioo u v, b ≠ b₀ → (sumRows rows fun row => row.gValue b (exp (K b))) < sumRows rows fun row => row.gValue b₀ (exp (K b₀)) := fun b hb hne => by
        rcases lt_or_gt_of_ne hne with lt | lt
        · have m : StrictMonoOn (fun b => sumRows rows fun row => row.gValue b (exp (K b))) (Icc b b₀) := by
            refine strictMonoOn_of_deriv_pos (convex_Icc _ _) (fun x hx => (der x ⟨hb.1.trans_le hx.1, hx.2.trans_lt hi.2⟩).1.continuousAt.continuousWithinAt) fun x hx => ?_
            rw [interior_Icc] at hx
            rw [(der x ⟨hb.1.trans hx.1, hx.2.trans hi.2⟩).1.deriv]
            have := anti ⟨(hb.1.trans hx.1).le, (hx.2.trans hi.2).le⟩ hb₀ hx.2
            simp only [e0] at this; exact this
          exact m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
        · have m : StrictAntiOn (fun b => sumRows rows fun row => row.gValue b (exp (K b))) (Icc b₀ b) := by
            refine strictAntiOn_of_deriv_neg (convex_Icc _ _) (fun x hx => (der x ⟨hi.1.trans_le hx.1, hx.2.trans_lt hb.2⟩).1.continuousAt.continuousWithinAt) fun x hx => ?_
            rw [interior_Icc] at hx
            rw [(der x ⟨hi.1.trans hx.1, hx.2.trans hb.2⟩).1.deriv]
            have := anti hb₀ ⟨(hi.1.trans hx.1).le, (hx.2.trans hb.2).le⟩ hx.1
            simp only [e0] at this; exact this
          exact m ⟨le_rfl, lt.le⟩ ⟨lt.le, le_rfl⟩ lt
      refine ⟨b₀, exp (K b₀), ⟨exp_pos _, ?_⟩, hi, fun b k hp hb => ?_⟩
      · filter_upwards [(continuous_fst.tendsto (b₀, exp (K b₀))).eventually (Ioo_mem_nhds hi.1 hi.2)] with q q2 q1 hne
        have q1 : 0 < q.2 := q1
        change gompLogLik rows q.1 q.2 < gompLogLik rows b₀ (exp (K b₀))
        rw [gompLogLik_eq h _ q1, gompLogLik_eq h _ (exp_pos _)]
        have t := g_best_rate h hD (hK q.1 ⟨q2.1.le, q2.2.le⟩)
        by_cases c : log q.2 = K q.1
        · have e1 : q.2 = exp (K q.1) := by rw [← c, exp_log q1]
          rw [e1]
          refine high q.1 q2 fun e => hne (Prod.ext e ?_)
          rw [e1, e]
        · have := t.1 _ c
          rw [exp_log q1] at this
          refine this.trans_le ?_
          by_cases e : q.1 = b₀
          · rw [e]
          · exact (high q.1 q2 e).le
      · obtain ⟨e1, e2, -⟩ := at0 b k hp hb
        have e : b = b₀ := by
          by_contra hne
          rcases lt_or_gt_of_ne hne with lt | lt
          · have := anti hb hb₀ lt; simp only [e0, e2] at this; exact lt_irrefl _ this
          · have := anti hb₀ hb lt; simp only [e0, e2] at this; exact lt_irrefl _ this
        exact ⟨e, by rw [e1, e]⟩
    · intro hno beta κ hp hb
      obtain ⟨-, e2, hi⟩ := at0 beta κ hp hb
      refine hno ⟨fun k hk e => ?_, fun k hk e => ?_⟩
      · rw [only u mu k hk e]
        have := anti mu hb hi.1; simp only [e2] at this; exact this
      · rw [only v mv k hk e]
        have := anti hb mv hi.2; simp only [e2] at this; exact this
  · -- the slope of the curve rises
    have mono : StrictMonoOn (fun b => gLineSum rows φ b (exp (K b))) (Icc u v) := by
      refine strictMonoOn_of_deriv_pos (convex_Icc u v) cont fun b hb => ?_
      rw [interior_Icc] at hb
      rw [(der b hb).2.deriv]
      exact up b ⟨hb.1.le, hb.2.le⟩ _ (exp_pos _) (hK b ⟨hb.1.le, hb.2.le⟩)
    have none : ∀ beta κ, GPeak rows beta κ → beta ∉ Icc u v := fun beta κ hp hb => by
      obtain ⟨e1, e2, hi⟩ := at0 beta κ hp hb
      -- near points of the curve are not below it
      have cK := contK.continuousAt (Icc_mem_nhds hi.1 hi.2)
      have way : Tendsto (fun b => (b, exp (K b))) (𝓝 beta) (𝓝 (beta, κ)) := by
        rw [e1]; exact (continuousAt_id.prodMk cK.rexp)
      obtain ⟨b, ⟨hb1, hb2⟩, hb3⟩ := (((way.eventually hp.2).and (Ioo_mem_nhds hi.1 hi.2)).filter_mono nhdsWithin_le_nhds |>.and (self_mem_nhdsWithin (s := Ioi beta))).exists
      have hb3 : beta < b := hb3
      have less : gompLogLik rows b (exp (K b)) < gompLogLik rows beta κ := hb1 (exp_pos _) fun e => hb3.ne' (congrArg Prod.fst e)
      rw [gompLogLik_eq h _ (exp_pos _), e1, gompLogLik_eq h _ (exp_pos _)] at less
      have m : StrictMonoOn (fun b => sumRows rows fun row => row.gValue b (exp (K b))) (Icc beta b) := by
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

end Curve

end Surpyval.SolvedGompertzStrips

#print axioms Surpyval.SolvedGompertzStrips.g_peaks_on_strip
