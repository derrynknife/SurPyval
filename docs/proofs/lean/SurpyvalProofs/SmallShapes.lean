import SurpyvalProofs.OneNumber
import SurpyvalProofs.GompertzStrip

/-!
# No peak at small shapes, for any rows

**Theorem 17** of `docs/proofs/counting_peaks.rst` for a Weibull (`no_flat_small`). `y = log x` is the log of an age, and the hazard is `k e ^ (b y)`. At a peak both slopes are 0: that in `log k`, and that in `b` with `log k` moving at any rate `c₁` (`Row.inRate` and `Row.alongLine` of `CeilingRows.lean`).
Here `c₁ = 1 / b`: the hazard `k / b` at the age 1 is held.

Each row gets a number, `Row.smallCost`, from the greatest shape `B` alone. If they add up to less than 0, there is no such point with a shape up to `B`.
-/

open Real Set Filter Topology

namespace Surpyval

/-- Both slopes are 0, at the shape `b` and with `k = b alpha ^ (-b)`. -/
def FlatAt (rows : List Row) (b k : ℝ) : Prop := (sumRows rows fun row => row.inRate b k) = 0 ∧ ∀ c₁, (sumRows rows fun row => row.alongLine c₁ b k) = 0

/-- Known to have failed, by some age or at one. -/
def Row.Gone (row : Row) : Prop := row.exact = 1 ∨ row.goneBy ≠ ⊤

open Classical in
/-- `N` of the page: the weight of the units known to have failed. -/
noncomputable def goneWeight (rows : List Row) : ℝ := sumRows rows fun row => if row.Gone then row.n else 0

open Classical in
/-- The page's bound of the hazard at the age 1: `N / ∑ n e ^ (- B p⁻)` over the units watched from the start that lived to some age `p`. -/
noncomputable def oneMost (rows : List Row) (B : ℝ) : ℝ :=
  goneWeight rows / sumRows rows fun row => if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(B * max (-log row.aliveAt) 0)) else 0

open Classical in
/-- The number of a row, the five kinds of the page. -/
noncomputable def Row.smallCost (B u : ℝ) (row : Row) : ℝ :=
  (if row.l = 0 then (if 0 < row.aliveAt then u * exp (B * max (log row.aliveAt) 0) * (B * |log row.aliveAt|) else 0)
    else u * (B * (log row.aliveAt - log row.l)) * exp (B * max (log row.aliveAt) 0) * (1 + B * |log row.aliveAt|)) +
  (if row.l = 0 then onEnd (fun r => B * |log r|) row.r else 0) +
  (if row.aliveAt = 0 then onEnd (fun q => B * |log q|) row.goneBy else 0) +
  (if row.Gone ∧ 0 < row.aliveAt then
    (if row.l ≠ 0 ∧ row.r ≠ ⊤ then onEnd (fun r => B * (log r - log row.l)) row.r
      else if row.exact = 1 then -(1 - B * |log row.aliveAt|)
      else onEnd (fun q => -((1 - u * (B * (log q - log row.aliveAt)) * exp (B * max (log q) 0) / 2) * (1 - B * max |log row.aliveAt| |log q|))) row.goneBy)
    else 0)

section Means

variable {b : ℝ} (hb : 0 < b)
include hb

/-- The mean log age of a stretch lies in it, and is at least its end less `1 / b`. -/
lemma ageMean_in {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) : ageMean p q b ≤ log q ∧ log q - 1 / b ≤ ageMean p q b ∧ (0 < p → log p ≤ ageMean p q b) := by
  have hq := hp.trans_lt hpq
  have g := power_gap hp hpq hb
  have pw : 0 ≤ p ^ b := rpow_nonneg hp b
  have form : ageMean p q b = log q - 1 / b + p ^ b * (log q - log p) / (q ^ b - p ^ b) := by
    unfold ageMean
    have := g.ne'
    field_simp; ring
  rcases hp.eq_or_lt with rfl | hp0
  · rw [form, zero_rpow hb.ne']
    refine ⟨?_, by simp, fun h => absurd h (lt_irrefl _)⟩
    simp only [zero_mul, zero_div, add_zero]
    linarith [one_div_pos.mpr hb]
  · have hl : 0 < log q - log p := sub_pos.mpr (log_lt_log hp0 hpq)
    have pp := rpow_pos_of_pos hp0 b
    have e : q ^ b = p ^ b * exp (b * (log q - log p)) := by
      rw [rpow_def_of_pos hq, rpow_def_of_pos hp0, ← exp_add]; congr 1; ring
    have h1 := add_one_le_exp (b * (log q - log p))
    have h2 := add_one_le_exp (-(b * (log q - log p)))
    have h3 : exp (b * (log q - log p)) * exp (-(b * (log q - log p))) = 1 := by rw [← exp_add]; simp
    have w : 0 < b * (log q - log p) := mul_pos hb hl
    refine ⟨?_, ?_, fun _ => ?_⟩
    · rw [form]
      have : p ^ b * (log q - log p) / (q ^ b - p ^ b) ≤ 1 / b := by
        rw [div_le_div_iff₀ g hb, e]; nlinarith
      linarith
    · rw [form]
      have := div_nonneg (mul_nonneg pp.le hl.le) g.le
      linarith
    · rw [form]
      have : 1 / b - (log q - log p) ≤ p ^ b * (log q - log p) / (q ^ b - p ^ b) := by
        rw [le_div_iff₀ g, e, show (1 / b - (log q - log p)) = (1 - b * (log q - log p)) / b by field_simp, div_mul_eq_mul_div, div_le_iff₀ hb]
        have ex := exp_pos (b * (log q - log p))
        have : (1 - b * (log q - log p)) * (exp (b * (log q - log p)) - 1) ≤ b * (log q - log p) := by nlinarith
        nlinarith
      linarith

end Means

/-- `η(z) ≥ 1 - z / 2`. -/
lemma eta_half {z : ℝ} (hz : 0 < z) : 1 - z / 2 ≤ etaOf z := by
  have h := restOf_eq hz
  have k : 1 ≤ cothPart z := by
    unfold cothPart
    have s := sinh_half_pos hz
    rw [le_div_iff₀ s, one_mul]
    have : sinh (z / 2) ≤ z / 2 * cosh (z / 2) := by
      have m : MonotoneOn (fun x : ℝ => x * cosh x - sinh x) (Ici 0) := by
        have d : ∀ x : ℝ, HasDerivAt (fun x : ℝ => x * cosh x - sinh x) (x * sinh x) x := fun x =>
          (((hasDerivAt_id x).mul (hasDerivAt_cosh x)).sub (hasDerivAt_sinh x)).congr_deriv (by simp only [id]; ring)
        refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => ?_
        rw [interior_Ici] at hx
        have hx : 0 < x := hx
        rw [(d x).deriv]; exact mul_nonneg hx.le (sinh_nonneg_iff.mpr hx.le)
      have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr (by linarith : 0 ≤ z / 2)) (by linarith)
      simp only [zero_mul, sinh_zero, sub_zero] at this; linarith
    exact this
  linarith

lemma etaLe {z : ℝ} (hz : 0 < z) : etaOf z ≤ 1 := (etaOf_lt_one hz).le

/-! ## A peak has both slopes 0 -/

lemma peak_flatAt {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {alpha beta : ℝ} (hp : IsPeak rows alpha beta) : FlatAt rows beta (beta * alpha ^ (-beta)) := by
  obtain ⟨ha, hb, hev⟩ := hp
  have r0 : 0 < alpha ^ (-beta) := rpow_pos_of_pos ha _
  have k0 : 0 < beta * alpha ^ (-beta) := mul_pos hb r0
  have e0 : beta * alpha ^ (-beta) / beta = alpha ^ (-beta) := by field_simp
  have val : ∀ b k, 0 < b → 0 < k → (sumRows rows fun row => row.valueAt b k) = logLik rows (scaleAt b (k / b)) b := fun b k hb hk => (logLik_sumRows h hb hk).symm
  have near : ∀ᶠ q : ℝ × ℝ in 𝓝 (beta, beta * alpha ^ (-beta)), 0 < q.1 ∧ 0 < q.2 ∧ (sumRows rows fun row => row.valueAt q.1 q.2) ≤ sumRows rows fun row => row.valueAt beta (beta * alpha ^ (-beta)) := by
    have c : ContinuousAt (fun q : ℝ × ℝ => (scaleAt q.1 (q.2 / q.1), q.1)) (beta, beta * alpha ^ (-beta)) := by
      refine ((continuousAt_snd.div continuousAt_fst hb.ne').rpow (continuousAt_const.div continuousAt_fst hb.ne') (Or.inl ?_)).prodMk continuousAt_fst
      show beta * alpha ^ (-beta) / beta ≠ 0
      rw [e0]; exact r0.ne'
    have t := c.tendsto
    simp only [e0, scaleAt_rate ha hb] at t
    filter_upwards [t.eventually hev, (continuous_fst.tendsto (beta, beta * alpha ^ (-beta))).eventually (Ioi_mem_nhds hb),
      (continuous_snd.tendsto (beta, beta * alpha ^ (-beta))).eventually (Ioi_mem_nhds k0)] with q hq q1 q2
    refine ⟨q1, q2, ?_⟩
    rw [val _ _ q1 q2, val _ _ hb k0, e0, scaleAt_rate ha hb]
    by_cases e : (scaleAt q.1 (q.2 / q.1), q.1) = (alpha, beta)
    · rw [Prod.mk.injEq] at e; rw [e.1, e.2]
    · exact (hq e).le
  constructor
  · have d := hasDeriv_sumRows (rows := rows) (F := fun row x => row.valueAt beta (x * (beta * alpha ^ (-beta)))) (F' := fun row x => row.inRate beta (x * (beta * alpha ^ (-beta))) / x)
      (b := 1) fun row hr => (Row.hasDeriv_rate (h row hr) hb k0 one_pos).1
    have m : IsLocalMax (fun x => sumRows rows fun row => row.valueAt beta (x * (beta * alpha ^ (-beta)))) 1 := by
      have c : Tendsto (fun x : ℝ => (beta, x * (beta * alpha ^ (-beta)))) (𝓝 1) (𝓝 (beta, beta * alpha ^ (-beta))) := by
        have := (by fun_prop : Continuous fun x : ℝ => (beta, x * (beta * alpha ^ (-beta)))).tendsto 1
        rwa [one_mul] at this
      filter_upwards [c.eventually near] with x hx
      simpa only [one_mul] using hx.2.2
    simpa only [one_mul, div_one] using m.hasDerivAt_eq_zero d
  · intro c₁
    have hk : HasDerivAt (fun b => beta * alpha ^ (-beta) * exp (c₁ * (b - beta))) (beta * alpha ^ (-beta) * exp (c₁ * (beta - beta)) * c₁) beta := by
      refine ((((hasDerivAt_id beta).sub_const beta).const_mul c₁).exp.const_mul (beta * alpha ^ (-beta))).congr_deriv ?_
      simp only [id]; ring
    have ek : beta * alpha ^ (-beta) * exp (c₁ * (beta - beta)) = beta * alpha ^ (-beta) := by simp
    have d := hasDeriv_sumRows (rows := rows) (F := fun row b => row.valueAt b (beta * alpha ^ (-beta) * exp (c₁ * (b - beta))))
      (F' := fun row b => row.alongLine c₁ b (beta * alpha ^ (-beta) * exp (c₁ * (b - beta)))) (b := beta) fun row hr =>
        Row.hasDeriv_valueAt (h row hr) hk (by rw [ek]; exact k0) hb
    have m : IsLocalMax (fun b => sumRows rows fun row => row.valueAt b (beta * alpha ^ (-beta) * exp (c₁ * (b - beta)))) beta := by
      have c : Tendsto (fun b : ℝ => (b, beta * alpha ^ (-beta) * exp (c₁ * (b - beta)))) (𝓝 beta) (𝓝 (beta, beta * alpha ^ (-beta))) := by
        have := (by fun_prop : Continuous fun b : ℝ => (b, beta * alpha ^ (-beta) * exp (c₁ * (b - beta)))).tendsto beta
        rwa [ek] at this
      filter_upwards [c.eventually near] with x hx
      simpa only [ek] using hx.2.2
    have := m.hasDerivAt_eq_zero d
    simpa only [ek] using this

lemma sumRows_sub (rows : List Row) (F G : Row → ℝ) : (sumRows rows fun row => F row - G row) = sumRows rows F - sumRows rows G := by
  induction rows with
  | nil => simp [sumRows]
  | cons r rs ih => simp only [sumRows, List.map_cons, List.sum_cons] at ih ⊢; rw [ih]; ring

/-! ## The bound of the hazard -/

/-- What a row adds to the slope in `log k`, besides the hazard it lived through: 0 for a unit still running in a window without an end, and from 0 to 1 for one that failed. -/
lemma row_gain {row : Row} (h : row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    0 ≤ row.exact + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b)) row.goneBy - onEnd (fun r => etaOf (k * hazSize row.l r b)) row.r ∧
    row.exact + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b)) row.goneBy - onEnd (fun r => etaOf (k * hazSize row.l r b)) row.r ≤ 1 ∧
    (¬row.Gone → row.exact = 0 ∧ row.goneBy = ⊤ ∧ row.r = ⊤) := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  unfold Row.Gone
  have win : 0 ≤ onEnd (fun r => etaOf (k * hazSize row.l r b)) row.r ∧ onEnd (fun r => etaOf (k * hazSize row.l r b)) row.r ≤ 1 := by
    generalize row.r = r at *
    induction r with
    | top => simp [onEnd]
    | coe r =>
      have z := mul_pos hk (hazSize_pos hl (WithTop.coe_lt_coe.mp hlr) hb)
      exact ⟨(etaOf_pos z).le, etaLe z⟩
  rcases hkind with ⟨h1, h2, -⟩ | ⟨h1, h2⟩
  · rw [h1, h2]
    rw [gEnd_top]
    exact ⟨by linarith [win.2], by linarith [win.1], fun hc => absurd (Or.inl rfl) hc⟩
  · rw [h1]
    generalize row.goneBy = q at *
    generalize row.r = r at *
    induction q with
    | top =>
      have er := top_le_iff.mp h2
      rw [er]
      exact ⟨by simp [onEnd], by simp [onEnd], fun _ => ⟨rfl, rfl, rfl⟩⟩
    | coe q =>
      have z := mul_pos hk (hazSize_pos (hl.trans hls) (WithTop.coe_lt_coe.mp hstop) hb)
      have up : onEnd (fun q => etaOf (k * hazSize row.aliveAt q b)) (q : WithTop ℝ) ≤ 1 := etaLe z
      refine ⟨?_, by linarith [win.1], fun hc => absurd (Or.inr (WithTop.coe_ne_top)) hc⟩
      induction r with
      | top => simp only [onEnd]; linarith [etaOf_pos z]
      | coe r =>
        have : etaOf (k * hazSize row.l r b) ≤ etaOf (k * hazSize row.aliveAt q b) := by
          refine etaOf_anti z (mul_le_mul_of_nonneg_left ?_ hk.le)
          unfold hazSize
          exact div_le_div_of_nonneg_right (sub_le_sub (rpow_le_rpow (hl.trans (hls.trans (WithTop.coe_lt_coe.mp hstop).le)) (WithTop.coe_le_coe.mp h2) hb.le) (rpow_le_rpow hl hls hb.le)) hb.le
        simp only [onEnd]; linarith

lemma lived_nonneg {row : Row} (h : row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) : 0 ≤ k * hazSize row.l row.aliveAt b := by
  obtain ⟨-, hl, hls, -⟩ := Row.parts h
  exact mul_nonneg hk.le (div_nonneg (sub_nonneg.mpr (rpow_le_rpow hl hls hb.le)) hb.le)

/-- `∑ n z₀ ≤ N`. -/
lemma lived_most {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) (h0 : (sumRows rows fun row => row.inRate b k) = 0) :
    (sumRows rows fun row => row.n * (k * hazSize row.l row.aliveAt b)) ≤ goneWeight rows := by
  classical
  have each : ∀ row ∈ rows, row.n * (k * hazSize row.l row.aliveAt b) ≤ (if row.Gone then row.n else 0) - row.inRate b k := fun row hr => by
    obtain ⟨g0, g1, g2⟩ := row_gain (h row hr) hb hk
    have hn : 0 < row.n := (h row hr).1
    unfold Row.inRate
    split_ifs with hg
    · nlinarith
    · obtain ⟨e1, e2, e3⟩ := g2 hg
      rw [e1, e2, e3]; simp only [onEnd]; linarith
  have s := sumRows_le each
  have e : (sumRows rows fun row => (if row.Gone then row.n else 0) - row.inRate b k) = goneWeight rows - sumRows rows fun row => row.inRate b k := by
    unfold goneWeight; exact sumRows_sub _ _ _
  rw [e, h0, sub_zero] at s; exact s

/-! ## Each row -/

lemma exp_gap {x y : ℝ} (h : y ≤ x) : exp x - exp y ≤ (x - y) * exp (max x 0) := by
  have h1 := add_one_le_exp (y - x)
  have e : exp y = exp x * exp (y - x) := by rw [← exp_add]; congr 1; ring
  have p := exp_pos x
  have m : exp x ≤ exp (max x 0) := exp_le_exp.mpr (le_max_left _ _)
  calc exp x - exp y ≤ (x - y) * exp x := by rw [e]; nlinarith
    _ ≤ _ := mul_le_mul_of_nonneg_left m (by linarith)

lemma small_scaled {b B : ℝ} (hb : 0 < b) (hbB : b ≤ B) (y : ℝ) : |b * y| ≤ B * |y| ∧ max (b * y) 0 ≤ B * max y 0 ∧ -(B * max (-y) 0) ≤ b * y := by
  refine ⟨by rw [abs_mul, abs_of_pos hb]; exact mul_le_mul_of_nonneg_right hbB (abs_nonneg _), max_le ?_ (mul_nonneg (hb.le.trans hbB) (le_max_right _ _)), ?_⟩
  · exact (mul_le_mul_of_nonneg_left (le_max_left y 0) hb.le).trans (mul_le_mul_of_nonneg_right hbB (le_max_right _ _))
  · have h1 : b * -y ≤ b * max (-y) 0 := mul_le_mul_of_nonneg_left (le_max_left _ _) hb.le
    have h2 : b * max (-y) 0 ≤ B * max (-y) 0 := mul_le_mul_of_nonneg_right hbB (le_max_right _ _)
    linarith

section OneRow

variable {b B u k : ℝ} (hb : 0 < b) (hbB : b ≤ B) (hk : 0 < k) (hu : k / b ≤ u)
include hb hbB hk hu

/-- The hazard over a stretch that starts after the start of time. -/
lemma haz_small {p q : ℝ} (hp : 0 < p) (hpq : p ≤ q) : k * hazSize p q b ≤ u * (B * (log q - log p)) * exp (B * max (log q) 0) := by
  have hq := hp.trans_le hpq
  have hl : 0 ≤ log q - log p := sub_nonneg.mpr (log_le_log hp hpq)
  have e : k * hazSize p q b = k / b * (exp (b * log q) - exp (b * log p)) := by
    unfold hazSize; rw [rpow_def_of_pos hq, rpow_def_of_pos hp, mul_comm (log q), mul_comm (log p)]; ring
  have g := exp_gap (mul_le_mul_of_nonneg_left (log_le_log hp hpq) hb.le)
  have r0 : 0 < k / b := div_pos hk hb
  have m := exp_le_exp.mpr (small_scaled hb hbB (log q)).2.1
  rw [e]
  have h1 : exp (b * log q) - exp (b * log p) ≤ B * (log q - log p) * exp (B * max (log q) 0) := by
    refine g.trans ?_
    rw [← mul_sub]
    exact mul_le_mul (mul_le_mul_of_nonneg_right hbB hl) m (exp_pos _).le (mul_nonneg (hb.le.trans hbB) hl)
  have h2 : 0 ≤ B * (log q - log p) * exp (B * max (log q) 0) := mul_nonneg (mul_nonneg (hb.le.trans hbB) hl) (exp_pos _).le
  calc _ ≤ k / b * (B * (log q - log p) * exp (B * max (log q) 0)) := mul_le_mul_of_nonneg_left h1 r0.le
    _ ≤ u * (B * (log q - log p) * exp (B * max (log q) 0)) := mul_le_mul_of_nonneg_right hu h2
    _ = _ := by ring

/-- All the ends that are there are within half of 0, on the scale of `B`. -/
def _root_.Surpyval.Row.Within (B : ℝ) (row : Row) : Prop :=
  (0 < row.l → B * |log row.l| ≤ 1 / 2) ∧ (0 < row.aliveAt → B * |log row.aliveAt| ≤ 1 / 2) ∧ (∀ q : ℝ, row.goneBy = q → B * |log q| ≤ 1 / 2) ∧ ∀ r : ℝ, row.r = r → B * |log r| ≤ 1 / 2

/-- **Each row adds at least minus its number.** -/
lemma row_small {row : Row} (h : row.Legal) (hw : row.Within B) : -(row.n * row.smallCost B u) ≤ b * row.alongLine (1 / b) b k := by
  classical
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  obtain ⟨wl, wp, wq, wr⟩ := hw
  have B0 : 0 < B := hb.trans_le hbB
  have r0 : 0 < k / b := div_pos hk hb
  have u0 : 0 < u := r0.trans_le hu
  -- the slope of the log of a hazard, times `b`
  have mean : ∀ {p q : ℝ}, 0 ≤ p → p < q → 1 + b * ageMean p q b ≤ 1 + b * log q ∧ (0 < p → 1 + b * log p ≤ 1 + b * ageMean p q b) := fun {p q} hp hpq => by
    obtain ⟨m1, -, m3⟩ := ageMean_in hb hp hpq
    exact ⟨by linarith [mul_le_mul_of_nonneg_left m1 hb.le], fun h => by linarith [mul_le_mul_of_nonneg_left (m3 h) hb.le]⟩
  have start : ∀ {q : ℝ}, 0 < q → 1 + b * ageMean 0 q b = b * log q := fun {q} hq => by rw [ageMean_start hq hb]; field_simp; ring
  have sc := fun y => small_scaled hb hbB y
  -- the hazard that the unit lived through
  have lived : -(if row.l = 0 then (if 0 < row.aliveAt then u * exp (B * max (log row.aliveAt) 0) * (B * |log row.aliveAt|) else 0)
      else u * (B * (log row.aliveAt - log row.l)) * exp (B * max (log row.aliveAt) 0) * (1 + B * |log row.aliveAt|)) ≤
      -(k * hazSize row.l row.aliveAt b * (1 + b * ageMean row.l row.aliveAt b)) := by
    split_ifs with c1 c2
    · rw [c1, start c2]
      have e : k * hazSize 0 row.aliveAt b = k / b * exp (b * log row.aliveAt) := by
        unfold hazSize; rw [zero_rpow hb.ne', rpow_def_of_pos c2, mul_comm (log _)]; ring
      rw [e]
      have m := exp_le_exp.mpr ((le_max_left _ _).trans (sc (log row.aliveAt)).2.1)
      have a := (le_abs_self (b * log row.aliveAt)).trans (sc (log row.aliveAt)).1
      have a0 : 0 ≤ B * |log row.aliveAt| := mul_nonneg B0.le (abs_nonneg _)
      have h1 : k / b * exp (b * log row.aliveAt) ≤ u * exp (B * max (log row.aliveAt) 0) := mul_le_mul hu m (exp_pos _).le u0.le
      refine neg_le_neg ((mul_le_mul_of_nonneg_left a (mul_nonneg r0.le (exp_pos _).le)).trans (mul_le_mul_of_nonneg_right h1 a0))
    · have ep : row.aliveAt = 0 := le_antisymm (not_lt.mp c2) (hl.trans hls)
      rw [c1, ep]; simp [hazSize]
    · have l0 : 0 < row.l := lt_of_le_of_ne hl (Ne.symm c1)
      have p0 := l0.trans_le hls
      rcases hls.eq_or_lt with e | lt
      · rw [← e]; simp [hazSize]
      · have h1 := haz_small hb hbB hk hu l0 hls
        have s1 := (mean hl lt).1
        have s2 := (mean hl lt).2 l0
        have a := (le_abs_self (b * log row.aliveAt)).trans (sc (log row.aliveAt)).1
        have a' := (neg_abs_le (b * log row.l)).trans' (neg_le_neg (sc (log row.l)).1)
        have z0 : 0 ≤ k * hazSize row.l row.aliveAt b := (mul_pos hk (hazSize_pos hl lt hb)).le
        refine neg_le_neg (mul_le_mul h1 (by linarith) (by linarith [wl l0]) ((z0).trans h1))
  -- what it is known by
  have rest : -((if row.l = 0 then onEnd (fun r => B * |log r|) row.r else 0) + (if row.aliveAt = 0 then onEnd (fun q => B * |log q|) row.goneBy else 0) +
      (if row.Gone ∧ 0 < row.aliveAt then
        (if row.l ≠ 0 ∧ row.r ≠ ⊤ then onEnd (fun r => B * (log r - log row.l)) row.r
          else if row.exact = 1 then -(1 - B * |log row.aliveAt|)
          else onEnd (fun q => -((1 - u * (B * (log q - log row.aliveAt)) * exp (B * max (log q) 0) / 2) * (1 - B * max |log row.aliveAt| |log q|))) row.goneBy)
        else 0)) ≤
      row.exact * (1 + b * log row.aliveAt) + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (1 + b * ageMean row.aliveAt q b)) row.goneBy -
        onEnd (fun r => etaOf (k * hazSize row.l r b) * (1 + b * ageMean row.l r b)) row.r := by
    -- the window of a unit watched from the start
    have win0 : row.l = 0 → onEnd (fun r => etaOf (k * hazSize row.l r b) * (1 + b * ageMean row.l r b)) row.r ≤ onEnd (fun r => B * |log r|) row.r := fun e0 => by
      rw [e0] at hlr ⊢
      generalize row.r = r at *
      induction r with
      | top => rw [gEnd_top, gEnd_top]
      | coe r =>
        have hr := WithTop.coe_lt_coe.mp hlr
        rw [gEnd_coe, gEnd_coe, start hr]
        have z := mul_pos hk (hazSize_pos le_rfl hr hb)
        have a := (sc (log r)).1
        calc etaOf (k * hazSize 0 r b) * (b * log r) ≤ etaOf (k * hazSize 0 r b) * (B * |log r|) := mul_le_mul_of_nonneg_left ((le_abs_self _).trans a) (etaOf_pos z).le
          _ ≤ 1 * (B * |log r|) := mul_le_mul_of_nonneg_right (etaLe z) (mul_nonneg B0.le (abs_nonneg _))
          _ = _ := one_mul _
    by_cases hg : row.Gone
    · rcases (hl.trans hls).eq_or_lt with p0 | p0
      · -- known only to have failed by some age
        have p0 := p0.symm
        have l0 : row.l = 0 := le_antisymm (hls.trans p0.le) hl
        have x0 : row.exact = 0 := by
          rcases hkind with ⟨-, -, h3⟩ | ⟨h1, -⟩
          · rw [l0, p0] at h3; exact absurd h3 (lt_irrefl _)
          · exact h1
        rw [ite_eq_left l0, ite_eq_left p0, ite_eq_right (fun hc => absurd hc.2 (by rw [p0]; exact lt_irrefl _)), x0, zero_mul, zero_add, add_zero]
        have w := win0 l0
        have g : -onEnd (fun q => B * |log q|) row.goneBy ≤ onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (1 + b * ageMean row.aliveAt q b)) row.goneBy := by
          rw [p0] at hstop ⊢
          generalize row.goneBy = q at *
          induction q with
          | top => rw [gEnd_top, gEnd_top, neg_zero]
          | coe q =>
            have hq := WithTop.coe_lt_coe.mp hstop
            rw [gEnd_coe, gEnd_coe, start hq]
            have z := mul_pos hk (hazSize_pos le_rfl hq hb)
            have a := (sc (log q)).1
            have a1 := neg_abs_le (b * log q)
            have t : -(1 * (B * |log q|)) ≤ -(etaOf (k * hazSize 0 q b) * (B * |log q|)) := neg_le_neg (mul_le_mul_of_nonneg_right (etaLe z) (mul_nonneg B0.le (abs_nonneg _)))
            have t2 : etaOf (k * hazSize 0 q b) * -(B * |log q|) ≤ etaOf (k * hazSize 0 q b) * (b * log q) := mul_le_mul_of_nonneg_left (by linarith) (etaOf_pos z).le
            linarith
        linarith
      · rw [ite_eq_right (ne_of_gt p0), ite_eq_left (show row.Gone ∧ 0 < row.aliveAt from ⟨hg, p0⟩), add_zero]
        have wp := wp p0
        by_cases c4 : row.l ≠ 0 ∧ row.r ≠ ⊤
        · -- a window with two ends
          have l0 : 0 < row.l := lt_of_le_of_ne hl (Ne.symm c4.1)
          rw [ite_eq_right c4.1, ite_eq_left c4, zero_add]
          have wl := wl l0
          have ll := log_le_log l0 hls
          have hpr : (row.aliveAt : WithTop ℝ) ≤ row.r ∧ (row.exact = 0 → row.goneBy ≤ row.r) := by
            obtain ⟨seen, l, r, n⟩ := row
            obtain ⟨-, -, h⟩ := h
            cases seen with
            | failedAt x => exact ⟨h.2, fun e => absurd e one_ne_zero⟩
            | running x => exact ⟨h.2.le, fun _ => le_rfl⟩
            | failedBy x => exact ⟨(WithTop.coe_le_coe.mpr h.1.le).trans h.2, fun _ => h.2⟩
            | failedBetween a b => exact ⟨(WithTop.coe_le_coe.mpr h.2.1.le).trans h.2.2, fun _ => h.2.2⟩
          generalize row.r = r at *
          induction r with
          | top => exact absurd rfl c4.2
          | coe r =>
            have hr := WithTop.coe_lt_coe.mp hlr
            rw [gEnd_coe, gEnd_coe]
            have z2 := mul_pos hk (hazSize_pos hl hr hb)
            have e2 := etaLe z2
            have e2' := etaOf_pos z2
            have m1 := (mean hl hr).1
            have m2 := (mean hl hr).2 l0
            have a := (neg_abs_le (b * log row.l)).trans' (neg_le_neg (sc (log row.l)).1)
            have s2 : 0 ≤ 1 + b * ageMean row.l r b := by linarith
            have lr : log row.l ≤ log r := log_le_log l0 hr.le
            have bl : b * (log r - log row.l) ≤ B * (log r - log row.l) := mul_le_mul_of_nonneg_right hbB (by linarith)
            rcases hkind with ⟨h1, h2, -⟩ | ⟨h1, -⟩
            · rw [h1, h2, gEnd_top]
              have : etaOf (k * hazSize row.l r b) * (1 + b * ageMean row.l r b) ≤ 1 * (1 + b * ageMean row.l r b) := mul_le_mul_of_nonneg_right e2 s2
              have bp := mul_le_mul_of_nonneg_left ll hb.le
              linarith
            · rw [h1]
              have hq := hpr.2 h1
              generalize row.goneBy = q at *
              induction q with
              | top => exact absurd hq (not_le.mpr (WithTop.coe_lt_top r))
              | coe q =>
                have pq := WithTop.coe_lt_coe.mp hstop
                have qr := WithTop.coe_le_coe.mp hq
                rw [gEnd_coe]
                have z1 := mul_pos hk (hazSize_pos p0.le pq hb)
                have ord : etaOf (k * hazSize row.l r b) ≤ etaOf (k * hazSize row.aliveAt q b) := by
                  refine etaOf_anti z1 (mul_le_mul_of_nonneg_left ?_ hk.le)
                  unfold hazSize
                  exact div_le_div_of_nonneg_right (sub_le_sub (rpow_le_rpow (p0.le.trans pq.le) qr hb.le) (rpow_le_rpow hl hls hb.le)) hb.le
                have m3 := (mean p0.le pq).2 p0
                have bp := mul_le_mul_of_nonneg_left ll hb.le
                have s1 : 0 ≤ 1 + b * ageMean row.aliveAt q b := by linarith
                have t1 := mul_le_mul_of_nonneg_right ord s1
                -- the difference of the means is at least minus the length of the window
                have t2 : etaOf (k * hazSize row.l r b) * ((1 + b * ageMean row.l r b) - (1 + b * ageMean row.aliveAt q b)) ≤ B * (log r - log row.l) := by
                  have d : (1 + b * ageMean row.l r b) - (1 + b * ageMean row.aliveAt q b) ≤ B * (log r - log row.l) := by linarith
                  have nn : 0 ≤ B * (log r - log row.l) := mul_nonneg B0.le (by linarith)
                  calc _ ≤ etaOf (k * hazSize row.l r b) * (B * (log r - log row.l)) := mul_le_mul_of_nonneg_left d e2'.le
                    _ ≤ 1 * (B * (log r - log row.l)) := mul_le_mul_of_nonneg_right e2 nn
                    _ = _ := one_mul _
                linarith
        · -- the fifth kind
          rw [ite_eq_right c4]
          have w : onEnd (fun r => etaOf (k * hazSize row.l r b) * (1 + b * ageMean row.l r b)) row.r ≤ (if row.l = 0 then onEnd (fun r => B * |log r|) row.r else 0) := by
            split_ifs with l0
            · exact win0 l0
            · have : row.r = ⊤ := by by_contra hc; exact c4 ⟨l0, hc⟩
              rw [this, gEnd_top]
          have g : -(if row.exact = 1 then -(1 - B * |log row.aliveAt|)
              else onEnd (fun q => -((1 - u * (B * (log q - log row.aliveAt)) * exp (B * max (log q) 0) / 2) * (1 - B * max |log row.aliveAt| |log q|))) row.goneBy) ≤
              row.exact * (1 + b * log row.aliveAt) + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (1 + b * ageMean row.aliveAt q b)) row.goneBy := by
            have a := (neg_abs_le (b * log row.aliveAt)).trans' (neg_le_neg (sc (log row.aliveAt)).1)
            rcases hkind with ⟨h1, h2, -⟩ | ⟨h1, -⟩
            · rw [h1, h2, ite_eq_left rfl, gEnd_top]; linarith
            · rw [h1, ite_eq_right zero_ne_one, zero_mul, zero_add]
              have hq := hg.resolve_left (by rw [h1]; exact zero_ne_one)
              generalize row.goneBy = q at *
              induction q with
              | top => exact absurd rfl hq
              | coe q =>
                have pq := WithTop.coe_lt_coe.mp hstop
                rw [gEnd_coe, gEnd_coe, neg_neg]
                have z1 := mul_pos hk (hazSize_pos p0.le pq hb)
                have z1' := haz_small hb hbB hk hu p0 pq.le
                have h3 := eta_half z1
                have m3 := (mean p0.le pq).2 p0
                have mx : B * |log row.aliveAt| ≤ B * max |log row.aliveAt| |log q| := mul_le_mul_of_nonneg_left (le_max_left _ _) B0.le
                have big : B * max |log row.aliveAt| |log q| ≤ 1 / 2 := by
                  rcases max_choice |log row.aliveAt| |log q| with e | e <;> rw [e]
                  · exact wp
                  · exact wq q rfl
                have s1 : 1 - B * max |log row.aliveAt| |log q| ≤ 1 + b * ageMean row.aliveAt q b := by linarith
                calc _ ≤ etaOf (k * hazSize row.aliveAt q b) * (1 - B * max |log row.aliveAt| |log q|) := mul_le_mul_of_nonneg_right (by linarith) (by linarith)
                  _ ≤ _ := mul_le_mul_of_nonneg_left s1 (etaOf_pos z1).le
          linarith
    · -- still running, in a window without an end
      obtain ⟨e1, e2, e3⟩ := (row_gain h hb hk).2.2 hg
      rw [ite_eq_right (fun hc : row.Gone ∧ 0 < row.aliveAt => hg hc.1), e1, e2, e3]
      simp only [gEnd_top]; split_ifs <;> simp
  have total := add_le_add lived rest
  have form : b * row.alongLine (1 / b) b k = row.n * (-(k * hazSize row.l row.aliveAt b * (1 + b * ageMean row.l row.aliveAt b)) +
      (row.exact * (1 + b * log row.aliveAt) + onEnd (fun q => etaOf (k * hazSize row.aliveAt q b) * (1 + b * ageMean row.aliveAt q b)) row.goneBy -
        onEnd (fun r => etaOf (k * hazSize row.l r b) * (1 + b * ageMean row.l r b)) row.r)) := by
    have pull : ∀ (F G : ℝ → ℝ) (q : WithTop ℝ), b * onEnd (fun q => F q * (1 / b + G q)) q = onEnd (fun q => F q * (1 + b * G q)) q := fun F G q => by
      induction q with
      | top => rw [gEnd_top, gEnd_top, mul_zero]
      | coe q => rw [gEnd_coe, gEnd_coe]; field_simp
    unfold Row.alongLine
    rw [← pull (fun q => etaOf (k * hazSize row.aliveAt q b)) (fun q => ageMean row.aliveAt q b), ← pull (fun r => etaOf (k * hazSize row.l r b)) (fun r => ageMean row.l r b)]
    field_simp; ring
  rw [form, ← mul_neg]
  refine mul_le_mul_of_nonneg_left (le_trans (le_of_eq ?_) total) hn.le
  unfold Row.smallCost; ring

end OneRow

/-! ## The theorem -/

/-- **Theorem 17.** Some unit was watched from the start and lived to some age, and the ends of the rows are within half of 0 on the scale of `B`. If the numbers `Row.smallCost`, with the weights of the rows, add up to less than 0, then at no shape up to `B` are both slopes 0 at any rate. -/
theorem no_flat_small {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {B : ℝ} (hw : ∀ row ∈ rows, row.Within B) (hR : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt)
    (hc : (sumRows rows fun row => row.n * row.smallCost B (oneMost rows B)) < 0) {b k : ℝ} (hb : 0 < b) (hbB : b ≤ B) (hk : 0 < k) : ¬FlatAt rows b k := by
  classical
  rintro ⟨h0, h1⟩
  -- the hazard at the age 1
  have den : 0 < sumRows rows fun row => if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(B * max (-log row.aliveAt) 0)) else 0 := by
    obtain ⟨row, hr, hrow⟩ := hR
    refine sumRows_pos (fun row hr => ?_) ⟨row, hr, by rw [ite_eq_left hrow]; exact mul_pos (h row hr).1 (exp_pos _)⟩
    split_ifs
    · exact (mul_pos (h row hr).1 (exp_pos _)).le
    · exact le_rfl
  have hu : k / b ≤ oneMost rows B := by
    unfold oneMost
    rw [le_div_iff₀ den]
    refine le_trans ?_ (lived_most h hb hk h0)
    have e : k / b * (sumRows rows fun row => if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(B * max (-log row.aliveAt) 0)) else 0) =
        sumRows rows fun row => k / b * (if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(B * max (-log row.aliveAt) 0)) else 0) := by
      unfold sumRows; rw [List.sum_map_mul_left]
    rw [e]
    refine sumRows_le fun row hr => ?_
    have hn : 0 < row.n := (h row hr).1
    split_ifs with c
    · have e : k * hazSize row.l row.aliveAt b = k / b * exp (b * log row.aliveAt) := by
        rw [c.1]; unfold hazSize; rw [zero_rpow hb.ne', rpow_def_of_pos c.2, mul_comm (log _)]; ring
      rw [e]
      have := exp_le_exp.mpr (small_scaled hb hbB (log row.aliveAt)).2.2
      have r0 := div_pos hk hb
      calc _ = row.n * (k / b * exp (-(B * max (-log row.aliveAt) 0))) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left this r0.le) hn.le
    · rw [mul_zero]; exact mul_nonneg hn.le (lived_nonneg (h row hr) hb hk)
  have s := sumRows_le fun row hr => row_small hb hbB hk hu (h row hr) (hw row hr)
  rw [sumRows_neg] at s
  have e : (sumRows rows fun row => b * row.alongLine (1 / b) b k) = b * sumRows rows fun row => row.alongLine (1 / b) b k := by
    unfold sumRows; rw [List.sum_map_mul_left]
  rw [e, h1, mul_zero] at s
  linarith

/-- So no peak has a shape up to `B`. -/
theorem no_peak_small {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {B : ℝ} (hw : ∀ row ∈ rows, row.Within B) (hR : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt)
    (hc : (sumRows rows fun row => row.n * row.smallCost B (oneMost rows B)) < 0) {alpha beta : ℝ} (hp : IsPeak rows alpha beta) : B < beta := by
  by_contra hcon
  exact no_flat_small h hw hR hc hp.2.1 (not_lt.mp hcon) (mul_pos hp.2.1 (rpow_pos_of_pos hp.1 _)) (peak_flatAt h hp)

/-- The fifth kind of row: known to have failed, but not at once, and not in a window with two ends. -/
def Row.Fifth (row : Row) : Prop := row.Gone ∧ 0 < row.aliveAt ∧ ¬(row.l ≠ 0 ∧ row.r ≠ ⊤)

lemma cont_if {P : Prop} [Decidable P] {f g : ℝ × ℝ → ℝ} (hf : Continuous f) (hg : Continuous g) : Continuous fun q => if P then f q else g q := by
  by_cases h : P
  · simpa only [ite_eq_left h] using hf
  · simpa only [ite_eq_right h] using hg

lemma cont_onEnd {F : ℝ × ℝ → ℝ → ℝ} (hF : ∀ x, Continuous fun q => F q x) (r : WithTop ℝ) : Continuous fun q => onEnd (F q) r := by
  induction r with
  | top => simp only [gEnd_top]; exact continuous_const
  | coe r => simp only [gEnd_coe]; exact hF r

lemma smallCost_continuous (row : Row) : Continuous fun q : ℝ × ℝ => row.smallCost q.1 q.2 := by
  classical
  unfold Row.smallCost
  refine Continuous.add (Continuous.add (Continuous.add
    (cont_if (cont_if (by fun_prop) continuous_const) (by fun_prop))
    (cont_if (cont_onEnd (F := fun q r => q.1 * |log r|) (fun x => by fun_prop) row.r) continuous_const))
    (cont_if (cont_onEnd (F := fun q r => q.1 * |log r|) (fun x => by fun_prop) row.goneBy) continuous_const))
    (cont_if (cont_if (cont_onEnd (F := fun q r => q.1 * (log r - log row.l)) (fun x => by fun_prop) row.r)
      (cont_if (by fun_prop) (cont_onEnd (F := fun q x => -((1 - q.2 * (q.1 * (log x - log row.aliveAt)) * exp (q.1 * max (log x) 0) / 2) * (1 - q.1 * max |log row.aliveAt| |log x|))) (fun x => by fun_prop) row.goneBy))) continuous_const)

/-- At 0 the numbers are -1 for the fifth kind and 0 for the others. -/
lemma smallCost_zero {row : Row} (u : ℝ) : (row.Fifth → row.smallCost 0 u = -1) ∧ (¬row.Fifth → row.smallCost 0 u = 0) := by
  classical
  have ends : ∀ (F : ℝ → ℝ) (q : WithTop ℝ), onEnd (fun q => (0:ℝ) * F q) q = 0 := fun F q => by
    induction q with
    | top => rfl
    | coe q => rw [gEnd_coe, zero_mul]
  have first : row.smallCost 0 u = if row.Gone ∧ 0 < row.aliveAt then (if row.l ≠ 0 ∧ row.r ≠ ⊤ then 0 else if row.exact = 1 then -1 else onEnd (fun _ => (-1:ℝ)) row.goneBy) else 0 := by
    unfold Row.smallCost
    rw [ends, ends, ends]
    simp only [zero_mul, mul_zero, sub_zero, zero_div, mul_one]
    split_ifs <;> simp
  rw [first]
  unfold Row.Fifth
  constructor
  · rintro ⟨h1, h2, h3⟩
    rw [ite_eq_left ⟨h1, h2⟩, ite_eq_right h3]
    split_ifs with h4
    · rfl
    · have := h1.resolve_left h4
      generalize row.goneBy = q at *
      induction q with
      | top => exact absurd rfl this
      | coe q => rfl
  · intro h
    split_ifs with h1 h2 h3
    · rfl
    · exact absurd ⟨h1.1, h1.2, h2⟩ h
    · exact absurd ⟨h1.1, h1.2, h2⟩ h
    · rfl

/-- **There is such a `B`** if some row is of the fifth kind. -/
theorem small_end_there {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hR : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt) (h5 : ∃ row ∈ rows, row.Fifth) :
    ∃ B, 0 < B ∧ (∀ row ∈ rows, row.Within B) ∧ (sumRows rows fun row => row.n * row.smallCost B (oneMost rows B)) < 0 := by
  classical
  have id0 : Tendsto (fun B : ℝ => B) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  -- the bound of the hazard has a limit
  have den := tendsto_sumRows (U := 𝓝[>] (0:ℝ)) (rows := rows) (F := fun row B => if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(B * max (-log row.aliveAt) 0)) else 0)
    (c := fun row => if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(0 * max (-log row.aliveAt) 0)) else 0) fun row _ => by
      split_ifs
      · exact ((by fun_prop : Continuous fun B : ℝ => row.n * exp (-(B * max (-log row.aliveAt) 0))).tendsto 0).comp id0
      · exact tendsto_const_nhds
  have den0 : 0 < sumRows rows fun row => if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(0 * max (-log row.aliveAt) 0)) else 0 := by
    obtain ⟨row, hr, hrow⟩ := hR
    refine sumRows_pos (fun row hr => ?_) ⟨row, hr, by rw [ite_eq_left hrow]; exact mul_pos (h row hr).1 (exp_pos _)⟩
    split_ifs
    · exact (mul_pos (h row hr).1 (exp_pos _)).le
    · exact le_rfl
  have lu : Tendsto (oneMost rows) (𝓝[>] 0) (𝓝 (goneWeight rows / sumRows rows fun row => if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(0 * max (-log row.aliveAt) 0)) else 0)) :=
    tendsto_const_nhds.div den den0.ne'
  set U := goneWeight rows / sumRows rows fun row => if row.l = 0 ∧ 0 < row.aliveAt then row.n * exp (-(0 * max (-log row.aliveAt) 0)) else 0
  have costs := tendsto_sumRows (U := 𝓝[>] (0:ℝ)) (rows := rows) (F := fun row B => row.n * row.smallCost B (oneMost rows B)) (c := fun row => row.n * row.smallCost 0 U) fun row _ =>
    (((smallCost_continuous row).tendsto (0, U)).comp (id0.prodMk_nhds lu)).const_mul row.n
  have neg : (sumRows rows fun row => row.n * row.smallCost 0 U) < 0 := by
    have e : (sumRows rows fun row => row.n * row.smallCost 0 U) = -sumRows rows fun row => row.n * -row.smallCost 0 U := by
      rw [← sumRows_neg]; exact sumRows_congr fun row _ => by ring
    rw [e]
    refine neg_neg_of_pos (sumRows_pos (fun row hr => ?_) ?_)
    · have hn : 0 < row.n := (h row hr).1
      by_cases f : row.Fifth
      · rw [(smallCost_zero U).1 f]; linarith
      · rw [(smallCost_zero U).2 f]; simp
    · obtain ⟨row, hr, f⟩ := h5
      have hn : 0 < row.n := (h row hr).1
      exact ⟨row, hr, by rw [(smallCost_zero U).1 f]; linarith⟩
  -- the ends are near 0 on the scale of a small `B`
  have near : ∀ y : ℝ, ∀ᶠ B in 𝓝[>] (0:ℝ), B * |y| ≤ 1 / 2 := fun y => by
    have : Tendsto (fun B : ℝ => B * |y|) (𝓝[>] 0) (𝓝 0) := by simpa using id0.mul_const |y|
    exact (this.eventually (gt_mem_nhds (by norm_num : (0:ℝ) < 1 / 2))).mono fun _ h => h.le
  have within : ∀ row : Row, ∀ᶠ B in 𝓝[>] (0:ℝ), row.Within B := fun row => by
    have end' : ∀ q : WithTop ℝ, ∀ᶠ B in 𝓝[>] (0:ℝ), ∀ x : ℝ, q = x → B * |log x| ≤ 1 / 2 := fun q => by
      induction q with
      | top => exact Eventually.of_forall fun B x hx => absurd hx.symm WithTop.coe_ne_top
      | coe q => exact (near (log q)).mono fun B hB x hx => by rw [← WithTop.coe_inj.mp hx]; exact hB
    filter_upwards [near (log row.l), near (log row.aliveAt), end' row.goneBy, end' row.r] with B h1 h2 h3 h4
    exact ⟨fun _ => h1, fun _ => h2, h3, h4⟩
  have all : ∀ᶠ B in 𝓝[>] (0:ℝ), ∀ row ∈ rows, row.Within B := by
    induction rows with
    | nil => exact Eventually.of_forall fun B row hr => absurd hr List.not_mem_nil
    | cons r rs _ =>
      have : ∀ l : List Row, ∀ᶠ B in 𝓝[>] (0:ℝ), ∀ row ∈ l, row.Within B := fun l => by
        induction l with
        | nil => exact Eventually.of_forall fun B row hr => absurd hr List.not_mem_nil
        | cons r rs ih =>
          filter_upwards [within r, ih] with B h1 h2 row hr
          rcases List.mem_cons.mp hr with rfl | hr
          · exact h1
          · exact h2 row hr
      exact this _
  obtain ⟨B, hB, h1, h2⟩ := (eventually_mem_nhdsWithin.and (all.and (costs.eventually (gt_mem_nhds neg)))).exists
  exact ⟨B, hB, h1, h2⟩

lemma sumRows_atLeast {rows : List Row} {F : Row → ℝ} (h : ∀ row ∈ rows, 0 ≤ F row) : 0 ≤ sumRows rows F := by
  refine List.sum_nonneg fun x hx => ?_
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
  exact h row hr

/-- A row that is not of the fifth kind has a number of at least 0. -/
lemma smallCost_nonneg {row : Row} (h : row.Legal) (f : ¬row.Fifth) {B u : ℝ} (hB : 0 ≤ B) (hu : 0 ≤ u) : 0 ≤ row.smallCost B u := by
  classical
  have nn : ∀ F : ℝ → ℝ, (∀ x, 0 ≤ F x) → ∀ q : WithTop ℝ, 0 ≤ onEnd F q := fun F hF q => by
    induction q with
    | top => exact le_rfl
    | coe q => exact hF q
  have mlog : ∀ {x y : ℝ}, 0 < x → x ≤ y → 0 ≤ log y - log x := fun hx hxy => sub_nonneg.mpr (log_le_log hx hxy)
  have hl := h.2.1
  have hlr := (Row.parts h).2.2.2.2.1
  have hla : row.l ≤ row.aliveAt := (Row.parts h).2.2.1
  unfold Row.smallCost
  refine add_nonneg (add_nonneg (add_nonneg ?_ ?_) ?_) ?_
  · split_ifs with h1 h2
    · positivity
    · exact le_rfl
    · have := mlog (lt_of_le_of_ne hl (Ne.symm h1)) hla
      positivity
  · split_ifs
    · exact nn _ (fun x => by positivity) _
    · exact le_rfl
  · split_ifs
    · exact nn _ (fun x => by positivity) _
    · exact le_rfl
  · split_ifs with h1 h2 h3
    · obtain ⟨r, hr⟩ := WithTop.ne_top_iff_exists.mp h2.2
      have lr : row.l ≤ r := (WithTop.coe_lt_coe.mp (hr ▸ hlr)).le
      rw [← hr, gEnd_coe]
      exact mul_nonneg hB (mlog (lt_of_le_of_ne hl (Ne.symm h2.1)) lr)
    · exact absurd ⟨h1.1, h1.2, h2⟩ f
    · exact absurd ⟨h1.1, h1.2, h2⟩ f
    · exact le_rfl

/-- **There is such a `B` if and only if some row is of the fifth kind.** -/
theorem small_end_iff {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hR : ∃ row ∈ rows, row.l = 0 ∧ 0 < row.aliveAt) :
    (∃ B, 0 < B ∧ (∀ row ∈ rows, row.Within B) ∧ (sumRows rows fun row => row.n * row.smallCost B (oneMost rows B)) < 0) ↔ ∃ row ∈ rows, row.Fifth := by
  classical
  refine ⟨fun ⟨B, hB, _, neg⟩ => ?_, small_end_there h hR⟩
  by_contra none
  push Not at none
  have hu : 0 ≤ oneMost rows B := by
    unfold oneMost goneWeight
    refine div_nonneg (sumRows_atLeast fun row hr => ?_) (sumRows_atLeast fun row hr => ?_)
    · split_ifs
      · exact (h row hr).1.le
      · exact le_rfl
    · split_ifs
      · exact (mul_pos (h row hr).1 (exp_pos _)).le
      · exact le_rfl
  exact absurd neg (not_lt.mpr (sumRows_atLeast fun row hr => mul_nonneg (h row hr).1.le (smallCost_nonneg (h row hr) (none row hr) hB.le hu)))

end Surpyval

#print axioms Surpyval.small_end_iff
#print axioms Surpyval.small_end_there
#print axioms Surpyval.no_flat_small
#print axioms Surpyval.no_peak_small
