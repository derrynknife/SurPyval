import SurpyvalProofs.GammaBetaGompertzInvGaussBest
import SurpyvalProofs.GammaBetaGompertzCeiling

/-!
# The ceiling of an InverseGaussian

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 14: the split in `w = v + h` and `u = v - h`, what bounds the log-likelihood before the first `w` and beyond the last, and the best member that all of this proves, with both parameters free or with `μ` held.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzInvGaussCeiling

open DirectSpacingsLaw DirectSpacingsFit GammaBetaGompertzCeiling GammaBetaGompertzPassage GammaBetaGompertzPassageLower GammaBetaGompertzPassageBends GammaBetaGompertzPassageRange GammaBetaGompertzInvGauss GammaBetaGompertzInvGaussEdge GammaBetaGompertzInvGaussExists GammaBetaGompertzInvGaussBest

variable {v h x : ℝ} {rows : List Row}

/-- 1 for a range that ends, 0 for a failure at a known age and for a unit still running. -/
noncomputable def ending (row : Row) : ℝ := match row.seen with
  | .failedAt _ => 0
  | .running _ => 0
  | _ => 1

/-- The page's `m`, the weight of the ranges that end. -/
noncomputable def endWeight (rows : List Row) : ℝ := (rows.map fun row => row.n * ending row).sum

/-- What is concave inside the half plane, and continuous, is concave with its edge. -/
lemma concave_half {f : ℝ × ℝ → ℝ} (cont : ContinuousOn f {p | 0 < p.2}) (conc : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} f) : ConcaveOn ℝ Half f := by
  refine ⟨half_convex, fun x hx y hy a b ha hb hab => ?_⟩
  have lim : ∀ z ∈ Half, Tendsto (fun ε : ℝ => f (z.1 + ε, z.2)) (𝓝[>] 0) (𝓝 (f z)) := fun z hz => by
    have h1 := cont.continuousAt ((isOpen_lt continuous_const continuous_snd).mem_nhds hz.2)
    have h2 : Tendsto (fun ε : ℝ => ((z.1 + ε, z.2) : ℝ × ℝ)) (𝓝[>] 0) (𝓝 z) := by
      have : Continuous fun ε : ℝ => ((z.1 + ε, z.2) : ℝ × ℝ) := by fun_prop
      simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
    exact h1.tendsto.comp h2
  have hz := half_convex hx hy ha hb hab
  refine le_of_tendsto_of_tendsto (((lim x hx).const_smul a).add ((lim y hy).const_smul b)) (lim _ hz) ?_
  filter_upwards [self_mem_nhdsWithin] with ε hε
  have hε : 0 < ε := hε
  have := conc.2 (show ((x.1 + ε, x.2) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} from ⟨by linarith [hx.1], hx.2⟩) (show ((y.1 + ε, y.2) : ℝ × ℝ) ∈ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} from ⟨by linarith [hy.1], hy.2⟩) ha hb hab
  have e : a • ((x.1 + ε, x.2) : ℝ × ℝ) + b • (y.1 + ε, y.2) = ((a • x + b • y).1 + ε, (a • x + b • y).2) := by
    ext1
    · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; linear_combination ε * hab
    · simp
  rwa [e] at this

lemma half_sub : Half ⊆ {p : ℝ × ℝ | 0 < p.2} := fun _ hp => hp.2

/-- A row, less `(v + h)² / 4` if it is a range that ends, is concave on the half plane with its edge. -/
lemma row_split {row : Row} (hr : row.Plain) : ConcaveOn ℝ Half fun p => part row p.1 p.2 - ending row * ((p.1 + p.2) ^ 2 / 4) := by
  by_cases hf : Followed row
  · have e : ending row = 0 := by rcases hf with ⟨x, hx⟩ | ⟨x, hx⟩ <;> (unfold ending; rw [hx])
    refine ((part_followed hr hf).1.subset half_sub half_convex).congr fun p _ => ?_
    rw [e]; ring
  · have hx : ∀ x, row.seen ≠ .failedAt x := fun x hx => hf (.inl ⟨x, hx⟩)
    have e : ending row = 1 := by
      unfold ending; split
      · next y hy => exact absurd hy (hx y)
      · next y hy => exact absurd (.inr ⟨y, hy⟩) hf
      · rfl
    obtain ⟨h1, h2, -⟩ := ends_of hr hx
    refine concave_half ((part_cont hr).sub (by fun_prop)) ((range_split h1 h2).congr fun p hp => ?_)
    change log (rangeChance (lowEnd row) (highEnd row) p.1 p.2) - (p.1 + p.2) ^ 2 / 4 = _
    rw [range_chance hp.1 hp.2 h1 h2, part_range hx, e, one_mul]

/-- The page's `Q` in `v` and `h`. -/
noncomputable def restLik (rows : List Row) (p : ℝ × ℝ) : ℝ := pasLik rows p.1 p.2 - endWeight rows * ((p.1 + p.2) ^ 2 / 4)

lemma restLik_concave (hr : ∀ row ∈ rows, row.Plain) : ConcaveOn ℝ Half (restLik rows) := by
  induction rows with
  | nil => exact (concaveOn_const (0 : ℝ) half_convex).congr fun p _ => by simp [restLik, pasLik, endWeight]
  | cons row rows ih =>
    have h1 := hr row List.mem_cons_self
    refine (((row_split h1).smul h1.1.1.le).add (ih fun r hr' => hr r (List.mem_cons_of_mem _ hr'))).congr fun p _ => ?_
    simp only [restLik, pasLik, endWeight, List.map_cons, List.sum_cons, Pi.add_apply, smul_eq_mul]; ring

/-- `(w, u) = (v + h, v - h)`, the other way round. -/
noncomputable def back (p : ℝ × ℝ) : ℝ × ℝ := ((p.1 + p.2) / 2, (p.1 - p.2) / 2)

lemma back_mean (p q : ℝ × ℝ) (a b : ℝ) : back (a • p + b • q) = a • back p + b • back q := by
  unfold back; ext1
  · simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
  · simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

lemma back_there (v h : ℝ) : back (v + h, v - h) = (v, h) := by unfold back; ext1 <;> simp only <;> ring

lemma comp_back {T : Set (ℝ × ℝ)} {f : ℝ × ℝ → ℝ} (hf : ConcaveOn ℝ T f) : ConcaveOn ℝ (back ⁻¹' T) (f ∘ back) := by
  refine ⟨fun p hp q hq a b ha hb hab => ?_, fun p hp q hq a b ha hb hab => ?_⟩
  · rw [mem_preimage, back_mean]; exact hf.1 hp hq ha hb hab
  · simp only [Function.comp]; rw [back_mean]; exact hf.2 hp hq ha hb hab

/-- The page's `G(w) = m w² / 4`. -/
noncomputable def squarePart (rows : List Row) (w : ℝ) : ℝ := endWeight rows * (w ^ 2 / 4)

lemma endWeight_nonneg (hr : ∀ row ∈ rows, row.Plain) : 0 ≤ endWeight rows := List.sum_nonneg fun w hw => by
  obtain ⟨row, hrow, rfl⟩ := List.mem_map.1 hw
  exact mul_nonneg (hr row hrow).1.1.le (by unfold ending; split <;> norm_num)

/-- **Theorem 14** of gamma_beta_gompertz.rst, its split. In `w = v + h` and `u = v - h`, on `v ≥ 0, h > 0`, the log-likelihood of an InverseGaussian on any rows is `Q(w, u) + G(w)`, with `Q` concave and `G(w) = m w² / 4`, `m` the weight of the ranges that end; and `G` is convex. So Theorem 10 holds, on all of that set or on a convex
part of it, as the line `v = h / μ` with `μ` held. -/
theorem invgauss_split (hr : ∀ row ∈ rows, row.Plain) {T : Set (ℝ × ℝ)} (hT : Convex ℝ T) (hTH : T ⊆ Half) :
    (∀ v h, pasLik rows v h = (restLik rows ∘ back) (v + h, v - h) + squarePart rows (v + h)) ∧ ConcaveOn ℝ (back ⁻¹' T) (restLik rows ∘ back) ∧ ConvexOn ℝ univ (squarePart rows) := by
  refine ⟨fun v h => ?_, comp_back ((restLik_concave hr).subset hTH hT), ?_⟩
  · simp only [Function.comp, back_there, restLik, squarePart]; ring
  · refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have hm := endWeight_nonneg hr
    simp only [squarePart, smul_eq_mul]
    obtain rfl : b = 1 - a := by linarith
    have : 0 ≤ endWeight rows * (a * (1 - a) * (x - y) ^ 2 / 4) := by positivity
    nlinarith

/-- **Theorem 14** of gamma_beta_gompertz.rst, before the first `w₁`: nothing is above the higher of `hi₁` and the height at `w = 0` of the line through the first two values of `q`. -/
theorem invgauss_before (hr : ∀ row ∈ rows, row.Plain) {T : Set (ℝ × ℝ)} (hT : Convex ℝ T) (hTH : T ⊆ Half) {w1 w2 hi1 lo2 : ℝ} (h12 : w1 < w2) (hhi : ∀ p ∈ T, p.1 + p.2 = w1 → pasLik rows p.1 p.2 ≤ hi1)
    (hlo : ∀ η > 0, ∃ p ∈ T, p.1 + p.2 = w2 ∧ lo2 - η < pasLik rows p.1 p.2) : ∀ p ∈ T, p.1 + p.2 ≤ w1 → pasLik rows p.1 p.2 ≤ max hi1 (line w2 (lo2 - squarePart rows w2) w1 (hi1 - squarePart rows w1) 0) := by
  obtain ⟨split, conc, conv⟩ := invgauss_split hr hT hTH
  intro p hp hw
  have w0 : 0 < p.1 + p.2 := add_pos_of_nonneg_of_pos (hTH hp).1 (hTH hp).2
  set G := squarePart rows
  set l := line w2 (lo2 - G w2) w1 (hi1 - G w1) with hl
  have b1 : (restLik rows ∘ back) (p.1 + p.2, p.1 - p.2) ≤ l (p.1 + p.2) := by
    refine below_line conc (G := G) (fun η hη => ?_) (fun u hu => ?_) (show (p.1 + p.2, p.1 - p.2) ∈ back ⁻¹' T by rw [mem_preimage, back_there]; exact hp) (.inr ⟨hw, h12⟩)
    · obtain ⟨q, hq, e, hlt⟩ := hlo η hη
      refine ⟨q.1 - q.2, by rw [mem_preimage, ← e, back_there]; exact hq, ?_⟩
      have e1 := split q.1 q.2
      rw [e] at e1; rwa [← e1]
    · have := hhi (back (w1, u)) hu (by unfold back; simp only; ring)
      have e := split (back (w1, u)).1 (back (w1, u)).2
      have e1 : (back (w1, u)).1 + (back (w1, u)).2 = w1 := by unfold back; simp only; ring
      have e2 : (back (w1, u)).1 - (back (w1, u)).2 = u := by unfold back; simp only; ring
      rw [e1, e2] at e; linarith
  rw [split]
  have hc : ConvexOn ℝ univ fun x => l x + G x := by
    refine ConvexOn.add ⟨convex_univ, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩ conv
    obtain rfl : b = 1 - a := by linarith
    simp only [hl, line, smul_eq_mul]; ring
  have b2 := (hc.subset (subset_univ (Icc 0 w1)) (convex_Icc _ _)).le_max_of_mem_Icc (left_mem_Icc.2 (w0.le.trans hw)) (right_mem_Icc.2 (w0.le.trans hw)) ⟨w0.le, hw⟩
  have e1 : l w1 + G w1 = hi1 := by
    have : w1 - w2 ≠ 0 := by linarith
    simp only [hl, line]; field_simp; ring
  have e0 : G 0 = 0 := by simp [G, squarePart]
  simp only [e1, e0, add_zero] at b2
  rw [max_comm] at b2; linarith

/-! ## Beyond the last -/

/-- The page's bound of a range from `a` to `b`. -/
noncomputable def rangeBound (a b v h : ℝ) : ℝ :=
  (if a = 0 then 0 else log ((b - a) * h / (√(2 * π) * (a * √a))) - (max (v * a - h) 0) ^ 2 / (2 * a)) - (max (h - v * b) 0) ^ 2 / (2 * b)

/-- **Theorem 14** of gamma_beta_gompertz.rst, the bounds of the ranges with two ends `0 ≤ a < b < ∞`. -/
theorem invgauss_range_bound {a b : ℝ} (hv : 0 ≤ v) (hh : 0 < h) (ha : 0 ≤ a) (hab : a < b) : log (cum b v h - cum a v h) ≤ rangeBound a b v h := by
  have hb : 0 < b := ha.trans_lt hab
  have pos := sub_pos.2 (cum_range (v := v) hh ha (WithTop.coe_lt_coe.2 hab)).2.1
  rcases eq_or_lt_of_le ha with rfl | ha
  · rw [cum_zero, cum_age hb, sub_zero] at pos ⊢
    unfold rangeBound; rw [ite_eq_left rfl]
    rcases le_total (v * b) h with hc | hc
    · rw [max_eq_left (by linarith)]
      have := log_le_log pos ((gathers hv hh hb).1 hc)
      rw [log_exp] at this; linarith
    · rw [max_eq_right (by linarith)]
      have := log_nonpos pos.le (pas_below (v := v) hh hb).le
      simpa using this
  · -- the density is at most its bound at every age between
    have sa := sqrt_pos.2 ha
    have p2 : 0 < √(2 * π) := by positivity
    set E := exp (-((max (v * a - h) 0) ^ 2 / (2 * a)) - (max (h - v * b) 0) ^ 2 / (2 * b)) with hE
    have dens : ∀ x ∈ Icc a b, pasDens v h x ≤ h / (√(2 * π) * (a * √a)) * E := fun x hx => by
      have x0 : 0 < x := ha.trans_le hx.1
      have sx := sqrt_pos.2 x0
      have r := sq_sqrt x0.le
      have e1 : pasDens v h x = h / (√(2 * π) * (x * √x)) * exp (-((h - v * x) ^ 2 / (2 * x))) := by
        unfold pasDens; rw [phi_form]
        have : -(1 / 2) * lo v h x ^ 2 = -((h - v * x) ^ 2 / (2 * x)) := by unfold lo; rw [div_pow, r]; field_simp
        rw [this]; field_simp
      rw [e1]
      have c1 : h / (√(2 * π) * (x * √x)) ≤ h / (√(2 * π) * (a * √a)) := by
        refine div_le_div_of_nonneg_left hh.le (by positivity) (mul_le_mul_of_nonneg_left (mul_le_mul hx.1 (sqrt_le_sqrt hx.1) sa.le x0.le) p2.le)
      have c2 : exp (-((h - v * x) ^ 2 / (2 * x))) ≤ E := by
        refine exp_le_exp.2 ?_
        rcases lt_or_ge (v * b) h with hc | hc
        · have h1 : v * a - h ≤ 0 := by have := mul_le_mul_of_nonneg_left hab.le hv; linarith
          rw [max_eq_right h1, max_eq_left (by linarith)]
          have h2 : (h - v * b) ^ 2 / (2 * b) ≤ (h - v * x) ^ 2 / (2 * x) := by
            rw [div_le_div_iff₀ (by positivity) (by positivity)]
            have h3 := mul_le_mul_of_nonneg_left hx.2 hv
            have h4 : 0 ≤ (b - x) * (h ^ 2 - v ^ 2 * (b * x)) := mul_nonneg (by linarith [hx.2]) (by
              have h5 : v * x ≤ h := by linarith
              have h6 := mul_le_mul hc.le h5 (mul_nonneg hv x0.le) hh.le
              nlinarith)
            nlinarith
          simp; linarith
        · rw [max_eq_right (by linarith : h - v * b ≤ 0)]
          rcases lt_or_ge h (v * a) with hd | hd
          · rw [max_eq_left (by linarith)]
            have h2 : (v * a - h) ^ 2 / (2 * a) ≤ (h - v * x) ^ 2 / (2 * x) := by
              rw [div_le_div_iff₀ (by positivity) (by positivity)]
              have h3 := mul_le_mul_of_nonneg_left hx.1 hv
              have h4 : 0 ≤ (x - a) * (v ^ 2 * (a * x) - h ^ 2) := mul_nonneg (by linarith [hx.1]) (by
                have h5 : h ≤ v * x := by linarith
                have h6 := mul_le_mul hd.le h5 hh.le (mul_nonneg hv ha.le)
                nlinarith)
              nlinarith
            simp; linarith
          · rw [max_eq_right (by linarith : v * a - h ≤ 0)]
            have : 0 ≤ (h - v * x) ^ 2 / (2 * x) := by positivity
            simp; linarith
      exact mul_le_mul c1 c2 (exp_pos _).le (by positivity)
    -- so is the chance, times the width
    have slope : pas v h b - pas v h a ≤ h / (√(2 * π) * (a * √a)) * E * (b - a) := by
      have p : ∀ x ∈ Icc a b, 0 < x := fun x hx => ha.trans_le hx.1
      have m : MonotoneOn (fun x => h / (√(2 * π) * (a * √a)) * E * x - pas v h x) (Icc a b) := by
        have d : ∀ x ∈ Icc a b, HasDerivAt (fun x => h / (√(2 * π) * (a * √a)) * E * x - pas v h x) (h / (√(2 * π) * (a * √a)) * E - pasDens v h x) x := fun x hx =>
          (((hasDerivAt_id x).const_mul (h / (√(2 * π) * (a * √a)) * E)).sub (pas_age_slope (p x hx))).congr_deriv (by ring)
        refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
        rw [(d x (interior_subset hx)).deriv]; linarith [dens x (interior_subset hx)]
      have := m (left_mem_Icc.2 hab.le) (right_mem_Icc.2 hab.le) hab.le
      simp only at this; linarith
    rw [cum_age hb, cum_age ha] at pos ⊢
    refine (log_le_log pos slope).trans (le_of_eq ?_)
    have w : 0 < b - a := by linarith
    have e : h / (√(2 * π) * (a * √a)) * E * (b - a) = (b - a) * h / (√(2 * π) * (a * √a)) * E := by ring
    rw [e, log_mul (by positivity) (exp_pos _).ne', log_exp]
    unfold rangeBound; rw [ite_eq_right ha.ne']; ring

/-- A row's term with that bound in the place of a range's. -/
noncomputable def partOver (row : Row) (v h : ℝ) : ℝ := match row.seen with
  | .failedBy x => rangeBound 0 x v h
  | .failedBetween a b => rangeBound a b v h
  | _ => part row v h

noncomputable def likOver (rows : List Row) (p : ℝ × ℝ) : ℝ := (rows.map fun row => row.n * partOver row p.1 p.2).sum

lemma part_le_over {row : Row} (hr : row.Plain) (hv : 0 ≤ v) (hh : 0 < h) : part row v h ≤ partOver row v h := by
  obtain ⟨⟨-, -, hl⟩, ⟨h0, -⟩, -⟩ := hr
  obtain ⟨seen, l, r, n⟩ := row
  simp only at h0; subst h0
  cases seen with
  | failedAt x => exact le_rfl
  | running x => exact le_rfl
  | failedBy x => exact invgauss_range_bound hv hh le_rfl hl.1
  | failedBetween a b => exact invgauss_range_bound hv hh hl.1 hl.2.1

lemma rangeBound_concave {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => rangeBound a b p.1 p.2 := by
  have hb := ha.trans_lt hab
  -- the square of the positive part of a line, over a number
  have sq : ∀ c d e : ℝ, 0 < e → ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => -((max (c * p.1 + d * p.2) 0) ^ 2 / (2 * e)) := fun c d e he => by
    refine ⟨upHalf_convex, fun p _ q _ s t hs ht hst => ?_⟩
    simp only [smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd]
    set P := max (c * p.1 + d * p.2) 0 with hP
    set Q := max (c * q.1 + d * q.2) 0 with hQ
    have h1 : max (c * (s * p.1 + t * q.1) + d * (s * p.2 + t * q.2)) 0 ≤ s * P + t * Q := by
      have a1 := mul_le_mul_of_nonneg_left (le_max_left (c * p.1 + d * p.2) 0) hs
      have a2 := mul_le_mul_of_nonneg_left (le_max_left (c * q.1 + d * q.2) 0) ht
      refine max_le (by linarith) (add_nonneg (mul_nonneg hs (le_max_right _ _)) (mul_nonneg ht (le_max_right _ _)))
    have h2 := pow_le_pow_left₀ (le_max_right _ _) h1 2
    have h3 : (s * P + t * Q) ^ 2 ≤ s * P ^ 2 + t * Q ^ 2 := by
      obtain rfl : t = 1 - s := by linarith
      nlinarith [mul_nonneg (mul_nonneg hs ht) (sq_nonneg (P - Q))]
    have h4 := div_le_div_of_nonneg_right (h2.trans h3) (by positivity : 0 ≤ 2 * e)
    rw [add_div, mul_div_assoc, mul_div_assoc] at h4
    linarith
  rcases eq_or_lt_of_le ha with rfl | ha
  · refine (sq (-b) 1 b hb).congr fun p _ => ?_
    unfold rangeBound; rw [ite_eq_left rfl]; simp only; rw [show -b * p.1 + 1 * p.2 = p.2 - p.1 * b by ring]; ring
  · have sa := sqrt_pos.2 ha
    have p2 : 0 < √(2 * π) := by positivity
    have w : 0 < b - a := by linarith
    have lg : ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => log p.2 := by
      refine ⟨upHalf_convex, fun p hp q hq s t hs ht hst => ?_⟩
      have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hp) (mem_Ioi.2 hq) hs ht hst
      simpa using this
    refine (((lg.add (concaveOn_const (log ((b - a) / (√(2 * π) * (a * √a)))) upHalf_convex)).add (sq a (-1) a ha)).add (sq (-b) 1 b hb)).congr fun p hp => ?_
    have hp : 0 < p.2 := hp
    unfold rangeBound; rw [ite_eq_right ha.ne']
    simp only [Pi.add_apply]
    rw [show -b * p.1 + 1 * p.2 = p.2 - p.1 * b by ring, show a * p.1 + -1 * p.2 = p.1 * a - p.2 by ring]
    have e : (b - a) * p.2 / (√(2 * π) * (a * √a)) = p.2 * ((b - a) / (√(2 * π) * (a * √a))) := by ring
    rw [e, log_mul hp.ne' (by positivity)]; ring

lemma likOver_concave (hr : ∀ row ∈ rows, row.Plain) : ConcaveOn ℝ Half (likOver rows) := by
  induction rows with
  | nil => exact (concaveOn_const (0 : ℝ) half_convex).congr fun p _ => by simp [likOver]
  | cons row rows ih =>
    have h1 := hr row List.mem_cons_self
    have one : ConcaveOn ℝ Half fun p => partOver row p.1 p.2 := by
      refine ConcaveOn.subset ?_ half_sub half_convex
      obtain ⟨⟨hn, -, hl⟩, ⟨h0, h2⟩, hs⟩ := id h1
      obtain ⟨seen, l, r, n⟩ := row
      simp only at h0; subst h0
      cases seen with
      | failedAt x => exact (part_followed h1 (.inl ⟨x, rfl⟩)).1
      | running x => exact (part_followed h1 (.inr ⟨x, rfl⟩)).1
      | failedBy x => exact rangeBound_concave le_rfl hl.1
      | failedBetween a b => exact rangeBound_concave hl.1 hl.2.1
    exact ((one.smul h1.1.1.le).add (ih fun r hr' => hr r (List.mem_cons_of_mem _ hr'))).congr fun p _ => by simp [likOver]

lemma lik_le_over (hr : ∀ row ∈ rows, row.Plain) {p : ℝ × ℝ} (hp : p ∈ Half) : pasLik rows p.1 p.2 ≤ likOver rows p :=
  List.sum_le_sum fun row hrow => mul_le_mul_of_nonneg_left (part_le_over (hr row hrow) hp.1 hp.2) (hr row hrow).1.1.le

/-- **Theorem 14** of gamma_beta_gompertz.rst, beyond the last `w_J`. With the bounds in the place of the ranges' terms the log-likelihood is concave. If its best over the rest does not rise from `w_{J-1}` to `w_J`, where it is at most `hi`, nothing beyond `w_J` is above `hi`. -/
theorem invgauss_beyond (hr : ∀ row ∈ rows, row.Plain) {T : Set (ℝ × ℝ)} (hT : Convex ℝ T) (hTH : T ⊆ Half) {w0 w1 hi : ℝ} (h01 : w0 < w1) (hhi : ∀ p ∈ T, p.1 + p.2 = w1 → likOver rows p ≤ hi) (hlo : ∀ η > 0, ∃ p ∈ T, p.1 + p.2 = w0 ∧ hi - η < likOver rows p) :
    ∀ p ∈ T, w1 ≤ p.1 + p.2 → pasLik rows p.1 p.2 ≤ hi := by
  intro p hp hw
  refine (lik_le_over hr (hTH hp)).trans ?_
  have conc := comp_back ((likOver_concave hr).subset hTH hT)
  have := below_line conc (G := fun _ => 0) (a := w0) (b := w1) (lo := hi) (hi := hi) (fun η hη => ?_) (fun u hu => ?_) (s := p.1 + p.2) (u := p.1 - p.2) (show (p.1 + p.2, p.1 - p.2) ∈ back ⁻¹' T by rw [mem_preimage, back_there]; exact hp) (.inl ⟨h01, hw⟩)
  · simp only [Function.comp, back_there, line, sub_self, zero_div, zero_mul, add_zero, sub_zero] at this; exact this
  · obtain ⟨q, hq, e, hlt⟩ := hlo η hη
    refine ⟨q.1 - q.2, by rw [mem_preimage, ← e, back_there]; exact hq, ?_⟩
    simp only [Function.comp, ← e, back_there, add_zero]; exact hlt
  · simp only [Function.comp, add_zero]
    exact hhi (back (w1, u)) hu (by unfold back; simp only; ring)

/-! ## The best member -/

/-- Where every unit is only known to have failed by some age, members next to `(0, 0)` are as good as any number below 0 (and any at all with no row). -/
lemma near_zero (hr : ∀ row ∈ rows, row.Plain) (hz : ∀ row ∈ rows, ¬0 < lowEnd row) {c : ℝ} (hc : rows = [] → c ≤ 0) (hc' : rows ≠ [] → c < 0) {s w : ℝ} (hw : 0 < w) : ∃ k, 0 < k ∧ s * k + k < w ∧ c ≤ pasLik rows (s * k) k := by
  have lim : Tendsto (fun k : ℝ => pasLik rows (s * k) k) (𝓝[>] 0) (𝓝 0) := by
    clear hc hc'
    induction rows with
    | nil => simp [pasLik]
    | cons row rows ih =>
      have h1 := hr row List.mem_cons_self
      have h2 := hz row List.mem_cons_self
      have one : Tendsto (fun k : ℝ => part row (s * k) k) (𝓝[>] 0) (𝓝 0) := by
        have hx : ∀ x, row.seen ≠ .failedAt x := fun x hx => h2 (by
          obtain ⟨⟨-, hl0, hl⟩, -, -⟩ := h1
          obtain ⟨seen, l, r, n⟩ := row
          simp only at hx; subst hx; exact lt_of_le_of_lt hl0 hl.1)
        obtain ⟨e1, e2, e3, e4⟩ := ends_of h1 hx
        have low : lowEnd row = 0 := le_antisymm (not_lt.1 h2) e1
        have fin : highEnd row ≠ ⊤ := fun ht => by
          have hs : row.seen = .running (lowEnd row) := by_contra fun hc => absurd (e3 hc) (by rw [ht]; exact lt_irrefl _)
          exact h2 (e4 ⟨_, hs⟩)
        obtain ⟨b, hb⟩ := WithTop.ne_top_iff_exists.1 fin
        rw [low, ← hb] at e2
        have b0 : 0 < b := WithTop.coe_lt_coe.1 e2
        have at0 : pas 0 0 b = 1 := by
          have S0 := half_tail (le_refl (0 : ℝ))
          have even : normal.mirror.phi = normal.phi := by funext w; rw [normal.mirror_phi, phi_form, phi_form]; congr 2; ring
          have h1 : normal.S 0 = normal.F 0 := by rw [normal.S_eq, neg_zero]; unfold Law.F; rw [even]
          have h2 := normal.F_add_S 0
          unfold pas direct turned lo hi; simp only [mul_zero, zero_mul, sub_zero, add_zero, zero_div, exp_zero, one_mul]; linarith
        have t : Tendsto (fun k : ℝ => pas (s * k) k b) (𝓝[>] 0) (𝓝 1) := by
          have h3 := ((cont_pas b).comp (by fun_prop : Continuous fun k : ℝ => ((s * k, k) : ℝ × ℝ))).tendsto 0
          simp only [Function.comp, mul_zero, at0] at h3
          exact h3.mono_left nhdsWithin_le_nhds
        have t2 := t.log one_ne_zero
        rw [log_one] at t2
        refine t2.congr fun k => ?_
        rw [part_range hx, low, ← hb, cum_zero, cum_age b0, sub_zero]
      have := (one.const_mul row.n).add (ih (fun r hr' => hr r (List.mem_cons_of_mem _ hr')) fun r hr' => hz r (List.mem_cons_of_mem _ hr'))
      simp only [mul_zero, add_zero] at this
      exact this.congr fun k => by simp [pasLik]
  have small : ∀ᶠ k in 𝓝[>] (0 : ℝ), s * k + k < w := by
    have : Tendsto (fun k : ℝ => s * k + k) (𝓝[>] 0) (𝓝 0) := by
      have h3 := (by fun_prop : Continuous fun k : ℝ => s * k + k).tendsto 0
      simp only [mul_zero, add_zero] at h3
      exact h3.mono_left nhdsWithin_le_nhds
    exact this.eventually (gt_mem_nhds hw)
  by_cases hn : rows = []
  · obtain ⟨k, h1, h2⟩ := (small.and self_mem_nhdsWithin).exists
    exact ⟨k, h2, h1, by rw [hn]; simpa [pasLik] using hc hn⟩
  · obtain ⟨k, ⟨h1, h2⟩, h3⟩ := ((small.and self_mem_nhdsWithin).and (lim.eventually (lt_mem_nhds (hc' hn)))).exists
    exact ⟨k, h2, h1, h3.le⟩

/-- Every member is below 0 where no row is an exact failure. -/
lemma below_zero (hr : ∀ row ∈ rows, row.Plain) (hz : ∀ row ∈ rows, ¬0 < lowEnd row) (hh : 0 < h) : (rows = [] → pasLik rows v h ≤ 0) ∧ (rows ≠ [] → pasLik rows v h < 0) := by
  refine ⟨fun hn => by rw [hn]; simp [pasLik], fun hn => ?_⟩
  have := List.sum_lt_sum_of_ne_nil hn (f := fun row => row.n * part row v h) (g := fun _ => (0 : ℝ)) fun row hrow => by
    have h1 := hr row hrow
    have h2 := hz row hrow
    have hx : ∀ x, row.seen ≠ .failedAt x := fun x hx => h2 (by
      obtain ⟨⟨-, hl0, hl⟩, -, -⟩ := h1
      obtain ⟨seen, l, r, n⟩ := row
      simp only at hx; subst hx; exact lt_of_le_of_lt hl0 hl.1)
    obtain ⟨e1, e2, e3, e4⟩ := ends_of h1 hx
    have low : lowEnd row = 0 := le_antisymm (not_lt.1 h2) e1
    have fin : highEnd row ≠ ⊤ := fun ht => by
      have hs : row.seen = .running (lowEnd row) := by_contra fun hc => absurd (e3 hc) (by rw [ht]; exact lt_irrefl _)
      exact h2 (e4 ⟨_, hs⟩)
    obtain ⟨b, hb⟩ := WithTop.ne_top_iff_exists.1 fin
    rw [low, ← hb] at e2
    have b0 : 0 < b := WithTop.coe_lt_coe.1 e2
    refine mul_neg_of_pos_of_neg h1.1.1 ?_
    rw [part_range hx, low, ← hb, cum_zero, cum_age b0, sub_zero]
    exact log_neg (pas_above hh b0) (pas_below hh b0)
  simpa [pasLik] using this

/-- The best place of a closed part `T` of the half plane, if the log-likelihood is below that of the fit before `w₁` and beyond `w_J`, and no place of the edge in `T` is the best. -/
lemma best_in (hr : ∀ row ∈ rows, row.Plain) {T : Set (ℝ × ℝ)} (cT : IsClosed T) {A : Row} (hA : A ∈ rows) (p0 : 0 < lowEnd A) {fit : ℝ × ℝ} (hfit : fit ∈ T ∩ Half) {wJ : ℝ} (hafter : ∀ p ∈ T ∩ Half, wJ < p.1 + p.2 → pasLik rows p.1 p.2 < pasLik rows fit.1 fit.2)
    (edge : ∀ p ∈ T ∩ Half, p.1 = 0 → pasLik rows p.1 p.2 < pasLik rows fit.1 fit.2 ∨ ∃ q ∈ T ∩ Half, pasLik rows p.1 p.2 < pasLik rows q.1 q.2) :
    ∃ z ∈ T ∩ Half, 0 < z.1 ∧ ∀ p ∈ T ∩ Half, pasLik rows p.1 p.2 ≤ pasLik rows z.1 z.2 := by
  set c := pasLik rows fit.1 fit.2 with hc
  have cl := (half_closed hr hA p0 c).inter cT
  have K : IsCompact ({p : ℝ × ℝ | p ∈ Half ∧ c ≤ pasLik rows p.1 p.2} ∩ T) := by
    refine (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc 0 wJ ×ˢ Icc 0 wJ)).of_isClosed_subset cl fun p hp => ?_
    have h1 : p.1 + p.2 ≤ wJ := by by_contra h; exact absurd (hafter p ⟨hp.2, hp.1.1⟩ (not_le.1 h)) (not_lt.2 hp.1.2)
    have a1 := hp.1.1.1
    have a2 := hp.1.1.2
    exact ⟨⟨a1, by linarith⟩, ⟨a2.le, by linarith⟩⟩
  obtain ⟨z, hz, hmax⟩ := K.exists_isMaxOn ⟨fit, ⟨hfit.2, le_rfl⟩, hfit.1⟩ ((pasLik_cont hr).mono fun p hp => hp.1.1.2)
  have all : ∀ p ∈ T ∩ Half, pasLik rows p.1 p.2 ≤ pasLik rows z.1 z.2 := fun p hp => by
    by_cases h : c ≤ pasLik rows p.1 p.2
    · exact hmax ⟨⟨hp.2, h⟩, hp.1⟩
    · exact (not_le.1 h).le.trans hz.1.2
  refine ⟨z, ⟨hz.2, hz.1.1⟩, lt_of_le_of_ne hz.1.1.1 fun h0 => ?_, all⟩
  rcases edge z ⟨hz.2, hz.1.1⟩ h0.symm with h | ⟨q, hq, h⟩
  · exact absurd hz.1.2 (not_le.2 h)
  · exact absurd (all q hq) (not_le.2 h)

/-- **Theorem 14** of gamma_beta_gompertz.rst, what it proves. Let the log-likelihood on `v ≥ 0, h > 0` be at most `ε` above the fit for `w = v + h` from `w₁` to `w_J`, and below the fit before and beyond. Let no unit be still running, or the fit be above `V` everywhere. Then there is a best InverseGaussian, and none is more than `ε`
above the fit. -/
theorem invgauss_verified (hr : ∀ row ∈ rows, row.Plain) {mu lam : ℝ} (hm : 0 < mu) (hl : 0 < lam) {ε w1 wJ : ℝ} (hε : 0 ≤ ε) (h1 : 0 < w1) (inside : ∀ v h, 0 ≤ v → 0 < h → w1 ≤ v + h → v + h ≤ wJ → pasLik rows v h ≤ igLogLik rows mu lam + ε)
    (before : ∀ v h, 0 ≤ v → 0 < h → v + h < w1 → pasLik rows v h < igLogLik rows mu lam) (after : ∀ v h, 0 ≤ v → 0 < h → wJ < v + h → pasLik rows v h < igLogLik rows mu lam)
    (edge : (∀ row ∈ rows, ∀ x, row.seen ≠ .running x) ∨ ∀ h, 0 < h → edgeLik rows h < igLogLik rows mu lam) : (∃ m l, IsBestIG rows m l) ∧ ∀ m l, 0 < m → 0 < l → igLogLik rows m l ≤ igLogLik rows mu lam + ε := by
  have pair : ∀ {m l : ℝ}, 0 < m → 0 < l → igLogLik rows m l = pasLik rows (√l / m) √l := fun {m l} hm hl => by
    have s := sqrt_pos.2 hl
    have e1 : √l / (√l / m) = m := by field_simp
    rw [← ig_lik hr (div_pos s hm) s, sq_sqrt hl.le, e1]
  have s := sqrt_pos.2 hl
  constructor
  · rw [best_iff hr]
    -- some unit was known to live to an age above 0
    have alive : ∃ A ∈ rows, 0 < lowEnd A := by
      by_contra hn
      push Not at hn
      have hz : ∀ row ∈ rows, ¬0 < lowEnd row := fun row hrow => not_lt.2 (hn row hrow)
      have b := below_zero (v := √lam / mu) hr hz s
      rw [← pair hm hl] at b
      obtain ⟨k, k0, kw, hk⟩ := near_zero hr hz b.1 b.2 (s := 1) h1
      exact absurd hk (not_le.2 (before (1 * k) k (by linarith) k0 kw))
    obtain ⟨A, hA, p0⟩ := alive
    have := best_in hr isClosed_univ hA p0 (fit := (√lam / mu, √lam)) ⟨mem_univ _, (div_pos s hm).le, s⟩ (wJ := wJ) (fun p hp hw => by rw [← pair hm hl]; exact after p.1 p.2 hp.2.1 hp.2.2 hw) (fun p hp h0 => ?_)
    · obtain ⟨z, hz, z0, hmax⟩ := this
      exact ⟨z.1, z.2, z0, hz.2.2, fun v k hv hk => hmax (v, k) ⟨mem_univ _, hv.le, hk⟩⟩
    · rcases edge with hn | hV
      · -- without running units the slope from the edge is above 0
        refine .inr ?_
        have k0 := hp.2.2
        obtain ⟨W, hW⟩ := lik_from_edge hr k0
        have d := hW 1 0
        simp only [mul_one, mul_zero, zero_mul, add_zero, zero_add, one_mul] at d
        have rp : 0 < rise rows p.2 := by
          refine List.sum_pos _ (fun w hw => ?_) (by simpa using List.ne_nil_of_mem hA)
          obtain ⟨row, hrow, rfl⟩ := List.mem_map.1 hw
          have : riseOf row p.2 = 1 := by
            unfold riseOf; split
            · next y hy => exact absurd hy (hn row hrow y)
            · rfl
          rw [this, mul_one]; exact (hr row hrow).1.1
        have h1 := (hasDerivAt_iff_tendsto_slope.1 d).mono_left (nhdsWithin_mono (0 : ℝ) (fun x (hx : x ∈ Ioi (0 : ℝ)) => (ne_of_gt hx : x ≠ 0)))
        obtain ⟨v, h2, hv⟩ := ((h1.eventually (lt_mem_nhds (mul_pos k0 rp))).and self_mem_nhdsWithin).exists
        have hv : 0 < v := hv
        rw [slope_def_field, sub_zero] at h2
        have h3 := (div_pos_iff_of_pos_right hv).1 h2
        exact ⟨(v, p.2), ⟨mem_univ _, hv.le, k0⟩, by rw [h0]; linarith⟩
      · refine .inl ?_
        rw [← pair hm hl, h0]; exact hV p.2 hp.2.2
  · intro m l hm' hl'
    rw [pair hm' hl']
    have s' := sqrt_pos.2 hl'
    have v0 := (div_pos s' hm').le
    rcases lt_or_ge (√l / m + √l) w1 with h | h
    · linarith [before _ _ v0 s' h]
    · rcases lt_or_ge wJ (√l / m + √l) with h' | h'
      · linarith [after _ _ v0 s' h']
      · exact inside _ _ v0 s' h h'

/-- **Theorem 14** of gamma_beta_gompertz.rst with `μ` held: the same along the line `v = h / μ`, on which there is no edge. -/
theorem invgauss_verified_held (hr : ∀ row ∈ rows, row.Plain) {mu lam : ℝ} (hm : 0 < mu) (hl : 0 < lam) {ε w1 wJ : ℝ} (hε : 0 ≤ ε) (h1 : 0 < w1) (inside : ∀ h, 0 < h → w1 ≤ h / mu + h → h / mu + h ≤ wJ → pasLik rows (h / mu) h ≤ igLogLik rows mu lam + ε)
    (before : ∀ h, 0 < h → h / mu + h < w1 → pasLik rows (h / mu) h < igLogLik rows mu lam) (after : ∀ h, 0 < h → wJ < h / mu + h → pasLik rows (h / mu) h < igLogLik rows mu lam) :
    (∃ l, 0 < l ∧ ∀ l', 0 < l' → igLogLik rows mu l' ≤ igLogLik rows mu l) ∧ ∀ l, 0 < l → igLogLik rows mu l ≤ igLogLik rows mu lam + ε := by
  have pair : ∀ {l : ℝ}, 0 < l → igLogLik rows mu l = pasLik rows (√l / mu) √l := fun {l} hl => by
    have s := sqrt_pos.2 hl
    have e1 : √l / (√l / mu) = mu := by field_simp
    rw [← ig_lik hr (div_pos s hm) s, sq_sqrt hl.le, e1]
  have s := sqrt_pos.2 hl
  constructor
  · have alive : ∃ A ∈ rows, 0 < lowEnd A := by
      by_contra hn
      push Not at hn
      have hz : ∀ row ∈ rows, ¬0 < lowEnd row := fun row hrow => not_lt.2 (hn row hrow)
      have b := below_zero (v := √lam / mu) hr hz s
      rw [← pair hl] at b
      obtain ⟨k, k0, kw, hk⟩ := near_zero hr hz b.1 b.2 (s := 1 / mu) h1
      rw [one_div_mul_eq_div] at kw hk
      exact absurd hk (not_le.2 (before k k0 kw))
    obtain ⟨A, hA, p0⟩ := alive
    have cT : IsClosed {p : ℝ × ℝ | p.1 = p.2 / mu} := isClosed_eq continuous_fst (by fun_prop)
    obtain ⟨z, hz, z0, hmax⟩ := best_in hr cT hA p0 (fit := (√lam / mu, √lam)) ⟨rfl, (div_pos s hm).le, s⟩ (wJ := wJ) (fun p hp hw => by
      have e : p.1 = p.2 / mu := hp.1
      rw [e] at hw ⊢; rw [← pair hl]; exact after p.2 hp.2.2 hw) (fun p hp h0 => by
      have e : p.1 = p.2 / mu := hp.1
      exact absurd (e.symm.trans h0) (div_pos hp.2.2 hm).ne')
    refine ⟨z.2 ^ 2, pow_pos hz.2.2 2, fun l' hl' => ?_⟩
    have s' := sqrt_pos.2 hl'
    have e : z.1 = z.2 / mu := hz.1
    rw [pair hl', pair (pow_pos hz.2.2 2), sqrt_sq hz.2.2.le, ← e]
    exact hmax (√l' / mu, √l') ⟨rfl, (div_pos s' hm).le, s'⟩
  · intro l hl'
    rw [pair hl']
    have s' := sqrt_pos.2 hl'
    rcases lt_or_ge (√l / mu + √l) w1 with h | h
    · linarith [before _ s' h]
    · rcases lt_or_ge wJ (√l / mu + √l) with h' | h'
      · linarith [after _ s' h']
      · exact inside _ s' h h'

end Surpyval.GammaBetaGompertzInvGaussCeiling

#print axioms Surpyval.GammaBetaGompertzInvGaussCeiling.invgauss_split
#print axioms Surpyval.GammaBetaGompertzInvGaussCeiling.invgauss_before
#print axioms Surpyval.GammaBetaGompertzInvGaussCeiling.invgauss_range_bound
#print axioms Surpyval.GammaBetaGompertzInvGaussCeiling.invgauss_beyond
#print axioms Surpyval.GammaBetaGompertzInvGaussCeiling.invgauss_verified
#print axioms Surpyval.GammaBetaGompertzInvGaussCeiling.invgauss_verified_held
